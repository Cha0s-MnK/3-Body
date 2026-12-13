"""High-precision transport and event state machine for a single precision tier."""
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from build import BASE, EXE, ROOT

# (bits, absolute BS tolerance, maximum accepted step)
TIERS = [(96, "1e-12", ".5"), (144, "1e-16", ".25"),
         (192, "1e-21", ".125"), (256, "1e-28", ".0625")]
HERE = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def identity():
    names = [EXE, HERE/"advance.cpp", HERE/"engine.py", HERE/"batch.py"]
    if os.name == "nt":
        names.extend(BASE/name for name in ("libmpfr-6.dll", "libgmp-10.dll"))
    return {p.name: digest(p.read_bytes()) for p in names}


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def initial(x):
    # Convert the stored binary64 numbers exactly, then form barycentric states.
    with localcontext() as ctx:
        ctx.prec = 110
        a = [Decimal.from_float(float(v)) for v in x]
        m, z = a[:3], Decimal(0)
        inner = [a[3], z, z] + a[6:9]
        outer = a[4:6] + [z] + a[9:]
        result = []
        for j in range(3):
            result.append(m[j])
            for u, r in zip(inner, outer):
                center = -r*m[2]/sum(m)
                first = center - u*m[1]/(m[0]+m[1])
                result.append((first, first+u, center+r)[j])
        return {"t": "0", "s": list(map(str, result))}


def matrix(point):
    return np.array(point["s"], dtype=float).reshape(3, 7)


def chunk(start, tier, end, budget, active=-1, target="0", legacy=0):
    bits, tol, cap = TIERS[tier]
    args = [bits, budget, active, legacy, tol, cap, end, target, start["t"], *start["s"]]
    env = os.environ.copy()
    env["PATH"] = str(BASE) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run([str(EXE)], env=env, text=True, capture_output=True,
                          input=" ".join(map(str, args))+"\n", timeout=180)
    if proc.returncode:
        raise RuntimeError(f"driver {proc.returncode}: {proc.stderr[:300]}")
    kind, steps, k, distance, t, *s = proc.stdout.split()
    if len(s) != 21 or not all(Decimal(v).is_finite() for v in [distance, t, *s]):
        raise ValueError("invalid MPFR snapshot")
    return kind, int(steps), {"t": t, "s": s, "k": int(k), "r": distance}


def fresh(start):
    return dict(current=start, events=[], stages=[], steps=0, status="checkpoint")


def advance(track, tier, end, budget=512):
    stages = track["stages"]
    mode, target = -1, "0"
    if stages:
        mode = stages[0]["k"]
        with localcontext() as ctx:
            ctx.prec = 110
            target = str(Decimal(stages[0]["r"]) * 2**len(stages))
    legacy = 0 if "legacy" in track else 2
    kind, n, point = chunk(track["current"], tier, end, budget, mode, target, legacy)
    track["current"] = point
    track["steps"] += n
    track["status"] = "checkpoint"
    if kind == "legacy":
        track["legacy"] = point
    elif kind == "revoke":
        track["events"].append(dict(revoked_at=point, stages=list(stages)))
        stages.clear()
    elif kind == "event":
        stages.append(point)
        if len(stages) == 3:
            track["status"] = "confirmed"
    elif kind in ("checkpoint", "window"):
        track["status"] = kind
    else:
        raise ValueError(kind)


def invariants(point):
    a = matrix(point)
    m, x, v = a[:, 0], a[:, 1:4], a[:, 4:]
    e = (m * (v*v).sum(1)).sum()/2
    for i, j in [(0,1), (1,2), (2,0)]:
        e -= m[i]*m[j]/np.linalg.norm(x[i]-x[j])
    return np.r_[e, m @ v, m @ np.cross(x, v)]


def compare(a, b):
    if a["k"] != b["k"]:
        return None
    ds = matrix(a) - matrix(b)
    return [abs(float(a["t"])-float(b["t"])),
            float(np.linalg.norm(ds[:, 1:4], axis=1).max()),
            float(np.linalg.norm(ds[:, 4:], axis=1).max())]


def assess(start, low, high):
    # Require the candidate and both follow-up surfaces to agree.
    if low["status"] != high["status"]:
        return {"status": "disagree"}
    if low["status"] == "window":
        return {"status": "window", "delta_at_window": compare(low["current"], high["current"])}
    if low["status"] != "confirmed":
        raise ValueError("unfinished tier")
    delta = [compare(a,b) for a,b in zip(low["stages"], high["stages"], strict=True)]
    drift = max(float(np.max(abs(invariants(p)-invariants(start))))
                for track in (low,high) for p in track["stages"])
    if any(d is None or max(d)>1e-5 for d in delta) or drift>1e-8:
        return dict(status="disagree", delta=delta, drift=drift)
    event = high["stages"][0]
    k = event["k"]
    return dict(status="numerical_exit", physical_channel="1+1+1" if k==3 else "2+1",
                escaper=None if k==3 else k, event=event, t_confirm=high["current"]["t"],
                delta=delta, drift=drift, host_action="offline_only")
