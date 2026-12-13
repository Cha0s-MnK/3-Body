"""L0 queue. One atomic file per input, one accepted-step chunk per turn."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import csv
import json
import math
import os
from pathlib import Path
from time import time, monotonic

import numpy as np

from engine import (TIERS, ROOT, identity, atomic, digest, initial, fresh, advance,
                    assess, compare)

RUN = ROOT/"local/l0_v1"
WINDOWS = (100, 1000, 10000)
N = 256
TERMINAL = {"numerical_exit", "precision_review", "error"}


def load_inputs():
    with (ROOT/"data/manifests/nested_v1.csv").open() as f:
        row = next(csv.DictReader(f))
    with np.load(ROOT/"local/nested_v1/train.npz") as d:
        x = d["x"][:N].copy()
    assert x.shape == (N,12) and np.isfinite(x).all()
    assert row["split"] == "train" and int(row["n"]) == N
    assert digest(np.rint(x*1e9).astype("<i8").tobytes()) == row["x12_rounded9_sha256"]
    return x


def save(path, record):
    blob = json.dumps(record, allow_nan=False, separators=(",",":"))
    atomic(path, {"sha256": digest(blob.encode()), "record": record})


def read(path):
    obj = json.loads(path.read_text(encoding="utf8"))
    data = obj["record"]
    blob = json.dumps(data, allow_nan=False, separators=(",",":"))
    if digest(blob.encode()) != obj["sha256"]:
        raise ValueError(f"Invalid checkpoint checksum: {path}")
    return data


def initialize(folder, x, config):
    manifest = dict(input_sha=digest(x.astype("<f8").tobytes()), n=len(x),
                    build=config, tiers=[list(t) for t in TIERS], windows=list(WINDOWS))
    path = folder/"manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Input or solver changed. Use a separate run directory.")
    else:
        atomic(path, manifest)
    key = digest(path.read_bytes())
    for i, row in enumerate(x):
        p = folder/f"{i:03d}.json"
        if p.exists():
            old = read(p)
            if old["id"] != i or old["key"] != key or old["start"] != initial(row):
                raise ValueError(f"Wrong record: {p}")
            continue
        start = initial(row)
        save(p, dict(id=i, key=key, start=start, period=2*math.pi/math.sqrt(1-row[2]),
                     tracks=[fresh(start),fresh(start)], history=[], windows=0, turns=0,
                     status="queued", seconds=0.))


def reconcile(rec):
    tracks = rec["tracks"]
    if any(t["status"] == "checkpoint" for t in tracks[-2:]):
        return
    result = assess(rec["start"], *tracks[-2:])
    result["bits"] = [TIERS[i][0] for i in range(len(tracks)-2,len(tracks))]
    result["horizon"] = WINDOWS[rec["windows"]]
    if result["status"] == "window":
        d = result["delta_at_window"]
        if d is None or max(d)>1e-5:
            result["status"] = "disagree"
    rec["history"].append(result)
    if result["status"] == "disagree":
        if len(tracks) < len(TIERS):
            tracks.append(fresh(rec["start"]))
        else:
            rec["status"] = "precision_review"
    elif result["status"] == "window":
        rec["windows"] += 1
        rec["status"] = "window_pending"
    else:
        rec["status"] = "numerical_exit"


def turn(path, budget):
    rec = read(path)
    if rec["status"] in TERMINAL:
        raise ValueError("Attempt to advance a finished row")
    tracks = rec["tracks"]
    if rec["status"] == "window_pending":
        for t in tracks[-2:]:
            t["status"] = "checkpoint"
    rec["status"] = "running"
    available = [j for j in (len(tracks)-2,len(tracks)-1) if tracks[j]["status"]=="checkpoint"]
    tier = min(available, key=lambda j: (float(tracks[j]["current"]["t"]), j))
    start = monotonic()
    try:
        advance(tracks[tier], tier, str(WINDOWS[rec["windows"]]*rec["period"]), budget)
        reconcile(rec)
    except Exception as exc:
        rec["status"] = "error"
        rec["error"] = repr(exc)
    rec["seconds"] += monotonic()-start
    rec["turns"] += 1
    save(path,rec)
    return rec["status"], rec["windows"]


@contextmanager
def single_writer(folder):
    # The OS releases this lock even if the scheduler is killed.
    with (folder/"writer.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(folder, x, workers, until, budget=512, limit=None):
    folder.mkdir(parents=True,exist_ok=True)
    with single_writer(folder):
        initialize(folder, x, identity())
        paths = [folder/f"{i:03d}.json" for i in range(len(x))]
        old = [read(p) for p in paths]
        states = [r["status"] for r in old]
        todo = deque(sorted((i for i,r in enumerate(old)
                             if states[i] not in TERMINAL and r["windows"]<until),
                            key=lambda i: old[i]["turns"]))
        pending = {}
        done = 0
        last = 0
        with ThreadPoolExecutor(workers) as pool:
            while todo or pending:
                while (todo and len(pending)<workers and not (folder/"PAUSE").exists()
                       and (limit is None or done+len(pending)<limit)):
                    i = todo.popleft()
                    pending[pool.submit(turn, paths[i],budget)] = i
                if not pending:
                    break
                ready,_ = wait(pending,return_when=FIRST_COMPLETED)
                for job in ready:
                    i = pending.pop(job)
                    status, windows = job.result()
                    states[i] = status
                    done += 1
                    if status not in TERMINAL and windows < until:
                        todo.append(i)
                if monotonic()-last>15:
                    last = monotonic()
                    print(int(time()),done,dict(Counter(states)),flush=True)
        print("stopped",int(time()),done,dict(Counter(states)),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--until",type=int,choices=WINDOWS,default=100)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers outside 1..32")
    run(RUN,load_inputs(),args.workers,WINDOWS.index(args.until)+1)
