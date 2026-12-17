"""Continuous, data-only nested MPFR generation starting at ID 16384."""
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import l1
from l1 import h, e, LOCAL

ROOT = LOCAL / "stream256"
FIRST = 16384
BLOCK = 256
RESERVE = 12 * 2**30
sys.path.insert(0, str(e.ROOT / "data/generation"))
sys.path.insert(0, str(LOCAL / "torchlib"))


def level(i):
    return (i.bit_length() - 9) // 2 + 1


def guard():
    if not l1.data_only() or not (LOCAL / "early_handoff/PAUSE").exists():
        raise RuntimeError("Data-only flags missing")
    if (ROOT / "PAUSE").exists():
        raise SystemExit("Paused")
    if shutil.disk_usage(LOCAL).free < RESERVE:
        raise RuntimeError("Low space: retain 12 GiB for checkpoints and system")


def reserve_cpu():
    """Share one CPU set across stream drivers and all inherited workers."""
    if os.name == "nt":
        import ctypes as c
        api = c.WinDLL("kernel32", use_last_error=True)
        proc = c.c_void_p(-1)
        allowed, system = c.c_size_t(), c.c_size_t()
        if not api.GetProcessAffinityMask(proc,c.byref(allowed),c.byref(system)):
            raise c.WinError(c.get_last_error())
        bits = [1 << i for i in range(system.value.bit_length()) if system.value >> i & 1]
        count = max(1, len(bits)*3//4)
        mask = allowed.value & sum(bits[-count:])
        if not mask or not api.SetProcessAffinityMask(proc,c.c_size_t(mask)):
            raise RuntimeError("Cannot reserve CPU capacity")
        return mask.bit_count()
    return max(1,(os.cpu_count() or 1)*3//4)


def setup():
    reserve_cpu()
    if not __debug__:
        raise RuntimeError("Assertions required")
    ROOT.mkdir(exist_ok=True)
    guard()
    import torch
    import nested_v1 as n
    torch.set_num_threads(1)
    with np.load(LOCAL / "nested_v1/train.npz") as d:
        x = d["x"]
        assert x.shape == (65536, 12)
        assert e.digest(np.rint(x*1e9).astype("<i8").tobytes()) == (
            "256c3e0debb4bdb82302bdfe8e9f7d7503f3deb74f9be7f1ab05df4e96eeb69a")
        assert np.array_equal(n.draw(21301, 16), d["u"])
        for start in range(FIRST, len(x), FIRST):
            np.testing.assert_array_equal(inputs(start), x[start:start+FIRST])


@lru_cache(maxsize=3)
def inputs(start):
    import nested_v1 as n
    assert start >= FIRST and start % FIRST == 0
    q = n.SobolEngine(9, scramble=True, seed=21301).fast_forward(start)
    u = q.draw(FIRST, dtype=n.float64).numpy()
    assert ((u > 0) & (u < 1)).all()
    return n.states(u)


def block_dir(start):
    return ROOT / f"L{level(start)}" / str(start)


def outcome(r):
    if r["status"] == "exit":
        a,b = r["tracks"][-2:]
        assert a["status"] == b["status"] == "event" and h.check(r["start"],a,b)[0]
        p = b["current"]
        assert 0 < float(p["t"]) <= 256*r["period"]
        if l1.channel(e.matrix(p)) != p["k"]:
            return "boundary"
        return "exit"
    if r["status"] == "review" and len(r["tracks"]) == 4:
        return "review"
    if r["status"] == "pending" and r["horizon"] == 256:
        return "pending"
    return None


def retry_checkpoint(save, path, record):
    # A concurrent Windows reader can temporarily prevent atomic replacement.
    for attempt in range(7):
        try:
            return save(path, record)
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(.05 * 2**attempt)


def advance(job):
    path,r = job
    if r["status"] == "review":
        r["tracks"].append(e.fresh(r["start"]))
    if r["status"] == "pending":
        r["target"] = 256
    window = r["target"]
    assert window in (100,256)
    tiers = 2 if window == 100 and len(r["tracks"]) == 2 else 4
    status = l1.process((path,r,window,tiers))
    if status in ("paused","error"):
        raise RuntimeError((path,status))
    return outcome(r)


def save_npz(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seal(start,key):
    folder = block_dir(start)
    rows, labels = [], []
    base = start // FIRST * FIRST
    x = inputs(base)[start-base:start-base+BLOCK]
    for j,v in enumerate(x):
        r = h.read(folder / f"train_{start+j}.json")
        assert (r["id"],r["key"],r["start"]) == (start+j,key,e.initial(v))
        assert all(float(t["current"]["t"]) <= 256*r["period"] for t in r["tracks"])
        status = outcome(r)
        assert status
        rows.append(status)
        if status == "exit":
            p = r["tracks"][-1]["current"]
            labels.append((j, p["k"], float(p["t"]), r["period"], e.matrix(p)[:,1:]))
    dest = folder / "snapshot.npz"
    ix = np.array([a[0] for a in labels],dtype=int)
    save_npz(dest, id=start+ix, x=x[ix], k=np.array([a[1] for a in labels],dtype=int),
             dt=np.array([a[2] for a in labels]),period=np.array([a[3] for a in labels]),
             state=np.array([a[4] for a in labels]).reshape(-1,3,6),
             all_id=start+np.arange(BLOCK),status=np.array(rows))
    with np.load(dest) as d:
        counts = Counter(rows)
        counts["long"] = int(sum(d["dt"] >= 10*d["period"]))
        counts["bound"] = int(sum((d["k"] >= 4) & (d["k"] <= 6)))
    e.atomic(folder / "complete.json",dict(key=key,start=start,counts=counts,
             input_hash=e.digest(x.tobytes()),sha256=e.digest(dest.read_bytes())))
    print("sealed",level(start),start,counts,flush=True)


def run(workers):
    guard()
    h.DIR = l1.DIR = ROOT
    e.EXE = h.BIN
    key = e.digest((str(e.identity())+str(e.TIERS)+e.digest(Path(h.__file__).read_bytes())).encode())
    assert key == json.loads((LOCAL/"handoff_l3_v1/complete_256_4.json").read_text())["key"]
    fresh,tail = deque(),deque()
    active,remaining = {},{}
    start = FIRST
    last = 0
    with ThreadPoolExecutor(workers) as pool:
        while True:
            guard()
            while not fresh and len(remaining)<12 and len(tail)<BLOCK:
                folder = block_dir(start)
                folder.mkdir(parents=True,exist_ok=True)
                done = folder/"complete.json"
                if done.exists():
                    meta = json.loads(done.read_text())
                    assert (meta["key"],meta["start"]) == (key,start)
                    assert e.digest((folder/"snapshot.npz").read_bytes()) == meta["sha256"]
                    start += BLOCK
                    continue
                remaining[start] = 0
                base = start//FIRST*FIRST
                for i in range(start,start+BLOCK):
                    p = folder/f"train_{i}.json"
                    x = inputs(base)[i-base]
                    initial = e.initial(x)
                    period = float(2*np.pi/np.sqrt(1-x[2]))
                    if p.exists():
                        r = h.read(p)
                        assert (r["id"],r["key"],r["start"],r["period"]) == (i,key,initial,period)
                        if outcome(r):
                            continue
                    else:
                        r = dict(id=i,split="train",start=initial,period=period,key=key,
                                 tracks=[e.fresh(initial),e.fresh(initial)],seconds=0.,
                                 audit=[],horizon=0,target=100,status="queued")
                    queue = tail if r["horizon"] or len(r["tracks"])>2 else fresh
                    queue.append((p,r))
                    remaining[start] += 1
                if not remaining[start]:
                    seal(start,key)
                    del remaining[start]
                start += BLOCK
            while len(active)<workers and (fresh or tail):
                use_tail = bool(tail and (not fresh or sum(active.values()) < workers*2//3))
                job = (tail if use_tail else fresh).popleft()
                f = pool.submit(advance,job)
                f.job = job
                active[f] = use_tail
            if time.monotonic()-last > 15:
                print(time.ctime(),"next",start,"open",remaining,"fresh",len(fresh),
                      "tail",len(tail),"active",len(active),flush=True)
                last = time.monotonic()
            finished,_ = wait(active,timeout=5,return_when=FIRST_COMPLETED)
            for f in finished:
                del active[f]
                if f.result() is None:
                    tail.append(f.job)
                    continue
                block = f.job[1]["id"]//BLOCK*BLOCK
                remaining[block] -= 1
                if not remaining[block]:
                    seal(block,key)
                    del remaining[block]


if __name__ == "__main__":
    setup()
    with h.single_writer(ROOT):
        from functools import partial
        h.save = partial(retry_checkpoint, h.save)
        run(max(1,min(28,reserve_cpu()-2)))
