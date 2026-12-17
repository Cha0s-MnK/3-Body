"""Continuous FP64 candidates, independent of the MPFR reference queue."""
from concurrent.futures import ThreadPoolExecutor
import shutil
import time
import numpy as np
import stream256 as s
from preview import compile_kernel, state, match
from preview_train import inv
import preview_tail as gpu


GPU_RESERVE = 48 * 2**30  # Leave room for MPFR even when previews run far ahead.


def integrate(kernel, start, folder):
    x = s.inputs(start)
    ids = np.arange(start,start+len(x))
    m = x[:,:3]
    initial = state(x)
    end = 256 * (2*np.pi/np.sqrt(1-m[:,2]))
    tracks = []
    for j,eta in enumerate((.025,.0125)):
        s.guard()
        rows = np.zeros((len(x),26))
        rows[:,:18] = initial.reshape(-1,18)
        rows[:,18:21] = m
        rows[:,23:25] = eta,-1
        rows = gpu.advance(kernel,rows,end,262144 << j,folder/f"tier{j}.npz",ids)
        assert np.all(rows[:,21] <= end)
        tracks.append(rows)
    return start, folder, x, ids, tracks


def verify(start, folder, x, ids, tracks):
    m = x[:,:3]
    ref = inv(m,state(x))
    keep = match(*tracks)
    for a in tracks:
        z = a[:,:18].reshape(-1,3,6)
        keep &= np.abs(inv(m,z)-ref).max(1) <= 1e-8
        for i in np.flatnonzero(keep):
            if s.l1.channel(np.c_[m[i],z[i]]) != a[i,24]:
                keep[i] = False
    s.guard()
    s.save_npz(folder/"screen.npz",id=ids,keep=keep)
    meta = dict(start=start,level=s.level(start),n=len(x),keep=int(keep.sum()),
                input_hash=s.e.digest(x.tobytes()),cap=256)
    s.e.atomic(folder/"complete.json",meta)
    print(time.ctime(),meta,flush=True)


def main():
    s.setup()
    gpu.ROOT = s.ROOT
    base = s.ROOT/"gpu"
    base.mkdir(exist_ok=True)
    with s.h.single_writer(base), ThreadPoolExecutor(max_workers=1) as verifier:
        start = s.FIRST
        kernel = None
        pending = None
        while True:
            s.guard()
            folder = base/str(start)
            if not (folder/"complete.json").exists():
                if shutil.disk_usage(s.LOCAL).free < GPU_RESERVE:
                    if pending is not None:
                        pending.result()
                        pending = None
                    print(time.ctime(), "GPU waiting for 48 GiB free", flush=True)
                    time.sleep(15)
                    continue
                folder.mkdir(exist_ok=True)
                if kernel is None:
                    kernel = compile_kernel()
                print(time.ctime(), "CUDA", s.level(start), start, flush=True)
                result = integrate(kernel,start,folder)
                # Overlap host checks with the next CUDA block, with bounded memory.
                if pending is not None:
                    pending.result()
                pending = verifier.submit(verify,*result)
            start += s.FIRST


if __name__ == "__main__":
    main()
