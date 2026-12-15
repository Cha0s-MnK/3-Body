"""Independent FP64 screening. Stay one nested level ahead of MPFR."""
import time
import numpy as np
import stream256 as s
from preview import compile_kernel, state, match
from preview_train import inv
import preview_tail as gpu


def screen(kernel, start, folder):
    x = s.inputs(start)
    ids = np.arange(start,start+len(x))
    m = x[:,:3]
    initial = state(x)
    ref = inv(m,initial)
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
    keep = match(*tracks)
    for a in tracks:
        z = a[:,:18].reshape(-1,3,6)
        keep &= np.abs(inv(m,z)-ref).max(1) <= 1e-8
        for i in np.flatnonzero(keep):
            if s.l1.channel(np.c_[m[i],z[i]]) != a[i,24]:
                keep[i] = False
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
    with s.h.single_writer(base):
        start = s.FIRST
        kernel = None
        while True:
            s.guard()
            if not (s.ROOT/f"L{s.level(start)-1}").exists() and s.level(start)>5:
                time.sleep(60)
                continue
            folder = base/str(start)
            folder.mkdir(exist_ok=True)
            if not (folder/"complete.json").exists():
                if kernel is None:
                    kernel = compile_kernel()
                screen(kernel,start,folder)
            start += s.FIRST


if __name__ == "__main__":
    main()
