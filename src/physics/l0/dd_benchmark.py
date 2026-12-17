"""Isolated CUDA DD benchmark, never a producer of MPFR labels."""
from decimal import Decimal as D, localcontext
from pathlib import Path
import json
import time
import sys
import numpy as np
import stream256 as s
from preview import Buffer, compile_kernel

ROOT = s.LOCAL/'dd_l4'
SOURCE = Path(__file__).with_name("dd_handoff.cu")
ETAS = (.22,.14)
BUDGET = 65536


def launch(kernel, a, steps):
    b = Buffer(a)
    try:
        kernel(((len(a)+63)//64,1),(64,1),b,len(a),steps)
        return b.read()
    finally:
        b.free()


def arithmetic(kernel):
    rng = np.random.default_rng(21301)
    a = np.zeros((512,46))
    a[:,:4] = rng.uniform(.5,2,(len(a),4))
    a[:,1:4:2] *= 2.**-56
    a[:128,2] = a[:128,0]
    a[128:256,2] = -a[128:256,0]
    ans = launch(kernel,a,0)
    worst = D(0)
    with localcontext() as c:
        c.prec = 90
        for row in ans:
            vals = [D.from_float(float(x)) for x in row[:14]]
            x,y,*got = [i+j for i,j in zip(vals[::2],vals[1::2])]
            for v,w in zip(got,(x+y,x-y,x*y,x/y,x.sqrt())):
                worst = max(worst,abs(v-w)/max(abs(w),D('1e-60')))
    print("arithmetic worst relative",float(worst),flush=True)
    assert worst < D('1e-29')


def initial(x):
    a = np.zeros((len(x),46))
    a[:,36:39] = x[:,:3]
    a[:,41] = 256*(2*np.pi/np.sqrt(1-x[:,2]))
    a[:,43] = -1
    a[:,45] = np.inf
    with localcontext() as c:
        c.prec = 80
        for row,v in zip(a,x):
            z = [D(t) for i,t in enumerate(s.e.initial(v)['s']) if i%7]
            row[:18] = list(map(float,z))
            row[18:36] = [float(q-D.from_float(float(h))) for q,h in zip(z,row[:18])]
    return a


def audit(kernel,x):
    arithmetic(kernel)
    a = initial(x[:256])
    a[:,42] = ETAS[0]
    one = launch(kernel,a.copy(),16)
    two = launch(kernel,launch(kernel,a.copy(),7),9)
    np.testing.assert_array_equal(one,two)
    assert np.all(one[:,43]==-1) and np.all(one[:,44]==16)
    print("16-step restart exact", flush=True)


def run(kernel,x):
    key = s.e.digest(SOURCE.read_bytes()+Path(__file__).read_bytes()+x.tobytes())
    path = ROOT/'tracks.npz'
    if path.exists():
        with np.load(path) as d:
            assert str(d['key'])==key
            a,elapsed = d['rows'],float(d['seconds'])
    else:
        a = np.tile(initial(x),(2,1))
        a[:,42] = np.repeat(ETAS,len(x))
        elapsed = 0.
    assert a.shape==(2*len(x),46)
    start = last = time.monotonic()
    while True:
        ids = np.flatnonzero((a[:,43]==-1)&(a[:,39]<a[:,41])&(a[:,44]<BUDGET))
        now = time.monotonic()
        paused = (s.ROOT/'PAUSE').exists() or (ROOT/'PAUSE').exists()
        if paused or not len(ids) or now-last>=30:
            assert np.all(a[:,39]<=a[:,41]) and np.all(a[:,44]<=BUDGET)
            s.save_npz(path,rows=a,key=key,seconds=elapsed+now-start)
            print(time.ctime(),"remaining",len(ids),"events",int((a[:,43]>=0).sum()),
                  "steps",int(a[:,44].sum()),"seconds",round(elapsed+now-start,1),flush=True)
            last=now
            if paused or not len(ids):
                return
        s.guard()
        steps = min(64 if len(ids)<4096 else 16,int(BUDGET-a[ids,44].max()))
        for offset in range(0,len(ids),4096):
            ix = ids[offset:offset+4096]
            a[ix] = launch(kernel,a[ix],steps)
            if (s.ROOT/'PAUSE').exists() or (ROOT/'PAUSE').exists():
                break


def main():
    s.reserve_cpu()
    s.guard()
    assert __debug__
    ROOT.mkdir(exist_ok=True)
    with s.h.single_writer(ROOT):
        with np.load(s.LOCAL/'nested_v1/train.npz') as d:
            x = d['x'][16384:65536]
        assert x.shape==(49152,12)
        for j in range(0,len(x),256):
            meta = json.loads((s.block_dir(j+16384)/'complete.json').read_text())
            assert meta['input_hash']==s.e.digest(x[j:j+256].tobytes())
        kernel = compile_kernel(SOURCE.read_bytes(),(b'--fmad=false',))
        audit(kernel,x)
        if '--run' in sys.argv:
            run(kernel,x)


if __name__=='__main__':
    main()
