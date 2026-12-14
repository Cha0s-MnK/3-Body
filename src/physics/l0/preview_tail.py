"""Data only. Extend unresolved FP64 previews, never publish reference labels."""
from pathlib import Path
from time import perf_counter
import os
import numpy as np
from early import LOCAL,channel,design,h
from preview import state,compile_kernel,match,Buffer
from preview_train import inv

ROOT=LOCAL/'fp64_preview'


def save(p,**values):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream,**values)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,p)


def advance(kernel,rows,target,limit,p,ids):
    if p.exists():
        with np.load(p) as d:
            if not np.array_equal(ids,d['id']) or not np.array_equal(rows[:,23],d['rows'][:,23]):
                raise ValueError(p)
            rows=d['rows']
    rows[:,22]=target
    loops=0
    while True:
        active=np.flatnonzero((rows[:,24]==-1)&(rows[:,21]<target)&(rows[:,25]<limit))
        if not len(active):
            break
        buf=Buffer(rows[active])
        try:
            kernel(((len(active)+63)//64,1),(64,1),buf,len(active),256)
            rows[active]=buf.read()
        finally:
            buf.free()
        loops+=1
        if loops%256==0 or (ROOT/'PAUSE').exists():
            save(p,id=ids,rows=rows)
            if (ROOT/'PAUSE').exists():
                raise SystemExit('Paused')
    save(p,id=ids,rows=rows)
    return rows


def main():
    with np.load(ROOT/'refinement.npz') as d:
        ids=d['id'][~d['keep']]
        coarse=d['fine'][~d['keep']]
    x=design()[ids]
    m=x[:,:3]
    start=state(x)
    I=inv(m,start)
    fine=np.zeros_like(coarse)
    fine[:,:18]=start.reshape(-1,18)
    fine[:,18:21]=m
    fine[:,23]=.003125
    fine[:,24]=-1
    if not np.array_equal(coarse[:,18:21],m) or not np.all(coarse[:,23]==.00625):
        raise ValueError('input mismatch')
    kernel=compile_kernel()
    for periods in (100,1000,10000):
        if periods==10000:
            # Standalone supplement, restricted to consistent 1000-period windows.
            paired=(coarse[:,24]==-1)&(fine[:,24]==-1)
            paired &= (coarse[:,21]>=coarse[:,22])&(fine[:,21]>=fine[:,22])
            paired &= abs(coarse[:,21]-fine[:,21])<=1e-5
            diff=(coarse[:,:18]-fine[:,:18]).reshape(-1,6,3)
            paired &= np.linalg.norm(diff,axis=2).max(1)<=1e-5
            for a in (coarse,fine):
                paired &= abs(inv(m,a[:,:18].reshape(-1,3,6))-I).max(1)<=1e-8
            ids,m,I,coarse,fine=[a[paired] for a in (ids,m,I,coarse,fine)]
            print('eligible for 10000',len(ids),flush=True)
        dest=ROOT/f'tail_{periods}.npz'
        if dest.exists():
            with np.load(dest) as d:
                if not np.array_equal(d['id'],ids):
                    raise ValueError(dest)
                coarse,fine=d['coarse'],d['fine']
            continue
        if (ROOT/'PAUSE').exists():
            return
        t=perf_counter()
        end=periods*2*np.pi/np.sqrt(1-m[:,2])
        cap=262144*(periods//100)
        coarse=advance(kernel,coarse,end,cap,ROOT/f'coarse_{periods}.npz',ids)
        fine=advance(kernel,fine,end,cap*2,ROOT/f'fine_{periods}.npz',ids)
        ok=match(coarse,fine)
        for a in (coarse,fine):
            s=a[:,:18].reshape(-1,3,6)
            ok &= abs(inv(m,s)-I).max(1)<=1e-8
            for i in np.flatnonzero(ok):
                if channel(np.c_[m[i],s[i]])!=a[i,24]:
                    ok[i]=False
        save(dest,id=ids,keep=ok,coarse=coarse,fine=fine,provisional=True)
        print(periods,len(ids),ok.sum(),round(perf_counter()-t,1),flush=True)


if __name__=='__main__':
    with h.single_writer(ROOT):
        main()
