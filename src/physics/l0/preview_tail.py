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
    if np.any(target>256*2*np.pi/np.sqrt(1-rows[:,20])):
        raise ValueError('GPU horizon exceeds 256 P0')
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
    # Reuse only first exits already inside the new budget. Never advance
    # an old checkpoint whose physical time exceeds 256 periods.
    dest=ROOT/'tail_256.npz'
    if dest.exists() or (ROOT/'PAUSE').exists():
        return
    with np.load(ROOT/'tail_1000.npz') as old:
        ids=old['id']
        x=design()[ids]
        m=x[:,:3]
        end=256*2*np.pi/np.sqrt(1-m[:,2])
        a,b=old['coarse'],old['fine']
        prior=old['keep']&(a[:,21]<=end)&(b[:,21]<=end)
        retry=(~prior)&(b[:,24]>=0)&(b[:,21]<=end)
    t=perf_counter()
    s=state(x[retry])
    fine=np.zeros_like(b[retry])
    fine[:,:18]=s.reshape(-1,18)
    fine[:,18:21]=m[retry]
    fine[:,23]=.0015625
    fine[:,24]=-1
    fine=advance(compile_kernel(),fine,end[retry],2684416,ROOT/'extra_256.npz',ids[retry])
    I=inv(m[retry],s)
    ok=match(b[retry],fine)
    for tr in (b[retry],fine):
        y=tr[:,:18].reshape(-1,3,6)
        ok &= abs(inv(m[retry],y)-I).max(1)<=1e-8
        for i in np.flatnonzero(ok):
            if channel(np.c_[m[retry][i],y[i]])!=tr[i,24]:
                ok[i]=False
    keep=prior.copy()
    keep[retry]=ok
    final=np.full_like(b,np.nan)
    final[prior]=b[prior]
    final[keep & retry]=fine[ok]
    if np.any(final[keep,21]>end[keep]):
        raise ValueError('late candidate')
    save(dest,id=ids,keep=keep,fine=final,provisional=True,rechecked=retry)
    print('256 P0',len(ids),'retained',prior.sum(),'rechecked',retry.sum(),
          'new',ok.sum(),'seconds',round(perf_counter()-t,1),flush=True)


if __name__=='__main__':
    with h.single_writer(ROOT):
        main()
