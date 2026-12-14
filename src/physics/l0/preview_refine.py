"""Refine only rejected GPU candidates without touching reference data."""
from time import perf_counter
import numpy as np
from early import LOCAL,channel,design
from preview import state,integrate,compile_kernel,match
from preview_train import inv

if __name__=='__main__':
    root=LOCAL/'fp64_preview'
    x=design()
    with np.load(root/'screen.npz') as d:
        ids=np.flatnonzero(~d['keep'])
    k=compile_kernel()
    sample=x[ids]
    m=sample[:,:3]
    I=inv(m,state(sample))
    tracks=[]
    keep=np.ones(len(ids),bool)
    for eta,limit in [(.0125,131072),(.00625,262144)]:
        start=perf_counter()
        a=integrate(k,sample,eta,limit)
        print(eta,len(ids),perf_counter()-start,(a[:,24]>=0).sum(),a[:,25].sum(),flush=True)
        s=a[:,:18].reshape(-1,3,6)
        keep &= abs(inv(m,s)-I).max(1)<=1e-8
        for i in np.flatnonzero(keep&(a[:,24]>=0)):
            if channel(np.c_[m[i],s[i]])!=a[i,24]:
                keep[i]=False
        tracks.append(a)
    keep &= match(*tracks)
    print('recovered',keep.sum(),'long',sum(keep&(a[:,21]*np.sqrt(1-m[:,2])>=20*np.pi)))
    np.savez(root/'refinement.npz',id=ids,keep=keep,coarse=tracks[0],fine=tracks[1])
