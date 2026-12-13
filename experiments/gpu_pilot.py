"""Run from the ZIP directory with absolute output folder as argument."""
import sys
from pathlib import Path
import time
from gpu_rk import Compile,SolveGPU
from audit_endpoints import Load,States,Norm
from freeze_v2 import generate
import numpy as np


def Agree(a,b,x,eps):
    s,t,k = a[:3]
    v,w,j = b[:3]
    return ((k>=0)&(k==j)&(abs(t-w)*np.sqrt(1-x[:,2])<=eps*2*np.pi)
            &(Norm(s[:,:,:3]-v[:,:,:3]).max(1)<=eps)
            &(Norm(s[:,:,3:]-v[:,:,3:]).max(1)<=.1*eps))


if __name__=='__main__':
    out = Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=True)
    _,_,_,x,y,k,train,val,test = Load()
    _,truth,_,_ = States(x,y,k)
    pilot = np.array([generate(2026121301,i)['x12'] for i in range(32768)])
    features = np.vstack([x,pilot])
    assert len(np.unique(features.round(9),axis=0))==len(features)
    q = Compile()
    for name,X in [('val',x[val]),('test',x[test]),('pilot',pilot)]:
        results = []
        for eta,limit in [(.1,4096),(.05,8192)]:
            start = time.perf_counter()
            r = SolveGPU(q,X,eta,limit)
            print(name,eta,len(X),(r[2]>=0).sum(),r[3].sum(),round(time.perf_counter()-start,3),flush=True)
            results.append(r)
        a,b = results
        keep = Agree(a,b,X,.01)&(a[4]<1e-5)&(b[4]<1e-5)
        if name!='pilot':
            mask = val if name=='val' else test
            ref = truth[mask],y[mask,0],k[mask]
            strict = Agree(b,ref,X,1)
            print('strict',strict.sum(),'kept',keep.sum(),'strict kept',(keep&strict).sum())
        else:
            print('surrogates',keep.sum())
            np.savez(out/'gpu_pilot.npz',x=X,s=b[0],t=b[1],k=b[2],keep=keep,drift=b[4],steps=b[3])
