"""FP64 event integration with per-row budgets and optional crossing checks."""
import numpy as np
from stage_gpu import Compile,Buffer,Step,Com,roots,Jacobi


def batch(kernel,x,limit=16384,eta=.05,accept=None):
    n=len(x)
    m=x[:,:3]
    z=np.zeros((n,1))
    initial=Com(m,np.c_[x[:,3],z,z,x[:,6:9]],np.c_[x[:,4:6],z,x[:,9:]])
    step=np.broadcast_to(np.asarray(eta),(n,))[:,None]
    state=np.c_[initial.reshape(n,18),m,z,200*np.pi/np.sqrt(1-m[:,2]),step,z,z]
    out=np.full((n,14),np.nan)
    out[:,0]=-1
    steps=np.zeros(n,int)
    ids=np.arange(n)
    while len(ids):
        budget=np.minimum(1024,limit-steps[ids])
        state[:,25]=budget
        buf=Buffer(state)
        kernel(((len(ids)+127)//128,1),(128,1),buf,len(ids),1024)
        state=buf.read()
        buf.free()
        steps[ids]+=budget-state[:,25].astype(int)
        hit=np.flatnonzero(state[:,24]>0)
        if len(hit):
            rows=ids[hit]
            a=state[hit,:18].reshape(-1,3,6)
            h=state[hit,24]
            b=Step(a,m[rows],h)
            i,k,s,dt=roots(a,b,m[rows],h,20)
            j=rows[i]
            u,r=Jacobi(s,m[j],k)
            if accept is not None:
                keep_event=accept(m[j],k,u,r)
                j,i,k,u,r,dt=[z[keep_event] for z in (j,i,k,u,r,dt)]
            out[j]=np.c_[k,(state[hit[i],21]+dt)*np.sqrt(1-m[j,2])/(2*np.pi),u,r]
            state[hit,:18]=b.reshape(-1,18)
            state[hit,21]+=h
            steps[rows]+=1
        keep=(steps[ids]<limit)&(state[:,21]<state[:,22])&(out[ids,0]<0)
        state,ids=state[keep],ids[keep]
    assert steps.max(initial=0)<=limit
    return out,steps
