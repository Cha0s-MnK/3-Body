"""Fit reliability on archived validation only. Launch selective and full controls."""
from pathlib import Path
import numpy as np
from gpu_rk import Compile,SolveGPU
from phase_advance import SOURCE
from audit_endpoints import Norm
from free_phase import feasible

OUT=Path("local/blind")
SEEDS=(42,73,104)
N=278


def prediction(d,name):
    return tuple(d[name+str(i)] for i in range(4))


def sub(a,g):
    return tuple(z[g] for z in a)


def reliability(d,ensemble):
    k,t,u,r=prediction(d,"project")
    m=d["x"][:,:3]
    g,p=d["gate"],d["pair"]
    a=1/(2/Norm(u[:,:3])-Norm(u[:,3:])**2/(1-m[np.arange(len(m)),k]))
    _,times,_,outer=ensemble
    disp=np.std(outer,axis=0)
    return np.c_[g[:,1:],1-g.max(1),1-p.max(1),k!=2,~d["ok"],
                 np.log(t),np.log(a),np.log(Norm(r[:,3:])),
                 np.log(.001+np.std(np.log(times),axis=0)),
                 np.log(.001+Norm(disp[:,:3])),np.log(.001+Norm(disp[:,3:])),
                 np.log(.001+Norm(r[:,3:]-d["physics3"][:,3:]))]


def fit(X,y):
    # Fixed ridge penalty. The intercept is unpenalized.
    X=(X-X[:N].mean(0))/np.maximum(1e-6,X[:N].std(0))
    X=np.c_[np.ones(len(X)),X.clip(-5,5)]
    Z=X[:N]
    w=np.zeros(X.shape[1])
    reg=np.eye(len(w))*4
    reg[0,0]=0
    for _ in range(20):
        p=1/(1+np.exp(-Z@w))
        w-=np.linalg.solve((Z.T*(p*(1-p)))@Z+reg,Z.T@(p-y)+reg@w)
    return 1/(1+np.exp(-X@w))


def plan():
    d=np.load(SOURCE/"prepared.npz")
    v=d["split"]==0
    assert v.sum()==N
    ref=(d["m"][v],d["k"][-len(v):][v],d["t"][v],d["truth"][v])
    files=[np.load(OUT/f"pred{s}.npz") for s in SEEDS]
    ensemble=[np.stack(parts) for parts in zip(*(prediction(z,"project") for z in files))]
    x=files[0]["x"]
    np.testing.assert_array_equal(x[:N,:3],ref[0])
    for seed,z in zip(SEEDS,files):
        np.testing.assert_array_equal(x,z["x"])
        y=feasible(*ref,*sub(prediction(z,"project"),slice(N)))
        score=fit(reliability(z,ensemble),y)
        long=z["gate"].argmax(1)==2
        score[long]=-1
        # Fix three operating points from validation. No test quantiles.
        cuts=np.quantile(score[:N],[.4,.6,.8])
        masks=np.column_stack((long,score[:,None]<=cuts))
        assert masks[long].all()
        np.savez(OUT/f"plan{seed}.npz",ask=masks,score=score,cuts=cuts)
        print(seed,cuts,masks[:N].sum(0),masks[N:].sum(0),flush=True)
    return x


def cascade(kernel,x):
    s,t,k,cost,drift=SolveGPU(kernel,x,.05,32768)
    retry=(k<0)|(t*np.sqrt(1-x[:,2])>=20*np.pi)|(drift>1e-5)
    if retry.any():
        ss,tt,kk,cc,dd=SolveGPU(kernel,x[retry],.00625,262144)
        cost[retry]+=cc
        s[retry],t[retry],k[retry],drift[retry]=ss,tt,kk,dd
    return dict(s=s,t=t,k=k,cost=cost,drift=drift,retry=retry)


if __name__=="__main__":
    x=plan()
    kernel=Compile()
    # Execute the primary route on each actual selected batch, including all draws.
    for seed in SEEDS:
        ids=np.flatnonzero(np.load(OUT/f"plan{seed}.npz")["ask"][N:,2])+N
        result=cascade(kernel,x[ids])
        np.savez(OUT/f"actual{seed}.npz",ids=ids,**result)
        print(seed,len(ids),result["retry"].sum(),flush=True)
    allrows=cascade(kernel,x)
    np.savez(OUT/"cascade.npz",**allrows)
    for seed in SEEDS:
        with np.load(OUT/f"actual{seed}.npz") as d:
            for key in allrows:
                np.testing.assert_array_equal(d[key],allrows[key][d["ids"]])
    for name,radius,eta,limit in [("fine",20,.00625,262144),("medium",20,.05,32768),
                                  ("switch",5,.1,4096)]:
        s,t,k,cost,drift=SolveGPU(Compile(radius),x,eta,limit)
        np.savez(OUT/f"{name}.npz",s=s,t=t,k=k,cost=cost,drift=drift)
        print(name,(k>=0).sum(),cost.sum(),flush=True)
