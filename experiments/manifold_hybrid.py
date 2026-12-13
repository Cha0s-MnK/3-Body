"""End-to-end timings of the previous combined policy and two new policies."""
from time import perf_counter
import csv
import numpy as np
import torch
from manifold_predict import RUN,Predictor,OUT,Norm,Features,geometry
from blind_route import N,SEEDS
from blind_economy import grid
from blind_predict import get_inputs
from blind_score import reference,feasible,replace,sub
from stage_clock import Compile,solve,finish,SolveGPU

MODES=("previous","split16","joint16","joint_stage")


def classifier(X,y):
    mean,std=X.mean(0),np.maximum(1e-6,X.std(0))
    def features(x):
        return np.c_[np.ones(len(x)),((x-mean)/std).clip(-5,5)]
    Z=features(X)
    w=np.zeros(Z.shape[1])
    reg=4*np.eye(len(w))
    reg[0,0]=0
    for _ in range(20):
        p=1/(1+np.exp(-Z@w))
        w-=np.linalg.solve((Z.T*(p*(1-p)))@Z+reg,Z.T@(p-y)+reg@w)
    return lambda x:1/(1+np.exp(-features(x)@w))


def propose(models,i,x,mode):
    name={"previous":"frame_phys","split16":"separate"}.get(mode,"joint")
    outs=[m.predict(x,name) for m in models]
    proposals=[tuple(o[key] for key in ("k","t","u","r")) for o in outs]
    a=proposals[i]
    _,dt,_,dr=[np.std(np.stack(z),axis=0) for z in zip(*proposals)]
    net=models[i]
    F,_=Features(x,"orbit")
    raw=((F-net.mean)/net.std).astype("f")*net.std+net.mean
    logits=net.forward("gate",np.c_[raw,geometry(raw)])[:,:3]
    g=np.exp(logits-logits.max(1,keepdims=True))
    g/=g.sum(1,keepdims=True)
    if mode=="previous":
        b,ok=grid(x,a)
    else:
        b=a
        ok=(outs[i]["retry"]==0)&~outs[i]["clip"]
    k,t,u,r=b
    feat=np.c_[g[:,1:],1-g.max(1),k!=2,~ok,np.log(t),np.log(Norm(r[:,3:])),
               np.log(.001+dt),np.log(.001+Norm(dr[:,:3])),np.log(.001+Norm(dr[:,3:])),
               np.log(.001+Norm(r[:,3:]-a[3][:,3:]))]
    return b,feat,(g.argmax(1)==2)|~ok


def calibrate(models,i,x,mode):
    _,k,t,s,_=reference(False)
    a,X,force=propose(models,i,x,mode)
    clf=classifier(X,feasible(x[:,:3],k,t,s,*a))
    threshold=np.quantile(np.where(force,-1,clf(X)),.6)
    return lambda z,mask: mask|(clf(z)<=threshold)


def predict(models,i,x,kernels,mode,decision):
    a,X,force=propose(models,i,x,mode)
    ask=decision(X,force)
    ids=np.flatnonzero(ask)
    y=x[ids]
    if mode=="previous":
        s,t,k,c,_=SolveGPU(kernels[20],y,.05,32768)
        d=dict(s=s,t=t,k=k,steps=c,switch=np.where(k<0,0,20))
    else:
        d=solve(kernels,y,.05,16384,mode=="joint_stage",.0003)
    b=finish(y,d)
    z=replace(a,ids[b["ids"]],tuple(b[key] for key in ("k","t","u","r")))
    return z,ask,ask&np.isin(np.arange(len(x)),ids[d["k"]<0]),sum(d["steps"])


if __name__=="__main__":
    allx=get_inputs()
    x=allx[N:]
    kernels={r:Compile(r) for r in (5,10,20)}
    models=[Predictor(seed) for seed in SEEDS]
    rows,k,t,truth,long=reference(True)
    rows-=N
    ref=x[rows,:3],k,t,truth
    with (RUN/"hybrid.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("seed,run,model,seconds,requests,steps,missing,free,exchange,retained,long".split(","))
        for i,seed in enumerate(SEEDS):
            decisions={name:calibrate(models,i,allx[:N],name) for name in MODES}
            for rnd in range(4):
                for mode in np.random.default_rng(seed+rnd).permutation(MODES):
                    torch.cuda.synchronize()
                    start=perf_counter()
                    a,ask,miss,cost=predict(models,i,x,kernels,mode,decisions[mode])
                    torch.cuda.synchronize()
                    elapsed=perf_counter()-start
                    ok=feasible(*ref,*sub(a,rows))&~miss[rows]
                    if mode=="previous":
                        old=np.load(OUT/f"combined{seed}.npz")
                        np.testing.assert_array_equal(ask,old["ask"][N:])
                        assert ok.sum()==[592,599,605][i]
                    w.writerow([seed,rnd,mode,elapsed,ask.sum(),cost,miss[rows].sum(),ok.sum(),
                                sum(ok&(k!=2)),sum(ok&(k==2)),sum(ok&long)])
                    fp.flush()
            print(seed,flush=True)
