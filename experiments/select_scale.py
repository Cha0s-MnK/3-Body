"""Timed all-input throughput. Host arrays in, host Jacobi outputs and status out."""
from time import perf_counter
import csv
import numpy as np
import torch
from select_gate import ROOT,SEEDS,Predictor,propose,calibrate
from stage_gpu import Compile,Buffer,Step,Com,roots,Jacobi,solve
from stage_clock import finish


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


def predict(mode,x,models,clf,kernel):
    if mode=="full":
        a,steps=batch(kernel,x)
        return a,steps.sum(),len(x)
    if mode=="net":
        p=models[0].predict(x,"separate")
        return np.c_[p["k"],p["t"],p["u"],p["r"]],0,0
    pred,X,reject=propose(models,x)
    use=reject|(clf(X)<float(mode))
    a=np.column_stack(pred)
    a[use],steps=batch(kernel,x[use])
    return a,steps.sum(),use.sum()


def run():
    x=np.load(ROOT/"inputs.npy")
    start=perf_counter()
    kernel=Compile(per_row=True)
    models=[Predictor(seed) for seed in SEEDS]
    clf,cuts,_,_=calibrate(models)
    sample=x[:1000]
    check=finish(sample,solve({20:Compile()},sample,.05,16384,False))
    same,steps=batch(kernel,sample)
    np.testing.assert_array_equal(steps,check["steps"])
    np.testing.assert_array_equal(np.flatnonzero(same[:,0]>=0),check["ids"])
    np.testing.assert_allclose(same[check["ids"]],np.column_stack([check[z] for z in ("k","t","u","r")]),rtol=1e-9,atol=1e-10)
    print("setup and parity",perf_counter()-start,flush=True)
    with (ROOT/"scale.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("n,run,mode,seconds,per_second,requested,steps,returned".split(","))
        for n,reps in [(10000,3),(100000,2),(1000000,1)]:
            for trial in range(reps):
                for mode in ("net","full","0.9","0.5"):
                    torch.cuda.synchronize()
                    start=perf_counter()
                    out=np.empty((n,14))
                    req=steps=0
                    for i in range(0,n,50000):
                        end=min(n,i+50000)
                        out[i:end],cost,q=predict(mode,x[i:end],models,clf,kernel)
                        req+=q
                        steps+=cost
                    torch.cuda.synchronize()
                    seconds=perf_counter()-start
                    valid=out[:,0]>=0
                    assert np.isfinite(out[valid]).all()
                    row=[n,trial,mode,seconds,n/seconds,req,steps,valid.sum()]
                    w.writerow(row)
                    fp.flush()
                    print(*row,flush=True)
                    if trial==0 and n==1000000:
                        np.save(ROOT/f"outputs_{mode}.npy",out)


if __name__=="__main__":
    run()
