"""Secondary combination of reflected physics training and economical integration."""
import csv
import numpy as np
from blind_economy import grid,Compile,SolveGPU
from blind_route import OUT,SEEDS,N,SOURCE,sub,prediction,fit
from blind_score import feasible,reference,integrate,replace,Norm


def run():
    kernel=Compile()
    d=np.load(SOURCE/"prepared.npz")
    val=d["split"]==0
    ref=d["m"][val],d["k"][-len(val):][val],d["t"][val],d["truth"][val]
    a=[prediction(np.load(OUT/f"frame_phys{s}.npz"),"raw") for s in SEEDS]
    dispersion=[np.std(np.stack(z),axis=0) for z in zip(*a)]
    full=np.load(OUT/"medium.npz")
    for seed,b in zip(SEEDS,a):
        d=np.load(OUT/f"pred{seed}.npz")
        x=d["x"]
        corrected,ok=grid(x,b)
        k,t,u,r=corrected
        y=feasible(*ref,*sub(corrected,slice(N)))
        g=d["gate"]
        outer=dispersion[3]
        X=np.c_[g[:,1:],1-g.max(1),k!=2,~ok,np.log(t),np.log(Norm(r[:,3:])),
                np.log(.001+dispersion[1]),np.log(.001+Norm(outer[:,:3])),
                np.log(.001+Norm(outer[:,3:])),np.log(.001+Norm(r[:,3:]-b[3][:,3:]))]
        score=fit(X,y)
        score[(g.argmax(1)==2)|~ok]=-1
        threshold=np.quantile(score[:N],.6)
        ask=score<=threshold
        ids=np.flatnonzero(ask[N:])+N
        for name,v in zip(("s","t","k","cost","drift"),SolveGPU(kernel,x[ids],.05,32768)):
            np.testing.assert_array_equal(v,full[name][ids])
        np.savez(OUT/f"combined{seed}.npz",ok=ok,ask=ask,score=score,threshold=threshold,
                 **{f"a{i}":v for i,v in enumerate(corrected)})
        print(seed,y.sum(),threshold,len(ids),flush=True)


def summary():
    with (OUT/"combined.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("split,seed,group,n,grid_ok,grid_pass,requests,misses,combined_pass,steps,all_draws,all_requests,all_steps".split(","))
        for test in (False,True):
            rows,k,t,truth,long=reference(test)
            z=slice(N,None) if test else slice(N)
            costs=np.load(OUT/"medium.npz")["cost"][z]
            for seed in SEEDS:
                d=np.load(OUT/f"combined{seed}.npz")
                x=np.load(OUT/f"pred{seed}.npz")["x"][rows]
                a=sub(prediction(d,"a"),rows)
                b,hit,step=integrate(a,x,rows,"medium")
                q=d["ask"][rows]
                ref=x[:,:3],k,t,truth
                nn=feasible(*ref,*a)
                mix=feasible(*ref,*replace(a,q,sub(b,q)))&(~q|hit)
                assert np.all(q|d["ok"][rows])
                for label,g in dict(all=k>=0,exchange=k!=2,retained=k==2,long=long,ex_short=(k!=2)&~long).items():
                    w.writerow(["test" if test else "val",seed,label,g.sum(),sum(g&d["ok"][rows]),sum(g&nn),
                                sum(g&q),sum(g&q&~hit),sum(g&mix),step[g&q].sum(),len(costs),
                                d["ask"][z].sum(),costs[d["ask"][z]].sum()])


if __name__=="__main__":
    run()
    if (OUT/"long.npz").exists():
        summary()
