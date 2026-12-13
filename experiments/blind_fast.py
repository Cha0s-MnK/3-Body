"""Secondary low-cost policy. Skip the coarse pass for predicted long events."""
import csv
from time import perf_counter
import numpy as np
from blind_route import OUT,N,SEEDS,Compile,SolveGPU
from blind_score import reference,sub,prediction,replace,feasible,Jacobi


def solve(kernel,x,request,long):
    start=perf_counter()
    coarse=request&~long
    fine=request&long
    k=np.full(len(x),-1)
    s=np.full((len(x),3,6),np.nan)
    t=np.full(len(x),np.nan)
    steps=np.zeros(len(x),int)
    drift=np.full(len(x),np.nan)
    if coarse.any():
        s[coarse],t[coarse],k[coarse],steps[coarse],drift[coarse]=SolveGPU(kernel,x[coarse],.1,4096)
    fine|=coarse&((k<0)|(t*np.sqrt(1-x[:,2])>=20*np.pi)|(drift>1e-5))
    if fine.any():
        ss,tt,kk,cc,dd=SolveGPU(kernel,x[fine],.05,32768)
        s[fine],t[fine],k[fine],drift[fine]=ss,tt,kk,dd
        steps[fine]+=cc
    return dict(k=k,s=s,t=t,steps=steps,coarse=coarse,fine=fine,drift=drift,
                request=request,seconds=perf_counter()-start)


def run():
    kernel=Compile()
    for seed in SEEDS:
        x=np.load(OUT/f"pred{seed}.npz")["x"][N:]
        plan=np.load(OUT/f"plan{seed}.npz")["ask"][N:]
        grid=np.load(OUT/f"grid{seed}.npz")
        if seed==SEEDS[0]:
            a=solve(kernel,x,np.ones(len(x),bool),np.zeros(len(x),bool))
            np.savez(OUT/"fullfast.npz",**a)
        for name,ask in [("fast60",grid["ask"][N:]),("fast80",plan[:,3]|~grid["ok"][N:])]:
            a=solve(kernel,x,ask,plan[:,0])
            np.savez(OUT/f"{name}{seed}.npz",**a)
            print(seed,name,ask.sum(),a["steps"].sum(),flush=True)


def summary():
    rows,k,t,truth,long=reference(True)
    ids=rows-N
    groups=dict(all=k>=0,exchange=k!=2,retained=k==2,long=long,ex_short=(k!=2)&~long)
    with (OUT/"fast.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("seed,model,draws,requested,coarse,medium,steps,group,n,requested_in_group,missing_in_group,free".split(","))
        for seed in SEEDS:
            x=np.load(OUT/f"pred{seed}.npz")["x"][rows]
            m=x[:,:3]
            a=sub(prediction(np.load(OUT/f"grid{seed}.npz"),"a"),rows)
            for name in ("fullfast","fast60","fast80"):
                d=np.load(OUT/(name+("" if name=="fullfast" else str(seed))+".npz"))
                p=d["k"][ids]
                ok=p>=0
                request=d["request"][ids]
                b=p[ok],d["t"][ids[ok]]*np.sqrt(1-m[ok,2])/(2*np.pi),*Jacobi(d["s"][ids[ok]],m[ok],p[ok])
                passed=(~request|ok)&feasible(m,k,t,truth,*replace(a,ok,b))
                for label,g in groups.items():
                    w.writerow([seed,name,len(d["k"]),d["request"].sum(),d["coarse"].sum(),
                                d["fine"].sum(),d["steps"].sum(),label,g.sum(),
                                sum(request&g),sum(request&g&~ok),sum(passed&g)])


if __name__=="__main__":
    run()
    if (OUT/"long.npz").exists():
        summary()
