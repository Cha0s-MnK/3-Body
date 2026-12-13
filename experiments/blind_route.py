"""Physical-state controls on 278 validation and 900 independent entries."""
from pathlib import Path
import numpy as np
from gpu_rk import Compile,SolveGPU
from phase_advance import SOURCE,ROOT

OUT=Path("local/blind")
N=278


def cascade(kernel,x):
    s,t,k,cost,drift=SolveGPU(kernel,x,.05,32768)
    retry=(k<0)|(t*np.sqrt(1-x[:,2])>=20*np.pi)|(drift>1e-5)
    if retry.any():
        ss,tt,kk,cc,dd=SolveGPU(kernel,x[retry],.00625,262144)
        cost[retry]+=cc
        s[retry],t[retry],k[retry],drift[retry]=ss,tt,kk,dd
    return dict(s=s,t=t,k=k,cost=cost,drift=drift,retry=retry)


if __name__=="__main__":
    with np.load(SOURCE/"prepared.npz") as d:
        val=d["split"]==0
    old=np.load(ROOT/"crossings/17.npz")["x"][val]
    assert len(old)==N
    x=np.vstack([old,np.load(OUT/"input.npz")["x"]])
    np.savez(OUT/"cascade.npz",**cascade(Compile(),x))
    for name,radius,eta,limit in [("fine",20,.00625,262144),("medium",20,.05,32768),
                                  ("switch",5,.1,4096)]:
        s,t,k,cost,drift=SolveGPU(Compile(radius),x,eta,limit)
        np.savez(OUT/f"{name}.npz",s=s,t=t,k=k,cost=cost,drift=drift)
        print(name,(k>=0).sum(),cost.sum(),flush=True)
