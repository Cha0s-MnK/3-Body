"""Measure synchronized input-to-Jacobi latency, excluding scoring and storage."""
from time import perf_counter
import csv
from pathlib import Path
import numpy as np
from stage_gpu import Compile,solve,Jacobi
from gpu_rk import SolveGPU
from kepler_tail import Expand

RUN=Path("local/manifold")
OLD=Path("local/blind")


def finish(x,d,tail=False):
    good=d["k"]>=0
    k=d["k"][good]
    s=d["s"][good]
    m=x[good,:3]
    t=d["t"][good]
    if tail:
        s,dt=Expand(s,m,k,True)
        t=t+dt
    u,r=Jacobi(s,m,k)
    return dict(ids=np.flatnonzero(good),k=k,t=t*np.sqrt(1-m[:,2])/(2*np.pi),u=u,r=r,
                steps=d["steps"],switch=d["switch"])


def call(kernel,x,name):
    if name in ("legacy05","legacy00625","radius5"):
        tail=name=="radius5"
        eta,limit=(.1,4096) if tail else ((.05,32768) if name=="legacy05" else (.00625,262144))
        s,t,k,c,_=SolveGPU(kernel[5 if tail else 20],x,eta,limit)
        return finish(x,dict(s=s,t=t,k=k,steps=c,switch=np.where(k<0,0,5 if tail else 20)),tail)
    eta,limit=(.00625,262144) if name=="full00625" else (.05,32768)
    return finish(x,solve(kernel,x,eta,limit,name.startswith("stage"),.0003 if name=="stage_safe" else .003))


if __name__=="__main__":
    x=np.load(OLD/"input.npz")["x"]
    start=perf_counter()
    kernels={r:Compile(r) for r in [5,10,20]}
    setup=perf_counter()-start
    names=["full05","stage05","stage_safe","radius5","legacy05","full00625","legacy00625"]
    with (RUN/"rk_time.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("run,model,seconds,exits,steps,at5,at10,at20,shared_setup_s".split(","))
        for rnd in range(4):
            for name in np.random.default_rng(581+ rnd).permutation(names):
                start=perf_counter()
                d=call(kernels,x,name)
                seconds=perf_counter()-start
                dest=RUN/f"{name}.npz"
                if not rnd:
                    np.savez(dest,**d)
                else:
                    with np.load(dest) as old:
                        for key,v in d.items():
                            np.testing.assert_array_equal(v,old[key])
                w.writerow([rnd,name,seconds,len(d["k"]),d["steps"].sum(),
                            *[sum(d["switch"]==r) for r in [5,10,20]],setup])
                f.flush()
                print(rnd,name,round(seconds,3),flush=True)
