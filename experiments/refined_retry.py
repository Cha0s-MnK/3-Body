"""Keep first attempts intact and retry budget exhaustion only."""
import numpy as np
from refined_gpu import ROOT,blocks,ETA,LIMIT
from gpu_rk import Compile,SolveGPU
from brutus_spot import run,compare

kernel=Compile()
for i,path,idx,x,q in blocks():
    with np.load(path) as d:
        for j in np.flatnonzero(d["k"]<0):
            print(i,idx[j],d["steps"][j],flush=True)
            if d["steps"][j]==LIMIT:
                s,t,k,steps,drift=SolveGPU(kernel,x[j:j+1],ETA,262144)
                print(t,k,steps,drift,flush=True)
                np.savez(ROOT/f"retry_{i}_{idx[j]}.npz",s=s,t=t,k=k,steps=steps,drift=drift)
            for tier in range(3):
                v=run(x[j],tier)
                print("Brutus",i,idx[j],tier,None if v is None else (v[1],v[2]),flush=True)
