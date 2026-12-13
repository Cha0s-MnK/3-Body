"""Independent follow-up on absolute-gate misses. No training archive is modified."""
import csv
import numpy as np
from refined_gpu import ETA,OLD
from brutus_spot import run,compare
from gpu_rk import Compile,SolveGPU

with open("experiments/refined_exceptions.csv") as f:
    rows=[r for r in csv.DictReader(f) if int(r["converged"]) and not int(r["absolute_1e_minus5"])]
assert len(rows)==8 and all(int(r["bits"])==192 for r in rows)
X=[]
for row in rows:
    with np.load(OLD/("block_%02d.npz"%int(row["block"]))) as d:
        X.append(d["x"][int(row["row"])])
X=np.stack(X)
refs=[run(x,2) for x in X]
kernel=Compile()
print("block,row,eta,dt_code,dr,dv,absolute_1e_minus5")
for div in (1,2,4):
    s,t,k,_,_=SolveGPU(kernel,X,ETA/div,262144)
    for i,row in enumerate(rows):
        errors=compare((s[i],t[i],k[i]),refs[i],1.)
        print(row["block"],row["row"],ETA/div,*errors,int(max(errors)<=1e-5),sep=",")
