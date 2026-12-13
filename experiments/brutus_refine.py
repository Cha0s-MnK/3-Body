"""Compare GPU step refinements against the same 1,536 independently checked exits."""
import csv
from contextlib import redirect_stdout
import sys
import numpy as np
from brutus_spot import samples,run,compare,ROOT
from gpu_rk import Compile,SolveGPU

with redirect_stdout(sys.stderr):
    rows=list(samples())[6:]
with (ROOT/"audit1536.csv").open() as f:
    audit=list(csv.DictReader(f))[6:]
assert len(rows)==len(audit)==1536
X=np.stack([r[4] for r in rows])
refs=[]
for r,a in zip(rows,audit):
    assert (r[1],r[2])==(int(a["block"]),int(a["row"]))
    assert int(a["bits"])==144 and int(a["converged"])
    refs.append(run(r[4],1))
np.savez(ROOT/"paired_reference.npz",x=X,s=np.stack([a[0] for a in refs]),
         t=[a[1] for a in refs],k=[a[2] for a in refs],ids=np.array([r[1:4] for r in rows]))
kernel=Compile()
print("eta,band,n,matched,strict,one_percent,absolute_1e_minus5,median_dt_P0,median_dr,median_dv")
bands=np.array([r[3] for r in rows])
for eta,limit in ((.05,8192),(.025,16384),(.0125,32768),(.00625,65536)):
    s,t,k,_,_=SolveGPU(kernel,X,eta,limit)
    periods=2*np.pi/np.sqrt(1-X[:,2])
    errors=np.array([compare(a,b,p) for a,b,p in zip(refs,zip(s,t,k),periods)])
    ratio=(errors*[1,1,10]).max(1)
    absolute=errors.copy()
    absolute[:,0]*=periods
    for band in (-1,0,1,2):
        g=bands==band if band>=0 else np.ones(len(bands),bool)
        print(eta,band,g.sum(),np.isfinite(ratio[g]).sum(),(ratio[g]<=1).sum(),
              (ratio[g]<=.01).sum(),(absolute[g].max(1)<=1e-5).sum(),
              *np.median(errors[g],axis=0),sep=",",flush=True)
