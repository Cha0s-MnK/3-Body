"""Resolution check on every 64th input and comparison to accepted Brutus endpoints."""
import sys
from contextlib import redirect_stdout
from audit_endpoints import Load, States
from million_v1 import ROOT, Compile, SolveGPU, Agree
import numpy as np


def report(group,x,ref,out,mask):
    print(group,len(x),mask.sum(),*(np.count_nonzero(mask & Agree(ref,out,x,eps))
                                   for eps in (1,.1,.01)),sep=",",flush=True)


kernel = Compile()
with redirect_stdout(sys.stderr):
    _,_,_,x,y,k,_,val,test = Load()
_,truth,_,_ = States(x,y,k)
print("group,n,kept,standard,tenth,hundredth")
for name,g in (("val",val),("test",test)):
    a,b = [SolveGPU(kernel,x[g],eta,limit) for eta,limit in ((.1,4096),(.05,8192))]
    mask = Agree(a,b,x[g],.01) & (a[4]<1e-5) & (b[4]<1e-5)
    report(name,x[g],(truth[g],y[g,0],k[g]),b,mask)

parts = []
for i in range(16):
    with np.load(ROOT/f"block_{i:02d}.npz") as d:
        parts.append([d[key][::64] for key in ("x","keep","s","t","k","q")])
x,keep,s,t,k,q = (np.concatenate(a) for a in zip(*parts))
fine = SolveGPU(kernel,x,.025,16384)
np.savez(ROOT/"refinement.npz",s=fine[0],t=fine[1],k=fine[2],steps=fine[3],drift=fine[4])
for label,g in (("all",np.ones(len(q),bool)),("near",q<.2),
                ("mid",(q>=.2)&(q<.5)),("far",q>=.5)):
    report(label,x[g],(s[g],t[g],k[g]),[a[g] for a in fine],keep[g])
