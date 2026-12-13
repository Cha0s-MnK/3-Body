"""Diagnostic substitutions on the 453 accepted original-domain test cases."""
from contextlib import redirect_stdout
from pathlib import Path
import sys
import numpy as np
from audit_endpoints import Load, States
from orbit_frame import Score

with redirect_stdout(sys.stderr):
    _,_,c,x,y,k,_,v,t=Load()
_,truth,u,r=States(x,y,k)
g=t & (c=="broad_in_domain")
time=y[g,0]*np.sqrt(1-x[g,2])/(2*np.pi)
print("blocks,seed,pair,strict,true_inner,true_outer,true_both")
for b in (0,1,4,16):
    for seed in (42,73,104):
        with np.load(Path("local/million_v1")/f"ridge_{b}_{seed}.npz") as z:
            pred,tp,up,rp=[z[n][g[v|t]] for n in ("pred","tp","u","r")]
        scores=[Score(x[g,:3],truth[g],k[g],time,pred,tp,a,d)
                for a,d in [(up,rp),(u[g],rp),(up,r[g]),(u[g],r[g])]]
        print(b,seed,scores[0][1],*(s[-1] for s in scores),sep=",")
