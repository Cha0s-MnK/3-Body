"""Equal-eta control. Missing crossings count as failures."""
import numpy as np
from gpu_rk import Compile,SolveGPU
from audit_endpoints import Jacobi
from phase_advance import ROOT,SOURCE
from refined_limits import passes

with np.load(ROOT/"crossings/17.npz") as d:
    x=d["x"]
    early=d["cost"]
with np.load(SOURCE/"prepared.npz") as d:
    truth,m,t,split=[d[key] for key in ("truth","m","t","split")]
    k=d["k"][-len(m):]
np.testing.assert_array_equal(x[:,:3],m)
s,ts,pred,cost,_=SolveGPU(Compile(),x,.1,4096)
ok=pred>=0
tp=ts[ok]*np.sqrt(1-m[ok,2])/(2*np.pi)
u,r=Jacobi(s[ok],m[ok],pred[ok])
strict=np.zeros(len(k),bool)
strict[ok]=passes(m[ok],k[ok],t[ok],truth[ok],pred[ok],tp,u,r)
print("split,n,exits,strict,steps,early_steps")
for label,g in (("val",split==0),("iid",split==1),("heavy",split==2),
                ("retained",(split==1)&(k==2)),("exchange",(split==1)&(k!=2)),
                ("all",np.ones(len(k),bool))):
    print(label,g.sum(),sum(ok[g]),sum(strict[g]),sum(cost[g]),sum(early[g]),sep=",")
