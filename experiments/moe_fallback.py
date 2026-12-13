"""Post hoc test of selective reintegration on gate-predicted long interactions."""
import numpy as np
from gpu_rk import Compile,SolveGPU
from audit_endpoints import Jacobi
from moe_score import SOURCE,ROOT,DEST,read,expert,passes,feasible

d=np.load(SOURCE/"prepared.npz")
m,t,truth,B,split=[d[key] for key in ("m","t","truth","B","split")]
n=len(t)
k=d["k"][-n:]
x=d["X"][-n:]*d["std"]+d["mean"]
raw=np.load(ROOT/"crossings/17.npz")["x"]
np.testing.assert_array_equal(raw[:,:3],m)
route=np.load(DEST/"routes.npz")["route"][-n:]
print("eta,budget,seed,group,n,requests,exits,steps,strict,free,free0,full_steps,full_strict,full_free")
kernel=Compile()
for eta,budget in [(.1,4096),(.05,32768)]:
    s,ts,pred,cost,_=SolveGPU(kernel,raw,eta,budget)
    ok=pred>=0
    sel=pred[ok]
    tp=ts[ok]*np.sqrt(1-m[ok,2])/(2*np.pi)
    u,r=Jacobi(s[ok],m[ok],sel)
    strict=np.zeros(n,bool)
    free=strict.copy()
    strict[ok]=passes(m[ok],k[ok],t[ok],truth[ok],sel,tp,u,r)
    free[ok]=feasible(m[ok],k[ok],t[ok],truth[ok],sel,tp,u,r)
    if eta==.1:
        assert strict[split==1].sum()==418
    for seed in (42,73,104):
        gate=read("gate",seed,0)[:,:3].argmax(1)
        ask=gate==2
        use=ask&ok
        a=expert(seed,x,m,B,gate,1)
        b=expert(seed,x,m,B,gate,0)
        mixed=np.where(use,strict,passes(m,k,t,truth,*a))
        anyphase=np.where(use,free,feasible(m,k,t,truth,*a))
        blind=np.where(use,free,feasible(m,k,t,truth,*b))
        for label,g in dict(val=split==0,iid=split==1,heavy=split==2,
                            long=(split==1)&(route==2)).items():
            print(eta,budget,seed,label,g.sum(),sum(ask&g),sum(use&g),cost[ask&g].sum(),
                  sum(mixed&g),sum(anyphase&g),sum(blind&g),cost[g].sum(),
                  sum(strict&g),sum(free&g),sep=",")
