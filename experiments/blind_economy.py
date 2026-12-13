"""Secondary validation-motivated control. Keep physical projection, cap integration."""
import numpy as np
from blind_predict import project,invariants
from blind_route import SEEDS,OUT,N,Compile,SolveGPU,prediction
from audit_endpoints import Norm
from refined_score import bodies,Energy,angular
from kepler_elements import decode,elements
from phase_data import phase


def grid(x,a):
    # The outer velocity and the inner ellipse are predictions. Search only
    # over representatives of that ellipse, without reference information.
    k,t,u,r=a
    j=np.arange(len(k))
    m=x[:,:3]
    mu=1-m[j,k]
    I=np.broadcast_to(np.eye(3),(len(k),3,3))
    el=elements(u,mu,I)
    cs=phase(u)
    best=np.full(len(k),np.inf)
    out=u.copy()
    outer=r.copy()
    for alpha in np.arange(32)*2*np.pi/32:
        c,s=np.cos(alpha),np.sin(alpha)
        v=decode(el,cs@np.array([[c,s],[-s,c]]),mu,I) if alpha else u
        (_,_,b,w),ok=project(x,(k,t,v,r))
        # Minimize largest individual velocity change, with no label access.
        delta=bodies(m,k,b,w)-bodies(m,k,v,r)
        score=Norm(delta[:,:,3:]).max(1)
        take=ok&(score<best)
        best[take]=score[take]
        out[take],outer[take]=b[take],w[take]
    ok=np.isfinite(best)
    E,L=invariants(x)
    state=bodies(m,k,out,outer)
    assert np.max(abs(Energy(state,m)-E)[ok])<1e-8
    assert np.max(Norm(angular(state,m)-L)[ok])<1e-8
    return (k,t,out,outer),ok


if __name__=="__main__":
    kernel=Compile()
    full=np.load(OUT/"medium.npz")
    for seed in SEEDS:
        d=np.load(OUT/f"pred{seed}.npz")
        x=d["x"]
        new,ok=grid(x,prediction(d,"physics"))
        assert np.all(~d["ok"]|ok)
        ask=np.load(OUT/f"plan{seed}.npz")["ask"][:,2]|~ok
        ids=np.flatnonzero(ask[N:])+N
        actual=SolveGPU(kernel,x[ids],.05,32768)
        for key,z in zip(("s","t","k","cost","drift"),actual):
            np.testing.assert_array_equal(z,full[key][ids])
        np.savez(OUT/f"grid{seed}.npz",ok=ok,ask=ask,**{f"a{i}":z for i,z in enumerate(new)})
        print(seed,len(ids),sum(actual[3]),flush=True)
