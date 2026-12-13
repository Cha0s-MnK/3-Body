"""Final-epoch paired comparisons. All applied corrections depend on predictions and inputs only."""
import numpy as np
from contextlib import redirect_stdout
import sys
from refined_gpu import ROOT
from kepler_elements import decode,physical_outer
from phase_data import phase
from phase_score import degrees
from orbit_frame import Score,Unit
from audit_endpoints import Norm,Load,States
from budget_rk import Energy

def bodies(m,k,u,r):
    j=np.arange(len(k))
    f=m[j,k]
    a,b=(k+1)%3,(k+2)%3
    a,b=np.minimum(a,b),np.maximum(a,b)
    s=np.empty((len(k),3,6))
    s[j,k]=(1-f[:,None])*r
    s[j,a]=-f[:,None]*r-(m[j,b]/(1-f))[:,None]*u
    s[j,b]=s[j,a]+u
    return s

def angular(s,m):
    return (m[:,:,None]*np.cross(s[:,:,:3],s[:,:,3:])).sum(1)

def conserve(m,k,u,r,E):
    # At fixed geometry only the outer Jacobi kinetic energy varies.
    f=m[np.arange(len(k)),k]
    diff=E-Energy(bodies(m,k,u,r),m)
    speed2=Norm(r[:,3:])**2+2*diff/(f*(1-f))
    ok=speed2>.10000001
    out=r.copy()
    out[ok,3:]=Unit(r[ok,3:])*np.sqrt(speed2[ok,None])
    np.testing.assert_allclose(Energy(bodies(m,k,u,out),m)[ok],E[ok],atol=1e-10)
    return out,ok

def score(seeds=(42,73,104)):
    with np.load(ROOT/"prepared.npz") as d:
        m,t,B,truth,cs,split,uid,u0,r0=[d[n] for n in ("m","t","B","truth","cs","split","uid","u","r")]
        k=d["k"][-len(m):]
    with redirect_stdout(sys.stderr):
        ids,_,_,x,y,kk,_,v,te=Load()
    np.testing.assert_array_equal(ids[v|te],uid)
    init=States(x,y,kk)[0][v|te]
    E=Energy(init,m)
    L=angular(init,m)
    np.testing.assert_allclose(bodies(m,k,u0,r0),truth,atol=1e-10)
    idx=np.arange(len(k))
    print("seed,mode,split,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict,phase_true_pair_deg,phase_within10,abs_energy,angular_error,rescaled,bound_true_pair,median_da_frac,median_de,plane_deg")
    for seed in seeds:
        for name,weight in (("cart",0),("cart",1),("elements",1)):
            with np.load(ROOT/name/f"s{seed}_w{weight}.npz") as z:
                y=z["state"].astype(float)
                aux=z["phase"].astype(float).reshape(-1,3,2)
            pred=y[:,:3].argmax(1)
            raw=y[:,3:].reshape(-1,3,13)
            def inner(pair):
                a=raw[idx,pair,1:7]
                if name=="elements":
                    return decode(a,aux[idx,pair],1-m[idx,pair],B)
                return (a.reshape(-1,2,3)@B).reshape(-1,6)
            tp=np.exp(raw[idx,pred,0])
            u=inner(pred)
            outer=raw[idx,pred,7:].reshape(-1,2,3)@B
            r=np.c_[20*Unit(outer[:,0]),outer[:,1]]
            diagnostic=inner(k)
            err=degrees(phase(diagnostic),cs)
            mu=1-m[idx,k]
            def orbital(z):
                x,v=z[:,:3],z[:,3:]
                h=np.cross(x,v)
                inv=2/Norm(x)-Norm(v)**2/mu
                e=Norm(np.cross(v,h)/mu[:,None]-Unit(x))
                return inv,e,h
            inv,e,h=orbital(diagnostic)
            inv0,e0,h0=orbital(u0)
            plane=degrees(h,h0)
            mode="elements" if name=="elements" else ("joint" if weight else "control")
            modes=[(mode,r,np.zeros(len(k),bool))]
            if weight:
                constrained=physical_outer(r)
                modes.append((mode+"_exit",constrained,np.zeros(len(k),bool)))
                modes.append((mode+"_energy",*conserve(m,pred,u,constrained,E)))
            for label,out,ok in modes:
                s=bodies(m,pred,u,out)
                de=abs(Energy(s,m)-E)
                dl=Norm(angular(s,m)-L)
                assert np.isfinite(s).all() and np.isfinite(tp).all()
                for j,part in enumerate(("val","iid","heavy")):
                    g=split==j
                    vals=Score(m[g],truth[g],k[g],t[g],pred[g],tp[g],u[g],out[g])
                    if label.startswith("elements_"):
                        assert vals[2]==g.sum()
                    bound=g & (inv>0)
                    print(seed,label,part,*vals,np.median(err[g]),(err[g]<=10).sum(),
                          np.median(de[g]),np.median(dl[g]),ok[g].sum(),bound.sum(),
                          np.median(abs(inv0[bound]/inv[bound]-1)),np.median(abs(e[g]-e0[g])),
                          np.median(plane[g]),sep=",")

if __name__=="__main__":
    score()
