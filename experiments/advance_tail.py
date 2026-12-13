"""Check a numerical encounter followed by a learned correction to Kepler drift."""
import numpy as np
from audit_endpoints import Jacobi,Norm
from phase_data import phase,axes
from phase_advance import ROOT,SOURCE,longitude,circle,azimuth
from kepler_elements import elements,decode
from kepler_tail import Expand,Dot

def prepare():
    with np.load(SOURCE/"prepared.npz") as d:
        kref=d["k"]
        y=d["Y"]
        n=len(y)-len(d["split"])
        split=d["split"]
    parts=[]
    for b in range(18):
        with np.load(ROOT/"crossings"/f"{b:02d}.npz") as d:
            parts.append(tuple(d[name] for name in ("x","s","k","t","cost","drift")))
    x,s,k,t,cost,drift=(np.concatenate(p) for p in zip(*parts))
    assert len(x)==len(kref)
    use=np.flatnonzero(k>=0)
    sel=k[use]
    m=x[use,:3]
    mu=1-m[np.arange(len(use)),sel]
    n0=np.sqrt(1-m[:,2])
    u,r=Jacobi(s[use],m,sel)
    # Express orbital elements in the original encounter frame.
    I=np.broadcast_to(np.eye(3),(len(use),3,3))
    el=elements(u,mu,I)
    p,q,z=axes(u)
    a=np.exp(el[:,0])
    nf=np.sqrt(mu/a**3)
    end,dt=Expand(s[use],m,sel,True)
    ue,re=Jacobi(end,m,sel)
    lam=longitude(phase(u),el[:,4:])+nf*dt
    approx=decode(el,azimuth(lam,el[:,4:]),mu,I)
    np.testing.assert_allclose(approx,ue,atol=2e-6,rtol=2e-6)
    # All features are available at the switch or from the Kepler approximation.
    def local(v):
        return np.c_[Dot(v,p),Dot(v,q),Dot(v,z)]
    tide=(1-mu)/mu*(a/5)**3
    X=np.c_[m,el[:,4:],phase(u),circle(lam),local(r[:,:3])/5,local(r[:,3:]),
            np.log(a),np.log(dt),np.log(nf*dt),np.log(tide),
            np.log(np.maximum(drift[use],1e-16)),tide*nf*dt,
            Dot(r[:,:3],r[:,3:])/5,Norm(re[:,3:]),np.log(t[use]),np.log(cost[use])]
    # Use only matched training pairs. Do not filter the evaluation rows by outcome.
    tr=(use<n)&(sel==kref[use])
    ev=use>=n
    assert np.all(use[tr]<n)
    mean=X[tr].mean(0)
    std=np.maximum(X[tr].std(0),1e-9)
    X=(X-mean)/std
    correction=longitude(y[use[tr],13:],el[tr,4:])-lam[tr]
    target=circle(correction)
    assert np.isfinite(X).all() and np.isfinite(target).all()
    np.savez(ROOT/"tail.npz",train=X[tr].astype("f"),target=target.astype("f"),
             mean=mean,std=std,ev=X[ev].astype("f"),ids=use[ev]-n,sel=sel[ev],
             r=re[ev],u=ue[ev],el=el[ev],lam=lam[ev],mu=mu[ev],
             time=((t[use]+dt)*n0/(2*np.pi))[ev],cost=cost[n:],split=split)
    print("inputs, crossings, training, evaluation, matched feature count",
          len(k),len(use),tr.sum(),ev.sum(),X.shape[1])

if __name__=="__main__":
    prepare()
