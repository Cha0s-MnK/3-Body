"""Prepare the frozen GPU cohort. No CUDA imports required."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from audit_endpoints import Load, States, Jacobi
from orbit_frame import Features, Unit

ROOT = Path("local/phase_v1")
DATA = ROOT/"prepared.npz"


def axes(u):
    # Project the initial binary separation (+x) onto the final orbital plane.
    h = np.cross(u[:,:3],u[:,3:])
    assert np.min(np.linalg.norm(h,axis=1)) > 1e-12
    z = Unit(h)
    p = np.array([1.,0.,0.])-z[:,:1]*z
    assert np.min(np.linalg.norm(p,axis=1)) > 1e-10
    p = Unit(p)
    return p,np.cross(z,p),z


def phase(u):
    p,q,_ = axes(u)
    d = Unit(u[:,:3])
    cs = np.c_[(p*d).sum(1),(q*d).sum(1)]
    np.testing.assert_allclose(np.linalg.norm(cs,axis=1),1,atol=1e-10)
    return cs


def rotate(u,cs):
    # Change only the in-plane orientation. Preserve radial and tangential speed.
    p,q,z = axes(u)
    e = Unit(cs)
    new = p*e[:,:1]+q*e[:,1:]
    d,v = Unit(u[:,:3]),u[:,3:]
    return np.c_[np.linalg.norm(u[:,:3],axis=1)[:,None]*new,
                 (d*v).sum(1)[:,None]*new+(np.cross(z,d)*v).sum(1)[:,None]*np.cross(z,new)]


def prepare():
    ROOT.mkdir(exist_ok=True)
    uid,_,cohort,x,y,k,tr,val,test = Load()
    _,truth,u,r = States(x,y,k)
    ev = val|test
    split = np.where(val,0,np.where(cohort=="broad_in_domain",1,2))[ev]
    assert not (tr & ev).any()
    assert np.bincount(split).tolist()==[278,453,124]
    parts = [(x[tr],y[tr,0],k[tr],u[tr],r[tr])]
    with Path("experiments/million_audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    assert len(audit)==16
    for i,row in enumerate(audit):
        path = Path("local/million_v1")/f"block_{i:02d}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        with np.load(path) as d:
            sel = d["keep"]
            assert sel.sum()==int(row["kept"])
            xp,kp = d["x"][sel],d["k"][sel]
            parts.append((xp,d["t"][sel],kp,*Jacobi(d["s"][sel],xp[:,:3],kp)))
    parts.append((x[ev],y[ev,0],k[ev],u[ev],r[ev]))
    x,t,k,u,r = (np.concatenate(a) for a in zip(*parts))
    n = len(x)-len(split)
    assert n==661804 and tr.sum()==5388
    f,b = Features(x,"orbit")
    mean,std = f[:n].mean(0),np.maximum(f[:n].std(0),1e-8)
    f = (f-mean)/std
    t = t*np.sqrt(1-x[:,2])/(2*np.pi)
    vec = np.stack([u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]],1)@b.transpose(0,2,1)
    cs = phase(u)
    np.testing.assert_allclose(rotate(u,cs),u,atol=1e-9)
    targets = np.c_[np.log(t),vec.reshape(len(x),12),cs]
    assert np.isfinite(targets).all() and np.isfinite(f).all()
    np.savez(DATA,X=f.astype("f"),Y=targets.astype("f"),k=k.astype("int64"),
             mean=mean,std=std,split=split,uid=uid[ev],m=x[n:,:3],t=t[n:],B=b[n:],
             truth=truth[ev],u=u[n:],r=r[n:],cs=cs[n:],phase_mean=cs[:n].mean(0))
    print(n, f.shape, np.bincount(k[:n]),cs[:n].mean(0))


if __name__=="__main__":
    prepare()
