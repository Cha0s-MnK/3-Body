"""Matched cohorts with frozen legacy partitions and aligned GPU row IDs."""
from refined_gpu import ROOT,blocks,OLD
from phase_data import DATA,phase
from kepler_elements import elements,decode
from orbit_frame import Features
from audit_endpoints import Load,States,Jacobi
import numpy as np

def prepare():
    uid,_,_,x,y,k,tr,val,test=Load()
    _,_,u,r=States(x,y,k)
    ev=val|test
    new=[(x[tr],y[tr,0],k[tr],u[tr],r[tr])]
    ids=[]
    for i,path,idx,xp,q in blocks():
        with np.load(path) as d:
            np.testing.assert_array_equal(idx,d["row"])
            np.testing.assert_array_equal(xp,d["x"])
            s,t,kp=d["s"],d["t"],d["k"]
            for j in np.flatnonzero(kp<0):
                retry=ROOT/f"retry_{i}_{idx[j]}.npz"
                if retry.exists():
                    with np.load(retry) as rep:
                        s[j],t[j],kp[j]=rep["s"][0],rep["t"][0],rep["k"][0]
            use=kp>=0
            print(i,use.sum(),"excluded",idx[~use])
            ids.append(np.c_[np.full(use.sum(),i),idx[use]])
            new.append((xp[use],t[use],kp[use],*Jacobi(s[use],xp[use,:3],kp[use])))
    new.append((x[ev],y[ev,0],k[ev],u[ev],r[ev]))
    x,t,k,u,r=(np.concatenate(a) for a in zip(*new))
    n=len(x)-ev.sum()
    assert n==661802
    F,B=Features(x,"orbit")
    mu=1-x[np.arange(len(x)),k]
    el=elements(u,mu,B)
    cs=phase(u)
    np.testing.assert_allclose(decode(el,cs,mu,B),u,rtol=1e-7,atol=1e-8)
    t=t*np.sqrt(1-x[:,2])/(2*np.pi)
    vec=np.stack([u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]],1)@B.transpose(0,2,1)
    Y=np.c_[np.log(t),vec.reshape(len(k),12),cs]
    E=Y.copy()
    E[:,1:7]=el
    mean,std=F[:n].mean(0),np.maximum(F[:n].std(0),1e-8)
    X=(F-mean)/std
    with np.load(DATA) as d:
        np.testing.assert_array_equal(uid[ev],d["uid"])
        np.testing.assert_allclose(Y[n:],d["Y"][-ev.sum():],atol=1e-6)
        np.testing.assert_array_equal(k[n:],d["k"][-ev.sum():])
        np.savez(ROOT/"prepared.npz",X=X.astype("f"),Y=Y.astype("f"),E=E.astype("f"),
                 k=k.astype("int64"),mean=mean,std=std,split=d["split"],uid=d["uid"],
                 gpu_ids=np.vstack(ids),m=d["m"],t=d["t"],B=d["B"],truth=d["truth"],
                 u=d["u"],r=d["r"],cs=d["cs"],phase_mean=cs[:n].mean(0))
    print(n,"train",ev.sum(),"evaluation",np.bincount(k[:n]))

if __name__=="__main__":
    prepare()
