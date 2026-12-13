"""Sensitivity of the radius-20 exit catalog to unresolved internal orbits."""
import numpy as np
from select_scale import batch,Compile
from law_reference import ROOT
from select_reference import ROOT as OLD
from audit_endpoints import Norm


def compact(m,k,u,r):
    mu=1-m[np.arange(len(k)),k]
    a=1/(2/Norm(u[:,:3])-Norm(u[:,3:])**2/mu)
    h=np.cross(u[:,:3],u[:,3:])
    e=Norm(np.cross(u[:,3:],h)/mu[:,None]-u[:,:3]/Norm(u[:,:3])[:,None])
    return a*(1+e)<=4


def redo(kernel,x,raw,eta=.05,limit=16384):
    ids=np.flatnonzero(raw[:,0]>=0)
    y=raw[ids]
    ids=ids[~compact(x[ids,:3],y[:,0].astype(int),y[:,2:8],y[:,8:])]
    out=raw.copy()
    if len(ids):
        out[ids]=batch(kernel,x[ids],limit,eta,compact)[0]
    print("initial/rejected/recovered",sum(raw[:,0]>=0),len(ids),sum(out[ids,0]>=0),flush=True)
    return out


if __name__=="__main__":
    kernel=Compile(per_row=True)
    g=slice(100300,700000)
    x=np.load(OLD/"inputs.npy",mmap_mode="r")[g]
    a=np.load(OLD/"outputs_full.npy",mmap_mode="r")[g]
    y=redo(kernel,x,a)
    direct=batch(kernel,x[:3000],accept=compact)[0]
    np.testing.assert_allclose(y[:3000],direct,equal_nan=True,atol=1e-9)
    np.save(ROOT/"compact.npy",y)
