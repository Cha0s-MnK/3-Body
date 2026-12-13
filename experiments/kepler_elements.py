"""Kepler vector elements and phase in the same basis as the phase pilot."""
import numpy as np
from phase_data import axes,phase
from audit_endpoints import Norm
from orbit_frame import Unit

def elements(u,mu,B):
    p,q,z=axes(u)
    x,v=u[:,:3],u[:,3:]
    a=1/(2/Norm(x)-(v*v).sum(1)/mu)
    e=np.cross(v,np.cross(x,v))/mu[:,None]-Unit(x)
    assert np.min(a)>0 and np.max(Norm(e))<1
    return np.c_[np.log(a),(z[:,None,:]@B.transpose(0,2,1))[:,0],
                 (p*e).sum(1),(q*e).sum(1)]

def decode(el,cs,mu,B):
    a=np.exp(el[:,0])
    z=Unit((el[:,None,1:4]@B)[:,0])
    p=Unit(np.array([1.,0.,0.])-z*z[:,:1])
    q=np.cross(z,p)
    e=el[:,4:6]/np.maximum(1,Norm(el[:,4:6])[:,None]/(1-1e-10))
    ecc=e[:,:1]*p+e[:,1:]*q
    c=Unit(cs)
    d=c[:,:1]*p+c[:,1:]*q
    l=a*(1-(e*e).sum(1))
    radius=l/(1+(c*e).sum(1))
    return np.c_[radius[:,None]*d,np.sqrt(mu/l)[:,None]*np.cross(z,ecc+d)]

def physical_outer(r):
    # Enforce outward escape for the monopole at the specified crossing radius.
    d=Unit(r[:,:3])
    v=r[:,3:]
    vr=(d*v).sum(1)
    v=v+d*(np.maximum(vr,1.e-7)-vr)[:,None]
    return np.c_[20*d,v*np.maximum(1,np.sqrt(.1+1.e-8)/Norm(v))[:,None]]
