"""Mean longitude and incoming/outgoing clocks in units G=M=a0=1."""
from pathlib import Path
import numpy as np
from refined_gpu import ROOT as SOURCE

ROOT=Path("local/phase_advance")
MODES=("split","ballistic","mean")
TWOPI=2*np.pi


def angle(cs):
    return np.arctan2(cs[:,1],cs[:,0])


def circle(a):
    return np.column_stack((np.cos(a),np.sin(a)))


def polar(evec):
    return np.minimum(np.linalg.norm(evec,axis=1),1-1e-10),angle(evec)


def longitude(cs,evec):
    e,peri=polar(evec)
    nu=angle(cs)-peri
    E=np.arctan2(np.sqrt(1-e*e)*np.sin(nu),e+np.cos(nu))
    return peri+E-e*np.sin(E)


def azimuth(lam,evec):
    e,peri=polar(evec)
    M=(lam-peri+np.pi)%TWOPI-np.pi
    lo,hi=M-e,M+e
    for _ in range(52):
        mid=(lo+hi)/2
        left=mid-e*np.sin(mid)<M
        lo,hi=np.where(left,mid,lo),np.where(left,hi,mid)
    E=(lo+hi)/2
    return circle(peri+np.arctan2(np.sqrt(1-e*e)*np.sin(E),np.cos(E)-e))


def clocks(x):
    # Initial separation along x. In-plane transverse velocity is positive.
    mu=1-x[:,2]
    r,vr=x[:,3],x[:,6]
    vt=np.linalg.norm(x[:,7:9],axis=1)
    evec=np.c_[r*vt**2/mu-1,-r*vr*vt/mu]
    n0=np.sqrt(mu)
    lam0=longitude(circle(np.zeros(len(x))),evec)
    speed,q=x[:,12],np.exp(x[:,13])
    assert (speed>0).all() and (q<5).all()
    ah=1/speed**2
    eh=1+q/ah
    def flight(R):
        H=np.arccosh((1+R/ah)/eh)
        return ah**1.5*(eh*np.sinh(H)-H)
    return lam0,n0,flight(5),flight(20)


def advance(mode,x,k,logtime,loga):
    if mode=="mean":
        return np.zeros(len(k))
    lam0,n0,tin,tout=clocks(x)
    if mode=="ballistic":
        return lam0+n0*(tin+tout)
    assert mode=="split"
    mu=1-x[np.arange(len(k)),k]
    nf=np.sqrt(mu)*np.exp(-1.5*loga)
    t=TWOPI*np.exp(logtime)/n0
    # For exchanges the new binary has no incoming phase of its own.
    # Use the initial binary as a common phase reference for all three heads.
    return lam0+n0*tin+nf*np.maximum(0,t-tin)


def targets(mode,x,k,y):
    out=y.copy()
    offset=advance(mode,x,k,y[:,0],y[:,1])
    residual=longitude(y[:,13:],y[:,5:7])-offset
    out[:,13:]=circle(residual)
    assert np.isfinite(out).all()
    sel=np.arange(0,len(k),17)
    cs=azimuth(offset[sel]+angle(out[sel,13:]),y[sel,5:7])
    assert np.max(np.linalg.norm(cs-y[sel,13:],axis=1))<1e-4
    return out
