"""Analytic reference features only, no numerical 3-body evolution."""
import numpy as np


def reference(x):
    R=np.r_[x[4:6],0.]
    V=x[9:]
    h=np.cross(R,V)
    L=np.linalg.norm(h)
    E=V@V/2-1/np.linalg.norm(R)
    # Negative-energy or almost radial incidence has no reliable hyperbolic prior.
    if E<1e-5 or L<1e-7:
        return np.r_[np.log(50.),x[3],0.,0.,x[6:9],R,V]
    a=1/(2*E)
    p=np.cross(V,h)-R/np.linalg.norm(R)
    e=np.linalg.norm(p)
    p/=e
    q=np.cross(h/L,p)
    H=np.arccosh(np.maximum(1,(np.array([np.linalg.norm(R),20])/a+1)/e))
    dt=a**1.5*np.sum(e*np.sinh(H)-H)
    co=np.clip((L*L/20-1)/e,-1,1)
    sn=np.sqrt(1-co*co)
    pos=20*(co*p+sn*q)
    vel=(-sn*p+(e+co)*q)/L
    # The input binary has unit semimajor axis.
    n=np.sqrt(x[0]+x[1])
    r=np.array([x[3],0.,0.])
    v=x[6:9]
    ec=1-x[3]
    es=r@v/n
    ecc=np.hypot(ec,es)
    E0=np.arctan2(es,ec)
    mean=(E0-es+n*dt)%(2*np.pi)
    lo,hi=0.,2*np.pi
    for _ in range(52):
        u=(lo+hi)/2
        if u-ecc*np.sin(u)<mean:
            lo=u
        else:
            hi=u
    delta=u-E0
    d=1-ecc*np.cos(u)
    f=1-(1-np.cos(delta))/x[3]
    g=(np.sin(delta)-ecc*(np.sin(u)-np.sin(E0)))/n
    fd=-n*np.sin(delta)/(x[3]*d)
    gd=1-(1-np.cos(delta))/d
    return np.r_[np.log(dt),f*r+g*v,fd*r+gd*v,pos,vel]


def prior(x):
    return np.array([reference(a) for a in x])
