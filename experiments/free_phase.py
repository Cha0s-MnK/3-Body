"""Feasibility on a fixed predicted Kepler ellipse. Evaluation only."""
import numpy as np
from audit_endpoints import Norm
from refined_limits import passes


def feasible(m,k,t,truth,pred,tp,u,r,bins=32):
    j=np.arange(len(k))
    f=m[j,pred]
    mu=1-f
    x,v=u[:,:3],u[:,3:]
    h=np.cross(x,v)
    l=Norm(h)**2/mu
    z=h/Norm(h)[:,None]
    evec=np.cross(v,h)/mu[:,None]-x/Norm(x)[:,None]
    e=Norm(evec)
    assert np.isfinite(e).all() and (e<1).all() and (l>0).all()
    p=evec/np.where(e>0,e,1)[:,None]
    p[e==0]=x[e==0]/Norm(x[e==0])[:,None]
    q=np.cross(z,p)
    speed=np.sqrt(mu/l)
    a,b=(pred+1)%3,(pred+2)%3
    a,b=np.minimum(a,b),np.maximum(a,b)
    coef=np.c_[-m[j,b],m[j,a]]/mu[:,None]
    center=-f[:,None,None]*r[:,None,:]-truth[j[:,None],np.c_[a,b]]
    outer=mu[:,None]*r-truth[j,pred]
    keep=((pred==k)&(abs(tp-t)<=1)&((r[:,:3]*r[:,3:]).sum(1)>0)&
          (Norm(r[:,3:])**2>.1)&(Norm(outer[:,:3])<=1)&(Norm(outer[:,3:])<=.1))
    ok=np.zeros(len(k),bool)
    w=np.pi/bins
    ids=np.repeat(j[keep],bins)
    theta=np.tile((2*np.arange(bins)+1)*w,keep.sum())
    for _ in range(43):
        if not len(ids):
            assert np.all(~passes(m,k,t,truth,pred,tp,u,r)|ok)
            return ok
        c,s=np.cos(theta),np.sin(theta)
        den=1+e[ids]*c
        pos=(l[ids]/den)[:,None]*(c[:,None]*p[ids]+s[:,None]*q[ids])
        vel=speed[ids,None]*(-s[:,None]*p[ids]+(e[ids]+c)[:,None]*q[ids])
        cf=coef[ids]
        dr=Norm(center[ids,:,:3]+cf[:,:,None]*pos[:,None,:])
        dv=Norm(center[ids,:,3:]+cf[:,:,None]*vel[:,None,:])
        ok[ids[((dr<=1)&(dv<=.1)).all(1)]]=True
        # Bound displacement from the midpoint over the whole anomaly interval.
        # |dr/df| <= l*sqrt(2)/(1+e*cos f)^1.5 since e^2 <= 1 and |dv/df| = sqrt(mu/l).
        distance=np.maximum(0,abs(theta-np.pi)-w)
        low=1-e[ids]*np.cos(distance)
        dx=w*l[ids]*np.sqrt(2/low)/low
        du=w*speed[ids]
        live=~ok[ids]&((dr<=1+abs(cf)*dx[:,None])&(dv<=.1+abs(cf)*du[:,None])).all(1)
        w*=.5
        ids=np.repeat(ids[live],2)
        theta=(theta[live,None]+np.array([-w,w])).ravel()
    raise ArithmeticError("Unresolved phase feasibility")
