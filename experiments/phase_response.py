"""Counterfactual clock errors with all orbit parameters supplied by Brutus."""
from audit_endpoints import Load, States, Norm
from kepler_tail import Axes, Dot
import numpy as np


def PhaseError(u,mu,dt):
    a,e,p,q = Axes(u,mu)
    E0 = np.arctan2(Dot(u[:,:3],u[:,3:])/np.sqrt(mu*a),1-Norm(u[:,:3])/a)
    M = (E0-e*np.sin(E0)+np.sqrt(mu/a**3)*dt+np.pi)%(2*np.pi)-np.pi
    lo,hi = np.full(len(u),-np.pi),np.full(len(u),np.pi)
    for _ in range(45):
        E = .5*(lo+hi)
        left = E-e*np.sin(E)<M
        lo,hi = np.where(left,E,lo),np.where(left,hi,E)
    rate = np.sqrt(mu/a)/(1-e*np.cos(E))
    vel = -p*(rate*np.sin(E))[:,None]+q*(rate*np.sqrt(1-e**2)*np.cos(E))[:,None]
    return Norm(vel-u[:,3:])


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    _,_,u,r = States(x,y,k)
    mu = 1-x[np.arange(len(k)),k]
    inner = np.where(np.eye(3)[k].astype(bool),0,x[:,:3]).max(1)/mu
    P0 = 2*np.pi/np.sqrt(1-x[:,2])
    print('shift_P0,split,n,velocity_pass,median_dv')
    for delta in (0,1e-4,.001,.01,.03,.1,1.):
        err = inner[test]*PhaseError(u[test],mu[test],delta*P0[test])
        if delta==0:
            assert max(err)<1e-7
        for label,g in [('all',test),('retained',test&(k==2)),('exchange',test&(k!=2))]:
            z = err[g[test]]
            print(delta,label,len(z),(z<=.1).sum(),round(np.median(z),7),sep=',')
