"""Switch from RK4 to two uncoupled Kepler orbits at an outgoing radius."""
from audit_endpoints import Load, States, Jacobi, Norm
from budget_rk import Solve, Energy
import numpy as np


def Dot(x,y):
    return (x*y).sum(1)


def Axes(s,mu):
    r,v = s[:,:3],s[:,3:]
    h = np.cross(r,v)
    evec = np.cross(v,h)/mu[:,None]-r/Norm(r)[:,None]
    e = Norm(evec)
    p = evec/e[:,None]
    q = np.cross(h/Norm(h)[:,None],p)
    a = 1/abs(2/Norm(r)-Dot(v,v)/mu)
    return a,e,p,q


def Expand(s,m,k,correct=False):
    n = np.arange(len(m))
    u,r = Jacobi(s,m,k)
    f = m[n,k]
    mu = 1-f
    i,j = (k+1)%3,(k+2)%3
    i,j = np.minimum(i,j),np.maximum(i,j)
    # At infinity the tidal part of the potential vanishes. Assign
    # the full remaining energy difference to the outer motion.
    if correct:
        delta = 1/Norm(r[:,:3])
        for l in (i,j):
            delta -= m[n,l]/mu/Norm(s[n,k,:3]-s[n,l,:3])
        speed2 = Dot(r[:,3:],r[:,3:])
        factor = 1+2*delta/speed2
        allowed = factor*speed2>2/Norm(r[:,:3])
        r[:,3:] *= np.sqrt(np.where(allowed,factor,1))[:,None]
    a,e,p,q = Axes(r,np.ones(len(m)))
    assert np.all(e>1)
    H = np.arccosh(np.maximum(1,(1+20/a)/e))
    H0 = np.arcsinh(Dot(r[:,:3],r[:,3:])/(e*np.sqrt(a)))
    dt = a**1.5*(e*(np.sinh(H)-np.sinh(H0))-(H-H0))
    def vector(x,y):
        return p*x[:,None]+q*y[:,None]
    b = np.sqrt(e*e-1)
    R = vector(a*(e-np.cosh(H)),a*b*np.sinh(H))
    V = vector(-np.sqrt(a)*np.sinh(H)/20,np.sqrt(a)*b*np.cosh(H)/20)
    a,e,p,q = Axes(u,mu)
    assert np.all(e<1)
    E0 = np.arctan2(Dot(u[:,:3],u[:,3:])/np.sqrt(mu*a),1-Norm(u[:,:3])/a)
    M = (E0-e*np.sin(E0)+np.sqrt(mu/a**3)*dt+np.pi)%(2*np.pi)-np.pi
    lo,hi = np.full(len(k),-np.pi),np.full(len(k),np.pi)
    for _ in range(45):
        E = (lo+hi)/2
        left = E-e*np.sin(E)<M
        lo,hi = np.where(left,E,lo),np.where(left,hi,E)
    b = np.sqrt(1-e*e)
    rate = np.sqrt(mu/a)/(1-e*np.cos(E))
    U = vector(a*(np.cos(E)-e),a*b*np.sin(E))
    W = vector(-rate*np.sin(E),rate*b*np.cos(E))
    out = np.empty_like(s)
    out[n,k] = mu[:,None]*np.c_[R,V]
    out[n,i] = -f[:,None]*np.c_[R,V]-(m[n,j]/mu)[:,None]*np.c_[U,W]
    out[n,j] = out[n,i]+np.c_[U,W]
    assert np.max(abs(Norm(R)-20))<1e-5
    assert np.all(dt>=-1e-6)
    return out,dt


def Errors(s,t,b,truth,m,k,time):
    dt = abs(t-time)*np.sqrt(1-m[:,2])/(2*np.pi)
    dr = Norm(s[:,:,:3]-truth[:,:,:3]).max(1)
    dv = Norm(s[:,:,3:]-truth[:,:,3:]).max(1)
    return (b==k)&(dt<=1)&(dr<=1)&(dv<=.1)&(t<=200*np.pi/np.sqrt(1-m[:,2])), dt,dr,dv


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    initial,truth,_,_ = States(x,y,k)
    mask = val|test
    m = x[mask,:3]
    print('eta,radius,correct,split,n,exits,strict,total_steps,median_dr,median_dv')
    for eta in (.15,.075):
        for radius in (5,8,12,16,20):
            state,t,b,cost = Solve(initial[mask],m,eta,2048,radius)
            done = b>=0
            for correct in ([False,True] if radius<20 else [False]):
                s,time = state.copy(),t.copy()
                if radius<20:
                    s[done],dt = Expand(state[done],m[done],b[done],correct)
                    time[done] += dt
                ok,_,dr,dv = Errors(s,time,b,truth[mask],m,k[mask],y[mask,0])
                for name,g in [('val',val),('test',test),('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain'))]:
                    group = g[mask]
                    use = group & done
                    print(eta,radius,int(correct),name,group.sum(),use.sum(),ok[group].sum(),
                          cost[group].sum(),round(np.median(dr[use]),6),round(np.median(dv[use]),6),sep=',')
