"""Learn when the outgoing two-orbit approximation is sufficiently accurate."""
from audit_endpoints import Load, States, Jacobi, Norm
from budget_rk import Solve, Energy
from kepler_tail import Expand, Errors, Dot
import numpy as np


def GateInputs(start,s,m,k,t,cost,end,dt):
    u,r = Jacobi(s,m,k)
    n = np.arange(len(k))
    f = m[n,k]
    sep,speed = Norm(u[:,:3]),Norm(u[:,3:])
    a = 1/(2/sep-speed**2/(1-f))
    ecc = np.sqrt(np.maximum(0,1-Norm(np.cross(u[:,:3],u[:,3:]))**2/(a*(1-f))))
    err = abs(Energy(start,m)-Energy(s,m))
    phase = dt*np.sqrt((1-f)/a**3)
    tide = (a/5)**3*f/(1-f)
    _,r1 = Jacobi(end,m,k)
    other,dt0 = Expand(s,m,k,False)
    gap = Norm(other[:,:,3:]-end[:,:,3:]).max(1)
    features = np.c_[t,cost,sep,speed,a,1-ecc,f,1-f,Norm(r[:,3:]),Dot(r[:,:3],r[:,3:]),
                     err,phase,tide,phase*tide,dt,Norm(r1[:,3:]),gap,abs(dt-dt0)]
    return np.log(np.maximum(features,1e-14))


def Learn(X,y,fit):
    z = (X-X[fit].mean(0))/np.maximum(X[fit].std(0),1e-8)
    rng = np.random.default_rng(42)
    H = np.c_[np.ones(len(z)),z,np.maximum(0,z@rng.normal(size=(z.shape[1],128))/np.sqrt(z.shape[1]))]
    A = H[fit]
    # L2-regularized logistic regression on random features via Newton updates.
    w = np.zeros(H.shape[1])
    for _ in range(20):
        p = 1/(1+np.exp(-np.clip(A@w,-40,40)))
        grad = A.T@(p-y[fit])+w
        w -= np.linalg.solve((A.T*(p*(1-p)))@A+np.eye(len(w)),grad)
        if Norm(grad)<1e-7:
            break
    return H@w


def Threshold(score,ok,val,tol):
    order = np.argsort(-score[val],kind='stable')
    v = score[val][order]
    counts = np.arange(1,len(v)+1)
    allowed = np.flatnonzero((np.cumsum(~ok[val][order])<=tol*counts)&np.r_[v[1:]!=v[:-1],True])
    return v[allowed[-1]] if len(allowed) else np.inf


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    initial,truth,_,_ = States(x,y,k)
    use = train|val|test
    m = x[use,:3]
    start = initial[use]
    s,t,b,cost = Solve(start,m,.15,2048,5)
    done = b>=0
    end,dt = Expand(s[done],m[done],b[done],True)
    ok = np.zeros(len(b),bool)
    ok[done] = Errors(end,t[done]+dt,b[done],truth[use][done],m[done],k[use][done],y[use,0][done])[0]
    X = GateInputs(start[done],s[done],m[done],b[done],t[done],cost[done],end,dt)
    scores = {'learned':Learn(X,ok[done],train[use][done]),'tide':-X[:,13],'gap':-X[:,16]}
    print('gate,tolerance,threshold,split,n,selected,strict,failed,steps_skipped')
    # Full continuation is used for paired offline evaluation only.
    ev = (test|val)[use]
    full,t1,b1,c1 = Solve(start[ev],m[ev],.15,2048)
    fullok = Errors(full,t1,b1,truth[use][ev],m[ev],k[use][ev],y[use,0][ev])[0]
    for name,score in scores.items():
        for tol in (0,.01,.03):
            threshold = Threshold(score,ok[done],val[use][done],tol)
            take = np.zeros(len(b),bool)
            take[done] = score>=threshold
            for label,g in [('val',val),('test',test),('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain'))]:
                group = g[use][ev]
                chosen = take[ev]&group
                passed = np.where(take[ev],ok[ev],fullok)
                print(name,tol,round(float(threshold),7),label,group.sum(),chosen.sum(),
                      passed[group].sum(),(chosen&~ok[ev]).sum(),(c1[chosen]-cost[ev][chosen]).sum(),sep=',')
