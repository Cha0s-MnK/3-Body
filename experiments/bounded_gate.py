"""Bound the initial scan and preserve states without a candidate. No true states or labels used by PredictLive."""
from audit_endpoints import Load, States, Jacobi, Norm
from budget_rk import Step, Diff, J, Energy
from kepler_tail import Expand, Errors, Dot
from switch_gate import GateInputs, Threshold
import numpy as np
from time import perf_counter


def Advance(start,m,eta,limit,early,t=None,cost=None):
    idx = np.arange(len(m))
    if cost is None:
        t,cost = np.zeros(len(m)),np.zeros(len(m),int)
    s = start.copy()
    end,when = np.full_like(start,np.nan),np.full(len(m),np.nan)
    which = np.full(len(m),-1)
    deadline = 200*np.pi/np.sqrt(m[:,:2].sum(1))
    # Gather brackets for vectorized event localization.
    brackets = []
    while len(idx):
        w = m[idx]
        d = Diff(s)
        sep = Norm(d[:,:,:3])
        dt = eta*np.min(sep/np.sqrt((w+w[:,J])/sep+Norm(d[:,:,3:])**2),axis=1)
        dt = np.minimum(dt,deadline[idx]-t[idx])
        nxt = Step(s,w,dt)
        cost[idx] += 1
        found = np.zeros(len(idx),bool)
        radius = 5 if early else 20
        next_sep = Norm(nxt[:,:,:3])/(1-w)
        if early:
            # Let the direct solver handle any case about to reach 20.
            halt = (next_sep>=20).any(1)
            end[idx[halt]],when[idx[halt]] = s[halt],t[idx[halt]]
            found[halt] = True
        a,b = np.where((next_sep>=radius) & (Norm(s[:,:,:3])<radius*(1-w)) & ~found[:,None])
        if len(a):
            u,r = Jacobi(nxt[a],w[a],b)
            good = (Dot(r[:,:3],r[:,3:])>0)&(Norm(r[:,3:])**2>2/Norm(r[:,:3]))&(Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-w[a,b]))
            a,b = a[good],b[good]
            if len(a):
                if len(np.unique(a))!=len(a):
                    # Resolve simultaneous candidate brackets by estimated crossing time.
                    before = Norm(s[a,b,:3])
                    fraction = (radius*(1-w[a,b])-before)/(Norm(nxt[a,b,:3])-before)
                    order = np.argsort(fraction)
                    pick = order[np.unique(a[order],return_index=True)[1]]
                    a,b = a[pick],b[pick]
                found[a] = True
                which[idx[a]] = b
                if early:
                    end[idx[a]],when[idx[a]] = nxt[a],t[idx[a]]+dt[a]
                else:
                    brackets.append((idx[a],s[a],dt[a],t[idx[a]]))
        t[idx] += dt
        keep = ~found & (t[idx]<deadline[idx]) & (cost[idx]<limit)
        if early:
            pending = ~keep & ~found
            end[idx[pending]],when[idx[pending]] = nxt[pending],t[idx[pending]]
        idx,s = idx[keep],nxt[keep]
    if brackets:
        j,leftstate,h,t0 = map(np.concatenate,zip(*brackets))
        left,right = h*0,h
        row = np.arange(len(j))
        b = which[j]
        for _ in range(24):
            mid = (left+right)/2
            root = Step(leftstate,m[j],mid)
            inside = Norm(root[row,b,:3])<20*(1-m[j,b])
            left,right = np.where(inside,mid,left),np.where(inside,right,mid)
        end[j],when[j] = root,t0+mid
    return end,when,which,cost


def Candidates(start,m,eta,limit):
    s,t,b,cost = Advance(start,m,eta,256,True)
    use = np.where(b>=0)[0]
    end,dt = Expand(s[use],m[use],b[use],True)
    X = GateInputs(start[use],s[use],m[use],b[use],t[use],cost[use],end,dt)
    return s,t,b,cost,use,end,t[use]+dt,X


def FitLive(X,y):
    mean,std = X.mean(0),np.maximum(X.std(0),1e-8)
    W = np.random.default_rng(42).normal(size=(X.shape[1],128))/np.sqrt(X.shape[1])
    def design(x):
        z = (x-mean)/std
        return np.c_[np.ones(len(z)),z,np.maximum(0,z@W)]
    A = design(X)
    w = np.zeros(A.shape[1])
    for _ in range(20):
        p = 1/(1+np.exp(-np.clip(A@w,-40,40)))
        grad = A.T@(p-y)+w
        w -= np.linalg.solve((A.T*(p*(1-p)))@A+np.eye(len(w)),grad)
        if Norm(grad)<1e-7:
            break
    return lambda z:design(z)@w


def PredictLive(start,m,eta,limit,model,cut):
    s,t,b,cost,use,end,when,X = Candidates(start,m,eta,limit)
    accept = model(X)>=cut
    take = np.zeros(len(m),bool)
    take[use] = accept
    s[take],t[take] = end[accept],when[accept]
    resume = (~take)&(cost<limit)&(t<200*np.pi/np.sqrt(1-m[:,2]))
    b[~take] = -1
    s[resume],t[resume],b[resume],cost[resume] = Advance(s[resume],m[resume],eta,limit,False,t[resume],cost[resume])
    return s,t,b,cost.sum(),take


def Check(s,t,b,m):
    valid = (b>=0)&(t<=200*np.pi/np.sqrt(1-m[:,2]))
    idx = np.where(valid)[0]
    u,r = Jacobi(s[idx],m[idx],b[idx])
    valid[idx] = (abs(Norm(r[:,:3])-20)<1e-5)&(Dot(r[:,:3],r[:,3:])>0)&(Norm(r[:,3:])**2>2/Norm(r[:,:3]))&(Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-m[idx,b[idx]]))
    return valid


if __name__ == '__main__':
    import sys
    legacy = '--legacy' in sys.argv
    uid,batch,cohort,x,y,k,train,val,test = Load(legacy=legacy)
    initial,truth,_,_ = States(x,y,k)
    print('eta,limit,method,n,valid,early,early_failed,strict,steps,median_seconds,gained,lost')
    for eta,limit in [(.15,2048),(.1,4096)]:
        group = train|val
        _,_,b,_,use,end,when,X = Candidates(initial[group],x[group,:3],eta,limit)
        ok = Errors(end,when,b[use],truth[group][use],x[group,:3][use],k[group][use],y[group,0][use])[0]
        fit = train[group][use]
        model = FitLive(X[fit],ok[fit])
        cuts = [Threshold(model(X),ok,~fit,tol) for tol in (0,.01)]
        start,m = initial[test],x[test,:3]
        stats = {}
        for rep in range(6 if legacy else 3):
            for mode in np.roll(np.arange(3),rep):
                tic = perf_counter()
                if mode==0:
                    s,t,b,c = Advance(start,m,eta,limit,False)
                    count,take = c.sum(),np.zeros(len(m),bool)
                else:
                    s,t,b,count,take = PredictLive(start,m,eta,limit,model,cuts[mode-1])
                valid = Check(s,t,b,m)
                elapsed = perf_counter()-tic
                ok = valid & Errors(s,t,b,truth[test],m,k[test],y[test,0])[0]
                if mode not in stats:
                    stats[mode] = (ok,valid,take,count,[])
                assert np.array_equal(stats[mode][0],ok)
                stats[mode][-1].append(elapsed)
        for mode in range(3):
            ok,valid,take,count,seconds = stats[mode]
            base = stats[0][0]
            print(eta,limit,['direct','zero','one_pct'][mode],len(m),valid.sum(),take.sum(),
                  (take&~ok).sum(),ok.sum(),count,round(np.median(seconds),5),
                  (ok&~base).sum(),(base&~ok).sum(),sep=',')
