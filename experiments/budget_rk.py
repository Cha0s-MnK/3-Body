"""Budget-limited Newtonian control. NumPy only, G = M = a0 = 1."""
from audit_endpoints import Load, States, Norm, Jacobi
import numpy as np

I,J = [0,1,2],[1,2,0]


def Diff(s):
    return s[:,J]-s


def Rate(s,m):
    d = Diff(s[:,:,:3])
    g = d * (np.sum(d*d,axis=2,keepdims=True)**(-1.5))
    a = g*m[:,J,None] - g[:,[2,0,1]]*m[:,[2,0,1],None]
    return np.concatenate((s[:,:,3:],a),axis=2)


def Step(s,m,dt):
    h = dt[:,None,None]
    a = Rate(s,m)
    b = Rate(s+h*a/2,m)
    c = Rate(s+h*b/2,m)
    d = Rate(s+h*c,m)
    return s+h*(a+2*b+2*c+d)/6


def Energy(s,m):
    return .5*(m*Norm(s[:,:,3:])**2).sum(1)-(m*m[:,J]/Norm(Diff(s[:,:,:3]))).sum(1)


def Solve(start,m,eta,limit,radius_out=20):
    # For any candidate k, R_k = x_k / (1-m_k) in the COM frame.
    idx = np.arange(len(m))
    s,t = start.copy(),np.zeros(len(m))
    end = np.full_like(start,np.nan)
    times = np.full(len(m),np.nan)
    which = np.full(len(m),-1)
    cost = np.zeros(len(m),int)
    deadline = 200*np.pi/np.sqrt(m[:,:2].sum(1))
    for step in range(1,limit+1):
        if not len(idx):
            break
        w = m[idx]
        d = Diff(s)
        sep = Norm(d[:,:,:3])
        dt = eta*np.min(sep/np.sqrt((w+w[:,J])/sep+Norm(d[:,:,3:])**2),axis=1)
        dt = np.minimum(dt,deadline[idx]-t)
        nxt = Step(s,w,dt)
        cost[idx] = step
        found = np.zeros(len(idx),bool)
        a,b = np.where((Norm(nxt[:,:,:3])>=radius_out*(1-w)) & (Norm(s[:,:,:3])<radius_out*(1-w)))
        if len(a):
            left,right = np.zeros(len(a)),dt[a]
            row = np.arange(len(a))
            radius = radius_out*(1-w[a,b])
            for _ in range(24):
                mid = .5*(left+right)
                root = Step(s[a],w[a],mid)
                inside = Norm(root[row,b,:3])<radius
                left,right = np.where(inside,mid,left),np.where(inside,right,mid)
            u,r = Jacobi(root,w[a],b)
            good = ((r[:,:3]*r[:,3:]).sum(1)>0)&(Norm(r[:,3:])**2>2/Norm(r[:,:3]))&(Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-w[a,b]))
            for j in np.argsort(mid):
                if good[j] and not found[a[j]]:
                    z = idx[a[j]]
                    end[z],times[z],which[z] = root[j],t[a[j]]+mid[j],b[j]
                    found[a[j]] = True
        keep = ~found & (t+dt<deadline[idx])
        idx,s,t = idx[keep],nxt[keep],(t+dt)[keep]
    return end,times,which,cost


def Evaluate(initial,truth,m,k,time,eta,limit):
    s,t,b,cost = Solve(initial,m,eta,limit)
    dt = abs(t-time)*np.sqrt(1-m[:,2])/(2*np.pi)
    dr = Norm(s[:,:,:3]-truth[:,:,:3]).max(1)
    dv = Norm(s[:,:,3:]-truth[:,:,3:]).max(1)
    de = abs(Energy(s,m)-Energy(initial,m))
    strict = (b==k)&(dt<=1)&(dr<=1)&(dv<=.1)
    done = b>=0
    if done.any():
        _,r = Jacobi(s[done],m[done],b[done])
        assert np.max(abs(Norm(r[:,:3])-20))<1e-5
    return cost,done,strict,de,dt,dr,dv


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    initial,truth,_,_ = States(x,y,k)
    mask = val|test
    print('eta,split,budget,n,exits,strict,total_steps')
    for eta in (.3,.15,.075):
        cost,done,strict,*rest = Evaluate(initial[mask],truth[mask],x[mask,:3],k[mask],y[mask,0],eta,2048)
        for name,g in [('val',val),('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain')),('test',test)]:
            for limit in (128,256,512,1024,2048):
                sel = g[mask]
                ok = sel & (cost<=limit)
                print(eta,name,limit,sel.sum(),(done&ok).sum(),(strict&ok).sum(),
                      np.minimum(cost[sel],limit).sum(),sep=',')
