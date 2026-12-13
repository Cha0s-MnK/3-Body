"""Resume from event brackets at 5 and 10 or finish at 20. FP64."""
import numpy as np
from gpu_rk import Compile,Buffer,Com,Step,Norm,Energy,Jacobi
from kepler_tail import Expand


def roots(a,b,m,h,radius):
    target=radius*(1-m)
    ra,rb=Norm(a[:,:,:3]),Norm(b[:,:,:3])
    i,k=np.where((ra<target)&(rb>=target))
    D=target[i,k]
    dt=h[i]
    lo,hi=np.zeros(len(i)),dt.copy()
    mid=dt*(D-ra[i,k])/(rb[i,k]-ra[i,k])
    idx=np.arange(len(i))
    for _ in range(40):
        root=Step(a[i],m[i],mid)
        r=root[idx,k,:3]
        diff=Norm(r)-D
        if np.max(abs(diff)/D,initial=0)<1e-11:
            break
        slope=(r*root[idx,k,3:]).sum(1)/Norm(r)
        lo=np.where(diff<0,mid,lo)
        hi=np.where(diff>=0,mid,hi)
        candidate=mid-diff/np.maximum(slope,1e-12)
        mid=np.where(abs(diff)<1e-12*D,mid,np.where((candidate>lo)&(candidate<hi),candidate,(lo+hi)/2))
    else:
        raise ArithmeticError("crossing")
    u,r=Jacobi(root,m[i],k)
    mu=1-m[i,k]
    bound=Norm(u[:,3:])**2*Norm(u[:,:3])<2*mu
    escape=((r[:,:3]*r[:,3:]).sum(1)>0)&(Norm(r[:,3:])**2>2/Norm(r[:,:3]))
    ids=np.flatnonzero(bound&escape)
    ids=ids[np.argsort(mid[ids])]
    ids=ids[np.unique(i[ids],return_index=True)[1]]
    return i[ids],k[ids],root[ids],mid[ids]


def solve(kernels,x,eta,limit,staged=True,tide=.003,chunk=1024):
    n=len(x)
    m=x[:,:3]
    z=np.zeros((n,1))
    initial=Com(m,np.c_[x[:,3],z,z,x[:,6:9]],np.c_[x[:,4:6],z,x[:,9:]])
    E=Energy(initial,m)
    state=np.c_[initial.reshape(n,18),m,z,200*np.pi/np.sqrt(1-m[:,2]),z+eta,z,z]
    end=np.full_like(initial,np.nan)
    time=np.full(n,np.nan)
    pair=np.full(n,-1)
    switch=np.zeros(n,int)
    steps=np.zeros(n,int)
    stage=np.full(n,5 if staged else 20)
    for radius in ([5,10,20] if staged else [20]):
        while True:
            ids=np.flatnonzero((stage==radius)&(steps<limit)&(state[:,21]<state[:,22]))
            if not len(ids):
                break
            budget=int(min(chunk,limit-steps[ids].max()))
            buf=Buffer(state[ids])
            kernels[radius](((len(ids)+127)//128,1),(128,1),buf,len(ids),budget)
            state[ids]=buf.read()
            buf.free()
            steps[ids]+=budget-state[ids,25].astype(int)
            hit=ids[state[ids,24]>0]
            if not len(hit):
                continue
            a=state[hit,:18].reshape(-1,3,6)
            h=state[hit,24]
            b=Step(a,m[hit],h)
            i,k,s,dt=roots(a,b,m[hit],h,radius)
            rows=hit[i]
            t=state[rows,21]+dt
            # Continue from the original step endpoint, without splitting RK4.
            state[hit,:18]=b.reshape(-1,18)
            state[hit,21]+=h
            steps[hit]+=1
            if radius<20:
                stage[hit]=radius*2
            if not len(rows):
                continue
            if radius<20:
                mass=m[rows]
                u,r=Jacobi(s,mass,k)
                f=mass[np.arange(len(k)),k]
                axis=1/(2/Norm(u[:,:3])-Norm(u[:,3:])**2/(1-f))
                perturb=f/(1-f)*(axis/radius)**3
                drift=abs(Energy(s,mass)-E[rows])
                use=(perturb<tide)&(drift<1e-5)&(axis<radius*.4)
                if not use.any():
                    continue
                rows,k=rows[use],k[use]
                s,extra=Expand(s[use],mass[use],k,True)
                t=t[use]+extra
                ontime=t<=state[rows,22]
                rows,k,s,t=[a[ontime] for a in (rows,k,s,t)]
            stage[rows]=0
            switch[rows]=radius
            end[rows],pair[rows],time[rows]=s,k,t
    assert np.all(steps<=limit)
    return dict(s=end,k=pair,t=time,steps=steps,switch=switch)
