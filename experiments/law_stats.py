"""All-draw and conditional population metrics. Bootstrap units are inputs."""
import csv
from contextlib import ExitStack
import numpy as np
from law_train import ROOT,observables,Norm
from law_infer import witness
from audit_endpoints import Jacobi
from blind_score import bodies,feasible,passes
from blind_audit import cached

x=np.load(ROOT/"x.npy")
n=len(x)
groups={"all":np.ones(n,bool),**{f"band{i}":np.arange(n)%3==i for i in range(3)}}
names=["B","e","v20","T"]


def table(a):
    ok=a[:,0]>=0
    d=np.zeros((len(a),1,5))
    d[:,0,0]=a[:,0]
    d[ok,0,1:]=observables(x[ok],a[ok])
    return d


def load(name):
    with np.load(ROOT/f"out_{name}.npz") as z:
        if "out" in z:
            d=table(z["out"])
            p=np.eye(4)[d[:,0,0].astype(int)]
        else:
            p=z["probs"].astype(float)
            d=z["draws"][:,:,:5]
        assert np.isfinite(d).all()
        return d,p


def ratios(p,g):
    ret=p[g,:3].sum(1)
    ex=p[g,:2].sum(1)
    frac=ex.mean()/ret.mean()
    return ret.mean(),frac,(ex-frac*ret)/ret.mean()


def vec(d):
    # Four class indicators plus fixed-scale continuous coordinates.
    k=d[:,:,0].astype(int)
    z=d[:,:,1:].copy()
    z[:,:,[0,3]]=np.log(z[:,:,[0,3]].clip(1e-15))
    z=(z-[-3,.5,.6,1.5])/[1,.3,.35,1.]
    z[k<0]=0
    return np.concatenate([np.eye(4)[k],z],axis=-1)


def energy_score(d,target):
    # Pair independent draws within each seed and across seeds using a
    # balanced split with the same component weights in each half.
    out=[]
    for j in range(0,n,5000):
        a=vec(d[j:j+5000])
        truth=vec(target[j:j+5000])
        dist=Norm(a-truth).mean(1)
        if a.shape[1]>1:
            left=a[:,::2]
            right=a[:,1::2]
            pair=np.zeros(len(a))
            for i in range(3):
                pair+=Norm(left-np.roll(right,4*i,axis=1)).mean(1)/3
            dist-=.5*pair
        out.append(dist)
    return np.concatenate(out)


def ci(z):
    return 1.96*z.std(ddof=1)/np.sqrt(len(z))


def marginal(v,t):
    a,b=np.sort(v),np.sort(t)
    # Two-sample KS at the reference jumps and their left limits.
    left=np.searchsorted(a,b,side="left")/len(a)
    right=np.searchsorted(a,b,side="right")/len(a)
    ks=max(abs(left-np.arange(len(b))/len(b)).max(),abs(right-np.arange(1,len(b)+1)/len(b)).max())
    return [ks,*np.quantile(a,[.05,.5,.95,.99]),np.mean(a)]


def joint(a,b):
    bins=[np.r_[-np.inf,np.quantile(v,[.2,.4,.6,.8]),np.inf] for v in b[:,:3].T]
    def hist(v):
        return np.histogramdd(v[:,:3],bins=bins)[0]/len(v)
    C=np.corrcoef(np.c_[np.log(a[:,0]),a[:,1],a[:,2]].T)
    return [.5*abs(hist(a)-hist(b)).sum(),C[0,1],C[0,2],C[1,2]]


def compare(ref,models,w):
    target,gold=load(ref)
    for mode in [ref,*models]:
        d,p=load(mode)
        score=energy_score(d,target)
        brier=((p-gold)**2).sum(1)
        for group,g in groups.items():
            rate,frac,dev=ratios(p,g)
            r0,f0,d0=ratios(gold,g)
            diff=(p[g,3]-gold[g,3])
            w["status"].writerow([ref,mode,group,g.sum(),rate,frac,rate-r0,ci(diff),
                                  frac-f0,ci(dev-d0),brier[g].mean(),score[g].mean(),ci(score[g])])
        for label,low,high in [("all",0,3),("exchange",0,2),("retained",2,3)]:
            def selected(z):
                return z[(z[:,:,0]>=low)&(z[:,:,0]<high)][:,1:]
            a,b=selected(d),selected(target)
            w["joint"].writerow([ref,mode,label,len(a),*joint(a,b)])
            for col,title in enumerate(names):
                w["marginal"].writerow([ref,mode,label,title,*marginal(a[:,col],b[:,col])])
        print(ref,mode,flush=True)


def point(ref,models,w):
    true=np.load(ROOT/f"out_{ref}.npz")["out"]
    for mode in models:
        d=np.load(ROOT/f"out_{mode}.npz")
        a=d["out"]
        ok=(true[:,0]>=0)&(a[:,0]>=0)
        ids=np.flatnonzero(ok)
        strict=free=0
        for block in np.array_split(ids,12):
            b=true[block]
            k=b[:,0].astype(int)
            m=x[block,:3]
            s=bodies(m,k,b[:,2:8],b[:,8:])
            y=a[block]
            args=(m,k,b[:,1],s,y[:,0].astype(int),y[:,1],y[:,2:8],y[:,8:])
            free+=feasible(*args).sum()
            strict+=passes(*args).sum()
        w["point"].writerow([ref,mode,(true[:,0]>=0).sum(),ok.sum(),sum(true[:,0]==a[:,0]),
                              strict if mode not in ("net","confidence","cost") else "",free])


def check(w):
    d=np.load(ROOT/"brutus.npz")
    np.testing.assert_array_equal(d["x"],x[:300])
    ok=d["k"]>=0
    k=d["k"][ok]
    t=d["t"][ok]*np.sqrt(1-x[:300,2][ok])/(2*np.pi)
    for i,xx in enumerate(x[:300]):
        w["brutus"].writerow([i,cached(xx,0),cached(xx,1),cached(xx,2) if d["bits"][i]==192 else "",
                              d["k"][i],d["err"][i] if ok[i] else ""])
    for name in ["fine","medium","coarse","learned","random","net","cost","confidence","tight","fine_tight"]:
        y=np.load(ROOT/f"out_{name}.npz")["out"][:300][ok]
        j=y[:,0]>=0
        z=y[j]
        args=(x[:300,:3][ok][j],k[j],t[j],d["s"][ok][j],z[:,0].astype(int),z[:,1],z[:,2:8],z[:,8:])
        w["point"].writerow(["Brutus",name,ok.sum(),j.sum(),sum(k==y[:,0]),
                              passes(*args).sum() if name not in ("net","cost","confidence") else "",feasible(*args).sum()])
    for mode in ["law24","law_tight24"]:
        draws=np.load(ROOT/f"out_{mode}.npz")["draws"]
        count=changed=0
        mx=np.zeros(2)
        for j in range(0,n,2000):
            a=draws[j:j+2000]
            row,col=np.where(a[:,:,0]>=0)
            b=a[row,col]
            err=witness(x[row+j],b)
            mx=np.maximum(mx,[e.max() for e in err])
            count+=len(b)
            changed+=sum(b[:,5])
        w["checks"].writerow([mode,count,changed,*mx])
        assert mx.max()<1e-8


if __name__=="__main__":
    headers=dict(status="ref,model,group,n,return_fraction,exchange_given_return,return_delta,return_halfwidth,exchange_delta,exchange_halfwidth,brier,energy_score,energy_halfwidth",
                 joint="ref,model,group,draws,tv125,logB_e,logB_v,e_v",
                 marginal="ref,model,group,coordinate,ks,p05,p50,p95,p99,mean",
                 point="ref,model,n,returned,matching_status_or_pair,strict,free",
                 checks="model,draws,adjusted,max_dE,max_dL",
                 brutus="id,ref96,ref144,ref192,k,max_delta")
    with ExitStack() as stack:
        w={}
        for name,h in headers.items():
            w[name]=csv.writer(stack.enter_context((ROOT/f"{name}.csv").open("w",newline="")))
            w[name].writerow(h.split(","))
        check(w)
        point("fine",["net","medium","coarse","learned","random","confidence","cost"],w)
        point("fine_tight",["tight"],w)
        compare("fine",["medium","coarse","learned","random","net","confidence","cost","law24","direct"],w)
        compare("fine_tight",["tight","law_tight24","direct_tight","law24","net"],w)
