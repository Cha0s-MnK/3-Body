"""Rescore archived physical states. Split on reference geometry only after prediction."""
from pathlib import Path
import csv
import sys
import numpy as np
from audit_endpoints import Jacobi, Norm
from refined_limits import passes
from refined_score import bodies


def groups(m,k,u):
    mu=1-m[np.arange(len(k)),k]
    r,v=u[:,:3],u[:,3:]
    a=1/(2/Norm(r)-Norm(v)**2/mu)
    e=Norm(np.cross(v,np.cross(r,v))/mu[:,None]-r/Norm(r)[:,None])
    assert (a>0).all() and (e<1).all()
    compact=a*(1+e)<=4
    return dict(all=np.ones(len(k),bool),small=compact,wide=~compact,
                exchange=k!=2,retained=k==2)


def score(write,ref,x,k,t,s,predictions):
    valid=k>=0
    m=x[valid,:3]
    k,t,s=k[valid],t[valid],s[valid]
    u,_=Jacobi(s,m,k)
    for name,data in predictions.items():
        y=data[valid]
        hit=y[:,0]>=0
        z=y[hit]
        ok=np.zeros(len(k),bool)
        ok[hit]=passes(m[hit],k[hit],t[hit],s[hit],z[:,0].astype(int),z[:,1],z[:,2:8],z[:,8:])
        for label,g in groups(m,k,u).items():
            write([ref,name,label,len(x),g.sum(),sum(hit&g),sum((y[:,0]==k)&g),sum(ok&g)])


def main():
    root=Path("local/law")
    x=np.load(root/"x.npy")
    pred={n:np.load(root/f"out_{n}.npz")["out"] for n in ("fine","medium","coarse","learned","random")}
    write=csv.writer(sys.stdout,lineterminator="\n").writerow
    write("reference,method,group,inputs,scorable,returned,pair,strict".split(","))
    with np.load(root/"brutus.npz") as d:
        np.testing.assert_array_equal(x[:300],d["x"])
        t=d["t"]*np.sqrt(1-x[:300,2])/(2*np.pi)
        score(write,"Brutus300",x[:300],d["k"],t,d["s"],{n:a[:300] for n,a in pred.items()})
    a=pred.pop("fine")
    k=a[:,0].astype(int)
    g=k>=0
    s=np.full((len(x),3,6),np.nan)
    s[g]=bodies(x[g,:3],k[g],a[g,2:8],a[g,8:])
    score(write,"fine60000",x,k,a[:,1],s,pred)
    root=Path("local/blind")
    with np.load(root/"reference.npz") as d:
        x=d["x"]
        np.testing.assert_array_equal(x,np.load(root/"input.npz")["x"])
        scale=np.sqrt(1-x[:,2])/(2*np.pi)
        pred={}
        costs=[]
        for n in ("medium","cascade","fine"):
            with np.load(root/f"{n}.npz") as z:
                # Skip the 278 earlier validation entries.
                assert len(z["k"])==278+len(x)
                k=z["k"][278:]
                c=z["cost"][278:]
                confirmed=d["k"]>=0
                costs.append([n,len(x),sum(k>=0),sum(confirmed),c[confirmed].sum(),
                              c[~confirmed].sum(),c.sum(),z["retry"][278:].sum() if "retry" in z else 0])
                hit=k>=0
                a=np.full((len(x),14),np.nan)
                a[:,0]=k
                a[:,1]=z["t"][278:]*scale
                a[hit,2:]=np.hstack(Jacobi(z["s"][278:][hit],x[hit,:3],k[hit]))
                pred[n]=a
        score(write,"Brutus900",x,d["k"],d["t"]*scale,d["s"],pred)


    if "--cost" in sys.argv:
        with Path("experiments/direct_cost.csv").open("w",newline="") as stream:
            log=csv.writer(stream,lineterminator="\n")
            log.writerow("method,inputs,returned,confirmed,steps_confirmed,steps_unconfirmed,steps_total,retries".split(","))
            log.writerows(costs)


if __name__=="__main__":
    main()
