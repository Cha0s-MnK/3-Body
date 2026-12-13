"""Stratified held-out Brutus checks plus targeted and prior comparisons."""
import csv,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from refined_gpu import blocks,ROOT,OLD,ETA,LIMIT
from brutus_spot import check
from audit_endpoints import Jacobi,Norm

def tasks():
    with open("experiments/brutus_spot.csv") as f:
        prior={(int(r["block"]),int(r["row"])) for r in csv.DictReader(f) if r["source"]=="gpu"}
    assert len(prior)==1536
    rows=[]
    with (ROOT/"manifest.csv").open("w") as out:
        print("block,n,steps,max_finite_drift,pair_changed_or_missing,alerts,sha256",file=out)
        for i,path,idx,x,q in blocks():
            with np.load(path) as d,np.load(OLD/path.name) as old:
                np.testing.assert_array_equal(idx,d["row"])
                np.testing.assert_array_equal(x,d["x"])
                assert d["eta"]==ETA and d["limit"]==LIMIT
                k,s,t,drift=(d[key] for key in ("k","s","t","drift"))
                m=x[:,:3]
                band=np.digitize(q,[.2,.5])
                diff=s-old["s"][idx]
                dt=abs(t-old["t"][idx])*np.sqrt(1-m[:,2])/(2*np.pi)
                u,r=Jacobi(s,m,k)
                good=((k>=0)&(abs(Norm(r[:,:3])-20)<1e-5)&
                      ((r[:,:3]*r[:,3:]).sum(1)>0)&(Norm(r[:,3:])**2>2/Norm(r[:,:3]))&
                      (Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-m[np.arange(len(k)),k]))&
                      (t>0)&(t<=200*np.pi/np.sqrt(1-m[:,2]))&(drift<1e-8))
                changed=k!=old["k"][idx]
                alerts=(~good)|changed|(dt>.01)|(Norm(diff[:,:,:3]).max(1)>.01)|(Norm(diff[:,:,3:]).max(1)>.001)
                selected={j:"prior" for j,v in enumerate(idx) if (i,v) in prior}
                for b in range(3):
                    eligible=np.setdiff1d(np.flatnonzero(band==b),list(selected))
                    rng=np.random.default_rng([2026121327,i,b])
                    for j in rng.choice(eligible,64,replace=False):
                        selected[j]="fresh"
                for j in np.flatnonzero(alerts):
                    selected.setdefault(j,"targeted")
                print(i,len(x),d["steps"].sum(),np.nanmax(drift),changed.sum(),alerts.sum(),
                      hashlib.sha256(path.read_bytes()).hexdigest(),sep=",",file=out,flush=True)
                for j,group in selected.items():
                    rows.append(((group,i,idx[j],band[j],x[j],(s[j],t[j],k[j])),int(alerts[j])))
    assert len(set((r[1],r[2]) for r,a in rows))==len(rows)
    return sorted(rows,key=lambda item:(item[0][-1][2]<0,-item[1]))

def checked(r):
    g,i,j,b,x,ref=r
    if ref[2]<0:
        retry=ROOT/f"retry_{i}_{j}.npz"
        if retry.exists():
            with np.load(retry) as d:
                ref=d["s"][0],d["t"][0],d["k"][0]
    return check((g,i,j,b,x,ref))

if __name__=="__main__":
    selected=tasks()
    print(len(selected),"including",sum(a for _,a in selected),"alerts",flush=True)
    with (ROOT/"brutus.csv").open("w") as f,ThreadPoolExecutor(12) as pool:
        print("source,block,row,band,bits,converged,pair,dt_P0,dr,dv,strict,one_percent,absolute_1e_minus5,alert",file=f)
        for (_,alert),result in zip(selected,pool.map(checked,(r for r,a in selected))):
            print(*result,alert,sep=",",file=f,flush=True)
