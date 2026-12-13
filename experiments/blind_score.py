"""Deployment-style evaluations. References enter only after inference and dispatch."""
import csv
from pathlib import Path
import numpy as np
from audit_endpoints import Jacobi,Com,Norm
from blind_route import SOURCE,OUT,SEEDS,N,sub,prediction
from refined_score import bodies,angular,Energy
from free_phase import feasible,passes
from kepler_tail import Expand
from kepler_elements import elements,decode
from phase_data import phase

NEURAL=("direct","ballistic","reset","pooled","blind","control","physics","project_only","project")
FULL=("direct","ballistic","reset","switch","medium","fine","cascade")


def replace(a,ids,b):
    result=tuple(v.copy() for v in a)
    for v,w in zip(result,b):
        v[ids]=w
    return result


def integrate(a,x,rows,name):
    d=np.load(OUT/f"{name}.npz")
    k=d["k"][rows]
    ok=k>=0
    m=x[ok,:3]
    s,t=d["s"][rows][ok],d["t"][rows][ok]
    if name=="switch":
        s,dt=Expand(s,m,k[ok],True)
        t+=dt
    b=(k[ok],t*np.sqrt(1-m[:,2])/(2*np.pi),*Jacobi(s,m,k[ok]))
    return replace(a,ok,b),ok,d["cost"][rows]


def reference(test):
    if test:
        d=np.load(OUT/"reference.npz")
        g=d["k"]>=0
        rows=N+np.flatnonzero(g)
        k=d["k"][g]
        t=d["t"][g]*np.sqrt(1-d["x"][g,2])/(2*np.pi)
        truth=d["s"][g]
        long=np.load(OUT/"long.npz")["count"][g]>=2
    else:
        d=np.load(SOURCE/"prepared.npz")
        g=d["split"]==0
        rows=np.arange(N)
        k=d["k"][-len(g):][g]
        t=d["t"][g]
        truth=d["truth"][g]
        long=np.load("local/moe/routes.npz")["route"][-len(g):][g]==2
    return rows,k,t,truth,long


def evaluate(test=True,extra=True,seeds=SEEDS):
    rows,k,t,truth,long=reference(test)
    n=len(rows)
    j=np.arange(n)
    allrows=np.ones(n,bool)
    groups=dict(all=allrows,exchange=k!=2,retained=k==2,long=long,ex_short=(k!=2)&~long)
    if test:
        groups.update({f"band{i}":(rows-N)%3==i for i in range(3)})
    split="test" if test else "val"
    cases={}
    with (OUT/f"{split}.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("seed,model,group,n,pair,timed,outer,strict,free,requests,steps,median_dE,median_dL,median_abs_loga,median_abs_e,median_plane_deg".split(","))
        for seed in seeds:
            d=np.load(OUT/f"pred{seed}.npz")
            x=d["x"][rows]
            m=x[:,:3]
            z=np.zeros((n,1))
            start=Com(m,np.c_[x[:,3],z,z,x[:,6:9]],np.c_[x[:,4:6],z,x[:,9:]])
            E,L=Energy(start,m),angular(start,m)
            I=np.broadcast_to(np.eye(3),(n,3,3))
            ut,rt=Jacobi(truth,m,k)
            refel=elements(ut,1-m[j,k],I)
            ref=(m,k,t,truth)
            assert feasible(*ref,k,t,ut,rt).all()
            models={name:sub(prediction(d,name),rows) for name in NEURAL}
            if extra:
                for key in ("frame","frame_phys"):
                    saved=np.load(OUT/f"{key}{seed}.npz")
                    for field in ("raw","project"):
                        models[key+("_proj" if field=="project" else "")]=sub(prediction(saved,field),rows)
            costs={}
            valid={}
            requested={}
            for name in ("switch","medium","fine","cascade"):
                a,hit,cost=integrate(models["direct"],x,rows,name)
                models[name]=a
                costs[name]=cost
                requested[name]=allrows
                valid[name]=allrows if name=="switch" else hit
            ask=np.load(OUT/f"plan{seed}.npz")["ask"][rows]
            for index,name in enumerate(("long_gate","route40","route60","route80")):
                q=ask[:,index]
                models[name]=replace(models["project"],q,sub(models["cascade"],q))
                valid[name]=~q|valid["cascade"]
                requested[name]=q
                costs[name]=q*costs["cascade"]
            # Previous long-gate control kept the blind expert on missing crossings.
            q=ask[:,0]&valid["medium"]
            models["prev_gate"]=replace(models["blind"],q,sub(models["medium"],q))
            costs["prev_gate"]=ask[:,0]*costs["medium"]
            requested["prev_gate"]=ask[:,0]
            for name,a in models.items():
                pred,tp,u,r=a
                use=valid.get(name,allrows)
                right=(pred==k)&use
                timed=right&(abs(t-tp)<=1)
                state=bodies(m,pred,u,r)
                delta=state[j,k]-truth[j,k]
                outer=timed&(Norm(delta[:,:3])<=1)&(Norm(delta[:,3:])<=.1)
                strict=passes(*ref,*a)&use
                free=feasible(*ref,*a)&use
                assert np.all(~free|outer)
                if name=="project":
                    assert np.array_equal(free,feasible(*ref,*a,bins=19)&use)
                de=abs(Energy(state,m)-E)
                dl=Norm(angular(state,m)-L)
                el=elements(u,1-m[j,pred],I)
                da=abs(el[:,0]-refel[:,0])
                ecc=abs(Norm(el[:,4:])-Norm(refel[:,4:]))
                plane=np.rad2deg(np.arccos((el[:,1:4]*refel[:,1:4]).sum(1).clip(-1,1)))
                cost=costs.get(name,np.zeros(n,int))
                request=requested.get(name,np.zeros(n,bool))
                cases[f"{name}_{seed}"]=free
                for label,g in groups.items():
                    w.writerow([seed,name,label,g.sum(),(g&right).sum(),(g&timed).sum(),(g&outer).sum(),
                                (g&strict).sum() if name in FULL else "",(g&free).sum(),sum(request&g),sum(cost[g]),
                                *[np.median(a[g&use]) for a in (de,dl)],
                                *[np.median(a[g&right]) if (g&right).any() else "" for a in (da,ecc,plane)]])
                if name=="project":
                    ok=d["ok"][rows]
                    assert max(de[ok].max(),dl[ok].max())<1e-8
                    cs=phase(u)
                    changes=[]
                    for angle in np.arange(16)*2*np.pi/16:
                        c,s=np.cos(angle),np.sin(angle)
                        v=decode(el,cs@np.array([[c,s],[-s,c]]),1-m[j,pred],I)
                        changes.append(abs(Energy(bodies(m,pred,v,r),m)-E))
                    cases[f"rotation_{seed}"]=np.max(changes,axis=0)
                    cases[f"ok_{seed}"]=ok
    np.savez(OUT/f"{split}_cases.npz",rows=rows,k=k,long=long,**cases)


def reproduce():
    with Path("experiments/moe_scores.csv").open() as fp:
        old={(r["seed"],r["model"]):r for r in csv.DictReader(fp) if r["group"]=="val"}
    names=dict(direct="direct",ballistic="ballistic",reset="moe",pooled="pooled0",blind="moe0",switch="kepler")
    with (OUT/"val.csv").open() as fp:
        count=0
        for r in csv.DictReader(fp):
            if r["model"] in names and r["group"]=="all":
                row=old[r["seed"],names[r["model"]]]
                for col in ("pair","strict","free"):
                    assert row[col]==r[col],(r["model"],col,row[col],r[col])
                count+=1
        assert count==18


if __name__=="__main__":
    evaluate(False)
    reproduce()
    evaluate(True)
