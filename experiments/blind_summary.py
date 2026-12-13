"""Cost accounting, counterfactual policies and paired comparisons."""
import csv
import numpy as np
from blind_score import OUT,N,SEEDS,reference,sub,prediction,feasible,integrate,replace


def summarize(test):
    split="test" if test else "val"
    rows,k,t,truth,long=reference(test)
    cases=dict(np.load(OUT/f"{split}_cases.npz"))
    table={}
    groups=dict(all=np.ones(len(k),bool),exchange=k!=2,retained=k==2,long=long,ex_short=(k!=2)&~long)
    with (OUT/f"{split}.csv").open() as f:
        for r in csv.DictReader(f):
            if r["group"]=="all":
                table.setdefault(r["model"],[])
    subset=slice(N,None) if test else slice(N)
    total=len(np.load(OUT/"fine.npz")["k"][subset])
    full={n:np.load(OUT/f"{n}.npz") for n in ("switch","medium","fine","cascade")}
    with (OUT/f"{split}_cost.csv").open("w",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow("seed,model,draws,requests,refinements,steps,missing_requested,ref_requests,pass,uniform_expected_pass,uniform_expected_steps".split(","))
        for seed in SEEDS:
            d=np.load(OUT/f"pred{seed}.npz")
            plan=np.load(OUT/f"plan{seed}.npz")["ask"]
            grid=np.load(OUT/f"grid{seed}.npz")
            x=d["x"][rows]
            ref=x[:,:3],k,t,truth
            a=sub(prediction(grid,"a"),rows)
            b,hit,_=integrate(a,x,rows,"medium")
            q=grid["ask"][rows]
            cases[f"grid_{seed}"]=feasible(*ref,*a)
            cases[f"economy_{seed}"]=np.where(q,cases[f"medium_{seed}"],cases[f"grid_{seed}"])
            assert np.array_equal(cases[f"economy_{seed}"],feasible(*ref,*replace(a,q,sub(b,q)))&(~q|hit))
            cases[f"gridok_{seed}"]=grid["ok"][rows]
            for name,policy,method in [("prev_gate",plan[:,0],"medium"),("long_gate",plan[:,0],"cascade"),
                                        ("route40",plan[:,1],"cascade"),("route60",plan[:,2],"cascade"),
                                        ("route80",plan[:,3],"cascade"),("economy",grid["ask"],"medium"),
                                        *((s,np.ones(len(plan),bool),s) for s in full)]:
                solver=full[method]
                request=policy[subset]
                steps=solver["cost"][subset]
                retry=solver["retry"][subset] if method=="cascade" else np.zeros(total,bool)
                baseline="grid" if name=="economy" else "project"
                start=cases[f"{baseline}_{seed}"]
                end=cases[f"{method}_{seed}"]
                count=cases[f"{name}_{seed}"].sum()
                expected=start.sum()+request.mean()*(end.sum()-start.sum())
                if name=="prev_gate" or name in full:
                    expected=""
                writer.writerow([seed,name,total,request.sum(),(request&retry).sum(),steps[request].sum(),
                                 sum(request&(solver["k"][subset]<0)),policy[rows].sum(),count,
                                 expected,round(steps.sum()*request.mean())])
    with (OUT/f"{split}_counts.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["group","n","model","seed42","seed73","seed104","mean_percent"])
        for group,g in groups.items():
            for name in [*table,"grid","economy"]:
                values=[cases[f"{name}_{seed}"][g].sum() for seed in SEEDS]
                w.writerow([group,g.sum(),name,*values,round(100*np.mean(values)/g.sum(),3)])
    with (OUT/f"{split}_projection.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("seed,group,n,single_ok,grid_ok,rotation_p50,rotation_p95,rotation_max".split(","))
        for group,g in groups.items():
            for seed in SEEDS:
                ok=cases[f"ok_{seed}"]&g
                w.writerow([seed,group,g.sum(),ok.sum(),sum(cases[f"gridok_{seed}"]&g),
                            *np.percentile(cases[f"rotation_{seed}"][ok],[50,95,100])])
    rng=np.random.default_rng(2026121382)
    with (OUT/f"{split}_pairs.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("group,model,baseline,n,delta_pp,lo_pp,hi_pp".split(","))
        for group,g in groups.items():
            idx=rng.integers(g.sum(),size=(10000,g.sum()),dtype=np.int32)
            for name,old in [("control","blind"),("physics","control"),("project","physics"),
                             ("grid","project"),("grid","blind"),("frame","blind"),
                             ("frame_phys","frame"),("frame_phys_proj","frame_phys"),
                             ("route60","prev_gate"),("route60","switch"),("route60","medium"),
                             ("route60","economy"),("economy","switch"),("route80","medium")]:
                if name not in table and name not in ("economy","grid"):
                    continue
                delta=100*np.mean([cases[f"{name}_{s}"][g].astype(float)-cases[f"{old}_{s}"][g] for s in SEEDS],0)
                low,high=np.percentile(delta[idx].mean(1),[2.5,97.5])
                w.writerow([group,name,old,g.sum(),round(delta.mean(),3),round(low,3),round(high,3)])


if __name__=="__main__":
    summarize(False)
    summarize(True)
