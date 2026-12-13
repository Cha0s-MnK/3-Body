"""Separate untouched and selected audits. Never pool the two reference draws."""
import csv
import numpy as np
import torch
from blind_score import reference,OUT,feasible,passes,Norm,bodies,Energy,angular,sub
from select_gate import ROOT,SEEDS,Predictor,propose,calibrate,invariants
from manifold_train import RUN
from blind_audit import cached


def unpack(matrix):
    return matrix[:,0].astype(int),matrix[:,1],matrix[:,2:8],matrix[:,8:]


def cohort(group):
    if group=="previous":
        _,k,t,s,long=reference(True)
        x=np.load(OUT/"input.npz")["x"]
        ids=np.flatnonzero(np.load(OUT/"reference.npz")["k"]>=0)
        return ids,x[ids],k,t,s
    d=np.load(ROOT/f"{group}.npz")
    ok=d["k"]>=0
    x=d["x"][ok]
    return d["ids"][ok],x,d["k"][ok],d["t"][ok]*np.sqrt(1-x[:,2])/(2*np.pi),d["s"][ok]


def run():
    models=[Predictor(s) for s in SEEDS]
    clf,cuts,v,y=calibrate(models)
    lock=np.load(ROOT/"lock.npz")
    np.testing.assert_allclose(cuts,lock["cuts"])
    with (ROOT/"scores.csv").open("w",newline="") as fp,(ROOT/"audit.csv").open("w",newline="") as fa:
        log=csv.writer(fp)
        log.writerow("group,mode,seed,subset,n,returned,pair,strict,free,Emax,Lmax".split(","))
        audit=csv.writer(fa)
        audit.writerow("group,id,ref96,ref144,ref192,k,max_delta,confidence,free".split(","))
        flags={}
        for group in ["previous","population","trusted"]:
            ids,x,k,t,s=cohort(group)
            ref=x[:,:3],k,t,s
            E,L=invariants(x)
            def score(name,seed,a,valid=None,strict=False):
                pred,tp,u,r=a
                if valid is None:
                    valid=np.ones(len(x),bool)
                ok=np.zeros(len(x),bool)
                exact=ok.copy()
                ok[valid]=feasible(*sub(ref,valid),*sub(a,valid))
                if strict:
                    exact[valid]=passes(*sub(ref,valid),*sub(a,valid))
                state=bodies(x[valid,:3],pred[valid],u[valid],r[valid])
                de,dl=np.zeros(len(x)),np.zeros(len(x))
                de[valid]=abs(Energy(state,x[valid,:3])-E[valid])
                dl[valid]=Norm(angular(state,x[valid,:3])-L[valid])
                if name in ("decoded","control","reduced"):
                    assert max(de.max(),dl.max())<1e-9
                for label,g in [("all",k>=0),("exchange",k!=2),("retained",k==2)]:
                    log.writerow([group,name,seed,label,g.sum(),sum(g&valid),sum(g&valid&(k==pred)),
                                  sum(g&exact) if strict else "",sum(g&ok),de[g].max(),dl[g].max()])
                flags[f"{group}_{name}_{seed}"]=ok
                return ok
            flags[group+"_k"]=k
            for model,seed in zip(models,SEEDS):
                net,mean,std=model.network["reduced"]
                for mode in ("separate","reduced","control","decoded"):
                    if mode!="separate":
                        path=RUN if mode=="reduced" else ROOT
                        data=torch.load(path/f"{mode}{seed}.pt",map_location="cpu",weights_only=True)
                        net.load_state_dict(data["model"])
                    d=model.predict(x,"separate" if mode=="separate" else "reduced")
                    score(mode,seed,tuple(d[key] for key in ("k","t","u","r")))
            if group=="previous":
                continue
            raw=np.load(ROOT/f"{group}.npz")
            a,X,reject=propose(models,raw["x"])
            conf=np.where(reject,-1,clf(X))
            ok=flags[f"{group}_separate_42"]
            full=np.full(len(raw["k"]),-1)
            full[raw["k"]>=0]=ok
            if group=="trusted":
                # FP32 kernels can change with batch shape. Replay the original
                # ranking in the original five blocks, including nonselected rows.
                replay=[]
                pool=np.load(ROOT/"inputs.npy",mmap_mode="r")[300:100300]
                for block in np.array_split(pool,5):
                    _,xx,skip=propose(models,block)
                    replay.append(np.where(skip,-1,clf(xx)))
                np.testing.assert_allclose(np.concatenate(replay),lock["score"],atol=1e-10)
                fixed=lock["score"][raw["ids"]-300]
                print("max rebatching score shift",np.max(abs(conf-fixed)))
                conf=fixed
            for i,xx in enumerate(raw["x"]):
                audit.writerow([group,raw["ids"][i],cached(xx,0),cached(xx,1),
                                cached(xx,2) if raw["bits"][i]==192 else "",raw["k"][i],
                                raw["err"][i] if full[i]>=0 else "",conf[i],full[i] if full[i]>=0 else ""])
            for mode in ("net","full","0.9","0.5"):
                data=np.load(ROOT/f"outputs_{mode}.npy",mmap_mode="r")[ids]
                f=score("batch_"+mode,"",unpack(data),data[:,0]>=0,mode=="full")
                if mode=="net":
                    np.testing.assert_array_equal(f,ok)
    np.savez(ROOT/"cases.npz",**flags)


if __name__=="__main__":
    run()
