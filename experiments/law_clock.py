"""Synchronized inference benchmarks. Full samples are timed, no oracle routes."""
from time import perf_counter
import csv
import numpy as np
import torch
from law_infer import Law,ROOT,features
from law_cost import net
from law_exit import compact
from select_scale import Compile,batch
from select_rank import features as reliability
from manifold_predict import Predictor


def load(name):
    d=torch.load(ROOT/f"{name}.pt",weights_only=True,map_location="cpu")
    model=net(len(d["mean"]))
    model.load_state_dict(d["model"])
    model.cuda().eval()
    @torch.no_grad()
    def run(X):
        Z=((X-d["mean"].numpy())/d["std"].numpy()).clip(-8,8)
        z=model(torch.as_tensor(Z,device="cuda",dtype=torch.float32))
        return torch.stack([z[:,0].sigmoid(),4096*torch.nn.functional.softplus(z[:,1])],1).cpu().numpy()
    return run


class Engine:
    def __init__(self):
        self.laws=[Law(False),Law(True)]
        self.kernel=Compile(per_row=True)
        self.prev=Predictor(42)
        self.cost,self.assist=load("cost"),load("assist")

    def call(self,x,mode):
        n=len(x)
        info={}
        if mode.startswith("law"):
            p,d=self.laws[int("tight" in mode)].sample(x,8 if "24" in mode else 1,371)
            return dict(probs=p,draws=d)
        eta=.05
        ask=np.ones(n,bool)
        limit=16384
        if mode=="fine":
            limit=262144
            eta=.00625
        if mode=="coarse":
            eta=.1
        if mode in ["learned","random"]:
            eta=np.full(n,.05)
            if mode=="learned":
                est=self.assist(features(x)[0])
                order=np.argsort(-est[:,0])
                info["estimate"]=est
            else:
                order=np.random.default_rng(382).permutation(n)
            eta[order[:int(.65*n)]]=.1
            info["fast"]=eta==.1
        if mode in ("net","confidence","cost"):
            a=self.prev.predict(x,"separate")
            out=np.c_[a["k"],a["t"],a["u"],a["r"]]
            if mode=="net":
                return dict(out=out)
            est=self.cost(reliability(x,out))
            priority=est[:,0]
            if mode=="cost":
                priority=est[:,0]-.15*(1-est[:,0])+np.where(est[:,0]>=.7,.035*np.log(est[:,1].clip(100,16384)/1000),0)
            ask[np.argsort(-priority)[:n//10]]=False
            info["estimate"]=est
        else:
            out=np.empty((n,14))
        out[ask],cost=batch(self.kernel,x[ask],limit,eta,compact if mode=="tight" else None)
        steps=np.zeros(n,int)
        steps[ask]=cost
        return dict(out=out,ask=ask,steps=steps,**info)


if __name__=="__main__":
    import sys
    x=np.load(ROOT/"x.npy")
    start=perf_counter()
    engine=Engine()
    modes=["net","medium","coarse","confidence","cost","learned","random","law3","law24","law_tight24","tight","fine"]
    repeat="--density-only" in sys.argv
    if repeat:
        modes=[key for key in modes if key.startswith("law")]
        with (ROOT/"time.csv").open() as old:
            kept=[r for r in list(csv.reader(old))[1:] if r[1] not in modes]
    for mode in modes:
        engine.call(x[:300],mode)
    torch.cuda.synchronize()
    print("setup",perf_counter()-start,flush=True)
    with (ROOT/"time.csv").open("w",newline="") as f:
        log=csv.writer(f)
        log.writerow(["run","mode","seconds","requests","steps","returned","fast"])
        if repeat:
            log.writerows(kept)
        for trial in range(3):
            for name in np.random.default_rng(951+trial).permutation(modes):
                if trial and name=="fine":
                    continue
                torch.cuda.synchronize()
                start=perf_counter()
                data=engine.call(x,name)
                torch.cuda.synchronize()
                elapsed=perf_counter()-start
                if trial==0:
                    np.savez(ROOT/f"out_{name}.npz",**data)
                else:
                    with np.load(ROOT/f"out_{name}.npz") as d:
                        for key,v in data.items():
                            np.testing.assert_allclose(v,d[key],equal_nan=True,rtol=1e-6,atol=1e-8)
                stat=[data[key].sum() if key in data else 0 for key in ("ask","steps","fast")]
                returned=sum(data["out"][:,0]>=0) if "out" in data else ""
                log.writerow([trial,name,elapsed,*stat[:2],returned,stat[2]])
                f.flush()
                print(trial,name,round(elapsed,3),flush=True)
