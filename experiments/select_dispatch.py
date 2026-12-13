"""Actual held-out dispatch timings with the lightweight reliability ensemble."""
import csv
from time import perf_counter
import numpy as np
import torch
from torch import nn
from select_rank import TEST,ROOT,features
from select_scale import Predictor,Compile,batch


def load(seed):
    data=torch.load(ROOT/f"rank{seed}.pt",map_location="cpu",weights_only=True)
    mean,std=data["mean"].numpy(),data["std"].numpy()
    net=nn.Sequential(nn.Linear(len(mean),128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),
                      nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1)).cuda()
    net.load_state_dict(data["model"])
    return net.eval(),mean,std


@torch.no_grad()
def propose(x,model,nets):
    out=[]
    probs=[]
    for z in np.array_split(x,6):
        p=model.predict(z,"separate")
        y=np.c_[p["k"],p["t"],p["u"],p["r"]]
        _,mean,std=nets[0]
        Z=torch.as_tensor(((features(z,y)-mean)/np.maximum(std,1e-8)).clip(-8,8),device="cuda",dtype=torch.float32)
        probs.append(np.mean([net(Z).flatten().sigmoid().cpu().numpy() for net,_,_ in nets],axis=0))
        out.append(y)
    return np.vstack(out),np.concatenate(probs)


def run():
    x=np.load(ROOT/"inputs.npy")[TEST]
    net=Predictor(42)
    nets=[load(s) for s in (42,73,104)]
    kernel=Compile(per_row=True)
    propose(x[:600],net,nets)
    full=np.load(ROOT/"outputs_full.npy",mmap_mode="r")[TEST]
    with (ROOT/"dispatch.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("coverage,n,network_seconds,seconds,requested,steps,returned".split(","))
        for fraction in [0,.002,.1,.5]:
            start=perf_counter()
            if fraction:
                out,score=propose(x,net,nets)
                ids=np.argsort(-score,kind="stable")
                mask=np.ones(len(x),bool)
                mask[ids[:round(fraction*len(x))]]=False
            else:
                out=np.empty_like(full)
                mask=np.ones(len(x),bool)
            tnet=perf_counter()-start
            steps=0
            for i in range(0,len(x),50000):
                block=np.flatnonzero(mask[i:i+50000])+i
                out[block],cost=batch(kernel,x[block])
                steps+=cost.sum()
            elapsed=perf_counter()-start
            np.testing.assert_allclose(out[mask],full[mask],equal_nan=True,atol=1e-9,rtol=1e-9)
            if fraction:
                np.testing.assert_array_equal(ids[:600],np.argsort(-np.load(ROOT/"rank.npy"),kind="stable")[:600])
            row=[fraction,len(x),tnet,elapsed,mask.sum(),steps,sum(out[:,0]>=0)]
            print(*row,flush=True)
            w.writerow(row)
            f.flush()


if __name__=="__main__":
    run()
