"""Paired phase parameterizations with the frozen element-network protocol."""
import torch
import numpy as np
import phase_train as model
from phase_advance import ROOT,SOURCE,MODES,targets

if __name__=="__main__":
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(torch.__version__,torch.cuda.get_device_name(),torch.version.cuda,flush=True)
    with np.load(SOURCE/"prepared.npz") as d:
        mean,std=d["mean"],d["std"]
        x=d["X"]*std+mean
        k,y=d["k"],d["E"].astype(float)
        n=len(x)-len(d["split"])
        v=torch.from_numpy(n+np.flatnonzero(d["split"]==0)).cuda()
        assert n==661802 and len(v)==278
        X,K=torch.from_numpy(d["X"]).cuda(),torch.from_numpy(k).cuda()
    trained={}
    for mode in MODES:
        trained[mode]=torch.from_numpy(targets(mode,x,k,y).astype("f")).cuda()
    for seed in model.SEEDS:
        for mode in MODES:
            print(mode,seed,flush=True)
            model.ROOT=ROOT/mode
            model.ROOT.mkdir(exist_ok=True,parents=True)
            model.train(seed,1,X,trained[mode],K,n,v,mean,std)
    print("peak allocated MiB",torch.cuda.max_memory_allocated()/2**20)
