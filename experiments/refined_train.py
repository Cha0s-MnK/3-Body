"""Unchanged network, optimizer and batch order. Only the inner targets change."""
import numpy as np
import torch
import phase_train as model
from refined_gpu import ROOT

if __name__=="__main__":
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(torch.__version__,torch.cuda.get_device_name(),torch.version.cuda,flush=True)
    with np.load(ROOT/"prepared.npz") as d:
        X,Y,E,K=[torch.from_numpy(d[key]).cuda() for key in ("X","Y","E","k")]
        mean,std=d["mean"],d["std"]
        n=len(X)-len(d["split"])
        v=torch.from_numpy(n+np.flatnonzero(d["split"]==0)).cuda()
        assert n==661802 and len(v)==278
    for seed in model.SEEDS:
        for name,target,weight in (("cart",Y,0),("cart",Y,1),("elements",E,1)):
            model.ROOT=ROOT/name
            model.ROOT.mkdir(exist_ok=True)
            model.train(seed,weight,X,target,K,n,v,mean,std)
    print("peak allocated MiB",torch.cuda.max_memory_allocated()/2**20)
