"""Predict the circular mean-longitude defect after the numerical encounter."""
from phase_advance import ROOT
import torch
from torch import nn
from torch.nn import functional as F
import math
import numpy as np

def net():
    return nn.Sequential(nn.Linear(25,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                         nn.Linear(256,256),nn.SiLU(),nn.Linear(256,2))

if __name__=="__main__":
    with np.load(ROOT/"tail.npz") as d:
        X,Y,Z=[torch.from_numpy(d[name]).cuda() for name in ("train","target","ev")]
    for seed in (42,73,104):
        torch.manual_seed(seed)
        model=net().cuda()
        optim=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
        for epoch in range(40):
            optim.param_groups[0]["lr"]=.0001+.0019*(1+math.cos(math.pi*epoch/40))/2
            total=torch.zeros((),device="cuda")
            for i in torch.randperm(len(X),device="cuda").split(8192):
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=F.smooth_l1_loss(model(X[i]).float(),Y[i],beta=.05)
                loss.backward()
                optim.step()
                total+=loss.detach()*len(i)
            if epoch%10==9:
                print(seed,epoch+1,total.item()/len(X),flush=True)
        model.eval()
        with torch.no_grad():
            pred=model(Z)
            assert torch.isfinite(pred).all()
            torch.save(model.state_dict(),ROOT/f"tail_{seed}.pt")
            np.save(ROOT/f"tail_{seed}.npy",pred.cpu().numpy())
