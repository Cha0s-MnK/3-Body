"""Predict expected RK work and reliability of coarse integration versus medium."""
import csv
import numpy as np
import torch
from torch import nn
from law_reference import ROOT
from select_scale import batch,Compile
from select_rank import features,label
from blind_frame import features as entry
from select_reference import ROOT as OLD

TRAIN=slice(100300,280300)


def net(n):
    return nn.Sequential(nn.Linear(n,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),
                         nn.Linear(192,96),nn.SiLU(),nn.Linear(96,2))


def train():
    x=np.load(OLD/"inputs.npy",mmap_mode="r")[TRAIN]
    y=np.load(OLD/"outputs_net.npy",mmap_mode="r")[TRAIN]
    ref=np.load(OLD/"outputs_full.npy",mmap_mode="r")[TRAIN]
    kernel=Compile(per_row=True)
    steps=[]
    fast=[]
    for start in range(0,len(x),30000):
        g=slice(start,start+30000)
        a,c=batch(kernel,x[g])
        np.testing.assert_allclose(a,ref[g],equal_nan=True,atol=1e-9)
        b,_=batch(kernel,x[g],eta=.1)
        steps.append(c)
        fast.append(b)
    steps=np.concatenate(steps)
    fast=np.vstack(fast)
    valid=ref[:,0]>=0
    # A missed or spurious exit is a disagreement. Both unresolved is agreement
    # on status alone, not proof of physical agreement.
    agree=~valid&(fast[:,0]<0)
    both=valid&(fast[:,0]>=0)
    agree[both]=label(x[both,:3],fast[both],ref[both])
    trust=label(x[:,:3],y,ref)
    np.savez(ROOT/"cost_labels.npz",steps=steps,trust=trust,agree=agree)
    print("labels",len(steps),agree.mean(),trust.mean(),flush=True)
    with (ROOT/"cost_train.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["name","epoch","bce","cost_mse"])
        for mode,X,good in [("cost",features(x,y),trust),("assist",entry(x)[0],agree)]:
            mean,std=X.mean(0),np.maximum(X.std(0),1e-7)
            Z=torch.as_tensor(((X-mean)/std).clip(-8,8),device="cuda",dtype=torch.float32)
            Y=torch.as_tensor(np.c_[good,steps/4096],device="cuda",dtype=torch.float32)
            torch.manual_seed(191)
            model=net(Z.size(1)).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
            for epoch in range(40):
                opt.param_groups[0]["lr"]=.00015+.00185*(1+np.cos(np.pi*epoch/39))/2
                total=torch.zeros(2,device="cuda")
                for j in torch.randperm(len(Z),device="cuda").split(4096):
                    out=model(Z[j])
                    a=nn.functional.binary_cross_entropy_with_logits(out[:,0],Y[j,0])
                    b=(nn.functional.softplus(out[:,1])-Y[j,1]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    (a+.25*b).backward()
                    opt.step()
                    total+=torch.stack([a,b]).detach()*len(j)/len(Z)
                w.writerow([mode,epoch+1,*total.tolist()])
            torch.save(dict(model=model.state_dict(),mean=torch.tensor(mean),std=torch.tensor(std)),ROOT/f"{mode}.pt")
            print(mode,total.tolist(),flush=True)


if __name__=="__main__":
    train()
