"""Mixture likelihood for return status, membership and orbital populations."""
import csv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from law_reference import ROOT
from select_reference import ROOT as OLD
from blind_frame import features,SX
from audit_endpoints import Norm
from blind_train import invariants

TRAIN=slice(100300,700000)
SEEDS=(42,73,104)
MIX=8


def distribution(dim=3):
    return nn.Sequential(nn.Linear(21,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                         nn.Linear(256,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU(),
                         nn.Linear(192,4+3*MIX*(1+2*dim)))


def fields(y):
    # First three logits indicate escaper, fourth is no accepted return.
    z=y[:,4:].reshape(len(y),3,MIX,-1)
    loc,logsd=z[:,:,:,1:].chunk(2,dim=-1)
    return y[:,:4],z[:,:,:,0],loc,logsd.clamp(-4,1.5)


def observables(x,a):
    # Binding energy magnitude, eccentricity, escape speed at 20, duration in P0.
    m=x[:,:3]
    k=a[:,0].astype(int)
    f=m[np.arange(len(m)),k]
    mu=1-f
    r,v=a[:,2:5],a[:,5:8]
    inv=2/Norm(r)-Norm(v)**2/mu
    B=.5*m.prod(1)/f*inv
    e=Norm(np.cross(v,np.cross(r,v))/mu[:,None]-r/Norm(r)[:,None])
    return np.c_[B,e,Norm(a[:,11:14]),a[:,1]]


def train(compact=False,direct=False):
    prefix="compact_" if compact else ""
    if direct:
        assert not compact
        prefix="direct_"
    x=np.load(OLD/"inputs.npy",mmap_mode="r")[TRAIN]
    a=np.load(ROOT/"compact.npy") if compact else np.load(OLD/"outputs_full.npy",mmap_mode="r")[TRAIN]
    ok=a[:,0]>=0
    k=np.where(ok,a[:,0],3).astype(int)
    X=features(x)[0]
    o=observables(x[ok],a[ok])
    E=X[ok,5]
    excess=o[:,0]-np.maximum(0,-E)
    e=np.clip(o[:,1],1e-6,1-1e-6)
    target=np.c_[np.log(np.maximum(excess,1e-7)),np.log(e/(1-e)),np.log(o[:,3])]
    if direct:
        target=np.c_[np.log(o[:,0]),np.log(e/(1-e)),np.log(o[:,2]**2-.1),np.log(o[:,3])]
    center,scale=target.mean(0),target.std(0)
    Y=np.zeros((len(x),target.shape[1]))
    Y[ok]=(target-center)/scale
    mean=X.mean(0)*(SX>0)
    std=np.sqrt(((X-mean)**2).mean(0))
    print("training, counts, clipped excess",len(x),np.bincount(k),sum(excess<1e-7),flush=True)
    def gpu(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")
    Z=gpu((X-mean)/std)
    K=torch.as_tensor(k,device="cuda")
    T=gpu(Y)
    sx=gpu(SX)
    with (ROOT/f"{prefix}train.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","epoch","status_ce","continuous_nll","training_rows","clipped_excess"])
        for seed in SEEDS:
            torch.manual_seed(seed)
            model=distribution(target.shape[1]).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
            for epoch in range(60):
                opt.param_groups[0]["lr"]=.00008+.00192*(1+np.cos(np.pi*epoch/59))/2
                total=torch.zeros(2,device="cuda")
                for ids in torch.randperm(len(x),device="cuda").split(8192):
                    flip=torch.rand((len(ids),1),device="cuda")<.5
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        raw=model(Z[ids]*torch.where(flip,sx,1.))
                    logits,weight,loc,logsd=fields(raw.float())
                    cls=K[ids]
                    idx=torch.arange(len(ids),device="cuda"),cls.clamp_max(2)
                    sd=logsd[idx]
                    err=(T[ids,None,:]-loc[idx])*(-sd).exp()
                    comp=F.log_softmax(weight[idx],1)-(.5*err.square()+sd+.5*np.log(2*np.pi)).sum(-1)
                    reg=-torch.logsumexp(comp,1)
                    vals=torch.stack([F.cross_entropy(logits,cls),(reg*(cls!=3)).mean()])
                    opt.zero_grad(set_to_none=True)
                    vals.sum().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                    opt.step()
                    total+=vals.detach()*len(ids)/len(x)
                if epoch%5==4:
                    w.writerow([seed,epoch+1,*total.tolist(),len(x),sum(excess<1e-7)])
                    f.flush()
            torch.save(dict(model=model.state_dict(),mean=torch.tensor(mean),std=torch.tensor(std),
                            center=torch.tensor(center),scale=torch.tensor(scale)),ROOT/f"{prefix}law{seed}.pt")
            print(seed,total.tolist(),flush=True)


if __name__=="__main__":
    import sys
    train("--compact" in sys.argv,"--direct" in sys.argv)
