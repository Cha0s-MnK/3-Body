"""Secondary single-model gate. Separate GPU pseudo-label training and ranking pools."""
import csv
import numpy as np
import torch
from torch import nn
from select_reference import ROOT
from select_score import unpack
from manifold_predict import invariants,bodies,Energy,angular,Norm,Features
from free_phase import feasible

TRAIN=slice(100300,700000)
TEST=slice(700000,1000000)


def features(x,y):
    m=x[:,:3]
    F,B=Features(x,"orbit")
    E,L=invariants(x)
    k,t,u,r=unpack(y)
    s=bodies(m,k,u,r)
    speed=Norm(r[:,3:])
    delta=angular(s,m)-L
    f=m[np.arange(len(x)),k]
    h=np.cross(u[:,:3],u[:,3:])
    a=1/(2/Norm(u[:,:3])-Norm(u[:,3:])**2/(1-f))
    e=np.cross(u[:,3:],h)/(1-f[:,None])-u[:,:3]/Norm(u[:,:3])[:,None]
    return np.c_[m,x[:,3],x[:,6],F[:,12:14],np.eye(3)[k],np.log(t),speed,
                 np.log(a),Norm(e),Norm(h),E,Norm(L),np.log(1e-8+abs(Energy(s,m)-E)),
                 np.log(1e-7+Norm(delta)),np.log(1e-7+np.abs(delta)),
                 Norm(np.cross(r[:,:3],r[:,3:])),f,Norm(u[:,:3]),Norm(u[:,3:]),
                 (B@r[:,:3,None])[:,:,0]/20]


def label(m,net,solver):
    ok=np.zeros(len(m),bool)
    for j in range(0,len(m),8000):
        i=np.arange(j,min(j+8000,len(m)))
        i=i[solver[i,0]>=0]
        k,t,u,r=unpack(solver[i])
        ok[i]=feasible(m[i],k,t,bodies(m[i],k,u,r),*unpack(net[i]))
    return ok


def train():
    x=np.load(ROOT/"inputs.npy",mmap_mode="r")
    y=np.load(ROOT/"outputs_net.npy",mmap_mode="r")
    ref=np.load(ROOT/"outputs_full.npy",mmap_mode="r")
    target=label(x[TRAIN,:3],y[TRAIN],ref[TRAIN])
    X=np.vstack([features(x[i:i+50000],y[i:i+50000]) for i in range(0,len(x),50000)])
    assert np.isfinite(X).all()
    mean,std=X[TRAIN].mean(0),X[TRAIN].std(0)
    Z=torch.as_tensor(((X-mean)/np.maximum(std,1e-8)).clip(-8,8),device="cuda",dtype=torch.float32)
    Y=torch.as_tensor(target,device="cuda",dtype=torch.float32)
    scores=[]
    for seed in (42,73,104):
        torch.manual_seed(seed)
        model=nn.Sequential(nn.Linear(len(mean),128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),
                            nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
        for epoch in range(30):
            opt.param_groups[0]["lr"]=.0002+.0018*(1+np.cos(np.pi*epoch/29))/2
            for ids in torch.randperm(len(Y),device="cuda").split(8192):
                opt.zero_grad(set_to_none=True)
                logits=model(Z[TRAIN][ids]).flatten()
                loss=nn.functional.binary_cross_entropy_with_logits(logits,Y[ids])
                loss.backward()
                opt.step()
        with torch.no_grad():
            scores.append(torch.cat([model(b).flatten().sigmoid() for b in Z[TEST].split(30000)]).cpu().numpy())
        torch.save(dict(model=model.state_dict(),mean=torch.tensor(mean),std=torch.tensor(std)),ROOT/f"rank{seed}.pt")
    score=np.mean(scores,axis=0)
    assert np.isfinite(score).all()
    order=np.argsort(-score,kind="stable")
    ids=np.random.default_rng(35167).choice(order[:600],320,replace=False)+TEST.start
    np.save(ROOT/"rank_ids.npy",ids)
    np.save(ROOT/"rank.npy",score)
    print("locked 320 of top 600",score[order[599]],flush=True)


def validate():
    x=np.load(ROOT/"inputs.npy",mmap_mode="r")[TEST]
    y=np.load(ROOT/"outputs_net.npy",mmap_mode="r")[TEST]
    ref=np.load(ROOT/"outputs_full.npy",mmap_mode="r")[TEST]
    score=np.load(ROOT/"rank.npy")
    ok=label(x[:,:3],y,ref)
    order=np.argsort(-score,kind="stable")
    with (ROOT/"risk.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["top","coverage","min_score","returned","pass","fraction_all"])
        for n in [300,600,1500,3000,15000,30000,60000,150000,len(x)]:
            idx=order[:n]
            w.writerow([n,n/len(x),score[idx].min(),sum(ref[idx,0]>=0),sum(ok[idx]),ok[idx].mean()])


if __name__=="__main__":
    train()
    validate()
