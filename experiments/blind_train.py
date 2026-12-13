"""Paired continuation of the frozen phase-free exchange specialist."""
import csv
import numpy as np
import torch
from torch.nn import functional as F
from moe_train import DEST,SOURCE,Extended,geometry,model
from orbit_frame import Features
from audit_endpoints import Com
from refined_score import angular,Energy
from pathlib import Path

OUT=Path("local/blind")


def invariants(x):
    z=np.zeros((len(x),1))
    m=x[:,:3]
    s=Com(m,np.c_[x[:,3],z,z,x[:,6:9]],np.c_[x[:,4:6],z,x[:,9:12]])
    return Energy(s,m),angular(s,m)


def loss(net,x,k,y,inv):
    state,_=net(x)
    j=torch.arange(len(k),device=x.device)
    o=state[:,3:].reshape(-1,3,13)[j,k]
    fit=F.cross_entropy(state[:,:3],k)+F.smooth_l1_loss(o,y,reduction="sum")/len(x)
    # Work in the orthonormal incoming frame. Outer potential at monopole order.
    f,prod,E=inv[:,:3].unbind(1)
    m=1-f
    a=o[:,1].clamp(-6,6).exp()
    h=(m*a*(1-o[:,5:7].square().sum(1)).clamp_min(1e-4)).sqrt()
    inner=F.normalize(o[:,2:5])*(h*prod/m)[:,None]
    r,v=20*F.normalize(o[:,7:10]),o[:,10:]
    L=inner+(f*m)[:,None]*torch.linalg.cross(r,v)
    energy=-.5*prod/a+.5*f*m*(v.square().sum(1)-.1)
    return torch.stack((fit,(energy-E).abs().mean(),(L-inv[:,3:]).norm(dim=1).mean()))


def train():
    d=np.load(SOURCE/"prepared.npz")
    n=len(d["k"])-len(d["split"])
    group=np.load(DEST/"routes.npz")["route"]==1
    ids=np.r_[np.flatnonzero(group[:n]),n+np.flatnonzero(group[n:]&(d["split"]==0))]
    size=group[:n].sum()
    assert size==220199
    x=(d["X"][ids]*d["std"]+d["mean"])
    k=d["k"][ids]
    m=x[:,:3]
    f=m[np.arange(len(m)),k]
    E,L=invariants(x)
    B=x[:,14:].reshape(-1,3,3)
    inv=np.c_[f,m.prod(1)/f,E,(B@L[:,:,None])[:,:,0]]
    raw=np.c_[x,geometry(x)]
    K=torch.from_numpy(k).cuda()
    Y=torch.from_numpy(d["E"][ids,:13]).float().cuda()
    I=torch.from_numpy(inv).float().cuda()
    with (OUT/"history.csv").open("w",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow("seed,mode,epoch,fit,energy,L,val_fit,val_energy,val_L".split(","))
        for seed in model.SEEDS:
            base=torch.load(DEST/"exchange"/f"s{seed}_w0.pt",map_location="cpu",weights_only=True)
            X=torch.from_numpy(((raw-base["mean"].numpy())/base["std"].numpy()).astype("f")).cuda()
            for mode,w in [("control",[1,0,0]),("physics",[1,3,.12])]:
                weights=torch.tensor(w,device="cuda",dtype=torch.float32)
                net=Extended().cuda()
                net.load_state_dict(base["model"])
                opt=torch.optim.AdamW(net.parameters(),lr=.0001,fused=True)
                rng=torch.Generator(device="cuda").manual_seed(seed+891)
                for epoch in range(20):
                    opt.param_groups[0]["lr"]=.00002+.00008*(1+np.cos(np.pi*epoch/19))/2
                    total=torch.zeros(3,device="cuda")
                    for j in torch.randperm(int(size),generator=rng,device="cuda").split(6882):
                        opt.zero_grad(set_to_none=True)
                        vals=loss(net,X[j],K[j],Y[j],I[j])
                        (vals@weights).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                        opt.step()
                        total+=vals.detach()*len(j)/size
                    with torch.no_grad():
                        v=loss(net,X[size:],K[size:],Y[size:],I[size:])
                        record=torch.cat([total,v]).tolist()
                        assert np.isfinite(record).all()
                        writer.writerow([seed,mode,epoch+1,*record])
                        fp.flush()
                torch.save(dict(model=net.state_dict(),mean=base["mean"],std=base["std"]),OUT/f"{mode}{seed}.pt")
                print(seed,mode,record,flush=True)


if __name__=="__main__":
    train()
