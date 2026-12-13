"""Separate outgoing orbit and reduced binary output networks for exchanges."""
from pathlib import Path
import csv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from blind_frame import Net,features,SX,P,A,DEST,SOURCE,model
from phase_advance import ROOT

RUN=Path("local/manifold")
SIGNS={"reduced":[1,1]+A+[1,1]+P,"escape":[1]+P+A+[1]}


class Branch(Net):
    def __init__(self,name):
        super().__init__()
        self.state=nn.Linear(384,3+3*len(SIGNS[name]))
        self.phase=nn.Identity()


def run():
    RUN.mkdir(exist_ok=True)
    d=np.load(SOURCE/"prepared.npz")
    ids=np.load(DEST/"routes.npz")["route"][:-len(d["split"])]==1
    x=np.concatenate([np.load(ROOT/f"crossings/{i:02}.npz")["x"] for i in range(17)])[ids]
    y=d["E"][:len(ids)][ids].astype(float)
    assert len(x)==220199
    raw,_=features(x)
    mean=raw.mean(0)*(SX>0)
    std=np.maximum(np.sqrt(((raw-mean)**2).mean(0)),1e-8)
    def gpu(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")
    X=gpu((raw-mean)/std)
    K=torch.from_numpy(d["k"][:len(ids)][ids]).cuda()
    n=y[:,7:10]
    v=y[:,10:13]
    H=np.cross(20*n,v)
    # Train conditional outgoing direction, specific angular momentum and log speed.
    Y={"escape":gpu(np.c_[y[:,0],n,H,np.log(np.linalg.norm(v,axis=1))]),
       "reduced":gpu(y[:,:10])}
    scales={"escape":gpu([1,3,3,3,.35,.35,.35,1]),"reduced":gpu([1]*7+[3]*3)}
    sx=gpu(SX)
    sy={a:gpu(b) for a,b in SIGNS.items()}
    with (RUN/"loss.csv").open("w",newline="") as fp:
        log=csv.writer(fp)
        log.writerow(["seed","epoch","reduced","escape"])
        for seed in model.SEEDS:
            torch.manual_seed(seed)
            nets={a:Branch(a).cuda() for a in SIGNS}
            optim=torch.optim.AdamW([p for net in nets.values() for p in net.parameters()],lr=.001,fused=True)
            rng=torch.Generator(device="cuda").manual_seed(seed+129)
            for epoch in range(100):
                optim.param_groups[0]["lr"]=.001*min(1,(epoch+1)/4)*(.04+.96*(1+np.cos(np.pi*epoch/99))/2)
                total=torch.zeros(2,device="cuda")
                for j in torch.randperm(len(x),generator=rng,device="cuda").split(4096):
                    flip=torch.rand((len(j),1),generator=rng,device="cuda")<.5
                    z=X[j]*torch.where(flip,sx,1.)
                    k=K[j]
                    optim.zero_grad(set_to_none=True)
                    losses=[]
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        for name,net in nets.items():
                            out=net(z)[0]
                            a=out[:,3:].reshape(len(k),3,-1)[torch.arange(len(k),device="cuda"),k]
                            target=Y[name][j]*torch.where(flip,sy[name],1.)
                            residual=(a-target)*scales[name]
                            losses.append(F.cross_entropy(out[:,:3],k)+
                                          F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.15,reduction="sum")/len(k))
                    vals=torch.stack(losses)
                    vals.sum().backward()
                    for net in nets.values():
                        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                    optim.step()
                    total+=vals.detach()*len(j)/len(x)
                if epoch%10==9:
                    assert torch.isfinite(total).all()
                    log.writerow([seed,epoch+1,*total.tolist()])
                    fp.flush()
            for name,net in nets.items():
                torch.save(dict(model=net.state_dict(),mean=torch.tensor(mean),std=torch.tensor(std)),RUN/f"{name}{seed}.pt")
            print(seed,total.tolist(),flush=True)


if __name__=="__main__":
    run()
