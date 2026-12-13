"""Hard routing with three disjoint expert populations and paired phase ablations."""
from pathlib import Path
import numpy as np
import torch
import phase_train as model
from phase_advance import SOURCE,targets,longitude,angle,circle,azimuth
from advance_geometry import geometry

DEST=Path("local/moe")


class Extended(model.Network):
    def __init__(self):
        super().__init__()
        self.layers[0]=torch.nn.Linear(31,model.WIDTH)


def gate_loss(net,x,y,k):
    state,_=net(x)
    ce=torch.nn.functional.cross_entropy(state[:,:3],k)
    return torch.stack((ce,ce*0,ce*0))


def run():
    model.Network=Extended
    original=model.losses
    d=np.load(SOURCE/"prepared.npz")
    x=d["X"]*d["std"]+d["mean"]
    k,y=d["k"],d["E"].astype(float)
    n=len(x)-len(d["split"])
    route=np.load(DEST/"routes.npz")["route"]
    f=np.c_[x,geometry(x)]
    mean,std=f[:n].mean(0),np.maximum(f[:n].std(0),1e-8)
    X=torch.from_numpy(((f-mean)/std).astype("f")).cuda()
    old=targets("ballistic",x,k,y)
    new=old.copy()
    ex=k!=2
    ev=y[ex,5:7]
    peri=angle(ev)
    new[ex,13:]=circle(longitude(y[ex,13:],ev)-peri)
    assert np.max(abs(azimuth(angle(new[ex,13:])+peri,ev)-y[ex,13:]))<1e-4
    Y=[torch.from_numpy(a.astype("f")).cuda() for a in (new,old)]
    K,R=[torch.from_numpy(a).long().cuda() for a in (k,route)]
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    for seed in model.SEEDS:
        for name,label,weights in [("gate",None,[0]),("retain",0,[1,0]),
                                   ("exchange",1,[1,0]),("long",2,[1,0]),
                                   ("old_exchange",1,[1]),("old_long",2,[1]),
                                   ("pooled",None,[0])]:
            mask=np.ones(len(x),bool) if label is None else route==label
            ids=np.r_[np.flatnonzero(mask[:n]),np.arange(n,len(x))]
            size=len(ids)-len(d["split"])
            val=size+np.flatnonzero(mask[n:]&(d["split"]==0))
            v=torch.from_numpy(val).cuda()
            idx=torch.from_numpy(ids).long().cuda()
            model.ROOT=DEST/name
            model.ROOT.mkdir(exist_ok=True)
            model.BATCH=min(8192,(size+31)//32)
            model.losses=gate_loss if name=="gate" else original
            for w in weights:
                print(name,seed,w,size,flush=True)
                model.train(seed,w,X[idx],Y[int(name.startswith("old"))][idx],
                            (R if name=="gate" else K)[idx],size,v,mean,std)


if __name__=="__main__":
    run()
