"""Symmetry-augmented exchange specialists, fit before opening new references."""
import csv
import numpy as np
import torch
from torch import nn
from blind_predict import get_inputs,project,decode,physical_outer,circle
from blind_train import invariants,DEST,OUT,SOURCE,Features,Extended,geometry,model,loss

# Polar vectors reflect across the incoming orbital plane. Axial vectors
# acquire one extra minus sign. Both in-plane eccentricity coordinates are scalars.
P=[1.,1.,-1.]
A=[-1.,-1.,1.]
SX=np.array([1.]*6+P*4+A,dtype="f")
SY=np.array([1.]*2+A+[1.]*2+P*2,dtype="f")


def features(x):
    F,B=Features(x,"orbit")
    E,L=invariants(x)
    angular=(B@L[:,:,None])[:,:,0]
    pos=B[:,:,0]*x[:,3:4]
    vel=(B@x[:,6:9,None])[:,:,0]
    return np.c_[x[:,:3],F[:,12:14],E,pos,vel,geometry(F)[:,:6],angular],B


class Net(Extended):
    def __init__(self):
        super().__init__()
        self.layers[0]=nn.Linear(len(SX),384)


def infer(net,z,m,B):
    with torch.no_grad():
        y=net(z)[0]
        mirror=net(z*torch.tensor(SX,device="cuda"))[0]
        mirror[:,3:]*=torch.tensor(np.tile(SY,3),device="cuda")
        raw=((y+mirror)/2).cpu().numpy().astype(float)
    k=raw[:,:3].argmax(1)
    j=np.arange(len(k))
    o=raw[:,3:].reshape(-1,3,13)[j,k]
    u=decode(o[:,1:7],circle(np.zeros(len(k))),1-m[j,k],B)
    r=physical_outer((o[:,7:].reshape(-1,2,3)@B).reshape(-1,6))
    return k,np.exp(o[:,0]),u,r


def run():
    d=np.load(SOURCE/"prepared.npz")
    n=len(d["k"])-len(d["split"])
    ids=np.load(DEST/"routes.npz")["route"][:n]==1
    from phase_advance import ROOT
    x=np.concatenate([np.load(ROOT/f"crossings/{i:02}.npz")["x"] for i in range(17)])[ids]
    assert len(x)==220199
    k=d["k"][:n][ids]
    y=d["E"][:n,:13][ids]
    raw,_=features(x)
    ev=get_inputs()
    test,B=features(ev)
    m=x[:,:3]
    f=m[np.arange(len(x)),k]
    inv=np.c_[f,m.prod(1)/f,raw[:,5],raw[:,-3:]]
    mean=raw.mean(0)*(SX>0)
    std=np.maximum(np.sqrt(((raw-mean)**2).mean(0)),1e-8)
    def gpu(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")
    X=gpu((raw-mean)/std)
    Z=gpu((test-mean)/std)
    K=torch.from_numpy(k).cuda()
    Y,I=gpu(y),gpu(inv)
    sx,sy,si=gpu(SX),gpu(SY),gpu([1.]*3+A)
    with (OUT/"frame_history.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["seed","mode","epoch","fit","energy","L"])
        for seed in model.SEEDS:
            pred=np.load(OUT/f"pred{seed}.npz")
            np.testing.assert_array_equal(pred["x"],ev)
            ex=pred["gate"].argmax(1)==1
            for mode,w in [("frame",[1,0,0]),("frame_phys",[1,3,.12])]:
                torch.manual_seed(seed)
                net=Net().cuda()
                opt=torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
                rng=torch.Generator(device="cuda").manual_seed(seed+129)
                weights=gpu(w)
                for epoch in range(100):
                    opt.param_groups[0]["lr"]=.001*min(1,(epoch+1)/4)*(.04+.96*(1+np.cos(np.pi*epoch/99))/2)
                    total=torch.zeros(3,device="cuda")
                    for j in torch.randperm(len(x),generator=rng,device="cuda").split(4096):
                        flip=torch.rand((len(j),1),generator=rng,device="cuda")<.5
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            vals=loss(net,X[j]*torch.where(flip,sx,1.),K[j],
                                      Y[j]*torch.where(flip,sy,1.),I[j]*torch.where(flip,si,1.))
                        (vals@weights).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                        opt.step()
                        total+=vals.detach()*len(j)/len(x)
                    if epoch%10==9:
                        assert torch.isfinite(total).all()
                        writer.writerow([seed,mode,epoch+1,*total.tolist()])
                        f.flush()
                tag=OUT/f"{mode}{seed}.pt"
                torch.save(dict(model=net.state_dict(),mean=torch.tensor(mean),std=torch.tensor(std)),tag)
                out=infer(net,Z,ev[:,:3],B)
                net.load_state_dict(torch.load(tag,weights_only=True)["model"])
                for a,b in zip(out,infer(net,Z,ev[:,:3],B)):
                    np.testing.assert_array_equal(a,b)
                a=tuple(np.where(ex if z.ndim==1 else ex[:,None],z,pred[f"blind{i}"]) for i,z in enumerate(out))
                corrected,ok=project(ev,a)
                np.savez(OUT/f"{mode}{seed}.npz",ok=ok,
                         **{key+str(i):z for key,b in [("raw",a),("project",corrected)] for i,z in enumerate(b)})
                print(seed,mode,total.tolist(),flush=True)


if __name__=="__main__":
    run()
