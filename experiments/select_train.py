"""Paired fine-tuning with gradients through the constrained Jacobi decoder."""
import csv
import numpy as np
import torch
from torch.nn import functional as F
from manifold_train import RUN,Branch,SIGNS,SX,P,A,ROOT as ADV,DEST,SOURCE,features
from manifold_predict import constrained
from select_reference import ROOT


def dot(x,y):
    return (x*y).sum(1,keepdim=True)


def decode(o,aux):
    # All directions in the incoming orbital basis. The first two masses
    # belong to the new binary, in increasing order of original index.
    i,j,f,E=aux[:,:4].split(1,1)
    L,axis=aux[:,4:7],aux[:,7:10]
    mu=1-f
    b=i*j/mu
    c=f*mu
    lh=F.normalize(L)
    n0=F.normalize(o[:,7:10])
    z0=F.normalize(o[:,2:5])
    ecc=o[:,5:7]
    ecc=ecc/(ecc.norm(dim=1,keepdim=True)/.999).clamp_min(1)
    a=torch.minimum(o[:,1:2].exp(),.999*b*mu/(2*(-E).clamp_min(1e-12)))
    cosine=dot(n0,lh)
    for _ in range(32):
        J=b*torch.sqrt(mu*a*(1-dot(ecc,ecc)))
        limit=.999999*J/L.norm(dim=1,keepdim=True)
        alpha=torch.minimum(limit,torch.maximum(-limit,cosine))
        n=lh*alpha+torch.sqrt((1-alpha.square()).clamp_min(1e-14))*F.normalize(n0-cosine*lh)
        h=dot(L,n)/J
        z=n*h+torch.sqrt((1-h.square()).clamp_min(1e-12))*F.normalize(z0-dot(z0,n)*n)
        p=F.normalize(axis-dot(axis,z)*z)
        sep=p*a*(1-dot(ecc,ecc))/(1+ecc[:,:1])
        tangent=torch.linalg.cross(L-J*z,n)/(20*c)
        V=-f*(i/(20*n+sep*j/mu).norm(dim=1,keepdim=True)+j/(20*n-sep*i/mu).norm(dim=1,keepdim=True))
        vt2=dot(tangent,tangent)
        radial2=2*(E+.5*i*j/a-V)/c-vt2
        bad=(radial2<=1e-10)|(radial2+vt2<=.10000001)
        if not bad.any():
            v=tangent+n*radial2.sqrt()
            return torch.cat([o[:,:1],a.log(),z,ecc,n,v],1)
        # Discrete active sets are not differentiated. Gradients flow through
        # the chosen scale, angular constraint and radial energy equation.
        a=torch.where(bad,.9*a,a)
    raise ArithmeticError("infeasible")


def run():
    d=np.load(SOURCE/"prepared.npz")
    ids=np.load(DEST/"routes.npz")["route"][:-len(d["split"])]==1
    x=np.concatenate([np.load(ADV/f"crossings/{i:02}.npz")["x"] for i in range(17)])[ids]
    raw,B=features(x)
    k=d["k"][:len(ids)][ids]
    y=d["E"][:len(ids)][ids,:13].astype(float)
    assert len(k)==220199 and k.max()==1
    j=np.arange(len(k))
    aux=np.c_[x[j,1-k],x[:,2],x[j,k],raw[:,5],raw[:,-3:],B[:,:,0]]
    def gpu(a):
        return torch.as_tensor(a,device="cuda",dtype=torch.float64)
    Y,I=gpu(y),gpu(aux)
    K=torch.from_numpy(k).cuda()
    sx=gpu(SX).float()
    sy=gpu(SIGNS["reduced"]+P)
    si=gpu([1]*4+A+P)
    weights=gpu([1]*7+[3]*3+[1]*3)
    test=slice(0,256)
    o=Y[test,:10].clone().requires_grad_(True)
    temp=decode(o,I[test])
    v=temp.detach().cpu().numpy()
    z=(y[test,None,2:5]@B[test])[:,0]
    n=(y[test,None,7:10]@B[test])[:,0]
    u,r,_,_=constrained(x[test],k[test],np.c_[y[test,1],z,y[test,5:7]],n)
    np.testing.assert_allclose((v[:,None,10:]@B[test])[:,0],r[:,3:],atol=1e-8)
    torch.autograd.gradcheck(lambda z:decode(z,I[:3]),(o[:3],),atol=1e-4,rtol=1e-3)
    print("Parity and gradient checks passed",flush=True)
    with (ROOT/"train.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["seed","epoch","control","decoded"])
        for seed in (42,73,104):
            base=torch.load(RUN/f"reduced{seed}.pt",map_location="cpu",weights_only=True)
            X=gpu((raw-base["mean"].numpy())/base["std"].numpy()).float()
            nets=[Branch("reduced").cuda() for _ in range(2)]
            for net in nets:
                net.load_state_dict(base["model"])
            optim=torch.optim.AdamW([p for net in nets for p in net.parameters()],lr=.0001,fused=True)
            rng=torch.Generator(device="cuda").manual_seed(seed+929)
            for epoch in range(20):
                optim.param_groups[0]["lr"]=.00002+.00008*(1+np.cos(np.pi*epoch/19))/2
                total=torch.zeros(2,device="cuda")
                for ix in torch.randperm(len(x),generator=rng,device="cuda").split(8192):
                    flip=torch.rand((len(ix),1),generator=rng,device="cuda")<.5
                    inp=X[ix]*torch.where(flip,sx,1.)
                    target=Y[ix]*torch.where(flip,sy,1.)
                    inv=I[ix]*torch.where(flip,si,1.)
                    optim.zero_grad(set_to_none=True)
                    vals=[]
                    for index,net in enumerate(nets):
                        logits=net(inp)[0]
                        pred=logits[:,3:].reshape(-1,3,10)[torch.arange(len(ix),device="cuda"),K[ix]].double()
                        def error(a):
                            delta=(a-target[:,:a.size(1)])*weights[:a.size(1)]
                            return F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.15,reduction="sum")/len(ix)
                        fit=error(pred)
                        if index:
                            fit=.5*fit+.5*error(decode(pred,inv))
                        vals.append(fit+F.cross_entropy(logits[:,:3],K[ix]))
                    values=torch.stack(vals)
                    values.sum().backward()
                    for net in nets:
                        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                    optim.step()
                    total+=values.detach()*len(ix)/len(x)
                w.writerow([seed,epoch+1,*total.tolist()])
                fp.flush()
            for name,net in zip(("control","decoded"),nets):
                torch.save(dict(model=net.state_dict(),mean=base["mean"],std=base["std"]),ROOT/f"{name}{seed}.pt")
            print(seed,total.tolist(),flush=True)


if __name__=="__main__":
    run()
