"""Draw coupled scalar outcomes and construct a feasible Newtonian witness."""
import numpy as np
import torch
from law_train import distribution,fields,SEEDS,ROOT,features
from blind_train import invariants
from refined_score import bodies,angular,Energy,Norm,Unit


class Law:
    def __init__(self,compact,direct=False):
        self.compact=compact
        self.direct=direct
        self.nets=[]
        for seed in SEEDS:
            prefix=("compact_" if compact else "")+("direct_" if direct else "")
            d=torch.load(ROOT/(prefix+f"law{seed}.pt"),weights_only=True,map_location="cpu")
            model=distribution(4 if direct else 3)
            model.load_state_dict(d["model"])
            self.nets.append(model.cuda().eval())
        self.mean,self.std=d["mean"].numpy(),d["std"].numpy()
        self.center,self.scale=d["center"].cuda(),d["scale"].cuda()

    @torch.no_grad()
    def sample(self,x,reps,seed):
        # reps draws per seed per input. Return every draw including nonreturns.
        rng=torch.Generator(device="cuda").manual_seed(seed)
        raw,_=features(x)
        Z=torch.as_tensor((raw-self.mean)/self.std,device="cuda",dtype=torch.float32)
        g=torch.as_tensor(raw,device="cuda",dtype=torch.float64)
        m=g[:,:3]
        E=g[:,5,None]
        L=g[:,-3:].norm(dim=1,keepdim=True)
        idx=torch.arange(len(x),device="cuda")[:,None]
        draws=[]
        probs=[]
        for model in self.nets:
            logits,w,loc,logsd=fields(model(Z))
            p=logits.softmax(1)
            probs.append(p)
            status=torch.multinomial(p,reps,True,generator=rng)
            k=status.clamp_max(2)
            mix=w[idx,k].softmax(-1)
            j=torch.multinomial(mix.flatten(0,1),1,generator=rng).view_as(k)
            noise=torch.randn((*k.shape,loc.shape[-1]),device="cuda",generator=rng)
            y=self.center+self.scale*(loc[idx,k,j]+noise*logsd[idx,k,j].exp())
            if self.direct:
                e=y[:,:,1].sigmoid().clamp(1e-7,1-1e-7)
                speed=(.1+y[:,:,2].clamp(-25,8).exp()).sqrt()
                t=y[:,:,3].exp().clamp(1e-5,100)
                k=torch.where(status==3,-1,status)
                draws.append(torch.stack([k,y[:,:,0].clamp(-25,4).exp(),e,speed,t],-1))
                continue
            f=m[idx,k]
            mu=1-f
            c=f*mu
            prod=m.prod(1)[:,None]/f
            i=m[idx,(k+1)%3]
            b=m[idx,(k+2)%3]
            e=y[:,:,1].sigmoid().clamp(1e-7,1-1e-7)
            t=y[:,:,2].exp().clamp(1e-5,100)
            B=(-E).clamp_min(0)+y[:,:,0].clamp(-25,4).exp()
            # Separation along R and binary normal along L. Avoid
            # cancellation at nearly parabolic periapses by moving to
            # radius a or to 1 if that lies between periapsis and a.
            floor=prod*(1+e)/8 if self.compact else prod*(1-e)/20
            changed=B<floor
            B=torch.maximum(B,floor)
            for _ in range(24):
                a=prod/(2*B)
                rp=torch.maximum(a*(1-e),a.clamp_max(1))
                J=prod/mu*(mu*a*(1-e.square())).sqrt()
                vt=(L-J)/(20*c)
                potential=-f*(i/(20+rp*b/mu)+b/(20-rp*i/mu))
                v2=2*(E+B-potential)/c
                bad=(v2<=.100000001)|(v2-vt.square()<=1e-10)
                if not bad.any():
                    break
                changed|=bad
                B=torch.where(bad,1.25*B,B)
            else:
                raise ArithmeticError("no witness")
            k=torch.where(status==3,-1,status)
            draws.append(torch.stack([k,B,e,v2.sqrt(),t,changed,vt],-1))
        return torch.stack(probs).mean(0).cpu().numpy(),torch.cat(draws,1).cpu().numpy()


def witness(x,d):
    # Check the actual vector identities, using the ascending Jacobi convention.
    m=x[:,:3]
    k=d[:,0].astype(int)
    B,e,speed,vt=d[:,1],d[:,2],d[:,3],d[:,6]
    E,L=invariants(x)
    z=Unit(L)
    p=Unit(np.cross(z,np.eye(3)[np.abs(z).argmin(1)]))
    q=np.cross(z,p)
    f=m[np.arange(len(x)),k]
    a=m.prod(1)/f/(2*B)
    peri=a*(1-e)
    rp=np.maximum(peri,np.minimum(a,1.))
    sign=np.where(k==1,-1,1)
    tangential=np.sqrt((1-f)*a*(1-e*e))/rp
    radial=np.sqrt((1-f)/a*(rp-peri)*(a*(1+e)-rp))/rp
    u=np.c_[(sign*rp)[:,None]*p,sign[:,None]*(radial[:,None]*p+tangential[:,None]*q)]
    r=np.c_[20*p,np.sqrt(speed**2-vt**2)[:,None]*p+vt[:,None]*q]
    state=bodies(m,k,u,r)
    return abs(Energy(state,m)-E),Norm(angular(state,m)-L)
