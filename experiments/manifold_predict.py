"""Conservation by construction and an independent outgoing orbit decoder."""
import numpy as np
import torch
from manifold_train import RUN,Branch,SIGNS
from blind_frame import Net,SX,SY,features,DEST,OUT,Extended,geometry,Features
from blind_train import invariants
from refined_score import bodies,angular,Energy,decode,physical_outer,Norm,Unit
from phase_advance import circle
from kepler_elements import elements
from blind_route import SOURCE


def dot(x,y):
    return (x*y).sum(1)


def constrained(x,k,el,direction):
    # Free variables: log axis, eccentricity components, escaper direction
    # and the azimuth of the binary normal about that direction.
    m=x[:,:3]
    E,L=invariants(x)
    f=m[np.arange(len(k)),k]
    mu=1-f
    b=m.prod(1)/f/mu
    c=f*mu
    lhat=Unit(L)
    n0=Unit(direction)
    z0=Unit(el[:,1:4])
    ecc=el[:,4:]/np.maximum(1,Norm(el[:,4:])[:,None]/.999)
    a0=np.exp(el[:,0])
    a=np.minimum(a0,.999*b*mu/(2*np.maximum(-E,1.e-12)))
    eye=np.broadcast_to(np.eye(3),(len(x),3,3))
    retry=(a<a0).astype(int)
    for _ in range(32):
        J=b*np.sqrt(mu*a*(1-dot(ecc,ecc)))
        # Feasible band on the sphere from |L dot n| <= J.
        cosine=dot(n0,lhat)
        limit=np.minimum(1,.999999*J/Norm(L))
        alpha=np.clip(cosine,-limit,limit)
        n=alpha[:,None]*lhat+np.sqrt(1-alpha**2)[:,None]*Unit(n0-cosine[:,None]*lhat)
        h=dot(L,n)/J
        z=h[:,None]*n+np.sqrt(1-h*h)[:,None]*Unit(z0-dot(z0,n)[:,None]*n)
        u=decode(np.c_[np.log(a),z,ecc],circle(np.zeros(len(k))),mu,eye)
        tangent=np.cross(L-J[:,None]*z,n)/(20*c[:,None])
        r=np.c_[20*n,tangent]
        radial2=2*(E-Energy(bodies(m,k,u,r),m))/c
        bad=(radial2<=1e-10)|(radial2+dot(tangent,tangent)<=.10000001)
        if not bad.any():
            r[:,3:]+=np.sqrt(radial2)[:,None]*n
            state=bodies(m,k,u,r)
            assert np.max(abs(Energy(state,m)-E))<1e-9
            assert np.max(Norm(angular(state,m)-L))<1e-9
            return u,r,retry,abs(alpha-cosine)>1e-10
        a[bad]*=.9
        retry[bad]+=1
    raise ArithmeticError((np.flatnonzero(bad),a[bad],E[bad],radial2[bad]))


def escape(y,B):
    n=Unit((y[:,None,1:4]@B)[:,0])
    H=(y[:,None,4:7]@B)[:,0]
    tangent=np.cross(H,n)/20
    speed2=np.maximum(np.exp(2*y[:,7]),.10000001)
    vr=np.sqrt(np.maximum(speed2-dot(tangent,tangent),1e-8))
    return np.c_[20*n,tangent+vr[:,None]*n]


class Predictor:
    def __init__(self,seed):
        self.network={}
        with np.load(SOURCE/"prepared.npz") as d:
            self.mean,self.std=d["mean"],d["std"]
        for name in ["gate","retain","long","frame_phys",*SIGNS]:
            old=name in ("gate","retain","long")
            path=DEST/name/f"s{seed}_w0.pt" if old else (OUT if name=="frame_phys" else RUN)/f"{name}{seed}.pt"
            data=torch.load(path,map_location="cpu",weights_only=True)
            net=Extended() if old else Net() if name=="frame_phys" else Branch(name)
            net.load_state_dict(data["model"])
            self.network[name]=net.cuda().eval(),data["mean"].numpy(),data["std"].numpy()

    @torch.no_grad()
    def forward(self,name,x):
        net,mean,std=self.network[name]
        z=((x-mean)/std).astype("f")
        if name not in ("gate","retain","long"):
            y=net(torch.from_numpy(np.vstack([z,z*SX])).cuda())[0].cpu().numpy().astype(float)
            a,b=np.split(y,2)
            b[:,3:]*=np.tile(SIGNS.get(name,SY),3)
            return (a+b)/2
        return net(torch.from_numpy(z).cuda())[0].cpu().numpy().astype(float)

    def predict(self,x,mode):
        F,B=Features(x,"orbit")
        raw=((F-self.mean)/self.std).astype("f")*self.std+self.mean
        ext=np.c_[raw,geometry(raw)]
        gate=self.forward("gate",ext)[:,:3].argmax(1)
        j=np.arange(len(x))
        ex=gate==1
        y=np.empty((len(x),42))
        for label,name in ((0,"retain"),(2,"long")):
            mask=gate==label
            if mask.any():
                y[mask]=self.forward(name,ext[mask])
        if ex.any():
            frame=features(x[ex])[0]
            if mode in ("reduced","joint"):
                v=self.forward("reduced",frame)
                y[ex]=np.c_[v[:,:3],np.pad(v[:,3:].reshape(-1,3,10),((0,0),(0,0),(0,3))).reshape(-1,39)]
            else:
                y[ex]=self.forward("frame_phys",frame)
        k=y[:,:3].argmax(1)
        o=y[:,3:].reshape(-1,3,13)[j,k]
        n=(o[:,None,7:10]@B)[:,0]
        t=np.exp(o[:,0])
        if mode in ("separate","joint") and ex.any():
            pred=self.forward("escape",frame)[:,3:].reshape(-1,3,8)[np.arange(ex.sum()),k[ex]]
            out=escape(pred,B[ex])
            n[ex]=out[:,:3]
            t[ex]=np.exp(pred[:,0])
        if mode in ("frame_phys","separate"):
            u=decode(o[:,1:7],circle(np.zeros(len(k))),1-x[j,k],B)
            r=physical_outer((o[:,7:].reshape(-1,2,3)@B).reshape(-1,6))
            if mode=="separate" and ex.any():
                r[ex]=out
            retry,clip=np.zeros(len(k),int),np.zeros(len(k),bool)
        else:
            z=(o[:,None,2:5]@B)[:,0]
            u,r,retry,clip=constrained(x,k,np.c_[o[:,1],z,o[:,5:7]],n)
        return dict(k=k,t=t,u=u,r=r,retry=retry,clip=clip,gate=gate)
