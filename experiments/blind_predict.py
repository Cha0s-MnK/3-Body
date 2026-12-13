"""Frozen forward passes and a mass-metric conservation projection."""
import numpy as np
import torch
from phase_train import Network,SEEDS
from blind_train import invariants,DEST,OUT,SOURCE,Features,Extended,geometry
from phase_advance import ROOT,advance,azimuth,angle,circle
from refined_score import bodies,angular,Energy,decode,physical_outer
from audit_endpoints import Norm,Jacobi


def project(x,a):
    k,t,u,r=a
    m=x[:,:3]
    s=bodies(m,k,u,r)
    pos=s[:,:,:3]
    E,L=invariants(x)
    # Decompose into rigid rotation and the kernel of the angular momentum map.
    C=pos.transpose(0,2,1)@(m[:,:,None]*pos)
    I=np.trace(C,axis1=1,axis2=2)[:,None,None]*np.eye(3)-C
    inv=np.linalg.pinv(I,rcond=1e-13,hermitian=True)
    def rigid(h):
        return np.cross((inv@h[:,:,None]).transpose(0,2,1),pos)
    free=s[:,:,3:]-rigid(angular(s,m))
    s[:,:,3:]=rigid(L)
    available=E-Energy(s,m)
    kinetic=.5*(m*Norm(free)**2).sum(1)
    scale=np.sqrt(np.maximum(available,0)/np.maximum(kinetic,1e-30))
    s[:,:,3:]+=scale[:,None,None]*free
    v,w=Jacobi(s,m,k)
    mu=1-m[np.arange(len(m)),k]
    ok=((available>0)&(Norm(v[:,3:])**2*Norm(v[:,:3])<2*mu)&
        (Norm(np.cross(v[:,:3],v[:,3:]))>1e-9)&
        ((w[:,:3]*w[:,3:]).sum(1)>0)&(Norm(w[:,3:])**2>.1)&
        (abs(Energy(s,m)-E)<1e-9)&(Norm(angular(s,m)-L)<1e-9))
    return (k,t,np.where(ok[:,None],v,u),np.where(ok[:,None],w,r)),ok


def get_inputs():
    with np.load(SOURCE/"prepared.npz") as d:
        val=d["split"]==0
    old=np.load(ROOT/"crossings/17.npz")["x"][val]
    return np.vstack([old,np.load(OUT/"input.npz")["x"]])


def raw_outputs(x,seed):
    F,B=Features(x,"orbit")
    with np.load(SOURCE/"prepared.npz") as d:
        X=((F-d["mean"])/d["std"]).astype("f")
        raw=X*d["std"]+d["mean"]
    ext=np.c_[raw,geometry(raw)]
    def predict(path):
        obj=torch.load(path,map_location="cpu",weights_only=True)
        plain=len(obj["mean"])==23
        net=Network() if plain else Extended()
        net.load_state_dict(obj["model"])
        net.cuda().eval()
        z=X if plain else ((ext-obj["mean"].numpy())/obj["std"].numpy()).astype("f")
        with torch.no_grad():
            state,ph=net(torch.from_numpy(z).cuda())
        return torch.cat((state,ph),1).cpu().numpy().astype(float)
    def old(group,w):
        return predict(DEST/group/f"s{seed}_w{w}.pt")
    gate=old("gate",0)[:,:3]
    route=gate.argmax(1)
    j=np.arange(len(x))
    def decode_y(y,mode="free"):
        sel=y[:,:3].argmax(1)
        o=y[:,3:42].reshape(-1,3,13)[j,sel]
        ph=y[:,42:].reshape(-1,3,2)[j,sel]
        if mode=="free":
            ph=circle(np.zeros(len(x)))
        if mode in ("reset","ballistic"):
            offset=advance("ballistic",raw,sel,o[:,0],o[:,1])
            if mode=="reset":
                offset=np.where(sel==2,offset,angle(o[:,5:7]))
            ph=azimuth(offset+angle(ph),o[:,5:7])
        u=decode(o[:,1:7],ph,1-x[j,sel],B)
        r=physical_outer((o[:,7:].reshape(-1,2,3)@B).reshape(-1,6))
        return sel,np.exp(o[:,0]),u,r
    def mix(w):
        return np.stack([old(name,w) for name in ("retain","exchange","long")])[route,j]
    full=mix(1)
    blind=mix(0)
    models=dict(direct=decode_y(predict(SOURCE/"elements"/f"s{seed}_w1.pt"),"direct"),
                ballistic=decode_y(predict(ROOT/"ballistic_plus"/f"s{seed}_w1.pt"),"ballistic"),
                reset=decode_y(full,"reset"),pooled=decode_y(old("pooled",0)),blind=decode_y(blind))
    for mode in ("control","physics"):
        y=blind.copy()
        ex=route==1
        y[ex]=predict(OUT/f"{mode}{seed}.pt")[ex]
        models[mode]=decode_y(y)
    models["project"],ok=project(x,models["physics"])
    models["project_only"],_=project(x,models["blind"])
    def probs(logits):
        p=np.exp(logits-logits.max(1,keepdims=True))
        return p/p.sum(1,keepdims=True)
    return models,probs(gate),probs(y[:,:3]),ok


if __name__=="__main__":
    x=get_inputs()
    for seed in SEEDS:
        models,g,p,ok=raw_outputs(x,seed)
        data={name+str(i):v for name,a in models.items() for i,v in enumerate(a)}
        np.savez(OUT/f"pred{seed}.npz",x=x,gate=g,pair=p,ok=ok,**data)
        print(seed,len(x),ok.sum(),flush=True)
