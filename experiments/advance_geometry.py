"""Exploratory paired controls with incoming Kepler geometry as extra inputs."""
import numpy as np
from phase_advance import ROOT,SOURCE,targets,clocks,azimuth,circle


def geometry(x):
    # Initial separation defines x. Project the transverse velocity onto its unit direction.
    lam0,n0,tin,tout=clocks(x)
    m=n0*n0
    vt=np.linalg.norm(x[:,7:9],axis=1)
    e=np.c_[x[:,3]*vt*vt/m-1,-x[:,3]*x[:,6]*vt/m]
    d=azimuth(lam0+n0*tin,e)
    l=1-(e*e).sum(1)
    R=d*(l/(1+(e*d).sum(1)))[:,None]
    V=np.c_[-(e+d)[:,1],(e+d)[:,0]]*np.sqrt(m/l)[:,None]
    trans=x[:,7:9]/vt[:,None]
    B=x[:,14:23].reshape(-1,3,3)
    def rotate(z):
        return (B@np.c_[z[:,0],z[:,1:]*trans][:,:,None])[:,:,0]
    np.testing.assert_allclose((V**2).sum(1),m*(2/np.linalg.norm(R,axis=1)-1),atol=1e-9)
    return np.c_[rotate(R),rotate(V),circle(lam0+n0*(tin+tout))]


if __name__=="__main__":
    import torch
    import phase_train as model
    class Extended(model.Network):
        def __init__(self):
            super().__init__()
            self.layers[0]=torch.nn.Linear(31,model.WIDTH)
    model.Network=Extended
    with np.load(SOURCE/"prepared.npz") as data:
        x=data["X"]*data["std"]+data["mean"]
        k,y=data["k"],data["E"].astype(float)
        n=len(x)-len(data["split"])
        assert n==661802
        v=torch.from_numpy(n+np.flatnonzero(data["split"]==0)).cuda()
    f=np.c_[x,geometry(x)]
    mean,std=f[:n].mean(0),np.maximum(f[:n].std(0),1e-8)
    X=torch.from_numpy(((f-mean)/std).astype("f")).cuda()
    K=torch.from_numpy(k).cuda()
    T={"direct_plus":torch.from_numpy(y.astype("f")).cuda(),
       "ballistic_plus":torch.from_numpy(targets("ballistic",x,k,y).astype("f")).cuda()}
    for seed in model.SEEDS:
        for mode,target in T.items():
            model.ROOT=ROOT/mode
            model.ROOT.mkdir(exist_ok=True)
            print(mode,seed,flush=True)
            model.train(seed,1,X,target,K,n,v,mean,std)
