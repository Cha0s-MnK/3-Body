"""GPU ridge learning curve. Same random features and penalty as orbit_frame."""
from contextlib import redirect_stdout
import sys
import time
import numpy as np
from audit_endpoints import Load, States, Jacobi
from gpu_fit import Product
import orbit_frame as model
from pathlib import Path

root = Path("local/million_v1")


def fit(X, Y, width, seed):
    W = np.random.default_rng(seed).normal(size=(X.shape[1],width))/np.sqrt(X.shape[1])
    G = np.zeros((width,width))
    HtY = np.zeros((width,Y.shape[1]))
    for i in range(0,len(X),16384):
        H = np.maximum(Product(X[i:i+16384],W),0).astype("f")
        G += Product(H.T,H)
        HtY += H.T.astype(float)@Y[i:i+len(H)]
    G.flat[::width+1] += .005*len(X)
    A = np.linalg.solve(G,HtY)
    weights.extend((W,A))
    return W,A


def dataset(blocks):
    with redirect_stdout(sys.stderr):
        _,_,cohort,x,y,k,train,val,test = Load()
    _,truth,u,r = States(x,y,k)
    mask = val|test
    splits = [("val",val[mask]),("iid",(test & (cohort=="broad_in_domain"))[mask]),
              ("heavy",(test & (cohort!="broad_in_domain"))[mask])]
    parts = [(x,y[:,0],k,u,r)]
    for i in range(blocks):
        with np.load(root/f"block_{i:02d}.npz") as d:
            keep = d["keep"]
            xp,kp = d["x"][keep],d["k"][keep]
            parts.append((xp,d["t"][keep],kp,*Jacobi(d["s"][keep],xp[:,:3],kp)))
    x,t,k,u,r = (np.concatenate(p) for p in zip(*parts))
    period = 2*np.pi/np.sqrt(1-x[:,2])
    return x,t,k,u,r,period,train,mask,truth[mask],splits


if __name__ == "__main__":
    weights = []
    rng = np.random.default_rng(107)
    a,b = rng.normal(size=(16531,23)),rng.normal(size=(16531,13))
    np.testing.assert_allclose(fit(a,b,128,42)[1],model.Fit(a,b,128,42)[1],atol=2e-5)
    model.Fit = fit
    print("blocks,train,width,seed,split,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict",flush=True)
    for blocks in (0,1,4,16):
        while blocks and not (root/f"block_{blocks-1:02d}.npz").exists():
            time.sleep(2)
        x,t,k,u,r,period,train,mask,truth,splits = dataset(blocks)
        tr = np.r_[train,np.ones(len(x)-len(train),bool)]
        mask = np.r_[mask,np.zeros(len(x)-len(mask),bool)]
        F,B = model.Features(x,"orbit")
        target = np.c_[np.log(t/period),
                       (np.stack((u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]),1)@
                        B.transpose(0,2,1)).reshape(len(k),12)]
        centers = np.array([target[tr & (k==j)].mean(0) for j in range(3)])
        for seed in (42,73,104):
            weights = []
            out = model.Predict(F,B,tr,mask,t[:,None],k,u,r,period,1536,seed)
            np.savez(root/f"ridge_{blocks}_{seed}.npz",*weights,centers=centers,mean=F[tr].mean(0),
                     scale=F[tr].std(0),pred=out[0],tp=out[1],u=out[2],r=out[3])
            for label,g in splits:
                scores = model.Score(x[mask,:3][g],truth[g],k[mask][g],(t[mask]/period[mask])[g],
                                     *(z[g] for z in out))
                print(blocks,tr.sum(),1536,seed,label,*scores,sep=",",flush=True)
