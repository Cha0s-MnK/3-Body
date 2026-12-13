"""Per-encounter ablations on the original mass range, preserving predicted membership."""
import numpy as np
from refined_score import ROOT, bodies, decode, physical_outer,Unit,Norm
from kepler_elements import elements

def passes(m,k,t,truth,pred,tp,u,r):
    diff=bodies(m,pred,u,r)-truth
    bound=Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-m[np.arange(len(k)),pred])
    escape=((r[:,:3]*r[:,3:]).sum(1)>0)&(Norm(r[:,3:])**2>.1)
    return ((k==pred)&bound&escape&(abs(t-tp)<=1)&(Norm(diff[:,:,:3]).max(1)<=1)&
            (Norm(diff[:,:,3:]).max(1)<=.1))

def analyze(seeds=(42,73,104)):
    with np.load(ROOT/"prepared.npz") as d:
        g=d["split"]==1
        m,t,B,truth,cs,u0=[d[n][g] for n in ("m","t","B","truth","cs","u")]
        k=d["k"][-len(g):][g]
        X=d["X"][-len(g):][g]*d["std"]+d["mean"]
    assert len(k)==453
    q=np.exp(X[:,13])
    j=np.arange(len(k))
    el0=elements(u0,1-m[j,k],B)
    print("seed,group,n,control,joint,elements_exit,control_only,elements_only,true_phase,true_elements,true_inner")
    for seed in seeds:
        result=[]
        for name,w in [("cart",0),("cart",1),("elements",1)]:
            with np.load(ROOT/name/f"s{seed}_w{w}.npz") as f:
                y=f["state"][g].astype(float)
                pred=y[:,:3].argmax(1)
                ph=f["phase"][g].astype(float).reshape(-1,3,2)[j,pred]
            out=y[:,3:].reshape(-1,3,13)[j,pred]
            tp=np.exp(out[:,0])
            ext=out[:,7:].reshape(-1,2,3)@B
            r=np.c_[20*Unit(ext[:,0]),ext[:,1]]
            if name=="cart":
                u=(out[:,1:7].reshape(-1,2,3)@B).reshape(-1,6)
                result.append(passes(m,k,t,truth,pred,tp,u,r))
            else:
                r=physical_outer(r)
                mu=1-m[j,pred]
                for el,angle in [(out[:,1:7],ph),(out[:,1:7],cs),(el0,ph),(el0,cs)]:
                    result.append(passes(m,k,t,truth,pred,tp,decode(el,angle,mu,B),r))
        a,b,c,d,e,f=result
        for group,mask in [("all",q>0),("close",q<.2),("mid",(q>=.2)&(q<.5)),("far",q>=.5),
                           ("retained",k==2),("exchange",k!=2)]:
            print(seed,group,mask.sum(),*(v[mask].sum() for v in (a,b,c,a&~c,c&~a,d,e,f)),sep=",")

if __name__=="__main__":
    analyze()
