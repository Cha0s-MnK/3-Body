"""Lock the selector using only 278 old validation labels."""
import numpy as np
from select_reference import ROOT
from manifold_predict import Predictor,invariants,bodies,Energy,angular,Norm
from blind_predict import get_inputs
from manifold_hybrid import classifier
from blind_score import reference,feasible
from blind_route import SEEDS


def propose(models,x):
    outs=[net.predict(x,"separate") for net in models]
    k,t,u,r=[np.stack([o[key] for o in outs]) for key in ("k","t","u","r")]
    # Use the fixed seed 42 for the prediction. Other models contribute disagreement.
    a=k[0],t[0],u[0],r[0]
    m=x[:,:3]
    s=bodies(m,*[a[i] for i in (0,2,3)])
    E,L=invariants(x)
    def spread(v):
        return np.log(1e-6+Norm(v.std(0)))
    X=np.c_[np.log(t[0]),k[0]!=2,spread(r[:,:,:3]),spread(r[:,:,3:]),
            spread(u[:,:,:3]),spread(u[:,:,3:]),np.log(1e-6+np.log(t).std(0)),
            np.log(1e-8+abs(E-Energy(s,m))),np.log(1e-7+Norm(L-angular(s,m))),
            np.log(Norm(r[0,:,3:])),m[:,2],x[:,3]]
    reject=(k!=k[0]).any(0)|np.any([o["gate"]==2 for o in outs],axis=0)
    assert np.isfinite(X).all()
    return a,X,reject


def calibrate(models):
    x=get_inputs()[:278]
    _,k,t,s,_=reference(False)
    a,X,reject=propose(models,x)
    y=feasible(x[:,:3],k,t,s,*a)
    clf=classifier(X,y)
    risk=np.where(reject,-1,clf(X))
    cuts=np.array([.5,.9,.99,max(.99,risk[~y].max()+1e-12)])
    return clf,cuts,risk,y


def main():
    models=[Predictor(s) for s in SEEDS]
    clf,cuts,v,y=calibrate(models)
    print("validation",cuts,[(sum(v>=c),sum((v>=c)&y)) for c in cuts],flush=True)
    x=np.load(ROOT/"inputs.npy",mmap_mode="r")
    scores=[]
    for z in np.array_split(x[300:100300],5):
        _,X,reject=propose(models,z)
        scores.append(np.where(reject,-1,clf(X)))
    score=np.concatenate(scores)
    eligible=np.flatnonzero(score>=cuts[-1])
    # If the validation-defined cut yields fewer than 320, audit the top 320.
    pool=eligible if len(eligible)>=320 else np.argsort(-score)[:320]
    ids=np.random.default_rng(99171).choice(pool,320,replace=False)+300
    np.savez(ROOT/"lock.npz",score=score,cuts=cuts,v=v,y=y)
    np.save(ROOT/"trusted_ids.npy",ids)
    print("above cut",len(eligible),"audit minimum",score[ids-300].min(),flush=True)


if __name__=="__main__":
    main()
