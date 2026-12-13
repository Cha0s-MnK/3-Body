"""Paired phase-sensitive and fixed-ellipse evaluations."""
from pathlib import Path
import csv
import numpy as np
from advance_score import direct,hybrid,ROOT,SOURCE,angle,azimuth,advance,decode,physical_outer
from phase_advance import circle
from phase_data import phase
from phase_score import degrees
from free_phase import feasible,Norm,passes

DEST=Path("local/moe")


def read(name,seed,w):
    with np.load(DEST/name/f"s{seed}_w{w}.npz") as d:
        return np.c_[d["state"],d["phase"]].astype(float)


def expert(seed,x,m,B,gate,w,old=False):
    if gate is None:
        y=read("pooled",seed,w)
    else:
        prefix="old_" if old else ""
        models=["retain",prefix+"exchange",prefix+"long"]
        y=np.stack([read(name,seed,w) for name in models])[gate,np.arange(len(x))]
    sel=y[:,:3].argmax(1)
    j=np.arange(len(sel))
    out=y[:,3:42].reshape(-1,3,13)[j,sel]
    ph=y[:,42:].reshape(-1,3,2)[j,sel]
    offset=advance("ballistic",x,sel,out[:,0],out[:,1])
    if not old:
        offset=np.where(sel==2,offset,angle(out[:,5:7]))
    cs=azimuth(offset+angle(ph),out[:,5:7]) if w else circle(np.zeros(len(x)))
    u=decode(out[:,1:7],cs,1-m[j,sel],B)
    r=physical_outer((out[:,7:].reshape(-1,2,3)@B).reshape(-1,6))
    return sel,np.exp(out[:,0]),u,r


def evaluate(seeds=(42,73,104)):
    d=np.load(SOURCE/"prepared.npz")
    m,t,B,truth,cs,split=[d[key] for key in ("m","t","B","truth","cs","split")]
    n=len(t)
    j=np.arange(n)
    x=d["X"][-n:]*d["std"]+d["mean"]
    k=d["k"][-n:]
    route=np.load(DEST/"routes.npz")["route"][-n:]
    tail=np.load(ROOT/"tail.npz")
    iid=split==1
    groups=dict(val=split==0,iid=iid,heavy=split==2,retained=iid&(k==2),
                exchange=iid&(k!=2),short_ret=iid&(route==0),
                short_ex=iid&(route==1),long=iid&(route==2))
    assert feasible(m,k,t,truth,k,t,d["u"],d["r"]).all()
    print("seed,model,group,n,gate_correct,pair,timed_pair,outer,strict,free,phase_deg,free_gain_vs_ballistic,free_loss_vs_ballistic")
    with (DEST/"cases.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","row","split","k","route","gate","model","strict","free"])
        for seed in seeds:
            gate=read("gate",seed,0)[:,:3].argmax(1)
            base=direct("direct",seed,x,m,B)
            models=dict(ballistic=direct("ballistic_plus",seed,x,m,B),direct=base,
                        geometry=direct("direct_plus",seed,x,m,B),
                        kepler=hybrid(base,tail,seed,False),corrected=hybrid(base,tail,seed,True),
                        pooled0=expert(seed,x,m,B,None,0),
                        moe_old=expert(seed,x,m,B,gate,1,True),moe=expert(seed,x,m,B,gate,1),
                        moe0=expert(seed,x,m,B,gate,0),
                        oracle_old=expert(seed,x,m,B,route,1,True),
                        oracle=expert(seed,x,m,B,route,1),oracle0=expert(seed,x,m,B,route,0))
            for name,(sel,tp,u,r) in models.items():
                full=not name.endswith("0")
                ok=passes(m,k,t,truth,sel,tp,u,r)
                free=feasible(m,k,t,truth,sel,tp,u,r)
                assert np.array_equal(free,feasible(m,k,t,truth,sel,tp,u,r,17))
                if name=="ballistic":
                    baseline=free
                if name=="kepler":
                    plain=free
                if name=="corrected":
                    assert np.array_equal(plain,free)
                timed=(sel==k)&(abs(tp-t)<=1)
                delta=(1-m[j,sel,None])*r-truth[j,sel]
                outer=timed&(Norm(delta[:,:3])<=1)&(Norm(delta[:,3:])<=.1)
                assert np.all(~free|outer)
                err=degrees(phase(u),cs)
                for label,g in groups.items():
                    right=g&(sel==k)
                    print(seed,name,label,g.sum(),sum(g&(gate==route)) if name.startswith("moe") else "",
                          right.sum(),sum(g&timed),sum(g&outer),sum(g&ok) if full else "",sum(g&free),
                          round(np.median(err[right]),4) if full and right.any() else "",
                          sum(g&free&~baseline),sum(g&~free&baseline),sep=",")
                for i in j:
                    w.writerow([seed,i,split[i],k[i],route[i],gate[i],name,int(ok[i]) if full else "",int(free[i])])


if __name__=="__main__":
    evaluate()
