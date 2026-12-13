"""Evaluate 855 archived endpoints, including every missed switch."""
import csv
import numpy as np
from phase_advance import ROOT,SOURCE,MODES,angle,azimuth,advance
from phase_data import phase
from phase_score import degrees
from orbit_frame import Score,Unit
from kepler_elements import decode,physical_outer
from refined_limits import passes
from refined_score import bodies,angular
from budget_rk import Energy
from audit_endpoints import Norm,Com


ALL=(*MODES,"direct_plus","ballistic_plus")


def direct(mode,seed,x,m,B,pair=None,oracle=None):
    base=SOURCE/"elements" if mode=="direct" else ROOT/mode
    with np.load(base/f"s{seed}_w1.npz") as d:
        y=d["state"].astype(float)
        sel=y[:,:3].argmax(1) if pair is None else pair
        j=np.arange(len(sel))
        out=y[:,3:].reshape(-1,3,13)[j,sel]
        ph=d["phase"].astype(float).reshape(-1,3,2)[j,sel]
    mode=mode.removesuffix("_plus")
    if mode!="direct":
        lt,la=out[:,0],out[:,1]
        if oracle is not None:
            lt,la=oracle(lt,la)
        lam=advance(mode,x,sel,lt,la)+angle(ph)
        ph=azimuth(lam,out[:,5:7])
    u=decode(out[:,1:7],ph,1-m[j,sel],B)
    outer=(out[:,7:].reshape(-1,2,3)@B).reshape(-1,6)
    return sel,np.exp(out[:,0]),u,physical_outer(outer)


def hybrid(base,tail,seed,learned):
    sel,t,u,r=[a.copy() for a in base]
    ids=tail["ids"]
    sel[ids],t[ids],r[ids]=tail["sel"],tail["time"],tail["r"]
    u[ids]=tail["u"]
    if learned:
        dlam=angle(np.load(ROOT/f"tail_{seed}.npy").astype(float))
        el=tail["el"]
        cs=azimuth(tail["lam"]+dlam,el[:,4:])
        u[ids]=decode(el,cs,tail["mu"],np.broadcast_to(np.eye(3),(len(ids),3,3)))
    return sel,t,u,r


def evaluate():
    with np.load(SOURCE/"prepared.npz") as d:
        m,t,B,truth,cs,split=[d[key] for key in ("m","t","B","truth","cs","split")]
        n=len(split)
        x=d["X"][-n:]*d["std"]+d["mean"]
        k=d["k"][-n:]
        la=d["E"][-n:,1].astype(float)
    with np.load(ROOT/"tail.npz") as d:
        tail={key:d[key] for key in ("ids","sel","time","u","r","el","lam","mu","cost")}
    with np.load(ROOT/"crossings/17.npz") as d:
        raw=d["x"]
    init=Com(m,np.c_[raw[:,3],np.zeros((n,2)),raw[:,6:9]],np.c_[raw[:,4:6],np.zeros(n),raw[:,9:]])
    E,L=Energy(init,m),angular(init,m)
    switched=np.zeros(n,bool)
    switched[tail["ids"]]=True
    groups={"val":split==0,"iid":split==1,"heavy":split==2,
            "retained":(split==1)&(k==2),"exchange":(split==1)&(k!=2),
            "all":np.ones(n,bool)}
    print("seed,mode,split,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict,phase_correct,within10_correct,energy_error,angular_error,gained,lost,switched,steps")
    with (ROOT/"clock.csv").open("w") as f:
        log=csv.writer(f,lineterminator="\n")
        log.writerow(["seed","mode","split","phase_true_pair","within10"])
        for seed in (42,73,104):
            base=direct("direct",seed,x,m,B)
            base_ok=passes(m,k,t,truth,*base)
            switch=hybrid(base,tail,seed,False)
            switch_ok=passes(m,k,t,truth,*switch)
            methods={"direct":base,**{mode:direct(mode,seed,x,m,B) for mode in ALL},
                     "kepler":switch,"corrected":hybrid(base,tail,seed,True)}
            for mode,(sel,tp,u,r) in methods.items():
                use=mode in ("kepler","corrected")
                ok=passes(m,k,t,truth,sel,tp,u,r)
                contrast=switch_ok if mode=="corrected" else base_ok
                state=bodies(m,sel,u,r)
                de=np.abs(Energy(state,m)-E)
                dl=Norm(angular(state,m)-L)
                err=degrees(phase(u),cs)
                for label,g in groups.items():
                    result=Score(m[g],truth[g],k[g],t[g],sel[g],tp[g],u[g],r[g])
                    assert result[-1]==ok[g].sum() and np.isfinite(result).all()
                    right=g&(sel==k)
                    print(seed,mode,label,*result,np.median(err[right]),sum(err[right]<=10),
                          np.median(de[g]),np.median(dl[g]),sum(g&ok&~contrast),sum(g&~ok&contrast),
                          switched[g].sum() if use else 0,tail["cost"][g].sum() if use else 0,sep=",")
            diagnostics=[(mode,mode,None) for mode in ("direct",*ALL)]
            diagnostics.extend([("true_time","split",lambda lt,a:(np.log(t),a)),
                                ("true_axis","split",lambda lt,a:(lt,la)),
                                ("true_both","split",lambda lt,a:(np.log(t),la))])
            for name,mode,override in diagnostics:
                u=direct(mode,seed,x,m,B,k,override)[2]
                err=degrees(phase(u),cs)
                for label,g in groups.items():
                    log.writerow([seed,name,label,np.median(err[g]),sum(err[g]<=10)])


if __name__=="__main__":
    evaluate()
