"""Score every accepted case, including missed exits. Missing phase fields are intentional."""
import csv
import numpy as np
from blind_score import reference,OUT,SEEDS,Energy,angular,Com,bodies,feasible,passes,Norm
from stage_clock import RUN
from kepler_elements import elements
from phase_data import phase

NETWORK=["frame_phys","hard","separate","reduced","joint"]
SOLVE=["legacy05","legacy00625","full05","full00625","radius5","stage05","stage_safe"]


def score(extra=()):
    x=np.load(OUT/"input.npz")["x"]
    rows,k,t,truth,long=reference(True)
    rows=rows-278
    groups=dict(all=k>=0,exchange=k!=2,retained=k==2,long=long)
    indicators={}
    with (RUN/"scores.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("model,seed,group,n,returned,pair,timed,outer,strict,free,phase_deg,E50,L50,Emax,Lmax,axis_changed,tilt_limited".split(","))
        for name in NETWORK+SOLVE+list(extra):
            neural=name in NETWORK
            for seed in (SEEDS if neural else [""]):
                d=np.load(RUN/f"{name}{seed}.npz")
                ids=np.arange(len(x)) if neural else d["ids"]
                _,ii,j=np.intersect1d(rows,ids,return_indices=True)
                xx=x[rows[ii]]
                m=xx[:,:3]
                a=tuple(d[key][j] for key in ("k","t","u","r"))
                sel,tp,u,r=a
                ref=m,k[ii],t[ii],truth[ii]
                free=feasible(*ref,*a)
                strict=passes(*ref,*a)
                if neural:
                    np.testing.assert_array_equal(free,feasible(*ref,*a,bins=17))
                mask=np.zeros(len(rows),bool)
                mask[ii]=free
                indicators[name+str(seed)]=mask
                good=sel==k[ii]
                timed=good&(abs(tp-t[ii])<=1)
                z=np.zeros((len(xx),1))
                initial=Com(m,np.c_[xx[:,3],z,z,xx[:,6:9]],np.c_[xx[:,4:6],z,xx[:,9:]])
                s=bodies(m,sel,u,r)
                delta=(s-truth[ii])[np.arange(len(ii)),sel]
                outer=timed&(Norm(delta[:,:3])<=1)&(Norm(delta[:,3:])<=.1)
                de=abs(Energy(s,m)-Energy(initial,m))
                dl=Norm(angular(s,m)-angular(initial,m))
                assert np.all(~free|outer)
                if name in ("hard","joint","reduced"):
                    assert de.max()<1e-9 and dl.max()<1e-9
                if not neural:
                    from audit_endpoints import Jacobi
                    refu=Jacobi(truth[ii],m,k[ii])[0]
                    angle=np.rad2deg(np.arccos((phase(u)*phase(refu)).sum(1).clip(-1,1)))
                for label,g in groups.items():
                    v=g[ii]
                    w.writerow([name,seed,label,g.sum(),v.sum(),sum(v&good),sum(v&timed),sum(v&outer),
                                "" if neural else sum(v&strict),sum(v&free),
                                "" if neural else np.median(angle[v&good]),
                                np.median(de[v]),np.median(dl[v]),de[v].max(),dl[v].max(),
                                sum(d["retry"][j][v]>0) if neural else "",sum(d["clip"][j][v]) if neural else ""])
    np.savez(RUN/"flags.npz",**indicators)
    with (RUN/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["group","model","baseline","delta_pp","lo","hi"])
        rng=np.random.default_rng(900731)
        for label,g in groups.items():
            idx=rng.integers(g.sum(),size=(10000,g.sum()))
            def rate(name):
                return np.mean([indicators[name+str(s)][g] for s in (SEEDS if name in NETWORK else [""])],0)
            for name,base in [("hard","frame_phys"),("separate","frame_phys"),("reduced","hard"),
                              ("joint","reduced"),("stage05","full05"),("stage_safe","full05")]:
                delta=100*(rate(name)-rate(base))
                w.writerow([label,name,base,delta.mean(),*np.percentile(delta[idx].mean(1),[2.5,97.5])])


if __name__=="__main__":
    score()
