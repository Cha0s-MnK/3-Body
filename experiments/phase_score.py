"""Score the frozen final epoch, including phase errors at fixed true membership."""
import numpy as np
from phase_data import DATA,ROOT,phase,rotate
from orbit_frame import Score,Unit


def degrees(a,b):
    return np.degrees(np.arccos(np.clip((Unit(a)*Unit(b)).sum(1),-1,1)))


def score():
    with np.load(DATA) as d:
        m,t,B,truth,cs,split,avg = [d[n] for n in ("m","t","B","truth","cs","split","phase_mean")]
        k = d["k"][-len(m):]
    idx = np.arange(len(k))
    print("seed,mode,split,n,pair,valid,outer_angle,dr,dv,dir_ok,vel_ok,loose,strict,"
          "phase_true_pair_deg,phase_correct_deg,phase_within10,constant_deg,phase_cos")
    for seed in (42,73,104):
        for weight in (0,1):
            with np.load(ROOT/f"s{seed}_w{weight}.npz") as f:
                y = f["state"].astype(float)
                aux = f["phase"].astype(float).reshape(-1,3,2)
            pred = y[:,:3].argmax(1)
            raw = y[:,3:].reshape(-1,3,13)
            def unpack(pair):
                z = raw[idx,pair]
                v = z[:,1:].reshape(-1,4,3)@B
                return np.exp(z[:,0]),np.c_[v[:,0],v[:,1]],np.c_[20*Unit(v[:,2]),v[:,3]]
            tp,u,r = unpack(pred)
            modes = [("joint" if weight else "control",u,phase(unpack(k)[1]))]
            if weight:
                modes.append(("rotated",rotate(u,aux[idx,pred]),aux[idx,k]))
            for mode,inner,estimate in modes:
                err = degrees(estimate,cs)
                const = degrees(np.broadcast_to(avg,cs.shape),cs)
                for j,label in enumerate(("val","iid","heavy")):
                    g = split==j
                    ok = g & (pred==k)
                    scores = Score(m[g],truth[g],k[g],t[g],pred[g],tp[g],inner[g],r[g])
                    print(seed,mode,label,*scores,np.median(err[g]),np.median(err[ok]),
                          (err[g]<=10).sum(),np.median(const[g]),
                          np.cos(np.radians(err[g])).mean(),sep=",")


if __name__=="__main__":
    score()
