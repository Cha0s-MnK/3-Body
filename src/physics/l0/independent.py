"""Secondary DOP853 diagnostic for specified L0 rows. Never changes a solver record."""
import argparse
import csv
import numpy as np
from scipy.integrate import solve_ivp

from engine import matrix, ROOT
from status import records
from test_engine import independent


def norm(x):
    return np.linalg.norm(x, axis=-1)


def kepler_error(points, k):
    # Propagate two isolated Kepler orbits from the candidate epoch to the
    # actual confirmation epochs. This diagnostic measures physical coupling.
    start = matrix(points[0])
    m = start[:,0]
    i,j = sorted(set(range(3)) - {k})
    mu = m[i]+m[j]
    def relative(p):
        y = matrix(p)[:,1:]
        pair = (m[i]*y[i]+m[j]*y[j])/mu
        return np.array([y[j]-y[i],y[k]-pair])
    def rhs(t,y):
        y = y.reshape(2,6)
        r = y[:,:3]
        a = -np.array([mu,sum(m)])[:,None]*r/norm(r)[:,None]**3
        return np.c_[y[:,3:],a].ravel()
    times = [float(p["t"]) for p in points]
    sol = solve_ivp(rhs,(times[0],times[-1]),relative(points[0]).ravel(),
                    t_eval=times[1:],method="DOP853",rtol=3e-13,atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    d = sol.y.T.reshape(-1,2,6)-np.array([relative(p) for p in points[1:]])
    return norm(d[:,:,:3]).max(),norm(d[:,:,3:]).max()


def audit(r):
    assert r["status"]=="numerical_exit"
    pts = r["tracks"][-1]["stages"]
    times = [float(p["t"]) for p in pts]
    ref = independent(r["start"],times)
    d = ref-np.stack([matrix(p)[:,1:] for p in pts])
    dr,dv = norm(d[:,:,:3]).max(),norm(d[:,:,3:]).max()
    k = pts[0]["k"]
    errors = kepler_error(pts,k) if k!=3 else ("","")
    return [r["id"],r["history"][-1]["physical_channel"],dr,dv,
            "match" if max(dr,dv)<=1e-5 else "review",*errors]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids",type=int,nargs="+")
    args = parser.parse_args()
    data = list(records())
    rows = []
    for i in args.ids:
        rows.append(audit(data[i]))
        print(rows[-1],flush=True)
    with (ROOT/"experiments/l0_independent.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("id,channel,dop853_dr,dop853_dv,comparison,decoupled_dr,decoupled_dv".split(","))
        w.writerows(rows)
