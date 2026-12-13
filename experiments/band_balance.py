"""Matched subsamples of the GPU pilot. Score Broad validation only."""
from contextlib import redirect_stdout
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "validation"))
from audit_endpoints import Load, States, Jacobi
from orbit_frame import Features, Predict, Score


def main():
    with redirect_stdout(sys.stderr):
        _, _, _, x, y, k, train, val, _ = Load()
    _, truth, u, r = States(x, y, k)
    truth = truth[val]
    time = y[:, 0]
    with np.load("local/gpu_pilot.npz") as data:
        use = data["keep"]
        xp, kp = data["x"][use], data["k"][use]
        up, rp = Jacobi(data["s"][use], xp[:, :3], kp)
        time = np.r_[time, data["t"][use]]
    x = np.vstack((x, xp))
    assert len(np.unique(x.round(9), axis=0)) == len(x)
    k = np.r_[k, kp]
    u, r = np.vstack((u, up)), np.vstack((r, rp))
    period = 2*np.pi/np.sqrt(1-x[:, 2])
    mask = np.r_[val, np.zeros(len(xp), bool)]
    features, basis = Features(x, "orbit")
    band = np.digitize(np.exp(features[-len(xp):, 13]), [.2, .5])
    counts = np.bincount(band)
    assert counts.tolist() == [5775, 6563, 8098]
    total = 3*counts.min()
    quotas = {"proportional": np.rint(counts*total/counts.sum()).astype(int),
              "equal": np.repeat(counts.min(), 3)}
    val_band = np.digitize(np.exp(features[mask, 13]), [.2, .5])
    groups = {"all": np.ones(mask.sum(), bool)}
    groups.update({name: val_band == j for j, name in enumerate(("near","mid","far"))})
    print("draw,seed,arm,near,mid,far,group,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict")

    def evaluate(draw, arm, quota, take):
        tr = np.r_[train, take]
        assert tr.sum() == 5388 + sum(quota) and not (tr & mask).any()
        for seed in (42, 73, 104):
            out = Predict(features, basis, tr, mask, time[:, None], k, u, r,
                          period, 1536, seed)
            for name, group in groups.items():
                scores = Score(x[mask, :3][group], truth[group], k[mask][group],
                               (time[mask]/period[mask])[group], *(a[group] for a in out))
                print(draw, seed, arm, *quota, name, *scores, sep=",", flush=True)

    evaluate(-1, "reference", [0]*3, np.zeros(len(xp), bool))
    for draw in range(5):
        rng = np.random.default_rng(131200 + draw)
        order = [rng.permutation(np.flatnonzero(band == j)) for j in range(3)]
        for arm, quota in quotas.items():
            take = np.zeros(len(xp), bool)
            for idx, n in zip(order, quota):
                take[idx[:n]] = True
            assert take.sum() == total
            evaluate(draw, arm, quota, take)


if __name__ == "__main__":
    main()
