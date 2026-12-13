"""Audit the saved GPU pilot from the project root. No simulation or training."""
from pathlib import Path
import csv
import numpy as np

with np.load("local/gpu_pilot.npz") as data:
    keep, x, k = data["keep"], data["x"], data["k"]
    assert keep.dtype == bool and len(keep) == 32768 and keep.sum() == 20436
    assert np.all((k[keep] >= 0) & (data["drift"][keep] < 1e-5))
    # Reconstruct pericenter proxy from incoming Jacobi angular momentum.
    r = np.column_stack([x[:, 4:6], np.zeros(len(x))])
    v = x[:, 9:12]
    h2 = np.sum(np.cross(r, v)**2, axis=1)
    vinf2 = np.sum(v*v, axis=1) - 2/np.linalg.norm(r, axis=1)
    q = h2/(1 + np.sqrt(1 + h2*vinf2))
    bands = np.digitize(q, [.2, .5])
    np.testing.assert_array_equal(bands, np.arange(len(x)) % 3)
    for b in range(3):
        group = bands == b
        print(b, group.sum(), (group & (k >= 0)).sum(), (group & keep).sum(),
              round(100*keep[group].mean(), 2))

with Path("experiments/gpu_scale.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 36
runs = {(r["split"], int(r["width"]), int(r["seed"]), int(r["train"])): r for r in rows}
for split, n in [("val", 278), ("iid", 453), ("heavy", 124)]:
    samples = np.array([[[float(runs[split,w,s,t][metric])
                          for metric in ("n","dr","dv","loose","strict","vel_ok")]
                         for t in (5388, 5388+int(keep.sum()))]
                        for w in (1536,4096) for s in (42,73,104)])
    assert np.all(samples[:,:,0] == n)
    print(split, "n dr dv loose strict vel_ok", samples.mean(axis=0).round(4))
    print("paired improvements", ((samples[:,1]-samples[:,0])*[0,-1,-1,1,1,1]>0).sum(axis=0))