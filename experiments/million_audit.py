"""Recheck every inclusion decision and verify disjoint initial states."""
import hashlib
import numpy as np
from freeze_v2 import Freeze, History
from orbit_frame import Features
from audit_endpoints import Jacobi, Norm
from million_v1 import ROOT, sample, Agree

old = [np.array(list(History()[0])), np.array([r["x12"] for r in Freeze()])]
with np.load("local/gpu_pilot.npz") as pilot:
    old.append(pilot["x"])
keys = set()
def check(x):
    # Fixed-width records, including all three masses and nine state coordinates.
    for row in np.rint(x*1.e9).astype("<i8"):
        key = row.tobytes()
        assert key not in keys
        keys.add(key)

for x in old:
    check(x)
print("block,entries,coarse,fine,kept,near,mid,far,sha256")
for i in range(16):
    path = ROOT/f"block_{i:02d}.npz"
    with np.load(path) as d:
        x,q = sample(i)
        np.testing.assert_array_equal(x,d["x"])
        check(x)
        np.testing.assert_allclose(np.exp(Features(x,"orbit")[0][:,13]),q,rtol=1e-10)
        a,b = [[d[p+n] for n in ("s","t","k","steps","drift")] for p in ("coarse_","")]
        use = Agree(a,b,x,.01) & (a[4]<1e-5) & (b[4]<1e-5)
        np.testing.assert_array_equal(use,d["keep"])
        m = x[use,:3]
        k = b[2][use]
        u,r = Jacobi(b[0][use],m,k)
        assert np.max(abs(Norm(r[:,:3])-20)) < 1.e-5
        assert np.all((r[:,:3]*r[:,3:]).sum(1)>0)
        assert np.all(Norm(r[:,3:])**2>2/Norm(r[:,:3]))
        assert np.all(Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-m[np.arange(len(k)),k]))
        counts = np.bincount(np.digitize(q[use],[.2,.5]))
        print(i,len(x),(a[2]>=0).sum(),(b[2]>=0).sum(),use.sum(),*counts,
              hashlib.sha256(path.read_bytes()).hexdigest(),sep=",",flush=True)
