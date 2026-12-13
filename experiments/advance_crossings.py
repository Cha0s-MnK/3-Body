"""GPU to first eligible outward crossing at five. Preserve missing candidates."""
import numpy as np
from audit_endpoints import Load,Jacobi,Norm
from gpu_rk import Compile,SolveGPU
from orbit_frame import Features
from phase_advance import SOURCE,ROOT
from refined_gpu import OLD

if __name__=="__main__":
    uid,_,_,x,_,_,tr,val,test=Load()
    with np.load(SOURCE/"prepared.npz") as d:
        ids=d["gpu_ids"]
        np.testing.assert_array_equal(uid[val|test],d["uid"])
        parts=[x[tr]]
        for b in range(16):
            with np.load(OLD/f"block_{b:02d}.npz") as raw:
                parts.append(raw["x"][ids[ids[:,0]==b,1]])
        parts.append(x[val|test])
        x=np.vstack(parts)
        assert len(x)==662657
        F,_=Features(x,"orbit")
        np.testing.assert_allclose((F-d["mean"])/d["std"],d["X"],rtol=1e-6,atol=1e-6)
    dest=ROOT/"crossings"
    dest.mkdir(exist_ok=True,parents=True)
    kernel=Compile(5)
    # Check unchanged default radius against archived refined results.
    with np.load(SOURCE/"block_00.npz") as d:
        s,t,k,_,_=SolveGPU(Compile(),d["x"][:256],.00625,65536)
        np.testing.assert_array_equal(k,d["k"][:256])
        np.testing.assert_allclose(s,d["s"][:256],atol=1e-9,rtol=1e-9)
        np.testing.assert_allclose(t,d["t"][:256],atol=1e-9,rtol=1e-9)
    for i,xx in enumerate(parts):
        path=dest/f"{i:02d}.npz"
        if not path.exists():
            s,t,k,cost,drift=SolveGPU(kernel,xx,.1,4096)
            ok=k>=0
            u,r=Jacobi(s[ok],xx[ok,:3],k[ok])
            np.testing.assert_allclose(Norm(r[:,:3]),5,atol=1e-6,rtol=0)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,x=xx,s=s,t=t,k=k,cost=cost,drift=drift)
            tmp.rename(path)
        with np.load(path) as data:
            np.testing.assert_array_equal(xx,data["x"])
            print(i,len(xx),(data["k"]>=0).sum(),flush=True)
