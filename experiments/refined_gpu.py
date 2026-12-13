"""Reintegrate the retained rows in their original order. Preserve every attempt."""
from pathlib import Path
import csv,hashlib,time
import numpy as np

ROOT=Path("local/eta00625")
OLD=Path("local/million_v1")
ETA=.00625
LIMIT=65536

def blocks():
    with open("experiments/million_audit.csv") as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==16
    for i,row in enumerate(audit):
        name=f"block_{i:02d}.npz"
        src=OLD/name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row["sha256"]
        with np.load(src) as d:
            idx=np.flatnonzero(d["keep"])
            assert len(idx)==int(row["kept"])
            yield i,ROOT/name,idx,d["x"][idx],d["q"][idx]

if __name__=="__main__":
    from gpu_rk import Compile,SolveGPU
    ROOT.mkdir(exist_ok=True)
    kernel=Compile()
    for i,path,idx,x,q in blocks():
        start=time.perf_counter()
        if not path.exists():
            s,t,k,steps,drift=SolveGPU(kernel,x,ETA,LIMIT)
            tmp=path.with_suffix(".partial.npz")
            np.savez(tmp,row=idx,x=x,q=q,s=s,t=t,k=k,steps=steps,drift=drift,eta=ETA,limit=LIMIT)
            tmp.rename(path)
        with np.load(path) as data:
            assert data["eta"]==ETA and data["limit"]==LIMIT
            np.testing.assert_array_equal(x,data["x"])
            np.testing.assert_array_equal(idx,data["row"])
            print(i,len(x),(data["k"]>=0).sum(),np.nanmax(data["drift"]),
                  round(time.perf_counter()-start,2),flush=True)
