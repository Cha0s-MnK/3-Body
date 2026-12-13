"""Fresh, unfiltered equal-band sample. No training or routing reads the reference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import million_v1
from brutus_spot import run,compare,binary
from audit_endpoints import Load

ROOT=Path("local/blind")
def inputs():
    million_v1.SEED=2026121381
    million_v1.N=900
    return million_v1.sample(0)


def reference(x):
    p=2*np.pi/np.sqrt(1-x[2])
    a=run(x,0)
    for tier in (1,2):
        b=run(x,tier)
        error=max(compare(a,b,p)*[p,1,1])
        if error<=1e-5:
            return (*b,96+48*tier,error)
        a=b
    return np.full((3,6),np.nan),np.nan,-1,192,np.inf


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    x,q=inputs()
    assert len(set(map(tuple,x)))==900
    # No common initial binary component mass implies no exact state overlap.
    assert not np.isin(x[:,0],Load()[3][:,0]).any()
    for i in range(16):
        with np.load(million_v1.ROOT/f"block_{i:02}.npz") as prev:
            assert not np.isin(x[:,0],prev["x"][:,0]).any()
    np.savez(ROOT/"input.npz",x=x,q=q)
    print(binary,flush=True)
    rows=[None]*len(x)
    with ThreadPoolExecutor(12) as pool:
        jobs={pool.submit(reference,a):i for i,a in enumerate(x)}
        for count,job in enumerate(as_completed(jobs),1):
            rows[jobs[job]]=job.result()
            if count%30==0:
                print(count,flush=True)
    s,t,k,bits,err=map(np.array,zip(*rows))
    np.savez(ROOT/"reference.npz",x=x,q=q,s=s,t=t,k=k,bits=bits,err=err)
    print(np.unique(k,return_counts=True),flush=True)
