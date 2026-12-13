"""Unfiltered stratified test pool and high precision audit of its first 300."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import million_v1
from blind_reference import reference,Load,binary

ROOT=Path("local/law")


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    million_v1.N=60000
    million_v1.SEED=2026121397
    x,q=million_v1.sample(0)
    assert len(np.unique(x[:,0]))==len(x)
    for old in [Load()[3],np.load("local/blind/input.npz")["x"],np.load("local/select/inputs.npy",mmap_mode="r")]:
        assert not np.isin(x[:,0],old[:,0]).any()
    for i in range(16):
        with np.load(million_v1.ROOT/f"block_{i:02}.npz") as old:
            assert not np.isin(x[:,0],old["x"][:,0]).any()
    np.save(ROOT/"x.npy",x)
    print(binary,flush=True)
    rows=[None]*300
    with ThreadPoolExecutor(12) as pool:
        jobs={pool.submit(reference,a):i for i,a in enumerate(x[:300])}
        for count,job in enumerate(as_completed(jobs),1):
            rows[jobs[job]]=job.result()
            if count%50==0:
                print(count,flush=True)
    s,t,k,bits,err=map(np.array,zip(*rows))
    np.savez(ROOT/"brutus.npz",x=x[:300],s=s,t=t,k=k,bits=bits,err=err)
    print(np.unique(k,return_counts=True),flush=True)
