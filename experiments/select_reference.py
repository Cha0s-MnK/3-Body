"""Independent population and confidence audit. No replacement of failures."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import sys
import numpy as np
import million_v1
from blind_reference import reference,Load,binary

ROOT=Path("local/select")


def draws():
    million_v1.SEED=2026121393
    million_v1.N=1000000
    return million_v1.sample(0)[0]


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    group=sys.argv[1]
    assert group in ("population","trusted")
    if group=="population":
        x=draws()
        np.save(ROOT/"inputs.npy",x)
        ids=np.arange(300)
    else:
        ids=np.load(ROOT/"trusted_ids.npy")
        x=np.load(ROOT/"inputs.npy",mmap_mode="r")
        assert len(ids)==320 and min(ids)>=300
    x=x[ids]
    assert len(np.unique(ids))==len(ids)
    for other in [Load()[3],np.load("local/blind/input.npz")["x"]]:
        assert not np.isin(x[:,0],other[:,0]).any()
    for i in range(16):
        with np.load(million_v1.ROOT/f"block_{i:02}.npz") as old:
            assert not np.isin(x[:,0],old["x"][:,0]).any()
    print(group,binary,flush=True)
    rows=[None]*len(x)
    with ThreadPoolExecutor(12 if group=="population" else 6) as pool:
        jobs={pool.submit(reference,a):i for i,a in enumerate(x)}
        for count,job in enumerate(as_completed(jobs),1):
            rows[jobs[job]]=job.result()
            if count%40==0:
                print(count,flush=True)
    s,t,k,bits,err=map(np.array,zip(*rows))
    np.savez(ROOT/f"{group}.npz",ids=ids,x=x,s=s,t=t,k=k,bits=bits,err=err)
    print(group,np.unique(k,return_counts=True),flush=True)
