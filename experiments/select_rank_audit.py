"""Audit the second frozen selection before looking at the individual results."""
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from select_reference import ROOT,reference,Load,million_v1
from blind_audit import cached
from refined_score import bodies
from free_phase import feasible


def main(census=False,exchange=False):
    ids=np.load(ROOT/"rank_ids.npy")
    assert ids.min()>=700000 and len(np.unique(ids))==320
    tag="rank"
    if census:
        top=np.argsort(-np.load(ROOT/"rank.npy"),kind="stable")[:600]+700000
        assert np.isin(ids,top).all()
        ids=top
        tag="census"
    if exchange:
        # Secondary diagnostic on disjoint rows. Select by predicted membership.
        remaining=np.argsort(-np.load(ROOT/"rank.npy"),kind="stable")[600:]+700000
        pred=np.load(ROOT/"outputs_net.npy",mmap_mode="r")[remaining,0]
        ids=remaining[pred!=2][:320]
        tag="exchange"
    inputs=np.load(ROOT/"inputs.npy",mmap_mode="r")
    x=inputs[ids]
    assert not np.isin(x[:,0],inputs[:700000,0]).any()
    for old in [Load()[3],np.load("local/blind/input.npz")["x"]]:
        assert not np.isin(x[:,0],old[:,0]).any()
    for i in range(16):
        with np.load(million_v1.ROOT/f"block_{i:02}.npz") as old:
            assert not np.isin(x[:,0],old["x"][:,0]).any()
    with ThreadPoolExecutor(12) as pool:
        s,t,k,bits,err=map(np.array,zip(*pool.map(reference,x)))
    np.savez(ROOT/f"{tag}_ref.npz",s=s,t=t,k=k,bits=bits,err=err,ids=ids)
    ok=k>=0
    m=x[ok,:3]
    t=t[ok]*np.sqrt(1-m[:,2])/(2*np.pi)
    a=np.load(ROOT/"outputs_net.npy",mmap_mode="r")[ids[ok]]
    flags=np.full(len(x),-1)
    flags[ok]=feasible(m,k[ok],t,s[ok],a[:,0].astype(int),a[:,1],a[:,2:8],a[:,8:])
    score=np.load(ROOT/"rank.npy")[ids-700000]
    with (ROOT/f"{tag}_audit.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow("id,ref96,ref144,ref192,k,max_delta,confidence,free".split(","))
        for i,xx in enumerate(x):
            w.writerow([ids[i],cached(xx,0),cached(xx,1),cached(xx,2) if bits[i]==192 else "",
                        k[i],err[i] if ok[i] else "",score[i],flags[i] if ok[i] else ""])
    print("confirmed, free passes",ok.sum(),sum(flags==1))


if __name__=="__main__":
    import sys
    main("--census" in sys.argv,"--exchange" in sys.argv)
