"""Paired bootstrap of pass-rate differences, resampling cases across all seeds together."""
import numpy as np
from pathlib import Path

a=np.genfromtxt(Path("local/moe/cases.csv"),names=True,delimiter=",",dtype=None,encoding="utf8")
rng=np.random.default_rng(20261213)
print("group,comparison,n,delta_pp,lo_pp,hi_pp")
for group,mask in dict(iid=a["split"]==1,exchange=(a["split"]==1)&(a["k"]!=2),
                       retained=(a["split"]==1)&(a["k"]==2),heavy=a["split"]==2,
                       val=a["split"]==0).items():
    def scores(model,measure):
        b=a[mask&(a["model"]==model)]
        ids=b["row"].reshape(3,-1)
        assert np.all(ids==ids[0]) and np.all(b["seed"].reshape(3,-1)==np.array([42,73,104])[:,None])
        values=b[measure].reshape(3,-1)
        assert np.isin(values,[0,1]).all()
        return values.mean(0)
    n=len(scores("moe","free"))
    idx=rng.integers(n,size=(10000,n))
    for m,u,b,v in [("moe","free","moe","strict"),("moe0","free","moe","free"),
                    ("moe0","free","pooled0","free"),("moe","strict","ballistic","strict"),
                    ("moe","strict","moe_old","strict"),("moe","free","moe_old","free"),
                    ("corrected","free","corrected","strict")]:
        delta=100*(scores(m,u)-scores(b,v))
        lo,hi=np.percentile(delta[idx].mean(1),[2.5,97.5])
        print(group,f"{m}_{u}_minus_{b}_{v}",n,round(delta.mean(),3),round(lo,3),round(hi,3),sep=",")
