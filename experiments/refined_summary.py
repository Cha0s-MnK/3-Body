"""Summarize independent, reused and diagnostic samples separately."""
from refined_gpu import ROOT,OLD
from brutus_spot import run
import csv,numpy as np

with (ROOT/"brutus.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==4641 and len({(r["block"],r["row"]) for r in rows})==len(rows)
assert sum(int(r["alert"]) for r in rows)==34
for b in range(16):
    for z in range(3):
        assert sum(r["source"]=="fresh" and int(r["block"])==b and
                   int(r["band"])==z for r in rows)==64

def summary(group,band,rr):
    counts=[sum(int(r[key]) for r in rr) for key in
            ("converged","pair","strict","one_percent","absolute_1e_minus5")]
    err=np.array([[float(r[key]) for key in ("dt_P0","dr","dv")] for r in rr
                  if int(r["pair"])])
    print(group,band,len(rr),*counts,*np.median(err,axis=0),*err.max(0),sep=",")

print("source,band,n,converged,pair,strict,one_percent,absolute_1e_minus5,median_dt_P0,median_dr,median_dv,max_dt_P0,max_dr,max_dv")
for group in ("fresh","prior","targeted","all_alerts","unique"):
    selected=[r for r in rows if group==r["source"] or group=="unique" or
              (group=="all_alerts" and int(r["alert"]))]
    for b in ("all","0","1","2"):
        summary(group,b,[r for r in selected if b=="all" or r["band"]==b])

# Publish the flagged cases separately. Preserve a local reference subset.
with open("experiments/refined_exceptions.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(r for r in rows if int(r["alert"]) or not int(r["absolute_1e_minus5"]))
ids,states,times,esc=[],[],[],[]
for i in range(16):
    with np.load(OLD/f"block_{i:02d}.npz") as d:
        x=d["x"]
    for r in rows:
        if int(r["block"])!=i or not int(r["converged"]):
            continue
        j=int(r["row"])
        s,t,k=run(x[j],1 if r["bits"]=="144" else 2)
        ids.append((i,j))
        states.append(s)
        times.append(t)
        esc.append(k)
np.savez(ROOT/"brutus_reference.npz",ids=ids,s=states,t=times,k=esc)
