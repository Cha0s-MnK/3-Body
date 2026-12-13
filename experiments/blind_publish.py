"""Export compact aggregate CSVs and per-band reference audit trails."""
import csv
from pathlib import Path
import numpy as np
from blind_route import OUT,SEEDS

BASE=Path(__file__).parent


def compact(s):
    if "." in s or "e-" in s:
        try:
            return format(float(s),".9g")
        except ValueError:
            pass
    return s


def export(name,band=None):
    dest=BASE/("blind_"+name+("" if band is None else str(band))+".csv")
    with (OUT/f"{name}.csv").open() as src,dest.open("w",newline="") as fp:
        w=csv.writer(fp,lineterminator="\n")
        rows=csv.reader(src)
        w.writerow(next(rows))
        n=0
        for row in rows:
            if band is None or int(row[1])==band:
                w.writerow([compact(v) for v in row])
                n+=1
        if band is not None:
            assert n==300


if __name__=="__main__":
    d=np.load(OUT/"reference.npz")
    ok=d["k"]>=0
    np.testing.assert_array_equal(np.load(OUT/"test_cases.npz")["rows"],278+np.flatnonzero(ok))
    with (OUT/"test_counts.csv").open() as f:
        rates={(r["group"],r["model"]):r for r in csv.DictReader(f)}
    for seed in SEEDS:
        with (OUT/"test_cost.csv").open() as f:
            for row in csv.DictReader(f):
                assert int(row["draws"])==900
                assert row["pass"]==rates["all",row["model"]][f"seed{row['seed']}"]
        for mode in ("route60","economy","combined"):
            if mode=="route60":
                ids=np.load(OUT/f"actual{seed}.npz")["ids"]
            else:
                key="grid" if mode=="economy" else mode
                ids=278+np.flatnonzero(np.load(OUT/f"{key}{seed}.npz")["ask"][278:])
            assert len(ids)==len(np.unique(ids))
            assert ids.min()>=278 and ids.max()<1178
    for name in ("history","frame_history","test","test_counts","val_counts","test_cost",
                 "test_pairs","test_projection","combined","fast"):
        export(name)
    for band in range(3):
        export("audit",band)
