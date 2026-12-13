"""Compare the two latest tracks at a shared epoch, never modifying live records."""
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
import argparse
from datetime import datetime, timezone
from collections import Counter
from engine import chunk, compare, invariants, matrix, TIERS
from status import DEST, records
from tail_audit import geometry


def sync(r):
    j = len(r["tracks"])-2
    pair = r["tracks"][-2:]
    points = [t["current"] for t in pair]
    times = [Decimal(p["t"]) for p in points]
    first = 0 if times[0] <= times[1] else 1
    other = 1-first
    end = points[other]["t"]
    t = float(end)/r["period"]
    row = [r["id"],TIERS[j][0],TIERS[j+1][0],t,TIERS[j+first][0]]
    # Abort a diagnostic replay at a new event, never step over it.
    if times[0] != times[1]:
        kind,n,p = chunk(points[first],j+first,end,4096)
        if kind != "window" or abs(float(p["t"])-float(end))>1e-10:
            return row+[n,kind,"","","","","","",""]
        points[first] = p
    else:
        n = 0
    d = compare(*points)
    assert d is not None
    drift = max(float(max(abs(invariants(p)-invariants(r["start"])))) for p in points)
    g = [geometry(p) for p in points]
    return row+[n,"within" if max(d)<=1e-5 else "exceeds",d[1],d[2],drift,
                g[0][0],g[0][1],g[1][0],g[1][1]]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    stamp=datetime.now(timezone.utc).isoformat(timespec="seconds")
    cohort=[r for r in records() if r["status"]=="running"
            and all(t["status"]=="checkpoint" and not t["stages"]
                    and float(t["current"]["t"])>=100*r["period"] for t in r["tracks"][-2:])]
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(sync,cohort))
    print(stamp,Counter(row[6] for row in rows))
    if not args.publish:
        raise SystemExit(0)
    # The original cohort is frozen for recheck.py. Never overwrite its selection.
    with (DEST/"l0_aligned.csv").open("x",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("id low_bits high_bits epoch_P0 replay_bits steps result dr dv drift low_geometry low_outer high_geometry high_outer utc".split())
        w.writerows(row+[stamp] for row in rows)
