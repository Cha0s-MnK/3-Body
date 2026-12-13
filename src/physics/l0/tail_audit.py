"""Audit one pass over checksummed L0 records. Does not alter integration state."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from engine import matrix, invariants
from status import DEST, records, summary, TIERS


def geometry(point):
    a = matrix(point)
    m, s = a[:,0], a[:,1:]
    choices = []
    for k in range(3):
        i, j = (k+1)%3, (k+2)%3
        mu = m[i]+m[j]
        u = s[j]-s[i]
        ei = .5*u[3:]@u[3:]-mu/np.linalg.norm(u[:3])
        if ei >= 0:
            continue
        h = np.cross(u[:3],u[3:])
        apo = -mu/(2*ei)*(1+np.sqrt(max(0.,1+2*ei*(h@h)/mu**2)))
        y = s[k]-(m[i]*s[i]+m[j]*s[j])/mu
        r = np.linalg.norm(y[:3])
        eo = .5*y[3:]@y[3:]-m.sum()/r
        vr = y[:3]@y[3:]/r
        tide = 2*m[k]/mu*(apo/(r-apo))**3 if r>apo else np.inf
        delta = abs(m[k]*(m[i]/np.linalg.norm(s[k,:3]-s[i,:3])
                          +m[j]/np.linalg.norm(s[k,:3]-s[j,:3])-mu/r))
        margin = min(-ei*m[i]*m[j]/mu, abs(eo)*mu*m[k]/m.sum())
        if r < 8*apo or tide >= .001:
            tag = "nonhierarchical"
        elif margin <= 8*delta+1e-12:
            tag = "marginal"
        elif eo < 0:
            tag = "bound_out" if vr>0 else "bound_in"
        else:
            tag = "positive_out" if vr>0 else "positive_in"
        choices.append((r/apo, k, tag, r, vr, eo, tide, margin-8*delta-1e-12))
    if not choices:
        return ["no_pair", "", "", "", "", "", "", ""]
    ratio,k,tag,r,vr,eo,tide,margin = max(choices)
    return [tag,k,r,ratio,vr,eo,tide if np.isfinite(tide) else "",margin]


def failure(h):
    if "delta_at_window" in h:
        return "window_state",h["delta_at_window"]
    if "delta" not in h:
        return "exit_vs_window",None
    if None in h["delta"]:
        return "different_channel_or_id",None
    d = np.max(h["delta"],axis=0).tolist()
    return ("event_state" if max(d)>1e-5 else "invariant"), d


def analyze(items):
    tail, precision = [], []
    for r in items:
        tracks = r["tracks"]
        high = tracks[-1]
        bad = [h for h in r["history"] if h["status"]=="disagree"]
        for h in bad:
            reason,d = failure(h)
            precision.append([r["id"],h["horizon"],*h["bits"],reason,
                              *(d or ["","",""]),h.get("drift",""),r["status"]])
        if r["status"]=="numerical_exit":
            continue
        n = [len(t["stages"]) for t in tracks[-2:]]
        stage = ("one_confirmed" if max(n)==3 else
                 "confirming" if max(n)>0 else "search")
        # Geometry at the most advanced epoch. Never compare asynchronous points.
        i = max(range(len(tracks)-2,len(tracks)),key=lambda j:(float(tracks[j]["current"]["t"]),j))
        point = tracks[i]["current"]
        when = float(point["t"])/r["period"]
        initial = invariants(r["start"])
        tail.append([r["id"],r["status"],stage,*n,len(bad),TIERS[len(tracks)-1][0],
                     TIERS[i][0],when,initial[0],max(abs(invariants(point)-initial)),
                     int("legacy" in tracks[i]),len(tracks[i]["events"]),
                     *geometry(point),sum(t["steps"] for t in tracks)])
    return tail,precision


def write(name,header,rows,stamp):
    with (DEST/f"l0_{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(header.split()+["utc"])
        w.writerows(row+[stamp] for row in rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    stamp=datetime.now(timezone.utc).isoformat(timespec="seconds")
    items=list(records())
    rows=list(summary(items))
    tail,prec=analyze(items)
    print(stamp,Counter(r[1] for r in rows),Counter(r[8] for r in rows if r[8]))
    print("tail",Counter(r[2] for r in tail),Counter(r[13] for r in tail))
    print("search",Counter(r[13] for r in tail if r[2]=="search"))
    print("disagreements",len(prec),Counter(r[4] for r in prec))
    print("affected IDs",Counter(dict((r[0],r[-1]) for r in prec).values()))
    print("active tiers",Counter(r[6] for r in tail))
    print("tail steps",sum(r[-1] for r in tail),"total",sum(r[3] for r in rows))
    if args.publish:
        write("snapshot","id status turns steps highest_tier_bits lower_t_P0 higher_t_P0 "
              "revocations channel escaper exit_P0 confirm_P0 max_delta max_drift",rows,stamp)
        write("pending","id status stage low_marks high_marks disagreements allocated_bits "
              "probe_bits probe_P0 E0 probe_drift legacy_seen revoked geometry outer_id "
              "R R_over_apo radial_v outer_e tide margin steps",tail,stamp)
        write("precision","id window_P0 low_bits high_bits reason dt dr dv drift status",prec,stamp)


if __name__=="__main__":
    main()
