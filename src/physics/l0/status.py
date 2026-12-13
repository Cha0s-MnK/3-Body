"""Read-only L0 checkpoint audit. Writes a dated table only with --publish."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from batch import RUN, ROOT, TIERS, digest, identity, load_inputs, initial, read, assess

DEST = ROOT / "experiments"


def records():
    x = load_inputs()
    raw = (RUN/"manifest.json").read_bytes()
    manifest = json.loads(raw)
    assert digest(x.astype("<f8").tobytes()) == manifest["input_sha"]
    assert identity() == manifest["build"]
    for i,row in enumerate(x):
        rec = read(RUN/f"{i:03d}.json")
        assert rec["id"] == i and rec["key"] == digest(raw)
        assert initial(row) == rec["start"]
        if rec["status"] == "numerical_exit":
            final = rec["history"][-1]
            result = assess(rec["start"], *rec["tracks"][-2:])
            assert all(final[k] == v for k,v in result.items())
            assert float(result["event"]["t"]) < float(result["t_confirm"])
        yield rec


def summary(items):
    for r in items:
        tracks = r["tracks"]
        last = r["history"][-1] if r["status"] == "numerical_exit" else None
        yield [r["id"],r["status"],r["turns"],sum(t["steps"] for t in tracks),
               TIERS[len(tracks)-1][0],
               *(round(float(t["current"]["t"])/r["period"],8) for t in tracks[-2:]),
               sum(len(t["events"]) for t in tracks),
               last["physical_channel"] if last else "",
               last["escaper"] if last else "",
               float(last["event"]["t"])/r["period"] if last else "",
               float(last["t_confirm"])/r["period"] if last else "",
               max(map(max,last["delta"])) if last else "",
               last["drift"] if last else ""]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish",action="store_true")
    args = parser.parse_args()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    items = list(records())
    rows = list(summary(items))
    print(now, len(rows), Counter(a[1] for a in rows))
    print("steps",sum(a[3] for a in rows),"started",sum(a[3]>0 for a in rows),
          "96/144 started",sum(all(t["steps"] for t in r["tracks"][:2]) for r in items))
    print("channels",Counter(a[8] for a in rows if a[8]))
    print("tiers",Counter(a[4] for a in rows))
    print("confirmation stages",Counter(tuple(len(t["stages"]) for t in r["tracks"][-2:]) for r in items))
    for r in items:
        if r.get("error"):
            print(r["id"],r["error"])
    if args.publish:
        with (DEST/"l0_snapshot.csv").open("w",newline="") as f:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(("id,status,turns,steps,highest_tier_bits,lower_t_P0,higher_t_P0,"
                        "revocations,channel,escaper,exit_P0,confirm_P0,max_delta,max_drift,utc").split(","))
            w.writerows(row+[now] for row in rows)
