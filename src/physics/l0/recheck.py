"""Independent targeted reruns. Only reads the main queue, never supplies labels."""
import csv
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from batch import ROOT, single_writer, read, save, identity, digest
from engine import TIERS, fresh, advance, compare
from status import records, DEST

FOLDER = ROOT/"local/l0_recheck"
# Local to this standalone process. No changes to the live solver's tier list.
EXTRA = (320,"1e-35",".03125")


def seed(r, reason):
    source = r["tracks"][-1]
    assert source["steps"] and source["status"] in ("checkpoint","window","confirmed")
    return dict(id=r["id"],start=r["start"],period=r["period"],reason=reason,
                reference=source, tier=len(r["tracks"]), track=fresh(r["start"]),
                horizon=r["history"][-1]["horizon"] if reason=="ceiling" else None,
                status="queued",build=identity(),audit_sha=digest(Path(__file__).read_bytes()))


def step(rec,budget=512):
    source,track = rec["reference"],rec["track"]
    # A confirmed reference requires room to localize the final root on either
    # side of the original time. A window reference uses the exact saved epoch.
    end = source["current"]["t"]
    if source["status"]=="confirmed":
        end = str(rec["horizon"]*rec["period"] if rec["horizon"] else float(end)+rec["period"])
    advance(track,rec["tier"],end,budget)
    rec["status"]="running"
    if track["status"]=="checkpoint":
        return
    if (track["status"]=="confirmed") != (source["status"]=="confirmed"):
        rec["status"]="event_mismatch"
        return
    if track["status"]=="confirmed":
        ds=[compare(p,q) for p,q in zip(track["stages"],source["stages"],strict=True)]
    else:
        ds=[compare(track["current"],source["current"])]
    rec["delta"]=ds
    rec["status"]="within" if all(d and max(d)<=1e-5 for d in ds) else "exceeds"


def process(path):
    rec=read(path)
    try:
        step(rec)
    except Exception as exc:
        rec.update(status="error",error=repr(exc))
    save(path,rec)
    return rec["status"]


def main():
    TIERS.append(EXTRA)
    FOLDER.mkdir(exist_ok=True)
    with single_writer(FOLDER):
        with (DEST/"l0_aligned.csv").open() as f:
            selected={int(r["id"]) for r in csv.DictReader(f) if r["result"]=="exceeds"}
        for r in records():
            reason = "ceiling" if r["status"]=="precision_review" else "alignment"
            if reason=="alignment" and r["id"] not in selected:
                continue
            path=FOLDER/f"{reason}_{r['id']:03}.json"
            if not path.exists():
                save(path,seed(r,reason))
        queue=deque()
        config=identity()
        for path in sorted(FOLDER.glob("*.json"),key=lambda p: (not p.name.startswith("ceiling"), p.name)):
            rec=read(path)
            if rec["build"]!=config or rec["audit_sha"]!=digest(Path(__file__).read_bytes()):
                raise ValueError("Changed solver or audit configuration")
            if rec["status"] in ("queued","running"):
                queue.append(path)
        from time import monotonic
        last_scan = monotonic()
        with ThreadPoolExecutor(3) as pool:
            while queue and not (FOLDER/"PAUSE").exists():
                # During this finite run also include newly exhausted main tiers.
                if monotonic()-last_scan>30:
                    last_scan=monotonic()
                    for r in records():
                        if r["status"]!="precision_review":
                            continue
                        path=FOLDER/f"ceiling_{r['id']:03}.json"
                        if not path.exists():
                            save(path,seed(r,"ceiling"))
                            queue.appendleft(path)
                paths=[queue.popleft() for _ in range(min(3,len(queue)))]
                for path,status in zip(paths,pool.map(process,paths)):
                    print(path.stem,status,flush=True)
                    if status=="running":
                        queue.append(path)
        print(Counter(read(p)["status"] for p in FOLDER.glob("*.json")),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
