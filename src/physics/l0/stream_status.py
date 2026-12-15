"""Read only committed blocks and live atomic checkpoints. No training imports."""
from collections import Counter, defaultdict
from datetime import datetime
import json
import sys

import stream256 as s


def report():
    levels = defaultdict(Counter)
    for folder in s.ROOT.glob("L[0-9]*"):
        c = levels[folder.name]
        for block in folder.iterdir():
            if not block.name.isdigit():
                continue
            done = block/"complete.json"
            if done.exists():
                c.update(json.loads(done.read_text())["counts"])
                c["sealed"] += s.BLOCK
                continue
            for p in block.glob("train_*.json"):
                r = s.h.read(p)
                assert all(float(t["current"]["t"]) <= 256*r["period"] for t in r["tracks"])
                status = s.outcome(r)
                if status is None:
                    status = {"review":"await_review","pending":"await_extension"}.get(
                        r["status"],r["status"])
                c[status] += 1
                if status == "exit":
                    pt = r["tracks"][-1]["current"]
                    c["long"] += int(float(pt["t"]) >= 10*r["period"])
                    c["bound"] += int(4 <= pt["k"] <= 6)
    for folder,c in levels.items():
        c["total"] = 192*4**int(folder[1:])
        c["unstarted"] = c["total"]-sum(v for k,v in c.items()
                                           if k not in ("long","bound","sealed","total"))
    gpu = defaultdict(Counter)
    for p in (s.ROOT/"gpu").glob("*/complete.json"):
        d = json.loads(p.read_text())
        gpu[f"L{d['level']}"].update(n=d["n"],keep=d["keep"])
    return dict(time=datetime.now().isoformat(),mpfr=levels,gpu=gpu)


if __name__ == "__main__":
    path = s.ROOT/"last_report.json"
    if path.exists():
        print("previous",path.read_text())
    result = report()
    print("current",json.dumps(result))
    if "--save" in sys.argv:
        s.e.atomic(path,result)
