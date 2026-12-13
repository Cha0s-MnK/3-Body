"""Aggregate synchronized timings, preserving every original timing record."""
import csv
import shutil
from pathlib import Path
from statistics import mean,median
import numpy as np

base=Path(__file__).parent
root=Path("local/manifold")


def rows(name):
    with (root/f"{name}.csv").open() as fp:
        return list(csv.DictReader(fp))


def key(r):
    return r.get("mode",r.get("model"))


def warm(r):
    return int(r.get("round",r.get("run")))>0


for name in ("budget_time","hybrid","loss","neural_time","paired","rk_time","scores"):
    shutil.copyfile(root/f"{name}.csv",base/f"manifold_{name}.csv")
scores=rows("scores")
flags=np.load(root/"flags.npz")
for model in ("stage_safe","stage05","full16","legacy05"):
    np.testing.assert_array_equal(flags["full05"],flags[model])
results={}
for table in ("neural_time","rk_time","budget_time","hybrid"):
    records=rows(table)
    for model in dict.fromkeys(map(key,records)):
        sample=[r for r in records if key(r)==model and warm(r)]
        times=[1000*float(r["seconds"]) for r in sample]
        def rate(group,field="free"):
            if table=="hybrid":
                if field=="strict":
                    return ""
                return 100*mean(int(r["free" if group=="all" else group]) for r in sample)/dict(all=708,exchange=253,long=93)[group]
            count=[r for r in scores if key(r)==model and r["group"]==group and r[field]]
            if not count:
                return ""
            return 100*mean(int(r[field])/int(r["n"]) for r in count)
        results[model]=[len(times),median(times),min(times),max(times),rate("all","strict"),rate("all"),rate("exchange"),rate("long")]
with (base/"manifold_summary.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("mode,warm_runs,median_ms,min_ms,max_ms,strict_pct,free_pct,exchange_free_pct,long_free_pct".split(","))
    for name,vals in results.items():
        w.writerow([name,*[round(x,4) if x!="" else "" for x in vals]])

svg=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="548" viewBox="0 0 980 548">',
     '<title>Binary escape accuracy and median batch latency</title>',
     '<rect width="980" height="548" fill="white"/><g font-family="Arial,sans-serif" fill="#173550">']


def text(x,y,s,size=14,bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-weight="{bold}" font-size="{size}">{s}</text>')


text(24,37,"Binary escape predictions on the same 900 inputs",24,700)
text(24,66,"Median elapsed time after warm-up on one RTX 5070 Ti Laptop GPU. Pass rates use 708 accepted exits.")
for x,title in [(24,"Method"),(265,"Batch time"),(388,"Strict"),(486,"Free phase"),(656,"Exchange"),(814,"Long")]:
    text(x,108,title,15,700)
for i,(name,title) in enumerate([("frame_phys","Prior neural model"),("separate","Separate escape network"),
        ("joint","Constrained + separate"),("previous","Prior hybrid"),("split16","Separate + selective RK4"),
        ("stage05","Staged RK4"),("stage_safe","Staged, tighter switch"),("full8","Full RK4, cap 8,192"),
        ("full16","Full RK4, cap 16,384"),("full05","Full RK4, cap 32,768"),("full00625","Full fine RK4")]):
    y=141+i*33
    n,t,_,_,strict,*rates=results[name]
    text(24,y,title)
    text(265,y,f"{t:,.1f} ms")
    text(388,y,"—" if strict=="" else f"{strict:.1f}%")
    for x,value in zip((486,656,814),rates):
        svg.append(f'<rect x="{x}" y="{y-12}" width="84" height="12" fill="#EAF0F3"/>')
        svg.append(f'<rect x="{x}" y="{y-12}" width="{value*.84}" height="12" fill="#06857E"/>')
        text(x+91,y,f"{value:.1f}%",13)
text(24,508,"All bars use 0–100%. Exchange (253) and long (93) are overlapping subsets, scored with free phase.",13)
text(24,530,"A dash means no physical phase prediction for the complete batch. All RK4 rows use η = 0.05 except fine (0.00625).",13)
(base/"manifold.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf-8")
