"""Draw aligned strict-pass counts from per-seed results."""
import csv
from pathlib import Path
from statistics import median
base=Path(__file__).parent
with (base/"advance_scores.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if r["split"]=="iid"]
with (base/"advance_control.csv").open() as f:
    ref=next(int(r["strict"]) for r in csv.DictReader(f) if r["split"]=="iid")
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 510" width="840" height="510">',
     '<title>Strict passes among 453 original-range test cases</title>',
     '<rect width="840" height="510" fill="white"/>','<g font-family="Arial,sans-serif" fill="#182D40">']
def text(x,y,s,size=14,weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{s}</text>')
text(22,31,"Strict passes among 453 test encounters",21,700)
text(22,55,"Bars show the median across three seeds. Black ticks span the seed range. Panels use different scales.")
def panel(title,y,limit,items,color):
    text(22,y,title,16,700)
    text(670,y,f"Scale 0 to {limit}",13)
    for i,(mode,name) in enumerate(items):
        vals=[int(r["strict"]) for r in rows if r["mode"]==mode] if mode else [ref]
        assert max(vals)<=limit
        a,b,mid=[v*460/limit for v in (min(vals),max(vals),median(vals))]
        h=y+27+36*i
        text(22,h+5,name)
        svg.append(f'<rect x="235" y="{h-8}" width="460" height="16" fill="#EAF0F4"/>')
        svg.append(f'<rect x="235" y="{h-8}" width="{mid}" height="16" fill="{color}"/>')
        if mode:
            svg.append(f'<path d="M{235+a},{h-6}v12m0,-6h{b-a}m0,-6v12" stroke="#17283A" stroke-width="1.6" fill="none"/>')
        text(708,h+5,str(int(median(vals))),15,700)
        if mode:
            text(745,h+5,f"({min(vals)}–{max(vals)})",12)
panel("A   Predictions from initial conditions",90,50,
      [("direct","Previous elements model"),("mean","Mean longitude"),("split","Two mean motions"),
       ("ballistic","Initial mean motion"),("direct_plus","Direct + geometry"),
       ("ballistic_plus","Initial motion + geometry")],"#1D80B3")
panel("B   With numerical integration",347,453,
      [("kepler","Kepler propagation"),("corrected","Learned phase correction"),
       (None,"Full RK4 control")],"#15907B")
text(22,487,"The RK4 control is deterministic. The two hybrid methods switch at radius 5 when possible.",13)
svg.append("</g></svg>")
(base/"advance_comparison.svg").write_text("\n".join(svg),encoding="utf-8")
