"""Draw the three matched test runs directly from the published CSV."""
import csv
from pathlib import Path
from statistics import median

folder=Path(__file__).parent
with (folder/"refined_scores.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if r["split"]=="iid"]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="319" viewBox="0 0 960 319">',
     '<title>Orbit decoder comparison on 453 original-domain encounters</title>',
     '<rect width="960" height="319" fill="white"/>',
     '<g font-family="Arial, sans-serif" fill="#17283a">']

def label(x,y,text,size=14,anchor="start",weight=400):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{text}</text>')

def line(x,y,x2,y2,color="#d5dde4",w=1):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>')

label(20,30,"Full-state accuracy on 453 encounters",21,weight=700)
label(20,53,"Dots show three training seeds. Horizontal lines span their range. Numbers give the median.",14)
arms=[("control","Cartesian"),("joint","Cartesian + phase"),("joint_exit","Cartesian + phase, exit"),("elements_exit","Elements, exit"),("elements_energy","Elements, exit + energy")]
for i,(_,name) in enumerate(arms):
    label(20,113+36*i,name,14,weight=700 if i==3 else 400)
for j,(key,title,lo,hi) in enumerate([("strict","Strict passes",0,20),("dr","Position error (a₀)",1,2.5),("dv","Velocity error (v₀)",.40,.55)]):
    start=210+245*j
    label(start,83,title,15,weight=700)
    for v in (lo,(hi+lo)/2,hi):
        x=start+(v-lo)*160/(hi-lo)
        line(x,94,x,273)
        label(x,292,f"{v:g}",12,"middle")
    for i,(mode,_) in enumerate(arms):
        a=[float(r[key]) for r in rows if r["mode"]==mode]
        assert len(a)==3 and lo<=min(a)<=max(a)<=hi
        xx=[start+(v-lo)*160/(hi-lo) for v in a]
        y=108+36*i
        color="#006DA8" if i<3 else "#B74B00"
        line(min(xx),y,max(xx),y,color,2)
        for z,x in enumerate(xx):
            svg.append(f'<circle cx="{x}" cy="{y+4*(z-1)}" r="4" fill="{color}" stroke="white" stroke-width="0.7"/>')
        label(start+218,y+5,f"{median(a):.3f}" if j else str(int(median(a))),14,"end",700)
svg.append("</g></svg>")
(folder/"refined_comparison.svg").write_text("\n".join(svg),encoding="utf-8")
