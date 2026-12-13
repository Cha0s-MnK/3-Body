"""Plot the paired scoring change and the phase-free training control."""
import csv
from pathlib import Path
from statistics import mean
base=Path(__file__).parent
with (base/"moe_scores.csv").open() as f:
    rows=list(csv.DictReader(f))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="424" viewBox="0 0 850 424">',
     '<title>Role of phase in binary escape predictions</title>',
     '<rect width="850" height="424" fill="white"/><g fill="#162D43" font-family="Arial,sans-serif">']


def label(x,y,value,size=14,bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{value}</text>')


label(22,32,"Which encounters benefit from relaxing phase?",21,700)
label(22,57,"Mean pass rate across three seeds. Each bar uses the same 0–100% scale.")
colors=["#174868","#029881","#BB582B"]
for j,name in enumerate(["Strict","Same predictions, free phase","Retrained without phase loss"]):
    x=[215,326,590][j]
    svg.append(f'<rect x="{x}" y="79" width="12" height="12" fill="{colors[j]}"/>')
    label(x+18,90,name,13)
for i,(group,title) in enumerate([("iid","All 453 encounters"),("retained","291 retained"),("exchange","162 exchanges"),("long","54 long resonances")]):
    y=113+73*i
    label(22,y+30,title,15,600)
    for j,(model,metric) in enumerate([("moe","strict"),("moe","free"),("moe0","free")]):
        value=mean(100*int(r[metric])/int(r["n"]) for r in rows if r["group"]==group and r["model"]==model)
        top=y+19*j
        svg.append(f'<rect x="215" y="{top}" width="555" height="14" fill="#EDF2F6"/>')
        svg.append(f'<rect x="215" y="{top}" width="{value*5.55:.2f}" height="14" fill="{colors[j]}"/>')
        label(779,top+12,f"{value:.1f}%",13)
label(22,411,"Long resonances overlap the retained and exchange groups. All bars use learned routing.",13)
(base/"moe.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf-8")
