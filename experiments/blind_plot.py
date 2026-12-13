"""Make an SVG directly from independent endpoint and all-attempt cost tables."""
import csv
from pathlib import Path
from statistics import mean
root=Path(__file__).parent


def read(name):
    with (root/f"blind_{name}.csv").open() as f:
        return list(csv.DictReader(f))


rates={(r["group"],r["model"]):float(r["mean_percent"]) for r in read("test_counts")}
costs=read("test_cost")
comb=[r for r in read("combined") if r["split"]=="test" and r["group"]=="all"]
counts={r["group"]:r["n"] for r in read("test_counts")}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="655" viewBox="0 0 920 655">',
     '<title>Independent binary scattering benchmark</title>',
     '<rect width="920" height="655" fill="white"/><g font-family="Arial,sans-serif" fill="#142D45">']


def text(x,y,s,size=14,bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-weight="{bold}" font-size="{size}">{s}</text>')


def bar(y,v,color,scale):
    svg.append(f'<rect x="238" y="{y-14}" width="465" height="16" fill="#edf2f6"/>')
    svg.append(f'<rect x="238" y="{y-14}" width="{465*v/scale:.2f}" height="16" fill="{color}"/>')
    text(716,y,f"{v:.1f}%",14,600)


text(24,34,"Phase-free prediction on independent Brutus exits",23,700)
text(24,60,"Three-seed means. Accuracy uses confirmed exits. Integration steps cover all 900 draws.")
text(24,101,f'Exchange only   /   {counts["exchange"]} exits',17,700)
text(238,101,"Pass rate   ·   0–50%",13)
for i,(key,title) in enumerate([("blind","Previous experts"),("control","Extra training"),("physics","Conservation loss"),
                                 ("frame","Reflected features"),("frame_phys","Reflected + conservation"),("frame_phys_proj","Plus velocity projection")]):
    y=132+29*i
    text(24,y,title)
    v=rates["exchange",key]
    assert v<=50
    bar(y,v,"#0B827A",50)
text(24,334,f'All   /   {counts["all"]} exits',17,700)
text(238,334,"Pass rate   ·   0–100%",13)
text(798,334,"RK4 steps",13,700)
for i,(key,title) in enumerate([("prev_gate","Previous long gate"),("switch","Switch at radius 5"),
        ("economy","Capped integration"),("combined","Reflected + capped"),("route60","Adaptive 60"),
        ("route80","Adaptive 80"),("medium","Full medium"),("fine","Full fine")]):
    y=367+31*i
    text(24,y,title)
    if key=="combined":
        v=mean(100*int(r["combined_pass"])/int(r["n"]) for r in comb)
        steps=mean(int(r["all_steps"]) for r in comb)
    else:
        v=rates["all",key]
        steps=mean(int(r["steps"]) for r in costs if r["model"]==key)
    bar(y,v,"#214D78" if key!="combined" else "#0B827A",100)
    text(798,y,f"{steps/1e6:.2f} M")
text(24,629,"Adaptive 60 and 80 refer to validation dispatch percentiles. Step counts exclude neural inference.",13)
(root/"blind.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf-8")
