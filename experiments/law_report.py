"""Rebuild published tables, paired diagnostics and exchange distribution figure."""
from pathlib import Path
import csv
import numpy as np
import shutil
from law_stats import ROOT,x,load,energy_score,ci

base=Path(__file__).parent


def publish(name,headers,rows):
    with (base/f"law_{name}.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(headers.split(","))
        writer.writerows(rows)


def read(name):
    with (ROOT/f"{name}.csv").open() as fp:
        return list(csv.DictReader(fp))


def metrics():
    for name in ("status","joint","point","marginal","brutus","checks","cost_train","train",
                 "compact_train","direct_train","compact_direct_train","time"):
        shutil.copyfile(ROOT/f"{name}.csv",base/f"law_{name}.csv")
    runs=read("time")
    for key in ("fine_tight","direct","direct_tight"):
        d=np.load(ROOT/f"out_{key}.npz")
        for t in np.atleast_1d(d["seconds"]):
            runs.append(dict(mode=key,seconds=t,steps=d["steps"].sum() if key=="fine_tight" else 0))
    rows=[]
    for mode in dict.fromkeys(r["mode"] for r in runs):
        cases=[r for r in runs if r["mode"]==mode]
        sec=[float(r["seconds"]) for r in cases]
        rows.append([mode,len(sec),min(sec),np.median(sec),max(sec),cases[0]["steps"]])
    publish("timings","mode,runs,min_s,median_s,max_s,steps",rows)
    paired=[]
    for ref,law,control in [("fine","law24","direct"),("fine_tight","law_tight24","direct_tight")]:
        target,p=load(ref)
        a,pa=load(law)
        b,pb=load(control)
        delta=energy_score(a,target)-energy_score(b,target)
        bs=((pa-p)**2-(pb-p)**2).sum(1)
        for key,v in [("energy_score",delta),("brier",bs)]:
            paired.append([ref,law,control,key,v.mean(),v.mean()-ci(v),v.mean()+ci(v)])
        del a,b
    publish("paired","ref,law,comparison,metric,delta,low,high",paired)
    raw=np.load(ROOT/"out_fine.npz")["out"]
    tight=np.load(ROOT/"out_fine_tight.npz")["out"]
    group=[]
    for i in range(3):
        ind=np.arange(i,len(raw),3)
        for code in [-1,0,1,2]:
            for code2 in [-1,0,1,2]:
                group.append([i,code,code2,sum((raw[ind,0]==code)&(tight[ind,0]==code2))])
    publish("transitions","band,original,compact,n",group)


def plot():
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="692" viewBox="0 0 1040 692">',
         '<title>Conditional distributions of exchanged binaries</title>',
         '<rect width="1040" height="692" fill="white"/><g font-family="Arial,sans-serif" fill="#142F47">']
    def text(x,y,s,size=14,bold=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
    colors=["#142F47","#008477","#C75820"]
    text(28,38,"What changes when the exit requires a compact binary?",25,700)
    text(28,66,"Cumulative distributions among exchanges, conditional on each method’s own returned sample.")
    for i,l in enumerate(["Fine GPU integration","Constrained mixture","Direct mixture"]):
        X=30+305*i
        svg.append(f'<path d="M{X} 94 h38" stroke="{colors[i]}" stroke-width="3"/>')
        text(X+46,99,l)
    axes=[("Binding energy magnitude",.15),("Eccentricity",1.),("Escape speed at radius 20",1.6)]
    for row,(header,models) in enumerate([("Original exit rule",["fine","law24","direct"]),
            ("Compact exit rule",["fine_tight","law_tight24","direct_tight"])]):
        top=164+253*row
        text(28,top-30,header,18,700)
        for col,(title,high) in enumerate(axes):
            left=70+332*col
            text(left+132,top-6,title,14,600,"middle")
            for frac in [0,.25,.5,.75,1]:
                y=top+163*(1-frac)
                svg.append(f'<path d="M{left} {y} h264" stroke="#DCE4EA"/>')
                text(left-7,y+4,f"{100*frac:g}%",12,400,"end")
            for frac in [0,1/3,2/3,1]:
                text(left+264*frac,top+181,f"{frac*high:.2f}",12,400,"middle")
        for i,name in enumerate(models):
            d,_=load(name)
            a=d[(d[:,:,0]>=0)&(d[:,:,0]<2)]
            for col,(_,high) in enumerate(axes):
                left=70+332*col
                grid=np.linspace(0,high,301)
                prob=np.searchsorted(np.sort(a[:,1+col]),grid,side="right")/len(a)
                pts=" ".join(f"{left+264*z/high:.2f},{top+163*(1-v):.2f}" for z,v in zip(grid,prob))
                dash=["","8 3","2 3"][i]
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="{[3.6,2.5,2.1][i]}" stroke-dasharray="{dash or "none"}"/>')
    text(28,638,"The compact rule requires the osculating binary apoapsis to be at most 4 at the radius-20 crossing.",14)
    text(28,663,"Energy and speed use simulation units. Axis limits truncate the display only. Full tails are included in the tables.",13)
    (base/"law.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf-8")


if __name__=="__main__":
    metrics()
    plot()
