"""Recompute paired differences, selected-set counts and an accuracy/coverage chart."""
import csv
import shutil
from pathlib import Path
import numpy as np

base=Path(__file__).parent
root=Path("local/select")


def read(name):
    with (root/f"{name}.csv").open() as fp:
        return list(csv.DictReader(fp))


def write(name,header,rows):
    with (base/f"select_{name}.csv").open("w",newline="") as fp:
        w=csv.writer(fp,lineterminator="\n")
        w.writerow(header.split(","))
        w.writerows(rows)


for name in ("train","audit","rank_audit","census_audit","exchange_audit","scores","risk","scale","dispatch"):
    shutil.copyfile(root/f"{name}.csv",base/f"select_{name}.csv")
cases=np.load(root/"cases.npz")
summary=[]
for group in ("previous","population","trusted"):
    k=cases[group+"_k"]
    for name,g in [("all",k>=0),("exchange",k!=2),("retained",k==2)]:
        def rate(key):
            return np.mean([cases[f"{group}_{key}_{s}"][g] for s in (42,73,104)],axis=0)
        delta=100*(rate("decoded")-rate("control"))
        lo,hi=np.percentile(np.random.default_rng(999).choice(delta,(10000,len(delta))).mean(1),[2.5,97.5])
        summary.append([group,name,len(delta),*[100*rate(mode).mean() for mode in ("separate","reduced","control","decoded")],
                        delta.mean(),lo,hi])
write("paired","group,subset,n,separate,reduced,control,decoded,delta_pp,lo,hi",summary)
audits=[]
for name in ("rank","census","exchange"):
    data=read(name+"_audit")
    idx=np.array([int(a["id"]) for a in data])
    ok=[r for r in data if r["free"]!=""]
    n=len(ok)
    good=sum(int(r["free"]) for r in ok)
    p=good/n
    z=1.959964
    w=1+z*z/n
    c=(p+z*z/(2*n))/w
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/w
    ref_ex=sum(r["k"]!="2" for r in ok)
    audits.append([name,len(data),n,good,ref_ex,sum(r["k"]!="2" and r["free"]=="1" for r in ok),
                   *np.bincount(idx%3,minlength=3),p,c-h,c+h])
write("groups","group,selected,confirmed,pass,true_exchange,pass_exchange,band0,band1,band2,rate,wilson_lo,wilson_hi",audits)
assert set(r["id"] for r in read("rank_audit"))<=set(r["id"] for r in read("census_audit"))
assert not set(r["id"] for r in read("exchange_audit"))&set(r["id"] for r in read("census_audit"))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="480" viewBox="0 0 860 480">',
     '<title>Selective prediction on the held-out ranking pool</title>',
     '<rect width="860" height="480" fill="white"/><g fill="#183852" font-family="Arial,sans-serif">']


def text(x,y,s,size=14,bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-weight="{bold}" font-size="{size}">{s}</text>')


text(25,36,"How many encounters can the neural model handle?",22,700)
text(25,64,"300,000 held-out draws ranked by estimated reliability. Scores ignore binary phase.")
text(25,104,"Coverage",14,700)
text(150,104,"Selected",14,700)
text(260,104,"Pass fraction against GPU RK4, with missing exits counted as failures",14,700)
for i,r in enumerate(read("risk")):
    y=133+31*i
    v=float(r["fraction_all"])
    color="#078373" if i==1 else "#38648A"
    text(25,y,f'{100*float(r["coverage"]):g}%')
    text(150,y,f'{int(r["top"]):,}')
    svg.append(f'<rect x="260" y="{y-13}" width="480" height="15" fill="#E4EBF1"/>')
    svg.append(f'<rect x="260" y="{y-13}" width="{480*v:.2f}" height="15" fill="{color}"/>')
    text(755,y,f"{100*v:.2f}%",14,600)
text(25,422,"Brutus independently confirmed 597 passes among the top 600. Only one was an exchange.",15,700)
text(25,449,"Other bars use numerical GPU labels. The screening policy favors retained binaries.",14)
(base/"select.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf-8")
