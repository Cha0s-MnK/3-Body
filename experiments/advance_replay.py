"""Validate archived outputs and reproduce the old elements_exit controls."""
import csv
from pathlib import Path
import torch
import numpy as np
from phase_train import Network
from advance_tail_train import net
from advance_score import ROOT,SOURCE,ALL
from advance_geometry import geometry

with np.load(SOURCE/"prepared.npz") as d:
    x=d["X"][-len(d["split"]):]
    raw=x*d["std"]+d["mean"]
    features=np.c_[raw,geometry(raw)]
with np.load(ROOT/"tail.npz") as d:
    tail=torch.from_numpy(d["ev"]).cuda()
print("seed,mode,epoch,lr,classification,state,phase,val_classification,val_state,val_phase,seconds")
for seed in (42,73,104):
    for mode in ("direct",*ALL):
        base=SOURCE/"elements" if mode=="direct" else ROOT/mode
        name=f"s{seed}_w1"
        obj=torch.load(base/(name+".pt"),map_location="cpu",weights_only=True)
        assert obj["epochs"]==60 and obj["seed"]==seed and obj["weight"]==1
        nn=Network()
        inp=x
        if mode.endswith("_plus"):
            nn.layers[0]=torch.nn.Linear(31,384)
            inp=((features-obj["mean"].numpy())/obj["std"].numpy()).astype("f")
        nn.load_state_dict(obj["model"])
        nn.cuda().eval()
        with torch.no_grad(),np.load(base/(name+".npz")) as results:
            for y,key in zip(nn(torch.from_numpy(inp).cuda()),("state","phase")):
                np.testing.assert_allclose(y.cpu().numpy(),results[key],atol=1e-5,rtol=1e-5)
        with (base/(name+".csv")).open() as f:
            rows=list(csv.reader(f))[1:]
        assert [int(r[0]) for r in rows]==list(range(1,61))
        for row in rows:
            if int(row[0]) in (1,10,20,30,40,50,60):
                print(seed,mode,*row,sep=",")
    nn=net()
    nn.load_state_dict(torch.load(ROOT/f"tail_{seed}.pt",map_location="cpu",weights_only=True))
    nn.cuda().eval()
    with torch.no_grad():
        np.testing.assert_allclose(nn(tail).cpu().numpy(),np.load(ROOT/f"tail_{seed}.npy"),atol=1e-5,rtol=1e-5)

def rows(name,mode):
    with Path("experiments",name).open() as f:
        return {(r["seed"],r["split"]):r for r in csv.DictReader(f) if r["mode"]==mode}

old=rows("refined_scores.csv","elements_exit")
new=rows("advance_scores.csv","direct")
assert len(old)==9 and len(new)==18
for key,r in old.items():
    for metric in ("strict","pair","loose","dr","dv","valid"):
        np.testing.assert_allclose(float(new[key][metric]),float(r[metric]),rtol=1e-10)
