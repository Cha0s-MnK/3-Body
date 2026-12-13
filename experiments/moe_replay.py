"""Verify all checkpoints and the old strict comparison on the same rows."""
import csv
from pathlib import Path
import torch
import numpy as np
from moe_train import Extended,DEST,SOURCE,geometry

d=np.load(SOURCE/"prepared.npz")
raw=d["X"][-len(d["split"]):]*d["std"]+d["mean"]
features=np.c_[raw,geometry(raw)]
print("seed,mode,weight,epoch,lr,classification,state,phase,val_classification,val_state,val_phase,seconds")
checkpoints=sorted([*DEST.glob("*/s*_w1.pt"),*DEST.glob("gate/s*_w0.pt")])
assert len(checkpoints)==18
for path in checkpoints:
    obj=torch.load(path,map_location="cpu",weights_only=True)
    seed,w=obj["seed"],obj["weight"]
    assert obj["epochs"]==60 and path.stem==f"s{seed}_w{w}"
    net=Extended()
    x=((features-obj["mean"].numpy())/obj["std"].numpy()).astype("f")
    net.load_state_dict(obj["model"])
    net.cuda().eval()
    with torch.no_grad(),np.load(path.with_suffix(".npz")) as archived:
        for y,key in zip(net(torch.from_numpy(x).cuda()),("state","phase")):
            np.testing.assert_allclose(y.cpu().numpy(),archived[key],atol=1e-5,rtol=1e-5)
    with path.with_suffix(".csv").open() as f:
        rows=list(csv.reader(f))[1:]
    assert [int(r[0]) for r in rows]==list(range(1,61))
    for row in rows:
        if int(row[0]) in (1,20,40,60):
            print(seed,path.parent.name,w,*row,sep=",")

with Path("experiments/advance_scores.csv").open() as f:
    old={(r["seed"],r["mode"],r["split"]):r for r in csv.DictReader(f)}
with Path("experiments/moe_scores.csv").open() as f:
    count=0
    for r in csv.DictReader(f):
        name={"ballistic":"ballistic_plus","geometry":"direct_plus"}.get(r["model"],r["model"])
        key=r["seed"],name,r["group"]
        if key in old:
            count+=1
            for metric in ("n","strict","pair"):
                assert old[key][metric]==r[metric],(key,metric)
    assert count==75,count
