"""Validate checkpoint replay and collect final loss diagnostics."""
import csv
from refined_gpu import ROOT
from phase_train import Network,SEEDS,EPOCHS
import torch
import numpy as np

with np.load(ROOT/"prepared.npz") as d:
    X=torch.from_numpy(d["X"][-len(d["split"]):]).cuda()
    mean,std=d["mean"],d["std"]
print("seed,mode,epoch,lr,classification,state,phase,val_classification,val_state,val_phase,seconds")
for seed in SEEDS:
    for name,weight in (("cart",0),("cart",1),("elements",1)):
        tag=f"s{seed}_w{weight}"
        base=ROOT/name
        ck=torch.load(base/(tag+".pt"),map_location="cpu",weights_only=True)
        assert (ck["seed"],ck["weight"],ck["epochs"])==(seed,weight,EPOCHS)
        for arr,key in ((mean,"mean"),(std,"std")):
            np.testing.assert_array_equal(ck[key].numpy(),arr)
        net=Network()
        net.load_state_dict(ck["model"])
        net.cuda().eval()
        with torch.no_grad(),np.load(base/(tag+".npz")) as d:
            for result,key in zip(net(X),("state","phase")):
                np.testing.assert_allclose(result.cpu().numpy(),d[key],atol=1e-5,rtol=1e-5)
        with (base/(tag+".csv")).open() as f:
            history=list(csv.reader(f))[1:]
        assert [int(r[0]) for r in history]==list(range(1,EPOCHS+1))
        mode="elements" if name=="elements" else ("joint" if weight else "control")
        for r in history:
            if int(r[0]) in (1,10,20,30,40,50,60):
                print(seed,mode,*r,sep=",")
