"""Reload saved checkpoints and verify all held-out predictions and histories."""
import csv
import numpy as np
import torch
from phase_train import Network, SEEDS, EPOCHS
from phase_data import ROOT,DATA

with np.load(DATA) as d:
    x = torch.from_numpy(d["X"][-len(d["split"]):]).cuda()
    mean,std = d["mean"],d["std"]
print("seed,weight,epoch,lr,classification,state,phase,val_classification,val_state,val_phase,seconds")
for seed in SEEDS:
    for weight in (0,1):
        name = f"s{seed}_w{weight}"
        ck = torch.load(ROOT/(name+".pt"),map_location="cpu",weights_only=True)
        assert (ck["seed"],ck["weight"],ck["epochs"])==(seed,weight,EPOCHS)
        np.testing.assert_array_equal(mean,ck["mean"].numpy())
        np.testing.assert_array_equal(std,ck["std"].numpy())
        model = Network()
        model.load_state_dict(ck["model"])
        model.cuda().eval()
        with torch.no_grad(),np.load(ROOT/(name+".npz")) as out:
            for a,key in zip(model(x),("state","phase")):
                np.testing.assert_allclose(a.cpu().numpy(),out[key],atol=1e-5,rtol=1e-5)
        with (ROOT/(name+".csv")).open() as f:
            rows=list(csv.reader(f))[1:]
        assert [int(r[0]) for r in rows]==list(range(1,EPOCHS+1))
        for row in rows:
            if int(row[0]) in (1,10,20,30,40,50,60):
                print(seed,weight,*row,sep=",")
