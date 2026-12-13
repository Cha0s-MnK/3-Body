"""Six hidden layers, matched initialization, independent circular regression."""
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from phase_data import ROOT, DATA

BATCH, EPOCHS, WIDTH = 8192, 60, 384
SEEDS = (42,73,104)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(23 if i==0 else WIDTH,WIDTH) for i in range(6))
        self.state = nn.Linear(WIDTH,42)
        self.phase = nn.Linear(WIDTH,6)

    def forward(self,x):
        x = F.silu(self.layers[0](x))
        for i in (1,3):
            x = x + self.layers[i+1](F.silu(self.layers[i](x)))
        x = F.silu(self.layers[5](x))
        return self.state(x).float(),self.phase(x).float()


def losses(net,x,y,k):
    state,cs = net(x)
    idx = torch.arange(len(x),device=x.device)
    out = state[:,3:].reshape(-1,3,13)[idx,k]
    ph = cs.reshape(-1,3,2)[idx,k]
    return torch.stack((F.cross_entropy(state[:,:3],k),
                        F.smooth_l1_loss(out,y[:,:13],reduction="sum")/len(k),
                        F.mse_loss(ph,y[:,13:])))


def train(seed,weight,X,Y,K,n,v,mean,std):
    tag = f"s{seed}_w{weight}"
    dest = ROOT/(tag+".pt")
    if dest.exists():
        return
    torch.manual_seed(seed)
    net = Network().cuda()
    optim = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=True)
    weights = torch.tensor([1.,1.,float(weight)],device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed+500)
    start = time.perf_counter()
    with (ROOT/(tag+".csv")).open("w") as f:
        print("epoch,lr,classification,state,phase,val_classification,val_state,val_phase,seconds",file=f)
        for epoch in range(1,EPOCHS+1):
            lr = .001*min(epoch/4,1)*(.1+.9*(1+math.cos(math.pi*(epoch-1)/EPOCHS))/2)
            optim.param_groups[0]["lr"] = lr
            acc = torch.zeros(3,device="cuda")
            for ids in torch.randperm(n,device="cuda",generator=rng).split(BATCH):
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    vals = losses(net,X[ids],Y[ids],K[ids])
                loss = vals@weights
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
                optim.step()
                acc.add_(vals.detach(),alpha=len(ids)/n)
            with torch.no_grad():
                val = losses(net,X[v],Y[v],K[v])
                log = torch.cat((acc,val)).cpu().tolist()
                assert all(math.isfinite(a) for a in log)
                seconds = time.perf_counter()-start
                print(epoch,lr,*log,round(seconds,2),sep=",",file=f,flush=True)
                if epoch%10==0 or epoch==1:
                    print(tag,epoch,round(seconds,1),log,flush=True)
    net.eval()
    with torch.no_grad():
        state,phase = net(X[n:])
        np.savez(ROOT/(tag+".npz"),state=state.cpu().numpy(),phase=phase.cpu().numpy())
    temp = dest.with_suffix(".partial")
    torch.save(dict(model=net.state_dict(),seed=seed,weight=weight,epochs=EPOCHS,
                    mean=torch.tensor(mean),std=torch.tensor(std)),temp)
    temp.rename(dest)


if __name__=="__main__":
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(torch.__version__,torch.cuda.get_device_name(),torch.version.cuda,flush=True)
    with np.load(DATA) as d:
        # Preserve archive order and select validation by its explicit mask.
        X,Y,K = [torch.from_numpy(d[key]).cuda() for key in ("X","Y","k")]
        mean,std = d["mean"],d["std"]
        n = len(X)-len(d["split"])
        v = torch.from_numpy(n+np.flatnonzero(d["split"]==0)).cuda()
        assert n==661804 and len(v)==278
    for seed in SEEDS:
        for weight in (0,1):
            train(seed,weight,X,Y,K,n,v,mean,std)
    print("peak allocated MiB",torch.cuda.max_memory_allocated()/2**20)
