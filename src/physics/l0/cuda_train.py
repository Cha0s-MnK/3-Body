"""Single GPU, independent seeds, batched FP32 MLP updates in a CUDA graph."""
import math
import torch
from torch.nn import functional as F


def ensemble(x,y,k,residual,seeds,model,steps=500):
    torch.backends.cuda.matmul.allow_tf32=False
    stats=[torch.tensor(a,dtype=torch.float32) for a in
           (x.mean(0),x.std(0).clip(.0001),y.mean(0),y.std(0).clip(.0001))]
    mx,sx,my,sy=stats
    X=((torch.Tensor(x)-mx)/sx).cuda().expand(len(seeds),-1,-1)
    Y=((torch.Tensor(y)-my)/sy).cuda().expand(len(seeds),-1,-1)
    K=torch.LongTensor(k).cuda().repeat(len(seeds))
    nets=[]
    for seed in seeds:
        torch.manual_seed(seed)
        nets.append(model(x.shape[1]).state_dict())
    p={name:torch.nn.Parameter(torch.stack([net[name] for net in nets]).cuda()) for name in nets[0]}
    lr=torch.tensor(.003,device='cuda')
    schedule=torch.tensor([.003*(1+math.cos(math.pi*i/steps))/2 for i in range(steps)],device='cuda')
    opt=torch.optim.AdamW(p.values(),lr=lr,fused=True,capturable=True)

    def update():
        opt.zero_grad(set_to_none=True)
        z=X
        for j in ('0','2','4'):
            z=torch.baddbmm(p[j+'.bias'][:,None,:],z,p[j+'.weight'].transpose(1,2))
            if j!='4':
                z=F.silu(z)
        loss=F.smooth_l1_loss(z[:,:,:13],Y)+.25*F.cross_entropy(z[:,:,13:].reshape(-1,10),K)
        (loss*len(seeds)).backward()
        opt.step()

    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(3):
            lr.copy_(schedule[i])
            update()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            update()
        for i in range(3,steps):
            lr.copy_(schedule[i])
            graph.replay()
    torch.cuda.synchronize()
    values={k:v.detach().cpu() for k,v in p.items()}
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ArithmeticError('nonfinite CUDA weights')
    return [dict(weights={k:v[i].clone() for k,v in values.items()},stats=stats,
                 seed=seed,residual=residual,device='cuda') for i,seed in enumerate(seeds)]
