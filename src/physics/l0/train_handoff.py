"""Offline phase-resolving baseline. No host writes."""
import json
import os
from time import perf_counter
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from freeze import channel
from conic import prior
from engine import invariants,initial


def outer(k):
    return k if k<3 else 2 if k==3 else (k-4)%3


def jacobi(x,k,state):
    c=outer(k)
    i,j=(c+1)%3,(c+2)%3
    return np.r_[state[j]-state[i],state[c]-(x[i]*state[i]+x[j]*state[j])/(x[i]+x[j])]


def restore(x,k,y):
    c=outer(k)
    i,j=(c+1)%3,(c+2)%3
    s=np.empty((3,6))
    cm=-x[c]*y[6:]/sum(x[:3])
    s[i]=cm-x[j]*y[:6]/(x[i]+x[j])
    s[j]=s[i]+y[:6]
    s[c]=cm+y[6:]
    return s


def features(x):
    r=x[:,4:6]
    v=x[:,9:12]
    z=(v*v).sum(1)*2.5
    vr=(r*v[:,:2]).sum(1)/5
    h=np.cross(np.c_[r,np.zeros(len(x))],v)
    ecc=np.sqrt(np.maximum(0,1+2*(z-1)/5*(h*h).sum(1)))
    return np.c_[x,np.log(x[:,:3]),z,vr,h,(h*h).sum(1)/(1+ecc)]


def arrays(d,residual):
    y=np.array([jacobi(*args) for args in zip(d['x'],d['k'],d['state'])])
    for x,k,z,s in zip(d['x'],d['k'],y,d['state']):
        np.testing.assert_allclose(restore(x,k,z),s,atol=1e-12)
    X=features(d['x'])
    target=np.c_[np.log(d['dt']),y]
    if residual:
        base=prior(d['x'])
        X=np.c_[X,base]
        target-=base
    target[:,1:]=np.arcsinh(target[:,1:])
    return X,target,d['k']


def model(n):
    return nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,23))


def fit(d,seed,residual):
    torch.manual_seed(seed)
    x,y,k=arrays(d,residual)
    stats=[torch.tensor(a,dtype=torch.float32) for a in
           (x.mean(0),x.std(0).clip(.0001),y.mean(0),y.std(0).clip(.0001))]
    mx,sx,my,sy=stats
    X=(torch.Tensor(x)-mx)/sx
    Y=(torch.Tensor(y)-my)/sy
    K=torch.LongTensor(k)
    net=model(X.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,500)
    for _ in range(500):
        pred=net(X)
        loss=nn.functional.smooth_l1_loss(pred[:,:13],Y)+.25*nn.functional.cross_entropy(pred[:,13:],K)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    return dict(weights=net.state_dict(),stats=stats,seed=seed,residual=residual)


@torch.no_grad()
def predict(x,ck):
    mx,sx,my,sy=ck['stats']
    net=model(len(mx))
    net.load_state_dict(ck['weights'])
    X=features(x)
    if ck['residual']:
        base=prior(x)
        X=np.c_[X,base]
    raw=net((torch.Tensor(X)-mx)/sx)
    y=(raw[:,:13].double()*sy+my).numpy()
    k=raw[:,13:].argmax(1).numpy()
    y[:,1:]=np.sinh(y[:,1:])
    if ck['residual']:
        y+=base
    s=np.array([restore(a,b,c[1:]) for a,b,c in zip(x,k,y)])
    return k,np.exp(y[:,0]),s


def score(d,k,dt,s):
    err=np.linalg.norm((s-d['state']).reshape(-1,3,2,3),axis=-1).max(axis=1)
    offset=abs(dt-d['dt'])
    passed=[]
    for x,c,z in zip(d['x'],k,s):
        mat=np.c_[x[:3],z]
        drift=max(abs(invariants(initial(x))-invariants({'s':mat.ravel()})))
        passed.append(channel(mat)==c and drift<=1e-8)
    strict=(d['k']==k)&(offset<=1e-5)&(err.max(1)<=1e-5)&passed
    out={}
    for name,mask in [('all',dt>0),('bound',(d['k']>=4)&(d['k']<=6)),
                      ('long',d['dt']*np.sqrt(1-d['x'][:,2])>=20*np.pi)]:
        if not mask.any():
            continue
        out[name]=dict(n=int(mask.sum()),correct=int((k[mask]==d['k'][mask]).sum()),
                       physical=int(np.sum(np.array(passed)[mask])),strict=int(strict[mask].sum()),
                       p50_p95=np.percentile(np.c_[offset,offset/d['dt'],err][mask],[50,95],axis=0).tolist())
    return out


def main(folder):
    torch.set_num_threads(1)
    train,val=[dict(np.load(folder/f'{name}.npz')) for name in ('train','validation')]
    assert not set(map(tuple,train['x']))&set(map(tuple,val['x']))
    metrics={}
    from cuda_train import ensemble
    seeds=[42,73,104]
    timings=[]
    device=os.environ.get('HANDOFF_DEVICE','auto')
    if device not in ('cpu','cuda','auto'):
        raise ValueError(device)
    use_gpu=device=='cuda' or (device=='auto' and torch.cuda.is_available())
    for residual in (False,True):
        start=perf_counter()
        if use_gpu:
            try:
                group=ensemble(*arrays(train,residual),residual,seeds,model)
            except (RuntimeError,ArithmeticError) as exc:
                if device=='cuda':
                    raise
                print('CUDA failure, retrying on CPU',repr(exc),flush=True)
                use_gpu=False
        if not use_gpu:
            group=[fit(train,seed,residual) for seed in seeds]
        timings.append(dict(residual=residual,device='cuda' if use_gpu else 'cpu',
                            seconds=perf_counter()-start,n=len(train['id'])))
        for seed,ck in zip(seeds,group,strict=True):
            name=('residual_' if residual else '')+str(seed)
            path=folder/f'model_{name}.pt'
            torch.save(ck,path)
            pred=predict(val['x'],torch.load(path,weights_only=True))
            metrics[name]=score(val,*pred)
            np.savez(folder/f'pred_{name}.npz',id=val['id'],k=pred[0],dt=pred[1],state=pred[2])
    base=prior(val['x'])
    states=np.array([restore(x,2,z[1:]) for x,z in zip(val['x'],base)])
    metrics['conic']=score(val,np.full(len(base),2),np.exp(base[:,0]),states)
    metrics['constant']=score(val,np.full(len(val['k']),np.bincount(train['k']).argmax()),
                              np.full(len(val['k']),np.median(train['dt'])),
                              np.broadcast_to(np.median(train['state'],axis=0),val['state'].shape))
    (folder/'timings.json').write_text(json.dumps(timings,indent=2))
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    print({key:d['all'] for key,d in metrics.items()})


if __name__=='__main__':
    main(Path(sys.argv[1]))
