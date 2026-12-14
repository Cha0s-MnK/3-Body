"""Independent Brutus reruns to the first weak outbound handoff."""
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np
import engine as e
from batch import read, save, single_writer

DIR=e.ROOT/'local/handoff_v1'
BIN=e.ROOT/'local/handoff_build'/('handoff.exe' if os.name=='nt' else 'handoff')
SIZES={'train':256,'validation':64}


def inputs(split):
    with (e.ROOT/'data/manifests/nested_v1.csv').open() as f:
        row=next(r for r in csv.DictReader(f) if r['split']==split)
    with np.load(e.ROOT/f'local/nested_v1/{split}.npz') as d:
        x=d['x'][:int(row['n'])]
    if e.digest(np.rint(x*1e9).astype('<i8').tobytes())!=row['x12_rounded9_sha256']:
        raise ValueError(split)
    return x[:SIZES[split]]


def check(start,a,b):
    if a['status']!=b['status']:
        return False,None,None
    u,v=a['current'],b['current']
    err=e.compare(u,v)
    drift=float(max(np.abs(e.invariants(p)-e.invariants(start)).max() for p in [u,v]))
    return err is not None and max(err)<=1e-5 and drift<=1e-8,err,drift


def solve(job):
    path,r,horizon,tiers=job
    begin=monotonic()
    while True:
        tracks=r['tracks']
        end=str(horizon*r['period'])
        for i in range(len(tracks)-2,len(tracks)):
            tr=tracks[i]
            if tr['status']=='window' and r['horizon']<horizon:
                tr['status']='checkpoint'
            while tr['status']=='checkpoint':
                kind,n,p=e.chunk(tr['current'],i,end,512)
                if kind not in ('checkpoint','window','event'):
                    raise ValueError(kind)
                tr.update(status=kind,current=p,steps=tr['steps']+n)
                r['seconds']+=monotonic()-begin
                begin=monotonic()
                save(path,r)
                if (DIR/'PAUSE').exists():
                    return 'paused'
        ok,err,drift=check(r['start'],*tracks[-2:])
        r['audit'].append(dict(horizon=horizon,bits=e.TIERS[len(tracks)-1][0],err=err,drift=drift))
        r['horizon']=horizon
        if ok:
            r['status']='exit' if tracks[-1]['status']=='event' else 'pending'
        elif len(tracks)>=tiers:
            r['status']='review'
        else:
            tracks.append(e.fresh(r['start']))
            save(path,r)
            continue
        save(path,r)
        return r['status']


def run(horizon,tiers):
    e.EXE=BIN
    key=e.digest((str(e.identity())+str(e.TIERS)+e.digest(Path(__file__).read_bytes())).encode())
    tasks=[]
    for split in SIZES:
        for i,x in enumerate(inputs(split)):
            path=DIR/f'{split}_{i:03}.json'
            start=e.initial(x)
            if path.exists():
                r=read(path)
                if r['key']!=key or start!=r['start']:
                    raise ValueError(path)
                if r['status']=='exit' or (r['status']=='pending' and r['horizon']>=horizon):
                    continue
                if r['status']=='review':
                    if len(r['tracks'])>=tiers:
                        continue
                    r['tracks'].append(e.fresh(start))
            else:
                r=dict(id=i,split=split,start=start,period=float(2*np.pi/np.sqrt(1-x[2])),
                       key=key,tracks=[e.fresh(start),e.fresh(start)],seconds=0.,audit=[],horizon=0)
            r['status']='running'
            save(path,r)
            tasks.append((path,r,horizon,tiers))
    with ThreadPoolExecutor(10) as pool:
        from concurrent.futures import as_completed
        counts=Counter()
        for f in as_completed([pool.submit(solve,j) for j in tasks]):
            counts[f.result()]+=1
            if sum(counts.values())%10==0:
                print(counts,flush=True)
        print('done',counts,flush=True)


if __name__=='__main__':
    import sys
    DIR.mkdir(exist_ok=True)
    with single_writer(DIR):
        run(int(sys.argv[1]),int(sys.argv[2]))
