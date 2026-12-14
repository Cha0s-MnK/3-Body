"""Matched early curves, using the first two independent tracks only."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
import numpy as np
from l1 import h,e,L0,LOCAL,DIR,HERE,channel

ROOT=LOCAL/'early_handoff'
LEVELS={1:(256,1024),2:(1024,4096),3:(4096,16384)}


def folder(level):
    return DIR if level==1 else LOCAL/f'handoff_l{level}_v1'


def design():
    with np.load(LOCAL/'nested_v1/train.npz') as d:
        x=d['x'][:16384]
    with (e.ROOT/'data/manifests/nested_v1.csv').open() as f:
        hashes={int(r['n']):r['x12_rounded9_sha256'] for r in csv.DictReader(f) if r['split']=='train'}
    for n in (256,1024,4096,16384):
        if e.digest(np.rint(x[:n]*1e9).astype('<i8').tobytes())!=hashes[n]:
            raise ValueError(n)
    if len(np.unique(np.vstack((x,h.inputs('validation'))),axis=0))!=16448:
        raise ValueError('duplicate')
    return x


def location(i):
    root=L0 if i<256 else folder(1 if i<1024 else 2 if i<4096 else 3)
    return root/f'train_{i:03}.json'


def ready(n):
    # The last 5% may still be queued. Never choose the prefix by outcome.
    return location(n-1).exists() and h.read(location(int(.95*n)))['status']!='queued'


def first(r):
    a,b=r['tracks'][:2]
    if not r['audit'] or a['status']!='event' or b['status']!='event':
        return None
    p=b['current']
    if max(float(t['current']['t']) for t in (a,b))>100*r['period']+1e-10:
        return None
    if not h.check(r['start'],a,b)[0]:
        return None
    return p


def prepare(n,x):
    data=[]
    rows=[]
    for i in range(n):
        r=h.read(location(i))
        if r['id']!=i or r['split']!='train' or r['start']!=e.initial(x[i]):
            raise ValueError(i)
        p=first(r)
        rows.append([i,'resolved' if p else 'unresolved',r['status'],int(bool(r['audit']))])
        if p:
            s=e.matrix(p)
            if channel(s)!=p['k'] or float(p['t'])<=0 or not np.array_equal(s[:,0],x[i,:3]):
                raise ValueError(i)
            data.append((i,x[i],p['k'],float(p['t']),s[:,1:]))
    if sum(row[3] for row in rows)<.95*n or len(data)<.75*n:
        return False
    out=ROOT/str(n)
    out.mkdir(exist_ok=True)
    with (out/'labels.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','early_label','current_status','attempted'])
        w.writerows(rows)
    train=dict(zip(['id','x','k','dt','state'],map(np.array,zip(*data))))
    np.savez(out/'train.npz',**train)
    with np.load(LOCAL/'handoff_100p_4tiers/validation.npz') as d:
        np.savez(out/'validation.npz',**dict(d))
    if n>256:
        with np.load(ROOT/str(n//2)/'train.npz') as prev:
            idx=np.searchsorted(train['id'],prev['id'])
            if any(not np.array_equal(train[k][idx],prev[k]) for k in prev.files):
                raise ValueError('earlier labels changed')
    print(n,len(data),flush=True)
    return True


def main():
    if (LOCAL/'handoff_build/DATA_ONLY').exists():
        print('Training disabled')
        return
    x=design()
    env=os.environ.copy()
    env['PYTHONPATH']=str(LOCAL/'torchlib')+os.pathsep+env.get('PYTHONPATH','')
    for n in (256,512,1024,2048,4096,8192,16384):
        out=ROOT/str(n)
        if (out/'metrics.json').exists():
            continue
        while not (ROOT/'PAUSE').exists():
            if ready(n) and prepare(n,x):
                break
            sleep(45)
        else:
            return
        subprocess.run([sys.executable,'-B',HERE/'train_handoff.py',out],env=env,check=True)
        print('trained',n,flush=True)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    with h.single_writer(ROOT):
        main()
