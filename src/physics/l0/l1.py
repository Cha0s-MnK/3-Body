"""Append only nested training IDs 256..1023, leaving the live L0 writer alone."""
import csv
import json
from time import sleep
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import handoff as h
from handoff import e
from freeze import channel

L0=h.DIR
LOCAL=L0.parent
DIR=LOCAL/'handoff_l1_v1'
HERE=Path(__file__).resolve().parent


def design():
    with (e.ROOT/'data/manifests/nested_v1.csv').open() as f:
        row=next(r for r in csv.DictReader(f) if r['split']=='train' and int(r['n'])==1024)
    with np.load(LOCAL/'nested_v1/train.npz') as d:
        x=d['x'][:1024]
    if (x.shape!=(1024,12) or not np.isfinite(x).all() or
        e.digest(np.rint(x*1e9).astype('<i8').tobytes())!=row['x12_rounded9_sha256']
        or not np.array_equal(x[:256],h.inputs('train'))):
        raise ValueError('Unexpected L1 design or L0 prefix')
    both=np.vstack((x,h.inputs('validation')))
    if len(np.unique(both,axis=0))!=len(both):
        raise ValueError('Overlapping input IDs')
    return x


def path(i):
    return DIR/f'train_{i:03}.json'


def snapshot(dest):
    rows=[]
    for split,n in [('train',1024),('validation',64)]:
        for i in range(n):
            new=split=='train' and i>=256
            p=path(i) if new else L0/f'{split}_{i:03}.json'
            r=h.read(p)
            if r['id']!=i or r['split']!=split:
                raise ValueError(p)
            s=r['status']
            rows.append([split,i,'L1' if new else 'L0','resolved' if s=='exit' else 'unresolved',
                         s,r['horizon'],e.TIERS[len(r['tracks'])-1][0],
                         sum(t['steps'] for t in r['tracks'])])
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('split id added_at label solver_status last_window bits steps'.split())
        w.writerows(rows)
    os.replace(tmp,dest)
    return Counter((r[0],r[2],r[4]) for r in rows)


def tasks(x,key,window,tiers):
    if window>256:
        raise ValueError('Retired window')
    for i in range(256,1024):
        p=path(i)
        start=e.initial(x[i])
        if p.exists():
            r=h.read(p)
            if (r['id'],r['start'],r['key'])!=(i,start,key):
                raise ValueError(p)
            if r['status']=='exit' or (r['status']=='pending' and r['horizon']>=window):
                continue
            if r['status']=='review':
                if len(r['tracks'])>=tiers:
                    continue
                r['tracks'].append(e.fresh(start))
        else:
            r=dict(id=i,split='train',start=start,period=float(2*np.pi/np.sqrt(1-x[i,2])),
                   key=key,tracks=[e.fresh(start),e.fresh(start)],seconds=0.,audit=[],horizon=0)
        r['status']='queued'
        h.save(p,r)
        yield p,r,window,tiers


def process(job):
    p,r,_,_=job
    if (DIR/'PAUSE').exists():
        return 'paused'
    r['status']='running'
    h.save(p,r)
    try:
        return h.solve(job)
    except Exception as exc:
        saved=h.read(p)
        saved.update(status='error',last_error=repr(exc))
        h.save(p,saved)
        print(p.name,repr(exc),flush=True)
        return 'error'


def data_only():
    return (LOCAL/'handoff_build/DATA_ONLY').exists()


def train(window,x):
    base=LOCAL/f'handoff_{window}p_4tiers'
    out=LOCAL/f'handoff_l1_{window}p_4tiers'
    marker='audit.csv' if data_only() else 'metrics.json'
    if not (base/marker).exists():
        print('Awaiting matched L0 snapshot',window,flush=True)
    while not (base/marker).exists():
        if (DIR/'PAUSE').exists():
            raise SystemExit('Paused')
        sleep(60)
    out.mkdir(exist_ok=True)
    with np.load(base/'train.npz') as d:
        data={k:list(d[k]) for k in d.files}
    with np.load(base/'validation.npz') as d:
        np.savez(out/'validation.npz',**dict(d))
    if not np.array_equal(x[data['id']],data['x']):
        raise ValueError('L0 snapshot mismatch')
    with (base/'audit.csv').open() as f:
        labels=[[r['split'],int(r['id']),r['status']] for r in csv.DictReader(f)]
    for i in range(256,1024):
        r=h.read(path(i))
        labels.append(['train',i,r['status']])
        if r['status']!='exit':
            continue
        a,b=r['tracks'][-2:]
        p=b['current']
        s=e.matrix(p)
        if (not h.check(r['start'],a,b)[0] or b['status']!='event' or
            not np.array_equal(s[:,0],x[i,:3]) or channel(s)!=p['k'] or float(p['t'])<=0):
            raise ValueError(i)
        for k,v in zip(('id','x','k','dt','state'),(i,x[i],p['k'],float(p['t']),s[:,1:])):
            data[k].append(v)
    np.savez(out/'train.npz',**data)
    with (out/'labels.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','id','label','solver_status'])
        for split,i,s in labels:
            w.writerow([split,i,'resolved' if s=='exit' else 'unresolved',s])
    if data_only():
        print('data only',window,len(data['id']),flush=True)
        return
    env=os.environ.copy()
    env['PYTHONPATH']=str(LOCAL/'torchlib')+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,'-B',HERE/'train_handoff.py',out],env=env,check=True)
    print('trained',window,len(data['id']),flush=True)


def main():
    if data_only():
        raise SystemExit('Use cap256.py for L0/L1')
    h.DIR=DIR
    e.EXE=h.BIN
    x=design()
    key=e.digest((str(e.identity())+str(e.TIERS)+e.digest(Path(h.__file__).read_bytes())).encode())
    for i in range(256):
        old=h.read(L0/f'train_{i:03}.json')
        if old['key']!=key or old['start']!=e.initial(x[i]):
            raise ValueError(('L0 mismatch',i))
    for window,tiers in [(100,2),(100,4),(256,4)]:
        done=DIR/f'complete_{window}_{tiers}.json'
        if (DIR/'PAUSE').exists():
            raise SystemExit('Paused')
        if done.exists() and json.loads(done.read_text())['key']!=key:
            raise ValueError(done)
        if not done.exists():
            jobs=list(tasks(x,key,window,tiers))
            print(window,tiers,len(jobs),snapshot(DIR/'live.csv'),flush=True)
            counts=Counter()
            with ThreadPoolExecutor(8 if data_only() else 6) as pool:
                for n,f in enumerate(as_completed([pool.submit(process,j) for j in jobs]),1):
                    counts[f.result()]+=1
                    if n%32==0 and not counts['paused']:
                        print(n,snapshot(DIR/'live.csv'),flush=True)
            print('finished',window,tiers,snapshot(DIR/'live.csv'),flush=True)
            if counts['paused'] or counts['error'] or (DIR/'PAUSE').exists():
                raise SystemExit('Paused or errors, restart after checking logs')
            e.atomic(done,dict(key=key,window=window,tiers=tiers))
        marker='labels.csv' if data_only() else 'metrics.json'
        if tiers==4 and not (LOCAL/f'handoff_l1_{window}p_4tiers'/marker).exists():
            train(window,x)


if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    with h.single_writer(DIR):
        main()
