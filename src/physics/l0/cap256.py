"""Migrate live L0/L1 to the 256-P0 budget, preserving historical records."""
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import shutil
import numpy as np
import l1
from l1 import e,h,LOCAL,L0,DIR,channel

CAP=256
OUT=LOCAL/'handoff_256p'
ARCHIVE=OUT/'before_cap'


def disposition(r):
    # An old sample past the budget is not a synchronized checkpoint at 256.
    if any(float(t['current']['t'])>CAP*r['period'] for t in r['tracks'][-2:]):
        return 'outside_budget' if r['status'] in ('exit','outside_budget') else 'budget_limited'
    if r['status']=='exit' or (r['status']=='review' and len(r['tracks'])==4):
        return r['status']
    if r['status']=='pending' and r['horizon']==CAP:
        return 'pending'
    return 'advance'


def save_before(p):
    dst=ARCHIVE/p.name
    if not dst.exists():
        tmp=dst.with_suffix('.tmp')
        shutil.copyfile(p,tmp)
        h.read(tmp)
        tmp.replace(dst)


def migrate(folder,split,ids,x,key):
    h.DIR=folder
    jobs=[]
    for i in ids:
        p=folder/f'{split}_{i:03}.json'
        r=h.read(p)
        if r['id']!=i or r['key']!=key or r['start']!=e.initial(x[i]):
            raise ValueError(p)
        status=disposition(r)
        if status==r['status']:
            continue
        save_before(p)
        if status!='advance':
            r.update(previous_status=r['status'],status=status)
            h.save(p,r)
            continue
        if r['status']=='review':
            r['tracks'].append(e.fresh(r['start']))
        r['status']='running'
        h.save(p,r)
        jobs.append((p,r,CAP,4))
    with ThreadPoolExecutor(5) as pool:
        print(split,folder.name,len(jobs),Counter(pool.map(h.solve,jobs)),flush=True)
    if (folder/'PAUSE').exists():
        raise SystemExit('Paused')


def freeze(split,records):
    rows=[]
    labels=[]
    for r in records:
        if disposition(r)!=r['status']:
            raise ValueError(r['id'])
        k,dt=None,None
        if r['status']=='exit':
            a,b=r['tracks'][-2:]
            pt=b['current']
            k,dt=pt['k'],float(pt['t'])
            s=e.matrix(pt)
            if (not h.check(r['start'],a,b)[0] or channel(s)!=k or not 0<dt<=CAP*r['period']
                    or a['status']!='event' or b['status']!='event'):
                raise ValueError(r['id'])
            labels.append((r['id'],k,dt,r['period'],s[:,1:]))
        rows.append((r['id'],r['status'],r.get('previous_status',''),r['period'],CAP*r['period'],k,dt))
    with (OUT/f'{split}.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['id','status','old_status','P0','max_code_time','k','dt'])
        w.writerows(rows)
    d=dict(zip(['id','k','dt','period','state'],map(np.array,zip(*labels))))
    x=l1.design() if split=='train' else h.inputs(split)
    tmp=OUT/f'{split}.tmp.npz'
    np.savez(tmp,x=x[d['id']],**d)
    tmp.replace(OUT/f'{split}.npz')
    print(split,Counter(r[1] for r in rows),flush=True)


def main():
    if (OUT/'complete.json').exists():
        return
    e.EXE=h.BIN
    key=e.digest((str(e.identity())+str(e.TIERS)+e.digest(Path(h.__file__).read_bytes())).encode())
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for folder in (L0,DIR):
            stack.enter_context(h.single_writer(folder))
            if (folder/'PAUSE').exists():
                raise SystemExit('Paused')
        x=l1.design()
        migrate(L0,'train',range(256),x,key)
        migrate(L0,'validation',range(64),h.inputs('validation'),key)
        migrate(DIR,'train',range(256,1024),x,key)
        freeze('train',[h.read((L0 if i<256 else DIR)/f'train_{i:03}.json') for i in range(1024)])
        freeze('validation',[h.read(L0/f'validation_{i:03}.json') for i in range(64)])
        e.atomic(OUT/'complete.json',dict(key=key,limit=CAP))


if __name__=='__main__':
    main()
