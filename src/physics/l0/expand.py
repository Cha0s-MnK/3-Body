"""Start each larger nested cohort independently of earlier long reruns."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from time import sleep

import numpy as np

from early import LEVELS, ROOT, design, folder, location
import l1
from l1 import h,e


def jobs(x,level,window,tiers,key):
    for i in range(*LEVELS[level]):
        p=location(i)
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


def phase(x,level,window,tiers,workers,key):
    if not 0<window<=256:
        raise ValueError('Maximum handoff window is 256 P0')
    d=folder(level)
    done=d/f'complete_{window}_{tiers}.json'
    if done.exists():
        if json.loads(done.read_text())['key']!=key:
            raise ValueError(done)
        return
    if (d/'PAUSE').exists():
        raise SystemExit('Paused')
    todo=list(jobs(x,level,window,tiers,key))
    print(level,window,tiers,len(todo),flush=True)
    counts=Counter()
    with ThreadPoolExecutor(workers) as pool:
        for n,f in enumerate(as_completed([pool.submit(l1.process,j) for j in todo]),1):
            counts[f.result()]+=1
            if n%64==0:
                print(level,window,tiers,n,counts,flush=True)
    if counts['paused'] or counts['error'] or (d/'PAUSE').exists():
        raise SystemExit('Paused or errors, inspect checkpoints')
    e.atomic(done,dict(key=key,window=window,tiers=tiers,counts=counts))


def main(level):
    if level not in (2,3):
        raise ValueError(level)
    x=design()
    d=folder(level)
    d.mkdir(exist_ok=True)
    h.DIR=l1.DIR=d
    e.EXE=h.BIN
    key=e.digest((str(e.identity())+str(e.TIERS)+e.digest(Path(h.__file__).read_bytes())).encode())
    if h.read(location(0))['key']!=key:
        raise ValueError('L0 solver mismatch')
    with h.single_writer(d):
        if l1.data_only():
            previous=folder(level-1)/'complete_100_2.json'
        else:
            previous=ROOT/str(LEVELS[level][0])/'metrics.json'
        print('Waiting for',previous,flush=True)
        while not previous.exists():
            if (d/'PAUSE').exists():
                return
            sleep(45)
        phase(x,level,100,2,14 if level==3 else 6,key)
        for window in (100,256):
            phase(x,level,window,4,10 if level==2 else 14,key)


if __name__=='__main__':
    main(int(sys.argv[1]))
