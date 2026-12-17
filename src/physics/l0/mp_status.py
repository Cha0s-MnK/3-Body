"""Report only the new GPU-first run. Experimental references never enter production counts."""
import mp_guard as g
g.restrict()
from collections import Counter
from pathlib import Path
import json, time, csv, sys, shutil
import numpy as np
import stream256 as s

ROOT=g.ROOT
REPORT=ROOT/'last_status.json'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def telemetry(since):
    p=ROOT/'thermal.csv'
    if not p.exists():return {}
    with p.open() as f:
        data=[r for r in csv.reader(f) if len(r)==10 and float(r[0])>=since]
    if not data:return {}
    a=np.array([r[:4] for r in data],float)
    dt=float(a[-1,0]-a[0,0])
    out=dict(samples=len(a),seconds=dt,lag=time.time()-a[-1,0],max_gap=np.diff(a[:,0]).max(initial=0),
             gpu_mean=a[:,2].mean(),temperature_mean=a[:,1].mean(),temperature_max=a[:,1].max(),
             watts_mean=a[:,3].mean(),modes=dict(Counter(r[9] for r in data)))
    for j,k in enumerate(('software','hardware')):
        out[k+'_active_fraction']=sum(r[5+j]=='Active' for r in data)/len(data)
        try:
            counters=np.array([int(r[7+j]) for r in data])
            v=(int(counters[-1])-int(counters[0]))/1e6
            if (np.diff(counters)<0).any() or v>dt+2:raise ValueError()
            out[k+'_seconds']=v
            out[k+'_fraction']=v/dt if dt else None
        except ValueError:
            out[k+'_counter']='unavailable or reset'
    return out

def progress(p):
    with np.load(p) as d:
        a=d['rows']
        assert np.all(a[:,75]<=a[:,79]) and len(d['ids'])==len(a)
        return dict(total=len(a),events=int((a[:,81]>=0).sum()),cap=int((a[:,81]==-3).sum()),
                    failed=int((a[:,81]==-2).sum()),steps=int(a[:,82].sum()),
                    rejects=int(a[:,83].sum()),active=int(((a[:,81]==-1)&(a[:,82]<262144)).sum()),
                    exhausted=int(((a[:,81]==-1)&(a[:,82]>=262144)).sum()),elapsed=float(d['elapsed']))

def report():
    prev=read(REPORT) if REPORT.exists() else {}
    now=time.time()
    out=dict(time=now,local_time=time.strftime('%Y-%m-%d %H:%M:%S'),
             disk_gib=shutil.disk_usage(ROOT).free/2**30,paused=(ROOT/'PAUSE').exists(),
             markers=[k for k in ('validated','production','continuous') if (ROOT/(k+'.json')).exists()],
             thermal=telemetry(prev.get('time',0)),validation={},production={},inflight={})
    for p in [ROOT/'L4_G1.npz',*sorted((ROOT/'validation').glob('G*.npz'))]:
        if p.exists():out['validation'][p.stem]=progress(p)
    for k in ('progress','final'):
        p=ROOT/'validation'/(k+'.json')
        if p.exists():out['validation'][k]=read(p)
    for folder in ROOT.glob('L[0-9]*/*'):
        if not folder.is_dir():continue
        done=folder/'complete.json'
        if not done.exists():
            out['inflight'][folder.name]={p.stem:progress(p) for p in folder.glob('G*.npz')}
            continue
        meta=read(done)
        counts=Counter(meta['counts'])
        overlay=ROOT/'cpu'/folder.name/'complete.json'
        if overlay.exists():
            assert read(overlay)['parent']==meta['sha256']
            with np.load(overlay.parent/'overlay.npz') as d:
                assert counts['CPU_FALLBACK']==len(d['id'])
                counts['CPU_FALLBACK']=0
                counts.update(d['status'].tolist())
        out['production'].setdefault(folder.parent.name,Counter()).update(counts)
    if prev:
        out['interval_sec']=now-prev['time']
        for k,v in out['validation'].items():
            if 'steps' in v:
                old=prev.get('validation',{}).get(k,{})
                v['step_delta']=v['steps']-old.get('steps',0)
        out['previous_production']=prev.get('production',{})
    return out

if __name__=='__main__':
    result=report()
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if '--save' in sys.argv:s.e.atomic(REPORT,result)
