"""GPU-first three-body queue. L4 validation is isolated from production."""
import mp_guard as g
g.restrict()
from pathlib import Path
from collections import Counter
import json, time, sys
from contextlib import ExitStack
import numpy as np
import mp_run as m
from mp_run import s
from preview_train import inv
from preview import state
from dd_report import compare, reference, pending_states

ROOT=g.ROOT
B=s.FIRST
GATE=ROOT/'validated.json'
EXIT='CONVERGED'
CAP='TIME_LIMITED'
WAIT='PRECISION_PENDING'
CPU='CPU_FALLBACK'

def log(event,**fields):
    print(time.ctime(),event,fields,flush=True)

def archived(start,x):
    """A previous double precision result is one lower-order comparison only."""
    folder=s.ROOT/'gpu'/str(start)
    done=folder/'complete.json'
    if not done.exists():return None
    meta=json.loads(done.read_text())
    assert meta['start']==start and meta['n']==len(x) and meta['cap']==256
    assert meta['input_hash']==s.e.digest(x.tobytes())
    ids=np.arange(start,start+len(x))
    with np.load(folder/'screen.npz') as d:
        assert np.array_equal(d['id'],ids)
        keep=d['keep'].copy()
        assert keep.sum()==meta['keep']
    tracks=[]
    end=256*(2*np.pi/np.sqrt(1-x[:,2]))
    for j in (0,1):
        with np.load(folder/f'tier{j}.npz') as d:
            assert np.array_equal(d['id'],ids)
            r=d['rows']
        assert np.array_equal(x[:,:3],r[:,18:21]) and (r[:,21]<=end).all()
        assert np.array_equal(r[:,22],end) and (r[:,25]<=(262144<<j)).all()
        z=r[:,[*range(18),21,24]].copy()
        z[(z[:,19]==-1)&(z[:,18]==end),19]=-3
        tracks.append(z)
    a,b=tracks
    keep |= (a[:,19]==-3)&compare(a,b)&conserved(x,a)
    b[~keep,19]=-2
    return b

def conserved(x,p):
    m0=x[:,:3]
    with np.errstate(all='ignore'):
        return (np.max(abs(inv(m0,p[:,:18].reshape(-1,3,6))-inv(m0,state(x))),axis=1)<=1e-8)

def allowed(x,p):
    end=256*(2*np.pi/np.sqrt(1-x[:,2]))
    k=p[:,19]
    valid=(p[:,18]>0)&(p[:,18]<=end)&np.isfinite(p).all(1)&conserved(x,p)
    valid &= ((k==-3)&(p[:,18]==end)) | ((k>=0)&(k<=9)&(k==np.floor(k)))
    return valid

def decisions(x,low,high):
    passed=allowed(x,low)&allowed(x,high)&compare(low,high)
    for i in np.flatnonzero(passed):
        # Recheck the state actually exported, including time-limited endpoints.
        k=s.l1.channel(np.c_[x[i,:3],high[i,:18].reshape(3,6)])
        if k!=(-1 if high[i,19]==-3 else high[i,19]):passed[i]=False
    return passed

def project(rows):
    return rows[:,[*range(18),75,81]]

def counts(labels):
    return dict(Counter(labels.tolist()))

def stage(folder,t,ids,x,gov,validation=False):
    path=ROOT/'L4_G1.npz' if validation and t==1 else folder/f'G{t}.npz'
    if t==0:
        base=[]
        for j in range(0,len(x),B):
            a=archived(int(ids[j]),x[j:j+B])
            if a is None:
                a=project(m.integrate(gov,folder/f'fresh{j}.npz',ids[j:j+B],x[j:j+B],0))
            base.append(a)
        return np.vstack(base)
    return project(m.integrate(gov,path,ids,x,t))

def assess(ids,labels,points,tier):
    ref,status,period=reference()
    assert np.array_equal(ids,np.arange(16384,65536))
    ix,r=pending_states(status)
    ref[ix]=r
    ref[ix,19]=-3
    valid=(status=='exit')|(status=='pending')
    accepted=np.isin(labels,[EXIT,CAP])
    ok=accepted&valid&compare(points,ref)
    wrong=ids[accepted&valid&~ok].tolist()
    with np.load(s.LOCAL/'dd_l4/cost.npz') as d:cost=d['cost'][:,0]
    metrics=dict(tier=tier,counts=counts(labels),wrong=wrong,
                 no_reference=int((accepted&~valid).sum()),
                 verified_hours=float(cost[ok].sum()/3600),total_hours=float(cost.sum()/3600))
    for name,mask in dict(exit=status=='exit',long=ref[:,18]>=10*period,tail=ref[:,18]>=100*period,
                          bound=(ref[:,19]>=4)&(ref[:,19]<=6),cap=status=='pending').items():
        metrics[name]=int((ok&mask).sum())
    log('L4 audit',**metrics)
    return metrics

def passes(folder,ids,x,gov,skip=None,validation=False):
    folder.mkdir(parents=True,exist_ok=True)
    labels=np.full(len(x),WAIT,dtype='<U20')
    pts=np.full((len(x),20),np.nan)
    level=np.full(len(x),-1,dtype='i1')
    if skip is not None:labels[skip]='ARCHIVED'
    if (labels==WAIT).any():
        low=stage(folder,0,ids,x,gov)
        for t in range(1,4):
            g.guard()
            ix=np.flatnonzero(labels==WAIT)
            if len(ix)==0: break
            log('precision',folder=folder.name,tier=t,n=len(ix))
            hi=stage(folder,t,ids[ix],x[ix],gov,validation)
            passed=decisions(x[ix],low[ix],hi)
            take=ix[passed]
            pts[take]=hi[passed]
            level[take]=t
            labels[take]=np.where(pts[take,19]==-3,CAP,EXIT)
            low[ix]=hi
            if t==3:labels[labels==WAIT]=CPU
            s.save_npz(folder/'progress.npz',id=ids,status=labels,points=pts,tier=level)
            result=assess(ids,labels,pts,t) if validation else dict(tier=t,counts=counts(labels))
            s.e.atomic(folder/'progress.json',result)
            if validation and result['wrong']:
                raise RuntimeError('False acceptance on MPFR reference; production locked')
    return labels,pts,level

def digest():
    return s.e.digest(b''.join(m.source(i) for i in range(4))+
        b''.join((m.HERE/name).read_bytes() for name in (
            'mp_pipeline.py','mp_run.py','mp_fallback.py','mp_guard.py',
            'freeze.py','engine.py','dd_report.py','preview.py','preview_train.py')))

def validate(gov):
    folder=ROOT/'validation'
    x=m.l4()
    ids=np.arange(16384,65536)
    labels,pts,tier=passes(folder,ids,x,gov,validation=True)
    assert not (labels==WAIT).any()
    res=assess(ids,labels,pts,3)
    res.update(version=digest(),finished=time.time())
    s.e.atomic(folder/'final.json',res)
    # Never auto-publish L4 experimental labels, even those missing an MPFR reference.
    if res['wrong'] or res['exit']<41256 or res['cap']<3204 or res['long']<6156:
        raise RuntimeError('Reference coverage or mismatch gate failed')
    if (labels==CPU).mean()>=.05:
        raise RuntimeError('CPU spill exceeds 5%, inspect before production')
    s.e.atomic(GATE,res)

def old_results(start,x):
    # Old stream is required to be paused. Preserve previous MPFR exits and verified windows.
    keep=np.zeros(len(x),bool)
    for i in range(0,len(x),s.BLOCK):
        folder=s.block_dir(start+i)
        if not folder.exists():continue
        for path in folder.glob('train_*.json'):
            r=s.h.read(path)
            j=r['id']-start
            assert i<=j<i+s.BLOCK and r['start']==s.e.initial(x[j])
            if s.outcome(r) in ('exit','pending'):keep[j]=True
    return keep

def inputs(start):
    import torch
    torch.set_num_threads(1)
    return s.inputs(start)

def milestone(name,**fields):
    p=ROOT/(name+'.json')
    if not p.exists():
        s.e.atomic(p,dict(time=time.time(),**fields))
        log(name,**fields)

def production(gov):
    validated=json.loads(GATE.read_text())
    assert validated['version']==digest() and not validated['wrong']
    assert json.loads((ROOT/'validation'/'final.json').read_text())==validated
    start=65536
    while True:
        g.guard()
        folder=ROOT/f'L{s.level(start)}'/str(start)
        done=folder/'complete.json'
        path=folder/'results.npz'
        if done.exists():
            meta=json.loads(done.read_text())
            assert meta['start']==start and meta['sha256']==s.e.digest(path.read_bytes()) and meta['version']==validated['version']
            if meta['counts'].get(EXIT,0)+meta['counts'].get(CAP,0):
                milestone('continuous',first_block=start,verified=meta['counts'].get(EXIT,0)+meta['counts'].get(CAP,0))
            start+=B
            continue
        x=inputs(start)
        ids=np.arange(start,start+B)
        skip=old_results(start,x)
        if not skip.all():
            gov.wait()
            assert validated['version']==digest()
            milestone('production',start=start,version=validated['version'])
        labels,pts,tier=passes(folder,ids,x,gov,skip=skip)
        assert not (labels==WAIT).any()
        ii=np.isin(labels,[EXIT,CAP])
        assert allowed(x[ii],pts[ii]).all() if ii.any() else True
        s.save_npz(path,id=ids,x=x,status=labels,points=pts,tier=tier)
        meta=dict(start=start,counts=counts(labels),version=digest(),sha256=s.e.digest(path.read_bytes()))
        s.e.atomic(done,meta)
        log('sealed',**meta)
        if ii.any():milestone('continuous',first_block=start,verified=int(ii.sum()))
        start+=B

def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    with ExitStack() as locks:
        locks.enter_context(s.h.single_writer(ROOT/'controller'))
        while True:
            g.guard()
            try:
                locks.enter_context(s.h.single_writer(ROOT))
                break
            except PermissionError:
                if '--after-g1' not in sys.argv: raise
                time.sleep(5)
        gov=g.Governor()
        try:
            for t in (0,1,2,3):m.check(gov,t,m.l4()[:32])
            if not GATE.exists(): validate(gov)
            if '--continuous' in sys.argv:production(gov)
        finally:gov.close()

if __name__=='__main__':
    (ROOT/'controller').mkdir(exist_ok=True,parents=True)
    main()
