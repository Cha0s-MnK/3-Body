"""Cross-check the independent L4 CUDA pilot against immutable MPFR snapshots."""
import json
import sys
import numpy as np
import stream256 as s
from preview_train import inv

ROOT = s.LOCAL/'dd_l4'
N = 49152


def cost_table():
    """Logged worker elapsed times, including contention, not CPU cycle counts."""
    a = np.zeros((N,3))
    for j in range(N):
        i=j+16384
        r=s.h.read(s.block_dir(i//256*256)/f'train_{i}.json')
        assert r['id']==i
        a[j]=r['seconds'],len(r['tracks']),sum(t['steps'] for t in r['tracks'])
    s.save_npz(ROOT/'cost.npz',cost=a)


def reference():
    ref = np.full((N,20),np.nan)
    status = np.empty(N,dtype='U16')
    period = np.full(N,np.nan)
    for i in range(0,N,256):
        folder = s.block_dir(i+16384)
        meta = json.loads((folder/'complete.json').read_text())
        f = folder/'snapshot.npz'
        assert meta['sha256']==s.e.digest(f.read_bytes())
        with np.load(f) as d:
            assert np.array_equal(d['all_id'],np.arange(i+16384,i+16640))
            status[i:i+256] = d['status']
            ix = d['id']-16384
            ref[ix] = np.c_[d['state'].reshape(-1,18),d['dt'],d['k']]
            period[ix] = d['period']
    assert (status=='exit').sum()==43043
    return ref,status,period


def baseline():
    rows,mask=[],[]
    for i in range(16384,65536,16384):
        f=s.ROOT/'gpu'/str(i)
        with np.load(f/'tier1.npz') as d,np.load(f/'screen.npz') as k:
            assert np.array_equal(k['id'],d['id']) and np.array_equal(d['id'],np.arange(i,i+16384))
            rows.append(d['rows'][:,[*range(18),21,24]])
            mask.append(k['keep'])
    return np.vstack(rows),np.concatenate(mask)


def pending_states(status):
    """Only compare to a validated same-time MPFR endpoint, never extrapolate review."""
    path=ROOT/'pending.npz'
    ids=np.flatnonzero(status=='pending')+16384
    if path.exists():
        with np.load(path) as d:
            assert np.array_equal(d['ids'],ids)
            return ids-16384,d['ref']
    rows=[]
    for i in ids.tolist():
        r=s.h.read(s.block_dir(i//256*256)/f'train_{i}.json')
        assert r['id']==i and s.outcome(r)=='pending'
        a,b=r['tracks'][-2:]
        assert a['status']==b['status']=='window' and s.h.check(r['start'],a,b)[0]
        p=b['current']
        assert float(p['t'])==256*r['period']
        rows.append(np.r_[s.e.matrix(p)[:,1:].ravel(),float(p['t']),-1.])
    ref=np.array(rows)
    s.save_npz(path,ids=ids,ref=ref)
    return ids-16384,ref


def error(a,b):
    ds = (a[:,:18]-b[:,:18]).reshape(-1,6,3)
    return np.maximum(np.max(np.linalg.norm(ds,axis=2),axis=1),abs(a[:,18]-b[:,18]))


def compare(a,b):
    return (a[:,19]==b[:,19])&(error(a,b)<=1e-5)


def main():
    s.reserve_cpu()
    if '--cost' in sys.argv:
        cost_table()
    with np.load(ROOT/'tracks.npz') as d:
        a,b = np.split(d['rows'],2)
        seconds = float(d['seconds'])
        key = str(d['key'])
    assert a.shape==b.shape==(N,46)
    from dd_benchmark import BUDGET, SOURCE
    assert np.array_equal(a[:,36:39],b[:,36:39])
    ref,status,period=reference()
    valid=status=='exit'
    base,fp=baseline()
    coarse,fine=[r[:,[*range(18),39,43]] for r in (a,b)]
    keep=(coarse[:,19]>=0)&compare(coarse,fine)
    before=int(keep.sum())
    m=a[:,36:39]
    with np.load(s.LOCAL/'nested_v1/train.npz') as d:
        x=d['x'][16384:65536]
    assert np.array_equal(x[:,:3],m)
    assert key==s.e.digest(SOURCE.read_bytes()+SOURCE.with_name('dd_benchmark.py').read_bytes()+x.tobytes())
    active=[int(((r[:,43]==-1)&(r[:,39]<r[:,41])&(r[:,44]<BUDGET)).sum()) for r in (a,b)]
    from preview import state
    start=inv(m,state(x))
    at_cap=(coarse[:,19]==-1)&compare(coarse,fine)
    for r in (a,b):
        assert (r[:,39]<=r[:,41]).all()
        z=r[:,:18].reshape(-1,3,6)
        conserved=np.max(abs(inv(m,z)-start),axis=1)<=1e-8
        keep &= conserved
        at_cap &= conserved & (r[:,39]==r[:,41])
        for i in np.flatnonzero(keep):
            if s.l1.channel(np.c_[m[i],z[i]])!=r[i,43]:
                keep[i]=False
    good=keep&compare(fine,ref)
    wrong=keep&valid&~good
    old=fp&compare(base,ref)
    result=dict(key=key,seconds=seconds,active=active,complete=not any(active),
                paired=before,kept=int(keep.sum()),
                failures=[int((r[:,43]==-2).sum()) for r in (a,b)],
                no_event=[int(((r[:,43]==-1)&(r[:,39]>=r[:,41])).sum()) for r in (a,b)],
                unfinished_or_budget=[int(((r[:,43]==-1)&(r[:,39]<r[:,41])).sum()) for r in (a,b)],
                outside_reference={k:int((keep&(status==k)).sum()) for k in ['boundary','review','pending']},
                mismatch_ids=(np.flatnonzero(keep&valid&~good)+16384).tolist(),groups={})
    result.update(mismatch_long=int((wrong&(ref[:,18]>=10*period)).sum()),
                  mismatch_channel=int((wrong&(ref[:,19]!=fine[:,19])).sum()),
                  worst_error=float(error(fine[wrong],ref[wrong]).max(initial=0)))
    ix,mp=pending_states(status)
    verified=ix[at_cap[ix]&compare(fine[ix],mp)]
    result['cap_audit']=dict(mpfr_pending=len(ix),dd_both_at_cap=int(((a[ix,39]==a[ix,41])&
        (b[ix,39]==b[ix,41])&(a[ix,43]==-1)&(b[ix,43]==-1)).sum()),
        dd_pair_ok=int(at_cap[ix].sum()),verified=len(verified),
        conflict_with_exit=int((at_cap&valid).sum()),unverified_review=int((at_cap&(status=='review')).sum()))
    cost=None
    if (ROOT/'cost.npz').exists():
        with np.load(ROOT/'cost.npz') as d:
            cost=d['cost'][:,0]
        assert len(cost)==N and np.all(cost>=0)
        result['cap_audit']['verified_worker_hours']=float(cost[verified].sum()/3600)
        result['worker_hours']={name:float(cost[mask].sum()/3600) for name,mask in
             [('total',np.ones(N,bool)),('valid',valid),('fp64_agree',old&valid),
              ('dd_agree',good&valid),('extra_over_fp64',good&~old&valid),
              ('pending',status=='pending'),('review',status=='review')]}
    for name,group in dict(all=valid,short=ref[:,18]<10*period,long=ref[:,18]>=10*period,
                           tail=ref[:,18]>=100*period,bound=(ref[:,19]>=4)&(ref[:,19]<=6),
                           close=b[:,45]<.01).items():
        ix=valid&group
        result['groups'][name]=dict(reference=int(ix.sum()),fp64=int((ix&old).sum()),
            dd=int((ix&good).sum()),dd_mismatch=int((ix&keep&~good).sum()),
            gained=int((ix&good&~old).sum()),lost=int((ix&old&~good).sum()))
        if cost is not None:
            result['groups'][name].update(worker_hours=float(cost[ix].sum()/3600),
                dd_worker_hours=float(cost[ix&good].sum()/3600))
    print(json.dumps(result,indent=2))
    s.e.atomic(ROOT/'report.json',result)


if __name__=='__main__':
    main()
