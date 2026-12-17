"""Matched binary64 ablation on the same L4 inputs. No production label writes."""
import time
import numpy as np
import stream256 as s
import dd_benchmark as dd
from dd_report import reference, compare, error, pending_states, N, inv
from preview import state, compile_kernel

# Keep the same vector, stepping, event, time and output code. Round all scalar
# operations, including the initial state, to a single double.
SCALAR = """
struct D {
    double hi,lo;
    DEV D(double a=0,double ignored=0):hi(a),lo(0){}
};
DEV D operator+(D x,D y){return x.hi+y.hi;}
DEV D operator-(D x){return -x.hi;}
DEV D operator-(D x,D y){return x.hi-y.hi;}
DEV D operator*(D x,D y){return x.hi*y.hi;}
DEV D operator/(D x,D y){return x.hi/y.hi;}
DEV bool operator<(D x,D y){return x.hi<y.hi;}
DEV bool operator>(D x,D y){return x.hi>y.hi;}
DEV D root(D x){return sqrt(x.hi);}
"""


def control(x):
    text=dd.SOURCE.read_text()
    code=(text[:text.index('struct D {')]+SCALAR+text[text.index('struct V {'):]).encode()
    key=s.e.digest(code+x.tobytes()+str((dd.ETAS,dd.BUDGET)).encode())
    path=dd.ROOT/'control.npz'
    if path.exists():
        with np.load(path) as data:
            assert str(data['key'])==key
            a,elapsed=data['rows'],float(data['seconds'])
    else:
        a=np.tile(dd.initial(x),(2,1))
        a[:,18:36]=0
        a[:,42]=np.repeat(dd.ETAS,len(x))
        elapsed=0.
    kernel=None
    t=last=time.monotonic()
    while True:
        ids=np.flatnonzero((a[:,43]==-1)&(a[:,39]<a[:,41])&(a[:,44]<dd.BUDGET))
        now=time.monotonic()
        pause=(s.ROOT/'PAUSE').exists() or (dd.ROOT/'PAUSE').exists()
        if not len(ids) or pause or now-last>=30:
            assert (a[:,39]<=a[:,41]).all() and (a[:,44]<=dd.BUDGET).all()
            assert not a[:,18:36].any()
            s.save_npz(path,rows=a,key=key,seconds=elapsed+now-t)
            print(time.ctime(),"control remaining",len(ids),"seconds",round(elapsed+now-t,1),flush=True)
            last=now
            if pause: raise SystemExit('Paused')
            if not len(ids): return np.split(a,2)
        s.guard()
        if kernel is None:
            kernel=compile_kernel(code,(b'--fmad=false',))
        n=min(128,int(dd.BUDGET-a[ids,44].max()))
        for i in range(0,len(ids),8192):
            ix=ids[i:i+8192]
            a[ix]=dd.launch(kernel,a[ix],n)
            if (s.ROOT/'PAUSE').exists() or (dd.ROOT/'PAUSE').exists(): break


def main():
    s.reserve_cpu()
    s.guard()
    assert __debug__
    with np.load(s.LOCAL/'nested_v1/train.npz') as d:
        x=d['x'][16384:65536]
    assert x.shape==(N,12)
    (dd.ROOT/'control').mkdir(parents=True,exist_ok=True)
    with s.h.single_writer(dd.ROOT/'control'):
        a,b=control(x)
        ref,status,period=reference()
        valid=status=='exit'
        fields=[*range(18),39,43]
        f=b[:,fields]
        agreed=compare(a[:,fields],f)
        keep=agreed&(f[:,19]>=0)
        cap=agreed&(f[:,19]==-1)&(a[:,39]==a[:,41])&(b[:,39]==b[:,41])
        m=x[:,:3]
        before=inv(m,state(x))
        for r in (a,b):
            assert np.array_equal(m,r[:,36:39])
            z=r[:,:18].reshape(-1,3,6)
            ok=np.max(abs(inv(m,z)-before),axis=1)<=1e-8
            keep &= ok
            cap &= ok
            for i in np.flatnonzero(keep):
                if s.l1.channel(np.c_[m[i],z[i]])!=r[i,43]:
                    keep[i]=False
        passed=keep&compare(f,ref)
        ix,p=pending_states(status)
        verified=ix[cap[ix]&compare(f[ix],p)]
        wrong=valid&keep&~passed
        result=dict(kept=int(keep.sum()),verified_pending=len(verified),
            pending_pair_ok=int(cap[ix].sum()),
            cap_conflict_with_exit=int((cap&valid).sum()),
            mismatch_ids=(np.flatnonzero(wrong)+16384).tolist(),
            mismatch_long=int((wrong&(ref[:,18]>=10*period)).sum()),
            mismatch_channel=int((wrong&(ref[:,19]!=f[:,19])).sum()),
            worst_error=float(error(f[wrong],ref[wrong]).max(initial=0)),
            outside_reference=int((keep&~valid).sum()),
            failed=[int((r[:,43]==-2).sum()) for r in (a,b)],
            exhausted=[int(((r[:,43]==-1)&(r[:,39]<r[:,41])).sum()) for r in (a,b)])
        for name,mask in dict(all=valid,short=ref[:,18]<10*period,long=ref[:,18]>=10*period,
            tail=ref[:,18]>=100*period,bound=(ref[:,19]>=4)&(ref[:,19]<=6)).items():
            result[name]=int((valid&mask&passed).sum())
        if (dd.ROOT/'cost.npz').exists():
            with np.load(dd.ROOT/'cost.npz') as d:
                cost=d['cost'][:,0]
            result.update(exit_worker_hours=float(cost[passed&valid].sum()/3600),
                          cap_worker_hours=float(cost[verified].sum()/3600))
        print(result)
        s.e.atomic(dd.ROOT/'control_report.json',result)


if __name__=='__main__':
    main()
