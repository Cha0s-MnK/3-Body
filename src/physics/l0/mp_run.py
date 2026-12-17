"""Adaptive GPU passes. A saved pass alone never grants an official label."""
import mp_guard as g
g.restrict()
from decimal import Decimal as D, localcontext
from functools import lru_cache
from pathlib import Path
import time, sys
import numpy as np
import stream256 as s
from dd_benchmark import launch, compile_kernel, SOURCE
HERE=Path(__file__).parent
CONFIG={0:(1e-11,.4,.5),1:(1e-16,.32,.5),2:(1e-21,.20,.25),3:(1e-28,.095,.125)}
MAX=262144

def source(tier):
    tol,eta,cap=CONFIG[tier]
    head=f'#define LIMBS {tier+1}\n#define TOL {tol}\n#define CAP {cap}\n#define ETA {eta}\n'
    if tier==0:
        from dd_control import SCALAR
        head+="#define DEV __device__ __forceinline__\n"+SCALAR+"""
DEV D load(double*p,int n){return D(*p);}
DEV void store(double*p,int n,D v){*p=v.hi;}
"""
    elif tier==1:
        head+=SOURCE.read_text().split('struct V {')[0]+"""
DEV D load(double*p,int n){return D(p[0],p[n]);}
DEV void store(double*p,int n,D v){p[0]=v.hi;p[n]=v.lo;}
"""
    else:
        head+=(HERE/'mp_expansion.cuh').read_text()
    return (head+'\n'+(HERE/'mp_step.cu').read_text()).encode()

@lru_cache(None)
def kernel(tier):
    return compile_kernel(source(tier),(b'--fmad=false',))

def split(value,n):
    for j in range(n):
        limb=float(value)
        yield limb
        value-=D.from_float(limb)

def initial(x,tier):
    a=np.zeros((len(x),86))
    a[:,72:75]=x[:,:3]
    a[:,79]=256*(2*np.pi/np.sqrt(1-x[:,2]))
    a[:,80]=CONFIG[tier][2]
    a[:,81]=-1
    a[:,84]=np.inf
    with localcontext() as c:
        c.prec=110
        for row,v in zip(a,x):
            vals=[D(t) for i,t in enumerate(s.e.initial(v)['s']) if i%7]
            row[:18*(tier+1)]=np.array([list(split(t,tier+1)) for t in vals]).T.ravel()
    return a

def run_once(gov,k,a,n):
    begin=gov.wait()
    try: return launch(k,a,n)
    finally: gov.charge(begin)

def check(gov,tier,x):
    k=kernel(tier)
    rng=np.random.default_rng(21301)
    n=tier+1
    with localcontext() as c:
        c.prec=110
        a=np.zeros((256,86))
        for i in range(2):
            for row in a:
                z=D.from_float(rng.uniform(.5,2))+D.from_float(rng.random())*D('1e-16')+D.from_float(rng.random())*D('1e-32')+D.from_float(rng.random())*D('1e-48')
                row[i*4:i*4+n]=list(split(z,n))
        a[:64,4]=a[:64,0]
        a[64:128,4]=-a[64:128,0]
        worst=D(0)
        for row in run_once(gov,k,a,0):
            u,v,*out=[sum(D.from_float(float(t)) for t in r) for r in row[:28].reshape(7,4)]
            for actual,ref in zip(out,(u+v,u-v,u*v,u/v,u.sqrt())):
                worst=max(worst,abs(actual-ref)/max(D(1),abs(ref)))
        print('arithmetic',tier,float(worst),flush=True)
        assert worst<D(10)**(-14*n)
    a=initial(x[:32],tier)
    one=run_once(gov,k,a.copy(),8)
    two=run_once(gov,k,run_once(gov,k,a.copy(),3),5)
    np.testing.assert_array_equal(one,two)
    assert (one[:,81]==-1).all() and (one[:,75]>0).all()
    a[:,79]=1e-5
    end=run_once(gov,k,a,2)
    assert (end[:,81]==-3).all() and np.array_equal(end[:,75],a[:,79])
    print('restart and time cap passed',tier,flush=True)

def integrate(gov,path,ids,x,tier,budget=MAX):
    key=s.e.digest(source(tier)+ids.astype('<i8').tobytes()+x.tobytes())
    if path.exists():
        with np.load(path) as d:
            assert str(d['key'])==key and np.array_equal(ids,d['ids'])
            a=d['rows']
            elapsed=float(d['elapsed'])
    else:
        a=initial(x,tier)
        elapsed=0.
    assert a.shape==(len(ids),86)
    start=last=time.monotonic()
    def save():
        assert np.all(a[:,75]<=a[:,79]) and np.all(a[:,85]<=CONFIG[tier][0])
        assert np.all((a[:,81]!=-3)|(a[:,75]==a[:,79]))
        seconds=elapsed+time.monotonic()-start
        for attempt in range(7):
            try:
                s.save_npz(path,ids=ids,rows=a,key=key,elapsed=seconds)
                break
            except PermissionError:
                if attempt==6: raise
                time.sleep(.05*2**attempt)
        print(time.ctime(),path.name,'active',len(active),'exit',int((a[:,81]>=0).sum()),
              'cap',int((a[:,81]==-3).sum()),'max',int(a[:,82].max(initial=0)),
              'seconds',round(seconds,1),flush=True)
    while True:
        active=np.flatnonzero((a[:,81]==-1)&(a[:,82]<budget))
        if not len(active):
            save()
            return a
        if time.monotonic()-last>=45:
            save()
            last=time.monotonic()
        count=(4096,2048,512,256)[tier]
        steps=min((64,16,8,4)[tier],budget-int(a[active,82].max()))
        try:
            for i in range(0,len(active),count):
                ix=active[i:i+count]
                a[ix]=run_once(gov,kernel(tier),a[ix],steps)
        except (SystemExit,RuntimeError):
            active=np.flatnonzero((a[:,81]==-1)&(a[:,82]<budget))
            save()
            raise

def l4():
    with np.load(s.LOCAL/'nested_v1/train.npz') as d:
        x=d['x'][16384:65536]
    import json
    assert x.shape==(49152,12)
    for i in range(0,len(x),256):
        meta=json.loads((s.block_dir(i+16384)/'complete.json').read_text())
        assert meta['input_hash']==s.e.digest(x[i:i+256].tobytes())
    return x

if __name__=='__main__':
    gov=g.Governor()
    try:
        x=l4()
        for t in map(int,sys.argv[1:]):
            check(gov,t,x)
        if not sys.argv[1:]:
            with s.h.single_writer(g.ROOT):
                check(gov,1,x)
                integrate(gov,g.ROOT/'L4_G1.npz',np.arange(16384,65536),x,1)
    finally:
        gov.close()
