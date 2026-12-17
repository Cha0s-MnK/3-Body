"""Only escalated GPU rows. Immutable GPU blocks + append-only MPFR overlays."""
import mp_guard as g
g.restrict()
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time, json, subprocess
import numpy as np
import stream256 as s

CROOT=g.ROOT/'cpu'
TIERS=[(256,'1e-32','.0625'),(384,'1e-40','.03125')]
LIMIT=1048576

def configure():
    s.e.EXE=s.h.BIN
    s.e.TIERS=TIERS.copy()
    return s.e.digest(s.h.BIN.read_bytes()+repr(TIERS).encode())

def solve(path,i,x,key,chunk=256):
    start=s.e.initial(x)
    end=float(256*(2*np.pi/np.sqrt(1-x[2])))
    if path.exists():
        r=s.h.read(path)
        assert (r['id'],r['start'],r['version'])==(i,start,key)
    else:
        r=dict(id=i,start=start,version=key,status='CPU_FALLBACK',tracks=[s.e.fresh(start) for t in TIERS])
    if r['status']!='CPU_FALLBACK':return r
    def save():
        s.retry_checkpoint(s.h.save,path,r)
    try:
        for tier,tr in enumerate(r['tracks']):
            while tr['status']=='checkpoint':
                g.guard()
                if tr['steps']>=LIMIT:
                    r['status']='UNRESOLVED'
                    save()
                    return r
                kind,n,p=s.e.chunk(tr['current'],tier,str(end),min(chunk,LIMIT-tr['steps']))
                if kind not in ('checkpoint','event','window') or not 0<float(p['t'])<=end:
                    raise ValueError('invalid endpoint')
                tr.update(status=kind,steps=tr['steps']+n,current=p)
                save()
                if g.gaming():
                    return r
        ok,err,drift=s.h.check(start,*r['tracks'])
        p=r['tracks'][-1]['current']
        k=s.l1.channel(s.e.matrix(p))
        label='UNRESOLVED'
        if ok and r['tracks'][-1]['status']=='event' and p['k']==k and k>=0:
            label='CONVERGED'
        if ok and k==-1 and all(t['status']=='window' and float(t['current']['t'])==end for t in r['tracks']):
            label='TIME_LIMITED'
        r.update(status=label,err=err,drift=drift)
    except (ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
        r.update(status='NUMERICAL_ERROR',reason=str(exc))
    save()
    return r

def process(folder,key):
    f=folder/'results.npz'
    meta=json.loads((folder/'complete.json').read_text())
    assert s.e.digest(f.read_bytes())==meta['sha256']
    with np.load(f) as d:
        ix=d['status']=='CPU_FALLBACK'
        ids=d['id'][ix]
        x=d['x'][ix]
    dest=CROOT/folder.name
    dest.mkdir(exist_ok=True)
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for j in range(0,len(ids),4):
            g.guard()
            if g.gaming():return
            tasks=[pool.submit(solve,dest/f'{i}.json',int(i),v,key) for i,v in zip(ids[j:j+4],x[j:j+4])]
            for t in tasks:
                r=t.result()
                if r['status']=='CPU_FALLBACK':return
                p=r['tracks'][-1]['current']
                if r['status'] in ('CONVERGED','TIME_LIMITED'):
                    point=np.r_[s.e.matrix(p)[:,1:].ravel(),float(p['t']),p['k'] if r['status']=='CONVERGED' else -3]
                else: point=np.full(20,np.nan)
                rows.append((r['status'],point))
    out=dest/'overlay.npz'
    s.save_npz(out,id=ids,status=np.array([r[0] for r in rows],dtype='U20'),
               points=np.array([r[1] for r in rows]).reshape(-1,20))
    s.e.atomic(dest/'complete.json',dict(parent=meta['sha256'],sha256=s.e.digest(out.read_bytes()),version=key))

def main():
    CROOT.mkdir(parents=True,exist_ok=True)
    with s.h.single_writer(CROOT):
        key=configure()
        while True:
            g.guard()
            for p in sorted(g.ROOT.glob('L*/*/complete.json'),key=lambda p:int(p.parent.name)):
                if (CROOT/p.parent.name/'complete.json').exists():continue
                if g.gaming(): break
                print(time.ctime(),'fallback',p.parent.name,flush=True)
                process(p.parent,key)
            time.sleep(10)

if __name__=='__main__':main()
