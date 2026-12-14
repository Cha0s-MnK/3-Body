"""Freeze one complete observation window and audit labels before training."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from handoff import DIR, SIZES, inputs, read, check, e, single_writer

CHANNEL=['escape']*3+['singles']+['bound']*3+['marginal']*3


def channel(s):
    m=s[:,0]
    z=s[:,1:]
    radii=[]
    speeds=[]
    single=True
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        b=m[i]+m[j]
        x,v=(z[j]-z[i]).reshape(2,3)
        R,V=(z[k]-(m[i]*z[i]+m[j]*z[j])/b).reshape(2,3)
        d,D=np.linalg.norm(x),np.linalg.norm(R)
        u,w=v@v/2-b/d,V@V/2-m.sum()/D
        radii.append(d)
        speeds.append(x@v/d)
        single &= min(u,w)>1e-12 and R@V>0
        if u>=0 or D<20-1e-10 or R@V<=0:
            continue
        a=-b/(2*u)
        Q=a*(1+np.sqrt(max(0,1-np.linalg.norm(np.cross(x,v))**2/(b*a))))
        if D<8*Q-1e-9 or 2*m[k]/b*(Q/(D-Q))**3>1e-3+1e-12:
            continue
        lim=8*m[k]*abs(sum(m[l]/np.linalg.norm(z[k,:3]-z[l,:3]) for l in [i,j])-b/D)+1e-12
        if -u*m[i]*m[j]/b<lim-1e-14:
            continue
        E=w*m[k]*b/m.sum()
        return k if E>lim else k+4 if E < -lim else k+7
    if single and min(radii)>=20-1e-10 and min(speeds)>0 and min(speeds)**2*min(radii)>=8*m.sum()-1e-9:
        return 3
    return -1


def freeze(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for split,n in SIZES.items():
        X=inputs(split)
        data=[]
        for i,x in enumerate(X):
            r=read(DIR/f'{split}_{i:03}.json')
            assert r['id']==i and r['split']==split and r['start']==e.initial(x)
            assert r['status'] in ('exit','pending','review')
            a,b=r['tracks'][-2:]
            ok,err,drift=check(r['start'],a,b)
            assert ok==(r['status']!='review')
            p=b['current']
            k=-1
            dt=''
            if r['status']=='exit':
                k=p['k']
                dt=float(p['t'])
                state=e.matrix(p)
                assert dt>0 and a['status']==b['status']=='event'
                assert channel(state)==k and 0<=k<10,(split,i,k,channel(state))
                assert np.array_equal(state[:,0],x[:3])
                data.append((i,x,k,dt,state[:,1:]))
            rows.append([split,i,r['status'],CHANNEL[k] if k>=0 else '',k,dt,
                         dt/r['period'] if dt else '',e.TIERS[len(r['tracks'])-1][0],
                         max(err) if err else '',drift,sum(t['steps'] for t in r['tracks']),
                         r['seconds'],r['horizon']])
        print(split,Counter(CHANNEL[d[2]] for d in data),n-len(data))
        np.savez(out/f'{split}.npz',**dict(zip(['id','x','k','dt','state'],map(np.array,zip(*data)))))
    with (out/'audit.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('split id status channel k dt periods bits max_error drift steps worker_seconds window'.split())
        w.writerows(rows)


if __name__=='__main__':
    if not __debug__:
        raise ValueError('enable assertions')
    with single_writer(DIR):
        freeze(Path(sys.argv[1]))
