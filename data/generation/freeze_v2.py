"""Reproduce the v2 manifest in memory. No integrations or output files."""
import hashlib
import json
import math
from zipfile import ZipFile
from collections import Counter
import numpy as np

CID = 'volume-only-v2'
SEED = 2026112904
BANDS = [(0.05, 0.2), (0.2, 0.5), (0.5, 1.5)]

# Sampling routines retained from brutus-broad-v1/stage_sampler.py.
def logdraw(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))

def rv(state, m):
    x,v = state[:, :3],state[:, 3:]
    f = m[1]/(m[0]+m[1])
    u,w = x[1]-x[0],v[1]-v[0]
    return u,x[2]-x[0]-f*u,w,v[2]-v[0]-f*w

def axes_for(u, r):
    ax = u/np.linalg.norm(u)
    w = np.cross(ax,r)
    sine = np.linalg.norm(w)/np.linalg.norm(r)
    if sine < 1.e-8:
        return None,float(sine)
    az = w/np.linalg.norm(w)
    return np.asarray([ax,np.cross(az,ax),az]),float(sine)

def generate(seed, i, band_override=None, incoming_mass_bounds=(.1,1.)):
    rng = np.random.default_rng(np.random.SeedSequence([seed,i]))
    band = i % 3 if band_override is None else band_override
    qb,q3 = logdraw(rng,.1,1.),logdraw(rng,*incoming_mass_bounds)
    m = np.array([1.,qb,q3*(1+qb)])
    m /= m.sum()
    m12 = m[0]+m[1]
    e,phase,vinf = rng.uniform([0.,0.,.1],[.8,2*math.pi,.7]).tolist()
    q = logdraw(rng,*BANDS[band])
    E = phase
    for _ in range(50):
        d = (E-e*math.sin(E)-phase)/(1-e*math.cos(E))
        E -= d
        if abs(d)<1.e-14:
            break
    else:
        raise RuntimeError("Kepler solve failed")
    f_e = math.sqrt(1-e*e)
    u = np.array([math.cos(E)-e,f_e*math.sin(E),0.])
    w = math.sqrt(m12)/(1-e*math.cos(E))*np.array([-math.sin(E),f_e*math.cos(E),0.])
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    tan = rng.normal(size=3)
    tan -= np.dot(n,tan)*n
    tan /= np.linalg.norm(tan)
    Rin = 5.
    h = math.sqrt(q*q*vinf*vinf+2*q)  # G=Mtotal=a0=1
    vt = h/Rin
    vr = -math.sqrt(vinf*vinf+2/Rin-vt*vt)
    X,V = Rin*n,vr*n+vt*tan
    r = np.array([-m[1]/m12*u,m[0]/m12*u,X])-m[2]*X
    v = np.array([-m[1]/m12*w,m[0]/m12*w,V])-m[2]*V
    initial = np.column_stack([r,v])
    u2,R2,w2,V2 = rv(initial,m)
    a_osc = -m12/(np.dot(w2,w2)-2*m12/np.linalg.norm(u2))
    np.testing.assert_allclose(np.linalg.norm(R2),5,atol=1.e-13,rtol=0)
    np.testing.assert_allclose(a_osc,1,atol=1.e-13,rtol=0)
    np.testing.assert_allclose(m@initial,np.zeros(6),atol=1.e-14,rtol=0)
    assert np.dot(R2,V2)<0
    axes,sine = axes_for(u2,R2)
    x = None
    if axes is not None:
        ur,rr = axes@u2,axes@R2
        assert rr[1]>0 and abs(rr[2])<1.e-13 and np.linalg.det(axes)>1-1.e-13
        x = np.r_[m,ur[:1],rr[:2],axes@w2,axes@V2].tolist()
    return {"trajectory_id":f"{seed}-{i:06}","seed":seed,"index":i,"q_bin":band,
            "sampling":{"m2_m1":qb,"m3_m12":q3,"e":e,"mean_anomaly":phase,
                        "v_infinity":vinf,"q_proxy":q,"R_entry_hat":5.},
            "masses_hat":m.tolist(),"initial_com_hat":initial.tolist(),
            "frame_rows":None if axes is None else axes.tolist(),
            "frame_sine":sine,"x12":x,"P0_hat":2*math.pi/math.sqrt(m12)}


def Digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def Key(d):
    x = np.array(d['x12'])
    assert x.shape==(12,) and np.isfinite(x).all()
    return tuple(np.round(x,12))


def History():
    states,ids,seeds = set(),set(),set()
    for batch,names in [('4000',['runs/original/base','runs/added/base']),
                        ('deep-short-pilot',['trial_deep/raw']),('stage-a',['initials']),
                        ('broad-v1',['initials_frozen'])]:
        root = 'brutus-'+batch
        with ZipFile(root+'.zip') as z:
            for name in names:
                for line in z.open(root+'/'+name+'.jsonl'):
                    d = json.loads(line)
                    if name=='trial_deep/raw':
                        d = d['base']
                    states.add(Key(d))
                    ids.add(d['trajectory_id'])
                    seeds.add(d['seed'])
                    if batch=='broad-v1' and d['cohort']=='broad_in_domain':
                        match = generate(d['seed'],d['index'],d['q_bin'])
                        np.testing.assert_allclose(match['x12'],d['x12'],atol=2e-13,rtol=0)
    assert len(states)==len(ids)==10000 and SEED not in seeds
    return states,ids


def Freeze():
    states,ids = History()
    rows = []
    for i in range(8000):
        d = generate(SEED,i)
        key,uid = Key(d),d['trajectory_id']
        assert key not in states and uid not in ids
        states.add(key)
        ids.add(uid)
        d.update(campaign_id=CID,cohort='broad_in_domain',family_id=uid,parent_id=None)
        rows.append(d)
    for band,(nt,nv,ntest) in enumerate([(2134,267,266),(2133,267,267),(2133,266,267)]):
        block = sorted((d for d in rows if d['q_bin']==band),
                       key=lambda d:Digest(CID+'/split/'+d['trajectory_id']))
        assert len(block)==nt+nv+ntest
        for i,d in enumerate(block):
            d['split'] = 'train' if i<nt else ('validation' if i<nt+nv else 'test')
            d['first_view'] = '-'
        for i,d in enumerate(sorted(block[:nt],key=lambda d:Digest(CID+'/nested/'+d['trajectory_id']))):
            d['first_view'] = ('Q' if i<(534,533,533)[band] else
                               'H' if i<(1067,1067,1066)[band] else 'F')
    assert Counter(d['first_view'] for d in rows)=={'Q':1600,'H':1600,'F':3200,'-':1600}
    return rows


if __name__ == '__main__':
    rows = Freeze()
    codes = ''.join(d['first_view'] if d['split']=='train' else
                    ('V' if d['split']=='validation' else 'T') for d in rows)
    print('roles',codes)
    for part in ['Q','QH','QHF','V','T','QHFVT']:
        sub = [d for code,d in zip(codes,rows) if code in part]
        ids = ''.join(d['trajectory_id']+'\n' for d in sub)
        print(part,len(sub),Digest(ids))
    print('x12_rounded_9',Digest(''.join(','.join(f'{v:.9f}' for v in d['x12'])+'\n' for d in rows)))
