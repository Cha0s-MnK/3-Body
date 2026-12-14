"""Build an isolated low-fidelity scaling curve. Never read blind test inputs."""
import os
import numpy as np
from early import design, LOCAL, channel


def inv(m,s):
    r,v=s[:,:,:3],s[:,:,3:]
    U=sum(m[:,i]*m[:,j]/np.linalg.norm(r[:,i]-r[:,j],axis=1) for i,j in [(0,1),(1,2),(2,0)])
    return np.c_[.5*(m*(v*v).sum(2)).sum(1)-U,(v*m[:,:,None]).sum(1),
                 (np.cross(r,v)*m[:,:,None]).sum(1)]


def prepare():
    from preview import state,match
    root=LOCAL/'fp64_preview'
    d=dict(np.load(root/'provisional.npz'))
    x=d['x']
    if not np.array_equal(x,design()):
        raise ValueError('design')
    I=inv(x[:,:3],state(x))
    keep=match(d['coarse'],d['fine'])
    for k in ['coarse','fine']:
        s=d[k][:,:18].reshape(-1,3,6)
        keep &= abs(inv(x[:,:3],s)-I).max(1)<=1e-8
        for i in np.flatnonzero(keep):
            if channel(np.c_[x[i,:3],s[i]])!=d[k][i,24]:
                keep[i]=False
    f=d['fine']
    np.savez(root/'screen.npz',keep=keep)
    with np.load(LOCAL/'handoff_100p_4tiers/train.npz') as ref:
        ids=ref['id']
        b=f[ids].copy()
        b[:,:18]=ref['state'].reshape(-1,18)
        b[:,21]=ref['dt']
        b[:,24]=ref['k']
        agree=match(f[ids],b)
        print('L0 checked, kept, mismatched',len(ids),keep[ids].sum(),ids[keep[ids]&~agree])
    for n in [256,512,1024,2048,4096,8192,16384]:
        p=root/str(n)
        p.mkdir(exist_ok=True)
        ids=np.flatnonzero(keep[:n])
        print(n,len(ids),flush=True)
        np.savez(p/'train.npz',id=ids,x=x[ids],state=f[ids,:18].reshape(-1,3,6),dt=f[ids,21],
                 k=f[ids,24].astype('int64'),provisional=True)
        with np.load(LOCAL/'handoff_100p_4tiers/validation.npz') as v:
            np.savez(p/'validation.npz',**dict(v))


def train_refined():
    root=LOCAL/'fp64_preview'
    with np.load(root/'refinement.npz') as r:
        extra=r['id'][r['keep']]
        b=r['fine'][r['keep']]
    x=design()
    with np.load(root/'16384/train.npz') as d:
        ids=np.r_[d['id'],extra]
        if len(ids)!=len(np.unique(ids)):
            raise ValueError('overlapping refinement')
        order=np.argsort(ids)
        folder=root/'refined'
        folder.mkdir(exist_ok=True)
        np.savez(folder/'train.npz',id=ids[order],x=x[ids[order]],
                 k=np.r_[d['k'],b[:,24].astype('int64')][order],dt=np.r_[d['dt'],b[:,21]][order],
                 state=np.concatenate([d['state'],b[:,:18].reshape(-1,3,6)])[order],provisional=True)
    with np.load(root/'16384/validation.npz') as d:
        np.savez(folder/'validation.npz',**dict(d))
    from train_handoff import main
    os.environ['HANDOFF_DEVICE']='cuda'
    main(folder)


if __name__=='__main__':
    import sys
    if 'refined' in sys.argv:
        train_refined()
    elif 'prepare' in sys.argv:
        prepare()
    else:
        os.environ['HANDOFF_DEVICE']='cuda'
        from train_handoff import main
        for n in [256,512,1024,2048,4096,8192,16384]:
            p=LOCAL/'fp64_preview'/str(n)
            if not (p/'metrics.json').exists():
                main(p)
                print('trained provisional',n,flush=True)
