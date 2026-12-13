"""Brutus endpoint audit. Run from the directory holding the four data ZIPs."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

Bundles = ['4000', 'deep-short-pilot', 'stage-a', 'broad-v1']
Pairs = np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0]])


def Load(legacy=False):
    rows, ids, inputs, families = [], set(), set(), {}
    for batch in Bundles:
        stem = 'brutus-' + batch
        path = Path(stem + '.zip')
        with ZipFile(path) as z:
            assert z.testzip() is None
            if stem + '/checksums.sha256' in z.namelist():
                for line in z.read(stem + '/checksums.sha256').decode().splitlines():
                    digest, name = line.split(maxsplit=1)
                    assert hashlib.sha256(z.read(stem + '/' + name)).hexdigest() == digest
            def member(name):
                return next(k for k in z.namelist() if k.endswith('/' + name))
            suffix = '_all' if batch == '4000' else ''
            audit = {json.loads(s)['trajectory_id'] for s in z.open(member('audit'+suffix+'.jsonl'))}
            assert not ids.intersection(audit)
            ids.update(audit)
            before = len(rows)
            for line in z.open(member('accepted'+suffix+'.jsonl')):
                d = json.loads(line)
                uid = d['trajectory_id']
                assert uid in audit
                key = tuple(d['x12'])
                assert key not in inputs
                inputs.add(key)
                role = d['split'].split('_')[0]
                family = d.get('family_id') or uid
                assert families.setdefault(family, role) == role
                rows.append((uid, batch, role, d['cohort'], d['x12'], d['y13'], d['binary']))
            print(stem, len(audit), len(rows)-before, hashlib.sha256(path.read_bytes()).hexdigest())
            if batch == 'broad-v1':
                view = set(z.read(member('size_only_train.txt')).decode().splitlines())
                assert view == {r[0] for r in rows if r[1]==batch and r[2]=='train' and r[3]=='broad_in_domain'}
    assert len(ids)==10000 and len(rows)==8052
    uid, batch, role, cohort, x, y, binary = map(np.asarray, zip(*rows))
    train = (role=='train') & (cohort!='heavy_incoming_new')
    val = (batch=='broad-v1') & (role=='validation')
    test = (batch=='broad-v1') & (role=='test')
    assert (train.sum(),val.sum(),test.sum()) == (5388,278,577)
    if legacy:
        test = (role=='test') & (batch!='broad-v1') & (cohort!='paired_neighbor')
        assert test.sum()==559
    return uid, batch, cohort, x, y, 6-binary.sum(1)-1, train, val, test


def Com(m, u, r):
    f = m[:,1:2]/m[:,:2].sum(1,keepdims=True)
    return np.stack((-f*u-m[:,2:3]*r, (1-f)*u-m[:,2:3]*r, (1-m[:,2:3])*r), axis=1)


def Jacobi(s, m, k):
    n = np.arange(len(k))
    i, j = (k+1)%3, (k+2)%3
    a,b = np.minimum(i,j), np.maximum(i,j)
    u = s[n,b]-s[n,a]
    return u, s[n,k]-s[n,a]-u*(m[n,b]/(1-m[n,k]))[:,None]


def Norm(x):
    return np.linalg.norm(x,axis=-1)


def States(x, y, k):
    m = x[:,:3]
    zero = np.zeros_like(x[:,3:4])
    initial = Com(m, np.hstack((x[:,3:4],zero,zero,x[:,6:9])),
                  np.hstack((x[:,4:6],zero,x[:,9:12])))
    final = Com(m, np.c_[y[:,1:4],y[:,7:10]], np.c_[y[:,4:7],y[:,10:13]])
    u,r = Jacobi(final,m,k)
    assert np.max(abs(Norm(r[:,:3])-20)) < 1e-5
    assert np.all((r[:,:3]*r[:,3:]).sum(1)>0)
    assert np.all(Norm(r[:,3:])**2 > 2/Norm(r[:,:3]))
    assert np.all(Norm(u[:,3:])**2 < 2*(1-m[np.arange(len(k)),k])/Norm(u[:,:3]))
    return initial,final,u,r


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    initial,final,u,r = States(x,y,k)
    print('accepted',len(uid),'training',train.sum(),'validation',val.sum(),'test',test.sum())
