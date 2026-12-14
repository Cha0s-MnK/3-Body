"""Portable, lossless binary64 table for offline model replication."""
import csv
from pathlib import Path
import sys

import numpy as np

FIELDS=['split','id','k','dt']+[f'x{i}' for i in range(12)]+[
    f'{c}{i}' for i in range(3) for c in ('x_','y_','z_','vx_','vy_','vz_')]


def export(folder,path):
    with path.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(FIELDS)
        for split in ('train','validation'):
            with np.load(folder/f'{split}.npz') as d:
                for i,k,t,x,y in zip(*(d[key] for key in ('id','k','dt','x','state')),strict=True):
                    w.writerow([split,i,k,t,*x,*y.ravel()])


def restore(path,folder):
    folder.mkdir(exist_ok=False)
    with path.open() as f:
        rows=csv.reader(f)
        if next(rows)!=FIELDS:
            raise ValueError(path)
        data=list(rows)
    for split in ('train','validation'):
        a=np.array([r[1:] for r in data if r[0]==split],dtype=float)
        if a.shape[1]!=33 or not np.isfinite(a).all() or len(set(a[:,0]))!=len(a):
            raise ValueError(split)
        np.savez(folder/f'{split}.npz',id=a[:,0].astype('int64'),k=a[:,1].astype('int64'),
                 dt=a[:,2],x=a[:,3:15],state=a[:,15:].reshape(-1,3,6))


if __name__=='__main__':
    op,source,target=sys.argv[1:]
    {'export':export,'restore':restore}[op](Path(source),Path(target))
