import csv
import json
import numpy as np
from early import LOCAL


if __name__=='__main__':
    with open('experiments/handoff_gpu.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('source prefix train train_bound train_long model seed fit_group_seconds val correct bound_n bound_correct long_n long_correct strict p50_dt_rel p50_pos p50_vel'.split())
        for folder,nums in [('fp64_preview',[256,512,1024,2048,4096,8192,16384,'refined']),('early_gpu',[256,512]),('early_handoff',[1024])]:
            for n in nums:
                p=LOCAL/folder/str(n)
                if not (p/'metrics.json').exists():continue
                metrics=json.loads((p/'metrics.json').read_text())
                with np.load(p/'train.npz') as d:
                    count=len(d['id'])
                    bound=sum((d['k']>=4)&(d['k']<=6))
                    long=sum(d['dt']*np.sqrt(1-d['x'][:,2])>=20*np.pi)
                print(folder,n,count,bound,long)
                for info in json.loads((p/'timings.json').read_text()):
                    assert info['device']=='cuda'
                    for seed in [42,73,104]:
                        m=metrics[('residual_' if info['residual'] else '')+str(seed)]
                        a=m['all']
                        w.writerow(['refined' if n=='refined' else 'provisional' if folder=='fp64_preview' else 'mpfr',16384 if n=='refined' else n,count,bound,long,'residual' if info['residual'] else 'direct',seed,round(info['seconds'],4),a['n'],a['correct'],m['bound']['n'],m['bound']['correct'],m['long']['n'],m['long']['correct'],a['strict'],*a['p50_p95'][0][1:]])
