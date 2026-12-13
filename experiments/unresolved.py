"""Apply the frozen conservative rule to all 720 Broad test entries."""
import json
from zipfile import ZipFile
import numpy as np
from audit_endpoints import Load, States, Com
from kepler_tail import Errors
from bounded_gate import Advance, Check, Candidates, FitLive, PredictLive, Threshold
from budget_rk import Energy


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    initial,truth,_,_ = States(x,y,k)
    with ZipFile('brutus-broad-v1.zip') as z:
        def rows(name):
            return [json.loads(l) for l in z.open('brutus-broad-v1/'+name+'.jsonl')]
        status = {d['trajectory_id']:d['label_status'] for d in rows('audit')}
        data = [d for d in rows('initials_frozen') if d['split']=='test']
    labels = np.array([status[d['trajectory_id']] for d in data])
    X0 = np.array([d['x12'] for d in data])
    m = X0[:,:3]
    zeros = np.zeros((len(data),1))
    start = Com(m,np.c_[X0[:,3:4],zeros,zeros,X0[:,6:9]],np.c_[X0[:,4:6],zeros,X0[:,9:12]])
    index = {d['trajectory_id']:j for j,d in enumerate(data)}
    ref = np.array([index[i] for i in uid[test]])
    assert len(index)==720 and np.array_equal(initial[test],start[ref])
    print('eta,limit,group,n,exits,steps,exits_with_high_drift,median_time_P0,overlap,consistent')
    previous = {}
    for eta,limit in [(.15,2048),(.10,4096),(.05,8192),(.025,16384)]:
        for status in ['window_unconfirmed','precision_disagreement']:
            sel = labels==status
            state,v = start[sel],m[sel]
            s,t,b,c = Advance(state,v,eta,limit,False)
            ok = Check(s,t,b,v)
            drift = abs(Energy(s,v)-Energy(state,v))
            period = 2*np.pi/np.sqrt(1-v[:,2])
            overlap = agree = ''
            if status in previous:
                old,old_t,old_b,old_ok = previous[status]
                shared = ok & old_ok
                overlap = shared.sum()
                agree = (shared&(old_b==b)&(abs(old_t-t)<=period)&
                         (np.linalg.norm(old[:,:,:3]-s[:,:,:3],axis=2).max(1)<=1)&
                         (np.linalg.norm(old[:,:,3:]-s[:,:,3:],axis=2).max(1)<=.1)).sum()
            previous[status] = s,t,b,ok
            print(eta,limit,status,len(s),ok.sum(),c.sum(),(ok&(drift>1e-5)).sum(),
                  round(np.median((t/period)[ok]),5) if ok.any() else '',overlap,agree,sep=',',flush=True)
