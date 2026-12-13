"""Apply the frozen conservative rule to all 720 Broad test entries."""
import json
from zipfile import ZipFile
import numpy as np
from audit_endpoints import Load, States, Com
from kepler_tail import Errors
from bounded_gate import Advance, Check, Candidates, FitLive, PredictLive, Threshold
from time import perf_counter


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
    print('eta,mode,status,n,valid,early,steps,strict,median_batch_s')
    for eta,limit in [(.15,2048),(.1,4096)]:
        group = train|val
        _,_,b,_,use,end,when,X = Candidates(initial[group],x[group,:3],eta,limit)
        ok = Errors(end,when,b[use],truth[group][use],x[group,:3][use],k[group][use],y[group,0][use])[0]
        fit = train[group][use]
        model = FitLive(X[fit],ok[fit])
        cut = Threshold(model(X),ok,~fit,0)
        times = {'direct':[],'gate':[]}
        for rep in range(4):
            for mode in (['direct','gate'] if rep%2==0 else ['gate','direct']):
                tic = perf_counter()
                if mode=='direct':
                    s,t,b,c = Advance(start,m,eta,limit,False)
                    count,take = c.sum(),np.zeros(len(m),bool)
                else:
                    s,t,b,count,take = PredictLive(start,m,eta,limit,model,cut)
                valid = Check(s,t,b,m)
                times[mode].append(perf_counter()-tic)
                if rep==3:
                    success = valid[ref]&Errors(s[ref],t[ref],b[ref],truth[test],m[ref],k[test],y[test,0])[0]
                    for kind in ('accepted','window_unconfirmed','precision_disagreement','all'):
                        g = labels==kind if kind!='all' else np.ones(len(data),bool)
                        print(eta,mode,kind,g.sum(),valid[g].sum(),take[g].sum(),
                              count if kind=='all' else '',success.sum() if kind=='accepted' else '',
                              round(np.median(times[mode]),6) if kind=='all' else '',sep=',')
