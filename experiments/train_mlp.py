"""Train both hidden layers with Adam. Run with the same data as orbit_frame.py."""
from audit_endpoints import Load, States
from orbit_frame import Features, Unit, Score
import numpy as np


def Train(X,Y,k,tr,width,seed):
    rng = np.random.default_rng(seed)
    outputs = Y.shape[1]
    dims = [X.shape[1],width,width,3+3*outputs]
    params = []
    for a,b in zip(dims,dims[1:]):
        params.extend([(rng.standard_normal((a,b))*np.sqrt((.05 if b==dims[-1] else 2)/a)).astype('f'),np.zeros(b,'f')])
    M,V = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for epoch in range(60):
        order = rng.permutation(np.where(tr)[0])
        for first in range(0,len(order),256):
            idx = order[first:first+256]
            step += 1
            x = X[idx]
            w,b,v,c,h,d = params
            a = np.maximum(x@w+b,0)
            z = np.maximum(a@v+c,0)
            pred = z@h+d
            rows = np.arange(len(idx))
            label = k[idx]
            logits = pred[:,:3]
            prob = np.exp(logits-logits.max(1,keepdims=True))
            prob /= prob.sum(1,keepdims=True)
            prob[rows,label] -= 1
            residual = pred[:,3:].reshape(-1,3,outputs)[rows,label]-Y[idx]
            delta = np.zeros_like(pred)
            delta[:,:3] = prob
            delta[:,3:].reshape(-1,3,outputs)[rows,label] = np.clip(residual,-1,1)
            delta /= len(idx)
            dz = (delta@h.T)*(z>0)
            da = (dz@v.T)*(a>0)
            grads = [x.T@da,da.sum(0),a.T@dz,dz.sum(0),z.T@delta,delta.sum(0)]
            lr = .001*(1 if epoch<40 else .25)
            for p,m,s,g in zip(params,M,V,grads):
                m *= .9
                m += .1*g
                s *= .999
                s += .001*g*g
                p -= lr*np.sqrt(1-.999**step)/(1-.9**step)*m/(np.sqrt(s)+1e-8)
        if epoch in (9,29,59):
            yield epoch+1,sum(p.size for p in params),np.maximum(np.maximum(X@w+b,0)@v+c,0)@h+d


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    _,truth,u,r = States(x,y,k)
    period = 2*np.pi/np.sqrt(1-x[:,2])
    F,B = Features(x,'orbit')
    target = np.c_[np.log(y[:,0]/period),
                   (np.stack((u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]),1)@B.transpose(0,2,1)).reshape(len(k),12)]
    print('split,train,width,seed,epoch,parameters,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict')
    for tr in (train & (batch!='broad-v1'),train):
        X = ((F-F[tr].mean(0))/np.maximum(F[tr].std(0),1e-8)).astype('f')
        for width in (64,256,512):
            for seed in (42,73,104):
                for epoch,size,output in Train(X,target.astype('f'),k,tr,width,seed):
                    pred = output[:,:3].argmax(1)
                    out = output[:,3:].reshape(-1,3,13)[np.arange(len(k)),pred]
                    vec = out[:,1:].reshape(-1,4,3)@B
                    results = pred,np.exp(out[:,0]),np.c_[vec[:,0],vec[:,1]],np.c_[20*Unit(vec[:,2]),vec[:,3]]
                    for label,g in [('val',val),('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain'))]:
                        res = Score(x[g,:3],truth[g],k[g],y[g,0]/period[g],*(q[g] for q in results))
                        print(label,tr.sum(),width,seed,epoch,size,*[round(float(a),5) for a in res],sep=',',flush=True)
