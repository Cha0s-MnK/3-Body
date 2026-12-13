"""Held-out error attribution for the 256-wide MLP. Oracles are diagnostics only."""
from audit_endpoints import Load, States, Norm
from orbit_frame import Features, Unit, Score
from train_mlp import Train
import numpy as np
import argparse
from geometry_errors import Header, Report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--geometry', action='store_true')
    geometry = parser.parse_args().geometry
    uid,batch,cohort,x,y,k,train,val,test = Load()
    _,truth,u,r = States(x,y,k)
    period = 2*np.pi/np.sqrt(1-x[:,2])
    F,B = Features(x,'orbit')
    target = np.c_[np.log(y[:,0]/period),
                   (np.stack((u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]),1)@B.transpose(0,2,1)).reshape(len(k),12)]
    X = ((F-F[train].mean(0))/np.maximum(F[train].std(0),1e-8)).astype('f')
    print(Header if geometry else 'seed,split,n,pair,time,outer_pos,outer_vel,inner_pos,inner_vel,all,exact_outer,exact_inner,exact_state')
    for seed in (42,73,104):
        for epoch,size,p in Train(X,target.astype('f'),k,train,256,seed):
            if epoch!=60:
                continue
            pred = p[:,:3].argmax(1)
            out = p[:,3:].reshape(-1,3,13)[np.arange(len(k)),pred]
            v = out[:,1:].reshape(-1,4,3)@B
            up,rp = np.c_[v[:,0],v[:,1]],np.c_[20*Unit(v[:,2]),v[:,3]]
            for label,g in [('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain'))]:
                sel = g&(pred==k)
                f = x[np.arange(len(k)),k]
                inner = np.where(np.eye(3)[k].astype(bool),0,x[:,:3]).max(1)/(1-f)
                outer = np.maximum(f,1-f)
                def components(factor,error):
                    return [(factor[sel]*Norm(error[sel,i:i+3])<=lim).sum() for i,lim in [(0,1),(3,.1)]]
                t = np.exp(out[:,0])
                def strict(a,b):
                    return Score(x[sel,:3],truth[sel],k[sel],y[sel,0]/period[sel],
                                 pred[sel],t[sel],a[sel],b[sel])[-1]
                if geometry:
                    Report(seed, label, g.sum(), inner[sel], outer[sel], 1-f[sel],
                           u[sel], up[sel], r[sel], rp[sel], strict(up,rp))
                    continue
                print(seed,label,g.sum(),sel.sum(),(abs(t[sel]-y[sel,0]/period[sel])<=1).sum(),
                      *components(outer,rp-r),*components(inner,up-u),
                      strict(up,rp),strict(up,r),strict(u,rp),strict(u,r),sep=',')
