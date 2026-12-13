"""Paired target comparison with identical output dimensions and initialization."""
import numpy as np
from audit_endpoints import Load, States, Norm
from orbit_frame import Features, Score, Unit
from train_mlp import Train
from geometry_errors import Angle


def Decode(out,B,factor):
    vec = out[:,1:13].reshape(-1,4,3)@B
    vec[:,2] = 20*Unit(vec[:,2])
    if factor:
        for j,i in enumerate((0,1,3)):
            vec[:,i] = Unit(vec[:,i])*np.exp(out[:,13+j,None])
    return np.exp(out[:,0]),np.c_[vec[:,0],vec[:,1]],np.c_[vec[:,2],vec[:,3]]


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    _,truth,u,r = States(x,y,k)
    period = 2*np.pi/np.sqrt(1-x[:,2])
    F,B = Features(x,'orbit')
    X = ((F-F[train].mean(0))/np.maximum(F[train].std(0),1e-8)).astype('f')
    print('mode,split,seed,parameters,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict,inner_angle,outer_v_angle,speed_abs,pass_ids')
    for factor in (False,True):
        vec = np.stack((u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]),1)
        scale = np.zeros((len(x),3))
        if factor:
            for j,i in enumerate((0,1,3)):
                scale[:,j] = np.log(Norm(vec[:,i]))
                vec[:,i] = Unit(vec[:,i])
        target = np.c_[np.log(y[:,0]/period),(vec@B.transpose(0,2,1)).reshape(len(x),12),scale]
        for got,expected in zip(Decode(target,B,factor),(y[:,0]/period,u,r)):
            np.testing.assert_allclose(got,expected,atol=1e-5)
        for seed in (42,73,104):
            for epoch,size,p in Train(X,target.astype('f'),k,train,256,seed):
                if epoch!=60:
                    continue
                pred = p[:,:3].argmax(1)
                out = p[:,3:].reshape(-1,3,16)[np.arange(len(k)),pred]
                t,up,rp = Decode(out,B,factor)
                for label,g in [('val',val),('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain'))]:
                    res = Score(x[g,:3],truth[g],k[g],y[g,0]/period[g],pred[g],t[g],up[g],rp[g])
                    # Independent COM reconstruction for the strict pass IDs.
                    rows = np.flatnonzero(g)
                    esc = pred[g]
                    a,b = np.sort(np.stack(((esc+1)%3,(esc+2)%3)),axis=0)
                    ma,mb = x[rows,a,None],x[rows,b,None]
                    raw = np.zeros_like(truth[g])
                    j = np.arange(len(rows))
                    raw[j,a] = -mb/(ma+mb)*up[g]
                    raw[j,b] = ma/(ma+mb)*up[g]
                    raw[j,esc] = rp[g]
                    delta = raw-(raw*x[g,:3,None]).sum(1,keepdims=True)-truth[g]
                    ok = ((esc==k[g]) & (abs(t[g]-y[g,0]/period[g])<=1)
                          & (Norm(delta[:,:,:3]).max(1)<=1) & (Norm(delta[:,:,3:]).max(1)<=.1)
                          & ((rp[g,:3]*rp[g,3:]).sum(1)>0)
                          & (Norm(rp[g,3:])**2>2/Norm(rp[g,:3]))
                          & (Norm(up[g,3:])**2<2*(ma+mb).ravel()/Norm(up[g,:3])))
                    assert ok.sum()==res[-1]
                    sel = g&(pred==k)
                    extra = [Angle(up[sel,:3],u[sel,:3]),Angle(rp[sel,3:],r[sel,3:]),
                             abs(Norm(rp[sel,3:])-Norm(r[sel,3:]))]
                    print('factor' if factor else 'padded',label,seed,size,
                          *[round(float(a),5) for a in res],
                          *[round(float(np.median(a)),5) for a in extra],'|'.join(uid[rows[ok]]),sep=',',flush=True)
