"""Fixed random ReLU layer with a fitted ridge readout. No test-based tuning."""
from audit_endpoints import Load, States, Jacobi, Norm, Com
import numpy as np


def Unit(a):
    return a / Norm(a)[:,None]


def Features(x, mode):
    if mode == 'entry':
        return x, np.broadcast_to(np.eye(3),(len(x),3,3))
    # Eccentricity vector of the incoming osculating Kepler hyperbola.
    R = np.c_[x[:,4:6],np.zeros(len(x))]
    V = x[:,9:12]
    h = np.cross(R,V)
    E = np.cross(V,h)-Unit(R)
    p,z = Unit(E),Unit(h)
    B = np.stack((p,np.cross(z,p),z),axis=1)
    speed = np.sqrt(Norm(V)**2-2/Norm(R))
    q = Norm(h)**2/(1+Norm(E))
    return np.c_[x,speed,np.log(q),B.reshape(len(x),9)],B


def Fit(X,Y,width,seed):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(X.shape[1],width))/np.sqrt(X.shape[1])
    H = np.maximum(X@W,0)
    G = H.T@H
    G.flat[::width+1] += 0.005*len(X)
    return W,np.linalg.solve(G,H.T@Y)


def Predict(features,basis,train,mask,y,k,u,r,period,width,seed):
    X = (features-features[train].mean(0))/np.maximum(features[train].std(0),1e-8)
    target = np.c_[np.log(y[:,0]/period),
                   (np.stack((u[:,:3],u[:,3:],r[:,:3]/20,r[:,3:]),1)@
                    basis.transpose(0,2,1)).reshape(len(k),12)]
    cls = np.eye(3)[k]
    W,A = Fit(X[train],cls[train],width,seed)
    pred = (np.maximum(X[mask]@W,0)@A).argmax(1)
    out = np.empty((len(pred),13))
    for j in range(3):
        sel = train & (k==j)
        mu = target[sel].mean(0)
        W,A = Fit(X[sel],target[sel]-mu,width,seed)
        out[pred==j] = mu+np.maximum(X[mask][pred==j]@W,0)@A
    v = out[:,1:].reshape(-1,4,3)@basis[mask]
    return pred,np.exp(out[:,0]),np.c_[v[:,0],v[:,1]],np.c_[20*Unit(v[:,2]),v[:,3]]


def Score(m,truth,k,t,pred,tp,u,r):
    n = np.arange(len(t))
    f = m[n,pred]
    pos = np.empty_like(truth)
    a,b = (pred+1)%3,(pred+2)%3
    a,b = np.minimum(a,b),np.maximum(a,b)
    pos[n,pred] = (1-f[:,None])*r
    pos[n,a] = -f[:,None]*r-(m[n,b]/(1-f))[:,None]*u
    pos[n,b] = pos[n,a]+u
    du = Norm(pos[:,:,:3]-truth[:,:,:3]).max(1)
    dv = Norm(pos[:,:,3:]-truth[:,:,3:]).max(1)
    ok = pred==k
    valid = ((r[:,:3]*r[:,3:]).sum(1)>0)&(Norm(r[:,3:])**2>0.1)&(Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-f))
    dt = abs(t-tp)
    _,true_r = Jacobi(truth,m,k)
    angle = np.degrees(np.arccos(np.clip((Unit(true_r[:,:3])*Unit(r[:,:3])).sum(1),-1,1)))
    # Necessary condition from both the escaper and binary COM position errors.
    bound = np.maximum(f,1-f)*Norm(r[:,:3]-true_r[:,:3])
    strict = ok & valid & (dt<=1)&(du<=1)&(dv<=.1)
    loose = ok & valid & (dt<=2)&(du<=5)&(dv<=.5)
    assert np.all(bound[ok] <= du[ok]+1e-8)
    return [len(t),ok.sum(),valid.sum(),np.median(angle[ok]),np.median(du),np.median(dv),
            (ok & (bound<=1)).sum(),(ok & (dv<=.1)).sum(),loose.sum(),strict.sum()]


if __name__ == '__main__':
    uid,batch,cohort,x,y,k,train,val,test = Load()
    _,truth,u,r = States(x,y,k)
    period = 2*np.pi/np.sqrt(x[:,0]+x[:,1])
    print('split,frame,train,width,seed,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict')
    for mode in ('entry','orbit'):
        F,B = Features(x,mode)
        for tr in (train & (batch!='broad-v1'),train):
            for width in (128,512,1536):
                for seed in (42,73,104):
                    mask = val | test
                    outputs = Predict(F,B,tr,mask,y,k,u,r,period,width,seed)
                    for label,group in [('val',val),('iid',test&(cohort=='broad_in_domain')),('heavy',test&(cohort!='broad_in_domain'))]:
                        res = Score(x[group,:3],truth[group],k[group],y[group,0]/period[group],
                                    *(a[group[mask]] for a in outputs))
                        print(label,mode,tr.sum(),width,seed,*[round(float(a),5) for a in res],sep=',')
