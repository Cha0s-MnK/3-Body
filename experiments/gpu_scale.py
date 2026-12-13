"""Paired exploratory fits on clean and augmented training data."""
from pathlib import Path
import sys
import numpy as np
from audit_endpoints import Load, States, Jacobi
import orbit_frame as model
from gpu_fit import Product,Fit


if __name__=='__main__':
    rng = np.random.default_rng(42)
    a,b = rng.normal(size=(105,2011)),rng.normal(size=(2011,133))
    np.testing.assert_allclose(Product(a,b),a@b,atol=.0004,rtol=1e-5)
    a,b = a[:,:24],b[:105,:13]
    _,cpu = model.Fit(a,b,128,42)
    _,gpu = Fit(a,b,128,42)
    np.testing.assert_allclose(cpu,gpu,atol=2e-5,rtol=1e-4)
    model.Fit = Fit
    uid,batch,cohort,x,y,k,train,val,test = Load()
    _,truth,u,r = States(x,y,k)
    data = np.load(Path(sys.argv[1])/'gpu_pilot.npz')
    sel = data['keep']
    xp,kp = data['x'][sel],data['k'][sel]
    up,rp = Jacobi(data['s'][sel],xp[:,:3],kp)
    mask = val|test
    splits = [('val',val[mask]),('iid',(test&(cohort=='broad_in_domain'))[mask]),
              ('heavy',(test&(cohort!='broad_in_domain'))[mask])]
    truth = truth[mask]
    k = np.r_[k,kp]
    x = np.vstack([x,xp])
    u = np.vstack([u,up])
    r = np.vstack([r,rp])
    y = np.r_[y[:,0],data['t'][sel],][:,None]
    period = 2*np.pi/np.sqrt(1-x[:,2])
    mask = np.r_[mask,np.zeros(len(xp),bool)]
    F,B = model.Features(x,'orbit')
    print('split,train,width,seed,n,pair,valid,angle,dr,dv,dir_ok,vel_ok,loose,strict')
    for width in (1536,4096):
        for seed in (42,73,104):
            for augment in (False,True):
                tr = np.r_[train,np.full(len(xp),augment)]
                out = model.Predict(F,B,tr,mask,y,k,u,r,period,width,seed)
                for label,g in splits:
                    res = model.Score(x[mask,:3][g],truth[g],k[mask][g],(y[mask,0]/period[mask])[g],
                                      *(q[g] for q in out))
                    print(label,tr.sum(),width,seed,*[round(float(a),5) for a in res],sep=',',flush=True)
