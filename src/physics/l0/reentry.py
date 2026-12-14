"""Diagnostic only. Propagate the full isolated triple after a reference exit."""
import numpy as np
from scipy.integrate import solve_ivp
from handoff import DIR, read, e


def replay(index):
    r=read(DIR/f'train_{index:03}.json')
    p=r['tracks'][-1]['current']
    assert r['status']=='exit' and 4<=p['k']<=6
    c=p['k']-4
    i,j=(c+1)%3,(c+2)%3
    a=e.matrix(p)
    m=a[:,0]

    def force(t,y):
        z=y.reshape(3,6)
        d=z[None,:,:3]-z[:,None,:3]
        acc=(d*(m[None,:]/(np.linalg.norm(d,axis=2)+np.eye(3))**3)[:,:,None]).sum(1)
        return np.column_stack((z[:,3:],acc)).ravel()

    def entry(t,y):
        x=y.reshape(3,6)[:,:3]
        return np.linalg.norm(x[c]-(m[i]*x[i]+m[j]*x[j])/(m[i]+m[j]))-5

    entry.terminal=True
    entry.direction=-1
    t=float(p['t'])
    result=[]
    for tol in [1e-11,1e-13]:
        sol=solve_ivp(force,(t,t+100*r['period']),a[:,1:].ravel(),method='DOP853',
                      events=entry,rtol=tol,atol=tol/100)
        if not sol.success:
            raise RuntimeError(sol.message)
        result.append((sol.t[-1],sol.y[:,-1],sol.status))
    print(index,t/r['period'],result[1][2],result[1][0]/r['period'],
          abs(result[0][0]-result[1][0]),max(abs(result[0][1]-result[1][1])))


if __name__=='__main__':
    for i in [12,43,122]:
        replay(i)
