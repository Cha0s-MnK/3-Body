"""Offline E,L projection stress test. Never authorizes a host handoff."""
import json
import sys
from pathlib import Path
import numpy as np
from train_handoff import outer, jacobi, restore, score
from engine import initial, invariants


def project(x,k,state):
    """Try the minimum-radius binary exit and retain the nonrigid velocity direction."""
    if k==3:
        return state,False
    y=jacobi(x,k,state)
    radius=np.linalg.norm(y[6:9])
    if radius<1e-10:
        return state,False
    y[6:9]*=20/radius
    s=restore(x,k,y)
    r,v=s[:,:3],s[:,3:]
    m=x[:3]
    tensor=np.eye(3)*(m@(r*r).sum(1))-r.T@(m[:,None]*r)
    if np.linalg.cond(tensor)>1e12:
        return state,False
    target=invariants(initial(x))
    actual=invariants({'s':np.c_[m,s].ravel()})
    def rigid(L):
        return np.cross(np.linalg.solve(tensor,L),r)
    spin=rigid(target[-3:])
    free=v-rigid(actual[-3:])
    budget=2*(target[0]-actual[0])+m@(v*v-spin*spin).sum(1)
    kinetic=m@(free*free).sum(1)
    if budget<=0 or kinetic<1e-18:
        return state,False
    s[:,3:]=spin+np.sqrt(budget/kinetic)*free
    return s,True


def evaluate(folder):
    data=dict(np.load(folder/'validation.npz'))
    report={}
    for p in sorted(folder.glob('pred_*.npz')):
        pred=dict(np.load(p))
        assert np.array_equal(pred['id'],data['id'])
        states,ok=zip(*(project(*args) for args in zip(data['x'],pred['k'],pred['state'])))
        angles=[]
        for x,k,true,c,s in zip(data['x'],data['k'],data['state'],pred['k'],states):
            if k==3 or c==3 or outer(k)!=outer(c):
                continue
            a,b=jacobi(x,k,true)[:3],jacobi(x,c,s)[:3]
            angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))
        scores=score(data,pred['k'],pred['dt'],np.array(states))
        report[p.stem]=dict(projected=sum(ok),same_pair=len(angles),
                            median_inner_direction_deg=float(np.median(angles)) if angles else None,
                            scores=scores)
    (folder/'projection.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
