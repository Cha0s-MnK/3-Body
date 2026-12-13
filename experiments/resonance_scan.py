"""Label long, repeated contractions for supervised routing only."""
from pathlib import Path
import numpy as np
from gpu_rk import Compile,Buffer,Com
from phase_advance import SOURCE,ROOT

DEST=Path("local/moe")


def scan(x,t,stride):
    kernel=Compile(1e7)
    ids=np.flatnonzero(t>=10)
    count=np.zeros(len(t),int)
    z=np.zeros((len(ids),1))
    a=x[ids]
    m=a[:,:3]
    start=Com(m,np.c_[a[:,3],z,z,a[:,6:9]],np.c_[a[:,4:6],z,a[:,9:]])
    state=np.c_[start.reshape(len(ids),18),m,z,
                t[ids]*2*np.pi/np.sqrt(1-m[:,2]),z+.00625,z,z]
    high=np.zeros(len(ids),bool)
    extreme=np.full(len(ids),np.inf)
    for step in range(0,2000000,stride):
        buf=Buffer(state)
        kernel(((len(ids)+127)//128,1),(128,1),buf,len(ids),stride)
        state=buf.read()
        buf.free()
        assert np.isfinite(state).all() and not state[:,24].any()
        r=state[:,:18].reshape(-1,3,6)[:,:,:3]
        s=((r-np.roll(r,1,axis=1))**2).sum((1,2))
        extreme=np.where(high,np.maximum(extreme,s),np.minimum(extreme,s))
        rise=~high & (s>=2*extreme)
        flip=rise | (high & (2*s<=extreme))
        count[ids[rise]]+=1
        high^=flip
        extreme[flip]=s[flip]
        live=state[:,21]<state[:,22]
        ids,state,high,extreme=[v[live] for v in (ids,state,high,extreme)]
        if not len(ids):
            return count
    raise RuntimeError(len(ids))


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    d=np.load(SOURCE/"prepared.npz")
    x=np.concatenate([np.load(ROOT/f"crossings/{i:02}.npz")["x"] for i in range(18)])
    assert np.max(abs(x-(d["X"]*d["std"]+d["mean"])[:,:12]))<1e-6
    t=np.exp(d["E"][:,0].astype(float))
    n=len(t)-len(d["split"])
    t[n:]=d["t"]
    count=scan(x,t,32)
    route=np.where(count>=2,2,(d["k"]!=2).astype(int))
    print(np.bincount(route[:n]),[np.bincount(route[n:][d["split"]==i]) for i in range(3)])
    np.savez(DEST/"routes.npz",route=route,count=count)
    check=scan(x[n:],t[n:],8)
    print("evaluation disagreements",sum((check>=2)!=(count[n:]>=2)))
