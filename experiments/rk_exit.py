"""Geometric sensitivity control only. Both runs integrate the binary phase."""
from pathlib import Path
import numpy as np
from rk_batch import batch,Compile
from audit_endpoints import Norm


def compact(m,k,u,r):
    mu=1-m[np.arange(len(k)),k]
    a=1/(2/Norm(u[:,:3])-Norm(u[:,3:])**2/mu)
    h=np.cross(u[:,:3],u[:,3:])
    e=Norm(np.cross(u[:,3:],h)/mu[:,None]-u[:,:3]/Norm(u[:,:3])[:,None])
    return a*(1+e)<=4


if __name__=="__main__":
    root=Path("local/law")
    x=np.load(root/"x.npy")
    kernel=Compile(per_row=True)
    for name,limit,eta in [("fine",262144,.00625),("medium",16384,.05),("coarse",16384,.1)]:
        out,steps=batch(kernel,x,limit,eta)
        np.savez(root/f"out_{name}.npz",out=out,steps=steps)
    out,steps=batch(kernel,x,262144,.00625,compact)
    np.savez(root/"out_fine_tight.npz",out=out,steps=steps)
