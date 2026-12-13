"""One million binary-single encounters. Run from the project root on Windows."""
import time
from pathlib import Path
import numpy as np
from gpu_rk import Compile, SolveGPU
from gpu_pilot import Agree

ROOT = Path("local/million_v1")
N = 65536
SEED = 2026121307


def sample(chunk):
    rng = np.random.default_rng([SEED, chunk])
    a, b = np.exp(rng.uniform(np.log(.1), 0, (2,N)))
    m = np.column_stack([np.ones(N), a, b*(1+a)])
    m /= m.sum(1)[:,None]
    e, phase, vinf = rng.random((3,N))*np.array([[.8],[2*np.pi],[.6]])
    vinf += .1
    band = (chunk*N+np.arange(N))%3
    edges = np.log([.05,.2,.5,1.5])
    q = np.exp(rng.uniform(edges[band],edges[band+1]))
    E = phase.copy()
    for _ in range(12):
        E -= (E-e*np.sin(E)-phase)/(1-e*np.cos(E))
    assert np.max(abs(E-e*np.sin(E)-phase)) < 1e-12
    # Rotate the binary radius onto x, then choose the outer azimuth as zero.
    radius = 1-e*np.cos(E)
    w = np.sqrt(1-m[:,2])/radius
    radial = e*np.sin(E)*w
    transverse = np.sqrt(1-e*e)*w
    alpha, beta = rng.uniform(0,2*np.pi,(2,N))
    cos = rng.uniform(-1,1,N)
    sin = np.sqrt(1-cos*cos)
    normal = np.c_[cos,sin,np.zeros(N)]
    tangent = np.c_[-sin*np.cos(beta),cos*np.cos(beta),np.sin(beta)]
    vt = np.sqrt(q*q*vinf**2+2*q)/5
    v = -np.sqrt(vinf**2+.4-vt**2)[:,None]*normal + vt[:,None]*tangent
    x = np.c_[m,radius,5*cos,5*sin,radial,transverse*np.cos(alpha),transverse*np.sin(alpha),v]
    np.testing.assert_allclose((x[:,6:9]**2).sum(1),(1-m[:,2])*(2/radius-1),atol=1e-13)
    return x,q


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    kernel = Compile()
    for i in range(16):
        dest = ROOT/f"block_{i:02d}.npz"
        x,q = sample(i)
        if dest.exists():
            with np.load(dest) as f:
                np.testing.assert_array_equal(x,f["x"])
            continue
        start = time.perf_counter()
        a = SolveGPU(kernel,x,.10,4096)
        b = SolveGPU(kernel,x,.05,8192)
        keep = Agree(a,b,x,.01) & (a[4]<1e-5) & (b[4]<1e-5)
        tmp = dest.with_suffix(".partial.npz")
        np.savez(tmp,x=x,q=q,keep=keep,s=b[0],t=b[1],k=b[2],steps=b[3],drift=b[4],
                 coarse_s=a[0],coarse_t=a[1],coarse_k=a[2],coarse_steps=a[3],coarse_drift=a[4])
        tmp.rename(dest)
        print(i, keep.sum(), (b[2]>=0).sum(), round(time.perf_counter()-start,2),flush=True)

