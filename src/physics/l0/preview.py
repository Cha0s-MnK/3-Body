"""FP64 provisional trajectories for diagnostics only, separated from MPFR writers."""
import ctypes as c
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from early import design,LOCAL,HERE
sys.path.insert(0,str(HERE.parents[2]/'experiments'))
from cuda_driver import Call,Ptr,Buffer,Kernel


def compile_kernel(source=None, extra_flags=()):
    lib=LOCAL/'torchlib/torch/lib'
    with os.add_dll_directory(str(lib)):
        builtins=c.WinDLL(str(next(lib.glob("nvrtc-builtins64_*.dll"))))
        dll=c.WinDLL(str(next(lib.glob('nvrtc64_*_0.dll'))))
        prg=Ptr()
        if source is None:
            source=(HERE/'preview.cu').read_bytes()
        def call(fn,*args):
            rc=getattr(dll,'nvrtc'+fn)(*args)
            if rc:
                raise RuntimeError(fn,rc)
        call('CreateProgram',c.byref(prg),source,b'preview.cu',0,None,None)
        try:
            flags=(b'--gpu-architecture=compute_89',b'--std=c++17',*extra_flags)
            opts=(c.c_char_p*len(flags))(*flags)
            if dll.nvrtcCompileProgram(prg,len(flags),opts):
                size=c.c_size_t()
                call('GetProgramLogSize',prg,c.byref(size))
                log=c.create_string_buffer(size.value)
                call('GetProgramLog',prg,log)
                raise RuntimeError(log.value)
            size=c.c_size_t()
            call('GetPTXSize',prg,c.byref(size))
            ptx=c.create_string_buffer(size.value)
            call('GetPTX',prg,ptx)
        finally:
            call('DestroyProgram',c.byref(prg))
    k=Kernel.__new__(Kernel)
    k.mod=Ptr()
    k.func=Ptr()
    Call('ModuleLoadData',c.byref(k.mod),ptx)
    Call('ModuleGetFunction',c.byref(k.func),k.mod,b'go')
    return k


def state(x):
    m=x[:,:3]
    z=np.zeros(len(m))
    u=np.c_[x[:,3],z,z,x[:,6:9]]
    r=np.c_[x[:,4:6],z,x[:,9:]]
    center=-r*m[:,2,None]/m.sum(1)[:,None]
    a=center-u*(m[:,1]/m[:,:2].sum(1))[:,None]
    return np.c_[a,a+u,center+r].reshape(-1,3,6)


def integrate(k,x,eta,cap=65536):
    n=len(x)
    rows=np.zeros((n,26))
    rows[:,:18]=state(x).reshape(n,18)
    rows[:,18:21]=x[:,:3]
    rows[:,22]=200*np.pi/np.sqrt(1-x[:,2])
    rows[:,23]=eta
    rows[:,24]=-1
    ids=np.arange(n)
    for offset in range(0,cap,256):
        buf=Buffer(rows[ids])
        try:
            k(((len(ids)+63)//64,1),(64,1),buf,len(ids),min(256,cap-offset))
            rows[ids]=buf.read()
        finally:
            buf.free()
        ids=ids[(rows[ids,24]==-1)&(rows[ids,21]<rows[ids,22])]
        if not len(ids):
            break
    return rows


def match(a,b):
    err=np.linalg.norm((a[:,:18]-b[:,:18]).reshape(-1,6,3),axis=-1).max(1)
    return (a[:,24]>=0)&(a[:,24]==b[:,24])&(err<=1e-5)&(abs(a[:,21]-b[:,21])<=1e-5)


if __name__=='__main__':
    x=design()
    k=compile_kernel()
    out=LOCAL/'fp64_preview'
    out.mkdir(exist_ok=True)
    results=[]
    for eta in (.025,.0125):
        start=perf_counter()
        r=integrate(k,x,eta)
        print(eta,len(r),perf_counter()-start,(r[:,24]>=0).sum(),r[:,25].sum(),flush=True)
        results.append(r)
    ok=match(*results)
    print('pair agreement',ok.sum(),flush=True)
    np.savez(out/'provisional.npz',x=x,coarse=results[0],fine=results[1],agree=ok)
