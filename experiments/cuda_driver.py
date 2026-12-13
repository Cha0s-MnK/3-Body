"""Minimal NVIDIA driver interface for the Windows pilot. No runtime toolkit."""
import ctypes as c
import os
import numpy as np

os.environ['CUDA_CACHE_DISABLE']='1'
dll = c.WinDLL('nvcuda.dll')
Ptr = c.c_void_p


def Call(name,*args):
    err = getattr(dll,'cu'+name)(*args)
    if err:
        desc = c.c_char_p()
        dll.cuGetErrorString(err,c.byref(desc))
        raise RuntimeError(name,err,desc.value)


Call('Init',0)
ctx = Ptr()
Call('DevicePrimaryCtxRetain',c.byref(ctx),0)
Call('CtxSetCurrent',ctx)


class Buffer:
    def __init__(self,a):
        self.ptr = Ptr()
        self.array = np.ascontiguousarray(a)
        self.size = c.c_size_t(self.array.nbytes)
        Call('MemAlloc_v2',c.byref(self.ptr),self.size)
        Call('MemcpyHtoD_v2',self.ptr,Ptr(self.array.ctypes.data),self.size)

    def read(self):
        Call('MemcpyDtoH_v2',Ptr(self.array.ctypes.data),self.ptr,self.size)
        return self.array

    def free(self):
        Call('MemFree_v2',self.ptr)


class Kernel:
    def __init__(self,body,params):
        mod = Ptr()
        src = '.version 8.0\n.target sm_80\n.address_size 64\n.visible .entry go('+params+') {\n'+body+'\nret;\n}\n'
        log = c.create_string_buffer(4096)
        try:
            Call('ModuleLoadDataEx',c.byref(mod),src.encode(),2,(c.c_int*2)(5,6),
                 (Ptr*2)(c.addressof(log),4096))
        except RuntimeError:
            print(log.value)
            raise
        self.func = Ptr()
        Call('ModuleGetFunction',c.byref(self.func),mod,b'go')

    def __call__(self,grid,block,*args):
        a = [v.ptr if isinstance(v,Buffer) else c.c_int(v) for v in args]
        params = (Ptr*len(a))(*map(c.addressof,a))
        Call('LaunchKernel',self.func,*grid,1,*block,1,0,None,params,None)
        Call('CtxSynchronize')
