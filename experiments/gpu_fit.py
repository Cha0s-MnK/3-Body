"""FP32 GPU products, bounded inner dimension and FP64 host accumulation."""
import numpy as np
from cuda_driver import Buffer,Kernel

# Each warp loads adjacent columns. Each thread accumulates four rows.
Multiply = Kernel("""
.reg .u64 a,b,c,t;
.reg .u32 i,j,k,m,n,z,w;
.reg .f32 f<10>;
.reg .pred p;
ld.param.u64 a,[aa];
ld.param.u64 b,[bb];
ld.param.u64 c,[cc];
ld.param.u32 k,[kk];
ld.param.u32 n,[nn];
mov.u32 i,%ctaid.y;
mov.u32 j,%ctaid.x;
mov.u32 z,%tid.y;
mov.u32 w,%tid.x;
mad.lo.u32 i,i,32,z;
mad.lo.u32 j,j,32,w;
mul.lo.u32 m,i,k;
mul.wide.u32 t,m,4;
add.u64 a,a,t;
mul.wide.u32 t,j,4;
add.u64 b,b,t;
mad.lo.u32 m,i,n,j;
mul.wide.u32 t,m,4;
add.u64 c,c,t;
shl.b32 n,n,2;
cvt.u64.u32 t,n;
mov.u32 z,k;
shl.b32 k,k,5;
mov.f32 f0,0f00000000;
mov.f32 f1,0f00000000;
mov.f32 f2,0f00000000;
mov.f32 f3,0f00000000;
shl.b32 w,n,3;
L:
ld.global.f32 f4,[b];

""" + ''.join(f"""
ld.global.f32 f{5+i},[a];
fma.rn.f32 f{i},f{5+i},f4,f{i};
""" + ('cvt.u64.u32 t,k; add.u64 a,a,t;' if i<3 else '') for i in range(4)) + """
sub.u64 a,a,t;
sub.u64 a,a,t;
sub.u64 a,a,t;
add.u64 a,a,4;
cvt.u64.u32 t,n;
add.u64 b,b,t;
sub.u32 z,z,1;
setp.ne.u32 p,z,0;
@p bra L;
cvt.u64.u32 t,w;
""" + ''.join(f'st.global.f32 [c],f{i}; add.u64 c,c,t;\n' for i in range(4)),
'.param .u64 aa,.param .u64 bb,.param .u64 cc,.param .u32 kk,.param .u32 nn')


def Product(a,b):
    m,k = a.shape
    n = b.shape[1]
    assert k==len(b) and k>0
    r = np.zeros((m,n))
    for i in range(0,k,1024):
        p = np.pad(a[:,i:i+1024].astype('f'),((0,-m%32),(0,0)))
        q = np.pad(b[i:i+1024].astype('f'),((0,0),(0,-n%32)))
        A,B,C = Buffer(p),Buffer(q),Buffer(np.zeros((len(p),q.shape[1]),'f'))
        Multiply((q.shape[1]//32,len(p)//32),(32,8),A,B,C,p.shape[1],q.shape[1])
        r += C.read()[:m,:n]
        for buf in (A,B,C):
            buf.free()
    return r


def Fit(X,Y,width,seed):
    W = np.random.default_rng(seed).normal(size=(X.shape[1],width))/np.sqrt(X.shape[1])
    H = np.maximum(Product(X,W),0).astype('f')
    G = Product(H.T,H)
    G.flat[::width+1] += .005*len(X)
    return W,np.linalg.solve(G,Product(H.T,Y))
