"""Exploratory FP64 RK4. GPU stepping and CPU root refinement. No reference labels."""
import struct
import numpy as np
from cuda_driver import Buffer,Kernel
from audit_endpoints import Jacobi, Norm, Com
from budget_rk import Step, Energy


def Compile(radius_out=20,per_row=False):
    if not np.isfinite(radius_out) or radius_out <= 0:
        raise ValueError('Positive crossing radius required')
    # Generate straight-line scalar instructions for each of the four RK stages.
    lines = []
    def reg(i):
        return 'd'+str(i)
    count = 25
    def op(code,*args):
        nonlocal count
        count += 1
        lines.append(f'{code}.f64 d{count},'+','.join(args)+';')
        return reg(count)
    def const(x):
        return '0d'+struct.pack('>d',x).hex()
    def dot(a):
        return op('fma.rn',a[2],a[2],op('fma.rn',a[1],a[1],op('mul.rn',a[0],a[0])))
    def rate(s,initial=False):
        v = [s[6*i+3:6*i+6]+[const(0)]*3 for i in range(3)]
        dt = op('sub.rn','d22','d21') if initial else None
        for i,j in [(0,1),(1,2),(2,0)]:
            d = [op('sub.rn',s[j*6+k],s[i*6+k]) for k in range(6 if initial else 3)]
            r2 = dot(d)
            r = op('sqrt.rn',r2)
            inv = op('div.rn',const(1),op('mul.rn',r2,r))
            mi,mj = reg(18+i),reg(18+j)
            if initial:
                vv = op('add.rn',dot(d[3:]),op('div.rn',op('add.rn',mi,mj),r))
                dt = op('min',dt,op('mul.rn','d23',op('sqrt.rn',op('div.rn',r2,vv))))
            for k in range(3):
                g = op('mul.rn',inv,d[k])
                v[i][3+k] = op('fma.rn',g,mj,v[i][3+k])
                v[j][3+k] = op('fma.rn',g,op('neg',mi),v[j][3+k])
        return sum(v,[]),dt
    s = list(map(reg,range(18)))
    a,h = rate(s,True)
    half = op('mul.rn',h,const(.5))
    def shift(step,k):
        return [op('fma.rn',step,i,j) for i,j in zip(k,s)]
    b,_ = rate(shift(half,a))
    c,_ = rate(shift(half,b))
    d,_ = rate(shift(h,c))
    nxt = shift(op('mul.rn',h,const(1/6)),[
        op('fma.rn',const(2),op('add.rn',j,k),op('add.rn',i,l)) for i,j,k,l in zip(a,b,c,d)])
    lines.append(f'mov.f64 d24,{h};')
    for i in range(3):
        radius = op('mul.rn',const(radius_out),op('sub.rn',const(1),reg(18+i)))
        radius2 = op('mul.rn',radius,radius)
        q = slice(i*6,i*6+3)
        lines.extend([f'setp.lt.f64 p,{dot(s[q])},{radius2};',
                      f'setp.ge.and.f64 p,{dot(nxt[q])},{radius2},p;', '@p bra done;'])
    lines.extend(f'mov.f64 {x},{y};' for x,y in zip(s,nxt))
    lines.extend(['add.rn.f64 d21,d21,d24;','mov.f64 d24,0d0000000000000000;',
                  'sub.u32 left,left,1;', 'setp.gt.s32 p,left,0;',
                  'setp.lt.and.f64 p,d21,d22,p;', '@p bra loop;', 'done:'])
    lines.extend(f'st.global.f64 [ptr+{8*i}],d{i};' for i in range(25))
    lines.extend(['cvt.rn.f64.s32 d0,left;', 'st.global.f64 [ptr+200],d0;'])
    head = f"""
.reg .f64 d<{count+1}>;
.reg .pred p;
.reg .u32 idx,left,n;
.reg .u64 ptr,offset;
mov.u32 idx,%ctaid.x;
mov.u32 n,%tid.x;
mad.lo.u32 idx,idx,128,n;
ld.param.u32 n,[size];
setp.ge.u32 p,idx,n;
@p ret;
ld.param.u64 ptr,[data];
mul.wide.u32 offset,idx,208;
add.u64 ptr,ptr,offset;
ld.param.u32 left,[limit];
"""
    if per_row:
        # Column 25 carries a positive row budget on input and unused steps on return.
        head += "ld.global.f64 d25,[ptr+200];\ncvt.rzi.u32.f64 n,d25;\nmin.u32 left,left,n;\n"
    head += ''.join(f'ld.global.f64 d{i},[ptr+{8*i}];\n' for i in range(24))
    kernel = Kernel(head+'loop:\n'+'\n'.join(lines),'.param .u64 data,.param .u32 size,.param .u32 limit')
    kernel.radius_out = radius_out
    return kernel


def SolveGPU(kernel,x,eta,limit):
    n = len(x)
    z = np.zeros((n,1))
    m = x[:,:3]
    start = Com(m,np.c_[x[:,3],z,z,x[:,6:9]],np.c_[x[:,4:6],z,x[:,9:]])
    state = np.c_[start.reshape(n,18),m,z,200*np.pi/np.sqrt(1-m[:,2]),z+eta,z,z]
    ids = np.arange(n)
    end = np.full_like(start,np.nan)
    times = np.full(n,np.nan)
    pair = np.full(n,-1)
    steps = np.zeros(n,int)
    while len(ids):
        chunk = min(256,limit-steps[ids].max())
        buf = Buffer(state)
        kernel(((len(ids)+127)//128,1),(128,1),buf,len(ids),chunk)
        state = buf.read()
        buf.free()
        steps[ids] += chunk-state[:,25].astype(int)
        hit = np.flatnonzero(state[:,24]>0)
        if len(hit):
            rows = ids[hit]
            a = state[hit,:18].reshape(-1,3,6)
            dt = state[hit,24]
            w = m[rows]
            b = Step(a,w,dt)
            radius = kernel.radius_out*(1-w)
            i,k = np.where((Norm(a[:,:,:3])<radius)&(Norm(b[:,:,:3])>=radius))
            lo,hi = np.zeros(len(i)),dt[i]
            for _ in range(30):
                mid = (lo+hi)/2
                root = Step(a[i],w[i],mid)
                inside = Norm(root[np.arange(len(i)),k,:3])<radius[i,k]
                lo,hi = np.where(inside,mid,lo),np.where(inside,hi,mid)
            u,r = Jacobi(root,w[i],k)
            ok = ((r[:,:3]*r[:,3:]).sum(1)>0)&(Norm(r[:,3:])**2>2/Norm(r[:,:3]))&(Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-w[i,k]))
            for j in np.argsort(mid):
                row = rows[i[j]]
                if ok[j] and pair[row]<0:
                    end[row],times[row],pair[row] = root[j],state[hit[i[j]],21]+mid[j],k[j]
            state[hit,:18] = b.reshape(-1,18)
            state[hit,21] += dt
            steps[rows] += 1
        keep = (pair[ids]<0)&(steps[ids]<limit)&(state[:,21]<state[:,22])
        state,ids = state[keep],ids[keep]
    return end,times,pair,steps,abs(Energy(start,m)-Energy(end,m))
