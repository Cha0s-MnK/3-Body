"""CUDA regression against the rigidly rotating Lagrange triangle, no dataset writes."""
from decimal import Decimal as D, localcontext
import numpy as np
import stream256 as s
from dd_benchmark import launch, compile_kernel, SOURCE, arithmetic, ETAS


def orbit(kernel):
    with localcontext() as c:
        c.prec=80
        pi=D("3.14159265358979323846264338327950288419716939937510582097494459")
        m=D.from_float(1./3)
        omega=(3*m).sqrt()
        R=1/D(3).sqrt()
        z=D(0)
        duration=float(2*pi/omega)
        phi=omega*D.from_float(duration)-2*pi
        sn=phi-phi**3/6
        cs=1-phi**2/2
        def state(x,y):
            return [x,y,z,-omega*y,omega*x,z]
        init,exact=[],[]
        for x,y in [(R,z),(-R/2,D('.5')),(-R/2,D('-.5'))]:
            init.extend(state(x,y))
            exact.extend(state(cs*x-sn*y,sn*x+cs*y))
        a=np.zeros((3,46))
        a[:,:18]=list(map(float,init))
        a[:,18:36]=[float(v-D.from_float(float(v))) for v in init]
        a[:,36:39]=float(m)
        a[:,41]=duration
        a[:,42]=[*ETAS,.07]
        a[:,43]=-1
        a[:,45]=np.inf
        b=launch(kernel,a.copy(),256)
        assert (b[:,39]==duration).all() and (b[:,43]==-1).all()
        errs=[]
        for row in b:
            e=max(abs(D.from_float(float(h))+D.from_float(float(l))-v)
                  for h,l,v in zip(row[:18],row[18:36],exact))
            print("eta",row[42],"steps",int(row[44]),"max_abs",float(e))
            errs.append(e)
        assert errs[0]<D('1e-14') and errs[0]>errs[1]>errs[2]


if __name__=='__main__':
    s.reserve_cpu()
    s.guard()
    kernel=compile_kernel(SOURCE.read_bytes(),(b'--fmad=false',))
    arithmetic(kernel)
    orbit(kernel)
