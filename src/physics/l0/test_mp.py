"""Offline checks plus small CUDA orbits. Never writes production records."""
import os
os.environ['MP_TEST']='1'
import mp_guard as g
g.restrict()
import unittest
from unittest.mock import patch
from decimal import Decimal as D, localcontext
import numpy as np
import mp_run as m

class GuardTest(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(g.policy(69,True,False)[0],0)
        self.assertEqual(g.policy(87,False,False),(0,True))
        self.assertEqual(g.policy(82,False,True),(0,True))
        self.assertGreater(g.policy(80,False,True)[0],0)
        self.assertLess(g.policy(85,False,False)[0],.5)
        self.assertTrue(g.gaming({'python.exe'}))
        self.assertEqual(g.restrict(),g.MASK)

    def test_gaming_blocks_dispatch(self):
        class Stop(Exception): pass
        class Proc:
            def poll(self): return None
        for scenario in ('game','hot','telemetry'):
            with patch.object(g.Governor,'start_monitor'):
                gov=g.Governor()
            gov.process=Proc()
            if scenario!='telemetry':
                gov.last=(g.time.monotonic(),88 if scenario=='hot' else 72)
            with patch.object(g,'gaming',return_value=scenario=='game'),patch.object(g.time,'sleep',side_effect=Stop):
                with self.assertRaises(Stop):
                    gov.wait()
            self.assertEqual(gov.mode,scenario)

def triangle(gov,tier):
    pi=D('3.141592653589793238462643383279502884197169399375105820974944592307816406286')
    with localcontext() as c:
        c.prec=100
        mass=D.from_float(1./3)
        omega=(3*mass).sqrt()
        R=D(1)/D(3).sqrt()
        end=float(2*pi/omega)
        phi=omega*D.from_float(end)-2*pi
        sn=phi-phi**3/6
        cs=1-phi**2/2
        def state(x,y):return [x,y,D(0),-omega*y,omega*x,D(0)]
        init,ref=[],[]
        for x,y in [(R,D(0)),(-R/2,D('.5')),(-R/2,D('-.5'))]:
            init.extend(state(x,y))
            ref.extend(state(cs*x-sn*y,sn*x+cs*y))
        a=np.zeros((1,86))
        a[0,:18*(tier+1)]=np.array([list(m.split(z,tier+1)) for z in init]).T.ravel()
        a[0,72:75]=float(mass)
        a[0,79:82]=end,.5,-1
        for _ in range(500):
            a=m.run_once(gov,m.kernel(tier),a,8)
            if a[0,81]!=-1:break
        assert a[0,81]==-3 and a[0,75]==end
        got=[sum(D.from_float(float(z)) for z in r) for r in a[0,:72].reshape(4,18).T]
        err=float(max(abs(u-v) for u,v in zip(got,ref)))
        print('triangle',tier,'error',err,'trials/rejects',a[0,82:84],flush=True)
        assert err<m.CONFIG[tier][0]
        return err

if __name__=='__main__':
    unittest.main(exit=False).result.wasSuccessful() or exit(1)
    gov=g.Governor()
    try:
        errs=[]
        for t in (1,2,3):
            m.check(gov,t,m.l4()[:32])
            errs.append(triangle(gov,t))
        assert errs[0]>errs[1]>errs[2]
    finally:
        gov.close()
