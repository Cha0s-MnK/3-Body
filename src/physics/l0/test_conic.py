"""Independent conic and handoff checks, separate from training."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from conic import reference
from handoff import inputs


class TestConic(unittest.TestCase):
    def test_hyperbolic(self):
        x=next(x for x in inputs('train') if x[9:]@x[9:]>.45)
        mu=np.array([sum(x[:2]),1])
        def rhs(t,y):
            s=y.reshape(2,6)
            r=s[:,:3]
            acc=-mu[:,None]*r/np.linalg.norm(r,axis=1)[:,None]**3
            return np.column_stack([s[:,3:],acc]).ravel()
        y0=np.r_[x[3],0.,0.,x[6:9],x[4:6],0.,x[9:]]
        ref=reference(x)
        sol=solve_ivp(rhs,(0,np.exp(ref[0])),y0,method='DOP853',rtol=1e-13,atol=1e-14)
        self.assertTrue(sol.success)
        np.testing.assert_allclose(sol.y[:,-1],ref[1:],rtol=0,atol=1e-8)
        self.assertAlmostEqual(np.linalg.norm(ref[7:10]),20)
        self.assertGreater(ref[7:10]@ref[10:],0)


if __name__=='__main__':
    unittest.main()
