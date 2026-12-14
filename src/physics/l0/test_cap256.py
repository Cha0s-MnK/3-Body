"""Budget boundary checks, isolated from all live writers."""
import unittest
from unittest.mock import patch

import numpy as np
from cap256 import CAP,disposition,h,e
import expand,l1,continue_handoff


class BudgetTests(unittest.TestCase):
    def test_period(self):
        x=l1.design()
        f=x[:,2]/(x[:,0]+x[:,1])
        np.testing.assert_allclose(2*np.pi/np.sqrt(1-x[:,2]),2*np.pi*np.sqrt(1+f))
        self.assertGreater(np.ptp(f),1.)

    def test_old_labels(self):
        def rec(t,status):
            return dict(period=1.,tracks=[dict(current=dict(t=t))]*2,status=status,horizon=1000)
        self.assertEqual(disposition(rec(CAP,'exit')),'exit')
        self.assertEqual(disposition(rec(CAP+.01,'exit')),'outside_budget')
        self.assertEqual(disposition(rec(CAP+.01,'running')),'budget_limited')
        self.assertEqual(disposition(rec(100,'pending')),'advance')

    def test_old_launchers(self):
        with self.assertRaises(ValueError):
            expand.phase(None,2,1000,4,1,'test')
        with self.assertRaises(ValueError):
            next(l1.tasks(None,'test',1000,4))
        with self.assertRaises(ValueError):
            continue_handoff.stage(10000,4)

    def test_limit(self):
        r=dict(period=7.5,tracks=[dict(status='checkpoint',current={},
               steps=0) for _ in range(2)],seconds=0.,audit=[],horizon=100,start={})
        def fake(point,tier,end,budget):
            self.assertEqual(float(end),CAP*r['period'])
            return 'window',1,dict(t=end)
        with patch.object(e,'chunk',fake),patch.object(h,'save'),patch.object(h,'check',return_value=(True,[],0)):
            self.assertEqual(h.solve((None,r,CAP,4)),'pending')


if __name__=='__main__':
    unittest.main()
