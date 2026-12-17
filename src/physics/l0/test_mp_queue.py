"""No live writes. Deterministic GPU/CPU routing and export tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mp_pipeline as p

class TestQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=p.m.l4()
        cls.ref,cls.status,_=p.reference()

    def test_cap_is_not_a_step_limit(self):
        ix,ref=p.pending_states(self.status)
        ref=ref[:5].copy()
        ref[:,19]=-3
        high=ref.copy()
        high[1,19]=-1
        high[2,18]-=1e-8
        high[3,0]+=1e-3
        high[4,18]+=1e-8
        np.testing.assert_array_equal(p.decisions(self.x[ix[:5]],ref,high),[True,False,False,False,False])

    def test_invalid_state_channel_and_time(self):
        ix=np.flatnonzero(self.status=='exit')[:5]
        a=self.ref[ix]
        b=a.copy()
        b[1,19]+=1
        b[2,0]=np.nan
        b[3,18]+=1e-4
        b[4,3]+=1e-3
        np.testing.assert_array_equal(p.decisions(self.x[ix],a,b),[True,False,False,False,False])

    def test_escalate_only_unmatched_and_preserve_archived(self):
        ix=np.flatnonzero(self.status=='exit')[:5]
        def stage(folder,t,ids,x,gov,validation=False):
            r=self.ref[ids-16384].copy()
            # Fail a shrinking prefix of comparisons, preserving valid higher endpoints.
            r[ids>=16384+ix[t],19]=-2
            return r
        with tempfile.TemporaryDirectory() as d,patch.object(p,'stage',side_effect=stage):
            labels,_,tier=p.passes(Path(d),ix+16384,self.x[ix],None,skip=np.arange(5)==4)
            np.testing.assert_array_equal(labels,[p.EXIT,p.EXIT,p.CPU,p.CPU,'ARCHIVED'])
            np.testing.assert_array_equal(tier,[2,3,-1,-1,-1])

    def test_production_requires_gate(self):
        with tempfile.TemporaryDirectory() as d,patch.object(p,'GATE',Path(d)/'missing'):
            with self.assertRaises(FileNotFoundError):p.production(None)

if __name__=='__main__':unittest.main()
