"""Exercise disjoint levels and restart behavior using temporary checkpoints."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import early
import expand
from early import h,e


class TestEarly(unittest.TestCase):
    def test_nested(self):
        x=early.design()
        self.assertEqual(x.shape,(16384,12))
        self.assertEqual(len(set(early.location(i) for i in range(len(x)))),16384)
        for level,(start,end) in early.LEVELS.items():
            for i in (start,end-1):
                self.assertEqual(early.location(i).parent,early.folder(level))

    def test_masks(self):
        p=dict(t='1',k=2,s=[.4,-.5,0,0,0,-.45,0,.4,.5,0,0,0,.45,0,.2,21,0,0,.5,0,0])
        t=dict(status='event',current=p)
        r=dict(start=p,tracks=[t,t],period=1,audit=[{}])
        self.assertIsNotNone(early.first(r))
        self.assertIsNone(early.first(dict(r,period=.001)))
        self.assertIsNone(early.first(dict(r,audit=[])))
        self.assertIsNone(early.first(dict(r,tracks=[dict(t,status='window'),t])))

    def test_restart(self):
        x=early.design()
        with tempfile.TemporaryDirectory() as name:
            d=Path(name)
            for level in (2,3):
                with patch.dict(early.LEVELS,{level:(early.LEVELS[level][0],early.LEVELS[level][0]+2)}), \
                     patch.object(early,'LOCAL',d),patch.object(h,'DIR',early.folder(level)), \
                     patch.object(expand.l1,'DIR',early.folder(level)),patch.object(e,'EXE',h.BIN):
                    h.DIR.mkdir()
                    expand.phase(x,level,1,2,1,'test')
                    ids=range(*early.LEVELS[level])
                    a=[h.read(early.location(i)) for i in ids]
                    self.assertEqual([r['id'] for r in a],list(ids))
                    self.assertTrue(all(r['audit'] for r in a))
                    expand.phase(x,level,1,2,1,'test')
                    self.assertEqual(a,[h.read(early.location(i)) for i in ids])


if __name__=='__main__':
    unittest.main()
