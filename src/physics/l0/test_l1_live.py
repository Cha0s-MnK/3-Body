"""Read-only integration checks against a live, initialized L1 queue."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import l1


class TestAppend(unittest.TestCase):
    def test_disjoint(self):
        x=l1.design()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'snapshot.csv'
            l1.snapshot(p)
            with p.open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),1088)
            ids=[int(r['id']) for r in rows if r['added_at']=='L1']
            self.assertEqual(ids,list(range(256,1024)))
            for row in rows:
                self.assertEqual(row['label'],'resolved' if row['solver_status']=='exit' else 'unresolved')
            for i in ids:
                self.assertEqual(l1.h.read(l1.path(i))['start'],l1.e.initial(x[i]))

    def test_merge_and_mask(self):
        # Simulate a frozen supplement with one real exit, all others pending.
        x=l1.design()
        r=next(r for i in range(256,1024) if (r:=l1.h.read(l1.path(i)))['status']=='exit')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            base=root/'handoff_100p_4tiers'
            base.mkdir()
            original=l1.LOCAL/base.name
            for name in ['metrics.json','train.npz','validation.npz','audit.csv']:
                (base/name).write_bytes((original/name).read_bytes())
            def record(p):
                return r if p==l1.path(r['id']) else {'status':'pending'}
            with patch.object(l1,'LOCAL',root),patch.object(l1.h,'read',record),patch.object(l1.subprocess,'run'):
                l1.train(100,x)
            out=root/'handoff_l1_100p_4tiers'
            with np.load(out/'train.npz') as data,np.load(base/'train.npz') as prev:
                np.testing.assert_array_equal(data['id'],np.r_[prev['id'],r['id']])
                np.testing.assert_array_equal(data['x'],x[data['id']])
            with np.load(out/'validation.npz') as val,np.load(base/'validation.npz') as prev:
                for k in val.files:
                    np.testing.assert_array_equal(val[k],prev[k])


if __name__=='__main__':
    unittest.main()
