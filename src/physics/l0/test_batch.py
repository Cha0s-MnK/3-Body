"""End-to-end scheduler tests use synthetic systems, never L0 trajectories."""
import tempfile
from pathlib import Path
import json
import unittest

import numpy as np

from batch import (run, read, load_inputs, single_writer, reconcile, fresh, initial,
                   TIERS, identity, initialize)


def synthetic():
    return np.array([[.4,.4,.2,1,5,0,0,np.sqrt(.8),0,1,0,0],
                     [.4,.4,.2,1,5,0,0,np.sqrt(.8),0,0,.4,0]])


class BatchTests(unittest.TestCase):
    def test_inputs(self):
        x = load_inputs()
        self.assertEqual(len(np.unique(x,axis=0)),256)
        self.assertTrue(((x[:,4:6]*x[:,9:11]).sum(1)<0).all())

    def test_stop_restart(self):
        x = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run(folder,x,2,1,budget=9,limit=4)
            before = [read(folder/f"{i:03}.json") for i in range(2)]
            self.assertTrue(all(r["turns"]>=1 for r in before))
            run(folder,x,2,1,budget=9,limit=4)
            self.assertEqual(sum(read(folder/f"{i:03}.json")["turns"] for i in range(2)),8)
            with self.assertRaises(ValueError):
                initialize(folder,x[::-1],identity())
            with self.assertRaises(OSError), single_writer(folder), single_writer(folder):
                pass
            p = folder/"000.json"
            obj = json.loads(p.read_text())
            obj["record"]["id"] = 4
            p.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                read(p)

    def test_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run(folder,synthetic()[:1],1,1)
            a = read(folder/"000.json")
            self.assertEqual(a["status"],"numerical_exit")
            self.assertEqual(a["history"][-1]["bits"],[96,144])
            self.assertEqual(a["history"][-1]["escaper"],2)
            run(folder,synthetic()[:1],1,1)
            self.assertEqual(a,read(folder/"000.json"))

    def test_continue_after_window(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch("batch.WINDOWS", (1, 2)):
            folder = Path(tmp)
            x = synthetic()[1:]
            for horizon in (1, 2):
                run(folder,x,1,horizon)
                rec = read(folder/"000.json")
                self.assertEqual(rec["status"],"window_pending")
                self.assertEqual(rec["windows"],horizon)
                for t in rec["tracks"]:
                    self.assertAlmostEqual(float(t["current"]["t"]),horizon*rec["period"])

    def test_escalate(self):
        start = initial(synthetic()[0])
        rec = dict(tracks=[fresh(start),fresh(start)], windows=0, start=start, history=[])
        for i in range(len(TIERS)-1):
            rec["tracks"][-2]["status"] = "window"
            rec["tracks"][-1]["status"] = "confirmed"
            reconcile(rec)
        self.assertEqual(rec["status"],"precision_review")


if __name__=="__main__":
    unittest.main(verbosity=2)
