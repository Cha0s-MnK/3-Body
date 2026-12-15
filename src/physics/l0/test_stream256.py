"""Offline checks. No production writes or trajectory integration."""
import unittest
from unittest.mock import patch
import numpy as np
import stream256 as s


class StreamTest(unittest.TestCase):
    def test_prefix(self):
        import nested_v1 as n
        u = n.draw(21301,18)
        with np.load(s.LOCAL/"nested_v1/train.npz") as d:
            np.testing.assert_array_equal(d["u"],u[:65536])
        for i in (16384,49152,65536,245760):
            np.testing.assert_array_equal(s.inputs(i),n.states(u[i:i+s.FIRST]))
        self.assertEqual([s.level(i) for i in (16384,65535,65536,262143,262144,1048576)],
                         [4,4,5,5,6,7])

    def test_resume_and_cap(self):
        r = dict(status="pending",target=100,horizon=100,tracks=[{},{}])
        with patch.object(s.l1,"process",return_value="pending") as process:
            self.assertIsNone(s.advance(("test",r)))
            self.assertEqual(process.call_args.args[0][2:],(256,4))
            r.update(status="running")
            s.advance(("test",r))
            self.assertEqual(process.call_args.args[0][2:],(256,4))
            r.update(status="pending",horizon=256)
            self.assertEqual(s.outcome(r),"pending")
            r.update(status="running",target=1000)
            with self.assertRaises(AssertionError):
                s.advance(("test",r))
            self.assertEqual(process.call_count,2)

    def test_review(self):
        r = dict(status="review",target=100,horizon=100,tracks=[{},{}],start={})
        with patch.object(s.l1,"process",return_value="review") as process:
            s.advance(("test",r))
            self.assertEqual(process.call_args.args[0][2:],(100,4))
            r["tracks"].append({})
            self.assertEqual(s.outcome(r),"review")


if __name__ == "__main__":
    unittest.main()
