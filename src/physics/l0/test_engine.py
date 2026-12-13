"""Deterministic preflight. Synthetic systems and archived Broad inputs only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from engine import (ROOT, initial, fresh, advance, matrix, compare, assess,
                    invariants, atomic, chunk)


def binary(speed=1., distance=19., order=(0,1,2)):
    v = np.sqrt(.8)/2
    a = np.array([[.4,-.5,0,0,0,-v,0],[.4,.5,0,0,0,v,0],[.2,distance,0,0,speed,0,0]])
    return point(a[list(order)])


def point(a):
    return dict(t="0", s=[str(float(v)) for v in a.ravel()])


def singles():
    a = np.zeros((3,7))
    a[:,0] = 1/3
    a[:,1:3] = [[-10,0],[10,0],[0,16]]
    a[:,4:6] = a[:,1:3]/10
    return point(a)


def finish(s, tier, budget=512, end=200):
    track = fresh(s)
    for _ in range(200):
        advance(track, tier, end, budget)
        if track["status"] != "checkpoint":
            return track
    raise RuntimeError("event loop")


def independent(s, times):
    a = matrix(s)
    def rate(t, y):
        row = y.reshape(3,6)
        r = row[:,:3]
        d = r[None,:,:]-r[:,None,:]
        distance = np.linalg.norm(d,axis=2) + np.eye(3)
        acc = (d*(a[:,0]/distance**3)[:,:,None]).sum(1)
        return np.c_[row[:,3:],acc].ravel()
    sol = solve_ivp(rate, (0, times[-1]), a[:,1:].ravel(), method="DOP853",
                    t_eval=times, rtol=3e-13, atol=1e-14)
    assert sol.success
    return sol.y.T.reshape(-1,3,6)


class Tests(unittest.TestCase):
    def test_exit_and_independent_solution(self):
        for s, k in [(binary(),2), (singles(),3)]:
            a,b = [finish(s,i) for i in range(2)]
            report = assess(s,a,b)
            self.assertEqual(report["status"],"numerical_exit")
            self.assertEqual(report["event"]["k"],k)
            ts = [float(p["t"]) for p in b["stages"]]
            self.assertLess(ts[0],ts[1])
            self.assertLess(ts[1],ts[2])
            truth = independent(s,ts)
            for p, ref, r in zip(b["stages"], truth, (20,40,80)):
                self.assertLess(abs(float(p["r"])-r),1e-10)
                self.assertLess(np.max(abs(matrix(p)[:,1:]-ref)),1e-8)
            print("channel",k,"times",ts,"precision deltas",report["delta"],flush=True)

    def test_permutations(self):
        for i, order in enumerate([(2,0,1),(0,2,1),(0,1,2)]):
            self.assertEqual(chunk(binary(order=order),0,10,64)[2]["k"],i)

    def test_no_premature_exit(self):
        for v in (-1, .05, np.sqrt(2/22)):
            self.assertEqual(chunk(binary(v,22),1,100,0)[0],"checkpoint")
        # An outward but bound excursion crosses radius 20.
        self.assertEqual(chunk(binary(.15),0,10,200)[0],"window")
        self.assertEqual(chunk(binary(-1,23),0,10,0,2,40)[0],"revoke")
        a = matrix(singles())
        a[:,4:] *= -1
        self.assertEqual(chunk(point(a),1,100,0)[0],"checkpoint")

    def test_critical_and_wide(self):
        s = matrix(binary(1,21))
        s[:2,1] *= 5
        s[:2,5] /= np.sqrt(5)
        self.assertEqual(chunk(point(s),0,10,0)[0],"checkpoint")
        self.assertEqual(chunk(point(s),0,10,0,legacy=1)[0],"event")
        s[2,1] = 60
        self.assertEqual(chunk(point(s),0,10,0)[0],"event")

    def test_checkpoint(self):
        for tier in (0,1,2,3):
            s = binary(.1,9)
            uninterrupted = chunk(s,tier,100,53)
            p = chunk(s,tier,100,17)[2]
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"test.json"
                atomic(path,p)
                resumed = chunk(json.loads(path.read_text()),tier,100,36)
            self.assertEqual(uninterrupted[2],resumed[2])
            self.assertLess(max(abs(invariants(s)-invariants(resumed[2]))),1e-9)

    def test_resume_during_confirmation(self):
        s = binary()
        a = finish(s,0)
        b = fresh(s)
        while b["status"] == "checkpoint":
            advance(b,0,200,31)
            b = json.loads(json.dumps(b))
        self.assertEqual(a,b)
        b["stages"][0]["k"] = 0
        self.assertEqual(assess(s,a,b)["status"],"disagree")

    def test_real_entry(self):
        x = np.load(ROOT/"local/phase_advance/crossings/17.npz")["x"][0]
        s = initial(x)
        a = chunk(s,1,4,10000)
        self.assertEqual(a[0],"window")
        self.assertLess(np.max(abs(matrix(a[2])[:,1:]-independent(s,[4])[0])),1e-8)

    def test_archived_brutus(self):
        with np.load(ROOT/"local/blind/reference.npz") as d:
            ids = np.flatnonzero((d["k"] >= 0) & (d["t"] < 50))
            picked = [next(i for i in ids if d["k"][i] == k) for k in range(3)]
            for i in picked:
                a = chunk(initial(d["x"][i]),1,60,20000,legacy=1)
                self.assertEqual(a[0],"event")
                self.assertEqual(a[2]["k"],d["k"][i])
                self.assertLess(abs(float(a[2]["t"])-d["t"][i]),1e-5)
                self.assertLess(np.max(abs(matrix(a[2])[:,1:]-d["s"][i])),1e-5)

    def test_invalid(self):
        s = binary()
        s["s"][0] = "-1"
        with self.assertRaises(RuntimeError):
            chunk(s,0,10,1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
