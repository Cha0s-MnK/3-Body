import unittest
import numpy as np
from handoff import e, BIN, check
from freeze import channel


class TestHandoff(unittest.TestCase):
    def setUp(self):
        self.old=e.EXE
        e.EXE=BIN

    def tearDown(self):
        e.EXE=self.old

    def binary(self,v,d=21):
        return np.array([[.4,-.5,0,0,0,-.45,0],[.4,.5,0,0,0,.45,0],[.2,d,0,0,v,0,0]])

    def code(self,s):
        p=dict(t='0',s=list(s.ravel()))
        k=e.chunk(p,0,'0',0)[2]['k']
        self.assertEqual(k,channel(s))
        return k

    def test_sign_and_identity(self):
        for speed,code in [(.1,6),(.5,2),(-.1,-1),(np.sqrt(2/21),9)]:
            s=self.binary(speed)
            self.assertEqual(self.code(s),code)
            if code>=0:
                self.assertEqual(self.code(s[[2,0,1]]),code-2)

    def test_distance(self):
        self.assertEqual(self.code(self.binary(.5,19.99)),-1)

    def test_wide_pair(self):
        s=self.binary(.5)
        s[:2,1]*=5
        s[:2,5]/=np.sqrt(5)
        self.assertEqual(self.code(s),-1)

    def test_singles(self):
        s=self.binary(.5)
        s[:,1]=[-30,0,30]
        s[:,4]=[-2,0,2]
        self.assertEqual(self.code(s),3)

    def test_first_crossing_and_resume(self):
        p=dict(t='0',s=list(self.binary(.2,19).ravel()))
        k,_,mid=e.chunk(p,0,'10',2)
        self.assertEqual(k,'checkpoint')
        tracks=[]
        for i,start in enumerate([mid,p]):
            k,_,out=e.chunk(start,i,'10',1024)
            self.assertEqual(k,'event')
            self.assertEqual(out['k'],6)
            self.assertAlmostEqual(float(out['r']),20)
            tracks.append(dict(current=out,status=k))
        self.assertTrue(check(p,*tracks)[0])
        tracks[1]['current']['k']=2
        self.assertFalse(check(p,*tracks)[0])


if __name__=='__main__':
    unittest.main()
