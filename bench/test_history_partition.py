import unittest
import numpy as np
from bench.history_partition import bounds, select, verify


class HistoryTests(unittest.TestCase):
    def test_split(self):
        rng=np.random.default_rng(41)
        for pos in (0,1,127,128,511,513,4095,16382,16383,32768,66559,66560,
                    132096,263168,525312,526842):
            for ratio in (1,2):
                x=rng.integers(0,24,size=(6,(pos+6)//ratio),dtype=np.int32)
                cuts=bounds(pos,ratio)
                self.assertTrue(np.all(cuts%128==0))
                self.assertLess(cuts[-1]-x.shape[1],128)
                ref=select(x,pos,ratio,split=False)
                test=select(x,pos,ratio,split=True)
                for a,b in zip(sum(ref,[]),sum(test,[]),strict=True):
                    np.testing.assert_array_equal(a,b)
                for r,ids in enumerate(test[0]):
                    scores=x[r,:(pos+r+1)//ratio]
                    top=np.argsort(-scores,kind="stable")[:512]
                    np.testing.assert_array_equal(ids,np.sort(top))

    def test_full_latest(self):
        pos=525312-1
        x=np.full((6,pos+6),12,dtype=np.int32)
        x[:,-13:]=0
        picks,blocks=select(x,pos,1)
        for r,ids in enumerate(blocks):
            self.assertGreater(ids[-1],65535)
            self.assertEqual(ids[-1],(pos+r)//8)
            np.testing.assert_array_equal(ids[:-1],np.arange(2047))
        b=np.zeros((6,(pos+13)//8),dtype=np.int32)
        for i,k in enumerate(blocks):
            b[i,k]=1
        self.assertTrue(verify(x,pos,1,np.array(picks),b)["ok"])
        b[0,0]=0
        self.assertFalse(verify(x,pos,1,np.array(picks),b)["ok"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            bounds(526843,1)
        with self.assertRaises(ValueError):
            select(np.full((6,1000),-1,dtype=np.int32),994,1)
