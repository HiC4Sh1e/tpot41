"""CP8 wire format and ownership checks on the CPU."""
import unittest
import numpy as np
from bench.history_partition import bounds, select
from engine.index_options import IndexOptions, history_layers


def stripes(pos, ratio):
    edge=bounds(pos, ratio).tolist()
    width=((pos+6)//ratio+63)//64*64
    for rank in range(8):
        start=edge[rank]
        stop=min(width,edge[rank+1])
        length=stop-start
        tiles=length//64
        lateral=min(pos-start*ratio,length*ratio)
        for row in range(6):
            # The +1..+6 halo must not remove live records at internal cuts.
            assert min(length,(lateral+row+1)//ratio)==min(length,(pos+row+1)//ratio-start)
        for lane in range(8):
            left=start+tiles*lane//8*64
            right=start+tiles*(lane+1)//8*64
            yield rank,lane,left,right


class TestCP8(unittest.TestCase):
    def test_all_stripe_boundaries(self):
        for ratio in (1,2):
            for pos in [131072,132096,263168,525312,526842]+list(range(525300,525570)):
                last=0
                for rank,lane,left,right in stripes(pos,ratio):
                    self.assertEqual(left,last)
                    self.assertEqual(left%64,0)
                    if lane==0:
                        self.assertEqual(left%128,0)
                    self.assertTrue(0<right-left<=8320)
                    self.assertLessEqual(20*(right-left),192*1024)
                    last=right
                self.assertEqual(last,((pos+6)//ratio+63)//64*64)

    def test_compact_exchange(self):
        rng=np.random.default_rng(29)
        # Re-use dirty mailboxes through increasing, decreasing, repeated,
        # odd and even cursors. Force a tie spanning several shards.
        inbox=np.full((8,8,6*8320),65535,np.uint16)
        for pos in [525312,132096,132096,263171,525277,526842]:
            for ratio in (1,2):
                width=((pos+6)//ratio+63)//64*64
                x=rng.integers(0,65536,(6,width),dtype=np.int32)
                x[:,::47]=65535
                x[:,1::47]=0
                for r in range(6):
                    x[r,(pos+1+r)//ratio:]=-2
                y=np.full_like(x,-1)
                for rank,lane,left,right in stripes(pos,ratio):
                    wire=inbox[rank,lane,:(right-left)*6]
                    wire[:]=x[:,left:right].reshape(-1)
                    y[:,left:right]=wire.reshape(6,-1)
                for r in range(6):
                    v=(pos+r+1)//ratio
                    np.testing.assert_array_equal(x[r,:v],y[r,:v])
                a=select(x,pos,ratio,split=False)
                b=select(y,pos,ratio,split=False)
                for u,v in zip(sum(a,[]),sum(b,[]),strict=True):
                    np.testing.assert_array_equal(u,v)

    def test_opt_in(self):
        env=dict(TPOT41_FUSE_TARGET_40L="1",TPOT41_INDEX_KEYS="shared",TPOT41_INDEX_HISTORY="all")
        opts=IndexOptions.read(env)
        self.assertEqual(opts.history_position,263168)
        self.assertEqual(len({IndexOptions.read(dict(env,TPOT41_INDEX_HISTORY=k)).signature()[3]
                              for k in ("l2","l8","l14","l20","all","c2","off")}),7)
        self.assertEqual(history_layers(opts.history,opts.history_position),(2,8,14,20))
        self.assertEqual(history_layers("l2",132096),(2,))
        self.assertEqual(history_layers("l20",132096),(20,))
        self.assertEqual(history_layers("c2",132096),(2,8,14))
        self.assertEqual(IndexOptions.read({}).history,"off")
        for change in (dict(TPOT41_INDEX_HISTORY="on"),dict(TPOT41_FUSE_TARGET_ROWS="1"),
                       dict(TPOT41_FUSE_TARGET_40L="0"),dict(TPOT41_HISTORY_MIN_POS="120000"),
                       dict(TPOT41_HISTORY_MIN_POS="526337")):
            with self.assertRaises(ValueError):
                IndexOptions.read({**env,**change})
