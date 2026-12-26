import unittest

import numpy as np
import torch

from bench.history_partition import bounds, select
from bench.history_device import local_packet,merge


class DeviceHistoryTests(unittest.TestCase):
    def test_packet_ties_and_large_ids(self):
        torch.set_num_threads(2)
        rng=np.random.default_rng(42)
        for pos in (66559,66560,263168,525312,526329,526842):
            for ratio in (1,2):
                edges=bounds(pos,ratio)
                score=rng.integers(0,65536,size=(6,edges[-1]),dtype=np.int32)
                score[0,:]=0
                score[1,:]=65535
                score[2,-136:]=65535
                score[3,:]%=8
                picks,allowed=select(score,pos,ratio,split=False)
                x=torch.from_numpy(score)
                packets=[local_packet(x[:,lo:hi],int(lo),pos,ratio)
                         for lo,hi in zip(edges[:-1],edges[1:])]
                tok,blk=merge(torch.cat(packets),ratio)
                self.assertEqual(packets[0].dtype,torch.int32)
                np.testing.assert_array_equal(tok.numpy(),np.stack(picks))
                if ratio==1:
                    np.testing.assert_array_equal(blk.numpy(),np.stack(allowed))
                else:
                    self.assertIsNone(blk)
