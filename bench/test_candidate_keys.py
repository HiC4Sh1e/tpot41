"""CPU differential checks for T6 C1 block packing, remapping and B1 prefill."""
import unittest
from pathlib import Path

import numpy as np
import torch

from engine.candidate_prefill import candidate_rows, candidate_scores
from engine.ops_fused import candidate_workspace_bytes


def compact(allowed):
    """Reference for the AIV stripe partition and its *leading* padding."""
    n = allowed.shape[-1]
    union = np.any(allowed, axis=0)
    groups = (n - 2) // 64
    chunks, masks = [], []
    for lane in range(64):
        lo = lane*groups//64*64
        hi = n if lane==63 else (lane+1)*groups//64*64
        selected=np.flatnonzero(union[lo:hi])+lo
        pad=(-len(selected))%8
        assert ((hi-lo+63)//64*64)+8 <= 1280
        chunks.append(np.pad(selected,(pad,0)))
        masks.append(np.pad(allowed[:,selected],((0,0),(pad,0))))
    return np.concatenate(chunks),np.concatenate(masks,axis=1)


def choose(s,ids):
    a=np.flatnonzero(s>=0)
    return np.sort(ids[a[np.argsort(-s[a],kind="stable")[:512]]])


class CandidateTests(unittest.TestCase):
    def test_startup_controls(self):
        from engine.index_options import IndexOptions
        self.assertEqual(IndexOptions.read({}),IndexOptions("off",65536,False))
        env=dict(TPOT41_FUSE_TARGET_40L="1",TPOT41_INDEX_KEYS="shared",
                 TPOT41_INDEX_MIN_POS="132096",TPOT41_INDEX_PREFILL="1")
        self.assertEqual(IndexOptions.read(env),IndexOptions("shared",132096,True))
        for change in (dict(TPOT41_FUSE_TARGET_ROWS="1"),dict(TPOT41_FUSE_TARGET_40L="0"),
                       dict(TPOT41_INDEX_MIN_POS="8192"),dict(TPOT41_INDEX_PREFILL="2")):
            with self.assertRaises(ValueError):
                IndexOptions.read(dict(env,**change))

    def test_six_bits_and_dma_alignment(self):
        # Include id zero, all 63 possible non-empty masks, and logical
        # block numbers beyond uint16. A DMA starting at 8-padding is
        # unaligned for every nonzero padding count.
        for extra in range(8):
            ids=np.arange(64+extra,dtype=np.int32)
            ids[1:]+=65536
            masks=np.arange(len(ids),dtype=np.int32)%63+1
            words=((ids<<6)+masks)
            pad=(-len(ids))%8
            packed=np.pad(words,(pad,0))
            self.assertEqual(packed.nbytes%32,0)
            np.testing.assert_array_equal((packed>>6)[pad:],ids)
            for r in range(6):
                selected=(packed>>r)&1
                self.assertFalse(np.any(selected[:pad]))
                np.testing.assert_array_equal(selected[pad:],(masks>>r)&1)

    def test_long_positions(self):
        rng=np.random.default_rng(41)
        for pos in [65536+i for i in range(8)]+[66560,131072,263168,524288,525312,526842,131071]:
            blocks=(pos+13)//8
            a=np.zeros((6,blocks),bool)
            for r in range(6):
                newest=(pos+r)//8
                a[r,rng.choice(newest,2047,replace=False)]=True
                a[r,newest]=True
            for lo in (0,2,4):
                count=(pos+lo+9)//8
                ids,keep=compact(a[lo:lo+2,:count])
                self.assertLessEqual(len(ids),4608)
                self.assertEqual(len(ids)%8,0)
                logical=(8*ids[:,None]+np.arange(8)).reshape(-1)
                compact_pos=pos+(len(ids)-count)*8
                for r in (lo,lo+1):
                    expected=np.flatnonzero(a[r].repeat(8)[:pos+r+1])
                    seen=compact_pos+r+1
                    live=keep[r-lo].repeat(8)[:seen]
                    actual=logical[:seen][live]
                    np.testing.assert_array_equal(actual,expected)
                    # Includes tied scores at the selection boundary.
                    score=rng.integers(0,5,size=pos+6)
                    got=choose(np.where(live,score[logical[:seen]],-1),logical[:seen])
                    np.testing.assert_array_equal(got,choose(score[expected],expected))

    def test_two_row_workspace_bounds(self):
        # ABI 301/311 use six absolute mask strides but pack only two rows.
        header = (Path(__file__).parents[1] / "csrc" / "candidate_keys.h").read_text(encoding="utf8")
        blocks = 4608
        # Catch layout changes before combining the new library with a small allocation.
        self.assertRegex(header, r"MaxBlocks\s*=\s*4608\s*;")
        self.assertRegex(header, r"KeyBytes\s*=\s*2u?\s*<<\s*20\s*;")
        self.assertLessEqual(2 * 2048 + 64 * 7, blocks)
        self.assertLessEqual(4096 + 4 * blocks, 65536)
        self.assertLessEqual(65536 + 6 * (527360 // 8) * 4, 2 << 20)
        self.assertEqual(candidate_workspace_bytes(False), (2 << 20) + blocks * 8 * 128 * 2)
        self.assertEqual(candidate_workspace_bytes(True), (29 << 20) + 8 * 6 * 527360 * 4)

    def test_sparse_prefill_uses_packed_width(self):
        self.assertEqual(candidate_rows(32, 2048, 8), 16)
        self.assertEqual(candidate_rows(64, 2048, 8), 8)
        self.assertEqual(candidate_rows(32, 512, 8), 16)

    def test_all_equal_disjoint_and_clustered(self):
        for stride in [0,2048,63]:
            a=np.zeros((6,65792),bool)
            for r in range(6):
                a[r,r*stride:r*stride+2047]=True
                a[r,-1]=True
            for lo in (0,2,4):
                pair = a[lo:lo+2]
                ids,keep=compact(pair)
                valid=keep.any(0)
                np.testing.assert_array_equal(ids[valid],np.flatnonzero(pair.any(0)))
                self.assertLessEqual(len(ids),4608)
                self.assertEqual(ids[-1],a.shape[1]-1)

    def test_restore_dense_prefill(self):
        torch.manual_seed(41)
        torch.set_num_threads(2)
        for rows in (1,3,16):
            h,d,width=32,128,2048
            keys=torch.randint(-2,3,(1,width,d)).to(torch.bfloat16)
            q=torch.randint(-2,3,(1,rows,h,d)).to(torch.bfloat16)
            gain=torch.randint(-1,2,(1,rows,h)).to(torch.bfloat16)
            blocks=torch.stack([torch.randperm(width//8)[:128] for _ in range(rows)])[None]
            y=torch.bmm(q.flatten(1,2),keys.transpose(1,2))
            ref=(y.relu_().reshape(1,rows,h,width)*gain[...,None]).sum(2)
            allowed=torch.zeros((1,rows,width//8),dtype=torch.bool)
            allowed.scatter_(-1,blocks,True)
            ref.masked_fill_(~allowed.repeat_interleave(8,-1),-torch.inf)
            got=candidate_scores(q,keys,gain,blocks)
            self.assertTrue(torch.equal(got,ref))
            self.assertTrue(torch.equal(got.topk(512,sorted=False).indices,ref.topk(512,sorted=False).indices))

    def test_sparse_prefill_tiling_keeps_causal_ties(self):
        torch.manual_seed(42)
        # Many tied scores, block zero and a different causal cutoff per row.
        width, heads, dim = 4096, 32, 128
        q = torch.randint(-1, 2, (1, 16, heads, dim)).bfloat16()
        keys = torch.randint(-1, 2, (1, width, dim)).bfloat16()
        gain = torch.randint(-1, 2, (1, 16, heads)).bfloat16()
        blocks = torch.stack([torch.randperm(510)[:126] for _ in range(16)])
        blocks = torch.cat((blocks, torch.tensor([[510, 511]]).expand(16, -1)), -1)[None]
        tiled = candidate_scores(q, keys, gain, blocks)
        single = torch.cat([candidate_scores(q[:, i:i+1], keys, gain[:, i:i+1], blocks[:, i:i+1])
                            for i in range(16)], 1)
        tail = torch.arange(width)[None] >= (width - 15 + torch.arange(16)[:, None])
        for plane in (single, tiled):
            plane.masked_fill_(tail, -torch.inf)
        self.assertTrue(torch.equal(single, tiled))
        self.assertTrue(torch.equal(single.topk(512, sorted=False).indices, tiled.topk(512, sorted=False).indices))

    def test_prefill_guard(self):
        with self.assertRaises(ValueError):
            candidate_scores(torch.zeros(2,1,32,128),torch.zeros(2,128,128),None,None)


if __name__=="__main__":
    unittest.main()
