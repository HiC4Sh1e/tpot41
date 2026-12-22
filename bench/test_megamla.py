"""Run from the project root with python -m unittest discover -s bench."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.megamla import plan, PLANS, SOURCES

class TestPlan(unittest.TestCase):
    def test_mapping(self):
        for name,source_ids in PLANS.items():
            layers=plan(name)
            self.assertEqual(tuple(l.layer for l in layers if l.paired), source_ids)
            for i,l in enumerate(layers):
                self.assertEqual([h for r in range(8) for h in l.heads(r)], list(range(64)))
                self.assertEqual(l.kv, next((s for s in (20,14,8,2) if s<=i),None))
                self.assertEqual(l.index, next((s for s in reversed(SOURCES) if s<=i),None))
                if i>=24:
                    self.assertEqual(l.kv,20)
                if l.paired:
                    for r in range(1,8,2):
                        self.assertEqual(l.heads(r), ())
                        self.assertEqual(len(l.heads(r-1)),16)
            payload=sum(6*512*4+(6//l.ratio*512*2 if l.layer==l.kv else 0)
                        for l in layers if l.paired)
            self.assertEqual(payload//1024,dict(tp8=0,l2=15,c2=45,late=66,pair=111,l2wide=15,wide=111)[name])

    def test_placement_and_sum(self):
        # Test the two-stripe representation in the output collective.
        rng=np.random.default_rng(41)
        p=rng.standard_normal((8,6,5120),dtype=np.float32)
        bf=(p.view(np.uint32)>>16).astype(np.uint16)
        expected=np.add.accumulate((bf.astype(np.uint32)<<16).view(np.float32),axis=0)[-1]
        out=np.zeros_like(expected)
        for lane in range(16):
            sl=slice(lane*320,(lane+1)*320)
            wires=[bf[r:r+2,:,sl].reshape(-1) for r in range(0,8,2)]
            self.assertLessEqual(wires[0].nbytes,2880*4)
            slots=np.concatenate(wires).reshape(8,6,320)
            for rank in range(8):
                out[:,sl]+=(slots[rank].astype(np.uint32)<<16).view(np.float32)
        np.testing.assert_array_equal(expected,out)

    def test_fixed_width_rollback_contract(self):
        for pos in (1024,1025,65535,65536,131071,131072,131073):
            for r in (1,2):
                written=[k//r-1 for k in range(pos+1,pos+7) if k%r==0]
                self.assertEqual(len(written),6//r)
                for take in range(7):
                    valid=[j for j in written if j < (pos+take)//r]
                    self.assertEqual(len(valid),(pos+take)//r-pos//r)
                    if take:
                        self.assertEqual(valid,[k//r-1 for k in range(pos+1,pos+take+1) if k%r==0])

    def test_native_16head_pv_layout(self):
        # Logical tags identify a row, group, residual, head, and KV chunk.
        # Follow the actual five-way scatter before reading as two O groups.
        partial = np.full(6*32*5, -1, dtype=np.int32)
        expected = np.arange(partial.size).reshape(6,2,2,8,5)
        picked = np.zeros((6,512),dtype=np.int32)
        for tile in range(32):
            if tile%16 == 15:
                continue
            bid = tile - tile//16
            row,chunk = divmod(bid,5)
            if chunk:
                for lane in (0,1):
                    start = (bid-bid//5-1)*128+lane*64
                    picked.ravel()[start:start+64] += 1
            for lane in (0,1):
                for g in (0,1):
                    for h in range(4):
                        head = 4*lane+h
                        for residual in (0,1):
                            m = g*16+8*residual+head
                            dst = row*160+chunk+m*5
                            self.assertEqual(partial[dst],-1)
                            partial[dst] = expected[row,g,residual,head,chunk]
        np.testing.assert_array_equal(partial.reshape(expected.shape),expected)
        np.testing.assert_array_equal(picked,np.ones_like(picked))
        self.assertLessEqual((16+128)*512*2+32*128*2,163840)

    def test_o_pipeline_stripes(self):
        for wave in (0,1):
            cols = []
            for bid in range(32):
                if (bid%8)//2 != wave:
                    continue
                lane = 8*wave + 2*(bid//8) + bid%2
                cols.extend(range(320*lane,320*(lane+1)))
            self.assertEqual(cols,list(range(2560*wave,2560*(wave+1))))

    def test_index_exchange(self):
        endpoints = {}
        for rank in range(8):
            rows = np.zeros(12, dtype=int)
            local = min(rank & 3,2)
            rows[4*local:4*local+4] += 1
            lanes = set()
            for worker in range(24):
                link = worker%12//4
                peer = rank ^ (link+1)
                self.assertEqual(rank//4, peer//4)
                src,dst = (rank,peer) if worker<12 else (peer,rank)
                if src%4>=2 and src%4-2 != dst%4:
                    continue
                lane = 18+8*link+4*int(src>dst)+worker%4
                self.assertLess(lane,42)
                self.assertNotIn(lane,lanes)
                lanes.add(lane)
                item = min(src%4,2)*4+worker%4
                endpoints.setdefault((src,dst,lane,item),[]).append(rank)
                if rank==dst:
                    rows[item]+=1
            np.testing.assert_array_equal(rows, np.ones(12))
        self.assertEqual(len(endpoints),8*8)
        for (src,dst,_,_),ends in endpoints.items():
            self.assertEqual(sorted(ends),sorted([src,dst]))

if __name__=="__main__":
    unittest.main()
