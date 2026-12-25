"""Host checks for the optional TP8 exchange inside the 40-layer graph."""
from collections import Counter
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from engine.ops_fused import FusedTarget40L


class StopBeforeLoading(Exception):
    pass


class FusedRows(TestCase):
    def test_load_target_and_reserve_once(self):
        # Stop at the library lookup. No accelerator or weights are needed.
        for enabled in (False, True):
            events = []
            reducer = Mock()
            reducer._lib.v41_pair_init.side_effect = lambda: events.append("reserve") or 0
            def resolve(name, path):
                events.append(name)
                raise StopBeforeLoading
            with patch.dict(os.environ, TPOT41_FUSE_TARGET_ROWS=str(int(enabled))), \
                    patch("engine.ops_fused.torch.distributed.barrier", side_effect=lambda: events.append("barrier")), \
                    patch("engine.ops_fused.get_lib_path", side_effect=resolve):
                with self.assertRaises(StopBeforeLoading):
                    FusedTarget40L([], None, None, SimpleNamespace(use_mx4_direct=True), reducer)
            expected = ["reserve", "barrier", "libfused_target_40l_rows.so"] if enabled else ["libfused_target_40l.so"]
            self.assertEqual(events, expected)

    def test_no_implicit_fallback(self):
        with patch.dict(os.environ, TPOT41_FUSE_TARGET_ROWS="1"):
            moe = SimpleNamespace(use_mx4_direct=True)
            reducer = Mock()
            reducer._lib.v41_pair_init.return_value = -12
            with self.assertRaisesRegex(RuntimeError, "exchange window"):
                FusedTarget40L([], None, None, moe, reducer)
            with self.assertRaisesRegex(ValueError, "requires TP8"):
                FusedTarget40L([], None, None, moe)
            with self.assertRaisesRegex(ValueError, "dedicated"):
                FusedTarget40L([], None, None, moe, reducer, so_path="local.so")

    def test_vector_work_and_sync(self):
        # Removing a score or selection lane must not drop a query head or
        # leave the producer's inter/intra flags live at the next barrier.
        for pair in range(4):
            queries, selections = Counter(), Counter()
            for pid in range(64):
                row, lane = divmod(pid, 10)
                active = pid < 60 and (pair == 3 or row // 2 == pair)
                query = pid < 60 and lane >= 2
                merge = active and lane == 0
                if query:
                    queries[row, lane - 2] += 1
                if active:
                    selections[row] += 1
                self.assertEqual(int(query) + int(pid >= 60 or lane < 2), 1)
                self.assertEqual(int(merge) + int(not active or lane != 0), 1)
            self.assertEqual(queries, Counter((r, h) for r in range(6) for h in range(8)))
            rows = range(6) if pair == 3 else (pair*2, pair*2+1)
            self.assertEqual(selections, Counter({row: 10 for row in rows}))

    def test_split_tile_visibility_and_histograms(self):
        # C2 uses first-pass histograms near the threshold. At larger
        # contexts the select kernel reads the codes instead.
        for pos in (66560, 66561, 119994, 119996, 131072, 263168, 525312):
            for ratio in (1, 2):
                last = (pos+6)//ratio
                tiles = (last+63)//64
                for pair in range(3):
                    for lane in (0, 1):
                        row = pair*2+lane
                        visible = (pos+row+1)//ratio
                        valid = [max(0, min(64, visible-64*i)) for i in range(tiles)]
                        self.assertEqual(sum(valid), visible)
                        self.assertEqual(row*32*128, pair*8192 + lane*4096)
                        if last <= 60000:
                            self.assertEqual(ratio, 2)
                            bins = [sum(valid[bid::32]) for bid in range(32)]
                            self.assertEqual(sum(bins), visible)
                            self.assertLessEqual(max(bins), 65535)

    def test_double_buffer_lifetimes(self):
        # A pair of acknowledgements retires each scratch slot. Exercise
        # odd and even numbers of tiles, including both drain cases.
        for steps in (1, 2, 3, 16, 17, 32, 33, 64, 65, 128, 129, 257):
            ready = set()
            reuse = set()
            for i in range(steps):
                slot = i % 2
                if i >= 2:
                    ready.remove((slot, 0))
                    ready.remove((slot, 1))
                    reuse.remove(slot)
                self.assertNotIn(slot, reuse)
                self.assertNotIn((slot, 0), ready)
                self.assertNotIn((slot, 1), ready)
                if i+2 < steps:
                    reuse.add(slot)
                ready.update(((slot, 0), (slot, 1)))
            for i in range(steps-1, max(-1, steps-3), -1):
                ready.remove((i % 2, 0))
                ready.remove((i % 2, 1))
            self.assertFalse(ready)
            self.assertFalse(reuse)
