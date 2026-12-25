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
