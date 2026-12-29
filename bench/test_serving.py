"""Serving chooses only the validated TP8 graph and reachable gates."""
import unittest
from unittest.mock import patch

from engine.index_options import FOUR, IndexOptions, four_kernel_defaults


def resolve(capacity=526848, **env):
    before = dict(env)
    with four_kernel_defaults(env) as compatible:
        if compatible:
            assert all(env[k] == v for k, v in FOUR.items())
        mode = IndexOptions.read(env, serving_capacity=capacity if compatible else None)
    assert env == before
    return mode


class Serving(unittest.TestCase):
    def test_default_graph_and_capacity(self):
        self.assertEqual(resolve(), IndexOptions("shared", 132096, False, "off", 263168))
        for capacity in (17920, 65536, 132096, 1048576):
            o = resolve(capacity)
            self.assertEqual((o.candidate, o.history), ("off", "off"))
        for capacity in (133120, 262144, 263168):
            o = resolve(capacity)
            self.assertEqual((o.candidate, o.history), ("shared", "off"))
        self.assertEqual(resolve(524288), resolve())

    def test_explicit_off_and_experimental_paths(self):
        for env in (dict(TPOT41_FUSE_TARGET_ROWS="1"), dict(TPOT41_INDEX_PREFILL="1"),
                    dict(TPOT41_INDEX_KEYS="off"), dict(TPOT41_FUSE_TARGET_40L="0"),
                    dict(TPOT41_BACKEND="acc-a5"), dict(TPOT41_ACC_A5_OPS="spec"),
                    dict(TPOT41_DRAFT_L0_LUT="0"), dict(TPOT41_TARGET_L0_LUT="0"),
                    dict(TPOT41_HC_SHARD="moe"), dict(TPOT41_MOE_FP32_FN="0"),
                    dict(TPOT41_MOE_MX8_SHARED="0")):
            o = resolve(**env)
            self.assertEqual((o.candidate, o.history), ("off", "off"))
        self.assertEqual(resolve(TPOT41_INDEX_KEYS="l24").history, "off")
        self.assertEqual(resolve(TPOT41_INDEX_HISTORY="off"), IndexOptions("shared",132096,False))
        self.assertEqual(resolve(TPOT41_INDEX_HISTORY="c2", TPOT41_HISTORY_MIN_POS="131072")
                         .history_position, 131072)
        with self.assertRaises(ValueError):
            resolve(TPOT41_FUSE_TARGET_ROWS="1", TPOT41_INDEX_HISTORY="all")

    def test_constructor_and_failed_startup_restore_environment(self):
        from engine import TPOTEngine
        import os
        with patch.dict(os.environ, {"OTHER": "keep"}, clear=True), patch.object(
                TPOTEngine, "_initialize", side_effect=RuntimeError("test")) as init:
            with self.assertRaisesRegex(RuntimeError, "test"):
                TPOTEngine("model")
            init.assert_called_once_with("model", 526848, resolve())
            self.assertEqual(dict(os.environ), {"OTHER": "keep"})
