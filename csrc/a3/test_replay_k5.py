"""CPU tests for the cross-device trace protocol."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from replay_k5 import collect, compare, digest, kv_digest


class ReplayTest(unittest.TestCase):
    def test_wrap_and_base(self):
        rings = torch.arange(128).reshape(1,1,128,1).expand(40,1,128,512).bfloat16()
        ids = list(range(1151))
        def stream(suffix, max_new_tokens):
            self.assertEqual(suffix, ids[1024:])
            self.assertEqual(max_new_tokens, 4)
            yield [1], False, None
            yield [2,3,4], True, None
        engine = SimpleNamespace(start_pos=1024, stop_pos=1280, generate_stream=stream,
                                 journal=SimpleNamespace(rings=rings))
        result = collect(engine, ids, 4, True)
        self.assertEqual(result["prefix_sha256"], digest(ids))
        values = kv_digest(rings.roll(1,2), 0, 3)
        self.assertEqual(result["kv_sha256"], [values])
        line = "prefix sha256 "+digest(ids)+"\nkv sha256 1151 3 "+" ".join(values)
        log = SimpleNamespace(read_text=lambda **kwargs: line)
        with patch("audit_context.audit", return_value=([1,2,3,4],[3])):
            compare(log, result, 1151, 4, 5)
            result["kv_sha256"][0][29] = "00"*32
            with self.assertRaisesRegex(ValueError, "1151, 29"):
                compare(log, result, 1151, 4, 5)
        engine.stop_pos = 1155
        with self.assertRaisesRegex(ValueError, "truncated"):
            collect(engine, ids, 4)


if __name__ == "__main__":
    unittest.main()
