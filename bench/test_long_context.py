"""Host checks for full user context plus the model's permanent base prefix."""
from pathlib import Path
import re
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from engine.backbone import Attention


class LongContext(TestCase):
    def test_metadata_and_reserved_decode(self):
        src = Path(__file__).resolve().parents[1] / "csrc" / "attn_indexed.asc"
        stride = int(re.search(r"kIndexedMetaStride = (\d+)u", src.read_text(encoding="utf8"))[1])
        self.assertGreaterEqual(stride, 448 + 1048576 // 8)
        cap = 526336
        positions = np.arange(1024, cap-8+1)
        for ratio in (1, 2):
            tiles = ((positions + 6)//ratio + 63)//64
            self.assertLessEqual(int(tiles.max())*64, cap//ratio)
            self.assertLessEqual(int(tiles.max())*8 + 448, stride)
        self.assertEqual((cap-8-1024-524288)//6, 169)

    def test_bulk_query_groups(self):
        g = torch.Generator().manual_seed(7)
        a = object.__new__(Attention)
        a.c = NS(index_n_heads=32, index_head_dim=8, candidate_block_size=8,
                 candidate_source_layer=20, candidate_topk_blocks=256, index_topk=128)
        a.w = {"indexer.weights_proj.weight": torch.randn(32, 8, generator=g)}
        a.table = torch.zeros(2048)
        x = torch.randn(1, 128, 8, generator=g)
        q = torch.randn(1, 128, 32*8, generator=g)
        a.shared = {}
        for layer, ratio in ((2, 2), (20, 1), (24, 1)):
            a.layer, a.r = layer, ratio
            keys = torch.randn(1, 4352//ratio, 8, generator=g)
            with patch("engine.backbone._rotate", lambda q, t: q), patch("engine.backbone._quant", lambda q, *a: q):
                a.c.bulk_prefix = False
                reference = a._select(x, q, 4224, keys)
                a.c.bulk_prefix = True
                trial = a._select(x, q, 4224, keys)
                self.assertTrue(torch.equal(trial, reference))
