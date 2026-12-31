"""Offline layout and host dispatch regressions. No NPU execution."""
import ast
from contextlib import nullcontext
from pathlib import Path
import re
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent


class Native8(TestCase):
    def test_tp8_packet_chunks(self):
        tree = ast.parse((ROOT / 'engine/a3_tp8.py').read_text(encoding='utf8'))
        cls = next(x for x in tree.body if getattr(x, 'name', '') == 'TargetTP')
        run = next(x for x in cls.body if getattr(x, 'name', '') == 'run')
        ns = dict(torch=Obj(bfloat16='bf16', long='long', float32='float',
                            cat=lambda parts: sum(parts)))
        exec(compile(ast.Module(body=[run], type_ignores=[]), 'tp8', 'exec'), ns)
        class Field:
            def __init__(self, n, width, dtype):
                self.shape, self.dtype = (n, width), dtype
            def size(self, dim):
                return self.shape[dim]
            def split(self, limit):
                n, width = self.shape
                return [Field(min(limit, n-i), width, self.dtype) for i in range(0, n, limit)]
        def put(i, x, ids, weights, y):
            chunks.append(x.size(0))
            return x.size(0)
        for kernel in (False, True):
            target = Obj(kernel=kernel, pure_prefill=True, remote=False, pure_prefill_layer=put)
            target.run = ns['run'].__get__(target)
            for n in range(1, 18):
                chunks = []
                x = Field(n, 5120, 'bf16')
                self.assertEqual(target.run(None, 0, x, Field(n, 6, 'long'), Field(n, 6, 'float'), x), n)
                self.assertEqual(chunks, [8]*(n//8) + ([n%8] if n%8 else []))

    def test_verify_eight_commit_limit(self):
        tree = ast.parse((ROOT / 'engine/a3_stream.py').read_text(encoding='utf8'))
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Stream')
        verify = next(x for x in cls.body if getattr(x, 'name', '') == 'verify_eight')
        block = MagicMock()
        for native_commit in (False, True):
            env = {'K7_COMMIT8': str(int(native_commit))}
            ns = dict(os=Obj(getenv=env.get))
            exec(compile(ast.Module(body=[verify], type_ignores=[]), 'stream', 'exec'), ns)
            for mode, width in [('full', 8), ('lazy', 8), ('single', 6)]:
                for remaining in range(1, 10):
                    m = MagicMock()
                    m.vocab_seed = False
                    m.plan40.sweep_mode = mode
                    m.plan40.last_sweeps = 1
                    m.journal8.return_value = (None, None)
                    commit = m.commit_native8 if native_commit else m.plan40.commit8
                    # Simulate all seven proposals matching. The caller supplies the limit.
                    def accept(*args):
                        packet = MagicMock()
                        packet.cpu.return_value.tolist.return_value = [args[-1], *range(8)]
                        return packet
                    commit.side_effect = accept
                    result = ns['verify_eight'](m, block, 64, 64 + remaining)
                    self.assertEqual(len(result), min(remaining, width), (mode, remaining))

    def test_peer_routes(self):
        code = (ROOT / 'csrc/a3/mixed.asc').read_text(encoding='utf8')
        blocks = int(re.search(r'fp4_chain<true><<<(\d+),0,st>>>', code)[1])
        lanes = blocks * int(re.search(r'lane=block_idx\*(\d+)\+asc_get_sub_block_id', code)[1])
        stride = int(re.search(r'row=lane;row<plan->offset\[plan->count\];row\+=(\d+)', code)[1])
        self.assertEqual(lanes, 36)
        for count in range(49):
            slots = [i for lane in range(lanes) for i in range(lane, count, stride)]
            self.assertEqual(sorted(slots), list(range(count)))

    def test_host_dispatch(self):
        # Execute the actual host methods with fake tensors and launch callbacks.
        tree = ast.parse((ROOT / 'engine/a3_target40.py').read_text(encoding='utf8'))
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Target40')
        cls.body = [x for x in cls.body if getattr(x, 'name', '') in ('run8', 'launch_tile')]
        ns = dict(torch=Obj(npu=Obj(device=nullcontext)))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), 'target40', 'exec'), ns)
        p = ns['Target40']()
        p.native8 = True
        p.model = Obj(cfg=Obj(max_seq_len=512, engram_layer_ids=[]),
                      inputs=MagicMock(), state={i: (None, None, None) for i in (2, 8, 14)})
        p.segments = {-1: (MagicMock(),)}
        p.e8 = []
        p.h8, p.tile_inputs, p.out8, p.gates8, p.tap8 = [MagicMock() for _ in range(5)]
        p.leader_submissions, p.sweep_log = 0, []
        calls = []
        workers = [(i, lambda i=i: calls.append(i)) for i in range(1, 8)]
        leader = lambda: calls.append(0)
        p.chain = Obj(split_graphs={41: (workers, leader)}, split_workers={40: workers},
                      split_leaders={41: leader})
        for graph, pos in [(True, 64), (False, 65)]:
            p.chain.use_split_graphs = graph
            p.run8(None, pos, None, None, None)
        self.assertEqual(calls, [1,2,3,4,5,6,7,0] * 2)
        self.assertEqual(p.sweep_log, [1, 1])
        with self.assertRaises(ValueError):
            p.launch_tile(81)
        launch = p.launch_tile
        p.launch_tile = lambda n: (launch(n), launch(n))
        with self.assertRaisesRegex(RuntimeError, 'got 2'):
            p.run8(None, 66, None, None, None)
