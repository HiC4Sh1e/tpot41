"""Speculative decode, Input Engram, mHC Engram boundary, Vocab, and Epilogue megakernels."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace
import torch

from .backend import get_lib_path
from .comm import DirectReduce, WORLD
from .ops_attn import pack_codes_scales_nz, pack_fn_dual, quantize_e4m3_e8m0

_PTR = ctypes.c_void_p
D = 5120


@torch.no_grad()
def _pack_wkv_3200x6144_nz(codes: torch.Tensor, s: torch.Tensor, block: int) -> torch.Tensor:
    rows, k = codes.shape
    if block == 32:
        scales_32 = s.unsqueeze(1).expand(rows // 32, 32, k // 32).reshape(rows, k // 32)
    elif block == 128:
        scales_32 = s.unsqueeze(1).unsqueeze(3).expand(rows // 128, 128, k // 128, 4).reshape(rows, k // 32)
    else:
        raise ValueError(f"unsupported WKV block size {block}")

    def _pack_wave_quarters(c_sl: torch.Tensor, s_sl: torch.Tensor, w_tn: int) -> torch.Tensor:
        w_nt = c_sl.shape[0] // w_tn
        w_n16 = w_tn // 16
        bt = c_sl.reshape(w_nt, w_n16, 16, 24, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(w_nt, 4, 6 * w_tn * 256)
        st = (
            s_sl.reshape(w_nt, w_n16, 16, 24, 4, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(w_nt, 4, 6 * ((w_tn * 256) // 32))
        )
        wb_off = 4096 if w_tn == 80 else 3072
        st_pad = torch.nn.functional.pad(st, (0, wb_off - st.shape[-1]), value=127) if wb_off > st.shape[-1] else st
        return torch.cat([st_pad, bt], dim=-1).permute(1, 0, 2).contiguous()

    w0 = _pack_wave_quarters(codes[0:1024], scales_32[0:1024], 64).view(-1)
    w1 = _pack_wave_quarters(codes[1024:2048], scales_32[1024:2048], 64).view(-1)
    w2_80 = _pack_wave_quarters(codes[2048:2688], scales_32[2048:2688], 80).view(4, -1)
    w2_64 = _pack_wave_quarters(codes[2688:3200], scales_32[2688:3200], 64).view(4, -1)
    w2 = torch.cat([w2_80, w2_64], dim=1).contiguous().view(-1)
    return torch.cat([w0, w1, w2], dim=0).contiguous()


@torch.no_grad()
def pack_head_bf16_nz(weight: torch.Tensor, tn: int = 32) -> torch.Tensor:
    """Pack [N, K] BF16 LM head into [N // tn, K // 16, tn // 16, 16, 16] contiguous NZ BF16."""
    n, k = weight.shape
    assert n % tn == 0 and k % 16 == 0, f"head shape {(n, k)} incompatible with tn={tn}"
    w = weight.to(torch.bfloat16).contiguous()
    nt, n16, k16 = n // tn, tn // 16, k // 16
    return w.reshape(nt, n16, 16, k16, 16).permute(0, 3, 1, 2, 4).contiguous()


@torch.no_grad()
def pack_head_mx8(weight: torch.Tensor, tn: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    dev = weight.device
    n, k = weight.shape
    n_pad = ((n + tn - 1) // tn) * tn
    w_pad = weight.cpu().float().contiguous()
    if n_pad != n:
        w_pad = torch.cat([w_pad, torch.zeros((n_pad - n, k), dtype=torch.float32)], dim=0)
    raw, scales = quantize_e4m3_e8m0(w_pad)
    nt, kt, n16 = n_pad // tn, k // 256, tn // 16
    b_mx = raw.reshape(nt, n16, 16, kt, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous().view(nt, kt * tn * 256)
    sb_mx = scales.reshape(nt, n16, 16, kt, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous().view(nt, kt * (tn * 256) // 32)
    packed = torch.cat([sb_mx, b_mx], dim=1).to(dev).contiguous()
    return packed, packed[:, : sb_mx.size(1)]


@torch.no_grad()
def quantize_e2m1_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = x.float().contiguous().unflatten(-1, (-1, 32))
    mag = y.abs()
    peak = mag.amax(-1, keepdim=True).clamp_min_(1.0e-10)
    p_div6 = (peak * 0.1666666567325592).view(torch.int32)
    exps = ((p_div6 + 0x7FFFFF) >> 23).clamp(1, 254)
    inv_s = ((254 - exps) << 23).view(torch.float32)
    u = mag * inv_s
    c = torch.zeros_like(u, dtype=torch.uint8)
    for thresh, val in ((0.25, 1), (0.75, 2), (1.25, 3), (1.75, 4), (2.50, 5), (3.50, 6), (5.00, 7)):
        c = torch.where(u >= thresh, torch.tensor(val, dtype=torch.uint8), c)
    sgn = ((y.view(torch.int32) >> 28) & 8).to(torch.uint8)
    nib = (c | sgn).reshape(x.shape[0], x.shape[1] // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return packed, exps.squeeze(-1).to(torch.uint8).contiguous()


@torch.no_grad()
def pack_head_mx4(weight: torch.Tensor, tn: int = 32, tk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    dev = weight.device
    n, k = weight.shape
    n_pad = ((n + tn - 1) // tn) * tn
    w_pad = weight.cpu().float().contiguous()
    if n_pad != n:
        w_pad = torch.cat([w_pad, torch.zeros((n_pad - n, k), dtype=torch.float32)], dim=0)
    raw, scales = quantize_e2m1_e8m0(w_pad)
    nt, steps, kblks, n16 = n_pad // tn, k // tk, tk // 64, tn // 16
    b_mx = raw.reshape(nt, tn, steps, kblks, 32).permute(0, 2, 3, 1, 4).contiguous().view(nt, steps * tn * tk // 2)
    sb_mx = (
        scales.reshape(nt, n16, 16, steps, kblks, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(nt, steps * (tn * tk) // 32)
    )
    packed = torch.cat([sb_mx, b_mx], dim=1).to(dev).contiguous()
    return packed, packed[:, : sb_mx.size(1)]


class InputEngram:
    """Fused 5-in-1 Input Engram + Sharded Vocab Embed + MXFP8 WKV + MTE AllGather Megakernel."""

    def __init__(self, hash_state, engrams: list, shard_embed: torch.Tensor, vocab_start: int, reducer: DirectReduce):
        path = get_lib_path("libinput.so")
        self.lib = ctypes.CDLL(str(path))
        u32 = ctypes.c_uint32
        i32 = ctypes.c_int32
        self.lib.ag_input_ws_bytes.argtypes = []
        self.lib.ag_input_ws_bytes.restype = u32
        self.lib.ag_input_engram_mega_mte.argtypes = [
            _PTR, _PTR, _PTR, _PTR,
            _PTR, _PTR, _PTR,
            _PTR, _PTR, _PTR, _PTR, _PTR, _PTR,
            _PTR,
            _PTR, _PTR, _PTR, _PTR,
            _PTR, _PTR, _PTR,
            _PTR, _PTR, _PTR, _PTR,
            _PTR,
            u32, u32, u32,
            i32, i32, u32, u32,
            i32, i32, u32, u32,
            u32, i32, u32,
            u32, ctypes.POINTER(_PTR), _PTR,
        ]
        self.lib.ag_input_engram_mega_mte.restype = ctypes.c_int

        self.rank, self.windows = reducer.windows()
        self.hash_state = hash_state
        self.g0, self.g1 = engrams
        self.shard_embed = shard_embed
        self.vocab_start = int(vocab_start)
        dev = shard_embed.device

        packed_banks = []
        for e in engrams:
            raw, scale = e.mx_weight
            n, k = raw.shape
            block = k // scale.shape[1]
            rows = n // WORLD
            start = self.rank * rows
            codes = raw[start : start + rows].contiguous()
            s = scale[start // block : (start + rows) // block].contiguous()
            packed_banks.append(_pack_wkv_3200x6144_nz(codes, s, block))
            e.mx_weight = None
        self.b0, self.b1 = packed_banks
        self.n_local = 3200
        self.ws = torch.zeros(int(self.lib.ag_input_ws_bytes()), dtype=torch.uint8, device=dev)
        self.hist_scratch = torch.empty((1, 3), dtype=torch.int64, device=dev)
        self.out_assembled = torch.empty((2, 6, 1, WORLD * self.n_local), dtype=torch.bfloat16, device=dev)
        self.h_out = torch.empty((6, 1, 4, D), dtype=torch.bfloat16, device=dev)
        self.pre_out = torch.empty((6, 1, 4), dtype=torch.float32, device=dev)

    def __call__(self, ids_1x6: torch.Tensor):
        ids_c = ids_1x6.contiguous()
        hs = self.hash_state
        g0, g1 = self.g0, self.g1
        g0_rows, g1_rows = int(g0.rows), int(g1.rows)
        g0_span = (g0_rows + WORLD - 1) // WORLD
        g1_span = (g1_rows + WORLD - 1) // WORLD
        stream = int(torch.npu.current_stream(ids_c.device).npu_stream)

        rc = self.lib.ag_input_engram_mega_mte(
            ids_c.data_ptr(), hs.table.data_ptr(),
            hs.history.data_ptr(), self.hist_scratch.data_ptr(),
            hs.limbs.data_ptr(), hs.moduli.data_ptr(), hs.origins.data_ptr(),
            g0.table.data_ptr(), g0.scales.data_ptr(),
            g1.table.data_ptr(), g1.scales.data_ptr(),
            g0.lut.data_ptr(), g0.scale_lut.data_ptr(),
            self.shard_embed.data_ptr(),
            self.b0.data_ptr(), 0, self.b1.data_ptr(), 0,
            self.out_assembled.data_ptr(), self.h_out.data_ptr(), self.pre_out.data_ptr(),
            0, 0, 0, 0,
            self.ws.data_ptr(),
            1, 6, self.n_local,
            int(g0.start), int(g0.end), g0_rows, g0_span,
            int(g1.start), int(g1.end), g1_rows, g1_span,
            1 if g0.quant else 0, self.vocab_start, int(self.shard_embed.size(0)),
            int(self.rank), self.windows, stream,
        )
        if rc != 0:
            raise RuntimeError(f"ag_input_engram_mega_mte failed ({rc})")
        return self.out_assembled.unbind(0), self.h_out, self.pre_out


class HcBoundary:
    """Native Dual-BF16 Cube mHC Engram boundary runner (used on Layer 1 & Layer 14 during T=6 decode)."""

    def __init__(self, layers: list, device: torch.device):
        path = get_lib_path("libhc.so")
        self.lib = ctypes.CDLL(str(path))
        u32, f32 = ctypes.c_uint32, ctypes.c_float
        self.fn_engram = self.lib.run_ag_hc_boundary_cube_engram
        self.fn_engram.argtypes = [_PTR] * 17 + [u32, u32, u32, f32, f32, u32, _PTR]
        self.fn_engram.restype = ctypes.c_int

        self.tmp = torch.empty((26624,), device=device, dtype=torch.float32)
        for dec_layer in layers:
            if dec_layer.engram is not None:
                dec_layer.a._fn_dual = pack_fn_dual(dec_layer.a.fn)
                dec_layer.a._engram_bufs = SimpleNamespace(
                    res=torch.empty((6, 1, 4, D), dtype=torch.bfloat16, device=device),
                    y=torch.empty((6, 1, D), dtype=torch.bfloat16, device=device),
                    nxt=torch.empty((6, 1, 4), dtype=torch.float32, device=device),
                    post=torch.empty((6, 1, 4), dtype=torch.float32, device=device),
                    comb=torch.empty((6, 1, 4, 4), dtype=torch.float32, device=device),
                )

    def prepare_after_engram(
        self,
        hc,
        h: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        pre: torch.Tensor,
        engram,
        projected_kv: torch.Tensor,
    ):
        x_in, post_in, comb_in = (t.contiguous() for t in pending)
        h_c, pre_c, kv_c = h.contiguous(), pre.contiguous(), projected_kv.contiguous()
        b = hc._engram_bufs
        x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0
        stream = int(torch.npu.current_stream(h_c.device).npu_stream)
        rc = self.fn_engram(
            h_c.data_ptr(), pre_c.data_ptr(), hc._fn_dual.data_ptr(),
            x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr(),
            b.res.data_ptr(), self.tmp.data_ptr(),
            hc.base.data_ptr(), hc.scale.data_ptr(), hc.norm.data_ptr(),
            b.y.data_ptr(), b.nxt.data_ptr(), b.post.data_ptr(), b.comb.data_ptr(),
            kv_c.data_ptr(), engram.weight.contiguous().data_ptr(),
            6, 1, x_is_fp32, float(hc.eps), float(hc.rms_eps), int(hc.rounds), stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_hc_boundary_cube_engram failed ({rc})")
        return b.res, b.y, b.nxt, b.post, b.comb


class SpecOps:
    """Native Speculative Bookends: GraphJournal, DraftTail, VerifierEpilogue, SeedMX8, VocabTop1/Pick."""

    def __init__(self, model, draft, reducer: DirectReduce):
        self.rank, self.windows = reducer.windows()
        dev = model.device
        u32, f32, i32 = ctypes.c_uint32, ctypes.c_float, ctypes.c_int
        win_p = ctypes.POINTER(_PTR)

        # 1. libvocab.so (top1 + pick for prefill anchor)
        self.vocab_lib = ctypes.CDLL(str(get_lib_path("libvocab.so")))
        self.vocab_lib.ag_vocab_top1_ws_bytes.argtypes = []
        self.vocab_lib.ag_vocab_top1_ws_bytes.restype = u32
        self.vocab_lib.ag_vocab_head_top1.argtypes = [_PTR, _PTR, _PTR, _PTR, u32, u32, u32, u32, _PTR]
        self.vocab_lib.ag_vocab_head_top1.restype = i32
        self.vocab_lib.ag_vocab_head_top1_nz32.argtypes = [_PTR, _PTR, _PTR, _PTR, u32, u32, u32, u32, _PTR]
        self.vocab_lib.ag_vocab_head_top1_nz32.restype = i32
        self.vocab_lib.ag_vocab_pick.argtypes = [_PTR, _PTR, u32, _PTR]
        self.vocab_lib.ag_vocab_pick.restype = i32
        self.top1_ws = torch.zeros(int(self.vocab_lib.ag_vocab_top1_ws_bytes()), dtype=torch.uint8, device=dev)

        # 2. libspec.so (graph_journal + seed_dynamic_mx8 + seed_dynamic_mx8_tp8)
        self.spec_lib = ctypes.CDLL(str(get_lib_path("libspec.so")))
        self.spec_lib.run_ag_graph_journal.argtypes = [_PTR] * 15 + [u32, u32, u32, u32, u32, _PTR]
        self.spec_lib.run_ag_graph_journal.restype = i32
        self.spec_lib.run_ag_seed_dynamic_mx8.argtypes = [_PTR] * 20 + [u32, f32, u32, u32, u32, _PTR]
        self.spec_lib.run_ag_seed_dynamic_mx8.restype = i32
        self.spec_lib.run_ag_seed_dynamic_mx8_tp8.argtypes = [_PTR] * 20 + [u32, f32, u32, u32, u32, u32, win_p, _PTR]
        self.spec_lib.run_ag_seed_dynamic_mx8_tp8.restype = i32

        # 3. libepilogue.so (draft_tail_mte + verifier_epilogue_mte)
        self.epi_lib = ctypes.CDLL(str(get_lib_path("libepilogue.so")))
        self.epi_lib.ag_epilogue_ws_bytes.argtypes = []
        self.epi_lib.ag_epilogue_ws_bytes.restype = u32
        self.epi_lib.run_ag_draft_tail_mte.argtypes = (
            [_PTR] * 16 + [u32, u32, u32, u32, f32, u32, u32, u32] + [u32, win_p, _PTR]
        )
        self.epi_lib.run_ag_draft_tail_mte.restype = i32
        self.epi_lib.run_ag_verifier_epilogue_mte.argtypes = (
            [_PTR] * 34 + [u32, u32, u32, f32, u32, u32, u32, u32, u32, u32] + [u32, win_p, _PTR]
        )
        self.epi_lib.run_ag_verifier_epilogue_mte.restype = i32
        self.epi_ws = torch.zeros(int(self.epi_lib.ag_epilogue_ws_bytes()), dtype=torch.uint8, device=dev)
        self.prev_cursor = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._fused_pairs_lib = None

        # Pack Exact Full-Vocab NZ BF16 head (default TPOT41_HEAD_BF16=1) or legacy MX4/MX8 head + BF16 Markov head + MXFP8 DSpark seed weights
        self.use_head_bf16 = os.environ.get("TPOT41_HEAD_BF16", "1") == "1"
        self.use_head_mx4 = (not self.use_head_bf16) and (os.environ.get("TPOT41_HEAD_MX4", "1") == "1")
        self.n_vocab = int(model.head.size(0))
        if self.use_head_bf16:
            self.head_bf16_nz = pack_head_bf16_nz(model.head, tn=32)
            self.head_b_mx = self.head_bf16_nz
            self.head_sb_mx = self.head_bf16_nz
            # Replace raw ND model.head with NZ view so prefill vocab_top1 uses NZ32 & ~44 MB+ HBM is freed!
            model.head = self.head_bf16_nz.view(self.n_vocab, D)
        elif self.use_head_mx4:
            self.head_bf16_nz = None
            self.head_b_mx, self.head_sb_mx = pack_head_mx4(model.head)
        else:
            self.head_bf16_nz = None
            self.head_b_mx, self.head_sb_mx = pack_head_mx8(model.head)
        mh = draft.markov_head
        self.markov_head_bf16 = torch.zeros((16384, 256), dtype=torch.bfloat16, device=dev)
        self.markov_head_bf16[: mh.size(0)].copy_(mh.to(torch.bfloat16))

        wm_local = draft.main_proj[self.rank * 640 : (self.rank + 1) * 640].cpu()
        c_wm_tp8, s_wm_tp8 = quantize_e4m3_e8m0(wm_local)
        self.b_wm_tp8, self.sb_wm_tp8 = (t.to(dev) for t in pack_codes_scales_nz(c_wm_tp8, s_wm_tp8, 32))
        c_wk, s_wk = quantize_e4m3_e8m0(draft.seed_wkv.cpu())
        self.b_wk, self.sb_wk = (t.to(dev) for t in pack_codes_scales_nz(c_wk, s_wk, 48))

        self.seed_scratch = dict(
            a_x=torch.zeros((60, 4096), device=dev, dtype=torch.uint8),
            sa_x=torch.full((60, 128), 127, device=dev, dtype=torch.uint8),
            main_f32=torch.empty((6, D), device=dev, dtype=torch.float32),
            a_main=torch.zeros((20, 4096), device=dev, dtype=torch.uint8),
            sa_main=torch.full((20, 128), 127, device=dev, dtype=torch.uint8),
            sa_tmp=torch.full((6, 2560), 127, device=dev, dtype=torch.uint8),
            kv_f32=torch.empty((6, 1536), device=dev, dtype=torch.float32),
        )

    def vocab_top1(self, x_f32: torch.Tensor, head_bf16: torch.Tensor, offset: int) -> torch.Tensor:
        b, d = x_f32.shape
        out = x_f32.new_empty((b, 2), dtype=torch.float32)
        stream = int(torch.npu.current_stream(x_f32.device).npu_stream)
        if self.head_bf16_nz is not None and head_bf16.data_ptr() == self.head_bf16_nz.data_ptr() and d == D:
            rc = self.vocab_lib.ag_vocab_head_top1_nz32(
                x_f32.data_ptr(), head_bf16.data_ptr(), out.data_ptr(), self.top1_ws.data_ptr(),
                int(b), int(head_bf16.size(0)), int(d), int(offset), stream,
            )
        else:
            rc = self.vocab_lib.ag_vocab_head_top1(
                x_f32.data_ptr(), head_bf16.data_ptr(), out.data_ptr(), self.top1_ws.data_ptr(),
                int(b), int(head_bf16.size(0)), int(d), int(offset), stream,
            )
        if rc != 0:
            raise RuntimeError(f"ag_vocab_head_top1 failed ({rc})")
        return out

    def vocab_pick(self, recv_pairs: torch.Tensor) -> torch.Tensor:
        b = recv_pairs.size(0) // WORLD
        out = recv_pairs.new_empty((b,), dtype=torch.long)
        stream = int(torch.npu.current_stream(recv_pairs.device).npu_stream)
        rc = self.vocab_lib.ag_vocab_pick(recv_pairs.data_ptr(), out.data_ptr(), int(b), stream)
        if rc != 0:
            raise RuntimeError(f"ag_vocab_pick failed ({rc})")
        return out

    def graph_journal_backup(
        self,
        journal,
        history: torch.Tensor,
        dummy_ids: torch.Tensor,
        cursor: torch.Tensor,
        keep: torch.Tensor,
        rope_table: torch.Tensor,
        rope_window: torch.Tensor,
        tails: torch.Tensor,
        *,
        start_pos: int,
        stop: int,
    ) -> None:
        stream = int(torch.npu.current_stream(journal.rings.device).npu_stream)
        rc = self.spec_lib.run_ag_graph_journal(
            journal.rings.data_ptr(), journal.bank.data_ptr(), journal.log.data_ptr(),
            history.data_ptr(), journal.history.data_ptr(), journal.table.data_ptr(),
            dummy_ids.data_ptr(), cursor.data_ptr(), keep.data_ptr(),
            rope_table.data_ptr(), rope_window.data_ptr(),
            tails.data_ptr(), tails.data_ptr(), tails.data_ptr(),
            tails.data_ptr(), int(dummy_ids.size(1)), int(journal.cap), int(start_pos), int(stop),
            0, stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_graph_journal failed ({rc})")

    def draft_tail(
        self,
        draft,
        h: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        anchor_token: torch.Tensor,
        proposed_buf: torch.Tensor,
        out_block_buf: torch.Tensor,
    ) -> None:
        n_vocab = int(draft.model.head.size(0))
        x_is_fp32 = 1 if x.dtype == torch.float32 else 0
        embed_is_fp32 = 1 if draft.markov_embed.dtype == torch.float32 else 0
        stream = int(torch.npu.current_stream(h.device).npu_stream)
        rc = self.epi_lib.run_ag_draft_tail_mte(
            h.contiguous().data_ptr(), x.contiguous().data_ptr(),
            post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
            pre.contiguous().data_ptr(), draft.norm.contiguous().data_ptr(),
            self.head_b_mx.data_ptr(), self.head_sb_mx.data_ptr(),
            anchor_token.contiguous().data_ptr(),
            draft.markov_embed.contiguous().data_ptr(),
            self.markov_head_bf16.data_ptr(),
            proposed_buf.data_ptr(), out_block_buf.data_ptr(), 0, 0,
            self.epi_ws.data_ptr(),
            5, 5, 1, x_is_fp32, float(draft.stages[-1].f.rms_eps),
            n_vocab, int(self.rank * n_vocab), embed_is_fp32,
            int(self.rank), self.windows, stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_draft_tail_mte failed ({rc})")

    def verifier_epilogue(
        self,
        model,
        journal,
        h: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        block: torch.Tensor,
        target_buf: torch.Tensor,
        cursor: torch.Tensor,
        keep: torch.Tensor,
        accepted: torch.Tensor,
        token: torch.Tensor,
        words: torch.Tensor,
        history: torch.Tensor,
        pair_inputs: list[torch.Tensor],
        tails: torch.Tensor,
        *,
        start_pos: int,
        stop: int,
        prev_cursor_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prev_cur = self.prev_cursor if prev_cursor_out is None else prev_cursor_out
        n_vocab = int(model.head.size(0))
        x_is_fp32 = 1 if x.dtype == torch.float32 else 0
        x2, x8, x14 = (t.contiguous() for t in pair_inputs)
        stream = int(torch.npu.current_stream(h.device).npu_stream)
        rc = self.epi_lib.run_ag_verifier_epilogue_mte(
            h.contiguous().data_ptr(), x.contiguous().data_ptr(),
            post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
            pre.contiguous().data_ptr(), model.norm.contiguous().data_ptr(),
            self.head_b_mx.data_ptr(), self.head_sb_mx.data_ptr(), model.head.contiguous().data_ptr(),
            block.contiguous().data_ptr(), target_buf.data_ptr(),
            0, 0, 0,
            cursor.data_ptr(), keep.data_ptr(), accepted.data_ptr(),
            0, prev_cur.data_ptr(),
            journal.rings.data_ptr(), journal.bank.data_ptr(), journal.log.data_ptr(),
            history.data_ptr(), journal.history.data_ptr(), journal.table.data_ptr(),
            x2.data_ptr(), x8.data_ptr(), x14.data_ptr(), tails.data_ptr(),
            token.data_ptr(), words.data_ptr(), 0, 0,
            self.epi_ws.data_ptr(),
            6, 1, x_is_fp32, float(model.layers[-1].f.rms_eps),
            n_vocab, int(self.rank * n_vocab),
            int(journal.cap), int(start_pos), int(stop), 1,
            int(self.rank), self.windows, stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_verifier_epilogue_mte failed ({rc})")
        return prev_cur

    def seed_dynamic(self, draft, hidden: torch.Tensor, prev_cursor: torch.Tensor, keep: torch.Tensor, *, start_pos: int, stop: int) -> None:
        st = self.seed_scratch
        stream = int(torch.npu.current_stream(hidden.device).npu_stream)
        rc = self.spec_lib.run_ag_seed_dynamic_mx8_tp8(
            hidden.data_ptr(),
            self.b_wm_tp8.data_ptr(), self.sb_wm_tp8.data_ptr(), draft.main_norm.data_ptr(),
            self.b_wk.data_ptr(), self.sb_wk.data_ptr(), draft.seed_norm.data_ptr(), draft.table.data_ptr(),
            draft.stages[0].ring.data_ptr(), draft.stages[1].ring.data_ptr(), draft.stages[2].ring.data_ptr(),
            st["a_x"].data_ptr(), st["sa_x"].data_ptr(), st["main_f32"].data_ptr(),
            st["a_main"].data_ptr(), st["sa_main"].data_ptr(), st["sa_tmp"].data_ptr(), st["kv_f32"].data_ptr(),
            prev_cursor.data_ptr(), keep.data_ptr(),
            int(hidden.size(1)), float(draft.c.norm_eps), 1, int(start_pos), int(stop),
            int(self.rank), self.windows, stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_seed_dynamic_mx8_tp8 failed ({rc})")

    def _get_fused_pairs_lib(self):
        if self._fused_pairs_lib is None:
            u32, i32, f32 = ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
            win_p = ctypes.POINTER(_PTR)
            lib = ctypes.CDLL(str(get_lib_path("libfused_bookend_pairs.so")))
            lib.run_ag_fused_verifier_seed_mte.argtypes = (
                [_PTR] * 34 + [_PTR] * 18
                + [u32, u32, u32, f32, u32, u32, u32, u32, u32, u32, f32, u32]
                + [u32, win_p, _PTR]
            )
            lib.run_ag_fused_verifier_seed_mte.restype = ctypes.c_int
            lib.run_ag_fused_draft_tail_input_mte.argtypes = (
                [_PTR] * 16 + [_PTR] * 17
                + [u32, u32, u32, u32, f32, u32, u32, u32]
                + [i32, u32, u32, i32, u32, u32, i32, i32]
                + [u32, win_p, _PTR]
            )
            lib.run_ag_fused_draft_tail_input_mte.restype = ctypes.c_int
            self._fused_pairs_lib = lib
        return self._fused_pairs_lib

    def fused_verifier_seed(
        self,
        model,
        draft,
        journal,
        h: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        block: torch.Tensor,
        target_buf: torch.Tensor,
        cursor: torch.Tensor,
        keep: torch.Tensor,
        accepted: torch.Tensor,
        token: torch.Tensor,
        words: torch.Tensor,
        history: torch.Tensor,
        pair_inputs: list[torch.Tensor],
        tails: torch.Tensor,
        seed_hidden: torch.Tensor,
        *,
        start_pos: int,
        stop: int,
        prev_cursor_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prev_cur = self.prev_cursor if prev_cursor_out is None else prev_cursor_out
        lib = self._get_fused_pairs_lib()
        st = self.seed_scratch
        n_vocab = int(model.head.size(0))
        x_is_fp32 = 1 if x.dtype == torch.float32 else 0
        x2, x8, x14 = (t.contiguous() for t in pair_inputs)
        stream = int(torch.npu.current_stream(h.device).npu_stream)
        rc = lib.run_ag_fused_verifier_seed_mte(
            h.contiguous().data_ptr(), x.contiguous().data_ptr(),
            post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
            pre.contiguous().data_ptr(), model.norm.contiguous().data_ptr(),
            self.head_b_mx.data_ptr(), self.head_sb_mx.data_ptr(), model.head.contiguous().data_ptr(),
            block.contiguous().data_ptr(), target_buf.data_ptr(),
            0, 0, 0,
            cursor.data_ptr(), keep.data_ptr(), accepted.data_ptr(),
            0, prev_cur.data_ptr(),
            journal.rings.data_ptr(), journal.bank.data_ptr(), journal.log.data_ptr(),
            history.data_ptr(), journal.history.data_ptr(), journal.table.data_ptr(),
            x2.data_ptr(), x8.data_ptr(), x14.data_ptr(), tails.data_ptr(),
            token.data_ptr(), words.data_ptr(), 0, 0,
            self.epi_ws.data_ptr(),
            seed_hidden.contiguous().data_ptr(),
            self.b_wm_tp8.data_ptr(), self.sb_wm_tp8.data_ptr(), draft.main_norm.data_ptr(),
            self.b_wk.data_ptr(), self.sb_wk.data_ptr(), draft.seed_norm.data_ptr(), draft.table.data_ptr(),
            draft.stages[0].ring.data_ptr(), draft.stages[1].ring.data_ptr(), draft.stages[2].ring.data_ptr(),
            st["a_x"].data_ptr(), st["sa_x"].data_ptr(), st["main_f32"].data_ptr(),
            st["a_main"].data_ptr(), st["sa_main"].data_ptr(), st["sa_tmp"].data_ptr(), st["kv_f32"].data_ptr(),
            6, 1, x_is_fp32, float(model.layers[-1].f.rms_eps),
            n_vocab, int(self.rank * n_vocab),
            int(journal.cap), int(start_pos), int(stop), 1,
            float(draft.c.norm_eps), 1,
            int(self.rank), self.windows, stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_fused_verifier_seed_mte failed ({rc})")
        return prev_cur

    def fused_draft_tail_input(
        self,
        draft,
        input_engram: InputEngram,
        h: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        anchor_token: torch.Tensor,
        proposed_buf: torch.Tensor,
        out_block_buf: torch.Tensor,
    ):
        lib = self._get_fused_pairs_lib()
        hs = input_engram.hash_state
        g0, g1 = input_engram.g0, input_engram.g1
        g0_rows, g1_rows = int(g0.rows), int(g1.rows)
        g0_span = (g0_rows + WORLD - 1) // WORLD
        g1_span = (g1_rows + WORLD - 1) // WORLD
        n_vocab = int(draft.model.head.size(0))
        x_is_fp32 = 1 if x.dtype == torch.float32 else 0
        embed_is_fp32 = 1 if draft.markov_embed.dtype == torch.float32 else 0
        stream = int(torch.npu.current_stream(h.device).npu_stream)
        rc = lib.run_ag_fused_draft_tail_input_mte(
            h.contiguous().data_ptr(), x.contiguous().data_ptr(),
            post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
            pre.contiguous().data_ptr(), draft.norm.contiguous().data_ptr(),
            self.head_b_mx.data_ptr(), self.head_sb_mx.data_ptr(),
            anchor_token.contiguous().data_ptr(),
            draft.markov_embed.contiguous().data_ptr(),
            self.markov_head_bf16.data_ptr(),
            proposed_buf.data_ptr(), out_block_buf.data_ptr(), 0, 0,
            self.epi_ws.data_ptr(),
            hs.table.data_ptr(),
            hs.history.data_ptr(), input_engram.hist_scratch.data_ptr(),
            hs.limbs.data_ptr(), hs.moduli.data_ptr(), hs.origins.data_ptr(),
            g0.table.data_ptr(), g0.scales.data_ptr(),
            g1.table.data_ptr(), g1.scales.data_ptr(),
            input_engram.shard_embed.data_ptr(),
            input_engram.b0.data_ptr(), input_engram.b1.data_ptr(),
            input_engram.out_assembled.data_ptr(), input_engram.h_out.data_ptr(), input_engram.pre_out.data_ptr(),
            input_engram.ws.data_ptr(),
            5, 5, 1, x_is_fp32, float(draft.stages[-1].f.rms_eps),
            n_vocab, int(self.rank * n_vocab), embed_is_fp32,
            int(g0.start), g0_rows, g0_span,
            int(g1.start), g1_rows, g1_span,
            input_engram.vocab_start, int(input_engram.shard_embed.size(0)),
            int(self.rank), self.windows, stream,
        )
        if rc != 0:
            raise RuntimeError(f"run_ag_fused_draft_tail_input_mte failed ({rc})")
        return input_engram.out_assembled.unbind(0), input_engram.h_out, input_engram.pre_out
