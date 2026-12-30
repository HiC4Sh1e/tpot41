"""Speculative decode, Input Engram, Vocab, and Epilogue megakernels."""
from __future__ import annotations

import ctypes
import os
import torch
import torch.distributed as dist

from .backend import get_lib_path
from .comm import DirectReduce, WORLD
from .ops_attn import pack_codes_scales_nz, quantize_e4m3_e8m0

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
    """Pack [N, K] LM head into Draft-only contiguous MXFP8 [nt, sb_bytes + b_bytes]."""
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
    """Pack [N, K] LM head into Draft-only contiguous K1-MXFP4 [nt, sb_bytes + b_bytes]."""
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


class SpecOps:
    """Native Speculative Bookends: DraftTail, VerifierEpilogue, SeedMX8, VocabTop1/Pick."""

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
        if hasattr(self.vocab_lib, "ag_vocab_head_top1_mx8"):
            self.vocab_lib.ag_vocab_head_top1_mx8.argtypes = [_PTR, _PTR, _PTR, _PTR, u32, u32, u32, u32, _PTR]
            self.vocab_lib.ag_vocab_head_top1_mx8.restype = i32
        self.vocab_lib.ag_vocab_pick.argtypes = [_PTR, _PTR, u32, _PTR]
        self.vocab_lib.ag_vocab_pick.restype = i32
        self.top1_ws = torch.zeros(int(self.vocab_lib.ag_vocab_top1_ws_bytes()), dtype=torch.uint8, device=dev)

        # 2. libspec.so (seed_dynamic_mx8_tp8)
        self.spec_lib = ctypes.CDLL(str(get_lib_path("libspec.so")))
        self.spec_lib.run_ag_seed_dynamic_mx8_tp8.argtypes = [_PTR] * 20 + [u32, f32, u32, u32, u32, u32, win_p, _PTR]
        self.spec_lib.run_ag_seed_dynamic_mx8_tp8.restype = i32

        # 3. libepilogue.so (draft_tail_mte{,_mx8,_mx4} + verifier_epilogue_mte)
        self.epi_lib = ctypes.CDLL(str(get_lib_path("libepilogue.so")))
        self.epi_lib.ag_epilogue_ws_bytes.argtypes = []
        self.epi_lib.ag_epilogue_ws_bytes.restype = u32
        _draft_tail_argtypes = (
            [_PTR] * 16 + [u32, u32, u32, u32, f32, u32, u32, u32] + [u32, win_p, _PTR]
        )
        for _fn_name in ("run_ag_draft_tail_mte", "run_ag_draft_tail_mte_mx8", "run_ag_draft_tail_mte_mx4"):
            _fn = getattr(self.epi_lib, _fn_name)
            _fn.argtypes = _draft_tail_argtypes
            _fn.restype = i32
        _draft_tail_topk_argtypes = (
            [_PTR] * 16 + [u32, u32, u32, u32, f32, u32, u32, u32, u32] + [u32, win_p, _PTR]
        )
        for _fn_name in (
            "run_ag_draft_tail_mte_topk",
            "run_ag_draft_tail_mte_topk_mx8",
            "run_ag_draft_tail_mte_topk_mx4",
        ):
            _fn = getattr(self.epi_lib, _fn_name)
            _fn.argtypes = _draft_tail_topk_argtypes
            _fn.restype = i32
        self.epi_lib.run_ag_verifier_epilogue_mte.argtypes = (
            [_PTR] * 34 + [u32, u32, u32, f32, u32, u32, u32, u32, u32, u32] + [u32, win_p, _PTR]
        )
        self.epi_lib.run_ag_verifier_epilogue_mte.restype = i32
        self.epi_ws = torch.zeros(int(self.epi_lib.ag_epilogue_ws_bytes()), dtype=torch.uint8, device=dev)
        self.prev_cursor = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._fused_pairs_lib = None

        # Auto-align Target Full-Vocab LM Head precision with compiled V41_LM_HEAD_PREC (0=BF16, 1=MXFP8).
        self.lm_head_prec = int(getattr(reducer, "build_config", {}).get("lm_head_prec", 0))
        draft_head_mode = os.environ.get("TPOT41_DRAFT_HEAD_MODE", "mx8").strip().lower()
        if draft_head_mode not in ("mx4", "mx8", "bf16"):
            raise ValueError(f"Unsupported TPOT41_DRAFT_HEAD_MODE={draft_head_mode!r}; expected 'mx4', 'mx8', or 'bf16'")
        self.draft_head_mode = draft_head_mode
        self.n_vocab = int(model.head.size(0))
        self.head_bf16_nz: torch.Tensor | None = None
        self.w_lm_mx8: torch.Tensor | None = None
        self.ws_lm_mx8: torch.Tensor | None = None

        if self.lm_head_prec == 1:
            # Online-quantize Target LM Head into 85.3 MB/card MXFP8 NZ (zero extra disk weight files!).
            self.w_lm_mx8, self.ws_lm_mx8 = pack_head_mx8(model.head, tn=32)
            self.head_b_mx, self.head_sb_mx = self.w_lm_mx8, self.ws_lm_mx8
            if draft_head_mode == "mx8":
                # Share the exact same 85.3 MB MXFP8 weight buffer between Target & Draft!
                self.draft_head_b, self.draft_head_sb = self.w_lm_mx8, self.ws_lm_mx8
            elif draft_head_mode == "mx4":
                self.draft_head_b, self.draft_head_sb = pack_head_mx4(model.head, tn=32, tk=512)
            else:
                self.head_bf16_nz = pack_head_bf16_nz(model.head, tn=32)
                self.draft_head_b, self.draft_head_sb = self.head_bf16_nz, self.head_bf16_nz
            # Free 165.5 MB/card BF16 head weight & route prefill vocab_top1 to ag_vocab_head_top1_mx8!
            model.head = self.w_lm_mx8.view(self.n_vocab, -1)
        else:
            self.head_bf16_nz = pack_head_bf16_nz(model.head, tn=32)
            self.head_b_mx = self.head_bf16_nz
            self.head_sb_mx = self.head_bf16_nz
            if draft_head_mode == "mx4":
                self.draft_head_b, self.draft_head_sb = pack_head_mx4(model.head, tn=32, tk=512)
            elif draft_head_mode == "mx8":
                self.draft_head_b, self.draft_head_sb = pack_head_mx8(model.head, tn=32)
            else:
                self.draft_head_b, self.draft_head_sb = self.head_bf16_nz, self.head_bf16_nz
            # Replace raw ND model.head with NZ view so prefill vocab_top1 uses NZ32 & ~44 MB+ HBM is freed!
            model.head = self.head_bf16_nz.view(self.n_vocab, D)
        mh = draft.markov_head
        self.markov_head_bf16 = torch.zeros((16384, 256), dtype=torch.bfloat16, device=dev)
        self.markov_head_bf16[: mh.size(0)].copy_(mh.to(torch.bfloat16))

        markov_topk = int(os.environ.get("TPOT41_DRAFT_MARKOV_TOPK", "0"))
        if markov_topk not in (0, 64, 128, 256):
            raise ValueError(f"Unsupported TPOT41_DRAFT_MARKOV_TOPK={markov_topk}; expected 0, 64, 128, or 256")
        self.draft_markov_topk = markov_topk
        self.draft_markov_k_per_rank = markov_topk // WORLD if markov_topk > 0 else 0
        self.markov_head_full_bf16: torch.Tensor | None = None
        if markov_topk > 0:
            mh_bf16 = mh.to(torch.bfloat16).contiguous()
            rows_per_rank, mh_dim = mh_bf16.shape
            if dist.is_initialized() and dist.get_world_size() == WORLD:
                full = mh_bf16.new_empty(rows_per_rank * WORLD, mh_dim)
                # Chunked <=32 MiB/call all_gather so HCCL stays on AIV channels (zero AICPU_TS timeout!)
                chunk_rows = max(1, (4 * 1024 * 1024) // (mh_dim * 2))
                buf = mh_bf16.new_empty(WORLD, chunk_rows, mh_dim)
                for r0 in range(0, rows_per_rank, chunk_rows):
                    r1 = min(r0 + chunk_rows, rows_per_rank)
                    n = r1 - r0
                    dst = buf if n == chunk_rows else mh_bf16.new_empty(WORLD, n, mh_dim)
                    dist.all_gather_into_tensor(dst, mh_bf16[r0:r1].contiguous())
                    for rk in range(WORLD):
                        full[rk * rows_per_rank + r0 : rk * rows_per_rank + r1].copy_(dst[rk])
                self.markov_head_full_bf16 = full.contiguous()
            else:
                self.markov_head_full_bf16 = mh_bf16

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
        if (
            self.lm_head_prec == 1
            and self.w_lm_mx8 is not None
            and head_bf16.data_ptr() == self.w_lm_mx8.data_ptr()
            and d == D
            and hasattr(self.vocab_lib, "ag_vocab_head_top1_mx8")
        ):
            rc = self.vocab_lib.ag_vocab_head_top1_mx8(
                x_f32.data_ptr(), head_bf16.data_ptr(), out.data_ptr(), self.top1_ws.data_ptr(),
                int(b), int(head_bf16.size(0)), int(d), int(offset), stream,
            )
        elif self.head_bf16_nz is not None and head_bf16.data_ptr() == self.head_bf16_nz.data_ptr() and d == D:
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
        if self.draft_markov_topk > 0 and self.markov_head_full_bf16 is not None:
            fn = (
                self.epi_lib.run_ag_draft_tail_mte_topk_mx4
                if self.draft_head_mode == "mx4"
                else (
                    self.epi_lib.run_ag_draft_tail_mte_topk_mx8
                    if self.draft_head_mode == "mx8"
                    else self.epi_lib.run_ag_draft_tail_mte_topk
                )
            )
            rc = fn(
                h.contiguous().data_ptr(), x.contiguous().data_ptr(),
                post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
                pre.contiguous().data_ptr(), draft.norm.contiguous().data_ptr(),
                self.draft_head_b.data_ptr(), self.draft_head_sb.data_ptr(),
                anchor_token.contiguous().data_ptr(),
                draft.markov_embed.contiguous().data_ptr(),
                self.markov_head_full_bf16.data_ptr(),
                proposed_buf.data_ptr(), out_block_buf.data_ptr(), 0, 0,
                self.epi_ws.data_ptr(),
                5, 5, 1, x_is_fp32, float(draft.stages[-1].f.rms_eps),
                n_vocab, int(self.rank * n_vocab), embed_is_fp32, int(self.draft_markov_k_per_rank),
                int(self.rank), self.windows, stream,
            )
        else:
            fn = (
                self.epi_lib.run_ag_draft_tail_mte_mx4
                if self.draft_head_mode == "mx4"
                else (self.epi_lib.run_ag_draft_tail_mte_mx8 if self.draft_head_mode == "mx8" else self.epi_lib.run_ag_draft_tail_mte)
            )
            rc = fn(
                h.contiguous().data_ptr(), x.contiguous().data_ptr(),
                post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
                pre.contiguous().data_ptr(), draft.norm.contiguous().data_ptr(),
                self.draft_head_b.data_ptr(), self.draft_head_sb.data_ptr(),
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
            _fused_draft_argtypes = (
                [_PTR] * 16 + [_PTR] * 17
                + [u32, u32, u32, u32, f32, u32, u32, u32]
                + [i32, u32, u32, i32, u32, u32, i32, i32]
                + [u32, win_p, _PTR]
            )
            for _fn_name in (
                "run_ag_fused_draft_tail_input_mte",
                "run_ag_fused_draft_tail_input_mte_mx8",
                "run_ag_fused_draft_tail_input_mte_mx4",
            ):
                _fn = getattr(lib, _fn_name)
                _fn.argtypes = _fused_draft_argtypes
                _fn.restype = ctypes.c_int
            _fused_draft_topk_argtypes = (
                [_PTR] * 16 + [_PTR] * 17
                + [u32, u32, u32, u32, f32, u32, u32, u32, u32]
                + [i32, u32, u32, i32, u32, u32, i32, i32]
                + [u32, win_p, _PTR]
            )
            for _fn_name in (
                "run_ag_fused_draft_tail_input_mte_topk",
                "run_ag_fused_draft_tail_input_mte_topk_mx8",
                "run_ag_fused_draft_tail_input_mte_topk_mx4",
            ):
                _fn = getattr(lib, _fn_name)
                _fn.argtypes = _fused_draft_topk_argtypes
                _fn.restype = ctypes.c_int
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
        if self.draft_markov_topk > 0 and self.markov_head_full_bf16 is not None:
            fn = (
                lib.run_ag_fused_draft_tail_input_mte_topk_mx4
                if self.draft_head_mode == "mx4"
                else (
                    lib.run_ag_fused_draft_tail_input_mte_topk_mx8
                    if self.draft_head_mode == "mx8"
                    else lib.run_ag_fused_draft_tail_input_mte_topk
                )
            )
            rc = fn(
                h.contiguous().data_ptr(), x.contiguous().data_ptr(),
                post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
                pre.contiguous().data_ptr(), draft.norm.contiguous().data_ptr(),
                self.draft_head_b.data_ptr(), self.draft_head_sb.data_ptr(),
                anchor_token.contiguous().data_ptr(),
                draft.markov_embed.contiguous().data_ptr(),
                self.markov_head_full_bf16.data_ptr(),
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
                n_vocab, int(self.rank * n_vocab), embed_is_fp32, int(self.draft_markov_k_per_rank),
                int(g0.start), g0_rows, g0_span,
                int(g1.start), g1_rows, g1_span,
                input_engram.vocab_start, int(input_engram.shard_embed.size(0)),
                int(self.rank), self.windows, stream,
            )
        else:
            fn = (
                lib.run_ag_fused_draft_tail_input_mte_mx4
                if self.draft_head_mode == "mx4"
                else (
                    lib.run_ag_fused_draft_tail_input_mte_mx8
                    if self.draft_head_mode == "mx8"
                    else lib.run_ag_fused_draft_tail_input_mte
                )
            )
            rc = fn(
                h.contiguous().data_ptr(), x.contiguous().data_ptr(),
                post.contiguous().data_ptr(), comb.contiguous().data_ptr(),
                pre.contiguous().data_ptr(), draft.norm.contiguous().data_ptr(),
                self.draft_head_b.data_ptr(), self.draft_head_sb.data_ptr(),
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
