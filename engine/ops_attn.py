"""Fused Stage-0 mHC + Native MXFP8 Attention operators (Normal, Indexed, and DSpark Draft)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace
import torch

from .backend import get_lib_path
from .comm import DirectReduce

D = 5120


def quantize_e4m3_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = x.float().contiguous().unflatten(-1, (-1, 32))
    mag = y.abs()
    peak = mag.amax(-1, keepdim=True).clamp_min_(1.0e-4).view(torch.int32)
    scale = (peak >> 23) - 8 + ((peak & 0x7FFFFF) > 0x600000).int()
    bits = mag.view(torch.int32)
    nearest = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    normal = nearest - ((scale - 7) << 3)
    spacing = ((scale - 9) << 23).view(torch.float32)
    small = (mag / spacing).round().int()
    code = torch.where((bits >> 23) < scale - 6, small, normal)
    sign = (y.view(torch.int32) >> 24) & 128
    return (code | sign).to(torch.uint8).reshape_as(x), scale.squeeze(-1).to(torch.uint8)


@torch.no_grad()
def pack_codes_scales_nz(raw: torch.Tensor, scales: torch.Tensor, tn: int) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = raw.shape
    nt, kt, n16 = n // tn, k // 256, tn // 16
    b = raw.reshape(nt, n16, 16, kt, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous()
    sb = scales.reshape(nt, n16, 16, kt, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
    return b, sb


@torch.no_grad()
def pack_mx8_weight(w: torch.Tensor, tn: int) -> tuple[torch.Tensor, torch.Tensor]:
    if w.ndim == 3 and w.size(0) == 1:
        w = w[0]
    dev = w.device
    src = w.cpu() if dev.type == "npu" else w
    raw, scales = quantize_e4m3_e8m0(src)
    b, sb = pack_codes_scales_nz(raw, scales, tn)
    return b.to(dev), sb.to(dev)


@torch.no_grad()
def pack_fn_dual(fn: torch.Tensor) -> torch.Tensor:
    hi = fn.to(torch.bfloat16)
    lo = (fn.float() - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], dim=0).contiguous()


def _pick_non_aliasing(pair: tuple[torch.Tensor, torch.Tensor] | torch.Tensor, inp: torch.Tensor | None) -> torch.Tensor:
    if inp is not None and pair[0].data_ptr() == inp.data_ptr():
        return pair[1]
    return pair[0]


class NormalAttn:
    """32-layer Normal Attention T=6 MXFP8 runner with Stage-0 mHC fusion and inline MTE AllReduce."""

    WS_BYTES = 6 * 1024 * 1024

    def __init__(self, layers: list, reducer: DirectReduce, so_path: str | Path | None = None):
        path = get_lib_path("libattn_normal.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        p, u, f = ctypes.c_void_p, ctypes.c_uint, ctypes.c_float
        self.fn_comm = self.lib.ag_run_cursor_mx8_comm
        self.fn_comm.argtypes = [p] * 18 + [u] * 4 + [f, u, u, ctypes.POINTER(p), p]
        self.fn_comm.restype = ctypes.c_int

        self.fn_hc_comm = self.lib.ag_run_hc_cursor_mx8_comm
        self.fn_hc_comm.argtypes = [
            ctypes.POINTER(p), p, u, u, u, u, u, f, u, f, f, u, u, u, ctypes.POINTER(p), p
        ]
        self.fn_hc_comm.restype = ctypes.c_int

        self.rank, self.windows = reducer.windows()
        self.stream = int(torch.npu.current_stream().npu_stream)
        dev = layers[0].attn.qkv.device
        self.ws = torch.zeros(self.WS_BYTES, dtype=torch.uint8, device=dev)

        for dec_layer in layers:
            a = dec_layer.attn
            if a.rank_indices:
                continue
            wo_a = a.wo[0] if a.wo.ndim == 3 else a.wo
            b_in, sb_in = pack_mx8_weight(a.qkv, 64)
            b_q, sb_q = pack_mx8_weight(a.w["wq_b.weight"], 128)
            b_a, sb_a = pack_mx8_weight(wo_a, 32)
            b_b, sb_b = pack_mx8_weight(a.w["wo_b.weight"], 80)
            a.raw_mx.clear()
            a._mx8 = dict(
                b_in=b_in.view(28, 20, 64 * 256),
                sb_in=sb_in.view(28, 20, (64 * 256) // 32),
                b_q=b_q.view(32, 5, 128 * 256),
                sb_q=sb_q.view(32, 5, (128 * 256) // 32),
                b_a=b_a.view(32, 16, 32 * 256),
                sb_a=sb_a.view(32, 16, (32 * 256) // 32),
                b_b=b_b.view(64, 4, 80 * 256),
                sb_b=sb_b.view(64, 4, (80 * 256) // 32),
            )
            dec_layer.a._fn_dual = pack_fn_dual(dec_layer.a.fn)
            a._hc_state = dict(
                out=torch.empty((1, 6, D), dtype=torch.float32, device=dev),
                res_out=(
                    torch.empty((6, 1, 4, D), dtype=torch.bfloat16, device=dev),
                    torch.empty((6, 1, 4, D), dtype=torch.bfloat16, device=dev),
                ),
                next_pre=(
                    torch.empty((6, 1, 4), dtype=torch.float32, device=dev),
                    torch.empty((6, 1, 4), dtype=torch.float32, device=dev),
                ),
                next_post=(
                    torch.empty((6, 1, 4), dtype=torch.float32, device=dev),
                    torch.empty((6, 1, 4), dtype=torch.float32, device=dev),
                ),
                next_comb=(
                    torch.empty((6, 1, 4, 4), dtype=torch.float32, device=dev),
                    torch.empty((6, 1, 4, 4), dtype=torch.float32, device=dev),
                ),
            )
            a._out_f32 = a._hc_state["out"]

    def run_standalone(self, attn, x: torch.Tensor, pos: int, cursor: torch.Tensor) -> torch.Tensor:
        """Run Normal Attention without Stage-0 mHC (used on Layer 1 Engram)."""
        w, mxw = attn.w, attn._mx8
        cp = attn.shared["spec_kv"] if attn.r else attn.ring
        ncp = 512 if attn.r else 0
        cp_stride = int(cp.stride(1)) if attn.r else 0
        out = attn._out_f32
        rc = self.fn_comm(
            x.data_ptr(),
            mxw["b_in"].data_ptr(), mxw["sb_in"].data_ptr(),
            w["q_norm.weight"].data_ptr(), w["kv_norm.weight"].data_ptr(),
            mxw["b_q"].data_ptr(), mxw["sb_q"].data_ptr(),
            mxw["b_a"].data_ptr(), mxw["sb_a"].data_ptr(),
            mxw["b_b"].data_ptr(), mxw["sb_b"].data_ptr(),
            attn.ring.data_ptr(), cp.data_ptr(), attn.table.data_ptr(), w["attn_sink"].data_ptr(),
            out.data_ptr(), self.ws.data_ptr(), cursor.data_ptr(),
            int(pos), int(ncp), int(cp_stride), 6, float(attn.c.norm_eps), 9,
            self.rank, self.windows, self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"NormalAttn.run_standalone failed ({rc})")
        attn.batch, attn.next_pos = 1, pos + 6
        return out

    def run_fused_hc(
        self,
        hc,
        attn,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        pos: int,
        cursor: torch.Tensor,
        *,
        tap: torch.Tensor | None = None,
        tap_index: int = 0,
    ):
        """Run fused Stage-0 mHC (MergeMode 0/1 + optional DSpark tap) + MXFP8 Normal Attention."""
        w, mxw, st = attn.w, attn._mx8, attn._hc_state
        cp = attn.shared["spec_kv"] if attn.r else attn.ring
        ncp = 512 if attn.r else 0
        cp_stride = int(cp.stride(1)) if attn.r else 0
        out = st["out"]

        h_c, pre_c = h.contiguous(), pre.contiguous()
        next_pre = _pick_non_aliasing(st["next_pre"], pre_c)
        if pending is None:
            merge_mode, x_is_fp32 = 0, 0
            x_ptr = post_ptr = comb_ptr = res_ptr = tap_ptr = 0
            res_out = h_c
            next_post, next_comb = st["next_post"][0], st["next_comb"][0]
        else:
            merge_mode = 1
            x_in, post_in, comb_in = (t.contiguous() for t in pending)
            x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0
            res_out = _pick_non_aliasing(st["res_out"], h_c)
            next_post = _pick_non_aliasing(st["next_post"], post_in)
            next_comb = _pick_non_aliasing(st["next_comb"], comb_in)
            x_ptr, post_ptr, comb_ptr, res_ptr = (
                x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr(), res_out.data_ptr()
            )
            tap_ptr = int(tap.view(-1)[tap_index * D :].data_ptr()) if tap is not None else 0

        arr = (ctypes.c_void_p * 31)(
            mxw["b_in"].data_ptr(), mxw["sb_in"].data_ptr(),
            w["q_norm.weight"].data_ptr(), w["kv_norm.weight"].data_ptr(),
            mxw["b_q"].data_ptr(), mxw["sb_q"].data_ptr(),
            mxw["b_a"].data_ptr(), mxw["sb_a"].data_ptr(),
            mxw["b_b"].data_ptr(), mxw["sb_b"].data_ptr(),
            attn.ring.data_ptr(), cp.data_ptr(), attn.table.data_ptr(), w["attn_sink"].data_ptr(),
            out.data_ptr(), self.ws.data_ptr(),
            h_c.data_ptr(), pre_c.data_ptr(), hc._fn_dual.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            hc.base.data_ptr(), hc.scale.data_ptr(), hc.norm.data_ptr(),
            res_ptr, 0, tap_ptr,
            next_pre.data_ptr(), next_post.data_ptr(), next_comb.data_ptr(),
        )
        rc = self.fn_hc_comm(
            arr, cursor.data_ptr(), int(pos), int(ncp), int(cp_stride), 6, int(merge_mode),
            float(attn.c.norm_eps), int(x_is_fp32), float(hc.eps), float(hc.rms_eps),
            int(hc.rounds), 9, self.rank, self.windows, self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"NormalAttn.run_fused_hc failed ({rc})")
        attn.batch, attn.next_pos = 1, pos + 6
        return res_out, out, next_pre, next_post, next_comb

    def run_fused_hc_engram(
        self,
        hc,
        attn,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        engram,
        projected_kv: torch.Tensor,
        pos: int,
        cursor: torch.Tensor,
    ):
        """Run fused Stage-0 Engram + mHC (MergeMode=2) + MXFP8 Normal Attention (Layer 1)."""
        w, mxw, st = attn.w, attn._mx8, attn._hc_state
        cp = attn.shared["spec_kv"] if attn.r else attn.ring
        ncp = 512 if attn.r else 0
        cp_stride = int(cp.stride(1)) if attn.r else 0
        out = st["out"]

        h_c, pre_c, kv_c = h.contiguous(), pre.contiguous(), projected_kv.contiguous()
        x_in, post_in, comb_in = (t.contiguous() for t in pending)
        x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0
        res_out = _pick_non_aliasing(st["res_out"], h_c)
        next_pre = _pick_non_aliasing(st["next_pre"], pre_c)
        next_post = _pick_non_aliasing(st["next_post"], post_in)
        next_comb = _pick_non_aliasing(st["next_comb"], comb_in)

        arr = (ctypes.c_void_p * 33)(
            mxw["b_in"].data_ptr(), mxw["sb_in"].data_ptr(),
            w["q_norm.weight"].data_ptr(), w["kv_norm.weight"].data_ptr(),
            mxw["b_q"].data_ptr(), mxw["sb_q"].data_ptr(),
            mxw["b_a"].data_ptr(), mxw["sb_a"].data_ptr(),
            mxw["b_b"].data_ptr(), mxw["sb_b"].data_ptr(),
            attn.ring.data_ptr(), cp.data_ptr(), attn.table.data_ptr(), w["attn_sink"].data_ptr(),
            out.data_ptr(), self.ws.data_ptr(),
            h_c.data_ptr(), pre_c.data_ptr(), hc._fn_dual.data_ptr(),
            x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr(),
            hc.base.data_ptr(), hc.scale.data_ptr(), hc.norm.data_ptr(),
            res_out.data_ptr(), 0, 0,
            next_pre.data_ptr(), next_post.data_ptr(), next_comb.data_ptr(),
            kv_c.data_ptr(), engram.weight.contiguous().data_ptr(),
        )
        rc = self.fn_hc_comm(
            arr, cursor.data_ptr(), int(pos), int(ncp), int(cp_stride), 6, 2,
            float(attn.c.norm_eps), int(x_is_fp32), float(hc.eps), float(hc.rms_eps),
            int(hc.rounds), 9, self.rank, self.windows, self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"NormalAttn.run_fused_hc_engram failed ({rc})")
        attn.batch, attn.next_pos = 1, pos + 6
        return res_out, out, next_pre, next_post, next_comb


def _try_pack_raw_mx8(
    raw_mx: dict, names: tuple[str, ...], expected_shape: tuple[int, int], tn: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not raw_mx or not all(f"{nm}.raw" in raw_mx and f"{nm}.raw_scale" in raw_mx for nm in names):
        return None
    raws, scs = [], []
    for nm in names:
        r = raw_mx[f"{nm}.raw"].to(dev)
        s = raw_mx[f"{nm}.raw_scale"].to(dev)
        bn = r.size(0) // s.size(0)
        if bn not in (32, 128) or r.shape != (s.size(0) * bn, s.size(1) * bn):
            return None
        s32 = s.repeat_interleave(bn, dim=0)
        if bn != 32:
            s32 = s32.repeat_interleave(bn // 32, dim=1)
        raws.append(r)
        scs.append(s32)
    raw_cat = raws[0].contiguous() if len(raws) == 1 else torch.cat(raws, dim=0).contiguous()
    sc_cat = scs[0].contiguous() if len(scs) == 1 else torch.cat(scs, dim=0).contiguous()
    if raw_cat.shape != expected_shape:
        return None
    b, sb = pack_codes_scales_nz(raw_cat, sc_cat, tn)
    return b.view(raw_cat.size(0) // tn, raw_cat.size(1) // 256, tn * 256), sb.view(
        raw_cat.size(0) // tn, raw_cat.size(1) // 256, (tn * 256) // 32
    )


class IndexedAttn:
    """8-layer Indexed Attention T=6 MXFP8 runner (L2, 8, 14, 20, 24, 28, 32, 36)."""

    MXWS_BYTES = 512 * 1024
    MXWS_SA_WOB_OFF = 392 * 1024
    paired = frozenset()
    wide = False
    local_variant = 0

    def prepare_pairs(self, model, reducer):
        """Collective, called once before capturing experimental graphs."""
        import torch.distributed as dist
        from .megamla import SOURCES, pack_partner, validate_config
        validate_config(model.c)
        self.fn_pair = self.lib.run_megamla_v3
        self.fn_pair.argtypes = [*self.fn_hc_comm.argtypes, ctypes.c_uint32]
        self.fn_pair.restype = ctypes.c_int
        if reducer._lib.v41_pair_init() != 0:
            raise RuntimeError("cannot reserve MegaMLA mailbox")
        dist.barrier()
        for i in SOURCES:
            a = model.layers[i].attn
            a._paired_weights, a._paired_sink = pack_partner(a, self.rank)
            a._state["paired_q"] = a.ring.new_zeros((12, 16, 512))
            if not self.rank % 2:
                # The original graph still owns its buffers. Use a separate
                # workspace for PV's two residual pairs and the two O groups.
                st = a._state
                st["wide"] = dict(mx_ws=st["mx_ws"].repeat(2),
                                  p_bf16=st["p_bf16"].new_empty((30, 32, 128)),
                                  part_acc=st["part_acc"].new_empty((30, 32, 512)),
                                  part_ml=st["part_ml"].new_empty((2, 30, 16)))
        torch.npu.synchronize()
        dist.barrier()

    def __init__(self, layers: list, reducer: DirectReduce, so_path: str | Path | None = None):
        path = get_lib_path("libattn_indexed.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        p, u, f = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float

        self.fn_comm = self.lib.run_indexed_cursor_mx8_comm
        self.fn_comm.argtypes = [p] * 48 + [u, u, u, f, u, u, u] + [p] * 8 + [p]
        self.fn_comm.restype = ctypes.c_int

        self.fn_hc_comm = self.lib.run_indexed_hc_cursor_mx8_comm
        self.fn_hc_comm.argtypes = [p] * 62 + [u, u, u, f, u, u, u, f, f, u, u] + [p] * 8 + [p]
        self.fn_hc_comm.restype = ctypes.c_int

        self.fn_hc_engram_comm = self.lib.run_indexed_hc_engram_cursor_mx8_comm
        self.fn_hc_engram_comm.argtypes = [p] * 64 + [u, u, u, f, u, u, u, f, f, u, u] + [p] * 8 + [p]
        self.fn_hc_engram_comm.restype = ctypes.c_int

        self.rank, arr = reducer.windows()
        self.win_tuple = tuple(arr[i] for i in range(8))
        self.stream = int(torch.npu.current_stream().npu_stream)

        dev = layers[0].attn.qkv.device
        max_seq = max(int(layers[0].attn.c.max_seq_len), 17920)
        full_pad = ((max_seq + 511) // 512) * 512
        # Add +512 (+2 KiB) row stride padding to prevent 6-way L2 cache-set & HBM bank aliasing at power-of-2 512K
        max_codes_pad = full_pad + 512
        shared_score_scratch = torch.empty((32, 2, 192, 64), device=dev, dtype=torch.float32)
        shared_codes = torch.empty((6, max_codes_pad), device=dev, dtype=torch.int32)
        shared_hist_gm = torch.empty((6, 10, 544), device=dev, dtype=torch.int32)
        if max_seq > 526336:
            raise ValueError("indexed attention supports at most 512K + 2048 positions")
        if not hasattr(self.lib, "indexed_meta_stride") or self.lib.indexed_meta_stride() != 66560:
            raise RuntimeError("incompatible indexed metadata stride, rebuild with bash csrc/build.sh")
        shared_meta_gm = torch.empty((6, self.lib.indexed_meta_stride()), device=dev, dtype=torch.int32)
        shared_allowed = torch.empty((6, max_codes_pad // 8), device=dev, dtype=torch.int32)

        for dec_layer in layers:
            a = dec_layer.attn
            if not a.rank_indices:
                continue
            source = a.r if a.produce else 0
            ratio = 2 if source == 2 else 1
            pad = (full_pad // ratio) + 512

            wo_a = a.wo[0] if a.wo.ndim == 3 else a.wo
            raw_mx = a.raw_mx
            b_qkv, sb_qkv = _try_pack_raw_mx8(raw_mx, ("wq_a", "wkv"), tuple(a.qkv.shape), 64, dev) or tuple(
                t.view(a.qkv.size(0) // 64, a.qkv.size(1) // 256, -1) for t in pack_mx8_weight(a.qkv, 64)
            )
            b_jq, sb_jq = _try_pack_raw_mx8(raw_mx, ("wq_b", "indexer.wq_b"), tuple(a.joint_q.shape), 128, dev) or tuple(
                t.view(a.joint_q.size(0) // 128, a.joint_q.size(1) // 256, -1) for t in pack_mx8_weight(a.joint_q, 128)
            )
            b_wa, sb_wa = _try_pack_raw_mx8(raw_mx, ("wo_a",), tuple(wo_a.shape), 32, dev) or tuple(
                t.view(wo_a.size(0) // 32, wo_a.size(1) // 256, -1) for t in pack_mx8_weight(wo_a, 32)
            )
            wob = a.w["wo_b.weight"]
            b_wb, sb_wb = _try_pack_raw_mx8(raw_mx, ("wo_b",), tuple(wob.shape), 80, dev) or tuple(
                t.view(wob.size(0) // 80, wob.size(1) // 256, -1) for t in pack_mx8_weight(wob, 80)
            )
            comp_mx8 = None
            if source == 1:
                cw = a.w["compressor.wkv.weight"]
                res = _try_pack_raw_mx8(raw_mx, ("compressor.wkv",), tuple(cw.shape), 16, dev) or pack_mx8_weight(cw, 16)
                comp_mx8 = torch.cat([res[0].reshape(-1), res[1].reshape(-1)], dim=0).contiguous()
            elif source == 2:
                res = _try_pack_raw_mx8(
                    raw_mx, ("compressor.wkv", "compressor.wgate"), tuple(a.pool.shape), 32, dev
                ) or pack_mx8_weight(a.pool, 32)
                comp_mx8 = torch.cat([res[0].reshape(-1), res[1].reshape(-1)], dim=0).contiguous()
            raw_mx.clear()

            mx_ws = torch.zeros((self.MXWS_BYTES,), device=dev, dtype=torch.uint8)
            mx_ws[self.MXWS_SA_WOB_OFF : self.MXWS_SA_WOB_OFF + 512].fill_(127)
            a._mx8 = dict(
                b_qkv=b_qkv, sb_qkv=sb_qkv, b_jq=b_jq, sb_jq=sb_jq,
                b_wa=b_wa, sb_wa=sb_wa, b_wb=b_wb, sb_wb=sb_wb, comp_mx8=comp_mx8,
            )
            a._state = dict(
                pad=pad,
                full_pad=full_pad,
                mx_ws=mx_ws,
                x_raw_16=torch.zeros((32, D), device=dev, dtype=torch.bfloat16),
                both_16=torch.empty((16, 1792), device=dev, dtype=torch.float32),
                new_kv=torch.empty((6, 512), device=dev, dtype=torch.bfloat16),
                joint_q_16=torch.empty((16, 8192), device=dev, dtype=torch.float32),
                q_rot_16=torch.zeros((6, 16, 512), device=dev, dtype=torch.bfloat16),
                iq_bf16=torch.empty((6, 4096), device=dev, dtype=torch.bfloat16),
                gain_f32=torch.empty((16, 32), device=dev, dtype=torch.float32),
                proj=torch.empty((16, 512 if source == 1 else 1024), device=dev, dtype=torch.float32),
                comp=torch.zeros((16, 512), device=dev, dtype=torch.bfloat16),
                ik_buf=torch.empty((16, 128), device=dev, dtype=torch.float32),
                score_scratch=shared_score_scratch,
                codes=shared_codes,
                hist_gm=shared_hist_gm,
                meta_gm=shared_meta_gm,
                picks=torch.empty((1, 6, 512), device=dev, dtype=torch.int32),
                picked=torch.empty((1, 6, 512, 512), device=dev, dtype=torch.bfloat16),
                kv_ring=torch.empty((6, 128, 512), device=dev, dtype=torch.bfloat16),
                p_buf=torch.empty((30, 16, 128), device=dev, dtype=torch.float32),
                p_bf16=torch.zeros((30, 16, 128), device=dev, dtype=torch.bfloat16),
                part_acc=torch.empty((30, 16, 512), device=dev, dtype=torch.float32),
                part_ml=torch.empty((30, 16), device=dev, dtype=torch.float32),
                down_f32_16=torch.empty((16, 1024), device=dev, dtype=torch.float32),
                out_f32_16=torch.empty((16, D), device=dev, dtype=torch.float32),
                allowed=shared_allowed,
                hc_tmp=torch.empty((16384,), device=dev, dtype=torch.float32),
                hc_y=torch.empty((1, 6, D), device=dev, dtype=torch.bfloat16),
                hc_res=(
                    torch.empty((6, 1, 4, D), device=dev, dtype=torch.bfloat16),
                    torch.empty((6, 1, 4, D), device=dev, dtype=torch.bfloat16),
                ),
                hc_next=(
                    torch.empty((6, 1, 4), device=dev, dtype=torch.float32),
                    torch.empty((6, 1, 4), device=dev, dtype=torch.float32),
                ),
                hc_post=(
                    torch.empty((6, 1, 4), device=dev, dtype=torch.float32),
                    torch.empty((6, 1, 4), device=dev, dtype=torch.float32),
                ),
                hc_comb=(
                    torch.empty((6, 1, 4, 4), device=dev, dtype=torch.float32),
                    torch.empty((6, 1, 4, 4), device=dev, dtype=torch.float32),
                ),
            )
            sc = dec_layer.a.scale.float().flatten()
            scale_pad = torch.zeros((8,), device=dev, dtype=torch.float32)
            scale_pad[: sc.numel()] = sc
            dec_layer.a._fn_dual = pack_fn_dual(dec_layer.a.fn)
            dec_layer.a._scale_pad = scale_pad

    def _build_args(self, attn, x_1x6: torch.Tensor, pos: int, cursor: torch.Tensor, graph_tail: torch.Tensor | None):
        c, w, shared, mxw, st = attn.c, attn.w, attn.shared, attn._mx8, attn._state
        is_pair = attn.layer in self.paired
        if is_pair:
            mxw = attn._paired_weights
            if self.wide and not self.rank % 2:
                st = {**st, **st["wide"]}
        source = attn.r if attn.produce else 0
        capacity = c.max_seq_len // attn.r
        bank = attn.kv if source else shared["latent"].as_strided((1, capacity, 512), shared["latent"].stride())
        keys = attn.keys if source else shared["keys"].as_strided((1, capacity, 128), shared["keys"].stride())
        tail = graph_tail if source == 2 else None
        if not source:
            allowed = shared["_spec_allowed"]
        else:
            allowed = st["allowed"] if source == 1 else None

        pad = st["pad"]
        scalars = (
            int(pos),
            int(source),
            int(source == 2 and (pos & 1)),
            float(c.norm_eps),
            int(pad),
            int(keys.size(1) // 64),
        )
        tensors = (
            x_1x6,
            tail,
            mxw["b_qkv"], mxw["sb_qkv"],
            w["q_norm.weight"], w["kv_norm.weight"],
            mxw["b_jq"], mxw["sb_jq"],
            w["indexer.weights_proj.weight"],
            mxw["comp_mx8"] if source else None,
            w["compressor.norm.weight"] if source else None,
            w["indexer.wk.weight"] if source else None,
            w["indexer.k_norm.weight"] if source else None,
            attn.table, bank, keys, attn.ring, attn._paired_sink if is_pair else w["attn_sink"],
            mxw["b_wa"], mxw["sb_wa"], mxw["b_wb"], mxw["sb_wb"],
            allowed,
            st["picks"], st["picked"], st["out_f32_16"], st["mx_ws"],
            st["x_raw_16"], st["both_16"], st["new_kv"], st["joint_q_16"],
            st["paired_q"] if is_pair else st["q_rot_16"], st["iq_bf16"], st["gain_f32"], st["proj"],
            st["comp"], st["ik_buf"], st["score_scratch"], st["codes"],
            st["hist_gm"], st["meta_gm"], st["kv_ring"], st["p_buf"],
            st["p_bf16"], st["part_acc"], st["part_ml"], st["down_f32_16"],
            cursor,
        )
        ptrs = tuple(None if t is None else t.data_ptr() for t in tensors)
        return source, bank, keys, allowed, ptrs, scalars

    def _finish_shared(self, attn, source: int, pos: int, bank: torch.Tensor, keys: torch.Tensor, allowed):
        st = attn._state
        width = (pos + 6) // attn.r
        if source:
            attn.shared["latent"] = bank[:1, :width]
            attn.shared["keys"] = keys[:1, :width]
        if source == 1:
            attn.shared["_spec_allowed"] = allowed
        attn.shared["picks"] = st["picks"]
        attn.shared["spec_kv"] = st["picked"]
        attn.batch, attn.next_pos = 1, pos + 6

    def run_standalone(
        self, attn, x: torch.Tensor, pos: int, cursor: torch.Tensor, graph_tail: torch.Tensor | None
    ) -> torch.Tensor:
        """Run Indexed Attention without Stage-0 mHC (used on Layer 14 Engram)."""
        source, bank, keys, allowed, attn_ptrs, scalars = self._build_args(attn, x, pos, cursor, graph_tail)
        if self.local_variant or attn.layer in self.paired:
            rc = self.fn_pair(*([None]*14), *attn_ptrs, *scalars, 0, 0., 0., 0,
                              self.rank, *self.win_tuple, self.stream, self.local_variant or int(self.wide))
        else:
            rc = self.fn_comm(*attn_ptrs, *scalars, self.rank, *self.win_tuple, self.stream)
        if rc != 0:
            raise RuntimeError(f"IndexedAttn.run_standalone failed ({rc})")
        self._finish_shared(attn, source, pos, bank, keys, allowed)
        return attn._state["out_f32_16"][:6].unsqueeze(0)

    def run_fused_hc(
        self,
        hc,
        attn,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        pos: int,
        cursor: torch.Tensor,
        graph_tail: torch.Tensor | None,
    ):
        """Run fused Stage-0 mHC + MXFP8 Indexed Attention (used on L2, 8, 20, 24, 28, 32, 36)."""
        st = attn._state
        y_1x6 = st["hc_y"]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        next_pre = _pick_non_aliasing(st["hc_next"], pre_c)
        if pending is None:
            x_in = post_in = comb_in = None
            res_out = h_c
            next_post, next_comb = st["hc_post"][0], st["hc_comb"][0]
            x_is_fp32 = 0
        else:
            x_in, post_in, comb_in = (t.contiguous() for t in pending)
            res_out = _pick_non_aliasing(st["hc_res"], h_c)
            next_post = _pick_non_aliasing(st["hc_post"], post_in)
            next_comb = _pick_non_aliasing(st["hc_comb"], comb_in)
            x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0

        source, bank, keys, allowed, attn_ptrs, scalars = self._build_args(attn, y_1x6, pos, cursor, graph_tail)
        hc_tensors = (
            h_c, pre_c, hc._fn_dual,
            x_in, post_in, comb_in,
            res_out, st["hc_tmp"],
            hc.base, hc._scale_pad, hc.norm,
            next_pre, next_post, next_comb,
        )
        hc_ptrs = tuple(None if t is None else t.data_ptr() for t in hc_tensors)
        hc_scalars = (int(x_is_fp32), float(hc.eps), float(hc.rms_eps), int(hc.rounds))
        experimental = self.local_variant or attn.layer in self.paired
        fn = self.fn_pair if experimental else self.fn_hc_comm
        extra = (self.local_variant or int(self.wide),) if experimental else ()
        rc = fn(*hc_ptrs, *attn_ptrs, *scalars, *hc_scalars, self.rank, *self.win_tuple, self.stream, *extra)
        if rc != 0:
            raise RuntimeError(f"IndexedAttn.run_fused_hc failed ({rc})")
        self._finish_shared(attn, source, pos, bank, keys, allowed)
        return res_out, y_1x6, st["out_f32_16"][:6].unsqueeze(0), next_pre, next_post, next_comb

    def run_fused_hc_engram(
        self,
        hc,
        attn,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        engram,
        projected_kv: torch.Tensor,
        pos: int,
        cursor: torch.Tensor,
        graph_tail: torch.Tensor | None,
    ):
        """Run fused Stage-0 Engram + mHC + MXFP8 Indexed Attention in a single launch (Layer 14)."""
        st = attn._state
        y_1x6 = st["hc_y"]
        h_c, pre_c, kv_c = h.contiguous(), pre.contiguous(), projected_kv.contiguous()
        x_in, post_in, comb_in = (t.contiguous() for t in pending)
        res_out = _pick_non_aliasing(st["hc_res"], h_c)
        next_pre = _pick_non_aliasing(st["hc_next"], pre_c)
        next_post = _pick_non_aliasing(st["hc_post"], post_in)
        next_comb = _pick_non_aliasing(st["hc_comb"], comb_in)
        x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0

        source, bank, keys, allowed, attn_ptrs, scalars = self._build_args(attn, y_1x6, pos, cursor, graph_tail)
        hc_tensors = (
            h_c, pre_c, hc._fn_dual,
            x_in, post_in, comb_in,
            res_out, st["hc_tmp"],
            hc.base, hc._scale_pad, hc.norm,
            next_pre, next_post, next_comb,
            kv_c, engram.weight,
        )
        hc_ptrs = tuple(None if t is None else t.data_ptr() for t in hc_tensors)
        hc_scalars = (int(x_is_fp32), float(hc.eps), float(hc.rms_eps), int(hc.rounds))
        rc = self.fn_hc_engram_comm(*hc_ptrs, *attn_ptrs, *scalars, *hc_scalars, self.rank, *self.win_tuple, self.stream)
        if rc != 0:
            raise RuntimeError(f"IndexedAttn.run_fused_hc_engram failed ({rc})")
        self._finish_shared(attn, source, pos, bank, keys, allowed)
        return res_out, y_1x6, st["out_f32_16"][:6].unsqueeze(0), next_pre, next_post, next_comb


class DraftAttn:
    """3-stage DSpark Draft Attention T=5 MXFP8 runner with fused Stage-0 mHC and inline MTE AllReduce."""

    def __init__(self, stages: list, reducer: DirectReduce, so_path: str | Path | None = None):
        path = get_lib_path("libdraft_attn.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        p_void = ctypes.c_void_p
        p_arr = ctypes.POINTER(p_void)
        u32, f32 = ctypes.c_uint, ctypes.c_float
        self.fn = self.lib.draft_attn_hc_comm
        self.fn.argtypes = [p_arr, p_void, u32, u32, u32, u32, f32, f32, f32, u32, u32, p_arr, p_void]
        self.fn.restype = ctypes.c_int

        self.rank, self.windows = reducer.windows()
        self.stream = ctypes.c_void_p(int(torch.npu.current_stream().npu_stream))
        self.stage_states: list[SimpleNamespace] = []

        for stage in stages:
            dev = stage.ring.device
            b_in, sb_in = pack_mx8_weight(stage.qkv, 64)
            b_q, sb_q = pack_mx8_weight(stage.wq_b, 128)
            b_a, sb_a = pack_mx8_weight(stage.wo_a[0], 64)
            b_b, sb_b = pack_mx8_weight(stage.wo_b, 80)
            stage.qkv = stage.wq_b = stage.wo_a = stage.wo_b = None
            hc = stage.a
            st = SimpleNamespace(
                stage=stage,
                b_in=b_in, sb_in=sb_in, b_q=b_q, sb_q=sb_q,
                b_a=b_a, sb_a=sb_a, b_b=b_b, sb_b=sb_b,
                fn_dual=pack_fn_dual(hc.fn.cpu().float().contiguous()).to(dev),
                hc_base=hc.base.float().contiguous(),
                hc_scale=hc.scale.float().contiguous(),
                hc_norm=hc.norm.float().contiguous(),
                eps=float(stage.c.norm_eps),
                hc_eps=float(hc.eps),
                hc_rms_eps=float(hc.rms_eps),
                hc_rounds=int(hc.rounds),
                a_x=torch.zeros((20, 4096), dtype=torch.uint8, device=dev),
                sa_x=torch.full((20, 128), 127, dtype=torch.uint8, device=dev),
                both_f32=torch.empty((5, 1792), dtype=torch.float32, device=dev),
                a_qr=torch.zeros((5, 4096), dtype=torch.uint8, device=dev),
                sa_qr=torch.full((5, 128), 127, dtype=torch.uint8, device=dev),
                q_f32=torch.empty((5, 4096), dtype=torch.float32, device=dev),
                new_kv=torch.empty((5, 512), dtype=torch.bfloat16, device=dev),
                tmp_attn=torch.empty((320, 576), dtype=torch.float32, device=dev),
                a_mix=torch.zeros((16, 4096), dtype=torch.uint8, device=dev),
                sa_mix=torch.full((16, 128), 127, dtype=torch.uint8, device=dev),
                down_f32=torch.empty((5, 1024), dtype=torch.float32, device=dev),
                a_down=torch.zeros((4, 4096), dtype=torch.uint8, device=dev),
                sa_down=torch.full((4, 128), 127, dtype=torch.uint8, device=dev),
                res_out=torch.empty((5, 1, 4, D), dtype=torch.bfloat16, device=dev),
                out_f32=torch.empty((5, 1, D), dtype=torch.float32, device=dev),
                next_pre=torch.empty((5, 1, 4), dtype=torch.float32, device=dev),
                next_post=torch.empty((5, 1, 4), dtype=torch.float32, device=dev),
                next_comb=torch.empty((5, 1, 4, 4), dtype=torch.float32, device=dev),
                tmp_hc=torch.empty((32768,), dtype=torch.float32, device=dev),
            )
            self.stage_states.append(st)

    def forward_hc(
        self,
        stage_idx: int,
        h: torch.Tensor,
        pre: torch.Tensor,
        rope_window: torch.Tensor,
        *,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        st = self.stage_states[stage_idx]
        stage = st.stage
        if pending is None:
            merge_mode = 0
            x_ptr = post_ptr = comb_ptr = 0
        else:
            merge_mode = 1
            raw_x, post_in, comb_in = pending
            x_in = raw_x.float().contiguous() if raw_x.dtype != torch.float32 or not raw_x.is_contiguous() else raw_x
            x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()

        ptrs = (ctypes.c_void_p * 42)(
            0,
            st.b_in.data_ptr(), st.sb_in.data_ptr(),
            stage.q_norm.data_ptr(), stage.kv_norm.data_ptr(),
            st.b_q.data_ptr(), st.sb_q.data_ptr(),
            st.b_a.data_ptr(), st.sb_a.data_ptr(),
            st.b_b.data_ptr(), st.sb_b.data_ptr(),
            stage.ring.data_ptr(), rope_window.data_ptr(), stage.sink.data_ptr(),
            st.out_f32.data_ptr(),
            st.a_x.data_ptr(), st.sa_x.data_ptr(),
            st.both_f32.data_ptr(),
            st.a_qr.data_ptr(), st.sa_qr.data_ptr(),
            st.q_f32.data_ptr(),
            st.new_kv.data_ptr(),
            st.tmp_attn.data_ptr(),
            st.a_mix.data_ptr(), st.sa_mix.data_ptr(),
            st.down_f32.data_ptr(),
            st.a_down.data_ptr(), st.sa_down.data_ptr(),
            h.data_ptr(), pre.data_ptr(), st.fn_dual.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            st.hc_base.data_ptr(), st.hc_scale.data_ptr(), st.hc_norm.data_ptr(),
            st.res_out.data_ptr(),
            st.next_pre.data_ptr(), st.next_post.data_ptr(), st.next_comb.data_ptr(),
            st.tmp_hc.data_ptr(),
        )
        rc = self.fn(
            ptrs, ctypes.c_void_p(0), 0, 0, 5, merge_mode,
            st.eps, st.hc_eps, st.hc_rms_eps, st.hc_rounds,
            self.rank, self.windows, self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"DraftAttn.forward_hc failed at stage {stage_idx} ({rc})")
        h_next = h if merge_mode == 0 else st.res_out
        return h_next, st.out_f32, st.next_pre, st.next_post, st.next_comb
