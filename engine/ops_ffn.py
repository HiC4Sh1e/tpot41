"""Pure TP8 Mega-MoE FFN operators for Target (T=6 + chunked prefill) and DSpark Draft (T=5)."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import warnings
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .backend import get_lib_path
from .comm import DirectReduce
from .ops_attn import quantize_e4m3_e8m0

D, H = 5120, 2304
BF, FP, U8, I32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32

_FFN_ARGTYPES = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_void_p,
]


def _alloc_aligned(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, align: int = 64) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    pad_elems = align // elem + 1
    numel = 1
    for s in shape:
        numel *= s
    raw = torch.empty((numel + pad_elems,), dtype=dtype, device=device)
    rem = raw.data_ptr() % align
    off = 0 if rem == 0 else (align - rem) // elem
    return raw[off : off + numel].view(shape)


def mx4_lut(device: torch.device) -> torch.Tensor:
    pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cpu")
    codes = torch.cat((pos, -pos)).to(torch.float8_e4m3fn).view(U8)
    byte = torch.arange(256, device="cpu")
    return torch.stack((codes[byte & 15], codes[byte >> 4])).to(device).contiguous()


def mx4_e4m3_to_k5_lut(device: torch.device) -> torch.Tensor:
    """Static [5, 256] uint8 LUT mapping every E4M3fn byte to 5 exact 4-bit E2M1 codes (shifts [+7,+4,+1,-2,-5])."""
    e2m1_pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    q_bytes = torch.arange(256, dtype=torch.uint8)
    vals = q_bytes.view(torch.float8_e4m3fn).double()
    vals = torch.where(torch.isfinite(vals), vals, torch.zeros_like(vals))
    lut = torch.zeros((5, 256), dtype=U8)
    rem = vals.clone()
    for k, sh in enumerate((6, 4, 0, -3, -7)):
        sc = float(2.0 ** sh)
        sgn = (rem < 0).to(U8) << 3
        u = (rem.abs() / sc).clamp(max=6.0)
        idx = (u.unsqueeze(-1) - e2m1_pos).abs().argmin(-1).to(U8)
        lut[k] = sgn | idx
        q_val = torch.where(rem < 0, -e2m1_pos[idx.long()], e2m1_pos[idx.long()]) * sc
        rem = rem - q_val
    return lut.to(device).contiguous()


def shard_shared(up: torch.Tensor, down: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = H // 8  # 288
    start = rank * w
    return (
        up.reshape(2, H, D)[:, start : start + w].contiguous().view(2 * w, D),
        down[:, start : start + w].contiguous(),
    )


@torch.no_grad()
def pack_shared_mxfp8(
    shup: torch.Tensor, shdown: torch.Tensor, dev: torch.device, *, shup_tk: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize & NZ-pack shup [576, 5120] (TN=32, TK=256|512) and shdown [5120, 288->320] (TN=160, TK=128+128+64) to MXFP8."""
    raw_u, sc_u = quantize_e4m3_e8m0(shup.cpu())
    steps = 5120 // shup_tk
    k32 = shup_tk // 32
    k64 = shup_tk // 64
    bu = raw_u.reshape(18, 2, 16, steps, k32, 32).permute(0, 3, 4, 1, 2, 5).contiguous()
    sbu = sc_u.reshape(18, 2, 16, steps, k64, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
    shup_mx = torch.cat([bu.reshape(-1), sbu.reshape(-1)], dim=0).to(dev).contiguous()

    # Zero-loss K=320 (128+128+64) trim: 51,200 B code + 1,600 B scale per AIC (0-ULP vs K=384)
    w_pad = F.pad(shdown.cpu(), (0, 32))  # [5120, 320]
    raw_d, sc_d = quantize_e4m3_e8m0(w_pad)
    sc_d[:, 9:] = 127
    bd = raw_d.reshape(32, 10, 16, 10, 32).permute(0, 3, 1, 2, 4).contiguous()
    sbd01 = sc_d[:, :8].reshape(32, 10, 16, 2, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(32, 1280)
    sbd2 = sc_d[:, 8:].reshape(32, 10, 16, 1, 2).permute(0, 1, 3, 2, 4).reshape(32, 320)
    sbd = torch.cat([sbd01, sbd2], dim=1).contiguous()
    shdown_mx = torch.cat([bd.reshape(-1), sbd.reshape(-1)], dim=0).to(dev).contiguous()
    return shup_mx, shdown_mx


@torch.no_grad()
def quantize_e2m1_e8m0_ffn(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] tensor (K % 32 == 0) to K1-MXFP4 (fp4x2_e2m1_t + e8m0)."""
    w = weight.float().contiguous()
    n, k = w.shape
    blocks = w.view(n, k // 32, 32)
    peaks = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    p_div6 = peaks * 0.1666666567325592
    exps = ((p_div6.view(torch.int32) + 0x7FFFFF) >> 23).clamp(1, 254)
    inv_s = ((254 - exps) << 23).to(torch.int32).view(torch.float32)
    u = blocks.abs() * inv_s
    c = torch.zeros_like(u, dtype=torch.uint8)
    c = torch.where(u >= 0.25, torch.tensor(1, dtype=torch.uint8), c)
    c = torch.where(u >= 0.75, torch.tensor(2, dtype=torch.uint8), c)
    c = torch.where(u >= 1.25, torch.tensor(3, dtype=torch.uint8), c)
    c = torch.where(u >= 1.75, torch.tensor(4, dtype=torch.uint8), c)
    c = torch.where(u >= 2.50, torch.tensor(5, dtype=torch.uint8), c)
    c = torch.where(u >= 3.50, torch.tensor(6, dtype=torch.uint8), c)
    c = torch.where(u >= 5.00, torch.tensor(7, dtype=torch.uint8), c)
    sgn = (blocks < 0).to(torch.uint8) << 3
    nib = (c | sgn).view(n, k // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return packed, exps.squeeze(-1).to(torch.uint8).contiguous()


@torch.no_grad()
def pack_shared_mxfp4_shup(shup: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Quantize & NZ-pack shup [576, 5120] (18 x TN=32, 10 x TK=512) to K1-MXFP4."""
    raw, sc = quantize_e2m1_e8m0_ffn(shup.cpu())
    b_mx = raw.reshape(18, 32, 10, 8, 32).permute(0, 2, 3, 1, 4).contiguous()
    sb_mx = sc.reshape(18, 2, 16, 10, 8, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
    return torch.cat([b_mx.reshape(-1), sb_mx.reshape(-1)], dim=0).to(dev).contiguous()


@torch.no_grad()
def pack_gate_mxfp8(gate: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Quantize & NZ-pack moe_gate [384, 5120] into 10x(TN=32,TK=256) + 4x(TN=16,TK=256) MXFP8 panels."""
    raw_g, sc_g = quantize_e4m3_e8m0(gate.cpu())
    bm = raw_g[:320].reshape(10, 2, 16, 20, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous()
    bt = raw_g[320:].reshape(4, 1, 16, 20, 8, 32).permute(0, 3, 4, 1, 2, 5).contiguous()
    sbm = sc_g[:320].reshape(10, 2, 16, 20, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
    sbt = sc_g[320:].reshape(4, 1, 16, 20, 4, 2).permute(0, 3, 1, 4, 2, 5).contiguous()
    return torch.cat([bm.reshape(-1), bt.reshape(-1), sbm.reshape(-1), sbt.reshape(-1)], dim=0).to(dev).contiguous()


def nd_to_mx80(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ND MXFP4 [E, N, K//2] + E8M0 [E, N, K//32] to mode-80 fractal NZ panels."""
    e, n, kh = w.shape
    wu = w.view(U8)
    t = wu.view(e, n // 64, 4, 2, 8, kh // 128, 8, 16).permute(0, 1, 5, 6, 2, 4, 7, 3).contiguous()
    lo, hi = t[..., 0].contiguous(), t[..., 1].contiguous()
    even = (lo & 15) | ((hi & 15) << 4)
    odd = ((lo >> 4) & 15) | (hi & 240)
    b = torch.stack((even, odd), dim=-1).reshape(e, n, kh).contiguous()
    sb = (
        s.view(e, n // 64, 4, 16, kh // 128, 4, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(e, n, kh // 16)
        .contiguous()
    )
    return b, sb


@lru_cache(16)
def _transpose_perm(local_experts: int, channels: int, device: torch.device):
    ids = []
    for lane in range(8):
        for e in range(local_experts):
            extra = e % 8
            first = lane + int(lane > extra)
            cnt = 1 + int(lane == extra)
            for c in range(channels):
                start = (e * channels + c) * 9 + first
                ids.extend(range(start, start + cnt))
    return torch.tensor(ids, device=device, dtype=torch.long)


@lru_cache(16)
def _db_panel_perm(total_experts: int, panels_per_rank: int, rank: int, device: torch.device):
    idx = [0] * (panels_per_rank * 80)
    for e in range(total_experts):
        prefix = e + (e >> 3) + int((e & 7) > rank)
        blocks = 1 + int((e & 7) == rank)
        for n in range(80):
            for sub in range(blocks):
                src = prefix * 80 + n * blocks + sub
                dst = (prefix + sub) * 80 + n
                idx[dst] = src
    return torch.tensor(idx, dtype=torch.long, device=device)


def _redistribute_bank(
    x: torch.Tensor, *, local_experts: int, total_experts: int, up: bool, is_scale: bool, rank: int
) -> torch.Tensor:
    panels_per_rank = local_experts * 9
    channels = 2 if up else x.shape[1]
    perm = _transpose_perm(local_experts, channels, x.device)
    records = x.contiguous().view(torch.int8).view(len(perm), -1)
    send = records.index_select(0, perm)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv.view(8, -1), send.view(8, -1))
    t = recv.view(U8).view_as(x)
    if up:
        if is_scale:
            y = t.view(panels_per_rank, 4, 2, 20, 4, 128).permute(0, 1, 3, 2, 4, 5).contiguous()
        else:
            y = t.view(panels_per_rank, 4, 2, 20, 8, 4, 256).permute(0, 1, 3, 4, 2, 5, 6).contiguous()
        return y.view_as(x)
    pperm = _db_panel_perm(total_experts, panels_per_rank, rank, x.device)
    pm = t.view(panels_per_rank * 80, -1).index_select(0, pperm)
    if is_scale:
        return pm.view(panels_per_rank, 64, 5, 128).contiguous().view_as(x)
    return (
        pm.view(panels_per_rank, 80, 8, 4, 256)
        .permute(0, 2, 1, 3, 4)
        .reshape(panels_per_rank, 8, 64, 5, 256)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view_as(x)
    )


def _redistribute_sym288(
    w13_q: torch.Tensor, w13_s: torch.Tensor, w2_q: torch.Tensor, w2_s: torch.Tensor, spec: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Redistribute 48 local experts/rank into uniform 288-channel zero-skew TP8 NZ panels across 384 experts."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*allow_internel_format.*")
        u8_13, s8_13 = w13_q.view(U8), w13_s.view(U8)
        wq2 = u8_13.view(48, 2, 8, 288, D // 2).permute(2, 0, 1, 3, 4).contiguous()
        ws2 = s8_13.view(48, 2, 8, 288, D // 32).permute(2, 0, 1, 3, 4).contiguous()

        wqm = wq2[:, :, :, :256, :].reshape(8 * 48 * 4, 8, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
        lo, hi = wqm[..., 0], wqm[..., 1]
        bm_s = torch.stack(((lo & 15) | ((hi & 15) << 4), ((lo >> 4) & 15) | (hi & 240)), dim=-1).reshape(8, -1).contiguous()
        del wqm, lo, hi
        bm_r = torch.empty_like(bm_s)
        dist.all_to_all_single(bm_r, bm_s)
        del bm_s

        wqt = wq2[:, :, :, 256:, :].reshape(8 * 48, 4, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
        del wq2
        lot, hit = wqt[..., 0], wqt[..., 1]
        bt_s = torch.stack(((lot & 15) | ((hit & 15) << 4), ((lot >> 4) & 15) | (hit & 240)), dim=-1).reshape(8, -1).contiguous()
        del wqt, lot, hit
        bt_r = torch.empty_like(bt_s)
        dist.all_to_all_single(bt_r, bt_s)
        del bt_s
        b = torch.cat([bm_r.reshape(-1), bt_r.reshape(-1)], dim=0).view(spec["b"][1])
        del bm_r, bt_r

        sbm_s = ws2[:, :, :, :256, :].reshape(8, 48, 4, 8, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(8, -1).contiguous()
        sbm_r = torch.empty_like(sbm_s)
        dist.all_to_all_single(sbm_r, sbm_s)
        del sbm_s
        sbt_s = ws2[:, :, :, 256:, :].reshape(8, 48, 1, 4, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(8, -1).contiguous()
        del ws2
        sbt_r = torch.empty_like(sbt_s)
        dist.all_to_all_single(sbt_r, sbt_s)
        del sbt_s
        sb = torch.cat([sbm_r.reshape(-1), sbt_r.reshape(-1)], dim=0).view(spec["sb"][1])
        del sbm_r, sbt_r

        u8_2, s8_2 = w2_q.view(U8), w2_s.view(U8)
        w2q = u8_2.view(48, 64, 5, 2, 8, 8, 9, 16).permute(5, 0, 1, 6, 2, 4, 7, 3).contiguous()
        lo2, hi2 = w2q[..., 0], w2q[..., 1]
        db_s = torch.stack(((lo2 & 15) | ((hi2 & 15) << 4), ((lo2 >> 4) & 15) | (hi2 & 240)), dim=-1).reshape(8, -1).contiguous()
        del w2q, lo2, hi2
        db_r = torch.empty_like(db_s)
        dist.all_to_all_single(db_r, db_s)
        del db_s
        db = db_r.view(spec["db"][1])

        w2s = F.pad(s8_2.view(48, D, 8, 9).permute(2, 0, 1, 3), (0, 1), value=127).contiguous()
        dsb_s = w2s.view(8, 48, 64, 5, 16, 5, 2).permute(0, 1, 2, 3, 5, 4, 6).reshape(8, -1).contiguous()
        del w2s
        dsb_r = torch.empty_like(dsb_s)
        dist.all_to_all_single(dsb_r, dsb_s)
        del dsb_s
        dsb = dsb_r.view(spec["dsb"][1])
    return b, sb, db, dsb


def _redistribute_sym288_mx4direct(
    w13_q: torch.Tensor, w13_s: torch.Tensor, w2_q: torch.Tensor, w2_s: torch.Tensor, spec: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Redistribute 48 local experts/rank into direct-AIC fp4x2_e2m1_t NZ panels (W13 TK=512, W2 TK=320)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*allow_internel_format.*")
        u8_13, s8_13 = w13_q.view(U8), w13_s.view(U8)
        wq2 = u8_13.view(48, 2, 8, 288, D // 2).permute(2, 0, 1, 3, 4).contiguous()
        ws2 = s8_13.view(48, 2, 8, 288, D // 32).permute(2, 0, 1, 3, 4).contiguous()

        # W13 uniform 6 x TN=96 tiles/expert, TK=512 (10 steps):
        # Preserve [gate[0..255], up[0..255], gate[256..287], up[256..287]] column order (0-ULP, ZERO AIV changes!)
        # Merged 26,112 B b+sb super-packet (1,536 B scales + 24,576 B weights = 51 * 512 B, 0% padding)
        wq_ord = torch.cat(
            [wq2[:, :, 0, :256, :], wq2[:, :, 1, :256, :], wq2[:, :, 0, 256:, :], wq2[:, :, 1, 256:, :]], dim=2
        )
        del wq2
        bm_w = wq_ord.reshape(8, 48, 6, 96, 10, 8, 32).permute(0, 1, 2, 4, 5, 3, 6).reshape(8, 48, 6, 10, 24576)
        del wq_ord
        ws_ord = torch.cat(
            [ws2[:, :, 0, :256, :], ws2[:, :, 1, :256, :], ws2[:, :, 0, 256:, :], ws2[:, :, 1, 256:, :]], dim=2
        )
        del ws2
        bm_s = ws_ord.reshape(8, 48, 6, 6, 16, 10, 8, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(8, 48, 6, 10, 1536)
        del ws_ord
        bmp_s = torch.cat([bm_s, bm_w], dim=-1).reshape(8, -1).contiguous()
        del bm_s, bm_w
        bmp_r = torch.empty_like(bmp_s)
        dist.all_to_all_single(bmp_r, bmp_s)
        del bmp_s
        b = bmp_r.reshape(-1)
        del bmp_r
        sb = torch.empty((64,), dtype=U8, device=w13_q.device)

        # W2: K=288 -> zero-padded K=320, contiguous TN=80 per wave (32 blk x 2 waves x 5 kblks x 80 x 32 B = 12,800 B)
        u8_2, s8_2 = w2_q.view(U8), w2_s.view(U8)
        w2q = F.pad(u8_2.view(48, D, 8, 144).permute(2, 0, 1, 3), (0, 16), value=0).contiguous()
        db_s = w2q.view(8, 48, 32, 2, 80, 5, 32).permute(0, 1, 2, 3, 5, 4, 6).reshape(8, -1).contiguous()
        del w2q
        db_r = torch.empty_like(db_s)
        dist.all_to_all_single(db_r, db_s)
        del db_s
        db = db_r.view(384, 32, 2, 12800)

        w2s = F.pad(s8_2.view(48, D, 8, 9).permute(2, 0, 1, 3), (0, 1), value=127).contiguous()
        dsb_s = w2s.view(8, 48, 32, 10, 16, 5, 2).permute(0, 1, 2, 3, 5, 4, 6).reshape(8, -1).contiguous()
        del w2s
        dsb_r = torch.empty_like(dsb_s)
        dist.all_to_all_single(dsb_r, dsb_s)
        del dsb_s
        dsb = dsb_r.view(384, 32, 1600)
    return b, sb, db, dsb


def target_schema(t: int = 6) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    w = H // 8
    res, vec, mix = (BF, (t, 1, 4, D)), (FP, (t, 1, 4)), (FP, (t, 1, 4, 4))
    return dict(
        x=(BF, (t, D)),
        gate=(BF, (384, D)),
        bias=(FP, (768,)),
        shup=(BF, (2 * w, D)),
        shdown=(BF, (D, w)),
        a=(U8, (1, D // 256, 4096)),
        b=(U8, (48, 2 * H // 64, D // 256, 8192)),
        sa=(U8, (1, D // 256, 128)),
        sb=(U8, (48, 2 * H // 64, D // 256, 512)),
        da=(U8, (6 * t, H // 256, 4096)),
        db=(U8, (48, D // 64, H // 256, 8192)),
        dsa=(U8, (6 * t, H // 256, 128)),
        dsb=(U8, (384, 64, 800)),
        table=(U8, (2, 256)),
        ids=(I32, (2 * t, 8)),
        coeff=(FP, (t, 8)),
        up=(FP, (t, 6 * t, 2 * H)),
        down=(FP, (t, 6 * t, D)),
        logits=(FP, (t, 384)),
        xq=(BF, (t, D)),
        shared_up=(FP, (t, 2 * w)),
        mid=(BF, (t, w)),
        shared=(FP, (t, D)),
        out=(FP, (t, D)),
        h=res,
        attn=(FP, (t, 1, D)),
        post=vec,
        comb=mix,
        pre=vec,
        fn=(FP, (24, 4 * D)),
        base=(FP, (24,)),
        scale=(FP, (3,)),
        norm=(FP, (D,)),
        res=res,
        raw=(BF, (t, D)),
        tmp=(FP, (t, 40, 32)),
        next_pre=vec,
        next_post=vec,
        next_comb=mix,
    )


def draft_schema(t: int = 5) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    w = H // 8
    res, vec, mix = (BF, (t, 1, 4, D)), (FP, (t, 1, 4)), (FP, (t, 1, 4, 4))
    return dict(
        x=(BF, (t, D)),
        gate=(BF, (128, D)),
        bias=(FP, (128,)),
        shup=(BF, (2 * w, D)),
        shdown=(BF, (D, w)),
        a=(U8, (1, D // 256, 4096)),
        b=(U8, (16, 2 * H // 64, D // 256, 8192)),
        sa=(U8, (1, D // 256, 128)),
        sb=(U8, (16, 2 * H // 64, D // 256, 512)),
        da=(U8, (6 * t, 4096)),
        db=(U8, (16, D // 64, 9, 8192)),
        dsa=(U8, (6 * t, 128)),
        dsb=(U8, (16, D // 64, 9, 512)),
        table=(U8, (2, 256)),
        ids=(I32, (t, 8)),
        coeff=(FP, (t, 8)),
        up=(FP, (t, 3 * t, 1024)),
        down=(FP, (t, D)),
        logits=(FP, (max(t, 4), 128)),
        xq=(BF, (t, D)),
        shared_up=(FP, (t, 2 * w)),
        mid=(BF, (t, w)),
        shared=(FP, (t, D)),
        out=(FP, (t, D)),
        h=res,
        attn=(FP, (t, 1, D)),
        post=vec,
        comb=mix,
        pre=vec,
        fn=(FP, (24, 4 * D)),
        base=(FP, (24,)),
        scale=(FP, (3,)),
        norm=(FP, (D,)),
        res=res,
        raw=(BF, (t, D)),
        tmp=(FP, (t, 40, 32)),
        next_pre=vec,
        next_post=vec,
        next_comb=mix,
    )


class TargetMoE:
    """Permanent 40-layer Pure TP8 Mega-MoE runner (supports T=6 decode & chunked prefill)."""

    def __init__(self, layers: list, rank: int, so_path: str | Path | None = None):
        path = get_lib_path("libmoe.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        self.use_mx4_direct = os.environ.get("TPOT41_MOE_MX4_DIRECT", "0") == "1"
        self.use_mx8_shared = os.environ.get("TPOT41_MOE_MX8_SHARED", "1" if self.use_mx4_direct else "0") == "1"
        self.use_mx4_shup = (
            self.use_mx4_direct and self.use_mx8_shared and (os.environ.get("TPOT41_MOE_MX4_SHUP", "0") == "1")
        )
        self.use_mx8_gate = self.use_mx4_direct and self.use_mx8_shared and (
            os.environ.get("TPOT41_MOE_MX8_GATE", "0") == "1"
        )
        self.use_bf16_wire = os.environ.get("TPOT41_MOE_BF16_WIRE", "0") == "1"
        self.use_fp32_fn = os.environ.get("TPOT41_MOE_FP32_FN", "1") == "1"
        if self.use_mx4_direct:
            if self.use_fp32_fn:
                self.fn = self.lib.project_ffn_tp8_fp32_fp32fn_mx4direct
            elif self.use_bf16_wire:
                self.fn = self.lib.project_ffn_tp8_bf16_mx4direct
            else:
                self.fn = self.lib.project_ffn_tp8_fp32_mx4direct
        elif self.use_mx8_shared:
            self.fn = self.lib.project_ffn_tp8_bf16_mx8sh
        else:
            self.fn = self.lib.project_ffn_tp8_bf16
        self.fn.argtypes = _FFN_ARGTYPES
        self.fn.restype = ctypes.c_int
        self.rank = int(rank)
        self.stream = int(torch.npu.current_stream().npu_stream)
        self.spec_keys = tuple(target_schema(6).keys())
        spec = target_schema(6)
        dev = layers[0].f.fn.device
        lut_buf = mx4_e4m3_to_k5_lut(dev) if self.use_mx4_direct else mx4_lut(dev)

        self.layers: list[tuple[dict[str, torch.Tensor], ctypes.Array, tuple[float, float, float, float]]] = []
        for idx, dec_layer in enumerate(layers):
            m, hc = dec_layer.moe, dec_layer.f
            if self.use_mx4_direct:
                b, sb, db, dsb = _redistribute_sym288_mx4direct(m.up[0], m.up[1], m.down[0], m.down[1], spec)
            else:
                b, sb, db, dsb = _redistribute_sym288(m.up[0], m.up[1], m.down[0], m.down[1], spec)
            m.up = m.down = None

            shup, shdown = shard_shared(m.shared13, m.shared2, self.rank)
            if self.use_mx4_shup:
                _, shdown = pack_shared_mxfp8(shup, shdown, dev, shup_tk=512)
                shup = pack_shared_mxfp4_shup(shup, dev)
            elif self.use_mx8_shared:
                shup, shdown = pack_shared_mxfp8(shup, shdown, dev, shup_tk=512 if self.use_mx4_direct else 256)
            m.shared13 = m.shared2 = None

            if getattr(self, "use_mx8_gate", False):
                gate = pack_gate_mxfp8(m.gate, dev)
            else:
                gate = m.gate.to(BF).contiguous()
            m.gate = None
            bias = _alloc_aligned((768,), FP, dev, 64)
            bias.zero_()
            bias[:384].copy_(m.bias.float())
            m.bias = None

            v: dict[str, torch.Tensor] = dict(
                gate=gate,
                bias=bias,
                shup=shup,
                shdown=shdown,
                b=b,
                sb=sb,
                db=db,
                dsb=dsb,
                fn=(hc.fn.to(BF).contiguous() if (self.use_mx4_direct and not self.use_fp32_fn) else hc.fn),
                base=hc.base,
                scale=hc.scale,
                norm=hc.norm,
                table=lut_buf.clone(),
            )
            for key, (dtype, shape) in spec.items():
                if key in v or key in ("h", "attn", "post", "comb", "pre"):
                    continue
                if self.use_mx4_direct and key == "sa":
                    shape = (2, D // 256, 128)
                elif self.use_mx4_direct and self.use_mx8_shared and key == "xq":
                    dtype, shape = U8, (81920 + 2560,)
                elif self.use_mx4_shup and key == "shared_up":
                    shape = (12, 2 * (H // 8))
                elif self.use_mx4_direct and self.use_mx8_shared and key == "mid":
                    dtype, shape = U8, (5120 + 160,)
                buf = _alloc_aligned(shape, dtype, dev, 64 if key == "ids" else 32)
                if key in ("a", "da"):
                    buf.zero_()
                elif key in ("sa", "dsa"):
                    buf.fill_(127)
                elif self.use_mx4_direct and self.use_mx8_shared and key == "xq":
                    buf[:81920].zero_()
                    buf[81920:].fill_(127)
                elif self.use_mx4_direct and self.use_mx8_shared and key == "mid":
                    buf[:5120].zero_()
                    buf[5120:].fill_(127)
                v[key] = buf

            ptrs = (ctypes.c_void_p * 39)()
            for slot_i, k in enumerate(self.spec_keys):
                if k in v:
                    ptrs[slot_i] = v[k].data_ptr()
            scalars = (float(m.temp), float(m.scale), float(hc.eps), float(hc.rms_eps))
            self.layers.append((v, ptrs, scalars))
            if (idx + 1) % 8 == 0:
                torch.npu.empty_cache()
        torch.npu.empty_cache()

    def __call__(
        self,
        layer_idx: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ):
        v, ptrs, scalars = self.layers[layer_idx]
        # Indices 24..28 in target_schema(6) are (h, attn, post, comb, pre)
        ptrs[24] = h.data_ptr()
        ptrs[25] = attn.data_ptr()
        ptrs[26] = post.data_ptr()
        ptrs[27] = comb.data_ptr()
        ptrs[28] = pre.data_ptr()
        rc = self.fn(ptrs, 6, self.rank, *scalars, ctypes.c_void_p(self.stream))
        if rc != 0:
            raise RuntimeError(f"TargetMoE failed at layer {layer_idx} (rc={rc})")
        return v["res"], v["out"].view(6, 1, D), v["next_pre"], v["next_post"], v["next_comb"]

    def run_prefill(
        self,
        layer_idx: int,
        h: torch.Tensor,
        attn_out: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ):
        """Token-wise exact 6-row chunked FFN for arbitrary prefill length S >= 1 (0 extra HBM)."""
        s = h.size(1)
        hs = h.reshape(s, 1, 4, D)
        as_ = attn_out.float().reshape(s, 1, D)
        pos = post.reshape(s, 1, 4)
        cos = comb.reshape(s, 1, 4, 4)
        prs = pre.reshape(s, 1, 4)

        res_list, out_list, pre_list, post_list, comb_list = [], [], [], [], []
        for lo in range(0, s, 6):
            r = min(6, s - lo)
            hi = lo + r
            if r == 6:
                r6, o6, pr6, po6, co6 = self(
                    layer_idx,
                    hs[lo:hi].contiguous(),
                    as_[lo:hi].contiguous(),
                    pos[lo:hi].contiguous(),
                    cos[lo:hi].contiguous(),
                    prs[lo:hi].contiguous(),
                )
            else:
                pad6 = lambda t: torch.cat([t, t[:1].expand(6 - r, *t.shape[1:])], dim=0).contiguous()
                r6, o6, pr6, po6, co6 = self(
                    layer_idx,
                    pad6(hs[lo:hi]),
                    pad6(as_[lo:hi]),
                    pad6(pos[lo:hi]),
                    pad6(cos[lo:hi]),
                    pad6(prs[lo:hi]),
                )
            res_list.append(r6[:r].clone())
            out_list.append(o6[:r].clone())
            pre_list.append(pr6[:r].clone())
            post_list.append(po6[:r].clone())
            comb_list.append(co6[:r].clone())

        return (
            torch.cat(res_list, dim=0).view(1, s, 4, D),
            torch.cat(out_list, dim=0).view(1, s, D),
            torch.cat(pre_list, dim=0).view(1, s, 4),
            torch.cat(post_list, dim=0).view(1, s, 4),
            torch.cat(comb_list, dim=0).view(1, s, 4, 4),
        )


class DraftMoE:
    """Permanent 3-stage Pure TP8 Draft Mega-MoE runner (T=5)."""

    @staticmethod
    def _redistribute_sym288_mx4direct(
        w13_q: torch.Tensor, w13_s: torch.Tensor, w2_q: torch.Tensor, w2_s: torch.Tensor, spec: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Redistribute 16 local experts/rank (128 total) into direct-AIC fp4x2_e2m1_t NZ panels (W13 TK=512, W2 TN=80 TK=320)."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*allow_internel_format.*")
            u8_13, s8_13 = w13_q.view(U8), w13_s.view(U8)
            wq2 = u8_13.view(16, 2, 8, 288, D // 2).permute(2, 0, 1, 3, 4).contiguous()
            ws2 = s8_13.view(16, 2, 8, 288, D // 32).permute(2, 0, 1, 3, 4).contiguous()

            # W13 main 512 ch (4 tiles of TN=128, TK=512 -> 10 steps x 8 kblks x 128 x 32 B)
            bm_s = wq2[:, :, :, :256, :].reshape(8, 16, 4, 128, 10, 8, 32).permute(0, 1, 2, 4, 5, 3, 6).reshape(8, -1).contiguous()
            bm_r = torch.empty_like(bm_s)
            dist.all_to_all_single(bm_r, bm_s)
            del bm_s

            # W13 tail 64 ch (1 tile of TN=64, TK=512 -> 10 steps x 8 kblks x 64 x 32 B)
            bt_s = wq2[:, :, :, 256:, :].reshape(8, 16, 64, 10, 8, 32).permute(0, 1, 3, 4, 2, 5).reshape(8, -1).contiguous()
            del wq2
            bt_r = torch.empty_like(bt_s)
            dist.all_to_all_single(bt_r, bt_s)
            del bt_s
            b = torch.cat([bm_r.reshape(-1), bt_r.reshape(-1)], dim=0).view(spec["b"][1])
            del bm_r, bt_r

            # W13 main/tail scales: [8, 16, tiles, Steps=10, TN/16, KBlks=8, 16, 2]
            sbm_s = ws2[:, :, :, :256, :].reshape(8, 16, 4, 8, 16, 10, 8, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(8, -1).contiguous()
            sbm_r = torch.empty_like(sbm_s)
            dist.all_to_all_single(sbm_r, sbm_s)
            del sbm_s
            sbt_s = ws2[:, :, :, 256:, :].reshape(8, 16, 4, 16, 10, 8, 2).permute(0, 1, 4, 2, 5, 3, 6).reshape(8, -1).contiguous()
            del ws2
            sbt_r = torch.empty_like(sbt_s)
            dist.all_to_all_single(sbt_r, sbt_s)
            del sbt_s
            sb = torch.cat([sbm_r.reshape(-1), sbt_r.reshape(-1)], dim=0).view(spec["sb"][1])
            del sbm_r, sbt_r

            # W2: K=288 -> zero-padded K=320, TN=80 (64 tiles, 5 kblks x 80 x 32 B = 12,800 B per [expert, n_tile])
            u8_2, s8_2 = w2_q.view(U8), w2_s.view(U8)
            w2q = F.pad(u8_2.view(16, D, 8, 144).permute(2, 0, 1, 3), (0, 16), value=0).contiguous()
            db_s = w2q.view(8, 16, 64, 80, 5, 32).permute(0, 1, 2, 4, 3, 5).reshape(8, -1).contiguous()
            del w2q
            db_r = torch.empty_like(db_s)
            dist.all_to_all_single(db_r, db_s)
            del db_s
            db = db_r.view(128, 64, 12800)

            w2s = F.pad(s8_2.view(16, D, 8, 9).permute(2, 0, 1, 3), (0, 1), value=127).contiguous()
            dsb_s = w2s.view(8, 16, 64, 5, 16, 5, 2).permute(0, 1, 2, 3, 5, 4, 6).reshape(8, -1).contiguous()
            del w2s
            dsb_r = torch.empty_like(dsb_s)
            dist.all_to_all_single(dsb_r, dsb_s)
            del dsb_s
            dsb = dsb_r.view(128, 64, 800)
        return b, sb, db, dsb

    def __init__(self, stages: list, reducer: DirectReduce, so_path: str | Path | None = None):
        path = get_lib_path("libdraft_ffn.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        self.use_mx4_direct = os.environ.get("TPOT41_DRAFT_MOE_MX4_DIRECT", "0") == "1"
        if self.use_mx4_direct:
            self.fn = self.lib.project_draft_ffn_tp8_bf16_mx4direct_ext
        else:
            self.fn = self.lib.project_draft_ffn_tp8_ext
        self.fn.argtypes = _FFN_ARGTYPES[:-1] + [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.fn.restype = ctypes.c_int
        self.rank, self.windows = reducer.windows()
        self.stream = int(torch.npu.current_stream().npu_stream)
        self.spec_keys = tuple(draft_schema(5).keys())
        spec = draft_schema(5)
        dev = stages[0].f.fn.device
        lut_buf = mx4_lut(dev)

        self.stages: list[tuple[dict[str, torch.Tensor], ctypes.Array, tuple[float, float, float, float]]] = []
        for stage in stages:
            m, hc = stage.moe, stage.f
            if self.use_mx4_direct:
                b, sb, db, dsb = self._redistribute_sym288_mx4direct(m.up[0], m.up[1], m.down[0], m.down[1], spec)
                m.up = m.down = None
            else:
                b_mx, sb_mx = nd_to_mx80(m.up[0], m.up[1])
                m.up = None
                b = _redistribute_bank(
                    b_mx.view(spec["b"][1]), local_experts=16, total_experts=128, up=True, is_scale=False, rank=self.rank
                )
                del b_mx
                sb = _redistribute_bank(
                    sb_mx.view(spec["sb"][1]), local_experts=16, total_experts=128, up=True, is_scale=True, rank=self.rank
                )
                del sb_mx

                db_mx, dsb_mx = nd_to_mx80(m.down[0], m.down[1])
                m.down = None
                db = _redistribute_bank(
                    db_mx.view(spec["db"][1]), local_experts=16, total_experts=128, up=False, is_scale=False, rank=self.rank
                )
                del db_mx
                dsb = _redistribute_bank(
                    dsb_mx.view(spec["dsb"][1]), local_experts=16, total_experts=128, up=False, is_scale=True, rank=self.rank
                )
                del dsb_mx

            shup, shdown = shard_shared(m.shared13, m.shared2, self.rank)
            m.shared13 = m.shared2 = None
            if getattr(self, "use_mx8_gate", False):
                gate = pack_gate_mxfp8(m.gate, dev)
            else:
                gate = m.gate.to(BF).contiguous()
            m.gate = None
            bias = _alloc_aligned((128,), FP, dev, 64)
            bias.copy_(m.bias.float())
            m.bias = None

            v: dict[str, torch.Tensor] = dict(
                gate=gate,
                bias=bias,
                shup=shup,
                shdown=shdown,
                b=b,
                sb=sb,
                db=db,
                dsb=dsb,
                fn=hc.fn,
                base=hc.base,
                scale=hc.scale,
                norm=hc.norm,
                table=lut_buf.clone(),
            )
            for key, (dtype, shape) in spec.items():
                if key in v or key in ("h", "attn", "post", "comb", "pre"):
                    continue
                if self.use_mx4_direct:
                    if key == "sa":
                        shape = (2, D // 256, 128)
                    elif key == "dsa":
                        shape = (48, 128)
                    elif key == "up":
                        shape = (15, 32, 576)
                    elif key == "down":
                        shape = (25, D)
                buf = _alloc_aligned(shape, dtype, dev, 64 if key == "ids" else 32)
                if key in ("a", "da"):
                    buf.zero_()
                elif key in ("sa", "dsa"):
                    buf.fill_(127)
                v[key] = buf

            ptrs = (ctypes.c_void_p * 39)()
            for slot_i, k in enumerate(self.spec_keys):
                if k in v:
                    ptrs[slot_i] = v[k].data_ptr()
            scalars = (float(m.temp), float(m.scale), float(hc.eps), float(hc.rms_eps))
            self.stages.append((v, ptrs, scalars))
        torch.npu.empty_cache()

    def __call__(
        self,
        stage_idx: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ):
        v, ptrs, scalars = self.stages[stage_idx]
        ptrs[24] = h.data_ptr()
        ptrs[25] = attn.data_ptr()
        ptrs[26] = post.data_ptr()
        ptrs[27] = comb.data_ptr()
        ptrs[28] = pre.data_ptr()
        rc = self.fn(ptrs, 5, self.rank, *scalars, self.windows, ctypes.c_void_p(self.stream))
        if rc != 0:
            raise RuntimeError(f"DraftMoE failed at stage {stage_idx} (rc={rc})")
        return v["res"], v["out"].view(5, 1, D), v["next_pre"], v["next_post"], v["next_comb"]
