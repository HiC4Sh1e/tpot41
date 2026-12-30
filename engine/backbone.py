"""PD-integrated DeepSeek-V4.1 TP8 backbone + DSpark NPUGraph engine."""
from __future__ import annotations

from copy import copy
from itertools import accumulate, count, islice
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Regex, Tokenizer, models, normalizers as norm

from .checkpoint import Checkpoint, load_config
from .comm import CommOps, DirectReduce, WORLD
from .ops_attn import DraftAttn, IndexedAttn, NormalAttn
from .ops_ffn import DraftMoE, TargetMoE
from .ops_spec import InputEngram, SpecOps
from .ops_fused import (
    FusedDraftLayer,
    FusedIndexedMoE,
    FusedNormalMoE,
    FusedTarget40L,
    SuperDraftPairA,
    SuperTargetPairB,
)

BASE_POS = 1024
PAIRS = (2, 8, 14)

_SYSTEM_PREAMBLE = (
    "You are DeepSeek-V4.1, an intelligent, accurate, and helpful AI assistant running on an "
    "8x Ascend 950DT single-stream ultra-low-latency speculative inference engine (TPOT41).\n"
    "Guidelines:\n"
    "1. Answer user questions directly, accurately, and fluently in the language used by the user "
    "(Chinese, English, or code).\n"
    "2. Provide clear explanations, idiomatic code, rigorous mathematical derivations, and structured "
    "technical insights whenever helpful.\n"
    "3. Keep responses natural, coherent, well-organized, and free of unnecessary repetition.\n"
    "4. In multi-turn conversations, maintain full consistency with prior context while focusing on "
    "the user's latest request.\n"
    "你是由 8 卡昇腾 950DT 驱动的 DeepSeek-V4.1 极低时延单流推理引擎助手。"
    "请始终使用自然、准确、流畅且富有逻辑的语言回答用户的问题，在技术问答、编程实现、数学推理与日常对话中保持高质量输出。\n"
)


# ---------------------------------------------------------------------------
# Reference math helpers (used for arbitrary-length chunked prefill)
# ---------------------------------------------------------------------------

def _rope_table(cfg, compressed: bool, device: torch.device) -> torch.Tensor:
    d = cfg.rope_head_dim
    theta = cfg.compress_rope_theta if compressed else cfg.rope_theta
    lane = torch.arange(d // 2, dtype=torch.float32, device=device)
    freq = 1.0 / (theta ** (lane * 2 / d))
    if compressed and cfg.original_seq_len > 0:
        def cutoff(turns):
            return d * math.log(cfg.original_seq_len / (2 * math.pi * turns)) / (2 * math.log(theta))
        lo = max(math.floor(cutoff(cfg.beta_fast)), 0)
        hi = min(math.ceil(cutoff(cfg.beta_slow)), d - 1)
        ramp = ((lane - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
        freq = freq * (1 - ramp) + (freq / cfg.rope_factor) * ramp
    pos = torch.arange(int(cfg.max_seq_len) + 8, dtype=torch.float32, device=device)
    phase = torch.outer(pos, freq)
    return torch.stack((phase.cos(), phase.sin()), dim=1).contiguous()


def _rotate(x: torch.Tensor, table: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    width = table.size(-1)
    shape = (1, x.size(1), *((1,) * (x.ndim - 3)), width)
    c, s = table[:, 0].reshape(shape), table[:, 1].reshape(shape)
    if inverse:
        s = -s
    re, im = x[..., -2 * width :].float().unflatten(-1, (width, 2)).unbind(-1)
    rot = torch.stack((re * c - im * s, re * s + im * c), dim=-1).flatten(-2)
    return torch.cat((x[..., : -2 * width], rot.to(x.dtype)), -1)


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(-448.0, 448.0)
    step = 2.0 ** (x.abs().clamp_min(2.0**-6).log2().floor() - 3.0)
    return (x / step).round() * step


def _quant(x: torch.Tensor, bits: int = 8, group: int = 32) -> torch.Tensor:
    z = x.float().unflatten(-1, (-1, group))
    peak = z.abs().amax(-1, keepdim=True)
    if bits == 8:
        scale = 2.0 ** (peak.clamp_min(1e-4) / 448.0).log2().ceil()
        y = _e4m3(z / scale)
    else:
        if group == 16:
            scale = _e4m3((peak / 6.0).clamp_min(2.0**-9))
        else:
            scale = 2.0 ** (peak.clamp_min(6.0 * 2.0**-126) / 6.0).log2().ceil()
        u = (z / scale).clamp(-6.0, 6.0)
        mag = u.abs()
        step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
        y = (u / step).round() * step
    return (y * scale).reshape_as(x).to(x.dtype)


_E4M3_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _e4m3_lut(device: torch.device) -> torch.Tensor:
    lut = _E4M3_LUT_CACHE.get(device)
    if lut is None:
        vals = []
        for b in range(256):
            s = -1.0 if (b & 0x80) else 1.0
            e = (b >> 3) & 0xF
            m = b & 0x7
            if e == 0:
                v = s * (m * (2.0**-9))
            elif e == 15 and m == 7:
                v = 0.0
            else:
                v = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(v)
        lut = torch.tensor(vals, dtype=torch.float32, device=device)
        _E4M3_LUT_CACHE[device] = lut
    return lut


def _pack_pertok_fp8_544b(x: torch.Tensor) -> torch.Tensor:
    """Pack [..., 512] BF16/FP32 -> [..., 544] uint8 ([512B e4m3fn | 4B f32 scale | 28B zero])."""
    xf = x.float()
    pk = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
    scale = (pk * (1.0 / 448.0)).to(torch.float32)
    u = (xf * (448.0 / pk)).clamp(-448.0, 448.0)
    sign = (u < 0).to(torch.int32) << 7
    a = u.abs()
    sub_q = (a * 512.0).round().to(torch.int32)
    a_safe = a.clamp_min(2.0**-6)
    e = a_safe.log2().floor().to(torch.int32)
    step = 2.0 ** (e - 3).float()
    m_tot = (a_safe / step).round().to(torch.int32)
    carry = m_tot >= 16
    e = e + carry.to(torch.int32)
    m_tot = torch.where(carry, torch.full_like(m_tot, 8), m_tot)
    norm_q = (((e + 7) << 3) | (m_tot - 8)).clamp(0, 0x7E)
    code = (sign | torch.where(a < 0.015625, sub_q, norm_q)).to(torch.uint8)
    out = torch.zeros((*xf.shape[:-1], 544), dtype=torch.uint8, device=x.device)
    out[..., :512].copy_(code)
    out[..., 512:516].copy_(scale.contiguous().view(torch.uint8))
    return out


def _unpack_pertok_fp8_544b(p: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpack [..., 544] uint8 Per-Token FP8 -> [..., 512] BF16/FP32."""
    code = p[..., :512].to(torch.int64)
    scale = p[..., 512:516].contiguous().view(torch.float32)
    return (_e4m3_lut(p.device)[code] * scale).to(dtype)


def _pack_mxfp4_keys_68b(rot_key: torch.Tensor, dst_u8: torch.Tensor, left: int, stride: int) -> None:
    """Pack rotated Indexer K rows [1, N, 128] into native 68 B/row OCP MXFP4 (0-ULP bit-exact with device S0).

    Layout inside contiguous `dst_u8` (`stride * 68` bytes):
      - `keys_fp4 = dst_u8[0 : stride * 64]`          : `[stride, 64]` uint8 (`fp4x2_e2m1_t`, lo nibble = even)
      - `keys_s   = dst_u8[stride * 64 : stride * 68]` : `[stride // 16, 2, 16, 2]` uint8 (`fp8_e8m0_t` l12l0b_mx)
    """
    n = int(rot_key.size(1))
    if n <= 0:
        return
    z = rot_key[0].to(torch.bfloat16).float().view(n, 4, 32)
    mag = z.abs()
    peaks = mag.amax(-1, keepdim=True).clamp_min(7.052966104933725e-38)
    adj = peaks.view(torch.int32) + 0x003FFFFF
    exps = ((adj >> 23) - 2).clamp(0, 255)
    s = (exps << 23).view(torch.float32)

    low = torch.where(mag < (0.75 * s), 1, 2)
    low = torch.where((0.25 * s) < mag, low, 0)
    mid = torch.where((2.50 * s) < mag, 5, 4)
    mid = torch.where(mag < (1.75 * s), 3, mid)
    high = torch.where((5.00 * s) < mag, 7, 6)
    qidx = torch.where(mag < (3.50 * s), mid, high)
    qidx = torch.where((1.25 * s) < mag, qidx, low)
    nib = torch.where(z < 0.0, qidx | 8, qidx).to(torch.uint8).view(n, 64, 2)
    fp4 = (nib[..., 0] | (nib[..., 1] << 4)).reshape(-1)
    dst_u8[left * 64 : (left + n) * 64].copy_(fp4)

    exps_u8 = exps.squeeze(-1).to(torch.uint8)  # [n, 4]
    ks = dst_u8[stride * 64 : stride * 68].view(stride // 16, 2, 16, 2)
    right = left + n
    b0, b1 = left >> 4, (right - 1) >> 4
    if (left & 15) == 0 and (right & 15) == 0:
        ks[b0 : b1 + 1].copy_(exps_u8.view(-1, 16, 2, 2).permute(0, 2, 1, 3))
    else:
        cur = ks[b0 : b1 + 1].permute(0, 2, 1, 3).reshape(-1, 4).clone()
        off = left - (b0 << 4)
        cur[off : off + n].copy_(exps_u8)
        ks[b0 : b1 + 1].copy_(cur.view(-1, 16, 2, 2).permute(0, 2, 1, 3))


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


def _collapse(h: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return (h.float() * pre.unsqueeze(-1)).sum(-2).to(h.dtype)


def _sinkhorn(scores: torch.Tensor, iterations: int, eps: float) -> torch.Tensor:
    a = scores.softmax(-1) + eps
    a = a / (a.sum(-2, keepdim=True) + eps)
    for _ in range(1, iterations):
        a = a / (a.sum(-1, keepdim=True) + eps)
        a = a / (a.sum(-2, keepdim=True) + eps)
    return a


class HC:
    def __init__(self, cfg, weights: dict[str, torch.Tensor], part: str):
        prefix = f"hc_{part}_"
        self.fn, self.base, self.scale = (
            weights[prefix + k].float().contiguous() for k in ("fn", "base", "scale")
        )
        self.norm = weights[part + "_norm.weight"].float().contiguous()
        self.hc, self.eps = int(cfg.hc_mult), float(cfg.hc_eps)
        self.rms_eps, self.rounds = float(cfg.norm_eps), int(cfg.hc_sinkhorn_iters)

    def prepare_ref(self, h: torch.Tensor, pre: torch.Tensor):
        flat = h.flatten(-2).float()
        projected = F.linear(flat, self.fn)
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.rms_eps)
        g = (projected * inv_rms).split([self.hc, self.hc, self.hc**2], dim=-1)
        b = self.base.split([self.hc, self.hc, self.hc**2])
        next_pre = torch.sigmoid(g[0] * self.scale[0] + b[0]) + self.eps
        post = 2.0 * torch.sigmoid(g[1] * self.scale[1] + b[1])
        logits = (g[2] * self.scale[2] + b[2]).unflatten(-1, (self.hc, self.hc))
        comb = _sinkhorn(logits, self.rounds, self.eps)
        raw = _collapse(h, pre).float()
        normed = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + self.rms_eps)
        return (normed * self.norm).to(h.dtype), next_pre, post, comb

    def finish_ref(self, h: torch.Tensor, output: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        mixed = torch.matmul(comb.transpose(-1, -2), h.float())
        return (mixed + post.unsqueeze(-1) * output.to(h.dtype).float().unsqueeze(-2)).to(h.dtype)

    def head_input_ref(
        self,
        h: torch.Tensor,
        output: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        norm: torch.Tensor,
    ) -> torch.Tensor:
        final = self.finish_ref(h[:, -1:], output[:, -1:], post[:, -1:], comb[:, -1:])
        raw = _collapse(final, pre[:, -1:]).squeeze(1).float()
        x = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + self.rms_eps)
        return (x * norm).to(h.dtype).float()


class MoEWeights:
    """Temporary container holding raw rank-local MoE weights until TargetMoE/DraftMoE packs them."""

    def __init__(self, cfg, weights: dict[str, torch.Tensor], rank: int, world: int):
        count = cfg.n_routed_experts // world
        first = rank * count
        self.temp = float(getattr(cfg, "gate_temp", 1.0))
        self.scale = float(cfg.route_scale)
        self.gate = weights["ffn.gate.weight"]
        self.bias = weights["ffn.gate.bias"].float()
        self.shared13 = torch.cat([weights[f"ffn.shared_experts.w{i}.weight"] for i in (1, 3)])
        self.shared2 = weights["ffn.shared_experts.w2.weight"]

        def pack(parts, suffix):
            rows = [weights[f"ffn.experts.{i}.w{j}.{suffix}"] for i in range(first, first + count) for j in parts]
            return torch.cat(rows, dim=0).view(count, -1, rows[0].size(1)).contiguous()

        self.up = (pack((1, 3), "weight"), pack((1, 3), "scale"))
        self.down = (pack((2,), "weight"), pack((2,), "scale"))


# ---------------------------------------------------------------------------
# Engram HashState + Engram Lookup/Inject
# ---------------------------------------------------------------------------

def _compressed_tokens(tokenizer: Tokenizer) -> list[int]:
    pipeline = norm.Sequence([
        norm.NFKC(), norm.NFD(), norm.StripAccents(), norm.Lowercase(),
        norm.Replace(Regex(r"[ \t\r\n]+"), " "), norm.Replace(Regex(r"^ $"), "\ue000"),
        norm.Strip(), norm.Replace("\ue000", " "),
    ])
    if hasattr(pipeline, "normalize_str"):
        normalize = pipeline.normalize_str
    else:
        byte_ids = {f"<0x{i:02X}>": i for i in range(256)}
        adapter = Tokenizer(models.BPE(byte_ids, [], byte_fallback=True))
        adapter.normalizer = pipeline
        encoder = adapter.compile() if hasattr(adapter, "compile") else adapter
        normalize = lambda raw: bytes(encoder.encode(raw).ids).decode("utf-8")

    backend = tokenizer.compile() if hasattr(tokenizer, "compile") and not hasattr(tokenizer, "decode") else tokenizer
    groups, lookup = {}, []
    for token in range(backend.get_vocab_size(with_added_tokens=True)):
        raw = backend.decode([token], skip_special_tokens=False)
        key = backend.id_to_token(token) if "\ufffd" in raw else normalize(raw) or raw
        lookup.append(groups.setdefault(key, len(groups)))
    return lookup


def _primes(start: int):
    for n in count(max(2, start)):
        if all(n % k for k in range(2, math.isqrt(n) + 1)):
            yield n


def _product_limbs(size: int, factors: list[list[int]]) -> torch.Tensor:
    ids = np.arange(size, dtype=np.int64).reshape(-1, 1, 1)
    products = ids * np.array(factors, dtype=np.int64).T
    chunks = np.stack([(products >> i) & (2**21 - 1) for i in (42, 21, 0)], axis=-1)
    return torch.from_numpy(np.ascontiguousarray(chunks, dtype=np.int32))


class HashState:
    def __init__(self, cfg, tokenizer: Tokenizer, device: torch.device):
        lookup = _compressed_tokens(tokenizer)
        k, heads = int(cfg.engram_max_ngram_size), int(cfg.engram_n_heads)
        size = max(lookup) + 1
        if cfg.engram_compressed_vocab_size != size:
            raise ValueError(f"tokenizer compressed vocab mismatch: {size}")
        self.pad = lookup[cfg.engram_pad_id]
        self.k, self.heads = k, heads
        primes = _primes(cfg.engram_vocab_size)
        moduli, origins, factors = [], [], []
        for layer, rows in zip(cfg.engram_layer_ids, cfg.engram_num_embeddings):
            counts = list(islice(primes, (k - 1) * heads))
            moduli.append(counts)
            origins.append(list(accumulate(counts, initial=0))[:-1])
            bound = (2**63 - 1) // (2 * size)
            sample = np.random.default_rng(10007 * layer).integers(bound, size=k, dtype=np.int64)
            factors.append((sample * 2 + 1).tolist())
        self.table, self.moduli, self.origins, self.factors = (
            torch.tensor(v, dtype=torch.long, device=device).contiguous()
            for v in (lookup, moduli, origins, factors)
        )
        self.limbs = _product_limbs(size, factors).to(device).contiguous()
        # Permanent [1, 3] int64 buffer whose address is captured in NPUGraph
        self.history = self.table.new_full((1, k - 1), self.pad)
        self.position = 0

    def compute_prefill(self, ids: torch.Tensor, start: int) -> torch.Tensor:
        batch, length = ids.shape
        if start == 0:
            self.history.fill_(self.pad)
        elif self.position != start:
            raise ValueError(f"non-contiguous HashState prefill: expected {self.position}, got {start}")
        token = self.table.index_select(0, ids.reshape(-1)).view(batch, length)
        sequence = torch.cat([self.history, token], dim=1)
        self.history.copy_(sequence[:, 1 - self.k :])
        self.position = start + length
        parts = sequence.unfold(1, self.k, 1).flip(-1)
        products = parts.unsqueeze(-2) * self.factors
        rolling = products[..., 0]
        prefixes = []
        for i in range(1, self.k):
            rolling = rolling.bitwise_xor(products[..., i])
            prefixes.append(rolling)
        prefixes = torch.stack(prefixes, -1).repeat_interleave(self.heads, dim=-1)
        return prefixes.remainder(self.moduli) + self.origins


class Engram:
    def __init__(self, cfg, layer_id: int, weights: dict[str, torch.Tensor], rank: int, world: int):
        self.rows = cfg.engram_num_embeddings[list(cfg.engram_layer_ids).index(layer_id)]
        span = (self.rows + world - 1) // world
        self.start = rank * span
        self.end = min(self.rows, self.start + span)
        self.table = weights["engram.embed.weight"].view(torch.uint8)
        self.scales = weights["engram.embed.scale"].view(torch.uint8)
        dev = self.table.device
        vals = torch.arange(256, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn).float().to(dev)
        scs = torch.tensor([2.0 ** (i - 127) for i in range(255)] + [float("nan")], dtype=torch.float32).to(dev)
        self.lut, self.scale_lut = vals.contiguous(), scs.contiguous()
        self.wkv = weights["engram.wkv.weight"]
        self.mx_weight = (weights["engram.wkv.raw"], weights["engram.wkv.raw_scale"])
        self.weight = (weights["engram.q_weight"].float() * weights["engram.k_weight"].float()).contiguous()
        self.eps = float(cfg.norm_eps)
        self.quant = True

    def local_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        valid = (ids >= self.start) & (ids < self.end)
        local = (ids - self.start).masked_fill(~valid, 0).flatten()
        if self.table.numel() >= 2**31 and self.table.size(1) % 8 == 0:
            codes = self.table.view(torch.int64).index_select(0, local).view(torch.uint8)
        else:
            codes = self.table.index_select(0, local)
        scales = self.scales.index_select(0, local)
        x = self.lut[codes.long()].view(*scales.shape, -1)
        x = (x * self.scale_lut[scales.long()].unsqueeze(-1)).to(torch.bfloat16)
        x = x.view(*ids.shape, -1).masked_fill_(~valid.unsqueeze(-1), 0).flatten(-2)
        return _quant(x)

    def inject_ref(self, h: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        d = h.shape[-1]
        kv = F.linear(embeddings.to(self.wkv.dtype), self.wkv)
        k, v = kv[..., :-d].float().view(h.shape), kv[..., -d:].float().unsqueeze(-2)
        q = h.float()
        dot = (q * self.weight * k).sum(-1)
        inv = torch.rsqrt(q.square().mean(-1) + self.eps) * torch.rsqrt(k.square().mean(-1) + self.eps)
        score = dot * inv * (d**-0.5)
        mag = score.abs().clamp_min(1e-6).sqrt()
        neg = score.contiguous().view(torch.int32) < 0
        gate = torch.sigmoid(torch.where(neg, -mag, mag))
        return (q + gate.unsqueeze(-1) * v).to(h.dtype)


def lookup_engrams_prefill(engrams: list[Engram], hashes: torch.Tensor) -> list[torch.Tensor]:
    values = torch.stack([e.local_lookup(hashes[..., i, :]) for i, e in enumerate(engrams)])
    dist.all_reduce(values)
    return list(values.unbind(0))


# ---------------------------------------------------------------------------
# Reference Attention (for arbitrary-length chunked prefill)
# ---------------------------------------------------------------------------

def _attend(q: torch.Tensor, latent: torch.Tensor, invalid: torch.Tensor | None, sink: torch.Tensor) -> torch.Tensor:
    b, t, h, d = q.shape
    if latent.size(1) == 1:
        query, bank = q.reshape(b, t * h, d), latent[:, 0]
    else:
        query, bank = q.reshape(b * t, h, d), latent.flatten(0, 1)
    query, bank = query.float(), bank.float()
    logits = torch.bmm(query, bank.transpose(1, 2)).view(b, t, h, -1).mul_(d**-0.5)
    if invalid is not None:
        logits.masked_fill_(invalid.unsqueeze(-2), -torch.inf)
    bias = sink.float().view(1, 1, h, 1).expand(b, t, h, 1)
    p = torch.cat((logits, bias), -1).softmax(-1)[..., :-1]
    out = torch.bmm(p.reshape(*query.shape[:-1], -1), bank)
    return out.reshape_as(q).to(q.dtype)


def _rank_topk(scores: torch.Tensor, keep: int, stable: bool):
    if not stable:
        return scores.topk(keep, dim=-1, sorted=False)
    values, indices = scores.sort(dim=-1, descending=True, stable=True)
    return values[..., :keep], indices[..., :keep]


def _candidates(scores: torch.Tensor, visible: torch.Tensor, keep: int, width: int, *, stable: bool = False):
    padded = F.pad(scores, (0, -scores.size(-1) % width), value=-torch.inf)
    block_scores = padded.unflatten(-1, (-1, width)).amax(-1)
    latest = ((visible - 1) // width).clamp_min(0)
    block_scores.scatter_(-1, latest.expand(*scores.shape[:-1], 1), torch.inf)
    return _rank_topk(block_scores, keep, stable)[1]


class Attention:
    def __init__(self, cfg, layer_id: int, weights: dict[str, torch.Tensor], shared: dict):
        self.c, self.layer, self.shared = cfg, layer_id, shared
        self.tp = WORLD
        self.h, self.g = cfg.n_heads // WORLD, cfg.o_groups // WORLD
        self.r = cfg.compress_ratios[layer_id]
        self.produce = layer_id in cfg.kv_source_layers
        self.rank_indices = layer_id in cfg.index_source_layers
        self.w = {k[5:]: v for k, v in weights.items() if k.startswith("attn.")}
        w = self.w
        self.need_index = bool(self.r and cfg.max_seq_len // self.r > cfg.index_topk)
        if not self.need_index:
            for name in list(w):
                if name.startswith("indexer."):
                    del w[name]
        elif self.rank_indices:
            heads = w["indexer.weights_proj.weight"].size(0)
            self.joint_q = torch.cat((w["wq_b.weight"], w["indexer.wq_b.weight"]), 0).contiguous()
            w["wq_b.weight"], w["indexer.wq_b.weight"] = self.joint_q.split(
                (self.h * cfg.head_dim, heads * cfg.index_head_dim), 0
            )
        self.qkv = torch.cat((w.pop("wq_a.weight"), w.pop("wkv.weight")), 0).contiguous()
        self.raw_mx = {}
        for key in list(w):
            if key.endswith((".raw", ".raw_scale")):
                self.raw_mx[key] = w.pop(key).cpu()
        self.wo = w["wo_a.weight"].view(self.g, cfg.o_lora_rank, -1)
        if self.produce and self.r > 1:
            self.pool = torch.cat((w.pop("compressor.wkv.weight"), w.pop("compressor.wgate.weight")), 0).float().contiguous()
        table_key = ("rope", bool(self.r))
        if table_key not in shared:
            shared[table_key] = _rope_table(cfg, bool(self.r), self.qkv.device)
        self.table = shared[table_key]
        self.ring = self.qkv.new_empty(1, cfg.window_size, cfg.head_dim)
        self.kv_fp8 = False
        # Bound to unified pre-reserved 512K Journal.bank in Journal.__init__
        self.kv = None
        self.keys = None
        self.keys_mx4 = None
        self.keys_mx4_stride = 0
        self.next_pos = self.batch = 0
        self.tail = None

    def _window(self, kv: torch.Tensor, pos: int):
        b, t, _ = kv.shape
        win = self.c.window_size
        ring = self.ring[:b]
        end = pos + t
        if t == 1:
            if self.kv_fp8:
                ring[:, pos % win].copy_(_pack_pertok_fp8_544b(kv[:, 0]))
                return _unpack_pertok_fp8_544b(ring[:, : min(end, win)], kv.dtype)[:, None], None
            ring[:, pos % win].copy_(kv[:, 0])
            return ring[:, None, : min(end, win)], None
        prev = min(pos, win - 1)
        if prev:
            first = (pos - prev) % win
            ring_bf = _unpack_pertok_fp8_544b(ring, kv.dtype) if self.kv_fp8 else ring
            tail = ring_bf[:, first : first + prev]
            bank = torch.cat((tail, ring_bf[:, : prev - tail.size(1)], kv), 1)
        else:
            bank = kv
        take = min(t, win)
        slot = (end - take) % win
        n = min(take, win - slot)
        if self.kv_fp8:
            packed = _pack_pertok_fp8_544b(kv[:, t - take :])
            ring[:, slot : slot + n].copy_(packed[:, :n])
            if n < take:
                ring[:, : take - n].copy_(packed[:, n:])
        else:
            ring[:, slot : slot + n].copy_(kv[:, t - take : t - take + n])
            if n < take:
                ring[:, : take - n].copy_(kv[:, n - take :])
        w = min(end, win)
        pad = w - 1 - prev
        if pad:
            bank = F.pad(bank, (0, 0, pad, 0))
        windows = bank.unfold(1, w, 1).transpose(-1, -2)
        if not pad:
            return windows, None
        steps = torch.arange(t, device=kv.device)
        invalid = steps[:, None] + torch.arange(w, device=kv.device) < pad
        return windows, invalid[None].expand(b, -1, -1)

    def _append(self, x: torch.Tensor, pos: int):
        c, r, w = self.c, self.r, self.w
        if not pos:
            self.tail = None
        if r == 1:
            pooled = F.linear(x, w["compressor.wkv.weight"].to(x.dtype))
        else:
            raw = x if self.tail is None else torch.cat((self.tail, x), 1)
            complete = (raw.size(1) // r) * r
            self.tail = raw[:, complete:].clone() if raw.size(1) > complete else None
            if not complete:
                return
            z = F.linear(raw[:, :complete].float(), self.pool)
            vals, gate = z.unflatten(1, (-1, r)).chunk(2, -1)
            pooled = (vals * gate.softmax(2)).sum(2).to(x.dtype)
        latent = _rmsnorm(pooled, w["compressor.norm.weight"], c.norm_eps)
        left = pos // r
        right = left + pooled.size(1)
        table = self.table[left * r : right * r : r]
        if self.need_index:
            key = F.linear(latent, w["indexer.wk.weight"])
            key = _rmsnorm(key, w["indexer.k_norm.weight"], c.norm_eps)
            rot_key = _rotate(key, table)
            self.keys[:1, left:right].copy_(_quant(rot_key, 4, 32))
            if self.keys_mx4 is not None:
                _pack_mxfp4_keys_68b(rot_key, self.keys_mx4, left, self.keys_mx4_stride)
        if self.kv_fp8:
            self.kv[:1, left:right].copy_(_pack_pertok_fp8_544b(_rotate(latent, table)))
        else:
            self.kv[:1, left:right].copy_(_quant(_rotate(latent, table), 4, 16))

    def _select(self, x: torch.Tensor, index_q: torch.Tensor, pos: int, keys: torch.Tensor):
        c, w = self.c, self.w
        b, t, _ = x.shape
        width = keys.size(1)
        h, d = c.index_n_heads, c.index_head_dim
        block = c.candidate_block_size
        stable = b == 1 and t <= 6 and pos >= 16384
        use_blocks = width > c.candidate_topk_blocks * block and c.candidate_source_layer >= 0
        q = _quant(_rotate(index_q.view(b, t, h, d), self.table[pos : pos + t]), 4, 32)
        gain = F.linear(x, w["indexer.weights_proj.weight"]) * ((c.index_n_heads * d) ** -0.5)
        if t == 1 and not use_blocks:
            dot = torch.bmm(q[:, 0], keys.transpose(1, 2))
            scores = dot.relu_().mul_(gain[:, 0, :, None]).sum(1, keepdim=True)
            return _rank_topk(scores, c.index_topk, stable)[1].sort(-1).values
        rows = max(1, min(t, (1 << 23) // (b * h * width)))
        limits = torch.arange(pos + 1, pos + t + 1, device=x.device).view(1, t, 1) // self.r
        ids = torch.arange(width, device=x.device)
        chosen, candidates = [], []
        for lo in range(0, t, rows):
            hi = min(t, lo + rows)
            visible = limits[:, lo:hi]
            dot = torch.bmm(q[:, lo:hi].flatten(1, 2), keys.transpose(1, 2))
            scores = (dot.relu_().view(b, hi - lo, h, width) * gain[:, lo:hi, :, None]).sum(2)
            if t > 1:
                scores.masked_fill_(ids >= visible, -torch.inf)
            if use_blocks and self.layer == c.candidate_source_layer:
                candidates.append(_candidates(scores, visible, c.candidate_topk_blocks, block, stable=stable))
            elif use_blocks and self.layer > c.candidate_source_layer:
                keep = self.shared["candidate_blocks"][:, lo:hi]
                allowed = torch.zeros(b, hi - lo, math.ceil(width / block), dtype=torch.bool, device=x.device)
                allowed.scatter_(-1, keep, True)
                scores.masked_fill_(~allowed.repeat_interleave(block, -1)[..., :width], -torch.inf)
            values, picks = _rank_topk(scores, c.index_topk, stable)
            picks = picks.masked_fill(values == -torch.inf, -1)
            chosen.append(picks.sort(-1).values)
        if candidates:
            self.shared["candidate_blocks"] = torch.cat(candidates, dim=1)
        return torch.cat(chosen, dim=1)

    def _compressed(self, x: torch.Tensor, index_q: torch.Tensor | None, pos: int):
        b, t, _ = x.shape
        width = (pos + t) // self.r
        if self.produce:
            self._append(x, pos)
            self.shared["latent"] = self.kv[:b, :width]
            if self.need_index:
                self.shared["keys"] = self.keys[:b, :width]
                if self.keys_mx4 is not None:
                    self.shared["keys_mx4"] = self.keys_mx4
        latent = self.shared["latent"]
        if self.rank_indices:
            picks = None if width <= self.c.index_topk else self._select(x, index_q, pos, self.shared["keys"])
            self.shared["picks"] = picks
            self.shared.pop("spec_kv", None)
            if t == 1:
                self.shared["decode_kv"] = (
                    latent if picks is None else latent[0].index_select(0, picks.flatten())[None]
                )
        if t == 1:
            return self.shared["decode_kv"], None
        return latent, self.shared["picks"]

    def forward_prefill(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        b, t, _ = x.shape
        c, w = self.c, self.w
        table = self.table[pos : pos + t]
        qr, kv = F.linear(_quant(x), self.qkv).split((c.q_lora_rank, c.head_dim), -1)
        qr = _quant(_rmsnorm(qr, w["q_norm.weight"], c.norm_eps))
        kv = _quant(_rotate(_rmsnorm(kv, w["kv_norm.weight"], c.norm_eps), table))
        if self.rank_indices and (pos + t) // self.r > c.index_topk:
            q, index_q = F.linear(qr, self.joint_q).split(
                (self.h * c.head_dim, w["indexer.wq_b.weight"].size(0)), -1
            )
        else:
            q, index_q = F.linear(qr, w["wq_b.weight"]), None
        q = q.view(b, t, self.h, c.head_dim)

        sink = w["attn_sink"]
        window, mask = self._window(kv, pos)
        memory = picks = None
        if self.r:
            memory, picks = self._compressed(x, index_q, pos)
        if t == 1:
            if memory is not None and memory.size(1):
                mem_bf = _unpack_pertok_fp8_544b(memory, x.dtype) if self.kv_fp8 else memory
                window = torch.cat((window, mem_bf[:, None]), dim=2)
            mixed = _attend(_rotate(q, table), window, None, sink)
        else:
            q_rot = _rotate(q, table)
            outputs = []
            size = c.window_size + c.index_topk
            chunk = max(1, min(t, (1 << 23) // (size * b * c.head_dim)))
            for lo in range(0, t, chunk):
                hi = min(t, lo + chunk)
                bank = window[:, lo:hi]
                bad = None if mask is None else mask[:, lo:hi]
                if memory is not None and memory.size(1):
                    if picks is None:
                        mem_bf = _unpack_pertok_fp8_544b(memory, x.dtype) if self.kv_fp8 else memory
                        comp = mem_bf[:, None].expand(b, hi - lo, -1, -1)
                        visible = torch.arange(pos + lo + 1, pos + hi + 1, device=x.device) // self.r
                        invalid = (torch.arange(memory.size(1), device=x.device) >= visible[:, None])[None].expand(
                            b, -1, -1
                        )
                    else:
                        sel = picks[:, lo:hi]
                        invalid = sel < 0
                        mem_dim = memory.size(-1)
                        idx = sel.clamp_min(0).flatten(1)[:, :, None].expand(-1, -1, mem_dim)
                        comp = memory.gather(1, idx).view(b, hi - lo, -1, mem_dim)
                        if self.kv_fp8:
                            comp = _unpack_pertok_fp8_544b(comp, x.dtype)
                    bad = F.pad(invalid, (bank.size(2), 0), value=False) if bad is None else torch.cat((bad, invalid), 2)
                    bank = torch.cat((bank, comp), dim=2)
                outputs.append(_attend(q_rot[:, lo:hi], bank, bad, sink))
            mixed = torch.cat(outputs, dim=1)

        inp = _quant(_rotate(mixed, table, inverse=True).view(b, t, self.g, -1))
        down = F.linear(inp.squeeze(2), self.wo[0])
        partial = F.linear(_quant(down), w["wo_b.weight"]).float()
        dist.all_reduce(partial)
        self.batch, self.next_pos = b, pos + t
        return partial.to(x.dtype)


# ---------------------------------------------------------------------------
# Decoder, Journal, and DSpark Draft Model
# ---------------------------------------------------------------------------

class Layer:
    def __init__(self, cfg, layer_id: int, weights: dict[str, torch.Tensor], shared: dict, rank: int):
        self.attn = Attention(cfg, layer_id, weights, shared)
        self.moe = MoEWeights(cfg, weights, rank, WORLD)
        self.a = HC(cfg, weights, "attn")
        self.f = HC(cfg, weights, "ffn")
        self.engram = Engram(cfg, layer_id, weights, rank, WORLD) if layer_id in cfg.engram_layer_ids else None


class Decoder:
    def __init__(self, cfg, ckpt: Checkpoint, tokenizer: Tokenizer):
        self.c, self.rank, self.world, self.device = cfg, ckpt.rank, ckpt.world, ckpt.device
        self.hash = HashState(cfg, tokenizer, self.device)
        top = ckpt.layer(-1)
        self.embed = top["embed.weight"].contiguous()
        self.head = top["head.weight"].to(torch.bfloat16).contiguous()
        self.norm = top["norm.weight"].float().contiguous()
        self.vocab_start = self.rank * self.embed.size(0)
        self.onehot = torch.eye(cfg.hc_mult, dtype=torch.float32, device=self.device)[0].contiguous()
        self.shared: dict = {}
        self.layers = [Layer(cfg, i, ckpt.layer(i), self.shared, self.rank) for i in range(cfg.n_layers)]
        self.engrams = [self.layers[i].engram for i in cfg.engram_layer_ids]
        self.position = 0

    def embed_prefill(self, ids: torch.Tensor) -> torch.Tensor:
        local = ids - self.vocab_start
        invalid = (local < 0) | (local >= self.embed.size(0))
        h = F.embedding(local.masked_fill(invalid, 0), self.embed)
        h.masked_fill_(invalid[..., None], 0.0)
        dist.all_reduce(h)
        return h


class Journal:
    """Unified contiguous KV rings + compressed banks + undo log shared with device epilogue."""

    def __init__(self, model: Decoder, *, kv_fp8: bool = False):
        cap = model.c.max_seq_len
        self.cap = cap
        self.kv_fp8 = bool(kv_fp8)
        attn_list = [l.attn for l in model.layers]
        dev = attn_list[0].ring.device
        if self.kv_fp8:
            self.rings = torch.zeros((40, 1, 128, 544), dtype=torch.uint8, device=dev)
            self.bank = torch.zeros(((3 * (cap // 2) + cap) * 800,), dtype=torch.uint8, device=dev)
            self.log = torch.zeros((6 * (40 * 544 + 4 * 800),), dtype=torch.uint8, device=dev)
        else:
            self.rings = attn_list[0].ring.new_zeros(40, 1, 128, 512)
            self.bank = self.rings.new_zeros((3 * (cap // 2) + cap) * 640)
            self.log = self.bank.new_zeros(6 * (40 * 512 + 4 * 640))
        self.history = model.hash.table.new_zeros(3)
        self.table = model.hash.table
        full_pad = ((max(cap, 17920) + 511) // 512) * 512
        mx4_strides = [(full_pad // a.r) + 512 for a in attn_list if a.produce]
        self.keys_mx4 = torch.zeros(sum(mx4_strides) * 68, dtype=torch.uint8, device=dev)
        offset = 0
        off_mx4 = 0
        for a, ring in zip(attn_list, self.rings.unbind()):
            a.kv_fp8 = self.kv_fp8
            a.ring = ring
            if a.produce:
                n = cap // a.r
                if self.kv_fp8:
                    a.kv = self.bank[offset : offset + n * 544].view(1, n, 544)
                    a.keys = self.bank[offset + n * 544 : offset + n * 800].view(torch.bfloat16).view(1, n, 128)
                    offset += n * 800
                else:
                    a.kv = self.bank[offset : offset + n * 512].view(1, n, 512)
                    a.keys = self.bank[offset + n * 512 : offset + n * 640].view(1, n, 128)
                    offset += n * 640
                stride = (full_pad // a.r) + 512
                a.keys_mx4_stride = stride
                a.keys_mx4 = self.keys_mx4[off_mx4 : off_mx4 + stride * 68]
                off_mx4 += stride * 68


class DraftStage:
    def __init__(self, cfg, stage_id: int, weights: dict[str, torch.Tensor], rank: int):
        self.c = cfg
        self.a = HC(cfg, weights, "attn")
        self.f = HC(cfg, weights, "ffn")
        self.moe = MoEWeights(cfg, weights, rank, WORLD)
        self.groups = cfg.o_groups // WORLD
        self.sink = weights["attn.attn_sink"].float().contiguous()
        self.q_norm = weights["attn.q_norm.weight"].float().contiguous()
        self.kv_norm = weights["attn.kv_norm.weight"].float().contiguous()
        self.qkv = torch.cat((weights["attn.wq_a.weight"], weights["attn.wkv.weight"])).to(torch.bfloat16).contiguous()
        self.wq_b = weights["attn.wq_b.weight"].to(torch.bfloat16).contiguous()
        self.wo_a = weights["attn.wo_a.weight"].view(self.groups, cfg.o_lora_rank, -1).to(torch.bfloat16).contiguous()
        self.wo_b = weights["attn.wo_b.weight"].to(torch.bfloat16).contiguous()
        self.ring = self.qkv.new_zeros(1, cfg.window_size, cfg.head_dim)


@torch.no_grad()
def build_draft_l0_lut(embed_full_bf16: torch.Tensor, stage0: DraftStage) -> torch.Tensor:
    """Offline exact Draft Stage-0 Token LUT: [V, 9312] uint8 (q_bf16[4096] | wkv_bf16[512] | hc_f32[24])."""
    dev = embed_full_bf16.device
    vocab_size = int(embed_full_bf16.shape[0])
    lut = torch.empty((vocab_size, 9312), dtype=torch.uint8, device=dev)
    hc = stage0.a
    eps = float(stage0.c.norm_eps)
    hc_eps = float(hc.eps)
    rms_eps = float(hc.rms_eps)
    rounds = int(hc.rounds)
    w_qkv = stage0.qkv.to(torch.bfloat16).contiguous()
    w_qb = stage0.wq_b.to(torch.bfloat16).contiguous()
    qn_w = stage0.q_norm.float().to(dev)
    hc_n = hc.norm.float().to(dev)
    # Stage-0 input h is 4x replicated embed[tid], so flat_h @ fn_4x == embed @ sum_4_chunks(fn).
    fn_sum = hc.fn.float().to(dev).view(24, 4, 5120).sum(dim=1).contiguous()
    b0, b1, b2 = hc.base.float().to(dev).split([4, 4, 16])
    s0, s1, s2 = hc.scale.float().to(dev).unbind(0)
    for start in range(0, vocab_size, 4096):
        end = min(start + 4096, vocab_size)
        x = embed_full_bf16[start:end].float()
        inv_rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
        g0, g1, g2 = (F.linear(x, fn_sum) * inv_rms).split([4, 4, 16], dim=-1)
        n_pre = torch.sigmoid(g0 * s0 + b0) + hc_eps
        n_post = 2.0 * torch.sigmoid(g1 * s1 + b1)
        m = _sinkhorn((g2 * s2 + b2).unflatten(-1, (4, 4)), rounds, hc_eps)
        hc_cat = torch.cat([n_pre, n_post, m.flatten(-2)], dim=-1).contiguous()
        y_norm = (x * inv_rms * hc_n).to(torch.bfloat16)
        both = F.linear(y_norm, w_qkv)
        q_raw = both[:, :1280].float()
        wkv = both[:, 1280:].contiguous()
        q_n = (q_raw * torch.rsqrt(q_raw.square().mean(-1, keepdim=True) + eps) * qn_w).to(torch.bfloat16)
        q_out = F.linear(q_n, w_qb).contiguous()
        lut[start:end, :8192] = q_out.view(torch.uint8)
        lut[start:end, 8192:9216] = wkv.view(torch.uint8)
        lut[start:end, 9216:9312] = hc_cat.view(torch.uint8)
    return lut


@torch.no_grad()
def build_target_l0_lut(embed_full_bf16: torch.Tensor, layer0: Layer) -> torch.Tensor:
    """Offline exact Target Layer-0 Token LUT: [V, 9312] uint8 (q_bf16[4096] | wkv_bf16[512] | hc_f32[24])."""
    dev = embed_full_bf16.device
    vocab_size = int(embed_full_bf16.shape[0])
    lut = torch.empty((vocab_size, 9312), dtype=torch.uint8, device=dev)
    attn = layer0.attn
    hc = layer0.a
    eps = float(attn.c.norm_eps)
    q_lora = int(attn.c.q_lora_rank)
    hc_eps = float(hc.eps)
    rms_eps = float(hc.rms_eps)
    rounds = int(hc.rounds)
    w_qkv = attn.qkv.to(torch.bfloat16).contiguous()
    w_qb = attn.w["wq_b.weight"].to(torch.bfloat16).contiguous()
    qn_w = attn.w["q_norm.weight"].float().to(dev)
    hc_n = hc.norm.float().to(dev)
    # Layer-0 input h is 4x replicated embed[tid], so flat_h @ fn_4x == embed @ sum_4_chunks(fn).
    fn_sum = hc.fn.float().to(dev).view(24, 4, 5120).sum(dim=1).contiguous()
    b0, b1, b2 = hc.base.float().to(dev).split([4, 4, 16])
    s0, s1, s2 = hc.scale.float().to(dev).unbind(0)
    for start in range(0, vocab_size, 4096):
        end = min(start + 4096, vocab_size)
        x = embed_full_bf16[start:end].float()
        inv_rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
        g0, g1, g2 = (F.linear(x, fn_sum) * inv_rms).split([4, 4, 16], dim=-1)
        n_pre = torch.sigmoid(g0 * s0 + b0) + hc_eps
        n_post = 2.0 * torch.sigmoid(g1 * s1 + b1)
        m = _sinkhorn((g2 * s2 + b2).unflatten(-1, (4, 4)), rounds, hc_eps)
        hc_cat = torch.cat([n_pre, n_post, m.flatten(-2)], dim=-1).contiguous()
        y_norm = (x * inv_rms * hc_n).to(torch.bfloat16)
        both = F.linear(y_norm, w_qkv)
        q_raw = both[:, :q_lora].float()
        wkv = both[:, q_lora:].contiguous()
        q_n = (q_raw * torch.rsqrt(q_raw.square().mean(-1, keepdim=True) + eps) * qn_w).to(torch.bfloat16)
        q_out = F.linear(q_n, w_qb).contiguous()
        lut[start:end, :8192] = q_out.view(torch.uint8)
        lut[start:end, 8192:9216] = wkv.view(torch.uint8)
        lut[start:end, 9216:9312] = hc_cat.view(torch.uint8)
    return lut


class DSpark:
    def __init__(self, model: Decoder, ckpt: Checkpoint):
        self.model = model
        self.device = model.device
        self.rank = model.rank
        self.c = c = copy(model.c)
        c.n_routed_experts = c.dspark_n_routed_experts
        c.n_activated_experts = c.dspark_n_activated_experts
        self.block = int(c.dspark_block_size)  # 5
        self.table = model.shared[("rope", False)]
        self.stages: list[DraftStage] = []
        for i in range(c.n_mtp_layers):
            w = ckpt.draft_layer(i)
            self.stages.append(DraftStage(c, i, w, self.rank))
            if i == 0:
                self.main_proj = w["main_proj.weight"].to(torch.bfloat16).contiguous()
                self.main_norm = w["main_norm.weight"].float().contiguous()
            if i == c.n_mtp_layers - 1:
                self.norm = w["norm.weight"].float().contiguous()
                embed_shard = w["markov_head.embed.weight"].contiguous()
                self.markov_head = w["markov_head.head.weight"].float().contiguous()
        self.seed_wkv = torch.cat([s.qkv[-c.head_dim :] for s in self.stages]).contiguous()
        self.seed_norm = torch.stack([s.kv_norm for s in self.stages]).contiguous()
        self.markov_embed = embed_shard.new_empty(c.vocab_size, c.dspark_markov_rank)
        dist.all_gather_into_tensor(self.markov_embed, embed_shard)
        self.position = 0

    def seed_prefill(self, hidden: torch.Tensor, pos: int) -> None:
        c, win = self.c, self.c.window_size
        width = hidden.size(1)
        end = pos + width
        keep = min(width, win)
        h = hidden[:, -keep:].to(torch.bfloat16).contiguous()
        main = _rmsnorm(F.linear(_quant(h), self.main_proj), self.main_norm, c.norm_eps)
        kv = F.linear(_quant(main), self.seed_wkv).unflatten(-1, (len(self.stages), c.head_dim))
        kv = _quant(_rotate(_rmsnorm(kv, self.seed_norm, c.norm_eps), self.table[end - keep : end]))
        slot = (end - keep) % win
        first = min(keep, win - slot)
        for stage, data in zip(self.stages, kv.unbind(2)):
            stage.ring[:, slot : slot + first].copy_(data[:, :first])
            if first < keep:
                stage.ring[:, : keep - first].copy_(data[:, first:])
        self.position = end


# ---------------------------------------------------------------------------
# Top-Level PD-Integrated TPOT41 Engine
# ---------------------------------------------------------------------------

def _build_base_prefix_ids(tokenizer: Tokenizer, target_len: int = BASE_POS) -> list[int]:
    bos_id = tokenizer.token_to_id("<｜begin▁of▁sentence｜>")
    if bos_id is None:
        raise RuntimeError("missing <｜begin▁of▁sentence｜> in tokenizer")
    preamble_ids = tokenizer.encode(_SYSTEM_PREAMBLE, add_special_tokens=False).ids
    nl_id = tokenizer.encode("\n", add_special_tokens=False).ids[0]
    ids = [bos_id]
    if len(ids) + len(preamble_ids) < target_len:
        pad_count = target_len - len(ids) - len(preamble_ids)
        ids.extend([nl_id] * pad_count)
        ids.extend(preamble_ids)
    else:
        ids.extend(preamble_ids[: target_len - 1])
    return ids


def _gather_full_embed(shard: torch.Tensor, world: int) -> torch.Tensor:
    """Chunked all_gather (<=33 MiB total/call) so HCCL stays on AIV channels without AICPU_TS fallback."""
    rows_per_rank, dim = shard.shape
    full = shard.new_empty(rows_per_rank * world, dim)
    row_bytes = max(1, dim * shard.element_size())
    chunk_rows = max(1, (4 * 1024 * 1024) // row_bytes)  # ~4 MiB/rank -> ~32 MiB total (< 64 MiB AIV threshold)
    buf = shard.new_empty(world, chunk_rows, dim)
    for r0 in range(0, rows_per_rank, chunk_rows):
        r1 = min(r0 + chunk_rows, rows_per_rank)
        n = r1 - r0
        dst = buf if n == chunk_rows else shard.new_empty(world, n, dim)
        dist.all_gather_into_tensor(dst, shard[r0:r1].contiguous())
        for rk in range(world):
            full[rk * rows_per_rank + r0 : rk * rows_per_rank + r1].copy_(dst[rk])
    return full


class TPOTEngine:
    """Single-stream 8-card PD-integrated DeepSeek-V4.1 engine with permanent 94-kernel NPUGraph."""

    @torch.inference_mode()
    def __init__(self, model_dir: str | Path, *, max_seq_len: int = 524288):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        if self.world != WORLD:
            raise RuntimeError(f"TPOTEngine requires 8 NPU ranks, got {self.world}")
        self.device = torch.device(f"npu:{self.rank}")
        self.stream = torch.npu.Stream(device=self.device)
        self.stream.wait_stream(torch.npu.current_stream(self.device))
        torch.npu.set_stream(self.stream)

        # Initialize 8-rank HCCL MTE UB_MEM collective domain
        self.reducer = DirectReduce()
        if self.rank == 0:
            print("TP8 transport ready: hccl", flush=True)

        t0 = time.perf_counter()
        root = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.eos_id = self.tokenizer.token_to_id("<｜end▁of▁sentence｜>")
        self.cfg = load_config(root, max_seq_len=max_seq_len)
        if self.rank == 0:
            print(f"[TPOT41] Loading DeepSeek-V4.1 weights from {root} ...", flush=True)
        ckpt = Checkpoint(root, self.cfg, self.rank, self.world, self.device)
        self.model = Decoder(self.cfg, ckpt, self.tokenizer)
        self.journal = Journal(self.model, kv_fp8=bool(self.reducer.build_config.get("kv_fp8", 0)))
        self.draft = DSpark(self.model, ckpt)
        ckpt.close_mmaps()

        if self.rank == 0:
            print("[TPOT41] Packing Pure TP8 MoE & MXFP8 native operators ...", flush=True)
        self.comm_ops = CommOps(self.reducer)
        self.target_moe = TargetMoE(self.model.layers, self.rank)
        self.draft_moe = DraftMoE(self.draft.stages, self.reducer)
        self._fuse_draft_layer = os.environ.get("TPOT41_FUSE_DRAFT_LAYER", "0") == "1"
        self._fuse_draft_chain = (
            self._fuse_draft_layer and os.environ.get("TPOT41_FUSE_DRAFT_CHAIN", "0") == "1"
        )
        self._use_draft_l0_lut = (
            self._fuse_draft_chain
            and os.environ.get("TPOT41_FUSE_JE_DRAFT_CHAIN", "1") == "1"
            and os.environ.get("TPOT41_DRAFT_L0_LUT", "1") == "1"
        )
        self._fuse_target_40l = os.environ.get("TPOT41_FUSE_TARGET_40L", "0") == "1"
        self._use_target_l0_lut = (
            self._fuse_target_40l
            and os.environ.get("TPOT41_TARGET_L0_LUT", "1") == "1"
        )
        self._draft_l0_lut: torch.Tensor | None = None
        self._target_l0_lut: torch.Tensor | None = None
        self._local_embed = os.environ.get("TPOT41_LOCAL_EMBED", "0") == "1"
        self.model.embed_full = None
        if self._use_draft_l0_lut or self._use_target_l0_lut or self._local_embed:
            embed_full = _gather_full_embed(self.model.embed, self.world)
            if self._use_draft_l0_lut:
                self._draft_l0_lut = build_draft_l0_lut(embed_full, self.draft.stages[0])
            if self._use_target_l0_lut:
                self._target_l0_lut = build_target_l0_lut(embed_full, self.model.layers[0])
            if self._local_embed:
                self.model.embed_full = embed_full
            else:
                del embed_full
        self.normal_attn = NormalAttn(self.model.layers, self.reducer)
        self.indexed_attn = IndexedAttn(self.model.layers, self.reducer)
        self.draft_attn = DraftAttn(self.draft.stages, self.reducer)
        self.input_engram = InputEngram(
            self.model.hash, self.model.engrams, self.model.embed, self.model.vocab_start, self.reducer
        )
        self.spec_ops = SpecOps(self.model, self.draft, self.reducer)
        self._fuse_normal_moe = os.environ.get("TPOT41_FUSE_NORMAL_MOE", "0") == "1"
        self._fuse_normal_chain = (
            self._fuse_normal_moe and os.environ.get("TPOT41_FUSE_NORMAL_CHAIN", "0") == "1"
        )
        self.fused_normal_moe = (
            FusedNormalMoE(self.model.layers, self.normal_attn, self.target_moe, self.reducer)
            if self._fuse_normal_moe
            else None
        )
        if self._fuse_normal_chain and self.fused_normal_moe is not None:
            self.fused_normal_moe.build_chains([
                (0, 1),
                (3, 4, 5, 6, 7),
                (9, 10, 11, 12, 13),
                (15, 16, 17, 18, 19),
                (21, 22, 23),
                (25, 26, 27),
                (29, 30, 31),
                (33, 34, 35),
                (37, 38, 39),
            ])
        self._fuse_indexed_moe = os.environ.get("TPOT41_FUSE_INDEXED_MOE", "0") == "1"
        self.fused_indexed_moe = (
            FusedIndexedMoE(self.model.layers, self.indexed_attn, self.target_moe, self.reducer)
            if self._fuse_indexed_moe
            else None
        )
        self.fused_target_40l = (
            FusedTarget40L(
                self.model.layers,
                self.normal_attn,
                self.indexed_attn,
                self.target_moe,
                self.reducer,
                fused_normal_moe=self.fused_normal_moe,
                fused_indexed_moe=self.fused_indexed_moe,
                target_l0_lut=self._target_l0_lut,
            )
            if self._fuse_target_40l
            else None
        )
        self.fused_draft_layer = (
            FusedDraftLayer(
                self.draft.stages,
                self.draft_attn,
                self.draft_moe,
                self.reducer,
                l0_lut=self._draft_l0_lut,
            )
            if self._fuse_draft_layer
            else None
        )
        if self._fuse_draft_chain and self.fused_draft_layer is not None:
            self.fused_draft_layer.build_chain()
        self._fuse_je_draft_chain = (
            self._fuse_draft_chain
            and self.fused_draft_layer is not None
            and self.fused_draft_layer.has_je_chain
            and os.environ.get("TPOT41_FUSE_JE_DRAFT_CHAIN", "1") == "1"
        )
        _fuse_pairs = os.environ.get("TPOT41_FUSE_BOOKEND_PAIRS", "0") == "1"
        self._fuse_verifier_seed = (
            os.environ.get("TPOT41_FUSE_VERIFIER_SEED", "1" if _fuse_pairs else "0") == "1"
        )
        self._fuse_draft_tail_input = (
            os.environ.get("TPOT41_FUSE_DRAFT_TAIL_INPUT", "1" if _fuse_pairs else "0") == "1"
        )
        # Wave-63A 4 -> 2 Persistent Fusion (SuperKernel A = Draft 3L + PairA, SuperKernel B = Target 40L + PairB)
        _fuse_4_to_2 = os.environ.get("TPOT41_FUSE_4_TO_2", "1") == "1"
        self._fuse_super_a = (
            os.environ.get("TPOT41_FUSE_SUPER_A", "1" if _fuse_4_to_2 else "0") == "1"
            and self._fuse_je_draft_chain
            and self._use_draft_l0_lut
            and self._fuse_draft_tail_input
            and self.fused_draft_layer is not None
            and self.fused_draft_layer.bf16_wire
            and self.spec_ops.draft_markov_topk == 0
        )
        self.super_draft_pair_a = (
            SuperDraftPairA(self.fused_draft_layer, self.spec_ops)
            if self._fuse_super_a
            else None
        )
        self._fuse_super_b = (
            os.environ.get("TPOT41_FUSE_SUPER_B", "1" if _fuse_4_to_2 else "0") == "1"
            and self._fuse_target_40l
            and self._fuse_verifier_seed
            and self.fused_target_40l is not None
            and not self.fused_target_40l.bf16_wire
        )
        self.super_target_pair_b = (
            SuperTargetPairB(self.fused_target_40l, self.spec_ops)
            if self._fuse_super_b
            else None
        )
        self._recv_pairs_1 = torch.empty((WORLD, 2), dtype=torch.float32, device=self.device)

        # Pre-cache 1,024-token base system prefix once & snapshot HBM state
        self.start_pos = BASE_POS
        self.stop_pos = max_seq_len - 8
        base_ids = torch.tensor([_build_base_prefix_ids(self.tokenizer, BASE_POS)], dtype=torch.int64, device=self.device)
        self.base_anchor = self._prefill_tokens(base_ids, start_pos=0)
        self.base_rings = self.journal.rings.clone()
        self.base_draft_rings = [s.ring.clone() for s in self.draft.stages]
        self.base_history = self.model.hash.history.clone()

        # Capture permanent 92-kernel speculative NPUGraph covering [1024 .. stop_pos)
        if self.rank == 0:
            print("[TPOT41] Capturing permanent 92-kernel speculative NPUGraph ...", flush=True)
        self._init_spec_graph()
        torch.npu.synchronize()
        dist.barrier()
        if self.rank == 0:
            free_gib, total_gib = (x / (1024**3) for x in torch.npu.mem_get_info())
            kv_gib = (self.journal.rings.nbytes + self.journal.bank.nbytes) / (1024**3)
            print(
                f"[TPOT41] Engine ready in {time.perf_counter() - t0:.1f}s "
                f"(KV cache reserved: {max_seq_len // 1024}K / {kv_gib:.2f} GiB, "
                f"HBM used: {total_gib - free_gib:.1f}/{total_gib:.1f} GiB).",
                flush=True,
            )

    @torch.inference_mode()
    def _prefill_tokens(self, ids: torch.Tensor, *, start_pos: int, chunk_size: int = 128) -> torch.Tensor:
        total = ids.size(1)
        pos = start_pos
        if start_pos == 0:
            self.model.shared.clear()
            for layer in self.model.layers:
                layer.attn.next_pos = 0
                layer.attn.batch = 0
                layer.attn.tail = None
            self.draft.position = 0

        last_x = None
        for lo in range(0, total, chunk_size):
            hi = min(total, lo + chunk_size)
            chunk = ids[:, lo:hi]
            hashes = self.model.hash.compute_prefill(chunk, pos)
            engram_vals = lookup_engrams_prefill(self.model.engrams, hashes)
            word = self.model.embed_prefill(chunk)
            h = word.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
            pre = self.model.onehot.expand(1, hi - lo, 4).contiguous()

            pending = None
            taps = []
            for i, layer in enumerate(self.model.layers):
                if pending is not None:
                    h = layer.a.finish_ref(h, *pending)
                if layer.engram is not None:
                    j = 0 if i == 1 else 1
                    h = layer.engram.inject_ref(h, engram_vals[j])
                x, pre, post, comb = layer.a.prepare_ref(h, pre)
                if i in (37, 38, 39):
                    taps.append(h.float().mean(dim=2).to(torch.bfloat16))
                attn_out = layer.attn.forward_prefill(x, pos)
                h, summed, pre, post, comb = self.target_moe.run_prefill(i, h, attn_out, post, comb, pre)
                pending = (summed, post, comb)

            self.draft.seed_prefill(torch.cat(taps, dim=-1), pos)
            pos = start_pos + hi
            self.model.position = pos
            if hi == total:
                last_x = self.model.layers[-1].f.head_input_ref(h, *pending, pre, self.model.norm)

        pair = self.spec_ops.vocab_top1(last_x.contiguous(), self.model.head, self.model.vocab_start)
        dist.all_gather_into_tensor(self._recv_pairs_1, pair)
        return self.spec_ops.vocab_pick(self._recv_pairs_1).view(1, 1)

    def _restore_base_1024(self) -> None:
        self.journal.rings.copy_(self.base_rings)
        for stage, saved in zip(self.draft.stages, self.base_draft_rings):
            stage.ring.copy_(saved)
        self.model.hash.history.copy_(self.base_history)
        self.model.hash.position = BASE_POS
        self.model.position = BASE_POS
        self.draft.position = BASE_POS
        self.model.shared.clear()
        for layer in self.model.layers:
            a = layer.attn
            a.next_pos = BASE_POS
            a.batch = 1
            a.tail = None
            if a.produce:
                w = BASE_POS // a.r
                self.model.shared["latent"] = a.kv[:1, :w]
                if a.need_index:
                    self.model.shared["keys"] = a.keys[:1, :w]
                    self.model.shared["keys_mx4"] = a.keys_mx4

    def _seed_graph_state(self, pos: int, anchor: torch.Tensor) -> None:
        self.g_token.copy_(anchor)
        self.g_cursor.fill_(pos)
        if pos & 1:
            for idx, lid in enumerate(PAIRS):
                self.g_tails[idx].copy_(self.model.layers[lid].attn.tail)
        else:
            self.g_tails.zero_()

    def _graph_step_body(self, pkt_slot: int = 0) -> None:
        dpre = self.g_draft_pre
        dpending = None
        if self._fuse_super_a and self.super_draft_pair_a is not None:
            # Wave-63A SuperKernel A: Fused Draft 3L (JE + L0LUT) + PairA (DraftTail + InputEngram) in 1 kernel!
            draft_embed = self.model.embed_full if self.model.embed_full is not None else self.model.embed
            projections, h, pre = self.super_draft_pair_a(
                self.g_draft_ids,
                draft_embed,
                self.journal,
                self.model.hash.history,
                self.g_cursor,
                self.draft.table,
                self.g_window,
                self.g_draft_h,
                dpre,
                self.draft,
                self.input_engram,
                self.g_token,
                self.g_proposed,
                self.g_block,
                T=int(self.g_dummy.size(1)),
                start_pos=self.start_pos,
                stop=self.stop_pos,
                repeat=4,
            )
        else:
            if self._fuse_je_draft_chain:
                assert self.fused_draft_layer is not None
                # 1. 4-Kernel Fusion: Fused journal backup + RoPE slice + Local/Sharded Embed + 3-stage Draft chain
                draft_embed = self.model.embed_full if self.model.embed_full is not None else self.model.embed
                dh, d_ffn, dpre, dpost, dcomb = self.fused_draft_layer.run_je_chain(
                    self.g_draft_ids,
                    draft_embed,
                    self.journal,
                    self.model.hash.history,
                    self.g_cursor,
                    self.draft.table,
                    self.g_window,
                    self.g_draft_h,
                    dpre,
                    T=int(self.g_dummy.size(1)),
                    start_pos=self.start_pos,
                    stop=self.stop_pos,
                    repeat=4,
                )
                dpending = (d_ffn, dpost, dcomb)
            else:
                # 1. Fused journal backup + 5-row Draft RoPE slice + owner-routed DSpark ShardedEmbed
                dh = self.comm_ops.journal_and_sharded_embed(
                    self.g_draft_ids,
                    self.model.embed,
                    self.journal,
                    self.model.hash.history,
                    self.g_cursor,
                    self.draft.table,
                    self.g_window,
                    T=int(self.g_dummy.size(1)),
                    start_pos=self.start_pos,
                    stop=self.stop_pos,
                    repeat=4,
                    out=self.g_draft_h,
                )
                if self._fuse_draft_chain:
                    assert self.fused_draft_layer is not None
                    dh, d_ffn, dpre, dpost, dcomb = self.fused_draft_layer.run_chain(
                        dh, dpre, self.g_window, pending=None
                    )
                    dpending = (d_ffn, dpost, dcomb)
                else:
                    for s_idx in range(3):
                        if self._fuse_draft_layer:
                            assert self.fused_draft_layer is not None
                            dh, d_ffn, dpre, dpost, dcomb = self.fused_draft_layer(
                                s_idx, dh, dpre, self.g_window, pending=dpending
                            )
                        else:
                            dh, d_attn, dpre, dpost, dcomb = self.draft_attn.forward_hc(
                                s_idx, dh, dpre, self.g_window, pending=dpending
                            )
                            dh, d_ffn, dpre, dpost, dcomb = self.draft_moe(s_idx, dh, d_attn, dpost, dcomb, dpre)
                        dpending = (d_ffn, dpost, dcomb)
            if self._fuse_draft_tail_input:
                projections, h, pre = self.spec_ops.fused_draft_tail_input(
                    self.draft, self.input_engram, dh, dpending[0], dpending[1], dpending[2], dpre,
                    self.g_token, self.g_proposed, self.g_block,
                )
            else:
                self.spec_ops.draft_tail(
                    self.draft, dh, dpending[0], dpending[1], dpending[2], dpre,
                    self.g_token, self.g_proposed, self.g_block,
                )

                # 2. Target 40-Layer Speculative Verification (T=6)
                projections, h, pre = self.input_engram(self.g_block)
        pending = None
        pair_inputs: list[torch.Tensor | None] = [None, None, None]

        if self._fuse_super_b and self.super_target_pair_b is not None:
            # Wave-63A SuperKernel B: Fused Target 40L (comm_prod) + PairB (Verifier + Seed) in 1 kernel!
            self.super_target_pair_b(
                h,
                pre,
                self.start_pos,
                self.g_cursor,
                tap=self.g_tap,
                engram_kvs=projections,
                tails=self.g_tails,
                l0_ids=self.g_block,
                model=self.model,
                draft=self.draft,
                journal=self.journal,
                block=self.g_block,
                target_buf=self.g_target_ring[pkt_slot],
                keep=self.g_keep_ring[pkt_slot],
                accepted=self.g_accepted_ring[pkt_slot],
                token=self.g_token,
                words=self.g_words,
                history=self.model.hash.history,
                seed_hidden=self.g_tap.view(1, 6, 3 * 5120),
                start_pos=self.start_pos,
                stop=self.stop_pos,
                prev_cursor_out=self.g_prev_cursor_ring[pkt_slot],
            )
            return

        if self._fuse_target_40l:
            assert self.fused_target_40l is not None
            h, summed, pre, post, comb, pair_inputs = self.fused_target_40l(
                h,
                pre,
                self.start_pos,
                self.g_cursor,
                tap=self.g_tap,
                engram_kvs=projections,
                tails=self.g_tails,
                l0_ids=self.g_block,
            )
            pending = (summed, post, comb)
        else:
            skip_until = -1
            for i, layer in enumerate(self.model.layers):
                if i <= skip_until:
                    continue
                if (
                    self._fuse_normal_chain
                    and self.fused_normal_moe is not None
                    and i in self.fused_normal_moe.chains
                ):
                    ch = self.fused_normal_moe.chains[i]
                    kv_arg = projections[0] if i == 0 else None
                    tap_arg = self.g_tap if i == 37 else None
                    h, summed, pre, post, comb = self.fused_normal_moe.run_chain(
                        i, h, pre, pending, self.start_pos, self.g_cursor,
                        tap=tap_arg, engram_kv=kv_arg,
                    )
                    pending = (summed, post, comb)
                    skip_until = ch.layer_ids[-1]
                    continue
                a = layer.attn
                if layer.engram is not None:
                    kv = projections[0 if i == 1 else 1]
                    assert pending is not None
                    if i == 14:
                        if self._fuse_indexed_moe:
                            assert self.fused_indexed_moe is not None
                            h, y_1x6, summed, pre, post, comb = self.fused_indexed_moe(
                                i, h, pre, pending, self.start_pos, self.g_cursor, self.g_tails[2],
                                engram_kv=kv,
                            )
                            pair_inputs[2] = y_1x6
                            pending = (summed, post, comb)
                            continue
                        h, y_1x6, attn_out, pre, post, comb = self.indexed_attn.run_fused_hc_engram(
                            layer.a, a, h, pre, pending, layer.engram, kv,
                            self.start_pos, self.g_cursor, self.g_tails[2],
                        )
                        pair_inputs[2] = y_1x6
                    else:
                        if self._fuse_normal_moe:
                            assert self.fused_normal_moe is not None
                            h, summed, pre, post, comb = self.fused_normal_moe(
                                i, h, pre, pending, self.start_pos, self.g_cursor, engram_kv=kv
                            )
                            pending = (summed, post, comb)
                            continue
                        h, attn_out, pre, post, comb = self.normal_attn.run_fused_hc_engram(
                            layer.a, a, h, pre, pending, layer.engram, kv,
                            self.start_pos, self.g_cursor,
                        )
                elif a.rank_indices:
                    tail_slot = self.g_tails[0] if i == 2 else (self.g_tails[1] if i == 8 else None)
                    if self._fuse_indexed_moe:
                        assert self.fused_indexed_moe is not None
                        h, y_1x6, summed, pre, post, comb = self.fused_indexed_moe(
                            i, h, pre, pending, self.start_pos, self.g_cursor, tail_slot,
                        )
                        if i == 2:
                            pair_inputs[0] = y_1x6
                        elif i == 8:
                            pair_inputs[1] = y_1x6
                        pending = (summed, post, comb)
                        continue
                    h, y_1x6, attn_out, pre, post, comb = self.indexed_attn.run_fused_hc(
                        layer.a, a, h, pre, pending, self.start_pos, self.g_cursor, tail_slot
                    )
                    if i == 2:
                        pair_inputs[0] = y_1x6
                    elif i == 8:
                        pair_inputs[1] = y_1x6
                else:
                    tap_buf = self.g_tap if i >= 37 else None
                    if self._fuse_normal_moe:
                        assert self.fused_normal_moe is not None
                        h, summed, pre, post, comb = self.fused_normal_moe(
                            i, h, pre, pending, self.start_pos, self.g_cursor,
                            tap=tap_buf, tap_index=(i - 37),
                        )
                        pending = (summed, post, comb)
                        continue
                    h, attn_out, pre, post, comb = self.normal_attn.run_fused_hc(
                        layer.a, a, h, pre, pending, self.start_pos, self.g_cursor,
                        tap=tap_buf, tap_index=(i - 37),
                    )

                h, summed, pre, post, comb = self.target_moe(i, h, attn_out.view(6, 1, 5120), post, comb, pre)
                pending = (summed, post, comb)

        # 4. Fused Verifier Epilogue + Dynamic MXFP8 DSpark Seed (writes directly to g_out_pkt_ring[pkt_slot])
        if self._fuse_verifier_seed:
            self.spec_ops.fused_verifier_seed(
                self.model,
                self.draft,
                self.journal,
                h, pending[0], pending[1], pending[2], pre,
                self.g_block,
                self.g_target_ring[pkt_slot],
                self.g_cursor,
                self.g_keep_ring[pkt_slot],
                self.g_accepted_ring[pkt_slot],
                self.g_token,
                self.g_words,
                self.model.hash.history,
                pair_inputs,  # type: ignore[arg-type]
                self.g_tails,
                self.g_tap.view(1, 6, 3 * 5120),
                start_pos=self.start_pos,
                stop=self.stop_pos,
                prev_cursor_out=self.g_prev_cursor_ring[pkt_slot],
            )
        else:
            prev_cur = self.spec_ops.verifier_epilogue(
                self.model,
                self.journal,
                h, pending[0], pending[1], pending[2], pre,
                self.g_block,
                self.g_target_ring[pkt_slot],
                self.g_cursor,
                self.g_keep_ring[pkt_slot],
                self.g_accepted_ring[pkt_slot],
                self.g_token,
                self.g_words,
                self.model.hash.history,
                pair_inputs,  # type: ignore[arg-type]
                self.g_tails,
                start_pos=self.start_pos,
                stop=self.stop_pos,
                prev_cursor_out=self.g_prev_cursor_ring[pkt_slot],
            )
            self.spec_ops.seed_dynamic(
                self.draft,
                self.g_tap.view(1, 6, 3 * 5120),
                prev_cur,
                self.g_keep_ring[pkt_slot],
                start_pos=self.start_pos,
                stop=self.stop_pos,
            )

    def _init_spec_graph(self) -> None:
        dev = self.device
        self.g_draft_ids = torch.full(
            (1, 5), int(self.draft.c.dspark_noise_token_id), dtype=torch.int64, device=dev
        )
        # Alias g_token directly to slot 0 of g_draft_ids to eliminate per-step copy kernel inside NPUGraph
        self.g_token = self.g_draft_ids[:, :1]
        self.g_token.copy_(self.base_anchor)
        self.g_draft_h = torch.empty((5, 1, 4, 5120), dtype=torch.bfloat16, device=dev)
        self.g_words = torch.empty((1, self.stop_pos - self.start_pos), dtype=torch.int64, device=dev)
        # Persistent device cursor + 2-slot ping-pong 80B packet ring [prev_cursor, keep, accepted] + [target_0..5]
        # Eliminates inter-replay D2D copy on self.stream while remaining 100% formally race-free with d2h_stream!
        self.g_cursor = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.g_out_pkt_ring = torch.zeros((2, 10), dtype=torch.int64, device=dev)
        self.g_ctrl_ring = [self.g_out_pkt_ring[s, :2].view(torch.int32)[:3] for s in range(2)]
        self.g_prev_cursor_ring = [c[0:1] for c in self.g_ctrl_ring]
        self.g_keep_ring = [c[1:2] for c in self.g_ctrl_ring]
        self.g_accepted_ring = [c[2:3] for c in self.g_ctrl_ring]
        self.g_target_ring = [self.g_out_pkt_ring[s, 4:].view(1, 6) for s in range(2)]
        self.g_tails = torch.zeros((3, 1, 1, 5120), dtype=torch.bfloat16, device=dev)
        self.g_window = torch.empty((5, 2, 32), dtype=torch.float32, device=dev)
        self.g_dummy = self.g_words[:, :6]
        self.g_proposed = torch.empty((1, 5), dtype=torch.int64, device=dev)
        self.g_block = torch.empty((1, 6), dtype=torch.int64, device=dev)
        self.g_tap = torch.empty((6, 3, 5120), dtype=torch.bfloat16, device=dev)
        self.g_draft_pre = self.model.onehot.expand(5, 1, 4).contiguous()

        # 2-slot async D2H pipeline to overlap UTF-8 BPE decode + TCP streaming 100% with next NPUGraph step
        self.d2h_stream = torch.npu.Stream(device=dev)
        self.g_pkt_cpu = torch.zeros((2, 10), dtype=torch.int64, pin_memory=True)
        self.g_pkt_ready = [torch.npu.Event(), torch.npu.Event()]
        self.g_pkt_copied = [torch.npu.Event(), torch.npu.Event()]

        # Save compressed bank slots [1024..1032) touched during warmup & capture
        saved_banks = []
        for lid in (2, 8, 14, 20):
            a = self.model.layers[lid].attn
            lo, hi = BASE_POS // a.r, (BASE_POS + 8) // a.r
            s_lo, s_hi = a.keys_mx4_stride * 64 + (lo >> 4) * 64, a.keys_mx4_stride * 64 + (((hi - 1) >> 4) + 1) * 64
            saved_banks.append((
                a, lo, hi, s_lo, s_hi,
                a.kv[:, lo:hi].clone(), a.keys[:, lo:hi].clone(),
                a.keys_mx4[lo * 64 : hi * 64].clone(), a.keys_mx4[s_lo:s_hi].clone(),
            ))

        def reset_after_trial():
            self._restore_base_1024()
            for a, lo, hi, s_lo, s_hi, kv_s, key_s, mx4_fp4_s, mx4_s_s in saved_banks:
                a.kv[:, lo:hi].copy_(kv_s)
                a.keys[:, lo:hi].copy_(key_s)
                a.keys_mx4[lo * 64 : hi * 64].copy_(mx4_fp4_s)
                a.keys_mx4[s_lo:s_hi].copy_(mx4_s_s)

        # 1. Eager warmup on self.stream (both ping-pong pkt_slots so descriptor caches populate before capture)
        for slot in range(2):
            self._restore_base_1024()
            self._seed_graph_state(BASE_POS, self.base_anchor)
            self._graph_step_body(pkt_slot=slot)
            self.stream.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            reset_after_trial()

        # 2. Capture 2 alternating NPUGraphs writing g_out_pkt_ring[0] and g_out_pkt_ring[1]
        self.npu_graphs = [torch.npu.NPUGraph(), torch.npu.NPUGraph()]
        for slot in range(2):
            self._seed_graph_state(BASE_POS, self.base_anchor)
            torch.npu.synchronize()
            with torch.npu.graph(self.npu_graphs[slot], stream=self.stream):
                self._graph_step_body(pkt_slot=slot)
            self.stream.synchronize()
            reset_after_trial()
        self.npu_graph = self.npu_graphs[0]
        self.reducer.check()

    def encode_turn(self, user_text: str, *, thinking: bool = False) -> list[int]:
        suffix = "<think>" if thinking else "</think>"
        formatted = f"<｜User｜>{user_text}<｜Assistant｜>{suffix}"
        return self.tokenizer.encode(formatted, add_special_tokens=False).ids

    @torch.inference_mode()
    def generate_stream(self, prompt_ids: list[int], *, max_new_tokens: int = 1024):
        """Run PD-integrated prefill + permanent NPUGraph speculative decode, yielding (new_token_ids, done, stats)."""
        if not prompt_ids:
            return
        max_prompt = self.stop_pos - self.start_pos - max_new_tokens - 16
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

        self._restore_base_1024()
        torch.npu.synchronize()
        t_pf0 = time.perf_counter()
        ids_t = torch.tensor([prompt_ids], dtype=torch.int64, device=self.device)
        anchor = self._prefill_tokens(ids_t, start_pos=BASE_POS)
        torch.npu.synchronize()
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        pos = BASE_POS + len(prompt_ids)
        first_tok = int(anchor.item())
        if first_tok == self.eos_id or max_new_tokens <= 1:
            stats = dict(
                prefill_tokens=len(prompt_ids),
                prefill_ms=prefill_ms,
                decode_tokens=0 if first_tok == self.eos_id else 1,
                total_tokens=0 if first_tok == self.eos_id else 1,
                rounds=0,
                decode_ms=0.0,
                tpot_ms=0.0,
                tok_per_s=0.0,
                itl_mean_ms=0.0,
                itl_p50_ms=0.0,
                itl_p95_ms=0.0,
                step_p50_ms=0.0,
                acceptance=1.0,
            )
            yield ([] if first_tok == self.eos_id else [first_tok]), True, stats
            return

        yield [first_tok], False, None

        self._seed_graph_state(pos, anchor)
        emitted_decode = 0
        total_accepted = 0
        rounds = 0
        round_lats_ms: list[float] = []
        tok_itls_ms: list[float] = []
        limit = max_new_tokens - 1
        write_idx = 0
        read_idx = 0

        def _enqueue_next() -> None:
            nonlocal write_idx
            slot = write_idx & 1
            write_idx += 1
            with torch.npu.stream(self.stream):
                self.npu_graphs[slot].replay()
                self.g_pkt_ready[slot].record(self.stream)
            with torch.npu.stream(self.d2h_stream):
                self.d2h_stream.wait_event(self.g_pkt_ready[slot])
                self.g_pkt_cpu[slot].copy_(self.g_out_pkt_ring[slot], non_blocking=True)
                self.g_pkt_copied[slot].record(self.d2h_stream)

        torch.npu.synchronize()
        t_decode_start = time.perf_counter()
        t_prev = t_decode_start
        if limit > 0 and pos < self.stop_pos - 6:
            _enqueue_next()
            if limit > 6 and pos + 6 < self.stop_pos - 6:
                _enqueue_next()

        while read_idx < write_idx:
            rslot = read_idx & 1
            read_idx += 1
            self.g_pkt_copied[rslot].synchronize()
            t_now = time.perf_counter()
            dt_ms = (t_now - t_prev) * 1000.0
            t_prev = t_now

            pkt_cpu = self.g_pkt_cpu[rslot]
            prev_pos, n_keep, n_acc = pkt_cpu[:2].view(torch.int32)[:3].tolist()
            new_pos = prev_pos + n_keep
            rounds += 1
            round_lats_ms.append(dt_ms)
            batch_ids = pkt_cpu[4 : 4 + n_keep].tolist()
            pos = new_pos

            # Check EOS or token limit (identical across all 8 ranks -> zero extra collective!)
            hit_eos = False
            out_slice: list[int] = []
            for tid in batch_ids:
                if tid == self.eos_id:
                    hit_eos = True
                    break
                out_slice.append(tid)
                if emitted_decode + len(out_slice) >= limit:
                    break

            if out_slice:
                per_tok = dt_ms / len(out_slice)
                tok_itls_ms.extend([per_tok] * len(out_slice))

            emitted_decode += len(out_slice)
            total_accepted += min(n_acc, len(out_slice))
            in_flight = write_idx - read_idx
            done = hit_eos or emitted_decode >= limit or pos >= self.stop_pos - 6

            # Enqueue next lookahead step BEFORE yielding to host BPE decode & socket I/O
            if (
                not done
                and in_flight < 2
                and emitted_decode + 6 * in_flight < limit
                and pos + 6 * in_flight < self.stop_pos - 6
            ):
                _enqueue_next()

            if done:
                decode_ms = (t_now - t_decode_start) * 1000.0
                if write_idx > read_idx:
                    self.stream.synchronize()
                    self.d2h_stream.synchronize()
                tpot_ms = decode_ms / max(emitted_decode, 1)
                acceptance = total_accepted / max(rounds * 5, 1)
                if tok_itls_ms:
                    s_itl = sorted(tok_itls_ms)
                    itl_p50 = s_itl[len(s_itl) // 2]
                    itl_p95 = s_itl[min(len(s_itl) - 1, math.ceil(0.95 * len(s_itl)) - 1)]
                else:
                    itl_p50 = itl_p95 = 0.0
                s_rnd = sorted(round_lats_ms)
                step_p50 = s_rnd[len(s_rnd) // 2] if s_rnd else 0.0
                stats = dict(
                    prefill_tokens=len(prompt_ids),
                    prefill_ms=prefill_ms,
                    decode_tokens=emitted_decode,
                    total_tokens=1 + emitted_decode,
                    rounds=rounds,
                    decode_ms=decode_ms,
                    round_ms=decode_ms / max(rounds, 1),
                    tpot_ms=tpot_ms,
                    tok_per_s=1000.0 / tpot_ms if tpot_ms > 0 else 0.0,
                    itl_mean_ms=tpot_ms,
                    itl_p50_ms=itl_p50,
                    itl_p95_ms=itl_p95,
                    step_p50_ms=step_p50,
                    acceptance=acceptance,
                )
                yield out_slice, True, stats
                return
            if out_slice:
                yield out_slice, False, None

    def close(self) -> None:
        self.npu_graph = None
        self.reducer.close()
