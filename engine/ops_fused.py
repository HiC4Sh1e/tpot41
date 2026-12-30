"""Phase-Isolated Fused NormalAttn + TargetMoE Megakernel wrapper (Wave-B A1 + A5b).

Zero extra weight copies: constructs each Normal layer's 64-entry 64B-aligned device
descriptor table (`desc`) directly from existing `NormalAttn` and `TargetMoE` packed
weights & buffers. Supports `TPOT41_BACKEND=bisheng|acc-a5` via `engine/backend.py`.
"""
from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path
from types import SimpleNamespace
import torch

from .backend import get_lib_path
from .comm import DirectReduce

D = 5120
DESC_ENTRIES = 64

_FUSED_COMMON_ARGTYPES = [
    ctypes.c_void_p,  # desc
    ctypes.c_void_p,  # h_in
    ctypes.c_void_p,  # pre_in
    ctypes.c_void_p,  # x_in_u8
    ctypes.c_void_p,  # post_in
    ctypes.c_void_p,  # comb_in
    ctypes.c_void_p,  # tap_gm
    ctypes.c_void_p,  # engram_kv
    ctypes.c_void_p,  # cursor
    ctypes.c_uint,    # pos
    ctypes.c_uint,    # ncp
    ctypes.c_uint,    # cp_stride
    ctypes.c_uint,    # merge_mode
    ctypes.c_uint,    # x_is_fp32
    ctypes.c_uint,    # hc_rounds
    ctypes.c_uint,    # rank
    ctypes.c_float,   # attn_eps
    ctypes.c_float,   # attn_hc_eps
    ctypes.c_float,   # attn_hc_rms_eps
    ctypes.c_float,   # moe_temp
    ctypes.c_float,   # moe_scale
    ctypes.c_float,   # moe_hc_eps
    ctypes.c_float,   # moe_hc_rms_eps
]


def _pack_hc_fn_fp32(fn_t: torch.Tensor) -> torch.Tensor:
    """Offline-pack HC fn [24, 20480] -> [40, 24, 4, 128] contiguous FP32 (48 KiB/AIV, 3 x 16 KiB bursts)."""
    return fn_t.float().reshape(24, 4, 40, 128).permute(2, 0, 1, 3).contiguous()


def _pack_hc_fn_fp32_sharded(fn_t: torch.Tensor, rank: int) -> torch.Tensor:
    """Wave-50C HC-S: Offline-pack rank's 3 contiguous HC fn rows -> [40, 3, 4, 128] FP32 (6 KiB/AIV, 1 burst)."""
    lo = int(rank) * 3
    return fn_t.float()[lo : lo + 3].reshape(3, 4, 40, 128).permute(2, 0, 1, 3).contiguous()


def _alloc_desc_64b(entries: list[int], device: torch.device) -> torch.Tensor:
    """Allocate a 64B-aligned 64-entry uint64 device descriptor table."""
    assert len(entries) == DESC_ENTRIES
    raw = torch.empty((DESC_ENTRIES + 8,), dtype=torch.int64, device=device)
    rem = raw.data_ptr() % 64
    off = 0 if rem == 0 else (64 - rem) // 8
    view = raw[off : off + DESC_ENTRIES]
    # Pack unsigned 64-bit addresses cleanly into signed int64 storage
    host = torch.tensor(
        [v - (1 << 64) if v >= (1 << 63) else v for v in entries],
        dtype=torch.int64,
    )
    view.copy_(host)
    return view


class FusedNormalMoE:
    """32-layer Fused NormalAttn + TargetMoE T=6 runner (including Layer-1 Engram MergeMode=2)."""

    def __init__(
        self,
        layers: list,
        normal_attn,
        target_moe,
        reducer: DirectReduce | None = None,
        *,
        bf16_wire: bool | None = None,
        so_path: str | Path | None = None,
    ):
        if bf16_wire is None:
            bf16_wire = os.environ.get("TPOT41_MOE_BF16_WIRE", "0") == "1"
        path = get_lib_path("libfused_normal_moe.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        self.use_mx4_direct = bool(getattr(target_moe, "use_mx4_direct", False))
        p = ctypes.c_void_p

        if self.use_mx4_direct:
            chain_argtypes = [ctypes.c_void_p, ctypes.c_uint] + _FUSED_COMMON_ARGTYPES[1:]
            self.fn_local = self.lib.ag_run_fused_normal_moe_mx4direct
            self.fn_comm = self.lib.ag_run_fused_normal_moe_mx4direct_comm
            self.fn_comm_bf16 = self.lib.ag_run_fused_normal_moe_mx4direct_comm_bf16
            self.fn_chain_local = getattr(self.lib, "ag_run_fused_normal_moe_chain_mx4direct", None)
            self.fn_chain_comm = getattr(self.lib, "ag_run_fused_normal_moe_chain_mx4direct_comm", None)
            self.fn_chain_comm_bf16 = getattr(self.lib, "ag_run_fused_normal_moe_chain_mx4direct_comm_bf16", None)
            if self.fn_chain_local is not None:
                self.fn_chain_local.argtypes = chain_argtypes + [p]
                self.fn_chain_local.restype = ctypes.c_int
                self.fn_chain_comm.argtypes = chain_argtypes + [ctypes.POINTER(p), p]
                self.fn_chain_comm.restype = ctypes.c_int
                self.fn_chain_comm_bf16.argtypes = chain_argtypes + [ctypes.POINTER(p), p]
                self.fn_chain_comm_bf16.restype = ctypes.c_int
        else:
            self.fn_local = self.lib.ag_run_fused_normal_moe_t6_local
            self.fn_comm = self.lib.ag_run_fused_normal_moe_t6_comm
            self.fn_comm_bf16 = self.lib.ag_run_fused_normal_moe_t6_comm_bf16
            self.fn_chain_local = self.fn_chain_comm = self.fn_chain_comm_bf16 = None

        self.fn_local.argtypes = _FUSED_COMMON_ARGTYPES + [p]
        self.fn_local.restype = ctypes.c_int

        self.fn_comm.argtypes = _FUSED_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm.restype = ctypes.c_int

        self.fn_comm_bf16.argtypes = _FUSED_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm_bf16.restype = ctypes.c_int

        self.bf16_wire = bool(bf16_wire)
        if reducer is not None:
            self.rank, self.windows = reducer.windows()
        else:
            self.rank, self.windows = int(target_moe.rank), None
        self.stream = int(torch.npu.current_stream().npu_stream)

        self.layer_states: dict[int, SimpleNamespace] = {}
        last_spec_kv: torch.Tensor | None = None
        for idx, dec_layer in enumerate(layers):
            a = dec_layer.attn
            if a.rank_indices:
                last_spec_kv = a._state["picked"]
                continue
            w, mxw, hc_st = a.w, a._mx8, a._hc_state
            hc = dec_layer.a
            moe_v, _, moe_scalars = target_moe.layers[idx]
            if a.r:
                if last_spec_kv is None:
                    raise RuntimeError(f"Normal layer {idx} has r={a.r} before any IndexedAttn layer")
                cp = last_spec_kv
            else:
                cp = a.ring
            ncp = 512 if a.r else 0
            cp_stride = int(cp.stride(1)) if a.r else 0
            engram_qk_ptr = (
                int(dec_layer.engram.weight.contiguous().data_ptr())
                if getattr(dec_layer, "engram", None) is not None
                else 0
            )

            hc_shard_mode = os.environ.get("TPOT41_HC_SHARD", "attn").strip().lower()
            use_attn_hcs = (self.windows is not None) and (hc_shard_mode in ("1", "piggy", "attn"))
            use_moe_hcs = (self.windows is not None) and (hc_shard_mode in ("1", "piggy", "moe", "w13"))
            if use_attn_hcs:
                attn_fn_packed = _pack_hc_fn_fp32_sharded(hc.fn, self.rank)
                attn_fn_sharded_ptr = attn_fn_packed.data_ptr()
            else:
                attn_fn_packed = _pack_hc_fn_fp32(hc.fn)
                attn_fn_sharded_ptr = 0
            if use_moe_hcs:
                moe_fn_packed = _pack_hc_fn_fp32_sharded(moe_v["fn"], self.rank)
                moe_fn_sharded_ptr = moe_fn_packed.data_ptr()
            else:
                moe_fn_packed = _pack_hc_fn_fp32(moe_v["fn"])
                moe_fn_sharded_ptr = 0

            entries = [0] * DESC_ENTRIES
            # Attn weights & scratch [0..20]
            entries[0] = mxw["b_in"].data_ptr()
            entries[1] = mxw["sb_in"].data_ptr()
            entries[2] = w["q_norm.weight"].data_ptr()
            entries[3] = w["kv_norm.weight"].data_ptr()
            entries[4] = mxw["b_q"].data_ptr()
            entries[5] = mxw["sb_q"].data_ptr()
            entries[6] = mxw["b_a"].data_ptr()
            entries[7] = mxw["sb_a"].data_ptr()
            entries[8] = mxw["b_b"].data_ptr()
            entries[9] = mxw["sb_b"].data_ptr()
            entries[10] = a.ring.data_ptr()
            entries[11] = cp.data_ptr()
            entries[12] = a.table.data_ptr()
            entries[13] = w["attn_sink"].data_ptr()
            entries[14] = hc_st["out"].data_ptr()
            entries[15] = normal_attn.ws.data_ptr()
            entries[16] = attn_fn_packed.data_ptr()
            entries[17] = hc.base.data_ptr()
            entries[18] = hc.scale.data_ptr()
            entries[19] = hc.norm.data_ptr()
            entries[20] = engram_qk_ptr
            # Attn intermediate HC outputs [21..24]
            entries[21] = hc_st["res_out"][0].data_ptr()
            entries[22] = hc_st["next_pre"][0].data_ptr()
            entries[23] = hc_st["next_post"][0].data_ptr()
            entries[24] = hc_st["next_comb"][0].data_ptr()
            # MoE weights & scratch & outputs [25..58]
            entries[25] = moe_v["x"].data_ptr()
            entries[26] = moe_v["gate"].data_ptr()
            entries[27] = moe_v["bias"].data_ptr()
            entries[28] = moe_v["shup"].data_ptr()
            entries[29] = moe_v["shdown"].data_ptr()
            entries[30] = moe_v["a"].data_ptr()
            entries[31] = moe_v["b"].data_ptr()
            entries[32] = moe_v["sa"].data_ptr()
            entries[33] = moe_v["sb"].data_ptr()
            entries[34] = moe_v["da"].data_ptr()
            entries[35] = moe_v["db"].data_ptr()
            entries[36] = moe_v["dsa"].data_ptr()
            entries[37] = moe_v["dsb"].data_ptr()
            entries[38] = moe_v["table"].data_ptr()
            entries[39] = moe_v["ids"].data_ptr()
            entries[40] = moe_v["coeff"].data_ptr()
            entries[41] = moe_v["up"].data_ptr()
            entries[42] = moe_v["down"].data_ptr()
            entries[43] = moe_v["logits"].data_ptr()
            entries[44] = moe_v["xq"].data_ptr()
            entries[45] = moe_v["shared_up"].data_ptr()
            entries[46] = moe_v["mid"].data_ptr()
            entries[47] = moe_v["shared"].data_ptr()
            entries[48] = moe_v["out"].data_ptr()
            entries[49] = moe_v["fn"].data_ptr()
            entries[50] = moe_v["base"].data_ptr()
            entries[51] = moe_v["scale"].data_ptr()
            entries[52] = moe_v["norm"].data_ptr()
            entries[53] = moe_v["res"].data_ptr()
            entries[54] = moe_v["raw"].data_ptr()
            entries[55] = moe_v["tmp"].data_ptr()
            entries[56] = moe_v["next_pre"].data_ptr()
            entries[57] = moe_v["next_post"].data_ptr()
            entries[58] = moe_v["next_comb"].data_ptr()
            entries[59] = moe_fn_packed.data_ptr()
            entries[60] = moe_fn_sharded_ptr
            entries[61] = attn_fn_sharded_ptr

            dev = hc_st["out"].device
            self.layer_states[idx] = SimpleNamespace(
                attn=a,
                attn_fn_packed=attn_fn_packed,
                moe_fn_packed=moe_fn_packed,
                entries=entries,
                desc=_alloc_desc_64b(entries, dev),
                ncp=ncp,
                cp_stride=cp_stride,
                hc_rounds=int(hc.rounds),
                attn_eps=float(a.c.norm_eps),
                attn_hc_eps=float(hc.eps),
                attn_hc_rms_eps=float(hc.rms_eps),
                moe_temp=float(moe_scalars[0]),
                moe_scale=float(moe_scalars[1]),
                moe_hc_eps=float(moe_scalars[2]),
                moe_hc_rms_eps=float(moe_scalars[3]),
                moe_res=moe_v["res"],
                moe_out=moe_v["out"],
                moe_next_pre=moe_v["next_pre"],
                moe_next_post=moe_v["next_post"],
                moe_next_comb=moe_v["next_comb"],
            )

    def __call__(
        self,
        layer_idx: int,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        pos: int,
        cursor: torch.Tensor,
        *,
        tap: torch.Tensor | None = None,
        tap_index: int = 0,
        engram_kv: torch.Tensor | None = None,
    ):
        """Run fused NormalAttn + TargetMoE for T=6.

        Returns `(h_out, moe_out_6x1xD, next_pre, next_post, next_comb)`, matching `TargetMoE.__call__`.
        """
        st = self.layer_states[layer_idx]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        if pending is None:
            merge_mode, x_is_fp32 = 0, 0
            x_ptr = post_ptr = comb_ptr = tap_ptr = kv_ptr = 0
        else:
            x_in, post_in, comb_in = (t.contiguous() for t in pending)
            x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0
            x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()
            if engram_kv is not None:
                merge_mode = 2
                kv_ptr = engram_kv.contiguous().data_ptr()
                tap_ptr = 0
            else:
                merge_mode = 1
                kv_ptr = 0
                tap_ptr = int(tap.view(-1)[tap_index * D :].data_ptr()) if tap is not None else 0

        common = (
            st.desc.data_ptr(),
            h_c.data_ptr(), pre_c.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            tap_ptr, kv_ptr,
            cursor.data_ptr(),
            int(pos), int(st.ncp), int(st.cp_stride),
            int(merge_mode), int(x_is_fp32), int(st.hc_rounds), int(self.rank),
            st.attn_eps, st.attn_hc_eps, st.attn_hc_rms_eps,
            st.moe_temp, st.moe_scale, st.moe_hc_eps, st.moe_hc_rms_eps,
        )
        if self.windows is None:
            rc = self.fn_local(*common, self.stream)
        elif self.bf16_wire:
            rc = self.fn_comm_bf16(*common, self.windows, self.stream)
        else:
            rc = self.fn_comm(*common, self.windows, self.stream)
        if rc != 0:
            raise RuntimeError(f"FusedNormalMoE failed at layer {layer_idx} (merge_mode={merge_mode}, rc={rc})")
        st.attn.batch, st.attn.next_pos = 1, pos + 6
        return st.moe_res, st.moe_out.view(6, 1, D), st.moe_next_pre, st.moe_next_post, st.moe_next_comb

    def build_chains(self, chain_groups: list[tuple[int, ...]]) -> None:
        """Pre-allocate contiguous 64B-aligned descriptor chains for multi-layer persistent launches."""
        self.chains: dict[int, SimpleNamespace] = {}
        for grp in chain_groups:
            if len(grp) < 2 or not all(i in self.layer_states for i in grp):
                continue
            flat: list[int] = []
            for i in grp:
                flat.extend(self.layer_states[i].entries)
            dev = self.layer_states[grp[0]].desc.device
            self.chains[grp[0]] = SimpleNamespace(
                layer_ids=grp,
                num_layers=len(grp),
                first=self.layer_states[grp[0]],
                last=self.layer_states[grp[-1]],
                desc_chain=_alloc_desc_64b_n(flat, len(flat), dev),
            )

    def run_chain(
        self,
        first_layer_idx: int,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        pos: int,
        cursor: torch.Tensor,
        *,
        tap: torch.Tensor | None = None,
        engram_kv: torch.Tensor | None = None,
    ):
        """Run a multi-layer persistent FusedNormalMoE MX4Direct chain in a single launch."""
        ch = self.chains[first_layer_idx]
        st0, st_last = ch.first, ch.last
        h_c, pre_c = h.contiguous(), pre.contiguous()
        if pending is None:
            first_merge_mode, x_is_fp32 = 0, 0
            x_ptr = post_ptr = comb_ptr = 0
        else:
            x_in, post_in, comb_in = (t.contiguous() for t in pending)
            x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0
            first_merge_mode = 1
            x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()
        kv_ptr = engram_kv.contiguous().data_ptr() if engram_kv is not None else 0
        tap_ptr = tap.data_ptr() if tap is not None else 0

        common = (
            ch.desc_chain.data_ptr(),
            int(ch.num_layers),
            h_c.data_ptr(), pre_c.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            tap_ptr, kv_ptr,
            cursor.data_ptr(),
            int(pos), int(st0.ncp), int(st0.cp_stride),
            int(first_merge_mode), int(x_is_fp32), int(st0.hc_rounds), int(self.rank),
            st0.attn_eps, st0.attn_hc_eps, st0.attn_hc_rms_eps,
            st0.moe_temp, st0.moe_scale, st0.moe_hc_eps, st0.moe_hc_rms_eps,
        )
        if self.windows is None:
            rc = self.fn_chain_local(*common, self.stream)
        elif self.bf16_wire:
            rc = self.fn_chain_comm_bf16(*common, self.windows, self.stream)
        else:
            rc = self.fn_chain_comm(*common, self.windows, self.stream)
        if rc != 0:
            raise RuntimeError(f"FusedNormalMoE.run_chain failed at layer {first_layer_idx} (rc={rc})")
        for lid in ch.layer_ids:
            self.layer_states[lid].attn.batch = 1
            self.layer_states[lid].attn.next_pos = pos + 6
        return (
            st_last.moe_res,
            st_last.moe_out.view(6, 1, D),
            st_last.moe_next_pre,
            st_last.moe_next_post,
            st_last.moe_next_comb,
        )


IDX_DESC_ENTRIES = 128

_FUSED_IDX_COMMON_ARGTYPES = [
    ctypes.c_void_p,  # desc
    ctypes.c_void_p,  # h_in
    ctypes.c_void_p,  # pre_in
    ctypes.c_void_p,  # x_in_u8
    ctypes.c_void_p,  # post_in
    ctypes.c_void_p,  # comb_in
    ctypes.c_void_p,  # engram_kv
    ctypes.c_void_p,  # tail_u8
    ctypes.c_void_p,  # cursor
    ctypes.c_uint,    # pos
    ctypes.c_uint,    # source
    ctypes.c_uint,    # odd
    ctypes.c_uint,    # pad
    ctypes.c_uint,    # full_tiles
    ctypes.c_uint,    # merge_mode
    ctypes.c_uint,    # x_is_fp32
    ctypes.c_uint,    # hc_rounds
    ctypes.c_uint,    # rank
    ctypes.c_float,   # attn_eps
    ctypes.c_float,   # attn_hc_eps
    ctypes.c_float,   # attn_hc_rms_eps
    ctypes.c_float,   # moe_temp
    ctypes.c_float,   # moe_scale
    ctypes.c_float,   # moe_hc_eps
    ctypes.c_float,   # moe_hc_rms_eps
]


def _alloc_desc_64b_n(entries: list[int], n: int, device: torch.device) -> torch.Tensor:
    """Allocate a 64B-aligned n-entry uint64 device descriptor table."""
    assert len(entries) == n
    raw = torch.empty((n + 8,), dtype=torch.int64, device=device)
    rem = raw.data_ptr() % 64
    off = 0 if rem == 0 else (64 - rem) // 8
    view = raw[off : off + n]
    host = torch.tensor(
        [v - (1 << 64) if v >= (1 << 63) else v for v in entries],
        dtype=torch.int64,
    )
    view.copy_(host)
    return view


class FusedIndexedMoE:
    """8-layer Fused IndexedAttn + TargetMoE MX4Direct T=6 runner (including Layer-14 Engram)."""

    def __init__(
        self,
        layers: list,
        indexed_attn,
        target_moe,
        reducer: DirectReduce | None = None,
        *,
        bf16_wire: bool | None = None,
        so_path: str | Path | None = None,
    ):
        if bf16_wire is None:
            bf16_wire = os.environ.get("TPOT41_MOE_BF16_WIRE", "0") == "1"
        path = get_lib_path("libfused_indexed_moe.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        self.use_mx4_direct = bool(getattr(target_moe, "use_mx4_direct", False))
        if not self.use_mx4_direct:
            raise RuntimeError("FusedIndexedMoE requires TargetMoE with TPOT41_MOE_MX4_DIRECT=1")
        p = ctypes.c_void_p

        self.fn_local = self.lib.ag_run_fused_indexed_moe_mx4direct
        self.fn_comm = self.lib.ag_run_fused_indexed_moe_mx4direct_comm
        self.fn_comm_bf16 = self.lib.ag_run_fused_indexed_moe_mx4direct_comm_bf16

        self.fn_local.argtypes = _FUSED_IDX_COMMON_ARGTYPES + [p]
        self.fn_local.restype = ctypes.c_int

        self.fn_comm.argtypes = _FUSED_IDX_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm.restype = ctypes.c_int

        self.fn_comm_bf16.argtypes = _FUSED_IDX_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm_bf16.restype = ctypes.c_int

        self.bf16_wire = bool(bf16_wire)
        if reducer is not None:
            self.rank, self.windows = reducer.windows()
        else:
            self.rank, self.windows = int(target_moe.rank), None
        self.stream = int(torch.npu.current_stream().npu_stream)

        self.layer_states: dict[int, SimpleNamespace] = {}
        last_bank: torch.Tensor | None = None
        last_keys: torch.Tensor | None = None
        last_keys_mx4: torch.Tensor | None = None
        last_allowed: torch.Tensor | None = None

        for idx, dec_layer in enumerate(layers):
            a = dec_layer.attn
            if not a.rank_indices:
                continue
            c, w, mxw, idx_st = a.c, a.w, a._mx8, a._state
            hc = dec_layer.a
            moe_v, _, moe_scalars = target_moe.layers[idx]

            source = a.r if a.produce else 0
            capacity = c.max_seq_len // a.r
            if source:
                bank = a.kv
                keys = a.keys
                keys_mx4 = a.keys_mx4
                if a.keys_mx4_stride != int(idx_st["pad"]):
                    raise RuntimeError(f"keys_mx4_stride mismatch at L{idx}: {a.keys_mx4_stride} != {idx_st['pad']}")
                last_bank, last_keys, last_keys_mx4 = bank, keys, keys_mx4
                allowed = idx_st["allowed"] if source == 1 else None
                if source == 1:
                    last_allowed = allowed
            else:
                if last_bank is None or last_keys is None or last_keys_mx4 is None:
                    raise RuntimeError(f"Indexed layer {idx} has source=0 before any producer IndexedAttn layer")
                bank = last_bank.as_strided((1, capacity, 512), last_bank.stride())
                keys = last_keys.as_strided((1, capacity, 128), last_keys.stride())
                keys_mx4 = last_keys_mx4
                allowed = last_allowed

            engram_qk_ptr = (
                int(dec_layer.engram.weight.contiguous().data_ptr())
                if getattr(dec_layer, "engram", None) is not None
                else 0
            )

            entries = [0] * IDX_DESC_ENTRIES
            # IndexedAttn Stage-0 mHC & Engram [0..10] (Exact FP32 AIV hc_attn_fn)
            entries[0] = hc.fn.data_ptr()
            entries[1] = hc.base.data_ptr()
            entries[2] = hc._scale_pad.data_ptr()
            entries[3] = hc.norm.data_ptr()
            entries[4] = engram_qk_ptr
            entries[5] = idx_st["hc_res"][0].data_ptr()
            entries[6] = idx_st["hc_tmp"].data_ptr()
            entries[7] = idx_st["hc_next"][0].data_ptr()
            entries[8] = idx_st["hc_post"][0].data_ptr()
            entries[9] = idx_st["hc_comb"][0].data_ptr()
            entries[10] = idx_st["hc_y"].data_ptr()

            # IndexedAttn Weights & KV Banks [11..31]
            entries[11] = mxw["b_qkv"].data_ptr()
            entries[12] = mxw["sb_qkv"].data_ptr()
            entries[13] = w["q_norm.weight"].data_ptr()
            entries[14] = w["kv_norm.weight"].data_ptr()
            entries[15] = mxw["b_jq"].data_ptr()
            entries[16] = mxw["sb_jq"].data_ptr()
            entries[17] = w["indexer.weights_proj.weight"].data_ptr()
            entries[18] = mxw["comp_mx8"].data_ptr() if source else 0
            entries[19] = w["compressor.norm.weight"].data_ptr() if source else 0
            entries[20] = w["indexer.wk.weight"].data_ptr() if source else 0
            entries[21] = w["indexer.k_norm.weight"].data_ptr() if source else 0
            entries[22] = a.table.data_ptr()
            entries[23] = bank.data_ptr()
            entries[24] = keys_mx4.data_ptr()
            entries[25] = a.ring.data_ptr()
            entries[26] = w["attn_sink"].data_ptr()
            entries[27] = mxw["b_wa"].data_ptr()
            entries[28] = mxw["sb_wa"].data_ptr()
            entries[29] = mxw["b_wb"].data_ptr()
            entries[30] = mxw["sb_wb"].data_ptr()
            entries[31] = allowed.data_ptr() if allowed is not None else 0

            # IndexedAttn Outputs & Scratch [32..55]
            entries[32] = idx_st["picks"].data_ptr()
            entries[33] = idx_st["picked"].data_ptr()
            entries[34] = idx_st["out_f32_16"].data_ptr()
            entries[35] = idx_st["mx_ws"].data_ptr()
            entries[36] = idx_st["x_raw_16"].data_ptr()
            entries[37] = idx_st["both_16"].data_ptr()
            entries[38] = idx_st["new_kv"].data_ptr()
            entries[39] = idx_st["joint_q_16"].data_ptr()
            entries[40] = idx_st["q_rot_16"].data_ptr()
            entries[41] = idx_st["iq_bf16"].data_ptr()
            entries[42] = idx_st["gain_f32"].data_ptr()
            entries[43] = idx_st["proj"].data_ptr()
            entries[44] = idx_st["comp"].data_ptr()
            entries[45] = idx_st["ik_buf"].data_ptr()
            entries[46] = idx_st["score_scratch"].data_ptr()
            entries[47] = idx_st["codes"].data_ptr()
            entries[48] = idx_st["hist_gm"].data_ptr()
            entries[49] = idx_st["meta_gm"].data_ptr()
            entries[50] = idx_st["kv_ring"].data_ptr()
            entries[51] = idx_st["p_buf"].data_ptr()
            entries[52] = idx_st["p_bf16"].data_ptr()
            entries[53] = idx_st["part_acc"].data_ptr()
            entries[54] = idx_st["part_ml"].data_ptr()
            entries[55] = idx_st["down_f32_16"].data_ptr()

            # TargetMoE Weights, Scratch & Outputs [56..89]
            entries[56] = moe_v["x"].data_ptr()
            entries[57] = moe_v["gate"].data_ptr()
            entries[58] = moe_v["bias"].data_ptr()
            entries[59] = moe_v["shup"].data_ptr()
            entries[60] = moe_v["shdown"].data_ptr()
            entries[61] = moe_v["a"].data_ptr()
            entries[62] = moe_v["b"].data_ptr()
            entries[63] = moe_v["sa"].data_ptr()
            entries[64] = moe_v["sb"].data_ptr()
            entries[65] = moe_v["da"].data_ptr()
            entries[66] = moe_v["db"].data_ptr()
            entries[67] = moe_v["dsa"].data_ptr()
            entries[68] = moe_v["dsb"].data_ptr()
            entries[69] = moe_v["table"].data_ptr()
            entries[70] = moe_v["ids"].data_ptr()
            entries[71] = moe_v["coeff"].data_ptr()
            entries[72] = moe_v["up"].data_ptr()
            entries[73] = moe_v["down"].data_ptr()
            entries[74] = moe_v["logits"].data_ptr()
            entries[75] = moe_v["xq"].data_ptr()
            entries[76] = moe_v["shared_up"].data_ptr()
            entries[77] = moe_v["mid"].data_ptr()
            entries[78] = moe_v["shared"].data_ptr()
            entries[79] = moe_v["out"].data_ptr()
            entries[80] = moe_v["fn"].data_ptr()
            entries[81] = moe_v["base"].data_ptr()
            entries[82] = moe_v["scale"].data_ptr()
            entries[83] = moe_v["norm"].data_ptr()
            entries[84] = moe_v["res"].data_ptr()
            entries[85] = moe_v["raw"].data_ptr()
            entries[86] = moe_v["tmp"].data_ptr()
            entries[87] = moe_v["next_pre"].data_ptr()
            entries[88] = moe_v["next_post"].data_ptr()
            entries[89] = moe_v["next_comb"].data_ptr()
            hc_shard_mode = os.environ.get("TPOT41_HC_SHARD", "attn").strip().lower()
            use_moe_hcs = (self.windows is not None) and (hc_shard_mode in ("1", "piggy", "moe", "w13"))
            if use_moe_hcs:
                moe_fn_packed = _pack_hc_fn_fp32_sharded(moe_v["fn"], self.rank)
                entries[90] = moe_fn_packed.data_ptr()
                entries[91] = moe_fn_packed.data_ptr()
            else:
                moe_fn_packed = _pack_hc_fn_fp32(moe_v["fn"])
                entries[90] = moe_fn_packed.data_ptr()
                entries[91] = 0

            dev = idx_st["out_f32_16"].device
            self.layer_states[idx] = SimpleNamespace(
                attn=a,
                moe_fn_packed=moe_fn_packed,
                desc=_alloc_desc_64b_n(entries, IDX_DESC_ENTRIES, dev),
                source=int(source),
                pad=int(idx_st["pad"]),
                full_tiles=int(capacity // 64),
                bank=bank,
                keys=keys,
                keys_mx4=keys_mx4,
                allowed=allowed,
                hc_y=idx_st["hc_y"],
                picks=idx_st["picks"],
                picked=idx_st["picked"],
                hc_rounds=int(hc.rounds),
                attn_eps=float(c.norm_eps),
                attn_hc_eps=float(hc.eps),
                attn_hc_rms_eps=float(hc.rms_eps),
                moe_temp=float(moe_scalars[0]),
                moe_scale=float(moe_scalars[1]),
                moe_hc_eps=float(moe_scalars[2]),
                moe_hc_rms_eps=float(moe_scalars[3]),
                moe_res=moe_v["res"],
                moe_out=moe_v["out"],
                moe_next_pre=moe_v["next_pre"],
                moe_next_post=moe_v["next_post"],
                moe_next_comb=moe_v["next_comb"],
            )

    def __call__(
        self,
        layer_idx: int,
        h: torch.Tensor,
        pre: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        pos: int,
        cursor: torch.Tensor,
        graph_tail: torch.Tensor | None = None,
        *,
        engram_kv: torch.Tensor | None = None,
    ):
        """Run fused IndexedAttn + TargetMoE MX4Direct for T=6.

        Returns `(h_out, y_1x6, moe_out_6x1xD, next_pre, next_post, next_comb)`.
        """
        st = self.layer_states[layer_idx]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        if pending is None:
            merge_mode, x_is_fp32 = 0, 0
            x_ptr = post_ptr = comb_ptr = kv_ptr = 0
        else:
            x_in, post_in, comb_in = (t.contiguous() for t in pending)
            x_is_fp32 = 1 if x_in.dtype == torch.float32 else 0
            x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()
            if engram_kv is not None:
                merge_mode = 2
                kv_ptr = engram_kv.contiguous().data_ptr()
            else:
                merge_mode = 1
                kv_ptr = 0

        tail_ptr = (
            graph_tail.contiguous().data_ptr()
            if (st.source == 2 and graph_tail is not None)
            else 0
        )
        odd = 1 if (st.source == 2 and (pos & 1)) else 0

        common = (
            st.desc.data_ptr(),
            h_c.data_ptr(), pre_c.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            kv_ptr, tail_ptr,
            cursor.data_ptr(),
            int(pos), int(st.source), int(odd), int(st.pad), int(st.full_tiles),
            int(merge_mode), int(x_is_fp32), int(st.hc_rounds), int(self.rank),
            st.attn_eps, st.attn_hc_eps, st.attn_hc_rms_eps,
            st.moe_temp, st.moe_scale, st.moe_hc_eps, st.moe_hc_rms_eps,
        )
        if self.windows is None:
            rc = self.fn_local(*common, self.stream)
        elif self.bf16_wire:
            rc = self.fn_comm_bf16(*common, self.windows, self.stream)
        else:
            rc = self.fn_comm(*common, self.windows, self.stream)
        if rc != 0:
            raise RuntimeError(f"FusedIndexedMoE failed at layer {layer_idx} (merge_mode={merge_mode}, rc={rc})")

        a = st.attn
        width = (pos + 6) // a.r
        if st.source:
            a.shared["latent"] = st.bank[:1, :width]
            a.shared["keys"] = st.keys[:1, :width]
            a.shared["keys_mx4"] = st.keys_mx4
        if st.source == 1:
            a.shared["_spec_allowed"] = st.allowed
        a.shared["picks"] = st.picks
        a.shared["spec_kv"] = st.picked
        a.batch, a.next_pos = 1, pos + 6
        return st.moe_res, st.hc_y, st.moe_out.view(6, 1, D), st.moe_next_pre, st.moe_next_post, st.moe_next_comb


DRAFT_DESC_ENTRIES = 80

_FUSED_DRAFT_COMMON_ARGTYPES = [
    ctypes.c_void_p,  # desc
    ctypes.c_void_p,  # h_in
    ctypes.c_void_p,  # pre_in
    ctypes.c_void_p,  # x_in (FP32)
    ctypes.c_void_p,  # post_in
    ctypes.c_void_p,  # comb_in
    ctypes.c_void_p,  # rope_table
    ctypes.c_void_p,  # cursor
    ctypes.c_uint,    # pos
    ctypes.c_uint,    # max_pos
    ctypes.c_uint,    # rows
    ctypes.c_uint,    # merge_mode
    ctypes.c_uint,    # hc_rounds
    ctypes.c_uint,    # rank
    ctypes.c_float,   # attn_eps
    ctypes.c_float,   # attn_hc_eps
    ctypes.c_float,   # attn_hc_rms_eps
    ctypes.c_float,   # moe_temp
    ctypes.c_float,   # moe_scale
    ctypes.c_float,   # moe_hc_eps
    ctypes.c_float,   # moe_hc_rms_eps
]


class FusedDraftLayer:
    """3-stage Fused DSpark DraftAttn + DraftMoE MX4Direct T=5 runner."""

    def __init__(
        self,
        stages: list,
        draft_attn,
        draft_moe,
        reducer: DirectReduce | None = None,
        *,
        bf16_wire: bool = True,
        l0_lut: torch.Tensor | None = None,
        so_path: str | Path | None = None,
    ):
        path = get_lib_path("libfused_draft_layer.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        self.use_mx4_direct = bool(getattr(draft_moe, "use_mx4_direct", False))
        if not self.use_mx4_direct:
            raise RuntimeError("FusedDraftLayer requires DraftMoE with TPOT41_DRAFT_MOE_MX4_DIRECT=1")
        p = ctypes.c_void_p

        self.fn_local = self.lib.ag_run_fused_draft_mx4direct_local
        self.fn_comm = self.lib.ag_run_fused_draft_mx4direct_comm
        self.fn_comm_bf16 = self.lib.ag_run_fused_draft_mx4direct_comm_bf16
        self.fn_chain_local = getattr(self.lib, "ag_run_fused_draft_chain_mx4direct", None)
        self.fn_chain_comm = getattr(self.lib, "ag_run_fused_draft_chain_mx4direct_comm", None)
        self.fn_chain_comm_bf16 = getattr(self.lib, "ag_run_fused_draft_chain_mx4direct_comm_bf16", None)
        self.fn_je_chain_local = getattr(self.lib, "ag_run_fused_je_draft_chain_mx4direct", None)
        self.fn_je_chain_comm = getattr(self.lib, "ag_run_fused_je_draft_chain_mx4direct_comm", None)
        self.fn_je_chain_comm_bf16 = getattr(self.lib, "ag_run_fused_je_draft_chain_mx4direct_comm_bf16", None)
        self.fn_je_chain_l0lut_local = getattr(self.lib, "ag_run_fused_je_draft_chain_mx4direct_l0lut", None)
        self.fn_je_chain_l0lut_comm = getattr(self.lib, "ag_run_fused_je_draft_chain_mx4direct_l0lut_comm", None)
        self.fn_je_chain_l0lut_comm_bf16 = getattr(self.lib, "ag_run_fused_je_draft_chain_mx4direct_l0lut_comm_bf16", None)
        self.has_je_chain = self.fn_je_chain_local is not None
        self.l0_lut = l0_lut

        self.fn_local.argtypes = _FUSED_DRAFT_COMMON_ARGTYPES + [p]
        self.fn_local.restype = ctypes.c_int

        self.fn_comm.argtypes = _FUSED_DRAFT_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm.restype = ctypes.c_int

        self.fn_comm_bf16.argtypes = _FUSED_DRAFT_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm_bf16.restype = ctypes.c_int

        if self.fn_chain_local is not None:
            draft_chain_argtypes = [p, ctypes.c_uint] + _FUSED_DRAFT_COMMON_ARGTYPES[1:]
            self.fn_chain_local.argtypes = draft_chain_argtypes + [p]
            self.fn_chain_local.restype = ctypes.c_int
            self.fn_chain_comm.argtypes = draft_chain_argtypes + [ctypes.POINTER(p), p]
            self.fn_chain_comm.restype = ctypes.c_int
            self.fn_chain_comm_bf16.argtypes = draft_chain_argtypes + [ctypes.POINTER(p), p]
            self.fn_chain_comm_bf16.restype = ctypes.c_int

        if self.fn_je_chain_local is not None:
            u32, f32 = ctypes.c_uint, ctypes.c_float
            je_chain_argtypes = [
                p, p, u32,       # je_desc, desc_chain, num_stages
                p, p, p,         # h_in, pre_in, rope_table
                u32, u32, u32,   # rows, hc_rounds, rank
                f32, f32, f32,   # attn_eps, attn_hc_eps, attn_hc_rms_eps
                f32, f32, f32, f32,  # moe_temp, moe_scale, moe_hc_eps, moe_hc_rms_eps
            ]
            self.fn_je_chain_local.argtypes = je_chain_argtypes + [p]
            self.fn_je_chain_local.restype = ctypes.c_int
            self.fn_je_chain_comm.argtypes = je_chain_argtypes + [ctypes.POINTER(p), p]
            self.fn_je_chain_comm.restype = ctypes.c_int
            self.fn_je_chain_comm_bf16.argtypes = je_chain_argtypes + [ctypes.POINTER(p), p]
            self.fn_je_chain_comm_bf16.restype = ctypes.c_int
            if self.fn_je_chain_l0lut_local is not None:
                self.fn_je_chain_l0lut_local.argtypes = je_chain_argtypes + [p]
                self.fn_je_chain_l0lut_local.restype = ctypes.c_int
                self.fn_je_chain_l0lut_comm.argtypes = je_chain_argtypes + [ctypes.POINTER(p), p]
                self.fn_je_chain_l0lut_comm.restype = ctypes.c_int
                self.fn_je_chain_l0lut_comm_bf16.argtypes = je_chain_argtypes + [ctypes.POINTER(p), p]
                self.fn_je_chain_l0lut_comm_bf16.restype = ctypes.c_int
        self._je_desc_cache: dict[tuple[int, ...], torch.Tensor] = {}

        self.bf16_wire = bool(bf16_wire)
        if reducer is not None:
            self.rank, self.windows = reducer.windows()
        else:
            self.rank, self.windows = int(draft_moe.rank), None
        self.stream = int(torch.npu.current_stream().npu_stream)

        self.stage_states: list[SimpleNamespace] = []
        for s_idx, stage in enumerate(stages):
            ast = draft_attn.stage_states[s_idx]
            moe_v, _, moe_scalars = draft_moe.stages[s_idx]

            entries = [0] * DRAFT_DESC_ENTRIES
            # DraftAttn weights, workspaces & intermediate HC outputs [0..34]
            entries[0] = ast.b_in.data_ptr()
            entries[1] = ast.sb_in.data_ptr()
            entries[2] = stage.q_norm.data_ptr()
            entries[3] = stage.kv_norm.data_ptr()
            entries[4] = ast.b_q.data_ptr()
            entries[5] = ast.sb_q.data_ptr()
            entries[6] = ast.b_a.data_ptr()
            entries[7] = ast.sb_a.data_ptr()
            entries[8] = ast.b_b.data_ptr()
            entries[9] = ast.sb_b.data_ptr()
            entries[10] = stage.ring.data_ptr()
            entries[11] = stage.sink.data_ptr()
            entries[12] = ast.out_f32.data_ptr()
            entries[13] = ast.a_x.data_ptr()
            entries[14] = ast.sa_x.data_ptr()
            entries[15] = ast.both_f32.data_ptr()
            entries[16] = ast.a_qr.data_ptr()
            entries[17] = ast.sa_qr.data_ptr()
            entries[18] = ast.q_f32.data_ptr()
            entries[19] = ast.new_kv.data_ptr()
            entries[20] = ast.tmp_attn.data_ptr()
            entries[21] = ast.a_mix.data_ptr()
            entries[22] = ast.sa_mix.data_ptr()
            entries[23] = ast.down_f32.data_ptr()
            entries[24] = ast.a_down.data_ptr()
            entries[25] = ast.sa_down.data_ptr()
            entries[26] = ast.fn_dual.data_ptr()
            entries[27] = ast.hc_base.data_ptr()
            entries[28] = ast.hc_scale.data_ptr()
            entries[29] = ast.hc_norm.data_ptr()
            entries[30] = ast.res_out.data_ptr()
            entries[31] = ast.next_pre.data_ptr()
            entries[32] = ast.next_post.data_ptr()
            entries[33] = ast.next_comb.data_ptr()
            entries[34] = ast.tmp_hc.data_ptr()
            # DraftMoE MX4Direct weights, scratch & outputs [35..68]
            entries[35] = moe_v["x"].data_ptr()
            entries[36] = moe_v["gate"].data_ptr()
            entries[37] = moe_v["bias"].data_ptr()
            entries[38] = moe_v["shup"].data_ptr()
            entries[39] = moe_v["shdown"].data_ptr()
            entries[40] = moe_v["a"].data_ptr()
            entries[41] = moe_v["b"].data_ptr()
            entries[42] = moe_v["sa"].data_ptr()
            entries[43] = moe_v["sb"].data_ptr()
            entries[44] = moe_v["da"].data_ptr()
            entries[45] = moe_v["db"].data_ptr()
            entries[46] = moe_v["dsa"].data_ptr()
            entries[47] = moe_v["dsb"].data_ptr()
            entries[48] = moe_v["table"].data_ptr()
            entries[49] = moe_v["ids"].data_ptr()
            entries[50] = moe_v["coeff"].data_ptr()
            entries[51] = moe_v["up"].data_ptr()
            entries[52] = moe_v["down"].data_ptr()
            entries[53] = moe_v["logits"].data_ptr()
            entries[54] = moe_v["xq"].data_ptr()
            entries[55] = moe_v["shared_up"].data_ptr()
            entries[56] = moe_v["mid"].data_ptr()
            entries[57] = moe_v["shared"].data_ptr()
            entries[58] = moe_v["out"].data_ptr()
            entries[59] = moe_v["fn"].data_ptr()
            entries[60] = moe_v["base"].data_ptr()
            entries[61] = moe_v["scale"].data_ptr()
            entries[62] = moe_v["norm"].data_ptr()
            entries[63] = moe_v["res"].data_ptr()
            entries[64] = moe_v["raw"].data_ptr()
            entries[65] = moe_v["tmp"].data_ptr()
            entries[66] = moe_v["next_pre"].data_ptr()
            entries[67] = moe_v["next_post"].data_ptr()
            entries[68] = moe_v["next_comb"].data_ptr()

            dev = ast.out_f32.device
            self.stage_states.append(
                SimpleNamespace(
                    entries=entries,
                    desc=_alloc_desc_64b_n(entries, DRAFT_DESC_ENTRIES, dev),
                    hc_rounds=int(ast.hc_rounds),
                    attn_eps=float(ast.eps),
                    attn_hc_eps=float(ast.hc_eps),
                    attn_hc_rms_eps=float(ast.hc_rms_eps),
                    moe_temp=float(moe_scalars[0]),
                    moe_scale=float(moe_scalars[1]),
                    moe_hc_eps=float(moe_scalars[2]),
                    moe_hc_rms_eps=float(moe_scalars[3]),
                    moe_res=moe_v["res"],
                    moe_out=moe_v["out"],
                    moe_next_pre=moe_v["next_pre"],
                    moe_next_post=moe_v["next_post"],
                    moe_next_comb=moe_v["next_comb"],
                )
            )

    def __call__(
        self,
        stage_idx: int,
        h: torch.Tensor,
        pre: torch.Tensor,
        rope_window: torch.Tensor,
        *,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        """Run fused DraftAttn + DraftMoE MX4Direct for T=5."""
        st = self.stage_states[stage_idx]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        if pending is None:
            merge_mode = 0
            x_ptr = post_ptr = comb_ptr = 0
        else:
            merge_mode = 1
            raw_x, post_in, comb_in = pending
            x_in = raw_x.float().contiguous() if raw_x.dtype != torch.float32 or not raw_x.is_contiguous() else raw_x
            x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()

        common = (
            st.desc.data_ptr(),
            h_c.data_ptr(), pre_c.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            rope_window.data_ptr(),
            0,  # cursor (unused when pos=0, max_pos=0)
            0, 0, 5,  # pos, max_pos, rows=5
            int(merge_mode), int(st.hc_rounds), int(self.rank),
            st.attn_eps, st.attn_hc_eps, st.attn_hc_rms_eps,
            st.moe_temp, st.moe_scale, st.moe_hc_eps, st.moe_hc_rms_eps,
        )
        if self.windows is None:
            rc = self.fn_local(*common, self.stream)
        elif self.bf16_wire:
            rc = self.fn_comm_bf16(*common, self.windows, self.stream)
        else:
            rc = self.fn_comm(*common, self.windows, self.stream)
        if rc != 0:
            raise RuntimeError(f"FusedDraftLayer failed at stage {stage_idx} (merge_mode={merge_mode}, rc={rc})")
        return st.moe_res, st.moe_out.view(5, 1, D), st.moe_next_pre, st.moe_next_post, st.moe_next_comb

    def build_chain(self) -> None:
        """Pre-allocate contiguous 64B-aligned descriptor chain covering all 3 Draft stages."""
        flat: list[int] = []
        for st in self.stage_states:
            flat.extend(st.entries)
        dev = self.stage_states[0].desc.device
        self._desc_chain = _alloc_desc_64b_n(flat, len(flat), dev)

    def run_chain(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        rope_window: torch.Tensor,
        *,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        """Run all 3 DSpark Draft stages in a single persistent kernel launch."""
        if not hasattr(self, "_desc_chain"):
            self.build_chain()
        st0 = self.stage_states[0]
        st_last = self.stage_states[-1]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        if pending is None:
            first_merge_mode = 0
            x_ptr = post_ptr = comb_ptr = 0
        else:
            first_merge_mode = 1
            raw_x, post_in, comb_in = pending
            x_in = raw_x.float().contiguous() if raw_x.dtype != torch.float32 or not raw_x.is_contiguous() else raw_x
            x_ptr, post_ptr, comb_ptr = x_in.data_ptr(), post_in.data_ptr(), comb_in.data_ptr()

        common = (
            self._desc_chain.data_ptr(),
            int(len(self.stage_states)),
            h_c.data_ptr(), pre_c.data_ptr(),
            x_ptr, post_ptr, comb_ptr,
            rope_window.data_ptr(),
            0,  # cursor
            0, 0, 5,  # pos, max_pos, rows=5
            int(first_merge_mode), int(st0.hc_rounds), int(self.rank),
            st0.attn_eps, st0.attn_hc_eps, st0.attn_hc_rms_eps,
            st0.moe_temp, st0.moe_scale, st0.moe_hc_eps, st0.moe_hc_rms_eps,
        )
        if self.windows is None:
            rc = self.fn_chain_local(*common, self.stream)
        elif self.bf16_wire:
            rc = self.fn_chain_comm_bf16(*common, self.windows, self.stream)
        else:
            rc = self.fn_chain_comm(*common, self.windows, self.stream)
        if rc != 0:
            raise RuntimeError(f"FusedDraftLayer.run_chain failed (rc={rc})")
        return (
            st_last.moe_res,
            st_last.moe_out.view(5, 1, D),
            st_last.moe_next_pre,
            st_last.moe_next_post,
            st_last.moe_next_comb,
        )

    def run_je_chain(
        self,
        ids: torch.Tensor,
        shard_embed: torch.Tensor,
        journal,
        history: torch.Tensor,
        cursor: torch.Tensor,
        rope_table: torch.Tensor,
        rope_window: torch.Tensor,
        h: torch.Tensor,
        pre: torch.Tensor,
        *,
        T: int = 6,
        start_pos: int,
        stop: int,
        repeat: int = 4,
    ):
        """Run fused 1_journal_embed + 3-stage DSpark Draft chain in a single kernel launch."""
        if not hasattr(self, "_desc_chain"):
            self.build_chain()
        ids_c = ids.contiguous()
        rows_per_rank, dim = shard_embed.shape
        num_tokens = int(ids_c.numel())
        use_l0_lut = (self.l0_lut is not None) and (self.fn_je_chain_l0lut_local is not None)
        l0_lut_ptr = int(self.l0_lut.data_ptr()) if use_l0_lut else 0
        entries = (
            ids_c.data_ptr(),
            shard_embed.data_ptr(),
            journal.rings.data_ptr(),
            journal.bank.data_ptr(),
            journal.log.data_ptr(),
            history.data_ptr(),
            journal.history.data_ptr(),
            cursor.data_ptr(),
            rope_table.data_ptr(),
            rope_window.data_ptr(),
            num_tokens | (int(rows_per_rank) << 32),
            int(dim) | (int(repeat) << 32),
            int(T) | (int(journal.cap) << 32),
            int(start_pos) | (int(stop) << 32),
            l0_lut_ptr,
            0,
        )
        je_desc = self._je_desc_cache.get(entries)
        if je_desc is None:
            je_desc = _alloc_desc_64b_n(list(entries), 16, h.device)
            self._je_desc_cache[entries] = je_desc

        st0 = self.stage_states[0]
        st_last = self.stage_states[-1]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        stream = int(torch.npu.current_stream(h_c.device).npu_stream)
        common = (
            je_desc.data_ptr(),
            self._desc_chain.data_ptr(),
            int(len(self.stage_states)),
            h_c.data_ptr(),
            pre_c.data_ptr(),
            rope_window.data_ptr(),
            num_tokens,
            int(st0.hc_rounds),
            int(self.rank),
            st0.attn_eps,
            st0.attn_hc_eps,
            st0.attn_hc_rms_eps,
            st0.moe_temp,
            st0.moe_scale,
            st0.moe_hc_eps,
            st0.moe_hc_rms_eps,
        )
        if use_l0_lut:
            if self.windows is None:
                rc = self.fn_je_chain_l0lut_local(*common, stream)
            elif self.bf16_wire:
                rc = self.fn_je_chain_l0lut_comm_bf16(*common, self.windows, stream)
            else:
                rc = self.fn_je_chain_l0lut_comm(*common, self.windows, stream)
        elif self.windows is None:
            rc = self.fn_je_chain_local(*common, stream)
        elif self.bf16_wire:
            rc = self.fn_je_chain_comm_bf16(*common, self.windows, stream)
        else:
            rc = self.fn_je_chain_comm(*common, self.windows, stream)
        if rc != 0:
            raise RuntimeError(f"FusedDraftLayer.run_je_chain failed (rc={rc})")
        return (
            st_last.moe_res,
            st_last.moe_out.view(5, 1, D),
            st_last.moe_next_pre,
            st_last.moe_next_post,
            st_last.moe_next_comb,
        )


_FUSED_TARGET_40L_COMMON_ARGTYPES = [
    ctypes.c_void_p,  # meta (40 x 64B LayerMeta)
    ctypes.c_uint,    # num_layers
    ctypes.c_void_p,  # h_in
    ctypes.c_void_p,  # pre_in
    ctypes.c_void_p,  # tap_gm
    ctypes.c_void_p,  # engram_kv0
    ctypes.c_void_p,  # engram_kv1
    ctypes.c_void_p,  # tails_u8
    ctypes.c_void_p,  # cursor
    ctypes.c_void_p,  # l0_ids_gm
    ctypes.c_uint,    # pos
    ctypes.c_uint,    # hc_rounds
    ctypes.c_uint,    # rank
    ctypes.c_float,   # attn_eps
    ctypes.c_float,   # attn_hc_eps
    ctypes.c_float,   # attn_hc_rms_eps
    ctypes.c_float,   # moe_temp
    ctypes.c_float,   # moe_scale
    ctypes.c_float,   # moe_hc_eps
    ctypes.c_float,   # moe_hc_rms_eps
]


def _alloc_bytes_64b(payload: bytes, device: torch.device) -> torch.Tensor:
    """Allocate a 64B-aligned uint8 device buffer initialized from `payload`."""
    n = len(payload)
    raw = torch.empty((n + 64,), dtype=torch.uint8, device=device)
    rem = raw.data_ptr() % 64
    off = 0 if rem == 0 else (64 - rem)
    view = raw[off : off + n]
    host = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    view.copy_(host)
    return view


class FusedTarget40L:
    """Single-launch 40-layer persistent Target megakernel (L0..L39: 32 Normal + 8 Indexed)."""

    def __init__(
        self,
        layers: list,
        normal_attn,
        indexed_attn,
        target_moe,
        reducer: DirectReduce | None = None,
        *,
        fused_normal_moe: FusedNormalMoE | None = None,
        fused_indexed_moe: FusedIndexedMoE | None = None,
        bf16_wire: bool | None = None,
        target_l0_lut: torch.Tensor | None = None,
        so_path: str | Path | None = None,
    ):
        if bf16_wire is None:
            bf16_wire = os.environ.get("TPOT41_MOE_BF16_WIRE", "0") == "1"
        if not bool(getattr(target_moe, "use_mx4_direct", False)):
            raise RuntimeError("FusedTarget40L requires TargetMoE with TPOT41_MOE_MX4_DIRECT=1")
        path = get_lib_path("libfused_target_40l.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        p = ctypes.c_void_p

        self.fn_local = self.lib.ag_run_fused_target_40l_mx4direct
        self.fn_comm = self.lib.ag_run_fused_target_40l_mx4direct_comm
        self.fn_comm_prod = getattr(self.lib, "ag_run_fused_target_40l_mx4direct_comm_prod", None)
        self.fn_comm_bf16 = self.lib.ag_run_fused_target_40l_mx4direct_comm_bf16

        self.fn_local.argtypes = _FUSED_TARGET_40L_COMMON_ARGTYPES + [p]
        self.fn_local.restype = ctypes.c_int

        self.fn_comm.argtypes = _FUSED_TARGET_40L_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm.restype = ctypes.c_int

        if self.fn_comm_prod is not None:
            self.fn_comm_prod.argtypes = _FUSED_TARGET_40L_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
            self.fn_comm_prod.restype = ctypes.c_int

        self.fn_comm_bf16.argtypes = _FUSED_TARGET_40L_COMMON_ARGTYPES + [ctypes.POINTER(p), p]
        self.fn_comm_bf16.restype = ctypes.c_int

        self.bf16_wire = bool(bf16_wire)
        self._hc_shard_mode = os.environ.get("TPOT41_HC_SHARD", "attn").strip().lower()
        if reducer is not None:
            self.rank, self.windows = reducer.windows()
        else:
            self.rank, self.windows = int(target_moe.rank), None
        self.stream = int(torch.npu.current_stream().npu_stream)

        # Reuse or build per-layer descriptor tables (zero extra weight copies).
        self._normal = (
            fused_normal_moe
            if fused_normal_moe is not None
            else FusedNormalMoE(layers, normal_attn, target_moe, reducer, bf16_wire=bf16_wire)
        )
        self._indexed = (
            fused_indexed_moe
            if fused_indexed_moe is not None
            else FusedIndexedMoE(layers, indexed_attn, target_moe, reducer, bf16_wire=bf16_wire)
        )

        self.num_layers = len(layers)
        self.target_l0_lut = target_l0_lut
        tail_map = {2: 0, 8: 1, 14: 2}
        engram_map = {1: 0, 14: 1}
        meta_chunks: list[bytes] = []
        self._indexed_layers: list[tuple[int, SimpleNamespace]] = []
        self._normal_layers: list[tuple[int, SimpleNamespace]] = []

        for idx, dec_layer in enumerate(layers):
            is_idx = 1 if dec_layer.attn.rank_indices else 0
            if idx == 0:
                merge_mode = 0
            elif getattr(dec_layer, "engram", None) is not None:
                merge_mode = 2
            else:
                merge_mode = 1
            engram_idx = engram_map.get(idx, 0xFFFFFFFF)

            if is_idx:
                st = self._indexed.layer_states[idx]
                self._indexed_layers.append((idx, st))
                desc_ptr = int(st.desc.data_ptr())
                source = int(st.source)
                ncp = 0
                cp_stride = 0
                pad = int(st.pad)
                full_tiles = int(st.full_tiles)
                tap_offset = 0xFFFFFFFF
                tail_idx = tail_map.get(idx, 0xFFFFFFFF)
            else:
                st = self._normal.layer_states[idx]
                self._normal_layers.append((idx, st))
                desc_ptr = int(st.desc.data_ptr())
                source = 0
                ncp = int(st.ncp)
                cp_stride = int(st.cp_stride)
                pad = 0
                full_tiles = 0
                tap_offset = (idx - 37) * D if idx >= 37 else 0xFFFFFFFF
                tail_idx = 0xFFFFFFFF

            l0_lut_ptr = (
                int(target_l0_lut.data_ptr())
                if (idx == 0 and target_l0_lut is not None)
                else 0
            )
            meta_chunks.append(
                struct.pack(
                    "<Q10IQ2I",
                    desc_ptr,
                    is_idx,
                    merge_mode,
                    source,
                    ncp,
                    cp_stride,
                    pad,
                    full_tiles,
                    tap_offset,
                    tail_idx,
                    engram_idx,
                    l0_lut_ptr,
                    0, 0,
                )
            )

        st0 = self._normal.layer_states[0]
        self._st0 = st0
        self._st_last = self._normal.layer_states[self.num_layers - 1]
        self._pair_inputs = [
            self._indexed.layer_states[2].hc_y,
            self._indexed.layer_states[8].hc_y,
            self._indexed.layer_states[14].hc_y,
        ]
        dev = st0.desc.device
        self._meta_buf = _alloc_bytes_64b(b"".join(meta_chunks), dev)

    def __call__(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        pos: int,
        cursor: torch.Tensor,
        *,
        tap: torch.Tensor,
        engram_kvs: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor],
        tails: torch.Tensor,
        l0_ids: torch.Tensor | None = None,
    ):
        """Run all 40 Target layers (L0..L39) in ONE persistent kernel launch.

        Returns `(h_out, moe_out_6x1xD, next_pre, next_post, next_comb, pair_inputs)`.
        """
        h_c, pre_c = h.contiguous(), pre.contiguous()
        kv0 = engram_kvs[0].contiguous()
        kv1 = engram_kvs[1].contiguous()
        tails_c = tails.contiguous()
        tap_c = tap.contiguous()
        l0_ids_ptr = (
            int(l0_ids.contiguous().data_ptr())
            if (self.target_l0_lut is not None and l0_ids is not None)
            else 0
        )
        st0 = self._st0

        common = (
            self._meta_buf.data_ptr(),
            int(self.num_layers),
            h_c.data_ptr(),
            pre_c.data_ptr(),
            tap_c.data_ptr(),
            kv0.data_ptr(),
            kv1.data_ptr(),
            tails_c.data_ptr(),
            cursor.data_ptr(),
            l0_ids_ptr,
            int(pos),
            int(st0.hc_rounds),
            int(self.rank),
            st0.attn_eps,
            st0.attn_hc_eps,
            st0.attn_hc_rms_eps,
            st0.moe_temp,
            st0.moe_scale,
            st0.moe_hc_eps,
            st0.moe_hc_rms_eps,
        )
        if self.windows is None:
            rc = self.fn_local(*common, self.stream)
        elif self.bf16_wire:
            rc = self.fn_comm_bf16(*common, self.windows, self.stream)
        elif (
            self.fn_comm_prod is not None
            and self.target_l0_lut is not None
            and l0_ids_ptr != 0
            and self._hc_shard_mode == "attn"
        ):
            rc = self.fn_comm_prod(*common, self.windows, self.stream)
        else:
            rc = self.fn_comm(*common, self.windows, self.stream)
        if rc != 0:
            raise RuntimeError(f"FusedTarget40L failed (rc={rc})")

        for _, st in self._normal_layers:
            st.attn.batch = 1
            st.attn.next_pos = pos + 6
        for _, st in self._indexed_layers:
            a = st.attn
            width = (pos + 6) // a.r
            if st.source:
                a.shared["latent"] = st.bank[:1, :width]
                a.shared["keys"] = st.keys[:1, :width]
                a.shared["keys_mx4"] = st.keys_mx4
            if st.source == 1:
                a.shared["_spec_allowed"] = st.allowed
            a.shared["picks"] = st.picks
            a.shared["spec_kv"] = st.picked
            a.batch = 1
            a.next_pos = pos + 6

        st_last = self._st_last
        return (
            st_last.moe_res,
            st_last.moe_out.view(6, 1, D),
            st_last.moe_next_pre,
            st_last.moe_next_post,
            st_last.moe_next_comb,
            self._pair_inputs,
        )


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


class SuperDraftPairA:
    """Wave-63A SuperKernel A: Fused persistent Draft 3L (JE + L0LUT) + PairA (DraftTail + InputEngram)."""

    def __init__(self, fused_draft_layer: FusedDraftLayer, spec_ops, so_path: str | Path | None = None):
        path = get_lib_path("libsuper_draft_pair_a.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        p, u32, f32 = ctypes.c_void_p, ctypes.c_uint, ctypes.c_float
        argtypes = [
            p, p, u32,               # je_desc, desc_chain, num_stages
            p, p, p,                 # h_in, pre_in, rope_table
            u32, u32, u32,           # rows, hc_rounds, rank
            f32, f32, f32,           # attn_eps, attn_hc_eps, attn_hc_rms_eps
            f32, f32, f32, f32,      # moe_temp, moe_scale, moe_hc_eps, moe_hc_rms_eps
            p, ctypes.POINTER(p), p, # pair_a_desc, windows, stream
        ]
        self.fns: dict[str, object] = {}
        for mode, sym in (
            ("mx8", "ag_run_super_draft_pair_a_l0lut_comm_bf16_mx8"),
            ("bf16", "ag_run_super_draft_pair_a_l0lut_comm_bf16_bf16"),
            ("mx4", "ag_run_super_draft_pair_a_l0lut_comm_bf16_mx4"),
            ("local_mx8", "ag_run_super_draft_pair_a_l0lut_local_mx8"),
        ):
            fn = getattr(self.lib, sym, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = ctypes.c_int
                self.fns[mode] = fn
        self.fdl = fused_draft_layer
        self.spec_ops = spec_ops
        self._pa_desc_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def __call__(
        self,
        ids: torch.Tensor,
        shard_embed: torch.Tensor,
        journal,
        history: torch.Tensor,
        cursor: torch.Tensor,
        rope_table: torch.Tensor,
        rope_window: torch.Tensor,
        h: torch.Tensor,
        pre: torch.Tensor,
        draft,
        input_engram,
        anchor_token: torch.Tensor,
        proposed_buf: torch.Tensor,
        out_block_buf: torch.Tensor,
        *,
        T: int = 6,
        start_pos: int,
        stop: int,
        repeat: int = 4,
    ):
        fdl = self.fdl
        sp = self.spec_ops
        if not hasattr(fdl, "_desc_chain"):
            fdl.build_chain()
        ids_c = ids.contiguous()
        rows_per_rank, dim = shard_embed.shape
        num_tokens = int(ids_c.numel())
        l0_lut_ptr = int(fdl.l0_lut.data_ptr())
        je_entries = (
            ids_c.data_ptr(),
            shard_embed.data_ptr(),
            journal.rings.data_ptr(),
            journal.bank.data_ptr(),
            journal.log.data_ptr(),
            history.data_ptr(),
            journal.history.data_ptr(),
            cursor.data_ptr(),
            rope_table.data_ptr(),
            rope_window.data_ptr(),
            num_tokens | (int(rows_per_rank) << 32),
            int(dim) | (int(repeat) << 32),
            int(T) | (int(journal.cap) << 32),
            int(start_pos) | (int(stop) << 32),
            l0_lut_ptr,
            0,
        )
        je_desc = fdl._je_desc_cache.get(je_entries)
        if je_desc is None:
            je_desc = _alloc_desc_64b_n(list(je_entries), 16, h.device)
            fdl._je_desc_cache[je_entries] = je_desc

        hs = input_engram.hash_state
        g0, g1 = input_engram.g0, input_engram.g1
        g0_rows, g1_rows = int(g0.rows), int(g1.rows)
        g0_span = (g0_rows + 7) // 8
        g1_span = (g1_rows + 7) // 8
        n_vocab = int(draft.model.head.size(0))
        embed_is_fp32 = 1 if draft.markov_embed.dtype == torch.float32 else 0

        pa_entries = (
            draft.norm.contiguous().data_ptr(),
            sp.draft_head_b.data_ptr(),
            sp.draft_head_sb.data_ptr(),
            anchor_token.contiguous().data_ptr(),
            draft.markov_embed.contiguous().data_ptr(),
            sp.markov_head_bf16.data_ptr(),
            proposed_buf.data_ptr(),
            out_block_buf.data_ptr(),
            0,
            0,
            sp.epi_ws.data_ptr(),
            hs.table.data_ptr(),
            hs.history.data_ptr(),
            input_engram.hist_scratch.data_ptr(),
            hs.limbs.data_ptr(),
            hs.moduli.data_ptr(),
            hs.origins.data_ptr(),
            g0.table.data_ptr(),
            g0.scales.data_ptr(),
            g1.table.data_ptr(),
            g1.scales.data_ptr(),
            input_engram.shard_embed.data_ptr(),
            input_engram.b0.data_ptr(),
            input_engram.b1.data_ptr(),
            input_engram.out_assembled.data_ptr(),
            input_engram.h_out.data_ptr(),
            input_engram.pre_out.data_ptr(),
            input_engram.ws.data_ptr(),
            5,  # B_in
            5,  # steps
            1,  # ffn_slots
            1,  # x_is_fp32 (Draft L2 moe_out is FP32)
            _f32_to_u32(float(draft.stages[-1].f.rms_eps)),
            n_vocab,
            int(fdl.rank * n_vocab),
            embed_is_fp32,
            int(g0.start) & 0xFFFFFFFF,
            g0_rows,
            g0_span,
            int(g1.start) & 0xFFFFFFFF,
            g1_rows,
            g1_span,
            int(input_engram.vocab_start) & 0xFFFFFFFF,
            int(input_engram.shard_embed.size(0)) & 0xFFFFFFFF,
            0,
            0,
            0,
            0,
        )
        pa_desc = self._pa_desc_cache.get(pa_entries)
        if pa_desc is None:
            pa_desc = _alloc_desc_64b_n(list(pa_entries), 48, h.device)
            self._pa_desc_cache[pa_entries] = pa_desc

        st0 = fdl.stage_states[0]
        h_c, pre_c = h.contiguous(), pre.contiguous()
        stream = int(torch.npu.current_stream(h_c.device).npu_stream)
        fn = self.fns[sp.draft_head_mode]
        rc = fn(
            je_desc.data_ptr(),
            fdl._desc_chain.data_ptr(),
            int(len(fdl.stage_states)),
            h_c.data_ptr(),
            pre_c.data_ptr(),
            rope_window.data_ptr(),
            num_tokens,
            int(st0.hc_rounds),
            int(fdl.rank),
            st0.attn_eps,
            st0.attn_hc_eps,
            st0.attn_hc_rms_eps,
            st0.moe_temp,
            st0.moe_scale,
            st0.moe_hc_eps,
            st0.moe_hc_rms_eps,
            pa_desc.data_ptr(),
            fdl.windows,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"SuperDraftPairA failed (mode={sp.draft_head_mode}, rc={rc})")
        return input_engram.out_assembled.unbind(0), input_engram.h_out, input_engram.pre_out


class SuperTargetPairB:
    """Wave-63A SuperKernel B: Fused persistent Target 40L (comm_prod) + cold-outlined PairB (Verifier + Seed)."""

    def __init__(self, fused_target_40l: FusedTarget40L, spec_ops, so_path: str | Path | None = None):
        path = get_lib_path("libsuper_target_pair_b.so", so_path)
        self.lib = ctypes.CDLL(str(path))
        p = ctypes.c_void_p
        argtypes = _FUSED_TARGET_40L_COMMON_ARGTYPES + [p, ctypes.POINTER(p), p]
        self.fn_comm_prod = self.lib.ag_run_super_target_40l_pair_b_comm_prod
        self.fn_comm_prod.argtypes = argtypes
        self.fn_comm_prod.restype = ctypes.c_int
        self.fn_comm = getattr(self.lib, "ag_run_super_target_40l_pair_b_comm", None)
        if self.fn_comm is not None:
            self.fn_comm.argtypes = argtypes
            self.fn_comm.restype = ctypes.c_int
        self.ft40 = fused_target_40l
        self.spec_ops = spec_ops
        self._pb_desc_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def __call__(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        pos: int,
        cursor: torch.Tensor,
        *,
        tap: torch.Tensor,
        engram_kvs: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor],
        tails: torch.Tensor,
        l0_ids: torch.Tensor | None,
        model,
        draft,
        journal,
        block: torch.Tensor,
        target_buf: torch.Tensor,
        keep: torch.Tensor,
        accepted: torch.Tensor,
        token: torch.Tensor,
        words: torch.Tensor,
        history: torch.Tensor,
        seed_hidden: torch.Tensor,
        start_pos: int,
        stop: int,
        prev_cursor_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ft40 = self.ft40
        sp = self.spec_ops
        prev_cur = sp.prev_cursor if prev_cursor_out is None else prev_cursor_out
        st = sp.seed_scratch
        x2, x8, x14 = ft40._pair_inputs
        n_vocab = int(model.head.size(0))

        pb_entries = (
            model.norm.contiguous().data_ptr(),
            sp.head_b_mx.data_ptr(),
            sp.head_sb_mx.data_ptr(),
            model.head.contiguous().data_ptr(),
            block.contiguous().data_ptr(),
            target_buf.data_ptr(),
            0,
            0,
            0,
            cursor.data_ptr(),
            keep.data_ptr(),
            accepted.data_ptr(),
            0,
            prev_cur.data_ptr(),
            journal.rings.data_ptr(),
            journal.bank.data_ptr(),
            journal.log.data_ptr(),
            history.data_ptr(),
            journal.history.data_ptr(),
            journal.table.data_ptr(),
            x2.contiguous().data_ptr(),
            x8.contiguous().data_ptr(),
            x14.contiguous().data_ptr(),
            tails.contiguous().data_ptr(),
            token.data_ptr(),
            words.data_ptr(),
            0,
            0,
            sp.epi_ws.data_ptr(),
            seed_hidden.contiguous().data_ptr(),
            sp.b_wm_tp8.data_ptr(),
            sp.sb_wm_tp8.data_ptr(),
            draft.main_norm.data_ptr(),
            sp.b_wk.data_ptr(),
            sp.sb_wk.data_ptr(),
            draft.seed_norm.data_ptr(),
            draft.table.data_ptr(),
            draft.stages[0].ring.data_ptr(),
            draft.stages[1].ring.data_ptr(),
            draft.stages[2].ring.data_ptr(),
            st["a_x"].data_ptr(),
            st["sa_x"].data_ptr(),
            st["main_f32"].data_ptr(),
            st["a_main"].data_ptr(),
            st["sa_main"].data_ptr(),
            st["sa_tmp"].data_ptr(),
            st["kv_f32"].data_ptr(),
            6,  # T
            1,  # ffn_slots
            1,  # x_is_fp32 (Target L39 moe_out is FP32)
            _f32_to_u32(float(model.layers[-1].f.rms_eps)),
            n_vocab,
            int(ft40.rank * n_vocab),
            int(journal.cap),
            int(start_pos),
            int(stop),
            1,  # advance_cursor
            _f32_to_u32(float(draft.c.norm_eps)),
            1,  # seed_quant
            0,
            0,
            0,
            0,
            0,
        )
        pb_desc = self._pb_desc_cache.get(pb_entries)
        if pb_desc is None:
            pb_desc = _alloc_desc_64b_n(list(pb_entries), 64, h.device)
            self._pb_desc_cache[pb_entries] = pb_desc

        h_c, pre_c = h.contiguous(), pre.contiguous()
        kv0 = engram_kvs[0].contiguous()
        kv1 = engram_kvs[1].contiguous()
        tails_c = tails.contiguous()
        tap_c = tap.contiguous()
        l0_ids_ptr = (
            int(l0_ids.contiguous().data_ptr())
            if (ft40.target_l0_lut is not None and l0_ids is not None)
            else 0
        )
        st0 = ft40._st0
        stream = int(torch.npu.current_stream(h_c.device).npu_stream)
        common = (
            ft40._meta_buf.data_ptr(),
            int(ft40.num_layers),
            h_c.data_ptr(),
            pre_c.data_ptr(),
            tap_c.data_ptr(),
            kv0.data_ptr(),
            kv1.data_ptr(),
            tails_c.data_ptr(),
            cursor.data_ptr(),
            l0_ids_ptr,
            int(pos),
            int(st0.hc_rounds),
            int(ft40.rank),
            st0.attn_eps,
            st0.attn_hc_eps,
            st0.attn_hc_rms_eps,
            st0.moe_temp,
            st0.moe_scale,
            st0.moe_hc_eps,
            st0.moe_hc_rms_eps,
        )
        if ft40.target_l0_lut is not None and l0_ids_ptr != 0 and ft40._hc_shard_mode == "attn":
            rc = self.fn_comm_prod(*common, pb_desc.data_ptr(), ft40.windows, stream)
        elif self.fn_comm is not None:
            rc = self.fn_comm(*common, pb_desc.data_ptr(), ft40.windows, stream)
        else:
            raise RuntimeError("SuperTargetPairB requires L0-LUT + TPOT41_HC_SHARD=attn")
        if rc != 0:
            raise RuntimeError(f"SuperTargetPairB failed (rc={rc})")

        for _, st_n in ft40._normal_layers:
            st_n.attn.batch = 1
            st_n.attn.next_pos = pos + 6
        for _, st_i in ft40._indexed_layers:
            a = st_i.attn
            width = (pos + 6) // a.r
            if st_i.source:
                a.shared["latent"] = st_i.bank[:1, :width]
                a.shared["keys"] = st_i.keys[:1, :width]
                a.shared["keys_mx4"] = st_i.keys_mx4
            if st_i.source == 1:
                a.shared["_spec_allowed"] = st_i.allowed
            a.shared["picks"] = st_i.picks
            a.shared["spec_kv"] = st_i.picked
            a.batch = 1
            a.next_pos = pos + 6
        return prev_cur
