"""8-rank MTE UB_MEM collective transport and sharded embedding."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import torch
import torch.distributed as dist

WORLD = 8
_ROOT_BYTES = 4108
_PTR = ct.c_void_p
_WIN_ARRAY = _PTR * WORLD
_BUILD_DIR = Path(__file__).resolve().parents[1] / "csrc" / "build"


def _fn(lib, name: str, *types, restype=ct.c_int):
    fn = getattr(lib, name)
    fn.argtypes = list(types)
    fn.restype = restype
    return fn


def coerce_windows(windows) -> _WIN_ARRAY:
    if isinstance(windows, _WIN_ARRAY):
        return windows
    arr = _WIN_ARRAY()
    for i, item in enumerate(windows):
        if isinstance(item, torch.Tensor):
            arr[i] = int(item.data_ptr())
        elif isinstance(item, ct.c_void_p):
            arr[i] = int(item.value)
        else:
            arr[i] = int(item)
    return arr


class DirectReduce:
    """Private 8-rank HCCL UB_MEM window domain backed by libmoe.so."""

    def __init__(self, lib_path: str | Path | None = None, *, hccl_path: str = "libhccl.so"):
        if not dist.is_initialized() or dist.get_world_size() != WORLD:
            raise RuntimeError("DirectReduce requires an initialized 8-rank process group")
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("set TASK_QUEUE_ENABLE=0 before importing torch_npu")
        self.rank = dist.get_rank()
        self.index = torch.npu.current_device()
        self._bound_stream = int(torch.npu.current_stream().npu_stream)
        path = Path(lib_path or (_BUILD_DIR / "libmoe.so")).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).digest()

        self._hccl = ct.CDLL(hccl_path)
        get_root = _fn(self._hccl, "HcclGetRootInfo", _PTR)
        init_root = _fn(self._hccl, "HcclCommInitRootInfo", ct.c_uint32, _PTR, ct.c_uint32, ct.POINTER(_PTR))
        self._destroy = _fn(self._hccl, "HcclCommDestroy", _PTR)

        self._lib = ct.CDLL(str(path))
        self._init = _fn(self._lib, "v41_init", _PTR, ct.c_int, ct.c_int, _PTR)
        self._close = _fn(self._lib, "v41_close")
        self._probe = _fn(self._lib, "v41_check") if hasattr(self._lib, "v41_check") else None
        self._windows_fn = _fn(self._lib, "v41_windows", ct.POINTER(_PTR), ct.POINTER(ct.c_uint32))

        root = torch.zeros(_ROOT_BYTES + len(digest), dtype=torch.uint8, device="cpu")
        if self.rank == 0:
            rc = get_root(root.data_ptr())
            if rc != 0:
                raise RuntimeError(f"HcclGetRootInfo failed ({rc})")
            root[_ROOT_BYTES:] = torch.tensor(list(digest), dtype=torch.uint8)
        pkt = root.to(f"npu:{self.index}")
        dist.broadcast(pkt, src=0)
        root.copy_(pkt.cpu())
        if bytes(root[_ROOT_BYTES:].tolist()) != digest:
            raise RuntimeError("libmoe.so digest mismatch across ranks")

        comm = _PTR()
        rc = init_root(WORLD, root.data_ptr(), self.rank, ct.byref(comm))
        if rc != 0 or not comm.value:
            raise RuntimeError(f"HcclCommInitRootInfo failed ({rc})")
        self._comm = comm

        rc = self._init(self._comm, self.rank, WORLD, self._bound_stream)
        if rc != 0:
            raise RuntimeError(f"v41_init failed ({rc})")
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()

        arr = _WIN_ARRAY()
        rk = ct.c_uint32(0)
        rc = self._windows_fn(arr, ct.byref(rk))
        if rc != 0 or int(rk.value) != self.rank:
            raise RuntimeError(f"v41_windows failed ({rc})")
        self._win_arr = arr

    def windows(self) -> tuple[int, _WIN_ARRAY]:
        return self.rank, self._win_arr

    def check(self) -> None:
        torch.npu.synchronize()
        if self._probe is not None:
            rc = self._probe()
            if rc != 0:
                raise RuntimeError(f"v41_check failed ({rc})")

    def close(self) -> None:
        if getattr(self, "_comm", None) is not None and self._comm.value:
            torch.npu.synchronize()
            self._close()
            self._destroy(self._comm)
            self._comm = _PTR()


class CommOps:
    """Wrapper around csrc/build/libcomm.so for owner-routed TP8 sharded embedding."""

    def __init__(self, reducer: DirectReduce, so_path: str | Path | None = None):
        path = Path(so_path or (_BUILD_DIR / "libcomm.so")).resolve(strict=True)
        self.lib = ct.CDLL(str(path))
        self.rank, self.win = reducer.windows()
        u32 = ct.c_uint32
        self._embed_fn = _fn(
            self.lib,
            "ag_comm_sharded_embed_rep_bf16",
            _PTR, _PTR, _PTR, u32, u32, u32, u32, u32, ct.POINTER(_PTR), _PTR,
        )
        self._journal_embed_fn = _fn(
            self.lib,
            "ag_comm_journal_and_sharded_embed_rep_bf16",
            *([_PTR] * 11),
            *([u32] * 9),
            ct.POINTER(_PTR),
            _PTR,
        )

    def sharded_embed(
        self,
        ids: torch.Tensor,
        shard_embed: torch.Tensor,
        *,
        repeat: int = 1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids_c = ids.contiguous()
        rows_per_rank, dim = shard_embed.shape
        if out is None:
            shape = (*ids_c.shape, dim) if repeat == 1 else (ids_c.numel(), 1, repeat, dim)
            out = shard_embed.new_empty(shape)
        stream = int(torch.npu.current_stream(ids_c.device).npu_stream)
        rc = self._embed_fn(
            out.data_ptr(),
            ids_c.data_ptr(),
            shard_embed.data_ptr(),
            int(ids_c.numel()),
            int(rows_per_rank),
            int(dim),
            int(repeat),
            int(self.rank),
            self.win,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"ag_comm_sharded_embed_rep_bf16 failed ({rc})")
        return out

    def journal_and_sharded_embed(
        self,
        ids: torch.Tensor,
        shard_embed: torch.Tensor,
        journal,
        history: torch.Tensor,
        cursor: torch.Tensor,
        rope_table: torch.Tensor,
        rope_window: torch.Tensor,
        *,
        T: int = 6,
        start_pos: int,
        stop: int,
        repeat: int = 4,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids_c = ids.contiguous()
        rows_per_rank, dim = shard_embed.shape
        if out is None:
            shape = (*ids_c.shape, dim) if repeat == 1 else (ids_c.numel(), 1, repeat, dim)
            out = shard_embed.new_empty(shape)
        stream = int(torch.npu.current_stream(ids_c.device).npu_stream)
        rc = self._journal_embed_fn(
            out.data_ptr(),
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
            int(ids_c.numel()),
            int(rows_per_rank),
            int(dim),
            int(repeat),
            int(T),
            int(journal.cap),
            int(start_pos),
            int(stop),
            int(self.rank),
            self.win,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"ag_comm_journal_and_sharded_embed_rep_bf16 failed ({rc})")
        return out
