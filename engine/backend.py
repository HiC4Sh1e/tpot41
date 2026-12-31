"""Runtime compiler backend selection (bisheng vs acc-a5) for TPOT41 native operators.

Environment variables:
    TPOT41_BACKEND     : "bisheng" (default) or "acc-a5"
    TPOT41_ACC_A5_OPS  : Optional comma-separated list of operators to load from
                         csrc/build_acc_a5 even when TPOT41_BACKEND=bisheng
                         (e.g. "spec,vocab,hc,attn_indexed" or "libspec.so,libhc.so").
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

BackendName = Literal["bisheng", "acc-a5"]

_CSRC_DIR = Path(__file__).resolve().parents[1] / "csrc"
_VALID_BACKENDS = ("bisheng", "acc-a5")


def _normalize_op_name(op_or_lib: str) -> str:
    name = op_or_lib.strip()
    if name.startswith("lib") and name.endswith(".so"):
        name = name[3:-3]
    elif name.endswith(".so"):
        name = name[:-3]
    return name


def get_backend() -> BackendName:
    """Return the active global backend: 'bisheng' (default) or 'acc-a5'."""
    raw = os.environ.get("TPOT41_BACKEND", "bisheng").strip().lower()
    if not raw or raw == "bisheng":
        return "bisheng"
    if raw in ("acc-a5", "acc_a5", "acca5"):
        return "acc-a5"
    raise ValueError(
        f"Invalid TPOT41_BACKEND={raw!r}; expected one of {_VALID_BACKENDS}"
    )


def get_acc_a5_ops() -> frozenset[str]:
    """Return normalized operator names forced onto the acc-a5 backend via TPOT41_ACC_A5_OPS."""
    raw = os.environ.get("TPOT41_ACC_A5_OPS", "").strip()
    if not raw:
        return frozenset()
    ops = set()
    for token in raw.split(","):
        norm = _normalize_op_name(token)
        if norm:
            ops.add(norm)
    return frozenset(ops)


def get_op_backend(op_or_lib: str) -> BackendName:
    """Return the effective backend for a specific operator or shared library name."""
    if _normalize_op_name(op_or_lib) in get_acc_a5_ops():
        return "acc-a5"
    return get_backend()


def get_build_dir(backend: str | None = None) -> Path:
    """Return csrc/build for 'bisheng' or csrc/build_acc_a5 for 'acc-a5'."""
    active = get_backend() if backend is None else backend.strip().lower()
    if active == "bisheng":
        return _CSRC_DIR / "build"
    if active in ("acc-a5", "acc_a5", "acca5"):
        return _CSRC_DIR / "build_acc_a5"
    raise ValueError(f"Invalid backend={backend!r}; expected one of {_VALID_BACKENDS}")


def get_lib_path(lib_name: str, explicit_path: str | Path | None = None) -> Path:
    """Resolve the shared library path for `lib_name` (e.g. 'libspec.so').

    If `explicit_path` is provided, it takes precedence. Otherwise, chooses between
    csrc/build/<lib_name> and csrc/build_acc_a5/<lib_name> according to
    TPOT41_ACC_A5_OPS and TPOT41_BACKEND (defaulting to bisheng / csrc/build).
    """
    if explicit_path is not None:
        return Path(explicit_path).resolve(strict=True)
    if not lib_name.endswith(".so"):
        lib_name = f"lib{lib_name}.so"
    op_backend = get_op_backend(lib_name)
    return (get_build_dir(op_backend) / lib_name).resolve(strict=True)
