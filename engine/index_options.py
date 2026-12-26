"""Startup-only controls for the DS41 T6 research kernels."""
from dataclasses import dataclass


@dataclass(frozen=True)
class IndexOptions:
    candidate: str
    position: int
    prefill: bool

    @classmethod
    def read(cls, env):
        mode = env.get("TPOT41_INDEX_KEYS", "off")
        pos = int(env.get("TPOT41_INDEX_MIN_POS", "65536"))
        rows = env.get("TPOT41_FUSE_TARGET_ROWS", "0")
        prefill = env.get("TPOT41_INDEX_PREFILL", "0")
        if mode not in ("off", "l24", "shared") or not 65536 <= pos <= 526336:
            raise ValueError("unsupported TPOT41 index mode or physical position")
        if rows not in ("0", "1") or prefill not in ("0", "1"):
            raise ValueError("rows and prefill switches require 0 or 1")
        if mode != "off" and rows == "1":
            raise ValueError("row exchange and candidate gather are distinct target graphs")
        if (mode != "off" or rows == "1") and env.get("TPOT41_FUSE_TARGET_40L") != "1":
            raise ValueError("these index kernels require TPOT41_FUSE_TARGET_40L=1")
        return cls(mode, pos, prefill == "1")
