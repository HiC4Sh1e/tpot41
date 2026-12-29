"""Startup-only controls for the DS41 T6 research kernels."""
from dataclasses import dataclass


HISTORY_LAYERS = {"off": (), "l2": (2,), "l8": (8,), "l14": (14,), "l20": (20,), "c2": (2, 8, 14),
                  "all": (2, 8, 14, 20)}


def history_layers(mode, position):
    if mode not in HISTORY_LAYERS or not 131072 <= position <= 526336:
        raise ValueError("invalid CP8 mode or physical position")
    return HISTORY_LAYERS[mode]


@dataclass(frozen=True)
class IndexOptions:
    candidate: str
    position: int
    prefill: bool
    history: str = "off"
    history_position: int = 263168

    def signature(self):
        return [("off","l24","shared").index(self.candidate), self.position, int(self.prefill),
                sum(1<<i for i in history_layers(self.history,self.history_position)), self.history_position]

    @classmethod
    def read(cls, env):
        mode = env.get("TPOT41_INDEX_KEYS", "off")
        pos = int(env.get("TPOT41_INDEX_MIN_POS", "65536"))
        rows = env.get("TPOT41_FUSE_TARGET_ROWS", "0")
        prefill = env.get("TPOT41_INDEX_PREFILL", "0")
        history = env.get("TPOT41_INDEX_HISTORY", "off")
        threshold = int(env.get("TPOT41_HISTORY_MIN_POS", "263168"))
        cp = history_layers(history, threshold)
        if cp and (rows == "1" or env.get("TPOT41_FUSE_TARGET_40L") != "1"):
            raise ValueError("CP8 requires the dedicated 40L graph without row exchange")
        if mode not in ("off", "l24", "shared") or not 65536 <= pos <= 526336:
            raise ValueError("unsupported TPOT41 index mode or physical position")
        if rows not in ("0", "1") or prefill not in ("0", "1"):
            raise ValueError("rows and prefill switches require 0 or 1")
        if mode != "off" and rows == "1":
            raise ValueError("row exchange and candidate gather are distinct target graphs")
        if (mode != "off" or rows == "1") and env.get("TPOT41_FUSE_TARGET_40L") != "1":
            raise ValueError("these index kernels require TPOT41_FUSE_TARGET_40L=1")
        return cls(mode, pos, prefill == "1", history, threshold)
