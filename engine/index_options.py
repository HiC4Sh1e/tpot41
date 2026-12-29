"""Startup-only controls for the DS41 T6 research kernels."""
from contextlib import contextmanager
from dataclasses import dataclass


# Match the evaluated fa1531f four-kernel, two-packet graph. The caller owns
# the process during construction. Do not leak flags into later engines.
FOUR = {"TPOT41_" + k: "1" for k in (
    "MOE_MX4_DIRECT", "DRAFT_MOE_MX4_DIRECT", "MOE_MX8_SHARED", "MOE_FP32_FN",
    "DRAFT_L0_LUT", "TARGET_L0_LUT", "FUSE_TARGET_40L", "FUSE_DRAFT_LAYER", "FUSE_DRAFT_CHAIN",
    "FUSE_JE_DRAFT_CHAIN", "FUSE_BOOKEND_PAIRS", "FUSE_VERIFIER_SEED", "FUSE_DRAFT_TAIL_INPUT",
)}
FOUR.update({"TPOT41_" + k: "0" for k in (
    "MOE_BF16_WIRE", "FUSE_NORMAL_MOE", "FUSE_NORMAL_CHAIN", "FUSE_INDEXED_MOE",
)})
GATHER_POS = 1024 + 128 * 1024
HISTORY_POS = 1024 + 256 * 1024
MAX_CAPACITY = 526848


@contextmanager
def four_kernel_defaults(env):
    """Fill only compatible settings and restore the caller's environment."""
    compatible = (env.get("TPOT41_BACKEND", "").strip().lower() in ("", "bisheng")
                  and not env.get("TPOT41_ACC_A5_OPS", "").strip()
                  and env.get("TPOT41_HC_SHARD", "attn") == "attn"
                  and all(env.get(k, v) == v for k, v in FOUR.items()))
    missing = {k: v for k, v in FOUR.items() if compatible and k not in env}
    try:
        env.update(missing)
        yield compatible
    finally:
        for k in missing:
            env.pop(k, None)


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
    def read(cls, env, *, serving_capacity=None):
        rows = env.get("TPOT41_FUSE_TARGET_ROWS", "0")
        prefill = env.get("TPOT41_INDEX_PREFILL", "0")
        auto = (serving_capacity is not None and 102400 <= serving_capacity <= MAX_CAPACITY
                and rows == "0" and prefill == "0" and env.get("TPOT41_FUSE_TARGET_40L") == "1")
        pos = int(env.get("TPOT41_INDEX_MIN_POS", GATHER_POS if auto else 65536))
        threshold = int(env.get("TPOT41_HISTORY_MIN_POS", HISTORY_POS))
        # No workspace for unreachable gates. At reachable positions the device
        # checks the live cursor on *each* round, including mid-request crossings.
        gather = auto and serving_capacity - 8 > pos
        mode = env.get("TPOT41_INDEX_KEYS", "shared" if gather else "off")
        # Native two-row scoring leaves only 3/3/2 replicas. The measured
        # incremental cost of another collective erased the history savings.
        history = env.get("TPOT41_INDEX_HISTORY", "off")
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
