"""Zero-copy safetensors checkpoint loader for DeepSeek-V4.1 TP8."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import struct
from types import SimpleNamespace
import torch

TYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E8M0": torch.uint8,
    "F8_E4M3": torch.uint8,
    "I8": torch.int8,
    "F16": torch.float16,
}
COLUMN = {"embed", "head", "wq_b", "wo_a", "weights_proj", "attn_sink"}


def load_config(path: str | Path, max_seq_len: int = 524288) -> SimpleNamespace:
    data = json.loads((Path(path) / "inference/config.json").read_text(encoding="utf-8"))
    data.update(
        max_batch_size=1,
        max_seq_len=int(max_seq_len),
        gate_temp=1.0,
        norm_topk_prob=True,
        attn_quant=True,
    )
    return SimpleNamespace(**data)


def _canonical(key: str) -> str:
    return (
        key.removeprefix("model.")
        .replace("self_attn", "attn")
        .replace("mlp", "ffn")
        .replace("weight_scale_inv", "scale")
        .replace("e_score_correction_bias", "bias")
    )


def dequant_fp8(raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = raw.shape
    r, c = scale.shape
    block = n // r
    if block not in (32, 128) or n != r * block or k != c * block:
        raise ValueError(f"invalid FP8 block geometry {raw.shape}, {scale.shape}")
    factors = torch.exp2(scale.float() - 127.0).masked_fill_(scale == 255, float("nan"))
    out = torch.empty((n, k), dtype=torch.bfloat16)
    for i in range(0, r, 32):
        rows = slice(i * block, (i + 32) * block)
        x = raw[rows].view(torch.float8_e4m3fn).float().reshape(-1, block, c, block)
        x.mul_(factors[i : i + 32, None, :, None])
        out[rows].copy_(x.flatten(2).flatten(0, 1))
    return out


class Checkpoint:
    def __init__(self, path: str | Path, cfg: SimpleNamespace, rank: int, world: int, device: torch.device):
        self.root = Path(path)
        self.device, self.rank, self.world = torch.device(device), int(rank), int(world)
        index = json.loads((self.root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.groups: dict[int, dict[str, tuple[str, str]]] = defaultdict(dict)
        self.draft: dict[int, dict[str, tuple[str, str]]] = defaultdict(dict)
        self.draft_count = int(getattr(cfg, "n_mtp_layers", 0))
        self.files: dict[str, torch.Tensor] = {}
        self.headers: dict[str, tuple[int, dict]] = {}

        for source, file in index.items():
            key = _canonical(source)
            layer = -1
            if key.startswith("mtp."):
                if not self.draft_count:
                    continue
                _, number, key = key.split(".", 2)
                stage = int(number)
                if not (0 <= stage < self.draft_count):
                    continue
                match = re.match(r"ffn\.experts\.(\d+)\.", key)
                if match and int(match[1]) // (cfg.dspark_n_routed_experts // world) != rank:
                    continue
                self.draft[stage][key] = (file, source)
                continue
            if key.startswith("layers."):
                _, number, key = key.split(".", 2)
                layer = int(number)
                if layer >= cfg.n_layers:
                    continue
                match = re.match(r"ffn\.experts\.(\d+)\.", key)
                if match and int(match[1]) // (cfg.n_routed_experts // world) != rank:
                    continue
            elif key not in {"head.weight", "embed.weight", "norm.weight"}:
                continue
            self.groups[layer][key] = (file, source)

    def _open(self, file: str) -> None:
        if file in self.files:
            return
        path = self.root / file
        size = path.stat().st_size
        with path.open("rb") as fp:
            (length,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(length))
        header.pop("__metadata__", None)
        self.headers[file] = (8 + length, header)
        self.files[file] = torch.from_file(str(path), shared=False, size=size, dtype=torch.uint8)

    def _entries(self, layer):
        return self.draft[layer[1]] if isinstance(layer, tuple) else self.groups[layer]

    def draft_layer(self, stage: int) -> dict[str, torch.Tensor]:
        return self.layer(("mtp", stage))

    def tensor(self, layer, key: str) -> tuple[torch.Tensor, str]:
        file, source = self._entries(layer)[key]
        self._open(file)
        offset, header = self.headers[file]
        entry = header[source]
        typ, shape = entry["dtype"], entry["shape"]
        start, end = entry["data_offsets"]
        x = self.files[file][offset + start : offset + end].view(TYPES[typ]).view(shape)
        proj = key.removesuffix(".weight").removesuffix(".scale").split(".")[-1]
        if key.startswith("engram.embed."):
            span = math.ceil(x.size(0) / self.world)
            x = x[self.rank * span : (self.rank + 1) * span]
        elif key.startswith("attn.indexer."):
            pass  # Replicated across TP8 ranks to eliminate index collective
        elif proj in COLUMN or proj == "wo_b":
            axis = int(proj == "wo_b")
            span = x.size(axis) // self.world
            x = x.narrow(axis, self.rank * span, span)
        return x, typ

    def layer(self, layer) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        is_main = not isinstance(layer, tuple) and layer >= 0
        for key in self._entries(layer):
            packed = key.startswith(("ffn.experts.", "engram.embed."))
            if key.endswith(".scale") and not packed:
                continue
            x, typ = self.tensor(layer, key)
            if typ == "F8_E4M3" and not packed:
                scale, _ = self.tensor(layer, key.removesuffix(".weight") + ".scale")
                if is_main and (key.startswith("attn.") or key == "engram.wkv.weight"):
                    root = key.removesuffix(".weight")
                    raw_dev = self.device if key == "engram.wkv.weight" else "cpu"
                    result[root + ".raw"] = x.contiguous().to(raw_dev)
                    result[root + ".raw_scale"] = scale.contiguous().to(raw_dev)
                x = dequant_fp8(x, scale)
            if x.numel() >= 2**31 and self.device.type != "cpu":
                target = torch.empty_like(x, device=self.device)
                for dst, src in zip(target.split(1 << 20), x.split(1 << 20)):
                    dst.copy_(src)
                result[key] = target
            else:
                result[key] = x.contiguous().to(self.device)
        return result

    def close_mmaps(self) -> None:
        self.files.clear()
        self.headers.clear()
