"""Offline paired execution plans for TPOT41. T=6, local heads, TP8."""
from dataclasses import dataclass

C2 = (2, 8, 14)
LATE = (20, 24, 28, 32, 36)
SOURCES = C2 + LATE
PLANS = {"tp8": (), "l2": (2,), "c2": C2, "late": LATE, "pair": SOURCES,
         "l2wide": (2,), "wide": SOURCES}
WIDE = frozenset(("l2wide", "wide"))
# V3 variants use the original local head layout on all eight ranks.
LOCAL_VARIANTS = {"resident": 2, "rows": 3, "bracket": 4, "splitprobe": 5}

@dataclass(frozen=True)
class Layer:
    layer: int
    kv: int | None
    index: int | None
    ratio: int
    paired: bool

    def heads(self, rank):
        if self.paired and rank % 2:
            return ()
        return tuple(range(rank*8, rank*8 + (16 if self.paired else 8)))

def plan(mode):
    enabled = PLANS[mode]
    kv = idx = None
    layers = []
    for i in range(40):
        if i in C2 or i == 20:
            kv = i
        if i in SOURCES:
            idx = i
        layers.append(Layer(i, kv, idx, 0 if kv is None else (2 if kv in C2 else 1), i in enabled))
    return tuple(layers)

def validate_config(cfg):
    expected = dict(n_layers=40, dim=5120, n_heads=64, head_dim=512, o_groups=8,
                    n_mtp_layers=3, dspark_block_size=5, index_topk=512, window_size=128,
                    index_n_heads=32, index_head_dim=128, candidate_source_layer=20,
                    candidate_block_size=8, candidate_topk_blocks=2048, engram_layer_ids=[1,14],
                    kv_source_layers=[*C2,20], index_source_layers=list(SOURCES))
    for k,v in expected.items():
        if getattr(cfg,k,None) != v:
            raise ValueError(f"MegaMLA expects {k}={v}")
    if list(cfg.compress_ratios[:40]) != [l.ratio for l in plan("pair")]:
        raise ValueError("unsupported KV grouping")

def pack_partner(attn, rank):
    """Exchange packed shards once during setup. Never mutate the reference path."""
    import torch
    import torch.distributed as dist
    original = attn._mx8
    keys = ("b_jq", "sb_jq", "b_wa", "sb_wa", "b_wb", "sb_wb")
    parts = [original[k][:32] if k.endswith("jq") else original[k] for k in keys]
    parts.append(attn.w["attn_sink"])
    sizes = [t.nbytes for t in parts]
    if sizes != [5242880,163840,4194304,131072,5242880,163840,32]:
        raise ValueError(f"packed weight sizes {sizes}")
    wire = torch.cat([t.contiguous().view(torch.uint8).flatten() for t in parts])
    recv = wire.new_empty(8 * wire.numel())
    dist.all_gather_into_tensor(recv, wire)
    if rank % 2:
        return original, parts[-1]
    peer = recv.view(8,-1)[rank+1].split(sizes)
    joined = [torch.cat((x, y.view(x.dtype).view_as(x)), dim=0).contiguous()
              for x,y in zip(parts,peer)]
    return {**original, **dict(zip(keys,joined))}, joined[-1]
