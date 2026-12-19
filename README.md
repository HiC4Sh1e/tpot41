# TPOT41

[English](README.md) | [简体中文](README_zh.md)

**1ms-class ultra-low-latency single-stream inference engine for DeepSeek-V4.1 on a single 8× Ascend 950DT (`dav-3510`) node — achieving as fast as `0.78 ms` TPOT (`1,285 tok/s` per stream).**

---

## Key Highlights

- **1ms-Class Decode Latency (Down to `0.78 ms` TPOT)**:
  - Purpose-built to push single-stream (`BS=1`, `TP8`) interactive decode latency to the hardware limit on 8× Ascend 950DT.
  - Sustains **1ms-level single-stream inference, reaching `0.778 ms` (`~0.78 ms`) end-to-end TPOT and `0.704 ms` P50 ITL** on a 6K prefix cache (`1,285 tokens/s` on a single stream).
- **DSpark 5-Token Speculative Decoding in One Permanent `NPUGraph`**:
  - Executes a 3-stage MTP draft model (`K=5` tokens drafted in a single parallel forward pass) + 40-layer target verification (`T=6` tokens verified in parallel) inside one static 96-kernel `NPUGraph`, with zero host orchestration during decode.
- **Native Ascend C Megakernels & Inline MTE Collectives**:
  - **2–3 Kernels per Layer**: 38 standard/indexed layers run in **2 kernels/layer** (Fused Stage-0 mHC + MXFP8 Normal/Indexed Attention, and Fused Stage-0 mHC + Pure TP8 MXFP4 Mega-MoE FFN); 2 Engram layers run in **3 kernels/layer**.
  - **Zero Standalone HCCL Launches**: All 46 cross-rank reductions and all-gathers per step are fused directly inside compute kernels over HCCL Symmetric `UB_MEM` windows.
- **PD-Integrated with 512K Pre-Reserved KV Cache**:
  - Prefill and speculative decode share the same 8-card weights in place without weight movement.
  - Pre-reserves a full **512K (`524,288` tokens)** sliding-window + compressed latent KV cache at startup (`~1.57 GiB/card`, `~67.5 / 91.8 GiB` total HBM per card).
- **Single Root Entrypoint (`start.py`)**:
  - One command compiles all 11 native `.so` libraries on first launch, initializes the 8-card runtime, captures the speculative graph, and serves direct `netcat` (`nc`) streaming chat with per-turn **`TPOT` & `ITL`** telemetry.

---

## Speculative Decoding Specifications

| Dimension | Specification |
| :--- | :--- |
| **Speculative Paradigm** | Lossless Chain Speculative Decoding (100% bit-exact greedy equivalence to the target model) |
| **Draft / Verify Width** | **`K = 5` draft tokens / step** → **`T = 6` parallel target verification** (`1..6` tokens committed per step) |
| **Draft Execution Mode** | **Single-pass parallel drafting** over `[anchor, noise × 4]` + 5-step chained **Rank-`256` Markov Head** (`vocab_size = 129,280`) |
| **Draft Model (`DSpark`)** | **3 MTP layers** (`dim = 5120`, 4-stream mHC), conditioned on target hidden states tapped from **Layers `[37, 38, 39]`** |
| **Draft Attention & MoE** | Sliding-Window MLA (`window = 128`, `64` heads, MXFP8) + Pure TP8 MXFP4 MoE (**`128` routed experts, Top-`3` active + `1` shared**) |
| **Target Verifier (`T = 6`)** | **40 layers** (`32` Normal Sliding-Window MLA + `8` Top-`512` Indexed Latent MLA + `2` 4-gram Engram layers), **`384` routed experts (Top-`6` active + `1` shared)** |
| **Static `NPUGraph` Budget** | **96 native kernels / step** (`38` layers × `2` kernels + `2` Engram layers × `3` kernels + `3` draft stages × `2` kernels + `8` input/journal/tail/epilogue/seed kernels; **`0` external HCCL kernels**) |

---

## Benchmark Performance (8× Ascend 950DT, `BS=1`, `TP8`)

Measured on a single 8× Ascend 950DT node with a **6K (`6,144` tokens) prefilled prefix cache** and **1,000 continuously decoded tokens**:

| Metric (6K Prefix, 1,000 Decoded Tokens) | Measured Value |
| :--- | :--- |
| **End-to-End Decode TPOT** | **`0.778 ms / token`** (`~0.78 ms`, `777.95 ms` for 1,000 tokens, **`1,285 tok/s`**) |
| **Inter-Token Latency (`ITL`)** | **Avg `0.778 ms` · P50 `0.704 ms` · P95 `0.778 ms`** |
| **Speculative Step Latency (`NPUGraph`)** | **Step P50 `4.223 ms` · Step P95 `4.372 ms`** |
| **Draft Acceptance Rate** | **`96.4%`** (`4.82 / 5` draft tokens accepted; **`5.81` committed tokens / step** across 172 steps) |
| **HBM Footprint (with 512K KV Reserved)** | **`67.5 / 91.8 GiB` per card** (`1.57 GiB/card` pre-reserved for 512K KV cache) |

*(Note: Actual acceptance rate and amortized TPOT/ITL vary naturally with prompt domain and output entropy; typical open-ended prose/code dialogue sustains ~1ms-class single-stream latency.)*

---

## Requirements

- **Hardware**: 1× node with 8× Ascend 950DT (`dav-3510`) NPUs.
- **Software**:
  - Ascend CANN toolkit providing the `bisheng` Ascend C compiler and `libhccl.so` (e.g., `source /usr/local/Ascend/ascend-toolkit/set_env.sh` or a standard `vllm-ascend` container).
  - Python 3.10+ with `torch`, `torch_npu`, `tokenizers`, and `numpy`.

---

## Quick Start

### 1. Launch the 8-Card Engine

```bash
python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1
```

*(On the first run, `start.py` automatically invokes `csrc/build.sh` to compile all 11 native Ascend C shared libraries in parallel in ~15 seconds.)*

### 2. Chat via `netcat`

```bash
nc 127.0.0.1 18888
```

At the end of every response, live `TTFT`, `TPOT`, `ITL`, and speculative acceptance telemetry is displayed automatically:

```text
[TTFT: ... ms | Decode: ... tok / ... rounds in ... ms (... tok/s) | TPOT: 0.778 ms/tok | ITL: avg 0.778 ms, P50 0.704 ms, P95 ... ms (step P50 4.22 ms) | Accept: 96.4%]
```

---

## CLI Options & Interactive Commands

### CLI Options (`start.py`)

| Option | Default | Description |
| :--- | :--- | :--- |
| `-p`, `--port` | *(required)* | TCP listening port for `netcat` chat |
| `-m`, `--model` | *(required)* | Path to DeepSeek-V4.1 safetensors checkpoint directory |
| `--host` | `0.0.0.0` | Bind address |
| `--max-tokens` | `1024` | Default maximum generated tokens per turn |
| `--max-seq-len` | `524288` | Pre-reserved KV cache context window (`512K` tokens) |

### In-Chat Commands (`netcat`)

| Command | Description |
| :--- | :--- |
| `/reset` | Clear multi-turn conversation history |
| `/think` | Toggle `<think>` Chain-of-Thought reasoning mode on / off |
| `/max <N>` | Set maximum generated tokens per turn (`16..4096`) |
| `/quit` | Disconnect current `netcat` session (server stays warm for the next client) |

---

## Repository Structure

```text
tpot41/
├── start.py              # Single CLI entrypoint, 8-rank launcher & netcat streaming server
├── README.md             # Documentation (English)
├── README_zh.md          # Documentation (Simplified Chinese)
├── engine/
│   ├── backbone.py       # PD-integrated DeepSeek-V4.1 + DSpark + permanent NPUGraph
│   ├── checkpoint.py     # Zero-copy safetensors TP8 weight loader
│   ├── comm.py           # 8-rank HCCL UB_MEM MTE window domain & sharded embedding
│   ├── ops_attn.py       # Fused Stage-0 mHC + MXFP8 Normal / Indexed / Draft Attention
│   ├── ops_ffn.py        # Pure TP8 MXFP4 Target & Draft Mega-MoE FFN
│   └── ops_spec.py       # Fused Input Engram, mHC Engram, Draft Tail & Verifier Epilogue
└── csrc/                 # Native Ascend C (dav-3510) megakernels & parallel build.sh
```
