<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

**Sub-millisecond (`0.65 ms` TPOT) single-stream inference engine for DeepSeek-V4.1 on a single 8× Ascend 950DT (`dav-3510`) node — executing a full 3-layer draft + 40-layer target speculative step (`92` native kernels, `0` HCCL kernels) in `3.81 ms` (`3.67 ms` min) and streaming up to `1,531 tokens/s` on a single stream.**

| Scenario (Prefill / Decode) | Workload | TPOT (Throughput) | Pure Graph P50 (Min) | Speculative Step (`τ` tok/step) |
| :--- | :--- | :---: | :---: | :---: |
| **6K / 1K** (`6,144` / `1,000` tok) | High-Acceptance / Low-Entropy Continuation | **`0.670 ms`** (`1,492 tok/s`) | **`3.808 ms`** (`3.667 ms`) | `K = 5` → `T = 6` (**`τ = 5.75`**) |
| **6K / 1K** (`6,144` / `1,000` tok) | General Open-Ended Generation | **`1.193 ms`** (`838 tok/s`) | **`3.808 ms`** (`3.667 ms`) | `K = 5` → `T = 6` (**`τ = 3.33`**) |
| **16K / 1K** (`16,384` / `1,000` tok) | High-Acceptance / Low-Entropy Continuation | **`0.653 ms`** (`1,531 tok/s`) | **`3.822 ms`** (`3.767 ms`) | `K = 5` → `T = 6` (**`τ = 5.88`**) |
| **16K / 1K** (`16,384` / `1,000` tok) | General Open-Ended Generation | **`1.352 ms`** (`740 tok/s`) | **`3.822 ms`** (`3.767 ms`) | `K = 5` → `T = 6` (**`τ = 2.98`**) |

<p align="center">
  <img src="assets/showcase.gif" alt="TPOT41 Real-Time Token Streaming Showcase" width="100%">
</p>

---

## Key Highlights

- **Sub-Millisecond Single-Stream Decode (Down to `0.653 ms` TPOT · `3.81 ms` Full-Graph Step)**:
  - Purpose-built to push single-stream (`BS=1`, `TP8`) interactive decode latency to the silicon limit on 8× Ascend 950DT (`dav-3510`), with **100% native Ascend C (`0` Triton, `0` standalone HCCL kernels)**.
  - Executes an entire 3-layer draft + 40-layer target verification step (`92` device kernels) in **`3.808–3.822 ms` P50 (`3.667 ms` min)**, achieving **`0.653 ms/token` TPOT (`1,531 tok/s`, `0.640 ms` P50 ITL)** at 16K context and **`0.670 ms/token` TPOT (`1,492 tok/s`, `0.643 ms` P50 ITL)** at 6K context.
- **DSpark 5-Token Speculative Decoding in One Permanent `92`-Kernel `NPUGraph`**:
  - Captures the 3-stage MTP draft pass (`K=5` tokens drafted in parallel), 40-layer target verification (`T=6` tokens verified in parallel), transactional KV/3-gram rollback/commit, and dynamic draft KV seeding into one static `NPUGraph` driven by a 2-slot async D2H lookahead pipeline (`0 µs` host orchestration bubble between steps).
- **PD-Integrated with Full `512K` Pre-Reserved KV Cache**:
  - Prefill and speculative decode share the same 8-card weights in place with zero weight movement across turns.
  - Pre-reserves the complete **512K (`524,288` tokens)** sliding-window + compressed latent KV cache at startup (`1.57 GiB/card`, `67.8 / 91.8 GiB` total HBM per card).
- **Single Root Entrypoint (`start.py`)**:
  - One command compiles all 11 native `.so` libraries in parallel (~20s on first run), initializes the 8-card runtime, captures the speculative `NPUGraph`, and serves direct `netcat` (`nc`) streaming chat with per-turn **`TPOT`, `ITL`, and step-time** telemetry.

---

## Key Architectural & Microarchitectural Innovations

Unlike general-purpose serving stacks built on Python/Triton operator graphs and external HCCL collectives, **TPOT41** co-designs its execution model directly around Ascend 950DT's Cube/Vector tile hierarchy, L1 ICache/L2 cache capacity, and symmetric HCCS memory fabric:

1. **ICache-Bounded Sub-Layer Megakernel Decomposition (`2` Kernels/Layer)**:
   - Conventional frameworks launch 600+ fine-grained kernels per step (dispatch-bound), whereas naive full-layer monolithic megakernels overflow the MIX tile's `32 KiB` L1 Instruction Cache — specifically the **`16 KiB` per-sub-AIV shared ICache working-set cliff** under `__mix__(1, 2)` — triggering a `>3×` instruction-fetch stall.
   - TPOT41 cuts each decoder layer at the hardware-optimal boundary: **(1) Fused Stage-0 mHC + MXFP8 Normal/Indexed MLA** (with Layer-14 Engram fused directly into Indexed MLA Stage 0) and **(2) Fused Stage-1 Dual-BF16/AIV mHC + Gate-First Decoupled Pure TP8 MXFP4 Mega-MoE** (`2` kernels/layer across 39 layers, `3` on Layer 1), keeping every hot AIV loop strictly `< 15–16 KiB` inside a permanent `92`-kernel `NPUGraph`.
2. **Zero-HCCL Compute-Fused `1-RTT` `UB_MEM` Collectives**:
   - All cross-rank AllReduce and AllGather operations are fused directly inside the producer compute kernels over registered HCCL symmetric `UB_MEM` windows (`0` standalone collective launches).
   - Split-N `WO_B` and MoE `W2` compute waves overlap directly with **single-round-trip (`1-RTT`) BF16-wire remote pulls** scheduled in a ring-staggered `(rank + 1 + k) & 7` order that eliminates 8-way HCCS receiver incast.
3. **Dual-Die & Shared Tile-BIU Topology-Aware Scheduling**:
   - Ascend 950DT comprises two physical dies (`block 0..15` on Die 0, `16..31` on Die 1; `1.80×` cross-die L2 snoop latency), and each physical MIX tile (`1 AIC + 2 AIV`) shares a single `164 GB/s` BIU/L2 port.
   - Sub-32-lane DMA and MTE phases spread active workers **`1-AIV-per-tile` across all 4 HBM quadrants (`(blk & 7) != 7`)** — nearly doubling (`1.98×`) effective BIU bandwidth over packed threadblock prefixes — while performing intra-die reductions locally before cross-die merge.
4. **Symmetric-`288` Zero-Skew Pure TP8 MoE (`0 B` HBM Padding + L1-Only Fractal Alignment)**:
   - Standard EP8 or `256`-aligned TP8 sharding splits `inter_dim = 2,304` asymmetrically across 8 cards (`7 × 256 + 1 × 512`), forcing one straggler rank per active expert to execute `2×` work at every layer's lockstep barrier.
   - TPOT41 shards every routed and shared expert uniformly at **`2,304 / 8 = 288` channels/rank**: trailing `TN64` `W13` tiles are paired dynamically across active expert pairs into full `TN128` fractals, while `W2` weights stay compact (`K = 288`, `0 B` extra HBM traffic) and zero-pad `[288:320)` **strictly in L1 SRAM** to satisfy `MXFP8` Cube `K % 64 == 0` alignment — eliminating **`97.6%` of 8-rank lockstep skew**.
5. **Cross-Kernel `128 MB` L2 Residency Guard & Lock-Free Async Pipeline**:
   - Single-use large weight streams (`>100 MB/step` across `SeedDynamicMX8` and `IndexedAttn` boundary projections) use non-allocating `NOTALLOC_KEEP` cache hints so cross-step hot KV rings (`5.1 MB`), compressed latent banks, and draft states stay resident in the `128 MB` L2 cache across graph replays.
   - An on-device transactional journal (`GraphJournal` + `VerifierEpilogue`) handles speculative KV/Engram commit & rollback without host sync, while a **2-slot double-buffered async D2H stream** overlaps host BPE decoding and `netcat` socket I/O 100% behind the next `NPUGraph` replay.

---

## Speculative Decoding Specifications

| Dimension | Specification |
| :--- | :--- |
| **Speculative Paradigm** | Lossless Chain Speculative Decoding (100% greedy-equivalent to the target model) |
| **Draft / Verify Width** | **`K = 5` draft tokens / step** → **`T = 6` parallel target verification** (`1..6` tokens committed per step) |
| **Draft Execution Mode** | **Single-pass parallel drafting** over `[anchor, noise × 4]` + zero-rendezvous 5-step L1-resident **Rank-`256` Markov Head** (`vocab_size = 129,280`) |
| **Draft Model (`DSpark`)** | **3 MTP layers** (`dim = 5120`, 4-stream mHC), conditioned on target hidden states tapped from **Layers `[37, 38, 39]`** |
| **Draft Attention & MoE** | Sliding-Window MLA (`window = 128`, `64` heads, MXFP8) + Pure TP8 MXFP4 MoE (**`128` routed experts, Top-`3` active + `1` shared**) |
| **Target Verifier (`T = 6`)** | **40 layers** (`32` Normal Sliding-Window MLA + `8` Top-`512` Indexed Latent MLA + `2` 4-gram Engram layers), **`384` routed experts (Top-`8` active + `1` shared, uniform `288` channels/rank)** |
| **Static `NPUGraph` Budget** | **92 native kernels / step** (`39` layers × `2` kernels + `1` Engram layer × `3` kernels + `3` draft stages × `2` kernels + `5` fused journal+embed/input/tail/epilogue/seed kernels; **`0` external HCCL kernels**) |

---

## Benchmark Performance (8× Ascend 950DT, `BS=1`, `TP8`)

To evaluate speculative inference rigorously, **TPOT41** explicitly separates **Total Per-Step Operator Execution Time (`T_step`)** from **Amortized Per-Token Decode Latency (`TPOT`)**:

- **Total Per-Step Operator Execution Time (`T_step`)**: Wall time for all 8 NPUs to execute one complete `92`-kernel `NPUGraph` replay (`3`-layer `DSpark` draft + `40`-layer `DeepSeek-V4.1` target verification + all inline `1-RTT` MTE collectives + device commit/seed). `T_step` reflects pure hardware & kernel execution efficiency (`~3.81 ms` pure device P50) and remains nearly constant regardless of text entropy.
- **Amortized Per-Token Latency (`TPOT` & `ITL`)**: End-to-end decode wall time divided by total generated tokens (`TPOT = T_decode / N_tokens ≈ T_step / τ`, where `τ in [1, 6]` is the mean committed tokens per step).

### 1. Per-Step `92`-Kernel `NPUGraph` Operator Execution Time (`T_step`)

| Context Length (512K KV Cache Pre-Reserved) | Pure Device `NPUGraph` Step (`min / P50 / P95`) | Streaming End-to-End Step `P50` (incl. Async D2H) | HBM Footprint / Card |
| :--- | :--- | :--- | :--- |
| **6K Prefilled Prefix (`6,144` tokens)** | **`3.667 ms` / `3.808 ms` / `3.865 ms`** | **`3.855 ms` – `3.981 ms`** | **`67.8 / 91.8 GiB`** (`1.57 GiB` KV) |
| **16K Prefilled Prefix (`16,384` tokens)** | **`3.767 ms` / `3.822 ms` / `3.876 ms`** | **`3.840 ms` – `4.023 ms`** | **`67.8 / 91.8 GiB`** (`1.57 GiB` KV) |

### 2. End-to-End `TPOT` & `ITL` Across 1,000 Continuously Decoded Tokens

| Workload & Prefilled Context (`1,000` Decoded Tokens) | Step `P50` (`T_step`) | Draft Accept Rate (`τ` tok/step) | End-to-End `TPOT` (Throughput) | Inter-Token Latency `ITL` (`P50 / P95`) |
| :--- | :---: | :---: | :---: | :---: |
| **High-Acceptance / Low-Entropy Continuation (`16K` Prefix)** | `3.822 ms` | `97.8%` (`5.88`) | **`0.653 ms/tok` (`1,531 tok/s`)** | **`0.640 ms` / `0.650 ms`** |
| **High-Acceptance / Low-Entropy Continuation (`6K` Prefix)** | `3.808 ms` | `95.1%` (`5.75`) | **`0.670 ms/tok` (`1,492 tok/s`)** | **`0.643 ms` / `0.653 ms`** |
| **General Open-Ended Generation (`6K` Prefix, Technical Prose & Code)** | `3.981 ms` | `46.7%` (`3.33`) | **`1.193 ms/tok` (`838 tok/s`)** | **`0.804 ms` / `3.908 ms`** |
| **General Open-Ended Generation (`16K` Prefix, Technical Prose & Code)** | `4.023 ms` | `39.6%` (`2.98`) | **`1.352 ms/tok` (`740 tok/s`)** | **`1.010 ms` / `3.992 ms`** |

> **Why is `16K` slightly faster than `6K` in the low-entropy row (`0.653 ms` vs. `0.670 ms`)?** On pure hardware step time (`T_step`, Table 1), `6K` is indeed slightly faster (`3.808 ms` vs. `3.822 ms`, `+0.4%`), as 32 of 40 layers use fixed `window=128` sliding-window MLA and only 8 layers scan compressed lightning-index keys. In the `16K` structured continuation test, however, the longer context converged to a slightly higher draft acceptance (`97.8%` / `5.88 tok/step` vs. `95.1%` / `5.75 tok/step`, `+2.4%`), so `TPOT = T_step / τ` amortizes slightly lower.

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

*(On the first run, `start.py` automatically invokes `csrc/build.sh` to compile all 11 native Ascend C shared libraries in parallel in ~20 seconds.)*

### 2. Chat via `netcat`

```bash
nc 127.0.0.1 18888
```

At the end of every response, live `TTFT`, `TPOT`, `ITL`, per-step `NPUGraph` `P50`, and speculative acceptance telemetry is displayed automatically:

```text
[TTFT: 40.7 ms (16384 tok) | Decode: 1000 tok / 170 rounds in 653.26 ms (1531 tok/s) | TPOT: 0.653 ms/tok | ITL: avg 0.653 ms, P50 0.640 ms, P95 0.650 ms (step P50 3.84 ms) | Accept: 97.8%]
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
├── assets/
│   ├── logo.png          # Project logo (GitHub Light Mode, transparent 2x Retina)
│   ├── logo_dark.png     # Project logo (GitHub Dark Mode, transparent 2x Retina)
│   └── showcase.gif      # 1.0x real-time (50 fps) netcat token-streaming capture
├── engine/
│   ├── backbone.py       # PD-integrated DeepSeek-V4.1 + DSpark + permanent 92-kernel NPUGraph
│   ├── checkpoint.py     # Zero-copy safetensors TP8 weight loader
│   ├── comm.py           # 8-rank HCCL UB_MEM MTE window domain & sharded embedding
│   ├── ops_attn.py       # Fused Stage-0 mHC + MXFP8 Normal / Indexed / Draft Attention
│   ├── ops_ffn.py        # Symmetric-288 zero-skew Pure TP8 MXFP4 Target & Draft Mega-MoE FFN
│   └── ops_spec.py       # Fused Input Engram, mHC Engram, Draft Tail & Verifier Epilogue
└── csrc/                 # Native Ascend C (dav-3510) megakernels & parallel build.sh
```
