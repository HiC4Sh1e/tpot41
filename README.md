<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

**Single-stream (`BS=1`, `TP8`) speculative inference engine for DeepSeek-V4.1 on 8× Ascend 950DT (`dav-3510`) — executing a full 3-layer `DSpark` draft + 40-layer target verification step in `5` native megakernels (`0` HCCL kernels) with dual selectable compiler backends (`bisheng` & built-in `3rdparty/acc-a5`).**

| Scenario (Prefill / Decode) | Workload | Backend | TPOT (Throughput) | Pure Graph P50 (Min) / Step P50 | Speculative Step (`τ` tok/step) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K / 1K** (`16,384` / `1,000` tok) | Code Refactoring (High-Acceptance) | **`bisheng`** | **`0.606 ms`** (`1,650 tok/s`) | `3.483 ms` (`3.335 ms`) / `3.492 ms` | `K = 5` → `T = 6` (**`τ = 5.75`**, `95.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | Code Refactoring (High-Acceptance) | **`acc-a5`** | **`0.623 ms`** (`1,606 tok/s`) | `3.585 ms` (`3.441 ms`) / `3.587 ms` | `K = 5` → `T = 6` (**`τ = 5.75`**, `95.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | General Open-Ended Generation | **`bisheng`** | **`1.116 ms`** (`896 tok/s`) | `3.394 ms` (`round 3.393 ms`) | `K = 5` → `T = 6` (**`τ = 3.04`**) |
| **16K / 1K** (`16,384` / `1,000` tok) | General Open-Ended Generation | **`acc-a5`** | **`1.200 ms`** (`834 tok/s`) | `3.480 ms` (`round 3.477 ms`) | `K = 5` → `T = 6` (**`τ = 2.90`**) |

<p align="center">
  <img src="assets/showcase.gif" alt="TPOT41 Real-Time Token Streaming Showcase" width="100%">
</p>

---

## Highlights

- **5-Kernel Permanent `NPUGraph` (`0` HCCL Kernels)**: Fuses the 40-layer target (`fused_target_40l.asc`), 3-layer `DSpark` draft (`fused_draft_layer.asc`), cross-bookend pairs (`fused_bookend_pairs.asc`), and journal/embed (`comm.asc`) into 5 native Ascend C megakernels with compute-overlapped `1-RTT` `UB_MEM` collectives and symmetric-`288` Pure TP8 MX4Direct MoE.
- **Dual Compiler Backends (`bisheng` & `3rdparty/acc-a5`)**: Selectable at runtime via `TPOT41_BACKEND=bisheng|acc-a5` with per-operator optimal flag profiles (`csrc/acc_a5_profiles.json`).
- **PD-Integrated `512K` KV Cache**: Prefill and decode share weights in place with full `524,288`-token KV cache pre-reserved (`68.9 / 91.8 GiB` HBM per card).

---

## Quick Start

- **Requirements**: 8× Ascend 950DT (`dav-3510`), Ascend CANN (`bisheng`, `libhccl.so`), Python 3.10+ (`torch`, `torch_npu`, `tokenizers`, `numpy`).

```bash
# Default backend (bisheng)
python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1

# Optional: built-in acc-a5 compiler backend (git submodule)
git submodule update --init --recursive
python3 csrc/build_acc_a5.py --build-compiler -j 8
TPOT41_BACKEND=acc-a5 python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1

# Connect via netcat
nc 127.0.0.1 18888
```

---

## Options & In-Chat Commands

| Option / Env | Default | Description |
| :--- | :--- | :--- |
| `-p`, `--port` | *(required)* | TCP listening port for `netcat` chat |
| `-m`, `--model` | *(required)* | Path to DeepSeek-V4.1 safetensors checkpoint |
| `--host` | `0.0.0.0` | Bind address |
| `--max-tokens` | `1024` | Default max generated tokens per turn |
| `--max-seq-len` | `524288` | Pre-reserved KV cache window (`512K`) |
| `TPOT41_BACKEND` | `bisheng` | Compiler backend: `bisheng` or `acc-a5` |
| `TPOT41_ACC_A5_OPS` | *(empty)* | Optional comma-separated operators forced onto `acc-a5` |

In-chat commands: `/reset`, `/think`, `/max <N>`, `/quit`.

---

## Repository Structure

```text
tpot41/
├── start.py              # CLI entrypoint, 8-rank launcher & netcat server
├── 3rdparty/acc-a5/      # Native Ascend A5 compiler backend (git submodule)
├── engine/               # Backbone, checkpoint loader, UB_MEM comm & backend selector
└── csrc/                 # Native Ascend C 5-kernel megakernels, build.sh & build_acc_a5.py
```
