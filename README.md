<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

本分支 `release/hybridinfer-4op` 基于 [241bc55](https://github.com/HiC4Sh1e/tpot41/tree/241bc55346e30d94a2f7b1467bee33129d0c062d)，配套 [HybridInfer](https://github.com/HiC4Sh1e/HybridInfer/blob/main/docs/BACKENDS.md)。B1、T6、TP8、纯 bisheng 默认使用四核双图。含 1024 个系统位置的解码游标达到 132096 后开启[四层 Gather](csrc/candidate_keys.h)，达到 263168 后再开启[八路历史分片](csrc/index_cp8.h)。[配置、编译和回退](bench/INDEX-KEYS.md)。多批页池需独立使用 [release/hybridinfer-batch](https://github.com/HiC4Sh1e/tpot41/tree/release/hybridinfer-batch)，不能混载算子。

**面向单机八卡昇腾 Ascend 950DT（`dav-3510`）的 DeepSeek-V4.1 单流投机推理引擎 —— 单步 3 层 `DSpark` 草稿 + 40 层主干验证极限融合为 `4` 个原生大核（`0` 独立 HCCL 算子），支持 `bisheng` 与内置 `3rdparty/acc-a5` 双编译后端。**

| 场景 (Prefill / Decode) | 负载类型 | 编译后端 | TPOT (单流吞吐) | 纯图 P50 (Min) / 单步 P50 | 投机步长 (每步提交 `τ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 代码重构 | **`bisheng`** | **`0.574 ms`** (`1,742 tok/s`) | `3.280 ms` (`3.153 ms`) / `3.287 ms` | `K = 5` → `T = 6` (**`τ = 5.71`**, `94.4%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 代码重构 | **`acc-a5`** | **`0.567 ms`** (`1,763 tok/s`) | `3.281 ms` (`3.141 ms`) / `3.284 ms` | `K = 5` → `T = 6` (**`τ = 5.78`**, `95.6%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`bisheng`** | **`0.988 ms`** (`1,012 tok/s`) | `3.183 ms` (`3.058 ms`) / `3.191 ms` | `K = 5` → `T = 6` (**`τ = 3.24`**, `44.7%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`acc-a5`** | **`1.013 ms`** (`988 tok/s`) | `3.183 ms` (`3.056 ms`) / `3.187 ms` | `K = 5` → `T = 6` (**`τ = 3.15`**, `43.2%`) |

<p align="center">
  <img src="assets/showcase.gif" alt="TPOT41 实时吐词速度录屏演示" width="100%">
</p>

---

## 核心特性

- **常驻 `4`-Kernel `NPUGraph`（`0` 独立 HCCL 算子）**：将日志/嵌入与 3 层 `DSpark` 草稿链（`fused_draft_layer.asc`）、40 层主干（`fused_target_40l.asc`）、以及跨首尾融合对（`fused_bookend_pairs.asc`）融合为 4 个原生 Ascend C 大核，配合双图乒乓无拷贝输出、计算重叠 `1-RTT` `UB_MEM` 直通通信与对称 `288` 通道 Pure TP8 MX4Direct MoE。
- **双编译后端切换（`bisheng` / `3rdparty/acc-a5`）**：通过 `TPOT41_BACKEND=bisheng|acc-a5` 运行时切换，配套双后端算子级最优编译配置（`csrc/bisheng_profiles.json` 与 `csrc/acc_a5_profiles.json`）。
- **PD 一体与 `512K` 预留 KV Cache**：Prefill 与 Decode 原地共享权重，启动预留 `524,288` tokens KV Cache（单卡总显存 `68.8 / 91.8 GiB`）。

---

## 快速上手

- **环境要求**：单机 8× Ascend 950DT（`dav-3510`）、Ascend CANN（`bisheng`、`libhccl.so`）、Python 3.10+（`torch`、`torch_npu`、`tokenizers`、`numpy`）。

```bash
# 默认 bisheng 后端拉起服务
python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1

# 可选：切换内置 acc-a5 编译后端（git submodule）
git submodule update --init --recursive
python3 csrc/build_acc_a5.py --build-compiler -j 8
TPOT41_BACKEND=acc-a5 python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1

# netcat 直连流式对话
nc 127.0.0.1 18888
```

---

## 参数、环境变量与交互指令

| 参数 / 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `-p`, `--port` | *（必填）* | `netcat` 监听 TCP 端口 |
| `-m`, `--model` | *（必填）* | DeepSeek-V4.1 safetensors 权重目录 |
| `--host` | `0.0.0.0` | 监听绑定地址 |
| `--max-tokens` | `1024` | 单轮默认最大生成 token 数 |
| `--max-seq-len` | `526848` | 含系统前缀、512K 用户输入、1024 输出和保护余量 |
| `TPOT41_BACKEND` | `bisheng` | 编译后端：`bisheng` 或 `acc-a5` |
| `TPOT41_ACC_A5_OPS` | *（空）* | 可选逗号分隔算子名，按算子指定加载 `acc-a5` |

对话交互指令：`/reset`、`/think`、`/max <N>`、`/quit`。

---

## 目录结构

```text
tpot41/
├── start.py              # CLI 入口、八卡拉起与 netcat 流式服务
├── 3rdparty/acc-a5/      # 内置 Ascend A5 原生编译器后端（git submodule）
├── engine/               # 主干推理、权重加载、UB_MEM 通信与后端选择
└── csrc/                 # 原生 Ascend C 4-kernel 大核、build.sh 与 build_acc_a5.py
```
