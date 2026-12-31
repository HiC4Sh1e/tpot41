# TPOT41-A3 · k7p0dready

本仓库主线为 Ascend A3 原生 K7 八行融合版本，包含 PV 八卡本地缓冲、扩展描述符保护和 W13 有效行裁剪。W13 的独立端到端收益仍待复验。下方原项目的 950DT 数据来自另一套硬件与配置。

- [原生环境](A3_NATIVE.md) · [验证入口](verified.py) · [八卡执行](engine/a3_tp8.py) · [计算核](csrc/a3/target_mix.asc)
- A3 容器内加载 CANN 环境后运行 `bash csrc/a3/build.sh`。离线布局检查使用 `python -m unittest test_k7wide_layout`。
- 本版共享 A3 上的 AgentX 六请求正反序均值为 17.8503 ms/token，同轮 k7p0qix 为 19.3180 ms/token。配置为 DeepSeek-V4.1-Flash-1214、TP8、图模式、投机 7。该数据仅适用于本次回放。
- 回放需单独安装提供 TPOT41Backend 的 HybridInfer 和提供 align7、updates、opportunity 的 HybridRSI，挂载模型及匹配的缓存和参考数据。仓库不含权重、提示词、缓存、参考输出和编译产物。普通启动脚本不会自动启用 verified.py 中的扩展描述符。
- 在既有回放环境中，将仓库挂载到 /work，准备 ax1229 下的 ax0、ax1、ax3、ax5、ax2、ax6 JSON，根目录的 baseline07.jsonl、split_cal.json 和 k7cache。确认物理卡 8–15 空闲，使用以下命令。

```bash
cd /work
mkdir -p a3_runtime/results/k7cache
touch ready5
export RSI_CAL=split_cal.json RSI_ENTRY=verified.py RSI_CODER=current
export K7_RESULTS=. K7_OUTPUT=dready.jsonl K7_DEVICES=8,9,10,11,12,13,14,15 K7_ONLY=seed8
export TARGET_HC_TP8=1 TARGET_PV_TP8=1 TARGET_QK_TP8=1 SHARED_W2_TP8=1
bash split_launch.sh ax0
```

## 原项目说明

> 101 服务器的 Ascend A3 启动和验证见 [A3.md](A3.md)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

**面向单机八卡昇腾 Ascend 950DT（`dav-3510`）的 DeepSeek-V4.1 单流投机推理引擎 —— 单步 3 层 `DSpark` 草稿 + 40 层主干验证极限融合为 `5` 个原生大核（`0` 独立 HCCL 算子），支持 `bisheng` 与内置 `3rdparty/acc-a5` 双编译后端。**

| 场景 (Prefill / Decode) | 负载类型 | 编译后端 | TPOT (单流吞吐) | 纯图 P50 (Min) / 单步 P50 | 投机步长 (每步提交 `τ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 代码重构 | **`bisheng`** | **`0.605 ms`** (`1,654 tok/s`) | `3.475 ms` (`3.326 ms`) / `3.483 ms` | `K = 5` → `T = 6` (**`τ = 5.75`**, `95.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 代码重构 | **`acc-a5`** | **`0.623 ms`** (`1,606 tok/s`) | `3.585 ms` (`3.441 ms`) / `3.587 ms` | `K = 5` → `T = 6` (**`τ = 5.75`**, `95.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`bisheng`** | **`1.116 ms`** (`896 tok/s`) | `3.394 ms` (`round 3.393 ms`) | `K = 5` → `T = 6` (**`τ = 3.04`**) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`acc-a5`** | **`1.200 ms`** (`834 tok/s`) | `3.480 ms` (`round 3.477 ms`) | `K = 5` → `T = 6` (**`τ = 2.90`**) |

<p align="center">
  <img src="assets/showcase.gif" alt="TPOT41 实时吐词速度录屏演示" width="100%">
</p>

---

## 核心特性

- **常驻 `5`-Kernel `NPUGraph`（`0` 独立 HCCL 算子）**：将 40 层主干（`fused_target_40l.asc`）、3 层 `DSpark` 草稿（`fused_draft_layer.asc`）、跨首尾融合对（`fused_bookend_pairs.asc`）与日志/嵌入（`comm.asc`）融合为 5 个原生 Ascend C 大核，结合计算重叠 `1-RTT` `UB_MEM` 直通通信与对称 `288` 通道 Pure TP8 MX4Direct MoE。
- **双编译后端切换（`bisheng` / `3rdparty/acc-a5`）**：通过 `TPOT41_BACKEND=bisheng|acc-a5` 运行时切换，配套算子级最优编译配置（`csrc/acc_a5_profiles.json`）。
- **PD 一体与 `512K` 预留 KV Cache**：Prefill 与 Decode 原地共享权重，启动预留 `524,288` tokens KV Cache（单卡总显存 `68.9 / 91.8 GiB`）。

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
| `--max-seq-len` | `524288` | 启动预留 KV Cache 窗口（`512K`） |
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
└── csrc/                 # 原生 Ascend C 5-kernel 大核、build.sh 与 build_acc_a5.py
```
