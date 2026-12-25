<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

> 本实验分支已同步主干 `66e099a`。建议使用 `bash bench/start_five.sh` 显式启动五核图。裸启动在本次 6K 重复序列上未通过参考输出校验。长序列行分摊默认关闭，使用方法和实测范围见[分支说明](bench/HYBRID.md)。下表保留上游的原始测量口径。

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

本实验分支保留上游启动默认值。上表是上游的实测记录，复现五核配置需要显式启用融合开关。使用 `bash bench/start_five.sh --port 18888 --host 127.0.0.1 --model /path/to/DeepSeek-V4.1` 运行五核路径。在命令前设置 `TPOT41_FUSE_TARGET_ROWS=1` 可额外开启长序列索引分摊。切换版本后应重新执行 `bash csrc/build.sh`。详见[启动配置、边界和验证方式](bench/HYBRID.md)。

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
