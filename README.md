<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

**面向单机八卡昇腾 Ascend 950DT（`dav-3510`）的 DeepSeek-V4.1 单流投机推理引擎 —— 单步 3 层 `DSpark` 草稿 + 40 层主干验证 + 首尾全词表/Engram 极限融合为 `2` 个常驻超级大核（`0` 独立 HCCL 算子），支持 `bisheng` 与内置 `3rdparty/acc-a5` 双编译后端。**

| 场景 (Prefill / Decode) | 负载类型 | 编译后端 | TPOT (单流吞吐) | 纯图 P50 (Min) | 投机步长 (每步提交 `τ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 代码重构 | **`acc-a5`** | **`0.455 ms`** (`2,197 tok/s`) | **`2.544 ms`** (`2.446 ms`) | `K = 5` → `T = 6` (**`τ = 5.65`**, `93.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 代码重构 | **`bisheng`** | **`0.464 ms`** (`2,155 tok/s`) | **`2.542 ms`** (`2.446 ms`) | `K = 5` → `T = 6` (**`τ = 5.65`**, `93.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`acc-a5`** | **`0.602 ms`** (`1,662 tok/s`) | **`2.497 ms`** (`2.422 ms`) | `K = 5` → `T = 6` (**`τ = 4.15`**, `63.1%`) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`bisheng`** | **`0.604 ms`** (`1,655 tok/s`) | **`2.513 ms`** (`2.436 ms`) | `K = 5` → `T = 6` (**`τ = 4.15`**, `63.1%`) |
| **128K / 1K** (`131,072` / `1,000` tok) | 常规开放式生成 | **`acc-a5`** | **`0.927 ms`** (`1,078 tok/s`) | **`2.558 ms`** (`2.480 ms`) | `K = 5` → `T = 6` (**`τ = 2.77`**, `35.4%`) |
| **128K / 1K** (`131,072` / `1,000` tok) | 常规开放式生成 | **`bisheng`** | **`0.934 ms`** (`1,071 tok/s`) | **`2.573 ms`** (`2.511 ms`) | `K = 5` → `T = 6` (**`τ = 2.77`**, `35.4%`) |

*(注：以上数据均在默认配置、单机 8× Ascend 950DT 锁频 `1650 MHz` 零降频、`GSM8K 30/30`、`acc-a5 == bisheng` 全场景 bit-exact 下实测；单卡显存占用 `69.21 GiB`，`16K` 开放生成纯图 P50 突破 `< 2.50 ms`（`2.497 ms`），`128K` 纯图 Min 达 `2.480 ms`。更多精度与性能预设见下方编译期开关章节。)*

<p align="center">
  <img src="assets/showcase.gif" alt="TPOT41 实时吐词速度录屏演示" width="100%">
</p>

---

## 核心特性

- **常驻 `2`-Kernel 超级大核 `NPUGraph`（`0` 独立 HCCL 算子）**：将单步投机推理压至 `SuperKernel A`（`super_draft_pair_a.asc`: Draft 3L + PairA）与 `SuperKernel B`（`super_target_pair_b.asc`: Target 40L + PairB）2 个原生 Ascend C 超级大核（保留 4-Kernel 参考路径），配合 `noinline, cold` 冷段外提 + 双核 `asc_icache_preload`（`.ascend.meta` TLV 7）。
- **极致片上直通 + 跨阶段子波重叠 + 长上下文零 Skew**：
  - 全链路打通 `L0C→UB`（含 NormalAttn 4-Stack HBM 均衡 `TN=64` 16-AIC 直出 `a_wob/sa_wob` + Zero-DB 64 KiB L1 与无分支 `VLOOPV2` S4B/S2 / IndexedAttn 8L `W_A` / Draft 3L）、`UB→L1`、2-Way L2-Bank 激活副本、Per-Token FP8 `544 B/tok` KV Cache（原生 `E4M3×E4M3` Cube，省 45% KV 显存）及 Hybrid Flat + Tail-ND2NZ 紧致 `K=288` MoE `W2`/`ShDown` 权重布局（零 GM 零填充，每步省 `108 MB` HBM 读取、每卡省 `1.18 GiB` 显存，严格 `0-ULP`）；
  - `Cut 2B` 子波重叠（Attn `WoB Wave-0` 未归一化半块直接提前启动线性 Split-K `MoE Gate + ShUp`，覆盖 40L Target + 3L Draft）；
  - 原生 MXFP4 `68 B/row` Indexer + 混合 `V1d (≤18K)` / `V2c (>18K..160K)` 对称 `S/8` 哨兵直推（每 AIV 私有 32B 自增槽消除竞态），彻底压平 128K 跨卡长尾 Skew；
  - 83 次 Sentinel AR 关键路径彻底解耦（覆盖 40L Target 与 3L Draft 1-hop `0xFFFF` Sentinel OCP MXFP8 直推，去本地多余 `DSB_DDR`、将 40L `19.2 MiB` `0xFFFF` 复位延后藏入 `MoE W13`、`expand_and_ss` 藏入 7 路远端 PUSH）。
- **双编译后端切换（`bisheng` / `3rdparty/acc-a5`）**：通过 `TPOT41_BACKEND=bisheng|acc-a5` 运行时切换，内置 9 子库模块化 `acc-a5` 原生编译器（`96/96` ELF `0 <unknown>`、`53/53 ctest PASS`、`0` `-Wall` 警告，CANN 全开源算子仓 + DeepInfer `155/155` 达标），结合过程间 `CALL_SUB` 管线摘要、负偏移 `[X29]` `LDP/STP` 配对、`PAT_ALL` 精确活跃性死 `VMOV` 消除与 256B VF 零膨胀压缩，在 `tpot41` `16K/128K` 端到端 TPOT 全面反超 `bisheng`（`16K open` P50 `-16.5 µs`、`128K open` P50 `-14.7 µs` / Min `-30.1 µs`）且严格 bit-exact。
- **编译期精度/性能可配 + 运行时自动对齐**：默认配置（`K=3` `0x20111320`）兼顾极速与 GSM8K `30/30` 满分，支持 `--strict-exact` 一键切回全精度 bit-exact 零损模式；`libmoe.so` 导出 `v41_build_config()` 由 `engine/` 启动自动读取对齐权重与 KV 格式。

---

## 编译期精度与性能开关（`csrc/v41_config.h`）

所有编译期开关集中定义于唯一真源头文件 `csrc/v41_config.h`，可通过 **编译命令行参数 > 环境变量 > 头文件默认值** 三种方式配置（`csrc/build.sh` 与 `csrc/build_acc_a5.py` 双后端完全统一）：

| 编译宏 | 默认值 | `--strict-exact` | DeepInfer 等效值 | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **`V41_STRICT_EXACT`** | `0` | `1` | `—` | 总预设宏：`1` 时锁定所有未覆写开关为严格零损值 |
| **`V41_MOE_AR_WIRE`** | **`2`** | `0` | `1` *(combine BF16)* | Target MoE 通信格式：`2` MXFP8 (`32 KiB`) / `1` BF16 (`60 KiB`) / `0` FP32 (`120 KiB`) |
| **`V41_DRAFT_MOE_AR_WIRE`** | **`2`** | `0` | `1` *(combine BF16)* | Draft 3L MoE 通信格式：`2` MXFP8 1-hop Sentinel PUSH (`32 KiB`) / `1` BF16 / `0` FP32 |
| **`V41_TARGET_MX4_K`** | **`3`** | `5` | `5` *(FP8×FP4)* | Target MoE 激活分解项数：`5` 无损 / `3` 默认 / `2` 单 fractal / `1` 原生 A4W4 |
| **`V41_LM_HEAD_PREC`** | **`1`** | `0` | `0` *(BF16)* | Target LM Head 精度：`1` MXFP8 (`85 MB/卡`) / `0` BF16 (`165 MB/卡`) |
| **`V41_KV_FP8`** | **`1`** | `0` | `1` *(FP8 `528B` / FP4 `288B`)* | Target KV Cache 与 Attention：`1` Per-Token FP8 (`544 B/tok`) / `0` BF16 (`1024 B/tok`) |
| **`V41_CUT2B_WOB_OVERLAP`** | **`1`** | `0` | `0` | `1` 开启 `Attn WoB Wave-0` 与 `MoE Gate+ShUp` 跨阶段重叠 / `0` 串行 |
| **`V41_CUT2A1_W2_DUAL`** | **`0`** | `0` | `0` | `1` 开启 `0-ULP` W2 双波列切分（需 `K>=3 && AR>=1`） / `0` 关闭 |

```bash
# 1. 默认编译（K=3 性能最优 0x20111320：AR=2, Draft_AR=2, K=3, LM=1, KV_FP8=1, CUT2B=1）
bash csrc/build.sh --backend bisheng
bash csrc/build.sh --backend acc-a5

# 2. 一键严格 bit-exact 零损编译（0x00000501：AR=0, K=5, LM=0, KV_FP8=0, CUT2B=0）
bash csrc/build.sh --backend bisheng --strict-exact
bash csrc/build.sh --backend acc-a5 --strict-exact

# 3. 极限性能档（K=1 原生 A4W4，16K 纯图 P50 2.527 ms / Min 2.438 ms，GSM8K 30/30）
bash csrc/build.sh --backend acc-a5 -DV41_TARGET_MX4_K=1

# 4. 环境变量方式（等价，CLI 优先级高于环境变量）
V41_STRICT_EXACT=1 bash csrc/build.sh --backend acc-a5
V41_TARGET_MX4_K=2 bash csrc/build.sh --backend bisheng
```

---

## 快速上手

- **环境要求**：单机 8× Ascend 950DT（`dav-3510`）、Ascend CANN（`bisheng`、`libhccl.so`）、Python 3.10+（`torch`、`torch_npu`、`tokenizers`、`numpy`）。

```bash
# 默认 bisheng 后端拉起服务
python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1

# 可选：切换内置 acc-a5 编译后端（git submodule，全场景反超 bisheng）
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
├── 3rdparty/acc-a5/      # 内置 Ascend A5 原生编译器后端（模块化 9 子库，git submodule）
├── engine/               # 主干推理、权重加载、UB_MEM 通信、build_config 自动对齐与后端选择
└── csrc/                 # 原生 Ascend C 2-kernel 超级大核 / 4-kernel 参考路径、v41_config.h、build.sh 与 build_acc_a5.py
```
