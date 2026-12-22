<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="TPOT41" width="360">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

**面向单机八卡昇腾 Ascend 950DT（`dav-3510`）打造的 DeepSeek-V4.1 亚毫秒级（最快 `0.65 ms` TPOT）单流推理引擎 —— 单步 `92` 个原生算子（3 层草稿 + 40 层主干并行验证，`0` 独立 HCCL 算子）纯设备执行仅需 `3.81 ms`（最快 `3.67 ms`），单流实时吐词最高达 `1,531 tokens/s`。**

| 场景 (Prefill / Decode) | 负载类型 | TPOT (单流吞吐) | 纯图 P50 (Min) | 投机步长 (每步提交 `τ`) |
| :--- | :--- | :---: | :---: | :---: |
| **6K / 1K** (`6,144` / `1,000` tok) | 高接受率 / 低熵续写 | **`0.670 ms`** (`1,492 tok/s`) | **`3.808 ms`** (`3.667 ms`) | `K = 5` → `T = 6` (**`τ = 5.75`**) |
| **6K / 1K** (`6,144` / `1,000` tok) | 常规开放式生成 | **`1.193 ms`** (`838 tok/s`) | **`3.808 ms`** (`3.667 ms`) | `K = 5` → `T = 6` (**`τ = 3.33`**) |
| **16K / 1K** (`16,384` / `1,000` tok) | 高接受率 / 低熵续写 | **`0.653 ms`** (`1,531 tok/s`) | **`3.822 ms`** (`3.767 ms`) | `K = 5` → `T = 6` (**`τ = 5.88`**) |
| **16K / 1K** (`16,384` / `1,000` tok) | 常规开放式生成 | **`1.352 ms`** (`740 tok/s`) | **`3.822 ms`** (`3.767 ms`) | `K = 5` → `T = 6` (**`τ = 2.98`**) |

<p align="center">
  <img src="assets/showcase.gif" alt="TPOT41 实时吐词速度录屏演示" width="100%">
</p>

---

## 核心特性

- **亚毫秒级极致单流解码（最快 `0.653 ms` TPOT · 整步 `92` 核总执行仅 `3.81 ms`）**：
  - 专为压榨单机八卡（`TP8`、`BS=1`）硬件极限交互时延而构建，**全栈 100% 原生 Ascend C 实现（`0` Triton、`0` 独立 HCCL 通信算子）**。
  - 整步 `92` 个设备算子（3 层草稿 + 40 层主干验证 + 全部跨卡通信）纯设备执行 **`P50 = 3.808 ~ 3.822 ms`（最快 `3.667 ms`）**；在 16K 上下文下端到端 **`TPOT` 低至 `0.653 ms/token`（`1,531 tok/s`，`ITL P50 = 0.640 ms`）**，6K 上下文下 **`TPOT` 达 `0.670 ms/token`（`1,492 tok/s`，`ITL P50 = 0.643 ms`）**。
- **常驻 `92`-Kernel `NPUGraph` + 双缓冲异步流驱动的无损投机推理**：
  - 将 3 层 `DSpark` 草稿并行起草（`K=5`）、40 层目标主干并行验证（`T=6`）、设备端事务级 KV/3-gram 提交回滚以及动态草稿 KV 种子写入完整固化进单一常驻 `NPUGraph`，配合双槽位异步 D2H 预取流水线彻底消除步间 Host 调度与流式传输气泡。
- **PD 一体与 `512K` 全窗口预留 KV Cache**：
  - Prefill 与投机 Decode 原地共享同一份八卡权重，多轮切换零权重搬移。
  - 启动即按 **`512K`（`524,288` tokens）** 最大上下文窗口一次性预留完整滑动窗口与压缩 Latent KV Cache（单卡 KV 预留占 `1.57 GiB`，单卡总显存占用 `67.8 / 91.8 GiB`）。
- **极简拉起即用（唯一根目录入口 `start.py`）**：
  - 仅需执行根目录 `start.py` 并指定端口与权重路径，首次启动约 20 秒自动并行编译全部 11 个原生动态库，随后即可通过 `netcat`（`nc`）直连体验高速流式对话，**每轮结束自动输出 `TPOT`、`ITL` 与单步总耗时**。

---

## 核心架构与微架构优化设计

不同于依赖 Python/Triton 细粒度算子拼接与外部 HCCL 集合通信的常规推理框架，**TPOT41** 围绕 Ascend 950DT（`dav-3510`）的指令缓存容量、双 Die 存储拓扑、对称 HCCS 内存窗口与 MX 分形对齐约束进行了系统级软硬协同设计：

1. **受限于 `16 KiB` Sub-AIV 共享 ICache 的子层大核切分（每层 `2` 个 Megakernel）**：
   - 常规框架单步下发 600+ 个细粒度算子会陷入严重的派发与同步瓶颈；但若盲目将整层（Attention + MoE）塞进单一超大核，在 `__mix__(1, 2)` 模式下每个 MIX Tile 内的两个 Sub-AIV 共享 `32 KiB` L1 ICache（单 Sub-AIV 热循环预算仅 **`16 KiB`**），指令集越界会触发 `>3×` 的取指抖动悬崖。
   - 本仓库以硬件 ICache 容量为第一性边界，将每个主干层精确切分为 **① 融合 Stage-0 mHC + MXFP8 MLA 大核**（其中 Layer 14 将 Engram 边界直接融入 Indexed MLA Stage 0）与 **② 融合 Stage-1 mHC + Gate 优先解耦 Pure TP8 MXFP4 Mega-MoE 大核**（39 个层严格 `2` 核/层，仅 Layer 1 保留独立 Engram 边界核），使所有热路径 AIV 代码严格驻留在 `15 ~ 16 KiB` 甜点区内，并整步固化为单一 `92`-Kernel `NPUGraph`。
2. **零 HCCL 算子的核内计算重叠 `1-RTT` `UB_MEM` 直通通信**：
   - 解码图内 **`0` 独立通信算子**：全图每步所有跨卡 AllReduce / AllGather 均基于 HCCL 注册的对称 `UB_MEM` 窗口直接内联进计算大核尾部。
   - 将 `WO_B` 与 MoE `W2` 按输出维拆分为流水波次，使尾波 Cube 计算与 **`1-RTT`（单往返）BF16 线速远端拉取**深度重叠，并采用 `(rank + 1 + k) & 7` 环形错峰拉取消除 8 卡并发读取导致的 HCCS 接收端拥塞（Incast）。
3. **双 Die 物理拓扑与共享 `164 GB/s` Tile-BIU 端口亲和调度**：
   - 针对 950DT 双 Die 架构（`block 0..15` 属 Die 0、`16..31` 属 Die 1，跨 Die L2 一致性嗅探延迟高 `1.80×`）以及每个物理 MIX Tile（`1 AIC + 2 AIV`）共享单一 `164 GB/s` BIU/L2 端口的硬件特性：
   - 凡活跃线程束 `< 32` 的访存与通信阶段，统一按 **`1-AIV-per-tile`（仅激活 `sub == 0`）均匀散列至双 Die 全部 4 个 HBM 象限（`(blk & 7) != 7`）**，相比常规连续核号分配实测获得 **`1.98×` 有效访存带宽**；同时将多核归约收敛在 Die 内完成后再跨 Die 汇总。
4. **对称 `288` 通道零偏斜 Pure TP8 MoE（`0 B` 显存权重膨胀 + L1 局部零补齐）**：
   - 常规 EP8 或按 `256` 对齐切分的 TP8 MoE 会将路由专家中间维 `H = 2,304` 非对称拆分为 `7 × 256 + 1 × 512`，导致每个激活专家总有 1 张慢卡承担 **`2×` 计算与搬运负载**，在每层锁步归约处形成严重木桶等待。
   - 本仓库将全部 384 个路由专家与共享专家严格按 **`2,304 / 8 = 288` 通道/卡**均匀切分：`W13` 尾部的 `TN64` 半分形在相邻激活专家对间动态拼合为满载 `TN128` Tile；`W2` 权重在 HBM 中保持紧凑 `K = 288`（**`0 B` 额外显存读取**），仅在片上 L1 SRAM 内对 `[288:320)` 局部补零以满足 `MXFP8` Cube `K % 64 == 0` 硬件对齐，一举消除 **`97.6%` 的八卡负载偏斜**。
5. **跨算子 `128 MB` L2 驻留保护与无锁双缓冲投机状态机**：
   - 对单步仅流式读取一次的大体量投影权重（如步尾 `SeedDynamicMX8` 与 `IndexedAttn` 边界投影，每步超 `100 MB`）统一施加 `NOTALLOC_KEEP` 非分配缓存策略，防止冲刷 `128 MB` 片上 L2 Cache，确保跨步高频复用的 40 层滑动窗口 KV Ring（`5.1 MB`）、压缩 Latent Bank 与草稿状态在连续 `NPUGraph` 回放间常驻热 L2。
   - 配合设备端事务日志（`GraphJournal` + `VerifierEpilogue` 原地回滚未命中槽位）与 **2-Slot 异步 D2H 双缓冲预取流**，在完整预留 `512K` 上下文窗口的同时实现 Host 分词解码、TCP 流式发包与 NPU 下一轮图回放的 100% 并行隐藏。

---

## 投机推理规格（Speculative Decoding Specs）

| 规格维度 | 具体参数与实现机制 |
| :--- | :--- |
| **投机范式** | 单路链式无损投机解码（Lossless Chain Speculative Decoding，与目标模型贪心输出 100% 精确等价） |
| **起草长度 / 验证宽度** | 单步起草 **`K = 5` tokens** → 目标模型单步并行验证 **`T = 6` tokens**（每步提交 `1 ~ 6` tokens） |
| **草稿起草方式** | 输入 `[anchor, noise × 4]` **单次并行前向**通过 3 层 MTP + 零屏障 L1 常驻 **Rank-`256` 5 步链式 Markov Head**（词表 `129,280`） |
| **草稿模型（`DSpark`）** | **3 层 MTP**（`dim = 5120`，4 流 mHC 超连接），融合目标模型末三层 **`Layers [37, 38, 39]`** 隐藏态作为特征条件输入 |
| **草稿 Attention 与 MoE** | 滑动窗口 MLA（`window = 128`，`64` 头，MXFP8）+ Pure TP8 MXFP4 MoE（**`128` 路由专家激活 Top-`3` + `1` 共享专家**，`inter_dim = 2304`） |
| **目标验证模型（`T = 6`）** | **40 层**（`32` 层滑动窗口 MLA + `8` 层 Top-`512` 闪电索引压缩 MLA + `2` 层 4-gram Engram 注入），**`384` 路由专家激活 Top-`8` + `1` 共享专家（八卡对称 `288` 通道/卡）** |
| **常驻图单步算子规模** | **92 个原生设备 Kernel / 步**（`39` 层 × `2` 核 + `1` Engram 层 × `3` 核 + `3` 草稿层 × `2` 核 + `5` 个融合日志嵌入/输入/草稿尾/验证提交/种子核；**`0` 独立 HCCL 核**） |

---

## 性能实测（8× Ascend 950DT，`BS=1`，`TP8`）

为准确刻画投机推理系统的硬件执行效率与用户侧吐词速度，下表严格区分 **单步算子总执行时间（`T_step`）** 与 **单词折算输出时延（`TPOT` / `ITL`）**：

- **单步算子总执行时间（`T_step`，92-Kernel `NPUGraph` 单轮总耗时）**：八卡完成一整轮投机图回放（含 3 层 `DSpark` 起草 + 40 层 `DeepSeek-V4.1` 并行验证 + 全图核内 `1-RTT` MTE 跨卡通信 + 设备端状态提交/种子更新，共 `92` 个算子）的真实设备总执行耗时。该指标直接衡量算子与通信的硬核执行效率（纯设备 `P50 ≈ 3.81 ms`），基本不受生成文本熵值影响。
- **端到端单词输出时延（`TPOT` 与 `ITL`）**：连续解码总挂钟耗时除以实际生成的总 token 数（`TPOT = T_decode / N_tokens ≈ T_step / τ`，其中 `τ ∈ [1, 6]` 为每步平均提交的 token 数）。

### 1. 单步 `92` 核算子总执行时间（`T_step`）

| 预填充上下文长度（均完整预留 `512K` KV Cache） | 纯设备 `NPUGraph` 单步总耗时（`min / P50 / P95`） | 含异步 D2H 流式管线单步 `P50` | 单卡显存占用（含 `512K` KV） |
| :--- | :--- | :--- | :--- |
| **6K Prefix Cache（`6,144` tokens）** | **`3.667 ms` / `3.808 ms` / `3.865 ms`** | **`3.855 ms` ~ `3.981 ms`** | **`67.8 / 91.8 GiB`**（KV 占 `1.57 GiB`） |
| **16K Prefix Cache（`16,384` tokens）** | **`3.767 ms` / `3.822 ms` / `3.876 ms`** | **`3.840 ms` ~ `4.023 ms`** | **`67.8 / 91.8 GiB`**（KV 占 `1.57 GiB`） |

### 2. 连续生成 `1,000` Tokens 的端到端 `TPOT` 与 `ITL`

| 测试负载与预填充上下文（连续生成 `1,000` Tokens） | 单步总耗时 `P50`（`T_step`） | 草稿接受率（每步提交 `τ`） | 端到端 `TPOT`（单流吞吐） | 词间时延 `ITL`（`P50 / P95`） |
| :--- | :---: | :---: | :---: | :---: |
| **高接受率 / 低熵续写（`16K` Prefix）** | `3.822 ms` | `97.8%`（`5.88` tok/步） | **`0.653 ms/tok`（`1,531 tok/s`）** | **`0.640 ms` / `0.650 ms`** |
| **高接受率 / 低熵续写（`6K` Prefix）** | `3.808 ms` | `95.1%`（`5.75` tok/步） | **`0.670 ms/tok`（`1,492 tok/s`）** | **`0.643 ms` / `0.653 ms`** |
| **常规开放式生成（`6K` Prefix，技术长文与代码）** | `3.981 ms` | `46.7%`（`3.33` tok/步） | **`1.193 ms/tok`（`838 tok/s`）** | **`0.804 ms` / `3.908 ms`** |
| **常规开放式生成（`16K` Prefix，技术长文与代码）** | `4.023 ms` | `39.6%`（`2.98` tok/步） | **`1.352 ms/tok`（`740 tok/s`）** | **`1.010 ms` / `3.992 ms`** |

> **注：为何低熵组 `16K` 的折算 `TPOT`（`0.653 ms`）反而略低于 `6K`（`0.670 ms`）？** 从表 1 的纯硬件单步耗时 `T_step` 看，`6K` 确实更快（`3.808 ms < 3.822 ms`，由于 32 层为固定 `window=128` 滑窗 MLA、仅 8 层扫描压缩索引键，长度翻近 3 倍单步仅微增 `+0.4%`）；但在该低熵续写样本中，`16K` 上下文收敛后的草稿接受率比 `6K` 略高（`97.8%` / `5.88 tok/步` vs `95.1%` / `5.75 tok/步`，`+2.4%`），分母 `τ` 增幅大于 `T_step` 增幅，因此 `TPOT = T_step / τ` 折算略低。

---

## 环境依赖

- **硬件要求**：单机 8 张 Ascend 950DT（`dav-3510`）NPU。
- **软件要求**：
  - Ascend CANN 工具链（包含 `bisheng` Ascend C 编译器与 `libhccl.so`，例如已执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` 或在标准 `vllm-ascend` 容器内）。
  - Python 3.10+，已安装 `torch`、`torch_npu`、`tokenizers`、`numpy`。

---

## 快速上手

### 1. 拉起八卡推理服务

```bash
python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1
```

*（首次启动时，`start.py` 会自动调用 `csrc/build.sh` 并行编译全部 11 个原生 Ascend C 动态库，耗时约 20 秒。）*

### 2. 使用 `netcat` 直连对话

```bash
nc 127.0.0.1 18888
```

每轮回复结束会自动输出本轮的 `TTFT`、`TPOT`、`ITL`、单步算子总耗时 `step P50` 及投机接受率：

```text
[TTFT: 40.7 ms (16384 tok) | Decode: 1000 tok / 170 rounds in 653.26 ms (1531 tok/s) | TPOT: 0.653 ms/tok | ITL: avg 0.653 ms, P50 0.640 ms, P95 0.650 ms (step P50 3.84 ms) | Accept: 97.8%]
```

---

## 启动参数与交互指令

### 启动参数（`start.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `-p`, `--port` | *（必填）* | `netcat` 监听 TCP 端口 |
| `-m`, `--model` | *（必填）* | DeepSeek-V4.1 safetensors 权重目录路径 |
| `--host` | `0.0.0.0` | 监听绑定地址 |
| `--max-tokens` | `1024` | 单轮默认最大生成 token 数 |
| `--max-seq-len` | `524288` | 启动预留的最大 KV Cache 上下文窗口（默认 `512K`） |

### 对话交互指令（`netcat`）

| 指令 | 说明 |
| :--- | :--- |
| `/reset` | 清空当前多轮对话上下文 |
| `/think` | 切换 `<think>` 深度思考（CoT）模式开 / 关 |
| `/max <N>` | 动态调整单轮最大生成长度（`16..4096`） |
| `/quit` | 断开当前 `netcat` 连接（服务端保持常驻热态，随时接受下一次连接） |

---

## 目录结构

```text
tpot41/
├── start.py              # 唯一根目录 CLI 入口、八卡进程拉起与 netcat 流式服务
├── README.md             # 英文文档 (English)
├── README_zh.md          # 中文文档 (简体中文)
├── assets/
│   ├── logo.png          # 项目 Logo（GitHub 浅色主题透明底 2x Retina）
│   ├── logo_dark.png     # 项目 Logo（GitHub 深色主题透明底 2x Retina）
│   └── showcase.gif      # 1.0x 真实倍速 (50 fps) netcat 实时吐词录屏演示
├── engine/
│   ├── backbone.py       # PD 一体 DeepSeek-V4.1 主干 + DSpark 草稿模型 + 常驻 92-Kernel NPUGraph
│   ├── checkpoint.py     # 零拷贝 safetensors 八卡切分权重加载器
│   ├── comm.py           # 八卡 HCCL UB_MEM MTE 对称窗口通信域与分片词表嵌入
│   ├── ops_attn.py       # 融合 Stage-0 mHC + MXFP8 Normal / Indexed / Draft Attention
│   ├── ops_ffn.py        # 对称 288 通道零偏斜 Pure TP8 MXFP4 目标与草稿 Mega-MoE FFN
│   └── ops_spec.py       # 融合 Input Engram、mHC Engram、Draft Tail 与 Verifier Epilogue
└── csrc/                 # 原生 Ascend C (dav-3510) 融合算子源码与并行编译脚本 build.sh
```
