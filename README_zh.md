# TPOT41

[English](README.md) | [简体中文](README_zh.md)

**面向单机八卡昇腾 Ascend 950DT（`dav-3510`）打造的 DeepSeek-V4.1 极致低时延单流推理引擎 —— 实现 `1ms` 级别单流推理，TPOT 最快可达 `0.78 ms`（单流 `1,285 tok/s`）。**

---

## 核心特性

- **`1ms` 级极致解码时延（最快 `0.78 ms` TPOT）**：
  - 专为展示单机八卡（`TP8`、`BS=1`）硬件极限单流交互时延而设计。
  - 在 6K Prefix Cache 实测下实现 **`1ms` 级别单流推理：端到端 TPOT 最快达 `0.778 ms/token`（`~0.78 ms`），ITL P50 低至 `0.704 ms`（单流吞吐 `1,285 tokens/s`）**。
- **全静态 `NPUGraph` 驱动的 DSpark 5-Token 投机推理**：
  - 将 3 层 MTP 草稿模型（单次并行前向起草 `K=5` 个 token）与 40 层目标模型（`T=6` 并行验证 + 设备端无损提交/回滚）完整固化进单一常驻 96-Kernel `NPUGraph`，解码全程零 Host 调度介入。
- **原生 Ascend C Megakernel 融合与核内直通通信**：
  - **主干每层仅 2～3 个融合 Kernel**：38 个普通/索引主层严格 **2 Kernel/层**（Stage-0 mHC + MXFP8 Attention 大核、Stage-0 mHC + Pure TP8 MXFP4 Mega-MoE 大核），2 个 Engram 层仅 **3 Kernel/层**。
  - **`0` 独立通信算子**：每步 46 次跨卡归约/汇聚全部通过 HCCL 对称 `UB_MEM` 窗口内联进计算算子内部。
- **PD 一体与 `512K` 预留 KV Cache**：
  - Prefill 与投机 Decode 原地共享同一份八卡权重，轮次切换零权重搬移。
  - 启动即按 **`512K`（`524,288` tokens）** 最大上下文窗口一次性预留完整滑动窗口与压缩 Latent KV Cache（单卡 KV 预留仅占 `1.57 GiB`，单卡总显存占用 `67.5 / 91.8 GiB`）。
- **极简拉起即用（仅根目录 `start.py`）**：
  - 唯一根目录入口 `start.py`，给定监听端口与权重目录即可自动并行编译算子、初始化八卡并开启 `netcat`（`nc`）直连流式对话，**每次推理结束自动显示 `TPOT` 与 `ITL`**。

---

## 投机推理规格（Speculative Decoding Specs）

| 规格维度 | 具体参数与实现机制 |
| :--- | :--- |
| **投机范式** | 单路链式无损投机解码（Lossless Chain Speculative Decoding，与目标模型贪心输出 100% 精确等价） |
| **起草长度 / 验证宽度** | 单步起草 **`K = 5` tokens** → 目标模型单步并行验证 **`T = 6` tokens**（每步提交 `1 ~ 6` tokens） |
| **草稿起草方式** | 输入 `[anchor, noise × 4]` **单次并行前向**通过 3 层 MTP + **Rank-`256` 链式 Markov Head**（词表 `129,280`）一次产出 5 个候选 token |
| **草稿模型（`DSpark`）** | **3 层 MTP**（`dim = 5120`，4 流 mHC 超连接），融合目标模型末三层 **`Layers [37, 38, 39]`** 隐藏态作为特征条件输入 |
| **草稿 Attention 与 MoE** | 滑动窗口 MLA（`window = 128`，`64` 头，MXFP8）+ Pure TP8 MXFP4 MoE（**`128` 路由专家激活 Top-`3` + `1` 共享专家**，`inter_dim = 2304`） |
| **目标验证模型（`T = 6`）** | **40 层**（`32` 层滑动窗口 MLA + `8` 层 Top-`512` 闪电索引压缩 MLA + `2` 层 4-gram Engram 注入），**`384` 路由专家激活 Top-`6` + `1` 共享专家** |
| **常驻图单步算子规模** | **96 个原生设备 Kernel / 步**（`38` 层 × `2` 核 + `2` Engram 层 × `3` 核 + `3` 草稿层 × `2` 核 + `8` 个输入/日志/草稿尾/验证提交/种子核；**`0` 独立 HCCL 核**） |

---

## 性能实测（8× Ascend 950DT，`BS=1`，`TP8`）

单机 8× Ascend 950DT 真机实测，**6K（`6,144` tokens）Prefix Cache 预填充 + 连续解码生成 1,000 tokens**：

| 实测指标（6K 上下文 · 连续生成 1,000 Tokens） | 实测数据 |
| :--- | :--- |
| **端到端解码 TPOT** | **`0.778 ms / token`**（`~0.78 ms`，1,000 tokens 总耗时 `777.95 ms`，单流吞吐 **`1,285 tok/s`**） |
| **词间时延（`ITL`）** | **平均 `0.778 ms` · P50 `0.704 ms` · P95 `0.778 ms`** |
| **投机图单步时延（`NPUGraph` Step）** | **单步 P50 `4.223 ms` · 单步 P95 `4.372 ms`** |
| **草稿接受率（Draft Acceptance）** | **`96.4%`**（平均接受 `4.82 / 5` 个草稿词；172 步平均每步提交 **`5.81` tokens**） |
| **单卡显存占用（含 `512K` 预留 KV Cache）** | **`67.5 / 91.8 GiB`**（其中 `512K` 上下文 KV Cache 预留占 `1.57 GiB/卡`） |

*（注：实际投机接受率及折算 TPOT / ITL 会随输入领域与生成文本熵值自然波动，常规问答与代码生成均可稳定在 `1ms` 级别单流解码时延。）*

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

*（首次启动时，`start.py` 会自动调用 `csrc/build.sh` 并行编译全部 11 个原生 Ascend C 动态库，耗时约 15 秒。）*

### 2. 使用 `netcat` 直连对话

```bash
nc 127.0.0.1 18888
```

每轮回复结束会自动输出本轮的 `TTFT`、`TPOT`、`ITL` 及投机接受率：

```text
[TTFT: ... ms | Decode: ... tok / ... rounds in ... ms (... tok/s) | TPOT: 0.778 ms/tok | ITL: avg 0.778 ms, P50 0.704 ms, P95 ... ms (step P50 4.22 ms) | Accept: 96.4%]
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
├── engine/
│   ├── backbone.py       # PD 一体 DeepSeek-V4.1 主干 + DSpark 草稿模型 + 常驻 NPUGraph
│   ├── checkpoint.py     # 零拷贝 safetensors 八卡切分权重加载器
│   ├── comm.py           # 八卡 HCCL UB_MEM MTE 对称窗口通信域与分片词表嵌入
│   ├── ops_attn.py       # 融合 Stage-0 mHC + MXFP8 Normal / Indexed / Draft Attention
│   ├── ops_ffn.py        # Pure TP8 MXFP4 目标模型与草稿模型 Mega-MoE FFN
│   └── ops_spec.py       # 融合 Input Engram、mHC Engram、Draft Tail 与 Verifier Epilogue
└── csrc/                 # 原生 Ascend C (dav-3510) 融合算子源码与并行编译脚本 build.sh
```
