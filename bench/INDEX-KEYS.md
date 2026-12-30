# 单请求四核双图的索引策略

适用范围为 [fa1531f](https://github.com/HiC4Sh1e/tpot41/tree/fa1531f46c27f85ece2b2785e25f43a91f1160d4) 之上的 `release/hybridinfer-4op`、DeepSeek-V4.1-Flash-1017、Ascend 950DT × 8、B1、T6、连续 KV 和纯 bisheng。旧版六行 CP8 见 [0fb8888](https://github.com/HiC4Sh1e/tpot41/tree/0fb8888bcad5bd294aeea3ba1a0138829cc4b93a)。多批页池请使用 `release/hybridinfer-batch`。

## 从干净检出构建

```bash
bash csrc/build.sh --backend bisheng
python3 -B -m unittest discover -s bench -p 'test_*.py'
python3 start.py --model /path/to/model --max-seq-len 526848
```

默认为四核双图、原生每卡两行、主干和草稿 L0 查表、FP32 mHC、`TPOT41_HC_SHARD=attn`。默认构建包含 keys 和 cp8 正式库。需要诊断库时在编译命令前加 `TPOT41_BUILD_KEYS=1 TPOT41_BUILD_CP8=1`。重编整套库，重启全部 rank。`tp41_candidate_abi` 必须匹配 301（Gather）、311（带历史分片），诊断库各加 1。旧库不可混用。移除旧版 `TPOT41_FUSE_TARGET_ROWS=1`，本版主干已有原生分工。

## 启动和回退

| 参数 | 默认 | 适用条件 |
|---|---|---|
| `TPOT41_INDEX_KEYS` | 兼容且容量可达时 `shared` | `off` 回到本地，`l24` 只试首层，`shared` 在 L24 打包一次，L24、L28、L32、L36 各自重选 |
| `TPOT41_INDEX_MIN_POS` | 自动模式 132096 | 含 1024 个系统位置，按每轮当前物理游标比较。允许长输出在中途切换 |
| `TPOT41_INDEX_HISTORY` | `off` | 手动 `l2/l8/l14/l20/c2/all`。c2 为 L2、8、14，all 再加 L20 |
| `TPOT41_HISTORY_MIN_POS` | 263168 | 仅在显式启用历史分片时生效 |
| `TPOT41_INDEX_PREFILL` | `0` | 独立预填实验。不会为其自动启用解码优化 |
| `TPOT41_DRAFT_REQUEST_RESET` | `auto` | 新 JE 路由就绪事件为 0/16，Attention 为 13/29。新库免逐请求快照恢复，`1` 强制恢复，`0` 强制跳过 |

`TPOT41_INDEX_KEYS=off TPOT41_INDEX_HISTORY=off` 是同分支本地对照。HybridInfer 的 `optimized=False` 也会关闭这些索引实验。未修改的主干对照需单独进程和独立源树，见 [HybridInfer 复测报告](https://github.com/HiC4Sh1e/HybridInfer/blob/main/benchmarks/DS41-MAIN29.md)。

## 候选工作区与预填

[候选键工作区](../engine/ops_fused.py)按 [ABI 301/311 的两行布局](../csrc/candidate_keys.h)申请。L20 每行最多保留 2048 块，64 条带每条至多补 7 块，共不超过 4544 块。设备布局取 4608 块，每块含 8 条 BF16[128] 记录。块表和六个绝对行号的掩码位于前 2 MiB，后接 9 MiB 的键区。每个正式目标图的工作区从 29 MiB 减至 11 MiB。诊断图保留原时钟和分数快照地址，关闭候选和历史分片时无需该工作区。两个交替输出槽共用同一目标对象。

[候选预填](../engine/candidate_prefill.py)保持显式开关。单请求 128 token 的预填块，物理宽度至少 65536 且按 8 对齐，在 L24、L28、L32、L36 复用 L20 选出的逻辑块。打分分块按候选数计算，32 个头、2048 块、每块 8 条记录时用 16 行，点积不超过 8388608 个元素。按原始宽度回填后再做因果掩码和 TopK。较大的临时键张量会影响预填峰值，不能把正式工作区的节省直接记作预填峰值下降。

同时使用候选预填和默认门槛的解码 Gather，需在所有 rank 启动前显式设置这三项。

```bash
export TPOT41_INDEX_PREFILL=1 TPOT41_INDEX_KEYS=shared TPOT41_INDEX_MIN_POS=132096
```

单独设置 `TPOT41_INDEX_PREFILL=1` 会退出自动解码配置。恢复默认时同时取消这三个变量并重启。精度和性能证据见 [HybridInfer 的候选键对照](https://github.com/HiC4Sh1e/HybridInfer/blob/main/benchmarks/DS41-KEYS30.md)。

## 设备证据

同一进程每档每组预热 1 次，正式请求 8 次，正反序交替。每次固定生成 1024 个 token，表内为 ms/token。组内增量以 Gather 版本为基准。6K、16K 两项均未进入算子路径。64K 试验降低了 Gather 门槛，历史分片从 128K 试起。

| 输入 | 本地 TPOT | Gather 版本 | 再加历史分片 | Gather 降幅与 95% 区间 | 分片增量降幅 |
|---:|---:|---:|---:|---:|---:|
| 6K | 0.49702 | 0.49612 | 0.49663 | 0.18% [0.18, 0.19] | -0.10% |
| 16K | 0.50144 | 0.50080 | 0.50101 | 0.13% [-0.10, 0.25] | -0.04% |
| 64K | 0.52092 | 0.51716 | 0.51815 | 0.72% [0.71, 0.73] | -0.19% |
| 128K | 0.54576 | 0.52964 | 0.53321 | 2.95% [2.94, 2.96] | -0.67% |
| 256K | 0.60347 | 0.56104 | 0.56334 | 7.03% [7.03, 7.03] | -0.41% |
| 512K | 0.71498 | 0.61455 | 0.61461 | 14.05% [14.04, 14.05] | -0.01% |

三组的重复序列逐 token 和逐轮接受轨迹相同。HybridRSI 以 TPOT 降幅 95% 配对区间下界超过 1%、P95 增幅至多 5%、命中率至少 95% 为筛选条件。仅 128K 起的 Gather 达标。历史分片保持可选，旧版 256K 自动分片策略已撤销。

## 内核边界


- **四层共享索引键**。L20 的每行保留 2047 个历史块和最新块。L24 只对本卡的两行取并集，按逻辑块号升序压紧，每个块 8 个 BF16[128] 的索引键。64 条分区各在头部补到 8 块对齐，上界 2 × 2048 + 64 × 7 = 4544 块，留 4608 块容量。保留两行各自的掩码和因果边界。L24、L28、L32、L36 分别用各自 IQ 和 gain 打分，选完逆映射到原位置。共享范围仅限本轮索引键、掩码及映射，不共享选出的 token、注意力结果或跨轮状态。
- **历史分片实验**。L2、L8、L14 以 2 为压缩比，L20 为 1。原生行对分组分别为 rank {0,3,6}、{1,4,7}、{2,5}。同组内按 128 个位置切片，32 条分区传输本地两行的 16 位有序码。每组重建两行全局可见域后使用主干选择和 picks 通信。最慢一组只有两个副本，节省的点积必须覆盖发送、等待和合并。每对 peer 维护独立的 ready/ack 序号，不能用会回滚的推理位置当序号。保留环境变量和库名中的 CP8 以兼容旧工具，当前切分是 3/3/2。
- **草稿跨请求状态**。JE 中 AIC 发布 Top-3 就绪和 AIV 等待改用 0/16，Attention 保留 13/29。带版本标记的新库走 auto 时免除每个请求恢复 FFN 工作区。显式 TPOT41_DRAFT_REQUEST_RESET=1 可恢复防御性快照。这里的输出测试不能证明所有输入上的数值等价。
- **精度风险**。遗漏最新块、错用另一行的掩码、将位置号截为 16 位、平分时改变顺序、首层指针被覆盖，均可能改变输出。逻辑 ID 仍为 int32，只有有序分数走 16 位传输。CPU 差分覆盖尾块、同分、边界和脏缓冲区。设备检验逐 token、逐包与八卡一致，单靠重复序列不能证明每层所有中间值完全一致。

[候选键实现](../csrc/candidate_keys.h) · [分片和交换](../csrc/index_cp8.h) · [分派与同步](../csrc/fused_target_40l.asc) · [启动逻辑](../engine/index_options.py)
