# TP8 四核双图上的索引键复用实验

基准为 TPOT41 241bc55，保留 JE 与 Draft 的合并、两个交替输出槽、主干与验证器的原始边界。实验只面向 DeepSeek-V4.1-Flash-1017、B1、T6、TP8 和 dav-3510。

## 使用

在原版四核运行环境中使用相同的权重和编译工具链。构建前保留干净的构建目录。运行下列命令会额外编译 keys、probe 和 rows 三个 40 层库。

```bash
TPOT41_BUILD_KEYS=1 bash csrc/build.sh --backend bisheng
python3 -B -m unittest discover -s bench -p 'test_*.py'
```

通过环境变量选择模式。所有进程采用相同配置，在捕获双图前设置，切换需重建引擎。

| 开关 | 默认值 | 作用 |
|---|---|---|
| TPOT41_DRAFT_REQUEST_RESET | auto | 仅四核 JE/MX4Direct 旧库开启逐请求快照，修复库跳过。1 强制快照，0 强制关闭 |
| TPOT41_INDEX_KEYS | off | off 为本地，l24 只改 L24，shared 复用到 L28、L32、L36 |
| TPOT41_INDEX_MIN_POS | 65536 | 按每次验证开始时的物理游标判断，包含 1024 系统前缀。仅控制 l24 与 shared |
| TPOT41_FUSE_TARGET_ROWS | 0 | 设为 1 使用二版行分摊，与以上两个候选模式互斥。物理位置至少 66560 时，在 L2、8、14、24、28、32、36 启用 |
| TPOT41_INDEX_PREFILL | 0 | 设为 1，在单请求 128 行预填的四个 C1 重选层尝试先取候选再恢复完整分数面 |

例如，保留原版四核启动参数，额外设置以下选项。132096 对应 128K 用户输入加 1024 系统位置。若请求从更短位置开始，超过阈值后可在同一次生成中触发。

```bash
export TPOT41_FUSE_TARGET_40L=1
export TPOT41_INDEX_KEYS=shared
export TPOT41_INDEX_MIN_POS=132096
export TPOT41_FUSE_TARGET_ROWS=0
export TPOT41_INDEX_PREFILL=0
```

主干实验要求启用 TPOT41_FUSE_TARGET_40L。对照测试另通过 HybridInfer 的 ds41_four_keys.py 在同一进程捕获多套图并显式切换。运行该脚本前将上述实验开关恢复为默认。诊断库只能由显式 candidate_clock 参数选择，不应用于请求性能测试。

## 首次请求和跨请求精度

四核原版在关闭 Gather 的情况下也可能受前一条请求影响。不同前序下同一中文问题的生成结果会变，重复序列即便输出相同，也可能出现不同的投机拒绝轮次。开启或关闭索引键共享与 `TPOT41_DRAFT_REQUEST_RESET` 相互独立，设置后按同一环境重建全部 rank 的引擎。

- 修复版在 `fused_draft_layer.asc` 中为路由发布保留独立核内事件 0/16。两个 AIV 子核等待逻辑事件 0。Gate 结果就绪后才读取专家、执行 W13 激活和 W2 归约。权重、KV 布局和 Gather 阈值均未改变。修改源码后按原构建选项重编 `libfused_draft_layer.so`，重启所有 rank 并重建双图。
- `auto` 在预热前查询本次装载的库。导出函数 `ag_je_draft_scratch_version()` 返回 1 时不再预存和恢复 FFN。旧库或未知版本保留原保护，在捕图后克隆 3×21 个暂存张量，每卡占用 7,321,632 字节，在首 token 之后原址恢复一次。两条路径都照常设置锚点、游标和尾行。
- 跨请求自比必须包含前序变化、短解码、独立进程和逐轮接受轨迹。修复草稿计算后，旧库与新库之间可能出现接受轨迹和自然语言输出变更。若必须回放原有序列，用同版本旧库和 `TPOT41_DRAFT_REQUEST_RESET=1`，在新库上强制快照无法模拟旧内核的读写顺序。
- HybridInfer 的 `benchmarks/ds41_cold_replay.py` 提供 `--kernel-probe`、`--kernel-pair` 和 `--kernel-audit`。正式验证分别启动 `confirm` 与 `matrix` 两个进程，前者启用 `--verify-state` 并覆盖全部六档。详见该工程的 `benchmarks/DS41-COLD-REPLAY.md`。

## 正确性与资源

- L20 仍执行完整打分、最新块保护、选择和掩码发布。L24 的 64 个向量核按连续条带对六行掩码求并集，按原块号升序压紧。在条带前端补齐到 8 个块，保留最后两个物理块之间的相对次序。补位永远没有有效掩码。
- 每个有效索引块包含 8 条 BF16[128] 的键，占 2048 B。每个条带用一字的高位保存逻辑块号，低六位保存掩码，避免按行逐项搬运。每轮重建候选，即使投机回退后游标重复也不复用上轮内容。
- 只改变打分的键、掩码与可见长度，保留每层自己的 Q、gain、Top-512 和原有 KV 读取。根据压紧块号反查原始逻辑 ID，然后交给原版合并与注意力计算。
- 每套候选目标额外分配 29 MiB 每卡。诊断另保留 8×6×527360 个 int32 分数及 64 路时间戳。图绑定私有工作区，当前不支持多个请求并发写同一块。
- 512K 用户输入加系统前缀、1024 枚输出、验证超前与安全余量时，实验容量选为 526848。元数据每行 66560 个 int32，编译期检查头部和块数。所有使用该布局的库必须一起重编。切勿直接沿用旧二进制。
- history_partition.py 给出可验证的八路精确归并。history_device.py 通过原生 run_index_score_cube 做打分，后续筛选、AllGather 与归并是独立的 PyTorch 设备实验，不在正式主干中。
- 回退时把三个实验路径均关闭，按本地配置重建双图。核对精度应覆盖位置、同分、回滚、草稿、整轮输出和有序 ID。仅看到最终输出相同不够。
