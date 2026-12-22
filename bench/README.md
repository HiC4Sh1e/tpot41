# TPOT41 的 MegaMLA 八卡对照实验

实现基于 `0a3430056ca5e9c3c9a88d3c5df6798c5f154543`。保留 BS=1、5 个草稿和 6 行验证。仅实验入口 `bench/megamla.py` 启用配对，`start.py` 仍用 TP8。更新代码后务必重新执行 `bash csrc/build.sh`，已有动态库不会自动按修改时间重建。

## 执行图

| 名称 | 启用分卡的主干层 |
|---|---|
| tp8 | 无 |
| l2 | 2，V1 双 8 头 |
| l2wide | 2，V2 原生 16 头 |
| c2 | 2、8、14 |
| late | 20、24、28、32、36 |
| pair | 以上 8 层，V1 双 8 头 |
| wide | 以上 8 层，V2 原生 16 头 |

每对相邻 rank 中，偶数卡持有两个 O 组并执行主路，奇数卡更新压缩缓存和索引。两端交换新增 KV 和最终位置。ReIndex 在奇数卡复用第 20 层候选。V1 依次执行两组 8 头的注意力和输出投影，V2 让 16 头共享一次 Gather 和窗口更新。奇数卡仍为后续复用层物化选中 KV。两版均按原 8 个分片的次序相加。每次切图前都恢复相同前缀。偶数卡不会持续更新 LI 的索引 K，因此运行中不能直接切回 TP8。

V2 保留一块 16 × 128 的 QK 结果。softmax 的每组 8 头分别写入 BF16 主值和残差。PV 用一块 32 × 128 的左矩阵乘以同一 KV 子块，结果以行、组、主值或残差、头、KV 子块的顺序存放。两组 O 权重、缩放和 sink 独立。第一组 O 投影期间预取下一组的权重。第二组 O-B 输出的前 2,560 列就绪后触发归约，随后计算剩余 2,560 列。该设计保留两个 O 组的顺序，重叠发生在列分段。实现见 [混合核](../csrc/megamla.h) 和 [分片算子](../csrc/attn_indexed.asc)。

## 本地检查

从项目根目录执行下列命令。单元测试使用 Python 3.10+、NumPy 和 PyTorch。结果分析只需 NumPy 和 Python 标准库。

```bash
python -m unittest discover -s bench -v
```

## 在八卡环境复测

在独立工作目录中将源码放到 `src/`。八卡机器和模型均须与 `run.sh` 的配置一致。请导出 TPOT_IMAGE 和 TPOT_MODEL_DIR 两个环境变量，分别指定镜像与本地权重目录。下列构建不映射设备。容器不持有权重，编译后由主机用户持有输出。

```bash
set -e
cp src/bench/{run,submit}.sh .
image="${TPOT_IMAGE:?set TPOT_IMAGE}"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD/src:/src" -w /src "$image" bash csrc/build.sh
```

使用普通账号核对 `/etc/npu-lock-rules.md` 和 `npu-lock status`。将获得授权的工号放入环境变量 `NPU_LOCK_ID`。占卡必须通过 `submit.sh` 提交，勿直接执行 `run.sh`。每次提交独立申请八卡并等待完成。容器沿用 特权模式和宿主网络，仅读挂载驱动、固件、源码及 1017 权重，唯一可写宿主挂载为本次任务输出。此处没有启动推理服务。只在允许此容器配置的节点执行。

```bash
set -e
: "${NPU_LOCK_ID:?Set the authorized employee ID}"
export NPU_LOCK_ID
unset RESUME MODES STEPS REPS
LENGTHS=6144,16384,65536 bash submit.sh
first=$(cat latest)
test "$(cat "$first.exit")" = 0
RESUME="$first" LENGTHS=131072 bash submit.sh
second=$(cat latest)
test "$(cat "$second.exit")" = 0
npu-lock status
python3 src/bench/analyze_megamla.py metrics.csv "$first/l2" "$first" "$second"
```

每次调度上限 900 秒，容器内 805 秒后停止测试。实测时间受存储和节点负载影响。若预算不足，应同时按预计耗时调整提交和容器超时。任务失败时先检查同名退出码、容器与排队状态。不要将其他模型、其他编译版本或来源不明的检查点用于恢复。64K 检查点保存 8 个 rank 的前 65,408 个新增 token 的状态，不含该请求最后 128 个 token。128K 用例会检查同目录下 L2 测试通过记录，校验前缀的 token 哈希，从该边界继续预填充。

## 计时与复核

- 默认先在 `l2/` 中运行中文短样本和 6K 重复序列，对比 tp8、l2、l2wide。固定输入或预测不一致会终止试验。L2 新版平均 TPOT 需优于旧版且至少 75% 的试验更快，通过后才捕获八层分卡图。该条件只决定是否扩展实验。相对纯 TP8 的性能仍单独报告。
- 默认八层配置为 tp8、pair、wide。固定模板下生成 A B C D 重复输入。长度含模板，另有 1,024 token 的系统快照。非恢复任务还包含一个中文短样本。
- 每种图先做固定输入对照，再预热 6 轮。默认 8 组，每组从相同长度起跑 128 轮，正反交替执行，实际产出由提交结果确定。TPOT 仅计算稳态解码，含结果包回传，不含预填、首 token、文本转换和网络。百分位衡量每轮结果包间隔。正的 `tpot_delta_pct` 表示变慢。
- 结果目录包含 `observations.jsonl`、八份 `trace-*.jsonl` 和每次试验的 `.npz`。分析器核对各卡的固定输入检查，复查 rank 0 所有轮的六个预测、游标、提交数、接受数、序列摘要和 1017 分词器的重复模式。统计区间按成对试验重采样，表示同一提示下的重复波动。
- 离线复查只需解压任务结果包并将目录传给分析器。不要使用 `python -O`。重算指标无需模型权重、检查点或 NPU。`vs_v1_pct` 和 `vs_v1_us_per_step` 分别表示相对同场 V1 的 TPOT 百分比变化及每轮微秒差值，负数为改善。

## V3 设备打点与本地 O 投影

在单独的源码树中给编译容器增加 `-e MEGAMLA_DEVICE_CLOCK=1`，再以同名环境变量运行。仅对 tp8、wide 做角色计时，结果存放在每卡的 ticks 文件。分析脚本取同一设备的起止计数差，对时钟与主机实测时长做交叉检查。不要将不同角色同时执行的阶段相加。

```bash
MEGAMLA_DEVICE_CLOCK=1 MODES=wide LENGTHS=6144,16384,65536 bash submit.sh
python3 src/bench/analyze_device.py "$(cat latest)"
```

使用未开启打点的独立构建测端到端性能。保留原始 TP8 和已经通过 L2 验证的 V2。两个新模式都在八张卡上各算本地 8 个头，仅有一次 O 投影。`resident` 让索引查询驻留 L0A。`rows` 在 C2 和重索引层按四卡组分摊验证行，交换 Top-512 索引。L20 仍在每张卡生成候选块。每个模式在图捕获时固定，整个请求始终使用对应算法。

```bash
export MEGAMLA_DEVICE_CLOCK=0 MODES=wide,resident,rows
unset RESUME STEPS REPS
LENGTHS=6144,16384,65536 bash submit.sh
first=$(cat latest)
test "$(cat "$first.exit")" = 0
RESUME="$first" LENGTHS=131072 bash submit.sh
second=$(cat latest)
test "$(cat "$second.exit")" = 0
python3 src/bench/analyze_megamla.py metrics.csv "$first" "$second"
python3 src/bench/compare_megamla.py comparisons.csv "$first" "$second"
```

比较表按成对耗时计算相对 TP8 和 V2 的差值，负值为加速。正序、反序与区间分别列出。此为性能试验。未实现跨卡故障恢复、动态回退，未验证完整 logits 或生成质量。

## 短序列候选和长上下文容量

`MODES=bracket,splitprobe` 允许测试 Top-512 直方图预探测。两者均为显式实验项。短输入上的初始测量没有支持替换纯 TP8。

完整保留 524288 个用户 token 还需预留 1024 个系统 token 和解码空间。先用 `bash csrc/build.sh` 重新编译，再在每个 HCCL rank 创建 `TPOTEngine(model_dir, max_seq_len=526336)`。该版本检查 MX8 索引元数据步长。使用默认 `generate_stream` 时显式设置 `max_new_tokens` 不超过 1000，避免触发输入截断。使用固定轮数的图回放时，最多预留 169 个六行验证轮。此容量用于 MX8 路径。

离线构建长前缀时可临时设置 `engine.cfg.bulk_prefix = True`，它扩大 128 行预填的打分分块，并在共享索引的层间复用同一批已经选出的压缩 KV。该选项增加工作区，默认关闭。建议在同一位置对照原始路径的窗口、压缩 KV、草稿状态和首 token。完整多批次入口见 [HybridInfer](https://github.com/HiC4Sh1e/HybridInfer)。
