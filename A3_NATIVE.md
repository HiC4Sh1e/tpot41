# 101 服务器上直接运行 TPOT41

基于上游 66e099a，使用 101 上的 Ascend910 A3、CANN 9.1、torch_npu 和 DeepSeek-V4.1-Flash-1214。运行目录为 /work。此入口只使用容器内的编译器和 Python 环境，不请求推理服务。保留上游 950DT 入口。

    ./run_native_a3.sh --self-test
    ./run_native_a3.sh --prompt '1+1=' --tokens 8
    ./run_native_a3.sh --prompt '1+1=' --tokens 8 --dspark
    python3 csrc/a3/compare.py --prompt '1+1=' --tokens 8

首次运行会在本机已有的 Docker 镜像中编译 dav-2201 算子。默认复用 tpot41-a3-dev。A3_DEVICE、A3_MODEL 仅在新建容器时生效，切换卡或权重时请同时指定新的 A3_CONTAINER 名称。权重只读挂载至 /model。默认 4 GiB 仅为稠密权重缓存预算，--cache-gib 0 可禁用这部分缓存。模型头、KV、临时张量和运行时另占显存。先检查卡上可用显存。

## 运行范围

* 默认单卡、单序列、贪心文本续写，自动加 BOS，输入和输出合计最多 512 token。此长度内压缩 KV 无需启动长上下文索引筛选。末尾不足六个验证位置时自动逐 token 解码。
* engine/a3_stream.py 复用上游 Checkpoint、Attention、Engram 和 HC。主机映射权重，按路由展开 MXFP4 专家，在 A3 上用 BF16 矩阵乘完成 40 层主干。Engram 表在主机查找。
* --dspark 使用第 37、38、39 层输入构造最近 128 个位置的草稿上下文，三层 MTP 和 Markov 头产生五个候选。目标模型一次验证六行。csrc/a3/port.py 从上游 spec.asc 提取和转换 Engram 哈希、提交判定、发布与缓存日志算子。提交前恢复被拒绝位置的环形缓存、压缩 KV、残余行和哈希历史。
* --self-test 覆盖 36 组提交边界、14 组跨窗口日志恢复、Engram 历史、Markov 头 CPU 对照和 MXFP4 解包。compare.py 独立启动两种模式，逐个对比生成 ID。两条路径共享主干，这项测试不能单独证明与 A5 数值等价。

## 性能口径

decode ms/token 从首个输出后计时，含主机调度、权重搬运与日志，不含预填充和初始化。peak allocated GiB 来自 torch.npu.max_memory_allocated。算子测试中的 graph us 是单个组件的图回放耗时，不能作为整模型 TPOT。

默认单卡路径的主要成本包括每步展开并搬运大量专家权重、逐专家调度和同步。上游五个融合大核依赖 dav-3510 指令和跨卡通信。此版本未实现 A3 上的八卡常驻压缩权重、融合 MoE、片间通信与整步图回放，也未支持 16K/1K 性能用例。不能据此估算 A3 性能上限。

## 101 优化入口

    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --prompt '1+1=' --tokens 16 --profile
    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --dspark --prompt '1+1=' --tokens 16 --profile
    ./run_native_a3.sh --resident-test
    ./run_native_a3.sh --cache-gib 24 --packed-threads 24 --hc-graph --prompt '1+1=' --tokens 8 --profile

前三条命令自动选用 tpot41-a3-16，首次创建时映射 0 至 15 卡。逐条运行，每个进程独立加载，进程退出后需等待驱动释放资源。--resident-test 一次加载后顺序做多组输出对照。--cache-gib 仅限制稠密缓存。实测含草稿模型时各卡 PyTorch 峰值分配约 27 至 43 GiB，另需预留运行时空间。--decode-graph 仅用于常驻贪心路径，至少设置 24 GiB 稠密缓存，单独报告首个输出后建图的秒数，计时不含这段时间。

* 常驻模式按层分配 40 × 384 个路由专家，层 i 的专家放在 (i+1)%16 卡。每组 32 个 MXFP4 值用两倍的整数和减半的 BF16 比例表示，主干路由权重约 538 GiB。A3 使用 W8A16 矩阵乘。稠密计算和共享专家集中在 0 卡，主机读取路由 ID，跨卡传小张量。单请求仍按层串行执行，未实现 TP16。逐层图覆盖注意力、HC、路由和共享专家。Engram 查表及动态专家选择仍在图外。
* 最后一条命令适用于单卡。短输入的路由专家由支持 BF16 的 Arm CPU 按压缩权重直接计算，超过 6 行回退到原路径。--hc-graph 缓存 1、5、6 行的 HC 准备阶段。不同归约顺序可能改变接近并列的候选，已观察到部分未采纳草稿不同。生成结果一致的范围限于已测样例。
* --profile 使用主机时间，含等待和同步，子项可能嵌套。可用 python3 csrc/a3/profile_summary.py 日志文件 汇总。逐层图内部没有细分计时，日志中缺项不能当作零耗时。

### 短样本数据

同一算术提示 8 个输出（首个之后计 7 个），单卡默认 2036.881 ms/token，开启压缩投影后 1217.045，再扩大稠密缓存至 24 GiB 后 626.662，再开启 HC 图后 396.155。默认每个解码 token 展开搬运 16200 MiB 路由权重，MoE 约 1455 ms，其中解包约 663 ms，拷贝含同步约 533 ms。单卡 K=5 从 3652.014 降至 1150.767 ms/token。英文首都提示 12 个输出，单卡优化后 399.267 ms/token。

16 卡常驻对照，同一进程先加载约 32 秒（含 MTP）。算术 16 个输出，HC 图 523.389 ms/token，逐层图 229.139 ms/token（另建图 1.686 秒），K=5 为 278.653 ms/token（6 步产出 15 个后续 token）。三条路径输出 ID 全部相同。英文 12 个输出，逐层图 219.357 ms/token。多卡冷启动和运行有波动，另一次独立 HC 图算术为 396.769 ms/token。

上游 README 的 A5 结果为 8 卡 950DT、16K 输入和 1K 输出，开放式生成每步 3.394 ms，平均每步 3.04 token，代码样例每步 5.75 token。A3 仍有逐层主机同步、逐专家投影、卡间往返和逐算子调度，也未运行同一长上下文负载。不能将这些短样本与上游数字直接相除得出硬件差距。

进一步在每张卡复用单行路由激活、截断和量化图，动态权重矩阵乘仍逐专家执行。首次激活图建图计入解码时间。算术逐层图 220.343 ms/token，英文逐层图 184.067 ms/token，算术 K=5 为 235.467 ms/token，算术关闭逐层图为 502.777 ms/token。该轮生成断言通过，退出时部分激活图在错误设备上下文释放，后续增加按卡同步和显式释放。性能复测见 final16b 日志。以上为单次结果，不代表稳定分位数。启动时如果驱动长时间等待 0 卡子进程，检查本任务上次进程是否已退出和设备是否释放。

修复释放逻辑后的 final16b 对照中，常驻准备阶段 70.19 秒，首次预填充到首输出 5.80 秒，逐层建图 0.69 秒。算术逐层图 206.351 ms/token，英文逐层图 177.485 ms/token，算术 K=5 为 211.074 ms/token，算术关闭逐层图 565.293 ms/token。两组前缀及三种算术输出 ID 对照通过。两次启动在设备子进程初始化阶段等待过久，经重启专用容器后恢复，未重置设备。

## 16 卡设备端专家选择与 HC 优化

    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --prompt '1+1=' --tokens 16
    ./run_native_a3.sh --resident-test
    docker exec -w /work tpot41-a3-16 bash -lc 'PYTHONPATH=. python -u csrc/a3/check_tp.py'

三条命令分别运行贪心生成、同进程回归和独立单层测试，依次执行。新开关只用于单序列贪心逐层图。去掉 --expert-graph 可恢复原逐层图。K=5 仍使用原有多行验证路径。

常驻模式按整层分配专家。每卡复用一张图，依照设备上的 top-6 ID 从本层地址表收集权重及缩放系数，执行 12 个 W8A16 投影和中间激活，回到 0 卡按顺序用 FP32 累加并完成残差。HC 的 4×4 矩阵在 softmax 后用一个 AIV 核完成 20 轮 Sinkhorn。该实现消除了贪心解码逐层读回专家编号，但每层仍有约 215 MiB 本地权重收集、卡间传输和多次图提交。

单层测试固定第 15 层的六个专家，按 32 元素为组切分中间维度，每卡图由单进程提交，回到 0 卡求和。TP1、TP8、TP16 分别耗时 888.4、1799.2、3814.8 微秒。后两者与单卡余弦相似度均超过 0.99999。这个实现的提交与汇总开销抵消了切分收益，未启用为默认路径。这项实验没有使用 HCCL，也不能代表完整模型的并行性能。

同一次加载 DeepSeek-V4.1-Flash-1214 的回归，排除首 token，单位为 ms/token。算术 16 个输出从 222.316 降至 134.883、135.526，英文 12 个输出从 187.536 降至 139.031、137.988。每轮 28 个输出 ID 均与原逐层图一致。4 组随机专家测试逐值一致，6 组 Sinkhorn 测试通过容差检查。基线先跑一次，新路径跑两次，短样本均值只用于定位优化收益。尚未验证长上下文或与 A5 的逐 token 一致性。

## MX 量化、共享专家并行与精度选择（取代上节开关说明）

    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --prompt '中国的首都是' --tokens 32
    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --dspark --fast-draft --prompt '1+1=' --tokens 16

第一条保留原始 Sinkhorn。加 --approx-sinkhorn 可启用旧版融合核，其 FP32 归约和除法舍入可能改变路由及输出。中文样例中近似路径第 10 个 ID 为 33951，原逐层图为 5149。重复运行近似路径得到同样序列，仅恢复原始 Sinkhorn 即对齐全部 32 个 ID。短英文和算术的通过不能保证其他提示一致。第二条在 K=5 上启用 MX 核并为五行和六行激活复用图，仍然逐个执行路由专家投影。删除 --fast-draft 可回退。

新核仅针对有限 BF16、每 32 个元素一组的 MX E4M3 往返量化。初始化时在当前 A3 软件栈上校准 32640 个非负有限 BF16 峰值的缩放阈值，按指数去重舍入表，各设备复用一份。FP4 压缩缓存不变。共享专家单独建图，在路由分支提交后运行，按原顺序累加。六专家本地收集从 16 KiB 分块改为 48 KiB，独立测试从 369.6 降至 351.4 微秒，双缓冲试验为 520.7 微秒，未采用。每层约 215 MiB 的收集仍存在。

同进程消融测试使用旧版近似 Sinkhorn，依次列出算术和英文的 ms/token。3029baa 为 134.771、133.135，仅主干替换 MX 为 118.409、117.382，再加专家 MX、搬运与并行调整为 113.113、115.197。恢复原始 Sinkhorn 后为 143.189、140.548。以上均不含首 token 和建图，512 个位置以内的短样例无法代表上游长上下文性能。

重编译后同进程回归（finalmx），默认保留原始 Sinkhorn。原逐层图对比 --expert-graph，算术 226.568 → 140.249 / 140.290，英文 185.481 → 140.456 / 144.481，中文 179.318 → 138.937 ms/token。三组共 60 个不同输出位置逐 ID 对齐，前两组额外复测一次。对照均为同机同权重的 A3 实现。回归同时覆盖 32640 组有限 BF16 峰值、4 组随机专家及 6 组近似 Sinkhorn 容差测试。

## A3 原生 MoE 融合（单 token 贪心解码）

    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --fused-moe --prompt '中国的首都是' --tokens 32

移除 --fused-moe 即可比较原专家图。默认保留原始 Sinkhorn。该选项不改变预填充和 DSpark。

- 参考 A5 csrc/moe.asc 的共享专家及 mega_gated_quant_256 路径，A3 在单个 AIV 核内完成限幅、SiLU、上下投影结果相乘、可选路由权重、BF16 舍入和 32 元素 MX8 往返量化。共享分支使用 36 个块，六路分支各 8 个块。针对 Flash 的有限 BF16 输入和有界路由系数，用当前设备的 FP32 SiLU 建表。正负各 6144 项，绝对值低于 2^-40 的贡献在 MX8 下归零，大于等于 256 时按饱和端处理。
- 将 HC 混合矩阵乘提前到共享专家图。moe_end 使用 40 个块按列划分，依序累加共享及六路专家输出，保留中间 BF16 舍入，随后完成四路 post 缩放、残差相加和输出转换。
- A3 的 W8A16 投影、动态权重收集、卡间拷贝仍然独立。未移植 A5 的寄存器级 SIMD VF、Split-K 投影尾部融合或跨层常驻核。
- 使用 ./run_native_a3.sh --resident-test 做同一进程的真实权重对照。在已编译的容器 /work 下用 PYTHONPATH=. python -u csrc/a3/check_fused.py 检查算子。每张微测图重复 32 次相同公式，预热 30 次，计时 500 次回放并折算为单次耗时，包含摊销后的图开销。

同进程 finalfuse 回归使用 DeepSeek-V4.1-Flash-1214 和原始 Sinkhorn。排除建图及首 token，原专家图 → --fused-moe，单位 ms/token。算术 139.881 → 141.061 / 139.642，英文 141.518 → 139.078 / 140.706，中文 138.318 → 137.069。三条提示共 60 个位置均与未融合路径的输出 ID 一致。短样本无稳定端到端加速，保留为可选项。

## A3 直读专家投影（实验选项）

以下为初版结果。归约修复及复测见文末。

在上述命令中用 --direct-moe 替代 --fused-moe，自动启用后者。仅作用于贪心单 token 图。按 A5 的路由专家计算顺序，将六路专家分配给 48 个 AIV block。每个 block 查设备地址表，双缓冲加载所选 W8A16 权重，省去每层约 215 MiB 权重的临时收集。第一个核合并 Gate/Up 投影、限幅、SiLU、路由加权及 MX8，第二个核直接做 Down 投影。路由结果仍需跨卡回传和归并。

在 /work 下用 PYTHONPATH=. python -u csrc/a3/check_direct.py 复测第 15 层。三次排列中前段 41472 项一致，Down 的 92160 项中 1 项相差 0.0078125。微测 CANN → 直读，前段 459.09 → 243.92 μs，Down 250.55 → 121.70 μs，未计原先的权重收集。FP32 累加顺序变化可能改变生成结果。

check_direct16.py 原始 abD 两轮数据（ms/token，排除首 token 及建图）。--fused-moe → --direct-moe，算术 139.468/138.179 → 112.406/111.592，英文 140.045/139.951 → 112.095/112.802，中文 135.730/139.882 → 123.877/107.124。算术和英文 ID 一致，中文两轮均从第 10 个 token 分叉，中文耗时仅供参考。

## A3 HC 行列归一化融合

    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --fused-moe --fused-hc --prompt '中国的首都是' --tokens 32

--fused-hc 可独立用于专家图，与 --approx-sinkhorn 互斥。它在每层注意力及 FFN 的 HC 中各调用一次。保留原始 softmax 和初始加 epsilon，用一次 AIV 启动执行 20 次列归一化、19 次行归一化。4×4 FP32 数据始终留在 UB 中，行用两两相加，列用顺序累加，除法使用向量流水线。该顺序针对本机软件栈及单 token 形状，升级时需复测。

在容器 /work 下用 PYTHONPATH=. python -u csrc/a3/check_hc.py 检查。192 个矩阵覆盖六档输入尺度，新核与 eager 的 3072 个 FP32 值逐项相等，旧近似路径有 1712 项不同。可用 csrc/a3/probe_hc.py 检查归约顺序，用 csrc/a3/check_direct16.py 做多卡回归。

16 卡 abH 同进程回归（DeepSeek-V4.1-Flash-1214，三条提示各两轮，六次等权平均，排除建图与首 token，含逐 token 日志）。以 --fused-moe 为基线，139.53 ms/token。加 --fused-hc 后为 113.16 ms/token，降低 18.9%，两轮共 120 个位置的 ID 全部相同。再开 --direct-moe 后为 86.26 ms/token，算术和英文一致，中文仍在第 10 个 token 分叉，包含不同续写的耗时。未做 A5 同条件实测。

## A3 单 token 注意力融合

在空闲卡上运行 DeepSeek-V4.1-Flash-1214，首次使用新容器时指定设备。已有容器沿用创建时的设备映射。

    A3_CONTAINER=tpot41-a3-att8 A3_DEVICE=8 ./run_native_a3.sh --packed-threads 16 --cache-gib 24 --hc-graph --decode-graph --indexed-attention --prompt '1+1=' --tokens 8

16 卡均可用时可测试常驻路径。

    ./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --fused-moe --fused-hc --indexed-attention --prompt '中国的首都是' --tokens 16

- --fused-attention 启用 att_front 和 att_end。前者处理 Q 和 KV 的 RMSNorm、KV RoPE 及 MX8。后者处理输出投影结果、四路 HC 混合、post 缩放和残差。保留逐组 wo_a 投影。
- --indexed-attention 包含前后处理，wo_a 改为批量矩阵乘。att_index 按头并行，合并 Q 旋转、窗口及压缩 KV 直读、QK、带 sink 的 softmax、PV、逆旋转和 MX8。当前图上限 512，无需裁剪压缩 KV。att_score 在非分块单步选择器中融合 32 头打分、ReLU、加权及归约，要求 BF16、每头 128 维、候选数为 64 的倍数且不超过 65536。TopK 和排序仍由 PyTorch 执行。
- --split-k 启用前后处理，可叠加 --indexed-attention。QKV 和 wo_b 采用四路 FP32 部分积并在前后处理核中归约。投影矩阵乘仍独立。单卡峰值分配从 15.15 增至 22.86 GiB。
- 以上均为可选贪心解码路径。未覆盖 DSpark 或长上下文全模型，未实现 A5 跨层常驻大核。原生 MX8 在单卡融合路径也会启用，因此端到端差异包含量化实现变化。早期试验统一使用批量 wo_a 时，仅前后融合的中文输出从第 10 个 token 分叉。不同归约次序仍可能改变其他输入的生成结果。

容器 /work 中用 PYTHONPATH=. python -u csrc/a3/ 下对应的脚本复测，TEST_DEVICE 指定可见设备序号。check_attention.py 校验真实第 2 层投影及合成索引。bench_attention.py 使用统一原生 MX8，预热 10 次，取三组各 100 次图回放的中位耗时。长度 8、128、512 的原图分别为 994.82、989.29、1005.19 微秒，indexed 为 643.18、800.17、957.95 微秒，叠加 split 为 736.16、891.89、1056.65 微秒。check_att16.py 默认单卡配 Arm 专家，设置 RESIDENT16=1 切换常驻专家。

单卡 abRelease 回归（算术 8、中文 16 个 token，排除建图和首 token，ms/token）。原图 277.511 / 271.340，front 286.602 / 266.086，indexed 277.333 / 243.104，indexed 加 split 262.114 / 248.150。三组各 24 个输出 ID 与原图相同。单轮短测受 Arm 负载影响，不能外推到 16 卡。合成 1024 候选中 Top512 全部重合，选中 KV 的注意力输出相对 L2 误差 0.000279。

## 共享 16 卡短序列复测

在已编译的 16 卡容器 /work 中运行 `PYTHONPATH=. python -u csrc/a3/bench_shared16.py`。使用 /model，主卡为逻辑 8，40 层路由专家按 (层号 + 8) % 16 分配。0–7 卡每层最多加载 144 个专家，8–15 卡最多 320 个。超限中止，不回收。保留原 W8A16 展开方式和全部路由候选，预热时根据实际路由从主机加载。仅用于固定短输入的热缓存测试，不能作为在线推理入口。

trial 0 为预热。trial 1–4 交替排序，base 为 fused-moe 加 fused-hc，indexed 另启用 indexed-attention。每次重新预填充和建图，计时从建图完成后开始，含逐 token 打印和每层路由 ID 的设备内复制。计时阶段未加载的专家指针指向占位权重，生成后逐层核查所有路由，遇到未命中则整次结果无效并报错。只统计带 verified 的计时结果，并检查 match 是否为 True。match 的参照为同一输入第一次 base 预热的完整生成 ID。

设置 `DIRECT_TEST=1` 时对比 indexed、direct 和 hybrid，参照改为首次 indexed 预热。三者均打开 indexed-attention，direct 对全部 40 层使用直接读权重的 MoE 核，hybrid 仅对第 20–39 层使用（层号从 0 开始）。两者的归约次序可能改变输出，需检查 match。

本次共享 16 卡短测，每条请求生成 12 个 token。两条提示各 4 轮，base 平均 113.942 ms/token，indexed 平均 99.356 ms/token，降低 12.8%。全部输出 ID 一致。预热后共加载 2619 个专家条目（含各层占位专家）。该测量排除了按需加载和建图，未验证全量常驻性能。

在全量常驻环境可用 `--hybrid-moe` 选择后半层直读，和 `--direct-moe` 互斥。示例为 `./run_native_a3.sh --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --hybrid-moe --fused-hc --indexed-attention --prompt '中国的首都是' --tokens 24`。共享显存环境仍用上面的 bench_shared16.py。设置 `EXTENDED_TEST=1` 后以英、中文两条输入各生成 24 个 token，比较 indexed、direct 和 hybrid，预热后计时两轮。

共享模式 DIRECT_TEST 四轮结果（每条生成 12 个 token）为 indexed 99.0875、hybrid 84.9288、direct 72.2564 ms/token。hybrid 全部匹配，direct 的中文四轮均从第 10 个 token 分叉。不能据此推断混合模式对任意输入等价。

EXTENDED_TEST 中 hybrid 相对 indexed 在英文第 18 个、中文第 21 个生成 token 出现差异。优先使用 indexed，保留 hybrid 和 direct 用于数值对齐实验。该测试用 indexed 作参照，未验证其与未融合路径在 24 个 token 下的一致性。

## 直读 MoE 的 FP32 累加顺序修复

旧版先把每 256 项归成一个部分和。用稀疏的 1、−1 和微小正数构造抵消测试，两种投影形状的 CANN 结果均符合每 16 项一组、沿 K 方向顺序累加的模型。该测试用于识别舍入边界，不能证明 CANN 的内部实现。

新版在统一缓冲区中把每组 32 项的缩放因子复制给两个 16 项部分和，按块转置，向量同时处理 32 行 Gate/Up 或 64 行 Down。行内按 K 顺序累加 FP32，最后舍入为 BF16。保留设备端动态选专家和权重直读。内核中的 gather 只读取片上缩放值和部分和，不在显存重新收集专家权重。

在 16 卡容器 /work 中复测

```bash
bash csrc/a3/build.sh
export PYTHONPATH=. TEST_DEVICE=15
python -u csrc/a3/probe_direct.py
python -u csrc/a3/check_direct.py
CHECK_LAYERS=1 EXTENDED_TEST=1 python -u csrc/a3/bench_shared16.py
```

单卡检查第 15 层的 6 个专家、32 次随机输入与路由排列，对门控量化结果和独立 Down 投影分别要求逐元素相等。多卡检查以 indexed 为参照，仅在 indexed 预热解码时复用同一组激活、路由 ID 和权重，比较合并前的六路专家输出。计时阶段只核查路由命中及完整生成 ID。此测试不涵盖预填充精度、任意输入或 A5 逐位一致性。

## 保持累加顺序的直读优化与路由传输

在 544e625 的精度修复基础上，Gate/Up 同时处理 64 行，分段转置，转换后的半精度缓冲区复用于部分和与缩放因子。双缓冲预取下一块权重和缩放值，向量指令完成 BF16 舍入。全层直读解码图把 BF16 激活、int64 专家编号和 FP32 权重按原始字节合并为 10312 字节，一层的三次输入复制减少为一次。未启用直读的路径仍可分开复制。专家表与输出的复制不在此统计内。

16 卡共享环境的同进程消融测试 optab 使用旧注意力核，先以 indexed 预热校验，再对三个直读配置交替正反序计时。英文和中文各 4 轮，每次生成 24 个 token，统计首 token 之后的 23 步，含日志。旧直读、新直读、新直读加合并传输的平均值分别为 75.891、73.103、72.497 ms/token。第 15 层单卡微测中 Gate/Up 从 358.97 降至 308.26 μs，Down 从 145.31 降至 131.91 μs。两项各 32 组真实权重测试与 CANN 参照的元素差异均为 0。

索引注意力每次计算最多 4 行分数，连续环形缓存行合并搬运，保留索引有效性检查和原有加权累加顺序。复测时请在构建前把旧版 libspec_a3.so 另存，构建后在 /work 中执行以下命令。

```bash
PYTHONPATH=. TEST_DEVICE=15 REFERENCE_SO=/work/csrc/a3/build/v4.so python -u csrc/a3/check_tiles.py
PYTHONPATH=. CHECK_LAYERS=1 EXTENDED_TEST=1 python -u csrc/a3/bench_shared16.py
```

注意力单算子用随机输入覆盖 18 种长度及 3 种压缩设置，54 组输出与旧版相等。长度 512、ratio=1 时从 580.11 降至 414.81 μs。长度 8、ratio=0 时为 72.62 和 72.59 μs。此处的长度只用于内核测试。

最终 optfinal 回归中，两条提示各计时两轮，indexed、hybrid、direct 平均分别为 98.123、85.351、72.828 ms/token。全层直读相对 indexed 降低 25.78%。两条提示在 optab 与 optfinal 的全部模式和轮次中生成的 24 个 ID 均一致。最终预热中 indexed 与合并传输后的直读路径共比对 56524800 个专家输出元素，差异为 0。计时阶段审计的路由均命中 3664 个已加载的层与专家组合。这里只评估热缓存的单请求贪心解码，未测全量常驻、冷启动或 A5 同条件性能。

## DSpark 草稿注意力与验证回滚（dav-2201）

建议先用保留 CANN 矩阵乘与 softmax 的组合，可分别关闭两个开关做对照。

    ./run_native_a3.sh --dspark --fused-draft-tail --fused-verify --packed-threads 16 --cache-gib 24 --hc-graph --tokens 10 --profile

* --fused-draft-tail 在同一个核内完成 5×64 个头的逆旋转和 MX8 舍入。单独舍入各 FP32 乘积，以匹配 eager 的运算顺序。
* --fused-draft-attention 与上一选项互斥。KV 总长度不超过 64 时在一个核内执行 Q 旋转、QK、带 sink 的 softmax、PV、逆旋转与 MX8。其余长度仅融合尾部。FP32 归约顺序不同，可能改变草稿候选和接受率。
* --fused-verify 将验证后的前缀判定、缓存恢复与结果写回合并。每个工作核独立检查同一组只读候选与预测。主机一次取回长度、接受数与 6 个 int32 预测，并保持原有游标管理。前向前的快照仍独立执行。
* 在容器 /work 目录先运行 bash csrc/a3/build.sh，再运行 PYTHONPATH=. TEST_DEVICE=0 python csrc/a3/check_draft.py 和 PYTHONPATH=. TEST_DEVICE=0 python csrc/a3/check_restore.py。前者以 quant8 为基准并检查 5 到 133 行的 14 组长度，后者覆盖 180 组拒绝位置、预算和缓存边界。

这些算子仅用于 DSpark。A3 尚未合并整个 40 层目标网络、3 层草稿网络或 A5 的完整首尾与通信路径。单卡 Arm 专家模式的端到端时间不能与 16 卡常驻贪心解码直接比较。

### DSpark 首尾融合的 A3 分段实现

适用模型为 DeepSeek-V4.1-Flash-1214，词表 129280，目标隐藏层 37、38、39。使用完整词嵌入副本，额外占用约 1.23 GiB。先构建原生库，以下示例在容器 /work 内执行。

    bash csrc/a3/build.sh
    export PYTHONPATH=.
    TEST_DEVICE=0 python csrc/a3/check_restore.py
    python csrc/a3/check_journal.py
    base=(python -u -m engine.a3_stream --dspark --packed-threads 16 --cache-gib 24 --hc-graph --tokens 10)
    "${base[@]}" > /tmp/dspark_ref.log
    "${base[@]}" --fused-draft-tail --fused-markov-input --fused-vocab-seed > /tmp/dspark_new.log
    python csrc/a3/check_traces.py /tmp/dspark_ref.log /tmp/dspark_new.log

* `--fused-markov-input` 在最后一次 Markov 投影后用 32 个分区合并 BF16 偏置转换、FP32 加法和局部选词。下一核由第六行完成最终选词，同核执行缓存快照、六行词嵌入、HC 初值及 Engram 哈希。并列时取最小索引。独立的 `--fused-journal-embed` 选项保留原始选词过程。
* `--fused-vocab-seed` 在词表投影后对六行分别局部选词，在回滚核内完成全局选词、前缀判定、状态恢复、发布和三层隐藏值的 MX8 舍入。仅将已接受的行追加到下一轮历史。独立的 `--fused-verify-seed` 选项保留原始词表归约。选词核要求有限输入。
* 上述开关默认关闭。A5 的 TP8 跨卡嵌入通信、首尾大核内的矩阵乘和 WK 写回、40 层 Target 与 3 层 Draft 的整核融合仍未完成。这里的精度基准是同一份 A3 权重的分算子路径。

### A3 混合核与常驻 FP4 专家

在已配置 CANN 的容器内，将 DeepSeek-V4.1-Flash-1214 挂载到 /model，从仓库根目录运行。示例使用物理卡 8–15。

    export PYTHONPATH=.
    bash csrc/a3/build.sh
    for i in 15 0 39; do
        TEST_DEVICE=15 LAYER=$i ROUNDS=32 python -u csrc/a3/check_fp4.py || exit 1
    done
    export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15; python -u -m engine.a3_stream --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --fp4-moe --fused-hc --indexed-attention --prompt "中国的首都是" --tokens 16 --profile

* --resident16 配合 --fp4-moe 支持 8 或 16 个可见设备，限 greedy 解码。每层 384 个路由专家常驻权重与尺度从约 13.98 GiB 降至 6.99 GiB。可选 --shared16 以 8 号卡为主卡，0–7 每卡一层，8–15 每卡四层。按层放置权重，单个 token 逐层执行，未做张量并行。
* mixed.asc 在 dav-2201 上使用 24 个 Cube 和 48 个 Vector 核。每个 Cube 配合两个 Vector 核，按动态选择的 6 个专家读取 FP4 E2M1 和每 32 元素一组的 E8M0 尺度。Vector 用 brcb 广播尺度，交替写入两个 32 行 BF16 临时分块，Cube 同时消费上一块并做 FP32 累加。上下投影复用约 15 MiB 的 GM 工作区。
* fp4_all 一次启动完成 gate/up、裁剪和激活、路由加权、MX8 舍入、全局同步、down 和 BF16 输出。上游选路、共享专家、最终求和及 HC 仍在核外。保留分段核用于检查。不依赖原生 MX4 矩阵乘。
* 第 15、0、39 层各 32 轮，专家集合 17、26、38、191、256、383，随机排列、输入和路由权重。与 A3 W8A16 路径对比 up、gate、down 和图回放，384 项逐元素相等。
* 第 15 层专家子图预热 5 次后每轮回放 100 次。3 轮均值分别为 W8 1091.07、1091.80、1091.48 微秒，FP4 715.69、715.62、715.36 微秒。该结果仅适用于本层专家子图。

以下命令每轮用中英文各生成 24 个 token，共 3 轮。复用常驻权重，每次重置提示词状态，解码计时排除首 token 和建图。运行前检查空闲显存。

    export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15; python -u csrc/a3/bench_fp4.py --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --fp4-moe --fused-hc --indexed-attention --prompt "中国的首都是" --tokens 24 --profile
    unset ASCEND_RT_VISIBLE_DEVICES
    python -u csrc/a3/bench_fp4.py --resident16 --cache-gib 24 --hc-graph --decode-graph --expert-graph --fp4-moe --shared16 --fused-hc --indexed-attention --prompt "中国的首都是" --tokens 24 --profile

8 卡平均 81.060 ms/token，峰值单卡 PyTorch 分配 41.94 GiB，144 个 token 与历史 A3 indexed W8 基线一致。

## A3 FP4 主干上的 DSpark 对照

在挂载模型到 /model 的容器内执行。使用 8 张空闲卡，按实际情况设置可见卡号。

    export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
    export PYTHONPATH=.
    flags=(--resident16 --cache-gib 24 --hc-graph --expert-graph --fp4-moe --dspark --draft-cache --fast-draft --fused-draft-tail --prompt "中国的首都是" --tokens 24)
    python -u csrc/a3/bench_prefix.py
    python -u csrc/a3/bench_serial.py "${flags[@]}" --serial-verify
    python -u csrc/a3/bench_spec5.py "${flags[@]}" --fused-markov-input --fused-vocab-seed

* 模型配置指定 K=5。--draft-cache 使用主干第 37、38、39 层的特征，一次投影三层的已确认历史 KV，每层保留最近 128 行。每层草稿 Q 低秩投影和 KV 合并计算。未经验证的草稿行不进入历史。
* bench_prefix 对每个贪心前缀分别预测 5 和 7 个候选。仅统计有完整 7 个后续 token 的前 17 个位置。accepted17 是连续命中总数，tau_sim 是回放估计。相邻前缀有重叠。
* bench_serial 在相同权重上运行贪心、K=5 和 K=7，逐 token 用主干验收并断言输出 ID 一致。--draft-width 7 仅用于 --serial-verify 诊断。该路径不提供并行验收加速。K=7 会回退到通用草稿注意力和尾部计算，避免使用仅支持五行的融合核。
* bench_spec5 对比六行并行验收下全历史重算与缓存结果。旧版本短样例曾与单行贪心分叉。请使用下方 bench_verify6 检查修复后的输出。
* 日志 accepted 指实际提交数减去步数，受最后一步长度上限影响。每步平均接受草稿数为 accepted / steps，τ 还包含每步一个主干 token。首 token 不计入。

## K=5 六行验收精度与计时

在 /work、模型挂载到 /model 的容器内选择八张空闲卡。执行下列命令前确认卡号与容器的映射。

    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export PYTHONPATH=.
    flags=(--resident16 --cache-gib 24 --hc-graph --expert-graph --fp4-moe --dspark --draft-cache --fast-draft --fused-draft-tail --fused-markov-input --fused-vocab-seed --prompt "中国的首都是" --tokens 48)
    python -u csrc/a3/trace_verify6.py "${flags[@]}"
    TRACE_RING=1 python -u csrc/a3/trace_verify6.py "${flags[@]}"
    REPEATS=3 python -u csrc/a3/bench_verify6.py "${flags[@]}"

* trace_verify6 在相同前缀上比较六次单行和一次六行前向，检查 40 层中 HC、注意力和 MoE 的 480 个中间张量。固定的六个 token 用于复现中文分叉。只比较这个块，不能推断全部输入逐位一致。
* bench_verify6 每个样本先跑同权重单行贪心（-1），再预热（0），最后重复计时（1 到 REPEATS）。每轮均检查输出 ID。可以用 EXTRA 环境变量增加一个样本。
* 一次验收仍执行一次六行主干。HC 在同一张图中分别计算六行，Engram、路由、压缩投影及注意力归约按单行形状执行，线性投影仍可批处理。仅验证 A3 短序列路径。K=5 包含锚点和四个噪声位置，Markov 依次选出五个草稿，主模型验收锚点和五个草稿。
* decode ms/token 是首 token 之后的主机墙钟时间除以实际后续输出数，含草稿、验收、调度与日志开销。接受率按有效提交草稿数 / (5 × 步数) 计算，末步受长度截断。相同样本重复只反映计时波动。512 token 总长限制仍适用。

### A3 Draft 三层回放（K=5，实验开关）

在容器 /work 下运行，模型挂到 /model。端到端需暴露 8 张 A3 逻辑设备。参数名 --resident16 沿用已有接口。两个测试串行执行时，唯一改变的是 --draft-chain。

    export PYTHONPATH=.
    KERNEL_ONLY=1 bash csrc/a3/build.sh
    python csrc/a3/check_draft_gate.py
    python csrc/a3/check_draft15.py
    python csrc/a3/check_balance5.py
    python csrc/a3/check_bridge.py
    ALL_WINDOWS=1 python csrc/a3/check_draft_chain.py
    flags=(--resident16 --cache-gib 24 --hc-graph --expert-graph --fp4-moe --dspark --draft-cache --fast-draft --fused-draft-tail --head-chain5 --fused-vocab-seed --prompt "中国的首都是" --tokens 48)
    PROFILE_DRAFT=1 REPEATS=3 python -u csrc/a3/bench_verify6.py "${flags[@]}"
    PROFILE_DRAFT=1 REPEATS=3 python -u csrc/a3/bench_verify6.py "${flags[@]}" --draft-chain

首次部署需要完整执行 bash csrc/a3/build.sh。PROFILE_DRAFT 包围 Stream.draft，统计到哈希结果回传完成的主机耗时，可能包含此前排队的工作。首轮会捕获图。每个有效窗口长度缓存一张图，最多 128 张。填充会改变注意力归约顺序，故保留实际长度。

A5 的 ag_fused_draft_chain_mx4direct_kernel 在一次核启动中循环三层。此处 seed 在图前更新，三层主体共用一次 NPUGraph 回放，末层保留未合并的 FFN 输出供 epilogue_chain5 使用。图内包含多次核启动。路由与共享专家上投影共用一个混合核，15 路 FP4 权重由 AIV 解包到双缓冲区，再由 Cube 做 BF16 乘加。门控、下投影和有序累加在同一专家核内。mHC 的五行归一化和层间残差各有独立向量核。仍有单独的投影、注意力、路由选择及共享专家下投影。尚无 A5 跨层 L1 预取和八卡核内通信。

check_draft_chain 用真实 MTP 权重和合成激活，共用同一个 Cube 路由以隔离调度及融合误差。路由投影另与 CPU FP64 对照，专家输出另与展开路径对照。最终 token 以 A3 单行贪心为准。这些检查无法证明与 A5 逐位相同。

## A3 Target 六行验收和 TP8 实验

101 服务器的容器中，/model 挂载了 DeepSeek-V4.1-Flash-1214。下列命令在项目根目录运行，每次仅使用 8 卡。沿用的 --resident16 表示常驻加载，实际设备数由可见卡决定。基线为 e0228ff，复测时保留其 bridgebench.log。

    export PYTHONPATH=. ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export REPEATS=3 PROFILE_DRAFT=1
    bash csrc/a3/build.sh
    flags=(--resident16 --cache-gib 24 --hc-graph --expert-graph --fp4-moe --dspark --draft-cache --fast-draft --fused-draft-tail --prompt "中国的首都是" --head-chain5 --draft-chain --fused-vocab-seed --tokens 48)
    python -u csrc/a3/bench_verify6.py "${flags[@]}" --target-hc6 --target-moe6 > sum6.log
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
    python -u csrc/a3/bench_verify6.py "${flags[@]}" --target-hc6 --target-tp8 > tp8.log
    python -u csrc/a3/bench_verify6.py "${flags[@]}" --target-hc6 --target-moe6 --vocab-tp8 > vocab8.log
    python -u csrc/a3/bench_verify6.py "${flags[@]}" --target-hc6 --target-tp8 --vocab-tp8 > both8.log
    python csrc/a3/compare_target6.py bridgebench.log sum6.log tp8.log vocab8.log both8.log
    python csrc/a3/report_target6.py bridgebench.log sum6.log tp8.log vocab8.log both8.log > trials.csv

每条提示先跑单行贪心，再预热一次投机 5，最后计时 3 次。三条提示各输出 48 token，解码时间除以 47，不计首 token。CSV 仅导出全部 9 轮都与基线 token ID 相同的配置。原始日志中 profile draft 为主机计时，可能包含异步等待。不同卡组、并发任务与分配器配置会影响小幅差异。

- --target-hc6 使用批量 FP32 投影、逐行均方、原生六行 Sinkhorn 和残差合并核。跨 Engram 重新计算折叠结果。投影、归一化和 Engram 仍分开执行。
- --target-moe6 单次混合核启动依次处理六行，每行 6 个路由专家。共享专家在核外计算，结果传入核内与路由专家按序相加。每层返回 6 行。未合并相同专家的跨行权重读取。
- --target-tp8 对 40 层的路由专家切分输出通道，先收集完整中间激活，保持下投影的 K 维完整。两阶段经主机调度。与 --target-moe6 互斥。
- --vocab-tp8 将 Target 词表按连续顺序分配给 8 卡。六行验收时每卡每行保留 4 个候选，最后一张卡处理额外 256 个词。单行和预填充收集完整分数。运行 python csrc/a3/check_vocab_tp8.py 可在单卡验证分片归并、并列值和边界索引。
- --target-dual6 仍有贪心 token 偏差。--symmetric-tp8 现在从各卡按序读完整 K，避免 BF16 分片归约重排。

### A3 核内通信与常驻路由专家

沿用上面的 flags、容器与模型目录。先编译 A3 动态库。每条命令独占同一组 8 张可互访的卡，按顺序执行。设置物理设备编号后，进程内编号从 0 开始。

    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False REPEATS=3 PROFILE_DRAFT=1
    KERNEL_ONLY=1 bash csrc/a3/build.sh
    CHECK_WIRE=1 CHECK_KERNEL=1 CHECK_REMOTE=1 CHECK_CHAIN=1 python csrc/a3/check_tp8.py
    bench() { python -u csrc/a3/bench_verify6.py "${flags[@]}" --target-hc6 "$@"; }
    bench --symmetric-tp8 --peer-tp8 > symwire.log
    bench --symmetric-tp8 --kernel-tp8 > fab0.log
    bench --symmetric-tp8 --kernel-tp8-input > remote0.log
    bench --target-moe6 --vocab-tp8 --target40-whole > whole.log
    bench --symmetric-tp8 --kernel-tp8-input --vocab-tp8 --target40-whole > chainS.log
    bench --target-tp8 --kernel-tp8-input --vocab-tp8 --target40-whole > chainfull.log
    python csrc/a3/report_target6.py bridgebench.log symwire.log fab0.log remote0.log whole.log chainS.log chainfull.log > kernel.csv

--kernel-tp8 在同一个混合核中完成 Gate 和 Down，使用双缓冲计数器同步 8 卡。--kernel-tp8-input 还在核内读取主卡的激活、专家编号和路由概率。结果按卡回写到主卡的 FP32 缓冲区，沿用 BF16 舍入和原来的六路累加顺序。若退出时报告 barrier timeout，整轮输出无效。不能并发复用同一实例。

--target40-whole 对每个实际位置单独录制六行验收图，复用时主卡一次回放 40 层。新位置首次调用包含预热和录图成本，图的数量随使用过的位置增多。输入嵌入、Engram 查表、词表、Draft 和验收仍在图外。配合 --kernel-tp8-input，每张从卡启动一次 fp4_chain，按层处理两组三行，共 40 层。主卡图内逐层调用本地路由核、注意力和 HC 等算子。单独使用该选项时主卡仍分多次启动。下文提供局部融合与预读选项。单测使用同一层权重并轮换输入，真实层权重的端到端效果另由 bench_verify6.py 验证。

### A3 常驻路由核的复测范围

主卡保留 40 层逻辑分片的地址表。为留出整图录制的空间，编号为 4 的倍数的 10 层把主卡只读专家权重轮流放在另外 7 张卡上。分片顺序和累加顺序保持不变。第 0 卡在 fp4_chain 中将 6 路结果按序舍入后以 FP32 加到共享专家输出上，最后转回 BF16。词表并行仍有独立的跨卡复制。仅在六行 Target 路由专家路径上实现了从输入到输出的核内跨卡通信。

测试为 2 组独立 TP8，0–7 卡跑完整 K，8–15 卡跑对称布局。两组可能同时占用主机资源。实际覆盖 40 个不同位置，主卡峰值分配约 50 GiB。更长或位置更多的请求可能耗尽录图内存。新位置首次耗时不能用预热后的均值估算。单次回放只适用于相同位置，这里的 40 个位置和网络的 40 层是两个独立的计数。

### 主卡六行路由与 HC 残差融合

沿用上一节的构建、bench 函数和环境。设置 ASCEND_RT_VISIBLE_DEVICES 为一组有互访能力的 8 张卡。实测模型挂载目录为 /mnt/weight/DeepSeek-V4.1-Flash-1214。

    common=(--target-tp8 --kernel-tp8-input --vocab-tp8 --target40-whole --resident-target40 --target40-projections)
    bench "${common[@]}" --target40-boundary > boundary.log
    bench "${common[@]}" --target40-prefetch > prefetch.log
    python csrc/a3/report_target6.py boundary.log prefetch.log > boundary.csv

--target40-boundary 使主卡在单层的 fp4_chain 内处理两组三行。每组使用 24 个向量子核，每个子核处理 640 列。共享专家和 6 个路由专家依次累加，按原先精度转为 BF16。合并值保留在相同子核的 UB 中，用于计算 4 路残差和下一次归一化的输入。跳过了两段之间的 GM 写回、重读和同步。跨卡归约所需的同步仍保留。4×4 的 FP32 混合矩阵乘、HC 投影、注意力、Engram、共享专家等仍是图中独立操作。

--target40-prefetch 隐含 --target40-boundary。在第二组三行进行向量合并期间，主卡 16 个 Cube 核分片读取下一层 24×20480 的 FP32 HC 权重，按原始字节搬到 L1。进入第 1、14 层前及第 39 层结束时跳过。单次 40 层验收发出 37 次预读，共 69.375 MiB。后续投影是独立启动的算子，仍从 GM 地址取数。预读只能尝试利用缓存，无法确保下个算子复用 L1，也未覆盖 A5 的 Q 和 KV 预取。

主卡仍按位置录制并回放图。原始 fused_target_40l.asc 依赖 dav-3510 的向量寄存器指令、同步原语及 32 个 Cube 核的任务划分。在 dav-2201 下，attn_normal.asc、attn_indexed.asc 和 moe.asc 均有不兼容指令。直接把混合矩阵乘改成四次逐项向量乘加，在随机种子 41 的六行输入上，122880 个元素中有 7 个在转 BF16 后仍有差异，因此保留原有矩阵乘。两个新选项均默认关闭。

101 服务器两组 TP8 交叉复测，投机 5，三条提示各计时 3 轮，每轮生成 48 个 token。表中为 ms/token。首次投机包含新位置录图，后续 9 轮复用已有位置。每个配置逐条核对 15 组输出，包括贪心基准、预热和 9 轮计时，均与原始基准 48 个 token ID 完全一致。各配置 9 轮共 168 次验收，接受 255 个草稿 token，含额外提交时平均每步输出 2.518 个 token。

| 版本 | 卡组 | 开启预读 | 热态均值 | 首次投机均值 |
|---|---|---|---:|---:|
| 9cba12d 原版 | 0-7 | 否 | 55.272 | 227.498 |
| 16d5cf3 显存中转 | 0-7 | 否 | 55.579 | 245.008 |
| 16d5cf3 显存中转 | 8-15 | 是 | 55.47 | 242.165 |
| 16d5cf3 显存中转 | 0-7 | 是 | 54.614 | 224.282 |
| 54ebc53 片上直传 | 8-15 | 是 | 55.275 | 242.137 |
| 54ebc53 片上直传 | 0-7 | 否 | 54.985 | 233.88 |
| 54ebc53 片上直传 | 0-7 | 是 | 54.966 | 236.454 |
| 54ebc53 片上直传 | 8-15 | 否 | 55.725 | 238.658 |

两组卡可能同时使用主机资源。只测试了 40 个不同位置。该结果无法外推至任意长度、首次请求或其他负载。

### A3 六行 Target 混合核与跨层预取

增量基于 954e803。先在已配置 CANN 的容器仓库根目录执行 `bash csrc/a3/build.sh`。Python 和 libspec_a3.so 需要一起更新，TP8 边界参数已改变。用以下命令复测逆 RoPE 版本。需已有 DeepSeek-V4.1-Flash 权重和前述运行环境。

```bash
docker exec -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:False -e PROFILE_DRAFT=1 -e REPEATS=3 -w /work -e ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 -e PYTHONPATH=. tpot41-a3-16 python -u csrc/a3/bench_verify6.py --resident16 --cache-gib 24 --hc-graph --expert-graph --fp4-moe --dspark --draft-cache --fast-draft --fused-draft-tail --prompt '中国的首都是' --head-chain5 --draft-chain --fused-vocab-seed --target-hc6 --target40-boundary --vocab-tp8 --resident-target40 --target40-projections --target40-whole --target-tp8 --kernel-tp8-input --target40-inverse --target40-transition --target40-w2 --tokens 48
```

每个开关均为显式选择。兼容流程仍使用原有的参考实现。检查项包括 `csrc/a3/check_wo.py`、`check_qkv.py` 和八卡 `check_tp8.py`，运行时在仓库根目录设 PYTHONPATH=. 。

- 主卡 target_fold 的逆 RoPE 版本将 BF16 逆旋转、MX8、8 组 WO_A、MX8、WO_B、HC 残差与折叠、FP32 HC 投影、RMSNorm、MX8、共享 W1/W3、SwiGLU、MX8、W2 放入同一次混合核启动。WO_B 保留 224 列条带对应的 K 顺序，HC 先做 107 个分块再按参考顺序归并为 24 组。两处都对浮点舍入敏感。
- `--target40-transition` 在上一层最后一批路由结果合并时加载下一层 Q、KV 的首批 18 个 32 列面板。每个 Cube 使用 L1 的 [160,480) KiB。经过 HC 和归一化后，首批矩阵乘直接使用这些面板。覆盖 576/1792 个输出通道，后续批次仍从 GM 加载。进入 Engram 1、14 的边界和最后一层跳过，共覆盖 37 次层间切换。复用仅限同一次 fp4_chain 启动。
- `--target40-pv` 替换 `--target40-inverse` 时，只有六行所有有效键数均不超过 32 且没有索引选择时才前移到 P×V。softmax 保留原始长度和 sink，去掉 sink 后才补零到 32。长度 1 至 32 分别对照单行 FP32 bmm。更长时已有 BF16 舍入差异，回到原 bmm。
- 远端七卡各有跨 40 层的常驻专家核。主卡按位置重放 40 层图，图中仍有多次物理内核启动。Q/KV 后处理、缓存管理、分数与 softmax、HC 混合和 Sinkhorn、路由、Engram 仍有独立计算。该阶段仍分多次启动。

101 上使用 K=5，每条提示生成 48 个 token，去掉首 token 后计时。每种配置的三条提示各跑贪心一次、投机预热一次、投机计时三次。热态 TPOT 是计时九轮的算术均值，首次投机包括录图。单位为 ms/token。

| 日志 | 卡组 | 变体 | 热态 | 首次投机 |
|---|---|---|---:|---:|
| ubF | 0–7 | 边界基线 | 54.985 | 233.88 |
| ubF1 | 8–15 | 边界基线 | 55.725 | 238.66 |
| hcF | 8–15 | WO_B 加 HC 投影 | 55.357 | 235.42 |
| transF | 0–7 | 跨层预取与 L1 复用 | 53.834 | 231.69 |
| foldF3 | 0–7 | WO_B 至共享上投影 | 54.858 | 227.68 |
| bothF | 8–15 | 折叠加跨层与 W2 | 53.213 | 227.78 |
| groupF | 8–15 | 再加入 WO_A | 53.439 | 226.24 |
| swF2 | 8–15 | 再加入 SwiGLU | 53.294 | 214.07 |
| fullF3 | 0–7 | W2 移入同核 | 53.184 | 209.34 |
| invF | 8–15 | 再加入逆 RoPE 和 MX8 | 52.837 | 200.02 |
| invF0 | 0–7 | 同上 | 52.056 | 198.67 |
| pvF | 8–15 | 短序列 P×V | 53.549 | 192.97 |

所有表内配置逐 token 对照同一贪心参考，每条 48 个 ID，覆盖 40 个不同起始位置。两组 TP8 的负载和录图开销会波动。短序列 P×V 增加补零和拼接，实测未提速。invF 作为后续基线。

异常记录保留在服务器 a3_runtime/results/opt。早期 nextF、foldF 的贪心输出和预热首 token 异常，swF 在贪心后出现 rank 0 epoch 1018 超时，均已排除。增加了有限轮询上限和逐轮计时外健康检查。复测通过并不能排除长期运行时再次发生。折叠开发中的参数不匹配和预热包错误也未计入。

## A3 主卡单次启动 Target 40 层

基于 561a0c0。前文为各阶段实验，以下命令启用完整循环。更新 Python 和原生库，在已配置 CANN 的容器内从仓库根目录执行 `bash csrc/a3/build.sh`，随后从宿主机运行

```bash
docker exec -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:False -e PROFILE_DRAFT=1 -e REPEATS=3 -w /work -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e PYTHONPATH=. tpot41-a3-16 python -u csrc/a3/bench_verify6.py --resident16 --cache-gib 24 --hc-graph --expert-graph --fp4-moe --dspark --draft-cache --fast-draft --fused-draft-tail --prompt '中国的首都是' --head-chain5 --draft-chain --fused-vocab-seed --target-hc6 --target40-boundary --vocab-tp8 --resident-target40 --target40-projections --target40-whole --target-tp8 --kernel-tp8-input --target40-loop --target40-transition --target40-w2 --target40-cursor --tokens 48
```

- DeepSeek-V4.1-Flash，单请求，K=5，每次验收 6 行。这里 --resident16 沿用加载器参数，实际可见设备为 8 张，TP8。先逐 token 贪心生成，再投机预热一次、计时三次。按首 token 后的解码时间计算 TPOT。日志中的 captured Target40 只在首次建图时出现。
- `--target40-cursor` 使用设备上的位置和同一张图。主卡的 flush_program 只绑定一次 fp4_transition_project6，启动一次 18 个 Cube 核的 fp4_chain。日志断言 `native leader spans [41]` 表示输入启动段加 40 次层结果合并。可在 csrc/a3/mixed.asc 检查 count 循环。这是代码和运行时描述符计数，未做硬件 profiler 计数。
- 同核覆盖 HC 混合与 Sinkhorn、Q/KV、RoPE、环形与压缩缓存、QK、带 sink 的 softmax、PV、WO、共享专家、路由与 FP4 专家、TP8 通信与合并、1 和 14 层 Engram 注入、37–39 层 Draft 特征提取。七张从卡各启动常驻专家核。输入准备、Engram 查表和 KV 预投影、词表、Draft 和验收回滚在主核外。
- 目前限于总长 512 以内，无需额外索引筛选的路径。剩余位置不足 6 时沿用单步逻辑。六行新 KV 先独立暂存，按每行可见范围读取旧槽和新值，保留回滚日志。窗口 128 加最多 512 个压缩位置。矩阵乘的累加顺序针对本机 CANN 校验，换环境需复测。
- 精度诊断可把 REPEATS=3 替换成 REPEATS=0 并加入 Docker 参数 `-e CODE_ONLY=1 -e CHECK_STATE=1`，将 --tokens 调为 256。逐次比较已提交位置的 40 层环形 KV 和 2、8、14、20 层压缩 KV。诊断包含额外同步，不能用于测速。

101 的 0–7 卡上，48 token 中文、英文、代码各三轮，旧 invF0 平均 52.056 ms/token，wrapF 平均 38.273 ms/token。三组热测均值依次为 51.044、45.302、18.472。首次投机平均 51.439，包含首个样本建图，其余样本复用。所有输出 ID 与相同提示词的 A3 贪心参考一致。精度范围限于所测样本。

另在 8–15 卡运行 256 token 代码样本，首次 43.435，热测 19.753、19.927、19.903，均值 19.861 ms/token。每轮 48 次验收。0–7 卡独立运行 CHECK_STATE 到位置 276，全部 48 次通过，包含两次环形回绕。代码样本接受率较高，不能代表通用文本。
