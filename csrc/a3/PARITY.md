# A3 K=5 parity checks

Use the 16-device runtime with the matching A3 extension rebuilt, the repository as the working directory and the Flash checkpoint mounted at /model. Leave the 16 devices exclusive to one run. Devices 0–7 perform inference and devices 8–15 hold Engram shards.

```sh
CHECK_STATE=1 bash csrc/a3/parity_k5.sh > baseline.log 2>&1
QUERY_TP8=1 CHECK_STATE=1 bash csrc/a3/parity_k5.sh > query.log 2>&1
DRAFT_MOE_HC=1 CHECK_STATE=1 bash csrc/a3/parity_k5.sh > bridge.log 2>&1
QUERY_TP8=1 DRAFT_MOE_HC=1 REPEATS=5 CHECK_STATE=1 bash csrc/a3/parity_k5.sh > both.log 2>&1
python3 csrc/a3/parity_result.py baseline.log query.log bridge.log
python3 csrc/a3/parity_result.py --repeats 5 both.log
```

Check each exit code. Each prompt runs serial greedy (-1), a checked warm-up (0), then timed repeats (1 onward). Compare 48 token IDs including the prefill token. TPOT measures the remaining 47 tokens including host output handling. Tau is 47 divided by the number of decode steps. CHECK_STATE compares live ring entries at all 40 layers and compressed banks at layers 2, 8, 14 and 20 during warm-up. These short prompts do not exercise ring wrap or long contexts.

QUERY_TP8 shards the Q expansion only. DRAFT_MOE_HC combines the final routed sum with the HC bridge in Draft stages 0 and 1. Other Draft operations still run separately.

## Experimental MoE reduction

```sh
PYTHONPATH=. CHECK_CHAIN=1 CHECK_REMOTE=1 CHECK_PURE=1 CHECK_WEIGHTS=/model python3 csrc/a3/check_tp8.py
PYTHONPATH=. python3 csrc/a3/check_draft15.py
PURE_TP8=1 REPEATS=0 CHECK_STATE=1 bash csrc/a3/parity_k5.sh
PURE_TP8=1 CHECK_RANK_REFERENCE=1 REPEATS=0 CHECK_STATE=1 bash csrc/a3/parity_k5.sh
```

The first Pure TP8 model run keeps full K in the reference and prefill. It can fail. The second switches both reference and prefill to ungrouped K=288 per rank and explicit FP32 summation. It tests consistency within the partitioned algorithm. Passing this diagnostic cannot certify agreement with full K or A5. The checkpoint unit test uses seven layer-0 experts and synthetic inputs repeated across the chain. It samples W2 outputs with FP64 using the device-produced gate as input, then checks the entire rank-ordered reduction.

## Five-row Draft output projection

```sh
KERNEL_ONLY=1 bash csrc/a3/build.sh
PYTHONPATH=. BENCH_WO5=1 python3 csrc/a3/check_wo5.py
PYTHONPATH=. python3 csrc/a3/check_wo.py
DRAFT_WO5=1 QUERY_TP8=1 DRAFT_MOE_HC=1 REPEATS=5 CHECK_STATE=1 bash csrc/a3/parity_k5.sh > wo5.log 2>&1
python3 csrc/a3/parity_result.py --repeats 5 wo5.log
```

DRAFT_WO5 opts into one mixed kernel per Draft layer for inverse RoPE, MX8, eight WO_A groups, MX8, WO_B and the HC residual and collapse. The FP32 combination matrix product runs separately. The kernel retains the stripe-dependent K traversal of WO_B and alternates two L0 buffers. It still uses GM for intermediate tensors.

The Draft check uses checkpoint weights with six random input sets for each of three stages. It compares six BF16 boundaries with zero tolerance. BENCH_WO5 alternates the order of two captured graphs and reports median wall time per replay across ten batches of 100 replays. The isolated timings include graph replay overhead and use repeatedly accessed weights.

### A3 Flash K=5 observations

All rows use QUERY_TP8 and DRAFT_MOE_HC. Values are five-run means in ms/token for each short prompt. The baseline is an earlier run. Each version was measured separately.

| Version | Chinese | English | Code | Equal-weight mean |
|---|---:|---:|---:|---:|
| 4969b9a baseline | 49.250 | 41.196 | 17.196 | 35.881 |
| b8a2d55 Draft WO5 | 49.128 | 41.039 | 17.192 | 35.787 |
| c56d0c3 Draft WO5 with L0 overlap | 49.201 | 40.930 | 17.137 | 35.756 |
| Draft WO5 and six-row Target L0 overlap | 48.609 | 40.473 | 16.912 | 35.331 |

Decode steps stayed at 27, 22 and 9. All three new variants passed the 18 output comparisons and 58 warm-up state checks per variant. These checks use the A3 serial reference. The final change also affects six-row WO_B when DRAFT_WO5 is disabled. The table does not measure that configuration separately.

### A3 output sharding and Draft checks

Rebuild with `KERNEL_ONLY=1 bash csrc/a3/build.sh` when the rest of the extension already exists. Run the short model tests from the repository root inside the Flash container.

```sh
export PYTHONPATH=.
python3 csrc/a3/check_project5.py
python3 csrc/a3/check_hc5.py
DRAFT_BANK5=1 DRAFT_HC5=1 ALL_WINDOWS=1 python3 csrc/a3/check_draft_chain.py
export DRAFT_WO5=1 QUERY_TP8=1 DRAFT_MOE_HC=1 CHECK_STATE=1 REPEATS=5
WO_A_TP8=1 TP_VARIANTS=1 bash csrc/a3/parity_k5.sh > wo.log 2>&1
WO_A_TP8=1 SHARED_GATE_TP8=1 FUSION_VARIANTS=1 DRAFT_PROJECT5=1 bash csrc/a3/parity_k5.sh > fusion.log 2>&1
WO_A_TP8=1 SHARED_GATE_TP8=1 SHARED_W2_TP8=1 FUSION_VARIANTS=1 bash csrc/a3/parity_k5.sh > w2.log 2>&1
python3 csrc/a3/parity_result.py --repeats 5 wo.log fusion.log w2.log
```

Each variant runs a new checked warm-up. The same process holds the weights for all variants of a prompt. Compare within a run because different runs showed substantial timing variation.

| Run | Incremental change | Chinese | English | Code | Mean ms/token |
|---|---|---:|---:|---:|---:|
| fullfix | Query sharding | 48.821 | 41.010 | 17.090 | 35.640 |
| fullfix | Add WO_A sharding | 47.930 | 40.046 | 16.712 | 34.896 |
| fusion | Query and WO_A sharding | 48.112 | 40.045 | 16.619 | 34.925 |
| fusion | Add shared Gate and Up sharding | 47.669 | 39.784 | 16.821 | 34.758 |
| fusion | Add five-row Draft projection through RoPE | 47.541 | 39.543 | 16.548 | 34.544 |

These are output partitions. Each rank keeps the entire dot-product width. The 40-layer leader uses its existing attention transpose workspace for peer exchange. Slots 46 and 47 store the WO_A and shared descriptors. Slot 44 remains the second half of the merged output. The five-row projection and bank kernels run inside a multi-kernel Draft graph.

### Scope of Pure TP8 parity

```sh
PURE_TP8=1 PURE_PREFILL=1 CHECK_RANK_REFERENCE=1 PACK_ROUTES=1 WO_A_TP8=1 TP_VARIANTS=1 bash csrc/a3/parity_k5.sh > rank.log 2>&1
```

This uses an independent serial reference for 8 products of width 288, reduced in FP32 rank order. Means were 39.070, 39.113 and 38.458 ms/token for baseline, packed routes and packed routes with sharded WO_A. Decode steps were 26, 25 and 9. The full-width reference produced different state in the first six-row block. Passing the rank reference does not establish full-width parity or A5 checkpoint parity. Keep these options explicit.

## Native three-layer Draft and Seed KV

Run the isolated tests separately from TPOT measurements.

```sh
PYTHONPATH=. ALL_WINDOWS=1 DRAFT_CHAIN5=1 python3 csrc/a3/check_draft_chain.py
PYTHONPATH=. ALL_WINDOWS=1 DRAFT_LIVE5=1 SEED_KV6=1 python3 csrc/a3/check_draft_chain.py
DRAFT_LIVE5=1 SEED_KV6=1 DRAFT_LAYER5=1 DRAFT_WO5=1 QUERY_TP8=1 DRAFT_MOE_HC=1 CHECK_STATE=1 FUSION_VARIANTS=1 SHARED_GATE_TP8=1 WO_A_TP8=1 REPEATS=5 bash csrc/a3/parity_k5.sh > chainab.log 2>&1
python3 csrc/a3/parity_result.py --repeats 5 chainab.log
```

Single-leader K=5 Draft uses three descriptors and two on-device residual bridges. The gate slots are overwritten by FFN after attention. Invalidate scalar cache lines before the bridge reads them. The direct entry assumes the initial HC selector is [1,0,0,0], as produced by draft_start. Graph mode also accepts an explicitly collapsed first input. Both paths check all history lengths 1–128, rollover, routing decisions, layer outputs, tail and cache against eager Draft, including five replays. Draft tail and Target input remain a separate entry.

16-card Flash run, same 27/22/9 steps for all variants. Values in ms/token.

| Variant | Chinese | English | Code | Mean |
|---|---:|---:|---:|---:|
| Fused router |47.283|39.415|16.504|34.401|
| Native layer including FP4 experts |46.937|39.366|16.495|34.266|
| Three layers, graph replay |47.193|39.407|16.488|34.363|
| Three layers, direct |46.923|39.169|16.373|34.155|
| Direct plus Seed WKV, norm, rotation and MX rounding |46.929|39.158|16.296|34.128|

The earlier shared vs router comparison measured 34.361 for both. These comparisons use the full-width reference. They do not measure Draft TP8, long context or A5 parity.

## Verifier and Seed projection

For Flash on A3, run the following with the rebuilt extension.

```sh
PYTHONPATH=. python3 csrc/a3/check_seed6.py
DRAFT_LIVE5=1 VERIFY_SEED_ALL6=1 SEED_ALL6=1 SEED_NORM6=1 SEED_KV6=1 DRAFT_WO5=1 QUERY_TP8=1 DRAFT_MOE_HC=1 CHECK_STATE=1 FUSION_VARIANTS=1 SHARED_GATE_TP8=1 WO_A_TP8=1 REPEATS=5 bash csrc/a3/parity_k5.sh
```

Seed main projection uses a 512-wide K traversal for K=15360, reversing direction across 224-column stripes. Validate any toolkit or shape change against F.linear. The test covers 24 inputs, each accepted length 1 to 6, BF16 projection, normalized MX input, WKV and final KV. With VERIFY_SEED_ALL6 the rank-zero verifier computes all six candidates. Only the accepted prefix is visible to the next Draft. During warmup CHECK_STATE compares the accepted projection, normalized values and KV separately against eager operations on the same taps.

| Seed path | Chinese | English | Code | Mean ms/token |
|---|---:|---:|---:|---:|
| WKV onward |46.951|39.222|16.463|34.212|
| Include normalization |46.794|39.221|16.358|34.124|
| Include main projection |46.827|39.119|16.350|34.099|
| Verifier entry |46.720|39.067|16.315|34.034|

Each case ran five timed repeats with 27, 22 and 9 steps respectively. The measurements do not isolate launch overhead from timing noise.

## Native K5 on 16 devices

For the validated direct path with Flash, use the following inside the A3 container.

```sh
ENGRAM_WKV6=1 DIRECT_LEADER=1 DIRECT_TARGET_INPUT=1 DIRECT_CURSOR=1 REUSE_STEP=1 DRAFT_ROUTED_TP8=1 DRAFT_SHARED_TP8=1 DRAFT_OUTPUT_TP8=1 DRAFT_QUERY_TP8=1 JOINT_TP8=1 WO_B_TP8=1 SEED_APPEND6=1 DRAFT_LIVE5=1 VERIFY_SEED_ALL6=1 SEED_ALL6=1 SEED_NORM6=1 SEED_KV6=1 DRAFT_WO5=1 QUERY_TP8=1 DRAFT_MOE_HC=1 CHECK_STATE=1 SHARED_GATE_TP8=1 WO_A_TP8=1 REPEATS=5 bash csrc/a3/parity_k5.sh
```

The five leader entries are Journal and sharded embedding, Draft (three layers), Draft tail with Target input, the Target loop and verifier with Seed. The 41 descriptors represent the initial transition and 40 layers. Both Engram WKV projections run within the leader loop. Workers 1–7 execute the three distributed entries. Engram tables use devices 8–15. This topology does not establish eight-device parity. A3 uses packed FP4 weights with explicit unpacking and BF16 Cube instructions, not a native MXFP4 multiply.

| Experiment | Mean ms per generated token |
|---|---:|
| Draft shared TP8 |34.186|
| Add routed Draft TP8 |31.317|
| Early joint panel prefetch |30.994|
| Direct leader and cursor |31.152|
| Both Engram projections inside Target |30.386|
| Also load Draft experts directly by shard |30.925|

The last two runs use the same tokens and commit sequence as the full-K reference on all three prompts, with five timed runs per prompt. Set DRAFT_SHARD_LOAD=1 and CHECK_DRAFT_SHARDS=1 for the last row. Peak allocated memory on device zero dropped from 51.12 to 44.13 GiB. Separate runs are subject to timing variability. Do not enable SHARED_K288 on the full-K validation path. Its serial reference also changes reduction order and diverges at Chinese output index 9.

## Graph and long-context validation

Use `bash csrc/a3/native_k5.sh short` for the three prompts. The script enables the five leader entries, a device cursor, full-K projections, direct Draft shard loading and a captured step. In earlier short runs the graph averaged 30.063 ms/token. With STEP_ASYNC=1 the three five-run means were 41.171, 34.412 and 14.445 ms/token. The checked pass disables lookahead so it can inspect each state before reuse.

For a synthetic 16K prefix and 1,000 outputs run the following inside the container.

```sh
bash csrc/a3/native_k5.sh code > code.log 2>&1 &&
python3 csrc/a3/audit_context.py code.log
```

The prefix uses tokens from the working copy of engine/backbone.py plus an instruction. Pin the revision when comparing runs. It differs from the A5 report workload. All repeats share one chunked prefill snapshot. The serial continuation supplies the token oracle. The checked pass compares accepted ring slots, compressed KV, index keys and Draft seed outputs. This does not independently validate prefill. Timed repeats omit state probes and defer token printing. The first token belongs to prefill. An early EOS fails the fixed-length audit.

The 40-layer loop includes query, key and gain projections, stable selection and KV gathering. check_index_chain6.py covers source and reuse layers. At 1,029 code tokens and 48 output tokens the two timed runs measured 19.051 and 18.880 ms/token with 9 steps for 47 decode tokens. The 1,019-token repeated-text case measured 14.885, 14.527 and 14.967 ms/token.

### Experimental eight-device layout

ENGRAM_MAPPED=1 with ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 places alternating Engram shards in registered host memory. This requires roughly 94 GiB of mapped host storage in addition to checkpoint storage. It is a capacity fallback. Use CHECK_ENGRAM=1 to compare lookup inputs, rows and WKV projections against the serial reference during the checked pass. Isolated lookup checks alone cannot certify model parity.

### Five native entries and limits of the comparison

The TP8 tail option is TAIL_TP8=1. The checked pass with CHECK_TAIL_TP8=1 compares the five full-vocabulary score vectors and winning IDs step by step against an unsharded projection of the same hidden input. The seven workers then run four entries each. Journal and embedding run on rank zero, which owns the active history. Adding a worker launch without a local consumer would not reproduce A5's replicated state.

| A5 stage | A3 native entry or source | Remaining difference |
|---|---|---|
| Journal and embedding | draft_start.asc | Owner reads on the leader. No replicated journal on workers. |
| Three Draft layers | draft_peer5 | Sharded expert, Q, WO and shared work with leader state. |
| Draft tail and Target input | chain5.asc | Optional 144-tile TP8 vocabulary and Markov reduction. Leader lookup and Target input. |
| Target | mixed.asc, target_mix.asc, index6.asc | Single leader launch for initial transition and 40 layers. Full-width K arithmetic. Some attention, HC and prefetch paths are experimental. |
| Verifier and Seed | verify_rank6.asc and generated restore code | Distributed vocabulary, leader commit. A5 overlap of seed with communication has not been demonstrated. |

The A3 extension targets dav-2201. A5 MX multiply, UB to L1 transfer and cumulative histogram instructions in the 3510 headers are unavailable in this target. A3 expands FP4 through Vector and stages BF16 panels in GM before Cube. Stable selection uses a histogram in UB. The scheduling, ownership and overlap differences above are software gaps. The graph is captured per rank. The first two rounds initialize the seed and bind buffers.

The eight-device short run used three prompts with five repeats each. The original mapped layout averaged 30.097 ms/token. Pipelining the projection measured 29.672. Adding TP8 tail measured 29.644 with 58 checked rounds. A separate 16-device run measured 30.054. Separate runs do not establish that a small difference is repeatable. The 16-device long baseline measured 25.497, 25.502 and 25.440 ms/token with 272 rounds for 999 decode tokens.

### Same-input A5 comparison

Run freeze once with the Flash tokenizer in the A3 container. Use exactly the same JSON file on both machines. Run capture on an A5 installation with the original compiled A5 operators and the same checkpoint. The capture command has only been tested with a simulated stream on A3. It has no effect on the A3 benchmark.

```sh
export PYTHONPATH=.
python3 csrc/a3/replay_k5.py freeze prompt.json
# A5
torchrun --standalone --nproc_per_node=8 csrc/a3/replay_k5.py capture prompt.json --output a5-trace.json
# A3
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ENGRAM_MAPPED=1 K5_PROMPT_IDS=prompt.json TAIL_TP8=1 CHECK_TAIL_TP8=1 TARGET_CLOCKS=1 PROFILE_K5=1 REPEATS=5 bash csrc/a3/native_k5.sh code > replay.log 2>&1
python3 csrc/a3/audit_context.py replay.log --require-clocks --require-tp-tail
python3 csrc/a3/replay_k5.py compare replay.log --output a5-trace.json
```

The probe reports elapsed intervals on one vector lane. They include waiting and overlapping work on other cores. PROFILE_K5 uses uncaptured leader events during the checked replay only. Timed repeats exclude score comparisons and interval probes. Logs predating the prompt digest can be compared with --reference in audit_context.py but cannot pass the same-input digest check.

### Final A3 measurements

The 8-device 16,384 + 1,000 run used revision 1addb61 with mapped Engram, TP8 tail, score checks and PROFILE_K5. TARGET_CLOCKS was off. The first diagnostic attempt failed on the missing timestamps in the terminal transition and is excluded. d4b077f corrects terminal accounting, tested with 1,029 + 48 on nine checked steps.

The five timed runs measured 24.818, 24.877, 24.766, 24.797 and 24.844 ms/token. The mean was 24.820 ms/token, 91.160 ms/step. All 272 checked steps passed. The output IDs and commit lengths matched the earlier 16-device log. No A5 capture was available. The two A3 configurations use different device layouts and software revisions.

f2308f1 batches remote Engram reads and uses all 36 vector workers in the TP8 tail. Short runs with CHECK_ENGRAM=1, TARGET_CLOCKS=1 and CHECK_TAIL_TP8=1 measured 39.919, 33.484 and 14.052 ms/token. The mean of 15 timed runs was 29.152. All 58 steps matched the TP8 baseline. This run used devices 8–15 while the other group was testing long inputs. Do not extrapolate this speedup to long contexts.

### Target pipeline, A3 Flash K=5

Build each listed revision before running its benchmark. The tests used devices 0–7 with mapped Engram, full-K serial reference, checked replay, then five timed decodes. The 1,029 + 96 case times 95 tokens. All five variants used the same input digest, 96 output IDs and 17 commit lengths. Each checked replay matched the TP8 tail scores and passed the state checks. Mean accepted drafts per step was 4.5882.

| Change from previous row | Kernel revision | Five TPOT measurements (ms/token) | Mean | ms/step |
|---|---|---|---:|---:|
| Starting point | 57f3f04 | 17.395, 17.362, 17.335, 17.401, 17.326 | 17.364 | 97.033 |
| Delay slot release wait until FP4 store | 858193f before the prefill timeout change | 17.452, 17.307, 17.300, 17.438, 17.307 | 17.361 | 97.016 |
| HC double buffering, longer host launch tolerance at prefill entry | e32c0ca | 17.645, 17.298, 17.289, 17.373, 17.358 | 17.393 | 97.194 |
| Shared gate/up and W2 staging, enable W2 TP8 | 90d39c9 | 16.087, 16.045, 16.064, 16.081, 16.038 | 16.063 | 89.764 |
| Paired merge and next-layer HC and Q/KV preload | 0b25b64 | 15.988, 16.203, 16.181, 16.082, 16.002 | 16.091 | 89.921 |

The shared row measures the combined change. The experiment cannot attribute the gain to prefetch alone. The HC and pipeline changes did not show a clear incremental gain on this input. The paired path skips HC preload when Engram needs the same L1 region. The 107 HC partials keep their reduction order. Each shared W2 shard owns 640 output columns and uses all 2,304 inputs.

To compare runtime switches on the current kernel, use the commands below. Earlier code changes remain compiled in all four modes. The local mode keeps W2 on the leader. The shared mode distributes W2. Pipeline also enables paired merge and prefetch. Local-pipeline uses the same prefetch path with W2 on the leader.

```sh
KERNEL_ONLY=1 bash csrc/a3/build.sh
CODE_CONTEXT=1029 OUTPUT_TOKENS=96 bash csrc/a3/target_pipeline.sh shared > shared.log 2>&1
CODE_CONTEXT=1029 OUTPUT_TOKENS=96 bash csrc/a3/target_pipeline.sh pipeline > pipe.log 2>&1
python3 csrc/a3/audit_context.py pipe.log --prefix 1029 --tokens 96 --require-tp-tail --reference shared.log
bash csrc/a3/target_pipeline.sh pipeline > long.log 2>&1
python3 csrc/a3/audit_context.py long.log --require-tp-tail
```

#### 16,384 + 1,000 on the same kernel (0b25b64)

Each row uses the same input as ring8clean. The TPOT denominator is 999. The leader W2 runs used PROFILE_K5=1 during the checked replay, as did ring8clean. Timed repeats all replayed the captured graphs. The checked replay and all timed runs matched 1,000 serial output IDs and all 272 commit lengths. The checked replay also verified the state and TP8 tail at every step. The acceptance was 2.6728 drafts per step.

| W2 | Paired merge and prefetch | Five TPOT measurements (ms/token) | Mean | ms/step |
|---|---|---|---:|---:|
| TP8 | on | 26.795, 26.788, 26.803, 26.864, 26.824 | 26.815 | 98.485 |
| TP8 | off | 26.799, 26.795, 26.858, 26.864, 26.888 | 26.841 | 98.581 |
| Leader | off | 24.824, 24.864, 24.827, 24.973, 24.923 | 24.882 | 91.387 |
| Leader | on | 24.873, 24.764, 24.905, 24.958, 24.801 | 24.860 | 91.306 |

For this long input, keep W2 on the leader. With paired merge and prefetch enabled, this lowered mean TPOT by 7.29% compared with TP8 W2. The 0.022 ms/token difference between leader modes is smaller than the run-to-run spread. The wrapper defaults to local-pipeline, the lowest measured mean in this matrix. The earlier ring8clean run at 1addb61 averaged 24.820 ms/token, so these changes do not establish an improvement over that revision. The short and long prompts have different acceptance traces. Do not extrapolate one prompt's TPOT to the other.

Reproduce the two leader runs sequentially. The profile measures uncaptured replay stages only.

```sh
PROFILE_K5=1 bash csrc/a3/target_pipeline.sh local > leader.log 2>&1
PROFILE_K5=1 bash csrc/a3/target_pipeline.sh local-pipeline > leader_pipe.log 2>&1
python3 csrc/a3/audit_context.py leader_pipe.log --require-tp-tail --reference leader.log
```

### 16-device Flash K5 schedule comparison

The A3 machine exposes 16 devices. Adjacent pairs (0,1) through (14,15)
have SIO links. The other pairs use HCCS_SW. Ranks 0 through 7 run the
captured compute graphs and devices 8 through 15 hold remote Engram rows.
TP16 would require a new expert partition, vocabulary layout and fences.
The full-K gate keeps the 8 x 288 activation channels in order before
each 640-column W2 product. A sum of rounded partial products still
fails the full-K state check. No reference tolerances were changed.

Run one job at a time inside the container after rebuilding the kernels.
Use a separate log for each invocation. All rows below use 1029 input
tokens and 96 output tokens, including the first prefill token. Five
timed replays follow a serial reference and a checked replay.
The measured trace has 17 rounds and 95 decoded tokens.

```sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export ENGRAM_MAPPED=0 CHECK_ENGRAM=1 TAIL_TP8=1 CHECK_TAIL_TP8=1
export PREFETCH_TP8=1 PAIR_MERGE=1 CODE_CONTEXT=1029 OUTPUT_TOKENS=96 REPEATS=5
bash csrc/a3/native_k5.sh code > base.log 2>&1
export TARGET_CLOCKS=1
TARGET_MATRIX=1 TARGET_HC_TP8=1 SHARED_W2_TP8=1 bash csrc/a3/native_k5.sh code > matrix.log 2>&1
TARGET_MATRIX=attention TARGET_HC_TP8=1 SHARED_W2_TP8=1 TARGET_QK_TP8=1 TARGET_PV_TP8=1 bash csrc/a3/native_k5.sh code > att.log 2>&1
TARGET_MATRIX=stages bash csrc/a3/native_k5.sh code > stages.log 2>&1
python csrc/a3/audit_target_matrix.py matrix.log --baseline base.log
python csrc/a3/audit_target_matrix.py att.log --baseline base.log --attention
python csrc/a3/audit_target_matrix.py stages.log --baseline base.log --stages
```

| Independent launch | Mean ms/token | Observation |
|---|---:|---|
| s16base | 17.321 | 45.14 GiB on the leader |
| TARGET_GATE_PUSH=1 | 17.345 | Push each activated shard to all ranks before the existing fence |
| TARGET_LOCAL_WEIGHTS=1 | 17.294 | Restore ten weight sets on the leader, +8.41 GiB |
| ENGRAM_PACKED=1 | 17.337 | Single 288-byte record, 26.31 vs 23.60 GiB per storage device |

| Target matrix | Mean ms/token |
|---|---:|
| Initial control | 16.003 |
| FP4_DOUBLE_UB | 15.977 |
| TARGET_HC_TP8 | 16.014 |
| SHARED_W2_TP8 | 15.967 |
| SHARED_W2_PIPE | 15.957 |
| HC_WARM_TWO | 16.025 |
| FP4_DOUBLE_UB + SHARED_W2_PIPE + HC_WARM_TWO | 15.890 |
| Disable paired merge | 16.040 |
| Disable paired merge and prefetch | 16.292 |
| Final control | 16.097 |

The attention sweep measured 15.947, 18.482, 19.265 and 15.917 for
control, PV, QK plus PV and control. The sweeps reserve optional device
buffers at startup, then change descriptors in place between schedules.
Compare each option to the controls in its own sweep. Process launches
and kernel rebuilds can change timings even with the same flags.

For cross-device validation, freeze a prefix longer than 1024 tokens.
The A5 capture replaces the engine's built-in base with the first 1024
frozen IDs and passes the remaining IDs to generate_stream. Earlier
captures could prepend the default base and should be regenerated.
Use --kv on capture and TRACE_KV=1 on a single A3 run to compare committed
KV rows per layer in logical position order. Probes run outside timed
replays. The CPU test covers base slicing, ring wrap, truncation rejection
and a forced discrepancy in layer 29. A real A5 trace is still required.

| Stage sweep (s16stages) | Mean ms/token |
|---|---:|
| First control | 17.451 |
| FP4_DOUBLE_UB + SHARED_W2_PIPE + HC_WARM_TWO | 17.217 |
| DRAFT_FP4_PIPE | 17.397 |
| TAIL_SINGLE_REDUCE | 17.417 |
| VERIFY_X_PIPE | 17.404 |
| Leader embedding replicas | 17.454 |
| Final control | 17.396 |

The four individual stage changes fall near the range of the controls.
The embedding test changes read ownership only. It retains the original
Journal updates. The verifier starts its input DMA earlier and still
selects the same commit length. The Draft tail elects one worker per
rank for the local maximum. The global maximum still runs on each lane.
The single-step graph reports five entries on rank 0 and four on each
other compute rank. The Target loop occupies one entry per compute rank.

To compare two A3 logs produced with TRACE_KV=1, run
`python csrc/a3/audit_context.py candidate.log --reference control.log --prefix 1029 --tokens 96 --compare-kv --require-tp-tail`.
This requires both prefix hashes, token lists, commit lengths and a
digest per layer per step. The comparison covers committed ring rows
only. It does not cover intermediate values before the KV write.

#### Independent binary and placement checks

Each row below starts a fresh process. Enable FP4_DOUBLE_UB=1,
SHARED_W2_PIPE=1, HC_WARM_TWO=1 and TARGET_CLOCKS=1 with the short
launch settings above. The HC prefetch is bypassed when the projection
is distributed. The W2 pipeline applies only on the local W2 path.

| Additional setting | Five runs (ms/token) | Mean |
|---|---|---:|
| None (s16combo) | 17.407, 17.271, 17.272, 17.258, 17.225 | 17.287 |
| TARGET_HC_TP8=1 | 16.347, 15.927, 15.907, 16.065, 15.907 | 16.031 |
| SHARED_W2_TP8=1, SHARED_W2_PIPE=0 | 15.954, 15.950, 16.189, 15.966, 15.948 | 16.001 |
| Before Draft, tail and verifier kernel edits (s16oldcombo) | 17.424, 17.182, 17.433, 17.224, 17.449 | 17.342 |

The W2 and earlier binary logs both passed --compare-kv against
s16combo, covering 17 x 40 digests. HC sharding was checked against
its serial state and the common output trace without saving KV hashes.
For the earlier binary test, build the same Target sources with the
previous chain5.asc, verify_rank6.asc and Draft FP4 load order.
The measured effect of that binary change is small compared with
the difference across placement settings. The first Target sweep
also reached 16.003 with both sets of weights allocated but both
distributed computations disabled. Timings cannot establish that
one sharded product alone accounts for the entire difference.

#### HC workspace and context length

s16reuse added HC_REUSE_WORKSPACE=1 to s16combo. Its five short
measurements were 15.943, 15.813, 16.018, 15.803 and 15.810 ms/token.
The mean was 15.877 ms/token and 88.727 ms/step. All 680 committed KV
digests matched s16combo. HC and W2 remain on the leader.

For the long comparison start a clean shell with the same 16 visible
devices and Engram, tail, prefetch and merge settings as above. Leave
TARGET_CLOCKS, TRACE_KV and TARGET_MATRIX unset. Set CODE_CONTEXT=16384,
OUTPUT_TOKENS=1000, REPEATS=5 and PROFILE_K5=1. Run each setting in its
own process. P means FP4_DOUBLE_UB=1 HC_WARM_TWO=1 SHARED_W2_PIPE=1.
R means HC_REUSE_WORKSPACE=1. H means TARGET_HC_TP8=1, which already
shares the HC buffers and bypasses HC_WARM_TWO.

| Log | Flags | Five TPOT measurements in ms | Mean | Mean ms/step | Target median ms |
|---|---|---|---:|---:|---:|
| s16baselong | none | 25.059, 24.936, 24.977, 24.905, 25.008 | 24.977 | 91.735 | 86.4049 |
| s16pipelong | P | 24.879, 24.769, 24.813, 24.916, 24.820 | 24.839 | 91.230 | 85.5921 |
| s16onlylong | R | 26.889, 26.960, 27.039, 26.922, 26.965 | 26.955 | 99.000 | 93.6091 |
| s16reuselong | P R | 26.792, 26.732, 26.665, 26.717, 26.729 | 26.727 | 98.163 | 92.8041 |
| s16hclong | P H | 26.771, 26.727, 26.716, 26.683, 26.789 | 26.737 | 98.200 | 92.8584 |

Target medians come from 270 uncaptured samples in the checked replay.
Timed graph replays exclude those probes. All five logs have identical
prefix hashes, output IDs and 272 commit lengths, with 727 accepted
drafts in 999 decode tokens. Tail score checks passed at every step.
Long runs did not record KV digests. Compare each to s16baselong with
python csrc/a3/audit_context.py candidate.log --reference s16baselong.log --require-tp-tail.

Prefer P for this long workload and P R for the short reproducer.
The long R penalty appears with and without P. The experiment does
not isolate a particular cache or address mapping mechanism. Each
configuration has one process with five replays. Leave defaults unchanged
until the small P gain is replicated across independent launches.

### A3 long context workspace, Query pipeline and placement (2026-12-28)

The following command reproduces the independent control (book8ctrl).
Build the updated target_mix kernel first with KERNEL_ONLY=1 bash csrc/a3/build.sh.
Run inside the 16-device container from /work.

```sh
HC_ALIAS_FIRST=1 QUERY_PIPE=1 PROFILE_K5=1 FP4_DOUBLE_UB=1 SHARED_W2_PIPE=1 HC_WARM_TWO=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 ENGRAM_MAPPED=0 CHECK_ENGRAM=1 TAIL_TP8=1 CHECK_TAIL_TP8=1 PREFETCH_TP8=1 PAIR_MERGE=1 CODE_CONTEXT=16384 OUTPUT_TOKENS=1000 REPEATS=5 bash csrc/a3/native_k5.sh code
```

For hcgraph2 replace HC_ALIAS_FIRST=1 QUERY_PIPE=1 with
TARGET_MATRIX=workspace SWEEP_QUERY=1. This keeps the captured graph
and allocation order fixed and edits the device descriptors between
checked replays. Each row has a checked replay and five timed replays.

| hcgraph2 | TPOT samples (ms/token) | Mean | Target median (ms/step, uncaptured) |
|---|---|---:|---:|
| control | 24.454, 24.516, 24.496, 24.522, 24.527 | 24.503 | 84.6522 |
| alias | 24.512, 24.515, 24.523, 24.458, 24.509 | 24.503 | 84.6771 |
| repeat control | 24.527, 24.553, 24.501, 24.539, 24.449 | 24.514 | 84.6527 |
| Query | 24.447, 24.355, 24.367, 24.408, 24.402 | 24.396 | 84.3665 |
| alias + Query | 24.361, 24.394, 24.397, 24.478, 24.423 | 24.411 | 84.3518 |

HC_ALIAS_FIRST shares the first layer's two scratch pointers across 40
layers after allocation. Keep HC_REUSE_WORKSPACE off. This avoids the
previous long slowdown in this run, retains the original allocations
and saves no reserved memory. The cause of the earlier preallocation
penalty remains unproven. QUERY_PIPE overlaps the next 64-column
weight panel with the current panel and alternates L0 operand slots,
preserving the order of all five K updates. Its small gain needs
replication across independent launches.

BOOKEND_16=1 adds a placement experiment to the control above. Preserve
SIO pairs and all TP8 vocabulary ranges. Keep Target and Draft on 0-7,
use 0-3 and 8-11 for the tail and 0-3 and 12-15 for verification.
Engram remains on 8-15. Use separate verifier barriers since those
workers can arrive during Target. The graph contains work on 16 devices
but the 40-layer trunk still uses eight. Test only with identity ordering
of the 16 visible devices on this host.

| Independent process | TPOT samples (ms/token) | Mean | Target median (ms/step, uncaptured) |
|---|---|---:|---:|
| book16a | 24.579, 24.524, 24.557, 24.577, 24.572 | 24.562 | 84.7568 |
| book8ctrl | 24.620, 24.522, 24.571, 24.598, 24.558 | 24.574 | 84.7233 |

A 0.012 ms/token difference falls within replay variation. Leave
placement and other experiments opt-in. All completed runs match the
input digest, generated token IDs and 272 commit boundaries of s16pipelong.
Tail checks passed for each step. No full KV digests were recorded.
Exclude hcgraph1 (import failure during editing).

```sh
d=a3_runtime/results/align
python3 csrc/a3/audit_target_matrix.py "$d/hcgraph2.log" --prefix 16384 --tokens 1000 --baseline "$d/s16pipelong.log" --query
for n in book16a book8ctrl; do
  python3 csrc/a3/audit_context.py "$d/$n.log" --reference "$d/s16pipelong.log" --require-tp-tail
done
```

### A3 101, 16-device routed experts in Target40

Run inside the resident16 container. Keep device IDs in physical order for
the SIO pair experiment. The recommended full-K split retains the primary
eight full tables for prefill and serial verification. In 6-row decode each
primary computes 160 of its 288 gate and up channels and 320 of its 640 down
channels. Its partner at rank +8 reads local FP4 bytes and scales for the
remaining 128 and 320 channels (about 15.56 GiB per partner). It writes
BF16 gated values directly to the primary and FP32 down columns to rank 0.
Every dot product retains the full K dimension and original accumulation
order. Attention, shared experts and Draft keep their existing placements.

```sh
export HC_ALIAS_FIRST=1 QUERY_PIPE=1 PROFILE_K5=1 FP4_DOUBLE_UB=1 SHARED_W2_PIPE=1 HC_WARM_TWO=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 ENGRAM_MAPPED=0 CHECK_ENGRAM=1 TAIL_TP8=1 CHECK_TAIL_TP8=1 PREFETCH_TP8=1 PAIR_MERGE=1 CODE_CONTEXT=16384 OUTPUT_TOKENS=1000 REPEATS=5
export TARGET_CLOCKS=1
MOE16=3 bash csrc/a3/native_k5.sh code
# Reproduce the seven schedules sharing a reference, prefix, weights and graph
MOE16=3 TARGET_MATRIX=expert bash csrc/a3/native_k5.sh code
d=a3_runtime/results/align
python3 csrc/a3/audit_target_matrix.py "$d/expert29.log" --expert --prefix 16384 --tokens 1000 --baseline "$d/fine29.log"
```

MOE16 defaults to 0. Set 1 for gate/up, 2 for down, 3 for both.
MOE16_SYNC defaults to flat. The sio option uses adjacent pairs and
only even ranks exchange HCCS arrival signals. The publish option also
replaces the input barrier with a single-producer notification.
MOE16_WARM_Q=1 preloads next-layer query panels on worker blocks 7–17
during route merge. These options are experimental. The matrix loads both
sets of extra weights even during the two single-stage ablations.

| Schedule | Five decode measurements (ms/token) | Mean |
|---|---|---:|
| fine29 prior binary, 8 expert ranks | 24.491 24.486 24.478 24.494 24.626 | 24.515 |
| full, flat | 22.579 22.440 22.440 22.412 22.432 | 22.461 |
| sio | 22.362 22.456 22.492 22.435 22.526 | 22.454 |
| publish | 22.474 22.470 22.493 22.512 22.474 | 22.485 |
| warm, publish + Q preload | 22.422 22.467 22.437 22.552 22.596 | 22.495 |
| warm, down only | 24.194 24.195 24.171 24.221 24.212 | 24.199 |
| warm, gate/up only | 23.598 23.610 23.570 23.619 23.549 | 23.589 |
| full, flat repeated | 22.496 22.544 22.567 22.527 22.682 | 22.563 |

All expert29 schedules matched the prefix digest, 1,000 token IDs and
272 commit boundaries from fine29. Each checked replay also verified ring
state, selected index and cache layers, and TP8 tail scores. No complete
KV digest was collected. Every replay advanced all 16 counters by 32,640
epochs (3 per layer). Only checked replays enable the cycle probes.
The first flat replay attributed 34.82% of leader AIV0 time to MoE + HC.
Within that region setup, input/plan, gate/up, exchange, down, retirement
and merge accounted for 8.02%, 4.78%, 42.27%, 25.65%, 17.36%, 0.48% and
1.45%. These intervals include waits and overlap with other engines.
The exchange interval includes local work imbalance. Neither the SIO
barrier nor query preload showed a clear benefit relative to run variation.

The same binary with MOE16=0 (control29) measured 24.622, 24.606,
24.589, 24.635 and 24.527 ms/token, averaging 24.596. Both flat groups
together averaged 22.512, an 8.47% reduction. Control gate/up, exchange
and down took 53.85%, 9.53% and 25.19% of its MoE + HC interval.
The independent control passed the same output and boundary comparison.

```sh
python3 csrc/a3/audit_context.py "$d/control29.log" --require-tp-tail --require-clocks --reference "$d/fine29.log"
```
