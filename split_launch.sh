#!/usr/bin/env bash
# Run inside the A3 container from the repository root.
set -eu
d=${K7_RESULTS:-a3_runtime/results}
export ASCEND_RT_VISIBLE_DEVICES=${K7_DEVICES:-0,1,2,3,4,5,6,7} A3_CONTEXT=81920 A3_PREFILL_CHUNK=1024 K7_BATCH_PREFILL=1 K7_CACHE="$d/k7cache" PYTHONPATH=. QUIET_DECODE=1 K7_ROUNDS=5
mkdir -p "$K7_CACHE" "$d/batch7"
if (( !$# )); then set -- ax3 ax1 ax5 ax2 ax0 ax6 ax7 ax4; fi
for sample in "$@"; do
  prompt="$d/ax1229/$sample.json"
  test -s "$prompt"
  flags=()
  for stage in pre draft resident tp graph att2 both fabric8 journal8 native8 shard8 commit8 seed8 vs8 rotate7 mark7; do
    export K7_MARKOV7=0 K7_ROTATE7=0 K7_VERIFY_SEED8=0 K7_SEED8=0 K7_COMMIT8=0 K7_SHARD8=0 K7_JOURNAL8=0 K7_FABRIC8=0 K7_BOUNDARY_GRAPH=0 K7_ATTN_GRAPH=0
    case $stage in
      draft) flags+=(--draft-chain);;
      resident) flags+=(--resident-target40);;
      tp) flags+=(--target-tp8 --kernel-tp8-input);;
      graph) export K7_BOUNDARY_GRAPH=1;;
      att2) export K7_ATTN_GRAPH=1;;
      fabric8) export K7_ATTN_GRAPH=1 K7_FABRIC8=1;;
      journal8) export K7_BOUNDARY_GRAPH=1 K7_ATTN_GRAPH=1 K7_JOURNAL8=1;;
      native8|shard8|commit8|seed8|vs8|rotate7|mark7)
        [[ ${K7_ONLY:-} == "$stage" ]] || continue
        if [[ $stage != native8 ]]; then export K7_SHARD8=1; fi
        if [[ $stage == commit8 || $stage == seed8 ]]; then export K7_COMMIT8=1; fi
        if [[ $stage == seed8 ]]; then export K7_SEED8=1; fi
        if [[ $stage == vs8 || $stage == rotate7 || $stage == mark7 ]]; then export K7_SEED8=1 K7_COMMIT8=1 K7_VERIFY_SEED8=1; fi
        if [[ $stage == rotate7 || $stage == mark7 ]]; then export K7_ROTATE7=1; fi
        if [[ $stage == mark7 ]]; then export K7_MARKOV7=1; fi
        flags+=(--target-hc6 --target40-whole --target40-cursor --query-tp8)
        export K7_BOUNDARY_GRAPH=1 K7_JOURNAL8=1 ENGRAM_WKV6=1 DIRECT_LEADER=1
        export JOINT_TP8=1 WO_B_TP8=1 SHARED_GATE_TP8=1 WO_A_TP8=1 QUERY_TP8=1;;
      both) export K7_BOUNDARY_GRAPH=1 K7_ATTN_GRAPH=1;;
    esac
    if [[ -n ${K7_ONLY:-} && $stage != "$K7_ONLY" ]]; then continue; fi
    log="$d/batch7/$sample-$stage.log"
    if [[ -n ${K7_SAMPLES:-} ]]; then log="$d/batch7/multi-$stage.log"; fi
    if [[ ${K7_RESUME:-0} == 1 ]] && grep -qs '^K7 PASS ' "$log"; then continue; fi
    echo "$(date -Iseconds) $sample $stage"
    python -u "$d/split_runner.py" --tokens 129 --ignore-eos --prompt-ids "$prompt" \
      --cache-gib 24 --resident16 --dspark --draft-width 7 --draft-cache --hc-graph \
      --fp4-moe --expert-graph --fast-draft "${flags[@]}" >"$d/${RSI_LOG:-runner.log}" 2>&1 || { tail -15 "$d/${RSI_LOG:-runner.log}"; exit 1; }
exit; done;done
