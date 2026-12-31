#!/usr/bin/env bash
# Run inside the A3 container from the repository root.
set -eu
d=${K7_RESULTS:-a3_runtime/results}
# TPOT41 is allocated the first eight logical devices on A3.
export K7_DEVICES=${K7_DEVICES:-0,1,2,3,4,5,6,7}
if [[ "$K7_DEVICES" != 0,1,2,3,4,5,6,7 ]]; then
    echo "TPOT41 K7 requires devices 0-7, got $K7_DEVICES" >&2
    exit 2
fi
export ASCEND_RT_VISIBLE_DEVICES="$K7_DEVICES" A3_CONTEXT=81920 A3_PREFILL_CHUNK=1024 K7_BATCH_PREFILL=1 K7_CACHE="$d/k7cache" PYTHONPATH=. QUIET_DECODE=1 K7_ROUNDS=5
mkdir -p "$K7_CACHE" "$d/batch7"
if (( !$# )); then set -- ax3 ax1 ax5 ax2 ax0 ax6 ax7 ax4; fi
for sample in "$@"; do
  prompt="$d/ax1229/$sample.json"
  test -s "$prompt"
  flags=()
  for stage in pre draft resident tp graph att2 both fabric8 journal8 native8 shard8 commit8 seed8 vs8 rotate7 mark7 proj7 bridge7 anchor7 head7 bank7 full7 out7 hc7 span7 epi7 shared7 pick7 layer7 chain7 ring8 combo7 balance7 overlap7; do
    export K7_OVERLAP7=0 K7_BALANCE7=0 K7_RING8=0 K7_CHAIN7=0 K7_LAYER7=0 K7_PICK7=0 K7_SHARED7=0 K7_EPI7=0 K7_SPAN7=0 K7_HC7=0 K7_OUT7=0 K7_FULL7=0 K7_BANK7=0 K7_HEAD7=0 K7_ANCHOR7=0 K7_BRIDGE7=0 K7_PROJECT7=0 K7_MARKOV7=0 K7_ROTATE7=0 K7_VERIFY_SEED8=0 K7_SEED8=0 K7_COMMIT8=0 K7_SHARD8=0 K7_JOURNAL8=0 K7_FABRIC8=0 K7_BOUNDARY_GRAPH=0 K7_ATTN_GRAPH=0
    case $stage in
      draft) flags+=(--draft-chain);;
      resident) flags+=(--resident-target40);;
      tp) flags+=(--target-tp8 --kernel-tp8-input);;
      graph) export K7_BOUNDARY_GRAPH=1;;
      att2) export K7_ATTN_GRAPH=1;;
      fabric8) export K7_ATTN_GRAPH=1 K7_FABRIC8=1;;
      journal8) export K7_BOUNDARY_GRAPH=1 K7_ATTN_GRAPH=1 K7_JOURNAL8=1;;
      native8|shard8|commit8|seed8|vs8|rotate7|mark7|proj7|bridge7|anchor7|head7|bank7|full7|out7|hc7|span7|epi7|shared7|pick7|layer7|chain7|ring8|combo7|balance7|overlap7)
        [[ ${K7_ONLY:-} == "$stage" ]] || continue
        if [[ $stage != native8 ]]; then export K7_SHARD8=1; fi
        if [[ $stage == commit8 || $stage == seed8 ]]; then export K7_COMMIT8=1; fi
        if [[ $stage == seed8 ]]; then export K7_SEED8=1; fi
        if [[ $stage == vs8 || $stage == rotate7 || $stage == mark7 || $stage == proj7 || $stage == bridge7 || $stage == anchor7 || $stage == head7 || $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_SEED8=1 K7_COMMIT8=1 K7_VERIFY_SEED8=1; fi
        if [[ $stage == rotate7 || $stage == mark7 || $stage == proj7 || $stage == bridge7 || $stage == anchor7 || $stage == head7 || $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_ROTATE7=1; fi
        if [[ $stage == mark7 || $stage == proj7 || $stage == bridge7 || $stage == anchor7 || $stage == head7 || $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_MARKOV7=1; fi
        if [[ $stage == proj7 || $stage == bridge7 || $stage == anchor7 || $stage == head7 || $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_PROJECT7=1; fi
        if [[ $stage == bridge7 || $stage == anchor7 || $stage == head7 || $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_BRIDGE7=1; fi
        if [[ $stage == anchor7 || $stage == head7 || $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_ANCHOR7=1; fi
        if [[ $stage == head7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_HEAD7=1; fi
        if [[ $stage == bank7 || $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_BANK7=1; fi
        if [[ $stage == full7 || $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_FULL7=1; fi
        if [[ $stage == out7 || $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_OUT7=1; fi
        if [[ $stage == hc7 || $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_HC7=1; fi
        if [[ $stage == span7 || $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_SPAN7=1; fi
        if [[ $stage == ring8 || $stage == epi7 || $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_EPI7=1; fi
        if [[ $stage == shared7 || $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_SHARED7=1; fi
        if [[ $stage == pick7 || $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_PICK7=1; fi
        if [[ $stage == layer7 || $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_LAYER7=1; fi
        if [[ $stage == chain7 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_CHAIN7=1; fi
        if [[ $stage == ring8 || $stage == combo7 || $stage == balance7 || $stage == overlap7 ]]; then export K7_RING8=1; fi
        if [[ $stage == balance7 || $stage == overlap7 ]]; then export K7_BALANCE7=1; fi
        if [[ $stage == overlap7 ]]; then export K7_OVERLAP7=1; fi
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
    python -u csrc/a3/bench_spec7.py --tokens 129 --ignore-eos --prompt-ids "$prompt" \
      --cache-gib 24 --resident16 --dspark --draft-width 7 --draft-cache --hc-graph \
      --fp4-moe --expert-graph --fast-draft "${flags[@]}" >"$log" 2>&1 || { tail -15 "$log"; exit 1; }
    if [[ -n ${K7_SAMPLES:-} ]]; then
        python csrc/a3/report_spec7.py >"$d/batch7/report.$$.tmp"
        mv "$d/batch7/report.$$.tmp" "$d/batch7/report.json"
        python - "$d/batch7/report.json" "$stage" $K7_SAMPLES <<'PYMULTI'
import json, sys
with open(sys.argv[1]) as f:
    samples=json.load(f)["samples"]
for name in sys.argv[3:]:
    r=samples[name]["stages"][sys.argv[2]]
    print(name, r["accepted"], round(r["rate"],5), round(r["mean"],4), r["matched"])
    if not r["matched"]: raise SystemExit(1)
PYMULTI
        exit 0
    fi
    grep '^K7 PASS ' "$log"
    python csrc/a3/report_spec7.py >"$d/batch7/report.$$.tmp"
    mv "$d/batch7/report.$$.tmp" "$d/batch7/report.json"
    python - "$d/batch7/report.json" "$sample" "$stage" <<'PYREPORT'
import json, sys
with open(sys.argv[1]) as f:
    result = json.load(f)["samples"][sys.argv[2]]["stages"][sys.argv[3]]
print(f"accepted={result['accepted']} rate={result['rate']:.3%} mean_ms={result['mean']:.4f} matched={result['matched']}")
if not result['matched']:
    raise SystemExit("Mismatch against the original prompt reference")
PYREPORT
  done
done
