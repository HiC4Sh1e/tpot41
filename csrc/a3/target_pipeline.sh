#!/usr/bin/env bash
# Run from the A3 container with /model mounted, after building this revision.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export ENGRAM_MAPPED=1 TAIL_TP8=1 CHECK_TAIL_TP8=1
export TARGET_HC_TP8=0 FP4_DOUBLE_UB=0
export REPEATS="${REPEATS:-5}"
case "${1:-local-pipeline}" in
    local) export SHARED_W2_TP8=0 PREFETCH_TP8=0 PAIR_MERGE=0 ;;
    shared) export SHARED_W2_TP8=1 PREFETCH_TP8=0 PAIR_MERGE=0 ;;
    local-pipeline) export SHARED_W2_TP8=0 PREFETCH_TP8=1 PAIR_MERGE=1 ;;
    pipeline) export SHARED_W2_TP8=1 PREFETCH_TP8=1 PAIR_MERGE=1 ;;
    *) echo "usage: bash csrc/a3/target_pipeline.sh [local|local-pipeline|shared|pipeline]" >&2; exit 2 ;;
esac
exec bash csrc/a3/native_k5.sh code
