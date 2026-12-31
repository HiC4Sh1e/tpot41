#!/usr/bin/env bash
# Run inside the 16-device container with /model mounted.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=".:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export CHECK_FP32_HEAD=1 CHECK_EMBED=1 PROFILE_DRAFT=1
export REPEATS="${REPEATS:-3}"
backend=(--target-tp8)
if [[ "${PURE_TP8:-0}" == 1 ]]; then backend=(--symmetric-tp8 --pure-tp8); fi
if [[ "${QUERY_TP8:-0}" == 1 ]]; then backend+=(--query-tp8); fi
exec python -u csrc/a3/bench_verify6.py --resident16 \
    --engram-tp8 \
    --engram-chain \
    --verifier-mx \
    --verifier-peer \
    --verifier-finish \
    --verifier-input \
    --embed-tp8 \
    --device-cursor \
    --cache-gib 24 \
    --hc-graph \
    --expert-graph \
    --fp4-moe \
    --dspark \
    --draft-cache \
    --fast-draft \
    --fused-draft-tail \
    --prompt '中国的首都是' \
    --head-chain5 \
    --draft-chain \
    --fused-vocab-seed \
    --target-hc6 \
    --target40-boundary \
    --vocab-tp8 \
    --resident-target40 \
    --target40-projections \
    --target40-whole \
    "${backend[@]}" \
    --kernel-tp8-input \
    --target40-loop \
    --target40-transition \
    --target40-w2 \
    --target40-cursor \
    --tokens "${OUTPUT_TOKENS:-48}"
