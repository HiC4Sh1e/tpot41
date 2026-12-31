#!/usr/bin/env bash
# Flash full-K correctness gate + timed K=5 repeats. Run in the A3 container.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DRAFT_SHARD_LOAD=1 STEP_GRAPH=1 DEVICE_STEP=1 ENGRAM_WKV6=1 DIRECT_LEADER=1
export DIRECT_TARGET_INPUT=1 DIRECT_CURSOR=1 REUSE_STEP=1 DRAFT_ROUTED_TP8=1
export DRAFT_SHARED_TP8=1 DRAFT_OUTPUT_TP8=1 DRAFT_QUERY_TP8=1 JOINT_TP8=1
export WO_B_TP8=1 SEED_APPEND6=1 DRAFT_LIVE5=1 VERIFY_SEED_ALL6=1 SEED_ALL6=1
export SEED_NORM6=1 SEED_KV6=1 DRAFT_WO5=1 QUERY_TP8=1 DRAFT_MOE_HC=1
export CHECK_STATE=1 SHARED_GATE_TP8=1 WO_A_TP8=1
export REPEATS="${REPEATS:-5}"
if [[ "${SHARED_K288:-0}" == 1 ]]; then
    echo "K288 changes the full-K reference" >&2
    exit 2
fi
case "${1:-short}" in
    short) ;;
    code)
        export CACHE_PREFIX=1 QUIET_DECODE=1
        export CODE_CONTEXT="${CODE_CONTEXT:-16384}" OUTPUT_TOKENS="${OUTPUT_TOKENS:-1000}"
        export A3_CONTEXT=$(( (CODE_CONTEXT + OUTPUT_TOKENS + 5 + 255) / 256 * 256 ))
        ;;
    *) echo "usage: bash csrc/a3/native_k5.sh [short|code]" >&2; exit 2 ;;
esac
exec bash csrc/a3/parity_k5.sh
