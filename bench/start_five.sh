#!/usr/bin/env bash
# One process per rank. The 40-layer descriptors bind their KV addresses once.
set -euo pipefail
cd "$(dirname "$0")/.."
export TPOT41_BACKEND=bisheng
export TPOT41_ACC_A5_OPS=
export TPOT41_MOE_MX4_DIRECT=1 TPOT41_DRAFT_MOE_MX4_DIRECT=1 TPOT41_MOE_MX8_SHARED=0
export TPOT41_FUSE_NORMAL_MOE=0 TPOT41_FUSE_NORMAL_CHAIN=0 TPOT41_FUSE_INDEXED_MOE=0
export TPOT41_FUSE_TARGET_40L=1 TPOT41_FUSE_DRAFT_LAYER=1 TPOT41_FUSE_DRAFT_CHAIN=1
export TPOT41_FUSE_BOOKEND_PAIRS=1 TPOT41_FUSE_VERIFIER_SEED=1 TPOT41_FUSE_DRAFT_TAIL_INPUT=1
export TPOT41_FUSE_TARGET_ROWS="${TPOT41_FUSE_TARGET_ROWS:-0}"
case "$TPOT41_FUSE_TARGET_ROWS" in
    0) target=fused_target_40l ;;
    1) target=fused_target_40l_rows ;;
    *) echo 'TPOT41_FUSE_TARGET_ROWS must be 0 or 1' >&2; exit 2 ;;
esac
for flag in "$@"; do
    if [[ "$flag" == --help || "$flag" == -h ]]; then exec python3 start.py --help; fi
done
for op in "$target" fused_draft_layer fused_bookend_pairs fused_normal_moe fused_indexed_moe; do
    if [[ ! -s "csrc/build/lib$op.so" ]]; then
        bash csrc/build.sh
        break
    fi
done
exec python3 start.py "$@"
