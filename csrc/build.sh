#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

BACKEND="${TPOT41_BACKEND:-bisheng}"
OPS_FILTER=""
CLI_DEFINES=()
FORWARD_ARGS=()

add_define() {
    local item="$1"
    local name="${item%%=*}"
    local val="1"
    if [[ "$item" == *=* ]]; then
        val="${item#*=}"
    fi
    local updated=0
    local i
    for ((i = 0; i < ${#CLI_DEFINES[@]}; ++i)); do
        if [[ "${CLI_DEFINES[$i]%%=*}" == "$name" ]]; then
            CLI_DEFINES[$i]="${name}=${val}"
            updated=1
            break
        fi
    done
    if [[ "$updated" -eq 0 ]]; then
        CLI_DEFINES+=("${name}=${val}")
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            if [[ $# -lt 2 ]]; then
                echo "error: --backend requires an argument (bisheng|acc-a5)" >&2
                exit 2
            fi
            BACKEND="$2"
            shift 2
            ;;
        --backend=*)
            BACKEND="${1#--backend=}"
            shift
            ;;
        --strict-exact)
            add_define "V41_STRICT_EXACT=1"
            FORWARD_ARGS+=("--strict-exact")
            shift
            ;;
        --define)
            if [[ $# -lt 2 ]]; then
                echo "error: --define requires NAME=VAL" >&2
                exit 2
            fi
            add_define "$2"
            FORWARD_ARGS+=("--define" "$2")
            shift 2
            ;;
        --define=*)
            add_define "${1#--define=}"
            FORWARD_ARGS+=("$1")
            shift
            ;;
        -D)
            if [[ $# -lt 2 ]]; then
                echo "error: -D requires NAME[=VAL]" >&2
                exit 2
            fi
            add_define "$2"
            FORWARD_ARGS+=("-D$2")
            shift 2
            ;;
        -D*)
            add_define "${1#-D}"
            FORWARD_ARGS+=("$1")
            shift
            ;;
        --ops)
            if [[ $# -lt 2 ]]; then
                echo "error: --ops requires a comma-separated operator list" >&2
                exit 2
            fi
            OPS_FILTER="$2"
            FORWARD_ARGS+=("--ops" "$2")
            shift 2
            ;;
        --ops=*)
            OPS_FILTER="${1#--ops=}"
            FORWARD_ARGS+=("$1")
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: build.sh [--backend bisheng|acc-a5] [--strict-exact] [-DV41_...=...] [--define NAME=VAL] [--ops op1,op2] [acc-a5 extra args...]

Options:
  --backend bisheng|acc-a5   Select compiler backend (default: $TPOT41_BACKEND or bisheng).
  --strict-exact             Preset -DV41_STRICT_EXACT=1 (locks all un-overridden switches
                             to strict bit-exact zero-loss values: 0/5/0/0).
  -DNAME[=VAL]               Define a compile-time preprocessor macro (repeatable).
  --define NAME[=VAL]        Same as -DNAME[=VAL] (repeatable; CLI overrides env vars).
  --ops op1,op2,...          Build only the listed operators (works for both bisheng & acc-a5).

Compile-time switches (precedence: CLI > env vars > csrc/v41_config.h defaults):
  V41_STRICT_EXACT       0 (default perf) | 1 (strict bit-exact preset)
  V41_MOE_AR_WIRE        2 (MXFP8 32KiB PUSH, default) | 1 (BF16 60KiB PUSH) | 0 (FP32 PULL64, strict)
  V41_TARGET_MX4_K       3 (default) | 1 | 2 | 5 (lossless A8W4, strict)
  V41_LM_HEAD_PREC       1 (MXFP8 85MB, default) | 0 (BF16 165MB, strict)
  V41_KV_FP8             1 (Per-Token FP8 544B/tok + E4M3 Cube, default) | 0 (BF16, strict)
  V41_CUT2B_WOB_OVERLAP  1 (WoB Wave-0 -> Split-K Gate+ShUp overlap, default) | 0 (strict)
  V41_CUT2A1_W2_DUAL     0 (default) | 1 (Dual-Wave Column-Split W2 A/B; auto-guarded K>=3 & AR>=1)

Examples:
  bash csrc/build.sh --backend acc-a5
  bash csrc/build.sh --backend acc-a5 --strict-exact
  bash csrc/build.sh --backend bisheng -DV41_LM_HEAD_PREC=0 -DV41_TARGET_MX4_K=5
  V41_STRICT_EXACT=1 bash csrc/build.sh --backend acc-a5 --ops moe,vocab,epilogue,input,fused_bookend_pairs
  V41_LM_HEAD_PREC=1 bash csrc/build.sh --backend bisheng --define V41_TARGET_MX4_K=3
EOF
            exit 0
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

case "${BACKEND}" in
    acc-a5|acc_a5|acca5)
        PY="${PYTHON3:-$(command -v python3 || echo python3)}"
        exec "$PY" "$DIR/build_acc_a5.py" "${FORWARD_ARGS[@]}"
        ;;
    bisheng|"")
        ;;
    *)
        echo "error: unsupported backend '$BACKEND' (expected 'bisheng' or 'acc-a5')" >&2
        exit 2
        ;;
esac

# Resolve V41 compile-time defines (CLI overrides env, env overrides v41_config.h defaults)
RESOLVED_DEFS=()
set_resolved_def() {
    local item="$1"
    local name="${item%%=*}"
    local val="1"
    if [[ "$item" == *=* ]]; then
        val="${item#*=}"
    fi
    local updated=0
    local i
    for ((i = 0; i < ${#RESOLVED_DEFS[@]}; ++i)); do
        if [[ "${RESOLVED_DEFS[$i]%%=*}" == "$name" ]]; then
            RESOLVED_DEFS[$i]="${name}=${val}"
            updated=1
            break
        fi
    done
    if [[ "$updated" -eq 0 ]]; then
        RESOLVED_DEFS+=("${name}=${val}")
    fi
}
for _v in V41_STRICT_EXACT V41_MOE_AR_WIRE V41_TARGET_MX4_K V41_LM_HEAD_PREC V41_KV_FP8 V41_CUT2B_WOB_OVERLAP V41_CUT2A1_W2_DUAL V41_DRAFT_MOE_AR_WIRE; do
    if [[ -n "${!_v:-}" ]]; then
        set_resolved_def "${_v}=${!_v}"
    fi
done
for _d in "${CLI_DEFINES[@]}"; do
    set_resolved_def "$_d"
done
V41_DEFINE_FLAGS=()
for _d in "${RESOLVED_DEFS[@]}"; do
    V41_DEFINE_FLAGS+=("-D${_d}")
done
echo "[build.sh] backend=bisheng defines: ${V41_DEFINE_FLAGS[*]:-(v41_config.h defaults)}"

OUT="$DIR/build"
mkdir -p "$OUT"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    if [[ -n "${ASCEND_TOOLKIT_HOME:-}" && -x "${ASCEND_TOOLKIT_HOME}/bin/bisheng" ]]; then
        export ASCEND_HOME_PATH="$(cd "${ASCEND_TOOLKIT_HOME}" && pwd)"
    elif command -v bisheng >/dev/null 2>&1; then
        export ASCEND_HOME_PATH="$(cd "$(dirname "$(command -v bisheng)")/.." && pwd)"
    else
        for cand in \
            "/usr/local/Ascend/cann" \
            /usr/local/Ascend/cann-* \
            "/usr/local/Ascend/ascend-toolkit/latest"
        do
            if [[ -x "$cand/bin/bisheng" ]]; then
                export ASCEND_HOME_PATH="$(cd "$cand" && pwd)"
                break
            fi
        done
    fi
fi

ASC="${ASCEND_HOME_PATH:?ASCEND_HOME_PATH not found; please source set_env.sh or set ASCEND_HOME_PATH}"
CC="${BISHENG:-$ASC/bin/bisheng}"

ASC_INC=(-I"$DIR" -I"$ASC/include" -I"$ASC/include/hccl" -I"$ASC/include/ascendc")
for sub in \
    "$ASC/asc/include" \
    "$ASC/asc" \
    "$ASC/aarch64-linux/asc/include" \
    "$ASC/aarch64-linux/asc" \
    "$ASC/aarch64-linux/include" \
    "$ASC/x86_64-linux/asc/include" \
    "$ASC/x86_64-linux/asc" \
    "$ASC/x86_64-linux/include"
do
    [[ -d "$sub" ]] && ASC_INC+=(-I"$sub")
done

COMMON_FLAGS=(-std=c++17 -fPIC -shared --npu-arch=dav-3510 -DASCENDC_DUMP=0 "${V41_DEFINE_FLAGS[@]}")
MTE_FLAGS=(-DV41_MTE_BLOCKS=16 -DV41_MTE_BANKS=2 -DV41_MTE_POLL_LIMIT=8388608)
HCCL_LIBS=(-L"$ASC/lib64" -lhccl -lascendcl)
[[ -e "$ASC/lib64/libhcomm.so" ]] && HCCL_LIBS+=(-lhcomm)
[[ -e "$ASC/lib64/libc_sec.so" ]] && HCCL_LIBS+=(-lc_sec)
ACL_LIBS=(-L"$ASC/lib64" -lascendcl)

# Per-operator bisheng optimization flags (loaded from bisheng_profiles.json with built-in fallback).
# Override per operator via TPOT41_BISHENG_FLAGS_<OP_NAME> (e.g. TPOT41_BISHENG_FLAGS_fused_target_40l="-O2").
BISHENG_PROFILES="$DIR/bisheng_profiles.json"
resolve_op_flags() {
    local name="$1"
    local env_var="TPOT41_BISHENG_FLAGS_${name}"
    if [[ -n "${!env_var:-}" ]]; then
        echo "${!env_var}"
        return 0
    fi
    if [[ -f "$BISHENG_PROFILES" ]] && command -v python3 >/dev/null 2>&1; then
        python3 - "$BISHENG_PROFILES" "$name" <<'PY' 2>/dev/null && return 0
import json, sys
cfg = json.load(open(sys.argv[1]))
op = cfg.get("operators", {}).get(sys.argv[2], {})
flags = op.get("opt_flags", cfg.get("default_opt_flags", ["-O2"]))
print(" ".join(flags))
PY
    fi
    case "$name" in
        fused_target_40l|super_target_pair_b) echo "-O3 -fno-unroll-loops" ;;
        fused_draft_layer) echo "-O3" ;;
        super_draft_pair_a) echo "-O3 -fno-builtin" ;;
        *) echo "-O2" ;;
    esac
}

build_one() {
    local name="$1"; shift
    local so="$OUT/lib${name}.so"
    local log="$OUT/${name}.log"
    local op_flags_str
    op_flags_str="$(resolve_op_flags "$name")"
    # shellcheck disable=SC2206
    local op_flags=($op_flags_str)
    if "$CC" "${COMMON_FLAGS[@]}" "${op_flags[@]}" "${ASC_INC[@]}" "$@" -o "$so.tmp" >"$log" 2>&1 && [[ -s "$so.tmp" ]]; then
        mv "$so.tmp" "$so"
        echo "  [OK] lib${name}.so ($(wc -c < "$so") bytes) [${op_flags_str}]"
    else
        echo "  [FAIL] lib${name}.so [${op_flags_str}] (see $log)" >&2
        head -n 40 "$log" >&2
        rm -f "$so.tmp"
        return 1
    fi
}

should_build_op() {
    local name="$1"
    if [[ -z "$OPS_FILTER" ]]; then
        return 0
    fi
    [[ ",${OPS_FILTER}," == *",${name},"* ]]
}

pids=()
should_build_op moe                 && { build_one moe          "${MTE_FLAGS[@]}" "$DIR/moe_host.cpp" "$DIR/moe.asc" "${HCCL_LIBS[@]}" & pids+=($!); }
should_build_op draft_ffn           && { build_one draft_ffn    "${MTE_FLAGS[@]}" "$DIR/draft_ffn_host.cpp" "$DIR/draft_ffn.asc" "${HCCL_LIBS[@]}" & pids+=($!); }
should_build_op input               && { build_one input        "${MTE_FLAGS[@]}" "$DIR/input.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op attn_normal         && { build_one attn_normal  "$DIR/attn_normal.asc"  "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op attn_indexed        && { build_one attn_indexed "$DIR/attn_indexed.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op draft_attn          && { build_one draft_attn   "$DIR/draft_attn.asc"   "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op epilogue            && { build_one epilogue     "$DIR/epilogue.asc"     "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op spec                && { build_one spec         "$DIR/spec.asc"         "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op vocab               && { build_one vocab        "$DIR/vocab.asc"        "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op comm                && { build_one comm         "$DIR/comm.asc"         "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op fused_normal_moe    && { build_one fused_normal_moe "${MTE_FLAGS[@]}" "$DIR/fused_normal_moe.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op fused_indexed_moe   && { build_one fused_indexed_moe "${MTE_FLAGS[@]}" "$DIR/fused_indexed_moe.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op fused_target_40l    && { build_one fused_target_40l "${MTE_FLAGS[@]}" "$DIR/fused_target_40l.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op fused_draft_layer   && { build_one fused_draft_layer "${MTE_FLAGS[@]}" "$DIR/fused_draft_layer.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op fused_bookend_pairs && { build_one fused_bookend_pairs "${MTE_FLAGS[@]}" "$DIR/fused_bookend_pairs.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op super_draft_pair_a  && { build_one super_draft_pair_a "${MTE_FLAGS[@]}" "$DIR/super_draft_pair_a.asc" "${ACL_LIBS[@]}" & pids+=($!); }
should_build_op super_target_pair_b && { build_one super_target_pair_b "${MTE_FLAGS[@]}" "$DIR/super_target_pair_b.asc" "${ACL_LIBS[@]}" & pids+=($!); }

rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
exit "$rc"
