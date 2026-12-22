#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")"
: "${NPU_LOCK_ID:?Set the authorized employee ID}"
[[ -r src/bench/megamla.py && -r run.sh ]] || {
    echo "Install submit.sh and run.sh beside the src directory. See bench/README.md." >&2
    exit 2
}
if [[ -n "${RESUME:-}" ]]; then
    [[ "$RESUME" =~ ^tpot41-[0-9-]+$ ]]
    for r in {0..7}; do
        test -s "$RESUME/prefix-$r.pt" || { echo "Missing rank $r checkpoint" >&2; exit 2; }
    done
    export LENGTHS="${LENGTHS:-131072}"
else
    export LENGTHS="${LENGTHS:-6144,16384,65536}"
fi
name="tpot41-$(date +%m%d%H%M%S)-$$"
echo "$name" > latest
echo "Submission: $name at $(date -Is)"
rc=0
/usr/local/bin/npu-lock run --id "$NPU_LOCK_ID" --name "$name" --timeout 900 --min-idle 8 -- bash "$PWD/run.sh" "$name" || rc=$?
echo "$rc" > "$name.exit"
echo "Exit: $rc at $(date -Is)"
exit "$rc"
