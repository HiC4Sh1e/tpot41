#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/a3_runtime"
if [ "${DRY_RUN:-0}" != 1 ]; then
    if docker inspect tpot41-a3 >/dev/null 2>&1 || ss -lnt | grep -q ':18949 '; then
        echo "Container tpot41-a3 or port 18949 already exists" >&2
        exit 1
    fi
    python3 idle.py
fi
mkdir -p trial
exec bash launch.sh
