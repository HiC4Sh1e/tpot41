#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec python3 start.py --host 127.0.0.1 --port 18888 \
    --model /mnt/weight/DeepSeek-V4.1-Flash-1017-w4a8-Ascend \
    --a3-url "${TPOT41_A3_URL:-http://127.0.0.1:18948}" "$@"
