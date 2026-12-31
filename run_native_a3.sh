#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name=${A3_CONTAINER:-tpot41-a3-dev}
for arg in "$@"; do
    if [[ "$arg" == --resident16 || "$arg" == --resident-test ]]; then
        name=${A3_CONTAINER:-tpot41-a3-16}
        A3_DEVICE=${A3_DEVICE:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
    fi
done
if ! docker container inspect "$name" >/dev/null 2>&1; then
    docker run -d --runtime ascend -e ASCEND_VISIBLE_DEVICES="${A3_DEVICE:-0}" \
        --name "$name" --network none -v "$PWD:/work" \
        -v "${A3_MODEL:-/mnt/weight/DeepSeek-V4.1-Flash-1214}:/model:ro" \
        -w /work --entrypoint bash quay.io/ascend/vllm-ascend:deepseek-v4.1-flash-a3 \
        -c 'sleep infinity'
fi
root=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$name")
[[ "$root" == "$PWD" ]] || { echo "Unexpected /work mount: $root" >&2; exit 1; }
if [[ $(docker inspect -f '{{.State.Running}}' "$name") != true ]]; then docker start "$name"; fi
exec docker exec -w /work "$name" bash -lc '
set -eu
if [[ csrc/a3/attention.asc -nt csrc/a3/build/libspec_a3.so || csrc/a3/direct.asc -nt csrc/a3/build/libspec_a3.so || csrc/a3/fused_moe.asc -nt csrc/a3/build/libspec_a3.so || csrc/a3/mx.asc -nt csrc/a3/build/libspec_a3.so || ! -f csrc/a3/build/packed.so || csrc/a3/packed.cpp -nt csrc/a3/build/packed.so || ! -f csrc/a3/build/libspec_a3.so || ! -f csrc/a3/build/unpack.so ]] ||
   [[ csrc/a3/sink.asc -nt csrc/a3/build/libspec_a3.so || csrc/a3/gather.asc -nt csrc/a3/build/libspec_a3.so || csrc/spec.asc -nt csrc/a3/build/libspec_a3.so || csrc/a3/port.py -nt csrc/a3/build/libspec_a3.so ||
      csrc/a3/unpack.cpp -nt csrc/a3/build/unpack.so || csrc/a3/build.sh -nt csrc/a3/build/unpack.so ]]; then
    bash csrc/a3/build.sh
fi
if [[ ${1:-} == --resident-test ]]; then exec env PYTHONPATH=. python -u csrc/a3/check_resident.py; fi
if [[ ${1:-} == --self-test ]]; then exec env PYTHONPATH=. python -u csrc/a3/test.py; fi
exec python -u -m engine.a3_stream "$@"
' bash "$@"
