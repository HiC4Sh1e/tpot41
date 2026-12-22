#!/usr/bin/env bash
# Run via npu-lock run only. The submit script supplies the unique name.
set -euo pipefail
cd "$(dirname "$0")"
name="${1:?need unique job name}"
[[ "$name" =~ ^tpot41-[0-9a-z-]+$ ]]
mkdir "$name"
exec > >(tee -a "$name/task.log") 2>&1
date -Is
model=${TPOT_MODEL_DIR:?set TPOT_MODEL_DIR}
image=${TPOT_IMAGE:?set TPOT_IMAGE}
test -r "$model/inference/config.json"
[[ $(find src/csrc/build -name '*.so' | wc -l) == 11 ]]
# Match the 950DT container runtime. Keep inputs read-only.
cleanup() {
    if [[ -s "$name/cid" ]]; then
        cid=$(cat "$name/cid")
        if docker container inspect "$cid" &>/dev/null; then docker stop -t 20 "$cid" || true; fi
    fi
    date -Is
}
trap cleanup EXIT
trap 'exit 143' TERM INT
resume_args=()
if [[ -n "${RESUME:-}" ]]; then
    [[ "$RESUME" =~ ^tpot41-[0-9-]+$ && -s "$RESUME/prefix-7.pt" ]]
    resume_args=(-v "$PWD/$RESUME":/resume:ro)
fi
docker run --rm --init --name "$name" --cidfile "$PWD/$name/cid" --network host \
    --privileged --shm-size=8g --ulimit memlock=-1:-1 --ulimit core=0:0 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$model":/model:ro -v "$PWD/src":/work/src:ro \
    -v "$PWD/$name":/work/out -w /work/src \
    -e LENGTHS -e MODES -e STEPS -e REPS -e RESUME -e MEGAMLA_DEVICE_CLOCK "${resume_args[@]}" \
    -e ASCEND_WORK_PATH=/tmp/ascend-work -e RESULTS=/work/out -e PYTHONDONTWRITEBYTECODE=1 \
    -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=180 -e OMP_NUM_THREADS=4 \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    "$image" timeout -k 25s 805s bash -ec '
        for try in 1 2 3; do
            if python3 -uc "import torch,torch_npu; n=torch.npu.device_count(); print(\"NPU count\",n); assert n==8; torch.npu.set_device(0); print(torch.npu.get_device_name(0))"; then
                exec python3 -u /work/src/bench/megamla.py
            fi
            sleep 8
        done
        exit 3'
