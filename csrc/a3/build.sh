#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
python3 port.py >build/spec_a3.asc
cat gather.asc sink.asc fused_moe.asc direct.asc index6.asc target_mix.asc engram6.asc mixed.asc attention.asc verify_rank6.asc >>build/spec_a3.asc
bisheng -std=c++17 -O3 -fPIC -shared --npu-arch=dav-2201 -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/asc/include" build/spec_a3.asc -L"$ASCEND_HOME_PATH/lib64" -lascendcl -o build/libspec_a3.so.new
mv -f build/libspec_a3.so.new build/libspec_a3.so
if [[ ${KERNEL_ONLY:-0} == 1 ]]; then exit 0; fi
g++ -std=c++17 -O3 -fopenmp -fPIC -shared unpack.cpp -o build/unpack.so
g++ -std=c++17 -march=armv8.2-a+bf16 -O3 -fopenmp -fPIC -shared packed.cpp -o build/packed.so
