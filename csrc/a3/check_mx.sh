#!/bin/bash
# Compile only. A successful compile does not check numerical behavior.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for type in fp4x2_e2m1_t fp8_e4m3fn_t; do
cat >"$tmp/test.asc" <<EOF
#include "acl/acl.h"
#include "c_api/asc_simd.h"
__global__ __cube__ void probe(__gm__ float* out){
    asc_init();
    auto lhs = (__ca__ $type*)asc_get_phy_buf_addr(0u);
    auto rhs = (__cb__ $type*)asc_get_phy_buf_addr(0u);
    auto c = (__cc__ float*)asc_get_phy_buf_addr(0u);
    asc_mmad_mx(c,lhs,rhs,16,128,32,0,true,false,true);
    asc_sync_pipe(PIPE_ALL);
}
EOF
for arch in dav-2201 dav-3510; do
    if bisheng -std=c++17 -O3 -fPIC -c --npu-arch="$arch" -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/asc/include" "$tmp/test.asc" -o "$tmp/test.o" >"$tmp/log" 2>&1; then
        echo "$arch $type compiled"
    elif grep -q "undeclared identifier 'asc_mmad_mx'" "$tmp/log"; then
        echo "$arch $type asc_mmad_mx unavailable"
    else
        cat "$tmp/log" >&2
        exit 1
    fi
done
done
