#pragma once

// Each descriptor lives in GM for the lifetime of the captured graph. Slots
// 0..30 follow the single-request host ABI, slot 31 is a live device cursor.
// All workspaces are request-local. Rendezvous protects reuse of the reduction
// windows and the per-core scratch between consecutive six-row tiles.
template<unsigned Merge, bool Overlap = false>
__global__ __mix__(1, 2) __schedmode__(1) void ag_normal_tiles(
        __gm__ uint64_t* table, unsigned batch, unsigned pos, unsigned ncp,
        unsigned stride, float eps, unsigned fp32, float hc_eps, float rms, unsigned rounds,
        unsigned rank, __gm__ uint32_t* w0, __gm__ uint32_t* w1,
        __gm__ uint32_t* w2, __gm__ uint32_t* w3, __gm__ uint32_t* w4, __gm__ uint32_t* w5,
        __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    asc_init();
    __gm__ uint32_t* wins[8] = {w0,w1,w2,w3,w4,w5,w6,w7};
    for (unsigned lane = 0; lane < batch; ++lane) {
        __gm__ uint64_t* p = table + lane * 32u;
#define AG_ADDR(type, i) reinterpret_cast<__gm__ type*>(p[i])
        ag_normal::run_fused_hc_mx8_body<Merge, true, true, Overlap>(
            AG_ADDR(uint8_t,0), AG_ADDR(uint8_t,1), AG_ADDR(uint8_t,2), AG_ADDR(uint8_t,3),
            AG_ADDR(uint8_t,4), AG_ADDR(uint8_t,5), AG_ADDR(uint8_t,6), AG_ADDR(uint8_t,7),
            AG_ADDR(uint8_t,8), AG_ADDR(uint8_t,9), AG_ADDR(uint8_t,10), AG_ADDR(uint8_t,11),
            AG_ADDR(float,12), AG_ADDR(float,13), AG_ADDR(float,14), AG_ADDR(uint8_t,15),
            AG_ADDR(bfloat16_t,16), AG_ADDR(float,17), AG_ADDR(bfloat16_t,18), AG_ADDR(uint8_t,19),
            AG_ADDR(float,20), AG_ADDR(float,21), AG_ADDR(float,22), AG_ADDR(float,23),
            AG_ADDR(float,24), AG_ADDR(bfloat16_t,25), nullptr, AG_ADDR(bfloat16_t,27),
            AG_ADDR(float,28), AG_ADDR(float,29), AG_ADDR(float,30), AG_ADDR(int32_t,31),
            pos, ncp, stride, 6u, eps, fp32, hc_eps, rms, rounds, 9u, rank, wins);
#undef AG_ADDR
        // Overlap requires disjoint per-lane storage. Each stripe is
        // revisited by the same AIV, preserving the original wire epochs.
        if constexpr (!Overlap) {
            if (lane + 1u < batch) ag_normal::rendezvous();
        }
    }
}

extern "C" int ag_run_normal_tiles(uint64_t* table, unsigned batch, unsigned pos,
        unsigned ncp, unsigned stride, unsigned merge, float eps, unsigned fp32,
        float hc_eps, float rms, unsigned rounds, unsigned rank, void** windows, aclrtStream stream) {
    if (!table || !windows || rank >= 8u || (batch != 2u && batch != 4u && batch != 8u)
            || merge > 1u || (ncp != 0u && ncp != 512u)) return -1;
    using W = uint32_t*;
#define AG_TILES(m) ag_normal_tiles<m><<<32, 0, stream>>>(table, batch, pos, ncp, stride, eps, fp32, \
        hc_eps, rms, rounds, rank, (W)windows[0], (W)windows[1], (W)windows[2], (W)windows[3], \
        (W)windows[4], (W)windows[5], (W)windows[6], (W)windows[7])
    if (merge) { AG_TILES(1u); } else { AG_TILES(0u); }
#undef AG_TILES
    return 0;
}

extern "C" int ag_run_normal_overlap(uint64_t* table, unsigned batch, unsigned pos,
        unsigned ncp, unsigned stride, unsigned merge, float eps, unsigned fp32,
        float hc_eps, float rms, unsigned rounds, unsigned rank, void** windows, aclrtStream stream) {
    if (!table || !windows || rank >= 8u || (batch != 2u && batch != 4u && batch != 8u)
            || merge > 1u || (ncp != 0u && ncp != 512u)) return -1;
    using W = uint32_t*;
#define AG_TILES(m) ag_normal_tiles<m,true><<<32, 0, stream>>>(table, batch, pos, ncp, stride, eps, fp32, \
        hc_eps, rms, rounds, rank, (W)windows[0], (W)windows[1], (W)windows[2], (W)windows[3], \
        (W)windows[4], (W)windows[5], (W)windows[6], (W)windows[7])
    if (merge) { AG_TILES(1u); } else { AG_TILES(0u); }
#undef AG_TILES
    return 0;
}
