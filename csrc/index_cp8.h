#pragma once
#include "index_cp8_layout.h"

namespace tp41_cp8 {
// AIC splits must start on a whole block. The final 64-position microtile
// can be only partly visible. A stripe never crosses the owner's boundary.
struct Part { unsigned first, count; };
__aicore__ inline Part part(unsigned visible, unsigned rank) {
    const unsigned tiles = (visible + 127u) / 128u;
    const unsigned replicas = rank % 3u == 2u ? 2u : 3u;
    const unsigned slot = rank / 3u;
    const unsigned start = (tiles * slot / replicas) * 128u;
    const unsigned stop = (tiles * (slot + 1u) / replicas) * 128u;
    const unsigned end = ((visible + 63u) / 64u) * 64u;
    return {start, (stop < end ? stop : end) - start};
}

__aicore__ inline Part stripe(Part p, unsigned lane) {
    const unsigned tiles = p.count / 64u;
    const unsigned first = (tiles * lane / 32u) * 64u;
    return {p.first + first, (tiles * (lane + 1u) / 32u) * 64u - first};
}

// BF16 ordering codes of *visible* C1/C2 keys have exactly 16 bits. No
// float conversion and no local token/block truncation on the sender.
__simd_vf__ inline void pack(__ubuf__ uint16_t* dst, __ubuf__ uint32_t* src, unsigned n) {
    vector_bool m = asc_create_mask_b16(PAT_VL64);
    for (unsigned i = 0; i < n; i += 64u) {
        asc_storealign(dst + i, asc_pack_to_low(asc_loadalign(src + i)), m);
    }
}

__simd_vf__ inline void widen(__ubuf__ uint32_t* dst, __ubuf__ uint16_t* src, unsigned n) {
    vector_bool m = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask = asc_duplicate_scalar(65535u, m);
    for (unsigned i = 0; i < n; i += 64u) {
        vector_uint16_t x = asc_loadalign_unpack(src + i);
        asc_storealign(dst + i, asc_and(reinterpret_cast<vector_uint32_t&>(x), mask, m), m);
    }
}

__aicore__ inline __gm__ uint8_t* base(__gm__ uint32_t* win) {
    return reinterpret_cast<__gm__ uint8_t*>(win) + Base;
}

// Bidirectional per-peer epoch. Only one AIV sends and polls each pair.
// The epoch is independent of speculative position and is never reset
// between replays. A timeout is sticky, consumed by v41_check().
template<bool Ack>
__aicore__ inline void fence(__gm__ uint32_t** wins, unsigned rank, unsigned peer) {
    auto local = base(wins[rank]);
    auto remote = base(wins[peer]);
    auto state = (__ubuf__ uint32_t*)asc_get_phy_buf_addr(0);
    auto inbox = state + 8u;
    constexpr unsigned tag = Ack ? 16u : 8u;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)state, local + peer * Stripe, Stripe);
    asc_sync_pipe(PIPE_ALL);
    const unsigned epoch = state[0] + (Ack ? 0u : 1u);
    state[0] = epoch;
    asc_sync_pipe(PIPE_ALL);
    asc_copy_ub2gm_align(remote + (tag + rank) * Stripe, (__ubuf__ uint8_t*)state, Stripe);
    asc_sync_pipe(PIPE_ALL);
    unsigned tries = 0;
    for (; tries < V41_MTE_POLL_LIMIT; ++tries) {
        asc_copy_gm2ub_align((__ubuf__ uint8_t*)inbox, local + (tag + peer) * Stripe, Stripe);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
        if (inbox[0] == epoch) break;
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID3);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID3);
    }
    if (tries == V41_MTE_POLL_LIMIT) state[1] = tag;
    asc_sync_pipe(PIPE_ALL);
    asc_copy_ub2gm_align(local + peer * Stripe, (__ubuf__ uint8_t*)state, Stripe);
    asc_sync_pipe(PIPE_ALL);
}

__aicore__ inline void exchange(__gm__ uint32_t** wins, unsigned rank,
                               __gm__ int32_t* codes, unsigned visible, unsigned pad) {
    // AIC continues into the original WQ_B / WA preload while AIVs transfer.
    if ASC_IS_AIV {
        const unsigned pid = block_idx * 2u + asc_get_sub_block_id();
        const unsigned lane = pid & 31u;
        const unsigned half = pid >> 5u;
        const unsigned group = rank % 3u;
        const unsigned other = half + (half >= rank / 3u ? 1u : 0u);
        const unsigned peer = group + 3u * other;
        const unsigned row = group * 2u;
        auto wire = (__ubuf__ uint16_t*)asc_get_phy_buf_addr(0);
        auto wide = (__ubuf__ uint32_t*)asc_get_phy_buf_addr(4u * MaxLane);
        const uint64_t ctrl = asc_get_ctrl();
        asc_set_ctrl(ctrl & ~(1ULL << 49));
        asc_sync_pipe(PIPE_ALL);
        const Part mine = stripe(part(visible, rank), lane);
        auto src = (__gm__ uint32_t*)codes + (row + half) * pad + mine.first;
        auto dst = base(wins[rank]) + Control + lane * SlotBytes + half * mine.count * 2u;
        asc_copy_gm2ub_align(wide, src, mine.count * 4u);
        asc_sync_pipe(PIPE_ALL);
        pack(wire, wide, mine.count);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(dst, (__ubuf__ uint8_t*)wire, mine.count * 2u);
        ag_rendezvous_aiv_only();
        if (lane == 0u && peer < 8u) fence<false>(wins, rank, peer);
        ag_rendezvous_aiv_only();
        if (peer < 8u) {
            const Part p = stripe(part(visible, peer), lane);
            auto remote = base(wins[peer]) + Control + lane * SlotBytes;
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)wire, remote, p.count * 4u);
            asc_sync_pipe(PIPE_ALL);
            widen(wide, wire, 2u * p.count);
            asc_sync_pipe(PIPE_ALL);
            asc_copy_ub2gm_align((__gm__ uint32_t*)codes + row * pad + p.first,
                                 wide, 2u, p.count * 4u, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 pad * 4u, p.count * 4u);
        }
        ag_rendezvous_aiv_only();
        if (lane == 0u && peer < 8u) fence<true>(wins, rank, peer);
        ag_rendezvous_aiv_only();
        asc_set_ctrl(ctrl);
    }
}
}
