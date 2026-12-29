#pragma once
// B1, T6, 32 AIC / 64 AIV only. One private workspace per persistent graph.
// Workspace is overwritten on EVERY L24, including a rollback to the same pos.
// Key records are BF16[128]. These are index keys, not latent KV values.
namespace ag_candidate {
constexpr unsigned Span = 1280; // largest contiguous stripe incl. tail and alignment
constexpr unsigned MaxBlocks = 4608; // 2*2048 winners and <=7 holes per AIV
constexpr unsigned ListBytes = 4096;
constexpr unsigned MaskBytes = 65536;
constexpr unsigned KeyBytes = 2u << 20;
constexpr unsigned TraceBytes = 28u << 20;
constexpr unsigned CodesBytes = 29u << 20;

// Encode one logical id and both local allowed bits as one word. Only one
// scalar copy per retained block. All GM writes use aligned UB sources.
__simd_vf__ inline void encode(__ubuf__ int32_t* raw, __ubuf__ uint32_t* counts,
        unsigned lo, unsigned end, unsigned n) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto m8 = asc_create_mask_b32(PAT_VL8);
    auto zero = asc_duplicate_scalar(int32_t(0), all);
    auto one = asc_duplicate_scalar(int32_t(1), all);
    auto lane = asc_arange(int32_t(0));
    auto stop = asc_duplicate_scalar(static_cast<int32_t>(end), all);
    for (unsigned j = 0; j < n; ++j) {
        vector_int32_t id = asc_add_scalar(lane, static_cast<int32_t>(lo + j * 64u), all);
        vector_int32_t flags = zero;
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            vector_int32_t f = asc_loadalign(raw + r * Span + j * 64u);
            vector_int32_t bit = asc_duplicate_scalar(static_cast<int32_t>(1u << r), all);
            flags = asc_add(flags, asc_select(bit, zero, asc_lt(zero, f, all)), all);
        }
        auto live = asc_and(asc_lt(zero, flags, all), asc_lt(id, stop, all), all);
        vector_int32_t value = asc_add(asc_shiftleft_scalar(id, 6, all), flags, all);
        asc_storealign(raw + j * 64u, asc_select(value, zero, live), all);
        asc_storealign((__ubuf__ int32_t*)counts + j * 8u,
            asc_reduce_sum(asc_select(one, zero, live), all), m8);
    }
}

__simd_vf__ inline void unpack(__ubuf__ int32_t* temp, __ubuf__ int32_t* compact, unsigned n) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto one = asc_duplicate_scalar(int32_t(1), all);
    for (unsigned j = 0; j < n; ++j) {
        vector_int32_t x = asc_loadalign(compact + j * 64u);
        asc_storealign(temp + j * 64u, asc_shiftright_scalar(x, 6, all), all);
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            asc_storealign(temp + (r + 1u) * Span + j * 64u, asc_and(x, one, all), all);
            x = asc_shiftright_scalar(x, 1, all);
        }
    }
}

__aicore__ inline void pack(__gm__ uint8_t* ws, __gm__ int32_t* allowed,
        __gm__ uint8_t* keys, unsigned pos, unsigned pad, unsigned row_lo) {
    // Each AIV owns a sorted, disjoint stripe of the logical block domain.
    // Exclude the last two blocks when partitioning. Both must belong to AIV63
    // so prefix padding never separates both local causal endpoints.
    const unsigned lane = block_idx * 2u + asc_get_sub_block_id();
    const unsigned count = (pos + row_lo + 9u) / 8u;
    const unsigned groups = (count - 2u) / 64u;
    const unsigned lo = ((groups * lane) / 64u) * 64u;
    const unsigned end = lane == 63u ? count : ((groups * (lane + 1u)) / 64u) * 64u;
    const unsigned vectors = (end - lo + 63u) / 64u;
    const unsigned stride = pad / 8u;
    __ubuf__ uint8_t* ub = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
    auto raw = (__ubuf__ int32_t*)ub;
    auto bits = (__ubuf__ uint32_t*)(ub + 32768u);
    auto temp = (__ubuf__ int32_t*)(ub + 40960u);
    auto scan = (__ubuf__ uint32_t*)(ub + 81920u);
    auto sizes = (__gm__ uint32_t*)ws;
    auto ids = (__gm__ int32_t*)(ws + ListBytes);
    auto masks = (__gm__ int32_t*)(ws + MaskBytes);

    for (unsigned r = 0; r < 2; ++r)
        asc_copy_gm2ub_align(raw + r * Span, allowed + (row_lo + r) * stride + lo, vectors * 256u);
    asc_sync_pipe(PIPE_ALL);
    auto compact = (__ubuf__ int32_t*)(ub + 86016u);
    encode(raw, scan, lo, end, vectors);
    asc_sync_pipe(PIPE_ALL);
    ag_win_bitmask64_u32_simd(bits, raw, vectors, 0, false);
    asc_sync_pipe(PIPE_ALL);
    unsigned kept = 0;
    for (unsigned j = 0; j < vectors; ++j) kept += scan[j * 8u];
    unsigned width = (kept + 7u) & ~7u;
    unsigned at = width - kept;
    for (unsigned i = 0; i < at; ++i) compact[i] = 0;
    for (unsigned j = 0; j < vectors; ++j) {
        uint64_t mask = *(__ubuf__ uint64_t*)(bits + j * 8u);
        while (mask) {
            const unsigned local = j * 64u + static_cast<unsigned>(__builtin_ctzll(mask));
            mask &= mask - 1;
            compact[at++] = raw[local];
        }
    }
    asc_sync_pipe(PIPE_ALL);
    if (width) unpack(temp, compact, (width + 63u) / 64u);
    const unsigned begin = 0;
    scan[0] = width;
    scan[1] = kept;
    asc_sync_pipe(PIPE_ALL);
    asc_copy_ub2gm_align(sizes + lane * 8u, scan, 32u);
    ag_rendezvous_aiv_only();
    asc_copy_gm2ub_align(scan, sizes, 2048u);
    asc_sync_pipe(PIPE_ALL);
    unsigned start = 0;
    for (unsigned j = 0; j < lane; ++j) start += scan[j*8u];
    if (width > 0) {
        asc_copy_ub2gm_align(ids + start, temp + begin, width * 4u);
        for (unsigned r = 0; r < 2; ++r)
            asc_copy_ub2gm_align(masks + (row_lo + r) * stride + start,
                temp + (r+1)*Span + begin, width * 4u);
    }
    if (lane == 63u) {
        scan[512] = (start + width - count) * 8u + pos;
        scan[513] = start + width;
        scan[514] = pos;
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(sizes + 512u, scan + 512u, 32u);
    }
    ag_rendezvous_aiv_only();
    // Rebalance the data transfer even if almost all candidates are at the tail.
    asc_copy_gm2ub_align(scan, sizes + 512u, 32u);
    asc_sync_pipe(PIPE_ALL);
    const unsigned tiles = scan[1] >> 3u;
    const unsigned first = (tiles * lane) / 64u;
    const unsigned last = (tiles * (lane+1u)) / 64u;
    if (last > first) {
        asc_copy_gm2ub_align(raw, ids + first * 8u, (last - first)*32u);
        asc_sync_pipe(PIPE_ALL);
        for (unsigned i = first; i < last; ++i) {
            const unsigned slot = i & 3u;
            auto buf = ub + 16384u + slot * 16384u;
            const event_t ev = static_cast<event_t>(slot);
            if (i >= first + 4u) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
            for (unsigned k = 0; k < 8; ++k) {
                const unsigned id = static_cast<unsigned>(raw[(i-first)*8u+k]);
                unsigned valid = pos + row_lo + 2u - id * 8u;
                valid = valid < 8u ? valid : 8u;
                asc_copy_gm2ub_align(buf + k*2048u, keys + id * 2048u, valid * 256u);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
            asc_copy_ub2gm_align(ws + KeyBytes + i * 16384u, buf, 16384u);
            if (i + 4u < last) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}
} // namespace ag_candidate
