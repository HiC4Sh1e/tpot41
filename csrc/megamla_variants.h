#pragma once
// The experimental kernels support 16-head pairing, local/sharded index
// selection and device clocks. Keep their layouts out of the 40-layer ABI.
namespace ml_reduce {

constexpr unsigned kWorld = 8;
constexpr unsigned kLanes = 16;          // 16 AIV lanes total (8 per wave in Split-N)
constexpr unsigned kSlotWords = 8;       // 32B DMA granule per writer
constexpr unsigned kTableWords = kWorld * kSlotWords; // 64 uint32 = 256B per bank per lane
constexpr unsigned kFlagsWords = 2 * kLanes * kTableWords; // 2 banks * 16 lanes * 64 = 2048 words (8 KiB)
constexpr unsigned kMaxRows = 9;
constexpr unsigned kRow = 5120;
// Stride per lane matches tpot_mte::kSlice (2880 uint32 words) so bank 0/1 never collide
// when sharing DirectReduce windows with mega_tp8 FP32-wire AllReduce; wire payload is still n*2 B (BF16).
constexpr unsigned kSliceBf16 = kMaxRows * (kRow / kLanes); // 2880 bf16 elements
constexpr unsigned kSliceWords = kSliceBf16;                // 2880 uint32 words == tpot_mte::kSlice
constexpr unsigned kTotalBytes = (kFlagsWords + 2 * kLanes * kSliceWords) * 4;
static_assert((kSliceBf16 * 2) % 32 == 0, "BF16 slice must be 32B aligned");

#if !defined(V41_AG_CPU_SIM) && !defined(V41_AG_HOST_ONLY)

#define AG_FENCE(src, dst) do { \
    asc_sync_notify(src, dst, EVENT_ID3); \
    asc_sync_wait(src, dst, EVENT_ID3); \
} while (0)

// Round FP32 stripe [n] (multiple of 64) to BF16 in-place into dst_bf16[n].
__simd_vf__ inline void ag_pack_fp32_to_bf16(__ubuf__ bfloat16_t* dst_bf16,
                                             __ubuf__ float* src_fp32, unsigned n) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        vector_float v = asc_loadalign(src_fp32 + 64 * i);
        vector_bfloat16_t bf = asc_float2bfloat16_rn(v, all, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + 64 * i),
                            reinterpret_cast<vector_uint32_t&>(bf), all);
    }
}

// Unpack 8 ranks' BF16 stripes [8, n] in UB and accumulate in exact 0..7 FP32 order into dst_fp32[n].
__simd_vf__ inline void ag_sum8_bf16_to_fp32(__ubuf__ float* dst_fp32,
                                             __ubuf__ bfloat16_t* peers_bf16, unsigned n) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        const unsigned off = 64u * i;
        vector_float acc = asc_bfloat162float(
            asc_loadalign_unpack(peers_bf16 + off), all, ASC_POSITION_EVEN);
        #pragma unroll
        for (uint16_t s = 1; s < 8; ++s) {
            vector_float v = asc_bfloat162float(
                asc_loadalign_unpack(peers_bf16 + s * n + off), all, ASC_POSITION_EVEN);
            acc = asc_add(acc, v, all);
        }
        asc_storealign(dst_fp32 + off, acc, all);
    }
}

// Preloaded, ring-staggered, outbound/inbound-overlapped 1-RTT BF16-wire MTE AllReduce
// Paired mode preserves the original eight BF16 partials and their FP32
// summation order. The even worker publishes both contiguous stripes. Odd
// workers send readiness only. The TP8 handshake protects the next reuse.
template<bool Paired = false, bool WaitLocal = !Paired>
__aicore__ inline void ag_mte_pull_1rtt_fastpoll(
        __gm__ float* io, unsigned rows, unsigned rank,
        __gm__ uint32_t** windows, unsigned lane, uint16_t wait_flag ML_CLOCK_PARAM) {
    constexpr unsigned ColsPerLane = kRow / kLanes; // 320 cols
    const unsigned n = rows * ColsPerLane;
    const unsigned base = lane * (2u * kTableWords);
    __gm__ uint32_t* self = windows[rank] + base + rank * kSlotWords;

    __ubuf__ bfloat16_t* peers_bf16 = (__ubuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __ubuf__ float* work_fp32 = (__ubuf__ float*)(peers_bf16 + kWorld * kSliceBf16);
    __ubuf__ uint32_t* seen = (__ubuf__ uint32_t*)(work_fp32 + (Paired ? 2u : 1u) * kSliceBf16);
    __ubuf__ uint32_t* stamp = seen + kTableWords;

    // Phase 0: overlapped with AIC Cube before intra_wait(wait_flag)
    asc_copy_gm2ub_align(seen, self, 32u);
    asc_sync_pipe(PIPE_ALL);

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    const unsigned old = seen[0];
    unsigned status = seen[1];
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned bank = epoch & 1u;
    const unsigned inbox = base + bank * kTableWords;
    const unsigned offset = kFlagsWords + (bank * kLanes + lane) * kSliceWords;

    stamp[0] = epoch;
    for (unsigned j = 1u; j < kSlotWords; ++j) stamp[j] = 0u;
    AG_FENCE(PIPE_S, PIPE_MTE3);

    if constexpr (WaitLocal) asc_sync_intra_wait(PIPE_S, wait_flag);
    ML_MARK_IF(12); // local output stripe ready
    const unsigned count = Paired ? 2u*n : n;
    const bool publish = !Paired || !(rank & 1u);
    if (publish) {
    asc_copy_gm2ub_align(work_fp32, io + lane * ColsPerLane, Paired ? 2u*rows : rows, ColsPerLane * 4u, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, kRow * 4u, ColsPerLane * 4u);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ag_pack_fp32_to_bf16(peers_bf16 + rank * n, work_fp32, count);
    }

    if (!status) {
        if (publish) {
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align((__gm__ bfloat16_t*)(windows[rank] + offset),
                             peers_bf16 + rank * n, count * 2u);
        AG_FENCE(PIPE_MTE3, PIPE_S);
        AG_FENCE(PIPE_S, PIPE_MTE3);
        }

        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            const unsigned dst = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(windows[dst] + inbox + rank * kSlotWords, stamp, 32u);
        }

        unsigned pulled_mask = (1u << rank);
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(seen, windows[rank] + inbox, kTableWords * 4u);
            AG_FENCE(PIPE_MTE2, PIPE_S);
            unsigned newly_ready = 0u;
            for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                const unsigned s = (rank + 1u + k) & 7u;
                if (!(pulled_mask & (1u << s)) && seen[s * kSlotWords] == epoch) {
                    newly_ready |= (1u << s);
                }
            }
            if (newly_ready) {
                for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                    const unsigned s = (rank + 1u + k) & 7u;
                    if ((newly_ready & (1u << s)) && (!Paired || !(s & 1u))) {
                        asc_copy_gm2ub_align(peers_bf16 + s * n,
                                             (__gm__ bfloat16_t*)(windows[s] + offset), count * 2u);
                    }
                }
                pulled_mask |= newly_ready;
            }
            if (pulled_mask == 0xFFu) break;
            AG_FENCE(PIPE_S, PIPE_MTE2);
        }
        if (pulled_mask != 0xFFu) {
            status = 0x7fc00100U | (~pulled_mask & 0xFFu);
        } else {
            asc_copy_ub2gm_align(self, stamp, 32u);
        }
    }

    if (status) {
        asc_sync_pipe(PIPE_ALL);
        stamp[0] = (status == seen[1]) ? old : epoch;
        stamp[1] = status;
        AG_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        asc_copy_ub2gm_align((__gm__ uint32_t*)(io + lane * ColsPerLane), stamp, 32u);
    } else {
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        ag_sum8_bf16_to_fp32(work_fp32, peers_bf16, n);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_copy_ub2gm_align(io + lane * ColsPerLane, work_fp32, rows, ColsPerLane * 4u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kRow * 4u, ColsPerLane * 4u);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

#undef AG_FENCE
#endif // !V41_AG_CPU_SIM && !V41_AG_HOST_ONLY

} // namespace ml_reduce

namespace ml_proj {
using namespace ag_idx_mx8;
template <bool WithComm = false, bool AllOutWPreloaded = true, bool SaWoaReady = true, int PairStage = 0>
__aicore__ inline void ag_proj_out_mx8_body(
        __gm__ uint8_t* mx_ws,
        __gm__ uint8_t* b_wa, __gm__ uint8_t* sb_wa,
        __gm__ float* down_f32,
        __gm__ uint8_t* b_wb, __gm__ uint8_t* sb_wb,
        __gm__ float* out_f32,
        unsigned rank = 0u,
        __gm__ uint32_t* p0 = nullptr, __gm__ uint32_t* p1 = nullptr,
        __gm__ uint32_t* p2 = nullptr, __gm__ uint32_t* p3 = nullptr,
        __gm__ uint32_t* p4 = nullptr, __gm__ uint32_t* p5 = nullptr,
        __gm__ uint32_t* p6 = nullptr, __gm__ uint32_t* p7 = nullptr ML_CLOCK_PARAM) {
    const unsigned bid = static_cast<unsigned>(block_idx);
    const unsigned lane_sub = static_cast<unsigned>(asc_get_sub_block_id());

    __gm__ uint8_t* a_woa = mx_ws + MXWS_A_WOA;
    __gm__ uint8_t* sa_woa_scratch = mx_ws + MXWS_SA_WOA_SCRATCH;
    __gm__ uint8_t* sa_woa_priv = mx_ws + MXWS_SA_WOA_PRIV;
    __gm__ uint8_t* a_wob = mx_ws + MXWS_A_WOB;
    __gm__ uint8_t* sa_wob = mx_ws + MXWS_SA_WOB;

    if constexpr (!SaWoaReady) {
        if ASC_IS_AIV {
            pack_sa_woa_local<true>(sa_woa_scratch, sa_woa_priv, bid, lane_sub);
            asc_sync_pipe(PIPE_ALL);
        }
    }

    if ASC_IS_AIC {
        __cbuf__ uint8_t* x_woa = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __cbuf__ uint8_t* xs_woa = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(65536);
        read_l1(x_woa, a_woa, 16u * 4096u);
        if constexpr (!AllOutWPreloaded) {
            prefetch_mx8_full_l1<4096, 1024, 32, 163840, 167936>(b_wa, sb_wa, bid);
            prefetch_mx8_full_l1<1024, 5120, 80, 299008, 301568>(b_wb, sb_wb, bid);
            prefetch_mx8_full_l1<1024, 5120, 80, 383488, 386048>(b_wb, sb_wb, bid + 32u);
        }
        if constexpr (!SaWoaReady) {
            asc_sync_intra_wait(PIPE_S, 8);
            asc_sync_intra_wait(PIPE_S, 24);
            read_l1(xs_woa, sa_woa_priv + bid * 2048u, 16u * 128u);
        } else {
            read_l1(xs_woa, sa_woa_priv, 16u * 128u);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if constexpr (PairStage == 2) {
            // Group zero's WB tiles have retired. Load group one's weights
            // while its WA projection consumes the prefetched L1 region.
            prefetch_mx8_full_l1<1024, 5120, 80, 299008, 301568>(b_wb, sb_wb, bid);
            prefetch_mx8_full_l1<1024, 5120, 80, 383488, 386048>(b_wb, sb_wb, bid + 32u);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        mmad_mx8_from_l1<4096, 1024, 32>(
            x_woa, xs_woa,
            (__cbuf__ uint8_t*)asc_get_phy_buf_addr(163840),
            (__cbuf__ uint8_t*)asc_get_phy_buf_addr(167936),
            down_f32, bid, 6u, 0u);

        // AIC-only inter-barrier + 16-tile Die-local intra handoff for Stage 7 down_quant (0 full-grid AIV stall!)
        asc_sync_inter_arrive(PIPE_FIX, 8);
        asc_sync_inter_wait(PIPE_S, 8);
        if constexpr (PairStage == 1) {
            prefetch_mx8_full_l1<4096, 1024, 32, 163840, 167936>(
                b_wa + 4096u * 1024u, sb_wa + 4096u * 32u, bid);
        }
        if ((bid & 7u) >= 4u) {
            asc_sync_intra_arrive(PIPE_S, 10);
            asc_sync_intra_wait(PIPE_S, 3);
        }
        asc_sync_inter_arrive(PIPE_FIX, 6);
        asc_sync_inter_wait(PIPE_S, 6);

        // Stage 8: 100%-L1 WB0+WB1, split-half activation load, Wave-0 PIPE_FIX / Wave-1 PIPE_M overlap
        constexpr unsigned TM = 16u, TK = 256u, TN = 80u, N = 5120u, Steps = 4u;
        constexpr unsigned AX = TM * TK, SA_SZ = AX / 32u, BW = TN * TK, SB_SZ = BW / 32u;
        __cbuf__ uint8_t* x_all = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __cbuf__ uint8_t* xs_all = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(16384);
        __cbuf__ uint8_t* ws0 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(299008);
        __cbuf__ uint8_t* wb0 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(301568);
        __cbuf__ uint8_t* ws1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(383488);
        __cbuf__ uint8_t* wb1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(386048);

        read_l1(x_all, a_wob, 2u * AX);
        read_l1(xs_all, sa_wob, 2u * SA_SZ);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        read_l1(x_all + 2u * AX, a_wob + 2u * AX, 2u * AX);
        read_l1(xs_all + 2u * SA_SZ, sa_wob + 2u * SA_SZ, 2u * SA_SZ);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        __ca__ MXCode* lhs0 = (__ca__ MXCode*)asc_get_phy_buf_addr(0);
        __ca__ MXCode* lhs1 = (__ca__ MXCode*)asc_get_phy_buf_addr(AX);
        __cb__ MXCode* rhs0 = (__cb__ MXCode*)asc_get_phy_buf_addr(0);
        __cb__ MXCode* rhs1 = (__cb__ MXCode*)asc_get_phy_buf_addr(BW);
        __cc__ float* acc0 = (__cc__ float*)asc_get_phy_buf_addr(0);
        __cc__ float* acc1 = (__cc__ float*)asc_get_phy_buf_addr(8192);

        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        for (unsigned t = 0u; t < Steps; ++t) {
            if (t == 2u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            const event_t ev = (t & 1u) ? EVENT_ID1 : EVENT_ID0;
            __ca__ MXCode* l = (t & 1u) ? lhs1 : lhs0;
            __cb__ MXCode* r = (t & 1u) ? rhs1 : rhs0;
            if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
            asc_copy_l12l0a(l, (__cbuf__ MXCode*)(x_all + t * AX), 0, 0, 1, TK / 32u, 1, 1);
            asc_copy_l12l0a_mx((uint64_t)l / 16u, (__cbuf__ MXScale*)(xs_all + t * SA_SZ), 0, 0, 1, TK / 64u, TK / 64u, TK / 64u);
            asc_copy_l12l0b_mx((uint64_t)r / 16u, (__cbuf__ MXScale*)(ws0 + t * SB_SZ), 0, 0, TN / 16u, TK / 64u, TK / 64u, TK / 64u);
            asc_copy_l12l0b(r, (__cbuf__ MXCode*)(wb0 + t * BW), 0, 0, TN / 16u, TK / 32u, TN / 16u, TN / 16u);
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
            if (t != 0u) asc_sync_pipe(PIPE_M);
            asc_mmad_mx(acc0, l, r, TM, TK, TN, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
            if (t + 2u < Steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
        }
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm(out_f32 + bid * TN, acc0, TN, 6u, N, TM,
                        WithComm ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                                 : asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                        asc_relu_pre_mode::NONE, false, true, false, false);
        if constexpr (WithComm) {
            asc_sync_inter_arrive(PIPE_FIX, 10);
            if constexpr (PairStage == 2) {
                // Once the first 2560 columns of both groups are visible,
                // start lanes 0..7 while Cube computes the remaining columns.
                asc_sync_inter_wait(PIPE_S, 10);
                if ((bid & 7u) < 2u) asc_sync_intra_arrive(PIPE_S, 14);
            }
        } else {
            asc_sync_intra_arrive(PIPE_FIX, 6);
        }

        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID1);
        for (unsigned t = 0u; t < Steps; ++t) {
            const event_t ev = (t & 1u) ? EVENT_ID1 : EVENT_ID0;
            __ca__ MXCode* l = (t & 1u) ? lhs1 : lhs0;
            __cb__ MXCode* r = (t & 1u) ? rhs1 : rhs0;
            if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
            asc_copy_l12l0a(l, (__cbuf__ MXCode*)(x_all + t * AX), 0, 0, 1, TK / 32u, 1, 1);
            asc_copy_l12l0a_mx((uint64_t)l / 16u, (__cbuf__ MXScale*)(xs_all + t * SA_SZ), 0, 0, 1, TK / 64u, TK / 64u, TK / 64u);
            asc_copy_l12l0b_mx((uint64_t)r / 16u, (__cbuf__ MXScale*)(ws1 + t * SB_SZ), 0, 0, TN / 16u, TK / 64u, TK / 64u, TK / 64u);
            asc_copy_l12l0b(r, (__cbuf__ MXCode*)(wb1 + t * BW), 0, 0, TN / 16u, TK / 32u, TN / 16u, TN / 16u);
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
            if (t != 0u) asc_sync_pipe(PIPE_M);
            asc_mmad_mx(acc1, l, r, TM, TK, TN, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
            if (t + 2u < Steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
        }

        if constexpr (WithComm && PairStage != 2) {
            asc_sync_inter_wait(PIPE_S, 10);
            if ((bid & 7u) < 2u) { asc_sync_intra_arrive(PIPE_S, 14); }
        }

        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID1);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID1);
        asc_copy_l0c2gm(out_f32 + (bid + 32u) * TN, acc1, TN, 6u, N, TM,
                        WithComm ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                                 : asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                        asc_relu_pre_mode::NONE, false, true, false, false);
        if constexpr (WithComm) {
            asc_sync_inter_arrive(PIPE_FIX, 9);
            asc_sync_inter_wait(PIPE_S, 9);
            if ((bid & 7u) >= 2u && (bid & 7u) < 4u) { asc_sync_intra_arrive(PIPE_S, 15); }
        } else {
            asc_sync_intra_arrive(PIPE_FIX, 22);
        }
    }

    if ASC_IS_AIV {
        if constexpr (WithComm) {
            __gm__ uint32_t* wins[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
            if (lane_sub == 0u && (bid & 7u) < 2u) {
                const unsigned mte_lane = ((bid >> 3) << 1) | (bid & 1u);
                ml_reduce::ag_mte_pull_1rtt_fastpoll<PairStage == 2, true>(
                    PairStage == 2 ? out_f32 - 6u * 5120u : out_f32, 6u, rank, wins, mte_lane, 14 ML_CLOCK_ARG);
            } else if (lane_sub == 0u && (bid & 7u) >= 2u && (bid & 7u) < 4u) {
                const unsigned mte_lane = 8u + (((bid >> 3) << 1) | (bid & 1u));
                ml_reduce::ag_mte_pull_1rtt_fastpoll<PairStage == 2, true>(
                    PairStage == 2 ? out_f32 - 6u * 5120u : out_f32, 6u, rank, wins, mte_lane, 15 ML_CLOCK_ARG);
            } else if (lane_sub == 0u && (bid & 7u) >= 4u) {
                asc_sync_intra_wait(PIPE_S, 10);
                const unsigned q_id = ((bid >> 3) << 2) | ((bid & 7u) - 4u);
                down_quant_mx8_16(down_f32, a_wob, sa_wob, q_id);
                asc_sync_intra_arrive(PIPE_MTE3, 3);
            }
        } else {
            if (lane_sub == 0u && (bid & 7u) >= 4u) {
                asc_sync_intra_wait(PIPE_S, 10);
                const unsigned q_id = ((bid >> 3) << 2) | ((bid & 7u) - 4u);
                down_quant_mx8_16(down_f32, a_wob, sa_wob, q_id);
                asc_sync_intra_arrive(PIPE_MTE3, 3);
                asc_sync_pipe(PIPE_ALL);
            }
            asc_sync_intra_wait(PIPE_S, 6);
            const unsigned col_off = (lane_sub == 0u ? bid : (bid + 32u)) * 80u;
            if constexpr (PairStage == 0) rne_stripe_80_inplace(out_f32, col_off);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}


} // namespace ml_proj
namespace ml_variant {
template <bool KvRingReady = false, unsigned Groups = 1>
__aicore__ inline void ag_gather_mix_phase01(
        __gm__ uint8_t* q_rot16_u8,
        __gm__ uint8_t* ring_u8,
        __gm__ uint8_t* new_kv_u8,
        __gm__ uint8_t* latent_u8,
        __gm__ int32_t* picks,
        __gm__ uint8_t* picked_u8,
        __gm__ uint8_t* kv_ring_u8,
        __gm__ float* p_buf,
        __gm__ uint8_t* p_bf16_u8,
        __gm__ float* part_acc,
        __gm__ float* part_ml,
        unsigned pos,
        bool kv_ring_ready = KvRingReady) {
    // One physical QK tile already spans 16 heads. In the paired kernel keep
    // both eight-head groups and feed hi/lo probabilities to a 32-row PV.
    static_assert(Groups == 1 || (Groups == 2 && KvRingReady));
    constexpr unsigned Heads = Groups * 8u;
    constexpr unsigned PvRows = Groups * 16u;
    // Keep all five chunks of each token on the same die as the merge.
    const unsigned tile = static_cast<unsigned>(block_idx);
    const unsigned bid = !KvRingReady ? tile :
        ((tile & 15u) == 15u ? 30u : tile - (tile >> 4));
    __gm__ bfloat16_t* q_rot16 = reinterpret_cast<__gm__ bfloat16_t*>(q_rot16_u8);
    __gm__ bfloat16_t* ring = reinterpret_cast<__gm__ bfloat16_t*>(ring_u8);
    __gm__ bfloat16_t* new_kv = reinterpret_cast<__gm__ bfloat16_t*>(new_kv_u8);
    __gm__ bfloat16_t* latent = reinterpret_cast<__gm__ bfloat16_t*>(latent_u8);
    __gm__ bfloat16_t* picked = reinterpret_cast<__gm__ bfloat16_t*>(picked_u8);
    __gm__ bfloat16_t* kv_ring = reinterpret_cast<__gm__ bfloat16_t*>(kv_ring_u8);
    __gm__ bfloat16_t* p_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(p_bf16_u8);

    // Phase 0 :
    // - Gather 3,072 rows using 48 AIVs x 64 rows with a ready ring, or 64 x 48 otherwise.
    //   Each 16-row group occupies one 16 KiB UB bank.
    // - 30 AICs IN PARALLEL: preload q_l1 (16 KiB), AND for chunk==0 (6 kv_ring AICs, bid%5==0) when
    // kv_ring_ready, preload kv_l1 (128 KiB) AND COMPLETE chunk==0 Cube Q@K^T -> p_buf DURING Phase 0!
    if ASC_IS_AIC {
        if (bid < 30u) {
            const unsigned b = bid / 5u;
            const unsigned chunk = bid % 5u;
            __cbuf__ bfloat16_t* q_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cbuf__ bfloat16_t* kv_l1 = q_l1 + 16u * 512u;
            constexpr uint64_t cfg16 = (static_cast<uint64_t>(16) << 32) | 0x10001ULL;
            constexpr uint64_t cfg128 = (static_cast<uint64_t>(128) << 32) | 0x10001ULL;
            asc_set_gm2l1_nz_para(cfg16);
            asc_copy_gm2l1_nd2nz(q_l1, q_rot16 + b * 16u * 512u, 512u * sizeof(bfloat16_t),
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 16, 512, 0, false);
            if ((KvRingReady || kv_ring_ready) && chunk == 0u) {
                asc_set_gm2l1_nz_para(cfg128);
                asc_copy_gm2l1_nd2nz(kv_l1, kv_ring + b * 128u * 512u, 512u * sizeof(bfloat16_t),
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 128, 512, 0, false);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                __ca__ bfloat16_t* lhs0 = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
                __ca__ bfloat16_t* lhs1 = lhs0 + 16u * 128u;
                __cb__ bfloat16_t* rhs0 = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
                __cb__ bfloat16_t* rhs1 = rhs0 + 128u * 128u;
                __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));
                for (unsigned t = 0u; t < 4u; ++t) {
                    const unsigned sl = t & 1u;
                    const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
                    __ca__ bfloat16_t* l_t = sl ? lhs1 : lhs0;
                    __cb__ bfloat16_t* r_t = sl ? rhs1 : rhs0;
                    if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
                    asc_copy_l12l0a(l_t, q_l1, 0, t * 8u, 1, 8, 1, 1);
                    asc_copy_l12l0b(r_t, kv_l1, 0, t * 8u, 8, 8, 8, 8);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
                    if (t != 0u) asc_sync_pipe(PIPE_M);
                    asc_mmad(acc, l_t, r_t, 16, 128, 128, asc_unit_flag_mode::DISABLE,
                             false, false, t == 0u);
                    if (t + 2u < 4u) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
                }
                asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
                asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
                asc_set_l0c_copy_nz_para(1, 0, 0);
                asc_copy_l0c2gm(p_buf + bid * 16u * 128u, acc, 128, Heads, 128, 16,
                                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                asc_relu_pre_mode::NONE, false, true, false, false);
            }
        }
    }
    if ASC_IS_AIV {
        const unsigned pid = tile * 2u + static_cast<unsigned>(asc_get_sub_block_id());
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ bfloat16_t* buf = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);            // up to 64 KiB
        // Reserve each ring tile's read port for its own KV preload.
        if (!KvRingReady || (bid < 30u && bid % 5u != 0u)) {
            constexpr unsigned banks = KvRingReady ? 4u : 3u;
            constexpr unsigned rows = banks * 16u;
            __ubuf__ int32_t* my_picks = reinterpret_cast<__ubuf__ int32_t*>(ub + rows * 1024u);     // up to 256 B
            const unsigned base_task = KvRingReady
                ? (bid - bid / 5u - 1u) * 128u + (pid & 1u) * 64u : pid * 48u;
            asc_copy_gm2ub_align(my_picks, picks + base_task, rows * sizeof(int32_t));
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            // Queue scattered 1 KiB reads before draining the banks.
            for (unsigned b_idx = 0u; b_idx < banks; ++b_idx) {
                const event_t ev = (b_idx == 0u) ? EVENT_ID0 : ((b_idx == 1u) ? EVENT_ID1 : (b_idx == 2u ? EVENT_ID2 : EVENT_ID3));
                __ubuf__ bfloat16_t* dst_b = buf + b_idx * 16u * 512u;
                const unsigned off = b_idx * 16u;
                for (unsigned k = 0u; k < 16u; ++k) {
                    const unsigned idx = static_cast<unsigned>(my_picks[off + k]);
                    asc_copy_gm2ub_align(dst_b + k * 512u, latent + idx * 512u, 512u * sizeof(bfloat16_t));
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
            }
            // Write each bank in a contiguous 16 KiB burst.
            for (unsigned b_idx = 0u; b_idx < banks; ++b_idx) {
                const event_t ev = (b_idx == 0u) ? EVENT_ID0 : ((b_idx == 1u) ? EVENT_ID1 : (b_idx == 2u ? EVENT_ID2 : EVENT_ID3));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
                asc_copy_ub2gm_align(picked + (base_task + b_idx * 16u) * 512u,
                                     buf + b_idx * 16u * 512u, 16u * 512u * sizeof(bfloat16_t));
            }

        }
        if constexpr (!KvRingReady) {
            if (!kv_ring_ready) {
                asc_sync_pipe(PIPE_ALL);
                __ubuf__ bfloat16_t* buf0 = buf;
                __ubuf__ bfloat16_t* buf1 = buf + 8u * 512u;
                const unsigned p0 = pos % 128u;
                const unsigned base_r = pid * 12u;
                for (unsigned k = 0; k < 8u; ++k) {
                    const unsigned task = base_r + k;
                    const unsigned b = task / 128u;
                    const unsigned sl = task % 128u;
                    const unsigned delta = (sl + 128u - p0) % 128u;
                    __gm__ bfloat16_t* src = (delta <= b) ? (new_kv + delta * 512u) : (ring + sl * 512u);
                    asc_copy_gm2ub_align(buf0 + k * 512u, src, 512u * sizeof(bfloat16_t));
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                for (unsigned k = 0; k < 4u; ++k) {
                    const unsigned task = base_r + 8u + k;
                    const unsigned b = task / 128u;
                    const unsigned sl = task % 128u;
                    const unsigned delta = (sl + 128u - p0) % 128u;
                    __gm__ bfloat16_t* src = (delta <= b) ? (new_kv + delta * 512u) : (ring + sl * 512u);
                    asc_copy_gm2ub_align(buf1 + k * 512u, src, 512u * sizeof(bfloat16_t));
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(kv_ring + base_r * 512u, buf0, 8u * 512u * sizeof(bfloat16_t));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                asc_copy_ub2gm_align(kv_ring + (base_r + 8u) * 512u, buf1, 4u * 512u * sizeof(bfloat16_t));
            }
        }
    }
    ag_rendezvous();

    // Phase 1: 30 blocks (6 rows x 5 chunks of 128 KV) run Cube Q@K^T -> AIV softmax -> Cube P@V
    // (When kv_ring_ready && chunk==0, Q@K^T is ALREADY in p_buf and kv_l1 is ALREADY in L1!)
    if (bid < 30u) {
        const unsigned b = bid / 5u;
        const unsigned chunk = bid % 5u;
        const bool qk_precomputed = (KvRingReady || kv_ring_ready) && (chunk == 0u);
        __gm__ bfloat16_t* kv_src = (chunk == 0u)
            ? (kv_ring + b * 128u * 512u)
            : (picked + (b * 512u + (chunk - 1u) * 128u) * 512u);

        if ASC_IS_AIC {
            __cbuf__ bfloat16_t* q_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cbuf__ bfloat16_t* kv_l1 = q_l1 + 16u * 512u;
            __cbuf__ bfloat16_t* p_l1 = kv_l1 + 128u * 512u;
            __ca__ bfloat16_t* lhs = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cb__ bfloat16_t* rhs = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));

            constexpr uint64_t cfg16 = (static_cast<uint64_t>(16) << 32) | 0x10001ULL;
            constexpr uint64_t cfg128 = (static_cast<uint64_t>(128) << 32) | 0x10001ULL;

            __cb__ bfloat16_t* rhs0 = rhs;
            __cb__ bfloat16_t* rhs1 = rhs + 128u * 128u;
            if (!qk_precomputed) {
                asc_set_gm2l1_nz_para(cfg128);
                asc_copy_gm2l1_nd2nz(kv_l1, kv_src, 512u * sizeof(bfloat16_t),
                                     (chunk == 0u) ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                   : asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                     128, 512, 0, false);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                __ca__ bfloat16_t* lhs0 = lhs;
                __ca__ bfloat16_t* lhs1 = lhs + 16u * 128u;
                for (unsigned t = 0; t < 4u; ++t) {
                    const unsigned sl = t & 1u;
                    const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
                    __ca__ bfloat16_t* l_t = sl ? lhs1 : lhs0;
                    __cb__ bfloat16_t* r_t = sl ? rhs1 : rhs0;
                    if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
                    asc_copy_l12l0a(l_t, q_l1, 0, t * 8u, 1, 8, 1, 1);
                    asc_copy_l12l0b(r_t, kv_l1, 0, t * 8u, 8, 8, 8, 8);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
                    if (t != 0u) asc_sync_pipe(PIPE_M);
                    asc_mmad(acc, l_t, r_t, 16, 128, 128, asc_unit_flag_mode::DISABLE,
                             false, false, t == 0u);
                    if (t + 2u < 4u) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
                }
                asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
                asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
                asc_set_l0c_copy_nz_para(1, 0, 0);
                asc_copy_l0c2gm(p_buf + bid * 16u * 128u, acc, 128, Heads, 128, 16,
                                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                asc_relu_pre_mode::NONE, false, true, false, false);
                asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID0);
                asc_sync_intra_arrive(PIPE_S, 6);
                asc_sync_intra_arrive(PIPE_S, 22);
            }

            asc_sync_intra_wait(PIPE_S, 7);
            asc_sync_intra_wait(PIPE_S, 23);

            asc_set_gm2l1_nz_para((static_cast<uint64_t>(PvRows) << 32) | 0x10001ULL);
            asc_copy_gm2l1_nd2nz(p_l1, p_bf16 + bid * PvRows * 128u, 128u * sizeof(bfloat16_t),
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, PvRows, 128, 0, false);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_copy_l12l0a(lhs, p_l1, 0, 0, Groups, 8, Groups, Groups);
            // Double-buffered L0B (rhs0/rhs1 = 64 KiB) + L0C (acc0/acc1 = 16 KiB): ZERO FIX->MTE1 stalls across t=0..3!
            __cc__ float* acc0 = acc;
            __cc__ float* acc1 = acc + PvRows * 128u;
            for (unsigned t = 0; t < 4u; ++t) {
                const unsigned sl = t & 1u;
                event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
                __cb__ bfloat16_t* r_t = sl ? rhs1 : rhs0;
                __cc__ float* a_t = sl ? acc1 : acc0;
                if (t >= 2u) {
                    asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
                    asc_sync_wait(PIPE_FIX, PIPE_M, ev);
                }
                asc_copy_l12l0b_transpose(r_t, kv_l1, 0, t * 8u, 8, 8, 8, 8);
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
                asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
                asc_mmad(a_t, lhs, r_t, PvRows, 128, 128, asc_unit_flag_mode::DISABLE,
                         false, false, true);
                if (t + 2u < 4u) {
                    asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
                }
                asc_sync_notify(PIPE_M, PIPE_FIX, ev);
                asc_sync_wait(PIPE_M, PIPE_FIX, ev);
                asc_set_l0c_copy_nz_para(1, 0, 0);
                constexpr unsigned head_stride = KvRingReady ? 2560u : 512u;
                const unsigned first = KvRingReady ? (b * PvRows * 5u + chunk) : bid * 16u;
                asc_copy_l0c2gm(part_acc + first * 512u + t * 128u, a_t, 128, PvRows, head_stride, PvRows,
                                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                asc_relu_pre_mode::NONE, false, true, false, false);
                if (t + 2u < 4u) {
                    asc_sync_notify(PIPE_FIX, PIPE_M, ev);
                }
            }
            asc_sync_pipe(PIPE_ALL);
        }

        if ASC_IS_AIV {
            const unsigned lane = static_cast<unsigned>(asc_get_sub_block_id());
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));





            if (!qk_precomputed) {
                asc_sync_intra_wait(PIPE_S, 6);
            }
            for (unsigned g = 0; g < Groups; ++g) {
                auto pf = (__ubuf__ float*)(ub + g * 8192u);
                asc_copy_gm2ub_align(pf, p_buf + (bid * 16u + g * 8u + lane * 4u) * 128u, 2048u);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            for (unsigned g = 0; g < Groups; ++g) {
                auto slot = ub + g * 8192u;
                ag_softmax_4heads_res((__ubuf__ float*)slot, (__ubuf__ bfloat16_t*)(slot + 2048u),
                                      (__ubuf__ bfloat16_t*)(slot + 3072u), (__ubuf__ float*)(slot + 4096u));
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            // Write BF16(P) to rows 0..7 AND BF16(P - BF16(P)) to idle rows 8..15!
            for (unsigned g = 0; g < Groups; ++g) {
                auto slot = ub + g * 8192u;
                auto dst = p_bf16 + (bid * PvRows + g * 16u + lane * 4u) * 128u;
                asc_copy_ub2gm_align(dst, (__ubuf__ bfloat16_t*)(slot + 2048u), 1024u);
                asc_copy_ub2gm_align(dst + 8u * 128u, (__ubuf__ bfloat16_t*)(slot + 3072u), 1024u);
                asc_copy_ub2gm_align(part_ml + (g * 30u + bid) * 16u + lane * 8u,
                                     (__ubuf__ float*)(slot + 4096u), 32u);
            }


            asc_sync_intra_arrive(PIPE_MTE3, 7);
        }
    }
    ag_rendezvous();
}

template<bool OnlyTies>
__simd_vf__ inline void ag_compact_short(__ubuf__ int32_t* out, __ubuf__ int32_t* codes,
        unsigned vectors, int32_t first, int32_t threshold, int32_t tie_end) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t indices = asc_arange(int32_t(0));
    vector_int32_t cut = asc_duplicate_scalar(threshold, all);
    vector_int32_t stop = asc_duplicate_scalar(tie_end, all);
    vector_int32_t packed;
    vector_store_unalign tail;
    asc_squeeze_and_storeunalign_init();
    for (unsigned v = 0; v < vectors; ++v) {
        vector_int32_t c = asc_loadalign(codes + v * 64u);
        vector_int32_t pos = asc_add_scalar(indices, first + int32_t(v * 64u), all);
        vector_bool keep = asc_eq(c, cut, all);
        if constexpr (!OnlyTies) {
            keep = asc_or(asc_lt(cut, c, all), asc_and(keep, asc_lt(pos, stop, all), all), all);
        }
        asc_squeeze_and_storeunalign(out, packed, tail, pos, keep);
    }
    asc_squeeze_and_storeunalign_finalize(out, tail);
}

// Two cumulative counts per FP32 sum. A worker with <=31 vectors has
// at most 1984 scores, so neither 11-bit field can carry into the other.
// All intermediate sums are integers < 2^22 and exact in FP32.
__simd_vf__ inline void ag_count_short_simd(__ubuf__ float* my_cnts, __ubuf__ int32_t* codes_ub,
                                            unsigned n_vec, int32_t cutoff, int32_t step) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float both = asc_duplicate_scalar(2049.0f, all);
    // Pair probes (1,9)...(7,15), (0,8). Probe 0 is the old cutoff.
#define AG_SHORT_PAIR(I, K) \
    vector_int32_t lo##I = asc_duplicate_scalar(cutoff + (K) * step - 1, all); \
    vector_int32_t hi##I = asc_duplicate_scalar(cutoff + ((K) + 8) * step - 1, all); \
    vector_float acc##I = zero
    AG_SHORT_PAIR(0, 1); AG_SHORT_PAIR(1, 2); AG_SHORT_PAIR(2, 3); AG_SHORT_PAIR(3, 4);
    AG_SHORT_PAIR(4, 5); AG_SHORT_PAIR(5, 6); AG_SHORT_PAIR(6, 7); AG_SHORT_PAIR(7, 0);
#undef AG_SHORT_PAIR
    for (unsigned v = 0u; v < n_vec; ++v) {
        vector_int32_t c = asc_loadalign(codes_ub + v * 64u);
#define AG_SHORT_ADD(I) \
        acc##I = asc_add(acc##I, asc_select(both, asc_select(one, zero, asc_lt(lo##I, c, all)), \
                                           asc_lt(hi##I, c, all)), all)
        AG_SHORT_ADD(0); AG_SHORT_ADD(1); AG_SHORT_ADD(2); AG_SHORT_ADD(3);
        AG_SHORT_ADD(4); AG_SHORT_ADD(5); AG_SHORT_ADD(6); AG_SHORT_ADD(7);
#undef AG_SHORT_ADD
    }
    vector_int32_t li = asc_arange(int32_t(0));
    vector_int32_t pair_idx = asc_and(li, asc_duplicate_scalar(int32_t(7), all), all);
    vector_float packed = zero;
#define AG_SHORT_REDUCE(I) \
    packed = asc_select(asc_duplicate(asc_reduce_sum(acc##I, all), all), packed, \
                        asc_eq(pair_idx, asc_duplicate_scalar(int32_t(I), all), all))
    AG_SHORT_REDUCE(0); AG_SHORT_REDUCE(1); AG_SHORT_REDUCE(2); AG_SHORT_REDUCE(3);
    AG_SHORT_REDUCE(4); AG_SHORT_REDUCE(5); AG_SHORT_REDUCE(6); AG_SHORT_REDUCE(7);
#undef AG_SHORT_REDUCE
    // Restore the regular histogram layout [1,...,15,0] before sharing it.
    vector_float biased = asc_add_scalar(packed, 8388608.0f, all);
    vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(biased);
    vector_bool use_hi = asc_and(asc_lt(asc_duplicate_scalar(int32_t(6), all), li, all),
                                 asc_lt(li, asc_duplicate_scalar(int32_t(15), all), all), all);
    vector_uint32_t field = asc_select(asc_shiftright_scalar(bits, 11, all), bits, use_hi);
    vector_uint32_t integer = asc_and(field, asc_duplicate_scalar(2047u, all), all);
    vector_uint32_t as_float = asc_add_scalar(integer, 0x4b000000u, all);
    asc_storealign(my_cnts, asc_add_scalar(reinterpret_cast<vector_float&>(as_float), -8388608.0f, all), all);
}

// - 16th probe (lane 15 = count(c >= old_cutoff)) gives exact per-worker (strict_w, eq_w) at Pass 3!
// - Eliminates wcnts GM round-trip, eliminates 90% of Phase 2 eq_mask sweeps, AND guarantees total_raw == 512!
// - Contiguous active-vector compaction after Pass 0 & Pass 1 shrinks 28 -> ~7 -> ~3 vecs with ZERO VF branches!
__simd_vf__ inline void ag_count_pack16_simd(__ubuf__ float* my_cnts, __ubuf__ int32_t* codes_ub,
                                             unsigned n_vec, int32_t cutoff, int32_t step, bool accum = false) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t li = asc_arange(int32_t(0));
    vector_float one_f = asc_duplicate_scalar(1.0f, all);
    vector_float zero_f = asc_duplicate_scalar(0.0f, all);
    vector_float packed = zero_f;
    {
        vector_int32_t m0 = asc_duplicate_scalar(cutoff + 1 * step - 1, all);
        vector_int32_t m1 = asc_duplicate_scalar(cutoff + 2 * step - 1, all);
        vector_int32_t m2 = asc_duplicate_scalar(cutoff + 3 * step - 1, all);
        vector_int32_t m3 = asc_duplicate_scalar(cutoff + 4 * step - 1, all);
        vector_int32_t m4 = asc_duplicate_scalar(cutoff + 5 * step - 1, all);
        vector_int32_t m5 = asc_duplicate_scalar(cutoff + 6 * step - 1, all);
        vector_int32_t m6 = asc_duplicate_scalar(cutoff + 7 * step - 1, all);
        vector_int32_t m7 = asc_duplicate_scalar(cutoff + 8 * step - 1, all);
        vector_float a0 = zero_f, a1 = zero_f, a2 = zero_f, a3 = zero_f;
        vector_float a4 = zero_f, a5 = zero_f, a6 = zero_f, a7 = zero_f;
        for (unsigned v = 0u; v < n_vec; ++v) {
            vector_int32_t c = asc_loadalign(codes_ub + v * 64u);
            a0 = asc_add(a0, asc_select(one_f, zero_f, asc_lt(m0, c, all)), all);
            a1 = asc_add(a1, asc_select(one_f, zero_f, asc_lt(m1, c, all)), all);
            a2 = asc_add(a2, asc_select(one_f, zero_f, asc_lt(m2, c, all)), all);
            a3 = asc_add(a3, asc_select(one_f, zero_f, asc_lt(m3, c, all)), all);
            a4 = asc_add(a4, asc_select(one_f, zero_f, asc_lt(m4, c, all)), all);
            a5 = asc_add(a5, asc_select(one_f, zero_f, asc_lt(m5, c, all)), all);
            a6 = asc_add(a6, asc_select(one_f, zero_f, asc_lt(m6, c, all)), all);
            a7 = asc_add(a7, asc_select(one_f, zero_f, asc_lt(m7, c, all)), all);
        }
        packed = asc_select(asc_duplicate(asc_reduce_sum(a0, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(0), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a1, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(1), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a2, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(2), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a3, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(3), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a4, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(4), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a5, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(5), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a6, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(6), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a7, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(7), all), all));
    }
    {
        vector_int32_t m0 = asc_duplicate_scalar(cutoff + 9 * step - 1, all);
        vector_int32_t m1 = asc_duplicate_scalar(cutoff + 10 * step - 1, all);
        vector_int32_t m2 = asc_duplicate_scalar(cutoff + 11 * step - 1, all);
        vector_int32_t m3 = asc_duplicate_scalar(cutoff + 12 * step - 1, all);
        vector_int32_t m4 = asc_duplicate_scalar(cutoff + 13 * step - 1, all);
        vector_int32_t m5 = asc_duplicate_scalar(cutoff + 14 * step - 1, all);
        vector_int32_t m6 = asc_duplicate_scalar(cutoff + 15 * step - 1, all);
        vector_int32_t m7 = asc_duplicate_scalar(cutoff - 1, all); // lane 15 = count(c >= cutoff)!
        vector_float a0 = zero_f, a1 = zero_f, a2 = zero_f, a3 = zero_f;
        vector_float a4 = zero_f, a5 = zero_f, a6 = zero_f, a7 = zero_f;
        for (unsigned v = 0u; v < n_vec; ++v) {
            vector_int32_t c = asc_loadalign(codes_ub + v * 64u);
            a0 = asc_add(a0, asc_select(one_f, zero_f, asc_lt(m0, c, all)), all);
            a1 = asc_add(a1, asc_select(one_f, zero_f, asc_lt(m1, c, all)), all);
            a2 = asc_add(a2, asc_select(one_f, zero_f, asc_lt(m2, c, all)), all);
            a3 = asc_add(a3, asc_select(one_f, zero_f, asc_lt(m3, c, all)), all);
            a4 = asc_add(a4, asc_select(one_f, zero_f, asc_lt(m4, c, all)), all);
            a5 = asc_add(a5, asc_select(one_f, zero_f, asc_lt(m5, c, all)), all);
            a6 = asc_add(a6, asc_select(one_f, zero_f, asc_lt(m6, c, all)), all);
            a7 = asc_add(a7, asc_select(one_f, zero_f, asc_lt(m7, c, all)), all);
        }
        packed = asc_select(asc_duplicate(asc_reduce_sum(a0, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(8), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a1, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(9), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a2, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(10), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a3, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(11), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a4, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(12), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a5, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(13), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a6, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(14), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a7, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(15), all), all));
    }
    if (accum) {
        packed = asc_add(packed, asc_loadalign(my_cnts), all);
    }
    asc_storealign(my_cnts, packed, all);
}

__simd_vf__ inline void ag_add_vec64_f32(__ubuf__ float* dst, __ubuf__ float* src) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    asc_storealign(dst, asc_add(asc_loadalign(dst), asc_loadalign(src), all), all);
}

__simd_callee__ inline vector_int32_t ag_best15_extract_reg(
        __ubuf__ int32_t* out2_i32, vector_float s, float thresh_m1, vector_bool all) {
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_float one_f = asc_duplicate_scalar(1.0f, all);
    vector_float zero_f = asc_duplicate_scalar(0.0f, all);
    vector_float bias23 = asc_duplicate_scalar(8388608.0f, all);
    vector_int32_t mask22 = asc_duplicate_scalar(int32_t(0x3FFFFF), all);

    vector_bool valid15 = asc_lt(lane_i, asc_duplicate_scalar(int32_t(15), all), all);
    vector_bool ge = asc_lt(asc_duplicate_scalar(thresh_m1, all), s, all);
    vector_float hit = asc_select(one_f, zero_f, asc_and(valid15, ge, all));
    vector_float bk_f = asc_duplicate(asc_reduce_sum(hit, all), all);
    vector_float bk_b = asc_add(bk_f, bias23, all);
    vector_int32_t bk_i = asc_and(reinterpret_cast<vector_int32_t&>(bk_b), mask22, all);

    vector_float st_f = asc_gather(s, reinterpret_cast<vector_uint32_t&>(bk_i));
    vector_float st_b = asc_add(st_f, bias23, all);
    vector_int32_t st_i = asc_and(reinterpret_cast<vector_int32_t&>(st_b), mask22, all);

    vector_int32_t out_v = asc_select(st_i, bk_i, asc_eq(lane_i, asc_duplicate_scalar(int32_t(1), all), all));
    asc_storealign(out2_i32, out_v, m8);
    return bk_i;
}

__simd_vf__ inline void ag_sum10x16_plan_simd(__ubuf__ int32_t* out2_i32, __ubuf__ int32_t* plan_i32,
                                              __ubuf__ float* all_cnts, bool is_pass3) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float v_ac0 = asc_loadalign(all_cnts);
    vector_float acc = v_ac0;
    for (unsigned w = 1u; w < 10u; ++w) {
        acc = asc_add(acc, asc_loadalign(all_cnts + w * 16u), all);
    }
    vector_int32_t bk_i = ag_best15_extract_reg(out2_i32, acc, 511.0f, all);

    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_float bias23 = asc_duplicate_scalar(8388608.0f, all);
    vector_int32_t mask22 = asc_duplicate_scalar(int32_t(0x3FFFFF), all);
    vector_float v_ac1 = asc_loadalign(all_cnts + 64u);
    vector_float v_ac2 = asc_loadalign(all_cnts + 128u);

    vector_uint32_t base_16 = asc_shiftleft_scalar(asc_and(lane_u, asc_duplicate_scalar(3u, all), all), 4, all);
    vector_uint32_t g_st = asc_add(base_16, reinterpret_cast<vector_uint32_t&>(bk_i), all);
    vector_bool lt4 = asc_lt(lane_i, asc_duplicate_scalar(int32_t(4), all), all);
    vector_bool lt8 = asc_lt(lane_i, asc_duplicate_scalar(int32_t(8), all), all);
    vector_bool is15 = asc_eq(bk_i, asc_duplicate_scalar(int32_t(15), all), all);

    vector_float st_f = asc_select(asc_gather(v_ac0, g_st),
                        asc_select(asc_gather(v_ac1, g_st), asc_gather(v_ac2, g_st), lt8), lt4);
    vector_float st_b = asc_add(st_f, bias23, all);
    vector_int32_t st_i = asc_and(reinterpret_cast<vector_int32_t&>(st_b), mask22, all);
    vector_int32_t prev_hi = asc_loadalign(plan_i32 + 128u);
    st_i = asc_select(prev_hi, st_i, is15);

    if (!is_pass3) {
        asc_storealign(plan_i32 + 128u, st_i, all);
    } else {
        vector_int32_t idx_ge_i = asc_select(asc_duplicate_scalar(int32_t(15), all),
                                             asc_add_scalar(bk_i, -1, all),
                                             asc_eq(bk_i, asc_duplicate_scalar(int32_t(0), all), all));
        vector_uint32_t g_ge = asc_add(base_16, reinterpret_cast<vector_uint32_t&>(idx_ge_i), all);
        vector_float ge_f = asc_select(asc_gather(v_ac0, g_ge),
                            asc_select(asc_gather(v_ac1, g_ge), asc_gather(v_ac2, g_ge), lt8), lt4);
        vector_float ge_b = asc_add(ge_f, bias23, all);
        vector_int32_t ge_i = asc_and(reinterpret_cast<vector_int32_t&>(ge_b), mask22, all);
        vector_int32_t eq_i = asc_sub(ge_i, st_i, all);
        asc_storealign(plan_i32, st_i, all);
        asc_storealign(plan_i32 + 64u, eq_i, all);
    }
}

__simd_vf__ inline void ag_active_mask64_simd(__ubuf__ uint32_t* out_mask_u32, __ubuf__ int32_t* codes_ub,
                                              unsigned n_vec, int32_t cutoff) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_uint32_t lsb = asc_and(lane_u, asc_duplicate_scalar(1u, all), all);
    vector_bool is_odd = asc_eq(reinterpret_cast<vector_int32_t&>(lsb), asc_duplicate_scalar(int32_t(1), all), all);
    vector_int32_t cm1 = asc_duplicate_scalar(cutoff - 1, all);
    vector_uint32_t zero_u = asc_duplicate_scalar(0u, all);
    vector_uint32_t lo32 = zero_u;
    vector_uint32_t hi32 = zero_u;
    const unsigned lim0 = (n_vec < 32u) ? n_vec : 32u;
    for (unsigned v = 0u; v < lim0; ++v) {
        vector_int32_t mx = asc_duplicate(asc_reduce_max(asc_loadalign(codes_ub + v * 64u), all), all);
        lo32 = asc_or(lo32, asc_select(asc_duplicate_scalar(1u << v, all), zero_u, asc_lt(cm1, mx, all)), all);
    }
    for (unsigned v = 32u; v < n_vec; ++v) {
        vector_int32_t mx = asc_duplicate(asc_reduce_max(asc_loadalign(codes_ub + v * 64u), all), all);
        hi32 = asc_or(hi32, asc_select(asc_duplicate_scalar(1u << (v - 32u), all), zero_u, asc_lt(cm1, mx, all)), all);
    }
    asc_storealign(out_mask_u32, asc_select(hi32, lo32, is_odd), m8);
}

__simd_vf__ inline void ag_gather_vecs64_simd(
        __ubuf__ int32_t* dst, __ubuf__ int32_t* src,
        uint64_t idx0, uint64_t idx1, uint64_t idx2, uint64_t idx3, unsigned k) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (unsigned av = 0u; av < k; ++av) {
        const uint64_t word = (av < 10u) ? (idx0 >> (av * 6u))
                            : ((av < 20u) ? (idx1 >> ((av - 10u) * 6u))
                            : ((av < 30u) ? (idx2 >> ((av - 20u) * 6u))
                                          : (idx3 >> ((av - 30u) * 6u))));
        const unsigned sv = static_cast<unsigned>(word & 63ULL);
        asc_storealign(dst + av * 64u, asc_loadalign(src + sv * 64u), all);
    }
}

__simd_vf__ inline void ag_count_pack15_best_l20_simd(__ubuf__ int32_t* out2_i32, __ubuf__ int32_t* codes_ub,
                                                      unsigned n_vec, int32_t cutoff, int32_t step) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t li = asc_arange(int32_t(0));
    vector_float one_f = asc_duplicate_scalar(1.0f, all);
    vector_float zero_f = asc_duplicate_scalar(0.0f, all);
    vector_float packed = zero_f;
    {
        vector_int32_t m0 = asc_duplicate_scalar(cutoff + 1 * step - 1, all);
        vector_int32_t m1 = asc_duplicate_scalar(cutoff + 2 * step - 1, all);
        vector_int32_t m2 = asc_duplicate_scalar(cutoff + 3 * step - 1, all);
        vector_int32_t m3 = asc_duplicate_scalar(cutoff + 4 * step - 1, all);
        vector_int32_t m4 = asc_duplicate_scalar(cutoff + 5 * step - 1, all);
        vector_int32_t m5 = asc_duplicate_scalar(cutoff + 6 * step - 1, all);
        vector_int32_t m6 = asc_duplicate_scalar(cutoff + 7 * step - 1, all);
        vector_int32_t m7 = asc_duplicate_scalar(cutoff + 8 * step - 1, all);
        vector_float a0 = zero_f, a1 = zero_f, a2 = zero_f, a3 = zero_f;
        vector_float a4 = zero_f, a5 = zero_f, a6 = zero_f, a7 = zero_f;
        for (unsigned v = 0u; v < n_vec; ++v) {
            vector_int32_t c = asc_loadalign(codes_ub + v * 64u);
            a0 = asc_add(a0, asc_select(one_f, zero_f, asc_lt(m0, c, all)), all);
            a1 = asc_add(a1, asc_select(one_f, zero_f, asc_lt(m1, c, all)), all);
            a2 = asc_add(a2, asc_select(one_f, zero_f, asc_lt(m2, c, all)), all);
            a3 = asc_add(a3, asc_select(one_f, zero_f, asc_lt(m3, c, all)), all);
            a4 = asc_add(a4, asc_select(one_f, zero_f, asc_lt(m4, c, all)), all);
            a5 = asc_add(a5, asc_select(one_f, zero_f, asc_lt(m5, c, all)), all);
            a6 = asc_add(a6, asc_select(one_f, zero_f, asc_lt(m6, c, all)), all);
            a7 = asc_add(a7, asc_select(one_f, zero_f, asc_lt(m7, c, all)), all);
        }
        packed = asc_select(asc_duplicate(asc_reduce_sum(a0, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(0), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a1, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(1), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a2, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(2), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a3, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(3), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a4, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(4), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a5, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(5), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a6, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(6), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a7, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(7), all), all));
    }
    {
        vector_int32_t m0 = asc_duplicate_scalar(cutoff + 9 * step - 1, all);
        vector_int32_t m1 = asc_duplicate_scalar(cutoff + 10 * step - 1, all);
        vector_int32_t m2 = asc_duplicate_scalar(cutoff + 11 * step - 1, all);
        vector_int32_t m3 = asc_duplicate_scalar(cutoff + 12 * step - 1, all);
        vector_int32_t m4 = asc_duplicate_scalar(cutoff + 13 * step - 1, all);
        vector_int32_t m5 = asc_duplicate_scalar(cutoff + 14 * step - 1, all);
        vector_int32_t m6 = asc_duplicate_scalar(cutoff + 15 * step - 1, all);
        vector_float a0 = zero_f, a1 = zero_f, a2 = zero_f, a3 = zero_f;
        vector_float a4 = zero_f, a5 = zero_f, a6 = zero_f;
        for (unsigned v = 0u; v < n_vec; ++v) {
            vector_int32_t c = asc_loadalign(codes_ub + v * 64u);
            a0 = asc_add(a0, asc_select(one_f, zero_f, asc_lt(m0, c, all)), all);
            a1 = asc_add(a1, asc_select(one_f, zero_f, asc_lt(m1, c, all)), all);
            a2 = asc_add(a2, asc_select(one_f, zero_f, asc_lt(m2, c, all)), all);
            a3 = asc_add(a3, asc_select(one_f, zero_f, asc_lt(m3, c, all)), all);
            a4 = asc_add(a4, asc_select(one_f, zero_f, asc_lt(m4, c, all)), all);
            a5 = asc_add(a5, asc_select(one_f, zero_f, asc_lt(m5, c, all)), all);
            a6 = asc_add(a6, asc_select(one_f, zero_f, asc_lt(m6, c, all)), all);
        }
        packed = asc_select(asc_duplicate(asc_reduce_sum(a0, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(8), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a1, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(9), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a2, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(10), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a3, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(11), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a4, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(12), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a5, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(13), all), all));
        packed = asc_select(asc_duplicate(asc_reduce_sum(a6, all), all), packed, asc_eq(li, asc_duplicate_scalar(int32_t(14), all), all));
    }
    ag_best15_extract_reg(out2_i32, packed, 2047.0f, all);
}

__simd_vf__ inline void ag_l20_extract_best15_vf(__ubuf__ int32_t* out2_i32, __ubuf__ float* bcnts_acc) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    ag_best15_extract_reg(out2_i32, asc_loadalign(bcnts_acc), 2047.0f, all);
}

__aicore__ inline void ag_load_slice_chunk_ub(
        __ubuf__ int32_t* slice_ub, __gm__ int32_t* codes_row,
        unsigned t_lo, unsigned vc0, unsigned vc_n, unsigned visible) {
    const unsigned first_c = (t_lo + vc0) * 64u;
    asc_copy_gm2ub_align(slice_ub, codes_row + first_c, vc_n * 64u * sizeof(int32_t));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (first_c + vc_n * 64u > visible) {
        const int32_t valid_last = static_cast<int32_t>(visible - (first_c + (vc_n - 1u) * 64u));
        ag_mask_tail_neg1_64(slice_ub + (vc_n - 1u) * 64u, valid_last);
    }
    asc_sync_pipe(PIPE_V);
}

__aicore__ inline void ag_load_build_bval_chunk_ub(
        __ubuf__ int32_t* bval, __ubuf__ float* bmax_f, __gm__ float* bmax_gm,
        unsigned bv0, unsigned bv_n, unsigned n_data_bvec, unsigned tiles, unsigned newest) {
    const unsigned data_bv = (bv0 < n_data_bvec)
        ? ((n_data_bvec - bv0 < bv_n) ? (n_data_bvec - bv0) : bv_n)
        : 0u;
    if (data_bv > 0u) {
        const unsigned max_fl = tiles * 8u - bv0 * 64u;
        const unsigned load_fl = (max_fl < data_bv * 64u) ? max_fl : (data_bv * 64u);
        asc_copy_gm2ub_align(bmax_f, bmax_gm + bv0 * 64u, load_fl * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    ag_l20_build_bval16_nonneg(bval, bmax_f, bv_n, data_bv, static_cast<int32_t>(newest), bv0 * 64u);
    asc_sync_pipe(PIPE_V);
}

__simd_vf__ inline void ag_win_bitmask64_simd(__ubuf__ uint32_t* mask_u32, __ubuf__ int32_t* codes_ub,
                                              unsigned n_vec, int32_t cutoff, bool eq_only) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_float zero_f = asc_duplicate_scalar(0.0f, all);
    vector_float bias23 = asc_duplicate_scalar(8388608.0f, all);
    vector_uint32_t mask22 = asc_duplicate_scalar(0x3FFFFFu, all);
    vector_int32_t cv = asc_duplicate_scalar(cutoff, all);
    vector_uint32_t lsb = asc_and(lane_u, asc_duplicate_scalar(1u, all), all);
    vector_bool is_odd = asc_eq(reinterpret_cast<vector_int32_t&>(lsb), asc_duplicate_scalar(int32_t(1), all), all);

    vector_uint32_t e0 = asc_shiftleft_scalar(asc_add_scalar(lane_u, 127u, all), 23, all);
    vector_float w0 = asc_select(reinterpret_cast<vector_float&>(e0), zero_f,
                                 asc_lt(lane_i, asc_duplicate_scalar(int32_t(22), all), all));
    vector_uint32_t e1 = asc_shiftleft_scalar(asc_add_scalar(lane_u, 105u, all), 23, all);
    vector_float w1 = asc_select(reinterpret_cast<vector_float&>(e1), zero_f,
                                 asc_lt(lane_i, asc_duplicate_scalar(int32_t(44), all), all));
    w1 = asc_select(w1, zero_f, asc_lt(asc_duplicate_scalar(int32_t(21), all), lane_i, all));
    vector_uint32_t e2 = asc_shiftleft_scalar(asc_add_scalar(lane_u, 83u, all), 23, all);
    vector_float w2 = asc_select(reinterpret_cast<vector_float&>(e2), zero_f,
                                 asc_lt(asc_duplicate_scalar(int32_t(43), all), lane_i, all));

    for (unsigned v = 0u; v < n_vec; ++v) {
        vector_int32_t c = asc_loadalign(codes_ub + v * 64u);
        vector_bool hit = eq_only ? asc_eq(c, cv, all) : asc_lt(cv, c, all);
        vector_float b0 = asc_add(asc_duplicate(asc_reduce_sum(asc_select(w0, zero_f, hit), all), all), bias23, all);
        vector_float b1 = asc_add(asc_duplicate(asc_reduce_sum(asc_select(w1, zero_f, hit), all), all), bias23, all);
        vector_float b2 = asc_add(asc_duplicate(asc_reduce_sum(asc_select(w2, zero_f, hit), all), all), bias23, all);
        vector_uint32_t m0 = asc_and(reinterpret_cast<vector_uint32_t&>(b0), mask22, all);
        vector_uint32_t m1 = asc_and(reinterpret_cast<vector_uint32_t&>(b1), mask22, all);
        vector_uint32_t m2 = asc_and(reinterpret_cast<vector_uint32_t&>(b2), mask22, all);
        vector_uint32_t lo32 = asc_or(m0, asc_shiftleft_scalar(m1, 22, all), all);
        vector_uint32_t hi32 = asc_or(asc_shiftright_scalar(m1, 10, all), asc_shiftleft_scalar(m2, 12, all), all);
        asc_storealign(mask_u32 + v * 8u, asc_select(hi32, lo32, is_odd), m8);
    }
}

__simd_vf__ inline void ag_merge10_contiguous_simd(
        __ubuf__ int32_t* outp, __ubuf__ int32_t* wbufs,
        uint64_t takes_lo, uint64_t takes_hi) {
    constexpr unsigned WBufStride = 576u; // 9 * 64 int32s (256B aligned!)
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_int32_t zero_i = asc_duplicate_scalar(int32_t(0), all);
    vector_int32_t c63_i = asc_duplicate_scalar(int32_t(63), all);
    vector_uint32_t mask31 = asc_duplicate_scalar(0x7FFFFFFFu, all);
    vector_uint32_t cur_out = asc_duplicate_scalar(0u, all);
    unsigned out_pos = 0u;

    for (unsigned w = 0u; w < 10u; ++w) {
        const uint64_t word = (w < 6u) ? (takes_lo >> (w * 10u)) : (takes_hi >> ((w - 6u) * 10u));
        const unsigned take = static_cast<unsigned>(word & 0x3FFULL);
        if (take == 0u) continue;
        __ubuf__ uint32_t* src_w = reinterpret_cast<__ubuf__ uint32_t*>(wbufs + w * WBufStride);
        for (unsigned sv = 0u; sv < take; sv += 64u) {
            const unsigned n = (take - sv < 64u) ? (take - sv) : 64u;
            const unsigned rem = out_pos & 63u;
            vector_uint32_t v_src = asc_and(asc_loadalign(src_w + sv), mask31, all);
            vector_int32_t diff = asc_add_scalar(lane_i, -static_cast<int32_t>(rem), all);
            vector_int32_t idx_lo = asc_select(zero_i, diff, asc_lt(diff, zero_i, all));
            vector_uint32_t sh_lo = asc_gather(v_src, reinterpret_cast<vector_uint32_t&>(idx_lo));
            cur_out = asc_select(sh_lo, cur_out,
                                 asc_lt(asc_duplicate_scalar(static_cast<int32_t>(rem) - 1, all), lane_i, all));
            if (rem + n >= 64u) {
                asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(outp + (out_pos & ~63u)), cur_out, all);
                const unsigned carry_off = 64u - rem;
                if (carry_off < n) {
                    vector_int32_t sum = asc_add_scalar(lane_i, static_cast<int32_t>(carry_off), all);
                    vector_int32_t idx_hi = asc_select(c63_i, sum, asc_lt(c63_i, sum, all));
                    cur_out = asc_gather(v_src, reinterpret_cast<vector_uint32_t&>(idx_hi));
                }
            }
            out_pos += n;
        }
    }
    if ((out_pos & 63u) != 0u) {
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(outp + (out_pos & ~63u)), cur_out, all);
    }
}

// Decoupled V--->V Unbranched 4-Pass (4+4+4+4) + Pure-SIMD Winner Merge Top-512!
// - Restores 100% hardware VF loop pipelining (8 sweeps / 60 reduce_sums vs 16 sweeps / 125 reduce_sums!)
// - Eliminates ALL scalar PIPE_S float loops, slice_ub loads, AND Phase 3 512-element scalar copy (~8 us saved!)
// - Moves WB Wave 1 preload to Gather Phase 2 so AIC work in blocks_select is only WQ_B + WA (~7.2 us)!
template <int SpecSource = -1, int Role = 0, bool Wide = false, bool RowSplit = false, bool Bracket = false,
          int Short = 0>
__aicore__ inline void ag_blocks_select_mx8_overlap_body(
        __gm__ int32_t* codes, __gm__ int32_t* allowed, __gm__ int32_t* picks,
        __gm__ int32_t* hist_gm, __gm__ int32_t* meta_gm,
        unsigned pos, unsigned source, unsigned pad,
        __gm__ uint8_t* ring_u8, __gm__ uint8_t* new_kv_u8, __gm__ uint8_t* kv_ring_u8,
        __gm__ uint8_t* mx_ws,
        __gm__ uint8_t* b_jq, __gm__ uint8_t* sb_jq,
        __gm__ float* joint_q_16, __gm__ float* table, __gm__ uint8_t* q_rot16_u8,
        __gm__ uint8_t* b_wa, __gm__ uint8_t* sb_wa,
        __gm__ uint8_t* b_wb, __gm__ uint8_t* sb_wb,
        bool wb0_preloaded = false, bool defer_wb1 = false, unsigned pair_id = 0) {
    constexpr bool MaybeS1 = (SpecSource < 0 || SpecSource == 1);
    const unsigned src = (SpecSource >= 0) ? static_cast<unsigned>(SpecSource) : source;
    constexpr unsigned HStride = 544u;
    constexpr unsigned MStride = kIndexedMetaStride;
    constexpr unsigned SliceChunkVec = 448u; // 1 chunk up to 286,720 tokens on r=1 (512K on r=2); 2 chunks at 512K r=1!
    const unsigned bid = static_cast<unsigned>(block_idx);
    const unsigned ratio = (src == 2u) ? 2u : 1u;
    unsigned pid = 0u;
    bool active = false;
    unsigned r = 0u, lane = 0u, visible = 0u, tiles = 0u, t_lo = 0u, t_hi = 0u, my_nvec = 0u;
    int32_t cutoff = 0;
    int32_t strict = 0;
    unsigned my_take = 0u, my_start = 0u;
    int32_t my_take_ties = 0;
    uint64_t takes_lo = 0ULL;
    uint64_t takes_hi = 0ULL;

    __gm__ uint8_t* a_qr = mx_ws + ag_idx_mx8::MXWS_A_QR;
    __gm__ uint8_t* sa_qr_priv = mx_ws + ag_idx_mx8::MXWS_SA_QR_PRIV;
    __gm__ uint16_t* q_rot16_u16 = reinterpret_cast<__gm__ uint16_t*>(q_rot16_u8);

    // AIC runs ONE NON-STOP STREAM (WQ_B load -> WQ_B Cube -> WA load -> WB1 load) with 100% exclusive HBM BW!
    if constexpr (Role != 2) if ASC_IS_AIC {
        __cbuf__ uint8_t* x_all = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __cbuf__ uint8_t* xs_all = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(20480);
        ag_idx_mx8::prefetch_mx8_full_l1<1280, 8192, 128, 24576, 30720>(b_jq, sb_jq, bid);
        ag_idx_mx8::read_l1(x_all, a_qr, 5u * 4096u);
        ag_idx_mx8::read_l1(xs_all, sa_qr_priv, 5u * 128u);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        ag_idx_mx8::mmad_mx8_from_l1<1280, 8192, 128>(
            x_all, xs_all,
            (__cbuf__ uint8_t*)asc_get_phy_buf_addr(24576),
            (__cbuf__ uint8_t*)asc_get_phy_buf_addr(30720),
            joint_q_16, bid, 6u, 0u);
        asc_sync_pipe(PIPE_ALL);
        if constexpr (Short == 6 && !MaybeS1) {
            // Consumers need all Q blocks. WA and WB are only read after
            // the caller's full-grid barrier, so their loads may overlap.
            asc_sync_inter_arrive(PIPE_FIX, 11);
            asc_sync_inter_wait(PIPE_S, 11);
            asc_sync_intra_arrive(PIPE_S, 13);
            asc_sync_intra_arrive(PIPE_S, 29);
        }
        ag_idx_mx8::prefetch_mx8_full_l1<4096, 1024, 32, 163840, 167936>(b_wa, sb_wa, bid);
        if (!wb0_preloaded) {
            ag_idx_mx8::prefetch_mx8_full_l1<1024, 5120, 80, 299008, 301568>(b_wb, sb_wb, bid);
        }
        if (!defer_wb1) {
            ag_idx_mx8::prefetch_mx8_full_l1<1024, 5120, 80, 383488, 386048>(b_wb, sb_wb, bid + 32u);
        }
    }

    if ASC_IS_AIV {
        const unsigned select_tile = ((bid & 15u) == 15u) ? 30u : bid - (bid >> 4);
        pid = select_tile * 2u + static_cast<unsigned>(asc_get_sub_block_id());
        active = pid < 60u;
        r = pid / 10u;
        lane = pid % 10u;
        if constexpr (RowSplit) active = active && (r / 2u == pair_id);
        if constexpr (Role != 1) {
        visible = active ? ((pos + r + 1u) / ratio) : 0u;
        tiles = (visible + 63u) / 64u;
        t_lo = (lane * tiles) / 10u;
        t_hi = ((lane + 1u) * tiles) / 10u;
        my_nvec = t_hi - t_lo;

        __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ int32_t* pbuf = reinterpret_cast<__ubuf__ int32_t*>(ub_base);                // 2304 B
        __ubuf__ float* my_cnts = reinterpret_cast<__ubuf__ float*>(ub_base + 2304);          // 256 B
        __ubuf__ float* all_cnts = reinterpret_cast<__ubuf__ float*>(ub_base + 2560);         // 1024 B
        __ubuf__ int32_t* best_ub = reinterpret_cast<__ubuf__ int32_t*>(ub_base + 3584);      // 256 B
        __ubuf__ int32_t* plan_i32 = reinterpret_cast<__ubuf__ int32_t*>(ub_base + 3840);     // 768 B
        __ubuf__ uint32_t* gt_u32 = reinterpret_cast<__ubuf__ uint32_t*>(ub_base + 4608);     // 14336 B (448x32 B)
        __ubuf__ uint32_t* eq_u32 = reinterpret_cast<__ubuf__ uint32_t*>(ub_base + 18944);    // 14336 B (448x32 B)
        __ubuf__ float* has_win = reinterpret_cast<__ubuf__ float*>(ub_base + 33280);         // 14336 B (448x32 B)
        __ubuf__ int32_t* slice_ub = reinterpret_cast<__ubuf__ int32_t*>(ub_base + 47616);    // 114688 B (448x256 B -> ends at 162,304 B < 192 KiB!)

        const bool single_chunk = (my_nvec <= SliceChunkVec);

        if (active) {
            ag_zero_f32_vecs(reinterpret_cast<__ubuf__ float*>(plan_i32 + 128u), 1u);
            if (my_nvec > 0u && single_chunk) {
                ag_load_slice_chunk_ub(slice_ub, codes + r * pad, t_lo, 0u, my_nvec, visible);
            } else {
                asc_sync_pipe(PIPE_V);
            }
        }

        __gm__ float* meta_f32 = reinterpret_cast<__gm__ float*>(meta_gm);
        // Most BF16 cutoffs occupy a small part of the 16-bit ordinal range.
        // Probe a broad positive bracket first. Only an interior result proves
        // the 512th score is in a single 256-code bin. On either open edge,
        // search all 16 bits from scratch. Every AIV still visits every
        // rendezvous, including inactive lanes and lanes on the fast path.
        bool enclosed = false;
        if constexpr (Bracket) cutoff = 0xb700;
        for (int digit = Bracket ? 16 : 12; digit >= 0; digit -= 4) {
            const bool probe = Bracket && digit == 16;
            const bool search = active && !(Bracket && enclosed && digit >= 8);
            const int shift = probe ? 8 : digit;
            const unsigned p_off = ((static_cast<unsigned>(digit) >> 2) & 1u) ? 0u : 160u;
            const bool is_pass3 = (digit == 0);
            if (search) {
                if (my_nvec > 0u) {
                    if (Short >= 2 && my_nvec < 32u) {
                        ag_count_short_simd(my_cnts, slice_ub, my_nvec, cutoff, 1 << shift);
                    } else if (single_chunk) {
                        ag_count_pack16_simd(my_cnts, slice_ub, my_nvec, cutoff, 1 << shift, false);
                    } else {
                        for (unsigned vc0 = 0u; vc0 < my_nvec; vc0 += SliceChunkVec) {
                            const unsigned vc_n = (my_nvec - vc0 < SliceChunkVec) ? (my_nvec - vc0) : SliceChunkVec;
                            ag_load_slice_chunk_ub(slice_ub, codes + r * pad, t_lo, vc0, vc_n, visible);
                            ag_count_pack16_simd(my_cnts, slice_ub, vc_n, cutoff, 1 << shift, vc0 > 0u);
                            // The next DMA reuses the vector input buffer.
                            if (vc0 + vc_n < my_nvec) {
                                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
                                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
                            }
                            asc_sync_pipe(PIPE_V);
                        }
                    }
                } else {
                    ag_zero_f32_vecs(my_cnts, 1u);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(meta_f32 + r * MStride + p_off + lane * 16u, my_cnts, 16u * sizeof(float));
            }
            ag_rendezvous_aiv_only();
            if (search) {
                asc_copy_gm2ub_align(all_cnts, meta_f32 + r * MStride + p_off, 160u * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                ag_sum10x16_plan_simd(best_ub, plan_i32, all_cnts, is_pass3);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                const int32_t best_k = best_ub[0];
                cutoff += best_k << shift;
                if (best_k < 15) {
                    strict = best_ub[1];
                }
                if (probe) {
                    enclosed = best_k > 0 && best_k < 15;
                    if (!enclosed) {
                        cutoff = strict = 0;
                        ag_zero_f32_vecs(reinterpret_cast<__ubuf__ float*>(plan_i32 + 128u), 1u);
                        asc_sync_pipe(PIPE_V);
                    }
                }

                if (is_pass3 && Short) {
                    // The slices are consecutive in key order. Earlier lanes
                    // own the first ties, so their strict and equal prefixes
                    // determine this lane's exact subrange of picks.
                    int32_t prior_gt = 0, prior_eq = 0;
                    for (unsigned w = 0u; w < lane; ++w) {
                        prior_gt += plan_i32[w];
                        prior_eq += plan_i32[64u + w];
                    }
                    const int32_t ties = 512 - strict;
                    const int32_t taken = prior_eq < ties ? prior_eq : ties;
                    const int32_t mine = plan_i32[64u + lane];
                    my_start = static_cast<unsigned>(prior_gt + taken);
                    my_take_ties = mine < ties - taken ? mine : ties - taken;
                    my_take = static_cast<unsigned>(plan_i32[lane] + my_take_ties);
                } else if (is_pass3) {
                    const int32_t ties_need = (512 - strict > 0) ? (512 - strict) : 0;
                    int32_t rem_ties = ties_need;
                    unsigned acc_out = 0u;
                    for (unsigned w = 0u; w < 10u; ++w) {
                        const int32_t sw = plan_i32[w];
                        const int32_t ew = (rem_ties > 0) ? plan_i32[64u + w] : 0;
                        const int32_t tw = (ew < rem_ties) ? ew : rem_ties;
                        rem_ties -= tw;
                        unsigned take_w = static_cast<unsigned>(sw + tw);
                        if (acc_out + take_w > 512u) take_w = 512u - acc_out;
                        acc_out += take_w;
                        if (w == lane) {
                            my_take = take_w;
                            my_take_ties = tw;
                        }
                        if (lane == 0u) {
                            if (w < 6u) takes_lo |= (static_cast<uint64_t>(take_w) << (w * 10u));
                            else        takes_hi |= (static_cast<uint64_t>(take_w) << ((w - 6u) * 10u));
                        }
                    }
                }
            }
        }

        // Phase 2 (90% of workers skip eq_u32! ZERO wcnts GM write! Guaranteed sum(my_cnt) == 512!):
        if (active) {
            unsigned my_cnt = 0u;
            int32_t local_ties = 0;
            // For up to 2048 visible blocks lane 1 admits all of them
            // without reading any block maxima. Check each row separately.
            const bool need_bmax = src == 1u && (Short < 2 || visible > 2048u * 8u);
            for (unsigned vc0 = 0u; vc0 < my_nvec; vc0 += SliceChunkVec) {
                const unsigned vc_n = (my_nvec - vc0 < SliceChunkVec) ? (my_nvec - vc0) : SliceChunkVec;
                if (!single_chunk) {
                    ag_load_slice_chunk_ub(slice_ub, codes + r * pad, t_lo, vc0, vc_n, visible);
                }
                if constexpr (MaybeS1) {
                    if (need_bmax) {
                        ag_block_max8_packed(has_win, slice_ub, vc_n);
                    }
                }
                // gt_u32 is 14 KiB. Reserve one vector of padding for
                // unaligned stores and fall back for wider slices.
                if constexpr (Short >= 3) {
                    if (!need_bmax && my_nvec <= 55u) {
                        if (my_take > 0u) {
                            const int32_t first = int32_t(t_lo * 64u);
                            int32_t tie_end = my_take_ties ? int32_t(visible) : 0;
                            if (my_take_ties > 0 && my_take_ties < plan_i32[64u + lane]) {
                                __ubuf__ int32_t* eq = reinterpret_cast<__ubuf__ int32_t*>(gt_u32);
                                ag_compact_short<true>(eq, slice_ub, vc_n, first, cutoff, 0);
                                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                                tie_end = eq[my_take_ties - 1] + 1;
                            }
                            ag_compact_short<false>(pbuf, slice_ub, vc_n, first, cutoff, tie_end);
                            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                            my_cnt = my_take;
                        }
                        continue;
                    }
                }
                if (my_take > 0u) {
                    ag_win_bitmask64_simd(gt_u32, slice_ub, vc_n, cutoff, false);
                    if (my_take_ties > 0) {
                        ag_win_bitmask64_simd(eq_u32, slice_ub, vc_n, cutoff, true);
                    }
                }
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                if constexpr (MaybeS1) {
                    if (need_bmax) {
                        asc_copy_ub2gm_align(reinterpret_cast<__gm__ float*>(meta_gm + r * MStride + 448u) + (t_lo + vc0) * 8u,
                                             has_win, vc_n * 8u * sizeof(float));
                    }
                }
                if (my_take > 0u) {
                    const unsigned first_c = (t_lo + vc0) * 64u;
                    __ubuf__ uint64_t* gt_u64 = reinterpret_cast<__ubuf__ uint64_t*>(gt_u32);
                    if (my_take_ties <= 0) {
                        for (unsigned v = 0u; v < vc_n; ++v) {
                            uint64_t gt_m = gt_u64[v * 4u];
                            if (gt_m == 0ULL) continue;
                            const unsigned pos_base = first_c + v * 64u;
                            while (gt_m) {
                                const unsigned bit = static_cast<unsigned>(__builtin_ctzll(gt_m));
                                gt_m &= (gt_m - 1ULL);
                                pbuf[my_cnt++] = static_cast<int32_t>(pos_base + bit);
                            }
                        }
                    } else {
                        __ubuf__ uint64_t* eq_u64 = reinterpret_cast<__ubuf__ uint64_t*>(eq_u32);
                        for (unsigned v = 0u; v < vc_n; ++v) {
                            const uint64_t gt_m = gt_u64[v * 4u];
                            const uint64_t eq_m = (local_ties < my_take_ties) ? eq_u64[v * 4u] : 0ULL;
                            uint64_t m = gt_m | eq_m;
                            if (m == 0ULL) continue;
                            const unsigned pos_base = first_c + v * 64u;
                            while (m) {
                                const unsigned bit = static_cast<unsigned>(__builtin_ctzll(m));
                                m &= (m - 1ULL);
                                if ((gt_m >> bit) & 1ULL) {
                                    pbuf[my_cnt++] = static_cast<int32_t>(pos_base + bit);
                                } else if (local_ties < my_take_ties) {
                                    pbuf[my_cnt++] = static_cast<int32_t>(pos_base + bit);
                                    local_ties += 1;
                                }
                            }
                        }
                    }
                }
                if (!single_chunk) {
                    asc_sync_pipe(PIPE_ALL);
                }
            }
            // The byte-count DMA supports unaligned GM offsets. Rounding
            // here would overwrite the next lane's first winners.
            const unsigned write_n = Short ? my_cnt : ((my_cnt + 7u) & ~7u);
            if (write_n > 0u) {
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                __gm__ int32_t* dst = Short ? picks + r * 512u + my_start
                                            : hist_gm + (r * 10u + lane) * HStride;
                asc_copy_ub2gm_align(dst, pbuf, write_n * sizeof(int32_t));
            }
        }
    }
    }
    // Direct writers do not read other lanes' winners. Publish Q once
    // every cube has finished it, without waiting for the slowest AIV.
    // The caller's full barrier protects picks before gather or exchange.
    if constexpr (Short == 6 && !MaybeS1) {
        if ASC_IS_AIV {
            asc_sync_pipe(PIPE_ALL);
            asc_sync_intra_wait(PIPE_S, 13);
        }
    } else if constexpr (Short >= 4 && !MaybeS1) {
        asc_sync_pipe(PIPE_ALL);
        if ASC_IS_AIC {
            asc_sync_inter_arrive(PIPE_FIX, 11);
            asc_sync_inter_wait(PIPE_S, 11);
            asc_sync_intra_arrive(PIPE_S, 13);
            asc_sync_intra_arrive(PIPE_S, 29);
        }
        if ASC_IS_AIV {
            asc_sync_intra_wait(PIPE_S, 13);
        }
    } else {
        ag_rendezvous();
    }

    // Phase 3: lane==0 ZERO-PIPE_S pure-SIMD merge (takes_lo/takes_hi ALREADY known!) || lane==1 L20 || lanes 2..9 kv_ring+Q_rot16!
    if ASC_IS_AIV {
        if (!Short && Role != 1 && active && lane == 0u) {
            constexpr unsigned WBufStride = 576u; // 9 * 64 int32s (256B aligned!)
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            __ubuf__ int32_t* wbufs = reinterpret_cast<__ubuf__ int32_t*>(ub);             // 23040 B
            __ubuf__ int32_t* outp = reinterpret_cast<__ubuf__ int32_t*>(ub + 23040);      // 2048 B
            for (unsigned w = 0u; w < 10u; ++w) {
                const uint64_t word = (w < 6u) ? (takes_lo >> (w * 10u)) : (takes_hi >> ((w - 6u) * 10u));
                const unsigned take_w = static_cast<unsigned>(word & 0x3FFULL);
                if (take_w > 0u) {
                    const unsigned read_n = (take_w + 7u) & ~7u;
                    asc_copy_gm2ub_align(wbufs + w * WBufStride, hist_gm + (r * 10u + w) * HStride,
                                         read_n * sizeof(int32_t));
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ag_merge10_contiguous_simd(outp, wbufs, takes_lo, takes_hi);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(picks + r * 512u, outp, 512u * sizeof(int32_t));
        } else if constexpr (Role != 1 && MaybeS1) {
            if (src == 1u && active && lane == 1u) {
            constexpr unsigned BChunkVec = 352u; // 1 chunk up to 180,224 tokens; <=3 chunks up to 512K!
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            __ubuf__ float* bmax_f = reinterpret_cast<__ubuf__ float*>(ub);                  // 90112 B (in-place -> bval!)
            __ubuf__ int32_t* bval = reinterpret_cast<__ubuf__ int32_t*>(ub);                // 90112 B
            __ubuf__ int32_t* bkeep = reinterpret_cast<__ubuf__ int32_t*>(ub + 90112);       // 90112 B
            __ubuf__ int32_t* bk_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 180224);      // 256 B
            __ubuf__ float* bcnts_acc = reinterpret_cast<__ubuf__ float*>(ub + 180480);      // 256 B
            __ubuf__ float* bcnts_tmp = reinterpret_cast<__ubuf__ float*>(ub + 180736);      // 256 B
            __ubuf__ uint32_t* beq_u32 = reinterpret_cast<__ubuf__ uint32_t*>(ub + 180992);  // 11264 B (352x32 B -> 192,256 B < 192 KiB!)

            const unsigned newest = (visible - 1u) / 8u;
            const unsigned n_blocks = pad / 8u;
            const unsigned max_vis_blocks = (((pos + 69u) / 64u) * 8u + 63u) & ~63u;
            const unsigned write_blocks = (max_vis_blocks < n_blocks) ? max_vis_blocks : n_blocks;
            const unsigned n_bvec = (write_blocks + 63u) / 64u;
            const unsigned n_data_bvec = (tiles + 7u) / 8u;
            __gm__ float* bmax_gm = reinterpret_cast<__gm__ float*>(meta_gm + r * MStride + 448u);

            if (newest <= 2047u) {
                ag_l20_bkeep_all_visible(bkeep, n_bvec, static_cast<int32_t>(newest));
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(allowed + r * n_blocks, bkeep, write_blocks * sizeof(int32_t));
            } else if (n_bvec <= BChunkVec) {
                const unsigned load_floats = ((tiles * 8u) < write_blocks) ? (tiles * 8u) : write_blocks;
                asc_copy_gm2ub_align(bmax_f, bmax_gm, load_floats * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                ag_l20_build_bval16_nonneg(bval, bmax_f, n_bvec, n_data_bvec, static_cast<int32_t>(newest), 0u);
                asc_sync_pipe(PIPE_V);
                int32_t b_cut = 0;
                int32_t b_strict = 1; // bval[newest] == 65536 is the unique block >= 65536!
                for (int sh = 12; sh >= 0; sh -= 4) {
                    ag_count_pack15_best_l20_simd(bk_ub, bval, n_bvec, b_cut, 1 << sh);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    const int32_t bk = bk_ub[0];
                    b_cut += bk << sh;
                    if (bk < 15) {
                        b_strict = bk_ub[1];
                    }
                }
                const int32_t b_ties_need = 2048 - b_strict;
                ag_l20_finalize_bkeep(bkeep, bval, n_bvec, b_cut + 1);
                if (b_ties_need > 0) {
                    ag_win_bitmask64_simd(beq_u32, bval, n_bvec, b_cut, true);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    __ubuf__ uint64_t* beq_u64 = reinterpret_cast<__ubuf__ uint64_t*>(beq_u32);
                    int32_t got_ties = 0;
                    for (unsigned bv = 0u; bv < n_bvec && got_ties < b_ties_need; ++bv) {
                        uint64_t m = beq_u64[bv * 4u];
                        while (m && got_ties < b_ties_need) {
                            const unsigned bit = static_cast<unsigned>(__builtin_ctzll(m));
                            m &= (m - 1ULL);
                            bkeep[bv * 64u + bit] = 1;
                            got_ties += 1;
                        }
                    }
                    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                } else {
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                }
                asc_copy_ub2gm_align(allowed + r * n_blocks, bkeep, write_blocks * sizeof(int32_t));
            } else {
                int32_t b_cut = 0;
                int32_t b_strict = 1;
                for (int sh = 12; sh >= 0; sh -= 4) {
                    ag_zero_f32_vecs(bcnts_acc, 1u);
                    asc_sync_pipe(PIPE_V);
                    for (unsigned bv0 = 0u; bv0 < n_bvec; bv0 += BChunkVec) {
                        const unsigned bv_n = (n_bvec - bv0 < BChunkVec) ? (n_bvec - bv0) : BChunkVec;
                        ag_load_build_bval_chunk_ub(bval, bmax_f, bmax_gm, bv0, bv_n, n_data_bvec, tiles, newest);
                        ag_count_pack15_simd(bcnts_tmp, bval, bv_n, b_cut, 1 << sh);
                        // The next DMA reuses the vector input buffer.
                        if (bv0 + bv_n < n_bvec) {
                            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
                            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
                        }
                        asc_sync_pipe(PIPE_V);
                        ag_add_vec64_f32(bcnts_acc, bcnts_tmp);
                        asc_sync_pipe(PIPE_V);
                    }
                    ag_l20_extract_best15_vf(bk_ub, bcnts_acc);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    const int32_t bk = bk_ub[0];
                    b_cut += bk << sh;
                    if (bk < 15) {
                        b_strict = bk_ub[1];
                    }
                }
                const int32_t b_ties_need = 2048 - b_strict;
                int32_t got_ties = 0;
                for (unsigned bv0 = 0u; bv0 < n_bvec; bv0 += BChunkVec) {
                    const unsigned bv_n = (n_bvec - bv0 < BChunkVec) ? (n_bvec - bv0) : BChunkVec;
                    ag_load_build_bval_chunk_ub(bval, bmax_f, bmax_gm, bv0, bv_n, n_data_bvec, tiles, newest);
                    ag_l20_finalize_bkeep(bkeep, bval, bv_n, b_cut + 1);
                    if (got_ties < b_ties_need) {
                        ag_win_bitmask64_simd(beq_u32, bval, bv_n, b_cut, true);
                        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                        __ubuf__ uint64_t* beq_u64 = reinterpret_cast<__ubuf__ uint64_t*>(beq_u32);
                        for (unsigned bv = 0u; bv < bv_n && got_ties < b_ties_need; ++bv) {
                            uint64_t m = beq_u64[bv * 4u];
                            while (m && got_ties < b_ties_need) {
                                const unsigned bit = static_cast<unsigned>(__builtin_ctzll(m));
                                m &= (m - 1ULL);
                                bkeep[bv * 64u + bit] = 1;
                                got_ties += 1;
                            }
                        }
                        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    } else {
                        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    }
                    const unsigned rem_blk = write_blocks - bv0 * 64u;
                    const unsigned copy_blk = (rem_blk < bv_n * 64u) ? rem_blk : (bv_n * 64u);
                    asc_copy_ub2gm_align(allowed + r * n_blocks + bv0 * 64u, bkeep, copy_blk * sizeof(int32_t));
                    asc_sync_pipe(PIPE_ALL);
                }
            }
            }
        }
        if (Role != 2 && pid < 60u && lane >= 2u) {
            const unsigned hq = lane - 2u; // 0..7 -> 6 rows x 8 heads = ALL 48 attention Q heads (1 head per AIV!)
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            __ubuf__ bfloat16_t* buf0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);
            __ubuf__ bfloat16_t* buf1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 8192);
            __ubuf__ float* q_ub = reinterpret_cast<__ubuf__ float*>(ub + 16384);
            __ubuf__ float* tab_ub = reinterpret_cast<__ubuf__ float*>(ub + 18432);
            __ubuf__ uint16_t* q_out_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 18944);

            asc_copy_gm2ub_align(q_ub, joint_q_16 + r * 8192u + hq * 512u, 512u * sizeof(float));
            asc_copy_gm2ub_align(tab_ub, table + (pos + r) * 64u, 64u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);

            if (kv_ring_u8) {
                __gm__ bfloat16_t* ring_gm = reinterpret_cast<__gm__ bfloat16_t*>(ring_u8);
                __gm__ bfloat16_t* new_kv_gm = reinterpret_cast<__gm__ bfloat16_t*>(new_kv_u8);
                __gm__ bfloat16_t* kv_ring_gm = reinterpret_cast<__gm__ bfloat16_t*>(kv_ring_u8);
                const unsigned p0 = pos % 128u;
                const unsigned sl_base = hq * 16u;
                for (unsigned k = 0u; k < 8u; ++k) {
                    const unsigned sl = sl_base + k;
                    const unsigned delta = (sl + 128u - p0) % 128u;
                    __gm__ bfloat16_t* src = (delta <= r) ? (new_kv_gm + delta * 512u) : (ring_gm + sl * 512u);
                    asc_copy_gm2ub_align(buf0 + k * 512u, src, 512u * sizeof(bfloat16_t));
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                for (unsigned k = 0u; k < 8u; ++k) {
                    const unsigned sl = sl_base + 8u + k;
                    const unsigned delta = (sl + 128u - p0) % 128u;
                    __gm__ bfloat16_t* src = (delta <= r) ? (new_kv_gm + delta * 512u) : (ring_gm + sl * 512u);
                    asc_copy_gm2ub_align(buf1 + k * 512u, src, 512u * sizeof(bfloat16_t));
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
                ag_q_rope_pack_512(q_out_ub, q_ub, tab_ub);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);

                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(kv_ring_gm + (r * 128u + sl_base) * 512u, buf0, 8u * 512u * sizeof(bfloat16_t));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                asc_copy_ub2gm_align(kv_ring_gm + (r * 128u + sl_base + 8u) * 512u, buf1, 8u * 512u * sizeof(bfloat16_t));
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
                asc_copy_ub2gm_align(q_rot16_u16 + (r * 16u + hq) * 512u, q_out_ub, 512u * sizeof(uint16_t));
                if constexpr (Role == 1) {
                    // Even ranks use the second joint-Q bank for their partner's Q-B.
                    asc_sync_pipe(PIPE_ALL);
                    asc_copy_gm2ub_align(q_ub, joint_q_16 + r * 8192u + 4096u + hq * 512u, 2048u);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    ag_q_rope_pack_512(q_out_ub, q_ub, tab_ub);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
                    asc_copy_ub2gm_align(q_rot16_u16 + ((Wide ? r * 16u + 8u : (6u + r) * 16u) + hq)*512u, q_out_ub, 1024u);
                }
            } else {
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
                ag_q_rope_pack_512(q_out_ub, q_ub, tab_ub);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
                asc_copy_ub2gm_align(q_rot16_u16 + (r * 16u + hq) * 512u, q_out_ub, 512u * sizeof(uint16_t));
            }
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

// Native MXFP8 Gather-Mix Body :
// - Phase 2 runs pure-SIMD 5-chunk online-softmax + sink + merge5 + MX8 encode (ZERO PIPE_S!)
// - Pre-packs sa_woa_priv via ag_rendezvous_aiv_only() while AIC preloads WB Wave 1 [383488..467968)!
template <bool KvRingReady = true, bool PreloadWeights = false, unsigned Groups = 1>
__aicore__ inline void ag_gather_mix_mx8_body(
        __gm__ uint8_t* q_rot16_u8,
        __gm__ uint8_t* ring_u8,
        __gm__ uint8_t* new_kv_u8,
        __gm__ uint8_t* latent_u8,
        __gm__ int32_t* picks,
        __gm__ uint8_t* picked_u8,
        __gm__ float* table,
        __gm__ float* sink,
        __gm__ uint8_t* mx_ws,
        __gm__ uint8_t* kv_ring_u8,
        __gm__ float* p_buf,
        __gm__ uint8_t* p_bf16_u8,
        __gm__ float* part_acc,
        __gm__ float* part_ml,
        unsigned pos,
        __gm__ uint8_t* b_wa = nullptr, __gm__ uint8_t* sb_wa = nullptr,
        __gm__ uint8_t* b_wb = nullptr, __gm__ uint8_t* sb_wb = nullptr,
        bool preload_wb1_only = false) {
    ag_gather_mix_phase01<KvRingReady, Groups>(
        q_rot16_u8, ring_u8, new_kv_u8, latent_u8, picks, picked_u8,
        kv_ring_u8, p_buf, p_bf16_u8, part_acc, part_ml, pos, KvRingReady);
    const unsigned bid = static_cast<unsigned>(block_idx);
    __gm__ bfloat16_t* ring = reinterpret_cast<__gm__ bfloat16_t*>(ring_u8);
    __gm__ bfloat16_t* new_kv = reinterpret_cast<__gm__ bfloat16_t*>(new_kv_u8);
    __gm__ uint8_t* a_woa = mx_ws + ag_idx_mx8::MXWS_A_WOA;
    __gm__ uint8_t* sa_woa_scratch = mx_ws + ag_idx_mx8::MXWS_SA_WOA_SCRATCH;
    __gm__ uint8_t* sa_woa_priv = mx_ws + ag_idx_mx8::MXWS_SA_WOA_PRIV;

    if constexpr (PreloadWeights) {
        if ASC_IS_AIC {
            if (b_wa && sb_wa) {
                ag_idx_mx8::prefetch_mx8_full_l1<4096, 1024, 32, 163840, 167936>(b_wa, sb_wa, bid);
            }
            if (b_wb && sb_wb) {
                if (!preload_wb1_only) {
                    ag_idx_mx8::prefetch_mx8_full_l1<1024, 5120, 80, 299008, 301568>(b_wb, sb_wb, bid);
                }
                ag_idx_mx8::prefetch_mx8_full_l1<1024, 5120, 80, 383488, 386048>(b_wb, sb_wb, bid + 32u);
            }
        }
    }
    if ASC_IS_AIV {
        constexpr auto st = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;
        constexpr auto ld = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const unsigned lane_sub = static_cast<unsigned>(asc_get_sub_block_id());
        const unsigned die = bid >> 4;
        const unsigned lbid = bid & 15u;
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        // Die-local + 1-AIV-per-tile merge: b=0..2 on Die 0 (bid<16), b=3..5 on Die 1 (bid>=16)
        if (lane_sub == 0u || lbid >= 8u) {
            const unsigned m_pid = die * 24u + ((lane_sub == 0u) ? lbid : (16u + (lbid - 8u)));
            const unsigned b = m_pid / 8u;
            const unsigned head = m_pid % 8u;
            const unsigned lane_off = (head < 4u) ? 0u : 8u;
            const unsigned h_in_lane = head & 3u;
            __ubuf__ float* ml_all = reinterpret_cast<__ubuf__ float*>(ub);                  // 512 B (2x64 f32)
            __ubuf__ float* sink_ub = reinterpret_cast<__ubuf__ float*>(ub + 512);           // 256 B
            __ubuf__ float* tab_ub = reinterpret_cast<__ubuf__ float*>(ub + 768);            // 256 B
            __ubuf__ uint8_t* code_tmp = ub + 1024;                                          // 512 B
            __ubuf__ uint8_t* scale_tmp = ub + 1536;                                         // 256 B
            __ubuf__ float* hi_all = reinterpret_cast<__ubuf__ float*>(ub + 2048);           // 10240 B
            __ubuf__ float* lo_all = reinterpret_cast<__ubuf__ float*>(ub + 12288);          // 10240 B
            // Group-private sinks, packed WOA inputs, and scales. Reuse the
            // same merge arithmetic as TP8 to preserve bitwise predictions.
            for (unsigned g = 0; g < Groups; ++g) {
                const unsigned ws = g * ag_idx_mx8::MXWS_TOTAL_BYTES;

                asc_copy_gm2ub_align(ml_all, part_ml + g * 30u * 16u + b * 5u * 16u, 5u * 16u * sizeof(float));
                asc_copy_gm2ub_align(sink_ub, sink + g * 8u, 8u * sizeof(float));
                asc_copy_gm2ub_align(tab_ub, table + (pos + b) * 64u, 64u * sizeof(float));
                if constexpr (KvRingReady) {
                    asc_copy_gm2ub_align(hi_all, part_acc + ((b * Groups + g) * 16u + head) * 2560u,
                                         1u, 10240u, 0, 0, false, ld, 10240u, 10240u);
                } else {
                    asc_copy_gm2ub_align(hi_all, part_acc + (b * 5u * 16u + head) * 512u,
                                     5u, 2048u, 0, 0, false, ld, 16u * 2048u, 2048u);
                }
                if constexpr (KvRingReady) {
                    asc_copy_gm2ub_align(lo_all, part_acc + ((b * Groups + g) * 16u + head + 8u) * 2560u,
                                         1u, 10240u, 0, 0, false, ld, 10240u, 10240u);
                } else {
                    asc_copy_gm2ub_align(lo_all, part_acc + (b * 5u * 16u + head + 8u) * 512u,
                                     5u, 2048u, 0, 0, false, ld, 16u * 2048u, 2048u);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

                ag_idx_mx8::merge5_online_div_invrope_mx8_encode_512(
                    code_tmp, scale_tmp, hi_all, lo_all, tab_ub, ml_all, sink_ub,
                    head, lane_off + h_in_lane);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(a_woa + ws + (head * 2u + 0u) * 4096u + b * 32u, code_tmp, 8, 32, st, 512, 32);
                asc_copy_ub2gm_align(a_woa + ws + (head * 2u + 1u) * 4096u + b * 32u, code_tmp + 256u, 8, 32, st, 512, 32);
                asc_copy_ub2gm_align(sa_woa_scratch + ws + (b * 8u + head) * 256u, scale_tmp, 256);
                if constexpr (Groups > 1) asc_sync_pipe(PIPE_ALL);
            }
        } else if (lbid < 3u) {
            const unsigned row = die * 3u + lbid;
            const unsigned slot = (pos + row) % 128u;
            __ubuf__ bfloat16_t* row_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);
            asc_copy_gm2ub_align(row_ub, new_kv + row * 512u, 512u * sizeof(bfloat16_t));
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(ring + slot * 512u, row_ub, 512u * sizeof(bfloat16_t));
        }
        ag_rendezvous_aiv_only();
        if (lane_sub == 0u && (bid & 3u) < Groups) {
            const unsigned ws = (bid & 3u) * ag_idx_mx8::MXWS_TOTAL_BYTES;
            ag_idx_mx8::pack_sa_woa_1head(sa_woa_scratch + ws, sa_woa_priv + ws, bid >> 2);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

} // namespace ml_variant
