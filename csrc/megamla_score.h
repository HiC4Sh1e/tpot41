#pragma once
// A row owner keeps two queries resident. The upstream six-row kernel keeps
// its own three-row finalizer and the short-context histogram fast path.
#include "megamla_clock.h"
#include "megamla_exchange.h"
namespace ml_score {
template<unsigned Rows = 3>
__simd_vf__ inline void ag_expand_gain_3x32_simd(__ubuf__ float* gain_exp, __ubuf__ float* gain_ub,
                                                 unsigned row_begin) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (unsigned i = 0u; i < Rows; ++i) {
        vector_float gv = asc_loadalign(gain_ub + (row_begin + i) * 32u);
        __ubuf__ float* dst_i = gain_exp + i * 32u * 64u;
        for (unsigned h = 0u; h < 32u; ++h) {
            asc_storealign(dst_i + h * 64u, asc_gather(gv, asc_duplicate_scalar(h, all)), all);
        }
    }
}

__simd_vf__ inline void ag_score_row32_finalize_bf16(__ubuf__ int32_t* out_codes,
                                                     __ubuf__ bfloat16_t* dots_row,
                                                     __ubuf__ float* gain_exp_row,
                                                     __ubuf__ int32_t* allow_ub,
                                                     int32_t valid_k, bool use_allow) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float score = asc_duplicate_scalar(0.0f, all);
    for (unsigned h = 0u; h < 32u; ++h) {
        vector_float gh = asc_loadalign(gain_exp_row + h * 64u);
        vector_float d = asc_bfloat162float(asc_loadalign_unpack(dots_row + h * 64u), all, ASC_POSITION_EVEN);
        d = ag_bf16_rne(asc_mul(asc_max_scalar(d, 0.0f, all), gh, all), all);
        score = asc_add(score, d, all);
    }
    vector_float s = ag_bf16_rne(score, all);
    s = asc_add_scalar(s, 0.0f, all);
    vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(s);
    vector_uint32_t h16 = asc_shiftright_scalar(bits, 16, all);
    vector_bool is_neg = asc_lt(s, asc_duplicate_scalar(0.0f, all), all);
    vector_uint32_t mag15 = asc_and(h16, asc_duplicate_scalar(32767u, all), all);
    vector_uint32_t neg_ord = asc_sub(asc_duplicate_scalar(32767u, all), mag15, all);
    vector_uint32_t pos_ord = asc_add_scalar(h16, 32768u, all);
    vector_uint32_t ord_u = asc_select(neg_ord, pos_ord, is_neg);
    vector_int32_t ord = reinterpret_cast<vector_int32_t&>(ord_u);
    if (use_allow) {
        vector_int32_t lane_i = asc_arange(int32_t(0));
        vector_uint32_t blk_idx = asc_shiftright_scalar(reinterpret_cast<vector_uint32_t&>(lane_i), 3, all);
        vector_int32_t allow_raw = asc_loadalign(allow_ub);
        vector_uint32_t allow_exp_u = asc_gather(reinterpret_cast<vector_uint32_t&>(allow_raw), blk_idx);
        vector_int32_t allow_exp = reinterpret_cast<vector_int32_t&>(allow_exp_u);
        vector_bool ok = asc_lt(asc_duplicate_scalar(int32_t(0), all), allow_exp, all);
        ord = asc_select(ord, asc_duplicate_scalar(int32_t(-1), all), ok);
    }
    if (valid_k < 64) {
        vector_int32_t lane = asc_arange(int32_t(0));
        vector_bool live = asc_lt(lane, asc_duplicate_scalar(valid_k, all), all);
        ord = asc_select(ord, asc_duplicate_scalar(int32_t(-2), all), live);
    }
    asc_storealign(out_codes, ord, all);
}

template <int SpecSource = -1, bool Resident = false, bool RowSplit = false>
__aicore__ inline void ag_index_score_body(
        __gm__ uint8_t* iq_u8, __gm__ uint8_t* keys_u8, __gm__ float* gain_scaled,
        __gm__ int32_t* allowed, __gm__ float* scratch, __gm__ int32_t* codes,
        unsigned pos, unsigned source, unsigned pad, unsigned full_tiles,
        bool k0_preloaded = false, unsigned pair_id = 0) {
    // Keep all query heads resident in L0A across K tiles. Each AIV
    // finalizes half of the local query rows. K0 stays at its original offset.
    constexpr unsigned Rows = RowSplit ? 1u : 3u;
    constexpr unsigned M = Rows * 64u;
    static_assert(!RowSplit || Resident);
    const unsigned first_row = RowSplit ? 2u * pair_id : 0u;
    constexpr bool MaybeS0 = (SpecSource < 0 || SpecSource == 0);
    const unsigned src = (SpecSource >= 0) ? static_cast<unsigned>(SpecSource) : source;
    const unsigned bid = static_cast<unsigned>(block_idx);
    if (bid >= AG_WORKERS) {
        asc_sync_pipe(PIPE_ALL);
        return;
    }
    const unsigned ratio = (src == 2u) ? 2u : 1u;
    const unsigned max_visible = (pos + 6u) / ratio;
    unsigned total_tiles = (max_visible + 63u) / 64u;
    if (total_tiles > full_tiles) {
        total_tiles = full_tiles;
    }
    const bool has_tail = (full_tiles * 64u < max_visible);
    const unsigned num_steps = (bid < total_tiles) ? (1u + (total_tiles - 1u - bid) / AG_WORKERS) : 0u;
    constexpr unsigned SliceElems = 192u * 64u;
    __gm__ bfloat16_t* block_scratch = reinterpret_cast<__gm__ bfloat16_t*>(scratch) + bid * 2u * SliceElems;

    if ASC_IS_AIC {
        if (num_steps > 0u || (has_tail && bid == 31u)) {
            __gm__ bfloat16_t* iq = reinterpret_cast<__gm__ bfloat16_t*>(iq_u8);
            __gm__ bfloat16_t* keys = reinterpret_cast<__gm__ bfloat16_t*>(keys_u8);
            __cbuf__ bfloat16_t* iq_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cbuf__ bfloat16_t* k0 = iq_l1 + 3u * 64u * 128u;
            __cbuf__ bfloat16_t* k1 = k0 + 64u * 128u;
            __ca__ bfloat16_t* lhs0 = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __ca__ bfloat16_t* lhs1 = lhs0 + 64u * 128u;
            __cb__ bfloat16_t* rhs = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cc__ float* acc0 = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));
            __cc__ float* acc1 = acc0 + 64u * 64u;
            __cc__ float* acc2 = acc1 + 64u * 64u;
            constexpr uint64_t cfg64 = (static_cast<uint64_t>(64) << 32) | 0x10001ULL;

            if constexpr (Resident) {
                asc_set_gm2l1_nz_para((static_cast<uint64_t>(M) << 32) | 0x10001ULL);
                asc_copy_gm2l1_nd2nz(iq_l1, iq + first_row * 4096u, 256u,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, M, 128, 0, false);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                asc_copy_l12l0a(lhs0, iq_l1, 0, 0, M/16, 8, M/16, M/16);
            }
            asc_set_gm2l1_nz_para(cfg64);
            if constexpr (!Resident) for (unsigned s = 0; s < 3; ++s) {
                asc_copy_gm2l1_nd2nz(iq_l1 + s * 64 * 128, iq + s * 64 * 128,
                                     128 * sizeof(bfloat16_t),
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
            }
            if (num_steps > 0u) {
                if (!k0_preloaded) {
                    asc_set_gm2l1_nz_para(cfg64);
                    asc_copy_gm2l1_nd2nz(k0, keys + bid * 64u * 128u, 128 * sizeof(bfloat16_t),
                                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            } else {
                asc_sync_pipe(PIPE_ALL);
            }

            for (unsigned step = 0; step < num_steps; ++step) {
                const unsigned tile = bid + step * AG_WORKERS;
                const unsigned slot = step & 1u;
                event_t ev_k = slot ? EVENT_ID1 : EVENT_ID0;
                event_t ev_kn = slot ? EVENT_ID0 : EVENT_ID1;
                __cbuf__ bfloat16_t* kb = slot ? k1 : k0;
                __cbuf__ bfloat16_t* kb_next = slot ? k0 : k1;
                __gm__ bfloat16_t* dst_slot = block_scratch + slot * SliceElems;

                if (step >= 2u) {
                    const uint8_t done_flag = slot ? 5u : 4u;
                    asc_sync_intra_wait(PIPE_S, done_flag);
                    asc_sync_intra_wait(PIPE_S, done_flag + 16u);
                }

                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_k);
                asc_copy_l12l0b(rhs, kb, 0, 0, 4, 8, 4, 4);
                if (step + 2u < num_steps) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_k);
                }

                if (step + 1u < num_steps) {
                    if (step >= 1u) {
                        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_kn);
                    }
                    asc_set_gm2l1_nz_para(cfg64);
                    asc_copy_gm2l1_nd2nz(kb_next, keys + (tile + AG_WORKERS) * 64u * 128u,
                                         128 * sizeof(bfloat16_t),
                                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev_kn);
                }

                if constexpr (Resident) {
                    asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_mmad(acc0, lhs0, rhs, M, 128, 64, asc_unit_flag_mode::DISABLE,
                             false, false, true);
                    asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
                    asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
                    asc_set_l0c_copy_nz_para(1, 0, 0);
                    asc_copy_l0c2gm(dst_slot, acc0, 64, M, 64, M,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                } else for (unsigned s = 0; s < 3u; ++s) {
                    __ca__ bfloat16_t* lhs_s = (s & 1u) ? lhs1 : lhs0;
                    __cc__ float* acc_s = (s == 0u) ? acc0 : ((s == 1u) ? acc1 : acc2);
                    event_t ev_a = (s & 1u) ? EVENT_ID1 : EVENT_ID0;
                    event_t ev_c = (s == 0u) ? EVENT_ID0 : ((s == 1u) ? EVENT_ID1 : EVENT_ID2);
                    if (s == 2u) {
                        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    }
                    asc_copy_l12l0a(lhs_s, iq_l1 + s * 64 * 128, 0, 0, 4, 8, 4, 4);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev_a);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_a);
                    asc_mmad(acc_s, lhs_s, rhs, 64, 128, 64, asc_unit_flag_mode::DISABLE,
                             false, false, true);
                    if (s == 0u) {
                        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    }
                    asc_sync_notify(PIPE_M, PIPE_FIX, ev_c);
                    asc_sync_wait(PIPE_M, PIPE_FIX, ev_c);
                    asc_set_l0c_copy_nz_para(1, 0, 0);
                    asc_copy_l0c2gm(dst_slot + s * 64u * 64u, acc_s, 64, 64, 64, 64,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                }
                asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID0);
                const uint8_t ready_flag = slot ? 3u : 2u;
                asc_sync_intra_arrive(PIPE_S, ready_flag);
                asc_sync_intra_arrive(PIPE_S, ready_flag + 16u);
            }
            if (num_steps >= 1u) {
                const uint8_t last_flag = ((num_steps - 1u) & 1u) ? 5u : 4u;
                asc_sync_intra_wait(PIPE_S, last_flag);
                asc_sync_intra_wait(PIPE_S, last_flag + 16u);
            }
            if (num_steps >= 2u) {
                const uint8_t prev_flag = ((num_steps - 2u) & 1u) ? 5u : 4u;
                asc_sync_intra_wait(PIPE_S, prev_flag);
                asc_sync_intra_wait(PIPE_S, prev_flag + 16u);
            }

            if (has_tail && bid == 31u) {
                asc_sync_intra_wait(PIPE_S, 9u);
                __gm__ bfloat16_t* tail_k_gm = reinterpret_cast<__gm__ bfloat16_t*>(scratch) + 64u * SliceElems;
                asc_set_gm2l1_nz_para(cfg64);
                asc_copy_gm2l1_nd2nz(k0, tail_k_gm, 128 * sizeof(bfloat16_t),
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                asc_copy_l12l0b(rhs, k0, 0, 0, 4, 8, 4, 4);
                if constexpr (Resident) {
                    asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_mmad(acc0, lhs0, rhs, M, 128, 64, asc_unit_flag_mode::DISABLE,
                             false, false, true);
                    asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
                    asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
                    asc_set_l0c_copy_nz_para(1, 0, 0);
                    asc_copy_l0c2gm(block_scratch, acc0, 64, M, 64, M,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                } else for (unsigned s = 0; s < 3u; ++s) {
                    __cc__ float* acc_s = (s == 0u) ? acc0 : ((s == 1u) ? acc1 : acc2);
                    asc_copy_l12l0a(lhs0, iq_l1 + s * 64 * 128, 0, 0, 4, 8, 4, 4);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_mmad(acc_s, lhs0, rhs, 64, 128, 64, asc_unit_flag_mode::DISABLE,
                             false, false, true);
                    asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
                    asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
                    asc_set_l0c_copy_nz_para(1, 0, 0);
                    asc_copy_l0c2gm(block_scratch + s * 64u * 64u, acc_s, 64, 64, 64, 64,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                    asc_sync_notify(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
                    asc_sync_wait(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
                }
                asc_sync_pipe(PIPE_ALL);
                asc_sync_intra_arrive(PIPE_S, 2u);
                asc_sync_intra_arrive(PIPE_S, 18u);
                asc_sync_intra_wait(PIPE_S, 4u);
                asc_sync_intra_wait(PIPE_S, 20u);
            }
        }
    }

    if ASC_IS_AIV {
        const unsigned lane = static_cast<unsigned>(asc_get_sub_block_id());
        const unsigned row_begin = first_row + lane * Rows;
        const unsigned n_blocks = pad / 8u;
        const unsigned vis_blocks = ((max_visible + 63u) / 64u) * 8u;
        const bool preload_allow = MaybeS0 && (src == 0u) && (vis_blocks <= 3072u);

        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* gain_ub = reinterpret_cast<__ubuf__ float*>(ub);                      // 1024 B
        __ubuf__ bfloat16_t* dots_ub0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 1024);    // 12288 B
        __ubuf__ bfloat16_t* dots_ub1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 13312);   // 12288 B
        __ubuf__ int32_t* out_ub0 = reinterpret_cast<__ubuf__ int32_t*>(ub + 25600);          // 768 B
        __ubuf__ int32_t* out_ub1 = reinterpret_cast<__ubuf__ int32_t*>(ub + 26368);          // 768 B
        __ubuf__ int32_t* allow_all_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 28672);     // <= 36864 B (3x3072 int32)
        __ubuf__ float* gain_exp = reinterpret_cast<__ubuf__ float*>(ub + 65536);             // 24576 B (3x32x64 f32)

        asc_copy_gm2ub_align(gain_ub, gain_scaled, 6u * 32u * sizeof(float));
        if constexpr (MaybeS0) {
            if (preload_allow && (num_steps > 0u || (has_tail && bid == 31u)) && vis_blocks > 0u) {
                for (unsigned i = 0u; i < Rows; ++i) {
                    asc_copy_gm2ub_align(allow_all_ub + i * 3072u,
                                         allowed + (row_begin + i) * n_blocks,
                                         vis_blocks * sizeof(int32_t));
                }
            }
        }
        if (has_tail && bid == 31u && lane == 0u) {
            const unsigned first_t = full_tiles * 64u;
            const unsigned tail_k = max_visible - first_t;
            __gm__ bfloat16_t* keys_gm = reinterpret_cast<__gm__ bfloat16_t*>(keys_u8);
            __gm__ bfloat16_t* tail_k_gm = reinterpret_cast<__gm__ bfloat16_t*>(scratch) + 64u * SliceElems;
            __ubuf__ bfloat16_t* ktail_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 90112); // 16384 B
            asc_copy_gm2ub_align(ktail_ub, keys_gm + first_t * 128u, tail_k * 128u * sizeof(bfloat16_t));
            ag_zero_f32_vecs(reinterpret_cast<__ubuf__ float*>(ktail_ub + tail_k * 128u), 64u - tail_k);
            asc_sync_pipe(PIPE_ALL);
            asc_copy_ub2gm_align(tail_k_gm, ktail_ub, 64u * 128u * sizeof(bfloat16_t));
            asc_sync_intra_arrive(PIPE_MTE3, 9u);
        } else {
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        if (num_steps > 0u || (has_tail && bid == 31u)) {
            ag_expand_gain_3x32_simd<Rows>(gain_exp, gain_ub, row_begin);
        }
        asc_sync_pipe(PIPE_ALL);

        for (unsigned step = 0; step < num_steps; ++step) {
            const unsigned tile = bid + step * AG_WORKERS;
            const unsigned first = tile * 64u;
            const unsigned slot = step & 1u;
            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
            __gm__ bfloat16_t* src_slot = block_scratch + slot * SliceElems;
            __ubuf__ bfloat16_t* dots_cur = slot ? dots_ub1 : dots_ub0;
            __ubuf__ int32_t* out_cur = slot ? out_ub1 : out_ub0;

            if (step >= 2u) {
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
            }
            const uint8_t ready_flag = slot ? 3u : 2u;
            asc_sync_intra_wait(PIPE_S, ready_flag);

            asc_copy_gm2ub_align(dots_cur, src_slot + lane * Rows * 2048u, Rows * 2048u * sizeof(bfloat16_t));
            if constexpr (MaybeS0) {
                if (src == 0u && !preload_allow) {
                    __ubuf__ int32_t* allow_slot = allow_all_ub + slot * 192u;
                    for (unsigned i = 0u; i < Rows; ++i) {
                        asc_copy_gm2ub_align(allow_slot + i * 64u,
                                             allowed + (row_begin + i) * n_blocks + (first / 8u),
                                             8u * sizeof(int32_t));
                    }
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev);

            for (unsigned i = 0u; i < Rows; ++i) {
                const unsigned r = row_begin + i;
                const unsigned visible = (pos + r + 1u) / ratio;
                if (first >= visible) continue;
                const unsigned valid_k = (visible - first < 64u) ? (visible - first) : 64u;
                __ubuf__ int32_t* allow_ptr = preload_allow
                    ? (allow_all_ub + i * 3072u + (first / 8u))
                    : (allow_all_ub + slot * 192u + i * 64u);
                ag_score_row32_finalize_bf16(out_cur + i * 64u, dots_cur + i * 2048u, gain_exp + i * 32u * 64u,
                                             allow_ptr,
                                             static_cast<int32_t>(valid_k), MaybeS0 && (src == 0u));
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev);

            for (unsigned i = 0u; i < Rows; ++i) {
                const unsigned r = row_begin + i;
                const unsigned visible = (pos + r + 1u) / ratio;
                if (first >= visible) continue;
                asc_copy_ub2gm_align(codes + r * pad + first, out_cur + i * 64u, 64u * sizeof(int32_t));
            }
            const uint8_t done_flag = slot ? 5u : 4u;
            asc_sync_intra_arrive(PIPE_MTE3, done_flag);
            if (step + 2u < num_steps) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
            }
        }

        if (has_tail && bid == 31u) {
            asc_sync_pipe(PIPE_ALL);
            const unsigned first = full_tiles * 64u;
            asc_sync_intra_wait(PIPE_S, 2u);
            asc_copy_gm2ub_align(dots_ub0, block_scratch + lane * Rows * 2048u, Rows * 2048u * sizeof(bfloat16_t));
            if constexpr (MaybeS0) {
                if (src == 0u && !preload_allow) {
                    for (unsigned i = 0u; i < Rows; ++i) {
                        asc_copy_gm2ub_align(allow_all_ub + i * 64u,
                                             allowed + (row_begin + i) * n_blocks + (first / 8u),
                                             8u * sizeof(int32_t));
                    }
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            for (unsigned i = 0u; i < Rows; ++i) {
                const unsigned r = row_begin + i;
                const unsigned visible = (pos + r + 1u) / ratio;
                if (first >= visible) continue;
                const unsigned valid_k = (visible - first < 64u) ? (visible - first) : 64u;
                __ubuf__ int32_t* allow_ptr = preload_allow
                    ? (allow_all_ub + i * 3072u + (first / 8u))
                    : (allow_all_ub + i * 64u);
                ag_score_row32_finalize_bf16(out_ub0 + i * 64u, dots_ub0 + i * 2048u, gain_exp + i * 32u * 64u,
                                             allow_ptr,
                                             static_cast<int32_t>(valid_k), MaybeS0 && (src == 0u));
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            for (unsigned i = 0u; i < Rows; ++i) {
                const unsigned r = row_begin + i;
                const unsigned visible = (pos + r + 1u) / ratio;
                if (first >= visible) continue;
                asc_copy_ub2gm_align(codes + r * pad + first, out_ub0 + i * 64u, 64u * sizeof(int32_t));
            }
            asc_sync_pipe(PIPE_ALL);
            asc_sync_intra_arrive(PIPE_MTE3, 4u);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

} // namespace ml_score
