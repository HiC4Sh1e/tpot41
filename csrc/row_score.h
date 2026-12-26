#pragma once
// B1 row-split V2 score specialization, adapted from 7d05498.
template<unsigned Rows>
__simd_vf__ inline void tp41_rows_expand_gain(__ubuf__ float* gain_exp, __ubuf__ float* gain_ub,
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

template<unsigned Rows>
__simd_vf__ inline void ag_score_rows_finalize_bf16(__ubuf__ int32_t* out_codes_3,
                                                     __ubuf__ bfloat16_t* dots_3,
                                                     __ubuf__ float* gain_exp_3,
                                                     __ubuf__ int32_t* allow_p0,
                                                     __ubuf__ int32_t* allow_p1,
                                                     __ubuf__ int32_t* allow_p2,
                                                     int32_t valid0, int32_t valid1, int32_t valid2,
                                                     bool use_allow,
                                                     __ubuf__ uint8_t* msb_out0 = nullptr,
                                                     __ubuf__ uint8_t* msb_out1 = nullptr,
                                                     __ubuf__ uint8_t* msb_out2 = nullptr) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m64_b8 = asc_create_mask_b8(PAT_VL64);
    vector_float score0 = asc_duplicate_scalar(0.0f, all);
    vector_float score1 = score0;
    vector_float score2 = score0;
    for (unsigned h = 0u; h < 32u; ++h) {
        vector_float gh0 = asc_loadalign(gain_exp_3 + (0u * 32u + h) * 64u);
        vector_float d0 = asc_bfloat162float(asc_loadalign_unpack(dots_3 + (0u * 32u + h) * 64u), all, ASC_POSITION_EVEN);
        d0 = ag_bf16_rne(asc_mul(d0, gh0, all), all);
        score0 = asc_add(score0, d0, all);
        if constexpr (Rows == 3u) {
            vector_float gh1 = asc_loadalign(gain_exp_3 + (1u * 32u + h) * 64u);
            vector_float gh2 = asc_loadalign(gain_exp_3 + (2u * 32u + h) * 64u);
            vector_float d1 = asc_bfloat162float(asc_loadalign_unpack(dots_3 + (1u * 32u + h) * 64u), all, ASC_POSITION_EVEN);
            vector_float d2 = asc_bfloat162float(asc_loadalign_unpack(dots_3 + (2u * 32u + h) * 64u), all, ASC_POSITION_EVEN);
            d1 = ag_bf16_rne(asc_mul(d1, gh1, all), all);
            d2 = ag_bf16_rne(asc_mul(d2, gh2, all), all);
            score1 = asc_add(score1, d1, all);
            score2 = asc_add(score2, d2, all);
        }
    }
    vector_float zero_f = asc_duplicate_scalar(0.0f, all);
    vector_uint32_t mask15 = asc_duplicate_scalar(32767u, all);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_uint32_t blk_idx = asc_shiftright_scalar(reinterpret_cast<vector_uint32_t&>(lane_i), 3, all);
    vector_int32_t zero_i = asc_duplicate_scalar(int32_t(0), all);
    vector_int32_t neg1_i = asc_duplicate_scalar(int32_t(-1), all);
    vector_int32_t neg2_i = asc_duplicate_scalar(int32_t(-2), all);

#define AG_FINALIZE_ONE(sc_, dst_, ap_, vk_, msb_dst_)                                         \
    do {                                                                                       \
        if ((vk_) > 0) {                                                                       \
            vector_float s_ = asc_add_scalar(ag_bf16_rne((sc_), all), 0.0f, all);              \
            vector_uint32_t bits_ = reinterpret_cast<vector_uint32_t&>(s_);                    \
            vector_uint32_t h16_ = asc_shiftright_scalar(bits_, 16, all);                      \
            vector_bool is_neg_ = asc_lt(s_, zero_f, all);                                     \
            vector_uint32_t neg_ord_ = asc_sub(mask15, asc_and(h16_, mask15, all), all);       \
            vector_uint32_t pos_ord_ = asc_add_scalar(h16_, 32768u, all);                      \
            vector_uint32_t ord_u_ = asc_select(neg_ord_, pos_ord_, is_neg_);                  \
            vector_int32_t ord_ = reinterpret_cast<vector_int32_t&>(ord_u_);                   \
            if (use_allow) {                                                                   \
                vector_int32_t allow_raw_ = asc_loadalign((ap_));                              \
                vector_uint32_t allow_exp_u_ = asc_gather(reinterpret_cast<vector_uint32_t&>(allow_raw_), blk_idx); \
                vector_int32_t allow_exp_ = reinterpret_cast<vector_int32_t&>(allow_exp_u_);   \
                ord_ = asc_select(ord_, neg1_i, asc_lt(zero_i, allow_exp_, all));              \
            }                                                                                  \
            if ((vk_) < 64) {                                                                  \
                ord_ = asc_select(ord_, neg2_i, asc_lt(lane_i, asc_duplicate_scalar((vk_), all), all)); \
            }                                                                                  \
            asc_storealign((dst_), ord_, all);                                                 \
            if ((msb_dst_) != nullptr) {                                                       \
                vector_int32_t clean_i_ = asc_select(ord_, zero_i, asc_gt(ord_, zero_i, all)); \
                vector_uint32_t hi_ = asc_shiftright_scalar(reinterpret_cast<vector_uint32_t&>(clean_i_), 8, all); \
                asc_storealign((msb_dst_), asc_pack_to_low(asc_pack_to_low(hi_)), m64_b8);     \
            }                                                                                  \
        }                                                                                      \
    } while (0)
    AG_FINALIZE_ONE(score0, out_codes_3 + 0u, allow_p0, valid0, msb_out0);
    if constexpr (Rows == 3u) {
        AG_FINALIZE_ONE(score1, out_codes_3 + 64u, allow_p1, valid1, msb_out1);
        AG_FINALIZE_ONE(score2, out_codes_3 + 128u, allow_p2, valid2, msb_out2);
    }
#undef AG_FINALIZE_ONE
}

template <int SpecSource = -1, bool RowSplit = false>
__aicore__ inline void tp41_rows_score_body(
        __gm__ uint8_t* iq_u8, __gm__ uint8_t* keys_u8, __gm__ float* gain_scaled,
        __gm__ int32_t* allowed, __gm__ float* scratch, __gm__ int32_t* codes,
        unsigned pos, unsigned source, unsigned pad, unsigned full_tiles,
        bool k0_preloaded = false, __gm__ int32_t* meta_gm = nullptr, unsigned pair_id = 0u) {
    // One 64 x 128 query tile (two rows) per owner, three tiles locally.
    // Each tile covers two lanes of 32 heads. Keep K0 at its upstream offset.
    constexpr unsigned Rows = RowSplit ? 1u : 3u; // rows per AIV and 64-wide slices per Cube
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
    const unsigned tail_bid = total_tiles & 31u;
    const bool is_tail_bid = has_tail && (bid == tail_bid);
    const unsigned num_steps = (bid < total_tiles) ? (1u + (total_tiles - 1u - bid) / AG_WORKERS) : 0u;
    const unsigned total_steps = num_steps + (is_tail_bid ? 1u : 0u);
    constexpr unsigned SliceElems = 192u * 64u;
    __gm__ bfloat16_t* block_scratch = reinterpret_cast<__gm__ bfloat16_t*>(scratch) + bid * 2u * SliceElems;

    if ASC_IS_AIC {
        if (total_steps > 0u) {
            __gm__ bfloat16_t* iq = reinterpret_cast<__gm__ bfloat16_t*>(iq_u8);
            __gm__ bfloat16_t* keys = reinterpret_cast<__gm__ bfloat16_t*>(keys_u8);
            __gm__ bfloat16_t* tail_k_gm = reinterpret_cast<__gm__ bfloat16_t*>(scratch) + 64u * SliceElems;
            __cbuf__ bfloat16_t* iq_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cbuf__ bfloat16_t* k0 = iq_l1 + 3u * 64u * 128u;
            __cbuf__ bfloat16_t* k1 = k0 + 64u * 128u;
            __ca__ bfloat16_t* lhs0 = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __ca__ bfloat16_t* lhs1 = lhs0 + 64u * 128u;
            __cb__ bfloat16_t* rhs0 = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
            __cb__ bfloat16_t* rhs1 = rhs0 + 64u * 128u;
            __cc__ float* acc0 = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));
            __cc__ float* acc1 = acc0 + 64u * 64u;
            __cc__ float* acc2 = acc1 + 64u * 64u;
            constexpr uint64_t cfg64 = (static_cast<uint64_t>(64) << 32) | 0x10001ULL;

            asc_set_gm2l1_nz_para(cfg64);
            // Early-start slice 0 of iq_l1 + k0 -> start step=0 s=0 IN PARALLEL with iq_l1[1..2]!
            asc_copy_gm2l1_nd2nz(iq_l1, iq + first_row * 4096u, 128 * sizeof(bfloat16_t),
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
            if (num_steps > 0u) {
                if (!k0_preloaded) {
                    asc_set_gm2l1_nz_para(cfg64);
                    asc_copy_gm2l1_nd2nz(k0, keys + bid * 64u * 128u, 128 * sizeof(bfloat16_t),
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP, 64, 128, 0, false);
                }
            } else {
                asc_sync_intra_wait(PIPE_S, 9u);
                asc_set_gm2l1_nz_para(cfg64);
                asc_copy_gm2l1_nd2nz(k0, tail_k_gm, 128 * sizeof(bfloat16_t),
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            if constexpr (!RowSplit) {
                asc_set_gm2l1_nz_para(cfg64);
                asc_copy_gm2l1_nd2nz(iq_l1 + 64 * 128, iq + 64 * 128,
                                     128 * sizeof(bfloat16_t),
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
                asc_copy_gm2l1_nd2nz(iq_l1 + 2 * 64 * 128, iq + 2 * 64 * 128,
                                     128 * sizeof(bfloat16_t),
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            }

            for (unsigned step = 0; step < total_steps; ++step) {
                const unsigned tile = bid + step * AG_WORKERS;
                const unsigned slot = step & 1u;
                const event_t ev_k = slot ? EVENT_ID1 : EVENT_ID0;
                const event_t ev_kn = slot ? EVENT_ID0 : EVENT_ID1;
                const event_t ev_rhs = slot ? EVENT_ID3 : EVENT_ID2;
                __cbuf__ bfloat16_t* kb = slot ? k1 : k0;
                __cbuf__ bfloat16_t* kb_next = slot ? k0 : k1;
                __cb__ bfloat16_t* rhs_cur = slot ? rhs1 : rhs0;
                __gm__ bfloat16_t* dst_slot = block_scratch + slot * SliceElems;

                if (step >= 2u) {
                    asc_sync_wait(PIPE_M, PIPE_MTE1, ev_rhs);
                }

                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_k);
                asc_copy_l12l0b(rhs_cur, kb, 0, 0, 4, 8, 4, 4);
                if (step + 2u < total_steps) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_k);
                }

                if (step + 1u < total_steps) {
                    if (step >= 1u) {
                        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_kn);
                    }
                    if (step + 1u < num_steps) {
                        asc_set_gm2l1_nz_para(cfg64);
                        asc_copy_gm2l1_nd2nz(kb_next, keys + (tile + AG_WORKERS) * 64u * 128u,
                                             128 * sizeof(bfloat16_t),
                                             asc_load_l2_cache_mode::NOTALLOC_KEEP, 64, 128, 0, false);
                    } else {
                        asc_sync_intra_wait(PIPE_S, 9u);
                        asc_set_gm2l1_nz_para(cfg64);
                        asc_copy_gm2l1_nd2nz(kb_next, tail_k_gm, 128 * sizeof(bfloat16_t),
                                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 128, 0, false);
                    }
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev_kn);
                }

                if (step >= 2u) {
                    const uint8_t done_flag = slot ? 5u : 4u;
                    asc_sync_intra_wait(PIPE_S, done_flag);
                    asc_sync_intra_wait(PIPE_S, done_flag + 16u);
                }

                for (unsigned s = 0; s < Rows; ++s) {
                    __ca__ bfloat16_t* lhs_s = (s & 1u) ? lhs1 : lhs0;
                    // Split mode keeps Q in L0A and double buffers the partial products.
                    const unsigned acc_idx = RowSplit ? slot : s;
                    __cc__ float* acc_s = (acc_idx == 0u) ? acc0 : ((acc_idx == 1u) ? acc1 : acc2);
                    const event_t ev_a = (s & 1u) ? EVENT_ID1 : EVENT_ID0;
                    const event_t ev_c = (acc_idx == 0u) ? EVENT_ID0 : ((acc_idx == 1u) ? EVENT_ID1 : EVENT_ID2);
                    if (step == 0u && s == 1u) {
                        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                    }
                    if (!RowSplit && (s == 2u || (s == 0u && step >= 1u))) {
                        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    }
                    if (!RowSplit || step == 0u) {
                        asc_copy_l12l0a(lhs_s, iq_l1 + s * 64 * 128, 0, 0, 4, 8, 4, 4);
                    }
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev_a);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_a);
                    if (step >= (RowSplit ? 2u : 1u)) {
                        asc_sync_wait(PIPE_FIX, PIPE_M, ev_c);
                    }
                    asc_mmad(acc_s, lhs_s, rhs_cur, 64, 128, 64, asc_unit_flag_mode::DISABLE,
                             false, false, true);
                    if (!RowSplit && (s == 0u || (s == 2u && step + 1u < total_steps))) {
                        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    }
                    if (s + 1u == Rows && step + 2u < total_steps) {
                        asc_sync_notify(PIPE_M, PIPE_MTE1, ev_rhs);
                    }
                    asc_sync_notify(PIPE_M, PIPE_FIX, ev_c);
                    asc_sync_wait(PIPE_M, PIPE_FIX, ev_c);
                    asc_set_l0c_copy_nz_para(1, 0, 0);
                    asc_copy_l0c2gm(dst_slot + s * 64u * 64u, acc_s, 64, 64, 64, 64,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                                    asc_relu_pre_mode::NORMAL, false, true, false, false);
                    if (step + (RowSplit ? 2u : 1u) < total_steps) {
                        asc_sync_notify(PIPE_FIX, PIPE_M, ev_c);
                    }
                    const uint8_t ready_flag = slot ? 3u : 2u;
                    if (RowSplit || s == 1u) asc_sync_intra_arrive(PIPE_FIX, ready_flag);
                    if (RowSplit || s == 2u) asc_sync_intra_arrive(PIPE_FIX, ready_flag + 16u);
                }
            }
            if (total_steps >= 1u) {
                const uint8_t last_flag = ((total_steps - 1u) & 1u) ? 5u : 4u;
                asc_sync_intra_wait(PIPE_S, last_flag);
                asc_sync_intra_wait(PIPE_S, last_flag + 16u);
            }
            if (total_steps >= 2u) {
                const uint8_t prev_flag = ((total_steps - 2u) & 1u) ? 5u : 4u;
                asc_sync_intra_wait(PIPE_S, prev_flag);
                asc_sync_intra_wait(PIPE_S, prev_flag + 16u);
            }
        }
    }

    if ASC_IS_AIV {
        const unsigned lane = static_cast<unsigned>(asc_get_sub_block_id());
        const unsigned row_begin = first_row + lane * Rows;
        const unsigned n_blocks = pad / 8u;
        const bool preload_allow = false;
        const bool emit_pass0 = (meta_gm != nullptr) && (max_visible <= 60000u) && ((pos / ratio) >= 512u);
        const unsigned active_s2_bids = ((max_visible + 63u) / 64u < 32u) ? ((max_visible + 63u) / 64u) : 32u;

        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* gain_ub = reinterpret_cast<__ubuf__ float*>(ub);                      // 1024 B
        __ubuf__ bfloat16_t* dots_ub0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 1024);    // 12288 B
        __ubuf__ bfloat16_t* dots_ub1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 13312);   // 12288 B
        __ubuf__ int32_t* out_ub0 = reinterpret_cast<__ubuf__ int32_t*>(ub + 25600);          // 768 B
        __ubuf__ int32_t* out_ub1 = reinterpret_cast<__ubuf__ int32_t*>(ub + 26368);          // 768 B
        __ubuf__ int32_t* allow_all_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 28672);     // 1536 B (2x3x64 int32)
        __ubuf__ uint8_t* msb_buf = ub + 30720;                                               // 768 B (3x256 B)
        __ubuf__ uint16_t* p0_hist = reinterpret_cast<__ubuf__ uint16_t*>(ub + 31744);        // 1536 B (3x256 u16)
        __ubuf__ float* gain_exp = reinterpret_cast<__ubuf__ float*>(ub + 65536);             // 24576 B (3x32x64 f32)

        if (is_tail_bid && lane == 0u) {
            const unsigned first_t = full_tiles * 64u;
            const unsigned tail_k = max_visible - first_t;
            __gm__ bfloat16_t* keys_gm = reinterpret_cast<__gm__ bfloat16_t*>(keys_u8);
            __gm__ bfloat16_t* tail_k_gm = reinterpret_cast<__gm__ bfloat16_t*>(scratch) + 64u * SliceElems;
            __ubuf__ bfloat16_t* ktail_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 90112); // 16384 B
            asc_copy_gm2ub_align(ktail_ub, keys_gm + first_t * 128u, tail_k * 128u * sizeof(bfloat16_t));
            asc_copy_gm2ub_align(gain_ub, gain_scaled, 6u * 32u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
            ag_zero_f32_vecs(reinterpret_cast<__ubuf__ float*>(ktail_ub + tail_k * 128u), 64u - tail_k);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(tail_k_gm, ktail_ub, 64u * 128u * sizeof(bfloat16_t));
            asc_sync_intra_arrive(PIPE_MTE3, 9u);
            tp41_rows_expand_gain<Rows>(gain_exp, gain_ub, row_begin);
            asc_sync_pipe(PIPE_V);
        } else {
            asc_copy_gm2ub_align(gain_ub, gain_scaled, 6u * 32u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
            if (total_steps > 0u) {
                tp41_rows_expand_gain<Rows>(gain_exp, gain_ub, row_begin);
                asc_sync_pipe(PIPE_V);
            }
        }

        unsigned msb_cnt0 = 0u, msb_cnt1 = 0u, msb_cnt2 = 0u;
        bool hist_init0 = false, hist_init1 = RowSplit, hist_init2 = RowSplit;
        const unsigned vis0 = (pos + row_begin + 1u) / ratio;
        const unsigned vis1 = RowSplit ? 0u : (pos + row_begin + 2u) / ratio;
        const unsigned vis2 = RowSplit ? 0u : (pos + row_begin + 3u) / ratio;

        for (unsigned step = 0; step < total_steps; ++step) {
            const unsigned tile = (step < num_steps) ? (bid + step * AG_WORKERS) : full_tiles;
            const unsigned first = tile * 64u;
            const unsigned slot = step & 1u;
            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_vm = slot ? EVENT_ID3 : EVENT_ID2;
            __gm__ bfloat16_t* src_slot = block_scratch + slot * SliceElems;
            __ubuf__ bfloat16_t* dots_cur = slot ? dots_ub1 : dots_ub0;
            __ubuf__ int32_t* out_cur = slot ? out_ub1 : out_ub0;

            if (step >= 2u) {
                asc_sync_wait(PIPE_V, PIPE_MTE2, ev_vm);
            }
            const uint8_t ready_flag = slot ? 3u : 2u;
            asc_sync_intra_wait(PIPE_MTE2, ready_flag);

            asc_copy_gm2ub_align(dots_cur, src_slot + lane * Rows * 2048u, Rows * 2048u * sizeof(bfloat16_t));
            const uint8_t done_flag = slot ? 5u : 4u;
            asc_sync_intra_arrive(PIPE_MTE2, done_flag);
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
            if (step >= 2u) {
                asc_sync_wait(PIPE_MTE3, PIPE_V, ev);
            }

            const int32_t vk0 = (first < vis0) ? static_cast<int32_t>((vis0 - first < 64u) ? (vis0 - first) : 64u) : 0;
            const int32_t vk1 = (first < vis1) ? static_cast<int32_t>((vis1 - first < 64u) ? (vis1 - first) : 64u) : 0;
            const int32_t vk2 = (first < vis2) ? static_cast<int32_t>((vis2 - first < 64u) ? (vis2 - first) : 64u) : 0;
            __ubuf__ int32_t* ap0 = allow_all_ub + slot * 192u + 0u;
            __ubuf__ int32_t* ap1 = allow_all_ub + slot * 192u + 64u;
            __ubuf__ int32_t* ap2 = allow_all_ub + slot * 192u + 128u;
            __ubuf__ uint8_t* m0_p = (emit_pass0 && vk0 > 0) ? (msb_buf + 0u * 256u + msb_cnt0 * 64u) : nullptr;
            __ubuf__ uint8_t* m1_p = (emit_pass0 && vk1 > 0) ? (msb_buf + 1u * 256u + msb_cnt1 * 64u) : nullptr;
            __ubuf__ uint8_t* m2_p = (emit_pass0 && vk2 > 0) ? (msb_buf + 2u * 256u + msb_cnt2 * 64u) : nullptr;
            ag_score_rows_finalize_bf16<Rows>(out_cur, dots_cur, gain_exp, ap0, ap1, ap2,
                                         vk0, vk1, vk2, MaybeS0 && (src == 0u), m0_p, m1_p, m2_p);
            if (step + 2u < total_steps) {
                asc_sync_notify(PIPE_V, PIPE_MTE2, ev_vm);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev);

            if (!RowSplit && first < vis0 && first < vis1 && first < vis2) {
                asc_copy_ub2gm_align(codes + row_begin * pad + first, out_cur, 3u, 64u * sizeof(int32_t),
                                     asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                     pad * sizeof(int32_t), 64u * sizeof(int32_t));
            } else {
                for (unsigned i = 0u; i < Rows; ++i) {
                    const unsigned r = row_begin + i;
                    const unsigned visible = (pos + r + 1u) / ratio;
                    if (first >= visible) continue;
                    asc_copy_ub2gm_align(codes + r * pad + first, out_cur + i * 64u, 64u * sizeof(int32_t));
                }
            }
            if (step + 2u < total_steps) {
                asc_sync_notify(PIPE_MTE3, PIPE_V, ev);
            }
            if (emit_pass0) {
                if (vk0 > 0) ++msb_cnt0;
                if (vk1 > 0) ++msb_cnt1;
                if (vk2 > 0) ++msb_cnt2;
                if (msb_cnt0 == 4u || msb_cnt1 == 4u || msb_cnt2 == 4u) {
                    const unsigned n0 = (msb_cnt0 == 4u) ? 4u : 0u;
                    const unsigned n1 = (msb_cnt1 == 4u) ? 4u : 0u;
                    const unsigned n2 = (msb_cnt2 == 4u) ? 4u : 0u;
                    ag_s2_chist_accum_3rows_vf(p0_hist, msb_buf, n0, n1, n2,
                                               n0 > 0u && !hist_init0, n1 > 0u && !hist_init1, n2 > 0u && !hist_init2);
                    if (n0) { hist_init0 = true; msb_cnt0 = 0u; }
                    if (n1) { hist_init1 = true; msb_cnt1 = 0u; }
                    if (n2) { hist_init2 = true; msb_cnt2 = 0u; }
                }
            }
        }
        if (emit_pass0 && bid < active_s2_bids) {
            if (msb_cnt0 > 0u || msb_cnt1 > 0u || msb_cnt2 > 0u || !hist_init0 || !hist_init1 || !hist_init2) {
                ag_s2_chist_accum_3rows_vf(p0_hist, msb_buf, msb_cnt0, msb_cnt1, msb_cnt2,
                                           !hist_init0, !hist_init1, !hist_init2);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
            __gm__ uint16_t* meta_u16 = reinterpret_cast<__gm__ uint16_t*>(meta_gm);
            constexpr unsigned MStride_u16 = kIndexedMetaStride * 2u;
            asc_copy_ub2gm_align(meta_u16 + row_begin * MStride_u16 + 16384u + bid * 256u,
                                 p0_hist, Rows, 256u * sizeof(uint16_t),
                                 asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 MStride_u16 * sizeof(uint16_t), 256u * sizeof(uint16_t));
        }
    }
}
