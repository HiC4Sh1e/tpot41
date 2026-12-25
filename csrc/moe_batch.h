// Paired 12-row gate/shared-up launch. The six-row gate-first signal map does not cover both requests.
__aicore__ inline void mega_gate_shup_and_preload_tp8(
        __gm__ bfloat16_t* x, __gm__ float* logits,
        __gm__ bfloat16_t* xq, __gm__ float* shared_up_r,
        __gm__ uint8_t* a, __gm__ uint8_t* sa, __gm__ bfloat16_t* shdown_r,
        unsigned rows) {
    constexpr unsigned K = 5120, M = 16, Width = 32, Step = 512, KSteps = K / Step;
    if (block_idx < 30u) {
        const bool is_gate = (block_idx < 12u);
        const unsigned worker = is_gate ? block_idx : (block_idx - 12u);
        const unsigned N = is_gate ? 384u : 576u;
        __gm__ bfloat16_t* in_ptr = is_gate ? x : xq;
        __gm__ float* out_ptr = is_gate ? logits : shared_up_r;

        __cbuf__ bfloat16_t* input = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cbuf__ bfloat16_t* panel = input + M * K;
        __ca__ bfloat16_t* lhs = (__ca__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cb__ bfloat16_t* rhs = (__cb__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cc__ float* acc = (__cc__ float*)asc_get_phy_buf_addr(0);

        asc_set_gm2l1_nz_para(1, 1, M, 0);
        asc_copy_gm2l1_nd2nz(input, in_ptr, K * sizeof(bfloat16_t),
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, K, 0, false);
        asc_fill_value_config padding{};
        padding.repeat = K / 16; padding.blk_num = M - rows; padding.dst_gap = rows;
        asc_fill_l1(input + rows * 16, 0u, padding);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        for (unsigned t = 0; t < KSteps; ++t) {
            event_t slot = (t & 1u) ? EVENT_ID1 : EVENT_ID0;
            __ca__ bfloat16_t* la = lhs + (t & 1u) * M * Step;
            __cb__ bfloat16_t* rb = rhs + (t & 1u) * Width * Step;
            if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, slot);
            asc_copy_l12l0a(la, input + t * M * Step, 0, 0, 1, Step / 16, 1, 1);
            asc_copy_l12l0b(rb, panel + t * Width * Step, 0, 0,
                            Width / 16, Step / 16, Width / 16, Width / 16);
            if (t + 1u == KSteps) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                mega_preload_a_sa_shdown_s1<false>(a, sa, shdown_r);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, slot);
            asc_sync_wait(PIPE_MTE1, PIPE_M, slot);
            if (t > 0u) asc_sync_pipe(PIPE_M);
            asc_mmad(acc, la, rb, M, Step, Width, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
            if (t + 2u < KSteps) asc_sync_notify(PIPE_M, PIPE_MTE1, slot);
        }
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm(out_ptr + worker * Width, acc, Width, rows, N, M,
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                        asc_relu_pre_mode::NONE, false, true, false, false);
        asc_sync_pipe(PIPE_FIX);
    } else {
        mega_preload_a_sa_shdown_s1<false>(a, sa, shdown_r);
    }
    asc_sync_inter_arrive(PIPE_FIX, 11);
    asc_sync_inter_wait(PIPE_S, 11);
    asc_sync_intra_arrive(PIPE_S, 13);
    asc_sync_intra_arrive(PIPE_S, 29);
}

#pragma once

// Included at the end of moe.asc. Inputs are individual kernel arguments:
// graph capture owns their addresses and never reads a host pointer table
// on device. The 39 stock slots are followed by B-1 groups of slots 24..28.
#define MOE_BATCH_ARGS(I) __gm__ bfloat16_t* h##I, __gm__ float* attn##I, \
    __gm__ float* post##I, __gm__ float* comb##I, __gm__ float* pre##I
#define MOE_BATCH_VALUES(P) {P##0, P##1, P##2, P##3, P##4, P##5, P##6, P##7}

__global__ __mix__(1, 2) __schedmode__(1) void mx_mega_tp8_batch_bf16_kernel(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* gate, __gm__ float* bias,
        __gm__ bfloat16_t* shup_r, __gm__ bfloat16_t* shdown_r,
        __gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ uint8_t* sa, __gm__ uint8_t* sb,
        __gm__ uint8_t* da, __gm__ uint8_t* db, __gm__ uint8_t* dsa, __gm__ uint8_t* dsb,
        __gm__ uint8_t* table, __gm__ int32_t* ids, __gm__ float* coeff,
        __gm__ float* up, __gm__ float* down, __gm__ float* logits,
        __gm__ bfloat16_t* xq, __gm__ float* shared_up_r, __gm__ bfloat16_t* mid_r,
        __gm__ float* shared_r, __gm__ float* out, unsigned batch, unsigned rank,
        float temp, float scale,
        MOE_BATCH_ARGS(0), MOE_BATCH_ARGS(1), MOE_BATCH_ARGS(2), MOE_BATCH_ARGS(3),
        MOE_BATCH_ARGS(4), MOE_BATCH_ARGS(5), MOE_BATCH_ARGS(6), MOE_BATCH_ARGS(7),
        __gm__ float* fn, __gm__ float* base, __gm__ float* hc_scale, __gm__ float* norm,
        __gm__ bfloat16_t* res, __gm__ bfloat16_t* raw, __gm__ float* tmp,
        __gm__ float* next, __gm__ float* next_post, __gm__ float* next_comb,
        float eps, float rms,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    asc_init();
    constexpr unsigned Rows = 6u, Pair = 2u * Rows, D = 5120u;
    constexpr unsigned ABytes = AX * (D / TK);
    constexpr unsigned DaBytes = Rows * 6u * 9u * AX;
    __gm__ bfloat16_t* hs[8] = MOE_BATCH_VALUES(h);
    __gm__ float* attns[8] = MOE_BATCH_VALUES(attn);
    __gm__ float* posts[8] = MOE_BATCH_VALUES(post);
    __gm__ float* combs[8] = MOE_BATCH_VALUES(comb);
    __gm__ float* pres[8] = MOE_BATCH_VALUES(pre);
    __gm__ uint32_t* windows[8] = MOE_BATCH_VALUES(w);

#pragma nounroll
    for (unsigned first = 0u; first < batch; first += 2u) {
        if ASC_IS_AIC {
            mega_preload_gate_and_shup_s2(gate, shup_r);
            mega_early_dcci_ids(ids, Pair);
        }
        // Keep each six-row mHC reduction and MXFP8 pack intact. The
        // first barrier after stage 2 also retires tmp/up before reuse.
#pragma nounroll
        for (unsigned j = 0u; j < 2u; ++j) {
            const unsigned lane = first + j;
            if ASC_IS_AIV {
                mega_hc_partials_all64_s3(
                    hs[lane], attns[lane], posts[lane], combs[lane], pres[lane], fn, norm,
                    res + lane * Rows * 4u * D, raw, tmp, up,
                    da + j * DaBytes, dsa + j * (DaBytes / 32u), Rows, nullptr);
            }
            mega_aiv_barrier_no_aic_stall();
            if ASC_IS_AIV {
                const unsigned pid = block_idx * 2u + asc_get_sub_block_id();
                if (pid < 40u) {
                    mega_hc_norm_quant_pack_col40_s1<true>(
                        up, x + j * Rows * D, xq + j * Rows * D,
                        a + j * ABytes, sa + j * (ABytes / 32u), rms);
                } else if (pid >= 58u) {
                    mx_hc_sink_mix(tmp, base, hc_scale, next + lane * Rows * 4u,
                                   next_post + lane * Rows * 4u, next_comb + lane * Rows * 16u,
                                   pid - 58u, eps, rms);
                }
            }
            if (j == 0u) mega_aiv_barrier_no_aic_stall();
            else mega_stage2_to_stage3_sync_s2();
        }

        // Share one weight load and one M=16 matmul across both requests
        // for each of gate, shared up and (inside mega_routed_tp8) down.
        if ASC_IS_AIC {
            mega_gate_shup_and_preload_tp8(x, logits, xq, shared_up_r, a, sa, shdown_r, Pair);
        }
        if ASC_IS_AIV {
            const unsigned pid = mega_tile_spread_pid();
            if (pid < Pair) {
                __ubuf__ float* bias_ub = (__ubuf__ float*)asc_get_phy_buf_addr(0);
                asc_copy_gm2ub_align(bias_ub, bias, 1536u);
                asc_sync_intra_wait(PIPE_MTE2, 13);
                mega_gate_select_tp8_preloaded_bias(logits, ids, coeff, bias_ub, pid, temp, scale);
            } else if (pid < Pair * 3u) {
                asc_sync_intra_wait(PIPE_MTE2, 13);
                mega_shared_act_tp8_fast<Pair>(shared_up_r, mid_r, Pair);
            } else {
                asc_sync_intra_wait(PIPE_S, 13);
            }
        }
        mega_aiv_barrier_no_aic_stall();

        // The routed expert plan has at most 36 entries per request. Keep
        // its original first-occurrence ordering, W2 sum and BF16 wire epoch.
#pragma nounroll
        for (unsigned j = 0u; j < 2u; ++j) {
            const unsigned lane = first + j;
            if ASC_IS_AIC {
                if (j != 0u) {
                    // W2 overwrote L1. Only the second packet's A and SA
                    // need reloading because both shared outputs are ready.
                    __cbuf__ uint8_t* panel = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
                    mega_read_l1_hot(panel, a + ABytes, ABytes);
                    mega_read_l1_hot(panel + ABytes, sa + ABytes / 32u, ABytes / 32u);
                }
            }
            mega_routed_tp8<true, false, true, false, true>(
                a + j * ABytes, b, sa + j * (ABytes / 32u), sb,
                da + j * DaBytes, db, dsa + j * (DaBytes / 32u), dsb, table,
                ids + j * Rows * 8u, coeff + j * Rows * 8u, up, down, Rows, rank,
                nullptr, mid_r, shared_r + j * Rows * D, out + lane * Rows * D, windows, nullptr, j);
            // All cores drain W2, reads of shared scratch, and the wire
            // stores before any participant can start the next request.
            if (lane + 1u < batch) mx_rendezvous();
        }
    }
    asc_sync_pipe(PIPE_ALL);
}
#undef MOE_BATCH_ARGS
#undef MOE_BATCH_VALUES

#define MOE_BATCH_PASS(I) (BF)inputs[I][0], (FP)inputs[I][1], (FP)inputs[I][2], \
                          (FP)inputs[I][3], (FP)inputs[I][4]
extern "C" int mega_tp8_launch_batch_bf16(void** ptr, unsigned batch, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          void** windows, aclrtStream stream) {
    if (!windows || (batch != 2u && batch != 4u && batch != 8u)
            || !mega_tp8_tp8_valid_table(ptr, 6u, rank, temp)) return -1;
    void** inputs[8];
    for (unsigned j = 0u; j < 8u; ++j) {
        inputs[j] = ptr + ((j && j < batch) ? 39u + (j - 1u) * 5u : 24u);
        for (unsigned k = 0u; k < 5u; ++k) {
            const auto addr = reinterpret_cast<uintptr_t>(inputs[j][k]);
            if (!addr || (addr & 31u)) return -1;
        }
    }
    using BF = bfloat16_t*; using FP = float*; using U8 = uint8_t*; using I32 = int32_t*; using W = uint32_t*;
    mx_mega_tp8_batch_bf16_kernel<<<Workers, 0, stream>>>(
        (BF)ptr[0],  (BF)ptr[1],  (FP)ptr[2],  (BF)ptr[3],  (BF)ptr[4],
        (U8)ptr[5],  (U8)ptr[6],  (U8)ptr[7],  (U8)ptr[8],  (U8)ptr[9],
        (U8)ptr[10], (U8)ptr[11], (U8)ptr[12], (U8)ptr[13], (I32)ptr[14],
        (FP)ptr[15], (FP)ptr[16], (FP)ptr[17], (FP)ptr[18], (BF)ptr[19],
        (FP)ptr[20], (BF)ptr[21], (FP)ptr[22], (FP)ptr[23], batch, rank, temp, scale,
        MOE_BATCH_PASS(0), MOE_BATCH_PASS(1), MOE_BATCH_PASS(2), MOE_BATCH_PASS(3),
        MOE_BATCH_PASS(4), MOE_BATCH_PASS(5), MOE_BATCH_PASS(6), MOE_BATCH_PASS(7),
        (FP)ptr[29], (FP)ptr[30], (FP)ptr[31], (FP)ptr[32], (BF)ptr[33],
        (BF)ptr[34], (FP)ptr[35], (FP)ptr[36], (FP)ptr[37], (FP)ptr[38],
        eps, rms, (W)windows[0], (W)windows[1], (W)windows[2], (W)windows[3],
        (W)windows[4], (W)windows[5], (W)windows[6], (W)windows[7]);
    return 0;
}
#undef MOE_BATCH_PASS
