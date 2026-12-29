// Experimental TP8 split at the eight index sources. Included after the
// original MX8 bodies so the default path and the experiment share arithmetic.
#include "megamla_layout.h"

namespace megamla {
// Every stripe has a single writer and reader. The producer publishes into its
// own registered HCCL window, then sends an epoch doorbell to the even rank.
// The TP8 output rendezvous must finish before another source can publish.
// Never use the speculative position as the epoch: it can repeat on rollback.
template<bool Send>
__aicore__ inline void stripe(__gm__ uint32_t* local_win, __gm__ uint32_t* peer_win,
                              unsigned lane, __gm__ uint8_t* data ML_CLOCK_PARAM) {
    __gm__ uint8_t* local = reinterpret_cast<__gm__ uint8_t*>(local_win) + kBase;
    __gm__ uint8_t* peer = reinterpret_cast<__gm__ uint8_t*>(peer_win) + kBase;
    __gm__ uint8_t* counter = local + lane * kStride;
    const unsigned bell = (kLanes + lane) * kStride;
    const unsigned slot = kData + lane * 1024u;
    __ubuf__ uint8_t* ub = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
    __ubuf__ uint32_t* seq = (__ubuf__ uint32_t*)(ub + 1024u);
    __ubuf__ uint32_t* msg = seq + 8u;
    const uint64_t ctrl = asc_get_ctrl();
    asc_set_ctrl(ctrl & ~(1ULL << 49));
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)seq, counter, 32u);
    asc_sync_pipe(PIPE_ALL);
    const unsigned epoch = seq[0] + 1u;
    seq[0] = epoch;
    if constexpr (Send) {
        asc_copy_gm2ub_align(ub, data, 1024u);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(local + slot, ub, 1024u);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(peer + bell, (__ubuf__ uint8_t*)seq, 32u);
    } else {
        unsigned tries = 0;
        ML_MARK_IF(10);
        for (; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)msg, local + bell, 32u);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
            if (msg[0] == epoch) break;
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID3);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID3);
        }
        ML_MARK_IF(11);
        if (tries == V41_MTE_POLL_LIMIT) {
            seq[1] = 1u; // sticky, checked by v41_check
            for (unsigned j=0; j<256; ++j) ((__ubuf__ uint32_t*)ub)[j] = 0;
        } else {
            asc_copy_gm2ub_align(ub, peer + slot, 1024u);
        }
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(data, ub, 1024u);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_copy_ub2gm_align(counter, (__ubuf__ uint8_t*)seq, 32u);
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(ctrl);
}

// LI needs the same materialized rows for subsequent eight-head reuse layers.
// Keep the original ring current as well, for boundary comparisons.
__aicore__ inline void materialize(__gm__ int32_t* picks, __gm__ uint8_t* latent,
        __gm__ uint8_t* picked, __gm__ uint8_t* ring, __gm__ uint8_t* new_kv,
        unsigned pos) {
    if ASC_IS_AIV {
        const unsigned pid = block_idx * 2u + asc_get_sub_block_id();
        __ubuf__ uint8_t* buf = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __ubuf__ int32_t* ids = (__ubuf__ int32_t*)(buf + 48u*1024u);
        asc_copy_gm2ub_align(ids, picks + pid * 48u, 192u);
        asc_sync_pipe(PIPE_ALL);
        for (unsigned i=0; i<48; ++i)
            asc_copy_gm2ub_align(buf + i*1024u, latent + (unsigned)ids[i]*1024u, 1024u);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(picked + pid*48u*1024u, buf, 48u*1024u);
        if (pid < 6u) {
            asc_sync_pipe(PIPE_ALL);
            asc_copy_gm2ub_align(buf, new_kv + pid*1024u, 1024u);
            asc_sync_pipe(PIPE_ALL);
            asc_copy_ub2gm_align(ring + ((pos+pid)%128u)*1024u, buf, 1024u);
        }
        asc_sync_pipe(PIPE_ALL);
    }
}

// Within each four-rank group: rank 0 owns rows 0-1, rank 1 owns rows
// 2-3. Ranks 2 and 3 both score rows 4-5 and split their fan-out.
__aicore__ inline unsigned row_pair(unsigned r) {
    return (r & 3u) == 3u ? 2u : (r & 3u);
}

__aicore__ inline void exchange_rows(__gm__ uint32_t** wins, unsigned rank,
                                    __gm__ int32_t* picks) {
    if ASC_IS_AIV {
        const unsigned pid = block_idx * 2u + asc_get_sub_block_id();
        if (pid < 24u) {
            const unsigned link = (pid % 12u) / 4u;
            const unsigned peer = rank ^ (1u + link);
            const unsigned from = pid < 12u ? rank : peer;
            const unsigned to = pid < 12u ? peer : rank;
            if ((from & 3u) < 2u || (from & 3u) - 2u == (to & 3u)) {
                // Separate send and receive epochs on each bidirectional link.
                const unsigned lane = 18u + 8u*link + (from < to ? 0u : 4u) + (pid & 3u);
                auto data = (__gm__ uint8_t*)picks + row_pair(from)*4096u + (pid & 3u)*1024u;
                if (pid < 12u) stripe<true>(wins[rank], wins[peer], lane, data);
                else stripe<false>(wins[rank], wins[peer], lane, data);
            }
        }
    }
}
} // namespace megamla

template<bool LI, bool Wide = false, int LocalSource = -1, bool RowSplit = false, bool Bracket = false,
         int Short = 0, bool Many = false>
__global__ __mix__(1, 2) __schedmode__(1) void megamla_pair(
        __gm__ uint8_t* h_u8, __gm__ float* pre_in_gm, __gm__ uint8_t* fn_dual_u8,
        __gm__ uint8_t* x_ffn_u8, __gm__ float* post_in_gm, __gm__ float* comb_in_gm,
        __gm__ uint8_t* res_u8, __gm__ float* hc_tmp_gm,
        __gm__ float* hc_base_gm, __gm__ float* hc_scale_gm, __gm__ float* hc_norm_gm,
        __gm__ float* hc_next_gm, __gm__ float* hc_post_gm, __gm__ float* hc_comb_gm,
        __gm__ uint8_t* y_u8, __gm__ uint8_t* tail_u8,
        __gm__ uint8_t* b_qkv, __gm__ uint8_t* sb_qkv,
        __gm__ uint8_t* qn_u8, __gm__ uint8_t* kn_u8,
        __gm__ uint8_t* b_jq, __gm__ uint8_t* sb_jq,
        __gm__ uint8_t* wg_u8, __gm__ uint8_t* comp_w_u8, __gm__ uint8_t* cn_u8,
        __gm__ uint8_t* wk_u8, __gm__ uint8_t* ikn_u8, __gm__ float* table,
        __gm__ uint8_t* latent_u8, __gm__ uint8_t* keys_u8,
        __gm__ uint8_t* ring_u8, __gm__ float* sink,
        __gm__ uint8_t* b_wa, __gm__ uint8_t* sb_wa,
        __gm__ uint8_t* b_wb, __gm__ uint8_t* sb_wb,
        __gm__ int32_t* allowed, __gm__ int32_t* picks, __gm__ uint8_t* picked_u8,
        __gm__ float* out_f32,
        __gm__ uint8_t* mx_ws, __gm__ uint8_t* x_raw_16_u8, __gm__ float* both_16,
        __gm__ uint8_t* new_kv_u8, __gm__ float* joint_q_16,
        __gm__ uint8_t* q_rot16_u8, __gm__ uint8_t* iq_bf16_u8, __gm__ float* gain_f32,
        __gm__ float* proj_16, __gm__ uint8_t* comp_16_u8, __gm__ float* ik_16,
        __gm__ float* score_scratch, __gm__ int32_t* codes,
        __gm__ int32_t* hist_gm, __gm__ int32_t* meta_gm,
        __gm__ uint8_t* kv_ring_u8, __gm__ float* p_buf,
        __gm__ uint8_t* p_bf16_u8, __gm__ float* part_acc, __gm__ float* part_ml,
        __gm__ float* down_f32,
        __gm__ int32_t* cursor,
        unsigned pos, unsigned source, unsigned odd, float eps,
        unsigned pad, unsigned full_tiles,
        unsigned x_is_fp32, float hc_eps, float hc_rms_eps, unsigned hc_rounds,
        unsigned rank,
        __gm__ uint32_t* p0, __gm__ uint32_t* p1, __gm__ uint32_t* p2, __gm__ uint32_t* p3,
        __gm__ uint32_t* p4, __gm__ uint32_t* p5, __gm__ uint32_t* p6, __gm__ uint32_t* p7) {
    asc_init();
    ML_CLOCK_INIT;
    ag_resolve_live_cursor(cursor, source, pad, pos, odd, full_tiles);
    __gm__ uint32_t* wins[8] = {p0,p1,p2,p3,p4,p5,p6,p7};
    constexpr bool Local = LocalSource >= 0;
    constexpr bool Index = LI || Local;
    constexpr int Front = Local ? LocalSource : (LI ? -1 : 0);
    static_assert(!RowSplit || Local);
    // Joint-Q bank 0 is Q-B, bank 1 is LI-Q on odd ranks, partner Q-B on
    // even ranks. The front's redundant IQ pack on MLA is not consumed.
    if (h_u8 != nullptr) {
        ag_idx_mx8::ag_indexed_hc_front_mx8_body<Front,1>(
            h_u8, pre_in_gm, fn_dual_u8, x_ffn_u8, post_in_gm, comb_in_gm,
            res_u8, hc_tmp_gm, hc_base_gm, hc_scale_gm, hc_norm_gm,
            hc_next_gm, hc_post_gm, hc_comb_gm,
            y_u8, tail_u8, b_qkv, sb_qkv, qn_u8, kn_u8, b_jq, sb_jq, wg_u8, comp_w_u8, cn_u8,
            wk_u8, ikn_u8, table, latent_u8, keys_u8, mx_ws, x_raw_16_u8, both_16,
            new_kv_u8, joint_q_16, q_rot16_u8, iq_bf16_u8, gain_f32, proj_16,
            comp_16_u8, ik_16, pos, Index ? source : 0u, Index ? odd : 0u, eps,
            x_is_fp32, hc_eps, hc_rms_eps, hc_rounds, Index, true, LI ? nullptr : b_wb, LI ? nullptr : sb_wb);
    } else {
        ag_idx_mx8::ag_indexed_front_mx8_body<Front>(
            y_u8, tail_u8, b_qkv, sb_qkv, qn_u8, kn_u8, b_jq, sb_jq, wg_u8, comp_w_u8, cn_u8,
            wk_u8, ikn_u8, table, latent_u8, keys_u8, mx_ws, x_raw_16_u8, both_16,
            new_kv_u8, joint_q_16, q_rot16_u8, iq_bf16_u8, gain_f32, proj_16,
            comp_16_u8, ik_16, pos, Index ? source : 0u, Index ? odd : 0u, eps, Index, true,
            LI ? nullptr : b_wb, LI ? nullptr : sb_wb);
    }
    ag_rendezvous();
    ML_MARK(1);
    if constexpr (Local) {
        // Local eight-head attention eliminates the two serial O groups.
        // Score all six rows with resident queries or partition by row pair.
        constexpr unsigned src = LocalSource;
        const unsigned group = RowSplit ? megamla::row_pair(rank) : 0u;
        const bool k0 = src == 0u || pos / (src == 2u ? 2u : 1u) >= 2048u;
        ag_index_score_body<LocalSource, RowSplit || (!Short && !Bracket) || Short == 7, RowSplit>(
            iq_bf16_u8, keys_u8, gain_f32, allowed, score_scratch, codes, pos,
            src, pad, full_tiles, k0, group);
        // The per-tile handshake has already drained each Cube's score
        // workspace. Only the vector consumers of codes need to rendezvous.
        if constexpr (Short >= 5) ag_rendezvous_aiv_only();
        else ag_rendezvous();
        ML_MARK(3);
        ag_blocks_select_mx8_overlap_body<LocalSource, 0, false, RowSplit, Bracket, Short, Many>(
            codes, allowed, picks, hist_gm, meta_gm, pos, src, pad,
            ring_u8, new_kv_u8, kv_ring_u8, mx_ws, b_jq, sb_jq, joint_q_16,
            table, q_rot16_u8, b_wa, sb_wa, b_wb, sb_wb, true, false, group);
        ag_rendezvous();
        ML_MARK(4);
        if constexpr (RowSplit) {
            megamla::exchange_rows(wins, rank, picks);
            ag_rendezvous();
        }
        ML_MARK(6);
        ag_gather_mix_mx8_body<true, false>(
            q_rot16_u8, ring_u8, new_kv_u8, latent_u8, picks, picked_u8, table, sink,
            mx_ws, kv_ring_u8, p_buf, p_bf16_u8, part_acc, part_ml, pos);
        ag_rendezvous();
        ML_MARK(7);
        ag_idx_mx8::ag_proj_out_mx8_body<true, true, true>(
            mx_ws, b_wa, sb_wa, down_f32, b_wb, sb_wb, out_f32,
            rank, p0, p1, p2, p3, p4, p5, p6, p7 ML_CLOCK_ARG);
        ML_CLOCK_FLUSH();
        return;
    }
    const unsigned pid = block_idx*2u + asc_get_sub_block_id();
    const unsigned ratio = source == 2u ? 2u : 1u;
    const unsigned kv_count = source ? 6u / ratio : 0u;
    __gm__ uint8_t* delta = latent_u8 + (pos / ratio)*1024u;
    if constexpr (LI) {
        if ASC_IS_AIV {
            if (pid < kv_count) megamla::stripe<true>(wins[rank], wins[rank^1u], 12u+pid, delta+pid*1024u);
        }
        ag_rendezvous();
        ML_MARK(2);
        const bool k0_ok = (source == 0u) || pos / ratio >= 2048u;
        ag_index_score_body(iq_bf16_u8, keys_u8, gain_f32, allowed, score_scratch,
                            codes, pos, source, pad, full_tiles, k0_ok);
        ag_rendezvous();
    }
    ML_MARK(3);
    ag_blocks_select_mx8_overlap_body<-1, LI ? 2 : 1, Wide>(
        codes, allowed, picks, hist_gm, meta_gm, pos, source, pad,
        ring_u8, new_kv_u8, kv_ring_u8,
        mx_ws, b_jq, sb_jq, joint_q_16, table, q_rot16_u8,
        b_wa, sb_wa, b_wb, sb_wb, true, false);
    ag_rendezvous();
    ML_MARK(4);
    if ASC_IS_AIV {
        if (pid < 12u) {
            megamla::stripe<LI>(wins[rank], wins[rank^1u], pid, (__gm__ uint8_t*)picks + pid*1024u ML_CLOCK_ARG);
        } else if (!LI && pid < 12u+kv_count) {
            megamla::stripe<false>(wins[rank], wins[rank^1u], pid, delta+(pid-12u)*1024u ML_CLOCK_ARG);
        }
    }
    ML_MARK(5);
    ag_rendezvous();
    ML_MARK(6);
    if constexpr (LI) {
        megamla::materialize(picks,latent_u8,picked_u8,ring_u8,new_kv_u8,pos);
    } else if constexpr (Wide) {
        // A single gather and ring update supplies all 16 heads. The packed
        // WA inputs are separated by a workspace stride, as are their scales.
        ag_gather_mix_mx8_body<true, false, 2>(
            q_rot16_u8, ring_u8, new_kv_u8, latent_u8, picks, picked_u8,
            table, sink, mx_ws, kv_ring_u8, p_buf, p_bf16_u8, part_acc, part_ml, pos);
        ag_rendezvous();
        ML_MARK(7);
        ag_idx_mx8::ag_proj_out_mx8_body<false, true, true, 1>(
            mx_ws, b_wa, sb_wa, down_f32, b_wb, sb_wb, out_f32);
        ag_rendezvous();
        ML_MARK(8);
        ag_idx_mx8::ag_proj_out_mx8_body<true, true, true, 2>(
            mx_ws + ag_idx_mx8::MXWS_TOTAL_BYTES, b_wa + 4096u * 1024u, sb_wa + 4096u * 32u,
            down_f32, b_wb + 5120u * 1024u, sb_wb + 5120u * 32u, out_f32 + 6u * 5120u,
            rank, p0, p1, p2, p3, p4, p5, p6, p7 ML_CLOCK_ARG);
        ML_CLOCK_FLUSH();
        return; // All even-rank lanes have already participated in reduction.
    } else {
        // Each group uses the same pre-write window, independent sink, scales
        // and O weights. Replaying the same six ring writes is idempotent.
        for (unsigned g = 0; g < 2; ++g) {
            auto wa = b_wa + g*4096u*1024u;
            auto sa = sb_wa + g*4096u*32u;
            auto wb = b_wb + g*5120u*1024u;
            auto sb = sb_wb + g*5120u*32u;
            ag_gather_mix_mx8_body<true,true>(
                q_rot16_u8 + g*6u*16u*1024u, ring_u8, new_kv_u8, latent_u8, picks, picked_u8,
                table, sink + g*8u, mx_ws, kv_ring_u8, p_buf, p_bf16_u8, part_acc, part_ml, pos,
                g ? wa : nullptr, g ? sa : nullptr, g ? wb : nullptr, g ? sb : nullptr);
            ag_rendezvous();
            ag_idx_mx8::ag_proj_out_mx8_body<false,true,true>(
                mx_ws, wa, sa, down_f32, wb, sb, out_f32 + g*6u*5120u);
            ag_rendezvous();
        }
    }
    ML_MARK(13);
    ag_rendezvous();
    ML_MARK(7);
    if ASC_IS_AIV {
        if (pid % 4u == 0u)
            ag_reduce::ag_mte_pull_1rtt_fastpoll<true>(out_f32, 6u, rank, wins, pid / 4u, 0 ML_CLOCK_ARG);
    }
    asc_sync_pipe(PIPE_ALL);
    ML_CLOCK_FLUSH();
}

// Same ABI as run_indexed_hc_cursor_mx8_comm. L14 passes null boundary args.
extern "C" int run_megamla_v3(
        uint8_t* h_u8, float* pre_in_gm, uint8_t* fn_dual_u8,
        uint8_t* x_ffn_u8, float* post_in_gm, float* comb_in_gm,
        uint8_t* res_u8, float* hc_tmp_gm,
        float* hc_base_gm, float* hc_scale_gm, float* hc_norm_gm,
        float* hc_next_gm, float* hc_post_gm, float* hc_comb_gm,
        uint8_t* y_u8, uint8_t* tail_u8,
        uint8_t* b_qkv, uint8_t* sb_qkv,
        uint8_t* qn_u8, uint8_t* kn_u8,
        uint8_t* b_jq, uint8_t* sb_jq,
        uint8_t* wg_u8, uint8_t* comp_w_u8, uint8_t* cn_u8,
        uint8_t* wk_u8, uint8_t* ikn_u8, float* table,
        uint8_t* latent_u8, uint8_t* keys_u8,
        uint8_t* ring_u8, float* sink,
        uint8_t* b_wa, uint8_t* sb_wa,
        uint8_t* b_wb, uint8_t* sb_wb,
        int32_t* allowed, int32_t* picks, uint8_t* picked_u8,
        float* out_f32,
        uint8_t* mx_ws, uint8_t* x_raw_16_u8, float* both_16,
        uint8_t* new_kv_u8, float* joint_q_16,
        uint8_t* q_rot16_u8, uint8_t* iq_bf16_u8, float* gain_f32,
        float* proj_16, uint8_t* comp_16_u8, float* ik_16,
        float* score_scratch, int32_t* codes,
        int32_t* hist_gm, int32_t* meta_gm,
        uint8_t* kv_ring_u8, float* p_buf,
        uint8_t* p_bf16_u8, float* part_acc, float* part_ml,
        float* down_f32,
        int32_t* cursor,
        unsigned pos, unsigned source, unsigned odd, float eps,
        unsigned pad, unsigned full_tiles,
        unsigned x_is_fp32, float hc_eps, float hc_rms_eps, unsigned hc_rounds,
        unsigned rank,
        uint32_t* p0, uint32_t* p1, uint32_t* p2, uint32_t* p3,
        uint32_t* p4, uint32_t* p5, uint32_t* p6, uint32_t* p7, aclrtStream stream, unsigned variant) {
    if (!cursor || !picks || !out_f32 || !p0 || !p7 || rank>=8u ||
        source>2u || (h_u8 && !x_ffn_u8)) return -1;
#define ML_LAUNCH(...) megamla_pair<__VA_ARGS__><<<AG_WORKERS, 0, stream>>>( \
            h_u8, pre_in_gm, fn_dual_u8, \
            x_ffn_u8, post_in_gm, comb_in_gm, \
            res_u8, hc_tmp_gm, \
            hc_base_gm, hc_scale_gm, hc_norm_gm, \
            hc_next_gm, hc_post_gm, hc_comb_gm, \
            y_u8, tail_u8, \
            b_qkv, sb_qkv, \
            qn_u8, kn_u8, \
            b_jq, sb_jq, \
            wg_u8, comp_w_u8, cn_u8, \
            wk_u8, ikn_u8, table, \
            latent_u8, keys_u8, \
            ring_u8, sink, \
            b_wa, sb_wa, \
            b_wb, sb_wb, \
            allowed, picks, picked_u8, \
            out_f32, \
            mx_ws, x_raw_16_u8, both_16, \
            new_kv_u8, joint_q_16, \
            q_rot16_u8, iq_bf16_u8, gain_f32, \
            proj_16, comp_16_u8, ik_16, \
            score_scratch, codes, \
            hist_gm, meta_gm, \
            kv_ring_u8, p_buf, \
            p_bf16_u8, part_acc, part_ml, \
            down_f32, \
            cursor, \
            pos, source, odd, eps, \
            pad, full_tiles, \
            x_is_fp32, hc_eps, hc_rms_eps, hc_rounds, \
            rank, \
            p0, p1, p2, p3, \
            p4, p5, p6, p7);
    if (variant >= 14u && variant <= 16u) {
        // Isolate the score boundary (14), earlier Q notification (15)
        // and resident query scoring (16). L20 stays identical to V13.
        if (source == 1u) { ML_LAUNCH(false, false, 1, false, false, 3) }
        else if (variant == 14u) {
            if (source == 2u) { ML_LAUNCH(false, false, 2, false, false, 5) }
            else { ML_LAUNCH(false, false, 0, false, false, 5) }
        } else if (variant == 15u) {
            if (source == 2u) { ML_LAUNCH(false, false, 2, false, false, 6) }
            else { ML_LAUNCH(false, false, 0, false, false, 6) }
        } else {
            if (source == 2u) { ML_LAUNCH(false, false, 2, false, false, 7) }
            else { ML_LAUNCH(false, false, 0, false, false, 7) }
        }
    } else if (variant == 13u) {
        if (source == 1u) { ML_LAUNCH(false, false, 1, false, false, 3) }
        else if (source == 2u) { ML_LAUNCH(false, false, 2, false, false, 4) }
        else { ML_LAUNCH(false, false, 0, false, false, 4) }
    } else if (variant == 12u) {
        if (source == 1u) { ML_LAUNCH(false, false, 1, false, false, 3) }
        else if (source == 2u) { ML_LAUNCH(false, false, 2, false, false, 3) }
        else { ML_LAUNCH(false, false, 0, false, false, 3) }
    } else if (variant == 18u || variant == 19u) {
        // L20 produces each rank's local allow rows. All four readers use
        // the very same row_pair(rank). Only picks cross the TP8 fabric.
        if (source == 1u) { ML_LAUNCH(false, false, 1, true, false, 1) }
        else if (source == 2u) {
            if (variant == 19u) { ML_LAUNCH(false, false, 2, true, false, 1, true) }
            else { ML_LAUNCH(false, false, 2, true, false, 1) }
        } else {
            if (variant == 19u) { ML_LAUNCH(false, false, 0, true, false, 1, true) }
            else { ML_LAUNCH(false, false, 0, true, false, 1) }
        }
    } else if (variant == 17u) {
        // Preserve V11 scoring, L20 block maxima, exchange and materialization.
        if (source == 1u) { ML_LAUNCH(false, false, 1, false, false, 1) }
        else if (source == 2u) { ML_LAUNCH(false, false, 2, true, false, 1, true) }
        else { ML_LAUNCH(false, false, 0, true, false, 1, true) }
    } else if (variant == 11u) {
        // Long sequences: keep row-sharded scoring and send each lane's
        // final contiguous IDs directly into the exchange buffer.
        if (source == 1u) { ML_LAUNCH(false, false, 1, false, false, 1) }
        else if (source == 2u) { ML_LAUNCH(false, false, 2, true, false, 1) }
        else { ML_LAUNCH(false, false, 0, true, false, 1) }
    } else if (variant >= 2u) {
        if (variant > 7u) return -2;
        if (variant >= 6u) {
            // Opt-in TP8 selection experiments. Keep ordinary per-rank score
            // and O projection. V6 writes the final picks directly, V7 also
            // packs pairs of histogram counts for short worker slices.
            if (source == 1u) {
                if (variant == 6u) { ML_LAUNCH(false, false, 1, false, false, 1) }
                else { ML_LAUNCH(false, false, 1, false, false, 2) }
            } else if (source == 2u) {
                if (variant == 6u) { ML_LAUNCH(false, false, 2, false, false, 1) }
                else { ML_LAUNCH(false, false, 2, false, false, 2) }
            } else {
                if (variant == 6u) { ML_LAUNCH(false, false, 0, false, false, 1) }
                else { ML_LAUNCH(false, false, 0, false, false, 2) }
            }
        } else if (variant >= 4u) {
            if (source == 1u) { ML_LAUNCH(false, false, 1, false, true) }
            else if (source == 2u) {
                if (variant == 5u) { ML_LAUNCH(false, false, 2, true, true) }
                else { ML_LAUNCH(false, false, 2, false, true) }
            } else {
                if (variant == 5u) { ML_LAUNCH(false, false, 0, true, true) }
                else { ML_LAUNCH(false, false, 0, false, true) }
            }
        } else
        // Keep L20 replicated: its per-row candidates live until L36.
        if (source == 1u) { ML_LAUNCH(false, false, 1) }
        else if (source == 2u) {
            if (variant == 3u) { ML_LAUNCH(false, false, 2, true) }
            else { ML_LAUNCH(false, false, 2) }
        } else {
            if (variant == 3u) { ML_LAUNCH(false, false, 0, true) }
            else { ML_LAUNCH(false, false, 0) }
        }
    } else if (rank & 1u) { ML_LAUNCH(true) }
    else if (variant == 1u) { ML_LAUNCH(false, true) }
    else { ML_LAUNCH(false) }
#undef ML_LAUNCH
    return 0;
}

extern "C" int ds41_local_allow_rows() { return 2; }
extern "C" int ds41_index_select_workers() { return 30; }
