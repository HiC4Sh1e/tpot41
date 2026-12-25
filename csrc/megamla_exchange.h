#pragma once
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
