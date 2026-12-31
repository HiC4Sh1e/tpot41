#include <stdint.h>
#include "v41_config.h"

#ifndef V41_MTE_BLOCKS
#define V41_MTE_BLOCKS 16
#endif
#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

#ifndef V41_MTE_BANKS
#define V41_MTE_BANKS 1
#endif

namespace tpot_mte {
constexpr uint32_t kBanks = V41_MTE_BANKS;
static_assert(kBanks == 1 || kBanks == 2);
constexpr uint32_t kWorld = 8;
constexpr uint32_t kBlocks = V41_MTE_BLOCKS;
constexpr uint32_t kPollLimit = V41_MTE_POLL_LIMIT;
static_assert(kPollLimit > 0 && kPollLimit < 0x80000000U);
constexpr uint32_t kRow = 5120;
constexpr uint32_t kRows = 9;
constexpr uint32_t kFlagWords = 8;  // one 32-byte DMA granule per writer
constexpr uint32_t kGroup = kWorld * kFlagWords;
constexpr uint32_t kFlags = 2 * kBlocks * kGroup;
constexpr uint32_t kSlice = kRow * kRows / kBlocks;
constexpr uint32_t kBytes = (kFlags + kBanks * kRow * kRows) * sizeof(uint32_t);
static_assert(kBlocks >= 16 && kBlocks <= 64 && kRow % (8 * kBlocks) == 0);
}
#include <acl/acl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

using namespace tpot_mte;

namespace {
constexpr uint32_t kLanes64 = 64u;
constexpr uint32_t kFlagWords64 = 8u;
constexpr uint32_t kGroup64 = kWorld * kFlagWords64;            // 64 words
constexpr uint32_t kFlagsWords64 = 2u * kLanes64 * kGroup64;    // 8,192 words (32 KiB)

// `tpot_mte_ext64` / `tpot_mte_rs7_ag1` (`[384 KiB .. 2.16 MiB)`):
// Full 64-lane flag table is 8,192 words (32 KiB) starting at 98,304 words (covers BOTH rs7_ag1
// `[98,304..99,840)` AND all 64 lanes of `tpot_mte_ext64` `[98,304..106,496)`!).
constexpr uint32_t kBaseWordsExt64 = 98304u;                    // 384 KiB
constexpr uint32_t kSelfBaseRs64 = kBaseWordsExt64;             // 384 KiB
constexpr uint32_t kSelfWordsRs64 = kLanes64 * kFlagWords64;    // 512 words (2 KiB)
constexpr uint32_t kFlagsWordsRsA = 2u * 8u * kGroup64;         // 1,024 words (4 KiB)
constexpr uint32_t kZeroWordsExt64 = kFlagsWords64;             // 8,192 words (32 KiB)

// `tpot_mte_fast64` (`[2.1875 MiB .. 2.469 MiB)`):
constexpr uint32_t kBaseWordsFast64 = 573440u;
constexpr uint32_t kSliceWordsFast64 = 512u;
constexpr uint32_t kEndWordsFast64 = kBaseWordsFast64 + kFlagsWords64 + 2u * kLanes64 * kSliceWordsFast64; // 647,168

// `tpot_mte_rs7_ag1` Phase-B (`[2.469 MiB .. 2.53125 MiB)`):
constexpr uint32_t kInboxBaseRsB = kEndWordsFast64;             // 647,168
constexpr uint32_t kFlagsWordsRsB = kFlagsWords64;              // 8,192 words (32 KiB)
constexpr uint32_t kPayloadWordsRsB = 2u * 8u * 512u;           // 8,192 words (32 KiB)
constexpr uint64_t kEndBytesAll64 =
    uint64_t(kInboxBaseRsB + kFlagsWordsRsB + kPayloadWordsRsB) * sizeof(uint32_t); // 2,654,208 B (2.53125 MiB)

// Wave-58B Disjoint 2-Bank Direct PUSH Domains (`[4.0 MiB .. 10.0 MiB)` inside 512 MiB HCCS window):
//   - `tpot_mte_push_attn`  (`[4.0 MiB .. 5.5 MiB)`): legacy 40-lane BF16 Attn S8 Direct PUSH (until fused_target_40l migrates to sent_attn)
//   - `tpot_mte_push_draft` (`[8.0 MiB .. 10.0 MiB)`): legacy Draft 3L Direct PUSH slot (retained for backward-compat check)
constexpr uint32_t kBaseWordsPushAttn    = 1048576u; // 4.0 MiB
constexpr uint32_t kBaseWordsPushDraft   = 2097152u; // 8.0 MiB
constexpr uint64_t kEndBytesPushAll      = 10ull * 1024ull * 1024ull; // 10.0 MiB
// Wave-59C Disjoint 2-Bank Bookend Direct PUSH Domain (`[10.0 MiB .. 15.0 MiB)` inside 512 MiB HCCS window):
//   - 32 KiB 64-lane flag table + 4 KiB Verifier granule-major 2-bank piggyback inbox + ~4.02 MiB payload!
constexpr uint32_t kBaseWordsPushBookend = 2621440u; // 10.0 MiB
constexpr uint64_t kEndBytesPushBookend  = 15ull * 1024ull * 1024ull; // 15.0 MiB
// Wave-60A Disjoint High-Speed Comm Domains (`[16.0 MiB .. 22.0 MiB)` inside 512 MiB HCCS window):
//   - `tpot_mte_fast64` (512B flags + LD_DEV/ST_DEV + NOTALLOC_CLEAN) `[16.0 MiB .. 17.0 MiB)`:
//     2 banks x 64 lanes x 8 peers x 512 B = 512 KiB flags + 256 KiB payload = 768 KiB
//   - `tpot_mte_sent_attn` (RING=4 0xFFFF BF16 Sentinel PUSH) `[17.0 MiB .. 19.5 MiB)`:
//     4 KiB self counters (zeroed) + 4 x 40 x 8 x 1,536 B = 1,920 KiB payload (0xFF pre-filled!)
//   - `tpot_mte_sent_draft` (RING=4 0xFFFF BF16 Sentinel PUSH) `[19.5 MiB .. 21.5 MiB)`:
//     4 KiB self counters (zeroed) + 4 x 40 x 8 x 1,280 B = 1,600 KiB payload (0xFF pre-filled!)
//   - `tpot_mte_sent_moe`   (RING=4 0xFFFF BF16 Sentinel PUSH, Switch #1 V41_MOE_AR_WIRE=1) `[21.5 MiB .. 24.0 MiB)`:
//     4 KiB self counters (zeroed) + 4 x 40 x 8 x 1,536 B = 1,920 KiB payload (0xFF pre-filled!)
constexpr uint32_t kFlagWords512          = 128u;                               // 512 B per peer flag slot
constexpr uint32_t kGroup512              = kWorld * kFlagWords512;             // 1,024 words (4 KiB)
constexpr uint32_t kFlagsWords512         = 2u * kLanes64 * kGroup512;          // 131,072 words (512 KiB)
constexpr uint32_t kBaseWordsFast64W60a   = 4194304u;                           // 16.0 MiB
constexpr uint32_t kBaseWordsSentAttn     = 4456448u;                           // 17.0 MiB
constexpr uint32_t kBaseWordsSentDraft    = 5111808u;                           // 19.5 MiB
constexpr uint32_t kBaseWordsSentMoe      = 5636096u;                           // 21.5 MiB
constexpr uint32_t kSelfWordsSent         = 1024u;                              // 4 KiB self-epoch/status table
constexpr uint32_t kPayloadWordsSentAttn  = 4u * 40u * kWorld * 384u;           // 491,520 words (1,920 KiB)
constexpr uint32_t kPayloadWordsSentDraft = 4u * 40u * kWorld * 320u;           // 409,600 words (1,600 KiB)
constexpr uint32_t kPayloadWordsSentMoe   = 4u * 40u * kWorld * 384u;           // 491,520 words (1,920 KiB)
constexpr uint64_t kEndBytesW60a          = 22ull * 1024ull * 1024ull;          // 22.0 MiB
constexpr uint64_t kEndBytesSentMoe       = 24ull * 1024ull * 1024ull;          // 24.0 MiB
// Wave-63C Disjoint IndexedAttn Sentinel PUSH Domain (`[24.0 MiB .. 25.0 MiB)` inside 512 MiB HCCS window):
//   - 4 KiB self-epoch/status table (zeroed at init, checked via checkSelfSent)
//   - 816 KiB RING=4 0xFFFFFFFF (-1) sentinel payload (V1d PicksSent 48 KiB + V2c S/8 P0/P1/Picks/L20P0/L20P1 768 KiB)
constexpr uint32_t kBaseWordsSentIdx      = 6291456u;                           // 24.0 MiB
constexpr uint32_t kPayloadWordsSentIdx   = 208896u;                            // 816 KiB (0xFF pre-filled!)
constexpr uint64_t kEndBytesSentIdx       = 25ull * 1024ull * 1024ull;          // 25.0 MiB
// Wave-69B 2A Disjoint Draft MoE OCP MXFP8 Sentinel PUSH Domain ([25.0 MiB .. 26.25 MiB)):
//   - 4 KiB self-epoch/status table (zeroed at init, checked via checkSelfSent)
//   - 1,024 KiB RING=4 x 64 lanes x 8 ranks x 512 B payload (0xFF pre-filled!)
constexpr uint32_t kBaseWordsSentDraftMoe    = 6553600u;                        // 25.0 MiB
constexpr uint32_t kPayloadWordsSentDraftMoe = 4u * 64u * kWorld * 128u;        // 262,144 words (1,024 KiB)
constexpr uint64_t kEndBytesSentDraftMoe     = 26ull * 1024ull * 1024ull + 256ull * 1024ull; // 26.25 MiB
} // namespace

extern "C" int mega_tp8_launch_comm_bf16(void** ptr, unsigned rows, unsigned rank,
                                         float temp, float scale, float eps, float rms,
                                         void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_bf16_mx8sh(void** ptr, unsigned rows, unsigned rank,
                                               float temp, float scale, float eps, float rms,
                                               void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_bf16_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                                   float temp, float scale, float eps, float rms,
                                                   void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_fp32_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                                   float temp, float scale, float eps, float rms,
                                                   void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_fp32_fp32fn_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                                          float temp, float scale, float eps, float rms,
                                                          void** windows, aclrtStream stream);

namespace {
std::mutex lock;
struct Context {
    HcclComm comm = nullptr;
    uint32_t rank = 0;
    void* windows[kWorld] = {};
    void* stream = nullptr;
    uint64_t min_window_bytes = 0;
    bool has_all64 = false;
    bool has_push = false;
    bool has_push_bookend = false;
    bool has_w60a = false;
    bool has_sent_moe = false;
    bool has_sent_idx = false;
    bool has_sent_draft_moe = false;
};
Context ctx;

int report(const char* op, int rc) {
    if (rc != 0) std::fprintf(stderr, "v41 mega_tp8_tp8 %s failed, rc=%d\n", op, rc);
    return rc;
}
#define CHECK(call) do { const int rc = (call); if (rc != 0) return report(#call, rc); } while (0)

bool valid(void* base, uint64_t bytes) {
    return base && !(reinterpret_cast<uintptr_t>(base) & 31U) && bytes >= kBytes;
}

int checkSelfRs64() {
    uint32_t self64[kSelfWordsRs64];
    const void* src = static_cast<const uint32_t*>(ctx.windows[ctx.rank]) + kSelfBaseRs64;
    CHECK(aclrtMemcpy(self64, sizeof(self64), src, sizeof(self64), ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kLanes64; ++lane) {
        const uint32_t* p = self64 + lane * kFlagWords64;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 rs7_ag1 timeout rank=%u lane=%u epoch=%u phase=%u status=0x%08x\n",
                         ctx.rank, lane, p[0], (p[1] >> 8) & 3U, p[1]);
            return -11;
        }
    }
    return 0;
}

int checkFlags64(uint32_t base_words, const char* tag) {
    uint32_t flags64[kFlagsWords64];
    const void* src = static_cast<const uint32_t*>(ctx.windows[ctx.rank]) + base_words;
    CHECK(aclrtMemcpy(flags64, sizeof(flags64), src, sizeof(flags64), ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kLanes64; ++lane) {
        const uint32_t* p = flags64 + lane * 2 * kGroup64 + ctx.rank * kFlagWords64;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 %s timeout rank=%u lane=%u epoch=%u status=0x%08x\n",
                         tag, ctx.rank, lane, p[0], p[1]);
            return -11;
        }
    }
    return 0;
}

int checkFlags64_512B(uint32_t base_words, const char* tag) {
    uint32_t* flags512 = static_cast<uint32_t*>(std::malloc(size_t(kFlagsWords512) * sizeof(uint32_t)));
    if (!flags512) return report("malloc flags512", -13);
    const void* src = static_cast<const uint32_t*>(ctx.windows[ctx.rank]) + base_words;
    const int rc = aclrtMemcpy(flags512, size_t(kFlagsWords512) * sizeof(uint32_t),
                               src, size_t(kFlagsWords512) * sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST);
    if (rc != 0) {
        std::free(flags512);
        return report("aclrtMemcpy flags512", rc);
    }
    for (uint32_t lane = 0; lane < kLanes64; ++lane) {
        const uint32_t* p = flags512 + lane * 2u * kGroup512 + ctx.rank * kFlagWords512;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 %s timeout rank=%u lane=%u epoch=%u status=0x%08x\n",
                         tag, ctx.rank, lane, p[0], p[1]);
            std::free(flags512);
            return -11;
        }
    }
    std::free(flags512);
    return 0;
}

int checkSelfSent(uint32_t base_words, const char* tag) {
    uint32_t self_tbl[kSelfWordsSent];
    const void* src = static_cast<const uint32_t*>(ctx.windows[ctx.rank]) + base_words;
    CHECK(aclrtMemcpy(self_tbl, sizeof(self_tbl), src, sizeof(self_tbl), ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kLanes64; ++lane) {
        const uint32_t* p = self_tbl + lane * 8u;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 %s timeout rank=%u lane=%u epoch=%u status=0x%08x\n",
                         tag, ctx.rank, lane, p[0], p[1]);
            return -11;
        }
    }
    return 0;
}

int checkStream() {
    CHECK(aclrtSynchronizeStream(ctx.stream));
    uint32_t flags[kFlags];
    CHECK(aclrtMemcpy(flags, sizeof(flags), ctx.windows[ctx.rank], sizeof(flags),
                      ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kBlocks; ++lane) {
        const uint32_t* p = flags + lane * 2 * kGroup + ctx.rank * kFlagWords;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 timeout rank=%u block=%u epoch=%u phase=%u missing=0x%02x\n",
                         ctx.rank, lane, p[0], (p[1] >> 8) & 3U, p[1] & 255U);
            return -10;
        }
    }
    if (ctx.has_all64) {
        const int rc_rs = checkSelfRs64();
        if (rc_rs != 0) return rc_rs;
        const int rc_ext = checkFlags64(kBaseWordsExt64, "ext64");
        if (rc_ext != 0) return rc_ext;
        const int rc_fast = checkFlags64(kBaseWordsFast64, "fast64");
        if (rc_fast != 0) return rc_fast;
    }
    if (ctx.has_push) {
        const int rc_pa = checkFlags64(kBaseWordsPushAttn, "push_attn");
        if (rc_pa != 0) return rc_pa;
        const int rc_pd = checkFlags64(kBaseWordsPushDraft, "push_draft");
        if (rc_pd != 0) return rc_pd;
    }
    if (ctx.has_push_bookend) {
        const int rc_pb = checkFlags64_512B(kBaseWordsPushBookend, "push_bookend");
        if (rc_pb != 0) return rc_pb;
    }
    if (ctx.has_w60a) {
        const int rc_f512 = checkFlags64_512B(kBaseWordsFast64W60a, "fast64_512b");
        if (rc_f512 != 0) return rc_f512;
        const int rc_sa = checkSelfSent(kBaseWordsSentAttn, "sent_attn");
        if (rc_sa != 0) return rc_sa;
        const int rc_sd = checkSelfSent(kBaseWordsSentDraft, "sent_draft");
        if (rc_sd != 0) return rc_sd;
    }
    if (ctx.has_sent_moe) {
        const int rc_sm = checkSelfSent(kBaseWordsSentMoe, "sent_moe");
        if (rc_sm != 0) return rc_sm;
    }
    if (ctx.has_sent_idx) {
        const int rc_si = checkSelfSent(kBaseWordsSentIdx, "sent_idx");
        if (rc_si != 0) return rc_si;
    }
    if (ctx.has_sent_draft_moe) {
        const int rc_sdm = checkSelfSent(kBaseWordsSentDraftMoe, "sent_draft_moe");
        if (rc_sdm != 0) return rc_sdm;
    }
    return 0;
}
} // namespace

extern "C" int v41_init(void* comm, int rank, int world, void* stream) {
    std::lock_guard<std::mutex> guard(lock);
    if (ctx.comm) return report("already initialized", -1);
    if (!comm || world != int(kWorld) || rank < 0 || rank >= world) return report("arguments", -2);
    Context next;
    next.comm = comm;
    next.stream = stream;
    uint32_t size = 0;
    CHECK(HcclGetRankId(next.comm, &next.rank));
    CHECK(HcclGetRankSize(next.comm, &size));
    if (next.rank != uint32_t(rank) || size != kWorld) return report("communicator ranks", -3);
    uint64_t bytes = 0;
    CHECK(HcclGetHcclBuffer(next.comm, &next.windows[rank], &bytes));
    if (!valid(next.windows[rank], bytes)) return report("local buffer", -4);
    next.min_window_bytes = bytes;
    CHECK(aclrtMemsetAsync(next.windows[rank], bytes, 0, kFlags * sizeof(uint32_t), stream));
    if (bytes >= kEndBytesAll64) {
        void* ext_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsExt64;
        CHECK(aclrtMemsetAsync(ext_flags, bytes - kBaseWordsExt64 * sizeof(uint32_t),
                               0, kZeroWordsExt64 * sizeof(uint32_t), stream));
        void* fast_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsFast64;
        CHECK(aclrtMemsetAsync(fast_flags, bytes - kBaseWordsFast64 * sizeof(uint32_t),
                               0, kFlagsWords64 * sizeof(uint32_t), stream));
        void* rs_b_flags = static_cast<uint32_t*>(next.windows[rank]) + kInboxBaseRsB;
        CHECK(aclrtMemsetAsync(rs_b_flags, bytes - kInboxBaseRsB * sizeof(uint32_t),
                               0, kFlagsWordsRsB * sizeof(uint32_t), stream));
    }
    if (bytes >= kEndBytesPushAll) {
        void* pa_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsPushAttn;
        CHECK(aclrtMemsetAsync(pa_flags, bytes - uint64_t(kBaseWordsPushAttn) * sizeof(uint32_t),
                               0, kFlagsWords64 * sizeof(uint32_t), stream));
        void* pd_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsPushDraft;
        CHECK(aclrtMemsetAsync(pd_flags, bytes - uint64_t(kBaseWordsPushDraft) * sizeof(uint32_t),
                               0, kFlagsWords64 * sizeof(uint32_t), stream));
    }
    if (bytes >= kEndBytesPushBookend) {
        void* pb_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsPushBookend;
        CHECK(aclrtMemsetAsync(pb_flags, bytes - uint64_t(kBaseWordsPushBookend) * sizeof(uint32_t),
                               0, uint64_t(kFlagsWords512 + 8192u) * sizeof(uint32_t), stream));
    }
    if (bytes >= kEndBytesW60a) {
        void* f512_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsFast64W60a;
        CHECK(aclrtMemsetAsync(f512_flags, bytes - uint64_t(kBaseWordsFast64W60a) * sizeof(uint32_t),
                               0, uint64_t(kFlagsWords512) * sizeof(uint32_t), stream));
        void* sa_self = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentAttn;
        CHECK(aclrtMemsetAsync(sa_self, bytes - uint64_t(kBaseWordsSentAttn) * sizeof(uint32_t),
                               0, uint64_t(kSelfWordsSent) * sizeof(uint32_t), stream));
        void* sa_pay = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentAttn + kSelfWordsSent;
        CHECK(aclrtMemsetAsync(sa_pay, bytes - uint64_t(kBaseWordsSentAttn + kSelfWordsSent) * sizeof(uint32_t),
                               0xFF, uint64_t(kPayloadWordsSentAttn) * sizeof(uint32_t), stream));
        void* sd_self = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentDraft;
        CHECK(aclrtMemsetAsync(sd_self, bytes - uint64_t(kBaseWordsSentDraft) * sizeof(uint32_t),
                               0, uint64_t(kSelfWordsSent) * sizeof(uint32_t), stream));
        void* sd_pay = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentDraft + kSelfWordsSent;
        CHECK(aclrtMemsetAsync(sd_pay, bytes - uint64_t(kBaseWordsSentDraft + kSelfWordsSent) * sizeof(uint32_t),
                               0xFF, uint64_t(kPayloadWordsSentDraft) * sizeof(uint32_t), stream));
    }
    if (bytes >= kEndBytesSentMoe) {
        void* sm_self = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentMoe;
        CHECK(aclrtMemsetAsync(sm_self, bytes - uint64_t(kBaseWordsSentMoe) * sizeof(uint32_t),
                               0, uint64_t(kSelfWordsSent) * sizeof(uint32_t), stream));
        void* sm_pay = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentMoe + kSelfWordsSent;
        CHECK(aclrtMemsetAsync(sm_pay, bytes - uint64_t(kBaseWordsSentMoe + kSelfWordsSent) * sizeof(uint32_t),
                               0xFF, uint64_t(kPayloadWordsSentMoe) * sizeof(uint32_t), stream));
    }
    if (bytes >= kEndBytesSentIdx) {
        void* si_self = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentIdx;
        CHECK(aclrtMemsetAsync(si_self, bytes - uint64_t(kBaseWordsSentIdx) * sizeof(uint32_t),
                               0, uint64_t(kSelfWordsSent) * sizeof(uint32_t), stream));
        void* si_pay = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentIdx + kSelfWordsSent;
        CHECK(aclrtMemsetAsync(si_pay, bytes - uint64_t(kBaseWordsSentIdx + kSelfWordsSent) * sizeof(uint32_t),
                               0xFF, uint64_t(kPayloadWordsSentIdx) * sizeof(uint32_t), stream));
    }
    if (bytes >= kEndBytesSentDraftMoe) {
        void* sdm_self = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentDraftMoe;
        CHECK(aclrtMemsetAsync(sdm_self, bytes - uint64_t(kBaseWordsSentDraftMoe) * sizeof(uint32_t),
                               0, uint64_t(kSelfWordsSent) * sizeof(uint32_t), stream));
        void* sdm_pay = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsSentDraftMoe + kSelfWordsSent;
        CHECK(aclrtMemsetAsync(sdm_pay, bytes - uint64_t(kBaseWordsSentDraftMoe + kSelfWordsSent) * sizeof(uint32_t),
                               0xFF, uint64_t(kPayloadWordsSentDraftMoe) * sizeof(uint32_t), stream));
    }
    CHECK(aclrtSynchronizeStream(stream));

    HcclChannelDesc desc[kWorld - 1]{};
    ChannelHandle channels[kWorld - 1]{};
    CHECK(HcclChannelDescInit(desc, kWorld - 1));
    uint32_t* layers = nullptr;
    uint32_t layerCount = 0;
    CHECK(HcclRankGraphGetLayers(next.comm, &layers, &layerCount));
    uint32_t j = 0;
    for (uint32_t peer = 0; peer < kWorld; ++peer) {
        if (peer == next.rank) continue;
        auto& d = desc[j];
        d.remoteRank = peer;
        bool linked = false;
        for (uint32_t l = 0; l < layerCount && !linked; ++l) {
            CommLink* links = nullptr;
            uint32_t n = 0;
            CHECK(HcclRankGraphGetLinks(next.comm, layers[l], rank, peer, &links, &n));
            for (uint32_t i = 0; i < n; ++i) {
                auto& link = links[i];
                if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) continue;
                d.channelProtocol = link.linkAttr.linkProtocol;
                d.localEndpoint = link.srcEndpointDesc;
                d.remoteEndpoint = link.dstEndpointDesc;
                linked = true;
                break;
            }
        }
        if (!linked) {
            std::fprintf(stderr, "v41 mega_tp8_tp8: no UB_MEM link from %d to %u\n", rank, peer);
            return -9;
        }
        ++j;
    }
    CHECK(HcclChannelAcquire(next.comm, CommEngine::COMM_ENGINE_AIV, desc, kWorld - 1, channels));
    for (uint32_t i = 0; i < kWorld - 1; ++i) {
        const uint32_t peer = desc[i].remoteRank;
        uint64_t n = 0;
        CHECK(HcclChannelGetHcclBuffer(next.comm, channels[i], &next.windows[peer], &n));
        if (!valid(next.windows[peer], n)) return report("remote buffer", -5);
        if (n < next.min_window_bytes) next.min_window_bytes = n;
    }
    next.has_all64 = (next.min_window_bytes >= kEndBytesAll64);
    next.has_push = (next.min_window_bytes >= kEndBytesPushAll);
    next.has_push_bookend = (next.min_window_bytes >= kEndBytesPushBookend);
    next.has_w60a = (next.min_window_bytes >= kEndBytesW60a);
    next.has_sent_moe = (next.min_window_bytes >= kEndBytesSentMoe);
    next.has_sent_idx = (next.min_window_bytes >= kEndBytesSentIdx);
    next.has_sent_draft_moe = (next.min_window_bytes >= kEndBytesSentDraftMoe);
    ctx = next;
    return 0;
}

static int dispatch_project_ffn(void** ptr, unsigned rows, unsigned rank,
                                float temp, float scale, float eps, float rms,
                                aclrtStream stream, int mode) {
    if (!ctx.comm) return report("not initialized", -6);
    if (rank != ctx.rank) return report("rank mismatch", -7);
    if (!ptr || !ptr[23]) return report("null out", -8);
    if (!ctx.has_all64) return report("HCCL window < 2.54 MiB for 64-lane mega_tp8_tp8", -12);
    const auto first = reinterpret_cast<uintptr_t>(ptr[23]);
    const auto base = reinterpret_cast<uintptr_t>(ctx.windows[ctx.rank]);
    if (first < base + kEndBytesAll64 && base < first + size_t(rows) * kRow * sizeof(float))
        return report("window alias", -8);
    ctx.stream = stream;
    if (mode == 2) {
        CHECK(mega_tp8_launch_comm_bf16(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 3) {
        CHECK(mega_tp8_launch_comm_bf16_mx8sh(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 4) {
        CHECK(mega_tp8_launch_comm_bf16_mx4direct(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 5) {
        CHECK(mega_tp8_launch_comm_fp32_mx4direct(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 6) {
        CHECK(mega_tp8_launch_comm_fp32_fp32fn_mx4direct(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else {
        return report("unsupported mode", -9);
    }
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int project_ffn_tp8_bf16(void** ptr, unsigned rows, unsigned rank,
                                    float temp, float scale, float eps, float rms,
                                    aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 2);
}

extern "C" int project_ffn_tp8_bf16_mx8sh(void** ptr, unsigned rows, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 3);
}

extern "C" int project_ffn_tp8_bf16_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                              float temp, float scale, float eps, float rms,
                                              aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 4);
}

extern "C" int project_ffn_tp8_fp32_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                              float temp, float scale, float eps, float rms,
                                              aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 5);
}

extern "C" int project_ffn_tp8_fp32_fp32fn_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                                     float temp, float scale, float eps, float rms,
                                                     aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 6);
}

extern "C" uint32_t v41_build_config() {
    return V41_BUILD_CONFIG_WORD;
}

extern "C" uint32_t v41_draft_build_config() {
    return V41_DRAFT_CONFIG_WORD;
}

extern "C" int v41_check() {
    std::lock_guard<std::mutex> guard(lock);
    return ctx.comm ? checkStream() : -6;
}

extern "C" int v41_windows(void** out_ptrs, uint32_t* out_rank) {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm || !out_ptrs) return -6;
    for (uint32_t i = 0; i < kWorld; ++i) out_ptrs[i] = ctx.windows[i];
    if (out_rank) *out_rank = ctx.rank;
    return 0;
}

extern "C" int v41_close() {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm) return 0;
    const int rc = checkStream();
    ctx = Context{};
    return report("stream synchronization", rc);
}
