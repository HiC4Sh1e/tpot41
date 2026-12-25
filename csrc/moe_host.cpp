#include <stdint.h>
#include "megamla_layout.h"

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

// `tpot_mte_rs7_ag1` Phase-A + Self-State (`[384 KiB .. 2.131 MiB)`):
constexpr uint32_t kSelfBaseRs64 = 98304u;                      // 384 KiB
constexpr uint32_t kSelfWordsRs64 = kLanes64 * kFlagWords64;    // 512 words (2 KiB)
constexpr uint32_t kFlagsWordsRsA = 2u * 8u * kGroup64;         // 1,024 words (4 KiB)
constexpr uint32_t kZeroWordsRsA = kSelfWordsRs64 + kFlagsWordsRsA; // 1,536 words (6 KiB)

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
} // namespace

extern "C" int v41_launch(void* data, uint32_t count, uint32_t rank, void** windows, void* stream);
extern "C" int v41_launch_allgather_small(void* dst, const void* src, uint32_t count_f32,
                                          uint32_t rank, void** windows, void* stream);
extern "C" int mega_tp8_launch_comm(void** ptr, unsigned rows, unsigned rank,
                                    float temp, float scale, float eps, float rms,
                                    void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_exact(void** ptr, unsigned rows, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_bf16(void** ptr, unsigned rows, unsigned rank,
                                         float temp, float scale, float eps, float rms,
                                         void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_batch_bf16(void** ptr, unsigned batch, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_bf16_mx8sh(void** ptr, unsigned rows, unsigned rank,
                                               float temp, float scale, float eps, float rms,
                                               void** windows, aclrtStream stream);
extern "C" int mega_tp8_launch_comm_bf16_mx4direct(void** ptr, unsigned rows, unsigned rank,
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
    bool paired = false;
    int mode = 0; // 0 = fast64 FP32, 1 = exact64 RS7_AG1 7-slot BF16, 2 = fast64 BF16-wire
};
Context ctx;

int parseEnvMode() {
    const char* s = std::getenv("V41_MEGA_TP8_MODE");
    if (!s || !*s) return 0;
    if (std::strcmp(s, "exact") == 0 || std::strcmp(s, "1") == 0) return 1;
    if (std::strcmp(s, "bf16") == 0 || std::strcmp(s, "2") == 0) return 2;
    return 0;
}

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

int checkStream() {
    CHECK(aclrtSynchronizeStream(ctx.stream));
    if (ctx.paired) {
        uint32_t state[megamla::kLanes * 8];
        auto ptr = static_cast<uint8_t*>(ctx.windows[ctx.rank]) + megamla::kBase;
        CHECK(aclrtMemcpy(state, sizeof(state), ptr, sizeof(state), ACL_MEMCPY_DEVICE_TO_HOST));
        for (unsigned i = 0; i < megamla::kLanes; ++i)
            if (state[8*i+1]) return report("MegaMLA pair transfer", -12);
    }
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
        const int rc_fast = checkFlags64(kBaseWordsFast64, "fast64");
        if (rc_fast != 0) return rc_fast;
    }
    return 0;
}
} // namespace

extern "C" int v41_set_mega_mode(int mode) {
    std::lock_guard<std::mutex> guard(lock);
    if (mode < 0 || mode > 2) return -1;
    ctx.mode = mode;
    return 0;
}

extern "C" int v41_init(void* comm, int rank, int world, void* stream) {
    std::lock_guard<std::mutex> guard(lock);
    if (ctx.comm) return report("already initialized", -1);
    if (!comm || world != int(kWorld) || rank < 0 || rank >= world) return report("arguments", -2);
    Context next;
    next.comm = comm;
    next.stream = stream;
    next.mode = parseEnvMode();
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
        void* rs_a_flags = static_cast<uint32_t*>(next.windows[rank]) + kSelfBaseRs64;
        CHECK(aclrtMemsetAsync(rs_a_flags, bytes - kSelfBaseRs64 * sizeof(uint32_t),
                               0, kZeroWordsRsA * sizeof(uint32_t), stream));
        void* fast_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsFast64;
        CHECK(aclrtMemsetAsync(fast_flags, bytes - kBaseWordsFast64 * sizeof(uint32_t),
                               0, kFlagsWords64 * sizeof(uint32_t), stream));
        void* rs_b_flags = static_cast<uint32_t*>(next.windows[rank]) + kInboxBaseRsB;
        CHECK(aclrtMemsetAsync(rs_b_flags, bytes - kInboxBaseRsB * sizeof(uint32_t),
                               0, kFlagsWordsRsB * sizeof(uint32_t), stream));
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
    ctx = next;
    return 0;
}

extern "C" int v41_run(void* fp32, size_t count, void* stream) {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm) return report("not initialized", -6);
    if (!fp32 || (reinterpret_cast<uintptr_t>(fp32) & 31U) || !count ||
        count > kRow * kRows || count % kRow) return report("FP32 count or alignment", -7);
    const auto first = reinterpret_cast<uintptr_t>(fp32);
    const auto base = reinterpret_cast<uintptr_t>(ctx.windows[ctx.rank]);
    const uint64_t guard_bytes = ctx.has_all64 ? kEndBytesAll64 : uint64_t(kBytes);
    if (first < base + guard_bytes && base < first + count * sizeof(float)) return report("window alias", -8);
    ctx.stream = stream;
    CHECK(v41_launch(fp32, uint32_t(count), ctx.rank, ctx.windows, stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

static int dispatch_project_ffn(void** ptr, unsigned rows, unsigned rank,
                                float temp, float scale, float eps, float rms,
                                aclrtStream stream, int mode, unsigned batch = 1u) {
    if (!ctx.comm) return report("not initialized", -6);
    if (rank != ctx.rank) return report("rank mismatch", -7);
    if (!ptr || !ptr[23]) return report("null out", -8);
    if (!ctx.has_all64) return report("HCCL window < 2.54 MiB for 64-lane mega_tp8_tp8", -12);
    const auto first = reinterpret_cast<uintptr_t>(ptr[23]);
    const auto base = reinterpret_cast<uintptr_t>(ctx.windows[ctx.rank]);
    if (first < base + kEndBytesAll64 && base < first + size_t(rows) * batch * kRow * sizeof(float))
        return report("window alias", -8);
    ctx.stream = stream;
    if (batch > 1u) {
        CHECK(mega_tp8_launch_batch_bf16(ptr, batch, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 1) {
        CHECK(mega_tp8_launch_comm_exact(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 2) {
        CHECK(mega_tp8_launch_comm_bf16(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 3) {
        CHECK(mega_tp8_launch_comm_bf16_mx8sh(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else if (mode == 4) {
        CHECK(mega_tp8_launch_comm_bf16_mx4direct(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    } else {
        CHECK(mega_tp8_launch_comm(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, stream));
    }
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int project_ffn_tp8(void** ptr, unsigned rows, unsigned rank,
                               float temp, float scale, float eps, float rms,
                               aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, ctx.mode);
}

extern "C" int project_ffn_tp8_exact(void** ptr, unsigned rows, unsigned rank,
                                     float temp, float scale, float eps, float rms,
                                     aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 1);
}

extern "C" int project_ffn_tp8_bf16(void** ptr, unsigned rows, unsigned rank,
                                    float temp, float scale, float eps, float rms,
                                    aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, rows, rank, temp, scale, eps, rms, stream, 2);
}

extern "C" int project_ffn_tp8_batch_bf16(void** ptr, unsigned batch, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          aclrtStream stream) {
    if (batch != 2u && batch != 4u && batch != 8u) return report("invalid target batch", -7);
    std::lock_guard<std::mutex> guard(lock);
    return dispatch_project_ffn(ptr, 6u, rank, temp, scale, eps, rms, stream, 2, batch);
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

extern "C" int v41_check() {
    std::lock_guard<std::mutex> guard(lock);
    return ctx.comm ? checkStream() : -6;
}

extern "C" int v41_pair_init() {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm || ctx.min_window_bytes < megamla::kBase + megamla::kBytes) return -12;
    if (!ctx.paired) {
        auto ptr = static_cast<uint8_t*>(ctx.windows[ctx.rank]) + megamla::kBase;
        CHECK(aclrtMemsetAsync(ptr, megamla::kBytes, 0, megamla::kBytes, ctx.stream));
        CHECK(aclrtSynchronizeStream(ctx.stream));
        ctx.paired = true;
    }
    return 0;
}

extern "C" int v41_windows(void** out_ptrs, uint32_t* out_rank) {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm || !out_ptrs) return -6;
    for (uint32_t i = 0; i < kWorld; ++i) out_ptrs[i] = ctx.windows[i];
    if (out_rank) *out_rank = ctx.rank;
    return 0;
}

extern "C" int v41_allgather_small(void* dst, const void* src, uint32_t count_f32, void* stream) {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm) return report("not initialized", -6);
    if (!dst || !src || !count_f32 || count_f32 > 64u) return report("allgather_small args", -7);
    if ((reinterpret_cast<uintptr_t>(dst) & 31U) || (reinterpret_cast<uintptr_t>(src) & 31U))
        return report("allgather_small align", -7);
    ctx.stream = stream;
    CHECK(v41_launch_allgather_small(dst, src, count_f32, ctx.rank, ctx.windows, stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int v41_close() {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm) return 0;
    const int rc = checkStream();
    ctx = Context{};
    return report("stream synchronization", rc);
}
