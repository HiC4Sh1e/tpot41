// Host HCCL window manager & project_draft_ffn_tp8[_ext] for native library.
// Defaults to 2-Phase 1-Slot RS1_AG1; set V41_DRAFT_TP8_EXACT7=1 to fall back to Exact7 Wave 0/1.
#include <stdint.h>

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
#include <mutex>

using namespace tpot_mte;

extern "C" int v41_launch(void* data, uint32_t count, uint32_t rank, void** windows, void* stream);
extern "C" int draft_tp8_launch_comm_mode(void** ptr, unsigned rows, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          void** windows, unsigned use_exact7, aclrtStream stream);
extern "C" int draft_tp8_launch_comm_bf16_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                                    float temp, float scale, float eps, float rms,
                                                    void** windows, aclrtStream stream);

namespace {
std::mutex lock;
struct Context {
    HcclComm comm = nullptr;
    uint32_t rank = 0;
    void* windows[kWorld] = {};
    void* stream = nullptr;
};
Context ctx;

unsigned exact7_mode() {
    static const unsigned val = []() -> unsigned {
        const char* env = std::getenv("V41_DRAFT_TP8_EXACT7");
        return (env && env[0] == '1') ? 1u : 0u;
    }();
    return val;
}

int report(const char* op, int rc) {
    if (rc != 0) std::fprintf(stderr, "v41 draft_tp8_v9 %s failed, rc=%d\n", op, rc);
    return rc;
}
#define CHECK(call) do { const int rc = (call); if (rc != 0) return report(#call, rc); } while (0)

bool valid(void* base, uint64_t bytes) {
    return base && !(reinterpret_cast<uintptr_t>(base) & 31U) && bytes >= kBytes;
}

int checkStream() {
    CHECK(aclrtSynchronizeStream(ctx.stream));
    uint32_t flags[kFlags];
    CHECK(aclrtMemcpy(flags, sizeof(flags), ctx.windows[ctx.rank], sizeof(flags),
                      ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kBlocks; ++lane) {
        const uint32_t* p = flags + lane * 2 * kGroup + ctx.rank * kFlagWords;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 draft_tp8_v9 timeout rank=%u block=%u epoch=%u phase=%u missing=0x%02x\n",
                         ctx.rank, lane, p[0], (p[1] >> 8) & 3U, p[1] & 255U);
            return -10;
        }
    }
    return 0;
}
}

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
    CHECK(aclrtMemsetAsync(next.windows[rank], bytes, 0, kFlags * sizeof(uint32_t), stream));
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
            std::fprintf(stderr, "v41 draft_tp8_v9: no UB_MEM link from %d to %u\n", rank, peer);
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
    }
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
    if (first < base + kBytes && base < first + count * sizeof(float)) return report("window alias", -8);
    ctx.stream = stream;
    CHECK(v41_launch(fp32, uint32_t(count), ctx.rank, ctx.windows, stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int project_draft_ffn_tp8(void** ptr, unsigned rows, unsigned rank,
                                     float temp, float scale, float eps, float rms,
                                     aclrtStream stream) {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm) return report("not initialized", -6);
    if (rank != ctx.rank) return report("rank mismatch", -7);
    if (!ptr || !ptr[23]) return report("null out", -8);
    const auto first = reinterpret_cast<uintptr_t>(ptr[23]);
    const auto base = reinterpret_cast<uintptr_t>(ctx.windows[ctx.rank]);
    if (first < base + kBytes && base < first + size_t(rows) * kRow * sizeof(float))
        return report("window alias", -8);
    ctx.stream = stream;
    CHECK(draft_tp8_launch_comm_mode(ptr, rows, rank, temp, scale, eps, rms, ctx.windows, exact7_mode(), stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int project_draft_ffn_tp8_ext(void** ptr, unsigned rows, unsigned rank,
                                         float temp, float scale, float eps, float rms,
                                         void** windows, aclrtStream stream) {
    if (!ptr || !ptr[23] || !windows || rank >= kWorld) return report("ext args", -8);
    CHECK(draft_tp8_launch_comm_mode(ptr, rows, rank, temp, scale, eps, rms, windows, exact7_mode(), stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int project_draft_ffn_tp8_bf16_mx4direct_ext(void** ptr, unsigned rows, unsigned rank,
                                                        float temp, float scale, float eps, float rms,
                                                        void** windows, aclrtStream stream) {
    if (!ptr || !ptr[23] || !windows || rank >= kWorld) return report("ext args", -8);
    CHECK(draft_tp8_launch_comm_bf16_mx4direct(ptr, rows, rank, temp, scale, eps, rms, windows, stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int v41_check() {
    std::lock_guard<std::mutex> guard(lock);
    return ctx.comm ? checkStream() : -6;
}

extern "C" int v41_close() {
    std::lock_guard<std::mutex> guard(lock);
    if (!ctx.comm) return 0;
    const int rc = checkStream();
    ctx = Context{};
    return report("stream synchronization", rc);
}
