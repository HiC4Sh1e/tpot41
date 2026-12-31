// Host HCCL UB_MEM window manager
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
#include <mutex>

using namespace tpot_mte;

extern "C" int v41_launch(void* data, uint32_t count, uint32_t rank, void** windows, void* stream);

namespace {
std::mutex g_lock;
struct Context {
    HcclComm comm = nullptr;
    uint32_t rank = 0;
    void* windows[kWorld] = {};
    void* stream = nullptr;
};
Context g_ctx;

int report(const char* op, int rc) {
    if (rc != 0) std::fprintf(stderr, "v41 ag_input %s failed, rc=%d\n", op, rc);
    return rc;
}
#define CHECK(call) do { const int rc = (call); if (rc != 0) return report(#call, rc); } while (0)

bool valid_window(void* base, uint64_t bytes) {
    return base && !(reinterpret_cast<uintptr_t>(base) & 31U) && bytes >= kBytes;
}

int check_stream() {
    CHECK(aclrtSynchronizeStream(g_ctx.stream));
    uint32_t flags[kFlags];
    CHECK(aclrtMemcpy(flags, sizeof(flags), g_ctx.windows[g_ctx.rank], sizeof(flags),
                      ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kBlocks; ++lane) {
        const uint32_t* p = flags + lane * 2 * kGroup + g_ctx.rank * kFlagWords;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 ag_input timeout rank=%u lane=%u epoch=%u missing=0x%02x\n",
                         g_ctx.rank, lane, p[0], p[1] & 255U);
            return -10;
        }
    }
    return 0;
}
} // namespace

extern "C" int v41_init(void* comm, int rank, int world, void* stream) {
    std::lock_guard<std::mutex> guard(g_lock);
    if (g_ctx.comm) return report("already initialized", -1);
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
    if (!valid_window(next.windows[rank], bytes)) return report("local buffer", -4);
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
        if (!linked) return report("no UB_MEM link", -9);
        ++j;
    }
    CHECK(HcclChannelAcquire(next.comm, CommEngine::COMM_ENGINE_AIV, desc, kWorld - 1, channels));
    for (uint32_t i = 0; i < kWorld - 1; ++i) {
        const uint32_t peer = desc[i].remoteRank;
        uint64_t n = 0;
        CHECK(HcclChannelGetHcclBuffer(next.comm, channels[i], &next.windows[peer], &n));
        if (!valid_window(next.windows[peer], n)) return report("remote buffer", -5);
    }
    g_ctx = next;
    return 0;
}

extern "C" int v41_run(void* fp32, size_t count, void* stream) {
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_ctx.comm) return report("not initialized", -6);
    if (!fp32 || (reinterpret_cast<uintptr_t>(fp32) & 31U) || !count ||
        count > kRow * kRows || count % kRow) return report("FP32 count or alignment", -7);
    g_ctx.stream = stream;
    CHECK(v41_launch(fp32, uint32_t(count), g_ctx.rank, g_ctx.windows, stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int v41_windows(void** out_ptrs, uint32_t* out_rank) {
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_ctx.comm || !out_ptrs) return -6;
    for (uint32_t i = 0; i < kWorld; ++i) out_ptrs[i] = g_ctx.windows[i];
    if (out_rank) *out_rank = g_ctx.rank;
    return 0;
}

extern "C" int v41_check() {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_ctx.comm ? check_stream() : -6;
}

extern "C" int v41_close() {
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_ctx.comm) return 0;
    const int rc = check_stream();
    g_ctx = Context{};
    return report("stream synchronization", rc);
}
