// Host entry points project_draft_ffn_tp8[_bf16_mx4direct]_ext for native libdraft_ffn.so.
// Defaults to 2-Phase 1-Slot RS1_AG1; set V41_DRAFT_TP8_EXACT7=1 to fall back to Exact7 Wave 0/1.
#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace tpot_mte {
constexpr uint32_t kWorld = 8;
}

using namespace tpot_mte;

extern "C" int draft_tp8_launch_comm_mode(void** ptr, unsigned rows, unsigned rank,
                                          float temp, float scale, float eps, float rms,
                                          void** windows, unsigned use_exact7, aclrtStream stream);
extern "C" int draft_tp8_launch_comm_bf16_mx4direct(void** ptr, unsigned rows, unsigned rank,
                                                    float temp, float scale, float eps, float rms,
                                                    void** windows, aclrtStream stream);

namespace {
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
