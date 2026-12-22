#pragma once
// NPU-only tracing. Timestamps remain local until after the final reduction.
// The MX8 workspace ends at 494 KiB. Its last 8 KiB holds 64 x 16 timestamps.
#ifdef MEGAMLA_DEVICE_CLOCK
#define ML_CLOCK_INIT uint64_t ml_clock[16] = {}; ML_MARK(0)
#define ML_MARK(i) do { if ASC_IS_AIV { ml_clock[i] = asc_get_system_cycle(); } } while (0)
#define ML_CLOCK_PARAM , uint64_t* ml_clock = nullptr
#define ML_CLOCK_ARG , ml_clock
#define ML_MARK_IF(i) do { if (ml_clock) ml_clock[i] = asc_get_system_cycle(); } while (0)
#define ML_CLOCK_FLUSH() do { \
    if ASC_IS_AIV { \
        const unsigned id = block_idx * 2u + asc_get_sub_block_id(); \
        ML_MARK(9); \
        asc_sync_pipe(PIPE_ALL); \
        __ubuf__ uint64_t* buf = (__ubuf__ uint64_t*)asc_get_phy_buf_addr(0); \
        for (unsigned i = 0; i < 16; ++i) buf[i] = ml_clock[i]; \
        asc_sync_pipe(PIPE_ALL); \
        asc_copy_ub2gm_align(mx_ws + 504u * 1024u + id * 128u, (__ubuf__ uint8_t*)buf, 128u); \
        asc_sync_pipe(PIPE_ALL); \
    } \
} while (0)
#else
#define ML_CLOCK_INIT
#define ML_MARK(i)
#define ML_CLOCK_PARAM
#define ML_CLOCK_ARG
#define ML_MARK_IF(i)
#define ML_CLOCK_FLUSH()
#endif
