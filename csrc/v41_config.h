#pragma once
// ============================================================================
// tpot41 Compile-Time Precision & Performance Switches (Single Source of Truth)
// ============================================================================
// Configure via:
//   1. CLI flags:  bash csrc/build.sh --backend acc-a5 --strict-exact
//                  bash csrc/build.sh --backend bisheng -DV41_TARGET_MX4_K=1
//   2. Env vars:   V41_STRICT_EXACT=1 bash csrc/build.sh --backend acc-a5
//                  V41_TARGET_MX4_K=3 V41_MOE_AR_WIRE=1 bash csrc/build.sh
//   3. Direct edit of default values below, then rebuild.
//
// Master preset:
//   V41_STRICT_EXACT=0 (default) -> Best-performance defaults for all switches.
//   V41_STRICT_EXACT=1           -> Locks all un-overridden switches to strict
//                                   bit-exact zero-loss values (0/5/0/0/0/0).
// ============================================================================

#ifndef V41_STRICT_EXACT
#define V41_STRICT_EXACT 0
#endif

// ----------------------------------------------------------------------------
// 1. V41_MOE_AR_WIRE: Target 40L MoE S8 AllReduce wire precision & transport
//    2 = OCP MXFP8 (32 KiB, 512B/lane) + 0xFFFF Sentinel Direct PUSH (default)
//    1 = BF16      (60 KiB, 960B/lane) + 0xFFFF Sentinel Direct PUSH
//    0 = FP32     (120 KiB) + PULL64 512B ld_dev/st_dev NOTALLOC_CLEAN (strict 0-ULP)
// ----------------------------------------------------------------------------
#ifndef V41_MOE_AR_WIRE
#if V41_STRICT_EXACT
#define V41_MOE_AR_WIRE 0
#else
#define V41_MOE_AR_WIRE 2
#endif
#endif

// ----------------------------------------------------------------------------
// 2. V41_TARGET_MX4_K: Target 40L Routed MoE A8W4 -> K-term MXFP4 decomposition
//    Supported values: 1 (native A4W4), 2 (single M=16 fractal), 3, 5 (lossless).
// ----------------------------------------------------------------------------
#ifndef V41_TARGET_MX4_K
#if V41_STRICT_EXACT
#define V41_TARGET_MX4_K 5u
#else
#define V41_TARGET_MX4_K 3u
#endif
#endif

// ----------------------------------------------------------------------------
// 3. V41_LM_HEAD_PREC: Target Full-Vocab LM Head weight & GEMM precision
//    1 = MXFP8 (85 MB/card, half HBM bandwidth, online quantized at load)
//    0 = BF16  (165 MB/card, exact original weights)
// ----------------------------------------------------------------------------
#ifndef V41_LM_HEAD_PREC
#if V41_STRICT_EXACT
#define V41_LM_HEAD_PREC 0
#else
#define V41_LM_HEAD_PREC 1
#endif
#endif

// ----------------------------------------------------------------------------
// 4. V41_KV_FP8: Target 40L KV Cache & Attention Cube precision
//    1 = Per-Token FP8 (544 B/tok self-contained [512B e4m3 | 4B f32 + 28B pad]
//        for rings & latent bank; 512 B/tok contiguous e4m3 + inline f32 scales
//        for cp/picked & kv_ring; native E4M3 x E4M3 Cube QK & PV; -47% KV HBM)
//    0 = BF16 (1024 B/tok rings & latent bank, BF16 Cube; strict 0-ULP)
// ----------------------------------------------------------------------------
#ifndef V41_KV_FP8
#if V41_STRICT_EXACT
#define V41_KV_FP8 0
#else
#define V41_KV_FP8 1
#endif
#endif

// Per-token KV/Bank layout widths in uint16_t (BF16) and byte units (all 32B-aligned):
//   V41_KV_FP8 == 0: kv/ring = 512 u16 (1024 B), keys = 128 u16 (256 B), bank slot = 640 u16 (1280 B)
//   V41_KV_FP8 == 1: kv/ring = 272 u16 ( 544 B), keys = 128 u16 (256 B), bank slot = 400 u16 ( 800 B)
#if V41_KV_FP8
#define V41_KV_ROW_BYTES   544u
#define V41_KV_ROW_U16     272u
#define V41_KV_BANK_BYTES  800u
#define V41_KV_BANK_U16    400u
#else
#define V41_KV_ROW_BYTES   1024u
#define V41_KV_ROW_U16     512u
#define V41_KV_BANK_BYTES  1280u
#define V41_KV_BANK_U16    640u
#endif

// ----------------------------------------------------------------------------
// 5. V41_CUT2B_WOB_OVERLAP: Attn WoB Wave-0 -> Linear Split-K MoE Gate+ShUp
//    1 = Overlap Gate K=0..4 & ShUp K=0..4 behind WoB Wave-1 AR using exact
//        unnormalized linear identity + post-multiply by inv_rms (default)
//    0 = Wait for full 5120-col Attn S8 AR + RMSNorm before Gate+ShUp (strict)
// ----------------------------------------------------------------------------
#ifndef V41_CUT2B_WOB_OVERLAP
#if V41_STRICT_EXACT
#define V41_CUT2B_WOB_OVERLAP 0
#else
#define V41_CUT2B_WOB_OVERLAP 1
#endif
#endif

// ----------------------------------------------------------------------------
// 6. V41_CUT2A1_W2_DUAL: Dual-Wave Column-Split MoE W2 (c_w0 -> AIV0 @ 50%,
//    c_w1 -> AIV1 @ 100%; auto-guarded to K >= 3 && V41_MOE_AR_WIRE >= 1)
//    0 = Default interleaved W2 (best 1-card compute; default & strict)
//    1 = Opt-in 0-ULP Dual-Wave Column-Split W2 for 8-card A/B benchmarking
// ----------------------------------------------------------------------------
#ifndef V41_CUT2A1_W2_DUAL
#define V41_CUT2A1_W2_DUAL 0
#endif

// ----------------------------------------------------------------------------
// 7. V41_DRAFT_MOE_AR_WIRE: Draft 3L MoE Stage-8 AllReduce wire precision & transport
//    2 = OCP MXFP8 (32 KiB, 512B/lane) + 0xFFFF Sentinel Direct PUSH (default)
//    1 = BF16      (51.2 KiB, 800B/lane) + 512B LD_DEV/ST_DEV PULL64
//    0 = FP32     (102.4 KiB) + PULL64 (strict 0-ULP)
// ----------------------------------------------------------------------------
#ifndef V41_DRAFT_MOE_AR_WIRE
#if V41_STRICT_EXACT
#define V41_DRAFT_MOE_AR_WIRE 0
#else
#define V41_DRAFT_MOE_AR_WIRE 2
#endif
#endif

// Bit-packed build config word for runtime Python <-> .so auto-alignment
// (returned by v41_build_config() in libmoe.so):
//   bits [0:3]   = V41_STRICT_EXACT      (0/1)
//   bits [4:7]   = V41_MOE_AR_WIRE       (0/1/2)
//   bits [8:11]  = V41_TARGET_MX4_K      (1/2/3/5)
//   bits [12:15] = V41_LM_HEAD_PREC      (0/1)
//   bits [16:19] = V41_KV_FP8            (0/1)
//   bits [20:23] = V41_CUT2B_WOB_OVERLAP (0/1)
//   bits [24:27] = V41_CUT2A1_W2_DUAL    (0/1)
//   bits [28:31] = V41_DRAFT_MOE_AR_WIRE (0/1/2)
#define V41_BUILD_CONFIG_WORD                                                  \
    ((uint32_t)(V41_STRICT_EXACT & 0xFu)            |                          \
     ((uint32_t)(V41_MOE_AR_WIRE & 0xFu)     << 4)  |                          \
     ((uint32_t)(V41_TARGET_MX4_K & 0xFu)    << 8)  |                          \
     ((uint32_t)(V41_LM_HEAD_PREC & 0xFu)    << 12) |                          \
     ((uint32_t)(V41_KV_FP8 & 0xFu)          << 16) |                          \
     ((uint32_t)(V41_CUT2B_WOB_OVERLAP & 0xFu) << 20) |                        \
     ((uint32_t)(V41_CUT2A1_W2_DUAL & 0xFu)  << 24) |                          \
     ((uint32_t)(V41_DRAFT_MOE_AR_WIRE & 0xFu) << 28))

// Draft-specific build config word (returned by v41_draft_build_config() in libmoe.so):
//   bits [4:7] = V41_DRAFT_MOE_AR_WIRE (0/1/2)
#define V41_DRAFT_CONFIG_WORD                                                  \
    (((uint32_t)(V41_DRAFT_MOE_AR_WIRE & 0xFu) << 4))
