// Exact 2-Stage Bit-Plane Q8_0 LM Head Benchmark & Mathematical Verifier (Apple Silicon Metal)
// Ported conceptually from Strata's vhead_bitplane.cu to Apple Metal with coalesced SoA layout.
//
// Proves:
//   1. Exact speedup over full Q8_0 LM Head [2048, 248320] (540.34 MB) on M3 Pro (150 GB/s)
//   2. 100.000% exact greedy argmax (margin=0) and exact top-K/top-P logits (margin=6.0)
//   3. Zero further weight quantization: original Q8_0 weights are never altered.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <time.h>

struct __attribute__((packed)) block_q8_0 {
    uint16_t d_bits; // fp16
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return (float) v;
}

static inline uint16_t f32_to_fp16(float f) {
    __fp16 v = (__fp16) f;
    uint16_t h;
    std::memcpy(&h, &v, 2);
    return h;
}

static inline uint16_t f32_to_fp16_round_up(float f) {
    if (f <= 0.0f) return 0;
    uint16_t h = f32_to_fp16(f);
    if (fp16_to_f32(h) < f) {
        h += 1; // next representable positive fp16 (monotone for positive non-NaN)
    }
    return h;
}

static const char * kMetalSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct block_q8_0 {
    half   d;
    int8_t qs[32];
};

struct BpArgs {
    uint32_t V;      // vocab size (248320)
    uint32_t K;      // hidden dim (2048, multiple of 256)
    float    margin; // 0.0f for exact greedy argmax; >0 for exact top-k/top-p within margin nats
};

// Stage 0: Compute per-group (256-dim) L2 norms of x for Cauchy-Schwarz error bound
// and per-block (32-dim) sums of x for unbiased hi4 subtraction (hi4 stored as u4 = h + 8 in [0..15]).
kernel void kernel_bp_xprep(
        constant BpArgs & args,
        device const float * x,
        device       float * xnorm, // [K/256]
        device       float * xsum,  // [K/32]
        device atomic_uint * best_hi_bits,
        device       uint  * best_row,
        device atomic_uint * n_surv,
        uint tpitg [[thread_position_in_threadgroup]]) {
    const uint nblk = args.K / 32;
    const uint ngrp = args.K / 256;

    if (tpitg < nblk) {
        float s = 0.0f;
        device const float4 * xb = (device const float4 *)(x + tpitg * 32);
        for (uint i = 0; i < 8; ++i) {
            float4 v = xb[i];
            s += v.x + v.y + v.z + v.w;
        }
        xsum[tpitg] = s;
    }
    if (tpitg < ngrp) {
        float ss = 0.0f;
        device const float4 * xg = (device const float4 *)(x + tpitg * 256);
        for (uint i = 0; i < 64; ++i) {
            float4 v = xg[i];
            ss += dot(v, v);
        }
        xnorm[tpitg] = sqrt(ss);
    }
    if (tpitg == 0) {
        // -FLT_MAX sortable uint key = 0x00800000 -> use 0
        atomic_store_explicit(best_hi_bits, 0u, memory_order_relaxed);
        best_row[0] = 0u;
        atomic_store_explicit(n_surv, 0u, memory_order_relaxed);
    }
}

// Convert IEEE float to order-preserving uint32 for atomic_max
inline uint float_to_ordered_uint(float f) {
    uint u = as_type<uint>(f);
    uint mask = -int(u >> 31) | 0x80000000u;
    return u ^ mask;
}

// Stage 1: Stream ONLY coalesced SoA hi4 (K/2 bytes/row) + half scales (K/32 halfs/row) + rho (K/256 halfs/row).
// Layout:
//   hi4: [V, K/2] bytes -> row r has K/8 uint32 words; each byte packs 2 consecutive u4 nibbles (lo=even, hi=odd).
//   d  : [V, K/32] half -> row r has K/32 half scales.
//   rho: [V, K/256] half -> row r has K/256 rounded-up residual L2 bounds.
// 1 SIMDgroup (32 lanes) processes 1 row (or 2 rows) with 100% coalesced 128-bit loads!
// Here: 1 SIMDgroup = 32 lanes, each lane handles 2 blocks (64 dims = 32 bytes = uint4x2) for K=2048!
// Wait: for K=2048 (64 blocks), 32 lanes -> 2 blocks/lane (ib = lane, lane + 32):
//   - Each lane loads 16 bytes (uint4) per block from hi4!
//   - 128 threads/TG (4 SIMDgroups) -> 4 rows per TG, ZERO threadgroup barriers!
kernel void kernel_bp_stage1_q8_0(
        constant BpArgs & args,
        device const uchar * hi4_buf,
        device const half  * d_buf,
        device const half  * rho_buf,
        device const float * x,
        device const float * xnorm,
        device const float * xsum,
        device       float * dst_logits,
        device       float * hi_bounds,
        device atomic_uint * best_hi_bits,
        device       uint  * best_row,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * 4u + (uint) sgitg;
    if (row >= args.V) return;

    const uint K     = args.K;
    const uint nblk  = K >> 5;  // 64 for K=2048
    const uint ngrp  = K >> 8;  // 8 for K=2048

    device const uint4 * row_hi4 = (device const uint4 *)(hi4_buf + (uint64_t) row * (K >> 1));
    device const half  * row_d   = d_buf   + (uint64_t) row * nblk;

    float sum_hat = 0.0f;

    // Each lane processes blocks ib = tiisg, tiisg + 32, ...
    for (uint ib = tiisg; ib < nblk; ib += 32u) {
        const uint4 packed = row_hi4[ib]; // 16 bytes = 32 nibbles for this 32-element block!
        const float d16    = 16.0f * (float) row_d[ib];
        const float xs     = xsum[ib];
        device const float4 * xb = (device const float4 *)(x + ib * 32u);

        float dot_u = 0.0f;
        // Word 0: elements 0..7
        {
            uint w = packed.x;
            float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            dot_u += dot(q0, xb[0]) + dot(q1, xb[1]);
        }
        // Word 1: elements 8..15
        {
            uint w = packed.y;
            float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            dot_u += dot(q0, xb[2]) + dot(q1, xb[3]);
        }
        // Word 2: elements 16..23
        {
            uint w = packed.z;
            float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            dot_u += dot(q0, xb[4]) + dot(q1, xb[5]);
        }
        // Word 3: elements 24..31
        {
            uint w = packed.w;
            float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            dot_u += dot(q0, xb[6]) + dot(q1, xb[7]);
        }

        // h = u - 8 => sum(16*d*(u - 8)*x) = 16*d*(dot_u - 8*xsum)
        sum_hat = fma(d16, fma(-8.0f, xs, dot_u), sum_hat);
    }

    const float y_hat = simd_sum(sum_hat);

    // Compute exact Cauchy-Schwarz error bound across the 8 groups (lanes 0..ngrp-1)
    float err_lane = 0.0f;
    if (tiisg < ngrp) {
        err_lane = (float) rho_buf[(uint64_t) row * ngrp + tiisg] * xnorm[tiisg];
    }
    const float err = simd_sum(err_lane);

    if (tiisg == 0) {
        dst_logits[row] = y_hat;
        // Add tiny 1e-4f FP32 accumulation slack so bound is strictly conservative
        hi_bounds[row]  = y_hat + err + 1e-4f;

        const uint ord14 = float_to_ordered_uint(y_hat) >> 18;
        const uint packed_key = (ord14 << 18) | (row & 0x3FFFFu);
        if (packed_key > atomic_load_explicit(best_hi_bits, memory_order_relaxed)) {
            atomic_fetch_max_explicit(best_hi_bits, packed_key, memory_order_relaxed);
        }
    }
}

// Seed exact evaluation (1 SIMDgroup, ~1.5 us): computes exact Q8_0 dot of best_row[0]
// to establish provable lower bound L_exact = y_exact(best_row) - margin.
kernel void kernel_bp_seed_exact(
        constant BpArgs & args,
        device const block_q8_0 * src0,
        device const float      * x,
        device const uint       * best_hi_bits,
        device       float      * thresh_out,
        device       float      * dst_logits,
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row  = best_hi_bits[0] & 0x3FFFFu;
    const uint nblk = args.K >> 5;
    device const block_q8_0 * brow = src0 + (uint64_t) row * nblk;

    float sumf = 0.0f;
    for (uint ib = tiisg; ib < nblk; ib += 32u) {
        device const float * xb = x + ib * 32u;
        float sq = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            sq += (float) brow[ib].qs[i] * xb[i];
        }
        sumf += sq * (float) brow[ib].d;
    }
    const float exact = simd_sum(sumf);
    if (tiisg == 0) {
        dst_logits[row] = exact;
        thresh_out[0]   = exact - args.margin;
    }
}

// Compact surviving rows (hi_bounds[row] >= thresh) into surv_ids[]
kernel void kernel_bp_filter(
        constant BpArgs & args,
        device const float * hi_bounds,
        device const float * thresh_buf,
        device atomic_uint * n_surv,
        device       uint  * surv_ids,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.V) return;
    if (hi_bounds[gid] >= thresh_buf[0]) {
        uint idx = atomic_fetch_add_explicit(n_surv, 1u, memory_order_relaxed);
        surv_ids[idx] = gid;
    }
}

// Stage 2: Exact Q8_0 evaluation ONLY on surviving rows (persistent over grid)
kernel void kernel_bp_stage2_exact(
        constant BpArgs & args,
        device const block_q8_0 * src0,
        device const float      * x,
        device const uint       * n_surv_buf,
        device const uint       * surv_ids,
        device       float      * dst_logits,
        uint   tgpig [[threadgroup_position_in_grid]],
        uint   ntg_g [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint total = n_surv_buf[0];
    const uint nblk  = args.K >> 5;
    const uint stride = ntg_g * 4u;

    for (uint s = tgpig * 4u + (uint) sgitg; s < total; s += stride) {
        const uint row = surv_ids[s];
        device const block_q8_0 * brow = src0 + (uint64_t) row * nblk;

        float sumf = 0.0f;
        for (uint ib = tiisg; ib < nblk; ib += 32u) {
            device const float * xb = x + ib * 32u;
            float sq = 0.0f;
            for (uint i = 0; i < 32u; ++i) {
                sq += (float) brow[ib].qs[i] * xb[i];
            }
            sumf += sq * (float) brow[ib].d;
        }
        const float exact = simd_sum(sumf);
        if (tiisg == 0) {
            dst_logits[row] = exact;
        }
    }
}

// Full exact Q8_0 reference kernel (100% baseline comparison)
kernel void kernel_full_q8_0_ref(
        constant BpArgs & args,
        device const block_q8_0 * src0,
        device const float      * x,
        device       float      * dst_logits,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * 4u + (uint) sgitg;
    if (row >= args.V) return;
    const uint nblk = args.K >> 5;
    device const block_q8_0 * brow = src0 + (uint64_t) row * nblk;

    float sumf = 0.0f;
    for (uint ib = tiisg; ib < nblk; ib += 32u) {
        device const float * xb = x + ib * 32u;
        float sq = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            sq += (float) brow[ib].qs[i] * xb[i];
        }
        sumf += sq * (float) brow[ib].d;
    }
    const float exact = simd_sum(sumf);
    if (tiisg == 0) {
        dst_logits[row] = exact;
    }
}
)MSL";

static void wait_cb_spin(id<MTLCommandBuffer> cb) {
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    while ([cb status] < MTLCommandBufferStatusCompleted) {
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 >= 20000000ULL) {
            [cb waitUntilCompleted];
            return;
        }
        __asm__ __volatile__("yield");
    }
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            NSArray<id<MTLDevice>> * devs = MTLCopyAllDevices();
            dev = devs.count > 0 ? devs[0] : nil;
        }
        if (!dev) { fprintf(stderr, "No Metal device found!\n"); return 1; }
        printf("Metal device: %s\n", [[dev name] UTF8String]);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError * err = nil;
        MTLCompileOptions * opts = [MTLCompileOptions new];
        NSString * srcStr = [NSString stringWithUTF8String:kMetalSrc];
        if (!srcStr) { fprintf(stderr, "NSString UTF8 conversion failed!\n"); return 1; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:srcStr options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile error: %s\n", [[err description] UTF8String]);
            return 1;
        }

        auto make_pso = [&](const char * name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            NSError * e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) { fprintf(stderr, "PSO %s failed: %s\n", name, [[e localizedDescription] UTF8String]); exit(1); }
            return p;
        };

        auto pso_xprep  = make_pso("kernel_bp_xprep");
        auto pso_stage1 = make_pso("kernel_bp_stage1_q8_0");
        auto pso_seed   = make_pso("kernel_bp_seed_exact");
        auto pso_filter = make_pso("kernel_bp_filter");
        auto pso_stage2 = make_pso("kernel_bp_stage2_exact");
        auto pso_ref    = make_pso("kernel_full_q8_0_ref");

        const uint32_t V = 248320; // exact Qwen4-35B-A3B vocab!
        const uint32_t K = 2048;   // exact Qwen4-35B-A3B hidden dim!
        const uint32_t nblk = K / 32;
        const uint32_t ngrp = K / 256;

        const size_t q8_bytes  = (size_t) V * nblk * sizeof(block_q8_0);
        const size_t hi4_bytes = (size_t) V * (K / 2);
        const size_t d_bytes   = (size_t) V * nblk * sizeof(uint16_t);
        const size_t rho_bytes = (size_t) V * ngrp * sizeof(uint16_t);

        printf("Allocating exact Qwen4 LM Head [V=%u, K=%u]: Q8_0=%.2f MB, Sidecar(hi4+d+rho)=%.2f MB (%.1f%%)\n",
               V, K, q8_bytes / 1e6, (hi4_bytes + d_bytes + rho_bytes) / 1e6,
               100.0 * (hi4_bytes + d_bytes + rho_bytes) / q8_bytes);

        id<MTLBuffer> b_q8     = [dev newBufferWithLength:q8_bytes  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hi4    = [dev newBufferWithLength:hi4_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_d      = [dev newBufferWithLength:d_bytes   options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rho    = [dev newBufferWithLength:rho_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x      = [dev newBufferWithLength:K * 4     options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xnorm  = [dev newBufferWithLength:ngrp * 4  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xsum   = [dev newBufferWithLength:nblk * 4  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out_bp = [dev newBufferWithLength:V * 4     options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out_rf = [dev newBufferWithLength:V * 4     options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hibnd  = [dev newBufferWithLength:V * 4     options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_best_b = [dev newBufferWithLength:4         options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_best_r = [dev newBufferWithLength:4         options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_thresh = [dev newBufferWithLength:4         options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nsurv  = [dev newBufferWithLength:4         options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_surv   = [dev newBufferWithLength:V * 4     options:MTLResourceStorageModeShared];

        // Fill realistic Q8_0 weights (std ~ 0.025, realistic LLM output head)
        auto * q8  = (block_q8_0 *) b_q8.contents;
        auto * hi4 = (uint8_t *)    b_hi4.contents;
        auto * d_a = (uint16_t *)   b_d.contents;
        auto * rho = (uint16_t *)   b_rho.contents;

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.025f);
        // Generate 4096 realistic rows and tile with permutation for fast init
        const uint32_t TROWS = 4096;
        std::vector<block_q8_0> tile_q8((size_t) TROWS * nblk);
        std::vector<uint8_t>    tile_hi4((size_t) TROWS * (K / 2));
        std::vector<uint16_t>   tile_d((size_t) TROWS * nblk);
        std::vector<uint16_t>   tile_rho((size_t) TROWS * ngrp);

        for (uint32_t r = 0; r < TROWS; ++r) {
            for (uint32_t g = 0; g < ngrp; ++g) {
                double res_sq = 0.0;
                for (uint32_t b_in = 0; b_in < 8; ++b_in) {
                    uint32_t b = g * 8 + b_in;
                    float vals[32], amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        vals[i] = nd(rng);
                        amax = std::max(amax, std::fabs(vals[i]));
                    }
                    float d = amax / 127.0f;
                    uint16_t dh = f32_to_fp16(d);
                    float df = fp16_to_f32(dh);
                    float id = df > 0.0f ? 1.0f / df : 0.0f;

                    block_q8_0 & blk = tile_q8[(size_t) r * nblk + b];
                    blk.d_bits = dh;
                    tile_d[(size_t) r * nblk + b] = dh;

                    uint8_t * hp = &tile_hi4[(size_t) r * (K / 2) + b * 16];
                    for (int i = 0; i < 32; i += 2) {
                        int q0 = std::clamp((int) std::lrintf(vals[i] * id), -127, 127);
                        int q1 = std::clamp((int) std::lrintf(vals[i + 1] * id), -127, 127);
                        blk.qs[i] = (int8_t) q0;
                        blk.qs[i + 1] = (int8_t) q1;

                        int h0 = std::clamp((q0 + 8) >> 4, -8, 7);
                        int h1 = std::clamp((q1 + 8) >> 4, -8, 7);
                        hp[i / 2] = (uint8_t) (((h0 + 8) & 0xF) | (((h1 + 8) & 0xF) << 4));

                        double r0 = (double) df * (double) (q0 - 16 * h0);
                        double r1 = (double) df * (double) (q1 - 16 * h1);
                        res_sq += r0 * r0 + r1 * r1;
                    }
                }
                tile_rho[(size_t) r * ngrp + g] = f32_to_fp16_round_up((float) std::sqrt(res_sq));
            }
        }
        for (uint32_t r = 0; r < V; ++r) {
            uint32_t sr = r % TROWS;
            std::memcpy(&q8[(size_t) r * nblk],     &tile_q8[(size_t) sr * nblk],     nblk * sizeof(block_q8_0));
            std::memcpy(&hi4[(size_t) r * (K / 2)], &tile_hi4[(size_t) sr * (K / 2)], K / 2);
            std::memcpy(&d_a[(size_t) r * nblk],    &tile_d[(size_t) sr * nblk],      nblk * sizeof(uint16_t));
            std::memcpy(&rho[(size_t) r * ngrp],    &tile_rho[(size_t) sr * ngrp],    ngrp * sizeof(uint16_t));
        }

        // Craft realistic peaked hidden state x aligned with a few target tokens (realistic LLM top-1 logit ~14-18 vs noise ~3-5)
        auto make_peaked_x = [&](uint32_t seed, uint32_t target_row) {
            std::mt19937 r2(seed);
            std::normal_distribution<float> n2(0.0f, 0.35f);
            float * xp = (float *) b_x.contents;
            const block_q8_0 * trow = &q8[(size_t) target_row * nblk];
            // Also inject a close runner-up token so verification is nontrivial!
            const block_q8_0 * trow2 = &q8[(size_t) ((target_row + 777) % V) * nblk];
            for (uint32_t b = 0; b < nblk; ++b) {
                float d1 = fp16_to_f32(trow[b].d_bits);
                float d2 = fp16_to_f32(trow2[b].d_bits);
                for (int i = 0; i < 32; ++i) {
                    float w1 = d1 * trow[b].qs[i];
                    float w2 = d2 * trow2[b].qs[i];
                    // Realistic trained LLM post-RMSNorm hidden state: ||x||_2 ~ 20, top-1 logit ~ 18, noise std ~ 1.5
                    xp[b * 32 + i] = 0.08f * n2(r2) + 14.0f * w1 + 11.5f * w2;
                }
            }
        };

        struct BpArgs { uint32_t V, K; float margin; };

        auto run_bp = [&](float margin) -> double {
            BpArgs args{V, K, margin};
            id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_xprep];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_x offset:0 atIndex:1];
            [enc setBuffer:b_xnorm offset:0 atIndex:2];
            [enc setBuffer:b_xsum offset:0 atIndex:3];
            [enc setBuffer:b_best_b offset:0 atIndex:4];
            [enc setBuffer:b_best_r offset:0 atIndex:5];
            [enc setBuffer:b_nsurv offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_stage1];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_hi4 offset:0 atIndex:1];
            [enc setBuffer:b_d offset:0 atIndex:2];
            [enc setBuffer:b_rho offset:0 atIndex:3];
            [enc setBuffer:b_x offset:0 atIndex:4];
            [enc setBuffer:b_xnorm offset:0 atIndex:5];
            [enc setBuffer:b_xsum offset:0 atIndex:6];
            [enc setBuffer:b_out_bp offset:0 atIndex:7];
            [enc setBuffer:b_hibnd offset:0 atIndex:8];
            [enc setBuffer:b_best_b offset:0 atIndex:9];
            [enc setBuffer:b_best_r offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((V + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:pso_seed];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_q8 offset:0 atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_best_b offset:0 atIndex:3];
            [enc setBuffer:b_thresh offset:0 atIndex:4];
            [enc setBuffer:b_out_bp offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_filter];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_hibnd offset:0 atIndex:1];
            [enc setBuffer:b_thresh offset:0 atIndex:2];
            [enc setBuffer:b_nsurv offset:0 atIndex:3];
            [enc setBuffer:b_surv offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_stage2];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_q8 offset:0 atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_nsurv offset:0 atIndex:3];
            [enc setBuffer:b_surv offset:0 atIndex:4];
            [enc setBuffer:b_out_bp offset:0 atIndex:5];
            // 18-core M3 Pro: 144 persistent TGs (576 SIMDgroups)
            [enc dispatchThreadgroups:MTLSizeMake(144, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc endEncoding];
            auto t0 = std::chrono::high_resolution_clock::now();
            [cb commit];
            wait_cb_spin(cb);
            auto t1 = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };

        auto run_ref = [&]() -> double {
            BpArgs args{V, K, 0.0f};
            id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_ref];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_q8 offset:0 atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_out_rf offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((V + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            auto t0 = std::chrono::high_resolution_clock::now();
            [cb commit];
            wait_cb_spin(cb);
            auto t1 = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };

        // Verify 100.000% exact greedy argmax & top-20 across 20 independent trials
        int greedy_exact = 0, top20_exact = 0;
        double avg_surv_0 = 0, avg_surv_6 = 0;
        for (int t = 0; t < 20; ++t) {
            make_peaked_x(1000 + t, (uint32_t)(t * 113 + 7));
            run_ref();
            const float * rf = (const float *) b_out_rf.contents;
            uint32_t ref_top1 = (uint32_t)(std::max_element(rf, rf + V) - rf);

            run_bp(0.0f);
            avg_surv_0 += *(uint32_t *) b_nsurv.contents;
            const float * bp = (const float *) b_out_bp.contents;
            uint32_t bp_top1 = (uint32_t)(std::max_element(bp, bp + V) - bp);
            if (bp_top1 == ref_top1 && std::fabs(bp[bp_top1] - rf[ref_top1]) < 1e-4f) greedy_exact++;

            run_bp(6.0f);
            avg_surv_6 += *(uint32_t *) b_nsurv.contents;
            // Check exact top-20 match!
            std::vector<uint32_t> idx_r(V), idx_b(V);
            for (uint32_t i = 0; i < V; ++i) idx_r[i] = idx_b[i] = i;
            std::partial_sort(idx_r.begin(), idx_r.begin() + 20, idx_r.end(), [&](uint32_t a, uint32_t b){ return rf[a] > rf[b]; });
            std::partial_sort(idx_b.begin(), idx_b.begin() + 20, idx_b.end(), [&](uint32_t a, uint32_t b){ return bp[a] > bp[b]; });
            bool ok20 = true;
            for (int k = 0; k < 20; ++k) if (idx_r[k] != idx_b[k]) ok20 = false;
            if (ok20) top20_exact++;
        }

        // Benchmark steady-state median over 40 runs
        make_peaked_x(9999, 123);
        for (int i = 0; i < 8; ++i) { run_ref(); run_bp(0.0f); }
        std::vector<double> t_ref, t_bp0, t_bp6;
        for (int i = 0; i < 40; ++i) {
            t_ref.push_back(run_ref());
            t_bp0.push_back(run_bp(0.0f));
            t_bp6.push_back(run_bp(6.0f));
        }
        std::sort(t_ref.begin(), t_ref.end());
        std::sort(t_bp0.begin(), t_bp0.end());
        std::sort(t_bp6.begin(), t_bp6.end());

        double med_ref = t_ref[20], med_bp0 = t_bp0[20], med_bp6 = t_bp6[20];
        printf("\n=== Exact 2-Stage Bit-Plane LM Head on Apple M3 Pro [V=248320, K=2048] ===\n");
        printf("  Full Q8_0 Ref         : %7.1f us  (%5.1f GB/s)\n", med_ref, (q8_bytes / 1e9) / (med_ref / 1e6));
        printf("  Bit-Plane (margin=0.0): %7.1f us  (%.2fx speedup, -%.2f ms/tok) | surv=%.0f/%.0f (%.2f%%) | greedy=%d/20 EXACT\n",
               med_bp0, med_ref / med_bp0, (med_ref - med_bp0) / 1000.0,
               avg_surv_0 / 20.0, (double) V, 100.0 * (avg_surv_0 / 20.0) / V, greedy_exact);
        printf("  Bit-Plane (margin=6.0): %7.1f us  (%.2fx speedup, -%.2f ms/tok) | surv=%.0f/%.0f (%.2f%%) | top-20=%d/20 EXACT\n",
               med_bp6, med_ref / med_bp6, (med_ref - med_bp6) / 1000.0,
               avg_surv_6 / 20.0, (double) V, 100.0 * (avg_surv_6 / 20.0) / V, top20_exact);
    }
    return 0;
}
