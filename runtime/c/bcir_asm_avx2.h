/*===- bcir_asm_avx2.h - Haswell-EP AVX2+FMA+F16C Assembly Training Kernels ===
 * Hand-written x86-64 AVX2+FMA3+F16C inline-assembly kernels (BCIR ASM1 edge)
 * tuned for 2-core Haswell-EP Xeon (32 KiB L1d, 256 KiB L2, 45 MiB L3, 64B
 * cache lines) with runtime CPUID dispatch and 100% bit-exact portable C11
 * fallbacks on non-AVX2, aarch64, Windows, static analyzers, and bcir-cc.
 *
 * Contracts & Guarantees:
 *   - Pure ISO C11 interface, zero heap allocations (freestanding/caller-owned).
 *   - 0-ULP bit-exact parity with bcir_tensor_mm_kblock_pool (v3 KBLOCK) and
 *     bcir_tensor_mm_fused_pool (v2 FUSED) across NN, NT, TN, TT & ragged edges.
 *   - 0-ULP bit-exact parity with bcir_tensor_silu_v2_pool,
 *     bcir_tensor_silu_mul_v2_pool, and bcir_tensor_swiglu_backward_v2_pool.
 *   - Disjoint tile partitioning -> 0-ULP bit-identical across 1T..NT threads.
 *   - Ready-made bcir_tensor_provider adapters for bcir_decoder_train.c.
 *   - Haswell F16C block-scaled moment-compressed AdamW (64-elem FP32 scale,
 *     zero m2 underflow, ~48.4% optimizer RAM reduction) and F16C B=1 GEMV.
 *===------------------------------------------------------------------------===*/
#ifndef BCIR_ASM_AVX2_H
#define BCIR_ASM_AVX2_H

#include "bcir_tensor.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    BCIR_ASM_CAP_AVX2_FMA = 1,
    BCIR_ASM_CAP_F16C     = 2
};

#define BCIR_ASM_F16C_BLK 64u

/* Runtime CPU capability mask (0 on non-x86-64 or portable-only builds). */
BCIR_DT_API int bcir_asm_avx2_available(void);

/* 0-ULP bit-exact AVX2+FMA assembly GEMM under BCIR KBLOCK v3 contract.
 * Eliminates Haswell 4K L1d set-conflict aliasing via packed A/B micro-panels,
 * AVX2 8x8 register transposes for tb=1/ta=1, and a 4x K-unrolled 6x16 kernel. */
BCIR_DT_API void bcir_asm_avx2_mm_kblock_pool(bcir_tensor_pool *pool, int ta, int tb,
    size_t m, size_t n, size_t k, float alpha, const float *a, const float *b,
    float beta, float *c);

/* 0-ULP bit-exact AVX2+FMA assembly GEMM under BCIR FUSED v2 contract
 * (full-K ascending fmaf with Haswell-optimal KC=256 L1d panel blocking). */
BCIR_DT_API void bcir_asm_avx2_mm_fused_pool(bcir_tensor_pool *pool, int ta, int tb,
    size_t m, size_t n, size_t k, float alpha, const float *a, const float *b,
    float beta, float *c);

/* Shape-topology selector (BCIR ASM-1): returns BCIR_ASM_DISPATCH_ASM_KBLOCK
 * when packed Haswell-EP AVX2+FMA assembly beats or matches direct C KBLOCK,
 * and BCIR_ASM_DISPATCH_C_KBLOCK as a 0-ULP no-regret fallback on tiny or
 * compact small-square NN shapes where packing overhead exceeds L1/L2 reuse. */
typedef enum bcir_asm_dispatch_policy {
    BCIR_ASM_DISPATCH_C_KBLOCK   = 0,
    BCIR_ASM_DISPATCH_ASM_KBLOCK = 1
} bcir_asm_dispatch_policy;

typedef struct bcir_asm_shape_desc {
    int ta;
    int tb;
    size_t m;
    size_t n;
    size_t k;
    size_t threads;
} bcir_asm_shape_desc;

BCIR_DT_API bcir_asm_dispatch_policy bcir_asm_avx2_select_kblock(
    const bcir_asm_shape_desc *shape);

/* 0-ULP bit-exact shape-topology-aware KBLOCK v3 dispatcher (no-regret policy). */
BCIR_DT_API void bcir_asm_avx2_mm_select_pool(bcir_tensor_pool *pool, int ta,
    int tb, size_t m, size_t n, size_t k, float alpha, const float *a,
    const float *b, float beta, float *c);

/* Provider entry points matching bcir_tensor_mm_fn / bcir_tensor_silu_fn.
 * Pass a bcir_tensor_pool* (or NULL for serial) as ctx. */
BCIR_DT_API void bcir_asm_avx2_mm_kblock_cb(void *ctx, int ta, int tb, size_t m,
    size_t n, size_t k, float alpha, const float *a, const float *b, float beta,
    float *c);
BCIR_DT_API void bcir_asm_avx2_mm_select_cb(void *ctx, int ta, int tb, size_t m,
    size_t n, size_t k, float alpha, const float *a, const float *b, float beta,
    float *c);
BCIR_DT_API void bcir_asm_avx2_mm_fused_cb(void *ctx, int ta, int tb, size_t m,
    size_t n, size_t k, float alpha, const float *a, const float *b, float beta,
    float *c);
BCIR_DT_API void bcir_asm_avx2_silu_v2_cb(void *ctx, size_t n, const float *x,
    float *y);

/* Convenience builders for bcir_decoder_state.provider. */
BCIR_DT_API bcir_tensor_provider bcir_asm_avx2_provider_kblock(bcir_tensor_pool *pool);
BCIR_DT_API bcir_tensor_provider bcir_asm_avx2_provider_auto(bcir_tensor_pool *pool);
BCIR_DT_API bcir_tensor_provider bcir_asm_avx2_provider_fused(bcir_tensor_pool *pool);

/* 0-ULP bit-exact AVX2 assembly v2 SiLU, fused SwiGLU forward, and SwiGLU backward. */
BCIR_DT_API void bcir_asm_avx2_silu_v2_pool(bcir_tensor_pool *pool, size_t n,
    const float *x, float *y);
BCIR_DT_API void bcir_asm_avx2_swiglu_fwd_pool(bcir_tensor_pool *pool, size_t n,
    const float *gate, const float *up, float *y);
BCIR_DT_API void bcir_asm_avx2_swiglu_bwd_pool(bcir_tensor_pool *pool, size_t n,
    const float *gate, const float *up, const float *dy, float *dg, float *du);

/* Fused SwiGLU dual-projection forward (L1/L2 tile-resident X packing + gate/up
 * projections + immediate L1-hot silu(gate)*up epilogue).
 * w_gate and w_up have shape [ff, d] (row-major, tb=1); x has shape [rows, d].
 * Writes gate_out[rows, ff], up_out[rows, ff], hidden_out[rows, ff]. */
BCIR_DT_API void bcir_asm_avx2_fused_swiglu_proj_fwd_pool(bcir_tensor_pool *pool,
    size_t rows, size_t d, size_t ff, const float *x, const float *w_gate,
    const float *w_up, float *gate_out, float *up_out, float *hidden_out);

/* AVX2+FMA RMSNorm forward & backward with FP64 sum-of-squares accumulation (Rule P3). */
BCIR_DT_API void bcir_asm_avx2_rmsnorm_fwd_pool(bcir_tensor_pool *pool, size_t rows,
    size_t width, float eps, const float *x, const float *g, float *y);
BCIR_DT_API void bcir_asm_avx2_rmsnorm_bwd_pool(bcir_tensor_pool *pool, size_t rows,
    size_t width, float eps, const float *x, const float *g, const float *dy,
    float *dx, float *dg, float *inv, unsigned how);

/* Haswell F16C block-scaled moment-compressed decoupled AdamW (64 elements/block).
 * Avoids FP16 subnormal underflow on second moments m2 by maintaining one FP32
 * dynamic block scale per 64 elements while streaming moments in 16-bit via vcvtph2ps/ps2ph. */
BCIR_DT_API size_t bcir_asm_f16c_blocks(size_t n);
BCIR_DT_API void bcir_asm_avx2_f16c_adamw_pool(bcir_tensor_pool *pool, size_t n,
    float *w, const float *g, uint16_t *m1_q, float *m1_scale, uint16_t *m2_q,
    float *m2_scale, float lr, float beta1, float beta2, float inv_bc1,
    float inv_bc2, float eps, float wd, float grad_scale);

/* Matched-precision FP32 AVX2+FMA cache-line-aligned B=1 decode GEMV (y = W_fp32 * x).
 * Isolates pure 4-row-at-a-time assembly scheduling from FP16 storage compression. */
BCIR_DT_API void bcir_asm_avx2_fp32_gemv_pool(bcir_tensor_pool *pool,
    size_t out_rows, size_t in_cols, const float *w_fp32, const float *x,
    float *y);

/* Haswell F16C weight packing and cache-line-aligned B=1 decode GEMV (y = W_fp16 * x).
 * Partitions output rows in 64-byte-aligned chunks (16 floats) to prevent cross-core
 * MESI false sharing on 2-core Xeon. */
BCIR_DT_API void bcir_asm_avx2_f16c_pack_fp16(size_t n, const float *src,
    uint16_t *dst);
BCIR_DT_API void bcir_asm_avx2_f16c_gemv_pool(bcir_tensor_pool *pool,
    size_t out_rows, size_t in_cols, const uint16_t *w_fp16, const float *x,
    float *y);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ASM_AVX2_H */
