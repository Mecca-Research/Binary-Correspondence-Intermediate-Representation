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
    BCIR_ASM_CAP_F16C     = 2,
    BCIR_ASM_CAP_POPCNT   = 4
};

#define BCIR_ASM_F16C_BLK 64u

/* Normative Haswell-EP macro-assembly kernel registry IDs (append-only).
 * Maps every runtime-dispatched x86-64 kernel in bcir_asm_avx2.{h,c} to a
 * stable numeric ID, required CPUID capability bitmask, YMM register budget,
 * target L1d working-set ceiling, and ULP/parity contract. */
typedef enum bcir_asm_kernel_id {
    BCIR_ASM_KERN_SGEMM_6X16_KBLOCK     = 0,
    BCIR_ASM_KERN_SGEMM_6X16_FUSED      = 1,
    BCIR_ASM_KERN_SWIGLU_V2             = 2,
    BCIR_ASM_KERN_SWIGLU_FUSED_PROJ     = 3,
    BCIR_ASM_KERN_RMSNORM_FP64          = 4,
    BCIR_ASM_KERN_F16C_ADAMW            = 5,
    BCIR_ASM_KERN_FP32_GEMV_4ROW        = 6,
    BCIR_ASM_KERN_F16C_GEMV_4ROW        = 7,
    BCIR_ASM_KERN_GQA_HM_F16C_DECODE    = 8,
    BCIR_ASM_KERN_MLA_L1PIN_F16C_DECODE = 9,
    BCIR_ASM_KERN_MLA_L1PIN_Q8_DECODE   = 10,
    BCIR_ASM_KERN_MPK_KALMAN_STEP_F32   = 11,
    BCIR_ASM_KERN_HASHEVICT_POPCNT64    = 12,
    BCIR_ASM_KERN_COUNT                 = 13
} bcir_asm_kernel_id;

typedef struct bcir_asm_kernel_desc {
    bcir_asm_kernel_id id;
    const char *name;
    int req_caps;           /* bitmask of BCIR_ASM_CAP_* */
    uint8_t ymm_live;       /* live 256-bit YMM registers in hot loop (<=16) */
    uint8_t lsd_uops;       /* inner-loop uops vs Haswell 56-uop LSD (0=N/A) */
    uint16_t align_bytes;   /* cache/loop alignment contract (32 or 64) */
    uint32_t l1d_bytes;     /* target L1d working set per core (<=32768) */
    const char *contract;   /* parity / determinism contract string */
} bcir_asm_kernel_desc;

/* Look up immutable registry metadata for a Haswell-EP kernel ID (NULL if OOB). */
BCIR_DT_API const bcir_asm_kernel_desc *bcir_asm_avx2_kernel_desc(
    bcir_asm_kernel_id id);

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

/* ============================================================================
 * KV-Cache Hardware x Math Co-Design Kernels (BCIR_ASM_KERN_8 .. 12)
 * Zero heap allocations, runtime CPUID dispatch, 100% portable C11 fallbacks,
 * and 0-bit 1T==NT thread determinism via disjoint head/group partitioning.
 * ============================================================================ */

/* Head-major group-shared F16C online-softmax GQA B=1 decode (KERN_8).
 * Reads each FP16 K/V slot once across all (n_heads/n_kv_heads) query heads in
 * the group, eliminating GQA cache re-reads and token-major scatter-gather.
 * k_f16 / v_f16 layout: [n_kv_heads][max_ctx_stride][d_h] (head-major). */
BCIR_DT_API void bcir_asm_avx2_gqa_headmajor_f16c_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t n_kv_heads, size_t d_h,
    size_t ctx_len, size_t max_ctx_stride, float scale,
    const float *q_fp32, const uint16_t *k_f16, const uint16_t *v_f16,
    float *out_fp32);

/* Loop-inverted L1d-pinned absorbed MLA/MTLA F16C B=1 decode (KERN_9).
 * Pins each thread's absorbed query block q_abs[h][d_c] in 32 KiB L1d while
 * streaming shared latent rows ck_f16[t][d_c + d_r] once from L3/DRAM.
 * Writes latent-space outputs out_latent[n_heads][d_c] (caller applies W_uv). */
BCIR_DT_API void bcir_asm_avx2_mla_l1pin_f16c_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t d_c, size_t d_r,
    size_t n_slots, float scale, const float *q_abs_fp32,
    const float *q_rope_fp32, const uint16_t *ck_f16, float *out_latent_fp32);

/* Loop-inverted L1d-pinned absorbed MLA/MTLA Q8 affine-folded decode (KERN_10).
 * Uses RAPID Eq. 6 per-channel affine query folding (q_eff = q*s, bias = q.z)
 * so quantized u8 latents c_u8[n_slots][d_c] decode without per-slot dequant
 * scale/zero-point multiplies; k_rope stays FP16 in kr_f16[n_slots][d_r]. */
BCIR_DT_API void bcir_asm_avx2_mla_l1pin_q8_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t d_c, size_t d_r,
    size_t n_slots, float scale, const float *q_abs_fp32,
    const float *q_rope_fp32, const uint8_t *c_u8, const float *c_scale,
    const float *c_zp, const uint16_t *kr_f16, float *out_latent_fp32);

/* K2.1 AVX2+FMA fused Markov/Path-Integral/Kalman slot step (KERN_11).
 * Maintains belief/gain/variance in FP64 while vectorizing the S x d_h slot
 * mean update M[j] += K_j*(v - M[j]) and weighted readback y += r_j*M[j].
 * Requires 1 <= n_slots <= BCIR_ASM_MPK_MAX_SLOTS (zero-heap stack contract). */
#define BCIR_ASM_MPK_MAX_SLOTS 256u
BCIR_DT_API void bcir_asm_avx2_mpk_step_f32(
    size_t n_slots, size_t d_h, double q_noise, double r_obs, float inv_sqrt_dh,
    const float *q_vec, const float *k_vec, const float *v_vec,
    const float *u_anchors, float *slot_means_io, double *slot_var_io,
    float *out_vec);

/* 64-bit hardware POPCNT Hamming-similarity scorer for HASHEVICT L3 KV filtering (KERN_12).
 * Computes scores_out[t] = (uint8_t)(64u - popcnt64(q_sig ^ k_sigs[t])) for t in [0..n_slots). */
BCIR_DT_API void bcir_asm_avx2_hashevict_popcnt64(
    uint64_t q_sig, const uint64_t *k_sigs, size_t n_slots, uint8_t *scores_out);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ASM_AVX2_H */
