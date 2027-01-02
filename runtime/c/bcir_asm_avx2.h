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
#define BCIR_ASM_Q8_BLK   32u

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
    BCIR_ASM_KERN_CE_LOSS_F32_FP64      = 13,
    BCIR_ASM_KERN_MPK_SCAN_FP64_AVX2    = 14,
    BCIR_ASM_KERN_WEDGE_GLOBAL_AVX2     = 15,
    BCIR_ASM_KERN_FLASH_GQA_AVX2        = 16,
    BCIR_ASM_KERN_Q15_TOPK_AVX2         = 17,
    BCIR_ASM_KERN_GQA_HM_FP32_DECODE    = 18,
    BCIR_ASM_KERN_Q8_GEMV_4ROW          = 19,
    BCIR_ASM_KERN_GEMM_PREPACK_EPILOGUE = 20,
    BCIR_ASM_KERN_GQA_HM_Q8_DECODE      = 21,
    BCIR_ASM_KERN_LMH_CE_STRIP          = 22,
    BCIR_ASM_KERN_COUNT                 = 23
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

/* Head-major group-shared Bc=16 blocked AVX2+FMA FP32 online-softmax GQA B=1 decode (KERN_18).
 * Reads each FP32 K/V slot once across all (n_heads/n_kv_heads) query heads in the group,
 * vectorizes online-softmax exp via bcir_exp256_neg (subnormal-flushed at -60.0f), and
 * rescales accumulators at most once per 16 tokens. Disjoint KV-group pool tasks -> 0-bit 1T==NT. */
BCIR_DT_API void bcir_asm_avx2_gqa_headmajor_fp32_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t n_kv_heads, size_t d_h,
    size_t ctx_len, size_t max_ctx_stride, float scale,
    const float *q_fp32, const float *k_fp32, const float *v_fp32,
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

/* ============================================================================
 * Advanced Mixer, Training Loss, Attention & SLM Q15 Kernels (KERN_13 .. 17)
 * Zero heap allocations, runtime CPUID dispatch, 100% portable C11 fallbacks,
 * and 0-bit 1T==NT thread determinism via disjoint row/task partitioning.
 * ============================================================================ */

/* Single-pass AVX2+FMA softmax cross-entropy loss & gradient (KERN_13).
 * Computes FP32 exp256(logit - max) once into d_logits_out (when non-NULL),
 * accumulates row normalizers in FP64 (Rule P3), writes (p - onehot) / n_rows
 * to d_logits_out, and returns deterministic mean FP64 cross-entropy loss.
 * row_losses_scratch (n_rows doubles) enables parallel 0-bit 1T==NT reduction;
 * if NULL, runs serially with identical deterministic row-order summation. */
BCIR_DT_API double bcir_asm_avx2_ce_loss_pool(
    bcir_tensor_pool *pool, size_t n_rows, size_t vocab,
    const float *logits, const uint32_t *targets,
    float *d_logits_out, double *row_losses_scratch);

/* Full-Markov MPK Kalman-slot forward & analytical backward in FP64 AVX2 (KERN_14).
 * Matches BCIR_MIXER_MPK (ABI 8) & PyTorch FP64 mpk_scan term-for-term.
 * Shapes: q,k,v,y,dy,dq,dk,dv [B*T, H*dh]; rpre,drpre [B*T, H];
 *         trans,dtrans [H, S*S]; u,du [H, S*dh]; qn,p0,br,dqn,dp0,dbr [H].
 * Requires 1 <= S <= 64, 1 <= dh <= 128. Caller supplies zero-heap scratch
 * sized by bcir_asm_avx2_mpk_scan_ws_doubles(). */
BCIR_DT_API size_t bcir_asm_avx2_mpk_scan_ws_doubles(
    size_t B, size_t T, size_t H, size_t S, size_t dh);
BCIR_DT_API void bcir_asm_avx2_mpk_scan_fwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t S, size_t dh,
    const float *q, const float *k, const float *v, const float *rpre,
    const float *trans, const float *u, const float *qn, const float *p0,
    const float *br, float *y_out, double *ws_doubles);
BCIR_DT_API void bcir_asm_avx2_mpk_scan_bwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t S, size_t dh,
    const float *q, const float *k, const float *v, const float *rpre,
    const float *trans, const float *u, const float *qn, const float *p0,
    const float *br, const float *dy,
    float *dq, float *dk, float *dv, float *drpre,
    float *dtrans, float *du, float *dqn, float *dp0, float *dbr,
    double *ws_doubles);

/* Global Query-Aware Plucker Wedge head (BCIR_MIXER_WEDGE = 7) fwd & bwd (KERN_15).
 * z, dz, c_out, dc: [B*T, R]; p_out, dp: [B*T, R*(R-1)/2]; v_cache: [B*T, R].
 * Exact FP64 prefix sum v_t = sum_{j<t} z_j / sqrt(t) and norms; 1 <= R <= 64. */
BCIR_DT_API void bcir_asm_avx2_wedge_fwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t R,
    const float *z, float *v_cache_out, float *p_out, float *c_out);
BCIR_DT_API void bcir_asm_avx2_wedge_bwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t R,
    const float *z, const float *v_cache, const float *p_fwd,
    const float *dp, const float *dc, float *dz_out);

/* L1d-tiled Flash/Online-Softmax causal GQA forward & backward (KERN_16).
 * Layouts: q, o, do_in, dq [B, T, H, dh]; k, v, dk, dv [B, T, HKV, dh];
 *          lse [B, H, T] (FP32 logsumexp). Zero O(T^2) memory; 0-bit 1T==NT.
 * Requires H % HKV == 0, 1 <= dh <= 128. */
BCIR_DT_API void bcir_asm_avx2_flash_gqa_fwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t HKV, size_t dh,
    float scale, const float *q, const float *k, const float *v,
    float *o_out, float *lse_out);
BCIR_DT_API void bcir_asm_avx2_flash_gqa_bwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t HKV, size_t dh,
    float scale, const float *q, const float *k, const float *v,
    const float *o_fwd, const float *lse_fwd, const float *do_in,
    float *dq_out, float *dk_out, float *dv_out);

/* Exact widening-integer AVX2 pre-masked Q15 squared-L2 top-k (KERN_17).
 * 0-bit identical to the scalar Q15 squared-L2 reference across all int16_t inputs [-32768, 32767],
 * pre-mask eligible[i] in {0,1}, and deterministic (squared_distance, index) ties. */
typedef struct bcir_asm_q15_match {
    uint32_t index;
    uint64_t squared_distance;
} bcir_asm_q15_match;

BCIR_DT_API int bcir_asm_avx2_q15_topk(
    const int16_t *query, const int16_t *patterns,
    const uint8_t *eligible, size_t pattern_count,
    size_t dimension, size_t top_k,
    bcir_asm_q15_match *matches, size_t match_capacity,
    size_t *match_count);

/* ============================================================================
 * Haswell-EP v3 L3/THP, Q8_0 Decode GEMV (KERN_19), Fused Decode Epilogues,
 * and Pre-Packed/Epilogue Training GEMMs (KERN_20)
 * ============================================================================ */

/* Advise Linux kernel to back a caller-owned arena (>=2 MiB) with 2 MiB
 * Transparent Huge Pages (MADV_HUGEPAGE) to engage Haswell's 32-entry 2 MiB
 * L1 DTLB (64 MiB zero-page-walk reach). Zero heap; returns 0 on success, -1 else. */
BCIR_DT_API int bcir_asm_thp_advise(void *ptr, size_t bytes);
/* Advise Linux kernel NOT to compact a cold streaming arena into 2 MiB THP
 * (MADV_NOHUGEPAGE), confining hugepages strictly to <= 64 MiB hot rings. */
BCIR_DT_API int bcir_asm_thp_nohuge(void *ptr, size_t bytes);

/* Symmetric block-32 Q8_0 weight packing & AVX2 vpmaddubsw+vpmaddwd GEMV (KERN_19).
 * Weights quantized into int8 [-127, 127] (zero vpmaddubsw saturation) with one FP32
 * scale per 32-element block; tail columns zero-padded to a 32-byte boundary. */
BCIR_DT_API size_t bcir_asm_q8_blocks_per_row(size_t in_cols);
BCIR_DT_API void bcir_asm_avx2_q8_pack_weights(size_t out_rows, size_t in_cols,
    const float *w_fp32, int8_t *w_q8, float *w_scales);
BCIR_DT_API void bcir_asm_avx2_q8_gemv_pool(bcir_tensor_pool *pool,
    size_t out_rows, size_t in_cols, const int8_t *w_q8, const float *w_scales,
    const float *x_fp32, float *y_fp32);
BCIR_DT_API void bcir_asm_avx2_q8_gemv_add_pool(bcir_tensor_pool *pool,
    size_t out_rows, size_t in_cols, const int8_t *w_q8, const float *w_scales,
    const float *x_fp32, float *y_io);

/* Residual-accumulating decode GEMVs (y[r] += dot(W[r], x)) & fused SwiGLU
 * decode GEMVs (h[r] = silu(dot(W_gate[r], x)) * dot(W_up[r], x)). */
BCIR_DT_API void bcir_asm_avx2_fp32_gemv_add_pool(bcir_tensor_pool *pool,
    size_t out_rows, size_t in_cols, const float *w_fp32, const float *x,
    float *y_io);
BCIR_DT_API void bcir_asm_avx2_f16c_gemv_add_pool(bcir_tensor_pool *pool,
    size_t out_rows, size_t in_cols, const uint16_t *w_fp16, const float *x,
    float *y_io);
BCIR_DT_API void bcir_asm_avx2_fp32_swiglu_gemv_pool(bcir_tensor_pool *pool,
    size_t ff_rows, size_t d_cols, const float *w_gate, const float *w_up,
    const float *x, float *h_out);
BCIR_DT_API void bcir_asm_avx2_f16c_swiglu_gemv_pool(bcir_tensor_pool *pool,
    size_t ff_rows, size_t d_cols, const uint16_t *w_gate16, const uint16_t *w_up16,
    const float *x, float *h_out);
BCIR_DT_API void bcir_asm_avx2_q8_swiglu_gemv_pool(bcir_tensor_pool *pool,
    size_t ff_rows, size_t d_cols,
    const int8_t *wg_q8, const float *wg_sc,
    const int8_t *wu_q8, const float *wu_sc,
    const float *x_fp32, float *h_out);

/* Pre-packed KBLOCK v3 B-panel cache & epilogue-fused training GEMMs (KERN_20).
 * Eliminates repeated O(M/MC) per-tile B transposes/packs across forward/backward,
 * fuses residual addition (C = residual + alpha*(A@B)), fuses single-pack QKV/SwiGLU
 * projections, and accumulates deterministic FP64 ||dW||_2^2 inside dW writeback.
 * 0-ULP bit-exact to bcir_tensor_mm_kblock_pool; 0-bit 1T==NT deterministic. */
BCIR_DT_API size_t bcir_asm_avx2_pack_b_kblock_floats(size_t n, size_t k);
BCIR_DT_API void bcir_asm_avx2_pack_b_kblock_pool(bcir_tensor_pool *pool,
    int tb, size_t n, size_t k, const float *b, float *b_packed_out);
BCIR_DT_API void bcir_asm_avx2_mm_kblock_prepacked_pool(bcir_tensor_pool *pool,
    int ta, size_t m, size_t n, size_t k, float alpha, const float *a,
    const float *b_packed, float beta, float *c);
BCIR_DT_API void bcir_asm_avx2_mm_kblock_prepacked_res_add_pool(
    bcir_tensor_pool *pool, int ta, size_t m, size_t n, size_t k,
    float alpha, const float *a, const float *b_packed,
    const float *residual, float *c);
BCIR_DT_API void bcir_asm_avx2_fused_swiglu_proj_prepacked_fwd_pool(
    bcir_tensor_pool *pool, size_t rows, size_t d, size_t ff,
    const float *x, const float *wg_packed, const float *wu_packed,
    float *gate_out, float *up_out, float *hidden_out);
BCIR_DT_API void bcir_asm_avx2_qkv_prepacked_fwd_pool(
    bcir_tensor_pool *pool, size_t rows, size_t d,
    size_t n_q, size_t n_k, size_t n_v,
    const float *x, const float *wq_packed, const float *wk_packed,
    const float *wv_packed, float *q_out, float *k_out, float *v_out);
BCIR_DT_API void bcir_asm_avx2_mm_kblock_dw_gnorm_pool(
    bcir_tensor_pool *pool, int ta, int tb, size_t m, size_t n, size_t k,
    float alpha, const float *a, const float *b, float beta, float *c,
    double *sq_norm_out);

/* ============================================================================
 * Haswell-EP v4: Tropical (max,+) Exact Pruning, Scaled/In-Place CE,
 * Q8_0 KV-Cache Decode (KERN_21), and NDT-MEM Strip LMH+CE (KERN_22)
 * ============================================================================ */

/* Scaled / in-place fused Softmax Cross-Entropy (KERN_13 v4).
 * Identical to bcir_asm_avx2_ce_loss_pool() except d_logits_out MAY alias
 * logits (in-place overwrite for L3-pinned strip execution) and gradients are
 * normalized by global_n_valid (when > 0; else local valid count). Returns the
 * unnormalized sum of valid row losses so callers can sum strips bit-identically. */
BCIR_DT_API double bcir_asm_avx2_ce_loss_sum_scaled_pool(
    bcir_tensor_pool *pool, size_t n_rows, size_t vocab,
    const float *logits, const uint32_t *targets, size_t global_n_valid,
    float *d_logits_out, double *row_losses_scratch);

/* Read (and optionally reset) exact Tropical (max,+) 6x16 block-pruning
 * telemetry counters recorded by KERN_16 v4 Flash GQA forward & backward. */
BCIR_DT_API void bcir_asm_avx2_flash_gqa_prune_stats(
    uint64_t *fwd_total_out, uint64_t *fwd_pruned_out,
    uint64_t *bwd_total_out, uint64_t *bwd_pruned_out,
    int reset);

/* Head-major block-32 symmetric Q8_0 KV-cache pack & GQA decode (KERN_21).
 * Half the footprint of F16C KV with zero vcvtph2ps Port-5 stalls: Q*K runs via
 * AVX2 vpmaddubsw+vpmaddwd and P*V widens int8 via Port-1 vpmovsxbd+vcvtdq2ps.
 * k_q8/v_q8 layout: [n_kv_heads, max_ctx_stride, nb * 32],
 * k_sc/v_sc layout: [n_kv_heads, max_ctx_stride, nb], nb = ceil(d_h / 32). */
BCIR_DT_API void bcir_asm_avx2_q8_kv_pack_row(
    size_t d_h, const float *row_fp32, int8_t *row_q8, float *row_scales);
BCIR_DT_API void bcir_asm_avx2_gqa_headmajor_q8_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t n_kv_heads, size_t d_h,
    size_t ctx_len, size_t max_ctx_stride, float scale,
    const float *q_fp32,
    const int8_t *k_q8, const float *k_scales,
    const int8_t *v_q8, const float *v_scales,
    float *out_fp32);

/* NDT-MEM M_strip=96 L3-pinned chunked LM_Head + KERN_13 (in-place) + dH + dW
 * (KERN_22). Eliminates full [M, V] logit & d_logit buffers (-64..256 MiB RSS).
 * Caller supplies strip_buf of at least strip_rows * vocab floats (recommended
 * strip_rows = 96 -> 1.5 MiB for V=4096, 3.0 MiB for V=8192) and row_losses_scratch
 * of at least strip_rows doubles (optional). If dw_lmh_out != NULL, writes exact
 * dW_lmh [vocab, d] and optional deterministic FP64 ||dW_lmh||_2^2.
 * Returns mean cross-entropy loss over valid targets (target < vocab). */
BCIR_DT_API double bcir_asm_avx2_lmh_ce_strip_pool(
    bcir_tensor_pool *pool, size_t rows, size_t d, size_t vocab,
    size_t strip_rows,
    const float *h_in,
    const float *w_lmh_packed_t, /* pack_b(tb=1, V, D) for H @ W^T */
    const float *w_lmh_packed_n, /* pack_b(tb=0, D, V) for dL @ W (optional if dh_out==NULL) */
    const uint32_t *targets,
    float *strip_buf,            /* [strip_rows * vocab] L3-resident scratch */
    double *row_losses_scratch,  /* [strip_rows] optional */
    float *dh_out,               /* [rows, d] optional */
    float *dw_lmh_out,           /* [vocab, d] optional */
    double *dw_sq_norm_out);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ASM_AVX2_H */
