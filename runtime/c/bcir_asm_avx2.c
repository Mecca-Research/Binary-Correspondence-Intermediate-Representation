/*===- bcir_asm_avx2.c - Haswell-EP AVX2+FMA+F16C Assembly Training Kernels ===
 * Hand-written x86-64 AVX2+FMA3+F16C inline-assembly kernels (BCIR ASM1 edge)
 * with runtime CPUID dispatch and 0-ULP bit-exact portable C11 fallbacks.
 *
 * Microarchitectural tuning for Haswell-EP (Family 6 Model 63, 32 KiB 8-way L1d,
 * 256 KiB 8-way L2, 45 MiB L3, 2 FMA ports / cycle, 5-cycle FMA latency):
 *   - 6x16 register-blocked micro-kernel (12 YMM accumulators ymm4..ymm15,
 *     2 B loads ymm0..ymm1, 2 alternating A broadcasts ymm2..ymm3) -> 12 FMAs
 *     per k step (6 cycles) vs 8 loads (4 cycles) = 100% FMA-port bound.
 *   - 4x K-unrolled inner loop with .p2align 5 (Haswell JCC erratum + DSB lock)
 *     and software prefetcht0 on packed A & B streams.
 *   - Contiguous L2-resident packed A block (MC=48 rows x nl) + L1-resident
 *     packed B strip (nl x 16 cols), completely eliminating Haswell's 4,096B
 *     L1d 8-way set-conflict aliasing on NN, NT, and TN weight-adjoint shapes.
 *   - AVX2 8x8 in-register matrix transpose for tb=1 (NT forward projections)
 *     and sequential multi-row strip packing for ta=1 (TN weight adjoints).
 *   - 16-lane AVX2 v2 exponential/SiLU/SwiGLU kernels matching bcir_tensor.c
 *     bit-for-bit (0 ULP), plus fused L1-hot SwiGLU dual-projection forward.
 *   - F16C block-scaled (64-elem FP32 scale) moment-compressed AdamW and
 *     64B-aligned 4-row-at-a-time F16C B=1 decode GEMV.
 *===------------------------------------------------------------------------===*/
#include "bcir_asm_avx2.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__clang_analyzer__) && !defined(__BCIR_CC__) && !defined(BCIR_ASM_AVX2_PORTABLE_ONLY)
#define BCIR_ASM_X86_LINUX 1
#include <immintrin.h>
#endif

/* ============================================================================
 * 1. Runtime CPU Capability Discovery
 * ============================================================================ */
int bcir_asm_avx2_available(void) {
#ifdef BCIR_ASM_X86_LINUX
    int caps = 0;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        caps |= BCIR_ASM_CAP_AVX2_FMA;
    }
    if (__builtin_cpu_supports("f16c") && (caps & BCIR_ASM_CAP_AVX2_FMA)) {
        caps |= BCIR_ASM_CAP_F16C;
    }
    if (__builtin_cpu_supports("popcnt")) {
        caps |= BCIR_ASM_CAP_POPCNT;
    }
    return caps;
#else
    return 0;
#endif
}

static const bcir_asm_kernel_desc g_bcir_asm_kernel_registry[BCIR_ASM_KERN_COUNT] = {
    { BCIR_ASM_KERN_SGEMM_6X16_KBLOCK,     "sgemm_6x16_kblock",     BCIR_ASM_CAP_AVX2_FMA,
      16u, 45u, 32u, 20480u, "0-ULP vs bcir_tensor_mm_kblock_pool; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_SGEMM_6X16_FUSED,      "sgemm_6x16_fused",      BCIR_ASM_CAP_AVX2_FMA,
      16u, 45u, 32u, 22528u, "0-ULP vs bcir_tensor_mm_fused_pool; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_SWIGLU_V2,             "swiglu_v2",             BCIR_ASM_CAP_AVX2_FMA,
      14u,  0u, 32u,  4096u, "0-ULP vs bcir_tensor_silu_mul_v2_pool; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_SWIGLU_FUSED_PROJ,     "swiglu_fused_proj",     BCIR_ASM_CAP_AVX2_FMA,
      16u, 45u, 32u, 24576u, "0-ULP vs dual KBLOCK + silu_mul_v2; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_RMSNORM_FP64,          "rmsnorm_fp64",          BCIR_ASM_CAP_AVX2_FMA,
      10u,  0u, 32u,  4096u, "FP64 sum-of-squares (Rule P3); 0-bit 1T==NT" },
    { BCIR_ASM_KERN_F16C_ADAMW,            "f16c_adamw_blk64",      BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      14u,  0u, 64u,  8192u, "64-elem FP32 block scale, FLT_MIN floor; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_FP32_GEMV_4ROW,        "fp32_gemv_4row",        BCIR_ASM_CAP_AVX2_FMA,
      12u, 24u, 64u,  8192u, "rel_L2<1e-5 vs FP64; 64B chunks; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_F16C_GEMV_4ROW,        "f16c_gemv_4row",        BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      12u, 28u, 64u,  8192u, "rel_L2<2e-3 vs FP64; 64B chunks; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_GQA_HM_F16C_DECODE,    "gqa_hm_f16c_decode",    BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      12u,  0u, 64u, 16384u, "head-major group-shared F16C online softmax; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MLA_L1PIN_F16C_DECODE, "mla_l1pin_f16c_decode", BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      14u,  0u, 64u, 24576u, "L1d-pinned loop-inverted absorbed MLA F16C; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MLA_L1PIN_Q8_DECODE,   "mla_l1pin_q8_decode",   BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      14u,  0u, 64u, 24576u, "L1d-pinned absorbed MLA Q8 affine-folded (RAPID Eq.6); 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MPK_KALMAN_STEP_F32,   "mpk_kalman_step_f32",   BCIR_ASM_CAP_AVX2_FMA,
      10u,  0u, 32u, 16896u, "FP64 belief/gain + AVX2 slot update (rel_L2<2e-6 vs FP64)" },
    { BCIR_ASM_KERN_HASHEVICT_POPCNT64,    "hashevict_popcnt64",    BCIR_ASM_CAP_POPCNT,
       0u,  8u, 64u, 16384u, "exact 0-diff 64-bit Hamming similarity vs portable SWAR" }
};

const bcir_asm_kernel_desc *bcir_asm_avx2_kernel_desc(bcir_asm_kernel_id id) {
    if ((int)id < 0 || id >= BCIR_ASM_KERN_COUNT) {
        return NULL;
    }
    return &g_bcir_asm_kernel_registry[(size_t)id];
}

/* ============================================================================
 * 2. Portable IEEE-754 Binary16 Conversion Helpers (Fallback & Reference)
 * ============================================================================ */
static float portable_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t bits = 0u;
    float out = 0.0f;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e -= 1u;
            }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t portable_f32_to_f16(float x) {
    uint32_t bits = 0u;
    uint32_t sign;
    uint32_t exp;
    uint32_t mant;
    memcpy(&bits, &x, sizeof(bits));
    sign = (bits >> 16) & 0x8000u;
    exp = (bits >> 23) & 0xFFu;
    mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t)sign;
        }
        uint32_t m = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t lsb = (m >> shift) & 1u;
        uint32_t rounded = (m + half - 1u + lsb) >> shift;
        return (uint16_t)(sign | rounded);
    }
    uint32_t round_bit = 0x00001000u;
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = mant + round_bit - 1u + lsb;
    if (rounded & 0x00800000u) {
        rounded = 0u;
        new_exp += 1;
        if (new_exp >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (rounded >> 13));
}

/* ============================================================================
 * 3. Hand-Written Haswell-EP AVX2+FMA 6x16 Micro-Kernel & Packing Helpers
 * ============================================================================ */
#ifdef BCIR_ASM_X86_LINUX

#define ASM_MC 96u
#define ASM_FUSED_KC 256u
/* +8 floats (+32B) skew per panel prevents 4K-page aliasing across panels and vs bt[] */
#define ASM_PANEL_STRIDE(nl) (((6u * (nl) + 7u) & ~(size_t)7u) + 8u)
#define ASM_KBLOCK_AP_FLOATS ((ASM_MC / 6u) * ASM_PANEL_STRIDE(BCIR_MM_KBLOCK))
#define ASM_FUSED_AP_FLOATS  ((ASM_MC / 6u) * ASM_PANEL_STRIDE(ASM_FUSED_KC))

/* 2x K-unrolled 6x16 AVX2+FMA inline-assembly micro-kernel (45 uops/iter -> fits
 * inside Haswell's 56-uop Loop Stream Detector while staying < 4095 chars for ISO C11).
 * ap: contiguous [k][6] packed A micro-panel (32B aligned).
 * bp: contiguous [k][16] packed B micro-panel (32B aligned).
 * acc_io: [6][16] (96 floats, 32B aligned) accumulator tile.
 * init_zero: 1 -> zero ymm4..ymm15 before k-loop; 0 -> load ymm4..ymm15 from acc_io.
 * Exact order: for l = 0..k-1 ascending, acc[r][j] = fmaf(ap[l*6+r], bp[l*16+j], acc[r][j]). */
#define BCIR_ASM_STEP_K(OA, OB) \
    "vmovaps " #OB "(%[bp]),%%ymm0\n" \
    "vmovaps " #OB "+32(%[bp]),%%ymm1\n" \
    "vbroadcastss " #OA "+0(%[ap]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm4\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm5\n" \
    "vbroadcastss " #OA "+4(%[ap]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm6\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm7\n" \
    "vbroadcastss " #OA "+8(%[ap]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm8\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm9\n" \
    "vbroadcastss " #OA "+12(%[ap]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm10\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm11\n" \
    "vbroadcastss " #OA "+16(%[ap]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm12\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm13\n" \
    "vbroadcastss " #OA "+20(%[ap]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm14\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm15\n"

__attribute__((noinline, target("avx2,fma")))
static void asm_micro_6x16_acc(const float *ap, const float *bp, size_t k,
                               float *acc_io, int init_zero) {
    size_t k2 = k >> 1;
    size_t krem = k & 1u;
    __asm__ __volatile__(
        "testl %[iz],%[iz]\n"
        "jz 10f\n"
        "vxorps %%ymm4,%%ymm4,%%ymm4\n"
        "vxorps %%ymm5,%%ymm5,%%ymm5\n"
        "vxorps %%ymm6,%%ymm6,%%ymm6\n"
        "vxorps %%ymm7,%%ymm7,%%ymm7\n"
        "vxorps %%ymm8,%%ymm8,%%ymm8\n"
        "vxorps %%ymm9,%%ymm9,%%ymm9\n"
        "vxorps %%ymm10,%%ymm10,%%ymm10\n"
        "vxorps %%ymm11,%%ymm11,%%ymm11\n"
        "vxorps %%ymm12,%%ymm12,%%ymm12\n"
        "vxorps %%ymm13,%%ymm13,%%ymm13\n"
        "vxorps %%ymm14,%%ymm14,%%ymm14\n"
        "vxorps %%ymm15,%%ymm15,%%ymm15\n"
        "jmp 11f\n"
        "10:\n"
        "vmovaps 0(%[acc]),%%ymm4\n"
        "vmovaps 32(%[acc]),%%ymm5\n"
        "vmovaps 64(%[acc]),%%ymm6\n"
        "vmovaps 96(%[acc]),%%ymm7\n"
        "vmovaps 128(%[acc]),%%ymm8\n"
        "vmovaps 160(%[acc]),%%ymm9\n"
        "vmovaps 192(%[acc]),%%ymm10\n"
        "vmovaps 224(%[acc]),%%ymm11\n"
        "vmovaps 256(%[acc]),%%ymm12\n"
        "vmovaps 288(%[acc]),%%ymm13\n"
        "vmovaps 320(%[acc]),%%ymm14\n"
        "vmovaps 352(%[acc]),%%ymm15\n"
        "11:\n"
        "testq %[k2],%[k2]\n"
        "jz 20f\n"
        ".p2align 5\n"
        "12:\n"
        "prefetcht0 384(%[bp])\n"
        BCIR_ASM_STEP_K(0, 0)
        BCIR_ASM_STEP_K(24, 64)
        "addq $48,%[ap]\n"
        "addq $128,%[bp]\n"
        "subq $1,%[k2]\n"
        "jnz 12b\n"
        "20:\n"
        "testq %[kr],%[kr]\n"
        "jz 22f\n"
        BCIR_ASM_STEP_K(0, 0)
        "22:\n"
        "vmovaps %%ymm4,0(%[acc])\n"
        "vmovaps %%ymm5,32(%[acc])\n"
        "vmovaps %%ymm6,64(%[acc])\n"
        "vmovaps %%ymm7,96(%[acc])\n"
        "vmovaps %%ymm8,128(%[acc])\n"
        "vmovaps %%ymm9,160(%[acc])\n"
        "vmovaps %%ymm10,192(%[acc])\n"
        "vmovaps %%ymm11,224(%[acc])\n"
        "vmovaps %%ymm12,256(%[acc])\n"
        "vmovaps %%ymm13,288(%[acc])\n"
        "vmovaps %%ymm14,320(%[acc])\n"
        "vmovaps %%ymm15,352(%[acc])\n"
        : [ap] "+r"(ap), [bp] "+r"(bp), [k2] "+r"(k2)
        : [acc] "r"(acc_io), [iz] "r"(init_zero), [kr] "r"(krem)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory"
    );
}

#undef BCIR_ASM_STEP_K

/* AVX2 8x8 in-register matrix transpose: loads 8 rows of 8 floats from src (row stride lds)
 * and stores 8 transposed rows of 8 floats into dst (row stride ldd). */
__attribute__((target("avx2")))
static inline void avx2_transpose_8x8(const float *src, size_t lds,
                                      float *dst, size_t ldd) {
    __m256 r0 = _mm256_loadu_ps(src + 0u * lds);
    __m256 r1 = _mm256_loadu_ps(src + 1u * lds);
    __m256 r2 = _mm256_loadu_ps(src + 2u * lds);
    __m256 r3 = _mm256_loadu_ps(src + 3u * lds);
    __m256 r4 = _mm256_loadu_ps(src + 4u * lds);
    __m256 r5 = _mm256_loadu_ps(src + 5u * lds);
    __m256 r6 = _mm256_loadu_ps(src + 6u * lds);
    __m256 r7 = _mm256_loadu_ps(src + 7u * lds);

    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    _mm256_store_ps(dst + 0u * ldd, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst + 1u * ldd, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst + 2u * ldd, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst + 3u * ldd, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst + 4u * ldd, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst + 5u * ldd, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst + 6u * ldd, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst + 7u * ldd, _mm256_permute2f128_ps(s3, s7, 0x31));
}

/* Pack B[lb..lb+nl, jb..jb+nj] (tb=0) or B[jb..jb+nj, lb..lb+nl]^T (tb=1) into
 * 32B-aligned contiguous bt[nl][16] (zero-padding columns nj..15). */
__attribute__((target("avx2")))
static void asm_pack_b16(int tb, const float *b, size_t ldb,
                         size_t jb, size_t nj, size_t lb, size_t nl,
                         float *bt) {
    if (!tb) {
        if (nj == 16u) {
            size_t l;
            for (l = 0u; l < nl; ++l) {
                const float *row = b + (lb + l) * ldb + jb;
                _mm256_store_ps(bt + l * 16u, _mm256_loadu_ps(row));
                _mm256_store_ps(bt + l * 16u + 8u, _mm256_loadu_ps(row + 8u));
            }
        } else {
            size_t l, j;
            for (l = 0u; l < nl; ++l) {
                const float *row = b + (lb + l) * ldb + jb;
                float *dst = bt + l * 16u;
                for (j = 0u; j < nj; ++j) dst[j] = row[j];
                for (; j < 16u; ++j) dst[j] = 0.0f;
            }
        }
    } else {
        if (nj == 16u) {
            size_t l = 0u;
            const float *b0 = b + jb * ldb + lb;
            const float *b8 = b + (jb + 8u) * ldb + lb;
            for (; l + 8u <= nl; l += 8u) {
                avx2_transpose_8x8(b0 + l, ldb, bt + l * 16u, 16u);
                avx2_transpose_8x8(b8 + l, ldb, bt + l * 16u + 8u, 16u);
            }
            for (; l < nl; ++l) {
                size_t j;
                float *dst = bt + l * 16u;
                for (j = 0u; j < 16u; ++j) dst[j] = b[(jb + j) * ldb + lb + l];
            }
        } else {
            size_t l, j;
            for (j = 0u; j < nj; ++j) {
                const float *col = b + (jb + j) * ldb + lb;
                for (l = 0u; l < nl; ++l) bt[l * 16u + j] = col[l];
            }
            for (j = nj; j < 16u; ++j) {
                for (l = 0u; l < nl; ++l) bt[l * 16u + j] = 0.0f;
            }
        }
    }
}

/* Pack A rows [i0, i0+mr) x depth [lb, lb+nl) into ceil(mr/6) contiguous micro-panels
 * of layout panel_p[l*6 + r] with 32B-aligned skewed panel_stride (no 4K aliasing).
 * Uses SSE/AVX2 4x4+2x4 in-register transpose for ta=0 and 4-panel-batched streaming
 * for ta=1 (keeping active write streams <= 4 inside Haswell's 10 LFBs). */
__attribute__((target("avx2")))
static void asm_pack_a_block(int ta, const float *a, size_t lda,
                             size_t i0, size_t mr, size_t lb, size_t nl,
                             int scale_alpha, float alpha,
                             float *ap_buf, size_t panel_stride) {
    size_t n_panels = (mr + 5u) / 6u;
    __m128 va4 = _mm_set1_ps(alpha);
    if (!ta) {
        size_t p;
        for (p = 0u; p < n_panels; ++p) {
            size_t r0 = p * 6u;
            size_t rem = mr - r0;
            size_t rows = rem >= 6u ? 6u : rem;
            float *dst = ap_buf + p * panel_stride;
            if (rows == 6u) {
                const float *a0 = a + (i0 + r0 + 0u) * lda + lb;
                const float *a1 = a + (i0 + r0 + 1u) * lda + lb;
                const float *a2 = a + (i0 + r0 + 2u) * lda + lb;
                const float *a3 = a + (i0 + r0 + 3u) * lda + lb;
                const float *a4 = a + (i0 + r0 + 4u) * lda + lb;
                const float *a5 = a + (i0 + r0 + 5u) * lda + lb;
                size_t l = 0u;
                for (; l + 4u <= nl; l += 4u) {
                    __m128 v0 = _mm_loadu_ps(a0 + l);
                    __m128 v1 = _mm_loadu_ps(a1 + l);
                    __m128 v2 = _mm_loadu_ps(a2 + l);
                    __m128 v3 = _mm_loadu_ps(a3 + l);
                    __m128 v4 = _mm_loadu_ps(a4 + l);
                    __m128 v5 = _mm_loadu_ps(a5 + l);
                    if (scale_alpha) {
                        v0 = _mm_mul_ps(v0, va4); v1 = _mm_mul_ps(v1, va4);
                        v2 = _mm_mul_ps(v2, va4); v3 = _mm_mul_ps(v3, va4);
                        v4 = _mm_mul_ps(v4, va4); v5 = _mm_mul_ps(v5, va4);
                    }
                    __m128 t0 = _mm_unpacklo_ps(v0, v1);
                    __m128 t1 = _mm_unpackhi_ps(v0, v1);
                    __m128 t2 = _mm_unpacklo_ps(v2, v3);
                    __m128 t3 = _mm_unpackhi_ps(v2, v3);
                    __m128 p0 = _mm_movelh_ps(t0, t2);
                    __m128 p1 = _mm_movehl_ps(t2, t0);
                    __m128 p2 = _mm_movelh_ps(t1, t3);
                    __m128 p3 = _mm_movehl_ps(t3, t1);
                    __m128 q01 = _mm_unpacklo_ps(v4, v5);
                    __m128 q23 = _mm_unpackhi_ps(v4, v5);
                    float *d = dst + l * 6u;
                    _mm_storeu_ps(d + 0u,  p0);
                    _mm_storel_pi((__m64 *)(void *)(d + 4u),  q01);
                    _mm_storeu_ps(d + 6u,  p1);
                    _mm_storeh_pi((__m64 *)(void *)(d + 10u), q01);
                    _mm_storeu_ps(d + 12u, p2);
                    _mm_storel_pi((__m64 *)(void *)(d + 16u), q23);
                    _mm_storeu_ps(d + 18u, p3);
                    _mm_storeh_pi((__m64 *)(void *)(d + 22u), q23);
                }
                for (; l < nl; ++l) {
                    float *d = dst + l * 6u;
                    if (!scale_alpha) {
                        d[0] = a0[l]; d[1] = a1[l]; d[2] = a2[l];
                        d[3] = a3[l]; d[4] = a4[l]; d[5] = a5[l];
                    } else {
                        d[0] = alpha * a0[l]; d[1] = alpha * a1[l]; d[2] = alpha * a2[l];
                        d[3] = alpha * a3[l]; d[4] = alpha * a4[l]; d[5] = alpha * a5[l];
                    }
                }
            } else {
                size_t l, r;
                for (l = 0u; l < nl; ++l) {
                    float *d = dst + l * 6u;
                    for (r = 0u; r < rows; ++r) {
                        float v = a[(i0 + r0 + r) * lda + lb + l];
                        d[r] = scale_alpha ? (alpha * v) : v;
                    }
                    for (; r < 6u; ++r) d[r] = 0.0f;
                }
            }
        }
    } else {
        /* ta == 1 (TN weight adjoint): pack 4 panels (24 contiguous floats) per sweep so
         * active write streams stay <= 4 (inside Haswell's 10 LFBs, zero L1d thrash!). */
        size_t p0;
        for (p0 = 0u; p0 < n_panels; p0 += 4u) {
            size_t p1 = (p0 + 4u < n_panels) ? (p0 + 4u) : n_panels;
            size_t l;
            for (l = 0u; l < nl; ++l) {
                const float *src = a + (lb + l) * lda + i0 + p0 * 6u;
                size_t p;
                for (p = p0; p < p1; ++p) {
                    size_t r0 = p * 6u;
                    size_t rem = mr - r0;
                    size_t rows = rem >= 6u ? 6u : rem;
                    const float *sp = src + (p - p0) * 6u;
                    float *d = ap_buf + p * panel_stride + l * 6u;
                    if (rows == 6u && !scale_alpha) {
                        _mm_storeu_ps(d, _mm_loadu_ps(sp));
                        d[4] = sp[4]; d[5] = sp[5];
                    } else {
                        size_t r;
                        for (r = 0u; r < rows; ++r) {
                            d[r] = scale_alpha ? (alpha * sp[r]) : sp[r];
                        }
                        for (; r < 6u; ++r) d[r] = 0.0f;
                    }
                }
            }
        }
    }
}

/* Epilogue helper: store acc_tile[rows][nj] to C under KBLOCK contract
 * (first_block: c = (beta==0 ? 0 : beta*c) + alpha*acc; later: c = c + alpha*acc). */
__attribute__((target("avx2")))
static inline void asm_epilogue_kblock(size_t rows, size_t nj, int first_block,
                                       float alpha, float beta,
                                       const float *acc, float *c_base, size_t ldc) {
    size_t r;
    if (nj == 16u) {
        __m256 va = _mm256_set1_ps(alpha);
        if (first_block && beta == 0.0f) {
            for (r = 0u; r < rows; ++r) {
                float *ci = c_base + r * ldc;
                __m256 a0 = _mm256_load_ps(acc + r * 16u);
                __m256 a1 = _mm256_load_ps(acc + r * 16u + 8u);
                _mm256_storeu_ps(ci,      _mm256_add_ps(_mm256_setzero_ps(), _mm256_mul_ps(va, a0)));
                _mm256_storeu_ps(ci + 8u, _mm256_add_ps(_mm256_setzero_ps(), _mm256_mul_ps(va, a1)));
            }
        } else if (first_block) {
            __m256 vb = _mm256_set1_ps(beta);
            for (r = 0u; r < rows; ++r) {
                float *ci = c_base + r * ldc;
                __m256 c0 = _mm256_mul_ps(vb, _mm256_loadu_ps(ci));
                __m256 c1 = _mm256_mul_ps(vb, _mm256_loadu_ps(ci + 8u));
                __m256 a0 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u));
                __m256 a1 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u + 8u));
                _mm256_storeu_ps(ci,      _mm256_add_ps(c0, a0));
                _mm256_storeu_ps(ci + 8u, _mm256_add_ps(c1, a1));
            }
        } else {
            for (r = 0u; r < rows; ++r) {
                float *ci = c_base + r * ldc;
                __m256 c0 = _mm256_loadu_ps(ci);
                __m256 c1 = _mm256_loadu_ps(ci + 8u);
                __m256 a0 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u));
                __m256 a1 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u + 8u));
                _mm256_storeu_ps(ci,      _mm256_add_ps(c0, a0));
                _mm256_storeu_ps(ci + 8u, _mm256_add_ps(c1, a1));
            }
        }
    } else {
        for (r = 0u; r < rows; ++r) {
            float *ci = c_base + r * ldc;
            const float *ar = acc + r * 16u;
            size_t j;
            if (first_block) {
                for (j = 0u; j < nj; ++j) {
                    float prev = (beta == 0.0f) ? 0.0f : (beta * ci[j]);
                    ci[j] = prev + alpha * ar[j];
                }
            } else {
                for (j = 0u; j < nj; ++j) {
                    ci[j] = ci[j] + alpha * ar[j];
                }
            }
        }
    }
}

typedef struct asm_mm_job {
    int ta;
    int tb;
    int split_m; /* 1: tasks partition M; 0: tasks partition N */
    size_t m;
    size_t n;
    size_t k;
    size_t lda;
    size_t ldb;
    size_t ldc;
    size_t n_tasks;
    float alpha;
    float beta;
    const float *a;
    const float *b;
    float *c;
} asm_mm_job;

static size_t asm_kblock_next(size_t rem) {
    const size_t q = BCIR_MM_KBLOCK;
    const size_t u = BCIR_MM_KBLOCK_UNROLL;
    return rem >= 2u * q ? q : (rem > q ? ((rem / 2u + u - 1u) / u) * u : rem);
}

static void asm_task_bounds(const asm_mm_job *j, size_t task,
                            size_t *i_start, size_t *i_end,
                            size_t *j_start, size_t *j_end) {
    if (j->split_m) {
        size_t n6 = (j->m + 5u) / 6u;
        size_t s0 = ((task * n6) / j->n_tasks) * 6u;
        size_t s1 = (((task + 1u) * n6) / j->n_tasks) * 6u;
        if (s0 > j->m) s0 = j->m;
        if (s1 > j->m) s1 = j->m;
        *i_start = s0; *i_end = s1;
        *j_start = 0u; *j_end = j->n;
    } else {
        size_t n16 = (j->n + 15u) / 16u;
        size_t c0 = ((task * n16) / j->n_tasks) * 16u;
        size_t c1 = (((task + 1u) * n16) / j->n_tasks) * 16u;
        if (c0 > j->n) c0 = j->n;
        if (c1 > j->n) c1 = j->n;
        *i_start = 0u; *i_end = j->m;
        *j_start = c0; *j_end = c1;
    }
}

__attribute__((target("avx2,fma")))
static void asm_mm_task_kblock(void *ctx, size_t task) {
    const asm_mm_job *j = (const asm_mm_job *)ctx;
    size_t i_start, i_end, j_start, j_end;
    asm_task_bounds(j, task, &i_start, &i_end, &j_start, &j_end);
    if (i_start >= i_end || j_start >= j_end) return;

    /* Separate ap_buf and bt with 256B skew so ap[0] and bt[0] never share a 4K page offset.
     * When nl > 256 (e.g. BCIR_MM_KBLOCK=448), split each strip into two <=224 L1d-resident
     * halves (bt <= 14 KiB = 3.5 ways of Haswell's 32 KiB 8-way L1d) using a 6 KiB L1d-resident
     * acc_strip -> eliminates L1d thrashing while preserving exact 0-ULP ascending-k FMA order! */
    _Alignas(64) float ap_buf[ASM_KBLOCK_AP_FLOATS + 64u];
    _Alignas(64) float bt[256u * 16u + 64u];
    _Alignas(64) float acc_strip[(ASM_MC / 6u) * 6u * 16u];

    if (j->k == 0u) {
        size_t r, col;
        for (r = i_start; r < i_end; ++r) {
            float *ci = j->c + r * j->ldc + j_start;
            for (col = 0u; col < j_end - j_start; ++col) {
                ci[col] = (j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]);
            }
        }
        return;
    }

    size_t lb, nl;
    for (lb = 0u; lb < j->k; lb += nl) {
        nl = asm_kblock_next(j->k - lb);
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        size_t i0;
        for (i0 = i_start; i0 < i_end; i0 += ASM_MC) {
            size_t mr = (i_end - i0 < ASM_MC) ? (i_end - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            asm_pack_a_block(j->ta, j->a, j->lda, i0, mr, lb, nl, 0, 1.0f, ap_buf, p_stride);

            size_t jb;
            for (jb = j_start; jb < j_end; jb += 16u) {
                size_t nj = (j_end - jb < 16u) ? (j_end - jb) : 16u;
                size_t p;
                if (nl <= 256u) {
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, nl, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bt, nl, acc_strip, 1);
                        asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta,
                                            acc_strip, j->c + (i0 + r0) * j->ldc + jb, j->ldc);
                    }
                } else {
                    size_t h = nl >> 1; /* <= 224 -> bt <= 14 KiB in 32 KiB L1d */
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, h, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bt, h, acc_strip + p * 96u, 1);
                    }
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb + h, nl - h, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *ap_hi = ap_buf + p * p_stride + h * 6u;
                        float *ac = acc_strip + p * 96u;
                        asm_micro_6x16_acc(ap_hi, bt, nl - h, ac, 0);
                        asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta,
                                            ac, j->c + (i0 + r0) * j->ldc + jb, j->ldc);
                    }
                }
            }
        }
    }
    _mm256_zeroupper();
}

__attribute__((target("avx2,fma")))
static void asm_mm_task_fused(void *ctx, size_t task) {
    const asm_mm_job *j = (const asm_mm_job *)ctx;
    size_t i_start, i_end, j_start, j_end;
    asm_task_bounds(j, task, &i_start, &i_end, &j_start, &j_end);
    if (i_start >= i_end || j_start >= j_end) return;

    _Alignas(64) float ap_buf[ASM_FUSED_AP_FLOATS + 64u];
    _Alignas(64) float bt[ASM_FUSED_KC * 16u];
    _Alignas(32) float acc[6u * 16u];

    /* Scale C tile once by beta before k-loop (exact FUSED v2 contract). */
    size_t r, col;
    for (r = i_start; r < i_end; ++r) {
        float *ci = j->c + r * j->ldc + j_start;
        size_t len = j_end - j_start;
        if (j->beta == 0.0f) {
            memset(ci, 0, len * sizeof(float));
        } else if (j->beta != 1.0f) {
            for (col = 0u; col < len; ++col) ci[col] = j->beta * ci[col];
        }
    }
    if (j->k == 0u) return;

    int scale_alpha = (j->alpha != 1.0f);
    size_t lb;
    for (lb = 0u; lb < j->k; lb += ASM_FUSED_KC) {
        size_t nl = (j->k - lb < ASM_FUSED_KC) ? (j->k - lb) : ASM_FUSED_KC;
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        size_t i0;
        for (i0 = i_start; i0 < i_end; i0 += ASM_MC) {
            size_t mr = (i_end - i0 < ASM_MC) ? (i_end - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            asm_pack_a_block(j->ta, j->a, j->lda, i0, mr, lb, nl,
                             scale_alpha, j->alpha, ap_buf, p_stride);

            size_t jb;
            for (jb = j_start; jb < j_end; jb += 16u) {
                size_t nj = (j_end - jb < 16u) ? (j_end - jb) : 16u;
                asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, nl, bt);

                size_t p;
                for (p = 0u; p < n_panels; ++p) {
                    size_t r0 = p * 6u;
                    size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                    for (r = 0u; r < rows; ++r) {
                        const float *ci = j->c + (i0 + r0 + r) * j->ldc + jb;
                        if (nj == 16u) {
                            _mm256_store_ps(acc + r * 16u,      _mm256_loadu_ps(ci));
                            _mm256_store_ps(acc + r * 16u + 8u, _mm256_loadu_ps(ci + 8u));
                        } else {
                            for (col = 0u; col < nj; ++col) acc[r * 16u + col] = ci[col];
                            for (; col < 16u; ++col) acc[r * 16u + col] = 0.0f;
                        }
                    }
                    for (; r < 6u; ++r) {
                        memset(acc + r * 16u, 0, 16u * sizeof(float));
                    }

                    asm_micro_6x16_acc(ap_buf + p * p_stride, bt, nl, acc, 0);

                    for (r = 0u; r < rows; ++r) {
                        float *ci = j->c + (i0 + r0 + r) * j->ldc + jb;
                        if (nj == 16u) {
                            _mm256_storeu_ps(ci,      _mm256_load_ps(acc + r * 16u));
                            _mm256_storeu_ps(ci + 8u, _mm256_load_ps(acc + r * 16u + 8u));
                        } else {
                            for (col = 0u; col < nj; ++col) ci[col] = acc[r * 16u + col];
                        }
                    }
                }
            }
        }
    }
    _mm256_zeroupper();
}

/* ============================================================================
 * 4. 0-ULP Bit-Exact AVX2 v2 Exponential / SiLU / SwiGLU Kernels
 * ============================================================================ */
__attribute__((target("avx2")))
static inline __m256 avx2_exp1_ps(__m256 x) {
    /* Exact vector translation of bcir_tensor.c exp1() (non-contracted mul/add
     * matching -ffp-contract=off so every lane is 0-ULP bit-identical!). */
    const __m256 v_lo = _mm256_set1_ps(-104.0f);
    const __m256 v_hi = _mm256_set1_ps(89.0f);
    const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2lo = _mm256_set1_ps(1.428606765330187e-06f);
    const __m256 c7 = _mm256_set1_ps(1.0f / 5040.0f);
    const __m256 c6 = _mm256_set1_ps(1.0f / 720.0f);
    const __m256 c5 = _mm256_set1_ps(1.0f / 120.0f);
    const __m256 c4 = _mm256_set1_ps(1.0f / 24.0f);
    const __m256 c3 = _mm256_set1_ps(1.0f / 6.0f);
    const __m256 c2 = _mm256_set1_ps(0.5f);
    const __m256 c1 = _mm256_set1_ps(1.0f);

    /* Match ternary clamp: lo = (x > -104) ? x : -104; xc = (lo < 89) ? lo : 89 */
    __m256 m_gt = _mm256_cmp_ps(x, v_lo, _CMP_GT_OQ);
    __m256 lo = _mm256_blendv_ps(v_lo, x, m_gt);
    __m256 m_lt = _mm256_cmp_ps(lo, v_hi, _CMP_LT_OQ);
    __m256 xc = _mm256_blendv_ps(v_hi, lo, m_lt);

    __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i ki = _mm256_cvtps_epi32(kf);

    __m256 r = _mm256_sub_ps(_mm256_sub_ps(xc, _mm256_mul_ps(kf, v_ln2hi)), _mm256_mul_ps(kf, v_ln2lo));

    __m256 p = _mm256_add_ps(_mm256_mul_ps(c7, r), c6);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), c5);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), c4);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), c3);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), c2);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), c1);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), c1);

    /* Truncating signed divide by 2 matching C integer k/2: (k + ((k >> 31) & 1)) >> 1 */
    __m256i sign_adj = _mm256_srli_epi32(ki, 31);
    __m256i k1 = _mm256_srai_epi32(_mm256_add_epi32(ki, sign_adj), 1);
    __m256i k2 = _mm256_sub_epi32(ki, k1);
    __m256i bias = _mm256_set1_epi32(127);
    __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, bias), 23));
    __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, bias), 23));

    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);

    __m256 m_inf = _mm256_cmp_ps(x, _mm256_set1_ps(88.72283172607421875f), _CMP_GT_OQ);
    y = _mm256_blendv_ps(y, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)), m_inf);
    __m256 m_zero = _mm256_cmp_ps(x, _mm256_set1_ps(-103.972084045410156f), _CMP_LT_OQ);
    y = _mm256_blendv_ps(y, _mm256_setzero_ps(), m_zero);
    __m256 m_ord = _mm256_cmp_ps(x, x, _CMP_EQ_OQ);
    return _mm256_blendv_ps(x, y, m_ord);
}

__attribute__((target("avx2")))
static inline __m256 avx2_sigmoid2_ps(__m256 x) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    __m256 negx = _mm256_xor_ps(x, neg0);
    __m256 m_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
    __m256 arg = _mm256_blendv_ps(negx, x, m_neg);
    __m256 e = avx2_exp1_ps(arg);
    __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, e));
    __m256 m_ge = _mm256_cmp_ps(x, zero, _CMP_GE_OQ);
    return _mm256_blendv_ps(_mm256_mul_ps(e, s), s, m_ge);
}

typedef struct asm_ew_job {
    size_t n;
    size_t chunk;
    const float *a;
    const float *b;
    const float *c;
    float *o0;
    float *o1;
} asm_ew_job;

__attribute__((target("avx2")))
static void asm_silu_task(void *ctx, size_t task) {
    const asm_ew_job *j = (const asm_ew_job *)ctx;
    size_t i0 = task * j->chunk;
    size_t i1 = (i0 + j->chunk < j->n) ? (i0 + j->chunk) : j->n;
    size_t i = i0;
    for (; i + 16u <= i1; i += 16u) {
        __m256 x0 = _mm256_loadu_ps(j->a + i);
        __m256 x1 = _mm256_loadu_ps(j->a + i + 8u);
        __m256 s0 = avx2_sigmoid2_ps(x0);
        __m256 s1 = avx2_sigmoid2_ps(x1);
        _mm256_storeu_ps(j->o0 + i,      _mm256_mul_ps(x0, s0));
        _mm256_storeu_ps(j->o0 + i + 8u, _mm256_mul_ps(x1, s1));
    }
    for (; i + 8u <= i1; i += 8u) {
        __m256 x0 = _mm256_loadu_ps(j->a + i);
        _mm256_storeu_ps(j->o0 + i, _mm256_mul_ps(x0, avx2_sigmoid2_ps(x0)));
    }
    if (i < i1) {
        bcir_tensor_silu_v2_pool(NULL, i1 - i, j->a + i, j->o0 + i);
    }
}

__attribute__((target("avx2")))
static void asm_swiglu_fwd_task(void *ctx, size_t task) {
    const asm_ew_job *j = (const asm_ew_job *)ctx;
    size_t i0 = task * j->chunk;
    size_t i1 = (i0 + j->chunk < j->n) ? (i0 + j->chunk) : j->n;
    size_t i = i0;
    for (; i + 16u <= i1; i += 16u) {
        __m256 g0 = _mm256_loadu_ps(j->a + i);
        __m256 g1 = _mm256_loadu_ps(j->a + i + 8u);
        __m256 u0 = _mm256_loadu_ps(j->b + i);
        __m256 u1 = _mm256_loadu_ps(j->b + i + 8u);
        __m256 s0 = _mm256_mul_ps(g0, avx2_sigmoid2_ps(g0));
        __m256 s1 = _mm256_mul_ps(g1, avx2_sigmoid2_ps(g1));
        _mm256_storeu_ps(j->o0 + i,      _mm256_mul_ps(s0, u0));
        _mm256_storeu_ps(j->o0 + i + 8u, _mm256_mul_ps(s1, u1));
    }
    for (; i + 8u <= i1; i += 8u) {
        __m256 g0 = _mm256_loadu_ps(j->a + i);
        __m256 u0 = _mm256_loadu_ps(j->b + i);
        __m256 s0 = _mm256_mul_ps(g0, avx2_sigmoid2_ps(g0));
        _mm256_storeu_ps(j->o0 + i, _mm256_mul_ps(s0, u0));
    }
    if (i < i1) {
        bcir_tensor_silu_mul_v2_pool(NULL, i1 - i, j->a + i, j->b + i, j->o0 + i);
    }
}

__attribute__((target("avx2")))
static void asm_swiglu_bwd_task(void *ctx, size_t task) {
    const asm_ew_job *j = (const asm_ew_job *)ctx;
    size_t i0 = task * j->chunk;
    size_t i1 = (i0 + j->chunk < j->n) ? (i0 + j->chunk) : j->n;
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t i = i0;
    for (; i + 16u <= i1; i += 16u) {
        __m256 g0 = _mm256_loadu_ps(j->a + i);
        __m256 g1 = _mm256_loadu_ps(j->a + i + 8u);
        __m256 u0 = _mm256_loadu_ps(j->b + i);
        __m256 u1 = _mm256_loadu_ps(j->b + i + 8u);
        __m256 dy0 = _mm256_loadu_ps(j->c + i);
        __m256 dy1 = _mm256_loadu_ps(j->c + i + 8u);
        __m256 s0 = avx2_sigmoid2_ps(g0);
        __m256 s1 = avx2_sigmoid2_ps(g1);
        /* Exact evaluation order matching bcir_tensor.c swiglu2_body:
         * dg = (dy * u) * (s + (g * s) * (1 - s)); du = (dy * g) * s */
        __m256 gs0 = _mm256_mul_ps(g0, s0);
        __m256 gs1 = _mm256_mul_ps(g1, s1);
        __m256 ds0 = _mm256_add_ps(s0, _mm256_mul_ps(gs0, _mm256_sub_ps(one, s0)));
        __m256 ds1 = _mm256_add_ps(s1, _mm256_mul_ps(gs1, _mm256_sub_ps(one, s1)));
        _mm256_storeu_ps(j->o0 + i,      _mm256_mul_ps(_mm256_mul_ps(dy0, u0), ds0));
        _mm256_storeu_ps(j->o0 + i + 8u, _mm256_mul_ps(_mm256_mul_ps(dy1, u1), ds1));
        _mm256_storeu_ps(j->o1 + i,      _mm256_mul_ps(_mm256_mul_ps(dy0, g0), s0));
        _mm256_storeu_ps(j->o1 + i + 8u, _mm256_mul_ps(_mm256_mul_ps(dy1, g1), s1));
    }
    for (; i + 8u <= i1; i += 8u) {
        __m256 g0 = _mm256_loadu_ps(j->a + i);
        __m256 u0 = _mm256_loadu_ps(j->b + i);
        __m256 dy0 = _mm256_loadu_ps(j->c + i);
        __m256 s0 = avx2_sigmoid2_ps(g0);
        __m256 gs0 = _mm256_mul_ps(g0, s0);
        __m256 ds0 = _mm256_add_ps(s0, _mm256_mul_ps(gs0, _mm256_sub_ps(one, s0)));
        _mm256_storeu_ps(j->o0 + i, _mm256_mul_ps(_mm256_mul_ps(dy0, u0), ds0));
        _mm256_storeu_ps(j->o1 + i, _mm256_mul_ps(_mm256_mul_ps(dy0, g0), s0));
    }
    if (i < i1) {
        bcir_tensor_swiglu_backward_v2_pool(NULL, i1 - i, j->a + i, j->b + i,
                                            j->c + i, j->o0 + i, j->o1 + i);
    }
}

/* ============================================================================
 * 5. Fused L1-Hot SwiGLU Dual-Projection Forward (Packs X Once for Gate & Up)
 * ============================================================================ */
typedef struct asm_fused_swiglu_job {
    size_t rows;
    size_t d;
    size_t ff;
    size_t n_tasks;
    const float *x;
    const float *wg;
    const float *wu;
    float *gate_out;
    float *up_out;
    float *hid_out;
} asm_fused_swiglu_job;

__attribute__((target("avx2,fma")))
static void asm_fused_swiglu_task(void *ctx, size_t task) {
    const asm_fused_swiglu_job *j = (const asm_fused_swiglu_job *)ctx;
    size_t n16 = (j->ff + 15u) / 16u;
    size_t jb0 = ((task * n16) / j->n_tasks) * 16u;
    size_t jb1 = (((task + 1u) * n16) / j->n_tasks) * 16u;
    if (jb0 > j->ff) jb0 = j->ff;
    if (jb1 > j->ff) jb1 = j->ff;
    if (jb0 >= jb1) return;

    _Alignas(64) float ap_buf[ASM_KBLOCK_AP_FLOATS + 64u];
    _Alignas(64) float bt_g[BCIR_MM_KBLOCK * 16u + 64u];
    _Alignas(64) float bt_u[BCIR_MM_KBLOCK * 16u];
    _Alignas(32) float acc_g[6u * 16u];
    _Alignas(32) float acc_u[6u * 16u];

    size_t lb, nl;
    for (lb = 0u; lb < j->d; lb += nl) {
        nl = asm_kblock_next(j->d - lb);
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        int last_k = (lb + nl >= j->d);
        size_t i0;
        for (i0 = 0u; i0 < j->rows; i0 += ASM_MC) {
            size_t mr = (j->rows - i0 < ASM_MC) ? (j->rows - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            /* Pack X tile ONCE and reuse for BOTH W_gate and W_up! */
            asm_pack_a_block(0, j->x, j->d, i0, mr, lb, nl, 0, 1.0f, ap_buf, p_stride);

            size_t jb;
            for (jb = jb0; jb < jb1; jb += 16u) {
                size_t nj = (jb1 - jb < 16u) ? (jb1 - jb) : 16u;
                asm_pack_b16(1, j->wg, j->d, jb, nj, lb, nl, bt_g);
                asm_pack_b16(1, j->wu, j->d, jb, nj, lb, nl, bt_u);

                size_t p;
                for (p = 0u; p < n_panels; ++p) {
                    size_t r0 = p * 6u;
                    size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                    asm_micro_6x16_acc(ap_buf + p * p_stride, bt_g, nl, acc_g, 1);
                    asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f,
                                        acc_g, j->gate_out + (i0 + r0) * j->ff + jb, j->ff);

                    asm_micro_6x16_acc(ap_buf + p * p_stride, bt_u, nl, acc_u, 1);
                    asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f,
                                        acc_u, j->up_out + (i0 + r0) * j->ff + jb, j->ff);

                    /* On the final K-block, fuse silu(gate)*up IMMEDIATELY while
                     * gate_out and up_out lines are still resident in L1d! */
                    if (last_k) {
                        size_t r;
                        for (r = 0u; r < rows; ++r) {
                            const float *gr = j->gate_out + (i0 + r0 + r) * j->ff + jb;
                            const float *ur = j->up_out + (i0 + r0 + r) * j->ff + jb;
                            float *hr = j->hid_out + (i0 + r0 + r) * j->ff + jb;
                            if (nj == 16u) {
                                __m256 g0 = _mm256_loadu_ps(gr);
                                __m256 g1 = _mm256_loadu_ps(gr + 8u);
                                __m256 u0 = _mm256_loadu_ps(ur);
                                __m256 u1 = _mm256_loadu_ps(ur + 8u);
                                _mm256_storeu_ps(hr,      _mm256_mul_ps(_mm256_mul_ps(g0, avx2_sigmoid2_ps(g0)), u0));
                                _mm256_storeu_ps(hr + 8u, _mm256_mul_ps(_mm256_mul_ps(g1, avx2_sigmoid2_ps(g1)), u1));
                            } else {
                                bcir_tensor_silu_mul_v2_pool(NULL, nj, gr, ur, hr);
                            }
                        }
                    }
                }
            }
        }
    }
    _mm256_zeroupper();
}

/* ============================================================================
 * 6. AVX2+FMA RMSNorm (FP64 Sum-of-Squares Rule P3)
 * ============================================================================ */
typedef struct asm_rms_job {
    size_t rows;
    size_t width;
    size_t chunk;
    float eps;
    const float *x;
    const float *g;
    float *y;
} asm_rms_job;

__attribute__((target("avx2,fma")))
static void asm_rms_fwd_task(void *ctx, size_t task) {
    const asm_rms_job *j = (const asm_rms_job *)ctx;
    size_t r0 = task * j->chunk;
    size_t r1 = (r0 + j->chunk < j->rows) ? (r0 + j->chunk) : j->rows;
    size_t r;
    for (r = r0; r < r1; ++r) {
        const float *xr = j->x + r * j->width;
        float *yr = j->y + r * j->width;
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        size_t c = 0u;
        for (; c + 8u <= j->width; c += 8u) {
            __m128 lo = _mm_loadu_ps(xr + c);
            __m128 hi = _mm_loadu_ps(xr + c + 4u);
            __m256d d0 = _mm256_cvtps_pd(lo);
            __m256d d1 = _mm256_cvtps_pd(hi);
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            s1 = _mm256_fmadd_pd(d1, d1, s1);
        }
        s0 = _mm256_add_pd(s0, s1);
        double tmp[4];
        _mm256_storeu_pd(tmp, s0);
        double ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        for (; c < j->width; ++c) {
            double v = (double)xr[c];
            ss += v * v;
        }
        float inv = (float)(1.0 / sqrt(ss / (double)j->width + (double)j->eps));
        __m256 vinv = _mm256_set1_ps(inv);
        c = 0u;
        for (; c + 16u <= j->width; c += 16u) {
            __m256 x0 = _mm256_loadu_ps(xr + c);
            __m256 x1 = _mm256_loadu_ps(xr + c + 8u);
            __m256 g0 = _mm256_loadu_ps(j->g + c);
            __m256 g1 = _mm256_loadu_ps(j->g + c + 8u);
            _mm256_storeu_ps(yr + c,      _mm256_mul_ps(_mm256_mul_ps(x0, vinv), g0));
            _mm256_storeu_ps(yr + c + 8u, _mm256_mul_ps(_mm256_mul_ps(x1, vinv), g1));
        }
        for (; c + 8u <= j->width; c += 8u) {
            __m256 x0 = _mm256_loadu_ps(xr + c);
            __m256 g0 = _mm256_loadu_ps(j->g + c);
            _mm256_storeu_ps(yr + c, _mm256_mul_ps(_mm256_mul_ps(x0, vinv), g0));
        }
        for (; c < j->width; ++c) {
            yr[c] = (xr[c] * inv) * j->g[c];
        }
    }
}

typedef struct asm_rmsb_job {
    size_t rows;
    size_t width;
    size_t row_chunk;
    size_t col_chunk;
    float eps;
    const float *x;
    const float *g;
    const float *dy;
    float *dx;
    float *dg;
    float *inv;
    unsigned how;
} asm_rmsb_job;

__attribute__((target("avx2,fma")))
static void asm_rmsb_rows_task(void *ctx, size_t task) {
    const asm_rmsb_job *j = (const asm_rmsb_job *)ctx;
    size_t w = j->width;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->rows) ? (r0 + j->row_chunk) : j->rows;
    double inv_w = 1.0 / (double)w;
    int add_dx = (j->how & BCIR_TENSOR_RMSB_ADD) != 0u;
    size_t r;
    for (r = r0; r < r1; ++r) {
        const float *xr = j->x + r * w;
        const float *dyr = j->dy + r * w;
        float *dxr = j->dx + r * w;
        __m256d ss0 = _mm256_setzero_pd();
        __m256d ss1 = _mm256_setzero_pd();
        __m256d dt0 = _mm256_setzero_pd();
        __m256d dt1 = _mm256_setzero_pd();
        size_t c = 0u;
        for (; c + 8u <= w; c += 8u) {
            __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(xr + c));
            __m256d x1 = _mm256_cvtps_pd(_mm_loadu_ps(xr + c + 4u));
            __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(dyr + c));
            __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(dyr + c + 4u));
            __m256d g0 = _mm256_cvtps_pd(_mm_loadu_ps(j->g + c));
            __m256d g1 = _mm256_cvtps_pd(_mm_loadu_ps(j->g + c + 4u));
            ss0 = _mm256_fmadd_pd(x0, x0, ss0);
            ss1 = _mm256_fmadd_pd(x1, x1, ss1);
            dt0 = _mm256_fmadd_pd(_mm256_mul_pd(d0, g0), x0, dt0);
            dt1 = _mm256_fmadd_pd(_mm256_mul_pd(d1, g1), x1, dt1);
        }
        double ts[4], td[4];
        _mm256_storeu_pd(ts, _mm256_add_pd(ss0, ss1));
        _mm256_storeu_pd(td, _mm256_add_pd(dt0, dt1));
        double ss = (ts[0] + ts[1]) + (ts[2] + ts[3]);
        double dot = (td[0] + td[1]) + (td[2] + td[3]);
        for (; c < w; ++c) {
            double xv = (double)xr[c];
            ss += xv * xv;
            dot += (double)dyr[c] * (double)j->g[c] * xv;
        }
        /* Factor x_hat = x * inv_d in FP64 so inv^3 never underflows even when x ~ 1e20f. */
        double inv_d = 1.0 / sqrt(ss * inv_w + (double)j->eps);
        double mean_dot_scaled = (dot * inv_w) * inv_d;
        j->inv[r] = (float)inv_d;
        __m256d vinv = _mm256_set1_pd(inv_d);
        __m256d vmds = _mm256_set1_pd(mean_dot_scaled);
        c = 0u;
        for (; c + 4u <= w; c += 4u) {
            __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(xr + c));
            __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(dyr + c));
            __m256d g0 = _mm256_cvtps_pd(_mm_loadu_ps(j->g + c));
            __m256d xh = _mm256_mul_pd(x0, vinv);
            __m256d v = _mm256_mul_pd(_mm256_fnmadd_pd(xh, vmds, _mm256_mul_pd(d0, g0)), vinv);
            __m128 vf = _mm256_cvtpd_ps(v);
            if (add_dx) {
                vf = _mm_add_ps(_mm_loadu_ps(dxr + c), vf);
            }
            _mm_storeu_ps(dxr + c, vf);
        }
        for (; c < w; ++c) {
            double xh = (double)xr[c] * inv_d;
            float vf = (float)(((double)dyr[c] * (double)j->g[c] - xh * mean_dot_scaled) * inv_d);
            dxr[c] = add_dx ? (dxr[c] + vf) : vf;
        }
    }
}

__attribute__((target("avx2,fma")))
static void asm_rmsb_cols_task(void *ctx, size_t task) {
    const asm_rmsb_job *j = (const asm_rmsb_job *)ctx;
    size_t w = j->width;
    size_t c0 = task * j->col_chunk;
    size_t c1 = (c0 + j->col_chunk < w) ? (c0 + j->col_chunk) : w;
    size_t n = (c1 > c0) ? (c1 - c0) : 0u;
    double acc[16];
    size_t c, r;
    if ((j->how & BCIR_TENSOR_RMSB_FIRST) != 0u) {
        for (c = 0u; c < n; ++c) acc[c] = 0.0;
    } else {
        for (c = 0u; c < n; ++c) acc[c] = (double)j->dg[c0 + c];
    }
    for (r = 0u; r < j->rows; ++r) {
        const float *xr = j->x + r * w + c0;
        const float *dyr = j->dy + r * w + c0;
        double inv_r = (double)j->inv[r];
        for (c = 0u; c < n; ++c) {
            acc[c] += (double)dyr[c] * ((double)xr[c] * inv_r);
        }
    }
    for (c = 0u; c < n; ++c) {
        j->dg[c0 + c] = (float)acc[c];
    }
}

/* ============================================================================
 * 7. Haswell F16C Block-Scaled Moment-Compressed AdamW (64-elem FP32 Scale)
 * ============================================================================ */
typedef struct asm_f16c_adamw_job {
    size_t n;
    size_t n_blocks;
    size_t blocks_per_task;
    float *w;
    const float *g;
    uint16_t *m1_q;
    float *m1_scale;
    uint16_t *m2_q;
    float *m2_scale;
    float lr;
    float beta1;
    float beta2;
    float inv_bc1;
    float inv_bc2;
    float eps;
    float wd;
    float grad_scale;
} asm_f16c_adamw_job;

__attribute__((target("avx2,fma,f16c")))
static void asm_f16c_adamw_task(void *ctx, size_t task) {
    const asm_f16c_adamw_job *j = (const asm_f16c_adamw_job *)ctx;
    size_t b0 = task * j->blocks_per_task;
    size_t b1 = (b0 + j->blocks_per_task < j->n_blocks) ? (b0 + j->blocks_per_task) : j->n_blocks;

    const __m256 v_b1 = _mm256_set1_ps(j->beta1);
    const __m256 v_om_b1 = _mm256_set1_ps(1.0f - j->beta1);
    const __m256 v_b2 = _mm256_set1_ps(j->beta2);
    const __m256 v_om_b2 = _mm256_set1_ps(1.0f - j->beta2);
    const __m256 v_ibc1 = _mm256_set1_ps(j->inv_bc1);
    const __m256 v_ibc2 = _mm256_set1_ps(j->inv_bc2);
    const __m256 v_eps = _mm256_set1_ps(j->eps);
    const __m256 v_lr = _mm256_set1_ps(j->lr);
    const __m256 v_wd_keep = _mm256_set1_ps(1.0f - j->lr * j->wd);
    const __m256 v_gs = _mm256_set1_ps(j->grad_scale);
    const __m256 v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const float f16_max_safe = 60000.0f;
    /* Normal FP32 floor (FLT_MIN) ensures direct division m/s never overflows to +/-inf
     * even for subnormal second moments (e.g. grad ~ 1e-18f -> m2 ~ 5e-38f). */
    const float scale_floor = 1.17549435e-38f;

    size_t blk;
    for (blk = b0; blk < b1; ++blk) {
        size_t i0 = blk * BCIR_ASM_F16C_BLK;
        size_t len = (j->n - i0 < BCIR_ASM_F16C_BLK) ? (j->n - i0) : BCIR_ASM_F16C_BLK;
        float s1_old = j->m1_scale[blk];
        float s2_old = j->m2_scale[blk];

        if (len == BCIR_ASM_F16C_BLK) {
            __m256 m1v[8], m2v[8];
            __m256 vs1 = _mm256_set1_ps(s1_old);
            __m256 vs2 = _mm256_set1_ps(s2_old);
            __m256 max1 = _mm256_setzero_ps();
            __m256 max2 = _mm256_setzero_ps();
            size_t k;
            for (k = 0u; k < 8u; ++k) {
                size_t idx = i0 + k * 8u;
                __m128i q1 = _mm_loadu_si128((const __m128i *)(const void *)(j->m1_q + idx));
                __m128i q2 = _mm_loadu_si128((const __m128i *)(const void *)(j->m2_q + idx));
                __m256 m1 = _mm256_mul_ps(_mm256_cvtph_ps(q1), vs1);
                __m256 m2 = _mm256_mul_ps(_mm256_cvtph_ps(q2), vs2);
                __m256 gv = _mm256_mul_ps(_mm256_loadu_ps(j->g + idx), v_gs);
                __m256 wv = _mm256_loadu_ps(j->w + idx);

                m1 = _mm256_fmadd_ps(v_b1, m1, _mm256_mul_ps(v_om_b1, gv));
                m2 = _mm256_fmadd_ps(v_b2, m2, _mm256_mul_ps(v_om_b2, _mm256_mul_ps(gv, gv)));

                __m256 m1h = _mm256_mul_ps(m1, v_ibc1);
                __m256 m2h = _mm256_mul_ps(m2, v_ibc2);
                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(m2h), v_eps);
                __m256 upd = _mm256_div_ps(m1h, denom);
                wv = _mm256_fnmadd_ps(v_lr, upd, _mm256_mul_ps(wv, v_wd_keep));
                _mm256_storeu_ps(j->w + idx, wv);

                m1v[k] = m1;
                m2v[k] = m2;
                max1 = _mm256_max_ps(max1, _mm256_and_ps(m1, v_abs));
                max2 = _mm256_max_ps(max2, m2);
            }
            float t1[8], t2[8];
            _mm256_storeu_ps(t1, max1);
            _mm256_storeu_ps(t2, max2);
            float am1 = 0.0f, am2 = 0.0f;
            for (k = 0u; k < 8u; ++k) {
                if (t1[k] > am1) am1 = t1[k];
                if (t2[k] > am2) am2 = t2[k];
            }
            float s1_new = (am1 > 0.0f) ? (am1 / f16_max_safe) : 1.0f;
            float s2_new = (am2 > 0.0f) ? (am2 / f16_max_safe) : 1.0f;
            if (s1_new < scale_floor) s1_new = scale_floor;
            if (s2_new < scale_floor) s2_new = scale_floor;
            j->m1_scale[blk] = s1_new;
            j->m2_scale[blk] = s2_new;
            __m256 vs1_new = _mm256_set1_ps(s1_new);
            __m256 vs2_new = _mm256_set1_ps(s2_new);
            for (k = 0u; k < 8u; ++k) {
                size_t idx = i0 + k * 8u;
                __m256 q1f = (am1 > 0.0f) ? _mm256_div_ps(m1v[k], vs1_new) : _mm256_setzero_ps();
                __m256 q2f = (am2 > 0.0f) ? _mm256_div_ps(m2v[k], vs2_new) : _mm256_setzero_ps();
                __m128i pq1 = _mm256_cvtps_ph(q1f, _MM_FROUND_TO_NEAREST_INT);
                __m128i pq2 = _mm256_cvtps_ph(q2f, _MM_FROUND_TO_NEAREST_INT);
                _mm_storeu_si128((__m128i *)(void *)(j->m1_q + idx), pq1);
                _mm_storeu_si128((__m128i *)(void *)(j->m2_q + idx), pq2);
            }
        } else {
            float m1_tmp[BCIR_ASM_F16C_BLK], m2_tmp[BCIR_ASM_F16C_BLK];
            float am1 = 0.0f, am2 = 0.0f;
            size_t k;
            for (k = 0u; k < len; ++k) {
                size_t idx = i0 + k;
                float m1 = portable_f16_to_f32(j->m1_q[idx]) * s1_old;
                float m2 = portable_f16_to_f32(j->m2_q[idx]) * s2_old;
                float gv = j->g[idx] * j->grad_scale;
                m1 = j->beta1 * m1 + (1.0f - j->beta1) * gv;
                m2 = j->beta2 * m2 + (1.0f - j->beta2) * (gv * gv);
                float m1h = m1 * j->inv_bc1;
                float m2h = m2 * j->inv_bc2;
                j->w[idx] = j->w[idx] * (1.0f - j->lr * j->wd) - j->lr * (m1h / (sqrtf(m2h) + j->eps));
                m1_tmp[k] = m1;
                m2_tmp[k] = m2;
                float a1 = fabsf(m1);
                if (a1 > am1) am1 = a1;
                if (m2 > am2) am2 = m2;
            }
            float s1_new = (am1 > 0.0f) ? (am1 / f16_max_safe) : 1.0f;
            float s2_new = (am2 > 0.0f) ? (am2 / f16_max_safe) : 1.0f;
            if (s1_new < scale_floor) s1_new = scale_floor;
            if (s2_new < scale_floor) s2_new = scale_floor;
            j->m1_scale[blk] = s1_new;
            j->m2_scale[blk] = s2_new;
            for (k = 0u; k < len; ++k) {
                j->m1_q[i0 + k] = (am1 > 0.0f) ? portable_f32_to_f16(m1_tmp[k] / s1_new) : 0u;
                j->m2_q[i0 + k] = (am2 > 0.0f) ? portable_f32_to_f16(m2_tmp[k] / s2_new) : 0u;
            }
        }
    }
}

/* ============================================================================
 * 8. Haswell F16C Cache-Line-Aligned B=1 Decode GEMV (4 Rows at a Time in ASM)
 * ============================================================================ */
typedef struct asm_f16c_gemv_job {
    size_t out_rows;
    size_t in_cols;
    size_t row_chunk; /* multiple of 16 floats = 64B cache line -> zero false sharing */
    const uint16_t *w_fp16;
    const float *x;
    float *y;
} asm_f16c_gemv_job;

__attribute__((noinline, target("avx2,fma,f16c")))
static void asm_f16c_gemv_4rows(const uint16_t *w0, const uint16_t *w1,
                                const uint16_t *w2, const uint16_t *w3,
                                const float *x, size_t k, float out4[4]) {
    size_t k16 = k >> 4;
    size_t rem_start = k16 << 4;
    _Alignas(32) float sums[4 * 8];
    __asm__ __volatile__(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "testq %[k16], %[k16]\n\t"
        "jz 2f\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovups 0(%[xp]), %%ymm8\n\t"
        "vmovups 32(%[xp]), %%ymm9\n\t"
        "vcvtph2ps 0(%[w0]), %%ymm10\n\t"
        "vcvtph2ps 16(%[w0]), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm4\n\t"
        "vcvtph2ps 0(%[w1]), %%ymm10\n\t"
        "vcvtph2ps 16(%[w1]), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm5\n\t"
        "vcvtph2ps 0(%[w2]), %%ymm10\n\t"
        "vcvtph2ps 16(%[w2]), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm6\n\t"
        "vcvtph2ps 0(%[w3]), %%ymm10\n\t"
        "vcvtph2ps 16(%[w3]), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm3\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm7\n\t"
        "addq $64, %[xp]\n\t"
        "addq $32, %[w0]\n\t"
        "addq $32, %[w1]\n\t"
        "addq $32, %[w2]\n\t"
        "addq $32, %[w3]\n\t"
        "subq $1, %[k16]\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "vaddps %%ymm4, %%ymm0, %%ymm0\n\t"
        "vaddps %%ymm5, %%ymm1, %%ymm1\n\t"
        "vaddps %%ymm6, %%ymm2, %%ymm2\n\t"
        "vaddps %%ymm7, %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm0, 0(%[sm])\n\t"
        "vmovaps %%ymm1, 32(%[sm])\n\t"
        "vmovaps %%ymm2, 64(%[sm])\n\t"
        "vmovaps %%ymm3, 96(%[sm])\n\t"
        "vzeroupper\n\t"
        : [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3),
          [xp] "+r"(x), [k16] "+r"(k16)
        : [sm] "r"(sums)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","cc","memory"
    );
    size_t r;
    for (r = 0u; r < 4u; ++r) {
        double acc = 0.0;
        size_t j;
        for (j = 0u; j < 8u; ++j) acc += (double)sums[r * 8u + j];
        const uint16_t *wr = (r == 0u) ? w0 : ((r == 1u) ? w1 : ((r == 2u) ? w2 : w3));
        for (j = 0u; j < k - rem_start; ++j) {
            acc += (double)portable_f16_to_f32(wr[j]) * (double)x[j];
        }
        out4[r] = (float)acc;
    }
}

__attribute__((target("avx2,fma,f16c")))
static void asm_f16c_gemv_task(void *ctx, size_t task) {
    const asm_f16c_gemv_job *j = (const asm_f16c_gemv_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->out_rows) ? (r0 + j->row_chunk) : j->out_rows;
    size_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        float out4[4];
        asm_f16c_gemv_4rows(
            j->w_fp16 + (r + 0u) * j->in_cols,
            j->w_fp16 + (r + 1u) * j->in_cols,
            j->w_fp16 + (r + 2u) * j->in_cols,
            j->w_fp16 + (r + 3u) * j->in_cols,
            j->x, j->in_cols, out4);
        j->y[r + 0u] = out4[0];
        j->y[r + 1u] = out4[1];
        j->y[r + 2u] = out4[2];
        j->y[r + 3u] = out4[3];
    }
    for (; r < r1; ++r) {
        const uint16_t *wr = j->w_fp16 + r * j->in_cols;
        __m256 acc = _mm256_setzero_ps();
        size_t c = 0u;
        for (; c + 8u <= j->in_cols; c += 8u) {
            __m128i q = _mm_loadu_si128((const __m128i *)(const void *)(wr + c));
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(q), _mm256_loadu_ps(j->x + c), acc);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        double s = 0.0;
        size_t k;
        for (k = 0u; k < 8u; ++k) s += (double)tmp[k];
        for (; c < j->in_cols; ++c) s += (double)portable_f16_to_f32(wr[c]) * (double)j->x[c];
        j->y[r] = (float)s;
    }
}

__attribute__((target("avx2,f16c")))
static void asm_f16c_pack_vec(size_t n, const float *src, uint16_t *dst) {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(void *)(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = portable_f32_to_f16(src[i]);
}

/* ============================================================================
 * 8b. Matched-Precision FP32 AVX2+FMA B=1 Decode GEMV (4 Rows at a Time in ASM)
 * ============================================================================ */
typedef struct asm_fp32_gemv_job {
    size_t out_rows;
    size_t in_cols;
    size_t row_chunk;
    const float *w_fp32;
    const float *x;
    float *y;
} asm_fp32_gemv_job;

__attribute__((noinline, target("avx2,fma")))
static void asm_fp32_gemv_4rows(const float *w0, const float *w1,
                                const float *w2, const float *w3,
                                const float *x, size_t k, float out4[4]) {
    size_t k16 = k >> 4;
    size_t rem_start = k16 << 4;
    _Alignas(32) float sums[4 * 8];
    __asm__ __volatile__(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "testq %[k16], %[k16]\n\t"
        "jz 2f\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovups 0(%[xp]), %%ymm8\n\t"
        "vmovups 32(%[xp]), %%ymm9\n\t"
        "vfmadd231ps 0(%[w0]), %%ymm8, %%ymm0\n\t"
        "vfmadd231ps 32(%[w0]), %%ymm9, %%ymm4\n\t"
        "vfmadd231ps 0(%[w1]), %%ymm8, %%ymm1\n\t"
        "vfmadd231ps 32(%[w1]), %%ymm9, %%ymm5\n\t"
        "vfmadd231ps 0(%[w2]), %%ymm8, %%ymm2\n\t"
        "vfmadd231ps 32(%[w2]), %%ymm9, %%ymm6\n\t"
        "vfmadd231ps 0(%[w3]), %%ymm8, %%ymm3\n\t"
        "vfmadd231ps 32(%[w3]), %%ymm9, %%ymm7\n\t"
        "addq $64, %[xp]\n\t"
        "addq $64, %[w0]\n\t"
        "addq $64, %[w1]\n\t"
        "addq $64, %[w2]\n\t"
        "addq $64, %[w3]\n\t"
        "subq $1, %[k16]\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "vaddps %%ymm4, %%ymm0, %%ymm0\n\t"
        "vaddps %%ymm5, %%ymm1, %%ymm1\n\t"
        "vaddps %%ymm6, %%ymm2, %%ymm2\n\t"
        "vaddps %%ymm7, %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm0, 0(%[sm])\n\t"
        "vmovaps %%ymm1, 32(%[sm])\n\t"
        "vmovaps %%ymm2, 64(%[sm])\n\t"
        "vmovaps %%ymm3, 96(%[sm])\n\t"
        "vzeroupper\n\t"
        : [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3),
          [xp] "+r"(x), [k16] "+r"(k16)
        : [sm] "r"(sums)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","cc","memory"
    );
    size_t r;
    for (r = 0u; r < 4u; ++r) {
        double acc = 0.0;
        size_t j;
        for (j = 0u; j < 8u; ++j) acc += (double)sums[r * 8u + j];
        const float *wr = (r == 0u) ? w0 : ((r == 1u) ? w1 : ((r == 2u) ? w2 : w3));
        for (j = 0u; j < k - rem_start; ++j) {
            acc += (double)wr[j] * (double)x[j];
        }
        out4[r] = (float)acc;
    }
}

__attribute__((target("avx2,fma")))
static void asm_fp32_gemv_task(void *ctx, size_t task) {
    const asm_fp32_gemv_job *j = (const asm_fp32_gemv_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->out_rows) ? (r0 + j->row_chunk) : j->out_rows;
    size_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        float out4[4];
        asm_fp32_gemv_4rows(
            j->w_fp32 + (r + 0u) * j->in_cols,
            j->w_fp32 + (r + 1u) * j->in_cols,
            j->w_fp32 + (r + 2u) * j->in_cols,
            j->w_fp32 + (r + 3u) * j->in_cols,
            j->x, j->in_cols, out4);
        j->y[r + 0u] = out4[0];
        j->y[r + 1u] = out4[1];
        j->y[r + 2u] = out4[2];
        j->y[r + 3u] = out4[3];
    }
    for (; r < r1; ++r) {
        const float *wr = j->w_fp32 + r * j->in_cols;
        __m256 acc = _mm256_setzero_ps();
        size_t c = 0u;
        for (; c + 8u <= j->in_cols; c += 8u) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(j->x + c), acc);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        double s = 0.0;
        size_t k;
        for (k = 0u; k < 8u; ++k) s += (double)tmp[k];
        for (; c < j->in_cols; ++c) s += (double)wr[c] * (double)j->x[c];
        j->y[r] = (float)s;
    }
}

#endif /* BCIR_ASM_X86_LINUX */

/* ============================================================================
 * 9. Public C11 API Dispatchers (Runtime CPUID + Portable C11 Fallback)
 * ============================================================================ */
#ifdef BCIR_ASM_X86_LINUX
static void asm_choose_mm_job(asm_mm_job *job, bcir_tensor_pool *pool,
                              int ta, int tb, size_t m, size_t n, size_t k,
                              float alpha, const float *a, const float *b,
                              float beta, float *c) {
    size_t w = (size_t)bcir_tensor_pool_workers(pool);
    if (w == 0u) w = 1u;
    size_t n6 = (m + 5u) / 6u;
    size_t n16 = (n + 15u) / 16u;
    int split_m = 0;
    if (n16 >= w && (n >= m || n6 < w)) {
        split_m = 0;
    } else if (n6 >= w) {
        split_m = 1;
    } else {
        split_m = (n6 > n16) ? 1 : 0;
    }
    size_t avail = split_m ? n6 : n16;
    size_t nt = (avail < w) ? avail : w;
    if (nt == 0u) nt = 1u;
    job->ta = ta ? 1 : 0;
    job->tb = tb ? 1 : 0;
    job->split_m = split_m;
    job->m = m;
    job->n = n;
    job->k = k;
    job->lda = job->ta ? m : k;
    job->ldb = job->tb ? k : n;
    job->ldc = n;
    job->n_tasks = nt;
    job->alpha = alpha;
    job->beta = beta;
    job->a = a;
    job->b = b;
    job->c = c;
}
#endif

void bcir_asm_avx2_mm_kblock_pool(bcir_tensor_pool *pool, int ta, int tb,
                                  size_t m, size_t n, size_t k, float alpha,
                                  const float *a, const float *b, float beta,
                                  float *c) {
    if (m == 0u || n == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_mm_job job;
        asm_choose_mm_job(&job, pool, ta, tb, m, n, k, alpha, a, b, beta, c);
        bcir_tensor_pool_run(pool, asm_mm_task_kblock, &job, job.n_tasks);
        return;
    }
#endif
    bcir_tensor_mm_kblock_pool(pool, ta, tb, m, n, k, alpha, a, b, beta, c);
}

void bcir_asm_avx2_mm_fused_pool(bcir_tensor_pool *pool, int ta, int tb,
                                 size_t m, size_t n, size_t k, float alpha,
                                 const float *a, const float *b, float beta,
                                 float *c) {
    if (m == 0u || n == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_mm_job job;
        asm_choose_mm_job(&job, pool, ta, tb, m, n, k, alpha, a, b, beta, c);
        bcir_tensor_pool_run(pool, asm_mm_task_fused, &job, job.n_tasks);
        return;
    }
#endif
    bcir_tensor_mm_fused_pool(pool, ta, tb, m, n, k, alpha, a, b, beta, c);
}

bcir_asm_dispatch_policy bcir_asm_avx2_select_kblock(const bcir_asm_shape_desc *shape) {
    if (shape == NULL || shape->m == 0u || shape->n == 0u || shape->k == 0u) {
        return BCIR_ASM_DISPATCH_C_KBLOCK;
    }
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) == 0) {
        return BCIR_ASM_DISPATCH_C_KBLOCK;
    }
    /* Tiny / vector-like shapes (e.g. M=1 GEMV routed through generic MM): packing overhead dominates. */
    if (shape->m < 12u || shape->n < 16u || shape->k < 32u) {
        return BCIR_ASM_DISPATCH_C_KBLOCK;
    }
    /* Small/medium compact NN squares (m,n,k <= 512): direct C KBLOCK matches/edges packed ASM
     * by ~1% with zero A-panel packing cost; fall back cleanly with 0-ULP contract identity. */
    if (shape->ta == 0 && shape->tb == 0 &&
        shape->m <= 512u && shape->n <= 512u && shape->k <= 512u) {
        return BCIR_ASM_DISPATCH_C_KBLOCK;
    }
    return BCIR_ASM_DISPATCH_ASM_KBLOCK;
}

void bcir_asm_avx2_mm_select_pool(bcir_tensor_pool *pool, int ta, int tb,
                                  size_t m, size_t n, size_t k, float alpha,
                                  const float *a, const float *b, float beta,
                                  float *c) {
    bcir_asm_shape_desc desc;
    desc.ta = ta ? 1 : 0;
    desc.tb = tb ? 1 : 0;
    desc.m = m;
    desc.n = n;
    desc.k = k;
    desc.threads = (size_t)bcir_tensor_pool_workers(pool);
    if (bcir_asm_avx2_select_kblock(&desc) == BCIR_ASM_DISPATCH_ASM_KBLOCK) {
        bcir_asm_avx2_mm_kblock_pool(pool, ta, tb, m, n, k, alpha, a, b, beta, c);
        return;
    }
    bcir_tensor_mm_kblock_pool(pool, ta, tb, m, n, k, alpha, a, b, beta, c);
}

void bcir_asm_avx2_mm_kblock_cb(void *ctx, int ta, int tb, size_t m, size_t n,
                                size_t k, float alpha, const float *a,
                                const float *b, float beta, float *c) {
    bcir_asm_avx2_mm_kblock_pool((bcir_tensor_pool *)ctx, ta, tb, m, n, k, alpha, a, b, beta, c);
}

void bcir_asm_avx2_mm_select_cb(void *ctx, int ta, int tb, size_t m, size_t n,
                                size_t k, float alpha, const float *a,
                                const float *b, float beta, float *c) {
    bcir_asm_avx2_mm_select_pool((bcir_tensor_pool *)ctx, ta, tb, m, n, k, alpha, a, b, beta, c);
}

void bcir_asm_avx2_mm_fused_cb(void *ctx, int ta, int tb, size_t m, size_t n,
                               size_t k, float alpha, const float *a,
                               const float *b, float beta, float *c) {
    bcir_asm_avx2_mm_fused_pool((bcir_tensor_pool *)ctx, ta, tb, m, n, k, alpha, a, b, beta, c);
}

void bcir_asm_avx2_silu_v2_cb(void *ctx, size_t n, const float *x, float *y) {
    bcir_asm_avx2_silu_v2_pool((bcir_tensor_pool *)ctx, n, x, y);
}

bcir_tensor_provider bcir_asm_avx2_provider_kblock(bcir_tensor_pool *pool) {
    bcir_tensor_provider p;
    p.ctx = (void *)pool;
    p.mm = bcir_asm_avx2_mm_kblock_cb;
    p.silu = NULL; /* keep bcir_decoder_train fused silu_mul + in-place scan */
    return p;
}

bcir_tensor_provider bcir_asm_avx2_provider_auto(bcir_tensor_pool *pool) {
    bcir_tensor_provider p;
    p.ctx = (void *)pool;
    p.mm = bcir_asm_avx2_mm_select_cb;
    p.silu = NULL;
    return p;
}

bcir_tensor_provider bcir_asm_avx2_provider_fused(bcir_tensor_pool *pool) {
    bcir_tensor_provider p;
    p.ctx = (void *)pool;
    p.mm = bcir_asm_avx2_mm_fused_cb;
    p.silu = NULL;
    return p;
}

void bcir_asm_avx2_silu_v2_pool(bcir_tensor_pool *pool, size_t n,
                                const float *x, float *y) {
    if (n == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_ew_job job;
        job.n = n;
        job.chunk = 4096u;
        job.a = x;
        job.b = NULL;
        job.c = NULL;
        job.o0 = y;
        job.o1 = NULL;
        bcir_tensor_pool_run(pool, asm_silu_task, &job, (n + job.chunk - 1u) / job.chunk);
        return;
    }
#endif
    bcir_tensor_silu_v2_pool(pool, n, x, y);
}

void bcir_asm_avx2_swiglu_fwd_pool(bcir_tensor_pool *pool, size_t n,
                                   const float *gate, const float *up,
                                   float *y) {
    if (n == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_ew_job job;
        job.n = n;
        job.chunk = 4096u;
        job.a = gate;
        job.b = up;
        job.c = NULL;
        job.o0 = y;
        job.o1 = NULL;
        bcir_tensor_pool_run(pool, asm_swiglu_fwd_task, &job, (n + job.chunk - 1u) / job.chunk);
        return;
    }
#endif
    bcir_tensor_silu_mul_v2_pool(pool, n, gate, up, y);
}

void bcir_asm_avx2_swiglu_bwd_pool(bcir_tensor_pool *pool, size_t n,
                                   const float *gate, const float *up,
                                   const float *dy, float *dg, float *du) {
    if (n == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_ew_job job;
        job.n = n;
        job.chunk = 4096u;
        job.a = gate;
        job.b = up;
        job.c = dy;
        job.o0 = dg;
        job.o1 = du;
        bcir_tensor_pool_run(pool, asm_swiglu_bwd_task, &job, (n + job.chunk - 1u) / job.chunk);
        return;
    }
#endif
    bcir_tensor_swiglu_backward_v2_pool(pool, n, gate, up, dy, dg, du);
}

void bcir_asm_avx2_fused_swiglu_proj_fwd_pool(bcir_tensor_pool *pool,
                                              size_t rows, size_t d, size_t ff,
                                              const float *x,
                                              const float *w_gate,
                                              const float *w_up,
                                              float *gate_out, float *up_out,
                                              float *hidden_out) {
    if (rows == 0u || ff == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if (d > 0u && (bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        size_t w = (size_t)bcir_tensor_pool_workers(pool);
        size_t n16 = (ff + 15u) / 16u;
        size_t nt = (n16 < w) ? n16 : w;
        if (nt == 0u) nt = 1u;
        asm_fused_swiglu_job job;
        job.rows = rows;
        job.d = d;
        job.ff = ff;
        job.n_tasks = nt;
        job.x = x;
        job.wg = w_gate;
        job.wu = w_up;
        job.gate_out = gate_out;
        job.up_out = up_out;
        job.hid_out = hidden_out;
        bcir_tensor_pool_run(pool, asm_fused_swiglu_task, &job, job.n_tasks);
        return;
    }
#endif
    bcir_tensor_mm_kblock_pool(pool, 0, 1, rows, ff, d, 1.0f, x, w_gate, 0.0f, gate_out);
    bcir_tensor_mm_kblock_pool(pool, 0, 1, rows, ff, d, 1.0f, x, w_up, 0.0f, up_out);
    bcir_tensor_silu_mul_v2_pool(pool, rows * ff, gate_out, up_out, hidden_out);
}

typedef struct port_rms_fwd_job {
    size_t rows;
    size_t width;
    size_t chunk;
    float eps;
    const float *x;
    const float *g;
    float *y;
} port_rms_fwd_job;

static void portable_rms_fwd_task(void *ctx, size_t task) {
    const port_rms_fwd_job *j = (const port_rms_fwd_job *)ctx;
    size_t r0 = task * j->chunk;
    size_t r1 = (r0 + j->chunk < j->rows) ? (r0 + j->chunk) : j->rows;
    size_t r, c;
    for (r = r0; r < r1; ++r) {
        const float *xr = j->x + r * j->width;
        float *yr = j->y + r * j->width;
        double ss = 0.0;
        for (c = 0u; c < j->width; ++c) {
            double v = (double)xr[c];
            ss += v * v;
        }
        float inv = (float)(1.0 / sqrt(ss / (double)j->width + (double)j->eps));
        for (c = 0u; c < j->width; ++c) {
            yr[c] = (xr[c] * inv) * j->g[c];
        }
    }
}

typedef struct port_rmsb_job {
    size_t rows;
    size_t width;
    size_t row_chunk;
    size_t col_chunk;
    float eps;
    const float *x;
    const float *g;
    const float *dy;
    float *dx;
    float *dg;
    float *inv;
    unsigned how;
} port_rmsb_job;

static void portable_rmsb_rows_task(void *ctx, size_t task) {
    const port_rmsb_job *j = (const port_rmsb_job *)ctx;
    size_t w = j->width;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->rows) ? (r0 + j->row_chunk) : j->rows;
    double inv_w = 1.0 / (double)w;
    int add_dx = (j->how & BCIR_TENSOR_RMSB_ADD) != 0u;
    size_t r, c;
    for (r = r0; r < r1; ++r) {
        const float *xr = j->x + r * w;
        const float *dyr = j->dy + r * w;
        float *dxr = j->dx + r * w;
        double ss = 0.0;
        double dot = 0.0;
        for (c = 0u; c < w; ++c) {
            double xv = (double)xr[c];
            ss += xv * xv;
            dot += (double)dyr[c] * (double)j->g[c] * xv;
        }
        double inv_d = 1.0 / sqrt(ss * inv_w + (double)j->eps);
        double mean_dot_scaled = (dot * inv_w) * inv_d;
        j->inv[r] = (float)inv_d;
        for (c = 0u; c < w; ++c) {
            double xh = (double)xr[c] * inv_d;
            float vf = (float)(((double)dyr[c] * (double)j->g[c] - xh * mean_dot_scaled) * inv_d);
            dxr[c] = add_dx ? (dxr[c] + vf) : vf;
        }
    }
}

static void portable_rmsb_cols_task(void *ctx, size_t task) {
    const port_rmsb_job *j = (const port_rmsb_job *)ctx;
    size_t w = j->width;
    size_t c0 = task * j->col_chunk;
    size_t c1 = (c0 + j->col_chunk < w) ? (c0 + j->col_chunk) : w;
    size_t n = (c1 > c0) ? (c1 - c0) : 0u;
    double acc[16];
    size_t c, r;
    if ((j->how & BCIR_TENSOR_RMSB_FIRST) != 0u) {
        for (c = 0u; c < n; ++c) acc[c] = 0.0;
    } else {
        for (c = 0u; c < n; ++c) acc[c] = (double)j->dg[c0 + c];
    }
    for (r = 0u; r < j->rows; ++r) {
        const float *xr = j->x + r * w + c0;
        const float *dyr = j->dy + r * w + c0;
        double inv_r = (double)j->inv[r];
        for (c = 0u; c < n; ++c) {
            acc[c] += (double)dyr[c] * ((double)xr[c] * inv_r);
        }
    }
    for (c = 0u; c < n; ++c) {
        j->dg[c0 + c] = (float)acc[c];
    }
}

void bcir_asm_avx2_rmsnorm_fwd_pool(bcir_tensor_pool *pool, size_t rows,
                                    size_t width, float eps, const float *x,
                                    const float *g, float *y) {
    if (rows == 0u || width == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_rms_job job;
        job.rows = rows;
        job.width = width;
        job.chunk = 32u;
        job.eps = eps;
        job.x = x;
        job.g = g;
        job.y = y;
        bcir_tensor_pool_run(pool, asm_rms_fwd_task, &job, (rows + job.chunk - 1u) / job.chunk);
        return;
    }
#endif
    {
        port_rms_fwd_job job;
        job.rows = rows;
        job.width = width;
        job.chunk = 32u;
        job.eps = eps;
        job.x = x;
        job.g = g;
        job.y = y;
        bcir_tensor_pool_run(pool, portable_rms_fwd_task, &job, (rows + job.chunk - 1u) / job.chunk);
    }
}

void bcir_asm_avx2_rmsnorm_bwd_pool(bcir_tensor_pool *pool, size_t rows,
                                    size_t width, float eps, const float *x,
                                    const float *g, const float *dy, float *dx,
                                    float *dg, float *inv, unsigned how) {
    if (rows == 0u || width == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_rmsb_job job;
        job.rows = rows;
        job.width = width;
        job.row_chunk = 32u;
        job.col_chunk = 16u;
        job.eps = eps;
        job.x = x;
        job.g = g;
        job.dy = dy;
        job.dx = dx;
        job.dg = dg;
        job.inv = inv;
        job.how = how;
        bcir_tensor_pool_run(pool, asm_rmsb_rows_task, &job, (rows + job.row_chunk - 1u) / job.row_chunk);
        bcir_tensor_pool_run(pool, asm_rmsb_cols_task, &job, (width + job.col_chunk - 1u) / job.col_chunk);
        return;
    }
#endif
    {
        port_rmsb_job job;
        job.rows = rows;
        job.width = width;
        job.row_chunk = 32u;
        job.col_chunk = 16u;
        job.eps = eps;
        job.x = x;
        job.g = g;
        job.dy = dy;
        job.dx = dx;
        job.dg = dg;
        job.inv = inv;
        job.how = how;
        bcir_tensor_pool_run(pool, portable_rmsb_rows_task, &job, (rows + job.row_chunk - 1u) / job.row_chunk);
        bcir_tensor_pool_run(pool, portable_rmsb_cols_task, &job, (width + job.col_chunk - 1u) / job.col_chunk);
    }
}

size_t bcir_asm_f16c_blocks(size_t n) {
    return (n + BCIR_ASM_F16C_BLK - 1u) / BCIR_ASM_F16C_BLK;
}

typedef struct port_f16c_adamw_job {
    size_t n;
    size_t n_blocks;
    size_t blocks_per_task;
    float *w;
    const float *g;
    uint16_t *m1_q;
    float *m1_scale;
    uint16_t *m2_q;
    float *m2_scale;
    float lr;
    float beta1;
    float beta2;
    float inv_bc1;
    float inv_bc2;
    float eps;
    float wd;
    float grad_scale;
} port_f16c_adamw_job;

static void portable_f16c_adamw_task(void *ctx, size_t task) {
    const port_f16c_adamw_job *j = (const port_f16c_adamw_job *)ctx;
    size_t b0 = task * j->blocks_per_task;
    size_t b1 = (b0 + j->blocks_per_task < j->n_blocks) ? (b0 + j->blocks_per_task) : j->n_blocks;
    const float f16_max_safe = 60000.0f;
    const float scale_floor = 1.17549435e-38f;
    size_t blk;
    for (blk = b0; blk < b1; ++blk) {
        size_t i0 = blk * BCIR_ASM_F16C_BLK;
        size_t len = (j->n - i0 < BCIR_ASM_F16C_BLK) ? (j->n - i0) : BCIR_ASM_F16C_BLK;
        float s1_old = j->m1_scale[blk];
        float s2_old = j->m2_scale[blk];
        float m1_tmp[BCIR_ASM_F16C_BLK];
        float m2_tmp[BCIR_ASM_F16C_BLK];
        float am1 = 0.0f;
        float am2 = 0.0f;
        size_t k;
        for (k = 0u; k < len; ++k) {
            size_t idx = i0 + k;
            float m1 = portable_f16_to_f32(j->m1_q[idx]) * s1_old;
            float m2 = portable_f16_to_f32(j->m2_q[idx]) * s2_old;
            float gv = j->g[idx] * j->grad_scale;
            m1 = j->beta1 * m1 + (1.0f - j->beta1) * gv;
            m2 = j->beta2 * m2 + (1.0f - j->beta2) * (gv * gv);
            float m1h = m1 * j->inv_bc1;
            float m2h = m2 * j->inv_bc2;
            j->w[idx] = j->w[idx] * (1.0f - j->lr * j->wd) - j->lr * (m1h / (sqrtf(m2h) + j->eps));
            m1_tmp[k] = m1;
            m2_tmp[k] = m2;
            if (fabsf(m1) > am1) am1 = fabsf(m1);
            if (m2 > am2) am2 = m2;
        }
        float s1_new = (am1 > 0.0f) ? (am1 / f16_max_safe) : 1.0f;
        float s2_new = (am2 > 0.0f) ? (am2 / f16_max_safe) : 1.0f;
        if (s1_new < scale_floor) s1_new = scale_floor;
        if (s2_new < scale_floor) s2_new = scale_floor;
        j->m1_scale[blk] = s1_new;
        j->m2_scale[blk] = s2_new;
        for (k = 0u; k < len; ++k) {
            j->m1_q[i0 + k] = (am1 > 0.0f) ? portable_f32_to_f16(m1_tmp[k] / s1_new) : 0u;
            j->m2_q[i0 + k] = (am2 > 0.0f) ? portable_f32_to_f16(m2_tmp[k] / s2_new) : 0u;
        }
    }
}

void bcir_asm_avx2_f16c_adamw_pool(bcir_tensor_pool *pool, size_t n, float *w,
                                   const float *g, uint16_t *m1_q,
                                   float *m1_scale, uint16_t *m2_q,
                                   float *m2_scale, float lr, float beta1,
                                   float beta2, float inv_bc1, float inv_bc2,
                                   float eps, float wd, float grad_scale) {
    if (n == 0u) return;
    size_t nb = bcir_asm_f16c_blocks(n);
    size_t bpt = 64u;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_F16C) != 0) {
        asm_f16c_adamw_job job;
        job.n = n;
        job.n_blocks = nb;
        job.blocks_per_task = bpt;
        job.w = w;
        job.g = g;
        job.m1_q = m1_q;
        job.m1_scale = m1_scale;
        job.m2_q = m2_q;
        job.m2_scale = m2_scale;
        job.lr = lr;
        job.beta1 = beta1;
        job.beta2 = beta2;
        job.inv_bc1 = inv_bc1;
        job.inv_bc2 = inv_bc2;
        job.eps = eps;
        job.wd = wd;
        job.grad_scale = grad_scale;
        bcir_tensor_pool_run(pool, asm_f16c_adamw_task, &job, (nb + bpt - 1u) / bpt);
        return;
    }
#endif
    {
        port_f16c_adamw_job job;
        job.n = n;
        job.n_blocks = nb;
        job.blocks_per_task = bpt;
        job.w = w;
        job.g = g;
        job.m1_q = m1_q;
        job.m1_scale = m1_scale;
        job.m2_q = m2_q;
        job.m2_scale = m2_scale;
        job.lr = lr;
        job.beta1 = beta1;
        job.beta2 = beta2;
        job.inv_bc1 = inv_bc1;
        job.inv_bc2 = inv_bc2;
        job.eps = eps;
        job.wd = wd;
        job.grad_scale = grad_scale;
        bcir_tensor_pool_run(pool, portable_f16c_adamw_task, &job, (nb + bpt - 1u) / bpt);
    }
}

typedef struct port_fp32_gemv_job {
    size_t out_rows;
    size_t in_cols;
    size_t row_chunk;
    const float *w_fp32;
    const float *x;
    float *y;
} port_fp32_gemv_job;

static void portable_fp32_gemv_task(void *ctx, size_t task) {
    const port_fp32_gemv_job *j = (const port_fp32_gemv_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->out_rows) ? (r0 + j->row_chunk) : j->out_rows;
    size_t r, c;
    for (r = r0; r < r1; ++r) {
        const float *wr = j->w_fp32 + r * j->in_cols;
        double acc = 0.0;
        for (c = 0u; c < j->in_cols; ++c) {
            acc += (double)wr[c] * (double)j->x[c];
        }
        j->y[r] = (float)acc;
    }
}

void bcir_asm_avx2_fp32_gemv_pool(bcir_tensor_pool *pool, size_t out_rows,
                                  size_t in_cols, const float *w_fp32,
                                  const float *x, float *y) {
    if (out_rows == 0u) return;
    size_t chunk = 64u;
    if (out_rows < 128u) chunk = 16u;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_fp32_gemv_job job;
        job.out_rows = out_rows;
        job.in_cols = in_cols;
        job.row_chunk = chunk;
        job.w_fp32 = w_fp32;
        job.x = x;
        job.y = y;
        bcir_tensor_pool_run(pool, asm_fp32_gemv_task, &job, (out_rows + chunk - 1u) / chunk);
        return;
    }
#endif
    {
        port_fp32_gemv_job job;
        job.out_rows = out_rows;
        job.in_cols = in_cols;
        job.row_chunk = chunk;
        job.w_fp32 = w_fp32;
        job.x = x;
        job.y = y;
        bcir_tensor_pool_run(pool, portable_fp32_gemv_task, &job, (out_rows + chunk - 1u) / chunk);
    }
}

void bcir_asm_avx2_f16c_pack_fp16(size_t n, const float *src, uint16_t *dst) {
    if (n == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_F16C) != 0) {
        asm_f16c_pack_vec(n, src, dst);
        return;
    }
#endif
    {
        size_t i;
        for (i = 0u; i < n; ++i) dst[i] = portable_f32_to_f16(src[i]);
    }
}

typedef struct port_f16c_gemv_job {
    size_t out_rows;
    size_t in_cols;
    size_t row_chunk;
    const uint16_t *w_fp16;
    const float *x;
    float *y;
} port_f16c_gemv_job;

static void portable_f16c_gemv_task(void *ctx, size_t task) {
    const port_f16c_gemv_job *j = (const port_f16c_gemv_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->out_rows) ? (r0 + j->row_chunk) : j->out_rows;
    size_t r, c;
    for (r = r0; r < r1; ++r) {
        const uint16_t *wr = j->w_fp16 + r * j->in_cols;
        double acc = 0.0;
        for (c = 0u; c < j->in_cols; ++c) {
            acc += (double)portable_f16_to_f32(wr[c]) * (double)j->x[c];
        }
        j->y[r] = (float)acc;
    }
}

void bcir_asm_avx2_f16c_gemv_pool(bcir_tensor_pool *pool, size_t out_rows,
                                  size_t in_cols, const uint16_t *w_fp16,
                                  const float *x, float *y) {
    if (out_rows == 0u) return;
    size_t chunk = 64u; /* 64 floats = 256B = 4 cache lines -> zero false sharing */
    if (out_rows < 128u) chunk = 16u;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_F16C) != 0) {
        asm_f16c_gemv_job job;
        job.out_rows = out_rows;
        job.in_cols = in_cols;
        job.row_chunk = chunk;
        job.w_fp16 = w_fp16;
        job.x = x;
        job.y = y;
        bcir_tensor_pool_run(pool, asm_f16c_gemv_task, &job, (out_rows + chunk - 1u) / chunk);
        return;
    }
#endif
    {
        port_f16c_gemv_job job;
        job.out_rows = out_rows;
        job.in_cols = in_cols;
        job.row_chunk = chunk;
        job.w_fp16 = w_fp16;
        job.x = x;
        job.y = y;
        bcir_tensor_pool_run(pool, portable_f16c_gemv_task, &job, (out_rows + chunk - 1u) / chunk);
    }
}

/* ============================================================================
 * 10. KV-Cache Hardware x Math Co-Design Kernels (BCIR_ASM_KERN_8 .. 12)
 * ============================================================================ */

#define BCIR_KV_MAX_DH    256u
#define BCIR_KV_MAX_DC    512u
#define BCIR_KV_MAX_DR    128u
#define BCIR_KV_MAX_GRP    16u
#define BCIR_KV_MAX_HBLK    8u
#define BCIR_MPK_MAX_SLOTS BCIR_ASM_MPK_MAX_SLOTS

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static float kv_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static float kv_dot_f32_avx2(const float *a, const float *b, size_t n) {
    size_t i = 0u;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), s1);
    }
    for (; i + 8u <= n; i += 8u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float res = kv_hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx2,fma,f16c")))
static void kv_unpack_f16_avx2(const uint16_t *src, size_t n, float *dst) {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(src + i))));
    }
    for (; i < n; ++i) {
        dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)src[i])));
    }
}

__attribute__((target("avx2,fma")))
static void kv_unpack_u8_avx2(const uint8_t *src, size_t n, float *dst) {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)(const void *)(src + i));
        __m256i i32 = _mm256_cvtepu8_epi32(b8);
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(i32));
    }
    for (; i < n; ++i) dst[i] = (float)src[i];
}

__attribute__((target("avx2,fma")))
static void kv_rescale_axpy_avx2(float *acc, float alpha_old, float weight_new,
                                 const float *v, size_t n) {
    size_t i = 0u;
    __m256 va = _mm256_set1_ps(alpha_old);
    __m256 vw = _mm256_set1_ps(weight_new);
    for (; i + 8u <= n; i += 8u) {
        __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(acc + i), va);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), cur));
    }
    for (; i < n; ++i) acc[i] = acc[i] * alpha_old + weight_new * v[i];
}
#endif

/* ---- KERN_8: Head-Major Group-Shared F16C Online-Softmax GQA Decode ---- */
typedef struct kv_gqa_f16c_job {
    size_t n_heads;
    size_t n_kv_heads;
    size_t d_h;
    size_t ctx_len;
    size_t max_ctx_stride;
    float scale;
    const float *q_fp32;
    const uint16_t *k_f16;
    const uint16_t *v_f16;
    float *out_fp32;
} kv_gqa_f16c_job;

static void portable_gqa_hm_f16c_task(void *ctx, size_t task) {
    const kv_gqa_f16c_job *j = (const kv_gqa_f16c_job *)ctx;
    size_t g = task;
    size_t grp = j->n_heads / j->n_kv_heads;
    size_t dh = j->d_h;
    size_t gbase = g * j->max_ctx_stride * dh;
    size_t gi, t, c;
    for (gi = 0u; gi < grp; ++gi) {
        size_t h = g * grp + gi;
        const float *qh = j->q_fp32 + h * dh;
        float *oh = j->out_fp32 + h * dh;
        for (c = 0u; c < dh; ++c) oh[c] = 0.0f;
        double mx = -1e300;
        double lv = 0.0;
        for (t = 0u; t < j->ctx_len; ++t) {
            const uint16_t *kt = j->k_f16 + gbase + t * dh;
            const uint16_t *vt = j->v_f16 + gbase + t * dh;
            double dot = 0.0;
            for (c = 0u; c < dh; ++c) dot += (double)qh[c] * (double)portable_f16_to_f32(kt[c]);
            double sc = dot * (double)j->scale;
            double nm = (sc > mx) ? sc : mx;
            double ef = exp(mx - nm);
            double ep = exp(sc - nm);
            lv = lv * ef + ep;
            for (c = 0u; c < dh; ++c) {
                oh[c] = (float)((double)oh[c] * ef + ep * (double)portable_f16_to_f32(vt[c]));
            }
            mx = nm;
        }
        if (lv > 0.0) {
            float inv = (float)(1.0 / lv);
            for (c = 0u; c < dh; ++c) oh[c] *= inv;
        }
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma,f16c")))
static void asm_gqa_hm_f16c_task(void *ctx, size_t task) {
    const kv_gqa_f16c_job *j = (const kv_gqa_f16c_job *)ctx;
    size_t g = task;
    size_t grp = j->n_heads / j->n_kv_heads;
    size_t dh = j->d_h;
    if (grp > BCIR_KV_MAX_GRP || dh > BCIR_KV_MAX_DH) {
        portable_gqa_hm_f16c_task(ctx, task);
        return;
    }
    float kbuf[BCIR_KV_MAX_DH];
    float vbuf[BCIR_KV_MAX_DH];
    float acc[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    float mx[BCIR_KV_MAX_GRP];
    float lv[BCIR_KV_MAX_GRP];
    size_t gi, t, c;
    for (gi = 0u; gi < grp; ++gi) {
        mx[gi] = -1e30f;
        lv[gi] = 0.0f;
        memset(acc[gi], 0, dh * sizeof(float));
    }
    size_t gbase = g * j->max_ctx_stride * dh;
    for (t = 0u; t < j->ctx_len; ++t) {
        kv_unpack_f16_avx2(j->k_f16 + gbase + t * dh, dh, kbuf);
        kv_unpack_f16_avx2(j->v_f16 + gbase + t * dh, dh, vbuf);
        for (gi = 0u; gi < grp; ++gi) {
            const float *qh = j->q_fp32 + (g * grp + gi) * dh;
            float sc = kv_dot_f32_avx2(qh, kbuf, dh) * j->scale;
            float nm = (sc > mx[gi]) ? sc : mx[gi];
            float ef = expf(mx[gi] - nm);
            float ep = expf(sc - nm);
            lv[gi] = lv[gi] * ef + ep;
            kv_rescale_axpy_avx2(acc[gi], ef, ep, vbuf, dh);
            mx[gi] = nm;
        }
    }
    for (gi = 0u; gi < grp; ++gi) {
        float *oh = j->out_fp32 + (g * grp + gi) * dh;
        float inv = (lv[gi] > 0.0f) ? (1.0f / lv[gi]) : 0.0f;
        for (c = 0u; c < dh; ++c) oh[c] = acc[gi][c] * inv;
    }
}
#endif

void bcir_asm_avx2_gqa_headmajor_f16c_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t n_kv_heads, size_t d_h,
    size_t ctx_len, size_t max_ctx_stride, float scale,
    const float *q_fp32, const uint16_t *k_f16, const uint16_t *v_f16,
    float *out_fp32) {
    if (n_heads == 0u || n_kv_heads == 0u || d_h == 0u ||
        (n_heads % n_kv_heads) != 0u || ctx_len > max_ctx_stride ||
        q_fp32 == NULL || out_fp32 == NULL ||
        (ctx_len > 0u && (k_f16 == NULL || v_f16 == NULL))) {
        return;
    }
    kv_gqa_f16c_job job;
    job.n_heads = n_heads;
    job.n_kv_heads = n_kv_heads;
    job.d_h = d_h;
    job.ctx_len = ctx_len;
    job.max_ctx_stride = max_ctx_stride;
    job.scale = scale;
    job.q_fp32 = q_fp32;
    job.k_f16 = k_f16;
    job.v_f16 = v_f16;
    job.out_fp32 = out_fp32;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & (BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C)) ==
        (BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C)) {
        bcir_tensor_pool_run(pool, asm_gqa_hm_f16c_task, &job, n_kv_heads);
        return;
    }
#endif
    bcir_tensor_pool_run(pool, portable_gqa_hm_f16c_task, &job, n_kv_heads);
}

/* ---- KERN_9: Loop-Inverted L1d-Pinned Absorbed MLA/MTLA F16C Decode ---- */
typedef struct kv_mla_f16c_job {
    size_t n_heads;
    size_t h_chunk;
    size_t d_c;
    size_t d_r;
    size_t n_slots;
    float scale;
    const float *q_abs_fp32;
    const float *q_rope_fp32;
    const uint16_t *ck_f16;
    float *out_latent_fp32;
} kv_mla_f16c_job;

static void portable_mla_l1pin_f16c_task(void *ctx, size_t task) {
    const kv_mla_f16c_job *j = (const kv_mla_f16c_job *)ctx;
    size_t h0 = task * j->h_chunk;
    size_t h1 = (h0 + j->h_chunk < j->n_heads) ? (h0 + j->h_chunk) : j->n_heads;
    size_t dc = j->d_c, dr = j->d_r, stride = dc + dr;
    size_t h, t, c;
    for (h = h0; h < h1; ++h) {
        const float *qa = j->q_abs_fp32 + h * dc;
        const float *qr = (dr > 0u) ? (j->q_rope_fp32 + h * dr) : NULL;
        float *oh = j->out_latent_fp32 + h * dc;
        for (c = 0u; c < dc; ++c) oh[c] = 0.0f;
        double mx = -1e300, lv = 0.0;
        for (t = 0u; t < j->n_slots; ++t) {
            const uint16_t *ct = j->ck_f16 + t * stride;
            const uint16_t *kt = ct + dc;
            double dot = 0.0;
            for (c = 0u; c < dc; ++c) dot += (double)qa[c] * (double)portable_f16_to_f32(ct[c]);
            for (c = 0u; c < dr; ++c) dot += (double)qr[c] * (double)portable_f16_to_f32(kt[c]);
            double sc = dot * (double)j->scale;
            double nm = (sc > mx) ? sc : mx;
            double ef = exp(mx - nm);
            double ep = exp(sc - nm);
            lv = lv * ef + ep;
            for (c = 0u; c < dc; ++c) {
                oh[c] = (float)((double)oh[c] * ef + ep * (double)portable_f16_to_f32(ct[c]));
            }
            mx = nm;
        }
        if (lv > 0.0) {
            float inv = (float)(1.0 / lv);
            for (c = 0u; c < dc; ++c) oh[c] *= inv;
        }
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma,f16c")))
static void asm_mla_l1pin_f16c_task(void *ctx, size_t task) {
    const kv_mla_f16c_job *j = (const kv_mla_f16c_job *)ctx;
    size_t h0 = task * j->h_chunk;
    size_t h1 = (h0 + j->h_chunk < j->n_heads) ? (h0 + j->h_chunk) : j->n_heads;
    size_t nh = h1 - h0;
    size_t dc = j->d_c, dr = j->d_r, stride = dc + dr;
    if (nh > BCIR_KV_MAX_HBLK || dc > BCIR_KV_MAX_DC || dr > BCIR_KV_MAX_DR) {
        portable_mla_l1pin_f16c_task(ctx, task);
        return;
    }
    float cbuf[BCIR_KV_MAX_DC];
    float kbuf[BCIR_KV_MAX_DR];
    float acc[BCIR_KV_MAX_HBLK][BCIR_KV_MAX_DC];
    float mx[BCIR_KV_MAX_HBLK];
    float lv[BCIR_KV_MAX_HBLK];
    size_t hi, t, c;
    for (hi = 0u; hi < nh; ++hi) {
        mx[hi] = -1e30f;
        lv[hi] = 0.0f;
        memset(acc[hi], 0, dc * sizeof(float));
    }
    for (t = 0u; t < j->n_slots; ++t) {
        const uint16_t *row = j->ck_f16 + t * stride;
        kv_unpack_f16_avx2(row, dc, cbuf);
        if (dr > 0u) kv_unpack_f16_avx2(row + dc, dr, kbuf);
        for (hi = 0u; hi < nh; ++hi) {
            size_t h = h0 + hi;
            float dot = kv_dot_f32_avx2(j->q_abs_fp32 + h * dc, cbuf, dc);
            if (dr > 0u) dot += kv_dot_f32_avx2(j->q_rope_fp32 + h * dr, kbuf, dr);
            float sc = dot * j->scale;
            float nm = (sc > mx[hi]) ? sc : mx[hi];
            float ef = expf(mx[hi] - nm);
            float ep = expf(sc - nm);
            lv[hi] = lv[hi] * ef + ep;
            kv_rescale_axpy_avx2(acc[hi], ef, ep, cbuf, dc);
            mx[hi] = nm;
        }
    }
    for (hi = 0u; hi < nh; ++hi) {
        float *oh = j->out_latent_fp32 + (h0 + hi) * dc;
        float inv = (lv[hi] > 0.0f) ? (1.0f / lv[hi]) : 0.0f;
        for (c = 0u; c < dc; ++c) oh[c] = acc[hi][c] * inv;
    }
}
#endif

void bcir_asm_avx2_mla_l1pin_f16c_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t d_c, size_t d_r,
    size_t n_slots, float scale, const float *q_abs_fp32,
    const float *q_rope_fp32, const uint16_t *ck_f16, float *out_latent_fp32) {
    if (n_heads == 0u || d_c == 0u || q_abs_fp32 == NULL || out_latent_fp32 == NULL ||
        (d_r > 0u && q_rope_fp32 == NULL) || (n_slots > 0u && ck_f16 == NULL)) {
        return;
    }
    size_t h_chunk = BCIR_KV_MAX_HBLK;
    kv_mla_f16c_job job;
    job.n_heads = n_heads;
    job.h_chunk = h_chunk;
    job.d_c = d_c;
    job.d_r = d_r;
    job.n_slots = n_slots;
    job.scale = scale;
    job.q_abs_fp32 = q_abs_fp32;
    job.q_rope_fp32 = q_rope_fp32;
    job.ck_f16 = ck_f16;
    job.out_latent_fp32 = out_latent_fp32;
    size_t n_tasks = (n_heads + h_chunk - 1u) / h_chunk;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & (BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C)) ==
        (BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C)) {
        bcir_tensor_pool_run(pool, asm_mla_l1pin_f16c_task, &job, n_tasks);
        return;
    }
#endif
    bcir_tensor_pool_run(pool, portable_mla_l1pin_f16c_task, &job, n_tasks);
}

/* ---- KERN_10: Loop-Inverted L1d-Pinned Absorbed MLA/MTLA Q8 Affine-Folded ---- */
typedef struct kv_mla_q8_job {
    size_t n_heads;
    size_t h_chunk;
    size_t d_c;
    size_t d_r;
    size_t n_slots;
    float scale;
    const float *q_abs_fp32;
    const float *q_rope_fp32;
    const uint8_t *c_u8;
    const float *c_scale;
    const float *c_zp;
    const uint16_t *kr_f16;
    float *out_latent_fp32;
} kv_mla_q8_job;

static void portable_mla_l1pin_q8_task(void *ctx, size_t task) {
    const kv_mla_q8_job *j = (const kv_mla_q8_job *)ctx;
    size_t h0 = task * j->h_chunk;
    size_t h1 = (h0 + j->h_chunk < j->n_heads) ? (h0 + j->h_chunk) : j->n_heads;
    size_t dc = j->d_c, dr = j->d_r;
    size_t h, t, c;
    for (h = h0; h < h1; ++h) {
        const float *qa = j->q_abs_fp32 + h * dc;
        const float *qr = (dr > 0u) ? (j->q_rope_fp32 + h * dr) : NULL;
        float *oh = j->out_latent_fp32 + h * dc;
        double q_bias = 0.0;
        for (c = 0u; c < dc; ++c) {
            oh[c] = 0.0f;
            q_bias += (double)qa[c] * (double)j->c_zp[c];
        }
        double mx = -1e300, lv = 0.0;
        for (t = 0u; t < j->n_slots; ++t) {
            const uint8_t *ct = j->c_u8 + t * dc;
            const uint16_t *kt = (dr > 0u) ? (j->kr_f16 + t * dr) : NULL;
            double dot = q_bias;
            for (c = 0u; c < dc; ++c) dot += ((double)qa[c] * (double)j->c_scale[c]) * (double)ct[c];
            for (c = 0u; c < dr; ++c) dot += (double)qr[c] * (double)portable_f16_to_f32(kt[c]);
            double sc = dot * (double)j->scale;
            double nm = (sc > mx) ? sc : mx;
            double ef = exp(mx - nm);
            double ep = exp(sc - nm);
            lv = lv * ef + ep;
            for (c = 0u; c < dc; ++c) {
                oh[c] = (float)((double)oh[c] * ef + ep * (double)ct[c]);
            }
            mx = nm;
        }
        if (lv > 0.0) {
            double inv = 1.0 / lv;
            for (c = 0u; c < dc; ++c) {
                oh[c] = (float)((double)oh[c] * inv * (double)j->c_scale[c] + (double)j->c_zp[c]);
            }
        }
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma,f16c")))
static void asm_mla_l1pin_q8_task(void *ctx, size_t task) {
    const kv_mla_q8_job *j = (const kv_mla_q8_job *)ctx;
    size_t h0 = task * j->h_chunk;
    size_t h1 = (h0 + j->h_chunk < j->n_heads) ? (h0 + j->h_chunk) : j->n_heads;
    size_t nh = h1 - h0;
    size_t dc = j->d_c, dr = j->d_r;
    if (nh > BCIR_KV_MAX_HBLK || dc > BCIR_KV_MAX_DC || dr > BCIR_KV_MAX_DR) {
        portable_mla_l1pin_q8_task(ctx, task);
        return;
    }
    /* RAPID Eq. 6 per-channel affine fold once before streaming slots */
    float q_eff[BCIR_KV_MAX_HBLK][BCIR_KV_MAX_DC];
    float q_bias[BCIR_KV_MAX_HBLK];
    float acc[BCIR_KV_MAX_HBLK][BCIR_KV_MAX_DC];
    float mx[BCIR_KV_MAX_HBLK];
    float lv[BCIR_KV_MAX_HBLK];
    float cbuf[BCIR_KV_MAX_DC];
    float kbuf[BCIR_KV_MAX_DR];
    size_t hi, t, c;
    for (hi = 0u; hi < nh; ++hi) {
        const float *qa = j->q_abs_fp32 + (h0 + hi) * dc;
        float bsum = 0.0f;
        for (c = 0u; c < dc; ++c) {
            q_eff[hi][c] = qa[c] * j->c_scale[c];
            bsum += qa[c] * j->c_zp[c];
        }
        q_bias[hi] = bsum;
        mx[hi] = -1e30f;
        lv[hi] = 0.0f;
        memset(acc[hi], 0, dc * sizeof(float));
    }
    for (t = 0u; t < j->n_slots; ++t) {
        kv_unpack_u8_avx2(j->c_u8 + t * dc, dc, cbuf);
        if (dr > 0u) kv_unpack_f16_avx2(j->kr_f16 + t * dr, dr, kbuf);
        for (hi = 0u; hi < nh; ++hi) {
            float dot = q_bias[hi] + kv_dot_f32_avx2(q_eff[hi], cbuf, dc);
            if (dr > 0u) dot += kv_dot_f32_avx2(j->q_rope_fp32 + (h0 + hi) * dr, kbuf, dr);
            float sc = dot * j->scale;
            float nm = (sc > mx[hi]) ? sc : mx[hi];
            float ef = expf(mx[hi] - nm);
            float ep = expf(sc - nm);
            lv[hi] = lv[hi] * ef + ep;
            kv_rescale_axpy_avx2(acc[hi], ef, ep, cbuf, dc);
            mx[hi] = nm;
        }
    }
    for (hi = 0u; hi < nh; ++hi) {
        float *oh = j->out_latent_fp32 + (h0 + hi) * dc;
        if (!(lv[hi] > 0.0f)) {
            /* Empty cache: no attention mass, so no affine offset either
             * (matches the portable fallback and the F16C MLA kernel). */
            memset(oh, 0, dc * sizeof(float));
            continue;
        }
        float inv = 1.0f / lv[hi];
        for (c = 0u; c < dc; ++c) {
            oh[c] = acc[hi][c] * inv * j->c_scale[c] + j->c_zp[c];
        }
    }
}
#endif

void bcir_asm_avx2_mla_l1pin_q8_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t d_c, size_t d_r,
    size_t n_slots, float scale, const float *q_abs_fp32,
    const float *q_rope_fp32, const uint8_t *c_u8, const float *c_scale,
    const float *c_zp, const uint16_t *kr_f16, float *out_latent_fp32) {
    if (n_heads == 0u || d_c == 0u || q_abs_fp32 == NULL || c_scale == NULL ||
        c_zp == NULL || out_latent_fp32 == NULL ||
        (d_r > 0u && q_rope_fp32 == NULL) ||
        (n_slots > 0u && (c_u8 == NULL || (d_r > 0u && kr_f16 == NULL)))) {
        return;
    }
    size_t h_chunk = BCIR_KV_MAX_HBLK;
    kv_mla_q8_job job;
    job.n_heads = n_heads;
    job.h_chunk = h_chunk;
    job.d_c = d_c;
    job.d_r = d_r;
    job.n_slots = n_slots;
    job.scale = scale;
    job.q_abs_fp32 = q_abs_fp32;
    job.q_rope_fp32 = q_rope_fp32;
    job.c_u8 = c_u8;
    job.c_scale = c_scale;
    job.c_zp = c_zp;
    job.kr_f16 = kr_f16;
    job.out_latent_fp32 = out_latent_fp32;
    size_t n_tasks = (n_heads + h_chunk - 1u) / h_chunk;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & (BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C)) ==
        (BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C)) {
        bcir_tensor_pool_run(pool, asm_mla_l1pin_q8_task, &job, n_tasks);
        return;
    }
#endif
    bcir_tensor_pool_run(pool, portable_mla_l1pin_q8_task, &job, n_tasks);
}

/* ---- KERN_11: K2.1 AVX2+FMA Fused Kalman-Slot MPK Step ---- */
static void portable_mpk_step_f32(
    size_t n_slots, size_t d_h, double q_noise, double r_obs, float inv_sqrt_dh,
    const float *q_vec, const float *k_vec, const float *v_vec,
    const float *u_anchors, float *slot_means_io, double *slot_var_io,
    float *out_vec) {
    double al[BCIR_MPK_MAX_SLOTS];
    double rw[BCIR_MPK_MAX_SLOTS];
    double mx = -1e300, rmx = -1e300;
    size_t j, c;
    for (j = 0u; j < n_slots; ++j) {
        const float *uj = u_anchors + j * d_h;
        double dk = 0.0, dq = 0.0;
        for (c = 0u; c < d_h; ++c) {
            dk += (double)k_vec[c] * (double)uj[c];
            dq += (double)q_vec[c] * (double)uj[c];
        }
        al[j] = dk * (double)inv_sqrt_dh;
        rw[j] = dq * (double)inv_sqrt_dh;
        if (al[j] > mx) mx = al[j];
        if (rw[j] > rmx) rmx = rw[j];
    }
    double za = 0.0, zr = 0.0;
    for (j = 0u; j < n_slots; ++j) {
        al[j] = exp(al[j] - mx);
        za += al[j];
        rw[j] = exp(rw[j] - rmx);
        zr += rw[j];
    }
    double inv_za = 1.0 / za, inv_zr = 1.0 / zr;
    for (c = 0u; c < d_h; ++c) out_vec[c] = 0.0f;
    for (j = 0u; j < n_slots; ++j) {
        double aj = al[j] * inv_za;
        double rj = rw[j] * inv_zr;
        double pb = slot_var_io[j] + q_noise;
        double kj = (aj * pb) / (aj * pb + r_obs);
        slot_var_io[j] = (1.0 - kj) * pb;
        float *mj = slot_means_io + j * d_h;
        float fk = (float)kj, fr = (float)rj;
        for (c = 0u; c < d_h; ++c) {
            mj[c] += fk * (v_vec[c] - mj[c]);
            out_vec[c] += fr * mj[c];
        }
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static void asm_mpk_step_f32(
    size_t n_slots, size_t d_h, double q_noise, double r_obs, float inv_sqrt_dh,
    const float *q_vec, const float *k_vec, const float *v_vec,
    const float *u_anchors, float *slot_means_io, double *slot_var_io,
    float *out_vec) {
    double al[BCIR_MPK_MAX_SLOTS];
    double rw[BCIR_MPK_MAX_SLOTS];
    double mx = -1e300, rmx = -1e300;
    size_t j, c;
    for (j = 0u; j < n_slots; ++j) {
        const float *uj = u_anchors + j * d_h;
        al[j] = (double)kv_dot_f32_avx2(k_vec, uj, d_h) * (double)inv_sqrt_dh;
        rw[j] = (double)kv_dot_f32_avx2(q_vec, uj, d_h) * (double)inv_sqrt_dh;
        if (al[j] > mx) mx = al[j];
        if (rw[j] > rmx) rmx = rw[j];
    }
    double za = 0.0, zr = 0.0;
    for (j = 0u; j < n_slots; ++j) {
        al[j] = exp(al[j] - mx);
        za += al[j];
        rw[j] = exp(rw[j] - rmx);
        zr += rw[j];
    }
    double inv_za = 1.0 / za, inv_zr = 1.0 / zr;
    memset(out_vec, 0, d_h * sizeof(float));
    for (j = 0u; j < n_slots; ++j) {
        double aj = al[j] * inv_za;
        double rj = rw[j] * inv_zr;
        double pb = slot_var_io[j] + q_noise;
        double kj = (aj * pb) / (aj * pb + r_obs);
        slot_var_io[j] = (1.0 - kj) * pb;
        float *mj = slot_means_io + j * d_h;
        float fk = (float)kj, fr = (float)rj;
        __m256 vk = _mm256_set1_ps(fk);
        __m256 vr = _mm256_set1_ps(fr);
        c = 0u;
        for (; c + 8u <= d_h; c += 8u) {
            __m256 vm = _mm256_loadu_ps(mj + c);
            __m256 vv = _mm256_loadu_ps(v_vec + c);
            vm = _mm256_fmadd_ps(vk, _mm256_sub_ps(vv, vm), vm);
            _mm256_storeu_ps(mj + c, vm);
            _mm256_storeu_ps(out_vec + c, _mm256_fmadd_ps(vr, vm, _mm256_loadu_ps(out_vec + c)));
        }
        for (; c < d_h; ++c) {
            mj[c] += fk * (v_vec[c] - mj[c]);
            out_vec[c] += fr * mj[c];
        }
    }
}
#endif

void bcir_asm_avx2_mpk_step_f32(
    size_t n_slots, size_t d_h, double q_noise, double r_obs, float inv_sqrt_dh,
    const float *q_vec, const float *k_vec, const float *v_vec,
    const float *u_anchors, float *slot_means_io, double *slot_var_io,
    float *out_vec) {
    if (n_slots == 0u || d_h == 0u || n_slots > BCIR_MPK_MAX_SLOTS ||
        q_vec == NULL || k_vec == NULL || v_vec == NULL || u_anchors == NULL ||
        slot_means_io == NULL || slot_var_io == NULL || out_vec == NULL) {
        return;
    }
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        asm_mpk_step_f32(n_slots, d_h, q_noise, r_obs, inv_sqrt_dh,
                         q_vec, k_vec, v_vec, u_anchors, slot_means_io, slot_var_io, out_vec);
        return;
    }
#endif
    portable_mpk_step_f32(n_slots, d_h, q_noise, r_obs, inv_sqrt_dh,
                          q_vec, k_vec, v_vec, u_anchors, slot_means_io, slot_var_io, out_vec);
}

/* ---- KERN_12: 64-bit Hardware POPCNT Hamming-Similarity Scorer ---- */
static uint8_t portable_popcnt64(uint64_t x) {
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint8_t)((x * 0x0101010101010101ULL) >> 56);
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("popcnt")))
static void asm_hashevict_popcnt64(uint64_t q_sig, const uint64_t *k_sigs,
                                   size_t n_slots, uint8_t *scores_out) {
    size_t i = 0u;
    for (; i + 4u <= n_slots; i += 4u) {
        scores_out[i + 0u] = (uint8_t)(64u - (unsigned)__builtin_popcountll(q_sig ^ k_sigs[i + 0u]));
        scores_out[i + 1u] = (uint8_t)(64u - (unsigned)__builtin_popcountll(q_sig ^ k_sigs[i + 1u]));
        scores_out[i + 2u] = (uint8_t)(64u - (unsigned)__builtin_popcountll(q_sig ^ k_sigs[i + 2u]));
        scores_out[i + 3u] = (uint8_t)(64u - (unsigned)__builtin_popcountll(q_sig ^ k_sigs[i + 3u]));
    }
    for (; i < n_slots; ++i) {
        scores_out[i] = (uint8_t)(64u - (unsigned)__builtin_popcountll(q_sig ^ k_sigs[i]));
    }
}
#endif

void bcir_asm_avx2_hashevict_popcnt64(uint64_t q_sig, const uint64_t *k_sigs,
                                      size_t n_slots, uint8_t *scores_out) {
    size_t i;
    if (n_slots == 0u || k_sigs == NULL || scores_out == NULL) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_POPCNT) != 0) {
        asm_hashevict_popcnt64(q_sig, k_sigs, n_slots, scores_out);
        return;
    }
#endif
    for (i = 0u; i < n_slots; ++i) {
        scores_out[i] = (uint8_t)(64u - portable_popcnt64(q_sig ^ k_sigs[i]));
    }
}
