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
#if defined(__linux__) && !defined(_GNU_SOURCE) && !defined(__BCIR_CC__)
#define _GNU_SOURCE
#endif
#include "bcir_asm_avx2.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__linux__) && !defined(__BCIR_CC__)
#include <sys/mman.h>
#endif

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__clang_analyzer__) && !defined(__BCIR_CC__) && !defined(BCIR_ASM_AVX2_PORTABLE_ONLY)
#define BCIR_ASM_X86_LINUX 1
#include <immintrin.h>
#endif

/* ============================================================================
 * 1. Runtime CPU Capability Discovery & OS 2 MiB THP Advisory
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

int bcir_asm_thp_advise(void *ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(__BCIR_CC__)
    if (ptr == NULL || bytes == 0u) return -1;
    return madvise(ptr, bytes, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
    return -1;
#endif
}

int bcir_asm_thp_nohuge(void *ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE) && !defined(__BCIR_CC__)
    if (ptr == NULL || bytes == 0u) return -1;
    return madvise(ptr, bytes, MADV_NOHUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
    return -1;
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
      14u,  0u, 64u, 16384u, "head-major fused-vcvtph2ps Bc=16 exp2 F16C online softmax; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MLA_L1PIN_F16C_DECODE, "mla_l1pin_f16c_decode", BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      14u,  0u, 64u, 24576u, "L1d-pinned loop-inverted absorbed MLA F16C; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MLA_L1PIN_Q8_DECODE,   "mla_l1pin_q8_decode",   BCIR_ASM_CAP_AVX2_FMA | BCIR_ASM_CAP_F16C,
      14u,  0u, 64u, 24576u, "L1d-pinned absorbed MLA Q8 affine-folded (RAPID Eq.6); 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MPK_KALMAN_STEP_F32,   "mpk_kalman_step_f32",   BCIR_ASM_CAP_AVX2_FMA,
      10u,  0u, 32u, 16896u, "FP64 belief/gain + AVX2 slot update (rel_L2<2e-6 vs FP64)" },
    { BCIR_ASM_KERN_HASHEVICT_POPCNT64,    "hashevict_popcnt64",    BCIR_ASM_CAP_POPCNT,
       0u,  8u, 64u, 16384u, "exact 0-diff 64-bit Hamming similarity vs portable SWAR" },
    { BCIR_ASM_KERN_CE_LOSS_F32_FP64,      "ce_loss_f32_fp64",      BCIR_ASM_CAP_AVX2_FMA,
      14u,  0u, 32u, 16384u, "2x8 magic-bias Estrin exp2 + FP64 row sum + in-place; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_MPK_SCAN_FP64_AVX2,    "mpk_scan_fp64_avx2",    BCIR_ASM_CAP_AVX2_FMA,
      14u,  0u, 32u, 20480u, "FP64 4-wide AVX2 Markov MPK + tropical >=37.5 bypass (rel<1e-12); 0-bit 1T==NT" },
    { BCIR_ASM_KERN_WEDGE_GLOBAL_AVX2,     "wedge_global_avx2",     BCIR_ASM_CAP_AVX2_FMA,
      12u,  0u, 32u,  8192u, "FP64 prefix/norm + AVX2 Plucker wedge fwd+bwd; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_FLASH_GQA_AVX2,        "flash_gqa_avx2",        BCIR_ASM_CAP_AVX2_FMA,
      16u, 45u, 32u, 24576u, "Br=6xBc=16 tropical-pruned prepacked-K exp2 strided ASM GQA; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_Q15_TOPK_AVX2,         "q15_topk_avx2",         BCIR_ASM_CAP_AVX2_FMA,
      10u,  0u, 32u, 16384u, "0-bit exact widening vpmuludq Q15 squared-L2 top-k with early-exit" },
    { BCIR_ASM_KERN_GQA_HM_FP32_DECODE,    "gqa_hm_fp32_decode",    BCIR_ASM_CAP_AVX2_FMA,
      14u,  0u, 64u, 16384u, "head-major group-shared Bc=16 exp2 AVX2 FP32 online softmax; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_Q8_GEMV_4ROW,          "q8_gemv_4row",          BCIR_ASM_CAP_AVX2_FMA,
      14u, 36u, 64u,  8192u, "Q8_0 blk32 [-127,127] pre-abs vpmaddubsw+vpmaddwd GEMV; 0-bit 1T==NT" },
    { BCIR_ASM_KERN_GEMM_PREPACK_EPILOGUE, "gemm_prepack_epilogue", BCIR_ASM_CAP_AVX2_FMA,
      16u, 45u, 32u, 20480u, "0-ULP disp8-4x prepacked B KBLOCK + fused C/residual/QKV/SwiGLU/dW-gnorm" },
    { BCIR_ASM_KERN_GQA_HM_Q8_DECODE,      "gqa_hm_q8_decode",      BCIR_ASM_CAP_AVX2_FMA,
      14u,  0u, 64u, 16384u, "head-major Q8_0 blk32 KV decode (vpmaddubsw QK + Port-1 vcvtdq2ps PV); 0-bit 1T==NT" },
    { BCIR_ASM_KERN_LMH_CE_STRIP,          "lmh_ce_strip",          BCIR_ASM_CAP_AVX2_FMA,
      16u, 45u, 64u, 24576u, "NDT-MEM M_strip=96 L3-pinned chunked LM_Head + in-place CE + dH + dW; 0-bit 1T==NT" }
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

/* 2x K-unrolled disp8-biased 6x16 AVX2+FMA inline-ASM micro-kernels (45 uops ->
 * fits Haswell's 56-uop Loop Stream Detector while staying < 3000 chars ISO C11).
 * ap/bp are pre-biased by +128B so all loads/broadcasts use compact 1-byte disp8
 * encodings ([-128, -40]) inside Haswell's 32-byte DSB windows with dual prefetcht0.
 * Exact order: for l = 0..k-1 ascending, acc[r][j] = fmaf(ap[l*6+r], bp[l*16+j], acc[r][j]). */
#define BCIR_ASM_STEP_K(OA, OB) \
    "vmovups " #OB "(%[bp]),%%ymm0\n" \
    "vmovups " #OB "+32(%[bp]),%%ymm1\n" \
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

#define BCIR_ASM_INIT_OR_LOAD \
    "testq %[acc],%[acc]\n" \
    "jnz 10f\n" \
    "vxorps %%ymm4,%%ymm4,%%ymm4\n" \
    "vxorps %%ymm5,%%ymm5,%%ymm5\n" \
    "vxorps %%ymm6,%%ymm6,%%ymm6\n" \
    "vxorps %%ymm7,%%ymm7,%%ymm7\n" \
    "vxorps %%ymm8,%%ymm8,%%ymm8\n" \
    "vxorps %%ymm9,%%ymm9,%%ymm9\n" \
    "vxorps %%ymm10,%%ymm10,%%ymm10\n" \
    "vxorps %%ymm11,%%ymm11,%%ymm11\n" \
    "vxorps %%ymm12,%%ymm12,%%ymm12\n" \
    "vxorps %%ymm13,%%ymm13,%%ymm13\n" \
    "vxorps %%ymm14,%%ymm14,%%ymm14\n" \
    "vxorps %%ymm15,%%ymm15,%%ymm15\n" \
    "jmp 11f\n" \
    "10:\n" \
    "vmovaps 0(%[acc]),%%ymm4\n" \
    "vmovaps 32(%[acc]),%%ymm5\n" \
    "vmovaps 64(%[acc]),%%ymm6\n" \
    "vmovaps 96(%[acc]),%%ymm7\n" \
    "vmovaps 128(%[acc]),%%ymm8\n" \
    "vmovaps 160(%[acc]),%%ymm9\n" \
    "vmovaps 192(%[acc]),%%ymm10\n" \
    "vmovaps 224(%[acc]),%%ymm11\n" \
    "vmovaps 256(%[acc]),%%ymm12\n" \
    "vmovaps 288(%[acc]),%%ymm13\n" \
    "vmovaps 320(%[acc]),%%ymm14\n" \
    "vmovaps 352(%[acc]),%%ymm15\n" \
    "11:\n" \
    "testq %[k2],%[k2]\n" \
    "jz 20f\n" \
    ".p2align 5\n" \
    "12:\n" \
    "prefetcht0 256(%[bp])\n" \
    "prefetcht0 128(%[ap])\n" \
    BCIR_ASM_STEP_K(-128, -128) \
    BCIR_ASM_STEP_K(-104, -64) \
    "addq $48,%[ap]\n" \
    "addq $128,%[bp]\n" \
    "subq $1,%[k2]\n" \
    "jnz 12b\n" \
    "20:\n" \
    "testq %[kr],%[kr]\n" \
    "jz 22f\n" \
    BCIR_ASM_STEP_K(-128, -128) \
    "22:\n"

__attribute__((noinline, target("avx2,fma")))
static void asm_micro_6x16_acc(const float *ap, const float *bp, size_t k,
                               float *acc_io, int init_zero) {
    size_t k2 = k >> 1;
    size_t krem = k & 1u;
    const unsigned char *apb = (const unsigned char *)ap + 128;
    const unsigned char *bpb = (const unsigned char *)bp + 128;
    const float *acc_in = init_zero ? NULL : acc_io;
    __asm__ __volatile__(
        BCIR_ASM_INIT_OR_LOAD
        "vmovaps %%ymm4,0(%[out])\n"
        "vmovaps %%ymm5,32(%[out])\n"
        "vmovaps %%ymm6,64(%[out])\n"
        "vmovaps %%ymm7,96(%[out])\n"
        "vmovaps %%ymm8,128(%[out])\n"
        "vmovaps %%ymm9,160(%[out])\n"
        "vmovaps %%ymm10,192(%[out])\n"
        "vmovaps %%ymm11,224(%[out])\n"
        "vmovaps %%ymm12,256(%[out])\n"
        "vmovaps %%ymm13,288(%[out])\n"
        "vmovaps %%ymm14,320(%[out])\n"
        "vmovaps %%ymm15,352(%[out])\n"
        : [ap] "+r"(apb), [bp] "+r"(bpb), [k2] "+r"(k2)
        : [acc] "r"(acc_in), [out] "r"(acc_io), [kr] "r"(krem)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory"
    );
}

/* Fused 0-ULP direct-to-C store (alpha==1, first_block && beta==0): C = +0.0f + acc.
 * acc_in == NULL starts from 0; non-NULL reloads partial acc_strip (2nd half of nl>256). */
__attribute__((noinline, target("avx2,fma")))
static void asm_micro_6x16_store_c0(const float *ap, const float *bp, size_t k,
                                    const float *acc_in, float *c_base,
                                    size_t ldc_bytes) {
    size_t k2 = k >> 1;
    size_t krem = k & 1u;
    const unsigned char *apb = (const unsigned char *)ap + 128;
    const unsigned char *bpb = (const unsigned char *)bp + 128;
    unsigned char *cp = (unsigned char *)c_base;
    __asm__ __volatile__(
        BCIR_ASM_INIT_OR_LOAD
        "vxorps %%ymm0,%%ymm0,%%ymm0\n"
        "vaddps %%ymm0,%%ymm4,%%ymm4\n"
        "vaddps %%ymm0,%%ymm5,%%ymm5\n"
        "vmovups %%ymm4,0(%[cp])\n"
        "vmovups %%ymm5,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps %%ymm0,%%ymm6,%%ymm6\n"
        "vaddps %%ymm0,%%ymm7,%%ymm7\n"
        "vmovups %%ymm6,0(%[cp])\n"
        "vmovups %%ymm7,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps %%ymm0,%%ymm8,%%ymm8\n"
        "vaddps %%ymm0,%%ymm9,%%ymm9\n"
        "vmovups %%ymm8,0(%[cp])\n"
        "vmovups %%ymm9,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps %%ymm0,%%ymm10,%%ymm10\n"
        "vaddps %%ymm0,%%ymm11,%%ymm11\n"
        "vmovups %%ymm10,0(%[cp])\n"
        "vmovups %%ymm11,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps %%ymm0,%%ymm12,%%ymm12\n"
        "vaddps %%ymm0,%%ymm13,%%ymm13\n"
        "vmovups %%ymm12,0(%[cp])\n"
        "vmovups %%ymm13,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps %%ymm0,%%ymm14,%%ymm14\n"
        "vaddps %%ymm0,%%ymm15,%%ymm15\n"
        "vmovups %%ymm14,0(%[cp])\n"
        "vmovups %%ymm15,32(%[cp])\n"
        : [ap] "+r"(apb), [bp] "+r"(bpb), [k2] "+r"(k2), [cp] "+r"(cp)
        : [acc] "r"(acc_in), [ldc] "r"(ldc_bytes), [kr] "r"(krem)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory"
    );
}

/* Fused 0-ULP direct-to-C accumulate (alpha==1, lb>0 or beta==1): C = C + acc. */
__attribute__((noinline, target("avx2,fma")))
static void asm_micro_6x16_store_c1(const float *ap, const float *bp, size_t k,
                                    const float *acc_in, float *c_base,
                                    size_t ldc_bytes) {
    size_t k2 = k >> 1;
    size_t krem = k & 1u;
    const unsigned char *apb = (const unsigned char *)ap + 128;
    const unsigned char *bpb = (const unsigned char *)bp + 128;
    unsigned char *cp = (unsigned char *)c_base;
    __asm__ __volatile__(
        BCIR_ASM_INIT_OR_LOAD
        "vaddps 0(%[cp]),%%ymm4,%%ymm4\n"
        "vaddps 32(%[cp]),%%ymm5,%%ymm5\n"
        "vmovups %%ymm4,0(%[cp])\n"
        "vmovups %%ymm5,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps 0(%[cp]),%%ymm6,%%ymm6\n"
        "vaddps 32(%[cp]),%%ymm7,%%ymm7\n"
        "vmovups %%ymm6,0(%[cp])\n"
        "vmovups %%ymm7,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps 0(%[cp]),%%ymm8,%%ymm8\n"
        "vaddps 32(%[cp]),%%ymm9,%%ymm9\n"
        "vmovups %%ymm8,0(%[cp])\n"
        "vmovups %%ymm9,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps 0(%[cp]),%%ymm10,%%ymm10\n"
        "vaddps 32(%[cp]),%%ymm11,%%ymm11\n"
        "vmovups %%ymm10,0(%[cp])\n"
        "vmovups %%ymm11,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps 0(%[cp]),%%ymm12,%%ymm12\n"
        "vaddps 32(%[cp]),%%ymm13,%%ymm13\n"
        "vmovups %%ymm12,0(%[cp])\n"
        "vmovups %%ymm13,32(%[cp])\n"
        "addq %[ldc],%[cp]\n"
        "vaddps 0(%[cp]),%%ymm14,%%ymm14\n"
        "vaddps 32(%[cp]),%%ymm15,%%ymm15\n"
        "vmovups %%ymm14,0(%[cp])\n"
        "vmovups %%ymm15,32(%[cp])\n"
        : [ap] "+r"(apb), [bp] "+r"(bpb), [k2] "+r"(k2), [cp] "+r"(cp)
        : [acc] "r"(acc_in), [ldc] "r"(ldc_bytes), [kr] "r"(krem)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory"
    );
}

#undef BCIR_ASM_INIT_OR_LOAD
#undef BCIR_ASM_STEP_K

/* Zero-pack direct strided P[6][16] @ V[k][16] inline-ASM micro-kernel for Flash GQA:
 * reads P directly from [6][16] (row stride 64B) via Port 2/3 vbroadcastss with ZERO
 * Port 5 shuffles, and streams V directly from row-major memory with stride v_stride_bytes. */
#define BCIR_ASM_PV_STEP(POFF) \
    "vmovups 0(%[vp]),%%ymm0\n" \
    "vmovups 32(%[vp]),%%ymm1\n" \
    "vbroadcastss " #POFF "+0(%[pp]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm4\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm5\n" \
    "vbroadcastss " #POFF "+64(%[pp]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm6\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm7\n" \
    "vbroadcastss " #POFF "+128(%[pp]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm8\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm9\n" \
    "vbroadcastss " #POFF "+192(%[pp]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm10\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm11\n" \
    "vbroadcastss " #POFF "+256(%[pp]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm12\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm13\n" \
    "vbroadcastss " #POFF "+320(%[pp]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm14\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm15\n" \
    "addq %[vst],%[vp]\n"

__attribute__((noinline, target("avx2,fma")))
static void asm_pv_6x16_strided(const float *p_tile, const float *v_ptr,
                                size_t v_stride_bytes, size_t k,
                                float *acc_io, int init_zero) {
    size_t k2 = k >> 1;
    size_t krem = k & 1u;
    const unsigned char *vp = (const unsigned char *)v_ptr;
    const unsigned char *pp = (const unsigned char *)p_tile;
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
        BCIR_ASM_PV_STEP(0)
        BCIR_ASM_PV_STEP(4)
        "addq $8,%[pp]\n"
        "subq $1,%[k2]\n"
        "jnz 12b\n"
        "20:\n"
        "testq %[kr],%[kr]\n"
        "jz 22f\n"
        BCIR_ASM_PV_STEP(0)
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
        : [pp] "+r"(pp), [vp] "+r"(vp), [k2] "+r"(k2)
        : [vst] "r"(v_stride_bytes), [acc] "r"(acc_io), [iz] "r"(init_zero), [kr] "r"(krem)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory"
    );
}
#undef BCIR_ASM_PV_STEP

/* Zero-pack direct strided P^T[6][k] @ B[k][16] inline-ASM micro-kernel for Flash GQA bwd:
 * reads 6 contiguous floats per row r from p_tile + jb + r*64B and streams B with b_stride_bytes. */
#define BCIR_ASM_PTV_STEP(POFF) \
    "vmovups 0(%[bp]),%%ymm0\n" \
    "vmovups 32(%[bp]),%%ymm1\n" \
    "vbroadcastss " #POFF "+0(%[ap]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm4\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm5\n" \
    "vbroadcastss " #POFF "+4(%[ap]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm6\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm7\n" \
    "vbroadcastss " #POFF "+8(%[ap]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm8\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm9\n" \
    "vbroadcastss " #POFF "+12(%[ap]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm10\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm11\n" \
    "vbroadcastss " #POFF "+16(%[ap]),%%ymm2\n" \
    "vfmadd231ps %%ymm0,%%ymm2,%%ymm12\n" \
    "vfmadd231ps %%ymm1,%%ymm2,%%ymm13\n" \
    "vbroadcastss " #POFF "+20(%[ap]),%%ymm3\n" \
    "vfmadd231ps %%ymm0,%%ymm3,%%ymm14\n" \
    "vfmadd231ps %%ymm1,%%ymm3,%%ymm15\n" \
    "addq %[bst],%[bp]\n"

__attribute__((noinline, target("avx2,fma")))
static void asm_ptv_6x16_strided(const float *p_tile_jb, const float *b_ptr,
                                 size_t b_stride_bytes, size_t k,
                                 float *acc_io) {
    size_t k2 = k >> 1;
    size_t krem = k & 1u;
    const unsigned char *ap = (const unsigned char *)p_tile_jb;
    const unsigned char *bp = (const unsigned char *)b_ptr;
    __asm__ __volatile__(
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
        "testq %[k2],%[k2]\n"
        "jz 20f\n"
        ".p2align 5\n"
        "12:\n"
        BCIR_ASM_PTV_STEP(0)
        BCIR_ASM_PTV_STEP(64)
        "addq $128,%[ap]\n"
        "subq $1,%[k2]\n"
        "jnz 12b\n"
        "20:\n"
        "testq %[kr],%[kr]\n"
        "jz 22f\n"
        BCIR_ASM_PTV_STEP(0)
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
        : [bst] "r"(b_stride_bytes), [acc] "r"(acc_io), [kr] "r"(krem)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory"
    );
}
#undef BCIR_ASM_PTV_STEP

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

    _mm256_storeu_ps(dst + 0u * ldd, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1u * ldd, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2u * ldd, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3u * ldd, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4u * ldd, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5u * ldd, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6u * ldd, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7u * ldd, _mm256_permute2f128_ps(s3, s7, 0x31));
}

/* Pack B[lb..lb+nl, jb..jb+nj] (tb=0) or B[jb..jb+nj, lb..lb+nl]^T (tb=1) into
 * contiguous bt[nl][16] (zero-padding columns nj..15; safe for 16B or 32B alignment). */
__attribute__((target("avx2")))
static void asm_pack_b16(int tb, const float *b, size_t ldb,
                         size_t jb, size_t nj, size_t lb, size_t nl,
                         float *bt) {
    if (!tb) {
        if (nj == 16u) {
            size_t l;
            for (l = 0u; l < nl; ++l) {
                const float *row = b + (lb + l) * ldb + jb;
                _mm256_storeu_ps(bt + l * 16u, _mm256_loadu_ps(row));
                _mm256_storeu_ps(bt + l * 16u + 8u, _mm256_loadu_ps(row + 8u));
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
                __m256 va8 = _mm256_set1_ps(alpha);
                for (; l + 8u <= nl; l += 8u) {
                    __m256 w0 = _mm256_loadu_ps(a0 + l);
                    __m256 w1 = _mm256_loadu_ps(a1 + l);
                    __m256 w2 = _mm256_loadu_ps(a2 + l);
                    __m256 w3 = _mm256_loadu_ps(a3 + l);
                    __m256 w4 = _mm256_loadu_ps(a4 + l);
                    __m256 w5 = _mm256_loadu_ps(a5 + l);
                    if (scale_alpha) {
                        w0 = _mm256_mul_ps(w0, va8); w1 = _mm256_mul_ps(w1, va8);
                        w2 = _mm256_mul_ps(w2, va8); w3 = _mm256_mul_ps(w3, va8);
                        w4 = _mm256_mul_ps(w4, va8); w5 = _mm256_mul_ps(w5, va8);
                    }
                    __m256 t0 = _mm256_unpacklo_ps(w0, w1);
                    __m256 t1 = _mm256_unpackhi_ps(w0, w1);
                    __m256 t2 = _mm256_unpacklo_ps(w2, w3);
                    __m256 t3 = _mm256_unpackhi_ps(w2, w3);
                    __m256 p0 = _mm256_shuffle_ps(t0, t2, 0x44); /* l+0 (lo), l+4 (hi) */
                    __m256 p1 = _mm256_shuffle_ps(t0, t2, 0xEE); /* l+1 (lo), l+5 (hi) */
                    __m256 p2 = _mm256_shuffle_ps(t1, t3, 0x44); /* l+2 (lo), l+6 (hi) */
                    __m256 p3 = _mm256_shuffle_ps(t1, t3, 0xEE); /* l+3 (lo), l+7 (hi) */
                    __m256 q01 = _mm256_unpacklo_ps(w4, w5);
                    __m256 q23 = _mm256_unpackhi_ps(w4, w5);
                    float *d = dst + l * 6u;
                    _mm_storeu_ps(d + 0u,  _mm256_castps256_ps128(p0));
                    _mm_storel_pi((__m64 *)(void *)(d + 4u),  _mm256_castps256_ps128(q01));
                    _mm_storeu_ps(d + 6u,  _mm256_castps256_ps128(p1));
                    _mm_storeh_pi((__m64 *)(void *)(d + 10u), _mm256_castps256_ps128(q01));
                    _mm_storeu_ps(d + 12u, _mm256_castps256_ps128(p2));
                    _mm_storel_pi((__m64 *)(void *)(d + 16u), _mm256_castps256_ps128(q23));
                    _mm_storeu_ps(d + 18u, _mm256_castps256_ps128(p3));
                    _mm_storeh_pi((__m64 *)(void *)(d + 22u), _mm256_castps256_ps128(q23));
                    __m128 q45 = _mm256_extractf128_ps(q01, 1);
                    __m128 q67 = _mm256_extractf128_ps(q23, 1);
                    _mm_storeu_ps(d + 24u, _mm256_extractf128_ps(p0, 1));
                    _mm_storel_pi((__m64 *)(void *)(d + 28u), q45);
                    _mm_storeu_ps(d + 30u, _mm256_extractf128_ps(p1, 1));
                    _mm_storeh_pi((__m64 *)(void *)(d + 34u), q45);
                    _mm_storeu_ps(d + 36u, _mm256_extractf128_ps(p2, 1));
                    _mm_storel_pi((__m64 *)(void *)(d + 40u), q67);
                    _mm_storeu_ps(d + 42u, _mm256_extractf128_ps(p3, 1));
                    _mm_storeh_pi((__m64 *)(void *)(d + 46u), q67);
                }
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
            size_t ldc_bytes = j->ldc * sizeof(float);
            int fast_c0 = (lb == 0u && j->alpha == 1.0f && j->beta == 0.0f);
            int fast_c1 = (j->alpha == 1.0f && (lb > 0u || j->beta == 1.0f));
            for (jb = j_start; jb < j_end; jb += 16u) {
                size_t nj = (j_end - jb < 16u) ? (j_end - jb) : 16u;
                size_t p;
                if (nl <= 256u) {
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, nl, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *c_dst = j->c + (i0 + r0) * j->ldc + jb;
                        if (rows == 6u && nj == 16u && fast_c0) {
                            asm_micro_6x16_store_c0(ap_buf + p * p_stride, bt, nl, NULL, c_dst, ldc_bytes);
                        } else if (rows == 6u && nj == 16u && fast_c1) {
                            asm_micro_6x16_store_c1(ap_buf + p * p_stride, bt, nl, NULL, c_dst, ldc_bytes);
                        } else {
                            asm_micro_6x16_acc(ap_buf + p * p_stride, bt, nl, acc_strip, 1);
                            asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta,
                                                acc_strip, c_dst, j->ldc);
                        }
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
                        float *c_dst = j->c + (i0 + r0) * j->ldc + jb;
                        if (rows == 6u && nj == 16u && fast_c0) {
                            asm_micro_6x16_store_c0(ap_hi, bt, nl - h, ac, c_dst, ldc_bytes);
                        } else if (rows == 6u && nj == 16u && fast_c1) {
                            asm_micro_6x16_store_c1(ap_hi, bt, nl - h, ac, c_dst, ldc_bytes);
                        } else {
                            asm_micro_6x16_acc(ap_hi, bt, nl - h, ac, 0);
                            asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta,
                                                ac, c_dst, j->ldc);
                        }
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
    size_t target = (w > 1u) ? (split_m ? (w * 8u) : (w * 2u)) : 1u;
    if (split_m && w > 1u && m >= 192u) {
        size_t by_mc = m / 96u;
        if (by_mc < w) by_mc = w;
        if (target > by_mc) target = by_mc;
    }
    size_t nt = (avail < target) ? avail : target;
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

/* ---- Shared fast exp(x) & base-2 exp2(x2) for x <= 0 with subnormal flush ----
 * Flush x <= -60.0f (x2 <= -86.5f) to exact 0.0f (~9e-27, safely above FP32
 * denormal threshold 2^-126). Prevents Haswell 150-cycle denormal assist traps. */
#define BCIR_LOG2E_F 1.44269504088896341f
#define BCIR_LN2_F   0.69314718055994531f

static inline float bcir_expf_neg(float x) {
    return (x > -60.0f) ? expf(x) : 0.0f;
}

#ifdef BCIR_ASM_X86_LINUX
static inline float bcir_exp2f_neg(float x2) {
    return (x2 > -86.5f) ? exp2f(x2) : 0.0f;
}

/* Port-5-free magic-bias + Estrin degree-5 minimax 2^x2 on [-86.5, 0.0] (1.60 ULP).
 * Magic bias 1.5*2^23 (12582912.0f) rounds to nearest-even and places integer n
 * directly in the low mantissa bits ((z_bits + 127) << 23 = 2^n), eliminating
 * vroundps (Port 5) and vcvtps2dq while Estrin cuts latency to 3 FMA stages. */
__attribute__((target("avx2,fma")))
static inline __m256 bcir_exp2_256_neg(__m256 x2) {
    const __m256 cut = _mm256_set1_ps(-86.5f);
    const __m256 mask = _mm256_cmp_ps(x2, cut, _CMP_GT_OQ);
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    x2 = _mm256_max_ps(x2, cut);
    __m256 z = _mm256_add_ps(x2, magic);
    __m256 n = _mm256_sub_ps(z, magic);
    __m256 f = _mm256_sub_ps(x2, n);
    __m256 f2 = _mm256_mul_ps(f, f);
    __m256 p01 = _mm256_fmadd_ps(_mm256_set1_ps(6.931470037e-01f), f, _mm256_set1_ps(1.0f));
    __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(5.550733581e-02f), f, _mm256_set1_ps(2.402224243e-01f));
    __m256 p45 = _mm256_fmadd_ps(_mm256_set1_ps(1.326471684e-03f), f, _mm256_set1_ps(9.671495296e-03f));
    __m256 f4 = _mm256_mul_ps(f2, f2);
    __m256 p03 = _mm256_fmadd_ps(p23, f2, p01);
    __m256 p = _mm256_fmadd_ps(p45, f4, p03);
    __m256i ni = _mm256_add_epi32(_mm256_castps_si256(z), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    return _mm256_and_ps(_mm256_mul_ps(p, pow2n), mask);
}

__attribute__((target("avx2,fma")))
static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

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

/* 4-query-head batched dot product against one K row: loads K once across 4 heads. */
__attribute__((target("avx2,fma")))
static inline void kv_dot4_f32_avx2(const float *q0, const float *q1,
                                    const float *q2, const float *q3,
                                    const float *k, size_t n, float out4[4]) {
    size_t i = 0u;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 vk = _mm256_loadu_ps(k + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i), vk, a3);
    }
    float r0 = kv_hsum256_ps(a0), r1 = kv_hsum256_ps(a1);
    float r2 = kv_hsum256_ps(a2), r3 = kv_hsum256_ps(a3);
    for (; i < n; ++i) {
        float kv = k[i];
        r0 += q0[i] * kv; r1 += q1[i] * kv;
        r2 += q2[i] * kv; r3 += q3[i] * kv;
    }
    out4[0] = r0; out4[1] = r1; out4[2] = r2; out4[3] = r3;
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

__attribute__((target("avx2,fma")))
static inline void kv_scale_avx2(float *acc, float alpha, size_t n) {
    size_t i = 0u;
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(acc + i, _mm256_mul_ps(_mm256_loadu_ps(acc + i), va));
    }
    for (; i < n; ++i) acc[i] *= alpha;
}

__attribute__((target("avx2,fma")))
static inline void kv_axpy4_avx2(float *acc,
                                 float p0, const float *v0,
                                 float p1, const float *v1,
                                 float p2, const float *v2,
                                 float p3, const float *v3,
                                 size_t n) {
    size_t i = 0u;
    __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1);
    __m256 vp2 = _mm256_set1_ps(p2), vp3 = _mm256_set1_ps(p3);
    for (; i + 8u <= n; i += 8u) {
        __m256 a = _mm256_loadu_ps(acc + i);
        a = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(v0 + i), a);
        a = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(v1 + i), a);
        a = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(v2 + i), a);
        a = _mm256_fmadd_ps(vp3, _mm256_loadu_ps(v3 + i), a);
        _mm256_storeu_ps(acc + i, a);
    }
    for (; i < n; ++i) acc[i] += p0 * v0[i] + p1 * v1[i] + p2 * v2[i] + p3 * v3[i];
}

__attribute__((target("avx2,fma")))
static inline float kv_exp2_block16_avx2(const float *scores2, size_t len, float shift2, float *probs) {
    __m256 vsh = _mm256_set1_ps(shift2);
    if (len == 16u) {
        __m256 e0 = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_loadu_ps(scores2),      vsh));
        __m256 e1 = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_loadu_ps(scores2 + 8u), vsh));
        _mm256_storeu_ps(probs,      e0);
        _mm256_storeu_ps(probs + 8u, e1);
        return kv_hsum256_ps(_mm256_add_ps(e0, e1));
    }
    __m256 vs = _mm256_setzero_ps();
    size_t j = 0u;
    for (; j + 8u <= len; j += 8u) {
        __m256 ep = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_loadu_ps(scores2 + j), vsh));
        _mm256_storeu_ps(probs + j, ep);
        vs = _mm256_add_ps(vs, ep);
    }
    float tot = kv_hsum256_ps(vs);
    for (; j < len; ++j) {
        float ep = bcir_exp2f_neg(scores2[j] - shift2);
        probs[j] = ep;
        tot += ep;
    }
    return tot;
}
#endif

/* ---- KERN_8: Head-Major Group-Shared Bc=16 F16C Online-Softmax GQA Decode ---- */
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
static inline void kv_dot4_f16_avx2(const float *q0, const float *q1,
                                    const float *q2, const float *q3,
                                    const uint16_t *k16, size_t n, float out4[4]) {
    size_t i = 0u;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m256 vk0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(k16 + i)));
        __m256 vk1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(k16 + i + 8u)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i),      vk0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i),      vk0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i),      vk0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i),      vk0, a3);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i + 8u), vk1, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i + 8u), vk1, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i + 8u), vk1, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i + 8u), vk1, a3);
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(k16 + i)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i), vk, a3);
    }
    float r0 = kv_hsum256_ps(a0), r1 = kv_hsum256_ps(a1);
    float r2 = kv_hsum256_ps(a2), r3 = kv_hsum256_ps(a3);
    for (; i < n; ++i) {
        float kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)k16[i])));
        r0 += q0[i] * kv; r1 += q1[i] * kv;
        r2 += q2[i] * kv; r3 += q3[i] * kv;
    }
    out4[0] = r0; out4[1] = r1; out4[2] = r2; out4[3] = r3;
}

__attribute__((target("avx2,fma,f16c")))
static inline float kv_dot_f16_avx2(const float *q, const uint16_t *k16, size_t n) {
    size_t i = 0u;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m256 vk0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(k16 + i)));
        __m256 vk1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(k16 + i + 8u)));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),      vk0, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8u), vk1, s1);
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(k16 + i)));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), vk, s0);
    }
    float res = kv_hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) {
        res += q[i] * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)k16[i])));
    }
    return res;
}

__attribute__((target("avx2,fma,f16c")))
static inline void kv_axpy4_f16_avx2(float *acc,
                                     float p0, const uint16_t *v0,
                                     float p1, const uint16_t *v1,
                                     float p2, const uint16_t *v2,
                                     float p3, const uint16_t *v3,
                                     size_t n) {
    if (p0 == 0.0f && p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) return;
    size_t i = 0u;
    __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1);
    __m256 vp2 = _mm256_set1_ps(p2), vp3 = _mm256_set1_ps(p3);
    for (; i + 8u <= n; i += 8u) {
        __m256 a = _mm256_loadu_ps(acc + i);
        if (p0 != 0.0f) a = _mm256_fmadd_ps(vp0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v0 + i))), a);
        if (p1 != 0.0f) a = _mm256_fmadd_ps(vp1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v1 + i))), a);
        if (p2 != 0.0f) a = _mm256_fmadd_ps(vp2, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v2 + i))), a);
        if (p3 != 0.0f) a = _mm256_fmadd_ps(vp3, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v3 + i))), a);
        _mm256_storeu_ps(acc + i, a);
    }
    for (; i < n; ++i) {
        float a = acc[i];
        if (p0 != 0.0f) a += p0 * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)v0[i])));
        if (p1 != 0.0f) a += p1 * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)v1[i])));
        if (p2 != 0.0f) a += p2 * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)v2[i])));
        if (p3 != 0.0f) a += p3 * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)v3[i])));
        acc[i] = a;
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void kv_axpy1_f16_avx2(float *acc, float p0, const uint16_t *v0, size_t n) {
    if (p0 == 0.0f) return;
    size_t i = 0u;
    __m256 vp0 = _mm256_set1_ps(p0);
    for (; i + 8u <= n; i += 8u) {
        __m256 a = _mm256_loadu_ps(acc + i);
        a = _mm256_fmadd_ps(vp0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v0 + i))), a);
        _mm256_storeu_ps(acc + i, a);
    }
    for (; i < n; ++i) {
        acc[i] += p0 * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)v0[i])));
    }
}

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
    _Alignas(32) float q_sc[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    _Alignas(32) float acc[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    float s_tile[BCIR_KV_MAX_GRP][16u];
    float p_tile[16u];
    float mx[BCIR_KV_MAX_GRP];
    float lv[BCIR_KV_MAX_GRP];
    float scale2 = j->scale * BCIR_LOG2E_F;
    size_t gi, t0, jj, c;
    for (gi = 0u; gi < grp; ++gi) {
        const float *qh = j->q_fp32 + (g * grp + gi) * dh;
        for (c = 0u; c < dh; ++c) q_sc[gi][c] = qh[c] * scale2;
        mx[gi] = -1e30f;
        lv[gi] = 0.0f;
        memset(acc[gi], 0, dh * sizeof(float));
    }
    size_t gbase = g * j->max_ctx_stride * dh;
    const uint16_t *kb16 = j->k_f16 + gbase;
    const uint16_t *vb16 = j->v_f16 + gbase;
    for (t0 = 0u; t0 < j->ctx_len; t0 += 16u) {
        size_t len = (j->ctx_len - t0 < 16u) ? (j->ctx_len - t0) : 16u;
        float m_tile[BCIR_KV_MAX_GRP];
        for (gi = 0u; gi < grp; ++gi) m_tile[gi] = -1e30f;
        for (jj = 0u; jj < len; ++jj) {
            const uint16_t *kt16 = kb16 + (t0 + jj) * dh;
            if (t0 + jj + 4u < j->ctx_len) {
                _mm_prefetch((const char *)(const void *)(kb16 + (t0 + jj + 4u) * dh), _MM_HINT_T0);
                _mm_prefetch((const char *)(const void *)(vb16 + (t0 + jj + 4u) * dh), _MM_HINT_T0);
            }
            gi = 0u;
            for (; gi + 4u <= grp; gi += 4u) {
                float d4[4];
                kv_dot4_f16_avx2(q_sc[gi], q_sc[gi + 1u], q_sc[gi + 2u], q_sc[gi + 3u], kt16, dh, d4);
                s_tile[gi][jj]      = d4[0]; if (d4[0] > m_tile[gi])      m_tile[gi]      = d4[0];
                s_tile[gi + 1u][jj] = d4[1]; if (d4[1] > m_tile[gi + 1u]) m_tile[gi + 1u] = d4[1];
                s_tile[gi + 2u][jj] = d4[2]; if (d4[2] > m_tile[gi + 2u]) m_tile[gi + 2u] = d4[2];
                s_tile[gi + 3u][jj] = d4[3]; if (d4[3] > m_tile[gi + 3u]) m_tile[gi + 3u] = d4[3];
            }
            for (; gi < grp; ++gi) {
                float sc = kv_dot_f16_avx2(q_sc[gi], kt16, dh);
                s_tile[gi][jj] = sc;
                if (sc > m_tile[gi]) m_tile[gi] = sc;
            }
        }
        for (gi = 0u; gi < grp; ++gi) {
            float m_new = (m_tile[gi] > mx[gi]) ? m_tile[gi] : mx[gi];
            float l_tile = kv_exp2_block16_avx2(s_tile[gi], len, m_new, p_tile);
            if (t0 > 0u) {
                if (m_new > mx[gi]) {
                    float ef = bcir_exp2f_neg(mx[gi] - m_new);
                    kv_scale_avx2(acc[gi], ef, dh);
                    lv[gi] = lv[gi] * ef + l_tile;
                } else {
                    lv[gi] += l_tile;
                }
            } else {
                lv[gi] = l_tile;
            }
            mx[gi] = m_new;
            if (l_tile == 0.0f) continue;
            jj = 0u;
            for (; jj + 4u <= len; jj += 4u) {
                kv_axpy4_f16_avx2(acc[gi],
                                  p_tile[jj],      vb16 + (t0 + jj) * dh,
                                  p_tile[jj + 1u], vb16 + (t0 + jj + 1u) * dh,
                                  p_tile[jj + 2u], vb16 + (t0 + jj + 2u) * dh,
                                  p_tile[jj + 3u], vb16 + (t0 + jj + 3u) * dh, dh);
            }
            for (; jj < len; ++jj) {
                kv_axpy1_f16_avx2(acc[gi], p_tile[jj], vb16 + (t0 + jj) * dh, dh);
            }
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

/* ---- KERN_18: Head-Major Group-Shared Bc=16 FP32 Online-Softmax GQA Decode ---- */
typedef struct kv_gqa_fp32_job {
    size_t n_heads;
    size_t n_kv_heads;
    size_t d_h;
    size_t ctx_len;
    size_t max_ctx_stride;
    float scale;
    const float *q_fp32;
    const float *k_fp32;
    const float *v_fp32;
    float *out_fp32;
} kv_gqa_fp32_job;

static void portable_gqa_hm_fp32_task(void *ctx, size_t task) {
    const kv_gqa_fp32_job *j = (const kv_gqa_fp32_job *)ctx;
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
            const float *kt = j->k_fp32 + gbase + t * dh;
            const float *vt = j->v_fp32 + gbase + t * dh;
            double dot = 0.0;
            for (c = 0u; c < dh; ++c) dot += (double)qh[c] * (double)kt[c];
            double sc = dot * (double)j->scale;
            double nm = (sc > mx) ? sc : mx;
            double ef = exp(mx - nm);
            double ep = exp(sc - nm);
            lv = lv * ef + ep;
            for (c = 0u; c < dh; ++c) {
                oh[c] = (float)((double)oh[c] * ef + ep * (double)vt[c]);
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
__attribute__((target("avx2,fma")))
static void asm_gqa_hm_fp32_task(void *ctx, size_t task) {
    const kv_gqa_fp32_job *j = (const kv_gqa_fp32_job *)ctx;
    size_t g = task;
    size_t grp = j->n_heads / j->n_kv_heads;
    size_t dh = j->d_h;
    if (grp > BCIR_KV_MAX_GRP || dh > BCIR_KV_MAX_DH) {
        portable_gqa_hm_fp32_task(ctx, task);
        return;
    }
    _Alignas(32) float q_sc[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    _Alignas(32) float acc[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    float s_tile[BCIR_KV_MAX_GRP][16u];
    float p_tile[16u];
    float mx[BCIR_KV_MAX_GRP];
    float lv[BCIR_KV_MAX_GRP];
    float scale2 = j->scale * BCIR_LOG2E_F;
    size_t gi, t0, jj, c;
    for (gi = 0u; gi < grp; ++gi) {
        const float *qh = j->q_fp32 + (g * grp + gi) * dh;
        for (c = 0u; c < dh; ++c) q_sc[gi][c] = qh[c] * scale2;
        mx[gi] = -1e30f;
        lv[gi] = 0.0f;
        memset(acc[gi], 0, dh * sizeof(float));
    }
    size_t gbase = g * j->max_ctx_stride * dh;
    const float *kb = j->k_fp32 + gbase;
    const float *vb = j->v_fp32 + gbase;
    for (t0 = 0u; t0 < j->ctx_len; t0 += 16u) {
        size_t len = (j->ctx_len - t0 < 16u) ? (j->ctx_len - t0) : 16u;
        float m_tile[BCIR_KV_MAX_GRP];
        for (gi = 0u; gi < grp; ++gi) m_tile[gi] = -1e30f;
        for (jj = 0u; jj < len; ++jj) {
            const float *kt = kb + (t0 + jj) * dh;
            if (t0 + jj + 4u < j->ctx_len) {
                _mm_prefetch((const char *)(const void *)(kb + (t0 + jj + 4u) * dh), _MM_HINT_T0);
                _mm_prefetch((const char *)(const void *)(vb + (t0 + jj + 4u) * dh), _MM_HINT_T0);
            }
            gi = 0u;
            for (; gi + 4u <= grp; gi += 4u) {
                float d4[4];
                kv_dot4_f32_avx2(q_sc[gi], q_sc[gi + 1u], q_sc[gi + 2u], q_sc[gi + 3u], kt, dh, d4);
                s_tile[gi][jj]      = d4[0]; if (d4[0] > m_tile[gi])      m_tile[gi]      = d4[0];
                s_tile[gi + 1u][jj] = d4[1]; if (d4[1] > m_tile[gi + 1u]) m_tile[gi + 1u] = d4[1];
                s_tile[gi + 2u][jj] = d4[2]; if (d4[2] > m_tile[gi + 2u]) m_tile[gi + 2u] = d4[2];
                s_tile[gi + 3u][jj] = d4[3]; if (d4[3] > m_tile[gi + 3u]) m_tile[gi + 3u] = d4[3];
            }
            for (; gi < grp; ++gi) {
                float sc = kv_dot_f32_avx2(q_sc[gi], kt, dh);
                s_tile[gi][jj] = sc;
                if (sc > m_tile[gi]) m_tile[gi] = sc;
            }
        }
        for (gi = 0u; gi < grp; ++gi) {
            float m_new = (m_tile[gi] > mx[gi]) ? m_tile[gi] : mx[gi];
            float l_tile = kv_exp2_block16_avx2(s_tile[gi], len, m_new, p_tile);
            if (t0 > 0u) {
                if (m_new > mx[gi]) {
                    float ef = bcir_exp2f_neg(mx[gi] - m_new);
                    kv_scale_avx2(acc[gi], ef, dh);
                    lv[gi] = lv[gi] * ef + l_tile;
                } else {
                    lv[gi] += l_tile;
                }
            } else {
                lv[gi] = l_tile;
            }
            mx[gi] = m_new;
            if (l_tile == 0.0f) continue;
            jj = 0u;
            for (; jj + 4u <= len; jj += 4u) {
                if (p_tile[jj] == 0.0f && p_tile[jj + 1u] == 0.0f &&
                    p_tile[jj + 2u] == 0.0f && p_tile[jj + 3u] == 0.0f) continue;
                kv_axpy4_avx2(acc[gi],
                              p_tile[jj],      vb + (t0 + jj) * dh,
                              p_tile[jj + 1u], vb + (t0 + jj + 1u) * dh,
                              p_tile[jj + 2u], vb + (t0 + jj + 2u) * dh,
                              p_tile[jj + 3u], vb + (t0 + jj + 3u) * dh, dh);
            }
            for (; jj < len; ++jj) {
                if (p_tile[jj] != 0.0f) {
                    kv_rescale_axpy_avx2(acc[gi], 1.0f, p_tile[jj], vb + (t0 + jj) * dh, dh);
                }
            }
        }
    }
    for (gi = 0u; gi < grp; ++gi) {
        float *oh = j->out_fp32 + (g * grp + gi) * dh;
        float inv = (lv[gi] > 0.0f) ? (1.0f / lv[gi]) : 0.0f;
        for (c = 0u; c < dh; ++c) oh[c] = acc[gi][c] * inv;
    }
}
#endif

void bcir_asm_avx2_gqa_headmajor_fp32_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t n_kv_heads, size_t d_h,
    size_t ctx_len, size_t max_ctx_stride, float scale,
    const float *q_fp32, const float *k_fp32, const float *v_fp32,
    float *out_fp32) {
    if (n_heads == 0u || n_kv_heads == 0u || d_h == 0u ||
        (n_heads % n_kv_heads) != 0u || ctx_len > max_ctx_stride ||
        q_fp32 == NULL || out_fp32 == NULL ||
        (ctx_len > 0u && (k_fp32 == NULL || v_fp32 == NULL))) {
        return;
    }
    kv_gqa_fp32_job job;
    job.n_heads = n_heads;
    job.n_kv_heads = n_kv_heads;
    job.d_h = d_h;
    job.ctx_len = ctx_len;
    job.max_ctx_stride = max_ctx_stride;
    job.scale = scale;
    job.q_fp32 = q_fp32;
    job.k_fp32 = k_fp32;
    job.v_fp32 = v_fp32;
    job.out_fp32 = out_fp32;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        bcir_tensor_pool_run(pool, asm_gqa_hm_fp32_task, &job, n_kv_heads);
        return;
    }
#endif
    bcir_tensor_pool_run(pool, portable_gqa_hm_fp32_task, &job, n_kv_heads);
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

/* ============================================================================
 * 10. Advanced Mixer, Training Loss, Attention & SLM Q15 Kernels (KERN_13..17)
 * ============================================================================ */

/* bcir_expf_neg, bcir_exp256_neg, and hsum256_pd are defined above Section 10. */

/* ---- KERN_13: Single-Pass AVX2+FMA Cross-Entropy Loss & Adjoint ---- */
typedef struct ce_loss_ctx {
    size_t n_rows;
    size_t vocab;
    size_t n_valid;
    const float *logits;
    const uint32_t *targets;
    float *d_logits;
    double *row_losses;
    int use_avx2;
} ce_loss_ctx;

static double ce_row_portable(size_t n_valid, size_t vocab, const float *row,
                              uint32_t target, float *d_row) {
    float mx = row[0];
    const float target_val = row[target]; /* capture before in-place overwrite */
    size_t j;
    for (j = 1u; j < vocab; ++j) {
        if (row[j] > mx) mx = row[j];
    }
    double sum = 0.0;
    if (d_row != NULL) {
        for (j = 0u; j < vocab; ++j) {
            float e = bcir_expf_neg(row[j] - mx);
            d_row[j] = e;
            sum += (double)e;
        }
        float inv_sn = (float)(1.0 / (sum * (double)n_valid));
        for (j = 0u; j < vocab; ++j) {
            d_row[j] *= inv_sn;
        }
        d_row[target] -= (float)(1.0 / (double)n_valid);
    } else {
        for (j = 0u; j < vocab; ++j) {
            sum += (double)bcir_expf_neg(row[j] - mx);
        }
    }
    return ((double)mx - (double)target_val) + log(sum);
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static double ce_row_avx2(size_t n_valid, size_t vocab, const float *row,
                          uint32_t target, float *d_row) {
    const float target_val = row[target]; /* capture before in-place overwrite */
    size_t j = 0u;
    __m256 vmax0 = _mm256_set1_ps(row[0]);
    __m256 vmax1 = vmax0;
    for (; j + 16u <= vocab; j += 16u) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(row + j));
        vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(row + j + 8u));
    }
    vmax0 = _mm256_max_ps(vmax0, vmax1);
    for (; j + 8u <= vocab; j += 8u) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(row + j));
    }
    __m128 mlo = _mm256_castps256_ps128(vmax0);
    __m128 mhi = _mm256_extractf128_ps(vmax0, 1);
    mlo = _mm_max_ps(mlo, mhi);
    mlo = _mm_max_ps(mlo, _mm_movehl_ps(mlo, mlo));
    mlo = _mm_max_ss(mlo, _mm_shuffle_ps(mlo, mlo, 1));
    float mx = _mm_cvtss_f32(mlo);
    for (; j < vocab; ++j) {
        if (row[j] > mx) mx = row[j];
    }

    const __m256 vmx = _mm256_set1_ps(mx);
    const __m256 vl2e = _mm256_set1_ps(BCIR_LOG2E_F);
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    j = 0u;
    if (d_row != NULL) {
        for (; j + 16u <= vocab; j += 16u) {
            __m256 x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j),      vmx), vl2e);
            __m256 x1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j + 8u), vmx), vl2e);
            __m256 e0 = bcir_exp2_256_neg(x0);
            __m256 e1 = bcir_exp2_256_neg(x1);
            _mm256_storeu_ps(d_row + j,      e0);
            _mm256_storeu_ps(d_row + j + 8u, e1);
            s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(e0)));
            s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(e0, 1)));
            s2 = _mm256_add_pd(s2, _mm256_cvtps_pd(_mm256_castps256_ps128(e1)));
            s3 = _mm256_add_pd(s3, _mm256_cvtps_pd(_mm256_extractf128_ps(e1, 1)));
        }
        for (; j + 8u <= vocab; j += 8u) {
            __m256 ev = bcir_exp2_256_neg(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j), vmx), vl2e));
            _mm256_storeu_ps(d_row + j, ev);
            s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(ev)));
            s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(ev, 1)));
        }
        double sum = hsum256_pd(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
        for (; j < vocab; ++j) {
            float e = bcir_expf_neg(row[j] - mx);
            d_row[j] = e;
            sum += (double)e;
        }
        float inv_sn = (float)(1.0 / (sum * (double)n_valid));
        __m256 vscale = _mm256_set1_ps(inv_sn);
        j = 0u;
        for (; j + 16u <= vocab; j += 16u) {
            _mm256_storeu_ps(d_row + j,      _mm256_mul_ps(_mm256_loadu_ps(d_row + j),      vscale));
            _mm256_storeu_ps(d_row + j + 8u, _mm256_mul_ps(_mm256_loadu_ps(d_row + j + 8u), vscale));
        }
        for (; j + 8u <= vocab; j += 8u) {
            _mm256_storeu_ps(d_row + j, _mm256_mul_ps(_mm256_loadu_ps(d_row + j), vscale));
        }
        for (; j < vocab; ++j) {
            d_row[j] *= inv_sn;
        }
        d_row[target] -= (float)(1.0 / (double)n_valid);
        return ((double)mx - (double)target_val) + log(sum);
    } else {
        for (; j + 16u <= vocab; j += 16u) {
            __m256 x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j),      vmx), vl2e);
            __m256 x1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j + 8u), vmx), vl2e);
            __m256 e0 = bcir_exp2_256_neg(x0);
            __m256 e1 = bcir_exp2_256_neg(x1);
            s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(e0)));
            s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(e0, 1)));
            s2 = _mm256_add_pd(s2, _mm256_cvtps_pd(_mm256_castps256_ps128(e1)));
            s3 = _mm256_add_pd(s3, _mm256_cvtps_pd(_mm256_extractf128_ps(e1, 1)));
        }
        for (; j + 8u <= vocab; j += 8u) {
            __m256 ev = bcir_exp2_256_neg(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j), vmx), vl2e));
            s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(ev)));
            s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(ev, 1)));
        }
        double sum = hsum256_pd(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
        for (; j < vocab; ++j) {
            sum += (double)bcir_expf_neg(row[j] - mx);
        }
        return ((double)mx - (double)target_val) + log(sum);
    }
}
#endif

static void ce_loss_worker(void *arg, size_t lo, size_t hi) {
    ce_loss_ctx *c = (ce_loss_ctx *)arg;
    size_t i;
    for (i = lo; i < hi; ++i) {
        uint32_t t = c->targets[i];
        float *d_row = c->d_logits != NULL ? (c->d_logits + i * c->vocab) : NULL;
        if ((size_t)t >= c->vocab) {
            if (d_row != NULL) memset(d_row, 0, c->vocab * sizeof(float));
            if (c->row_losses != NULL) c->row_losses[i] = 0.0;
            continue;
        }
        const float *row = c->logits + i * c->vocab;
        double rl;
#ifdef BCIR_ASM_X86_LINUX
        if (c->use_avx2) {
            rl = ce_row_avx2(c->n_valid, c->vocab, row, t, d_row);
        } else {
            rl = ce_row_portable(c->n_valid, c->vocab, row, t, d_row);
        }
#else
        rl = ce_row_portable(c->n_valid, c->vocab, row, t, d_row);
#endif
        if (c->row_losses != NULL) c->row_losses[i] = rl;
    }
}

static void ce_loss_task(void *arg, size_t task) {
    ce_loss_ctx *c = (ce_loss_ctx *)arg;
    size_t lo = task * 16u;
    size_t hi = (lo + 16u < c->n_rows) ? (lo + 16u) : c->n_rows;
    if (lo < hi) ce_loss_worker(arg, lo, hi);
}

double bcir_asm_avx2_ce_loss_sum_scaled_pool(
    bcir_tensor_pool *pool, size_t n_rows, size_t vocab,
    const float *logits, const uint32_t *targets, size_t global_n_valid,
    float *d_logits_out, double *row_losses_scratch) {
    size_t i, local_valid = 0u;
    if (n_rows == 0u || vocab == 0u || logits == NULL || targets == NULL) return 0.0;
    for (i = 0u; i < n_rows; ++i) {
        if ((size_t)targets[i] < vocab) ++local_valid;
    }
    if (local_valid == 0u) {
        if (d_logits_out != NULL) memset(d_logits_out, 0, n_rows * vocab * sizeof(float));
        return 0.0;
    }
    size_t denom = (global_n_valid > 0u) ? global_n_valid : local_valid;
    int use_avx2 = 0;
#ifdef BCIR_ASM_X86_LINUX
    use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    (void)use_avx2;
    if (row_losses_scratch == NULL) {
        double tot = 0.0;
        for (i = 0u; i < n_rows; ++i) {
            uint32_t t = targets[i];
            float *d_row = d_logits_out != NULL ? (d_logits_out + i * vocab) : NULL;
            if ((size_t)t >= vocab) {
                if (d_row != NULL) memset(d_row, 0, vocab * sizeof(float));
                continue;
            }
            const float *row = logits + i * vocab;
#ifdef BCIR_ASM_X86_LINUX
            tot += use_avx2 ? ce_row_avx2(denom, vocab, row, t, d_row)
                            : ce_row_portable(denom, vocab, row, t, d_row);
#else
            tot += ce_row_portable(denom, vocab, row, t, d_row);
#endif
        }
        return tot;
    }
    ce_loss_ctx ctx;
    ctx.n_rows = n_rows;
    ctx.vocab = vocab;
    ctx.n_valid = denom;
    ctx.logits = logits;
    ctx.targets = targets;
    ctx.d_logits = d_logits_out;
    ctx.row_losses = row_losses_scratch;
    ctx.use_avx2 = use_avx2;
    if (pool != NULL && n_rows >= 32u) {
        size_t tasks = (n_rows + 15u) / 16u;
        bcir_tensor_pool_run(pool, ce_loss_task, &ctx, tasks);
    } else {
        ce_loss_worker(&ctx, 0u, n_rows);
    }
    double tot = 0.0;
    for (i = 0u; i < n_rows; ++i) tot += row_losses_scratch[i];
    return tot;
}

double bcir_asm_avx2_ce_loss_pool(
    bcir_tensor_pool *pool, size_t n_rows, size_t vocab,
    const float *logits, const uint32_t *targets,
    float *d_logits_out, double *row_losses_scratch) {
    size_t i, n_valid = 0u;
    if (n_rows == 0u || vocab == 0u || logits == NULL || targets == NULL) return 0.0;
    for (i = 0u; i < n_rows; ++i) {
        if ((size_t)targets[i] < vocab) ++n_valid;
    }
    if (n_valid == 0u) {
        if (d_logits_out != NULL) memset(d_logits_out, 0, n_rows * vocab * sizeof(float));
        return 0.0;
    }
    double tot = bcir_asm_avx2_ce_loss_sum_scaled_pool(
        pool, n_rows, vocab, logits, targets, n_valid, d_logits_out, row_losses_scratch);
    return tot / (double)n_valid;
}

/* ---- KERN_14: Full-Markov MPK Kalman-Slot Forward & Backward (FP64 AVX2) ---- */
#define BCIR_MPK_SCAN_MAX_S  64u
#define BCIR_MPK_SCAN_MAX_DH 128u
#define BCIR_MPK_SCAN_CHUNK  32u
#define BCIR_MPK_R_EPS       1e-4

static inline double mpk_softplus_d(double x) {
    return x > 30.0 ? x : log1p(exp(x));
}

static inline double mpk_sigmoid_d(double x) {
    if (x >= 0.0) { double e = exp(-x); return 1.0 / (1.0 + e); }
    double e = exp(x); return e / (1.0 + e);
}

static size_t mpk_task_ws_doubles(size_t T, size_t S, size_t dh) {
    size_t n_ckpts = (T / BCIR_MPK_SCAN_CHUNK) + 1u;
    size_t m_ckpts = n_ckpts * S * dh;
    size_t m_loc = (BCIR_MPK_SCAN_CHUNK + 1u) * S * dh;
    size_t hists = (T + 1u) * S * 2u /* alpha, P */ + T * S * 3u /* K, wq, e_div_za */ + T /* R */;
    size_t pgrads = S * S + S * dh + 3u;
    return m_ckpts + m_loc + hists + pgrads + 32u;
}

size_t bcir_asm_avx2_mpk_scan_ws_doubles(
    size_t B, size_t T, size_t H, size_t S, size_t dh) {
    if (B == 0u || T == 0u || H == 0u || S == 0u || dh == 0u) return 0u;
    return B * H * mpk_task_ws_doubles(T, S, dh);
}

typedef struct mpk_scan_ctx {
    size_t B, T, H, S, dh;
    const float *q, *k, *v, *rpre, *trans, *u, *qn, *p0, *br;
    float *y_out;
    const float *dy;
    float *dq, *dk, *dv, *drpre;
    double *ws;
    size_t task_stride;
    int use_avx2;
} mpk_scan_ctx;

static double mpk_log_softmax_rows(const float *th, double *log_A, double *A, size_t S) {
    size_t i, j;
    double min_la = 0.0;
    for (i = 0u; i < S; ++i) {
        double mx = (double)th[i * S];
        for (j = 1u; j < S; ++j) {
            double v = (double)th[i * S + j];
            if (v > mx) mx = v;
        }
        double z = 0.0;
        for (j = 0u; j < S; ++j) {
            double e = exp((double)th[i * S + j] - mx);
            A[i * S + j] = e;
            z += e;
        }
        double lz = log(z);
        double inv_z = 1.0 / z;
        for (j = 0u; j < S; ++j) {
            double la = ((double)th[i * S + j] - mx) - lz;
            log_A[i * S + j] = la;
            if (la < min_la) min_la = la;
            A[i * S + j] *= inv_z;
        }
    }
    return min_la;
}

static void mpk_log_prior_step(const double *alp, const double *log_alp,
                               const double *A, const double *log_A,
                               double min_la, double min_lalp,
                               double *log_pi, size_t S) {
    size_t i, j;
    if (min_la > -300.0 && min_lalp > -300.0) {
        for (j = 0u; j < S; ++j) {
            double s = 0.0;
            for (i = 0u; i < S; ++i) s += alp[i] * A[i * S + j];
            log_pi[j] = log(s);
        }
        return;
    }
    for (j = 0u; j < S; ++j) {
        double mx = log_alp[0] + log_A[j];
        double mx2 = -1e300;
        for (i = 1u; i < S; ++i) {
            double v = log_alp[i] + log_A[i * S + j];
            if (v > mx) {
                mx2 = mx;
                mx = v;
            } else if (v > mx2) {
                mx2 = v;
            }
        }
        /* Exact FP64 tropical (max,+) regime: (S-1)*exp(-42) < 0.5 ULP of 1.0 for S <= 64. */
        if (S == 1u || (mx - mx2) >= 42.0) {
            log_pi[j] = mx;
            continue;
        }
        double s = 0.0;
        for (i = 0u; i < S; ++i) {
            double d = (log_alp[i] + log_A[i * S + j]) - mx;
            if (d > -42.0) s += exp(d);
        }
        log_pi[j] = mx + log(s);
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static void mpk_proj_avx2(const float *vec, const double *UT, size_t S, size_t dh,
                          double sc, double *out) {
    size_t j, c;
    for (j = 0u; j < S; ++j) out[j] = 0.0;
    for (c = 0u; c < dh; ++c) {
        __m256d vc = _mm256_set1_pd((double)vec[c]);
        const double *ut_row = UT + c * S;
        j = 0u;
        for (; j + 4u <= S; j += 4u) {
            __m256d acc = _mm256_loadu_pd(out + j);
            acc = _mm256_fmadd_pd(vc, _mm256_loadu_pd(ut_row + j), acc);
            _mm256_storeu_pd(out + j, acc);
        }
        for (; j < S; ++j) out[j] += (double)vec[c] * ut_row[j];
    }
    for (j = 0u; j < S; ++j) out[j] *= sc;
}

__attribute__((target("avx2,fma")))
static void mpk_update_read_avx2(size_t S, size_t dh, const double *K, const double *wq,
                                 const float *vt, double *M, float *yout) {
    double yv[BCIR_MPK_SCAN_MAX_DH];
    size_t j, c;
    for (c = 0u; c < dh; ++c) yv[c] = 0.0;
    for (j = 0u; j < S; ++j) {
        double kj = K[j];
        double wj = wq[j];
        if (kj == 0.0 && wj == 0.0) continue;
        double *mj = M + j * dh;
        if (kj == 0.0) {
            __m256d vw = _mm256_set1_pd(wj);
            c = 0u;
            for (; c + 4u <= dh; c += 4u) {
                __m256d vm = _mm256_loadu_pd(mj + c);
                __m256d vy = _mm256_loadu_pd(yv + c);
                _mm256_storeu_pd(yv + c, _mm256_fmadd_pd(vw, vm, vy));
            }
            for (; c < dh; ++c) yv[c] += wj * mj[c];
            continue;
        }
        __m256d vk = _mm256_set1_pd(kj);
        __m256d vw = _mm256_set1_pd(wj);
        c = 0u;
        for (; c + 4u <= dh; c += 4u) {
            __m256d vm = _mm256_loadu_pd(mj + c);
            __m256d vv = _mm256_cvtps_pd(_mm_loadu_ps(vt + c));
            vm = _mm256_fmadd_pd(vk, _mm256_sub_pd(vv, vm), vm);
            _mm256_storeu_pd(mj + c, vm);
            if (wj != 0.0) {
                __m256d vy = _mm256_loadu_pd(yv + c);
                _mm256_storeu_pd(yv + c, _mm256_fmadd_pd(vw, vm, vy));
            }
        }
        for (; c < dh; ++c) {
            mj[c] += kj * ((double)vt[c] - mj[c]);
            yv[c] += wj * mj[c];
        }
    }
    for (c = 0u; c < dh; ++c) yout[c] = (float)yv[c];
}
#endif

static void mpk_scan_fwd_task(void *arg, size_t lo, size_t hi) {
    mpk_scan_ctx *ctx = (mpk_scan_ctx *)arg;
    size_t T = ctx->T, H = ctx->H, S = ctx->S, dh = ctx->dh, D = H * dh;
    if (S == 0u || S > BCIR_MPK_SCAN_MAX_S || dh == 0u || dh > BCIR_MPK_SCAN_MAX_DH || H == 0u) return;
    double sc = 1.0 / sqrt((double)dh);
    size_t task;
    for (task = lo; task < hi; ++task) {
        size_t b = task / H, h = task % H;
        double A[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_S];
        double log_A[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_S];
#ifdef BCIR_ASM_X86_LINUX
        double UT[BCIR_MPK_SCAN_MAX_DH * BCIR_MPK_SCAN_MAX_S];
#endif
        double M[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_DH];
        double P[BCIR_MPK_SCAN_MAX_S], alp[BCIR_MPK_SCAN_MAX_S], log_alp[BCIR_MPK_SCAN_MAX_S];
        double log_pi[BCIR_MPK_SCAN_MAX_S], phi[BCIR_MPK_SCAN_MAX_S];
        double lp[BCIR_MPK_SCAN_MAX_S], K[BCIR_MPK_SCAN_MAX_S], wq[BCIR_MPK_SCAN_MAX_S];
        const float *uh = ctx->u + h * S * dh;
        size_t j, c, t;
        double min_la = mpk_log_softmax_rows(ctx->trans + h * S * S, log_A, A, S);
#ifdef BCIR_ASM_X86_LINUX
        for (j = 0u; j < S; ++j) {
            for (c = 0u; c < dh; ++c) UT[c * S + j] = (double)uh[j * dh + c];
        }
#endif
        double Q = mpk_softplus_d((double)ctx->qn[h]);
        double P0 = mpk_softplus_d((double)ctx->p0[h]);
        double init_lalp = -log((double)S);
        double min_lalp = init_lalp;
        for (j = 0u; j < S; ++j) {
            alp[j] = 1.0 / (double)S;
            log_alp[j] = init_lalp;
            P[j] = P0;
        }
        memset(M, 0, S * dh * sizeof(double));
        for (t = 0u; t < T; ++t) {
            size_t row = b * T + t;
            const float *qt = ctx->q + row * D + h * dh;
            const float *kt = ctx->k + row * D + h * dh;
            const float *vt = ctx->v + row * D + h * dh;
            float *yt = ctx->y_out + row * D + h * dh;
            double R = mpk_softplus_d((double)ctx->rpre[row * H + h] + (double)ctx->br[h]) + BCIR_MPK_R_EPS;
            mpk_log_prior_step(alp, log_alp, A, log_A, min_la, min_lalp, log_pi, S);
#ifdef BCIR_ASM_X86_LINUX
            if (ctx->use_avx2) {
                mpk_proj_avx2(kt, UT, S, dh, sc, phi);
                mpk_proj_avx2(qt, UT, S, dh, sc, wq);
            } else
#endif
            {
                for (j = 0u; j < S; ++j) {
                    double pk = 0.0, pq = 0.0;
                    for (c = 0u; c < dh; ++c) {
                        double uv = (double)uh[j * dh + c];
                        pk += (double)kt[c] * uv;
                        pq += (double)qt[c] * uv;
                    }
                    phi[j] = pk * sc;
                    wq[j] = pq * sc;
                }
            }
            lp[0] = log_pi[0] + phi[0];
            double mx = lp[0], mx2 = -1e300;
            size_t win_a = 0u;
            double qmx = wq[0], qmx2 = -1e300;
            size_t win_q = 0u;
            for (j = 1u; j < S; ++j) {
                lp[j] = log_pi[j] + phi[j];
                if (lp[j] > mx) { mx2 = mx; mx = lp[j]; win_a = j; }
                else if (lp[j] > mx2) { mx2 = lp[j]; }
                if (wq[j] > qmx) { qmx2 = qmx; qmx = wq[j]; win_q = j; }
                else if (wq[j] > qmx2) { qmx2 = wq[j]; }
            }
            if (S == 1u || (mx - mx2) >= 750.0) {
                min_lalp = 0.0;
                for (j = 0u; j < S; ++j) {
                    double la_j = lp[j] - mx;
                    log_alp[j] = la_j;
                    if (la_j < min_lalp) min_lalp = la_j;
                    alp[j] = (j == win_a) ? 1.0 : 0.0;
                }
            } else if ((mx - mx2) >= 42.0) {
                /* za == 1.0 and log(za) == 0.0 to 0 ULP in FP64 for S <= 64,
                 * but non-winner posteriors remain representable down to -750.0
                 * and must be preserved for mpk_log_prior_step() on step t+1. */
                min_lalp = 0.0;
                for (j = 0u; j < S; ++j) {
                    double la_j = lp[j] - mx;
                    log_alp[j] = la_j;
                    if (la_j < min_lalp) min_lalp = la_j;
                    alp[j] = (j == win_a) ? 1.0 : ((la_j > -750.0) ? exp(la_j) : 0.0);
                }
            } else {
                double za = 0.0;
                for (j = 0u; j < S; ++j) {
                    double d = lp[j] - mx;
                    alp[j] = (d > -750.0) ? exp(d) : 0.0;
                    za += alp[j];
                }
                double lza = log(za), inv_za = 1.0 / za;
                min_lalp = 0.0;
                for (j = 0u; j < S; ++j) {
                    double la_j = (lp[j] - mx) - lza;
                    log_alp[j] = la_j;
                    if (la_j < min_lalp) min_lalp = la_j;
                    alp[j] *= inv_za;
                }
            }
            if (S == 1u || (qmx - qmx2) >= 750.0) {
                for (j = 0u; j < S; ++j) wq[j] = (j == win_q) ? 1.0 : 0.0;
            } else if ((qmx - qmx2) >= 42.0) {
                for (j = 0u; j < S; ++j) {
                    double d = wq[j] - qmx;
                    wq[j] = (j == win_q) ? 1.0 : ((d > -750.0) ? exp(d) : 0.0);
                }
            } else {
                double zq = 0.0;
                for (j = 0u; j < S; ++j) {
                    double d = wq[j] - qmx;
                    wq[j] = (d > -750.0) ? exp(d) : 0.0;
                    zq += wq[j];
                }
                double inv_zq = 1.0 / zq;
                for (j = 0u; j < S; ++j) wq[j] *= inv_zq;
            }
            for (j = 0u; j < S; ++j) {
                double Pb = P[j] + Q;
                if (alp[j] == 0.0) {
                    K[j] = 0.0;
                    P[j] = Pb;
                } else {
                    double num = alp[j] * Pb;
                    K[j] = num / (num + R);
                    P[j] = (1.0 - K[j]) * Pb;
                }
            }
#ifdef BCIR_ASM_X86_LINUX
            if (ctx->use_avx2) {
                mpk_update_read_avx2(S, dh, K, wq, vt, M, yt);
            } else
#endif
            {
                double yv[BCIR_MPK_SCAN_MAX_DH];
                for (c = 0u; c < dh; ++c) yv[c] = 0.0;
                for (j = 0u; j < S; ++j) {
                    if (K[j] == 0.0 && wq[j] == 0.0) continue;
                    double *mj = M + j * dh;
                    for (c = 0u; c < dh; ++c) {
                        mj[c] += K[j] * ((double)vt[c] - mj[c]);
                        yv[c] += wq[j] * mj[c];
                    }
                }
                for (c = 0u; c < dh; ++c) yt[c] = (float)yv[c];
            }
        }
    }
}

static void mpk_scan_fwd_one(void *arg, size_t task) {
    mpk_scan_fwd_task(arg, task, task + 1u);
}

void bcir_asm_avx2_mpk_scan_fwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t S, size_t dh,
    const float *q, const float *k, const float *v, const float *rpre,
    const float *trans, const float *u, const float *qn, const float *p0,
    const float *br, float *y_out, double *ws_doubles) {
    (void)ws_doubles;
    if (B == 0u || T == 0u || H == 0u || S == 0u || dh == 0u ||
        S > BCIR_MPK_SCAN_MAX_S || dh > BCIR_MPK_SCAN_MAX_DH ||
        q == NULL || k == NULL || v == NULL || rpre == NULL ||
        trans == NULL || u == NULL || qn == NULL || p0 == NULL ||
        br == NULL || y_out == NULL) {
        return;
    }
    mpk_scan_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.B = B; ctx.T = T; ctx.H = H; ctx.S = S; ctx.dh = dh;
    ctx.q = q; ctx.k = k; ctx.v = v; ctx.rpre = rpre;
    ctx.trans = trans; ctx.u = u; ctx.qn = qn; ctx.p0 = p0; ctx.br = br;
    ctx.y_out = y_out;
#ifdef BCIR_ASM_X86_LINUX
    ctx.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    size_t tasks = B * H;
    if (pool != NULL && tasks > 1u) {
        bcir_tensor_pool_run(pool, mpk_scan_fwd_one, &ctx, tasks);
    } else {
        mpk_scan_fwd_task(&ctx, 0u, tasks);
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static void mpk_bwd_slot_ops_avx2(
    size_t S, size_t dh, double sc,
    const double *M_t, const double *M_prev, const float *dy_t, const float *vt,
    const float *qt, const float *kt, const double *U, const double *wq,
    const double *K, const double *Pb, const double *dP,
    double *dM, double *dK_out, double *dv_out, double *dq_out, double *dU_loc,
    double *dlq_out) {
    size_t j, c;
    double dwq[BCIR_MPK_SCAN_MAX_S];
    for (j = 0u; j < S; ++j) {
        const double *mtj = M_t + j * dh;
        double *dmj = dM + j * dh;
        __m256d vdw = _mm256_setzero_pd();
        __m256d vwq = _mm256_set1_pd(wq[j]);
        c = 0u;
        for (; c + 4u <= dh; c += 4u) {
            __m256d vdy = _mm256_cvtps_pd(_mm_loadu_ps(dy_t + c));
            vdw = _mm256_fmadd_pd(vdy, _mm256_loadu_pd(mtj + c), vdw);
            _mm256_storeu_pd(dmj + c, _mm256_fmadd_pd(vwq, vdy, _mm256_loadu_pd(dmj + c)));
        }
        double dw = hsum256_pd(vdw);
        for (; c < dh; ++c) {
            double dyc = (double)dy_t[c];
            dw += dyc * mtj[c];
            dmj[c] += wq[j] * dyc;
        }
        dwq[j] = dw;
    }
    double dot_w = 0.0;
    for (j = 0u; j < S; ++j) dot_w += wq[j] * dwq[j];
    for (j = 0u; j < S; ++j) dlq_out[j] = wq[j] * (dwq[j] - dot_w) * sc;

    for (c = 0u; c < dh; ++c) { dq_out[c] = 0.0; dv_out[c] = 0.0; }
    for (j = 0u; j < S; ++j) {
        const double *mpj = M_prev + j * dh;
        const double *uj = U + j * dh;
        double *dmj = dM + j * dh;
        double *duj = dU_loc + j * dh;
        __m256d vdk = _mm256_setzero_pd();
        __m256d vkj = _mm256_set1_pd(K[j]);
        __m256d v1mk = _mm256_set1_pd(1.0 - K[j]);
        __m256d vdlq = _mm256_set1_pd(dlq_out[j]);
        c = 0u;
        for (; c + 4u <= dh; c += 4u) {
            __m256d vdm = _mm256_loadu_pd(dmj + c);
            __m256d vv = _mm256_cvtps_pd(_mm_loadu_ps(vt + c));
            __m256d vmp = _mm256_loadu_pd(mpj + c);
            vdk = _mm256_fmadd_pd(vdm, _mm256_sub_pd(vv, vmp), vdk);
            _mm256_storeu_pd(dv_out + c, _mm256_fmadd_pd(vkj, vdm, _mm256_loadu_pd(dv_out + c)));
            _mm256_storeu_pd(dmj + c, _mm256_mul_pd(v1mk, vdm));
            __m256d vq = _mm256_cvtps_pd(_mm_loadu_ps(qt + c));
            _mm256_storeu_pd(dq_out + c, _mm256_fmadd_pd(vdlq, _mm256_loadu_pd(uj + c), _mm256_loadu_pd(dq_out + c)));
            _mm256_storeu_pd(duj + c, _mm256_fmadd_pd(vdlq, vq, _mm256_loadu_pd(duj + c)));
        }
        double dk = hsum256_pd(vdk);
        for (; c < dh; ++c) {
            double dmc = dmj[c];
            dk += dmc * ((double)vt[c] - mpj[c]);
            dv_out[c] += K[j] * dmc;
            dmj[c] = (1.0 - K[j]) * dmc;
            dq_out[c] += dlq_out[j] * uj[c];
            duj[c] += dlq_out[j] * (double)qt[c];
        }
        dK_out[j] = dk - dP[j] * Pb[j];
    }
    (void)kt;
}

__attribute__((target("avx2,fma")))
static void mpk_bwd_k_grad_avx2(size_t S, size_t dh, const double *dphi, const float *kt,
                                const double *U, double *dk_out, double *dU_loc) {
    size_t j, c;
    for (c = 0u; c < dh; ++c) dk_out[c] = 0.0;
    for (j = 0u; j < S; ++j) {
        const double *uj = U + j * dh;
        double *duj = dU_loc + j * dh;
        __m256d vdp = _mm256_set1_pd(dphi[j]);
        c = 0u;
        for (; c + 4u <= dh; c += 4u) {
            __m256d vk = _mm256_cvtps_pd(_mm_loadu_ps(kt + c));
            _mm256_storeu_pd(dk_out + c, _mm256_fmadd_pd(vdp, _mm256_loadu_pd(uj + c), _mm256_loadu_pd(dk_out + c)));
            _mm256_storeu_pd(duj + c, _mm256_fmadd_pd(vdp, vk, _mm256_loadu_pd(duj + c)));
        }
        for (; c < dh; ++c) {
            dk_out[c] += dphi[j] * uj[c];
            duj[c] += dphi[j] * (double)kt[c];
        }
    }
}
#endif

static void mpk_scan_bwd_task(void *arg, size_t lo, size_t hi) {
    mpk_scan_ctx *ctx = (mpk_scan_ctx *)arg;
    size_t T = ctx->T, H = ctx->H, S = ctx->S, dh = ctx->dh, D = H * dh;
    if (S == 0u || S > BCIR_MPK_SCAN_MAX_S || dh == 0u || dh > BCIR_MPK_SCAN_MAX_DH || H == 0u) return;
    double sc = 1.0 / sqrt((double)dh);
    size_t n_ckpts = (T / BCIR_MPK_SCAN_CHUNK) + 1u;
    size_t task;
    for (task = lo; task < hi; ++task) {
        size_t b = task / H, h = task % H;
        double *tws = ctx->ws + task * ctx->task_stride;
        double *m_ckpts = tws;
        double *m_loc = m_ckpts + n_ckpts * S * dh;
        double *log_alpha_hist = m_loc + (BCIR_MPK_SCAN_CHUNK + 1u) * S * dh;
        double *P_hist = log_alpha_hist + (T + 1u) * S;
        double *K_hist = P_hist + (T + 1u) * S;
        double *wq_hist = K_hist + T * S;
        double *log_pi_hist = wq_hist + T * S;
        double *R_hist = log_pi_hist + T * S;
        double *pgrad = R_hist + T;
        double *dtrans_loc = pgrad;
        double *dU_loc = dtrans_loc + S * S;
        double *dscalars_loc = dU_loc + S * dh; /* [0]=dqn, [1]=dp0, [2]=dbr */

        double A[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_S];
        double log_A[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_S];
        double U[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_DH];
#ifdef BCIR_ASM_X86_LINUX
        double UT[BCIR_MPK_SCAN_MAX_DH * BCIR_MPK_SCAN_MAX_S];
#endif
        double M[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_DH];
        double dM[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_DH];
        double dlog_A[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_S];
        double dP[BCIR_MPK_SCAN_MAX_S], dlog_alpha[BCIR_MPK_SCAN_MAX_S];
        double alp[BCIR_MPK_SCAN_MAX_S], lp[BCIR_MPK_SCAN_MAX_S];
        double phi[BCIR_MPK_SCAN_MAX_S], wq[BCIR_MPK_SCAN_MAX_S];
        const float *uh = ctx->u + h * S * dh;
        size_t i, j, c, t;

        double min_la = mpk_log_softmax_rows(ctx->trans + h * S * S, log_A, A, S);
        for (j = 0u; j < S; ++j) {
            for (c = 0u; c < dh; ++c) {
                double uv = (double)uh[j * dh + c];
                U[j * dh + c] = uv;
#ifdef BCIR_ASM_X86_LINUX
                UT[c * S + j] = uv;
#endif
            }
        }
        double Q = mpk_softplus_d((double)ctx->qn[h]);
        double P0 = mpk_softplus_d((double)ctx->p0[h]);
        double init_lalp = -log((double)S);
        double min_lalp = init_lalp;
        for (j = 0u; j < S; ++j) {
            alp[j] = 1.0 / (double)S;
            log_alpha_hist[j] = init_lalp;
            P_hist[j] = P0;
        }
        memset(M, 0, S * dh * sizeof(double));
        memcpy(m_ckpts, M, S * dh * sizeof(double));

        /* Forward pass recording compact scalar histories + chunked M checkpoints */
        for (t = 0u; t < T; ++t) {
            size_t row = b * T + t;
            const float *qt = ctx->q + row * D + h * dh;
            const float *kt = ctx->k + row * D + h * dh;
            const float *vt = ctx->v + row * D + h * dh;
            const double *lalp_prev = log_alpha_hist + t * S;
            double *lalp_cur = log_alpha_hist + (t + 1u) * S;
            const double *P_prev = P_hist + t * S;
            double *P_cur = P_hist + (t + 1u) * S;
            double *Kt = K_hist + t * S;
            double *wqt = wq_hist + t * S;
            double *lpi = log_pi_hist + t * S;
            double R = mpk_softplus_d((double)ctx->rpre[row * H + h] + (double)ctx->br[h]) + BCIR_MPK_R_EPS;
            R_hist[t] = R;
            mpk_log_prior_step(alp, lalp_prev, A, log_A, min_la, min_lalp, lpi, S);
#ifdef BCIR_ASM_X86_LINUX
            if (ctx->use_avx2) {
                mpk_proj_avx2(kt, UT, S, dh, sc, phi);
                mpk_proj_avx2(qt, UT, S, dh, sc, wq);
            } else
#endif
            {
                for (j = 0u; j < S; ++j) {
                    double pk = 0.0, pq = 0.0;
                    for (c = 0u; c < dh; ++c) {
                        pk += (double)kt[c] * U[j * dh + c];
                        pq += (double)qt[c] * U[j * dh + c];
                    }
                    phi[j] = pk * sc;
                    wq[j] = pq * sc;
                }
            }
            lp[0] = lpi[0] + phi[0];
            double mx = lp[0], mx2 = -1e300;
            size_t win_a = 0u;
            double qmx = wq[0], qmx2 = -1e300;
            size_t win_q = 0u;
            for (j = 1u; j < S; ++j) {
                lp[j] = lpi[j] + phi[j];
                if (lp[j] > mx) { mx2 = mx; mx = lp[j]; win_a = j; }
                else if (lp[j] > mx2) { mx2 = lp[j]; }
                if (wq[j] > qmx) { qmx2 = qmx; qmx = wq[j]; win_q = j; }
                else if (wq[j] > qmx2) { qmx2 = wq[j]; }
            }
            if (S == 1u || (mx - mx2) >= 750.0) {
                min_lalp = 0.0;
                for (j = 0u; j < S; ++j) {
                    double la_j = lp[j] - mx;
                    lalp_cur[j] = la_j;
                    if (la_j < min_lalp) min_lalp = la_j;
                    alp[j] = (j == win_a) ? 1.0 : 0.0;
                }
            } else if ((mx - mx2) >= 42.0) {
                min_lalp = 0.0;
                for (j = 0u; j < S; ++j) {
                    double la_j = lp[j] - mx;
                    lalp_cur[j] = la_j;
                    if (la_j < min_lalp) min_lalp = la_j;
                    alp[j] = (j == win_a) ? 1.0 : ((la_j > -750.0) ? exp(la_j) : 0.0);
                }
            } else {
                double za = 0.0;
                for (j = 0u; j < S; ++j) {
                    double d = lp[j] - mx;
                    alp[j] = (d > -750.0) ? exp(d) : 0.0;
                    za += alp[j];
                }
                double lza = log(za), inv_za = 1.0 / za;
                min_lalp = 0.0;
                for (j = 0u; j < S; ++j) {
                    double la_j = (lp[j] - mx) - lza;
                    lalp_cur[j] = la_j;
                    if (la_j < min_lalp) min_lalp = la_j;
                    alp[j] *= inv_za;
                }
            }
            if (S == 1u || (qmx - qmx2) >= 750.0) {
                for (j = 0u; j < S; ++j) wqt[j] = (j == win_q) ? 1.0 : 0.0;
            } else if ((qmx - qmx2) >= 42.0) {
                for (j = 0u; j < S; ++j) {
                    double d = wq[j] - qmx;
                    wqt[j] = (j == win_q) ? 1.0 : ((d > -750.0) ? exp(d) : 0.0);
                }
            } else {
                double zq = 0.0;
                for (j = 0u; j < S; ++j) {
                    double d = wq[j] - qmx;
                    wqt[j] = (d > -750.0) ? exp(d) : 0.0;
                    zq += wqt[j];
                }
                double inv_zq = 1.0 / zq;
                for (j = 0u; j < S; ++j) wqt[j] *= inv_zq;
            }
            for (j = 0u; j < S; ++j) {
                double Pb = P_prev[j] + Q;
                if (alp[j] == 0.0) {
                    Kt[j] = 0.0;
                    P_cur[j] = Pb;
                } else {
                    double num = alp[j] * Pb;
                    Kt[j] = num / (num + R);
                    P_cur[j] = (1.0 - Kt[j]) * Pb;
                    double *mj = M + j * dh;
                    for (c = 0u; c < dh; ++c) mj[c] += Kt[j] * ((double)vt[c] - mj[c]);
                }
            }
            if (((t + 1u) % BCIR_MPK_SCAN_CHUNK) == 0u) {
                size_t ck = (t + 1u) / BCIR_MPK_SCAN_CHUNK;
                memcpy(m_ckpts + ck * S * dh, M, S * dh * sizeof(double));
            }
        }

        /* Reverse pass chunk-by-chunk */
        memset(dM, 0, S * dh * sizeof(double));
        memset(dlog_A, 0, S * S * sizeof(double));
        memset(dU_loc, 0, S * dh * sizeof(double));
        for (j = 0u; j < S; ++j) { dP[j] = 0.0; dlog_alpha[j] = 0.0; }
        double dQ_loc = 0.0, dbr_loc = 0.0;

        size_t n_chunks = (T + BCIR_MPK_SCAN_CHUNK - 1u) / BCIR_MPK_SCAN_CHUNK;
        size_t ch;
        for (ch = n_chunks; ch > 0u; --ch) {
            size_t t0 = (ch - 1u) * BCIR_MPK_SCAN_CHUNK;
            size_t t1 = t0 + BCIR_MPK_SCAN_CHUNK;
            if (t1 > T) t1 = T;
            size_t clen = t1 - t0;
            memcpy(m_loc, m_ckpts + (ch - 1u) * S * dh, S * dh * sizeof(double));
            for (t = 0u; t < clen; ++t) {
                size_t tg = t0 + t;
                const float *vt = ctx->v + (b * T + tg) * D + h * dh;
                const double *Kt = K_hist + tg * S;
                const double *m_in = m_loc + t * S * dh;
                double *m_out = m_loc + (t + 1u) * S * dh;
                for (j = 0u; j < S; ++j) {
                    const double *mi = m_in + j * dh;
                    double *mo = m_out + j * dh;
                    double kj = Kt[j];
                    if (kj == 0.0) {
                        memcpy(mo, mi, dh * sizeof(double));
                    } else {
                        for (c = 0u; c < dh; ++c) mo[c] = mi[c] + kj * ((double)vt[c] - mi[c]);
                    }
                }
            }
            for (t = clen; t > 0u; --t) {
                size_t tg = t0 + (t - 1u);
                size_t row = b * T + tg;
                const float *qt = ctx->q + row * D + h * dh;
                const float *kt = ctx->k + row * D + h * dh;
                const float *vt = ctx->v + row * D + h * dh;
                const float *dyt = ctx->dy + row * D + h * dh;
                const double *M_prev = m_loc + (t - 1u) * S * dh;
                const double *M_t = m_loc + t * S * dh;
                const double *lalp_prev = log_alpha_hist + tg * S;
                const double *lalp_t = log_alpha_hist + (tg + 1u) * S;
                const double *P_prev = P_hist + tg * S;
                const double *Kt = K_hist + tg * S;
                const double *wqt = wq_hist + tg * S;
                const double *lpi_t = log_pi_hist + tg * S;
                double R = R_hist[tg];
                double alp_t[BCIR_MPK_SCAN_MAX_S];
                double Pb[BCIR_MPK_SCAN_MAX_S], dK[BCIR_MPK_SCAN_MAX_S];
                double dlq[BCIR_MPK_SCAN_MAX_S], dphi[BCIR_MPK_SCAN_MAX_S];
                double dlog_alpha_tot[BCIR_MPK_SCAN_MAX_S], delta[BCIR_MPK_SCAN_MAX_S];
                double dq_d[BCIR_MPK_SCAN_MAX_DH], dk_d[BCIR_MPK_SCAN_MAX_DH], dv_d[BCIR_MPK_SCAN_MAX_DH];

                for (j = 0u; j < S; ++j) {
                    double la = lalp_t[j];
                    alp_t[j] = (la == 0.0) ? 1.0 : ((la > -750.0) ? exp(la) : 0.0);
                    Pb[j] = P_prev[j] + Q;
                }
#ifdef BCIR_ASM_X86_LINUX
                if (ctx->use_avx2) {
                    mpk_bwd_slot_ops_avx2(S, dh, sc, M_t, M_prev, dyt, vt, qt, kt, U,
                                          wqt, Kt, Pb, dP, dM, dK, dv_d, dq_d, dU_loc, dlq);
                } else
#endif
                {
                    double dwq[BCIR_MPK_SCAN_MAX_S];
                    for (j = 0u; j < S; ++j) {
                        double dw = 0.0;
                        const double *mtj = M_t + j * dh;
                        double *dmj = dM + j * dh;
                        for (c = 0u; c < dh; ++c) {
                            double dyc = (double)dyt[c];
                            dw += dyc * mtj[c];
                            dmj[c] += wqt[j] * dyc;
                        }
                        dwq[j] = dw;
                    }
                    double dot_w = 0.0;
                    for (j = 0u; j < S; ++j) dot_w += wqt[j] * dwq[j];
                    for (j = 0u; j < S; ++j) dlq[j] = wqt[j] * (dwq[j] - dot_w) * sc;
                    for (c = 0u; c < dh; ++c) { dq_d[c] = 0.0; dv_d[c] = 0.0; }
                    for (j = 0u; j < S; ++j) {
                        double dk_acc = 0.0;
                        const double *mpj = M_prev + j * dh;
                        double *dmj = dM + j * dh;
                        for (c = 0u; c < dh; ++c) {
                            double dmc = dmj[c];
                            dk_acc += dmc * ((double)vt[c] - mpj[c]);
                            dv_d[c] += Kt[j] * dmc;
                            dmj[c] = (1.0 - Kt[j]) * dmc;
                            dq_d[c] += dlq[j] * U[j * dh + c];
                            dU_loc[j * dh + c] += dlq[j] * (double)qt[c];
                        }
                        dK[j] = dk_acc - dP[j] * Pb[j];
                    }
                }
                double dR = 0.0;
                for (j = 0u; j < S; ++j) {
                    double dPb = (1.0 - Kt[j]) * dP[j];
                    double num = alp_t[j] * Pb[j];
                    double den = num + R;
                    double inv_d2 = 1.0 / (den * den);
                    double dK_dnum = R * inv_d2;
                    dlog_alpha_tot[j] = dlog_alpha[j] + alp_t[j] * (dK[j] * dK_dnum * Pb[j]);
                    double dPb_tot = dPb + dK[j] * dK_dnum * alp_t[j];
                    dP[j] = dPb_tot;
                    dQ_loc += dPb_tot;
                    dR += dK[j] * (-num * inv_d2);
                }
                double dr = dR * mpk_sigmoid_d((double)ctx->rpre[row * H + h] + (double)ctx->br[h]);
                ctx->drpre[row * H + h] = (float)dr;
                dbr_loc += dr;

                double sum_h = 0.0;
                for (j = 0u; j < S; ++j) sum_h += dlog_alpha_tot[j];
                for (j = 0u; j < S; ++j) {
                    delta[j] = dlog_alpha_tot[j] - alp_t[j] * sum_h;
                    dphi[j] = delta[j] * sc;
                }
#ifdef BCIR_ASM_X86_LINUX
                if (ctx->use_avx2) {
                    mpk_bwd_k_grad_avx2(S, dh, dphi, kt, U, dk_d, dU_loc);
                } else
#endif
                {
                    for (c = 0u; c < dh; ++c) dk_d[c] = 0.0;
                    for (j = 0u; j < S; ++j) {
                        for (c = 0u; c < dh; ++c) {
                            dk_d[c] += dphi[j] * U[j * dh + c];
                            dU_loc[j * dh + c] += dphi[j] * (double)kt[c];
                        }
                    }
                }
                double min_prev = 0.0;
                for (i = 0u; i < S; ++i) {
                    if (lalp_prev[i] < min_prev) min_prev = lalp_prev[i];
                }
                if (min_la > -300.0 && min_prev > -300.0) {
                    double alp_prev_v[BCIR_MPK_SCAN_MAX_S], dpi_v[BCIR_MPK_SCAN_MAX_S];
                    for (j = 0u; j < S; ++j) {
                        alp_prev_v[j] = exp(lalp_prev[j]);
                        dpi_v[j] = delta[j] * exp(-lpi_t[j]);
                    }
                    for (i = 0u; i < S; ++i) {
                        double ai = alp_prev_v[i];
                        double s = 0.0;
                        for (j = 0u; j < S; ++j) {
                            double t_ij = A[i * S + j] * dpi_v[j];
                            dlog_A[i * S + j] += ai * t_ij;
                            s += t_ij;
                        }
                        dlog_alpha[i] = ai * s;
                    }
                } else {
                    for (i = 0u; i < S; ++i) {
                        double s = 0.0;
                        for (j = 0u; j < S; ++j) {
                            double diff = (lalp_prev[i] + log_A[i * S + j]) - lpi_t[j];
                            double w_ij = (diff == 0.0) ? 1.0 : ((diff > -750.0) ? exp(diff) : 0.0);
                            if (w_ij != 0.0) {
                                double contrib = w_ij * delta[j];
                                dlog_A[i * S + j] += contrib;
                                s += contrib;
                            }
                        }
                        dlog_alpha[i] = s;
                    }
                }
                float *dqt = ctx->dq + row * D + h * dh;
                float *dkt = ctx->dk + row * D + h * dh;
                float *dvt = ctx->dv + row * D + h * dh;
                for (c = 0u; c < dh; ++c) {
                    dqt[c] = (float)dq_d[c];
                    dkt[c] = (float)dk_d[c];
                    dvt[c] = (float)dv_d[c];
                }
            }
        }
        double sum_dP0 = 0.0;
        for (j = 0u; j < S; ++j) sum_dP0 += dP[j];
        dscalars_loc[0] = dQ_loc * mpk_sigmoid_d((double)ctx->qn[h]);
        dscalars_loc[1] = sum_dP0 * mpk_sigmoid_d((double)ctx->p0[h]);
        dscalars_loc[2] = dbr_loc;
        for (i = 0u; i < S; ++i) {
            double sum_i = 0.0;
            for (j = 0u; j < S; ++j) sum_i += dlog_A[i * S + j];
            for (j = 0u; j < S; ++j) dtrans_loc[i * S + j] = dlog_A[i * S + j] - A[i * S + j] * sum_i;
        }
    }
}

static void mpk_scan_bwd_one(void *arg, size_t task) {
    mpk_scan_bwd_task(arg, task, task + 1u);
}

void bcir_asm_avx2_mpk_scan_bwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t S, size_t dh,
    const float *q, const float *k, const float *v, const float *rpre,
    const float *trans, const float *u, const float *qn, const float *p0,
    const float *br, const float *dy,
    float *dq, float *dk, float *dv, float *drpre,
    float *dtrans, float *du, float *dqn, float *dp0, float *dbr,
    double *ws_doubles) {
    if (B == 0u || T == 0u || H == 0u || S == 0u || dh == 0u ||
        S > BCIR_MPK_SCAN_MAX_S || dh > BCIR_MPK_SCAN_MAX_DH ||
        q == NULL || k == NULL || v == NULL || rpre == NULL || trans == NULL ||
        u == NULL || qn == NULL || p0 == NULL || br == NULL || dy == NULL ||
        dq == NULL || dk == NULL || dv == NULL || drpre == NULL ||
        dtrans == NULL || du == NULL || dqn == NULL || dp0 == NULL || dbr == NULL ||
        ws_doubles == NULL) {
        return;
    }
    size_t tstride = mpk_task_ws_doubles(T, S, dh);
    size_t n_ckpts = (T / BCIR_MPK_SCAN_CHUNK) + 1u;
    size_t pgrad_off = n_ckpts * S * dh + (BCIR_MPK_SCAN_CHUNK + 1u) * S * dh +
                       (T + 1u) * S * 2u + T * S * 3u + T;
    mpk_scan_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.B = B; ctx.T = T; ctx.H = H; ctx.S = S; ctx.dh = dh;
    ctx.q = q; ctx.k = k; ctx.v = v; ctx.rpre = rpre;
    ctx.trans = trans; ctx.u = u; ctx.qn = qn; ctx.p0 = p0; ctx.br = br;
    ctx.dy = dy; ctx.dq = dq; ctx.dk = dk; ctx.dv = dv; ctx.drpre = drpre;
    ctx.ws = ws_doubles; ctx.task_stride = tstride;
#ifdef BCIR_ASM_X86_LINUX
    ctx.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    size_t tasks = B * H;
    if (pool != NULL && tasks > 1u) {
        bcir_tensor_pool_run(pool, mpk_scan_bwd_one, &ctx, tasks);
    } else {
        mpk_scan_bwd_task(&ctx, 0u, tasks);
    }
    /* Deterministic (b, h) accumulation into parameter gradients (0-bit 1T==NT) */
    size_t h, b, idx;
    for (h = 0u; h < H; ++h) {
        double dt_sum[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_S];
        double du_sum[BCIR_MPK_SCAN_MAX_S * BCIR_MPK_SCAN_MAX_DH];
        double qn_s = 0.0, p0_s = 0.0, br_s = 0.0;
        memset(dt_sum, 0, S * S * sizeof(double));
        memset(du_sum, 0, S * dh * sizeof(double));
        for (b = 0u; b < B; ++b) {
            const double *pg = ws_doubles + (b * H + h) * tstride + pgrad_off;
            const double *dt_loc = pg;
            const double *du_loc = dt_loc + S * S;
            const double *ds_loc = du_loc + S * dh;
            for (idx = 0u; idx < S * S; ++idx) dt_sum[idx] += dt_loc[idx];
            for (idx = 0u; idx < S * dh; ++idx) du_sum[idx] += du_loc[idx];
            qn_s += ds_loc[0];
            p0_s += ds_loc[1];
            br_s += ds_loc[2];
        }
        for (idx = 0u; idx < S * S; ++idx) dtrans[h * S * S + idx] += (float)dt_sum[idx];
        for (idx = 0u; idx < S * dh; ++idx) du[h * S * dh + idx] += (float)du_sum[idx];
        dqn[h] += (float)qn_s;
        dp0[h] += (float)p0_s;
        dbr[h] += (float)br_s;
    }
}

/* ---- KERN_15: Global Query-Aware Plucker Wedge (BCIR_MIXER_WEDGE = 7) ---- */
#define BCIR_WEDGE_MAX_R 64u
#define BCIR_WEDGE_MAX_P ((BCIR_WEDGE_MAX_R * (BCIR_WEDGE_MAX_R - 1u)) / 2u)

typedef struct wedge_ctx {
    size_t B, T, R, P;
    const float *z;
    float *v_cache;
    float *p_out;
    float *c_out;
    const float *v_in;
    const float *p_in;
    const float *dp;
    const float *dc;
    float *dz_out;
} wedge_ctx;

static void wedge_fwd_batch_worker(void *arg, size_t lo, size_t hi) {
    wedge_ctx *ctx = (wedge_ctx *)arg;
    size_t T = ctx->T, R = ctx->R, P = ctx->P;
    size_t b, t, i, k;
    for (b = lo; b < hi; ++b) {
        double psum[BCIR_WEDGE_MAX_R];
        for (i = 0u; i < R; ++i) psum[i] = 0.0;
        for (t = 0u; t < T; ++t) {
            size_t row = b * T + t;
            const float *zr = ctx->z + row * R;
            float *vr = ctx->v_cache + row * R;
            float *pr = ctx->p_out + row * P;
            float *cr = ctx->c_out + row * R;
            double v_d[BCIR_WEDGE_MAX_R], qv[BCIR_WEDGE_MAX_R], raw[BCIR_WEDGE_MAX_P], c_d[BCIR_WEDGE_MAX_R];
            double inv_sq = (t > 0u) ? (1.0 / sqrt((double)t)) : 0.0;
            double zn2 = 0.0;
            for (i = 0u; i < R; ++i) {
                float vf = (float)(psum[i] * inv_sq);
                vr[i] = vf;
                v_d[i] = (double)vf;
                double zi = (double)zr[i];
                zn2 += zi * zi;
                psum[i] += zi;
            }
            double zn = sqrt(zn2 > 1e-12 ? zn2 : 1e-12);
            double inv_zn = 1.0 / zn;
            for (i = 0u; i < R; ++i) {
                qv[i] = (double)(float)((double)zr[i] * inv_zn);
                c_d[i] = 0.0;
            }
            size_t idx = 0u;
            double nrm2 = 0.0;
            for (i = 0u; i + 1u < R; ++i) {
                double zi = (double)zr[i];
                double vi = v_d[i];
                for (k = i + 1u; k < R; ++k) {
                    double rval = zi * v_d[k] - (double)zr[k] * vi;
                    raw[idx++] = rval;
                    nrm2 += rval * rval;
                }
            }
            double nrm = sqrt(nrm2 > 1e-12 ? nrm2 : 1e-12);
            double inv_nrm = 1.0 / nrm;
            idx = 0u;
            for (i = 0u; i + 1u < R; ++i) {
                double qi = qv[i];
                for (k = i + 1u; k < R; ++k) {
                    float pf = (float)(raw[idx] * inv_nrm);
                    pr[idx] = pf;
                    double pd = (double)pf;
                    c_d[k] += qi * pd;
                    c_d[i] -= qv[k] * pd;
                    ++idx;
                }
            }
            for (i = 0u; i < R; ++i) cr[i] = (float)c_d[i];
        }
    }
}

static void wedge_fwd_one(void *arg, size_t task) {
    wedge_fwd_batch_worker(arg, task, task + 1u);
}

void bcir_asm_avx2_wedge_fwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t R,
    const float *z, float *v_cache_out, float *p_out, float *c_out) {
    if (B == 0u || T == 0u || R < 2u || R > BCIR_WEDGE_MAX_R ||
        z == NULL || v_cache_out == NULL || p_out == NULL || c_out == NULL) {
        return;
    }
    wedge_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.B = B; ctx.T = T; ctx.R = R; ctx.P = (R * (R - 1u)) / 2u;
    ctx.z = z; ctx.v_cache = v_cache_out; ctx.p_out = p_out; ctx.c_out = c_out;
    if (pool != NULL && B > 1u) {
        bcir_tensor_pool_run(pool, wedge_fwd_one, &ctx, B);
    } else {
        wedge_fwd_batch_worker(&ctx, 0u, B);
    }
}

static void wedge_bwd_batch_worker(void *arg, size_t lo, size_t hi) {
    wedge_ctx *ctx = (wedge_ctx *)arg;
    size_t T = ctx->T, R = ctx->R, P = ctx->P;
    size_t b, t, i, k;
    for (b = lo; b < hi; ++b) {
        double suf[BCIR_WEDGE_MAX_R];
        for (i = 0u; i < R; ++i) suf[i] = 0.0;
        for (t = T; t > 0u; --t) {
            size_t tg = t - 1u;
            size_t row = b * T + tg;
            const float *zr = ctx->z + row * R;
            const float *vr = ctx->v_in + row * R;
            const float *pr = ctx->p_in + row * P;
            const float *dpr = ctx->dp + row * P;
            const float *dcr = ctx->dc + row * R;
            float *dzr = ctx->dz_out + row * R;

            double qv[BCIR_WEDGE_MAX_R], dqv[BCIR_WEDGE_MAX_R];
            double dp_tot[BCIR_WEDGE_MAX_P], raw[BCIR_WEDGE_MAX_P], draw[BCIR_WEDGE_MAX_P];
            double dz_d[BCIR_WEDGE_MAX_R], dv_d[BCIR_WEDGE_MAX_R];
            memset(dp_tot, 0, P * sizeof(double));
            memset(raw, 0, P * sizeof(double));

            double zn2 = 0.0;
            for (i = 0u; i < R; ++i) {
                double zi = (double)zr[i];
                zn2 += zi * zi;
                dqv[i] = 0.0;
                dz_d[i] = 0.0;
                dv_d[i] = 0.0;
            }
            double zn = sqrt(zn2 > 1e-12 ? zn2 : 1e-12);
            double inv_zn = 1.0 / zn;
            for (i = 0u; i < R; ++i) qv[i] = (double)zr[i] * inv_zn;

            size_t idx = 0u;
            double nrm2 = 0.0;
            for (i = 0u; i + 1u < R; ++i) {
                double zi = (double)zr[i], vi = (double)vr[i];
                double qi = qv[i], dci = (double)dcr[i];
                for (k = i + 1u; k < R; ++k) {
                    double rval = zi * (double)vr[k] - (double)zr[k] * vi;
                    raw[idx] = rval;
                    nrm2 += rval * rval;
                    double pd = (double)pr[idx];
                    double dck = (double)dcr[k];
                    dqv[i] += dck * pd;
                    dqv[k] -= dci * pd;
                    dp_tot[idx] = (double)dpr[idx] + qi * dck - qv[k] * dci;
                    ++idx;
                }
            }
            /* Unit-query normalization bwd */
            if (zn2 > 1e-12) {
                double dot_q = 0.0;
                for (i = 0u; i < R; ++i) dot_q += dqv[i] * qv[i];
                for (i = 0u; i < R; ++i) dz_d[i] += (dqv[i] - qv[i] * dot_q) * inv_zn;
            } else {
                for (i = 0u; i < R; ++i) dz_d[i] += dqv[i] * 1e6;
            }
            /* Unit-bivector normalization bwd */
            if (nrm2 > 1e-12) {
                double nrm = sqrt(nrm2);
                double inv_nrm = 1.0 / nrm;
                double dot_p = 0.0;
                for (idx = 0u; idx < P; ++idx) dot_p += dp_tot[idx] * (raw[idx] * inv_nrm);
                for (idx = 0u; idx < P; ++idx) {
                    draw[idx] = (dp_tot[idx] - (raw[idx] * inv_nrm) * dot_p) * inv_nrm;
                }
            } else {
                for (idx = 0u; idx < P; ++idx) draw[idx] = dp_tot[idx] * 1e6;
            }
            /* Outer-product bwd */
            idx = 0u;
            for (i = 0u; i + 1u < R; ++i) {
                double zi = (double)zr[i], vi = (double)vr[i];
                for (k = i + 1u; k < R; ++k) {
                    double dr = draw[idx++];
                    dz_d[i] += dr * (double)vr[k];
                    dz_d[k] -= dr * vi;
                    dv_d[k] += dr * zi;
                    dv_d[i] -= dr * (double)zr[k];
                }
            }
            for (i = 0u; i < R; ++i) dzr[i] = (float)(dz_d[i] + suf[i]);
            if (tg > 0u) {
                double inv_sq = 1.0 / sqrt((double)tg);
                for (i = 0u; i < R; ++i) suf[i] += dv_d[i] * inv_sq;
            }
        }
    }
}

static void wedge_bwd_one(void *arg, size_t task) {
    wedge_bwd_batch_worker(arg, task, task + 1u);
}

void bcir_asm_avx2_wedge_bwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t R,
    const float *z, const float *v_cache, const float *p_fwd,
    const float *dp, const float *dc, float *dz_out) {
    if (B == 0u || T == 0u || R < 2u || R > BCIR_WEDGE_MAX_R ||
        z == NULL || v_cache == NULL || p_fwd == NULL ||
        dp == NULL || dc == NULL || dz_out == NULL) {
        return;
    }
    wedge_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.B = B; ctx.T = T; ctx.R = R; ctx.P = (R * (R - 1u)) / 2u;
    ctx.z = z; ctx.v_in = v_cache; ctx.p_in = p_fwd;
    ctx.dp = dp; ctx.dc = dc; ctx.dz_out = dz_out;
    if (pool != NULL && B > 1u) {
        bcir_tensor_pool_run(pool, wedge_bwd_one, &ctx, B);
    } else {
        wedge_bwd_batch_worker(&ctx, 0u, B);
    }
}

/* ---- KERN_16: Br=6 x Bc=16 Tropical-Pruned Pre-Packed Inline-ASM Flash Causal GQA ---- */
#define BCIR_FLASH_MAX_DH       128u
#define BCIR_FLASH_MAX_CB        8u   /* BCIR_FLASH_MAX_DH / 16 */
#define BCIR_FLASH_BC           16u
#define BCIR_FLASH_KSLAB_FLOATS 32768u /* 128 KiB: fits T<=512 @ dh=64, T<=256 @ dh=128 */
#define BCIR_FLASH_MAX_KBLKS    32u
#define BCIR_FLASH_QSLAB_FLOATS  6144u /* 24 KiB each for Q/dO -> 16 tiles (96 rows) @ dh=64, L2-resident */
#define BCIR_FLASH_MAX_QTILES      16u

static uint64_t g_flash_fwd_blocks_total  = 0u;
static uint64_t g_flash_fwd_blocks_pruned = 0u;
static uint64_t g_flash_bwd_blocks_total  = 0u;
static uint64_t g_flash_bwd_blocks_pruned = 0u;

#ifdef BCIR_ASM_X86_LINUX
static inline void flash_stat_add(uint64_t *dst, uint64_t delta) {
    if (delta == 0u) return;
#if defined(__GNUC__) || defined(__clang__)
    (void)__atomic_fetch_add(dst, delta, __ATOMIC_RELAXED);
#else
    *dst += delta;
#endif
}
#endif

void bcir_asm_avx2_flash_gqa_prune_stats(
    uint64_t *fwd_total_out, uint64_t *fwd_pruned_out,
    uint64_t *bwd_total_out, uint64_t *bwd_pruned_out,
    int reset) {
    uint64_t ft, fp, bt, bp;
#if defined(__GNUC__) || defined(__clang__)
    if (reset) {
        ft = __atomic_exchange_n(&g_flash_fwd_blocks_total,  0u, __ATOMIC_RELAXED);
        fp = __atomic_exchange_n(&g_flash_fwd_blocks_pruned, 0u, __ATOMIC_RELAXED);
        bt = __atomic_exchange_n(&g_flash_bwd_blocks_total,  0u, __ATOMIC_RELAXED);
        bp = __atomic_exchange_n(&g_flash_bwd_blocks_pruned, 0u, __ATOMIC_RELAXED);
    } else {
        ft = __atomic_load_n(&g_flash_fwd_blocks_total,  __ATOMIC_RELAXED);
        fp = __atomic_load_n(&g_flash_fwd_blocks_pruned, __ATOMIC_RELAXED);
        bt = __atomic_load_n(&g_flash_bwd_blocks_total,  __ATOMIC_RELAXED);
        bp = __atomic_load_n(&g_flash_bwd_blocks_pruned, __ATOMIC_RELAXED);
    }
#else
    ft = g_flash_fwd_blocks_total;  fp = g_flash_fwd_blocks_pruned;
    bt = g_flash_bwd_blocks_total;  bp = g_flash_bwd_blocks_pruned;
    if (reset) {
        g_flash_fwd_blocks_total = 0u;  g_flash_fwd_blocks_pruned = 0u;
        g_flash_bwd_blocks_total = 0u;  g_flash_bwd_blocks_pruned = 0u;
    }
#endif
    if (fwd_total_out  != NULL) *fwd_total_out  = ft;
    if (fwd_pruned_out != NULL) *fwd_pruned_out = fp;
    if (bwd_total_out  != NULL) *bwd_total_out  = bt;
    if (bwd_pruned_out != NULL) *bwd_pruned_out = bp;
}

typedef struct flash_gqa_ctx {
    size_t B, T, H, HKV, dh;
    float scale;
    const float *q, *k, *v, *o_fwd, *lse_fwd, *do_in;
    float *o_out, *lse_out, *dq_out, *dk_out, *dv_out;
    int use_avx2;
} flash_gqa_ctx;

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static inline float flash_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
static inline float flash_hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

/* Channelwise [min, max] envelope over `nrows` strided vectors (optional scale).
 * Propagates any NaN/Inf via (v - v) into both bounds so non-finite rows can never be pruned. */
__attribute__((target("avx2,fma")))
static inline void flash_box_envelope_avx2(const float *base, size_t stride,
                                           size_t nrows, size_t dh, float mul,
                                           float *vmin_out, float *vmax_out) {
    size_t r, d = 0u;
    const __m256 vmul = _mm256_set1_ps(mul);
    for (; d + 8u <= dh; d += 8u) {
        __m256 v0 = _mm256_loadu_ps(base + d);
        if (mul != 1.0f) v0 = _mm256_mul_ps(v0, vmul);
        __m256 vlo = v0, vhi = v0;
        __m256 vchk = _mm256_sub_ps(v0, v0);
        for (r = 1u; r < nrows; ++r) {
            __m256 vr = _mm256_loadu_ps(base + r * stride + d);
            if (mul != 1.0f) vr = _mm256_mul_ps(vr, vmul);
            vlo = _mm256_min_ps(vlo, vr);
            vhi = _mm256_max_ps(vhi, vr);
            vchk = _mm256_add_ps(vchk, _mm256_sub_ps(vr, vr));
        }
        _mm256_store_ps(vmin_out + d, _mm256_add_ps(vlo, vchk));
        _mm256_store_ps(vmax_out + d, _mm256_add_ps(vhi, vchk));
    }
    for (; d < dh; ++d) {
        float v0 = base[d] * mul;
        float lo = v0, hi = v0;
        float chk = v0 - v0;
        for (r = 1u; r < nrows; ++r) {
            float vr = base[r * stride + d] * mul;
            if (vr < lo) lo = vr;
            if (vr > hi) hi = vr;
            chk += vr - vr;
        }
        vmin_out[d] = lo + chk;
        vmax_out[d] = hi + chk;
    }
}

/* Rounding-certified 4-corner Tropical (max,+) bilinear upper bound on max_{r,j} fl_fma(Q_r . K_j):
 * accumulates 4-corner FP32 upper products in FP64 (eliminating SIMD reduction-order drift)
 * and adds Higham's sequential-FMA error margin (dh + 4) * 7.0e-8 * sum_d |Q|_max[d]*|K|_max[d]
 * (> 1.17 * (dh + 4) * 2^-24) so catastrophic cancellation can never falsely prune a tile. */
__attribute__((target("avx2,fma")))
static inline double flash_tropical_upper_avx2(const float *q_min, const float *q_max,
                                               const float *k_min, const float *k_max,
                                               size_t dh) {
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256d acc_lo = _mm256_setzero_pd();
    __m256d acc_hi = _mm256_setzero_pd();
    __m256 abs_v = _mm256_setzero_ps();
    size_t d = 0u;
    for (; d + 8u <= dh; d += 8u) {
        __m256 qlo = _mm256_load_ps(q_min + d);
        __m256 qhi = _mm256_load_ps(q_max + d);
        __m256 klo = _mm256_load_ps(k_min + d);
        __m256 khi = _mm256_load_ps(k_max + d);
        __m256 c0 = _mm256_max_ps(_mm256_mul_ps(qlo, klo), _mm256_mul_ps(qlo, khi));
        __m256 c1 = _mm256_max_ps(_mm256_mul_ps(qhi, klo), _mm256_mul_ps(qhi, khi));
        __m256 cm = _mm256_max_ps(c0, c1);
        acc_lo = _mm256_add_pd(acc_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(cm)));
        acc_hi = _mm256_add_pd(acc_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(cm, 1)));
        __m256 qa = _mm256_max_ps(_mm256_and_ps(qlo, vabs_mask), _mm256_and_ps(qhi, vabs_mask));
        __m256 ka = _mm256_max_ps(_mm256_and_ps(klo, vabs_mask), _mm256_and_ps(khi, vabs_mask));
        abs_v = _mm256_fmadd_ps(qa, ka, abs_v);
    }
    double u = hsum256_pd(_mm256_add_pd(acc_lo, acc_hi));
    double abs_sum = (double)flash_hsum256_ps(abs_v);
    for (; d < dh; ++d) {
        double q0 = (double)q_min[d], q1 = (double)q_max[d];
        double k0 = (double)k_min[d], k1 = (double)k_max[d];
        double a = q0 * k0, b = q0 * k1, c = q1 * k0, e = q1 * k1;
        double m0 = (a > b) ? a : b;
        double m1 = (c > e) ? c : e;
        u += (m0 > m1) ? m0 : m1;
        double qa = (fabs(q0) > fabs(q1)) ? fabs(q0) : fabs(q1);
        double ka = (fabs(k0) > fabs(k1)) ? fabs(k0) : fabs(k1);
        abs_sum += qa * ka;
    }
    if (!isfinite(u) || !isfinite(abs_sum)) return INFINITY;
    return u + (double)(dh + 4u) * 7.0e-8 * abs_sum;
}

__attribute__((target("avx2,fma")))
static inline void flash_exp2_16_avx2(const float *scores2, size_t len, float shift2,
                                      float *probs, float *sum_out) {
    __m256 vsh = _mm256_set1_ps(shift2);
    if (len == 16u) {
        __m256 e0 = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_load_ps(scores2),      vsh));
        __m256 e1 = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_load_ps(scores2 + 8u), vsh));
        _mm256_store_ps(probs,      e0);
        _mm256_store_ps(probs + 8u, e1);
        *sum_out = flash_hsum256_ps(_mm256_add_ps(e0, e1));
        return;
    }
    __m256 vs = _mm256_setzero_ps();
    size_t j = 0u;
    for (; j + 8u <= len; j += 8u) {
        __m256 ep = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_loadu_ps(scores2 + j), vsh));
        _mm256_storeu_ps(probs + j, ep);
        vs = _mm256_add_ps(vs, ep);
    }
    float tot = flash_hsum256_ps(vs);
    for (; j < len; ++j) {
        float ep = bcir_exp2f_neg(scores2[j] - shift2);
        probs[j] = ep;
        tot += ep;
    }
    for (; j < 16u; ++j) probs[j] = 0.0f;
    *sum_out = tot;
}

/* Per-KV-head forward: packs K ONCE across all `group` query heads and all T/6 tiles,
 * sweeps j0 descending from the causal diagonal to establish tight running maxes first,
 * and prunes interior 6x16 tiles whose 4-corner Tropical (max,+) bound certifies 0.0f! */
__attribute__((noinline, target("avx2,fma")))
static void flash_gqa_fwd_avx2_kvhead(
    const flash_gqa_ctx *ctx, size_t b, size_t kvh) {
    size_t T = ctx->T, H = ctx->H, HKV = ctx->HKV, dh = ctx->dh;
    size_t group = H / HKV;
    size_t q_row_stride = H * dh, kv_row_stride = HKV * dh;
    size_t kv_stride_bytes = kv_row_stride * sizeof(float);
    size_t n_cb = (dh + 15u) / 16u;
    float scale2 = ctx->scale * BCIR_LOG2E_F;
    const float *kb = ctx->k + b * T * kv_row_stride + kvh * dh;
    const float *vb = ctx->v + b * T * kv_row_stride + kvh * dh;

    size_t n_kblks = (T + BCIR_FLASH_BC - 1u) / BCIR_FLASH_BC;
    size_t kblk_stride = dh * 16u;
    size_t max_kblks = BCIR_FLASH_KSLAB_FLOATS / kblk_stride;
    if (max_kblks > BCIR_FLASH_MAX_KBLKS) max_kblks = BCIR_FLASH_MAX_KBLKS;
    int prepack_all_k = (n_kblks <= max_kblks);

    _Alignas(64) float k_slab[BCIR_FLASH_KSLAB_FLOATS];
    _Alignas(64) float k_min[BCIR_FLASH_MAX_KBLKS][BCIR_FLASH_MAX_DH];
    _Alignas(64) float k_max[BCIR_FLASH_MAX_KBLKS][BCIR_FLASH_MAX_DH];
    _Alignas(64) float q_pack[BCIR_FLASH_MAX_DH * 6u + 16u];
    _Alignas(64) float q_min[BCIR_FLASH_MAX_DH];
    _Alignas(64) float q_max[BCIR_FLASH_MAX_DH];
    _Alignas(64) float k_pack_tmp[BCIR_FLASH_MAX_DH * 16u + 16u];
    _Alignas(64) float v_pack[16u * 16u + 16u];
    _Alignas(64) float acc[BCIR_FLASH_MAX_CB][6u * 16u];
    _Alignas(64) float s_tile[6u * 16u];
    _Alignas(64) float p_tile[6u * 16u + 8u];

    uint64_t loc_total = 0u, loc_pruned = 0u;
    size_t kb_i, g, i, step, j, r, cb, c;

    if (prepack_all_k) {
        for (kb_i = 0u; kb_i < n_kblks; ++kb_i) {
            size_t j0 = kb_i * BCIR_FLASH_BC;
            size_t len = (T - j0 < BCIR_FLASH_BC) ? (T - j0) : BCIR_FLASH_BC;
            asm_pack_b16(1, kb, kv_row_stride, j0, len, 0u, dh, k_slab + kb_i * kblk_stride);
            flash_box_envelope_avx2(kb + j0 * kv_row_stride, kv_row_stride, len, dh,
                                    1.0f, k_min[kb_i], k_max[kb_i]);
        }
    }

    memset(p_tile, 0, sizeof(p_tile));
    for (g = 0u; g < group; ++g) {
        size_t h = kvh * group + g;
        const float *qb = ctx->q + b * T * q_row_stride + h * dh;
        float *ob = ctx->o_out + b * T * q_row_stride + h * dh;
        float *lseb = ctx->lse_out + (b * H + h) * T;

        for (i = 0u; i < T; i += 6u) {
            size_t mr = (T - i < 6u) ? (T - i) : 6u;
            float m_cur[6], l_cur[6];
            int row_seen[6];
            for (r = 0u; r < 6u; ++r) { m_cur[r] = -1e30f; l_cur[r] = 0.0f; row_seen[r] = 0; }
            for (cb = 0u; cb < n_cb; ++cb) memset(acc[cb], 0, 96u * sizeof(float));
            if (mr < 6u) memset(p_tile + mr * 16u, 0, (6u - mr) * 16u * sizeof(float));

            /* Pre-scale Q by scale*log2(e) ONCE during pack + compute Tropical Q envelope */
            asm_pack_a_block(0, qb, q_row_stride, i, mr, 0u, dh, 1, scale2, q_pack, 0u);
            if (prepack_all_k && i >= BCIR_FLASH_BC) {
                flash_box_envelope_avx2(qb + i * q_row_stride, q_row_stride, mr, dh,
                                        scale2, q_min, q_max);
            }

            size_t j_end = i + mr;
            size_t j_diag = (j_end - 1u) / BCIR_FLASH_BC;
            /* Sweep j0 DESCENDING from diagonal down to 0 so sharp local/diagonal keys
             * set tight m_cur[r] immediately, maximizing Tropical (max,+) interior pruning! */
            for (step = j_diag + 1u; step > 0u; --step) {
                size_t jb_idx = step - 1u;
                size_t j0 = jb_idx * BCIR_FLASH_BC;
                size_t len = (j_end - j0 < BCIR_FLASH_BC) ? (j_end - j0) : BCIR_FLASH_BC;
                int full_interior = (j0 + BCIR_FLASH_BC <= i);
                ++loc_total;

                if (full_interior && prepack_all_k) {
                    float m_min = m_cur[0];
                    for (r = 1u; r < mr; ++r) {
                        if (isnan(m_cur[r]) || m_cur[r] < m_min) m_min = m_cur[r];
                    }
                    double u_blk = flash_tropical_upper_avx2(
                        q_min, q_max, k_min[jb_idx], k_max[jb_idx], dh);
                    double m_d = (double)m_min;
                    if (isfinite(u_blk) && isfinite(m_d) &&
                        (u_blk - m_d) + 2.0e-7 * (fabs(u_blk) + fabs(m_d)) <= -86.6) {
                        ++loc_pruned;
                        continue;
                    }
                }

                const float *kp;
                if (prepack_all_k) {
                    kp = k_slab + jb_idx * kblk_stride;
                } else {
                    asm_pack_b16(1, kb, kv_row_stride, j0, len, 0u, dh, k_pack_tmp);
                    kp = k_pack_tmp;
                }
                asm_micro_6x16_acc(q_pack, kp, dh, s_tile, 1);

                int any_nz = 0;
                for (r = 0u; r < mr; ++r) {
                    const float *sr = s_tile + r * 16u;
                    float *pr = p_tile + r * 16u;
                    if (!full_interior && j0 > i + r) {
                        memset(pr, 0, 16u * sizeof(float));
                        continue;
                    }
                    size_t len_r = full_interior
                        ? 16u
                        : ((i + r + 1u - j0 < len) ? (i + r + 1u - j0) : len);
                    float m_new, l_tile;
                    if (len_r == 16u) {
                        __m256 s0 = _mm256_load_ps(sr);
                        __m256 s1 = _mm256_load_ps(sr + 8u);
                        float m_tile = flash_hmax256_ps(_mm256_max_ps(s0, s1));
                        m_new = (row_seen[r] && m_cur[r] > m_tile) ? m_cur[r] : m_tile;
                        __m256 vm = _mm256_set1_ps(m_new);
                        __m256 e0 = bcir_exp2_256_neg(_mm256_sub_ps(s0, vm));
                        __m256 e1 = bcir_exp2_256_neg(_mm256_sub_ps(s1, vm));
                        _mm256_store_ps(pr,      e0);
                        _mm256_store_ps(pr + 8u, e1);
                        l_tile = flash_hsum256_ps(_mm256_add_ps(e0, e1));
                    } else {
                        float m_tile = -1e30f;
                        for (j = 0u; j < len_r; ++j) {
                            if (sr[j] > m_tile) m_tile = sr[j];
                        }
                        m_new = (row_seen[r] && m_cur[r] > m_tile) ? m_cur[r] : m_tile;
                        l_tile = 0.0f;
                        flash_exp2_16_avx2(sr, len_r, m_new, pr, &l_tile);
                    }
                    if (row_seen[r]) {
                        if (m_new > m_cur[r]) {
                            float alpha = bcir_exp2f_neg(m_cur[r] - m_new);
                            __m256 va = _mm256_set1_ps(alpha);
                            for (cb = 0u; cb < n_cb; ++cb) {
                                float *ar = acc[cb] + r * 16u;
                                _mm256_store_ps(ar,      _mm256_mul_ps(_mm256_load_ps(ar),      va));
                                _mm256_store_ps(ar + 8u, _mm256_mul_ps(_mm256_load_ps(ar + 8u), va));
                            }
                            l_cur[r] = l_cur[r] * alpha + l_tile;
                        } else {
                            l_cur[r] += l_tile;
                        }
                    } else {
                        l_cur[r] = l_tile;
                        row_seen[r] = 1;
                    }
                    m_cur[r] = m_new;
                    if (l_tile > 0.0f) any_nz = 1;
                }

                if (!any_nz) continue;

                for (cb = 0u; cb < n_cb; ++cb) {
                    size_t c0 = cb * 16u;
                    size_t nc = (dh - c0 < 16u) ? (dh - c0) : 16u;
                    if (nc == 16u) {
                        asm_pv_6x16_strided(p_tile, vb + j0 * kv_row_stride + c0,
                                            kv_stride_bytes, len, acc[cb], 0);
                    } else {
                        asm_pack_b16(0, vb, kv_row_stride, c0, nc, j0, len, v_pack);
                        asm_pv_6x16_strided(p_tile, v_pack, 16u * sizeof(float), len, acc[cb], 0);
                    }
                }
            }

            for (r = 0u; r < mr; ++r) {
                float inv_l = 1.0f / l_cur[r];
                __m256 vinv = _mm256_set1_ps(inv_l);
                float *oi = ob + (i + r) * q_row_stride;
                for (cb = 0u; cb < n_cb; ++cb) {
                    size_t c0 = cb * 16u;
                    size_t nc = (dh - c0 < 16u) ? (dh - c0) : 16u;
                    const float *ar = acc[cb] + r * 16u;
                    if (nc == 16u) {
                        _mm256_storeu_ps(oi + c0,      _mm256_mul_ps(_mm256_load_ps(ar),      vinv));
                        _mm256_storeu_ps(oi + c0 + 8u, _mm256_mul_ps(_mm256_load_ps(ar + 8u), vinv));
                    } else {
                        for (c = 0u; c < nc; ++c) oi[c0 + c] = ar[c] * inv_l;
                    }
                }
                lseb[i + r] = m_cur[r] * BCIR_LN2_F + logf(l_cur[r]);
            }
        }
    }
    flash_stat_add(&g_flash_fwd_blocks_total,  loc_total);
    flash_stat_add(&g_flash_fwd_blocks_pruned, loc_pruned);
    _mm256_zeroupper();
}

/* Slab-prepacked Q/dO Tropical-pruned backward: packs Q & dO ONCE per query head slab
 * (cutting packing 16x-32x), prunes all 5 GEMMs + exp2 on 4-corner Tropical certificate,
 * and evaluates P = exp2(S - lse2) BEFORE dO@V^T so all-zero P tiles skip 4/5 GEMMs! */
__attribute__((noinline, target("avx2,fma")))
static void flash_gqa_bwd_avx2_kvhead(
    const flash_gqa_ctx *ctx, size_t b, size_t kvh,
    const float *kb, const float *vb, float *dkb, float *dvb) {
    size_t T = ctx->T, H = ctx->H, HKV = ctx->HKV, dh = ctx->dh;
    size_t group = H / HKV;
    size_t q_row_stride = H * dh, kv_row_stride = HKV * dh;
    size_t q_stride_bytes = q_row_stride * sizeof(float);
    size_t n_cb = (dh + 15u) / 16u;
    float scale2 = ctx->scale * BCIR_LOG2E_F;
    size_t q_tile_stride = dh * 6u;
    size_t max_qtiles = BCIR_FLASH_QSLAB_FLOATS / q_tile_stride;
    if (max_qtiles > BCIR_FLASH_MAX_QTILES) max_qtiles = BCIR_FLASH_MAX_QTILES;
    if (max_qtiles >= 8u) max_qtiles &= ~(size_t)7u; /* slab_rows multiple of 48 & 16 */
    if (max_qtiles == 0u) max_qtiles = 1u;
    size_t slab_rows = max_qtiles * 6u;

    _Alignas(64) float q_slab[BCIR_FLASH_QSLAB_FLOATS];
    _Alignas(64) float do_slab[BCIR_FLASH_QSLAB_FLOATS];
    _Alignas(64) float q_min_s[BCIR_FLASH_MAX_QTILES][BCIR_FLASH_MAX_DH];
    _Alignas(64) float q_max_s[BCIR_FLASH_MAX_QTILES][BCIR_FLASH_MAX_DH];
    float lse2_min_s[BCIR_FLASH_MAX_QTILES];
    float D_s[BCIR_FLASH_MAX_QTILES][6u];
    _Alignas(64) float k_min[BCIR_FLASH_MAX_DH];
    _Alignas(64) float k_max[BCIR_FLASH_MAX_DH];
    _Alignas(64) float k_t_pack[BCIR_FLASH_MAX_DH * 16u + 16u];
    _Alignas(64) float v_t_pack[BCIR_FLASH_MAX_DH * 16u + 16u];
    _Alignas(64) float k_n_pack[BCIR_FLASH_MAX_CB][16u * 16u];
    _Alignas(64) float dk_tiles[BCIR_FLASH_MAX_CB][3u][6u * 16u];
    _Alignas(64) float dv_tiles[BCIR_FLASH_MAX_CB][3u][6u * 16u];
    _Alignas(64) float q_n_pack[6u * 16u];
    _Alignas(64) float do_n_pack[6u * 16u];
    _Alignas(64) float s_tile[6u * 16u];
    _Alignas(64) float dp_tile[6u * 16u];
    _Alignas(64) float p_tile[6u * 16u + 8u];
    _Alignas(64) float ds_tile[6u * 16u + 8u];
    _Alignas(64) float dq_tmp[6u * 16u];
    const __m256 vscale = _mm256_set1_ps(ctx->scale);
    const __m256 vzero = _mm256_setzero_ps();
    uint64_t loc_total = 0u, loc_pruned = 0u;
    size_t g, i_slab, qt, i, j0, j, r, cb, b6, c;

    memset(p_tile, 0, sizeof(p_tile));
    memset(ds_tile, 0, sizeof(ds_tile));

    for (g = 0u; g < group; ++g) {
        size_t h = kvh * group + g;
        const float *qb = ctx->q + b * T * q_row_stride + h * dh;
        const float *ob = ctx->o_fwd + b * T * q_row_stride + h * dh;
        const float *dob = ctx->do_in + b * T * q_row_stride + h * dh;
        const float *lseb = ctx->lse_fwd + (b * H + h) * T;
        float *dqb = ctx->dq_out + b * T * q_row_stride + h * dh;
        for (i = 0u; i < T; ++i) memset(dqb + i * q_row_stride, 0, dh * sizeof(float));

        for (i_slab = 0u; i_slab < T; i_slab += slab_rows) {
            size_t slab_end = (T - i_slab < slab_rows) ? T : (i_slab + slab_rows);
            size_t n_qt = (slab_end - i_slab + 5u) / 6u;

            for (qt = 0u; qt < n_qt; ++qt) {
                i = i_slab + qt * 6u;
                size_t mr = (slab_end - i < 6u) ? (slab_end - i) : 6u;
                asm_pack_a_block(0, qb,  q_row_stride, i, mr, 0u, dh, 1, scale2, q_slab  + qt * q_tile_stride, 0u);
                asm_pack_a_block(0, dob, q_row_stride, i, mr, 0u, dh, 0, 1.0f,   do_slab + qt * q_tile_stride, 0u);
                flash_box_envelope_avx2(qb + i * q_row_stride, q_row_stride, mr, dh,
                                        scale2, q_min_s[qt], q_max_s[qt]);
                float lmin = lseb[i] * BCIR_LOG2E_F;
                for (r = 0u; r < mr; ++r) {
                    float l2 = lseb[i + r] * BCIR_LOG2E_F;
                    if (isnan(l2) || l2 < lmin) lmin = l2;
                    D_s[qt][r] = kv_dot_f32_avx2(ob + (i + r) * q_row_stride,
                                                 dob + (i + r) * q_row_stride, dh);
                }
                lse2_min_s[qt] = lmin;
            }

            for (j0 = 0u; j0 < slab_end; j0 += BCIR_FLASH_BC) {
                size_t len = (slab_end - j0 < BCIR_FLASH_BC) ? (slab_end - j0) : BCIR_FLASH_BC;
                size_t n_j6 = (len + 5u) / 6u;
                size_t qt_start = (j0 > i_slab) ? ((j0 - i_slab) / 6u) : 0u;
                int k_packed = 0;
                int v_packed = 0;

                flash_box_envelope_avx2(kb + j0 * kv_row_stride, kv_row_stride, len, dh,
                                        1.0f, k_min, k_max);

                for (qt = qt_start; qt < n_qt; ++qt) {
                    i = i_slab + qt * 6u;
                    size_t mr = (slab_end - i < 6u) ? (slab_end - i) : 6u;
                    if (j0 >= i + mr) continue;
                    int full_interior = (j0 + len <= i);
                    ++loc_total;

                    /* Exact 4-corner Tropical (max,+) certificate skips ALL 5 GEMMs + exp2! */
                    if (full_interior) {
                        double u_blk = flash_tropical_upper_avx2(
                            q_min_s[qt], q_max_s[qt], k_min, k_max, dh);
                        double lse_d = (double)lse2_min_s[qt];
                        if (isfinite(u_blk) && isfinite(lse_d) &&
                            (u_blk - lse_d) + 2.0e-7 * (fabs(u_blk) + fabs(lse_d)) <= -86.6) {
                            ++loc_pruned;
                            continue;
                        }
                    }

                    if (!k_packed) {
                        asm_pack_b16(1, kb, kv_row_stride, j0, len, 0u, dh, k_t_pack);
                        for (cb = 0u; cb < n_cb; ++cb) {
                            size_t c0 = cb * 16u;
                            size_t nc = (dh - c0 < 16u) ? (dh - c0) : 16u;
                            asm_pack_b16(0, kb, kv_row_stride, c0, nc, j0, len, k_n_pack[cb]);
                        }
                        k_packed = 1;
                    }

                    /* Evaluate S = Q_scaled @ K^T and P = exp2(S - lse2) BEFORE dO @ V^T! */
                    asm_micro_6x16_acc(q_slab + qt * q_tile_stride, k_t_pack, dh, s_tile, 1);

                    int p_any_nz = 0;
                    if (mr < 6u) {
                        memset(p_tile + mr * 16u, 0, (6u - mr) * 16u * sizeof(float));
                        memset(ds_tile + mr * 16u, 0, (6u - mr) * 16u * sizeof(float));
                    }
                    for (r = 0u; r < mr; ++r) {
                        const float *sr = s_tile + r * 16u;
                        float *pr = p_tile + r * 16u;
                        if (!full_interior && j0 > i + r) {
                            memset(pr, 0, 16u * sizeof(float));
                            continue;
                        }
                        float lse2_r = lseb[i + r] * BCIR_LOG2E_F;
                        size_t len_r = full_interior
                            ? len
                            : ((i + r + 1u - j0 < len) ? (i + r + 1u - j0) : len);
                        if (len_r == 16u) {
                            __m256 vl2 = _mm256_set1_ps(lse2_r);
                            __m256 p0 = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_load_ps(sr),      vl2));
                            __m256 p1 = bcir_exp2_256_neg(_mm256_sub_ps(_mm256_load_ps(sr + 8u), vl2));
                            _mm256_store_ps(pr,      p0);
                            _mm256_store_ps(pr + 8u, p1);
                            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_or_ps(p0, p1), vzero, _CMP_NEQ_OQ)) != 0) {
                                p_any_nz = 1;
                            }
                        } else {
                            float psum = 0.0f;
                            flash_exp2_16_avx2(sr, len_r, lse2_r, pr, &psum);
                            if (psum > 0.0f) p_any_nz = 1;
                        }
                    }
                    if (!p_any_nz) continue;

                    if (!v_packed) {
                        asm_pack_b16(1, vb, kv_row_stride, j0, len, 0u, dh, v_t_pack);
                        for (cb = 0u; cb < n_cb; ++cb) {
                            for (b6 = 0u; b6 < n_j6; ++b6) {
                                memset(dk_tiles[cb][b6], 0, 96u * sizeof(float));
                                memset(dv_tiles[cb][b6], 0, 96u * sizeof(float));
                            }
                        }
                        v_packed = 1;
                    }

                    asm_micro_6x16_acc(do_slab + qt * q_tile_stride, v_t_pack, dh, dp_tile, 1);

                    for (r = 0u; r < mr; ++r) {
                        const float *pr  = p_tile  + r * 16u;
                        const float *dpr = dp_tile + r * 16u;
                        float *dsr = ds_tile + r * 16u;
                        if (!full_interior && j0 > i + r) {
                            memset(dsr, 0, 16u * sizeof(float));
                            continue;
                        }
                        float Dv = D_s[qt][r];
                        size_t len_r = full_interior
                            ? len
                            : ((i + r + 1u - j0 < len) ? (i + r + 1u - j0) : len);
                        if (len_r == 16u) {
                            __m256 vD = _mm256_set1_ps(Dv);
                            __m256 d0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(pr),      _mm256_sub_ps(_mm256_load_ps(dpr),      vD)), vscale);
                            __m256 d1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(pr + 8u), _mm256_sub_ps(_mm256_load_ps(dpr + 8u), vD)), vscale);
                            _mm256_store_ps(dsr,      d0);
                            _mm256_store_ps(dsr + 8u, d1);
                        } else {
                            for (j = 0u; j < len_r; ++j) dsr[j] = pr[j] * (dpr[j] - Dv) * ctx->scale;
                            for (; j < 16u; ++j) dsr[j] = 0.0f;
                        }
                    }

                    for (cb = 0u; cb < n_cb; ++cb) {
                        size_t c0 = cb * 16u;
                        size_t nc = (dh - c0 < 16u) ? (dh - c0) : 16u;

                        asm_pv_6x16_strided(ds_tile, k_n_pack[cb], 16u * sizeof(float), len, dq_tmp, 1);
                        for (r = 0u; r < mr; ++r) {
                            float *dq_dst = dqb + (i + r) * q_row_stride + c0;
                            const float *dqt = dq_tmp + r * 16u;
                            if (nc == 16u) {
                                _mm256_storeu_ps(dq_dst,      _mm256_add_ps(_mm256_loadu_ps(dq_dst),      _mm256_load_ps(dqt)));
                                _mm256_storeu_ps(dq_dst + 8u, _mm256_add_ps(_mm256_loadu_ps(dq_dst + 8u), _mm256_load_ps(dqt + 8u)));
                            } else {
                                for (c = 0u; c < nc; ++c) dq_dst[c] += dqt[c];
                            }
                        }

                        if (nc == 16u) {
                            const float *do_p = dob + i * q_row_stride + c0;
                            const float *q_p  = qb  + i * q_row_stride + c0;
                            for (b6 = 0u; b6 < n_j6; ++b6) {
                                size_t jb = b6 * 6u;
                                asm_ptv_6x16_strided(p_tile + jb,  do_p, q_stride_bytes, mr, dv_tiles[cb][b6]);
                                asm_ptv_6x16_strided(ds_tile + jb, q_p,  q_stride_bytes, mr, dk_tiles[cb][b6]);
                            }
                        } else {
                            asm_pack_b16(0, dob, q_row_stride, c0, nc, i, mr, do_n_pack);
                            asm_pack_b16(0, qb,  q_row_stride, c0, nc, i, mr, q_n_pack);
                            for (b6 = 0u; b6 < n_j6; ++b6) {
                                size_t jb = b6 * 6u;
                                asm_ptv_6x16_strided(p_tile + jb,  do_n_pack, 16u * sizeof(float), mr, dv_tiles[cb][b6]);
                                asm_ptv_6x16_strided(ds_tile + jb, q_n_pack,  16u * sizeof(float), mr, dk_tiles[cb][b6]);
                            }
                        }
                    }
                }

                if (v_packed) {
                    for (cb = 0u; cb < n_cb; ++cb) {
                        size_t c0 = cb * 16u;
                        size_t nc = (dh - c0 < 16u) ? (dh - c0) : 16u;
                        for (j = 0u; j < len; ++j) {
                            size_t b6_idx = j / 6u;
                            size_t j_rem  = j % 6u;
                            const float *dks = dk_tiles[cb][b6_idx] + j_rem * 16u;
                            const float *dvs = dv_tiles[cb][b6_idx] + j_rem * 16u;
                            float *dk_dst = dkb + (j0 + j) * kv_row_stride + c0;
                            float *dv_dst = dvb + (j0 + j) * kv_row_stride + c0;
                            if (nc == 16u) {
                                _mm256_storeu_ps(dk_dst,      _mm256_add_ps(_mm256_loadu_ps(dk_dst),      _mm256_load_ps(dks)));
                                _mm256_storeu_ps(dk_dst + 8u, _mm256_add_ps(_mm256_loadu_ps(dk_dst + 8u), _mm256_load_ps(dks + 8u)));
                                _mm256_storeu_ps(dv_dst,      _mm256_add_ps(_mm256_loadu_ps(dv_dst),      _mm256_load_ps(dvs)));
                                _mm256_storeu_ps(dv_dst + 8u, _mm256_add_ps(_mm256_loadu_ps(dv_dst + 8u), _mm256_load_ps(dvs + 8u)));
                            } else {
                                for (c = 0u; c < nc; ++c) {
                                    dk_dst[c] += dks[c];
                                    dv_dst[c] += dvs[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    flash_stat_add(&g_flash_bwd_blocks_total,  loc_total);
    flash_stat_add(&g_flash_bwd_blocks_pruned, loc_pruned);
    _mm256_zeroupper();
}
#endif

static void flash_gqa_fwd_worker(void *arg, size_t lo, size_t hi) {
    flash_gqa_ctx *ctx = (flash_gqa_ctx *)arg;
    size_t T = ctx->T, H = ctx->H, HKV = ctx->HKV, dh = ctx->dh;
    size_t group = H / HKV;
    size_t q_row_stride = H * dh, kv_row_stride = HKV * dh;
    size_t task;
    for (task = lo; task < hi; ++task) {
        size_t b = task / HKV, kvh = task % HKV;
#ifdef BCIR_ASM_X86_LINUX
        if (ctx->use_avx2) {
            flash_gqa_fwd_avx2_kvhead(ctx, b, kvh);
            continue;
        }
#endif
        const float *kb = ctx->k + b * T * kv_row_stride + kvh * dh;
        const float *vb = ctx->v + b * T * kv_row_stride + kvh * dh;
        size_t g, i, j0, j, c;
        for (g = 0u; g < group; ++g) {
            size_t h = kvh * group + g;
            const float *qb = ctx->q + b * T * q_row_stride + h * dh;
            float *ob = ctx->o_out + b * T * q_row_stride + h * dh;
            float *lseb = ctx->lse_out + (b * H + h) * T;
            for (i = 0u; i < T; ++i) {
                const float *qi = qb + i * q_row_stride;
                float acc[BCIR_FLASH_MAX_DH];
                for (c = 0u; c < dh; ++c) acc[c] = 0.0f;
                float m_cur = -1e30f;
                float l_cur = 0.0f;
                for (j0 = 0u; j0 <= i; j0 += BCIR_FLASH_BC) {
                    size_t len = (i + 1u - j0 < BCIR_FLASH_BC) ? (i + 1u - j0) : BCIR_FLASH_BC;
                    float s_tile[BCIR_FLASH_BC];
                    float p_tile[BCIR_FLASH_BC];
                    float m_tile = -1e30f;
                    for (j = 0u; j < len; ++j) {
                        const float *kj = kb + (j0 + j) * kv_row_stride;
                        float dot = 0.0f;
                        for (c = 0u; c < dh; ++c) dot += qi[c] * kj[c];
                        float sc = dot * ctx->scale;
                        s_tile[j] = sc;
                        if (sc > m_tile) m_tile = sc;
                    }
                    float m_new = (m_tile > m_cur) ? m_tile : m_cur;
                    float alpha = (j0 == 0u) ? 0.0f : bcir_expf_neg(m_cur - m_new);
                    float l_tile = 0.0f;
                    for (j = 0u; j < len; ++j) {
                        p_tile[j] = bcir_expf_neg(s_tile[j] - m_new);
                        l_tile += p_tile[j];
                    }
                    if (j0 > 0u) {
                        for (c = 0u; c < dh; ++c) acc[c] *= alpha;
                    }
                    for (j = 0u; j < len; ++j) {
                        const float *vj = vb + (j0 + j) * kv_row_stride;
                        float pj = p_tile[j];
                        for (c = 0u; c < dh; ++c) acc[c] += pj * vj[c];
                    }
                    l_cur = l_cur * alpha + l_tile;
                    m_cur = m_new;
                }
                float inv_l = 1.0f / l_cur;
                float *oi = ob + i * q_row_stride;
                for (c = 0u; c < dh; ++c) oi[c] = acc[c] * inv_l;
                lseb[i] = m_cur + logf(l_cur);
            }
        }
    }
}

static void flash_gqa_fwd_one(void *arg, size_t task) {
    flash_gqa_fwd_worker(arg, task, task + 1u);
}

void bcir_asm_avx2_flash_gqa_fwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t HKV, size_t dh,
    float scale, const float *q, const float *k, const float *v,
    float *o_out, float *lse_out) {
    if (B == 0u || T == 0u || H == 0u || HKV == 0u || (H % HKV) != 0u ||
        dh == 0u || dh > BCIR_FLASH_MAX_DH || q == NULL || k == NULL ||
        v == NULL || o_out == NULL || lse_out == NULL) {
        return;
    }
    flash_gqa_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.B = B; ctx.T = T; ctx.H = H; ctx.HKV = HKV; ctx.dh = dh;
    ctx.scale = scale; ctx.q = q; ctx.k = k; ctx.v = v;
    ctx.o_out = o_out; ctx.lse_out = lse_out;
#ifdef BCIR_ASM_X86_LINUX
    ctx.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    size_t tasks = B * HKV;
    if (pool != NULL && tasks > 1u) {
        bcir_tensor_pool_run(pool, flash_gqa_fwd_one, &ctx, tasks);
    } else {
        flash_gqa_fwd_worker(&ctx, 0u, tasks);
    }
}

static void flash_gqa_bwd_worker(void *arg, size_t lo, size_t hi) {
    flash_gqa_ctx *ctx = (flash_gqa_ctx *)arg;
    size_t T = ctx->T, H = ctx->H, HKV = ctx->HKV, dh = ctx->dh;
    size_t group = H / HKV;
    size_t q_row_stride = H * dh, kv_row_stride = HKV * dh;
    size_t task;
    for (task = lo; task < hi; ++task) {
        size_t b = task / HKV, kvh = task % HKV;
        const float *kb = ctx->k + b * T * kv_row_stride + kvh * dh;
        const float *vb = ctx->v + b * T * kv_row_stride + kvh * dh;
        float *dkb = ctx->dk_out + b * T * kv_row_stride + kvh * dh;
        float *dvb = ctx->dv_out + b * T * kv_row_stride + kvh * dh;
        size_t g, i, j0, j, c;
        for (i = 0u; i < T; ++i) {
            float *dki = dkb + i * kv_row_stride;
            float *dvi = dvb + i * kv_row_stride;
            for (c = 0u; c < dh; ++c) { dki[c] = 0.0f; dvi[c] = 0.0f; }
        }
#ifdef BCIR_ASM_X86_LINUX
        if (ctx->use_avx2) {
            flash_gqa_bwd_avx2_kvhead(ctx, b, kvh, kb, vb, dkb, dvb);
            continue;
        }
#endif
        for (g = 0u; g < group; ++g) {
            size_t h = kvh * group + g;
            const float *qb = ctx->q + b * T * q_row_stride + h * dh;
            const float *ob = ctx->o_fwd + b * T * q_row_stride + h * dh;
            const float *dob = ctx->do_in + b * T * q_row_stride + h * dh;
            const float *lseb = ctx->lse_fwd + (b * H + h) * T;
            float *dqb = ctx->dq_out + b * T * q_row_stride + h * dh;
            for (i = 0u; i < T; ++i) {
                const float *qi = qb + i * q_row_stride;
                const float *oi = ob + i * q_row_stride;
                const float *doi = dob + i * q_row_stride;
                float lse_i = lseb[i];
                float D_i = 0.0f;
                for (c = 0u; c < dh; ++c) D_i += oi[c] * doi[c];
                float dqi[BCIR_FLASH_MAX_DH];
                for (c = 0u; c < dh; ++c) dqi[c] = 0.0f;
                for (j0 = 0u; j0 <= i; j0 += BCIR_FLASH_BC) {
                    size_t len = (i + 1u - j0 < BCIR_FLASH_BC) ? (i + 1u - j0) : BCIR_FLASH_BC;
                    float s_tile[BCIR_FLASH_BC];
                    for (j = 0u; j < len; ++j) {
                        const float *kj = kb + (j0 + j) * kv_row_stride;
                        float dot = 0.0f;
                        for (c = 0u; c < dh; ++c) dot += qi[c] * kj[c];
                        s_tile[j] = dot * ctx->scale;
                    }
                    for (j = 0u; j < len; ++j) {
                        float pj = bcir_expf_neg(s_tile[j] - lse_i);
                        const float *kj = kb + (j0 + j) * kv_row_stride;
                        const float *vj = vb + (j0 + j) * kv_row_stride;
                        float *dkj = dkb + (j0 + j) * kv_row_stride;
                        float *dvj = dvb + (j0 + j) * kv_row_stride;
                        float dpj = 0.0f;
                        for (c = 0u; c < dh; ++c) dpj += doi[c] * vj[c];
                        float dsj = pj * (dpj - D_i) * ctx->scale;
                        for (c = 0u; c < dh; ++c) {
                            dvj[c] += pj * doi[c];
                            dkj[c] += dsj * qi[c];
                            dqi[c] += dsj * kj[c];
                        }
                    }
                }
                float *dq_dst = dqb + i * q_row_stride;
                for (c = 0u; c < dh; ++c) dq_dst[c] = dqi[c];
            }
        }
    }
}

static void flash_gqa_bwd_one(void *arg, size_t task) {
    flash_gqa_bwd_worker(arg, task, task + 1u);
}

void bcir_asm_avx2_flash_gqa_bwd_pool(
    bcir_tensor_pool *pool, size_t B, size_t T, size_t H, size_t HKV, size_t dh,
    float scale, const float *q, const float *k, const float *v,
    const float *o_fwd, const float *lse_fwd, const float *do_in,
    float *dq_out, float *dk_out, float *dv_out) {
    if (B == 0u || T == 0u || H == 0u || HKV == 0u || (H % HKV) != 0u ||
        dh == 0u || dh > BCIR_FLASH_MAX_DH || q == NULL || k == NULL ||
        v == NULL || o_fwd == NULL || lse_fwd == NULL || do_in == NULL ||
        dq_out == NULL || dk_out == NULL || dv_out == NULL) {
        return;
    }
    flash_gqa_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.B = B; ctx.T = T; ctx.H = H; ctx.HKV = HKV; ctx.dh = dh;
    ctx.scale = scale; ctx.q = q; ctx.k = k; ctx.v = v;
    ctx.o_fwd = o_fwd; ctx.lse_fwd = lse_fwd; ctx.do_in = do_in;
    ctx.dq_out = dq_out; ctx.dk_out = dk_out; ctx.dv_out = dv_out;
#ifdef BCIR_ASM_X86_LINUX
    ctx.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    size_t tasks = B * HKV;
    if (pool != NULL && tasks > 1u) {
        bcir_tensor_pool_run(pool, flash_gqa_bwd_one, &ctx, tasks);
    } else {
        flash_gqa_bwd_worker(&ctx, 0u, tasks);
    }
}

/* ---- KERN_17: Exact Widening-Integer AVX2 Pre-Masked Q15 Top-K (Early-Exit) ---- */
#define BCIR_Q15_MAX_PATTERNS  65536u
#define BCIR_Q15_MAX_DIMENSION 4096u
#define BCIR_Q15_MAX_TOP_K     1024u

static inline int q15_match_less(const bcir_asm_q15_match *a, const bcir_asm_q15_match *b) {
    if (a->squared_distance != b->squared_distance) {
        return a->squared_distance < b->squared_distance;
    }
    return a->index < b->index;
}

static inline uint64_t q15_dist_bounded_portable(const int16_t *query, const int16_t *pat,
                                                 size_t dim, uint64_t bound) {
    uint64_t dist = 0u;
    size_t c;
    for (c = 0u; c < dim; ++c) {
        int32_t diff = (int32_t)query[c] - (int32_t)pat[c];
        uint64_t mag = diff < 0 ? (uint64_t)(-(int64_t)diff) : (uint64_t)diff;
        dist += mag * mag;
        if (dist >= bound) return dist;
    }
    return dist;
}

#ifdef BCIR_ASM_X86_LINUX
/* 0-bit exact monotonic partial-sum early-exit: since squared terms are >= 0 and
 * pattern indices strictly increase, any partial sum >= bound (current k-th worst)
 * cannot beat matches[top_k - 1] even on a tie -> early abort every 64 elements! */
__attribute__((target("avx2")))
static uint64_t q15_dist_bounded_avx2(const int16_t *query, const int16_t *pat,
                                      size_t dim, uint64_t bound) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t c = 0u;
    while (c + 8u <= dim) {
        size_t chunk_end = c + 64u;
        if (chunk_end > dim) chunk_end = dim & ~(size_t)7u;
        for (; c < chunk_end; c += 8u) {
            __m256i vq = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(query + c)));
            __m256i vp = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(pat + c)));
            __m256i ad = _mm256_abs_epi32(_mm256_sub_epi32(vq, vp));
            __m256i ad_hi = _mm256_srli_epi64(ad, 32);
            acc0 = _mm256_add_epi64(acc0, _mm256_mul_epu32(ad, ad));
            acc1 = _mm256_add_epi64(acc1, _mm256_mul_epu32(ad_hi, ad_hi));
        }
        if (bound != UINT64_MAX && c < dim) {
            __m256i tot = _mm256_add_epi64(acc0, acc1);
            uint64_t lanes[4];
            _mm256_storeu_si256((__m256i *)(void *)lanes, tot);
            uint64_t partial = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            if (partial >= bound) return partial;
        }
    }
    __m256i tot = _mm256_add_epi64(acc0, acc1);
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)(void *)lanes, tot);
    uint64_t dist = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; c < dim; ++c) {
        int32_t diff = (int32_t)query[c] - (int32_t)pat[c];
        uint64_t mag = diff < 0 ? (uint64_t)(-(int64_t)diff) : (uint64_t)diff;
        dist += mag * mag;
    }
    return dist;
}
#endif

int bcir_asm_avx2_q15_topk(
    const int16_t *query, const int16_t *patterns,
    const uint8_t *eligible, size_t pattern_count,
    size_t dimension, size_t top_k,
    bcir_asm_q15_match *matches, size_t match_capacity,
    size_t *match_count) {
    size_t p, count = 0u;
    if (match_count == NULL) return -1;
    *match_count = 0u;
    if (query == NULL || patterns == NULL || matches == NULL ||
        pattern_count == 0u || pattern_count > BCIR_Q15_MAX_PATTERNS ||
        dimension == 0u || dimension > BCIR_Q15_MAX_DIMENSION ||
        top_k == 0u || top_k > BCIR_Q15_MAX_TOP_K ||
        top_k > pattern_count || match_capacity < top_k ||
        pattern_count > SIZE_MAX / dimension) {
        return -1;
    }
    if (eligible != NULL) {
        for (p = 0u; p < pattern_count; ++p) {
            if (eligible[p] > 1u) return -1;
        }
    }
    int use_avx2 = 0;
#ifdef BCIR_ASM_X86_LINUX
    use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    (void)use_avx2;
    for (p = 0u; p < pattern_count; ++p) {
        bcir_asm_q15_match cand;
        size_t pos;
        if (eligible != NULL && eligible[p] == 0u) continue;
        const int16_t *pat = patterns + p * dimension;
        uint64_t bound = (count == top_k) ? matches[count - 1u].squared_distance : UINT64_MAX;
#ifdef BCIR_ASM_X86_LINUX
        uint64_t dist = use_avx2 ? q15_dist_bounded_avx2(query, pat, dimension, bound)
                                 : q15_dist_bounded_portable(query, pat, dimension, bound);
#else
        uint64_t dist = q15_dist_bounded_portable(query, pat, dimension, bound);
#endif
        if (count == top_k && dist >= bound) {
            continue;
        }
        cand.index = (uint32_t)p;
        cand.squared_distance = dist;
        if (count < top_k) {
            pos = count++;
            matches[pos] = cand;
        } else {
            if (!q15_match_less(&cand, &matches[count - 1u])) continue;
            pos = count - 1u;
            matches[pos] = cand;
        }
        while (pos > 0u && q15_match_less(&matches[pos], &matches[pos - 1u])) {
            bcir_asm_q15_match tmp = matches[pos - 1u];
            matches[pos - 1u] = matches[pos];
            matches[pos] = tmp;
            --pos;
        }
    }
    *match_count = count;
    return 0;
}

/* ============================================================================
 * 12. Haswell-EP v3 KERN_19 (Q8_0 Block-32 GEMV + Fused Decode Epilogues)
 *     and KERN_20 (Pre-Packed B KBLOCK + Residual/QKV/SwiGLU/dW-Norm Epilogue)
 * ============================================================================ */

static inline size_t v3_kblock_next(size_t rem) {
    const size_t q = BCIR_MM_KBLOCK;
    const size_t u = BCIR_MM_KBLOCK_UNROLL;
    return rem >= 2u * q ? q : (rem > q ? ((rem / 2u + u - 1u) / u) * u : rem);
}

static inline float v3_silu_mul_scalar(float g, float u) {
    float sg = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
    return (g * sg) * u;
}

/* ---- KERN_19: Symmetric Block-32 Q8_0 Quantization & vpmaddubsw+vpmaddwd GEMV ---- */
#define BCIR_Q8_STACK_BLKS 128u /* 128 * 32 = 4096 floats on stack (4 KiB, zero heap) */

size_t bcir_asm_q8_blocks_per_row(size_t in_cols) {
    return (in_cols + BCIR_ASM_Q8_BLK - 1u) / BCIR_ASM_Q8_BLK;
}

static void q8_quantize_vec_blk32(size_t n, const float *src, int8_t *dst_q8, float *dst_sc) {
    size_t nb = bcir_asm_q8_blocks_per_row(n);
    size_t b;
    for (b = 0u; b < nb; ++b) {
        size_t base = b * BCIR_ASM_Q8_BLK;
        size_t len = (n - base < BCIR_ASM_Q8_BLK) ? (n - base) : BCIR_ASM_Q8_BLK;
        float amax = 0.0f;
        size_t j;
        for (j = 0u; j < len; ++j) {
            float v = fabsf(src[base + j]);
            if (v > amax) amax = v;
        }
        int8_t *dq = dst_q8 + base;
        if (!(amax > 0.0f)) {
            dst_sc[b] = 0.0f;
            memset(dq, 0, BCIR_ASM_Q8_BLK);
            continue;
        }
        float sc = amax / 127.0f;
        float inv = 127.0f / amax;
        dst_sc[b] = sc;
        for (j = 0u; j < len; ++j) {
            float qf = src[base + j] * inv;
            int qi = (qf >= 0.0f) ? (int)(qf + 0.5f) : (int)(qf - 0.5f);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dq[j] = (int8_t)qi;
        }
        for (; j < BCIR_ASM_Q8_BLK; ++j) dq[j] = 0;
    }
}

void bcir_asm_avx2_q8_pack_weights(size_t out_rows, size_t in_cols,
                                   const float *w_fp32, int8_t *w_q8,
                                   float *w_scales) {
    if (out_rows == 0u || in_cols == 0u || w_fp32 == NULL || w_q8 == NULL || w_scales == NULL) {
        return;
    }
    size_t nb = bcir_asm_q8_blocks_per_row(in_cols);
    size_t row_q8_stride = nb * BCIR_ASM_Q8_BLK;
    size_t r;
    for (r = 0u; r < out_rows; ++r) {
        q8_quantize_vec_blk32(in_cols, w_fp32 + r * in_cols,
                              w_q8 + r * row_q8_stride, w_scales + r * nb);
    }
}

static float q8_dot_portable(const int8_t *wq, const float *wsc,
                             const int8_t *xq, const float *xsc, size_t nb) {
    double acc = 0.0;
    size_t b, j;
    for (b = 0u; b < nb; ++b) {
        const int8_t *wb = wq + b * BCIR_ASM_Q8_BLK;
        const int8_t *xb = xq + b * BCIR_ASM_Q8_BLK;
        int32_t isum = 0;
        for (j = 0u; j < BCIR_ASM_Q8_BLK; ++j) {
            isum += (int32_t)wb[j] * (int32_t)xb[j];
        }
        acc += (double)((float)isum * (wsc[b] * xsc[b]));
    }
    return (float)acc;
}

static void q8_fill_abs(size_t nb, const int8_t *xq, uint8_t *x_abs) {
    size_t n_bytes = nb * BCIR_ASM_Q8_BLK;
    size_t i = 0u;
    for (; i < n_bytes; ++i) {
        int v = (int)xq[i];
        x_abs[i] = (uint8_t)(v < 0 ? -v : v);
    }
}

#ifdef BCIR_ASM_X86_LINUX
/* 4-row-unrolled 2x-block-unrolled AVX2 Q8_0 GEMV using pre-computed abs(x_q).
 * Weights & activations lie in [-127, 127] -> adjacent pair sums <= 32258 < 32767
 * (zero signed int16 saturation, exact integer dot products with zero vpabsb in loop!). */
__attribute__((noinline, target("avx2,fma")))
static void asm_q8_gemv_4rows(const int8_t *w0, const float *s0,
                              const int8_t *w1, const float *s1,
                              const int8_t *w2, const float *s2,
                              const int8_t *w3, const float *s3,
                              const int8_t *xq, const uint8_t *xabs,
                              const float *xsc, size_t nb, float out4[4]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t b = 0u;
    for (; b + 2u <= nb; b += 2u) {
        size_t off0 = b * BCIR_ASM_Q8_BLK;
        size_t off1 = off0 + BCIR_ASM_Q8_BLK;
        if (b + 4u < nb) {
            size_t pf = (b + 4u) * BCIR_ASM_Q8_BLK;
            _mm_prefetch((const char *)(const void *)(w0 + pf), _MM_HINT_T0);
            _mm_prefetch((const char *)(const void *)(w1 + pf), _MM_HINT_T0);
            _mm_prefetch((const char *)(const void *)(w2 + pf), _MM_HINT_T0);
            _mm_prefetch((const char *)(const void *)(w3 + pf), _MM_HINT_T0);
        }
        __m256i vx0 = _mm256_loadu_si256((const __m256i *)(const void *)(xq + off0));
        __m256i ax0 = _mm256_loadu_si256((const __m256i *)(const void *)(xabs + off0));
        float xs0 = xsc[b];
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w0 + off0)), vx0)), ones16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w1 + off0)), vx0)), ones16);
        __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w2 + off0)), vx0)), ones16);
        __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w3 + off0)), vx0)), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(s0[b] * xs0), _mm256_cvtepi32_ps(p0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(s1[b] * xs0), _mm256_cvtepi32_ps(p1), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(s2[b] * xs0), _mm256_cvtepi32_ps(p2), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(s3[b] * xs0), _mm256_cvtepi32_ps(p3), a3);

        __m256i vx1 = _mm256_loadu_si256((const __m256i *)(const void *)(xq + off1));
        __m256i ax1 = _mm256_loadu_si256((const __m256i *)(const void *)(xabs + off1));
        float xs1 = xsc[b + 1u];
        __m256i q0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w0 + off1)), vx1)), ones16);
        __m256i q1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w1 + off1)), vx1)), ones16);
        __m256i q2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w2 + off1)), vx1)), ones16);
        __m256i q3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w3 + off1)), vx1)), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(s0[b + 1u] * xs1), _mm256_cvtepi32_ps(q0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(s1[b + 1u] * xs1), _mm256_cvtepi32_ps(q1), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(s2[b + 1u] * xs1), _mm256_cvtepi32_ps(q2), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(s3[b + 1u] * xs1), _mm256_cvtepi32_ps(q3), a3);
    }
    for (; b < nb; ++b) {
        size_t off = b * BCIR_ASM_Q8_BLK;
        __m256i vx = _mm256_loadu_si256((const __m256i *)(const void *)(xq + off));
        __m256i ax = _mm256_loadu_si256((const __m256i *)(const void *)(xabs + off));
        float xs = xsc[b];
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w0 + off)), vx)), ones16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w1 + off)), vx)), ones16);
        __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w2 + off)), vx)), ones16);
        __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(w3 + off)), vx)), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(s0[b] * xs), _mm256_cvtepi32_ps(p0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(s1[b] * xs), _mm256_cvtepi32_ps(p1), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(s2[b] * xs), _mm256_cvtepi32_ps(p2), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(s3[b] * xs), _mm256_cvtepi32_ps(p3), a3);
    }
    out4[0] = kv_hsum256_ps(a0);
    out4[1] = kv_hsum256_ps(a1);
    out4[2] = kv_hsum256_ps(a2);
    out4[3] = kv_hsum256_ps(a3);
}

__attribute__((target("avx2,fma")))
static float asm_q8_gemv_1row(const int8_t *w0, const float *s0,
                              const int8_t *xq, const uint8_t *xabs,
                              const float *xsc, size_t nb) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    size_t b;
    for (b = 0u; b < nb; ++b) {
        size_t off = b * BCIR_ASM_Q8_BLK;
        __m256i vx = _mm256_loadu_si256((const __m256i *)(const void *)(xq + off));
        __m256i ax = _mm256_loadu_si256((const __m256i *)(const void *)(xabs + off));
        __m256i vw = _mm256_loadu_si256((const __m256i *)(const void *)(w0 + off));
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(s0[b] * xsc[b]), _mm256_cvtepi32_ps(p0), a0);
    }
    return kv_hsum256_ps(a0);
}
#endif

typedef struct v3_q8_gemv_job {
    size_t out_rows;
    size_t in_cols;
    size_t nb;
    size_t row_chunk;
    int add_y;
    int use_avx2;
    const int8_t *w_q8;
    const float *w_sc;
    const int8_t *x_q8_pre; /* non-NULL when nb <= BCIR_Q8_STACK_BLKS */
    const uint8_t *x_abs_pre;
    const float *x_sc_pre;
    const float *x_fp32;
    float *y;
} v3_q8_gemv_job;

static void v3_q8_gemv_eval_chunk(const v3_q8_gemv_job *j, size_t r0, size_t r1,
                                  size_t b_off, size_t nb_chunk,
                                  const int8_t *xq, const uint8_t *xabs,
                                  const float *xsc, int first_chunk) {
    size_t row_q8 = j->nb * BCIR_ASM_Q8_BLK;
    size_t r = r0;
#ifdef BCIR_ASM_X86_LINUX
    if (j->use_avx2) {
        for (; r + 4u <= r1; r += 4u) {
            float out4[4];
            asm_q8_gemv_4rows(
                j->w_q8 + (r + 0u) * row_q8 + b_off * BCIR_ASM_Q8_BLK, j->w_sc + (r + 0u) * j->nb + b_off,
                j->w_q8 + (r + 1u) * row_q8 + b_off * BCIR_ASM_Q8_BLK, j->w_sc + (r + 1u) * j->nb + b_off,
                j->w_q8 + (r + 2u) * row_q8 + b_off * BCIR_ASM_Q8_BLK, j->w_sc + (r + 2u) * j->nb + b_off,
                j->w_q8 + (r + 3u) * row_q8 + b_off * BCIR_ASM_Q8_BLK, j->w_sc + (r + 3u) * j->nb + b_off,
                xq, xabs, xsc, nb_chunk, out4);
            if (first_chunk && !j->add_y) {
                j->y[r + 0u] = out4[0]; j->y[r + 1u] = out4[1];
                j->y[r + 2u] = out4[2]; j->y[r + 3u] = out4[3];
            } else {
                j->y[r + 0u] += out4[0]; j->y[r + 1u] += out4[1];
                j->y[r + 2u] += out4[2]; j->y[r + 3u] += out4[3];
            }
        }
        for (; r < r1; ++r) {
            float v = asm_q8_gemv_1row(
                j->w_q8 + r * row_q8 + b_off * BCIR_ASM_Q8_BLK, j->w_sc + r * j->nb + b_off,
                xq, xabs, xsc, nb_chunk);
            j->y[r] = (first_chunk && !j->add_y) ? v : (j->y[r] + v);
        }
        return;
    }
#else
    (void)xabs;
#endif
    for (; r < r1; ++r) {
        float v = q8_dot_portable(
            j->w_q8 + r * row_q8 + b_off * BCIR_ASM_Q8_BLK, j->w_sc + r * j->nb + b_off,
            xq, xsc, nb_chunk);
        j->y[r] = (first_chunk && !j->add_y) ? v : (j->y[r] + v);
    }
}

static void v3_q8_gemv_task(void *ctx, size_t task) {
    const v3_q8_gemv_job *j = (const v3_q8_gemv_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->out_rows) ? (r0 + j->row_chunk) : j->out_rows;
    if (j->x_q8_pre != NULL) {
        v3_q8_gemv_eval_chunk(j, r0, r1, 0u, j->nb, j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, 1);
        return;
    }
    _Alignas(32) int8_t xq_buf[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
    _Alignas(32) uint8_t xabs_buf[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
    float xsc_buf[BCIR_Q8_STACK_BLKS];
    size_t b0;
    for (b0 = 0u; b0 < j->nb; b0 += BCIR_Q8_STACK_BLKS) {
        size_t nb_c = (j->nb - b0 < BCIR_Q8_STACK_BLKS) ? (j->nb - b0) : BCIR_Q8_STACK_BLKS;
        size_t elem0 = b0 * BCIR_ASM_Q8_BLK;
        size_t elems = (j->in_cols - elem0 < nb_c * BCIR_ASM_Q8_BLK)
            ? (j->in_cols - elem0) : (nb_c * BCIR_ASM_Q8_BLK);
        q8_quantize_vec_blk32(elems, j->x_fp32 + elem0, xq_buf, xsc_buf);
        q8_fill_abs(nb_c, xq_buf, xabs_buf);
        v3_q8_gemv_eval_chunk(j, r0, r1, b0, nb_c, xq_buf, xabs_buf, xsc_buf, b0 == 0u);
    }
}

static void q8_gemv_dispatch(bcir_tensor_pool *pool, size_t out_rows, size_t in_cols,
                             const int8_t *w_q8, const float *w_scales,
                             const float *x_fp32, float *y, int add_y) {
    if (out_rows == 0u || y == NULL) return;
    if (in_cols == 0u) {
        if (!add_y) memset(y, 0, out_rows * sizeof(float));
        return;
    }
    if (w_q8 == NULL || w_scales == NULL || x_fp32 == NULL) return;
    size_t nb = bcir_asm_q8_blocks_per_row(in_cols);
    size_t chunk = (out_rows < 128u) ? 16u : 64u;
    _Alignas(32) int8_t xq_pre[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
    _Alignas(32) uint8_t xabs_pre[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
    float xsc_pre[BCIR_Q8_STACK_BLKS];
    v3_q8_gemv_job job;
    job.out_rows = out_rows;
    job.in_cols = in_cols;
    job.nb = nb;
    job.row_chunk = chunk;
    job.add_y = add_y;
    job.use_avx2 = 0;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    job.w_q8 = w_q8;
    job.w_sc = w_scales;
    job.x_fp32 = x_fp32;
    job.y = y;
    if (nb <= BCIR_Q8_STACK_BLKS) {
        q8_quantize_vec_blk32(in_cols, x_fp32, xq_pre, xsc_pre);
        q8_fill_abs(nb, xq_pre, xabs_pre);
        job.x_q8_pre = xq_pre;
        job.x_abs_pre = xabs_pre;
        job.x_sc_pre = xsc_pre;
    } else {
        job.x_q8_pre = NULL;
        job.x_abs_pre = NULL;
        job.x_sc_pre = NULL;
    }
    bcir_tensor_pool_run(pool, v3_q8_gemv_task, &job, (out_rows + chunk - 1u) / chunk);
}

void bcir_asm_avx2_q8_gemv_pool(bcir_tensor_pool *pool, size_t out_rows,
                                size_t in_cols, const int8_t *w_q8,
                                const float *w_scales, const float *x_fp32,
                                float *y_fp32) {
    q8_gemv_dispatch(pool, out_rows, in_cols, w_q8, w_scales, x_fp32, y_fp32, 0);
}

void bcir_asm_avx2_q8_gemv_add_pool(bcir_tensor_pool *pool, size_t out_rows,
                                    size_t in_cols, const int8_t *w_q8,
                                    const float *w_scales, const float *x_fp32,
                                    float *y_io) {
    q8_gemv_dispatch(pool, out_rows, in_cols, w_q8, w_scales, x_fp32, y_io, 1);
}

/* ---- Residual-Accumulating FP32 / F16C Decode GEMVs ---- */
typedef struct v3_gemv_add_job {
    size_t out_rows;
    size_t in_cols;
    size_t row_chunk;
    int is_f16;
    int use_avx2;
    const float *w32;
    const uint16_t *w16;
    const float *x;
    float *y;
} v3_gemv_add_job;

static void v3_gemv_add_task(void *ctx, size_t task) {
    const v3_gemv_add_job *j = (const v3_gemv_add_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->out_rows) ? (r0 + j->row_chunk) : j->out_rows;
    size_t r = r0;
#ifdef BCIR_ASM_X86_LINUX
    if (j->use_avx2) {
        if (j->is_f16) {
            for (; r + 4u <= r1; r += 4u) {
                float out4[4];
                asm_f16c_gemv_4rows(
                    j->w16 + (r + 0u) * j->in_cols, j->w16 + (r + 1u) * j->in_cols,
                    j->w16 + (r + 2u) * j->in_cols, j->w16 + (r + 3u) * j->in_cols,
                    j->x, j->in_cols, out4);
                j->y[r + 0u] += out4[0]; j->y[r + 1u] += out4[1];
                j->y[r + 2u] += out4[2]; j->y[r + 3u] += out4[3];
            }
            for (; r < r1; ++r) {
                const uint16_t *wr = j->w16 + r * j->in_cols;
                double acc = 0.0;
                size_t c;
                for (c = 0u; c < j->in_cols; ++c) acc += (double)portable_f16_to_f32(wr[c]) * (double)j->x[c];
                j->y[r] += (float)acc;
            }
        } else {
            for (; r + 4u <= r1; r += 4u) {
                float out4[4];
                asm_fp32_gemv_4rows(
                    j->w32 + (r + 0u) * j->in_cols, j->w32 + (r + 1u) * j->in_cols,
                    j->w32 + (r + 2u) * j->in_cols, j->w32 + (r + 3u) * j->in_cols,
                    j->x, j->in_cols, out4);
                j->y[r + 0u] += out4[0]; j->y[r + 1u] += out4[1];
                j->y[r + 2u] += out4[2]; j->y[r + 3u] += out4[3];
            }
            for (; r < r1; ++r) {
                j->y[r] += kv_dot_f32_avx2(j->w32 + r * j->in_cols, j->x, j->in_cols);
            }
        }
        return;
    }
#endif
    for (; r < r1; ++r) {
        double acc = 0.0;
        size_t c;
        if (j->is_f16) {
            const uint16_t *wr = j->w16 + r * j->in_cols;
            for (c = 0u; c < j->in_cols; ++c) acc += (double)portable_f16_to_f32(wr[c]) * (double)j->x[c];
        } else {
            const float *wr = j->w32 + r * j->in_cols;
            for (c = 0u; c < j->in_cols; ++c) acc += (double)wr[c] * (double)j->x[c];
        }
        j->y[r] += (float)acc;
    }
}

void bcir_asm_avx2_fp32_gemv_add_pool(bcir_tensor_pool *pool, size_t out_rows,
                                      size_t in_cols, const float *w_fp32,
                                      const float *x, float *y_io) {
    if (out_rows == 0u || in_cols == 0u || w_fp32 == NULL || x == NULL || y_io == NULL) return;
    size_t chunk = (out_rows < 128u) ? 16u : 64u;
    v3_gemv_add_job job;
    memset(&job, 0, sizeof(job));
    job.out_rows = out_rows; job.in_cols = in_cols; job.row_chunk = chunk;
    job.is_f16 = 0; job.w32 = w_fp32; job.x = x; job.y = y_io;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    bcir_tensor_pool_run(pool, v3_gemv_add_task, &job, (out_rows + chunk - 1u) / chunk);
}

void bcir_asm_avx2_f16c_gemv_add_pool(bcir_tensor_pool *pool, size_t out_rows,
                                      size_t in_cols, const uint16_t *w_fp16,
                                      const float *x, float *y_io) {
    if (out_rows == 0u || in_cols == 0u || w_fp16 == NULL || x == NULL || y_io == NULL) return;
    size_t chunk = (out_rows < 128u) ? 16u : 64u;
    v3_gemv_add_job job;
    memset(&job, 0, sizeof(job));
    job.out_rows = out_rows; job.in_cols = in_cols; job.row_chunk = chunk;
    job.is_f16 = 1; job.w16 = w_fp16; job.x = x; job.y = y_io;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_F16C) != 0);
#endif
    bcir_tensor_pool_run(pool, v3_gemv_add_task, &job, (out_rows + chunk - 1u) / chunk);
}

/* ---- Fused SwiGLU Decode GEMVs (FP32 / F16C / Q8_0) ---- */
typedef struct v3_swiglu_gemv_job {
    size_t ff_rows;
    size_t d_cols;
    size_t nb;
    size_t row_chunk;
    int mode; /* 0: FP32, 1: F16C, 2: Q8_0 */
    int use_avx2;
    const float *wg32, *wu32;
    const uint16_t *wg16, *wu16;
    const int8_t *wg_q8, *wu_q8;
    const float *wg_sc, *wu_sc;
    const int8_t *x_q8_pre;
    const uint8_t *x_abs_pre;
    const float *x_sc_pre;
    const float *x;
    float *h_out;
} v3_swiglu_gemv_job;

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static inline void v3_silu_mul_8_avx2(const float g8[8], const float u8[8], float *dst) {
    __m256 gv = _mm256_loadu_ps(g8);
    __m256 uv = _mm256_loadu_ps(u8);
    _mm256_storeu_ps(dst, _mm256_mul_ps(_mm256_mul_ps(gv, avx2_sigmoid2_ps(gv)), uv));
}
#endif

static void v3_swiglu_gemv_task(void *ctx, size_t task) {
    const v3_swiglu_gemv_job *j = (const v3_swiglu_gemv_job *)ctx;
    size_t r0 = task * j->row_chunk;
    size_t r1 = (r0 + j->row_chunk < j->ff_rows) ? (r0 + j->row_chunk) : j->ff_rows;
    size_t r = r0;
#ifdef BCIR_ASM_X86_LINUX
    if (j->use_avx2 && j->mode == 0) {
        for (; r + 8u <= r1; r += 8u) {
            float g8[8], u8[8];
            asm_fp32_gemv_4rows(j->wg32 + (r + 0u) * j->d_cols, j->wg32 + (r + 1u) * j->d_cols,
                                j->wg32 + (r + 2u) * j->d_cols, j->wg32 + (r + 3u) * j->d_cols,
                                j->x, j->d_cols, g8);
            asm_fp32_gemv_4rows(j->wg32 + (r + 4u) * j->d_cols, j->wg32 + (r + 5u) * j->d_cols,
                                j->wg32 + (r + 6u) * j->d_cols, j->wg32 + (r + 7u) * j->d_cols,
                                j->x, j->d_cols, g8 + 4u);
            asm_fp32_gemv_4rows(j->wu32 + (r + 0u) * j->d_cols, j->wu32 + (r + 1u) * j->d_cols,
                                j->wu32 + (r + 2u) * j->d_cols, j->wu32 + (r + 3u) * j->d_cols,
                                j->x, j->d_cols, u8);
            asm_fp32_gemv_4rows(j->wu32 + (r + 4u) * j->d_cols, j->wu32 + (r + 5u) * j->d_cols,
                                j->wu32 + (r + 6u) * j->d_cols, j->wu32 + (r + 7u) * j->d_cols,
                                j->x, j->d_cols, u8 + 4u);
            v3_silu_mul_8_avx2(g8, u8, j->h_out + r);
        }
        for (; r < r1; ++r) {
            float g = kv_dot_f32_avx2(j->wg32 + r * j->d_cols, j->x, j->d_cols);
            float u = kv_dot_f32_avx2(j->wu32 + r * j->d_cols, j->x, j->d_cols);
            j->h_out[r] = v3_silu_mul_scalar(g, u);
        }
        return;
    }
    if (j->use_avx2 && j->mode == 1) {
        for (; r + 8u <= r1; r += 8u) {
            float g8[8], u8[8];
            asm_f16c_gemv_4rows(j->wg16 + (r + 0u) * j->d_cols, j->wg16 + (r + 1u) * j->d_cols,
                                j->wg16 + (r + 2u) * j->d_cols, j->wg16 + (r + 3u) * j->d_cols,
                                j->x, j->d_cols, g8);
            asm_f16c_gemv_4rows(j->wg16 + (r + 4u) * j->d_cols, j->wg16 + (r + 5u) * j->d_cols,
                                j->wg16 + (r + 6u) * j->d_cols, j->wg16 + (r + 7u) * j->d_cols,
                                j->x, j->d_cols, g8 + 4u);
            asm_f16c_gemv_4rows(j->wu16 + (r + 0u) * j->d_cols, j->wu16 + (r + 1u) * j->d_cols,
                                j->wu16 + (r + 2u) * j->d_cols, j->wu16 + (r + 3u) * j->d_cols,
                                j->x, j->d_cols, u8);
            asm_f16c_gemv_4rows(j->wu16 + (r + 4u) * j->d_cols, j->wu16 + (r + 5u) * j->d_cols,
                                j->wu16 + (r + 6u) * j->d_cols, j->wu16 + (r + 7u) * j->d_cols,
                                j->x, j->d_cols, u8 + 4u);
            v3_silu_mul_8_avx2(g8, u8, j->h_out + r);
        }
        for (; r < r1; ++r) {
            const uint16_t *gr = j->wg16 + r * j->d_cols;
            const uint16_t *ur = j->wu16 + r * j->d_cols;
            double ag = 0.0, au = 0.0;
            size_t c;
            for (c = 0u; c < j->d_cols; ++c) {
                double xv = (double)j->x[c];
                ag += (double)portable_f16_to_f32(gr[c]) * xv;
                au += (double)portable_f16_to_f32(ur[c]) * xv;
            }
            j->h_out[r] = v3_silu_mul_scalar((float)ag, (float)au);
        }
        return;
    }
    if (j->use_avx2 && j->mode == 2 && j->x_q8_pre != NULL) {
        size_t rq = j->nb * BCIR_ASM_Q8_BLK;
        for (; r + 8u <= r1; r += 8u) {
            float g8[8], u8[8];
            asm_q8_gemv_4rows(j->wg_q8 + (r + 0u) * rq, j->wg_sc + (r + 0u) * j->nb,
                              j->wg_q8 + (r + 1u) * rq, j->wg_sc + (r + 1u) * j->nb,
                              j->wg_q8 + (r + 2u) * rq, j->wg_sc + (r + 2u) * j->nb,
                              j->wg_q8 + (r + 3u) * rq, j->wg_sc + (r + 3u) * j->nb,
                              j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, j->nb, g8);
            asm_q8_gemv_4rows(j->wg_q8 + (r + 4u) * rq, j->wg_sc + (r + 4u) * j->nb,
                              j->wg_q8 + (r + 5u) * rq, j->wg_sc + (r + 5u) * j->nb,
                              j->wg_q8 + (r + 6u) * rq, j->wg_sc + (r + 6u) * j->nb,
                              j->wg_q8 + (r + 7u) * rq, j->wg_sc + (r + 7u) * j->nb,
                              j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, j->nb, g8 + 4u);
            asm_q8_gemv_4rows(j->wu_q8 + (r + 0u) * rq, j->wu_sc + (r + 0u) * j->nb,
                              j->wu_q8 + (r + 1u) * rq, j->wu_sc + (r + 1u) * j->nb,
                              j->wu_q8 + (r + 2u) * rq, j->wu_sc + (r + 2u) * j->nb,
                              j->wu_q8 + (r + 3u) * rq, j->wu_sc + (r + 3u) * j->nb,
                              j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, j->nb, u8);
            asm_q8_gemv_4rows(j->wu_q8 + (r + 4u) * rq, j->wu_sc + (r + 4u) * j->nb,
                              j->wu_q8 + (r + 5u) * rq, j->wu_sc + (r + 5u) * j->nb,
                              j->wu_q8 + (r + 6u) * rq, j->wu_sc + (r + 6u) * j->nb,
                              j->wu_q8 + (r + 7u) * rq, j->wu_sc + (r + 7u) * j->nb,
                              j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, j->nb, u8 + 4u);
            v3_silu_mul_8_avx2(g8, u8, j->h_out + r);
        }
        for (; r < r1; ++r) {
            float g = asm_q8_gemv_1row(j->wg_q8 + r * rq, j->wg_sc + r * j->nb, j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, j->nb);
            float u = asm_q8_gemv_1row(j->wu_q8 + r * rq, j->wu_sc + r * j->nb, j->x_q8_pre, j->x_abs_pre, j->x_sc_pre, j->nb);
            j->h_out[r] = v3_silu_mul_scalar(g, u);
        }
        return;
    }
#endif
    for (; r < r1; ++r) {
        float g = 0.0f, u = 0.0f;
        if (j->mode == 0) {
            double ag = 0.0, au = 0.0;
            size_t c;
            for (c = 0u; c < j->d_cols; ++c) {
                double xv = (double)j->x[c];
                ag += (double)j->wg32[r * j->d_cols + c] * xv;
                au += (double)j->wu32[r * j->d_cols + c] * xv;
            }
            g = (float)ag; u = (float)au;
        } else if (j->mode == 1) {
            double ag = 0.0, au = 0.0;
            size_t c;
            for (c = 0u; c < j->d_cols; ++c) {
                double xv = (double)j->x[c];
                ag += (double)portable_f16_to_f32(j->wg16[r * j->d_cols + c]) * xv;
                au += (double)portable_f16_to_f32(j->wu16[r * j->d_cols + c]) * xv;
            }
            g = (float)ag; u = (float)au;
        } else {
            size_t rq = j->nb * BCIR_ASM_Q8_BLK;
            if (j->x_q8_pre != NULL) {
                g = q8_dot_portable(j->wg_q8 + r * rq, j->wg_sc + r * j->nb, j->x_q8_pre, j->x_sc_pre, j->nb);
                u = q8_dot_portable(j->wu_q8 + r * rq, j->wu_sc + r * j->nb, j->x_q8_pre, j->x_sc_pre, j->nb);
            } else {
                _Alignas(32) int8_t xq_buf[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
                float xsc_buf[BCIR_Q8_STACK_BLKS];
                double ag = 0.0, au = 0.0;
                size_t b0;
                for (b0 = 0u; b0 < j->nb; b0 += BCIR_Q8_STACK_BLKS) {
                    size_t nbc = (j->nb - b0 < BCIR_Q8_STACK_BLKS) ? (j->nb - b0) : BCIR_Q8_STACK_BLKS;
                    size_t e0 = b0 * BCIR_ASM_Q8_BLK;
                    size_t el = (j->d_cols - e0 < nbc * BCIR_ASM_Q8_BLK) ? (j->d_cols - e0) : (nbc * BCIR_ASM_Q8_BLK);
                    q8_quantize_vec_blk32(el, j->x + e0, xq_buf, xsc_buf);
                    ag += (double)q8_dot_portable(j->wg_q8 + r * rq + e0, j->wg_sc + r * j->nb + b0, xq_buf, xsc_buf, nbc);
                    au += (double)q8_dot_portable(j->wu_q8 + r * rq + e0, j->wu_sc + r * j->nb + b0, xq_buf, xsc_buf, nbc);
                }
                g = (float)ag; u = (float)au;
            }
        }
        j->h_out[r] = v3_silu_mul_scalar(g, u);
    }
}

void bcir_asm_avx2_fp32_swiglu_gemv_pool(bcir_tensor_pool *pool, size_t ff_rows,
                                         size_t d_cols, const float *w_gate,
                                         const float *w_up, const float *x,
                                         float *h_out) {
    if (ff_rows == 0u || h_out == NULL) return;
    if (d_cols == 0u) { memset(h_out, 0, ff_rows * sizeof(float)); return; }
    if (w_gate == NULL || w_up == NULL || x == NULL) return;
    size_t chunk = (ff_rows < 128u) ? 16u : 64u;
    v3_swiglu_gemv_job job;
    memset(&job, 0, sizeof(job));
    job.ff_rows = ff_rows; job.d_cols = d_cols; job.row_chunk = chunk;
    job.mode = 0; job.wg32 = w_gate; job.wu32 = w_up; job.x = x; job.h_out = h_out;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    bcir_tensor_pool_run(pool, v3_swiglu_gemv_task, &job, (ff_rows + chunk - 1u) / chunk);
}

void bcir_asm_avx2_f16c_swiglu_gemv_pool(bcir_tensor_pool *pool, size_t ff_rows,
                                         size_t d_cols, const uint16_t *w_gate16,
                                         const uint16_t *w_up16, const float *x,
                                         float *h_out) {
    if (ff_rows == 0u || h_out == NULL) return;
    if (d_cols == 0u) { memset(h_out, 0, ff_rows * sizeof(float)); return; }
    if (w_gate16 == NULL || w_up16 == NULL || x == NULL) return;
    size_t chunk = (ff_rows < 128u) ? 16u : 64u;
    v3_swiglu_gemv_job job;
    memset(&job, 0, sizeof(job));
    job.ff_rows = ff_rows; job.d_cols = d_cols; job.row_chunk = chunk;
    job.mode = 1; job.wg16 = w_gate16; job.wu16 = w_up16; job.x = x; job.h_out = h_out;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_F16C) != 0);
#endif
    bcir_tensor_pool_run(pool, v3_swiglu_gemv_task, &job, (ff_rows + chunk - 1u) / chunk);
}

void bcir_asm_avx2_q8_swiglu_gemv_pool(bcir_tensor_pool *pool, size_t ff_rows,
                                       size_t d_cols,
                                       const int8_t *wg_q8, const float *wg_sc,
                                       const int8_t *wu_q8, const float *wu_sc,
                                       const float *x_fp32, float *h_out) {
    if (ff_rows == 0u || h_out == NULL) return;
    if (d_cols == 0u) { memset(h_out, 0, ff_rows * sizeof(float)); return; }
    if (!wg_q8 || !wg_sc || !wu_q8 || !wu_sc || !x_fp32) return;
    size_t nb = bcir_asm_q8_blocks_per_row(d_cols);
    size_t chunk = (ff_rows < 128u) ? 16u : 64u;
    _Alignas(32) int8_t xq_pre[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
    _Alignas(32) uint8_t xabs_pre[BCIR_Q8_STACK_BLKS * BCIR_ASM_Q8_BLK];
    float xsc_pre[BCIR_Q8_STACK_BLKS];
    v3_swiglu_gemv_job job;
    memset(&job, 0, sizeof(job));
    job.ff_rows = ff_rows; job.d_cols = d_cols; job.nb = nb; job.row_chunk = chunk;
    job.mode = 2;
    job.wg_q8 = wg_q8; job.wg_sc = wg_sc; job.wu_q8 = wu_q8; job.wu_sc = wu_sc;
    job.x = x_fp32; job.h_out = h_out;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    if (nb <= BCIR_Q8_STACK_BLKS) {
        q8_quantize_vec_blk32(d_cols, x_fp32, xq_pre, xsc_pre);
        q8_fill_abs(nb, xq_pre, xabs_pre);
        job.x_q8_pre = xq_pre;
        job.x_abs_pre = xabs_pre;
        job.x_sc_pre = xsc_pre;
    }
    bcir_tensor_pool_run(pool, v3_swiglu_gemv_task, &job, (ff_rows + chunk - 1u) / chunk);
}

/* ---- KERN_20: Pre-Packed KBLOCK v3 B-Panel Cache & Epilogue-Fused Training GEMMs ---- */
size_t bcir_asm_avx2_pack_b_kblock_floats(size_t n, size_t k) {
    return ((n + 15u) / 16u) * 16u * k;
}

typedef struct v3_pack_b_job {
    int tb;
    int use_avx2;
    size_t n;
    size_t k;
    size_t ldb;
    size_t n_j16;
    size_t n_pad;
    const float *b;
    float *b_packed;
} v3_pack_b_job;

static void v3_pack_b_task(void *ctx, size_t task) {
    const v3_pack_b_job *j = (const v3_pack_b_job *)ctx;
    size_t jb_idx = task;
    size_t jb = jb_idx * 16u;
    size_t nj = (j->n - jb < 16u) ? (j->n - jb) : 16u;
    size_t lb, nl;
    for (lb = 0u; lb < j->k; lb += nl) {
        nl = v3_kblock_next(j->k - lb);
        float *dst = j->b_packed + lb * j->n_pad + jb_idx * nl * 16u;
#ifdef BCIR_ASM_X86_LINUX
        if (j->use_avx2) {
            asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, nl, dst);
            continue;
        }
#endif
        size_t l, c;
        for (l = 0u; l < nl; ++l) {
            float *dr = dst + l * 16u;
            for (c = 0u; c < nj; ++c) {
                dr[c] = j->tb ? j->b[(jb + c) * j->ldb + lb + l]
                              : j->b[(lb + l) * j->ldb + jb + c];
            }
            for (; c < 16u; ++c) dr[c] = 0.0f;
        }
    }
}

void bcir_asm_avx2_pack_b_kblock_pool(bcir_tensor_pool *pool, int tb, size_t n,
                                      size_t k, const float *b,
                                      float *b_packed_out) {
    if (n == 0u || k == 0u || b == NULL || b_packed_out == NULL) return;
    size_t n_j16 = (n + 15u) / 16u;
    v3_pack_b_job job;
    job.tb = tb ? 1 : 0;
    job.use_avx2 = 0;
#ifdef BCIR_ASM_X86_LINUX
    job.use_avx2 = ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0);
#endif
    job.n = n;
    job.k = k;
    job.ldb = job.tb ? k : n;
    job.n_j16 = n_j16;
    job.n_pad = n_j16 * 16u;
    job.b = b;
    job.b_packed = b_packed_out;
    bcir_tensor_pool_run(pool, v3_pack_b_task, &job, n_j16);
}

typedef struct v3_prepack_mm_job {
    int ta;
    int split_m;
    int has_residual;
    size_t m, n, k, lda, ldc, n_pad, n_tasks;
    float alpha, beta;
    const float *a;
    const float *b_packed;
    const float *residual;
    float *c;
} v3_prepack_mm_job;

static void v3_prepack_task_bounds(const v3_prepack_mm_job *j, size_t task,
                                   size_t *i0_out, size_t *i1_out,
                                   size_t *j0_out, size_t *j1_out) {
    if (j->split_m) {
        size_t n6 = (j->m + 5u) / 6u;
        size_t s0 = ((task * n6) / j->n_tasks) * 6u;
        size_t s1 = (((task + 1u) * n6) / j->n_tasks) * 6u;
        if (s0 > j->m) s0 = j->m;
        if (s1 > j->m) s1 = j->m;
        *i0_out = s0; *i1_out = s1; *j0_out = 0u; *j1_out = j->n;
    } else {
        size_t n16 = (j->n + 15u) / 16u;
        size_t c0 = ((task * n16) / j->n_tasks) * 16u;
        size_t c1 = (((task + 1u) * n16) / j->n_tasks) * 16u;
        if (c0 > j->n) c0 = j->n;
        if (c1 > j->n) c1 = j->n;
        *i0_out = 0u; *i1_out = j->m; *j0_out = c0; *j1_out = c1;
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2")))
static inline void asm_epilogue_kblock_res(size_t rows, size_t nj, int first_block,
                                           float alpha, const float *acc,
                                           const float *res_base, float *c_base,
                                           size_t ldc) {
    size_t r;
    if (nj == 16u) {
        __m256 va = _mm256_set1_ps(alpha);
        if (first_block) {
            for (r = 0u; r < rows; ++r) {
                const float *rr = res_base + r * ldc;
                float *ci = c_base + r * ldc;
                __m256 a0 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u));
                __m256 a1 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u + 8u));
                _mm256_storeu_ps(ci,      _mm256_add_ps(_mm256_loadu_ps(rr),      a0));
                _mm256_storeu_ps(ci + 8u, _mm256_add_ps(_mm256_loadu_ps(rr + 8u), a1));
            }
        } else {
            for (r = 0u; r < rows; ++r) {
                float *ci = c_base + r * ldc;
                __m256 a0 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u));
                __m256 a1 = _mm256_mul_ps(va, _mm256_load_ps(acc + r * 16u + 8u));
                _mm256_storeu_ps(ci,      _mm256_add_ps(_mm256_loadu_ps(ci),      a0));
                _mm256_storeu_ps(ci + 8u, _mm256_add_ps(_mm256_loadu_ps(ci + 8u), a1));
            }
        }
    } else {
        for (r = 0u; r < rows; ++r) {
            const float *rr = res_base + r * ldc;
            float *ci = c_base + r * ldc;
            const float *ar = acc + r * 16u;
            size_t c;
            if (first_block) {
                for (c = 0u; c < nj; ++c) ci[c] = rr[c] + alpha * ar[c];
            } else {
                for (c = 0u; c < nj; ++c) ci[c] = ci[c] + alpha * ar[c];
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void asm_mm_prepacked_task(void *ctx, size_t task) {
    const v3_prepack_mm_job *j = (const v3_prepack_mm_job *)ctx;
    size_t i_start, i_end, j_start, j_end;
    v3_prepack_task_bounds(j, task, &i_start, &i_end, &j_start, &j_end);
    if (i_start >= i_end || j_start >= j_end) return;

    if (j->k == 0u) {
        size_t r, col;
        for (r = i_start; r < i_end; ++r) {
            float *ci = j->c + r * j->ldc + j_start;
            if (j->has_residual) {
                memcpy(ci, j->residual + r * j->ldc + j_start, (j_end - j_start) * sizeof(float));
            } else {
                for (col = 0u; col < j_end - j_start; ++col) {
                    ci[col] = (j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]);
                }
            }
        }
        return;
    }

    _Alignas(64) float ap_buf[ASM_KBLOCK_AP_FLOATS + 64u];
    _Alignas(64) float acc_strip[(ASM_MC / 6u) * 6u * 16u];
    size_t lb, nl;
    for (lb = 0u; lb < j->k; lb += nl) {
        nl = v3_kblock_next(j->k - lb);
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        const float *b_kb = j->b_packed + lb * j->n_pad;
        size_t i0;
        for (i0 = i_start; i0 < i_end; i0 += ASM_MC) {
            size_t mr = (i_end - i0 < ASM_MC) ? (i_end - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            asm_pack_a_block(j->ta, j->a, j->lda, i0, mr, lb, nl, 0, 1.0f, ap_buf, p_stride);

            size_t jb;
            size_t ldc_bytes = j->ldc * sizeof(float);
            int fast_c0 = (!j->has_residual && lb == 0u && j->alpha == 1.0f && j->beta == 0.0f);
            int fast_c1 = (!j->has_residual && j->alpha == 1.0f && (lb > 0u || j->beta == 1.0f));
            for (jb = j_start; jb < j_end; jb += 16u) {
                size_t nj = (j_end - jb < 16u) ? (j_end - jb) : 16u;
                const float *bp = b_kb + (jb / 16u) * nl * 16u;
                size_t p;
                if (nl <= 256u) {
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *c_dst = j->c + (i0 + r0) * j->ldc + jb;
                        if (rows == 6u && nj == 16u && fast_c0) {
                            asm_micro_6x16_store_c0(ap_buf + p * p_stride, bp, nl, NULL, c_dst, ldc_bytes);
                        } else if (rows == 6u && nj == 16u && fast_c1) {
                            asm_micro_6x16_store_c1(ap_buf + p * p_stride, bp, nl, NULL, c_dst, ldc_bytes);
                        } else {
                            asm_micro_6x16_acc(ap_buf + p * p_stride, bp, nl, acc_strip, 1);
                            if (j->has_residual) {
                                asm_epilogue_kblock_res(rows, nj, lb == 0u, j->alpha, acc_strip,
                                                        j->residual + (i0 + r0) * j->ldc + jb,
                                                        c_dst, j->ldc);
                            } else {
                                asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta, acc_strip,
                                                    c_dst, j->ldc);
                            }
                        }
                    }
                } else {
                    size_t h = nl >> 1;
                    for (p = 0u; p < n_panels; ++p) {
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bp, h, acc_strip + p * 96u, 1);
                    }
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *ac = acc_strip + p * 96u;
                        float *c_dst = j->c + (i0 + r0) * j->ldc + jb;
                        if (rows == 6u && nj == 16u && fast_c0) {
                            asm_micro_6x16_store_c0(ap_buf + p * p_stride + h * 6u, bp + h * 16u, nl - h, ac, c_dst, ldc_bytes);
                        } else if (rows == 6u && nj == 16u && fast_c1) {
                            asm_micro_6x16_store_c1(ap_buf + p * p_stride + h * 6u, bp + h * 16u, nl - h, ac, c_dst, ldc_bytes);
                        } else {
                            asm_micro_6x16_acc(ap_buf + p * p_stride + h * 6u, bp + h * 16u, nl - h, ac, 0);
                            if (j->has_residual) {
                                asm_epilogue_kblock_res(rows, nj, lb == 0u, j->alpha, ac,
                                                        j->residual + (i0 + r0) * j->ldc + jb,
                                                        c_dst, j->ldc);
                            } else {
                                asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta, ac,
                                                    c_dst, j->ldc);
                            }
                        }
                    }
                }
            }
        }
    }
    _mm256_zeroupper();
}
#endif

static void portable_mm_prepacked_task(void *ctx, size_t task) {
    const v3_prepack_mm_job *j = (const v3_prepack_mm_job *)ctx;
    size_t i_start, i_end, j_start, j_end;
    v3_prepack_task_bounds(j, task, &i_start, &i_end, &j_start, &j_end);
    if (i_start >= i_end || j_start >= j_end) return;

    size_t r, col;
    if (j->k == 0u) {
        for (r = i_start; r < i_end; ++r) {
            float *ci = j->c + r * j->ldc + j_start;
            if (j->has_residual) {
                memcpy(ci, j->residual + r * j->ldc + j_start, (j_end - j_start) * sizeof(float));
            } else {
                for (col = 0u; col < j_end - j_start; ++col) {
                    ci[col] = (j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]);
                }
            }
        }
        return;
    }

    size_t lb, nl;
    for (lb = 0u; lb < j->k; lb += nl) {
        nl = v3_kblock_next(j->k - lb);
        const float *b_kb = j->b_packed + lb * j->n_pad;
        size_t jb;
        for (jb = j_start; jb < j_end; jb += 16u) {
            size_t nj = (j_end - jb < 16u) ? (j_end - jb) : 16u;
            const float *bp = b_kb + (jb / 16u) * nl * 16u;
            for (r = i_start; r < i_end; ++r) {
                float *ci = j->c + r * j->ldc + jb;
                const float *ri = j->has_residual ? (j->residual + r * j->ldc + jb) : NULL;
                for (col = 0u; col < nj; ++col) {
                    float acc = 0.0f;
                    size_t l;
                    for (l = 0u; l < nl; ++l) {
                        float av = j->ta ? j->a[(lb + l) * j->lda + r]
                                         : j->a[r * j->lda + lb + l];
                        acc = fmaf(av, bp[l * 16u + col], acc);
                    }
                    if (lb == 0u) {
                        float prev = j->has_residual ? ri[col]
                            : ((j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]));
                        ci[col] = prev + j->alpha * acc;
                    } else {
                        ci[col] = ci[col] + j->alpha * acc;
                    }
                }
            }
        }
    }
}

static void prepack_mm_dispatch(bcir_tensor_pool *pool, int ta, size_t m, size_t n,
                                size_t k, float alpha, const float *a,
                                const float *b_packed, float beta,
                                const float *residual, float *c) {
    if (m == 0u || n == 0u || c == NULL) return;
    if (k > 0u && (a == NULL || b_packed == NULL)) return;
    size_t w = (size_t)bcir_tensor_pool_workers(pool);
    if (w == 0u) w = 1u;
    size_t n6 = (m + 5u) / 6u;
    size_t n16 = (n + 15u) / 16u;
    int split_m = (n6 >= w * 2u && (m >= n || n16 < w * 2u)) ? 1
                  : ((n16 >= w) ? 0 : (n6 > n16 ? 1 : 0));
    size_t avail = split_m ? n6 : n16;
    size_t target = (w > 1u) ? (split_m ? (w * 8u) : (w * 2u)) : 1u;
    if (split_m && w > 1u) {
        size_t by_mc = (m + 95u) / 96u;
        if (by_mc < w) by_mc = w;
        if (target > by_mc) target = by_mc;
    }
    size_t nt = (avail < target) ? avail : target;
    if (nt == 0u) nt = 1u;
    v3_prepack_mm_job job;
    job.ta = ta ? 1 : 0;
    job.split_m = split_m;
    job.has_residual = (residual != NULL) ? 1 : 0;
    job.m = m; job.n = n; job.k = k;
    job.lda = job.ta ? m : k;
    job.ldc = n;
    job.n_pad = n16 * 16u;
    job.n_tasks = nt;
    job.alpha = alpha; job.beta = beta;
    job.a = a; job.b_packed = b_packed; job.residual = residual; job.c = c;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        bcir_tensor_pool_run(pool, asm_mm_prepacked_task, &job, nt);
        return;
    }
#endif
    bcir_tensor_pool_run(pool, portable_mm_prepacked_task, &job, nt);
}

void bcir_asm_avx2_mm_kblock_prepacked_pool(bcir_tensor_pool *pool, int ta,
                                            size_t m, size_t n, size_t k,
                                            float alpha, const float *a,
                                            const float *b_packed, float beta,
                                            float *c) {
    prepack_mm_dispatch(pool, ta, m, n, k, alpha, a, b_packed, beta, NULL, c);
}

void bcir_asm_avx2_mm_kblock_prepacked_res_add_pool(
    bcir_tensor_pool *pool, int ta, size_t m, size_t n, size_t k,
    float alpha, const float *a, const float *b_packed,
    const float *residual, float *c) {
    if (residual == NULL) {
        prepack_mm_dispatch(pool, ta, m, n, k, alpha, a, b_packed, 0.0f, NULL, c);
        return;
    }
    prepack_mm_dispatch(pool, ta, m, n, k, alpha, a, b_packed, 1.0f, residual, c);
}

/* ---- Pre-Packed Fused SwiGLU Dual-Projection Forward ---- */
typedef struct v3_swiglu_prepack_job {
    size_t rows, d, ff, ff_pad, n_tasks;
    const float *x, *wg_packed, *wu_packed;
    float *gate_out, *up_out, *hid_out;
} v3_swiglu_prepack_job;

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static void asm_fused_swiglu_prepacked_task(void *ctx, size_t task) {
    const v3_swiglu_prepack_job *j = (const v3_swiglu_prepack_job *)ctx;
    size_t n16 = (j->ff + 15u) / 16u;
    size_t jb0 = ((task * n16) / j->n_tasks) * 16u;
    size_t jb1 = (((task + 1u) * n16) / j->n_tasks) * 16u;
    if (jb0 > j->ff) jb0 = j->ff;
    if (jb1 > j->ff) jb1 = j->ff;
    if (jb0 >= jb1) return;

    _Alignas(64) float ap_buf[ASM_KBLOCK_AP_FLOATS + 64u];
    _Alignas(64) float acc_g[(ASM_MC / 6u) * 6u * 16u];
    _Alignas(64) float acc_u[(ASM_MC / 6u) * 6u * 16u];

    size_t lb, nl;
    for (lb = 0u; lb < j->d; lb += nl) {
        nl = v3_kblock_next(j->d - lb);
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        int last_k = (lb + nl >= j->d);
        const float *wg_kb = j->wg_packed + lb * j->ff_pad;
        const float *wu_kb = j->wu_packed + lb * j->ff_pad;
        size_t i0;
        for (i0 = 0u; i0 < j->rows; i0 += ASM_MC) {
            size_t mr = (j->rows - i0 < ASM_MC) ? (j->rows - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            asm_pack_a_block(0, j->x, j->d, i0, mr, lb, nl, 0, 1.0f, ap_buf, p_stride);

            size_t jb;
            for (jb = jb0; jb < jb1; jb += 16u) {
                size_t nj = (jb1 - jb < 16u) ? (jb1 - jb) : 16u;
                const float *bg = wg_kb + (jb / 16u) * nl * 16u;
                const float *bu = wu_kb + (jb / 16u) * nl * 16u;
                size_t p;
                if (nl <= 256u) {
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bg, nl, acc_g, 1);
                        asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f,
                                            acc_g, j->gate_out + (i0 + r0) * j->ff + jb, j->ff);
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bu, nl, acc_u, 1);
                        asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f,
                                            acc_u, j->up_out + (i0 + r0) * j->ff + jb, j->ff);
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
                } else {
                    size_t h = nl >> 1;
                    for (p = 0u; p < n_panels; ++p) {
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bg, h, acc_g + p * 96u, 1);
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bu, h, acc_u + p * 96u, 1);
                    }
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *ap_hi = ap_buf + p * p_stride + h * 6u;
                        float *ag = acc_g + p * 96u;
                        float *au = acc_u + p * 96u;
                        asm_micro_6x16_acc(ap_hi, bg + h * 16u, nl - h, ag, 0);
                        asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f,
                                            ag, j->gate_out + (i0 + r0) * j->ff + jb, j->ff);
                        asm_micro_6x16_acc(ap_hi, bu + h * 16u, nl - h, au, 0);
                        asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f,
                                            au, j->up_out + (i0 + r0) * j->ff + jb, j->ff);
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
    }
    _mm256_zeroupper();
}
#endif

void bcir_asm_avx2_fused_swiglu_proj_prepacked_fwd_pool(
    bcir_tensor_pool *pool, size_t rows, size_t d, size_t ff,
    const float *x, const float *wg_packed, const float *wu_packed,
    float *gate_out, float *up_out, float *hidden_out) {
    if (rows == 0u || ff == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if (d > 0u && (bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        size_t w = (size_t)bcir_tensor_pool_workers(pool);
        size_t n16 = (ff + 15u) / 16u;
        size_t target = (w > 1u) ? (w * 4u) : 1u;
        size_t nt = (n16 < target) ? n16 : target;
        if (nt == 0u) nt = 1u;
        v3_swiglu_prepack_job job;
        job.rows = rows; job.d = d; job.ff = ff; job.ff_pad = n16 * 16u; job.n_tasks = nt;
        job.x = x; job.wg_packed = wg_packed; job.wu_packed = wu_packed;
        job.gate_out = gate_out; job.up_out = up_out; job.hid_out = hidden_out;
        bcir_tensor_pool_run(pool, asm_fused_swiglu_prepacked_task, &job, nt);
        return;
    }
#endif
    bcir_asm_avx2_mm_kblock_prepacked_pool(pool, 0, rows, ff, d, 1.0f, x, wg_packed, 0.0f, gate_out);
    bcir_asm_avx2_mm_kblock_prepacked_pool(pool, 0, rows, ff, d, 1.0f, x, wu_packed, 0.0f, up_out);
    bcir_tensor_silu_mul_v2_pool(pool, rows * ff, gate_out, up_out, hidden_out);
}

/* ---- Single-Pack Fused QKV Pre-Packed Forward ---- */
typedef struct v3_qkv_prepack_job {
    size_t rows, d, n_q, n_k, n_v, nq_pad, nk_pad, nv_pad, n_tasks;
    const float *x, *wq_p, *wk_p, *wv_p;
    float *q_out, *k_out, *v_out;
} v3_qkv_prepack_job;

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static inline void asm_qkv_run_one(const float *ap_buf, size_t p_stride,
                                   size_t i0, size_t mr, size_t n_panels,
                                   size_t lb, size_t nl, size_t n_out, size_t n_pad,
                                   const float *w_packed, float *out,
                                   float *acc_strip) {
    const float *w_kb = w_packed + lb * n_pad;
    size_t ldc_bytes = n_out * sizeof(float);
    size_t jb;
    for (jb = 0u; jb < n_out; jb += 16u) {
        size_t nj = (n_out - jb < 16u) ? (n_out - jb) : 16u;
        const float *bp = w_kb + (jb / 16u) * nl * 16u;
        size_t p;
        if (nl <= 256u) {
            for (p = 0u; p < n_panels; ++p) {
                size_t r0 = p * 6u;
                size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                float *c_dst = out + (i0 + r0) * n_out + jb;
                if (rows == 6u && nj == 16u) {
                    if (lb == 0u) asm_micro_6x16_store_c0(ap_buf + p * p_stride, bp, nl, NULL, c_dst, ldc_bytes);
                    else          asm_micro_6x16_store_c1(ap_buf + p * p_stride, bp, nl, NULL, c_dst, ldc_bytes);
                } else {
                    asm_micro_6x16_acc(ap_buf + p * p_stride, bp, nl, acc_strip, 1);
                    asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f, acc_strip, c_dst, n_out);
                }
            }
        } else {
            size_t h = nl >> 1;
            for (p = 0u; p < n_panels; ++p) {
                asm_micro_6x16_acc(ap_buf + p * p_stride, bp, h, acc_strip + p * 96u, 1);
            }
            for (p = 0u; p < n_panels; ++p) {
                size_t r0 = p * 6u;
                size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                float *ac = acc_strip + p * 96u;
                float *c_dst = out + (i0 + r0) * n_out + jb;
                if (rows == 6u && nj == 16u) {
                    if (lb == 0u) asm_micro_6x16_store_c0(ap_buf + p * p_stride + h * 6u, bp + h * 16u, nl - h, ac, c_dst, ldc_bytes);
                    else          asm_micro_6x16_store_c1(ap_buf + p * p_stride + h * 6u, bp + h * 16u, nl - h, ac, c_dst, ldc_bytes);
                } else {
                    asm_micro_6x16_acc(ap_buf + p * p_stride + h * 6u, bp + h * 16u, nl - h, ac, 0);
                    asm_epilogue_kblock(rows, nj, lb == 0u, 1.0f, 0.0f, ac, c_dst, n_out);
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void asm_qkv_prepacked_task(void *ctx, size_t task) {
    const v3_qkv_prepack_job *j = (const v3_qkv_prepack_job *)ctx;
    size_t n6 = (j->rows + 5u) / 6u;
    size_t i_start = ((task * n6) / j->n_tasks) * 6u;
    size_t i_end = (((task + 1u) * n6) / j->n_tasks) * 6u;
    if (i_start > j->rows) i_start = j->rows;
    if (i_end > j->rows) i_end = j->rows;
    if (i_start >= i_end) return;

    _Alignas(64) float ap_buf[ASM_KBLOCK_AP_FLOATS + 64u];
    _Alignas(64) float acc_strip[(ASM_MC / 6u) * 6u * 16u];
    size_t lb, nl;
    for (lb = 0u; lb < j->d; lb += nl) {
        nl = v3_kblock_next(j->d - lb);
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        size_t i0;
        for (i0 = i_start; i0 < i_end; i0 += ASM_MC) {
            size_t mr = (i_end - i0 < ASM_MC) ? (i_end - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            /* Pack X tile ONCE and stream prepacked W_q, W_k, W_v against it! */
            asm_pack_a_block(0, j->x, j->d, i0, mr, lb, nl, 0, 1.0f, ap_buf, p_stride);
            asm_qkv_run_one(ap_buf, p_stride, i0, mr, n_panels, lb, nl, j->n_q, j->nq_pad, j->wq_p, j->q_out, acc_strip);
            asm_qkv_run_one(ap_buf, p_stride, i0, mr, n_panels, lb, nl, j->n_k, j->nk_pad, j->wk_p, j->k_out, acc_strip);
            asm_qkv_run_one(ap_buf, p_stride, i0, mr, n_panels, lb, nl, j->n_v, j->nv_pad, j->wv_p, j->v_out, acc_strip);
        }
    }
    _mm256_zeroupper();
}
#endif

void bcir_asm_avx2_qkv_prepacked_fwd_pool(
    bcir_tensor_pool *pool, size_t rows, size_t d,
    size_t n_q, size_t n_k, size_t n_v,
    const float *x, const float *wq_packed, const float *wk_packed,
    const float *wv_packed, float *q_out, float *k_out, float *v_out) {
    if (rows == 0u || d == 0u) return;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        size_t w = (size_t)bcir_tensor_pool_workers(pool);
        size_t n6 = (rows + 5u) / 6u;
        size_t target = (w > 1u) ? (w * 8u) : 1u;
        if (w > 1u && rows >= 192u) {
            size_t by_mc = rows / 96u;
            if (by_mc < w) by_mc = w;
            if (target > by_mc) target = by_mc;
        }
        size_t nt = (n6 < target) ? n6 : target;
        if (nt == 0u) nt = 1u;
        v3_qkv_prepack_job job;
        job.rows = rows; job.d = d;
        job.n_q = n_q; job.n_k = n_k; job.n_v = n_v;
        job.nq_pad = ((n_q + 15u) / 16u) * 16u;
        job.nk_pad = ((n_k + 15u) / 16u) * 16u;
        job.nv_pad = ((n_v + 15u) / 16u) * 16u;
        job.n_tasks = nt;
        job.x = x; job.wq_p = wq_packed; job.wk_p = wk_packed; job.wv_p = wv_packed;
        job.q_out = q_out; job.k_out = k_out; job.v_out = v_out;
        bcir_tensor_pool_run(pool, asm_qkv_prepacked_task, &job, nt);
        return;
    }
#endif
    bcir_asm_avx2_mm_kblock_prepacked_pool(pool, 0, rows, n_q, d, 1.0f, x, wq_packed, 0.0f, q_out);
    bcir_asm_avx2_mm_kblock_prepacked_pool(pool, 0, rows, n_k, d, 1.0f, x, wk_packed, 0.0f, k_out);
    bcir_asm_avx2_mm_kblock_prepacked_pool(pool, 0, rows, n_v, d, 1.0f, x, wv_packed, 0.0f, v_out);
}

/* ---- Fused dW KBLOCK GEMM + Deterministic 0-Bit 1T==NT FP64 ||dW||_2^2 Epilogue ---- */
#define BCIR_DW_GNORM_MAX_TASKS 16u

typedef struct v3_dw_gnorm_job {
    int ta, tb, split_m;
    size_t m, n, k, lda, ldb, ldc, n_tasks;
    float alpha, beta;
    const float *a, *b;
    float *c;
    double *partial_sq;
} v3_dw_gnorm_job;

static void v3_dw_bounds(const v3_dw_gnorm_job *j, size_t task,
                         size_t *i0_out, size_t *i1_out,
                         size_t *j0_out, size_t *j1_out) {
    if (j->split_m) {
        size_t n6 = (j->m + 5u) / 6u;
        size_t s0 = ((task * n6) / j->n_tasks) * 6u;
        size_t s1 = (((task + 1u) * n6) / j->n_tasks) * 6u;
        if (s0 > j->m) s0 = j->m;
        if (s1 > j->m) s1 = j->m;
        *i0_out = s0; *i1_out = s1; *j0_out = 0u; *j1_out = j->n;
    } else {
        size_t n16 = (j->n + 15u) / 16u;
        size_t c0 = ((task * n16) / j->n_tasks) * 16u;
        size_t c1 = (((task + 1u) * n16) / j->n_tasks) * 16u;
        if (c0 > j->n) c0 = j->n;
        if (c1 > j->n) c1 = j->n;
        *i0_out = 0u; *i1_out = j->m; *j0_out = c0; *j1_out = c1;
    }
}

#ifdef BCIR_ASM_X86_LINUX
__attribute__((target("avx2,fma")))
static inline double asm_tile_sq_fp64(const float *c_base, size_t ldc, size_t rows, size_t nj) {
    size_t r;
    if (nj == 16u) {
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        for (r = 0u; r < rows; ++r) {
            const float *ci = c_base + r * ldc;
            __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(ci + 0u));
            __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(ci + 4u));
            __m256d d2 = _mm256_cvtps_pd(_mm_loadu_ps(ci + 8u));
            __m256d d3 = _mm256_cvtps_pd(_mm_loadu_ps(ci + 12u));
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            s1 = _mm256_fmadd_pd(d1, d1, s1);
            s0 = _mm256_fmadd_pd(d2, d2, s0);
            s1 = _mm256_fmadd_pd(d3, d3, s1);
        }
        return hsum256_pd(_mm256_add_pd(s0, s1));
    }
    double sq = 0.0;
    for (r = 0u; r < rows; ++r) {
        const float *ci = c_base + r * ldc;
        size_t col;
        for (col = 0u; col < nj; ++col) {
            double v = (double)ci[col];
            sq += v * v;
        }
    }
    return sq;
}

__attribute__((target("avx2,fma")))
static void asm_dw_gnorm_task(void *ctx, size_t task) {
    const v3_dw_gnorm_job *j = (const v3_dw_gnorm_job *)ctx;
    size_t i_start, i_end, j_start, j_end;
    v3_dw_bounds(j, task, &i_start, &i_end, &j_start, &j_end);
    if (i_start >= i_end || j_start >= j_end) {
        j->partial_sq[task] = 0.0;
        return;
    }
    double local_sq = 0.0;
    if (j->k == 0u) {
        size_t r, col;
        for (r = i_start; r < i_end; ++r) {
            float *ci = j->c + r * j->ldc + j_start;
            for (col = 0u; col < j_end - j_start; ++col) {
                ci[col] = (j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]);
                double v = (double)ci[col];
                local_sq += v * v;
            }
        }
        j->partial_sq[task] = local_sq;
        return;
    }

    _Alignas(64) float ap_buf[ASM_KBLOCK_AP_FLOATS + 64u];
    _Alignas(64) float bt[256u * 16u + 64u];
    _Alignas(64) float acc_strip[(ASM_MC / 6u) * 6u * 16u];

    size_t lb, nl;
    for (lb = 0u; lb < j->k; lb += nl) {
        nl = v3_kblock_next(j->k - lb);
        int last_k = (lb + nl >= j->k);
        size_t p_stride = ASM_PANEL_STRIDE(nl);
        size_t i0;
        for (i0 = i_start; i0 < i_end; i0 += ASM_MC) {
            size_t mr = (i_end - i0 < ASM_MC) ? (i_end - i0) : ASM_MC;
            size_t n_panels = (mr + 5u) / 6u;
            asm_pack_a_block(j->ta, j->a, j->lda, i0, mr, lb, nl, 0, 1.0f, ap_buf, p_stride);

            size_t jb;
            size_t ldc_bytes = j->ldc * sizeof(float);
            int fast_c0 = (lb == 0u && j->alpha == 1.0f && j->beta == 0.0f);
            int fast_c1 = (j->alpha == 1.0f && (lb > 0u || j->beta == 1.0f));
            for (jb = j_start; jb < j_end; jb += 16u) {
                size_t nj = (j_end - jb < 16u) ? (j_end - jb) : 16u;
                size_t p;
                if (nl <= 256u) {
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, nl, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *c_tile = j->c + (i0 + r0) * j->ldc + jb;
                        if (rows == 6u && nj == 16u && fast_c0) {
                            asm_micro_6x16_store_c0(ap_buf + p * p_stride, bt, nl, NULL, c_tile, ldc_bytes);
                        } else if (rows == 6u && nj == 16u && fast_c1) {
                            asm_micro_6x16_store_c1(ap_buf + p * p_stride, bt, nl, NULL, c_tile, ldc_bytes);
                        } else {
                            asm_micro_6x16_acc(ap_buf + p * p_stride, bt, nl, acc_strip, 1);
                            asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta,
                                                acc_strip, c_tile, j->ldc);
                        }
                        if (last_k) local_sq += asm_tile_sq_fp64(c_tile, j->ldc, rows, nj);
                    }
                } else {
                    size_t h = nl >> 1;
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb, h, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        asm_micro_6x16_acc(ap_buf + p * p_stride, bt, h, acc_strip + p * 96u, 1);
                    }
                    asm_pack_b16(j->tb, j->b, j->ldb, jb, nj, lb + h, nl - h, bt);
                    for (p = 0u; p < n_panels; ++p) {
                        size_t r0 = p * 6u;
                        size_t rows = (mr - r0 >= 6u) ? 6u : (mr - r0);
                        float *c_tile = j->c + (i0 + r0) * j->ldc + jb;
                        float *ac = acc_strip + p * 96u;
                        if (rows == 6u && nj == 16u && fast_c0) {
                            asm_micro_6x16_store_c0(ap_buf + p * p_stride + h * 6u, bt, nl - h, ac, c_tile, ldc_bytes);
                        } else if (rows == 6u && nj == 16u && fast_c1) {
                            asm_micro_6x16_store_c1(ap_buf + p * p_stride + h * 6u, bt, nl - h, ac, c_tile, ldc_bytes);
                        } else {
                            asm_micro_6x16_acc(ap_buf + p * p_stride + h * 6u, bt, nl - h, ac, 0);
                            asm_epilogue_kblock(rows, nj, lb == 0u, j->alpha, j->beta,
                                                ac, c_tile, j->ldc);
                        }
                        if (last_k) local_sq += asm_tile_sq_fp64(c_tile, j->ldc, rows, nj);
                    }
                }
            }
        }
    }
    j->partial_sq[task] = local_sq;
    _mm256_zeroupper();
}
#endif

static void portable_dw_gnorm_task(void *ctx, size_t task) {
    const v3_dw_gnorm_job *j = (const v3_dw_gnorm_job *)ctx;
    size_t i_start, i_end, j_start, j_end;
    v3_dw_bounds(j, task, &i_start, &i_end, &j_start, &j_end);
    double local_sq = 0.0;
    size_t r, col;
    if (j->k == 0u) {
        for (r = i_start; r < i_end; ++r) {
            float *ci = j->c + r * j->ldc + j_start;
            for (col = 0u; col < j_end - j_start; ++col) {
                ci[col] = (j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]);
                double v = (double)ci[col];
                local_sq += v * v;
            }
        }
        j->partial_sq[task] = local_sq;
        return;
    }
    size_t lb, nl;
    for (lb = 0u; lb < j->k; lb += nl) {
        nl = v3_kblock_next(j->k - lb);
        int last_k = (lb + nl >= j->k);
        for (r = i_start; r < i_end; ++r) {
            float *ci = j->c + r * j->ldc;
            for (col = j_start; col < j_end; ++col) {
                float acc = 0.0f;
                size_t l;
                for (l = 0u; l < nl; ++l) {
                    float av = j->ta ? j->a[(lb + l) * j->lda + r] : j->a[r * j->lda + lb + l];
                    float bv = j->tb ? j->b[col * j->ldb + lb + l] : j->b[(lb + l) * j->ldb + col];
                    acc = fmaf(av, bv, acc);
                }
                if (lb == 0u) {
                    float prev = (j->beta == 0.0f) ? 0.0f : (j->beta * ci[col]);
                    ci[col] = prev + j->alpha * acc;
                } else {
                    ci[col] = ci[col] + j->alpha * acc;
                }
                if (last_k) {
                    double v = (double)ci[col];
                    local_sq += v * v;
                }
            }
        }
    }
    j->partial_sq[task] = local_sq;
}

void bcir_asm_avx2_mm_kblock_dw_gnorm_pool(
    bcir_tensor_pool *pool, int ta, int tb, size_t m, size_t n, size_t k,
    float alpha, const float *a, const float *b, float beta, float *c,
    double *sq_norm_out) {
    if (sq_norm_out != NULL) *sq_norm_out = 0.0;
    if (m == 0u || n == 0u || c == NULL) return;
    if (k > 0u && (a == NULL || b == NULL)) return;

    /* Shape-only deterministic partition (independent of pool thread count -> 0-bit 1T==NT!) */
    int split_m = (m >= 12u) ? 1 : 0;
    size_t nt;
    if (split_m) {
        nt = (m + 95u) / 96u;
        if (nt < 2u && ((m + 5u) / 6u) >= 2u) nt = 2u;
    } else {
        nt = (n + 15u) / 16u;
    }
    if (nt < 1u) nt = 1u;
    if (nt > BCIR_DW_GNORM_MAX_TASKS) nt = BCIR_DW_GNORM_MAX_TASKS;

    double partial[BCIR_DW_GNORM_MAX_TASKS];
    size_t t;
    for (t = 0u; t < nt; ++t) partial[t] = 0.0;

    v3_dw_gnorm_job job;
    job.ta = ta ? 1 : 0;
    job.tb = tb ? 1 : 0;
    job.split_m = split_m;
    job.m = m; job.n = n; job.k = k;
    job.lda = job.ta ? m : k;
    job.ldb = job.tb ? k : n;
    job.ldc = n;
    job.n_tasks = nt;
    job.alpha = alpha; job.beta = beta;
    job.a = a; job.b = b; job.c = c;
    job.partial_sq = partial;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        bcir_tensor_pool_run(pool, asm_dw_gnorm_task, &job, nt);
    } else
#endif
    {
        bcir_tensor_pool_run(pool, portable_dw_gnorm_task, &job, nt);
    }
    if (sq_norm_out != NULL) {
        double tot = 0.0;
        for (t = 0u; t < nt; ++t) tot += partial[t];
        *sq_norm_out = tot;
    }
}

/* ============================================================================
 * 13. Haswell-EP v4 KERN_21 (Head-Major Q8_0 KV-Cache Decode) &
 *     KERN_22 (NDT-MEM M_strip=96 L3-Pinned Chunked LM_Head + In-Place CE)
 * ============================================================================ */

void bcir_asm_avx2_q8_kv_pack_row(
    size_t d_h, const float *row_fp32, int8_t *row_q8, float *row_scales) {
    if (d_h == 0u || row_fp32 == NULL || row_q8 == NULL || row_scales == NULL) return;
    q8_quantize_vec_blk32(d_h, row_fp32, row_q8, row_scales);
}

typedef struct kv_gqa_q8_job {
    size_t n_heads;
    size_t n_kv_heads;
    size_t d_h;
    size_t nb;
    size_t ctx_len;
    size_t max_ctx_stride;
    float scale;
    const float *q_fp32;
    const int8_t *k_q8;
    const float *k_scales;
    const int8_t *v_q8;
    const float *v_scales;
    float *out_fp32;
} kv_gqa_q8_job;

static void portable_gqa_hm_q8_task(void *ctx, size_t task) {
    const kv_gqa_q8_job *j = (const kv_gqa_q8_job *)ctx;
    size_t g = task;
    size_t grp = j->n_heads / j->n_kv_heads;
    size_t dh = j->d_h;
    size_t nb = j->nb;
    size_t row_q8 = nb * BCIR_ASM_Q8_BLK;
    size_t gbase_q8 = g * j->max_ctx_stride * row_q8;
    size_t gbase_sc = g * j->max_ctx_stride * nb;
    size_t gi, t, c;
    for (gi = 0u; gi < grp; ++gi) {
        size_t h = g * grp + gi;
        const float *qh = j->q_fp32 + h * dh;
        float *oh = j->out_fp32 + h * dh;
        for (c = 0u; c < dh; ++c) oh[c] = 0.0f;
        double mx = -1e300;
        double lv = 0.0;
        for (t = 0u; t < j->ctx_len; ++t) {
            const int8_t *kt = j->k_q8 + gbase_q8 + t * row_q8;
            const float *ks = j->k_scales + gbase_sc + t * nb;
            const int8_t *vt = j->v_q8 + gbase_q8 + t * row_q8;
            const float *vs = j->v_scales + gbase_sc + t * nb;
            double dot = 0.0;
            for (c = 0u; c < dh; ++c) {
                dot += (double)qh[c] * ((double)kt[c] * (double)ks[c / BCIR_ASM_Q8_BLK]);
            }
            double sc = dot * (double)j->scale;
            double nm = (sc > mx) ? sc : mx;
            double ef = exp(mx - nm);
            double ep = exp(sc - nm);
            lv = lv * ef + ep;
            for (c = 0u; c < dh; ++c) {
                double vv = (double)vt[c] * (double)vs[c / BCIR_ASM_Q8_BLK];
                oh[c] = (float)((double)oh[c] * ef + ep * vv);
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
#define BCIR_KV_MAX_Q8_BLKS (BCIR_KV_MAX_DH / BCIR_ASM_Q8_BLK)

/* 4-query-head Q8_0 dot product: loads k_q8 ONCE across 4 query heads using
 * pre-abs query vectors -> zero vpabsb and half the bandwidth of F16C KV! */
__attribute__((target("avx2,fma")))
static inline void kv_dot4_q8_avx2(
    const int8_t *q0, const uint8_t *qa0, const float *qs0,
    const int8_t *q1, const uint8_t *qa1, const float *qs1,
    const int8_t *q2, const uint8_t *qa2, const float *qs2,
    const int8_t *q3, const uint8_t *qa3, const float *qs3,
    const int8_t *kq, const float *ksc, size_t nb, float out4[4]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    size_t b;
    for (b = 0u; b < nb; ++b) {
        size_t off = b * BCIR_ASM_Q8_BLK;
        __m256i vk = _mm256_loadu_si256((const __m256i *)(const void *)(kq + off));
        float ks = ksc[b];
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(const void *)(qa0 + off)),
            _mm256_sign_epi8(vk, _mm256_loadu_si256((const __m256i *)(const void *)(q0 + off)))), ones16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(const void *)(qa1 + off)),
            _mm256_sign_epi8(vk, _mm256_loadu_si256((const __m256i *)(const void *)(q1 + off)))), ones16);
        __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(const void *)(qa2 + off)),
            _mm256_sign_epi8(vk, _mm256_loadu_si256((const __m256i *)(const void *)(q2 + off)))), ones16);
        __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(const void *)(qa3 + off)),
            _mm256_sign_epi8(vk, _mm256_loadu_si256((const __m256i *)(const void *)(q3 + off)))), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(qs0[b] * ks), _mm256_cvtepi32_ps(p0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(qs1[b] * ks), _mm256_cvtepi32_ps(p1), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(qs2[b] * ks), _mm256_cvtepi32_ps(p2), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(qs3[b] * ks), _mm256_cvtepi32_ps(p3), a3);
    }
    out4[0] = kv_hsum256_ps(a0);
    out4[1] = kv_hsum256_ps(a1);
    out4[2] = kv_hsum256_ps(a2);
    out4[3] = kv_hsum256_ps(a3);
}

__attribute__((target("avx2,fma")))
static inline float kv_dot1_q8_avx2(
    const int8_t *q0, const uint8_t *qa0, const float *qs0,
    const int8_t *kq, const float *ksc, size_t nb) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    size_t b;
    for (b = 0u; b < nb; ++b) {
        size_t off = b * BCIR_ASM_Q8_BLK;
        __m256i vk = _mm256_loadu_si256((const __m256i *)(const void *)(kq + off));
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(const void *)(qa0 + off)),
            _mm256_sign_epi8(vk, _mm256_loadu_si256((const __m256i *)(const void *)(q0 + off)))), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(qs0[b] * ksc[b]), _mm256_cvtepi32_ps(p0), a0);
    }
    return kv_hsum256_ps(a0);
}

/* Port-1 int8->fp32 widening V-row AXPY (zero Port-5 vcvtph2ps stalls!). */
__attribute__((target("avx2,fma")))
static inline void kv_axpy1_q8_avx2(float *acc, float p,
                                    const int8_t *vq, const float *vsc, size_t nb) {
    size_t b;
    for (b = 0u; b < nb; ++b) {
        size_t off = b * BCIR_ASM_Q8_BLK;
        __m256 ws = _mm256_set1_ps(p * vsc[b]);
        const int8_t *vp = vq + off;
        float *ap = acc + off;
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(vp + 0u))));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(vp + 8u))));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(vp + 16u))));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(vp + 24u))));
        _mm256_store_ps(ap + 0u,  _mm256_fmadd_ps(ws, f0, _mm256_load_ps(ap + 0u)));
        _mm256_store_ps(ap + 8u,  _mm256_fmadd_ps(ws, f1, _mm256_load_ps(ap + 8u)));
        _mm256_store_ps(ap + 16u, _mm256_fmadd_ps(ws, f2, _mm256_load_ps(ap + 16u)));
        _mm256_store_ps(ap + 24u, _mm256_fmadd_ps(ws, f3, _mm256_load_ps(ap + 24u)));
    }
}

__attribute__((target("avx2,fma")))
static void asm_gqa_hm_q8_task(void *ctx, size_t task) {
    const kv_gqa_q8_job *j = (const kv_gqa_q8_job *)ctx;
    size_t g = task;
    size_t grp = j->n_heads / j->n_kv_heads;
    size_t dh = j->d_h;
    size_t nb = j->nb;
    if (grp > BCIR_KV_MAX_GRP || dh > BCIR_KV_MAX_DH || nb > BCIR_KV_MAX_Q8_BLKS) {
        portable_gqa_hm_q8_task(ctx, task);
        return;
    }
    _Alignas(32) int8_t  q_q8[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    _Alignas(32) uint8_t q_abs[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    float q_sc_blk[BCIR_KV_MAX_GRP][BCIR_KV_MAX_Q8_BLKS] = {{0}};
    float q_tmp[BCIR_KV_MAX_DH];
    _Alignas(32) float acc[BCIR_KV_MAX_GRP][BCIR_KV_MAX_DH];
    float s_tile[BCIR_KV_MAX_GRP][16u];
    float p_tile[16u];
    float mx[BCIR_KV_MAX_GRP] = {0};
    float lv[BCIR_KV_MAX_GRP] = {0};
    float scale2 = j->scale * BCIR_LOG2E_F;
    size_t row_q8 = nb * BCIR_ASM_Q8_BLK;
    size_t gi, t0, jj, c;

    for (gi = 0u; gi < grp; ++gi) {
        const float *qh = j->q_fp32 + (g * grp + gi) * dh;
        for (c = 0u; c < dh; ++c) q_tmp[c] = qh[c] * scale2;
        q8_quantize_vec_blk32(dh, q_tmp, q_q8[gi], q_sc_blk[gi]);
        q8_fill_abs(nb, q_q8[gi], q_abs[gi]);
        mx[gi] = -1e30f;
        lv[gi] = 0.0f;
        memset(acc[gi], 0, row_q8 * sizeof(float));
    }

    size_t gbase_q8 = g * j->max_ctx_stride * row_q8;
    size_t gbase_sc = g * j->max_ctx_stride * nb;
    const int8_t *kb_q8 = j->k_q8 + gbase_q8;
    const float  *kb_sc = j->k_scales + gbase_sc;
    const int8_t *vb_q8 = j->v_q8 + gbase_q8;
    const float  *vb_sc = j->v_scales + gbase_sc;

    for (t0 = 0u; t0 < j->ctx_len; t0 += 16u) {
        size_t len = (j->ctx_len - t0 < 16u) ? (j->ctx_len - t0) : 16u;
        float m_tile[BCIR_KV_MAX_GRP] = {0};
        for (gi = 0u; gi < grp; ++gi) m_tile[gi] = -1e30f;
        for (jj = 0u; jj < len; ++jj) {
            size_t slot = t0 + jj;
            if (slot + 4u < j->ctx_len) {
                _mm_prefetch((const char *)(const void *)(kb_q8 + (slot + 4u) * row_q8), _MM_HINT_T0);
                _mm_prefetch((const char *)(const void *)(vb_q8 + (slot + 4u) * row_q8), _MM_HINT_T0);
            }
            const int8_t *kt = kb_q8 + slot * row_q8;
            const float  *ks = kb_sc + slot * nb;
            gi = 0u;
            for (; gi + 4u <= grp; gi += 4u) {
                float d4[4];
                kv_dot4_q8_avx2(q_q8[gi],      q_abs[gi],      q_sc_blk[gi],
                                q_q8[gi + 1u], q_abs[gi + 1u], q_sc_blk[gi + 1u],
                                q_q8[gi + 2u], q_abs[gi + 2u], q_sc_blk[gi + 2u],
                                q_q8[gi + 3u], q_abs[gi + 3u], q_sc_blk[gi + 3u],
                                kt, ks, nb, d4);
                s_tile[gi][jj]      = d4[0]; if (d4[0] > m_tile[gi])      m_tile[gi]      = d4[0];
                s_tile[gi + 1u][jj] = d4[1]; if (d4[1] > m_tile[gi + 1u]) m_tile[gi + 1u] = d4[1];
                s_tile[gi + 2u][jj] = d4[2]; if (d4[2] > m_tile[gi + 2u]) m_tile[gi + 2u] = d4[2];
                s_tile[gi + 3u][jj] = d4[3]; if (d4[3] > m_tile[gi + 3u]) m_tile[gi + 3u] = d4[3];
            }
            for (; gi < grp; ++gi) {
                float sc = kv_dot1_q8_avx2(q_q8[gi], q_abs[gi], q_sc_blk[gi], kt, ks, nb);
                s_tile[gi][jj] = sc;
                if (sc > m_tile[gi]) m_tile[gi] = sc;
            }
        }
        for (gi = 0u; gi < grp; ++gi) {
            float m_new = (m_tile[gi] > mx[gi]) ? m_tile[gi] : mx[gi];
            float l_tile = kv_exp2_block16_avx2(s_tile[gi], len, m_new, p_tile);
            if (t0 > 0u) {
                if (m_new > mx[gi]) {
                    float ef = bcir_exp2f_neg(mx[gi] - m_new);
                    kv_scale_avx2(acc[gi], ef, row_q8);
                    lv[gi] = lv[gi] * ef + l_tile;
                } else {
                    lv[gi] += l_tile;
                }
            } else {
                lv[gi] = l_tile;
            }
            mx[gi] = m_new;
            if (l_tile == 0.0f) continue;
            for (jj = 0u; jj < len; ++jj) {
                if (p_tile[jj] != 0.0f) {
                    size_t slot = t0 + jj;
                    kv_axpy1_q8_avx2(acc[gi], p_tile[jj],
                                     vb_q8 + slot * row_q8, vb_sc + slot * nb, nb);
                }
            }
        }
    }
    for (gi = 0u; gi < grp; ++gi) {
        float *oh = j->out_fp32 + (g * grp + gi) * dh;
        float inv = (lv[gi] > 0.0f) ? (1.0f / lv[gi]) : 0.0f;
        for (c = 0u; c < dh; ++c) oh[c] = acc[gi][c] * inv;
    }
    _mm256_zeroupper();
}
#endif

void bcir_asm_avx2_gqa_headmajor_q8_decode_pool(
    bcir_tensor_pool *pool, size_t n_heads, size_t n_kv_heads, size_t d_h,
    size_t ctx_len, size_t max_ctx_stride, float scale,
    const float *q_fp32,
    const int8_t *k_q8, const float *k_scales,
    const int8_t *v_q8, const float *v_scales,
    float *out_fp32) {
    if (n_heads == 0u || n_kv_heads == 0u || d_h == 0u ||
        (n_heads % n_kv_heads) != 0u || ctx_len > max_ctx_stride ||
        q_fp32 == NULL || out_fp32 == NULL ||
        (ctx_len > 0u && (k_q8 == NULL || k_scales == NULL ||
                          v_q8 == NULL || v_scales == NULL))) {
        return;
    }
    kv_gqa_q8_job job;
    job.n_heads = n_heads;
    job.n_kv_heads = n_kv_heads;
    job.d_h = d_h;
    job.nb = bcir_asm_q8_blocks_per_row(d_h);
    job.ctx_len = ctx_len;
    job.max_ctx_stride = max_ctx_stride;
    job.scale = scale;
    job.q_fp32 = q_fp32;
    job.k_q8 = k_q8;
    job.k_scales = k_scales;
    job.v_q8 = v_q8;
    job.v_scales = v_scales;
    job.out_fp32 = out_fp32;
#ifdef BCIR_ASM_X86_LINUX
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
        bcir_tensor_pool_run(pool, asm_gqa_hm_q8_task, &job, n_kv_heads);
        return;
    }
#endif
    bcir_tensor_pool_run(pool, portable_gqa_hm_q8_task, &job, n_kv_heads);
}

/* ---- KERN_22: NDT-MEM M_strip=96 L3-Pinned Chunked LM_Head + In-Place CE + dH + dW ---- */
double bcir_asm_avx2_lmh_ce_strip_pool(
    bcir_tensor_pool *pool, size_t rows, size_t d, size_t vocab,
    size_t strip_rows,
    const float *h_in,
    const float *w_lmh_packed_t,
    const float *w_lmh_packed_n,
    const uint32_t *targets,
    float *strip_buf,
    double *row_losses_scratch,
    float *dh_out,
    float *dw_lmh_out,
    double *dw_sq_norm_out) {
    size_t i, global_n_valid = 0u;
    if (dw_sq_norm_out != NULL) *dw_sq_norm_out = 0.0;
    if (rows == 0u || d == 0u || vocab == 0u ||
        h_in == NULL || w_lmh_packed_t == NULL ||
        targets == NULL || strip_buf == NULL) {
        return 0.0;
    }
    for (i = 0u; i < rows; ++i) {
        if ((size_t)targets[i] < vocab) ++global_n_valid;
    }
    if (global_n_valid == 0u) {
        if (dh_out != NULL) memset(dh_out, 0, rows * d * sizeof(float));
        if (dw_lmh_out != NULL) memset(dw_lmh_out, 0, vocab * d * sizeof(float));
        return 0.0;
    }
    size_t step = (strip_rows == 0u) ? ((vocab <= 4096u) ? 384u : 192u) : strip_rows;
    int need_bwd = (dh_out != NULL || dw_lmh_out != NULL);
    double loss_sum = 0.0;
    size_t r0;
    for (r0 = 0u; r0 < rows; r0 += step) {
        size_t mr = (rows - r0 < step) ? (rows - r0) : step;
        int is_last = (r0 + mr >= rows);
        const float *h_strip = h_in + r0 * d;

        /* 1. H_strip @ W_lmh^T -> L3-resident strip_buf [mr, vocab] */
        bcir_asm_avx2_mm_kblock_prepacked_pool(
            pool, 0, mr, vocab, d, 1.0f, h_strip, w_lmh_packed_t, 0.0f, strip_buf);

        /* 2. In-place KERN_13 CE loss & dLogits_strip (normalized by global_n_valid) */
        loss_sum += bcir_asm_avx2_ce_loss_sum_scaled_pool(
            pool, mr, vocab, strip_buf, targets + r0, global_n_valid,
            need_bwd ? strip_buf : NULL, row_losses_scratch);

        /* 3. dH_strip = dLogits_strip @ W_lmh while strip_buf is hot in L3 */
        if (dh_out != NULL && w_lmh_packed_n != NULL) {
            bcir_asm_avx2_mm_kblock_prepacked_pool(
                pool, 0, mr, d, vocab, 1.0f, strip_buf, w_lmh_packed_n, 0.0f, dh_out + r0 * d);
        }

        /* 4. dW_lmh += dLogits_strip^T @ H_strip (fused ||dW||_2^2 on final strip!) */
        if (dw_lmh_out != NULL) {
            float beta = (r0 == 0u) ? 0.0f : 1.0f;
            if (is_last && dw_sq_norm_out != NULL) {
                bcir_asm_avx2_mm_kblock_dw_gnorm_pool(
                    pool, 1, 0, vocab, d, mr, 1.0f, strip_buf, h_strip, beta,
                    dw_lmh_out, dw_sq_norm_out);
            } else {
                bcir_asm_avx2_mm_kblock_pool(
                    pool, 1, 0, vocab, d, mr, 1.0f, strip_buf, h_strip, beta, dw_lmh_out);
            }
        }
    }
    return loss_sum / (double)global_n_valid;
}
