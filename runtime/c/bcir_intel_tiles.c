/* Opt-in exact blocked projection and transpose-left weight update. */
#include "bcir_intel_tiles.h"
#include "bcir_tensor.h"
#include <math.h>
#include <stdint.h>

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(INTEL_SCALAR_ONLY)
#include <immintrin.h>
#define TILE_SIMD 1
#endif

unsigned bcir_tile_tiers(void) {
    unsigned mask = 1u;
#ifdef TILE_SIMD
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        mask |= 2u;
        if (__builtin_cpu_supports("avx512f")) mask |= 12u;
    }
#endif
    return mask;
}

/* Match v3_kblock_next, including the odd half split. Input panels and
 * the FP32 rounding schedule depend on this exact partition. */
static size_t span(size_t left) {
    const size_t q = BCIR_MM_KBLOCK, u = BCIR_MM_KBLOCK_UNROLL;
    return left >= 2*q ? q : left > q ? ((left/2+u-1)/u)*u : left;
}

static void scalar(size_t m, size_t k, size_t n, size_t row, size_t col,
                   const float *x, const float *w, const float *c, float *y) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            const float *b = w + (j/16)*16*k + j%16;
            float v = 0.0f;
            for (size_t p = 0; p < k; ++p)
                v = fmaf(x[i*row+p*col], b[16*p], v);
            y[i*n+j] = (c ? c[i*n+j] : 0.0f) + v;
        }
    }
}

#ifdef TILE_SIMD
/* dX broadcasts from the original rows. For dW the transposed panel
 * is gathered once per row group, then traversed at unit K stride.
 * A partial MR is padded by repeating one valid row in registers only.
 * No overlapping stores: the update may accumulate into its own base. */
#define TILE_PRAGMA1(x) _Pragma(#x)
#if defined(__clang__)
#define TILE_UNROLL(n) TILE_PRAGMA1(clang loop unroll_count(n))
#else
#define TILE_UNROLL(n) TILE_PRAGMA1(GCC unroll n)
#endif
#ifndef BCIR_TILE_UNROLL
#define BCIR_TILE_UNROLL 4
#endif
/* Phase 4, opt-in. The historical path gathers one row at a time.
 * The alternative reads consecutive columns from each source row.
 * Use an odd number of 64-byte lines per destination row, preserving
 * alignment without mapping all rows to a small subset of L1D sets.
 * Full and short blocks use at most MR * (448 + 16) floats. */
#ifndef BCIR_TILE_PANEL
#define BCIR_TILE_PANEL 0
#endif
#if BCIR_TILE_PANEL == 1
#define PANEL_STORAGE(MR) \
    _Alignas(64) float local[MR * (((BCIR_MM_KBLOCK+15)/16 | 1)*16)]
#define PANEL_ROWS(MR) \
        if (col != 1) { \
            size_t pitch = (((k+15)/16) | 1)*16; \
            for (size_t p = 0; p < k; ++p) \
                for (size_t r = 0; r < nr; ++r) \
                    local[r*pitch+p] = x[i+r+p*col]; \
            for (size_t r = 0; r < nr; ++r) a[r] = local+r*pitch; \
        } else { \
            for (size_t r = 0; r < nr; ++r) a[r] = x+(i+r)*row; \
        }
#elif BCIR_TILE_PANEL == 0
#define PANEL_STORAGE(MR) float local[MR * BCIR_MM_KBLOCK]
#define PANEL_ROWS(MR) \
        for (size_t r = 0; r < nr; ++r) { \
            a[r] = x+(i+r)*row; \
            if (col != 1) { \
                for (size_t p = 0; p < k; ++p) local[r*k+p] = a[r][p*col]; \
                a[r] = local+r*k; \
            } \
        }
#else
#error "unknown BCIR_TILE_PANEL"
#endif

#define TILE(NAME, ISA, LANES, MR, V, READ, WRITE, MULADD, ADD, BROADCAST, HIGH) \
__attribute__((target(ISA))) \
static void NAME(size_t m, size_t k, size_t n, size_t row, size_t col, \
                 const float *x, const float *w, const float *c, float *y) { \
    PANEL_STORAGE(MR); \
    for (size_t i = 0; i < m; i += MR) { \
        size_t nr = m-i < MR ? m-i : MR; \
        const float *a[MR]; \
        PANEL_ROWS(MR) \
        for (size_t r = nr; r < MR; ++r) a[r] = a[0]; \
        for (size_t j = 0; j < n; j += 2*LANES) { \
            int both = n-j >= 2*LANES; \
            const float *b = w+j*k; \
            const float *upper = both ? b+(HIGH) : b; \
            V lo[MR], hi[MR]; \
            TILE_UNROLL(MR) \
            for (unsigned r = 0; r < MR; ++r) lo[r] = hi[r] = BROADCAST(0.0f); \
            TILE_UNROLL(BCIR_TILE_UNROLL) \
            for (size_t p = 0; p < k; ++p) { \
                V b0 = READ(b+16*p), b1 = READ(upper+16*p); \
                TILE_UNROLL(MR) \
                for (unsigned r = 0; r < MR; ++r) { \
                    V ar = BROADCAST(a[r][p]); \
                    lo[r] = MULADD(ar, b0, lo[r]); \
                    hi[r] = MULADD(ar, b1, hi[r]); \
                } \
            } \
            for (size_t r = 0; r < nr; ++r) { \
                size_t offset = (i+r)*n+j; \
                V v0 = c ? READ(c+offset) : BROADCAST(0.0f); \
                WRITE(y+offset, ADD(v0,lo[r])); \
                if (both) { \
                    V v1 = c ? READ(c+offset+LANES) : BROADCAST(0.0f); \
                    WRITE(y+offset+LANES, ADD(v1,hi[r])); \
                } \
            } \
        } \
    } \
}
TILE(avx2_rows,"avx2,fma",8,6,__m256,_mm256_loadu_ps,_mm256_storeu_ps,
     _mm256_fmadd_ps,_mm256_add_ps,_mm256_set1_ps,8)
TILE(wide8,"avx512f,fma",16,8,__m512,_mm512_loadu_ps,_mm512_storeu_ps,
     _mm512_fmadd_ps,_mm512_add_ps,_mm512_set1_ps,16*k)
TILE(wide12,"avx512f,fma",16,12,__m512,_mm512_loadu_ps,_mm512_storeu_ps,
     _mm512_fmadd_ps,_mm512_add_ps,_mm512_set1_ps,16*k)
#endif

int bcir_tile_update(unsigned tier, unsigned transposed, size_t m, size_t k,
                     size_t n, size_t ldx, const float *x, size_t nx,
                     const float *packed, size_t nb, const float *base,
                     size_t nc, float *out, size_t no) {
    const size_t limit = SIZE_MAX / sizeof(float);
    size_t height = transposed ? k : m, width = transposed ? m : k;
    if (!x || !packed || !out || !m || !k || !n || transposed > 1 ||
        tier > 3 || !(bcir_tile_tiers() & (1u << tier)) || n > limit ||
        ldx < width || width > limit || height-1 > (limit-width)/ldx ||
        nx < (height-1)*ldx+width || m > limit/n ||
        no < m*n || (base && nc < m*n)) return -1;
    size_t padded = ((n+15)/16)*16;
    if (k > limit/padded || nb < k*padded) return -1;
    size_t row = transposed ? 1 : ldx, col = transposed ? ldx : 1;
    for (size_t p = 0; p < k;) {
        size_t len = span(k-p);
        const float *a = x+p*col, *b = packed+p*padded, *c = p ? out : base;
#ifdef TILE_SIMD
        if (n%16 == 0 && tier == 3) wide12(m,len,n,row,col,a,b,c,out);
        else if (n%16 == 0 && tier == 2) wide8(m,len,n,row,col,a,b,c,out);
        else if (n%16 == 0 && tier == 1) avx2_rows(m,len,n,row,col,a,b,c,out);
        else
#endif
            scalar(m,len,n,row,col,a,b,c,out);
        p += len;
    }
    return 0;
}
