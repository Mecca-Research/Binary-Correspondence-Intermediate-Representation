/* KERN_20-compatible projection. See the Intel driver profile for public
 * references. Keep the reduction order and never assume aligned inputs. */
#include "bcir_intel_projection.h"
#include <stdint.h>
#include <math.h>

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(INTEL_SCALAR_ONLY)
#include <immintrin.h>
#define BCIR_PROJECT_SIMD 1
#endif

unsigned bcir_projection_tiers(void) {
    unsigned bits = 1;
#ifdef BCIR_PROJECT_SIMD
    if (__builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2")) {
        bits |= 2;
        if (__builtin_cpu_supports("avx512f")) bits |= 12;
    }
#endif
    return bits;
}

static void reference(size_t m, size_t k, size_t n, size_t first,
                      const float *x, const float *w, float *out) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = first; j < n; ++j) {
            const float *b = w + (j / 16) * k * 16 + (j % 16);
            float sum = 0.0f;
            for (size_t p = 0; p < k; ++p)
                sum = fmaf(x[i*k+p], b[p*16], sum);
            out[i*n+j] = sum;
        }
    }
}

#ifdef BCIR_PROJECT_SIMD
/* Two accumulators per row. AVX2 consumes the two halves of one
 * strip, AVX-512 consumes adjacent strips in parallel. No intermediate
 * activation packing, horizontal sums or partial stores. Fixed register
 * counts matter here. Keep the K unroll a build-time experiment. */
#ifndef BCIR_PROJECT_UNROLL
#define BCIR_PROJECT_UNROLL 1
#endif
#define BCIR_PRAGMA_INNER(x) _Pragma(#x)
#if defined(__clang__)
#define BCIR_UNROLL(x) BCIR_PRAGMA_INNER(clang loop unroll_count(x))
#else
#define BCIR_UNROLL(x) BCIR_PRAGMA_INNER(GCC unroll x)
#endif

#define BLOCK(NAME, ISA, LANES, MR, V, LOAD, STORE, FMA, SPLAT, HIGH) \
__attribute__((target(ISA))) \
static void NAME(size_t m, size_t k, size_t n, const float *x, \
                 const float *w, float *out) { \
    size_t i = 0; \
    /* A partial final block repeats rows within this worker only. */ \
    while (m >= MR) { \
        if (m-i < MR) i = m-MR; \
        size_t j = 0; \
        for (; n >= 2*LANES && n-j >= 16; j += 2*LANES) { \
            /* Revisit one strip for widths such as FF=688. */ \
            if (n-j < 2*LANES) j -= 16; \
            V lo[MR], hi[MR]; \
            BCIR_UNROLL(MR) \
            for (unsigned r = 0; r < MR; ++r) { \
                lo[r] = SPLAT(0.0f); hi[r] = SPLAT(0.0f); \
            } \
            const float *b = w + j*k; \
            BCIR_UNROLL(BCIR_PROJECT_UNROLL) \
            for (size_t p = 0; p < k; ++p) { \
                V b0 = LOAD(b + 16*p); \
                V b1 = LOAD(b + 16*p + (HIGH)); \
                BCIR_UNROLL(MR) \
                for (unsigned r = 0; r < MR; ++r) { \
                    V a = SPLAT(x[(i+r)*k+p]); \
                    lo[r] = FMA(a, b0, lo[r]); \
                    hi[r] = FMA(a, b1, hi[r]); \
                } \
            } \
            BCIR_UNROLL(MR) \
            for (unsigned r = 0; r < MR; ++r) { \
                STORE(out+(i+r)*n+j, lo[r]); \
                STORE(out+(i+r)*n+j+LANES, hi[r]); \
            } \
        } \
        if (j != n) reference(MR,k,n,j,x+i*k,w,out+i*n); \
        i += MR; \
        if (i == m) return; \
    } \
    reference(m,k,n,0,x,w,out); \
}

BLOCK(ymm6, "avx2,fma", 8, 6, __m256, _mm256_loadu_ps, _mm256_storeu_ps,
      _mm256_fmadd_ps, _mm256_set1_ps, 8)
BLOCK(zmm8, "avx512f,fma", 16, 8, __m512, _mm512_loadu_ps, _mm512_storeu_ps,
      _mm512_fmadd_ps, _mm512_set1_ps, 16*k)
BLOCK(zmm12, "avx512f,fma", 16, 12, __m512, _mm512_loadu_ps, _mm512_storeu_ps,
      _mm512_fmadd_ps, _mm512_set1_ps, 16*k)
#endif

int bcir_project(unsigned tier, size_t m, size_t k, size_t n,
                 const float *x, size_t nx, const float *w, size_t nw,
                 float *out, size_t no) {
    size_t limit = SIZE_MAX / sizeof(float);
    if (!x || !w || !out || tier > 3 || !(bcir_projection_tiers() & (1u << tier))
        || m == 0 || n == 0 || k == 0 || k > 448 || n > limit
        || m > limit/k || m > limit/n || (n+15)/16 > limit/(k*16)
        || nx < m*k || nw < ((n+15)/16)*16*k || no < m*n)
        return -1;
#ifdef BCIR_PROJECT_SIMD
    if (tier == 1) ymm6(m,k,n,x,w,out);
    else if (tier == 2) zmm8(m,k,n,x,w,out);
    else if (tier == 3) zmm12(m,k,n,x,w,out);
    else
#endif
        reference(m,k,n,0,x,w,out);
    return 0;
}

/* At the second token v=z0. Along the shared-input subspace z1=z0 the
 * exterior product and contraction are identically zero. Eliminate only
 * that output's derivative, BEFORE the reverse prefix scan. This preserves
 * later suffix contributions to both tokens and avoids +/-1e6 terms in
 * projection, normalization and embedding reductions. */
int bcir_tied_wedge(size_t batch, size_t time, size_t rank,
                    const uint32_t *ids, size_t nids,
                    const float *z, size_t nz, float *dp, size_t np,
                    float *dc, size_t nc) {
    size_t limit = SIZE_MAX / sizeof(float);
    if (!ids || !z || !dp || !dc || !batch || !time ||
        rank < 2 || rank > 64 || batch > limit/time) return -1;
    size_t rows = batch*time;
    size_t pairs = rank*(rank-1)/2;
    if (nids < rows || rows > SIZE_MAX/sizeof(uint32_t) ||
        rows > limit/rank || rows > limit/pairs ||
        nz < rows*rank || np < rows*pairs || nc < rows*rank) return -1;
    if (time == 1) return 0;
    /* Validate the whole batch first. Never partly rewrite invalid input. */
    for (size_t r = 0; r < rows; r += time) {
        if (ids[r] != ids[r+1]) continue;
        for (size_t i = 0; i < rank; ++i) {
            float a = z[r*rank+i];
            if (!isfinite(a) || a != z[(r+1)*rank+i]) return -1;
        }
    }
    for (size_t r = 0; r < rows; r += time) {
        if (ids[r] != ids[r+1]) continue;
        for (size_t i = 0; i < pairs; ++i) dp[(r+1)*pairs+i] = 0.0f;
        for (size_t i = 0; i < rank; ++i) dc[(r+1)*rank+i] = 0.0f;
    }
    return 0;
}
