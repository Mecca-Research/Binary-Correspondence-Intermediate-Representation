/* Exact fused 2 x 128 Q15 integer scan. The host supplies the admitted
 * row numbers and lossless key/value IDs for those rows only. No heap,
 * floating point, catalog pointers, or authorization decisions here. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(INTEL_SCALAR_ONLY)
#define X86_VARIANTS 1
#include <cpuid.h>
#include <immintrin.h>
/* Only apply an explicitly calibrated build variant to the two 256-bit
 * distance loops. The original compiler choice remains the default. */
#ifdef BCIR_Q15_UNROLL
#define BCIR_Q15_PRAGMA(x) _Pragma(#x)
#ifdef __clang__
#define BCIR_Q15_LOOP(x) BCIR_Q15_PRAGMA(clang loop unroll_count(x))
#else
#define BCIR_Q15_LOOP(x) BCIR_Q15_PRAGMA(GCC unroll x)
#endif
#endif
#endif

enum { D = 128, K = 3, BATCH = 8 };
typedef struct {
    uint64_t cost[K];
    uint32_t row[K], selected, conflict;
} hit;
typedef uint64_t (*distance)(const unsigned char *, const unsigned char *);

static uint64_t scalar(const unsigned char *x, const unsigned char *q) {
    uint64_t total = 0;
    for (unsigned j = 0; j < D; ++j) {
        int16_t a, b;
        memcpy(&a, x + 2*j, 2);
        memcpy(&b, q + 2*j, 2);
        int64_t delta = (int64_t)a - b;
        total += (uint64_t)(delta * delta);
    }
    return total;
}

#ifdef X86_VARIANTS
/* A square can exceed INT32_MAX. Widen unsigned products before adding,
 * or explicitly count lane wraps. Maximum combined sum < 2^40. */
__attribute__((target("avx2")))
static inline __attribute__((always_inline)) uint64_t avx2(const unsigned char *x, const unsigned char *q) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i mask = _mm256_set1_epi64x(0xffffffffLL);
#ifdef BCIR_Q15_UNROLL
    BCIR_Q15_LOOP(BCIR_Q15_UNROLL)
#endif
    for (unsigned j = 0; j < 2*D; j += 16) {
        __m256i a = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(x+j)));
        __m256i b = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(q+j)));
        __m256i d = _mm256_sub_epi32(a,b);
        __m256i p = _mm256_mullo_epi32(d,d);
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(
            _mm256_and_si256(p,mask), _mm256_srli_epi64(p,32)));
    }
    uint64_t lane[4];
    memcpy(lane, &acc, sizeof lane);
    return lane[0]+lane[1]+lane[2]+lane[3];
}

__attribute__((target("avx2,avx512f,avx512vl")))
static inline __attribute__((always_inline)) uint64_t vl(const unsigned char *x, const unsigned char *q) {
    __m256i low = _mm256_setzero_si256(), high = low;
#ifdef BCIR_Q15_UNROLL
    BCIR_Q15_LOOP(BCIR_Q15_UNROLL)
#endif
    for (unsigned j = 0; j < 2*D; j += 16) {
        __m256i a = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(x+j)));
        __m256i b = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(q+j)));
        __m256i d = _mm256_sub_epi32(a,b);
        __m256i sum = _mm256_add_epi32(low, _mm256_mullo_epi32(d,d));
        __mmask8 carry = _mm256_cmp_epu32_mask(sum, low, _MM_CMPINT_LT);
        high = _mm256_mask_add_epi32(high,carry,high,_mm256_set1_epi32(1));
        low = sum;
    }
    uint32_t lo[8], hi[8];
    memcpy(lo,&low,sizeof lo);
    memcpy(hi,&high,sizeof hi);
    uint64_t total = 0;
    for (unsigned j = 0; j < 8; ++j)
        total += ((uint64_t)hi[j]<<32) + lo[j];
    return total;
}

__attribute__((target("avx512f")))
static inline __attribute__((always_inline)) uint64_t zmm(const unsigned char *x, const unsigned char *q) {
    __m512i acc = _mm512_setzero_si512();
    const __m512i mask = _mm512_set1_epi64(0xffffffffLL);
    for (unsigned j = 0; j < 2*D; j += 32) {
        __m512i a = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(x+j)));
        __m512i b = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(q+j)));
        __m512i d = _mm512_sub_epi32(a,b);
        __m512i p = _mm512_mullo_epi32(d,d);
        acc = _mm512_add_epi64(acc,_mm512_add_epi64(
            _mm512_and_si512(p,mask), _mm512_srli_epi64(p,32)));
    }
    return (uint64_t)_mm512_reduce_add_epi64(acc);
}

/* Exact VNNI, including opposite-sign extremes. If subtracting the
 * int16s overflowed, true magnitude = 65536 - abs(wrapped). Thus add
 * (32768 - abs(wrapped)) << 17 to the unsigned squared product.
 * A pair of -32768 lanes yields 0x80000000, which is widened unsigned. */
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline __attribute__((always_inline)) uint64_t vnni(const unsigned char *x, const unsigned char *q) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask = _mm512_set1_epi64(0xffffffffLL);
    __m512i total = zero, fix = zero;
    for (unsigned j = 0; j < 2*D; j += 64) {
        __m512i a = _mm512_loadu_si512(x+j), b = _mm512_loadu_si512(q+j);
        __m512i d = _mm512_sub_epi16(a,b);
        __m512i p = _mm512_dpwssd_epi32(zero,d,d);
        total = _mm512_add_epi64(total, _mm512_add_epi64(
            _mm512_and_si512(p,mask), _mm512_srli_epi64(p,32)));
        __mmask32 overflow = _mm512_movepi16_mask(_mm512_and_si512(
            _mm512_xor_si512(a,b),_mm512_xor_si512(a,d)));
        __m512i corr = _mm512_maskz_sub_epi16(overflow,_mm512_set1_epi16(INT16_MIN),
                                              _mm512_abs_epi16(d));
        fix = _mm512_dpwssd_epi32(fix,corr,_mm512_set1_epi16(1));
    }
    return (uint64_t)_mm512_reduce_add_epi64(total) +
           ((uint64_t)_mm512_reduce_add_epi32(fix) << 17);
}
#endif

/* The compiler's CPU feature checks include OS support for YMM/ZMM.
 * Resolve once when opening the library, outside all measured scans. */
unsigned bcir_intel_caps(void) {
    unsigned flags = 1u;
#ifdef X86_VARIANTS
    unsigned a,b,c,d;
    if (!__get_cpuid(0,&a,&b,&c,&d) || b != 0x756e6547u ||
        d != 0x49656e69u || c != 0x6c65746eu) return flags;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) {
        flags |= 2u;
        if (__builtin_cpu_supports("avx512f")) {
            flags |= 8u;
            if (__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vnni"))
                flags |= 16u;
            if (__builtin_cpu_supports("avx512vl")) flags |= 4u;
        }
    }
#endif
    return flags;
}

#ifdef X86_VARIANTS
__attribute__((always_inline))
#endif
static inline int scan(distance dist, const unsigned char *a, const unsigned char *b,
                size_t total, const uint32_t *ids, const uint32_t *keys,
                const uint32_t *values, size_t n, const unsigned char *queries,
                const uint32_t *targets, size_t count, size_t tile, hit *out) {
    if (!a || !b || !ids || !keys || !values || !queries || !targets || !out ||
        !count || count > BATCH || (tile != 16 && tile != 32) ||
        total > UINT32_MAX || total > SIZE_MAX/(2*D) || n > total) return -1;
    uint32_t prior[BATCH] = {0}, exact[BATCH][K] = {{0}};
    for (size_t t = 0; t < count; ++t) {
        if (!targets[t]) return -1;
        out[t].selected = UINT32_MAX;
        out[t].conflict = 0;
        for (size_t k = 0; k < K; ++k) {
            out[t].row[k] = UINT32_MAX;
            out[t].cost[k] = UINT64_MAX;
        }
    }
    for (size_t base = 0; base < n; base += tile) {
        const size_t end = n-base < tile ? n : base+tile;
        for (size_t i = base; i < end; ++i) {
            const uint32_t row = ids[i];
            if (row >= total || (i && row <= ids[i-1]) || !keys[i] || !values[i]) return -1;
        }
        for (size_t t = 0; t < count; ++t) {
            const unsigned char *q = queries + 4*D*t;
            hit *h = out+t;
            for (size_t i = base; i < end; ++i) {
                const uint32_t row = ids[i], match = keys[i] == targets[t];
                if (match) {
                    if (prior[t] && prior[t] != values[i]) h->conflict = 1;
                    prior[t] = values[i];
                }
                const size_t off = (size_t)row*2*D;
                const uint64_t score = dist(a+off,q)+dist(b+off,q+2*D);
                /* Ascending input IDs make a strict insert stable on ties. */
                if (score >= h->cost[K-1]) continue;
                unsigned j = K-1;
                while (j && score < h->cost[j-1]) {
                    h->cost[j] = h->cost[j-1];
                    h->row[j] = h->row[j-1];
                    exact[t][j] = exact[t][j-1];
                    --j;
                }
                h->row[j] = row;
                h->cost[j] = score;
                exact[t][j] = match;
            }
        }
    }
    for (size_t t = 0; t < count; ++t)
        for (size_t j = 0; j < K; ++j)
            if (exact[t][j]) { out[t].selected = out[t].row[j]; break; }
    return 0;
}

/* Only return entry points whose ISA is available on the host. */
typedef int (*entry)(const unsigned char *, const unsigned char *, size_t,
                     const uint32_t *, const uint32_t *, const uint32_t *, size_t,
                     const unsigned char *, const uint32_t *, size_t, size_t, hit *);
#define ENTRY(name) \
static int run_##name(const unsigned char *a, const unsigned char *b, size_t total, \
    const uint32_t *ids, const uint32_t *keys, const uint32_t *values, size_t n, \
    const unsigned char *queries, const uint32_t *targets, size_t count, size_t tile, hit *out) { \
    return scan(name,a,b,total,ids,keys,values,n,queries,targets,count,tile,out); \
}
ENTRY(scalar)
#ifdef X86_VARIANTS
__attribute__((target("avx2"))) ENTRY(avx2)
__attribute__((target("avx2,avx512f,avx512vl"))) ENTRY(vl)
__attribute__((target("avx512f"))) ENTRY(zmm)
__attribute__((target("avx512f,avx512bw,avx512vnni"))) ENTRY(vnni)
#endif

entry bcir_intel_resolve(unsigned tier) {
    if (!(bcir_intel_caps() & tier)) return NULL;
    switch (tier) {
        case 1: return run_scalar;
#ifdef X86_VARIANTS
        case 2: return run_avx2;
        case 4: return run_vl;
        case 8: return run_zmm;
        case 16: return run_vnni;
#endif
        default: return NULL;
    }
}
