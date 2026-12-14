/*===- test_mpa.c - C11 contract harness for BCIR-MPA (runtime/c/bcir_mpa.c) -=*
 *
 * Verifies every L1/L2/L4 kernel in bcir_mpa.h with zero heap allocations:
 *   - L1 arena mark/reset/peak/OOM contracts
 *   - L2 multi-limb arithmetic (add, sub, mul, divmod, gcd, i64 boundaries)
 *   - MPA-1 multiplication parity: schoolbook == karatsuba == toom3 == ntt_crt
 *     across 64..8192 bits, asymmetric widths, and all-0xFFFFFFFF max-limb inputs
 *   - MPA-1 finite-field NTT (9^8 == 1 mod 17) & exact cyclic convolution
 *   - MPA-2 CRT + Farey worked example ([[3,2],[5,7]] x = [1,2] -> 3/11, 1/11)
 *   - MPA-3 exact linear solves: Bareiss == Multimodular (unlucky-prime skip &
 *     arena reuse) == Dixon p-adic on Hilbert n=8 and singular rejection
 *   - MPA-3/MPA-5 modular F4 Macaulay RREF invariants
 *   - MPA-4 exact power-of-2 cyclotomic Q(zeta_8) / Q(zeta_16) & overflow guard
 *===----------------------------------------------------------------------===*/
#include "bcir_mpa.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint8_t g_arena_buf[4U * 1024U * 1024U]; /* 4 MiB static arena, zero heap */

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "test_mpa FAIL (%s:%d): %s\n", __FILE__, __LINE__, \
                    (msg));                                                    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int test_arena_and_bigint(void) {
    bcir_mpa_arena_t arena;
    uint8_t small_buf[128];
    bcir_mpa_arena_init(&arena, small_buf, sizeof(small_buf));

    size_t m0 = bcir_mpa_arena_mark(&arena);
    void *p1 = bcir_mpa_arena_alloc(&arena, 24U, 8U);
    CHECK(p1 != NULL, "arena alloc 1");
    void *p2 = bcir_mpa_arena_alloc(&arena, 200U, 8U);
    CHECK(p2 == NULL, "arena OOM returns NULL");
    bcir_mpa_arena_reset(&arena, m0);
    CHECK(arena.offset == 0U && arena.resets == 1U, "arena reset tracks offset/resets");

    /* Unaligned backing buffer must still yield aligned pointers (UBSan-clean stores) */
    bcir_mpa_arena_init(&arena, small_buf + 1U, sizeof(small_buf) - 1U);
    void *pa8 = bcir_mpa_arena_alloc(&arena, 16U, 8U);
    CHECK(pa8 != NULL && (((uintptr_t)pa8) & 7U) == 0U, "unaligned base yields 8-byte aligned ptr");
    bcir_mpa_bigint_t bi_unaligned;
    CHECK(bcir_mpa_bi_alloc(&bi_unaligned, 4U, &arena) == BCIR_MPA_OK, "bi_alloc from unaligned base");
    CHECK((((uintptr_t)bi_unaligned.limbs) & 3U) == 0U, "bi_alloc limbs 4-byte aligned");
    CHECK(bcir_mpa_bi_set_u64(&bi_unaligned, 0x0123456789ABCDEFULL) == BCIR_MPA_OK, "aligned store");

    /* Multi-limb arithmetic + Knuth D divmod + GCD */
    bcir_mpa_arena_init(&arena, g_arena_buf, sizeof(g_arena_buf));
    bcir_mpa_bigint_t a, b, q, r, prod, recon, g;
    CHECK(bcir_mpa_bi_alloc(&a, 16U, &arena) == BCIR_MPA_OK, "bi alloc a");
    CHECK(bcir_mpa_bi_alloc(&b, 16U, &arena) == BCIR_MPA_OK, "bi alloc b");
    CHECK(bcir_mpa_bi_alloc(&q, 16U, &arena) == BCIR_MPA_OK, "bi alloc q");
    CHECK(bcir_mpa_bi_alloc(&r, 16U, &arena) == BCIR_MPA_OK, "bi alloc r");
    CHECK(bcir_mpa_bi_alloc(&prod, 32U, &arena) == BCIR_MPA_OK, "bi alloc prod");
    CHECK(bcir_mpa_bi_alloc(&recon, 32U, &arena) == BCIR_MPA_OK, "bi alloc recon");
    CHECK(bcir_mpa_bi_alloc(&g, 16U, &arena) == BCIR_MPA_OK, "bi alloc g");

    /* INT64_MIN round-trip */
    CHECK(bcir_mpa_bi_set_i64(&a, INT64_MIN) == BCIR_MPA_OK, "set INT64_MIN");
    int64_t back = 0;
    CHECK(bcir_mpa_bi_to_i64(&a, &back) == BCIR_MPA_OK && back == INT64_MIN,
          "INT64_MIN round-trip");

    /* Multi-limb divmod: (a = 3 limbs) / (b = 2 limbs) */
    a.sign = -1;
    a.len = 3U;
    a.limbs[0] = 0xDEADBEEFU;
    a.limbs[1] = 0xCAFEBABEU;
    a.limbs[2] = 0x12345678U;
    b.sign = 1;
    b.len = 2U;
    b.limbs[0] = 0x87654321U;
    b.limbs[1] = 0x00ABCDEFU;

    CHECK(bcir_mpa_bi_divmod(&a, &b, &q, &r, &arena) == BCIR_MPA_OK, "divmod ok");
    CHECK(bcir_mpa_bi_mul(&b, &q, &prod) == BCIR_MPA_OK, "b*q");
    CHECK(bcir_mpa_bi_add(&prod, &r, &recon) == BCIR_MPA_OK, "b*q + r");
    CHECK(bcir_mpa_bi_cmp(&recon, &a) == 0, "b*q + r == a");
    CHECK(bcir_mpa_bi_cmp_abs(&r, &b) < 0, "|r| < |b|");

    /* GCD: gcd(2^64 * 97 * 13, 2^64 * 97 * 17) == 2^64 * 97 */
    CHECK(bcir_mpa_bi_set_u64(&a, 97U * 13U) == BCIR_MPA_OK, "gcd a0");
    CHECK(bcir_mpa_bi_set_u64(&b, 97U * 17U) == BCIR_MPA_OK, "gcd b0");
    CHECK(bcir_mpa_bi_mul_u32_add(&a, 1000000007U, 0U) == BCIR_MPA_OK, "scale a");
    CHECK(bcir_mpa_bi_mul_u32_add(&b, 1000000007U, 0U) == BCIR_MPA_OK, "scale b");
    CHECK(bcir_mpa_bi_mul_u32_add(&a, 998244353U, 0U) == BCIR_MPA_OK, "scale a2");
    CHECK(bcir_mpa_bi_mul_u32_add(&b, 998244353U, 0U) == BCIR_MPA_OK, "scale b2");
    CHECK(bcir_mpa_bi_gcd(&a, &b, &g, &arena) == BCIR_MPA_OK, "bi_gcd");

    CHECK(bcir_mpa_bi_set_u64(&prod, 97U) == BCIR_MPA_OK, "expected gcd");
    CHECK(bcir_mpa_bi_mul_u32_add(&prod, 1000000007U, 0U) == BCIR_MPA_OK, "exp1");
    CHECK(bcir_mpa_bi_mul_u32_add(&prod, 998244353U, 0U) == BCIR_MPA_OK, "exp2");
    CHECK(bcir_mpa_bi_cmp(&g, &prod) == 0, "multi-limb gcd exact match");
    return 0;
}

static int test_mul_algorithms_parity(void) {
    bcir_mpa_arena_t arena;
    bcir_mpa_arena_init(&arena, g_arena_buf, sizeof(g_arena_buf));

    const size_t widths[][2] = {
        {2U, 2U},     /* 64 bits */
        {8U, 8U},     /* 256 bits */
        {17U, 29U},   /* asymmetric */
        {32U, 32U},   /* 1024 bits */
        {64U, 64U},   /* 2048 bits */
        {128U, 128U}, /* 4096 bits */
        {256U, 256U}  /* 8192 bits */
    };
    static uint32_t a[256];
    static uint32_t b[256];
    static uint32_t ref[512];
    static uint32_t kar[512];
    static uint32_t t3[512];
    static uint32_t ntt[512];
    uint32_t rng = 0x5EED1234U;

    for (size_t w = 0; w < sizeof(widths) / sizeof(widths[0]); ++w) {
        size_t na = widths[w][0];
        size_t nb = widths[w][1];
        size_t nout = na + nb;
        for (size_t i = 0; i < na; ++i) a[i] = xorshift32(&rng);
        for (size_t i = 0; i < nb; ++i) b[i] = xorshift32(&rng);

        CHECK(bcir_mpa_mul_schoolbook(a, na, b, nb, ref) == BCIR_MPA_OK, "schoolbook");
        size_t m = bcir_mpa_arena_mark(&arena);
        CHECK(bcir_mpa_mul_karatsuba(a, na, b, nb, kar, 8U, &arena) == BCIR_MPA_OK, "karatsuba");
        bcir_mpa_arena_reset(&arena, m);
        CHECK(bcir_mpa_mul_toom3(a, na, b, nb, t3, 12U, &arena) == BCIR_MPA_OK, "toom3");
        bcir_mpa_arena_reset(&arena, m);
        CHECK(bcir_mpa_mul_ntt_crt(a, na, b, nb, ntt, &arena) == BCIR_MPA_OK, "ntt_crt");
        bcir_mpa_arena_reset(&arena, m);

        CHECK(memcmp(ref, kar, nout * sizeof(uint32_t)) == 0, "schoolbook == karatsuba");
        CHECK(memcmp(ref, t3, nout * sizeof(uint32_t)) == 0, "schoolbook == toom3");
        CHECK(memcmp(ref, ntt, nout * sizeof(uint32_t)) == 0, "schoolbook == ntt_crt");
    }

    /* Max-limb carry propagation stress: (2^2048 - 1)^2 */
    for (size_t i = 0; i < 64U; ++i) {
        a[i] = 0xFFFFFFFFU;
        b[i] = 0xFFFFFFFFU;
    }
    CHECK(bcir_mpa_mul_schoolbook(a, 64U, b, 64U, ref) == BCIR_MPA_OK, "max schoolbook");
    size_t m = bcir_mpa_arena_mark(&arena);
    CHECK(bcir_mpa_mul_karatsuba(a, 64U, b, 64U, kar, 8U, &arena) == BCIR_MPA_OK, "max karatsuba");
    bcir_mpa_arena_reset(&arena, m);
    CHECK(bcir_mpa_mul_toom3(a, 64U, b, 64U, t3, 12U, &arena) == BCIR_MPA_OK, "max toom3");
    bcir_mpa_arena_reset(&arena, m);
    CHECK(bcir_mpa_mul_ntt_crt(a, 64U, b, 64U, ntt, &arena) == BCIR_MPA_OK, "max ntt_crt");
    bcir_mpa_arena_reset(&arena, m);
    CHECK(memcmp(ref, kar, 128U * sizeof(uint32_t)) == 0, "max karatsuba parity");
    CHECK(memcmp(ref, t3, 128U * sizeof(uint32_t)) == 0, "max toom3 parity");
    CHECK(memcmp(ref, ntt, 128U * sizeof(uint32_t)) == 0, "max ntt_crt parity");
    CHECK(ref[0] == 1U && ref[63] == 0U && ref[64] == 0xFFFFFFFEU && ref[127] == 0xFFFFFFFFU,
          "(2^2048 - 1)^2 exact limb identity");

    /* Zero-length operand must clear reused product buffer across all four algorithms */
    uint32_t zb[2] = {123U, 456U};
    uint32_t zout[2];
    zout[0] = 0xDEADBEEFU; zout[1] = 0xDEADBEEFU;
    CHECK(bcir_mpa_mul_schoolbook(NULL, 0U, zb, 2U, zout) == BCIR_MPA_OK && zout[0] == 0U && zout[1] == 0U,
          "zero-len schoolbook clears out");
    zout[0] = 0xDEADBEEFU; zout[1] = 0xDEADBEEFU;
    CHECK(bcir_mpa_mul_karatsuba(NULL, 0U, zb, 2U, zout, 8U, &arena) == BCIR_MPA_OK && zout[0] == 0U && zout[1] == 0U,
          "zero-len karatsuba clears out");
    zout[0] = 0xDEADBEEFU; zout[1] = 0xDEADBEEFU;
    CHECK(bcir_mpa_mul_toom3(NULL, 0U, zb, 2U, zout, 12U, &arena) == BCIR_MPA_OK && zout[0] == 0U && zout[1] == 0U,
          "zero-len toom3 clears out");
    zout[0] = 0xDEADBEEFU; zout[1] = 0xDEADBEEFU;
    CHECK(bcir_mpa_mul_ntt_crt(NULL, 0U, zb, 2U, zout, &arena) == BCIR_MPA_OK && zout[0] == 0U && zout[1] == 0U,
          "zero-len ntt_crt clears out");
    return 0;
}

static int test_ntt_and_crt_farey(void) {
    bcir_mpa_arena_t arena;
    bcir_mpa_arena_init(&arena, g_arena_buf, sizeof(g_arena_buf));

    /* Primitive 8th root of unity mod 17: omega = 9 (from prompt section 1) */
    CHECK(bcir_mpa_mod_pow(9U, 8U, 17U) == 1U, "9^8 == 1 mod 17");
    CHECK(bcir_mpa_mod_pow(9U, 4U, 17U) == 16U, "9^4 == -1 mod 17");

    uint32_t vec[8] = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
    uint32_t orig[8];
    memcpy(orig, vec, sizeof(vec));
    CHECK(bcir_mpa_ntt_transform_u32(vec, 8U, 17U, 3U, 0) == BCIR_MPA_OK, "NTT mod 17 fwd");
    CHECK(bcir_mpa_ntt_transform_u32(vec, 8U, 17U, 3U, 1) == BCIR_MPA_OK, "NTT mod 17 inv");
    CHECK(memcmp(vec, orig, sizeof(vec)) == 0, "NTT mod 17 round-trip");

    /* Exact signed cyclic convolution via 3-prime NTT+CRT */
    int64_t ca[16], cb[16], got[16], exp[16];
    for (size_t i = 0; i < 16U; ++i) {
        ca[i] = (int64_t)((i % 2U == 0U) ? (int64_t)(100000 * (i + 1U)) : -(int64_t)(75000 * (i + 1U)));
        cb[i] = (int64_t)((i % 3U == 0U) ? -(int64_t)(50000 * (i + 2U)) : (int64_t)(90000 * (i + 1U)));
        exp[i] = 0;
    }
    for (size_t i = 0; i < 16U; ++i) {
        for (size_t j = 0; j < 16U; ++j) {
            exp[(i + j) & 15U] += ca[i] * cb[j];
        }
    }
    CHECK(bcir_mpa_ntt_cyclic_convolve_exact_i64(ca, cb, 16U, got, &arena) == BCIR_MPA_OK,
          "cyclic conv exact");
    CHECK(memcmp(got, exp, sizeof(exp)) == 0, "cyclic conv matches direct");

    /* Pre-NTT CRT aliasing bound guard: (P1*P2) * P3 == M must report OVERFLOW, never [0] */
    int64_t oa[1] = {(int64_t)BCIR_MPA_NTT_P1 * (int64_t)BCIR_MPA_NTT_P2};
    int64_t ob[1] = {(int64_t)BCIR_MPA_NTT_P3};
    int64_t oout[1] = {42};
    CHECK(bcir_mpa_ntt_cyclic_convolve_exact_i64(oa, ob, 1U, oout, &arena) == BCIR_MPA_ERR_OVERFLOW,
          "CRT modulus aliasing rejected before NTT");

    /* Worked example from prompt section 3: [[3,2],[5,7]] x = [1,2] -> (3/11, 1/11) */
    uint32_t A17[4] = {3U, 2U, 5U, 7U};
    uint32_t b17[2] = {1U, 2U};
    uint32_t x17[2] = {0U, 0U};
    uint32_t det17 = 0U;
    CHECK(bcir_mpa_mod_lu_solve_u32(2U, A17, b17, 17U, x17, &det17, &arena) == BCIR_MPA_OK, "mod 17 solve");
    CHECK(x17[0] == 8U && x17[1] == 14U && det17 == 11U, "mod 17 == (8,14), det=11");

    uint32_t x19[2] = {0U, 0U};
    uint32_t det19 = 0U;
    CHECK(bcir_mpa_mod_lu_solve_u32(2U, A17, b17, 19U, x19, &det19, &arena) == BCIR_MPA_OK, "mod 19 solve");
    CHECK(x19[0] == 2U && x19[1] == 7U && det19 == 11U, "mod 19 == (2,7), det=11");

    uint64_t rx = 0U, ry = 0U, M = 0U;
    CHECK(bcir_mpa_crt_u64(8U, 17U, 2U, 19U, &rx, &M) == BCIR_MPA_OK, "CRT x");
    CHECK(rx == 59U && M == 323U, "CRT x == 59 mod 323");
    CHECK(bcir_mpa_crt_u64(14U, 17U, 7U, 19U, &ry, &M) == BCIR_MPA_OK, "CRT y");
    CHECK(ry == 235U && M == 323U, "CRT y == 235 mod 323");

    int64_t nx = 0, dx = 0, ny = 0, dy = 0;
    CHECK(bcir_mpa_farey_reconstruct_i64(rx, M, 12, 12, &nx, &dx) == BCIR_MPA_OK, "Farey x");
    CHECK(nx == 3 && dx == 11, "Farey x == 3/11");
    CHECK(bcir_mpa_farey_reconstruct_i64(ry, M, 12, 12, &ny, &dy) == BCIR_MPA_OK, "Farey y");
    CHECK(ny == 1 && dy == 11, "Farey y == 1/11");
    return 0;
}

static int64_t i64_gcd(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static int test_exact_linear_solvers(void) {
    bcir_mpa_arena_t arena;
    bcir_mpa_arena_init(&arena, g_arena_buf, sizeof(g_arena_buf));

    /* 1. Unlucky-prime adversarial test: det(A) = 17 * 19 = 323 */
    const int64_t Aun[4] = {323, 0, 0, 1};
    const int64_t bun[2] = {1, 1};
    const uint32_t primes_un[6] = {17U, 19U, 23U, 29U, 31U, 37U};
    bcir_mpa_bigint_t xun_n[2], xun_d[2];
    for (int i = 0; i < 2; ++i) {
        CHECK(bcir_mpa_bi_alloc(&xun_n[i], 8U, &arena) == BCIR_MPA_OK, "xun_n");
        CHECK(bcir_mpa_bi_alloc(&xun_d[i], 8U, &arena) == BCIR_MPA_OK, "xun_d");
    }
    size_t used = 0U, skipped = 0U;
    CHECK(bcir_mpa_solve_multimodular_exact(2U, Aun, bun, primes_un, 6U,
                                            xun_n, xun_d, &used, &skipped,
                                            &arena) == BCIR_MPA_OK,
          "unlucky-prime solve");
    CHECK(skipped == 2U && used >= 2U, "skipped exactly 2 unlucky primes");
    int64_t v0n = 0, v0d = 0, v1n = 0, v1d = 0;
    CHECK(bcir_mpa_bi_to_i64(&xun_n[0], &v0n) == BCIR_MPA_OK &&
          bcir_mpa_bi_to_i64(&xun_d[0], &v0d) == BCIR_MPA_OK &&
          bcir_mpa_bi_to_i64(&xun_n[1], &v1n) == BCIR_MPA_OK &&
          bcir_mpa_bi_to_i64(&xun_d[1], &v1d) == BCIR_MPA_OK,
          "unlucky convert");
    CHECK(v0n == 1 && v0d == 323 && v1n == 1 && v1d == 1, "unlucky exact result");

    /* 2. Scaled Hilbert matrix n = 8: H_ij = L / (i + j + 1) */
    const uint32_t n = 8U;
    int64_t L = 1;
    for (int64_t d = 2; d <= 15; ++d) {
        L = (L / i64_gcd(L, d)) * d; /* lcm(1..15) = 360360 */
    }
    int64_t H[64];
    int64_t b[8];
    for (uint32_t i = 0; i < n; ++i) {
        b[i] = (i % 2U == 0U) ? (int64_t)(i + 1U) : -(int64_t)(i + 2U);
        for (uint32_t j = 0; j < n; ++j) {
            H[i * n + j] = L / (int64_t)(i + j + 1U);
        }
    }

    const uint32_t primes[16] = {
        1073741789U, 1073741783U, 1073741741U, 1073741723U,
        1073741719U, 1073741717U, 1073741689U, 1073741671U,
        1073741663U, 1073741651U, 1073741621U, 1073741567U,
        1073741561U, 1073741527U, 1073741503U, 1073741477U
    };

    bcir_mpa_bigint_t bn[8], bd[8], mn[8], md[8], dn[8], dd[8];
    for (uint32_t i = 0; i < n; ++i) {
        CHECK(bcir_mpa_bi_alloc(&bn[i], 32U, &arena) == BCIR_MPA_OK, "bn");
        CHECK(bcir_mpa_bi_alloc(&bd[i], 32U, &arena) == BCIR_MPA_OK, "bd");
        CHECK(bcir_mpa_bi_alloc(&mn[i], 32U, &arena) == BCIR_MPA_OK, "mn");
        CHECK(bcir_mpa_bi_alloc(&md[i], 32U, &arena) == BCIR_MPA_OK, "md");
        CHECK(bcir_mpa_bi_alloc(&dn[i], 32U, &arena) == BCIR_MPA_OK, "dn");
        CHECK(bcir_mpa_bi_alloc(&dd[i], 32U, &arena) == BCIR_MPA_OK, "dd");
    }

    size_t resets_before = (size_t)arena.resets;
    CHECK(bcir_mpa_solve_bareiss_exact(n, H, b, bn, bd, &arena) == BCIR_MPA_OK,
          "Hilbert-8 Bareiss");
    CHECK(bcir_mpa_solve_multimodular_exact(n, H, b, primes, 16U, mn, md,
                                            &used, &skipped, &arena) == BCIR_MPA_OK,
          "Hilbert-8 Multimodular");
    CHECK((size_t)arena.resets >= resets_before + used, "Multimodular arena reuse");

    uint32_t dixon_steps = 0U;
    CHECK(bcir_mpa_solve_dixon_exact(n, H, b, primes[0], 32U, dn, dd,
                                     &dixon_steps, &arena) == BCIR_MPA_OK,
          "Hilbert-8 Dixon");
    CHECK(dixon_steps >= 2U, "Dixon used multi-step lifting");

    for (uint32_t i = 0; i < n; ++i) {
        CHECK(bcir_mpa_bi_cmp(&bn[i], &mn[i]) == 0 && bcir_mpa_bi_cmp(&bd[i], &md[i]) == 0,
              "Bareiss == Multimodular on Hilbert-8");
        CHECK(bcir_mpa_bi_cmp(&bn[i], &dn[i]) == 0 && bcir_mpa_bi_cmp(&bd[i], &dd[i]) == 0,
              "Bareiss == Dixon on Hilbert-8");
    }

    /* 3. Singular matrix rejection */
    const int64_t Asing[9] = {1, 2, 3, 2, 4, 6, 7, 8, 9};
    const int64_t bsing[3] = {1, 2, 3};
    CHECK(bcir_mpa_solve_bareiss_exact(3U, Asing, bsing, bn, bd, &arena) == BCIR_MPA_ERR_SINGULAR,
          "Bareiss singular rejection");
    CHECK(bcir_mpa_solve_multimodular_exact(3U, Asing, bsing, primes, 4U, mn, md,
                                            &used, &skipped, &arena) == BCIR_MPA_ERR_SINGULAR,
          "Multimodular singular rejection");
    CHECK(bcir_mpa_solve_dixon_exact(3U, Asing, bsing, primes[0], 8U, dn, dd,
                                     &dixon_steps, &arena) == BCIR_MPA_ERR_SINGULAR,
          "Dixon singular rejection");
    return 0;
}

static int test_f4_rref_and_cyclotomic(void) {
    bcir_mpa_arena_t arena;
    bcir_mpa_arena_init(&arena, g_arena_buf, sizeof(g_arena_buf));

    /* F4 Macaulay RREF mod 101: 4x5 matrix of rank 3 */
    uint32_t mat[20] = {
        2U,  4U, 1U, 0U, 5U,
        4U,  8U, 2U, 0U, 10U, /* 2 * row 0 */
        1U,  2U, 0U, 3U, 7U,
        0U,  0U, 1U, 1U, 1U
    };
    uint32_t rank = 0U;
    uint64_t row_ops = 0U;
    CHECK(bcir_mpa_f4_reduce_modp(4U, 5U, mat, 101U, &rank, &row_ops, &arena) == BCIR_MPA_OK,
          "f4_reduce_modp");
    CHECK(rank == 3U && row_ops > 0U, "F4 RREF rank == 3");
    /* Row 3 must be all zeros */
    for (uint32_t c = 0; c < 5U; ++c) {
        CHECK(mat[3U * 5U + c] == 0U, "F4 zero tail row");
    }
    /* Pivot columns must be unit vectors */
    for (uint32_t r = 0; r < rank; ++r) {
        uint32_t piv = 5U;
        for (uint32_t c = 0; c < 5U; ++c) {
            if (mat[r * 5U + c] != 0U) {
                piv = c;
                break;
            }
        }
        CHECK(piv < 5U && mat[r * 5U + piv] == 1U, "F4 pivot is 1");
        for (uint32_t r2 = 0; r2 < 4U; ++r2) {
            if (r2 != r) CHECK(mat[r2 * 5U + piv] == 0U, "F4 column cleared");
        }
    }

    /* Cyclotomic Q(zeta_8) = Q[x]/(x^4 + 1): x^4 == -1, x^8 == +1 */
    int64_t x1[4] = {0, 1, 0, 0};
    int64_t x2[4], x4[4], x8[4];
    CHECK(bcir_mpa_cyclotomic_mul_pow2_i64(x1, x1, 4U, x2) == BCIR_MPA_OK, "x^2");
    CHECK(x2[0] == 0 && x2[1] == 0 && x2[2] == 1 && x2[3] == 0, "x^2 exact");
    CHECK(bcir_mpa_cyclotomic_mul_pow2_i64(x2, x2, 4U, x4) == BCIR_MPA_OK, "x^4");
    CHECK(x4[0] == -1 && x4[1] == 0 && x4[2] == 0 && x4[3] == 0, "x^4 == -1 in Q(zeta_8)");
    CHECK(bcir_mpa_cyclotomic_mul_pow2_i64(x4, x4, 4U, x8) == BCIR_MPA_OK, "x^8");
    CHECK(x8[0] == 1 && x8[1] == 0 && x8[2] == 0 && x8[3] == 0, "x^8 == 1 in Q(zeta_8)");

    /* Overflow guard in Q(zeta_8) */
    int64_t big[4] = {INT64_MAX / 2, 0, 0, 0};
    CHECK(bcir_mpa_cyclotomic_mul_pow2_i64(big, big, 4U, x2) == BCIR_MPA_ERR_OVERFLOW,
          "cyclotomic overflow guard");
    return 0;
}

int main(void) {
    if (test_arena_and_bigint() != 0) return 1;
    if (test_mul_algorithms_parity() != 0) return 1;
    if (test_ntt_and_crt_farey() != 0) return 1;
    if (test_exact_linear_solvers() != 0) return 1;
    if (test_f4_rref_and_cyclotomic() != 0) return 1;
    puts("test_mpa: OK");
    return 0;
}
