/*===- bcir_mpa.h - BCIR Multiple-Precision Arithmetic C11 kernels ----------===*
 *
 * Pure ISO C11, zero-heap, zero-recursion (R1-R18 clean) arithmetic kernels
 * for BCIR-MPA (L1-L4):
 *   - L1: caller-owned lifetime-aware resettable arena (bcir_mpa_arena_t)
 *   - L2: Schoolbook, iterative Karatsuba, Toom-3, and 3-prime 30-bit NTT+CRT
 *         integer multiplication; prime-field modular arithmetic, CRT, and
 *         extended-Euclidean Farey rational reconstruction (i64 & multi-limb)
 *   - L4: exact modular LU over F_p, fraction-free Bareiss elimination,
 *         arena-reused multi-prime CRT+Farey linear solver with unlucky-prime
 *         rejection & exact A*x==b verification, Dixon p-adic lifting solver,
 *         modular F4 sparse-to-dense Macaulay RREF, and power-of-2 cyclotomic
 *         negacyclic multiplication Q(zeta_{2^k}).
 *
 * The Python conformance oracle lives in bcir/kbcir/mpa.py; they must agree.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_MPA_H
#define BCIR_MPA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by BCIR-MPA C kernels */
typedef enum bcir_mpa_status {
    BCIR_MPA_OK = 0,
    BCIR_MPA_ERR_ARG = -1,
    BCIR_MPA_ERR_OOM = -2,         /* caller arena exhausted */
    BCIR_MPA_ERR_SINGULAR = -3,    /* singular matrix or unlucky prime */
    BCIR_MPA_ERR_OVERFLOW = -4,    /* fixed-width or NTT bound exceeded */
    BCIR_MPA_ERR_RECONSTRUCT = -5, /* Farey reconstruction bound not yet met */
    BCIR_MPA_ERR_VERIFY = -6       /* exact A*x == b verification failed */
} bcir_mpa_status_t;

/* Three NTT-friendly primes < 2^30 supporting power-of-2 transforms up to 2^23 */
#define BCIR_MPA_NTT_P1 998244353U /* 119 * 2^23 + 1, primitive root 3 */
#define BCIR_MPA_NTT_P2 469762049U /*   7 * 2^26 + 1, primitive root 3 */
#define BCIR_MPA_NTT_P3 167772161U /*   5 * 2^25 + 1, primitive root 3 */

/* --------------------------------------------------------------------------
 * L1: Caller-Owned Lifetime-Aware Scratch Arena (Zero Heap)
 * -------------------------------------------------------------------------- */
typedef struct bcir_mpa_arena {
    uint8_t *base;
    size_t cap;
    size_t offset;
    size_t peak;
    uint64_t resets;
    uint64_t alloc_calls;
} bcir_mpa_arena_t;

void bcir_mpa_arena_init(bcir_mpa_arena_t *a, void *buf, size_t cap);
size_t bcir_mpa_arena_mark(const bcir_mpa_arena_t *a);
void bcir_mpa_arena_reset(bcir_mpa_arena_t *a, size_t mark);
void *bcir_mpa_arena_alloc(bcir_mpa_arena_t *a, size_t nbytes, size_t align);

/* --------------------------------------------------------------------------
 * L2: Signed Multi-Limb Integer (Fixed-Capacity Caller-Owned Limbs, Base 2^32)
 * -------------------------------------------------------------------------- */
typedef struct bcir_mpa_bigint {
    int sign;        /* +1, -1, or 0 (when len == 0) */
    size_t len;      /* number of active limbs (trimmed) */
    size_t cap;      /* allocated uint32_t limb capacity */
    uint32_t *limbs; /* little-endian base-2^32 limbs */
} bcir_mpa_bigint_t;

int bcir_mpa_bi_init(bcir_mpa_bigint_t *x, uint32_t *buf, size_t cap);
int bcir_mpa_bi_alloc(bcir_mpa_bigint_t *x, size_t cap, bcir_mpa_arena_t *arena);
void bcir_mpa_bi_zero(bcir_mpa_bigint_t *x);
int bcir_mpa_bi_set_i64(bcir_mpa_bigint_t *x, int64_t v);
int bcir_mpa_bi_set_u64(bcir_mpa_bigint_t *x, uint64_t v);
int bcir_mpa_bi_copy(bcir_mpa_bigint_t *dst, const bcir_mpa_bigint_t *src);
int bcir_mpa_bi_cmp_abs(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b);
int bcir_mpa_bi_cmp(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b);
int bcir_mpa_bi_add(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out);
int bcir_mpa_bi_sub(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out);
int bcir_mpa_bi_mul(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out);
int bcir_mpa_bi_mul_u32_add(bcir_mpa_bigint_t *x, uint32_t mul, uint32_t add);
uint32_t bcir_mpa_bi_mod_u32(const bcir_mpa_bigint_t *x, uint32_t m);
int bcir_mpa_bi_divmod(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                       bcir_mpa_bigint_t *q, bcir_mpa_bigint_t *r,
                       bcir_mpa_arena_t *arena);
int bcir_mpa_bi_gcd(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out, bcir_mpa_arena_t *arena);
int bcir_mpa_bi_is_one(const bcir_mpa_bigint_t *x);
int bcir_mpa_bi_to_i64(const bcir_mpa_bigint_t *x, int64_t *out);

/* --------------------------------------------------------------------------
 * L2: MPA-1 Multi-Algorithm Integer Multiplication & Finite-Field NTT
 * -------------------------------------------------------------------------- */
int bcir_mpa_mul_schoolbook(const uint32_t *a, size_t na,
                            const uint32_t *b, size_t nb,
                            uint32_t *out);

int bcir_mpa_mul_karatsuba(const uint32_t *a, size_t na,
                           const uint32_t *b, size_t nb,
                           uint32_t *out, size_t cutoff,
                           bcir_mpa_arena_t *arena);

int bcir_mpa_mul_toom3(const uint32_t *a, size_t na,
                       const uint32_t *b, size_t nb,
                       uint32_t *out, size_t cutoff,
                       bcir_mpa_arena_t *arena);

int bcir_mpa_mul_ntt_crt(const uint32_t *a, size_t na,
                         const uint32_t *b, size_t nb,
                         uint32_t *out, bcir_mpa_arena_t *arena);

/* Exact modular arithmetic (p < 2^30) and power-of-2 NTT over F_p */
uint32_t bcir_mpa_mod_pow(uint32_t base, uint32_t exp, uint32_t mod);
int bcir_mpa_mod_inv(uint32_t a, uint32_t mod, uint32_t *out_inv);
int bcir_mpa_ntt_transform_u32(uint32_t *data, size_t n, uint32_t prime,
                               uint32_t prim_root, int inverse);
int bcir_mpa_ntt_convolve_modp(const uint32_t *a, size_t na,
                               const uint32_t *b, size_t nb,
                               uint32_t prime, uint32_t prim_root,
                               uint32_t *out, size_t out_n,
                               bcir_mpa_arena_t *arena);
int bcir_mpa_ntt_cyclic_convolve_exact_i64(const int64_t *a, const int64_t *b,
                                           size_t n, int64_t *out,
                                           bcir_mpa_arena_t *arena);

/* --------------------------------------------------------------------------
 * L2: MPA-2 CRT & Farey Rational Reconstruction (Scalar i64 & Multi-Limb)
 * -------------------------------------------------------------------------- */
int bcir_mpa_crt_u64(uint64_t r1, uint64_t m1, uint64_t r2, uint64_t m2,
                     uint64_t *out_r, uint64_t *out_m);

int bcir_mpa_farey_reconstruct_i64(uint64_t r, uint64_t M,
                                   int64_t num_bound, int64_t den_bound,
                                   int64_t *out_num, int64_t *out_den);

int bcir_mpa_bi_farey_reconstruct(const bcir_mpa_bigint_t *r,
                                  const bcir_mpa_bigint_t *M,
                                  bcir_mpa_bigint_t *out_num,
                                  bcir_mpa_bigint_t *out_den,
                                  bcir_mpa_arena_t *arena);

/* --------------------------------------------------------------------------
 * L4: MPA-3 Exact Linear Algebra (Mod-LU, Bareiss, Multi-Prime CRT, Dixon)
 * -------------------------------------------------------------------------- */
int bcir_mpa_mod_lu_solve_u32(uint32_t n, const uint32_t *A_mod,
                              const uint32_t *b_mod, uint32_t prime,
                              uint32_t *x_out, uint32_t *det_out,
                              bcir_mpa_arena_t *arena);

int bcir_mpa_verify_rational_solution(uint32_t n, const int64_t *A,
                                      const int64_t *b,
                                      const bcir_mpa_bigint_t *x_num,
                                      const bcir_mpa_bigint_t *x_den,
                                      bcir_mpa_arena_t *arena);

int bcir_mpa_solve_bareiss_exact(uint32_t n, const int64_t *A,
                                 const int64_t *b,
                                 bcir_mpa_bigint_t *x_num,
                                 bcir_mpa_bigint_t *x_den,
                                 bcir_mpa_arena_t *arena);

int bcir_mpa_solve_multimodular_exact(uint32_t n, const int64_t *A,
                                      const int64_t *b,
                                      const uint32_t *primes, size_t n_primes,
                                      bcir_mpa_bigint_t *x_num,
                                      bcir_mpa_bigint_t *x_den,
                                      size_t *out_primes_used,
                                      size_t *out_unlucky_skipped,
                                      bcir_mpa_arena_t *arena);

int bcir_mpa_solve_dixon_exact(uint32_t n, const int64_t *A,
                               const int64_t *b, uint32_t prime,
                               uint32_t max_steps,
                               bcir_mpa_bigint_t *x_num,
                               bcir_mpa_bigint_t *x_den,
                               uint32_t *out_steps_used,
                               bcir_mpa_arena_t *arena);

/* --------------------------------------------------------------------------
 * L4: MPA-3/MPA-5 Sparse-to-Dense Modular F4 Macaulay RREF Kernel
 * -------------------------------------------------------------------------- */
int bcir_mpa_f4_reduce_modp(uint32_t n_rows, uint32_t n_cols,
                            uint32_t *mat, uint32_t prime,
                            uint32_t *out_rank, uint64_t *out_row_ops,
                            bcir_mpa_arena_t *arena);

/* --------------------------------------------------------------------------
 * L4: MPA-4 Exact Power-of-2 Cyclotomic Negacyclic Multiplication mod x^d + 1
 * -------------------------------------------------------------------------- */
int bcir_mpa_cyclotomic_mul_pow2_i64(const int64_t *a, const int64_t *b,
                                     size_t deg, int64_t *out);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_MPA_H */
