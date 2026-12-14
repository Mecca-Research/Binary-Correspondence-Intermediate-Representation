/*===- bcir_mpa.c - BCIR Multiple-Precision Arithmetic C11 kernels ----------===*
 *
 * Pure ISO C11, zero-heap, zero-recursion (R1-R18 clean) arithmetic kernels
 * for BCIR-MPA. Every scratch allocation comes from the caller-owned
 * `bcir_mpa_arena_t`, enabling exact lifetime-aware arena reuse across primes
 * and deterministic memory bounds.
 *===----------------------------------------------------------------------===*/

#include "bcir_mpa.h"

/* --------------------------------------------------------------------------
 * Internal Portable Helpers (Pure ISO C11, No Heap, No Recursion, No __int128)
 * -------------------------------------------------------------------------- */

static void mpa_zero_u32(uint32_t *dst, size_t n) {
    size_t i;
    for (i = 0U; i < n; ++i) {
        dst[i] = 0U;
    }
}

static void mpa_copy_u32(uint32_t *dst, const uint32_t *src, size_t n) {
    size_t i;
    for (i = 0U; i < n; ++i) {
        dst[i] = src[i];
    }
}

static size_t mpa_trim_u32(const uint32_t *a, size_t n) {
    while (n > 0U && a[n - 1U] == 0U) {
        --n;
    }
    return n;
}

static int mpa_cmp_u32(const uint32_t *a, size_t na, const uint32_t *b, size_t nb) {
    size_t i;
    na = mpa_trim_u32(a, na);
    nb = mpa_trim_u32(b, nb);
    if (na != nb) {
        return na < nb ? -1 : 1;
    }
    i = na;
    while (i > 0U) {
        --i;
        if (a[i] != b[i]) {
            return a[i] < b[i] ? -1 : 1;
        }
    }
    return 0;
}

static size_t mpa_add_u32(const uint32_t *a, size_t na, const uint32_t *b, size_t nb,
                          uint32_t *out) {
    size_t nmax = na > nb ? na : nb;
    size_t i;
    uint64_t carry = 0ULL;
    for (i = 0U; i < nmax; ++i) {
        uint64_t sum = carry;
        if (i < na) {
            sum += (uint64_t)a[i];
        }
        if (i < nb) {
            sum += (uint64_t)b[i];
        }
        out[i] = (uint32_t)(sum & 0xFFFFFFFFULL);
        carry = sum >> 32;
    }
    if (carry != 0ULL) {
        out[nmax] = (uint32_t)carry;
        return nmax + 1U;
    }
    return mpa_trim_u32(out, nmax);
}

/* Requires a >= b */
static size_t mpa_sub_u32(const uint32_t *a, size_t na, const uint32_t *b, size_t nb,
                          uint32_t *out) {
    size_t i;
    uint64_t borrow = 0ULL;
    for (i = 0U; i < na; ++i) {
        uint64_t av = (uint64_t)a[i];
        uint64_t bv = (i < nb ? (uint64_t)b[i] : 0ULL) + borrow;
        if (av >= bv) {
            out[i] = (uint32_t)(av - bv);
            borrow = 0ULL;
        } else {
            out[i] = (uint32_t)((0x100000000ULL + av) - bv);
            borrow = 1ULL;
        }
    }
    return mpa_trim_u32(out, na);
}

static void mpa_u64_mul(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {
    uint64_t a0 = a & 0xFFFFFFFFULL;
    uint64_t a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL;
    uint64_t b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo = (p00 & 0xFFFFFFFFULL) | ((mid & 0xFFFFFFFFULL) << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static uint32_t mpa_clz32(uint32_t x) {
    uint32_t n = 0U;
    if (x == 0U) {
        return 32U;
    }
    if ((x & 0xFFFF0000U) == 0U) { n += 16U; x <<= 16; }
    if ((x & 0xFF000000U) == 0U) { n += 8U; x <<= 8; }
    if ((x & 0xF0000000U) == 0U) { n += 4U; x <<= 4; }
    if ((x & 0xC0000000U) == 0U) { n += 2U; x <<= 2; }
    if ((x & 0x80000000U) == 0U) { n += 1U; }
    return n;
}

static int mpa_is_pow2(size_t n) {
    return n != 0U && (n & (n - 1U)) == 0U;
}

static uint32_t mpa_i64_mod_u32(int64_t v, uint32_t p) {
    int64_t m = (int64_t)p;
    int64_t r = v % m;
    if (r < 0) {
        r += m;
    }
    return (uint32_t)r;
}

/* --------------------------------------------------------------------------
 * L1: Caller-Owned Lifetime-Aware Scratch Arena
 * -------------------------------------------------------------------------- */

void bcir_mpa_arena_init(bcir_mpa_arena_t *a, void *buf, size_t cap) {
    if (!a) {
        return;
    }
    a->base = (uint8_t *)buf;
    a->cap = buf ? cap : 0U;
    a->offset = 0U;
    a->peak = 0U;
    a->resets = 0ULL;
    a->alloc_calls = 0ULL;
}

size_t bcir_mpa_arena_mark(const bcir_mpa_arena_t *a) {
    return a ? a->offset : 0U;
}

void bcir_mpa_arena_reset(bcir_mpa_arena_t *a, size_t mark) {
    if (!a) {
        return;
    }
    if (mark <= a->offset) {
        a->offset = mark;
        a->resets += 1ULL;
    }
}

void *bcir_mpa_arena_alloc(bcir_mpa_arena_t *a, size_t nbytes, size_t align) {
    size_t al;
    uintptr_t cur_addr;
    size_t misalign;
    size_t pad;
    size_t start;
    size_t end;
    if (!a || !a->base) {
        return NULL;
    }
    al = align == 0U ? 8U : align;
    if (!mpa_is_pow2(al)) {
        return NULL;
    }
    if (a->offset > a->cap) {
        return NULL;
    }
    cur_addr = (uintptr_t)(a->base + a->offset);
    misalign = (size_t)(cur_addr & (uintptr_t)(al - 1U));
    pad = misalign == 0U ? 0U : (al - misalign);
    if (pad > a->cap - a->offset) {
        return NULL;
    }
    start = a->offset + pad;
    if (nbytes > a->cap - start) {
        return NULL;
    }
    end = start + nbytes;
    a->offset = end;
    if (end > a->peak) {
        a->peak = end;
    }
    a->alloc_calls += 1ULL;
    return (void *)(a->base + start);
}

/* --------------------------------------------------------------------------
 * L2: Signed Multi-Limb Integer (Fixed-Capacity Caller-Owned Limbs)
 * -------------------------------------------------------------------------- */

int bcir_mpa_bi_init(bcir_mpa_bigint_t *x, uint32_t *buf, size_t cap) {
    if (!x || (!buf && cap > 0U)) {
        return BCIR_MPA_ERR_ARG;
    }
    x->sign = 0;
    x->len = 0U;
    x->cap = cap;
    x->limbs = buf;
    return BCIR_MPA_OK;
}

int bcir_mpa_bi_alloc(bcir_mpa_bigint_t *x, size_t cap, bcir_mpa_arena_t *arena) {
    uint32_t *buf;
    if (!x || !arena || cap == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    if (cap > ((size_t)-1) / sizeof(uint32_t)) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    buf = (uint32_t *)bcir_mpa_arena_alloc(arena, cap * sizeof(uint32_t), 8U);
    if (!buf) {
        return BCIR_MPA_ERR_OOM;
    }
    mpa_zero_u32(buf, cap);
    return bcir_mpa_bi_init(x, buf, cap);
}

void bcir_mpa_bi_zero(bcir_mpa_bigint_t *x) {
    if (!x) {
        return;
    }
    x->sign = 0;
    x->len = 0U;
}

int bcir_mpa_bi_set_u64(bcir_mpa_bigint_t *x, uint64_t v) {
    if (!x) {
        return BCIR_MPA_ERR_ARG;
    }
    if (v == 0ULL) {
        bcir_mpa_bi_zero(x);
        return BCIR_MPA_OK;
    }
    if (v <= 0xFFFFFFFFULL) {
        if (x->cap < 1U) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        x->limbs[0] = (uint32_t)v;
        x->len = 1U;
        x->sign = 1;
        return BCIR_MPA_OK;
    }
    if (x->cap < 2U) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    x->limbs[0] = (uint32_t)(v & 0xFFFFFFFFULL);
    x->limbs[1] = (uint32_t)(v >> 32);
    x->len = 2U;
    x->sign = 1;
    return BCIR_MPA_OK;
}

int bcir_mpa_bi_set_i64(bcir_mpa_bigint_t *x, int64_t v) {
    uint64_t mag;
    int rc;
    if (!x) {
        return BCIR_MPA_ERR_ARG;
    }
    if (v == 0) {
        bcir_mpa_bi_zero(x);
        return BCIR_MPA_OK;
    }
    if (v < 0) {
        mag = (uint64_t)(-(v + 1)) + 1ULL;
        rc = bcir_mpa_bi_set_u64(x, mag);
        if (rc == BCIR_MPA_OK) {
            x->sign = -1;
        }
        return rc;
    }
    return bcir_mpa_bi_set_u64(x, (uint64_t)v);
}

int bcir_mpa_bi_copy(bcir_mpa_bigint_t *dst, const bcir_mpa_bigint_t *src) {
    if (!dst || !src) {
        return BCIR_MPA_ERR_ARG;
    }
    if (src->len == 0U || src->sign == 0) {
        bcir_mpa_bi_zero(dst);
        return BCIR_MPA_OK;
    }
    if (dst->cap < src->len) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    if (dst != src) {
        mpa_copy_u32(dst->limbs, src->limbs, src->len);
    }
    dst->len = src->len;
    dst->sign = src->sign;
    return BCIR_MPA_OK;
}

int bcir_mpa_bi_cmp_abs(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b) {
    if (!a || !b) {
        return 0;
    }
    return mpa_cmp_u32(a->limbs, a->len, b->limbs, b->len);
}

int bcir_mpa_bi_cmp(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b) {
    int sa;
    int sb;
    int ca;
    if (!a || !b) {
        return 0;
    }
    sa = a->len == 0U ? 0 : a->sign;
    sb = b->len == 0U ? 0 : b->sign;
    if (sa != sb) {
        return sa < sb ? -1 : 1;
    }
    if (sa == 0) {
        return 0;
    }
    ca = mpa_cmp_u32(a->limbs, a->len, b->limbs, b->len);
    return sa > 0 ? ca : -ca;
}

static int mpa_bi_add_signed(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                             int b_negate, bcir_mpa_bigint_t *out) {
    int sa;
    int sb;
    size_t need;
    if (!a || !b || !out) {
        return BCIR_MPA_ERR_ARG;
    }
    sa = a->len == 0U ? 0 : a->sign;
    sb = b->len == 0U ? 0 : (b_negate ? -b->sign : b->sign);
    if (sa == 0) {
        int rc = bcir_mpa_bi_copy(out, b);
        if (rc == BCIR_MPA_OK && out->len > 0U) {
            out->sign = sb;
        }
        return rc;
    }
    if (sb == 0) {
        return bcir_mpa_bi_copy(out, a);
    }
    if (sa == sb) {
        need = (a->len > b->len ? a->len : b->len) + 1U;
        if (out->cap < need) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        out->len = mpa_add_u32(a->limbs, a->len, b->limbs, b->len, out->limbs);
        out->sign = out->len == 0U ? 0 : sa;
        return BCIR_MPA_OK;
    }
    {
        int c = mpa_cmp_u32(a->limbs, a->len, b->limbs, b->len);
        if (c == 0) {
            bcir_mpa_bi_zero(out);
            return BCIR_MPA_OK;
        }
        if (c > 0) {
            if (out->cap < a->len) {
                return BCIR_MPA_ERR_OVERFLOW;
            }
            out->len = mpa_sub_u32(a->limbs, a->len, b->limbs, b->len, out->limbs);
            out->sign = out->len == 0U ? 0 : sa;
        } else {
            if (out->cap < b->len) {
                return BCIR_MPA_ERR_OVERFLOW;
            }
            out->len = mpa_sub_u32(b->limbs, b->len, a->limbs, a->len, out->limbs);
            out->sign = out->len == 0U ? 0 : sb;
        }
    }
    return BCIR_MPA_OK;
}

int bcir_mpa_bi_add(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out) {
    return mpa_bi_add_signed(a, b, 0, out);
}

int bcir_mpa_bi_sub(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out) {
    return mpa_bi_add_signed(a, b, 1, out);
}

int bcir_mpa_bi_mul(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out) {
    size_t need;
    if (!a || !b || !out || out == a || out == b) {
        return BCIR_MPA_ERR_ARG;
    }
    if (a->len == 0U || b->len == 0U || a->sign == 0 || b->sign == 0) {
        bcir_mpa_bi_zero(out);
        return BCIR_MPA_OK;
    }
    need = a->len + b->len;
    if (out->cap < need) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    (void)bcir_mpa_mul_schoolbook(a->limbs, a->len, b->limbs, b->len, out->limbs);
    out->len = mpa_trim_u32(out->limbs, need);
    out->sign = out->len == 0U ? 0 : (a->sign == b->sign ? 1 : -1);
    return BCIR_MPA_OK;
}

/* x = x * mul + add for nonnegative x */
int bcir_mpa_bi_mul_u32_add(bcir_mpa_bigint_t *x, uint32_t mul, uint32_t add) {
    size_t i;
    uint64_t carry;
    if (!x) {
        return BCIR_MPA_ERR_ARG;
    }
    if (x->sign < 0) {
        return BCIR_MPA_ERR_ARG;
    }
    if (x->len == 0U) {
        return bcir_mpa_bi_set_u64(x, (uint64_t)add);
    }
    carry = (uint64_t)add;
    for (i = 0U; i < x->len; ++i) {
        uint64_t v = (uint64_t)x->limbs[i] * (uint64_t)mul + carry;
        x->limbs[i] = (uint32_t)(v & 0xFFFFFFFFULL);
        carry = v >> 32;
    }
    if (carry != 0ULL) {
        if (x->len >= x->cap) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        x->limbs[x->len] = (uint32_t)carry;
        x->len += 1U;
    }
    x->len = mpa_trim_u32(x->limbs, x->len);
    x->sign = x->len == 0U ? 0 : 1;
    return BCIR_MPA_OK;
}

/* Canonical residue in [0, m - 1] */
uint32_t bcir_mpa_bi_mod_u32(const bcir_mpa_bigint_t *x, uint32_t m) {
    size_t i;
    uint64_t rem = 0ULL;
    if (!x || m == 0U || x->len == 0U || x->sign == 0) {
        return 0U;
    }
    i = x->len;
    while (i > 0U) {
        --i;
        rem = ((rem << 32) | (uint64_t)x->limbs[i]) % (uint64_t)m;
    }
    if (x->sign < 0 && rem != 0ULL) {
        return m - (uint32_t)rem;
    }
    return (uint32_t)rem;
}

/* Divide unsigned a[0..na-1] by single limb d > 0 */
static uint32_t mpa_div_u32_word(const uint32_t *a, size_t na, uint32_t d,
                                 uint32_t *q_out, size_t *q_len_out) {
    size_t i = na;
    uint64_t rem = 0ULL;
    while (i > 0U) {
        uint64_t cur;
        --i;
        cur = (rem << 32) | (uint64_t)a[i];
        if (q_out) {
            q_out[i] = (uint32_t)(cur / (uint64_t)d);
        }
        rem = cur % (uint64_t)d;
    }
    if (q_len_out) {
        *q_len_out = q_out ? mpa_trim_u32(q_out, na) : 0U;
    }
    return (uint32_t)rem;
}

/* Knuth Algorithm D (unsigned base 2^32, truncating division) */
int bcir_mpa_bi_divmod(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                       bcir_mpa_bigint_t *q, bcir_mpa_bigint_t *r,
                       bcir_mpa_arena_t *arena) {
    size_t na;
    size_t nb;
    int cmp;
    size_t mark;
    uint32_t *u;
    uint32_t *v;
    uint32_t shift;
    size_t m_len;
    size_t j;
    size_t i;
    if (!a || !b || !arena || b->len == 0U || b->sign == 0) {
        return BCIR_MPA_ERR_ARG;
    }
    na = a->len;
    nb = b->len;
    if (na == 0U || a->sign == 0) {
        if (q) { bcir_mpa_bi_zero(q); }
        if (r) { bcir_mpa_bi_zero(r); }
        return BCIR_MPA_OK;
    }
    cmp = mpa_cmp_u32(a->limbs, na, b->limbs, nb);
    if (cmp < 0) {
        if (q) { bcir_mpa_bi_zero(q); }
        if (r) { return bcir_mpa_bi_copy(r, a); }
        return BCIR_MPA_OK;
    }
    if (nb == 1U) {
        size_t qlen = 0U;
        uint32_t rem;
        if (q && q->cap < na) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        rem = mpa_div_u32_word(a->limbs, na, b->limbs[0], q ? q->limbs : NULL, &qlen);
        if (q) {
            q->len = qlen;
            q->sign = qlen == 0U ? 0 : (a->sign == b->sign ? 1 : -1);
        }
        if (r) {
            int rc = bcir_mpa_bi_set_u64(r, (uint64_t)rem);
            if (rc != BCIR_MPA_OK) { return rc; }
            if (r->len > 0U) { r->sign = a->sign; }
        }
        return BCIR_MPA_OK;
    }

    m_len = na - nb;
    if (q && q->cap < m_len + 1U) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    if (r && r->cap < nb) {
        return BCIR_MPA_ERR_OVERFLOW;
    }

    mark = bcir_mpa_arena_mark(arena);
    u = (uint32_t *)bcir_mpa_arena_alloc(arena, (na + 2U) * sizeof(uint32_t), 8U);
    v = (uint32_t *)bcir_mpa_arena_alloc(arena, (nb + 1U) * sizeof(uint32_t), 8U);
    if (!u || !v) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    shift = mpa_clz32(b->limbs[nb - 1U]);
    if (shift >= 32U) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_ARG;
    }
    if (shift == 0U) {
        mpa_copy_u32(u, a->limbs, na);
        u[na] = 0U;
        mpa_copy_u32(v, b->limbs, nb);
    } else {
        uint32_t carry = 0U;
        for (i = 0U; i < nb; ++i) {
            v[i] = (b->limbs[i] << shift) | carry;
            carry = b->limbs[i] >> (32U - shift);
        }
        carry = 0U;
        for (i = 0U; i < na; ++i) {
            u[i] = (a->limbs[i] << shift) | carry;
            carry = a->limbs[i] >> (32U - shift);
        }
        u[na] = carry;
    }

    if (q) {
        mpa_zero_u32(q->limbs, m_len + 1U);
    }

    j = m_len + 1U;
    while (j > 0U) {
        uint64_t num;
        uint64_t qhat;
        uint64_t rhat;
        uint64_t k_carry;
        int64_t borrow;
        --j;
        num = ((uint64_t)u[j + nb] << 32) | (uint64_t)u[j + nb - 1U];
        qhat = num / (uint64_t)v[nb - 1U];
        rhat = num % (uint64_t)v[nb - 1U];
        while (qhat >= 0x100000000ULL ||
               qhat * (uint64_t)v[nb - 2U] > ((rhat << 32) | (uint64_t)u[j + nb - 2U])) {
            qhat -= 1ULL;
            rhat += (uint64_t)v[nb - 1U];
            if (rhat >= 0x100000000ULL) {
                break;
            }
        }
        /* Multiply-subtract qhat * v from u[j..j+nb] */
        k_carry = 0ULL;
        borrow = 0;
        for (i = 0U; i < nb; ++i) {
            uint64_t p = qhat * (uint64_t)v[i] + k_carry;
            uint64_t p_lo = p & 0xFFFFFFFFULL;
            int64_t diff = (int64_t)(uint64_t)u[j + i] - (int64_t)p_lo - borrow;
            k_carry = p >> 32;
            if (diff < 0) {
                u[j + i] = (uint32_t)(diff + 0x100000000LL);
                borrow = 1;
            } else {
                u[j + i] = (uint32_t)diff;
                borrow = 0;
            }
        }
        {
            int64_t top_diff = (int64_t)(uint64_t)u[j + nb] - (int64_t)k_carry - borrow;
            if (top_diff < 0) {
                /* Overestimated qhat by 1: add v back */
                uint64_t add_c = 0ULL;
                qhat -= 1ULL;
                for (i = 0U; i < nb; ++i) {
                    uint64_t s = (uint64_t)u[j + i] + (uint64_t)v[i] + add_c;
                    u[j + i] = (uint32_t)(s & 0xFFFFFFFFULL);
                    add_c = s >> 32;
                }
                u[j + nb] = (uint32_t)((top_diff + 0x100000000LL + (int64_t)add_c) & 0xFFFFFFFFLL);
            } else {
                u[j + nb] = (uint32_t)top_diff;
            }
        }
        if (q) {
            q->limbs[j] = (uint32_t)qhat;
        }
    }

    if (q) {
        q->len = mpa_trim_u32(q->limbs, m_len + 1U);
        q->sign = q->len == 0U ? 0 : (a->sign == b->sign ? 1 : -1);
    }
    if (r) {
        if (shift == 0U) {
            mpa_copy_u32(r->limbs, u, nb);
        } else {
            for (i = 0U; i < nb; ++i) {
                uint32_t hi_bits = (i + 1U < nb) ? (u[i + 1U] << (32U - shift)) : 0U;
                r->limbs[i] = (u[i] >> shift) | hi_bits;
            }
        }
        r->len = mpa_trim_u32(r->limbs, nb);
        r->sign = r->len == 0U ? 0 : a->sign;
    }
    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

int bcir_mpa_bi_gcd(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                    bcir_mpa_bigint_t *out, bcir_mpa_arena_t *arena) {
    size_t cap;
    size_t mark;
    bcir_mpa_bigint_t u;
    bcir_mpa_bigint_t v;
    bcir_mpa_bigint_t r;
    int rc;
    if (!a || !b || !out || !arena) {
        return BCIR_MPA_ERR_ARG;
    }
    cap = a->len > b->len ? a->len : b->len;
    if (cap == 0U) {
        bcir_mpa_bi_zero(out);
        return BCIR_MPA_OK;
    }
    mark = bcir_mpa_arena_mark(arena);
    if (bcir_mpa_bi_alloc(&u, cap + 1U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&v, cap + 1U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r, cap + 1U, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }
    (void)bcir_mpa_bi_copy(&u, a);
    (void)bcir_mpa_bi_copy(&v, b);
    if (u.sign < 0) { u.sign = 1; }
    if (v.sign < 0) { v.sign = 1; }
    while (v.len > 0U) {
        rc = bcir_mpa_bi_divmod(&u, &v, NULL, &r, arena);
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        (void)bcir_mpa_bi_copy(&u, &v);
        (void)bcir_mpa_bi_copy(&v, &r);
    }
    rc = bcir_mpa_bi_copy(out, &u);
    bcir_mpa_arena_reset(arena, mark);
    return rc;
}

int bcir_mpa_bi_is_one(const bcir_mpa_bigint_t *x) {
    return x && x->sign == 1 && x->len == 1U && x->limbs[0] == 1U;
}

int bcir_mpa_bi_to_i64(const bcir_mpa_bigint_t *x, int64_t *out) {
    uint64_t mag = 0ULL;
    if (!x || !out) {
        return BCIR_MPA_ERR_ARG;
    }
    if (x->len == 0U || x->sign == 0) {
        *out = 0;
        return BCIR_MPA_OK;
    }
    if (x->len > 2U) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    mag = (uint64_t)x->limbs[0];
    if (x->len == 2U) {
        mag |= ((uint64_t)x->limbs[1]) << 32;
    }
    if (x->sign > 0) {
        if (mag > 0x7FFFFFFFFFFFFFFFULL) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        *out = (int64_t)mag;
    } else {
        if (mag > 0x8000000000000000ULL) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        if (mag == 0x8000000000000000ULL) {
            *out = (-9223372036854775807LL - 1LL);
        } else {
            *out = -(int64_t)mag;
        }
    }
    return BCIR_MPA_OK;
}

/* --------------------------------------------------------------------------
 * L2: MPA-1 Multi-Algorithm Integer Multiplication (Zero Recursion)
 * -------------------------------------------------------------------------- */

int bcir_mpa_mul_schoolbook(const uint32_t *a, size_t na,
                            const uint32_t *b, size_t nb,
                            uint32_t *out) {
    size_t i;
    size_t j;
    if (!out || (!a && na > 0U) || (!b && nb > 0U)) {
        return BCIR_MPA_ERR_ARG;
    }
    mpa_zero_u32(out, na + nb);
    for (i = 0U; i < na; ++i) {
        uint64_t ai = (uint64_t)a[i];
        uint64_t carry = 0ULL;
        if (ai == 0ULL) {
            continue;
        }
        for (j = 0U; j < nb; ++j) {
            uint64_t cur = (uint64_t)out[i + j] + ai * (uint64_t)b[j] + carry;
            out[i + j] = (uint32_t)(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        out[i + nb] = (uint32_t)((uint64_t)out[i + nb] + carry);
    }
    return BCIR_MPA_OK;
}

typedef struct mpa_kara_frame {
    const uint32_t *a;
    size_t na;
    const uint32_t *b;
    size_t nb;
    uint32_t *out;
    size_t out_n;
    size_t m;
    size_t sa_n;
    size_t sb_n;
    size_t z0_n;
    size_t z2_n;
    size_t z1_n;
    uint32_t *sa;
    uint32_t *sb;
    uint32_t *z0;
    uint32_t *z2;
    uint32_t *z1;
    size_t mark;
    int phase;
} mpa_kara_frame_t;

static void mpa_add_shifted_u32(uint32_t *dst, size_t dst_n,
                                const uint32_t *src, size_t src_n, size_t shift) {
    size_t i;
    uint64_t carry = 0ULL;
    for (i = 0U; i < src_n && (i + shift) < dst_n; ++i) {
        uint64_t s = (uint64_t)dst[i + shift] + (uint64_t)src[i] + carry;
        dst[i + shift] = (uint32_t)(s & 0xFFFFFFFFULL);
        carry = s >> 32;
    }
    while (carry != 0ULL && (i + shift) < dst_n) {
        uint64_t s = (uint64_t)dst[i + shift] + carry;
        dst[i + shift] = (uint32_t)(s & 0xFFFFFFFFULL);
        carry = s >> 32;
        ++i;
    }
}

int bcir_mpa_mul_karatsuba(const uint32_t *a, size_t na,
                           const uint32_t *b, size_t nb,
                           uint32_t *out, size_t cutoff,
                           bcir_mpa_arena_t *arena) {
    mpa_kara_frame_t stack[48];
    int sp = 0;
    size_t eff_cut = cutoff < 4U ? 4U : cutoff;
    if (!out || (!a && na > 0U) || (!b && nb > 0U) || !arena) {
        return BCIR_MPA_ERR_ARG;
    }
    if (na == 0U || nb == 0U) {
        mpa_zero_u32(out, na + nb);
        return BCIR_MPA_OK;
    }
    stack[0].a = a;
    stack[0].na = na;
    stack[0].b = b;
    stack[0].nb = nb;
    stack[0].out = out;
    stack[0].out_n = na + nb;
    stack[0].phase = 0;
    sp = 1;

    while (sp > 0) {
        mpa_kara_frame_t *f = &stack[sp - 1];
        if (f->phase == 0) {
            size_t nmin = f->na < f->nb ? f->na : f->nb;
            size_t nmax = f->na > f->nb ? f->na : f->nb;
            size_t m = nmax >> 1;
            if (nmin <= eff_cut || f->na <= m || f->nb <= m || sp >= 46) {
                (void)bcir_mpa_mul_schoolbook(f->a, f->na, f->b, f->nb, f->out);
                --sp;
                continue;
            }
            f->m = m;
            f->mark = bcir_mpa_arena_mark(arena);
            f->z0_n = 2U * m;
            f->z2_n = (f->na - m) + (f->nb - m);
            f->sa_n = (m > (f->na - m) ? m : (f->na - m)) + 1U;
            f->sb_n = (m > (f->nb - m) ? m : (f->nb - m)) + 1U;
            f->z1_n = f->sa_n + f->sb_n;

            f->z0 = (uint32_t *)bcir_mpa_arena_alloc(arena, f->z0_n * sizeof(uint32_t), 8U);
            f->z2 = (uint32_t *)bcir_mpa_arena_alloc(arena, f->z2_n * sizeof(uint32_t), 8U);
            f->sa = (uint32_t *)bcir_mpa_arena_alloc(arena, f->sa_n * sizeof(uint32_t), 8U);
            f->sb = (uint32_t *)bcir_mpa_arena_alloc(arena, f->sb_n * sizeof(uint32_t), 8U);
            f->z1 = (uint32_t *)bcir_mpa_arena_alloc(arena, f->z1_n * sizeof(uint32_t), 8U);
            if (!f->z0 || !f->z2 || !f->sa || !f->sb || !f->z1) {
                bcir_mpa_arena_reset(arena, stack[0].mark);
                return BCIR_MPA_ERR_OOM;
            }
            f->sa_n = mpa_add_u32(f->a, m, f->a + m, f->na - m, f->sa);
            f->sb_n = mpa_add_u32(f->b, m, f->b + m, f->nb - m, f->sb);
            f->z1_n = f->sa_n + f->sb_n;

            /* Phase 1: push z0 = a_lo * b_lo */
            f->phase = 1;
            stack[sp].a = f->a;
            stack[sp].na = m;
            stack[sp].b = f->b;
            stack[sp].nb = m;
            stack[sp].out = f->z0;
            stack[sp].out_n = f->z0_n;
            stack[sp].phase = 0;
            ++sp;
        } else if (f->phase == 1) {
            /* Phase 2: push z2 = a_hi * b_hi */
            f->phase = 2;
            stack[sp].a = f->a + f->m;
            stack[sp].na = f->na - f->m;
            stack[sp].b = f->b + f->m;
            stack[sp].nb = f->nb - f->m;
            stack[sp].out = f->z2;
            stack[sp].out_n = f->z2_n;
            stack[sp].phase = 0;
            ++sp;
        } else if (f->phase == 2) {
            /* Phase 3: push z1 = sa * sb */
            f->phase = 3;
            if (f->sa_n == 0U || f->sb_n == 0U) {
                mpa_zero_u32(f->z1, f->z1_n);
            } else {
                stack[sp].a = f->sa;
                stack[sp].na = f->sa_n;
                stack[sp].b = f->sb;
                stack[sp].nb = f->sb_n;
                stack[sp].out = f->z1;
                stack[sp].out_n = f->z1_n;
                stack[sp].phase = 0;
                ++sp;
            }
        } else {
            /* Phase 3 done: combine z1 = z1 - z0 - z2, out = z0 + z1*B^m + z2*B^(2m) */
            size_t z0_t = mpa_trim_u32(f->z0, f->z0_n);
            size_t z2_t = mpa_trim_u32(f->z2, f->z2_n);
            size_t z1_t = mpa_trim_u32(f->z1, f->z1_n);
            if (z0_t > 0U) {
                z1_t = mpa_sub_u32(f->z1, z1_t, f->z0, z0_t, f->z1);
            }
            if (z2_t > 0U) {
                z1_t = mpa_sub_u32(f->z1, z1_t, f->z2, z2_t, f->z1);
            }
            mpa_zero_u32(f->out, f->out_n);
            mpa_add_shifted_u32(f->out, f->out_n, f->z0, z0_t, 0U);
            mpa_add_shifted_u32(f->out, f->out_n, f->z1, z1_t, f->m);
            mpa_add_shifted_u32(f->out, f->out_n, f->z2, z2_t, 2U * f->m);
            bcir_mpa_arena_reset(arena, f->mark);
            --sp;
        }
    }
    return BCIR_MPA_OK;
}

static void mpa_bi_rshift1(bcir_mpa_bigint_t *x) {
    size_t i;
    if (!x || x->len == 0U) {
        return;
    }
    for (i = 0U; i < x->len; ++i) {
        uint32_t carry = (i + 1U < x->len) ? (x->limbs[i + 1U] << 31) : 0U;
        x->limbs[i] = (x->limbs[i] >> 1) | carry;
    }
    x->len = mpa_trim_u32(x->limbs, x->len);
    if (x->len == 0U) {
        x->sign = 0;
    }
}

static int mpa_bi_lshift1(bcir_mpa_bigint_t *x) {
    size_t i;
    uint32_t carry = 0U;
    if (!x || x->len == 0U) {
        return BCIR_MPA_OK;
    }
    for (i = 0U; i < x->len; ++i) {
        uint32_t next_c = x->limbs[i] >> 31;
        x->limbs[i] = (x->limbs[i] << 1) | carry;
        carry = next_c;
    }
    if (carry != 0U) {
        if (x->len >= x->cap) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        x->limbs[x->len] = carry;
        x->len += 1U;
    }
    return BCIR_MPA_OK;
}

static void mpa_bi_divexact_u32(bcir_mpa_bigint_t *x, uint32_t d) {
    size_t qlen = 0U;
    if (!x || x->len == 0U || d == 0U) {
        return;
    }
    (void)mpa_div_u32_word(x->limbs, x->len, d, x->limbs, &qlen);
    x->len = qlen;
    if (qlen == 0U) {
        x->sign = 0;
    }
}

static int mpa_bi_mul_kara(const bcir_mpa_bigint_t *a, const bcir_mpa_bigint_t *b,
                           bcir_mpa_bigint_t *out, size_t cutoff,
                           bcir_mpa_arena_t *arena) {
    int rc;
    size_t need;
    if (a->len == 0U || b->len == 0U || a->sign == 0 || b->sign == 0) {
        bcir_mpa_bi_zero(out);
        return BCIR_MPA_OK;
    }
    need = a->len + b->len;
    if (out->cap < need) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    rc = bcir_mpa_mul_karatsuba(a->limbs, a->len, b->limbs, b->len, out->limbs, cutoff, arena);
    if (rc != BCIR_MPA_OK) {
        return rc;
    }
    out->len = mpa_trim_u32(out->limbs, need);
    out->sign = out->len == 0U ? 0 : (a->sign == b->sign ? 1 : -1);
    return BCIR_MPA_OK;
}

int bcir_mpa_mul_toom3(const uint32_t *a, size_t na,
                       const uint32_t *b, size_t nb,
                       uint32_t *out, size_t cutoff,
                       bcir_mpa_arena_t *arena) {
    size_t nmax;
    size_t m;
    size_t mark;
    size_t pcap;
    size_t rcap;
    bcir_mpa_bigint_t a0, a1, a2, b0, b1, b2;
    bcir_mpa_bigint_t p02, p1, pm1, pm2, q02, q1, qm1, qm2;
    bcir_mpa_bigint_t r0, r1, rm1, rm2, rinf;
    bcir_mpa_bigint_t t1, t2, t3, c1, c2, c3, tmp;
    int rc = BCIR_MPA_OK;

    if (!out || (!a && na > 0U) || (!b && nb > 0U) || !arena) {
        return BCIR_MPA_ERR_ARG;
    }
    if (na == 0U || nb == 0U) {
        mpa_zero_u32(out, na + nb);
        return BCIR_MPA_OK;
    }
    nmax = na > nb ? na : nb;
    m = (nmax + 2U) / 3U;
    if (m < 8U || na <= 2U * m || nb <= 2U * m || nmax < cutoff) {
        return bcir_mpa_mul_karatsuba(a, na, b, nb, out, 16U, arena);
    }

    mark = bcir_mpa_arena_mark(arena);
    pcap = m + 4U;
    rcap = 2U * m + 10U;

    if (bcir_mpa_bi_alloc(&a0, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&a1, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&a2, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&b0, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&b1, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&b2, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&p02, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&p1, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&pm1, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&pm2, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q02, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q1, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&qm1, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&qm2, pcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r0, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r1, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&rm1, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&rm2, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&rinf, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t1, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t2, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t3, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&c1, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&c2, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&c3, rcap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&tmp, rcap, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    mpa_copy_u32(a0.limbs, a, m); a0.len = mpa_trim_u32(a0.limbs, m); a0.sign = a0.len ? 1 : 0;
    mpa_copy_u32(a1.limbs, a + m, m); a1.len = mpa_trim_u32(a1.limbs, m); a1.sign = a1.len ? 1 : 0;
    mpa_copy_u32(a2.limbs, a + 2U * m, na - 2U * m); a2.len = mpa_trim_u32(a2.limbs, na - 2U * m); a2.sign = a2.len ? 1 : 0;

    mpa_copy_u32(b0.limbs, b, m); b0.len = mpa_trim_u32(b0.limbs, m); b0.sign = b0.len ? 1 : 0;
    mpa_copy_u32(b1.limbs, b + m, m); b1.len = mpa_trim_u32(b1.limbs, m); b1.sign = b1.len ? 1 : 0;
    mpa_copy_u32(b2.limbs, b + 2U * m, nb - 2U * m); b2.len = mpa_trim_u32(b2.limbs, nb - 2U * m); b2.sign = b2.len ? 1 : 0;

    /* Evaluate p and q at 0, +1, -1, -2, inf */
    (void)bcir_mpa_bi_add(&a0, &a2, &p02);
    (void)bcir_mpa_bi_add(&p02, &a1, &p1);
    (void)bcir_mpa_bi_sub(&p02, &a1, &pm1);
    (void)bcir_mpa_bi_add(&pm1, &a2, &tmp);
    (void)mpa_bi_lshift1(&tmp);
    (void)bcir_mpa_bi_sub(&tmp, &a0, &pm2);

    (void)bcir_mpa_bi_add(&b0, &b2, &q02);
    (void)bcir_mpa_bi_add(&q02, &b1, &q1);
    (void)bcir_mpa_bi_sub(&q02, &b1, &qm1);
    (void)bcir_mpa_bi_add(&qm1, &b2, &tmp);
    (void)mpa_bi_lshift1(&tmp);
    (void)bcir_mpa_bi_sub(&tmp, &b0, &qm2);

    /* Five balanced sub-multiplications via iterative Karatsuba */
    rc = mpa_bi_mul_kara(&a0, &b0, &r0, 16U, arena);
    if (rc == BCIR_MPA_OK) { rc = mpa_bi_mul_kara(&p1, &q1, &r1, 16U, arena); }
    if (rc == BCIR_MPA_OK) { rc = mpa_bi_mul_kara(&pm1, &qm1, &rm1, 16U, arena); }
    if (rc == BCIR_MPA_OK) { rc = mpa_bi_mul_kara(&pm2, &qm2, &rm2, 16U, arena); }
    if (rc == BCIR_MPA_OK) { rc = mpa_bi_mul_kara(&a2, &b2, &rinf, 16U, arena); }
    if (rc != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return rc;
    }

    /* Bodrato exact interpolation */
    (void)bcir_mpa_bi_sub(&rm2, &r1, &t3);
    mpa_bi_divexact_u32(&t3, 3U);

    (void)bcir_mpa_bi_sub(&r1, &rm1, &t1);
    mpa_bi_rshift1(&t1);

    (void)bcir_mpa_bi_sub(&rm1, &r0, &t2);

    (void)bcir_mpa_bi_sub(&t2, &t3, &c3);
    mpa_bi_rshift1(&c3);
    (void)bcir_mpa_bi_copy(&tmp, &rinf);
    (void)mpa_bi_lshift1(&tmp);
    (void)bcir_mpa_bi_add(&c3, &tmp, &tmp);
    (void)bcir_mpa_bi_copy(&c3, &tmp);

    (void)bcir_mpa_bi_add(&t2, &t1, &tmp);
    (void)bcir_mpa_bi_sub(&tmp, &rinf, &c2);

    (void)bcir_mpa_bi_sub(&t1, &c3, &c1);

    /* Recompose out = r0 + c1*B^m + c2*B^(2m) + c3*B^(3m) + rinf*B^(4m) */
    mpa_zero_u32(out, na + nb);
    mpa_add_shifted_u32(out, na + nb, r0.limbs, r0.len, 0U);
    mpa_add_shifted_u32(out, na + nb, c1.limbs, c1.len, m);
    mpa_add_shifted_u32(out, na + nb, c2.limbs, c2.len, 2U * m);
    mpa_add_shifted_u32(out, na + nb, c3.limbs, c3.len, 3U * m);
    mpa_add_shifted_u32(out, na + nb, rinf.limbs, rinf.len, 4U * m);

    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

/* --------------------------------------------------------------------------
 * L2: Prime-Field Modular Arithmetic & Finite-Field NTT (p < 2^30)
 * -------------------------------------------------------------------------- */

uint32_t bcir_mpa_mod_pow(uint32_t base, uint32_t exp, uint32_t mod) {
    uint64_t res = 1ULL;
    uint64_t b;
    if (mod <= 1U) {
        return 0U;
    }
    b = (uint64_t)(base % mod);
    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            res = (res * b) % (uint64_t)mod;
        }
        b = (b * b) % (uint64_t)mod;
        exp >>= 1;
    }
    return (uint32_t)res;
}

int bcir_mpa_mod_inv(uint32_t a, uint32_t mod, uint32_t *out_inv) {
    int64_t t = 0;
    int64_t newt = 1;
    int64_t r;
    int64_t newr;
    if (!out_inv || mod <= 1U) {
        return BCIR_MPA_ERR_ARG;
    }
    r = (int64_t)mod;
    newr = (int64_t)(a % mod);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        int64_t tmp_r = r - q * newr;
        t = newt;
        newt = tmp_t;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) {
        return BCIR_MPA_ERR_SINGULAR;
    }
    if (t < 0) {
        t += (int64_t)mod;
    }
    *out_inv = (uint32_t)t;
    return BCIR_MPA_OK;
}

int bcir_mpa_ntt_transform_u32(uint32_t *data, size_t n, uint32_t prime,
                               uint32_t prim_root, int inverse) {
    size_t i;
    size_t j;
    size_t len;
    uint64_t p64;
    if (!data || !mpa_is_pow2(n) || prime < 3U || prime >= (1U << 30)) {
        return BCIR_MPA_ERR_ARG;
    }
    if (((prime - 1U) % (uint32_t)n) != 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    p64 = (uint64_t)prime;

    /* Bit-reversal permutation */
    j = 0U;
    for (i = 1U; i < n; ++i) {
        size_t bit = n >> 1;
        while ((j & bit) != 0U) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            uint32_t t = data[i];
            data[i] = data[j];
            data[j] = t;
        }
    }

    for (len = 2U; len <= n; len <<= 1) {
        uint32_t wlen = bcir_mpa_mod_pow(prim_root, (prime - 1U) / (uint32_t)len, prime);
        if (inverse) {
            if (bcir_mpa_mod_inv(wlen, prime, &wlen) != BCIR_MPA_OK) {
                return BCIR_MPA_ERR_SINGULAR;
            }
        }
        for (i = 0U; i < n; i += len) {
            uint64_t w = 1ULL;
            size_t half = len >> 1;
            for (j = 0U; j < half; ++j) {
                uint32_t u = data[i + j];
                uint32_t v = (uint32_t)(((uint64_t)data[i + j + half] * w) % p64);
                uint32_t s = u + v;
                uint32_t d = u >= v ? (u - v) : (u + prime - v);
                if (s >= prime) {
                    s -= prime;
                }
                data[i + j] = s;
                data[i + j + half] = d;
                w = (w * (uint64_t)wlen) % p64;
            }
        }
    }

    if (inverse) {
        uint32_t inv_n = 0U;
        if (bcir_mpa_mod_inv((uint32_t)n, prime, &inv_n) != BCIR_MPA_OK) {
            return BCIR_MPA_ERR_SINGULAR;
        }
        for (i = 0U; i < n; ++i) {
            data[i] = (uint32_t)(((uint64_t)data[i] * (uint64_t)inv_n) % p64);
        }
    }
    return BCIR_MPA_OK;
}

int bcir_mpa_ntt_convolve_modp(const uint32_t *a, size_t na,
                               const uint32_t *b, size_t nb,
                               uint32_t prime, uint32_t prim_root,
                               uint32_t *out, size_t out_n,
                               bcir_mpa_arena_t *arena) {
    size_t n = 1U;
    size_t mark;
    uint32_t *fa;
    uint32_t *fb;
    size_t i;
    int rc;
    if (!a || !b || !out || !arena || na == 0U || nb == 0U || out_n == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    while (n < na + nb - 1U) {
        if (n >= (1U << 23)) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        n <<= 1;
    }
    mark = bcir_mpa_arena_mark(arena);
    fa = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    fb = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    if (!fa || !fb) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }
    for (i = 0U; i < n; ++i) {
        fa[i] = i < na ? (a[i] % prime) : 0U;
        fb[i] = i < nb ? (b[i] % prime) : 0U;
    }
    rc = bcir_mpa_ntt_transform_u32(fa, n, prime, prim_root, 0);
    if (rc == BCIR_MPA_OK) { rc = bcir_mpa_ntt_transform_u32(fb, n, prime, prim_root, 0); }
    if (rc == BCIR_MPA_OK) {
        for (i = 0U; i < n; ++i) {
            fa[i] = (uint32_t)(((uint64_t)fa[i] * (uint64_t)fb[i]) % (uint64_t)prime);
        }
        rc = bcir_mpa_ntt_transform_u32(fa, n, prime, prim_root, 1);
    }
    if (rc == BCIR_MPA_OK) {
        for (i = 0U; i < out_n; ++i) {
            out[i] = i < n ? fa[i] : 0U;
        }
    }
    bcir_mpa_arena_reset(arena, mark);
    return rc;
}

/* 3-Prime Garner CRT + 16-bit digit carry propagation integer multiplication */
int bcir_mpa_mul_ntt_crt(const uint32_t *a, size_t na,
                         const uint32_t *b, size_t nb,
                         uint32_t *out, bcir_mpa_arena_t *arena) {
    size_t da;
    size_t db;
    size_t d_tot;
    size_t n = 1U;
    size_t mark;
    uint32_t *xa;
    uint32_t *xb;
    uint32_t *c1;
    uint32_t *c2;
    uint32_t *c3;
    uint32_t inv_p1_p2 = 0U;
    uint32_t inv_p1p2_p3 = 0U;
    uint64_t p1p2;
    uint64_t carry_lo = 0ULL;
    uint64_t carry_hi = 0ULL;
    size_t i;
    int rc;

    if (!out || (!a && na > 0U) || (!b && nb > 0U) || !arena) {
        return BCIR_MPA_ERR_ARG;
    }
    if (na == 0U || nb == 0U) {
        mpa_zero_u32(out, na + nb);
        return BCIR_MPA_OK;
    }
    da = na * 2U;
    db = nb * 2U;
    d_tot = da + db;
    while (n < d_tot) {
        if (n >= (1U << 23)) {
            return BCIR_MPA_ERR_OVERFLOW;
        }
        n <<= 1;
    }

    (void)bcir_mpa_mod_inv(BCIR_MPA_NTT_P1 % BCIR_MPA_NTT_P2, BCIR_MPA_NTT_P2, &inv_p1_p2);
    p1p2 = (uint64_t)BCIR_MPA_NTT_P1 * (uint64_t)BCIR_MPA_NTT_P2;
    (void)bcir_mpa_mod_inv((uint32_t)(p1p2 % (uint64_t)BCIR_MPA_NTT_P3), BCIR_MPA_NTT_P3, &inv_p1p2_p3);

    mark = bcir_mpa_arena_mark(arena);
    xa = (uint32_t *)bcir_mpa_arena_alloc(arena, da * sizeof(uint32_t), 8U);
    xb = (uint32_t *)bcir_mpa_arena_alloc(arena, db * sizeof(uint32_t), 8U);
    c1 = (uint32_t *)bcir_mpa_arena_alloc(arena, d_tot * sizeof(uint32_t), 8U);
    c2 = (uint32_t *)bcir_mpa_arena_alloc(arena, d_tot * sizeof(uint32_t), 8U);
    c3 = (uint32_t *)bcir_mpa_arena_alloc(arena, d_tot * sizeof(uint32_t), 8U);
    if (!xa || !xb || !c1 || !c2 || !c3) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    for (i = 0U; i < na; ++i) {
        xa[2U * i] = a[i] & 0xFFFFU;
        xa[2U * i + 1U] = a[i] >> 16;
    }
    for (i = 0U; i < nb; ++i) {
        xb[2U * i] = b[i] & 0xFFFFU;
        xb[2U * i + 1U] = b[i] >> 16;
    }

    rc = bcir_mpa_ntt_convolve_modp(xa, da, xb, db, BCIR_MPA_NTT_P1, 3U, c1, d_tot, arena);
    if (rc == BCIR_MPA_OK) {
        rc = bcir_mpa_ntt_convolve_modp(xa, da, xb, db, BCIR_MPA_NTT_P2, 3U, c2, d_tot, arena);
    }
    if (rc == BCIR_MPA_OK) {
        rc = bcir_mpa_ntt_convolve_modp(xa, da, xb, db, BCIR_MPA_NTT_P3, 3U, c3, d_tot, arena);
    }
    if (rc != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return rc;
    }

    mpa_zero_u32(out, na + nb);
    for (i = 0U; i < d_tot; ++i) {
        uint32_t v1 = c1[i];
        uint32_t r2 = c2[i];
        uint32_t v1_m2 = v1 % BCIR_MPA_NTT_P2;
        uint32_t d2 = r2 >= v1_m2 ? (r2 - v1_m2) : (r2 + BCIR_MPA_NTT_P2 - v1_m2);
        uint32_t v2 = (uint32_t)(((uint64_t)d2 * (uint64_t)inv_p1_p2) % (uint64_t)BCIR_MPA_NTT_P2);
        uint64_t t12 = (uint64_t)v1 + (uint64_t)v2 * (uint64_t)BCIR_MPA_NTT_P1;

        uint32_t r3 = c3[i];
        uint32_t t12_m3 = (uint32_t)(t12 % (uint64_t)BCIR_MPA_NTT_P3);
        uint32_t d3 = r3 >= t12_m3 ? (r3 - t12_m3) : (r3 + BCIR_MPA_NTT_P3 - t12_m3);
        uint32_t v3 = (uint32_t)(((uint64_t)d3 * (uint64_t)inv_p1p2_p3) % (uint64_t)BCIR_MPA_NTT_P3);

        uint64_t chi = 0ULL;
        uint64_t clo = 0ULL;
        uint64_t old_lo;
        uint32_t dig;
        mpa_u64_mul((uint64_t)v3, p1p2, &chi, &clo);
        clo += t12;
        if (clo < t12) {
            chi += 1ULL;
        }
        old_lo = carry_lo;
        carry_lo += clo;
        if (carry_lo < old_lo) {
            carry_hi += 1ULL;
        }
        carry_hi += chi;

        dig = (uint32_t)(carry_lo & 0xFFFFULL);
        if ((i & 1U) == 0U) {
            out[i >> 1] = dig;
        } else {
            out[i >> 1] |= (dig << 16);
        }
        carry_lo = (carry_lo >> 16) | (carry_hi << 48);
        carry_hi >>= 16;
    }

    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

/* Exact length-n cyclic convolution of int64 sequences via 3-prime NTT+CRT */
int bcir_mpa_ntt_cyclic_convolve_exact_i64(const int64_t *a, const int64_t *b,
                                           size_t n, int64_t *out,
                                           bcir_mpa_arena_t *arena) {
    size_t mark;
    uint32_t *fa;
    uint32_t *fb;
    uint32_t *res[3];
    uint32_t primes[3];
    uint32_t inv_p1_p2 = 0U;
    uint32_t inv_p1p2_p3 = 0U;
    uint64_t p1p2;
    uint64_t m_hi = 0ULL;
    uint64_t m_lo = 0ULL;
    uint64_t half_hi;
    uint64_t half_lo;
    uint64_t max_a = 0ULL;
    uint64_t max_b = 0ULL;
    uint64_t prod_hi = 0ULL;
    uint64_t prod_lo = 0ULL;
    uint64_t bnd_hi = 0ULL;
    uint64_t bnd_lo = 0ULL;
    uint64_t lo_carry = 0ULL;
    uint64_t hi_overflow = 0ULL;
    size_t k;
    size_t i;
    int rc = BCIR_MPA_OK;

    if (!a || !b || !out || !arena || !mpa_is_pow2(n) || n > (1U << 23)) {
        return BCIR_MPA_ERR_ARG;
    }
    primes[0] = BCIR_MPA_NTT_P1;
    primes[1] = BCIR_MPA_NTT_P2;
    primes[2] = BCIR_MPA_NTT_P3;
    (void)bcir_mpa_mod_inv(primes[0] % primes[1], primes[1], &inv_p1_p2);
    p1p2 = (uint64_t)primes[0] * (uint64_t)primes[1];
    (void)bcir_mpa_mod_inv((uint32_t)(p1p2 % (uint64_t)primes[2]), primes[2], &inv_p1p2_p3);
    mpa_u64_mul(p1p2, (uint64_t)primes[2], &m_hi, &m_lo);
    half_lo = (m_lo >> 1) | (m_hi << 63);
    half_hi = m_hi >> 1;

    /* Overflow-safe 128-bit pre-check: n * max(|a|) * max(|b|) <= (P1*P2*P3 - 1) / 2
     * Prevents silent modular aliasing when exact convolution exceeds the 3-prime CRT range. */
    for (i = 0U; i < n; ++i) {
        uint64_t aa = a[i] < 0 ? (uint64_t)(-(a[i] + 1)) + 1ULL : (uint64_t)a[i];
        uint64_t bb = b[i] < 0 ? (uint64_t)(-(b[i] + 1)) + 1ULL : (uint64_t)b[i];
        if (aa > max_a) { max_a = aa; }
        if (bb > max_b) { max_b = bb; }
    }
    mpa_u64_mul(max_a, max_b, &prod_hi, &prod_lo);
    mpa_u64_mul(prod_lo, (uint64_t)n, &lo_carry, &bnd_lo);
    mpa_u64_mul(prod_hi, (uint64_t)n, &hi_overflow, &bnd_hi);
    bnd_hi += lo_carry;
    if (bnd_hi < lo_carry) {
        hi_overflow += 1ULL;
    }
    if (hi_overflow != 0ULL || bnd_hi > half_hi || (bnd_hi == half_hi && bnd_lo > half_lo)) {
        return BCIR_MPA_ERR_OVERFLOW;
    }

    mark = bcir_mpa_arena_mark(arena);
    fa = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    fb = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    res[0] = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    res[1] = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    res[2] = (uint32_t *)bcir_mpa_arena_alloc(arena, n * sizeof(uint32_t), 8U);
    if (!fa || !fb || !res[0] || !res[1] || !res[2]) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    for (k = 0U; k < 3U; ++k) {
        uint32_t p = primes[k];
        for (i = 0U; i < n; ++i) {
            fa[i] = mpa_i64_mod_u32(a[i], p);
            fb[i] = mpa_i64_mod_u32(b[i], p);
        }
        rc = bcir_mpa_ntt_transform_u32(fa, n, p, 3U, 0);
        if (rc == BCIR_MPA_OK) { rc = bcir_mpa_ntt_transform_u32(fb, n, p, 3U, 0); }
        if (rc == BCIR_MPA_OK) {
            for (i = 0U; i < n; ++i) {
                fa[i] = (uint32_t)(((uint64_t)fa[i] * (uint64_t)fb[i]) % (uint64_t)p);
            }
            rc = bcir_mpa_ntt_transform_u32(fa, n, p, 3U, 1);
        }
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        mpa_copy_u32(res[k], fa, n);
    }

    for (i = 0U; i < n; ++i) {
        uint32_t v1 = res[0][i];
        uint32_t r2 = res[1][i];
        uint32_t v1_m2 = v1 % primes[1];
        uint32_t d2 = r2 >= v1_m2 ? (r2 - v1_m2) : (r2 + primes[1] - v1_m2);
        uint32_t v2 = (uint32_t)(((uint64_t)d2 * (uint64_t)inv_p1_p2) % (uint64_t)primes[1]);
        uint64_t t12 = (uint64_t)v1 + (uint64_t)v2 * (uint64_t)primes[0];

        uint32_t r3 = res[2][i];
        uint32_t t12_m3 = (uint32_t)(t12 % (uint64_t)primes[2]);
        uint32_t d3 = r3 >= t12_m3 ? (r3 - t12_m3) : (r3 + primes[2] - t12_m3);
        uint32_t v3 = (uint32_t)(((uint64_t)d3 * (uint64_t)inv_p1p2_p3) % (uint64_t)primes[2]);

        uint64_t chi = 0ULL;
        uint64_t clo = 0ULL;
        mpa_u64_mul((uint64_t)v3, p1p2, &chi, &clo);
        clo += t12;
        if (clo < t12) {
            chi += 1ULL;
        }

        if (chi > half_hi || (chi == half_hi && clo > half_lo)) {
            /* Negative centered value: mag = M - val */
            uint64_t mag_hi = m_hi - chi;
            uint64_t mag_lo;
            if (m_lo >= clo) {
                mag_lo = m_lo - clo;
            } else {
                mag_lo = m_lo - clo;
                mag_hi -= 1ULL;
            }
            if (mag_hi != 0ULL || mag_lo > 0x7FFFFFFFFFFFFFFFULL) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_OVERFLOW;
            }
            out[i] = -(int64_t)mag_lo;
        } else {
            if (chi != 0ULL || clo > 0x7FFFFFFFFFFFFFFFULL) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_OVERFLOW;
            }
            out[i] = (int64_t)clo;
        }
    }

    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

/* --------------------------------------------------------------------------
 * L2: MPA-2 CRT & Farey Rational Reconstruction (i64 & Multi-Limb)
 * -------------------------------------------------------------------------- */

static uint64_t mpa_gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

int bcir_mpa_crt_u64(uint64_t r1, uint64_t m1, uint64_t r2, uint64_t m2,
                     uint64_t *out_r, uint64_t *out_m) {
    uint64_t hi = 0ULL;
    uint64_t lo = 0ULL;
    uint32_t inv = 0U;
    uint64_t diff;
    uint64_t k;
    if (!out_r || !out_m || m1 < 2ULL || m2 < 2ULL || m2 > 0x7FFFFFFFULL) {
        return BCIR_MPA_ERR_ARG;
    }
    if (mpa_gcd_u64(m1, m2) != 1ULL) {
        return BCIR_MPA_ERR_SINGULAR;
    }
    mpa_u64_mul(m1, m2, &hi, &lo);
    if (hi != 0ULL) {
        return BCIR_MPA_ERR_OVERFLOW;
    }
    r1 %= m1;
    r2 %= m2;
    if (bcir_mpa_mod_inv((uint32_t)(m1 % m2), (uint32_t)m2, &inv) != BCIR_MPA_OK) {
        return BCIR_MPA_ERR_SINGULAR;
    }
    {
        uint64_t r1_m2 = r1 % m2;
        diff = r2 >= r1_m2 ? (r2 - r1_m2) : (r2 + m2 - r1_m2);
    }
    k = (diff * (uint64_t)inv) % m2;
    *out_r = r1 + k * m1;
    *out_m = lo;
    return BCIR_MPA_OK;
}

int bcir_mpa_farey_reconstruct_i64(uint64_t r, uint64_t M,
                                   int64_t num_bound, int64_t den_bound,
                                   int64_t *out_num, int64_t *out_den) {
    int64_t r0;
    int64_t r1;
    int64_t t0;
    int64_t t1;
    if (!out_num || !out_den || M < 2ULL || M > 0x7FFFFFFFFFFFFFFFULL ||
        num_bound < 0 || den_bound < 1) {
        return BCIR_MPA_ERR_ARG;
    }
    r0 = (int64_t)M;
    r1 = (int64_t)(r % M);
    t0 = 0;
    t1 = 1;
    while (r1 > num_bound) {
        int64_t q = r0 / r1;
        int64_t r2 = r0 - q * r1;
        int64_t t2 = t0 - q * t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
    }
    if (t1 < 0) {
        r1 = -r1;
        t1 = -t1;
    }
    if (t1 < 1 || t1 > den_bound) {
        return BCIR_MPA_ERR_RECONSTRUCT;
    }
    {
        uint64_t abs_n = r1 < 0 ? (uint64_t)(-r1) : (uint64_t)r1;
        if (mpa_gcd_u64(abs_n, (uint64_t)t1) != 1ULL) {
            return BCIR_MPA_ERR_RECONSTRUCT;
        }
    }
    *out_num = r1;
    *out_den = t1;
    return BCIR_MPA_OK;
}

/* Exact floor(sqrt(x)) for nonnegative multi-limb integer */
static int mpa_bi_isqrt(const bcir_mpa_bigint_t *x, bcir_mpa_bigint_t *out,
                        bcir_mpa_arena_t *arena) {
    size_t bits;
    size_t half_bits;
    size_t mark;
    bcir_mpa_bigint_t cur;
    bcir_mpa_bigint_t q;
    bcir_mpa_bigint_t nxt;
    int rc;
    if (x->len == 0U || x->sign <= 0) {
        bcir_mpa_bi_zero(out);
        return BCIR_MPA_OK;
    }
    bits = (x->len - 1U) * 32U + (32U - mpa_clz32(x->limbs[x->len - 1U]));
    half_bits = (bits + 1U) >> 1;
    mark = bcir_mpa_arena_mark(arena);
    if (bcir_mpa_bi_alloc(&cur, x->len + 2U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q, x->len + 2U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&nxt, x->len + 2U, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }
    /* Initial overestimate cur = 2^half_bits */
    {
        size_t limb_i = half_bits >> 5;
        uint32_t bit_i = (uint32_t)(half_bits & 31U);
        mpa_zero_u32(cur.limbs, limb_i + 1U);
        cur.limbs[limb_i] = 1U << bit_i;
        cur.len = limb_i + 1U;
        cur.sign = 1;
    }
    for (;;) {
        rc = bcir_mpa_bi_divmod(x, &cur, &q, NULL, arena);
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        rc = bcir_mpa_bi_add(&cur, &q, &nxt);
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        mpa_bi_rshift1(&nxt);
        if (bcir_mpa_bi_cmp(&nxt, &cur) >= 0) {
            break;
        }
        (void)bcir_mpa_bi_copy(&cur, &nxt);
    }
    rc = bcir_mpa_bi_copy(out, &cur);
    bcir_mpa_arena_reset(arena, mark);
    return rc;
}

int bcir_mpa_bi_farey_reconstruct(const bcir_mpa_bigint_t *r,
                                  const bcir_mpa_bigint_t *M,
                                  bcir_mpa_bigint_t *out_num,
                                  bcir_mpa_bigint_t *out_den,
                                  bcir_mpa_arena_t *arena) {
    size_t cap;
    size_t mark;
    bcir_mpa_bigint_t bound;
    bcir_mpa_bigint_t half_m;
    bcir_mpa_bigint_t one;
    bcir_mpa_bigint_t r0, r1, r2, t0, t1, t2, q, prod, g;
    int rc;

    if (!r || !M || !out_num || !out_den || !arena || M->sign <= 0 || M->len == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    cap = M->len + 4U;
    mark = bcir_mpa_arena_mark(arena);
    if (bcir_mpa_bi_alloc(&bound, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&half_m, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&one, 2U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r0, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r1, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r2, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t0, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t1, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t2, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&prod, 2U * cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&g, cap, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    (void)bcir_mpa_bi_set_u64(&one, 1ULL);
    (void)bcir_mpa_bi_sub(M, &one, &half_m);
    mpa_bi_rshift1(&half_m);
    rc = mpa_bi_isqrt(&half_m, &bound, arena);
    if (rc != BCIR_MPA_OK || bound.len == 0U) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_RECONSTRUCT;
    }

    (void)bcir_mpa_bi_copy(&r0, M);
    rc = bcir_mpa_bi_divmod(r, M, NULL, &r1, arena);
    if (rc != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return rc;
    }
    if (r1.sign < 0) {
        (void)bcir_mpa_bi_add(&r1, M, &r2);
        (void)bcir_mpa_bi_copy(&r1, &r2);
    }
    bcir_mpa_bi_zero(&t0);
    (void)bcir_mpa_bi_set_u64(&t1, 1ULL);

    while (bcir_mpa_bi_cmp(&r1, &bound) > 0) {
        rc = bcir_mpa_bi_divmod(&r0, &r1, &q, &r2, arena);
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        rc = bcir_mpa_bi_mul(&q, &t1, &prod);
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        rc = bcir_mpa_bi_sub(&t0, &prod, &t2);
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }
        (void)bcir_mpa_bi_copy(&r0, &r1);
        (void)bcir_mpa_bi_copy(&r1, &r2);
        (void)bcir_mpa_bi_copy(&t0, &t1);
        (void)bcir_mpa_bi_copy(&t1, &t2);
    }

    if (t1.sign < 0) {
        t1.sign = 1;
        if (r1.len > 0U) {
            r1.sign = -r1.sign;
        }
    }
    if (t1.len == 0U || t1.sign <= 0 || bcir_mpa_bi_cmp(&t1, &bound) > 0) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_RECONSTRUCT;
    }
    rc = bcir_mpa_bi_gcd(&r1, &t1, &g, arena);
    if (rc != BCIR_MPA_OK || !bcir_mpa_bi_is_one(&g)) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_RECONSTRUCT;
    }

    rc = bcir_mpa_bi_copy(out_num, &r1);
    if (rc == BCIR_MPA_OK) {
        rc = bcir_mpa_bi_copy(out_den, &t1);
    }
    bcir_mpa_arena_reset(arena, mark);
    return rc;
}

/* --------------------------------------------------------------------------
 * L4: MPA-3 Exact Linear Algebra (Mod-LU, Bareiss, Multi-Prime CRT, Dixon)
 * -------------------------------------------------------------------------- */

int bcir_mpa_mod_lu_solve_u32(uint32_t n, const uint32_t *A_mod,
                              const uint32_t *b_mod, uint32_t prime,
                              uint32_t *x_out, uint32_t *det_out,
                              bcir_mpa_arena_t *arena) {
    size_t mark;
    uint32_t *M;
    uint32_t *rhs;
    uint64_t p64;
    uint32_t det = 1U;
    uint32_t col;
    uint32_t row;
    uint32_t c;
    if (!A_mod || !b_mod || !x_out || !arena || n == 0U || prime < 2U || prime >= (1U << 30)) {
        return BCIR_MPA_ERR_ARG;
    }
    p64 = (uint64_t)prime;
    mark = bcir_mpa_arena_mark(arena);
    M = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * (size_t)n * sizeof(uint32_t), 8U);
    rhs = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(uint32_t), 8U);
    if (!M || !rhs) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }
    for (row = 0U; row < n; ++row) {
        rhs[row] = b_mod[row] % prime;
        for (col = 0U; col < n; ++col) {
            M[(size_t)row * n + col] = A_mod[(size_t)row * n + col] % prime;
        }
    }

    for (col = 0U; col < n; ++col) {
        uint32_t piv = col;
        uint32_t piv_val;
        uint32_t inv_piv = 0U;
        while (piv < n && M[(size_t)piv * n + col] == 0U) {
            ++piv;
        }
        if (piv == n) {
            if (det_out) { *det_out = 0U; }
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_SINGULAR;
        }
        if (piv != col) {
            uint32_t tb = rhs[col];
            rhs[col] = rhs[piv];
            rhs[piv] = tb;
            for (c = col; c < n; ++c) {
                uint32_t t = M[(size_t)col * n + c];
                M[(size_t)col * n + c] = M[(size_t)piv * n + c];
                M[(size_t)piv * n + c] = t;
            }
            if (det != 0U) {
                det = prime - det;
            }
        }
        piv_val = M[(size_t)col * n + col];
        det = (uint32_t)(((uint64_t)det * (uint64_t)piv_val) % p64);
        if (bcir_mpa_mod_inv(piv_val, prime, &inv_piv) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_SINGULAR;
        }
        for (row = col + 1U; row < n; ++row) {
            uint32_t lead = M[(size_t)row * n + col];
            uint64_t factor;
            uint32_t sub_b;
            if (lead == 0U) {
                continue;
            }
            factor = ((uint64_t)lead * (uint64_t)inv_piv) % p64;
            M[(size_t)row * n + col] = 0U;
            for (c = col + 1U; c < n; ++c) {
                uint32_t cur = M[(size_t)row * n + c];
                uint32_t sub = (uint32_t)((factor * (uint64_t)M[(size_t)col * n + c]) % p64);
                M[(size_t)row * n + c] = cur >= sub ? (cur - sub) : (cur + prime - sub);
            }
            sub_b = (uint32_t)((factor * (uint64_t)rhs[col]) % p64);
            rhs[row] = rhs[row] >= sub_b ? (rhs[row] - sub_b) : (rhs[row] + prime - sub_b);
        }
    }

    /* Back-substitution */
    row = n;
    while (row > 0U) {
        uint64_t acc = 0ULL;
        uint32_t inv_diag = 0U;
        uint32_t rhs_v;
        uint32_t acc_m;
        uint32_t diff;
        --row;
        for (c = row + 1U; c < n; ++c) {
            acc += (uint64_t)M[(size_t)row * n + c] * (uint64_t)x_out[c];
            if ((c & 7U) == 7U) {
                acc %= p64;
            }
        }
        acc_m = (uint32_t)(acc % p64);
        rhs_v = rhs[row];
        diff = rhs_v >= acc_m ? (rhs_v - acc_m) : (rhs_v + prime - acc_m);
        (void)bcir_mpa_mod_inv(M[(size_t)row * n + row], prime, &inv_diag);
        x_out[row] = (uint32_t)(((uint64_t)diff * (uint64_t)inv_diag) % p64);
    }

    if (det_out) {
        *det_out = det;
    }
    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

int bcir_mpa_verify_rational_solution(uint32_t n, const int64_t *A,
                                      const int64_t *b,
                                      const bcir_mpa_bigint_t *x_num,
                                      const bcir_mpa_bigint_t *x_den,
                                      bcir_mpa_arena_t *arena) {
    size_t max_l = 2U;
    size_t cap_d;
    size_t cap_s;
    size_t mark;
    uint32_t i;
    uint32_t j;
    bcir_mpa_bigint_t lcm_d;
    bcir_mpa_bigint_t g;
    bcir_mpa_bigint_t q;
    bcir_mpa_bigint_t prod;
    bcir_mpa_bigint_t aij;
    bcir_mpa_bigint_t acc;
    bcir_mpa_bigint_t rhs_s;
    bcir_mpa_bigint_t *y;

    if (!A || !b || !x_num || !x_den || !arena || n == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    for (j = 0U; j < n; ++j) {
        if (x_den[j].sign <= 0 || x_den[j].len == 0U) {
            return BCIR_MPA_ERR_VERIFY;
        }
        if (x_num[j].len > max_l) { max_l = x_num[j].len; }
        if (x_den[j].len > max_l) { max_l = x_den[j].len; }
    }
    cap_d = max_l * (size_t)n + 8U;
    cap_s = cap_d + max_l + 8U;
    mark = bcir_mpa_arena_mark(arena);
    y = (bcir_mpa_bigint_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(bcir_mpa_bigint_t), 8U);
    if (!y ||
        bcir_mpa_bi_alloc(&lcm_d, cap_d, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&g, cap_d, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q, cap_d, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&prod, cap_s, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&aij, 4U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&acc, cap_s, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&rhs_s, cap_s, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    (void)bcir_mpa_bi_set_u64(&lcm_d, 1ULL);
    for (j = 0U; j < n; ++j) {
        if (bcir_mpa_bi_gcd(&lcm_d, &x_den[j], &g, arena) != BCIR_MPA_OK ||
            bcir_mpa_bi_divmod(&lcm_d, &g, &q, NULL, arena) != BCIR_MPA_OK ||
            bcir_mpa_bi_mul(&q, &x_den[j], &prod) != BCIR_MPA_OK ||
            bcir_mpa_bi_copy(&lcm_d, &prod) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
    }

    for (j = 0U; j < n; ++j) {
        if (bcir_mpa_bi_alloc(&y[j], cap_s, arena) != BCIR_MPA_OK ||
            bcir_mpa_bi_divmod(&lcm_d, &x_den[j], &q, NULL, arena) != BCIR_MPA_OK ||
            bcir_mpa_bi_mul(&x_num[j], &q, &y[j]) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
    }

    for (i = 0U; i < n; ++i) {
        bcir_mpa_bi_zero(&acc);
        for (j = 0U; j < n; ++j) {
            int64_t aval = A[(size_t)i * n + j];
            if (aval == 0 || y[j].len == 0U) {
                continue;
            }
            (void)bcir_mpa_bi_set_i64(&aij, aval);
            if (bcir_mpa_bi_mul(&aij, &y[j], &prod) != BCIR_MPA_OK ||
                bcir_mpa_bi_add(&acc, &prod, &rhs_s) != BCIR_MPA_OK ||
                bcir_mpa_bi_copy(&acc, &rhs_s) != BCIR_MPA_OK) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_OVERFLOW;
            }
        }
        (void)bcir_mpa_bi_set_i64(&aij, b[i]);
        if (bcir_mpa_bi_mul(&aij, &lcm_d, &rhs_s) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
        if (bcir_mpa_bi_cmp(&acc, &rhs_s) != 0) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_VERIFY;
        }
    }

    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

int bcir_mpa_solve_bareiss_exact(uint32_t n, const int64_t *A,
                                 const int64_t *b,
                                 bcir_mpa_bigint_t *x_num,
                                 bcir_mpa_bigint_t *x_den,
                                 bcir_mpa_arena_t *arena) {
    size_t max_cap = 4U;
    size_t mark;
    uint32_t cols;
    uint32_t i;
    uint32_t j;
    uint32_t k;
    bcir_mpa_bigint_t *M;
    uint32_t *row_idx;
    bcir_mpa_bigint_t prev_piv;
    bcir_mpa_bigint_t t1, t2, diff, q, r;
    bcir_mpa_bigint_t *y;
    bcir_mpa_bigint_t D, g;
    int rc;

    if (!A || !b || !x_num || !x_den || !arena || n == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    /* Hadamard bound cap: each minor fits well inside 2*n + 8 limbs for 64-bit entries */
    max_cap = (size_t)n * 2U + 12U;
    cols = n + 1U;
    mark = bcir_mpa_arena_mark(arena);

    M = (bcir_mpa_bigint_t *)bcir_mpa_arena_alloc(
        arena, (size_t)n * (size_t)cols * sizeof(bcir_mpa_bigint_t), 8U);
    row_idx = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(uint32_t), 8U);
    y = (bcir_mpa_bigint_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(bcir_mpa_bigint_t), 8U);
    if (!M || !row_idx || !y ||
        bcir_mpa_bi_alloc(&prev_piv, max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t1, 2U * max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&t2, 2U * max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&diff, 2U * max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q, 2U * max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r, max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&D, max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&g, max_cap, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    for (i = 0U; i < n; ++i) {
        row_idx[i] = i;
        if (bcir_mpa_bi_alloc(&y[i], max_cap + 4U, arena) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OOM;
        }
        for (j = 0U; j < cols; ++j) {
            bcir_mpa_bigint_t *cell = &M[(size_t)i * cols + j];
            if (bcir_mpa_bi_alloc(cell, max_cap, arena) != BCIR_MPA_OK) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_OOM;
            }
            (void)bcir_mpa_bi_set_i64(cell, j < n ? A[(size_t)i * n + j] : b[i]);
        }
    }

    (void)bcir_mpa_bi_set_u64(&prev_piv, 1ULL);
    for (k = 0U; k < n; ++k) {
        uint32_t piv = k;
        uint32_t rk;
        bcir_mpa_bigint_t *pcell;
        while (piv < n && M[(size_t)row_idx[piv] * cols + k].len == 0U) {
            ++piv;
        }
        if (piv == n) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_SINGULAR;
        }
        if (piv != k) {
            uint32_t tmp_r = row_idx[k];
            row_idx[k] = row_idx[piv];
            row_idx[piv] = tmp_r;
        }
        rk = row_idx[k];
        pcell = &M[(size_t)rk * cols + k];

        for (i = k + 1U; i < n; ++i) {
            uint32_t ri = row_idx[i];
            bcir_mpa_bigint_t *mik = &M[(size_t)ri * cols + k];
            for (j = k + 1U; j < cols; ++j) {
                bcir_mpa_bigint_t *mij = &M[(size_t)ri * cols + j];
                bcir_mpa_bigint_t *mkj = &M[(size_t)rk * cols + j];
                if (bcir_mpa_bi_mul(pcell, mij, &t1) != BCIR_MPA_OK ||
                    bcir_mpa_bi_mul(mik, mkj, &t2) != BCIR_MPA_OK ||
                    bcir_mpa_bi_sub(&t1, &t2, &diff) != BCIR_MPA_OK) {
                    bcir_mpa_arena_reset(arena, mark);
                    return BCIR_MPA_ERR_OVERFLOW;
                }
                if (k > 0U) {
                    rc = bcir_mpa_bi_divmod(&diff, &prev_piv, &q, &r, arena);
                    if (rc != BCIR_MPA_OK || r.len != 0U) {
                        bcir_mpa_arena_reset(arena, mark);
                        return BCIR_MPA_ERR_VERIFY;
                    }
                    rc = bcir_mpa_bi_copy(mij, &q);
                } else {
                    rc = bcir_mpa_bi_copy(mij, &diff);
                }
                if (rc != BCIR_MPA_OK) {
                    bcir_mpa_arena_reset(arena, mark);
                    return rc;
                }
            }
            bcir_mpa_bi_zero(mik);
        }
        (void)bcir_mpa_bi_copy(&prev_piv, pcell);
    }

    /* Exact Cramer-scaled integer back-substitution: y_i = D * x_i where D = M[n-1, n-1] */
    (void)bcir_mpa_bi_copy(&D, &M[(size_t)row_idx[n - 1U] * cols + (n - 1U)]);
    i = n;
    while (i > 0U) {
        uint32_t ri;
        bcir_mpa_bigint_t *diag;
        --i;
        ri = row_idx[i];
        diag = &M[(size_t)ri * cols + i];
        if (bcir_mpa_bi_mul(&D, &M[(size_t)ri * cols + n], &diff) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
        for (j = i + 1U; j < n; ++j) {
            if (bcir_mpa_bi_mul(&M[(size_t)ri * cols + j], &y[j], &t1) != BCIR_MPA_OK ||
                bcir_mpa_bi_sub(&diff, &t1, &t2) != BCIR_MPA_OK ||
                bcir_mpa_bi_copy(&diff, &t2) != BCIR_MPA_OK) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_OVERFLOW;
            }
        }
        rc = bcir_mpa_bi_divmod(&diff, diag, &q, &r, arena);
        if (rc != BCIR_MPA_OK || r.len != 0U) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_VERIFY;
        }
        if (bcir_mpa_bi_copy(&y[i], &q) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
    }

    /* Normalize sign of D > 0 and reduce each (y_i / D) by gcd */
    if (D.sign < 0) {
        D.sign = 1;
        for (i = 0U; i < n; ++i) {
            if (y[i].len > 0U) {
                y[i].sign = -y[i].sign;
            }
        }
    }
    for (i = 0U; i < n; ++i) {
        if (y[i].len == 0U) {
            bcir_mpa_bi_zero(&x_num[i]);
            (void)bcir_mpa_bi_set_u64(&x_den[i], 1ULL);
            continue;
        }
        rc = bcir_mpa_bi_gcd(&y[i], &D, &g, arena);
        if (rc != BCIR_MPA_OK ||
            bcir_mpa_bi_divmod(&y[i], &g, &x_num[i], NULL, arena) != BCIR_MPA_OK ||
            bcir_mpa_bi_divmod(&D, &g, &x_den[i], NULL, arena) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
    }

    bcir_mpa_arena_reset(arena, mark);
    return bcir_mpa_verify_rational_solution(n, A, b, x_num, x_den, arena);
}

int bcir_mpa_solve_multimodular_exact(uint32_t n, const int64_t *A,
                                      const int64_t *b,
                                      const uint32_t *primes, size_t n_primes,
                                      bcir_mpa_bigint_t *x_num,
                                      bcir_mpa_bigint_t *x_den,
                                      size_t *out_primes_used,
                                      size_t *out_unlucky_skipped,
                                      bcir_mpa_arena_t *arena) {
    size_t mark;
    size_t max_cap;
    uint32_t *x_mod;
    bcir_mpa_bigint_t *R;
    bcir_mpa_bigint_t M;
    bcir_mpa_bigint_t tmp;
    bcir_mpa_bigint_t k_bi;
    size_t pi;
    size_t used = 0U;
    size_t unlucky = 0U;
    uint32_t i;
    int solved = 0;

    if (!A || !b || !primes || n_primes == 0U || !x_num || !x_den || !arena || n == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    max_cap = n_primes + 4U;
    mark = bcir_mpa_arena_mark(arena);

    x_mod = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(uint32_t), 8U);
    R = (bcir_mpa_bigint_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(bcir_mpa_bigint_t), 8U);
    if (!x_mod || !R ||
        bcir_mpa_bi_alloc(&M, max_cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&tmp, max_cap + 2U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&k_bi, 2U, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }
    for (i = 0U; i < n; ++i) {
        if (bcir_mpa_bi_alloc(&R[i], max_cap + 2U, arena) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OOM;
        }
        bcir_mpa_bi_zero(&R[i]);
    }
    (void)bcir_mpa_bi_set_u64(&M, 1ULL);

    for (pi = 0U; pi < n_primes; ++pi) {
        uint32_t p = primes[pi];
        size_t pmark = bcir_mpa_arena_mark(arena);
        uint32_t *A_mod;
        uint32_t *b_mod;
        uint32_t det_m = 0U;
        int rc;

        if (p < 2U || p >= (1U << 30)) {
            unlucky += 1U;
            continue;
        }
        A_mod = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * (size_t)n * sizeof(uint32_t), 8U);
        b_mod = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(uint32_t), 8U);
        if (!A_mod || !b_mod) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OOM;
        }
        for (i = 0U; i < n; ++i) {
            uint32_t j;
            b_mod[i] = mpa_i64_mod_u32(b[i], p);
            for (j = 0U; j < n; ++j) {
                A_mod[(size_t)i * n + j] = mpa_i64_mod_u32(A[(size_t)i * n + j], p);
            }
        }

        rc = bcir_mpa_mod_lu_solve_u32(n, A_mod, b_mod, p, x_mod, &det_m, arena);
        /* Immediately recycle the prime's O(n^2) elimination scratch arena! */
        bcir_mpa_arena_reset(arena, pmark);

        if (rc == BCIR_MPA_ERR_SINGULAR) {
            unlucky += 1U;
            continue;
        }
        if (rc != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return rc;
        }

        /* Garner CRT update: R[i] += k_i * M; M *= p */
        if (used == 0U) {
            for (i = 0U; i < n; ++i) {
                (void)bcir_mpa_bi_set_u64(&R[i], (uint64_t)x_mod[i]);
            }
            (void)bcir_mpa_bi_set_u64(&M, (uint64_t)p);
        } else {
            uint32_t m_mod_p = bcir_mpa_bi_mod_u32(&M, p);
            uint32_t inv_m = 0U;
            if (bcir_mpa_mod_inv(m_mod_p, p, &inv_m) != BCIR_MPA_OK) {
                unlucky += 1U;
                continue;
            }
            for (i = 0U; i < n; ++i) {
                uint32_t r_mod_p = bcir_mpa_bi_mod_u32(&R[i], p);
                uint32_t diff = x_mod[i] >= r_mod_p ? (x_mod[i] - r_mod_p)
                                                    : (x_mod[i] + p - r_mod_p);
                uint32_t ki = (uint32_t)(((uint64_t)diff * (uint64_t)inv_m) % (uint64_t)p);
                if (ki != 0U) {
                    (void)bcir_mpa_bi_set_u64(&k_bi, (uint64_t)ki);
                    if (bcir_mpa_bi_mul(&M, &k_bi, &tmp) != BCIR_MPA_OK ||
                        bcir_mpa_bi_add(&R[i], &tmp, &R[i]) != BCIR_MPA_OK) {
                        bcir_mpa_arena_reset(arena, mark);
                        return BCIR_MPA_ERR_OVERFLOW;
                    }
                }
            }
            if (bcir_mpa_bi_mul_u32_add(&M, p, 0U) != BCIR_MPA_OK) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_OVERFLOW;
            }
        }
        used += 1U;

        /* Output-sensitive periodic Farey reconstruction + exact A*x == b verification */
        if (used <= 4U || (used % 4U) == 0U || pi + 1U == n_primes) {
            int all_ok = 1;
            for (i = 0U; i < n; ++i) {
                if (bcir_mpa_bi_farey_reconstruct(&R[i], &M, &x_num[i], &x_den[i], arena) !=
                    BCIR_MPA_OK) {
                    all_ok = 0;
                    break;
                }
            }
            if (all_ok &&
                bcir_mpa_verify_rational_solution(n, A, b, x_num, x_den, arena) == BCIR_MPA_OK) {
                solved = 1;
                break;
            }
        }
    }

    if (out_primes_used) { *out_primes_used = used; }
    if (out_unlucky_skipped) { *out_unlucky_skipped = unlucky; }
    bcir_mpa_arena_reset(arena, mark);
    if (solved) {
        return BCIR_MPA_OK;
    }
    return (used == 0U) ? BCIR_MPA_ERR_SINGULAR : BCIR_MPA_ERR_RECONSTRUCT;
}

/* Gauss-Jordan matrix inverse mod p (< 2^30) */
static int mpa_mod_invert_mat_u32(uint32_t n, const int64_t *A, uint32_t prime,
                                  uint32_t *inv_out, bcir_mpa_arena_t *arena) {
    size_t mark = bcir_mpa_arena_mark(arena);
    uint32_t cols = 2U * n;
    uint32_t *aug = (uint32_t *)bcir_mpa_arena_alloc(
        arena, (size_t)n * (size_t)cols * sizeof(uint32_t), 8U);
    uint64_t p64 = (uint64_t)prime;
    uint32_t i;
    uint32_t j;
    uint32_t col;
    if (!aug) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }
    for (i = 0U; i < n; ++i) {
        for (j = 0U; j < n; ++j) {
            aug[(size_t)i * cols + j] = mpa_i64_mod_u32(A[(size_t)i * n + j], prime);
            aug[(size_t)i * cols + n + j] = (i == j) ? 1U : 0U;
        }
    }
    for (col = 0U; col < n; ++col) {
        uint32_t piv = col;
        uint32_t inv_p = 0U;
        while (piv < n && aug[(size_t)piv * cols + col] == 0U) {
            ++piv;
        }
        if (piv == n) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_SINGULAR;
        }
        if (piv != col) {
            for (j = col; j < cols; ++j) {
                uint32_t t = aug[(size_t)col * cols + j];
                aug[(size_t)col * cols + j] = aug[(size_t)piv * cols + j];
                aug[(size_t)piv * cols + j] = t;
            }
        }
        if (bcir_mpa_mod_inv(aug[(size_t)col * cols + col], prime, &inv_p) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_SINGULAR;
        }
        for (j = col; j < cols; ++j) {
            aug[(size_t)col * cols + j] =
                (uint32_t)(((uint64_t)aug[(size_t)col * cols + j] * (uint64_t)inv_p) % p64);
        }
        for (i = 0U; i < n; ++i) {
            uint32_t factor;
            if (i == col) {
                continue;
            }
            factor = aug[(size_t)i * cols + col];
            if (factor == 0U) {
                continue;
            }
            aug[(size_t)i * cols + col] = 0U;
            for (j = col + 1U; j < cols; ++j) {
                uint32_t cur = aug[(size_t)i * cols + j];
                uint32_t sub =
                    (uint32_t)(((uint64_t)factor * (uint64_t)aug[(size_t)col * cols + j]) % p64);
                aug[(size_t)i * cols + j] = cur >= sub ? (cur - sub) : (cur + prime - sub);
            }
        }
    }
    for (i = 0U; i < n; ++i) {
        for (j = 0U; j < n; ++j) {
            inv_out[(size_t)i * n + j] = aug[(size_t)i * cols + n + j];
        }
    }
    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

int bcir_mpa_solve_dixon_exact(uint32_t n, const int64_t *A,
                               const int64_t *b, uint32_t prime,
                               uint32_t max_steps,
                               bcir_mpa_bigint_t *x_num,
                               bcir_mpa_bigint_t *x_den,
                               uint32_t *out_steps_used,
                               bcir_mpa_arena_t *arena) {
    static const uint32_t fallback_primes[6] = {
        1073741789U, 1073741783U, 1073741741U, 1073741723U, 1073741719U, 1073741717U
    };
    size_t mark;
    uint32_t p = prime;
    uint32_t *A_inv;
    uint32_t *r_mod;
    uint32_t *d_k;
    bcir_mpa_bigint_t *res;
    bcir_mpa_bigint_t *x_acc;
    bcir_mpa_bigint_t p_pow;
    bcir_mpa_bigint_t p_bi;
    bcir_mpa_bigint_t tmp;
    bcir_mpa_bigint_t dk_bi;
    bcir_mpa_bigint_t aij;
    bcir_mpa_bigint_t q_tmp;
    bcir_mpa_bigint_t r_tmp;
    size_t cap;
    uint32_t step;
    uint32_t i;
    uint32_t j;
    int inv_rc;
    int solved = 0;

    if (!A || !b || !x_num || !x_den || !arena || n == 0U || max_steps == 0U) {
        return BCIR_MPA_ERR_ARG;
    }
    if (p < 2U || p >= (1U << 30)) {
        p = fallback_primes[0];
    }
    cap = (size_t)max_steps + 6U;
    mark = bcir_mpa_arena_mark(arena);

    A_inv = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * (size_t)n * sizeof(uint32_t), 8U);
    r_mod = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(uint32_t), 8U);
    d_k = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(uint32_t), 8U);
    res = (bcir_mpa_bigint_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(bcir_mpa_bigint_t), 8U);
    x_acc = (bcir_mpa_bigint_t *)bcir_mpa_arena_alloc(arena, (size_t)n * sizeof(bcir_mpa_bigint_t), 8U);
    if (!A_inv || !r_mod || !d_k || !res || !x_acc ||
        bcir_mpa_bi_alloc(&p_pow, cap, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&p_bi, 2U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&tmp, cap + 4U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&dk_bi, 2U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&aij, 4U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&q_tmp, cap + 4U, arena) != BCIR_MPA_OK ||
        bcir_mpa_bi_alloc(&r_tmp, 4U, arena) != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    inv_rc = mpa_mod_invert_mat_u32(n, A, p, A_inv, arena);
    if (inv_rc == BCIR_MPA_ERR_SINGULAR) {
        size_t fi;
        for (fi = 0U; fi < 6U; ++fi) {
            p = fallback_primes[fi];
            inv_rc = mpa_mod_invert_mat_u32(n, A, p, A_inv, arena);
            if (inv_rc == BCIR_MPA_OK) {
                break;
            }
        }
    }
    if (inv_rc != BCIR_MPA_OK) {
        bcir_mpa_arena_reset(arena, mark);
        return inv_rc;
    }

    for (i = 0U; i < n; ++i) {
        if (bcir_mpa_bi_alloc(&res[i], 8U, arena) != BCIR_MPA_OK ||
            bcir_mpa_bi_alloc(&x_acc[i], cap + 2U, arena) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OOM;
        }
        (void)bcir_mpa_bi_set_i64(&res[i], b[i]);
        bcir_mpa_bi_zero(&x_acc[i]);
    }
    (void)bcir_mpa_bi_set_u64(&p_pow, 1ULL);
    (void)bcir_mpa_bi_set_u64(&p_bi, (uint64_t)p);

    for (step = 0U; step < max_steps; ++step) {
        uint64_t p64 = (uint64_t)p;
        for (i = 0U; i < n; ++i) {
            r_mod[i] = bcir_mpa_bi_mod_u32(&res[i], p);
        }
        for (i = 0U; i < n; ++i) {
            uint64_t acc = 0ULL;
            for (j = 0U; j < n; ++j) {
                acc += (uint64_t)A_inv[(size_t)i * n + j] * (uint64_t)r_mod[j];
                if ((j & 7U) == 7U) {
                    acc %= p64;
                }
            }
            d_k[i] = (uint32_t)(acc % p64);
        }
        /* x_acc[i] += d_k[i] * p_pow */
        for (i = 0U; i < n; ++i) {
            if (d_k[i] != 0U) {
                (void)bcir_mpa_bi_set_u64(&dk_bi, (uint64_t)d_k[i]);
                if (bcir_mpa_bi_mul(&p_pow, &dk_bi, &tmp) != BCIR_MPA_OK ||
                    bcir_mpa_bi_add(&x_acc[i], &tmp, &x_acc[i]) != BCIR_MPA_OK) {
                    bcir_mpa_arena_reset(arena, mark);
                    return BCIR_MPA_ERR_OVERFLOW;
                }
            }
        }
        if (bcir_mpa_bi_mul_u32_add(&p_pow, p, 0U) != BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_OVERFLOW;
        }
        /* res[i] = (res[i] - sum_j A[i,j] * d_k[j]) / p (exact!) */
        for (i = 0U; i < n; ++i) {
            for (j = 0U; j < n; ++j) {
                int64_t aval = A[(size_t)i * n + j];
                if (aval == 0 || d_k[j] == 0U) {
                    continue;
                }
                (void)bcir_mpa_bi_set_i64(&aij, aval);
                (void)bcir_mpa_bi_set_u64(&dk_bi, (uint64_t)d_k[j]);
                (void)bcir_mpa_bi_mul(&aij, &dk_bi, &tmp);
                (void)bcir_mpa_bi_sub(&res[i], &tmp, &q_tmp);
                (void)bcir_mpa_bi_copy(&res[i], &q_tmp);
            }
            if (bcir_mpa_bi_divmod(&res[i], &p_bi, &q_tmp, &r_tmp, arena) != BCIR_MPA_OK ||
                r_tmp.len != 0U) {
                bcir_mpa_arena_reset(arena, mark);
                return BCIR_MPA_ERR_VERIFY;
            }
            (void)bcir_mpa_bi_copy(&res[i], &q_tmp);
        }

        if (step + 1U <= 4U || ((step + 1U) % 4U) == 0U || step + 1U == max_steps) {
            int all_ok = 1;
            for (i = 0U; i < n; ++i) {
                if (bcir_mpa_bi_farey_reconstruct(&x_acc[i], &p_pow, &x_num[i], &x_den[i], arena) !=
                    BCIR_MPA_OK) {
                    all_ok = 0;
                    break;
                }
            }
            if (all_ok &&
                bcir_mpa_verify_rational_solution(n, A, b, x_num, x_den, arena) == BCIR_MPA_OK) {
                solved = 1;
                if (out_steps_used) { *out_steps_used = step + 1U; }
                break;
            }
        }
    }

    if (!solved && out_steps_used) {
        *out_steps_used = max_steps;
    }
    bcir_mpa_arena_reset(arena, mark);
    return solved ? BCIR_MPA_OK : BCIR_MPA_ERR_RECONSTRUCT;
}

/* --------------------------------------------------------------------------
 * L4: MPA-3/MPA-5 Sparse-to-Dense Modular F4 Macaulay Matrix RREF Kernel
 * -------------------------------------------------------------------------- */

int bcir_mpa_f4_reduce_modp(uint32_t n_rows, uint32_t n_cols,
                            uint32_t *mat, uint32_t prime,
                            uint32_t *out_rank, uint64_t *out_row_ops,
                            bcir_mpa_arena_t *arena) {
    uint64_t p64;
    uint32_t rank = 0U;
    uint64_t ops = 0ULL;
    uint32_t col;
    uint32_t r;
    uint32_t c;
    size_t mark;
    uint32_t *piv_cols;
    if (!mat || !arena || n_rows == 0U || n_cols == 0U || prime < 2U || prime >= (1U << 30)) {
        return BCIR_MPA_ERR_ARG;
    }
    p64 = (uint64_t)prime;
    mark = bcir_mpa_arena_mark(arena);
    piv_cols = (uint32_t *)bcir_mpa_arena_alloc(arena, (size_t)n_rows * sizeof(uint32_t), 8U);
    if (!piv_cols) {
        bcir_mpa_arena_reset(arena, mark);
        return BCIR_MPA_ERR_OOM;
    }

    for (col = 0U; col < n_cols && rank < n_rows; ++col) {
        uint32_t piv = rank;
        uint32_t inv_p = 0U;
        while (piv < n_rows && (mat[(size_t)piv * n_cols + col] % prime) == 0U) {
            ++piv;
        }
        if (piv == n_rows) {
            continue;
        }
        if (piv != rank) {
            for (c = col; c < n_cols; ++c) {
                uint32_t t = mat[(size_t)rank * n_cols + c];
                mat[(size_t)rank * n_cols + c] = mat[(size_t)piv * n_cols + c];
                mat[(size_t)piv * n_cols + c] = t;
            }
        }
        if (bcir_mpa_mod_inv(mat[(size_t)rank * n_cols + col] % prime, prime, &inv_p) !=
            BCIR_MPA_OK) {
            bcir_mpa_arena_reset(arena, mark);
            return BCIR_MPA_ERR_SINGULAR;
        }
        /* Normalize pivot row */
        for (c = col; c < n_cols; ++c) {
            uint32_t v = mat[(size_t)rank * n_cols + c];
            if (v != 0U) {
                mat[(size_t)rank * n_cols + c] = (uint32_t)(((uint64_t)v * (uint64_t)inv_p) % p64);
            }
        }
        /* Eliminate all other rows (full RREF so F4 extracts reduced canonical basis rows) */
        for (r = 0U; r < n_rows; ++r) {
            uint32_t factor;
            if (r == rank) {
                continue;
            }
            factor = mat[(size_t)r * n_cols + col] % prime;
            if (factor == 0U) {
                continue;
            }
            mat[(size_t)r * n_cols + col] = 0U;
            ops += 1ULL;
            for (c = col + 1U; c < n_cols; ++c) {
                uint32_t pv = mat[(size_t)rank * n_cols + c];
                if (pv != 0U) {
                    uint32_t cur = mat[(size_t)r * n_cols + c] % prime;
                    uint32_t sub = (uint32_t)(((uint64_t)factor * (uint64_t)pv) % p64);
                    mat[(size_t)r * n_cols + c] = cur >= sub ? (cur - sub) : (cur + prime - sub);
                }
            }
        }
        piv_cols[rank] = col;
        rank += 1U;
    }

    (void)piv_cols;
    if (out_rank) { *out_rank = rank; }
    if (out_row_ops) { *out_row_ops = ops; }
    bcir_mpa_arena_reset(arena, mark);
    return BCIR_MPA_OK;
}

/* --------------------------------------------------------------------------
 * L4: MPA-4 Exact Power-of-2 Cyclotomic Negacyclic Multiplication mod x^d + 1
 * -------------------------------------------------------------------------- */

int bcir_mpa_cyclotomic_mul_pow2_i64(const int64_t *a, const int64_t *b,
                                     size_t deg, int64_t *out) {
    size_t i;
    size_t j;
    if (!a || !b || !out || !mpa_is_pow2(deg)) {
        return BCIR_MPA_ERR_ARG;
    }
    for (i = 0U; i < deg; ++i) {
        out[i] = 0;
    }
    for (i = 0U; i < deg; ++i) {
        int64_t ai = a[i];
        if (ai == 0) {
            continue;
        }
        for (j = 0U; j < deg; ++j) {
            int64_t bj = b[j];
            int64_t prod;
            if (bj == 0) {
                continue;
            }
            /* Checked 64-bit multiply without overflow */
            if (ai > 0) {
                if (bj > 0 && ai > 9223372036854775807LL / bj) { return BCIR_MPA_ERR_OVERFLOW; }
                if (bj < 0 && bj < (-9223372036854775807LL - 1LL) / ai) { return BCIR_MPA_ERR_OVERFLOW; }
            } else {
                if (bj > 0 && ai < (-9223372036854775807LL - 1LL) / bj) { return BCIR_MPA_ERR_OVERFLOW; }
                if (bj < 0 && ai < 9223372036854775807LL / bj) { return BCIR_MPA_ERR_OVERFLOW; }
            }
            prod = ai * bj;
            if (i + j < deg) {
                int64_t cur = out[i + j];
                if ((prod > 0 && cur > 9223372036854775807LL - prod) ||
                    (prod < 0 && cur < (-9223372036854775807LL - 1LL) - prod)) {
                    return BCIR_MPA_ERR_OVERFLOW;
                }
                out[i + j] = cur + prod;
            } else {
                /* x^deg == -1 in Q[x]/(x^deg + 1) -> subtract prod */
                size_t idx = (i + j) - deg;
                int64_t cur = out[idx];
                if ((prod < 0 && cur > 9223372036854775807LL + prod) ||
                    (prod > 0 && cur < (-9223372036854775807LL - 1LL) + prod)) {
                    return BCIR_MPA_ERR_OVERFLOW;
                }
                out[idx] = cur - prod;
            }
        }
    }
    return BCIR_MPA_OK;
}
