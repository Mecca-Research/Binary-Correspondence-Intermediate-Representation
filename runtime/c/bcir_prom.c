/*===- bcir_prom.c - the telemetry export's Prometheus text exposition --------------------------------------===
 *
 * See bcir_prom.h. The text is measured first and written only when it fits, so a short output is untouched.
 *===----------------------------------------------------------------------===*/
#include "bcir_prom.h"

typedef struct writer {
  uint8_t *out; /* NULL while measuring */
  size_t len;
} writer;

static void raw(writer *w, const uint8_t *p, size_t n) {
  if (w->out)
    for (size_t k = 0; k < n; k++) w->out[w->len + k] = p[k];
  w->len += n;
}

static void lit(writer *w, const char *s) {
  size_t n = 0;
  while (s[n]) n++;
  raw(w, (const uint8_t *)s, n);
}

static void decimal(writer *w, uint64_t u, int negative) {
  uint8_t buf[24];
  size_t n = sizeof buf;
  do {
    buf[--n] = (uint8_t)('0' + u % 10u);
    u /= 10u;
  } while (u);
  if (negative) buf[--n] = '-';
  raw(w, buf + n, sizeof buf - n);
}

/* ---- repr(float): Python's shortest round-trip spelling -----------------------------------------------------------
 *
 * The digits are Burger and Dybvig's free-format algorithm ("Printing Floating-Point Numbers Quickly and Accurately",
 * PLDI 1996) over exact integers: v = r / s, its rounding interval's half-gaps m+ / s and m- / s, the endpoints taken
 * when the mantissa is even (a reader rounds half to even), and the last digit the one nearer v, the even one when v
 * is midway -- the shortest digits that read back as v, as David Gay's dtoa in mode 0 gives them to Python's `repr`. The integers are
 * fixed-size: v's scaled numerator and denominator stay under 2^1200 for every double. */

#define FB_WORDS 40 /* 1280 bits */

typedef struct fbig {
  uint32_t w[FB_WORDS]; /* little-endian 32-bit limbs */
  int n;                /* limbs in use: w[n - 1] != 0, or n == 0 for zero */
} fbig;

/* dst = src, limb by limb (a struct assignment of this size is a memcpy call under GCC, and this file calls no
 * library function) */
static void fb_copy(fbig *dst, const fbig *src) {
  for (int k = 0; k < FB_WORDS; k++) dst->w[k] = k < src->n ? src->w[k] : 0u;
  dst->n = src->n;
}

static void fb_trim(fbig *a) {
  while (a->n && !a->w[a->n - 1]) a->n--;
}

static void fb_set(fbig *a, uint64_t v) {
  for (int k = 0; k < FB_WORDS; k++) a->w[k] = 0;
  a->w[0] = (uint32_t)v;
  a->w[1] = (uint32_t)(v >> 32);
  a->n = 2;
  fb_trim(a);
}

static void fb_shl(fbig *a, unsigned bits) {
  unsigned words = bits / 32u, sh = bits % 32u;
  if (!a->n) return;
  for (int k = a->n - 1 + (int)words + 1; k >= 0; k--) {
    uint64_t hi = k - (int)words >= 0 && k - (int)words < a->n ? a->w[k - (int)words] : 0u;
    uint64_t lo = k - (int)words - 1 >= 0 && k - (int)words - 1 < a->n ? a->w[k - (int)words - 1] : 0u;
    if (k < FB_WORDS) a->w[k] = (uint32_t)(((hi << sh) | (sh ? lo >> (32u - sh) : 0u)) & 0xFFFFFFFFu);
  }
  a->n = a->n + (int)words + 1 > FB_WORDS ? FB_WORDS : a->n + (int)words + 1;
  fb_trim(a);
}

static void fb_mul_small(fbig *a, uint32_t m) {
  uint64_t carry = 0;
  for (int k = 0; k < a->n; k++) {
    uint64_t p = (uint64_t)a->w[k] * m + carry;
    a->w[k] = (uint32_t)p;
    carry = p >> 32;
  }
  if (carry && a->n < FB_WORDS) a->w[a->n++] = (uint32_t)carry;
}

static void fb_mul_pow10(fbig *a, unsigned k) {
  for (; k >= 9u; k -= 9u) fb_mul_small(a, 1000000000u);
  static const uint32_t small[9] = {1u, 10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u, 100000000u};
  if (k) fb_mul_small(a, small[k]);
}

static int fb_cmp(const fbig *a, const fbig *b) {
  if (a->n != b->n) return a->n < b->n ? -1 : 1;
  for (int k = a->n - 1; k >= 0; k--)
    if (a->w[k] != b->w[k]) return a->w[k] < b->w[k] ? -1 : 1;
  return 0;
}

static void fb_add(fbig *out, const fbig *a, const fbig *b) { /* out may be neither a nor b */
  int n = a->n > b->n ? a->n : b->n;
  uint64_t carry = 0;
  for (int k = 0; k < FB_WORDS; k++) out->w[k] = 0;
  for (int k = 0; k < n; k++) {
    uint64_t s = (uint64_t)(k < a->n ? a->w[k] : 0u) + (k < b->n ? b->w[k] : 0u) + carry;
    out->w[k] = (uint32_t)s;
    carry = s >> 32;
  }
  out->n = n;
  if (carry && n < FB_WORDS) out->w[out->n++] = (uint32_t)carry;
}

static void fb_add_to(fbig *a, const fbig *b) { /* a += b */
  int n = a->n > b->n ? a->n : b->n;
  uint64_t carry = 0;
  for (int k = 0; k < n; k++) {
    uint64_t s = (uint64_t)(k < a->n ? a->w[k] : 0u) + (k < b->n ? b->w[k] : 0u) + carry;
    a->w[k] = (uint32_t)s;
    carry = s >> 32;
  }
  a->n = n;
  if (carry && n < FB_WORDS) a->w[a->n++] = (uint32_t)carry;
}

static void fb_sub(fbig *a, const fbig *b) { /* a -= b, a >= b */
  int64_t borrow = 0;
  for (int k = 0; k < a->n; k++) {
    int64_t d = (int64_t)a->w[k] - (k < b->n ? b->w[k] : 0u) - borrow;
    borrow = d < 0;
    a->w[k] = (uint32_t)(d + (borrow ? ((int64_t)1 << 32) : 0));
  }
  fb_trim(a);
}

/* r + m+ against s: whether the high end of the interval reaches s (`inclusive`: also when it equals s) */
static int fb_high(const fbig *r, const fbig *mp, const fbig *s, int inclusive) {
  fbig t;
  fb_add(&t, r, mp);
  int c = fb_cmp(&t, s);
  return inclusive ? c >= 0 : c > 0;
}

size_t bcir_prom_float(double v, uint8_t out[BCIR_PROM_FLOAT_MAX]) {
  union {
    double d;
    uint64_t u;
  } pun;
  pun.d = v;
  uint64_t bits = pun.u, mant = bits & ((UINT64_C(1) << 52) - 1u);
  unsigned bexp = (unsigned)((bits >> 52) & 0x7FFu);
  int neg = (int)(bits >> 63);
  size_t n = 0;
  if (bexp == 0x7FFu) { /* repr: 'nan' whatever its sign, 'inf' and '-inf' */
    const char *t = mant ? "nan" : neg ? "-inf" : "inf";
    while (*t) out[n++] = (uint8_t)*t++;
    return n;
  }
  if (neg) out[n++] = '-';
  if (!bexp && !mant) {
    out[n++] = '0';
    out[n++] = '.';
    out[n++] = '0';
    return n;
  }
  uint64_t f = bexp ? mant | (UINT64_C(1) << 52) : mant;
  int e = bexp ? (int)bexp - 1075 : -1074;
  int even = !(f & 1u);
  fbig r, s, mp, mm;
  if (e >= 0) {
    int edge = f == (UINT64_C(1) << 52);
    fb_set(&r, f);
    fb_shl(&r, (unsigned)e + 1u + (unsigned)edge);
    fb_set(&s, edge ? 4u : 2u);
    fb_set(&mp, 1u);
    fb_shl(&mp, (unsigned)e + (unsigned)edge);
    fb_set(&mm, 1u);
    fb_shl(&mm, (unsigned)e);
  } else {
    int edge = bexp > 1u && f == (UINT64_C(1) << 52);
    fb_set(&r, f);
    fb_shl(&r, 1u + (unsigned)edge);
    fb_set(&s, 1u);
    fb_shl(&s, (unsigned)(1 - e) + (unsigned)edge);
    fb_set(&mp, edge ? 2u : 1u);
    fb_set(&mm, 1u);
  }
  /* k, the decimal exponent: v = 0.d1d2... x 10^k. Estimated low from floor(log2 v), then raised until the high end
   * of the interval is under 10^k. */
  int lg = e;
  for (uint64_t t = f; t > 1u; t >>= 1) lg++;
  int k = lg >= 0 ? (int)(((int64_t)lg * 78913) >> 18) - 1 : -(int)((((int64_t)-lg * 78914) + 262143) >> 18) - 1;
  if (k >= 0) {
    fb_mul_pow10(&s, (unsigned)k);
  } else {
    fb_mul_pow10(&r, (unsigned)-k);
    fb_mul_pow10(&mp, (unsigned)-k);
    fb_mul_pow10(&mm, (unsigned)-k);
  }
  while (fb_high(&r, &mp, &s, even)) {
    fb_mul_small(&s, 10u);
    k++;
  }
  uint8_t digits[24];
  int nd = 0;
  for (;;) {
    fb_mul_small(&r, 10u);
    fb_mul_small(&mp, 10u);
    fb_mul_small(&mm, 10u);
    unsigned d = 0;
    while (fb_cmp(&r, &s) >= 0) {
      fb_sub(&r, &s);
      d++;
    }
    int c = fb_cmp(&r, &mm);
    int low = even ? c <= 0 : c < 0, high = fb_high(&r, &mp, &s, even);
    if (!low && !high) {
      digits[nd++] = (uint8_t)d;
      continue;
    }
    if (low && high) { /* both ends reach: the digit nearer v, the even one on a tie (dtoa's half-even) */
      fbig twice;
      fb_copy(&twice, &r);
      fb_shl(&twice, 1u);
      int c2 = fb_cmp(&twice, &s);
      if (c2 > 0 || (c2 == 0 && (d & 1u))) d++;
    } else if (high) {
      d++;
    }
    digits[nd++] = (uint8_t)d;
    break;
  }
  /* Python's layout (format_float_short, 'r'): the exponent form when the point would sit 4 or more places left of
   * the first digit or past the 16th, at least two exponent digits; else fixed, with '.0' when there is no point */
  if (k <= -4 || k > 16) {
    out[n++] = (uint8_t)('0' + digits[0]);
    if (nd > 1) {
      out[n++] = '.';
      for (int i = 1; i < nd; i++) out[n++] = (uint8_t)('0' + digits[i]);
    }
    int x = k - 1;
    out[n++] = 'e';
    out[n++] = x < 0 ? '-' : '+';
    if (x < 0) x = -x;
    if (x >= 100) out[n++] = (uint8_t)('0' + x / 100);
    out[n++] = (uint8_t)('0' + x / 10 % 10);
    out[n++] = (uint8_t)('0' + x % 10);
  } else if (k <= 0) {
    out[n++] = '0';
    out[n++] = '.';
    for (int i = 0; i < -k; i++) out[n++] = '0';
    for (int i = 0; i < nd; i++) out[n++] = (uint8_t)('0' + digits[i]);
  } else if (k >= nd) {
    for (int i = 0; i < nd; i++) out[n++] = (uint8_t)('0' + digits[i]);
    for (int i = nd; i < k; i++) out[n++] = '0';
    out[n++] = '.';
    out[n++] = '0';
  } else {
    for (int i = 0; i < nd; i++) {
      if (i == k) out[n++] = '.';
      out[n++] = (uint8_t)('0' + digits[i]);
    }
  }
  return n;
}

/* ---- T3's derive_field_metrics ------------------------------------------------------------------------------------ */

static int fb_bitlen(const fbig *a) {
  if (!a->n) return 0;
  int b = 32 * (a->n - 1);
  for (uint32_t t = a->w[a->n - 1]; t; t >>= 1) b++;
  return b;
}

static int fb_bit(const fbig *a, int i) { return i >= 0 && i / 32 < a->n ? (int)((a->w[i / 32] >> (i % 32)) & 1u) : 0; }

static void fb_shr(fbig *a, unsigned bits) {
  unsigned words = bits / 32u, sh = bits % 32u;
  for (int k = 0; k < a->n; k++) {
    uint64_t lo = k + (int)words < a->n ? a->w[k + (int)words] : 0u;
    uint64_t hi = k + (int)words + 1 < a->n ? a->w[k + (int)words + 1] : 0u;
    a->w[k] = (uint32_t)(((lo >> sh) | (sh ? hi << (32u - sh) : 0u)) & 0xFFFFFFFFu);
  }
  fb_trim(a);
}

/* q = a / b, r = a % b (b nonzero), by shift and subtract */
static void fb_divmod(const fbig *a, const fbig *b, fbig *q, fbig *r) {
  fb_set(q, 0u);
  fb_set(r, 0u);
  for (int i = fb_bitlen(a) - 1; i >= 0; i--) {
    fb_shl(r, 1u);
    if (fb_bit(a, i)) {
      if (!r->n) r->n = 1;
      r->w[0] |= 1u;
    }
    if (fb_cmp(r, b) >= 0) {
      fb_sub(r, b);
      if (q->n <= i / 32) q->n = i / 32 + 1;
      q->w[i / 32] |= 1u << (i % 32);
    }
  }
  fb_trim(q);
}

/* y = floor(sqrt(a)), *exact when y * y == a */
static void fb_isqrt(const fbig *a, fbig *y, int *exact) {
  fbig x, bit, t;
  fb_copy(&x, a);
  fb_set(y, 0u);
  int top = fb_bitlen(a) - 1;
  fb_set(&bit, 1u);
  if (top > 0) fb_shl(&bit, (unsigned)(top & ~1));
  while (bit.n) {
    fb_add(&t, y, &bit);
    if (fb_cmp(&x, &t) >= 0) {
      fb_sub(&x, &t);
      fb_shr(y, 1u);
      fb_add(&t, y, &bit);
      fb_copy(y, &t);
    } else {
      fb_shr(y, 1u);
    }
    fb_shr(&bit, 2u);
  }
  *exact = !x.n;
}

/* the 53-bit mantissa of a (bitlen >= 54), rounded half to even with `sticky` the bits below a; *drop the bits shed */
static uint64_t fb_round53(const fbig *a, int sticky, int *drop) {
  int len = fb_bitlen(a), d = len - 53;
  if (d <= 0) { /* 53 bits or fewer: exact. Both callers pass more (the quotient 65 bits and more, the root 56), so
                 * the sticky bits, which would need the fraction's own, are never needed here; total all the same */
    *drop = d;
    return ((uint64_t)(a->n ? a->w[0] : 0u) | ((uint64_t)(a->n > 1 ? a->w[1] : 0u) << 32)) << -d;
  }
  fbig m;
  fb_copy(&m, a);
  fb_shr(&m, (unsigned)d);
  uint64_t mant = (uint64_t)m.w[0] | ((uint64_t)(m.n > 1 ? m.w[1] : 0u) << 32);
  int half = fb_bit(a, d - 1), below = sticky;
  for (int i = 0; !below && i < d - 1; i++) below = fb_bit(a, i);
  if (half && (below || (mant & 1u))) mant++;
  if (mant >> 53) {
    mant >>= 1;
    d++;
  }
  *drop = d;
  return mant;
}

int bcir_prom_derive(const int64_t *values, size_t n, bcir_prom_derived *out) {
  if (!out || (!values && n)) return BCIR_PROM_ERR_ARG;
  for (size_t k = 0; k < n; k++)
    if (values[k] < 0) return BCIR_PROM_ERR_ARG;
  bcir_prom_text field = out->field;
  for (size_t k = 0; k < sizeof *out; k++) ((uint8_t *)out)[k] = 0;
  out->field = field;
  out->present = 1u << BCIR_PROM_COUNT;
  out->value[BCIR_PROM_COUNT] = (int64_t)n;
  if (!n) return BCIR_PROM_OK; /* empty_metrics: count 0, nothing else */
  int64_t lo = values[0], hi = values[0];
  fbig sum, sq, t, x;
  fb_set(&sum, 0u);
  fb_set(&sq, 0u);
  for (size_t k = 0; k < n; k++) {
    uint64_t v = (uint64_t)values[k];
    if (values[k] < lo) lo = values[k];
    if (values[k] > hi) hi = values[k];
    fb_set(&x, v);
    fb_add_to(&sum, &x);
    fbig vv, up; /* v * v, by its 32-bit halves */
    fb_copy(&vv, &x);
    fb_mul_small(&vv, (uint32_t)v);
    fb_copy(&up, &x);
    fb_mul_small(&up, (uint32_t)(v >> 32));
    fb_shl(&up, 32u);
    fb_add_to(&vv, &up);
    fb_add_to(&sq, &vv);
  }
  fbig nn, q, r;
  fb_set(&nn, (uint64_t)n);
  fb_set(&x, (uint64_t)(n / 2u)); /* avg = (sum + n // 2) // n */
  fb_add(&t, &sum, &x);
  fb_divmod(&t, &nn, &q, &r);
  out->value[BCIR_PROM_MIN] = lo;
  out->value[BCIR_PROM_MAX] = hi;
  out->value[BCIR_PROM_AVG] = (int64_t)((uint64_t)q.w[0] | ((uint64_t)(q.n > 1 ? q.w[1] : 0u) << 32));
  out->present |= (1u << BCIR_PROM_MIN) | (1u << BCIR_PROM_MAX) | (1u << BCIR_PROM_AVG) | (1u << BCIR_PROM_RMS);
  if (!sq.n) return BCIR_PROM_OK; /* round(sqrt(0.0)) */
  /* sum_x2 / n correctly rounded: (sum_x2 << 128) // n has 65 bits at least, its remainder the sticky bits (which
   * the 74 and more bits under the half bit already carry: a nonzero remainder below n < 2^64 leaves a 1 there) */
  fb_shl(&sq, 128u);
  fb_divmod(&sq, &nn, &q, &r);
  int drop = 0;
  uint64_t m = fb_round53(&q, r.n != 0, &drop);
  int e = drop - 128; /* the quotient is m * 2^e */
  /* its square root correctly rounded: m * 2^e with e even, scaled by 2^60 so the root has 56 bits and more */
  if (e & 1) {
    m <<= 1;
    e--;
  }
  fb_set(&x, m);
  fb_shl(&x, 60u);
  int exact = 0;
  fb_isqrt(&x, &q, &exact);
  int drop2 = 0;
  uint64_t root = fb_round53(&q, !exact, &drop2);
  int f = (e - 60) / 2 + drop2; /* the root is root * 2^f */
  /* round() of it: the nearest integer, half to even */
  uint64_t whole;
  if (f >= 0) {
    if (f > 10) return BCIR_PROM_ERR_RANGE; /* root < 2^53, so f <= 10 keeps root << f under 2^63 */
    whole = root << f;
  } else {
    int s = -f;
    if (s > 63) {
      whole = 0;
    } else {
      whole = root >> s;
      uint64_t rem = root & ((UINT64_C(1) << s) - 1u), half = UINT64_C(1) << (s - 1);
      if (rem > half || (rem == half && (whole & 1u))) whole++;
    }
  }
  out->value[BCIR_PROM_RMS] = (int64_t)whole; /* below 2^53 when it was rounded, checked above when shifted */
  return BCIR_PROM_OK;
}

/* str(int) */
static void int64(writer *w, int64_t v) { decimal(w, v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v, v < 0); }

/* one UTF-8 scalar at p[k]: its width, or 0 when the octets are not UTF-8 (overlong, surrogate, past U+10FFFF) */
static size_t utf8_next(const uint8_t *p, size_t n, size_t k, uint32_t *cp) {
  uint8_t c = p[k];
  size_t w;
  uint32_t v, min;
  if (c < 0x80u) {
    *cp = c;
    return 1;
  } else if ((c & 0xE0u) == 0xC0u) {
    w = 2;
    v = c & 0x1Fu;
    min = 0x80u;
  } else if ((c & 0xF0u) == 0xE0u) {
    w = 3;
    v = c & 0x0Fu;
    min = 0x800u;
  } else if ((c & 0xF8u) == 0xF0u) {
    w = 4;
    v = c & 0x07u;
    min = 0x10000u;
  } else {
    return 0;
  }
  if (n - k < w) return 0;
  for (size_t j = 1; j < w; j++) {
    if ((p[k + j] & 0xC0u) != 0x80u) return 0;
    v = (v << 6) | (p[k + j] & 0x3Fu);
  }
  if (v < min || v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) return 0;
  *cp = v;
  return w;
}

static int utf8_ok(bcir_prom_text t) {
  uint32_t cp;
  for (size_t k = 0; k < t.n;) {
    size_t w = utf8_next(t.p, t.n, k, &cp);
    if (!w) return 0;
    k += w;
  }
  return 1;
}

static int name_char(uint32_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == ':';
}

/* sanitize_metric_name: "bcir_", then the name with every code point outside [a-zA-Z0-9_:] as "_", led by "_"
 * when it would start with a digit */
static void metric_name(writer *w, bcir_prom_text name) {
  lit(w, "bcir_");
  if (name.n && name.p[0] >= '0' && name.p[0] <= '9') lit(w, "_");
  for (size_t k = 0; k < name.n;) {
    uint32_t cp = 0;
    size_t step = utf8_next(name.p, name.n, k, &cp);
    if (name_char(cp)) raw(w, name.p + k, 1);
    else lit(w, "_");
    k += step;
  }
}

/* a label value: a backslash, a quote and a newline escaped */
static void label_value(writer *w, bcir_prom_text v) {
  for (size_t k = 0; k < v.n; k++) {
    uint8_t c = v.p[k];
    if (c == '\\') lit(w, "\\\\");
    else if (c == '"') lit(w, "\\\"");
    else if (c == '\n') lit(w, "\\n");
    else raw(w, &c, 1);
  }
}

/* str.isspace(): Python's whitespace, which str.strip() removes from both ends */
static int py_space(uint32_t c) {
  return (c >= 0x09u && c <= 0x0Du) || (c >= 0x1Cu && c <= 0x20u) || c == 0x85u || c == 0xA0u || c == 0x1680u ||
         (c >= 0x2000u && c <= 0x200Au) || c == 0x2028u || c == 0x2029u || c == 0x202Fu || c == 0x205Fu ||
         c == 0x3000u;
}

/* _help_text: newlines folded to spaces, then Python's whitespace stripped from both ends */
static void help_text(writer *w, bcir_prom_text d) {
  size_t lo = 0, hi = d.n; /* [lo, hi): the text between the stripped ends, in octets */
  uint32_t cp = 0;
  while (lo < hi) {
    size_t step = utf8_next(d.p, d.n, lo, &cp);
    if (!py_space(cp)) break;
    lo += step;
  }
  size_t last = lo; /* the end of the last code point that is not whitespace */
  for (size_t k = lo; k < hi;) {
    size_t step = utf8_next(d.p, d.n, k, &cp);
    k += step;
    if (!py_space(cp)) last = k;
  }
  for (size_t k = lo; k < last; k++) {
    if (d.p[k] == '\n') lit(w, " ");
    else raw(w, d.p + k, 1);
  }
}

static bcir_prom_text t_of(const char *s) {
  bcir_prom_text t;
  size_t n = 0;
  while (s[n]) n++;
  t.p = (const uint8_t *)s;
  t.n = n;
  return t;
}

/* {channel, cost_dim, provenance, unit}, or {channel} for a signal with no known definition */
static void labels(writer *w, const bcir_prom_series *s, bcir_prom_text channel) {
  lit(w, "{channel=\"");
  label_value(w, channel);
  if (s->has_definition) {
    lit(w, "\",cost_dim=\"");
    label_value(w, s->cost_dim.n ? s->cost_dim : t_of("none"));
    lit(w, "\",provenance=\"");
    label_value(w, s->provenance);
    lit(w, "\",unit=\"");
    label_value(w, s->unit);
  }
  lit(w, "\"}");
}

static void counter(writer *w, const char *suffix, const char *help, uint64_t v, bcir_prom_text channel) {
  lit(w, "# HELP bcir_");
  lit(w, suffix);
  lit(w, " ");
  lit(w, help);
  lit(w, "\n# TYPE bcir_");
  lit(w, suffix);
  lit(w, " counter\nbcir_");
  lit(w, suffix);
  lit(w, "{channel=\"");
  label_value(w, channel);
  lit(w, "\"} ");
  decimal(w, v, 0);
  lit(w, "\n");
}

/* _fmt_value: str(int), or repr(float) */
static void value_of(writer *w, int is_float, int64_t v, double f) {
  if (!is_float) {
    int64(w, v);
    return;
  }
  uint8_t buf[BCIR_PROM_FLOAT_MAX];
  raw(w, buf, bcir_prom_float(f, buf));
}

static const char *const kStats[5] = {"count", "min", "max", "avg", "rms"};

/* the T3 derived gauges: per field (ascending), per present figure, `bcir_derived_<field>_<stat>` */
static void derived_rows(writer *w, const bcir_prom_derived *rows, size_t n) {
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_derived *d = &rows[k];
    for (unsigned s = 0; s < 5u; s++) {
      if (!((d->present >> s) & 1u)) continue;
      for (int pass = 0; pass < 3; pass++) { /* the metric's name: in the HELP line, the TYPE line and the series */
        lit(w, pass == 0 ? "# HELP " : pass == 1 ? "# TYPE " : "");
        lit(w, "bcir_derived_"); /* sanitize_metric_name("derived.<field>.<stat>") */
        for (size_t i = 0; i < d->field.n;) {
          uint32_t cp = 0;
          size_t step = utf8_next(d->field.p, d->field.n, i, &cp);
          if (name_char(cp)) raw(w, d->field.p + i, 1);
          else lit(w, "_");
          i += step;
        }
        lit(w, "_");
        lit(w, kStats[s]);
        if (pass == 0) {
          lit(w, " T3 derived .MEASURE ");
          lit(w, kStats[s]);
          lit(w, " of DataDNA field ");
          raw(w, d->field.p, d->field.n);
          lit(w, ".\n");
        } else if (pass == 1) {
          lit(w, " gauge\n");
        }
      }
      lit(w, "{field=\"");
      label_value(w, d->field);
      lit(w, "\"} ");
      value_of(w, (int)((d->floats >> s) & 1u), d->value[s], d->fvalue[s]);
      lit(w, "\n");
    }
  }
}

/* Whether the witness carries frame evidence: each frame counter is evidence by itself, so the frame counters and
 * the frame-order gauge are written once any is nonzero (the exposition and the OTLP payload alike). */
static int frame_evidence(const bcir_prom_witness *wit) {
  return wit->frames_accepted || wit->frames_rejected || wit->frames_missing || wit->frames_reordered ||
         wit->frames_duplicated;
}

static void render(writer *w, const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                   const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sens,
                   size_t n_sens, const bcir_prom_witness *wit) {
  lit(w, "# HELP bcir_signal_up 1 if the telemetry source is available on this host, else 0 (honest "
         "real/unavailable split).\n# TYPE bcir_signal_up gauge\n");
  for (size_t k = 0; k < n; k++) {
    lit(w, "bcir_signal_up");
    labels(w, &series[k], channel);
    lit(w, series[k].available ? " 1\n" : " 0\n");
  }
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_series *s = &series[k];
    if (!s->available) continue; /* no value line for a signal that did not read: honest */
    lit(w, "# HELP ");
    metric_name(w, s->name);
    lit(w, " ");
    help_text(w, s->description.n ? s->description : s->definition_name);
    lit(w, "\n# TYPE ");
    metric_name(w, s->name);
    lit(w, s->counter ? " counter\n" : " gauge\n");
    metric_name(w, s->name);
    labels(w, s, channel);
    lit(w, " ");
    value_of(w, s->is_float, s->value, s->fvalue);
    lit(w, "\n");
  }
  derived_rows(w, derived, n_derived);
  if (n_sens) {
    lit(w, "# HELP bcir_signal_sensitivity T3 .SENS |Delta score| of a telemetry signal on the optimized plan cost "
           "(sampling-budget rank).\n# TYPE bcir_signal_sensitivity gauge\n");
    for (size_t k = 0; k < n_sens; k++) {
      lit(w, "bcir_signal_sensitivity{signal=\"");
      label_value(w, sens[k].signal);
      lit(w, "\"} ");
      value_of(w, sens[k].is_float, sens[k].abs_delta, sens[k].fvalue);
      lit(w, "\n");
    }
  }
  if (!wit) return;
  counter(w, "telemetry_accepted", "Telemetry records that passed the documented RT3 schema (the stream up-count).",
          wit->accepted, channel);
  counter(w, "telemetry_rejected", "Telemetry records dropped for a schema violation (value injection).",
          wit->rejected, channel);
  counter(w, "telemetry_dropped", "Telemetry records evicted upstream before read (ring overwrite / suppression).",
          wit->dropped, channel);
  if (frame_evidence(wit)) {
    counter(w, "telemetry_frames_accepted", "BTLM telemetry frames that passed flags/version/length/CRC validation.",
            wit->frames_accepted, channel);
    counter(w, "telemetry_frames_rejected",
            "Magic-aligned telemetry candidates rejected for flags/version/length/CRC.", wit->frames_rejected, channel);
    counter(w, "telemetry_frames_missing", "Telemetry frame sequence numbers missing between recovered frames.",
            wit->frames_missing, channel);
    counter(w, "telemetry_frames_reordered", "Telemetry frames received behind the sequence watermark.",
            wit->frames_reordered, channel);
    counter(w, "telemetry_frames_duplicated", "Telemetry frames repeating the current sequence number.",
            wit->frames_duplicated, channel);
    lit(w, "# HELP bcir_telemetry_frame_monotonic 1 if recovered frame sequence order has no duplicate/reorder, else "
           "0.\n# TYPE bcir_telemetry_frame_monotonic gauge\nbcir_telemetry_frame_monotonic{channel=\"");
    label_value(w, channel);
    lit(w, wit->frames_reordered == 0 && wit->frames_duplicated == 0 ? "\"} 1\n" : "\"} 0\n");
  }
  lit(w, "# HELP bcir_telemetry_blind 1 if no valid telemetry survived (suppression / all-rejected / all-dropped), "
         "else 0.\n# TYPE bcir_telemetry_blind gauge\nbcir_telemetry_blind{channel=\"");
  label_value(w, channel);
  lit(w, wit->accepted == 0 ? "\"} 1\n" : "\"} 0\n");
}

/* ---- the OTLP push payload ---------------------------------------------------------------------------------------- */

/* a JSON string's text as json.dumps escapes it with ensure_ascii: the text is valid UTF-8 (checked before) */
static void jtext(writer *w, bcir_prom_text t) {
  static const char hex[] = "0123456789abcdef";
  for (size_t k = 0; k < t.n;) {
    uint32_t cp = 0;
    size_t step = utf8_next(t.p, t.n, k, &cp);
    k += step ? step : 1u;
    const char *short_ = cp == '"' ? "\\\"" : cp == '\\' ? "\\\\" : cp == '\n' ? "\\n" : cp == '\r' ? "\\r"
                         : cp == '\t' ? "\\t" : cp == '\b' ? "\\b" : cp == '\f' ? "\\f" : 0;
    if (short_) {
      lit(w, short_);
    } else if (cp >= 0x20u && cp < 0x7Fu) {
      uint8_t c = (uint8_t)cp;
      raw(w, &c, 1);
    } else {
      uint32_t units[2] = {cp, 0};
      int nu = 1;
      if (cp > 0xFFFFu) { /* past the BMP: a surrogate pair */
        units[0] = 0xD800u + ((cp - 0x10000u) >> 10);
        units[1] = 0xDC00u + ((cp - 0x10000u) & 0x3FFu);
        nu = 2;
      }
      for (int u = 0; u < nu; u++) {
        uint8_t e[6] = {'\\', 'u', (uint8_t)hex[(units[u] >> 12) & 15u], (uint8_t)hex[(units[u] >> 8) & 15u],
                        (uint8_t)hex[(units[u] >> 4) & 15u], (uint8_t)hex[units[u] & 15u]};
        raw(w, e, 6);
      }
    }
  }
}

static void jstr(writer *w, bcir_prom_text t) {
  lit(w, "\"");
  jtext(w, t);
  lit(w, "\"");
}

static void jlit(writer *w, const char *s) { jstr(w, t_of(s)); }

/* _otlp_number: {"asInt": "N"} or {"asDouble": F}, F json.dumps's float */
static void jnumber(writer *w, int is_float, int64_t v, double f) {
  if (!is_float) {
    lit(w, "\"asInt\":\"");
    int64(w, v);
    lit(w, "\"");
    return;
  }
  lit(w, "\"asDouble\":");
  union {
    double d;
    uint64_t u;
  } pun;
  pun.d = f;
  if (((pun.u >> 52) & 0x7FFu) == 0x7FFu) {
    lit(w, (pun.u & ((UINT64_C(1) << 52) - 1u)) ? "NaN" : (pun.u >> 63) ? "-Infinity" : "Infinity");
    return;
  }
  uint8_t buf[BCIR_PROM_FLOAT_MAX];
  raw(w, buf, bcir_prom_float(f, buf));
}

/* one attribute {"key": K, "value": {"stringValue": V}} */
static void jattr(writer *w, const char *key, bcir_prom_text value) {
  lit(w, "{\"key\":");
  jlit(w, key);
  lit(w, ",\"value\":{\"stringValue\":");
  jstr(w, value);
  lit(w, "}}");
}

/* a metric's head: {"name": N, "unit": U, "description": D, "<kind>": {"dataPoints": [. N is `prefix` and then
 * `name` mapped as sanitize_metric_name maps it (with its leading-digit rule when `digit_rule`); the description is
 * desc_prefix, `desc` escaped, desc_suffix. */
static void jhead(writer *w, int *first, const char *prefix, bcir_prom_text name, int digit_rule, bcir_prom_text unit,
                  const char *desc_prefix, bcir_prom_text desc, const char *desc_suffix, int sum) {
  lit(w, *first ? "{\"name\":\"" : ",{\"name\":\"");
  *first = 0;
  lit(w, prefix);
  if (digit_rule && name.n && name.p[0] >= '0' && name.p[0] <= '9') lit(w, "_");
  for (size_t i = 0; i < name.n;) {
    uint32_t cp = 0;
    size_t step = utf8_next(name.p, name.n, i, &cp);
    if (name_char(cp)) raw(w, name.p + i, 1);
    else lit(w, "_");
    i += step;
  }
  lit(w, "\",\"unit\":");
  jstr(w, unit);
  lit(w, ",\"description\":\"");
  if (desc_prefix) lit(w, desc_prefix);
  jtext(w, desc);
  if (desc_suffix) lit(w, desc_suffix);
  lit(w, sum ? "\",\"sum\":{\"dataPoints\":[" : "\",\"gauge\":{\"dataPoints\":[");
}

/* the labels of a series as attributes: channel, and with a definition cost_dim ("none" when empty), provenance and
 * unit -- _labels_for's order */
static void jlabels(writer *w, const bcir_prom_series *s, bcir_prom_text channel) {
  lit(w, "{\"attributes\":[");
  jattr(w, "channel", channel);
  if (s->has_definition) {
    lit(w, ",");
    jattr(w, "cost_dim", s->cost_dim.n ? s->cost_dim : t_of("none"));
    lit(w, ",");
    jattr(w, "provenance", s->provenance);
    lit(w, ",");
    jattr(w, "unit", s->unit);
  }
  lit(w, "],");
}

static void jwitness_sum(writer *w, int *first, const char *attr, uint64_t v, bcir_prom_text channel) {
  jhead(w, first, "bcir_telemetry_", t_of(attr), 0, t_of("count"), "Telemetry integrity counter: ", t_of(attr), ".", 1);
  lit(w, "{\"attributes\":[");
  jattr(w, "channel", channel);
  lit(w, "],\"asInt\":\"");
  decimal(w, v, 0);
  lit(w, "\"}],\"aggregationTemporality\":\"cumulative\",\"isMonotonic\":true}}");
}

static void jwitness_gauge(writer *w, int *first, const char *name, const char *desc, int v, bcir_prom_text channel) {
  jhead(w, first, name, t_of(""), 0, t_of("count"), desc, t_of(""), NULL, 0);
  lit(w, "{\"attributes\":[");
  jattr(w, "channel", channel);
  lit(w, v ? "],\"asInt\":\"1\"}]}}" : "],\"asInt\":\"0\"}]}}");
}

static void render_otlp(writer *w, const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                        const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sens,
                        size_t n_sens, const bcir_prom_witness *wit) {
  lit(w, "{\"resourceMetrics\":[{\"resource\":{\"attributes\":[");
  jattr(w, "service.name", t_of("bcir.telemetry"));
  lit(w, ",");
  jattr(w, "bcir.channel", channel);
  lit(w, "]},\"scopeMetrics\":[{\"scope\":{\"name\":\"bcir.telemetry_export\",\"version\":\"t4\"},\"metrics\":[");
  int first = 1;
  /* availability: one gauge, a point a signal */
  jhead(w, &first, "bcir_signal_up", t_of(""), 0, t_of("count"),
        "1 if the telemetry source is available on this host, else 0.", t_of(""), NULL, 0);
  for (size_t k = 0; k < n; k++) {
    if (k) lit(w, ",");
    jlabels(w, &series[k], channel);
    lit(w, series[k].available ? "\"asInt\":\"1\"}" : "\"asInt\":\"0\"}");
  }
  lit(w, "]}}");
  /* a metric a reading */
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_series *s = &series[k];
    if (!s->available) continue;
    jhead(w, &first, "bcir_", s->definition_name, 1, s->unit, NULL,
          s->description.n ? s->description : s->definition_name, NULL, s->counter);
    jlabels(w, s, channel);
    jnumber(w, s->is_float, s->value, s->fvalue);
    lit(w, "}]");
    if (s->counter) {
      lit(w, ",\"aggregationTemporality\":");
      jstr(w, s->temporality);
      lit(w, s->monotonic ? ",\"isMonotonic\":true" : ",\"isMonotonic\":false");
    }
    lit(w, "}}");
  }
  /* the derived gauges: a metric a field with a figure */
  for (size_t k = 0; k < n_derived; k++) {
    const bcir_prom_derived *d = &derived[k];
    if (!(d->present & 31u)) continue;
    jhead(w, &first, "bcir_derived_", d->field, 0, t_of("none"), "T3 derived .MEASURE figures-of-merit for DataDNA field ",
          d->field, ".", 0);
    int pf = 1;
    for (unsigned s = 0; s < 5u; s++) {
      if (!((d->present >> s) & 1u)) continue;
      lit(w, pf ? "{\"attributes\":[" : ",{\"attributes\":[");
      pf = 0;
      jattr(w, "field", d->field);
      lit(w, ",");
      jattr(w, "stat", t_of(kStats[s]));
      lit(w, "],");
      jnumber(w, (int)((d->floats >> s) & 1u), d->value[s], d->fvalue[s]);
      lit(w, "}");
    }
    lit(w, "]}}");
  }
  if (n_sens) {
    jhead(w, &first, "bcir_signal_sensitivity", t_of(""), 0, t_of("none"),
          "T3 .SENS |Delta score| per signal on the optimized plan cost.", t_of(""), NULL, 0);
    for (size_t k = 0; k < n_sens; k++) {
      lit(w, k ? ",{\"attributes\":[" : "{\"attributes\":[");
      jattr(w, "signal", sens[k].signal);
      lit(w, "],");
      jnumber(w, sens[k].is_float, sens[k].abs_delta, sens[k].fvalue);
      lit(w, "}");
    }
    lit(w, "]}}");
  }
  if (wit) {
    jwitness_sum(w, &first, "accepted", wit->accepted, channel);
    jwitness_sum(w, &first, "rejected", wit->rejected, channel);
    jwitness_sum(w, &first, "dropped", wit->dropped, channel);
    if (frame_evidence(wit)) {
      jwitness_sum(w, &first, "frames_accepted", wit->frames_accepted, channel);
      jwitness_sum(w, &first, "frames_rejected", wit->frames_rejected, channel);
      jwitness_sum(w, &first, "frames_missing", wit->frames_missing, channel);
      jwitness_sum(w, &first, "frames_reordered", wit->frames_reordered, channel);
      jwitness_sum(w, &first, "frames_duplicated", wit->frames_duplicated, channel);
      jwitness_gauge(w, &first, "bcir_telemetry_frame_monotonic",
                     "1 if recovered frame order has no duplicate/reorder, else 0.",
                     wit->frames_reordered == 0 && wit->frames_duplicated == 0, channel);
    }
    jwitness_gauge(w, &first, "bcir_telemetry_blind", "1 if no valid telemetry survived (suppression), else 0.",
                   wit->accepted == 0, channel);
  }
  lit(w, "]}]}]}");
}

static int bytes_lt(bcir_prom_text a, bcir_prom_text b) {
  size_t n = a.n < b.n ? a.n : b.n;
  for (size_t k = 0; k < n; k++)
    if (a.p[k] != b.p[k]) return a.p[k] < b.p[k];
  return a.n < b.n;
}

static int text_ok(bcir_prom_text t) { return (t.p || !t.n) && utf8_ok(t); }

int bcir_prom_write(const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                    const bcir_prom_sensitivity *sens, size_t n_sens, const bcir_prom_witness *witness,
                    uint8_t *out, size_t cap, size_t *len) {
  return bcir_prom_write_t3(series, n, channel, NULL, 0, sens, n_sens, witness, out, cap, len);
}

static int write_any(int otlp, const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                     const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sens,
                     size_t n_sens, const bcir_prom_witness *witness, uint8_t *out, size_t cap, size_t *len);

int bcir_prom_write_t3(const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                       const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sens,
                       size_t n_sens, const bcir_prom_witness *witness, uint8_t *out, size_t cap, size_t *len) {
  return write_any(0, series, n, channel, derived, n_derived, sens, n_sens, witness, out, cap, len);
}

int bcir_prom_otlp(const bcir_prom_series *series, size_t n, bcir_prom_text channel, const bcir_prom_derived *derived,
                   size_t n_derived, const bcir_prom_sensitivity *sens, size_t n_sens,
                   const bcir_prom_witness *witness, uint8_t *out, size_t cap, size_t *len) {
  return write_any(1, series, n, channel, derived, n_derived, sens, n_sens, witness, out, cap, len);
}

/* The series' own laws, every writer's, in the oracle's order: a reading carries its definition; a NULL name of a
 * nonzero length is a NULL argument, refused before its bytes are ordered (every name before it passed this test, so
 * the comparison reads none it does not hold; an invalid UTF-8 name is bytes, ordered as any, and refused after);
 * the names strictly ascending. */
static int check_series(const bcir_prom_series *series, size_t n) {
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_series *s = &series[k];
    if (s->available && !s->has_definition) return BCIR_PROM_ERR_ARG;
    if (!s->name.p && s->name.n) return BCIR_PROM_ERR_ARG;
    if (k && !bytes_lt(series[k - 1u].name, s->name)) return BCIR_PROM_ERR_ORDER;
  }
  return BCIR_PROM_OK;
}

enum { MODE_PROM = 0, MODE_OTLP = 1, MODE_REDFISH = 2 };

static void render_redfish(writer *w, const bcir_prom_series *series, size_t n, bcir_prom_text id, bcir_prom_text ts);

/* Every writer's two passes: the text measured, then written when it fits (*len its length either way). */
static int emit(int mode, const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sens, size_t n_sens,
                const bcir_prom_witness *witness, bcir_prom_text id, bcir_prom_text ts, uint8_t *out, size_t cap,
                size_t *len) {
  writer w = {0, 0};
  for (int pass = 0; pass < 2; pass++) {
    if (mode == MODE_REDFISH) render_redfish(&w, series, n, id, ts);
    else if (mode == MODE_OTLP) render_otlp(&w, series, n, channel, derived, n_derived, sens, n_sens, witness);
    else render(&w, series, n, channel, derived, n_derived, sens, n_sens, witness);
    if (pass) break;
    *len = w.len;
    if (w.len > cap) return BCIR_PROM_ERR_SPACE;
    w.out = out;
    w.len = 0;
  }
  return BCIR_PROM_OK;
}

static int write_any(int otlp, const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                     const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sens,
                     size_t n_sens, const bcir_prom_witness *witness, uint8_t *out, size_t cap, size_t *len) {
  if (len) *len = 0;
  if (!len || (!series && n) || (!sens && n_sens) || (!derived && n_derived) || (!out && cap))
    return BCIR_PROM_ERR_ARG;
  for (size_t k = 0; k < n_derived; k++) {
    if (!derived[k].field.p && derived[k].field.n) return BCIR_PROM_ERR_ARG;
    if (k && !bytes_lt(derived[k - 1u].field, derived[k].field)) return BCIR_PROM_ERR_ORDER;
  }
  int st = check_series(series, n);
  if (st != BCIR_PROM_OK) return st;
  int utf8 = text_ok(channel);
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_series *s = &series[k];
    utf8 = utf8 && text_ok(s->name);
    if (s->has_definition)
      utf8 = utf8 && text_ok(s->definition_name) && text_ok(s->description) && text_ok(s->cost_dim) &&
             text_ok(s->provenance) && text_ok(s->unit) && (!s->counter || text_ok(s->temporality));
  }
  for (size_t k = 0; k < n_sens; k++) utf8 = utf8 && text_ok(sens[k].signal);
  for (size_t k = 0; k < n_derived; k++) utf8 = utf8 && text_ok(derived[k].field);
  if (!utf8) return BCIR_PROM_ERR_UTF8;
  return emit(otlp ? MODE_OTLP : MODE_PROM, series, n, channel, derived, n_derived, sens, n_sens, witness, t_of(""),
              t_of(""), out, cap, len);
}

/* ---- the Redfish MetricReport ------------------------------------------------------------------------------------- */

static void render_redfish(writer *w, const bcir_prom_series *series, size_t n, bcir_prom_text id, bcir_prom_text ts) {
  lit(w, "{\"@odata.type\":\"#MetricReport.v1_4_0.MetricReport\",\"@odata.id\":\"/redfish/v1/TelemetryService/"
         "MetricReports/");
  jtext(w, id);
  lit(w, "\",\"Id\":");
  jstr(w, id);
  lit(w, ",\"Name\":\"BCIR Telemetry Metric Report\",\"MetricReportDefinition\":{\"@odata.id\":\"/redfish/v1/"
         "TelemetryService/MetricReportDefinitions/");
  jtext(w, id);
  lit(w, "\"},\"Timestamp\":");
  jstr(w, ts);
  lit(w, ",\"MetricValues\":[");
  int first = 1;
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_series *s = &series[k];
    if (!s->available) continue;
    lit(w, first ? "{\"MetricId\":\"" : ",{\"MetricId\":\"");
    first = 0;
    metric_name(w, s->name); /* sanitize_metric_name of the key: its characters are already JSON-safe */
    lit(w, "\",\"MetricProperty\":");
    jstr(w, s->definition_name);
    lit(w, ",\"MetricValue\":\"");
    value_of(w, s->is_float, s->value, s->fvalue); /* _fmt_value: digits, a sign, '.', 'e', inf, nan */
    lit(w, "\",\"Timestamp\":");
    jstr(w, ts);
    lit(w, ",\"Oem\":{\"BCIR\":{\"Provenance\":");
    jstr(w, s->provenance);
    lit(w, ",\"CostDim\":");
    jstr(w, s->cost_dim.n ? s->cost_dim : t_of("none"));
    lit(w, ",\"Unit\":");
    jstr(w, s->unit);
    lit(w, "}}}");
  }
  lit(w, "]}");
}

int bcir_prom_redfish(const bcir_prom_series *series, size_t n, bcir_prom_text report_id, bcir_prom_text timestamp,
                      uint8_t *out, size_t cap, size_t *len) {
  if (len) *len = 0;
  if (!len || (!series && n) || (!out && cap) || (!report_id.p && report_id.n) || (!timestamp.p && timestamp.n))
    return BCIR_PROM_ERR_ARG;
  int st = check_series(series, n);
  if (st != BCIR_PROM_OK) return st;
  int utf8 = text_ok(report_id) && text_ok(timestamp);
  for (size_t k = 0; k < n; k++) {
    const bcir_prom_series *s = &series[k];
    utf8 = utf8 && text_ok(s->name);
    if (s->available)
      utf8 = utf8 && text_ok(s->definition_name) && text_ok(s->cost_dim) && text_ok(s->provenance) && text_ok(s->unit);
  }
  if (!utf8) return BCIR_PROM_ERR_UTF8;
  return emit(MODE_REDFISH, series, n, t_of(""), NULL, 0, NULL, 0, NULL, report_id, timestamp, out, cap, len);
}
