/*===- bcir_redfish.c - the Redfish MetricReport read back into readings (N13, bcir_prom.h) -------------------===
 *
 * The C twin of bcir/telemetry_export.py's `parse_redfish_metric_report` over JSON octets: the out-of-band read of
 * a BMC's report. The document is read through the one bounded reader both rails share (`bcir_jer`: the scan
 * under `bcir_prom_redfish_limits`, the oracle's REDFISH_LIMITS; UTF-8; ECMA-404's grammar) into a tree in the
 * caller's workspace, then held to strict JSON (no member name twice in one object), and each MetricValues entry is
 * judged as the oracle judges it: Python's `or` and truthiness for MetricProperty, a string MetricValue read by
 * ECMA-404's number grammar between JSON white space and a number token as `json.loads` gives it -- an integer
 * literal an int within 64 bits, any other the double nearest it (correctly rounded, as `float()` is: exact integers
 * here, no libc, no floating point until the one rounding) and finite.
 *
 * Freestanding: <stddef.h> and <stdint.h>, no heap, no recursion beyond the document's bounded depth.
 *===----------------------------------------------------------------------===*/
#include "bcir_prom.h"

#include "bcir_jer.h"

#define RF_DEPTH 16u
#define RF_NAME_BYTES 1024u
#define RF_NUMBER_BYTES 128u
#define RF_NONE 0xFFFFFFFFu

void bcir_prom_redfish_limits(bcir_jer_limits *out) {
  if (!out) return;
  out->input_bytes = BCIR_PROM_REDFISH_MAX_BYTES;
  out->depth = RF_DEPTH;
  out->nodes = (uint64_t)1u << 20;
  out->members = 4096u;
  out->elements = (uint64_t)1u << 16;
  out->string_bytes = (uint64_t)1u << 16;
  out->number_bytes = RF_NUMBER_BYTES;
  out->integer_digits = 40u;
  out->exponent_magnitude = 4096u;
  out->work = (uint64_t)1u << 26;
}

/* ---- correctly rounded decimal to double: exact integers ----------------------------------------------------- */

#define RF_LIMBS 112u /* 3,584 bits: 10^460 times 2^60 and a 128-digit significand fit */

typedef struct rf_big {
  uint32_t w[RF_LIMBS];
  uint32_t n; /* limbs in use; w[n-1] != 0 unless n == 0 */
} rf_big;

static void big_trim(rf_big *a) {
  while (a->n && !a->w[a->n - 1u]) a->n--;
}
static void big_zero(rf_big *a) {
  for (uint32_t k = 0; k < RF_LIMBS; ++k) a->w[k] = 0;
  a->n = 0;
}
static int big_mul_add(rf_big *a, uint32_t m, uint32_t add) {
  uint64_t carry = add;
  for (uint32_t k = 0; k < a->n; ++k) {
    uint64_t t = (uint64_t)a->w[k] * m + carry;
    a->w[k] = (uint32_t)t;
    carry = t >> 32;
  }
  if (carry) {
    if (a->n >= RF_LIMBS) return 0;
    a->w[a->n++] = (uint32_t)carry;
  }
  return 1;
}
static uint32_t big_bits(const rf_big *a) {
  if (!a->n) return 0;
  uint32_t top = a->w[a->n - 1u], b = 0;
  while (top) {
    ++b;
    top >>= 1;
  }
  return (a->n - 1u) * 32u + b;
}
static int big_bit(const rf_big *a, uint32_t i) {
  uint32_t k = i / 32u;
  return k < a->n ? (int)((a->w[k] >> (i % 32u)) & 1u) : 0;
}
static int big_shl(rf_big *a, uint32_t s) {
  if (!a->n) return 1;
  uint32_t limbs = s / 32u, bits = s % 32u;
  if (a->n + limbs + 1u > RF_LIMBS) return 0;
  for (uint32_t k = a->n + limbs + 1u; k-- > 0;) {
    uint64_t hi = k >= limbs && k - limbs < a->n ? a->w[k - limbs] : 0;
    uint64_t lo = k >= limbs + 1u && k - limbs - 1u < a->n ? a->w[k - limbs - 1u] : 0;
    a->w[k] = bits ? (uint32_t)((hi << bits) | (lo >> (32u - bits))) : (uint32_t)hi;
  }
  a->n += limbs + 1u;
  big_trim(a);
  return 1;
}
static int big_cmp(const rf_big *a, const rf_big *b) {
  if (a->n != b->n) return a->n < b->n ? -1 : 1;
  for (uint32_t k = a->n; k-- > 0;)
    if (a->w[k] != b->w[k]) return a->w[k] < b->w[k] ? -1 : 1;
  return 0;
}
static void big_sub(rf_big *a, const rf_big *b) { /* a -= b, a >= b */
  int64_t borrow = 0;
  for (uint32_t k = 0; k < a->n; ++k) {
    int64_t t = (int64_t)a->w[k] - (k < b->n ? (int64_t)b->w[k] : 0) - borrow;
    borrow = t < 0;
    a->w[k] = (uint32_t)(t + (borrow ? ((int64_t)1 << 32) : 0));
  }
  big_trim(a);
}

static double from_bits(uint64_t bits) {
  union {
    uint64_t u;
    double d;
  } v;
  v.u = bits;
  return v.d;
}

/* q * 2^e2 with q exact and `sticky` the truth of anything below q's last bit, rounded half to even to a double */
static double round_to_double(rf_big *q, int64_t e2, int sticky, int negative) {
  uint64_t sign = negative ? (uint64_t)1 << 63 : 0;
  uint32_t lq = big_bits(q);
  if (!lq) return from_bits(sign);
  int64_t lead = (int64_t)lq - 1 + e2; /* the exponent of q's leading bit */
  if (lead > 1023) return from_bits(sign | ((uint64_t)0x7FF << 52));
  int64_t keep = lead >= -1022 ? 53 : lead + 1075; /* bits a double holds at this magnitude */
  if (keep < 0) return from_bits(sign); /* below half the least subnormal */
  uint64_t m = 0;
  int64_t drop = (int64_t)lq - keep;
  if (drop <= 0) {
    for (uint32_t k = lq; k-- > 0;) m = (m << 1) | (uint64_t)big_bit(q, k);
    m <<= (uint32_t)(-drop);
  } else {
    for (int64_t k = (int64_t)lq - 1; k >= drop; --k) m = (m << 1) | (uint64_t)big_bit(q, (uint32_t)k);
    int round = big_bit(q, (uint32_t)(drop - 1));
    for (int64_t k = 0; k < drop - 1 && !sticky; ++k) sticky = big_bit(q, (uint32_t)k);
    if (round && (sticky || (m & 1u))) ++m;
  }
  if (keep < 53) { /* subnormal: m counts units of 2^-1074, and 2^52 of them is the least normal's encoding */
    return from_bits(sign | m);
  }
  if (m >> 53) { /* rounded up past 53 bits */
    m >>= 1;
    ++lead;
    if (lead > 1023) return from_bits(sign | ((uint64_t)0x7FF << 52));
  }
  return from_bits(sign | ((uint64_t)(lead + 1023) << 52) | (m & (((uint64_t)1 << 52) - 1u)));
}

/* The double nearest a number in ECMA-404's grammar (validated by the caller), as Python's float() reads it. */
static int decimal_to_double(const uint8_t *s, size_t n, double *out) {
  size_t i = 0;
  int negative = 0;
  if (i < n && s[i] == '-') {
    negative = 1;
    ++i;
  }
  static const uint32_t pow10[] = {1u, 10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u, 100000000u, 1000000000u};
  rf_big a;
  big_zero(&a);
  int64_t exp10 = 0;
  uint32_t digits = 0, chunk = 0, in_chunk = 0;
  int seen_point = 0;
  for (; i < n && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.'); ++i) {
    if (s[i] == '.') {
      seen_point = 1;
      continue;
    }
    if (seen_point) --exp10;
    if (!digits && s[i] == '0') continue; /* a leading zero adds nothing */
    ++digits;
    chunk = chunk * 10u + (uint32_t)(s[i] - '0');
    if (++in_chunk == 9u) {
      if (!big_mul_add(&a, pow10[9], chunk)) return 0;
      chunk = in_chunk = 0;
    }
  }
  if (in_chunk && !big_mul_add(&a, pow10[in_chunk], chunk)) return 0;
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    int eneg = 0;
    if (i < n && (s[i] == '+' || s[i] == '-')) {
      eneg = s[i] == '-';
      ++i;
    }
    int64_t e = 0;
    for (; i < n && s[i] >= '0' && s[i] <= '9'; ++i)
      if (e < 100000) e = e * 10 + (s[i] - '0');
    exp10 += eneg ? -e : e;
  }
  big_trim(&a);
  if (!a.n) {
    *out = from_bits(negative ? (uint64_t)1 << 63 : 0);
    return 1;
  }
  /* the significand's decimal length bounds the value: past 10^310 it is infinite, below 10^-330 it is zero */
  int64_t magnitude = (int64_t)digits + exp10;
  if (magnitude > 310) {
    *out = from_bits((negative ? (uint64_t)1 << 63 : 0) | ((uint64_t)0x7FF << 52));
    return 1;
  }
  if (magnitude < -330) {
    *out = from_bits(negative ? (uint64_t)1 << 63 : 0);
    return 1;
  }
  if (exp10 >= 0) {
    for (int64_t k = 0; k < exp10; ++k)
      if (!big_mul_add(&a, 10u, 0)) return 0;
    *out = round_to_double(&a, 0, 0, negative);
    return 1;
  }
  rf_big d; /* the divisor 10^-exp10 */
  big_zero(&d);
  d.w[0] = 1;
  d.n = 1;
  for (int64_t k = 0; k < -exp10; ++k)
    if (!big_mul_add(&d, 10u, 0)) return 0;
  uint32_t shift = 0, ab = big_bits(&a), db = big_bits(&d);
  if (db + 56u > ab) shift = db + 56u - ab; /* the quotient has 56 bits at least: 53, a round bit and two more */
  if (!big_shl(&a, shift)) return 0;
  rf_big q, part;
  big_zero(&q);
  uint32_t top = big_bits(&a) - db + 1u; /* quotient bits at most */
  for (uint32_t k = top + 1u; k-- > 0;) {
    part = d;
    if (!big_shl(&part, k)) return 0;
    if (big_cmp(&part, &a) <= 0) {
      big_sub(&a, &part);
      uint32_t limb = k / 32u;
      if (limb >= RF_LIMBS) return 0;
      q.w[limb] |= (uint32_t)1u << (k % 32u);
      if (q.n < limb + 1u) q.n = limb + 1u;
    }
  }
  big_trim(&q);
  *out = round_to_double(&q, -(int64_t)shift, a.n != 0, negative);
  return 1;
}

/* ---- the numbers ---------------------------------------------------------------------------------------------- */

/* ECMA-404 section 8's number, the whole of s[0..n) */
static int json_number(const uint8_t *s, size_t n, int *integer) {
  size_t i = 0;
  if (i < n && s[i] == '-') ++i;
  if (i >= n) return 0;
  if (s[i] == '0') {
    ++i;
  } else if (s[i] >= '1' && s[i] <= '9') {
    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
  } else {
    return 0;
  }
  *integer = 1;
  if (i < n && s[i] == '.') {
    *integer = 0;
    if (++i >= n || s[i] < '0' || s[i] > '9') return 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
  }
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    *integer = 0;
    ++i;
    if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
    if (i >= n || s[i] < '0' || s[i] > '9') return 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
  }
  return i == n;
}

enum { RF_V_NONE = 0, RF_V_INT = 1, RF_V_FLOAT = 2 };

/* a valid number's value: an integer literal within int64, or the double nearest it, finite */
static int number_value(const uint8_t *s, size_t n, int integer, int64_t *iv, double *fv) {
  if (integer) {
    size_t i = 0;
    int negative = s[0] == '-';
    if (negative) ++i;
    uint64_t mag = 0;
    for (; i < n; ++i) {
      uint64_t digit = (uint64_t)(s[i] - '0');
      if (mag > (UINT64_MAX - digit) / 10u) return RF_V_NONE;
      mag = mag * 10u + digit;
    }
    if (negative ? mag > (uint64_t)1 << 63 : mag > (((uint64_t)1 << 63) - 1u)) return RF_V_NONE;
    *iv = negative ? (int64_t)(0u - mag) : (int64_t)mag;
    return RF_V_INT;
  }
  double d;
  if (!decimal_to_double(s, n, &d)) return RF_V_NONE;
  union {
    double d;
    uint64_t u;
  } b;
  b.d = d;
  if (((b.u >> 52) & 0x7FFu) == 0x7FFu) return RF_V_NONE; /* not finite */
  *fv = d;
  return RF_V_FLOAT;
}

/* ---- the document's tree -------------------------------------------------------------------------------------- */

enum { N_OBJ, N_ARR, N_MEM, N_STR, N_NUM, N_TRUE, N_FALSE, N_NULL };

typedef struct rf_node {
  uint32_t kind, first, last, next;
  uint32_t off, len; /* MEM, STR: the decoded text in the pool; NUM: the token in the input */
} rf_node;

typedef struct rf_builder {
  rf_node *nodes;
  uint32_t n, cap;
  uint8_t *pool;
  size_t pool_used, pool_cap;
  uint32_t stack[RF_DEPTH + 1u];
  uint32_t depth, root;
  const uint8_t *data;
} rf_builder;

enum { SINK_SPACE = 1, SINK_DUPLICATE = 2 };

static uint32_t new_node(rf_builder *b, uint32_t kind) {
  if (b->n >= b->cap) return RF_NONE;
  rf_node *x = &b->nodes[b->n];
  x->kind = kind;
  x->first = x->last = x->next = RF_NONE;
  x->off = x->len = 0;
  return b->n++;
}
static void add_child(rf_builder *b, uint32_t parent, uint32_t x) {
  rf_node *p = &b->nodes[parent];
  if (p->last == RF_NONE) p->first = x;
  else b->nodes[p->last].next = x;
  p->last = x;
}
static void place(rf_builder *b, uint32_t x) {
  if (!b->depth) {
    b->root = x;
    return;
  }
  uint32_t parent = b->stack[b->depth - 1u];
  if (b->nodes[parent].kind == N_OBJ) b->nodes[b->nodes[parent].last].first = x; /* the member awaiting its value */
  else add_child(b, parent, x);
}
static int copy_text(rf_builder *b, uint32_t x, const uint8_t *text, size_t len) {
  if (len > b->pool_cap - b->pool_used || len > 0xFFFFFFFFu) return 0;
  for (size_t k = 0; k < len; ++k) b->pool[b->pool_used + k] = text[k];
  b->nodes[x].off = (uint32_t)b->pool_used;
  b->nodes[x].len = (uint32_t)len;
  b->pool_used += len;
  return 1;
}
static int same(const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
  if (an != bn) return 0;
  for (size_t k = 0; k < an; ++k)
    if (a[k] != b[k]) return 0;
  return 1;
}

static int sink(void *ctx, bcir_jer_event ev, size_t offset, const uint8_t *text, size_t len) {
  rf_builder *b = (rf_builder *)ctx;
  uint32_t x;
  switch (ev) {
    case BCIR_JER_EV_OBJECT_BEGIN:
    case BCIR_JER_EV_ARRAY_BEGIN:
      x = new_node(b, ev == BCIR_JER_EV_OBJECT_BEGIN ? N_OBJ : N_ARR);
      if (x == RF_NONE || b->depth > RF_DEPTH) return SINK_SPACE;
      place(b, x);
      b->stack[b->depth++] = x;
      return 0;
    case BCIR_JER_EV_OBJECT_END: { /* no member name twice in one object: the oracle's strict JSON */
      const rf_node *o = &b->nodes[b->stack[b->depth - 1u]];
      for (uint32_t m = o->first; m != RF_NONE; m = b->nodes[m].next)
        for (uint32_t k = b->nodes[m].next; k != RF_NONE; k = b->nodes[k].next)
          if (same(b->pool + b->nodes[m].off, b->nodes[m].len, b->pool + b->nodes[k].off, b->nodes[k].len))
            return SINK_DUPLICATE;
      b->depth--;
      return 0;
    }
    case BCIR_JER_EV_ARRAY_END:
      b->depth--;
      return 0;
    case BCIR_JER_EV_MEMBER_NAME:
      x = new_node(b, N_MEM);
      if (x == RF_NONE || !copy_text(b, x, text, len)) return SINK_SPACE;
      add_child(b, b->stack[b->depth - 1u], x);
      return 0;
    case BCIR_JER_EV_STRING:
      x = new_node(b, N_STR);
      if (x == RF_NONE || !copy_text(b, x, text, len)) return SINK_SPACE;
      place(b, x);
      return 0;
    case BCIR_JER_EV_NUMBER:
      x = new_node(b, N_NUM);
      if (x == RF_NONE || len > 0xFFFFFFFFu) return SINK_SPACE;
      b->nodes[x].off = (uint32_t)(text - b->data);
      b->nodes[x].len = (uint32_t)len;
      (void)offset;
      place(b, x);
      return 0;
    default:
      x = new_node(b, ev == BCIR_JER_EV_TRUE ? N_TRUE : ev == BCIR_JER_EV_FALSE ? N_FALSE : N_NULL);
      if (x == RF_NONE) return SINK_SPACE;
      place(b, x);
      return 0;
  }
}

/* `obj.get(name)`: the member's value node, or RF_NONE */
static uint32_t member(const rf_builder *b, uint32_t obj, const char *name) {
  size_t n = 0;
  while (name[n]) ++n;
  for (uint32_t m = b->nodes[obj].first; m != RF_NONE; m = b->nodes[m].next)
    if (same(b->pool + b->nodes[m].off, b->nodes[m].len, (const uint8_t *)name, n)) return b->nodes[m].first;
  return RF_NONE;
}

/* a node's value as `_parse_redfish_value` gives it */
static int node_value(const rf_builder *b, uint32_t x, int64_t *iv, double *fv) {
  if (x == RF_NONE) return RF_V_NONE;
  const rf_node *v = &b->nodes[x];
  int integer = 0;
  if (v->kind == N_NUM) {
    const uint8_t *s = b->data + v->off;
    return json_number(s, v->len, &integer) ? number_value(s, v->len, integer, iv, fv) : RF_V_NONE;
  }
  if (v->kind != N_STR || v->len > RF_NUMBER_BYTES) return RF_V_NONE;
  const uint8_t *s = b->pool + v->off;
  size_t lo = 0, hi = v->len;
  while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
  while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
  if (!json_number(s + lo, hi - lo, &integer)) return RF_V_NONE;
  return number_value(s + lo, hi - lo, integer, iv, fv);
}

/* Python's truth of a JSON value: a nonempty string, container, true, or a number other than zero */
static int truthy(const rf_builder *b, uint32_t x) {
  if (x == RF_NONE) return 0;
  const rf_node *v = &b->nodes[x];
  switch (v->kind) {
    case N_STR: return v->len != 0;
    case N_OBJ:
    case N_ARR: return v->first != RF_NONE;
    case N_TRUE: return 1;
    case N_NUM: {
      int64_t iv = 0;
      double fv = 0;
      int integer = 0;
      const uint8_t *s = b->data + v->off;
      if (!json_number(s, v->len, &integer)) return 1;
      if (integer) {
        for (uint32_t k = 0; k < v->len; ++k)
          if (s[k] >= '1' && s[k] <= '9') return 1;
        return 0;
      }
      if (!decimal_to_double(s, v->len, &fv)) return 1;
      (void)iv;
      return fv != 0.0; /* an infinity is true; an underflow to zero is false */
    }
    default: return 0;
  }
}

static long index_of(const bcir_prom_text *table, size_t n, const uint8_t *s, size_t len) {
  for (size_t k = 0; k < n; ++k)
    if (same(table[k].p, table[k].n, s, len)) return (long)k;
  return -1;
}

/* a str in {measured, modeled, simulated}, else measured */
static unsigned provenance_of(const rf_builder *b, uint32_t x) {
  static const char *const names[] = {"measured", "modeled", "simulated"};
  if (x == RF_NONE || b->nodes[x].kind != N_STR) return BCIR_PROM_MEASURED;
  for (unsigned k = 0; k < 3; ++k) {
    size_t n = 0;
    while (names[k][n]) ++n;
    if (same(b->pool + b->nodes[x].off, b->nodes[x].len, (const uint8_t *)names[k], n)) return k;
  }
  return BCIR_PROM_MEASURED;
}

static size_t up8(size_t n) { return (n + 7u) & ~(size_t)7u; }

typedef struct rf_layout {
  size_t stack, scratch, nodes, pool, total;
  uint32_t node_cap;
} rf_layout;

static int layout(size_t len, rf_layout *L) {
  bcir_jer_limits lim;
  bcir_prom_redfish_limits(&lim);
  size_t nodes = len + 2u; /* every node is at least one octet of the document, and a root */
  if (nodes > 0xFFFFFFF0u || nodes > (SIZE_MAX / 4u) / sizeof(rf_node)) return 0;
  L->node_cap = (uint32_t)nodes;
  L->stack = 0;
  L->scratch = up8(bcir_jer_stack_bytes(&lim));
  L->nodes = L->scratch + up8((size_t)lim.string_bytes);
  L->pool = L->nodes + up8(nodes * sizeof(rf_node));
  L->total = L->pool + up8(len + 1u);
  return 1;
}

size_t bcir_prom_redfish_workspace(size_t len) {
  rf_layout L;
  return len > BCIR_PROM_REDFISH_MAX_BYTES || !layout(len, &L) ? 0 : L.total;
}

int bcir_prom_redfish_read(const uint8_t *data, size_t len, const bcir_prom_text *known, size_t n_known,
                           const bcir_prom_text *units, size_t n_units, const bcir_prom_text *dims, size_t n_dims,
                           void *workspace, size_t workspace_cap, bcir_prom_reading *out, size_t cap, size_t *n) {
  if ((!data && len) || !n || (!out && cap) || (!known && n_known) || (!units && n_units) || (!dims && n_dims))
    return BCIR_PROM_ERR_ARG;
  *n = 0;
  if (len > BCIR_PROM_REDFISH_MAX_BYTES) return BCIR_PROM_ERR_JSON;
  rf_layout L;
  if (!layout(len, &L)) return BCIR_PROM_ERR_JSON;
  if (!workspace || workspace_cap < L.total) return BCIR_PROM_ERR_WORKSPACE;
  uint8_t *w = (uint8_t *)workspace;
  bcir_jer_limits lim;
  bcir_prom_redfish_limits(&lim);
  bcir_jer_diag diag;
  bcir_jer_level *stack = (bcir_jer_level *)(void *)(w + L.stack);
  uint64_t scanned = 0;
  bcir_jer_status js = bcir_jer_scan(data ? data : (const uint8_t *)"", len, &lim, stack, lim.depth, &scanned, &diag);
  if (js == BCIR_JER_OK) js = bcir_jer_validate_utf8(data ? data : (const uint8_t *)"", len, &diag);
  rf_builder b;
  b.nodes = (rf_node *)(void *)(w + L.nodes);
  b.n = 0;
  b.cap = L.node_cap;
  b.pool = w + L.pool;
  b.pool_used = 0;
  b.pool_cap = len + 1u;
  b.depth = 0;
  b.root = RF_NONE;
  b.data = data;
  if (js == BCIR_JER_OK)
    js = bcir_jer_parse(data ? data : (const uint8_t *)"", len, &lim, stack, lim.depth, w + L.scratch,
                        (size_t)lim.string_bytes, sink, &b, &diag);
  if (js != BCIR_JER_OK) return diag.sink_code == SINK_SPACE && js == BCIR_JER_SINK_REFUSED ? BCIR_PROM_ERR_WORKSPACE
                                                                                             : BCIR_PROM_ERR_JSON;
  /* the oracle's judgement of the report */
  if (b.root == RF_NONE || b.nodes[b.root].kind != N_OBJ) return BCIR_PROM_OK;
  uint32_t values = member(&b, b.root, "MetricValues");
  if (values == RF_NONE || b.nodes[values].kind != N_ARR) return BCIR_PROM_OK;
  size_t count = 0;
  for (int pass = 0; pass < 2; ++pass) { /* count, then write: a short output writes nothing */
    count = 0;
    for (uint32_t e = b.nodes[values].first; e != RF_NONE; e = b.nodes[e].next) {
      if (b.nodes[e].kind != N_OBJ) continue;
      int64_t iv = 0;
      double fv = 0;
      int kind = node_value(&b, member(&b, e, "MetricValue"), &iv, &fv);
      if (kind == RF_V_NONE) continue;
      uint32_t name = member(&b, e, "MetricProperty"); /* `get("MetricProperty") or get("MetricId")` */
      if (!truthy(&b, name)) name = member(&b, e, "MetricId");
      if (name == RF_NONE || b.nodes[name].kind != N_STR || !b.nodes[name].len) continue;
      if (b.nodes[name].len > RF_NAME_BYTES) continue;
      if (pass == 1) {
        if (count >= cap) return BCIR_PROM_ERR_SPACE;
        uint32_t oem = member(&b, e, "Oem"), bcir = RF_NONE;
        if (oem != RF_NONE && b.nodes[oem].kind == N_OBJ) bcir = member(&b, oem, "BCIR");
        if (bcir != RF_NONE && b.nodes[bcir].kind != N_OBJ) bcir = RF_NONE;
        uint32_t prov = bcir == RF_NONE ? RF_NONE : member(&b, bcir, "Provenance");
        uint32_t dim = bcir == RF_NONE ? RF_NONE : member(&b, bcir, "CostDim");
        uint32_t unit = bcir == RF_NONE ? RF_NONE : member(&b, bcir, "Unit");
        bcir_prom_reading *r = &out[count];
        r->name.p = b.pool + b.nodes[name].off;
        r->name.n = b.nodes[name].len;
        r->is_float = kind == RF_V_FLOAT;
        r->value = iv;
        r->fvalue = fv;
        r->provenance = provenance_of(&b, prov);
        r->known = index_of(known, n_known, r->name.p, r->name.n);
        r->unit = unit != RF_NONE && b.nodes[unit].kind == N_STR
                      ? index_of(units, n_units, b.pool + b.nodes[unit].off, b.nodes[unit].len)
                      : -1;
        r->cost_dim = dim != RF_NONE && b.nodes[dim].kind == N_STR
                          ? index_of(dims, n_dims, b.pool + b.nodes[dim].off, b.nodes[dim].len)
                          : -1;
      }
      ++count;
    }
    if (pass == 0 && count > cap) {
      *n = count;
      return BCIR_PROM_ERR_SPACE;
    }
  }
  *n = count;
  return BCIR_PROM_OK;
}
