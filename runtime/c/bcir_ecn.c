/*===- bcir_ecn.c - the runtime of the ECN encoders cgen generates (N3, IF-5) ------------------------------------===
 *
 * See bcir_ecn.h. Each function is the oracle's of the same role in `bcir/asn1/ecn_user.py`, `ecn_props.py` and
 * `ecn_transform.py`; where the oracle raises, this refuses, and where Python's iteration, truthiness or equality
 * decides what a value means, the helpers below decide it the same way.
 *===----------------------------------------------------------------------===*/
#include "bcir_ecn.h"

/* --- the writer's state --------------------------------------------------------------------------------------- */

static void zero(void *p, size_t n) {
  unsigned char *b = (unsigned char *)p;
  for (size_t k = 0; k < n; ++k) b[k] = 0;
}
static void copy(void *d, const void *s, size_t n) {
  unsigned char *a = (unsigned char *)d;
  const unsigned char *b = (const unsigned char *)s;
  for (size_t k = 0; k < n; ++k) a[k] = b[k];
}

void *bcir_ecn_alloc(bcir_ecn_writer *w, size_t size) {
  size_t at = (w->scratch_used + 15u) & ~(size_t)15u;
  if (at < w->scratch_used || at > w->scratch_cap || size > w->scratch_cap - at) return NULL;
  w->scratch_used = at + size;
  return w->scratch + at;
}

bcir_ecn_status bcir_ecn_refuse(bcir_ecn_writer *w, uint32_t why) {
  w->reason = why;
  return BCIR_ECN_REFUSED;
}

bcir_ecn_status bcir_ecn_begin(bcir_ecn_writer *w, uint8_t *out, size_t cap, void *scratch, size_t scratch_cap,
                               uint32_t n_names, uint32_t outer_name) {
  if (!w || (!out && cap) || (!scratch && scratch_cap) || outer_name >= n_names) return BCIR_ECN_ARG;
  zero(w, sizeof *w);
  w->out = out;
  w->cap_bits = cap > SIZE_MAX / 8u ? SIZE_MAX : cap * 8u;
  w->scratch = (uint8_t *)scratch;
  w->scratch_cap = scratch_cap;
  w->n_names = n_names;
  w->outer_name = outer_name;
  w->names = (bcir_ecn_name *)bcir_ecn_alloc(w, sizeof(bcir_ecn_name) * n_names);
  w->claims = (bcir_ecn_claim *)bcir_ecn_alloc(w, sizeof(bcir_ecn_claim) * n_names);
  if (!w->names || !w->claims) return BCIR_ECN_SCRATCH;
  zero(w->names, sizeof(bcir_ecn_name) * n_names);
  zero(w->claims, sizeof(bcir_ecn_claim) * n_names);
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_enter(bcir_ecn_writer *w) {
  if (w->depth >= BCIR_ECN_MAX_DEPTH) return BCIR_ECN_DEPTH;
  w->depth++;
  return BCIR_ECN_OK;
}
void bcir_ecn_leave(bcir_ecn_writer *w) { w->depth--; }

static int bit_at(const bcir_ecn_writer *w, size_t index) { return (w->out[index >> 3] >> (7u - (index & 7u))) & 1u; }
static void set_bit(bcir_ecn_writer *w, size_t index, int bit) {
  uint8_t mask = (uint8_t)(0x80u >> (index & 7u));
  if (bit) w->out[index >> 3] |= mask;
  else w->out[index >> 3] &= (uint8_t)~mask;
}

bcir_ecn_status bcir_ecn_put_bit(bcir_ecn_writer *w, int bit) {
  if (w->len >= w->cap_bits) return BCIR_ECN_CAPACITY;
  set_bit(w, w->len++, bit != 0);
  return BCIR_ECN_OK;
}

#define TRY(x)                               \
  do {                                       \
    bcir_ecn_status try_s_ = (x);            \
    if (try_s_ != BCIR_ECN_OK) return try_s_; \
  } while (0)

/* `_padding_bits(padding, pattern, count, where)`: nothing for a count of zero or less, whatever the pattern */
bcir_ecn_status bcir_ecn_pad_bits(bcir_ecn_writer *w, const bcir_ecn_pad *pad, int64_t count) {
  if (count <= 0) return BCIR_ECN_OK;
  if (pad->padding == BCIR_ECN_PAD_PATTERN && (!pad->fillable || !pad->pattern.n))
    return bcir_ecn_refuse(w, BCIR_ECN_WHY_PATTERN);
  for (int64_t k = 0; k < count; ++k) {
    int bit = 0;
    if (pad->padding == BCIR_ECN_PAD_ONE) bit = 1;
    else if (pad->padding == BCIR_ECN_PAD_PATTERN) bit = pad->pattern.b[(uint64_t)k % pad->pattern.n];
    TRY(bcir_ecn_put_bit(w, bit));
  }
  return BCIR_ECN_OK;
}

/* `PreAlignment.apply`: the fewest bits making the encoding a multiple of the unit (22.2.3.1) */
bcir_ecn_status bcir_ecn_prealign_apply(bcir_ecn_writer *w, const bcir_ecn_prealign *pre) {
  if (!pre || pre->unit <= 1u) return BCIR_ECN_OK;
  size_t rem = w->len % pre->unit;
  return bcir_ecn_pad_bits(w, &pre->pad, rem ? (int64_t)(pre->unit - rem) : 0);
}

bcir_ecn_status bcir_ecn_mark_start(bcir_ecn_writer *w, uint32_t name) {
  w->names[name].has_start = 1;
  w->names[name].start = w->len;
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_record_value(bcir_ecn_writer *w, uint32_t name, const bcir_ecn_value *v) {
  if (v->kind == BCIR_ECN_V_INT || v->kind == BCIR_ECN_V_BOOL) {
    w->names[name].has_value = 1;
    w->names[name].value = v->i;
  }
  return BCIR_ECN_OK;
}

static bcir_ecn_status value_of(bcir_ecn_writer *w, uint32_t name, int64_t *out) {
  if (!w->names[name].has_value) return bcir_ecn_refuse(w, BCIR_ECN_WHY_NO_VALUE);
  *out = w->names[name].value;
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_reserve(bcir_ecn_writer *w, uint32_t name, uint32_t width, uint32_t form) {
  bcir_ecn_name *e = &w->names[name];
  if (e->reserved) return bcir_ecn_refuse(w, BCIR_ECN_WHY_RESERVED_TWICE);
  e->reserved = 1;
  e->slot_at = w->len;
  e->slot_width = width;
  e->slot_form = (uint8_t)form;
  for (uint32_t k = 0; k < width; ++k) TRY(bcir_ecn_put_bit(w, 0));
  return BCIR_ECN_OK;
}

/* `BitWriter.patch`: a reserved field set once, its value fitting its form and width */
bcir_ecn_status bcir_ecn_patch_int(bcir_ecn_writer *w, uint32_t name, int64_t value) {
  bcir_ecn_name *e = &w->names[name];
  if (!e->reserved) return bcir_ecn_refuse(w, BCIR_ECN_WHY_NOT_RESERVED);
  if (e->patched) return bcir_ecn_refuse(w, BCIR_ECN_WHY_SET_TWICE);
  uint32_t width = e->slot_width;
  uint64_t encoded;
  if (e->slot_form == BCIR_ECN_FORM_TWOS) {
    if (width == 0) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT); /* `1 << -1`: Python's ValueError */
    if (width < 64) {
      int64_t lo = -((int64_t)1 << (width - 1)), hi = ((int64_t)1 << (width - 1)) - 1;
      if (value < lo || value > hi) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    }
    encoded = width >= 64 ? (uint64_t)value : (uint64_t)value & (((uint64_t)1 << width) - 1u);
  } else {
    if (value < 0) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    if (width && width < 64 && ((uint64_t)value >> width)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    encoded = (uint64_t)value;
  }
  for (uint32_t k = 0; k < width; ++k) {
    uint32_t shift = width - 1u - k;
    int bit = shift >= 64u ? (e->slot_form == BCIR_ECN_FORM_TWOS && value < 0) : (int)((encoded >> shift) & 1u);
    set_bit(w, e->slot_at + k, bit);
  }
  e->patched = 1;
  return BCIR_ECN_OK;
}

static int is_int(const bcir_ecn_value *v) { return v->kind == BCIR_ECN_V_INT || v->kind == BCIR_ECN_V_BOOL; }

bcir_ecn_status bcir_ecn_patch(bcir_ecn_writer *w, uint32_t name, const bcir_ecn_value *v) {
  if (!is_int(v)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* a comparison with an int: TypeError */
  return bcir_ecn_patch_int(w, name, v->i);
}

/* --- values --------------------------------------------------------------------------------------------------- */

int bcir_ecn_truthy(const bcir_ecn_value *v) {
  switch (v->kind) {
    case BCIR_ECN_V_NONE: return 0;
    case BCIR_ECN_V_INT:
    case BCIR_ECN_V_BOOL: return v->i != 0;
    case BCIR_ECN_V_COMPOSITE: return 1; /* a dataclass: always true */
    default: return v->n != 0;
  }
}

/* a NUL-terminated UTF-8 name against a str's code points */
static int str_equals(const bcir_ecn_value *v, const char *name) {
  if (v->kind != BCIR_ECN_V_STR) return 0;
  const unsigned char *p = (const unsigned char *)name;
  size_t k = 0;
  while (*p) {
    uint32_t c = *p++;
    int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (more) c &= 0x3Fu >> more;
    while (more-- > 0 && *p) c = (c << 6) | (*p++ & 0x3Fu);
    if (k >= v->n || v->str[k] != c) return 0;
    ++k;
  }
  return k == v->n;
}
int bcir_ecn_str_is(const bcir_ecn_value *v, const char *name) { return str_equals(v, name); }

const bcir_ecn_value *bcir_ecn_get(const bcir_ecn_value *v, const char *name, int *is_dict) {
  *is_dict = v->kind == BCIR_ECN_V_DICT;
  if (!*is_dict) return NULL;
  for (size_t k = 0; k < v->n; ++k)
    if (str_equals(&v->keys[k], name)) return &v->items[k];
  return NULL;
}

static bcir_ecn_value *new_values(bcir_ecn_writer *w, size_t n) {
  if (n > SIZE_MAX / sizeof(bcir_ecn_value)) return NULL;
  bcir_ecn_value *v = (bcir_ecn_value *)bcir_ecn_alloc(w, sizeof(bcir_ecn_value) * (n ? n : 1u));
  if (v) zero(v, sizeof(bcir_ecn_value) * (n ? n : 1u));
  return v;
}
static bcir_ecn_status make_int(bcir_ecn_writer *w, uint32_t kind, int64_t i, const bcir_ecn_value **out) {
  bcir_ecn_value *v = new_values(w, 1);
  if (!v) return BCIR_ECN_SCRATCH;
  v->kind = kind;
  v->i = i;
  *out = v;
  return BCIR_ECN_OK;
}
/* a bitstring: a tuple of ints */
static bcir_ecn_status make_bits(bcir_ecn_writer *w, size_t n, bcir_ecn_value **items, const bcir_ecn_value **out) {
  bcir_ecn_value *v = new_values(w, 1);
  bcir_ecn_value *b = new_values(w, n);
  if (!v || !b) return BCIR_ECN_SCRATCH;
  for (size_t k = 0; k < n; ++k) b[k].kind = BCIR_ECN_V_INT;
  v->kind = BCIR_ECN_V_LIST;
  v->n = n;
  v->items = b;
  *items = b;
  *out = v;
  return BCIR_ECN_OK;
}

/* `list(value)`: what Python's iteration yields */
static bcir_ecn_status iterate(bcir_ecn_writer *w, const bcir_ecn_value *v, bcir_ecn_value **items, size_t *n) {
  size_t count = v->n;
  bcir_ecn_value *out;
  switch (v->kind) {
    case BCIR_ECN_V_STR:
    case BCIR_ECN_V_BYTES:
    case BCIR_ECN_V_LIST:
    case BCIR_ECN_V_DICT:
      out = new_values(w, count);
      if (!out) return BCIR_ECN_SCRATCH;
      for (size_t k = 0; k < count; ++k) {
        if (v->kind == BCIR_ECN_V_STR) {
          out[k].kind = BCIR_ECN_V_STR;
          out[k].str = v->str + k;
          out[k].n = 1;
        } else if (v->kind == BCIR_ECN_V_BYTES) {
          out[k].kind = BCIR_ECN_V_INT;
          out[k].i = v->bytes[k];
        } else {
          out[k] = v->kind == BCIR_ECN_V_DICT ? v->keys[k] : v->items[k];
        }
      }
      *items = out;
      *n = count;
      return BCIR_ECN_OK;
    default: return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* not iterable: TypeError */
  }
}

bcir_ecn_status bcir_ecn_iterate(bcir_ecn_writer *w, const bcir_ecn_value *v, bcir_ecn_value **items, size_t *n) {
  return iterate(w, v, items, n);
}

bcir_ecn_status bcir_ecn_elements(bcir_ecn_writer *w, const bcir_ecn_value *v, bcir_ecn_value **items, size_t *n) {
  if (v->kind == BCIR_ECN_V_COMPOSITE) { /* `value.elements if isinstance(value, Composite) else value` */
    bcir_ecn_value *out = new_values(w, v->n);
    if (!out) return BCIR_ECN_SCRATCH;
    for (size_t k = 0; k < v->n; ++k) out[k] = v->items[k];
    *items = out;
    *n = v->n;
    return BCIR_ECN_OK;
  }
  return iterate(w, v, items, n);
}

bcir_ecn_status bcir_ecn_alternative(bcir_ecn_writer *w, const bcir_ecn_value *v, const bcir_ecn_value **name,
                                     const bcir_ecn_value **chosen) {
  if (v->kind == BCIR_ECN_V_DICT) {
    if (v->n != 1) return bcir_ecn_refuse(w, BCIR_ECN_WHY_ALTERNATIVE);
    *name = &v->keys[0];
    *chosen = &v->items[0];
    return BCIR_ECN_OK;
  }
  bcir_ecn_value *items;
  size_t n;
  TRY(iterate(w, v, &items, &n)); /* `name, chosen = value` */
  if (n != 2) return bcir_ecn_refuse(w, BCIR_ECN_WHY_ALTERNATIVE);
  *name = &items[0];
  *chosen = &items[1];
  return BCIR_ECN_OK;
}

/* Python's `a == b` between a value and an int, as tuple and list membership use it */
static int eq_int(const bcir_ecn_value *v, int64_t k) { return is_int(v) && v->i == k; }

/* `_int_from_bits(bits, form)` over a value's elements, each read by its truth */
static bcir_ecn_status int_from_bits(bcir_ecn_writer *w, const bcir_ecn_value *v, uint32_t form, int64_t *out) {
  bcir_ecn_value *items;
  size_t n;
  TRY(iterate(w, v, &items, &n));
  if (!n) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
  uint64_t acc = 0;
  for (size_t k = 0; k < n; ++k) {
    if (acc >> 62) return BCIR_ECN_RANGE;
    acc = (acc << 1) | (uint64_t)bcir_ecn_truthy(&items[k]);
  }
  if (form == BCIR_ECN_FORM_TWOS && bcir_ecn_truthy(&items[0])) {
    /* out - 2**n: n is at most 63 here, as acc's top bits were clear */
    *out = (int64_t)acc - (int64_t)((uint64_t)1 << (n - 1)) - (int64_t)((uint64_t)1 << (n - 1));
  } else {
    *out = (int64_t)acc;
  }
  return BCIR_ECN_OK;
}

/* `_minimal_bits(value, form)` padded to `width` (-1: as it is): `IntToBits.apply_one` */
static bcir_ecn_status int_to_bits(bcir_ecn_writer *w, int64_t value, uint32_t form, int64_t width,
                                   const bcir_ecn_value **out) {
  uint32_t used = 1;
  if (form == BCIR_ECN_FORM_POSITIVE) {
    if (value < 0) return bcir_ecn_refuse(w, BCIR_ECN_WHY_NEGATIVE);
    while (used < 64 && ((uint64_t)value >> used)) ++used;
  } else {
    while (used < 64) {
      int64_t lo = -((int64_t)1 << (used - 1)), hi = ((int64_t)1 << (used - 1)) - 1;
      if (value >= lo && value <= hi) break;
      ++used;
    }
  }
  size_t total = used;
  if (width >= 0) {
    if ((int64_t)used > width) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    total = (size_t)width;
  }
  bcir_ecn_value *bits;
  TRY(make_bits(w, total, &bits, out));
  int lead = (int)(((uint64_t)value >> (used - 1)) & 1u);
  int fill = form == BCIR_ECN_FORM_POSITIVE ? 0 : lead;
  for (size_t k = 0; k < total; ++k) {
    size_t from_right = total - 1 - k;
    bits[k].i = from_right < used ? (int64_t)(((uint64_t)value >> from_right) & 1u) : fill;
  }
  return BCIR_ECN_OK;
}

/* a bitstring element list against a constant bitstring, by Python's tuple equality */
static int bits_equal(const bcir_ecn_value *items, size_t n, const bcir_ecn_bits *c) {
  if (n != c->n) return 0;
  for (size_t k = 0; k < n; ++k)
    if (!eq_int(&items[k], c->b[k])) return 0;
  return 1;
}
static bcir_ecn_status bits_value(bcir_ecn_writer *w, const bcir_ecn_bits *c, const bcir_ecn_value **out) {
  bcir_ecn_value *bits;
  TRY(make_bits(w, c->n, &bits, out));
  for (uint32_t k = 0; k < c->n; ++k) bits[k].i = c->b[k];
  return BCIR_ECN_OK;
}

static bcir_ecn_status one_char(bcir_ecn_writer *w, uint32_t point, const bcir_ecn_value **out) {
  bcir_ecn_value *v = new_values(w, 1);
  uint32_t *c = (uint32_t *)bcir_ecn_alloc(w, sizeof(uint32_t));
  if (!v || !c) return BCIR_ECN_SCRATCH;
  *c = point;
  v->kind = BCIR_ECN_V_STR;
  v->str = c;
  v->n = 1;
  *out = v;
  return BCIR_ECN_OK;
}

/* `Transform.apply_one` for the transforms that map a Composite's elements one by one */
static bcir_ecn_status apply_one(bcir_ecn_writer *w, const bcir_ecn_transform *t, const bcir_ecn_value *v,
                                 const bcir_ecn_value **out) {
  switch (t->kind) {
    case BCIR_ECN_T_INT_TO_INT: {
      if (!is_int(v)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      int64_t x = v->i, r;
      switch (t->op) {
        case BCIR_ECN_OP_INCREMENT:
          if (__builtin_add_overflow(x, t->operand, &r)) return BCIR_ECN_RANGE;
          break;
        case BCIR_ECN_OP_DECREMENT:
        case BCIR_ECN_OP_SUBTRACT:
          if (__builtin_sub_overflow(x, t->operand, &r)) return BCIR_ECN_RANGE;
          break;
        case BCIR_ECN_OP_MULTIPLY:
          if (__builtin_mul_overflow(x, t->operand, &r)) return BCIR_ECN_RANGE;
          break;
        case BCIR_ECN_OP_DIVIDE: /* 24.3.7: toward zero */
          if (x == INT64_MIN) return BCIR_ECN_RANGE;
          r = (x < 0 ? -x : x) / t->operand;
          if (x < 0) r = -r;
          break;
        case BCIR_ECN_OP_NEGATE:
          if (x == INT64_MIN) return BCIR_ECN_RANGE;
          r = -x;
          break;
        case BCIR_ECN_OP_MODULO:
          if (x == INT64_MIN) return BCIR_ECN_RANGE;
          r = x % t->operand; /* value - divide(value) * n, the division toward zero */
          break;
        default: return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      }
      return make_int(w, BCIR_ECN_V_INT, r, out);
    }
    case BCIR_ECN_T_INT_TO_BITS:
      if (!is_int(v)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      return int_to_bits(w, v->i, t->form, t->width, out);
    case BCIR_ECN_T_BOOL_TO_BOOL: return make_int(w, BCIR_ECN_V_BOOL, !bcir_ecn_truthy(v), out);
    case BCIR_ECN_T_BOOL_TO_INT: {
      int truth = bcir_ecn_truthy(v);
      return make_int(w, BCIR_ECN_V_INT, t->flag ? !truth : truth, out);
    }
    case BCIR_ECN_T_INT_TO_BOOL: {
      int in_true = 0, in_false = 0;
      for (uint32_t k = 0; k < t->n_true; ++k) in_true |= eq_int(v, t->true_is[k]);
      for (uint32_t k = 0; k < t->n_false; ++k) in_false |= eq_int(v, t->false_is[k]);
      int has_true = (t->flag2 & 1u) != 0, has_false = (t->flag2 & 2u) != 0, r;
      if (has_true && has_false) {
        if (in_true) r = 1;
        else if (in_false) r = 0;
        else return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      } else if (has_true) {
        r = in_true;
      } else if (has_false) {
        r = !in_false;
      } else {
        r = t->flag ? eq_int(v, 0) : !eq_int(v, 0);
      }
      return make_int(w, BCIR_ECN_V_BOOL, r, out);
    }
    case BCIR_ECN_T_INT_TO_CHARS: {
      if (!is_int(v)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      char digits[24];
      int nd = 0;
      uint64_t mag = v->i < 0 ? (uint64_t)0 - (uint64_t)v->i : (uint64_t)v->i;
      do {
        digits[nd++] = (char)('0' + (int)(mag % 10u));
        mag /= 10u;
      } while (mag);
      int sign = v->i < 0 ? '-' : (t->flag ? '+' : 0);
      size_t len = (size_t)nd + (sign ? 1u : 0u), total = len;
      if (t->width >= 0) {
        if ((int64_t)len > t->width) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
        total = (size_t)t->width;
      }
      bcir_ecn_value *s = new_values(w, 1);
      uint32_t *c = (uint32_t *)bcir_ecn_alloc(w, sizeof(uint32_t) * (total ? total : 1u));
      if (!s || !c) return BCIR_ECN_SCRATCH;
      size_t at = 0;
      for (; at < total - len; ++at) c[at] = t->flag2 ? ' ' : '0';
      if (sign) c[at++] = (uint32_t)sign;
      while (nd > 0) c[at++] = (uint32_t)digits[--nd];
      s->kind = BCIR_ECN_V_STR;
      s->str = c;
      s->n = total;
      *out = s;
      return BCIR_ECN_OK;
    }
    case BCIR_ECN_T_BITS_TO_INT: {
      int64_t r;
      TRY(int_from_bits(w, v, t->form, &r));
      return make_int(w, BCIR_ECN_V_INT, r, out);
    }
    case BCIR_ECN_T_CHAR_TO_BITS: {
      if (v->kind != BCIR_ECN_V_STR && v->kind != BCIR_ECN_V_BYTES && v->kind != BCIR_ECN_V_LIST &&
          v->kind != BCIR_ECN_V_DICT)
        return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* `len(value)`: TypeError */
      if (v->n != 1) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      if (t->op == BCIR_ECN_CHARS_MAPPED) {
        if (v->kind == BCIR_ECN_V_STR)
          for (uint32_t k = 0; k < t->n_chars; ++k)
            if (t->chars[k] == v->str[0]) return bits_value(w, &t->from[k], out);
        return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      }
      if (t->op == BCIR_ECN_CHARS_COMPACT) {
        if (v->kind == BCIR_ECN_V_STR)
          for (uint32_t k = 0; k < t->n_chars; ++k)
            if (t->chars[k] == v->str[0]) return int_to_bits(w, (int64_t)k, BCIR_ECN_FORM_POSITIVE, t->width, out);
        return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      }
      int64_t point; /* `ord(value)`: a str or a bytes of one */
      if (v->kind == BCIR_ECN_V_STR) point = v->str[0];
      else if (v->kind == BCIR_ECN_V_BYTES) point = v->bytes[0];
      else return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      return int_to_bits(w, point, BCIR_ECN_FORM_POSITIVE, t->width, out);
    }
    case BCIR_ECN_T_BITS_TO_CHAR: {
      if (t->op == BCIR_ECN_CHARS_MAPPED) {
        bcir_ecn_value *items;
        size_t n;
        TRY(iterate(w, v, &items, &n));
        for (uint32_t k = 0; k < t->n_bits; ++k)
          if (bits_equal(items, n, &t->from[k])) return one_char(w, t->chars[k], out);
        return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      }
      int64_t number;
      TRY(int_from_bits(w, v, BCIR_ECN_FORM_POSITIVE, &number));
      if (number > 32767) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
      return one_char(w, (uint32_t)number, out);
    }
    case BCIR_ECN_T_BIT_TO_BITS: {
      int truth = bcir_ecn_truthy(v);
      if (!(truth ? t->one_ok : t->zero_ok)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_PATTERN);
      return bits_value(w, truth ? &t->one : &t->zero, out);
    }
    case BCIR_ECN_T_BITS_TO_BITS: {
      bcir_ecn_value *items;
      size_t n;
      TRY(iterate(w, v, &items, &n));
      for (uint32_t k = 0; k < t->n_bits; ++k)
        if (bits_equal(items, n, &t->from[k])) return bits_value(w, &t->to[k], out);
      return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
    }
    default: return bcir_ecn_refuse(w, BCIR_ECN_WHY_TRANSFORM);
  }
}

static bcir_ecn_status make_composite(bcir_ecn_writer *w, bcir_ecn_value *items, size_t n, uint32_t unit,
                                      const bcir_ecn_value **out) {
  bcir_ecn_value *c = new_values(w, 1);
  if (!c) return BCIR_ECN_SCRATCH;
  c->kind = BCIR_ECN_V_COMPOSITE;
  c->items = items;
  c->n = n;
  c->unit = unit;
  *out = c;
  return BCIR_ECN_OK;
}

/* `Transform.apply`: the six that make or unmake a Composite take the value whole; the others map its elements */
static bcir_ecn_status apply(bcir_ecn_writer *w, const bcir_ecn_transform *t, const bcir_ecn_value *v,
                             const bcir_ecn_value **out) {
  bcir_ecn_value *items;
  size_t n;
  switch (t->kind) {
    case BCIR_ECN_T_CHARS_TO_COMPOSITE:
      TRY(iterate(w, v, &items, &n));
      return make_composite(w, items, n, 0, out);
    case BCIR_ECN_T_BITS_TO_COMPOSITE: {
      TRY(iterate(w, v, &items, &n));
      if (!t->unit || n % t->unit) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
      size_t m = n / t->unit;
      bcir_ecn_value *chunks = new_values(w, m);
      if (!chunks) return BCIR_ECN_SCRATCH;
      for (size_t k = 0; k < m; ++k) {
        chunks[k].kind = BCIR_ECN_V_LIST;
        chunks[k].items = items + k * t->unit;
        chunks[k].n = t->unit;
      }
      return make_composite(w, chunks, m, t->unit, out);
    }
    case BCIR_ECN_T_OCTETS_TO_COMPOSITE: {
      TRY(iterate(w, v, &items, &n));
      bcir_ecn_value *chunks = new_values(w, n);
      if (!chunks) return BCIR_ECN_SCRATCH;
      for (size_t k = 0; k < n; ++k) {
        if (!is_int(&items[k])) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* `octet >> shift` */
        bcir_ecn_value *bits;
        const bcir_ecn_value *chunk;
        TRY(make_bits(w, 8, &bits, &chunk));
        for (int s = 0; s < 8; ++s) bits[s].i = (int64_t)(((uint64_t)items[k].i >> (7 - s)) & 1u);
        chunks[k] = *chunk;
      }
      return make_composite(w, chunks, n, 8, out);
    }
    case BCIR_ECN_T_COMPOSITE_TO_CHARS: {
      if (v->kind != BCIR_ECN_V_COMPOSITE) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      size_t total = 0;
      for (size_t k = 0; k < v->n; ++k) {
        if (v->items[k].kind != BCIR_ECN_V_STR) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* `''.join` */
        total += v->items[k].n;
      }
      bcir_ecn_value *s = new_values(w, 1);
      uint32_t *c = (uint32_t *)bcir_ecn_alloc(w, sizeof(uint32_t) * (total ? total : 1u));
      if (!s || !c) return BCIR_ECN_SCRATCH;
      size_t at = 0;
      for (size_t k = 0; k < v->n; ++k)
        for (size_t j = 0; j < v->items[k].n; ++j) c[at++] = v->items[k].str[j];
      s->kind = BCIR_ECN_V_STR;
      s->str = c;
      s->n = total;
      *out = s;
      return BCIR_ECN_OK;
    }
    case BCIR_ECN_T_COMPOSITE_TO_BITS: {
      if (v->kind != BCIR_ECN_V_COMPOSITE) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      size_t total = 0;
      bcir_ecn_value **parts = (bcir_ecn_value **)bcir_ecn_alloc(w, sizeof(bcir_ecn_value *) * (v->n ? v->n : 1u));
      size_t *counts = (size_t *)bcir_ecn_alloc(w, sizeof(size_t) * (v->n ? v->n : 1u));
      if (!parts || !counts) return BCIR_ECN_SCRATCH;
      for (size_t k = 0; k < v->n; ++k) {
        TRY(iterate(w, &v->items[k], &parts[k], &counts[k]));
        total += counts[k];
      }
      bcir_ecn_value *flat = new_values(w, total);
      bcir_ecn_value *l = new_values(w, 1);
      if (!flat || !l) return BCIR_ECN_SCRATCH;
      size_t at = 0;
      for (size_t k = 0; k < v->n; ++k)
        for (size_t j = 0; j < counts[k]; ++j) flat[at++] = parts[k][j];
      l->kind = BCIR_ECN_V_LIST;
      l->items = flat;
      l->n = total;
      *out = l;
      return BCIR_ECN_OK;
    }
    case BCIR_ECN_T_COMPOSITE_TO_OCTETS: {
      if (v->kind != BCIR_ECN_V_COMPOSITE) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
      if (v->unit != 8) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
      bcir_ecn_value *s = new_values(w, 1);
      uint8_t *b = (uint8_t *)bcir_ecn_alloc(w, v->n ? v->n : 1u);
      if (!s || !b) return BCIR_ECN_SCRATCH;
      for (size_t k = 0; k < v->n; ++k) {
        int64_t octet;
        TRY(int_from_bits(w, &v->items[k], BCIR_ECN_FORM_POSITIVE, &octet));
        if (octet > 255) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT); /* `bytes(...)`: ValueError */
        b[k] = (uint8_t)octet;
      }
      s->kind = BCIR_ECN_V_BYTES;
      s->bytes = b;
      s->n = v->n;
      *out = s;
      return BCIR_ECN_OK;
    }
    default:
      if (v->kind == BCIR_ECN_V_COMPOSITE) {
        bcir_ecn_value *mapped = new_values(w, v->n);
        if (!mapped) return BCIR_ECN_SCRATCH;
        for (size_t k = 0; k < v->n; ++k) {
          const bcir_ecn_value *r;
          TRY(apply_one(w, t, &v->items[k], &r));
          mapped[k] = *r;
        }
        return make_composite(w, mapped, v->n, v->unit, out);
      }
      return apply_one(w, t, v, out);
  }
}

bcir_ecn_status bcir_ecn_transform_apply(bcir_ecn_writer *w, const bcir_ecn_chain *chain, const bcir_ecn_value *v,
                                         const bcir_ecn_value **out) {
  *out = v;
  if (!chain) return BCIR_ECN_OK;
  for (uint32_t k = 0; k < chain->n; ++k) TRY(apply(w, &chain->t[k], *out, out));
  return BCIR_ECN_OK;
}

/* `reversible_one`, Table 6: `divide:n` exactly for a multiple of n, `modulo:n` never; the others as the generator
 * read them from their lists */
static bcir_ecn_status reversible_one(bcir_ecn_writer *w, const bcir_ecn_transform *t, const bcir_ecn_value *v,
                                      int *ok) {
  if (t->kind == BCIR_ECN_T_INT_TO_INT) {
    if (t->op == BCIR_ECN_OP_MODULO) {
      *ok = 0;
    } else if (t->op == BCIR_ECN_OP_DIVIDE) {
      if (!is_int(v)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* `value % n`: TypeError */
      *ok = v->i % t->operand == 0;
    } else {
      *ok = 1;
    }
    return BCIR_ECN_OK;
  }
  *ok = (int)t->reversible;
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_determinant(bcir_ecn_writer *w, const bcir_ecn_chain *chain, const bcir_ecn_value *v,
                                     const bcir_ecn_value **out) {
  *out = v;
  if (!chain) return BCIR_ECN_OK;
  const bcir_ecn_value *value = v;
  for (uint32_t k = 0; k < chain->n; ++k) { /* `TransformChain.reversible`, then `apply` */
    const bcir_ecn_transform *t = &chain->t[k];
    int ok = 1;
    if (value->kind == BCIR_ECN_V_COMPOSITE) {
      for (size_t j = 0; j < value->n && ok; ++j) TRY(reversible_one(w, t, &value->items[j], &ok));
    } else {
      TRY(reversible_one(w, t, value, &ok));
    }
    if (!ok) return bcir_ecn_refuse(w, BCIR_ECN_WHY_REVERSIBLE);
    TRY(apply(w, t, value, &value));
  }
  return bcir_ecn_transform_apply(w, chain, v, out);
}

static bcir_ecn_status determinant_int(bcir_ecn_writer *w, const bcir_ecn_chain *chain, uint32_t kind, int64_t x,
                                       const bcir_ecn_value **out) {
  const bcir_ecn_value *v;
  TRY(make_int(w, kind, x, &v));
  return bcir_ecn_determinant(w, chain, v, out);
}

/* a `field-to-be-used` field's value, through its DECODER-TRANSFORMS */
static bcir_ecn_status recovered(bcir_ecn_writer *w, uint32_t ref, const bcir_ecn_chain *dec,
                                 const bcir_ecn_value **out) {
  int64_t carried;
  TRY(value_of(w, ref, &carried));
  const bcir_ecn_value *v;
  TRY(make_int(w, BCIR_ECN_V_INT, carried, &v));
  return bcir_ecn_transform_apply(w, dec, v, out);
}

/* --- determinants, pointers, handles ---------------------------------------------------------------------------- */

bcir_ecn_status bcir_ecn_start_record(bcir_ecn_writer *w, const bcir_ecn_start_pointer *sp) {
  if (!sp) return BCIR_ECN_OK;
  if (!w->names[sp->ref].has_start) return bcir_ecn_refuse(w, BCIR_ECN_WHY_NO_START);
  size_t offset = w->len - w->names[sp->ref].start;
  if (!sp->unit || offset % sp->unit) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
  const bcir_ecn_value *v;
  TRY(determinant_int(w, sp->enc, BCIR_ECN_V_INT, (int64_t)(offset / sp->unit), &v));
  return bcir_ecn_patch(w, sp->ref, v);
}

bcir_ecn_status bcir_ecn_space_record(bcir_ecn_writer *w, const bcir_ecn_space_det *d, size_t space_bits) {
  if (!d) return BCIR_ECN_OK;
  if (d->det == BCIR_ECN_DET_CONTAINER) return bcir_ecn_claim_end(w, d->ref);
  if (!d->unit || space_bits % d->unit) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
  int64_t count = (int64_t)(space_bits / d->unit);
  const bcir_ecn_value *v;
  if (d->det == BCIR_ECN_DET_SET) {
    TRY(determinant_int(w, d->enc, BCIR_ECN_V_INT, count, &v));
    return bcir_ecn_patch(w, d->ref, v);
  }
  TRY(recovered(w, d->ref, d->dec, &v));
  return eq_int(v, count) ? BCIR_ECN_OK : bcir_ecn_refuse(w, BCIR_ECN_WHY_DISAGREES);
}

bcir_ecn_status bcir_ecn_exhibit(bcir_ecn_writer *w, const bcir_ecn_handle *h, size_t start) {
  if (!h || h->state == BCIR_ECN_HANDLE_NONE) return BCIR_ECN_OK;
  if (h->state == BCIR_ECN_HANDLE_REFUSE) return bcir_ecn_refuse(w, BCIR_ECN_WHY_HANDLE);
  if (h->state == BCIR_ECN_HANDLE_RANGE) return BCIR_ECN_RANGE;
  int64_t value = 0;
  for (uint32_t k = 0; k < h->n_positions; ++k) {
    size_t index = start + h->positions[k];
    if (index < start || index >= w->len) return bcir_ecn_refuse(w, BCIR_ECN_WHY_HANDLE);
    value = (value << 1) | bit_at(w, index);
  }
  for (uint32_t k = 0; k < h->n_ranges; ++k)
    if (h->ranges[2 * k] <= value && value <= h->ranges[2 * k + 1]) return BCIR_ECN_OK;
  return bcir_ecn_refuse(w, BCIR_ECN_WHY_HANDLE);
}

/* --- containers and scopes ------------------------------------------------------------------------------------- */

bcir_ecn_status bcir_ecn_open_container(bcir_ecn_writer *w, uint32_t name, int locatable, int is_pdu) {
  for (uint32_t k = 0; k < w->n_containers; ++k)
    if (w->containers[k].name == name) return bcir_ecn_refuse(w, BCIR_ECN_WHY_CONTAINER);
  if (w->n_containers >= BCIR_ECN_MAX_DEPTH) return BCIR_ECN_DEPTH;
  bcir_ecn_container *c = &w->containers[w->n_containers++];
  c->name = name;
  c->at = w->len;
  c->locatable = (uint32_t)(locatable || is_pdu);
  c->is_pdu = (uint32_t)(is_pdu != 0);
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_close_container(bcir_ecn_writer *w, uint32_t name, size_t *size) {
  if (!w->n_containers || w->containers[w->n_containers - 1].name != name)
    return bcir_ecn_refuse(w, BCIR_ECN_WHY_CONTAINER);
  size_t at = w->containers[--w->n_containers].at;
  bcir_ecn_claim *claim = &w->claims[name];
  if (claim->set) {
    claim->set = 0;
    if (claim->offset != w->len) return bcir_ecn_refuse(w, BCIR_ECN_WHY_CLAIM);
  }
  if (size) *size = w->len - at;
  return BCIR_ECN_OK;
}

/* `claim_container_end`: the end of an open container (or of the PDU, #OUTER) is where this element's ends */
bcir_ecn_status bcir_ecn_claim_end(bcir_ecn_writer *w, uint32_t name) {
  if (name != w->outer_name) {
    int found = 0;
    uint32_t locatable = 0;
    for (uint32_t k = 0; k < w->n_containers; ++k)
      if (w->containers[k].name == name) {
        found = 1;
        locatable = w->containers[k].locatable;
      }
    if (!found || !locatable) return bcir_ecn_refuse(w, BCIR_ECN_WHY_CLAIM);
  } else {
    for (uint32_t k = 0; k < w->n_containers; ++k)
      if (!w->containers[k].is_pdu) return bcir_ecn_refuse(w, BCIR_ECN_WHY_CLAIM);
  }
  bcir_ecn_claim *claim = &w->claims[name];
  if (claim->set && claim->offset != w->len) return bcir_ecn_refuse(w, BCIR_ECN_WHY_CLAIM);
  claim->set = 1;
  claim->offset = w->len;
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_push_scope(bcir_ecn_writer *w, bcir_ecn_name **saved) {
  size_t bytes = sizeof(bcir_ecn_name) * w->n_names;
  bcir_ecn_name *s = (bcir_ecn_name *)bcir_ecn_alloc(w, bytes ? bytes : 1u);
  if (!s) return BCIR_ECN_SCRATCH;
  copy(s, w->names, bytes);
  zero(w->names, bytes);
  *saved = s;
  return BCIR_ECN_OK;
}

static int unpatched(const bcir_ecn_writer *w) {
  for (uint32_t k = 0; k < w->n_names; ++k)
    if (w->names[k].reserved && !w->names[k].patched) return 1;
  return 0;
}

bcir_ecn_status bcir_ecn_pop_scope(bcir_ecn_writer *w, bcir_ecn_name *saved) {
  if (unpatched(w)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNPATCHED);
  copy(w->names, saved, sizeof(bcir_ecn_name) * w->n_names);
  return BCIR_ECN_OK;
}

/* --- the determinations of clause 21 ---------------------------------------------------------------------------- */

bcir_ecn_status bcir_ecn_presence(bcir_ecn_writer *w, uint32_t det, uint32_t ref, const bcir_ecn_chain *enc,
                                  const bcir_ecn_chain *dec, int present) {
  const bcir_ecn_value *v;
  if (det == BCIR_ECN_DET_SET) { /* `out.patch(ref, int(carried))` */
    TRY(determinant_int(w, enc, BCIR_ECN_V_BOOL, present != 0, &v));
    return bcir_ecn_patch(w, ref, v);
  }
  if (det == BCIR_ECN_DET_USED) {
    TRY(recovered(w, ref, dec, &v));
    return bcir_ecn_truthy(v) == (present != 0) ? BCIR_ECN_OK : bcir_ecn_refuse(w, BCIR_ECN_WHY_DISAGREES);
  }
  if (det == BCIR_ECN_DET_CONTAINER) return bcir_ecn_claim_end(w, ref);
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_selection(bcir_ecn_writer *w, uint32_t det, uint32_t ref, const bcir_ecn_chain *enc,
                                   const bcir_ecn_chain *dec, int64_t index) {
  const bcir_ecn_value *v;
  if (det == BCIR_ECN_DET_SET) {
    TRY(determinant_int(w, enc, BCIR_ECN_V_INT, index, &v));
    return bcir_ecn_patch(w, ref, v);
  }
  if (det == BCIR_ECN_DET_USED) {
    TRY(recovered(w, ref, dec, &v));
    return eq_int(v, index) ? BCIR_ECN_OK : bcir_ecn_refuse(w, BCIR_ECN_WHY_DISAGREES);
  }
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_repetition_flag(bcir_ecn_writer *w, uint32_t det, uint32_t ref, const bcir_ecn_chain *enc,
                                         const bcir_ecn_chain *dec, int more) {
  const bcir_ecn_value *v;
  if (det == BCIR_ECN_DET_SET) {
    TRY(determinant_int(w, enc, BCIR_ECN_V_INT, more != 0, &v));
    return bcir_ecn_patch(w, ref, v);
  }
  TRY(recovered(w, ref, dec, &v));
  return bcir_ecn_truthy(v) == (more != 0) ? BCIR_ECN_OK : bcir_ecn_refuse(w, BCIR_ECN_WHY_DISAGREES);
}

bcir_ecn_status bcir_ecn_repetition_record(bcir_ecn_writer *w, uint32_t det, uint32_t ref, uint32_t unit,
                                           const bcir_ecn_chain *enc, const bcir_ecn_chain *dec, size_t repetitions,
                                           size_t space_bits) {
  if (det == BCIR_ECN_DET_CONTAINER) return bcir_ecn_claim_end(w, ref);
  if (det != BCIR_ECN_DET_SET && det != BCIR_ECN_DET_USED) return BCIR_ECN_OK;
  size_t count = repetitions;
  if (unit) { /* UNIT_REPETITIONS is 0 */
    if (space_bits % unit) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
    count = space_bits / unit;
  }
  const bcir_ecn_value *v;
  if (det == BCIR_ECN_DET_SET) {
    TRY(determinant_int(w, enc, BCIR_ECN_V_INT, (int64_t)count, &v));
    return bcir_ecn_patch(w, ref, v);
  }
  TRY(recovered(w, ref, dec, &v));
  return eq_int(v, (int64_t)count) ? BCIR_ECN_OK : bcir_ecn_refuse(w, BCIR_ECN_WHY_DISAGREES);
}

/* --- the leaf encoders ---------------------------------------------------------------------------------------- */

/* `ReversalSpecification.apply` over `n` bits in place */
static bcir_ecn_status reverse(bcir_ecn_writer *w, const bcir_ecn_reversal *r, uint8_t *bits, size_t n) {
  if (r->kind == BCIR_ECN_REV_NONE) return BCIR_ECN_OK;
  if (!r->unit_ok) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
  size_t unit = r->unit, half = unit / 2u;
  if (!unit || n % unit) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
  for (size_t at = 0; at < n; at += unit) {
    uint8_t chunk[256]; /* UNIT_MAX */
    if (unit > sizeof chunk) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
    copy(chunk, bits + at, unit);
    for (size_t k = 0; k < unit; ++k) {
      size_t from;
      if (r->kind == BCIR_ECN_REV_BITS_IN_UNITS) from = unit - 1 - k;
      else if (r->kind == BCIR_ECN_REV_HALF_UNITS) from = k < unit - half ? k + half : k - (unit - half);
      else from = k < half ? half - 1 - k : half + (unit - 1 - k);
      bits[at + k] = chunk[from];
    }
  }
  return BCIR_ECN_OK;
}

/* the pad's bits for `count`, into `dst` */
static bcir_ecn_status pad_into(bcir_ecn_writer *w, const bcir_ecn_pad *pad, size_t count, uint8_t *dst) {
  if (!count) return BCIR_ECN_OK;
  if (pad->padding == BCIR_ECN_PAD_PATTERN && (!pad->fillable || !pad->pattern.n))
    return bcir_ecn_refuse(w, BCIR_ECN_WHY_PATTERN);
  for (size_t k = 0; k < count; ++k)
    dst[k] = pad->padding == BCIR_ECN_PAD_ONE ? 1u
             : pad->padding == BCIR_ECN_PAD_PATTERN ? pad->pattern.b[k % pad->pattern.n] : 0u;
  return BCIR_ECN_OK;
}

static bcir_ecn_status put_space(bcir_ecn_writer *w, const uint8_t *bits, size_t n) {
  for (size_t k = 0; k < n; ++k) TRY(bcir_ecn_put_bit(w, bits[k]));
  return BCIR_ECN_OK;
}

/* `UnusedBits.record` */
static bcir_ecn_status unused_record(bcir_ecn_writer *w, const bcir_ecn_unused *u, size_t padding_bits) {
  if (!u || u->det == BCIR_ECN_DET_NONE) return BCIR_ECN_OK;
  const bcir_ecn_value *v;
  if (u->det == BCIR_ECN_DET_SET) {
    TRY(determinant_int(w, u->enc, BCIR_ECN_V_INT, (int64_t)padding_bits, &v));
    return bcir_ecn_patch(w, u->ref, v);
  }
  TRY(recovered(w, u->ref, u->dec, &v));
  return eq_int(v, (int64_t)padding_bits) ? BCIR_ECN_OK : bcir_ecn_refuse(w, BCIR_ECN_WHY_DISAGREES);
}

static bcir_ecn_status int_body(bcir_ecn_writer *w, const bcir_ecn_int *d, const bcir_ecn_value *value) {
  if (!is_int(value)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE);
  int64_t x = value->i;
  uint32_t width = d->width;
  uint64_t encoded;
  if (d->form == BCIR_ECN_FORM_TWOS) {
    if (width == 0 || width > 63) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    int64_t lo = -((int64_t)1 << (width - 1)), hi = ((int64_t)1 << (width - 1)) - 1;
    if (x < lo || x > hi) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    encoded = (uint64_t)x & (((uint64_t)1 << width) - 1u);
  } else {
    if (x < 0) return bcir_ecn_refuse(w, BCIR_ECN_WHY_NEGATIVE);
    encoded = (uint64_t)x;
  }
  uint8_t *space = (uint8_t *)bcir_ecn_alloc(w, width ? width : 1u);
  if (!space) return BCIR_ECN_SCRATCH;
  if (!d->padding) {
    if (width < 64 && (encoded >> width)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    for (uint32_t k = 0; k < width; ++k) {
      uint32_t shift = width - 1u - k;
      space[k] = shift >= 64 ? 0u : (uint8_t)((encoded >> shift) & 1u);
    }
  } else { /* `ValuePadding.place` */
    uint32_t used = width;
    if (d->form != BCIR_ECN_FORM_TWOS) {
      used = 1;
      while (used < 64 && (encoded >> used)) ++used;
    }
    if (used > width) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
    size_t b = width - used;
    const bcir_ecn_value_pad *vp = d->padding;
    if (vp->offset > b) return bcir_ecn_refuse(w, BCIR_ECN_WHY_JUSTIFY);
    size_t pre = vp->right ? b - vp->offset : vp->offset, post = b - pre;
    TRY(unused_record(w, vp->unused, b));
    TRY(pad_into(w, &vp->pre, pre, space));
    for (uint32_t k = 0; k < used; ++k) space[pre + k] = (uint8_t)((encoded >> (used - 1u - k)) & 1u);
    TRY(pad_into(w, &vp->post, post, space + pre + used));
  }
  TRY(reverse(w, &d->reversal, space, width));
  TRY(put_space(w, space, width));
  return bcir_ecn_space_record(w, d->space, width);
}

bcir_ecn_status bcir_ecn_write_int(bcir_ecn_writer *w, const bcir_ecn_int *d, const bcir_ecn_value *v) {
  size_t mark = w->scratch_used;
  TRY(bcir_ecn_prealign_apply(w, d->pre));
  size_t handle_start = w->len;
  TRY(bcir_ecn_start_record(w, d->start));
  const bcir_ecn_value *value;
  TRY(bcir_ecn_transform_apply(w, d->transform, v, &value));
  TRY(int_body(w, d, value));
  TRY(bcir_ecn_exhibit(w, &d->handle, handle_start));
  w->scratch_used = mark;
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_write_int_number(bcir_ecn_writer *w, const bcir_ecn_int *d, int64_t number) {
  bcir_ecn_value v;
  zero(&v, sizeof v);
  v.kind = BCIR_ECN_V_INT;
  v.i = number;
  return bcir_ecn_write_int(w, d, &v);
}

bcir_ecn_status bcir_ecn_write_bool(bcir_ecn_writer *w, const bcir_ecn_bool *d, const bcir_ecn_value *v) {
  size_t mark = w->scratch_used;
  TRY(bcir_ecn_prealign_apply(w, d->pre));
  size_t handle_start = w->len;
  TRY(bcir_ecn_start_record(w, d->start));
  int64_t pattern = bcir_ecn_truthy(v) ? d->true_value : d->false_value;
  uint32_t width = d->width;
  if (pattern < 0 || (width < 64 && ((uint64_t)pattern >> width))) return bcir_ecn_refuse(w, BCIR_ECN_WHY_FIT);
  uint8_t *space = (uint8_t *)bcir_ecn_alloc(w, width ? width : 1u);
  if (!space) return BCIR_ECN_SCRATCH;
  for (uint32_t k = 0; k < width; ++k) {
    uint32_t shift = width - 1u - k;
    space[k] = shift >= 64 ? 0u : (uint8_t)(((uint64_t)pattern >> shift) & 1u);
  }
  TRY(reverse(w, &d->reversal, space, width));
  TRY(put_space(w, space, width));
  TRY(bcir_ecn_space_record(w, d->space, width));
  TRY(bcir_ecn_exhibit(w, &d->handle, handle_start));
  w->scratch_used = mark;
  return BCIR_ECN_OK;
}

bcir_ecn_status bcir_ecn_write_bitfield(bcir_ecn_writer *w, uint32_t width, const bcir_ecn_value *v) {
  size_t mark = w->scratch_used;
  bcir_ecn_value *items;
  size_t n;
  TRY(iterate(w, v, &items, &n)); /* `tuple(value)` */
  if (width && n != width) return bcir_ecn_refuse(w, BCIR_ECN_WHY_WIDTH);
  for (size_t k = 0; k < n; ++k) TRY(bcir_ecn_put_bit(w, bcir_ecn_truthy(&items[k])));
  w->scratch_used = mark;
  return BCIR_ECN_OK;
}

/* --- the close ------------------------------------------------------------------------------------------------ */

bcir_ecn_status bcir_ecn_finish(bcir_ecn_writer *w, int outer, uint32_t boundary, const bcir_ecn_pad *outer_pad,
                                const bcir_ecn_reversal *outer_reversal, size_t *out_len) {
  if (w->n_containers) return bcir_ecn_refuse(w, BCIR_ECN_WHY_CONTAINER);
  if (w->claims[w->outer_name].set && w->claims[w->outer_name].offset != w->len)
    return bcir_ecn_refuse(w, BCIR_ECN_WHY_CLAIM);
  if (unpatched(w)) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNPATCHED);
  if (outer) { /* `OuterSpec.finish` */
    if (!boundary) return bcir_ecn_refuse(w, BCIR_ECN_WHY_UNIT);
    size_t rem = w->len % boundary;
    TRY(bcir_ecn_pad_bits(w, outer_pad, rem ? (int64_t)(boundary - rem) : 0));
    if (outer_reversal->kind != BCIR_ECN_REV_NONE) { /* `reverse_all` */
      uint8_t *bits = (uint8_t *)bcir_ecn_alloc(w, w->len ? w->len : 1u);
      if (!bits) return BCIR_ECN_SCRATCH;
      for (size_t k = 0; k < w->len; ++k) bits[k] = (uint8_t)bit_at(w, k);
      TRY(reverse(w, outer_reversal, bits, w->len));
      for (size_t k = 0; k < w->len; ++k) set_bit(w, k, bits[k]);
    }
  }
  if (w->len % 8u) return bcir_ecn_refuse(w, BCIR_ECN_WHY_OCTETS);
  if (out_len) *out_len = w->len / 8u;
  return BCIR_ECN_OK;
}
