/* UAX #29 revision 47. Streaming over byte chunks. At most two pending
 * significant units for WB6, WB7b and WB12, no buffering of ignored runs. */
#include "bcir_unicode_internal.h"

/* Fixed, aligned caller storage used by the hosted FFI. */
_Static_assert(sizeof(bcir_uc_stream) <= 32 * sizeof(uint64_t), "stream exceeds hosted storage");
_Static_assert(_Alignof(bcir_uc_stream) <= _Alignof(uint64_t), "stream alignment");
_Static_assert(sizeof(bcir_uc_boundary) == 2 * sizeof(uint64_t), "boundary stride");

enum {
  G_CR = 1,
  G_LF,
  G_CONTROL,
  G_EXTEND,
  G_RI,
  G_PREPEND,
  G_SPACING,
  G_L,
  G_V,
  G_T,
  G_LV,
  G_LVT,
  G_ZWJ
};
enum {
  W_CR = 1,
  W_LF,
  W_NEWLINE,
  W_EXTEND,
  W_FORMAT,
  W_ZWJ,
  W_SPACE,
  W_LETTER,
  W_HEBREW,
  W_NUM,
  W_KATA,
  W_ENL,
  W_RI,
  W_ML,
  W_MNL,
  W_MN,
  W_SQ,
  W_DQ
};
static int newline(uint32_t p) {
  return p >= W_CR && p <= W_NEWLINE;
}
static int letter(uint32_t p) {
  return p == W_LETTER || p == W_HEBREW;
}
static int extend(uint32_t p) {
  return letter(p) || p == W_NUM || p == W_KATA || p == W_ENL;
}
static int mid(uint32_t p, int numeric) {
  return p == W_MNL || p == W_SQ || p == (numeric ? W_MN : W_ML);
}
static int word_break(const bcir_uc_stream *s, uint32_t after) {
  uint32_t before = s->before, a = s->prior.kind, b = s->pending.kind;
  if (a == UINT32_MAX)
    return 1;
  if (a == W_CR && b == W_LF)
    return 0;
  if (newline(a) || newline(b))
    return 1;
  if (s->prior.last == W_ZWJ && s->pending.pict)
    return 0;
  if (s->prior.last == W_SPACE && b == W_SPACE)
    return 0;
  if ((letter(a) && (letter(b) || b == W_NUM)) || (a == W_NUM && (b == W_NUM || letter(b))))
    return 0;
  if ((letter(a) && mid(b, 0) && letter(after)) || (letter(before) && mid(a, 0) && letter(b)))
    return 0;
  if (a == W_HEBREW && (b == W_SQ || (b == W_DQ && after == W_HEBREW)))
    return 0;
  if (before == W_HEBREW && a == W_DQ && b == W_HEBREW)
    return 0;
  if ((before == W_NUM && mid(a, 1) && b == W_NUM) || (a == W_NUM && mid(b, 1) && after == W_NUM))
    return 0;
  if ((a == W_KATA && b == a) || (extend(a) && b == W_ENL) || (a == W_ENL && extend(b)))
    return 0;
  return !(s->parity && b == W_RI);
}
static int grapheme(bcir_uc_stream *s, uint32_t f) {
  uint32_t a = s->previous, b = (f >> 8) & 31u, incb = (f >> 18) & 3u, pict = (f >> 20) & 1u;
  int cut = 1;
  if (a == G_CR && b == G_LF)
    cut = 0;
  else if (s->scalars && !(a >= G_CR && a <= G_CONTROL) && !(b >= G_CR && b <= G_CONTROL)) {
    cut = !((a == G_L && (b == G_L || b == G_V || b == G_LV || b == G_LVT)) ||
            ((a == G_LV || a == G_V) && (b == G_V || b == G_T)) ||
            ((a == G_LVT || a == G_T) && b == G_T) || b == G_EXTEND || b == G_ZWJ ||
            b == G_SPACING || a == G_PREPEND || (s->conjunct == 2 && incb == 1) ||
            (s->zwj && pict) || (s->parity && b == G_RI));
  }
  if (incb == 1)
    s->conjunct = 1;
  else if (incb == 2 && s->conjunct)
    s->conjunct = 2;
  else if (incb != 3)
    s->conjunct = 0;
  s->zwj = s->pict && b == G_ZWJ;
  s->pict = pict || (s->pict && b == G_EXTEND);
  s->parity = b == G_RI ? !s->parity : 0;
  s->previous = b;
  return cut;
}
int bcir_uc_begin(bcir_uc_stream *s, const bcir_uc_view *v, unsigned word) {
  if (!s || !v || word > 1)
    return BCIR_UC_INVALID;
  bcir_uc_stream fresh = {0};
  fresh.v = v;
  fresh.word = word;
  fresh.prior.kind = fresh.pending.kind = fresh.before = UINT32_MAX;
  *s = fresh;
  return 0;
}
static int emit(bcir_uc_boundary *out, size_t cap, size_t *n, bcir_uc_boundary p) {
  if (*n >= cap)
    return BCIR_UC_SPACE;
  out[(*n)++] = p;
  return 0;
}
/* The fused consumer already decoded the scalar. Use exactly the same
 * UAX #29 state transitions as the byte-stream entry point. */
int bcir_uc_break_point(bcir_uc_stream *s, uint32_t f, uint64_t start, bcir_uc_boundary *out,
                        size_t cap, size_t *n) {
  bcir_uc_boundary pos = {s->scalars, start};
  if (!s->word) {
    if (grapheme(s, f))
      UC_TRY(emit(out, cap, n, pos));
  } else {
    uint32_t w = (f >> 13) & 31u;
    if (s->pending.kind != UINT32_MAX && !newline(s->pending.kind) &&
        (w == W_EXTEND || w == W_FORMAT || w == W_ZWJ))
      s->pending.last = w;
    else {
      if (s->pending.kind != UINT32_MAX) {
        if (word_break(s, w))
          UC_TRY(emit(out, cap, n, s->pending.pos));
        s->before = s->prior.kind;
        s->prior = s->pending;
        s->parity = s->prior.kind == W_RI ? !s->parity : 0;
      }
      bcir_uc_unit next = {pos, w, w, (f >> 20) & 1u};
      s->pending = next;
    }
  }
  s->scalars++;
  return 0;
}
int bcir_uc_break_end(bcir_uc_stream *s, uint64_t bytes, bcir_uc_boundary *out, size_t cap,
                      size_t *n) {
  if (s->scalars) {
    if (s->word && word_break(s, UINT32_MAX))
      UC_TRY(emit(out, cap, n, s->pending.pos));
    bcir_uc_boundary end = {s->scalars, bytes};
    UC_TRY(emit(out, cap, n, end));
  }
  return 0;
}
int bcir_uc_feed(bcir_uc_stream *s, const uint8_t *input, size_t bytes, unsigned final,
                 bcir_uc_boundary *out, size_t cap, size_t *length) {
  if (!s || !s->v || s->closed || final > 1 || (!input && bytes) || !length || (!out && cap) ||
      bytes > UINT64_MAX - s->bytes)
    return BCIR_UC_INVALID;
  s->closed = 1;
  size_t n = 0;
  *length = 0;
  for (size_t i = 0; i < bytes; i++) {
    if (!s->need)
      s->start = s->bytes;
    int state = uc_decode(&s->point, &s->need, &s->minimum, input[i]);
    s->bytes++;
    if (state < 0)
      return BCIR_UC_INVALID;
    if (!state)
      continue;
    UC_TRY(bcir_uc_break_point(s, uc_props(s->v, s->point), s->start, out, cap, &n));
  }
  if (final) {
    if (s->need)
      return BCIR_UC_INVALID;
    UC_TRY(bcir_uc_break_end(s, s->bytes, out, cap, &n));
  }
  s->closed = final;
  *length = n;
  return 0;
}
