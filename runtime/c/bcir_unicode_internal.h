#ifndef BCIR_UNICODE_INTERNAL_H
#define BCIR_UNICODE_INTERNAL_H
#include "bcir_unicode.h"
#ifdef BCIR_UC_COMPILED
#include "bcir_uc_specialized.h"
#endif

static inline int uc_scalar(uint32_t x) {
  return x < BCIR_UC_LIMIT && (x < 0xd800u || x > 0xdfffu);
}
static inline const uint32_t *uc_row(const bcir_uc_view *v, uint32_t cp) {
  uint32_t i = 0, hi = v->count;
  if (v->shift) {
#ifdef BCIR_UC_COMPILED
    i = v->pages[v->shift == BCIR_UC_SHIFT ? bcir_uc_page(cp) : cp >> v->shift];
#else
    i = v->pages[cp >> v->shift];
#endif
    if (i & 0x80000000u)
      i = v->pages[(i & 0x7fffffffu) + (cp & ((1u << v->shift) - 1u))];
  } else {
    while (hi - i > 1) {
      uint32_t m = (hi + i) / 2;
      if (v->rows[m * BCIR_UC_WIDTH] <= cp)
        i = m;
      else
        hi = m;
    }
  }
  return v->rows + i * BCIR_UC_WIDTH;
}
static inline uint32_t uc_props(const bcir_uc_view *v, uint32_t p) {
  return uc_row(v, p)[1];
}
static inline unsigned uc_cc(const bcir_uc_view *v, uint32_t p) {
  return uc_props(v, p) & 255u;
}
static inline int uc_bit(uint32_t f, unsigned b) {
  return (f >> b) & 1u;
}

/* One incremental decoder shared by all kernels. A negative answer poisons
 * the operation. Only a complete scalar may enter a table lookup. */
static inline int uc_decode(uint32_t *p, uint32_t *need, uint32_t *minimum, uint8_t b) {
  if (*need) {
    if ((b & 192u) != 128u)
      return -1;
    *p = (*p << 6) | (b & 63u);
    if (--*need)
      return 0;
    return *p >= *minimum && uc_scalar(*p) ? 1 : -1;
  }
  if (b < 128) {
    *p = b;
    return 1;
  }
  if (b < 194 || b > 244)
    return -1;
  *need = b < 224 ? 1u : b < 240 ? 2u : 3u;
  *minimum = *need == 1 ? 128u : *need == 2 ? 2048u : 65536u;
  *p = b & (63u >> *need);
  return 0;
}
typedef struct uc_buf {
  uint32_t *p;
  size_t n, cap;
} uc_buf;
static inline int uc_push(uc_buf *b, uint32_t p) {
  if (b->n == b->cap)
    return BCIR_UC_SPACE;
  b->p[b->n++] = p;
  return 0;
}
#define UC_TRY(call)                                                                               \
  do {                                                                                             \
    int uc_error_ = (call);                                                                        \
    if (uc_error_)                                                                                 \
      return uc_error_;                                                                            \
  } while (0)
struct bcir_uc_ranks;
int bcir_uc_merge_ids(const struct bcir_uc_ranks *, size_t, unsigned, uint32_t *, uint32_t *,
                      size_t *);
int bcir_uc_break_point(bcir_uc_stream *, uint32_t, uint64_t, bcir_uc_boundary *, size_t, size_t *);
int bcir_uc_break_end(bcir_uc_stream *, uint64_t, bcir_uc_boundary *, size_t, size_t *);
int bcir_uc_norm(const bcir_uc_view *, unsigned, uc_buf, uc_buf *, uc_buf, int);
int bcir_uc_domain(const bcir_uc_view *, unsigned, unsigned, uc_buf, uc_buf, uc_buf, uc_buf,
                   uc_buf *, unsigned *);
int bcir_uc_collate(const bcir_uc_view *, uc_buf, int, uc_buf *, uc_buf);
#endif
