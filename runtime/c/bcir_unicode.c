/* BCIR Unicode 17. Table admission, normalization and the training kernels. */
#include "bcir_sha256.h"
#include "bcir_unicode_internal.h"

static int pool_ok(const bcir_uc_view *v, uint32_t at, unsigned column) {
  uint32_t size = v->header[2];
  if (at >= size || v->pool[at] >= size - at)
    return 0;
  const uint32_t *p = v->pool + at + 1;
  uint32_t n = p[-1];
  if (column && column <= 7) {
    for (uint32_t i = 0; i < n; i++)
      if (!uc_scalar(p[i]))
        return 0;
  } else if (column == 16) {
    while (n) {
      uint32_t skip = *p;
      if (skip >= n - 1 || skip > 31)
        return 0;
      p += skip + 1;
      n -= skip + 1;
      if (!*p || *p > (n - 1) / 4)
        return 0;
      uint32_t step = 4 * (*p) + 1;
      p += step;
      n -= step;
    }
  }
  return 1;
}
int bcir_uc_open(bcir_uc_view *v, const uint32_t *a, size_t words, const uint8_t digest[32]) {
  if (!v || !a || !digest || words < BCIR_UC_HEADER || words > BCIR_UC_MAX_WORDS)
    return BCIR_UC_INVALID;
  uint8_t actual[32];
  bcir_sha256_digest((const uint8_t *)a, words * 4, actual);
  if (!bcir_sha256_equal(actual, digest, 32))
    return BCIR_UC_STALE;
  uint32_t bits = a[4];
  if (a[0] != BCIR_UC_MAGIC || !a[1] || !a[2] || a[6] != BCIR_UC_WIDTH || a[7] ||
      (bits && (bits < 4 || bits > 12)) || (!bits && a[5]) ||
      BCIR_UC_HEADER + (uint64_t)a[1] * BCIR_UC_WIDTH + a[2] + 3ull * a[3] + a[5] != words)
    return BCIR_UC_INVALID;
  const uint32_t *r = a + BCIR_UC_HEADER, *pool = r + a[1] * BCIR_UC_WIDTH, *pairs = pool + a[2];
  bcir_uc_view w = {a, r, pool, pairs, pairs + 3 * a[3], a[1], bits};
  if (r[0] || pool[0] || a[2] < 2 || !pool_ok(&w, pool[1], 0))
    return BCIR_UC_INVALID;
  const uint32_t *keys = pool + pool[1];
  if (*keys % 2)
    return BCIR_UC_INVALID;
  for (uint32_t i = 1; i <= *keys; i++)
    if (!pool_ok(&w, keys[i], 2))
      return BCIR_UC_INVALID;
  for (uint32_t i = 0; i < a[1]; i++, r += BCIR_UC_WIDTH) {
    if (r[0] >= BCIR_UC_LIMIT || (i && r[0] <= r[-(int)BCIR_UC_WIDTH]))
      return BCIR_UC_INVALID;
    for (unsigned k = 2; k <= 7; k++)
      if (!pool_ok(&w, r[k], k))
        return BCIR_UC_INVALID;
    if (!pool_ok(&w, r[16], 16) || !pool_ok(&w, r[22], 22) || !pool_ok(&w, r[23], 23))
      return BCIR_UC_INVALID;
  }
  for (uint32_t i = 0; i < a[3]; i++) {
    const uint32_t *p = pairs + i * 3;
    if (!uc_scalar(p[0]) || !uc_scalar(p[1]) || !uc_scalar(p[2]) ||
        (i && (p[0] < p[-3] || (p[0] == p[-3] && p[1] <= p[-2]))))
      return BCIR_UC_INVALID;
  }
  /* Independently verify every compiled page against the source intervals.
   * An address in the page directory is never itself a row number. */
  if (bits) {
    uint32_t width = 1u << bits, count = BCIR_UC_LIMIT >> bits, row = 0;
    if (a[5] < count)
      return BCIR_UC_INVALID;
    for (uint32_t page = 0; page < count; page++) {
      uint32_t entry = w.pages[page], off = entry & 0x7fffffffu;
      if ((entry >> 31) && (off < count || off > a[5] || width > a[5] - off))
        return BCIR_UC_INVALID;
      for (uint32_t j = 0; j < width; j++) {
        if (row + 1 < w.count && w.rows[(row + 1) * BCIR_UC_WIDTH] == page * width + j)
          row++;
        if (((entry >> 31) ? w.pages[off + j] : entry) != row)
          return BCIR_UC_INVALID;
      }
    }
  }
  *v = w;
  return 0;
}
const uint32_t *bcir_uc_lookup(const bcir_uc_view *v, uint32_t p) {
  return v && uc_scalar(p) ? uc_row(v, p) : NULL;
}

static uint32_t compose(const bcir_uc_view *v, uint32_t a, uint32_t b) {
  if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
    return 0xac00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
  if (a >= 0xac00 && a < 0xd7a4 && (a - 0xac00) % 28 == 0 && b > 0x11a7 && b < 0x11c3)
    return a + b - 0x11a7;
  uint32_t lo = 0, hi = v->header[3];
  while (lo < hi) {
    uint32_t mid = (lo + hi) / 2;
    const uint32_t *p = v->pairs + mid * 3;
    if (p[0] == a && p[1] == b)
      return p[2];
    if (p[0] < a || (p[0] == a && p[1] < b))
      lo = mid + 1;
    else
      hi = mid;
  }
  return 0;
}

static unsigned quick(const bcir_uc_view *v, unsigned form, uc_buf in) {
  unsigned prev = 0, result = 0;
  for (size_t i = 0; i < in.n; i++) {
    if (in.p[i] < 128) {
      prev = 0;
      continue;
    }
    const uint32_t *r = uc_row(v, in.p[i]);
    unsigned cc = r[1] & 255u, q = (r[8] >> (12 + 2 * form)) & 3u;
    if ((cc && prev > cc) || q >= 2)
      return 2;
    if (q)
      result = 1;
    prev = cc;
  }
  return result;
}
static int append(const bcir_uc_view *v, uc_buf *out, uint32_t at, uint32_t cp) {
  if (!at)
    return uc_push(out, cp);
  const uint32_t *seq = v->pool + at;
  if (*seq > out->cap - out->n)
    return BCIR_UC_SPACE;
  for (uint32_t i = 1; i <= *seq; i++)
    out->p[out->n++] = seq[i];
  return 0;
}

/* Stable counting sort only on out-of-order nonstarter runs. The common
 * short, already ordered case pays no histogram initialization. */
static void reorder(const bcir_uc_view *v, uc_buf b, uc_buf tmp) {
  size_t i = 0;
  while (i < b.n) {
    size_t first = i;
    unsigned prev = 0, cc;
    int dirty = 0;
    while (i < b.n && (cc = uc_cc(v, b.p[i])) != 0) {
      if (cc < prev)
        dirty = 1;
      prev = cc;
      i++;
    }
    if (dirty) {
      uint32_t pos[256] = {0};
      for (size_t j = first; j < i; j++)
        pos[uc_cc(v, b.p[j])]++;
      uint32_t total = 0;
      for (unsigned j = 0; j < 256; j++) {
        uint32_t n = pos[j];
        pos[j] = total;
        total += n;
      }
      for (size_t j = first; j < i; j++)
        tmp.p[pos[uc_cc(v, b.p[j])]++] = b.p[j];
      for (size_t j = first; j < i; j++)
        b.p[j] = tmp.p[j - first];
    }
    i++;
  }
}

int bcir_uc_norm(const bcir_uc_view *v, unsigned form, uc_buf in, uc_buf *out, uc_buf tmp,
                 int force) {
  out->n = 0;
  if (!force && !quick(v, form, in)) {
    for (size_t i = 0; i < in.n; i++)
      UC_TRY(uc_push(out, in.p[i]));
    return 0;
  }
  for (size_t i = 0; i < in.n; i++) {
    uint32_t cp = in.p[i], h = cp - 0xac00u;
    if (h < 11172) {
      UC_TRY(uc_push(out, 0x1100 + h / 588));
      UC_TRY(uc_push(out, 0x1161 + (h % 588) / 28));
      if (h % 28)
        UC_TRY(uc_push(out, 0x11a7 + h % 28));
    } else
      UC_TRY(append(v, out, uc_row(v, cp)[form < 2 ? 2 : 3], cp));
  }
  reorder(v, *out, tmp);
  if (!(form & 1)) {
    size_t next = 0, starter = SIZE_MAX;
    unsigned prev = 0;
    for (size_t i = 0; i < out->n; i++) {
      uint32_t cp = out->p[i];
      unsigned cc = uc_cc(v, cp);
      if (starter != SIZE_MAX && (!prev || prev < cc)) {
        uint32_t z = compose(v, out->p[starter], cp);
        if (z) {
          out->p[starter] = z;
          continue;
        }
      }
      if (!cc)
        starter = next;
      out->p[next++] = cp;
      prev = cc;
    }
    out->n = next;
  }
  return 0;
}

static int identifier(const bcir_uc_view *v, uc_buf raw, uc_buf name, uc_buf *out) {
  if (!name.n)
    return BCIR_UC_INVALID;
  uint32_t shared[6], other[6], zero = 0, raw_shared[6];
  int ascii = 1, allowed = 1, mixed = 0;
  for (unsigned j = 0; j < 6; j++)
    shared[j] = other[j] = raw_shared[j] = UINT32_MAX;
  for (size_t i = 0; i < raw.n; i++) {
    const uint32_t *r = uc_row(v, raw.p[i]);
    if (r[9]) {
      if (zero && r[9] != zero)
        mixed = 1;
      zero = r[9];
    }
    uint32_t use = 0;
    for (unsigned j = 0; j < 6; j++)
      use |= r[10 + j];
    if (use)
      for (unsigned j = 0; j < 6; j++)
        raw_shared[j] &= r[10 + j];
  }
  for (size_t i = 0; i < name.n; i++) {
    const uint32_t *r = uc_row(v, name.p[i]);
    if (!uc_bit(r[1], i ? 26 : 25))
      return BCIR_UC_INVALID;
    if (!uc_bit(r[1], 27))
      allowed = 0;
    if (name.p[i] >= 128)
      ascii = 0;
    uint32_t use = 0, latin = 0;
    for (unsigned j = 0; j < 6; j++) {
      use |= r[10 + j];
      latin |= v->header[32 + j] & r[10 + j];
    }
    if (use)
      for (unsigned j = 0; j < 6; j++) {
        shared[j] &= r[10 + j];
        if (!latin)
          other[j] &= r[10 + j];
      }
  }
  uint32_t one = 0, cjk = 0, recommended = 0, raw_one = 0;
  for (unsigned j = 0; j < 6; j++) {
    raw_one |= raw_shared[j];
    one |= shared[j];
    cjk |= other[j] & v->header[38 + j];
    recommended |= other[j] & v->header[44 + j];
  }
  unsigned level = !allowed ? 6 : ascii ? 1 : one ? 2 : cjk ? 3 : recommended ? 4 : 5;
  UC_TRY(uc_push(out, level));
  UC_TRY(uc_push(out, (uint32_t)mixed));
  UC_TRY(uc_push(out, !raw_one));
  return uc_push(out, level <= 3 && !mixed);
}

static void clean(const bcir_uc_view *v, uc_buf *b, int lexical, unsigned *diag) {
  size_t n = 0, end = 0;
  int gap = 0;
  for (size_t i = 0; i < b->n; i++) {
    uint32_t p = b->p[i], f = uc_props(v, p);
    if (lexical) {
      if (uc_bit(f, 21) || (p >= 28 && p <= 31)) {
        gap = n != 0;
        continue;
      }
      if (gap)
        b->p[n++] = 32;
      gap = 0;
    } else {
      if (uc_bit(f, 22) && p != 10 && p != 9) {
        *diag = 1;
        p = 32;
      }
      if (!n && (p == 32 || uc_bit(f, 21)))
        continue;
      if (p == 10)
        while (n && (b->p[n - 1] == 32 || b->p[n - 1] == 9))
          n--;
    }
    b->p[n++] = p;
    if (lexical || (p != 32 && !uc_bit(f, 21)))
      end = n;
  }
  b->n = end;
}

static int run(const bcir_uc_view *v, unsigned op, unsigned flags, uc_buf a, uc_buf b, uc_buf c,
               uc_buf d, uc_buf *out, unsigned *diag) {
  int full = (flags & BCIR_UC_FORCE_FULL) != 0;
  if (op <= BCIR_UC_NFKD)
    return bcir_uc_norm(v, op, a, out, b, full);
  if (op == BCIR_UC_QUICK)
    return uc_push(out, quick(v, flags, a));
  if (op == BCIR_UC_UTF8) {
    for (size_t i = 0; i < a.n; i++)
      UC_TRY(uc_push(out, a.p[i]));
    return 0;
  }
  if (op >= BCIR_UC_PUNY_ENCODE)
    return bcir_uc_domain(v, op, flags, a, b, c, d, out, diag);
  if (op == BCIR_UC_NFC_LF || op == BCIR_UC_CLEAN) {
    UC_TRY(bcir_uc_norm(v, 0, a, out, b, full));
    if (op == BCIR_UC_CLEAN)
      clean(v, out, 0, diag);
    return 0;
  }
  if (op == BCIR_UC_IDENTIFIER) {
    UC_TRY(bcir_uc_norm(v, 0, a, &b, c, full));
    return identifier(v, a, b, out);
  }
  if (op == BCIR_UC_KEY || op == BCIR_UC_SHIFTED) {
    UC_TRY(bcir_uc_norm(v, 1, a, &b, c, full));
    return bcir_uc_collate(v, b, op == BCIR_UC_SHIFTED, out, a);
  }
  if (op == BCIR_UC_INTERNAL || op == BCIR_UC_SKELETON) {
    if (op == BCIR_UC_SKELETON)
      for (size_t i = 0; i < a.n; i++)
        if (!uc_bit(uc_props(v, a.p[i]), 23))
          return BCIR_UC_INVALID;
    UC_TRY(bcir_uc_norm(v, 1, a, &b, c, full));
    for (size_t i = 0; i < b.n; i++) {
      const uint32_t *r = uc_row(v, b.p[i]);
      if (!uc_bit(r[1], 24))
        UC_TRY(append(v, &c, r[6], b.p[i]));
    }
    return bcir_uc_norm(v, 1, c, out, d, full);
  }
  if (op == BCIR_UC_LEXICAL) {
    UC_TRY(bcir_uc_norm(v, 2, a, &b, c, full));
    a = b;
  }
  for (size_t i = 0; i < a.n; i++) {
    uint32_t cp = a.p[i];
    UC_TRY(append(v, &c, uc_row(v, cp)[op == BCIR_UC_NFKC_CF ? 5 : 4], cp));
  }
  if (op == BCIR_UC_NFKC_CF)
    return bcir_uc_norm(v, 0, c, out, d, full);
  if (op == BCIR_UC_LEXICAL)
    clean(v, &c, 1, diag);
  for (size_t i = 0; i < c.n; i++)
    UC_TRY(uc_push(out, c.p[i]));
  return 0;
}

int bcir_uc_apply(const bcir_uc_view *v, unsigned op, unsigned flags, const uint8_t *raw,
                  size_t bytes, uint32_t *work, uint32_t *output, size_t cap, size_t *length,
                  unsigned *diag) {
  if (!v || !work || !output || !length || !diag || (!raw && bytes) || cap > BCIR_UC_MAX_WORDS ||
      bytes > BCIR_UC_MAX_WORDS || op > BCIR_UC_QUICK ||
      (op == BCIR_UC_QUICK ? flags > 3
       : (op == BCIR_UC_TO_UNICODE || op == BCIR_UC_TO_ASCII)
           ? flags > 31
           : (flags & ~(unsigned)BCIR_UC_FORCE_FULL) != 0))
    return BCIR_UC_INVALID;
  *length = 0;
  *diag = 0;
  uc_buf a = {work, 0, cap}, b = {work + cap, 0, cap}, c = {work + 2 * cap, 0, cap},
         d = {work + 3 * cap, 0, cap}, out = {output, 0, cap};
  uint32_t p = 0, need = 0, min = 0;
  for (size_t i = 0; i < bytes; i++) {
    int state = uc_decode(&p, &need, &min, raw[i]);
    if (state < 0)
      return BCIR_UC_INVALID;
    if (!state)
      continue;
    if ((op == BCIR_UC_NFC_LF || op == BCIR_UC_CLEAN) && p == 13) {
      if (i + 1 < bytes && raw[i + 1] == 10)
        i++;
      p = 10;
    }
    UC_TRY(uc_push(&a, p));
  }
  if (need)
    return BCIR_UC_INVALID;
  UC_TRY(run(v, op, flags, a, b, c, d, &out, diag));
  *length = out.n;
  return 0;
}
