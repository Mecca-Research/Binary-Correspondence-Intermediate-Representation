/* RFC 3492 and the nontransitional UC-6b profile. The 4096-scalar cap,
 * overflow limits, diagnostic candidate and failure bit follow unicode_idna.py. */
#include "bcir_unicode_internal.h"

static unsigned adapt(uint32_t delta, unsigned count, int first) {
  delta /= first ? 700u : 2u;
  delta += delta / count;
  unsigned k = 0;
  while (delta > 455) {
    delta /= 35;
    k += 36;
  }
  return k + 36 * delta / (delta + 38);
}
static unsigned threshold(unsigned k, unsigned bias) {
  return k <= bias ? 1 : k - bias > 26 ? 26 : k - bias;
}
static uint32_t digit(unsigned n) {
  return n < 26 ? 'a' + n : '0' + n - 26;
}
static int encode(uc_buf label, uc_buf *out) {
  if (label.n > 4096)
    return BCIR_UC_INVALID;
  unsigned basic = 0;
  for (size_t i = 0; i < label.n; i++)
    if (label.p[i] < 128) {
      UC_TRY(uc_push(out, label.p[i]));
      basic++;
    }
  if (basic)
    UC_TRY(uc_push(out, '-'));
  unsigned h = basic, bias = 72;
  uint32_t start = 128;
  uint64_t delta = 0;
  while (h < label.n) {
    uint32_t target = BCIR_UC_LIMIT;
    for (size_t j = 0; j < label.n; j++)
      if (label.p[j] >= start && label.p[j] < target)
        target = label.p[j];
    if (target == BCIR_UC_LIMIT)
      return BCIR_UC_INVALID;
    delta += (uint64_t)(target - start) * (h + 1);
    if (delta > UINT32_MAX)
      return BCIR_UC_INVALID;
    for (size_t j = 0; j < label.n; j++) {
      if (label.p[j] < target && ++delta > UINT32_MAX)
        return BCIR_UC_INVALID;
      if (label.p[j] != target)
        continue;
      uint32_t q = (uint32_t)delta;
      for (unsigned k = 36;; k += 36) {
        unsigned t = threshold(k, bias);
        if (q < t)
          break;
        UC_TRY(uc_push(out, digit(t + (q - t) % (36 - t))));
        q = (q - t) / (36 - t);
      }
      UC_TRY(uc_push(out, digit(q)));
      bias = adapt((uint32_t)delta, h + 1, h == basic);
      h++;
      delta = 0;
    }
    delta++;
    start = target + 1;
  }
  return 0;
}
static int decode(uc_buf label, uc_buf *out) {
  size_t split = 0;
  for (size_t i = 0; i < label.n; i++) {
    if (label.p[i] >= 128)
      return BCIR_UC_INVALID;
    if (label.p[i] == '-')
      split = i;
  }
  if (split > 4096)
    return BCIR_UC_INVALID;
  for (size_t i = 0; i < split; i++)
    UC_TRY(uc_push(out, label.p[i]));
  size_t pos = split ? split + 1 : 0;
  uint32_t point = 128, index = 0;
  unsigned bias = 72;
  while (pos < label.n) {
    if (out->n >= 4096)
      return BCIR_UC_INVALID;
    uint32_t old = index;
    uint64_t weight = 1;
    for (unsigned k = 36;; k += 36) {
      if (pos == label.n)
        return BCIR_UC_INVALID;
      uint32_t c = label.p[pos++];
      if (c >= 'A' && c <= 'Z')
        c += 32;
      unsigned d = c >= 'a' && c <= 'z' ? c - 'a' : c >= '0' && c <= '9' ? c - '0' + 26 : 36;
      if (d == 36 || d * weight > UINT32_MAX - index)
        return BCIR_UC_INVALID;
      index += (uint32_t)(d * weight);
      unsigned t = threshold(k, bias);
      if (d < t)
        break;
      weight *= 36 - t;
      if (weight > UINT32_MAX)
        return BCIR_UC_INVALID;
    }
    uint32_t count = (uint32_t)out->n + 1;
    bias = adapt(index - old, count, old == 0);
    if (index / count > 0x10ffff - point)
      return BCIR_UC_INVALID;
    point += index / count;
    index %= count;
    if (!uc_scalar(point))
      return BCIR_UC_INVALID;
    if (out->n >= out->cap)
      return BCIR_UC_SPACE;
    for (size_t i = out->n; i > index; i--)
      out->p[i] = out->p[i - 1];
    out->p[index++] = point;
    out->n++;
  }
  return 0;
}
static int ascii(uc_buf x) {
  for (size_t i = 0; i < x.n; i++)
    if (x.p[i] >= 128)
      return 0;
  return 1;
}
static int ace(uc_buf x) {
  return x.n >= 4 && x.p[0] == 'x' && x.p[1] == 'n' && x.p[2] == '-' && x.p[3] == '-';
}
static int join(const bcir_uc_view *v, uc_buf x, size_t pos) {
  if (pos && uc_cc(v, x.p[pos - 1]) == 9)
    return 1;
  if (x.p[pos] == 0x200d)
    return 0;
  unsigned left = 0, right = 0;
  for (size_t i = pos; i > 0; i--) {
    left = (uc_row(v, x.p[i - 1])[8] >> 3) & 7u;
    if (left != 4)
      break;
  }
  for (size_t i = pos + 1; i < x.n; i++) {
    right = (uc_row(v, x.p[i])[8] >> 3) & 7u;
    if (right != 4)
      break;
  }
  return (left == 1 || left == 3) && (right == 1 || right == 2);
}
/* Bit positions follow the ABI BidiClass enumeration. */
static int valid(const bcir_uc_view *v, uc_buf x, unsigned flags, uc_buf tmp, uc_buf aux,
                 unsigned *failed, int *rtl, int *bidi_error) {
  if (!x.n)
    return 0;
  UC_TRY(bcir_uc_norm(v, 0, x, &tmp, aux, 0));
  if (tmp.n != x.n)
    *failed = 1;
  else
    for (size_t i = 0; i < x.n; i++)
      if (x.p[i] != tmp.p[i])
        *failed = 1;
  if (flags & BCIR_UC_HYPHENS) {
    if (x.p[0] == '-' || x.p[x.n - 1] == '-' || (x.n >= 4 && x.p[2] == '-' && x.p[3] == '-'))
      *failed = 1;
  } else if (ace(x))
    *failed = 1;
  if (uc_bit(uc_props(v, x.p[0]), 28))
    *failed = 1;
  uint32_t seen = 0, first = 0, last = 0;
  for (size_t i = 0; i < x.n; i++) {
    uint32_t p = x.p[i], attr = uc_row(v, p)[8], kind = attr & 7u, cls = (attr >> 6) & 31u;
    if (p == '.' || (kind != 0 && kind != 3))
      *failed = 1;
    if ((flags & BCIR_UC_STD3) && p < 128 && p != '-' && !(p >= 'A' && p <= 'Z') &&
        !(p >= 'a' && p <= 'z') && !(p >= '0' && p <= '9'))
      *failed = 1;
    if ((flags & BCIR_UC_JOINERS) && (p == 0x200c || p == 0x200d) && !join(v, x, i))
      *failed = 1;
    if (!i)
      first = cls;
    if (cls != 13)
      last = cls;
    seen |= 1u << cls;
  }
  const uint32_t common =
      (1u << 5) | (1u << 6) | (1u << 4) | (1u << 7) | (1u << 14) | (1u << 3) | (1u << 13);
  const uint32_t strong = (1u << 17) | 1u | (1u << 1);
  if (seen & strong)
    *rtl = 1;
  if (first == 9) {
    if ((seen & ~(common | (1u << 9))) || (last != 9 && last != 5))
      *bidi_error = 1;
  } else if ((first != 0 && first != 17) || (seen & ~(common | strong)) ||
             (last != 0 && last != 17 && last != 1 && last != 5) || ((seen & 2) && (seen & 32)))
    *bidi_error = 1;
  return 0;
}

int bcir_uc_domain(const bcir_uc_view *v, unsigned op, unsigned flags, uc_buf a, uc_buf b, uc_buf c,
                   uc_buf d, uc_buf *out, unsigned *failed) {
  if (op == BCIR_UC_PUNY_ENCODE)
    return encode(a, out);
  if (op == BCIR_UC_PUNY_DECODE)
    return decode(a, out);
  for (size_t i = 0; i < a.n; i++) {
    uint32_t p = a.p[i], at = uc_row(v, p)[7];
    if (!at)
      UC_TRY(uc_push(&b, p));
    else
      for (uint32_t j = 1; j <= v->pool[at]; j++)
        UC_TRY(uc_push(&b, v->pool[at + j]));
  }
  UC_TRY(bcir_uc_norm(v, 0, b, &c, d, 0));
  b.n = 0;
  int rtl = 0, bidi_error = 0;
  for (size_t i = 0, start = 0; i <= c.n; i++) {
    if (i < c.n && c.p[i] != '.')
      continue;
    uc_buf label = {c.p + start, i - start, c.cap};
    if (ace(label)) {
      uc_buf payload = {label.p + 4, label.n - 4, label.cap};
      a.n = 0;
      int rc = decode(payload, &a);
      if (rc == BCIR_UC_SPACE)
        return rc;
      if (rc)
        *failed = 1;
      else {
        label = a;
        if (ascii(label))
          *failed = 1;
      }
    }
    UC_TRY(valid(v, label, flags, d, *out, failed, &rtl, &bidi_error));
    for (size_t j = 0; j < label.n; j++)
      UC_TRY(uc_push(&b, label.p[j]));
    if (i < c.n)
      UC_TRY(uc_push(&b, '.'));
    start = i + 1;
  }
  if ((flags & BCIR_UC_BIDI) && rtl && bidi_error)
    *failed = 1;
  for (size_t i = 0, start = 0; i <= b.n; i++) {
    if (i < b.n && b.p[i] != '.')
      continue;
    uc_buf label = {b.p + start, i - start, b.cap};
    size_t prev = out->n;
    if (op == BCIR_UC_TO_ASCII && !ascii(label)) {
      a.n = 0;
      int rc = encode(label, &a);
      if (rc == BCIR_UC_SPACE)
        return rc;
      if (rc)
        *failed = 1;
      else {
        UC_TRY(uc_push(out, 'x'));
        UC_TRY(uc_push(out, 'n'));
        UC_TRY(uc_push(out, '-'));
        UC_TRY(uc_push(out, '-'));
        label = a;
      }
    }
    for (size_t j = 0; j < label.n; j++)
      UC_TRY(uc_push(out, label.p[j]));
    if (op == BCIR_UC_TO_UNICODE) {
      if (!label.n && !(i == b.n && start))
        *failed = 1;
    } else if ((flags & BCIR_UC_DNS) && (out->n == prev || out->n - prev > 63))
      *failed = 1;
    if (i < b.n)
      UC_TRY(uc_push(out, '.'));
    start = i + 1;
  }
  if (op == BCIR_UC_TO_ASCII && (flags & BCIR_UC_DNS) && (!out->n || out->n > 253))
    *failed = 1;
  return 0;
}
