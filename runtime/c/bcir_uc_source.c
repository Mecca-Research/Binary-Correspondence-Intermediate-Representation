/* Compile a verified UnicodeData stream to an ordered zero-copy range index.
 * The pin comes from the admitted characters profile. No host text or number
 * conversion. Surrogate rows belong to the source, never to decoded strings. */
#include "bcir_sha256.h"
#include "bcir_unicode_internal.h"

typedef struct field {
  const uint8_t *data;
  size_t size;
} field;

static int equal_bytes(const uint8_t *a, const uint8_t *b, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (a[i] != b[i])
      return 0;
  return 1;
}
static int marker(field f, const char *suffix, size_t n) {
  return f.size > n + 1 && f.data[0] == '<' &&
         equal_bytes(f.data + f.size - n, (const uint8_t *)suffix, n);
}
static int number(field f, unsigned base, uint32_t *v) {
  if (!f.size || f.size > 6 || (base == 16 && f.size < 4) ||
      (f.size > (base == 16 ? 4u : 1u) && f.data[0] == '0'))
    return 0;
  uint32_t value = 0;
  for (size_t i = 0; i < f.size; i++) {
    uint32_t c = f.data[i], digit;
    if (c >= '0' && c <= '9')
      digit = c - '0';
    else if (base == 16 && c >= 'A' && c <= 'F')
      digit = c - 'A' + 10;
    else
      return 0;
    value = value * base + digit;
  }
  *v = value;
  return 1;
}
int bcir_uc_source(const bcir_uc_view *v, const uint8_t *data, size_t bytes,
                   const uint8_t digest[32], bcir_uc_span *out, size_t capacity, size_t *count) {
  if (!count || !v || !data || !digest || !out || !bytes || bytes > BCIR_UC_MAX_WORDS)
    return BCIR_UC_INVALID;
  *count = 0;
  uint8_t hash[32];
  bcir_sha256_digest(data, bytes, hash);
  if (!bcir_sha256_equal(hash, digest, 32))
    return BCIR_UC_STALE;
  size_t pos = 0, used = 0;
  uint32_t previous = 0;
  field pending = {NULL, 0}, properties = {NULL, 0};
  while (pos < bytes) {
    size_t line = pos;
    field fields[15];
    for (unsigned i = 0; i < 15; i++) {
      size_t start = pos;
      while (pos < bytes && data[pos] != ';' && data[pos] != '\n') {
        if (data[pos] < 32 || data[pos] > 126)
          return BCIR_UC_INVALID;
        pos++;
      }
      fields[i] = (field){data + start, pos - start};
      if (i < 14 ? (pos == bytes || data[pos] != ';') : (pos < bytes && data[pos] != '\n'))
        return BCIR_UC_INVALID;
      if (pos < bytes)
        pos++;
    }
    uint32_t cp, ccc;
    if (!number(fields[0], 16, &cp) || cp >= BCIR_UC_LIMIT || (line && cp <= previous) ||
        !number(fields[3], 10, &ccc) || ccc > 255 || fields[11].size || !fields[1].size)
      return BCIR_UC_INVALID;
    previous = cp;
    field name = fields[1];
    field rest = {fields[2].data, (size_t)(fields[14].data - fields[2].data) + fields[14].size};
    int last = marker(name, ", Last>", 7);
    if (pending.size) {
      if (!last || name.size - 7 != pending.size ||
          !equal_bytes(pending.data, name.data, pending.size) || rest.size != properties.size ||
          !equal_bytes(rest.data, properties.data, rest.size))
        return BCIR_UC_INVALID;
      out[used].last = cp;
      pending.size = 0;
    } else {
      if (last)
        return BCIR_UC_INVALID;
      if (used == capacity)
        return BCIR_UC_SPACE;
      out[used] =
          (bcir_uc_span){cp, cp, (uint32_t)line, (uint32_t)(pos - line - (data[pos - 1] == '\n'))};
      if (marker(name, ", First>", 8)) {
        pending = (field){name.data, name.size - 8};
        properties = rest;
        continue;
      }
    }
    for (uint32_t p = out[used].first; p <= cp; p++) {
      const uint32_t *r = uc_row(v, p);
      if (!(r[8] >> 20) || (r[1] & 255u) != ccc)
        return BCIR_UC_STALE;
    }
    used++;
  }
  if (pending.size || !used)
    return BCIR_UC_INVALID;
  *count = used;
  return 0;
}
