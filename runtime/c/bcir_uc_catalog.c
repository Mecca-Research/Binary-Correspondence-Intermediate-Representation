/* Read only canonical generation records. The hash covers optional fields,
 * ordering and every encoding decision of the admitted UC-8a module. */
#include "bcir_asn1.h"
#include "bcir_sha256.h"
#include "bcir_unicode_internal.h"

#define UC_TABLE_BYTES 1048576u
#define UC_SHARDED_BYTES (16u * UC_TABLE_BYTES + 2048u + 16u)

static int index_page(const uint8_t *der, size_t bytes, const bcir_asn1_tlv *table,
                      bcir_uc_record *rows, size_t cap, size_t *used) {
  if (table->cls != BCIR_ASN1_UNIVERSAL || table->number != 16 || !table->constructed)
    return BCIR_UC_INVALID;
  bcir_asn1_tlv r, point;
  size_t start = *used, n = start;
  bcir_asn1_status st = bcir_asn1_first_child(der, bytes, table, &r);
  while (st == BCIR_ASN1_OK) {
    if (n >= cap)
      return BCIR_UC_SPACE;
    if (n - start >= 4096 || r.cls != BCIR_ASN1_UNIVERSAL || r.number != 16 || !r.constructed ||
        bcir_asn1_first_child(der, bytes, &r, &point) || point.cls != BCIR_ASN1_CONTEXT ||
        point.number || point.constructed || !point.content_len || point.content_len > 3 ||
        point.content[0] >= 128)
      return BCIR_UC_INVALID;
    uint32_t cp = 0;
    for (size_t j = 0; j < point.content_len; j++)
      cp = cp * 256 + point.content[j];
    if (!uc_scalar(cp) || (n && rows[n - 1].point >= cp))
      return BCIR_UC_INVALID;
    rows[n].point = cp;
    rows[n].offset = (uint32_t)r.offset;
    rows[n++].length = (uint32_t)r.total_len;
    st = bcir_asn1_next(der, bytes, table, &r);
  }
  if (n == start || st != BCIR_ASN1_END)
    return BCIR_UC_INVALID;
  *used = n;
  return 0;
}

/* Read the exact implicit tags of the envelope, manifest or directory entry.
 * Only the manifest's final component is constructed. */
static int shard_fields(const uint8_t *p, size_t bytes, const bcir_asn1_tlv *seq,
                        bcir_asn1_tlv *fields, size_t count) {
  if (seq->cls != BCIR_ASN1_UNIVERSAL || seq->number != 16 || !seq->constructed)
    return BCIR_UC_INVALID;
  bcir_asn1_tlv t;
  bcir_asn1_status st = bcir_asn1_first_child(p, bytes, seq, &t);
  for (size_t i = 0; i < count; i++) {
    if (st != BCIR_ASN1_OK || t.cls != BCIR_ASN1_CONTEXT || t.number != i ||
        !!t.constructed != (count == 4 && i == 3))
      return BCIR_UC_INVALID;
    fields[i] = t;
    st = bcir_asn1_next(p, bytes, seq, &t);
  }
  return st == BCIR_ASN1_END ? BCIR_UC_OK : BCIR_UC_INVALID;
}

/* A nonnegative, minimally encoded integer. Even the largest allowed
 * scalar, byte length and row count fit in three signed DER octets. */
static int shard_number(const bcir_asn1_tlv *t, uint32_t *value) {
  if (!t->content_len || t->content_len > 3 || t->content[0] >= 128 ||
      (t->content_len > 1 && !t->content[0] && t->content[1] < 128))
    return BCIR_UC_INVALID;
  *value = 0;
  for (size_t i = 0; i < t->content_len; i++)
    *value = *value * 256 + t->content[i];
  return 0;
}

static void hash_row_id(bcir_sha256 *ids, uint32_t cp) {
  uint8_t key[9];
  size_t n = cp < 65536 ? 4 : cp < 1048576 ? 5 : 6;
  key[0] = 'U';
  key[1] = '+';
  key[2 + n] = '\n';
  for (size_t i = 0; i < n; i++) {
    uint32_t digit = cp & 15;
    key[1 + n - i] = (uint8_t)(digit < 10 ? '0' + digit : 'A' + digit - 10);
    cp >>= 4;
  }
  bcir_sha256_update(ids, key, 3 + n);
}

static int index_shards(const uint8_t *der, size_t bytes, const bcir_asn1_tlv *root,
                        bcir_uc_record *rows, size_t cap, size_t *used) {
  bcir_asn1_tlv envelope[2], manifest, fields[4], entry;
  UC_TRY(shard_fields(der, bytes, root, envelope, 2));
  const uint8_t *p = envelope[0].content;
  size_t len = envelope[0].content_len;
  if (len > 2048 || envelope[1].content_len > 16 * UC_TABLE_BYTES ||
      bcir_asn1_validate_der(p, len, 4) || bcir_asn1_decode_exact(p, len, &manifest))
    return BCIR_UC_INVALID;
  UC_TRY(shard_fields(p, len, &manifest, fields, 4));
  uint32_t version, total;
  UC_TRY(shard_number(&fields[0], &version));
  UC_TRY(shard_number(&fields[1], &total));
  if (version != 1 || total <= 8192 || total > 65536 || fields[2].content_len != 32)
    return BCIR_UC_INVALID;
  if (total > cap)
    return BCIR_UC_SPACE;

  uint8_t digest[32];
  bcir_sha256 ids;
  bcir_sha256_init(&ids);
  size_t at = (size_t)(envelope[1].content - der);
  bcir_asn1_status st = bcir_asn1_first_child(p, len, &fields[3], &entry);
  while (st == BCIR_ASN1_OK) {
    bcir_asn1_tlv f[6], table;
    uint32_t base, count, first, last, octets;
    UC_TRY(shard_fields(p, len, &entry, f, 6));
    UC_TRY(shard_number(&f[0], &base));
    UC_TRY(shard_number(&f[1], &count));
    UC_TRY(shard_number(&f[2], &first));
    UC_TRY(shard_number(&f[3], &last));
    UC_TRY(shard_number(&f[4], &octets));
    if (base != *used || base % 4096 || !count || count > 4096 || base + count > total ||
        !octets || octets > UC_TABLE_BYTES || octets > bytes - at || f[5].content_len != 32)
      return BCIR_UC_INVALID;
    bcir_sha256_digest(der + at, octets, digest);
    if (!bcir_sha256_equal(digest, f[5].content, 32) ||
        bcir_asn1_validate_der(der + at, octets, 16) ||
        bcir_asn1_decode(der, bytes, at, &table) || table.total_len != octets)
      return BCIR_UC_INVALID;
    /* Decode from the outer buffer, so every field retains an absolute offset. */
    UC_TRY(index_page(der, bytes, &table, rows, total, used));
    if (*used != base + count || rows[base].point != first || rows[*used - 1].point != last)
      return BCIR_UC_INVALID;
    for (size_t i = base; i < *used; i++)
      hash_row_id(&ids, rows[i].point);
    at += octets;
    st = bcir_asn1_next(p, len, &fields[3], &entry);
  }
  bcir_sha256_final(&ids, digest);
  if (st != BCIR_ASN1_END || at != bytes || *used != total ||
      !bcir_sha256_equal(digest, fields[2].content, 32))
    return BCIR_UC_INVALID;
  return 0;
}

int bcir_uc_records(const bcir_uc_view *v, const uint8_t *der, size_t bytes, bcir_uc_record *rows,
                    size_t cap, size_t *count) {
  if (!v || !der || !count || !rows || !bytes || bytes > UC_SHARDED_BYTES)
    return BCIR_UC_INVALID;
  *count = 0;
  uint8_t digest[32];
  bcir_sha256_digest(der, bytes, digest);
  if (!bcir_sha256_equal(digest, (const uint8_t *)(v->header + 24), 32))
    return BCIR_UC_STALE;
  bcir_asn1_tlv root, r, point;
  if (bcir_asn1_validate_der(der, bytes, 16) || bcir_asn1_decode_exact(der, bytes, &root) ||
      root.cls != BCIR_ASN1_UNIVERSAL || root.number != 16 || !root.constructed)
    return BCIR_UC_INVALID;
  /* The pinned digest selects a unique image. All layouts keep absolute offsets
   * into that image and a single increasing scalar index across table boundaries. */
  size_t used = 0;
  if (bcir_asn1_first_child(der, bytes, &root, &r))
    return BCIR_UC_INVALID;
  if (r.cls == BCIR_ASN1_CONTEXT) {
    UC_TRY(index_shards(der, bytes, &root, rows, cap, &used));
  } else if (bytes > UC_TABLE_BYTES || bcir_asn1_first_child(der, bytes, &r, &point)) {
    return BCIR_UC_INVALID;
  } else if (point.cls == BCIR_ASN1_CONTEXT) {
    UC_TRY(index_page(der, bytes, &root, rows, cap, &used));
  } else {
    UC_TRY(index_page(der, bytes, &r, rows, cap, &used));
    if (used != 4096 || bcir_asn1_next(der, bytes, &root, &r) != BCIR_ASN1_OK)
      return BCIR_UC_INVALID;
    UC_TRY(index_page(der, bytes, &r, rows, cap, &used));
    if (bcir_asn1_next(der, bytes, &root, &r) != BCIR_ASN1_END)
      return BCIR_UC_INVALID;
  }
  *count = used;
  return 0;
}
int bcir_uc_field(const uint8_t *der, size_t bytes, const bcir_uc_record *rows, size_t count,
                  uint32_t point, unsigned tag, const uint8_t **data, size_t *length) {
  if (!der || !rows || !data || !length || count > 65536 || !uc_scalar(point) || tag > 18 ||
      tag == 13)
    return BCIR_UC_INVALID;
  size_t lo = 0, hi = count;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (rows[mid].point < point)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == count || rows[lo].point != point)
    return BCIR_UC_MISSING;
  bcir_asn1_tlv r, c;
  if (bcir_asn1_decode(der, bytes, rows[lo].offset, &r) || r.total_len != rows[lo].length)
    return BCIR_UC_INVALID;
  bcir_asn1_status st = bcir_asn1_first_child(der, bytes, &r, &c);
  while (st == BCIR_ASN1_OK) {
    if (c.cls != BCIR_ASN1_CONTEXT)
      return BCIR_UC_INVALID;
    if (c.number == tag) {
      *data = c.content;
      *length = c.content_len;
      return 0;
    }
    st = bcir_asn1_next(der, bytes, &r, &c);
  }
  return st == BCIR_ASN1_END ? BCIR_UC_MISSING : BCIR_UC_INVALID;
}

/* Each bucket is grouped by initial scalar. A record holds the suffix
 * length and scalars followed by the number of four-word DUCET elements. */
static const uint32_t *match(const uint32_t *bucket, const uint32_t *tail, size_t n, int *prefix) {
  const uint32_t *p = bucket + 1, *end = p + *bucket, *found = NULL;
  *prefix = 0;
  while (p < end) {
    uint32_t k = *p++;
    size_t j = 0;
    while (j < k && j < n && tail[j] == p[j])
      j++;
    p += k;
    if (j == n) {
      if (n == k)
        found = p;
      else
        *prefix = 1;
    }
    p += 1 + 4 * (*p);
  }
  return found;
}
static int elements(const bcir_uc_view *v, uc_buf text, uc_buf *e) {
  e->n = 0;
  for (size_t i = 0; i < text.n;) {
    uint32_t cp = text.p[i++];
    if (cp == UINT32_MAX)
      continue;
    const uint32_t *r = uc_row(v, cp), *bucket = v->pool + r[16];
    int prefix;
    const uint32_t *best = match(bucket, text.p + i, 0, &prefix);
    size_t used = 0;
    for (size_t k = 1; prefix && k <= text.n - i; k++) {
      const uint32_t *found = match(bucket, text.p + i, k, &prefix);
      if (found) {
        best = found;
        used = k;
      }
    }
    uint32_t suffix[32];
    for (size_t k = 0; k < used; k++)
      suffix[k] = text.p[i + k];
    i += used;
    (void)match(bucket, suffix, used, &prefix);
    unsigned previous = 0;
    for (size_t j = i; prefix && j < text.n; j++) {
      if (text.p[j] == UINT32_MAX)
        continue;
      unsigned cc = uc_cc(v, text.p[j]);
      if (!cc)
        break;
      if (previous < cc) {
        int longer;
        suffix[used] = text.p[j];
        const uint32_t *candidate = match(bucket, suffix, used + 1, &longer);
        if (candidate) {
          best = candidate;
          prefix = longer;
          used++;
          text.p[j] = UINT32_MAX;
          continue;
        }
      }
      previous = cc;
    }
    if (best) {
      for (uint32_t j = 1; j <= 4 * (*best); j++)
        UC_TRY(uc_push(e, best[j]));
    } else {
      int core = (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0xf900 && cp <= 0xfaff);
      uint32_t base = uc_bit(r[1], 29) ? (core ? 0xfb40u : 0xfb80u) : 0xfbc0u;
      uint32_t pair[8] = {base + (cp >> 15), 32, 2, 0, (cp & 32767u) | 32768u, 0, 0, 0};
      for (unsigned j = 0; j < 8; j++)
        UC_TRY(uc_push(e, pair[j]));
    }
  }
  return 0;
}
int bcir_uc_collate(const bcir_uc_view *v, uc_buf text, int shifted, uc_buf *out, uc_buf e) {
  UC_TRY(elements(v, text, &e));
  for (unsigned level = 0; level < (shifted ? 4u : 3u); level++) {
    if (level)
      UC_TRY(uc_push(out, 0));
    int after = 0;
    for (size_t j = 0; j < e.n; j += 4) {
      const uint32_t *p = e.p + j;
      if (shifted) {
        if (p[3]) {
          if (level == 3)
            UC_TRY(uc_push(out, p[0]));
          after = 1;
          continue;
        }
        if (!p[0] && after)
          continue;
        after = 0;
        if (level == 3) {
          if (p[0] || p[1] || p[2])
            UC_TRY(uc_push(out, 0xffff));
          continue;
        }
      }
      if (p[level])
        UC_TRY(uc_push(out, p[level]));
    }
  }
  return 0;
}

static int space(unsigned c) {
  return c == ' ' || (c >= 9 && c <= 13);
}
static int alnum_ascii(unsigned c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}
static int compare(const uint32_t *key, const uint32_t *word, size_t n) {
  for (size_t i = 0; i < *key && i < n; i++) {
    if (key[i + 1] != word[i])
      return key[i + 1] < word[i] ? -1 : 1;
  }
  return *key == n ? 0 : *key < n ? -1 : 1;
}
int bcir_uc_alias(const bcir_uc_view *v, const char *scope, size_t size, const char *s, size_t n,
                  const uint32_t **out, size_t *length) {
  if (!v || !scope || !s || !out || !length || !size || size > 64 || n > 4096)
    return BCIR_UC_INVALID;
  uint32_t word[256];
  size_t k = 0;
  for (; k < size; k++)
    word[k] = (unsigned char)scope[k];
  word[k++] = ':';
  size_t start = k;
  int name = size == 1 && scope[0] == 'n';
  for (size_t i = 0; i < n; i++) {
    unsigned c = (unsigned char)s[i];
    if (c >= 128)
      return BCIR_UC_MISSING;
    if (space(c) || c == '_')
      continue;
    if (c == '-' && (!name || (i && i + 1 < n && alnum_ascii((unsigned char)s[i - 1]) &&
                               alnum_ascii((unsigned char)s[i + 1]))))
      continue;
    if (name && c >= 'a' && c <= 'z')
      c -= 32;
    if (!name && c >= 'A' && c <= 'Z')
      c += 32;
    if (k == 256)
      return BCIR_UC_MISSING;
    word[k++] = c;
  }
  if (!name && k - start > 2 && word[start] == 'i' && word[start + 1] == 's') {
    for (size_t j = start; j + 2 < k; j++)
      word[j] = word[j + 2];
    k -= 2;
  }
  if (size == 3 && scope[0] == 'c' && scope[1] == 'c' && scope[2] == 'c' && k > start &&
      word[start] >= '0' && word[start] <= '9') {
    size_t i = 0;
    while (i < n && space((unsigned char)s[i]))
      i++;
    while (n > i && space((unsigned char)s[n - 1]))
      n--;
    if (i == n || s[i] < '0' || s[i] > '9')
      return BCIR_UC_MISSING;
    while (i + 1 < n && s[i] == '0' && s[i + 1] >= '0' && s[i + 1] <= '9')
      i++;
    k = start;
    while (i < n && s[i] >= '0' && s[i] <= '9') {
      if (k - start == 3)
        return BCIR_UC_MISSING;
      word[k++] = (uint32_t)s[i++];
    }
    if (i < n) {
      if (s[i++] != '.' || i == n)
        return BCIR_UC_MISSING;
      while (i < n)
        if (s[i++] != '0')
          return BCIR_UC_MISSING;
    }
  }
  const uint32_t *index = v->pool + v->pool[1];
  uint32_t lo = 0, hi = index[0] / 2;
  while (lo < hi) {
    uint32_t m = (lo + hi) / 2;
    int cmp = compare(v->pool + index[1 + 2 * m], word, k);
    if (cmp < 0)
      lo = m + 1;
    else if (cmp > 0)
      hi = m;
    else {
      const uint32_t *x = v->pool + index[2 + 2 * m];
      *length = *x;
      *out = x + 1;
      return 0;
    }
  }
  return BCIR_UC_MISSING;
}

/* Re-emit every component, including constructed implicit tags. UC-8a uses
 * single-octet identifiers. The final generation digest is the authority
 * for order, presence, tag types and canonical primitive content. */
static int seal_tlv(uint8_t tag, uint8_t *out, size_t cap, size_t start, size_t *at) {
  size_t n = *at - start - 2, extra = n < 128 ? 0 : n < 256 ? 1 : n < 65536 ? 2 : n < 16777216 ? 3 : 4;
  if (extra > cap - *at)
    return BCIR_UC_SPACE;
  if (extra)
    for (size_t i = *at; i > start + 2; i--)
      out[i + extra - 1] = out[i - 1];
  *at += extra;
  out[start] = tag;
  out[start + 1] = (uint8_t)(extra ? 128 + extra : n);
  for (size_t i = 0; i < extra; i++)
    out[start + 2 + i] = (uint8_t)(n >> (8 * (extra - 1 - i)));
  return BCIR_UC_OK;
}

/* Use a bounded explicit stack. The verifier forbids recursive call cycles.
 * Close a parent only when the final length of each child is known. */
static int emit_tlv(const uint8_t *data, size_t bytes, const bcir_asn1_tlv *root, uint8_t *out,
                    size_t cap, size_t *at) {
  bcir_asn1_tlv stack[17];
  size_t starts[17];
  unsigned depth = 0;
  stack[0] = *root;
  for (;;) {
    bcir_asn1_tlv *t = &stack[depth];
    if (t->number >= 31)
      return BCIR_UC_INVALID;
    if (cap - *at < 2)
      return BCIR_UC_SPACE;
    starts[depth] = *at;
    *at += 2;
    if (t->constructed) {
      if (depth == 16)
        return BCIR_UC_INVALID;
      bcir_asn1_status st = bcir_asn1_first_child(data, bytes, t, &stack[depth + 1]);
      if (st == BCIR_ASN1_OK) {
        depth++;
        continue;
      }
      if (st != BCIR_ASN1_END)
        return BCIR_UC_INVALID;
    } else {
      if (t->content_len > cap - *at)
        return BCIR_UC_SPACE;
      for (size_t i = 0; i < t->content_len; i++)
        out[(*at)++] = t->content[i];
    }
    for (;;) {
      UC_TRY(seal_tlv(data[stack[depth].offset], out, cap, starts[depth], at));
      if (!depth)
        return BCIR_UC_OK;
      bcir_asn1_status st = bcir_asn1_next(data, bytes, &stack[depth - 1], &stack[depth]);
      if (st == BCIR_ASN1_OK)
        break;
      if (st != BCIR_ASN1_END)
        return BCIR_UC_INVALID;
      depth--;
    }
  }
}

int bcir_uc_canonical(const bcir_uc_view *v, const uint8_t *data, size_t bytes, int ber,
                      uint8_t *out, size_t cap, size_t *written) {
  if (!v || !data || !out || !written || !bytes || bytes > UC_SHARDED_BYTES || (ber != 0 && ber != 1))
    return BCIR_UC_INVALID;
  *written = 0;
  bcir_asn1_tlv t;
  if (bcir_asn1_decode_exact(data, bytes, &t) || data[0] != 0x30 ||
      (!ber && bcir_asn1_validate_der(data, bytes, 16)))
    return BCIR_UC_INVALID;
  if (bytes > UC_TABLE_BYTES && (!t.content_len || t.content[0] != 0x80))
    return BCIR_UC_INVALID;
  size_t total = 0;
  UC_TRY(emit_tlv(data, bytes, &t, out, cap, &total));
  uint8_t digest[32];
  bcir_sha256_digest(out, total, digest);
  if (!bcir_sha256_equal(digest, (const uint8_t *)(v->header + 24), 32))
    return BCIR_UC_STALE;
  *written = total;
  return 0;
}
