"""IF-5b: cgen's X.690 rule -- DER out, BER in.

`cgen` compiles a module's types to straight-line C for the canonical PER and OER rules; this
adds the rule BCIR digests by, X.690's DER (clauses 8, 10 and 11), with the decoder that reads
every BER spelling of the same values (clause 8). The rule is named `der`: its encoder writes
the one DER spelling of a value, its decoder (`<prefix>der_decode_<T>`) reads BER, and a third
entry point (`<prefix>der_decode_der_<T>`) reads DER alone -- BER's decode, then the value's DER
compared with the input, which is exactly "the input is the DER of the value it spells" (an open
type's contents included: the encoder writes only octets a schema-free DER walk accepts,
`bcir_asn1_validate_der_typed`). The additions a later version made to an extensible SEQUENCE or
SET (X.680 25.1) are passed over where they may come, as on every rule; no DER of this version
has them, so the third entry point answers `P_E_LIMIT` for an input that does.

**The tags are flattened when the C is written.** A component's tag, the tags its type carries
through references, and the type's universal tag compose by X.690 8.14: an EXPLICIT tag wraps
everything inside it in a constructed encoding, an IMPLICIT one replaces the tag below it and
keeps its constructed bit. `wire_tags` reduces that stack to the wrappers an encoder opens and
the one tag the contents sit under, written into the C as constant identifier octets; an
untagged CHOICE or open type has no tag of its own (X.680 29.1, X.681 14), and shows what it
holds.

**The encoder writes forward and allocates nothing.** A primitive's length is known before its
contents are written; a constructed encoding reserves one length octet, and when its contents
outgrow the short form they move up by the long form's extra octets (`P_der_close`). A SET's
components are sorted by tag (10.3) and a SET OF's by their octets (11.6) in the output itself:
an insertion sort whose every move is a rotation.

**The decoder reads through runtime/c's walker**, `bcir_asn1.h`, the C twin of `bcir/asn1/tlv.py`
-- not a fourth copy of X.690's structure (AGENTS.md) -- as views into the input: it copies only
to join a constructed string's segments, to clear a BIT STRING's padding, to respell an open
type's lengths as the oracle's `encode_tlv` does, or to have a UTCTime or a GeneralizedTime as DER
spells the instant (`values.canonical_time`). It accepts what the oracle's BER decode
accepts, held to the constraints the C type carries as every cgen decoder is (a value outside
them is no value of the type: the oracle's DER rail leaves that to `admit.py`): the least and the
greatest value of a number, the least and the greatest size of a string or a list, a character
string's alphabet, and the mantissa, base and exponent of a REAL. An extension marker leaves none.
"""

from __future__ import annotations

from .cgen import (
    _CGEN_STRINGS,
    _TIME_OF,
    _UTF8_STRINGS,
    CMember,
    CModel,
    CType,
    _bits_check,
    _c_int,
    _ctype_range,
    _default_sym,
    _Emitter,
    _indent,
    _least_size,
    _none_of,
    _oid_check,
    _sizes_of,
    _time_check,
    _time_loose,
    _to_default,
    _to_told,
    _unused,
)
from .schema import _added_to, flat_components, insertion_point, later_in, others_there, tags_named
from .tags import Asn1Error, Tag, Universal, encode_tag

DER = "der"

# --- the C library ----------------------------------------------------------------------------

DER_IO = r"""
/* --- X.690 DER out, BER in (IF-5b) ---------------------------------------------------------- */
#define P_NONE (-1)
#define P_TLV_DEPTH 64u
typedef struct {
  const uint8_t *d;
  size_t n;
  int *later; /* set when an addition of a later version was passed over */
  uint32_t syntax; /* by which rules the input is read, BER's or DER's: @syntax */
} P_ber;

/* An identifier, then 10.1's definite length in the fewest octets. */
static int P_der_head(P_bw *w, const uint8_t *tag, unsigned tn, size_t n) {
  unsigned k = n < 128u ? 0u : P_uoctets((uint64_t)n);
  P_NEED(w, (size_t)tn + 1u + k);
  memcpy(w->p, tag, tn);
  w->p += tn;
  if (k == 0u) {
    *w->p++ = (uint8_t)n;
  } else {
    *w->p++ = (uint8_t)(0x80u | k);
    P_store_be(w->p, (uint64_t)n, k);
    w->p += k;
  }
  return P_OK;
}
/* A constructed encoding opened: its identifier, and one octet reserved for its length. */
static int P_der_open(P_bw *w, const uint8_t *tag, unsigned tn, uint8_t **at) {
  P_NEED(w, (size_t)tn + 1u);
  memcpy(w->p, tag, tn);
  w->p += tn;
  *at = w->p++;
  return P_OK;
}
/* ... and closed: the contents from at + 1 to the cursor measured, their length written at
 * `at`, the contents moved up past a long form's extra octets (10.1). */
static int P_der_close(P_bw *w, uint8_t *at) {
  size_t n = (size_t)(w->p - at) - 1u;
  unsigned k;
  if (n < 128u) {
    *at = (uint8_t)n;
    return P_OK;
  }
  k = P_uoctets((uint64_t)n);
  P_NEED(w, k);
  memmove(at + 1 + k, at + 1, n);
  *at = (uint8_t)(0x80u | k);
  P_store_be(at + 1, (uint64_t)n, k);
  w->p += k;
  return P_OK;
}
/* The two digits of `v`, which is below 100. */
static void P_two_put(uint8_t *p, unsigned v) {
  p[0] = (uint8_t)(48u + v / 10u);
  p[1] = (uint8_t)(48u + v % 10u);
}
static int P_der_bytes(P_bw *w, const uint8_t *tag, unsigned tn, const uint8_t *p, size_t n) {
  int st = P_der_head(w, tag, tn, n);
  if (st != P_OK) return st;
  P_NEED(w, n);
  if (n) memcpy(w->p, p, n);
  w->p += n;
  return P_OK;
}
/* 8.3: two's complement in the fewest octets. */
static int P_der_sint(P_bw *w, const uint8_t *tag, unsigned tn, int64_t v) {
  unsigned k = P_soctets(v);
  int st = P_der_head(w, tag, tn, k);
  if (st != P_OK) return st;
  P_NEED(w, k);
  P_store_be(w->p, (uint64_t)v, k);
  w->p += k;
  return P_OK;
}
static int P_der_uint(P_bw *w, const uint8_t *tag, unsigned tn, uint64_t v) {
  unsigned k = P_uoctets(v), lead = (unsigned)(v >> (8u * k - 1u)) & 1u;
  int st = P_der_head(w, tag, tn, k + lead);
  if (st != P_OK) return st;
  P_NEED(w, k + lead);
  if (lead) *w->p++ = 0u; /* a set top bit would read negative */
  P_store_be(w->p, v, k);
  w->p += k;
  return P_OK;
}
/* 8.6.2: the unused-bit count, then the bits (their padding clear, 11.2.1). */
static int P_der_bits(P_bw *w, const uint8_t *tag, unsigned tn, const uint8_t *p, size_t nbits) {
  size_t nb = (nbits >> 3) + ((nbits & 7u) != 0u);
  int st = P_der_head(w, tag, tn, nb + 1u);
  if (st != P_OK) return st;
  P_NEED(w, nb + 1u);
  *w->p++ = (uint8_t)((8u - (nbits & 7u)) & 7u);
  if (nb) memcpy(w->p, p, nb);
  w->p += nb;
  return P_OK;
}

/* The identifier octets at `p` (8.1.2): one, or the high-tag-number form's run. Only ever read
 * over identifiers this file wrote or the walker accepted. */
static size_t P_ber_idlen(const uint8_t *p) {
  size_t i = 1u;
  if ((p[0] & 0x1Fu) != 0x1Fu) return 1u;
  while (p[i] & 0x80u) i++;
  return i + 1u;
}
static uint32_t P_der_tag_number(const uint8_t *p) {
  uint32_t n = 0u;
  size_t i = 1u;
  if ((p[0] & 0x1Fu) != 0x1Fu) return p[0] & 0x1Fu;
  do {
    n = (n << 7) | (uint32_t)(p[i] & 0x7Fu);
  } while (p[i++] & 0x80u);
  return n;
}
/* The tag at `p` as `P_later.key` has it: @syntax */
static uint64_t P_der_key(const uint8_t *p) { return (uint64_t)(p[0] >> 6) << 62 | P_der_tag_number(p); } /* @syntax */
/* X.680 8.6's order of two tags: the class, then the number; the constructed bit no part. */
static int P_der_tag_cmp(const uint8_t *a, const uint8_t *b) {
  uint32_t na, nb;
  if ((a[0] >> 6) != (b[0] >> 6)) return (a[0] >> 6) < (b[0] >> 6) ? -1 : 1;
  na = P_der_tag_number(a);
  nb = P_der_tag_number(b);
  return na == nb ? 0 : (na < nb ? -1 : 1);
}
/* One definite encoding's whole length -- this encoder writes no other kind. */
static size_t P_der_size(const uint8_t *p) {
  size_t i = P_ber_idlen(p);
  unsigned k;
  if ((p[i] & 0x80u) == 0u) return i + 1u + p[i];
  k = p[i] & 0x7Fu;
  return i + 1u + k + (size_t)P_load_be(p + i + 1u, k);
}
static void P_der_reverse(uint8_t *a, uint8_t *b) {
  while (a < b) {
    uint8_t t;
    b--;
    t = *a;
    *a = *b;
    *b = t;
    a++;
  }
}
/* The encodings in [base, end) sorted in place: by tag (10.3, a SET) or as octet strings, the
 * shorter zero-padded (11.6, a SET OF), equal ones in the order written. An encoder allocates
 * nothing, and this one needs no spare output: a merge sort whose every move is an exchange of two
 * neighbouring runs, so that a set a peer chose costs its size times the square of a logarithm. */
static int P_der_below(const uint8_t *x, const uint8_t *y, int by_tag) { /* whether x goes before y */
  return (by_tag ? P_der_tag_cmp(x, y) : P_cmp_padded(x, P_der_size(x), y, P_der_size(y))) < 0;
}
static uint8_t *P_der_over(uint8_t *at, size_t n) { /* past the `n` encodings from `at` on */
  while (n-- > 0u) at += P_der_size(at);
  return at;
}
/* The `na` encodings from `a` and the `nb` after them, from `m`, each in order, made one run: the middle
 * one of the longer run and its place in the other divide both, what stands between them is exchanged,
 * and that one is where it belongs. Left are the two parts before it and the two after it. */
static void P_der_merge(uint8_t *a, size_t na, uint8_t *m, size_t nb, int by_tag) {
  while (na != 0u && nb != 0u) {
    const int first = na >= nb;
    size_t i = first ? na / 2u : 0u, k = first ? 0u : nb / 2u;
    uint8_t *x = P_der_over(a, i), *y = P_der_over(m, k), *to, *middle;
    if (first)
      for (; k < nb && P_der_below(y, x, by_tag); k++) y += P_der_size(y);
    else
      for (; i < na && !P_der_below(y, x, by_tag); i++) x += P_der_size(x);
    to = first ? y : y + P_der_size(y); /* the run after `m` that goes before `x` */
    P_der_reverse(x, m);
    P_der_reverse(m, to);
    P_der_reverse(x, to);
    middle = x + (y - m);
    P_der_merge(a, i, x, k, by_tag);
    a = middle + P_der_size(middle);
    na -= first ? i + 1u : i;
    nb -= first ? k : k + 1u;
    m = to;
  }
}
static uint8_t *P_der_order(uint8_t *at, size_t n, int by_tag) { /* `n` encodings from `at` on; their end */
  uint8_t *m, *b;
  if (n < 2u) return P_der_over(at, n);
  m = P_der_order(at, n / 2u, by_tag);
  b = P_der_order(m, n - n / 2u, by_tag);
  P_der_merge(at, n / 2u, m, n - n / 2u, by_tag);
  return b;
}
static void P_der_sort(uint8_t *base, uint8_t *end, int by_tag) {
  uint8_t *at = base;
  size_t n = 0u;
  int ordered = 1;
  while (at < end) {
    uint8_t *const next = at + P_der_size(at);
    if (next < end && P_der_below(next, at, by_tag)) ordered = 0;
    at = next;
    n++;
  }
  if (!ordered) (void)P_der_order(base, n, by_tag);
}

/* runtime/c's walker statuses as this file's: a child past its parent's contents is a
 * truncation, nesting past the walker's bound a limit, any other structural fault malformed. */
static int P_ber_st(bcir_asn1_status s) {
  switch (s) {
    case BCIR_ASN1_OK: return P_OK;
    case BCIR_ASN1_END: return P_NONE;
    case BCIR_ASN1_ERR_TRUNCATED: return P_E_TRUNC;
    case BCIR_ASN1_ERR_DEPTH: return P_E_LIMIT;
    default: return P_E_MALFORMED;
  }
}
/* A constructed encoding's first child, its next, or P_NONE when they are done. */
static int P_ber_first(const P_ber *b, const bcir_asn1_tlv *t, bcir_asn1_tlv *c) {
  if (!t->constructed) return P_E_MALFORMED;
  return P_ber_st(bcir_asn1_first_child(b->d, b->n, t, c));
}
static int P_ber_next(const P_ber *b, const bcir_asn1_tlv *t, bcir_asn1_tlv *c) {
  return P_ber_st(bcir_asn1_next(b->d, b->n, t, c));
}
/* 8.14.3: an EXPLICIT tag's one encoding inside it. */
static int P_ber_unwrap(const P_ber *b, const bcir_asn1_tlv *t, bcir_asn1_tlv *c) {
  bcir_asn1_tlv more;
  int st = P_ber_first(b, t, c);
  if (st == P_NONE) return P_E_MALFORMED;
  if (st != P_OK) return st;
  more = *c;
  st = P_ber_next(b, t, &more);
  if (st == P_OK) return P_E_MALFORMED;
  return st == P_NONE ? P_OK : st;
}
/* 8.3: an INTEGER's contents -- primitive (8.3.1), in the fewest octets (8.3.2, a BER rule) --
 * read by the C twin's own value decoder; past 64 bits, a value this codec does not carry. */
static int P_ber_int(const bcir_asn1_tlv *t, int64_t *v) {
  if (t->constructed || t->content_len == 0u) return P_E_MALFORMED;
  if (t->content_len > 1u && ((t->content[0] == 0x00u && (t->content[1] & 0x80u) == 0u) ||
                              (t->content[0] == 0xFFu && (t->content[1] & 0x80u) != 0u)))
    return P_E_MALFORMED;
  if (t->content_len > 8u) return P_E_LIMIT;
  return bcir_asn1_integer(t, v) == BCIR_ASN1_OK ? P_OK : P_E_MALFORMED;
}
static int P_ber_uint(const bcir_asn1_tlv *t, uint64_t *v) {
  int64_t s;
  int st;
  if (!t->constructed && t->content_len == 9u && t->content[0] == 0x00u &&
      (t->content[1] & 0x80u) != 0u) {
    *v = P_load_be(t->content + 1, 8u); /* 2^63 and up: the sign octet, then 64 bits */
    return P_OK;
  }
  st = P_ber_int(t, &s);
  if (st != P_OK) return st;
  if (s < 0) return P_E_MALFORMED; /* below the type's lower bound of zero */
  *v = (uint64_t)s;
  return P_OK;
}
/* A string's contents (8.7, 8.23.6): a primitive encoding's own octets, viewed in the input,
 * or a constructed one's segments -- each UNIVERSAL 4, primitive or itself constructed (8.7.3.2
 * NOTE 2, the oracle's Tlv.flatten_content) -- measured, then joined in the arena. */
static int P_ber_seg_len(const P_ber *b, const bcir_asn1_tlv *t, size_t *n, unsigned depth) {
  bcir_asn1_tlv c;
  int st;
  if (!t->constructed) {
    *n += t->content_len; /* every segment lies inside the input: the sum cannot wrap */
    return P_OK;
  }
  if (depth > P_TLV_DEPTH) return P_E_LIMIT;
  st = P_ber_first(b, t, &c);
  while (st == P_OK) {
    if (c.cls != BCIR_ASN1_UNIVERSAL || c.number != 4u) return P_E_MALFORMED;
    st = P_ber_seg_len(b, &c, n, depth + 1u);
    if (st != P_OK) return st;
    st = P_ber_next(b, t, &c);
  }
  return st == P_NONE ? P_OK : st;
}
static void P_ber_seg_copy(const P_ber *b, const bcir_asn1_tlv *t, uint8_t **at) {
  bcir_asn1_tlv c;
  if (!t->constructed) {
    if (t->content_len) memcpy(*at, t->content, t->content_len);
    *at += t->content_len;
    return;
  }
  if (P_ber_first(b, t, &c) != P_OK) return; /* measured by P_ber_seg_len: no fault left */
  do {
    P_ber_seg_copy(b, &c, at);
  } while (P_ber_next(b, t, &c) == P_OK);
}
static int P_ber_octets(const P_ber *b, const bcir_asn1_tlv *t, P_arena *a, const uint8_t **p,
                        size_t *n) {
  size_t total = 0u;
  uint8_t *buf, *at;
  int st;
  if (!t->constructed) {
    *p = t->content;
    *n = t->content_len;
    return P_OK;
  }
  st = P_ber_seg_len(b, t, &total, 0u);
  if (st != P_OK) return st;
  buf = (uint8_t *)P_alloc(a, total ? total : 1u, 1u, 1u);
  if (buf == NULL) return P_E_LIMIT;
  at = buf;
  P_ber_seg_copy(b, t, &at);
  *p = buf;
  *n = total;
  return P_OK;
}
/* A BIT STRING (8.6): a primitive encoding's unused-bit count and bits, or a constructed one's
 * segments -- each UNIVERSAL 3, only the last with unused bits (8.6.4) -- as the oracle's
 * decode_bitstring reads them. Measured when `at` is NULL, copied after it otherwise. */
static int P_ber_bits_walk(const P_ber *b, const bcir_asn1_tlv *t, size_t *octets,
                           unsigned *unused, uint8_t **at, unsigned depth) {
  bcir_asn1_tlv c;
  int st;
  if (!t->constructed) {
    unsigned u;
    if (t->content_len == 0u) return P_E_MALFORMED; /* 8.6.2: the count octet */
    u = t->content[0];
    if (u > 7u || (t->content_len == 1u && u != 0u)) return P_E_MALFORMED; /* 8.6.2.2-3 */
    if (at != NULL && t->content_len > 1u) {
      memcpy(*at, t->content + 1, t->content_len - 1u);
      *at += t->content_len - 1u;
    }
    *octets += t->content_len - 1u;
    *unused = u;
    return P_OK;
  }
  if (depth > P_TLV_DEPTH) return P_E_LIMIT;
  st = P_ber_first(b, t, &c);
  while (st == P_OK) {
    if (c.cls != BCIR_ASN1_UNIVERSAL || c.number != 3u) return P_E_MALFORMED;
    if (*unused != 0u) return P_E_MALFORMED; /* a segment after one with unused bits */
    st = P_ber_bits_walk(b, &c, octets, unused, at, depth + 1u);
    if (st != P_OK) return st;
    st = P_ber_next(b, t, &c);
  }
  return st == P_NONE ? P_OK : st;
}
/* ... the padding cleared, as BER's reading clears it (values.clear_padding): in a copy when
 * the input's own last octet carries a set padding bit. */
static int P_ber_bits(const P_ber *b, const bcir_asn1_tlv *t, P_arena *a, P_bits *out) {
  size_t octets = 0u, again = 0u;
  unsigned unused = 0u;
  uint8_t *buf, *at;
  int st = P_ber_bits_walk(b, t, &octets, &unused, NULL, 0u);
  if (st != P_OK) return st;
  if (octets > (SIZE_MAX - 7u) / 8u) return P_E_LIMIT;
  out->n = octets * 8u - unused;
  if (!t->constructed &&
      (unused == 0u || (t->content[t->content_len - 1u] & ((1u << unused) - 1u)) == 0u)) {
    out->p = t->content + 1;
    return P_OK;
  }
  buf = (uint8_t *)P_alloc(a, octets ? octets : 1u, 1u, 1u);
  if (buf == NULL) return P_E_LIMIT;
  at = buf;
  unused = 0u;
  (void)P_ber_bits_walk(b, t, &again, &unused, &at, 0u);
  if (octets) buf[octets - 1u] &= (uint8_t)(0xFFu << unused);
  out->p = buf;
  return P_OK;
}
/* An open type's encoding (X.681 14) spelled as the oracle's encode_tlv spells what decode_one
 * read: definite lengths in the fewest octets throughout, everything else as the sender chose
 * it. Measured -- the respelling's size, and whether it is the input's own octets -- ... */
static int P_ber_resize(const P_ber *b, const bcir_asn1_tlv *t, size_t *size, int *plain,
                        unsigned depth) {
  size_t body = 0u, idn = P_ber_idlen(b->d + t->offset);
  if (depth > P_TLV_DEPTH) return P_E_LIMIT;
  if (t->indefinite || t->non_minimal_length) *plain = 0;
  if (!t->constructed) {
    body = t->content_len;
  } else {
    bcir_asn1_tlv c;
    int st = P_ber_first(b, t, &c);
    while (st == P_OK) {
      size_t s = 0u;
      st = P_ber_resize(b, &c, &s, plain, depth + 1u);
      if (st != P_OK) return st;
      if (s > SIZE_MAX / 2u - body) return P_E_LIMIT;
      body += s;
      st = P_ber_next(b, t, &c);
    }
    if (st != P_NONE) return st;
  }
  *size = idn + 1u + (body < 128u ? 0u : P_uoctets((uint64_t)body)) + body;
  return P_OK;
}
/* An addition a later version of the type made (X.680 25.1), which this one passes over: an
 * encoding that is well formed to its end, of which nothing more is known. */
static int P_ber_later(const P_ber *b, const bcir_asn1_tlv *t) {
  size_t size = 0u;
  int plain = 1;
  *b->later = 1;
  return P_ber_resize(b, t, &size, &plain, 0u);
}
/* ... and written. */
static int P_ber_respell(const P_ber *b, const bcir_asn1_tlv *t, P_bw *w, unsigned depth) {
  const uint8_t *id = b->d + t->offset;
  unsigned idn = (unsigned)P_ber_idlen(id);
  uint8_t *at;
  bcir_asn1_tlv c;
  int st;
  if (depth > P_TLV_DEPTH) return P_E_LIMIT;
  if (!t->constructed) return P_der_bytes(w, id, idn, t->content, t->content_len);
  st = P_der_open(w, id, idn, &at);
  if (st != P_OK) return st;
  st = P_ber_first(b, t, &c);
  while (st == P_OK) {
    st = P_ber_respell(b, &c, w, depth + 1u);
    if (st != P_OK) return st;
    st = P_ber_next(b, t, &c);
  }
  if (st != P_NONE) return st;
  return P_der_close(w, at);
}
/* An open type read: the contained encoding as above -- a view when the sender spelled its
 * lengths so, a respelling in the arena otherwise. */
static int P_ber_open_type(const P_ber *b, const bcir_asn1_tlv *t, P_arena *a, P_octets *out) {
  size_t size = 0u;
  int plain = 1, st = P_ber_resize(b, t, &size, &plain, 0u);
  uint8_t *buf;
  P_bw w;
  if (st != P_OK) return st;
  if (plain) {
    out->p = b->d + t->offset;
    out->n = t->total_len;
    return P_OK;
  }
  buf = (uint8_t *)P_alloc(a, size, 1u, 1u);
  if (buf == NULL) return P_E_LIMIT;
  w.p = buf;
  w.end = buf + size;
  st = P_ber_respell(b, t, &w, 0u);
  if (st != P_OK) return st;
  out->p = buf;
  out->n = size;
  return P_OK;
}
/* An open type's value written: one complete encoding (X.681 14), DER as far as a schema-free
 * walk can tell (the oracle's OpenType.encode, der_violations(schema=True)) -- so its octets
 * are written as they are; anything else is no value DER out may carry. */
static int P_der_open_type(P_bw *w, const uint8_t *p, size_t n) {
  if (p == NULL || bcir_asn1_validate_der_typed(p, n, P_TLV_DEPTH) != BCIR_ASN1_OK)
    return P_E_VALUE;
  P_NEED(w, n);
  memcpy(w->p, p, n);
  w->p += n;
  return P_OK;
}
"""


# --- the tags ---------------------------------------------------------------------------------


def wire_tags(kind, comp=None) -> tuple[list[Tag], Tag | None]:
    """How a value of `kind` -- under component `comp`'s tag, when given -- shows on the wire
    (X.690 8.14): the wrappers an encoder opens, outermost first, each the constructed
    encoding of an EXPLICIT tag, and the tag the contents sit under, which an IMPLICIT tag has
    replaced and whose constructed bit it kept. None for an untagged CHOICE or open type: it
    has no tag (X.680 29.1, X.681 14), and shows its alternative's or its contents' own."""
    from .schema import Choice, OpenType, Reference

    layers: list[tuple] = []
    if comp is not None and comp.tag is not None:
        layers.append((comp.tag_class, comp.tag, bool(comp.explicit)))
    seen = 0
    while True:
        layers.extend(getattr(kind, "tags", ()) or ())
        if not isinstance(kind, Reference):
            break
        kind = kind.resolved()
        seen += 1
        if seen > 64:  # pragma: no cover - a reference cycle is the front end's to refuse
            raise Asn1Error("cgen: a reference chain that does not end")
    tags: list[Tag] = [] if isinstance(kind, (Choice, OpenType)) else [kind.untagged_tag()]
    for cls, number, explicit in reversed(layers):
        if explicit:  # 8.14.3: wrap everything below
            tags.insert(0, Tag(cls, number, True))
        elif not tags:  # X.680 31.2.9: an IMPLICIT tag needs a tag to replace
            raise Asn1Error(
                f"cgen: an IMPLICIT [{number}] over an untagged CHOICE or open type has no tag "
                f"to replace (X.680 31.2.9)"
            )
        else:  # 8.14.4: replace the outermost, keeping its constructed bit
            tags[0] = Tag(cls, number, tags[0].constructed)
    if isinstance(kind, (Choice, OpenType)):
        return tags, None
    return tags[:-1], tags[-1]


def _octets_literal(tag: Tag) -> tuple[str, int]:
    """A tag's identifier octets as a C string literal, and their number."""
    raw = encode_tag(tag)
    return '(const uint8_t *)"' + "".join(f"\\x{b:02x}" for b in raw) + '"', len(raw)


def _is_test(var: str, tag: Tag) -> str:
    return f"({var}.cls == {int(tag.cls)}u && {var}.number == {tag.number}u)"


# --- the emitter ------------------------------------------------------------------------------


class DerEmitter(_Emitter):
    """The `der` rule's encoder and decoder for every struct of a model, and its entry points."""

    def __init__(self, model: CModel):  # noqa: D107 - the base's attributes, set for X.690
        self.m = model
        self.rule = DER
        self.rname = DER
        self.P = model.prefix
        self.byte = True
        self.per = False
        self.aligned = False
        self.W = "P_bw"
        self.R = "P_ber"
        self._tmp = 0
        self._xhelpers = []
        self._size_mode = {}  # X.690 sees no PER SIZE extensibility: never set here
        self.counts_empty = False  # an element takes two octets at least
        #: Each member's schema type and component, for its tags: an element's has no component.
        self._types: dict[int, tuple] = {}
        for c in model.structs():
            for m in c.members:
                if m.comp is not None:
                    self._types[id(m)] = (m.comp.type, m.comp)
            if c.element is not None:
                self._types[id(c.element)] = (c.asn1.element, None)
        for c in model.structs():
            if c.kind == "seq" and c.is_set:
                for m in c.members:
                    wrappers, inner = self._layers(m)
                    if not wrappers and inner is None and m.kind.kind != "choice":
                        raise Asn1Error(
                            f"cgen: {c.cname}.{m.name} is an untagged open type in a SET, whose "
                            f"tag no decoder can tell from the others' (X.680 27.3)"
                        )

    def _layers(self, m: CMember) -> tuple[list[Tag], Tag | None]:
        kind, comp = self._types[id(m)]
        return wire_tags(kind, comp)

    def _roots(self) -> list[tuple[str, CType, CMember, str]]:
        """Each codec root: its name, its C type, the member its value is as a TLV -- the
        primitive under a primitive root's one-member struct -- and that value's C spelling."""
        out = []
        for name, c in self.m.codec_roots():
            kind = self.m.types[name]
            if c.wrapper:
                inner = c.members[0]
                m = CMember("value", inner.kind)
                lv = "v->value"
            else:
                m = CMember("root", c)
                lv = "(*v)"
            self._types[id(m)] = (kind, None)
            out.append((name, c, m, lv))
        return out

    def _structs(self) -> list[CType]:
        reached = self.m.uncontained()  # a contained value's type is the other rules' to code
        return [
            c for c in self.m.structs() if c.kind != "octfix" and not c.wrapper and id(c) in reached
        ]

    # -- prototypes, bodies, entry points --------------------------------------------------------

    def prototypes(self) -> list[str]:
        out = []
        for c in self._structs():
            T = f"{self.P}{c.cname}"
            out.append(f"static int {self.fn('enc', c)}(P_bw *w, const {T} *v, unsigned depth);")
            out.append(
                f"static int {self.fn('dec', c)}(const P_ber *b, const bcir_asn1_tlv *t, {T} *v, "
                f"{self.P}arena *a, unsigned depth);"
            )
        return out

    def bodies(self) -> list[str]:
        out = []
        for c in self._structs():
            T = f"{self.P}{c.cname}"
            body = getattr(self, f"_der_enc_{c.kind}")(c)
            out.append(
                f"static int {self.fn('enc', c)}(P_bw *w, const {T} *v, unsigned depth) {{\n"
                f"  int st = P_OK;\n  (void)depth;\n"
                + _unused("w", body)
                + _unused("v", body)
                + body
                + "  return st;\n}\n"
            )
            body = getattr(self, f"_der_dec_{c.kind}")(c)
            out.append(
                f"static int {self.fn('dec', c)}(const P_ber *b, const bcir_asn1_tlv *t, {T} *v, "
                f"{self.P}arena *a, unsigned depth) {{\n"
                f"  int st = P_OK;\n  (void)b;\n  (void)a;\n  (void)depth;\n"
                + _unused("v", body)
                + body
                + "  return st;\n}\n"
            )
        return out

    def extra_prototypes(self, c: CType) -> list[str]:
        T = f"{self.P}{c.cname}"
        return [
            f"int {self.P}der_decode_der_{c.cname}(const uint8_t *in, size_t len, {T} *v, "
            f"{self.P}arena *a);\n"
        ]

    def entry_points(self) -> list[str]:
        out = []
        for _name, c, m, lv in self._roots():
            T = f"{self.P}{c.cname}"
            P = self.P
            root = f"{P}der_root_{c.cname}"
            enc, dec = self._enc_tlv(m, lv), self._dec_tlv(m, lv, "x", matched=False)
            tells = self.m.later
            ber, der = (f", P_SYNTAX_{rule}" if tells else "" for rule in ("BER", "DER"))
            out.append(
                f"int {P}der_encode_{c.cname}(const {T} *v, uint8_t *out, size_t cap, "
                f"size_t *len) {{\n"
                f"  P_bw ws;\n  P_bw *w = &ws;\n  int st = P_OK;\n  unsigned depth = 0u;\n"
                f"  (void)depth;\n  ws.p = out;\n  ws.end = out + cap;\n"
                + _unused("v", enc)
                + enc
                + "  *len = (size_t)(ws.p - out);\n  return st;\n}\n"
            )
            out.append(
                f"static int {root}(const uint8_t *in, size_t len, {T} *v, {P}arena *a, "
                f"int *later{', uint32_t syntax' if tells else ''}) {{\n"
                f"  P_ber bs;\n  const P_ber *b = &bs;\n  bcir_asn1_tlv x;\n  int st;\n"
                f"  unsigned depth = 0u;\n  (void)depth;\n  (void)b;\n  (void)a;\n"
                f"  if (in == NULL) return P_E_TRUNC;\n"
                f"  bs.d = in;\n  bs.n = len;\n  bs.later = later;\n"
                f"{'  bs.syntax = syntax;' + chr(10) if tells else ''}"
                f"  /* exactly one encoding: whatever follows it is malformed (X.690 12.1) */\n"
                f"  st = P_ber_st(bcir_asn1_decode_exact(in, len, &x));\n"
                f"  if (st != P_OK) return st;\n" + _unused("v", dec) + dec + "  return P_OK;\n}\n"
            )
            out.append(
                f"int {P}der_decode_{c.cname}(const uint8_t *in, size_t len, {T} *v, "
                f"{P}arena *a) {{\n  int later = 0;\n  return {root}(in, len, v, a, &later{ber});\n}}\n"
            )
            out.append(
                f"/* DER in: BER's reading, then the value's DER compared with the input -- the\n"
                f" * input is DER exactly when it is the DER of the value it spells, an open\n"
                f" * type's contents included (the encoder writes them only when DER). The arena\n"
                f" * lends `len` octets for the comparison and has them back after. An input with\n"
                f" * additions of a later version is past the limit: this version writes none, so\n"
                f" * there is no DER here to compare them with. */\n"
                f"int {P}der_decode_der_{c.cname}(const uint8_t *in, size_t len, {T} *v, "
                f"{P}arena *a) {{\n"
                f"  size_t used, n = 0u;\n  uint8_t *s;\n  int later = 0;\n"
                f"  int st = {root}(in, len, v, a, &later{der});\n"
                f"  if (st != P_OK) return st;\n  if (later) return P_E_LIMIT;\n"
                f"  used = a->used;\n"
                f"  s = (uint8_t *)P_alloc(a, len ? len : 1u, 1u, 1u);\n"
                f"  if (s == NULL) return P_E_LIMIT;\n"
                f"  st = {P}der_encode_{c.cname}(v, s, len, &n);\n"
                f"  a->used = used;\n"
                f"  /* a value whose DER outgrows the input, or that DER cannot write (a BER-only\n"
                f"   * time), is not what these octets would be were they DER */\n"
                f"  if (st == P_E_SPACE || st == P_E_VALUE) return P_E_MALFORMED;\n"
                f"  if (st != P_OK) return st;\n"
                f"  return n == len && memcmp(s, in, len) == 0 ? P_OK : P_E_MALFORMED;\n}}\n"
            )
        return out

    # -- encoding: one member as a TLV -----------------------------------------------------------

    def _enc_tlv(self, m: CMember, lv: str) -> str:
        """Member `m`, value `lv`, as its complete encoding: its EXPLICIT wrappers opened, the
        contents under the tag left, the wrappers closed."""
        wrappers, inner = self._layers(m)
        out = []
        marks = []
        for tag in wrappers:
            lit, n = _octets_literal(tag)
            at = self.t()
            marks.append(at)
            out.append(
                f"  {{\n  uint8_t *{at};\n  st = P_der_open(w, {lit}, {n}u, &{at});\n"
                f"  if (st != P_OK) return st;\n"
            )
        out.append(self._enc_inner(m, lv, inner))
        for at in reversed(marks):
            out.append(f"  st = P_der_close(w, {at});\n  if (st != P_OK) return st;\n  }}\n")
        return "".join(out)

    def _call_enc(self, m: CMember, lv: str) -> str:
        """A constructed member's contents (or a CHOICE's alternative), by its type's function."""
        k = m.kind
        fn = self.fn("enc", k)
        if m.pointer:
            return (
                f"  if ({lv} == NULL) return P_E_VALUE;\n"
                f"  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                f"  st = {fn}(w, {lv}, depth + 1u);\n  if (st != P_OK) return st;\n"
            )
        if m.recursive:
            return (
                "  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                f"  st = {fn}(w, &{lv}, depth + 1u);\n  if (st != P_OK) return st;\n"
            )
        return f"  st = {fn}(w, &{lv}, depth);\n  if (st != P_OK) return st;\n"

    def _enc_inner(self, m: CMember, lv: str, inner: Tag | None) -> str:
        k = m.kind
        if inner is None:
            if k.kind == "choice":
                return self._call_enc(m, lv)
            return (  # an open type: its value, one complete encoding
                f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
                f"  st = P_der_open_type(w, {lv}.p, {lv}.n);\n  if (st != P_OK) return st;\n"
            )
        lit, n = _octets_literal(inner)
        done = "  if (st != P_OK) return st;\n"
        if k.kind in ("seq", "seqof"):
            at = self.t()
            return (
                f"  {{\n  uint8_t *{at};\n  st = P_der_open(w, {lit}, {n}u, &{at});\n"
                + done
                + self._call_enc(m, lv)
                + f"  st = P_der_close(w, {at});\n"
                + done
                + "  }\n"
            )
        if k.kind == "null":
            return f"  st = P_der_head(w, {lit}, {n}u, 0u);\n" + done
        if k.kind == "bool":
            t = self.t()
            return (
                f"  {{\n  const uint8_t {t} = {lv} ? 0xFFu : 0x00u; /* 11.1 */\n"
                f"  st = P_der_bytes(w, {lit}, {n}u, &{t}, 1u);\n" + done + "  }\n"
            )
        if k.kind == "bigint":  # 8.3: the contents octets are the two's complement octets
            return (
                f"  if (!P_int_minimal({lv}.p, {lv}.n)) return P_E_VALUE;\n"
                f"  st = P_der_bytes(w, {lit}, {n}u, {lv}.p, {lv}.n);\n" + done
            )
        if k.kind == "int":
            check = self._int_check(k, lv)
            if k.signed:
                return check + f"  st = P_der_sint(w, {lit}, {n}u, (int64_t){lv});\n" + done
            return check + f"  st = P_der_uint(w, {lit}, {n}u, (uint64_t){lv});\n" + done
        if k.kind == "enum":
            check = (
                self._later_item(k, lv, "P_E_VALUE") if k.extensible else self._enum_check(k, lv)
            )
            return check + f"  st = P_der_sint(w, {lit}, {n}u, (int64_t){lv});\n" + done
        if k.kind == "octfix":
            return f"  st = P_der_bytes(w, {lit}, {n}u, {lv}.b, {k.size}u);\n" + done
        if k.kind == "bits" and k.asn1.named_bits:  # 11.2.2: no trailing 0 bit, whatever the SIZE
            s, high = self.t(), self._ends(k)[1]
            return (
                _bits_check(lv)
                + f"  {{\n    size_t {s} = P_bits_trim({lv}.p, {lv}.n);\n"
                + ("" if high is None else f"    if ({s} > {high}u) return P_E_VALUE;\n")
                + f"    st = P_der_bits(w, {lit}, {n}u, {lv}.p, {s});\n"
                + done
                + "  }\n"
            )
        if k.kind == "bits":
            return (
                self._size_check(k, lv, "P_E_VALUE")
                + _bits_check(lv)
                + f"  st = P_der_bits(w, {lit}, {n}u, {lv}.p, {lv}.n);\n"
                + done
            )
        if k.kind == "bigreal":  # 8.5 under 11.3: primitive, its contents octets
            return (
                f"  if ({self._number(k, lv)} != P_OK) return P_E_VALUE;\n"
                f"  st = P_der_bytes(w, {lit}, {n}u, {lv}.p, {lv}.n);\n" + done
            )
        if k.kind == "real":  # 8.5 under 11.3.1: primitive, the contents octets P_real_put spells
            c, z = self.t(), self.t()
            return (
                f"  if (!P_real_ok((double){lv}, {k.bounds})) return P_E_VALUE;\n"
                f"  {{\n    uint8_t {c}[12];\n    size_t {z} = P_real_put((double){lv}, {c});\n"
                f"    st = P_der_bytes(w, {lit}, {n}u, {c}, {z});\n" + done + "  }\n"
            )
        if k.kind in _TIME_OF:  # 8.26.2 to 8.26.4: primitive, the digits of its notation
            c, at, digits = self.t(), 0, ""
            for name, width in _TIME_OF[k.kind].numbers:
                for down in range(width - 2, -1, -2):
                    pair = f"{lv}.{name}{f' / {10**down}u' if down else ''} % 100u"
                    digits += f"    P_two_put({c} + {at}, {pair});\n"
                    at += 2
            return (
                f"  if (!P_{k.kind}_ok(&{lv})) return P_E_VALUE;\n  {{\n    uint8_t {c}[{at}];\n{digits}"
                f"    st = P_der_bytes(w, {lit}, {n}u, {c}, {at}u);\n" + done + "  }\n"
            )
        if k.kind == "duration":  # 8.26.5: primitive, its notation without the `P`
            d, size = self.t(), self.t()
            return (
                f"  {{\n    P_duration {d};\n    size_t {size};\n    st = P_duration_held(&{lv}, &{d});\n  "
                + done
                + f"    {size} = P_duration_size(&{d});\n    st = P_der_head(w, {lit}, {n}u, {size});\n  "
                + done
                + f"    P_NEED(w, {size});\n    P_duration_put(&{d}, w->p);\n    w->p += {size};\n  }}\n"
            )
        nonnull = f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
        if k.kind == "octvar":
            check = self._size_check(k, lv, "P_E_VALUE")
        elif k.kind == "oid":
            check = _oid_check(k, lv, "P_E_VALUE")
        elif k.kind == "str":
            check = self._str_held(k, lv, "P_E_VALUE")
        elif k.kind == "time":  # 11.7, 11.8: the one spelling DER writes
            check = _time_check(k, lv, "P_E_VALUE")
        else:  # pragma: no cover - every kind the model makes is above
            raise Asn1Error(f"cgen: no DER encoding for {k.kind}")
        return nonnull + check + f"  st = P_der_bytes(w, {lit}, {n}u, {lv}.p, {lv}.n);\n" + done

    # -- encoding: the constructed types' contents -----------------------------------------------

    def _textual(self, c: CType) -> list[CMember]:
        """A SEQUENCE's members in the order X.690 8.9.2 encodes them -- the definition's, every
        version bracket replaced by its members -- where PER and OER take the root first."""
        by_name = {m.name: m for m in c.members}
        return [by_name[comp.name] for comp in flat_components(c.asn1.components)]

    def _static_tag(self, m: CMember) -> Tag | None:
        wrappers, inner = self._layers(m)
        return wrappers[0] if wrappers else inner

    def _der_enc_seq(self, c: CType) -> str:
        members = self._textual(c) if not c.is_set else list(c.members)
        out = [self._additions_held(c, "P_E_VALUE"), self._external_held(c, "P_E_VALUE")]
        sort = False
        if c.is_set and len(members) > 1:
            keys = [self._static_tag(m) for m in members]
            sort = any(k is None for k in keys) or [(int(k.cls), k.number) for k in keys] != sorted(
                (int(k.cls), k.number) for k in keys
            )
        if sort:
            out.append("  uint8_t *const set_at = w->p;\n")
        # An open type's contained value (`CModel._contained`) is the PER and OER rules' to
        # encode: this rule carries the open type as the octets of its TLV, never a `_sel`.
        out += [f"  if (v->{m.field}_sel != 0u) return P_E_VALUE;\n" for m in members if m.keys]
        for m in members:
            code = (
                self._enc_tlv(m, f"v->{m.field}") if m.kind.kind != "null" else self._enc_tlv(m, "")
            )
            code = self._placed(c, m, code)
            present = self._present(m)
            out.append(code if present == "1" else f"  if ({present}) {{\n{_indent(code)}  }}\n")
        if sort:  # 10.3: by tag, a CHOICE's by the alternative's
            out.append("  P_der_sort(set_at, w->p, 1);\n")
        return "".join(out)

    def _der_enc_seqof(self, c: CType) -> str:
        out = ["  size_t i;\n"]
        if not c.counted:
            out.append("  if (v->n != 0u && v->v == NULL) return P_E_VALUE;\n")
        out.append(self._held_to(self._ends(c), "v->n", "P_E_VALUE"))
        if c.sorted:
            out.append("  uint8_t *const set_at = w->p;\n")
        out.append("  for (i = 0; i < v->n; i++) {\n")
        out.append(_indent(self._enc_tlv(c.element, "v->v[i]")))
        out.append("  }\n")
        if c.sorted:  # 11.6
            out.append("  P_der_sort(set_at, w->p, 0);\n")
        return "".join(out)

    def _der_enc_choice(self, c: CType) -> str:
        out = ["  switch (v->tag) {\n"]
        for i, m in enumerate(c.members):
            lv = f"v->u.{m.field}" if m.kind.kind != "null" else ""
            code = self._placed(c, m, self._enc_tlv(m, lv))
            out.append(f"  case {i}u:\n" + _indent(code) + "    break;\n")
        if self.m.later_in(c) is not None:
            out.append(self._enc_later(c))
        out.append("  default:\n    return P_E_VALUE;\n  }\n")
        return "".join(out)

    def _placed(self, c: CType, m: CMember, code: str) -> str:
        """`code`, which writes the member `m` of `c`, and what it wrote held to its place (`_hold_place`)."""
        if not self.m.later:
            return code
        at = self.t()
        held = self._hold_place(c, m, f"P_der_key({at})")
        return f"  {{\n  const uint8_t *const {at} = w->p;\n{code}{held}  }}\n" if held else code

    def _enc_later(self, c: CType) -> str:
        """An alternative that a later version added, sent on as it came: one encoding, DER as far as that shows
        without its type, with the tag that tells it, which no alternative of this version has."""
        x, at = self.t(), self.t()
        return (
            f"  case {self.m.later_in(c)}u: {{ /* what a later version added */\n"
            f"    const P_later {x} = v->u.later_;\n    const uint8_t *const {at} = w->p;\n"
            f"    if (!P_sends_on({x}.syntax, P_SYNTAX_DER)) return P_E_VALUE;\n"
            + _indent(_none_of(f"{x}.key", tags_named(c.asn1)))
            + f"    st = P_der_open_type(w, {x}.o.p, {x}.o.n);\n    if (st != P_OK) return st;\n"
            f"    if (P_der_key({at}) != {x}.key) return P_E_VALUE;\n  }} break;\n"
        )

    # -- decoding: one member from a TLV ---------------------------------------------------------

    def _match(self, m: CMember, var: str) -> str:
        """The C test that the encoding `var` is member `m`'s: by its outer tag, any of an
        untagged CHOICE's alternatives' (X.680 29.1), anything for an untagged open type."""
        wrappers, inner = self._layers(m)
        tag = wrappers[0] if wrappers else inner
        if tag is not None:
            return _is_test(var, tag)
        if m.kind.kind == "choice":
            return "(" + " || ".join(self._match(alt, var) for alt in m.kind.members) + ")"
        return "1"

    def _in_place(self, c: CType, m: CMember, var: str) -> str:
        """`_match` where the encoding `var` stands in one of `c`. An untagged CHOICE to which a later version adds has
        each tag there that is none of what can be in its place (X.680 52.7, `schema._is_in_place`): its own among
        them, which 25.6 and 27.3 keep apart from those."""
        if not self.m.later or not _added_to(m.comp):
            return self._match(m, var)
        by_name = {member.name: member for member in c.members}
        others = [self._match(by_name[other.name], var) for other in others_there(c.asn1, m.comp)]
        return f"!({' || '.join(others)})" if others else "1"

    def _shown(self, m: CMember, var: str) -> list[str]:
        """That test for each tag member `m` shows apart: an untagged open type shows none."""
        wrappers, inner = self._layers(m)
        tag = wrappers[0] if wrappers else inner
        if tag is None and m.kind.kind == "choice":
            return [test for alt in m.kind.members for test in self._shown(alt, var)]
        return [] if tag is None else [_is_test(var, tag)]

    def _dec_tlv(self, m: CMember, lv: str, var: str, *, matched: bool) -> str:
        """Member `m` read from the encoding `var` into `lv`: its outer tag checked unless the
        caller matched it, each EXPLICIT wrapper opened to its one encoding (8.14.3), the tag
        left checked, the contents read."""
        wrappers, inner = self._layers(m)
        out = []
        closes = 0
        cur = var
        for i, tag in enumerate(wrappers):
            if i or not matched:
                out.append(f"  if (!{_is_test(cur, tag)}) return P_E_MALFORMED;\n")
            nxt = self.t()
            out.append(
                f"  {{\n  bcir_asn1_tlv {nxt};\n  st = P_ber_unwrap(b, &{cur}, &{nxt});\n"
                f"  if (st != P_OK) return st;\n"
            )
            closes += 1
            cur = nxt
        if inner is not None and (wrappers or not matched):
            out.append(f"  if (!{_is_test(cur, inner)}) return P_E_MALFORMED;\n")
        out.append(self._dec_inner(m, lv, cur, inner))
        out.append("  }\n" * closes)
        return "".join(out)

    def _call_dec(self, m: CMember, lv: str, cur: str) -> str:
        k = m.kind
        fn = self.fn("dec", k)
        if m.pointer:
            T = f"{self.P}{k.cname}"
            return (
                f"  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                f"  {lv} = ({T} *)P_alloc(a, 1u, sizeof({T}), _Alignof({T}));\n"
                f"  if ({lv} == NULL) return P_E_LIMIT;\n"
                f"  st = {fn}(b, &{cur}, {lv}, a, depth + 1u);\n  if (st != P_OK) return st;\n"
            )
        if m.recursive:
            return (
                "  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                f"  st = {fn}(b, &{cur}, &{lv}, a, depth + 1u);\n  if (st != P_OK) return st;\n"
            )
        return f"  st = {fn}(b, &{cur}, &{lv}, a, depth);\n  if (st != P_OK) return st;\n"

    def _dec_inner(self, m: CMember, lv: str, cur: str, inner: Tag | None) -> str:
        k = m.kind
        if inner is None:
            if k.kind == "choice":
                return self._call_dec(m, lv, cur)
            return f"  st = P_ber_open_type(b, &{cur}, a, &{lv});\n  if (st != P_OK) return st;\n"
        done = "  if (st != P_OK) return st;\n"
        if k.kind in ("seq", "seqof"):
            return f"  if (!{cur}.constructed) return P_E_MALFORMED;\n" + self._call_dec(m, lv, cur)
        if k.kind == "null":  # 8.8: primitive, no contents
            return f"  if ({cur}.constructed || {cur}.content_len != 0u) return P_E_MALFORMED;\n"
        if k.kind == "bool":  # 8.2: one octet, any of it set TRUE under BER
            return (
                f"  if ({cur}.constructed || {cur}.content_len != 1u) return P_E_MALFORMED;\n"
                f"  {lv} = {cur}.content[0] ? 1u : 0u;\n"
            )
        if k.kind == "bigint":  # 8.3: primitive, the fewest octets under BER too (8.3.2); zero copy
            return (
                f"  if ({cur}.constructed || !P_int_minimal({cur}.content, {cur}.content_len)) "
                f"return P_E_MALFORMED;\n  {lv}.p = {cur}.content;\n  {lv}.n = {cur}.content_len;\n"
            )
        if k.kind == "int":
            t = self.t()
            lo, hi = _ctype_range(k.ctype)
            if k.signed:
                tests = []
                if lo > -(1 << 63):
                    tests.append(f"{t} < {_c_int(lo)}")
                if hi < (1 << 63) - 1:
                    tests.append(f"{t} > {hi}")
                fits = f"    if ({' || '.join(tests)}) return P_E_MALFORMED;\n" if tests else ""
                read = f"    int64_t {t};\n    st = P_ber_int(&{cur}, &{t});\n"
            else:
                fits = f"    if ({t} > {hi}u) return P_E_MALFORMED;\n" if hi < (1 << 64) - 1 else ""
                read = f"    uint64_t {t};\n    st = P_ber_uint(&{cur}, &{t});\n"
            # A C type narrower than 64 bits is one the constraint chose: a value past it is
            # outside the type, as `_int_check` holds the rest of the range.
            return (
                "  {\n"
                + read
                + "  "
                + done
                + fits
                + f"    {lv} = ({k.ctype}){t};\n  }}\n"
                + self._int_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind == "enum":
            t = self.t()
            fits = (
                ""
                if k.ctype == "int64_t"
                else f"    if ({t} < 0 || {t} > (int64_t)UINT32_MAX) return P_E_LIMIT;\n"
            )
            check = self._later_item(k, lv, "P_E_LIMIT")
            if not k.extensible:
                check = self._enum_check(k, lv, "P_E_MALFORMED")
            return (
                f"  {{\n    int64_t {t};\n    st = P_ber_int(&{cur}, &{t});\n  "
                + done
                + fits
                + f"    {lv} = ({k.ctype}){t};\n  }}\n"
                + check
            )
        if k.kind == "bigreal":  # 8.5: primitive; every spelling BER permits, kept as 11.3 has it
            held = "" if k.seen is None else f"  st = {self._number(k, lv)};\n" + done
            return (
                f"  if ({cur}.constructed) return P_E_MALFORMED;\n"
                f"  st = P_number_ber({cur}.content, {cur}.content_len, a, &{lv}.p, &{lv}.n);\n"
                + done
                + held
            )
        if k.kind == "real":  # 8.5: primitive; every binary spelling BER permits is read
            d = self.t()
            return (
                f"  if ({cur}.constructed) return P_E_MALFORMED;\n"
                f"  {{\n    double {d};\n"
                f"    st = P_real_get_ber({cur}.content, {cur}.content_len, &{d}, {k.bounds});\n  "
                + done
                + f"    {lv} = ({k.ctype}){d};\n  }}\n"
            )
        if k.kind in _TIME_OF:  # 8.26.2 to 8.26.4: primitive, the digits of its notation
            at, numbers = 0, ""
            for name, width in _TIME_OF[k.kind].numbers:
                pairs = [f"P_two({cur}.content + {at + i})" for i in range(0, width, 2)]
                value = pairs[0] if width == 2 else f"({pairs[0]} * 100u + {pairs[1]})"
                numbers += f"  {lv}.{name} = (uint{4 * width}_t){value};\n"
                at += width
            return (
                f"  if ({cur}.constructed || {cur}.content_len != {at}u || !P_digits({cur}.content, {at}u))"
                f" return P_E_MALFORMED;\n{numbers}  if (!P_{k.kind}_ok(&{lv})) return P_E_MALFORMED;\n"
            )
        if k.kind == "duration":  # 8.26.5: primitive; each spelling that BER has
            return (
                f"  if ({cur}.constructed) return P_E_MALFORMED;\n"
                f"  st = P_duration_get({cur}.content, {cur}.content_len, &{lv});\n" + done
            )
        if k.kind == "oid":  # 8.19 to 8.22: primitive; viewed in the input once checked
            return (
                f"  if ({cur}.constructed) return P_E_MALFORMED;\n"
                f"  {lv}.p = {cur}.content;\n  {lv}.n = {cur}.content_len;\n"
                + _oid_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind == "bits":
            settle = ""
            if k.asn1.named_bits:  # 11.2.2 NOTE 1: at a size its constraint allows
                s = self.t()
                settle = (
                    f"  {{\n    size_t {s} = P_bits_trim({lv}.p, {lv}.n);\n"
                    + _indent(_least_size(_sizes_of(k), s))
                    + f"    st = P_bits_resize(a, &{lv}, {s});\n"
                    + done
                    + "  }\n"
                )
            return (
                f"  st = P_ber_bits(b, &{cur}, a, &{lv});\n"
                + done
                + settle
                + self._size_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind == "octfix":
            p, n = self.t(), self.t()
            return (
                f"  {{\n    const uint8_t *{p};\n    size_t {n};\n"
                f"    st = P_ber_octets(b, &{cur}, a, &{p}, &{n});\n  "
                + done
                + f"    if ({n} != {k.size}u) return P_E_MALFORMED;\n"
                f"    memcpy({lv}.b, {p}, {k.size}u);\n  }}\n"
            )
        read = f"  st = P_ber_octets(b, &{cur}, a, &{lv}.p, &{lv}.n);\n" + done
        if k.kind == "octvar":
            return read + self._size_check(k, lv, "P_E_MALFORMED")
        if k.kind == "str":
            return read + self._str_held(k, lv, "P_E_MALFORMED")
        if k.kind == "time":
            return read + _time_loose(k, lv, "P_E_MALFORMED")
        raise Asn1Error(f"cgen: no BER decoding for {k.kind}")  # pragma: no cover

    def _absent(self, c: CType, m: CMember) -> str:
        if m.default:
            return _indent(_to_default(m, DER))
        if m.told_by:  # the schema's octets, DER's, whatever the components beside it are
            return (
                f"    {{\n      const {self.P}{c.cname} *d = {_default_sym(m, DER)}(v);\n"
                f"{_to_told(m)}    }}\n"
            )
        if m.optional:
            return f"    v->has_{m.field} = 0u;\n"
        return "    return P_E_MALFORMED;\n"

    def _found(self, m: CMember, var: str) -> str:
        lv = f"v->{m.field}" if m.kind.kind != "null" else ""
        code = self._dec_tlv(m, lv, var, matched=True)
        if m.optional:
            code += f"  v->has_{m.field} = 1u;\n"
        return code

    # -- decoding: the constructed types' contents -----------------------------------------------

    def _pass_later(self, before, trailing, told: bool) -> str:
        """Past a later version's additions, to the first encoding that one of the `trailing`
        root members takes, up to the first of those that has to be there -- or to the end. The
        first addition has no tag of the OPTIONAL and DEFAULT members just `before` it (X.680
        25.6): with one, it is that member out of its place, or there twice. `told`, `x_later`
        says that there was an addition."""
        ahead = "more == P_OK"
        for m in trailing:
            ahead += f" && !({self._match(m, 'c')})"
            if not (m.optional or m.default):
                break
        run = []
        for m in reversed(before):
            if m.mandatory or not (m.optional or m.default):
                break
            run += self._shown(m, "c")
        misplaced = f"  if ({ahead} && ({' || '.join(run)})) return P_E_MALFORMED;\n" if run else ""
        return misplaced + (
            f"  while ({ahead}) {{\n"
            "    int later = P_ber_later(b, &c);\n    if (later != P_OK) return later;\n"
            + ("    x_later = 1u;\n" if told else "")
            + "    more = P_ber_next(b, t, &c);\n    if (more > 0) return more;\n  }\n"
        )

    def _der_dec_seq(self, c: CType) -> str:
        out = [
            "  bcir_asn1_tlv c;\n  int more;\n",
            "  if (!t->constructed) return P_E_MALFORMED;\n",
        ]
        told = self._passes_later(c)
        if told:
            out.append("  unsigned x_later = 0u;\n")
        out.append("  more = P_ber_first(b, t, &c);\n  if (more > 0) return more;\n")
        if c.is_set:  # 8.11: by tag, in any order, each at most once
            seen = [f"s{i}" for i in range(len(c.members))]
            if seen:
                out.append("".join(f"  uint8_t {s} = 0u;\n" for s in seen))
            out.append("  while (more == P_OK) {\n")
            for i, m in enumerate(c.members):
                out.append(
                    f"    {'if' if i == 0 else '} else if'} ({self._in_place(c, m, 'c')}) {{\n"
                    f"    if ({seen[i]}) return P_E_MALFORMED;\n    {seen[i]} = 1u;\n"
                    + _indent(_indent(self._found(m, "c")))
                )
            out.append(
                ("    } else {\n" if c.members else "    {\n")
                + (
                    "      int later = P_ber_later(b, &c);\n      if (later != P_OK) return later;\n"
                    if c.extensible
                    else "      return P_E_MALFORMED; /* a component no member takes */\n"
                )
                + "    }\n    more = P_ber_next(b, t, &c);\n    if (more > 0) return more;\n  }\n"
            )
            for i, m in enumerate(c.members):
                out.append(f"  if (!{seen[i]}) {{\n{self._absent(c, m)}  }}\n")
        else:  # 8.9.2: in the definition's order
            members = self._textual(c)
            later = insertion_point(c.asn1) if c.extensible else -1
            for at, m in enumerate(members):
                if at == later:
                    out.append(self._pass_later(members[:at], members[at:], told))
                out.append(
                    f"  if (more == P_OK && {self._in_place(c, m, 'c')}) {{\n"
                    + _indent(self._found(m, "c"))
                    + "    more = P_ber_next(b, t, &c);\n    if (more > 0) return more;\n"
                    + "  } else {\n"
                    + self._absent(c, m)
                    + "  }\n"
                )
            if later == len(members):
                out.append(self._pass_later(members, (), told))
            else:
                out.append("  if (more == P_OK) return P_E_MALFORMED; /* no member takes it */\n")
        out.append(self._additions_held(c, "P_E_MALFORMED", later="x_later" if told else None))
        out.append(self._external_held(c, "P_E_MALFORMED"))
        out += [
            f"  v->{m.field}_sel = 0u; /* the TLV's octets, unresolved */\n"
            for m in c.members
            if m.keys
        ]
        return "".join(out)

    def _der_dec_seqof(self, c: CType) -> str:
        out = [
            f"  bcir_asn1_tlv c;\n  size_t {'' if c.counted else 'i, '}n = 0u;\n  int more;\n",
            "  if (!t->constructed) return P_E_MALFORMED;\n",
            # Counted first, so the array is allocated once and exactly; each element is an
            # encoding of two octets at least, so the input bounds the count.
            "  more = P_ber_first(b, t, &c);\n",
            "  while (more == P_OK) {\n    n++;\n    more = P_ber_next(b, t, &c);\n  }\n",
            "  if (more > 0) return more;\n",
            self._held_to(self._ends(c), "n", "P_E_MALFORMED"),
        ]
        if c.counted:
            out.append("  v->n = n;\n  more = P_ber_first(b, t, &c);\n  while (more == P_OK) {\n")
        else:
            elem = self._ctype_decl(c.element)
            out.append(
                f"  v->n = n;\n  v->v = NULL;\n  if (n) {{\n"
                f"    v->v = ({elem} *)P_alloc(a, n, sizeof({elem}), _Alignof({elem}));\n"
                f"    if (v->v == NULL) return P_E_LIMIT;\n  }}\n"
                "  more = P_ber_first(b, t, &c);\n  for (i = 0; more == P_OK; i++) {\n"
            )
        out.append(_indent(self._dec_tlv(c.element, "v->v[i]", "c", matched=False)))
        out.append("    more = P_ber_next(b, t, &c);\n    if (more > 0) return more;\n  }\n")
        return "".join(out)

    def _der_dec_choice(self, c: CType) -> str:
        unknown = "P_E_LIMIT" if c.extensible else "P_E_MALFORMED"
        last = f"  return {unknown}; /* no alternative's tag (X.680 29.1) */\n"
        others, later = later_in(c.asn1) if self.m.later else None, self.m.later_in(c)
        if others is not None:  # the untagged CHOICE that has a tag of none of them (X.680 52.7)
            i, m = next(e for e in enumerate(c.members) if e[1].name == others.name)
            code = self._dec_tlv(m, f"v->u.{m.field}", "x", matched=True)
            last = f"  v->tag = {i}u; /* what a later version added there */\n{code}"
        elif later is not None:
            last = (
                f"  v->tag = {later}u; /* what a later version added */\n"
                "  v->u.later_.key = (uint64_t)x.cls << 62 | x.number;\n  v->u.later_.syntax = b->syntax;\n"
                "  st = P_ber_open_type(b, &x, a, &v->u.later_.o);\n"
            )
        out = ["  const bcir_asn1_tlv x = *t;\n"]
        for i, m in enumerate(c.members):
            lv = f"v->u.{m.field}" if m.kind.kind != "null" else ""
            out.append(
                f"  if ({self._match(m, 'x')}) {{\n    v->tag = {i}u;\n"
                + _indent(self._dec_tlv(m, lv, "x", matched=True))
                + "    return P_OK;\n  }\n"
            )
        return "".join(out) + last


__all__ = ["DER", "DER_IO", "DerEmitter", "wire_tags"]
