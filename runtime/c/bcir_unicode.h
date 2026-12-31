/* UC-1..8b. A generation is immutable. All buffers are borrowed, aligned,
 * non-overlapping and live through the last use of the view. No allocation.
 * The caller supplies the trusted digest from the selected registry entry. */
#ifndef BCIR_UNICODE_H
#define BCIR_UNICODE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_UC_LIMIT 0x110000u
#define BCIR_UC_WIDTH 25u
#define BCIR_UC_HEADER 50u
#define BCIR_UC_MAGIC 0x31435542u
#define BCIR_UC_MAX_WORDS 16777216u

enum bcir_uc_result { BCIR_UC_OK, BCIR_UC_INVALID, BCIR_UC_SPACE, BCIR_UC_STALE, BCIR_UC_MISSING };
enum bcir_uc_op {
  BCIR_UC_NFC,
  BCIR_UC_NFD,
  BCIR_UC_NFKC,
  BCIR_UC_NFKD,
  BCIR_UC_FOLD,
  BCIR_UC_NFKC_CF,
  BCIR_UC_NFC_LF,
  BCIR_UC_CLEAN,
  BCIR_UC_LEXICAL,
  BCIR_UC_KEY,
  BCIR_UC_SHIFTED,
  BCIR_UC_INTERNAL,
  BCIR_UC_SKELETON,
  BCIR_UC_IDENTIFIER,
  BCIR_UC_PUNY_ENCODE,
  BCIR_UC_PUNY_DECODE,
  BCIR_UC_TO_UNICODE,
  BCIR_UC_TO_ASCII,
  BCIR_UC_UTF8,
  BCIR_UC_QUICK
};
enum bcir_uc_flag {
  BCIR_UC_STD3 = 1,
  BCIR_UC_HYPHENS = 2,
  BCIR_UC_BIDI = 4,
  BCIR_UC_JOINERS = 8,
  BCIR_UC_DNS = 16,
  BCIR_UC_FORCE_FULL = 32
};

typedef struct bcir_uc_view {
  const uint32_t *header, *rows, *pool, *pairs, *pages;
  uint32_t count, shift;
} bcir_uc_view;

/* Word format v1 (little endian). Header: magic, row count, pool words, pair
 * count, page shift, index words, row width, reserved, generation/break/DER
 * SHA-256s, then three six-word script masks (Latin, CJK, recommended).
 * Sorted rows, length-prefixed pool, sorted composition triples, page index. */
int bcir_uc_open(bcir_uc_view *v, const uint32_t *image, size_t words, const uint8_t digest[32]);
/* Immutable offsets into pinned UnicodeData.txt. A First/Last range
 * borrows the First row. The length excludes the line terminator. */
typedef struct bcir_uc_span {
  uint32_t first, last, offset, length;
} bcir_uc_span;
int bcir_uc_source(const bcir_uc_view *v, const uint8_t *data, size_t bytes,
                   const uint8_t digest[32], bcir_uc_span *out, size_t capacity, size_t *count);
/* Row: start, packed properties, NFD/NFKD/fold/NFKC_CF/confusable/IDNA
 * offsets, IDNA/QC/age, decimal zero+1, six augmented script limbs, DUCET offset,
 * block+1, script, two property limbs, identifier types, case offset, scx
 * offset, confusable representative+1 (zero means identity). */
const uint32_t *bcir_uc_lookup(const bcir_uc_view *v, uint32_t point);

/* Scratch is four arrays of capacity words each. Output is a separate
 * capacity-word buffer. On failure discard all bytes. Text results are
 * scalar values. CLEAN reports control replacement in *diagnostic. IDNA
 * returns candidates with a failure bit: never use a failed candidate.
 * IDENTIFIER yields level (1..6), mixed numbers, mixed script, admissible.
 * QUICK uses flags 0..3 to select form and returns Y=0, M=1 or N=2. */
int bcir_uc_apply(const bcir_uc_view *v, unsigned op, unsigned flags, const uint8_t *utf8,
                  size_t bytes, uint32_t *scratch, uint32_t *out, size_t capacity, size_t *length,
                  unsigned *diagnostic);

typedef struct bcir_uc_boundary {
  uint64_t scalar, byte;
} bcir_uc_boundary;
typedef struct bcir_uc_unit {
  bcir_uc_boundary pos;
  uint32_t kind, last, pict;
} bcir_uc_unit;
typedef struct bcir_uc_stream {
  const bcir_uc_view *v;
  bcir_uc_unit prior, pending;
  uint64_t scalars, bytes, start;
  uint32_t point, minimum, need, word, closed, before, previous, parity, conjunct, pict, zwj;
} bcir_uc_stream;
/* Start with word=0 (extended graphemes) or 1 (default words). Include a
 * final call even for an empty stream. Any refusal invalidates the stream.
 * At most bytes+3 positions are emitted per call, including delayed breaks. */
int bcir_uc_begin(bcir_uc_stream *s, const bcir_uc_view *v, unsigned word);
int bcir_uc_feed(bcir_uc_stream *s, const uint8_t *input, size_t bytes, unsigned final,
                 bcir_uc_boundary *out, size_t cap, size_t *length);

/* Alias keys are ASCII. p = property, n = formal name, b = block
 * ordinal, a = point, otherwise use the canonical property short name. */
int bcir_uc_alias(const bcir_uc_view *v, const char *scope, size_t scope_len, const char *text,
                  size_t bytes, const uint32_t **out, size_t *length);
/* Canonicalize the published records, accepting BER lengths
 * in nested components only when explicitly requested. The published digest must match. */
int bcir_uc_canonical(const bcir_uc_view *v, const uint8_t *data, size_t bytes, int allow_ber,
                      uint8_t *out, size_t cap, size_t *written);

/* Index the digest-bound, canonical UC-8a publication once. Each descriptor
 * borrows the complete DER record. The caller supplies the pinned row count
 * as capacity (up to 8192 legacy or 65536 sharded). Offsets are absolute
 * across all tables. Return context field contents by tag. */
typedef struct bcir_uc_record {
  uint32_t point, offset, length;
} bcir_uc_record;
int bcir_uc_records(const bcir_uc_view *v, const uint8_t *der, size_t bytes, bcir_uc_record *rows,
                    size_t cap, size_t *count);
int bcir_uc_field(const uint8_t *der, size_t bytes, const bcir_uc_record *rows, size_t count,
                  uint32_t point, unsigned tag, const uint8_t **data, size_t *length);
#ifdef __cplusplus
}
#endif
#endif
