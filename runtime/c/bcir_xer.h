/*===- bcir_xer.h - freestanding X.693 XER lexical primitives ---------------===
 *
 * The C twin of the lexical layer of bcir/asn1/xer.py (Rec. ITU-T X.693 (02/2021)): the tags
 * of a document, and the characters of an `xmlcstring` (X.680 12.15).
 *
 * WHAT IS DECIDED HERE, as the Python rail decides it and before any type is asked:
 *   - whether a tag begins at an octet, of which kind, and where its name and itself end. A
 *     name is one that an element of XER can have (X.680 12.2, 12.3, 14.2 and Table 4), and
 *     white-space is where 8.1.4 lets it be: before the tag's end, and not after its "<";
 *   - why there is none, where XML has something there that X.693 has not. A comment, a
 *     processing instruction, a CDATA section and a document type declaration are in no
 *     BASIC-XER document (8.1.2), and an attribute and a qualified name come with
 *     instructions of EXTENDED-XER (clauses 20 and 29). A general XML parser takes all of
 *     them, and gives back a value that the sender did not mean;
 *   - the characters of a string, each by itself, by its reference or by its element, and
 *     which characters have none of these (X.680 12.15.1, 12.15.4, 12.15.5, 12.15.8);
 *   - what is UTF-8 (8.1.3).
 *
 * WHAT IS LEFT to whoever has the type, and is in Python alone (bcir.asn1.xer): the prolog, that
 * each end tag ends the element that is open and a document has one element (8.1.1), which
 * element is which component's, where white-space is beside a value and where in a string, every
 * value that is no string, and the one text of a value that CXER has (clause 9), but for this:
 * a character of a string has no numeric escape there (9.1.3).
 *
 * FREESTANDING: depends only on <stddef.h> and <stdint.h>. No allocation, no libc, no
 * recursion. Every entry point is a pure function over caller-owned buffers.
 *
 * TRUST BOUNDARY. The contract is total: for ANY (data, len) and ANY offset, every entry
 * point returns a bcir_xer_status and never reads outside [data, data + len) nor writes
 * outside the caller's output buffer. What ends too early, and could be read if more octets
 * followed, is BCIR_XER_TRUNCATED: a tag, a character by its reference or by its element, a
 * UTF-8 sequence. "<!" and "<?" alone are BCIR_XER_EXCLUDED already, whatever follows, and the
 * reason that a cut "<!--" or "<![CDATA[" has is that of a document type declaration.
 *
 * Parity: bcir/tests/test_c_xer.py walks the same documents with this scanner and with the
 * Python rail's `scan_tag` and `_unescaped`, damaged ones among them, and compares every field.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_XER_H
#define BCIR_XER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_xer_status {
  BCIR_XER_OK = 0,
  /* The data ends within a tag, an escape sequence or a UTF-8 sequence. */
  BCIR_XER_TRUNCATED = 1,
  /* Not a well-formed tag, escape sequence or UTF-8 sequence. */
  BCIR_XER_MALFORMED = 2,
  /* Something of XML that X.693 leaves out: bcir_xer_tag.excluded says what, and in a string it
   * is a numeric escape, which 9.1.3 deletes from CXER. */
  BCIR_XER_EXCLUDED = 3,
  /* A character with no `xmlcstring` spelling at all (X.680 12.15.1, 41.10 NOTE). */
  BCIR_XER_UNREPRESENTABLE = 4,
  /* The result does not fit in the caller's output buffer. */
  BCIR_XER_OVERFLOW = 5,
  /* A NULL pointer or a nonsensical argument. */
  BCIR_XER_INVALID = 6
} bcir_xer_status;

/* Which excluded construct was found, when the status is BCIR_XER_EXCLUDED. Each names the
 * clause that excludes it rather than reporting a generic syntax error. */
typedef enum bcir_xer_excluded {
  BCIR_XER_EXCL_NONE = 0,
  BCIR_XER_EXCL_COMMENT = 1,    /* 8.1.2 */
  BCIR_XER_EXCL_PI = 2,         /* 8.1.2; the prolog of 8.2.1 is the caller's to pass over */
  BCIR_XER_EXCL_CDATA = 3,      /* 8.1.2 */
  BCIR_XER_EXCL_DOCTYPE = 4,    /* 8.1.2 */
  BCIR_XER_EXCL_ATTRIBUTE = 5,  /* EXTENDED-XER clause 20 */
  BCIR_XER_EXCL_NAMESPACE = 6   /* EXTENDED-XER clause 29 */
} bcir_xer_excluded;

typedef enum bcir_xer_tag_kind {
  BCIR_XER_TAG_START = 0,   /* <name>  */
  BCIR_XER_TAG_END = 1,     /* </name> */
  BCIR_XER_TAG_EMPTY = 2    /* <name/> */
} bcir_xer_tag_kind;

typedef struct bcir_xer_tag {
  bcir_xer_tag_kind kind;
  size_t name_off;              /* offset of the first name character in the buffer */
  size_t name_len;
  size_t end;                   /* offset just past the closing ">" */
  bcir_xer_excluded excluded;   /* BCIR_XER_EXCL_NONE unless the status is EXCLUDED */
} bcir_xer_tag;

/* X.693 8.1.4: HORIZONTAL TABULATION, LINE FEED, CARRIAGE RETURN and SPACE, and no other. */
int bcir_xer_is_space(int c);

/* Advance past 8.1.4 white-space starting at `pos`; returns the new offset. Never traps. */
size_t bcir_xer_skip_space(const char *data, size_t len, size_t pos);

/* Scan the tag beginning at `pos` (which must address a "<"). On BCIR_XER_OK, `out` bounds
 * the element name and gives the offset just past the tag. On BCIR_XER_EXCLUDED, `out`
 * carries the reason and nothing else is meaningful. */
bcir_xer_status bcir_xer_scan_tag(const char *data, size_t len, size_t pos,
                                  bcir_xer_tag *out);

/* Escape `len` octets of UTF-8 as an `xmlcstring` (X.680 12.15.4 and 12.15.5).
 *
 * `out` may be NULL when `cap` is zero, which measures the result: the required length is
 * still written to `*written` and the status is BCIR_XER_OVERFLOW unless the result is
 * empty. Only `&amp;`/`&lt;`/`&gt;` and the Table 3 empty elements are produced -- never a
 * numeric escape, because X.693 9.1.3 forbids those under CXER. */
bcir_xer_status bcir_xer_escape(const uint8_t *utf8, size_t len, char *out, size_t cap,
                                size_t *written);

/* The inverse: decode an `xmlcstring` back to UTF-8. `allow_numeric` admits X.680 12.15.8's
 * "&#n;" and "&#xn;" forms, which BASIC-XER permits and 9.1.3 deletes from CXER; pass 0 to
 * read canonically. Such a number is of a character that may stand as itself, or of "&", "<" or
 * ">"; its "x" is a small letter, and zeros before it say nothing. Refused as MALFORMED: a ">" by
 * itself (12.15.2), a control character of Table 3 and U+FFFE and U+FFFF by themselves (12.15.1),
 * and an element that is no control character. */
bcir_xer_status bcir_xer_unescape(const char *data, size_t len, int allow_numeric,
                                  uint8_t *out, size_t cap, size_t *written);

/* Decode one UTF-8 scalar at `pos`, rejecting overlong forms, surrogates and anything above
 * U+10FFFF. `*width` receives the octet count consumed. */
bcir_xer_status bcir_xer_utf8_next(const uint8_t *data, size_t len, size_t pos,
                                   uint32_t *code, size_t *width);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_XER_H */
