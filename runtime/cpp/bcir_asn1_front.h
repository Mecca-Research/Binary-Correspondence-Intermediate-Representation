/*===- bcir_asn1_front.h - the ASN.1 front end's lexer, parser and printer, behind a C ABI ---------------------===
 *
 * PORT-9 (the native port audit's N7, CXX5), first slice: the front half of the oracle's ASN.1 host compiler,
 * `bcir/frontends/asn1/` -- its lexer (X.680 clause 12), its parser (clauses 13-51, X.681's classes, objects and
 * object sets, X.682's table, contents and user-defined constraints, X.683's parameter lists, and the constructs
 * IF-2 closed) and its printer -- in the hosted C++ library.
 *
 *   - `bcir_asn1_print_module` is the oracle's `print_module(parse_module(text, source))`: one ModuleDefinition read
 *     and printed back, octet for octet the oracle's text. The printed module is the round-trip law's form of the
 *     AST, so equal text is an equal parse, without a second serialization of the tree to hold to the oracle.
 *   - A module the oracle refuses -- `Asn1SyntaxError` -- is BCIR_AF_ERR_SYNTAX, and `out` holds the oracle's
 *     message, `source:line:column: words`, word for word. One boundary is declared: where the words quote a token
 *     or a character outside ASCII, Python's `repr` escapes it or not by the Unicode category its interpreter's
 *     database gives it (so the oracle's own words move with the Python version), and this ABI keeps it as UTF-8:
 *     the words are the oracle's with those escapes undone, and the position is the oracle's either way.
 *
 * Lowering -- the module's types, values, classes and tables as the schema model -- is the next PORT-9 slice.
 *
 * Every call is noexcept and returns a status. It allocates from the caller's `bcir_host_allocator` (NULL is libc),
 * in one arena released before the call returns; what it returns is written into the caller's buffer.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_ASN1_FRONT_H
#define BCIR_ASN1_FRONT_H

#include <stddef.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_AF_MAX_BYTES (16u * 1024u * 1024u) /* a module's octets */
#define BCIR_AF_MAX_DEPTH 160                   /* nested readings -- each type, value, constraint, object,
                                                 * object set, actual parameter list and WITH SYNTAX group read
                                                 * inside another counts one: deeper is
                                                 * BCIR_AF_ERR_DEPTH. A bound of this ABI's own, below the
                                                 * oracle's, which is Python's stack: its shallowest form, nested
                                                 * SEQUENCEs, reads 197 levels on Python 3.11 and 198 on 3.15.
                                                 * Within the bound the two agree; past it this ABI refuses where
                                                 * the oracle may still read, then raises RecursionError. */

typedef enum bcir_af_status {
  BCIR_AF_OK = 0,
  BCIR_AF_ERR_SYNTAX = 1,   /* the oracle's Asn1SyntaxError: `out` holds its message */
  BCIR_AF_ERR_SIZE = 2,     /* past BCIR_AF_MAX_BYTES */
  BCIR_AF_ERR_TEXT = 3,     /* not UTF-8 (the oracle reads a str: its caller decoded it) */
  BCIR_AF_ERR_DEPTH = 4,    /* nesting past BCIR_AF_MAX_DEPTH */
  BCIR_AF_ERR_NOMEM = 5,    /* the allocator refused: nothing written */
  BCIR_AF_ERR_CAPACITY = 6, /* `out` shorter than the text: its length written to *out_len, nothing else */
  BCIR_AF_ERR_ARG = 7       /* a NULL where something is needed */
} bcir_af_status;

/* `print_module(parse_module(text, source))`. `text` is `len` octets of UTF-8; `source` names it in a refusal
 * (NUL-terminated; NULL is "<asn1>"). On OK or ERR_SYNTAX, `out` holds `*out_len` octets (no NUL is counted, one
 * is written when it fits) -- the printed module, or the refusal's words. */
bcir_af_status bcir_asn1_print_module(const char *text, size_t len, const char *source,
                                      const bcir_host_allocator *allocator, char *out, size_t cap,
                                      size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ASN1_FRONT_H */
