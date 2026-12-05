/*===- bcir_asn1_lower.h - the ASN.1 front end's lowering and IF-1's census, behind a C ABI ----------------------===
 *
 * PORT-9 (the native port audit's N7, CXX5), second slice: the back half of the oracle's ASN.1 host compiler,
 * `bcir/frontends/asn1/lower.py` -- a parsed module lowered onto the schema model (`bcir/asn1/schema.py`): its types,
 * tags (X.680 31, with the tag default and 31.2.7's CHOICE rule), automatic tagging, extensibility, constraints
 * resolved and checked (X.680 49-51), COMPONENTS OF, selection types, DEFAULT values, X.681's classes, objects and
 * object sets as associated tables, X.682's table and contents constraints, and X.683's parameterization (including
 * a template of another module instantiated in its own environment) -- in the hosted C++ library.
 *
 *   - `bcir_asn1_census` is the oracle's `corpus.census(modules, order)` (`bcir/frontends/asn1/corpus.py`): each module
 *     compiled against the modules it imports, a group of modules that import one another lowered together
 *     (`lower.sibling_lowerers`), and one row per module -- compiled, with its type count and type-inventory digest
 *     (`corpus.inventory_digest`), or refused, with the stage and the oracle's words. The inventory
 *     (`corpus.type_inventory`) is every type's class, tags, constraint, members, DEFAULT values and tables, so equal
 *     digests are an equal lowering.
 *   - `bcir_asn1_ast_key` is `lower._key(parse_module(text, source))`: the parse tree field for field, the form the
 *     lowering keys its instances and synthetic names by.
 *
 * Two boundaries are declared. A refusal's words, and an inventory's string values, that quote characters outside
 * ASCII are the oracle's with Python's escapes of non-ASCII undone, as `bcir_asn1_front.h` declares: whether `repr`
 * escapes one is the interpreter's Unicode database's call. And a module nested past BCIR_AF_MAX_DEPTH, or whose
 * lowering nests more than BCIR_AL_MAX_LOWER_DEPTH types or values within one another (a chain of named types, each
 * the next's component), fails the call with BCIR_AF_ERR_DEPTH, where the oracle's census writes a crash row whose
 * words are its interpreter's (Python's stack ends such a chain at 197 on 3.11 and 3.15).
 *
 * Every call is noexcept and returns a status. It allocates from the caller's `bcir_host_allocator` (NULL is libc),
 * in one arena released before the call returns; what it returns is written into the caller's buffer.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_ASN1_LOWER_H
#define BCIR_ASN1_LOWER_H

#include <stddef.h>

#include "bcir_asn1_front.h"
#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_AL_MAX_MODULES 4096u    /* modules in one census */
#define BCIR_AL_MAX_LOWER_DEPTH 640u /* types and values lowered within one another */

/* One module of a census: the manifest's source id ("rfc5912"), the module reference ("PKIX-CommonTypes-2009") and
 * its text (UTF-8). Its key is `source/name`. */
typedef struct bcir_asn1_module {
  const char *source;
  size_t source_len;
  const char *name;
  size_t name_len;
  const char *text;
  size_t text_len;
} bcir_asn1_module;

#define BCIR_AL_INVENTORY 1u /* write each compiled module's type inventory under its row */

/* `census(modules, order)`: `order` is the manifest's source ids, one per line (an import of a name no module of
 * the importer's own source carries resolves to the latest of these sources that has one); an empty `order` is the
 * sources sorted. `out` holds `*out_len` octets of UTF-8 lines, one per module in input order:
 *
 *   M <key as json.dumps writes it> <the row as json.dumps writes it>
 *
 * and, with BCIR_AL_INVENTORY, under a compiled row each of its `type_inventory` lines as `I <line>`. ERR_TEXT names
 * a module that is not UTF-8; ERR_SIZE a module past BCIR_AF_MAX_BYTES or more than BCIR_AL_MAX_MODULES of them. */
bcir_af_status bcir_asn1_census(const bcir_asn1_module *modules, size_t count, const char *order, size_t order_len,
                                unsigned flags, const bcir_host_allocator *allocator, char *out, size_t cap,
                                size_t *out_len);

/* `_key(parse_module(text, source))`, or ERR_SYNTAX with the refusal's words, as `bcir_asn1_print_module` gives
 * them. */
bcir_af_status bcir_asn1_ast_key(const char *text, size_t len, const char *source,
                                 const bcir_host_allocator *allocator, char *out, size_t cap, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ASN1_LOWER_H */
