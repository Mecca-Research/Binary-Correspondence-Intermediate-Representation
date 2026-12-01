/*===- bcir_scope.h - ExecutionScopeV1, the identity a certificate is about (G0), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.scope`, at parity with the
 * oracle's `bcir/kbcir/scope.py`. A certificate says "optimal", "bounded" or "measured best"; the scope says over what:
 *
 *     S = digest(P, H, W, Theta, A, B, O, M, U, G)
 *
 *   - `bcir_sc_canonical` writes a scope's canonical JSON, the octets `ExecutionScope.to_canonical_json` writes, and
 *     `bcir_sc_digest` is `S`, SHA-256 over them (the runtime's one `bcir_sha256`, never a copy of it);
 *   - `bcir_sc_component_digest` is one component's domain-separated digest and `bcir_sc_diff` names the components
 *     two scopes differ in (or the version alone, when the versions differ);
 *   - `bcir_sc_undeclared` names the components nothing was declared for, and `bcir_sc_class` is
 *     `certificate_class_allowed`: the strongest TMSAO class a scope and its evidence support, and why not a stronger
 *     one, in the oracle's words;
 *   - `bcir_sc_gap` is `gap`: the absolute and relative distance from a lower bound to an incumbent, the relative one
 *     the double the oracle's exact division rounds to.
 *
 * A COMPONENT is a value tree in a flat array of nodes: null, false, true, an integer (its decimal numeral, as the
 * oracle writes any integer), a string (UTF-8), a byte string, a list, a mapping (string keys) or a set. The canonical
 * form is the WRITTEN form: a mapping in the order of its keys' code points, a set in the order of its members'
 * written octets, a byte string as `{"__bytes__": hex}` and a set as `{"__set__": [...]}`. A component that is the
 * string `<undeclared>` is undeclared. What the oracle refuses, this refuses, in the order the oracle meets it: a value
 * with no written form, a key that is not a string, text that is not Unicode scalar values, an integer of more than
 * BCIR_SC_MAX_DIGITS digits, a mapping keyed by one of the encoding's tags, a component nesting past
 * BCIR_SC_MAX_DEPTH containers. Two refusals are this ABI's own, for values a Python mapping or set cannot hold: a
 * mapping with one key twice, and a set with two members that write the same octets.
 *
 * Every call is noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and
 * nothing outlives the call. A node is the child of at most one container (the array is a forest, so what a scope
 * writes is linear in what it holds); a cycle is a nesting past the bound.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_SCOPE_H
#define BCIR_SCOPE_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_sc_status {
  BCIR_SC_OK = 0,
  BCIR_SC_ERR_INVALID = 1,    /* the oracle's TypeError, and a malformed call: a node of a kind the scope has no form
                               * for (the oracle's float, or an object with no written form), a mapping key that is not
                               * a string; a node index past the array, a node listed by two containers, a NULL with a
                               * nonzero length, a component outside 0..9, an evidence flag outside its values, an
                               * epsilon that is not positive and finite */
  BCIR_SC_ERR_TEXT = 2,       /* a string, key or version that is not UTF-8 of Unicode scalar values; an integer that
                               * is not a decimal numeral, or has more than BCIR_SC_MAX_DIGITS digits */
  BCIR_SC_ERR_KEY = 3,        /* a mapping keyed by one of the encoding's tags (`__bytes__`, `__set__`), or by one key
                               * twice */
  BCIR_SC_ERR_DUPLICATE = 4,  /* a set with two members that write the same octets */
  BCIR_SC_ERR_DEPTH = 5,      /* a component nesting past BCIR_SC_MAX_DEPTH containers */
  BCIR_SC_ERR_ORDER = 6,      /* bcir_sc_gap: a lower bound above the incumbent */
  BCIR_SC_ERR_NOMEM = 7,      /* the allocator refused: nothing written */
  BCIR_SC_ERR_CAPACITY = 8    /* a buffer shorter than the text: its length written, nothing else */
} bcir_sc_status;

#define BCIR_SC_MAX_DEPTH 64    /* `MAX_DEPTH`: the containers on the path to any value, the component's own included */
#define BCIR_SC_MAX_DIGITS 4300 /* `MAX_DIGITS`: the decimal digits of an integer, its sign apart */
#define BCIR_SC_COMPONENTS 10

/* The components in the oracle's order; bit k of a mask is component k. */
enum { BCIR_SC_P = 0, BCIR_SC_H = 1, BCIR_SC_W = 2, BCIR_SC_THETA = 3, BCIR_SC_A = 4,
       BCIR_SC_B = 5, BCIR_SC_O = 6, BCIR_SC_M = 7, BCIR_SC_U = 8, BCIR_SC_G = 9 };
#define BCIR_SC_DIFF_VERSION (1u << 10) /* bcir_sc_diff: the versions differ, and nothing else is compared */

/* Node kinds. Any other kind is a value with no written form (BCIR_SC_ERR_INVALID where the walk meets it). */
enum { BCIR_SC_NULL = 0, BCIR_SC_FALSE = 1, BCIR_SC_TRUE = 2, BCIR_SC_INTEGER = 3, BCIR_SC_STRING = 4,
       BCIR_SC_BYTES = 5, BCIR_SC_LIST = 6, BCIR_SC_MAP = 7, BCIR_SC_SET = 8 };

/* One value. INTEGER, STRING and BYTES carry `text` (`length` octets; NULL only when `length` is 0). LIST and SET
 * hold the `count` nodes from `first`, in order; MAP holds `count` pairs, the 2 * `count` nodes from `first`, each a
 * key (a STRING) and then its value. Other kinds ignore `first` and `count`. */
typedef struct bcir_sc_node {
  int32_t kind;
  const char *text;
  size_t length;
  size_t first;
  size_t count;
} bcir_sc_node;

/* A scope: its version's text and the ten components, each the index of its root node. Roots may share a node. */
typedef struct bcir_sc_scope {
  const char *version;      /* SCOPE_VERSION is "ExecutionScopeV1"; NULL only with version_length 0 */
  size_t version_length;
  const bcir_sc_node *nodes;
  size_t node_count;
  size_t component[BCIR_SC_COMPONENTS];
} bcir_sc_scope;

/* What a certificate has, as `certificate_class_allowed` reads it. A flag is 0 for a key absent or falsy and 1 for a
 * truthy one; `search_coverage` is -1 when absent or None (a measured-best claim was not attempted). `stale` is
 * `stale or 0`; `tenancy` NULL is the key absent ("unattested"), and is copied into the reason as given. */
typedef struct bcir_sc_evidence {
  int32_t incumbent;
  int32_t lower_bound;
  int32_t proof;
  int32_t candidate_census;
  int32_t census_complete;
  int32_t prediction_interval;
  int32_t search_coverage;
  int64_t stale;
  const char *tenancy;
  size_t tenancy_length;
} bcir_sc_evidence;

typedef struct bcir_sc_gap_result {
  uint64_t absolute; /* incumbent - lower_bound, exact */
  double relative;   /* absolute / max(|incumbent|, epsilon), as the oracle divides */
} bcir_sc_gap_result;

/* The canonical JSON (ASCII). `*length` is its length on OK and on CAPACITY. */
bcir_sc_status bcir_sc_canonical(const bcir_sc_scope *scope, const bcir_host_allocator *allocator, char *out,
                                 size_t capacity, size_t *length);

/* S: SHA-256 over the canonical JSON. */
bcir_sc_status bcir_sc_digest(const bcir_sc_scope *scope, const bcir_host_allocator *allocator, uint8_t digest[32]);

/* One component's digest: SHA-256 over {"component": name, "value": ..., "version": ...}. */
bcir_sc_status bcir_sc_component_digest(const bcir_sc_scope *scope, int component,
                                        const bcir_host_allocator *allocator, uint8_t digest[32]);

/* The components whose digests differ (bit k for component k), or BCIR_SC_DIFF_VERSION alone. */
bcir_sc_status bcir_sc_diff(const bcir_sc_scope *a, const bcir_sc_scope *b, const bcir_host_allocator *allocator,
                            uint32_t *differ);

/* The components that are the string `<undeclared>` (bit k for component k). Reads the roots alone. */
bcir_sc_status bcir_sc_undeclared(const bcir_sc_scope *scope, uint32_t *mask);

/* The strongest class (1 to 4, for TMSAO-1 to TMSAO-4) and its reason, the oracle's text (`*length` on OK and on
 * CAPACITY). Reads the roots alone, as the oracle reads `undeclared()`. */
bcir_sc_status bcir_sc_class(const bcir_sc_scope *scope, const bcir_sc_evidence *evidence, int32_t *klass,
                             char *reason, size_t capacity, size_t *length);

/* The gap of an incumbent over a lower bound, `epsilon` the floor of the divisor (the oracle's default is 1e-9). */
bcir_sc_status bcir_sc_gap(int64_t incumbent, int64_t lower_bound, double epsilon, bcir_sc_gap_result *out);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_SCOPE_H */
