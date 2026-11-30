/*===- bcir_objectives.h - the typed objective registry (G6, G22), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.objectives`, at parity with the
 * oracle's `bcir/kbcir/objectives.py`. An objective is a semiring-shaped value with its laws attached: `combine`
 * composes along a path, `select` chooses (or, for a `sum` objective, accumulates) across alternatives, `one` and
 * `zero` are their identities and `better` is the strict order a `select` objective's `select` realizes.
 *
 *   - the registry's seven entries, each under the `checked` or the `saturate` overflow policy: `min_plus`, `max_plus`,
 *     `min_max` and `boolean` over scalars, `lexicographic` over tuples of one arity, `pareto` over frontiers of
 *     non-dominated vectors, and `expectation` -- the one `sum` entry -- over pairs of exact non-negative rationals;
 *   - `bcir_ob_verify` is `verify_objective` over the caller's samples: every law the entry claims, the failures named
 *     as the oracle names them; `bcir_ob_admit` is the registry's own admission, over samples of its own;
 *   - `bcir_ob_dag_best_path` is `dag_best_path`, the one relaxation over a layered DAG for every scalar `select`
 *     objective (under `min_plus` the planner's path to the digit, under `max_plus` the critical path), and
 *     `bcir_ob_dag_path_sum` is `dag_path_sum`, the path sum under `expectation`.
 *
 * A scalar is an i64 or one of the two infinities, which hold the identities outside the range by design. Every call is
 * noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and nothing
 * outlives the call. Rationals are 64 bits where the oracle's are unbounded: one whose reduced parts leave 64 bits is
 * refused (BCIR_OB_ERR_RANGE), never wrapped.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_OBJECTIVES_H
#define BCIR_OBJECTIVES_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_ob_status {
  BCIR_OB_OK = 0,
  BCIR_OB_ERR_INVALID = 1,   /* `ObjectiveError` other than an overflow: an unknown objective or policy, a value
                              * outside its carrier (a non-integral sum of the two infinities, a boolean neither 0 nor
                              * 1), a source or an edge to no node, a relaxation asked of an objective it does not
                              * relax, an operation asked of an objective it is not; a NULL with a nonzero count */
  BCIR_OB_ERR_OVERFLOW = 2,  /* the `checked` policy refused a value outside the signed 64-bit range */
  BCIR_OB_ERR_ORDER = 3,     /* `dag_path_sum`: a reached node with an edge to one not higher (the DAG's order) */
  BCIR_OB_ERR_RANGE = 4,     /* a rational past 64 bits */
  BCIR_OB_ERR_NOMEM = 5,     /* the allocator refused: nothing written */
  BCIR_OB_ERR_CAPACITY = 6   /* a buffer shorter than its entries: its count written, nothing else */
} bcir_ob_status;

typedef enum bcir_ob_kind {
  BCIR_OB_MIN_PLUS = 0, BCIR_OB_MAX_PLUS = 1, BCIR_OB_MIN_MAX = 2, BCIR_OB_BOOLEAN = 3,
  BCIR_OB_LEXICOGRAPHIC = 4, BCIR_OB_PARETO = 5, BCIR_OB_EXPECTATION = 6
} bcir_ob_kind;

typedef enum bcir_ob_policy { BCIR_OB_CHECKED = 0, BCIR_OB_SATURATE = 1 } bcir_ob_policy;

/* The entry points take a kind and a policy as `int`, so a value outside the enumeration is a refusal the facade reads
 * (BCIR_OB_ERR_INVALID), never an enumerator C++ may assume it cannot hold. */

/* A scalar: `infinite` 0 for the integer `value`, +1 for +inf, -1 for -inf. A boolean is the value 0 or 1. */
typedef struct bcir_ob_scalar { int64_t value; int32_t infinite; } bcir_ob_scalar;

/* An exact rational: on input any nonzero denominator; on output reduced, the denominator positive. */
typedef struct bcir_ob_ratio { int64_t num, den; } bcir_ob_ratio;

/* An expectation value: the probability `p` of a set of paths and their probability-weighted cost `r`. */
typedef struct bcir_ob_pair { bcir_ob_ratio p, r; } bcir_ob_pair;

/* The registry's names (`min_plus`, ...): the name's kind, or BCIR_OB_ERR_INVALID for a name the registry lacks. */
bcir_ob_status bcir_ob_lookup(const char *name, bcir_ob_kind *kind);
const char *bcir_ob_name(int kind); /* NULL for no kind */

/* --- the operations of the scalar and tuple objectives (min_plus, max_plus, min_max, boolean, lexicographic) ---------
 * A value is `arity` scalars: one for the scalar objectives, the tuple's for `lexicographic`. */
bcir_ob_status bcir_ob_combine(int kind, int policy, size_t arity, const bcir_ob_scalar *a,
                               const bcir_ob_scalar *b, bcir_ob_scalar *out);
bcir_ob_status bcir_ob_select(int kind, size_t arity, const bcir_ob_scalar *a, const bcir_ob_scalar *b,
                              bcir_ob_scalar *out);
bcir_ob_status bcir_ob_better(int kind, size_t arity, const bcir_ob_scalar *a, const bcir_ob_scalar *b,
                              int *better);

/* --- the Pareto objective: a frontier is `n` points of `arity` integers each, a point's components consecutive ------
 * Every frontier written is the oracle's set in ascending lexicographic order of its points. */
int bcir_ob_dominates(size_t arity, const int64_t *a, const int64_t *b); /* no worse anywhere, strictly better once */
bcir_ob_status bcir_ob_frontier(size_t arity, const int64_t *points, size_t n, const bcir_host_allocator *allocator,
                                int64_t *out, size_t cap, size_t *n_out);
bcir_ob_status bcir_ob_pareto_combine(int policy, size_t arity, const int64_t *a, size_t na,
                                      const int64_t *b, size_t nb, const bcir_host_allocator *allocator, int64_t *out,
                                      size_t cap, size_t *n_out);
bcir_ob_status bcir_ob_pareto_select(size_t arity, const int64_t *a, size_t na, const int64_t *b, size_t nb,
                                     const bcir_host_allocator *allocator, int64_t *out, size_t cap, size_t *n_out);
bcir_ob_status bcir_ob_pareto_better(size_t arity, const int64_t *a, size_t na, const int64_t *b, size_t nb,
                                     const bcir_host_allocator *allocator, int *better);

/* --- the expectation semiring ---------------------------------------------------------------------------------------- */
bcir_ob_status bcir_ob_expect_combine(const bcir_ob_pair *a, const bcir_ob_pair *b, bcir_ob_pair *out);
bcir_ob_status bcir_ob_expect_select(const bcir_ob_pair *a, const bcir_ob_pair *b, bcir_ob_pair *out);

/* --- the laws ---------------------------------------------------------------------------------------------------------
 * The failures `verify_objective` names, one bit each; an entry is admitted where none is set. */
enum {
  BCIR_OB_LAW_NO_SAMPLES = 1u << 0,           /* "no samples" */
  BCIR_OB_LAW_CLOSURE = 1u << 1,              /* "closure: ... left the carrier" */
  BCIR_OB_LAW_RAISED = 1u << 2,               /* "combine/select raised" */
  BCIR_OB_LAW_COMBINE_IDENTITY = 1u << 3,     /* "combine identity fails" */
  BCIR_OB_LAW_SELECT_IDENTITY = 1u << 4,      /* "select identity fails" */
  BCIR_OB_LAW_COMBINE_ASSOCIATIVE = 1u << 5,  /* "combine is not associative" */
  BCIR_OB_LAW_SELECT_ASSOCIATIVE = 1u << 6,   /* "select is not associative" */
  BCIR_OB_LAW_DISTRIBUTIVE = 1u << 7,         /* "combine does not distribute over select" */
  BCIR_OB_LAW_EVALUATION = 1u << 8,           /* "law evaluation raised" */
  BCIR_OB_LAW_SELECT_COMMUTATIVE = 1u << 9,   /* "select is not commutative" */
  BCIR_OB_LAW_COMBINE_COMMUTATIVE = 1u << 10, /* "combine is not commutative" */
  BCIR_OB_LAW_SELECT_IDEMPOTENT = 1u << 11,   /* "select is not idempotent" */
  BCIR_OB_LAW_IRREFLEXIVE = 1u << 12,         /* "better is not irreflexive" */
  BCIR_OB_LAW_ANTISYMMETRIC = 1u << 13,       /* "better is not antisymmetric" */
  BCIR_OB_LAW_REALIZE = 1u << 14,             /* "select does not realize better" */
  BCIR_OB_LAW_TRANSITIVE = 1u << 15,          /* "better is not transitive" */
  BCIR_OB_LAW_ORDER_NEEDED = 1u << 16,        /* "a select objective needs the order its select realizes" */
  BCIR_OB_LAW_SUM_ORDERED = 1u << 17,         /* "a sum objective has no order" */
  BCIR_OB_LAW_IDENTITY_OUTSIDE = 1u << 18,    /* "an identity is outside the carrier" */
  BCIR_OB_LAW_ANNIHILATE = 1u << 19,          /* "zero does not annihilate" */
  BCIR_OB_LAW_SUM_DISTRIBUTIVE = 1u << 20,    /* "a sum objective is a semiring: it must claim distributivity" */
  BCIR_OB_LAW_SUM_IDEMPOTENT = 1u << 21       /* "select is idempotent: an objective that chooses is a select one" */
};

/* Samples of one carrier: `count` of them. Scalar and tuple samples are `count x arity` scalars; frontier samples are
 * `n_points[i]` points of `arity` integers each, the samples' points consecutive; expectation samples are pairs. */
typedef struct bcir_ob_samples {
  size_t count, arity;
  const bcir_ob_scalar *scalars;
  const size_t *n_points; const int64_t *points;
  const bcir_ob_pair *pairs;
} bcir_ob_samples;

/* `verify_objective(entry, samples)`: the failures, as bits. A law whose evaluation the checked policy refuses holds by
 * refusal, as the oracle's does; an identity the policy refuses is the oracle's raise (BCIR_OB_ERR_OVERFLOW). */
bcir_ob_status bcir_ob_verify(int kind, int policy, const bcir_ob_samples *samples,
                              const bcir_host_allocator *allocator, uint32_t *problems);
/* `objective(name, policy)`'s admission: the entry's laws over the registry's own samples; OK with no failure. */
bcir_ob_status bcir_ob_admit(int kind, int policy, const bcir_host_allocator *allocator,
                             uint32_t *problems);

/* --- the relaxations ---------------------------------------------------------------------------------------------------
 * An edge from `u` to `v` with its weight: `arity` scalars from `weights + k x arity` for the k-th edge, or the k-th
 * pair for the path sum. Each node's edges are taken in the order given. */
typedef struct bcir_ob_edge { size_t u, v; } bcir_ob_edge;

/* `dag_best_path`: each node's best value (`n x arity` scalars into `best`) and its predecessor (-1 for none); `arity`
 * is 1 for the scalar objectives. A tuple objective's identities are of its weights' arity: with no edge they are the
 * empty tuple's, every value is the empty tuple and `best` is not written. */
bcir_ob_status bcir_ob_dag_best_path(int kind, int policy, size_t arity, size_t n,
                                     const bcir_ob_edge *edges, const bcir_ob_scalar *weights, size_t n_edges,
                                     size_t source, const bcir_host_allocator *allocator, bcir_ob_scalar *best,
                                     int64_t *pred);
/* `dag_path_sum` under `expectation`: each node's (P[reach it], E[cost ; reach it]) into `value` (`n` pairs). */
bcir_ob_status bcir_ob_dag_path_sum(size_t n, const bcir_ob_edge *edges, const bcir_ob_pair *weights, size_t n_edges,
                                    size_t source, const bcir_host_allocator *allocator, bcir_ob_pair *value);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_OBJECTIVES_H */
