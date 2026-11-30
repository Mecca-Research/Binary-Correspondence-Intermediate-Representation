/*===- bcir_dispatch.h - the dispatch law and the value of optimization (G12, G27), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `gem.dispatch`, at parity with the
 * oracle's `bcir/gem/dispatch.py`. The choice of solver is a function of the request -- the region kind, the instance
 * size, the certificate class asked for and the work budget granted -- so two callers with equal requests get the
 * same rail and solver, and a certificate's reader can rerun exactly what was run:
 *
 *   - `bcir_dp_dispatch` is `dispatch`: the table over the request, the rail, the solver and its work unit, the class
 *     the rail can grant at best on this instance, and the reason, in the oracle's words;
 *   - `bcir_dp_priced_budget` is `priced_budget` and `bcir_dp_dispatch_by_value` is `dispatch_by_value` (G27): a
 *     proof-rail search granted at most `executions x gap / price` work units, none at a closed gap;
 *   - `bcir_dp_priced_out` is `_priced_out`, the stop reason and class of a fast-rail answer under the value law;
 *   - `bcir_dp_ranked` is `ranked`'s law: a ranker's order held to a permutation of the census, the members it
 *     removed and added named as the oracle names them.
 *
 * Every call is noexcept and returns a status; only `bcir_dp_ranked` allocates, through the caller's
 * `bcir_host_allocator`, and nothing outlives the call. Integers are 64 bits where the oracle's are unbounded: a
 * request's size, budget and evidence, an incumbent and its bound are `int64_t`; the arithmetic that can pass 64 bits
 * -- the gap, `executions x gap`, `executions x gap / price` -- is exact, so no answer is rounded or wrapped.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_DISPATCH_H
#define BCIR_DISPATCH_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_dp_status {
  BCIR_DP_OK = 0,
  BCIR_DP_ERR_INVALID = 1,   /* a NULL request, value or result; a kind or class outside the tables; a negative size,
                              * budget or evidence count; an empty workload digest; a negative execution count or a
                              * price that is not a positive rational -- the oracle's ValueError on a request or a
                              * value */
  BCIR_DP_ERR_UNSOUND = 2,   /* a lower bound above its incumbent (`priced_budget`'s ValueError) */
  BCIR_DP_ERR_CENSUS = 3,    /* `CensusError`: the ranker removed, added or duplicated a member */
  BCIR_DP_ERR_NOMEM = 4,     /* the allocator refused: nothing written */
  BCIR_DP_ERR_CAPACITY = 5   /* a buffer shorter than its contents: its length written, nothing else */
} bcir_dp_status;

/* The oracle's REGION_KINDS, in its order. */
typedef enum bcir_dp_kind {
  BCIR_DP_PATH = 0, BCIR_DP_SCHEDULE = 1, BCIR_DP_MEMORY = 2, BCIR_DP_SELECTION = 3, BCIR_DP_JOINT = 4
} bcir_dp_kind;

/* The oracle's RAILS, in its order. */
typedef enum bcir_dp_rail { BCIR_DP_FAST = 0, BCIR_DP_PROOF = 1, BCIR_DP_MEASURED = 2 } bcir_dp_rail;

/* The oracle's STOP_REASONS, in its order. */
typedef enum bcir_dp_stop {
  BCIR_DP_STOP_OPTIMAL = 0, BCIR_DP_STOP_BUDGET = 1, BCIR_DP_STOP_HEURISTIC = 2, BCIR_DP_STOP_MEASURED = 3,
  BCIR_DP_STOP_VALUE = 4
} bcir_dp_stop;

/* `DispatchRequest`'s default budget, in work units. */
#define BCIR_DP_DEFAULT_BUDGET 200000

/* What a caller asks for. A certificate class is its TMSAO number, 1 to 4 (the oracle's default asks for 2). */
typedef struct bcir_dp_request {
  int kind;              /* a bcir_dp_kind */
  int64_t size;          /* the instance size: claims, items or claims; non-negative */
  int requested;         /* the class asked for: 1..4 */
  int64_t budget;        /* work units; non-negative */
  const char *workload;  /* the declared workload's digest (non-empty), or NULL when none was declared */
  int64_t evidence;      /* how many measured plans the corpus holds for the scope; non-negative */
} bcir_dp_request;

/* What deeper optimization is worth: the plan's expected executions and the price of a work unit, `price_num /
 * price_den` cost units, a positive rational (both parts at least 1; reduced before it is read or printed). */
typedef struct bcir_dp_value { int64_t executions, price_num, price_den; } bcir_dp_value;

/* The law's answer. `solver` and `units` are the table's own strings. The reason is written NUL-terminated into
 * `reason`, a buffer of `cap_reason` bytes; `n_reason` is its length without the NUL, written on BCIR_DP_ERR_CAPACITY
 * too (BCIR_DP_REASON_MAX bytes always suffice). */
#define BCIR_DP_REASON_MAX 512
typedef struct bcir_dp_decision {
  int kind;
  int64_t size;
  int requested;
  int64_t budget;
  int rail;               /* a bcir_dp_rail */
  const char *solver, *units;
  int expected;           /* the class the rail can grant at best: 1..4 */
  char *reason; size_t cap_reason, n_reason;
} bcir_dp_decision;

/* `dispatch`. */
bcir_dp_status bcir_dp_dispatch(const bcir_dp_request *request, bcir_dp_decision *decision);

/* `priced_budget`: 0 at a closed gap, else the smaller of `requested` and the whole work units the gap repays. */
bcir_dp_status bcir_dp_priced_budget(int64_t requested, int64_t incumbent, int64_t lower_bound,
                                     const bcir_dp_value *value, int64_t *budget);

/* `dispatch_by_value`: the table decides the rail; a proof-rail request is granted only the work its gap repays. A
 * request the table does not send to the proof rail is its answer unchanged, whatever the incumbent and bound. */
bcir_dp_status bcir_dp_dispatch_by_value(const bcir_dp_request *request, int64_t incumbent, int64_t lower_bound,
                                         const bcir_dp_value *value, bcir_dp_decision *decision);

/* `_priced_out`: a fast-rail decision's stop reason and granted class (optimal and 1, value and 2, else heuristic
 * and 4). */
bcir_dp_status bcir_dp_priced_out(const bcir_dp_decision *decision, int *stop, int *granted);

/* A census member: its bytes. Two members are one when their bytes are. */
typedef struct bcir_dp_member { const char *bytes; size_t size; } bcir_dp_member;

/* `ranked`'s law over a census of `n` members and a ranker's order of `m`: OK when the order is a permutation of the
 * census (a NULL order, with `m` 0, is no ranker: the census in its own order; a ranker's empty order is a non-NULL
 * pointer with `m` 0); otherwise BCIR_DP_ERR_CENSUS, with the census
 * indices of the members the order lacks, in census order, written to `removed` (`n_removed` of them, a buffer of
 * `cap_removed`), and the order's indices of the members the census lacks, in order, to `added`. On a census error
 * whose lists overflow their buffers, BCIR_DP_ERR_CAPACITY with both counts written. */
typedef struct bcir_dp_census_error {
  size_t *removed; size_t cap_removed, n_removed;
  size_t *added; size_t cap_added, n_added;
} bcir_dp_census_error;
bcir_dp_status bcir_dp_ranked(const bcir_dp_member *census, size_t n, const bcir_dp_member *order, size_t m,
                              const bcir_host_allocator *allocator, bcir_dp_census_error *error);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_DISPATCH_H */
