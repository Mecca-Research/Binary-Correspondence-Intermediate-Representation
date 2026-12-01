/*===- bcir_expectation.h - expected cost from branch probabilities (G22), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.expectation`, at parity with the
 * oracle's `bcir/kbcir/expectation.py`. A program with branch probabilities is a Markov chain: a control-flow graph
 * whose every edge carries the probability it is taken and the cost of taking it. Its expected cost is an
 * absorbing-chain expectation, solved exactly:
 *
 *   - `bcir_ex_expected` is `MarkovProgram` and `expected_cost` with `expected_visits`: the program's laws checked in
 *     the oracle's order (each edge's probability in [0, 1] and cost non-negative, the exit absorbing, in edge order;
 *     then every reachable state but the exit leaving with total probability exactly 1), the states that cannot reach
 *     the exit named (`NonTerminating`), then (I - Q^T) v = e_entry by Gauss-Jordan elimination in the oracle's pivot
 *     order, and the mean the visits give;
 *   - `bcir_ex_loop_trips` is `loop_trips`: a do-while loop's expected trip count, bounded or not.
 *
 * States are named by strings, in the order the oracle sorts them (by code point, so by UTF-8 byte). Every call is
 * noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and nothing
 * outlives the call. Rationals are 64 bits where the oracle's are unbounded: a solve, a mean or a trip count whose
 * reduced parts leave 64 bits is refused (BCIR_EX_ERR_RANGE), never wrapped.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_EXPECTATION_H
#define BCIR_EXPECTATION_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_ex_status {
  BCIR_EX_OK = 0,
  BCIR_EX_ERR_INVALID = 1,          /* a NULL program or result; a NULL array with a nonzero count; a NULL name; a zero
                                     * denominator; an edge given twice (the oracle's mapping holds one) */
  BCIR_EX_ERR_PROBABILITY = 2,      /* `ProbabilityError`: a probability outside [0, 1], a negative cost, an edge out of
                                     * the exit, a state leaving with total probability other than 1, a loop of no trip */
  BCIR_EX_ERR_NONTERMINATING = 3,   /* `NonTerminating`: the trapped states are named (none for a loop with no exit) */
  BCIR_EX_ERR_NOMEM = 4,            /* the allocator refused: nothing written */
  BCIR_EX_ERR_RANGE = 5,            /* past 64 bits */
  BCIR_EX_ERR_CAPACITY = 6          /* a list's buffer shorter than its entries: its count written, nothing else */
} bcir_ex_status;

/* An exact rational: on input any nonzero denominator; on output reduced, the denominator positive. */
typedef struct bcir_ex_ratio { int64_t num, den; } bcir_ex_ratio;

/* An edge: taken from `src` to `dst` with probability `p`, at `cost`. */
typedef struct bcir_ex_edge { const char *src, *dst; bcir_ex_ratio p; int64_t cost; } bcir_ex_edge;

typedef struct bcir_ex_program {
  const bcir_ex_edge *edges; size_t n_edges;
  const char *entry, *exit;
} bcir_ex_program;

/* A transient state's expected visits (the entry's own start counts once). The name is the program's own string. */
typedef struct bcir_ex_visit { const char *state; bcir_ex_ratio visits; } bcir_ex_visit;

/* The answer: the expected cost, each transient state's visits in name order into a buffer of `cap_visits`, and on
 * BCIR_EX_ERR_NONTERMINATING the trapped states in name order into a buffer of `cap_trapped` (`n_trapped` written
 * either way). A program's states number at most twice its edges, plus two. */
typedef struct bcir_ex_result {
  bcir_ex_ratio cost;
  bcir_ex_visit *visits; size_t n_visits, cap_visits;
  const char **trapped; size_t n_trapped, cap_trapped;
} bcir_ex_result;

/* `expected_cost(MarkovProgram(edges, entry, exit))` and `expected_visits`. */
bcir_ex_status bcir_ex_expected(const bcir_ex_program *program, const bcir_host_allocator *allocator,
                                bcir_ex_result *result);

/* `loop_trips(p_continue, max_trips)`: `max_trips` 0 for none, else at least 1. */
bcir_ex_status bcir_ex_loop_trips(bcir_ex_ratio p_continue, int64_t max_trips, bcir_ex_ratio *trips);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_EXPECTATION_H */
