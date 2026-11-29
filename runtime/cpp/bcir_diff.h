/*===- bcir_diff.h - the plan and certificate diff (G12 / S2-C), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `gem.diff`, at parity with the oracle's
 * `bcir/gem/diff.py` -- `plan_diff`'s structured comparison of two plans under one scope: which claims moved streams
 * or times, which candidates were re-selected or re-priced, which resources were laid out elsewhere, which claims
 * only one plan places, and the two makespans and lower bounds. Every call is noexcept and returns a status, every
 * allocation goes through the caller's `bcir_host_allocator`, and nothing outlives the call: the diff is written into
 * buffers the caller sized (`bcir_diff_bounds`), and its strings are the inputs' own.
 *
 * A plan is the oracle's `ExecutionPlan` (each step its claim, stream, start, duration, candidate, width and cost) or
 * its `GemSchedule` (each slot its claim, domain, start and finish; the slot's stream is its domain and its duration
 * `finish - start`), as `plan_diff` reads either: a schedule has no selections or costs, so a re-selection or a
 * re-pricing is one two plans name. A claim placed twice in one plan is placed where its last step puts it, as the
 * oracle's dictionary keeps it; so is a resource laid out twice. Integers are 64 bits where the oracle's are unbounded,
 * so a value past 2^62 in magnitude is refused (BCIR_DIFF_ERR_RANGE): every difference the diff forms then fits.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_DIFF_H
#define BCIR_DIFF_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_diff_status {
  BCIR_DIFF_OK = 0,
  BCIR_DIFF_ERR_INVALID = 1,   /* a NULL plan or result; a NULL array with a nonzero count; an unknown shape; a plan's
                                * step with a NULL candidate; a row with a NULL bank */
  BCIR_DIFF_ERR_NOMEM = 2,     /* the allocator refused: nothing written */
  BCIR_DIFF_ERR_RANGE = 3,     /* a value past 2^62 in magnitude */
  BCIR_DIFF_ERR_CAPACITY = 4   /* a result buffer smaller than `bcir_diff_bounds` gives: nothing written */
} bcir_diff_status;

typedef enum bcir_diff_shape { BCIR_DIFF_PLAN = 0, BCIR_DIFF_SCHEDULE = 1 } bcir_diff_shape;

/* One placement: a plan's step, or a schedule's slot (`stream` its domain, `duration` its finish - start), whose
 * `candidate`, `width` and `cost` are not read. */
typedef struct bcir_diff_step {
  int64_t claim_id;
  int64_t stream, start, duration;
  const char *candidate; int64_t width; int64_t cost;
} bcir_diff_step;

typedef struct bcir_diff_plan {
  int shape;
  const bcir_diff_step *steps; size_t n_steps;
  int64_t makespan;
} bcir_diff_plan;

/* One static-memory allocation: the resource, its bank, its offset and its size in bytes. */
typedef struct bcir_diff_row { int64_t rid; const char *bank; int64_t offset, size; } bcir_diff_row;
typedef struct bcir_diff_memory { const bcir_diff_row *rows; size_t n_rows; } bcir_diff_memory;

typedef struct bcir_diff_move { int64_t claim_id; int64_t before[3], after[3]; } bcir_diff_move;   /* stream, start, duration */
typedef struct bcir_diff_reselection {
  int64_t claim_id;
  const char *before_candidate; int64_t before_width;
  const char *after_candidate; int64_t after_width;
} bcir_diff_reselection;
typedef struct bcir_diff_repricing { int64_t claim_id, before, after; } bcir_diff_repricing;
typedef struct bcir_diff_relayout {
  int64_t rid;
  const char *before_bank; int64_t before_offset, before_size;
  const char *after_bank; int64_t after_offset, after_size;
} bcir_diff_relayout;

/* The structured difference, each list in claim (or resource) order, into buffers of `cap_*` entries the caller sized;
 * the `n_*` the entries written. `makespan` and, with lower bounds, `lower_bound` hold the two plans' (before, after);
 * the regret is `makespan[1] - makespan[0]` and the bound's tightening `lower_bound[1] - lower_bound[0]`. */
typedef struct bcir_diff {
  bcir_diff_move *moved; size_t n_moved, cap_moved;
  bcir_diff_reselection *reselected; size_t n_reselected, cap_reselected;
  bcir_diff_repricing *repriced; size_t n_repriced, cap_repriced;
  bcir_diff_relayout *relaid; size_t n_relaid, cap_relaid;
  int64_t *added; size_t n_added, cap_added;       /* claims only the second plan places */
  int64_t *removed; size_t n_removed, cap_removed; /* claims only the first plan places */
  int64_t makespan[2];
  int has_lower_bound; int64_t lower_bound[2];
} bcir_diff;

/* The capacities that suffice for any diff of these inputs: each list's longest, its plan's steps or rows. */
typedef struct bcir_diff_capacity { size_t moved, reselected, repriced, relaid, added, removed; } bcir_diff_capacity;
void bcir_diff_bounds(const bcir_diff_plan *before, const bcir_diff_plan *after, const bcir_diff_memory *memory,
                      bcir_diff_capacity *capacity);

/* `plan_diff(before, after, memory=..., certificates=...)`: `memory`, NULL or two static-memory plans (either may
 * have no rows), `lower_bounds`, NULL or the two certificates' lower bounds. */
bcir_diff_status bcir_diff_plans(const bcir_diff_plan *before, const bcir_diff_plan *after,
                                 const bcir_diff_memory *memory, const int64_t *lower_bounds,
                                 const bcir_host_allocator *allocator, bcir_diff *result);

/* Whether the diff names no change: no move, re-selection, re-pricing, re-layout, addition or removal (the makespans
 * and bounds aside, as the oracle's `empty`). */
int bcir_diff_empty(const bcir_diff *diff);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_DIFF_H */
