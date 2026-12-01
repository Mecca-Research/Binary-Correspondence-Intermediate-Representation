/*===- bcir_static_memory.h - static tensor-address layouts and their bound (G5, G26), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's layout half of `kbcir.static_memory`, at
 * parity with the oracle's `bcir/kbcir/static_memory.py`. A bank's resources are items -- a size, a power-of-two
 * alignment and a half-open liveness interval of ticks -- and a layout gives each a byte offset so that no two items
 * live at one tick overlap in address:
 *
 *   - `bcir_sm_lower_bound` is `layout_lower_bound`: the alignment-aware concurrent-live bound (G26), the largest over
 *     every tick and every live alignment A of the sizes of the live items aligned to at least A, rounded up to A, less
 *     their largest rounding slack -- a function of the items alone, which every layout states too;
 *   - `bcir_sm_first_fit` is `first_fit_layout`: items in (first tick, rid) order, each at the lowest aligned free span,
 *     its storage released when it dies (the predictable fast path);
 *   - `bcir_sm_best_fit` is `best_fit_layout` under one of the portfolio's three fixed orders, and
 *     `bcir_sm_incumbent` is `incumbent_layout`, first-fit replaced only by a strictly smaller best fit;
 *   - `bcir_sm_exact` is `exact_layout`: the complete branch and bound over aligned offsets below the incumbent's
 *     extent, budgeted in candidate placements expanded, stopped the moment the bound is met, and resumable from the
 *     search state it returns, which continued with a fresh budget gives what the uninterrupted run gives.
 *
 * Every call is noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and
 * nothing outlives the call. An item is what the oracle's planner makes (`StaticAllocation`'s laws): a size of at least
 * 0, an alignment a positive power of two, ticks with first < last (an interval that is not empty), and a rid given
 * once. A negative size is refused where the oracle's address arithmetic refuses it (BCIR_SM_ERR_RANGE), and by the
 * bound, which computes no address, as malformed. Offsets and extents are
 * the oracle's signed 64-bit range: an address past 2^63 - 1 is refused (BCIR_SM_ERR_RANGE), as the oracle refuses it,
 * and so is a bound past it, which the oracle's unbounded sum would return.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_STATIC_MEMORY_H
#define BCIR_STATIC_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_sm_status {
  BCIR_SM_OK = 0,
  BCIR_SM_ERR_INVALID = 1,   /* a NULL array with a nonzero count, a NULL result; a negative size (the bound's), an
                              * alignment that is not a positive power of two, an interval not first < last, a rid
                              * twice; a budget of 0; a portfolio order outside 0..2; a state from other items, or one
                              * that is not a search state of these items */
  BCIR_SM_ERR_RANGE = 2,     /* an address, an extent or a bound past 2^63 - 1; a layout's negative size */
  BCIR_SM_ERR_NOMEM = 3,     /* the allocator refused: nothing written */
  BCIR_SM_ERR_CAPACITY = 4   /* a buffer shorter than its entries: its count written, nothing else */
} bcir_sm_status;

/* The oracle's STOP_REASONS, in its order. */
typedef enum bcir_sm_stop { BCIR_SM_FIRST_FIT = 0, BCIR_SM_OPTIMAL = 1, BCIR_SM_BUDGET = 2 } bcir_sm_stop;

/* The oracle's DEFAULT_EXACT_BUDGET, in candidate placements. */
#define BCIR_SM_DEFAULT_BUDGET 200000

/* One resource to lay out. */
typedef struct bcir_sm_item { int64_t rid, size, alignment, first_tick, last_tick; } bcir_sm_item;

/* A resource's offset. */
typedef struct bcir_sm_offset { int64_t rid, offset; } bcir_sm_offset;

/* A layout: every item's offset in rid order into a buffer of `cap_offsets` (`n_offsets` written, on
 * BCIR_SM_ERR_CAPACITY too), the extent, the bound, why the solver stopped and the candidate placements it spent. */
typedef struct bcir_sm_layout {
  bcir_sm_offset *offsets; size_t cap_offsets, n_offsets;
  int64_t extent, lower_bound;
  int stop;               /* a bcir_sm_stop */
  uint64_t expansions;
} bcir_sm_layout;

/* A search frame: the item it places (in the search's order, (first tick, size descending, rid)), its next candidate
 * offset, and the extent before it. */
typedef struct bcir_sm_frame { int64_t index, offset, extent; } bcir_sm_frame;

/* `LayoutSearchState`, less its `inputs` digest: a state is checked against the items it is resumed over by value
 * (the search's sorted items, every field), which is what the digest stands for. `placed` holds one offset per item, in
 * the search's order; the frames are the open stack, bottom first. On output the caller sizes the buffers (n items
 * each for `best` and `placed`, n + 1 frames suffice); on input the counts are the state's. */
typedef struct bcir_sm_state {
  int closed;
  int64_t best_extent, lower_bound;
  uint64_t expansions;
  bcir_sm_offset *best; size_t cap_best, n_best;       /* the incumbent's offsets, in rid order */
  int64_t *placed; size_t cap_placed, n_placed;
  bcir_sm_frame *frames; size_t cap_frames, n_frames;
  bcir_sm_item *items; size_t cap_items, n_items;      /* the search's items, in its order */
} bcir_sm_state;

bcir_sm_status bcir_sm_lower_bound(const bcir_sm_item *items, size_t n, const bcir_host_allocator *allocator,
                                   int64_t *bound);
bcir_sm_status bcir_sm_first_fit(const bcir_sm_item *items, size_t n, const bcir_host_allocator *allocator,
                                 bcir_sm_layout *layout);
/* `order`: 0 (first tick, then latest end), 1 (first tick, then largest), 2 (largest first). */
bcir_sm_status bcir_sm_best_fit(const bcir_sm_item *items, size_t n, int order, const bcir_host_allocator *allocator,
                                bcir_sm_layout *layout);
bcir_sm_status bcir_sm_incumbent(const bcir_sm_item *items, size_t n, const bcir_host_allocator *allocator,
                                 bcir_sm_layout *layout);
/* `exact_layout(items, budget, resume)`. With no items the layout is empty and optimal, whatever the budget, and no
 * state is written (`state->n_items` 0). `resume` NULL starts the search; `state` NULL returns none. */
bcir_sm_status bcir_sm_exact(const bcir_sm_item *items, size_t n, uint64_t budget, const bcir_sm_state *resume,
                             const bcir_host_allocator *allocator, bcir_sm_layout *layout, bcir_sm_state *state);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_STATIC_MEMORY_H */
