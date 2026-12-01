/*===- bcir_io_bounds.h - the red-blue pebble I/O bound and the hierarchical roofline (G25), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.io_bounds`, at parity with the
 * oracle's `bcir/kbcir/io_bounds.py` -- the data-movement member of the lower-bound stack. An order is steps, each the
 * resources it reads and writes; a fast memory of `capacity` bytes runs a step only with its whole working set
 * resident, every resource starting in an unbounded slow memory. Q is the bytes loaded plus the bytes stored, over the
 * best eviction policy:
 *
 *   - `bcir_io_pebble_bound` is `pebble_bound`: the compulsory loads, the compulsory stores, and the largest capacity
 *     excess at any one step, with the step it is at;
 *   - `bcir_io_optimal` is `optimal_io`: the exact minimum Q by dynamic programming over the resident and dirty sets,
 *     the reference the bound is held to, refused past BCIR_IO_OPTIMAL_LIMIT resources (BCIR_IO_ERR_LIMIT);
 *   - `bcir_io_roofline` is `roofline_bound`: the largest of the compute's time and each boundary's traffic time over a
 *     hierarchy of exclusive levels, fastest first, as exact rationals.
 *
 * Every call is noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and
 * nothing outlives the call. A step lists a resource any number of times, as the oracle's sets read it once. The oracle
 * refuses with one exception what this refuses with a status, in the oracle's order: the capacity, then every size,
 * then each step's resources and working set in turn, then the live-out set. Integers are 64 bits where the oracle's
 * are unbounded, so a hierarchy whose sizes sum to 2^61 or more, or a rational part past 2^62 in magnitude, is refused
 * (BCIR_IO_ERR_RANGE), never wrapped; so is an optimum past 2^63.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_IO_BOUNDS_H
#define BCIR_IO_BOUNDS_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The resources `bcir_io_optimal` enumerates subsets of: the oracle's OPTIMAL_IO_LIMIT. */
#define BCIR_IO_OPTIMAL_LIMIT 10

typedef enum bcir_io_status {
  BCIR_IO_OK = 0,
  BCIR_IO_ERR_INVALID = 1,     /* a NULL order or result; a NULL array with a nonzero count; a negative capacity; a size
                                * below 1 or a resource sized twice; a step or the live-out set naming a resource with
                                * no size; a zero peak or bandwidth (the oracle divides by it); a rational's zero
                                * denominator */
  BCIR_IO_ERR_CANNOT_RUN = 2,  /* a step whose working set is over the capacity: it cannot run, and is never priced */
  BCIR_IO_ERR_LIMIT = 3,       /* `bcir_io_optimal` over more than BCIR_IO_OPTIMAL_LIMIT resources */
  BCIR_IO_ERR_NOMEM = 4,       /* the allocator refused: nothing written */
  BCIR_IO_ERR_RANGE = 5        /* past 64 bits, as the header says */
} bcir_io_status;

/* One step: the resources it reads and the resources it writes. */
typedef struct bcir_io_step {
  const int64_t *reads; size_t n_reads;
  const int64_t *writes; size_t n_writes;
} bcir_io_step;

/* A resource and its size in bytes. */
typedef struct bcir_io_size { int64_t rid; int64_t size; } bcir_io_size;

/* An order: its steps, the size of every resource they name, and the live-out resources (each stored if the order
 * writes it, and never reloaded for the end). */
typedef struct bcir_io_order {
  const bcir_io_step *steps; size_t n_steps;
  const bcir_io_size *sizes; size_t n_sizes;
  const int64_t *live_out; size_t n_live_out;
} bcir_io_order;

/* The pebble bound, its parts named: `at_step` the step after which the capacity excess is largest (the first such),
 * -1 when there is none; `total` the three parts' sum, a lower bound on Q. */
typedef struct bcir_io_bound {
  int64_t compulsory_loads, compulsory_stores, capacity_excess;
  int64_t at_step;
  int64_t total;
} bcir_io_bound;

/* An exact rational: on output reduced, `den` positive. */
typedef struct bcir_io_ratio { int64_t num, den; } bcir_io_ratio;

/* A level of the hierarchy: its capacity in bytes (exclusive of the faster levels') and the bandwidth, in bytes per
 * tick, of the boundary below it. */
typedef struct bcir_io_level { int64_t capacity; bcir_io_ratio bandwidth; } bcir_io_level;

/* `pebble_bound(steps, sizes, capacity, live_out)`. */
bcir_io_status bcir_io_pebble_bound(const bcir_io_order *order, int64_t capacity,
                                    const bcir_host_allocator *allocator, bcir_io_bound *bound);

/* `optimal_io(steps, sizes, capacity, live_out)`: the minimum Q into `*q`. */
bcir_io_status bcir_io_optimal(const bcir_io_order *order, int64_t capacity, const bcir_host_allocator *allocator,
                               int64_t *q);

/* `roofline_bound(steps, sizes, work, peak, levels, live_out)`: `work` units at `peak` units per tick over `n_levels`
 * levels, fastest first. Writes the bound into `*bound` and the terms into `terms`, which holds n_levels + 1: the
 * compute's first, then each level's in order. With no level the order is not read, as the oracle's is not. */
bcir_io_status bcir_io_roofline(const bcir_io_order *order, int64_t work, bcir_io_ratio peak,
                                const bcir_io_level *levels, size_t n_levels, const bcir_host_allocator *allocator,
                                bcir_io_ratio *bound, bcir_io_ratio *terms);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_IO_BOUNDS_H */
