/*===- bcir_dataflow.h - synchronous dataflow and timed-event regions (G23 / G24), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.dataflow`, at parity with the
 * oracle's `bcir/kbcir/dataflow.py`. A region is a run of actors, each a claim with a stream rate: its ports, each a
 * FIFO resource and its per-phase rates, and the initial tokens it places on what it produces.
 *
 *   - `bcir_df_sdf_model` is `sdf_model`: the channels in resource order, the smallest positive integer repetition
 *     vector that balances them (per connected component, in actor cycles), the firings it implies, one live
 *     iteration's round-robin self-timed schedule, and the FIFO bounds that schedule needs;
 *   - `bcir_df_timed_model` is `timed_model`: for a homogeneous region (every rate 1, one phase), the max-plus
 *     recurrence's cycle time -- the exact maximum cycle mean of A0* A1, by Karp's theorem over the oracle's node
 *     names in the oracle's order -- and one critical cycle, the one the oracle's walk recovers.
 *
 * Every refusal is the oracle's `DataflowError` by name, in its order: `rate` for any malformed port, phase count,
 * FIFO or initial token, then `open-stream`, then `rate` for a FIFO moving no token per cycle, then
 * `inconsistent-rates`, `iteration-budget`, `deadlock`; the timed model's `rate` for a region that is not homogeneous
 * and `zero-token-cycle`. Every call is noexcept and returns a status, every allocation goes through the caller's
 * `bcir_host_allocator`, and nothing outlives the call. Integers are 64 bits where the oracle's are unbounded: a rate
 * or an initial count of 2^40 or more, a latency of 2^30 or more in magnitude, and a balance whose exact ratios pass
 * 2^62 in a part are refused (BCIR_DF_ERR_RANGE), never wrapped; where the ratios fit but the repetition vector does
 * not, the iteration is past the budget, as the oracle says. A timed graph of more than BCIR_DF_TIMED_LIMIT nodes is
 * refused (BCIR_DF_ERR_LIMIT): its matrix is dense.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_DATAFLOW_H
#define BCIR_DATAFLOW_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The firings one symbolic iteration may take: the oracle's ITERATION_BUDGET. */
#define BCIR_DF_ITERATION_BUDGET (1 << 20)
/* The nodes a timed graph may have, its actors and the relays of its channels' tokens past the first. */
#define BCIR_DF_TIMED_LIMIT 512

typedef enum bcir_df_status {
  BCIR_DF_OK = 0,
  BCIR_DF_ERR_INVALID = 1,           /* a NULL region or result; a NULL array with a nonzero count; an actor id twice */
  BCIR_DF_ERR_RATE = 2,              /* `rate` */
  BCIR_DF_ERR_OPEN_STREAM = 3,       /* `open-stream` */
  BCIR_DF_ERR_INCONSISTENT = 4,      /* `inconsistent-rates` */
  BCIR_DF_ERR_DEADLOCK = 5,          /* `deadlock` */
  BCIR_DF_ERR_BUDGET = 6,            /* `iteration-budget` */
  BCIR_DF_ERR_ZERO_TOKEN_CYCLE = 7,  /* `zero-token-cycle` */
  BCIR_DF_ERR_LIMIT = 8,             /* a timed graph past BCIR_DF_TIMED_LIMIT nodes */
  BCIR_DF_ERR_NOMEM = 9,             /* the allocator refused: nothing written */
  BCIR_DF_ERR_RANGE = 10,            /* past 64 bits, as the header says */
  BCIR_DF_ERR_CAPACITY = 11          /* a list's buffer shorter than its entries: its count written, nothing else */
} bcir_df_status;

/* A port: the FIFO resource and its rate in each phase. */
typedef struct bcir_df_port { int64_t rid; const int64_t *rates; size_t n_rates; } bcir_df_port;
/* Initial tokens on a FIFO the actor produces. */
typedef struct bcir_df_initial { int64_t rid; int64_t tokens; } bcir_df_initial;

/* An actor: the claim's id, the resources it reads and writes, its stream rate, and its latency in cycles (the timed
 * model's; the SDF model does not read it). */
typedef struct bcir_df_actor {
  int64_t id;
  const int64_t *reads; size_t n_reads;
  const int64_t *writes; size_t n_writes;
  const bcir_df_port *consume; size_t n_consume;
  const bcir_df_port *produce; size_t n_produce;
  const bcir_df_initial *initial; size_t n_initial;
  int64_t latency;
} bcir_df_actor;

/* A channel and the peak occupancy the schedule gives it. */
typedef struct bcir_df_channel { int64_t rid, producer, consumer, initial, buffer; } bcir_df_channel;

/* The SDF model. `phases`, `repetition` and `firings` hold one entry an actor, in declared order; `channels` (in
 * resource order) and `schedule` (the actors' ids in firing order) are buffers of `cap_*` entries the caller sized: a
 * region's channels are at most its produce ports, its schedule at most BCIR_DF_ITERATION_BUDGET. */
typedef struct bcir_df_sdf {
  int64_t *phases, *repetition, *firings;
  bcir_df_channel *channels; size_t n_channels, cap_channels;
  int64_t *schedule; size_t n_schedule, cap_schedule;
} bcir_df_sdf;

/* A node of the timed graph: an actor (`kind` 0, `id` its id), or the `k`th relay of a channel's tokens (`kind` 1,
 * `id` the channel's resource): the oracle's names `a<id>` and `r<id>.<k>`. */
typedef struct bcir_df_node { int kind; int64_t id, k; } bcir_df_node;

/* The timed model: the cycle time, reduced with a positive denominator, and the critical cycle, its first node
 * repeated at its end, into a buffer of `cap_critical` entries (BCIR_DF_TIMED_LIMIT + 1 suffice). */
typedef struct bcir_df_timed {
  int64_t cycle_num, cycle_den;
  bcir_df_node *critical; size_t n_critical, cap_critical;
} bcir_df_timed;

/* `sdf_model(claims)`. */
bcir_df_status bcir_df_sdf_model(const bcir_df_actor *actors, size_t n_actors, const bcir_host_allocator *allocator,
                                 bcir_df_sdf *model);

/* `timed_model(sdf_model(claims), latencies)`, each actor's latency its own. */
bcir_df_status bcir_df_timed_model(const bcir_df_actor *actors, size_t n_actors, const bcir_host_allocator *allocator,
                                   bcir_df_timed *model);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_DATAFLOW_H */
