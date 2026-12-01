/*===- bcir_regions.h - typed regions over the claim DAG (G6, G23, G24, G30), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.regions`, with the depth-two
 * polyhedral model it reads (`kbcir.polyhedral`), at parity with the oracle. A region is a run of claims with a
 * stronger local model, recognized from the phases and re-verified, never declared by hand:
 *
 *   - `bcir_rg_graph` is `region_graph`: every phase partitioned into maximal affine, dataflow (sdf or timed), nest
 *     and opaque runs, each refusal named as the oracle names it; an affine region carries its claims' access maps
 *     and the dependence distances between them, a dataflow region the model the library's own dataflow solver
 *     builds (`bcir_df_sdf_model`, `bcir_df_timed_model`), a nest region its exact 2-D dependences and the legality
 *     they imply (`nest_model`);
 *   - `bcir_rg_verify` is `verify_region`: a region given by a caller held to the module it claims to describe, every
 *     problem named;
 *   - `bcir_rg_floors` is the cost interface: each claim's floor under the planner's own edge predicate (the
 *     cheapest candidate under the most favourable context the coupling can give it), summed per region
 *     (`region_floor`), per dataflow iteration (`iteration_floor`) and over the module (`module_floor`).
 *
 * A module is given as its phases in their topological order (the oracle's `_topo_phase_ids`), each with its claims
 * in declared order, and its resources. Every call is noexcept and returns a status, every allocation goes through the
 * caller's `bcir_host_allocator`, and nothing outlives the call.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_REGIONS_H
#define BCIR_REGIONS_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_dataflow.h"
#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_RG_NEST_LIMIT 4096 /* `NEST_LIMIT`: the iterations a nest may have */
#define BCIR_RG_AXES 12         /* the cost vector's dimensions */

typedef enum bcir_rg_status {
  BCIR_RG_OK = 0,
  BCIR_RG_ERR_INVALID = 1,   /* a NULL with a nonzero count, a claim id twice, a lane, stride class or hazard outside
                              * the model's, a region naming a phase or a claim the module does not hold */
  BCIR_RG_ERR_RANGE = 2,     /* arithmetic past 64 bits: a floor, or a dataflow balance (bcir_dataflow.h's RANGE) */
  BCIR_RG_ERR_NOMEM = 3,     /* the allocator refused: nothing written */
  BCIR_RG_ERR_CAPACITY = 4,  /* a buffer shorter than its entries: the counts written, nothing else */
  BCIR_RG_ERR_OFFER = 5,     /* bcir_rg_floors: a claim with no candidate */
  BCIR_RG_ERR_LIMIT = 6      /* a timed region past BCIR_DF_TIMED_LIMIT nodes (bcir_dataflow.h's LIMIT) */
} bcir_rg_status;

/* `model.Lane`, `model.StrideClass` and a claim's hazard, as the oracle numbers and names them. */
enum { BCIR_RG_LANE_U = 0, BCIR_RG_LANE_UX = 1, BCIR_RG_LANE_T = 2, BCIR_RG_LANE_GGG = 3, BCIR_RG_LANE_A = 4,
       BCIR_RG_LANE_H = 5 };
enum { BCIR_RG_SCALAR = 0, BCIR_RG_UNIT = 1, BCIR_RG_STRIDED = 2, BCIR_RG_CACHELINE = 3, BCIR_RG_TILE = 4,
       BCIR_RG_RANDOM = 5 };
enum { BCIR_RG_UNIQUE = 0, BCIR_RG_ATOMIC = 1, BCIR_RG_BARRIERED = 2 };

/* Region kinds (`REGION_KINDS`) and refusals (`REFUSALS`, the dataflow model's last), in the oracle's order. */
enum { BCIR_RG_AFFINE = 0, BCIR_RG_SDF = 1, BCIR_RG_TIMED = 2, BCIR_RG_NEST = 3, BCIR_RG_OPAQUE = 4 };
enum { BCIR_RG_NO_REFUSAL = 0, BCIR_RG_DYNAMIC = 1, BCIR_RG_VOLATILE = 2, BCIR_RG_FENCE = 3, BCIR_RG_REF_ATOMIC = 4,
       BCIR_RG_SPARSE = 5, BCIR_RG_CACHELINE_INDEXED = 6, BCIR_RG_REF_TILE = 7, BCIR_RG_REF_LANE = 8,
       BCIR_RG_REF_STRIDE = 9, BCIR_RG_EXTENT = 10, BCIR_RG_COUNT = 11, BCIR_RG_REF_NEST = 12, BCIR_RG_RATE = 13,
       BCIR_RG_OPEN_STREAM = 14, BCIR_RG_INCONSISTENT = 15, BCIR_RG_DEADLOCK = 16, BCIR_RG_BUDGET = 17 };
#define BCIR_RG_REFUSALS 18 /* a refusal outside 0..17 is no refusal the oracle names */

typedef struct bcir_rg_resource { int64_t rid; int64_t count; } bcir_rg_resource;
/* One operand's access in a declared loop nest: (rid, offset, row stride, col stride). */
typedef struct bcir_rg_nest_map { int64_t rid, offset, row_stride, col_stride; } bcir_rg_nest_map;

typedef struct bcir_rg_claim {
  int64_t id;
  int32_t lane, stride_class, hazard;
  int32_t dynamic, volatile_;
  int64_t count, stride_k, offset;
  const int64_t *reads; size_t n_reads;
  const int64_t *writes; size_t n_writes;
  /* G23's stream, when `has_stream`: the actor the dataflow solver reads (its id, reads and writes the claim's) */
  int32_t has_stream;
  const bcir_df_port *consume; size_t n_consume;
  const bcir_df_port *produce; size_t n_produce;
  const bcir_df_initial *initial; size_t n_initial;
  int64_t latency; /* `Timing.latency_cycles`, 0 when the claim declares no timing */
  /* G30's loop nest, when `has_nest`: its extents and one map per operand, reads then writes */
  int32_t has_nest;
  int64_t rows, cols;
  const bcir_rg_nest_map *maps; size_t n_maps;
} bcir_rg_claim;

typedef struct bcir_rg_phase { int64_t id; const bcir_rg_claim *claims; size_t n_claims; } bcir_rg_phase;

typedef struct bcir_rg_module {
  const bcir_rg_phase *phases; size_t n_phases; /* in topological order */
  const bcir_rg_resource *resources; size_t n_resources;
} bcir_rg_module;

/* An affine region's access map (`AccessMap`) and dependence (`Dependence`); `mode` 0 read, 1 write; `kind` 0 raw,
 * 1 war, 2 waw. */
typedef struct bcir_rg_map { int64_t claim, rid; int32_t mode; int64_t offset, stride, count; } bcir_rg_map;
typedef struct bcir_rg_dependence { int64_t producer, consumer, rid; int32_t kind; int64_t distance; } bcir_rg_dependence;
/* A nest's dependence (`NestDependence`): `kind` 0 flow, 1 anti, 2 output; the distance (di, dj). */
typedef struct bcir_rg_nest_dep { int64_t rid; int32_t kind; int64_t di, dj; } bcir_rg_nest_dep;
/* A dataflow actor's firings in one iteration (`SdfModel.firings`), in the order the model holds its actors. */
typedef struct bcir_rg_firing { int64_t actor, firings; } bcir_rg_firing;

/* A region: its kind and refusal, its phase's id, its claims' ids (a range of the graph's claims, in order) and its
 * local model, each list a range of the graph's own arrays. `has_model` is the oracle's `model is not None`; the model
 * is read only where it is set: a nest's dependences and legality, a dataflow model's firings, and a timed model's
 * cycle time beside them (`cycle_den` nonzero: the model is timed, zero: it is sdf). */
typedef struct bcir_rg_region {
  int32_t kind, refusal;
  int64_t phase_id;
  size_t claim_first, n_claims;     /* into the graph's claims */
  size_t map_first, n_maps;          /* affine: into the graph's maps */
  size_t dep_first, n_deps;          /* affine: into the graph's dependences */
  int32_t has_model;
  size_t nest_first, n_nest;         /* nest: into the graph's nest dependences */
  int32_t interchange, tiling, outer_parallel, inner_parallel; /* nest: what the distances make legal */
  size_t firing_first, n_firings;    /* sdf, timed: into the graph's firings, one an actor */
  int64_t cycle_num, cycle_den;      /* timed: the cycle time, reduced, its denominator positive; sdf: 0 / 0 */
} bcir_rg_region;

/* The graph: buffers of `cap_*` entries the caller sized, their counts written. */
typedef struct bcir_rg_graph {
  bcir_rg_region *regions; size_t n_regions, cap_regions;
  int64_t *claims; size_t n_claims, cap_claims;
  bcir_rg_map *maps; size_t n_maps, cap_maps;
  bcir_rg_dependence *deps; size_t n_deps, cap_deps;
  bcir_rg_nest_dep *nest; size_t n_nest, cap_nest;
  bcir_rg_firing *firings; size_t n_firings, cap_firings;
} bcir_rg_graph;

/* `region_graph(module)`. */
bcir_rg_status bcir_rg_graph_of(const bcir_rg_module *module, const bcir_host_allocator *allocator,
                                bcir_rg_graph *graph);

/* `verify_region(region, module)`: the problems found, a mask of BCIR_RG_PROBLEM_* (0: the region describes the
 * module). The region's lists are read from `graph`'s arrays (their counts `n_*`), as `bcir_rg_graph_of` writes them;
 * a region of no claim, or a range past its array, is INVALID. */
enum {
  BCIR_RG_PROBLEM_PHASE = 1u << 0,        /* its phase is not in the module */
  BCIR_RG_PROBLEM_CLAIM = 1u << 1,        /* a region claim is not in its phase */
  BCIR_RG_PROBLEM_ORDER = 1u << 2,        /* its claims are not consecutive in declared order */
  BCIR_RG_PROBLEM_NOT_AFFINE = 1u << 3,   /* an affine region's claim fails the affine conditions */
  BCIR_RG_PROBLEM_MAPS = 1u << 4,         /* its maps are not the claims' */
  BCIR_RG_PROBLEM_DEPS = 1u << 5,         /* its dependences are not the claims' */
  BCIR_RG_PROBLEM_CARRIES = 1u << 6,      /* it carries a model or a refusal its kind does not */
  BCIR_RG_PROBLEM_MODEL = 1u << 7,        /* its local model is not the one its claims build */
  BCIR_RG_PROBLEM_KIND = 1u << 8,         /* its kind is not the one its claims' model is */
  BCIR_RG_PROBLEM_REFUSAL = 1u << 9       /* an opaque region names no refusal, or the wrong one, or an unknown one */
};
bcir_rg_status bcir_rg_verify(const bcir_rg_module *module, const bcir_rg_region *region, const bcir_rg_graph *graph,
                              const bcir_host_allocator *allocator, uint32_t *problems);

/* The offer the floors read: each claim's candidates (`realize.fused_candidates`), in the module's flatten order. */
typedef struct bcir_rg_candidate {
  int64_t base[BCIR_RG_AXES];
  int64_t width;
  const int64_t *reads; size_t n_reads;
} bcir_rg_candidate;
typedef struct bcir_rg_offer { const bcir_rg_candidate *candidates; size_t n_candidates; } bcir_rg_offer;

/* The floors: `offer` holds one entry a claim in flatten order (the module's phases, each claim in declared order),
 * `weights` one weight vector a phase in the module's order (`weights(h, theta, phase, policy)`), `thermal` Theta's.
 * `claim` (one entry a claim, flatten order: `claim_floor` under its own phase's weights) and `region` (one entry a
 * region of `graph`: `region_floor`) receive the floors, `iteration` a dataflow region's `iteration_floor` (0
 * elsewhere), `module_floor` the regions' sum (`module_floor` when `graph` is the module's own). A region naming a
 * phase or a claim the module does not hold, or a dataflow region with no model, is INVALID. */
bcir_rg_status bcir_rg_floors(const bcir_rg_module *module, const bcir_rg_graph *graph, const bcir_rg_offer *offer,
                              const int64_t (*weights)[BCIR_RG_AXES], int64_t thermal,
                              const bcir_host_allocator *allocator, int64_t *claim, int64_t *region,
                              int64_t *iteration, int64_t *module_floor);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_REGIONS_H */
