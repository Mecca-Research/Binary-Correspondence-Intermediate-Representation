/*===- bcir_movement.h - data movement as a checked transformation (G8), behind a C ABI ---------------------------===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.movement`, at parity with the
 * oracle. The optimizer chooses, for every claim, the bank it runs in -- its site -- and the goal graph M becomes M' =
 * M plus explicit `mem.move.*` claims over per-(resource, bank, episode) copies; the transform is correctness-neutral
 * because it is checked, never trusted:
 *
 *   - `bcir_mv_transform` is `transform`: M' for a choice (sites, remats, compressed transfers) and a list of forced
 *     evictions, every copy, every move or remat with its route, kind, version and certificate, each phase's role, and
 *     each move's window (`movement_edges`);
 *   - `bcir_mv_fit` is the capacity half of `price`: the transform with one Belady eviction at a time until every bank
 *     holds its copies (`copy_intervals`, `bank_occupancy`, `_overflow`, `_victim`), or the reason it cannot;
 *   - `bcir_mv_verify` is `verify_movement`, MV1-MV11 over (M, the spec, M', the plan), every finding named by its
 *     law, the message it stands for (BCIR_MV_D_*) and the integers that message carries, in the message's order;
 *   - `bcir_mv_plan` is `plan_movement`: the exact enumeration within the budget, else the local search from the best
 *     of the three baselines (`default_sites`, `sequential_sites`, `greedy_sites`). What the oracle prices with the
 *     realization, the scheduled placement and the static memory plan (`price`'s second half, `standalone_cost` and
 *     `_transfer_units`) the caller answers through `bcir_mv_pricing`: the search is this library's, the K_BCIR
 *     arithmetic the realization's.
 *
 * A module is given as its phases in declared order, each with its claims in declared order, and its resources in the
 * module's order. A claim carries the fields movement reads and, in `rest`, the caller's spelling of every other field
 * (equal claims spell it alike); a resource, a phase and the module likewise (a resource's `shape`: its shape and
 * layout). A module the transform reads declares every operand and holds each id once; the M' the laws judge may break
 * either (a claim id twice is the oracle's dict: the last one in execution order stands for it). Bank
 * names compare as their UTF-8 octets, which is the oracle's code point order. The source module's digest
 * (`provenance.digest_of`, R13's `hash_module`) is the caller's: it is a function of M this library does not hold.
 * Every call is noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and
 * nothing outlives the call.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_MOVEMENT_H
#define BCIR_MOVEMENT_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_mv_status {
  BCIR_MV_OK = 0,
  BCIR_MV_ERR_INVALID = 1,   /* a NULL with a nonzero count, a spec the oracle's MovementSpec refuses, a key twice (a
                              * claim, phase, resource or bank, or a spec entry: one spelling), an operand or a site
                              * the module does not declare, a bank index out of range */
  BCIR_MV_ERR_RANGE = 2,     /* arithmetic past 64 bits (a resource's bytes, an aligned size, an occupancy) */
  BCIR_MV_ERR_NOMEM = 3,     /* the allocator refused: nothing written */
  BCIR_MV_ERR_CAPACITY = 4,  /* a buffer shorter than its entries: the counts written, nothing else */
  BCIR_MV_ERR_REFUSED = 5,   /* the oracle refuses the choice (a ValueError): the reason is written */
  BCIR_MV_ERR_PRICING = 6    /* bcir_mv_plan: a pricing callback failed */
} bcir_mv_status;

/* `model.Domain`, as the oracle numbers it; MMIO is the one isolated domain. */
enum { BCIR_MV_RAM = 0, BCIR_MV_VRAM = 1, BCIR_MV_NVM = 2, BCIR_MV_MMIO = 3, BCIR_MV_CXL = 4, BCIR_MV_HBM = 5 };
/* A claim's hazard (`unique`, `atomic`, `barriered`; any other value is not `unique`). */
enum { BCIR_MV_UNIQUE = 0, BCIR_MV_ATOMIC = 1, BCIR_MV_BARRIERED = 2 };
/* The Semantic Swap classes (`CLASSES`); `mutable` is the default. */
enum { BCIR_MV_IMMUTABLE = 0, BCIR_MV_RECOMPUTABLE = 1, BCIR_MV_MUTABLE = 2 };
/* `MOVE_KINDS` and the coherence actions, in the oracle's order; a plan may carry any other value, which is none of
 * them. */
enum { BCIR_MV_DIRECT = 0, BCIR_MV_PEER = 1, BCIR_MV_STAGED = 2, BCIR_MV_REMATERIALIZED = 3, BCIR_MV_COMPRESSED = 4,
       BCIR_MV_EVICTED = 5 };
enum { BCIR_MV_NONE = 0, BCIR_MV_WRITEBACK = 1 };
/* `execution_plan.MOVE_HAS_*`. */
enum { BCIR_MV_HAS_AFTER = 1, BCIR_MV_HAS_BEFORE = 2, BCIR_MV_HAS_PRODUCER = 4, BCIR_MV_HAS_CLAIM = 8 };
/* An M' phase's role (`MovementTransform.roles`). */
enum { BCIR_MV_MAIN = 0, BCIR_MV_IN = 1, BCIR_MV_OUT = 2, BCIR_MV_FINAL = 3 };

/* --- the inputs ------------------------------------------------------------------------------------------------- */

typedef struct bcir_mv_bank {
  const char *name; size_t name_length;
  int32_t domain;
  int64_t allocatable, alignment; /* `allocatable_bytes`; `alignment`, a power of two */
} bcir_mv_bank;
typedef struct bcir_mv_link { size_t source, destination; int64_t latency_ns; } bcir_mv_link; /* bank indices */
typedef struct bcir_mv_hardware {
  const bcir_mv_bank *banks; size_t n_banks;
  const bcir_mv_link *links; size_t n_links; /* directed, in the envelope's order */
  const char *digest; size_t digest_length;  /* `HardwareEnvelope.digest`, the text the spec's digest binds */
} bcir_mv_hardware;

typedef struct bcir_mv_resource {
  int64_t rid;
  int32_t domain;
  int64_t count, elem_bytes, align, map_gen, data_gen; /* `count`: the product of the shape */
  const char *shape; size_t shape_length;              /* the caller's spelling of the shape and layout */
  const char *rest; size_t rest_length;                /* of every other field (the name among them) */
} bcir_mv_resource;

typedef struct bcir_mv_claim {
  int64_t id;
  int32_t opcode, hazard, domain;
  int32_t volatile_, dynamic;
  int64_t count, tolerance_ulp, quantized_bits;
  const char *op; size_t op_length;
  const int64_t *reads; size_t n_reads;
  const int64_t *writes; size_t n_writes;
  const char *rest; size_t rest_length; /* the caller's spelling of every other field */
} bcir_mv_claim;

typedef struct bcir_mv_phase {
  int64_t id;
  const int64_t *deps; size_t n_deps;
  const bcir_mv_claim *claims; size_t n_claims;
  const char *rest; size_t rest_length; /* the caller's spelling of every other field (its event source) */
} bcir_mv_phase;

typedef struct bcir_mv_module {
  const bcir_mv_phase *phases; size_t n_phases;
  const bcir_mv_resource *resources; size_t n_resources;
  const char *rest; size_t rest_length; /* of every other field (its name, cacheline, alignment and target) */
} bcir_mv_module;

/* `MovementSpec`: homes, classes, codecs and sites keyed by resource or claim (each key once), banks by index. */
typedef struct bcir_mv_home { int64_t rid; size_t bank; } bcir_mv_home;
typedef struct bcir_mv_class { int64_t rid; int32_t cls; } bcir_mv_class;
typedef struct bcir_mv_codec { int64_t rid; int32_t bits; } bcir_mv_codec; /* 1..31 */
typedef struct bcir_mv_sites { int64_t claim; const size_t *banks; size_t n_banks; } bcir_mv_sites;
typedef struct bcir_mv_spec {
  const bcir_mv_hardware *hardware;
  const bcir_mv_home *homes; size_t n_homes;
  const bcir_mv_class *classes; size_t n_classes;
  const bcir_mv_codec *codecs; size_t n_codecs;
  const bcir_mv_sites *sites; size_t n_sites; /* a claim's allowed banks, in the order given (never a device bank) */
  int64_t deadline;                           /* plan ticks, 0 none */
  const int64_t *remat; size_t n_remat;
  int32_t max_hops;                           /* 1..16 */
} bcir_mv_spec;

/* A choice: one site a claim (any order, each claim once; `sites == NULL` is `default_sites`), the remats and the
 * compressed transfers (sets of resources). */
typedef struct bcir_mv_site { int64_t claim; size_t bank; } bcir_mv_site;
typedef struct bcir_mv_choice {
  const bcir_mv_site *sites; size_t n_sites;
  const int64_t *remat; size_t n_remat;
  const int64_t *compress; size_t n_compress;
} bcir_mv_choice;

/* An eviction (`Eviction`): the copy of `rid` in `bank` ends before M's phase `phase`. */
typedef struct bcir_mv_eviction { int64_t rid; size_t bank; int64_t phase; } bcir_mv_eviction;

/* --- the transform ---------------------------------------------------------------------------------------------- */

/* M' phase: its id, role and anchor (the M phase it serves; -1 for the final phase), its deps and claims (ranges of
 * the transform's arrays), in M''s phase order. */
typedef struct bcir_mv_tphase {
  int64_t id;
  int32_t role;
  int64_t anchor;
  size_t dep_first, n_deps;
  size_t claim_first, n_claims;
} bcir_mv_tphase;
/* M' claim: `origin` 0 M's claim (`source` its id), 1 a move, 2 a remat (`source` its producer); its operands (a range
 * of the operands: reads then writes), its declared domain and count. A move is `ADD` on lane U, unit stride, op
 * `mem.move.{far|near}:SRC->DST` (`far` when the banks' domains differ, `src_bank` and `dst_bank` the banks), bounds
 * `assumed_safe`; an original claim or a remat is its source with these fields replaced (and a remat's id). */
typedef struct bcir_mv_tclaim {
  int64_t id;
  int32_t origin;
  int64_t source;
  size_t operand_first, n_reads, n_writes;
  int32_t domain;
  int64_t count;
  int32_t far;
  size_t src_bank, dst_bank;
} bcir_mv_tclaim;
/* A copy (`Copy`): episode 0 the home copy (the logical rid itself). */
typedef struct bcir_mv_copy { int64_t rid, logical; size_t bank; int64_t episode; } bcir_mv_copy;
/* A move or remat (`MoveRecord`) and its window (`movement_edges`): the claim that last wrote the source copy before
 * it and the first that reads the destination after it, `flags` the BCIR_MV_HAS_* bits. */
typedef struct bcir_mv_move {
  int64_t claim, rid;
  size_t src_bank, dst_bank;
  int64_t src_copy, dst_copy; /* src_copy 0 for a remat */
  size_t route_first, n_route; /* into the transform's route banks */
  int32_t kind, coherence;
  int64_t version, size_bytes, producer; /* producer -1 but for a remat */
  int32_t bits;
  uint64_t cert;
  int64_t after, before;
  uint32_t flags;
} bcir_mv_move;

/* The transform: buffers of `cap_*` entries the caller sized, their counts written. Copies are in rid order, moves
 * in the order the transform made them; `evictions` (when non-NULL) receives the evictions it ran under, in their
 * canonical order (phase, rid, bank name). */
typedef struct bcir_mv_transform {
  bcir_mv_tphase *phases; size_t n_phases, cap_phases;
  int64_t *deps; size_t n_deps, cap_deps;
  bcir_mv_tclaim *claims; size_t n_claims, cap_claims;
  int64_t *operands; size_t n_operands, cap_operands;
  bcir_mv_copy *copies; size_t n_copies, cap_copies;
  bcir_mv_move *moves; size_t n_moves, cap_moves;
  size_t *route; size_t n_route, cap_route;
  bcir_mv_eviction *evictions; size_t n_evictions, cap_evictions;
} bcir_mv_transform;

/* Why the oracle refuses a choice (its ValueError), and what it names. */
enum {
  BCIR_MV_R_NONE = 0,
  BCIR_MV_R_NO_HOME = 1,        /* resource `a` needs a declared home: `b` banks of its domain */
  BCIR_MV_R_HOME_DOMAIN = 2,    /* resource `a`'s home bank is not of its domain */
  BCIR_MV_R_NO_SITE = 3,        /* claim `a` has no site */
  BCIR_MV_R_SITE = 4,           /* claim `a` may not run in bank `b` */
  BCIR_MV_R_IMMUTABLE = 5,      /* claim `a` writes immutable resource `b` */
  BCIR_MV_R_SAME_PHASE = 6,     /* claim `a` reads resource `b` its own phase produced in another bank */
  BCIR_MV_R_NO_ROUTE = 7,       /* no route lands resource `b` in bank `c` for claim `a` */
  BCIR_MV_R_NO_WRITEBACK = 8,   /* no route writes resource `b` back home */
  BCIR_MV_R_NO_VICTIM = 9,      /* bcir_mv_fit: bank `c` overflows at position `b` and no copy can end there */
  BCIR_MV_R_AGAIN = 10,         /* bcir_mv_fit: the victim was evicted already */
  BCIR_MV_R_EVICTIONS = 11,     /* bcir_mv_fit: more than `max_evictions` evictions */
  BCIR_MV_R_ORDER = 12          /* M phase `a` touches a copy M' phase `b` lands after it: no order serves both */
};
typedef struct bcir_mv_refusal { int32_t reason; int64_t a, b; size_t c; } bcir_mv_refusal;

/* `MovementSpec.digest()`: the v3 plan's `spec_hash`. */
bcir_mv_status bcir_mv_spec_digest(const bcir_mv_spec *spec, const bcir_host_allocator *allocator, uint64_t *digest);

/* `MovementSpec.route(src, dst)`: the banks a move visits (fewest hops, then summed latency, then the names), `*found`
 * 0 when no route exists. */
bcir_mv_status bcir_mv_route(const bcir_mv_spec *spec, size_t source, size_t destination,
                             const bcir_host_allocator *allocator, size_t *route, size_t capacity, size_t *length,
                             int32_t *found);

/* `transform(module, spec, sites, remat=, compress=, evictions=)`. */
bcir_mv_status bcir_mv_transform_of(const bcir_mv_module *module, const bcir_mv_spec *spec,
                                    const bcir_mv_choice *choice, const bcir_mv_eviction *evictions,
                                    size_t n_evictions, const bcir_host_allocator *allocator,
                                    bcir_mv_transform *out, bcir_mv_refusal *refusal);

/* The capacity half of `price`: at most `max_evictions` forced evictions (the oracle's default is 64). */
bcir_mv_status bcir_mv_fit(const bcir_mv_module *module, const bcir_mv_spec *spec, const bcir_mv_choice *choice,
                           size_t max_evictions, const bcir_host_allocator *allocator, bcir_mv_transform *out,
                           bcir_mv_refusal *refusal);

/* --- the laws --------------------------------------------------------------------------------------------------- */

/* The plan the laws read: one edge per move or remat claim (`MovementEdge`; banks and the route by name, the route's
 * banks joined by '>'), the lifetimes (`Lifetime`), the binding and the makespan. */
typedef struct bcir_mv_edge {
  int64_t rid;
  const char *src_bank; size_t src_bank_length;
  const char *dst_bank; size_t dst_bank_length;
  int64_t offset, size_bytes;
  const char *route; size_t route_length;
  int32_t kind, coherence;
  int64_t map_gen, data_gen, after_claim, before_claim, claim, version;
  uint32_t flags;
  int64_t producer;
  int32_t bits;
  uint64_t cert;
} bcir_mv_edge;
typedef struct bcir_mv_lifetime {
  int64_t rid;
  const char *bank; size_t bank_length;
  int64_t offset, size_bytes;
} bcir_mv_lifetime;
typedef struct bcir_mv_plan_record {
  const bcir_mv_edge *moves; size_t n_moves;
  const bcir_mv_lifetime *lifetimes; size_t n_lifetimes;
  uint64_t source_hash, spec_hash, module_hash;
  int64_t makespan;
} bcir_mv_plan_record;

/* A finding: its law (1..11), the message it stands for and the integers that message carries, in its order (a
 * version the replay never landed is INT64_MIN, the oracle's None). */
enum {
  BCIR_MV_D_SOURCE_HASH = 1, BCIR_MV_D_SPEC_HASH, BCIR_MV_D_REALIZE, BCIR_MV_D_LOGICAL_NOT_COPY, BCIR_MV_D_HOLDS_BOTH,
  BCIR_MV_D_UNDECLARED_OPERAND, BCIR_MV_D_EDGE_UNKNOWN, BCIR_MV_D_EDGE_ISOLATED, BCIR_MV_D_MISSING,
  BCIR_MV_D_NOT_REMAPPED, BCIR_MV_D_MOVED_ISOLATED, BCIR_MV_D_NOT_EDGE, BCIR_MV_D_UNKNOWN_PRODUCER,
  BCIR_MV_D_NOT_CLONE, BCIR_MV_D_NOT_MOVE, BCIR_MV_D_CHANGED, BCIR_MV_D_NOT_COPY, BCIR_MV_D_COPY_ISOLATED,
  BCIR_MV_D_SHAPE, BCIR_MV_D_NO_HOME, BCIR_MV_D_NOT_HOME, BCIR_MV_D_NO_LIFETIME, BCIR_MV_D_UNDECLARED_BANK,
  BCIR_MV_D_BANK_DOMAIN, BCIR_MV_D_PHASE, BCIR_MV_D_RACE, BCIR_MV_D_TWO_SITES, BCIR_MV_D_OUTSIDE_SITES,
  BCIR_MV_D_CROSS_TIER, BCIR_MV_D_MOVE_ARITY, BCIR_MV_D_REMAT_BANK, BCIR_MV_D_REMAT_READS, BCIR_MV_D_UNPLACED,
  BCIR_MV_D_EDGE_BANKS, BCIR_MV_D_NO_LINK, BCIR_MV_D_SPELLED, BCIR_MV_D_ROUTE, BCIR_MV_D_WHOLE,
  BCIR_MV_D_GENERATIONS, BCIR_MV_D_KIND, BCIR_MV_D_EVICTION, BCIR_MV_D_READ_VERSION, BCIR_MV_D_PARTIAL_VERSION,
  BCIR_MV_D_IMMUTABLE, BCIR_MV_D_UNSAFE_REPLAY, BCIR_MV_D_NOT_PRODUCED, BCIR_MV_D_REPLAY_VERSION,
  BCIR_MV_D_REPLAY_CERT, BCIR_MV_D_EMPTY_COPY, BCIR_MV_D_APPROX_ONWARD, BCIR_MV_D_EDGE_VERSION, BCIR_MV_D_CODEC,
  BCIR_MV_D_WRITEBACK_HOME, BCIR_MV_D_FINAL, BCIR_MV_D_ONWARD, BCIR_MV_D_TOLERANCE, BCIR_MV_D_ACCURACY_CERT,
  BCIR_MV_D_WINDOW, BCIR_MV_D_LIFETIME_BANK, BCIR_MV_D_PAST_BANK, BCIR_MV_D_THRASH, BCIR_MV_D_DEADLINE,
  BCIR_MV_D_PHASE_TWICE, BCIR_MV_D_CLAIM_TWICE
};
#define BCIR_MV_ARGS 8
typedef struct bcir_mv_diagnostic {
  int32_t law, message;
  int64_t args[BCIR_MV_ARGS];
  size_t n_args;
} bcir_mv_diagnostic;

/* `verify_movement(source, spec, module, plan)`: the findings, in the oracle's order (`*n_found` of them; none: the
 * transform is lawful). `source_digest` is `provenance.digest_of(source)`. */
bcir_mv_status bcir_mv_verify(const bcir_mv_module *source, const bcir_mv_spec *spec, const bcir_mv_module *module,
                              const bcir_mv_plan_record *plan, uint64_t source_digest,
                              const bcir_host_allocator *allocator, bcir_mv_diagnostic *found, size_t capacity,
                              size_t *n_found);

/* --- the planner ------------------------------------------------------------------------------------------------ */

/* What the realization answers: `price` the scheduled makespan and serial Sigma of a fitted choice's M' (0 when the
 * static memory plan finds no layout: infeasible), `standalone` a claim's cheapest candidate with its operands in a
 * bank (`standalone_cost`), `transfer` landing a resource elsewhere (`_transfer_units`). Each returns 1 for an answer,
 * 0 for none (price only), anything else a failure. */
typedef struct bcir_mv_pricing {
  void *context;
  int (*price)(void *context, const bcir_mv_choice *choice, const bcir_mv_transform *fitted, int64_t *makespan,
               int64_t *serial);
  int (*standalone)(void *context, int64_t claim, size_t bank, int64_t phase, int64_t *cost);
  int (*transfer)(void *context, int64_t rid, int64_t phase, int64_t *units);
} bcir_mv_pricing;

/* A priced choice (`PricedMovement.key`'s parts): `feasible` 0 when `price` returned None. `sites` holds one bank a
 * claim, in ascending claim id (the planner's buffers, `n_claims` each); `remat` and `compress` the chosen sets in
 * ascending rid, `n_remat` and `n_compress` their sizes (buffers sized by the spec's remat and codec counts). */
typedef struct bcir_mv_priced {
  int32_t feasible;
  int64_t makespan, serial;
  size_t *sites;
  int64_t *remat; size_t n_remat;
  int64_t *compress; size_t n_compress;
} bcir_mv_priced;
enum { BCIR_MV_AUTO = 0, BCIR_MV_EXACT = 1, BCIR_MV_GREEDY = 2 };
/* `MovementPlan`: the best (`best.feasible` 0 when no choice is), how it was found (BCIR_MV_EXACT or BCIR_MV_GREEDY),
 * whether it is the optimum, the evaluations spent, the candidate space (saturated at 2**64 - 1), and the three
 * baselines (home, sequential, greedy). */
typedef struct bcir_mv_plan_result {
  size_t n_claims; /* the claims, written: each `sites` buffer holds this many */
  int64_t *claim_ids;
  bcir_mv_priced best, home, sequential, greedy;
  int32_t method, optimum;
  uint64_t evaluated, space;
} bcir_mv_plan_result;

/* `plan_movement(module, spec, h, theta, policy, mode, method=, budget=)`; a space past the budget under
 * BCIR_MV_EXACT is BCIR_MV_ERR_REFUSED (the oracle's ValueError), as is a budget below 1. */
bcir_mv_status bcir_mv_plan(const bcir_mv_module *module, const bcir_mv_spec *spec, const bcir_mv_pricing *pricing,
                            int32_t method, uint64_t budget, const bcir_host_allocator *allocator,
                            bcir_mv_plan_result *result);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_MOVEMENT_H */
