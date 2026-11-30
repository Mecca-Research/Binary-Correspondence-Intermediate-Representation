/*===- bcir_joint.h - the joint schedule x memory optimum of a region (G28), behind a C ABI ---===
 *
 * PORT-6 (the native port audit's N5, CXX3): the hosted C++ solver library's `kbcir.joint`, at parity with the oracle's
 * `bcir/kbcir/joint.py`. A region is tasks (a duration each, the values each touches, the tasks each waits for) and
 * values (a size each), run on `domains` parallel domains; a plan gives each task a start and each value an offset,
 * and costs `w_time x makespan + w_memory x extent`:
 *
 *   - `bcir_jt_sequential` is `sequential_plan`, the parent's pipeline: the earliest-finish list schedule in task
 *     order, then the exact layout over its lifetimes (`bcir_sm_exact`, the library's static memory);
 *   - `bcir_jt_optimum` is `joint_optimum`: `joint_model`, the region as one finite-domain model, solved by the
 *     library's branch and bound (`bcir_csp_solve`) seeded with the sequential plan, so the answer is never worse.
 *
 * Every call is noexcept and returns a status, every allocation goes through the caller's `bcir_host_allocator`, and
 * nothing outlives the call. A value's lifetime is from the earliest start to the latest end of the tasks that touch
 * it; a value no task touches is not laid out. Integers are 64 bits where the oracle's are unbounded: a region whose
 * model the solver would refuse (its bounds past 2^60, BCIR_CSP_ERR_RANGE) is refused here (BCIR_JT_ERR_RANGE).
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_JOINT_H
#define BCIR_JOINT_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_jt_status {
  BCIR_JT_OK = 0,
  BCIR_JT_ERR_INVALID = 1,   /* `JointError`: domains below 1, a duration or a size below 1, a weight below 0, a task
                              * touching a value with no size, a task waiting for itself or for no task, an id given
                              * twice; a task waiting for one later in id order, which the parent's list schedule
                              * cannot place (the oracle's KeyError); a NULL with a nonzero count */
  BCIR_JT_ERR_RANGE = 2,     /* past the solver's range (see above) */
  BCIR_JT_ERR_NOMEM = 3,     /* the allocator refused: nothing written */
  BCIR_JT_ERR_CAPACITY = 4,  /* a buffer shorter than its entries: its count written, nothing else */
  BCIR_JT_ERR_INTERNAL = 5   /* a solver answered what the plan's definition refuses: a defect, reported */
} bcir_jt_status;

/* The oracle's stop reasons: the sequential plan's `heuristic`, and the solver's. */
typedef enum bcir_jt_stop {
  BCIR_JT_HEURISTIC = 0, BCIR_JT_OPTIMAL = 1, BCIR_JT_INFEASIBLE = 2, BCIR_JT_BUDGET = 3
} bcir_jt_stop;

/* The oracle's DEFAULT_CSP_BUDGET, in nodes. */
#define BCIR_JT_DEFAULT_BUDGET 200000

typedef struct bcir_jt_task {
  int64_t id, duration;
  const int64_t *touches; size_t n_touches;  /* the values it reads or writes */
  const int64_t *preds; size_t n_preds;      /* the tasks it must wait for */
} bcir_jt_task;

typedef struct bcir_jt_value { int64_t id, size; } bcir_jt_value;

typedef struct bcir_jt_instance {
  const bcir_jt_task *tasks; size_t n_tasks;
  const bcir_jt_value *values; size_t n_values;
  int64_t domains;
  int64_t w_time, w_memory;
} bcir_jt_instance;

/* A placement: a task's start, or a value's offset. */
typedef struct bcir_jt_place { int64_t id, at; } bcir_jt_place;

/* A plan: each task's start in id order (`n_starts`, a buffer of `cap_starts`), each laid-out value's offset in id order
 * (`n_offsets`, a buffer of `cap_offsets`), the makespan, the extent, the objective, a lower bound on it (the
 * sequential plan's is 0, as the oracle's is), why the solver stopped and the nodes it expanded. */
typedef struct bcir_jt_plan {
  bcir_jt_place *starts; size_t cap_starts, n_starts;
  bcir_jt_place *offsets; size_t cap_offsets, n_offsets;
  int64_t makespan, extent, objective, lower_bound;
  int stop;  /* a bcir_jt_stop */
  uint64_t nodes;
} bcir_jt_plan;

bcir_jt_status bcir_jt_sequential(const bcir_jt_instance *instance, const bcir_host_allocator *allocator,
                                  bcir_jt_plan *plan);
bcir_jt_status bcir_jt_optimum(const bcir_jt_instance *instance, uint64_t budget, const bcir_host_allocator *allocator,
                               bcir_jt_plan *plan);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_JOINT_H */
