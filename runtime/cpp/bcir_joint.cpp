//===- bcir_joint.cpp - the joint schedule x memory optimum of a region (PORT-6, kbcir.joint) -----------------===//
//
// The oracle's `bcir/kbcir/joint.py` step for step behind `bcir_joint.h`: the instance's laws (`JointInstance`), the
// parent's pipeline (`sequential_plan`: the earliest-finish list schedule, then the exact layout over its lifetimes,
// through the library's `bcir_sm_exact`), the plan's definition (`evaluate`), and the region as one finite-domain
// model (`joint_model`) solved by the library's `bcir_csp_solve` from the sequential seed (`joint_optimum`). The model
// is built variable for variable and row for row in the oracle's order, so the solver's search is the oracle's node
// for node. Memory comes from one phase arena over the caller's allocator (bcir_solver.hpp), which the two solvers
// are handed too, and the C entry points catch what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_joint.h"

#include <algorithm>
#include <cstdint>
#include <new>

#include "bcir_csp.h"
#include "bcir_solver.hpp"
#include "bcir_static_memory.h"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

struct Fail { bcir_jt_status status; };  // a refusal raised deep in the plan, caught at the facade

// The instance read once: tasks in id order, values in id order, each value's accessors in task order.
struct Region {
  pvec<const bcir_jt_task *> tasks;   // sorted by id
  pvec<bcir_jt_value> sizes;          // every value with a size, sorted by id
  pvec<size_t> values;                // indices into `sizes` of the values some task touches
  pvec<pvec<size_t>> accessors;       // per entry of `values`: the task indices touching it, in task order
  int64_t domains = 1, w_time = 0, w_memory = 0;
  explicit Region(std::pmr::memory_resource *mem) : tasks(mem), sizes(mem), values(mem), accessors(mem) {}
  size_t task_index(int64_t id) const {
    auto it = std::lower_bound(tasks.begin(), tasks.end(), id,
                               [](const bcir_jt_task *t, int64_t v) { return t->id < v; });
    return it != tasks.end() && (*it)->id == id ? static_cast<size_t>(it - tasks.begin()) : tasks.size();
  }
  bool has_size(int64_t vid) const {
    auto it = std::lower_bound(sizes.begin(), sizes.end(), vid,
                               [](const bcir_jt_value &v, int64_t x) { return v.id < x; });
    return it != sizes.end() && it->id == vid;
  }
};

bool touches(const bcir_jt_task &t, int64_t vid) {
  for (size_t k = 0; k < t.n_touches; k++)
    if (t.touches[k] == vid) return true;
  return false;
}

// `JointInstance.__post_init__`, and the shapes its dictionaries cannot hold (an id given twice).
bcir_jt_status read(const bcir_jt_instance &in, Region &r, std::pmr::memory_resource *mem) {
  if ((in.n_tasks && !in.tasks) || (in.n_values && !in.values)) return BCIR_JT_ERR_INVALID;
  for (size_t k = 0; k < in.n_tasks; k++) {
    const bcir_jt_task &t = in.tasks[k];
    if ((t.n_touches && !t.touches) || (t.n_preds && !t.preds)) return BCIR_JT_ERR_INVALID;
  }
  if (in.domains < 1) return BCIR_JT_ERR_INVALID;
  for (size_t k = 0; k < in.n_tasks; k++)
    if (in.tasks[k].duration < 1) return BCIR_JT_ERR_INVALID;
  for (size_t k = 0; k < in.n_values; k++)
    if (in.values[k].size < 1) return BCIR_JT_ERR_INVALID;
  for (size_t k = 0; k < in.n_tasks; k++) r.tasks.push_back(&in.tasks[k]);
  std::sort(r.tasks.begin(), r.tasks.end(), [](const bcir_jt_task *a, const bcir_jt_task *b) { return a->id < b->id; });
  r.sizes.assign(in.values, in.values + in.n_values);
  std::sort(r.sizes.begin(), r.sizes.end(), [](const bcir_jt_value &a, const bcir_jt_value &b) { return a.id < b.id; });
  for (size_t k = 1; k < r.tasks.size(); k++)
    if (r.tasks[k - 1]->id == r.tasks[k]->id) return BCIR_JT_ERR_INVALID;
  for (size_t k = 1; k < r.sizes.size(); k++)
    if (r.sizes[k - 1].id == r.sizes[k].id) return BCIR_JT_ERR_INVALID;
  for (const bcir_jt_task *t : r.tasks)
    for (size_t k = 0; k < t->n_touches; k++)
      if (!r.has_size(t->touches[k])) return BCIR_JT_ERR_INVALID;
  for (const bcir_jt_task *t : r.tasks)
    for (size_t k = 0; k < t->n_preds; k++)
      if (t->preds[k] == t->id || r.task_index(t->preds[k]) == r.tasks.size()) return BCIR_JT_ERR_INVALID;
  if (in.w_time < 0 || in.w_memory < 0) return BCIR_JT_ERR_INVALID;
  r.domains = in.domains;
  r.w_time = in.w_time;
  r.w_memory = in.w_memory;
  for (size_t v = 0; v < r.sizes.size(); v++) {
    pvec<size_t> acc(mem);
    for (size_t t = 0; t < r.tasks.size(); t++)
      if (touches(*r.tasks[t], r.sizes[v].id)) acc.push_back(t);
    if (acc.empty()) continue;
    r.values.push_back(v);
    r.accessors.push_back(std::move(acc));
  }
  return BCIR_JT_OK;
}

int64_t add(int64_t a, int64_t b) {
  int64_t s = 0;
  if (__builtin_add_overflow(a, b, &s)) throw Fail{BCIR_JT_ERR_RANGE};
  return s;
}

int64_t mul(int64_t a, int64_t b) {
  int64_t s = 0;
  if (__builtin_mul_overflow(a, b, &s)) throw Fail{BCIR_JT_ERR_RANGE};
  return s;
}

// `lifetimes`: each touched value's [earliest start, latest end) over the tasks touching it.
void lifetimes(const Region &r, const pvec<int64_t> &starts, pvec<std::pair<int64_t, int64_t>> &out) {
  out.clear();
  for (size_t k = 0; k < r.values.size(); k++) {
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (size_t t : r.accessors[k]) {
      lo = std::min(lo, starts[t]);
      hi = std::max(hi, add(starts[t], r.tasks[t]->duration));
    }
    out.push_back({lo, hi});
  }
}

// The tasks running at instant u among `busy`.
int64_t running(const pvec<std::pair<int64_t, int64_t>> &busy, int64_t u) {
  int64_t n = 0;
  for (const auto &[a, b] : busy) n += a <= u && u < b;
  return n;
}

// `_covers`: whether some instant of [s, s + d) already runs `domains` tasks. The count only rises at a start, so
// the window's largest is at s or at a start inside it.
bool covers(const pvec<std::pair<int64_t, int64_t>> &busy, int64_t s, int64_t d, int64_t domains) {
  const int64_t end = add(s, d);
  if (running(busy, s) >= domains) return true;
  for (const auto &[a, b] : busy) {
    (void)b;
    if (s < a && a < end && running(busy, a) >= domains) return true;
  }
  return false;
}

struct Plan {
  pvec<int64_t> starts;   // per task index
  pvec<int64_t> offsets;  // per entry of Region::values
  int64_t makespan = 0, extent = 0, objective = 0, lower_bound = 0;
  int stop = BCIR_JT_HEURISTIC;
  uint64_t nodes = 0;
  explicit Plan(std::pmr::memory_resource *mem) : starts(mem), offsets(mem) {}
};

// `evaluate`: (makespan, extent, objective), or false where the plan breaks a hazard, the domain count or the memory
// disjointness -- the plan's own definition, read here rather than taken from a solver.
bool evaluate(const Region &r, Plan &p, std::pmr::memory_resource *mem) {
  for (size_t t = 0; t < r.tasks.size(); t++)
    for (size_t k = 0; k < r.tasks[t]->n_preds; k++) {
      const size_t q = r.task_index(r.tasks[t]->preds[k]);
      if (p.starts[t] < add(p.starts[q], r.tasks[q]->duration)) return false;
    }
  pvec<std::pair<int64_t, int64_t>> spans(mem);
  for (size_t t = 0; t < r.tasks.size(); t++) spans.push_back({p.starts[t], add(p.starts[t], r.tasks[t]->duration)});
  for (const auto &[s, e] : spans) {
    (void)e;
    if (running(spans, s) > r.domains) return false;
  }
  pvec<std::pair<int64_t, int64_t>> life(mem);
  lifetimes(r, p.starts, life);
  for (size_t i = 0; i < r.values.size(); i++)
    for (size_t j = i + 1; j < r.values.size(); j++) {
      const auto [a0, a1] = life[i];
      const auto [b0, b1] = life[j];
      const int64_t sa = r.sizes[r.values[i]].size, sb = r.sizes[r.values[j]].size;
      if (a0 < b1 && b0 < a1 && p.offsets[i] < add(p.offsets[j], sb) && p.offsets[j] < add(p.offsets[i], sa))
        return false;
    }
  p.makespan = 0;
  for (const auto &[s, e] : spans) {
    (void)s;
    p.makespan = std::max(p.makespan, e);
  }
  p.extent = 0;
  for (size_t k = 0; k < r.values.size(); k++)
    p.extent = std::max(p.extent, add(p.offsets[k], r.sizes[r.values[k]].size));
  p.objective = add(mul(r.w_time, p.makespan), mul(r.w_memory, p.extent));
  return true;
}

// `sequential_plan`.
void sequential(const Region &r, const bcir_host_allocator *allocator, std::pmr::memory_resource *mem, Plan &p) {
  const size_t n = r.tasks.size();
  p.starts.assign(n, 0);
  pvec<bool> placed(n, false, mem);
  pvec<std::pair<int64_t, int64_t>> busy(mem);
  for (size_t t = 0; t < n; t++) {
    const bcir_jt_task &task = *r.tasks[t];
    int64_t s = 0;
    for (size_t k = 0; k < task.n_preds; k++) {
      const size_t q = r.task_index(task.preds[k]);
      if (!placed[q]) throw Fail{BCIR_JT_ERR_INVALID};  // a task waiting for a later one: the oracle's KeyError
      s = std::max(s, add(p.starts[q], r.tasks[q]->duration));
    }
    // `while _covers(...): s += 1`: a covered window can only clear where a running task ends
    if (covers(busy, s, task.duration, r.domains)) {
      pvec<int64_t> ends(mem);
      for (const auto &[a, b] : busy) {
        (void)a;
        if (b > s) ends.push_back(b);
      }
      std::sort(ends.begin(), ends.end());
      bool found = false;
      for (int64_t b : ends)
        if (!covers(busy, b, task.duration, r.domains)) {
          s = b;
          found = true;
          break;
        }
      if (!found) throw Fail{BCIR_JT_ERR_INTERNAL};  // past the last end nothing runs
    }
    p.starts[t] = s;
    placed[t] = true;
    busy.push_back({s, add(s, task.duration)});
  }
  // `_layout`: the exact layout over the lifetimes, every size at alignment one
  pvec<std::pair<int64_t, int64_t>> life(mem);
  lifetimes(r, p.starts, life);
  pvec<bcir_sm_item> items(mem);
  for (size_t k = 0; k < r.values.size(); k++)
    items.push_back({r.sizes[r.values[k]].id, r.sizes[r.values[k]].size, 1, life[k].first, life[k].second});
  pvec<bcir_sm_offset> out(items.size() + 1, bcir_sm_offset{0, 0}, mem);
  bcir_sm_layout layout{out.data(), out.size(), 0, 0, 0, 0, 0};
  switch (bcir_sm_exact(items.data(), items.size(), 1000000, nullptr, allocator, &layout, nullptr)) {
    case BCIR_SM_OK: break;
    case BCIR_SM_ERR_NOMEM: throw std::bad_alloc();
    case BCIR_SM_ERR_RANGE: throw Fail{BCIR_JT_ERR_RANGE};
    default: throw Fail{BCIR_JT_ERR_INTERNAL};
  }
  if (layout.stop != BCIR_SM_OPTIMAL) throw Fail{BCIR_JT_ERR_INVALID};  // the oracle's JointError
  p.offsets.assign(r.values.size(), 0);
  for (size_t k = 0; k < r.values.size(); k++) p.offsets[k] = out[k].offset;  // both in value id order
  if (!evaluate(r, p, mem)) throw Fail{BCIR_JT_ERR_INTERNAL};
  p.lower_bound = 0;
  p.stop = BCIR_JT_HEURISTIC;
  p.nodes = 0;
}

// `joint_model` and `joint_optimum`.
void optimum(const Region &r, uint64_t budget, const bcir_host_allocator *allocator, std::pmr::memory_resource *mem,
             Plan &p) {
  Plan seed(mem);
  sequential(r, allocator, mem, seed);
  const size_t n = r.tasks.size(), m = r.values.size();
  int64_t horizon = 0, total = 0;
  for (const bcir_jt_task *t : r.tasks) horizon = add(horizon, t->duration);
  for (size_t v : r.values) total = add(total, r.sizes[v].size);
  // the variables in the oracle's order: the starts, the makespan, the extent, then each value's offset
  pvec<bcir_csp_var> vars(mem);
  for (size_t t = 0; t < n; t++) vars.push_back({0, horizon - r.tasks[t]->duration, 0});
  const uint32_t makespan = static_cast<uint32_t>(vars.size());
  vars.push_back({0, horizon, 1});
  const uint32_t extent = static_cast<uint32_t>(vars.size());
  vars.push_back({0, total, 3});
  // the rows, kept alive for the constraints that point at them
  pvec<bcir_csp_term> terms(mem);
  struct Row { size_t at; int64_t rhs; };
  pvec<Row> rows(mem);
  auto row = [&](uint32_t a, uint32_t b, int64_t rhs) {
    rows.push_back({terms.size(), rhs});
    terms.push_back({1, a});
    terms.push_back({-1, b});
  };
  pvec<int> order(mem);  // the constraints in the oracle's order: 0 a row, 1 the cumulative, 2 the rectangles
  for (size_t t = 0; t < n; t++) {
    row(makespan, static_cast<uint32_t>(t), r.tasks[t]->duration);
    order.push_back(0);
    for (size_t k = 0; k < r.tasks[t]->n_preds; k++) {
      const size_t q = r.task_index(r.tasks[t]->preds[k]);
      row(static_cast<uint32_t>(t), static_cast<uint32_t>(q), r.tasks[q]->duration);
      order.push_back(0);
    }
  }
  pvec<bcir_csp_task> tasks(mem);
  for (size_t t = 0; t < n; t++) tasks.push_back({static_cast<uint32_t>(t), r.tasks[t]->duration});
  order.push_back(1);
  pvec<uint32_t> offset(mem);
  pvec<bcir_csp_rect> rects(mem);
  for (size_t k = 0; k < m; k++) {
    const int64_t size = r.sizes[r.values[k]].size;
    offset.push_back(static_cast<uint32_t>(vars.size()));
    vars.push_back({0, total - size, 2});
    row(extent, offset.back(), size);
    order.push_back(0);
    // the lifetime [min start, max end) is the union of [s_i, s_j + d_j) over every pair of the value's tasks
    for (size_t i : r.accessors[k])
      for (size_t j : r.accessors[k])
        rects.push_back({static_cast<uint32_t>(i), 0, static_cast<uint32_t>(j), r.tasks[j]->duration, offset.back(),
                         size, r.sizes[r.values[k]].id});
  }
  if (m > 1) order.push_back(2);
  pvec<bcir_csp_constraint> constraints(mem);
  size_t next_row = 0;
  for (int kind : order) {
    bcir_csp_constraint c{};
    c.kind = kind == 0 ? BCIR_CSP_LINEAR : kind == 1 ? BCIR_CSP_CUMULATIVE : BCIR_CSP_NO_OVERLAP_2D;
    if (kind == 0) {
      const Row &w = rows[next_row++];
      c.terms = terms.data() + w.at;
      c.n_terms = 2;
      c.relation = BCIR_CSP_GE;
      c.rhs = w.rhs;
    } else if (kind == 1) {
      c.tasks = tasks.data();
      c.n_tasks = tasks.size();
      c.capacity = r.domains;
    } else {
      c.rects = rects.data();
      c.n_rects = rects.size();
    }
    constraints.push_back(c);
  }
  const bcir_csp_term objective[2] = {{r.w_time, makespan}, {r.w_memory, extent}};
  const bcir_csp_model model{vars.data(), vars.size(), constraints.data(), constraints.size(), objective, 2, 0};
  // the seed: the sequential plan
  pvec<int64_t> incumbent(vars.size(), 0, mem);
  for (size_t t = 0; t < n; t++) incumbent[t] = seed.starts[t];
  for (size_t k = 0; k < m; k++) incumbent[offset[k]] = seed.offsets[k];
  incumbent[makespan] = seed.makespan;
  incumbent[extent] = seed.extent;
  pvec<int64_t> values(vars.size(), 0, mem);
  bcir_csp_result res{};
  res.values = values.data();
  res.cap_values = values.size();
  switch (bcir_csp_solve(&model, budget, incumbent.data(), allocator, &res)) {
    case BCIR_CSP_OK: break;
    case BCIR_CSP_ERR_NOMEM: throw std::bad_alloc();
    case BCIR_CSP_ERR_RANGE: throw Fail{BCIR_JT_ERR_RANGE};
    default: throw Fail{BCIR_JT_ERR_INTERNAL};
  }
  if (!res.has_values || !res.has_lower) throw Fail{BCIR_JT_ERR_INTERNAL};
  p.starts.assign(n, 0);
  for (size_t t = 0; t < n; t++) p.starts[t] = values[t];
  p.offsets.assign(m, 0);
  for (size_t k = 0; k < m; k++) p.offsets[k] = values[offset[k]];
  if (!evaluate(r, p, mem)) throw Fail{BCIR_JT_ERR_INTERNAL};
  p.lower_bound = res.lower_bound;
  p.stop = res.stop == BCIR_CSP_OPTIMAL ? BCIR_JT_OPTIMAL : res.stop == BCIR_CSP_BUDGET ? BCIR_JT_BUDGET : BCIR_JT_INFEASIBLE;
  p.nodes = res.nodes;
}

bcir_jt_status emit(const Region &r, const Plan &p, bcir_jt_plan *out) {
  if (r.tasks.size() > out->cap_starts || r.values.size() > out->cap_offsets ||
      (r.tasks.size() && !out->starts) || (r.values.size() && !out->offsets)) {
    out->n_starts = r.tasks.size();
    out->n_offsets = r.values.size();
    return BCIR_JT_ERR_CAPACITY;
  }
  for (size_t t = 0; t < r.tasks.size(); t++) out->starts[t] = {r.tasks[t]->id, p.starts[t]};
  for (size_t k = 0; k < r.values.size(); k++) out->offsets[k] = {r.sizes[r.values[k]].id, p.offsets[k]};
  out->n_starts = r.tasks.size();
  out->n_offsets = r.values.size();
  out->makespan = p.makespan;
  out->extent = p.extent;
  out->objective = p.objective;
  out->lower_bound = p.lower_bound;
  out->stop = p.stop;
  out->nodes = p.nodes;
  return BCIR_JT_OK;
}

template <class Run>
bcir_jt_status run(const bcir_jt_instance *instance, const bcir_host_allocator *allocator, bcir_jt_plan *plan,
                   Run &&body) {
  if (!instance || !plan) return BCIR_JT_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_JT_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the call's one release point
    Region r(&arena);
    if (bcir_jt_status s = read(*instance, r, &arena); s != BCIR_JT_OK) return s;
    Plan p(&arena);
    body(r, &arena, p);
    return emit(r, p, plan);
  } catch (const Fail &f) {
    return f.status;
  } catch (const std::bad_alloc &) {
    return BCIR_JT_ERR_NOMEM;
  }
}

}  // namespace

extern "C" bcir_jt_status bcir_jt_sequential(const bcir_jt_instance *instance, const bcir_host_allocator *allocator,
                                             bcir_jt_plan *plan) {
  return run(instance, allocator, plan,
             [&](const Region &r, std::pmr::memory_resource *mem, Plan &p) { sequential(r, allocator, mem, p); });
}

extern "C" bcir_jt_status bcir_jt_optimum(const bcir_jt_instance *instance, uint64_t budget,
                                          const bcir_host_allocator *allocator, bcir_jt_plan *plan) {
  return run(instance, allocator, plan,
             [&](const Region &r, std::pmr::memory_resource *mem, Plan &p) { optimum(r, budget, allocator, mem, p); });
}
