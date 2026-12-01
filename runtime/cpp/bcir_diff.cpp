//===- bcir_diff.cpp - the plan and certificate diff (the C++ twin of bcir/gem/diff.py) ---===//
//
// PORT-6 (bcir_diff.h). `plan_diff` step for step: each plan's placements by claim -- the last step of a claim placed
// twice, as the oracle's dictionary keeps it -- walked in claim order beside the other's, then the selections and the
// costs where both plans name the claim, then the layouts by resource, then the bounds. The containers draw from one
// arena over the caller's allocator (bcir_solver.hpp); nothing is written to the result until every list is known to
// fit, and the C entry point catches what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_diff.h"
#include "bcir_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

constexpr int64_t kValue = int64_t{1} << 62;  // every value's magnitude stays below it, so a difference fits

bool in_range(int64_t v) { return v > -kValue && v < kValue; }

// The index of each claim's (or resource's) last entry, in key order: the oracle's `{key: ... for ...}`, whose value
// is the last entry with that key, iterated `sorted`.
template <class Key>
pvec<size_t> last_by_key(size_t n, Key key, std::pmr::memory_resource *mem) {
  pvec<size_t> order(mem);
  order.reserve(n);
  for (size_t i = 0; i < n; i++) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
  pvec<size_t> last(mem);
  last.reserve(n);
  for (size_t k = 0; k < order.size(); k++)
    if (k + 1 == order.size() || key(order[k + 1]) != key(order[k])) last.push_back(order[k]);
  return last;
}

bool same_text(const char *a, const char *b) { return std::strcmp(a, b) == 0; }

bcir_diff_status check_plan(const bcir_diff_plan *p) {
  if (!p) return BCIR_DIFF_ERR_INVALID;
  if (p->shape != BCIR_DIFF_PLAN && p->shape != BCIR_DIFF_SCHEDULE) return BCIR_DIFF_ERR_INVALID;
  if (p->n_steps && !p->steps) return BCIR_DIFF_ERR_INVALID;
  if (!in_range(p->makespan)) return BCIR_DIFF_ERR_RANGE;
  for (size_t i = 0; i < p->n_steps; i++) {
    const bcir_diff_step &s = p->steps[i];
    if (p->shape == BCIR_DIFF_PLAN && !s.candidate) return BCIR_DIFF_ERR_INVALID;
    if (!in_range(s.claim_id) || !in_range(s.stream) || !in_range(s.start) || !in_range(s.duration))
      return BCIR_DIFF_ERR_RANGE;
    if (p->shape == BCIR_DIFF_PLAN && (!in_range(s.width) || !in_range(s.cost))) return BCIR_DIFF_ERR_RANGE;
  }
  return BCIR_DIFF_OK;
}

bcir_diff_status check_memory(const bcir_diff_memory &m) {
  if (m.n_rows && !m.rows) return BCIR_DIFF_ERR_INVALID;
  for (size_t i = 0; i < m.n_rows; i++) {
    const bcir_diff_row &r = m.rows[i];
    if (!r.bank) return BCIR_DIFF_ERR_INVALID;
    if (!in_range(r.rid) || !in_range(r.offset) || !in_range(r.size)) return BCIR_DIFF_ERR_RANGE;
  }
  return BCIR_DIFF_OK;
}

bool fits(size_t n, size_t cap, const void *buf) { return n == 0 || (n <= cap && buf != nullptr); }

bcir_diff_status diff_plans(const bcir_diff_plan &before, const bcir_diff_plan &after, const bcir_diff_memory *memory,
                            const int64_t *lower_bounds, const bcir_host_allocator *allocator, bcir_diff &out) {
  host_resource host(allocator);
  phase_arena arena(&host);  // the diff's one release point
  const bcir_diff_step *a = before.steps, *b = after.steps;
  pvec<size_t> first = last_by_key(before.n_steps, [&](size_t i) { return a[i].claim_id; }, &arena);
  pvec<size_t> second = last_by_key(after.n_steps, [&](size_t i) { return b[i].claim_id; }, &arena);
  pvec<bcir_diff_move> moved(&arena);
  pvec<bcir_diff_reselection> reselected(&arena);
  pvec<bcir_diff_repricing> repriced(&arena);
  pvec<int64_t> added(&arena), removed(&arena);
  // one walk in claim order: removed and moved over the first plan's claims, added over the second's, and the
  // selections and costs of the claims both name -- two plans' (a schedule has neither)
  const bool selections = before.shape == BCIR_DIFF_PLAN && after.shape == BCIR_DIFF_PLAN;
  size_t i = 0, j = 0;
  while (i < first.size() || j < second.size()) {
    if (j == second.size() || (i < first.size() && a[first[i]].claim_id < b[second[j]].claim_id)) {
      removed.push_back(a[first[i++]].claim_id);
      continue;
    }
    if (i == first.size() || b[second[j]].claim_id < a[first[i]].claim_id) {
      added.push_back(b[second[j++]].claim_id);
      continue;
    }
    const bcir_diff_step &x = a[first[i++]], &y = b[second[j++]];
    if (x.stream != y.stream || x.start != y.start || x.duration != y.duration)
      moved.push_back({x.claim_id, {x.stream, x.start, x.duration}, {y.stream, y.start, y.duration}});
    if (selections) {
      if (!same_text(x.candidate, y.candidate) || x.width != y.width)
        reselected.push_back({x.claim_id, x.candidate, x.width, y.candidate, y.width});
      if (x.cost != y.cost) repriced.push_back({x.claim_id, x.cost, y.cost});
    }
  }
  pvec<bcir_diff_relayout> relaid(&arena);
  if (memory) {
    const bcir_diff_row *p = memory[0].rows, *q = memory[1].rows;
    pvec<size_t> rows_before = last_by_key(memory[0].n_rows, [&](size_t k) { return p[k].rid; }, &arena);
    pvec<size_t> rows_after = last_by_key(memory[1].n_rows, [&](size_t k) { return q[k].rid; }, &arena);
    size_t u = 0, v = 0;
    while (u < rows_before.size() && v < rows_after.size()) {
      const bcir_diff_row &r = p[rows_before[u]], &s = q[rows_after[v]];
      if (r.rid < s.rid) { u++; continue; }
      if (s.rid < r.rid) { v++; continue; }
      if (!same_text(r.bank, s.bank) || r.offset != s.offset || r.size != s.size)
        relaid.push_back({r.rid, r.bank, r.offset, r.size, s.bank, s.offset, s.size});
      u++, v++;
    }
  }
  if (!fits(moved.size(), out.cap_moved, out.moved) || !fits(reselected.size(), out.cap_reselected, out.reselected) ||
      !fits(repriced.size(), out.cap_repriced, out.repriced) || !fits(relaid.size(), out.cap_relaid, out.relaid) ||
      !fits(added.size(), out.cap_added, out.added) || !fits(removed.size(), out.cap_removed, out.removed))
    return BCIR_DIFF_ERR_CAPACITY;
  std::copy(moved.begin(), moved.end(), out.moved);
  std::copy(reselected.begin(), reselected.end(), out.reselected);
  std::copy(repriced.begin(), repriced.end(), out.repriced);
  std::copy(relaid.begin(), relaid.end(), out.relaid);
  std::copy(added.begin(), added.end(), out.added);
  std::copy(removed.begin(), removed.end(), out.removed);
  out.n_moved = moved.size(), out.n_reselected = reselected.size(), out.n_repriced = repriced.size();
  out.n_relaid = relaid.size(), out.n_added = added.size(), out.n_removed = removed.size();
  out.makespan[0] = before.makespan, out.makespan[1] = after.makespan;
  out.has_lower_bound = lower_bounds != nullptr;
  out.lower_bound[0] = lower_bounds ? lower_bounds[0] : 0;
  out.lower_bound[1] = lower_bounds ? lower_bounds[1] : 0;
  return BCIR_DIFF_OK;
}

}  // namespace

extern "C" void bcir_diff_bounds(const bcir_diff_plan *before, const bcir_diff_plan *after,
                                 const bcir_diff_memory *memory, bcir_diff_capacity *capacity) {
  if (!capacity) return;
  size_t n0 = before ? before->n_steps : 0, n1 = after ? after->n_steps : 0;
  size_t m0 = memory ? std::min(memory[0].n_rows, memory[1].n_rows) : 0;
  *capacity = {n0, n0, n0, m0, n1, n0};
}

extern "C" bcir_diff_status bcir_diff_plans(const bcir_diff_plan *before, const bcir_diff_plan *after,
                                            const bcir_diff_memory *memory, const int64_t *lower_bounds,
                                            const bcir_host_allocator *allocator, bcir_diff *result) {
  if (!result) return BCIR_DIFF_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_DIFF_ERR_INVALID;
  if (bcir_diff_status s = check_plan(before); s != BCIR_DIFF_OK) return s;
  if (bcir_diff_status s = check_plan(after); s != BCIR_DIFF_OK) return s;
  if (memory) {
    if (bcir_diff_status s = check_memory(memory[0]); s != BCIR_DIFF_OK) return s;
    if (bcir_diff_status s = check_memory(memory[1]); s != BCIR_DIFF_OK) return s;
  }
  if (lower_bounds && (!in_range(lower_bounds[0]) || !in_range(lower_bounds[1]))) return BCIR_DIFF_ERR_RANGE;
  try {
    return diff_plans(*before, *after, memory, lower_bounds, allocator, *result);
  } catch (const std::bad_alloc &) {
    return BCIR_DIFF_ERR_NOMEM;
  }
}

extern "C" int bcir_diff_empty(const bcir_diff *d) {
  return !d || !(d->n_moved || d->n_reselected || d->n_repriced || d->n_relaid || d->n_added || d->n_removed);
}
