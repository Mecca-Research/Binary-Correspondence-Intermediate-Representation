//===- bcir_dispatch.cpp - the dispatch law and the value of optimization (PORT-6, gem.dispatch) -------------===//
//
// The oracle's `bcir/gem/dispatch.py` step for step behind `bcir_dispatch.h`: the table over a request (`dispatch`),
// the value law that prices a proof-rail search (`priced_budget`, `dispatch_by_value`, `_priced_out`) and the census
// law a learned ranker is held to (`ranked`). The reasons are the oracle's sentences, character for character. Where
// the oracle's integers pass 64 bits -- an incumbent's gap, `executions x gap`, `executions x gap x den / num` -- the
// arithmetic is two 64-bit words, exact; it never rounds and never wraps. Only `ranked` allocates, from one phase
// arena over the caller's allocator (bcir_solver.hpp), and its entry point catches what the standard library may
// throw.
//===----------------------------------------------------------------------===//
#include "bcir_dispatch.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <new>
#include <string_view>

#include "bcir_solver.hpp"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

// The oracle's SOLVERS, by (kind, rail); a null solver is a pair the table lacks (only the measured rail has gaps).
struct Entry { const char *solver, *units; };
constexpr Entry kSolvers[5][3] = {
    {{"optimize", "relaxations"}, {"optimize", "relaxations"}, {"measured_best", "samples"}},
    {{"schedule_eft", "placements"}, {"exact_schedule", "expansions"}, {nullptr, nullptr}},
    {{"first_fit_layout", "placements"}, {"exact_layout", "candidate placements"}, {nullptr, nullptr}},
    {{"optimize_scheduled", "trials"}, {"exact_selection", "assignments"}, {"measured_best", "samples"}},
    {{"sequential_plan", "placements"}, {"joint_optimum", "nodes"}, {nullptr, nullptr}},
};
constexpr const char *kKinds[5] = {"path", "schedule", "memory", "selection", "joint"};

// The oracle's BOUNDED_SIZE.
constexpr int64_t kBounded[5] = {int64_t{1} << 62, 64, 512, 12, 4};

// An unsigned integer of two words: what the oracle's unbounded products need here, no more.
struct U128 { uint64_t hi = 0, lo = 0; };

U128 mul64(uint64_t a, uint64_t b) {
  const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
  const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
  return {p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (mid << 32) | (p00 & 0xFFFFFFFFu)};
}

// a * b, or false when it leaves two words.
bool mul(U128 a, uint64_t b, U128 &out) {
  const U128 low = mul64(a.lo, b), high = mul64(a.hi, b);
  if (high.hi != 0) return false;
  uint64_t hi = 0;
  if (__builtin_add_overflow(low.hi, high.lo, &hi)) return false;
  out = {hi, low.lo};
  return true;
}

// a / d and a % d, for 0 < d < 2^63: the remainder stays below 2^63, so each shift of it fits one word.
U128 divmod(U128 a, uint64_t d, uint64_t &rem) {
  U128 q{a.hi / d, 0};
  uint64_t r = a.hi % d;
  for (int bit = 63; bit >= 0; bit--) {
    r = (r << 1) | ((a.lo >> bit) & 1u);
    if (r >= d) {
      r -= d;
      q.lo |= uint64_t{1} << bit;
    }
  }
  rem = r;
  return q;
}

int64_t gcd64(int64_t a, int64_t b) {
  while (b) {
    const int64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

// A reason under construction: the oracle's f-strings, appended a part at a time. Every reason the law writes is
// shorter than BCIR_DP_REASON_MAX (test_dispatch.cpp holds the longest to it), and the buffer is twice that.
struct Text {
  char buf[2 * BCIR_DP_REASON_MAX];
  size_t n = 0;
  Text &s(const char *t) {
    const size_t k = std::strlen(t);
    if (n + k < sizeof buf) std::memcpy(buf + n, t, k), n += k;
    buf[n] = '\0';
    return *this;
  }
  Text &i(int64_t v) {
    char t[24];
    std::snprintf(t, sizeof t, "%" PRId64, v);
    return s(t);
  }
  Text &u(U128 v) {
    char t[48];
    size_t k = sizeof t - 1;
    t[k] = '\0';
    do {
      uint64_t digit = 0;
      v = divmod(v, 10, digit);
      t[--k] = static_cast<char>('0' + digit);
    } while (v.hi || v.lo);
    return s(t + k);
  }
  // str(price): a Fraction prints "num/den", an integral one "num".
  Text &price(int64_t num, int64_t den) {
    i(num);
    if (den != 1) s("/").i(den);
    return *this;
  }
};

bool request_ok(const bcir_dp_request *r) {
  return r && r->kind >= 0 && r->kind < 5 && r->requested >= 1 && r->requested <= 4 && r->size >= 0 &&
         r->budget >= 0 && (!r->workload || r->workload[0] != '\0') && r->evidence >= 0;
}

// The value reduced, or false when it is not one (`OptimizationValue`'s ValueError).
bool value_ok(const bcir_dp_value *v, int64_t &num, int64_t &den) {
  if (!v || v->executions < 0 || v->price_num < 1 || v->price_den < 1) return false;
  const int64_t g = gcd64(v->price_num, v->price_den);
  num = v->price_num / g;
  den = v->price_den / g;
  return true;
}

struct Decision {
  int kind = 0;
  int64_t size = 0;
  int requested = 0;
  int64_t budget = 0;
  int rail = 0;
  Entry entry{};
  int expected = 0;
  Text reason;
};

Decision made(const bcir_dp_request &r, int64_t budget, int rail, Entry e, int expected) {
  Decision d;
  d.kind = r.kind;
  d.size = r.size;
  d.requested = r.requested;
  d.budget = budget;
  d.rail = rail;
  d.entry = e;
  d.expected = expected;
  return d;
}

// `dispatch`, for a request already checked.
Decision law(const bcir_dp_request &r) {
  const Entry fast = kSolvers[r.kind][BCIR_DP_FAST], proof = kSolvers[r.kind][BCIR_DP_PROOF];
  if (r.requested == 4) {
    Decision d = made(r, r.budget, BCIR_DP_FAST, fast, 4);
    d.reason.s("a heuristic incumbent was asked for: the fast rail places once");
    return d;
  }
  if (r.budget == 0) {
    Decision d = made(r, 0, BCIR_DP_FAST, fast, 4);
    d.reason.s("no work budget was granted: the fast rail places once and no bound is searched");
    return d;
  }
  if (r.requested == 3) {
    const Entry measured = kSolvers[r.kind][BCIR_DP_MEASURED];
    Decision d = made(r, r.budget, BCIR_DP_FAST, fast, 4);
    if (!r.workload) {
      d.reason.s("a measured-best claim ranges over the workload component W (G13) and none was declared: the fast "
                 "rail places once");
    } else if (!measured.solver) {
      d.reason.s("the measured rail ranks whole plans and a ")
          .s(kKinds[r.kind])
          .s(" region is not one (no measured solver): the fast rail places once");
    } else if (r.evidence == 0) {
      d.reason.s("the corpus holds no measured plan for this (program, target, workload): the fast rail places once");
    } else {
      d = made(r, r.budget, BCIR_DP_MEASURED, measured, 3);
      d.reason.s("the measured rail ranks the census by the corpus's ")
          .i(r.evidence)
          .s(" measured plans for this scope; TMSAO-3 is granted only under the two-target rule (attested silicon on "
             "two materially different targets with counters), TMSAO-4 with the reason otherwise");
    }
    return d;
  }
  if (r.size <= kBounded[r.kind]) {
    Decision d = made(r, r.budget, BCIR_DP_PROOF, proof, 1);
    const char *unit = std::strrchr(proof.units, ' ');  // proof_units.split()[-1]
    d.reason.s("the proof rail is expected to close at ")
        .i(r.size)
        .s(" <= ")
        .i(kBounded[r.kind])
        .s(" ")
        .s(unit ? unit + 1 : proof.units)
        .s(" within the budget");
    return d;
  }
  Decision d = made(r, r.budget, BCIR_DP_PROOF, proof, 2);
  d.reason.s("the proof rail is bounded by its budget above ")
      .i(kBounded[r.kind])
      .s(": expect a budget stop with an explicit gap");
  return d;
}

bcir_dp_status emit(const Decision &d, bcir_dp_decision *out) {
  if (d.reason.n >= out->cap_reason || !out->reason) {
    out->n_reason = d.reason.n;
    return BCIR_DP_ERR_CAPACITY;
  }
  out->kind = d.kind;
  out->size = d.size;
  out->requested = d.requested;
  out->budget = d.budget;
  out->rail = d.rail;
  out->solver = d.entry.solver;
  out->units = d.entry.units;
  out->expected = d.expected;
  std::memcpy(out->reason, d.reason.buf, d.reason.n + 1);
  out->n_reason = d.reason.n;
  return BCIR_DP_OK;
}

// The whole work units a gap repays: executions x gap x den / num, floored; `huge` when past INT64_MAX (it is then
// past every budget a request can carry).
int64_t affordable(int64_t executions, uint64_t gap, int64_t num, int64_t den, bool &huge) {
  huge = false;
  U128 p = mul64(static_cast<uint64_t>(executions), gap);
  if (!mul(p, static_cast<uint64_t>(den), p)) {
    huge = true;  // at least 2^128 / num > 2^65
    return INT64_MAX;
  }
  uint64_t rem = 0;
  const U128 q = divmod(p, static_cast<uint64_t>(num), rem);
  if (q.hi || q.lo > static_cast<uint64_t>(INT64_MAX)) {
    huge = true;
    return INT64_MAX;
  }
  return static_cast<int64_t>(q.lo);
}

int64_t priced(int64_t requested, uint64_t gap, int64_t executions, int64_t num, int64_t den) {
  if (gap == 0) return 0;
  bool huge = false;
  const int64_t a = affordable(executions, gap, num, den, huge);
  return huge ? requested : std::min(requested, a);
}

}  // namespace

extern "C" bcir_dp_status bcir_dp_dispatch(const bcir_dp_request *request, bcir_dp_decision *decision) {
  if (!decision || !request_ok(request)) return BCIR_DP_ERR_INVALID;
  return emit(law(*request), decision);
}

extern "C" bcir_dp_status bcir_dp_priced_budget(int64_t requested, int64_t incumbent, int64_t lower_bound,
                                                const bcir_dp_value *value, int64_t *budget) {
  int64_t num = 0, den = 0;
  if (!budget || !value_ok(value, num, den)) return BCIR_DP_ERR_INVALID;
  if (lower_bound > incumbent) return BCIR_DP_ERR_UNSOUND;
  const uint64_t gap = static_cast<uint64_t>(incumbent) - static_cast<uint64_t>(lower_bound);
  *budget = priced(requested, gap, value->executions, num, den);
  return BCIR_DP_OK;
}

extern "C" bcir_dp_status bcir_dp_dispatch_by_value(const bcir_dp_request *request, int64_t incumbent,
                                                    int64_t lower_bound, const bcir_dp_value *value,
                                                    bcir_dp_decision *decision) {
  int64_t num = 0, den = 0;
  if (!decision || !request_ok(request) || !value_ok(value, num, den)) return BCIR_DP_ERR_INVALID;
  const bcir_dp_request &r = *request;
  const Decision base = law(r);
  if (base.rail != BCIR_DP_PROOF) return emit(base, decision);
  if (lower_bound > incumbent) return BCIR_DP_ERR_UNSOUND;
  const uint64_t gap = static_cast<uint64_t>(incumbent) - static_cast<uint64_t>(lower_bound);
  const int64_t budget = priced(r.budget, gap, value->executions, num, den);
  const Entry fast = kSolvers[r.kind][BCIR_DP_FAST];
  if (gap == 0) {
    Decision d = made(r, 0, BCIR_DP_FAST, fast, 1);
    d.reason.s("the fast rail's incumbent ").i(incumbent).s(" meets the lower bound: it is optimal and no search is "
                                                             "priced");
    return emit(d, decision);
  }
  if (budget == 0) {
    Decision d = made(r, 0, BCIR_DP_FAST, fast, 2);
    d.reason.s("a gap of ")
        .u({0, gap})
        .s(" over ")
        .i(value->executions)
        .s(" executions repays ")
        .u(mul64(static_cast<uint64_t>(value->executions), gap))
        .s(" cost units, less than one work unit at ")
        .price(num, den)
        .s(": no search is priced and the gap is stated");
    return emit(d, decision);
  }
  bcir_dp_request at = r;
  at.budget = budget;
  Decision d = law(at);
  d.reason.s("; the budget is priced by value: min(")
      .i(r.budget)
      .s(", ")
      .i(value->executions)
      .s(" x ")
      .u({0, gap})
      .s(" / ")
      .price(num, den)
      .s(") = ")
      .i(budget)
      .s(" ")
      .s(d.entry.units);
  return emit(d, decision);
}

extern "C" bcir_dp_status bcir_dp_priced_out(const bcir_dp_decision *decision, int *stop, int *granted) {
  if (!decision || !stop || !granted || decision->expected < 1 || decision->expected > 4) return BCIR_DP_ERR_INVALID;
  if (decision->expected == 1) {
    *stop = BCIR_DP_STOP_OPTIMAL;
    *granted = 1;
  } else if (decision->expected == 2) {
    *stop = BCIR_DP_STOP_VALUE;
    *granted = 2;
  } else {
    *stop = BCIR_DP_STOP_HEURISTIC;
    *granted = 4;
  }
  return BCIR_DP_OK;
}

namespace {

bool members_ok(const bcir_dp_member *m, size_t n) {
  if (n && !m) return false;
  for (size_t k = 0; k < n; k++)
    if (m[k].size && !m[k].bytes) return false;
  return true;
}

std::string_view view(const bcir_dp_member &m) { return {m.size ? m.bytes : "", m.size}; }

bcir_dp_status census(const bcir_dp_member *census, size_t n, const bcir_dp_member *order, size_t m,
                      std::pmr::memory_resource *mem, bcir_dp_census_error &error) {
  // the oracle's test: equal lengths and equal sorted members
  pvec<std::string_view> a(mem), b(mem);
  a.reserve(n);
  b.reserve(m);
  for (size_t k = 0; k < n; k++) a.push_back(view(census[k]));
  for (size_t k = 0; k < m; k++) b.push_back(view(order[k]));
  pvec<std::string_view> sa(a, mem), sb(b, mem);
  std::sort(sa.begin(), sa.end());
  std::sort(sb.begin(), sb.end());
  if (n == m && sa == sb) return BCIR_DP_OK;
  // its message: the members the order lacks, then the ones the census lacks, each by membership, in its own order
  auto in = [](const pvec<std::string_view> &sorted, std::string_view x) {
    return std::binary_search(sorted.begin(), sorted.end(), x);
  };
  pvec<size_t> removed(mem), added(mem);
  for (size_t k = 0; k < n; k++)
    if (!in(sb, a[k])) removed.push_back(k);
  for (size_t k = 0; k < m; k++)
    if (!in(sa, b[k])) added.push_back(k);
  error.n_removed = removed.size();
  error.n_added = added.size();
  if (removed.size() > error.cap_removed || added.size() > error.cap_added ||
      (!removed.empty() && !error.removed) || (!added.empty() && !error.added))
    return BCIR_DP_ERR_CAPACITY;
  std::copy(removed.begin(), removed.end(), error.removed);
  std::copy(added.begin(), added.end(), error.added);
  return BCIR_DP_ERR_CENSUS;
}

}  // namespace

extern "C" bcir_dp_status bcir_dp_ranked(const bcir_dp_member *census_, size_t n, const bcir_dp_member *order,
                                         size_t m, const bcir_host_allocator *allocator, bcir_dp_census_error *error) {
  if (!error || !members_ok(census_, n) || (!order && m) || !members_ok(order, m)) return BCIR_DP_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_DP_ERR_INVALID;
  if (!order) return BCIR_DP_OK;  // no ranker: the census in its own order
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the check's one release point
    bcir_dp_census_error found = *error;
    const bcir_dp_status s = census(census_, n, order, m, &arena, found);
    if (s != BCIR_DP_OK) {
      error->n_removed = found.n_removed;
      error->n_added = found.n_added;
    }
    return s;
  } catch (const std::bad_alloc &) {
    return BCIR_DP_ERR_NOMEM;
  }
}
