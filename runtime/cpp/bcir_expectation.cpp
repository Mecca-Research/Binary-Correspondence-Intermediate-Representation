//===- bcir_expectation.cpp - expected cost of a Markov program (the C++ twin of bcir/kbcir/expectation.py) ---===//
//
// PORT-6 (bcir_expectation.h). `MarkovProgram`, `expected_visits`, `expected_cost` and `loop_trips` step for step.
// The states are the names the edges, the entry and the exit give, sorted as the oracle sorts strings; the edges are
// checked in the oracle's (source, target) order, the reachable states in name order, and the trapped states are the
// reachable ones the exit cannot be reached from, in name order. The solve is the oracle's Gauss-Jordan elimination,
// its pivot the first row at or below the column whose entry is nonzero. Every rational is exact and reduced; an
// operation whose result leaves 64 bits stops the solve with BCIR_EX_ERR_RANGE. The containers draw from one arena over
// the caller's allocator (bcir_solver.hpp), and the C entry points catch what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_expectation.h"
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

// --- exact rationals in 64 bits: a sticky flag records the first result that does not fit ----------------------------

struct Q { int64_t n = 0, d = 1; };

int64_t gcd(int64_t a, int64_t b) {
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  while (b) { int64_t t = a % b; a = b; b = t; }
  return a;
}

struct Arith {
  bool ok = true;
  Q make(int64_t n, int64_t d) {  // d nonzero
    if (n == INT64_MIN || d == INT64_MIN) { ok = false; return {}; }
    if (d < 0) n = -n, d = -d;
    int64_t g = gcd(n, d);
    return g ? Q{n / g, d / g} : Q{0, 1};
  }
  int64_t mul(int64_t a, int64_t b) {
    int64_t r = 0;
    if (__builtin_mul_overflow(a, b, &r)) ok = false;
    return r;
  }
  int64_t add(int64_t a, int64_t b) {
    int64_t r = 0;
    if (__builtin_add_overflow(a, b, &r)) ok = false;
    return r;
  }
  Q plus(Q x, Q y) {
    if (!ok) return {};
    int64_t g = gcd(x.d, y.d);
    int64_t n = add(mul(x.n, y.d / g), mul(y.n, x.d / g)), d = mul(x.d / g, y.d);
    return ok ? make(n, d) : Q{};
  }
  Q neg(Q x) {
    if (x.n == INT64_MIN) ok = false;
    return ok ? Q{-x.n, x.d} : Q{};
  }
  Q minus(Q x, Q y) { return plus(x, neg(y)); }
  Q times(Q x, Q y) {
    if (!ok) return {};
    int64_t g1 = gcd(x.n, y.d), g2 = gcd(y.n, x.d);
    if (!g1) g1 = 1;
    if (!g2) g2 = 1;
    int64_t n = mul(x.n / g1, y.n / g2), d = mul(x.d / g2, y.d / g1);
    return ok ? make(n, d) : Q{};
  }
  Q inverse(Q x) { return x.n ? make(x.d, x.n) : (ok = false, Q{}); }
};

bool zero(Q x) { return x.n == 0; }
bool equal(Q x, Q y) { return x.n == y.n && x.d == y.d; }

// --- the program ----------------------------------------------------------------------------------------------------

struct Edge { size_t src, dst; Q p; int64_t cost; };

struct Program {
  explicit Program(std::pmr::memory_resource *m) : names(m), edges(m), first(m) {}
  pvec<const char *> names;  // sorted, distinct
  pvec<Edge> edges;          // in (source, target) order
  pvec<size_t> first;        // first[s]: the first of s's out edges; first[s + 1] the end
  size_t entry = 0, exit = 0;
};

bool name_less(const char *a, const char *b) { return std::strcmp(a, b) < 0; }  // bytes as unsigned: code point order

size_t index_of(const Program &g, const char *name) {
  return static_cast<size_t>(std::lower_bound(g.names.begin(), g.names.end(), name, name_less) - g.names.begin());
}

bcir_ex_status read(const bcir_ex_program &in, Program &g) {
  for (size_t k = 0; k < in.n_edges; k++) {
    g.names.push_back(in.edges[k].src);
    g.names.push_back(in.edges[k].dst);
  }
  g.names.push_back(in.entry);
  g.names.push_back(in.exit);
  std::sort(g.names.begin(), g.names.end(), name_less);
  g.names.erase(std::unique(g.names.begin(), g.names.end(), [](const char *a, const char *b) { return !std::strcmp(a, b); }),
                g.names.end());
  g.entry = index_of(g, in.entry);
  g.exit = index_of(g, in.exit);
  Arith q;
  for (size_t k = 0; k < in.n_edges; k++) {
    const bcir_ex_edge &e = in.edges[k];
    if (e.p.den == 0) return BCIR_EX_ERR_INVALID;
    Q p = q.make(e.p.num, e.p.den);
    if (!q.ok) return BCIR_EX_ERR_RANGE;
    g.edges.push_back({index_of(g, e.src), index_of(g, e.dst), p, e.cost});
  }
  std::sort(g.edges.begin(), g.edges.end(),
            [](const Edge &x, const Edge &y) { return x.src != y.src ? x.src < y.src : x.dst < y.dst; });
  for (size_t k = 1; k < g.edges.size(); k++)
    if (g.edges[k].src == g.edges[k - 1].src && g.edges[k].dst == g.edges[k - 1].dst) return BCIR_EX_ERR_INVALID;
  // the oracle's __post_init__: each edge in order, then every reachable state's total
  for (const Edge &e : g.edges) {
    if (e.p.n < 0 || e.p.n > e.p.d) return BCIR_EX_ERR_PROBABILITY;
    if (e.cost < 0) return BCIR_EX_ERR_PROBABILITY;
    if (e.src == g.exit) return BCIR_EX_ERR_PROBABILITY;
  }
  g.first.assign(g.names.size() + 1, 0);
  for (const Edge &e : g.edges) g.first[e.src + 1]++;
  for (size_t s = 0; s < g.names.size(); s++) g.first[s + 1] += g.first[s];
  return BCIR_EX_OK;
}

// The states the entry reaches through edges taken with positive probability, as a flag per state.
pvec<char> reachable(const Program &g, std::pmr::memory_resource *mem) {
  pvec<char> seen(g.names.size(), 0, mem);
  pvec<size_t> stack(mem);
  seen[g.entry] = 1;
  stack.push_back(g.entry);
  while (!stack.empty()) {
    size_t s = stack.back();
    stack.pop_back();
    for (size_t k = g.first[s]; k < g.first[s + 1]; k++)
      if (!zero(g.edges[k].p) && !seen[g.edges[k].dst]) seen[g.edges[k].dst] = 1, stack.push_back(g.edges[k].dst);
  }
  return seen;
}

bcir_ex_status expected(const bcir_ex_program &in, std::pmr::memory_resource *mem, bcir_ex_result &out) {
  Program g(mem);
  if (bcir_ex_status s = read(in, g); s != BCIR_EX_OK) return s;
  pvec<char> reach = reachable(g, mem);
  Arith q;
  for (size_t s = 0; s < g.names.size(); s++) {  // every reachable state but the exit leaves with mass exactly 1
    if (!reach[s] || s == g.exit) continue;
    Q total{0, 1};
    for (size_t k = g.first[s]; k < g.first[s + 1]; k++) total = q.plus(total, g.edges[k].p);
    if (!q.ok) return BCIR_EX_ERR_RANGE;
    if (!equal(total, Q{1, 1})) return BCIR_EX_ERR_PROBABILITY;
  }
  // transient(): the reachable states the exit is reached from, the others trapped
  pvec<char> exits(g.names.size(), 0, mem);
  {
    pvec<pvec<size_t>> into(g.names.size(), mem);
    for (const Edge &e : g.edges)
      if (reach[e.src] && !zero(e.p)) into[e.dst].push_back(e.src);
    pvec<size_t> stack(mem);
    if (reach[g.exit]) exits[g.exit] = 1, stack.push_back(g.exit);
    while (!stack.empty()) {
      size_t s = stack.back();
      stack.pop_back();
      for (size_t r : into[s])
        if (!exits[r]) exits[r] = 1, stack.push_back(r);
    }
  }
  pvec<size_t> trapped(mem), states(mem);
  for (size_t s = 0; s < g.names.size(); s++) {
    if (!reach[s]) continue;
    if (!exits[s]) trapped.push_back(s);
    else if (s != g.exit) states.push_back(s);
  }
  if (!trapped.empty()) {
    out.n_trapped = trapped.size();
    if (trapped.size() > out.cap_trapped || !out.trapped) return BCIR_EX_ERR_NONTERMINATING;  // the count alone
    for (size_t k = 0; k < trapped.size(); k++) out.trapped[k] = g.names[trapped[k]];
    return BCIR_EX_ERR_NONTERMINATING;
  }
  // (I - Q^T) v = e_entry, by Gauss-Jordan elimination
  const size_t n = states.size();
  pvec<size_t> index(g.names.size(), SIZE_MAX, mem);
  for (size_t i = 0; i < n; i++) index[states[i]] = i;
  pvec<Q> a(n * (n + 1), Q{0, 1}, mem);  // [row * (n + 1) + col], the right-hand side last
  auto at = [&](size_t r, size_t c) -> Q & { return a[r * (n + 1) + c]; };
  for (size_t i = 0; i < n; i++) at(i, i) = {1, 1};
  for (size_t i = 0; i < n; i++) {
    const size_t s = states[i];
    for (size_t k = g.first[s]; k < g.first[s + 1]; k++)
      if (index[g.edges[k].dst] != SIZE_MAX) {
        Q &m = at(index[g.edges[k].dst], i);
        m = q.minus(m, g.edges[k].p);
      }
    at(i, n) = {s == g.entry ? 1 : 0, 1};
  }
  for (size_t col = 0; col < n && q.ok; col++) {
    size_t pivot = col;
    while (pivot < n && zero(at(pivot, col))) pivot++;
    if (pivot == n) return BCIR_EX_ERR_INVALID;  // singular: unreachable once every state reaches the exit
    for (size_t c = 0; c <= n; c++) std::swap(at(col, c), at(pivot, c));
    const Q inv = q.inverse(at(col, col));
    for (size_t c = 0; c <= n; c++) at(col, c) = q.times(at(col, c), inv);
    for (size_t r = 0; r < n; r++) {
      if (r == col || zero(at(r, col))) continue;
      const Q factor = at(r, col);
      for (size_t c = 0; c <= n; c++) at(r, c) = q.minus(at(r, c), q.times(factor, at(col, c)));
    }
  }
  if (!q.ok) return BCIR_EX_ERR_RANGE;
  // the mean: each transient state's visits times the mean cost of leaving it once
  Q cost{0, 1};
  for (size_t i = 0; i < n; i++) {
    const size_t s = states[i];
    Q leave{0, 1};
    for (size_t k = g.first[s]; k < g.first[s + 1]; k++) leave = q.plus(leave, q.times(g.edges[k].p, Q{g.edges[k].cost, 1}));
    cost = q.plus(cost, q.times(at(i, n), leave));
  }
  if (!q.ok) return BCIR_EX_ERR_RANGE;
  out.n_visits = n;
  if (n > out.cap_visits || (n && !out.visits)) return BCIR_EX_ERR_CAPACITY;
  for (size_t i = 0; i < n; i++) out.visits[i] = {g.names[states[i]], {at(i, n).n, at(i, n).d}};
  out.cost = {cost.n, cost.d};
  return BCIR_EX_OK;
}

}  // namespace

extern "C" bcir_ex_status bcir_ex_expected(const bcir_ex_program *program, const bcir_host_allocator *allocator,
                                           bcir_ex_result *result) {
  if (!program || !result || !program->entry || !program->exit) return BCIR_EX_ERR_INVALID;
  if (program->n_edges && !program->edges) return BCIR_EX_ERR_INVALID;
  for (size_t k = 0; k < program->n_edges; k++)
    if (!program->edges[k].src || !program->edges[k].dst) return BCIR_EX_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_EX_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the solve's one release point
    bcir_ex_result r = *result;
    r.n_visits = r.n_trapped = 0;
    bcir_ex_status s = expected(*program, &arena, r);
    if (s == BCIR_EX_OK || s == BCIR_EX_ERR_NONTERMINATING || s == BCIR_EX_ERR_CAPACITY) {
      result->n_visits = r.n_visits, result->n_trapped = r.n_trapped;
      if (s == BCIR_EX_OK) result->cost = r.cost;
    }
    return s;
  } catch (const std::bad_alloc &) {
    return BCIR_EX_ERR_NOMEM;
  }
}

extern "C" bcir_ex_status bcir_ex_loop_trips(bcir_ex_ratio p_continue, int64_t max_trips, bcir_ex_ratio *trips) {
  if (!trips || p_continue.den == 0) return BCIR_EX_ERR_INVALID;
  Arith a;
  const Q qv = a.make(p_continue.num, p_continue.den);
  if (!a.ok) return BCIR_EX_ERR_RANGE;
  if (qv.n < 0 || qv.n > qv.d) return BCIR_EX_ERR_PROBABILITY;
  if (max_trips < 0) return BCIR_EX_ERR_PROBABILITY;  // a loop runs its body at least once
  const bool one = qv.n == qv.d;
  Q out{};
  if (max_trips > 0) {
    if (one) {
      out = {max_trips, 1};
    } else {  // (1 - q^N) / (1 - q)
      Q power{1, 1};
      for (int64_t k = 0; k < max_trips && a.ok; k++) {
        power = a.times(power, qv);
        if (zero(power)) break;
      }
      out = a.times(a.minus(Q{1, 1}, power), a.inverse(a.minus(Q{1, 1}, qv)));
    }
  } else {
    if (one) return BCIR_EX_ERR_NONTERMINATING;
    out = a.inverse(a.minus(Q{1, 1}, qv));
  }
  if (!a.ok) return BCIR_EX_ERR_RANGE;
  *trips = {out.n, out.d};
  return BCIR_EX_OK;
}
