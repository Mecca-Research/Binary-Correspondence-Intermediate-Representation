//===- bcir_dataflow.cpp - SDF and timed-event regions (the C++ twin of bcir/kbcir/dataflow.py) ---===//
//
// PORT-6 (bcir_dataflow.h). `sdf_model` and `timed_model` step for step. The region's ports are read as `_channels`
// reads them, every malformation a `rate`; the balance equations are solved over every connected component before any
// is scaled, so an inconsistency anywhere is found as the oracle finds it, and a repetition vector past 64 bits is
// known to be past the budget (its first actor's entry is the denominators' least common multiple). The liveness run
// is the oracle's round robin. The timed graph is the oracle's nodes, relays and matrices; its zero-token closure and
// max-plus product give the same values in any topological order, and Karp's theorem runs over the nodes sorted by the
// oracle's names and the edges in the oracle's order, so the parent each tie keeps, and the critical cycle walked back
// from it, are the oracle's. The containers draw from one arena over the caller's allocator (bcir_solver.hpp).
//===----------------------------------------------------------------------===//
#include "bcir_dataflow.h"
#include "bcir_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory_resource>
#include <new>
#include <string>

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

constexpr int64_t kRate = int64_t{1} << 40;     // a rate's or an initial count's bound
constexpr int64_t kLatency = int64_t{1} << 30;  // a latency's magnitude's bound
constexpr int64_t kPart = int64_t{1} << 62;     // a balance ratio's parts' bound
constexpr int64_t kNone = INT64_MIN;            // the max-plus zero: no path

int64_t gcd(int64_t a, int64_t b) {  // of non-negatives
  while (b) { int64_t t = a % b; a = b; b = t; }
  return a;
}

struct Ratio { int64_t num, den; };  // positive, reduced

Ratio reduced(int64_t num, int64_t den) {
  int64_t g = gcd(num, den);
  return {num / g, den / g};
}

// x * (n / d) for positive reduced x and n / d, or false past kPart.
bool times(Ratio x, Ratio y, Ratio &out) {
  int64_t g1 = gcd(x.num, y.den), g2 = gcd(y.num, x.den);
  int64_t num = 0, den = 0;
  if (__builtin_mul_overflow(x.num / g1, y.num / g2, &num) || __builtin_mul_overflow(x.den / g2, y.den / g1, &den))
    return false;
  if (num >= kPart || den >= kPart) return false;
  out = {num, den};
  return true;
}

// The region's channels, as `_channels` makes them.
struct Channel {
  int64_t rid;
  size_t producer, consumer;  // actor positions
  const int64_t *produce, *consume;
  size_t phases;
  int64_t initial;
};

struct Sdf {
  explicit Sdf(std::pmr::memory_resource *m) : phases(m), repetition(m), firings(m), channels(m), schedule(m), buffer(m) {}
  pvec<int64_t> phases, repetition, firings;
  pvec<Channel> channels;
  pvec<int64_t> schedule;
  pvec<int64_t> buffer;  // per channel
};

bool well_formed(const bcir_df_actor *a, size_t n) {
  if (n && !a) return false;
  for (size_t i = 0; i < n; i++) {
    const bcir_df_actor &x = a[i];
    if ((x.n_reads && !x.reads) || (x.n_writes && !x.writes) || (x.n_consume && !x.consume) ||
        (x.n_produce && !x.produce) || (x.n_initial && !x.initial))
      return false;
    for (size_t k = 0; k < x.n_consume; k++)
      if (x.consume[k].n_rates && !x.consume[k].rates) return false;
    for (size_t k = 0; k < x.n_produce; k++)
      if (x.produce[k].n_rates && !x.produce[k].rates) return false;
  }
  return true;
}

bool names(const int64_t *list, size_t n, int64_t rid) { return std::find(list, list + n, rid) != list + n; }

// `_rates` over one side's ports: each a non-empty list of non-negative rates, no resource twice.
bool ports_ok(const bcir_df_port *ports, size_t n) {
  for (size_t k = 0; k < n; k++) {
    if (ports[k].n_rates == 0) return false;
    for (size_t r = 0; r < ports[k].n_rates; r++)
      if (ports[k].rates[r] < 0) return false;
    for (size_t j = 0; j < k; j++)
      if (ports[j].rid == ports[k].rid) return false;
  }
  return true;
}

bcir_df_status sdf(const bcir_df_actor *a, size_t n, std::pmr::memory_resource *mem, Sdf &out) {
  {  // an actor id twice is no region the oracle's dictionaries can hold
    pvec<int64_t> ids(mem);
    for (size_t i = 0; i < n; i++) ids.push_back(a[i].id);
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) return BCIR_DF_ERR_INVALID;
  }
  // _channels: every malformation is `rate`, and all of them come before an open stream
  struct End { size_t actor; const bcir_df_port *port; };
  std::pmr::map<int64_t, End> producers(mem), consumers(mem);
  std::pmr::map<int64_t, int64_t> initial(mem);
  bool rate = false;
  out.phases.assign(n, 0);
  for (size_t i = 0; i < n && !rate; i++) {
    const bcir_df_actor &x = a[i];
    if (!ports_ok(x.consume, x.n_consume) || !ports_ok(x.produce, x.n_produce)) { rate = true; break; }
    size_t length = 0;
    bool any = false, same = true;
    for (int side = 0; side < 2; side++)
      for (size_t k = 0; k < (side ? x.n_produce : x.n_consume); k++) {
        size_t len = (side ? x.produce : x.consume)[k].n_rates;
        if (any && len != length) same = false;
        length = len, any = true;
      }
    if (!same || !any) { rate = true; break; }
    out.phases[i] = static_cast<int64_t>(length);
    for (size_t k = 0; k < x.n_consume && !rate; k++) {
      const bcir_df_port &p = x.consume[k];
      if (!names(x.reads, x.n_reads, p.rid) || consumers.count(p.rid)) rate = true;
      else consumers.emplace(p.rid, End{i, &p});
    }
    for (size_t k = 0; k < x.n_produce && !rate; k++) {
      const bcir_df_port &p = x.produce[k];
      if (!names(x.writes, x.n_writes, p.rid) || producers.count(p.rid)) rate = true;
      else producers.emplace(p.rid, End{i, &p});
    }
    for (size_t k = 0; k < x.n_initial && !rate; k++) {
      const bcir_df_initial &t = x.initial[k];
      bool produced = false;
      for (size_t j = 0; j < x.n_produce; j++) produced = produced || x.produce[j].rid == t.rid;
      if (!produced || t.tokens < 0 || initial.count(t.rid)) rate = true;
      else initial.emplace(t.rid, t.tokens);
    }
  }
  if (rate) return BCIR_DF_ERR_RATE;
  // a FIFO with one end in the region: produced and never consumed, or consumed and never produced
  for (const auto &[rid, p] : producers)
    if (!consumers.count(rid)) return BCIR_DF_ERR_OPEN_STREAM;
  for (const auto &[rid, c] : consumers)
    if (!producers.count(rid)) return BCIR_DF_ERR_OPEN_STREAM;
  for (const auto &[rid, p] : producers) {
    const End &c = consumers.at(rid);
    auto it = initial.find(rid);
    out.channels.push_back({rid, p.actor, c.actor, p.port->rates, c.port->rates, p.port->n_rates,
                            it == initial.end() ? 0 : it->second});
  }
  // a FIFO moving no token per cycle on one side has no balance; then the magnitudes this file holds in 64 bits
  pvec<Ratio> ratio(mem);
  bool range = false;
  for (const Channel &ch : out.channels) {
    int64_t p = 0, c = 0;
    const size_t pn = static_cast<size_t>(out.phases[ch.producer]), cn = static_cast<size_t>(out.phases[ch.consumer]);
    for (size_t k = 0; k < pn; k++) {
      if (ch.produce[k] >= kRate || __builtin_add_overflow(p, ch.produce[k], &p) || p >= kPart) range = true;
    }
    for (size_t k = 0; k < cn; k++) {
      if (ch.consume[k] >= kRate || __builtin_add_overflow(c, ch.consume[k], &c) || c >= kPart) range = true;
    }
    if (!range && (p == 0 || c == 0)) return BCIR_DF_ERR_RATE;
    if (ch.initial >= kRate) range = true;
    ratio.push_back(range ? Ratio{1, 1} : reduced(p, c));  // q[consumer] = q[producer] * P / C
  }
  if (range) {
    // the oracle's own refusal may still come first: a FIFO with no tokens a cycle on one side
    for (const Channel &ch : out.channels) {
      bool p0 = true, c0 = true;
      for (size_t k = 0; k < static_cast<size_t>(out.phases[ch.producer]); k++) p0 = p0 && ch.produce[k] == 0;
      for (size_t k = 0; k < static_cast<size_t>(out.phases[ch.consumer]); k++) c0 = c0 && ch.consume[k] == 0;
      if (p0 || c0) return BCIR_DF_ERR_RATE;
    }
    return BCIR_DF_ERR_RANGE;
  }
  // _repetition: every component's balance first, then each scaled
  struct Edge { size_t to; Ratio r; };
  pvec<pvec<Edge>> adjacent(n, mem);  // each inner list takes the arena by uses-allocator construction
  for (size_t k = 0; k < out.channels.size(); k++) {
    const Channel &ch = out.channels[k];
    adjacent[ch.producer].push_back({ch.consumer, ratio[k]});
    adjacent[ch.consumer].push_back({ch.producer, {ratio[k].den, ratio[k].num}});
  }
  pvec<Ratio> q(n, Ratio{0, 0}, mem);
  pvec<size_t> component(n, SIZE_MAX, mem), stack(mem);
  size_t components = 0;
  for (size_t start = 0; start < n; start++) {
    if (component[start] != SIZE_MAX) continue;
    q[start] = {1, 1};
    component[start] = components;
    stack.push_back(start);
    while (!stack.empty()) {
      size_t x = stack.back();
      stack.pop_back();
      for (const Edge &e : adjacent[x]) {
        Ratio want{};
        if (!times(q[x], e.r, want)) return BCIR_DF_ERR_RANGE;
        if (component[e.to] == SIZE_MAX) {
          q[e.to] = want, component[e.to] = components;
          stack.push_back(e.to);
        } else if (q[e.to].num != want.num || q[e.to].den != want.den) {
          return BCIR_DF_ERR_INCONSISTENT;
        }
      }
    }
    components++;
  }
  // each component's least common denominator is its first actor's entry, so a scale past 64 bits is past the budget
  pvec<int64_t> scale(components, 1, mem);
  for (size_t i = 0; i < n; i++) {
    int64_t &s = scale[component[i]];
    int64_t g = gcd(s, q[i].den);
    if (__builtin_mul_overflow(s / g, q[i].den, &s)) return BCIR_DF_ERR_BUDGET;
  }
  out.repetition.assign(n, 0);
  out.firings.assign(n, 0);
  int64_t total = 0;
  for (size_t i = 0; i < n; i++) {
    int64_t v = 0, f = 0;
    if (__builtin_mul_overflow(q[i].num, scale[component[i]] / q[i].den, &v) ||
        __builtin_mul_overflow(v, out.phases[i], &f) || __builtin_add_overflow(total, f, &total))
      return BCIR_DF_ERR_BUDGET;
    out.repetition[i] = v;
    out.firings[i] = f;
  }
  {  // the entries of a component share no factor: the smallest vector (the oracle divides by their gcd)
    pvec<int64_t> common(components, 0, mem);
    for (size_t i = 0; i < n; i++) common[component[i]] = gcd(common[component[i]], out.repetition[i]);
    total = 0;
    for (size_t i = 0; i < n; i++) {
      out.repetition[i] /= common[component[i]];
      out.firings[i] = out.repetition[i] * out.phases[i];
      total += out.firings[i];
    }
  }
  if (total > BCIR_DF_ITERATION_BUDGET) return BCIR_DF_ERR_BUDGET;
  // the round robin: each sweep fires, in declared order, each actor that can and has firings left, once
  pvec<pvec<size_t>> inputs(n, mem), outputs(n, mem);
  for (size_t k = 0; k < out.channels.size(); k++) {
    inputs[out.channels[k].consumer].push_back(k);
    outputs[out.channels[k].producer].push_back(k);
  }
  pvec<int64_t> tokens(mem);
  for (const Channel &ch : out.channels) tokens.push_back(ch.initial);
  out.buffer = tokens;
  pvec<int64_t> fired(n, 0, mem);
  out.schedule.reserve(static_cast<size_t>(total));
  int64_t remaining = total;
  while (remaining) {
    bool progressed = false;
    for (size_t i = 0; i < n; i++) {
      if (fired[i] >= out.firings[i]) continue;
      const size_t phase = static_cast<size_t>(fired[i] % out.phases[i]);
      bool ready = true;
      for (size_t k : inputs[i]) ready = ready && tokens[k] >= out.channels[k].consume[phase];
      if (!ready) continue;
      for (size_t k : inputs[i]) tokens[k] -= out.channels[k].consume[phase];
      for (size_t k : outputs[i]) {
        tokens[k] += out.channels[k].produce[phase];
        out.buffer[k] = std::max(out.buffer[k], tokens[k]);
      }
      fired[i]++;
      out.schedule.push_back(a[i].id);
      remaining--;
      progressed = true;
    }
    if (!progressed) return BCIR_DF_ERR_DEADLOCK;
  }
  for (size_t k = 0; k < out.channels.size(); k++)
    if (tokens[k] != out.channels[k].initial) return BCIR_DF_ERR_INCONSISTENT;  // balance guarantees it
  return BCIR_DF_OK;
}

// --- the timed model ---------------------------------------------------------------------------------------------------

struct Node { int kind; int64_t id, k; };

std::pmr::string name_of(const Node &v, std::pmr::memory_resource *mem) {
  char buf[64];
  if (v.kind == 0) std::snprintf(buf, sizeof buf, "a%lld", static_cast<long long>(v.id));
  else std::snprintf(buf, sizeof buf, "r%lld.%lld", static_cast<long long>(v.id), static_cast<long long>(v.k));
  return std::pmr::string(buf, mem);
}

bcir_df_status timed(const bcir_df_actor *a, size_t n, std::pmr::memory_resource *mem, bcir_df_timed &out,
                     pvec<Node> &cycle) {
  Sdf model(mem);
  if (bcir_df_status s = sdf(a, n, mem, model); s != BCIR_DF_OK) return s;
  for (size_t i = 0; i < n; i++)
    if (model.phases[i] != 1) return BCIR_DF_ERR_RATE;
  for (const Channel &ch : model.channels)
    if (ch.produce[0] != 1 || ch.consume[0] != 1) return BCIR_DF_ERR_RATE;
  for (size_t i = 0; i < n; i++)
    if (a[i].latency <= -kLatency || a[i].latency >= kLatency) return BCIR_DF_ERR_RANGE;
  // the nodes: the actors, then each channel's relays, one for every token past the first
  int64_t size64 = static_cast<int64_t>(n);
  for (const Channel &ch : model.channels)
    if (ch.initial > 1) size64 += ch.initial - 1;
  if (size64 > BCIR_DF_TIMED_LIMIT) return BCIR_DF_ERR_LIMIT;
  const size_t size = static_cast<size_t>(size64);
  pvec<Node> nodes(mem);
  pvec<int64_t> latency(mem);
  for (size_t i = 0; i < n; i++) nodes.push_back({0, a[i].id, 0}), latency.push_back(a[i].latency);
  pvec<int64_t> a0(size * size, kNone, mem), a1(size * size, kNone, mem);  // [dst * size + src]
  auto edge = [&](size_t src, size_t dst, int64_t d, int64_t w) {
    int64_t &m = (d == 0 ? a0 : a1)[dst * size + src];
    if (m == kNone || w > m) m = w;
  };
  // the channels, then the implied self-channels: an actor does not overlap its own firings
  pvec<Channel> all(model.channels, mem);
  for (size_t i = 0; i < n; i++) all.push_back({-1 - static_cast<int64_t>(i), i, i, nullptr, nullptr, 1, 1});
  for (const Channel &ch : all) {
    if (ch.initial <= 1) { edge(ch.producer, ch.consumer, ch.initial, latency[ch.producer]); continue; }
    size_t prev = ch.producer;
    for (int64_t k = 0; k < ch.initial - 1; k++) {
      nodes.push_back({1, ch.rid, k});
      latency.push_back(0);
      edge(prev, nodes.size() - 1, 1, latency[prev]);
      prev = nodes.size() - 1;
    }
    edge(prev, ch.consumer, 1, 0);
  }
  // A0*: longest paths over the zero-token edges, which must be acyclic (Kahn's order: any topological order gives
  // the oracle's values)
  pvec<size_t> indegree(size, 0, mem), order(mem);
  for (size_t v = 0; v < size; v++)
    for (size_t u = 0; u < size; u++)
      if (a0[v * size + u] != kNone) indegree[v]++;
  for (size_t v = 0; v < size; v++)
    if (!indegree[v]) order.push_back(v);
  for (size_t h = 0; h < order.size(); h++)
    for (size_t v = 0; v < size; v++)
      if (a0[v * size + order[h]] != kNone && --indegree[v] == 0) order.push_back(v);
  if (order.size() != size) return BCIR_DF_ERR_ZERO_TOKEN_CYCLE;
  pvec<int64_t> star(size * size, kNone, mem);  // [to * size + from]
  for (size_t j = 0; j < size; j++) {
    star[j * size + j] = 0;
    for (size_t u : order) {
      const int64_t su = star[u * size + j];
      if (su == kNone) continue;
      for (size_t v = 0; v < size; v++) {
        const int64_t w = a0[v * size + u];
        if (w != kNone && (star[v * size + j] == kNone || su + w > star[v * size + j])) star[v * size + j] = su + w;
      }
    }
  }
  pvec<int64_t> am(size * size, kNone, mem);  // A = A0* A1
  for (size_t i = 0; i < size; i++)
    for (size_t j = 0; j < size; j++) {
      int64_t best = kNone;
      for (size_t m = 0; m < size; m++) {
        const int64_t s = star[i * size + m], t = a1[m * size + j];
        if (s != kNone && t != kNone && (best == kNone || s + t > best)) best = s + t;
      }
      am[i * size + j] = best;
    }
  // Karp over the graph of edges nodes[j] -> nodes[i] weighted -A[i][j], the nodes sorted by name
  pvec<std::pmr::string> label(mem);
  for (const Node &v : nodes) label.push_back(name_of(v, mem));
  pvec<size_t> by(size, 0, mem), pos(size, 0, mem);
  for (size_t v = 0; v < size; v++) by[v] = v;
  std::sort(by.begin(), by.end(), [&](size_t x, size_t y) { return label[x] < label[y]; });
  for (size_t p = 0; p < size; p++) pos[by[p]] = p;
  struct Arc { size_t from, to; int64_t cost; };
  pvec<Arc> arcs(mem);
  for (size_t i = 0; i < size; i++)
    for (size_t j = 0; j < size; j++)
      if (am[i * size + j] != kNone) arcs.push_back({pos[j], pos[i], -am[i * size + j]});
  std::sort(arcs.begin(), arcs.end(), [](const Arc &x, const Arc &y) {
    return x.from != y.from ? x.from < y.from : x.to < y.to;
  });
  if (size == 0) return BCIR_DF_ERR_ZERO_TOKEN_CYCLE;  // no cycle to time
  const size_t N = size;
  pvec<int64_t> big((N + 1) * N, kNone, mem);
  pvec<size_t> parent((N + 1) * N, SIZE_MAX, mem);
  for (size_t i = 0; i < N; i++) big[i] = 0;
  for (size_t k = 1; k <= N; k++)
    for (const Arc &e : arcs) {
      const int64_t from = big[(k - 1) * N + e.from];
      if (from == kNone) continue;
      const int64_t candidate = from + e.cost;
      int64_t &to = big[k * N + e.to];
      if (to == kNone || candidate < to) to = candidate, parent[k * N + e.to] = e.from;
    }
  bool found = false;
  int64_t best_num = 0, best_den = 1;
  size_t best_v = 0;
  for (size_t v = 0; v < N; v++) {
    const int64_t last = big[N * N + v];
    if (last == kNone) continue;
    bool any = false;
    int64_t wn = 0, wd = 1;
    for (size_t k = 0; k < N; k++) {
      const int64_t bk = big[k * N + v];
      if (bk == kNone) continue;
      const int64_t num = last - bk, den = static_cast<int64_t>(N - k);
      if (!any || num * wd > wn * den) wn = num, wd = den, any = true;
    }
    if (any && (!found || wn * best_den < best_num * wd)) best_num = wn, best_den = wd, best_v = v, found = true;
  }
  if (!found) return BCIR_DF_ERR_ZERO_TOKEN_CYCLE;  // acyclic: the self-channels make this unreachable with actors
  // walk the parent chain back to a cycle, as the oracle walks it
  pvec<int64_t> seen(N, -1, mem);
  int64_t k = static_cast<int64_t>(N);
  size_t node = best_v;
  while (k >= 0 && node != SIZE_MAX && seen[node] < 0) {
    seen[node] = k;
    node = parent[static_cast<size_t>(k) * N + node];
    k--;
  }
  cycle.clear();
  if (node != SIZE_MAX) {
    cycle.push_back(nodes[by[node]]);
    int64_t walk = seen[node] - 1;
    size_t at = parent[static_cast<size_t>(seen[node]) * N + node];
    while (at != SIZE_MAX && at != node && walk >= 0) {
      cycle.push_back(nodes[by[at]]);
      at = parent[static_cast<size_t>(walk) * N + at];
      walk--;
    }
    cycle.push_back(nodes[by[node]]);
    std::reverse(cycle.begin(), cycle.end());
  }
  // the cycle time is the negated minimum mean
  int64_t g = gcd(best_num < 0 ? -best_num : best_num, best_den);
  out.cycle_num = -best_num / g;
  out.cycle_den = best_den / g;
  return BCIR_DF_OK;
}

}  // namespace

extern "C" bcir_df_status bcir_df_sdf_model(const bcir_df_actor *actors, size_t n_actors,
                                            const bcir_host_allocator *allocator, bcir_df_sdf *model) {
  if (!model || !well_formed(actors, n_actors)) return BCIR_DF_ERR_INVALID;
  if (n_actors && (!model->phases || !model->repetition || !model->firings)) return BCIR_DF_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_DF_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the model's one release point
    Sdf m(&arena);
    if (bcir_df_status s = sdf(actors, n_actors, &arena, m); s != BCIR_DF_OK) return s;
    if (m.channels.size() > model->cap_channels || (m.channels.size() && !model->channels) ||
        m.schedule.size() > model->cap_schedule || (m.schedule.size() && !model->schedule)) {
      model->n_channels = m.channels.size();
      model->n_schedule = m.schedule.size();
      return BCIR_DF_ERR_CAPACITY;
    }
    for (size_t i = 0; i < n_actors; i++) {
      model->phases[i] = m.phases[i];
      model->repetition[i] = m.repetition[i];
      model->firings[i] = m.firings[i];
    }
    for (size_t k = 0; k < m.channels.size(); k++) {
      const Channel &ch = m.channels[k];
      model->channels[k] = {ch.rid, actors[ch.producer].id, actors[ch.consumer].id, ch.initial, m.buffer[k]};
    }
    std::copy(m.schedule.begin(), m.schedule.end(), model->schedule);
    model->n_channels = m.channels.size();
    model->n_schedule = m.schedule.size();
    return BCIR_DF_OK;
  } catch (const std::bad_alloc &) {
    return BCIR_DF_ERR_NOMEM;
  }
}

extern "C" bcir_df_status bcir_df_timed_model(const bcir_df_actor *actors, size_t n_actors,
                                              const bcir_host_allocator *allocator, bcir_df_timed *model) {
  if (!model || !well_formed(actors, n_actors)) return BCIR_DF_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_DF_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the model's one release point
    pvec<Node> cycle(&arena);
    bcir_df_timed t{};
    if (bcir_df_status s = timed(actors, n_actors, &arena, t, cycle); s != BCIR_DF_OK) return s;
    if (cycle.size() > model->cap_critical || (cycle.size() && !model->critical)) {
      model->n_critical = cycle.size();
      return BCIR_DF_ERR_CAPACITY;
    }
    for (size_t k = 0; k < cycle.size(); k++) model->critical[k] = {cycle[k].kind, cycle[k].id, cycle[k].k};
    model->n_critical = cycle.size();
    model->cycle_num = t.cycle_num;
    model->cycle_den = t.cycle_den;
    return BCIR_DF_OK;
  } catch (const std::bad_alloc &) {
    return BCIR_DF_ERR_NOMEM;
  }
}
