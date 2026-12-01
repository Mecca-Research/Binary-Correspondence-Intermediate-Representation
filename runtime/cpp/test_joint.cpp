//===- test_joint.cpp - the joint optimum's contracts, and its text driver (PORT-6, bcir_joint.h) -------------===//
//
// Two modes. With no argument: the facade's contracts -- the oracle tests' region where scheduling first loses
// (sequential 1 + 8, joint 2 + 4) and its time-heavy twin, every refusal (INVALID, RANGE, CAPACITY), generated regions
// whose every plan this file checks against the plan's definition (hazards, domains, disjoint memory) with the joint
// objective never above the sequential one and its bound never above its objective, the budget's stops,
// determinism, and every allocation refused in turn (NOMEM, nothing leaked, nothing written). With FILE: each case of
// test_cpp_joint.py's corpus run and printed in the text the oracle's answer prints there, which the parity test
// compares line for line.
//===----------------------------------------------------------------------===//
#include "bcir_joint.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
  } while (0)

struct Task { int64_t id, duration; std::vector<int64_t> touches, preds; };

struct Region {
  std::vector<Task> tasks;
  std::vector<bcir_jt_value> values;
  int64_t domains = 1, w_time = 1, w_memory = 1;
  std::vector<bcir_jt_task> view;
  bcir_jt_instance build() {
    view.clear();
    for (Task &t : tasks)
      view.push_back({t.id, t.duration, t.touches.data(), t.touches.size(), t.preds.data(), t.preds.size()});
    return {view.data(), view.size(), values.data(), values.size(), domains, w_time, w_memory};
  }
};

struct Out {
  std::vector<bcir_jt_place> starts = std::vector<bcir_jt_place>(16, bcir_jt_place{-7, -7});
  std::vector<bcir_jt_place> offsets = std::vector<bcir_jt_place>(16, bcir_jt_place{-7, -7});
  bcir_jt_plan p{starts.data(), starts.size(), 77, offsets.data(), offsets.size(), 77, -7, -7, -7, -7, -7, 77};
  bool untouched() const { return p.makespan == -7 && p.n_starts == 77 && starts[0].id == -7; }
};

// The plan's definition, read here: every hazard kept, at most `domains` tasks at any instant, values live together
// disjoint in memory; and its makespan, extent and objective what the starts and offsets give.
bool lawful(const Region &r, const Out &o) {
  std::map<int64_t, int64_t> start, dur, off, size;
  for (size_t k = 0; k < o.p.n_starts; k++) start[o.starts[k].id] = o.starts[k].at;
  for (size_t k = 0; k < o.p.n_offsets; k++) off[o.offsets[k].id] = o.offsets[k].at;
  for (const Task &t : r.tasks) dur[t.id] = t.duration;
  for (const bcir_jt_value &v : r.values) size[v.id] = v.size;
  if (start.size() != r.tasks.size()) return false;
  int64_t makespan = 0;
  for (const Task &t : r.tasks) {
    for (int64_t p : t.preds)
      if (start[t.id] < start[p] + dur[p]) return false;
    int64_t running = 0;
    for (const Task &u : r.tasks) running += start[u.id] <= start[t.id] && start[t.id] < start[u.id] + u.duration;
    if (running > r.domains) return false;
    makespan = std::max(makespan, start[t.id] + t.duration);
  }
  std::map<int64_t, std::pair<int64_t, int64_t>> life;
  for (const Task &t : r.tasks)
    for (int64_t v : t.touches) {
      auto it = life.find(v);
      const std::pair<int64_t, int64_t> span{start[t.id], start[t.id] + t.duration};
      if (it == life.end()) life[v] = span;
      else it->second = {std::min(it->second.first, span.first), std::max(it->second.second, span.second)};
    }
  if (off.size() != life.size()) return false;
  int64_t extent = 0;
  for (const auto &[v, s] : life) {
    extent = std::max(extent, off[v] + size[v]);
    for (const auto &[w, u] : life)
      if (v < w && s.first < u.second && u.first < s.second && off[v] < off[w] + size[w] && off[w] < off[v] + size[v])
        return false;
  }
  return o.p.makespan == makespan && o.p.extent == extent &&
         o.p.objective == r.w_time * makespan + r.w_memory * extent;
}

Region loses(int64_t wt) {
  Region r;
  r.tasks = {{1, 1, {10}, {}}, {2, 1, {11}, {}}};
  r.values = {{10, 4}, {11, 4}};
  r.domains = 2;
  r.w_time = wt;
  return r;
}

void test_the_region_where_scheduling_first_loses() {
  Region r = loses(1);
  bcir_jt_instance in = r.build();
  Out s, j;
  CHECK(bcir_jt_sequential(&in, nullptr, &s.p) == BCIR_JT_OK && lawful(r, s));
  CHECK(s.p.makespan == 1 && s.p.extent == 8 && s.p.objective == 9 && s.p.stop == BCIR_JT_HEURISTIC);
  CHECK(s.p.lower_bound == 0 && s.p.nodes == 0);
  CHECK(bcir_jt_optimum(&in, BCIR_JT_DEFAULT_BUDGET, nullptr, &j.p) == BCIR_JT_OK && lawful(r, j));
  CHECK(j.p.makespan == 2 && j.p.extent == 4 && j.p.objective == 6 && j.p.stop == BCIR_JT_OPTIMAL);
  CHECK(j.p.lower_bound == 6 && j.p.nodes > 0);
  Region heavy = loses(9);
  bcir_jt_instance hin = heavy.build();
  Out h;
  CHECK(bcir_jt_optimum(&hin, BCIR_JT_DEFAULT_BUDGET, nullptr, &h.p) == BCIR_JT_OK && h.p.objective == 17);
  // budget 0: the seed, stopped at once, its bound the root's
  Out z;
  CHECK(bcir_jt_optimum(&in, 0, nullptr, &z.p) == BCIR_JT_OK && lawful(r, z) && z.p.objective == 9);
  CHECK(z.p.stop == BCIR_JT_BUDGET && z.p.nodes == 0 && z.p.lower_bound <= 6);
}

void test_every_refusal() {
  const auto malformed = [](int which) {
    Region r = loses(1);
    switch (which) {
      case 0: r.tasks[0].duration = 0; break;
      case 1: r.values[0].size = 0; break;
      case 2: r.tasks[0].touches = {99}; break;
      case 3: r.tasks[0].preds = {1}; break;
      case 4: r.tasks[0].preds = {99}; break;
      case 5: r.domains = 0; break;
      case 6: r.w_memory = -1; break;
      case 7: r.tasks[1].id = 1; break;
      case 8: r.values.push_back({10, 5}); break;  // value 10 given twice, every touched value sized
      case 9: r.tasks[0].preds = {2}; break;  // a task waiting for a later one: the parent cannot place it
      default: break;
    }
    return r;
  };
  for (int k = 0; k < 10; k++) {
    Region r = malformed(k);
    bcir_jt_instance in = r.build();
    Out s, j;
    CHECK(bcir_jt_sequential(&in, nullptr, &s.p) == BCIR_JT_ERR_INVALID && s.untouched());
    CHECK(bcir_jt_optimum(&in, 100, nullptr, &j.p) == BCIR_JT_ERR_INVALID && j.untouched());
  }
  Region r = loses(1);
  bcir_jt_instance in = r.build();
  Out o;
  CHECK(bcir_jt_optimum(nullptr, 1, nullptr, &o.p) == BCIR_JT_ERR_INVALID);
  CHECK(bcir_jt_optimum(&in, 1, nullptr, nullptr) == BCIR_JT_ERR_INVALID);
  bcir_jt_instance holes = in;
  holes.tasks = nullptr;
  CHECK(bcir_jt_sequential(&holes, nullptr, &o.p) == BCIR_JT_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_jt_sequential(&in, &broken, &o.p) == BCIR_JT_ERR_INVALID && o.untouched());
  // past the solver's range: a horizon of 2^61
  Region big = loses(1);
  big.tasks[0].duration = big.tasks[1].duration = int64_t{1} << 60;
  big.domains = 1;
  bcir_jt_instance bin = big.build();
  Out b;
  CHECK(bcir_jt_optimum(&bin, 10, nullptr, &b.p) == BCIR_JT_ERR_RANGE && b.untouched());
  // an objective past 64 bits: the parent's plan weighs a makespan of 2 at INT64_MAX, which the oracle's integers hold
  Region wide = loses(1);
  wide.domains = 1;
  wide.w_time = INT64_MAX;
  wide.w_memory = 0;
  bcir_jt_instance win = wide.build();
  Out w;
  CHECK(bcir_jt_sequential(&win, nullptr, &w.p) == BCIR_JT_ERR_RANGE && w.untouched());
  // capacity: the starts' buffer one short
  Out small;
  small.p.cap_starts = 1;
  CHECK(bcir_jt_optimum(&in, 100, nullptr, &small.p) == BCIR_JT_ERR_CAPACITY);
  CHECK(small.p.n_starts == 2 && small.p.n_offsets == 2 && small.starts[0].id == -7 && small.p.makespan == -7);
}

Region generated(uint64_t seed) {
  std::mt19937_64 rng(seed);
  Region r;
  const int64_t n = 3 + static_cast<int64_t>(rng() % 2);
  for (int64_t t = 1; t <= n; t++) {
    Task task{t, 1 + static_cast<int64_t>(rng() % 3), {}, {}};
    for (int64_t p = 1; p < t; p++)
      if (rng() % 10 < 3) task.preds.push_back(p);
    r.tasks.push_back(task);
  }
  const int64_t m = 2 + static_cast<int64_t>(rng() % 3);
  for (int64_t k = 0; k < m; k++) {
    r.values.push_back({100 + k, 1 + static_cast<int64_t>(rng() % 4)});
    const int64_t count = 1 + static_cast<int64_t>(rng() % 3);
    for (int64_t c = 0; c < count; c++) {
      Task &t = r.tasks[rng() % r.tasks.size()];
      if (std::find(t.touches.begin(), t.touches.end(), 100 + k) == t.touches.end()) t.touches.push_back(100 + k);
    }
  }
  r.domains = 1 + static_cast<int64_t>(rng() % 2);
  r.w_time = 1 + static_cast<int64_t>(rng() % 3);
  r.w_memory = 1 + static_cast<int64_t>(rng() % 3);
  return r;
}

void test_every_plan_is_lawful_and_the_joint_never_worse() {
  size_t better = 0;
  for (uint64_t seed = 0; seed < 150; seed++) {
    Region r = generated(seed);
    bcir_jt_instance in = r.build();
    Out s, j, again;
    CHECK(bcir_jt_sequential(&in, nullptr, &s.p) == BCIR_JT_OK && lawful(r, s));
    CHECK(bcir_jt_optimum(&in, BCIR_JT_DEFAULT_BUDGET, nullptr, &j.p) == BCIR_JT_OK && lawful(r, j));
    CHECK(j.p.objective <= s.p.objective && j.p.lower_bound <= j.p.objective);
    CHECK(j.p.stop != BCIR_JT_OPTIMAL || j.p.lower_bound == j.p.objective);
    better += j.p.objective < s.p.objective;
    CHECK(bcir_jt_optimum(&in, BCIR_JT_DEFAULT_BUDGET, nullptr, &again.p) == BCIR_JT_OK);
    CHECK(again.p.objective == j.p.objective && again.p.nodes == j.p.nodes && again.p.lower_bound == j.p.lower_bound);
    for (size_t k = 0; k < j.p.n_starts; k++) CHECK(again.starts[k].at == j.starts[k].at);
    for (uint64_t budget : {0, 1, 5}) {  // a budget stop keeps a lawful plan and a valid bound
      Out b;
      CHECK(bcir_jt_optimum(&in, budget, nullptr, &b.p) == BCIR_JT_OK && lawful(r, b));
      CHECK(b.p.nodes <= budget && b.p.objective <= s.p.objective && b.p.lower_bound <= j.p.objective);
    }
  }
  CHECK(better >= 10);
}

// --- a counting allocator that refuses attempt `fail_at` (0: none) ---------------------------------------------------

struct Counting { size_t attempts = 0, fail_at = 0, live = 0; };
void *count_alloc(void *ctx, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  void *q = std::malloc(n ? n : 1);
  if (q) c->live++;
  return q;
}
void *count_realloc(void *ctx, void *q, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  if (!q) { void *r = std::malloc(n ? n : 1); if (r) c->live++; return r; }
  return std::realloc(q, n ? n : 1);
}
void count_free(void *ctx, void *q) {
  Counting *c = static_cast<Counting *>(ctx);
  if (q) { c->live--; std::free(q); }
}

void test_every_allocation_failed_in_turn() {
  Region r = generated(3);
  bcir_jt_instance in = r.build();
  for (int entry = 0; entry < 2; entry++) {
    auto call = [&](const bcir_host_allocator *al, Out &o) {
      return entry ? bcir_jt_optimum(&in, 500, al, &o.p) : bcir_jt_sequential(&in, al, &o.p);
    };
    size_t attempts = 0;
    {
      Counting c;
      bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
      Out o;
      CHECK(call(&al, o) == BCIR_JT_OK && c.live == 0);
      attempts = c.attempts;
    }
    CHECK(attempts >= 2);  // the call's own arena, and at least one of the solvers it composes
    for (size_t fail = 1; fail <= attempts; fail++) {
      Counting c;
      c.fail_at = fail;
      bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
      Out o;
      CHECK(call(&al, o) == BCIR_JT_ERR_NOMEM && c.live == 0 && o.untouched());
    }
  }
}

// --- the text driver ------------------------------------------------------------------------------------------------

int tool_fail(const char *why) {
  std::fprintf(stderr, "test_joint: %s\n", why);
  return 2;
}

const char *error_word(bcir_jt_status s) {
  switch (s) {
    case BCIR_JT_ERR_INVALID: return "invalid";
    case BCIR_JT_ERR_RANGE: return "range";
    case BCIR_JT_ERR_NOMEM: return "nomem";
    case BCIR_JT_ERR_CAPACITY: return "capacity";
    default: return "internal";
  }
}

const char *const kStops[] = {"heuristic", "optimal", "infeasible", "budget"};

// `case`, `task ID DURATION N TOUCH... M PRED...` lines, `value ID SIZE` lines, `region DOMAINS W_TIME W_MEMORY`, a
// query (`sequential` or `optimum BUDGET`), `end`.
int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line;
  Region r;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kw;
    if (!(ls >> kw)) continue;
    if (kw == "case") { r = Region{}; continue; }
    if (kw == "task") {
      Task t{};
      size_t n = 0, m = 0;
      if (!(ls >> t.id >> t.duration >> n)) return tool_fail("a malformed task");
      t.touches.resize(n);
      for (auto &v : t.touches)
        if (!(ls >> v)) return tool_fail("a malformed task");
      if (!(ls >> m)) return tool_fail("a malformed task");
      t.preds.resize(m);
      for (auto &p : t.preds)
        if (!(ls >> p)) return tool_fail("a malformed task");
      r.tasks.push_back(t);
    } else if (kw == "value") {
      bcir_jt_value v{};
      if (!(ls >> v.id >> v.size)) return tool_fail("a malformed value");
      r.values.push_back(v);
    } else if (kw == "region") {
      if (!(ls >> r.domains >> r.w_time >> r.w_memory)) return tool_fail("a malformed region");
    } else if (kw == "sequential" || kw == "optimum") {
      unsigned long long budget = 0;
      if (kw == "optimum" && !(ls >> budget)) return tool_fail("a malformed budget");
      bcir_jt_instance inst = r.build();
      Out o;
      const bcir_jt_status s = kw == "optimum" ? bcir_jt_optimum(&inst, budget, nullptr, &o.p)
                                               : bcir_jt_sequential(&inst, nullptr, &o.p);
      if (s != BCIR_JT_OK) {
        std::printf("error %s\n", error_word(s));
        continue;
      }
      std::printf("plan %lld %lld %lld %lld %s %llu |", static_cast<long long>(o.p.makespan),
                  static_cast<long long>(o.p.extent), static_cast<long long>(o.p.objective),
                  static_cast<long long>(o.p.lower_bound), kStops[o.p.stop], static_cast<unsigned long long>(o.p.nodes));
      for (size_t k = 0; k < o.p.n_starts; k++)
        std::printf(" %lld:%lld", static_cast<long long>(o.starts[k].id), static_cast<long long>(o.starts[k].at));
      std::printf(" |");
      for (size_t k = 0; k < o.p.n_offsets; k++)
        std::printf(" %lld:%lld", static_cast<long long>(o.offsets[k].id), static_cast<long long>(o.offsets[k].at));
      std::printf("\n");
    } else if (kw == "end") {
      continue;
    } else {
      return tool_fail("an unknown line");
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  if (argc != 1) { std::fprintf(stderr, "usage: test_joint [FILE]\n"); return 2; }
  test_the_region_where_scheduling_first_loses();
  test_every_refusal();
  test_every_plan_is_lawful_and_the_joint_never_worse();
  test_every_allocation_failed_in_turn();
  if (failures) { std::printf("test_joint: %d FAILED\n", failures); return 1; }
  std::printf("test_joint: OK\n");
  return 0;
}
