//===- fuzz_joint.cpp - the joint optimum's facade, under libFuzzer or replayed ------------------------------===//
//
// PORT-6 (bcir_joint.h). The input's octets decode to a small region -- one to four tasks of one to three ticks, a
// hazard DAG over them, one to three values of one to three units, one or two domains, weights 0..3 -- now and then
// malformed, a budget, and on request an allocation the allocator refuses. This file reads what the oracle's
// `joint.py` defines, with code of its own, and what must hold, whatever the octets:
//
//   - the status is one of the facade's: INVALID exactly where the region is malformed (or a task waits for a later
//     one) -- unless an allocation was refused before the law was read, which is NOMEM -- NOMEM only where an
//     allocation was refused, and nothing written on a refusal; nothing the allocator gave still live on return;
//   - every plan keeps the plan's definition (each hazard, the domain count, values live together disjoint in memory)
//     and states the makespan, extent and objective its starts and offsets give;
//   - the joint plan is never worse than the sequential one, its bound never above its objective, and an optimal
//     answer is the region's optimum, enumerated here over every start vector and every offset where those are few;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_joint` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "bcir_joint.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_joint: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond) \
  do {             \
    if (!(cond)) violated(#cond); \
  } while (0)

struct Cursor {
  const uint8_t *p; size_t n;
  uint8_t next() { if (!n) return 0; n--; return *p++; }
};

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
  std::vector<bcir_jt_place> starts = std::vector<bcir_jt_place>(8, bcir_jt_place{-7, -7});
  std::vector<bcir_jt_place> offsets = std::vector<bcir_jt_place>(8, bcir_jt_place{-7, -7});
  bcir_jt_plan p{starts.data(), starts.size(), 77, offsets.data(), offsets.size(), 77, -7, -7, -7, -7, -7, 77};
  bool untouched() const { return p.makespan == -7 && p.n_starts == 77 && starts[0].id == -7; }
};

// The plan's objective from its starts and offsets under the plan's definition, or -1 where it breaks one.
int64_t value_of(const Region &r, const std::vector<int64_t> &start, const std::map<int64_t, int64_t> &off) {
  int64_t makespan = 0;
  for (size_t i = 0; i < r.tasks.size(); i++) {
    const Task &t = r.tasks[i];
    for (int64_t p : t.preds)
      for (size_t q = 0; q < r.tasks.size(); q++)
        if (r.tasks[q].id == p && start[i] < start[q] + r.tasks[q].duration) return -1;
    int64_t running = 0;
    for (size_t u = 0; u < r.tasks.size(); u++) running += start[u] <= start[i] && start[i] < start[u] + r.tasks[u].duration;
    if (running > r.domains) return -1;
    makespan = std::max(makespan, start[i] + t.duration);
  }
  std::map<int64_t, std::pair<int64_t, int64_t>> life;
  for (size_t i = 0; i < r.tasks.size(); i++)
    for (int64_t v : r.tasks[i].touches) {
      const std::pair<int64_t, int64_t> span{start[i], start[i] + r.tasks[i].duration};
      auto it = life.find(v);
      if (it == life.end()) life[v] = span;
      else it->second = {std::min(it->second.first, span.first), std::max(it->second.second, span.second)};
    }
  std::map<int64_t, int64_t> size;
  for (const bcir_jt_value &v : r.values) size[v.id] = v.size;
  int64_t extent = 0;
  for (const auto &[v, s] : life) {
    if (!off.count(v)) return -1;
    extent = std::max(extent, off.at(v) + size[v]);
    for (const auto &[w, u] : life)
      if (v < w && s.first < u.second && u.first < s.second && off.at(v) < off.at(w) + size[w] &&
          off.at(w) < off.at(v) + size[v])
        return -1;
  }
  return r.w_time * makespan + r.w_memory * extent;
}

// The region's optimum: every start vector within the horizon (a plan with no idle tick is never worse, so none ends
// past the durations' sum), each value at every offset up to the sizes' sum; -2 where those points pass `cap`.
int64_t optimum(const Region &r, int64_t cap) {
  int64_t horizon = 0, total = 0;
  for (const Task &t : r.tasks) horizon += t.duration;
  std::vector<int64_t> touched;
  for (const bcir_jt_value &v : r.values)
    for (const Task &t : r.tasks)
      if (std::find(t.touches.begin(), t.touches.end(), v.id) != t.touches.end()) {
        touched.push_back(v.id);
        total += v.size;
        break;
      }
  int64_t points = 1;
  for (const Task &t : r.tasks) points *= horizon - t.duration + 1;
  for (size_t k = 0; k < touched.size(); k++) points *= total + 1;
  if (points > cap) return -2;
  int64_t best = -1;
  std::vector<int64_t> start(r.tasks.size(), 0);
  for (;;) {
    std::vector<int64_t> at(touched.size(), 0);
    for (;;) {
      std::map<int64_t, int64_t> off;
      for (size_t k = 0; k < touched.size(); k++) off[touched[k]] = at[k];
      const int64_t v = value_of(r, start, off);
      if (v >= 0 && (best < 0 || v < best)) best = v;
      size_t k = 0;
      for (; k < at.size(); k++) {
        if (++at[k] <= total) break;
        at[k] = 0;
      }
      if (k == at.size()) break;
    }
    size_t k = 0;
    for (; k < start.size(); k++) {
      if (++start[k] <= horizon - r.tasks[k].duration) break;
      start[k] = 0;
    }
    if (k == start.size()) break;
  }
  return best;
}

void lawful(const Region &r, const Out &o) {
  HOLD(o.p.n_starts == r.tasks.size());
  std::vector<int64_t> start(r.tasks.size(), -1);
  for (size_t k = 0; k < o.p.n_starts; k++)
    for (size_t i = 0; i < r.tasks.size(); i++)
      if (r.tasks[i].id == o.starts[k].id) start[i] = o.starts[k].at;
  std::map<int64_t, int64_t> off;
  for (size_t k = 0; k < o.p.n_offsets; k++) off[o.offsets[k].id] = o.offsets[k].at;
  HOLD(value_of(r, start, off) == o.p.objective && o.p.objective >= 0);
}

struct Tally { size_t inputs = 0, planned = 0, enumerated = 0, stopped = 0, invalid = 0, nomem = 0; } tally;

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  const uint8_t shape = c.next(), fail = c.next();
  Region r;
  const int64_t n = 1 + c.next() % 4;
  for (int64_t t = 1; t <= n; t++) {
    Task task{t, 1 + c.next() % 3, {}, {}};
    for (int64_t p = 1; p < t; p++)
      if (c.next() % 4 == 0) task.preds.push_back(p);
    r.tasks.push_back(task);
  }
  const int64_t m = 1 + c.next() % 3;
  for (int64_t k = 0; k < m; k++) {
    r.values.push_back({10 + k, 1 + c.next() % 3});
    Task &t = r.tasks[c.next() % r.tasks.size()];
    t.touches.push_back(10 + k);
    if (c.next() & 1) {
      Task &u = r.tasks[c.next() % r.tasks.size()];
      if (std::find(u.touches.begin(), u.touches.end(), 10 + k) == u.touches.end()) u.touches.push_back(10 + k);
    }
  }
  r.domains = 1 + c.next() % 2;
  r.w_time = c.next() % 4;
  r.w_memory = c.next() % 4;
  bool malformed = true;
  switch ((shape >> 2) & 15) {  // one malformation, a third of the time
    case 1: r.tasks[0].duration = 0; break;
    case 2: r.values[0].size = 0; break;
    case 3: r.tasks[0].touches.push_back(99); break;
    case 4: r.tasks[0].preds.push_back(r.tasks[0].id); break;
    case 5: r.domains = 0; break;
    case 6: r.w_memory = -1; break;
    case 7: if (n > 1) r.tasks[0].preds.push_back(n); else malformed = false; break;  // a later task
    case 8: r.values.push_back(r.values[0]); break;
    default: malformed = false; break;
  }
  const uint64_t budget = (shape & 3) == 0 ? 200000 : c.next() % 30;
  bcir_jt_instance in = r.build();
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 6 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  Out seq, joint;
  const bcir_jt_status s = bcir_jt_sequential(&in, &al, &seq.p);
  const bcir_jt_status j = bcir_jt_optimum(&in, budget, &al, &joint.p);
  HOLD(counting.live == 0);
  if (malformed) {  // a refused allocation may come first: the law is read over the region's own sorted copy
    HOLD(s == BCIR_JT_ERR_INVALID || (s == BCIR_JT_ERR_NOMEM && counting.fail_at != 0));
    HOLD(j == BCIR_JT_ERR_INVALID || (j == BCIR_JT_ERR_NOMEM && counting.fail_at != 0));
    HOLD(seq.untouched() && joint.untouched());
    if (s == BCIR_JT_ERR_INVALID && j == BCIR_JT_ERR_INVALID) tally.invalid++;
    else tally.nomem++;
    return 0;
  }
  if (s == BCIR_JT_ERR_NOMEM || j == BCIR_JT_ERR_NOMEM) {
    HOLD(counting.fail_at != 0);
    if (s == BCIR_JT_ERR_NOMEM) HOLD(seq.untouched());
    if (j == BCIR_JT_ERR_NOMEM) HOLD(joint.untouched());
    tally.nomem++;
    return 0;
  }
  HOLD(s == BCIR_JT_OK && j == BCIR_JT_OK);
  lawful(r, seq);
  lawful(r, joint);
  HOLD(seq.p.stop == BCIR_JT_HEURISTIC && seq.p.lower_bound == 0 && seq.p.nodes == 0);
  HOLD(joint.p.objective <= seq.p.objective && joint.p.lower_bound <= joint.p.objective && joint.p.nodes <= budget);
  if (joint.p.stop == BCIR_JT_OPTIMAL) {
    HOLD(joint.p.lower_bound == joint.p.objective);
    const int64_t best = optimum(r, 4000);  // few enough points to enumerate them all
    if (best != -2) {
      HOLD(joint.p.objective == best);
      tally.enumerated++;
    }
  } else {
    HOLD(joint.p.stop == BCIR_JT_BUDGET);
    tally.stopped++;
  }
  Out again;
  HOLD(bcir_jt_optimum(&in, budget, nullptr, &again.p) == BCIR_JT_OK && again.p.objective == joint.p.objective &&
       again.p.nodes == joint.p.nodes);
  tally.planned++;
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) { std::fprintf(stderr, "fuzz_joint: cannot read %s\n", argv[k]); return 2; }
      std::vector<uint8_t> bytes;
      int ch;
      while ((ch = std::fgetc(f)) != EOF) bytes.push_back(static_cast<uint8_t>(ch));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    uint64_t state = 0x9E3779B97F4A7C15ull;  // a fixed stream: the same inputs on every host
    std::vector<uint8_t> bytes;
    for (size_t k = 0; k < 3000; k++) {
      bytes.clear();
      for (size_t j = 0; j < 48; j++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_joint: %zu inputs, %zu regions planned (%zu optima held to every start vector and offset, %zu "
              "budget stops); refused %zu invalid, %zu an allocation\n", tally.inputs, tally.planned, tally.enumerated,
              tally.stopped, tally.invalid, tally.nomem);
  if (argc == 1 && (!tally.planned || !tally.enumerated || !tally.stopped || !tally.invalid || !tally.nomem)) {
    std::printf("fuzz_joint: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
