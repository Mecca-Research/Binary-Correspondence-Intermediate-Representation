//===- fuzz_diff.cpp - the plan diff's facade, under libFuzzer or replayed ---------===//
//
// PORT-6 (bcir_diff.h). The input's octets decode to two small plans or schedules -- up to twelve steps each over
// claims 0..7, so claims repeat and plans differ in which they place -- two memory plans of up to eight rows over
// resources 0..5, perhaps the lower bounds, buffers sized by the bounds or a few entries short, and on request an
// allocation the allocator refuses. This file reads the oracle's `plan_diff` directly, with maps and the last entry
// for a key winning, and what must hold, whatever the octets:
//
//   - the status is one of the facade's, NOMEM only where an allocation was refused, CAPACITY only where a buffer is
//     shorter than the diff, nothing written on a refusal, and nothing the allocator gave still live on return;
//   - an answer is this file's diff, entry for entry, in claim and resource order;
//   - the bounds suffice, and a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_diff` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "bcir_diff.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_diff: invariant violated: %s\n", what);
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

const char *const kNames[] = {"scalar", "vec8", "tile", "vec4"};
const char *const kBanks[] = {"ram", "L1", "L2"};

int64_t value(Cursor &c) {
  uint8_t b = c.next();
  switch (b & 7) {
    case 0: return 0;
    case 1: return (int64_t{1} << 62) - 1;    // the largest magnitude taken
    case 2: return -(int64_t{1} << 62) + 1;
    case 3: return (b >> 3) < 4 ? int64_t{1} << 62 : 7;   // ... and, now and then, the first refused
    default: return static_cast<int64_t>(b >> 3) - 8;
  }
}

struct Plan {
  int shape = BCIR_DIFF_PLAN;
  std::vector<bcir_diff_step> steps;
  int64_t makespan = 0;
};
Plan plan_of(Cursor &c) {
  Plan p;
  p.shape = c.next() % 3 == 0 ? BCIR_DIFF_SCHEDULE : BCIR_DIFF_PLAN;
  p.makespan = value(c);
  size_t n = c.next() % 13;
  for (size_t k = 0; k < n; k++) {
    uint8_t a = c.next(), b = c.next();
    bcir_diff_step s{};
    s.claim_id = a & 7; s.stream = (a >> 3) & 3; s.start = b & 15; s.duration = (b >> 4) & 7;
    s.candidate = p.shape == BCIR_DIFF_SCHEDULE && (b & 128) ? nullptr : kNames[(a >> 5) & 3];
    s.width = 1 << ((a >> 6) & 3); s.cost = value(c);
    p.steps.push_back(s);
  }
  return p;
}
std::vector<bcir_diff_row> rows_of(Cursor &c) {
  std::vector<bcir_diff_row> rows;
  size_t n = c.next() % 9;
  for (size_t k = 0; k < n; k++) {
    uint8_t a = c.next();
    rows.push_back({a % 6, kBanks[(a >> 3) % 3], (a >> 5) & 3, 1 + (c.next() & 7)});
  }
  return rows;
}

// The oracle's `plan_diff`, read directly: each map's value the last entry for its key, each walk in key order.
struct Expect {
  std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> moved;
  std::vector<std::tuple<int64_t, std::string, int64_t, std::string, int64_t>> reselected;
  std::vector<std::tuple<int64_t, int64_t, int64_t>> repriced;
  std::vector<std::tuple<int64_t, std::string, int64_t, int64_t, std::string, int64_t, int64_t>> relaid;
  std::vector<int64_t> added, removed;
};
Expect expect(const Plan &a, const Plan &b, const std::vector<bcir_diff_row> *mem) {
  Expect e;
  std::map<int64_t, bcir_diff_step> first, second;
  for (const bcir_diff_step &s : a.steps) first[s.claim_id] = s;
  for (const bcir_diff_step &s : b.steps) second[s.claim_id] = s;
  for (const auto &[cid, x] : first) {
    auto it = second.find(cid);
    if (it == second.end()) { e.removed.push_back(cid); continue; }
    const bcir_diff_step &y = it->second;
    if (x.stream != y.stream || x.start != y.start || x.duration != y.duration)
      e.moved.emplace_back(cid, x.stream, x.start, x.duration, y.stream, y.start, y.duration);
  }
  for (const auto &[cid, y] : second) if (!first.count(cid)) e.added.push_back(cid);
  if (a.shape == BCIR_DIFF_PLAN && b.shape == BCIR_DIFF_PLAN) {
    for (const auto &[cid, x] : first) {
      auto it = second.find(cid);
      if (it == second.end()) continue;
      const bcir_diff_step &y = it->second;
      if (std::strcmp(x.candidate, y.candidate) || x.width != y.width)
        e.reselected.emplace_back(cid, x.candidate, x.width, y.candidate, y.width);
    }
    for (const auto &[cid, x] : first) {
      auto it = second.find(cid);
      if (it != second.end() && x.cost != it->second.cost) e.repriced.emplace_back(cid, x.cost, it->second.cost);
    }
  }
  if (mem) {
    std::map<int64_t, bcir_diff_row> r0, r1;
    for (const bcir_diff_row &r : mem[0]) r0[r.rid] = r;
    for (const bcir_diff_row &r : mem[1]) r1[r.rid] = r;
    for (const auto &[rid, r] : r0) {
      auto it = r1.find(rid);
      if (it == r1.end()) continue;
      const bcir_diff_row &s = it->second;
      if (std::strcmp(r.bank, s.bank) || r.offset != s.offset || r.size != s.size)
        e.relaid.emplace_back(rid, r.bank, r.offset, r.size, s.bank, s.offset, s.size);
    }
  }
  return e;
}

bool in_range(int64_t v) { return v > -(int64_t{1} << 62) && v < (int64_t{1} << 62); }
bool plan_in_range(const Plan &p) {
  if (!in_range(p.makespan)) return false;
  for (const bcir_diff_step &s : p.steps)
    if (p.shape == BCIR_DIFF_PLAN && !in_range(s.cost)) return false;
  return true;
}

struct Tally { size_t inputs = 0, diffs = 0, empty = 0, range = 0, capacity = 0, nomem = 0; } tally;

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  Plan a = plan_of(c), b = plan_of(c);
  bool with_memory = c.next() & 1;
  std::vector<bcir_diff_row> mem[2] = {rows_of(c), rows_of(c)};
  bool with_bounds = c.next() & 1;
  int64_t bounds[2] = {value(c), value(c)};
  uint8_t shortage = c.next(), fail = c.next();
  bcir_diff_plan pa{a.shape, a.steps.data(), a.steps.size(), a.makespan};
  bcir_diff_plan pb{b.shape, b.steps.data(), b.steps.size(), b.makespan};
  bcir_diff_memory m[2] = {{mem[0].data(), mem[0].size()}, {mem[1].data(), mem[1].size()}};
  bcir_diff_capacity cap;
  bcir_diff_bounds(&pa, &pb, with_memory ? m : nullptr, &cap);
  size_t short_by = (shortage & 3) == 3 ? 1 + (shortage >> 2) % 3 : 0;   // a quarter of the inputs, short
  auto sized = [&](size_t n) { return n >= short_by ? n - short_by : 0; };
  std::vector<bcir_diff_move> mv(cap.moved + 1);
  std::vector<bcir_diff_reselection> rs(cap.reselected + 1);
  std::vector<bcir_diff_repricing> rp(cap.repriced + 1);
  std::vector<bcir_diff_relayout> rl(cap.relaid + 1);
  std::vector<int64_t> ad(cap.added + 1), rm(cap.removed + 1);
  auto fresh = [&](bcir_diff &d) {
    d = bcir_diff{};
    d.moved = mv.data(); d.cap_moved = sized(cap.moved);
    d.reselected = rs.data(); d.cap_reselected = sized(cap.reselected);
    d.repriced = rp.data(); d.cap_repriced = sized(cap.repriced);
    d.relaid = rl.data(); d.cap_relaid = sized(cap.relaid);
    d.added = ad.data(); d.cap_added = sized(cap.added);
    d.removed = rm.data(); d.cap_removed = sized(cap.removed);
  };
  Counting counting; counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 4 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  bcir_diff d; fresh(d);
  bcir_diff_status st = bcir_diff_plans(&pa, &pb, with_memory ? m : nullptr, with_bounds ? bounds : nullptr, &al, &d);
  HOLD(counting.live == 0);
  bool ranged = plan_in_range(a) && plan_in_range(b) && (!with_bounds || (in_range(bounds[0]) && in_range(bounds[1])));
  if (!ranged) { HOLD(st == BCIR_DIFF_ERR_RANGE); tally.range++; return 0; }
  HOLD(st != BCIR_DIFF_ERR_RANGE && st != BCIR_DIFF_ERR_INVALID);
  if (st == BCIR_DIFF_ERR_NOMEM) {
    HOLD(counting.fail_at != 0 && d.n_moved == 0 && d.n_added == 0 && d.n_removed == 0);
    tally.nomem++;
    return 0;
  }
  Expect e = expect(a, b, with_memory ? mem : nullptr);
  bool short_any = e.moved.size() > d.cap_moved || e.reselected.size() > d.cap_reselected ||
                   e.repriced.size() > d.cap_repriced || e.relaid.size() > d.cap_relaid ||
                   e.added.size() > d.cap_added || e.removed.size() > d.cap_removed;
  if (st == BCIR_DIFF_ERR_CAPACITY) {
    HOLD(short_any && short_by > 0 && d.n_moved == 0 && d.n_added == 0 && d.n_removed == 0 && d.n_relaid == 0);
    tally.capacity++;
    return 0;
  }
  HOLD(st == BCIR_DIFF_OK && !short_any);
  HOLD(d.n_moved == e.moved.size() && d.n_reselected == e.reselected.size() && d.n_repriced == e.repriced.size());
  HOLD(d.n_relaid == e.relaid.size() && d.n_added == e.added.size() && d.n_removed == e.removed.size());
  for (size_t k = 0; k < d.n_moved; k++) {
    const bcir_diff_move &x = d.moved[k];
    HOLD(e.moved[k] == std::make_tuple(x.claim_id, x.before[0], x.before[1], x.before[2], x.after[0], x.after[1],
                                       x.after[2]));
  }
  for (size_t k = 0; k < d.n_reselected; k++) {
    const bcir_diff_reselection &x = d.reselected[k];
    HOLD(e.reselected[k] == std::make_tuple(x.claim_id, std::string(x.before_candidate), x.before_width,
                                            std::string(x.after_candidate), x.after_width));
  }
  for (size_t k = 0; k < d.n_repriced; k++)
    HOLD(e.repriced[k] == std::make_tuple(d.repriced[k].claim_id, d.repriced[k].before, d.repriced[k].after));
  for (size_t k = 0; k < d.n_relaid; k++) {
    const bcir_diff_relayout &x = d.relaid[k];
    HOLD(e.relaid[k] == std::make_tuple(x.rid, std::string(x.before_bank), x.before_offset, x.before_size,
                                        std::string(x.after_bank), x.after_offset, x.after_size));
  }
  for (size_t k = 0; k < d.n_added; k++) HOLD(d.added[k] == e.added[k]);
  for (size_t k = 0; k < d.n_removed; k++) HOLD(d.removed[k] == e.removed[k]);
  HOLD(d.makespan[0] == a.makespan && d.makespan[1] == b.makespan && d.has_lower_bound == (with_bounds ? 1 : 0));
  if (with_bounds) HOLD(d.lower_bound[0] == bounds[0] && d.lower_bound[1] == bounds[1]);
  HOLD(bcir_diff_empty(&d) == (e.moved.empty() && e.reselected.empty() && e.repriced.empty() && e.relaid.empty() &&
                               e.added.empty() && e.removed.empty()));
  // a second run, with the default allocator, gives the same diff
  std::vector<bcir_diff_move> mv2(mv);
  bcir_diff d2; fresh(d2); d2.moved = mv2.data();
  HOLD(bcir_diff_plans(&pa, &pb, with_memory ? m : nullptr, with_bounds ? bounds : nullptr, nullptr, &d2) == BCIR_DIFF_OK);
  HOLD(d2.n_moved == d.n_moved && !std::memcmp(mv2.data(), d.moved, d.n_moved * sizeof(bcir_diff_move)));
  tally.diffs++;
  if (bcir_diff_empty(&d)) tally.empty++;
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) { std::fprintf(stderr, "fuzz_diff: cannot read %s\n", argv[k]); return 2; }
      std::vector<uint8_t> bytes;
      int c;
      while ((c = std::fgetc(f)) != EOF) bytes.push_back(static_cast<uint8_t>(c));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    uint64_t state = 0x9E3779B97F4A7C15ull;   // a fixed stream: the same inputs on every host
    std::vector<uint8_t> bytes;
    for (size_t k = 0; k < 20000; k++) {
      bytes.clear();
      size_t len = 0;
      for (size_t j = 0; j < 160; j++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        if (j == 0) len = 4 + state % 150;
        else if (j <= len) bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_diff: %zu inputs, %zu diffs (%zu empty), %zu refused for range, %zu for capacity, %zu refused an "
              "allocation\n", tally.inputs, tally.diffs, tally.empty, tally.range, tally.capacity, tally.nomem);
  if (argc == 1 && (!tally.diffs || !tally.empty || !tally.range || !tally.capacity || !tally.nomem)) {
    std::printf("fuzz_diff: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
