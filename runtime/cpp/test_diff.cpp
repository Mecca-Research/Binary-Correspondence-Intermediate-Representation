//===- test_diff.cpp - the plan diff's contracts, and its text driver (PORT-6, bcir_diff.h) ---===//
//
// Two modes. With no argument: the facade's contracts -- a diff of two plans and of two schedules, a claim placed twice
// in one plan, a mixed pair, layouts and bounds, every refusal (INVALID, RANGE, CAPACITY), the bounds' sufficiency,
// determinism, and every allocation of a diff refused in turn (NOMEM, nothing leaked). With FILE: each case of
// test_cpp_diff.py's corpus diffed and printed in the text the oracle's `PlanDiff` prints there, which the parity test
// compares line for line.
//===----------------------------------------------------------------------===//
#include "bcir_diff.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
  } while (0)

struct Plan {
  int shape = BCIR_DIFF_PLAN;
  int64_t makespan = 0;
  std::vector<std::string> names;  // each step's candidate, which the step points into
  std::vector<bcir_diff_step> steps;
  void add(int64_t claim, int64_t stream, int64_t start, int64_t duration, const char *candidate = "scalar",
           int64_t width = 1, int64_t cost = 0) {
    names.emplace_back(candidate);
    steps.push_back({claim, stream, start, duration, nullptr, width, cost});
  }
  bcir_diff_plan view() {
    for (size_t i = 0; i < steps.size(); i++) steps[i].candidate = names[i].c_str();
    return {shape, steps.data(), steps.size(), makespan};
  }
};
struct Memory {
  std::vector<std::string> banks;
  std::vector<bcir_diff_row> rows;
  void add(int64_t rid, const char *bank, int64_t offset, int64_t size) {
    banks.emplace_back(bank);
    rows.push_back({rid, nullptr, offset, size});
  }
  bcir_diff_memory view() {
    for (size_t i = 0; i < rows.size(); i++) rows[i].bank = banks[i].c_str();
    return {rows.data(), rows.size()};
  }
};

// A diff into buffers of the sizes `bcir_diff_bounds` gives, each `short_by` fewer.
struct Diff {
  bcir_diff_status status = BCIR_DIFF_OK;
  bcir_diff d{};
  std::vector<bcir_diff_move> moved;
  std::vector<bcir_diff_reselection> reselected;
  std::vector<bcir_diff_repricing> repriced;
  std::vector<bcir_diff_relayout> relaid;
  std::vector<int64_t> added, removed;
};
Diff run(Plan &a, Plan &b, Memory *m0 = nullptr, Memory *m1 = nullptr, const int64_t *bounds = nullptr,
         const bcir_host_allocator *alloc = nullptr, size_t short_by = 0) {
  Diff r;
  bcir_diff_plan pa = a.view(), pb = b.view();
  bcir_diff_memory mem[2];
  if (m0) { mem[0] = m0->view(); mem[1] = m1->view(); }
  bcir_diff_capacity cap;
  bcir_diff_bounds(&pa, &pb, m0 ? mem : nullptr, &cap);
  auto sized = [&](size_t n) { return n >= short_by ? n - short_by : 0; };
  r.moved.resize(cap.moved + 1); r.reselected.resize(cap.reselected + 1); r.repriced.resize(cap.repriced + 1);
  r.relaid.resize(cap.relaid + 1); r.added.resize(cap.added + 1); r.removed.resize(cap.removed + 1);
  r.d.moved = r.moved.data(); r.d.cap_moved = sized(cap.moved);
  r.d.reselected = r.reselected.data(); r.d.cap_reselected = sized(cap.reselected);
  r.d.repriced = r.repriced.data(); r.d.cap_repriced = sized(cap.repriced);
  r.d.relaid = r.relaid.data(); r.d.cap_relaid = sized(cap.relaid);
  r.d.added = r.added.data(); r.d.cap_added = sized(cap.added);
  r.d.removed = r.removed.data(); r.d.cap_removed = sized(cap.removed);
  r.status = bcir_diff_plans(&pa, &pb, m0 ? mem : nullptr, bounds, alloc, &r.d);
  return r;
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

// Two plans of four claims: claim 1 moves, 2 is re-selected and re-priced, 3 only the first places, 4 only the second.
void two_plans(Plan &a, Plan &b) {
  a = Plan{}; b = Plan{};
  a.makespan = 30; b.makespan = 25;
  a.add(1, 0, 0, 10, "vec8", 8, 10);  b.add(1, 1, 0, 10, "vec8", 8, 10);
  a.add(2, 0, 10, 5, "vec8", 8, 5);   b.add(2, 0, 10, 5, "scalar", 1, 7);
  a.add(3, 1, 0, 4);                  b.add(4, 1, 4, 4);
}

void test_two_plans_diff_as_the_oracle_diffs_them() {
  Plan a, b; two_plans(a, b);
  Diff r = run(a, b);
  CHECK(r.status == BCIR_DIFF_OK);
  CHECK(r.d.n_moved == 1 && r.moved[0].claim_id == 1 && r.moved[0].before[0] == 0 && r.moved[0].after[0] == 1);
  CHECK(r.d.n_reselected == 1 && r.reselected[0].claim_id == 2 && !std::strcmp(r.reselected[0].before_candidate, "vec8"));
  CHECK(r.reselected[0].before_width == 8 && !std::strcmp(r.reselected[0].after_candidate, "scalar"));
  CHECK(r.d.n_repriced == 1 && r.repriced[0].claim_id == 2 && r.repriced[0].before == 5 && r.repriced[0].after == 7);
  CHECK(r.d.n_removed == 1 && r.removed[0] == 3 && r.d.n_added == 1 && r.added[0] == 4);
  CHECK(r.d.makespan[0] == 30 && r.d.makespan[1] == 25 && !r.d.has_lower_bound && !bcir_diff_empty(&r.d));
  Diff same = run(a, a);
  CHECK(same.status == BCIR_DIFF_OK && bcir_diff_empty(&same.d));
}

void test_a_schedule_has_no_selections_and_a_claim_placed_twice_is_where_its_last_step_is() {
  Plan a, b; two_plans(a, b);
  a.shape = BCIR_DIFF_SCHEDULE;  // a schedule beside a plan: placements alone
  Diff r = run(a, b);
  CHECK(r.status == BCIR_DIFF_OK && r.d.n_reselected == 0 && r.d.n_repriced == 0 && r.d.n_moved == 1);
  Plan c, d;
  c.add(7, 0, 0, 3); c.add(7, 2, 9, 3);  // placed twice: the second step is the claim's
  d.add(7, 2, 9, 3);
  Diff t = run(c, d);
  CHECK(t.status == BCIR_DIFF_OK && bcir_diff_empty(&t.d));
  Plan e; e.add(7, 0, 0, 3);
  Diff u = run(c, e);
  CHECK(u.status == BCIR_DIFF_OK && u.d.n_moved == 1 && u.moved[0].before[0] == 2 && u.moved[0].after[0] == 0);
}

void test_layouts_and_bounds() {
  Plan a, b; two_plans(a, b);
  Memory m0, m1;
  m0.add(5, "L1", 0, 64); m0.add(6, "L2", 64, 32); m0.add(9, "L1", 0, 8);
  m1.add(5, "L1", 0, 64); m1.add(6, "L1", 128, 32); m1.add(8, "L2", 0, 8);
  int64_t bounds[2] = {20, 24};
  Diff r = run(a, b, &m0, &m1, bounds);
  CHECK(r.status == BCIR_DIFF_OK && r.d.n_relaid == 1 && r.relaid[0].rid == 6);
  CHECK(!std::strcmp(r.relaid[0].before_bank, "L2") && !std::strcmp(r.relaid[0].after_bank, "L1"));
  CHECK(r.relaid[0].before_offset == 64 && r.relaid[0].after_offset == 128);
  CHECK(r.d.has_lower_bound && r.d.lower_bound[0] == 20 && r.d.lower_bound[1] == 24);
  Memory none;
  Diff s = run(a, b, &m0, &none);  // one side with no rows: nothing is laid out elsewhere
  CHECK(s.status == BCIR_DIFF_OK && s.d.n_relaid == 0);
}

void test_every_refusal() {
  Plan a, b; two_plans(a, b);
  bcir_diff_plan pa = a.view(), pb = b.view();
  bcir_diff d{};
  CHECK(bcir_diff_plans(nullptr, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_INVALID);
  CHECK(bcir_diff_plans(&pa, &pb, nullptr, nullptr, nullptr, nullptr) == BCIR_DIFF_ERR_INVALID);
  bcir_diff_plan bad = pa; bad.shape = 7;
  CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_INVALID);
  bad = pa; bad.steps = nullptr;
  CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_INVALID);
  std::vector<bcir_diff_step> steps(pa.steps, pa.steps + pa.n_steps);
  steps[0].candidate = nullptr;
  bad = pa; bad.steps = steps.data();
  CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_INVALID);
  bad.shape = BCIR_DIFF_SCHEDULE;  // a schedule's slot has no candidate to read: taken
  {
    std::vector<bcir_diff_move> mv(8); std::vector<int64_t> ad(8), rm(8);
    bcir_diff s{};
    s.moved = mv.data(); s.cap_moved = 8; s.added = ad.data(); s.cap_added = 8; s.removed = rm.data(); s.cap_removed = 8;
    CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &s) == BCIR_DIFF_OK && s.n_reselected == 0);
  }
  steps[0].candidate = "x"; steps[0].start = int64_t{1} << 62;
  bad = pa; bad.steps = steps.data();
  CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_RANGE);
  steps[0].start = -(int64_t{1} << 62);
  CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_RANGE);
  bad = pa; bad.makespan = INT64_MIN;
  CHECK(bcir_diff_plans(&bad, &pb, nullptr, nullptr, nullptr, &d) == BCIR_DIFF_ERR_RANGE);
  int64_t far[2] = {0, INT64_MAX};
  CHECK(bcir_diff_plans(&pa, &pb, nullptr, far, nullptr, &d) == BCIR_DIFF_ERR_RANGE);
  Memory m0, m1; m0.add(1, "L1", 0, 4); m1.add(1, "L1", 0, 4);
  bcir_diff_memory mem[2] = {m0.view(), m1.view()};
  mem[1].rows = nullptr;
  CHECK(bcir_diff_plans(&pa, &pb, mem, nullptr, nullptr, &d) == BCIR_DIFF_ERR_INVALID);
  std::vector<bcir_diff_row> rows(m1.rows); rows[0].bank = nullptr;
  mem[1] = {rows.data(), rows.size()};
  CHECK(bcir_diff_plans(&pa, &pb, mem, nullptr, nullptr, &d) == BCIR_DIFF_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_diff_plans(&pa, &pb, nullptr, nullptr, &broken, &d) == BCIR_DIFF_ERR_INVALID);
  // a list's buffer one short of the diff's: refused with nothing written, whichever list it is
  for (int which = 0; which < 5; which++) {
    std::vector<bcir_diff_move> mv(4); std::vector<bcir_diff_reselection> rs(4); std::vector<bcir_diff_repricing> rp(4);
    std::vector<int64_t> ad(4), rm(4);
    bcir_diff s{};
    s.moved = mv.data(); s.cap_moved = which == 0 ? 0 : 4;
    s.reselected = rs.data(); s.cap_reselected = which == 1 ? 0 : 4;
    s.repriced = rp.data(); s.cap_repriced = which == 2 ? 0 : 4;
    s.added = ad.data(); s.cap_added = which == 3 ? 0 : 4;
    s.removed = rm.data(); s.cap_removed = which == 4 ? 0 : 4;
    CHECK(bcir_diff_plans(&pa, &pb, nullptr, nullptr, nullptr, &s) == BCIR_DIFF_ERR_CAPACITY);
    CHECK(s.n_moved == 0 && s.n_reselected == 0 && s.n_repriced == 0 && s.n_added == 0 && s.n_removed == 0);
  }
  {  // ... and a list with entries to write and no buffer at all
    std::vector<bcir_diff_move> mv(4);
    bcir_diff s{};
    s.moved = nullptr; s.cap_moved = 4;
    CHECK(bcir_diff_plans(&pa, &pb, nullptr, nullptr, nullptr, &s) == BCIR_DIFF_ERR_CAPACITY);
  }
  // the bounds suffice: a diff into buffers of exactly their sizes is written
  Diff exact = run(a, b);
  CHECK(exact.status == BCIR_DIFF_OK);
}

void test_the_bounds_suffice_for_every_list_at_once() {
  Plan a, b;
  for (int64_t c = 0; c < 6; c++) { a.add(c, 0, c, 1, "vec8", 8, c); b.add(c, 1, c + 1, 2, "tile", 16, c + 1); }
  a.add(10, 0, 0, 1); b.add(11, 0, 0, 1);
  Memory m0, m1;
  for (int64_t r = 0; r < 4; r++) { m0.add(r, "L1", r, 4); m1.add(r, "L2", r, 4); }
  Diff r = run(a, b, &m0, &m1);
  CHECK(r.status == BCIR_DIFF_OK && r.d.n_moved == 6 && r.d.n_reselected == 6 && r.d.n_repriced == 6);
  CHECK(r.d.n_relaid == 4 && r.d.n_added == 1 && r.d.n_removed == 1);
}

void test_the_diff_is_deterministic() {
  Plan a, b; two_plans(a, b);
  Diff x = run(a, b), y = run(a, b);
  CHECK(x.status == y.status && x.d.n_moved == y.d.n_moved && x.d.n_added == y.d.n_added);
  CHECK(!std::memcmp(x.moved.data(), y.moved.data(), x.d.n_moved * sizeof(bcir_diff_move)));
}

void test_every_allocation_failed_in_turn() {
  Plan a, b;
  for (int64_t c = 0; c < 40; c++) { a.add(c, c % 3, c, 2, "vec8", 8, c); b.add(c + 3, c % 2, c, 2, "scalar", 1, c); }
  Memory m0, m1;
  for (int64_t r = 0; r < 20; r++) { m0.add(r, "L1", r, 8); m1.add(r, r % 2 ? "L1" : "L2", r, 8); }
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  Diff whole = run(a, b, &m0, &m1, nullptr, &al);
  CHECK(whole.status == BCIR_DIFF_OK && probe.attempts > 0 && probe.live == 0);
  for (size_t k = 1; k <= probe.attempts; k++) {
    Counting c; c.fail_at = k;
    bcir_host_allocator fa{&c, count_alloc, count_realloc, count_free};
    Diff r = run(a, b, &m0, &m1, nullptr, &fa);
    if (r.status != BCIR_DIFF_ERR_NOMEM || c.live != 0 || r.d.n_moved != 0) {
      std::fprintf(stderr, "allocation %zu of %zu refused: status %d, %zu live\n", k, probe.attempts, r.status, c.live);
      failures++;
    }
  }
}

// --- the text driver -------------------------------------------------------------------------------------------------
//
//   case
//   plan|schedule MAKESPAN               (twice: before, then after)
//   step CLAIM STREAM START DURATION CANDIDATE WIDTH COST
//   memory                               (optional: the rows that follow are the before plan's, until `memory`)
//   row RID BANK OFFSET SIZE
//   bounds LB0 LB1                       (optional)
//   end
//
// printed as the oracle's `PlanDiff` is in test_cpp_diff.py: one line a list entry, then the makespans and bounds.

int tool_fail(const char *why) { std::fprintf(stderr, "test_diff: %s\n", why); return 2; }

void print(const Diff &r) {
  if (r.status != BCIR_DIFF_OK) { std::printf("status %d\n", r.status); return; }
  for (size_t k = 0; k < r.d.n_moved; k++) {
    const bcir_diff_move &m = r.moved[k];
    std::printf("moved %lld %lld %lld %lld %lld %lld %lld\n", (long long)m.claim_id, (long long)m.before[0],
                (long long)m.before[1], (long long)m.before[2], (long long)m.after[0], (long long)m.after[1],
                (long long)m.after[2]);
  }
  for (size_t k = 0; k < r.d.n_reselected; k++) {
    const bcir_diff_reselection &s = r.reselected[k];
    std::printf("reselected %lld %s %lld %s %lld\n", (long long)s.claim_id, s.before_candidate,
                (long long)s.before_width, s.after_candidate, (long long)s.after_width);
  }
  for (size_t k = 0; k < r.d.n_repriced; k++)
    std::printf("repriced %lld %lld %lld\n", (long long)r.repriced[k].claim_id, (long long)r.repriced[k].before,
                (long long)r.repriced[k].after);
  for (size_t k = 0; k < r.d.n_relaid; k++) {
    const bcir_diff_relayout &l = r.relaid[k];
    std::printf("relaid %lld %s %lld %lld %s %lld %lld\n", (long long)l.rid, l.before_bank, (long long)l.before_offset,
                (long long)l.before_size, l.after_bank, (long long)l.after_offset, (long long)l.after_size);
  }
  std::printf("added");
  for (size_t k = 0; k < r.d.n_added; k++) std::printf(" %lld", (long long)r.added[k]);
  std::printf("\nremoved");
  for (size_t k = 0; k < r.d.n_removed; k++) std::printf(" %lld", (long long)r.removed[k]);
  std::printf("\nmakespan %lld %lld regret %lld\n", (long long)r.d.makespan[0], (long long)r.d.makespan[1],
              (long long)(r.d.makespan[1] - r.d.makespan[0]));
  if (r.d.has_lower_bound)
    std::printf("bound %lld %lld tightened %lld\n", (long long)r.d.lower_bound[0], (long long)r.d.lower_bound[1],
                (long long)(r.d.lower_bound[1] - r.d.lower_bound[0]));
  else
    std::printf("bound none\n");
  std::printf("empty %d\n", bcir_diff_empty(&r.d));
}

int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line;
  Plan plans[2]; Memory mems[2]; int64_t bounds[2] = {0, 0};
  int n_plans = 0, n_mems = 0; bool has_bounds = false, open = false;
  try {
    while (std::getline(in, line)) {
      std::istringstream ls(line); std::string kw;
      if (!(ls >> kw)) continue;
      if (kw == "case") {
        plans[0] = Plan{}; plans[1] = Plan{}; mems[0] = Memory{}; mems[1] = Memory{};
        n_plans = 0; n_mems = 0; has_bounds = false; open = true;
        continue;
      }
      if (!open) return tool_fail("text before a case");
      if (kw == "plan" || kw == "schedule") {
        if (n_plans == 2) return tool_fail("a third plan");
        Plan &p = plans[n_plans++];
        p.shape = kw == "plan" ? BCIR_DIFF_PLAN : BCIR_DIFF_SCHEDULE;
        ls >> p.makespan;
      } else if (kw == "step") {
        if (!n_plans) return tool_fail("a step before its plan");
        int64_t claim, stream, start, duration, width, cost; std::string candidate;
        ls >> claim >> stream >> start >> duration >> candidate >> width >> cost;
        plans[n_plans - 1].add(claim, stream, start, duration, candidate.c_str(), width, cost);
      } else if (kw == "memory") {
        if (n_mems == 2) return tool_fail("a third memory plan");
        n_mems++;
      } else if (kw == "row") {
        if (!n_mems) return tool_fail("a row before its memory plan");
        int64_t rid, offset, size; std::string bank;
        ls >> rid >> bank >> offset >> size;
        mems[n_mems - 1].add(rid, bank.c_str(), offset, size);
      } else if (kw == "bounds") {
        ls >> bounds[0] >> bounds[1]; has_bounds = true;
      } else if (kw == "end") {
        if (n_plans != 2 || (n_mems != 0 && n_mems != 2)) return tool_fail("an incomplete case");
        Diff r = run(plans[0], plans[1], n_mems ? &mems[0] : nullptr, n_mems ? &mems[1] : nullptr,
                     has_bounds ? bounds : nullptr);
        print(r);
        open = false;
        continue;
      } else {
        return tool_fail("malformed line");
      }
      if (ls.fail()) return tool_fail("malformed line");
      std::string rest;
      if (ls >> rest) return tool_fail("trailing text");
    }
  } catch (...) {
    return tool_fail("malformed input");
  }
  return open ? tool_fail("a case without its end") : 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  if (argc != 1) { std::fprintf(stderr, "usage: test_diff [FILE]\n"); return 2; }
  test_two_plans_diff_as_the_oracle_diffs_them();
  test_a_schedule_has_no_selections_and_a_claim_placed_twice_is_where_its_last_step_is();
  test_layouts_and_bounds();
  test_every_refusal();
  test_the_bounds_suffice_for_every_list_at_once();
  test_the_diff_is_deterministic();
  test_every_allocation_failed_in_turn();
  if (failures) { std::printf("test_diff: %d FAILED\n", failures); return 1; }
  std::printf("test_diff: OK\n");
  return 0;
}
