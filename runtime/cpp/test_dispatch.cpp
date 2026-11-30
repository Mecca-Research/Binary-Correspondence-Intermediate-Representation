//===- test_dispatch.cpp - the dispatch law's contracts, and its text driver (PORT-6, bcir_dispatch.h) ---------===//
//
// Two modes. With no argument: the facade's contracts -- every cell of the table and every branch of the law with its
// reason, the value law's arithmetic against a reference of its own (native 128-bit words where the compiler has
// them) up to the 64-bit edges, the longest reason inside BCIR_DP_REASON_MAX, a short reason buffer, every refusal,
// the census law (a permutation, a member removed, added or duplicated, short index buffers), determinism, and every
// allocation of the census check refused in turn (NOMEM, nothing leaked, nothing written). With FILE: each case of
// test_cpp_dispatch.py's corpus run and printed in the text the oracle's answer prints there, which the parity test
// compares line for line.
//===----------------------------------------------------------------------===//
#include "bcir_dispatch.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

const char *const kKinds[] = {"path", "schedule", "memory", "selection", "joint"};
const char *const kRails[] = {"fast", "proof", "measured"};
const char *const kStops[] = {"optimal", "budget", "heuristic", "measured", "value"};

struct Out {
  char text[BCIR_DP_REASON_MAX];
  bcir_dp_decision d{};
  Out() { reset(); }
  void reset() {
    std::memset(text, '#', sizeof text);
    d = bcir_dp_decision{};
    d.kind = d.requested = d.rail = d.expected = -7;
    d.size = d.budget = -7;
    d.reason = text;
    d.cap_reason = sizeof text;
    d.n_reason = 999999;
  }
  std::string reason() const { return std::string(text, d.n_reason); }
};

bcir_dp_request req(int kind, int64_t size, int requested = 2, int64_t budget = BCIR_DP_DEFAULT_BUDGET,
                    const char *workload = nullptr, int64_t evidence = 0) {
  return {kind, size, requested, budget, workload, evidence};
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

// --- the table and the law ------------------------------------------------------------------------------------------

void test_every_cell_of_the_table() {
  // (kind, fast solver, fast units, proof solver, proof units, the bounded size, its unit's last word)
  struct Row { const char *fs, *fu, *ps, *pu; int64_t bounded; const char *word; };
  const Row rows[5] = {
      {"optimize", "relaxations", "optimize", "relaxations", int64_t{1} << 62, "relaxations"},
      {"schedule_eft", "placements", "exact_schedule", "expansions", 64, "expansions"},
      {"first_fit_layout", "placements", "exact_layout", "candidate placements", 512, "placements"},
      {"optimize_scheduled", "trials", "exact_selection", "assignments", 12, "assignments"},
      {"sequential_plan", "placements", "joint_optimum", "nodes", 4, "nodes"},
  };
  Out o;
  for (int k = 0; k < 5; k++) {
    const Row &r = rows[k];
    bcir_dp_request q = req(k, r.bounded);
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK);
    CHECK(o.d.rail == BCIR_DP_PROOF && !std::strcmp(o.d.solver, r.ps) && !std::strcmp(o.d.units, r.pu));
    CHECK(o.d.expected == 1 && o.d.kind == k && o.d.size == r.bounded && o.d.requested == 2);
    CHECK(o.d.budget == BCIR_DP_DEFAULT_BUDGET && o.text[o.d.n_reason] == '\0');
    CHECK(o.reason() == "the proof rail is expected to close at " + std::to_string(r.bounded) + " <= " +
                            std::to_string(r.bounded) + " " + r.word + " within the budget");
    q.size = r.bounded + 1;
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_PROOF && o.d.expected == 2);
    CHECK(o.reason() == "the proof rail is bounded by its budget above " + std::to_string(r.bounded) +
                            ": expect a budget stop with an explicit gap");
    q = req(k, 4, 4);
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_FAST && o.d.expected == 4);
    CHECK(!std::strcmp(o.d.solver, r.fs) && !std::strcmp(o.d.units, r.fu) && o.d.budget == BCIR_DP_DEFAULT_BUDGET);
    CHECK(o.reason() == "a heuristic incumbent was asked for: the fast rail places once");
    q = req(k, 4, 1, 0);
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_FAST && o.d.expected == 4);
    CHECK(o.d.budget == 0 && o.reason() == "no work budget was granted: the fast rail places once and no bound is "
                                           "searched");
    // TMSAO-3: the workload, then the measured solver, then the evidence
    q = req(k, 4, 3);
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_FAST && o.d.expected == 4);
    CHECK(o.reason() == "a measured-best claim ranges over the workload component W (G13) and none was declared: the "
                        "fast rail places once");
    q = req(k, 4, 3, 9, "w0", 0);
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_FAST && o.d.budget == 9);
    const bool measured = k == BCIR_DP_PATH || k == BCIR_DP_SELECTION;
    if (measured)
      CHECK(o.reason() == "the corpus holds no measured plan for this (program, target, workload): the fast rail places "
                          "once");
    else
      CHECK(o.reason() == std::string("the measured rail ranks whole plans and a ") + kKinds[k] +
                              " region is not one (no measured solver): the fast rail places once");
    q.evidence = 3;
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK);
    if (measured) {
      CHECK(o.d.rail == BCIR_DP_MEASURED && o.d.expected == 3 && !std::strcmp(o.d.solver, "measured_best"));
      CHECK(!std::strcmp(o.d.units, "samples") && o.d.budget == 9);
      CHECK(o.reason() == "the measured rail ranks the census by the corpus's 3 measured plans for this scope; TMSAO-3 "
                          "is granted only under the two-target rule (attested silicon on two materially different "
                          "targets with counters), TMSAO-4 with the reason otherwise");
    } else {
      CHECK(o.d.rail == BCIR_DP_FAST && o.d.expected == 4);
    }
  }
}

void test_the_value_law_and_its_reasons() {
  Out o;
  bcir_dp_request q = req(BCIR_DP_MEMORY, 7, 1, 1000);
  bcir_dp_value once{1, 1, 1};
  CHECK(bcir_dp_dispatch_by_value(&q, 64, 64, &once, &o.d) == BCIR_DP_OK);
  CHECK(o.d.rail == BCIR_DP_FAST && o.d.expected == 1 && o.d.budget == 0 && !std::strcmp(o.d.solver, "first_fit_layout"));
  CHECK(o.reason() == "the fast rail's incumbent 64 meets the lower bound: it is optimal and no search is priced");
  int stop = -1, granted = -1;
  CHECK(bcir_dp_priced_out(&o.d, &stop, &granted) == BCIR_DP_OK && stop == BCIR_DP_STOP_OPTIMAL && granted == 1);
  bcir_dp_value cheap{1, 5, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&q, 64, 60, &cheap, &o.d) == BCIR_DP_OK);
  CHECK(o.d.rail == BCIR_DP_FAST && o.d.expected == 2 && o.d.budget == 0);
  CHECK(o.reason() == "a gap of 4 over 1 executions repays 4 cost units, less than one work unit at 5: no search is "
                      "priced and the gap is stated");
  CHECK(bcir_dp_priced_out(&o.d, &stop, &granted) == BCIR_DP_OK && stop == BCIR_DP_STOP_VALUE && granted == 2);
  bcir_dp_value thirty{30, 1, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&q, 64, 60, &thirty, &o.d) == BCIR_DP_OK);
  CHECK(o.d.rail == BCIR_DP_PROOF && o.d.budget == 120 && o.d.expected == 1);
  CHECK(o.reason() == "the proof rail is expected to close at 7 <= 512 placements within the budget; the budget is "
                      "priced by value: min(1000, 30 x 4 / 1) = 120 candidate placements");
  bcir_dp_value third{2, 6, 9};  // 2/3, printed reduced
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&q, 64, 60, &third, &o.d) == BCIR_DP_OK && o.d.budget == 12);
  CHECK(o.reason() == "the proof rail is expected to close at 7 <= 512 placements within the budget; the budget is "
                      "priced by value: min(1000, 2 x 4 / 2/3) = 12 candidate placements");
  // a request the table does not send to the proof rail is its answer, an unsound bound and all
  for (int asked : {3, 4}) {
    bcir_dp_request h = req(BCIR_DP_MEMORY, 7, asked, 1000);
    Out a, b;
    CHECK(bcir_dp_dispatch_by_value(&h, 0, 64, &once, &a.d) == BCIR_DP_OK);
    CHECK(bcir_dp_dispatch(&h, &b.d) == BCIR_DP_OK && a.reason() == b.reason() && a.d.rail == b.d.rail);
  }
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&q, 0, 64, &once, &o.d) == BCIR_DP_ERR_UNSOUND && o.d.rail == -7);
  CHECK(o.text[0] == '#');
}

#if defined(__SIZEOF_INT128__)
__extension__ typedef unsigned __int128 u128;
// The value law's budget, computed in the compiler's own 128-bit words: the reference.
int64_t reference(int64_t requested, int64_t incumbent, int64_t lower, int64_t e, int64_t num, int64_t den) {
  const uint64_t gap = static_cast<uint64_t>(incumbent) - static_cast<uint64_t>(lower);
  if (gap == 0) return 0;
  u128 p = static_cast<u128>(static_cast<uint64_t>(e)) * gap, r = 0;
  if (__builtin_mul_overflow(p, static_cast<u128>(static_cast<uint64_t>(den)), &r)) return requested;
  const u128 a = r / static_cast<u128>(static_cast<uint64_t>(num));
  return a > static_cast<u128>(INT64_MAX) ? requested : (static_cast<int64_t>(a) < requested ? static_cast<int64_t>(a)
                                                                                              : requested);
}
#endif

void test_the_value_law_is_exact_to_the_edges() {
  int64_t b = -1;
  bcir_dp_value v{3, 2, 1};
  CHECK(bcir_dp_priced_budget(100, 10, 10, &v, &b) == BCIR_DP_OK && b == 0);
  CHECK(bcir_dp_priced_budget(100, 10, 4, &v, &b) == BCIR_DP_OK && b == 9);   // 3 x 6 / 2
  CHECK(bcir_dp_priced_budget(5, 10, 4, &v, &b) == BCIR_DP_OK && b == 5);     // the caller's budget
  CHECK(bcir_dp_priced_budget(-5, 10, 4, &v, &b) == BCIR_DP_OK && b == -5);   // the oracle's min, unchecked
  CHECK(bcir_dp_priced_budget(100, 4, 10, &v, &b) == BCIR_DP_ERR_UNSOUND && b == -5);
  // a gap past 63 bits, and a product past 128
  bcir_dp_value big{INT64_MAX, 1, INT64_MAX};
  CHECK(bcir_dp_priced_budget(INT64_MAX, INT64_MAX, INT64_MIN, &big, &b) == BCIR_DP_OK && b == INT64_MAX);
  bcir_dp_value dear{INT64_MAX, INT64_MAX, 1};
  // executions x (2^64 - 1) / executions = 2^64 - 1: past every budget, so the caller's
  CHECK(bcir_dp_priced_budget(INT64_MAX, INT64_MAX, INT64_MIN, &dear, &b) == BCIR_DP_OK && b == INT64_MAX);
  CHECK(bcir_dp_priced_budget(7, INT64_MAX, INT64_MIN, &dear, &b) == BCIR_DP_OK && b == 7);
  bcir_dp_value none{0, 1, 1};
  CHECK(bcir_dp_priced_budget(100, 10, 4, &none, &b) == BCIR_DP_OK && b == 0);
#if defined(__SIZEOF_INT128__)
  std::mt19937_64 rng(11);
  const int64_t edges[] = {0, 1, 2, 3, 7, 1000, INT64_MAX / 3, INT64_MAX - 1, INT64_MAX, -1, -1000, INT64_MIN / 2,
                           INT64_MIN + 1, INT64_MIN};
  auto pick = [&](bool positive) {
    int64_t x = (rng() & 1) ? edges[rng() % (sizeof edges / sizeof *edges)] : static_cast<int64_t>(rng() >> (rng() % 64));
    if (positive && x < 1) x = x == INT64_MIN ? INT64_MAX : (x == 0 ? 1 : -x);
    return x;
  };
  for (int k = 0; k < 200000; k++) {
    const int64_t requested = pick(false), incumbent = pick(false), lower = pick(false);
    bcir_dp_value w{pick(true) - (rng() % 5 == 0 ? 1 : 0), pick(true), pick(true)};  // executions 0 now and then
    int64_t got = -99;
    const bcir_dp_status s = bcir_dp_priced_budget(requested, incumbent, lower, &w, &got);
    if (lower > incumbent) {
      CHECK(s == BCIR_DP_ERR_UNSOUND && got == -99);
      continue;
    }
    // the reference reads the reduced price: the floor of one rational is the floor of any spelling of it
    CHECK(s == BCIR_DP_OK && got == reference(requested, incumbent, lower, w.executions, w.price_num, w.price_den));
  }
#endif
}

void test_the_longest_reason_fits() {
  // the longest sentence the law writes: a priced proof reason with every number at its widest
  Out o;
  bcir_dp_request q = req(BCIR_DP_MEMORY, 0, 1, INT64_MAX);
  bcir_dp_value v{INT64_MAX - 1, INT64_MAX, INT64_MAX - 2};  // coprime: printed as two 19-digit parts
  CHECK(bcir_dp_dispatch_by_value(&q, INT64_MAX, INT64_MIN, &v, &o.d) == BCIR_DP_OK);
  CHECK(o.d.n_reason < BCIR_DP_REASON_MAX && o.d.n_reason > 200);
  q.requested = 3;
  q.workload = "w";
  q.evidence = INT64_MAX;
  q.kind = BCIR_DP_SELECTION;
  o.reset();
  CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_OK && o.d.n_reason < BCIR_DP_REASON_MAX);
  // a gap of 2^64 - 1 stated: executions x gap past 64 bits, printed exactly
  bcir_dp_request p = req(BCIR_DP_SCHEDULE, 6, 1, 1);
  bcir_dp_value huge{INT64_MAX, INT64_MAX, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&p, INT64_MAX, INT64_MIN, &huge, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_PROOF);
  CHECK(o.d.budget == 1);
  bcir_dp_value tiny{1, INT64_MAX, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&p, 1000, 0, &tiny, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_FAST);
  CHECK(o.reason() == "a gap of 1000 over 1 executions repays 1000 cost units, less than one work unit at "
                      "9223372036854775807: no search is priced and the gap is stated");
  bcir_dp_value wide{INT64_MAX, INT64_MAX, 1};
  bcir_dp_request z = req(BCIR_DP_SCHEDULE, 6, 1, 1);
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&z, -1, INT64_MIN, &wide, &o.d) == BCIR_DP_OK);  // gap 2^63 - 1: budget 1
  CHECK(o.d.budget == 1 && o.reason().find("min(1, 9223372036854775807 x 9223372036854775807 / "
                                           "9223372036854775807) = 1 expansions") != std::string::npos);
  bcir_dp_value slight{2, INT64_MAX, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&z, INT64_MAX, -2, &slight, &o.d) == BCIR_DP_OK);  // gap 2^63 + 1: 2 x gap / max = 2
  CHECK(o.d.budget == 1 && o.reason().find("min(1, 2 x 9223372036854775809 / 9223372036854775807)") != std::string::npos);
  bcir_dp_value half{1, 2, 1};
  bcir_dp_request one = req(BCIR_DP_SCHEDULE, 6, 1, 5);
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&one, 1, 0, &half, &o.d) == BCIR_DP_OK && o.d.rail == BCIR_DP_FAST);
  CHECK(o.reason() == "a gap of 1 over 1 executions repays 1 cost units, less than one work unit at 2: no search is "
                      "priced and the gap is stated");
  bcir_dp_value much{INT64_MAX, INT64_MAX, INT64_MAX - 1};
  o.reset();
  // a gap of 1 repays (2^63 - 1) x (2^63 - 2) / (2^63 - 1) = 2^63 - 2 units: the request's 5
  CHECK(bcir_dp_dispatch_by_value(&one, INT64_MAX, INT64_MAX - 1, &much, &o.d) == BCIR_DP_OK);
  CHECK(o.d.rail == BCIR_DP_PROOF && o.d.budget == 5);
  CHECK(o.reason().find("min(5, 9223372036854775807 x 1 / 9223372036854775807/9223372036854775806) = 5 expansions") !=
        std::string::npos);
  bcir_dp_value dearest{1, INT64_MAX, INT64_MAX - 1};  // 1 x 1 x (2^63 - 2) / (2^63 - 1) = 0: stated
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&one, INT64_MAX, INT64_MAX - 1, &dearest, &o.d) == BCIR_DP_OK);
  CHECK(o.d.rail == BCIR_DP_FAST && o.d.expected == 2);
  CHECK(o.reason() == "a gap of 1 over 1 executions repays 1 cost units, less than one work unit at "
                      "9223372036854775807/9223372036854775806: no search is priced and the gap is stated");
  bcir_dp_value both{INT64_MAX, 3, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&one, INT64_MAX, INT64_MIN, &both, &o.d) == BCIR_DP_OK && o.d.budget == 5);
  CHECK(o.reason().find("min(5, 9223372036854775807 x 18446744073709551615 / 3) = 5 expansions") != std::string::npos);
  bcir_dp_value once{1, 1, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&one, INT64_MAX, INT64_MIN, &once, &o.d) == BCIR_DP_OK && o.d.budget == 5);
  CHECK(o.reason().find("min(5, 1 x 18446744073709551615 / 1) = 5") != std::string::npos);
  bcir_dp_value cheaper{1, INT64_MAX, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&one, INT64_MAX, 0, &cheaper, &o.d) == BCIR_DP_OK && o.d.budget == 1);
  bcir_dp_value dearer{2, INT64_MAX, 1};
  o.reset();
  CHECK(bcir_dp_dispatch_by_value(&one, INT64_MAX - 1, INT64_MIN, &dearer, &o.d) == BCIR_DP_OK);
  CHECK(o.d.budget == 4);  // 2 x (2^64 - 2) / (2^63 - 1) = 4 exactly
}

void test_a_short_reason_buffer() {
  Out o;
  bcir_dp_request q = req(BCIR_DP_PATH, 3, 4);
  o.d.cap_reason = 10;
  CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_ERR_CAPACITY);
  CHECK(o.d.n_reason == std::strlen("a heuristic incumbent was asked for: the fast rail places once"));
  CHECK(o.d.rail == -7 && o.d.kind == -7 && o.text[0] == '#');
  o.reset();
  o.d.cap_reason = std::strlen("a heuristic incumbent was asked for: the fast rail places once");  // no room for the NUL
  CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_ERR_CAPACITY && o.text[0] == '#');
  o.reset();
  o.d.reason = nullptr;
  CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_ERR_CAPACITY && o.d.rail == -7);
}

void test_every_refusal() {
  Out o;
  bcir_dp_value once{1, 1, 1};
  const bcir_dp_request bad[] = {
      req(-1, 1), req(5, 1), req(0, -1), req(0, 1, 0), req(0, 1, 5), req(0, 1, 2, -5), req(0, 1, 3, 9, "", 1),
      req(0, 1, 3, 9, "w", -1),
  };
  for (const bcir_dp_request &q : bad) {
    o.reset();
    CHECK(bcir_dp_dispatch(&q, &o.d) == BCIR_DP_ERR_INVALID && o.d.rail == -7 && o.d.n_reason == 999999);
    CHECK(bcir_dp_dispatch_by_value(&q, 5, 4, &once, &o.d) == BCIR_DP_ERR_INVALID && o.d.rail == -7);
  }
  bcir_dp_request good = req(BCIR_DP_JOINT, 3, 1, 10);
  CHECK(bcir_dp_dispatch(nullptr, &o.d) == BCIR_DP_ERR_INVALID);
  CHECK(bcir_dp_dispatch(&good, nullptr) == BCIR_DP_ERR_INVALID);
  CHECK(bcir_dp_dispatch_by_value(&good, 5, 4, nullptr, &o.d) == BCIR_DP_ERR_INVALID);
  const bcir_dp_value values[] = {{-1, 1, 1}, {3, 0, 1}, {3, -2, 1}, {3, 1, 0}, {3, 1, -1}};
  int64_t b = -3;
  for (const bcir_dp_value &v : values) {
    // a value refused whatever the rail: the oracle builds it before it asks
    bcir_dp_request h = req(BCIR_DP_JOINT, 3, 4, 10);
    CHECK(bcir_dp_dispatch_by_value(&h, 5, 4, &v, &o.d) == BCIR_DP_ERR_INVALID && o.d.rail == -7);
    CHECK(bcir_dp_priced_budget(10, 5, 4, &v, &b) == BCIR_DP_ERR_INVALID && b == -3);
  }
  CHECK(bcir_dp_priced_budget(10, 5, 4, &once, nullptr) == BCIR_DP_ERR_INVALID);
  int stop = -1, granted = -1;
  bcir_dp_decision unset{};
  CHECK(bcir_dp_priced_out(&unset, &stop, &granted) == BCIR_DP_ERR_INVALID && stop == -1);
  CHECK(bcir_dp_priced_out(nullptr, &stop, &granted) == BCIR_DP_ERR_INVALID);
  unset.expected = 3;
  CHECK(bcir_dp_priced_out(&unset, &stop, &granted) == BCIR_DP_OK && stop == BCIR_DP_STOP_HEURISTIC && granted == 4);
  CHECK(bcir_dp_priced_out(&unset, nullptr, &granted) == BCIR_DP_ERR_INVALID);
}

// --- the census -----------------------------------------------------------------------------------------------------

std::vector<bcir_dp_member> members(const std::vector<std::string> &names) {
  std::vector<bcir_dp_member> out;
  for (const std::string &n : names) out.push_back({n.data(), n.size()});
  return out;
}

bcir_dp_status rank(const std::vector<std::string> &census, const std::vector<std::string> *order,
                    std::vector<size_t> &removed, std::vector<size_t> &added, const bcir_host_allocator *al = nullptr,
                    size_t cap = 16) {
  std::vector<bcir_dp_member> c = members(census), o = order ? members(*order) : std::vector<bcir_dp_member>{};
  removed.assign(16, 99);
  added.assign(16, 99);
  bcir_dp_census_error e{removed.data(), cap, 77, added.data(), cap, 77};
  static const bcir_dp_member none{};  // a ranker's empty order is a pointer to no member, not NULL (no ranker)
  const bcir_dp_status s = bcir_dp_ranked(c.data(), c.size(), order ? (o.empty() ? &none : o.data()) : nullptr,
                                          o.size(), al, &e);
  if (s == BCIR_DP_ERR_CENSUS) {
    removed.resize(e.n_removed);
    added.resize(e.n_added);
  } else if (s == BCIR_DP_ERR_CAPACITY) {
    removed.assign(1, e.n_removed);
    added.assign(1, e.n_added);
  }
  return s;
}

void test_the_census_law() {
  const std::vector<std::string> census = {"perf", "energy", "balanced", "latency"};
  std::vector<size_t> r, a;
  CHECK(rank(census, nullptr, r, a) == BCIR_DP_OK && r.size() == 16 && r[0] == 99);
  std::vector<std::string> perm = {"latency", "perf", "balanced", "energy"};
  CHECK(rank(census, &perm, r, a) == BCIR_DP_OK && r[0] == 99);
  std::vector<std::string> removed = {"latency", "perf", "balanced"};
  CHECK(rank(census, &removed, r, a) == BCIR_DP_ERR_CENSUS && r == std::vector<size_t>{1} && a.empty());
  std::vector<std::string> added = {"latency", "perf", "balanced", "energy", "thermal"};
  CHECK(rank(census, &added, r, a) == BCIR_DP_ERR_CENSUS && r.empty() && a == std::vector<size_t>{4});
  std::vector<std::string> swapped = {"latency", "perf", "balanced", "power"};
  CHECK(rank(census, &swapped, r, a) == BCIR_DP_ERR_CENSUS && r == std::vector<size_t>{1} && a == std::vector<size_t>{3});
  // a duplicate in place of a member: equal lengths, unequal multisets; the oracle's lists name what membership sees
  std::vector<std::string> dup = {"latency", "perf", "perf", "energy"};
  CHECK(rank(census, &dup, r, a) == BCIR_DP_ERR_CENSUS && r == std::vector<size_t>{2} && a.empty());
  const std::vector<std::string> twice = {"a", "a", "b"};
  std::vector<std::string> other = {"a", "b", "b"};
  CHECK(rank(twice, &other, r, a) == BCIR_DP_ERR_CENSUS && r.empty() && a.empty());
  std::vector<std::string> same = {"b", "a", "a"};
  CHECK(rank(twice, &same, r, a) == BCIR_DP_OK);
  std::vector<std::string> empty;
  CHECK(rank(empty, &empty, r, a) == BCIR_DP_OK);
  CHECK(rank(census, &empty, r, a) == BCIR_DP_ERR_CENSUS && r == (std::vector<size_t>{0, 1, 2, 3}) && a.empty());
  // members are their bytes: an embedded NUL, and the empty member
  const std::vector<std::string> bytes = {std::string("a\0b", 3), ""};
  std::vector<std::string> prefix = {"", "a"};
  CHECK(rank(bytes, &prefix, r, a) == BCIR_DP_ERR_CENSUS && r == std::vector<size_t>{0} && a == std::vector<size_t>{1});
  // short index buffers: both counts, nothing else
  CHECK(rank(census, &empty, r, a, nullptr, 3) == BCIR_DP_ERR_CAPACITY && r[0] == 4 && a[0] == 0);
  // refusals
  bcir_dp_census_error e{};
  bcir_dp_member holes[1] = {{nullptr, 2}};
  CHECK(bcir_dp_ranked(holes, 1, nullptr, 0, nullptr, &e) == BCIR_DP_ERR_INVALID);
  CHECK(bcir_dp_ranked(nullptr, 1, nullptr, 0, nullptr, &e) == BCIR_DP_ERR_INVALID);
  CHECK(bcir_dp_ranked(nullptr, 0, nullptr, 3, nullptr, &e) == BCIR_DP_ERR_INVALID);
  CHECK(bcir_dp_ranked(nullptr, 0, nullptr, 0, nullptr, nullptr) == BCIR_DP_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  std::vector<bcir_dp_member> c = members(census);
  CHECK(bcir_dp_ranked(c.data(), c.size(), c.data(), c.size(), &broken, &e) == BCIR_DP_ERR_INVALID);
}

void test_every_answer_is_deterministic() {
  std::mt19937_64 rng(5);
  for (int k = 0; k < 2000; k++) {
    bcir_dp_request q = req(static_cast<int>(rng() % 5), static_cast<int64_t>(rng() % 600), 1 + static_cast<int>(rng() % 4),
                            static_cast<int64_t>(rng() % 3000), (rng() & 1) ? "w" : nullptr,
                            static_cast<int64_t>(rng() % 3));
    bcir_dp_value v{static_cast<int64_t>(rng() % 50), 1 + static_cast<int64_t>(rng() % 9),
                    1 + static_cast<int64_t>(rng() % 9)};
    const int64_t lower = static_cast<int64_t>(rng() % 100), incumbent = lower + static_cast<int64_t>(rng() % 30);
    Out a, b;
    CHECK(bcir_dp_dispatch_by_value(&q, incumbent, lower, &v, &a.d) == BCIR_DP_OK);
    CHECK(bcir_dp_dispatch_by_value(&q, incumbent, lower, &v, &b.d) == BCIR_DP_OK);
    CHECK(a.reason() == b.reason() && a.d.budget == b.d.budget && a.d.rail == b.d.rail && a.d.expected == b.d.expected);
    // the value law never grants more than the request, and never more than the gap repays
    CHECK(a.d.budget <= q.budget);
    if (a.d.rail == BCIR_DP_PROOF) {
      int64_t want = -1;
      CHECK(bcir_dp_priced_budget(q.budget, incumbent, lower, &v, &want) == BCIR_DP_OK && want == a.d.budget);
    }
  }
}

void test_every_allocation_failed_in_turn() {
  const std::vector<std::string> census = {"perf", "energy", "balanced", "latency", "power"};
  const std::vector<std::string> orders[] = {{"power", "latency", "balanced", "energy", "perf"},
                                             {"power", "latency", "x", "energy", "perf"}};
  for (const auto &order : orders) {
    std::vector<size_t> r0, a0;
    const bcir_dp_status want = rank(census, &order, r0, a0);
    size_t attempts = 0;
    {
      Counting c;
      bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
      std::vector<size_t> r, a;
      CHECK(rank(census, &order, r, a, &al) == want && r == r0 && a == a0 && c.live == 0);
      attempts = c.attempts;
    }
    CHECK(attempts > 0);
    for (size_t fail = 1; fail <= attempts; fail++) {
      Counting c;
      c.fail_at = fail;
      bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
      std::vector<size_t> r, a;
      CHECK(rank(census, &order, r, a, &al) == BCIR_DP_ERR_NOMEM && c.live == 0);
      CHECK(r.size() == 16 && r[0] == 99 && a[0] == 99);  // nothing written
    }
  }
}

// --- the text driver ------------------------------------------------------------------------------------------------

int tool_fail(const char *why) {
  std::fprintf(stderr, "test_dispatch: %s\n", why);
  return 2;
}

int index_of(const std::string &name, const char *const *names, int n) {
  for (int k = 0; k < n; k++)
    if (name == names[k]) return k;
  return 99;  // a name outside the table: refused
}

int class_of(const std::string &name) {
  if (name.size() == 7 && name.compare(0, 6, "TMSAO-") == 0 && name[6] >= '1' && name[6] <= '4') return name[6] - '0';
  return 0;  // refused
}

const char *error_word(bcir_dp_status s) {
  switch (s) {
    case BCIR_DP_ERR_INVALID: return "invalid";
    case BCIR_DP_ERR_UNSOUND: return "unsound";
    case BCIR_DP_ERR_CENSUS: return "census";
    case BCIR_DP_ERR_NOMEM: return "nomem";
    case BCIR_DP_ERR_CAPACITY: return "capacity";
    default: return "?";
  }
}

void print_decision(const bcir_dp_decision &d) {
  int stop = 0, granted = 0;
  bcir_dp_priced_out(&d, &stop, &granted);
  std::printf("decision|%s|%lld|TMSAO-%d|%lld|%s|%s|%s|TMSAO-%d|%s|TMSAO-%d|%s\n", kKinds[d.kind],
              static_cast<long long>(d.size), d.requested, static_cast<long long>(d.budget), kRails[d.rail], d.solver,
              d.units, d.expected, kStops[stop], granted, d.reason);
}

// `dispatch KIND SIZE CLASS BUDGET WORKLOAD EVIDENCE`, `value` the same then `INCUMBENT LOWER EXECUTIONS NUM DEN`,
// `priced REQUESTED INCUMBENT LOWER EXECUTIONS NUM DEN`, `ranked N MEMBER... M MEMBER...` (M `-`: no ranker). A
// WORKLOAD of `-` is none, `=` the empty digest.
int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kw;
    if (!(ls >> kw)) continue;
    if (kw == "dispatch" || kw == "value") {
      std::string kind, cls, workload;
      long long size = 0, budget = 0, evidence = 0;
      if (!(ls >> kind >> size >> cls >> budget >> workload >> evidence)) return tool_fail("a malformed request");
      const std::string digest = workload == "=" ? "" : workload;
      bcir_dp_request q{index_of(kind, kKinds, 5), size, class_of(cls), budget,
                        workload == "-" ? nullptr : digest.c_str(), evidence};
      Out o;
      bcir_dp_status s;
      if (kw == "value") {
        long long incumbent = 0, lower = 0, e = 0, num = 0, den = 0;
        if (!(ls >> incumbent >> lower >> e >> num >> den)) return tool_fail("a malformed value");
        bcir_dp_value v{e, num, den};
        s = bcir_dp_dispatch_by_value(&q, incumbent, lower, &v, &o.d);
      } else {
        s = bcir_dp_dispatch(&q, &o.d);
      }
      if (s == BCIR_DP_OK) print_decision(o.d);
      else std::printf("error %s\n", error_word(s));
    } else if (kw == "priced") {
      long long requested = 0, incumbent = 0, lower = 0, e = 0, num = 0, den = 0;
      if (!(ls >> requested >> incumbent >> lower >> e >> num >> den)) return tool_fail("a malformed priced budget");
      bcir_dp_value v{e, num, den};
      int64_t b = 0;
      const bcir_dp_status s = bcir_dp_priced_budget(requested, incumbent, lower, &v, &b);
      if (s == BCIR_DP_OK) std::printf("budget %lld\n", static_cast<long long>(b));
      else std::printf("error %s\n", error_word(s));
    } else if (kw == "ranked") {
      std::vector<std::string> census, order;
      size_t n = 0;
      std::string m;
      if (!(ls >> n)) return tool_fail("a malformed census");
      census.resize(n);
      for (auto &x : census)
        if (!(ls >> x)) return tool_fail("a malformed census");
      if (!(ls >> m)) return tool_fail("a malformed order");
      const bool ranker = m != "-";
      if (ranker) {
        order.resize(std::stoul(m));
        for (auto &x : order)
          if (!(ls >> x)) return tool_fail("a malformed order");
      }
      std::vector<size_t> r, a;
      std::vector<bcir_dp_member> c = members(census), o = members(order);
      std::vector<size_t> rb(n + 1), ab(order.size() + 1);
      bcir_dp_census_error e{rb.data(), rb.size(), 0, ab.data(), ab.size(), 0};
      static const bcir_dp_member none{};
      const bcir_dp_status s = bcir_dp_ranked(c.data(), c.size(), ranker ? (o.empty() ? &none : o.data()) : nullptr,
                                              o.size(), nullptr, &e);
      if (s == BCIR_DP_OK) {
        std::printf("ranked");
        for (const std::string &x : ranker ? order : census) std::printf(" %s", x.c_str());
        std::printf("\n");
      } else if (s == BCIR_DP_ERR_CENSUS) {
        std::printf("census removed");
        for (size_t k = 0; k < e.n_removed; k++) std::printf(" %s", census[rb[k]].c_str());
        std::printf(" added");
        for (size_t k = 0; k < e.n_added; k++) std::printf(" %s", order[ab[k]].c_str());
        std::printf("\n");
      } else {
        std::printf("error %s\n", error_word(s));
      }
    } else {
      return tool_fail("an unknown line");
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  if (argc != 1) { std::fprintf(stderr, "usage: test_dispatch [FILE]\n"); return 2; }
  test_every_cell_of_the_table();
  test_the_value_law_and_its_reasons();
  test_the_value_law_is_exact_to_the_edges();
  test_the_longest_reason_fits();
  test_a_short_reason_buffer();
  test_every_refusal();
  test_the_census_law();
  test_every_answer_is_deterministic();
  test_every_allocation_failed_in_turn();
  if (failures) { std::printf("test_dispatch: %d FAILED\n", failures); return 1; }
  std::printf("test_dispatch: OK\n");
  return 0;
}
