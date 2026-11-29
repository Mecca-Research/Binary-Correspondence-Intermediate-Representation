//===- test_expectation.cpp - the expected cost's contracts, and its text driver (PORT-6, bcir_expectation.h) ---===//
//
// Two modes. With no argument: the facade's contracts -- the oracle corpus's hand-derived means (branches, a do-while,
// a test-first while, nested loops, two exits, a random walk), a loop header's visits as its trips, the trapped states
// named, every refusal (INVALID, PROBABILITY, NONTERMINATING, RANGE, CAPACITY), `loop_trips`, determinism, and every
// allocation refused in turn (NOMEM, nothing leaked, nothing written). With FILE: each case of
// test_cpp_expectation.py's corpus solved and printed in the text the oracle's answer prints there.
//===----------------------------------------------------------------------===//
#include "bcir_expectation.h"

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

struct Program {
  std::vector<std::string> src, dst;
  std::vector<bcir_ex_ratio> p;
  std::vector<int64_t> cost;
  std::string entry, exit;
  std::vector<bcir_ex_edge> view;
  void edge(const char *a, const char *b, int64_t n, int64_t d, int64_t c) {
    src.emplace_back(a), dst.emplace_back(b), p.push_back({n, d}), cost.push_back(c);
  }
  bcir_ex_program build() {
    view.clear();
    for (size_t k = 0; k < src.size(); k++) view.push_back({src[k].c_str(), dst[k].c_str(), p[k], cost[k]});
    return {view.data(), view.size(), entry.c_str(), exit.c_str()};
  }
};

struct Answer {
  bcir_ex_status status;
  bcir_ex_result r{};
  std::vector<bcir_ex_visit> visits;
  std::vector<const char *> trapped;
};

Answer solve(Program &g, const bcir_host_allocator *al = nullptr, size_t cap = 64) {
  Answer a;
  a.visits.assign(cap ? cap : 1, bcir_ex_visit{nullptr, {-7, -7}});
  a.trapped.assign(cap ? cap : 1, nullptr);
  a.r = {{-7, -7}, a.visits.data(), 0, cap, a.trapped.data(), 0, cap};
  bcir_ex_program v = g.build();
  a.status = bcir_ex_expected(&v, al, &a.r);
  return a;
}

bool mean_is(const Answer &a, int64_t n, int64_t d) {
  return a.status == BCIR_EX_OK && a.r.cost.num == n && a.r.cost.den == d;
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

void test_the_corpus_means() {
  Program ifelse; ifelse.entry = "s", ifelse.exit = "x";
  ifelse.edge("s", "a", 1, 4, 10); ifelse.edge("s", "b", 3, 4, 20); ifelse.edge("a", "x", 1, 1, 0); ifelse.edge("b", "x", 1, 1, 0);
  CHECK(mean_is(solve(ifelse), 35, 2));
  Program dowhile; dowhile.entry = "h", dowhile.exit = "x";
  dowhile.edge("h", "h", 2, 3, 5); dowhile.edge("h", "x", 1, 3, 5);
  Answer dw = solve(dowhile);
  CHECK(mean_is(dw, 15, 1) && dw.r.n_visits == 1 && dw.visits[0].visits.num == 3 && dw.visits[0].visits.den == 1);
  CHECK(std::strcmp(dw.visits[0].state, "h") == 0);
  Program wh; wh.entry = "t", wh.exit = "x";
  wh.edge("t", "b", 3, 4, 1); wh.edge("t", "x", 1, 4, 1); wh.edge("b", "t", 1, 1, 8);
  CHECK(mean_is(solve(wh), 28, 1));
  Program nested; nested.entry = "o", nested.exit = "x";
  nested.edge("o", "i", 1, 1, 2); nested.edge("i", "i", 1, 2, 3); nested.edge("i", "e", 1, 2, 3);
  nested.edge("e", "o", 2, 3, 1); nested.edge("e", "x", 1, 3, 1);
  CHECK(mean_is(solve(nested), 27, 1));
  Program brk; brk.entry = "h", brk.exit = "x";
  brk.edge("h", "h", 1, 2, 4); brk.edge("h", "brk", 1, 4, 4); brk.edge("h", "x", 1, 4, 4); brk.edge("brk", "x", 1, 1, 10);
  CHECK(mean_is(solve(brk), 13, 1));
  // the entry is the exit: nothing runs
  Program none; none.entry = "x", none.exit = "x";
  Answer z = solve(none);
  CHECK(mean_is(z, 0, 1) && z.r.n_visits == 0);
  // a zero-probability edge reaches nothing, and a state it alone reaches is not trapped
  Program dead; dead.entry = "s", dead.exit = "x";
  dead.edge("s", "x", 1, 1, 3); dead.edge("s", "z", 0, 1, 9); dead.edge("z", "z", 1, 1, 1);
  CHECK(mean_is(solve(dead), 3, 1));
}

void test_every_refusal() {
  Program ok; ok.entry = "s", ok.exit = "x"; ok.edge("s", "x", 1, 1, 1);
  bcir_ex_program v = ok.build();
  bcir_ex_result r{};
  CHECK(bcir_ex_expected(nullptr, nullptr, &r) == BCIR_EX_ERR_INVALID);
  CHECK(bcir_ex_expected(&v, nullptr, nullptr) == BCIR_EX_ERR_INVALID);
  bcir_ex_program noname = v; noname.exit = nullptr;
  CHECK(bcir_ex_expected(&noname, nullptr, &r) == BCIR_EX_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(solve(ok, &broken).status == BCIR_EX_ERR_INVALID);
  Program zden = ok; zden.p[0] = {1, 0};
  CHECK(solve(zden).status == BCIR_EX_ERR_INVALID);
  Program twice = ok; twice.edge("s", "x", 1, 1, 2);
  CHECK(solve(twice).status == BCIR_EX_ERR_INVALID);
  // the oracle's ProbabilityError: outside [0, 1], a negative cost, an edge out of the exit, mass not 1
  Program big = ok; big.p[0] = {3, 2};
  CHECK(solve(big).status == BCIR_EX_ERR_PROBABILITY);
  Program negp = ok; negp.p[0] = {-1, 2};
  CHECK(solve(negp).status == BCIR_EX_ERR_PROBABILITY);
  Program negc = ok; negc.cost[0] = -3;
  CHECK(solve(negc).status == BCIR_EX_ERR_PROBABILITY);
  Program out = ok; out.edge("x", "s", 1, 1, 0);
  CHECK(solve(out).status == BCIR_EX_ERR_PROBABILITY);
  Program half; half.entry = "s", half.exit = "x"; half.edge("s", "x", 1, 2, 1);
  CHECK(solve(half).status == BCIR_EX_ERR_PROBABILITY);
  Program flip = ok; flip.p[0] = {-1, -1};  // -1/-1 is 1
  CHECK(mean_is(solve(flip), 1, 1));
  // trapped: a two-state cycle with no edge out, named in order; the exit never reached
  Program trap; trap.entry = "s", trap.exit = "x";
  trap.edge("s", "a", 1, 2, 1); trap.edge("s", "x", 1, 2, 1); trap.edge("a", "b", 1, 1, 1); trap.edge("b", "a", 1, 1, 1);
  Answer t = solve(trap);
  CHECK(t.status == BCIR_EX_ERR_NONTERMINATING && t.r.n_trapped == 2);
  CHECK(std::strcmp(t.trapped[0], "a") == 0 && std::strcmp(t.trapped[1], "b") == 0 && t.r.cost.num == -7);
  Program lost; lost.entry = "s", lost.exit = "x"; lost.edge("s", "s", 1, 1, 1);
  Answer l = solve(lost);
  CHECK(l.status == BCIR_EX_ERR_NONTERMINATING && l.r.n_trapped == 1 && std::strcmp(l.trapped[0], "s") == 0);
  Answer lshort = solve(trap, nullptr, 1);
  CHECK(lshort.status == BCIR_EX_ERR_NONTERMINATING && lshort.r.n_trapped == 2 && lshort.trapped[0] == nullptr);
  // a visits buffer short: the count, and nothing else
  Answer cshort = solve(ok, nullptr, 0);
  CHECK(cshort.status == BCIR_EX_ERR_CAPACITY && cshort.r.n_visits == 1 && cshort.r.cost.num == -7);
  // past 64 bits: a loop taken 2^40 times on average, each trip costing 2^40, has a mean near 2^80
  const int64_t e40 = int64_t{1} << 40;
  Program huge; huge.entry = "h", huge.exit = "x";
  huge.edge("h", "h", e40 - 1, e40, e40); huge.edge("h", "x", 1, e40, 0);
  Answer rg = solve(huge);
  CHECK(rg.status == BCIR_EX_ERR_RANGE && rg.r.cost.num == -7);
  // loop_trips: unbounded, bounded, certain, refused
  bcir_ex_ratio trips{};
  CHECK(bcir_ex_loop_trips({2, 3}, 0, &trips) == BCIR_EX_OK && trips.num == 3 && trips.den == 1);
  CHECK(bcir_ex_loop_trips({1, 2}, 3, &trips) == BCIR_EX_OK && trips.num == 7 && trips.den == 4);
  CHECK(bcir_ex_loop_trips({1, 1}, 4, &trips) == BCIR_EX_OK && trips.num == 4 && trips.den == 1);
  CHECK(bcir_ex_loop_trips({0, 1}, 0, &trips) == BCIR_EX_OK && trips.num == 1);
  CHECK(bcir_ex_loop_trips({1, 1}, 0, &trips) == BCIR_EX_ERR_NONTERMINATING);
  CHECK(bcir_ex_loop_trips({5, 4}, 0, &trips) == BCIR_EX_ERR_PROBABILITY);
  CHECK(bcir_ex_loop_trips({1, 2}, -1, &trips) == BCIR_EX_ERR_PROBABILITY);
  CHECK(bcir_ex_loop_trips({1, 0}, 0, &trips) == BCIR_EX_ERR_INVALID);
  CHECK(bcir_ex_loop_trips({1, 3}, INT64_MAX, &trips) == BCIR_EX_ERR_RANGE);
  CHECK(bcir_ex_loop_trips({1, 2}, 0, nullptr) == BCIR_EX_ERR_INVALID);
}

void test_every_answer_is_deterministic_and_every_allocation_refused() {
  Program g; g.entry = "o", g.exit = "x";
  g.edge("o", "i", 1, 1, 2); g.edge("i", "i", 1, 2, 3); g.edge("i", "e", 1, 2, 3);
  g.edge("e", "o", 2, 3, 1); g.edge("e", "x", 1, 3, 1);
  Answer a = solve(g), b = solve(g);
  CHECK(a.status == BCIR_EX_OK && a.r.cost.num == b.r.cost.num && a.r.n_visits == b.r.n_visits);
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  CHECK(solve(g, &al).status == BCIR_EX_OK && probe.attempts > 0 && probe.live == 0);
  for (size_t k = 1; k <= probe.attempts; k++) {
    Counting c;
    c.fail_at = k;
    bcir_host_allocator fa{&c, count_alloc, count_realloc, count_free};
    Answer r = solve(g, &fa);
    if (r.status != BCIR_EX_ERR_NOMEM || c.live != 0 || r.r.cost.num != -7 || r.r.n_visits != 0) {
      std::fprintf(stderr, "allocation %zu of %zu refused: status %d, %zu live\n", k, probe.attempts, r.status, c.live);
      failures++;
    }
  }
}

// --- the text driver -------------------------------------------------------------------------------------------------
//
//   case
//   edge SRC DST PNUM PDEN COST      (each edge)
//   entry NAME / exit NAME
//   expected | trips PNUM PDEN MAX    (MAX 0: no bound)
//   end
//
// printed as test_cpp_expectation.py prints the oracle's answer: `mean N/D` and each state's `name:N/D`;
// `trips N/D`; `error nonterminating` and the trapped names; or `error NAME`.

int tool_fail(const char *why) { std::fprintf(stderr, "test_expectation: %s\n", why); return 2; }

const char *status_word(bcir_ex_status s) {
  switch (s) {
    case BCIR_EX_ERR_INVALID: return "invalid";
    case BCIR_EX_ERR_PROBABILITY: return "probability";
    case BCIR_EX_ERR_NONTERMINATING: return "nonterminating";
    case BCIR_EX_ERR_NOMEM: return "nomem";
    case BCIR_EX_ERR_RANGE: return "range";
    case BCIR_EX_ERR_CAPACITY: return "capacity";
    default: return "ok";
  }
}

int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line, query;
  Program g;
  int64_t tn = 0, td = 1, tmax = 0;
  bool open = false;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kw;
    if (!(ls >> kw)) continue;
    if (kw == "case") { g = Program{}; query.clear(); open = true; continue; }
    if (!open) return tool_fail("text before a case");
    if (kw == "edge") {
      std::string a, b;
      int64_t n = 0, d = 0, c = 0;
      if (!(ls >> a >> b >> n >> d >> c)) return tool_fail("a malformed edge");
      g.edge(a.c_str(), b.c_str(), n, d, c);
    } else if (kw == "entry") {
      if (!(ls >> g.entry)) return tool_fail("a malformed entry");
    } else if (kw == "exit") {
      if (!(ls >> g.exit)) return tool_fail("a malformed exit");
    } else if (kw == "expected") {
      query = kw;
    } else if (kw == "trips") {
      if (!(ls >> tn >> td >> tmax)) return tool_fail("a malformed query");
      query = kw;
    } else if (kw == "end") {
      if (query == "expected") {
        Answer a = solve(g, nullptr, 4096);
        if (a.status == BCIR_EX_OK) {
          std::printf("mean %lld/%lld", (long long)a.r.cost.num, (long long)a.r.cost.den);
          for (size_t k = 0; k < a.r.n_visits; k++)
            std::printf(" %s:%lld/%lld", a.visits[k].state, (long long)a.visits[k].visits.num,
                        (long long)a.visits[k].visits.den);
          std::printf("\n");
        } else if (a.status == BCIR_EX_ERR_NONTERMINATING) {
          std::printf("error nonterminating");
          for (size_t k = 0; k < a.r.n_trapped; k++) std::printf(" %s", a.trapped[k]);
          std::printf("\n");
        } else {
          std::printf("error %s\n", status_word(a.status));
        }
      } else if (query == "trips") {
        bcir_ex_ratio t{};
        bcir_ex_status s = bcir_ex_loop_trips({tn, td}, tmax, &t);
        if (s == BCIR_EX_OK) std::printf("trips %lld/%lld\n", (long long)t.num, (long long)t.den);
        else std::printf("error %s\n", status_word(s));
      } else {
        return tool_fail("a case with no query");
      }
      open = false;
    } else {
      return tool_fail("an unknown line");
    }
  }
  return open ? tool_fail("an unterminated case") : 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  if (argc != 1) { std::fprintf(stderr, "usage: test_expectation [FILE]\n"); return 2; }
  test_the_corpus_means();
  test_every_refusal();
  test_every_answer_is_deterministic_and_every_allocation_refused();
  if (failures) { std::printf("test_expectation: %d FAILED\n", failures); return 1; }
  std::printf("test_expectation: OK\n");
  return 0;
}
