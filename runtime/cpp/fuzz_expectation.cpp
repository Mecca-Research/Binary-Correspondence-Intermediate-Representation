//===- fuzz_expectation.cpp - the expected cost's facade, under libFuzzer or replayed -------===//
//
// PORT-6 (bcir_expectation.h). The input's octets decode to a small program -- states a..f and the exit x, up to
// fourteen edges whose probabilities are small fractions (now and then spread over a large prime, so a solve can pass
// 64 bits), normalized per state most of the time -- and on request an allocation the allocator refuses. This file reads what the oracle's `expectation.py` defines, with code of its own,
// and what must hold, whatever the octets:
//
//   - the status is one of the facade's, NOMEM only where an allocation was refused, nothing written on a refusal,
//     and nothing the allocator gave still live on return;
//   - PROBABILITY only where a law is broken (a probability outside [0, 1], a negative cost, an edge out of the exit, a
//     reachable state's mass other than 1), and otherwise never;
//   - NONTERMINATING exactly where a reachable state cannot reach the exit, the trapped states named in order;
//   - an answer's visits satisfy v_t = [t is the entry] + sum over s -> t of p * v_s at every transient state, exactly,
//     and its mean is the sum of each state's visits times its mean cost of leaving;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_expectation` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "bcir_expectation.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_expectation: invariant violated: %s\n", what);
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

// This file's own rationals: __int128-free, checked, enough for the small values the decoder draws.
struct R {
  int64_t n = 0, d = 1;
  bool ok = true;
};
int64_t g(int64_t a, int64_t b) { a = a < 0 ? -a : a, b = b < 0 ? -b : b; while (b) { int64_t t = a % b; a = b; b = t; } return a; }
R norm(int64_t n, int64_t d, bool ok = true) {
  if (!ok || d == 0) return {0, 1, false};
  if (d < 0) n = -n, d = -d;
  int64_t k = g(n, d);
  return k ? R{n / k, d / k, true} : R{0, 1, true};
}
R add(R a, R b) {
  int64_t x = 0, y = 0, z = 0;
  bool ok = a.ok && b.ok && !__builtin_mul_overflow(a.n, b.d, &x) && !__builtin_mul_overflow(b.n, a.d, &y) &&
            !__builtin_add_overflow(x, y, &x) && !__builtin_mul_overflow(a.d, b.d, &z);
  return norm(x, z, ok);
}
R mul(R a, R b) {
  int64_t x = 0, z = 0;
  bool ok = a.ok && b.ok && !__builtin_mul_overflow(a.n, b.n, &x) && !__builtin_mul_overflow(a.d, b.d, &z);
  return norm(x, z, ok);
}

const char *const kNames[] = {"a", "b", "c", "d", "e", "f", "x"};

struct Program {
  std::vector<std::string> src, dst;
  std::vector<bcir_ex_ratio> p;
  std::vector<int64_t> cost;
  std::string entry = "a", exit = "x";
  std::vector<bcir_ex_edge> view;
  bcir_ex_program build() {
    view.clear();
    for (size_t k = 0; k < src.size(); k++) view.push_back({src[k].c_str(), dst[k].c_str(), p[k], cost[k]});
    return {view.data(), view.size(), entry.c_str(), exit.c_str()};
  }
};

Program decode(Cursor &c) {
  Program g0;
  const uint8_t shape = c.next();
  const size_t states = 1 + c.next() % 6;
  std::set<std::pair<size_t, size_t>> taken;
  for (size_t s = 0; s < states; s++) {  // each state's out edges, normalized unless asked not to be
    const size_t outs = 1 + c.next() % 3;
    std::vector<size_t> dst;
    for (size_t k = 0; k < outs; k++) {
      size_t t = c.next() % (states + 1);
      t = t == states ? 6 : t;  // the exit
      if (taken.insert({s, t}).second) dst.push_back(t);
    }
    std::vector<int64_t> w;
    int64_t total = 0;
    for (size_t k = 0; k < dst.size(); k++) w.push_back(c.next() % 5), total += w.back();
    if (total == 0) w[0] = 1, total = 1;
    for (size_t k = 0; k < dst.size(); k++) {
      g0.src.emplace_back(kNames[s]);
      g0.dst.emplace_back(kNames[dst[k]]);
      g0.p.push_back({w[k], total});
      g0.cost.push_back(c.next() % 30);
    }
  }
  switch (shape & 15) {  // one law broken, a third of the time
    case 1: if (!g0.p.empty()) g0.p[0].num += g0.p[0].den; break;              // above 1, or mass past 1
    case 2: if (!g0.cost.empty()) g0.cost[0] = -1; break;                       // a negative cost
    case 3: g0.src.emplace_back("x"), g0.dst.emplace_back("a"), g0.p.push_back({1, 1}), g0.cost.push_back(0); break;
    case 4: if (!g0.p.empty()) g0.p.back().num = 0; break;                      // mass short of 1 (or a zero edge)
    case 5: g0.entry = "x"; break;                                             // nothing runs
    case 6: {  // every law kept, the probabilities spread over a large prime: a solve that can pass 64 bits
      const int64_t wide = 1000003;
      for (bcir_ex_ratio &p : g0.p) p.num *= wide, p.den *= wide;
      for (size_t k = 0; k + 1 < g0.p.size(); k++)
        if (g0.src[k] == g0.src[k + 1]) {  // one pair of a state's edges moves mass, its total still 1
          const int64_t r = std::min<int64_t>(g0.p[k + 1].num, 1 + int64_t{c.next()} * 3907);
          g0.p[k].num += r, g0.p[k + 1].num -= r, k++;
        }
      break;
    }
    default: break;
  }
  return g0;
}

// The laws, read here: `ProbabilityError` or not.
bool lawful(const Program &g0) {
  std::map<std::string, std::vector<size_t>> out;
  for (size_t k = 0; k < g0.src.size(); k++) {
    R p = norm(g0.p[k].num, g0.p[k].den);
    if (p.n < 0 || p.n > p.d || g0.cost[k] < 0 || g0.src[k] == g0.exit) return false;
    out[g0.src[k]].push_back(k);
  }
  std::set<std::string> seen{g0.entry};
  std::vector<std::string> stack{g0.entry};
  while (!stack.empty()) {
    std::string s = stack.back();
    stack.pop_back();
    for (size_t k : out[s])
      if (g0.p[k].num != 0 && seen.insert(g0.dst[k]).second) stack.push_back(g0.dst[k]);
  }
  for (const std::string &s : seen) {
    if (s == g0.exit) continue;
    R total{0, 1, true};
    for (size_t k : out[s]) total = add(total, norm(g0.p[k].num, g0.p[k].den));
    if (!(total.ok && total.n == 1 && total.d == 1)) return false;
  }
  return true;
}

struct Tally { size_t inputs = 0, answered = 0, unchecked = 0, probability = 0, trapped = 0, range = 0, nomem = 0; } tally;

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  const uint8_t fail = c.next();
  Program g0 = decode(c);
  bcir_ex_program v = g0.build();
  tally.inputs++;
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 6 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  std::vector<bcir_ex_visit> visits(16, bcir_ex_visit{nullptr, {-7, -7}});
  std::vector<const char *> trapped(16, nullptr);
  bcir_ex_result r{{-7, -7}, visits.data(), 0, visits.size(), trapped.data(), 0, trapped.size()};
  const bcir_ex_status s = bcir_ex_expected(&v, &al, &r);
  HOLD(counting.live == 0);
  if (s == BCIR_EX_ERR_NOMEM) {
    HOLD(counting.fail_at != 0 && r.cost.num == -7 && r.n_visits == 0);
    tally.nomem++;
    return 0;
  }
  const bool laws = lawful(g0);
  HOLD((s == BCIR_EX_ERR_PROBABILITY) == !laws);
  if (s == BCIR_EX_ERR_PROBABILITY) { tally.probability++; HOLD(r.cost.num == -7); return 0; }
  // the reachable states, and those that reach the exit
  std::map<std::string, std::vector<size_t>> out, into;
  for (size_t k = 0; k < g0.src.size(); k++) {
    out[g0.src[k]].push_back(k);
    if (g0.p[k].num != 0) into[g0.dst[k]].push_back(k);
  }
  std::set<std::string> reach{g0.entry};
  std::vector<std::string> stack{g0.entry};
  while (!stack.empty()) {
    std::string x = stack.back();
    stack.pop_back();
    for (size_t k : out[x])
      if (g0.p[k].num != 0 && reach.insert(g0.dst[k]).second) stack.push_back(g0.dst[k]);
  }
  std::set<std::string> exits;
  if (reach.count(g0.exit)) exits.insert(g0.exit), stack = {g0.exit};
  while (!stack.empty()) {
    std::string x = stack.back();
    stack.pop_back();
    for (size_t k : into[x])
      if (reach.count(g0.src[k]) && exits.insert(g0.src[k]).second) stack.push_back(g0.src[k]);
  }
  std::vector<std::string> want_trapped, transient;
  for (const std::string &x : reach) {
    if (!exits.count(x)) want_trapped.push_back(x);
    else if (x != g0.exit) transient.push_back(x);
  }
  HOLD((s == BCIR_EX_ERR_NONTERMINATING) == !want_trapped.empty());
  if (s == BCIR_EX_ERR_NONTERMINATING) {
    HOLD(r.n_trapped == want_trapped.size());
    for (size_t k = 0; k < r.n_trapped; k++) HOLD(want_trapped[k] == trapped[k]);
    tally.trapped++;
    return 0;
  }
  if (s == BCIR_EX_ERR_RANGE) { tally.range++; HOLD(r.cost.num == -7); return 0; }
  HOLD(s == BCIR_EX_OK && r.n_visits == transient.size());
  std::map<std::string, R> vis;
  for (size_t k = 0; k < r.n_visits; k++) {
    HOLD(transient[k] == visits[k].state && visits[k].visits.den > 0 && visits[k].visits.num >= 0);
    vis[transient[k]] = norm(visits[k].visits.num, visits[k].visits.den);
  }
  // v_t = [t is the entry] + sum over s -> t of p * v_s, and the mean the visits give
  R mean{0, 1, true};
  bool checked = true;
  for (const std::string &t : transient) {
    R rhs{t == g0.entry ? 1 : 0, 1, true}, leave{0, 1, true};
    for (size_t k : into[t])
      if (vis.count(g0.src[k])) rhs = add(rhs, mul(norm(g0.p[k].num, g0.p[k].den), vis[g0.src[k]]));
    for (size_t k : out[t]) leave = add(leave, mul(norm(g0.p[k].num, g0.p[k].den), R{g0.cost[k], 1, true}));
    if (rhs.ok) HOLD(rhs.n == vis[t].n && rhs.d == vis[t].d);
    checked = checked && rhs.ok;
    mean = add(mean, mul(vis[t], leave));
  }
  if (mean.ok) HOLD(mean.n == r.cost.num && mean.d == r.cost.den);
  if (!checked || !mean.ok) tally.unchecked++;  // a wide answer past this file's own 64-bit arithmetic
  bcir_ex_result again{{0, 0}, visits.data(), 0, visits.size(), trapped.data(), 0, trapped.size()};
  HOLD(bcir_ex_expected(&v, nullptr, &again) == BCIR_EX_OK && again.cost.num == r.cost.num &&
       again.cost.den == r.cost.den);
  tally.answered++;
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) { std::fprintf(stderr, "fuzz_expectation: cannot read %s\n", argv[k]); return 2; }
      std::vector<uint8_t> bytes;
      int ch;
      while ((ch = std::fgetc(f)) != EOF) bytes.push_back(static_cast<uint8_t>(ch));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    uint64_t state = 0x9E3779B97F4A7C15ull;  // a fixed stream: the same inputs on every host
    std::vector<uint8_t> bytes;
    for (size_t k = 0; k < 20000; k++) {
      bytes.clear();
      size_t len = 0;
      for (size_t j = 0; j < 120; j++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        if (j == 0) len = 8 + state % 110;
        else if (j <= len) bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_expectation: %zu inputs, %zu answered (%zu past this file's own check); refused %zu for a law, %zu "
              "trapped, %zu past 64 bits, %zu an allocation\n", tally.inputs, tally.answered, tally.unchecked,
              tally.probability, tally.trapped, tally.range, tally.nomem);
  if (argc == 1 && (!tally.answered || !tally.probability || !tally.trapped || !tally.range || !tally.nomem)) {
    std::printf("fuzz_expectation: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
