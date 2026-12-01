//===- fuzz_dispatch.cpp - the dispatch law's facade, under libFuzzer or replayed ----------------------------===//
//
// PORT-6 (bcir_dispatch.h). The input's octets decode to a request -- a kind and a class (now and then outside the
// tables), a size, a budget, a workload and an evidence count, each now and then at a 64-bit edge or negative --
// a value (executions and a price), an incumbent and its bound, a census and a ranker's order of it, and on request
// an allocation the allocator refuses. This file reads what the oracle's `dispatch.py` defines, with code of its own,
// and what must hold, whatever the octets:
//
//   - the status is one of the facade's: INVALID exactly where the request or the value is malformed, UNSOUND exactly
//     where a proof-rail request's bound is above its incumbent, NOMEM only where an allocation was refused, and
//     nothing written on a refusal;
//   - a decision's rail is the table's for its class, budget and evidence, its reason NUL-terminated and as long as
//     it says, and a second call gives the same decision;
//   - under the value law a proof-rail search is granted the largest budget its gap repays, no more than the request's
//     -- `budget x num <= executions x gap x den`, and one unit more would not be -- held in the compiler's own
//     128-bit words; a closed gap grants none, and the priced reason ends with the budget and its unit;
//   - the census law answers OK exactly when the order is a permutation of the census, and otherwise names each
//     member one side lacks.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_dispatch` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "bcir_dispatch.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_dispatch: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond) \
  do {             \
    if (!(cond)) violated(#cond); \
  } while (0)

struct Cursor {
  const uint8_t *p; size_t n;
  uint8_t next() { if (!n) return 0; n--; return *p++; }
  int64_t wide() {  // a 64-bit edge now and then, else a small or a random value
    const uint8_t k = next();
    switch (k & 7) {
      case 0: return INT64_MAX;
      case 1: return INT64_MIN;
      case 2: return -static_cast<int64_t>(next() % 4);
      case 3: { uint64_t v = 0; for (int i = 0; i < 8; i++) v = v << 8 | next(); return static_cast<int64_t>(v); }
      default: return next() * (k >> 3);
    }
  }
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

__extension__ typedef unsigned __int128 u128;

struct Tally {
  size_t inputs = 0, fast = 0, proof = 0, measured = 0, priced = 0, invalid = 0, unsound = 0, permutations = 0,
         census = 0, nomem = 0;
} tally;

struct Out {
  char text[BCIR_DP_REASON_MAX];
  bcir_dp_decision d{};
  Out() {
    std::memset(text, '#', sizeof text);
    d.kind = d.requested = d.rail = d.expected = -7;
    d.reason = text;
    d.cap_reason = sizeof text;
  }
};

bool request_ok(const bcir_dp_request &r) {
  return r.kind >= 0 && r.kind < 5 && r.requested >= 1 && r.requested <= 4 && r.size >= 0 && r.budget >= 0 &&
         (!r.workload || *r.workload) && r.evidence >= 0;
}

// The table's rail, read here: TMSAO-4 or no budget is the fast rail; TMSAO-3 the measured one where the kind has a
// measured solver, a workload is declared and evidence exists; the proof rail otherwise.
int rail_of(const bcir_dp_request &r) {
  if (r.requested == 4 || r.budget == 0) return BCIR_DP_FAST;
  if (r.requested == 3)
    return r.workload && (r.kind == BCIR_DP_PATH || r.kind == BCIR_DP_SELECTION) && r.evidence > 0 ? BCIR_DP_MEASURED
                                                                                                   : BCIR_DP_FAST;
  return BCIR_DP_PROOF;
}

void held(const Out &o) {
  HOLD(o.d.n_reason > 0 && o.d.n_reason < BCIR_DP_REASON_MAX && std::strlen(o.text) == o.d.n_reason);
  HOLD(o.d.solver && o.d.units && o.d.expected >= 1 && o.d.expected <= 4);
}

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  const uint8_t shape = c.next(), fail = c.next();
  bcir_dp_request r{};
  r.kind = (shape & 7) == 7 ? 5 + c.next() % 3 : c.next() % 5;  // outside the table now and then
  r.requested = (shape & 0x38) == 0x38 ? (c.next() & 1) * 5 : 1 + c.next() % 4;
  r.size = c.next() & 1 ? c.wide() : c.next() % 70;
  r.budget = c.next() & 1 ? c.wide() : c.next() * 50;
  const uint8_t w = c.next();
  r.workload = w % 3 == 0 ? nullptr : (w % 3 == 1 ? "w0" : (w & 0x40 ? "" : "w1"));
  r.evidence = c.next() % 5 == 0 ? -1 : c.next() % 3;
  bcir_dp_value v{c.next() & 1 ? c.wide() : c.next() % 50, c.next() & 1 ? c.wide() : c.next() % 9,
                  c.next() & 1 ? c.wide() : c.next() % 9};
  int64_t lower = c.next() & 1 ? c.wide() : c.next() % 100, incumbent = lower;
  if (c.next() & 1) incumbent = c.wide();
  else if (__builtin_add_overflow(lower, int64_t{c.next() % 40}, &incumbent)) incumbent = lower;
  const bool good_value = v.executions >= 0 && v.price_num >= 1 && v.price_den >= 1;

  // dispatch, twice
  Out a, b;
  const bcir_dp_status s = bcir_dp_dispatch(&r, &a.d);
  HOLD(bcir_dp_dispatch(&r, &b.d) == s);
  if (!request_ok(r)) {
    HOLD(s == BCIR_DP_ERR_INVALID && a.d.rail == -7 && a.text[0] == '#');
    tally.invalid++;
  } else {
    HOLD(s == BCIR_DP_OK && a.d.rail == rail_of(r) && !std::strcmp(a.text, b.text) && a.d.budget == b.d.budget);
    HOLD(a.d.kind == r.kind && a.d.size == r.size && a.d.requested == r.requested);
    HOLD(a.d.budget == r.budget);  // the table never prices a budget: a fast rail on no budget carries that 0
    held(a);
    (a.d.rail == BCIR_DP_FAST ? tally.fast : a.d.rail == BCIR_DP_PROOF ? tally.proof : tally.measured)++;
  }

  // the value law
  Out p;
  const bcir_dp_status t = bcir_dp_dispatch_by_value(&r, incumbent, lower, &v, &p.d);
  int64_t alone = -99;
  const bcir_dp_status u = bcir_dp_priced_budget(r.budget, incumbent, lower, &v, &alone);
  if (!request_ok(r) || !good_value) {
    HOLD(t == BCIR_DP_ERR_INVALID && p.d.rail == -7);
  } else if (rail_of(r) != BCIR_DP_PROOF) {
    HOLD(t == BCIR_DP_OK && p.d.rail == a.d.rail && !std::strcmp(p.text, a.text));  // the table's answer unchanged
  } else if (lower > incumbent) {
    HOLD(t == BCIR_DP_ERR_UNSOUND && p.d.rail == -7 && u == BCIR_DP_ERR_UNSOUND && alone == -99);
    tally.unsound++;
  } else {
    HOLD(t == BCIR_DP_OK && u == BCIR_DP_OK && p.d.budget == (p.d.rail == BCIR_DP_FAST ? 0 : alone));
    held(p);
    const uint64_t gap = static_cast<uint64_t>(incumbent) - static_cast<uint64_t>(lower);
    const u128 repays = static_cast<u128>(static_cast<uint64_t>(v.executions)) * gap;
    u128 bound = 0;
    const bool past = __builtin_mul_overflow(repays, static_cast<u128>(static_cast<uint64_t>(v.price_den)), &bound);
    const u128 num = static_cast<uint64_t>(v.price_num);
    // the largest budget the gap repays, no more than the request's
    HOLD(alone >= 0 && alone <= r.budget);
    if (gap == 0) HOLD(alone == 0 && p.d.rail == BCIR_DP_FAST && p.d.expected == 1);
    if (gap && !past) {
      HOLD(static_cast<u128>(alone) * num <= bound);
      HOLD(alone == r.budget || (static_cast<u128>(alone) + 1) * num > bound);
    }
    if (gap && past) HOLD(alone == r.budget);  // the gap repays at least 2^65 units
    if (gap && alone == 0) HOLD(p.d.rail == BCIR_DP_FAST && p.d.expected == 2);
    if (alone > 0) {
      HOLD(p.d.rail == BCIR_DP_PROOF);
      char tail[64];
      std::snprintf(tail, sizeof tail, ") = %lld %s", static_cast<long long>(alone), p.d.units);
      const size_t k = std::strlen(tail);
      HOLD(p.d.n_reason > k && !std::strcmp(p.text + p.d.n_reason - k, tail));
      tally.priced++;
    }
  }

  // the census law
  const char *const pool[] = {"latency", "throughput", "energy", "safe", "power", ""};
  std::vector<std::string> census, order;
  const size_t n = c.next() % 6;
  for (size_t k = 0; k < n; k++) census.push_back(pool[c.next() % 6]);
  order = census;
  for (size_t k = order.size(); k > 1; k--) std::swap(order[k - 1], order[c.next() % k]);
  switch (c.next() % 5) {
    case 1: if (!order.empty()) order.pop_back(); break;
    case 2: order.push_back(pool[c.next() % 6]); break;
    case 3: if (!order.empty()) order[c.next() % order.size()] = pool[c.next() % 6]; break;
    default: break;
  }
  std::vector<bcir_dp_member> cm, om;
  for (const std::string &x : census) cm.push_back({x.data(), x.size()});
  for (const std::string &x : order) om.push_back({x.data(), x.size()});
  static const bcir_dp_member none{};
  std::vector<size_t> removed(8, 99), added(8, 99);
  bcir_dp_census_error e{removed.data(), removed.size(), 77, added.data(), added.size(), 77};
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 4 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  const bcir_dp_status q =
      bcir_dp_ranked(cm.data(), cm.size(), om.empty() ? &none : om.data(), om.size(), &al, &e);
  HOLD(counting.live == 0);
  std::map<std::string, int> count;
  for (const std::string &x : census) count[x]++;
  for (const std::string &x : order) count[x]--;
  const bool permutation = std::all_of(count.begin(), count.end(), [](const auto &kv) { return kv.second == 0; });
  if (q == BCIR_DP_ERR_NOMEM) {
    HOLD(counting.fail_at != 0 && e.n_removed == 77 && removed[0] == 99);
    tally.nomem++;
  } else if (permutation) {
    HOLD(q == BCIR_DP_OK && e.n_removed == 77);
    tally.permutations++;
  } else {
    HOLD(q == BCIR_DP_ERR_CENSUS);
    std::vector<size_t> want_r, want_a;
    for (size_t k = 0; k < census.size(); k++)
      if (std::find(order.begin(), order.end(), census[k]) == order.end()) want_r.push_back(k);
    for (size_t k = 0; k < order.size(); k++)
      if (std::find(census.begin(), census.end(), order[k]) == census.end()) want_a.push_back(k);
    HOLD(e.n_removed == want_r.size() && e.n_added == want_a.size());
    HOLD(std::equal(want_r.begin(), want_r.end(), removed.begin()) && std::equal(want_a.begin(), want_a.end(), added.begin()));
    tally.census++;
  }
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) { std::fprintf(stderr, "fuzz_dispatch: cannot read %s\n", argv[k]); return 2; }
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
      for (size_t j = 0; j < 64; j++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_dispatch: %zu inputs; %zu fast, %zu proof, %zu measured, %zu priced searches; refused %zu invalid, "
              "%zu unsound; %zu permutations, %zu census errors, %zu an allocation\n", tally.inputs, tally.fast,
              tally.proof, tally.measured, tally.priced, tally.invalid, tally.unsound, tally.permutations, tally.census,
              tally.nomem);
  if (argc == 1 && (!tally.fast || !tally.proof || !tally.measured || !tally.priced || !tally.invalid ||
                    !tally.unsound || !tally.permutations || !tally.census || !tally.nomem)) {
    std::printf("fuzz_dispatch: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
