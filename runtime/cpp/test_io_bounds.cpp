//===- test_io_bounds.cpp - the I/O bounds' contracts, and their text driver (PORT-6, bcir_io_bounds.h) ---===//
//
// Two modes. With no argument: the facade's contracts -- the oracle tests' hand-derived instances (the cyclic sweep,
// the producer and consumer), the roofline of two levels, a step naming a resource twice, every refusal in the
// oracle's order (INVALID, CANNOT_RUN, LIMIT, RANGE), the bound below the optimum on generated orders, determinism, and
// every allocation of each entry point refused in turn (NOMEM, nothing leaked, nothing written). With FILE: each case
// of test_cpp_io_bounds.py's corpus run and printed in the text the oracle's answer prints there, which the parity
// test compares line for line.
//===----------------------------------------------------------------------===//
#include "bcir_io_bounds.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

struct Order {
  std::vector<std::vector<int64_t>> reads, writes;
  std::vector<bcir_io_step> steps;
  std::vector<bcir_io_size> sizes;
  std::vector<int64_t> live;
  void step(std::vector<int64_t> r, std::vector<int64_t> w) { reads.push_back(std::move(r)); writes.push_back(std::move(w)); }
  void size(int64_t rid, int64_t bytes) { sizes.push_back({rid, bytes}); }
  bcir_io_order view() {
    steps.clear();
    for (size_t i = 0; i < reads.size(); i++)
      steps.push_back({reads[i].data(), reads[i].size(), writes[i].data(), writes[i].size()});
    return {steps.data(), steps.size(), sizes.data(), sizes.size(), live.data(), live.size()};
  }
};

bcir_io_status pebble(Order &o, int64_t capacity, bcir_io_bound &b, const bcir_host_allocator *al = nullptr) {
  bcir_io_order v = o.view();
  return bcir_io_pebble_bound(&v, capacity, al, &b);
}
bcir_io_status optimum(Order &o, int64_t capacity, int64_t &q, const bcir_host_allocator *al = nullptr) {
  bcir_io_order v = o.view();
  return bcir_io_optimal(&v, capacity, al, &q);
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

// Four inputs read in a cyclic sweep twice, room for two (test_io_bounds.py's SWEEP): Q = 6, the bound's (4, 0, 2).
Order sweep() {
  Order o;
  for (int pass = 0; pass < 2; pass++)
    for (int64_t r = 0; r < 4; r++) o.step({r}, {});
  for (int64_t r = 0; r < 4; r++) o.size(r, 1);
  return o;
}

void test_the_hand_derived_instances() {
  Order s = sweep();
  bcir_io_bound b{};
  int64_t q = 0;
  CHECK(pebble(s, 2, b) == BCIR_IO_OK);
  CHECK(b.compulsory_loads == 4 && b.compulsory_stores == 0 && b.capacity_excess == 2 && b.at_step == 3 && b.total == 6);
  CHECK(optimum(s, 2, q) == BCIR_IO_OK && q == 6);
  // a producer and a consumer: only the live-out result is stored; with room for one the consumer cannot run
  Order pipe;
  pipe.step({}, {1});
  pipe.step({1}, {2});
  pipe.size(1, 8);
  pipe.size(2, 8);
  pipe.live = {2};
  CHECK(pebble(pipe, 16, b) == BCIR_IO_OK && b.total == 8 && b.at_step == -1);
  CHECK(optimum(pipe, 16, q) == BCIR_IO_OK && q == 8);
  CHECK(pebble(pipe, 8, b) == BCIR_IO_ERR_CANNOT_RUN);
  CHECK(optimum(pipe, 8, q) == BCIR_IO_ERR_CANNOT_RUN);
  // a step naming a resource twice, in its reads and in its writes, reads it once
  Order twice;
  twice.step({5, 5, 5}, {5, 5});
  twice.size(5, 3);
  twice.live = {5, 5};
  CHECK(pebble(twice, 3, b) == BCIR_IO_OK && b.compulsory_loads == 3 && b.compulsory_stores == 3 && b.total == 6);
  CHECK(optimum(twice, 3, q) == BCIR_IO_OK && q == 6);
  // no step: nothing moves, and the live-out values are slow memory's already
  Order none;
  none.size(1, 4);
  none.live = {1};
  CHECK(pebble(none, 0, b) == BCIR_IO_OK && b.total == 0 && b.at_step == -1);
  CHECK(optimum(none, 0, q) == BCIR_IO_OK && q == 0);
}

void test_the_roofline_of_two_levels() {
  Order s = sweep();
  bcir_io_order v = s.view();
  bcir_io_level levels[2] = {{2, {3, 1}}, {2, {1, 1}}};
  bcir_io_ratio bound{}, terms[3] = {};
  CHECK(bcir_io_roofline(&v, 10, {5, 1}, levels, 2, nullptr, &bound, terms) == BCIR_IO_OK);
  CHECK(terms[0].num == 2 && terms[0].den == 1 && terms[1].num == 2 && terms[1].den == 1);
  CHECK(terms[2].num == 4 && terms[2].den == 1 && bound.num == 4 && bound.den == 1);
  // exact and reduced: 32640 work at 10^9 is 51 / 1562500; a negative peak's sign is the numerator's
  CHECK(bcir_io_roofline(nullptr, 32640, {1000000000, 1}, nullptr, 0, nullptr, &bound, terms) == BCIR_IO_OK);
  CHECK(bound.num == 51 && bound.den == 1562500);
  CHECK(bcir_io_roofline(nullptr, 6, {-4, 6}, nullptr, 0, nullptr, &bound, terms) == BCIR_IO_OK);
  CHECK(bound.num == -9 && bound.den == 1);
  // the larger of two close rationals, compared exactly: (2^61 - 1) / 3 against (2^61 - 2) / 3 + 1/3
  const int64_t big = (int64_t{1} << 61) - 1;
  bcir_io_level wide[1] = {{1 << 20, {3, 1}}};
  Order one;
  one.step({1}, {});
  one.size(1, 1);
  bcir_io_order ov = one.view();
  CHECK(bcir_io_roofline(&ov, big, {3, 1}, wide, 1, nullptr, &bound, terms) == BCIR_IO_OK);
  CHECK(bound.num == big && bound.den == 3 && terms[1].num == 1 && terms[1].den == 3);
}

void test_every_refusal_in_the_oracles_order() {
  bcir_io_bound b{};
  int64_t q = 0;
  Order ok = sweep();
  bcir_io_order v = ok.view();
  CHECK(bcir_io_pebble_bound(nullptr, 2, nullptr, &b) == BCIR_IO_ERR_INVALID);
  CHECK(bcir_io_pebble_bound(&v, 2, nullptr, nullptr) == BCIR_IO_ERR_INVALID);
  CHECK(bcir_io_optimal(&v, 2, nullptr, nullptr) == BCIR_IO_ERR_INVALID);
  bcir_io_order holes = v;
  holes.steps = nullptr;
  CHECK(bcir_io_pebble_bound(&holes, 2, nullptr, &b) == BCIR_IO_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_io_pebble_bound(&v, 2, &broken, &b) == BCIR_IO_ERR_INVALID);
  // the oracle's test_malformed_inputs_are_refused, one by one
  Order zero; zero.step({1}, {}); zero.size(1, 0);
  CHECK(pebble(zero, 4, b) == BCIR_IO_ERR_INVALID);
  Order neg; neg.step({1}, {}); neg.size(1, 2);
  CHECK(pebble(neg, -1, b) == BCIR_IO_ERR_INVALID);
  Order unknown; unknown.step({2}, {}); unknown.size(1, 2);
  CHECK(pebble(unknown, 4, b) == BCIR_IO_ERR_INVALID);
  Order dead; dead.step({1}, {}); dead.size(1, 2); dead.live = {9};
  CHECK(pebble(dead, 4, b) == BCIR_IO_ERR_INVALID);
  Order eleven;
  for (int64_t k = 0; k < 11; k++) eleven.step({k}, {}), eleven.size(k, 1);
  CHECK(optimum(eleven, 4, q) == BCIR_IO_ERR_LIMIT);
  CHECK(pebble(eleven, 4, b) == BCIR_IO_OK);  // the bound has no limit
  // a resource sized twice; a hierarchy of 2^61 bytes
  Order dup; dup.step({1}, {}); dup.size(1, 2); dup.size(1, 2);
  CHECK(pebble(dup, 4, b) == BCIR_IO_ERR_INVALID);
  Order huge; huge.step({1}, {}); huge.size(1, int64_t{1} << 60); huge.size(2, int64_t{1} << 60);
  CHECK(pebble(huge, int64_t{1} << 61, b) == BCIR_IO_ERR_RANGE);
  // the order: the capacity before the sizes, a step's resources before its working set, every step before the
  // live-out set, and the limit after the whole check
  CHECK(pebble(zero, -1, b) == BCIR_IO_ERR_INVALID);
  Order early; early.step({1, 2}, {}); early.step({7}, {}); early.size(1, 3); early.size(2, 3);
  CHECK(pebble(early, 4, b) == BCIR_IO_ERR_CANNOT_RUN);
  Order late; late.step({7}, {}); late.step({1, 2}, {}); late.size(1, 3); late.size(2, 3);
  CHECK(pebble(late, 4, b) == BCIR_IO_ERR_INVALID);
  Order both; both.step({1, 2, 7}, {}); both.size(1, 3); both.size(2, 3);  // one step over and naming an unsized one
  CHECK(pebble(both, 4, b) == BCIR_IO_ERR_INVALID);
  Order cramped = eleven; cramped.reads[3] = {1, 2, 3, 4, 5};
  CHECK(optimum(cramped, 4, q) == BCIR_IO_ERR_CANNOT_RUN);
  // the roofline's own: a zero peak or bandwidth, a zero denominator, a negative level, a part past 2^62; and nothing
  // written when it refuses
  bcir_io_ratio bound{7, 7}, terms[3] = {{7, 7}, {7, 7}, {7, 7}};
  bcir_io_level level[1] = {{2, {1, 1}}};
  CHECK(bcir_io_roofline(&v, 1, {0, 1}, level, 1, nullptr, &bound, terms) == BCIR_IO_ERR_INVALID);
  CHECK(bcir_io_roofline(&v, 1, {1, 0}, level, 1, nullptr, &bound, terms) == BCIR_IO_ERR_INVALID);
  bcir_io_level stalled[1] = {{2, {0, 1}}};
  CHECK(bcir_io_roofline(&v, 1, {1, 1}, stalled, 1, nullptr, &bound, terms) == BCIR_IO_ERR_INVALID);
  bcir_io_level shrunk[2] = {{2, {1, 1}}, {-3, {1, 1}}};
  CHECK(bcir_io_roofline(&v, 1, {1, 1}, shrunk, 2, nullptr, &bound, terms) == BCIR_IO_ERR_INVALID);
  bcir_io_level tight[1] = {{0, {1, 1}}};
  CHECK(bcir_io_roofline(&v, 1, {1, 1}, tight, 1, nullptr, &bound, terms) == BCIR_IO_ERR_CANNOT_RUN);
  CHECK(bcir_io_roofline(&v, int64_t{1} << 62, {1, 1}, level, 1, nullptr, &bound, terms) == BCIR_IO_ERR_RANGE);
  CHECK(bcir_io_roofline(&v, 1, {1, int64_t{1} << 62}, level, 1, nullptr, &bound, terms) == BCIR_IO_ERR_RANGE);
  CHECK(bcir_io_roofline(&v, 1, {1, 1}, nullptr, 1, nullptr, &bound, terms) == BCIR_IO_ERR_INVALID);
  CHECK(bcir_io_roofline(&v, 1, {1, 1}, level, 1, nullptr, nullptr, terms) == BCIR_IO_ERR_INVALID);
  CHECK(bound.num == 7 && terms[0].num == 7 && terms[1].num == 7);
}

// Seeded small orders, as test_io_bounds.py generates them: the bound never above the optimum, and equal on most.
std::vector<std::pair<Order, int64_t>> generated(int count) {
  std::vector<std::pair<Order, int64_t>> out;
  for (int seed = 0; seed < count; seed++) {
    std::mt19937_64 g(static_cast<uint64_t>(seed));
    auto draw = [&](int64_t lo, int64_t hi) { return lo + static_cast<int64_t>(g() % static_cast<uint64_t>(hi - lo + 1)); };
    Order o;
    const int64_t nres = draw(2, 7);
    for (int64_t k = 0; k < nres; k++) o.size(k, draw(1, 9));
    int64_t need = 0;
    for (int64_t s = draw(1, 8); s > 0; s--) {
      std::vector<int64_t> r, w;
      int64_t ws = 0;
      for (int64_t k = 0; k < nres; k++) {
        if (draw(0, 2)) continue;
        if (draw(0, 9) < 7) r.push_back(k);
        if (r.empty() || r.back() != k || draw(0, 9) < 3) w.push_back(k);
        ws += o.sizes[static_cast<size_t>(k)].size;
      }
      need = std::max(need, ws);
      o.step(r, w);
    }
    for (int64_t k = 0; k < nres; k++)
      if (draw(0, 9) < 4) o.live.push_back(k);
    out.push_back({o, need + draw(0, 12)});
  }
  return out;
}

void test_the_bound_never_exceeds_the_optimum() {
  int tight = 0, total = 0;
  for (auto &[o, capacity] : generated(300)) {
    bcir_io_bound b{};
    int64_t q = 0;
    CHECK(pebble(o, capacity, b) == BCIR_IO_OK && optimum(o, capacity, q) == BCIR_IO_OK);
    CHECK(b.total <= q);
    tight += b.total == q;
    total++;
  }
  CHECK(tight * 4 >= total * 3);
}

void test_every_answer_is_deterministic() {
  for (auto &[o, capacity] : generated(40)) {
    bcir_io_bound a{}, b{};
    int64_t p = 0, q = 0;
    CHECK(pebble(o, capacity, a) == BCIR_IO_OK && pebble(o, capacity, b) == BCIR_IO_OK);
    CHECK(a.compulsory_loads == b.compulsory_loads && a.capacity_excess == b.capacity_excess && a.at_step == b.at_step);
    CHECK(optimum(o, capacity, p) == BCIR_IO_OK && optimum(o, capacity, q) == BCIR_IO_OK && p == q);
  }
}

template <class Run>
void each_allocation_refused(const char *what, Run run) {
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  CHECK(run(&al) == BCIR_IO_OK && probe.attempts > 0 && probe.live == 0);
  for (size_t k = 1; k <= probe.attempts; k++) {
    Counting c;
    c.fail_at = k;
    bcir_host_allocator fa{&c, count_alloc, count_realloc, count_free};
    bcir_io_status s = run(&fa);
    if (s != BCIR_IO_ERR_NOMEM || c.live != 0) {
      std::fprintf(stderr, "%s: allocation %zu of %zu refused: status %d, %zu live\n", what, k, probe.attempts, s,
                   c.live);
      failures++;
    }
  }
}

void test_every_allocation_failed_in_turn() {
  Order o;
  for (int64_t k = 0; k < 9; k++) o.size(k * 7, 1 + k % 4);
  for (int64_t s = 0; s < 30; s++) o.step({(s % 9) * 7, ((s + 4) % 9) * 7}, {((s + 2) % 9) * 7});
  o.live = {0, 14, 28};
  bcir_io_bound sentinel{-5, -5, -5, -5, -5};
  each_allocation_refused("pebble", [&](const bcir_host_allocator *al) {
    bcir_io_bound b = sentinel;
    bcir_io_status s = pebble(o, 12, b, al);
    if (s != BCIR_IO_OK && b.total != -5) failures++;
    return s;
  });
  each_allocation_refused("optimal", [&](const bcir_host_allocator *al) {
    int64_t q = -5;
    bcir_io_status s = optimum(o, 12, q, al);
    if (s != BCIR_IO_OK && q != -5) failures++;
    return s;
  });
  each_allocation_refused("roofline", [&](const bcir_host_allocator *al) {
    bcir_io_order v = o.view();
    bcir_io_level levels[2] = {{12, {3, 2}}, {8, {1, 3}}};
    bcir_io_ratio bound{-5, 1}, terms[3] = {{-5, 1}, {-5, 1}, {-5, 1}};
    bcir_io_status s = bcir_io_roofline(&v, 100, {7, 3}, levels, 2, al, &bound, terms);
    if (s != BCIR_IO_OK && (bound.num != -5 || terms[0].num != -5)) failures++;
    return s;
  });
}

// --- the text driver -------------------------------------------------------------------------------------------------
//
//   case
//   size RID BYTES                       (each resource's)
//   step NR R1 .. NW W1 ..               (each step, in order)
//   live L1 ..                           (optional)
//   pebble CAPACITY | optimal CAPACITY | roofline WORK PEAK_NUM PEAK_DEN
//   level CAPACITY BW_NUM BW_DEN         (the roofline's, fastest first)
//   end
//
// printed as test_cpp_io_bounds.py prints the oracle's answer: `bound LOADS STORES EXCESS AT TOTAL`, `optimal Q`,
// `roofline N/D T0N/T0D ..`, or `error invalid|cannot-run|limit|range|nomem`.

int tool_fail(const char *why) { std::fprintf(stderr, "test_io_bounds: %s\n", why); return 2; }

const char *status_word(bcir_io_status s) {
  switch (s) {
    case BCIR_IO_ERR_INVALID: return "invalid";
    case BCIR_IO_ERR_CANNOT_RUN: return "cannot-run";
    case BCIR_IO_ERR_LIMIT: return "limit";
    case BCIR_IO_ERR_RANGE: return "range";
    case BCIR_IO_ERR_NOMEM: return "nomem";
    default: return "ok";
  }
}

int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line, query;
  Order o;
  std::vector<bcir_io_level> levels;
  int64_t a = 0, b = 0, c = 0;
  bool open = false;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kw;
    if (!(ls >> kw)) continue;
    if (kw == "case") { o = Order{}; levels.clear(); query.clear(); open = true; continue; }
    if (!open) return tool_fail("text before a case");
    if (kw == "size") {
      int64_t rid = 0, bytes = 0;
      if (!(ls >> rid >> bytes)) return tool_fail("a malformed size");
      o.size(rid, bytes);
    } else if (kw == "step") {
      std::vector<int64_t> lists[2];
      for (auto &list : lists) {
        size_t n = 0;
        if (!(ls >> n)) return tool_fail("a malformed step");
        for (size_t k = 0; k < n; k++) {
          int64_t r = 0;
          if (!(ls >> r)) return tool_fail("a malformed step");
          list.push_back(r);
        }
      }
      o.step(lists[0], lists[1]);
    } else if (kw == "live") {
      int64_t r = 0;
      while (ls >> r) o.live.push_back(r);
    } else if (kw == "pebble" || kw == "optimal") {
      if (!(ls >> a)) return tool_fail("a malformed query");
      query = kw;
    } else if (kw == "roofline") {
      if (!(ls >> a >> b >> c)) return tool_fail("a malformed query");
      query = kw;
    } else if (kw == "level") {
      bcir_io_level l{};
      if (!(ls >> l.capacity >> l.bandwidth.num >> l.bandwidth.den)) return tool_fail("a malformed level");
      levels.push_back(l);
    } else if (kw == "end") {
      bcir_io_order v = o.view();
      bcir_io_status s = BCIR_IO_OK;
      if (query == "pebble") {
        bcir_io_bound r{};
        if ((s = bcir_io_pebble_bound(&v, a, nullptr, &r)) == BCIR_IO_OK)
          std::printf("bound %lld %lld %lld %lld %lld\n", (long long)r.compulsory_loads, (long long)r.compulsory_stores,
                      (long long)r.capacity_excess, (long long)r.at_step, (long long)r.total);
      } else if (query == "optimal") {
        int64_t q = 0;
        if ((s = bcir_io_optimal(&v, a, nullptr, &q)) == BCIR_IO_OK) std::printf("optimal %lld\n", (long long)q);
      } else if (query == "roofline") {
        bcir_io_ratio bound{}, terms[64];
        if (levels.size() + 1 > 64) return tool_fail("too many levels");
        if ((s = bcir_io_roofline(&v, a, {b, c}, levels.data(), levels.size(), nullptr, &bound, terms)) ==
            BCIR_IO_OK) {
          std::printf("roofline %lld/%lld", (long long)bound.num, (long long)bound.den);
          for (size_t k = 0; k <= levels.size(); k++)
            std::printf(" %lld/%lld", (long long)terms[k].num, (long long)terms[k].den);
          std::printf("\n");
        }
      } else {
        return tool_fail("a case with no query");
      }
      if (s != BCIR_IO_OK) std::printf("error %s\n", status_word(s));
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
  if (argc != 1) { std::fprintf(stderr, "usage: test_io_bounds [FILE]\n"); return 2; }
  test_the_hand_derived_instances();
  test_the_roofline_of_two_levels();
  test_every_refusal_in_the_oracles_order();
  test_the_bound_never_exceeds_the_optimum();
  test_every_answer_is_deterministic();
  test_every_allocation_failed_in_turn();
  if (failures) { std::printf("test_io_bounds: %d FAILED\n", failures); return 1; }
  std::printf("test_io_bounds: OK\n");
  return 0;
}
