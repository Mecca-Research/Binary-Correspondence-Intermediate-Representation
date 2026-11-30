//===- test_objectives.cpp - the objective registry's contracts, and its text driver --------------------------------===//
//
// PORT-6 (bcir_objectives.h). With no argument: the contracts -- the oracle tests' worked cases, the overflow policy,
// every entry admitted under both policies, the law checker (bcir_objectives.hpp) refusing the oracle tests' broken
// entries for the laws they break, every refusal, determinism and every allocation refused in turn. With FILE: each
// line of FILE is one case, answered on one line in the words of bcir/tests/test_cpp_objectives.py, which holds them
// to the oracle's `bcir/kbcir/objectives.py`.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "bcir_objectives.h"
#include "bcir_objectives.hpp"

namespace {

int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                      \
    }                                                                  \
  } while (0)

using S = bcir_ob_scalar;
constexpr S kInf{0, 1}, kNegInf{0, -1};
S v(int64_t x) { return {x, 0}; }
bool eq(S a, S b) { return a == b; }

// --- the oracle tests' worked cases ---------------------------------------------------------------------------------

void test_the_other_objectives_behave_as_their_laws_say() {
  // a path costs its bottleneck; the least bottleneck wins
  {
    const bcir_ob_edge e[] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
    const S w[] = {v(5), v(9), v(7), v(1)};
    S best[4];
    int64_t pred[4];
    CHECK(bcir_ob_dag_best_path(BCIR_OB_MIN_MAX, BCIR_OB_CHECKED, 1, 4, e, w, 4, 0, nullptr, best, pred) == BCIR_OB_OK);
    CHECK(eq(best[3], v(7)) && pred[3] == 1);
  }
  // reachability
  {
    const bcir_ob_edge e[] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
    const S w[] = {v(1), v(0), v(0), v(1)};
    S best[4];
    int64_t pred[4];
    CHECK(bcir_ob_dag_best_path(BCIR_OB_BOOLEAN, BCIR_OB_CHECKED, 1, 4, e, w, 4, 0, nullptr, best, pred) == BCIR_OB_OK);
    CHECK(eq(best[0], v(1)) && eq(best[1], v(1)) && eq(best[2], v(0)) && eq(best[3], v(0)));
  }
  // lexicographic: the first component decides, the second breaks ties
  {
    const bcir_ob_edge e[] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
    const S w[] = {v(1), v(9), v(1), v(2), v(0), v(0), v(0), v(5)};
    S best[8];
    int64_t pred[4];
    CHECK(bcir_ob_dag_best_path(BCIR_OB_LEXICOGRAPHIC, BCIR_OB_CHECKED, 2, 4, e, w, 4, 0, nullptr, best, pred) ==
          BCIR_OB_OK);
    CHECK(eq(best[6], v(1)) && eq(best[7], v(7)) && pred[3] == 2);
  }
  // pareto: a frontier of non-dominated vectors
  const int64_t p12[] = {1, 2}, p22[] = {2, 2}, p31[] = {3, 1}, p13[] = {1, 3};
  CHECK(bcir_ob_dominates(2, p12, p22) && !bcir_ob_dominates(2, p12, p12) && !bcir_ob_dominates(2, p31, p13));
  const int64_t pts[] = {1, 3, 3, 1, 2, 2, 4, 4, 1, 3};
  int64_t out[10];
  size_t n = 0;
  CHECK(bcir_ob_frontier(2, pts, 5, nullptr, out, 5, &n) == BCIR_OB_OK && n == 3);
  CHECK(out[0] == 1 && out[1] == 3 && out[2] == 2 && out[3] == 2 && out[4] == 3 && out[5] == 1);
  const int64_t a[] = {1, 3, 3, 1}, b[] = {2, 2};
  CHECK(bcir_ob_pareto_select(2, a, 2, b, 1, nullptr, out, 5, &n) == BCIR_OB_OK && n == 3);
  CHECK(bcir_ob_pareto_combine(BCIR_OB_CHECKED, 2, a, 2, b, 1, nullptr, out, 5, &n) == BCIR_OB_OK && n == 2);
  CHECK(out[0] == 3 && out[1] == 5 && out[2] == 5 && out[3] == 3);
  const int64_t one[] = {1, 1}, two[] = {2, 2, 1, 3};
  int better = 0;
  CHECK(bcir_ob_pareto_better(2, one, 1, two, 2, nullptr, &better) == BCIR_OB_OK && better == 1);
}

void test_overflow_is_a_policy_not_an_accident() {
  const S max = v(INT64_MAX), one = v(1), five = v(5);
  S out{};
  CHECK(bcir_ob_combine(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, &max, &one, &out) == BCIR_OB_ERR_OVERFLOW);
  CHECK(bcir_ob_combine(BCIR_OB_MIN_PLUS, BCIR_OB_SATURATE, 1, &max, &one, &out) == BCIR_OB_OK && eq(out, max));
  CHECK(bcir_ob_combine(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, &five, &kInf, &out) == BCIR_OB_OK && eq(out, kInf));
  CHECK(bcir_ob_combine(BCIR_OB_MAX_PLUS, BCIR_OB_CHECKED, 1, &kInf, &kNegInf, &out) == BCIR_OB_ERR_INVALID);
  const S min = v(INT64_MIN), neg = v(-1);
  CHECK(bcir_ob_combine(BCIR_OB_MAX_PLUS, BCIR_OB_SATURATE, 1, &min, &neg, &out) == BCIR_OB_OK && eq(out, min));
  // a tuple's first component to fail decides: a non-integral sum before an overflow
  const S ta[] = {kInf, max}, tb[] = {kNegInf, one};
  S t[2];
  CHECK(bcir_ob_combine(BCIR_OB_LEXICOGRAPHIC, BCIR_OB_CHECKED, 2, ta, tb, t) == BCIR_OB_ERR_INVALID);
  const S tc[] = {max, kInf}, td[] = {one, kNegInf};
  CHECK(bcir_ob_combine(BCIR_OB_LEXICOGRAPHIC, BCIR_OB_CHECKED, 2, tc, td, t) == BCIR_OB_ERR_OVERFLOW);
  const int64_t pa[] = {INT64_MAX, 0}, pb[] = {1, 0};
  int64_t po[2];
  size_t n = 0;
  CHECK(bcir_ob_pareto_combine(BCIR_OB_CHECKED, 2, pa, 1, pb, 1, nullptr, po, 1, &n) == BCIR_OB_ERR_OVERFLOW);
  CHECK(bcir_ob_pareto_combine(BCIR_OB_SATURATE, 2, pa, 1, pb, 1, nullptr, po, 1, &n) == BCIR_OB_OK &&
        po[0] == INT64_MAX && n == 1);
}

void test_every_entry_is_admitted_under_both_policies() {
  for (int k = 0; k < 7; k++)
    for (bcir_ob_policy p : {BCIR_OB_CHECKED, BCIR_OB_SATURATE}) {
      uint32_t problems = 77;
      CHECK(bcir_ob_admit(k, p, nullptr, &problems) == BCIR_OB_OK && problems == 0);
      bcir_ob_kind back = BCIR_OB_PARETO;
      CHECK(bcir_ob_lookup(bcir_ob_name(k), &back) == BCIR_OB_OK && back == k);
    }
  bcir_ob_kind kind = BCIR_OB_MIN_PLUS;
  for (const char *bad : {"plus_times", "tropical", ""}) CHECK(bcir_ob_lookup(bad, &kind) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_name(7) == nullptr && bcir_ob_name(-1) == nullptr);
  uint32_t problems = 0;
  CHECK(bcir_ob_admit(BCIR_OB_MIN_PLUS, 2, nullptr, &problems) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_admit(7, BCIR_OB_CHECKED, nullptr, &problems) == BCIR_OB_ERR_INVALID);
}

// --- the law checker, held to the oracle tests' broken entries ------------------------------------------------------

namespace ob = bcir::objectives;

std::pmr::memory_resource *heap() { return std::pmr::new_delete_resource(); }

// `broken`: combine a - b, select min, better <; and `wrong`: a + b, min, better > -- over finite integers.
struct Minus {
  using Value = S;
  bool checked = true, distributive = true, commutative_combine = true, ordered = true;
  bool reversed = false;  // `wrong`: combine a + b, better a > b
  Value combine(const Value &a, const Value &b) const {
    if (a.infinite || b.infinite) return a.infinite ? a : b;
    return v(reversed ? a.value + b.value : a.value - b.value);
  }
  Value select(const Value &a, const Value &b) const { return ob::compare(a, b) <= 0 ? a : b; }
  bool better(const Value &a, const Value &b) const { return reversed ? ob::compare(a, b) > 0 : ob::compare(a, b) < 0; }
  bool member(const Value &) const { return true; }
  std::pair<Value, Value> identities(const Value &) const { return {v(0), kInf}; }
};

// a combine that raises past a bound its samples' pairs never reach but their triples do: only a law's evaluation
// raises, which the checker names apart from a raise in closure
struct Bounded {
  using Value = S;
  bool checked = true, distributive = true, commutative_combine = true, ordered = true;
  Value combine(const Value &a, const Value &b) const {
    if (a.infinite || b.infinite) return a.infinite ? a : b;
    if (a.value + b.value > 100) throw ob::Fail{BCIR_OB_ERR_INVALID};
    return v(a.value + b.value);
  }
  Value select(const Value &a, const Value &b) const { return ob::compare(a, b) <= 0 ? a : b; }
  bool better(const Value &a, const Value &b) const { return ob::compare(a, b) < 0; }
  bool member(const Value &) const { return true; }
  std::pair<Value, Value> identities(const Value &) const { return {v(0), kInf}; }
};

// small exact rationals, enough for the samples here
struct R {
  int64_t n = 0, d = 1;
  R() = default;
  R(int64_t a, int64_t b) {
    const int64_t g = std::gcd(a, b);
    n = g ? a / g : 0;
    d = g ? b / g : 1;
    if (d < 0) n = -n, d = -d;
  }
  bool operator==(const R &o) const { return n == o.n && d == o.d; }
};
R operator+(R a, R b) { return R(a.n * b.d + b.n * a.d, a.d * b.d); }
R operator*(R a, R b) { return R(a.n * b.n, a.d * b.d); }
R rmax(R a, R b) { return a.n * b.d >= b.n * a.d ? a : b; }
struct P {
  R p, r;
  bool operator==(const P &o) const { return p == o.p && r == o.r; }
};

// the expectation semiring, and its oracle-test breakages: `as_max`, `ordered`, `unweighted`
struct Expect {
  using Value = P;
  bool checked = true, distributive = true, commutative_combine = true, ordered = false;
  int broken = 0;  // 1 as_max, 2 ordered, 3 unweighted
  Value combine(const Value &a, const Value &b) const {
    if (broken == 3) return {a.p * b.p, a.r + b.r};
    return {a.p * b.p, a.p * b.r + b.p * a.r};
  }
  Value select(const Value &a, const Value &b) const {
    if (broken == 1) return {rmax(a.p, b.p), rmax(a.r, b.r)};
    return {a.p + b.p, a.r + b.r};
  }
  bool better(const Value &a, const Value &b) const { return a.r.n * b.r.d < b.r.n * a.r.d; }
  bool member(const Value &x) const { return x.p.n >= 0 && x.r.n >= 0; }
  std::pair<Value, Value> identities(const Value &) const { return {{R(1, 1), R(0, 1)}, {R(0, 1), R(0, 1)}}; }
};

void test_a_lawless_operator_is_refused() {
  ob::cvec<S> xs{ob::carry<S>(heap())};
  for (int64_t x : {0, 1, 2, 3, 5, 7, 11, 1000, 12345, 99, 4, 6}) xs.push_back(v(x));
  const uint32_t broken = ob::verify_select(Minus{}, xs);
  CHECK((broken & BCIR_OB_LAW_COMBINE_ASSOCIATIVE) && (broken & BCIR_OB_LAW_COMBINE_COMMUTATIVE));
  CHECK(broken & BCIR_OB_LAW_COMBINE_IDENTITY);
  Minus wrong;
  wrong.reversed = true;
  CHECK(ob::verify_select(wrong, xs) & BCIR_OB_LAW_REALIZE);
  ob::cvec<S> chained{ob::carry<S>(heap())};
  for (int64_t x : {0, 10, 20, 30, 40, 45}) chained.push_back(v(x));
  const uint32_t bounded = ob::verify_select(Bounded{}, chained);
  CHECK((bounded & BCIR_OB_LAW_EVALUATION) && !(bounded & BCIR_OB_LAW_RAISED));
  Minus unordered;
  unordered.ordered = false;
  CHECK(ob::verify_select(unordered, xs) == BCIR_OB_LAW_ORDER_NEEDED);
  CHECK(ob::verify_select(Minus{}, ob::cvec<S>{ob::carry<S>(heap())}) == BCIR_OB_LAW_NO_SAMPLES);

  ob::cvec<P> ps{ob::carry<P>(heap())};
  const int64_t specials[][4] = {{1, 1, 0, 1}, {0, 1, 5, 1}, {1, 1, 1, 1}, {1, 2, 3, 1}, {2, 1, 1, 3},
                                 {0, 1, 0, 1}, {1, 1, 7, 1}, {3, 4, 9, 2}, {5, 3, 1, 7}};
  for (const auto &q : specials) ps.push_back(P{R(q[0], q[1]), R(q[2], q[3])});
  CHECK(ob::verify_sum(Expect{}, ps) == 0);
  const uint32_t as_max = ob::verify_sum(Expect{true, true, true, false, 1}, ps);
  CHECK((as_max & BCIR_OB_LAW_DISTRIBUTIVE) && (as_max & BCIR_OB_LAW_SUM_IDEMPOTENT));
  CHECK(ob::verify_sum(Expect{true, true, true, true, 2}, ps) & BCIR_OB_LAW_SUM_ORDERED);
  CHECK(ob::verify_sum(Expect{true, true, true, false, 3}, ps) & BCIR_OB_LAW_ANNIHILATE);
  CHECK(ob::verify_sum(Expect{true, false, true, false, 0}, ps) & BCIR_OB_LAW_SUM_DISTRIBUTIVE);
  // the C ABI's own expectation over the same samples is admitted; all samples (0, 0) is a choice, idempotent
  std::vector<bcir_ob_pair> cp;
  for (const P &x : ps) cp.push_back({{x.p.n, x.p.d}, {x.r.n, x.r.d}});
  bcir_ob_samples s{cp.size(), 1, nullptr, nullptr, nullptr, cp.data()};
  uint32_t problems = 77;
  CHECK(bcir_ob_verify(BCIR_OB_EXPECTATION, BCIR_OB_CHECKED, &s, nullptr, &problems) == BCIR_OB_OK && problems == 0);
  const bcir_ob_pair zeros[] = {{{0, 1}, {0, 1}}, {{0, 5}, {0, 2}}};
  s = {2, 1, nullptr, nullptr, nullptr, zeros};
  CHECK(bcir_ob_verify(BCIR_OB_EXPECTATION, BCIR_OB_CHECKED, &s, nullptr, &problems) == BCIR_OB_OK &&
        problems == BCIR_OB_LAW_SUM_IDEMPOTENT);
  // the infinities' sum is no integer: min_plus over samples holding both raises, in closure and in the laws
  const S inf_samples[] = {v(1), kInf, kNegInf, v(3)};
  s = {4, 1, inf_samples, nullptr, nullptr, nullptr};
  CHECK(bcir_ob_verify(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, &s, nullptr, &problems) == BCIR_OB_OK &&
        (problems & BCIR_OB_LAW_RAISED) && (problems & BCIR_OB_LAW_EVALUATION));
  // a sample frontier that is not its own frontier fails the select identity
  const size_t np[] = {2, 1};
  const int64_t fp[] = {1, 1, 2, 2, 0, 3};
  s = {2, 2, nullptr, np, fp, nullptr};
  CHECK(bcir_ob_verify(BCIR_OB_PARETO, BCIR_OB_CHECKED, &s, nullptr, &problems) == BCIR_OB_OK &&
        (problems & BCIR_OB_LAW_SELECT_IDENTITY));
}

// --- refusals ---------------------------------------------------------------------------------------------------------

void test_every_refusal() {
  const S a = v(1), b = v(2), two = v(2);
  S out{};
  int flag = 0;
  CHECK(bcir_ob_combine(BCIR_OB_PARETO, BCIR_OB_CHECKED, 1, &a, &b, &out) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_combine(BCIR_OB_MIN_PLUS, 5, 1, &a, &b, &out) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_combine(-1, BCIR_OB_CHECKED, 1, &a, &b, &out) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_combine(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 2, &a, &b, &out) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_combine(BCIR_OB_BOOLEAN, BCIR_OB_CHECKED, 1, &a, &two, &out) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_select(BCIR_OB_EXPECTATION, 1, &a, &b, &out) == BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_better(BCIR_OB_MIN_PLUS, 1, &a, nullptr, &flag) == BCIR_OB_ERR_INVALID);
  const bcir_ob_edge e[] = {{0, 1}, {1, 2}};
  const S w[] = {v(1), v(2)};
  S best[3];
  int64_t pred[3] = {9, 9, 9};
  CHECK(bcir_ob_dag_best_path(BCIR_OB_PARETO, BCIR_OB_CHECKED, 1, 3, e, w, 2, 0, nullptr, best, pred) ==
        BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_dag_best_path(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, 3, e, w, 2, 3, nullptr, best, pred) ==
        BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_dag_best_path(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, 2, e, w, 2, 0, nullptr, best, pred) ==
        BCIR_OB_ERR_INVALID);
  CHECK(bcir_ob_dag_best_path(BCIR_OB_BOOLEAN, BCIR_OB_CHECKED, 1, 3, e, w, 2, 0, nullptr, best, pred) ==
        BCIR_OB_ERR_INVALID);
  CHECK(pred[0] == 9);
  // an overflow along a path writes nothing
  const S big[] = {v(INT64_MAX), v(1)};
  CHECK(bcir_ob_dag_best_path(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, 3, e, big, 2, 0, nullptr, best, pred) ==
        BCIR_OB_ERR_OVERFLOW && pred[0] == 9);
  // the path sum: an edge back from a reached node, a zero denominator, past 64 bits
  const bcir_ob_edge back[] = {{0, 1}, {1, 0}};
  const bcir_ob_pair pw[] = {{{1, 2}, {1, 1}}, {{1, 2}, {1, 1}}};
  bcir_ob_pair val[3];
  val[0] = {{9, 9}, {9, 9}};
  CHECK(bcir_ob_dag_path_sum(2, back, pw, 2, 0, nullptr, val) == BCIR_OB_ERR_ORDER && val[0].p.num == 9);
  const bcir_ob_pair zd[] = {{{1, 0}, {1, 1}}};
  CHECK(bcir_ob_dag_path_sum(2, e, zd, 1, 0, nullptr, val) == BCIR_OB_ERR_INVALID);
  const bcir_ob_pair huge[] = {{{INT64_MAX, 1}, {1, 1}}, {{INT64_MAX, 1}, {1, 1}}};
  CHECK(bcir_ob_dag_path_sum(3, e, huge, 2, 0, nullptr, val) == BCIR_OB_ERR_RANGE && val[0].p.num == 9);
  const bcir_ob_pair minimum[] = {{{INT64_MIN, 1}, {1, 1}}};
  CHECK(bcir_ob_dag_path_sum(2, e, minimum, 1, 0, nullptr, val) == BCIR_OB_ERR_RANGE);
  // an unreached back edge is never read, as the oracle's is not
  const bcir_ob_edge unreached[] = {{0, 1}, {2, 1}};
  const bcir_ob_pair uw[] = {{{1, 1}, {2, 1}}, {{1, 1}, {2, 1}}};
  CHECK(bcir_ob_dag_path_sum(3, unreached, uw, 2, 0, nullptr, val) == BCIR_OB_OK && val[1].r.num == 2);
  // capacity: the count written, nothing else
  const int64_t pts[] = {1, 3, 3, 1};
  int64_t fo[4] = {-7, -7, -7, -7};
  size_t n = 0;
  CHECK(bcir_ob_frontier(2, pts, 2, nullptr, fo, 1, &n) == BCIR_OB_ERR_CAPACITY && n == 2 && fo[0] == -7);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_ob_frontier(2, pts, 2, &broken, fo, 4, &n) == BCIR_OB_ERR_INVALID);
  uint32_t problems = 0;
  const S sb[] = {v(3)};
  bcir_ob_samples s{1, 1, sb, nullptr, nullptr, nullptr};
  CHECK(bcir_ob_verify(BCIR_OB_BOOLEAN, BCIR_OB_CHECKED, &s, nullptr, &problems) == BCIR_OB_ERR_INVALID);
  s = {0, 1, nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_ob_verify(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, &s, nullptr, &problems) == BCIR_OB_OK &&
        problems == BCIR_OB_LAW_NO_SAMPLES);
  CHECK(bcir_ob_verify(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, nullptr, nullptr, &problems) == BCIR_OB_ERR_INVALID);
}

// --- every allocation refused in turn ---------------------------------------------------------------------------------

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
  if (!q) {
    void *r = std::malloc(n ? n : 1);
    if (r) c->live++;
    return r;
  }
  return std::realloc(q, n ? n : 1);
}
void count_free(void *ctx, void *q) {
  Counting *c = static_cast<Counting *>(ctx);
  if (q) {
    c->live--;
    std::free(q);
  }
}

template <class Call> void refused_in_turn(Call &&call) {
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  CHECK(call(&al) == BCIR_OB_OK && probe.live == 0);
  CHECK(probe.attempts > 0);
  for (size_t fail = 1; fail <= probe.attempts; fail++) {
    Counting c;
    c.fail_at = fail;
    bcir_host_allocator f{&c, count_alloc, count_realloc, count_free};
    CHECK(call(&f) == BCIR_OB_ERR_NOMEM && c.live == 0);
  }
}

void test_every_allocation_refused_in_turn() {
  for (int k = 0; k < 7; k++)
    refused_in_turn([&](const bcir_host_allocator *al) {
      uint32_t problems = 0;
      return bcir_ob_admit(k, BCIR_OB_CHECKED, al, &problems);
    });
  const int64_t a[] = {1, 3, 3, 1, 2, 2}, b[] = {0, 1, 1, 0};
  refused_in_turn([&](const bcir_host_allocator *al) {
    int64_t out[12];
    size_t n = 0;
    return bcir_ob_pareto_combine(BCIR_OB_CHECKED, 2, a, 3, b, 2, al, out, 6, &n);
  });
  const bcir_ob_edge e[] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
  const S w[] = {v(1), v(9), v(1), v(2), v(0), v(0), v(0), v(5)};
  refused_in_turn([&](const bcir_host_allocator *al) {
    S best[8];
    int64_t pred[4];
    return bcir_ob_dag_best_path(BCIR_OB_LEXICOGRAPHIC, BCIR_OB_CHECKED, 2, 4, e, w, 4, 0, al, best, pred);
  });
  const bcir_ob_pair pw[] = {{{1, 2}, {1, 1}}, {{1, 2}, {3, 1}}, {{1, 1}, {2, 1}}, {{1, 1}, {0, 1}}};
  refused_in_turn([&](const bcir_host_allocator *al) {
    bcir_ob_pair val[4];
    return bcir_ob_dag_path_sum(4, e, pw, 4, 0, al, val);
  });
}

// --- determinism ------------------------------------------------------------------------------------------------------

void test_determinism() {
  const bcir_ob_edge e[] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}, {0, 3}};
  const S w[] = {v(4), v(1), v(2), v(5), v(7)};
  S b1[4], b2[4];
  int64_t p1[4], p2[4];
  CHECK(bcir_ob_dag_best_path(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, 4, e, w, 5, 0, nullptr, b1, p1) == BCIR_OB_OK);
  CHECK(bcir_ob_dag_best_path(BCIR_OB_MIN_PLUS, BCIR_OB_CHECKED, 1, 4, e, w, 5, 0, nullptr, b2, p2) == BCIR_OB_OK);
  for (int k = 0; k < 4; k++) CHECK(eq(b1[k], b2[k]) && p1[k] == p2[k]);
  CHECK(eq(b1[3], v(6)) && p1[3] == 1);
}

// --- the text driver --------------------------------------------------------------------------------------------------

const char *status_word(bcir_ob_status s) {
  switch (s) {
    case BCIR_OB_ERR_INVALID: return "invalid";
    case BCIR_OB_ERR_OVERFLOW: return "overflow";
    case BCIR_OB_ERR_ORDER: return "order";
    case BCIR_OB_ERR_RANGE: return "range";
    case BCIR_OB_ERR_NOMEM: return "nomem";
    case BCIR_OB_ERR_CAPACITY: return "capacity";
    default: return "?";
  }
}

constexpr const char *kLaws[] = {"no_samples", "closure", "raised", "combine_identity", "select_identity",
                                 "combine_associative", "select_associative", "distributive", "evaluation",
                                 "select_commutative", "combine_commutative", "select_idempotent", "irreflexive",
                                 "antisymmetric", "realize", "transitive", "order_needed", "sum_ordered",
                                 "identity_outside", "annihilate", "sum_distributive", "sum_idempotent"};

struct Reader {
  std::istringstream in;
  explicit Reader(const std::string &line) : in(line) {}
  std::string word() { std::string w; in >> w; return w; }
  int64_t num() { return std::strtoll(word().c_str(), nullptr, 10); }
  size_t size() { return static_cast<size_t>(num()); }
  S scalar() {
    const std::string w = word();
    if (w == "inf") return kInf;
    if (w == "-inf") return kNegInf;
    return v(std::strtoll(w.c_str(), nullptr, 10));
  }
  bcir_ob_pair pair() {
    bcir_ob_pair p;
    p.p.num = num(), p.p.den = num(), p.r.num = num(), p.r.den = num();
    return p;
  }
};

std::string text(S s) {
  if (s.infinite) return s.infinite > 0 ? "inf" : "-inf";
  return std::to_string(s.value);
}
std::string tuple_text(const S *s, size_t n) {
  std::string out = "(";
  for (size_t k = 0; k < n; k++) out += (k ? "," : "") + text(s[k]);
  return out + ")";
}
std::string frontier_text(const int64_t *p, size_t n, size_t arity) {
  std::string out = "{";
  for (size_t k = 0; k < n; k++) {
    out += k ? ";" : "";
    for (size_t j = 0; j < arity; j++) out += (j ? "," : "") + std::to_string(p[k * arity + j]);
  }
  return out + "}";
}
std::string pair_text(const bcir_ob_pair &p) {
  return std::to_string(p.p.num) + "/" + std::to_string(p.p.den) + ":" + std::to_string(p.r.num) + "/" +
         std::to_string(p.r.den);
}
int kind_of(const std::string &w) {
  bcir_ob_kind k = BCIR_OB_MIN_PLUS;
  return bcir_ob_lookup(w.c_str(), &k) == BCIR_OB_OK ? static_cast<int>(k) : 99;
}
int policy_of(const std::string &w) { return w == "saturate" ? BCIR_OB_SATURATE : BCIR_OB_CHECKED; }

std::string answer(const std::string &line) {
  Reader r(line);
  const std::string op = r.word();
  if (op == "lookup") {
    bcir_ob_kind k;
    const bcir_ob_status s = bcir_ob_lookup(r.word().c_str(), &k);
    return s ? std::string("error ") + status_word(s) : std::string("kind ") + bcir_ob_name(k);
  }
  if (op == "combine" || op == "select" || op == "better") {
    const int k = kind_of(r.word());
    const int p = op == "combine" ? policy_of(r.word()) : BCIR_OB_CHECKED;
    const size_t arity = r.size();
    std::vector<S> a(arity), b(arity), out(arity);
    for (S &x : a) x = r.scalar();
    for (S &x : b) x = r.scalar();
    int flag = 0;
    const bcir_ob_status s = op == "combine" ? bcir_ob_combine(k, p, arity, a.data(), b.data(), out.data())
                             : op == "select" ? bcir_ob_select(k, arity, a.data(), b.data(), out.data())
                                              : bcir_ob_better(k, arity, a.data(), b.data(), &flag);
    if (s) return std::string("error ") + status_word(s);
    if (op == "better") return "better " + std::to_string(flag);
    return "value " + (k == BCIR_OB_LEXICOGRAPHIC ? tuple_text(out.data(), arity) : text(out[0]));
  }
  if (op == "dominates") {
    const size_t arity = r.size();
    std::vector<int64_t> a(arity), b(arity);
    for (int64_t &x : a) x = r.num();
    for (int64_t &x : b) x = r.num();
    return "dominates " + std::to_string(bcir_ob_dominates(arity, a.data(), b.data()));
  }
  if (op == "frontier" || op == "pcombine" || op == "pselect" || op == "pbetter") {
    const int p = op == "pcombine" ? policy_of(r.word()) : BCIR_OB_CHECKED;
    const size_t arity = r.size();
    std::vector<int64_t> a(r.size() * arity);
    for (int64_t &x : a) x = r.num();
    std::vector<int64_t> b;
    if (op != "frontier") {
      b.resize(r.size() * arity);
      for (int64_t &x : b) x = r.num();
    }
    const size_t na = arity ? a.size() / arity : 0, nb = arity ? b.size() / arity : 0;
    std::vector<int64_t> out(na * nb * arity + na * arity + nb * arity + 1);
    const size_t cap = na * nb + na + nb;
    size_t n = 0;
    int flag = 0;
    bcir_ob_status s = BCIR_OB_OK;
    if (op == "frontier") s = bcir_ob_frontier(arity, a.data(), na, nullptr, out.data(), cap, &n);
    else if (op == "pcombine") s = bcir_ob_pareto_combine(p, arity, a.data(), na, b.data(), nb, nullptr, out.data(), cap, &n);
    else if (op == "pselect") s = bcir_ob_pareto_select(arity, a.data(), na, b.data(), nb, nullptr, out.data(), cap, &n);
    else s = bcir_ob_pareto_better(arity, a.data(), na, b.data(), nb, nullptr, &flag);
    if (s) return std::string("error ") + status_word(s);
    if (op == "pbetter") return "better " + std::to_string(flag);
    return "frontier " + frontier_text(out.data(), n, arity);
  }
  if (op == "ecombine" || op == "eselect") {
    const bcir_ob_pair a = r.pair(), b = r.pair();
    bcir_ob_pair out{};
    const bcir_ob_status s = op == "ecombine" ? bcir_ob_expect_combine(&a, &b, &out) : bcir_ob_expect_select(&a, &b, &out);
    return s ? std::string("error ") + status_word(s) : "pair " + pair_text(out);
  }
  if (op == "verify" || op == "admit") {
    const int k = kind_of(r.word());
    const int p = policy_of(r.word());
    uint32_t problems = 0;
    bcir_ob_status s;
    if (op == "admit") {
      s = bcir_ob_admit(k, p, nullptr, &problems);
    } else {
      const size_t arity = r.size(), count = r.size();
      std::vector<S> scalars;
      std::vector<size_t> np;
      std::vector<int64_t> pts;
      std::vector<bcir_ob_pair> pairs;
      for (size_t i = 0; i < count; i++) {
        if (k == BCIR_OB_PARETO) {
          np.push_back(r.size());
          for (size_t j = 0; j < np.back() * arity; j++) pts.push_back(r.num());
        } else if (k == BCIR_OB_EXPECTATION) {
          pairs.push_back(r.pair());
        } else {
          for (size_t j = 0; j < arity; j++) scalars.push_back(r.scalar());
        }
      }
      const bcir_ob_samples smp{count, arity, scalars.data(), np.data(), pts.data(), pairs.data()};
      s = bcir_ob_verify(k, p, &smp, nullptr, &problems);
    }
    if (s) return std::string("error ") + status_word(s);
    std::string out = "problems";
    for (int b = 0; b < 22; b++)
      if (problems & (1u << b)) out += std::string(" ") + kLaws[b];
    return problems ? out : out + " -";
  }
  if (op == "best") {
    const int k = kind_of(r.word());
    const int p = policy_of(r.word());
    const size_t arity = r.size(), n = r.size(), source = r.size(), m = r.size();
    std::vector<bcir_ob_edge> edges(m);
    std::vector<S> w(m * arity);
    for (size_t e = 0; e < m; e++) {
      edges[e].u = r.size();
      edges[e].v = r.size();
      for (size_t j = 0; j < arity; j++) w[e * arity + j] = r.scalar();
    }
    const size_t width = m ? arity : (k == BCIR_OB_LEXICOGRAPHIC ? 0 : 1);
    std::vector<S> best(n * width + 1);
    std::vector<int64_t> pred(n + 1);
    const bcir_ob_status s = bcir_ob_dag_best_path(k, p, arity, n, edges.data(), w.data(), m, source, nullptr,
                                                   best.data(), pred.data());
    if (s) return std::string("error ") + status_word(s);
    std::string out = "best";
    for (size_t x = 0; x < n; x++)
      out += " " + (k == BCIR_OB_LEXICOGRAPHIC ? tuple_text(best.data() + x * width, width) : text(best[x]));
    out += " | pred";
    for (size_t x = 0; x < n; x++) out += " " + std::to_string(pred[x]);
    return out;
  }
  if (op == "pathsum") {
    const size_t n = r.size(), source = r.size(), m = r.size();
    std::vector<bcir_ob_edge> edges(m);
    std::vector<bcir_ob_pair> w(m);
    for (size_t e = 0; e < m; e++) {
      edges[e].u = r.size();
      edges[e].v = r.size();
      w[e] = r.pair();
    }
    std::vector<bcir_ob_pair> val(n + 1);
    const bcir_ob_status s = bcir_ob_dag_path_sum(n, edges.data(), w.data(), m, source, nullptr, val.data());
    if (s) return std::string("error ") + status_word(s);
    std::string out = "sum";
    for (size_t x = 0; x < n; x++) out += " " + pair_text(val[x]);
    return out;
  }
  return "error unknown-case";
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    std::ifstream in(argv[1]);
    if (!in) {
      std::fprintf(stderr, "test_objectives: cannot read %s\n", argv[1]);
      return 2;
    }
    std::string line;
    while (std::getline(in, line))
      if (!line.empty()) std::printf("%s\n", answer(line).c_str());
    return 0;
  }
  test_the_other_objectives_behave_as_their_laws_say();
  test_overflow_is_a_policy_not_an_accident();
  test_every_entry_is_admitted_under_both_policies();
  test_a_lawless_operator_is_refused();
  test_every_refusal();
  test_every_allocation_refused_in_turn();
  test_determinism();
  if (failures) {
    std::printf("test_objectives: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_objectives: OK\n");
  return 0;
}
