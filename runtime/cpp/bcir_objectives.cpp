//===- bcir_objectives.cpp - the typed objective registry (PORT-6, kbcir.objectives) ---------------------------------===//
//
// The oracle's `bcir/kbcir/objectives.py` step for step behind `bcir_objectives.h`: the seven entries' operations
// under the two overflow policies, the Pareto frontier, the expectation semiring over exact rationals, the laws of
// `verify_objective` (the templates of `bcir_objectives.hpp`, here over the registry's own operations) and the two
// relaxations over a layered DAG. Memory comes from one phase arena over the caller's allocator (bcir_solver.hpp), and
// the C entry points catch what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_objectives.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>

#include "bcir_objectives.hpp"
#include "bcir_solver.hpp"

namespace {

using bcir::objectives::carry;
using bcir::objectives::compare;
using bcir::objectives::cvec;
using bcir::objectives::Fail;
using bcir::objectives::Frontier;
using bcir::objectives::Point;
using bcir::objectives::Tuple;
using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using Mem = std::pmr::memory_resource;

constexpr const char *kNames[7] = {"min_plus", "max_plus", "min_max", "boolean", "lexicographic", "pareto",
                                   "expectation"};

bool known_kind(int k) { return k >= 0 && k < 7; }
bool known_policy(int p) { return p == BCIR_OB_CHECKED || p == BCIR_OB_SATURATE; }
bool scalar_kind(bcir_ob_kind k) { return k <= BCIR_OB_BOOLEAN; }
bool boolean(const bcir_ob_scalar &s) { return s.infinite == 0 && (s.value == 0 || s.value == 1); }

// --- the scalar entries: min_plus, max_plus, min_max, boolean ---------------------------------------------------------

struct ScalarOps {
  using Value = bcir_ob_scalar;
  bcir_ob_kind kind;
  bool checked;
  bool distributive = true, commutative_combine = true, ordered = true;
  Value combine(const Value &a, const Value &b) const {
    switch (kind) {
      case BCIR_OB_MIN_PLUS:
      case BCIR_OB_MAX_PLUS: return bcir::objectives::add(a, b, checked);
      case BCIR_OB_MIN_MAX: return compare(a, b) >= 0 ? a : b;  // the bottleneck: `a if a >= b else b`
      default: return a.value ? b : a;                          // `a and b`
    }
  }
  Value select(const Value &a, const Value &b) const {
    switch (kind) {
      case BCIR_OB_MAX_PLUS: return compare(a, b) >= 0 ? a : b;
      case BCIR_OB_BOOLEAN: return a.value ? a : b;  // `a or b`
      default: return compare(a, b) <= 0 ? a : b;
    }
  }
  bool better(const Value &a, const Value &b) const {
    switch (kind) {
      case BCIR_OB_MAX_PLUS: return compare(a, b) > 0;
      case BCIR_OB_BOOLEAN: return a.value && !b.value;
      default: return compare(a, b) < 0;
    }
  }
  bool member(const Value &v) const { return kind != BCIR_OB_BOOLEAN || boolean(v); }
  std::pair<Value, Value> identities(const Value &) const {
    switch (kind) {
      case BCIR_OB_MIN_PLUS: return {{0, 0}, {0, 1}};
      case BCIR_OB_MAX_PLUS: return {{0, 0}, {0, -1}};
      case BCIR_OB_MIN_MAX: return {{0, -1}, {0, 1}};
      default: return {{1, 0}, {0, 0}};
    }
  }
};

// --- lexicographic: tuples of one arity, added componentwise, compared in priority order -----------------------------

struct TupleOps {
  using Value = Tuple;
  Mem *mem;
  bool checked;
  bool distributive = true, commutative_combine = true, ordered = true;
  Value combine(const Value &a, const Value &b) const {
    if (a.size() != b.size()) throw Fail{BCIR_OB_ERR_INVALID};  // "lexicographic values must have one arity"
    Value out{carry<bcir_ob_scalar>(mem)};
    out.reserve(a.size());
    for (size_t k = 0; k < a.size(); k++) out.push_back(bcir::objectives::add(a[k], b[k], checked));
    return out;
  }
  Value select(const Value &a, const Value &b) const { return compare(a, b) <= 0 ? a : b; }
  bool better(const Value &a, const Value &b) const { return compare(a, b) < 0; }
  bool member(const Value &) const { return true; }
  std::pair<Value, Value> identities(const Value &first) const {
    Value one(first.size(), bcir_ob_scalar{0, 0}, carry<bcir_ob_scalar>(mem));
    Value zero(first.size(), bcir_ob_scalar{0, 1}, carry<bcir_ob_scalar>(mem));
    return {std::move(one), std::move(zero)};
  }
};

// --- pareto: frontiers of non-dominated vectors ------------------------------------------------------------------------

// The set the points name: sorted, each once.
void as_set(Frontier &f) {
  std::sort(f.begin(), f.end(), bcir::objectives::point_less);
  f.erase(std::unique(f.begin(), f.end()), f.end());
}

// `frontier`: the members no other member dominates.
Frontier frontier_of(Frontier members, Mem *mem) {
  as_set(members);
  Frontier out{carry<Point>(mem)};
  for (const Point &p : members) {
    bool dominated = false;
    for (const Point &q : members)
      if (!(q == p) && bcir::objectives::dominates(q, p)) {
        dominated = true;
        break;
      }
    if (!dominated) out.push_back(p);
  }
  return out;
}

struct FrontierOps {
  using Value = Frontier;
  Mem *mem;
  bool checked;
  bool distributive = false, commutative_combine = true, ordered = true;
  Value combine(const Value &a, const Value &b) const {
    Frontier sums{carry<Point>(mem)};
    for (const Point &p : a)
      for (const Point &q : b) {
        Point s{carry<int64_t>(mem)};
        const size_t n = std::min(p.size(), q.size());  // `zip`
        for (size_t k = 0; k < n; k++) s.push_back(bcir::objectives::add({p[k], 0}, {q[k], 0}, checked).value);
        sums.push_back(std::move(s));
      }
    return frontier_of(std::move(sums), mem);
  }
  Value select(const Value &a, const Value &b) const {
    Frontier both(a);
    both.insert(both.end(), b.begin(), b.end());
    return frontier_of(std::move(both), mem);
  }
  // `a` dominates `b` as a set: every point of `b` is dominated by or equal to one of `a`, and the sets differ.
  bool better(const Value &a, const Value &b) const {
    if (a == b) return false;
    for (const Point &q : b) {
      bool covered = false;
      for (const Point &p : a)
        if (p == q || bcir::objectives::dominates(p, q)) {
          covered = true;
          break;
        }
      if (!covered) return false;
    }
    return true;
  }
  bool member(const Value &v) const { return frontier_of(v, mem) == v; }
  std::pair<Value, Value> identities(const Value &first) const {
    const size_t arity = first.empty() ? 0 : first.front().size();
    Frontier one{carry<Point>(mem)};
    one.push_back(Point(arity, 0, carry<int64_t>(mem)));
    return {std::move(one), Frontier{carry<Point>(mem)}};
  }
};

// --- expectation: pairs of exact rationals ------------------------------------------------------------------------------

struct Q {
  int64_t n = 0, d = 1;
  bool operator==(const Q &o) const { return n == o.n && d == o.d; }
};

// A part of a result: its magnitude below 2^63, so every part negates.
int64_t part(uint64_t magnitude, bool negative) {
  if (magnitude > static_cast<uint64_t>(INT64_MAX)) throw Fail{BCIR_OB_ERR_RANGE};
  return negative ? -static_cast<int64_t>(magnitude) : static_cast<int64_t>(magnitude);
}

uint64_t magnitude(int64_t v) { return v < 0 ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v); }

// n / d in lowest terms (d nonzero), the denominator positive.
Q reduce(int64_t n, int64_t d) {
  const bool negative = (n < 0) != (d < 0);
  uint64_t a = magnitude(n), b = magnitude(d);
  uint64_t x = a, y = b;
  while (y) {
    const uint64_t t = x % y;
    x = y;
    y = t;
  }
  if (a == 0) return {0, 1};
  return {part(a / x, negative), part(b / x, false)};
}

// Two words, unsigned: the one sum of `plus` before it is reduced, no more.
struct Wide { uint64_t hi = 0, lo = 0; };

Wide mul(uint64_t a, uint64_t b) {
  const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
  const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
  return {p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (mid << 32) | (p00 & 0xFFFFFFFFu)};
}
bool less(Wide a, Wide b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; }
Wide sum(Wide a, Wide b) { return {a.hi + b.hi + (a.lo + b.lo < a.lo), a.lo + b.lo}; }  // below 2^127 here
Wide difference(Wide a, Wide b) { return {a.hi - b.hi - (a.lo < b.lo), a.lo - b.lo}; }   // a >= b
// a / d and a % d, for 0 < d < 2^63.
Wide divide(Wide a, uint64_t d, uint64_t &rem) {
  Wide q{a.hi / d, 0};
  uint64_t r = a.hi % d;
  for (int bit = 63; bit >= 0; bit--) {
    r = (r << 1) | ((a.lo >> bit) & 1u);
    if (r >= d) {
      r -= d;
      q.lo |= uint64_t{1} << bit;
    }
  }
  rem = r;
  return q;
}
uint64_t gcd(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

// x + y over reduced operands: with g = gcd(x.d, y.d), n = x.n (y.d / g) + y.n (x.d / g) and d = x.d (y.d / g), whose
// common factor is gcd(n, g) (Knuth, 4.5.1) -- so the answer is exact whatever 64 bits the unreduced sum passes.
Q plus(Q x, Q y) {
  const uint64_t g = gcd(magnitude(x.d), magnitude(y.d));
  const Wide a = mul(magnitude(x.n), magnitude(y.d) / g), b = mul(magnitude(y.n), magnitude(x.d) / g);
  const bool an = x.n < 0, bn = y.n < 0;
  Wide n;
  bool negative = an;
  if (an == bn) n = sum(a, b);
  else if (less(a, b)) n = difference(b, a), negative = bn;
  else n = difference(a, b);
  if (n.hi == 0 && n.lo == 0) return {0, 1};
  uint64_t rem = 0;
  divide(n, g, rem);
  const uint64_t h = gcd(g, rem);  // gcd(n, g)
  const Wide nn = divide(n, h, rem);
  const Wide d = divide(mul(magnitude(x.d), magnitude(y.d) / g), h, rem);
  if (nn.hi || d.hi) throw Fail{BCIR_OB_ERR_RANGE};
  return {part(nn.lo, negative), part(d.lo, false)};
}

// x * y over reduced operands: cross-reduced first, the product is in lowest terms, so it fits exactly where the
// answer does.
Q times(Q x, Q y) {
  const uint64_t g1 = std::max<uint64_t>(1, gcd(magnitude(x.n), magnitude(y.d))),
                 g2 = std::max<uint64_t>(1, gcd(magnitude(y.n), magnitude(x.d)));
  const Wide n = mul(magnitude(x.n) / g1, magnitude(y.n) / g2), d = mul(magnitude(x.d) / g2, magnitude(y.d) / g1);
  if (n.hi || d.hi) throw Fail{BCIR_OB_ERR_RANGE};
  if (n.lo == 0) return {0, 1};
  return {part(n.lo, (x.n < 0) != (y.n < 0)), part(d.lo, false)};
}

struct Pair {
  Q p, r;
  bool operator==(const Pair &o) const { return p == o.p && r == o.r; }
};

struct PairOps {
  using Value = Pair;
  bool checked;
  bool distributive = true, commutative_combine = true, ordered = false;
  Value combine(const Value &a, const Value &b) const {
    return {times(a.p, b.p), plus(times(a.p, b.r), times(b.p, a.r))};
  }
  Value select(const Value &a, const Value &b) const { return {plus(a.p, b.p), plus(a.r, b.r)}; }
  bool better(const Value &, const Value &) const { return false; }
  bool member(const Value &v) const { return v.p.n >= 0 && v.r.n >= 0; }
  std::pair<Value, Value> identities(const Value &) const { return {{{1, 1}, {0, 1}}, {{0, 1}, {0, 1}}}; }
};

// --- the C side's values --------------------------------------------------------------------------------------------

// A rational read: a zero denominator is no rational; a part of -2^63, whose magnitude no part holds, is past the range.
bool read_ratio(const bcir_ob_ratio &r, Q &out) {
  if (r.den == 0) return false;
  if (r.num == INT64_MIN || r.den == INT64_MIN) throw Fail{BCIR_OB_ERR_RANGE};
  out = reduce(r.num, r.den);
  return true;
}
bool read_pair(const bcir_ob_pair &v, Pair &out) { return read_ratio(v.p, out.p) && read_ratio(v.r, out.r); }
bcir_ob_pair write_pair(const Pair &v) { return {{v.p.n, v.p.d}, {v.r.n, v.r.d}}; }

Frontier read_points(size_t arity, const int64_t *pts, size_t n, Mem *mem) {
  Frontier f{carry<Point>(mem)};
  f.reserve(n);
  for (size_t k = 0; k < n; k++) f.push_back(Point(pts + k * arity, pts + (k + 1) * arity, carry<int64_t>(mem)));
  as_set(f);
  return f;
}

bcir_ob_status write_points(const Frontier &f, size_t arity, int64_t *out, size_t cap, size_t *n_out) {
  *n_out = f.size();
  if (f.size() > cap || (f.size() && arity && !out)) return BCIR_OB_ERR_CAPACITY;
  for (size_t k = 0; k < f.size(); k++) std::copy(f[k].begin(), f[k].end(), out + k * arity);
  return BCIR_OB_OK;
}

template <class Body> bcir_ob_status guarded(const bcir_host_allocator *allocator, Body &&body) {
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_OB_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the call's one release point
    return body(&arena);
  } catch (const Fail &f) {
    return f.status;
  } catch (const std::bad_alloc &) {
    return BCIR_OB_ERR_NOMEM;
  }
}

// --- the registry's own samples (`_samples`'s shapes; the library's own fixed stream) --------------------------------

struct Stream {
  uint64_t s;
  uint64_t next() {  // splitmix64
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int64_t below(uint64_t n) { return static_cast<int64_t>(next() % n); }
};

}  // namespace

extern "C" bcir_ob_status bcir_ob_lookup(const char *name, bcir_ob_kind *kind) {
  if (!name || !kind) return BCIR_OB_ERR_INVALID;
  for (int k = 0; k < 7; k++)
    if (std::strcmp(name, kNames[k]) == 0) {
      *kind = static_cast<bcir_ob_kind>(k);
      return BCIR_OB_OK;
    }
  return BCIR_OB_ERR_INVALID;
}

extern "C" const char *bcir_ob_name(int kind) { return known_kind(kind) ? kNames[kind] : nullptr; }

namespace {

// The operands of a scalar or tuple operation, checked against the carrier.
bool operands(int k, size_t arity, const bcir_ob_scalar *a, const bcir_ob_scalar *b) {
  if (!known_kind(k)) return false;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  if (!scalar_kind(kind) && kind != BCIR_OB_LEXICOGRAPHIC) return false;
  if (scalar_kind(kind) && arity != 1) return false;
  if (arity && (!a || !b)) return false;
  if (kind == BCIR_OB_BOOLEAN && (!boolean(*a) || !boolean(*b))) return false;
  return true;
}

}  // namespace

extern "C" bcir_ob_status bcir_ob_combine(int k, int policy, size_t arity, const bcir_ob_scalar *a,
                                          const bcir_ob_scalar *b, bcir_ob_scalar *out) {
  if (!operands(k, arity, a, b) || !known_policy(policy) || (arity && !out)) return BCIR_OB_ERR_INVALID;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  return guarded(nullptr, [&](Mem *mem) {
    const bool checked = policy == BCIR_OB_CHECKED;
    if (scalar_kind(kind)) {
      *out = ScalarOps{kind, checked}.combine(*a, *b);
      return BCIR_OB_OK;
    }
    const TupleOps ops{mem, checked};
    const Tuple x(a, a + arity, carry<bcir_ob_scalar>(mem)), y(b, b + arity, carry<bcir_ob_scalar>(mem));
    const Tuple c = ops.combine(x, y);
    std::copy(c.begin(), c.end(), out);
    return BCIR_OB_OK;
  });
}

extern "C" bcir_ob_status bcir_ob_select(int k, size_t arity, const bcir_ob_scalar *a, const bcir_ob_scalar *b,
                                         bcir_ob_scalar *out) {
  if (!operands(k, arity, a, b) || (arity && !out)) return BCIR_OB_ERR_INVALID;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  if (scalar_kind(kind)) {
    *out = ScalarOps{kind, true}.select(*a, *b);
    return BCIR_OB_OK;
  }
  int c = 0;
  for (size_t k = 0; k < arity && !c; k++) c = compare(a[k], b[k]);
  std::copy(c <= 0 ? a : b, (c <= 0 ? a : b) + arity, out);
  return BCIR_OB_OK;
}

extern "C" bcir_ob_status bcir_ob_better(int k, size_t arity, const bcir_ob_scalar *a, const bcir_ob_scalar *b,
                                         int *better) {
  if (!operands(k, arity, a, b) || !better) return BCIR_OB_ERR_INVALID;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  if (scalar_kind(kind)) {
    *better = ScalarOps{kind, true}.better(*a, *b);
    return BCIR_OB_OK;
  }
  int c = 0;
  for (size_t k = 0; k < arity && !c; k++) c = compare(a[k], b[k]);
  *better = c < 0;
  return BCIR_OB_OK;
}

extern "C" int bcir_ob_dominates(size_t arity, const int64_t *a, const int64_t *b) {
  if (arity && (!a || !b)) return 0;
  bool strict = false;
  for (size_t k = 0; k < arity; k++) {
    if (a[k] > b[k]) return 0;
    strict = strict || a[k] < b[k];
  }
  return strict;
}

extern "C" bcir_ob_status bcir_ob_frontier(size_t arity, const int64_t *points, size_t n,
                                           const bcir_host_allocator *allocator, int64_t *out, size_t cap,
                                           size_t *n_out) {
  if ((n && arity && !points) || !n_out) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    return write_points(frontier_of(read_points(arity, points, n, mem), mem), arity, out, cap, n_out);
  });
}

extern "C" bcir_ob_status bcir_ob_pareto_combine(int policy, size_t arity, const int64_t *a, size_t na,
                                                 const int64_t *b, size_t nb, const bcir_host_allocator *allocator,
                                                 int64_t *out, size_t cap, size_t *n_out) {
  if (!known_policy(policy) || (na && arity && !a) || (nb && arity && !b) || !n_out) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    const FrontierOps ops{mem, policy == BCIR_OB_CHECKED};
    return write_points(ops.combine(read_points(arity, a, na, mem), read_points(arity, b, nb, mem)), arity, out, cap,
                        n_out);
  });
}

extern "C" bcir_ob_status bcir_ob_pareto_select(size_t arity, const int64_t *a, size_t na, const int64_t *b, size_t nb,
                                                const bcir_host_allocator *allocator, int64_t *out, size_t cap,
                                                size_t *n_out) {
  if ((na && arity && !a) || (nb && arity && !b) || !n_out) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    const FrontierOps ops{mem, true};
    return write_points(ops.select(read_points(arity, a, na, mem), read_points(arity, b, nb, mem)), arity, out, cap,
                        n_out);
  });
}

extern "C" bcir_ob_status bcir_ob_pareto_better(size_t arity, const int64_t *a, size_t na, const int64_t *b,
                                                size_t nb, const bcir_host_allocator *allocator, int *better) {
  if ((na && arity && !a) || (nb && arity && !b) || !better) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    const FrontierOps ops{mem, true};
    *better = ops.better(read_points(arity, a, na, mem), read_points(arity, b, nb, mem));
    return BCIR_OB_OK;
  });
}

extern "C" bcir_ob_status bcir_ob_expect_combine(const bcir_ob_pair *a, const bcir_ob_pair *b, bcir_ob_pair *out) {
  Pair x, y;
  if (!a || !b || !out) return BCIR_OB_ERR_INVALID;
  return guarded(nullptr, [&](Mem *) {
    if (!read_pair(*a, x) || !read_pair(*b, y)) return BCIR_OB_ERR_INVALID;
    *out = write_pair(PairOps{true}.combine(x, y));
    return BCIR_OB_OK;
  });
}

extern "C" bcir_ob_status bcir_ob_expect_select(const bcir_ob_pair *a, const bcir_ob_pair *b, bcir_ob_pair *out) {
  Pair x, y;
  if (!a || !b || !out) return BCIR_OB_ERR_INVALID;
  return guarded(nullptr, [&](Mem *) {
    if (!read_pair(*a, x) || !read_pair(*b, y)) return BCIR_OB_ERR_INVALID;
    *out = write_pair(PairOps{true}.select(x, y));
    return BCIR_OB_OK;
  });
}

namespace {

// `verify_objective` over samples already read.
template <class Ops> uint32_t verify(const Ops &ops, const cvec<typename Ops::Value> &xs, bool sum) {
  return sum ? bcir::objectives::verify_sum(ops, xs) : bcir::objectives::verify_select(ops, xs);
}

uint32_t verify_samples(bcir_ob_kind kind, bool checked, const bcir_ob_samples &s, Mem *mem) {
  if (scalar_kind(kind)) {
    cvec<bcir_ob_scalar> xs(s.scalars, s.scalars + s.count, carry<bcir_ob_scalar>(mem));
    return verify(ScalarOps{kind, checked}, xs, false);
  }
  if (kind == BCIR_OB_LEXICOGRAPHIC) {
    cvec<Tuple> xs{carry<Tuple>(mem)};
    for (size_t k = 0; k < s.count; k++)
      xs.push_back(Tuple(s.scalars + k * s.arity, s.scalars + (k + 1) * s.arity, carry<bcir_ob_scalar>(mem)));
    return verify(TupleOps{mem, checked}, xs, false);
  }
  if (kind == BCIR_OB_PARETO) {
    cvec<Frontier> xs{carry<Frontier>(mem)};
    size_t at = 0;
    for (size_t k = 0; k < s.count; k++) {
      xs.push_back(read_points(s.arity, s.points + at * s.arity, s.n_points[k], mem));
      at += s.n_points[k];
    }
    return verify(FrontierOps{mem, checked}, xs, false);
  }
  cvec<Pair> xs{carry<Pair>(mem)};
  for (size_t k = 0; k < s.count; k++) {
    Pair v;
    if (!read_pair(s.pairs[k], v)) throw Fail{BCIR_OB_ERR_INVALID};
    xs.push_back(v);
  }
  return verify(PairOps{checked}, xs, true);
}

bool samples_ok(bcir_ob_kind kind, const bcir_ob_samples &s) {
  if (!s.count) return true;
  if (scalar_kind(kind)) {
    if (s.arity != 1 || !s.scalars) return false;
    if (kind == BCIR_OB_BOOLEAN)
      for (size_t k = 0; k < s.count; k++)
        if (!boolean(s.scalars[k])) return false;
    return true;
  }
  if (kind == BCIR_OB_LEXICOGRAPHIC) return !s.arity || s.scalars;
  if (kind == BCIR_OB_PARETO) {
    if (!s.n_points) return false;
    size_t total = 0;
    for (size_t k = 0; k < s.count; k++)
      if (__builtin_add_overflow(total, s.n_points[k], &total)) return false;
    return !total || !s.arity || s.points;
  }
  return s.pairs != nullptr;
}

}  // namespace

extern "C" bcir_ob_status bcir_ob_verify(int k, int policy, const bcir_ob_samples *samples,
                                         const bcir_host_allocator *allocator, uint32_t *problems) {
  if (!known_kind(k) || !known_policy(policy) || !samples || !problems) return BCIR_OB_ERR_INVALID;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  if (!samples_ok(kind, *samples)) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    const uint32_t p = verify_samples(kind, policy == BCIR_OB_CHECKED, *samples, mem);
    *problems = p;
    return BCIR_OB_OK;
  });
}

extern "C" bcir_ob_status bcir_ob_admit(int k, int policy, const bcir_host_allocator *allocator, uint32_t *problems) {
  if (!known_kind(k) || !known_policy(policy) || !problems) return BCIR_OB_ERR_INVALID;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  return guarded(allocator, [&](Mem *mem) {
    // `_samples`'s shapes: the edge values first, then a fixed stream of the library's own
    Stream rng{7};
    const size_t count = 24;
    cvec<bcir_ob_scalar> scalars{carry<bcir_ob_scalar>(mem)};
    cvec<size_t> n_points{carry<size_t>(mem)};
    cvec<int64_t> points{carry<int64_t>(mem)};
    cvec<bcir_ob_pair> pairs{carry<bcir_ob_pair>(mem)};
    bcir_ob_samples s{0, 1, nullptr, nullptr, nullptr, nullptr};
    if (kind == BCIR_OB_BOOLEAN) {
      scalars = {{1, 0}, {0, 0}};
    } else if (scalar_kind(kind)) {
      for (int64_t v : {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{3}, int64_t{5}, int64_t{7}, int64_t{11},
                        int64_t{1000}, int64_t{12345}, INT64_MAX / 2})
        scalars.push_back({v, 0});
      for (size_t k = 0; k < count; k++) scalars.push_back({rng.below(uint64_t{1} << 40), 0});
      if (policy == BCIR_OB_SATURATE) scalars.push_back({INT64_MAX - 1, 0});
    } else if (kind == BCIR_OB_LEXICOGRAPHIC) {
      s.arity = 3;
      for (size_t k = 0; k < 3 * count; k++) scalars.push_back({rng.below(uint64_t{1} << 20), 0});
      for (int unit = -1; unit < 3; unit++)
        for (int k = 0; k < 3; k++) scalars.push_back({k == unit ? 1 : 0, 0});
    } else if (kind == BCIR_OB_PARETO) {
      s.arity = 2;
      for (size_t k = 0; k < count; k++) {  // `frontier(points[i : i + 6])`
        int64_t six[12];
        for (int64_t &x : six) x = rng.below(50);
        const Frontier f = frontier_of(read_points(2, six, 6, mem), mem);
        n_points.push_back(f.size());
        for (const Point &p : f) points.insert(points.end(), p.begin(), p.end());
      }
      n_points.push_back(1);
      points.insert(points.end(), {0, 0});
      n_points.push_back(2);
      points.insert(points.end(), {1, 5, 5, 1});
    } else {  // the specials first: the law loops run over the first six
      pairs = {{{1, 1}, {0, 1}}, {{0, 1}, {5, 1}}, {{1, 1}, {1, 1}}, {{1, 2}, {3, 1}},
               {{2, 1}, {1, 3}}, {{0, 1}, {0, 1}}, {{1, 1}, {7, 1}}};
      for (size_t k = 0; k < count; k++)
        pairs.push_back({{rng.below(17), 1 + rng.below(8)}, {rng.below(uint64_t{1} << 20), 1 + rng.below(8)}});
    }
    s.count = kind == BCIR_OB_PARETO ? n_points.size()
              : kind == BCIR_OB_EXPECTATION ? pairs.size()
                                            : scalars.size() / s.arity;
    s.scalars = scalars.data();
    s.n_points = n_points.data();
    s.points = points.data();
    s.pairs = pairs.data();
    *problems = verify_samples(kind, policy == BCIR_OB_CHECKED, s, mem);
    return BCIR_OB_OK;
  });
}

namespace {

// Each node's edges in the order given: `first[u]` .. `first[u + 1]` index `order`, the edges' indices.
void adjacency(size_t n, const bcir_ob_edge *edges, size_t m, cvec<size_t> &first, cvec<size_t> &order) {
  first.assign(n + 1, 0);
  for (size_t k = 0; k < m; k++) first[edges[k].u + 1]++;
  for (size_t u = 0; u < n; u++) first[u + 1] += first[u];
  cvec<size_t> at(first.begin(), first.end() - 1, first.get_allocator());
  order.assign(m, 0);
  for (size_t k = 0; k < m; k++) order[at[edges[k].u]++] = k;
}

bool edges_ok(size_t n, const bcir_ob_edge *edges, size_t m, size_t source) {
  if (source >= n || (m && !edges)) return false;
  for (size_t k = 0; k < m; k++)
    if (edges[k].u >= n || edges[k].v >= n) return false;
  return true;
}

// `dag_best_path`'s relaxation. `none` is the probe with no edge (the entry's own `one`, whose identities it gives).
template <class Ops, class Weight>
void relax(const Ops &ops, size_t n, const bcir_ob_edge *edges, size_t m, size_t source, const Weight &weight_of,
           const typename Ops::Value &none, cvec<typename Ops::Value> &best, cvec<int64_t> &pred, Mem *mem) {
  using V = typename Ops::Value;
  cvec<size_t> first{carry<size_t>(mem)}, order{carry<size_t>(mem)};
  adjacency(n, edges, m, first, order);
  // `identity_for(entry, probe)`: the probe is the first weight in adjacency order
  const std::pair<V, V> ids = ops.identities(m ? weight_of(order[0]) : none);
  best.assign(n, ids.second);
  pred.assign(n, -1);
  best[source] = ids.first;
  for (size_t u = source; u < n; u++) {
    if (best[u] == ids.second) continue;
    for (size_t e = first[u]; e < first[u + 1]; e++) {
      const size_t k = order[e], v = edges[k].v;
      V candidate = ops.combine(best[u], weight_of(k));
      if (ops.better(candidate, best[v])) {
        best[v] = std::move(candidate);
        pred[v] = static_cast<int64_t>(u);
      }
    }
  }
}

}  // namespace

extern "C" bcir_ob_status bcir_ob_dag_best_path(int k, int policy, size_t arity, size_t n, const bcir_ob_edge *edges,
                                                const bcir_ob_scalar *weights, size_t n_edges, size_t source,
                                                const bcir_host_allocator *allocator, bcir_ob_scalar *best,
                                                int64_t *pred) {
  if (!known_kind(k) || !known_policy(policy) || !edges_ok(n, edges, n_edges, source) || !pred)
    return BCIR_OB_ERR_INVALID;
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(k);
  if (!scalar_kind(kind) && kind != BCIR_OB_LEXICOGRAPHIC) return BCIR_OB_ERR_INVALID;  // a select over scalars
  if (scalar_kind(kind) ? arity != 1 : false) return BCIR_OB_ERR_INVALID;
  const size_t width = n_edges ? arity : (scalar_kind(kind) ? 1 : 0);
  if ((n_edges && arity && !weights) || (width && !best)) return BCIR_OB_ERR_INVALID;
  if (kind == BCIR_OB_BOOLEAN)
    for (size_t k = 0; k < n_edges; k++)
      if (!boolean(weights[k])) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    const bool checked = policy == BCIR_OB_CHECKED;
    cvec<int64_t> p{carry<int64_t>(mem)};
    if (scalar_kind(kind)) {
      cvec<bcir_ob_scalar> b{carry<bcir_ob_scalar>(mem)};
      relax(ScalarOps{kind, checked}, n, edges, n_edges, source, [&](size_t k) { return weights[k]; },
            bcir_ob_scalar{0, 0}, b, p, mem);
      std::copy(b.begin(), b.end(), best);
    } else {
      cvec<Tuple> b{carry<Tuple>(mem)};
      const auto weight = [&](size_t k) {
        return Tuple(weights + k * arity, weights + (k + 1) * arity, carry<bcir_ob_scalar>(mem));
      };
      relax(TupleOps{mem, checked}, n, edges, n_edges, source, weight, Tuple{carry<bcir_ob_scalar>(mem)}, b, p, mem);
      for (size_t v = 0; v < n; v++) std::copy(b[v].begin(), b[v].end(), best + v * width);
    }
    std::copy(p.begin(), p.end(), pred);
    return BCIR_OB_OK;
  });
}

extern "C" bcir_ob_status bcir_ob_dag_path_sum(size_t n, const bcir_ob_edge *edges, const bcir_ob_pair *weights,
                                               size_t n_edges, size_t source, const bcir_host_allocator *allocator,
                                               bcir_ob_pair *value) {
  if (!edges_ok(n, edges, n_edges, source) || (n_edges && !weights) || !value) return BCIR_OB_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    cvec<Pair> w{carry<Pair>(mem)};
    for (size_t k = 0; k < n_edges; k++) {
      Pair x;
      if (!read_pair(weights[k], x)) return BCIR_OB_ERR_INVALID;
      w.push_back(x);
    }
    cvec<size_t> first{carry<size_t>(mem)}, order{carry<size_t>(mem)};
    adjacency(n, edges, n_edges, first, order);
    const PairOps ops{true};
    const Pair one{{1, 1}, {0, 1}}, zero{{0, 1}, {0, 1}};
    cvec<Pair> val(n, zero, carry<Pair>(mem));
    val[source] = one;
    for (size_t u = source; u < n; u++) {
      if (val[u] == zero) continue;
      for (size_t e = first[u]; e < first[u + 1]; e++) {
        const size_t k = order[e], v = edges[k].v;
        if (v <= u) return BCIR_OB_ERR_ORDER;  // "dag_path_sum needs edges to higher node ids"
        val[v] = ops.select(val[v], ops.combine(val[u], w[k]));
      }
    }
    for (size_t v = 0; v < n; v++) value[v] = write_pair(val[v]);
    return BCIR_OB_OK;
  });
}
