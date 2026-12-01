//===- bcir_objectives.hpp - the objective registry's values and laws (internal) ---===//
//
// The value types the objectives of `bcir_objectives.h` range over and `verify_objective`'s two law sets as templates
// over an entry's operations, so `test_objectives.cpp` can hold the law checker to entries that break a law -- which
// the library itself never ships. Internal: nothing here crosses the C ABI.
//
// An entry's operations (`Ops`): `Value`; `combine(a, b)` and `select(a, b)`, which throw `Fail` where the oracle's
// raise `ObjectiveError` (`overflow` set where its message says "overflows"); `better(a, b)` (a `select` entry's only);
// `member(v)`, the carrier; `identities(first)`, `identity_for(entry, first)` as (one, zero); and the flags `checked`
// (the policy), `distributive`, `commutative_combine` and `ordered` (a `better` is given).
//===----------------------------------------------------------------------===//
#ifndef BCIR_OBJECTIVES_HPP
#define BCIR_OBJECTIVES_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "bcir_objectives.h"

// Value equality of a C scalar, where `std::vector`'s `==` finds it (the struct's own, global, namespace).
inline bool operator==(const bcir_ob_scalar &a, const bcir_ob_scalar &b) {
  return a.infinite == b.infinite && (a.infinite != 0 || a.value == b.value);
}

namespace bcir::objectives {

struct Fail {
  bcir_ob_status status;
  bool overflow() const { return status == BCIR_OB_ERR_OVERFLOW; }
};

// An allocator a copy keeps: every value of a call lives on that call's arena, its copies included (a pmr container's
// copy would take the default resource instead).
template <class T> struct carry {
  using value_type = T;
  using propagate_on_container_copy_assignment = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;
  std::pmr::memory_resource *r;
  explicit carry(std::pmr::memory_resource *m) noexcept : r(m) {}
  template <class U> carry(const carry<U> &o) noexcept : r(o.r) {}
  T *allocate(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_alloc();
    return static_cast<T *>(r->allocate(n * sizeof(T), alignof(T)));
  }
  void deallocate(T *p, std::size_t n) noexcept { r->deallocate(p, n * sizeof(T), alignof(T)); }
  carry select_on_container_copy_construction() const { return *this; }
  template <class U> bool operator==(const carry<U> &o) const noexcept { return r == o.r; }
};
template <class T> using cvec = std::vector<T, carry<T>>;

// --- scalars: an i64 or an infinity ---------------------------------------------------------------------------------

inline bool same(const bcir_ob_scalar &a, const bcir_ob_scalar &b) {
  return a.infinite == b.infinite && (a.infinite != 0 || a.value == b.value);
}
// Python's order over ints and the two float infinities.
inline int compare(const bcir_ob_scalar &a, const bcir_ob_scalar &b) {
  if (a.infinite != b.infinite) return a.infinite < b.infinite ? -1 : 1;
  if (a.infinite != 0 || a.value == b.value) return 0;
  return a.value < b.value ? -1 : 1;
}

// `_clamp(a + b, policy)`: the identities' infinities pass, their sum with each other is no integer.
inline bcir_ob_scalar add(const bcir_ob_scalar &a, const bcir_ob_scalar &b, bool checked) {
  if (a.infinite || b.infinite) {
    if (a.infinite && b.infinite && a.infinite != b.infinite) throw Fail{BCIR_OB_ERR_INVALID};  // inf - inf
    return {0, a.infinite ? a.infinite : b.infinite};
  }
  int64_t s = 0;
  if (!__builtin_add_overflow(a.value, b.value, &s)) return {s, 0};
  if (checked) throw Fail{BCIR_OB_ERR_OVERFLOW};
  return {a.value > 0 ? INT64_MAX : INT64_MIN, 0};
}

// --- tuples ---------------------------------------------------------------------------------------------------------

using Tuple = cvec<bcir_ob_scalar>;

// Python's tuple order: the first component that differs decides, a proper prefix is smaller.
inline int compare(const Tuple &a, const Tuple &b) {
  const std::size_t n = a.size() < b.size() ? a.size() : b.size();
  for (std::size_t k = 0; k < n; k++)
    if (int c = compare(a[k], b[k])) return c;
  return a.size() == b.size() ? 0 : a.size() < b.size() ? -1 : 1;
}

// --- frontiers: sets of integer points, kept sorted and distinct ----------------------------------------------------

using Point = cvec<int64_t>;
using Frontier = cvec<Point>;

inline bool point_less(const Point &a, const Point &b) {
  const std::size_t n = a.size() < b.size() ? a.size() : b.size();
  for (std::size_t k = 0; k < n; k++)
    if (a[k] != b[k]) return a[k] < b[k];
  return a.size() < b.size();
}

// `dominates`: over the components both have, no worse in every one and strictly better in one.
inline bool dominates(const Point &a, const Point &b) {
  const std::size_t n = a.size() < b.size() ? a.size() : b.size();
  bool strict = false;
  for (std::size_t k = 0; k < n; k++) {
    if (a[k] > b[k]) return false;
    strict = strict || a[k] < b[k];
  }
  return strict;
}

// --- the law sets ---------------------------------------------------------------------------------------------------

// `verify_objective` for a `select` entry: the failures as bits, in the oracle's evaluation order (a raise the oracle
// lets escape is thrown on).
template <class Ops> uint32_t verify_select(const Ops &ops, const cvec<typename Ops::Value> &xs) {
  using V = typename Ops::Value;
  if (xs.empty()) return BCIR_OB_LAW_NO_SAMPLES;
  if (!ops.ordered) return BCIR_OB_LAW_ORDER_NEEDED;
  uint32_t problems = 0;
  const std::pair<V, V> ids = ops.identities(xs[0]);
  const V &one = ids.first, &zero = ids.second;
  const std::size_t n8 = xs.size() < 8 ? xs.size() : 8, n6 = xs.size() < 6 ? xs.size() : 6,
                    n10 = xs.size() < 10 ? xs.size() : 10;
  // closure under the overflow policy
  for (const V &a : xs)
    for (std::size_t j = 0; j < n8; j++) {
      const V &b = xs[j];
      try {
        const V c = ops.combine(a, b);
        const V s = ops.select(a, b);
        if (!ops.member(c) || !ops.member(s)) problems |= BCIR_OB_LAW_CLOSURE;
      } catch (const Fail &f) {
        if (!(ops.checked && f.overflow())) problems |= BCIR_OB_LAW_RAISED;
      }
    }
  // identities
  for (const V &a : xs) {
    if (!(ops.combine(a, one) == a) || !(ops.combine(one, a) == a)) problems |= BCIR_OB_LAW_COMBINE_IDENTITY;
    if (!(ops.select(a, zero) == a) || !(ops.select(zero, a) == a)) problems |= BCIR_OB_LAW_SELECT_IDENTITY;
  }
  // associativity of both, commutativity and idempotence of select
  for (std::size_t i = 0; i < n6; i++) {
    const V &a = xs[i];
    for (std::size_t j = 0; j < n6; j++) {
      const V &b = xs[j];
      for (std::size_t k = 0; k < n6; k++) {
        const V &c = xs[k];
        try {  // each side in the oracle's order: a raise ends the triple, and which raise decides the bit
          const V left = ops.combine(ops.combine(a, b), c);
          const V bc = ops.combine(b, c);
          if (!(left == ops.combine(a, bc))) problems |= BCIR_OB_LAW_COMBINE_ASSOCIATIVE;
          if (!(ops.select(ops.select(a, b), c) == ops.select(a, ops.select(b, c))))
            problems |= BCIR_OB_LAW_SELECT_ASSOCIATIVE;
          if (ops.distributive) {
            const V left = ops.combine(a, ops.select(b, c));
            const V ab = ops.combine(a, b);
            const V ac = ops.combine(a, c);
            if (!(left == ops.select(ab, ac))) problems |= BCIR_OB_LAW_DISTRIBUTIVE;
          }
        } catch (const Fail &f) {
          if (!(ops.checked && f.overflow())) problems |= BCIR_OB_LAW_EVALUATION;
        }
      }
      if (!(ops.select(a, b) == ops.select(b, a))) problems |= BCIR_OB_LAW_SELECT_COMMUTATIVE;
      if (ops.commutative_combine) {
        try {
          const V ab = ops.combine(a, b);
          if (!(ab == ops.combine(b, a))) problems |= BCIR_OB_LAW_COMBINE_COMMUTATIVE;
        } catch (const Fail &f) {
          if (!(ops.checked && f.overflow())) problems |= BCIR_OB_LAW_EVALUATION;
        }
      }
    }
    if (!(ops.select(a, a) == a)) problems |= BCIR_OB_LAW_SELECT_IDEMPOTENT;
  }
  // comparison semantics: `better` is strict, irreflexive, transitive, and select realizes it
  for (std::size_t i = 0; i < n10; i++) {
    const V &a = xs[i];
    if (ops.better(a, a)) problems |= BCIR_OB_LAW_IRREFLEXIVE;
    for (std::size_t j = 0; j < n10; j++) {
      const V &b = xs[j];
      const bool ab = ops.better(a, b), ba = ops.better(b, a);
      if (ab && ba) problems |= BCIR_OB_LAW_ANTISYMMETRIC;
      const V chosen = ops.select(a, b);
      if (ba && !(chosen == b)) problems |= BCIR_OB_LAW_REALIZE;
      if (ab && !(chosen == a)) problems |= BCIR_OB_LAW_REALIZE;
      if (!ab) continue;
      for (std::size_t k = 0; k < n10; k++)
        if (ops.better(b, xs[k]) && !ops.better(a, xs[k])) problems |= BCIR_OB_LAW_TRANSITIVE;
    }
  }
  return problems;
}

// `_verify_sum`: a `sum` entry's semiring laws, and no order.
template <class Ops> uint32_t verify_sum(const Ops &ops, const cvec<typename Ops::Value> &xs) {
  using V = typename Ops::Value;
  if (xs.empty()) return BCIR_OB_LAW_NO_SAMPLES;
  uint32_t problems = 0;
  if (ops.ordered) problems |= BCIR_OB_LAW_SUM_ORDERED;
  const std::pair<V, V> ids = ops.identities(xs[0]);
  const V &one = ids.first, &zero = ids.second;
  if (!ops.member(one) || !ops.member(zero)) problems |= BCIR_OB_LAW_IDENTITY_OUTSIDE;
  const std::size_t n8 = xs.size() < 8 ? xs.size() : 8, n6 = xs.size() < 6 ? xs.size() : 6;
  for (const V &a : xs) {
    for (std::size_t j = 0; j < n8; j++)
      if (!ops.member(ops.combine(a, xs[j])) || !ops.member(ops.select(a, xs[j]))) problems |= BCIR_OB_LAW_CLOSURE;
    if (!(ops.combine(a, one) == a) || !(ops.combine(one, a) == a)) problems |= BCIR_OB_LAW_COMBINE_IDENTITY;
    if (!(ops.select(a, zero) == a) || !(ops.select(zero, a) == a)) problems |= BCIR_OB_LAW_SELECT_IDENTITY;
    if (!(ops.combine(a, zero) == zero) || !(ops.combine(zero, a) == zero)) problems |= BCIR_OB_LAW_ANNIHILATE;
  }
  for (std::size_t i = 0; i < n6; i++)
    for (std::size_t j = 0; j < n6; j++) {
      const V &a = xs[i], &b = xs[j];
      if (!(ops.select(a, b) == ops.select(b, a))) problems |= BCIR_OB_LAW_SELECT_COMMUTATIVE;
      if (ops.commutative_combine && !(ops.combine(a, b) == ops.combine(b, a)))
        problems |= BCIR_OB_LAW_COMBINE_COMMUTATIVE;
      for (std::size_t k = 0; k < n6; k++) {
        const V &c = xs[k];
        if (!(ops.combine(ops.combine(a, b), c) == ops.combine(a, ops.combine(b, c))))
          problems |= BCIR_OB_LAW_COMBINE_ASSOCIATIVE;
        if (!(ops.select(ops.select(a, b), c) == ops.select(a, ops.select(b, c))))
          problems |= BCIR_OB_LAW_SELECT_ASSOCIATIVE;
        if (ops.distributive && (!(ops.combine(a, ops.select(b, c)) == ops.select(ops.combine(a, b), ops.combine(a, c))) ||
                                 !(ops.combine(ops.select(b, c), a) == ops.select(ops.combine(b, a), ops.combine(c, a)))))
          problems |= BCIR_OB_LAW_DISTRIBUTIVE;
      }
    }
  if (!ops.distributive) problems |= BCIR_OB_LAW_SUM_DISTRIBUTIVE;
  bool idempotent = true;
  for (const V &a : xs) idempotent = idempotent && ops.select(a, a) == a;
  if (idempotent) problems |= BCIR_OB_LAW_SUM_IDEMPOTENT;
  return problems;
}

}  // namespace bcir::objectives

#endif  // BCIR_OBJECTIVES_HPP
