//===- bcir_io_bounds.cpp - the pebble I/O bound and the roofline (the C++ twin of bcir/kbcir/io_bounds.py) ---===//
//
// PORT-6 (bcir_io_bounds.h). `pebble_bound`, `optimal_io` and `roofline_bound` step for step. The order is first read
// into dense indices -- each resource's by its rank among the sized ones, each step's reads and writes once each --
// and checked as the oracle's `_check` checks it, in its order, at the capacity asked. The bound's capacity excess is
// the oracle's sweep over `read_later` kept as a difference array: a resource is live from each access up to the one
// before an access that reads it. The optimum is the oracle's dynamic program over (resident, dirty) with a resource
// in three states, so its table is 3^n entries. The containers draw from one arena over the caller's allocator
// (bcir_solver.hpp), and the C entry points catch what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_io_bounds.h"
#include "bcir_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

constexpr int64_t kSizes = int64_t{1} << 61;  // the sizes' sum stays below it, so a bound's three parts fit
constexpr int64_t kPart = int64_t{1} << 62;   // a rational's parts stay below it in magnitude

// The order read into dense indices: `rid` the sized resources in ascending order and `size` by index; each step's
// distinct reads and writes in `idx` (reads from `off[2i]`, writes from `off[2i + 1]`, to the next offset); the steps'
// working sets; the first step naming a resource with no size; and the live-out set, by index.
struct Order {
  explicit Order(std::pmr::memory_resource *m)
      : rid(m), size(m), off(m), idx(m), work(m), live(m) {}
  pvec<int64_t> rid, size;
  pvec<size_t> off, idx;
  pvec<int64_t> work;
  pvec<size_t> live;
  size_t steps = 0;
  bool sizes_ok = true, live_ok = true, range_ok = true;
  size_t unknown_at = SIZE_MAX;  // the first step naming a resource with no size
  size_t reads(size_t i) const { return off[2 * i]; }
  size_t writes(size_t i) const { return off[2 * i + 1]; }
  size_t end(size_t i) const { return off[2 * i + 2]; }
};

bool well_formed(const bcir_io_order *o) {
  if (!o) return false;
  if ((o->n_steps && !o->steps) || (o->n_sizes && !o->sizes) || (o->n_live_out && !o->live_out)) return false;
  for (size_t i = 0; i < o->n_steps; i++)
    if ((o->steps[i].n_reads && !o->steps[i].reads) || (o->steps[i].n_writes && !o->steps[i].writes)) return false;
  return true;
}

// The rank of `r` among the sized resources, or SIZE_MAX.
size_t rank_of(const Order &d, int64_t r) {
  auto it = std::lower_bound(d.rid.begin(), d.rid.end(), r);
  return it != d.rid.end() && *it == r ? static_cast<size_t>(it - d.rid.begin()) : SIZE_MAX;
}

void read_order(const bcir_io_order &o, Order &d) {
  pvec<size_t> by(o.n_sizes, d.rid.get_allocator());
  for (size_t i = 0; i < o.n_sizes; i++) by[i] = i;
  std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return o.sizes[a].rid < o.sizes[b].rid; });
  int64_t total = 0;
  for (size_t k = 0; k < by.size(); k++) {
    const bcir_io_size &s = o.sizes[by[k]];
    if (s.size < 1 || (k && o.sizes[by[k - 1]].rid == s.rid)) d.sizes_ok = false;
    else if (d.range_ok && (s.size >= kSizes || (total += s.size) >= kSizes)) d.range_ok = false;  // never wraps
    d.rid.push_back(s.rid);
    d.size.push_back(s.size);
  }
  d.steps = o.n_steps;
  // mark[r]: the last list (a step's reads, 2i, or its writes, 2i + 1) that took r; seen[r]: the last step whose working
  // set counted r
  pvec<size_t> mark(d.rid.size(), SIZE_MAX, d.rid.get_allocator()), seen(d.rid.size(), SIZE_MAX, d.rid.get_allocator());
  const bool sums = d.sizes_ok && d.range_ok;  // every working set then sums below 2^61
  d.work.assign(o.n_steps, 0);
  for (size_t i = 0; i < o.n_steps; i++) {
    const bcir_io_step &s = o.steps[i];
    for (int part = 0; part < 2; part++) {
      d.off.push_back(d.idx.size());
      const int64_t *rs = part ? s.writes : s.reads;
      size_t n = part ? s.n_writes : s.n_reads;
      size_t from = d.idx.size();
      for (size_t k = 0; k < n; k++) {
        size_t r = rank_of(d, rs[k]);
        if (r == SIZE_MAX) {
          if (d.unknown_at == SIZE_MAX) d.unknown_at = i;
          continue;
        }
        if (mark[r] == 2 * i + static_cast<size_t>(part)) continue;
        mark[r] = 2 * i + static_cast<size_t>(part);
        d.idx.push_back(r);
      }
      std::sort(d.idx.begin() + static_cast<std::ptrdiff_t>(from), d.idx.end());
    }
    // the working set: the step's reads and writes, each once
    int64_t w = 0;
    for (size_t k = d.reads(i); sums && k < d.idx.size(); k++)
      if (seen[d.idx[k]] != i) seen[d.idx[k]] = i, w += d.size[d.idx[k]];
    d.work[i] = w;
  }
  d.off.push_back(d.idx.size());
  for (size_t k = 0; k < o.n_live_out; k++) {
    size_t r = rank_of(d, o.live_out[k]);
    if (r == SIZE_MAX) { d.live_ok = false; continue; }
    if (std::find(d.live.begin(), d.live.end(), r) == d.live.end()) d.live.push_back(r);
  }
  std::sort(d.live.begin(), d.live.end());
}

// The oracle's `_check` at `capacity`, in its order: the capacity, the sizes, each step's resources and then its
// working set, the live-out set.
bcir_io_status check(const Order &d, int64_t capacity) {
  if (capacity < 0 || !d.sizes_ok) return BCIR_IO_ERR_INVALID;
  if (!d.range_ok) return BCIR_IO_ERR_RANGE;
  for (size_t i = 0; i < d.steps; i++) {
    if (i == d.unknown_at) return BCIR_IO_ERR_INVALID;
    if (d.work[i] > capacity) return BCIR_IO_ERR_CANNOT_RUN;
  }
  return d.live_ok ? BCIR_IO_OK : BCIR_IO_ERR_INVALID;
}

bcir_io_bound pebble(const Order &d, int64_t capacity, std::pmr::memory_resource *mem) {
  bcir_io_bound b{0, 0, 0, -1, 0};
  const size_t n = d.rid.size();
  pvec<char> seen(n, 0, mem), written(n, 0, mem);
  pvec<size_t> last(n, SIZE_MAX, mem);
  pvec<int64_t> delta(d.steps + 1, 0, mem);  // live bytes after step i: delta's prefix sum through i
  for (size_t i = 0; i < d.steps; i++) {
    // a first access that reads the value slow memory holds is a compulsory load
    for (size_t k = d.reads(i); k < d.writes(i); k++)
      if (!seen[d.idx[k]]) b.compulsory_loads += d.size[d.idx[k]];
    for (size_t k = d.writes(i); k < d.end(i); k++) written[d.idx[k]] = 1;
    // a resource read here was live, materialized and next read, after each step since its last access
    for (size_t k = d.reads(i); k < d.end(i); k++) {
      size_t r = d.idx[k];
      bool read = k < d.writes(i);
      if (read && last[r] != SIZE_MAX && last[r] != i) {
        delta[last[r]] += d.size[r];
        delta[i] -= d.size[r];
      }
      seen[r] = 1;
      if (last[r] != i) last[r] = i;
    }
  }
  for (size_t r : d.live)
    if (written[r]) b.compulsory_stores += d.size[r];
  int64_t live = 0;
  for (size_t i = 0; i < d.steps; i++) {
    live += delta[i];
    if (live - capacity > b.capacity_excess) b.capacity_excess = live - capacity, b.at_step = static_cast<int64_t>(i);
  }
  b.total = b.compulsory_loads + b.compulsory_stores + b.capacity_excess;
  return b;
}

// `optimal_io`'s dynamic program over the resources the order touches or leaves live, each a bit.
bcir_io_status optimal(const Order &d, int64_t capacity, std::pmr::memory_resource *mem, int64_t &q) {
  // bit[r]: the resource's bit, in ascending order of the resources the order touches or leaves live
  pvec<size_t> bit(d.rid.size(), SIZE_MAX, mem);
  pvec<int64_t> bsize(mem);
  for (size_t r : d.live) bit[r] = 0;
  for (size_t r : d.idx) bit[r] = 0;
  for (size_t r = 0; r < bit.size(); r++)
    if (bit[r] == 0) bit[r] = bsize.size(), bsize.push_back(d.size[r]);
  const size_t m = bsize.size();
  if (m > BCIR_IO_OPTIMAL_LIMIT) return BCIR_IO_ERR_LIMIT;
  const uint32_t full = (uint32_t{1} << m) - 1;
  pvec<int64_t> weight(size_t{1} << m, 0, mem);  // the bytes of a set
  pvec<uint32_t> base3(size_t{1} << m, 0, mem);  // a set's resources' digits, each 1, in base 3
  for (uint32_t s = 1; s <= full; s++) {
    uint32_t low = s & (0u - s), k = 0;
    while (!(low >> k & 1)) k++;
    weight[s] = weight[s & (s - 1)] + bsize[k];
    uint32_t p = 1;
    for (uint32_t j = 0; j < k; j++) p *= 3;
    base3[s] = base3[s & (s - 1)] + p;
  }
  auto mask = [&](size_t from, size_t to) {
    uint32_t s = 0;
    for (size_t k = from; k < to; k++) s |= uint32_t{1} << bit[d.idx[k]];
    return s;
  };
  // needed[i]: the values still needed before step i -- next read, or live-out and never overwritten
  pvec<uint32_t> needed(d.steps + 1, 0, mem);
  for (size_t r : d.live) needed[d.steps] |= uint32_t{1} << bit[r];
  for (size_t i = d.steps; i-- > 0;)
    needed[i] = (needed[i + 1] & ~mask(d.writes(i), d.end(i))) | mask(d.reads(i), d.writes(i));
  // a state is (resident, dirty), dirty within resident: its index base3[resident] + base3[dirty]
  size_t states = 1;
  for (size_t j = 0; j < m; j++) states *= 3;
  constexpr int64_t kNone = -1;
  pvec<int64_t> cost(states, kNone, mem), next(states, kNone, mem);
  pvec<uint64_t> frontier(mem), grown(mem);  // the live states, resident << 32 | dirty
  cost[0] = 0;
  frontier.push_back(0);
  for (size_t i = 0; i < d.steps; i++) {
    const uint32_t reads = mask(d.reads(i), d.writes(i)), writes = mask(d.writes(i), d.end(i));
    const uint32_t need = reads | writes, later = needed[i];
    for (uint64_t st : frontier) {
      const uint32_t resident = static_cast<uint32_t>(st >> 32), dirty = static_cast<uint32_t>(st);
      const int64_t c0 = cost[base3[resident] + base3[dirty]];
      const uint32_t keepable = resident & ~need;
      for (uint32_t kept = keepable;; kept = (kept - 1) & keepable) {
        const uint32_t now = need | kept;
        if (weight[now] <= capacity) {
          // a dirty value still needed is stored when it is evicted; what is read and not resident is loaded
          int64_t c = 0;
          if (!__builtin_add_overflow(c0, weight[resident & ~now & dirty & later], &c) &&
              !__builtin_add_overflow(c, weight[reads & ~resident], &c)) {
            const uint32_t nd = (dirty & now) | writes;
            const size_t at = base3[now] + base3[nd];
            if (next[at] == kNone) grown.push_back(uint64_t{now} << 32 | nd);
            if (next[at] == kNone || c < next[at]) next[at] = c;
          }
          // a cost past 2^63 is dropped: costs only grow along a path, so an optimum that fits never passes one
        }
        if (!kept) break;
      }
    }
    for (uint64_t st : frontier) cost[base3[st >> 32] + base3[static_cast<uint32_t>(st)]] = kNone;
    std::swap(cost, next);
    std::swap(frontier, grown);
    grown.clear();
  }
  bool any = false;
  int64_t best = 0;
  for (uint64_t st : frontier) {
    int64_t c = 0;
    if (__builtin_add_overflow(cost[base3[st >> 32] + base3[static_cast<uint32_t>(st)]],
                               weight[static_cast<uint32_t>(st) & needed[d.steps]], &c))
      continue;
    if (!any || c < best) best = c, any = true;
  }
  if (!any) return BCIR_IO_ERR_RANGE;
  q = best;
  return BCIR_IO_OK;
}

// --- exact rationals: parts below 2^62 in, reduced parts within 64 bits out ----------------------------------------

uint64_t mag(int64_t v) { return v < 0 ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v); }

uint64_t gcd(uint64_t a, uint64_t b) {
  while (b) { uint64_t t = a % b; a = b; b = t; }
  return a;
}

bool part_ok(int64_t v) { return v > -kPart && v < kPart; }

// x / y, y nonzero, reduced with a positive denominator.
bool ratio(int64_t x, int64_t y, bcir_io_ratio &out) {
  uint64_t g = gcd(mag(x), mag(y));
  int64_t a = x / static_cast<int64_t>(g), b = y / static_cast<int64_t>(g);
  if (b < 0) a = -a, b = -b;  // parts below 2^62: negation is in range
  out = {a, b};
  return true;
}

// (p / q) / (r / s) for reduced p/q and r/s with r nonzero: (p s) / (q r), the cross factors cancelled first.
bool divide(bcir_io_ratio pq, bcir_io_ratio rs, bcir_io_ratio &out) {
  uint64_t g1 = gcd(mag(pq.num), mag(rs.num)), g2 = gcd(static_cast<uint64_t>(pq.den), static_cast<uint64_t>(rs.den));
  if (!g1) g1 = 1;
  int64_t p = pq.num / static_cast<int64_t>(g1), r = rs.num / static_cast<int64_t>(g1);
  int64_t q = pq.den / static_cast<int64_t>(g2), s = rs.den / static_cast<int64_t>(g2);
  int64_t num = 0, den = 0;
  if (__builtin_mul_overflow(p, s, &num) || __builtin_mul_overflow(q, r, &den)) return false;
  if (den < 0) {
    if (num == std::numeric_limits<int64_t>::min() || den == std::numeric_limits<int64_t>::min()) return false;
    num = -num, den = -den;
  }
  out = {num, den};
  return true;
}

// The 128-bit product of two magnitudes, as (high, low).
void mul128(uint64_t a, uint64_t b, uint64_t &hi, uint64_t &lo) {
  const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
  const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
  hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
  lo = (mid << 32) | (p00 & 0xffffffffu);
}

// Whether x < y, each with a positive denominator: x.num * y.den < y.num * x.den, exactly.
bool less(bcir_io_ratio x, bcir_io_ratio y) {
  const int sx = (x.num > 0) - (x.num < 0), sy = (y.num > 0) - (y.num < 0);
  if (sx != sy) return sx < sy;
  if (sx == 0) return false;
  uint64_t xh, xl, yh, yl;
  mul128(mag(x.num), static_cast<uint64_t>(y.den), xh, xl);
  mul128(mag(y.num), static_cast<uint64_t>(x.den), yh, yl);
  const bool below = xh < yh || (xh == yh && xl < yl);
  const bool equal = xh == yh && xl == yl;
  return sx > 0 ? below : (!below && !equal);
}

bool input_ratio(bcir_io_ratio v, bcir_io_ratio &out, bcir_io_status &status) {
  if (v.den == 0) { status = BCIR_IO_ERR_INVALID; return false; }
  if (!part_ok(v.num) || !part_ok(v.den)) { status = BCIR_IO_ERR_RANGE; return false; }
  return ratio(v.num, v.den, out);
}

bcir_io_status roofline(const bcir_io_order *order, int64_t work, bcir_io_ratio peak, const bcir_io_level *levels,
                        size_t n_levels, const bcir_host_allocator *allocator, bcir_io_ratio *bound,
                        bcir_io_ratio *terms) {
  host_resource host(allocator);
  phase_arena arena(&host);  // the roofline's one release point
  bcir_io_status status = BCIR_IO_OK;
  bcir_io_ratio p{}, t{};
  if (!input_ratio(peak, p, status)) return status;
  if (!part_ok(work)) return BCIR_IO_ERR_RANGE;
  if (p.num == 0) return BCIR_IO_ERR_INVALID;  // the oracle divides by the peak
  if (!divide({work, 1}, p, t)) return BCIR_IO_ERR_RANGE;
  pvec<bcir_io_ratio> out(&arena);
  out.reserve(n_levels + 1);
  out.push_back(t);
  if (n_levels) {
    Order d(&arena);
    read_order(*order, d);
    int64_t above = 0;
    for (size_t k = 0; k < n_levels; k++) {
      if (__builtin_add_overflow(above, levels[k].capacity, &above)) return BCIR_IO_ERR_RANGE;
      if ((status = check(d, above)) != BCIR_IO_OK) return status;
      const int64_t traffic = pebble(d, above, &arena).total;
      bcir_io_ratio bw{};
      if (!input_ratio(levels[k].bandwidth, bw, status)) return status;
      if (bw.num == 0) return BCIR_IO_ERR_INVALID;  // the oracle divides by the bandwidth
      if (!part_ok(traffic) || !divide({traffic, 1}, bw, t)) return BCIR_IO_ERR_RANGE;
      out.push_back(t);
    }
  }
  bcir_io_ratio best = out[0];
  for (size_t k = 1; k < out.size(); k++)
    if (less(best, out[k])) best = out[k];
  std::copy(out.begin(), out.end(), terms);
  *bound = best;
  return BCIR_IO_OK;
}

}  // namespace

extern "C" bcir_io_status bcir_io_pebble_bound(const bcir_io_order *order, int64_t capacity,
                                               const bcir_host_allocator *allocator, bcir_io_bound *bound) {
  if (!bound || !well_formed(order)) return BCIR_IO_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_IO_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the bound's one release point
    Order d(&arena);
    read_order(*order, d);
    if (bcir_io_status s = check(d, capacity); s != BCIR_IO_OK) return s;
    *bound = pebble(d, capacity, &arena);
    return BCIR_IO_OK;
  } catch (const std::bad_alloc &) {
    return BCIR_IO_ERR_NOMEM;
  }
}

extern "C" bcir_io_status bcir_io_optimal(const bcir_io_order *order, int64_t capacity,
                                          const bcir_host_allocator *allocator, int64_t *q) {
  if (!q || !well_formed(order)) return BCIR_IO_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_IO_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the optimum's one release point
    Order d(&arena);
    read_order(*order, d);
    if (bcir_io_status s = check(d, capacity); s != BCIR_IO_OK) return s;
    int64_t best = 0;
    if (bcir_io_status s = optimal(d, capacity, &arena, best); s != BCIR_IO_OK) return s;
    *q = best;
    return BCIR_IO_OK;
  } catch (const std::bad_alloc &) {
    return BCIR_IO_ERR_NOMEM;
  }
}

extern "C" bcir_io_status bcir_io_roofline(const bcir_io_order *order, int64_t work, bcir_io_ratio peak,
                                           const bcir_io_level *levels, size_t n_levels,
                                           const bcir_host_allocator *allocator, bcir_io_ratio *bound,
                                           bcir_io_ratio *terms) {
  if (!bound || !terms || (n_levels && (!levels || !well_formed(order)))) return BCIR_IO_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_IO_ERR_INVALID;
  try {
    return roofline(order, work, peak, levels, n_levels, allocator, bound, terms);
  } catch (const std::bad_alloc &) {
    return BCIR_IO_ERR_NOMEM;
  }
}
