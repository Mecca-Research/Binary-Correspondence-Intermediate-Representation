//===- bcir_static_memory.cpp - static tensor-address layouts and their bound (PORT-6, kbcir.static_memory) ----===//
//
// The layout half of the oracle's `bcir/kbcir/static_memory.py` step for step behind `bcir_static_memory.h`: the
// alignment-aware concurrent-live bound (`layout_lower_bound`), the first-fit layout over a coalescing free list
// (`first_fit_layout`), the portfolio's best fits (`best_fit_layout`, `incumbent_layout`), and the bounded exact
// branch and bound with its resumable state (`exact_layout`). The bound's padded sums run in two words, so a sum the
// oracle's unbounded integers hold is never wrapped; every address is checked against 2^63 - 1 where the oracle checks
// it (`_checked_add`, `_align`), and refused there. Memory comes from one phase arena over the caller's allocator
// (bcir_solver.hpp), and the C entry points catch what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_static_memory.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <new>
#include <tuple>
#include <utility>

#include "bcir_solver.hpp"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

constexpr int64_t kMax = INT64_MAX;

struct Range {};  // an address past 2^63 - 1: the oracle's "exceeds signed 64-bit range", caught at the facade

// `_checked_add`: both non-negative, the sum within 2^63 - 1.
int64_t checked_add(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || a > kMax - b) throw Range{};
  return a + b;
}

// `_align`, for an alignment already known to be a positive power of two.
int64_t align_up(int64_t v, int64_t a) { return checked_add(v, a - 1) & ~(a - 1); }

bool power_of_two(int64_t a) { return a >= 1 && !(a & (a - 1)); }

// A layout takes a negative size to the address arithmetic, which refuses it (RANGE) where the oracle's `_checked_add`
// does; the bound, which computes no address, refuses it here.
bool items_ok(const bcir_sm_item *items, size_t n, bool negative_sizes) {
  if (n && !items) return false;
  for (size_t k = 0; k < n; k++) {
    const bcir_sm_item &x = items[k];
    if ((x.size < 0 && !negative_sizes) || !power_of_two(x.alignment) || x.last_tick <= x.first_tick) return false;
  }
  return true;
}

// A rid given twice, which the oracle's dictionaries cannot hold.
bool rids_unique(const pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
  pvec<int64_t> rids(mem);
  rids.reserve(rows.size());
  for (const bcir_sm_item &x : rows) rids.push_back(x.rid);
  std::sort(rids.begin(), rids.end());
  return std::adjacent_find(rids.begin(), rids.end()) == rids.end();
}

// --- the bound ------------------------------------------------------------------------------------------------------

// A signed sum of at most 2^13 values below 2^64: two words, exact.
struct Wide {
  uint64_t lo = 0;
  int64_t hi = 0;
  void add(uint64_t v) {
    const uint64_t s = lo + v;
    hi += s < lo;
    lo = s;
  }
  void sub(uint64_t v) {
    hi -= lo < v;
    lo -= v;
  }
  // this - t as an int64, or false when it does not fit (t <= this always holds here)
  bool less(uint64_t t, int64_t &out) const {
    Wide w = *this;
    w.sub(t);
    if (w.hi != 0 || w.lo > static_cast<uint64_t>(kMax)) return false;
    out = static_cast<int64_t>(w.lo);
    return true;
  }
};

// ceil(size / a) * a, which fits one word: size < 2^63 and a <= 2^62.
uint64_t rounded(int64_t size, int64_t a) {
  const uint64_t s = static_cast<uint64_t>(size), u = static_cast<uint64_t>(a);
  return (s / u + (s % u != 0)) * u;
}

// `layout_lower_bound`: the events (tick, take, index), releases before takes at a tick; per alignment A the padded sum
// and the multiset of slacks of the live items aligned to at least A, each rounded up to A; once a tick's events are
// all in and one of them was a take, every live alignment's padded sum less its largest slack. The bound is the
// largest of these, a function of the items alone. The oracle's one-alignment path is this sweep with the events
// packed into integers.
int64_t lower_bound(const pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
  if (rows.empty()) return 0;
  pvec<int64_t> aligns(mem);
  for (const bcir_sm_item &x : rows) aligns.push_back(x.alignment);
  std::sort(aligns.begin(), aligns.end());
  aligns.erase(std::unique(aligns.begin(), aligns.end()), aligns.end());
  const size_t m = aligns.size();
  pvec<Wide> padded(m, Wide{}, mem);
  pvec<std::pmr::map<int64_t, int64_t>> slacks(m, mem);  // uses-allocator construction: each map on the arena
  std::pmr::map<int64_t, int64_t> live(mem);  // alignment -> live items of it
  pvec<std::tuple<int64_t, int, size_t>> events(mem);
  events.reserve(2 * rows.size());
  for (size_t k = 0; k < rows.size(); k++) {
    events.emplace_back(rows[k].first_tick, 1, k);
    events.emplace_back(rows[k].last_tick, 0, k);
  }
  std::sort(events.begin(), events.end());
  int64_t best = 0;
  for (size_t at = 0; at < events.size();) {
    const int64_t tick = std::get<0>(events[at]);
    bool took = false;
    for (; at < events.size() && std::get<0>(events[at]) == tick; at++) {
      const int take = std::get<1>(events[at]);
      const bcir_sm_item &x = rows[std::get<2>(events[at])];
      took = took || take;
      if (take) live[x.alignment]++;
      else if (--live[x.alignment] == 0) live.erase(x.alignment);
      for (size_t a = 0; a < m && aligns[a] <= x.alignment; a++) {  // the alignments the item sits on
        const uint64_t r = rounded(x.size, aligns[a]);
        const int64_t slack = static_cast<int64_t>(r - static_cast<uint64_t>(x.size));
        if (take) {
          padded[a].add(r);
          slacks[a][slack]++;
        } else {
          padded[a].sub(r);
          if (--slacks[a][slack] == 0) slacks[a].erase(slack);
        }
      }
    }
    if (!took) continue;  // only a take can raise the bound
    for (const auto &[alignment, count] : live) {
      (void)count;
      const size_t a = static_cast<size_t>(std::lower_bound(aligns.begin(), aligns.end(), alignment) - aligns.begin());
      const int64_t top = slacks[a].empty() ? 0 : slacks[a].rbegin()->first;
      int64_t bound = 0;
      if (!padded[a].less(static_cast<uint64_t>(top), bound)) throw Range{};
      best = std::max(best, bound);
    }
  }
  return best;
}

// --- first fit ------------------------------------------------------------------------------------------------------

using Span = std::pair<int64_t, int64_t>;

// `_release_interval`: insert one half-open interval and coalesce.
void release(pvec<Span> &free, int64_t start, int64_t end) {
  if (end <= start) return;
  size_t index = static_cast<size_t>(std::lower_bound(free.begin(), free.end(), Span{start, end}) - free.begin());
  if (index && free[index - 1].second >= start) {
    index--;
    start = std::min(start, free[index].first);
    end = std::max(end, free[index].second);
    free.erase(free.begin() + static_cast<std::ptrdiff_t>(index));
  }
  while (index < free.size() && free[index].first <= end) {
    start = std::min(start, free[index].first);
    end = std::max(end, free[index].second);
    free.erase(free.begin() + static_cast<std::ptrdiff_t>(index));
  }
  free.insert(free.begin() + static_cast<std::ptrdiff_t>(index), Span{start, end});
}

// `_take_first_fit`: the lowest aligned span that fits, its fragments kept; -1 when none does (never: the list is
// unbounded above, so the last span either fits or its address leaves the range).
int64_t take(pvec<Span> &free, int64_t size, int64_t alignment) {
  for (size_t index = 0; index < free.size(); index++) {
    const auto [start, end] = free[index];
    const int64_t offset = align_up(start, alignment), stop = checked_add(offset, size);
    if (stop > end) continue;
    free.erase(free.begin() + static_cast<std::ptrdiff_t>(index));
    size_t at = index;
    if (start < offset) free.insert(free.begin() + static_cast<std::ptrdiff_t>(at++), Span{start, offset});
    if (stop < end) free.insert(free.begin() + static_cast<std::ptrdiff_t>(at), Span{stop, end});
    return offset;
  }
  return -1;
}

struct Layout {
  pvec<bcir_sm_offset> offsets;  // in placement order, sorted by rid on output
  int64_t extent = 0, lower_bound = 0;
  int stop = BCIR_SM_FIRST_FIT;
  uint64_t expansions = 0;
  explicit Layout(std::pmr::memory_resource *mem) : offsets(mem) {}
};

Layout first_fit(const pvec<bcir_sm_item> &items, std::pmr::memory_resource *mem) {
  pvec<bcir_sm_item> rows(items, mem);
  std::sort(rows.begin(), rows.end(), [](const bcir_sm_item &a, const bcir_sm_item &b) {
    return std::tie(a.first_tick, a.rid) < std::tie(b.first_tick, b.rid);
  });
  using Held = std::tuple<int64_t, int64_t, int64_t, int64_t>;  // (last tick, rid, offset, end)
  pvec<Held> active(mem);
  pvec<Span> free(mem);
  free.push_back({0, kMax});
  Layout out(mem);
  out.offsets.reserve(rows.size());
  for (const bcir_sm_item &x : rows) {
    while (!active.empty() && std::get<0>(active.front()) <= x.first_tick) {
      std::pop_heap(active.begin(), active.end(), std::greater<>{});
      const Held h = active.back();
      active.pop_back();
      release(free, std::get<2>(h), std::get<3>(h));
    }
    const int64_t offset = take(free, x.size, x.alignment);
    if (offset < 0) throw Range{};
    out.offsets.push_back({x.rid, offset});
    const int64_t end = checked_add(offset, x.size);
    out.extent = std::max(out.extent, end);
    active.emplace_back(x.last_tick, x.rid, offset, end);
    std::push_heap(active.begin(), active.end(), std::greater<>{});
  }
  out.lower_bound = lower_bound(rows, mem);
  return out;
}

// --- best fit and the incumbent -------------------------------------------------------------------------------------

bool conflicts(const bcir_sm_item &a, const bcir_sm_item &b) {
  return a.first_tick < b.last_tick && b.first_tick < a.last_tick;
}

// The portfolio's orders: (first tick, -last tick, rid), (first tick, -size, rid), (-size, first tick, rid).
bool before(int order, const bcir_sm_item &a, const bcir_sm_item &b) {
  if (order == 0) return std::make_tuple(a.first_tick, -a.last_tick, a.rid) < std::make_tuple(b.first_tick, -b.last_tick, b.rid);
  if (order == 1) return std::make_tuple(a.first_tick, -a.size, a.rid) < std::make_tuple(b.first_tick, -b.size, b.rid);
  return std::make_tuple(-a.size, a.first_tick, a.rid) < std::make_tuple(-b.size, b.first_tick, b.rid);
}

Layout best_fit(const pvec<bcir_sm_item> &items, int order, std::pmr::memory_resource *mem) {
  pvec<bcir_sm_item> rows(items, mem);
  std::sort(rows.begin(), rows.end(), [order](const bcir_sm_item &a, const bcir_sm_item &b) { return before(order, a, b); });
  pvec<std::pair<bcir_sm_item, int64_t>> placed(mem);
  placed.reserve(rows.size());
  pvec<Span> busy(mem);
  Layout out(mem);
  out.offsets.reserve(rows.size());
  for (const bcir_sm_item &x : rows) {
    busy.clear();
    for (const auto &[p, o] : placed)
      if (conflicts(x, p)) busy.push_back({o, o + p.size});
    std::sort(busy.begin(), busy.end());
    int64_t best_offset = -1, best_room = -1, cursor = 0;
    for (const auto &[start, end] : busy) {
      const int64_t aligned = align_up(cursor, x.alignment), room = start - aligned;
      if (room >= x.size && (best_room < 0 || room < best_room)) best_offset = aligned, best_room = room;
      cursor = std::max(cursor, end);
    }
    const int64_t offset = best_offset >= 0 ? best_offset : align_up(cursor, x.alignment);
    placed.push_back({x, offset});
    out.offsets.push_back({x.rid, offset});
    out.extent = std::max(out.extent, checked_add(offset, x.size));
  }
  out.lower_bound = lower_bound(rows, mem);
  return out;
}

Layout incumbent(const pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
  Layout best = first_fit(rows, mem);
  for (int order = 0; order < 3; order++) {
    Layout candidate = best_fit(rows, order, mem);
    if (candidate.extent < best.extent) best = std::move(candidate);
  }
  return best;
}

// --- the exact search -----------------------------------------------------------------------------------------------

// `_conflict_lists`: for each item in search order, the earlier items still live at its first tick, ascending.
pvec<pvec<size_t>> conflict_lists(const pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
  pvec<pvec<size_t>> out(rows.size(), pvec<size_t>(mem), mem);
  using Live = std::pair<int64_t, size_t>;  // (last tick, index)
  pvec<Live> active(mem);
  for (size_t index = 0; index < rows.size(); index++) {
    while (!active.empty() && active.front().first <= rows[index].first_tick) {
      std::pop_heap(active.begin(), active.end(), std::greater<>{});
      active.pop_back();
    }
    pvec<size_t> &c = out[index];
    c.reserve(active.size());
    for (const Live &l : active) c.push_back(l.second);
    std::sort(c.begin(), c.end());
    active.emplace_back(rows[index].last_tick, index);
    std::push_heap(active.begin(), active.end(), std::greater<>{});
  }
  return out;
}

struct Search {
  bool closed = false;
  int64_t best_extent = 0, lower_bound = 0;
  uint64_t expansions = 0;
  pvec<bcir_sm_offset> best;  // by rid
  pvec<int64_t> placed;
  pvec<bcir_sm_frame> stack;
  explicit Search(std::pmr::memory_resource *mem) : best(mem), placed(mem), stack(mem) {}
};

bool same_item(const bcir_sm_item &a, const bcir_sm_item &b) {
  return a.rid == b.rid && a.size == b.size && a.alignment == b.alignment && a.first_tick == b.first_tick &&
         a.last_tick == b.last_tick;
}

// A state the search can resume: taken from these items, and shaped as a search of them leaves one.
bool resumable(const bcir_sm_state &s, const pvec<bcir_sm_item> &rows) {
  const size_t n = rows.size();
  if (s.n_items != n || (n && !s.items) || s.n_placed != n || (n && !s.placed) || s.n_best != n || (n && !s.best) ||
      (s.n_frames && !s.frames) || s.n_frames > n + 1 || s.best_extent < 0 || s.lower_bound < 0)
    return false;
  for (size_t k = 0; k < n; k++)
    if (!same_item(s.items[k], rows[k])) return false;
  for (size_t k = 0; k < s.n_frames; k++) {
    const bcir_sm_frame &f = s.frames[k];
    if (f.index < 0 || static_cast<size_t>(f.index) > n || f.offset < 0 || f.extent < 0) return false;
  }
  for (size_t k = 0; k < n; k++)
    if (s.placed[k] < 0) return false;
  return true;
}

void sort_by_rid(pvec<bcir_sm_offset> &v) {
  std::sort(v.begin(), v.end(), [](const bcir_sm_offset &a, const bcir_sm_offset &b) { return a.rid < b.rid; });
}

// `exact_layout` over the rows in search order (never empty: the facade answers an empty bank itself).
void exact(const pvec<bcir_sm_item> &rows, uint64_t budget, const bcir_sm_state *resume, std::pmr::memory_resource *mem,
           Layout &out, Search &st) {
  const size_t n = rows.size();
  const pvec<pvec<size_t>> conflicts = conflict_lists(rows, mem);
  uint64_t spent_before = 0;
  if (!resume) {
    Layout inc = incumbent(rows, mem);
    st.lower_bound = inc.lower_bound;
    st.best_extent = inc.extent;
    st.best.assign(inc.offsets.begin(), inc.offsets.end());
    sort_by_rid(st.best);
    st.placed.assign(n, 0);
    if (inc.extent == inc.lower_bound) {
      st.closed = true;
      out.offsets.assign(st.best.begin(), st.best.end());
      out.extent = inc.extent;
      out.lower_bound = inc.lower_bound;
      out.stop = BCIR_SM_OPTIMAL;
      out.expansions = 0;
      return;
    }
  } else {
    st.lower_bound = resume->lower_bound;
    st.best_extent = resume->best_extent;
    st.best.assign(resume->best, resume->best + n);
    sort_by_rid(st.best);
    st.placed.assign(resume->placed, resume->placed + n);
    st.stack.assign(resume->frames, resume->frames + resume->n_frames);
    st.closed = resume->closed != 0;
    spent_before = resume->expansions;
  }
  auto first_offset = [&](size_t index) {
    // symmetry: an identical item (size, alignment, interval) live with this one is placed no higher
    const bcir_sm_item &x = rows[index];
    int64_t offset = 0;
    for (size_t k : conflicts[index]) {
      const bcir_sm_item &t = rows[k];
      if (t.size == x.size && t.alignment == x.alignment && t.first_tick == x.first_tick && t.last_tick == x.last_tick)
        offset = std::max(offset, st.placed[k]);
    }
    return align_up(offset, x.alignment);
  };
  if (!resume) st.stack.push_back({0, first_offset(0), 0});
  uint64_t expansions = 0;
  bool exhausted = false;
  while (!st.stack.empty() && !st.closed && !exhausted && st.best_extent != st.lower_bound) {
    bcir_sm_frame &frame = st.stack.back();
    const size_t index = static_cast<size_t>(frame.index);
    int64_t offset = frame.offset;
    const int64_t extent = frame.extent;
    if (index == n) {
      st.best_extent = extent;
      st.best.clear();
      for (size_t k = 0; k < n; k++) st.best.push_back({rows[k].rid, st.placed[k]});
      sort_by_rid(st.best);
      st.stack.pop_back();
      continue;
    }
    const bcir_sm_item &x = rows[index];
    const int64_t ceiling = st.best_extent - x.size;  // any higher offset cannot beat the incumbent
    int64_t found = -1;
    while (offset <= ceiling) {
      int64_t blocked = 0;
      for (size_t k : conflicts[index])
        if (st.placed[k] < offset + x.size && offset < st.placed[k] + rows[k].size)
          blocked = std::max(blocked, st.placed[k] + rows[k].size);
      if (blocked) {
        offset = align_up(blocked, x.alignment);
        continue;
      }
      found = offset;
      break;
    }
    if (found < 0) {
      st.stack.pop_back();
      continue;
    }
    if (expansions >= budget) {
      exhausted = true;  // this frame stays open: resumable
      break;
    }
    expansions++;
    st.placed[index] = found;
    int64_t next = 0;
    if (__builtin_add_overflow(found, x.alignment, &next)) throw Range{};
    frame.offset = align_up(next, x.alignment);
    const int64_t below = std::max(extent, found + x.size);
    const int64_t first = index + 1 < n ? first_offset(index + 1) : 0;
    st.stack.push_back({static_cast<int64_t>(index + 1), first, below});
  }
  if (!exhausted) {
    st.closed = true;
    st.stack.clear();
  }
  st.expansions = spent_before + expansions;
  out.offsets.assign(st.best.begin(), st.best.end());
  out.extent = st.best_extent;
  out.lower_bound = st.lower_bound;
  out.stop = exhausted ? BCIR_SM_BUDGET : BCIR_SM_OPTIMAL;
  out.expansions = st.expansions;
}

// --- the facade's plumbing ------------------------------------------------------------------------------------------

bool layout_ok(const bcir_sm_layout *l) { return l && (l->cap_offsets == 0 || l->offsets); }

bcir_sm_status emit(Layout &l, bcir_sm_layout *out) {
  if (l.offsets.size() > out->cap_offsets) {
    out->n_offsets = l.offsets.size();
    return BCIR_SM_ERR_CAPACITY;
  }
  sort_by_rid(l.offsets);
  std::copy(l.offsets.begin(), l.offsets.end(), out->offsets);
  out->n_offsets = l.offsets.size();
  out->extent = l.extent;
  out->lower_bound = l.lower_bound;
  out->stop = l.stop;
  out->expansions = l.expansions;
  return BCIR_SM_OK;
}

template <class Run>
bcir_sm_status run(const bcir_sm_item *items, size_t n, bool layout, const bcir_host_allocator *allocator,
                   Run &&body) {
  if (!items_ok(items, n, layout)) return BCIR_SM_ERR_INVALID;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_SM_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the call's one release point
    pvec<bcir_sm_item> rows(items, items + n, &arena);
    if (!rids_unique(rows, &arena)) return BCIR_SM_ERR_INVALID;
    return body(rows, &arena);
  } catch (const Range &) {
    return BCIR_SM_ERR_RANGE;
  } catch (const std::bad_alloc &) {
    return BCIR_SM_ERR_NOMEM;
  }
}

}  // namespace

extern "C" bcir_sm_status bcir_sm_lower_bound(const bcir_sm_item *items, size_t n, const bcir_host_allocator *allocator,
                                              int64_t *bound) {
  if (!bound) return BCIR_SM_ERR_INVALID;
  return run(items, n, false, allocator, [&](pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
    *bound = lower_bound(rows, mem);
    return BCIR_SM_OK;
  });
}

extern "C" bcir_sm_status bcir_sm_first_fit(const bcir_sm_item *items, size_t n, const bcir_host_allocator *allocator,
                                            bcir_sm_layout *layout) {
  if (!layout_ok(layout)) return BCIR_SM_ERR_INVALID;
  return run(items, n, true, allocator, [&](pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
    Layout l = first_fit(rows, mem);
    return emit(l, layout);
  });
}

extern "C" bcir_sm_status bcir_sm_best_fit(const bcir_sm_item *items, size_t n, int order,
                                           const bcir_host_allocator *allocator, bcir_sm_layout *layout) {
  if (!layout_ok(layout) || order < 0 || order > 2) return BCIR_SM_ERR_INVALID;
  return run(items, n, true, allocator, [&](pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
    Layout l = best_fit(rows, order, mem);
    return emit(l, layout);
  });
}

extern "C" bcir_sm_status bcir_sm_incumbent(const bcir_sm_item *items, size_t n, const bcir_host_allocator *allocator,
                                            bcir_sm_layout *layout) {
  if (!layout_ok(layout)) return BCIR_SM_ERR_INVALID;
  return run(items, n, true, allocator, [&](pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) {
    Layout l = incumbent(rows, mem);
    return emit(l, layout);
  });
}

extern "C" bcir_sm_status bcir_sm_exact(const bcir_sm_item *items, size_t n, uint64_t budget,
                                        const bcir_sm_state *resume, const bcir_host_allocator *allocator,
                                        bcir_sm_layout *layout, bcir_sm_state *state) {
  if (!layout_ok(layout)) return BCIR_SM_ERR_INVALID;
  if (state && ((state->cap_best && !state->best) || (state->cap_placed && !state->placed) ||
                (state->cap_frames && !state->frames) || (state->cap_items && !state->items)))
    return BCIR_SM_ERR_INVALID;
  return run(items, n, true, allocator, [&](pvec<bcir_sm_item> &rows, std::pmr::memory_resource *mem) -> bcir_sm_status {
    if (rows.empty()) {  // the oracle answers before it reads the budget or the state
      Layout l(mem);
      l.stop = BCIR_SM_OPTIMAL;
      if (state) state->n_items = state->n_best = state->n_placed = state->n_frames = 0;
      return emit(l, layout);
    }
    if (budget < 1 || budget > static_cast<uint64_t>(kMax)) return BCIR_SM_ERR_INVALID;
    std::sort(rows.begin(), rows.end(), [](const bcir_sm_item &a, const bcir_sm_item &b) {
      return std::make_tuple(a.first_tick, -a.size, a.rid) < std::make_tuple(b.first_tick, -b.size, b.rid);
    });
    if (resume && !resumable(*resume, rows)) return BCIR_SM_ERR_INVALID;
    Layout l(mem);
    Search st(mem);
    exact(rows, budget, resume, mem, l, st);
    if (state) {
      const size_t n_rows = rows.size();
      if (n_rows > state->cap_best || n_rows > state->cap_placed || st.stack.size() > state->cap_frames ||
          n_rows > state->cap_items) {
        state->n_best = state->n_placed = state->n_items = n_rows;
        state->n_frames = st.stack.size();
        return BCIR_SM_ERR_CAPACITY;
      }
    }
    if (l.offsets.size() > layout->cap_offsets) {
      layout->n_offsets = l.offsets.size();
      return BCIR_SM_ERR_CAPACITY;
    }
    if (state) {
      state->closed = st.closed;
      state->best_extent = st.best_extent;
      state->lower_bound = st.lower_bound;
      state->expansions = st.expansions;
      std::copy(st.best.begin(), st.best.end(), state->best);
      state->n_best = st.best.size();
      std::copy(st.placed.begin(), st.placed.end(), state->placed);
      state->n_placed = st.placed.size();
      std::copy(st.stack.begin(), st.stack.end(), state->frames);
      state->n_frames = st.stack.size();
      std::copy(rows.begin(), rows.end(), state->items);
      state->n_items = rows.size();
    }
    return emit(l, layout);
  });
}
