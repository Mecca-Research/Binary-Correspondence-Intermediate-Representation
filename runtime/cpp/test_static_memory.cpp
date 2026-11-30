//===- test_static_memory.cpp - the layouts' contracts, and their text driver (PORT-6, bcir_static_memory.h) ---===//
//
// Two modes. With no argument: the facade's contracts -- hand-derived banks (a reuse, the alignment-aware bound above
// the plain sum, a bank first fit wastes and the exact search closes), the exact search's budget stop and its resume
// against the uninterrupted run, every refusal (INVALID, RANGE, CAPACITY), the layouts never below the bound and
// never overlapping, determinism, and every allocation of each entry point refused in turn (NOMEM, nothing leaked,
// nothing written). With FILE: each case of test_cpp_static_memory.py's corpus run and printed in the text the
// oracle's answer prints there, which the parity test compares line for line.
//===----------------------------------------------------------------------===//
#include "bcir_static_memory.h"

#include <algorithm>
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

using Items = std::vector<bcir_sm_item>;

struct Out {
  std::vector<bcir_sm_offset> offsets;
  bcir_sm_layout l{};
  explicit Out(size_t cap = 64) : offsets(cap, bcir_sm_offset{-7, -7}) {
    l.offsets = offsets.data();
    l.cap_offsets = offsets.size();
    l.extent = l.lower_bound = -7;
    l.stop = -7;
    l.expansions = 77;
  }
  int64_t at(int64_t rid) const {
    for (size_t k = 0; k < l.n_offsets; k++)
      if (offsets[k].rid == rid) return offsets[k].offset;
    return -1;
  }
};

struct State {
  std::vector<bcir_sm_offset> best;
  std::vector<int64_t> placed;
  std::vector<bcir_sm_frame> frames;
  std::vector<bcir_sm_item> items;
  bcir_sm_state s{};
  explicit State(size_t n = 64) : best(n), placed(n), frames(n + 1), items(n) {
    s.best = best.data(), s.cap_best = best.size();
    s.placed = placed.data(), s.cap_placed = placed.size();
    s.frames = frames.data(), s.cap_frames = frames.size();
    s.items = items.data(), s.cap_items = items.size();
  }
};

// No two items live at one tick overlap in address; every offset is aligned; the extent is the largest end.
bool sound(const Items &items, const Out &o) {
  if (o.l.n_offsets != items.size()) return false;
  int64_t extent = 0;
  for (size_t i = 0; i < items.size(); i++) {
    const int64_t a = o.at(items[i].rid);
    if (a < 0 || a % items[i].alignment) return false;
    extent = std::max(extent, a + items[i].size);
    for (size_t j = i + 1; j < items.size(); j++) {
      const int64_t b = o.at(items[j].rid);
      const bool live = items[i].first_tick < items[j].last_tick && items[j].first_tick < items[i].last_tick;
      if (live && a < b + items[j].size && b < a + items[i].size) return false;
    }
  }
  return extent == o.l.extent;
}

void test_the_hand_derived_banks() {
  // a reuse: 0 and 1 are never live together, 2 is live with both
  Items reuse = {{1, 64, 8, 0, 2}, {2, 64, 8, 2, 4}, {3, 32, 8, 1, 3}};
  Out o;
  CHECK(bcir_sm_first_fit(reuse.data(), reuse.size(), nullptr, &o.l) == BCIR_SM_OK);
  CHECK(o.l.extent == 96 && o.at(1) == 0 && o.at(3) == 64 && o.at(2) == 0 && o.l.lower_bound == 96);
  CHECK(o.l.stop == BCIR_SM_FIRST_FIT && o.l.expansions == 0 && sound(reuse, o));
  // the alignment-aware bound: two 5-byte items of alignment 8 live together need 13, the plain sum says 10
  Items padded = {{1, 5, 8, 0, 2}, {2, 5, 8, 0, 2}};
  int64_t bound = -1;
  CHECK(bcir_sm_lower_bound(padded.data(), padded.size(), nullptr, &bound) == BCIR_SM_OK && bound == 13);
  // mixed alignments: the smallest live alignment's padded sum, less its largest slack
  Items mixed = {{1, 3, 1, 0, 3}, {2, 5, 4, 0, 3}, {3, 7, 16, 1, 2}};
  CHECK(bcir_sm_lower_bound(mixed.data(), mixed.size(), nullptr, &bound) == BCIR_SM_OK && bound == 15);
  // first fit wastes: the exact search closes on the bound
  Items waste = {{1, 4, 1, 0, 1}, {2, 4, 1, 0, 3}, {3, 8, 1, 1, 3}};
  Out f, e;
  CHECK(bcir_sm_first_fit(waste.data(), waste.size(), nullptr, &f.l) == BCIR_SM_OK && f.l.extent == 16 && sound(waste, f));
  State st;
  CHECK(bcir_sm_exact(waste.data(), waste.size(), BCIR_SM_DEFAULT_BUDGET, nullptr, nullptr, &e.l, &st.s) == BCIR_SM_OK);
  CHECK(e.l.extent == 12 && e.l.lower_bound == 12 && e.l.stop == BCIR_SM_OPTIMAL && sound(waste, e));
  CHECK(st.s.closed == 1 && st.s.n_frames == 0 && st.s.n_items == 3 && st.s.best_extent == 12);
  // an empty bank: optimal, whatever the budget, and no state
  Out z;
  State zs;
  zs.s.n_items = 9;
  CHECK(bcir_sm_exact(nullptr, 0, 0, nullptr, nullptr, &z.l, &zs.s) == BCIR_SM_OK && z.l.extent == 0);
  CHECK(z.l.stop == BCIR_SM_OPTIMAL && z.l.n_offsets == 0 && zs.s.n_items == 0);
  CHECK(bcir_sm_first_fit(nullptr, 0, nullptr, &z.l) == BCIR_SM_OK && z.l.extent == 0 && z.l.lower_bound == 0);
}

// A bank that takes the search more than one placement to close: n items of a few sizes over staggered lives.
Items staggered(uint64_t seed, size_t n) {
  std::mt19937_64 rng(seed);
  Items out;
  for (size_t k = 0; k < n; k++) {
    const int64_t lo = static_cast<int64_t>(rng() % 6), hi = lo + 1 + static_cast<int64_t>(rng() % 4);
    out.push_back({static_cast<int64_t>(k) + 1, 1 + static_cast<int64_t>(rng() % 9) * 4, int64_t{1} << (rng() % 3), lo, hi});
  }
  return out;
}

void test_the_budget_stop_and_its_resume() {
  size_t checked = 0;
  for (uint64_t seed = 0; seed < 200 && checked < 20; seed++) {
    Items bank = staggered(seed, 9);
    Out whole;
    State ws;
    CHECK(bcir_sm_exact(bank.data(), bank.size(), BCIR_SM_DEFAULT_BUDGET, nullptr, nullptr, &whole.l, &ws.s) == BCIR_SM_OK);
    if (whole.l.expansions < 4) continue;
    const uint64_t first = whole.l.expansions / 2;
    Out part, rest;
    State ps, rs;
    CHECK(bcir_sm_exact(bank.data(), bank.size(), first, nullptr, nullptr, &part.l, &ps.s) == BCIR_SM_OK);
    CHECK(part.l.stop == BCIR_SM_BUDGET && part.l.expansions == first && ps.s.closed == 0 && ps.s.n_frames > 0);
    CHECK(sound(bank, part) && part.l.extent >= whole.l.extent);
    // the rest of the budget: the two runs' budgets sum to the uninterrupted run's
    CHECK(bcir_sm_exact(bank.data(), bank.size(), BCIR_SM_DEFAULT_BUDGET - first, &ps.s, nullptr, &rest.l, &rs.s) ==
          BCIR_SM_OK);
    CHECK(rest.l.extent == whole.l.extent && rest.l.expansions == whole.l.expansions && rest.l.stop == whole.l.stop);
    for (const bcir_sm_item &x : bank) CHECK(rest.at(x.rid) == whole.at(x.rid));
    CHECK(rs.s.closed == ws.s.closed && rs.s.n_frames == ws.s.n_frames && rs.s.expansions == ws.s.expansions);
    if (whole.l.stop == BCIR_SM_OPTIMAL) {  // a closed state resumes to itself
      Out again;
      CHECK(bcir_sm_exact(bank.data(), bank.size(), 1, &rs.s, nullptr, &again.l, nullptr) == BCIR_SM_OK);
      CHECK(again.l.extent == whole.l.extent && again.l.expansions == whole.l.expansions &&
            again.l.stop == BCIR_SM_OPTIMAL);
    }
    // a state from other items
    Items other = bank;
    other[0].size += 1;
    Out no;
    CHECK(bcir_sm_exact(other.data(), other.size(), 10, &ps.s, nullptr, &no.l, nullptr) == BCIR_SM_ERR_INVALID);
    CHECK(no.l.extent == -7);
    checked++;
  }
  CHECK(checked >= 10);
}

void test_every_refusal() {
  Out o;
  int64_t bound = -9;
  const Items bad[] = {
      {{1, -1, 1, 0, 1}}, {{1, 4, 3, 0, 1}}, {{1, 4, 0, 0, 1}}, {{1, 4, 1, 1, 1}}, {{1, 4, 1, 2, 1}},
      {{1, 4, 1, 3, -1}}, {{1, 4, 1, 0, 1}, {1, 4, 1, 2, 3}},
  };
  for (const Items &b : bad) {
    // a negative size is the layouts' address arithmetic's to refuse, as the oracle's is
    const bcir_sm_status layout = b[0].size < 0 ? BCIR_SM_ERR_RANGE : BCIR_SM_ERR_INVALID;
    CHECK(bcir_sm_lower_bound(b.data(), b.size(), nullptr, &bound) == BCIR_SM_ERR_INVALID && bound == -9);
    CHECK(bcir_sm_first_fit(b.data(), b.size(), nullptr, &o.l) == layout && o.l.extent == -7);
    CHECK(bcir_sm_best_fit(b.data(), b.size(), 0, nullptr, &o.l) == layout);
    CHECK(bcir_sm_incumbent(b.data(), b.size(), nullptr, &o.l) == layout);
    CHECK(bcir_sm_exact(b.data(), b.size(), 10, nullptr, nullptr, &o.l, nullptr) == layout);
  }
  Items good = {{1, 4, 1, 0, 1}};
  CHECK(bcir_sm_best_fit(good.data(), 1, 3, nullptr, &o.l) == BCIR_SM_ERR_INVALID);
  CHECK(bcir_sm_best_fit(good.data(), 1, -1, nullptr, &o.l) == BCIR_SM_ERR_INVALID);
  CHECK(bcir_sm_exact(good.data(), 1, 0, nullptr, nullptr, &o.l, nullptr) == BCIR_SM_ERR_INVALID);
  CHECK(bcir_sm_exact(good.data(), 1, uint64_t{1} << 63, nullptr, nullptr, &o.l, nullptr) == BCIR_SM_ERR_INVALID);
  CHECK(bcir_sm_first_fit(nullptr, 1, nullptr, &o.l) == BCIR_SM_ERR_INVALID);
  CHECK(bcir_sm_first_fit(good.data(), 1, nullptr, nullptr) == BCIR_SM_ERR_INVALID);
  CHECK(bcir_sm_lower_bound(good.data(), 1, nullptr, nullptr) == BCIR_SM_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_sm_first_fit(good.data(), 1, &broken, &o.l) == BCIR_SM_ERR_INVALID);
  // an address past 2^63 - 1: two items live together that cannot both fit below it
  Items huge = {{1, INT64_MAX - 3, 1, 0, 2}, {2, 8, 8, 0, 2}};
  CHECK(bcir_sm_first_fit(huge.data(), huge.size(), nullptr, &o.l) == BCIR_SM_ERR_RANGE && o.l.extent == -7);
  CHECK(bcir_sm_best_fit(huge.data(), huge.size(), 2, nullptr, &o.l) == BCIR_SM_ERR_RANGE);
  CHECK(bcir_sm_exact(huge.data(), huge.size(), 10, nullptr, nullptr, &o.l, nullptr) == BCIR_SM_ERR_RANGE);
  CHECK(bcir_sm_lower_bound(huge.data(), huge.size(), nullptr, &bound) == BCIR_SM_ERR_RANGE);
  // three items of alignment 2^62 live together need 2^63 + 1 bytes: past the range
  Items three = {{1, 1, int64_t{1} << 62, 0, 2}, {2, 1, int64_t{1} << 62, 0, 2}, {3, 1, int64_t{1} << 62, 0, 2}};
  CHECK(bcir_sm_lower_bound(three.data(), three.size(), nullptr, &bound) == BCIR_SM_ERR_RANGE);
  // two fit (2^62 + 1), though the padded sum at 2^62 of all three live items, the third's alignment 1, is 3 x 2^62:
  // past 64 bits for an alignment the bound then does not read
  Items wide = {{1, 1, int64_t{1} << 62, 0, 2}, {2, 1, int64_t{1} << 62, 0, 2}, {3, 1, 1, 0, 2}};
  CHECK(bcir_sm_lower_bound(wide.data(), wide.size(), nullptr, &bound) == BCIR_SM_OK && bound == (int64_t{1} << 62) + 1);
  // capacity
  Items two = {{1, 4, 1, 0, 1}, {2, 4, 1, 0, 1}};
  Out small(1);
  CHECK(bcir_sm_first_fit(two.data(), 2, nullptr, &small.l) == BCIR_SM_ERR_CAPACITY && small.l.n_offsets == 2);
  CHECK(small.offsets[0].rid == -7 && small.l.extent == -7);
  Items bank = staggered(3, 9);
  State tiny(2);
  CHECK(bcir_sm_exact(bank.data(), bank.size(), 1, nullptr, nullptr, &o.l, &tiny.s) == BCIR_SM_ERR_CAPACITY);
  CHECK(tiny.s.n_items == 9 && tiny.items[0].rid == 0);
}

void test_the_layouts_are_sound_and_above_the_bound() {
  for (uint64_t seed = 0; seed < 300; seed++) {
    Items bank = staggered(seed + 1000, 1 + seed % 10);
    int64_t bound = 0;
    CHECK(bcir_sm_lower_bound(bank.data(), bank.size(), nullptr, &bound) == BCIR_SM_OK);
    Out f, i, e;
    CHECK(bcir_sm_first_fit(bank.data(), bank.size(), nullptr, &f.l) == BCIR_SM_OK && sound(bank, f));
    CHECK(f.l.lower_bound == bound && f.l.extent >= bound);
    for (int order = 0; order < 3; order++) {
      Out b;
      CHECK(bcir_sm_best_fit(bank.data(), bank.size(), order, nullptr, &b.l) == BCIR_SM_OK && sound(bank, b));
    }
    CHECK(bcir_sm_incumbent(bank.data(), bank.size(), nullptr, &i.l) == BCIR_SM_OK && sound(bank, i));
    CHECK(i.l.extent <= f.l.extent);
    CHECK(bcir_sm_exact(bank.data(), bank.size(), BCIR_SM_DEFAULT_BUDGET, nullptr, nullptr, &e.l, nullptr) == BCIR_SM_OK);
    CHECK(sound(bank, e) && e.l.extent <= i.l.extent && e.l.extent >= bound);
    // determinism
    Out again;
    CHECK(bcir_sm_exact(bank.data(), bank.size(), BCIR_SM_DEFAULT_BUDGET, nullptr, nullptr, &again.l, nullptr) == BCIR_SM_OK);
    CHECK(again.l.extent == e.l.extent && again.l.expansions == e.l.expansions);
    for (const bcir_sm_item &x : bank) CHECK(again.at(x.rid) == e.at(x.rid));
  }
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

void test_every_allocation_failed_in_turn() {
  Items bank = staggered(7, 9);
  for (int entry = 0; entry < 5; entry++) {
    auto call = [&](const bcir_host_allocator *al, Out &o) {
      int64_t bound = 0;
      switch (entry) {
        case 0: { bcir_sm_status s = bcir_sm_lower_bound(bank.data(), bank.size(), al, &bound); o.l.extent = s ? -7 : bound; return s; }
        case 1: return bcir_sm_first_fit(bank.data(), bank.size(), al, &o.l);
        case 2: return bcir_sm_best_fit(bank.data(), bank.size(), 1, al, &o.l);
        case 3: return bcir_sm_incumbent(bank.data(), bank.size(), al, &o.l);
        default: return bcir_sm_exact(bank.data(), bank.size(), BCIR_SM_DEFAULT_BUDGET, nullptr, al, &o.l, nullptr);
      }
    };
    size_t attempts = 0;
    Out want;
    {
      Counting c;
      bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
      CHECK(call(&al, want) == BCIR_SM_OK && c.live == 0);
      attempts = c.attempts;
    }
    CHECK(attempts > 0);
    for (size_t fail = 1; fail <= attempts; fail++) {
      Counting c;
      c.fail_at = fail;
      bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
      Out o;
      CHECK(call(&al, o) == BCIR_SM_ERR_NOMEM && c.live == 0 && o.l.extent == -7 && o.offsets[0].rid == -7);
    }
  }
}

// --- the text driver ------------------------------------------------------------------------------------------------

int tool_fail(const char *why) {
  std::fprintf(stderr, "test_static_memory: %s\n", why);
  return 2;
}

const char *error_word(bcir_sm_status s) {
  switch (s) {
    case BCIR_SM_ERR_INVALID: return "invalid";
    case BCIR_SM_ERR_RANGE: return "range";
    case BCIR_SM_ERR_NOMEM: return "nomem";
    case BCIR_SM_ERR_CAPACITY: return "capacity";
    default: return "?";
  }
}

const char *const kStops[] = {"first-fit", "optimal", "budget"};

void print_layout(const Out &o) {
  std::printf("layout %lld %lld %s %llu", static_cast<long long>(o.l.extent), static_cast<long long>(o.l.lower_bound),
              kStops[o.l.stop], static_cast<unsigned long long>(o.l.expansions));
  for (size_t k = 0; k < o.l.n_offsets; k++)
    std::printf(" %lld:%lld", static_cast<long long>(o.offsets[k].rid), static_cast<long long>(o.offsets[k].offset));
  std::printf("\n");
}

void print_state(const State &st) {
  std::printf("state %d %lld %lld %llu |", st.s.closed, static_cast<long long>(st.s.best_extent),
              static_cast<long long>(st.s.lower_bound), static_cast<unsigned long long>(st.s.expansions));
  for (size_t k = 0; k < st.s.n_placed; k++) std::printf(" %lld", static_cast<long long>(st.placed[k]));
  std::printf(" |");
  for (size_t k = 0; k < st.s.n_frames; k++)
    std::printf(" %lld,%lld,%lld", static_cast<long long>(st.frames[k].index), static_cast<long long>(st.frames[k].offset),
                static_cast<long long>(st.frames[k].extent));
  std::printf("\n");
}

// `case`, then `item RID SIZE ALIGNMENT FIRST LAST` lines, then one query -- `lower`, `first`, `best ORDER`,
// `incumbent`, `exact BUDGET`, `exact BUDGET RESUME` (the search stopped at BUDGET, then resumed with RESUME) or
// `exact BUDGET RESUME closed` (the stopped state marked closed before it is resumed) -- and `end`.
int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line;
  Items items;
  bool open = false;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kw;
    if (!(ls >> kw)) continue;
    if (kw == "case") { items.clear(); open = true; continue; }
    if (!open) return tool_fail("text before a case");
    if (kw == "item") {
      long long r = 0, s = 0, a = 0, f = 0, l = 0;
      if (!(ls >> r >> s >> a >> f >> l)) return tool_fail("a malformed item");
      items.push_back({r, s, a, f, l});
      continue;
    }
    if (kw == "end") { open = false; continue; }
    const size_t n = items.size();
    Out o(n + 1);
    if (kw == "lower") {
      int64_t bound = 0;
      const bcir_sm_status s = bcir_sm_lower_bound(items.data(), n, nullptr, &bound);
      if (s == BCIR_SM_OK) std::printf("bound %lld\n", static_cast<long long>(bound));
      else std::printf("error %s\n", error_word(s));
    } else if (kw == "first" || kw == "incumbent" || kw == "best") {
      int order = 0;
      if (kw == "best" && !(ls >> order)) return tool_fail("a malformed order");
      const bcir_sm_status s = kw == "first"       ? bcir_sm_first_fit(items.data(), n, nullptr, &o.l)
                               : kw == "incumbent" ? bcir_sm_incumbent(items.data(), n, nullptr, &o.l)
                                                   : bcir_sm_best_fit(items.data(), n, order, nullptr, &o.l);
      if (s == BCIR_SM_OK) print_layout(o);
      else std::printf("error %s\n", error_word(s));
    } else if (kw == "exact") {
      unsigned long long budget = 0, more = 0;
      if (!(ls >> budget)) return tool_fail("a malformed budget");
      const bool resume = static_cast<bool>(ls >> more);
      std::string mark;
      const bool closed = resume && static_cast<bool>(ls >> mark) && mark == "closed";
      State st(n + 1);
      const bcir_sm_status s = bcir_sm_exact(items.data(), n, budget, nullptr, nullptr, &o.l, &st.s);
      if (s != BCIR_SM_OK) {
        std::printf("error %s\n", error_word(s));
        continue;
      }
      print_layout(o);
      if (st.s.n_items) print_state(st);
      if (resume && st.s.n_items) {
        if (closed) st.s.closed = 1;  // a closed state is never searched again, its frames whatever they hold
        Out r(n + 1);
        State rs(n + 1);
        const bcir_sm_status t = bcir_sm_exact(items.data(), n, more, &st.s, nullptr, &r.l, &rs.s);
        if (t != BCIR_SM_OK) {
          std::printf("error %s\n", error_word(t));
          continue;
        }
        print_layout(r);
        print_state(rs);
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
  if (argc != 1) { std::fprintf(stderr, "usage: test_static_memory [FILE]\n"); return 2; }
  test_the_hand_derived_banks();
  test_the_budget_stop_and_its_resume();
  test_every_refusal();
  test_the_layouts_are_sound_and_above_the_bound();
  test_every_allocation_failed_in_turn();
  if (failures) { std::printf("test_static_memory: %d FAILED\n", failures); return 1; }
  std::printf("test_static_memory: OK\n");
  return 0;
}
