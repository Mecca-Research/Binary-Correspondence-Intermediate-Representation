//===- fuzz_static_memory.cpp - the layouts' facade, under libFuzzer or replayed ------------------------------===//
//
// PORT-6 (bcir_static_memory.h). The input's octets decode to a bank -- up to ten items, sizes 0..39, alignments 1..16,
// half-open lives over ticks 0..12 -- now and then malformed (an alignment that is not a power of two, a negative
// size, an empty interval, a rid twice, a size near 2^63), two budgets, and on request an allocation the allocator
// refuses. This file reads what the oracle's `static_memory.py` defines, with code of its own, and what must hold,
// whatever the octets:
//
//   - the status is one of the facade's: INVALID exactly where the bank is malformed, NOMEM only where an allocation
//     was refused, and nothing written on a refusal; nothing the allocator gave still live on return;
//   - every layout is sound: each offset aligned, no two items live at one tick overlapping, the extent the largest
//     end; its bound is the standalone bound's, whatever order the layout reads the items in, and no layout's extent
//     is below it: first fit, each best fit, the
//     incumbent (no worse than first fit) and the exact search (no worse than the incumbent);
//   - an exact search stopped on its budget and resumed with a second gives what the uninterrupted run with the summed
//     budget gives, offset for offset, its work units summed; and a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_static_memory` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bcir_static_memory.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_static_memory: invariant violated: %s\n", what);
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

using Items = std::vector<bcir_sm_item>;

// The full search's budget here: a tenth of the oracle's default, so each input stays cheap under libFuzzer.
constexpr uint64_t kSearch = 20000;

struct Out {
  std::vector<bcir_sm_offset> offsets = std::vector<bcir_sm_offset>(16, bcir_sm_offset{-7, -7});
  bcir_sm_layout l{offsets.data(), 16, 77, -7, -7, -7, 77};
  int64_t at(int64_t rid) const {
    for (size_t k = 0; k < l.n_offsets; k++)
      if (offsets[k].rid == rid) return offsets[k].offset;
    return -1;
  }
  bool untouched() const { return l.extent == -7 && l.n_offsets == 77 && offsets[0].rid == -7; }
};

struct State {
  std::vector<bcir_sm_offset> best = std::vector<bcir_sm_offset>(16);
  std::vector<int64_t> placed = std::vector<int64_t>(16);
  std::vector<bcir_sm_frame> frames = std::vector<bcir_sm_frame>(17);
  std::vector<bcir_sm_item> items = std::vector<bcir_sm_item>(16);
  bcir_sm_state s{0, 0, 0, 0, best.data(), 16, 0, placed.data(), 16, 0, frames.data(), 17, 0, items.data(), 16, 0};
};

// The layout the facade gave, read here: aligned, disjoint where live together, its extent the largest end, its bound
// the one it was given and no greater than its extent.
void sound(const Items &bank, const Out &o, int64_t bound) {
  HOLD(o.l.n_offsets == bank.size() && o.l.lower_bound == bound && o.l.extent >= bound);
  int64_t extent = 0;
  for (size_t i = 0; i < bank.size(); i++) {
    const int64_t a = o.at(bank[i].rid);
    HOLD(a >= 0 && a % bank[i].alignment == 0);
    extent = std::max(extent, a + bank[i].size);
    for (size_t j = i + 1; j < bank.size(); j++) {
      const int64_t b = o.at(bank[j].rid);
      // an item of size 0 occupies no address (the oracle's first fit coalesces the fragments around one)
      if (bank[i].size && bank[j].size && bank[i].first_tick < bank[j].last_tick &&
          bank[j].first_tick < bank[i].last_tick)
        HOLD(a + bank[i].size <= b || b + bank[j].size <= a);
    }
  }
  HOLD(extent == o.l.extent);
  for (size_t k = 1; k < o.l.n_offsets; k++) HOLD(o.offsets[k - 1].rid < o.offsets[k].rid);
}

bool well_formed(const Items &bank) {
  for (size_t i = 0; i < bank.size(); i++) {
    const bcir_sm_item &x = bank[i];
    if (x.alignment < 1 || (x.alignment & (x.alignment - 1)) || x.last_tick <= x.first_tick) return false;
    for (size_t j = 0; j < i; j++)
      if (bank[j].rid == x.rid) return false;
  }
  return true;
}

struct Tally { size_t inputs = 0, laid = 0, closed = 0, stopped = 0, invalid = 0, range = 0, nomem = 0; } tally;

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  const uint8_t shape = c.next(), fail = c.next();
  Items bank;
  const size_t n = 1 + c.next() % 10;
  for (size_t k = 0; k < n; k++) {
    const int64_t first = c.next() % 9;
    bank.push_back({static_cast<int64_t>(k) + 1, c.next() % 40, int64_t{1} << (c.next() % 5), first,
                    first + 1 + c.next() % 4});
  }
  switch ((shape >> 2) & 15) {  // one malformation, a third of the time
    case 1: bank[0].alignment = 3 + 2 * (c.next() % 4); break;
    case 2: bank.back().size = -1 - c.next() % 5; break;
    case 3: bank[0].last_tick = bank[0].first_tick - (c.next() & 1); break;
    case 4: bank.back().rid = bank[0].rid; break;
    case 5: bank[0].size = INT64_MAX - c.next(); bank[0].first_tick = 0; bank[0].last_tick = 12; break;
    default: break;
  }
  const uint64_t b1 = 1 + c.next() % 64, b2 = 1 + c.next() % 2000;
  const bool lawful = well_formed(bank);
  const bool negative = std::any_of(bank.begin(), bank.end(), [](const bcir_sm_item &x) { return x.size < 0; });
  const bool huge = ((shape >> 2) & 15) == 5;  // a layout may leave the range though the bound does not
  const bool twice = ((shape >> 2) & 15) == 4;  // a rid twice is found on the arena: a refused allocation may come first

  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 24 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};

  int64_t bound = -9;
  const bcir_sm_status sb = bcir_sm_lower_bound(bank.data(), bank.size(), &al, &bound);
  HOLD(counting.live == 0);
  if (!lawful || negative) {
    HOLD((sb == BCIR_SM_ERR_INVALID || (twice && sb == BCIR_SM_ERR_NOMEM && counting.fail_at)) && bound == -9);
  } else if (sb != BCIR_SM_OK) {
    HOLD((sb == BCIR_SM_ERR_NOMEM && counting.fail_at) || sb == BCIR_SM_ERR_RANGE);
    HOLD(bound == -9);
  }
  if (sb == BCIR_SM_ERR_NOMEM) { tally.nomem++; return 0; }

  // every layout, through the allocator that may refuse
  Out ff, inc, ex, ex2;
  Out bf[3];
  State st;
  bcir_sm_status s[6] = {
      bcir_sm_first_fit(bank.data(), bank.size(), &al, &ff.l),
      bcir_sm_best_fit(bank.data(), bank.size(), 0, &al, &bf[0].l),
      bcir_sm_best_fit(bank.data(), bank.size(), 1, &al, &bf[1].l),
      bcir_sm_best_fit(bank.data(), bank.size(), 2, &al, &bf[2].l),
      bcir_sm_incumbent(bank.data(), bank.size(), &al, &inc.l),
      bcir_sm_exact(bank.data(), bank.size(), kSearch, nullptr, &al, &ex.l, &st.s),
  };
  HOLD(counting.live == 0);
  Out *outs[6] = {&ff, &bf[0], &bf[1], &bf[2], &inc, &ex};
  bool refused = false;
  for (int k = 0; k < 6; k++) {
    if (!lawful) {
      HOLD((s[k] == BCIR_SM_ERR_INVALID || (twice && s[k] == BCIR_SM_ERR_NOMEM && counting.fail_at)) &&
           outs[k]->untouched());
      continue;
    }
    if (s[k] == BCIR_SM_ERR_NOMEM) { HOLD(counting.fail_at && outs[k]->untouched()); continue; }
    if (negative || sb == BCIR_SM_ERR_RANGE) {  // the address arithmetic refuses, as the oracle's does
      HOLD(s[k] == BCIR_SM_ERR_RANGE && outs[k]->untouched());
      continue;
    }
    if (huge && s[k] == BCIR_SM_ERR_RANGE) {  // no layout of this kind fits below 2^63
      HOLD(outs[k]->untouched());
      refused = true;
      continue;
    }
    HOLD(s[k] == BCIR_SM_OK);
    sound(bank, *outs[k], bound);  // the bound is the items', whatever order a layout reads them in
  }
  if (!lawful) { tally.invalid++; return 0; }
  // first fit refused, so are the incumbent and the exact search, which start from it
  if (s[0] == BCIR_SM_ERR_RANGE) HOLD(s[4] != BCIR_SM_OK && s[5] != BCIR_SM_OK);
  if (negative || sb == BCIR_SM_ERR_RANGE || refused) { tally.range++; return 0; }
  if (std::any_of(s, s + 6, [](bcir_sm_status x) { return x == BCIR_SM_ERR_NOMEM; })) { tally.nomem++; return 0; }
  // the incumbent: first fit, replaced by each best fit strictly smaller than the layout kept so far
  const Out *kept = &ff;
  for (const Out &b : bf)
    if (b.l.extent < kept->l.extent) kept = &b;
  HOLD(inc.l.extent == kept->l.extent);
  HOLD(inc.l.extent <= ff.l.extent && ex.l.extent <= inc.l.extent);
  // every bound is sound: none above the best layout found
  for (const Out *o : outs) HOLD(o->l.lower_bound <= ex.l.extent);
  HOLD(bound <= ex.l.extent);
  HOLD(inc.l.stop == BCIR_SM_FIRST_FIT && ex.l.stop != BCIR_SM_FIRST_FIT);
  if (ex.l.stop == BCIR_SM_OPTIMAL && ex.l.extent == ex.l.lower_bound) tally.closed++;
  tally.laid++;

  // stopped at b1, resumed with b2: the uninterrupted run at b1 + b2
  Out part, rest, whole;
  State ps, rs, wsx;
  HOLD(bcir_sm_exact(bank.data(), bank.size(), b1, nullptr, nullptr, &part.l, &ps.s) == BCIR_SM_OK);
  sound(bank, part, bound);
  HOLD(part.l.expansions <= b1 && part.l.extent >= ex.l.extent);
  if (part.l.stop == BCIR_SM_BUDGET) {
    tally.stopped++;
    HOLD(!ps.s.closed && ps.s.n_frames > 0 && part.l.expansions == b1);
    HOLD(bcir_sm_exact(bank.data(), bank.size(), b2, &ps.s, nullptr, &rest.l, &rs.s) == BCIR_SM_OK);
    HOLD(bcir_sm_exact(bank.data(), bank.size(), b1 + b2, nullptr, nullptr, &whole.l, &wsx.s) == BCIR_SM_OK);
    HOLD(rest.l.extent == whole.l.extent && rest.l.expansions == whole.l.expansions && rest.l.stop == whole.l.stop);
    for (const bcir_sm_item &x : bank) HOLD(rest.at(x.rid) == whole.at(x.rid));
    HOLD(rs.s.closed == wsx.s.closed && rs.s.n_frames == wsx.s.n_frames);
    for (size_t k = 0; k < rs.s.n_frames; k++)
      HOLD(rs.frames[k].index == wsx.frames[k].index && rs.frames[k].offset == wsx.frames[k].offset &&
           rs.frames[k].extent == wsx.frames[k].extent);
  } else {
    HOLD(ps.s.closed && ps.s.n_frames == 0);
  }
  // determinism
  HOLD(bcir_sm_exact(bank.data(), bank.size(), kSearch, nullptr, nullptr, &ex2.l, nullptr) == BCIR_SM_OK);
  HOLD(ex2.l.extent == ex.l.extent && ex2.l.expansions == ex.l.expansions);
  for (const bcir_sm_item &x : bank) HOLD(ex2.at(x.rid) == ex.at(x.rid));
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) { std::fprintf(stderr, "fuzz_static_memory: cannot read %s\n", argv[k]); return 2; }
      std::vector<uint8_t> bytes;
      int ch;
      while ((ch = std::fgetc(f)) != EOF) bytes.push_back(static_cast<uint8_t>(ch));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    uint64_t state = 0x9E3779B97F4A7C15ull;  // a fixed stream: the same inputs on every host
    std::vector<uint8_t> bytes;
    for (size_t k = 0; k < 6000; k++) {
      bytes.clear();
      for (size_t j = 0; j < 64; j++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_static_memory: %zu inputs, %zu banks laid out (%zu closed on the bound, %zu searches stopped and "
              "resumed); refused %zu invalid, %zu past the range, %zu an allocation\n", tally.inputs, tally.laid,
              tally.closed, tally.stopped, tally.invalid, tally.range, tally.nomem);
  if (argc == 1 && (!tally.laid || !tally.closed || !tally.stopped || !tally.invalid || !tally.range || !tally.nomem)) {
    std::printf("fuzz_static_memory: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
