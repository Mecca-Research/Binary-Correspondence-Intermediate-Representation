//===- fuzz_io_bounds.cpp - the I/O bounds' facade, under libFuzzer or replayed -------===//
//
// PORT-6 (bcir_io_bounds.h). The input's octets decode to a small order -- up to twelve steps over resources 0..13,
// of which those the octets size are 0..11, so a step or the live-out set can name an unsized one; a size now and
// then 0, negative or given twice -- a capacity, a query (the bound, the optimum or the roofline of up to three
// levels), and on request an allocation the allocator refuses. This file reads the oracle's `io_bounds.py` directly,
// with sets, maps and rationals of its own, and what must hold, whatever the octets:
//
//   - the status is one of the facade's and the oracle's refusal in its order: the capacity, the sizes, each step's
//     resources then its working set, the live-out set, the optimum's limit; the roofline's peak first and each
//     level's bandwidth after its bound; NOMEM only where an allocation was refused, nothing written on a refusal, and
//     nothing the allocator gave still live on return;
//   - a bound is this file's, part for part; an optimum is this file's dynamic program's, at least the bound, and no
//     more at one more byte of capacity; a roofline is this file's, term for term, exact and reduced;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_io_bounds` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "bcir_io_bounds.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_io_bounds: invariant violated: %s\n", what);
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

struct Input {
  std::vector<bcir_io_size> sizes;
  std::vector<std::vector<int64_t>> reads, writes;
  std::vector<int64_t> live;
  int64_t capacity = 0;
  int query = 0;
  int64_t work = 0;
  bcir_io_ratio peak{1, 1};
  std::vector<bcir_io_level> levels;
  std::vector<bcir_io_step> steps;
  bcir_io_order view() {
    steps.clear();
    for (size_t i = 0; i < reads.size(); i++)
      steps.push_back({reads[i].data(), reads[i].size(), writes[i].data(), writes[i].size()});
    return {steps.data(), steps.size(), sizes.data(), sizes.size(), live.data(), live.size()};
  }
};

Input decode(Cursor &c) {
  Input in;
  in.query = c.next() % 3;
  const int64_t nres = 1 + c.next() % 12;  // resources 0..nres-1 are sized
  const uint8_t odd = c.next();            // its low nibble asks for one malformation, its high one for a zero den
  for (int64_t r = 0; r < nres; r++) in.sizes.push_back({r, 1 + c.next() % 9});
  if ((odd & 15) == 1 && !in.sizes.empty()) in.sizes[0].size = -static_cast<int64_t>(c.next() % 3);  // 0 or below
  if ((odd & 15) == 2 && !in.sizes.empty()) in.sizes.push_back(in.sizes.back());                     // sized twice
  const size_t n = c.next() % 13;
  for (size_t i = 0; i < n; i++) {
    std::vector<int64_t> r, w;
    for (size_t k = c.next() % 4; k > 0; k--) r.push_back(c.next() % nres);
    for (size_t k = c.next() % 3; k > 0; k--) w.push_back(c.next() % nres);
    in.reads.push_back(r);
    in.writes.push_back(w);
  }
  for (size_t k = c.next() % 4; k > 0; k--) in.live.push_back(c.next() % nres);
  // a resource with no size: in a step's reads or writes, or in the live-out set
  if ((odd & 15) == 3 && n) in.reads[c.next() % n].push_back(12 + c.next() % 2);
  if ((odd & 15) == 4 && n) in.writes[c.next() % n].push_back(13);
  if ((odd & 15) == 5) in.live.push_back(12);
  in.capacity = static_cast<int64_t>(c.next() % 48) - 2;
  in.work = static_cast<int64_t>(c.next() % 200) - 20;
  in.peak = {static_cast<int64_t>(c.next() % 9) - 2, static_cast<int64_t>(c.next() % 5) - 1};
  for (size_t k = c.next() % 4; k > 0; k--)
    in.levels.push_back({static_cast<int64_t>(c.next() % 40) - 3,
                         {static_cast<int64_t>(c.next() % 7) - 1, static_cast<int64_t>(c.next() % 4) + ((odd >> 4) == 1 ? 0 : 1)}});
  return in;
}

// --- this file's reading of the oracle --------------------------------------------------------------------------------

struct Ref {
  std::map<int64_t, int64_t> size;
  bool sizes_ok = true;
};

Ref read_sizes(const Input &in) {
  Ref f;
  for (const bcir_io_size &s : in.sizes) {
    if (s.size < 1 || f.size.count(s.rid)) f.sizes_ok = false;
    f.size[s.rid] = s.size;
  }
  return f;
}

// `_check`, in its order.
bcir_io_status ref_check(const Input &in, const Ref &f, int64_t capacity) {
  if (capacity < 0 || !f.sizes_ok) return BCIR_IO_ERR_INVALID;
  for (size_t i = 0; i < in.reads.size(); i++) {
    std::set<int64_t> need;
    for (const auto *list : {&in.reads[i], &in.writes[i]})
      for (int64_t r : *list) {
        if (!f.size.count(r)) return BCIR_IO_ERR_INVALID;
        need.insert(r);
      }
    int64_t w = 0;
    for (int64_t r : need) w += f.size.at(r);
    if (w > capacity) return BCIR_IO_ERR_CANNOT_RUN;
  }
  for (int64_t r : in.live)
    if (!f.size.count(r)) return BCIR_IO_ERR_INVALID;
  return BCIR_IO_OK;
}

// `pebble_bound`: the three parts, as the oracle sums them, and the step of the largest excess.
bcir_io_bound ref_pebble(const Input &in, const Ref &f, int64_t capacity) {
  bcir_io_bound b{0, 0, 0, -1, 0};
  std::set<int64_t> touched, written, materialized;
  for (size_t i = 0; i < in.reads.size(); i++) {
    for (int64_t r : std::set<int64_t>(in.reads[i].begin(), in.reads[i].end()))
      if (!touched.count(r) && !written.count(r)) b.compulsory_loads += f.size.at(r);
    touched.insert(in.reads[i].begin(), in.reads[i].end());
    written.insert(in.writes[i].begin(), in.writes[i].end());
  }
  for (int64_t r : std::set<int64_t>(in.live.begin(), in.live.end()))
    if (written.count(r)) b.compulsory_stores += f.size.at(r);
  for (size_t i = 0; i < in.reads.size(); i++) {
    materialized.insert(in.reads[i].begin(), in.reads[i].end());
    materialized.insert(in.writes[i].begin(), in.writes[i].end());
    int64_t live = 0;
    for (int64_t r : materialized) {
      // read_later[i + 1][r]: the next step after i that names r reads it
      for (size_t j = i + 1; j < in.reads.size(); j++) {
        bool reads = std::count(in.reads[j].begin(), in.reads[j].end(), r) > 0;
        bool writes = std::count(in.writes[j].begin(), in.writes[j].end(), r) > 0;
        if (reads) live += f.size.at(r);
        if (reads || writes) break;
      }
    }
    if (live - capacity > b.capacity_excess) b.capacity_excess = live - capacity, b.at_step = static_cast<int64_t>(i);
  }
  b.total = b.compulsory_loads + b.compulsory_stores + b.capacity_excess;
  return b;
}

// `optimal_io`: the oracle's dynamic program, over sets in a map.
bcir_io_status ref_optimal(const Input &in, const Ref &f, int64_t capacity, int64_t &q) {
  std::set<int64_t> res(in.live.begin(), in.live.end());
  for (size_t i = 0; i < in.reads.size(); i++) {
    res.insert(in.reads[i].begin(), in.reads[i].end());
    res.insert(in.writes[i].begin(), in.writes[i].end());
  }
  if (res.size() > BCIR_IO_OPTIMAL_LIMIT) return BCIR_IO_ERR_LIMIT;
  using Set = std::set<int64_t>;
  auto bytes = [&](const Set &s) { int64_t t = 0; for (int64_t r : s) t += f.size.at(r); return t; };
  const size_t n = in.reads.size();
  std::vector<Set> needed(n + 1);
  needed[n] = Set(in.live.begin(), in.live.end());
  for (size_t i = n; i-- > 0;) {
    Set s = needed[i + 1];
    for (int64_t r : in.writes[i]) s.erase(r);
    s.insert(in.reads[i].begin(), in.reads[i].end());
    needed[i] = s;
  }
  std::map<std::pair<Set, Set>, int64_t> frontier{{{Set{}, Set{}}, 0}};
  for (size_t i = 0; i < n; i++) {
    Set reads(in.reads[i].begin(), in.reads[i].end()), writes(in.writes[i].begin(), in.writes[i].end());
    Set need = reads;
    need.insert(writes.begin(), writes.end());
    std::map<std::pair<Set, Set>, int64_t> next;
    for (const auto &[key, cost] : frontier) {
      const auto &[resident, dirty] = key;
      std::vector<int64_t> keepable;
      for (int64_t r : resident)
        if (!need.count(r)) keepable.push_back(r);
      for (size_t m = 0; m < (size_t{1} << keepable.size()); m++) {
        Set now = need;
        for (size_t k = 0; k < keepable.size(); k++)
          if (m >> k & 1) now.insert(keepable[k]);
        if (bytes(now) > capacity) continue;
        int64_t c = cost;
        for (int64_t r : resident)
          if (!now.count(r) && dirty.count(r) && needed[i].count(r)) c += f.size.at(r);
        for (int64_t r : reads)
          if (!resident.count(r)) c += f.size.at(r);
        Set nd;
        for (int64_t r : dirty)
          if (now.count(r)) nd.insert(r);
        nd.insert(writes.begin(), writes.end());
        auto at = next.find({now, nd});
        if (at == next.end()) next.emplace(std::make_pair(now, nd), c);
        else at->second = std::min(at->second, c);
      }
    }
    frontier = std::move(next);
  }
  bool any = false;
  for (const auto &[key, cost] : frontier) {
    int64_t c = cost;
    for (int64_t r : key.second)
      if (needed[n].count(r)) c += f.size.at(r);
    if (!any || c < q) q = c, any = true;
  }
  return BCIR_IO_OK;
}

int64_t gcd(int64_t a, int64_t b) {
  a = a < 0 ? -a : a, b = b < 0 ? -b : b;
  while (b) { int64_t t = a % b; a = b; b = t; }
  return a;
}
bcir_io_ratio reduced(int64_t num, int64_t den) {
  int64_t g = gcd(num, den);
  num /= g, den /= g;
  if (den < 0) num = -num, den = -den;
  return {num, den};
}

// `roofline_bound`, the values small enough here that every cross product fits.
bcir_io_status ref_roofline(const Input &in, const Ref &f, bcir_io_ratio &bound, std::vector<bcir_io_ratio> &terms) {
  if (in.peak.den == 0 || in.peak.num == 0) return BCIR_IO_ERR_INVALID;
  terms.push_back(reduced(in.work * in.peak.den, in.peak.num));
  int64_t above = 0;
  for (const bcir_io_level &l : in.levels) {
    above += l.capacity;
    if (bcir_io_status s = ref_check(in, f, above); s != BCIR_IO_OK) return s;
    int64_t traffic = ref_pebble(in, f, above).total;
    if (l.bandwidth.den == 0 || l.bandwidth.num == 0) return BCIR_IO_ERR_INVALID;
    terms.push_back(reduced(traffic * l.bandwidth.den, l.bandwidth.num));
  }
  bound = terms[0];
  for (const bcir_io_ratio &t : terms)
    if (bound.num * t.den < t.num * bound.den) bound = t;
  return BCIR_IO_OK;
}

struct Tally { size_t inputs = 0, bounds = 0, optima = 0, rooflines = 0, invalid = 0, cannot_run = 0, limit = 0, nomem = 0; } tally;

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  const uint8_t fail = c.next();
  Input in = decode(c);
  bcir_io_order v = in.view();
  const Ref f = read_sizes(in);
  tally.inputs++;
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 6 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  bcir_io_status got = BCIR_IO_OK, want = BCIR_IO_OK;
  if (in.query == 0) {
    bcir_io_bound b{-7, -7, -7, -7, -7};
    got = bcir_io_pebble_bound(&v, in.capacity, &al, &b);
    want = ref_check(in, f, in.capacity);
    if (got == BCIR_IO_OK) {
      bcir_io_bound r = ref_pebble(in, f, in.capacity);
      HOLD(b.compulsory_loads == r.compulsory_loads && b.compulsory_stores == r.compulsory_stores);
      HOLD(b.capacity_excess == r.capacity_excess && b.at_step == r.at_step && b.total == r.total);
      bcir_io_bound again{};
      HOLD(bcir_io_pebble_bound(&v, in.capacity, nullptr, &again) == BCIR_IO_OK && again.total == b.total &&
           again.at_step == b.at_step);
      tally.bounds++;
    } else {
      HOLD(b.total == -7 && b.at_step == -7);
    }
  } else if (in.query == 1) {
    int64_t q = -7;
    got = bcir_io_optimal(&v, in.capacity, &al, &q);
    want = ref_check(in, f, in.capacity);
    int64_t r = 0;
    if (want == BCIR_IO_OK) want = ref_optimal(in, f, in.capacity, r);
    if (got == BCIR_IO_OK) {
      HOLD(q == r);
      HOLD(q >= ref_pebble(in, f, in.capacity).total);  // the bound is below the optimum
      int64_t roomier = 0;
      HOLD(bcir_io_optimal(&v, in.capacity + 1, nullptr, &roomier) == BCIR_IO_OK && roomier <= q);
      tally.optima++;
    } else {
      HOLD(q == -7);
    }
  } else {
    bcir_io_ratio bound{-7, 7};
    std::vector<bcir_io_ratio> terms(in.levels.size() + 1, bcir_io_ratio{-7, 7}), ref;
    got = bcir_io_roofline(&v, in.work, in.peak, in.levels.data(), in.levels.size(), &al, &bound, terms.data());
    bcir_io_ratio rb{};
    want = ref_roofline(in, f, rb, ref);
    if (got == BCIR_IO_OK) {
      HOLD(bound.num == rb.num && bound.den == rb.den && terms.size() == ref.size());
      for (size_t k = 0; k < ref.size(); k++) HOLD(terms[k].num == ref[k].num && terms[k].den == ref[k].den);
      tally.rooflines++;
    } else {
      HOLD(bound.num == -7 && terms[0].num == -7);
    }
  }
  HOLD(counting.live == 0);
  if (got == BCIR_IO_ERR_NOMEM) {
    HOLD(counting.fail_at != 0);
    tally.nomem++;
  } else {
    HOLD(got == want);
    tally.invalid += got == BCIR_IO_ERR_INVALID;
    tally.cannot_run += got == BCIR_IO_ERR_CANNOT_RUN;
    tally.limit += got == BCIR_IO_ERR_LIMIT;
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
      if (!f) { std::fprintf(stderr, "fuzz_io_bounds: cannot read %s\n", argv[k]); return 2; }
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
  std::printf("fuzz_io_bounds: %zu inputs, %zu bounds, %zu optima, %zu rooflines; refused %zu invalid, %zu that "
              "cannot run, %zu past the limit, %zu an allocation\n", tally.inputs, tally.bounds, tally.optima,
              tally.rooflines, tally.invalid, tally.cannot_run, tally.limit, tally.nomem);
  if (argc == 1 && (!tally.bounds || !tally.optima || !tally.rooflines || !tally.invalid || !tally.cannot_run ||
                    !tally.limit || !tally.nomem)) {
    std::printf("fuzz_io_bounds: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
