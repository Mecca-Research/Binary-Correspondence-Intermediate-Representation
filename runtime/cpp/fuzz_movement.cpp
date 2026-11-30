//===- fuzz_movement.cpp - data movement's facade, under libFuzzer or replayed ----------------------------------------===//
//
// PORT-6 (bcir_movement.h). The input's octets decode to a module (banks, links, resources, phases and their claims),
// a spec, a choice and a list of evictions, now and then with an allocation the allocator refuses. What
// `movement.py` defines, read with code of this file's own, must hold whatever the octets:
//
//   - the transform: every claim of M is in M' once, in its own phase, with its operands remapped to copies of the
//     resources M names (a device resource never moves); every move is one hop between two copies of its resource,
//     in the banks its record names, over a declared link on its route; a remat clones an M claim; every copy is a
//     copy of a resource M declares, episode 0 exactly the resource itself; the call answers alike twice;
//   - the laws hold of it: a transform the capacity loop accepts from a module with no race (found by this file's own
//     replay of the phase order), described by its own edges and windows, draws no finding; breaking one edge's
//     version draws one;
//   - the capacity loop answers what the transform answers under the evictions it chose;
//   - the planner: the best is no worse than a feasible baseline, an exact search prices three baselines and every
//     candidate, and it answers alike twice;
//   - an allocation refused is NOMEM with nothing the allocator gave still live (or, past the call's allocations, the
//     answer unchanged).
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_movement` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "bcir_movement.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_movement: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond)                \
  do {                            \
    if (!(cond)) violated(#cond); \
  } while (0)

struct Cursor {
  const uint8_t *p;
  size_t n;
  uint8_t next() {
    if (!n) return 0;
    n--;
    return *p++;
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

struct Tally {
  size_t inputs = 0, transforms = 0, moves = 0, remats = 0, compressed = 0, evicted = 0, lawful = 0, refused = 0,
         invalid = 0, fitted = 0, plans = 0, nomem = 0;
} tally;

// --- the input ------------------------------------------------------------------------------------------------------

const char *const kNames[] = {"ram", "hbm", "vram", "ssd", "regs", "cxl"};
const int32_t kDomains[] = {BCIR_MV_RAM, BCIR_MV_HBM, BCIR_MV_VRAM, BCIR_MV_NVM, BCIR_MV_MMIO, BCIR_MV_CXL};
const char *const kOps[] = {"vector.add", "reduce.sum", "quantize.q8", "vector.copy", "mem.move.raw", "mmio.write"};

struct Input {
  std::vector<bcir_mv_bank> banks;
  std::vector<bcir_mv_link> links;
  bcir_mv_hardware hw{};
  std::vector<bcir_mv_resource> res;
  std::vector<std::vector<int64_t>> operands;  // each claim's reads, then its writes
  std::vector<size_t> n_reads;                 // how many of each claim's operands it reads
  std::vector<std::vector<bcir_mv_claim>> claims;
  std::vector<std::vector<int64_t>> deps;
  std::vector<bcir_mv_phase> phases;
  bcir_mv_module m{};
  std::vector<bcir_mv_home> homes;
  std::vector<bcir_mv_class> classes;
  std::vector<bcir_mv_codec> codecs;
  std::vector<std::vector<size_t>> site_lists;
  std::vector<bcir_mv_sites> sites;
  std::vector<int64_t> remat;
  bcir_mv_spec s{};
  std::vector<bcir_mv_site> choice_sites;
  std::vector<int64_t> choice_remat, choice_compress;
  bcir_mv_choice c{};
  std::vector<bcir_mv_eviction> ev;
  Input() = default;
  Input(const Input &) = delete;  // its records point into it
  Input &operator=(const Input &) = delete;
};

void decode(Cursor &cur, Input &in) {
  size_t nb = 2 + cur.next() % 4;
  uint8_t pick = cur.next();
  for (size_t i = 0; i < nb; i++) {
    size_t k = (i + pick) % 6;
    uint8_t cap = cur.next();
    int64_t allocatable = cap & 1 ? int64_t{1} << 30 : int64_t{1} << (10 + cap % 12);
    in.banks.push_back({kNames[k], std::strlen(kNames[k]), kDomains[k], allocatable, int64_t{1} << (4 + cap % 5)});
  }
  for (size_t a = 0; a < nb; a++)
    for (size_t b = 0; b < nb; b++)
      if (a != b && in.banks[a].domain != BCIR_MV_MMIO && in.banks[b].domain != BCIR_MV_MMIO && cur.next() % 3)
        in.links.push_back({a, b, static_cast<int64_t>(cur.next() % 4) * 1000});
  in.hw = bcir_mv_hardware{in.banks.data(), in.banks.size(), in.links.data(), in.links.size(), "fuzz", 4};
  size_t nr = 1 + cur.next() % 5;
  for (size_t i = 0; i < nr; i++) {
    uint8_t d = cur.next();
    int32_t domain = d < 240 ? in.banks[d % nb].domain : BCIR_MV_CXL;
    int64_t count = int64_t{1} << (cur.next() % 13);
    in.res.push_back({static_cast<int64_t>(1 + i), domain, count, int64_t{1} << (cur.next() % 4), 64, 0,
                      cur.next() % 2, "s", 1, "r", 1});
  }
  size_t np = 1 + cur.next() % 4;
  in.claims.resize(np);
  in.deps.resize(np);
  int64_t cid = 100;
  for (size_t p = 0; p < np; p++) {
    for (size_t q = 0; q < p; q++)
      if (cur.next() % 2) in.deps[p].push_back(static_cast<int64_t>(q));
    size_t nc = 1 + cur.next() % 3;
    for (size_t k = 0; k < nc; k++) {
      uint8_t shape = cur.next();
      std::vector<int64_t> ops;
      size_t nrd = shape % 3, nwr = (shape >> 2) % 2 + (nrd == 0);
      for (size_t j = 0; j < nrd + nwr; j++) ops.push_back(1 + cur.next() % static_cast<int64_t>(nr));
      in.operands.push_back(ops);
      in.n_reads.push_back(nrd);
      uint8_t f = cur.next();
      const bcir_mv_resource &first = in.res[static_cast<size_t>(ops[0] - 1)];
      bool device = false;
      for (int64_t r : ops) device |= in.res[static_cast<size_t>(r - 1)].domain == BCIR_MV_MMIO;
      bcir_mv_claim c{};
      c.id = cid++;
      c.opcode = f % 16 == 0 ? 6 : (f % 3 == 0 ? 5 : 3);
      c.hazard = device ? BCIR_MV_BARRIERED : (f % 29 == 0 ? BCIR_MV_ATOMIC : BCIR_MV_UNIQUE);
      c.domain = device ? BCIR_MV_MMIO : first.domain;
      c.volatile_ = device && (f & 32);
      c.dynamic = f % 23 == 0;
      c.count = f & 64 ? std::max<int64_t>(1, first.count / 2) : first.count;
      c.tolerance_ulp = (f >> 4) % 3 ? 64 : 0;
      const char *op = kOps[device ? 5 : (f >> 1) % 5];
      c.op = op;
      c.op_length = std::strlen(op);
      c.rest = "c";
      c.rest_length = 1;
      in.claims[p].push_back(c);
    }
  }
  // the operand arrays are stable now
  size_t o = 0;
  for (size_t p = 0; p < np; p++)
    for (bcir_mv_claim &c : in.claims[p]) {
      const std::vector<int64_t> &ops = in.operands[o];
      size_t nrd = in.n_reads[o++];
      c.reads = ops.data();
      c.n_reads = nrd;
      c.writes = ops.data() + nrd;
      c.n_writes = ops.size() - nrd;
    }
  for (size_t p = 0; p < np; p++)
    in.phases.push_back({static_cast<int64_t>(p), in.deps[p].data(), in.deps[p].size(), in.claims[p].data(),
                         in.claims[p].size(), "", 0});
  in.m = bcir_mv_module{in.phases.data(), in.phases.size(), in.res.data(), in.res.size(), "m", 1};
  // the spec
  for (const bcir_mv_resource &r : in.res) {
    uint8_t f = cur.next();
    std::vector<size_t> of;
    for (size_t b = 0; b < nb; b++)
      if (in.banks[b].domain == r.domain) of.push_back(b);
    if (of.size() > 1 || (!of.empty() && f % 7 == 0)) in.homes.push_back({r.rid, of[f % of.size()]});
    if (f % 5 == 0) in.classes.push_back({r.rid, BCIR_MV_IMMUTABLE});
    else if (f % 5 == 1) in.classes.push_back({r.rid, BCIR_MV_RECOMPUTABLE});
    if (f % 4 == 1) in.remat.push_back(r.rid);
    if (f % 3 == 2) in.codecs.push_back({r.rid, 4 + f % 12});
  }
  for (size_t p = 0; p < np; p++)
    for (const bcir_mv_claim &c : in.claims[p])
      if (cur.next() % 5 == 0) {
        std::vector<size_t> allowed;
        uint8_t mask = cur.next();
        for (size_t b = 0; b < nb; b++)
          if (((mask >> b) & 1) && (in.banks[b].domain != BCIR_MV_MMIO || mask == 0xFF)) allowed.push_back(b);
        if (allowed.empty()) allowed.push_back(mask % nb);
        in.site_lists.push_back(allowed);
        in.sites.push_back({c.id, nullptr, 0});
      }
  for (size_t i = 0; i < in.sites.size(); i++) {
    in.sites[i].banks = in.site_lists[i].data();
    in.sites[i].n_banks = in.site_lists[i].size();
  }
  in.s = bcir_mv_spec{&in.hw,          in.homes.data(),  in.homes.size(), in.classes.data(), in.classes.size(),
                      in.codecs.data(), in.codecs.size(), in.sites.data(), in.sites.size(),   0,
                      in.remat.data(),  in.remat.size(),  1 + cur.next() % 3};
  // the choice: a bank a claim (the default sites now and then), some remats and codecs; evictions
  // the choice mostly takes a bank a claim may run in: a pinned claim its home (the bank of its first memory
  // operand's domain), any other a memory bank (its restriction's, when it has one); now and then any bank
  bool defaults = cur.next() % 8 == 0;
  std::vector<size_t> memory;
  for (size_t b = 0; b < nb; b++)
    if (in.banks[b].domain != BCIR_MV_MMIO) memory.push_back(b);
  auto home = [&](int64_t rid) -> size_t {
    for (const bcir_mv_home &h : in.homes)
      if (h.rid == rid) return h.bank;
    for (size_t b = 0; b < nb; b++)
      if (in.banks[b].domain == in.res[static_cast<size_t>(rid - 1)].domain) return b;
    return 0;
  };
  for (size_t p = 0; p < np; p++)
    for (const bcir_mv_claim &c : in.claims[p]) {
      uint8_t f = cur.next();
      size_t bank = f % nb;
      if (f % 8 != 0 && !memory.empty()) {
        bank = memory[(f >> 3) % memory.size()];
        bool pinned = c.domain == BCIR_MV_MMIO || c.volatile_;
        int64_t first = -1;
        for (size_t j = 0; j < c.n_reads + c.n_writes; j++) {
          int64_t r = j < c.n_reads ? c.reads[j] : c.writes[j - c.n_reads];
          bool device = in.res[static_cast<size_t>(r - 1)].domain == BCIR_MV_MMIO;
          pinned |= device;
          if (!device && first < 0) first = r;
        }
        if (pinned) bank = first >= 0 ? home(first) : memory[0];
        for (size_t i = 0; i < in.sites.size(); i++)
          if (in.sites[i].claim == c.id && !pinned) bank = in.site_lists[i][(f >> 3) % in.site_lists[i].size()];
      }
      in.choice_sites.push_back({c.id, bank});
    }
  for (const bcir_mv_resource &r : in.res) {
    uint8_t f = cur.next();
    if (f & 1) in.choice_remat.push_back(r.rid);
    if (f & 2) in.choice_compress.push_back(r.rid);
  }
  in.c = bcir_mv_choice{defaults ? nullptr : in.choice_sites.data(), defaults ? 0 : in.choice_sites.size(),
                        in.choice_remat.data(), in.choice_remat.size(), in.choice_compress.data(),
                        in.choice_compress.size()};
  size_t ne = cur.next() % 4 == 0 ? 1 + cur.next() % 3 : 0;
  for (size_t k = 0; k < ne; k++)
    in.ev.push_back({1 + cur.next() % static_cast<int64_t>(nr), cur.next() % nb, cur.next() % static_cast<int64_t>(np)});
}

// --- a transform, written -------------------------------------------------------------------------------------------

struct Out {
  std::vector<bcir_mv_tphase> phases;
  std::vector<int64_t> deps, operands;
  std::vector<bcir_mv_tclaim> claims;
  std::vector<bcir_mv_copy> copies;
  std::vector<bcir_mv_move> moves;
  std::vector<size_t> route;
  std::vector<bcir_mv_eviction> evictions;
  bcir_mv_transform t{};
  void size_to(const bcir_mv_transform &n) {
    phases.resize(n.n_phases);
    deps.resize(n.n_deps);
    claims.resize(n.n_claims);
    operands.resize(n.n_operands);
    copies.resize(n.n_copies);
    moves.resize(n.n_moves);
    route.resize(n.n_route);
    evictions.resize(n.n_evictions);
    t = bcir_mv_transform{phases.data(),  0, phases.size(),   deps.data(),     0, deps.size(),   claims.data(),
                          0,              claims.size(),      operands.data(), 0, operands.size(), copies.data(),
                          0,              copies.size(),      moves.data(),    0, moves.size(),  route.data(),
                          0,              route.size(),       evictions.data(), 0, evictions.size()};
  }
};

template <class Call> bcir_mv_status run(Out &o, bcir_mv_refusal *why, Call call) {
  bcir_mv_status s = call(&o.t, why);
  if (s != BCIR_MV_ERR_CAPACITY) return s;
  o.size_to(o.t);
  return call(&o.t, why);
}

// A transform as words, field by field (a record's padding is no part of its answer).
std::string words(const Out &o) {
  const bcir_mv_transform &t = o.t;
  std::string w;
  auto put = [&w](long long v) { w += std::to_string(v) + ' '; };
  for (size_t i = 0; i < t.n_phases; i++) {
    const bcir_mv_tphase &p = t.phases[i];
    for (long long v : {(long long)p.id, (long long)p.role, (long long)p.anchor, (long long)p.dep_first,
                        (long long)p.n_deps, (long long)p.claim_first, (long long)p.n_claims})
      put(v);
  }
  for (size_t i = 0; i < t.n_deps; i++) put(t.deps[i]);
  for (size_t i = 0; i < t.n_claims; i++) {
    const bcir_mv_tclaim &c = t.claims[i];
    for (long long v : {(long long)c.id, (long long)c.origin, (long long)c.source, (long long)c.operand_first,
                        (long long)c.n_reads, (long long)c.n_writes, (long long)c.domain, (long long)c.count,
                        (long long)c.far, (long long)c.src_bank, (long long)c.dst_bank})
      put(v);
  }
  for (size_t i = 0; i < t.n_operands; i++) put(t.operands[i]);
  for (size_t i = 0; i < t.n_copies; i++)
    for (long long v : {(long long)t.copies[i].rid, (long long)t.copies[i].logical, (long long)t.copies[i].bank,
                        (long long)t.copies[i].episode})
      put(v);
  for (size_t i = 0; i < t.n_moves; i++) {
    const bcir_mv_move &m = t.moves[i];
    for (long long v : {(long long)m.claim, (long long)m.rid, (long long)m.src_bank, (long long)m.dst_bank,
                        (long long)m.src_copy, (long long)m.dst_copy, (long long)m.route_first, (long long)m.n_route,
                        (long long)m.kind, (long long)m.coherence, (long long)m.version, (long long)m.size_bytes,
                        (long long)m.producer, (long long)m.bits, (long long)m.cert, (long long)m.after,
                        (long long)m.before, (long long)m.flags})
      put(v);
  }
  for (size_t i = 0; i < t.n_route; i++) put(static_cast<long long>(t.route[i]));
  for (size_t i = 0; i < t.n_evictions; i++)
    for (long long v : {(long long)t.evictions[i].rid, (long long)t.evictions[i].bank, (long long)t.evictions[i].phase})
      put(v);
  return w;
}
bool same(const Out &a, const Out &b) { return words(a) == words(b); }

const bcir_mv_copy *copy_of(const Out &o, int64_t rid) {
  for (const bcir_mv_copy &c : o.copies)
    if (c.rid == rid) return &c;
  return nullptr;
}

// What the header promises of M'.
void hold_shape(const Input &in, const Out &o) {
  const bcir_mv_transform &t = o.t;
  std::set<int64_t> pids, rids;
  for (size_t i = 0; i < t.n_phases; i++) HOLD(pids.insert(t.phases[i].id).second);
  for (size_t i = 0; i < t.n_copies; i++) {
    const bcir_mv_copy &c = t.copies[i];
    HOLD(rids.insert(c.rid).second && c.bank < in.banks.size());
    HOLD((c.episode == 0) == (c.rid == c.logical));
    HOLD(c.logical >= 1 && static_cast<size_t>(c.logical) <= in.res.size());
  }
  for (const bcir_mv_resource &r : in.res) HOLD(rids.count(r.rid));
  std::map<int64_t, const bcir_mv_claim *> src;
  std::map<int64_t, int64_t> phase_of;
  for (size_t p = 0; p < in.phases.size(); p++)
    for (const bcir_mv_claim &c : in.claims[p]) {
      src[c.id] = &c;
      phase_of[c.id] = in.phases[p].id;
    }
  std::map<int64_t, const bcir_mv_move *> move_of;
  for (size_t i = 0; i < t.n_moves; i++) HOLD(move_of.emplace(t.moves[i].claim, &t.moves[i]).second);
  size_t originals = 0;
  for (size_t i = 0; i < t.n_phases; i++) {
    const bcir_mv_tphase &p = t.phases[i];
    for (size_t k = 0; k < p.n_claims; k++) {
      const bcir_mv_tclaim &c = t.claims[p.claim_first + k];
      const int64_t *rd = t.operands + c.operand_first, *wr = rd + c.n_reads;
      if (c.origin == 0) {
        originals++;
        const bcir_mv_claim &m = *src.at(c.id);
        HOLD(p.role == BCIR_MV_MAIN && p.id == phase_of.at(c.id) && c.count == m.count);
        HOLD(c.n_reads == m.n_reads && c.n_writes == m.n_writes);
        for (size_t j = 0; j < c.n_reads + c.n_writes; j++) {
          int64_t a = j < m.n_reads ? m.reads[j] : m.writes[j - m.n_reads];
          int64_t b = j < c.n_reads ? rd[j] : wr[j - c.n_reads];
          if (in.res[static_cast<size_t>(a - 1)].domain == BCIR_MV_MMIO) HOLD(a == b);
          else HOLD(copy_of(o, b) && copy_of(o, b)->logical == a);
        }
        continue;
      }
      const bcir_mv_move &mv = *move_of.at(c.id);
      HOLD(p.role != BCIR_MV_MAIN && c.n_writes == 1 && copy_of(o, wr[0])->logical == mv.rid);
      if (c.origin == 2) {
        HOLD(mv.kind == BCIR_MV_REMATERIALIZED && src.count(mv.producer) && src.at(mv.producer)->n_writes == 1);
        continue;
      }
      HOLD(c.origin == 1 && c.n_reads == 1 && rd[0] == mv.src_copy && wr[0] == mv.dst_copy);
      HOLD(copy_of(o, rd[0])->logical == mv.rid && copy_of(o, rd[0])->bank == mv.src_bank);
      HOLD(copy_of(o, wr[0])->bank == mv.dst_bank && mv.src_bank != mv.dst_bank);
      bool linked = false;
      for (const bcir_mv_link &l : in.links) linked |= l.source == mv.src_bank && l.destination == mv.dst_bank;
      HOLD(linked);
      bool hop = false;
      for (size_t r = 0; r + 1 < mv.n_route; r++)
        hop |= t.route[mv.route_first + r] == mv.src_bank && t.route[mv.route_first + r + 1] == mv.dst_bank;
      HOLD(hop && mv.kind >= BCIR_MV_DIRECT && mv.kind <= BCIR_MV_EVICTED && mv.kind != BCIR_MV_REMATERIALIZED);
      HOLD((mv.bits != 0) == (mv.kind == BCIR_MV_COMPRESSED));
      tally.moves++;
      tally.compressed += mv.kind == BCIR_MV_COMPRESSED;
      tally.evicted += mv.kind == BCIR_MV_EVICTED;
    }
  }
  HOLD(originals == src.size());
  for (size_t i = 0; i < t.n_moves; i++) tally.remats += t.moves[i].kind == BCIR_MV_REMATERIALIZED;
}

// Whether M has a race: two accesses of one resource, one a write, in phases neither of which precedes the other
// (this file's own closure of the phase order; `races`).
bool racy(const Input &in) {
  size_t np = in.phases.size();
  std::vector<std::set<size_t>> before(np);
  for (size_t p = 0; p < np; p++)  // deps name earlier phases only: one pass in order closes them
    for (int64_t d : in.deps[p]) {
      before[p].insert(static_cast<size_t>(d));
      before[p].insert(before[static_cast<size_t>(d)].begin(), before[static_cast<size_t>(d)].end());
    }
  struct Access { size_t phase; int64_t claim; bool write; };
  std::map<int64_t, std::vector<Access>> acc;
  for (size_t p = 0; p < np; p++)
    for (const bcir_mv_claim &c : in.claims[p]) {
      for (size_t j = 0; j < c.n_reads; j++) acc[c.reads[j]].push_back({p, c.id, false});
      for (size_t j = 0; j < c.n_writes; j++) acc[c.writes[j]].push_back({p, c.id, true});
    }
  for (auto &[rid, a] : acc)
    for (size_t i = 0; i < a.size(); i++)
      for (size_t k = i + 1; k < a.size(); k++)
        if (a[i].claim != a[k].claim && (a[i].write || a[k].write) && a[i].phase != a[k].phase &&
            !before[a[k].phase].count(a[i].phase) && !before[a[i].phase].count(a[k].phase))
          return true;
  return false;
}

// A plan that describes the transform: its edges and windows, every copy M' touches at offset 0, bound to M (the
// digest the caller gives) and the spec.
struct Described {
  std::vector<std::string> routes;
  std::vector<bcir_mv_edge> edges;
  std::vector<bcir_mv_lifetime> lifetimes;
  bcir_mv_plan_record plan{};
};
void describe(const Input &in, const Out &o, uint64_t digest, uint64_t spec_digest, Described &d) {
  const bcir_mv_transform &t = o.t;
  d.routes.resize(t.n_moves);
  for (size_t i = 0; i < t.n_moves; i++) {
    const bcir_mv_move &mv = t.moves[i];
    for (size_t r = 0; r < mv.n_route; r++) {
      if (r) d.routes[i] += '>';
      d.routes[i] += in.banks[t.route[mv.route_first + r]].name;
    }
  }
  for (size_t i = 0; i < t.n_moves; i++) {
    const bcir_mv_move &mv = t.moves[i];
    const bcir_mv_resource &r = in.res[static_cast<size_t>(mv.rid - 1)];
    const bcir_mv_bank &a = in.banks[mv.src_bank], &b = in.banks[mv.dst_bank];
    d.edges.push_back({mv.rid, a.name, a.name_length, b.name, b.name_length, 0, mv.size_bytes, d.routes[i].data(),
                       d.routes[i].size(), mv.kind, mv.coherence, r.map_gen, r.data_gen, mv.after, mv.before,
                       mv.claim, mv.version, mv.flags, mv.kind == BCIR_MV_REMATERIALIZED ? mv.producer : 0, mv.bits,
                       mv.cert});
  }
  std::set<int64_t> touched;
  for (size_t i = 0; i < t.n_claims; i++)
    for (size_t j = 0; j < t.claims[i].n_reads + t.claims[i].n_writes; j++)
      touched.insert(t.operands[t.claims[i].operand_first + j]);
  for (int64_t rid : touched) {
    const bcir_mv_copy *c = copy_of(o, rid);
    if (!c || in.banks[c->bank].domain == BCIR_MV_MMIO) continue;
    d.lifetimes.push_back({rid, in.banks[c->bank].name, in.banks[c->bank].name_length, 0, 1});
  }
  bool moved = t.n_moves || t.n_phases != in.phases.size();
  for (size_t i = 0; i < t.n_claims && !moved; i++)
    for (size_t j = 0; j < t.claims[i].n_reads + t.claims[i].n_writes; j++) {
      int64_t r = t.operands[t.claims[i].operand_first + j];
      moved |= !(r >= 1 && static_cast<size_t>(r) <= in.res.size());
    }
  d.plan = bcir_mv_plan_record{d.edges.data(), d.edges.size(), d.lifetimes.data(), d.lifetimes.size(), 0, 0, 0, 0};
  if (moved) {
    d.plan.source_hash = digest ? digest : 1;
    d.plan.spec_hash = spec_digest;
  } else {
    d.plan.module_hash = digest;
  }
}

// The transform's M' as a module the laws read.
struct Mprime {
  std::vector<bcir_mv_resource> res;
  std::vector<std::vector<bcir_mv_claim>> claims;
  std::vector<bcir_mv_phase> phases;
  std::vector<std::string> ops;
  bcir_mv_module m{};
};
void as_module(const Input &in, const Out &o, Mprime &mp) {
  const bcir_mv_transform &t = o.t;
  std::map<int64_t, const bcir_mv_claim *> src;
  for (size_t p = 0; p < in.phases.size(); p++)
    for (const bcir_mv_claim &c : in.claims[p]) src[c.id] = &c;
  for (const bcir_mv_resource &r : in.res) mp.res.push_back(r);
  for (size_t i = 0; i < t.n_copies; i++) {
    const bcir_mv_copy &c = t.copies[i];
    if (c.episode == 0) continue;
    bcir_mv_resource r = in.res[static_cast<size_t>(c.logical - 1)];
    r.rid = c.rid;
    r.domain = in.banks[c.bank].domain;
    r.rest = "copy";  // its name differs from the logical resource's
    r.rest_length = 4;
    mp.res.push_back(r);
  }
  mp.ops.reserve(t.n_claims);
  mp.claims.resize(t.n_phases);
  for (size_t i = 0; i < t.n_phases; i++) {
    const bcir_mv_tphase &p = t.phases[i];
    for (size_t k = 0; k < p.n_claims; k++) {
      const bcir_mv_tclaim &c = t.claims[p.claim_first + k];
      bcir_mv_claim x{};
      if (c.origin == 1) {
        mp.ops.push_back(std::string("mem.move.") + (c.far ? "far:" : "near:") + in.banks[c.src_bank].name + "->" +
                         in.banks[c.dst_bank].name);
        x.opcode = 3;
        x.op = mp.ops.back().data();
        x.op_length = mp.ops.back().size();
        x.rest = "move";
        x.rest_length = 4;
      } else {
        x = *src.at(c.source);
      }
      x.id = c.id;
      x.domain = c.domain;
      x.count = c.count;
      x.reads = t.operands + c.operand_first;
      x.n_reads = c.n_reads;
      x.writes = t.operands + c.operand_first + c.n_reads;
      x.n_writes = c.n_writes;
      mp.claims[i].push_back(x);
    }
  }
  for (size_t i = 0; i < t.n_phases; i++)
    mp.phases.push_back({t.phases[i].id, t.deps + t.phases[i].dep_first, t.phases[i].n_deps, mp.claims[i].data(),
                         mp.claims[i].size(), "", 0});
  mp.m = bcir_mv_module{mp.phases.data(), mp.phases.size(), mp.res.data(), mp.res.size(), "m", 1};
}

// A pricing the fuzzer can reason about: ten a move plus the sites' banks.
int toy_price(void *, const bcir_mv_choice *c, const bcir_mv_transform *t, int64_t *makespan, int64_t *serial) {
  int64_t m = 10 * static_cast<int64_t>(t->n_moves);
  for (size_t i = 0; i < c->n_sites; i++) m += static_cast<int64_t>(c->sites[i].bank);
  *makespan = m;
  *serial = m + static_cast<int64_t>(c->n_remat);
  return 1;
}
int toy_standalone(void *, int64_t claim, size_t bank, int64_t, int64_t *cost) {
  *cost = static_cast<int64_t>((claim * 7 + static_cast<int64_t>(bank) * 3) % 11);
  return 1;
}
int toy_transfer(void *, int64_t rid, int64_t, int64_t *units) {
  *units = 1 + rid % 5;
  return 1;
}
bool not_worse(const bcir_mv_priced &a, const bcir_mv_priced &b) {
  return !b.feasible || (a.feasible && (a.makespan < b.makespan || (a.makespan == b.makespan && a.serial <= b.serial)));
}

void planner(const Input &in, const bcir_host_allocator *al) {
  size_t n = 0;
  for (const auto &p : in.claims) n += p.size();
  std::vector<int64_t> ids(n);
  std::vector<std::vector<size_t>> sites(8, std::vector<size_t>(n + 1));
  std::vector<std::vector<int64_t>> rm(8, std::vector<int64_t>(in.remat.size() + 1)),
      cp(8, std::vector<int64_t>(in.codecs.size() + 1));
  auto setup = [&](bcir_mv_plan_result &r, int base) {
    r = bcir_mv_plan_result{};
    r.n_claims = n;
    r.claim_ids = ids.data();
    bcir_mv_priced *ps[] = {&r.best, &r.home, &r.sequential, &r.greedy};
    for (int k = 0; k < 4; k++) {
      ps[k]->sites = sites[base + k].data();
      ps[k]->remat = rm[base + k].data();
      ps[k]->compress = cp[base + k].data();
    }
  };
  bcir_mv_pricing pricing{nullptr, toy_price, toy_standalone, toy_transfer};
  bcir_mv_plan_result a{}, b{};
  setup(a, 0);
  setup(b, 4);
  bcir_mv_status s = bcir_mv_plan(&in.m, &in.s, &pricing, BCIR_MV_AUTO, 64, al, &a);
  if (s == BCIR_MV_ERR_NOMEM) return;
  HOLD(s == BCIR_MV_OK || s == BCIR_MV_ERR_REFUSED || s == BCIR_MV_ERR_INVALID || s == BCIR_MV_ERR_RANGE);
  HOLD(bcir_mv_plan(&in.m, &in.s, &pricing, BCIR_MV_AUTO, 64, nullptr, &b) == s);
  if (s != BCIR_MV_OK) return;
  tally.plans++;
  HOLD(a.method == b.method && a.evaluated == b.evaluated && a.space == b.space);
  HOLD(a.best.feasible == b.best.feasible && a.best.makespan == b.best.makespan);
  if (a.best.feasible) HOLD(not_worse(a.best, a.home) && not_worse(a.best, a.sequential) && not_worse(a.best, a.greedy));
  if (a.method == BCIR_MV_EXACT) HOLD(a.optimum && a.evaluated == 3 + a.space);
  else HOLD(!a.optimum && a.evaluated <= 64);
}

// The input as Python the oracle reads (FUZZ_MOVEMENT_DUMP): a failing case's reproduction.
void dump(const Input &in) {
  std::FILE *f = stderr;
  std::fprintf(f, "banks = [");
  for (const bcir_mv_bank &b : in.banks)
    std::fprintf(f, "('%s', %d, %lld, %lld), ", b.name, b.domain, static_cast<long long>(b.allocatable),
                 static_cast<long long>(b.alignment));
  std::fprintf(f, "]\nlinks = [");
  for (const bcir_mv_link &l : in.links) std::fprintf(f, "(%zu, %zu, %lld), ", l.source, l.destination, (long long)l.latency_ns);
  std::fprintf(f, "]\nres = [");
  for (const bcir_mv_resource &r : in.res) std::fprintf(f, "(%lld, %d, %lld, %lld, %lld), ", (long long)r.rid, r.domain, (long long)r.count, (long long)r.elem_bytes, (long long)r.data_gen);
  std::fprintf(f, "]\nphases = [");
  for (size_t p = 0; p < in.phases.size(); p++) {
    std::fprintf(f, "(%lld, (", (long long)in.phases[p].id);
    for (int64_t d : in.deps[p]) std::fprintf(f, "%lld, ", (long long)d);
    std::fprintf(f, "), [");
    for (const bcir_mv_claim &c : in.claims[p]) {
      std::fprintf(f, "(%lld, %d, %d, %d, %d, %d, %lld, %lld, '%s', (", (long long)c.id, c.opcode, c.hazard, c.domain, c.volatile_, c.dynamic, (long long)c.count, (long long)c.tolerance_ulp, std::string(c.op, c.op_length).c_str());
      for (size_t j = 0; j < c.n_reads; j++) std::fprintf(f, "%lld, ", (long long)c.reads[j]);
      std::fprintf(f, "), (");
      for (size_t j = 0; j < c.n_writes; j++) std::fprintf(f, "%lld, ", (long long)c.writes[j]);
      std::fprintf(f, ")), ");
    }
    std::fprintf(f, "]), ");
  }
  std::fprintf(f, "]\nhomes = [");
  for (const bcir_mv_home &h : in.homes) std::fprintf(f, "(%lld, %zu), ", (long long)h.rid, h.bank);
  std::fprintf(f, "]\nclasses = [");
  for (const bcir_mv_class &x : in.classes) std::fprintf(f, "(%lld, %d), ", (long long)x.rid, x.cls);
  std::fprintf(f, "]\ncodecs = [");
  for (const bcir_mv_codec &x : in.codecs) std::fprintf(f, "(%lld, %d), ", (long long)x.rid, x.bits);
  std::fprintf(f, "]\nsites = [");
  for (const bcir_mv_sites &x : in.sites) {
    std::fprintf(f, "(%lld, (", (long long)x.claim);
    for (size_t k = 0; k < x.n_banks; k++) std::fprintf(f, "%zu, ", x.banks[k]);
    std::fprintf(f, ")), ");
  }
  std::fprintf(f, "]\nremat = [");
  for (int64_t r : in.remat) std::fprintf(f, "%lld, ", (long long)r);
  std::fprintf(f, "]\nmax_hops = %d\nchoice = {", in.s.max_hops);
  if (in.c.sites)
    for (size_t k = 0; k < in.c.n_sites; k++) std::fprintf(f, "%lld: %zu, ", (long long)in.c.sites[k].claim, in.c.sites[k].bank);
  std::fprintf(f, "}\ndefaults = %d\nc_remat = [", in.c.sites ? 0 : 1);
  for (int64_t r : in.choice_remat) std::fprintf(f, "%lld, ", (long long)r);
  std::fprintf(f, "]\nc_compress = [");
  for (int64_t r : in.choice_compress) std::fprintf(f, "%lld, ", (long long)r);
  std::fprintf(f, "]\n");
}

int one_input(const uint8_t *data, size_t size) {
  Cursor cur{data, size};
  tally.inputs++;
  const uint8_t fail = cur.next();
  Input in;
  decode(cur, in);
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 16 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  Out o, again;
  bcir_mv_refusal why{}, why2{};
  bcir_mv_status s = run(o, &why, [&](bcir_mv_transform *t, bcir_mv_refusal *w) {
    return bcir_mv_transform_of(&in.m, &in.s, &in.c, in.ev.data(), in.ev.size(), &al, t, w);
  });
  HOLD(counting.live == 0);
  if (s == BCIR_MV_ERR_NOMEM) {
    HOLD(counting.fail_at);
    tally.nomem++;
    return 0;
  }
  bcir_mv_status s2 = run(again, &why2, [&](bcir_mv_transform *t, bcir_mv_refusal *w) {
    return bcir_mv_transform_of(&in.m, &in.s, &in.c, in.ev.data(), in.ev.size(), nullptr, t, w);
  });
  HOLD(s2 == s);  // one input, one answer
  if (s == BCIR_MV_ERR_REFUSED) {
    HOLD(why.reason >= BCIR_MV_R_NO_HOME && why.reason <= BCIR_MV_R_ORDER && why.reason == why2.reason);
    tally.refused++;
  } else if (s == BCIR_MV_ERR_INVALID || s == BCIR_MV_ERR_RANGE) {
    tally.invalid++;
  } else {
    HOLD(s == BCIR_MV_OK && same(o, again));
    tally.transforms++;
    hold_shape(in, o);
  }
  // the capacity loop, and the laws over what it accepts
  Out f;
  bcir_mv_refusal fwhy{};
  bcir_mv_status fs = run(f, &fwhy, [&](bcir_mv_transform *t, bcir_mv_refusal *w) {
    return bcir_mv_fit(&in.m, &in.s, &in.c, 64, nullptr, t, w);
  });
  HOLD(fs == BCIR_MV_OK || fs == BCIR_MV_ERR_REFUSED || fs == BCIR_MV_ERR_INVALID || fs == BCIR_MV_ERR_RANGE);
  if (fs == BCIR_MV_OK) {
    tally.fitted++;
    hold_shape(in, f);
    Out g;
    bcir_mv_refusal gwhy{};
    HOLD(run(g, &gwhy, [&](bcir_mv_transform *t, bcir_mv_refusal *w) {
           return bcir_mv_transform_of(&in.m, &in.s, &in.c, f.evictions.data(), f.evictions.size(), nullptr, t, w);
         }) == BCIR_MV_OK &&
         same(f, g));
    if (!racy(in)) {
      uint64_t spec_digest = 0;
      HOLD(bcir_mv_spec_digest(&in.s, nullptr, &spec_digest) == BCIR_MV_OK);
      Mprime mp;
      as_module(in, f, mp);
      Described d;
      describe(in, f, 0x5eed, spec_digest, d);
      bcir_mv_diagnostic found[64];
      size_t n = 0;
      HOLD(bcir_mv_verify(&in.m, &in.s, &mp.m, &d.plan, 0x5eed, nullptr, found, 64, &n) == BCIR_MV_OK);
      if (n) {
        std::fprintf(stderr, "finding: MV%d message %d\n", found[0].law, found[0].message);
        if (std::getenv("FUZZ_MOVEMENT_DUMP")) dump(in);
        violated("a fitted transform of a race-free module draws no finding");
      }
      tally.lawful++;
      if (!d.edges.empty()) {
        d.edges[0].version += 1;
        HOLD(bcir_mv_verify(&in.m, &in.s, &mp.m, &d.plan, 0x5eed, nullptr, found, 64, &n) == BCIR_MV_OK && n >= 1);
      }
    }
  }
  if (cur.next() % 4 == 0) planner(in, counting.fail_at ? &al : nullptr);
  HOLD(counting.live == 0);
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) {
        std::fprintf(stderr, "fuzz_movement: cannot read %s\n", argv[k]);
        return 2;
      }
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
      for (size_t j = 0; j < 200; j++) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_movement: %zu inputs; %zu transforms (%zu moves, %zu remats, %zu compressed, %zu evicted), %zu "
              "fitted, %zu held lawful by the laws; %zu refused by name, %zu invalid; %zu plans; %zu refused an "
              "allocation\n",
              tally.inputs, tally.transforms, tally.moves, tally.remats, tally.compressed, tally.evicted, tally.fitted,
              tally.lawful, tally.refused, tally.invalid, tally.plans, tally.nomem);
  bool every = tally.transforms && tally.moves && tally.remats && tally.compressed && tally.evicted && tally.lawful &&
               tally.refused && tally.plans && tally.nomem;
  if (argc == 1 && !every) {
    std::printf("fuzz_movement: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
