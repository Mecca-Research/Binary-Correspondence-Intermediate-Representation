//===- fuzz_regions.cpp - the typed regions' facade, under libFuzzer or replayed -----------------------------===//
//
// PORT-6 (bcir_regions.h). The input's octets decode to a small module -- one to three phases of up to six claims
// over resources 1..6 (some absent, some of no element) and FIFOs 20..25, each claim of any lane, stride class and
// hazard, now and then dynamic or volatile, a stream (ports of one or two phases, rates 0..3, initial tokens, a
// latency) or a 2-D nest (extents 1..4, offsets and strides that alias and now and then leave the resource) -- an
// offer and Theta for the floors, a forgery, and on request an allocation the allocator refuses. This file reads what
// the oracle's `regions.py` and `polyhedral.py` define, with code of its own, and what must hold, whatever the octets:
//
//   - the status is one of the facade's, NOMEM only where an allocation was refused, nothing written on a refusal,
//     and nothing the allocator gave still live on return;
//   - the graph partitions the module: its regions' claims, in order, are the module's in flatten order, each region
//     inside one phase; a claim that declares a nest and no stream stands alone, a nest or opaque with the refusal
//     `nest` exactly where this file's bounds check refuses its maps; a stream claim is in a dataflow region or an
//     opaque one naming a dataflow refusal; every other claim is affine exactly where this file's predicate admits
//     it, and an opaque one names the first refusal that predicate meets;
//   - an affine region's maps are its claims' operands, its dependences every earlier writer (or reader) against
//     every later one; a nest's dependences and legality are what an enumeration of every pair of its instances
//     finds; a timed region's actors each move one token a phase and declare a latency;
//   - every region verifies clean against its module, and a forgery of it (another phase, another kind, an unknown
//     refusal, a claim of another region) does not;
//   - the floors: each region's floor is its claims' floors summed, each iteration floor its firings times its
//     actors' floors, the module's the regions' sum, and a claim's floor no candidate's coupled cost undercuts;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_regions` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "bcir_regions.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_regions: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond) \
  do {             \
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
  int64_t pick(int64_t lo, int64_t hi) { return lo + static_cast<int64_t>(next() % static_cast<uint64_t>(hi - lo + 1)); }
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

// --- the module ---------------------------------------------------------------------------------------------------

struct Claim {
  bcir_rg_claim c{};
  std::vector<int64_t> reads, writes;
  std::vector<std::vector<int64_t>> rates;  // consume ports' then produce ports'
  std::vector<int64_t> consume_rids, produce_rids;
  std::vector<bcir_df_port> ports;
  std::vector<bcir_df_initial> initial;
  std::vector<bcir_rg_nest_map> maps;
};

struct Module {
  std::vector<bcir_rg_resource> resources;
  std::vector<int64_t> phase_ids;
  std::vector<std::vector<Claim>> claims;
  std::vector<std::vector<bcir_rg_claim>> views;
  std::vector<bcir_rg_phase> phases;
  bcir_rg_module m{};
  std::vector<const bcir_rg_claim *> flat;
  std::vector<int64_t> phase_of;  // the flat claim's phase id

  const bcir_rg_module *build() {
    views.assign(claims.size(), {});
    phases.clear();
    flat.clear();
    phase_of.clear();
    for (size_t p = 0; p < claims.size(); p++) {
      for (Claim &x : claims[p]) {
        x.ports.clear();
        for (size_t k = 0; k < x.consume_rids.size(); k++)
          x.ports.push_back({x.consume_rids[k], x.rates[k].data(), x.rates[k].size()});
        for (size_t k = 0; k < x.produce_rids.size(); k++) {
          const std::vector<int64_t> &r = x.rates[x.consume_rids.size() + k];
          x.ports.push_back({x.produce_rids[k], r.data(), r.size()});
        }
        bcir_rg_claim c = x.c;
        c.reads = x.reads.data(), c.n_reads = x.reads.size();
        c.writes = x.writes.data(), c.n_writes = x.writes.size();
        c.consume = x.ports.data(), c.n_consume = x.consume_rids.size();
        c.produce = x.ports.data() + x.consume_rids.size(), c.n_produce = x.produce_rids.size();
        c.initial = x.initial.data(), c.n_initial = x.initial.size();
        c.maps = x.maps.data(), c.n_maps = x.maps.size();
        views[p].push_back(c);
      }
    }
    for (size_t p = 0; p < claims.size(); p++) {
      phases.push_back({phase_ids[p], views[p].data(), views[p].size()});
      for (const bcir_rg_claim &c : views[p]) flat.push_back(&c), phase_of.push_back(phase_ids[p]);
    }
    m = {phases.data(), phases.size(), resources.data(), resources.size()};
    return &m;
  }
  const int64_t *count(int64_t rid) const {
    for (const bcir_rg_resource &r : resources)
      if (r.rid == rid) return &r.count;
    return nullptr;
  }
};

void decode(Cursor &in, Module &m) {
  for (int64_t rid = 1; rid <= 6; rid++)
    if (in.next() % 8) m.resources.push_back({rid, in.next() % 6 ? in.pick(1, 64) : 0});
  for (int64_t rid = 20; rid <= 25; rid++) m.resources.push_back({rid, 64});
  int64_t id = 1;
  size_t np = static_cast<size_t>(in.pick(1, 3));
  for (size_t p = 0; p < np; p++) {
    m.phase_ids.push_back(static_cast<int64_t>(10 * p + in.pick(0, 9)));
    m.claims.emplace_back();
    size_t nc = static_cast<size_t>(in.pick(0, 6));
    for (size_t k = 0; k < nc; k++) {
      Claim x;
      bcir_rg_claim &c = x.c;
      c.id = id++;
      uint8_t shape = in.next();
      bool tame = shape % 3 != 0;  // most claims plain unit or strided loads, the rest anything at all
      c.lane = tame ? BCIR_RG_LANE_U : static_cast<int32_t>(in.pick(0, 5));
      c.stride_class = tame ? static_cast<int32_t>(in.pick(0, 2)) : static_cast<int32_t>(in.pick(0, 5));
      c.hazard = tame ? 0 : static_cast<int32_t>(in.pick(0, 2));
      c.dynamic = !tame && in.next() % 5 == 0;
      c.volatile_ = !tame && in.next() % 5 == 0;
      c.count = in.pick(-1, 20), c.stride_k = in.pick(0, 4), c.offset = in.pick(-1, 30);
      for (int64_t j = in.pick(0, 2); j > 0; j--) x.reads.push_back(in.pick(1, 7));
      for (int64_t j = in.pick(0, 1); j > 0; j--) x.writes.push_back(in.pick(1, 7));
      uint8_t extra = in.next() % 9;
      if (extra == 1 || extra == 2) {  // a stream over the FIFOs
        c.has_stream = 1;
        int64_t phases = in.pick(1, 2);
        for (int64_t j = in.pick(0, 2); j > 0; j--) {
          int64_t fifo = in.pick(20, 25);
          x.reads.push_back(fifo);
          x.consume_rids.push_back(fifo);
        }
        for (int64_t j = in.pick(0, 2); j > 0; j--) {
          int64_t fifo = in.pick(20, 25);
          x.writes.push_back(fifo);
          x.produce_rids.push_back(fifo);
        }
        for (size_t j = 0; j < x.consume_rids.size() + x.produce_rids.size(); j++) {
          std::vector<int64_t> r;
          int64_t n = in.next() % 9 ? phases : phases + 1;  // now and then ports disagreeing on phases
          for (int64_t q = 0; q < n; q++) r.push_back(in.next() % 4 ? 1 : in.pick(0, 3));
          x.rates.push_back(r);
        }
        if (!x.produce_rids.empty() && in.next() % 2) x.initial.push_back({x.produce_rids[0], in.pick(0, 3)});
        c.latency = in.next() % 4 ? in.pick(1, 9) : 0;
      } else if (extra == 3 || extra == 4) {  // a 2-D nest over its operands
        c.has_nest = 1;
        c.rows = in.pick(1, 4), c.cols = in.pick(1, 4);
        size_t n = x.reads.size() + x.writes.size() + (in.next() % 10 == 0 ? 1 : 0);
        for (size_t j = 0; j < n; j++) {
          int64_t rid = j < x.reads.size() ? x.reads[j] : j - x.reads.size() < x.writes.size() ? x.writes[j - x.reads.size()] : 1;
          if (in.next() % 12 == 0) rid = in.pick(1, 7);
          bcir_rg_nest_map e{};
          e.rid = rid, e.row_stride = in.pick(-3, 4), e.col_stride = in.pick(-2, 3);
          int64_t low = std::min<int64_t>(0, e.row_stride * (c.rows - 1)) + std::min<int64_t>(0, e.col_stride * (c.cols - 1));
          e.offset = -low + in.pick(-1, 6);
          x.maps.push_back(e);
        }
      }
      m.claims.back().push_back(std::move(x));
      if (extra == 5 && k + 1 < nc) {  // a ring of two actors over two FIFOs: balanced, live with a token on it
        int64_t f1 = in.pick(20, 22), f2 = f1 + 3, up = in.pick(1, 2), down = in.next() % 4 ? up : in.pick(1, 3);
        for (int side = 0; side < 2; side++) {
          Claim y;
          y.c.id = id++, y.c.count = 4, y.c.stride_k = 1, y.c.stride_class = BCIR_RG_UNIT, y.c.has_stream = 1;
          y.c.latency = in.next() % 5 ? in.pick(1, 9) : 0;
          int64_t in_fifo = side ? f1 : f2, out_fifo = side ? f2 : f1;
          y.reads = {in_fifo}, y.writes = {out_fifo};
          y.consume_rids = {in_fifo}, y.produce_rids = {out_fifo};
          y.rates = {{side ? up : 1}, {side ? 1 : down}};  // f1 carries down per A firing, up per B firing
          if (!side) y.initial.push_back({out_fifo, in.pick(0, 3)});
          m.claims.back().push_back(std::move(y));
        }
        k++;
      }
    }
  }
}

// --- the oracle's definitions, in code of this file's own ----------------------------------------------------------

int32_t affine_reason(const bcir_rg_claim &c, const Module &m) {
  if (c.dynamic) return BCIR_RG_DYNAMIC;
  if (c.volatile_) return BCIR_RG_VOLATILE;
  if (c.hazard == BCIR_RG_BARRIERED) return BCIR_RG_FENCE;
  if (c.hazard == BCIR_RG_ATOMIC || c.lane == BCIR_RG_LANE_A) return BCIR_RG_REF_ATOMIC;
  if (c.lane == BCIR_RG_LANE_GGG || c.stride_class == BCIR_RG_RANDOM) return BCIR_RG_SPARSE;
  if (c.stride_class == BCIR_RG_CACHELINE || c.lane == BCIR_RG_LANE_UX) return BCIR_RG_CACHELINE_INDEXED;
  if (c.stride_class == BCIR_RG_TILE || c.lane == BCIR_RG_LANE_T) return BCIR_RG_REF_TILE;
  if (c.lane != BCIR_RG_LANE_U) return BCIR_RG_REF_LANE;
  if (c.count < 1 || c.stride_k < 1 || c.offset < 0) return BCIR_RG_COUNT;
  std::vector<int64_t> ops(c.reads, c.reads + c.n_reads);
  ops.insert(ops.end(), c.writes, c.writes + c.n_writes);
  for (int64_t rid : ops) {
    const int64_t *n = m.count(rid);
    if (!n || (*n && c.offset + (c.count - 1) * c.stride_k >= *n)) return BCIR_RG_EXTENT;
  }
  return 0;
}

// Every address an operand's map touches stays inside its resource (the extents are small: enumerated).
bool nest_admitted(const bcir_rg_claim &c, const Module &m) {
  if (c.n_maps != c.n_reads + c.n_writes) return false;
  for (size_t k = 0; k < c.n_maps; k++) {
    int64_t rid = k < c.n_reads ? c.reads[k] : c.writes[k - c.n_reads];
    const int64_t *n = m.count(rid);
    if (c.maps[k].rid != rid || !n) return false;
    for (int64_t i = 0; i < c.rows; i++)
      for (int64_t j = 0; j < c.cols; j++) {
        int64_t a = c.maps[k].offset + c.maps[k].row_stride * i + c.maps[k].col_stride * j;
        if (a < 0 || a >= *n) return false;
      }
  }
  return true;
}

using Dep = std::tuple<int64_t, int64_t, int64_t, int32_t>;  // (di, dj, rid, kind)

// Every pair of instances, P before Q, touching one address of one resource, one of them writing.
std::set<Dep> nest_enumerated(const bcir_rg_claim &c) {
  std::set<Dep> out;
  for (int64_t i = 0; i < c.rows; i++)
    for (int64_t j = 0; j < c.cols; j++)
      for (int64_t i2 = 0; i2 < c.rows; i2++)
        for (int64_t j2 = 0; j2 < c.cols; j2++) {
          if (std::make_pair(i2, j2) <= std::make_pair(i, j)) continue;
          for (size_t a = 0; a < c.n_maps; a++)
            for (size_t b = 0; b < c.n_maps; b++) {
              const bcir_rg_nest_map &x = c.maps[a], &y = c.maps[b];
              bool wa = a >= c.n_reads, wb = b >= c.n_reads;
              if (x.rid != y.rid || (!wa && !wb)) continue;
              if (x.offset + x.row_stride * i + x.col_stride * j != y.offset + y.row_stride * i2 + y.col_stride * j2) continue;
              out.insert({i2 - i, j2 - j, x.rid, wa && !wb ? 0 : !wa ? 1 : 2});
            }
        }
  return out;
}

bool reads(const bcir_rg_claim &c, int64_t rid) { return std::find(c.reads, c.reads + c.n_reads, rid) != c.reads + c.n_reads; }
bool writes(const bcir_rg_claim &c, int64_t rid) { return std::find(c.writes, c.writes + c.n_writes, rid) != c.writes + c.n_writes; }

struct Tally {
  size_t inputs = 0, regions[5] = {}, refusals[BCIR_RG_REFUSALS] = {}, forged = 0, floors = 0, nomem = 0, refused = 0;
} tally;

// --- one input ----------------------------------------------------------------------------------------------------

int one_input(const uint8_t *data, size_t size) {
  Cursor in{data, size};
  Module m;
  decode(in, m);
  const bcir_rg_module *mv = m.build();
  uint8_t mode = in.next();
  tally.inputs++;

  Counting counting;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  std::vector<bcir_rg_region> regions(64);
  std::vector<int64_t> claims(64, -7);
  std::vector<bcir_rg_map> maps(256);
  std::vector<bcir_rg_dependence> deps(1024);
  std::vector<bcir_rg_nest_dep> nest(1024);
  std::vector<bcir_rg_firing> firings(64);
  bcir_rg_graph g{regions.data(), 0, regions.size(), claims.data(), 0, claims.size(), maps.data(), 0, maps.size(),
                  deps.data(), 0, deps.size(), nest.data(), 0, nest.size(), firings.data(), 0, firings.size()};
  if (mode % 7 == 0) {  // an allocation refused: the n-th of a run that makes them
    Counting probe;
    bcir_host_allocator p{&probe, count_alloc, count_realloc, count_free};
    bcir_rg_graph scratch = g;
    bcir_rg_graph_of(mv, &p, &scratch);
    HOLD(probe.live == 0);
    if (probe.attempts) counting.fail_at = 1 + in.next() % probe.attempts;
    std::fill(claims.begin(), claims.end(), -7);  // the probe wrote the same buffers
  }
  bcir_rg_status s = bcir_rg_graph_of(mv, &al, &g);
  HOLD(counting.live == 0);
  if (s == BCIR_RG_ERR_NOMEM) {
    HOLD(counting.fail_at != 0 && g.n_regions == 0 && claims[0] == -7);
    tally.nomem++;
    return 0;
  }
  HOLD(s == BCIR_RG_OK);  // a well-formed module is always partitioned (its buffers are large enough)

  // the partition: the regions' claims, in order, are the module's in flatten order, each region inside its phase
  size_t at = 0;
  for (size_t r = 0; r < g.n_regions; r++) {
    const bcir_rg_region &reg = g.regions[r];
    HOLD(reg.n_claims > 0 && reg.kind >= 0 && reg.kind <= BCIR_RG_OPAQUE);
    tally.regions[reg.kind]++;
    if (reg.refusal >= 0 && reg.refusal < BCIR_RG_REFUSALS) tally.refusals[reg.refusal]++;
    for (size_t k = 0; k < reg.n_claims; k++, at++) {
      HOLD(at < m.flat.size() && g.claims[reg.claim_first + k] == m.flat[at]->id);
      HOLD(m.phase_of[at] == reg.phase_id);
    }
    const bcir_rg_claim &first = *m.flat[at - reg.n_claims];
    bool nest_claim = first.has_nest && !first.has_stream;
    if (nest_claim || reg.kind == BCIR_RG_NEST || reg.refusal == BCIR_RG_REF_NEST) {
      HOLD(reg.n_claims == 1 && nest_claim);
      HOLD((reg.kind == BCIR_RG_NEST) == nest_admitted(first, m));
      HOLD(reg.kind == BCIR_RG_NEST || (reg.kind == BCIR_RG_OPAQUE && reg.refusal == BCIR_RG_REF_NEST));
    }
    for (size_t k = 0; k < reg.n_claims; k++) {
      const bcir_rg_claim &c = *m.flat[at - reg.n_claims + k];
      if (c.has_stream) {
        HOLD(reg.kind == BCIR_RG_SDF || reg.kind == BCIR_RG_TIMED ||
             (reg.kind == BCIR_RG_OPAQUE && reg.refusal >= BCIR_RG_RATE && reg.refusal <= BCIR_RG_BUDGET));
      } else if (!c.has_nest) {
        int32_t why = affine_reason(c, m);
        HOLD((reg.kind == BCIR_RG_AFFINE) == (why == 0));
        if (k == 0 && reg.kind == BCIR_RG_OPAQUE) HOLD(reg.refusal == why);
      }
    }
    if (reg.kind == BCIR_RG_AFFINE) {
      // the maps: each claim's operands, reads then writes, unit steps for the scalar and unit classes
      size_t mk = 0;
      for (size_t k = 0; k < reg.n_claims; k++) {
        const bcir_rg_claim &c = *m.flat[at - reg.n_claims + k];
        int64_t step = c.stride_class == BCIR_RG_STRIDED ? c.stride_k : 1;
        for (size_t o = 0; o < c.n_reads + c.n_writes; o++, mk++) {
          const bcir_rg_map &e = g.maps[reg.map_first + mk];
          HOLD(mk < reg.n_maps && e.claim == c.id && e.mode == (o >= c.n_reads ? 1 : 0) && e.offset == c.offset &&
               e.stride == step && e.count == c.count);
          HOLD(e.rid == (o < c.n_reads ? c.reads[o] : c.writes[o - c.n_reads]));
        }
      }
      HOLD(mk == reg.n_maps);
      // the dependences: as many as the pairs and operands that make one
      size_t want = 0;
      for (size_t a = 0; a < reg.n_claims; a++)
        for (size_t b = a + 1; b < reg.n_claims; b++) {
          const bcir_rg_claim &e = *m.flat[at - reg.n_claims + a], &l = *m.flat[at - reg.n_claims + b];
          for (size_t w = 0; w < e.n_writes; w++) want += reads(l, e.writes[w]) + writes(l, e.writes[w]);
          for (size_t q = 0; q < e.n_reads; q++) want += writes(l, e.reads[q]) && !writes(e, e.reads[q]);
        }
      HOLD(want == reg.n_deps);
      for (size_t k = 0; k < reg.n_deps; k++) {
        const bcir_rg_dependence &d = g.deps[reg.dep_first + k];
        const bcir_rg_claim *pc = nullptr, *cc = nullptr;
        for (size_t j = 0; j < reg.n_claims; j++) {
          const bcir_rg_claim *c = m.flat[at - reg.n_claims + j];
          if (c->id == d.producer) pc = c;
          if (c->id == d.consumer) cc = c;
        }
        HOLD(pc && cc && pc->id < cc->id && d.distance == cc->offset - pc->offset);
      }
    } else if (reg.kind == BCIR_RG_NEST) {
      std::set<Dep> found;
      for (size_t k = 0; k < reg.n_nest; k++) {
        const bcir_rg_nest_dep &d = g.nest[reg.nest_first + k];
        found.insert({d.di, d.dj, d.rid, d.kind});
      }
      std::set<Dep> want = nest_enumerated(first);
      HOLD(found == want && found.size() == reg.n_nest);  // distinct
      bool ic = true, tl = true, op = true, ip = true;
      for (const Dep &d : want) {
        int64_t di = std::get<0>(d), dj = std::get<1>(d);
        ic = ic && dj >= 0, tl = tl && dj >= 0, op = op && di == 0, ip = ip && !(di == 0 && dj > 0);
      }
      HOLD(reg.interchange == ic && reg.tiling == tl && reg.outer_parallel == op && reg.inner_parallel == ip);
    } else if (reg.kind == BCIR_RG_TIMED) {
      HOLD(reg.has_model && reg.cycle_den > 0 && reg.cycle_num > 0);
      for (size_t k = 0; k < reg.n_claims; k++) {
        const bcir_rg_claim &c = *m.flat[at - reg.n_claims + k];
        HOLD(c.latency > 0);
        for (size_t q = 0; q < c.n_consume + c.n_produce; q++) {
          const bcir_df_port &port = q < c.n_consume ? c.consume[q] : c.produce[q - c.n_consume];
          HOLD(port.n_rates == 1 && port.rates[0] == 1);
        }
      }
    }
    if (reg.kind == BCIR_RG_SDF || reg.kind == BCIR_RG_TIMED) {
      HOLD(reg.has_model && reg.n_firings == reg.n_claims);
      for (size_t k = 0; k < reg.n_firings; k++)
        HOLD(g.firings[reg.firing_first + k].actor == g.claims[reg.claim_first + k] &&
             g.firings[reg.firing_first + k].firings >= 1);
    }
  }
  HOLD(at == m.flat.size());

  // every region verifies clean; a forgery of it does not
  for (size_t r = 0; r < g.n_regions; r++) {
    uint32_t mask = 99;
    HOLD(bcir_rg_verify(mv, &g.regions[r], &g, nullptr, &mask) == BCIR_RG_OK && mask == 0);
    bcir_rg_region forged = g.regions[r];
    bcir_rg_graph gx = g;
    std::vector<int64_t> ext(claims.begin(), claims.begin() + static_cast<std::ptrdiff_t>(g.n_claims));
    bool lawful = false;  // a forgery the oracle's laws hold too
    switch (in.next() % 4) {
      case 0: forged.phase_id += 1000; break;
      case 1:
        forged.kind = (forged.kind + 1 + static_cast<int32_t>(in.next() % 4)) % 5;
        // an affine run of claims that name no operand is, called opaque, an opaque run that needs no refusal
        lawful = forged.kind == BCIR_RG_OPAQUE && g.regions[r].kind == BCIR_RG_AFFINE && g.regions[r].n_maps == 0;
        break;
      case 2: forged.refusal = BCIR_RG_REFUSALS + 3; break;
      default:
        if (g.n_regions > 1 && g.regions[r].kind != BCIR_RG_OPAQUE) {  // its claims, then the next region's first
          forged.claim_first = ext.size();
          for (size_t k = 0; k < g.regions[r].n_claims; k++) ext.push_back(claims[g.regions[r].claim_first + k]);
          ext.push_back(claims[g.regions[(r + 1) % g.n_regions].claim_first]);
          forged.n_claims = g.regions[r].n_claims + 1;
          gx.claims = ext.data(), gx.n_claims = ext.size(), gx.cap_claims = ext.size();
          // (an opaque region takes any claim the laws allow it, so it is forged with an unknown refusal instead); an
          // affine claim that names no operand joins an affine region lawfully, whatever region recognition put it in
          size_t next = 0;
          while (m.flat[next]->id != ext.back()) next++;
          const bcir_rg_claim &joined = *m.flat[next];
          lawful = g.regions[r].kind == BCIR_RG_AFFINE && joined.n_reads + joined.n_writes == 0 &&
                   affine_reason(joined, m) == 0 && m.phase_of[next] == g.regions[r].phase_id;
        } else {
          forged.refusal = -1;
        }
        break;
    }
    HOLD(bcir_rg_verify(mv, &forged, &gx, nullptr, &mask) == BCIR_RG_OK && (lawful || mask != 0));
    tally.forged++;
  }

  // the floors over an offer of one to three candidates a claim
  std::vector<std::vector<bcir_rg_candidate>> cands(m.flat.size());
  std::vector<std::vector<int64_t>> cand_reads;
  cand_reads.reserve(m.flat.size() * 3);
  std::vector<bcir_rg_offer> offer;
  for (auto &list : cands) {
    for (int64_t k = in.pick(1, 3); k > 0; k--) {
      bcir_rg_candidate c{};
      for (int64_t &b : c.base) b = in.pick(-2, 50);
      c.width = in.next() % 3 == 0 ? 1 : in.next() % 2 ? 8 : 16;
      cand_reads.push_back({in.pick(1, 7)});
      c.reads = cand_reads.back().data(), c.n_reads = 1;
      list.push_back(c);
    }
    offer.push_back({list.data(), list.size()});
  }
  std::vector<int64_t> w(m.phases.size() * BCIR_RG_AXES);
  for (int64_t &x : w) x = in.pick(0, 9);
  int64_t thermal = in.next() % 2 ? 70 : 10;
  std::vector<int64_t> cf(m.flat.size(), -7), rf(g.n_regions, -7), itf(g.n_regions, -7);
  int64_t total = -7;
  s = bcir_rg_floors(mv, &g, offer.data(), reinterpret_cast<const int64_t(*)[BCIR_RG_AXES]>(w.data()), thermal, nullptr,
                     cf.data(), rf.data(), itf.data(), &total);
  HOLD(s == BCIR_RG_OK);
  int64_t sum = 0;
  for (size_t r = 0; r < g.n_regions; r++) {
    const bcir_rg_region &reg = g.regions[r];
    size_t first = 0;
    while (m.flat[first]->id != g.claims[reg.claim_first]) first++;
    int64_t want = 0, per = 0;
    for (size_t k = 0; k < reg.n_claims; k++) want += cf[first + k];  // each claim's floor under its own phase
    for (size_t k = 0; k < reg.n_firings; k++) per += g.firings[reg.firing_first + k].firings * cf[first + k];
    HOLD(rf[r] == want && itf[r] == (reg.kind == BCIR_RG_SDF || reg.kind == BCIR_RG_TIMED ? per : 0));
    sum += want;
  }
  HOLD(total == sum);
  // a claim's floor lies between its candidates' cheapest costs with the memory discount taken and refused (the
  // thermal and power penalty is no choice: Theta and the width impose it)
  for (size_t i = 0; i < m.flat.size(); i++) {
    size_t p = 0;
    while (m.phase_ids[p] != m.phase_of[i]) p++;
    int64_t lowest = INT64_MAX, highest = INT64_MAX;
    for (const bcir_rg_candidate &c : cands[i]) {
      int64_t lo = 0, hi = 0;
      for (size_t d = 0; d < BCIR_RG_AXES; d++) {
        int64_t f = (d == 5 || d == 6) && thermal >= 60 && c.width >= 16 ? 320 : 256;
        int64_t a = (c.base[d] * f) >> 8, b = d == 1 ? (c.base[d] * 192) >> 8 : a;
        lo += std::min(a, b) * w[p * BCIR_RG_AXES + d];
        hi += std::max(a, b) * w[p * BCIR_RG_AXES + d];
      }
      lowest = std::min(lowest, lo), highest = std::min(highest, hi);
    }
    HOLD(lowest <= cf[i] && cf[i] <= highest);
  }
  tally.floors++;

  // determinism
  std::vector<bcir_rg_region> regions2(64);
  std::vector<int64_t> claims2(64);
  std::vector<bcir_rg_map> maps2(256);
  std::vector<bcir_rg_dependence> deps2(1024);
  std::vector<bcir_rg_nest_dep> nest2(1024);
  std::vector<bcir_rg_firing> firings2(64);
  bcir_rg_graph g2{regions2.data(), 0, 64, claims2.data(), 0, 64, maps2.data(), 0, 256, deps2.data(), 0, 1024,
                   nest2.data(), 0, 1024, firings2.data(), 0, 64};
  HOLD(bcir_rg_graph_of(mv, nullptr, &g2) == BCIR_RG_OK && g2.n_regions == g.n_regions && g2.n_maps == g.n_maps &&
       g2.n_deps == g.n_deps && g2.n_nest == g.n_nest && g2.n_firings == g.n_firings);
  for (size_t r = 0; r < g.n_regions; r++)
    HOLD(regions2[r].kind == regions[r].kind && regions2[r].refusal == regions[r].refusal &&
         regions2[r].cycle_num == regions[r].cycle_num && regions2[r].cycle_den == regions[r].cycle_den &&
         regions2[r].interchange == regions[r].interchange && regions2[r].tiling == regions[r].tiling);
  for (size_t k = 0; k < g.n_firings; k++) HOLD(firings2[k].firings == firings[k].firings);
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
        std::fprintf(stderr, "fuzz_regions: cannot read %s\n", argv[k]);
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
      size_t len = 0;
      for (size_t j = 0; j < 400; j++) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if (j == 0) len = 16 + state % 380;
        else if (j <= len) bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_regions: %zu inputs; regions affine %zu, sdf %zu, timed %zu, nest %zu, opaque %zu; %zu forgeries "
              "caught; %zu floors; %zu an allocation refused\n",
              tally.inputs, tally.regions[BCIR_RG_AFFINE], tally.regions[BCIR_RG_SDF], tally.regions[BCIR_RG_TIMED],
              tally.regions[BCIR_RG_NEST], tally.regions[BCIR_RG_OPAQUE], tally.forged, tally.floors, tally.nomem);
  size_t named = 0;
  for (int r = 1; r < BCIR_RG_REFUSALS; r++) named += tally.refusals[r] != 0;
  std::printf("fuzz_regions: %zu of the oracle's refusals met\n", named);
  if (argc == 1 && (!tally.regions[BCIR_RG_AFFINE] || !tally.regions[BCIR_RG_SDF] || !tally.regions[BCIR_RG_TIMED] ||
                    !tally.regions[BCIR_RG_NEST] || !tally.regions[BCIR_RG_OPAQUE] || !tally.nomem || named < 12)) {
    std::printf("fuzz_regions: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
