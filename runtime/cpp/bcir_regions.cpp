//===- bcir_regions.cpp - typed regions over the claim DAG (the C++ twin of bcir/kbcir/regions.py) ---===//
//
// PORT-6 (bcir_regions.h). `region_graph`, `verify_region` and the floors step for step, with the depth-two nest model
// of `polyhedral.py` they read. Recognition is the oracle's walk: each claim is a nest (or a nest the model refuses), a
// dataflow actor, or affine (or the affine refusal it meets first, in the oracle's order), and a run closes where the
// kind changes or a nest stands alone. A dataflow run is modelled by this library's own dataflow solver
// (bcir_dataflow.h), called once to learn its sizes and once to fill them; its refusal is the oracle's by name, and
// the run is timed where every port moves one token in one phase and every actor declares a latency.
//
// The nest model solves each source instance's address against every target map exactly, as the oracle does, and
// keeps the distinct distances in a bitmap a resource, a kind and a distance a bit, read back in the oracle's sorted
// order (the distance, then the resource, then the kind's name). A map is checked against its resource with checked
// arithmetic: a bound past 64 bits is past the resource, as the oracle's unbounded integers find it. The floors are
// `claim_floor`'s Q8 coupling and dot product, checked, and summed. The containers draw from one arena over the
// caller's allocator (bcir_solver.hpp); nothing outlives a call.
//===----------------------------------------------------------------------===//
#include "bcir_regions.h"
#include "bcir_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <new>
#include <utility>

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;

struct Failure {
  bcir_rg_status status;
};
[[noreturn]] void fail(bcir_rg_status s) { throw Failure{s}; }

int64_t add64(int64_t a, int64_t b) {
  int64_t out = 0;
  if (__builtin_add_overflow(a, b, &out)) fail(BCIR_RG_ERR_RANGE);
  return out;
}
int64_t mul64(int64_t a, int64_t b) {
  int64_t out = 0;
  if (__builtin_mul_overflow(a, b, &out)) fail(BCIR_RG_ERR_RANGE);
  return out;
}

constexpr int32_t kAffine = BCIR_RG_AFFINE, kSdf = BCIR_RG_SDF, kTimed = BCIR_RG_TIMED, kNest = BCIR_RG_NEST,
                  kOpaque = BCIR_RG_OPAQUE;
constexpr int32_t kDataflow = 99;  // a run of stream claims, sdf or timed once modelled

// --- the module, checked and indexed -----------------------------------------------------------------------------

struct Where {
  size_t phase, claim;
};

struct Module {
  explicit Module(std::pmr::memory_resource *m) : resources(m), phases(m), claims(m), flat(m) {}
  const bcir_rg_module *src = nullptr;
  pvec<std::pair<int64_t, int64_t>> resources;  // (rid, count), sorted
  pvec<std::pair<int64_t, size_t>> phases;      // (id, position), sorted
  pvec<std::pair<int64_t, Where>> claims;       // (id, where), sorted
  pvec<const bcir_rg_claim *> flat;             // the flatten order

  const int64_t *resource(int64_t rid) const {
    auto it = std::lower_bound(resources.begin(), resources.end(), std::make_pair(rid, INT64_MIN));
    return it != resources.end() && it->first == rid ? &it->second : nullptr;
  }
  const size_t *phase(int64_t id) const {
    auto it = std::lower_bound(phases.begin(), phases.end(), id,
                               [](const std::pair<int64_t, size_t> &e, int64_t k) { return e.first < k; });
    return it != phases.end() && it->first == id ? &it->second : nullptr;
  }
  const Where *claim(int64_t id) const {
    auto it = std::lower_bound(claims.begin(), claims.end(), id,
                               [](const std::pair<int64_t, Where> &e, int64_t k) { return e.first < k; });
    return it != claims.end() && it->first == id ? &it->second : nullptr;
  }
  size_t flat_index(const Where &w) const {
    size_t at = 0;
    for (size_t p = 0; p < w.phase; p++) at += src->phases[p].n_claims;
    return at + w.claim;
  }
};

bool ports_ok(const bcir_df_port *ports, size_t n) {
  if (n && !ports) return false;
  for (size_t k = 0; k < n; k++)
    if (ports[k].n_rates && !ports[k].rates) return false;
  return true;
}

bool claim_ok(const bcir_rg_claim &c) {
  if ((c.n_reads && !c.reads) || (c.n_writes && !c.writes)) return false;
  if (c.lane < BCIR_RG_LANE_U || c.lane > BCIR_RG_LANE_H) return false;
  if (c.stride_class < BCIR_RG_SCALAR || c.stride_class > BCIR_RG_RANDOM) return false;
  if (c.hazard < BCIR_RG_UNIQUE || c.hazard > BCIR_RG_BARRIERED) return false;
  if (c.has_stream &&
      (!ports_ok(c.consume, c.n_consume) || !ports_ok(c.produce, c.n_produce) || (c.n_initial && !c.initial)))
    return false;
  if (c.has_nest && c.n_maps && !c.maps) return false;
  return true;
}

// Every list where its count says, every enumerated field inside its model, and a resource, a phase and a claim id
// each once: the module the oracle's dictionaries hold.
void load(const bcir_rg_module *m, Module &out) {
  if (!m || (m->n_phases && !m->phases) || (m->n_resources && !m->resources)) fail(BCIR_RG_ERR_INVALID);
  out.src = m;
  for (size_t r = 0; r < m->n_resources; r++) {
    if (m->resources[r].count < 0) fail(BCIR_RG_ERR_INVALID);
    out.resources.push_back({m->resources[r].rid, m->resources[r].count});
  }
  for (size_t p = 0; p < m->n_phases; p++) {
    const bcir_rg_phase &ph = m->phases[p];
    if (ph.n_claims && !ph.claims) fail(BCIR_RG_ERR_INVALID);
    out.phases.push_back({ph.id, p});
    for (size_t k = 0; k < ph.n_claims; k++) {
      if (!claim_ok(ph.claims[k])) fail(BCIR_RG_ERR_INVALID);
      out.claims.push_back({ph.claims[k].id, Where{p, k}});
      out.flat.push_back(&ph.claims[k]);
    }
  }
  auto by_key = [](const auto &a, const auto &b) { return a.first < b.first; };
  auto same_key = [](const auto &a, const auto &b) { return a.first == b.first; };
  std::sort(out.resources.begin(), out.resources.end());
  std::sort(out.phases.begin(), out.phases.end(), by_key);
  std::sort(out.claims.begin(), out.claims.end(), by_key);
  if (std::adjacent_find(out.resources.begin(), out.resources.end(), same_key) != out.resources.end() ||
      std::adjacent_find(out.phases.begin(), out.phases.end(), same_key) != out.phases.end() ||
      std::adjacent_find(out.claims.begin(), out.claims.end(), same_key) != out.claims.end())
    fail(BCIR_RG_ERR_INVALID);
}

// --- the affine conditions ---------------------------------------------------------------------------------------

// `affine_refusal`: why the claim cannot belong to an affine region, in the oracle's order; 0 when it can.
int32_t affine_refusal(const bcir_rg_claim &c, const Module &m) {
  if (c.dynamic) return BCIR_RG_DYNAMIC;
  if (c.volatile_) return BCIR_RG_VOLATILE;
  if (c.hazard == BCIR_RG_BARRIERED) return BCIR_RG_FENCE;
  if (c.hazard == BCIR_RG_ATOMIC || c.lane == BCIR_RG_LANE_A) return BCIR_RG_REF_ATOMIC;
  if (c.lane == BCIR_RG_LANE_GGG || c.stride_class == BCIR_RG_RANDOM) return BCIR_RG_SPARSE;
  if (c.stride_class == BCIR_RG_CACHELINE || c.lane == BCIR_RG_LANE_UX) return BCIR_RG_CACHELINE_INDEXED;
  if (c.stride_class == BCIR_RG_TILE || c.lane == BCIR_RG_LANE_T) return BCIR_RG_REF_TILE;
  if (c.lane != BCIR_RG_LANE_U) return BCIR_RG_REF_LANE;
  if (c.stride_class != BCIR_RG_SCALAR && c.stride_class != BCIR_RG_UNIT && c.stride_class != BCIR_RG_STRIDED)
    return BCIR_RG_REF_STRIDE;
  if (c.count < 1 || c.stride_k < 1 || c.offset < 0) return BCIR_RG_COUNT;
  for (size_t k = 0; k < c.n_reads + c.n_writes; k++) {
    int64_t rid = k < c.n_reads ? c.reads[k] : c.writes[k - c.n_reads];
    const int64_t *count = m.resource(rid);
    if (!count) return BCIR_RG_EXTENT;
    // offset + (count - 1) * stride_k, every term non-negative: one past 64 bits is past any resource
    int64_t last = 0;
    if (*count && (__builtin_mul_overflow(c.count - 1, c.stride_k, &last) ||
                   __builtin_add_overflow(c.offset, last, &last) || last >= *count))
      return BCIR_RG_EXTENT;
  }
  return BCIR_RG_NO_REFUSAL;
}

// `_maps_of`: one map an operand, reads then writes.
void maps_of(const bcir_rg_claim &c, pvec<bcir_rg_map> &out) {
  int64_t stride = c.stride_class == BCIR_RG_SCALAR || c.stride_class == BCIR_RG_UNIT ? 1 : c.stride_k;
  for (size_t k = 0; k < c.n_reads; k++) out.push_back({c.id, c.reads[k], 0, c.offset, stride, c.count});
  for (size_t k = 0; k < c.n_writes; k++) out.push_back({c.id, c.writes[k], 1, c.offset, stride, c.count});
}

bool names(const int64_t *list, size_t n, int64_t rid) { return std::find(list, list + n, rid) != list + n; }

// `_dependences`: every pair of the claims, each later one against every earlier one, as the oracle walks them. A
// distance past 64 bits (two claims the verifier was handed, never two affine ones: their offsets are non-negative)
// is one no region can carry: `exact` is cleared and the list is unequal to every carried one.
void dependences(const pvec<const bcir_rg_claim *> &claims, pvec<bcir_rg_dependence> &out, bool &exact) {
  for (size_t i = 0; i < claims.size(); i++) {
    const bcir_rg_claim &later = *claims[i];
    for (size_t e = 0; e < i; e++) {
      const bcir_rg_claim &earlier = *claims[e];
      int64_t distance = 0;
      if (__builtin_sub_overflow(later.offset, earlier.offset, &distance)) exact = false;
      for (size_t k = 0; k < earlier.n_writes; k++) {
        int64_t rid = earlier.writes[k];
        if (names(later.reads, later.n_reads, rid)) out.push_back({earlier.id, later.id, rid, 0, distance});
        if (names(later.writes, later.n_writes, rid)) out.push_back({earlier.id, later.id, rid, 2, distance});
      }
      for (size_t k = 0; k < earlier.n_reads; k++) {
        int64_t rid = earlier.reads[k];
        if (names(later.writes, later.n_writes, rid) && !names(earlier.writes, earlier.n_writes, rid))
          out.push_back({earlier.id, later.id, rid, 1, distance});
      }
    }
  }
}

// --- the depth-two nest model (`polyhedral.py`) --------------------------------------------------------------------

struct Access {
  int64_t rid;
  int32_t mode;  // 0 read, 1 write
  int64_t offset, rs, cs;
};

struct NestModel {
  explicit NestModel(std::pmr::memory_resource *m) : deps(m) {}
  pvec<bcir_rg_nest_dep> deps;
  int32_t interchange = 1, tiling = 1, outer = 1, inner = 1;
};

// `nest_accesses`: the claim's checked accesses, or false where the oracle raises `NestError`.
bool nest_accesses(const bcir_rg_claim &c, const Module &m, pvec<Access> &out) {
  if (!c.has_nest || c.rows < 1 || c.cols < 1) return false;
  if (c.rows > BCIR_RG_NEST_LIMIT || c.cols > BCIR_RG_NEST_LIMIT || c.rows * c.cols > BCIR_RG_NEST_LIMIT) return false;
  if (c.n_maps != c.n_reads + c.n_writes) return false;
  for (size_t k = 0; k < c.n_maps; k++) {
    bool read = k < c.n_reads;
    int64_t rid = read ? c.reads[k] : c.writes[k - c.n_reads];
    const bcir_rg_nest_map &e = c.maps[k];
    if (e.rid != rid) return false;
    const int64_t *count = m.resource(rid);
    if (!count) return false;
    // low = offset + min(0, rs (R - 1)) + min(0, cs (C - 1)), high likewise with max: a term past 64 bits is past the
    // resource on its own side (the offset cannot bring it back), so the map is refused there
    int64_t row = 0, col = 0, low = 0, high = 0;
    if (__builtin_mul_overflow(e.row_stride, c.rows - 1, &row) || __builtin_mul_overflow(e.col_stride, c.cols - 1, &col))
      return false;
    if (__builtin_add_overflow(e.offset, std::min<int64_t>(0, row), &low) ||
        __builtin_add_overflow(low, std::min<int64_t>(0, col), &low) || low < 0)
      return false;
    if (__builtin_add_overflow(e.offset, std::max<int64_t>(0, row), &high) ||
        __builtin_add_overflow(high, std::max<int64_t>(0, col), &high) || high >= *count)
      return false;
    out.push_back({rid, read ? 0 : 1, e.offset, e.row_stride, e.col_stride});
  }
  return true;
}

// `nest_model`: the distinct dependences, in the oracle's sorted order, and the legality they imply. Kinds by name
// order (anti, flow, output) in the bitmap; the ABI numbers them flow 0, anti 1, output 2.
bool nest_model(const bcir_rg_claim &c, const Module &m, std::pmr::memory_resource *mr, NestModel &out) {
  pvec<Access> acc(mr);
  if (!nest_accesses(c, m, acc)) return false;
  const int64_t rows = c.rows, cols = c.cols, width = 2 * cols - 1;
  // the resources a write touches: only they carry a dependence
  pvec<int64_t> rids(mr);
  for (const Access &a : acc)
    if (a.mode == 1) rids.push_back(a.rid);
  std::sort(rids.begin(), rids.end());
  rids.erase(std::unique(rids.begin(), rids.end()), rids.end());
  const size_t plane = static_cast<size_t>(rows * width);  // di in [0, R), dj in (-C, C)
  pvec<uint8_t> seen(rids.size() * 3 * plane, 0, mr);
  auto mark = [&](size_t r, int name, int64_t di, int64_t dj) {
    seen[(r * 3 + static_cast<size_t>(name)) * plane + static_cast<size_t>(di * width + dj + cols - 1)] = 1;
  };
  for (const Access &s : acc) {
    for (const Access &t : acc) {
      if (s.rid != t.rid || (s.mode == 0 && t.mode == 0)) continue;
      // by name: anti 0 (a read, then a write), flow 1 (a write, then a read), output 2 (two writes)
      int name = s.mode == 0 ? 0 : t.mode == 0 ? 1 : 2;
      size_t r = static_cast<size_t>(std::lower_bound(rids.begin(), rids.end(), s.rid) - rids.begin());
      for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
          // both addresses inside the resource (nest_accesses), so neither sum nor their difference leaves 64 bits
          int64_t source = s.offset + s.rs * i + s.cs * j;
          for (int64_t i2 = i; i2 < rows; i2++) {  // an earlier row never runs later
            int64_t r2 = source - (t.offset + t.rs * i2);
            if (t.cs == 0) {
              if (r2 != 0) continue;
              for (int64_t j2 = 0; j2 < cols; j2++)
                if (i2 > i || j2 > j) mark(r, name, i2 - i, j2 - j);
            } else if (r2 % t.cs == 0) {
              int64_t j2 = r2 / t.cs;
              if (j2 >= 0 && j2 < cols && (i2 > i || j2 > j)) mark(r, name, i2 - i, j2 - j);
            }
          }
        }
      }
    }
  }
  static const int32_t kCode[3] = {1, 0, 2};  // anti, flow, output as the ABI numbers them
  for (int64_t di = 0; di < rows; di++)
    for (int64_t dj = -(cols - 1); dj < cols; dj++)
      for (size_t r = 0; r < rids.size(); r++)
        for (int name = 0; name < 3; name++)
          if (seen[(r * 3 + static_cast<size_t>(name)) * plane + static_cast<size_t>(di * width + dj + cols - 1)]) {
            out.deps.push_back({rids[r], kCode[name], di, dj});
            out.interchange = out.interchange && (dj > 0 || (dj == 0 && di > 0));
            out.tiling = out.tiling && di >= 0 && dj >= 0;
            out.outer = out.outer && !(di > 0);
            out.inner = out.inner && !(di == 0 && dj > 0);
          }
  return true;
}

// --- the dataflow model (bcir_dataflow.h) -------------------------------------------------------------------------

struct Dataflow {
  explicit Dataflow(std::pmr::memory_resource *m) : firings(m) {}
  int32_t refusal = BCIR_RG_NO_REFUSAL;  // the dataflow model's, when it refuses
  bool timed = false;
  pvec<bcir_rg_firing> firings;
  int64_t cycle_num = 0, cycle_den = 0;
};

int32_t refusal_of(bcir_df_status s) {
  switch (s) {
    case BCIR_DF_ERR_RATE: return BCIR_RG_RATE;
    case BCIR_DF_ERR_OPEN_STREAM: return BCIR_RG_OPEN_STREAM;
    case BCIR_DF_ERR_INCONSISTENT: return BCIR_RG_INCONSISTENT;
    case BCIR_DF_ERR_DEADLOCK: return BCIR_RG_DEADLOCK;
    case BCIR_DF_ERR_BUDGET: return BCIR_RG_BUDGET;
    case BCIR_DF_ERR_NOMEM: fail(BCIR_RG_ERR_NOMEM);
    case BCIR_DF_ERR_RANGE: fail(BCIR_RG_ERR_RANGE);
    case BCIR_DF_ERR_LIMIT: fail(BCIR_RG_ERR_LIMIT);
    default:
      // INVALID, CAPACITY and zero-token-cycle: the actors are well formed and distinct, the buffers sized, and a
      // cycle of no token deadlocks before any timed model is asked for
      fail(BCIR_RG_ERR_INVALID);
  }
}

// `sdf_model(claims)`, and where it is homogeneous with every latency declared, `timed_model`. A claim twice is the
// oracle's FIFO with two producers or two consumers: a `rate`.
void dataflow(const pvec<const bcir_rg_claim *> &claims, const bcir_host_allocator *al, std::pmr::memory_resource *mr,
              Dataflow &out) {
  pvec<int64_t> ids(mr);
  for (const bcir_rg_claim *c : claims) ids.push_back(c->id);
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
    out.refusal = BCIR_RG_RATE;
    return;
  }
  const size_t n = claims.size();
  pvec<bcir_df_actor> actors(mr);
  for (const bcir_rg_claim *c : claims)
    actors.push_back({c->id, c->reads, c->n_reads, c->writes, c->n_writes, c->consume, c->n_consume, c->produce,
                      c->n_produce, c->initial, c->n_initial, c->latency});
  pvec<int64_t> phases(n, 0, mr), repetition(n, 0, mr), firings(n, 0, mr);
  bcir_df_sdf sdf{phases.data(), repetition.data(), firings.data(), nullptr, 0, 0, nullptr, 0, 0};
  bcir_df_status s = bcir_df_sdf_model(actors.data(), n, al, &sdf);  // its sizes
  pvec<bcir_df_channel> channels(mr);
  pvec<int64_t> schedule(mr);
  if (s == BCIR_DF_ERR_CAPACITY) {
    channels.resize(sdf.n_channels);
    schedule.resize(sdf.n_schedule);
    sdf.channels = channels.data(), sdf.cap_channels = channels.size();
    sdf.schedule = schedule.data(), sdf.cap_schedule = schedule.size();
    s = bcir_df_sdf_model(actors.data(), n, al, &sdf);  // filled
  }
  if (s != BCIR_DF_OK) {
    out.refusal = refusal_of(s);
    return;
  }
  for (size_t k = 0; k < n; k++) out.firings.push_back({claims[k]->id, firings[k]});
  // `homogeneous`: one phase an actor and every rate 1 (every port is a channel's: an open one was refused)
  bool homogeneous = true, latencies = true;
  for (const bcir_rg_claim *c : claims) {
    for (size_t k = 0; k < c->n_consume + c->n_produce; k++) {
      const bcir_df_port &p = k < c->n_consume ? c->consume[k] : c->produce[k - c->n_consume];
      homogeneous = homogeneous && p.n_rates == 1 && p.rates[0] == 1;
    }
    latencies = latencies && c->latency > 0;
  }
  if (!(homogeneous && latencies)) return;
  pvec<bcir_df_node> critical(BCIR_DF_TIMED_LIMIT + 1, bcir_df_node{}, mr);
  bcir_df_timed t{0, 0, critical.data(), 0, critical.size()};
  s = bcir_df_timed_model(actors.data(), n, al, &t);
  if (s != BCIR_DF_OK) {
    refusal_of(s);  // never a refusal by name here: it fails
    fail(BCIR_RG_ERR_INVALID);
  }
  out.timed = true;
  out.cycle_num = t.cycle_num;
  out.cycle_den = t.cycle_den;
}

// --- the region graph --------------------------------------------------------------------------------------------

struct Graph {
  explicit Graph(std::pmr::memory_resource *m) : regions(m), claims(m), maps(m), deps(m), nest(m), firings(m) {}
  pvec<bcir_rg_region> regions;
  pvec<int64_t> claims;
  pvec<bcir_rg_map> maps;
  pvec<bcir_rg_dependence> deps;
  pvec<bcir_rg_nest_dep> nest;
  pvec<bcir_rg_firing> firings;
};

// `_admit`: one maximal run closed as a region.
void admit(Graph &g, const Module &m, const bcir_host_allocator *al, std::pmr::memory_resource *mr, int64_t pid,
           pvec<const bcir_rg_claim *> &run, int32_t kind, int32_t refusal) {
  if (run.empty()) return;
  bcir_rg_region r{};
  r.kind = kind;
  r.refusal = BCIR_RG_NO_REFUSAL;
  r.phase_id = pid;
  r.claim_first = g.claims.size(), r.n_claims = run.size();
  for (const bcir_rg_claim *c : run) g.claims.push_back(c->id);
  r.map_first = g.maps.size(), r.dep_first = g.deps.size(), r.nest_first = g.nest.size();
  r.firing_first = g.firings.size();
  if (kind == kAffine) {
    for (const bcir_rg_claim *c : run) maps_of(*c, g.maps);
    bool exact = true;
    dependences(run, g.deps, exact);
    if (!exact) fail(BCIR_RG_ERR_INVALID);  // never: an affine claim's offset is non-negative
    r.n_maps = g.maps.size() - r.map_first, r.n_deps = g.deps.size() - r.dep_first;
  } else if (kind == kDataflow) {
    Dataflow d(mr);
    dataflow(run, al, mr, d);
    if (d.refusal != BCIR_RG_NO_REFUSAL) {
      r.kind = kOpaque, r.refusal = d.refusal;
    } else {
      r.kind = d.timed ? kTimed : kSdf;
      r.has_model = 1;
      for (const bcir_rg_firing &f : d.firings) g.firings.push_back(f);
      r.n_firings = d.firings.size();
      r.cycle_num = d.cycle_num, r.cycle_den = d.cycle_den;
    }
  } else if (kind == kNest) {
    NestModel model(mr);
    if (!nest_model(*run[0], m, mr, model)) fail(BCIR_RG_ERR_INVALID);  // recognized as a nest a moment ago
    r.has_model = 1;
    for (const bcir_rg_nest_dep &d : model.deps) g.nest.push_back(d);
    r.n_nest = model.deps.size();
    r.interchange = model.interchange, r.tiling = model.tiling;
    r.outer_parallel = model.outer, r.inner_parallel = model.inner;
  } else {
    r.refusal = refusal;
  }
  g.regions.push_back(r);
  run.clear();
}

// `region_graph`: every phase partitioned into maximal runs, claims in declared order.
void region_graph(const Module &m, const bcir_host_allocator *al, std::pmr::memory_resource *mr, Graph &g) {
  const bcir_rg_module &src = *m.src;
  pvec<const bcir_rg_claim *> run(mr);
  for (size_t p = 0; p < src.n_phases; p++) {
    const bcir_rg_phase &ph = src.phases[p];
    int32_t run_kind = kAffine, run_refusal = BCIR_RG_NO_REFUSAL;
    for (size_t k = 0; k < ph.n_claims; k++) {
      const bcir_rg_claim &c = ph.claims[k];
      int32_t kind = kAffine, refusal = BCIR_RG_NO_REFUSAL;
      if (!c.has_stream && c.has_nest) {
        NestModel probe(mr);
        if (nest_model(c, m, mr, probe)) kind = kNest;
        else kind = kOpaque, refusal = BCIR_RG_REF_NEST;
      } else {
        refusal = c.has_stream ? BCIR_RG_NO_REFUSAL : affine_refusal(c, m);
        kind = c.has_stream ? kDataflow : refusal ? kOpaque : kAffine;
      }
      bool alone = kind == kNest || refusal == BCIR_RG_REF_NEST || run_refusal == BCIR_RG_REF_NEST;
      if (!run.empty() && (kind != run_kind || alone)) admit(g, m, al, mr, ph.id, run, run_kind, run_refusal);
      if (run.empty()) run_kind = kind, run_refusal = refusal;
      run.push_back(&c);
    }
    admit(g, m, al, mr, ph.id, run, run_kind, run_refusal);
  }
}

// --- the verifier --------------------------------------------------------------------------------------------------

bool in_range(size_t first, size_t n, size_t have) { return n == 0 || (first <= have && n <= have - first); }

bool region_ok(const bcir_rg_region &r, const bcir_rg_graph &g) {
  if (r.n_claims == 0 || !in_range(r.claim_first, r.n_claims, g.n_claims) || !g.claims) return false;
  if (r.n_maps && (!g.maps || !in_range(r.map_first, r.n_maps, g.n_maps))) return false;
  if (r.n_deps && (!g.deps || !in_range(r.dep_first, r.n_deps, g.n_deps))) return false;
  if (r.n_nest && (!g.nest || !in_range(r.nest_first, r.n_nest, g.n_nest))) return false;
  if (r.n_firings && (!g.firings || !in_range(r.firing_first, r.n_firings, g.n_firings))) return false;
  return true;
}

bool same_map(const bcir_rg_map &a, const bcir_rg_map &b) {
  return a.claim == b.claim && a.rid == b.rid && a.mode == b.mode && a.offset == b.offset && a.stride == b.stride &&
         a.count == b.count;
}
bool same_dep(const bcir_rg_dependence &a, const bcir_rg_dependence &b) {
  return a.producer == b.producer && a.consumer == b.consumer && a.rid == b.rid && a.kind == b.kind &&
         a.distance == b.distance;
}
bool same_nest(const bcir_rg_nest_dep &a, const bcir_rg_nest_dep &b) {
  return a.rid == b.rid && a.kind == b.kind && a.di == b.di && a.dj == b.dj;
}
template <class T, class Eq>
bool same_list(const T *a, size_t na, const pvec<T> &b, Eq eq) {
  if (na != b.size()) return false;
  for (size_t k = 0; k < na; k++)
    if (!eq(a[k], b[k])) return false;
  return true;
}

uint32_t verify_dataflow(const bcir_rg_region &r, const bcir_rg_graph &g, const pvec<const bcir_rg_claim *> &claims,
                         const bcir_host_allocator *al, std::pmr::memory_resource *mr) {
  for (const bcir_rg_claim *c : claims)
    if (!c->has_stream) return BCIR_RG_PROBLEM_KIND;
  if (r.n_maps || r.n_deps || r.refusal) return BCIR_RG_PROBLEM_CARRIES;
  Dataflow d(mr);
  dataflow(claims, al, mr, d);
  if (d.refusal != BCIR_RG_NO_REFUSAL) return BCIR_RG_PROBLEM_KIND;  // the claims are not a dataflow region
  if ((r.kind == kTimed) != d.timed) return BCIR_RG_PROBLEM_KIND;
  // the model the claims build, re-derived, never trusted: a timed model's cycle time beside its firings, and an sdf
  // model none (`cycle_den` zero)
  bool same = r.has_model && same_list(g.firings + r.firing_first, r.n_firings, d.firings,
                                       [](const bcir_rg_firing &a, const bcir_rg_firing &b) {
                                         return a.actor == b.actor && a.firings == b.firings;
                                       });
  same = same && r.cycle_num == d.cycle_num && r.cycle_den == d.cycle_den;
  return same ? 0u : uint32_t{BCIR_RG_PROBLEM_MODEL};
}

uint32_t verify(const Module &m, const bcir_rg_region &r, const bcir_rg_graph &g, const bcir_host_allocator *al,
                std::pmr::memory_resource *mr) {
  const size_t *pp = m.phase(r.phase_id);
  if (!pp) return BCIR_RG_PROBLEM_PHASE;
  const bcir_rg_phase &ph = m.src->phases[*pp];
  pvec<const bcir_rg_claim *> claims(mr);
  pvec<size_t> positions(mr);
  for (size_t k = 0; k < r.n_claims; k++) {
    const Where *w = m.claim(g.claims[r.claim_first + k]);
    if (!w || w->phase != *pp) return BCIR_RG_PROBLEM_CLAIM;
    positions.push_back(w->claim);
    claims.push_back(&ph.claims[w->claim]);
  }
  uint32_t problems = 0;
  for (size_t k = 0; k < positions.size(); k++)
    if (positions[k] != positions[0] + k) problems |= BCIR_RG_PROBLEM_ORDER;
  if (r.kind == kAffine) {
    for (const bcir_rg_claim *c : claims)
      if (affine_refusal(*c, m)) problems |= BCIR_RG_PROBLEM_NOT_AFFINE;
    pvec<bcir_rg_map> maps(mr);
    for (const bcir_rg_claim *c : claims) maps_of(*c, maps);
    if (!same_list(g.maps + r.map_first, r.n_maps, maps, same_map)) problems |= BCIR_RG_PROBLEM_MAPS;
    pvec<bcir_rg_dependence> deps(mr);
    bool exact = true;
    dependences(claims, deps, exact);
    if (!exact || !same_list(g.deps + r.dep_first, r.n_deps, deps, same_dep)) problems |= BCIR_RG_PROBLEM_DEPS;
    if (r.refusal || r.has_model) problems |= BCIR_RG_PROBLEM_CARRIES;
  } else if (r.kind == kSdf || r.kind == kTimed) {
    problems |= verify_dataflow(r, g, claims, al, mr);
  } else if (r.kind == kNest) {
    if (claims.size() != 1 || !claims[0]->has_nest) return problems | BCIR_RG_PROBLEM_KIND;
    if (r.n_maps || r.n_deps || r.refusal) problems |= BCIR_RG_PROBLEM_CARRIES;
    NestModel model(mr);
    if (!nest_model(*claims[0], m, mr, model)) {
      problems |= BCIR_RG_PROBLEM_KIND;  // the claim is not a nest region
    } else {
      bool same = r.has_model && same_list(g.nest + r.nest_first, r.n_nest, model.deps, same_nest) &&
                  r.interchange == model.interchange && r.tiling == model.tiling &&
                  r.outer_parallel == model.outer && r.inner_parallel == model.inner;
      if (!same) problems |= BCIR_RG_PROBLEM_MODEL;
    }
  } else if (r.kind == kOpaque) {
    if (r.n_maps || r.n_deps || r.has_model) problems |= BCIR_RG_PROBLEM_CARRIES;
    if (r.refusal && (r.refusal < 0 || r.refusal >= BCIR_RG_REFUSALS)) problems |= BCIR_RG_PROBLEM_REFUSAL;
    bool streams = false, nests = false;
    for (const bcir_rg_claim *c : claims) {
      streams = streams || c->has_stream;
      nests = nests || (c->has_nest && !c->has_stream);
    }
    if (streams && !r.refusal) problems |= BCIR_RG_PROBLEM_REFUSAL;
    if (nests && r.refusal != BCIR_RG_REF_NEST) problems |= BCIR_RG_PROBLEM_REFUSAL;
  } else {
    fail(BCIR_RG_ERR_INVALID);  // no kind the oracle's `Region` constructs
  }
  return problems;
}

// --- the floors --------------------------------------------------------------------------------------------------

bool shares(const int64_t *a, size_t na, const int64_t *b, size_t nb) {
  for (size_t k = 0; k < na; k++)
    if (names(b, nb, a[k])) return true;
  return false;
}

// `claim_floor`: the cheapest candidate under the most favourable context factor (`_best_factor`).
int64_t claim_floor(const Module &m, const bcir_rg_offer *offer, size_t i, const int64_t *w, int64_t thermal) {
  const bcir_rg_claim *prev = i ? m.flat[i - 1] : nullptr;
  bool vector_possible = false;
  if (prev)
    for (size_t k = 0; k < offer[i - 1].n_candidates; k++) vector_possible = vector_possible || offer[i - 1].candidates[k].width > 1;
  if (offer[i].n_candidates == 0) fail(BCIR_RG_ERR_OFFER);
  int64_t best = 0;
  for (size_t k = 0; k < offer[i].n_candidates; k++) {
    const bcir_rg_candidate &cand = offer[i].candidates[k];
    int64_t factor[BCIR_RG_AXES];
    std::fill(factor, factor + BCIR_RG_AXES, 256);
    if (prev && vector_possible && cand.width > 1 && shares(prev->reads, prev->n_reads, cand.reads, cand.n_reads))
      factor[1] = 192;  // MEMORY
    if (thermal >= 60 && cand.width >= 16) factor[5] = 320, factor[6] = 320;  // THERMAL, POWER
    int64_t cost = 0;
    for (size_t d = 0; d < BCIR_RG_AXES; d++)
      cost = add64(cost, mul64(mul64(cand.base[d], factor[d]) >> 8, w[d]));  // `>>` floors, as the oracle's does
    best = k ? std::min(best, cost) : cost;
  }
  return best;
}

void offer_ok(const Module &m, const bcir_rg_offer *offer) {
  if (m.flat.size() && !offer) fail(BCIR_RG_ERR_INVALID);
  for (size_t i = 0; i < m.flat.size(); i++) {
    if (offer[i].n_candidates && !offer[i].candidates) fail(BCIR_RG_ERR_INVALID);
    for (size_t k = 0; k < offer[i].n_candidates; k++)
      if (offer[i].candidates[k].n_reads && !offer[i].candidates[k].reads) fail(BCIR_RG_ERR_INVALID);
  }
}

// --- the C entry points' common frame -----------------------------------------------------------------------------

template <class F>
bcir_rg_status guarded(const bcir_host_allocator *allocator, F &&body) noexcept {
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_RG_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the call's one release point
    return body(&arena);
  } catch (const Failure &f) {
    return f.status;
  } catch (const std::bad_alloc &) {
    return BCIR_RG_ERR_NOMEM;
  }
}

}  // namespace

extern "C" {

bcir_rg_status bcir_rg_graph_of(const bcir_rg_module *module, const bcir_host_allocator *allocator,
                                bcir_rg_graph *graph) {
  if (!graph) return BCIR_RG_ERR_INVALID;
  return guarded(allocator, [&](std::pmr::memory_resource *mr) {
    Module m(mr);
    load(module, m);
    Graph g(mr);
    region_graph(m, allocator, mr, g);
    bool fits = g.regions.size() <= graph->cap_regions && g.claims.size() <= graph->cap_claims &&
                g.maps.size() <= graph->cap_maps && g.deps.size() <= graph->cap_deps &&
                g.nest.size() <= graph->cap_nest && g.firings.size() <= graph->cap_firings;
    fits = fits && (g.regions.empty() || graph->regions) && (g.claims.empty() || graph->claims) &&
           (g.maps.empty() || graph->maps) && (g.deps.empty() || graph->deps) && (g.nest.empty() || graph->nest) &&
           (g.firings.empty() || graph->firings);
    graph->n_regions = g.regions.size(), graph->n_claims = g.claims.size(), graph->n_maps = g.maps.size();
    graph->n_deps = g.deps.size(), graph->n_nest = g.nest.size(), graph->n_firings = g.firings.size();
    if (!fits) return BCIR_RG_ERR_CAPACITY;
    std::copy(g.regions.begin(), g.regions.end(), graph->regions);
    std::copy(g.claims.begin(), g.claims.end(), graph->claims);
    std::copy(g.maps.begin(), g.maps.end(), graph->maps);
    std::copy(g.deps.begin(), g.deps.end(), graph->deps);
    std::copy(g.nest.begin(), g.nest.end(), graph->nest);
    std::copy(g.firings.begin(), g.firings.end(), graph->firings);
    return BCIR_RG_OK;
  });
}

bcir_rg_status bcir_rg_verify(const bcir_rg_module *module, const bcir_rg_region *region, const bcir_rg_graph *graph,
                              const bcir_host_allocator *allocator, uint32_t *problems) {
  if (!region || !graph || !problems || !region_ok(*region, *graph)) return BCIR_RG_ERR_INVALID;
  return guarded(allocator, [&](std::pmr::memory_resource *mr) {
    Module m(mr);
    load(module, m);
    uint32_t found = verify(m, *region, *graph, allocator, mr);
    *problems = found;
    return BCIR_RG_OK;
  });
}

bcir_rg_status bcir_rg_floors(const bcir_rg_module *module, const bcir_rg_graph *graph, const bcir_rg_offer *offer,
                              const int64_t (*weights)[BCIR_RG_AXES], int64_t thermal,
                              const bcir_host_allocator *allocator, int64_t *claim, int64_t *region,
                              int64_t *iteration, int64_t *module_floor) {
  if (!graph || !module_floor) return BCIR_RG_ERR_INVALID;
  if (graph->n_regions && (!graph->regions || !region || !iteration)) return BCIR_RG_ERR_INVALID;
  for (size_t r = 0; r < graph->n_regions; r++)
    if (!region_ok(graph->regions[r], *graph)) return BCIR_RG_ERR_INVALID;
  return guarded(allocator, [&](std::pmr::memory_resource *mr) {
    Module m(mr);
    load(module, m);
    if (m.flat.size() && !claim) fail(BCIR_RG_ERR_INVALID);
    if (module->n_phases && !weights) fail(BCIR_RG_ERR_INVALID);
    offer_ok(m, offer);
    pvec<int64_t> claims(mr), regions(mr), iterations(mr);
    size_t i = 0;
    for (size_t p = 0; p < module->n_phases; p++)
      for (size_t k = 0; k < module->phases[p].n_claims; k++, i++)
        claims.push_back(claim_floor(m, offer, i, weights[p], thermal));
    auto index = [&](int64_t id) {
      const Where *w = m.claim(id);
      if (!w) fail(BCIR_RG_ERR_INVALID);  // the oracle's KeyError
      return m.flat_index(*w);
    };
    int64_t total = 0;
    for (size_t r = 0; r < graph->n_regions; r++) {
      const bcir_rg_region &reg = graph->regions[r];
      const size_t *pp = m.phase(reg.phase_id);
      if (!pp) fail(BCIR_RG_ERR_INVALID);
      const int64_t *w = weights[*pp];
      int64_t sum = 0;
      for (size_t k = 0; k < reg.n_claims; k++)
        sum = add64(sum, claim_floor(m, offer, index(graph->claims[reg.claim_first + k]), w, thermal));
      int64_t per = 0;
      if (reg.kind == kSdf || reg.kind == kTimed) {
        if (!reg.has_model) fail(BCIR_RG_ERR_INVALID);  // the oracle reads a model that is not there
        for (size_t k = 0; k < reg.n_firings; k++) {
          const bcir_rg_firing &f = graph->firings[reg.firing_first + k];
          per = add64(per, mul64(f.firings, claim_floor(m, offer, index(f.actor), w, thermal)));
        }
      }
      regions.push_back(sum);
      iterations.push_back(per);
      total = add64(total, sum);
    }
    std::copy(claims.begin(), claims.end(), claim);
    std::copy(regions.begin(), regions.end(), region);
    std::copy(iterations.begin(), iterations.end(), iteration);
    *module_floor = total;
    return BCIR_RG_OK;
  });
}

}  // extern "C"
