//===- test_regions.cpp - the typed regions' contracts, and their text driver (PORT-6, bcir_regions.h) ---------===//
//
// Two modes. With no argument: the facade's contracts -- the oracle's own region graph of a module holding every kind
// pinned (two affine claims and the raw dependence between them, a dynamic claim refused, a nest with its distances,
// a multirate sdf pair, a timed ring and its cycle time), each recognized region verified clean and a forgery of each
// caught, every refusal of this file's own (INVALID, CAPACITY, OFFER, RANGE), determinism, and every allocation of
// each entry point refused in turn (NOMEM, nothing leaked, nothing written). With FILE: each line of FILE is one case,
// answered on one line in the words of bcir/tests/test_cpp_regions.py, which the parity test compares with the
// oracle's:
//
//   graph M                      -> ok REGION;REGION;...
//   verify M | REGION            -> ok MASK
//   floor M | OFFER | W | THERMAL -> ok claims=F,... regions=F,... iteration=F,... module=F
//
// and `error STATUS` where the facade refuses. M is the module (`module_words`), REGION a region (`region_text`).
//===----------------------------------------------------------------------===//
#include "bcir_regions.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
  } while (0)

// --- a module, owned, and its view -------------------------------------------------------------------------------

struct Port {
  int64_t rid;
  std::vector<int64_t> rates;
};

struct Claim {
  bcir_rg_claim c{};
  std::vector<int64_t> reads, writes;
  std::vector<Port> consume, produce;
  std::vector<bcir_df_port> consume_view, produce_view;
  std::vector<bcir_df_initial> initial;
  std::vector<bcir_rg_nest_map> maps;
};

struct Phase {
  int64_t id = 0;
  std::vector<Claim> claims;
  std::vector<bcir_rg_claim> view;
};

struct Module {
  std::vector<bcir_rg_resource> resources;
  std::vector<Phase> phases;
  std::vector<bcir_rg_phase> view;
  bcir_rg_module m{};
  size_t claims = 0;

  const bcir_rg_module *build() {
    view.clear();
    claims = 0;
    for (Phase &p : phases) {
      p.view.clear();
      for (Claim &x : p.claims) {
        x.consume_view.clear();
        x.produce_view.clear();
        for (Port &q : x.consume) x.consume_view.push_back({q.rid, q.rates.data(), q.rates.size()});
        for (Port &q : x.produce) x.produce_view.push_back({q.rid, q.rates.data(), q.rates.size()});
        bcir_rg_claim c = x.c;
        c.reads = x.reads.data(), c.n_reads = x.reads.size();
        c.writes = x.writes.data(), c.n_writes = x.writes.size();
        c.consume = x.consume_view.data(), c.n_consume = x.consume_view.size();
        c.produce = x.produce_view.data(), c.n_produce = x.produce_view.size();
        c.initial = x.initial.data(), c.n_initial = x.initial.size();
        c.maps = x.maps.data(), c.n_maps = x.maps.size();
        p.view.push_back(c);
        claims++;
      }
      view.push_back({p.id, p.view.data(), p.view.size()});
    }
    m = {view.data(), view.size(), resources.data(), resources.size()};
    return &m;
  }
};

// --- the words --------------------------------------------------------------------------------------------------

struct Words {
  std::istringstream in;
  bool ok = true;
  explicit Words(const std::string &s) : in(s) {}
  int64_t num() {
    long long v = 0;
    if (!(in >> v)) ok = false;
    return static_cast<int64_t>(v);
  }
  size_t count() {
    int64_t v = num();
    if (v < 0 || v > 100000000) ok = false;
    return ok ? static_cast<size_t>(v) : 0;
  }
  std::string word() {
    std::string w;
    if (!(in >> w)) ok = false;
    return w;
  }
};

void read_ports(Words &w, std::vector<Port> &out) {
  size_t n = w.count();
  for (size_t k = 0; k < n && w.ok; k++) {
    Port p;
    p.rid = w.num();
    size_t r = w.count();
    for (size_t j = 0; j < r && w.ok; j++) p.rates.push_back(w.num());
    out.push_back(p);
  }
}

void read_module(Words &w, Module &m) {
  size_t nr = w.count();
  for (size_t k = 0; k < nr && w.ok; k++) {
    int64_t rid = w.num();
    m.resources.push_back({rid, w.num()});
  }
  size_t np = w.count();
  for (size_t p = 0; p < np && w.ok; p++) {
    Phase ph;
    ph.id = w.num();
    size_t nc = w.count();
    for (size_t k = 0; k < nc && w.ok; k++) {
      Claim x;
      bcir_rg_claim &c = x.c;
      c.id = w.num();
      c.lane = static_cast<int32_t>(w.num());
      c.stride_class = static_cast<int32_t>(w.num());
      c.hazard = static_cast<int32_t>(w.num());
      c.dynamic = static_cast<int32_t>(w.num());
      c.volatile_ = static_cast<int32_t>(w.num());
      c.count = w.num(), c.stride_k = w.num(), c.offset = w.num(), c.latency = w.num();
      size_t n = w.count();
      for (size_t j = 0; j < n && w.ok; j++) x.reads.push_back(w.num());
      n = w.count();
      for (size_t j = 0; j < n && w.ok; j++) x.writes.push_back(w.num());
      c.has_stream = static_cast<int32_t>(w.num());
      if (c.has_stream) {
        read_ports(w, x.consume);
        read_ports(w, x.produce);
        n = w.count();
        for (size_t j = 0; j < n && w.ok; j++) {
          int64_t rid = w.num();
          x.initial.push_back({rid, w.num()});
        }
      }
      c.has_nest = static_cast<int32_t>(w.num());
      if (c.has_nest) {
        c.rows = w.num(), c.cols = w.num();
        n = w.count();
        for (size_t j = 0; j < n && w.ok; j++) {
          bcir_rg_nest_map e{};
          e.rid = w.num(), e.offset = w.num(), e.row_stride = w.num(), e.col_stride = w.num();
          x.maps.push_back(e);
        }
      }
      ph.claims.push_back(std::move(x));
    }
    m.phases.push_back(std::move(ph));
  }
}

const char *const kKinds[] = {"affine", "sdf", "timed", "nest", "opaque"};

// A region and the lists it ranges over, owned: the graph a forged region is verified against.
struct Owned {
  std::vector<bcir_rg_region> regions;
  std::vector<int64_t> claims;
  std::vector<bcir_rg_map> maps;
  std::vector<bcir_rg_dependence> deps;
  std::vector<bcir_rg_nest_dep> nest;
  std::vector<bcir_rg_firing> firings;
  bcir_rg_graph view() {
    return {regions.data(), regions.size(), regions.size(), claims.data(), claims.size(), claims.size(),
            maps.data(), maps.size(), maps.size(), deps.data(), deps.size(), deps.size(),
            nest.data(), nest.size(), nest.size(), firings.data(), firings.size(), firings.size()};
  }
};

void read_region(Words &w, Owned &g) {
  bcir_rg_region r{};
  std::string kind = w.word();
  r.kind = -1;
  for (int k = 0; k < 5; k++)
    if (kind == kKinds[k]) r.kind = k;
  r.refusal = static_cast<int32_t>(w.num());
  r.phase_id = w.num();
  r.claim_first = g.claims.size(), r.n_claims = w.count();
  for (size_t k = 0; k < r.n_claims && w.ok; k++) g.claims.push_back(w.num());
  r.map_first = g.maps.size(), r.n_maps = w.count();
  for (size_t k = 0; k < r.n_maps && w.ok; k++) {
    bcir_rg_map m{};
    m.claim = w.num(), m.rid = w.num(), m.mode = static_cast<int32_t>(w.num());
    m.offset = w.num(), m.stride = w.num(), m.count = w.num();
    g.maps.push_back(m);
  }
  r.dep_first = g.deps.size(), r.n_deps = w.count();
  for (size_t k = 0; k < r.n_deps && w.ok; k++) {
    bcir_rg_dependence d{};
    d.producer = w.num(), d.consumer = w.num(), d.rid = w.num(), d.kind = static_cast<int32_t>(w.num());
    d.distance = w.num();
    g.deps.push_back(d);
  }
  r.nest_first = g.nest.size(), r.firing_first = g.firings.size();
  std::string model = w.word();
  if (model == "n") {
    r.has_model = 1;
    r.interchange = static_cast<int32_t>(w.num()), r.tiling = static_cast<int32_t>(w.num());
    r.outer_parallel = static_cast<int32_t>(w.num()), r.inner_parallel = static_cast<int32_t>(w.num());
    r.n_nest = w.count();
    for (size_t k = 0; k < r.n_nest && w.ok; k++) {
      bcir_rg_nest_dep d{};
      d.rid = w.num(), d.kind = static_cast<int32_t>(w.num()), d.di = w.num(), d.dj = w.num();
      g.nest.push_back(d);
    }
  } else if (model == "s" || model == "t") {
    r.has_model = 1;
    if (model == "t") r.cycle_num = w.num(), r.cycle_den = w.num();
    r.n_firings = w.count();
    for (size_t k = 0; k < r.n_firings && w.ok; k++) {
      int64_t actor = w.num();
      g.firings.push_back({actor, w.num()});
    }
  } else if (model != "0") {
    w.ok = false;
  }
  g.regions.push_back(r);
}

std::string region_text(const bcir_rg_region &r, const bcir_rg_graph &g) {
  std::string out = r.kind >= 0 && r.kind < 5 ? kKinds[r.kind] : "?";
  auto num = [&](int64_t v) { out += " " + std::to_string(v); };
  num(r.refusal), num(r.phase_id), num(static_cast<int64_t>(r.n_claims));
  for (size_t k = 0; k < r.n_claims; k++) num(g.claims[r.claim_first + k]);
  num(static_cast<int64_t>(r.n_maps));
  for (size_t k = 0; k < r.n_maps; k++) {
    const bcir_rg_map &m = g.maps[r.map_first + k];
    num(m.claim), num(m.rid), num(m.mode), num(m.offset), num(m.stride), num(m.count);
  }
  num(static_cast<int64_t>(r.n_deps));
  for (size_t k = 0; k < r.n_deps; k++) {
    const bcir_rg_dependence &d = g.deps[r.dep_first + k];
    num(d.producer), num(d.consumer), num(d.rid), num(d.kind), num(d.distance);
  }
  if (!r.has_model) {
    out += " 0";
  } else if (r.kind == BCIR_RG_NEST) {
    out += " n";
    num(r.interchange), num(r.tiling), num(r.outer_parallel), num(r.inner_parallel), num(static_cast<int64_t>(r.n_nest));
    for (size_t k = 0; k < r.n_nest; k++) {
      const bcir_rg_nest_dep &d = g.nest[r.nest_first + k];
      num(d.rid), num(d.kind), num(d.di), num(d.dj);
    }
  } else {
    out += r.cycle_den ? " t" : " s";
    if (r.cycle_den) num(r.cycle_num), num(r.cycle_den);
    num(static_cast<int64_t>(r.n_firings));
    for (size_t k = 0; k < r.n_firings; k++) num(g.firings[r.firing_first + k].actor), num(g.firings[r.firing_first + k].firings);
  }
  return out;
}

// The graph, its buffers sized from a first call that reports CAPACITY.
struct Graph {
  std::vector<bcir_rg_region> regions;
  std::vector<int64_t> claims;
  std::vector<bcir_rg_map> maps;
  std::vector<bcir_rg_dependence> deps;
  std::vector<bcir_rg_nest_dep> nest;
  std::vector<bcir_rg_firing> firings;
  bcir_rg_graph g{};
};

bcir_rg_status graph_of(const bcir_rg_module *m, Graph &out, const bcir_host_allocator *al = nullptr) {
  out.g = {};
  bcir_rg_status s = bcir_rg_graph_of(m, al, &out.g);
  if (s != BCIR_RG_ERR_CAPACITY) return s;
  out.regions.resize(out.g.n_regions), out.claims.resize(out.g.n_claims), out.maps.resize(out.g.n_maps);
  out.deps.resize(out.g.n_deps), out.nest.resize(out.g.n_nest), out.firings.resize(out.g.n_firings);
  out.g = {out.regions.data(), 0, out.regions.size(), out.claims.data(), 0, out.claims.size(),
           out.maps.data(), 0, out.maps.size(), out.deps.data(), 0, out.deps.size(),
           out.nest.data(), 0, out.nest.size(), out.firings.data(), 0, out.firings.size()};
  return bcir_rg_graph_of(m, al, &out.g);
}

std::string graph_text(const bcir_rg_graph &g) {
  std::string out = "ok ";
  for (size_t r = 0; r < g.n_regions; r++) out += (r ? ";" : "") + region_text(g.regions[r], g);
  return out;
}

std::string error(bcir_rg_status s) { return "error " + std::to_string(static_cast<int>(s)); }

// The offer: per claim in flatten order, its candidates.
struct Offer {
  std::vector<std::vector<bcir_rg_candidate>> cands;
  std::vector<std::vector<std::vector<int64_t>>> reads;
  std::vector<bcir_rg_offer> view;
  const bcir_rg_offer *build() {
    view.clear();
    for (size_t i = 0; i < cands.size(); i++) {
      for (size_t k = 0; k < cands[i].size(); k++)
        cands[i][k].reads = reads[i][k].data(), cands[i][k].n_reads = reads[i][k].size();
      view.push_back({cands[i].data(), cands[i].size()});
    }
    return view.data();
  }
};

std::string list(const std::vector<int64_t> &xs) {
  std::string out;
  for (size_t k = 0; k < xs.size(); k++) out += (k ? "," : "") + std::to_string(xs[k]);
  return out;
}

std::string answer(const std::string &line) {
  size_t bar1 = line.find(" | ");
  std::string head = line.substr(0, bar1);
  Words w(head);
  std::string verb = w.word();
  Module m;
  read_module(w, m);
  if (!w.ok) return "unreadable";
  const bcir_rg_module *mv = m.build();
  if (verb == "graph") {
    Graph g;
    bcir_rg_status s = graph_of(mv, g);
    return s == BCIR_RG_OK ? graph_text(g.g) : error(s);
  }
  if (bar1 == std::string::npos) return "unreadable";
  std::string rest = line.substr(bar1 + 3);
  if (verb == "verify") {
    Words rw(rest);
    Owned o;
    read_region(rw, o);
    if (!rw.ok) return "unreadable";
    bcir_rg_graph gv = o.view();
    uint32_t mask = 0;
    bcir_rg_status s = bcir_rg_verify(mv, &o.regions[0], &gv, nullptr, &mask);
    return s == BCIR_RG_OK ? "ok " + std::to_string(mask) : error(s);
  }
  if (verb == "floor") {
    size_t bar2 = rest.find(" | "), bar3 = rest.rfind(" | ");
    if (bar2 == std::string::npos || bar3 == bar2) return "unreadable";
    Words ow(rest.substr(0, bar2)), ww(rest.substr(bar2 + 3, bar3 - bar2 - 3)), tw(rest.substr(bar3 + 3));
    Offer offer;
    for (size_t i = 0; i < m.claims && ow.ok; i++) {
      size_t n = ow.count();
      offer.cands.emplace_back();
      offer.reads.emplace_back();
      for (size_t k = 0; k < n && ow.ok; k++) {
        bcir_rg_candidate c{};
        for (int64_t &b : c.base) b = ow.num();
        c.width = ow.num();
        size_t nr = ow.count();
        std::vector<int64_t> reads;
        for (size_t j = 0; j < nr && ow.ok; j++) reads.push_back(ow.num());
        offer.cands.back().push_back(c);
        offer.reads.back().push_back(reads);
      }
    }
    std::vector<int64_t> flat(m.phases.size() * BCIR_RG_AXES);
    for (int64_t &x : flat) x = ww.num();
    int64_t thermal = tw.num();
    if (!ow.ok || !ww.ok || !tw.ok) return "unreadable";
    Graph g;
    bcir_rg_status s = graph_of(mv, g);
    if (s != BCIR_RG_OK) return error(s);
    std::vector<int64_t> claims(m.claims), regions(g.g.n_regions), per(g.g.n_regions);
    int64_t total = 0;
    s = bcir_rg_floors(mv, &g.g, offer.build(), reinterpret_cast<const int64_t(*)[BCIR_RG_AXES]>(flat.data()), thermal,
                       nullptr, claims.data(), regions.data(), per.data(), &total);
    if (s != BCIR_RG_OK) return error(s);
    return "ok claims=" + list(claims) + " regions=" + list(regions) + " iteration=" + list(per) +
           " module=" + std::to_string(total);
  }
  return "unreadable";
}

// --- the contracts ------------------------------------------------------------------------------------------------

// The oracle's own: a module holding every kind (bcir/tests/test_cpp_regions.py's words, the oracle's answer).
const char *const kPinnedModule =
    "graph 6 1 256 2 256 3 256 10 256 30 256 31 256 3 7 4 10 0 1 0 0 0 8 1 0 0 1 1 1 2 0 0 11 0 1 0 0 0 8 1 4 0 1 2 1 "
    "3 0 0 12 0 1 0 1 0 8 1 0 0 1 1 1 2 0 0 13 2 4 0 0 0 6 1 0 0 1 3 1 3 0 1 2 3 2 3 0 3 1 3 1 3 1 8 2 20 0 1 0 0 0 "
    "64 1 0 0 0 1 10 1 0 1 10 1 2 0 0 21 0 1 0 0 0 64 1 0 0 1 10 0 1 1 10 1 3 0 0 0 9 2 30 0 1 0 0 0 64 1 0 3 1 31 1 "
    "30 1 1 31 1 1 1 30 1 1 0 0 31 0 1 0 0 0 64 1 0 2 1 30 1 31 1 1 30 1 1 1 31 1 1 1 31 1 0";
const char *const kPinnedGraph =
    "ok affine 0 7 2 10 11 4 10 1 0 0 1 8 10 2 1 0 1 8 11 2 0 4 1 8 11 3 1 4 1 8 1 10 11 2 0 4 0;opaque 1 7 1 12 0 0 "
    "0;nest 0 7 1 13 0 0 n 0 0 0 0 2 3 0 0 1 3 0 1 -2;sdf 0 8 2 20 21 0 0 s 2 20 3 21 2;timed 0 9 2 30 31 0 0 t 5 1 2 "
    "30 1 31 1";

struct Pinned {
  Module m;
  const bcir_rg_module *view = nullptr;
  Pinned() {
    Words w(kPinnedModule);
    w.word();
    read_module(w, m);
    CHECK(w.ok);
    view = m.build();
  }
};

void test_the_oracles_regions() {
  CHECK(answer(kPinnedModule) == kPinnedGraph);
  Pinned p;
  Graph g;
  CHECK(graph_of(p.view, g) == BCIR_RG_OK && g.g.n_regions == 5);
  // every recognized region describes its module; a forgery of each is caught
  for (size_t r = 0; r < g.g.n_regions; r++) {
    uint32_t mask = 99;
    CHECK(bcir_rg_verify(p.view, &g.g.regions[r], &g.g, nullptr, &mask) == BCIR_RG_OK && mask == 0);
    bcir_rg_region forged = g.g.regions[r];
    forged.phase_id = 1007;
    CHECK(bcir_rg_verify(p.view, &forged, &g.g, nullptr, &mask) == BCIR_RG_OK && mask == BCIR_RG_PROBLEM_PHASE);
    forged = g.g.regions[r];
    forged.kind = forged.kind == BCIR_RG_OPAQUE ? BCIR_RG_AFFINE : BCIR_RG_OPAQUE;
    CHECK(bcir_rg_verify(p.view, &forged, &g.g, nullptr, &mask) == BCIR_RG_OK && mask != 0);
    forged = g.g.regions[r];
    forged.refusal = 40;
    CHECK(bcir_rg_verify(p.view, &forged, &g.g, nullptr, &mask) == BCIR_RG_OK &&
          (mask & (BCIR_RG_PROBLEM_CARRIES | BCIR_RG_PROBLEM_REFUSAL)));
  }
  // a timed region's model, called sdf, is a kind its claims are not; a nest's legality flipped is another model
  bcir_rg_region timed = g.g.regions[4], nest = g.g.regions[2];
  uint32_t mask = 0;
  timed.kind = BCIR_RG_SDF;
  CHECK(bcir_rg_verify(p.view, &timed, &g.g, nullptr, &mask) == BCIR_RG_OK && mask == BCIR_RG_PROBLEM_KIND);
  nest.tiling = 1;
  CHECK(bcir_rg_verify(p.view, &nest, &g.g, nullptr, &mask) == BCIR_RG_OK && mask == BCIR_RG_PROBLEM_MODEL);
  // the floors of a one-candidate offer: each claim's base dotted with the weights, a vector predecessor discounted
  std::vector<std::vector<bcir_rg_candidate>> cands(p.m.claims);
  std::vector<bcir_rg_offer> offer;
  const int64_t one[1] = {1};
  for (size_t i = 0; i < cands.size(); i++) {
    bcir_rg_candidate c{};
    c.base[0] = 100, c.base[1] = 40, c.width = 8, c.reads = one, c.n_reads = 1;
    cands[i].push_back(c);
    offer.push_back({cands[i].data(), 1});
  }
  int64_t w[3][BCIR_RG_AXES] = {};
  for (auto &row : w) row[0] = 2, row[1] = 3;
  std::vector<int64_t> claim(p.m.claims), region(5), per(5);
  int64_t total = 0;
  CHECK(bcir_rg_floors(p.view, &g.g, offer.data(), w, 0, nullptr, claim.data(), region.data(), per.data(), &total) ==
        BCIR_RG_OK);
  // claim 10 has no predecessor: 100*2 + 40*3; claim 11's predecessor (10) reads 1, which its candidate reads too:
  // memory at 192/256, 40 -> 30. The sdf actors' predecessors read nothing the candidate reads: 3 and 2 firings of 320
  CHECK(claim[0] == 320 && claim[1] == 290 && region[0] == 610 && per[3] == 3 * 320 + 2 * 320 && per[0] == 0);
  int64_t sum = 0;
  for (int64_t x : region) sum += x;
  CHECK(total == sum);
  // a hot Theta: a vector of 16 lanes or more pays the thermal and power penalty
  for (auto &row : w) row[5] = 1, row[6] = 1;
  for (auto &c : cands) c[0].width = 16, c[0].base[5] = 10, c[0].base[6] = 20;
  CHECK(bcir_rg_floors(p.view, &g.g, offer.data(), w, 60, nullptr, claim.data(), region.data(), per.data(), &total) ==
        BCIR_RG_OK);
  CHECK(claim[0] == 200 + 120 + 12 + 25);
  CHECK(bcir_rg_floors(p.view, &g.g, offer.data(), w, 59, nullptr, claim.data(), region.data(), per.data(), &total) ==
        BCIR_RG_OK);
  CHECK(claim[0] == 200 + 120 + 10 + 20);
}

void test_the_refusals_of_its_own() {
  Pinned p;
  Graph g;
  CHECK(graph_of(p.view, g) == BCIR_RG_OK);
  bcir_rg_graph empty{};
  CHECK(bcir_rg_graph_of(nullptr, nullptr, &empty) == BCIR_RG_ERR_INVALID);
  CHECK(bcir_rg_graph_of(p.view, nullptr, nullptr) == BCIR_RG_ERR_INVALID);
  // CAPACITY: the counts written, nothing else
  bcir_rg_region one[1];
  bcir_rg_graph small{one, 0, 1, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 0};
  CHECK(bcir_rg_graph_of(p.view, nullptr, &small) == BCIR_RG_ERR_CAPACITY && small.n_regions == 5 &&
        small.n_claims == 8 && small.n_maps == 4 && small.n_deps == 1 && small.n_nest == 2 && small.n_firings == 4);
  // and where only the regions' buffer is short
  {
    Graph h;
    CHECK(graph_of(p.view, h) == BCIR_RG_OK);
    bcir_rg_graph short_regions = h.g;
    short_regions.cap_regions = 4;
    short_regions.n_regions = 0;
    CHECK(bcir_rg_graph_of(p.view, nullptr, &short_regions) == BCIR_RG_ERR_CAPACITY && short_regions.n_regions == 5);
  }
  // INVALID: a claim id twice, a lane, stride class or hazard outside the model, a resource or a phase twice, a
  // negative count, a NULL list with a count
  auto refused = [&](auto change) {
    Pinned q;
    change(q.m);
    const bcir_rg_module *v = q.m.build();
    Graph h;
    return graph_of(v, h) == BCIR_RG_ERR_INVALID;
  };
  CHECK(refused([](Module &m) { m.phases[1].claims[0].c.id = 10; }));
  CHECK(refused([](Module &m) { m.phases[0].claims[0].c.lane = 6; }));
  CHECK(refused([](Module &m) { m.phases[0].claims[0].c.stride_class = -1; }));
  CHECK(refused([](Module &m) { m.phases[0].claims[0].c.hazard = 3; }));
  CHECK(refused([](Module &m) { m.resources[1].rid = 1; }));
  CHECK(refused([](Module &m) { m.phases[2].id = 7; }));
  CHECK(refused([](Module &m) { m.resources[0].count = -1; }));
  {
    Pinned q;
    q.m.build();
    q.m.view[0].claims = nullptr;
    Graph h;
    CHECK(graph_of(&q.m.m, h) == BCIR_RG_ERR_INVALID);
  }
  // verify: no claim, a range past its array, no output
  uint32_t mask = 0;
  bcir_rg_region r = g.g.regions[0];
  r.n_claims = 0;
  CHECK(bcir_rg_verify(p.view, &r, &g.g, nullptr, &mask) == BCIR_RG_ERR_INVALID);
  r = g.g.regions[0];
  r.map_first = g.g.n_maps;
  CHECK(bcir_rg_verify(p.view, &r, &g.g, nullptr, &mask) == BCIR_RG_ERR_INVALID);
  CHECK(bcir_rg_verify(p.view, &g.g.regions[0], &g.g, nullptr, nullptr) == BCIR_RG_ERR_INVALID);
  r = g.g.regions[0];
  r.kind = 7;
  CHECK(bcir_rg_verify(p.view, &r, &g.g, nullptr, &mask) == BCIR_RG_ERR_INVALID);
  // the floors: a claim with no candidate is OFFER; a floor past 64 bits is RANGE; a region with a claim the module
  // does not hold, or a dataflow region with no model, is INVALID
  std::vector<std::vector<bcir_rg_candidate>> cands(p.m.claims, std::vector<bcir_rg_candidate>(1));
  std::vector<bcir_rg_offer> offer;
  for (auto &c : cands) c[0].base[0] = 1, c[0].width = 1, offer.push_back({c.data(), 1});
  int64_t w[3][BCIR_RG_AXES] = {};
  for (auto &row : w) row[0] = 1;
  std::vector<int64_t> claim(p.m.claims), region(5), per(5);
  int64_t total = 0;
  auto floors = [&](const bcir_rg_graph *gg) {
    return bcir_rg_floors(p.view, gg, offer.data(), w, 0, nullptr, claim.data(), region.data(), per.data(), &total);
  };
  CHECK(floors(&g.g) == BCIR_RG_OK && total == 8);
  offer[3].n_candidates = 0;
  CHECK(floors(&g.g) == BCIR_RG_ERR_OFFER);
  offer[3].n_candidates = 1;
  cands[0][0].base[0] = INT64_MAX / 2;
  CHECK(floors(&g.g) == BCIR_RG_ERR_RANGE);
  cands[0][0].base[0] = 1;
  int64_t saved = g.claims[0];
  g.claims[0] = 999;
  CHECK(floors(&g.g) == BCIR_RG_ERR_INVALID);
  g.claims[0] = saved;
  g.regions[3].has_model = 0;
  CHECK(floors(&g.g) == BCIR_RG_ERR_INVALID);
  g.regions[3].has_model = 1;
  CHECK(floors(&g.g) == BCIR_RG_OK);
  CHECK(bcir_rg_floors(p.view, &g.g, offer.data(), w, 0, nullptr, claim.data(), region.data(), per.data(), nullptr) ==
        BCIR_RG_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_rg_graph_of(p.view, &broken, &g.g) == BCIR_RG_ERR_INVALID);
}

void test_determinism() {
  Pinned p;
  Graph a, b;
  CHECK(graph_of(p.view, a) == BCIR_RG_OK && graph_of(p.view, b) == BCIR_RG_OK);
  CHECK(graph_text(a.g) == graph_text(b.g));
}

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

template <class Call> void refused_in_turn(Call &&call) {
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  CHECK(call(&al, true) && probe.live == 0);
  CHECK(probe.attempts > 0);
  for (size_t fail = 1; fail <= probe.attempts; fail++) {
    Counting c;
    c.fail_at = fail;
    bcir_host_allocator f{&c, count_alloc, count_realloc, count_free};
    CHECK(call(&f, false) && c.live == 0);
  }
}

void test_every_allocation_refused_in_turn() {
  Pinned p;
  Graph sized;
  CHECK(graph_of(p.view, sized) == BCIR_RG_OK);
  refused_in_turn([&](const bcir_host_allocator *al, bool ok) {
    Graph g;
    g.regions.assign(8, bcir_rg_region{}), g.claims.assign(16, -7), g.maps.assign(8, {}), g.deps.assign(4, {});
    g.nest.assign(4, {}), g.firings.assign(8, {});
    g.g = {g.regions.data(), 0, 8, g.claims.data(), 0, 16, g.maps.data(), 0, 8, g.deps.data(), 0, 4,
           g.nest.data(), 0, 4, g.firings.data(), 0, 8};
    bcir_rg_status s = bcir_rg_graph_of(p.view, al, &g.g);
    if (ok) return s == BCIR_RG_OK;
    return s == BCIR_RG_ERR_NOMEM && g.g.n_regions == 0 && g.claims[0] == -7;  // nothing written
  });
  for (size_t r = 0; r < sized.g.n_regions; r++)
    refused_in_turn([&](const bcir_host_allocator *al, bool ok) {
      uint32_t mask = 77;
      bcir_rg_status s = bcir_rg_verify(p.view, &sized.g.regions[r], &sized.g, al, &mask);
      return ok ? s == BCIR_RG_OK && mask == 0 : s == BCIR_RG_ERR_NOMEM && mask == 77;
    });
  std::vector<std::vector<bcir_rg_candidate>> cands(p.m.claims, std::vector<bcir_rg_candidate>(1));
  std::vector<bcir_rg_offer> offer;
  for (auto &c : cands) c[0].base[0] = 1, c[0].width = 1, offer.push_back({c.data(), 1});
  int64_t w[3][BCIR_RG_AXES] = {};
  refused_in_turn([&](const bcir_host_allocator *al, bool ok) {
    std::vector<int64_t> claim(p.m.claims, -7), region(5, -7), per(5, -7);
    int64_t total = -7;
    bcir_rg_status s = bcir_rg_floors(p.view, &sized.g, offer.data(), w, 0, al, claim.data(), region.data(),
                                      per.data(), &total);
    return ok ? s == BCIR_RG_OK : s == BCIR_RG_ERR_NOMEM && total == -7 && claim[0] == -7 && region[0] == -7;
  });
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    std::ifstream in(argv[1]);
    if (!in) {
      std::fprintf(stderr, "test_regions: cannot read %s\n", argv[1]);
      return 2;
    }
    std::string line;
    while (std::getline(in, line)) std::printf("%s\n", answer(line).c_str());
    return 0;
  }
  test_the_oracles_regions();
  test_the_refusals_of_its_own();
  test_determinism();
  test_every_allocation_refused_in_turn();
  if (failures) {
    std::printf("test_regions: %d failures\n", failures);
    return 1;
  }
  std::printf("test_regions: OK\n");
  return 0;
}
