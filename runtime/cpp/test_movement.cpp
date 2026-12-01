//===- test_movement.cpp - data movement's contracts, and its text driver -----------------------------------------===//
//
// PORT-6 (bcir_movement.h). With no argument: the contracts -- the oracle's fixtures transformed, fitted and verified
// to its pinned answers, every refusal of every call, the verifier's findings on forgeries, the planner over a pricing
// table, determinism and every allocation refused in turn. With FILE: each line of FILE is one case, answered on one
// line in the words of bcir/tests/test_cpp_movement.py, which holds them to the oracle's `bcir/kbcir/movement.py`.
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "bcir_movement.h"

namespace {

int failures = 0;
#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                                   \
    }                                                                               \
  } while (0)

// --- the records, owned --------------------------------------------------------------------------------------------

// Every string and array a record points at lives in `store`, which never moves what it holds.
struct Store {
  std::deque<std::string> text;
  std::deque<std::vector<int64_t>> ints;
  std::deque<std::vector<size_t>> sizes;
  const char *str(std::string s) {
    text.push_back(std::move(s));
    return text.back().data();
  }
  const int64_t *arr(std::vector<int64_t> v) {
    ints.push_back(std::move(v));
    return ints.back().data();
  }
  const size_t *idx(std::vector<size_t> v) {
    sizes.push_back(std::move(v));
    return sizes.back().data();
  }
};

struct ModuleRec {
  std::vector<bcir_mv_resource> res;
  std::deque<std::vector<bcir_mv_claim>> claims;
  std::vector<bcir_mv_phase> phases;
  bcir_mv_module m{};
  void seal(const char *rest, size_t rest_length) {
    m = bcir_mv_module{phases.data(), phases.size(), res.data(), res.size(), rest, rest_length};
  }
};

struct SpecRec {
  std::vector<bcir_mv_bank> banks;
  std::vector<bcir_mv_link> links;
  bcir_mv_hardware hw{};
  std::vector<bcir_mv_home> homes;
  std::vector<bcir_mv_class> classes;
  std::vector<bcir_mv_codec> codecs;
  std::vector<bcir_mv_sites> sites;
  std::vector<int64_t> remat;
  bcir_mv_spec s{};
};

struct ChoiceRec {
  std::vector<bcir_mv_site> sites;
  std::vector<int64_t> remat, compress;
  bool has_sites = true;
  bcir_mv_choice c{};
  void seal() {
    c = bcir_mv_choice{has_sites ? sites.data() : nullptr, sites.size(), remat.data(), remat.size(), compress.data(),
                       compress.size()};
    static const bcir_mv_site none{};
    if (has_sites && sites.empty()) c.sites = &none;  // a choice of no sites, not `default_sites`
  }
};

// --- the driver's words ----------------------------------------------------------------------------------------------

struct Reader {
  std::istringstream in;
  Store &st;
  bool ok = true;
  Reader(const std::string &line, Store &s) : in(line), st(s) {}
  int64_t i() {
    long long v = 0;
    if (!(in >> v)) ok = false;
    return static_cast<int64_t>(v);
  }
  uint64_t u() {
    unsigned long long v = 0;
    if (!(in >> v)) ok = false;
    return static_cast<uint64_t>(v);
  }
  size_t z() { return static_cast<size_t>(u()); }
  // "-" or hex octets
  std::string hex() {
    std::string w;
    if (!(in >> w)) {
      ok = false;
      return {};
    }
    if (w == "-") return {};
    std::string out;
    for (size_t k = 0; k + 1 < w.size(); k += 2) out.push_back(static_cast<char>(std::stoi(w.substr(k, 2), nullptr, 16)));
    return out;
  }
  std::pair<const char *, size_t> text() {
    std::string s = hex();
    size_t n = s.size();
    return {st.str(std::move(s)), n};
  }
};

void read_module(Reader &r, ModuleRec &m) {
  size_t nres = r.z();
  for (size_t k = 0; k < nres && r.ok; k++) {
    bcir_mv_resource x{};
    x.rid = r.i();
    x.domain = static_cast<int32_t>(r.i());
    x.count = r.i();
    x.elem_bytes = r.i();
    x.align = r.i();
    x.map_gen = r.i();
    x.data_gen = r.i();
    std::tie(x.shape, x.shape_length) = r.text();
    std::tie(x.rest, x.rest_length) = r.text();
    m.res.push_back(x);
  }
  auto [mrest, mrest_n] = r.text();
  size_t np = r.z();
  for (size_t p = 0; p < np && r.ok; p++) {
    bcir_mv_phase ph{};
    ph.id = r.i();
    size_t nd = r.z();
    std::vector<int64_t> deps;
    for (size_t k = 0; k < nd; k++) deps.push_back(r.i());
    ph.n_deps = nd;
    ph.deps = r.st.arr(std::move(deps));
    std::tie(ph.rest, ph.rest_length) = r.text();
    size_t nc = r.z();
    m.claims.emplace_back();
    for (size_t k = 0; k < nc && r.ok; k++) {
      bcir_mv_claim c{};
      c.id = r.i();
      c.opcode = static_cast<int32_t>(r.i());
      c.hazard = static_cast<int32_t>(r.i());
      c.domain = static_cast<int32_t>(r.i());
      c.volatile_ = static_cast<int32_t>(r.i());
      c.dynamic = static_cast<int32_t>(r.i());
      c.count = r.i();
      c.tolerance_ulp = r.i();
      c.quantized_bits = r.i();
      std::tie(c.op, c.op_length) = r.text();
      size_t nrd = r.z();
      std::vector<int64_t> rd;
      for (size_t j = 0; j < nrd; j++) rd.push_back(r.i());
      size_t nwr = r.z();
      std::vector<int64_t> wr;
      for (size_t j = 0; j < nwr; j++) wr.push_back(r.i());
      c.n_reads = nrd;
      c.reads = r.st.arr(std::move(rd));
      c.n_writes = nwr;
      c.writes = r.st.arr(std::move(wr));
      std::tie(c.rest, c.rest_length) = r.text();
      m.claims.back().push_back(c);
    }
    ph.n_claims = m.claims.back().size();
    ph.claims = m.claims.back().data();
    m.phases.push_back(ph);
  }
  m.seal(mrest, mrest_n);
}

void read_spec(Reader &r, SpecRec &s) {
  std::tie(s.hw.digest, s.hw.digest_length) = r.text();
  size_t nb = r.z();
  for (size_t k = 0; k < nb && r.ok; k++) {
    bcir_mv_bank b{};
    std::tie(b.name, b.name_length) = r.text();
    b.domain = static_cast<int32_t>(r.i());
    b.allocatable = r.i();
    b.alignment = r.i();
    s.banks.push_back(b);
  }
  size_t nl = r.z();
  for (size_t k = 0; k < nl && r.ok; k++) {
    bcir_mv_link l{};
    l.source = r.z();
    l.destination = r.z();
    l.latency_ns = r.i();
    s.links.push_back(l);
  }
  s.hw.banks = s.banks.data();
  s.hw.n_banks = s.banks.size();
  s.hw.links = s.links.data();
  s.hw.n_links = s.links.size();
  size_t n = r.z();
  for (size_t k = 0; k < n; k++) {
    int64_t rid = r.i();
    s.homes.push_back({rid, r.z()});
  }
  n = r.z();
  for (size_t k = 0; k < n; k++) {
    int64_t rid = r.i();
    s.classes.push_back({rid, static_cast<int32_t>(r.i())});
  }
  n = r.z();
  for (size_t k = 0; k < n; k++) {
    int64_t rid = r.i();
    s.codecs.push_back({rid, static_cast<int32_t>(r.i())});
  }
  n = r.z();
  for (size_t k = 0; k < n && r.ok; k++) {
    bcir_mv_sites x{};
    x.claim = r.i();
    size_t nb2 = r.z();
    std::vector<size_t> banks;
    for (size_t j = 0; j < nb2; j++) banks.push_back(r.z());
    x.n_banks = nb2;
    x.banks = r.st.idx(std::move(banks));
    s.sites.push_back(x);
  }
  int64_t deadline = r.i();
  n = r.z();
  for (size_t k = 0; k < n; k++) s.remat.push_back(r.i());
  int32_t max_hops = static_cast<int32_t>(r.i());
  s.s = bcir_mv_spec{&s.hw,           s.homes.data(),  s.homes.size(), s.classes.data(), s.classes.size(),
                     s.codecs.data(), s.codecs.size(), s.sites.data(), s.sites.size(),   deadline,
                     s.remat.data(),  s.remat.size(),  max_hops};
}

void read_choice(Reader &r, ChoiceRec &c) {
  c.has_sites = r.i() != 0;
  size_t n = r.z();
  for (size_t k = 0; k < n; k++) {
    int64_t cid = r.i();
    c.sites.push_back({cid, r.z()});
  }
  n = r.z();
  for (size_t k = 0; k < n; k++) c.remat.push_back(r.i());
  n = r.z();
  for (size_t k = 0; k < n; k++) c.compress.push_back(r.i());
  c.seal();
}

// A transform, written: the buffers sized by a first call that reports the counts.
struct TransformBuf {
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
    t = bcir_mv_transform{phases.data(),    0, phases.size(),    deps.data(),   0, deps.size(),   claims.data(),
                          0,                claims.size(),       operands.data(), 0, operands.size(), copies.data(),
                          0,                copies.size(),       moves.data(),  0, moves.size(),  route.data(),
                          0,                route.size(),        evictions.data(), 0, evictions.size()};
  }
};

std::string transform_words(const bcir_mv_transform &t) {
  std::ostringstream o;
  o << "ok";
  for (size_t i = 0; i < t.n_phases; i++) {
    const bcir_mv_tphase &p = t.phases[i];
    o << " P " << p.id << ' ' << p.role << ' ' << p.anchor << ' ' << p.n_deps;
    for (size_t k = 0; k < p.n_deps; k++) o << ' ' << t.deps[p.dep_first + k];
    o << ' ' << p.n_claims;
    for (size_t k = 0; k < p.n_claims; k++) {
      const bcir_mv_tclaim &c = t.claims[p.claim_first + k];
      o << " C " << c.id << ' ' << c.origin << ' ' << c.source << ' ' << c.domain << ' ' << c.count << ' ' << c.far
        << ' ' << c.src_bank << ' ' << c.dst_bank << ' ' << c.n_reads;
      for (size_t j = 0; j < c.n_reads; j++) o << ' ' << t.operands[c.operand_first + j];
      o << ' ' << c.n_writes;
      for (size_t j = 0; j < c.n_writes; j++) o << ' ' << t.operands[c.operand_first + c.n_reads + j];
    }
  }
  for (size_t i = 0; i < t.n_copies; i++) {
    const bcir_mv_copy &c = t.copies[i];
    o << " Y " << c.rid << ' ' << c.logical << ' ' << c.bank << ' ' << c.episode;
  }
  for (size_t i = 0; i < t.n_moves; i++) {
    const bcir_mv_move &m = t.moves[i];
    o << " M " << m.claim << ' ' << m.rid << ' ' << m.src_bank << ' ' << m.dst_bank << ' ' << m.src_copy << ' '
      << m.dst_copy << ' ' << m.n_route;
    for (size_t k = 0; k < m.n_route; k++) o << ' ' << t.route[m.route_first + k];
    o << ' ' << m.kind << ' ' << m.coherence << ' ' << m.version << ' ' << m.size_bytes << ' ' << m.producer << ' '
      << m.bits << ' ' << m.cert << ' ' << m.after << ' ' << m.before << ' ' << m.flags;
  }
  for (size_t i = 0; i < t.n_evictions; i++) {
    const bcir_mv_eviction &e = t.evictions[i];
    o << " E " << e.rid << ' ' << e.bank << ' ' << e.phase;
  }
  return o.str();
}

std::string refusal_words(const bcir_mv_refusal &r) {
  std::ostringstream o;
  o << "refused " << r.reason << ' ' << r.a << ' ' << r.b << ' ' << r.c;
  return o.str();
}

template <class Call> std::string run_transform(Call call) {
  TransformBuf b;
  bcir_mv_refusal why{};
  bcir_mv_status s = call(&b.t, &why);
  if (s == BCIR_MV_ERR_REFUSED) return refusal_words(why);
  if (s == BCIR_MV_ERR_CAPACITY) {
    b.size_to(b.t);
    s = call(&b.t, &why);
  }
  if (s != BCIR_MV_OK) return "status " + std::to_string(s);
  return transform_words(b.t);
}

// The planner's pricing, read from a table the oracle's run recorded.
struct Table {
  std::map<std::tuple<std::vector<size_t>, std::vector<int64_t>, std::vector<int64_t>>, std::tuple<int, int64_t, int64_t>>
      price;
  std::map<std::tuple<int64_t, size_t, int64_t>, int64_t> standalone;
  std::map<std::pair<int64_t, int64_t>, int64_t> transfer;
  int misses = 0;
};
int price_cb(void *ctx, const bcir_mv_choice *c, const bcir_mv_transform *fitted, int64_t *makespan, int64_t *serial) {
  Table &t = *static_cast<Table *>(ctx);
  (void)fitted;
  std::vector<size_t> sites;
  for (size_t i = 0; i < c->n_sites; i++) sites.push_back(c->sites[i].bank);
  std::vector<int64_t> rm(c->remat, c->remat + c->n_remat), cp(c->compress, c->compress + c->n_compress);
  auto it = t.price.find({sites, rm, cp});
  if (it == t.price.end()) {
    t.misses++;
    return -1;
  }
  auto [feasible, m, s] = it->second;
  *makespan = m;
  *serial = s;
  return feasible;
}
int standalone_cb(void *ctx, int64_t claim, size_t bank, int64_t phase, int64_t *cost) {
  Table &t = *static_cast<Table *>(ctx);
  auto it = t.standalone.find({claim, bank, phase});
  if (it == t.standalone.end()) {
    t.misses++;
    return -1;
  }
  *cost = it->second;
  return 1;
}
int transfer_cb(void *ctx, int64_t rid, int64_t phase, int64_t *units) {
  Table &t = *static_cast<Table *>(ctx);
  auto it = t.transfer.find({rid, phase});
  if (it == t.transfer.end()) {
    t.misses++;
    return -1;
  }
  *units = it->second;
  return 1;
}

std::string priced_words(const bcir_mv_priced &p, size_t n) {
  std::ostringstream o;
  o << ' ' << p.feasible;
  if (!p.feasible) return o.str();
  o << ' ' << p.makespan << ' ' << p.serial;
  for (size_t i = 0; i < n; i++) o << ' ' << p.sites[i];
  o << " | " << p.n_remat;
  for (size_t i = 0; i < p.n_remat; i++) o << ' ' << p.remat[i];
  o << ' ' << p.n_compress;
  for (size_t i = 0; i < p.n_compress; i++) o << ' ' << p.compress[i];
  return o.str();
}

std::string answer(const std::string &line) {
  Store st;
  Reader r(line, st);
  std::string kind;
  r.in >> kind;
  if (kind == "D") {
    SpecRec s;
    read_spec(r, s);
    uint64_t d = 0;
    bcir_mv_status got = bcir_mv_spec_digest(&s.s, nullptr, &d);
    return got == BCIR_MV_OK ? "digest " + std::to_string(d) : "status " + std::to_string(got);
  }
  if (kind == "R") {
    SpecRec s;
    read_spec(r, s);
    size_t a = r.z(), b = r.z();
    size_t route[32];
    size_t n = 0;
    int32_t found = 0;
    bcir_mv_status got = bcir_mv_route(&s.s, a, b, nullptr, route, 32, &n, &found);
    if (got != BCIR_MV_OK) return "status " + std::to_string(got);
    if (!found) return "route none";
    std::string o = "route";
    for (size_t k = 0; k < n; k++) o += ' ' + std::to_string(route[k]);
    return o;
  }
  if (kind == "T" || kind == "F") {
    ModuleRec m;
    read_module(r, m);
    SpecRec s;
    read_spec(r, s);
    ChoiceRec c;
    read_choice(r, c);
    if (kind == "T") {
      size_t n = r.z();
      std::vector<bcir_mv_eviction> ev;
      for (size_t k = 0; k < n; k++) {
        bcir_mv_eviction e{};
        e.rid = r.i();
        e.bank = r.z();
        e.phase = r.i();
        ev.push_back(e);
      }
      if (!r.ok) return "unread";
      return run_transform([&](bcir_mv_transform *t, bcir_mv_refusal *why) {
        return bcir_mv_transform_of(&m.m, &s.s, &c.c, ev.data(), ev.size(), nullptr, t, why);
      });
    }
    size_t max_ev = r.z();
    if (!r.ok) return "unread";
    return run_transform([&](bcir_mv_transform *t, bcir_mv_refusal *why) {
      return bcir_mv_fit(&m.m, &s.s, &c.c, max_ev, nullptr, t, why);
    });
  }
  if (kind == "V") {
    ModuleRec src;
    read_module(r, src);
    SpecRec s;
    read_spec(r, s);
    ModuleRec m;
    read_module(r, m);
    size_t ne = r.z();
    std::vector<bcir_mv_edge> edges;
    for (size_t k = 0; k < ne && r.ok; k++) {
      bcir_mv_edge e{};
      e.rid = r.i();
      std::tie(e.src_bank, e.src_bank_length) = r.text();
      std::tie(e.dst_bank, e.dst_bank_length) = r.text();
      e.offset = r.i();
      e.size_bytes = r.i();
      std::tie(e.route, e.route_length) = r.text();
      e.kind = static_cast<int32_t>(r.i());
      e.coherence = static_cast<int32_t>(r.i());
      e.map_gen = r.i();
      e.data_gen = r.i();
      e.after_claim = r.i();
      e.before_claim = r.i();
      e.claim = r.i();
      e.version = r.i();
      e.flags = static_cast<uint32_t>(r.u());
      e.producer = r.i();
      e.bits = static_cast<int32_t>(r.i());
      e.cert = r.u();
      edges.push_back(e);
    }
    size_t nl = r.z();
    std::vector<bcir_mv_lifetime> lts;
    for (size_t k = 0; k < nl && r.ok; k++) {
      bcir_mv_lifetime lt{};
      lt.rid = r.i();
      std::tie(lt.bank, lt.bank_length) = r.text();
      lt.offset = r.i();
      lt.size_bytes = r.i();
      lts.push_back(lt);
    }
    bcir_mv_plan_record plan{edges.data(), edges.size(), lts.data(), lts.size(), 0, 0, 0, 0};
    plan.source_hash = r.u();
    plan.spec_hash = r.u();
    plan.module_hash = r.u();
    plan.makespan = r.i();
    uint64_t digest = r.u();
    if (!r.ok) return "unread";
    size_t n = 0;
    bcir_mv_status got = bcir_mv_verify(&src.m, &s.s, &m.m, &plan, digest, nullptr, nullptr, 0, &n);
    std::vector<bcir_mv_diagnostic> found(n);
    if (got == BCIR_MV_ERR_CAPACITY)
      got = bcir_mv_verify(&src.m, &s.s, &m.m, &plan, digest, nullptr, found.data(), found.size(), &n);
    if (got != BCIR_MV_OK) return "status " + std::to_string(got);
    std::ostringstream o;
    o << "findings " << n;
    for (size_t k = 0; k < n; k++) {
      o << " ; " << found[k].law << ' ' << found[k].message;
      for (size_t j = 0; j < found[k].n_args; j++) o << ' ' << found[k].args[j];
    }
    return o.str();
  }
  if (kind == "P") {
    ModuleRec m;
    read_module(r, m);
    SpecRec s;
    read_spec(r, s);
    int32_t method = static_cast<int32_t>(r.i());
    uint64_t budget = r.u();
    Table t;
    size_t np = r.z();
    for (size_t k = 0; k < np && r.ok; k++) {
      size_t ns = r.z();
      std::vector<size_t> sites;
      for (size_t j = 0; j < ns; j++) sites.push_back(r.z());
      size_t nr = r.z();
      std::vector<int64_t> rm, cp;
      for (size_t j = 0; j < nr; j++) rm.push_back(r.i());
      size_t nc = r.z();
      for (size_t j = 0; j < nc; j++) cp.push_back(r.i());
      int feasible = static_cast<int>(r.i());
      int64_t mk = r.i(), se = r.i();
      t.price[{sites, rm, cp}] = {feasible, mk, se};
    }
    size_t ns = r.z();
    for (size_t k = 0; k < ns; k++) {
      int64_t cid = r.i();
      size_t bank = r.z();
      int64_t phase = r.i();
      t.standalone[{cid, bank, phase}] = r.i();
    }
    size_t nx = r.z();
    for (size_t k = 0; k < nx; k++) {
      int64_t rid = r.i();
      int64_t phase = r.i();
      t.transfer[{rid, phase}] = r.i();
    }
    if (!r.ok) return "unread";
    bcir_mv_pricing pricing{&t, price_cb, standalone_cb, transfer_cb};
    size_t n_claims = 0;
    for (const auto &p : m.phases) n_claims += p.n_claims;
    std::vector<int64_t> ids(n_claims);
    std::vector<std::vector<size_t>> sites(4, std::vector<size_t>(n_claims));
    std::vector<std::vector<int64_t>> rm(4, std::vector<int64_t>(s.remat.size() + 1)),
        cp(4, std::vector<int64_t>(s.codecs.size() + 1));
    bcir_mv_plan_result res{};
    res.n_claims = n_claims;
    res.claim_ids = ids.data();
    bcir_mv_priced *ps[] = {&res.best, &res.home, &res.sequential, &res.greedy};
    for (int k = 0; k < 4; k++) {
      ps[k]->sites = sites[k].data();
      ps[k]->remat = rm[k].data();
      ps[k]->compress = cp[k].data();
    }
    bcir_mv_status got = bcir_mv_plan(&m.m, &s.s, &pricing, method, budget, nullptr, &res);
    if (t.misses) return "misses " + std::to_string(t.misses);
    if (got == BCIR_MV_ERR_REFUSED) return "refused";
    if (got != BCIR_MV_OK) return "status " + std::to_string(got);
    std::ostringstream o;
    o << "plan " << res.method << ' ' << res.optimum << ' ' << res.evaluated << ' ' << res.space << ' '
      << res.n_claims;
    for (size_t k = 0; k < res.n_claims; k++) o << ' ' << ids[k];
    for (int k = 0; k < 4; k++) o << " ;" << priced_words(*ps[k], res.n_claims);
    return o.str();
  }
  return "unknown " + kind;
}

int drive(const char *path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "test_movement: cannot read %s\n", path);
    return 2;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::string out = answer(line);
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fputc('\n', stdout);
  }
  return 0;
}

int contracts();

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  return contracts();
}

namespace {

// --- the contracts -------------------------------------------------------------------------------------------------

// The oracle's fixtures (bcir/tests/movement_fixtures.py) in the driver's words, each with the oracle's answer
// (every other field of a record spelled empty: equal records spell it alike): a fetch and a writeback, a stream's
// Belady evictions (and the refusal when one eviction is too few), the spec's digest, a remat, a route staged
// through RAM, a compressed transfer, the planner's exact search over the oracle's prices, a refused write of an
// immutable resource, a clean verdict and a forged version, and the three forged transforms the oracle answers
// with a verdict since PORT-6 (a remat's foreign producer, a phase declared twice hiding a claim, a claim declared
// twice).
struct Pinned { const char *name, *line, *want; };
const Pinned kPinned[] = {
    {"writeback.T",
     "T 2 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 2 0 0 - 1 10 3 0 0 0 0 4096 0 0 766563746f722e616464 2 1 2 1 1 - 1 1 0 - 1 11 3 0 0 0 0 4096 0 0"
     " 766563746f722e616464 2 1 2 1 1 - 3635356637356332633035316365303934333234323137343438366132663638313463"
     "6364346362613631303733613735363339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 "
     "64 2 0 1 1000 1 0 1000 0 1 2 0 0 0 0 0 3 1 2 10 1 11 1 0 0 0",
     "ok P 2 1 0 0 1 C 12 1 -1 5 4096 1 0 1 1 1 1 3 P 0 0 0 1 2 1 C 10 0 10 5 4096 0 0 0 2 3 2 1 3 P 1 0 1 1 0"
     " 1 C 11 0 11 5 4096 0 0 0 2 3 2 1 3 P 3 3 -1 3 0 1 2 1 C 13 1 -1 0 4096 1 1 0 1 3 1 1 Y 1 1 0 0 Y 2 2 1 "
     "0 Y 3 1 1 1 M 12 1 0 1 1 3 2 0 1 0 0 0 16384 -1 0 0 0 10 10 M 13 1 1 0 3 1 2 1 0 0 1 2 16384 -1 0 0 11 0"
     " 9"},
    {"stream.F",
     "F 5 1 0 16384 4 64 0 0 282831363338342c292c2027736f612729 - 2 0 16384 4 64 0 0 282831363338342c292c20277"
     "36f612729 - 3 0 16384 4 64 0 0 282831363338342c292c2027736f612729 - 4 0 16384 4 64 0 0 282831363338342c2"
     "92c2027736f612729 - 50 5 16384 4 64 0 0 282831363338342c292c2027736f612729 - - 8 0 0 - 1 100 3 0 0 0 0 1"
     "6384 0 0 766563746f722e616464 2 1 50 1 50 - 1 1 0 - 1 101 3 0 0 0 0 16384 0 0 766563746f722e616464 2 2 5"
     "0 1 50 - 2 1 1 - 1 102 3 0 0 0 0 16384 0 0 766563746f722e616464 2 3 50 1 50 - 3 1 2 - 1 103 3 0 0 0 0 16"
     "384 0 0 766563746f722e616464 2 4 50 1 50 - 4 1 3 - 1 104 3 0 0 0 0 16384 0 0 766563746f722e616464 2 1 50"
     " 1 50 - 5 1 4 - 1 105 3 0 0 0 0 16384 0 0 766563746f722e616464 2 2 50 1 50 - 6 1 5 - 1 106 3 0 0 0 0 163"
     "84 0 0 766563746f722e616464 2 3 50 1 50 - 7 1 6 - 1 107 3 0 0 0 0 16384 0 0 766563746f722e616464 2 4 50 "
     "1 50 - 3561316232333539336162396362353330616566343863333539306231393865393036373930303561646236386561616"
     "4313139346336393761366133656264 2 72616d 0 1073741824 64 68626d 5 200704 64 2 0 1 1000 1 0 1000 0 4 1 0 "
     "2 0 3 0 4 0 0 8 100 1 1 101 1 1 102 1 1 103 1 1 104 1 1 105 1 1 106 1 1 107 1 1 0 0 3 1 8 100 1 101 1 10"
     "2 1 103 1 104 1 105 1 106 1 107 1 0 0 64",
     "ok P 8 1 0 0 1 C 108 1 -1 5 16384 1 0 1 1 1 1 51 P 0 0 0 1 8 1 C 100 0 100 5 16384 0 0 0 2 51 50 1 50 P "
     "9 1 1 1 0 1 C 109 1 -1 5 16384 1 0 1 1 2 1 52 P 1 0 1 2 0 9 1 C 101 0 101 5 16384 0 0 0 2 52 50 1 50 P 1"
     "0 1 2 1 1 1 C 110 1 -1 5 16384 1 0 1 1 3 1 53 P 2 0 2 2 1 10 1 C 102 0 102 5 16384 0 0 0 2 53 50 1 50 P "
     "11 1 3 1 2 1 C 111 1 -1 5 16384 1 0 1 1 4 1 54 P 3 0 3 2 2 11 1 C 103 0 103 5 16384 0 0 0 2 54 50 1 50 P"
     " 4 0 4 1 3 1 C 104 0 104 5 16384 0 0 0 2 51 50 1 50 P 12 1 5 1 4 1 C 112 1 -1 5 16384 1 0 1 1 2 1 55 P 5"
     " 0 5 2 4 12 1 C 105 0 105 5 16384 0 0 0 2 55 50 1 50 P 13 1 6 1 5 1 C 113 1 -1 5 16384 1 0 1 1 3 1 56 P "
     "6 0 6 2 5 13 1 C 106 0 106 5 16384 0 0 0 2 56 50 1 50 P 7 0 7 1 6 1 C 107 0 107 5 16384 0 0 0 2 54 50 1 "
     "50 Y 1 1 0 0 Y 2 2 0 0 Y 3 3 0 0 Y 4 4 0 0 Y 50 50 1 0 Y 51 1 1 1 Y 52 2 1 1 Y 53 3 1 1 Y 54 4 1 1 Y 55 "
     "2 1 2 Y 56 3 1 2 M 108 1 0 1 1 51 2 0 1 0 0 0 65536 -1 0 0 0 100 10 M 109 2 0 1 2 52 2 0 1 0 0 0 65536 -"
     "1 0 0 0 101 10 M 110 3 0 1 3 53 2 0 1 0 0 0 65536 -1 0 0 0 102 10 M 111 4 0 1 4 54 2 0 1 0 0 0 65536 -1 "
     "0 0 0 103 10 M 112 2 0 1 2 55 2 0 1 0 0 0 65536 -1 0 0 0 105 10 M 113 3 0 1 3 56 2 0 1 0 0 0 65536 -1 0 "
     "0 0 106 10 E 2 1 2 E 3 1 3"},
    {"stream.F.one",
     "F 5 1 0 16384 4 64 0 0 282831363338342c292c2027736f612729 - 2 0 16384 4 64 0 0 282831363338342c292c20277"
     "36f612729 - 3 0 16384 4 64 0 0 282831363338342c292c2027736f612729 - 4 0 16384 4 64 0 0 282831363338342c2"
     "92c2027736f612729 - 50 5 16384 4 64 0 0 282831363338342c292c2027736f612729 - - 8 0 0 - 1 100 3 0 0 0 0 1"
     "6384 0 0 766563746f722e616464 2 1 50 1 50 - 1 1 0 - 1 101 3 0 0 0 0 16384 0 0 766563746f722e616464 2 2 5"
     "0 1 50 - 2 1 1 - 1 102 3 0 0 0 0 16384 0 0 766563746f722e616464 2 3 50 1 50 - 3 1 2 - 1 103 3 0 0 0 0 16"
     "384 0 0 766563746f722e616464 2 4 50 1 50 - 4 1 3 - 1 104 3 0 0 0 0 16384 0 0 766563746f722e616464 2 1 50"
     " 1 50 - 5 1 4 - 1 105 3 0 0 0 0 16384 0 0 766563746f722e616464 2 2 50 1 50 - 6 1 5 - 1 106 3 0 0 0 0 163"
     "84 0 0 766563746f722e616464 2 3 50 1 50 - 7 1 6 - 1 107 3 0 0 0 0 16384 0 0 766563746f722e616464 2 4 50 "
     "1 50 - 3561316232333539336162396362353330616566343863333539306231393865393036373930303561646236386561616"
     "4313139346336393761366133656264 2 72616d 0 1073741824 64 68626d 5 200704 64 2 0 1 1000 1 0 1000 0 4 1 0 "
     "2 0 3 0 4 0 0 8 100 1 1 101 1 1 102 1 1 103 1 1 104 1 1 105 1 1 106 1 1 107 1 1 0 0 3 1 8 100 1 101 1 10"
     "2 1 103 1 104 1 105 1 106 1 107 1 0 0 1",
     "refused 11 1 0 0"},
    {"stream.D",
     "D 356131623233353933616239636235333061656634386333353930623139386539303637393030356164623638656161643131"
     "39346336393761366133656264 2 72616d 0 1073741824 64 68626d 5 200704 64 2 0 1 1000 1 0 1000 0 4 1 0 2 0 3"
     " 0 4 0 0 8 100 1 1 101 1 1 102 1 1 103 1 1 104 1 1 105 1 1 106 1 1 107 1 1 0 0 3",
     "digest 12108536378134717600"},
    {"remat.F",
     "F 4 1 5 32768 4 64 0 0 282833323736382c292c2027736f612729 - 2 0 32768 4 64 0 0 282833323736382c292c20277"
     "36f612729 - 3 5 32768 4 64 0 0 282833323736382c292c2027736f612729 - 4 0 16 4 64 0 0 282831362c292c202773"
     "6f612729 - - 3 0 0 - 1 10 5 0 0 0 0 32768 0 0 766563746f722e737175617265 1 1 1 2 - 1 1 0 - 1 11 3 0 0 0 "
     "0 32768 0 0 7265647563652e73756d 1 2 1 4 - 2 1 1 - 1 12 3 0 0 0 0 32768 0 0 766563746f722e616464 2 2 1 1"
     " 3 - 363535663735633263303531636530393433323432313734343836613266363831346363643463626136313037336137353"
     "63339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 64 2 0 1 1000 1 0 1000 0 2 1 "
     "0 2 1 0 3 10 1 0 11 1 0 12 1 1 0 1 2 3 1 3 10 0 11 0 12 1 1 2 0 64",
     "ok P 3 1 0 0 1 C 13 1 -1 0 32768 1 1 0 1 1 1 5 P 0 0 0 1 3 1 C 10 0 10 0 32768 0 0 0 1 5 1 2 P 1 0 1 1 0"
     " 1 C 11 0 11 0 32768 0 0 0 1 2 1 4 P 4 1 2 1 1 1 C 14 2 10 5 32768 0 0 0 1 1 1 6 P 2 0 2 2 1 4 1 C 12 0 "
     "12 5 32768 0 0 0 2 6 1 1 3 Y 1 1 1 0 Y 2 2 0 0 Y 3 3 1 0 Y 4 4 0 0 Y 5 1 0 1 Y 6 2 1 1 M 13 1 1 0 1 5 2 "
     "1 0 0 0 0 131072 -1 0 0 0 10 10 M 14 2 1 1 0 6 1 1 3 0 1 131072 10 0 9209477764343709698 0 12 14"},
    {"staged.T",
     "T 2 1 2 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 1 0 0 - 1 10 3 0 5 0 0 4096 0 0 766563746f722e636f7079 1 1 1 2 - 6338613039356266623230646265366"
     "2386136346362313334636365323965363830386261386463636334383036633534323232303965363966613234663433 3 7261"
     "6d 0 1073741824 64 68626d 5 1073741824 64 737364 2 1073741824 64 4 0 1 1000 1 0 1000 2 0 5000 0 2 5000 0"
     " 1 1 0 0 1 10 1 1 0 0 3 1 1 10 1 0 0 0",
     "ok P 1 1 0 0 2 C 11 1 -1 0 4096 1 2 0 1 1 1 3 C 12 1 -1 5 4096 1 0 1 1 3 1 4 P 0 0 0 1 1 1 C 10 0 10 5 4"
     "096 0 0 0 1 4 1 2 Y 1 1 2 0 Y 2 2 1 0 Y 3 1 0 1 Y 4 1 1 1 M 11 1 2 0 1 3 3 2 0 1 2 0 0 16384 -1 0 0 0 12"
     " 10 M 12 1 0 1 3 4 3 2 0 1 2 0 0 16384 -1 0 0 11 10 11"},
    {"staged.R",
     "R 633861303935626662323064626536623861363463623133346363653239653638303862613864636363343830366335343232"
     "32303965363966613234663433 3 72616d 0 1073741824 64 68626d 5 1073741824 64 737364 2 1073741824 64 4 0 1 "
     "1000 1 0 1000 2 0 5000 0 2 5000 0 1 1 0 0 1 10 1 1 0 0 3 2 1",
     "route 2 0 1"},
    {"compressed.T",
     "T 2 1 0 32768 4 64 0 0 282833323736382c292c2027736f612729 - 2 5 32768 4 64 0 0 282833323736382c292c20277"
     "36f612729 - - 1 0 0 - 1 10 5 0 0 0 0 32768 8 0 766563746f722e7363616c65 1 1 1 2 - 3635356637356332633035"
     "31636530393433323432313734343836613266363831346363643463626136313037336137353633393362366632616430356333"
     "66 2 72616d 0 1073741824 64 68626d 5 1073741824 64 2 0 1 1000 1 0 1000 0 1 1 0 1 1 8 1 10 1 1 0 0 3 1 1 "
     "10 1 0 1 1 0",
     "ok P 1 1 0 0 1 C 11 1 -1 5 8192 1 0 1 1 1 1 3 P 0 0 0 1 1 1 C 10 0 10 5 32768 0 0 0 1 3 1 2 Y 1 1 0 0 Y "
     "2 2 1 0 Y 3 1 1 1 M 11 1 0 1 1 3 2 0 1 4 0 0 131072 -1 8 13189010288904260653 0 10 10"},
    {"compressed.P",
     "P 2 1 0 32768 4 64 0 0 282833323736382c292c2027736f612729 - 2 5 32768 4 64 0 0 282833323736382c292c20277"
     "36f612729 - - 1 0 0 - 1 10 5 0 0 0 0 32768 8 0 766563746f722e7363616c65 1 1 1 2 - 3635356637356332633035"
     "31636530393433323432313734343836613266363831346363643463626136313037336137353633393362366632616430356333"
     "66 2 72616d 0 1073741824 64 68626d 5 1073741824 64 2 0 1 1000 1 0 1000 0 1 1 0 1 1 8 1 10 1 1 0 0 3 0 40"
     "96 3 1 0 0 0 0 0 0 1 1 0 0 1 229376 229376 1 1 0 1 1 1 103424 103424 1 10 1 0 61440 1 1 0 32784",
     "plan 1 1 5 2 1 10 ; 1 103424 103424 1 | 0 1 1 ; 0 ; 1 229376 229376 1 | 0 0 ; 1 229376 229376 1 | 0 0"},
    {"writeback.immutable",
     "T 2 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 2 0 0 - 1 10 3 0 0 0 0 4096 0 0 766563746f722e616464 2 1 2 1 1 - 1 1 0 - 1 11 3 0 0 0 0 4096 0 0"
     " 766563746f722e616464 2 1 2 1 1 - 3635356637356332633035316365303934333234323137343438366132663638313463"
     "6364346362613631303733613735363339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 "
     "64 2 0 1 1000 1 0 1000 0 1 1 0 0 0 0 0 3 1 2 10 1 11 1 0 0 0",
     "refused 5 10 1 0"},
    {"writeback.V",
     "V 2 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 2 0 0 - 1 10 3 0 0 0 0 4096 0 0 766563746f722e616464 2 1 2 1 1 - 1 1 0 - 1 11 3 0 0 0 0 4096 0 0"
     " 766563746f722e616464 2 1 2 1 1 - 3635356637356332633035316365303934333234323137343438366132663638313463"
     "6364346362613631303733613735363339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 "
     "64 2 0 1 1000 1 0 1000 0 1 2 0 0 0 0 0 3 3 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096"
     " 4 64 0 0 2828343039362c292c2027736f612729 - 3 5 4096 4 64 0 0 2828343039362c292c2027736f612729 - - 4 2 "
     "0 - 1 12 3 0 5 0 0 4096 0 0 6d656d2e6d6f76652e6661723a72616d2d3e68626d 1 1 1 3 - 0 1 2 - 1 10 3 0 5 0 0 "
     "4096 0 0 766563746f722e616464 2 3 2 1 3 - 1 1 0 - 1 11 3 0 5 0 0 4096 0 0 766563746f722e616464 2 3 2 1 3"
     " - 3 3 0 1 2 - 1 13 3 0 0 0 0 4096 0 0 6d656d2e6d6f76652e6661723a68626d2d3e72616d 1 3 1 1 - 2 1 72616d 6"
     "8626d 0 16384 72616d3e68626d 0 0 0 0 0 10 12 0 10 0 0 0 1 68626d 72616d 0 16384 68626d3e72616d 0 1 0 0 1"
     "1 0 13 2 9 0 0 0 3 1 72616d 0 16384 2 68626d 16384 16384 3 68626d 0 16384 2939311248563362301 4505635651"
     "024325876 5466809198040178429 46720 2939311248563362301",
     "findings 0"},
    {"writeback.V.version",
     "V 2 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 2 0 0 - 1 10 3 0 0 0 0 4096 0 0 766563746f722e616464 2 1 2 1 1 - 1 1 0 - 1 11 3 0 0 0 0 4096 0 0"
     " 766563746f722e616464 2 1 2 1 1 - 3635356637356332633035316365303934333234323137343438366132663638313463"
     "6364346362613631303733613735363339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 "
     "64 2 0 1 1000 1 0 1000 0 1 2 0 0 0 0 0 3 3 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096"
     " 4 64 0 0 2828343039362c292c2027736f612729 - 3 5 4096 4 64 0 0 2828343039362c292c2027736f612729 - - 4 2 "
     "0 - 1 12 3 0 5 0 0 4096 0 0 6d656d2e6d6f76652e6661723a72616d2d3e68626d 1 1 1 3 - 0 1 2 - 1 10 3 0 5 0 0 "
     "4096 0 0 766563746f722e616464 2 3 2 1 3 - 1 1 0 - 1 11 3 0 5 0 0 4096 0 0 766563746f722e616464 2 3 2 1 3"
     " - 3 3 0 1 2 - 1 13 3 0 0 0 0 4096 0 0 6d656d2e6d6f76652e6661723a68626d2d3e72616d 1 3 1 1 - 2 1 72616d 6"
     "8626d 0 16384 72616d3e68626d 0 0 0 0 0 10 12 1 10 0 0 0 1 68626d 72616d 0 16384 68626d3e72616d 0 1 0 0 1"
     "1 0 13 2 9 0 0 0 3 1 72616d 0 16384 2 68626d 16384 16384 3 68626d 0 16384 2939311248563362301 4505635651"
     "024325876 5466809198040178429 46720 2939311248563362301",
     "findings 1 ; 11 51 12 1 0"},
    {"witness.remat.foreign_producer",
     "V 4 1 5 32768 4 64 0 0 282833323736382c292c2027736f612729 - 2 0 32768 4 64 0 0 282833323736382c292c20277"
     "36f612729 - 3 5 32768 4 64 0 0 282833323736382c292c2027736f612729 - 4 0 16 4 64 0 0 282831362c292c202773"
     "6f612729 - - 3 0 0 - 1 10 5 0 0 0 0 32768 0 0 766563746f722e737175617265 1 1 1 2 - 1 1 0 - 1 11 3 0 0 0 "
     "0 32768 0 0 7265647563652e73756d 1 2 1 4 - 2 1 1 - 1 12 3 0 0 0 0 32768 0 0 766563746f722e616464 2 2 1 1"
     " 3 - 363535663735633263303531636530393433323432313734343836613266363831346363643463626136313037336137353"
     "63339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 64 2 0 1 1000 1 0 1000 0 2 1 "
     "0 2 1 0 3 10 1 0 11 1 0 12 1 1 0 1 2 3 6 1 5 32768 4 64 0 0 282833323736382c292c2027736f612729 - 2 0 327"
     "68 4 64 0 0 282833323736382c292c2027736f612729 - 3 5 32768 4 64 0 0 282833323736382c292c2027736f612729 -"
     " 4 0 16 4 64 0 0 282831362c292c2027736f612729 - 5 0 32768 4 64 0 0 282833323736382c292c2027736f612729 - "
     "6 5 32768 4 64 0 0 282833323736382c292c2027736f612729 - - 5 3 0 - 1 13 3 0 0 0 0 32768 0 0 6d656d2e6d6f7"
     "6652e6661723a68626d2d3e72616d 1 1 1 5 - 0 1 3 - 1 10 5 0 0 0 0 32768 0 0 766563746f722e737175617265 1 5 "
     "1 2 - 1 1 0 - 1 11 3 0 0 0 0 32768 0 0 7265647563652e73756d 1 2 1 4 - 4 1 1 - 1 14 3 0 0 0 0 32768 0 0 7"
     "265647563652e73756d 1 2 1 6 - 2 2 1 4 - 1 12 3 0 5 0 0 32768 0 0 766563746f722e616464 2 6 1 1 3 - 2 1 68"
     "626d 72616d 0 131072 68626d3e72616d 0 0 0 0 0 10 13 0 10 0 0 0 2 68626d 68626d 0 131072 68626d 3 0 0 0 0"
     " 12 14 1 14 11 0 9209477764343709698 6 1 68626d 0 131072 2 72616d 131072 131072 3 68626d 262144 131072 4"
     " 72616d 0 64 5 72616d 0 131072 6 68626d 131072 131072 3635490750888315228 3931249242962025567 2472854405"
     "88591374 527360 3635490750888315228",
     "findings 3 ; 2 29 14 ; 7 32 14 ; 7 46 14 11 1 2"},
    {"witness.phase.declared_twice",
     "V 2 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 2 0 0 - 1 10 3 0 0 0 0 4096 0 0 766563746f722e616464 2 1 2 1 1 - 1 1 0 - 1 11 3 0 0 0 0 4096 0 0"
     " 766563746f722e616464 2 1 2 1 1 - 3635356637356332633035316365303934333234323137343438366132663638313463"
     "6364346362613631303733613735363339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 "
     "64 2 0 1 1000 1 0 1000 0 1 2 0 0 0 0 0 3 3 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096"
     " 4 64 0 0 2828343039362c292c2027736f612729 - 3 5 4096 4 64 0 0 2828343039362c292c2027736f612729 - - 5 2 "
     "0 - 1 9999 3 0 5 0 0 4096 0 0 6d656d2e6d6f76652e6661723a72616d2d3e68626d 1 1 1 3 - 2 0 - 1 12 3 0 5 0 0 "
     "4096 0 0 6d656d2e6d6f76652e6661723a72616d2d3e68626d 1 1 1 3 - 0 1 2 - 1 10 3 0 5 0 0 4096 0 0 766563746f"
     "722e616464 2 3 2 1 3 - 1 1 0 - 1 11 3 0 5 0 0 4096 0 0 766563746f722e616464 2 3 2 1 3 - 3 3 0 1 2 - 1 13"
     " 3 0 0 0 0 4096 0 0 6d656d2e6d6f76652e6661723a68626d2d3e72616d 1 3 1 1 - 2 1 72616d 68626d 0 16384 72616"
     "d3e68626d 0 0 0 0 0 10 12 0 10 0 0 0 1 68626d 72616d 0 16384 68626d3e72616d 0 1 0 0 11 0 13 2 9 0 0 0 3 "
     "1 72616d 0 16384 2 68626d 16384 16384 3 68626d 0 16384 2939311248563362301 4505635651024325876 546680919"
     "8040178429 46720 2939311248563362301",
     "findings 1 ; 2 63 2 2"},
    {"witness.claim.declared_twice",
     "V 2 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096 4 64 0 0 2828343039362c292c2027736f612"
     "729 - - 2 0 0 - 1 10 3 0 0 0 0 4096 0 0 766563746f722e616464 2 1 2 1 1 - 1 1 0 - 1 11 3 0 0 0 0 4096 0 0"
     " 766563746f722e616464 2 1 2 1 1 - 3635356637356332633035316365303934333234323137343438366132663638313463"
     "6364346362613631303733613735363339336236663261643035633366 2 72616d 0 1073741824 64 68626d 5 1073741824 "
     "64 2 0 1 1000 1 0 1000 0 1 2 0 0 0 0 0 3 3 1 0 4096 4 64 0 0 2828343039362c292c2027736f612729 - 2 5 4096"
     " 4 64 0 0 2828343039362c292c2027736f612729 - 3 5 4096 4 64 0 0 2828343039362c292c2027736f612729 - - 4 2 "
     "0 - 1 12 3 0 5 0 0 4096 0 0 6d656d2e6d6f76652e6661723a72616d2d3e68626d 1 1 1 3 - 0 1 2 - 2 12 3 0 5 0 0 "
     "4096 0 0 6d656d2e6d6f76652e6661723a72616d2d3e68626d 0 0 - 10 3 0 5 0 0 4096 0 0 766563746f722e616464 2 3"
     " 2 1 3 - 1 1 0 - 1 11 3 0 5 0 0 4096 0 0 766563746f722e616464 2 3 2 1 3 - 3 3 0 1 2 - 1 13 3 0 0 0 0 409"
     "6 0 0 6d656d2e6d6f76652e6661723a68626d2d3e72616d 1 3 1 1 - 2 1 72616d 68626d 0 16384 72616d3e68626d 0 0 "
     "0 0 0 10 12 0 10 0 0 0 1 68626d 72616d 0 16384 68626d3e72616d 0 1 0 0 11 0 13 2 9 0 0 0 3 1 72616d 0 163"
     "84 2 68626d 16384 16384 3 68626d 0 16384 2939311248563362301 4505635651024325876 5466809198040178429 467"
     "20 2939311248563362301",
     "findings 1 ; 3 64 12 2"},
};

bool same_words(const std::string &a, const std::string &b) {
  std::istringstream x(a), y(b);
  std::string p, q;
  while (true) {
    bool gp = static_cast<bool>(x >> p), gq = static_cast<bool>(y >> q);
    if (gp != gq) return false;
    if (!gp) return true;
    if (p != q) return false;
  }
}

void test_the_oracles_fixtures() {
  for (const Pinned &p : kPinned) {
    std::string got = answer(p.line);
    if (!same_words(got, p.want)) std::fprintf(stderr, "%s: %s\n", p.name, got.substr(0, 300).c_str());
    CHECK(same_words(got, p.want));
    CHECK(answer(p.line) == got);  // determinism: one input, one answer
  }
}

const Pinned &pinned(const char *name) {
  for (const Pinned &p : kPinned)
    if (std::strcmp(p.name, name) == 0) return p;
  std::abort();
}

// A case's records, parsed from its pinned line (`kind` the line's first word).
struct Parsed {
  Store st;
  ModuleRec m, src;
  SpecRec s;
  ChoiceRec c;
  std::vector<bcir_mv_edge> edges;
  std::vector<bcir_mv_lifetime> lts;
  bcir_mv_plan_record plan{};
  uint64_t digest = 0;
  Parsed(const Parsed &) = delete;  // its records point into it
  Parsed &operator=(const Parsed &) = delete;
  explicit Parsed(const char *line) {
    Reader r(line, st);
    std::string kind;
    r.in >> kind;
    if (kind == "V") {
      read_module(r, src);
      read_spec(r, s);
      read_module(r, m);
      size_t ne = r.z();
      for (size_t k = 0; k < ne; k++) {
        bcir_mv_edge e{};
        e.rid = r.i();
        std::tie(e.src_bank, e.src_bank_length) = r.text();
        std::tie(e.dst_bank, e.dst_bank_length) = r.text();
        e.offset = r.i();
        e.size_bytes = r.i();
        std::tie(e.route, e.route_length) = r.text();
        e.kind = static_cast<int32_t>(r.i());
        e.coherence = static_cast<int32_t>(r.i());
        e.map_gen = r.i();
        e.data_gen = r.i();
        e.after_claim = r.i();
        e.before_claim = r.i();
        e.claim = r.i();
        e.version = r.i();
        e.flags = static_cast<uint32_t>(r.u());
        e.producer = r.i();
        e.bits = static_cast<int32_t>(r.i());
        e.cert = r.u();
        edges.push_back(e);
      }
      size_t nl = r.z();
      for (size_t k = 0; k < nl; k++) {
        bcir_mv_lifetime lt{};
        lt.rid = r.i();
        std::tie(lt.bank, lt.bank_length) = r.text();
        lt.offset = r.i();
        lt.size_bytes = r.i();
        lts.push_back(lt);
      }
      plan = bcir_mv_plan_record{edges.data(), edges.size(), lts.data(), lts.size(), r.u(), r.u(), r.u(), r.i()};
      digest = r.u();
      return;
    }
    if (kind == "D" || kind == "R") {
      read_spec(r, s);
      return;
    }
    read_module(r, m);
    read_spec(r, s);
    if (kind == "P") return;
    read_choice(r, c);
  }
};

// Every refusal of every call, and the capacity protocol.
void test_every_refusal() {
  Parsed w(pinned("writeback.T").line);
  TransformBuf b;
  bcir_mv_refusal why{};
  // the counts first, nothing else written; then the answer
  CHECK(bcir_mv_transform_of(&w.m.m, &w.s.s, &w.c.c, nullptr, 0, nullptr, &b.t, &why) == BCIR_MV_ERR_CAPACITY);
  CHECK(b.t.n_phases == 4 && b.t.n_moves == 2 && b.t.n_copies == 3);
  b.size_to(b.t);
  CHECK(bcir_mv_transform_of(&w.m.m, &w.s.s, &w.c.c, nullptr, 0, nullptr, &b.t, &why) == BCIR_MV_OK);
  CHECK(b.t.moves[0].kind == BCIR_MV_DIRECT && b.t.moves[1].coherence == BCIR_MV_WRITEBACK);
  CHECK(b.t.phases[3].role == BCIR_MV_FINAL && b.t.phases[3].anchor == -1);
  // a NULL record, a NULL out, a NULL array with a count
  CHECK(bcir_mv_transform_of(nullptr, &w.s.s, &w.c.c, nullptr, 0, nullptr, &b.t, &why) == BCIR_MV_ERR_INVALID);
  CHECK(bcir_mv_transform_of(&w.m.m, nullptr, &w.c.c, nullptr, 0, nullptr, &b.t, &why) == BCIR_MV_ERR_INVALID);
  CHECK(bcir_mv_transform_of(&w.m.m, &w.s.s, nullptr, nullptr, 0, nullptr, &b.t, &why) == BCIR_MV_ERR_INVALID);
  CHECK(bcir_mv_transform_of(&w.m.m, &w.s.s, &w.c.c, nullptr, 1, nullptr, &b.t, &why) == BCIR_MV_ERR_INVALID);
  CHECK(bcir_mv_transform_of(&w.m.m, &w.s.s, &w.c.c, nullptr, 0, nullptr, nullptr, &why) == BCIR_MV_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_mv_transform_of(&w.m.m, &w.s.s, &w.c.c, nullptr, 0, &broken, &b.t, &why) == BCIR_MV_ERR_INVALID);
  auto with = [&](auto edit) {
    Parsed x(pinned("writeback.T").line);
    edit(x);
    TransformBuf t;
    bcir_mv_refusal r{};
    return bcir_mv_transform_of(&x.m.m, &x.s.s, &x.c.c, nullptr, 0, nullptr, &t.t, &r);
  };
  // the module: a claim id twice, an operand it does not declare, a negative count, a domain past the model's
  CHECK(with([](Parsed &x) { x.m.claims[1][0].id = x.m.claims[0][0].id; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { const_cast<int64_t *>(x.m.claims[0][0].reads)[0] = 77; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.m.res[0].count = -1; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.m.res[0].domain = 6; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.m.phases[1].id = x.m.phases[0].id; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.m.res[1].rid = x.m.res[0].rid; }) == BCIR_MV_ERR_INVALID);
  // the spec MovementSpec refuses: a codec, a class, max_hops, a bank index, a link to itself, an alignment
  CHECK(with([](Parsed &x) { x.s.s.max_hops = 0; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.s.s.max_hops = 17; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.s.s.deadline = -1; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.s.classes[0].cls = 3; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) {
          x.s.codecs.push_back({1, 32});
          x.s.s.codecs = x.s.codecs.data();
          x.s.s.n_codecs = 1;
        }) == BCIR_MV_ERR_INVALID);
  // a codec of no bit, beside the same codec at eight bits, which the spec takes (the call then stops past the spec)
  auto codec = [&](int32_t bits) {
    return with([bits](Parsed &x) {
      x.s.codecs.assign(1, bcir_mv_codec{x.m.res[0].rid, bits});
      x.s.s.codecs = x.s.codecs.data();
      x.s.s.n_codecs = 1;
    });
  };
  CHECK(codec(8) != BCIR_MV_ERR_INVALID && codec(0) == BCIR_MV_ERR_INVALID && codec(-1) == BCIR_MV_ERR_INVALID);
  // a site restriction naming a device register file, beside the same restriction naming a memory bank
  auto restrict_to = [&](bool device) {
    return with([device](Parsed &x) {
      static const char regs[] = "regs";
      x.s.banks.push_back(bcir_mv_bank{regs, 4, BCIR_MV_MMIO, int64_t{1} << 20, 16});
      x.s.hw.banks = x.s.banks.data();
      x.s.hw.n_banks = x.s.banks.size();
      static size_t index[2];
      index[0] = 0;
      index[1] = device ? x.s.banks.size() - 1 : 0;
      x.s.sites.assign(1, bcir_mv_sites{x.m.claims[0][0].id, index, 2});
      x.s.s.sites = x.s.sites.data();
      x.s.s.n_sites = 1;
    });
  };
  CHECK(restrict_to(false) != BCIR_MV_ERR_INVALID && restrict_to(true) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) {
          x.s.classes.push_back(x.s.classes[0]);  // a key twice
          x.s.s.classes = x.s.classes.data();
          x.s.s.n_classes = x.s.classes.size();
        }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.s.links[0].destination = x.s.links[0].source; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.s.banks[0].alignment = 48; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.s.links[0].destination = 9; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.c.sites[0].bank = 9; }) == BCIR_MV_ERR_INVALID);
  CHECK(with([](Parsed &x) { x.c.sites[1].claim = x.c.sites[0].claim; }) == BCIR_MV_ERR_INVALID);
  // a resource past 64 bits of bytes
  CHECK(with([](Parsed &x) { x.m.res[0].count = INT64_MAX / 2; }) == BCIR_MV_ERR_RANGE);
  // the oracle's refusals, by name: no route, a claim with no site, a site it may not take
  {
    Parsed x(pinned("writeback.T").line);
    x.s.hw.n_links = 0;
    TransformBuf t;
    bcir_mv_refusal r{};
    CHECK(bcir_mv_transform_of(&x.m.m, &x.s.s, &x.c.c, nullptr, 0, nullptr, &t.t, &r) == BCIR_MV_ERR_REFUSED);
    CHECK(r.reason == BCIR_MV_R_NO_ROUTE && r.a == 10 && r.b == 1);
    Parsed y(pinned("writeback.T").line);
    y.c.c.n_sites = 1;
    CHECK(bcir_mv_transform_of(&y.m.m, &y.s.s, &y.c.c, nullptr, 0, nullptr, &t.t, &r) == BCIR_MV_ERR_REFUSED);
    CHECK(r.reason == BCIR_MV_R_NO_SITE && r.a == 11);
  }
  // the digest and the route
  Parsed st(pinned("stream.D").line);
  uint64_t d = 0;
  CHECK(bcir_mv_spec_digest(&st.s.s, nullptr, nullptr) == BCIR_MV_ERR_INVALID);
  CHECK(bcir_mv_spec_digest(&st.s.s, nullptr, &d) == BCIR_MV_OK && d != 0);
  Parsed sg(pinned("staged.R").line);
  size_t route[4], n = 0;
  int32_t found = 0;
  CHECK(bcir_mv_route(&sg.s.s, 2, 1, nullptr, route, 1, &n, &found) == BCIR_MV_ERR_CAPACITY && n == 3 && found);
  CHECK(bcir_mv_route(&sg.s.s, 2, 9, nullptr, route, 4, &n, &found) == BCIR_MV_ERR_INVALID);
  CHECK(bcir_mv_route(&sg.s.s, 1, 1, nullptr, route, 4, &n, &found) == BCIR_MV_OK && n == 1 && route[0] == 1);
  // the laws: a short buffer reports the count
  Parsed v(pinned("writeback.V.version").line);
  bcir_mv_diagnostic one[1];
  CHECK(bcir_mv_verify(&v.src.m, &v.s.s, &v.m.m, &v.plan, v.digest, nullptr, nullptr, 0, &n) == BCIR_MV_ERR_CAPACITY &&
        n == 1);
  CHECK(bcir_mv_verify(&v.src.m, &v.s.s, &v.m.m, &v.plan, v.digest, nullptr, one, 1, &n) == BCIR_MV_OK && n == 1 &&
        one[0].law == 11 && one[0].message == BCIR_MV_D_EDGE_VERSION);
  CHECK(bcir_mv_verify(&v.src.m, &v.s.s, &v.m.m, nullptr, v.digest, nullptr, one, 1, &n) == BCIR_MV_ERR_INVALID);
  // a source module the laws cannot judge: an operand it does not declare
  const_cast<int64_t *>(v.src.claims[0][0].reads)[0] = 77;
  CHECK(bcir_mv_verify(&v.src.m, &v.s.s, &v.m.m, &v.plan, v.digest, nullptr, one, 1, &n) == BCIR_MV_ERR_INVALID);
}

// A pricing the contracts can reason about: the makespan is ten a move plus the sites' indices.
struct Toy { int calls = 0; int fail_at = 0; };
int toy_price(void *ctx, const bcir_mv_choice *c, const bcir_mv_transform *t, int64_t *makespan, int64_t *serial) {
  Toy &toy = *static_cast<Toy *>(ctx);
  if (++toy.calls == toy.fail_at) return -1;
  int64_t m = 10 * static_cast<int64_t>(t->n_moves);
  for (size_t i = 0; i < c->n_sites; i++) m += static_cast<int64_t>(c->sites[i].bank);
  *makespan = m;
  *serial = m;
  return 1;
}
int toy_standalone(void *, int64_t, size_t bank, int64_t, int64_t *cost) {
  *cost = static_cast<int64_t>(bank);
  return 1;
}
int toy_transfer(void *, int64_t, int64_t, int64_t *units) {
  *units = 7;
  return 1;
}

void test_the_planner() {
  Parsed w(pinned("writeback.T").line);
  Toy toy;
  bcir_mv_pricing pricing{&toy, toy_price, toy_standalone, toy_transfer};
  int64_t ids[2];
  size_t sites[4][2];
  int64_t rm[4][1], cp[4][1];
  bcir_mv_plan_result res{};
  res.n_claims = 2;
  res.claim_ids = ids;
  bcir_mv_priced *ps[] = {&res.best, &res.home, &res.sequential, &res.greedy};
  for (int k = 0; k < 4; k++) *ps[k] = bcir_mv_priced{0, 0, 0, sites[k], rm[k], 0, cp[k], 0};
  // two claims, each in ram or hbm: four candidates, every one priced, none worse than a baseline
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 4096, nullptr, &res) == BCIR_MV_OK);
  CHECK(res.method == BCIR_MV_EXACT && res.optimum && res.space == 4 && res.evaluated == 7);
  CHECK(res.best.feasible && ids[0] == 10 && ids[1] == 11);
  for (const bcir_mv_priced *p : {&res.home, &res.sequential, &res.greedy})
    CHECK(!p->feasible || res.best.makespan <= p->makespan);
  int priced = toy.calls;
  // the budget: greedy from the best baseline, and exact past it refused
  bcir_mv_plan_result g = res;
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 3, nullptr, &g) == BCIR_MV_OK);
  CHECK(g.method == BCIR_MV_GREEDY && !g.optimum && g.evaluated == 3);
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_EXACT, 3, nullptr, &g) == BCIR_MV_ERR_REFUSED);
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 0, nullptr, &g) == BCIR_MV_ERR_REFUSED);
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, 7, 10, nullptr, &g) == BCIR_MV_ERR_REFUSED);
  // a deadline: a plan priced past it is infeasible, whatever the pricing says -- the best meets one at its own
  // makespan, and none meets one a tick shorter
  {
    int64_t best = res.best.makespan, kept = w.s.s.deadline;
    bcir_mv_plan_result d = res;
    w.s.s.deadline = best;
    CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 4096, nullptr, &d) == BCIR_MV_OK &&
          d.best.feasible && d.best.makespan == best);
    for (const bcir_mv_priced *p : {&d.home, &d.sequential, &d.greedy}) CHECK(!p->feasible || p->makespan <= best);
    w.s.s.deadline = best - 1;
    CHECK(best > 1 && bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 4096, nullptr, &d) == BCIR_MV_OK &&
          !d.best.feasible && !d.home.feasible && !d.sequential.feasible && !d.greedy.feasible);
    w.s.s.deadline = kept;
  }
  // a pricing that fails, at each of its calls in turn
  CHECK(priced > 0);
  for (int at = 1; at <= priced; at++) {
    Toy t2;
    t2.fail_at = at;
    bcir_mv_pricing p2{&t2, toy_price, toy_standalone, toy_transfer};
    CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &p2, BCIR_MV_AUTO, 4096, nullptr, &g) == BCIR_MV_ERR_PRICING);
  }
  bcir_mv_pricing none{&toy, nullptr, toy_standalone, toy_transfer};
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &none, BCIR_MV_AUTO, 4096, nullptr, &g) == BCIR_MV_ERR_PRICING);
  // too few claim slots: the count written
  g.n_claims = 1;
  CHECK(bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 4096, nullptr, &g) == BCIR_MV_ERR_CAPACITY &&
        g.n_claims == 2);
}

// --- every allocation refused in turn -------------------------------------------------------------------------------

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
  CHECK(call(&al) == BCIR_MV_OK && probe.live == 0);
  CHECK(probe.attempts > 0);
  for (size_t fail = 1; fail <= probe.attempts; fail++) {
    Counting c;
    c.fail_at = fail;
    bcir_host_allocator f{&c, count_alloc, count_realloc, count_free};
    CHECK(call(&f) == BCIR_MV_ERR_NOMEM && c.live == 0);
  }
}

void test_every_allocation_refused_in_turn() {
  Parsed st(pinned("stream.F").line);
  TransformBuf b;
  bcir_mv_refusal why{};
  CHECK(bcir_mv_fit(&st.m.m, &st.s.s, &st.c.c, 64, nullptr, &b.t, &why) == BCIR_MV_ERR_CAPACITY);
  b.size_to(b.t);
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_mv_fit(&st.m.m, &st.s.s, &st.c.c, 64, al, &b.t, &why); });
  Parsed r(pinned("remat.F").line);
  TransformBuf rb;
  CHECK(bcir_mv_transform_of(&r.m.m, &r.s.s, &r.c.c, nullptr, 0, nullptr, &rb.t, &why) == BCIR_MV_ERR_CAPACITY);
  rb.size_to(rb.t);
  refused_in_turn([&](const bcir_host_allocator *al) {
    return bcir_mv_transform_of(&r.m.m, &r.s.s, &r.c.c, nullptr, 0, al, &rb.t, &why);
  });
  Parsed v(pinned("witness.remat.foreign_producer").line);
  bcir_mv_diagnostic found[8];
  size_t n = 0;
  refused_in_turn([&](const bcir_host_allocator *al) {
    return bcir_mv_verify(&v.src.m, &v.s.s, &v.m.m, &v.plan, v.digest, al, found, 8, &n);
  });
  uint64_t d = 0;
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_mv_spec_digest(&st.s.s, al, &d); });
  Parsed w(pinned("writeback.T").line);
  Toy toy;
  bcir_mv_pricing pricing{&toy, toy_price, toy_standalone, toy_transfer};
  int64_t ids[2];
  size_t sites[4][2];
  int64_t rm[4][1], cp[4][1];
  bcir_mv_plan_result res{};
  refused_in_turn([&](const bcir_host_allocator *al) {
    res.n_claims = 2;
    res.claim_ids = ids;
    bcir_mv_priced *ps[] = {&res.best, &res.home, &res.sequential, &res.greedy};
    for (int k = 0; k < 4; k++) *ps[k] = bcir_mv_priced{0, 0, 0, sites[k], rm[k], 0, cp[k], 0};
    return bcir_mv_plan(&w.m.m, &w.s.s, &pricing, BCIR_MV_AUTO, 4096, al, &res);
  });
}

int contracts() {
  test_the_oracles_fixtures();
  test_every_refusal();
  test_the_planner();
  test_every_allocation_refused_in_turn();
  if (failures) {
    std::fprintf(stderr, "test_movement: %d failures\n", failures);
    return 1;
  }
  std::puts("test_movement: OK");
  return 0;
}
}  // namespace
