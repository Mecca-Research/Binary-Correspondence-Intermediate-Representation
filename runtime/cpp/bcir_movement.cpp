//===- bcir_movement.cpp - data movement as a checked transformation (G8), behind a C ABI --------------------------===//
//
// PORT-6 (bcir_movement.h): the oracle's `kbcir.movement` -- `MovementSpec.route` and `digest`, `versions_of`,
// `replay_safe`, the certificates, the single pass that builds M' (`_Builder`), the windows (`movement_edges`), the
// capacity loop (`copy_intervals`, `bank_occupancy`, `_overflow`, `_victim`), `races`, the laws MV1-MV11 and the
// planner's search -- step for step, in the oracle's iteration orders. Memory comes from one phase arena over the
// caller's allocator (bcir_solver.hpp); the C entry points catch what the standard library may throw. Every search
// that follows data (the route's frontier, a remat that needs a remat, the phase order) runs on an explicit stack.
//===----------------------------------------------------------------------===//
#include "bcir_movement.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory_resource>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bcir_sha256.h"
#include "bcir_solver.hpp"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using Mr = std::pmr::memory_resource;
template <class T> using vec = std::pmr::vector<T>;
template <class K, class V> using dict = std::pmr::map<K, V>;
using Text = std::pmr::string;

// The oracle's integers are unbounded where this file's are 64 bits wide. Two places add more than 64 bits' worth: a
// route's summed latency (at most 16 non-negative links) and a sum of signed prices; `Wide` holds either exactly, as
// a two's-complement pair, and orders it.
struct Wide {
  int64_t hi = 0;
  uint64_t lo = 0;
  Wide() = default;
  Wide(int64_t v) : hi(v < 0 ? -1 : 0), lo(static_cast<uint64_t>(v)) {}  // NOLINT: an integer is a Wide
  Wide &operator+=(Wide o) {
    uint64_t lo2 = lo + o.lo;
    hi = static_cast<int64_t>(static_cast<uint64_t>(hi) + static_cast<uint64_t>(o.hi) + (lo2 < lo ? 1u : 0u));
    lo = lo2;
    return *this;
  }
  friend bool operator==(Wide a, Wide b) { return a.hi == b.hi && a.lo == b.lo; }
  friend bool operator<(Wide a, Wide b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; }
};

struct Fail { bcir_mv_status status; };
[[noreturn]] void fail(bcir_mv_status s) { throw Fail{s}; }
struct Refused { bcir_mv_refusal r; };
[[noreturn]] void refuse(int32_t reason, int64_t a = 0, int64_t b = 0, size_t c = 0) {
  throw Refused{bcir_mv_refusal{reason, a, b, c}};
}

constexpr int64_t kNone = INT64_MIN;  // the ABI's spelling of the oracle's None in a finding's integers
using Opt = std::optional<int64_t>;
int64_t arg(Opt v) { return v ? *v : kNone; }
constexpr int32_t kAdd = 3;
bool control_opcode(int32_t op) { return op == 0 || op == 10 || op == 11 || op == 12 || op == 16 || op == 17; }
bool atomic_opcode(int32_t op) { return op >= 6 && op <= 9; }
constexpr std::string_view kMovePrefix = "mem.move.";

template <class T> void need_ptr(const T *p, size_t n) {
  if (n && !p) fail(BCIR_MV_ERR_INVALID);
}
std::string_view view(const char *p, size_t n) {
  need_ptr(p, n);
  return n ? std::string_view(p, n) : std::string_view();
}
int64_t add64(int64_t a, int64_t b) {
  int64_t r;
  if (__builtin_add_overflow(a, b, &r)) fail(BCIR_MV_ERR_RANGE);
  return r;
}
int64_t mul64(int64_t a, int64_t b) {
  int64_t r;
  if (__builtin_mul_overflow(a, b, &r)) fail(BCIR_MV_ERR_RANGE);
  return r;
}

// Strict UTF-8 (no surrogates, no overlong forms), the text a Python str's octets are.
bool utf8_ok(std::string_view s) {
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { i++; continue; }
    size_t n;
    uint32_t cp;
    if (c >= 0xC2 && c <= 0xDF) { n = 1; cp = c & 0x1F; }
    else if (c >= 0xE0 && c <= 0xEF) { n = 2; cp = c & 0x0F; }
    else if (c >= 0xF0 && c <= 0xF4) { n = 3; cp = c & 0x07; }
    else return false;
    if (i + n >= s.size() + 0 && i + n > s.size() - 1 + 1) return false;
    if (i + n >= s.size() + 1) return false;
    for (size_t k = 1; k <= n; k++) {
      unsigned char d = static_cast<unsigned char>(s[i + k]);
      if ((d & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (d & 0x3F);
    }
    if ((n == 2 && cp < 0x800) || (n == 3 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp <= 0xDFFF))
      return false;
    i += n + 1;
  }
  return true;
}
std::string_view text_view(const char *p, size_t n) {
  std::string_view s = view(p, n);
  if (!utf8_ok(s)) fail(BCIR_MV_ERR_INVALID);
  return s;
}

// --- canonical JSON and the u64 digests (`_u64_digest`) --------------------------------------------------------------

void json_int(Text &o, int64_t v) {
  char buf[24];
  int n = 0;
  uint64_t u = v < 0 ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
  do { buf[n++] = static_cast<char>('0' + u % 10); u /= 10; } while (u);
  if (v < 0) o.push_back('-');
  while (n) o.push_back(buf[--n]);
}
void json_hex4(Text &o, uint32_t u) {
  static const char hex[] = "0123456789abcdef";
  o += "\\u";
  for (int s = 12; s >= 0; s -= 4) o.push_back(hex[(u >> s) & 15]);
}
// json.dumps's string (ensure_ascii): the escapes it writes, every code point past ASCII as \uXXXX (a surrogate pair
// past the BMP).
void json_str(Text &o, std::string_view s) {
  o.push_back('"');
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        default:
          if (c < 0x20 || c == 0x7F) {
            if (c == 0x7F) o.push_back(static_cast<char>(c));
            else json_hex4(o, c);
          } else {
            o.push_back(static_cast<char>(c));
          }
      }
      i++;
      continue;
    }
    size_t n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
    uint32_t cp = c & (n == 3 ? 0x07 : n == 2 ? 0x0F : 0x1F);
    for (size_t k = 1; k <= n; k++) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    if (cp >= 0x10000) {
      cp -= 0x10000;
      json_hex4(o, 0xD800 + (cp >> 10));
      json_hex4(o, 0xDC00 + (cp & 0x3FF));
    } else {
      json_hex4(o, cp);
    }
    i += n + 1;
  }
  o.push_back('"');
}
uint64_t u64_digest(const Text &text) {
  uint8_t d[32];
  bcir_sha256_digest(reinterpret_cast<const uint8_t *>(text.data()), text.size(), d);
  uint64_t raw = 0;
  for (int k = 7; k >= 0; k--) raw = (raw << 8) | d[k];
  return raw ? raw : 1;
}

// --- the model ---------------------------------------------------------------------------------------------------

struct Res {
  int64_t rid;
  int32_t domain;
  int64_t count, elem, align, map_gen, data_gen;
  std::string_view shape, rest;
  bool operator==(const Res &o) const {
    return rid == o.rid && domain == o.domain && count == o.count && elem == o.elem && align == o.align &&
           map_gen == o.map_gen && data_gen == o.data_gen && shape == o.shape && rest == o.rest;
  }
};
struct Claim {
  int64_t id;
  int32_t opcode, hazard, domain, vol, dyn;
  int64_t count, tol, qbits;
  std::string_view op, rest;
  const int64_t *rd;
  size_t nrd;
  const int64_t *wr;
  size_t nwr;
  // every field but the operands and the domain
  bool same_fields(const Claim &o) const {
    return opcode == o.opcode && hazard == o.hazard && vol == o.vol && dyn == o.dyn && count == o.count &&
           tol == o.tol && qbits == o.qbits && op == o.op && rest == o.rest;
  }
  bool operator==(const Claim &o) const {
    return id == o.id && domain == o.domain && same_fields(o) && nrd == o.nrd && nwr == o.nwr &&
           std::equal(rd, rd + nrd, o.rd) && std::equal(wr, wr + nwr, o.wr);
  }
  bool reads(int64_t r) const { return std::find(rd, rd + nrd, r) != rd + nrd; }
  bool writes(int64_t r) const { return std::find(wr, wr + nwr, r) != wr + nwr; }
};
struct Phase {
  int64_t id;
  const int64_t *deps;
  size_t ndeps;
  size_t first, n;  // into the model's claims
  std::string_view rest;
};

struct Model {
  explicit Model(Mr *mr) : phases(mr), claims(mr), res(mr), rindex(mr), pmap(mr) {}
  vec<Phase> phases;
  vec<Claim> claims;
  vec<Res> res;
  dict<int64_t, size_t> rindex;  // rid -> index into res
  dict<int64_t, size_t> pmap;    // phase id -> index (the last one: `phase_map`)
  std::string_view rest;
  const Res *resource(int64_t rid) const {
    auto it = rindex.find(rid);
    return it == rindex.end() ? nullptr : &res[it->second];
  }
  bool has(int64_t rid) const { return rindex.count(rid) != 0; }
  bool isolated(int64_t rid) const {
    const Res *r = resource(rid);
    return r && r->domain == BCIR_MV_MMIO;
  }
};

// `strict`: every operand declared and every id once (a module the transform reads); otherwise only what the ABI needs.
void load(const bcir_mv_module *in, bool strict, Model &m) {
  if (!in) fail(BCIR_MV_ERR_INVALID);
  need_ptr(in->phases, in->n_phases);
  need_ptr(in->resources, in->n_resources);
  m.rest = view(in->rest, in->rest_length);
  for (size_t i = 0; i < in->n_resources; i++) {
    const bcir_mv_resource &r = in->resources[i];
    if (r.domain < 0 || r.domain > 5 || r.count < 0 || r.elem_bytes < 0) fail(BCIR_MV_ERR_INVALID);
    Res x{r.rid, r.domain, r.count, r.elem_bytes, r.align, r.map_gen, r.data_gen, view(r.shape, r.shape_length),
          view(r.rest, r.rest_length)};
    if (!m.rindex.emplace(r.rid, m.res.size()).second) fail(BCIR_MV_ERR_INVALID);  // a dict holds a key once
    m.res.push_back(x);
  }
  std::pmr::set<int64_t> ids(m.claims.get_allocator().resource());
  for (size_t p = 0; p < in->n_phases; p++) {
    const bcir_mv_phase &ph = in->phases[p];
    need_ptr(ph.deps, ph.n_deps);
    need_ptr(ph.claims, ph.n_claims);
    Phase q{ph.id, ph.deps, ph.n_deps, m.claims.size(), ph.n_claims, view(ph.rest, ph.rest_length)};
    for (size_t k = 0; k < ph.n_claims; k++) {
      const bcir_mv_claim &c = ph.claims[k];
      need_ptr(c.reads, c.n_reads);
      need_ptr(c.writes, c.n_writes);
      if (c.domain < 0 || c.domain > 5) fail(BCIR_MV_ERR_INVALID);
      Claim x{c.id,     c.opcode, c.hazard,  c.domain, c.volatile_ != 0, c.dynamic != 0, c.count, c.tolerance_ulp,
              c.quantized_bits, text_view(c.op, c.op_length), view(c.rest, c.rest_length), c.reads, c.n_reads,
              c.writes, c.n_writes};
      if (strict) {
        if (!ids.insert(c.id).second) fail(BCIR_MV_ERR_INVALID);
        for (size_t j = 0; j < c.n_reads; j++)
          if (!m.has(c.reads[j])) fail(BCIR_MV_ERR_INVALID);
        for (size_t j = 0; j < c.n_writes; j++)
          if (!m.has(c.writes[j])) fail(BCIR_MV_ERR_INVALID);
      }
      m.claims.push_back(x);
    }
    if (strict && m.pmap.count(ph.id)) fail(BCIR_MV_ERR_INVALID);
    m.pmap[ph.id] = m.phases.size();
    m.phases.push_back(q);
  }
}

// `topological_phase_ids`: the iterative depth-first order, dependencies first, missing ones ignored.
template <class Deps> vec<int64_t> topo_order(const vec<int64_t> &roots, Deps deps_of, Mr *mr) {
  dict<int64_t, int> color(mr);
  vec<int64_t> order(mr);
  struct Frame { int64_t pid; size_t next; };
  vec<Frame> stack(mr);
  for (int64_t root : roots) {
    if (color.count(root)) continue;
    color[root] = 1;
    stack.push_back({root, 0});
    while (!stack.empty()) {
      Frame &f = stack.back();
      auto [deps, n, known] = deps_of(f.pid);
      bool pushed = false;
      while (f.next < n) {
        int64_t d = deps[f.next++];
        if (known(d) && !color.count(d)) {
          color[d] = 1;
          int64_t pid = d;
          stack.push_back({pid, 0});
          pushed = true;
          break;
        }
      }
      if (pushed) continue;
      color[stack.back().pid] = 2;
      order.push_back(stack.back().pid);
      stack.pop_back();
    }
  }
  return order;
}

vec<int64_t> topo(const Model &m, Mr *mr) {
  vec<int64_t> roots(mr);
  for (const Phase &p : m.phases) roots.push_back(p.id);
  auto known = [&m](int64_t d) { return m.pmap.count(d) != 0; };
  return topo_order(
      roots,
      [&](int64_t pid) {
        const Phase &p = m.phases[m.pmap.at(pid)];
        return std::make_tuple(p.deps, p.ndeps, known);
      },
      mr);
}

// `execution_order`: (phase id, claim index), phases topologically, ascending claim id inside one.
vec<std::pair<int64_t, size_t>> execution_order(const Model &m, Mr *mr) {
  vec<std::pair<int64_t, size_t>> out(mr);
  for (int64_t pid : topo(m, mr)) {
    const Phase &p = m.phases[m.pmap.at(pid)];
    size_t start = out.size();
    for (size_t k = 0; k < p.n; k++) out.push_back({pid, p.first + k});
    std::stable_sort(out.begin() + static_cast<std::ptrdiff_t>(start), out.end(),
                     [&](const auto &a, const auto &b) { return m.claims[a.second].id < m.claims[b.second].id; });
  }
  return out;
}

using Key = std::pair<int64_t, int64_t>;
struct Versions {
  explicit Versions(Mr *mr) : reads(mr), writes(mr), inputs(mr), producer(mr), final_(mr) {}
  dict<Key, int64_t> reads, writes;
  dict<int64_t, vec<Key>> inputs;
  dict<Key, int64_t> producer;
  dict<int64_t, int64_t> final_;
  int64_t final_of(int64_t rid) const {
    auto it = final_.find(rid);
    return it == final_.end() ? 0 : it->second;
  }
};

// `versions_of`.
Versions versions_of(const Model &m, Mr *mr) {
  Versions v(mr);
  dict<int64_t, int64_t> &ver = v.final_;
  for (const Res &r : m.res) ver[r.rid] = 0;
  auto get = [&](int64_t rid) {
    auto it = ver.find(rid);
    return it == ver.end() ? int64_t{0} : it->second;
  };
  for (auto [pid, ci] : execution_order(m, mr)) {
    (void)pid;
    const Claim &c = m.claims[ci];
    vec<Key> in(mr);
    for (size_t j = 0; j < c.nrd; j++) in.push_back({c.rd[j], get(c.rd[j])});
    v.inputs.insert_or_assign(c.id, std::move(in));
    for (size_t j = 0; j < c.nrd; j++) v.reads[{c.id, c.rd[j]}] = get(c.rd[j]);
    for (size_t j = 0; j < c.nwr; j++) {
      int64_t r = c.wr[j];
      v.reads.emplace(Key{c.id, r}, get(r));
      int64_t nv = add64(get(r), 1);
      ver[r] = nv;
      v.writes[{c.id, r}] = nv;
      v.producer[{r, nv}] = c.id;
    }
  }
  return v;
}

// `replay_safe`: why `c` cannot be replayed ("" when it can).
const char *replay_unsafe(const Model &m, const Claim &c) {
  if (control_opcode(c.opcode)) return "a control opcode";
  if (atomic_opcode(c.opcode) || c.hazard != BCIR_MV_UNIQUE) return "an atomic or ordered claim";
  if (c.vol || c.domain == BCIR_MV_MMIO) return "a device access";
  for (size_t j = 0; j < c.nrd; j++)
    if (m.isolated(c.rd[j])) return "a device operand";
  for (size_t j = 0; j < c.nwr; j++)
    if (m.isolated(c.wr[j])) return "a device operand";
  for (size_t j = 0; j < c.nrd; j++)
    if (c.writes(c.rd[j])) return "an in-place update";
  if (c.op.substr(0, kMovePrefix.size()) == kMovePrefix) return "a move";
  if (c.dyn) return "a dynamic count";
  return "";
}

// `precision.accuracy_bound(replace(c, quantized_bits=bits))`, and `codec_admits`.
int64_t accuracy_bound(const Claim &c, int64_t bits) {
  if (c.op.substr(0, 8) == "quantize") return 1;
  int64_t n = std::max<int64_t>(1, c.count);
  int64_t base = c.op.substr(0, 7) == "reduce." ? n : 1;
  if (bits > 0) base = add64(base, 1);
  return base;
}
bool codec_admits(const Claim &c, int64_t bits) { return c.tol > 0 && accuracy_bound(c, bits) <= c.tol; }

// --- the spec ----------------------------------------------------------------------------------------------------

struct Spec {
  explicit Spec(Mr *mr)
      : banks(mr), rank(mr), links(mr), homes(mr), classes(mr), codecs(mr), sites(mr), remat(mr), compute(mr) {}
  struct Bank { std::string_view name; int32_t domain; int64_t allocatable, alignment; };
  vec<Bank> banks;
  vec<size_t> rank;  // a bank's place in name order
  vec<bcir_mv_link> links;
  std::string_view hw_digest;
  dict<int64_t, size_t> homes;
  dict<int64_t, int32_t> classes;
  dict<int64_t, int32_t> codecs;
  dict<int64_t, vec<size_t>> sites;
  std::pmr::set<int64_t> remat;
  int64_t deadline = 0;
  int32_t max_hops = 3;
  vec<size_t> compute;  // `compute_banks`, in name order

  bool before(size_t a, size_t b) const { return rank[a] < rank[b]; }
  int32_t class_of(int64_t rid) const {
    auto it = classes.find(rid);
    return it == classes.end() ? BCIR_MV_MUTABLE : it->second;
  }
  int32_t codec_of(int64_t rid) const {
    auto it = codecs.find(rid);
    return it == codecs.end() ? 0 : it->second;
  }
  const vec<size_t> *sites_for(int64_t cid) const {
    auto it = sites.find(cid);
    return it == sites.end() ? nullptr : &it->second;
  }
  const bcir_mv_link *link(size_t a, size_t b) const {
    for (const bcir_mv_link &l : links)
      if (l.source == a && l.destination == b) return &l;
    return nullptr;
  }
  long find_bank(std::string_view name) const {
    for (size_t i = 0; i < banks.size(); i++)
      if (banks[i].name == name) return static_cast<long>(i);
    return -1;
  }
  // `home_of`: the declared home, else the one bank of the resource's domain (refused otherwise).
  size_t home_of(const Model &m, int64_t rid) const {
    auto it = homes.find(rid);
    if (it != homes.end()) return it->second;
    const Res *r = m.resource(rid);
    if (!r) fail(BCIR_MV_ERR_INVALID);
    size_t found = 0, n = 0;
    for (size_t i = 0; i < banks.size(); i++)
      if (banks[i].domain == r->domain) { found = i; n++; }
    if (n != 1) refuse(BCIR_MV_R_NO_HOME, rid, static_cast<int64_t>(n));
    return found;
  }
};

void load_spec(const bcir_mv_spec *in, Spec &s) {
  if (!in || !in->hardware) fail(BCIR_MV_ERR_INVALID);
  const bcir_mv_hardware &hw = *in->hardware;
  need_ptr(hw.banks, hw.n_banks);
  need_ptr(hw.links, hw.n_links);
  if (!hw.n_banks) fail(BCIR_MV_ERR_INVALID);
  s.hw_digest = text_view(hw.digest, hw.digest_length);
  for (size_t i = 0; i < hw.n_banks; i++) {
    const bcir_mv_bank &b = hw.banks[i];
    std::string_view name = text_view(b.name, b.name_length);
    if (b.domain < 0 || b.domain > 5 || b.allocatable < 1 || b.alignment < 1 || (b.alignment & (b.alignment - 1)))
      fail(BCIR_MV_ERR_INVALID);
    for (const auto &o : s.banks)
      if (o.name == name) fail(BCIR_MV_ERR_INVALID);
    s.banks.push_back({name, b.domain, b.allocatable, b.alignment});
  }
  vec<size_t> order(s.banks.size(), 0, s.banks.get_allocator().resource());
  for (size_t i = 0; i < order.size(); i++) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return s.banks[a].name < s.banks[b].name; });
  s.rank.assign(order.size(), 0);
  for (size_t i = 0; i < order.size(); i++) s.rank[order[i]] = i;
  for (size_t i : order)
    if (s.banks[i].domain != BCIR_MV_MMIO) s.compute.push_back(i);
  for (size_t i = 0; i < hw.n_links; i++) {
    const bcir_mv_link &l = hw.links[i];
    if (l.source >= hw.n_banks || l.destination >= hw.n_banks || l.source == l.destination || l.latency_ns < 0)
      fail(BCIR_MV_ERR_INVALID);
    if (s.link(l.source, l.destination)) fail(BCIR_MV_ERR_INVALID);
    s.links.push_back(l);
  }
  need_ptr(in->homes, in->n_homes);
  need_ptr(in->classes, in->n_classes);
  need_ptr(in->codecs, in->n_codecs);
  need_ptr(in->sites, in->n_sites);
  need_ptr(in->remat, in->n_remat);
  for (size_t i = 0; i < in->n_homes; i++) {
    if (in->homes[i].bank >= hw.n_banks) fail(BCIR_MV_ERR_INVALID);
    if (!s.homes.emplace(in->homes[i].rid, in->homes[i].bank).second) fail(BCIR_MV_ERR_INVALID);
  }
  for (size_t i = 0; i < in->n_classes; i++) {
    int32_t c = in->classes[i].cls;
    if (c < 0 || c > 2) fail(BCIR_MV_ERR_INVALID);
    if (!s.classes.emplace(in->classes[i].rid, c).second) fail(BCIR_MV_ERR_INVALID);
  }
  for (size_t i = 0; i < in->n_codecs; i++) {
    int32_t b = in->codecs[i].bits;
    if (b < 1 || b > 31) fail(BCIR_MV_ERR_INVALID);
    if (!s.codecs.emplace(in->codecs[i].rid, b).second) fail(BCIR_MV_ERR_INVALID);
  }
  for (size_t i = 0; i < in->n_sites; i++) {
    const bcir_mv_sites &x = in->sites[i];
    need_ptr(x.banks, x.n_banks);
    if (!x.n_banks) fail(BCIR_MV_ERR_INVALID);
    vec<size_t> b(s.sites.get_allocator().resource());
    for (size_t k = 0; k < x.n_banks; k++) {
      // a bank the hardware declares, and never a device register file (`compute_banks`)
      if (x.banks[k] >= hw.n_banks || hw.banks[x.banks[k]].domain == BCIR_MV_MMIO) fail(BCIR_MV_ERR_INVALID);
      b.push_back(x.banks[k]);
    }
    if (!s.sites.emplace(x.claim, std::move(b)).second) fail(BCIR_MV_ERR_INVALID);
  }
  for (size_t i = 0; i < in->n_remat; i++)
    if (!s.remat.insert(in->remat[i]).second) fail(BCIR_MV_ERR_INVALID);
  if (in->deadline < 0 || in->max_hops < 1 || in->max_hops > 16) fail(BCIR_MV_ERR_INVALID);
  s.deadline = in->deadline;
  s.max_hops = in->max_hops;
}

uint64_t spec_digest(const Spec &s, Mr *mr) {
  Text o(mr);
  o += "{\"classes\":[";
  bool first = true;
  static const char *const kClass[] = {"immutable", "recomputable", "mutable"};
  for (auto &[rid, c] : s.classes) {
    if (!first) o.push_back(',');
    first = false;
    o.push_back('[');
    json_int(o, rid);
    o.push_back(',');
    json_str(o, kClass[c]);
    o.push_back(']');
  }
  o += "],\"codecs\":[";
  first = true;
  for (auto &[rid, b] : s.codecs) {
    if (!first) o.push_back(',');
    first = false;
    o.push_back('[');
    json_int(o, rid);
    o.push_back(',');
    json_int(o, b);
    o.push_back(']');
  }
  o += "],\"deadline\":";
  json_int(o, s.deadline);
  o += ",\"hardware\":";
  json_str(o, s.hw_digest);
  o += ",\"homes\":[";
  first = true;
  for (auto &[rid, b] : s.homes) {
    if (!first) o.push_back(',');
    first = false;
    o.push_back('[');
    json_int(o, rid);
    o.push_back(',');
    json_str(o, s.banks[b].name);
    o.push_back(']');
  }
  o += "],\"max_hops\":";
  json_int(o, s.max_hops);
  o += ",\"remat\":[";
  first = true;
  for (int64_t r : s.remat) {
    if (!first) o.push_back(',');
    first = false;
    json_int(o, r);
  }
  o += "],\"sites\":[";
  first = true;
  for (auto &[cid, banks] : s.sites) {
    if (!first) o.push_back(',');
    first = false;
    o.push_back('[');
    json_int(o, cid);
    o += ",[";
    for (size_t k = 0; k < banks.size(); k++) {
      if (k) o.push_back(',');
      json_str(o, s.banks[banks[k]].name);
    }
    o += "]]";
  }
  o += "]}";
  return u64_digest(o);
}

// A path's order (`MovementSpec.route`'s key and `_route_from`'s): hops, summed latency, then the banks' names.
struct PathKey {
  int64_t hops;
  Wide lat;
  vec<size_t> path;
};
bool path_less(const Spec &s, const vec<size_t> &a, const vec<size_t> &b) {
  size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; i++)
    if (a[i] != b[i]) return s.before(a[i], b[i]);
  return a.size() < b.size();
}
bool key_less(const Spec &s, const PathKey &a, const PathKey &b) {
  if (a.hops != b.hops) return a.hops < b.hops;
  if (!(a.lat == b.lat)) return a.lat < b.lat;
  return path_less(s, a.path, b.path);
}

// `MovementSpec.route(src, dst)`: the heap's order, every frontier entry kept.
bool route(const Spec &s, size_t src, size_t dst, vec<size_t> &out, Mr *mr) {
  out.clear();
  if (src == dst) {
    out.push_back(src);
    return true;
  }
  dict<size_t, PathKey> best(mr);
  vec<PathKey> heap(mr);
  auto greater = [&s](const PathKey &a, const PathKey &b) { return key_less(s, b, a); };
  PathKey start{0, Wide(), vec<size_t>(1, src, mr)};
  best.emplace(src, start);
  heap.push_back(start);
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), greater);
    PathKey k = std::move(heap.back());
    heap.pop_back();
    size_t here = k.path.back();
    if (here == dst) {
      out.assign(k.path.begin(), k.path.end());
      return true;
    }
    if (k.hops >= s.max_hops) continue;
    auto it = best.find(here);
    if (it != best.end() && key_less(s, it->second, k)) continue;
    for (const bcir_mv_link &l : s.links) {
      if (l.source != here) continue;
      if (std::find(k.path.begin(), k.path.end(), l.destination) != k.path.end()) continue;
      Wide lat = k.lat;
      lat += l.latency_ns;
      PathKey nk{k.hops + 1, lat, vec<size_t>(k.path, mr)};
      nk.path.push_back(l.destination);
      auto bt = best.find(l.destination);
      if (bt == best.end() || key_less(s, nk, bt->second)) {
        best.insert_or_assign(l.destination, nk);
        heap.push_back(std::move(nk));
        std::push_heap(heap.begin(), heap.end(), greater);
      }
    }
  }
  return false;
}

Wide route_latency(const Spec &s, const vec<size_t> &r) {
  Wide lat;
  for (size_t i = 0; i + 1 < r.size(); i++) lat += s.link(r[i], r[i + 1])->latency_ns;
  return lat;
}

// `_move_kind`.
int32_t move_kind(const Spec &s, const vec<size_t> &r) {
  if (r.size() > 2) return BCIR_MV_STAGED;
  bool host = s.banks[r.front()].domain == BCIR_MV_RAM || s.banks[r.back()].domain == BCIR_MV_RAM;
  return host ? BCIR_MV_DIRECT : BCIR_MV_PEER;
}

// `_declared_domain`: a remapped claim keeps its domain while it touches that domain, else declares its site's.
template <class DomainOf>
int32_t declared_domain(int32_t own, const int64_t *rd, size_t nrd, const int64_t *wr, size_t nwr, DomainOf dom,
                        int32_t site_domain) {
  bool any = false, mine = false;
  auto look = [&](int64_t r) {
    int32_t d;
    if (dom(r, &d)) {
      any = true;
      mine |= d == own;
    }
  };
  for (size_t j = 0; j < nrd; j++) look(rd[j]);
  for (size_t j = 0; j < nwr; j++) look(wr[j]);
  return !any || mine ? own : site_domain;
}

bool whole_write(const Claim &c, const Res &r) { return c.count >= r.count && !c.dyn; }

int64_t bytes_of(const Res &r) { return mul64(r.count, r.elem); }
// `_aligned_bytes`: the bytes rounded up to the larger of the resource's and the bank's alignment (both sizes are
// non-negative: the loader refuses a negative count or element size).
int64_t aligned_bytes(const Res &r, int64_t bank_alignment) {
  int64_t a = std::max(r.align, bank_alignment);
  int64_t b = mul64(r.count, r.elem);
  int64_t q = b / a + (b % a != 0);
  return mul64(q, a);
}

// --- the certificates (`replay_certificate`, `accuracy_certificate`) ------------------------------------------------

uint64_t replay_certificate(const Model &m, const Versions &v, const Claim &p, int64_t rid, std::string_view site,
                            Mr *mr) {
  Text o(mr);
  o += "{\"count\":";
  json_int(o, p.count);
  o += ",\"inputs\":[";
  const vec<Key> &in = v.inputs.at(p.id);
  for (size_t i = 0; i < in.size(); i++) {
    if (i) o.push_back(',');
    o.push_back('[');
    json_int(o, in[i].first);
    o.push_back(',');
    json_int(o, in[i].second);
    o.push_back(']');
  }
  o += "],\"law\":\"MV7\",\"op\":";
  json_str(o, p.op);
  o += ",\"opcode\":";
  json_int(o, p.opcode);
  o += ",\"output\":[";
  json_int(o, rid);
  o.push_back(',');
  json_int(o, v.writes.at({p.id, rid}));
  o += "],\"producer\":";
  json_int(o, p.id);
  o += ",\"site\":";
  json_str(o, site);
  o.push_back('}');
  (void)m;
  return u64_digest(o);
}

uint64_t accuracy_certificate(int64_t rid, int64_t bits, vec<const Claim *> readers, Mr *mr) {
  std::stable_sort(readers.begin(), readers.end(), [](const Claim *a, const Claim *b) { return a->id < b->id; });
  Text o(mr);
  o += "{\"bits\":";
  json_int(o, bits);
  o += ",\"law\":\"MV8\",\"readers\":[";
  for (size_t i = 0; i < readers.size(); i++) {
    if (i) o.push_back(',');
    o.push_back('[');
    json_int(o, readers[i]->id);
    o.push_back(',');
    json_int(o, readers[i]->tol);
    o.push_back(',');
    json_int(o, accuracy_bound(*readers[i], bits));
    o.push_back(']');
  }
  o += "],\"rid\":";
  json_int(o, rid);
  o.push_back('}');
  return u64_digest(o);
}

// --- the transform (`_Builder`) ------------------------------------------------------------------------------------

struct TClaim {
  int64_t id;
  int32_t origin;   // 0 M's claim, 1 a move, 2 a remat
  int64_t source;   // the M claim (origin 0) or the producer (2); -1 for a move
  vec<int64_t> rd, wr;
  int32_t domain;
  int64_t count;
  int32_t far;
  size_t src_bank, dst_bank;
};
struct Copy { int64_t rid, logical; size_t bank; int64_t episode; };
struct Move {
  int64_t claim, rid;
  size_t src_bank, dst_bank;
  int64_t src_copy, dst_copy;
  vec<size_t> route;
  int32_t kind, coherence;
  int64_t version, size_bytes, producer;
  int32_t bits;
  uint64_t cert;
  Opt after, before;
  uint32_t flags = 0;
};
struct Evict {
  int64_t rid;
  size_t bank;
  int64_t phase;
  bool operator==(const Evict &o) const { return rid == o.rid && bank == o.bank && phase == o.phase; }
};
struct TPhase {
  int64_t id;
  int32_t role;
  int64_t anchor;
  vec<int64_t> deps;
  vec<TClaim> claims;
};

struct Transform {
  explicit Transform(Mr *mr) : phases(mr), copies(mr), moves(mr), evictions(mr), domain(mr) {}
  vec<TPhase> phases;
  dict<int64_t, Copy> copies;
  vec<Move> moves;
  vec<Evict> evictions;
  dict<int64_t, int32_t> domain;  // every M' resource's domain
};

struct State {
  int64_t copy, version;
  bool exact;
  int64_t user = kNone, phase = kNone;  // the last user claim and its M' phase
};

class Builder {
 public:
  Builder(const Model &m, const Spec &s, const dict<int64_t, size_t> &sites, const std::pmr::set<int64_t> &remat,
          const std::pmr::set<int64_t> &compress, const vec<Evict> &evictions, Mr *mr)
      : m_(m), s_(s), sites_(sites), remat_(remat), compress_(compress), ev_(evictions), mr_(mr), v_(versions_of(m, mr)),
        order_(execution_order(m, mr)), pid_of_(mr), by_id_(mr), copies_(mr), domain_(mr), episodes_(mr),
        state_(mr), writer_phase_(mr), cur_(mr), moves_(mr), claims_(mr), extra_(mr), extra_order_(mr),
        extra_deps_(mr), in_pid_(mr), out_pid_(mr), homes_(mr) {
    for (auto [pid, ci] : order_) {
      pid_of_[m.claims[ci].id] = pid;
      by_id_[m.claims[ci].id] = &m.claims[ci];
    }
    int64_t mr_ = 0, mc = 0, mp = 0;
    bool any = false;
    for (const Res &r : m.res) { mr_ = any ? std::max(mr_, r.rid) : r.rid; any = true; }
    next_rid_ = add64(any ? mr_ : 0, 1);
    any = false;
    for (const Claim &c : m.claims) { mc = any ? std::max(mc, c.id) : c.id; any = true; }
    next_cid_ = add64(any ? mc : 0, 1);
    any = false;
    for (const Phase &p : m.phases) { mp = any ? std::max(mp, p.id) : p.id; any = true; }
    next_pid_ = add64(any ? mp : 0, 1);
    for (const Phase &p : m.phases) claims_.try_emplace(p.id, vec<TClaim>(mr));
    for (const Res &r : m.res) cur_[r.rid] = 0;
    for (const Res &r : m.res) {
      size_t home = s.home_of(m, r.rid);
      if (s.banks[home].domain != r.domain) refuse(BCIR_MV_R_HOME_DOMAIN, r.rid);
      copies_[r.rid] = Copy{r.rid, r.rid, home, 0};
      domain_[r.rid] = r.domain;
      if (r.domain == BCIR_MV_MMIO) continue;
      homes_[r.rid] = home;
      state_[{r.rid, home}] = State{r.rid, 0, true};
    }
  }

  void build(Transform &out) {
    bool started = false;
    int64_t seen = 0;
    for (size_t index = 0; index < order_.size(); index++) {
      auto [pid, ci] = order_[index];
      const Claim &c = m_.claims[ci];
      if (!started || pid != seen) {
        started = true;
        seen = pid;
        apply_evictions(pid);
      }
      size_t site = sites_.at(c.id);
      bool all_isolated = true;
      for (size_t j = 0; j < c.nrd; j++) all_isolated &= m_.isolated(c.rd[j]);
      for (size_t j = 0; j < c.nwr; j++) all_isolated &= m_.isolated(c.wr[j]);
      if (all_isolated) {
        TClaim t = original(c);
        t.rd.assign(c.rd, c.rd + c.nrd);
        t.wr.assign(c.wr, c.wr + c.nwr);
        t.domain = c.domain;
        claims_.at(pid).push_back(std::move(t));
        continue;
      }
      vec<int64_t> rd(mr_), wr(mr_);
      for (size_t j = 0; j < c.nrd; j++)
        rd.push_back(m_.isolated(c.rd[j]) ? c.rd[j] : need(index, pid, c, c.rd[j], site));
      for (size_t j = 0; j < c.nwr; j++) {
        int64_t r = c.wr[j];
        if (m_.isolated(r)) {
          wr.push_back(r);
          continue;
        }
        if (s_.class_of(r) == BCIR_MV_IMMUTABLE) refuse(BCIR_MV_R_IMMUTABLE, c.id, r);
        if (c.reads(r) || !whole_write(c, *m_.resource(r))) {
          wr.push_back(need(index, pid, c, r, site));
        } else {
          auto st = state_.find({r, site});
          if (st != state_.end()) reuse(pid, st->second.copy);
          wr.push_back(st != state_.end() ? st->second.copy : new_copy(r, site));
        }
      }
      TClaim t = original(c);
      t.domain = declared_domain(c.domain, rd.data(), rd.size(), wr.data(), wr.size(), dom_of(),
                                 s_.banks[site].domain);
      t.rd = rd;
      t.wr = wr;
      claims_.at(pid).push_back(std::move(t));
      for (size_t j = 0; j < c.nwr; j++) {
        int64_t r = c.wr[j];
        if (m_.isolated(r)) continue;
        cur_[r] = v_.writes.at({c.id, r});
        state_[{r, site}] = State{wr[j], cur_[r], true, c.id, pid};
        writer_phase_[wr[j]] = pid;
      }
    }
    for (auto &[rid, home] : homes_) {
      if (s_.class_of(rid) != BCIR_MV_MUTABLE || v_.final_of(rid) == 0) continue;
      auto st = state_.find({rid, home});
      if (st != state_.end() && st->second.copy == rid && st->second.version == cur_[rid]) continue;
      writeback(final_phase(), rid, -1);
    }
    assemble(out);
  }

 private:
  TClaim original(const Claim &c) {
    TClaim t{c.id, 0, c.id, vec<int64_t>(mr_), vec<int64_t>(mr_), c.domain, c.count, 0, 0, 0};
    return t;
  }
  struct DomOf {
    const dict<int64_t, int32_t> *domain;
    bool operator()(int64_t r, int32_t *d) const {
      auto it = domain->find(r);
      if (it == domain->end()) return false;
      *d = it->second;
      return true;
    }
  };
  DomOf dom_of() const { return DomOf{&domain_}; }

  int64_t new_phase() {
    int64_t pid = next_pid_;
    next_pid_ = add64(next_pid_, 1);
    extra_.try_emplace(pid, vec<TClaim>(mr_));
    extra_order_.push_back(pid);
    extra_deps_.try_emplace(pid, std::pmr::set<int64_t>(mr_));
    return pid;
  }
  int64_t inbound(int64_t pid) {
    auto it = in_pid_.find(pid);
    if (it != in_pid_.end()) return it->second;
    int64_t i = new_phase();
    in_pid_[pid] = i;
    return i;
  }
  int64_t outbound(int64_t pid) {
    for (auto &[a, o] : out_pid_)
      if (a == pid) return o;
    int64_t o = new_phase();
    out_pid_.push_back({pid, o});
    extra_deps_.at(o).insert(pid);
    return o;
  }
  int64_t final_phase() {
    if (!has_final_) {
      final_ = new_phase();
      has_final_ = true;
    }
    return final_;
  }
  void after(int64_t phase, int64_t dep) {
    if (dep == kNone || dep == phase) return;
    extra_deps_.try_emplace(phase, std::pmr::set<int64_t>(mr_)).first->second.insert(dep);
  }
  // `_reuse`: M phase `pid` touches a copy as it stands; if a phase the transform made landed it, `pid` must run after
  // that phase (`order_landed`).
  void reuse(int64_t pid, int64_t copy) {
    auto it = writer_phase_.find(copy);
    if (it != writer_phase_.end() && extra_.count(it->second)) landed_.push_back({pid, it->second});
  }

  // `_graph`: each M' phase's dependences as `assemble` writes them (the final phase, a sink, left out).
  dict<int64_t, std::pmr::set<int64_t>> graph() const {
    dict<int64_t, std::pmr::set<int64_t>> deps(mr_);
    auto extra_of = [this](int64_t pid, std::pmr::set<int64_t> &into) {
      auto it = extra_deps_.find(pid);
      if (it != extra_deps_.end()) into.insert(it->second.begin(), it->second.end());
    };
    for (const Phase &ph : m_.phases) {
      std::pmr::set<int64_t> &d = deps.try_emplace(ph.id, std::pmr::set<int64_t>(mr_)).first->second;
      d.insert(ph.deps, ph.deps + ph.ndeps);
      extra_of(ph.id, d);
      d.erase(ph.id);
      auto in = in_pid_.find(ph.id);
      if (in != in_pid_.end()) {
        d.insert(in->second);
        std::pmr::set<int64_t> &di = deps.try_emplace(in->second, std::pmr::set<int64_t>(mr_)).first->second;
        di.insert(ph.deps, ph.deps + ph.ndeps);
        extra_of(in->second, di);
        di.erase(in->second);
      }
    }
    for (auto &[anchor, o] : out_pid_) {
      (void)anchor;
      std::pmr::set<int64_t> &d = deps.try_emplace(o, std::pmr::set<int64_t>(mr_)).first->second;
      extra_of(o, d);
      d.erase(o);
    }
    return deps;
  }

  // `_reaches`: whether `target` is `start` or one of its dependences, transitively.
  bool reaches(const dict<int64_t, std::pmr::set<int64_t>> &deps, int64_t start, int64_t target) const {
    std::pmr::set<int64_t> seen(mr_);
    vec<int64_t> stack(mr_);
    seen.insert(start);
    stack.push_back(start);
    while (!stack.empty()) {
      int64_t here = stack.back();
      stack.pop_back();
      if (here == target) return true;
      auto it = deps.find(here);
      if (it == deps.end()) continue;
      for (int64_t d : it->second)
        if (seen.insert(d).second) stack.push_back(d);
    }
    return false;
  }

  // `_order_landed`: a phase that touches a copy another phase of M' landed runs after it (a copy reused across two
  // phases M leaves unordered would race, MV4), the dependence added only where the graph does not already imply it.
  void order_landed() {
    if (landed_.empty()) return;
    dict<int64_t, std::pmr::set<int64_t>> deps = graph();
    for (auto [reader, writer] : landed_) {
      if (reaches(deps, reader, writer)) continue;
      if (reaches(deps, writer, reader)) refuse(BCIR_MV_R_ORDER, reader, writer);
      extra_deps_.try_emplace(reader, std::pmr::set<int64_t>(mr_)).first->second.insert(writer);
      deps.try_emplace(reader, std::pmr::set<int64_t>(mr_)).first->second.insert(writer);
    }
  }

  int64_t writer_of(int64_t copy) const {
    auto it = writer_phase_.find(copy);
    return it == writer_phase_.end() ? kNone : it->second;
  }

  vec<size_t> fresh_banks(int64_t rid, bool exact_only = true) {
    vec<size_t> out(mr_);
    int64_t v = cur_.at(rid);
    for (auto it = state_.lower_bound({rid, 0}); it != state_.end() && it->first.first == rid; ++it)
      if (it->second.version == v && (it->second.exact || !exact_only)) out.push_back(it->first.second);
    std::sort(out.begin(), out.end(), [this](size_t a, size_t b) { return s_.before(a, b); });
    return out;
  }

  int64_t new_copy(int64_t rid, size_t bank) {
    int64_t &e = episodes_[{rid, bank}];
    e = add64(e, 1);
    int64_t crid = next_rid_;
    next_rid_ = add64(next_rid_, 1);
    copies_[crid] = Copy{crid, rid, bank, e};
    domain_[crid] = s_.banks[bank].domain;
    return crid;
  }

  bool route_from(int64_t rid, size_t dst, vec<size_t> &out) {
    bool have = false;
    int64_t best_len = 0;
    Wide best_lat;
    vec<size_t> r(mr_);
    for (size_t src : fresh_banks(rid)) {
      if (src == dst) continue;
      if (!route(s_, src, dst, r, mr_)) continue;
      int64_t len = static_cast<int64_t>(r.size());
      Wide lat = route_latency(s_, r);
      if (!have || len < best_len ||
          (len == best_len && (lat < best_lat || (lat == best_lat && path_less(s_, r, out))))) {
        have = true;
        best_len = len;
        best_lat = lat;
        out.assign(r.begin(), r.end());
      }
    }
    return have;
  }

  // One move claim a hop of `r` into `phase`, each landing a fresh copy (the home copy itself for a writeback's last).
  void hops(int64_t phase, int64_t rid, const vec<size_t> &r, int32_t kind, int32_t coherence, bool home, int32_t bits,
            uint64_t cert) {
    const Res &res = *m_.resource(rid);
    int64_t v = cur_.at(rid);
    size_t n = r.size() - 1;
    for (size_t index = 0; index < n; index++) {
      size_t a = r[index], b = r[index + 1];
      int64_t src = state_.at({rid, a}).copy;
      bool last = index == n - 1;
      int32_t hop_kind = n == 1 || (last && kind == BCIR_MV_EVICTED) ? kind : BCIR_MV_STAGED;
      int64_t dst = last && home ? rid : new_copy(rid, b);
      int32_t far = s_.banks[a].domain != s_.banks[b].domain;
      int64_t count = res.count;
      if (bits) {
        // max(1, ceil(count * bits / (8 * elem))), without the product: count = q * den + r, and r * bits / den is
        // accumulated a remainder at a time (bits is at most 31, r below den)
        if (res.elem == 0) fail(BCIR_MV_ERR_INVALID);  // the oracle divides by zero
        int64_t den = mul64(8, res.elem);
        int64_t q = res.count / den, whole = 0;
        uint64_t r = static_cast<uint64_t>(res.count % den), rem = 0, uden = static_cast<uint64_t>(den);
        for (int32_t k = 0; k < bits; k++) {
          rem += r;  // two values below den <= 2**63 - 1: below 2**64
          if (rem >= uden) {
            rem -= uden;
            whole++;
          }
        }
        int64_t ceil = add64(add64(mul64(q, bits), whole), rem > 0 ? 1 : 0);
        count = std::max<int64_t>(1, ceil);
      }
      TClaim t{next_cid_, 1, -1, vec<int64_t>(1, src, mr_), vec<int64_t>(1, dst, mr_), s_.banks[b].domain, count, far,
               a, b};
      next_cid_ = add64(next_cid_, 1);
      after(phase, writer_of(src));
      Move mv{t.id, rid, a, b, src, dst, vec<size_t>(r, mr_), bits ? BCIR_MV_COMPRESSED : hop_kind,
              last ? coherence : BCIR_MV_NONE, v, bytes_of(res), -1, bits, cert, Opt(), Opt(), 0u};
      extra_.at(phase).push_back(std::move(t));
      moves_.push_back(std::move(mv));
      State &st = state_.at({rid, a});
      st.user = moves_.back().claim;
      st.phase = phase;
      state_[{rid, b}] = State{dst, v, bits == 0, moves_.back().claim, phase};
      writer_phase_[dst] = phase;
    }
  }

  // `_readers_until_write`.
  vec<const Claim *> readers_until_write(size_t index, int64_t rid, size_t site) {
    vec<const Claim *> out(mr_);
    for (size_t i = index; i < order_.size(); i++) {
      const Claim &c = m_.claims[order_[i].second];
      if (c.reads(rid) && sites_.at(c.id) == site) out.push_back(&c);
      if (c.writes(rid)) break;
    }
    return out;
  }

  // `_next_writer_site`: the bank of the next claim, from `index` on, that writes `rid`.
  std::optional<size_t> next_writer_site(size_t index, int64_t rid) const {
    for (size_t i = index; i < order_.size(); i++) {
      const Claim &c = m_.claims[order_[i].second];
      if (c.writes(rid)) return sites_.at(c.id);
    }
    return std::nullopt;
  }

  // `_replayable_input`: an exact copy there holds the version (a lossy one cannot serve a replay), or it is the
  // current version and a route lands it.
  bool replayable(int64_t rid, int64_t version, size_t site) {
    auto it = state_.find({rid, site});
    if (it != state_.end() && it->second.version == version) return it->second.exact;
    if (m_.isolated(rid) || cur_.at(rid) != version) return false;
    vec<size_t> r(mr_);
    return route_from(rid, site, r);
  }

  // `_need`, on an explicit stack: a remat first lands what its producer reads, which may itself be a remat.
  int64_t need(size_t index, int64_t pid, const Claim &claim, int64_t rid, size_t site) {
    struct Frame { int64_t rid; int stage; size_t next; int64_t producer; int64_t phase; };
    vec<Frame> stack(mr_);
    stack.push_back({rid, 0, 0, 0, 0});
    int64_t result = 0;
    while (!stack.empty()) {
      Frame &f = stack.back();
      if (f.stage == 0) {
        int64_t v = cur_.at(f.rid);
        auto st = state_.find({f.rid, site});
        if (st != state_.end() && st->second.version == v) {
          st->second.user = claim.id;
          st->second.phase = pid;
          reuse(pid, st->second.copy);
          result = st->second.copy;
          stack.pop_back();
          continue;
        }
        if (v > 0 && pid_of_.at(v_.producer.at({f.rid, v})) == pid) refuse(BCIR_MV_R_SAME_PHASE, claim.id, f.rid);
        f.phase = inbound(pid);
        if (remat_.count(f.rid) && s_.class_of(f.rid) == BCIR_MV_RECOMPUTABLE && v > 0) {
          int64_t producer = v_.producer.at({f.rid, v});
          const Claim &p = *by_id_.at(producer);
          bool ok = !*replay_unsafe(m_, p) && p.nwr == 1;
          if (ok)
            for (const Key &in : v_.inputs.at(producer))
              if (!replayable(in.first, in.second, site)) { ok = false; break; }
          if (ok) {
            f.stage = 1;
            f.producer = producer;
            f.next = 0;
            continue;
          }
        }
        vec<size_t> r(mr_);
        if (!route_from(f.rid, site, r)) refuse(BCIR_MV_R_NO_ROUTE, claim.id, f.rid, site);
        int32_t bits = 0;
        uint64_t cert = 0;
        // a compressed copy is read-only: were the next write of the resource to run in this bank, it would write
        // into the lossy copy, and its new version would leave through it
        if (compress_.count(f.rid) && s_.codec_of(f.rid) && r.size() == 2 && next_writer_site(index, f.rid) != site) {
          vec<const Claim *> readers = readers_until_write(index, f.rid, site);
          int32_t b = s_.codec_of(f.rid);
          bool all = !readers.empty();
          for (const Claim *c : readers) all = all && codec_admits(*c, b);
          if (all) {
            bits = b;
            cert = 1;  // bound to the copy's actual readers once M' is assembled
          }
        }
        hops(f.phase, f.rid, r, move_kind(s_, r), BCIR_MV_NONE, false, bits, cert);
        State &st2 = state_.at({f.rid, site});
        st2.user = claim.id;
        st2.phase = pid;
        result = st2.copy;
        stack.pop_back();
        continue;
      }
      // stage 1: land the replay's inputs at the versions its producer first read, then the clone
      const vec<Key> &inputs = v_.inputs.at(f.producer);
      if (f.next < inputs.size()) {
        Key in = inputs[f.next++];
        auto held = state_.find({in.first, site});
        if (held == state_.end() || held->second.version != in.second) stack.push_back({in.first, 0, 0, 0, 0});
        continue;
      }
      const Claim &p = *by_id_.at(f.producer);
      int64_t v = cur_.at(f.rid);
      int64_t dst = new_copy(f.rid, site);
      TClaim t{next_cid_, 2, p.id, vec<int64_t>(mr_), vec<int64_t>(1, dst, mr_), p.domain, p.count, 0, 0, 0};
      for (size_t j = 0; j < p.nrd; j++) t.rd.push_back(state_.at({p.rd[j], site}).copy);
      t.domain = declared_domain(p.domain, t.rd.data(), t.rd.size(), t.wr.data(), t.wr.size(), dom_of(),
                                 s_.banks[site].domain);
      next_cid_ = add64(next_cid_, 1);
      int64_t phase = f.phase;
      for (size_t j = 0; j < p.nrd; j++) {
        State &held = state_.at({p.rd[j], site});
        after(phase, writer_of(held.copy));
        held.user = t.id;
        held.phase = phase;
      }
      uint64_t cert = replay_certificate(m_, v_, p, f.rid, s_.banks[site].name, mr_);
      Move mv{t.id, f.rid, site, site, 0, dst, vec<size_t>(1, site, mr_), BCIR_MV_REMATERIALIZED, BCIR_MV_NONE, v,
              bytes_of(*m_.resource(f.rid)), p.id, 0, cert, Opt(), Opt(), 0u};
      extra_.at(phase).push_back(std::move(t));
      moves_.push_back(std::move(mv));
      state_[{f.rid, site}] = State{dst, v, true, claim.id, pid};
      writer_phase_[dst] = phase;
      result = dst;
      stack.pop_back();
    }
    return result;
  }

  void writeback(int64_t phase, int64_t rid, int32_t kind) {
    size_t home = homes_.at(rid);
    vec<size_t> r(mr_);
    if (!route_from(rid, home, r)) refuse(BCIR_MV_R_NO_WRITEBACK, 0, rid, home);
    hops(phase, rid, r, kind >= 0 ? kind : move_kind(s_, r), BCIR_MV_WRITEBACK, true, 0, 0);
  }

  void apply_evictions(int64_t pid) {
    for (const Evict &ev : ev_) {
      if (ev.phase != pid) continue;
      auto it = state_.find({ev.rid, ev.bank});
      if (it == state_.end() || it->second.copy == ev.rid) continue;
      int64_t last_phase = it->second.phase;
      int64_t v = cur_.at(ev.rid);
      bool only = false;
      if (it->second.version == v) {
        vec<size_t> fresh = fresh_banks(ev.rid);
        only = fresh.size() == 1 && fresh[0] == ev.bank;
      }
      int32_t cls = s_.class_of(ev.rid);
      int64_t freed_by = last_phase;
      if ((only && cls == BCIR_MV_MUTABLE) || (only && cls == BCIR_MV_RECOMPUTABLE && !remat_.count(ev.rid))) {
        int64_t out = outbound(last_phase);
        writeback(out, ev.rid, BCIR_MV_EVICTED);
        freed_by = out;
      }
      state_.erase({ev.rid, ev.bank});
      after(pid, freed_by);
      after(inbound(pid), freed_by);
    }
  }

  void assemble(Transform &out) {
    // an outbound phase sits right after its anchor in every chain the anchor was in
    for (size_t k = 0; k < out_pid_.size(); k++) {
      auto [anchor, o] = out_pid_[k];
      for (const Phase &ph : m_.phases)
        if (std::find(ph.deps, ph.deps + ph.ndeps, anchor) != ph.deps + ph.ndeps) after(ph.id, o);
      for (int64_t pid : extra_order_) {
        if (pid == o) continue;
        auto it = extra_deps_.find(pid);
        if (it != extra_deps_.end() && it->second.count(anchor)) after(pid, o);
      }
    }
    order_landed();
    for (const Phase &ph : m_.phases) {
      int64_t p = ph.id;
      auto in = in_pid_.find(p);
      if (in != in_pid_.end()) {
        int64_t i = in->second;
        std::pmr::set<int64_t> deps(ph.deps, ph.deps + ph.ndeps, mr_);
        auto ed = extra_deps_.find(i);
        if (ed != extra_deps_.end()) deps.insert(ed->second.begin(), ed->second.end());
        deps.erase(i);
        TPhase t{i, BCIR_MV_IN, p, vec<int64_t>(deps.begin(), deps.end(), mr_), vec<TClaim>(extra_.at(i), mr_)};
        out.phases.push_back(std::move(t));
        after(p, i);
      }
      // M's claims in M's declared order, M's deps first: nothing moved, nothing changed
      TPhase t{p, BCIR_MV_MAIN, p, vec<int64_t>(ph.deps, ph.deps + ph.ndeps, mr_), vec<TClaim>(mr_)};
      auto ed = extra_deps_.find(p);
      if (ed != extra_deps_.end())
        for (int64_t d : ed->second)
          if (d != p && std::find(ph.deps, ph.deps + ph.ndeps, d) == ph.deps + ph.ndeps) t.deps.push_back(d);
      const vec<TClaim> &mine = claims_.at(p);
      // the phase map holds the last phase of an id; a module the transform reads holds each once
      for (size_t k = 0; k < ph.n; k++) {
        int64_t cid = m_.claims[ph.first + k].id;
        for (const TClaim &c : mine)
          if (c.id == cid) {
            t.claims.push_back(c);
            break;
          }
      }
      out.phases.push_back(std::move(t));
    }
    vec<std::pair<int64_t, int64_t>> outs(out_pid_.begin(), out_pid_.end(), mr_);
    std::sort(outs.begin(), outs.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
    for (auto [anchor, o] : outs) {
      std::pmr::set<int64_t> deps(mr_);
      auto ed = extra_deps_.find(o);
      if (ed != extra_deps_.end()) deps = ed->second;
      deps.erase(o);
      TPhase t{o, BCIR_MV_OUT, anchor, vec<int64_t>(deps.begin(), deps.end(), mr_), vec<TClaim>(extra_.at(o), mr_)};
      out.phases.push_back(std::move(t));
    }
    if (has_final_) {
      std::pmr::set<int64_t> others(mr_);
      for (const TPhase &t : out.phases) others.insert(t.id);
      TPhase t{final_, BCIR_MV_FINAL, -1, vec<int64_t>(others.begin(), others.end(), mr_),
               vec<TClaim>(extra_.at(final_), mr_)};
      out.phases.push_back(std::move(t));
    }
    // a compressed copy's certificate names the claims that actually read it
    dict<int64_t, vec<const Claim *>> readers(mr_);
    for (const TPhase &t : out.phases)
      for (const TClaim &c : t.claims) {
        auto it = by_id_.find(c.id);
        if (it == by_id_.end()) continue;
        for (int64_t r : c.rd) readers.try_emplace(r, vec<const Claim *>(mr_)).first->second.push_back(it->second);
      }
    for (Move &mv : moves_)
      if (mv.bits) {
        auto it = readers.find(mv.dst_copy);
        mv.cert = accuracy_certificate(mv.rid, mv.bits, it == readers.end() ? vec<const Claim *>(mr_) : it->second, mr_);
      }
    out.copies = copies_;
    out.moves = moves_;
    out.evictions = ev_;
    out.domain = domain_;
  }

  const Model &m_;
  const Spec &s_;
  const dict<int64_t, size_t> &sites_;
  const std::pmr::set<int64_t> &remat_, &compress_;
  const vec<Evict> &ev_;
  Mr *mr_;
  Versions v_;
  vec<std::pair<int64_t, size_t>> order_;
  dict<int64_t, int64_t> pid_of_;
  dict<int64_t, const Claim *> by_id_;
  int64_t next_rid_ = 0, next_cid_ = 0, next_pid_ = 0;
  dict<int64_t, Copy> copies_;
  dict<int64_t, int32_t> domain_;
  dict<std::pair<int64_t, size_t>, int64_t> episodes_;
  dict<std::pair<int64_t, size_t>, State> state_;
  dict<int64_t, int64_t> writer_phase_;
  dict<int64_t, int64_t> cur_;
  vec<Move> moves_;
  dict<int64_t, vec<TClaim>> claims_;
  dict<int64_t, vec<TClaim>> extra_;
  vec<int64_t> extra_order_;
  dict<int64_t, std::pmr::set<int64_t>> extra_deps_;
  dict<int64_t, int64_t> in_pid_;
  vec<std::pair<int64_t, int64_t>> out_pid_;
  int64_t final_ = 0;
  bool has_final_ = false;
  dict<int64_t, size_t> homes_;
  vec<std::pair<int64_t, int64_t>> landed_{mr_};  // (M phase, the phase the transform made that landed its copy)
};

// The topological order and execution order of a built M'.
vec<int64_t> topo_of(const Transform &t, Mr *mr) {
  dict<int64_t, size_t> pmap(mr);
  vec<int64_t> roots(mr);
  for (size_t i = 0; i < t.phases.size(); i++) {
    pmap[t.phases[i].id] = i;
    roots.push_back(t.phases[i].id);
  }
  auto known = [&pmap](int64_t d) { return pmap.count(d) != 0; };
  return topo_order(
      roots,
      [&](int64_t pid) {
        const TPhase &p = t.phases[pmap.at(pid)];
        return std::make_tuple(p.deps.data(), p.deps.size(), known);
      },
      mr);
}

// `movement_edges`' windows: the last claim before a move that wrote its source copy, the first after it that reads
// its destination.
void windows(Transform &t, Mr *mr) {
  dict<int64_t, size_t> pmap(mr);
  for (size_t i = 0; i < t.phases.size(); i++) pmap[t.phases[i].id] = i;
  vec<const TClaim *> order(mr);
  for (int64_t pid : topo_of(t, mr)) {
    const TPhase &p = t.phases[pmap.at(pid)];
    size_t start = order.size();
    for (const TClaim &c : p.claims) order.push_back(&c);
    std::stable_sort(order.begin() + static_cast<std::ptrdiff_t>(start), order.end(),
                     [](const TClaim *a, const TClaim *b) { return a->id < b->id; });
  }
  dict<int64_t, vec<size_t>> writes(mr), reads(mr);
  dict<int64_t, size_t> index(mr);
  for (size_t i = 0; i < order.size(); i++) {
    index[order[i]->id] = i;
    for (int64_t r : order[i]->rd) reads.try_emplace(r, vec<size_t>(mr)).first->second.push_back(i);
    for (int64_t r : order[i]->wr) writes.try_emplace(r, vec<size_t>(mr)).first->second.push_back(i);
  }
  for (Move &mv : t.moves) {
    size_t at = index.at(mv.claim);
    bool remat = mv.kind == BCIR_MV_REMATERIALIZED;
    mv.after.reset();
    if (!remat) {
      auto it = writes.find(mv.src_copy);
      if (it != writes.end())
        for (size_t i : it->second)
          if (i < at) mv.after = order[i]->id;
    }
    mv.before.reset();
    auto it = reads.find(mv.dst_copy);
    if (it != reads.end())
      for (size_t i : it->second)
        if (i > at) {
          mv.before = order[i]->id;
          break;
        }
    mv.flags = BCIR_MV_HAS_CLAIM | (mv.after ? uint32_t{BCIR_MV_HAS_AFTER} : 0u) |
               (mv.before ? uint32_t{BCIR_MV_HAS_BEFORE} : 0u) | (remat ? uint32_t{BCIR_MV_HAS_PRODUCER} : 0u);
  }
}

// --- choices and the transform's entry ---------------------------------------------------------------------------

// `default_sites`: the home of a claim's first memory operand, else the first compute bank.
dict<int64_t, size_t> default_sites(const Model &m, const Spec &s, Mr *mr) {
  dict<int64_t, size_t> out(mr);
  for (auto [pid, ci] : execution_order(m, mr)) {
    (void)pid;
    const Claim &c = m.claims[ci];
    long home = -1;
    for (size_t j = 0; j < c.nrd + c.nwr && home < 0; j++) {
      int64_t r = j < c.nrd ? c.rd[j] : c.wr[j - c.nrd];
      if (!m.isolated(r)) home = static_cast<long>(s.home_of(m, r));
    }
    if (home < 0) {
      if (s.compute.empty()) fail(BCIR_MV_ERR_INVALID);  // the oracle's IndexError: no memory bank to run in
      home = static_cast<long>(s.compute[0]);
    }
    out[c.id] = static_cast<size_t>(home);
  }
  return out;
}

// `site_choices`, in execution order.
vec<std::pair<int64_t, vec<size_t>>> site_choices(const Model &m, const Spec &s, Mr *mr) {
  dict<int64_t, size_t> base = default_sites(m, s, mr);
  vec<std::pair<int64_t, vec<size_t>>> out(mr);
  for (auto [pid, ci] : execution_order(m, mr)) {
    (void)pid;
    const Claim &c = m.claims[ci];
    bool pinned = c.domain == BCIR_MV_MMIO || c.vol;
    for (size_t j = 0; j < c.nrd; j++) pinned |= m.isolated(c.rd[j]);
    for (size_t j = 0; j < c.nwr; j++) pinned |= m.isolated(c.wr[j]);
    const vec<size_t> *allowed = s.sites_for(c.id);
    if (pinned) {
      // pinned to its home, unless the spec's restriction leaves that out: then nowhere
      bool home = !allowed || std::find(allowed->begin(), allowed->end(), base.at(c.id)) != allowed->end();
      out.push_back({c.id, home ? vec<size_t>(1, base.at(c.id), mr) : vec<size_t>(mr)});
      continue;
    }
    out.push_back({c.id, allowed ? vec<size_t>(*allowed, mr) : vec<size_t>(s.compute, mr)});
  }
  return out;
}

struct Choice {
  explicit Choice(Mr *mr) : sites(mr), remat(mr), compress(mr) {}
  dict<int64_t, size_t> sites;
  std::pmr::set<int64_t> remat, compress;
};

void load_choice(const bcir_mv_choice *in, const Model &m, const Spec &s, Choice &c, Mr *mr) {
  if (!in) fail(BCIR_MV_ERR_INVALID);
  need_ptr(in->sites, in->n_sites);
  need_ptr(in->remat, in->n_remat);
  need_ptr(in->compress, in->n_compress);
  if (in->sites) {
    for (size_t i = 0; i < in->n_sites; i++) {
      if (in->sites[i].bank >= s.banks.size()) fail(BCIR_MV_ERR_INVALID);
      if (!c.sites.emplace(in->sites[i].claim, in->sites[i].bank).second) fail(BCIR_MV_ERR_INVALID);
    }
  } else {
    c.sites = default_sites(m, s, mr);
  }
  for (size_t i = 0; i < in->n_remat; i++)
    if (!c.remat.insert(in->remat[i]).second) fail(BCIR_MV_ERR_INVALID);
  for (size_t i = 0; i < in->n_compress; i++)
    if (!c.compress.insert(in->compress[i]).second) fail(BCIR_MV_ERR_INVALID);
}

// `transform(module, spec, sites, ...)`: the choice checked against `site_choices`, then the builder.
void transform(const Model &m, const Spec &s, const Choice &c, vec<Evict> evictions, Transform &out, Mr *mr) {
  auto choices = site_choices(m, s, mr);
  for (auto &[cid, allowed] : choices) {
    auto it = c.sites.find(cid);
    if (it == c.sites.end()) refuse(BCIR_MV_R_NO_SITE, cid);
    if (std::find(allowed.begin(), allowed.end(), it->second) == allowed.end())
      refuse(BCIR_MV_R_SITE, cid, static_cast<int64_t>(it->second));
  }
  // `tuple(sorted(set(evictions), key=lambda e: (e.phase, e.rid, e.bank)))`
  vec<Evict> ev(mr);
  for (const Evict &e : evictions)
    if (std::find(ev.begin(), ev.end(), e) == ev.end()) ev.push_back(e);
  std::sort(ev.begin(), ev.end(), [&s](const Evict &a, const Evict &b) {
    if (a.phase != b.phase) return a.phase < b.phase;
    if (a.rid != b.rid) return a.rid < b.rid;
    return s.before(a.bank, b.bank);
  });
  Builder b(m, s, c.sites, c.remat, c.compress, ev, mr);
  b.build(out);
  windows(out, mr);
}

// --- capacity (`copy_intervals`, `bank_occupancy`, `_overflow`, `_victim`) ----------------------------------------------

struct Interval { int64_t rid; int64_t first, last; vec<int64_t> touched; };

vec<Interval> copy_intervals(const Transform &t, Mr *mr) {
  vec<int64_t> topo = topo_of(t, mr);
  dict<int64_t, int64_t> pos(mr);
  for (size_t i = 0; i < topo.size(); i++) pos[topo[i]] = static_cast<int64_t>(i);
  vec<Interval> out(mr);
  dict<int64_t, size_t> at(mr);
  auto touch = [&](int64_t rid, int64_t p) {
    if (!t.copies.count(rid)) return;
    auto it = at.find(rid);
    if (it == at.end()) {
      at[rid] = out.size();
      out.push_back(Interval{rid, p, p, vec<int64_t>(1, p, mr)});
      return;
    }
    Interval &iv = out[it->second];
    iv.first = std::min(iv.first, p);
    iv.last = std::max(iv.last, p);
    if (std::find(iv.touched.begin(), iv.touched.end(), p) == iv.touched.end()) iv.touched.push_back(p);
  };
  for (const TPhase &ph : t.phases)
    for (const TClaim &c : ph.claims) {
      for (int64_t r : c.rd) touch(r, pos.at(ph.id));
      for (int64_t r : c.wr) touch(r, pos.at(ph.id));
    }
  return out;
}

struct Fit {
  const Model &m;
  const Spec &s;
  const Transform &t;
  int64_t size_of(int64_t rid) const {
    const Copy &cp = t.copies.at(rid);
    const Res *logical = m.resource(cp.logical);
    return aligned_bytes(*logical, s.banks[cp.bank].alignment);  // a copy has its logical resource's shape
  }
};

// `_overflow`: the first (position, bank name) whose live copies exceed the bank.
bool overflow(const Fit &f, const vec<Interval> &iv, size_t *bank, int64_t *position, Mr *mr) {
  dict<std::pair<int64_t, size_t>, Wide> occ(mr);  // (position, bank rank) -> bytes
  for (const Interval &x : iv) {
    const Copy &cp = f.t.copies.at(x.rid);
    int64_t size = f.size_of(x.rid);
    for (int64_t p = x.first; p <= x.last; p++) occ[{p, f.s.rank[cp.bank]}] += size;
  }
  vec<size_t> by_rank(f.s.banks.size(), 0, mr);
  for (size_t i = 0; i < f.s.banks.size(); i++) by_rank[f.s.rank[i]] = i;
  for (auto &[k, used] : occ) {
    size_t b = by_rank[k.second];
    if (Wide(f.s.banks[b].allocatable) < used) {
      *bank = b;
      *position = k.first;
      return true;
    }
  }
  return false;
}

// `_victim`: live across the overflow, idle in the M phase it serves and its inbound phase, not a home copy; the one
// used again farthest in the future, then the larger, then the lower rid.
bool victim(const Fit &f, const vec<Interval> &iv, size_t bank, int64_t position, Evict *out, Mr *mr) {
  vec<int64_t> topo = topo_of(f.t, mr);
  dict<int64_t, int64_t> pos(mr);
  for (size_t i = 0; i < topo.size(); i++) pos[topo[i]] = static_cast<int64_t>(i);
  dict<int64_t, const TPhase *> phase(mr);
  for (const TPhase &p : f.t.phases) phase[p.id] = &p;  // `roles`: every M' phase has one
  bool found = false;
  int64_t target = 0;
  for (size_t i = static_cast<size_t>(position); i < topo.size(); i++) {
    const TPhase *p = phase.at(topo[i]);
    if (p->role == BCIR_MV_MAIN || p->role == BCIR_MV_IN) {
      target = p->anchor;
      found = true;
      break;
    }
  }
  if (!found) return false;
  std::pmr::set<int64_t> busy(mr);
  busy.insert(pos.at(target));
  for (const TPhase &p : f.t.phases)
    if (p.role == BCIR_MV_IN && p.anchor == target) busy.insert(pos.at(p.id));
  bool have = false;
  int64_t bn = 0, bsize = 0, brid = 0;
  Evict best{};
  for (const Interval &x : iv) {
    const Copy &cp = f.t.copies.at(x.rid);
    if (cp.bank != bank || cp.episode == 0 || !(x.first < position && position < x.last)) continue;
    bool idle = true;
    for (int64_t p : x.touched)
      if (busy.count(p) || p == position) idle = false;
    if (!idle) continue;
    int64_t nxt = INT64_MAX;
    for (int64_t p : x.touched)
      if (p > position) nxt = std::min(nxt, p);
    int64_t size = f.size_of(x.rid);
    // key (-nxt, -size, rid), least first
    bool better = !have || nxt > bn || (nxt == bn && (size > bsize || (size == bsize && x.rid < brid)));
    if (better) {
      have = true;
      bn = nxt;
      bsize = size;
      brid = x.rid;
      best = Evict{cp.logical, bank, target};
    }
  }
  if (have) *out = best;
  return have;
}

// The capacity half of `price`.
bool fit(const Model &m, const Spec &s, const Choice &c, size_t max_evictions, Transform &out, bcir_mv_refusal *why,
         Mr *mr) {
  vec<Evict> ev(mr);
  for (size_t round = 0; round <= max_evictions; round++) {
    Transform t(mr);
    try {
      transform(m, s, c, ev, t, mr);
    } catch (const Refused &r) {
      *why = r.r;
      return false;
    }
    vec<Interval> iv = copy_intervals(t, mr);
    Fit f{m, s, t};
    size_t bank = 0;
    int64_t position = 0;
    if (!overflow(f, iv, &bank, &position, mr)) {
      out = std::move(t);
      return true;
    }
    Evict e{};
    if (!victim(f, iv, bank, position, &e, mr)) {
      *why = bcir_mv_refusal{BCIR_MV_R_NO_VICTIM, 0, position, bank};
      return false;
    }
    if (std::find(ev.begin(), ev.end(), e) != ev.end()) {
      *why = bcir_mv_refusal{BCIR_MV_R_AGAIN, e.rid, e.phase, e.bank};
      return false;
    }
    ev.push_back(e);
  }
  *why = bcir_mv_refusal{BCIR_MV_R_EVICTIONS, static_cast<int64_t>(max_evictions), 0, 0};
  return false;
}

// --- writing a transform -----------------------------------------------------------------------------------------

bcir_mv_status write_transform(const Transform &t, bcir_mv_transform *o) {
  size_t nd = 0, nc = 0, no = 0, nr = 0;
  for (const TPhase &p : t.phases) {
    nd += p.deps.size();
    nc += p.claims.size();
    for (const TClaim &c : p.claims) no += c.rd.size() + c.wr.size();
  }
  for (const Move &mv : t.moves) nr += mv.route.size();
  o->n_phases = t.phases.size();
  o->n_deps = nd;
  o->n_claims = nc;
  o->n_operands = no;
  o->n_copies = t.copies.size();
  o->n_moves = t.moves.size();
  o->n_route = nr;
  if (o->evictions || o->cap_evictions) o->n_evictions = t.evictions.size();
  else o->n_evictions = t.evictions.size();
  bool short_ = o->n_phases > o->cap_phases || nd > o->cap_deps || nc > o->cap_claims || no > o->cap_operands ||
                o->n_copies > o->cap_copies || o->n_moves > o->cap_moves || nr > o->cap_route ||
                (o->evictions && o->n_evictions > o->cap_evictions);
  if (short_) return BCIR_MV_ERR_CAPACITY;
  if ((o->n_phases && !o->phases) || (nd && !o->deps) || (nc && !o->claims) || (no && !o->operands) ||
      (o->n_copies && !o->copies) || (o->n_moves && !o->moves) || (nr && !o->route))
    return BCIR_MV_ERR_INVALID;
  size_t d = 0, k = 0, x = 0, r = 0;
  for (size_t i = 0; i < t.phases.size(); i++) {
    const TPhase &p = t.phases[i];
    o->phases[i] = bcir_mv_tphase{p.id, p.role, p.anchor, d, p.deps.size(), k, p.claims.size()};
    for (int64_t dep : p.deps) o->deps[d++] = dep;
    for (const TClaim &c : p.claims) {
      bcir_mv_tclaim &w = o->claims[k++];
      w = bcir_mv_tclaim{c.id, c.origin, c.source, x, c.rd.size(), c.wr.size(), c.domain, c.count, c.far,
                         c.src_bank, c.dst_bank};
      for (int64_t v : c.rd) o->operands[x++] = v;
      for (int64_t v : c.wr) o->operands[x++] = v;
    }
  }
  size_t i = 0;
  for (auto &[rid, cp] : t.copies) o->copies[i++] = bcir_mv_copy{cp.rid, cp.logical, cp.bank, cp.episode};
  for (size_t j = 0; j < t.moves.size(); j++) {
    const Move &mv = t.moves[j];
    o->moves[j] = bcir_mv_move{mv.claim, mv.rid, mv.src_bank, mv.dst_bank, mv.src_copy, mv.dst_copy, r,
                               mv.route.size(), mv.kind, mv.coherence, mv.version, mv.size_bytes, mv.producer,
                               mv.bits, mv.cert, mv.after.value_or(0), mv.before.value_or(0),
                               mv.flags};
    for (size_t b : mv.route) o->route[r++] = b;
  }
  if (o->evictions)
    for (size_t j = 0; j < t.evictions.size(); j++)
      o->evictions[j] = bcir_mv_eviction{t.evictions[j].rid, t.evictions[j].bank, t.evictions[j].phase};
  return BCIR_MV_OK;
}

template <class Body> bcir_mv_status guarded(const bcir_host_allocator *allocator, Body &&body) {
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_MV_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the call's one release point
    return body(&arena);
  } catch (const Fail &f) {
    return f.status;
  } catch (const std::bad_alloc &) {
    return BCIR_MV_ERR_NOMEM;
  } catch (const std::length_error &) {
    return BCIR_MV_ERR_NOMEM;
  } catch (const std::out_of_range &) {
    return BCIR_MV_ERR_INVALID;  // a lookup the oracle would answer with a KeyError
  } catch (const Refused &) {
    return BCIR_MV_ERR_REFUSED;
  }
}

}  // namespace



namespace {

// --- the laws ----------------------------------------------------------------------------------------------------

// The finding list: law, message, the integers the message carries.
struct Findings {
  explicit Findings(Mr *mr) : all(mr) {}
  vec<bcir_mv_diagnostic> all;
  void add(int32_t law, int32_t message, std::initializer_list<int64_t> args) {
    bcir_mv_diagnostic d{law, message, {}, 0};
    for (int64_t a : args) {
      if (d.n_args == BCIR_MV_ARGS) break;
      d.args[d.n_args++] = a;
    }
    all.push_back(d);
  }
  size_t size() const { return all.size(); }
};

enum { kWhereClaim = 0, kWhereRemat = 1, kWhereMove = 2 };

struct Edge {
  int64_t rid;
  std::string_view src, dst;
  int64_t offset, size;
  std::string_view route;
  int32_t kind, coherence;
  int64_t map_gen, data_gen, after, before, claim, version;
  uint32_t flags;
  int64_t producer;
  int32_t bits;
  uint64_t cert;
};

// Module equality (`module != source`): every field, resources as a mapping, phases and claims in order.
bool same_module(const Model &a, const Model &b) {
  if (a.rest != b.rest || a.res.size() != b.res.size() || a.phases.size() != b.phases.size()) return false;
  for (const Res &r : a.res) {
    const Res *o = b.resource(r.rid);
    if (!o || !(*o == r)) return false;
  }
  for (size_t i = 0; i < a.phases.size(); i++) {
    const Phase &p = a.phases[i], &q = b.phases[i];
    if (p.id != q.id || p.rest != q.rest || p.ndeps != q.ndeps || !std::equal(p.deps, p.deps + p.ndeps, q.deps) ||
        p.n != q.n)
      return false;
    for (size_t k = 0; k < p.n; k++)
      if (!(a.claims[p.first + k] == b.claims[q.first + k])) return false;
  }
  return true;
}

// `races(module)`, in the oracle's order.
void races(const Model &m, Findings &f, Mr *mr) {
  vec<int64_t> order = topo(m, mr);
  dict<int64_t, std::pmr::set<int64_t>> before(mr);
  for (int64_t pid : order) {
    std::pmr::set<int64_t> seen(mr);
    const Phase &p = m.phases[m.pmap.at(pid)];
    for (size_t k = 0; k < p.ndeps; k++) {
      int64_t d = p.deps[k];
      seen.insert(d);
      auto it = before.find(d);
      if (it != before.end()) seen.insert(it->second.begin(), it->second.end());
    }
    before.insert_or_assign(pid, std::move(seen));
  }
  struct Access { int64_t pid, cid; bool write; };
  dict<int64_t, vec<Access>> accesses(mr);
  for (auto [pid, ci] : execution_order(m, mr)) {
    const Claim &c = m.claims[ci];
    for (size_t j = 0; j < c.nrd; j++) accesses.try_emplace(c.rd[j], vec<Access>(mr)).first->second.push_back({pid, c.id, false});
    for (size_t j = 0; j < c.nwr; j++) accesses.try_emplace(c.wr[j], vec<Access>(mr)).first->second.push_back({pid, c.id, true});
  }
  for (auto &[rid, acc] : accesses)
    for (size_t i = 0; i < acc.size(); i++)
      for (size_t k = i + 1; k < acc.size(); k++) {
        const Access &a = acc[i], &b = acc[k];
        if (a.cid == b.cid || !(a.write || b.write) || a.pid == b.pid) continue;
        if (before.at(b.pid).count(a.pid) || before.at(a.pid).count(b.pid)) continue;
        f.add(4, BCIR_MV_D_RACE, {a.cid, b.cid, rid, a.pid, b.pid});
      }
}

int32_t unsafe_code(const char *why) {
  static const char *const kWhy[] = {"a control opcode", "an atomic or ordered claim", "a device access",
                               "a device operand", "an in-place update", "a move", "a dynamic count"};
  for (int32_t i = 0; i < 7; i++)
    if (std::strcmp(why, kWhy[i]) == 0) return i + 1;
  return 0;
}

vec<std::string_view> split_route(std::string_view r, Mr *mr) {
  vec<std::string_view> out(mr);
  if (r.empty()) return out;
  size_t at = 0;
  while (true) {
    size_t k = r.find('>', at);
    if (k == std::string_view::npos) {
      out.push_back(r.substr(at));
      return out;
    }
    out.push_back(r.substr(at, k - at));
    at = k + 1;
  }
}

class Laws {
 public:
  Laws(const Model &src, const Spec &s, const Model &m, const vec<Edge> &edges, const bcir_mv_plan_record &plan,
       uint64_t digest, Findings &f, Mr *mr)
      : src_(src), s_(s), m_(m), edges_(edges), plan_(plan), digest_(digest), f_(f), mr_(mr), v_(versions_of(src, mr)),
        src_claims_(mr), mprime_(mr), mprime_order_(mr), by_claim_(mr), home_bank_(mr), logical_(mr), moves_(mr),
        moves_order_(mr), bank_of_(mr) {}

  void run() {
    for (auto [pid, ci] : execution_order(src_, mr_)) src_claims_[src_.claims[ci].id] = {pid, ci};
    for (size_t i = 0; i < edges_.size(); i++) by_claim_.try_emplace(edges_[i].claim, vec<size_t>(mr_)).first->second.push_back(i);
    for (size_t i = 0; i < plan_.n_lifetimes; i++) {
      const bcir_mv_lifetime &lt = plan_.lifetimes[i];
      home_bank_.insert_or_assign(lt.rid, std::string_view(lt.bank, lt.bank_length));
    }
    binding();
    if (!relation()) return;
    if (!banks()) return;
    phases_and_races();
    sites();
    move_edges();
    replay();
    compressed();
    windows_law();
    capacity();
    if (s_.deadline && plan_.makespan > s_.deadline) f_.add(10, BCIR_MV_D_DEADLINE, {plan_.makespan, s_.deadline});
  }

 private:
  const Claim &mclaim(int64_t cid) const { return m_.claims[mprime_.at(cid).second]; }
  const Claim &sclaim(int64_t cid) const { return src_.claims[src_claims_.at(cid).second]; }
  bool resource_domain(int64_t r, int32_t *d) const {
    const Res *x = m_.resource(r);
    if (!x) return false;
    *d = x->domain;
    return true;
  }
  const std::string_view *bank_of(int64_t rid) const {
    auto it = bank_of_.find(rid);
    return it == bank_of_.end() ? nullptr : &it->second;
  }

  // MV11 binding.
  void binding() {
    bool moved = plan_.n_moves || plan_.source_hash || plan_.spec_hash || !same_module(m_, src_);
    if (moved) {
      if (plan_.source_hash != (digest_ ? digest_ : 1)) f_.add(11, BCIR_MV_D_SOURCE_HASH, {});
      if (plan_.spec_hash != spec_digest(s_, mr_)) f_.add(11, BCIR_MV_D_SPEC_HASH, {});
    } else if (plan_.module_hash != digest_) {
      f_.add(11, BCIR_MV_D_REALIZE, {});
    }
  }

  void bind(int64_t rid, int64_t lrid, int32_t where, int64_t cid) {
    if (src_.has(rid) && rid != lrid) {
      f_.add(1, BCIR_MV_D_LOGICAL_NOT_COPY, {where, cid, rid, lrid});
      return;
    }
    auto [it, fresh] = logical_.try_emplace(rid, lrid);
    if (!fresh && it->second != lrid) f_.add(1, BCIR_MV_D_HOLDS_BOTH, {where, cid, rid, it->second, lrid});
  }

  // MV1 / MV2 / MV3: classify every claim of M' and derive the copy relation.
  bool relation() {
    for (auto [pid, ci] : execution_order(m_, mr_)) {
      int64_t cid = m_.claims[ci].id;
      if (!mprime_.count(cid)) mprime_order_.push_back(cid);
      mprime_.insert_or_assign(cid, std::make_pair(pid, ci));
    }
    size_t bound = f_.size();
    // a phase or a claim declared twice in M': the phase map and the claim map would each hide one of them
    {
      dict<int64_t, int64_t> nphase(mr_), nclaim(mr_);
      vec<int64_t> porder(mr_), corder(mr_);
      for (const Phase &p : m_.phases) {
        if (!nphase.count(p.id)) porder.push_back(p.id);
        nphase[p.id]++;
        for (size_t k = 0; k < p.n; k++) {
          int64_t cid = m_.claims[p.first + k].id;
          if (!nclaim.count(cid)) corder.push_back(cid);
          nclaim[cid]++;
        }
      }
      for (int64_t pid : porder)
        if (nphase[pid] > 1) f_.add(2, BCIR_MV_D_PHASE_TWICE, {pid, nphase[pid]});
      for (int64_t cid : corder)
        if (nclaim[cid] > 1) f_.add(3, BCIR_MV_D_CLAIM_TWICE, {cid, nclaim[cid]});
    }
    for (int64_t cid : mprime_order_) {
      const Claim &c = mclaim(cid);
      for (size_t j = 0; j < c.nrd + c.nwr; j++) {
        int64_t r = j < c.nrd ? c.rd[j] : c.wr[j - c.nrd];
        if (!m_.has(r)) f_.add(1, BCIR_MV_D_UNDECLARED_OPERAND, {cid, r});
      }
    }
    for (const Edge &e : edges_) {
      if (!src_.has(e.rid)) f_.add(11, BCIR_MV_D_EDGE_UNKNOWN, {e.rid});
      else if (src_.isolated(e.rid)) f_.add(3, BCIR_MV_D_EDGE_ISOLATED, {e.rid});
    }
    if (f_.size() > bound) return false;
    for (auto [pid, ci] : execution_order(src_, mr_)) {
      (void)pid;
      int64_t cid = src_.claims[ci].id;
      if (!mprime_.count(cid)) f_.add(2, BCIR_MV_D_MISSING, {cid});
    }
    for (int64_t cid : mprime_order_) {
      auto [pid, ci] = mprime_.at(cid);
      const Claim &c = m_.claims[ci];
      auto sc = src_claims_.find(cid);
      if (sc != src_claims_.end()) {
        auto [spid, si] = sc->second;
        const Claim &o = src_.claims[si];
        if (pid != spid || !remapped(o, c, c.id)) {
          f_.add(2, BCIR_MV_D_NOT_REMAPPED, {cid});
          continue;
        }
        for (size_t j = 0; j < o.nrd + o.nwr; j++) {
          int64_t a = j < o.nrd ? o.rd[j] : o.wr[j - o.nrd];
          int64_t b = j < c.nrd ? c.rd[j] : c.wr[j - c.nrd];
          if (src_.isolated(a)) {
            if (a != b) f_.add(2, BCIR_MV_D_MOVED_ISOLATED, {cid, a});
          } else {
            bind(b, a, kWhereClaim, cid);
          }
        }
        continue;
      }
      auto rows = by_claim_.find(cid);
      if (rows == by_claim_.end() || rows->second.size() != 1) {
        f_.add(11, BCIR_MV_D_NOT_EDGE, {cid});
        continue;
      }
      const Edge &mv = edges_[rows->second[0]];
      moves_[cid] = &mv;
      moves_order_.push_back(cid);
      if (mv.kind == BCIR_MV_REMATERIALIZED) {
        auto p = src_claims_.find(mv.producer);
        if (p == src_claims_.end()) {
          f_.add(7, BCIR_MV_D_UNKNOWN_PRODUCER, {cid, mv.producer});
          continue;
        }
        const Claim &o = src_.claims[p->second.second];
        if (!remapped(o, c, cid) || o.nwr != 1 || c.nwr != 1) {
          f_.add(7, BCIR_MV_D_NOT_CLONE, {cid, mv.producer});
          continue;
        }
        for (size_t j = 0; j < o.nrd; j++) bind(c.rd[j], o.rd[j], kWhereRemat, cid);
        bind(c.wr[0], mv.rid, kWhereRemat, cid);
      } else {
        if (c.op.substr(0, kMovePrefix.size()) != kMovePrefix || c.opcode != kAdd || c.nrd != 1 || c.nwr != 1) {
          f_.add(3, BCIR_MV_D_NOT_MOVE, {cid});
          continue;
        }
        bind(c.rd[0], mv.rid, kWhereMove, cid);
        bind(c.wr[0], mv.rid, kWhereMove, cid);
      }
    }
    for (const Res &res : m_.res) {
      if (const Res *o = src_.resource(res.rid)) {
        if (!(res == *o)) f_.add(1, BCIR_MV_D_CHANGED, {res.rid});
        continue;
      }
      auto l = logical_.find(res.rid);
      const Res *o = l == logical_.end() ? nullptr : src_.resource(l->second);
      if (!o) {
        f_.add(1, BCIR_MV_D_NOT_COPY, {res.rid});
        continue;
      }
      if (res.domain == BCIR_MV_MMIO) {
        f_.add(1, BCIR_MV_D_COPY_ISOLATED, {res.rid, l->second});
        continue;
      }
      if (res.shape != o->shape || res.elem != o->elem || res.align != o->align)
        f_.add(1, BCIR_MV_D_SHAPE, {res.rid, l->second});
    }
    return true;
  }

  // `replace(o, id=, rd=c.rd, wr=c.wr)` (its domain re-declared when c's differs) equals c, operand counts kept.
  bool remapped(const Claim &o, const Claim &c, int64_t id) const {
    if (c.id != id || !o.same_fields(c) || c.nrd != o.nrd || c.nwr != o.nwr) return false;
    if (c.domain == o.domain) return true;
    int32_t d = declared_domain(o.domain, c.rd, c.nrd, c.wr, c.nwr,
                                [this](int64_t r, int32_t *x) { return resource_domain(r, x); }, c.domain);
    return d == c.domain;
  }

  // The banks: every placed resource's, and every touched one placed in a declared bank of its domain.
  bool banks() {
    for (const Res &res : m_.res) {
      if (src_.has(res.rid) && !src_.isolated(res.rid)) {
        try {
          bank_of_.insert_or_assign(res.rid, s_.banks[s_.home_of(src_, res.rid)].name);
        } catch (const Refused &r) {
          f_.add(1, BCIR_MV_D_NO_HOME, {res.rid, r.r.b});
        }
      }
      auto hb = home_bank_.find(res.rid);
      if (hb != home_bank_.end()) {
        auto b = bank_of_.find(res.rid);
        if (b != bank_of_.end() && b->second != hb->second) f_.add(1, BCIR_MV_D_NOT_HOME, {res.rid});
        bank_of_.insert_or_assign(res.rid, hb->second);
      }
    }
    std::pmr::set<int64_t> touched(mr_);
    for (int64_t cid : mprime_order_) {
      const Claim &c = mclaim(cid);
      touched.insert(c.rd, c.rd + c.nrd);
      touched.insert(c.wr, c.wr + c.nwr);
    }
    for (int64_t rid : touched) {
      const std::string_view *b = bank_of(rid);
      if (!b) {
        if (m_.isolated(rid)) continue;
        f_.add(9, BCIR_MV_D_NO_LIFETIME, {rid});
        continue;
      }
      long bank = s_.find_bank(*b);
      if (bank < 0) {
        f_.add(1, BCIR_MV_D_UNDECLARED_BANK, {rid});
        continue;
      }
      if (s_.banks[static_cast<size_t>(bank)].domain != m_.resource(rid)->domain)
        f_.add(1, BCIR_MV_D_BANK_DOMAIN, {rid});
    }
    return f_.size() == 0;
  }

  // MV2: M's phases survive with their dependences; MV4: no two accesses of one resource race.
  void phases_and_races() {
    for (const Phase &ph : src_.phases) {
      auto q = m_.pmap.find(ph.id);
      bool ok = q != m_.pmap.end();
      if (ok) {
        const Phase &mq = m_.phases[q->second];
        for (size_t k = 0; k < ph.ndeps && ok; k++)
          ok = std::find(mq.deps, mq.deps + mq.ndeps, ph.deps[k]) != mq.deps + mq.ndeps;
      }
      if (!ok) f_.add(2, BCIR_MV_D_PHASE, {ph.id});
    }
    races(m_, f_, mr_);
  }

  // MV2: one site per original claim, D-R2 clean.
  void sites() {
    for (int64_t cid : mprime_order_) {
      if (!src_claims_.count(cid)) continue;
      const Claim &c = mclaim(cid);
      std::pmr::set<std::string_view> banks(mr_);
      for (size_t j = 0; j < c.nrd + c.nwr; j++) {
        int64_t r = j < c.nrd ? c.rd[j] : c.wr[j - c.nrd];
        if (!m_.isolated(r)) banks.insert(bank_of_.at(r));
      }
      if (banks.size() > 1) f_.add(2, BCIR_MV_D_TWO_SITES, {cid});
      const vec<size_t> *allowed = s_.sites_for(cid);
      if (allowed && !banks.empty()) {
        bool inside = true;
        for (std::string_view b : banks) {
          bool hit = false;
          for (size_t a : *allowed) hit |= s_.banks[a].name == b;
          inside &= hit;
        }
        if (!inside) f_.add(2, BCIR_MV_D_OUTSIDE_SITES, {cid});
      }
    }
    // `check_bank_moves`: every phase, every claim, as declared
    for (const Phase &ph : m_.phases)
      for (size_t k = 0; k < ph.n; k++) {
        const Claim &c = m_.claims[ph.first + k];
        std::pmr::set<int32_t> tiers(mr_);
        for (size_t j = 0; j < c.nrd + c.nwr; j++) {
          const Res *r = m_.resource(j < c.nrd ? c.rd[j] : c.wr[j - c.nrd]);
          if (r && r->domain != BCIR_MV_MMIO) tiers.insert(r->domain);
        }
        if (tiers.size() <= 1) continue;
        if (c.op.substr(0, kMovePrefix.size()) != kMovePrefix) f_.add(2, BCIR_MV_D_CROSS_TIER, {c.id});
        else if (c.nrd != 1 || c.nwr != 1) f_.add(2, BCIR_MV_D_MOVE_ARITY, {c.id});
      }
  }

  long link_by_name(std::string_view a, std::string_view b) const {
    long x = s_.find_bank(a), y = s_.find_bank(b);
    if (x < 0 || y < 0) return -1;
    return s_.link(static_cast<size_t>(x), static_cast<size_t>(y)) ? 1 : -1;
  }

  // MV3 / MV11: every move is one declared hop, faithfully described.
  void move_edges() {
    for (int64_t cid : moves_order_) {
      const Edge &mv = *moves_.at(cid);
      const Claim &c = mclaim(cid);
      if (mv.kind == BCIR_MV_REMATERIALIZED) {
        const std::string_view *w = bank_of(c.wr[0]);
        if (!w || *w != mv.dst || mv.src != mv.dst) f_.add(11, BCIR_MV_D_REMAT_BANK, {cid});
        bool outside = false;
        for (size_t j = 0; j < c.nrd; j++) {
          const std::string_view *r = bank_of(c.rd[j]);
          outside |= !r || *r != mv.dst;
        }
        if (outside) f_.add(7, BCIR_MV_D_REMAT_READS, {cid});
        continue;
      }
      const std::string_view *a = bank_of(c.rd[0]), *b = bank_of(c.wr[0]);
      if (!a || !b) {
        f_.add(3, BCIR_MV_D_UNPLACED, {cid});
        continue;
      }
      if (*a != mv.src || *b != mv.dst) f_.add(11, BCIR_MV_D_EDGE_BANKS, {cid});
      if (link_by_name(*a, *b) < 0) f_.add(3, BCIR_MV_D_NO_LINK, {cid});
      size_t ai = static_cast<size_t>(s_.find_bank(*a)), bi = static_cast<size_t>(s_.find_bank(*b));
      bool far = s_.banks[ai].domain != s_.banks[bi].domain;
      Text want(mr_);
      want += kMovePrefix;
      want += far ? "far:" : "near:";
      want += *a;
      want += "->";
      want += *b;
      if (c.op != std::string_view(want)) f_.add(3, BCIR_MV_D_SPELLED, {cid});
      vec<std::string_view> route = split_route(mv.route, mr_);
      bool through = false, declared = true;
      for (size_t k = 0; k + 1 < route.size(); k++) {
        through |= route[k] == *a && route[k + 1] == *b;
        declared &= link_by_name(route[k], route[k + 1]) > 0;
      }
      if (!through || !declared) f_.add(11, BCIR_MV_D_ROUTE, {cid});
      const Res &res = *src_.resource(mv.rid);
      int64_t whole = 0;
      bool fits = !__builtin_mul_overflow(res.count, res.elem, &whole);
      if (!fits || mv.size != whole || mv.offset != 0) f_.add(11, BCIR_MV_D_WHOLE, {cid, mv.rid});
      if (mv.map_gen != res.map_gen || mv.data_gen != res.data_gen) f_.add(11, BCIR_MV_D_GENERATIONS, {cid, mv.rid});
      int32_t want_kind;
      if (mv.bits) want_kind = BCIR_MV_COMPRESSED;
      else if (mv.kind == BCIR_MV_EVICTED) want_kind = BCIR_MV_EVICTED;
      else if (route.size() >= 2) {
        if (route.size() > 2) want_kind = BCIR_MV_STAGED;
        else {
          auto host = [this](std::string_view n) {
            long i = s_.find_bank(n);
            return i >= 0 && s_.banks[static_cast<size_t>(i)].domain == BCIR_MV_RAM;
          };
          want_kind = host(route.front()) || host(route.back()) ? BCIR_MV_DIRECT : BCIR_MV_PEER;
        }
      } else {
        want_kind = BCIR_MV_DIRECT;
      }
      if (mv.kind != want_kind) f_.add(11, BCIR_MV_D_KIND, {cid, want_kind, mv.kind});
      if (mv.kind == BCIR_MV_EVICTED && mv.coherence != BCIR_MV_WRITEBACK) f_.add(5, BCIR_MV_D_EVICTION, {cid});
    }
  }

  // The execution order of M' and the positions that write and read each resource (`_accesses`).
  void accesses() {
    for (auto [pid, ci] : execution_order(m_, mr_)) {
      (void)pid;
      index_.try_emplace(m_.claims[ci].id, order_.size());
      index_[m_.claims[ci].id] = order_.size();
      order_.push_back(ci);
    }
    for (size_t i = 0; i < order_.size(); i++) {
      const Claim &c = m_.claims[order_[i]];
      for (size_t j = 0; j < c.nrd; j++) reads_.try_emplace(c.rd[j], vec<size_t>(mr_)).first->second.push_back(i);
      for (size_t j = 0; j < c.nwr; j++) writes_.try_emplace(c.wr[j], vec<size_t>(mr_)).first->second.push_back(i);
    }
  }

  Opt held(int64_t rid) const {
    auto it = held_.find(rid);
    return it == held_.end() ? Opt() : it->second;
  }

  // MV4 / MV5 / MV7 / MV8: replay the versions through M'.
  void replay() {
    for (const Res &r : src_.res) held_[r.rid] = 0;
    accesses();
    for (size_t i = 0; i < order_.size(); i++) {
      const Claim &c = m_.claims[order_[i]];
      auto sc = src_claims_.find(c.id);
      if (sc != src_claims_.end()) {
        const Claim &o = src_.claims[sc->second.second];
        for (size_t j = 0; j < o.nrd && j < c.nrd; j++) {
          int64_t a = o.rd[j], b = c.rd[j];
          if (src_.isolated(a)) continue;
          int64_t want = v_.reads.at({o.id, a});
          if (held(b) != want) f_.add(4, BCIR_MV_D_READ_VERSION, {o.id, arg(held(b)), a, want});
          if (approx_.count(b)) readers_of_.try_emplace(b, vec<const Claim *>(mr_)).first->second.push_back(&o);
        }
        // every write judged against what the copies held before the claim ran, then landed: a claim that names
        // one resource twice writes it once
        vec<std::pair<int64_t, int64_t>> landed(mr_);
        for (size_t j = 0; j < o.nwr && j < c.nwr; j++) {
          int64_t a = o.wr[j], b = c.wr[j];
          if (src_.isolated(a)) continue;
          if (!o.reads(a) && !whole_write(o, *src_.resource(a))) {
            int64_t want = v_.reads.at({o.id, a});
            if (held(b) != want) f_.add(4, BCIR_MV_D_PARTIAL_VERSION, {o.id, arg(held(b)), a, want});
          }
          if (s_.class_of(a) == BCIR_MV_IMMUTABLE) f_.add(6, BCIR_MV_D_IMMUTABLE, {o.id, a});
          landed.push_back({a, b});
        }
        for (auto [a, b] : landed) {
          held_[b] = v_.writes.at({o.id, a});
          approx_.erase(b);
        }
        continue;
      }
      const Edge &mv = *moves_.at(c.id);
      if (mv.kind == BCIR_MV_REMATERIALIZED) {
        const Claim &p = sclaim(mv.producer);
        const char *why = replay_unsafe(src_, p);
        if (*why) f_.add(7, BCIR_MV_D_UNSAFE_REPLAY, {c.id, p.id, unsafe_code(why)});
        auto w = v_.writes.find({p.id, mv.rid});
        auto pr = v_.producer.find({mv.rid, mv.version});
        if (w == v_.writes.end() || pr == v_.producer.end() || pr->second != p.id || w->second != mv.version)
          f_.add(7, BCIR_MV_D_NOT_PRODUCED, {c.id, p.id, mv.version, mv.rid});
        const vec<Key> &inputs = v_.inputs.at(p.id);
        for (size_t j = 0; j < inputs.size() && j < c.nrd; j++) {
          int64_t b = c.rd[j];
          if (held(b) != inputs[j].second || approx_.count(b))
            f_.add(7, BCIR_MV_D_REPLAY_VERSION, {c.id, arg(held(b)), inputs[j].first, inputs[j].second});
        }
        // the certificate names the version the producer wrote: none to re-derive when it wrote no version of it
        if (w != v_.writes.end() && mv.cert != replay_certificate(src_, v_, p, mv.rid, mv.dst, mr_))
          f_.add(7, BCIR_MV_D_REPLAY_CERT, {c.id});
        held_[c.wr[0]] = mv.version;
        approx_.erase(c.wr[0]);
        continue;
      }
      int64_t src = c.rd[0], dst = c.wr[0];
      if (!held(src)) f_.add(4, BCIR_MV_D_EMPTY_COPY, {c.id, src});
      if (approx_.count(src)) f_.add(8, BCIR_MV_D_APPROX_ONWARD, {c.id});
      if (held(src) != mv.version) f_.add(11, BCIR_MV_D_EDGE_VERSION, {c.id, mv.version, arg(held(src))});
      held_[dst] = held(src);
      if (mv.bits) {
        if (s_.codec_of(mv.rid) != mv.bits) f_.add(8, BCIR_MV_D_CODEC, {c.id, mv.rid});
        approx_.insert(dst);
        readers_of_.try_emplace(dst, vec<const Claim *>(mr_));
      } else {
        approx_.erase(dst);
      }
      if (mv.coherence == BCIR_MV_WRITEBACK && dst != mv.rid) f_.add(5, BCIR_MV_D_WRITEBACK_HOME, {c.id, mv.rid});
    }
    std::pmr::set<int64_t> rids(mr_);
    for (const Res &r : src_.res)
      if (r.domain != BCIR_MV_MMIO) rids.insert(r.rid);
    for (int64_t rid : rids) {
      int64_t final_ = v_.final_of(rid);
      if (s_.class_of(rid) == BCIR_MV_MUTABLE && final_ && held(rid) != final_)
        f_.add(5, BCIR_MV_D_FINAL, {rid, arg(held(rid)), final_});
    }
  }

  void compressed() {
    for (int64_t cid : moves_order_) {
      const Edge &mv = *moves_.at(cid);
      if (!mv.bits) continue;
      int64_t dst = mclaim(cid).wr[0];
      auto rows_it = readers_of_.find(dst);
      vec<const Claim *> rows = rows_it == readers_of_.end() ? vec<const Claim *>(mr_) : rows_it->second;
      vec<int64_t> onward(mr_);
      auto rd = reads_.find(dst);
      if (rd != reads_.end())
        for (size_t j : rd->second) {
          int64_t id = m_.claims[order_[j]].id;
          if (j > index_.at(cid) && !src_claims_.count(id)) onward.push_back(id);
        }
      if (!onward.empty()) {
        bcir_mv_diagnostic d{8, BCIR_MV_D_ONWARD, {}, 0};
        d.args[d.n_args++] = dst;
        for (size_t k = 0; k < onward.size() && k < 4; k++) d.args[d.n_args++] = onward[k];
        f_.all.push_back(d);
      }
      for (const Claim *o : rows)
        if (!codec_admits(*o, mv.bits)) f_.add(8, BCIR_MV_D_TOLERANCE, {o->id, mv.rid, mv.bits});
      if (mv.cert != accuracy_certificate(mv.rid, mv.bits, rows, mr_)) f_.add(8, BCIR_MV_D_ACCURACY_CERT, {cid});
    }
  }

  // MV11: the windows are the writer of the source and the first reader of the destination.
  void windows_law() {
    for (int64_t cid : moves_order_) {
      const Edge &mv = *moves_.at(cid);
      const Claim &c = mclaim(cid);
      bool remat = mv.kind == BCIR_MV_REMATERIALIZED;
      size_t at = index_.at(cid);
      Opt after, before;
      if (!remat) {
        auto w = writes_.find(c.rd[0]);
        if (w != writes_.end())
          for (size_t i : w->second)
            if (i < at) after = m_.claims[order_[i]].id;
      }
      auto r = reads_.find(c.wr[0]);
      if (r != reads_.end())
        for (size_t i : r->second)
          if (i > at) {
            before = m_.claims[order_[i]].id;
            break;
          }
      Opt got_after = mv.flags & BCIR_MV_HAS_AFTER ? Opt(mv.after) : Opt();
      Opt got_before = mv.flags & BCIR_MV_HAS_BEFORE ? Opt(mv.before) : Opt();
      if (got_after != after || got_before != before)
        f_.add(11, BCIR_MV_D_WINDOW, {cid, arg(got_after), arg(got_before), arg(after), arg(before)});
    }
  }

  int64_t claim_dst(int64_t cid) const {
    for (const Phase &ph : m_.phases)
      for (size_t k = 0; k < ph.n; k++)
        if (m_.claims[ph.first + k].id == cid) return m_.claims[ph.first + k].wr[0];
    fail(BCIR_MV_ERR_INVALID);
  }

  // MV9: every bank holds its copies, and every reload was forced.
  void capacity() {
    for (size_t i = 0; i < plan_.n_lifetimes; i++) {
      const bcir_mv_lifetime &lt = plan_.lifetimes[i];
      long b = s_.find_bank(std::string_view(lt.bank, lt.bank_length));
      if (b < 0) {
        f_.add(9, BCIR_MV_D_LIFETIME_BANK, {lt.rid});
        continue;
      }
      Wide end(lt.offset);
      end += lt.size_bytes;
      if (Wide(s_.banks[static_cast<size_t>(b)].allocatable) < end)
        f_.add(9, BCIR_MV_D_PAST_BANK, {lt.rid});
    }
    vec<int64_t> topo_m = topo(m_, mr_);
    dict<int64_t, int64_t> pos(mr_);
    for (size_t i = 0; i < topo_m.size(); i++) pos[topo_m[i]] = static_cast<int64_t>(i);
    struct Live { int64_t first, last; };
    dict<int64_t, Live> live(mr_);
    vec<int64_t> live_order(mr_);
    for (const Phase &ph : m_.phases)
      for (size_t k = 0; k < ph.n; k++) {
        const Claim &c = m_.claims[ph.first + k];
        for (size_t j = 0; j < c.nrd + c.nwr; j++) {
          int64_t rid = j < c.nrd ? c.rd[j] : c.wr[j - c.nrd];
          const std::string_view *b = bank_of(rid);
          if (!b || s_.find_bank(*b) < 0) continue;
          int64_t p = pos.at(ph.id);
          auto it = live.find(rid);
          if (it == live.end()) {
            live[rid] = Live{p, p};
            live_order.push_back(rid);
          } else {
            it->second.first = std::min(it->second.first, p);
            it->second.last = std::max(it->second.last, p);
          }
        }
      }
    dict<int64_t, int64_t> size(mr_);
    dict<std::pair<std::string_view, int64_t>, Wide> occupancy(mr_);
    for (int64_t rid : live_order) {
      size_t b = static_cast<size_t>(s_.find_bank(*bank_of(rid)));
      size[rid] = aligned_bytes(*m_.resource(rid), s_.banks[b].alignment);
    }
    for (int64_t rid : live_order)
      for (int64_t p = live[rid].first; p <= live[rid].last; p++) occupancy[{*bank_of(rid), p}] += size[rid];
    // what each episode was filled with: the version and the codec (a lossy copy is not the exact one, so an exact
    // reload after it is forced)
    dict<int64_t, std::pair<int64_t, int32_t>> filled(mr_);
    for (int64_t cid : moves_order_) {
      const Edge &mv = *moves_.at(cid);
      if (mv.kind != BCIR_MV_REMATERIALIZED) filled.insert_or_assign(claim_dst(cid), std::make_pair(mv.version, mv.bits));
    }
    vec<std::pair<int64_t, std::string_view>> keys(mr_);
    dict<std::pair<int64_t, std::string_view>, vec<int64_t>> episodes(mr_);
    for (int64_t rid : live_order) {
      if (src_.has(rid) || !filled.count(rid)) continue;
      int64_t lrid = 0;
      for (int64_t cid : moves_order_)
        if (claim_dst(cid) == rid) {
          lrid = moves_.at(cid)->rid;
          break;
        }
      std::pair<int64_t, std::string_view> k{lrid, *bank_of(rid)};
      if (!episodes.count(k)) keys.push_back(k);
      episodes.try_emplace(k, vec<int64_t>(mr_)).first->second.push_back(rid);
    }
    for (auto &k : keys) {
      vec<int64_t> &rids = episodes.at(k);
      std::stable_sort(rids.begin(), rids.end(), [&](int64_t a, int64_t b) {
        const Live &x = live.at(a), &y = live.at(b);
        return x.first != y.first ? x.first < y.first : x.last < y.last;
      });
      int64_t cap = s_.banks[static_cast<size_t>(s_.find_bank(k.second))].allocatable;
      for (size_t i = 0; i + 1 < rids.size(); i++) {
        int64_t a = rids[i], b = rids[i + 1];
        if (filled.at(a) != filled.at(b)) continue;
        bool forced = false;
        for (int64_t p = live.at(a).last + 1; p < live.at(b).first && !forced; p++) {
          auto o = occupancy.find({k.second, p});
          Wide used = o == occupancy.end() ? Wide() : o->second;
          used += size.at(a);
          forced = Wide(cap) < used;
        }
        if (!forced) f_.add(9, BCIR_MV_D_THRASH, {k.first, filled.at(b).first});
      }
    }
  }

  const Model &src_;
  const Spec &s_;
  const Model &m_;
  const vec<Edge> &edges_;
  const bcir_mv_plan_record &plan_;
  uint64_t digest_;
  Findings &f_;
  Mr *mr_;
  Versions v_;
  dict<int64_t, std::pair<int64_t, size_t>> src_claims_;
  dict<int64_t, std::pair<int64_t, size_t>> mprime_;
  vec<int64_t> mprime_order_;
  dict<int64_t, vec<size_t>> by_claim_;
  dict<int64_t, std::string_view> home_bank_;
  dict<int64_t, int64_t> logical_;
  dict<int64_t, const Edge *> moves_;
  vec<int64_t> moves_order_;
  dict<int64_t, std::string_view> bank_of_;
  vec<size_t> order_{mr_};
  dict<int64_t, size_t> index_{mr_};
  dict<int64_t, vec<size_t>> reads_{mr_}, writes_{mr_};
  dict<int64_t, Opt> held_{mr_};
  std::pmr::set<int64_t> approx_{mr_};
  dict<int64_t, vec<const Claim *>> readers_of_{mr_};
};

// --- the planner -------------------------------------------------------------------------------------------------

struct Priced {
  bool feasible = false;
  int64_t makespan = 0, serial = 0;
  vec<size_t> sites;  // one a claim, ascending claim id
  vec<int64_t> remat, compress;
  explicit Priced(Mr *mr) : sites(mr), remat(mr), compress(mr) {}
};

class Planner {
 public:
  Planner(const Model &m, const Spec &s, const bcir_mv_pricing &pricing, Mr *mr)
      : m_(m), s_(s), p_(pricing), mr_(mr), choices_(mr), ids_(mr), allowed_(mr), remat_ok_(mr), compress_ok_(mr) {}

  int run(int32_t method, uint64_t budget, bcir_mv_plan_result *out) {
    if (method < BCIR_MV_AUTO || method > BCIR_MV_GREEDY || budget < 1) refuse(BCIR_MV_R_NONE);
    auto ch = site_choices(m_, s_, mr_);
    for (auto &[cid, banks] : ch) {
      ids_.push_back(cid);
      allowed_.insert_or_assign(cid, banks);
    }
    std::sort(ids_.begin(), ids_.end());
    for (int64_t r : s_.remat)
      if (m_.has(r) && s_.class_of(r) == BCIR_MV_RECOMPUTABLE) remat_ok_.push_back(r);
    for (auto &[r, bits] : s_.codecs)
      if (m_.has(r)) compress_ok_.push_back(r);
    bool saturated = false;
    uint64_t space = 1;
    for (int64_t cid : ids_)
      if (__builtin_mul_overflow(space, allowed_.at(cid).size(), &space)) saturated = true;
    size_t bits = remat_ok_.size() + compress_ok_.size();
    for (size_t k = 0; k < bits; k++)
      if (__builtin_mul_overflow(space, uint64_t{2}, &space)) saturated = true;
    if (saturated) space = UINT64_MAX;

    Priced home(mr_), sequential(mr_), greedy(mr_);
    dict<int64_t, size_t> base = default_sites(m_, s_, mr_);
    price(base, empty_, empty_, home);
    dict<int64_t, size_t> seq = sequential_sites(base);
    price(seq, empty_, empty_, sequential);
    dict<int64_t, size_t> gr = greedy_sites(base);
    price(gr, empty_, empty_, greedy);
    uint64_t evaluated = 3;
    bool over = saturated || space > budget;
    if (method == BCIR_MV_EXACT && over) refuse(BCIR_MV_R_NONE);
    Priced best(mr_);
    int32_t how = BCIR_MV_GREEDY;
    bool optimum = false;
    bool none = false;  // a claim with no site: the product of the choices is empty
    for (int64_t cid : ids_) none |= allowed_.at(cid).empty();
    if (method != BCIR_MV_GREEDY && !over) {
      how = BCIR_MV_EXACT;
      optimum = true;
      vec<size_t> odo(ids_.size(), 0, mr_);
      auto subsets_r = subsets(remat_ok_), subsets_c = subsets(compress_ok_);
      while (!none) {
        dict<int64_t, size_t> sites(mr_);
        for (size_t i = 0; i < ids_.size(); i++) sites[ids_[i]] = allowed_.at(ids_[i])[odo[i]];
        for (const auto &rm : subsets_r)
          for (const auto &cp : subsets_c) {
            Priced p(mr_);
            price(sites, rm, cp, p);
            evaluated++;
            if (p.feasible && (!best.feasible || key_less(p, best))) best = std::move(p);
          }
        size_t k = ids_.size();
        while (k > 0) {
          k--;
          if (++odo[k] < allowed_.at(ids_[k]).size()) break;
          odo[k] = 0;
          if (k == 0) {
            k = SIZE_MAX;
            break;
          }
        }
        if (ids_.empty() || k == SIZE_MAX) break;
      }
    } else {
      const Priced *start = nullptr;
      for (const Priced *p : {&home, &sequential, &greedy})
        if (p->feasible && (!start || key_less(*p, *start))) start = p;
      if (start) {
        best = *start;
        dict<int64_t, size_t> sites(mr_);
        for (size_t i = 0; i < ids_.size(); i++) sites[ids_[i]] = best.sites[i];
        vec<int64_t> rm(best.remat, mr_), cp(best.compress, mr_);
        bool improved = true;
        while (improved && evaluated < budget) {
          improved = false;
          struct Trial { int what; int64_t key; size_t bank; };
          vec<Trial> trials(mr_);
          for (int64_t cid : ids_)
            for (size_t b : allowed_.at(cid)) trials.push_back({0, cid, b});
          for (int64_t r : remat_ok_) trials.push_back({1, r, 0});
          for (int64_t r : compress_ok_) trials.push_back({2, r, 0});
          for (const Trial &t : trials) {
            if (evaluated >= budget) break;
            dict<int64_t, size_t> ts(sites, mr_);
            vec<int64_t> tr(rm, mr_), tc(cp, mr_);
            if (t.what == 0) {
              if (sites.at(t.key) == t.bank) continue;
              ts[t.key] = t.bank;
            } else {
              toggle(t.what == 1 ? tr : tc, t.key);
            }
            Priced p(mr_);
            price(ts, tr, tc, p);
            evaluated++;
            if (p.feasible && key_less(p, best)) {
              best = std::move(p);
              sites = std::move(ts);
              rm = std::move(tr);
              cp = std::move(tc);
              improved = true;
            }
          }
        }
      }
    }
    return write_result(out, best, home, sequential, greedy, how, optimum, evaluated, space);
  }

 private:
  static void toggle(vec<int64_t> &set, int64_t key) {
    auto it = std::find(set.begin(), set.end(), key);
    if (it != set.end()) set.erase(it);
    else set.insert(std::upper_bound(set.begin(), set.end(), key), key);
  }
  vec<vec<int64_t>> subsets(const vec<int64_t> &items) {
    vec<vec<int64_t>> out(mr_);
    size_t n = items.size();
    for (size_t k = 0; k <= n; k++) {
      vec<size_t> idx(k, 0, mr_);
      for (size_t i = 0; i < k; i++) idx[i] = i;
      while (true) {
        vec<int64_t> s(mr_);
        for (size_t i : idx) s.push_back(items[i]);
        out.push_back(std::move(s));
        size_t i = k;
        while (i > 0 && idx[i - 1] == n - k + i - 1) i--;
        if (i == 0) break;
        idx[i - 1]++;
        for (size_t j = i; j < k; j++) idx[j] = idx[j - 1] + 1;
      }
    }
    return out;
  }
  // `PricedMovement.key`: makespan, serial, the sites by claim id (bank names), the remats, the codecs.
  bool key_less(const Priced &a, const Priced &b) const {
    if (a.makespan != b.makespan) return a.makespan < b.makespan;
    if (a.serial != b.serial) return a.serial < b.serial;
    for (size_t i = 0; i < a.sites.size(); i++)
      if (a.sites[i] != b.sites[i]) return s_.banks[a.sites[i]].name < s_.banks[b.sites[i]].name;
    if (a.remat != b.remat) return std::lexicographical_compare(a.remat.begin(), a.remat.end(), b.remat.begin(), b.remat.end());
    return std::lexicographical_compare(a.compress.begin(), a.compress.end(), b.compress.begin(), b.compress.end());
  }

  int64_t standalone(int64_t cid, size_t bank, int64_t phase) {
    int64_t v = 0;
    if (!p_.standalone || p_.standalone(p_.context, cid, bank, phase, &v) != 1) fail(BCIR_MV_ERR_PRICING);
    return v;
  }
  int64_t transfer(int64_t rid, int64_t phase) {
    int64_t v = 0;
    if (!p_.transfer || p_.transfer(p_.context, rid, phase, &v) != 1) fail(BCIR_MV_ERR_PRICING);
    return v;
  }

  // `sequential_sites`: each claim where it computes cheapest, movement priced afterwards.
  dict<int64_t, size_t> sequential_sites(const dict<int64_t, size_t> &base) {
    dict<int64_t, size_t> out(mr_);
    for (auto [pid, ci] : execution_order(m_, mr_)) {
      const Claim &c = m_.claims[ci];
      if (allowed_.at(c.id).empty()) refuse(BCIR_MV_R_SITE, c.id);  // the oracle's min() of no site
      bool have = false;
      int64_t bc = 0;
      size_t best = 0;
      for (size_t b : allowed_.at(c.id)) {
        int64_t cost = standalone(c.id, b, pid);
        bool off = b != base.at(c.id), boff = best != base.at(c.id);
        if (!have || cost < bc || (cost == bc && (off < boff || (off == boff && s_.banks[b].name < s_.banks[best].name)))) {
          have = true;
          bc = cost;
          best = b;
        }
      }
      out[c.id] = best;
    }
    return out;
  }

  // `greedy_sites`: the pre-G8 transfer-aware forward pass.
  dict<int64_t, size_t> greedy_sites(const dict<int64_t, size_t> &base) {
    dict<int64_t, std::pmr::set<size_t>> fresh(mr_);
    for (const Res &r : m_.res)
      if (r.domain != BCIR_MV_MMIO) fresh[r.rid] = std::pmr::set<size_t>({s_.home_of(m_, r.rid)}, mr_);
    dict<int64_t, size_t> out(mr_);
    for (auto [pid, ci] : execution_order(m_, mr_)) {
      const Claim &c = m_.claims[ci];
      vec<int64_t> need(mr_);
      for (size_t j = 0; j < c.nrd; j++)
        if (fresh.count(c.rd[j])) need.push_back(c.rd[j]);
      for (size_t j = 0; j < c.nwr; j++) {
        int64_t r = c.wr[j];
        if (fresh.count(r) && (c.reads(r) || !whole_write(c, *m_.resource(r)))) need.push_back(r);
      }
      vec<int64_t> distinct(mr_);
      for (int64_t r : need)
        if (std::find(distinct.begin(), distinct.end(), r) == distinct.end()) distinct.push_back(r);
      if (allowed_.at(c.id).empty()) refuse(BCIR_MV_R_SITE, c.id);
      bool have = false;
      Wide bc;
      size_t best = 0;
      for (size_t b : allowed_.at(c.id)) {
        Wide cost = standalone(c.id, b, pid);
        for (int64_t r : distinct)
          if (!fresh.at(r).count(b)) cost += transfer(r, pid);
        bool off = b != base.at(c.id), boff = best != base.at(c.id);
        if (!have || cost < bc || (cost == bc && (off < boff || (off == boff && s_.banks[b].name < s_.banks[best].name)))) {
          have = true;
          bc = cost;
          best = b;
        }
      }
      out[c.id] = best;
      for (int64_t r : need) fresh.at(r).insert(best);
      for (size_t j = 0; j < c.nwr; j++)
        if (fresh.count(c.wr[j])) fresh[c.wr[j]] = std::pmr::set<size_t>({best}, mr_);
    }
    return out;
  }

  // `price`: the capacity loop here, the realization's answer through the callback, the deadline here.
  void price(const dict<int64_t, size_t> &sites, const vec<int64_t> &remat, const vec<int64_t> &compress, Priced &out) {
    out.sites.clear();
    for (int64_t cid : ids_) out.sites.push_back(sites.at(cid));
    out.remat.assign(remat.begin(), remat.end());
    out.compress.assign(compress.begin(), compress.end());
    out.feasible = false;
    Choice c(mr_);
    c.sites = sites;
    c.remat.insert(remat.begin(), remat.end());
    c.compress.insert(compress.begin(), compress.end());
    Transform t(mr_);
    bcir_mv_refusal why{};
    if (!fit(m_, s_, c, 64, t, &why, mr_)) return;
    // the fitted M', laid out for the callback
    size_t nd = 0, nc = 0, no = 0, nr = 0;
    for (const TPhase &p : t.phases) {
      nd += p.deps.size();
      nc += p.claims.size();
      for (const TClaim &x : p.claims) no += x.rd.size() + x.wr.size();
    }
    for (const Move &mv : t.moves) nr += mv.route.size();
    vec<bcir_mv_tphase> ph(t.phases.size(), bcir_mv_tphase{}, mr_);
    vec<int64_t> deps(nd, 0, mr_), operands(no, 0, mr_);
    vec<bcir_mv_tclaim> claims(nc, bcir_mv_tclaim{}, mr_);
    vec<bcir_mv_copy> copies(t.copies.size(), bcir_mv_copy{}, mr_);
    vec<bcir_mv_move> moves(t.moves.size(), bcir_mv_move{}, mr_);
    vec<size_t> route(nr, 0, mr_);
    vec<bcir_mv_eviction> ev(t.evictions.size(), bcir_mv_eviction{}, mr_);
    bcir_mv_transform w{ph.data(), 0, ph.size(), deps.data(), 0, deps.size(), claims.data(), 0, claims.size(),
                        operands.data(), 0, operands.size(), copies.data(), 0, copies.size(), moves.data(), 0,
                        moves.size(), route.data(), 0, route.size(), ev.data(), 0, ev.size()};
    if (write_transform(t, &w) != BCIR_MV_OK) fail(BCIR_MV_ERR_INVALID);
    vec<bcir_mv_site> cs(mr_);
    for (int64_t cid : ids_) cs.push_back(bcir_mv_site{cid, sites.at(cid)});
    bcir_mv_choice choice{cs.data(), cs.size(), out.remat.data(), out.remat.size(), out.compress.data(),
                          out.compress.size()};
    int64_t makespan = 0, serial = 0;
    if (!p_.price) fail(BCIR_MV_ERR_PRICING);
    int got = p_.price(p_.context, &choice, &w, &makespan, &serial);
    if (got == 0) return;
    if (got != 1) fail(BCIR_MV_ERR_PRICING);
    if (s_.deadline && makespan > s_.deadline) return;
    out.feasible = true;
    out.makespan = makespan;
    out.serial = serial;
  }

  int write_result(bcir_mv_plan_result *o, const Priced &best, const Priced &home, const Priced &seq,
                   const Priced &greedy, int32_t how, bool optimum, uint64_t evaluated, uint64_t space) {
    o->method = how;
    o->optimum = optimum;
    o->evaluated = evaluated;
    o->space = space;
    size_t n = ids_.size();
    if (o->n_claims < n) {
      o->n_claims = n;
      return BCIR_MV_ERR_CAPACITY;
    }
    o->n_claims = n;
    if (n && !o->claim_ids) return BCIR_MV_ERR_INVALID;
    std::copy(ids_.begin(), ids_.end(), o->claim_ids);
    const Priced *src[] = {&best, &home, &seq, &greedy};
    bcir_mv_priced *dst[] = {&o->best, &o->home, &o->sequential, &o->greedy};
    for (int i = 0; i < 4; i++) {
      bcir_mv_priced &d = *dst[i];
      const Priced &p = *src[i];
      d.feasible = p.feasible;
      d.makespan = p.feasible ? p.makespan : 0;
      d.serial = p.feasible ? p.serial : 0;
      d.n_remat = p.feasible ? p.remat.size() : 0;
      d.n_compress = p.feasible ? p.compress.size() : 0;
      if (!p.feasible) continue;
      if ((n && !d.sites) || (d.n_remat && !d.remat) || (d.n_compress && !d.compress)) return BCIR_MV_ERR_INVALID;
      std::copy(p.sites.begin(), p.sites.end(), d.sites);
      std::copy(p.remat.begin(), p.remat.end(), d.remat);
      std::copy(p.compress.begin(), p.compress.end(), d.compress);
    }
    return BCIR_MV_OK;
  }

  const Model &m_;
  const Spec &s_;
  const bcir_mv_pricing &p_;
  Mr *mr_;
  vec<std::pair<int64_t, vec<size_t>>> choices_;
  vec<int64_t> ids_;
  dict<int64_t, vec<size_t>> allowed_;
  vec<int64_t> remat_ok_, compress_ok_;
  const vec<int64_t> empty_{mr_};
};

}  // namespace

extern "C" {

bcir_mv_status bcir_mv_spec_digest(const bcir_mv_spec *spec, const bcir_host_allocator *allocator, uint64_t *digest) {
  if (!digest) return BCIR_MV_ERR_INVALID;
  return guarded(allocator, [&](Mr *mr) {
    Spec s(mr);
    load_spec(spec, s);
    *digest = spec_digest(s, mr);
    return BCIR_MV_OK;
  });
}

bcir_mv_status bcir_mv_route(const bcir_mv_spec *spec, size_t source, size_t destination,
                             const bcir_host_allocator *allocator, size_t *out, size_t capacity, size_t *length,
                             int32_t *found) {
  if (!length || !found || (capacity && !out)) return BCIR_MV_ERR_INVALID;
  return guarded(allocator, [&](Mr *mr) {
    Spec s(mr);
    load_spec(spec, s);
    if (source >= s.banks.size() || destination >= s.banks.size()) fail(BCIR_MV_ERR_INVALID);
    vec<size_t> r(mr);
    bool ok = route(s, source, destination, r, mr);
    *found = ok;
    *length = ok ? r.size() : 0;
    if (!ok) return BCIR_MV_OK;
    if (r.size() > capacity) return BCIR_MV_ERR_CAPACITY;
    std::copy(r.begin(), r.end(), out);
    return BCIR_MV_OK;
  });
}

bcir_mv_status bcir_mv_transform_of(const bcir_mv_module *module, const bcir_mv_spec *spec,
                                    const bcir_mv_choice *choice, const bcir_mv_eviction *evictions,
                                    size_t n_evictions, const bcir_host_allocator *allocator,
                                    bcir_mv_transform *out, bcir_mv_refusal *refusal) {
  if (!out || !refusal || (n_evictions && !evictions)) return BCIR_MV_ERR_INVALID;
  *refusal = bcir_mv_refusal{0, 0, 0, 0};
  return guarded(allocator, [&](Mr *mr) {
    Model m(mr);
    load(module, true, m);
    Spec s(mr);
    load_spec(spec, s);
    vec<Evict> ev(mr);
    for (size_t i = 0; i < n_evictions; i++) {
      if (evictions[i].bank >= s.banks.size()) fail(BCIR_MV_ERR_INVALID);
      ev.push_back(Evict{evictions[i].rid, evictions[i].bank, evictions[i].phase});
    }
    Transform t(mr);
    try {
      Choice c(mr);
      load_choice(choice, m, s, c, mr);
      transform(m, s, c, ev, t, mr);
    } catch (const Refused &r) {
      *refusal = r.r;
      return BCIR_MV_ERR_REFUSED;
    }
    return write_transform(t, out);
  });
}

bcir_mv_status bcir_mv_fit(const bcir_mv_module *module, const bcir_mv_spec *spec, const bcir_mv_choice *choice,
                           size_t max_evictions, const bcir_host_allocator *allocator, bcir_mv_transform *out,
                           bcir_mv_refusal *refusal) {
  if (!out || !refusal) return BCIR_MV_ERR_INVALID;
  *refusal = bcir_mv_refusal{0, 0, 0, 0};
  return guarded(allocator, [&](Mr *mr) {
    Model m(mr);
    load(module, true, m);
    Spec s(mr);
    load_spec(spec, s);
    Choice c(mr);
    try {
      load_choice(choice, m, s, c, mr);
    } catch (const Refused &r) {
      *refusal = r.r;
      return BCIR_MV_ERR_REFUSED;
    }
    Transform t(mr);
    if (!fit(m, s, c, max_evictions, t, refusal, mr)) return BCIR_MV_ERR_REFUSED;
    return write_transform(t, out);
  });
}


bcir_mv_status bcir_mv_verify(const bcir_mv_module *source, const bcir_mv_spec *spec, const bcir_mv_module *module,
                              const bcir_mv_plan_record *plan, uint64_t source_digest,
                              const bcir_host_allocator *allocator, bcir_mv_diagnostic *found, size_t capacity,
                              size_t *n_found) {
  if (!n_found || !plan || (capacity && !found)) return BCIR_MV_ERR_INVALID;
  return guarded(allocator, [&](Mr *mr) {
    Model src(mr), m(mr);
    load(source, true, src);
    load(module, false, m);
    Spec s(mr);
    load_spec(spec, s);
    need_ptr(plan->moves, plan->n_moves);
    need_ptr(plan->lifetimes, plan->n_lifetimes);
    vec<Edge> edges(mr);
    for (size_t i = 0; i < plan->n_moves; i++) {
      const bcir_mv_edge &e = plan->moves[i];
      edges.push_back(Edge{e.rid, text_view(e.src_bank, e.src_bank_length), text_view(e.dst_bank, e.dst_bank_length),
                           e.offset, e.size_bytes, text_view(e.route, e.route_length), e.kind, e.coherence, e.map_gen,
                           e.data_gen, e.after_claim, e.before_claim, e.claim, e.version, e.flags, e.producer, e.bits,
                           e.cert});
    }
    for (size_t i = 0; i < plan->n_lifetimes; i++) text_view(plan->lifetimes[i].bank, plan->lifetimes[i].bank_length);
    Findings f(mr);
    Laws laws(src, s, m, edges, *plan, source_digest, f, mr);
    laws.run();
    *n_found = f.size();
    if (f.size() > capacity) return BCIR_MV_ERR_CAPACITY;
    std::copy(f.all.begin(), f.all.end(), found);
    return BCIR_MV_OK;
  });
}

bcir_mv_status bcir_mv_plan(const bcir_mv_module *module, const bcir_mv_spec *spec, const bcir_mv_pricing *pricing,
                            int32_t method, uint64_t budget, const bcir_host_allocator *allocator,
                            bcir_mv_plan_result *result) {
  if (!pricing || !result) return BCIR_MV_ERR_INVALID;
  return guarded(allocator, [&](Mr *mr) {
    Model m(mr);
    load(module, true, m);
    Spec s(mr);
    load_spec(spec, s);
    Planner p(m, s, *pricing, mr);
    try {
      return static_cast<bcir_mv_status>(p.run(method, budget, result));
    } catch (const Refused &) {
      return BCIR_MV_ERR_REFUSED;
    }
  });
}

}  // extern "C"
