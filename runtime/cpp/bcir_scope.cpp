//===- bcir_scope.cpp - ExecutionScopeV1, the identity a certificate is about (PORT-6, kbcir.scope) ---------------===//
//
// The oracle's `bcir/kbcir/scope.py` behind `bcir_scope.h`: the canonical form (`_canonical`, then `json.dumps` with
// sorted keys, the compact separators and ASCII escapes), the scope's digest and its components' digests over the
// runtime's own `bcir_sha256`, `diff`, `undeclared`, `certificate_class_allowed` and `gap`. Memory comes from one phase
// arena over the caller's allocator (bcir_solver.hpp), and the C entry points catch what the standard library may
// throw.
//===----------------------------------------------------------------------===//
#include "bcir_scope.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <string_view>

#include "bcir_sha256.h"
#include "bcir_solver.hpp"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;
using Mem = std::pmr::memory_resource;
using Text = pvec<char>;

struct Fail {
  bcir_sc_status status;
};
[[noreturn]] void fail(bcir_sc_status s) { throw Fail{s}; }

// The components in the oracle's order (`COMPONENTS`), and the order the canonical body writes them in: their names'
// code points, as `json.dumps(..., sort_keys=True)` sorts them.
constexpr const char *kNames[BCIR_SC_COMPONENTS] = {"P", "H", "W", "Theta", "A", "B", "O", "M", "U", "G"};
constexpr int kWritten[BCIR_SC_COMPONENTS] = {BCIR_SC_A, BCIR_SC_B, BCIR_SC_G, BCIR_SC_H, BCIR_SC_M,
                                              BCIR_SC_O, BCIR_SC_P, BCIR_SC_THETA, BCIR_SC_U, BCIR_SC_W};
constexpr std::string_view kUndeclared = "<undeclared>";

bool container(int32_t kind) { return kind == BCIR_SC_LIST || kind == BCIR_SC_MAP || kind == BCIR_SC_SET; }
bool textual(int32_t kind) { return kind == BCIR_SC_INTEGER || kind == BCIR_SC_STRING || kind == BCIR_SC_BYTES; }

// --- text -----------------------------------------------------------------------------------------------------------

// One code point of well-formed UTF-8 of a Unicode scalar value at p[0..n), its length in *len; 0 when there is none
// (an overlong form, a surrogate, past U+10FFFF, a stray or truncated octet) -- the strings Python's `str.encode`
// produces, and only those.
uint32_t decode(const unsigned char *p, size_t n, size_t *len) {
  unsigned char b = p[0];
  if (b < 0x80) { *len = 1; return b; }
  size_t need;
  uint32_t cp, low;
  if (b >= 0xC2 && b <= 0xDF) { need = 2; cp = b & 0x1Fu; low = 0x80; }
  else if (b >= 0xE0 && b <= 0xEF) { need = 3; cp = b & 0x0Fu; low = 0x800; }
  else if (b >= 0xF0 && b <= 0xF4) { need = 4; cp = b & 0x07u; low = 0x10000; }
  else { *len = 0; return 0; }
  if (n < need) { *len = 0; return 0; }
  for (size_t k = 1; k < need; k++) {
    if ((p[k] & 0xC0) != 0x80) { *len = 0; return 0; }
    cp = (cp << 6) | (p[k] & 0x3Fu);
  }
  if (cp < low || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) { *len = 0; return 0; }
  *len = need;
  return cp;
}

bool scalar_text(const char *s, size_t n) {
  const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
  for (size_t at = 0; at < n;) {
    size_t len = 0;
    decode(p + at, n - at, &len);
    if (!len) return false;
    at += len;
  }
  return true;
}

// A decimal numeral as Python writes an integer: an optional minus, then 0 or a nonzero digit and more, at most
// BCIR_SC_MAX_DIGITS digits; never "-0".
bool numeral(const char *s, size_t n) {
  size_t at = (n && s[0] == '-') ? 1 : 0;
  size_t digits = n - at;
  if (digits == 0 || digits > BCIR_SC_MAX_DIGITS) return false;
  if (s[at] == '0' && (digits > 1 || at == 1)) return false;
  for (size_t k = at; k < n; k++)
    if (s[k] < '0' || s[k] > '9') return false;
  return true;
}

void put(Text &t, std::string_view s) { t.insert(t.end(), s.begin(), s.end()); }

void put_u4(Text &t, uint32_t unit) {
  static constexpr char hex[] = "0123456789abcdef";
  char buf[6] = {'\\', 'u', hex[(unit >> 12) & 15], hex[(unit >> 8) & 15], hex[(unit >> 4) & 15], hex[unit & 15]};
  t.insert(t.end(), buf, buf + 6);
}

// A JSON string as `json.dumps` writes it with `ensure_ascii`: the two short escapes of the quote and the backslash,
// the five of \b \f \n \r \t, every other code point outside the printable ASCII range as \uXXXX (lower-case hex), one
// past the BMP as its surrogate pair. `s` is scalar text already.
void put_string(Text &t, const char *s, size_t n) {
  const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
  t.push_back('"');
  for (size_t at = 0; at < n;) {
    size_t len = 0;
    uint32_t cp = decode(p + at, n - at, &len);
    at += len;
    switch (cp) {
      case '"': put(t, "\\\""); continue;
      case '\\': put(t, "\\\\"); continue;
      case '\b': put(t, "\\b"); continue;
      case '\f': put(t, "\\f"); continue;
      case '\n': put(t, "\\n"); continue;
      case '\r': put(t, "\\r"); continue;
      case '\t': put(t, "\\t"); continue;
      default: break;
    }
    if (cp >= 0x20 && cp <= 0x7E) {
      t.push_back(static_cast<char>(cp));
    } else if (cp < 0x10000) {
      put_u4(t, cp);
    } else {
      uint32_t v = cp - 0x10000;
      put_u4(t, 0xD800 | (v >> 10));
      put_u4(t, 0xDC00 | (v & 0x3FF));
    }
  }
  t.push_back('"');
}

bool same(const char *a, size_t na, const char *b, size_t nb) {
  return na == nb && (na == 0 || std::memcmp(a, b, na) == 0);
}
// The order of two octet strings, as Python orders two `str` by code points (UTF-8 keeps that order).
bool before(const char *a, size_t na, const char *b, size_t nb) {
  size_t n = std::min(na, nb);
  int c = n ? std::memcmp(a, b, n) : 0;
  return c < 0 || (c == 0 && na < nb);
}

// --- the call's shape -----------------------------------------------------------------------------------------------

bool root_ok(const bcir_sc_scope *s) {
  if (!s || (s->node_count && !s->nodes) || (s->version_length && !s->version)) return false;
  for (size_t root : s->component)
    if (root >= s->node_count) return false;
  return true;
}

// The node array is a forest: every container's children inside the array, no node listed by two containers (or
// twice by one), every text present. Checked before the walk, since it is the call's shape, not the scope's.
void structure(const bcir_sc_scope *s, Mem *mem) {
  if (!root_ok(s)) fail(BCIR_SC_ERR_INVALID);
  pvec<unsigned char> listed(s->node_count, 0, mem);
  for (size_t i = 0; i < s->node_count; i++) {
    const bcir_sc_node &v = s->nodes[i];
    if (textual(v.kind) && v.length && !v.text) fail(BCIR_SC_ERR_INVALID);
    if (!container(v.kind)) continue;
    size_t span = v.count;
    if (v.kind == BCIR_SC_MAP) {
      if (span > SIZE_MAX / 2) fail(BCIR_SC_ERR_INVALID);
      span *= 2;
    }
    if (v.first > s->node_count || span > s->node_count - v.first) fail(BCIR_SC_ERR_INVALID);
    for (size_t k = v.first; k < v.first + span; k++) {
      if (listed[k]) fail(BCIR_SC_ERR_INVALID);
      listed[k] = 1;
    }
  }
}

// --- the canonical form (`_canonical`, written) ---------------------------------------------------------------------

class Writer {
 public:
  Writer(const bcir_sc_scope *s, Mem *mem) : s_(s), mem_(mem) {}

  // One value's written octets, appended to `out`, refusing as `_canonical` refuses, in the order it meets each.
  void value(size_t i, int depth, Text &out) const {
    const bcir_sc_node &v = s_->nodes[i];
    switch (v.kind) {
      case BCIR_SC_NULL: put(out, "null"); return;
      case BCIR_SC_FALSE: put(out, "false"); return;
      case BCIR_SC_TRUE: put(out, "true"); return;
      case BCIR_SC_INTEGER:
        if (!numeral(v.text, v.length)) fail(BCIR_SC_ERR_TEXT);
        out.insert(out.end(), v.text, v.text + v.length);
        return;
      case BCIR_SC_STRING:
        if (!scalar_text(v.text, v.length)) fail(BCIR_SC_ERR_TEXT);
        put_string(out, v.text, v.length);
        return;
      case BCIR_SC_BYTES: {
        static constexpr char hex[] = "0123456789abcdef";
        put(out, "{\"__bytes__\":\"");
        for (size_t k = 0; k < v.length; k++) {
          unsigned char b = static_cast<unsigned char>(v.text[k]);
          out.push_back(hex[b >> 4]);
          out.push_back(hex[b & 15]);
        }
        put(out, "\"}");
        return;
      }
      case BCIR_SC_LIST:
      case BCIR_SC_MAP:
      case BCIR_SC_SET:
        if (depth >= BCIR_SC_MAX_DEPTH) fail(BCIR_SC_ERR_DEPTH);
        if (v.kind == BCIR_SC_LIST) list(v, depth, out);
        else if (v.kind == BCIR_SC_MAP) map(v, depth, out);
        else set(v, depth, out);
        return;
      default:
        fail(BCIR_SC_ERR_INVALID);  // a value with no written form: the oracle's TypeError
    }
  }

  // A component's written octets, or the version's.
  Text component(int c) const {
    Text out(mem_);
    value(s_->component[c], 0, out);
    return out;
  }
  Text version() const {
    if (!scalar_text(s_->version, s_->version_length)) fail(BCIR_SC_ERR_TEXT);
    Text out(mem_);
    put_string(out, s_->version, s_->version_length);
    return out;
  }

 private:
  void list(const bcir_sc_node &v, int depth, Text &out) const {
    out.push_back('[');
    for (size_t k = 0; k < v.count; k++) {
      if (k) out.push_back(',');
      value(v.first + k, depth + 1, out);
    }
    out.push_back(']');
  }

  // Every key in the caller's order first -- a string, of scalar text, not one of the tags -- then no key twice, then
  // the values in the keys' order.
  void map(const bcir_sc_node &v, int depth, Text &out) const {
    pvec<size_t> keys(mem_);
    keys.reserve(v.count);
    for (size_t k = 0; k < v.count; k++) {
      size_t at = v.first + 2 * k;
      const bcir_sc_node &key = s_->nodes[at];
      if (key.kind != BCIR_SC_STRING) fail(BCIR_SC_ERR_INVALID);
      if (!scalar_text(key.text, key.length)) fail(BCIR_SC_ERR_TEXT);
      if (same(key.text, key.length, "__bytes__", 9) || same(key.text, key.length, "__set__", 7))
        fail(BCIR_SC_ERR_KEY);
      keys.push_back(at);
    }
    auto text = [this](size_t at) { return std::string_view(s_->nodes[at].text, s_->nodes[at].length); };
    std::sort(keys.begin(), keys.end(), [&](size_t a, size_t b) {
      std::string_view x = text(a), y = text(b);
      return before(x.data(), x.size(), y.data(), y.size());
    });
    for (size_t k = 1; k < keys.size(); k++)
      if (text(keys[k - 1]) == text(keys[k])) fail(BCIR_SC_ERR_KEY);
    out.push_back('{');
    for (size_t k = 0; k < keys.size(); k++) {
      if (k) out.push_back(',');
      const bcir_sc_node &key = s_->nodes[keys[k]];
      put_string(out, key.text, key.length);
      out.push_back(':');
      value(keys[k] + 1, depth + 1, out);
    }
    out.push_back('}');
  }

  // Every member written in the caller's order, then ordered by its octets; two alike are one member twice.
  void set(const bcir_sc_node &v, int depth, Text &out) const {
    pvec<Text> members(mem_);
    members.reserve(v.count);
    for (size_t k = 0; k < v.count; k++) {
      members.emplace_back();
      value(v.first + k, depth + 1, members.back());
    }
    std::sort(members.begin(), members.end(), [](const Text &a, const Text &b) {
      return before(a.data(), a.size(), b.data(), b.size());
    });
    for (size_t k = 1; k < members.size(); k++)
      if (same(members[k - 1].data(), members[k - 1].size(), members[k].data(), members[k].size()))
        fail(BCIR_SC_ERR_DUPLICATE);
    put(out, "{\"__set__\":[");
    for (size_t k = 0; k < members.size(); k++) {
      if (k) out.push_back(',');
      out.insert(out.end(), members[k].begin(), members[k].end());
    }
    put(out, "]}");
  }

  const bcir_sc_scope *s_;
  Mem *mem_;
};

// `to_canonical_json`: the version first, then the components in the oracle's order, written in their names' order.
Text canonical(const bcir_sc_scope *s, Mem *mem) {
  structure(s, mem);
  Writer w(s, mem);
  Text version = w.version();
  pvec<Text> parts(mem);
  parts.reserve(BCIR_SC_COMPONENTS);
  for (int c = 0; c < BCIR_SC_COMPONENTS; c++) parts.push_back(w.component(c));
  Text out(mem);
  put(out, "{\"components\":{");
  for (int k = 0; k < BCIR_SC_COMPONENTS; k++) {
    int c = kWritten[k];
    if (k) out.push_back(',');
    put(out, "\"");
    put(out, kNames[c]);
    put(out, "\":");
    out.insert(out.end(), parts[c].begin(), parts[c].end());
  }
  put(out, "},\"version\":");
  out.insert(out.end(), version.begin(), version.end());
  out.push_back('}');
  return out;
}

// `component_digest`'s body: {"component": name, "value": ..., "version": ...}, the version read first.
void component_digest(const bcir_sc_scope *s, int c, Mem *mem, uint8_t digest[32]) {
  Writer w(s, mem);
  Text version = w.version();
  Text part = w.component(c);
  Text out(mem);
  put(out, "{\"component\":\"");
  put(out, kNames[c]);
  put(out, "\",\"value\":");
  out.insert(out.end(), part.begin(), part.end());
  put(out, ",\"version\":");
  out.insert(out.end(), version.begin(), version.end());
  out.push_back('}');
  bcir_sha256_digest(reinterpret_cast<const uint8_t *>(out.data()), out.size(), digest);
}

uint32_t undeclared(const bcir_sc_scope *s) {
  uint32_t mask = 0;
  for (int c = 0; c < BCIR_SC_COMPONENTS; c++) {
    const bcir_sc_node &v = s->nodes[s->component[c]];
    if (v.kind == BCIR_SC_STRING && same(v.text, v.length, kUndeclared.data(), kUndeclared.size())) mask |= 1u << c;
  }
  return mask;
}

bcir_sc_status write_out(const Text &text, char *out, size_t capacity, size_t *length) {
  *length = text.size();
  if (text.size() > capacity || (text.size() && !out)) return BCIR_SC_ERR_CAPACITY;
  if (text.size()) std::memcpy(out, text.data(), text.size());
  return BCIR_SC_OK;
}

template <class Body> bcir_sc_status guarded(const bcir_host_allocator *allocator, Body &&body) {
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_SC_ERR_INVALID;
  try {
    host_resource host(allocator);
    phase_arena arena(&host);  // the call's one release point
    return body(&arena);
  } catch (const Fail &f) {
    return f.status;
  } catch (const std::bad_alloc &) {
    return BCIR_SC_ERR_NOMEM;
  }
}

// --- the certificate classes (`certificate_class_allowed`) -----------------------------------------------------------

constexpr int kOptimality[] = {BCIR_SC_P, BCIR_SC_H, BCIR_SC_A, BCIR_SC_O};  // OPTIMALITY_COMPONENTS
constexpr int kMeasured[] = {BCIR_SC_P, BCIR_SC_H, BCIR_SC_W, BCIR_SC_M};    // MEASURED_COMPONENTS

constexpr const char *kStatements[3] = {"exact optimum over the declared finite model",
                                        "best bounded result, with an explicit gap",
                                        "best measured admitted realization"};

bool flag(int32_t v) { return v == 0 || v == 1; }

// Where a reason goes: counted always, copied only on the pass that has room for all of it (so a short buffer holds
// nothing), with no allocation.
struct Sink {
  char *out = nullptr;
  size_t n = 0;
  void put(std::string_view s) {
    if (out && !s.empty()) std::memcpy(out + n, s.data(), s.size());
    n += s.size();
  }
};

// The names among `list` that `mask` holds, joined as `', '.join` joins them.
template <size_t N> void missing(Sink &t, const int (&list)[N], uint32_t mask) {
  bool first = true;
  for (int c : list) {
    if (!(mask & (1u << c))) continue;
    if (!first) t.put(", ");
    t.put(kNames[c]);
    first = false;
  }
}
template <size_t N> bool any(const int (&list)[N], uint32_t mask) {
  for (int c : list)
    if (mask & (1u << c)) return true;
  return false;
}

void decimal(Sink &t, int64_t v) {
  char buf[21];
  size_t n = sizeof buf;
  uint64_t u = v < 0 ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
  do { buf[--n] = static_cast<char>('0' + u % 10); u /= 10; } while (u);
  if (v < 0) t.put("-");
  t.put(std::string_view(buf + n, sizeof buf - n));
}

// `certificate_class_allowed` over the undeclared components and the evidence: the class, its reason into `why`.
int choose(uint32_t mask, const bcir_sc_evidence &e, Sink &why) {
  bool no_scope = any(kOptimality, mask), no_measured = any(kMeasured, mask);
  // TMSAO-1 needs candidate_census, proof, lower_bound, incumbent and a complete census over a scope declaring P, H,
  // A and O; TMSAO-2 lower_bound and incumbent over the same; TMSAO-3 prediction_interval, search_coverage and
  // incumbent over a scope declaring P, H, W and M.
  if (e.candidate_census && e.proof && e.lower_bound && e.incumbent && !no_scope && e.census_complete) {
    why.put(kStatements[0]);
    return 1;
  }
  if (e.lower_bound && e.incumbent && !no_scope) {
    why.put(kStatements[1]);
    return 2;
  }
  if (e.prediction_interval && e.search_coverage == 1 && e.incumbent && !no_measured) {
    why.put(kStatements[2]);
    return 3;
  }
  if (!e.incumbent) {
    why.put("no incumbent was recorded, so there is nothing to certify");
    return 4;
  }
  if (e.search_coverage != -1 && !e.lower_bound) {
    if (no_measured) {
      why.put("a measured-best claim needs a declared ");
      missing(why, kMeasured, mask);
      why.put("; without it the samples are of a model nobody wrote down");
      return 4;
    }
    if (e.search_coverage == 0) {
      if (e.stale) {
        why.put("the corpus's evidence for this scope is stale (");
        decimal(why, e.stale);
        why.put(" candidates measured on plans the planner no longer selects): nothing live to rank, so the fast "
                "rail's incumbent stands");
        return 4;
      }
      why.put("no admitted candidate has measured evidence for this scope: there is nothing to rank, so the fast "
              "rail's incumbent stands");
      return 4;
    }
    if (!e.prediction_interval) {
      why.put("a measured-best claim needs a prediction interval from attested silicon -- two materially different "
              "physical targets with counters (the two-target rule); the samples here come from a ");
      why.put(e.tenancy ? std::string_view(e.tenancy, e.tenancy_length) : std::string_view("unattested"));
      why.put(" host");
      return 4;
    }
  }
  if (no_scope) {
    why.put("an optimality claim needs a declared ");
    missing(why, kOptimality, mask);
    why.put("; without it the claim ranges over a model nobody wrote down");
    return 4;
  }
  if (!e.lower_bound) {
    why.put("no lower bound was computed, so the distance to optimal is unknown -- a gap is only a gap when its "
            "size is known");
    return 4;
  }
  why.put("the evidence present supports no stronger statement; see CLASS_REQUIREMENTS for what each rung needs");
  return 4;
}

// --- the gap --------------------------------------------------------------------------------------------------------

// `epsilon > u`, exactly, as Python compares a float with an integer.
bool above(double epsilon, uint64_t u) {
  if (epsilon >= 18446744073709551616.0) return true;
  double whole = std::floor(epsilon);
  uint64_t w = static_cast<uint64_t>(whole);
  return w > u || (w == u && epsilon > whole);
}

// a / b rounded once to the nearest double, ties to even, as Python divides two integers (b >= 1, b <= 2^63).
double divide(uint64_t a, uint64_t b) {
  if (a == 0) return 0.0;
  uint64_t q = a / b, r = a % b, m;
  int e;
  bool sticky;
  int w = std::bit_width(q);
  if (w >= 55) {
    int shift = w - 55;
    m = q >> shift;
    sticky = (q & ((uint64_t{1} << shift) - 1)) != 0 || r != 0;
    e = shift;
  } else {  // the fraction's bits until there are 55 (53, a guard and a round bit)
    m = q;
    e = 0;
    while (std::bit_width(m) < 55) {
      r <<= 1;  // r < b <= 2^63, so this does not wrap
      uint64_t bit = 0;
      if (r >= b) { r -= b; bit = 1; }
      m = (m << 1) | bit;
      e--;
    }
    sticky = r != 0;
  }
  uint64_t keep = m >> 2;
  bool guard = (m >> 1) & 1, rest = (m & 1) || sticky;
  if (guard && (rest || (keep & 1))) keep++;
  return std::ldexp(static_cast<double>(keep), e + 2);
}

}  // namespace

extern "C" bcir_sc_status bcir_sc_canonical(const bcir_sc_scope *scope, const bcir_host_allocator *allocator,
                                            char *out, size_t capacity, size_t *length) {
  if (!length) return BCIR_SC_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) { return write_out(canonical(scope, mem), out, capacity, length); });
}

extern "C" bcir_sc_status bcir_sc_digest(const bcir_sc_scope *scope, const bcir_host_allocator *allocator,
                                         uint8_t digest[32]) {
  if (!digest) return BCIR_SC_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    Text text = canonical(scope, mem);
    bcir_sha256_digest(reinterpret_cast<const uint8_t *>(text.data()), text.size(), digest);
    return BCIR_SC_OK;
  });
}

extern "C" bcir_sc_status bcir_sc_component_digest(const bcir_sc_scope *scope, int component,
                                                   const bcir_host_allocator *allocator, uint8_t digest[32]) {
  if (!digest || component < 0 || component >= BCIR_SC_COMPONENTS) return BCIR_SC_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    structure(scope, mem);
    component_digest(scope, component, mem, digest);
    return BCIR_SC_OK;
  });
}

extern "C" bcir_sc_status bcir_sc_diff(const bcir_sc_scope *a, const bcir_sc_scope *b,
                                       const bcir_host_allocator *allocator, uint32_t *differ) {
  if (!differ) return BCIR_SC_ERR_INVALID;
  return guarded(allocator, [&](Mem *mem) {
    structure(a, mem);
    structure(b, mem);
    uint32_t mask = 0;
    if (!same(a->version, a->version_length, b->version, b->version_length)) {
      mask = BCIR_SC_DIFF_VERSION;
    } else {
      for (int c = 0; c < BCIR_SC_COMPONENTS; c++) {
        uint8_t x[32], y[32];
        component_digest(a, c, mem, x);
        component_digest(b, c, mem, y);
        if (std::memcmp(x, y, 32) != 0) mask |= 1u << c;
      }
    }
    *differ = mask;
    return BCIR_SC_OK;
  });
}

extern "C" bcir_sc_status bcir_sc_undeclared(const bcir_sc_scope *scope, uint32_t *mask) {
  if (!mask || !root_ok(scope)) return BCIR_SC_ERR_INVALID;
  *mask = undeclared(scope);
  return BCIR_SC_OK;
}

extern "C" bcir_sc_status bcir_sc_class(const bcir_sc_scope *scope, const bcir_sc_evidence *evidence, int32_t *klass,
                                        char *reason, size_t capacity, size_t *length) {
  if (!klass || !length || !evidence || !root_ok(scope)) return BCIR_SC_ERR_INVALID;
  const bcir_sc_evidence &e = *evidence;
  if (!flag(e.incumbent) || !flag(e.lower_bound) || !flag(e.proof) || !flag(e.candidate_census) ||
      !flag(e.census_complete) || !flag(e.prediction_interval) || e.search_coverage < -1 || e.search_coverage > 1 ||
      (e.tenancy_length && !e.tenancy))
    return BCIR_SC_ERR_INVALID;
  uint32_t mask = undeclared(scope);
  Sink measure;
  int k = choose(mask, e, measure);
  *length = measure.n;
  if (measure.n > capacity || !reason) return BCIR_SC_ERR_CAPACITY;
  Sink write{reason, 0};
  choose(mask, e, write);
  *klass = k;
  return BCIR_SC_OK;
}

extern "C" bcir_sc_status bcir_sc_gap(int64_t incumbent, int64_t lower_bound, double epsilon, bcir_sc_gap_result *out) {
  if (!out || !(std::isfinite(epsilon) && epsilon > 0)) return BCIR_SC_ERR_INVALID;
  if (lower_bound > incumbent) return BCIR_SC_ERR_ORDER;
  uint64_t absolute = static_cast<uint64_t>(incumbent) - static_cast<uint64_t>(lower_bound);
  uint64_t magnitude = incumbent < 0 ? 0 - static_cast<uint64_t>(incumbent) : static_cast<uint64_t>(incumbent);
  out->absolute = absolute;
  out->relative = above(epsilon, magnitude) ? static_cast<double>(absolute) / epsilon : divide(absolute, magnitude);
  return BCIR_SC_OK;
}
