//===- bcir_context_shard.cpp - context-shard manifests and quiescent activation (PORT-8, kbcir.context_shard) -===//
//
// The oracle's `bcir/kbcir/context_shard.py` behind `bcir_context_shard.h`. A document is read as the oracle's
// `strict_json_loads` reads it -- Python's JSON grammar over UTF-8, one pass with an explicit stack and no recursion,
// strings decoded to code points (a lone surrogate an escape may spell kept, as Python keeps it), a key twice in one
// object refused when the object closes, NaN and Infinity refused where they stand -- then held to the schema's
// fields and each field's law in the oracle's order, each refusal in the oracle's words. The canonical JSON is
// `json.dumps(..., sort_keys=True, separators=(",", ":"))` with its ASCII escapes, and every digest is the runtime's
// one `bcir_sha256` over it. Memory comes from one phase arena over the caller's allocator (bcir_solver.hpp), and
// the C entry points catch what the standard library may throw.
//===----------------------------------------------------------------------===//
#include "bcir_context_shard.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string_view>
#include <unordered_set>

#include "bcir_sha256.h"
#include "bcir_solver.hpp"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using bcir::solver::pvec;
using Mem = std::pmr::memory_resource;
using Text = pvec<char>;

struct Fail {
  bcir_cs_status status;
};

constexpr int64_t kMaxInt = INT64_MAX;

// --- a refusal's words ----------------------------------------------------------------------------------------------

// The message a refusal carries, built in place: short (a field, a law, a selector), so a fixed buffer holds it.
class Msg {
 public:
  Msg &operator<<(std::string_view s) {
    for (char c : s)
      if (n_ + 1 < sizeof b_) b_[n_++] = c;
    b_[n_] = 0;
    return *this;
  }
  Msg &operator<<(int64_t v) {
    char t[24];
    std::snprintf(t, sizeof t, "%lld", static_cast<long long>(v));
    return *this << std::string_view(t);
  }
  std::string_view view() const { return {b_, n_}; }

 private:
  char b_[4608] = {0};  // the longest: a payload's path (4096 octets) after the OSError's words
  size_t n_ = 0;
};

struct Diag {
  char *buf;
  size_t cap;
};

[[noreturn]] void refuse(const Diag &d, bcir_cs_status s, std::string_view msg) {
  if (d.buf && d.cap) {
    size_t n = msg.size() < d.cap - 1 ? msg.size() : d.cap - 1;
    std::memcpy(d.buf, msg.data(), n);
    d.buf[n] = 0;
  }
  throw Fail{s};
}
[[noreturn]] void refuse(const Diag &d, bcir_cs_status s, const Msg &msg) { refuse(d, s, msg.view()); }

// `cannot read context-shard payload: [Errno N] <strerror(N)>`, as Python writes an OSError's errno and text.
Msg os_error(int e) {
  Msg m;
  m << "cannot read context-shard payload: [Errno " << static_cast<int64_t>(e) << "] " << std::string_view(std::strerror(e));
  return m;
}

// --- UTF-8 ------------------------------------------------------------------------------------------------------------

// One code point of well-formed UTF-8 of a Unicode scalar value at p[0..n), its length in *len; 0 when there is none --
// the octets Python's strict UTF-8 decoder takes, and only those (no overlong form, no surrogate, nothing past
// U+10FFFF).
uint32_t decode(const unsigned char *p, size_t n, size_t *len) {
  unsigned char b = p[0];
  if (b < 0x80) {
    *len = 1;
    return b;
  }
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

bool surrogate(uint32_t cp) { return cp >= 0xD800 && cp <= 0xDFFF; }

size_t utf8_len(uint32_t cp) { return cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4; }

size_t put_utf8(char *o, uint32_t cp) {
  if (cp < 0x80) { o[0] = static_cast<char>(cp); return 1; }
  if (cp < 0x800) {
    o[0] = static_cast<char>(0xC0 | (cp >> 6));
    o[1] = static_cast<char>(0x80 | (cp & 0x3F));
    return 2;
  }
  if (cp < 0x10000) {
    o[0] = static_cast<char>(0xE0 | (cp >> 12));
    o[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    o[2] = static_cast<char>(0x80 | (cp & 0x3F));
    return 3;
  }
  o[0] = static_cast<char>(0xF0 | (cp >> 18));
  o[1] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
  o[2] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
  o[3] = static_cast<char>(0x80 | (cp & 0x3F));
  return 4;
}

// --- the JSON layer: `strict_json_loads` ------------------------------------------------------------------------------

enum Kind : uint8_t { K_NULL, K_FALSE, K_TRUE, K_INT, K_BIGINT, K_FLOAT, K_STR, K_ARR, K_OBJ };

struct Node {
  Kind kind = K_NULL;
  int64_t i = 0;                       // K_INT's value
  uint32_t s_off = 0, s_len = 0;       // K_STR's code points in the pool
  uint32_t k_off = 0, k_len = 0;       // a member's key, when its parent is an object
  uint32_t first = 0, next = 0, count = 0;  // children: the first, the next sibling (0 for none), how many
};

class Json {
 public:
  Json(Mem *m, const Diag &d) : nodes(m), pool(m), mem_(m), d_(d) {}

  pvec<Node> nodes;      // nodes[0] is no node
  pvec<char32_t> pool;   // every string's and key's code points

  // The document's root. The JSON layer's refusals name their kind (the oracle's own message carries Python's
  // positions): `json`, `duplicate`, `nonfinite`, `digits`.
  uint32_t parse(const unsigned char *p, size_t n);

  std::u32string_view str(uint32_t v) const { return {pool.data() + nodes[v].s_off, nodes[v].s_len}; }
  std::u32string_view key(uint32_t v) const { return {pool.data() + nodes[v].k_off, nodes[v].k_len}; }

 private:
  struct Frame {
    uint32_t node, last;
    bool obj;
    uint32_t k_off, k_len;
  };
  Mem *mem_;
  const Diag &d_;
  const unsigned char *p_ = nullptr;
  size_t n_ = 0, at_ = 0;

  [[noreturn]] void bad(std::string_view kind) { refuse(d_, BCIR_CS_ERR_JSON, kind); }
  void ws() {
    while (at_ < n_ && (p_[at_] == ' ' || p_[at_] == '\t' || p_[at_] == '\n' || p_[at_] == '\r')) at_++;
  }
  bool word(std::string_view w) {
    if (n_ - at_ < w.size() || std::memcmp(p_ + at_, w.data(), w.size()) != 0) return false;
    at_ += w.size();
    return true;
  }
  static int hex(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }
  uint32_t u4(size_t at) {  // \uXXXX's four digits at `at`
    if (n_ - at < 4) bad("json");
    uint32_t v = 0;
    for (size_t k = 0; k < 4; k++) {
      int h = hex(p_[at + k]);
      if (h < 0) bad("json");
      v = (v << 4) | static_cast<uint32_t>(h);
    }
    return v;
  }
  // A string at the cursor's `"`: its code points appended to the pool, (offset, length) out.
  void string(uint32_t *off, uint32_t *len);
  uint32_t make(Kind k) {
    nodes.push_back(Node{});
    nodes.back().kind = k;
    return static_cast<uint32_t>(nodes.size() - 1);
  }
  void attach(pvec<Frame> &st, uint32_t v, uint32_t *root);
  void key(Frame &f);
  void close(pvec<Frame> &st);
};

void Json::string(uint32_t *off, uint32_t *len) {
  at_++;  // the opening quote
  size_t start = pool.size();
  for (;;) {
    if (at_ >= n_) bad("json");
    unsigned char c = p_[at_];
    if (c == '"') { at_++; break; }
    if (c < 0x20) bad("json");  // a raw control character: `strict`
    if (c != '\\') {
      size_t l = 0;
      uint32_t cp = decode(p_ + at_, n_ - at_, &l);  // the document is UTF-8 already
      pool.push_back(static_cast<char32_t>(cp));
      at_ += l;
      continue;
    }
    if (n_ - at_ < 2) bad("json");
    unsigned char e = p_[at_ + 1];
    at_ += 2;
    switch (e) {
      case '"': pool.push_back(U'"'); continue;
      case '\\': pool.push_back(U'\\'); continue;
      case '/': pool.push_back(U'/'); continue;
      case 'b': pool.push_back(U'\b'); continue;
      case 'f': pool.push_back(U'\f'); continue;
      case 'n': pool.push_back(U'\n'); continue;
      case 'r': pool.push_back(U'\r'); continue;
      case 't': pool.push_back(U'\t'); continue;
      case 'u': break;
      default: bad("json");
    }
    uint32_t cp = u4(at_);
    at_ += 4;
    // a high surrogate and a `\u` escape after it, with a character past that: the pair is one code point when the
    // second is a low surrogate, else the second is read on its own (CPython's `scanstring_unicode`)
    if (cp >= 0xD800 && cp <= 0xDBFF && n_ - at_ > 6 && p_[at_] == '\\' && p_[at_ + 1] == 'u') {
      uint32_t lo = u4(at_ + 2);
      if (lo >= 0xDC00 && lo <= 0xDFFF) {
        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        at_ += 6;
      }
    }
    pool.push_back(static_cast<char32_t>(cp));
  }
  *off = static_cast<uint32_t>(start);
  *len = static_cast<uint32_t>(pool.size() - start);
}

void Json::attach(pvec<Frame> &st, uint32_t v, uint32_t *root) {
  if (st.empty()) {
    *root = v;
    return;
  }
  Frame &f = st.back();
  if (f.obj) {
    nodes[v].k_off = f.k_off;
    nodes[v].k_len = f.k_len;
  }
  if (f.last) nodes[f.last].next = v;
  else nodes[f.node].first = v;
  f.last = v;
  nodes[f.node].count++;
}

void Json::key(Frame &f) {
  ws();
  if (at_ >= n_ || p_[at_] != '"') bad("json");
  string(&f.k_off, &f.k_len);
  ws();
  if (at_ >= n_ || p_[at_] != ':') bad("json");
  at_++;
}

// An object's or a list's end: an object with a key twice is refused here, as the oracle's `object_pairs_hook` refuses
// it when the object is complete.
void Json::close(pvec<Frame> &st) {
  Frame f = st.back();
  st.pop_back();
  if (!f.obj || nodes[f.node].count < 2) return;
  std::pmr::unordered_set<std::u32string_view> seen(mem_);
  for (uint32_t c = nodes[f.node].first; c; c = nodes[c].next)
    if (!seen.insert(key(c)).second) bad("duplicate");
}

uint32_t Json::parse(const unsigned char *p, size_t n) {
  p_ = p;
  n_ = n;
  at_ = 0;
  nodes.clear();
  nodes.push_back(Node{});
  pvec<Frame> st(mem_);
  uint32_t root = 0;
  for (;;) {
    // a value at the cursor
    ws();
    if (at_ >= n_) bad("json");
    unsigned char c = p_[at_];
    bool done = true;
    if (c == '{' || c == '[') {
      if (st.size() >= BCIR_CS_MAX_DEPTH) bad("json");
      uint32_t v = make(c == '{' ? K_OBJ : K_ARR);
      attach(st, v, &root);
      at_++;
      st.push_back(Frame{v, 0, c == '{', 0, 0});
      ws();
      if (at_ < n_ && p_[at_] == (c == '{' ? '}' : ']')) {
        at_++;
        close(st);
      } else {
        if (c == '{') key(st.back());
        done = false;
      }
    } else if (c == '"') {
      uint32_t v = make(K_STR);
      uint32_t off, len;
      string(&off, &len);
      nodes[v].s_off = off;
      nodes[v].s_len = len;
      attach(st, v, &root);
    } else if (c == 'n' && word("null")) {
      attach(st, make(K_NULL), &root);
    } else if (c == 't' && word("true")) {
      attach(st, make(K_TRUE), &root);
    } else if (c == 'f' && word("false")) {
      attach(st, make(K_FALSE), &root);
    } else if ((c == 'N' && word("NaN")) || (c == 'I' && word("Infinity"))) {
      bad("nonfinite");
    } else if (c == '-' && n_ - at_ > 1 && p_[at_ + 1] == 'I' && word("-Infinity")) {
      bad("nonfinite");
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      size_t start = at_;
      bool neg = c == '-';
      if (neg) at_++;
      if (at_ >= n_ || p_[at_] < '0' || p_[at_] > '9') bad("json");
      if (p_[at_] == '0') at_++;
      else
        while (at_ < n_ && p_[at_] >= '0' && p_[at_] <= '9') at_++;
      size_t int_end = at_;
      bool real = false;
      if (at_ + 1 < n_ && p_[at_] == '.' && p_[at_ + 1] >= '0' && p_[at_ + 1] <= '9') {
        at_ += 2;
        while (at_ < n_ && p_[at_] >= '0' && p_[at_] <= '9') at_++;
        real = true;
      }
      if (at_ < n_ && (p_[at_] == 'e' || p_[at_] == 'E')) {
        size_t e = at_ + 1;
        if (e < n_ && (p_[e] == '+' || p_[e] == '-')) e++;
        if (e < n_ && p_[e] >= '0' && p_[e] <= '9') {
          at_ = e;
          while (at_ < n_ && p_[at_] >= '0' && p_[at_] <= '9') at_++;
          real = true;
        }
      }
      uint32_t v;
      if (real) {
        v = make(K_FLOAT);
      } else {
        size_t digits = int_end - start - (neg ? 1 : 0);
        if (digits > BCIR_CS_MAX_DIGITS) bad("digits");  // Python's int conversion limit, a ValueError of its own
        uint64_t mag = 0;
        bool big = false;
        for (size_t k = start + (neg ? 1 : 0); k < int_end; k++) {
          uint64_t d = static_cast<uint64_t>(p_[k] - '0');
          if (mag > (UINT64_MAX - d) / 10) { big = true; break; }
          mag = mag * 10 + d;
        }
        if (!big && (neg ? mag > static_cast<uint64_t>(INT64_MAX) + 1u : mag > static_cast<uint64_t>(INT64_MAX)))
          big = true;
        if (big) {
          v = make(K_BIGINT);  // an integer no int64 holds: past every range the laws admit
        } else {
          v = make(K_INT);
          nodes[v].i = neg ? (mag == static_cast<uint64_t>(INT64_MAX) + 1u ? INT64_MIN : -static_cast<int64_t>(mag))
                           : static_cast<int64_t>(mag);
        }
      }
      attach(st, v, &root);
    } else {
      bad("json");
    }
    if (!done) continue;
    // after a value: a separator, or the end of each container it completes
    for (;;) {
      if (st.empty()) {
        ws();
        if (at_ != n_) bad("json");  // extra data
        return root;
      }
      ws();
      if (at_ >= n_) bad("json");
      Frame &f = st.back();
      if (p_[at_] == ',') {
        at_++;
        if (f.obj) key(f);
        break;
      }
      if (p_[at_] == (f.obj ? '}' : ']')) {
        at_++;
        close(st);
        continue;
      }
      bad("json");
    }
  }
}

// The document's octets, as `read_bounded_text` then `strict_json_loads` take them: its size, its UTF-8, its JSON.
uint32_t read_doc(Json &j, const Diag &d, const uint8_t *text, size_t len, std::string_view label) {
  if (len > BCIR_CS_MAX_BYTES) refuse(d, BCIR_CS_ERR_SIZE, Msg() << label << " exceeds 16777216 bytes");
  for (size_t at = 0; at < len;) {
    size_t l = 0;
    decode(text + at, len - at, &l);
    if (!l) refuse(d, BCIR_CS_ERR_TEXT, Msg() << label << " is not UTF-8");
    at += l;
  }
  return j.parse(text, len);
}

// A member of the object `obj` named `name`, or 0.
uint32_t member(const Json &j, uint32_t obj, std::string_view name) {
  for (uint32_t c = j.nodes[obj].first; c; c = j.nodes[c].next) {
    std::u32string_view k = j.key(c);
    if (k.size() != name.size()) continue;
    bool same = true;
    for (size_t i = 0; i < k.size() && same; i++) same = k[i] == static_cast<unsigned char>(name[i]);
    if (same) return c;
  }
  return 0;
}

// Whether the object `obj` has exactly the fields `names` (its keys are distinct: the JSON layer refused a repeat).
bool exactly(const Json &j, uint32_t obj, const std::string_view *names, size_t n) {
  if (j.nodes[obj].kind != K_OBJ || j.nodes[obj].count != n) return false;
  for (size_t k = 0; k < n; k++)
    if (!member(j, obj, names[k])) return false;
  return true;
}

bool str_is(const Json &j, uint32_t v, std::string_view s) {
  if (j.nodes[v].kind != K_STR) return false;
  std::u32string_view t = j.str(v);
  if (t.size() != s.size()) return false;
  for (size_t i = 0; i < t.size(); i++)
    if (t[i] != static_cast<unsigned char>(s[i])) return false;
  return true;
}

// --- the laws: `_digest`, `_name`, `_integer` -------------------------------------------------------------------------

// `_digest`: 64 lowercase hex digits (or "" where `empty`), copied into out[65].
void digest(const Diag &d, std::string_view pre, const Json &j, uint32_t v, std::string_view field, char out[65],
            bool empty = false) {
  if (empty && j.nodes[v].kind == K_STR && j.nodes[v].s_len == 0) {
    out[0] = 0;
    return;
  }
  bool ok = j.nodes[v].kind == K_STR && j.nodes[v].s_len == 64;
  if (ok) {
    std::u32string_view s = j.str(v);
    for (size_t i = 0; i < 64 && ok; i++) ok = (s[i] >= U'0' && s[i] <= U'9') || (s[i] >= U'a' && s[i] <= U'f');
    if (ok)
      for (size_t i = 0; i < 64; i++) out[i] = static_cast<char>(s[i]);
  }
  if (!ok) refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << field << " must be lowercase SHA-256");
  out[64] = 0;
}

void digest_text(const Diag &d, std::string_view pre, const char *s, std::string_view field, bool empty) {
  size_t n = s ? std::strlen(s) : 0;
  if (empty && n == 0) return;
  bool ok = s && n == 64;
  for (size_t i = 0; i < 64 && ok; i++) ok = (s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f');
  if (!ok) refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << field << " must be lowercase SHA-256");
}

struct Choices {
  const std::string_view *names;
  size_t n;
  std::string_view written;  // `sorted(choices)` as Python writes the list
};

// `_name`: a non-empty string, its UTF-8 at most 4096 octets (a lone surrogate refused there, in the codec's words),
// no control character, and one of `choices` when there are some; its UTF-8 into out[cap].
void name(const Diag &d, std::string_view pre, const Json &j, uint32_t v, std::string_view field, char *out,
          size_t cap, const Choices *choices = nullptr) {
  if (j.nodes[v].kind != K_STR || j.nodes[v].s_len == 0)
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << field << " must be a bounded, control-free string");
  std::u32string_view s = j.str(v);
  for (size_t i = 0; i < s.size(); i++) {
    if (!surrogate(s[i])) continue;
    size_t e = i;
    while (e < s.size() && surrogate(s[e])) e++;
    Msg m;
    if (e - i == 1) {
      char u[8];
      std::snprintf(u, sizeof u, "%04x", static_cast<unsigned>(s[i]));
      m << pre << "'utf-8' codec can't encode character '\\u" << std::string_view(u) << "' in position "
        << static_cast<int64_t>(i) << ": surrogates not allowed";
    } else {
      m << pre << "'utf-8' codec can't encode characters in position " << static_cast<int64_t>(i) << "-"
        << static_cast<int64_t>(e - 1) << ": surrogates not allowed";
    }
    refuse(d, BCIR_CS_ERR_INVALID, m.view());
  }
  size_t octets = 0;
  for (char32_t c : s) octets += utf8_len(c);
  bool control = false;
  for (char32_t c : s) control = control || c < 0x20;
  if (octets > BCIR_CS_MAX_NAME || control)
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << field << " must be a bounded, control-free string");
  if (choices) {
    bool found = false;
    for (size_t k = 0; k < choices->n && !found; k++) found = str_is(j, v, choices->names[k]);
    if (!found) refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << field << " must be one of " << choices->written);
  }
  if (octets + 1 > cap) refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << field << " must be a bounded, control-free string");
  size_t at = 0;
  for (char32_t c : s) at += put_utf8(out + at, c);
  out[at] = 0;
}

int64_t integer(const Diag &d, std::string_view pre, const Json &j, uint32_t v, std::string_view field,
                int64_t minimum, int64_t maximum) {
  if (j.nodes[v].kind != K_INT || j.nodes[v].i < minimum || j.nodes[v].i > maximum)
    refuse(d, BCIR_CS_ERR_INVALID,
           Msg() << pre << field << " must be an integer in [" << minimum << ", " << maximum << "]");
  return j.nodes[v].i;
}

// --- canonical JSON ---------------------------------------------------------------------------------------------------

void put(Text &t, std::string_view s) { t.insert(t.end(), s.begin(), s.end()); }

void put_int(Text &t, int64_t v) {
  char b[24];
  int n = std::snprintf(b, sizeof b, "%lld", static_cast<long long>(v));
  t.insert(t.end(), b, b + n);
}

void put_u4(Text &t, uint32_t unit) {
  static constexpr char hexd[] = "0123456789abcdef";
  char b[6] = {'\\', 'u', hexd[(unit >> 12) & 15], hexd[(unit >> 8) & 15], hexd[(unit >> 4) & 15], hexd[unit & 15]};
  t.insert(t.end(), b, b + 6);
}

// A string as `json.dumps` writes it with `ensure_ascii`: \" and \\, the five short escapes, every other code point
// outside printable ASCII as \uXXXX in lowercase hex, one past the BMP as its surrogate pair. `s` is UTF-8 of scalars.
void put_str(Text &t, const char *s) {
  const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
  size_t n = std::strlen(s);
  t.push_back('"');
  for (size_t at = 0; at < n;) {
    size_t len = 0;
    uint32_t cp = decode(p + at, n - at, &len);
    at += len ? len : 1;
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
    if (cp >= 0x20 && cp <= 0x7E) t.push_back(static_cast<char>(cp));
    else if (cp < 0x10000) put_u4(t, cp);
    else {
      uint32_t v = cp - 0x10000;
      put_u4(t, 0xD800 + (v >> 10));
      put_u4(t, 0xDC00 + (v & 0x3FF));
    }
  }
  t.push_back('"');
}

void field(Text &t, std::string_view key, bool first) {
  if (!first) t.push_back(',');
  t.push_back('"');
  put(t, key);
  put(t, "\":");
}

constexpr std::string_view kManifestSchema = "bcir.context_shard.v1";
constexpr std::string_view kCatalogSchema = "bcir.context_shard_catalog.v1";
constexpr std::string_view kActivationSchema = "bcir.context_shard_activation.v1";

// `ContextShardManifest.to_json`: its fields' names sorted.
void manifest_text(Text &t, const bcir_cs_manifest &m) {
  t.push_back('{');
  field(t, "base_model_sha256", true); put_str(t, m.base_model_sha256);
  field(t, "certificate_sha256", false); put_str(t, m.certificate_sha256);
  field(t, "classification", false); put_str(t, m.classification);
  field(t, "generation", false); put_int(t, m.generation);
  field(t, "lora_rank", false); put_int(t, m.lora_rank);
  field(t, "payload_bytes", false); put_int(t, m.payload_bytes);
  field(t, "payload_sha256", false); put_str(t, m.payload_sha256);
  field(t, "provenance_sha256", false); put_str(t, m.provenance_sha256);
  field(t, "schema", false); put(t, "\""); put(t, kManifestSchema); put(t, "\"");
  field(t, "selector_sha256", false); put_str(t, m.selector_sha256);
  field(t, "shard_kind", false); put_str(t, m.shard_kind);
  field(t, "source_revision", false); put_str(t, m.source_revision);
  field(t, "target_hardware_sha256", false); put_str(t, m.target_hardware_sha256);
  field(t, "tensor_format", false); put_str(t, m.tensor_format);
  t.push_back('}');
}

void catalog_text(Text &t, const bcir_cs_catalog &c) {
  t.push_back('{');
  field(t, "base_model_sha256", true); put_str(t, c.base_model_sha256);
  field(t, "entries", false);
  t.push_back('[');
  for (size_t k = 0; k < c.n_entries; k++) {
    if (k) t.push_back(',');
    t.push_back('{');
    field(t, "priority", true); put_int(t, c.entries[k].priority);
    field(t, "selector_sha256", false); put_str(t, c.entries[k].selector_sha256);
    field(t, "shard_sha256", false); put_str(t, c.entries[k].shard_sha256);
    t.push_back('}');
  }
  t.push_back(']');
  field(t, "generation", false); put_int(t, c.generation);
  field(t, "schema", false); put(t, "\""); put(t, kCatalogSchema); put(t, "\"");
  field(t, "target_hardware_sha256", false); put_str(t, c.target_hardware_sha256);
  t.push_back('}');
}

void activation_text(Text &t, const bcir_cs_activation &a) {
  t.push_back('{');
  field(t, "activation_generation", true); put_int(t, a.activation_generation);
  field(t, "catalog_sha256", false); put_str(t, a.catalog_sha256);
  field(t, "previous_shard_sha256", false); put_str(t, a.previous_shard_sha256);
  field(t, "rollback_token_sha256", false); put_str(t, a.rollback_token_sha256);
  field(t, "schema", false); put(t, "\""); put(t, kActivationSchema); put(t, "\"");
  field(t, "selector_sha256", false); put_str(t, a.selector_sha256);
  field(t, "shard_sha256", false); put_str(t, a.shard_sha256);
  t.push_back('}');
}

void hex_of(const Text &t, char out[65]) {
  uint8_t h[32];
  bcir_sha256_digest(reinterpret_cast<const uint8_t *>(t.data()), t.size(), h);
  static constexpr char hexd[] = "0123456789abcdef";
  for (int k = 0; k < 32; k++) {
    out[2 * k] = hexd[h[k] >> 4];
    out[2 * k + 1] = hexd[h[k] & 15];
  }
  out[64] = 0;
}

bcir_cs_status emit(const Text &t, char *buf, size_t cap, size_t *len) {
  if (len) *len = t.size();
  if (!buf || cap < t.size() + 1) return BCIR_CS_ERR_CAPACITY;
  std::memcpy(buf, t.data(), t.size());
  buf[t.size()] = 0;
  return BCIR_CS_OK;
}

// --- the manifest ---------------------------------------------------------------------------------------------------

constexpr std::string_view kKinds[] = {"bcirq8", "q8-table", "lora", "weight-delta", "execution-plan"};
constexpr std::string_view kFormats[] = {"bcirq8-v1", "bcir-q8-table", "safetensors", "bcir-streampack"};
constexpr std::string_view kClasses[] = {"exact", "quantized", "approximate"};
constexpr Choices kKindChoices{kKinds, 5, "['bcirq8', 'execution-plan', 'lora', 'q8-table', 'weight-delta']"};
constexpr Choices kFormatChoices{kFormats, 4, "['bcir-q8-table', 'bcir-streampack', 'bcirq8-v1', 'safetensors']"};
constexpr Choices kClassChoices{kClasses, 3, "['approximate', 'exact', 'quantized']"};

constexpr std::string_view kManifestFields[] = {
    "schema",          "shard_kind",        "tensor_format",          "classification",  "payload_sha256",
    "payload_bytes",   "base_model_sha256", "target_hardware_sha256", "selector_sha256", "provenance_sha256",
    "certificate_sha256", "source_revision", "generation",            "lora_rank"};

void read_manifest(Mem *mem, const Diag &d, const uint8_t *text, size_t len, bcir_cs_manifest &m) {
  Json j(mem, d);
  uint32_t root = read_doc(j, d, text, len, "context-shard manifest");
  if (!exactly(j, root, kManifestFields, 14))
    refuse(d, BCIR_CS_ERR_FIELDS, "context-shard manifest has missing or unknown fields");
  constexpr std::string_view pre = "malformed context-shard manifest: ";
  std::memset(&m, 0, sizeof m);
  if (!str_is(j, member(j, root, "schema"), kManifestSchema))
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "unsupported context-shard schema");
  name(d, pre, j, member(j, root, "shard_kind"), "context shard kind", m.shard_kind, sizeof m.shard_kind,
       &kKindChoices);
  name(d, pre, j, member(j, root, "tensor_format"), "context shard tensor_format", m.tensor_format,
       sizeof m.tensor_format, &kFormatChoices);
  name(d, pre, j, member(j, root, "classification"), "context shard classification", m.classification,
       sizeof m.classification, &kClassChoices);
  digest(d, pre, j, member(j, root, "payload_sha256"), "context shard payload_sha256", m.payload_sha256);
  digest(d, pre, j, member(j, root, "base_model_sha256"), "context shard base_model_sha256", m.base_model_sha256);
  digest(d, pre, j, member(j, root, "target_hardware_sha256"), "context shard target_hardware_sha256",
         m.target_hardware_sha256);
  digest(d, pre, j, member(j, root, "selector_sha256"), "context shard selector_sha256", m.selector_sha256);
  digest(d, pre, j, member(j, root, "provenance_sha256"), "context shard provenance_sha256", m.provenance_sha256);
  digest(d, pre, j, member(j, root, "certificate_sha256"), "context shard certificate_sha256", m.certificate_sha256);
  m.payload_bytes = integer(d, pre, j, member(j, root, "payload_bytes"), "context shard payload_bytes", 1,
                            static_cast<int64_t>(BCIR_CS_MAX_PAYLOAD));
  name(d, pre, j, member(j, root, "source_revision"), "context shard source_revision", m.source_revision,
       sizeof m.source_revision);
  m.generation = integer(d, pre, j, member(j, root, "generation"), "context shard generation", 1, kMaxInt);
  m.lora_rank = integer(d, pre, j, member(j, root, "lora_rank"), "context shard lora_rank", 0, int64_t{1} << 20);
  // the kind's format, its rank, its classification
  std::string_view kind = m.shard_kind;
  std::string_view expected = kind == "bcirq8"     ? "bcirq8-v1"
                              : kind == "q8-table" ? "bcir-q8-table"
                              : kind == "lora" || kind == "weight-delta" ? "safetensors"
                                                                        : "bcir-streampack";
  if (std::string_view(m.tensor_format) != expected)
    refuse(d, BCIR_CS_ERR_INVALID,
           Msg() << pre << "context shard '" << kind << "' requires tensor_format '" << expected << "'");
  if ((kind == "lora") != (m.lora_rank > 0))
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "only LoRA context shards carry a positive lora_rank");
  std::string_view cls = m.classification;
  if (kind == "bcirq8" && cls != "quantized")
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "BCIRQ8 context shards must be classified as quantized");
  if ((kind == "q8-table" || kind == "execution-plan") && cls != "exact")
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "Q8-table and execution-plan context shards must be exact");
}

// --- the catalog ----------------------------------------------------------------------------------------------------

constexpr std::string_view kCatalogFields[] = {"schema", "base_model_sha256", "target_hardware_sha256", "generation",
                                               "entries"};

// The canonical order's key: (selector, -priority, shard).
int order(const bcir_cs_entry &a, const bcir_cs_entry &b) {
  int s = std::strcmp(a.selector_sha256, b.selector_sha256);
  if (s) return s;
  if (a.priority != b.priority) return a.priority > b.priority ? -1 : 1;
  return std::strcmp(a.shard_sha256, b.shard_sha256);
}

// The entries come from `a`, once their number is known, into *owned: the caller returns them on a refusal.
void read_catalog(Mem *mem, const Diag &d, const uint8_t *text, size_t len, const bcir_host_allocator *a,
                  bcir_cs_entry **owned, bcir_cs_catalog &c) {
  Json j(mem, d);
  uint32_t root = read_doc(j, d, text, len, "context-shard catalog");
  uint32_t ev = j.nodes[root].kind == K_OBJ ? member(j, root, "entries") : 0;
  if (!exactly(j, root, kCatalogFields, 5) || j.nodes[ev].kind != K_ARR || j.nodes[ev].count == 0 ||
      j.nodes[ev].count > BCIR_CS_MAX_ENTRIES)
    refuse(d, BCIR_CS_ERR_FIELDS, "context-shard catalog has missing, unknown, or unbounded fields");
  size_t needed = j.nodes[ev].count;
  bcir_cs_entry *entries = static_cast<bcir_cs_entry *>(bcir_host_allocate(a, needed * sizeof(bcir_cs_entry)));
  if (!entries) throw Fail{BCIR_CS_ERR_NOMEM};
  *owned = entries;
  std::memset(entries, 0, needed * sizeof *entries);
  constexpr std::string_view pre = "malformed context-shard catalog: ";
  std::memset(&c, 0, sizeof c);
  // each entry, as `ContextShardEntry(**row)` takes it: a mapping of its own fields only, then its laws
  constexpr std::string_view kEntryFields[] = {"selector_sha256", "shard_sha256", "priority"};
  size_t k = 0;
  for (uint32_t row = j.nodes[ev].first; row; row = j.nodes[row].next, k++) {
    if (j.nodes[row].kind != K_OBJ)
      refuse(d, BCIR_CS_ERR_ENTRY, Msg() << pre << "ContextShardEntry() argument after ** must be a mapping");
    for (uint32_t f = j.nodes[row].first; f; f = j.nodes[f].next) {
      bool known = false;
      for (std::string_view n : kEntryFields) {
        std::u32string_view key = j.key(f);
        bool same = key.size() == n.size();
        for (size_t i = 0; i < key.size() && same; i++) same = key[i] == static_cast<unsigned char>(n[i]);
        known = known || same;
      }
      if (!known)
        refuse(d, BCIR_CS_ERR_ENTRY, Msg() << pre << "ContextShardEntry() got an unexpected keyword argument");
    }
    uint32_t sel = member(j, row, "selector_sha256"), shard = member(j, row, "shard_sha256");
    if (!sel || !shard)
      refuse(d, BCIR_CS_ERR_ENTRY, Msg() << pre << "ContextShardEntry() missing a required argument");
    bcir_cs_entry &e = entries[k];
    digest(d, pre, j, sel, "context entry selector_sha256", e.selector_sha256);
    digest(d, pre, j, shard, "context entry shard_sha256", e.shard_sha256);
    uint32_t pri = member(j, row, "priority");
    e.priority = pri ? static_cast<int32_t>(integer(d, pre, j, pri, "context entry priority", 0, 255)) : 0;
  }
  if (!str_is(j, member(j, root, "schema"), kCatalogSchema))
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "unsupported context-shard catalog schema");
  digest(d, pre, j, member(j, root, "base_model_sha256"), "context catalog base_model_sha256", c.base_model_sha256);
  digest(d, pre, j, member(j, root, "target_hardware_sha256"), "context catalog target_hardware_sha256",
         c.target_hardware_sha256);
  c.generation = integer(d, pre, j, member(j, root, "generation"), "context catalog generation", 1, kMaxInt);
  for (size_t i = 0; i + 1 < k; i++)
    if (order(entries[i], entries[i + 1]) > 0)
      refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "context catalog entries must use canonical selector/priority order");
  std::pmr::unordered_set<std::string_view> pairs(mem);
  pvec<char> keys(128 * k, mem);
  for (size_t i = 0; i < k; i++) {
    std::memcpy(keys.data() + 128 * i, entries[i].selector_sha256, 64);
    std::memcpy(keys.data() + 128 * i + 64, entries[i].shard_sha256, 64);
    if (!pairs.insert(std::string_view(keys.data() + 128 * i, 128)).second)
      refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "context catalog contains a duplicate selector/shard entry");
  }
  c.n_entries = k;
  c.entries = entries;
}

// --- the activation -------------------------------------------------------------------------------------------------

constexpr std::string_view kActivationFields[] = {"schema",       "catalog_sha256",        "selector_sha256",
                                                  "shard_sha256", "previous_shard_sha256", "activation_generation",
                                                  "rollback_token_sha256"};

void read_activation(Mem *mem, const Diag &d, const uint8_t *text, size_t len, bcir_cs_activation &a) {
  Json j(mem, d);
  uint32_t root = read_doc(j, d, text, len, "context-shard activation");
  if (!exactly(j, root, kActivationFields, 7))
    refuse(d, BCIR_CS_ERR_FIELDS, "context-shard activation has missing or unknown fields");
  constexpr std::string_view pre = "malformed context-shard activation: ";
  std::memset(&a, 0, sizeof a);
  if (!str_is(j, member(j, root, "schema"), kActivationSchema))
    refuse(d, BCIR_CS_ERR_INVALID, Msg() << pre << "unsupported context-shard activation schema");
  digest(d, pre, j, member(j, root, "catalog_sha256"), "activation catalog_sha256", a.catalog_sha256);
  digest(d, pre, j, member(j, root, "selector_sha256"), "activation selector_sha256", a.selector_sha256);
  digest(d, pre, j, member(j, root, "shard_sha256"), "activation shard_sha256", a.shard_sha256);
  digest(d, pre, j, member(j, root, "previous_shard_sha256"), "activation previous_shard_sha256",
         a.previous_shard_sha256, true);
  a.activation_generation =
      integer(d, pre, j, member(j, root, "activation_generation"), "activation generation", 1, kMaxInt);
  digest(d, pre, j, member(j, root, "rollback_token_sha256"), "activation rollback_token_sha256",
         a.rollback_token_sha256);
}

size_t resolve(const Diag &d, const bcir_cs_catalog &c, const char *selector) {
  digest_text(d, "", selector, "context selector", false);
  for (size_t k = 0; k < c.n_entries; k++)
    if (std::strcmp(c.entries[k].selector_sha256, selector) == 0) return k;
  refuse(d, BCIR_CS_ERR_LOOKUP, Msg() << "no context shard for selector " << std::string_view(selector));
}

template <class F>
bcir_cs_status guarded(char *diag, size_t dn, F &&f) noexcept {
  if (diag && dn) diag[0] = 0;
  try {
    return f(Diag{diag, dn});
  } catch (const Fail &e) {
    return e.status;
  } catch (const std::bad_alloc &) {
    return BCIR_CS_ERR_NOMEM;
  } catch (...) {
    return BCIR_CS_ERR_NOMEM;
  }
}

}  // namespace

extern "C" {

bcir_cs_status bcir_cs_manifest_read(const uint8_t *text, size_t len, const bcir_host_allocator *allocator,
                                     bcir_cs_manifest *out, char *diag, size_t diag_cap) {
  if (!out || (!text && len)) return BCIR_CS_ERR_ARG;
  std::memset(out, 0, sizeof *out);  // a refusal leaves it zeroed, never half-written
  return guarded(diag, diag_cap, [&](const Diag &d) {
    host_resource up(allocator);
    phase_arena arena(&up);
    bcir_cs_manifest m;
    read_manifest(&arena, d, text ? text : reinterpret_cast<const uint8_t *>(""), len, m);
    *out = m;
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_catalog_read(const uint8_t *text, size_t len, const bcir_host_allocator *allocator,
                                    bcir_cs_catalog *out, char *diag, size_t diag_cap) {
  if (!out || (!text && len)) return BCIR_CS_ERR_ARG;
  std::memset(out, 0, sizeof *out);
  const bcir_host_allocator host = bcir_host_allocator_or_default(allocator);
  const bcir_host_allocator *a = &host;
  bcir_cs_entry *entries = nullptr;
  bcir_cs_status s = guarded(diag, diag_cap, [&](const Diag &d) {
    host_resource up(allocator);
    phase_arena arena(&up);
    const uint8_t *t = text ? text : reinterpret_cast<const uint8_t *>("");
    bcir_cs_catalog c;
    read_catalog(&arena, d, t, len, a, &entries, c);
    *out = c;
    return BCIR_CS_OK;
  });
  if (s != BCIR_CS_OK && entries) bcir_host_deallocate(a, entries);
  return s;
}

void bcir_cs_catalog_free(const bcir_host_allocator *allocator, bcir_cs_catalog *catalog) {
  if (!catalog) return;
  const bcir_host_allocator host = bcir_host_allocator_or_default(allocator);
  if (catalog->entries) bcir_host_deallocate(&host, catalog->entries);
  catalog->entries = nullptr;
  catalog->n_entries = 0;
}

bcir_cs_status bcir_cs_activation_read(const uint8_t *text, size_t len, const bcir_host_allocator *allocator,
                                       bcir_cs_activation *out, char *diag, size_t diag_cap) {
  if (!out || (!text && len)) return BCIR_CS_ERR_ARG;
  std::memset(out, 0, sizeof *out);  // a refusal leaves it zeroed, never half-written
  return guarded(diag, diag_cap, [&](const Diag &d) {
    host_resource up(allocator);
    phase_arena arena(&up);
    bcir_cs_activation a;
    read_activation(&arena, d, text ? text : reinterpret_cast<const uint8_t *>(""), len, a);
    *out = a;
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_manifest_json(const bcir_cs_manifest *m, const bcir_host_allocator *allocator, char *buf,
                                     size_t cap, size_t *len) {
  if (!m) return BCIR_CS_ERR_ARG;
  return guarded(nullptr, 0, [&](const Diag &) {
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    manifest_text(t, *m);
    return emit(t, buf, cap, len);
  });
}

bcir_cs_status bcir_cs_manifest_digest(const bcir_cs_manifest *m, const bcir_host_allocator *allocator, char hex[65]) {
  if (!m || !hex) return BCIR_CS_ERR_ARG;
  return guarded(nullptr, 0, [&](const Diag &) {
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    manifest_text(t, *m);
    hex_of(t, hex);
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_catalog_json(const bcir_cs_catalog *c, const bcir_host_allocator *allocator, char *buf,
                                    size_t cap, size_t *len) {
  if (!c || (!c->entries && c->n_entries)) return BCIR_CS_ERR_ARG;
  return guarded(nullptr, 0, [&](const Diag &) {
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    catalog_text(t, *c);
    return emit(t, buf, cap, len);
  });
}

bcir_cs_status bcir_cs_catalog_digest(const bcir_cs_catalog *c, const bcir_host_allocator *allocator, char hex[65]) {
  if (!c || !hex || (!c->entries && c->n_entries)) return BCIR_CS_ERR_ARG;
  return guarded(nullptr, 0, [&](const Diag &) {
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    catalog_text(t, *c);
    hex_of(t, hex);
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_activation_json(const bcir_cs_activation *a, const bcir_host_allocator *allocator, char *buf,
                                       size_t cap, size_t *len) {
  if (!a) return BCIR_CS_ERR_ARG;
  return guarded(nullptr, 0, [&](const Diag &) {
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    activation_text(t, *a);
    return emit(t, buf, cap, len);
  });
}

bcir_cs_status bcir_cs_activation_digest(const bcir_cs_activation *a, const bcir_host_allocator *allocator,
                                         char hex[65]) {
  if (!a || !hex) return BCIR_CS_ERR_ARG;
  return guarded(nullptr, 0, [&](const Diag &) {
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    activation_text(t, *a);  // the oracle's digest: `_sha(json.loads(to_json()))`, the same octets
    hex_of(t, hex);
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_resolve(const bcir_cs_catalog *c, const char *selector, size_t *index, char *diag,
                               size_t diag_cap) {
  if (!c || !index || (!c->entries && c->n_entries)) return BCIR_CS_ERR_ARG;
  return guarded(diag, diag_cap, [&](const Diag &d) {
    *index = resolve(d, *c, selector);
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_certify(const bcir_cs_catalog *c, const bcir_cs_manifest *m, const char *selector,
                               const char *current, int64_t activation_generation, int quiescent,
                               const bcir_host_allocator *allocator, bcir_cs_activation *out, char *diag,
                               size_t diag_cap) {
  if (!c || !m || !out || (!c->entries && c->n_entries)) return BCIR_CS_ERR_ARG;
  return guarded(diag, diag_cap, [&](const Diag &d) {
    if (quiescent != 1)
      refuse(d, BCIR_CS_ERR_INVALID, "context-shard activation requires a quiescent generation boundary");
    const char *cur = current ? current : "";
    digest_text(d, "", cur, "current context shard", true);
    if (activation_generation < 1)
      refuse(d, BCIR_CS_ERR_INVALID,
             Msg() << "activation generation must be an integer in [1, " << kMaxInt << "]");
    // minted against `activation_generation - 1`: stale once the catalog's generation is past it (`is_stale`)
    if (activation_generation - 1 < c->generation)
      refuse(d, BCIR_CS_ERR_INVALID, "activation generation must advance beyond the catalog generation");
    if (std::strcmp(m->base_model_sha256, c->base_model_sha256) != 0 ||
        std::strcmp(m->target_hardware_sha256, c->target_hardware_sha256) != 0)
      refuse(d, BCIR_CS_ERR_INVALID, "context shard is not bound to the catalog model/hardware");
    if (m->generation > c->generation)
      refuse(d, BCIR_CS_ERR_INVALID, "context shard was authored after the catalog generation");
    size_t k = resolve(d, *c, selector);
    host_resource up(allocator);
    phase_arena arena(&up);
    Text t(&arena);
    char shard[65], catalog[65];
    manifest_text(t, *m);
    hex_of(t, shard);
    if (std::strcmp(c->entries[k].shard_sha256, shard) != 0 ||
        std::strcmp(c->entries[k].selector_sha256, m->selector_sha256) != 0)
      refuse(d, BCIR_CS_ERR_INVALID, "context catalog selection does not match the shard manifest");
    t.clear();
    catalog_text(t, *c);
    hex_of(t, catalog);
    // the rollback token: SHA-256 of {"catalog", "generation", "next", "previous", "selector"}, keys sorted
    t.clear();
    t.push_back('{');
    field(t, "catalog", true); put_str(t, catalog);
    field(t, "generation", false); put_int(t, activation_generation);
    field(t, "next", false); put_str(t, shard);
    field(t, "previous", false); put_str(t, cur);
    field(t, "selector", false); put_str(t, selector);
    t.push_back('}');
    bcir_cs_activation a;
    std::memset(&a, 0, sizeof a);
    std::memcpy(a.catalog_sha256, catalog, 65);
    std::memcpy(a.selector_sha256, selector, 64);
    std::memcpy(a.shard_sha256, shard, 65);
    std::memcpy(a.previous_shard_sha256, cur, std::strlen(cur) + 1);
    a.activation_generation = activation_generation;
    hex_of(t, a.rollback_token_sha256);
    *out = a;
    return BCIR_CS_OK;
  });
}

bcir_cs_status bcir_cs_verify_payload(const bcir_cs_manifest *m, const char *path, const bcir_host_allocator *allocator,
                                      char *diag, size_t diag_cap) {
  if (!m || !path) return BCIR_CS_ERR_ARG;
  std::FILE *f = nullptr;
  bcir_cs_status s = guarded(diag, diag_cap, [&](const Diag &d) {
    static constexpr size_t kBlock = 1u << 20;
    host_resource up(allocator);
    pvec<uint8_t> block(kBlock, &up);  // before the file is opened: a refused allocation leaves nothing open
    errno = 0;
    f = std::fopen(path, "rb");
    if (!f) refuse(d, BCIR_CS_ERR_PAYLOAD, os_error(errno) << ": '" << std::string_view(path) << "'");
    bcir_sha256 h;
    bcir_sha256_init(&h);
    uint64_t count = 0;
    bool larger = false;
    int unreadable = 0;
    for (;;) {
      errno = 0;
      size_t got = std::fread(block.data(), 1, kBlock, f);
      if (got == 0) {
        if (std::ferror(f)) unreadable = errno ? errno : EIO;
        break;
      }
      count += got;
      if (count > static_cast<uint64_t>(m->payload_bytes)) {
        larger = true;
        break;
      }
      bcir_sha256_update(&h, block.data(), got);
    }
    std::fclose(f);
    f = nullptr;
    // A directory opens under C's `fopen` and fails its first read; Python's `open` refuses it, naming the path.
    if (unreadable == EISDIR && count == 0)
      refuse(d, BCIR_CS_ERR_PAYLOAD, os_error(unreadable) << ": '" << std::string_view(path) << "'");
    if (unreadable) refuse(d, BCIR_CS_ERR_PAYLOAD, os_error(unreadable));
    if (larger) refuse(d, BCIR_CS_ERR_PAYLOAD, "context-shard payload is larger than its manifest");
    uint8_t out[32];
    bcir_sha256_final(&h, out);
    static constexpr char hexd[] = "0123456789abcdef";
    char hex[65];
    for (int k = 0; k < 32; k++) {
      hex[2 * k] = hexd[out[k] >> 4];
      hex[2 * k + 1] = hexd[out[k] & 15];
    }
    hex[64] = 0;
    if (count != static_cast<uint64_t>(m->payload_bytes) || std::strcmp(hex, m->payload_sha256) != 0)
      refuse(d, BCIR_CS_ERR_PAYLOAD, "context-shard payload size or SHA-256 does not match its manifest");
    return BCIR_CS_OK;
  });
  if (f) std::fclose(f);  // a refusal past the open: larger than the manifest (closed above) never reaches here
  return s;
}

}  // extern "C"
