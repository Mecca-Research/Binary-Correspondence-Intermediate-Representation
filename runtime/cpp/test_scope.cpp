//===- test_scope.cpp - ExecutionScopeV1's contracts, and its text driver ----------------------------------------===//
//
// PORT-6 (bcir_scope.h). With no argument: the contracts -- the oracle's own canonical octets and digests pinned, the
// written form's order, every refusal (and which one a value with two faults meets first), the forest the ABI takes,
// the class ladder's reasons, the gap's correctly rounded division, determinism and every allocation refused in turn.
// With FILE: each line of FILE is one case, answered on one line in the words of bcir/tests/test_cpp_scope.py, which
// holds them to the oracle's `bcir/kbcir/scope.py`.
//===----------------------------------------------------------------------===//
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "bcir_scope.h"
#include "bcir_sha256.h"

namespace {

int failures = 0;
#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                                   \
    }                                                                               \
  } while (0)

// --- building scopes ------------------------------------------------------------------------------------------------

// A value as a tree; `flat` lays it out as the ABI's forest, each container's children contiguous.
struct V {
  int32_t kind = BCIR_SC_NULL;
  std::string text;
  std::vector<V> kids;  // a MAP's are key, value, key, value, ...
};
V null_() { return V{}; }
V boolean(bool b) { return V{b ? BCIR_SC_TRUE : BCIR_SC_FALSE, "", {}}; }
V integer(const std::string &t) { return V{BCIR_SC_INTEGER, t, {}}; }
V str(const std::string &t) { return V{BCIR_SC_STRING, t, {}}; }
V bytes(const std::string &t) { return V{BCIR_SC_BYTES, t, {}}; }
V list(std::vector<V> k) { return V{BCIR_SC_LIST, "", std::move(k)}; }
V set(std::vector<V> k) { return V{BCIR_SC_SET, "", std::move(k)}; }
V map(std::vector<std::pair<V, V>> pairs) {
  V m{BCIR_SC_MAP, "", {}};
  for (auto &p : pairs) {
    m.kids.push_back(p.first);
    m.kids.push_back(p.second);
  }
  return m;
}
V undeclared() { return str("<undeclared>"); }

struct Scope {
  std::string version = "ExecutionScopeV1";
  std::vector<bcir_sc_node> nodes;
  std::vector<std::string> texts;  // own the octets the nodes point at
  bcir_sc_scope s{};

  Scope(const Scope &) = delete;  // the nodes point into this object's own texts
  Scope &operator=(const Scope &) = delete;
  explicit Scope(const V (&c)[BCIR_SC_COMPONENTS]) {
    std::deque<std::pair<const V *, size_t>> todo;
    texts.reserve(4096);
    for (int k = 0; k < BCIR_SC_COMPONENTS; k++) {
      s.component[k] = nodes.size();
      nodes.push_back({});
      todo.push_back({&c[k], s.component[k]});
    }
    while (!todo.empty()) {
      auto [v, at] = todo.front();
      todo.pop_front();
      texts.push_back(v->text);
      bcir_sc_node n{v->kind, nullptr, v->text.size(), nodes.size(), v->kind == BCIR_SC_MAP ? v->kids.size() / 2
                                                                                            : v->kids.size()};
      nodes[at] = n;
      for (const V &kid : v->kids) {
        todo.push_back({&kid, nodes.size()});
        nodes.push_back({});
      }
    }
    for (size_t k = 0; k < nodes.size(); k++) nodes[k].text = texts[k].empty() ? nullptr : texts[k].data();
    bind();
  }
  // The text pointers above follow node order: `texts[k]` was pushed when node k was laid out, in the same order.
  void bind() {
    s.version = version.empty() ? nullptr : version.data();
    s.version_length = version.size();
    s.nodes = nodes.data();
    s.node_count = nodes.size();
  }
};

// Every component undeclared but one.
Scope with(int component, const V &value) {
  V c[BCIR_SC_COMPONENTS];
  for (auto &x : c) x = undeclared();
  c[component] = value;
  return Scope(c);
}

std::string canonical(const bcir_sc_scope &s, bcir_sc_status *status = nullptr) {
  size_t n = 0;
  bcir_sc_status st = bcir_sc_canonical(&s, nullptr, nullptr, 0, &n);
  if (st == BCIR_SC_ERR_CAPACITY) {
    std::string out(n, '\0');
    st = bcir_sc_canonical(&s, nullptr, out.data(), out.size(), &n);
    if (status) *status = st;
    return st == BCIR_SC_OK ? out : std::string();
  }
  if (status) *status = st;
  return std::string();
}
bcir_sc_status refusal(const bcir_sc_scope &s) {
  bcir_sc_status st = BCIR_SC_OK;
  canonical(s, &st);
  return st;
}

std::string hex(const uint8_t *p, size_t n) {
  static const char d[] = "0123456789abcdef";
  std::string out;
  for (size_t k = 0; k < n; k++) {
    out.push_back(d[p[k] >> 4]);
    out.push_back(d[p[k] & 15]);
  }
  return out;
}
std::string digest_hex(const bcir_sc_scope &s) {
  uint8_t d[32];
  return bcir_sc_digest(&s, nullptr, d) == BCIR_SC_OK ? hex(d, 32) : std::string("refused");
}

// --- the oracle's octets --------------------------------------------------------------------------------------------

constexpr const char *kEmpty =
    "{\"components\":{\"A\":\"<undeclared>\",\"B\":\"<undeclared>\",\"G\":\"<undeclared>\",\"H\":\"<undeclared>\","
    "\"M\":\"<undeclared>\",\"O\":\"<undeclared>\",\"P\":\"<undeclared>\",\"Theta\":\"<undeclared>\","
    "\"U\":\"<undeclared>\",\"W\":\"<undeclared>\"},\"version\":\"ExecutionScopeV1\"}";

void test_the_oracles_octets_and_digests() {
  V c[BCIR_SC_COMPONENTS];
  for (auto &x : c) x = undeclared();
  Scope empty(c);
  CHECK(canonical(empty.s) == kEmpty);
  CHECK(digest_hex(empty.s) == "7bca22ec8b37097fb50f24ca2738280c42e1c9b3040d3b5ec9d014e38f026185");

  // {"b": [1, -2, "x\n\"\\\u00e9\U0001f600\x7f\x01", b"\x00\xff", None, True, False], "a": {3, "q"}} as W
  V w = map({{str("b"), list({integer("1"), integer("-2"), str("x\n\"\\\xc3\xa9\xf0\x9f\x98\x80\x7f\x01"),
                               bytes(std::string("\x00\xff", 2)), null_(), boolean(true), boolean(false)})},
             {str("a"), set({integer("3"), str("q")})}});
  Scope s = with(BCIR_SC_W, w);
  const std::string want =
      "{\"components\":{\"A\":\"<undeclared>\",\"B\":\"<undeclared>\",\"G\":\"<undeclared>\",\"H\":\"<undeclared>\","
      "\"M\":\"<undeclared>\",\"O\":\"<undeclared>\",\"P\":\"<undeclared>\",\"Theta\":\"<undeclared>\","
      "\"U\":\"<undeclared>\",\"W\":{\"a\":{\"__set__\":[\"q\",3]},\"b\":[1,-2,"
      "\"x\\n\\\"\\\\\\u00e9\\ud83d\\ude00\\u007f\\u0001\",{\"__bytes__\":\"00ff\"},null,true,false]}},"
      "\"version\":\"ExecutionScopeV1\"}";
  CHECK(canonical(s.s) == want);
  CHECK(digest_hex(s.s) == "9c62572f2e82b0b7b8607e4f7e6eee16e576731ece4d3f3c03bdaad923db460a");
  uint8_t d[32];
  CHECK(bcir_sc_component_digest(&s.s, BCIR_SC_W, nullptr, d) == BCIR_SC_OK &&
        hex(d, 32) == "71c2fb6fa2b9e651c4437ec638dabc77ff08756db23c035a7dba5c650a7d912a");
  CHECK(bcir_sc_component_digest(&s.s, BCIR_SC_P, nullptr, d) == BCIR_SC_OK &&
        hex(d, 32) == "b67333a051f711fa04ff542adc236e6c5d46952281df06cd208f32e90165353d");

  // S is SHA-256 over the canonical octets
  std::string text = canonical(s.s);
  uint8_t again[32];
  bcir_sha256_digest(reinterpret_cast<const uint8_t *>(text.data()), text.size(), again);
  CHECK(bcir_sc_digest(&s.s, nullptr, d) == BCIR_SC_OK && std::memcmp(d, again, 32) == 0);
}

// --- the written form's order ---------------------------------------------------------------------------------------

void test_the_written_order() {
  // a mapping in its keys' code points, whatever the caller's order; one past the BMP after one inside it
  CHECK(canonical(with(BCIR_SC_W, map({{str("b"), integer("1")}, {str("a"), integer("2")}})).s) ==
        canonical(with(BCIR_SC_W, map({{str("a"), integer("2")}, {str("b"), integer("1")}})).s));
  std::string order = canonical(with(BCIR_SC_W, map({{str("\xf0\x9f\x98\x80"), integer("1")},
                                                     {str("\xef\xbf\xbd"), integer("2")}})).s);
  CHECK(order.find("{\"\\ufffd\":2,\"\\ud83d\\ude00\":1}") != std::string::npos);
  // a set in its members' written order: 5 before [1,2] ("5" < "["), "a" before "b'x", "10" before "9"
  CHECK(canonical(with(BCIR_SC_A, set({list({integer("1"), integer("2")}), integer("5")})).s)
            .find("{\"__set__\":[5,[1,2]]}") != std::string::npos);
  CHECK(canonical(with(BCIR_SC_A, set({str("b'x"), str("a")})).s).find("[\"a\",\"b'x\"]") != std::string::npos);
  CHECK(canonical(with(BCIR_SC_A, set({integer("9"), integer("10")})).s).find("[10,9]") != std::string::npos);
  // a set's order is the members', not the caller's
  CHECK(canonical(with(BCIR_SC_A, set({str("x"), null_(), boolean(true), bytes("a")})).s) ==
        canonical(with(BCIR_SC_A, set({bytes("a"), boolean(true), null_(), str("x")})).s));
  // empty containers
  CHECK(canonical(with(BCIR_SC_B, list({})).s).find("\"B\":[]") != std::string::npos);
  CHECK(canonical(with(BCIR_SC_B, map({})).s).find("\"B\":{}") != std::string::npos);
  CHECK(canonical(with(BCIR_SC_B, set({})).s).find("\"B\":{\"__set__\":[]}") != std::string::npos);
  CHECK(canonical(with(BCIR_SC_B, bytes("")).s).find("\"B\":{\"__bytes__\":\"\"}") != std::string::npos);
  // the five short escapes and the rest
  CHECK(canonical(with(BCIR_SC_B, str("\b\f\n\r\t/ ~")).s).find("\"\\b\\f\\n\\r\\t/ ~\"") != std::string::npos);
}

// --- the refusals ---------------------------------------------------------------------------------------------------

void test_every_refusal() {
  // a value with no written form, a key that is not a string
  CHECK(refusal(with(BCIR_SC_W, V{99, "", {}}).s) == BCIR_SC_ERR_INVALID);
  CHECK(refusal(with(BCIR_SC_W, map({{integer("1"), str("x")}})).s) == BCIR_SC_ERR_INVALID);
  // text that is not UTF-8 of scalar values
  for (const char *bad : {"\xff", "\xc0\x80", "\xe0\x80\x80", "\xf0\x80\x80\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80",
                          "\xe2\x82", "a\x80", "\xc3("}) {
    CHECK(refusal(with(BCIR_SC_W, str(bad)).s) == BCIR_SC_ERR_TEXT);
    CHECK(refusal(with(BCIR_SC_W, map({{str(bad), integer("1")}})).s) == BCIR_SC_ERR_TEXT);
  }
  for (const char *bad : {"", "-", "01", "-0", "+1", "1a", " 1", "1.0"})
    CHECK(refusal(with(BCIR_SC_W, integer(bad)).s) == BCIR_SC_ERR_TEXT);
  std::string most(BCIR_SC_MAX_DIGITS, '9');
  CHECK(refusal(with(BCIR_SC_W, integer(most)).s) == BCIR_SC_OK);
  CHECK(refusal(with(BCIR_SC_W, integer("-" + most)).s) == BCIR_SC_OK);
  CHECK(refusal(with(BCIR_SC_W, integer(most + "9")).s) == BCIR_SC_ERR_TEXT);
  {
    Scope s = with(BCIR_SC_W, null_());
    s.version = "V\xff";
    s.bind();
    CHECK(refusal(s.s) == BCIR_SC_ERR_TEXT);
  }
  // the encoding's tags as keys; one key twice
  CHECK(refusal(with(BCIR_SC_W, map({{str("__set__"), list({})}})).s) == BCIR_SC_ERR_KEY);
  CHECK(refusal(with(BCIR_SC_W, map({{str("__bytes__"), str("61")}})).s) == BCIR_SC_ERR_KEY);
  CHECK(refusal(with(BCIR_SC_W, map({{str("__set__x"), list({})}})).s) == BCIR_SC_OK);
  CHECK(refusal(with(BCIR_SC_W, map({{str("k"), integer("1")}, {str("k"), integer("2")}})).s) == BCIR_SC_ERR_KEY);
  // two members of a set that write the same octets
  CHECK(refusal(with(BCIR_SC_A, set({str("a"), str("a")})).s) == BCIR_SC_ERR_DUPLICATE);
  CHECK(refusal(with(BCIR_SC_A, set({list({integer("1")}), list({integer("1")})})).s) == BCIR_SC_ERR_DUPLICATE);
  // the nesting bound: 64 containers deep, not 65
  V deep = integer("0");
  for (int k = 0; k < BCIR_SC_MAX_DEPTH; k++) deep = list({deep});
  CHECK(refusal(with(BCIR_SC_W, deep).s) == BCIR_SC_OK);
  CHECK(refusal(with(BCIR_SC_W, list({deep})).s) == BCIR_SC_ERR_DEPTH);
  CHECK(refusal(with(BCIR_SC_W, map({{str("k"), deep}})).s) == BCIR_SC_ERR_DEPTH);
  CHECK(refusal(with(BCIR_SC_W, set({deep})).s) == BCIR_SC_ERR_DEPTH);

  // which refusal a value with two faults meets first: the oracle's walk
  CHECK(refusal(with(BCIR_SC_W, map({{integer("1"), integer("1")}, {str("__set__"), integer("1")}})).s) ==
        BCIR_SC_ERR_INVALID);  // the keys in the caller's order
  CHECK(refusal(with(BCIR_SC_W, map({{str("__set__"), V{99, "", {}}}})).s) == BCIR_SC_ERR_KEY);  // keys before values
  CHECK(refusal(with(BCIR_SC_W, map({{str("b"), V{99, "", {}}}, {str("a"), str("\xff")}})).s) ==
        BCIR_SC_ERR_TEXT);  // the values in the keys' order
  CHECK(refusal(with(BCIR_SC_W, list({str("\xff"), V{99, "", {}}})).s) == BCIR_SC_ERR_TEXT);
  CHECK(refusal(with(BCIR_SC_W, set({V{99, "", {}}, str("a"), str("a")})).s) == BCIR_SC_ERR_INVALID);
  {
    V c[BCIR_SC_COMPONENTS];
    for (auto &x : c) x = undeclared();
    c[BCIR_SC_P] = str("\xff");          // P is the first the oracle writes ...
    c[BCIR_SC_A] = V{99, "", {}};        // ... though A is the first the body holds
    Scope s(c);
    CHECK(refusal(s.s) == BCIR_SC_ERR_TEXT);
    s.version = "\xff";
    s.bind();
    CHECK(refusal(s.s) == BCIR_SC_ERR_TEXT);
  }
  {
    Scope s = with(BCIR_SC_A, V{99, "", {}});  // the version is read before any component
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
    s.version = "\xff";
    s.bind();
    CHECK(refusal(s.s) == BCIR_SC_ERR_TEXT);
  }

  // the forest: a root or a child past the array, a node two containers list, a cycle, a missing text
  {
    Scope s = with(BCIR_SC_W, list({integer("1")}));
    s.s.component[BCIR_SC_G] = s.nodes.size();
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
    uint32_t mask = 0;
    CHECK(bcir_sc_undeclared(&s.s, &mask) == BCIR_SC_ERR_INVALID);
  }
  {
    Scope s = with(BCIR_SC_W, list({integer("1"), integer("2")}));
    bcir_sc_node &l = s.nodes[s.s.component[BCIR_SC_W]];
    l.count = s.nodes.size();  // past the array
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
    l.count = 2;
    l.first = SIZE_MAX;
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
  }
  {
    Scope s = with(BCIR_SC_W, list({list({integer("1")}), list({integer("2")})}));
    size_t root = s.s.component[BCIR_SC_W];
    size_t a = s.nodes[root].first, b = a + 1;
    s.nodes[b].first = s.nodes[a].first;  // two lists, one child
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
  }
  {
    Scope s = with(BCIR_SC_W, list({integer("1")}));
    size_t root = s.s.component[BCIR_SC_W], kid = s.nodes[root].first;
    s.nodes[kid] = {BCIR_SC_LIST, nullptr, 0, kid, 1};  // a child listed by its parent and by itself
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
    s.nodes[kid] = {BCIR_SC_INTEGER, "1", 1, 0, 0};
    s.nodes[root] = {BCIR_SC_LIST, nullptr, 0, root, 1};  // a root that holds itself: a nesting past the bound
    CHECK(refusal(s.s) == BCIR_SC_ERR_DEPTH);
  }
  {
    Scope s = with(BCIR_SC_W, map({{str("k"), integer("1")}}));
    bcir_sc_node &m = s.nodes[s.s.component[BCIR_SC_W]];
    m.count = SIZE_MAX / 2 + 1;  // 2 * count wraps
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
  }
  {
    Scope s = with(BCIR_SC_W, str("abc"));
    s.nodes[s.s.component[BCIR_SC_W]].text = nullptr;
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
    s.s.nodes = nullptr;
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
  }
  {
    Scope s = with(BCIR_SC_W, null_());
    s.s.version = nullptr;
    CHECK(refusal(s.s) == BCIR_SC_ERR_INVALID);
  }
  // the calls' own arguments
  Scope ok = with(BCIR_SC_W, null_());
  uint8_t d[32];
  uint32_t mask = 0;
  size_t n = 0;
  CHECK(bcir_sc_canonical(nullptr, nullptr, nullptr, 0, &n) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_canonical(&ok.s, nullptr, nullptr, 0, nullptr) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_digest(&ok.s, nullptr, nullptr) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_component_digest(&ok.s, -1, nullptr, d) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_component_digest(&ok.s, BCIR_SC_COMPONENTS, nullptr, d) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_diff(&ok.s, nullptr, nullptr, &mask) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_diff(&ok.s, &ok.s, nullptr, nullptr) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_undeclared(&ok.s, nullptr) == BCIR_SC_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_sc_digest(&ok.s, &broken, d) == BCIR_SC_ERR_INVALID);

  // the capacity: its length written, nothing else
  std::string text = canonical(ok.s);
  std::string buf(text.size(), '#');
  CHECK(bcir_sc_canonical(&ok.s, nullptr, buf.data(), text.size() - 1, &n) == BCIR_SC_ERR_CAPACITY);
  CHECK(n == text.size() && buf == std::string(text.size(), '#'));
  CHECK(bcir_sc_canonical(&ok.s, nullptr, buf.data(), text.size(), &n) == BCIR_SC_OK && buf == text);
}

// --- diff and undeclared --------------------------------------------------------------------------------------------

void test_diff_names_what_moved() {
  Scope a = with(BCIR_SC_W, map({{str("x"), integer("1")}, {str("y"), set({integer("1"), integer("2")})}}));
  Scope b = with(BCIR_SC_W, map({{str("y"), set({integer("2"), integer("1")})}, {str("x"), integer("1")}}));
  uint32_t mask = 99;
  CHECK(bcir_sc_diff(&a.s, &b.s, nullptr, &mask) == BCIR_SC_OK && mask == 0);
  Scope c = with(BCIR_SC_W, integer("1"));
  CHECK(bcir_sc_diff(&a.s, &c.s, nullptr, &mask) == BCIR_SC_OK && mask == (1u << BCIR_SC_W));
  Scope e = with(BCIR_SC_H, integer("1"));
  CHECK(bcir_sc_diff(&c.s, &e.s, nullptr, &mask) == BCIR_SC_OK && mask == ((1u << BCIR_SC_W) | (1u << BCIR_SC_H)));
  Scope v = with(BCIR_SC_W, integer("1"));
  v.version = "ExecutionScopeV2";
  v.bind();
  CHECK(bcir_sc_diff(&c.s, &v.s, nullptr, &mask) == BCIR_SC_OK && mask == BCIR_SC_DIFF_VERSION);
  // the versions compared as given: a version no scope can write still differs, and refuses where it is written
  Scope bad = with(BCIR_SC_W, integer("1"));
  bad.version = "\xff";
  bad.bind();
  CHECK(bcir_sc_diff(&c.s, &bad.s, nullptr, &mask) == BCIR_SC_OK && mask == BCIR_SC_DIFF_VERSION);
  CHECK(bcir_sc_diff(&bad.s, &bad.s, nullptr, &mask) == BCIR_SC_ERR_TEXT);
  // two components that hold one value have two digests (the name separates them)
  uint8_t x[32], y[32];
  Scope same = with(BCIR_SC_W, integer("7"));
  same.nodes[same.s.component[BCIR_SC_H]] = same.nodes[same.s.component[BCIR_SC_W]];
  CHECK(bcir_sc_component_digest(&same.s, BCIR_SC_W, nullptr, x) == BCIR_SC_OK);
  CHECK(bcir_sc_component_digest(&same.s, BCIR_SC_H, nullptr, y) == BCIR_SC_OK && std::memcmp(x, y, 32) != 0);

  CHECK(bcir_sc_undeclared(&c.s, &mask) == BCIR_SC_OK && mask == (0x3FFu & ~(1u << BCIR_SC_W)));
  Scope declared_empty = with(BCIR_SC_W, map({}));
  CHECK(bcir_sc_undeclared(&declared_empty.s, &mask) == BCIR_SC_OK && !(mask & (1u << BCIR_SC_W)));
  Scope bytes_named = with(BCIR_SC_W, bytes("<undeclared>"));
  CHECK(bcir_sc_undeclared(&bytes_named.s, &mask) == BCIR_SC_OK && !(mask & (1u << BCIR_SC_W)));
}

// --- the class ladder -----------------------------------------------------------------------------------------------

Scope declaring(uint32_t declared) {
  V c[BCIR_SC_COMPONENTS];
  for (int k = 0; k < BCIR_SC_COMPONENTS; k++) c[k] = (declared & (1u << k)) ? map({}) : undeclared();
  return Scope(c);
}
bcir_sc_evidence ev() { return bcir_sc_evidence{0, 0, 0, 0, 0, 0, -1, 0, nullptr, 0}; }
std::pair<int, std::string> klass(const bcir_sc_scope &s, const bcir_sc_evidence &e) {
  int32_t k = 0;
  size_t n = 0;
  if (bcir_sc_class(&s, &e, &k, nullptr, 0, &n) != BCIR_SC_ERR_CAPACITY) return {-1, ""};
  std::string why(n, '\0');
  if (bcir_sc_class(&s, &e, &k, why.data(), n, &n) != BCIR_SC_OK) return {-1, ""};
  return {k, why};
}

void test_the_class_ladder() {
  Scope full = declaring(0x3FF);
  bcir_sc_evidence e = ev();
  e.incumbent = 1;
  CHECK(klass(full.s, e) ==
        std::make_pair(4, std::string("no lower bound was computed, so the distance to optimal is unknown -- a gap is "
                                      "only a gap when its size is known")));
  e.lower_bound = 1;
  CHECK(klass(full.s, e) == std::make_pair(2, std::string("best bounded result, with an explicit gap")));
  e.proof = e.candidate_census = 1;
  CHECK(klass(full.s, e).first == 2);  // no complete census
  e.census_complete = 1;
  CHECK(klass(full.s, e) == std::make_pair(1, std::string("exact optimum over the declared finite model")));
  Scope partial = declaring(0x3FF & ~((1u << BCIR_SC_H) | (1u << BCIR_SC_O)));
  CHECK(klass(partial.s, e) ==
        std::make_pair(4, std::string("an optimality claim needs a declared H, O; without it the claim ranges over a "
                                      "model nobody wrote down")));
  bcir_sc_evidence none = ev();
  CHECK(klass(full.s, none).second == "no incumbent was recorded, so there is nothing to certify");

  // the measured rung
  bcir_sc_evidence m = ev();
  m.incumbent = 1;
  m.search_coverage = 1;
  m.prediction_interval = 1;
  CHECK(klass(full.s, m) == std::make_pair(3, std::string("best measured admitted realization")));
  Scope no_w = declaring(0x3FF & ~(1u << BCIR_SC_W) & ~(1u << BCIR_SC_M));
  CHECK(klass(no_w.s, m).second ==
        "a measured-best claim needs a declared W, M; without it the samples are of a model nobody wrote down");
  m.prediction_interval = 0;
  CHECK(klass(full.s, m).second ==
        "a measured-best claim needs a prediction interval from attested silicon -- two materially different physical "
        "targets with counters (the two-target rule); the samples here come from a unattested host");
  m.tenancy = "shared";
  m.tenancy_length = 6;
  CHECK(klass(full.s, m).second.find("come from a shared host") != std::string::npos);
  m.search_coverage = 0;
  CHECK(klass(full.s, m).second ==
        "no admitted candidate has measured evidence for this scope: there is nothing to rank, so the fast rail's "
        "incumbent stands");
  m.stale = -3;
  CHECK(klass(full.s, m).second ==
        "the corpus's evidence for this scope is stale (-3 candidates measured on plans the planner no longer "
        "selects): nothing live to rank, so the fast rail's incumbent stands");
  m.stale = INT64_MIN;
  CHECK(klass(full.s, m).second.find("(-9223372036854775808 candidates") != std::string::npos);
  m.lower_bound = 1;  // a lower bound takes the claim off the measured branch
  CHECK(klass(full.s, m).first == 2);

  // its refusals: a flag outside 0 and 1, a coverage outside -1..1, a tenancy with a length and no octets
  int32_t k = 0;
  size_t n = 0;
  for (int field = 0; field < 9; field++) {
    bcir_sc_evidence bad = ev();
    int32_t *flags[] = {&bad.incumbent, &bad.lower_bound, &bad.proof, &bad.candidate_census, &bad.census_complete,
                        &bad.prediction_interval};
    if (field < 6) *flags[field] = 2;
    else if (field == 6) bad.search_coverage = 2;
    else if (field == 7) bad.search_coverage = -2;
    else bad.tenancy_length = 1;
    CHECK(bcir_sc_class(&full.s, &bad, &k, nullptr, 0, &n) == BCIR_SC_ERR_INVALID);
  }
  CHECK(bcir_sc_class(&full.s, nullptr, &k, nullptr, 0, &n) == BCIR_SC_ERR_INVALID);
  // a short buffer holds nothing, one octet short too
  std::string buf(8, '#');
  CHECK(bcir_sc_class(&full.s, &e, &k, buf.data(), buf.size(), &n) == BCIR_SC_ERR_CAPACITY && buf == "########" &&
        n == std::strlen("exact optimum over the declared finite model"));
  std::string near(n - 1, '#');
  CHECK(bcir_sc_class(&full.s, &e, &k, near.data(), near.size(), &n) == BCIR_SC_ERR_CAPACITY &&
        near == std::string(n - 1, '#'));
}

// --- the gap --------------------------------------------------------------------------------------------------------

bool gap(int64_t inc, int64_t lb, double eps, uint64_t absolute, double relative) {
  bcir_sc_gap_result g{};
  return bcir_sc_gap(inc, lb, eps, &g) == BCIR_SC_OK && g.absolute == absolute &&
         std::memcmp(&g.relative, &relative, sizeof relative) == 0;
}

void test_the_gap() {
  CHECK(gap(100, 80, 1e-9, 20, 0.2));
  CHECK(gap(100, 100, 1e-9, 0, 0.0));
  CHECK(gap(0, -5, 1e-9, 5, 5 / 1e-9));         // |U| = 0 < epsilon: the floor divides
  CHECK(gap(3, 0, 3.0, 3, 1.0));                // a tie keeps |U|
  CHECK(gap(3, 0, 3.5, 3, 3 / 3.5));            // epsilon above |U|
  CHECK(gap(-5, -10, 1e-9, 5, 1.0));
  CHECK(gap(INT64_MAX, INT64_MIN, 1e-9, UINT64_MAX, 2.0));
  CHECK(gap(INT64_MIN, INT64_MIN, 1e-9, 0, 0.0));
  CHECK(gap(1, INT64_MIN, 1e300, uint64_t{1} << 63 | 1, static_cast<double>(uint64_t{1} << 63 | 1) / 1e300));
  // three quotients the two-step float division rounds the other way (the oracle's exact division, pinned)
  const struct { uint64_t a, b; double q; } exact[] = {
      {10499958131665514997ull, 7399589116837456607ull, 0x1.6b431020f76f9p+0},
      {10165027665383847898ull, 2219724388333390735ull, 0x1.25150ceec992fp+2},
      {1141153371300629930ull, 545198181100374567ull, 0x1.0beaa4eae9597p+1},
      {7731750658069747095ull, 1228320887535867595ull, 0x1.92da3832f4a7cp+2},
  };
  for (const auto &x : exact) {
    // incumbent b, lower bound b - a: |U| = b, U - L = a (each fits: b < 2^63, a <= b + 2^63)
    int64_t inc = static_cast<int64_t>(x.b), lb = static_cast<int64_t>(x.b - x.a);
    CHECK(gap(inc, lb, 1e-9, x.a, x.q));
    CHECK(static_cast<double>(x.a) / static_cast<double>(x.b) != x.q);
  }
  // a tie rounds to even: 2^53 + 1 is 2^53
  CHECK(gap(1, -(int64_t{1} << 53), 1e-9, (uint64_t{1} << 53) + 1, 9007199254740992.0));
  // an epsilon equal to |U| past 2^53 keeps |U| and its exact division
  {
    const int64_t u = 108086391056891904;  // 3 * 2^55, a double exactly
    const uint64_t a = 3537054308274871604ull;
    CHECK(gap(u, u - static_cast<int64_t>(a), static_cast<double>(u), a, 0x1.05cb6b7bea9b4p+5));
    CHECK(static_cast<double>(a) / static_cast<double>(u) != 0x1.05cb6b7bea9b4p+5);
  }
  bcir_sc_gap_result g{};
  CHECK(bcir_sc_gap(1, 2, 1e-9, &g) == BCIR_SC_ERR_ORDER);
  for (double bad : {0.0, -0.0, -1e-9, std::nan(""), HUGE_VAL, -HUGE_VAL})
    CHECK(bcir_sc_gap(1, 0, bad, &g) == BCIR_SC_ERR_INVALID);
  CHECK(bcir_sc_gap(1, 2, 0.0, &g) == BCIR_SC_ERR_INVALID);  // the epsilon first, as the oracle checks it
  CHECK(bcir_sc_gap(1, 0, 1e-9, nullptr) == BCIR_SC_ERR_INVALID);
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
  CHECK(call(&al) == BCIR_SC_OK && probe.live == 0);
  CHECK(probe.attempts > 0);
  for (size_t fail = 1; fail <= probe.attempts; fail++) {
    Counting c;
    c.fail_at = fail;
    bcir_host_allocator f{&c, count_alloc, count_realloc, count_free};
    CHECK(call(&f) == BCIR_SC_ERR_NOMEM && c.live == 0);
  }
}

void test_every_allocation_refused_in_turn() {
  std::string big(70000, 'x');  // past the arena's largest class
  V value = map({{str("s"), set({str("b"), str("a"), list({integer("1"), bytes("z")})})},
                 {str("m"), map({{str("k"), str(big)}})}});
  Scope s = with(BCIR_SC_W, value);
  Scope t = with(BCIR_SC_H, value);
  refused_in_turn([&](const bcir_host_allocator *al) {
    size_t n = 0;
    std::vector<char> out(200000);
    return bcir_sc_canonical(&s.s, al, out.data(), out.size(), &n);
  });
  refused_in_turn([&](const bcir_host_allocator *al) {
    uint8_t d[32];
    return bcir_sc_digest(&s.s, al, d);
  });
  refused_in_turn([&](const bcir_host_allocator *al) {
    uint8_t d[32];
    return bcir_sc_component_digest(&s.s, BCIR_SC_W, al, d);
  });
  refused_in_turn([&](const bcir_host_allocator *al) {
    uint32_t mask = 0;
    return bcir_sc_diff(&s.s, &t.s, al, &mask);
  });
}

void test_determinism() {
  V value = set({map({{str("q"), integer("1")}}), str("x"), list({set({integer("3"), integer("12")})})});
  Scope s = with(BCIR_SC_O, value);
  std::string a = canonical(s.s), b = canonical(s.s);
  CHECK(!a.empty() && a == b && digest_hex(s.s) == digest_hex(s.s));
}

// --- the text driver ------------------------------------------------------------------------------------------------
//
//   canonical S | digest S | component K S | undeclared S | diff S S
//   class INC LB PROOF CENSUS COMPLETE INTERVAL COVERAGE STALE TENANCY S
//   gap INC LB EPSILON-BITS
//
// S is VERSION N R0..R9 then N nodes KIND,TEXT,FIRST,COUNT; VERSION and TEXT are hex ("-" for an empty version),
// TENANCY "-" when absent and otherwise "t" and its hex. The answer: "ok ..." or "err NAME".

const char *name(bcir_sc_status s) {
  switch (s) {
    case BCIR_SC_OK: return "OK";
    case BCIR_SC_ERR_INVALID: return "INVALID";
    case BCIR_SC_ERR_TEXT: return "TEXT";
    case BCIR_SC_ERR_KEY: return "KEY";
    case BCIR_SC_ERR_DUPLICATE: return "DUPLICATE";
    case BCIR_SC_ERR_DEPTH: return "DEPTH";
    case BCIR_SC_ERR_ORDER: return "ORDER";
    case BCIR_SC_ERR_NOMEM: return "NOMEM";
    case BCIR_SC_ERR_CAPACITY: return "CAPACITY";
  }
  return "?";
}

std::string unhex(const std::string &h) {
  std::string out;
  if (h == "-") return out;
  for (size_t k = 0; k + 1 < h.size(); k += 2) out.push_back(static_cast<char>(std::stoi(h.substr(k, 2), nullptr, 16)));
  return out;
}

struct Wire {
  std::string version;
  std::vector<std::string> texts;
  std::vector<bcir_sc_node> nodes;
  bcir_sc_scope s{};
  bool read(std::istringstream &in) {
    std::string v;
    size_t n = 0;
    if (!(in >> v >> n)) return false;
    version = unhex(v);
    for (size_t &r : s.component)
      if (!(in >> r)) return false;
    texts.resize(n);
    nodes.resize(n);
    for (size_t k = 0; k < n; k++) {
      std::string tok;
      if (!(in >> tok)) return false;
      size_t c1 = tok.find(','), c2 = tok.find(',', c1 + 1), c3 = tok.find(',', c2 + 1);
      if (c3 == std::string::npos) return false;
      texts[k] = unhex(tok.substr(c1 + 1, c2 - c1 - 1));
      nodes[k].kind = static_cast<int32_t>(std::stol(tok.substr(0, c1)));
      nodes[k].first = std::stoull(tok.substr(c2 + 1, c3 - c2 - 1));
      nodes[k].count = std::stoull(tok.substr(c3 + 1));
    }
    for (size_t k = 0; k < n; k++) {
      nodes[k].text = texts[k].empty() ? nullptr : texts[k].data();
      nodes[k].length = texts[k].size();
    }
    s.version = version.empty() ? nullptr : version.data();
    s.version_length = version.size();
    s.nodes = nodes.empty() ? nullptr : nodes.data();
    s.node_count = n;
    return true;
  }
};

std::string answer(const std::string &line) {
  std::istringstream in(line);
  std::string op;
  in >> op;
  char buf[96];
  if (op == "gap") {
    long long inc = 0, lb = 0;
    std::string bits;
    in >> inc >> lb >> bits;
    uint64_t raw = std::stoull(bits, nullptr, 16);
    double eps;
    std::memcpy(&eps, &raw, sizeof eps);
    bcir_sc_gap_result g{};
    bcir_sc_status st = bcir_sc_gap(inc, lb, eps, &g);
    if (st != BCIR_SC_OK) return std::string("err ") + name(st);
    uint64_t rel;
    std::memcpy(&rel, &g.relative, sizeof rel);
    std::snprintf(buf, sizeof buf, "ok %llu %016llx", static_cast<unsigned long long>(g.absolute),
                  static_cast<unsigned long long>(rel));
    return buf;
  }
  int component = 0;
  bcir_sc_evidence e = ev();
  std::string tenancy;
  if (op == "component") in >> component;
  if (op == "class") {
    long long stale = 0;
    std::string t;
    in >> e.incumbent >> e.lower_bound >> e.proof >> e.candidate_census >> e.census_complete >>
        e.prediction_interval >> e.search_coverage >> stale >> t;
    e.stale = stale;
    if (t != "-") {  // "t" and the octets' hex: an empty tenancy is not an absent one
      tenancy = unhex(t.size() > 1 ? t.substr(1) : "-");
      e.tenancy = tenancy.data();
      e.tenancy_length = tenancy.size();
    }
  }
  Wire a, b;
  if (!a.read(in) || (op == "diff" && !b.read(in))) return "bad line";
  bcir_sc_status st;
  if (op == "canonical") {
    size_t n = 0;
    st = bcir_sc_canonical(&a.s, nullptr, nullptr, 0, &n);
    if (st == BCIR_SC_ERR_CAPACITY) {
      std::string out(n, '\0');
      st = bcir_sc_canonical(&a.s, nullptr, out.data(), n, &n);
      if (st == BCIR_SC_OK) return "ok " + out;
    }
  } else if (op == "digest" || op == "component") {
    uint8_t d[32];
    st = op == "digest" ? bcir_sc_digest(&a.s, nullptr, d) : bcir_sc_component_digest(&a.s, component, nullptr, d);
    if (st == BCIR_SC_OK) return "ok " + hex(d, 32);
  } else if (op == "undeclared" || op == "diff") {
    uint32_t mask = 0;
    st = op == "diff" ? bcir_sc_diff(&a.s, &b.s, nullptr, &mask) : bcir_sc_undeclared(&a.s, &mask);
    if (st == BCIR_SC_OK) return "ok " + std::to_string(mask);
  } else if (op == "class") {
    int32_t k = 0;
    size_t n = 0;
    st = bcir_sc_class(&a.s, &e, &k, nullptr, 0, &n);
    if (st == BCIR_SC_ERR_CAPACITY) {
      std::string why(n, '\0');
      st = bcir_sc_class(&a.s, &e, &k, why.data(), n, &n);
      if (st == BCIR_SC_OK)
        return "ok " + std::to_string(k) + " " + hex(reinterpret_cast<const uint8_t *>(why.data()), why.size());
    }
  } else {
    return "bad op";
  }
  return std::string("err ") + name(st);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    std::ifstream in(argv[1]);
    if (!in) {
      std::fprintf(stderr, "test_scope: cannot read %s\n", argv[1]);
      return 2;
    }
    std::string line;
    while (std::getline(in, line))
      if (!line.empty()) std::printf("%s\n", answer(line).c_str());
    return 0;
  }
  test_the_oracles_octets_and_digests();
  test_the_written_order();
  test_every_refusal();
  test_diff_names_what_moved();
  test_the_class_ladder();
  test_the_gap();
  test_every_allocation_refused_in_turn();
  test_determinism();
  if (failures) {
    std::printf("test_scope: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_scope: OK\n");
  return 0;
}
