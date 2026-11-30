//===- fuzz_scope.cpp - ExecutionScopeV1's facade, under libFuzzer or replayed --------------------------------------===//
//
// PORT-6 (bcir_scope.h). The input's octets decode to one of three questions, now and then with an allocation the
// allocator refuses. What `scope.py` defines, read with code of this file's own, must hold whatever the octets:
//
//   - the written form: a scope written is printable ASCII, its digest is SHA-256 over it and every component's
//     digest is defined; reversing every mapping's pairs and every set's members writes the same octets (and a scope
//     refused stays refused); a short buffer is CAPACITY with the length and nothing written; a scope differs from
//     itself in nothing; the undeclared components are the roots that are the string `<undeclared>`;
//   - the ladder: a class is 1 to 4 with a reason, TMSAO-1 and TMSAO-2 only on an incumbent and a lower bound over a
//     scope declaring P, H, A and O (TMSAO-1 on a proof over a complete census too), TMSAO-3 only on a truthy coverage
//     and a prediction interval over one declaring P, H, W and M, and the strongest rung the evidence holds is the one
//     granted; a flag outside its values is refused;
//   - the gap: an epsilon that is not positive and finite refused, then a lower bound above the incumbent; the
//     absolute gap the exact difference, the relative one zero exactly when it is, the double division's own answer
//     where both operands are exact doubles, and within two ulps of it elsewhere;
//   - an allocation refused is NOMEM with nothing the allocator gave still live (or, past the call's allocations, the
//     answer unchanged), and a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_scope` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bcir_scope.h"
#include "bcir_sha256.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_scope: invariant violated: %s\n", what);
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
  uint64_t word() {
    uint64_t w = 0;
    for (int k = 0; k < 8; k++) w = (w << 8) | next();
    return w;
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
  size_t inputs = 0, written = 0, refused = 0, nomem = 0, gaps = 0;
  size_t status[9] = {};
  size_t rung[5] = {};
} tally;

// The octets a node's text is drawn from: the tags, the undeclared word, numerals well and badly formed, text that is
// and is not UTF-8 of scalar values, the escapes.
const char *const kWords[] = {"", "a", "b", "__set__", "__bytes__", "<undeclared>", "0", "-1", "12", "01", "-0", "x y",
                              "\"\\", "\n\t\x01", "\x7f", "\xc3\xa9", "\xf0\x9f\x98\x80", "\xef\xbf\xbf", "\xff",
                              "\xed\xa0\x80", "\xc0\x80", "\xe2\x82", "9", "10", "ExecutionScopeV1"};
constexpr size_t kWordCount = sizeof kWords / sizeof kWords[0];
// The well-formed ones: numerals Python writes, and scalar text that is no tag.
const char *const kNumerals[] = {"0", "-1", "12", "9", "10", "-30"};
const char *const kTexts[] = {"", "a", "b", "x y", "\"\\", "\n\t\x01", "\x7f", "\xc3\xa9", "\xf0\x9f\x98\x80", "\xef\xbf\xbf",
                              "9", "<undeclared>"};

// A node's text: one well formed for its kind, but now and then any of the words.
const char *word(Cursor &c, int32_t kind) {
  uint8_t r = c.next();
  if (r % 8 == 0) return kWords[c.next() % kWordCount];
  if (kind == BCIR_SC_INTEGER) return kNumerals[r % 6];
  return kTexts[r % 12];
}
constexpr std::string_view kUndeclared = "<undeclared>";

bool container(int32_t k) { return k == BCIR_SC_LIST || k == BCIR_SC_MAP || k == BCIR_SC_SET; }

struct Built {
  std::string version;
  std::vector<bcir_sc_node> nodes;
  bcir_sc_scope s{};
  void bind() {
    s.version = version.data();
    s.version_length = version.size();
    s.nodes = nodes.data();
    s.node_count = nodes.size();
  }
};

// A forest laid out breadth first from the ten roots, each container's children appended after it; then, now and
// then, one field of it bent out of shape.
Built build(Cursor &c) {
  Built b;
  b.version = kWords[c.next() % 3 ? kWordCount - 1 : c.next() % kWordCount];
  b.nodes.reserve(48);
  for (int k = 0; k < BCIR_SC_COMPONENTS; k++) {
    b.s.component[k] = static_cast<size_t>(k);
    b.nodes.push_back({});
  }
  for (size_t at = 0; at < b.nodes.size(); at++) {
    uint8_t pick = c.next();
    int32_t kind = pick % 32 == 31 ? 99 : static_cast<int32_t>(pick % 9);
    if (at < BCIR_SC_COMPONENTS && pick >= 200) kind = BCIR_SC_STRING;  // an undeclared component, often
    const char *text = at < BCIR_SC_COMPONENTS && pick >= 200 ? kWords[5] : word(c, kind);
    bcir_sc_node n{kind, text, std::strlen(text), 0, 0};
    if (container(kind)) {
      size_t count = c.next() % 4, span = kind == BCIR_SC_MAP ? 2 * count : count;
      if (b.nodes.size() + span <= 48) {
        n.first = b.nodes.size();
        n.count = count;
        for (size_t k = 0; k < span; k++) b.nodes.push_back({});
        if (kind == BCIR_SC_MAP)
          for (size_t k = 0; k < count; k++) b.nodes[n.first + 2 * k].kind = -1;  // a key: decided below
      }
    }
    if (b.nodes[at].kind == -1 && c.next() % 16) {  // a key is a string, mostly
      n.kind = BCIR_SC_STRING;
      n.first = n.count = 0;
      n.text = c.next() % 16 ? word(c, BCIR_SC_STRING) : kWords[3 + c.next() % 2];  // now and then a tag
      n.length = std::strlen(n.text);
    }
    b.nodes[at] = n;
  }
  uint8_t bend = c.next();
  if (bend % 16 == 0 && !b.nodes.empty()) {
    bcir_sc_node &v = b.nodes[c.next() % b.nodes.size()];
    switch (c.next() % 5) {
      case 0: v.first = c.next() % (b.nodes.size() + 2); break;
      case 1: v.count = c.next() % 6; break;
      case 2: v.kind = static_cast<int32_t>(c.next() % 12); break;
      case 3: b.s.component[c.next() % BCIR_SC_COMPONENTS] = c.next() % (b.nodes.size() + 1); break;
      default: {  // a root that holds itself: a nesting past the bound
        size_t root = c.next() % BCIR_SC_COMPONENTS;
        b.nodes[root] = {c.next() % 2 ? BCIR_SC_LIST : BCIR_SC_SET, nullptr, 0, root, 1};
        break;
      }
    }
  }
  b.bind();
  return b;
}

bool root_in(const bcir_sc_scope &s) {
  for (size_t r : s.component)
    if (r >= s.node_count) return false;
  return true;
}

uint32_t own_undeclared(const bcir_sc_scope &s) {
  uint32_t mask = 0;
  for (int k = 0; k < BCIR_SC_COMPONENTS; k++) {
    const bcir_sc_node &v = s.nodes[s.component[k]];
    if (v.kind == BCIR_SC_STRING && std::string_view(v.text ? v.text : "", v.length) == kUndeclared)
      mask |= 1u << k;
  }
  return mask;
}

std::pair<bcir_sc_status, std::string> write(const bcir_sc_scope &s, const bcir_host_allocator *al) {
  size_t n = 0;
  bcir_sc_status st = bcir_sc_canonical(&s, al, nullptr, 0, &n);
  if (st != BCIR_SC_ERR_CAPACITY) return {st, ""};
  std::string out(n, '\0');
  st = bcir_sc_canonical(&s, al, out.data(), n, &n);
  return {st, st == BCIR_SC_OK ? out : std::string()};
}

void written(Cursor &c, const bcir_host_allocator *al, bool failing) {
  Built b = build(c);
  auto [st, text] = write(b.s, nullptr);
  auto again = write(b.s, nullptr);
  HOLD(again.first == st && again.second == text);
  HOLD(st != BCIR_SC_ERR_CAPACITY && st != BCIR_SC_ERR_NOMEM && st != BCIR_SC_ERR_ORDER);
  tally.status[st]++;
  if (failing) {
    auto under = write(b.s, al);
    HOLD(under.first == st || under.first == BCIR_SC_ERR_NOMEM);
    if (under.first == st) HOLD(under.second == text);
    else tally.nomem++;
    return;
  }
  uint32_t mask = 0;
  bcir_sc_status u = bcir_sc_undeclared(&b.s, &mask);
  HOLD((u == BCIR_SC_OK) == root_in(b.s));
  if (u == BCIR_SC_OK) HOLD(mask == own_undeclared(b.s));
  if (st != BCIR_SC_OK) {
    tally.refused++;
    return;
  }
  tally.written++;
  for (char ch : text) HOLD(ch >= 0x20 && ch <= 0x7E);
  uint8_t d[32], own[32];
  HOLD(bcir_sc_digest(&b.s, nullptr, d) == BCIR_SC_OK);
  bcir_sha256_digest(reinterpret_cast<const uint8_t *>(text.data()), text.size(), own);
  HOLD(std::memcmp(d, own, 32) == 0);
  for (int k = 0; k < BCIR_SC_COMPONENTS; k++) HOLD(bcir_sc_component_digest(&b.s, k, nullptr, d) == BCIR_SC_OK);
  uint32_t differ = 99;
  HOLD(bcir_sc_diff(&b.s, &b.s, nullptr, &differ) == BCIR_SC_OK && differ == 0);
  // a short buffer: the length, nothing written
  std::string buf(text.size(), '#');
  size_t n = 0;
  HOLD(bcir_sc_canonical(&b.s, nullptr, buf.data(), text.size() - 1, &n) == BCIR_SC_ERR_CAPACITY);
  HOLD(n == text.size() && buf == std::string(text.size(), '#'));
  // every mapping's pairs and every set's members reversed: the same octets. A node moves to its reversed place (the
  // ranges are disjoint, so each moves once) and a root follows the node it names.
  std::vector<size_t> to(b.nodes.size());
  for (size_t k = 0; k < to.size(); k++) to[k] = k;
  for (const bcir_sc_node &v : b.nodes) {
    if (v.kind == BCIR_SC_SET)
      for (size_t k = 0; k < v.count; k++) to[v.first + k] = v.first + v.count - 1 - k;
    if (v.kind == BCIR_SC_MAP)
      for (size_t k = 0; k < v.count; k++)
        for (size_t j = 0; j < 2; j++) to[v.first + 2 * k + j] = v.first + 2 * (v.count - 1 - k) + j;
  }
  Built r;
  r.version = b.version;
  r.nodes.resize(b.nodes.size());
  for (size_t k = 0; k < b.nodes.size(); k++) r.nodes[to[k]] = b.nodes[k];
  for (int k = 0; k < BCIR_SC_COMPONENTS; k++) r.s.component[k] = to[b.s.component[k]];
  r.bind();
  auto reversed = write(r.s, nullptr);
  HOLD(reversed.first == BCIR_SC_OK && reversed.second == text);
}

void ladder(Cursor &c) {
  Built b = build(c);
  uint8_t f[8];
  for (uint8_t &x : f) x = c.next();
  auto flag = [](uint8_t x) { return x % 17 == 16 ? 2 : static_cast<int32_t>(x & 1); };
  bcir_sc_evidence e{flag(f[0]), flag(f[1]), flag(f[2]), flag(f[3]), flag(f[4]), flag(f[5]),
                     static_cast<int32_t>(f[6] % 3) - 1 + (f[6] % 29 == 28 ? 3 : 0), 0, nullptr, 0};
  e.stale = (f[7] & 3) ? 0 : static_cast<int64_t>(c.word());
  const char *tenancy = kWords[c.next() % kWordCount];
  if (c.next() & 1) {
    e.tenancy = tenancy;
    e.tenancy_length = std::strlen(tenancy);
  }
  bool bad = false;
  for (int32_t v : {e.incumbent, e.lower_bound, e.proof, e.candidate_census, e.census_complete, e.prediction_interval})
    bad |= v != 0 && v != 1;
  bad |= e.search_coverage < -1 || e.search_coverage > 1 || !root_in(b.s);
  int32_t k = 0;
  size_t n = 0;
  bcir_sc_status st = bcir_sc_class(&b.s, &e, &k, nullptr, 0, &n);
  if (bad) {
    HOLD(st == BCIR_SC_ERR_INVALID);
    return;
  }
  HOLD(st == BCIR_SC_ERR_CAPACITY && n > 0);
  std::string why(n, '\0');
  HOLD(bcir_sc_class(&b.s, &e, &k, why.data(), n, &n) == BCIR_SC_OK && n == why.size());
  uint32_t mask = own_undeclared(b.s);
  auto declares = [&](std::initializer_list<int> list) {
    for (int x : list)
      if (mask & (1u << x)) return false;
    return true;
  };
  bool optimal = declares({BCIR_SC_P, BCIR_SC_H, BCIR_SC_A, BCIR_SC_O});
  bool measured = declares({BCIR_SC_P, BCIR_SC_H, BCIR_SC_W, BCIR_SC_M});
  bool one = e.incumbent && e.lower_bound && e.proof && e.candidate_census && e.census_complete && optimal;
  bool two = e.incumbent && e.lower_bound && optimal;
  bool three = e.incumbent && e.prediction_interval && e.search_coverage == 1 && measured;
  int want = one ? 1 : two ? 2 : three ? 3 : 4;
  HOLD(k == want);
  tally.rung[k]++;
  int32_t k2 = 0;
  std::string again(n, '\0');
  HOLD(bcir_sc_class(&b.s, &e, &k2, again.data(), n, &n) == BCIR_SC_OK && k2 == k && again == why);
}

void gaps(Cursor &c) {
  int64_t inc = static_cast<int64_t>(c.word()), lb = static_cast<int64_t>(c.word());
  uint8_t how = c.next();
  if (how & 1) inc >>= (c.next() % 64);
  if (how & 2) lb = inc - static_cast<int64_t>(c.next());
  double eps = 1e-9;
  switch ((how >> 2) % 5) {
    case 0: break;
    case 1: {
      uint64_t bits = c.word();
      std::memcpy(&eps, &bits, sizeof eps);
      break;
    }
    case 2: eps = static_cast<double>(inc < 0 ? -(inc + 1) : inc); break;
    case 3: eps = std::ldexp(1.0 + c.next() / 256.0, static_cast<int>(c.next() % 140) - 70); break;
    default: eps = c.next() % 2 ? 0.0 : -1.0; break;
  }
  bcir_sc_gap_result g{};
  bcir_sc_status st = bcir_sc_gap(inc, lb, eps, &g);
  if (!(std::isfinite(eps) && eps > 0)) {
    HOLD(st == BCIR_SC_ERR_INVALID);
    return;
  }
  if (lb > inc) {
    HOLD(st == BCIR_SC_ERR_ORDER);
    return;
  }
  HOLD(st == BCIR_SC_OK);
  tally.gaps++;
  HOLD(static_cast<uint64_t>(lb) + g.absolute == static_cast<uint64_t>(inc));  // the exact difference, mod 2^64
  HOLD((g.relative == 0.0) == (g.absolute == 0) && g.relative >= 0.0);
  uint64_t u = inc < 0 ? 0 - static_cast<uint64_t>(inc) : static_cast<uint64_t>(inc);
  const uint64_t exact = uint64_t{1} << 53;
  if (u <= exact && g.absolute <= exact) {  // both operands exact doubles: the division's own answer
    double du = static_cast<double>(u), da = static_cast<double>(g.absolute);
    double want = eps > du ? da / eps : da / du;
    HOLD(g.relative == want);
  } else {
    double approx = static_cast<double>(g.absolute) / std::max(static_cast<double>(u), eps);
    if (!std::isfinite(approx)) {  // past DBL_MAX under a tiny floor: infinity, as Python's float division gives
      HOLD(g.relative == approx);
    } else {
      double ulp = std::nextafter(g.relative, HUGE_VAL) - g.relative;
      HOLD(std::fabs(g.relative - approx) <= 2 * ulp);
    }
  }
  bcir_sc_gap_result again{};
  HOLD(bcir_sc_gap(inc, lb, eps, &again) == BCIR_SC_OK && std::memcmp(&again, &g, sizeof g) == 0);
}

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  const uint8_t shape = c.next(), fail = c.next();
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 8 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  switch (shape % 3) {
    case 0: written(c, &al, counting.fail_at != 0); break;
    case 1: ladder(c); break;
    default: gaps(c); break;
  }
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
        std::fprintf(stderr, "fuzz_scope: cannot read %s\n", argv[k]);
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
    for (size_t k = 0; k < 9000; k++) {
      bytes.clear();
      for (size_t j = 0; j < 160; j++) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_scope: %zu inputs; %zu scopes written and held to their digests and their reversal, %zu refused "
              "(%zu INVALID, %zu TEXT, %zu KEY, %zu DUPLICATE, %zu DEPTH); classes %zu/%zu/%zu/%zu; %zu gaps; %zu "
              "refused an allocation\n",
              tally.inputs, tally.written, tally.refused, tally.status[BCIR_SC_ERR_INVALID],
              tally.status[BCIR_SC_ERR_TEXT], tally.status[BCIR_SC_ERR_KEY], tally.status[BCIR_SC_ERR_DUPLICATE],
              tally.status[BCIR_SC_ERR_DEPTH], tally.rung[1], tally.rung[2], tally.rung[3], tally.rung[4], tally.gaps,
              tally.nomem);
  bool every = tally.written && tally.nomem && tally.gaps && tally.rung[1] && tally.rung[2] && tally.rung[3] &&
               tally.rung[4];
  for (int s : {BCIR_SC_ERR_INVALID, BCIR_SC_ERR_TEXT, BCIR_SC_ERR_KEY, BCIR_SC_ERR_DUPLICATE, BCIR_SC_ERR_DEPTH})
    every = every && tally.status[s];
  if (argc == 1 && !every) {
    std::printf("fuzz_scope: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
