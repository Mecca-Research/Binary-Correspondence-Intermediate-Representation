//===- test_asn1_lower.cpp - the ASN.1 lowering's contracts, and its text driver --------------------------------===//
//
// PORT-9, slice 2 (bcir_asn1_lower.h). Without arguments: the facade's contracts -- a worked census pinned, every
// refusal of the ABI's own (ARG, SIZE, TEXT, DEPTH, CAPACITY), determinism, every allocation of a run refused in turn
// (NOMEM, nothing written, nothing left live) and no allocation outside the caller's. Prints `test_asn1_lower: OK`.
//
// With FILE: each line of FILE is one case, and the answer is one line, `STATUS LENGTH OUT` -- the facade's status,
// `*out_len`, and the octets it wrote, in hex (`-` for none). A case is
//
//   key SOURCE TEXT                                  bcir_asn1_ast_key
//   census FLAGS ORDER COUNT (SOURCE NAME TEXT)...   bcir_asn1_census
//
// every string in hex (`-` spells the empty one). bcir/tests/test_cpp_asn1_lower.py writes the cases and holds the
// answers to the oracle's `lower._key(parse_module(...))` and `corpus.census(...)`.
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory_resource>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "bcir_asn1_lower.h"

// The global heap, watched: while `g_watching`, every operator new counts, and so does every use of the default
// memory resource (`Watched` below). The facade allocates from its caller's allocator alone (and libc's, for a NULL
// one), so a call watched counts none.
static std::size_t g_global_news = 0;
static bool g_watching = false;
// Never inlined: GCC 15 and later, seeing this free() at a call site whose block came from operator new, call the
// pair mismatched (-Wmismatched-new-delete); out of line, each call site is the matched new and delete it is.
[[gnu::noinline]] void *operator new(std::size_t n) {
  if (g_watching) g_global_news++;
  if (void *p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void *p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void *p, std::size_t) noexcept { std::free(p); }

namespace {

struct Watched final : std::pmr::memory_resource {
  void *do_allocate(std::size_t n, std::size_t a) override {
    if (g_watching) g_global_news++;
    return std::pmr::new_delete_resource()->allocate(n, a);
  }
  void do_deallocate(void *p, std::size_t n, std::size_t a) override {
    std::pmr::new_delete_resource()->deallocate(p, n, a);
  }
  bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override { return this == &other; }
};

int failures = 0;
#define CHECK(cond)                                               \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                 \
    }                                                             \
  } while (0)

int nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

bool unhex(const std::string &text, std::string &out) {
  out.clear();
  if (text == "-") return true;
  if (text.size() % 2) return false;
  for (std::size_t k = 0; k < text.size(); k += 2) {
    int hi = nibble(text[k]), lo = nibble(text[k + 1]);
    if (hi < 0 || lo < 0) return false;
    out.push_back(static_cast<char>((hi << 4) | lo));
  }
  return true;
}

std::string hex(const char *p, std::size_t n) {
  static const char digits[] = "0123456789abcdef";
  if (!n) return "-";
  std::string out;
  out.reserve(2 * n);
  for (std::size_t k = 0; k < n; ++k) {
    unsigned char c = static_cast<unsigned char>(p[k]);
    out.push_back(digits[c >> 4]);
    out.push_back(digits[c & 15]);
  }
  return out;
}

struct Case {
  std::vector<std::string> sources, names, texts;
  std::string order;
  unsigned flags = 0;
};

bcir_af_status census(const Case &c, const bcir_host_allocator *al, std::vector<char> &out, std::size_t &len) {
  std::vector<bcir_asn1_module> mods(c.texts.size());
  for (std::size_t k = 0; k < mods.size(); ++k)
    mods[k] = {c.sources[k].data(), c.sources[k].size(), c.names[k].data(), c.names[k].size(), c.texts[k].data(),
               c.texts[k].size()};
  for (;;) {
    bcir_af_status s = bcir_asn1_census(mods.data(), mods.size(), c.order.data(), c.order.size(), c.flags, al,
                                        out.data(), out.size(), &len);
    if (s != BCIR_AF_ERR_CAPACITY || len < out.size()) return s;
    out.assign(len + 1, '\0');
  }
}

std::string answer(const std::string &line) {
  std::istringstream words(line);
  std::string mode;
  words >> mode;
  std::vector<char> out(4096);
  std::size_t len = 0;
  bcir_af_status s;
  if (mode == "key") {
    std::string sh, th, source, text;
    words >> sh >> th;
    if (!unhex(sh, source) || !unhex(th, text)) return "malformed";
    out.assign(text.size() * 8 + 4096, '\0');
    for (;;) {
      s = bcir_asn1_ast_key(text.data(), text.size(), source.c_str(), nullptr, out.data(), out.size(), &len);
      if (s != BCIR_AF_ERR_CAPACITY) break;
      out.assign(len + 1, '\0');
    }
  } else if (mode == "census") {
    Case c;
    std::string oh;
    std::size_t count = 0;
    words >> c.flags >> oh >> count;
    if (!unhex(oh, c.order)) return "malformed";
    for (std::size_t k = 0; k < count; ++k) {
      std::string a, b, t, x, y, z;
      words >> a >> b >> t;
      if (!unhex(a, x) || !unhex(b, y) || !unhex(t, z)) return "malformed";
      c.sources.push_back(x);
      c.names.push_back(y);
      c.texts.push_back(z);
    }
    s = census(c, nullptr, out, len);
  } else {
    return "malformed";
  }
  bool wrote = s == BCIR_AF_OK || s == BCIR_AF_ERR_SYNTAX;
  return std::to_string(static_cast<int>(s)) + " " + std::to_string(len) + " " + (wrote ? hex(out.data(), len) : "-");
}


// --- the contracts ---------------------------------------------------------------------------------------------

const char kModA[] =
    "A { 1 3 6 1 4 1 9 } DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
    "Kind ::= ENUMERATED { a, b(5), ..., c }\n"
    "Pair ::= SEQUENCE { left INTEGER (0..ub), right OCTET STRING (SIZE (1..8)) OPTIONAL, kind Kind DEFAULT b,\n"
    "  ..., [[ more BOOLEAN DEFAULT TRUE ]] }\n"
    "ub INTEGER ::= 255\n"
    "Box {T} ::= SEQUENCE { item T, tail SEQUENCE OF T }\n"
    "ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }\n"
    "alg ALG ::= { ID { 1 2 3 } TYPE Pair }\n"
    "Algs ALG ::= { alg, ... }\n"
    "Holder ::= SEQUENCE { id ALG.&id ({Algs}), val ALG.&Type ({Algs}{@id}) }\n"
    "END\n";
const char kModB[] =
    "B DEFINITIONS IMPLICIT TAGS ::= BEGIN\n"
    "IMPORTS Pair, Box, Holder FROM A { 1 3 6 1 4 1 9 };\n"
    "Boxed ::= Box { [7] Pair }\n"
    "Choice ::= CHOICE { pair [0] Pair, holder [1] Holder, raw [2] ANY }\n"
    "Opened ::= SEQUENCE { v ANY DEFAULT NULL : NULL }\n"
    "END\n";
const char kModC[] = "C DEFINITIONS ::= BEGIN\nT ::= CHOICE { a INTEGER, b INTEGER }\nEND\n";
// What `census([A, B, C])` gives -- each row the oracle's, each inventory line its `type_inventory` (the parity test
// holds the same modules to the oracle).
const char kWorkedCensus[] =
    "M \"w/A\" {\"status\": \"compiled\", \"types\": 3, \"digest\": "
    "\"0a09fd1954005b71bf91f33948400592647dd83e41cf33c2363d2d77a931f9c5\"}\n"
    "I Holder = Sequence[-](id:Primitive:OBJECT IDENTIFIER#50ccd6fe1b6428a1:CONTEXT:0:I:|"
    "val:OpenType:ALG&Type#2460eb640542314d:CONTEXT:1:E:)\n"
    "I Kind = Primitive[-]U10{a=0,b=5|...|c=6}\n"
    "I Pair = Sequence[-]+(left:Primitive:INTEGER#29decd4ceb66e0de:CONTEXT:0:I:|"
    "right:Primitive:OCTET STRING#2c7e3299b9c4d106:CONTEXT:1:I:O|kind:Primitive:ENUMERATED#78544b70deba78a9:"
    "CONTEXT:2:I:D=5|[[3]]:Sequence:Pair.group#9c14ed030fba417b:-:OXG=more)\n"
    "M \"w/B\" {\"status\": \"compiled\", \"types\": 3, \"digest\": "
    "\"ac13c4aa13f0c54da5ee37b28c2dd5ff1f8952fdb5218ef9a54a15f075a9a3e6\"}\n"
    "I Boxed = Sequence[-](item:Sequence:Pair#a5db87b48b256fb7:CONTEXT:7:I:|"
    "tail:SequenceOf:SEQUENCE OF TYPE#46ea0421eed5155a:-:)\n"
    "I Choice = Choice[-](pair:Sequence:Pair#a5db87b48b256fb7:CONTEXT:0:I:|holder:Sequence:Holder#64549ee6931563ab:"
    "CONTEXT:1:I:|raw:OpenType:ANY#573b0801a8b64d60:CONTEXT:2:E:)\n"
    "I Opened = Sequence[-](v:OpenType:ANY#573b0801a8b64d60:-:D=b'\\x05\\x00')\n"
    "M \"w/C\" {\"status\": \"refused\", \"stage\": \"lower\", \"message\": \"T: alternatives share tag ['INTEGER']; "
    "X.680 29.3 requires distinct tags\"}\n";

Case worked() {
  Case c;
  for (const char *t : {kModA, kModB, kModC}) {
    c.sources.push_back("w");
    c.names.push_back(std::string(1, t[0]));
    c.texts.push_back(t);
  }
  c.flags = BCIR_AL_INVENTORY;
  return c;
}
std::string run_census(const Case &c, bcir_af_status *status = nullptr, const bcir_host_allocator *al = nullptr) {
  std::vector<char> out(64);
  std::size_t len = 0;
  bcir_af_status s = census(c, al, out, len);
  if (status) *status = s;
  return s == BCIR_AF_OK ? std::string(out.data(), len) : std::string();
}

void test_the_oracles_census() {
  bcir_af_status s;
  std::string got = run_census(worked(), &s);
  CHECK(s == BCIR_AF_OK);
  CHECK(got == kWorkedCensus);
  if (got != kWorkedCensus) std::printf("got:\n%s\n", got.c_str());
  Case rows = worked();  // without the inventories: the rows alone
  rows.flags = 0;
  std::string plain = run_census(rows);
  CHECK(plain.find("\nI ") == std::string::npos && plain.find("M \"w/C\"") != std::string::npos);
  Case one;  // a module importing what no module of the census carries
  one.sources = {"s"};
  one.names = {"M"};
  one.texts = {"M DEFINITIONS ::= BEGIN\nIMPORTS X FROM Nowhere;\nT ::= X\nEND\n"};
  CHECK(run_census(one) ==
        "M \"s/M\" {\"status\": \"refused\", \"stage\": \"import\", \"message\": \"imports Nowhere, which no corpus "
        "source carries\"}\n");
  Case bad;  // a syntax refusal is the parse stage's, at the oracle's position
  bad.sources = {"s"};
  bad.names = {"M"};
  bad.texts = {"M DEFINITIONS ::= BEGIN\nT ::= SEQUENCE {\nEND\n"};
  CHECK(run_census(bad) ==
        "M \"s/M\" {\"status\": \"refused\", \"stage\": \"parse\", \"message\": \"s/M:3:1: expected identifier, found "
        "'END'\"}\n");
  // the AST key: the oracle's `_key` of the module
  const char text[] = "M DEFINITIONS ::= BEGIN\nT ::= INTEGER (0..7)\nEND\n";
  std::vector<char> out(4096);
  std::size_t len = 0;
  CHECK(bcir_asn1_ast_key(text, sizeof text - 1, "k", nullptr, out.data(), out.size(), &len) == BCIR_AF_OK);
  CHECK(std::string(out.data(), len) ==
        "ModuleNode(name=\"M\",oid=null,tag_default=\"EXPLICIT\",extensibility_implied=false,imports=[],exports=null,"
        "assignments=[TypeAssignment(name=\"T\",type=Constrained(inner=Builtin(name=\"INTEGER\",named=[],"
        "extensible=false,extension_named=[]),constraints=[ValueRange(lower=0,upper=7,lower_open=false,"
        "upper_open=false)]))])");
  CHECK(bcir_asn1_ast_key("M", 1, "k", nullptr, out.data(), out.size(), &len) == BCIR_AF_ERR_SYNTAX);
  CHECK(std::string(out.data(), len) == "k:1:2: expected 'DEFINITIONS', found ''");
}

void test_the_refusals_of_its_own() {
  char out[8] = "unset";
  std::size_t len = 99;
  bcir_asn1_module m{"s", 1, "M", 1, "M DEFINITIONS ::= BEGIN END", 27};
  CHECK(bcir_asn1_census(&m, 1, nullptr, 0, 0, nullptr, out, sizeof out, nullptr) == BCIR_AF_ERR_ARG);
  CHECK(bcir_asn1_census(nullptr, 1, nullptr, 0, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_ARG);
  CHECK(bcir_asn1_census(&m, 1, nullptr, 3, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_ARG);
  CHECK(bcir_asn1_census(&m, 1, nullptr, 0, 0, nullptr, nullptr, 8, &len) == BCIR_AF_ERR_ARG);
  CHECK(bcir_asn1_census(&m, 1, nullptr, 0, 2u, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_ARG);  // a flag unknown
  bcir_asn1_module holes{nullptr, 1, "M", 1, "x", 1};
  CHECK(bcir_asn1_census(&holes, 1, nullptr, 0, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_ARG);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_asn1_census(&m, 1, nullptr, 0, 0, &broken, out, sizeof out, &len) == BCIR_AF_ERR_ARG);
  CHECK(len == 99 && std::strcmp(out, "unset") == 0);  // nothing written on an argument refusal
  bcir_asn1_module big{"s", 1, "M", 1, "x", BCIR_AF_MAX_BYTES + 1u};
  CHECK(bcir_asn1_census(&big, 1, nullptr, 0, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_SIZE);
  std::vector<bcir_asn1_module> many(BCIR_AL_MAX_MODULES + 1u, m);
  CHECK(bcir_asn1_census(many.data(), many.size(), nullptr, 0, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_SIZE);
  CHECK(len == 99);
  // UTF-8: a module's text, and its key
  for (const char *bad : {"\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE2\x82", "\x80"}) {
    std::string t = std::string("M DEFINITIONS ::= BEGIN -- ") + bad + "\nEND\n";
    bcir_asn1_module x{"s", 1, "M", 1, t.data(), t.size()};
    CHECK(bcir_asn1_census(&x, 1, nullptr, 0, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_TEXT);
    bcir_asn1_module y{"s", 1, bad, std::strlen(bad), "M DEFINITIONS ::= BEGIN END", 27};
    CHECK(bcir_asn1_census(&y, 1, nullptr, 0, 0, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_TEXT);
  }
  CHECK(len == 99);
  // capacity: the length reported, nothing else written; exactly the length is enough (no NUL)
  std::string all = run_census(worked());
  std::vector<char> small(all.size() - 1, 'z');
  Case c = worked();
  std::vector<bcir_asn1_module> mods;
  for (std::size_t k = 0; k < c.texts.size(); ++k)
    mods.push_back({c.sources[k].data(), 1, c.names[k].data(), 1, c.texts[k].data(), c.texts[k].size()});
  CHECK(bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, BCIR_AL_INVENTORY, nullptr, small.data(), small.size(),
                         &len) == BCIR_AF_ERR_CAPACITY);
  CHECK(len == all.size() && small[0] == 'z');
  std::vector<char> exact(all.size(), 'z');
  CHECK(bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, BCIR_AL_INVENTORY, nullptr, exact.data(), exact.size(),
                         &len) == BCIR_AF_OK);
  CHECK(len == all.size() && std::string(exact.data(), len) == all);
  // an empty census is an empty answer
  CHECK(bcir_asn1_census(nullptr, 0, nullptr, 0, 0, nullptr, exact.data(), exact.size(), &len) == BCIR_AF_OK &&
        len == 0);
}

std::string chain(int depth) {  // A0 ::= SEQUENCE { x A1 } ... : each level a named type entered
  std::string t = "M DEFINITIONS ::= BEGIN\n";
  for (int k = 0; k < depth; ++k) t += "A" + std::to_string(k) + " ::= SEQUENCE { x A" + std::to_string(k + 1) + " }\n";
  return t + "A" + std::to_string(depth) + " ::= INTEGER\nEND\n";
}
void test_depth() {
  auto one = [](const std::string &text) {
    Case c;
    c.sources = {"s"};
    c.names = {"M"};
    c.texts = {text};
    bcir_af_status s;
    run_census(c, &s);
    return s;
  };
  // the oracle's census lowers a chain of 197 and no more (Python's stack, on 3.11 and 3.15 alike): this ABI lowers
  // past it
  CHECK(one(chain(248)) == BCIR_AF_OK);
  CHECK(one(chain(2000)) == BCIR_AF_ERR_DEPTH);  // past this ABI's own bound, refused, not a stack overflow
  std::string deep = "M DEFINITIONS ::= BEGIN\nT ::= ";  // past the parser's bound
  for (int k = 0; k < BCIR_AF_MAX_DEPTH + 1; ++k) deep += "SEQUENCE { a ";
  deep += "INTEGER";
  for (int k = 0; k < BCIR_AF_MAX_DEPTH + 1; ++k) deep += " }";
  CHECK(one(deep + "\nEND\n") == BCIR_AF_ERR_DEPTH);
}

void test_determinism() { CHECK(run_census(worked()) == run_census(worked())); }

struct Counting {
  std::size_t attempts = 0, fail_at = 0, live = 0;
};
void *count_alloc(void *ctx, std::size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  void *q = std::malloc(n ? n : 1);
  if (q) c->live++;
  return q;
}
void *count_realloc(void *ctx, void *q, std::size_t n) {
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
// A census wide enough that its arena is refilled many times, so a refused allocation lands in every phase -- the
// parse, the lowering, the instances, the inventory and the DER of an open type's value.
Case wide() {
  Case c = worked();
  std::string t = "W DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS Pair, Box FROM A { 1 3 6 1 4 1 9 };\n";
  for (int k = 0; k < 160; ++k) {
    std::string n = std::to_string(k);
    t += "T" + n + " ::= SEQUENCE { a INTEGER (0.." + n + "), b IA5String (SIZE (1.." + std::to_string(k + 1) +
         ")) OPTIONAL, ";
    t += "c ENUMERATED { x, y } DEFAULT y, d Box { INTEGER (0.." + n + ") }, e Pair, ";
    t += "f ANY DEFAULT Pair : { left " + n + ", kind c } }\n";
  }
  c.sources.push_back("w");
  c.names.push_back("W");
  c.texts.push_back(t + "END\n");
  return c;
}
void test_the_wide_census_compiles() {
  std::string all = run_census(wide());
  CHECK(all.find("M \"w/W\" {\"status\": \"compiled\", \"types\": 160,") != std::string::npos);
}
void refused_in_turn(const Case &c) {
  std::string all = run_census(c);
  std::vector<bcir_asn1_module> mods;
  for (std::size_t k = 0; k < c.texts.size(); ++k)
    mods.push_back({c.sources[k].data(), 1, c.names[k].data(), 1, c.texts[k].data(), c.texts[k].size()});
  Counting probe;  // one call, its buffer large enough: the allocations of one run
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  std::vector<char> room(all.size() + 1);
  std::size_t used = 0;
  CHECK(bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, BCIR_AL_INVENTORY, &al, room.data(), room.size(),
                         &used) == BCIR_AF_OK);
  CHECK(probe.live == 0 && probe.attempts > 0 && used == all.size());
  for (std::size_t fail = 1; fail <= probe.attempts; ++fail) {
    Counting f;
    f.fail_at = fail;
    bcir_host_allocator fa{&f, count_alloc, count_realloc, count_free};
    std::vector<char> o(all.size() + 1, 'z');
    std::size_t l = 77;
    bcir_af_status got = bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, BCIR_AL_INVENTORY, &fa, o.data(),
                                          o.size(), &l);
    CHECK(got == BCIR_AF_ERR_NOMEM);
    if (got != BCIR_AF_ERR_NOMEM) std::printf("  refusing allocation %zu of %zu: status %d\n", fail, probe.attempts, got);
    CHECK(f.live == 0 && l == 77 && o[0] == 'z');
  }
}
void test_every_allocation_refused_in_turn() {
  refused_in_turn(worked());
  refused_in_turn(wide());
}

void test_no_allocation_outside_the_callers() {
  Counting c;
  bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
  Case w = worked();
  std::vector<bcir_asn1_module> mods;
  for (std::size_t k = 0; k < w.texts.size(); ++k)
    mods.push_back({w.sources[k].data(), 1, w.names[k].data(), 1, w.texts[k].data(), w.texts[k].size()});
  std::string all = run_census(w);
  std::string key_text(kModA);
  for (const bcir_host_allocator *a : {static_cast<const bcir_host_allocator *>(nullptr),
                                       static_cast<const bcir_host_allocator *>(&al)}) {
    std::vector<char> out(all.size() + 4096);
    std::size_t len = 0;
    static Watched watched;
    std::pmr::memory_resource *was = std::pmr::set_default_resource(&watched);
    g_global_news = 0;
    g_watching = true;
    bcir_af_status s = bcir_asn1_census(mods.data(), mods.size(), "w", 1, BCIR_AL_INVENTORY, a, out.data(),
                                        out.size(), &len);
    bcir_af_status k = bcir_asn1_ast_key(key_text.data(), key_text.size(), "a", a, out.data(), out.size(), &len);
    g_watching = false;
    std::pmr::set_default_resource(was);
    CHECK(s == BCIR_AF_OK && k == BCIR_AF_OK);
    CHECK(g_global_news == 0);
    if (g_global_news) std::printf("  %zu global allocations\n", g_global_news);
  }
  CHECK(c.live == 0);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
      std::fprintf(stderr, "test_asn1_lower: cannot read %s\n", argv[1]);
      return 2;
    }
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();  // a case file written with CRLF line ends
      std::printf("%s\n", answer(line).c_str());
    }
    return 0;
  }
  test_the_oracles_census();
  test_the_refusals_of_its_own();
  test_depth();
  test_determinism();
  test_the_wide_census_compiles();
  test_every_allocation_refused_in_turn();
  test_no_allocation_outside_the_callers();
  if (failures) {
    std::printf("test_asn1_lower: %d failures\n", failures);
    return 1;
  }
  std::printf("test_asn1_lower: OK\n");
  return 0;
}
