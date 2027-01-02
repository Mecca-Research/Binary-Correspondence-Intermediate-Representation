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
//   census-read FLAGS ORDER COUNT (SOURCE NAME TEXT READS)...   bcir_asn1_census_read, READS a number for each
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
  std::vector<unsigned> reads;  // one for each module, or none at all: `bcir_asn1_census`
  std::string order;
  unsigned flags = 0;
};

bcir_af_status census(const Case &c, const bcir_host_allocator *al, std::vector<char> &out, std::size_t &len) {
  std::vector<bcir_asn1_module> mods(c.texts.size());
  for (std::size_t k = 0; k < mods.size(); ++k)
    mods[k] = {c.sources[k].data(), c.sources[k].size(), c.names[k].data(), c.names[k].size(), c.texts[k].data(),
               c.texts[k].size()};
  for (;;) {
    bcir_af_status s =
        c.reads.empty()
            ? bcir_asn1_census(mods.data(), mods.size(), c.order.data(), c.order.size(), c.flags, al, out.data(),
                               out.size(), &len)
            : bcir_asn1_census_read(mods.data(), c.reads.data(), mods.size(), c.order.data(), c.order.size(), c.flags,
                                    al, out.data(), out.size(), &len);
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
  } else if (mode == "census" || mode == "census-read") {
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
      if (mode == "census-read") {
        unsigned reads = 0;
        if (!(words >> reads)) return "malformed";
        c.reads.push_back(reads);
      }
    }
    if (mode == "census-read" && c.reads.empty()) return "malformed";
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
// Templates of each kind that one module writes and another uses (X.683), under names past any string's inline buffer:
// actuals of each kind, some handed on, a list that leads back to itself and a type that does so by way of a template;
// and a module that uses them wrongly.
const char kModLibrary[] =
    "Library-Of-The-Templates DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
    "EXPORTS A-Pair-Of-A-Type {}, a-number-of-a-kind {}, Some-Numbers-Of-A-Kind {}, A-CLASS-OF-A-KIND {},\n"
    "  an-object-of-a-class {}, Some-Objects-Of-A-Class {}, A-List-Of-A-Type {}, A-NUMBERED-CLASS;\n"
    "A-Number-Of-The-Library ::= INTEGER (0..7)\n"
    "A-Pair-Of-A-Type { A-Type-For-The-Pair, INTEGER : a-number-for-the-pair } ::= SEQUENCE {\n"
    "  first-component-of-the-pair A-Type-For-The-Pair,\n"
    "  second-component-of-the-pair INTEGER (0..a-number-for-the-pair) DEFAULT a-number-for-the-pair,\n"
    "  third-component-of-the-pair [7] SEQUENCE { COMPONENTS OF A-Record-Of-A-Type { A-Type-For-The-Pair } } OPTIONAL }\n"
    "A-Record-Of-A-Type { A-Type-For-The-Record } ::= SEQUENCE {\n"
    "  component-of-the-record A-Type-For-The-Record, number-of-the-record [1] A-Number-Of-The-Library }\n"
    "A-List-Of-A-Type { A-Type-For-The-List } ::= SEQUENCE {\n"
    "  first-of-the-list A-Type-For-The-List, rest-of-the-list A-List-Of-A-Type { A-Type-For-The-List } OPTIONAL }\n"
    "a-number-of-a-kind { INTEGER : a-number-for-the-kind } REAL ::= { mantissa a-number-for-the-kind, base 10, exponent 0 }\n"
    "Some-Numbers-Of-A-Kind { INTEGER : Numbers-For-The-Kind } INTEGER ::= { 1 | 2 | Numbers-For-The-Kind }\n"
    "A-CLASS-OF-A-KIND { A-Type-For-The-Class } ::= CLASS {\n"
    "  &identifier-of-the-class A-Type-For-The-Class UNIQUE, &Type-Of-The-Class OPTIONAL }\n"
    "A-NUMBERED-CLASS ::= A-CLASS-OF-A-KIND { A-Number-Of-The-Library }\n"
    "an-object-of-a-class { A-Type-For-The-Object, A-Number-Of-The-Library : number-for-the-object } A-NUMBERED-CLASS ::= {\n"
    "  &identifier-of-the-class number-for-the-object, &Type-Of-The-Class A-Type-For-The-Object }\n"
    "Some-Objects-Of-A-Class { A-NUMBERED-CLASS : an-object-for-the-set, A-NUMBERED-CLASS : Objects-For-The-Set }\n"
    "  A-NUMBERED-CLASS ::= { an-object-for-the-set | Objects-For-The-Set, ... }\n"
    "END\n";
const char kModUsers[] =
    "Users-Of-The-Templates DEFINITIONS IMPLICIT TAGS ::= BEGIN\n"
    "IMPORTS A-Pair-Of-A-Type {}, a-number-of-a-kind {}, Some-Numbers-Of-A-Kind {}, A-CLASS-OF-A-KIND {},\n"
    "  an-object-of-a-class {}, Some-Objects-Of-A-Class {}, A-List-Of-A-Type {}, A-NUMBERED-CLASS\n"
    "  FROM Library-Of-The-Templates;\n"
    "A-Number-Of-The-Library ::= BOOLEAN\n"
    "A-Choice-Of-The-Users ::= CHOICE { a-number-of-the-users INTEGER, a-truth-of-the-users [1] A-Number-Of-The-Library }\n"
    "A-Pair-Of-The-Users ::= A-Pair-Of-A-Type { [5] A-Choice-Of-The-Users, 255 }\n"
    "A-List-Of-The-Users ::= A-List-Of-A-Type { SEQUENCE { a-component-that-is-named-here INTEGER } }\n"
    "Some-Numbers-Of-The-Users ::= Some-Numbers-Of-A-Kind { { 4..6 | 9 } }\n"
    "Objects-Of-The-Users A-NUMBERED-CLASS ::= { an-object-of-a-class { NULL, 3 } | an-object-of-a-class { A-Pair-Of-The-Users, 4 } }\n"
    "A-Table-Of-The-Users ::= SEQUENCE {\n"
    "  identifier-in-the-table A-NUMBERED-CLASS.&identifier-of-the-class\n"
    "    ({Some-Objects-Of-A-Class { an-object-of-a-class { A-Number-Of-The-Library, 2 }, { Objects-Of-The-Users } }}),\n"
    "  number-in-the-table REAL DEFAULT a-number-of-a-kind { 12 },\n"
    "  back-in-the-table [2] A-Pair-Of-A-Type { A-Table-Of-The-Users, 1 } OPTIONAL }\n"
    "END\n";
const char kModMisuser[] =
    "Misuser-Of-The-Templates DEFINITIONS ::= BEGIN\n"
    "IMPORTS A-Pair-Of-A-Type {} FROM Library-Of-The-Templates;\n"
    "A-Pair-Of-The-Misuser ::= A-Pair-Of-A-Type { BOOLEAN, BOOLEAN }\n"
    "END\n";
const char kTemplatesCensus[] =
    "M \"w/Library-Of-The-Templates\" {\"status\": \"compiled\", \"types\": 1, \"digest\": "
    "\"4f50fa21bf585a62eb4f3b01c6735f1960503a694bb61fcceb2318ccb97816f4\"}\n"
    "M \"w/Users-Of-The-Templates\" {\"status\": \"compiled\", \"types\": 6, \"digest\": "
    "\"8ca29b8d33bceb9948bfdf58953e42aa17112812cf4062db2ab7f188473c30e1\"}\n"
    "M \"w/Misuser-Of-The-Templates\" {\"status\": \"refused\", \"stage\": \"lower\", \"message\": "
    "\"A-Pair-Of-The-Misuser[A-Pair-Of-A-Type]: the actual for a-number-for-the-pair must be a value (X.683 9.6)\"}\n";

// What `census([A, B, C])` gives -- each row the oracle's, each inventory line its `type_inventory` (the parity test
// holds the same modules to the oracle).
const char kWorkedCensus[] =
    "M \"w/A\" {\"status\": \"compiled\", \"types\": 3, \"digest\": "
    "\"c66e0a60969ce39a9bf581baee415c2458e7110079e51a1f5a8cdeeef138eca0\"}\n"
    "N 31\n"
    "I Holder = Sequence[-](id:Primitive:OBJECT IDENTIFIER#dc3ffb29b62f5543:CONTEXT:0:I:|val:OpenType:"
    "ALG&Type#d746445af3bfe0ab:CONTEXT:1:E:)\n"
    "I Kind = Primitive[-]U10{a=0,b=5|...|c=1}\n"
    "I Pair = Sequence[-]+(left:Primitive:INTEGER#29decd4ceb66e0de:CONTEXT:0:I:|right:Primitive:OCTET "
    "STRING#2c7e3299b9c4d106:CONTEXT:1:I:O|kind:Primitive:ENUMERATED#184ed547113ba050:CONTEXT:2:I:D=5|[[3]]:Sequence:"
    "Pair.group#9c14ed030fba417b:-:OXG=more)\n"
    "M \"w/B\" {\"status\": \"compiled\", \"types\": 3, \"digest\": "
    "\"a1bb86d5da0f21eff6e1fc93e135d553568ba1ffcb659e8962cdc6fdd72a6549\"}\n"
    "N 21\n"
    "I Boxed = Sequence[-](item:Sequence:Pair#86ed6d005cd4da6f:CONTEXT:0:E:|tail:SequenceOf:SEQUENCE OF "
    "TYPE#7b4621d977eec98c:CONTEXT:1:I:)\n"
    "I Choice = Choice[-](pair:Sequence:Pair#1b4872c11977ed17:CONTEXT:0:I:|holder:Sequence:Holder#ff60ca92d82df8ec:"
    "CONTEXT:1:I:|raw:OpenType:ANY#573b0801a8b64d60:CONTEXT:2:E:)\n"
    "I Opened = Sequence[-](v:OpenType:ANY#573b0801a8b64d60:-:D=b'\\x05\\x00')\n"
    "M \"w/C\" {\"status\": \"refused\", \"stage\": \"lower\", \"message\": \"T: 'a' and 'b' share the tag INTEGER ("
    "X.680 29.3)\"}\n";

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
Case templates() {
  Case c;
  for (const char *t : {kModLibrary, kModUsers, kModMisuser}) {
    c.sources.push_back("w");
    c.names.push_back(std::string(t, std::strcspn(t, " ")));
    c.texts.push_back(t);
  }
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
  got = run_census(templates());
  CHECK(got == kTemplatesCensus);
  if (got != kTemplatesCensus) std::printf("got:\n%s\n", got.c_str());
  Case one;  // a module importing what no module of the census carries
  one.sources = {"s"};
  one.names = {"M"};
  one.texts = {"M DEFINITIONS ::= BEGIN\nIMPORTS X FROM Nowhere;\nT ::= X\nEND\n"};
  CHECK(run_census(one) ==
        "M \"s/M\" {\"status\": \"refused\", \"stage\": \"import\", \"message\": \"imports Nowhere, which no corpus "
        "source carries\"}\n");
  one.flags = BCIR_AL_ABSENT;  // read without it: refused where a type needs what it has, and compiled where none does
  one.texts = {"M DEFINITIONS ::= BEGIN\nIMPORTS X FROM Nowhere;\nT ::= SEQUENCE { x X }\nEND\n"};
  CHECK(run_census(one) ==
        "M \"s/M\" {\"status\": \"refused\", \"stage\": \"lower\", \"message\": \"module M: 'X' is imported from "
        "Nowhere, which is not available\"}\n");
  one.texts = {"M DEFINITIONS ::= BEGIN\nIMPORTS X FROM Nowhere;\nT ::= NULL\nEND\n"};
  CHECK(run_census(one).find("M \"s/M\" {\"status\": \"compiled\", \"types\": 1, ") == 0);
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
        "upper_open=false)]),value_set=false)],iri=null,instructions=[],exported_templates=[])");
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
  CHECK(bcir_asn1_census(&m, 1, nullptr, 0, 4u, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_ARG);  // a flag unknown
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

// A form of an earlier edition (`parser.EARLIER`): read for the module whose read names it, and for no other.
void test_a_module_is_read_as_the_caller_names_it() {
  const std::string head = " DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
                           "S ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN, c OCTET STRING }\n"
                           "T ::= S (WITH COMPONENTS {..., a ABSENT} | WITH COMPONENTS {..., a PRESENT, ";
  const std::string odd = head + "b (CONSTRAINED BY {-- as the text says --})})\nEND\n";
  const std::string plain = head + "b})\nEND\n";
  const std::string held = head + "c (CONTAINING INTEGER)})\nEND\n";
  const std::string left_out = " DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
                               "S ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN }\n"
                               "T ::= S (WITH COMPONENTS {..., a PRESENT} EXCEPT "
                               "WITH COMPONENTS {..., b (CONSTRAINED BY {-- as the text says --})})\nEND\n";
  auto rows = [](std::initializer_list<std::string> bodies, const unsigned *reads, bcir_af_status *status = nullptr) {
    std::vector<std::string> names, texts;
    for (const std::string &body : bodies) {
      names.push_back(std::string(1, static_cast<char>('E' + names.size())));
      texts.push_back(names.back() + body);
    }
    std::vector<bcir_asn1_module> mods;
    for (std::size_t k = 0; k < texts.size(); ++k)
      mods.push_back({"s", 1, names[k].data(), 1, texts[k].data(), texts[k].size()});
    std::vector<char> out(8192, 'z');
    std::size_t len = 99;
    const bcir_af_status s = bcir_asn1_census_read(mods.data(), reads, mods.size(), nullptr, 0, BCIR_AL_INVENTORY,
                                                   nullptr, out.data(), out.size(), &len);
    if (status) *status = s;
    if (s != BCIR_AF_OK) CHECK(len == 99 && out[0] == 'z');  // nothing written on a refusal of the call
    return s == BCIR_AF_OK ? std::string(out.data(), len) : std::string();
  };
  auto has = [](const std::string &text, const char *part) { return text.find(part) != std::string::npos; };
  const char *const alone = "is written alone, without an extension marker or another element (X.680 51.8.3)";
  const unsigned none = 0, named = BCIR_AL_READ_USER_DEFINED_BESIDE, unknown = 2u;
  // no read, and a read of nothing, are the census as X.680 (02/2021) has it
  const std::string refused = rows({odd}, nullptr);
  CHECK(has(refused, "\"status\": \"refused\", \"stage\": \"parse\"") && has(refused, alone));
  CHECK(rows({odd}, &none) == refused);
  // named, the module is read, and says what it says without the constraint that no model reads
  const std::string read = rows({odd}, &named);
  CHECK(has(read, "\"status\": \"compiled\"") && !has(read, "refused"));
  CHECK(read == rows({plain}, nullptr) && read == rows({plain}, &named));
  // a contents constraint beside another element, and what an EXCEPT leaves out, are refused under the name too
  CHECK(has(rows({held}, &named), alone) && rows({held}, &named) == rows({held}, nullptr));
  CHECK(has(rows({left_out}, &named), alone) && rows({left_out}, &named) == rows({left_out}, nullptr));
  // each module by its own read: the first of two is read so, and the second is not
  const unsigned first[2] = {named, none}, second[2] = {none, named}, both[2] = {named, named};
  auto count = [](const std::string &text, const char *part) {
    std::size_t n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
    return n;
  };
  const std::string one = rows({odd, odd}, first), other = rows({odd, odd}, second);
  CHECK(count(one, "\"status\": \"compiled\"") == 1 && count(one, "\"status\": \"refused\"") == 1);
  CHECK(has(one, "M \"s/E\" {\"status\": \"compiled\"") && has(one, "M \"s/F\" {\"status\": \"refused\""));
  CHECK(has(other, "M \"s/E\" {\"status\": \"refused\"") && has(other, "M \"s/F\" {\"status\": \"compiled\""));
  CHECK(count(rows({odd, odd}, both), "\"status\": \"compiled\"") == 2);
  // a read that is none of them is the caller's mistake, whichever module has it
  bcir_af_status s = BCIR_AF_OK;
  CHECK(rows({plain}, &unknown, &s).empty() && s == BCIR_AF_ERR_ARG);
  const unsigned late[2] = {named, named | unknown};
  CHECK(rows({plain, plain}, late, &s).empty() && s == BCIR_AF_ERR_ARG);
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
  // the oracle's census lowers a chain of 160 and few more (Python's stack, on 3.11 to 3.15): this ABI lowers past it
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
// What X.683 8 asks of a template is found by going through it a set number of times: however many dummies it has, however
// long a chain of templates it begins, and however many lead back to one another by way of one that has an end. The memory
// is counted, which every reading of the notation takes some of.
struct Weighing {
  std::size_t used = 0;
};
void *weigh_alloc(void *ctx, std::size_t n) {
  static_cast<Weighing *>(ctx)->used += n;
  return static_cast<Weighing *>(ctx)->used > (std::size_t{1} << 30) ? nullptr : std::malloc(n ? n : 1);
}
void *weigh_realloc(void *ctx, void *q, std::size_t n) {
  static_cast<Weighing *>(ctx)->used += n;
  return static_cast<Weighing *>(ctx)->used > (std::size_t{1} << 30) ? nullptr : std::realloc(q, n ? n : 1);
}
void weigh_free(void *, void *q) { std::free(q); }
std::string governed(int count) {  // P {G0 : v0, G1 : v1, ...} ::= SEQUENCE { a0 [0] G0 DEFAULT v0, ... }
  std::string types, params, parts;
  for (int k = 0; k < count; ++k) {
    std::string n = std::to_string(k), comma = k ? ", " : "";
    types += "G" + n + " ::= INTEGER (0.." + n + ")\n";
    params += comma + "G" + n + " : v" + n;
    parts += comma + "a" + n + " [" + n + "] G" + n + " DEFAULT v" + n;
  }
  return "M DEFINITIONS ::= BEGIN\n" + types + "P {" + params + "} ::= SEQUENCE { " + parts + " }\nEND\n";
}
std::string templates_in_a_row(int count, bool back) {  // T0 {X} ::= SEQUENCE { x X, t T1 {X} } ..., the last to the first
  std::string t = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n";
  for (int k = 0; k < count; ++k)
    t += "T" + std::to_string(k) + " {X} ::= SEQUENCE { x X, t T" + std::to_string(k + 1) + " {X} }\n";
  return t + "T" + std::to_string(count) + (back ? " {X} ::= CHOICE { x X, t T0 {X} }" : " {X} ::= SEQUENCE { x X }") +
         "\nEND\n";
}
void test_templates_cost_in_proportion() {
  auto weight = [](const std::string &text) {
    Weighing w;
    bcir_host_allocator al{&w, weigh_alloc, weigh_realloc, weigh_free};
    Case c;
    c.sources = {"s"};
    c.names = {"M"};
    c.texts = {text};
    bcir_af_status s;
    run_census(c, &s, &al);
    CHECK(s == BCIR_AF_OK);
    return w.used;
  };
  for (auto make : {+[](int n) { return governed(n); }, +[](int n) { return templates_in_a_row(n, false); },
                    +[](int n) { return templates_in_a_row(n, true); }}) {
    const std::size_t few = weight(make(500)), many = weight(make(2000));
    CHECK(many < 6 * few);
    if (many >= 6 * few) std::printf("  %zu octets for 500 and %zu for 2000\n", few, many);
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
std::vector<bcir_asn1_module> modules_of(const Case &c) {
  std::vector<bcir_asn1_module> mods;
  for (std::size_t k = 0; k < c.texts.size(); ++k)
    mods.push_back({c.sources[k].data(), c.sources[k].size(), c.names[k].data(), c.names[k].size(), c.texts[k].data(),
                    c.texts[k].size()});
  return mods;
}
void refused_in_turn(const Case &c) {
  std::string all = run_census(c);
  std::vector<bcir_asn1_module> mods = modules_of(c);
  Counting probe;  // one call, its buffer large enough: the allocations of one run
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  std::vector<char> room(all.size() + 1);
  std::size_t used = 0;
  CHECK(bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, c.flags, &al, room.data(), room.size(), &used) ==
        BCIR_AF_OK);
  CHECK(probe.live == 0 && probe.attempts > 0 && used == all.size());
  for (std::size_t fail = 1; fail <= probe.attempts; ++fail) {
    Counting f;
    f.fail_at = fail;
    bcir_host_allocator fa{&f, count_alloc, count_realloc, count_free};
    std::vector<char> o(all.size() + 1, 'z');
    std::size_t l = 77;
    bcir_af_status got =
        bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, c.flags, &fa, o.data(), o.size(), &l);
    CHECK(got == BCIR_AF_ERR_NOMEM);
    if (got != BCIR_AF_ERR_NOMEM) std::printf("  refusing allocation %zu of %zu: status %d\n", fail, probe.attempts, got);
    CHECK(f.live == 0 && l == 77 && o[0] == 'z');
  }
}
void test_every_allocation_refused_in_turn() {
  refused_in_turn(worked());
  refused_in_turn(templates());
  refused_in_turn(wide());
}

void test_no_allocation_outside_the_callers() {
  Counting c;
  bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
  for (const Case &w : {worked(), templates()}) {
    std::vector<bcir_asn1_module> mods = modules_of(w);
    std::string all = run_census(w);
    for (const bcir_host_allocator *a : {static_cast<const bcir_host_allocator *>(nullptr),
                                         static_cast<const bcir_host_allocator *>(&al)}) {
      std::vector<char> out(all.size() + 32768);
      std::size_t len = 0;
      static Watched watched;
      std::pmr::memory_resource *was = std::pmr::set_default_resource(&watched);
      g_global_news = 0;
      g_watching = true;
      bcir_af_status s =
          bcir_asn1_census(mods.data(), mods.size(), "w", 1, w.flags, a, out.data(), out.size(), &len);
      bcir_af_status k = BCIR_AF_OK;
      for (const bcir_asn1_module &m : mods)
        if (k == BCIR_AF_OK) k = bcir_asn1_ast_key(m.text, m.text_len, "a", a, out.data(), out.size(), &len);
      g_watching = false;
      std::pmr::set_default_resource(was);
      CHECK(s == BCIR_AF_OK && k == BCIR_AF_OK);
      CHECK(g_global_news == 0);
      if (g_global_news) std::printf("  %zu global allocations\n", g_global_news);
    }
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
  test_a_module_is_read_as_the_caller_names_it();
  test_depth();
  test_determinism();
  test_templates_cost_in_proportion();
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
