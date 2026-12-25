//===- test_asn1_front.cpp - the ASN.1 front end's contracts, and its text driver --------------------------------===//
//
// PORT-9 (bcir_asn1_front.h). Without arguments: the facade's contracts -- a worked module printed as the oracle
// prints it, a refusal in the oracle's words at the oracle's position, every refusal of the ABI's own (ARG, SIZE,
// TEXT, DEPTH, CAPACITY), determinism, and every allocation of a run refused in turn (NOMEM, nothing written, nothing
// left live). Prints `test_asn1_front: OK`.
//
// With FILE: each line of FILE is one case, `SOURCE TEXT`, both in hex (`-` spells the empty text), and the answer
// is one line, `STATUS LENGTH OUT`: the facade's status, `*out_len`, and the octets it wrote, in hex (`-` for none).
// bcir/tests/test_cpp_asn1_front.py writes the cases and holds the answers to `print_module(parse_module(...))`.
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory_resource>
#include <new>
#include <string>
#include <vector>

#include "bcir_asn1_front.h"

// The global heap, watched: while `g_watching`, every operator new counts, and so does every use of the default
// memory resource (`Watched` below). The facade allocates from its caller's allocator alone (and libc's, for a NULL
// one), so a call watched counts none -- not a string copied with the default memory resource (a polymorphic
// allocator copied by a copy constructor is the default one), nor a std::string.
static std::size_t g_global_news = 0;
static bool g_watching = false;
// Never inlined: GCC 15 and later, seeing this free() at a call site whose block came from operator new, call the
// pair mismatched (-Wmismatched-new-delete); out of line, each call site is the matched new and delete it is.
[[gnu::noinline]] void *operator new(std::size_t n) {
  if (g_watching) g_global_news++;
  if (void *p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
// The aligned forms are the runtime's own, left paired with its aligned delete (MinGW's frees with _aligned_free);
// the default memory resource, which is where an aligned request from a polymorphic allocator goes, is watched
// beside them.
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
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      failures++;                                                         \
    }                                                                     \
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

struct Answer {
  bcir_af_status status;
  std::string text;
};

// The facade, with a buffer grown to what it asks for: a CAPACITY answer is followed by one more call, sized.
Answer run(const std::string &text, const char *source, const bcir_host_allocator *al = nullptr) {
  std::vector<char> out(64);
  for (;;) {
    std::size_t len = 0;
    bcir_af_status s = bcir_asn1_print_module(text.data(), text.size(), source, al, out.data(), out.size(), &len);
    if (s == BCIR_AF_ERR_CAPACITY && len >= out.size()) {
      out.assign(len + 1, '\0');
      continue;
    }
    if (s == BCIR_AF_OK || s == BCIR_AF_ERR_SYNTAX) return {s, std::string(out.data(), len)};
    return {s, std::string()};
  }
}

std::string answer(const std::string &line) {
  std::size_t space = line.find(' ');
  std::string source, text;
  if (space == std::string::npos || !unhex(line.substr(0, space), source) || !unhex(line.substr(space + 1), text))
    return "malformed";
  std::vector<char> out(text.size() * 4 + 4096);
  std::size_t len = 0;
  bcir_af_status s;
  for (;;) {
    s = bcir_asn1_print_module(text.data(), text.size(), source.c_str(), nullptr, out.data(), out.size(), &len);
    if (s != BCIR_AF_ERR_CAPACITY) break;
    out.assign(len + 1, '\0');
  }
  bool wrote = s == BCIR_AF_OK || s == BCIR_AF_ERR_SYNTAX;
  return std::to_string(static_cast<int>(s)) + " " + std::to_string(wrote ? len : 0) + " " +
         hex(out.data(), wrote ? len : 0);
}

// --- the contracts ---------------------------------------------------------------------------------------------

const char kWorked[] =
    "Worked { 1 2 3 } DEFINITIONS IMPLICIT TAGS ::= BEGIN\n"
    "IMPORTS Name FROM Other { 1 4 } ;\n"
    "Kind ::= ENUMERATED { a, b(5), ..., c }\n"
    "Pair ::= SEQUENCE { left INTEGER (0..255), right [0] OCTET STRING (SIZE (1..8)) OPTIONAL,\n"
    "  ..., [[ more BOOLEAN DEFAULT TRUE ]] }\n"
    "Flags ::= BIT STRING { x(0), y(1) }\n"
    "list SEQUENCE OF Pair ::= { { left 1 }, { left 2, right '0A'H } }\n"
    "mask BIT STRING ::= '1010'B\n"
    "ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }\n"
    "algs ALG ::= { ID { 1 2 } TYPE INTEGER }\n"
    "Algs ALG ::= { algs, ... }\n"
    "Holder ::= SEQUENCE { id ALG.&id ({Algs}), val ALG.&Type ({Algs}{@id}) }\n"
    "END\n";

// What `print_module(parse_module(kWorked))` prints (the parity test holds the same module to the oracle).
const char kWorkedPrinted[] =
    "Worked { 1 2 3 }\n"
    "DEFINITIONS IMPLICIT TAGS ::= BEGIN\n"
    "\n"
    "EXPORTS ALL;\n"
    "IMPORTS Name FROM Other { 1 4 };\n"
    "\n"
    "Kind ::= ENUMERATED { a(0), b(5), ..., c(1) }\n"
    "\n"
    "Pair ::= SEQUENCE {\n"
    "    left INTEGER (0..255),\n"
    "    right [0] OCTET STRING (SIZE (1..8)) OPTIONAL,\n"
    "    ...,\n"
    "    [[ more BOOLEAN DEFAULT TRUE ]]\n"
    "}\n"
    "\n"
    "Flags ::= BIT STRING { x(0), y(1) }\n"
    "\n"
    "list SEQUENCE OF Pair ::= { { left 1 }, { left 2, right '0A'H } }\n"
    "\n"
    "mask BIT STRING ::= 'A'H\n"
    "\n"
    "ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [ TYPE &Type ] }\n"
    "\n"
    "algs ALG ::= { ID { 1 2 } TYPE INTEGER }\n"
    "\n"
    "Algs ALG ::= { algs, ... }\n"
    "\n"
    "Holder ::= SEQUENCE {\n"
    "    id ALG.&id ({Algs}),\n"
    "    val ALG.&Type ({Algs}{@id})\n"
    "}\n"
    "\n"
    "END\n";

void test_the_oracles_text() {
  Answer a = run(kWorked, "worked.asn1");
  CHECK(a.status == BCIR_AF_OK);
  CHECK(a.text == kWorkedPrinted);
  if (a.text != kWorkedPrinted) std::printf("got:\n%s\n", a.text.c_str());
  Answer again = run(a.text, "printed.asn1");  // the printed form is a fixed point
  CHECK(again.status == BCIR_AF_OK && again.text == a.text);
  Answer zero = run("M DEFINITIONS ::= BEGIN\n  a INTEGER ::= 01\nEND\n", "z.asn1");
  CHECK(zero.status == BCIR_AF_ERR_SYNTAX);
  CHECK(zero.text == "z.asn1:2:17: number '01' has a leading zero (X.680 12.8)");
  Answer tail = run("M DEFINITIONS ::= BEGIN END N", nullptr);
  CHECK(tail.status == BCIR_AF_ERR_SYNTAX && tail.text == "<asn1>:1:29: unexpected 'N' after END");
  Answer quote = run("M DEFINITIONS ::= BEGIN a INTEGER ::= 'x'Z END", "q");
  CHECK(quote.status == BCIR_AF_ERR_SYNTAX &&
        quote.text == "q:1:39: a '...' literal must be followed by B or H (X.680 12.10/12.12)");
  Answer which = run("M DEFINITIONS ::= BEGIN \x7f END", "c");
  CHECK(which.status == BCIR_AF_ERR_SYNTAX && which.text == "c:1:25: unexpected character '\\x7f'");
}

void test_the_refusals_of_its_own() {
  char out[8] = "unset";
  std::size_t len = 99;
  const char *text = "M DEFINITIONS ::= BEGIN END";
  std::size_t n = std::strlen(text);
  CHECK(bcir_asn1_print_module(text, n, nullptr, nullptr, out, sizeof out, nullptr) == BCIR_AF_ERR_ARG);
  CHECK(bcir_asn1_print_module(nullptr, 1, nullptr, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_ARG);
  CHECK(bcir_asn1_print_module(text, n, nullptr, nullptr, nullptr, 8, &len) == BCIR_AF_ERR_ARG);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_asn1_print_module(text, n, nullptr, &broken, out, sizeof out, &len) == BCIR_AF_ERR_ARG);
  CHECK(len == 99 && std::strcmp(out, "unset") == 0);  // nothing written on an argument refusal
  CHECK(bcir_asn1_print_module(text, BCIR_AF_MAX_BYTES + 1u, nullptr, nullptr, out, sizeof out, &len) ==
        BCIR_AF_ERR_SIZE);
  CHECK(len == 99);
  // UTF-8: an overlong form, a surrogate, past U+10FFFF, a truncated sequence, a stray continuation octet
  for (const char *bad : {"\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE2\x82", "\x80", "\xF8\x88\x80\x80\x80"}) {
    std::string t = std::string("M DEFINITIONS ::= BEGIN -- ") + bad + "\nEND\n";
    CHECK(bcir_asn1_print_module(t.data(), t.size(), nullptr, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_TEXT);
  }
  CHECK(len == 99);
  // a sequence cut short at the very end of the text, where the octet after it -- not the text's -- would complete it
  const char cut[] = "M DEFINITIONS ::= BEGIN END -- \xE2\x82\x82";
  CHECK(bcir_asn1_print_module(cut, sizeof cut - 2, nullptr, nullptr, out, sizeof out, &len) == BCIR_AF_ERR_TEXT);
  CHECK(len == 99);
  // the empty text: the oracle's refusal at 1:1
  Answer empty = run("", "e");
  CHECK(empty.status == BCIR_AF_ERR_SYNTAX && empty.text == "e:1:1: expected typereference, found ''");
  // capacity: the length reported, nothing else written; exactly the length is enough (no NUL)
  std::string printed = run(text, nullptr).text;
  std::vector<char> small(printed.size() - 1, 'z');
  CHECK(bcir_asn1_print_module(text, n, nullptr, nullptr, small.data(), small.size(), &len) == BCIR_AF_ERR_CAPACITY);
  CHECK(len == printed.size() && small[0] == 'z');
  CHECK(bcir_asn1_print_module(text, n, nullptr, nullptr, nullptr, 0, &len) == BCIR_AF_ERR_CAPACITY);
  CHECK(len == printed.size());
  std::vector<char> exact(printed.size(), 'z');
  CHECK(bcir_asn1_print_module(text, n, nullptr, nullptr, exact.data(), exact.size(), &len) == BCIR_AF_OK);
  CHECK(len == printed.size() && std::string(exact.data(), len) == printed);
  std::vector<char> roomy(printed.size() + 1, 'z');
  CHECK(bcir_asn1_print_module(text, n, nullptr, nullptr, roomy.data(), roomy.size(), &len) == BCIR_AF_OK);
  CHECK(roomy[len] == '\0');
}

std::string nested_sequences(int depth) {
  std::string t = "M DEFINITIONS ::= BEGIN\nT ::= ";
  for (int k = 0; k < depth; ++k) t += "SEQUENCE { a ";
  t += "INTEGER";
  for (int k = 0; k < depth; ++k) t += " }";
  return t + "\nEND\n";
}
std::string nested_values(int depth) {
  std::string t = "M DEFINITIONS ::= BEGIN\nv Values ::= ";  // `T` alone would name a class: an object
  for (int k = 0; k < depth; ++k) t += "{ ";
  t += "1";
  for (int k = 0; k < depth; ++k) t += " }";
  return t + "\nEND\n";
}
std::string nested_constraints(int depth) {
  std::string t = "M DEFINITIONS ::= BEGIN\nT ::= INTEGER ";
  for (int k = 0; k < depth; ++k) t += "(";
  t += "1";
  for (int k = 0; k < depth; ++k) t += ")";
  return t + "\nEND\n";
}
std::string nested_tags(int depth) {
  std::string t = "M DEFINITIONS ::= BEGIN\nT ::= ";
  for (int k = 0; k < depth; ++k) t += "[" + std::to_string(k) + "] ";
  return t + "NULL\nEND\n";
}

void test_depth() {
  for (auto make : {nested_sequences, nested_values, nested_constraints, nested_tags}) {
    CHECK(run(make(BCIR_AF_MAX_DEPTH / 2), nullptr).status == BCIR_AF_OK);
    CHECK(run(make(BCIR_AF_MAX_DEPTH + 1), nullptr).status == BCIR_AF_ERR_DEPTH);
    CHECK(run(make(100000), nullptr).status == BCIR_AF_ERR_DEPTH);
  }
  // a depth refusal is not a syntax refusal a backtracking reading may swallow: inside a braced value's readings
  std::string inner = "M DEFINITIONS ::= BEGIN\nv Values ::= { a ";
  for (int k = 0; k < BCIR_AF_MAX_DEPTH + 1; ++k) inner += "SEQUENCE { b ";  // `Type : Value`, tried and caught
  inner += "NULL";
  for (int k = 0; k < BCIR_AF_MAX_DEPTH + 1; ++k) inner += " }";
  inner += " : NULL }\nEND\n";
  CHECK(run(inner, nullptr).status == BCIR_AF_ERR_DEPTH);
}

void test_determinism() {
  Answer a = run(kWorked, "d"), b = run(kWorked, "d");
  CHECK(a.status == b.status && a.text == b.text);
}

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

void refused_in_turn(const std::string &text, bcir_af_status want) {
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  std::vector<char> out(text.size() * 4 + 4096, 'z');
  std::size_t len = 0;
  CHECK(bcir_asn1_print_module(text.data(), text.size(), "n", &al, out.data(), out.size(), &len) == want);
  CHECK(probe.live == 0 && probe.attempts > 0);
  for (std::size_t fail = 1; fail <= probe.attempts; ++fail) {
    Counting c;
    c.fail_at = fail;
    bcir_host_allocator f{&c, count_alloc, count_realloc, count_free};
    std::vector<char> o(out.size(), 'z');
    std::size_t l = 77;
    CHECK(bcir_asn1_print_module(text.data(), text.size(), "n", &f, o.data(), o.size(), &l) == BCIR_AF_ERR_NOMEM);
    CHECK(c.live == 0 && l == 77 && o[0] == 'z');
  }
}

void test_every_allocation_refused_in_turn() {
  refused_in_turn(kWorked, BCIR_AF_OK);
  refused_in_turn("M DEFINITIONS ::= BEGIN\nT ::= SEQUENCE { a INTEGER, b }\nEND\n", BCIR_AF_ERR_SYNTAX);
  // past the arena's largest class: a component list and a printed module the caller's allocator serves directly
  std::string wide = "W DEFINITIONS ::= BEGIN\nT ::= SEQUENCE {\n";
  for (int k = 0; k < 12000; ++k) wide += (k ? ",\n c" : " c") + std::to_string(k) + " INTEGER";
  wide += "\n}\nEND\n";
  // its every allocation refused in turn too: past the first chunks the arena refills from the caller's allocator,
  // so a refusal lands inside a tree node's allocation (libFuzzer's first finding: the slot a node reserves was left
  // empty, and destroyed)
  refused_in_turn(wide, BCIR_AF_OK);
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  Answer a = run(wide, "w", &al);
  CHECK(a.status == BCIR_AF_OK && probe.live == 0);
  Answer refused = run("W DEFINITIONS ::= BEGIN\nT ::= SEQUENCE {" + wide.substr(wide.find('{') + 1, 200000) + " +",
                       "w", &al);
  CHECK(refused.status == BCIR_AF_ERR_SYNTAX && probe.live == 0);
}

// Names past any string's inline buffer, in every place the parser copies one: references, a class and its fields,
// its syntax, an object, an enumeration's numbers, a parameter list, imports; and a refusal quoting a long token.
const char kLong[] =
    "A-Module-Whose-Name-Is-Long { iso-organization-identifier(1) 2 } DEFINITIONS ::= BEGIN\n"
    "EXPORTS A-Long-Holder, A-Long-Parameterized-Type {}, a-long-parameterized-value {};\n"
    "IMPORTS A-Very-Long-Imported-Type-Name, A-Very-Long-Imported-Template {}, a-very-long-imported-template {}\n"
    "  FROM Another-Long-Module-Name { 1 2 3 a-parameterized-arc-of-a-module(a-long-parameterized-value { 5 }) } ;\n"
    "A-CLASS-WITH-A-LONG-NAME ::= CLASS { &a-long-field-identifier OBJECT IDENTIFIER UNIQUE, "
    "&A-Long-Type-Field-Name OPTIONAL, &a-variable-typed-value &A-Long-Type-Field-Name OPTIONAL } "
    "WITH SYNTAX { IDENTIFIED-BY-A-LONG-WORD &a-long-field-identifier [WITH-A-LONG-TYPE-WORD &A-Long-Type-Field-Name] }\n"
    "AN-ALIAS-FOR-THE-LONG-CLASS ::= A-CLASS-WITH-A-LONG-NAME\n"
    "an-object-with-a-long-name AN-ALIAS-FOR-THE-LONG-CLASS ::= { IDENTIFIED-BY-A-LONG-WORD { 1 2 } }\n"
    "A-LONG-OBJECT-SET-NAME A-CLASS-WITH-A-LONG-NAME ::= { an-object-with-a-long-name, ... }\n"
    "An-Enumeration-Long-Name ::= ENUMERATED { first-long-enumerator(-123456789012345678901234567890), "
    "second-long-enumerator, ..., third-long-enumerator }\n"
    "A-Long-Parameterized-Type { Type-Parameter-Long, INTEGER : value-parameter-long } ::= SEQUENCE SIZE "
    "(value-parameter-long) OF Type-Parameter-Long\n"
    "A-Long-Holder ::= SEQUENCE { identifier-component A-CLASS-WITH-A-LONG-NAME.&a-long-field-identifier "
    "({A-LONG-OBJECT-SET-NAME}), a-very-long-component-name A-Long-Parameterized-Type { BOOLEAN, 3 } }\n"
    "a-value-with-a-long-name A-Long-Holder ::= { identifier-component { 1 2 }, "
    "a-very-long-component-name { TRUE } }\n"
    "a-number-with-a-long-name INTEGER ::= -123456789012345678901234567890\n"
    "a-reference-with-a-long-name INTEGER ::= a-number-with-a-long-name\n"
    "A-Ranged-Type-With-A-Long-Name ::= INTEGER (a-number-with-a-long-name..another-long-endpoint-name)\n"
    "A-Use-Of-A-Long-Actual ::= A-Long-Parameterized-Type { A-Long-Actual-Type-Name, a-long-actual-value-name }\n"
    "A-Braced-Long-Actual ::= A-Long-Parameterized-Type { { a-long-braced-actual-name }, 3 }\n"
    // what else takes parameters, and wherever a reference with actual ones may stand (X.683)
    "a-long-parameterized-value { INTEGER : a-long-parameter-of-a-value } INTEGER ::= a-long-parameter-of-a-value\n"
    "A-LONG-PARAMETERIZED-CLASS { A-Type-For-The-Class, INTEGER : a-number-for-the-class } ::= CLASS { "
    "&a-long-field-of-the-class A-Type-For-The-Class DEFAULT a-number-for-the-class }\n"
    "AN-INSTANCE-OF-THE-LONG-CLASS ::= A-LONG-PARAMETERIZED-CLASS { INTEGER, a-number-with-a-long-name }\n"
    "an-object-of-that-long-class AN-INSTANCE-OF-THE-LONG-CLASS ::= a-very-long-imported-template { NULL }\n"
    "A-Type-Held-To-A-Long-Bound { INTEGER : a-long-bound-of-the-type } ::= INTEGER "
    "(0..a-long-bound-of-the-type, ... ! a-long-bound-of-the-type)\n"
    "A-Use-Of-Long-References ::= SEQUENCE (SIZE (1..Another-Long-Module-Name.a-very-long-imported-template { 5 })) OF "
    "Another-Long-Module-Name.A-Very-Long-Imported-Template { an-object-with-a-long-name.&a-long-field-identifier }\n"
    "A-Selection-Of-A-Long-Instance ::= a-very-long-component-name < A-Long-Parameterized-Type { BOOLEAN, 3 }\n"
    "END\n";

void test_no_allocation_outside_the_callers() {
  std::string wide = "W DEFINITIONS ::= BEGIN\nT ::= SEQUENCE {\n";
  for (int k = 0; k < 3000; ++k) wide += (k ? ",\n a-component-with-a-long-name-" : " a-component-with-a-long-name-") +
                                         std::to_string(k) + " A-Type-Reference-With-A-Long-Name";
  wide += "\n}\nEND\n";
  const std::string refused = std::string(kLong) + " a-long-token-after-the-end-of-the-module";
  const std::string texts[] = {kLong, kWorked, wide, refused, "M DEFINITIONS ::= BEGIN T ::= SEQUENCE { "
                                                              "a-component-name-that-is-long } END"};
  Counting c;
  bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
  for (const std::string &text : texts) {
    std::vector<char> out(text.size() * 4 + 4096);
    for (const bcir_host_allocator *a : {static_cast<const bcir_host_allocator *>(nullptr),
                                         static_cast<const bcir_host_allocator *>(&al)}) {
      std::size_t len = 0;
      static Watched watched;
      std::pmr::memory_resource *was = std::pmr::set_default_resource(&watched);
      g_global_news = 0;
      g_watching = true;
      bcir_af_status s = bcir_asn1_print_module(text.data(), text.size(), "a-long-source-name.asn1", a, out.data(),
                                                out.size(), &len);
      g_watching = false;
      std::pmr::set_default_resource(was);
      CHECK(s == (text == refused || text == texts[4] ? BCIR_AF_ERR_SYNTAX : BCIR_AF_OK));
      CHECK(g_global_news == 0);
      if (g_global_news) std::printf("  %zu global allocations reading %.40s\n", g_global_news, text.c_str());
    }
  }
  CHECK(c.live == 0);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
      std::fprintf(stderr, "test_asn1_front: cannot read %s\n", argv[1]);
      return 2;
    }
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();  // a case file written with CRLF line ends
      std::printf("%s\n", answer(line).c_str());
    }
    return 0;
  }
  test_the_oracles_text();
  test_the_refusals_of_its_own();
  test_depth();
  test_determinism();
  test_every_allocation_refused_in_turn();
  test_no_allocation_outside_the_callers();
  if (failures) {
    std::printf("test_asn1_front: %d failures\n", failures);
    return 1;
  }
  std::printf("test_asn1_front: OK\n");
  return 0;
}
