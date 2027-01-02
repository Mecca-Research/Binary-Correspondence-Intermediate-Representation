//===- fuzz_asn1_lower.cpp - the ASN.1 lowering's facade and IF-1's census, under libFuzzer or replayed ----------===//
//
// PORT-9, second slice (bcir_asn1_lower.h). The input's octets decode to one to three modules: the first octet picks
// each module's head (its tag default, a module identifier, its imports of the others), the second an allocation for
// the allocator to refuse, and each one after it a piece of ASN.1 from this file's dictionary -- whole assignments the
// lowering compiles (types, tags, constraints, DEFAULT values, classes, objects, object sets, tables, templates,
// selection types, COMPONENTS OF), some that need one another, or themselves, their names, and the tokens between them
// -- or the start of the next module, or, after an escape octet, itself raw (so a text may be no UTF-8 at all). What
// must hold, whatever the octets, with code of this file's own:
//
//   - the status is one of the facade's: TEXT exactly where this file's UTF-8 reading refuses a module, DEPTH, and OK
//     otherwise;
//   - on OK, one row per module in input order, keyed `source/name` as given; each row compiled with a type count
//     and a digest, or refused at a stage the census names (parse, lower, import, or a crash its oracle would meet);
//     what a module stands for, within the bound of 2^19, and its inventory's lines follow its row only where it
//     compiled and only when asked for, the rows are the same either way, and a compiled row's digest is SHA-256 of its
//     inventory's lines;
//   - read without the modules that are not there, one that compiled is what it was;
//   - modules of whole assignments compile, or do not, whatever the order of those, and stand for as much together:
//     here the opposite one;
//   - a module `bcir_asn1_ast_key` refuses is refused at the parse stage with the same words, and one it reads is not;
//   - a buffer one octet short is CAPACITY with the length reported and nothing written;
//   - an allocation refused is NOMEM with nothing written, or the same answer where the run needed fewer, and
//     nothing the allocator gave is still live on return;
//   - nothing reaches the global heap during a call: the facade allocates from its caller's allocator alone;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_asn1_lower` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory_resource>
#include <new>
#include <string>
#include <vector>

#include "bcir_asn1_lower.h"
#include "bcir_sha256.h"

// The global heap, watched around each call of the facade (`facade` below), as fuzz_asn1_front.cpp watches it.
static std::size_t g_global_news = 0;
static bool g_watching = false;
#ifndef BCIR_LIBFUZZER
[[gnu::noinline]] void *operator new(std::size_t n) {
  if (g_watching) g_global_news++;
  if (void *p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void *p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void *p, std::size_t) noexcept { std::free(p); }
#endif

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

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_asn1_lower: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond)                \
  do {                            \
    if (!(cond)) violated(#cond); \
  } while (0)

// A module's head: `%m` is its own name, `%n` the next module's (around the set), `%k` its index.
const char *const kHeads[] = {
    "%m DEFINITIONS ::= BEGIN\n",
    "%m DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n",
    "%m DEFINITIONS IMPLICIT TAGS ::= BEGIN\n",
    "%m { 1 2 %k } DEFINITIONS EXPLICIT TAGS ::= BEGIN\n",
    "%m DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nEXPORTS ALL;\nIMPORTS T, U, v, C, S FROM %n;\n",
    "%m DEFINITIONS ::= BEGIN\nIMPORTS T, P FROM %n { 1 2 9 };\n",
    "%m { 1 2 %k } DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nEXPORTS T, U, P, C;\nIMPORTS U, o FROM %n;\n",
    "%m DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS T, v, C, S, o FROM Gone;\n",  // which no set has
    "",  // no head at all
};
constexpr std::size_t kHeadCount = sizeof kHeads / sizeof kHeads[0];

const char *const kPieces[] = {
    // whole assignments the lowering compiles, and the ones it refuses
    "T ::= INTEGER (0..10)", "T ::= INTEGER { one(1), two(2) } (1..2, ...)", "U ::= SEQUENCE { a INTEGER, b T "
    "OPTIONAL, ... }", "U ::= SET { a [0] T, b [1] BOOLEAN DEFAULT TRUE }", "V ::= CHOICE { a [0] T, b BOOLEAN, ... }",
    "v T ::= 5", "w U ::= { a 1 }", "w U ::= { a 1, b 2 }", "E ::= ENUMERATED { a, b, ..., c(7) }",
    "B ::= BIT STRING { x(0), y(3) } (SIZE (4..8))", "O ::= OBJECT IDENTIFIER", "oid O ::= { 1 2 3 }",
    "oid OBJECT IDENTIFIER ::= { iso(1) member-body(2) 840 }", "R ::= SEQUENCE { r R OPTIONAL, n NULL }",
    "X ::= SET SIZE (1..4) OF T", "Y ::= SEQUENCE { COMPONENTS OF U, z NULL }", "Z ::= a < V",
    "D ::= SEQUENCE { d T DEFAULT 3, e E DEFAULT b, f B DEFAULT { x } }", "F ::= IA5String (FROM (\"a\"..\"z\")) "
    "(SIZE (1..4))", "G ::= [APPLICATION 3] IMPLICIT T", "H ::= T (v | 7)", "J ::= UTF8String (SIZE (2))",
    "s IA5String ::= \"x\"", "C ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }",
    "o C ::= { ID 1 TYPE T }", "S C ::= { o | { ID 2 TYPE BOOLEAN }, ... }", "W ::= SEQUENCE { id C.&id ({S}), val "
    "C.&Type ({S}{@id}) }", "P {X} ::= SEQUENCE { x X }", "Q ::= P {T}", "P {INTEGER : n} ::= OCTET STRING (SIZE (n))",
    "Q ::= P {4}", "I ::= INSTANCE OF TYPE-IDENTIFIER", "K ::= OCTET STRING (CONTAINING T)", "L ::= SEQUENCE OF "
    "SEQUENCE { k T }", "N ::= REAL", "r REAL ::= { mantissa 1, base 10, exponent 2 }", "A ::= T", "T ::= A",
    "M ::= SEQUENCE { m CHOICE { a T, b A } }", "z ::= 3",
    // the ones that need one another, in either order, and the ones that need themselves
    "R ::= SEQUENCE { n INTEGER, kids L DEFAULT {} }", "L ::= SEQUENCE OF R", "T ::= SEQUENCE { t T DEFAULT {} }",
    "T ::= INTEGER (0..v)", "T ::= INTEGER { one(v) }", "v INTEGER ::= 2", "v C.&id ::= o.&id", "v INTEGER ::= v",
    "E ::= ENUMERATED { a(v), b }", "C ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL, &o C OPTIONAL }", "K ::= C",
    "o C ::= { &id v, &Type W }", "o C ::= { &id 1, &o o }", "o K ::= { &id 1, &Type T }", "S C ::= { o, ... }",
    "S C ::= { S | o }", "S K ::= { { &id 1, &Type W } }", "W ::= SEQUENCE { id C.&id ({S}), w W OPTIONAL }",
    "W ::= C.&id ({S})", "P {X, X : d} ::= SEQUENCE { x X DEFAULT d }", "Q ::= P {T, v}", "Q ::= P {Q, 5}",
    "A ::= SEQUENCE { COMPONENTS OF A, z NULL }", "Z ::= z < Z", "T ::= SEQUENCE { a [1] R OPTIONAL }",
    "R ::= SEQUENCE { c T DEFAULT { a {} } }", "A ::= INTEGER (0..v)", "A ::= INTEGER (0..o.&id)",
    "T ::= SEQUENCE { a INTEGER, b INTEGER (0..o.&id) OPTIONAL }", "o C ::= { &id 5, &v { a 1 } }",
    "C ::= CLASS { &id INTEGER UNIQUE, &v T OPTIONAL }",
    // names and the tokens between them
    "T", "U", "V", "C", "S", "P", "a", "b", "v", "o", "id", "&id", "&Type", "INTEGER", "BOOLEAN", "NULL", "SEQUENCE",
    "SET", "CHOICE", "OF", "SIZE", "FROM", "OPTIONAL", "DEFAULT", "COMPONENTS", "WITH", "IMPLICIT", "EXPLICIT", "MIN",
    "MAX", "TRUE", "::=", "...", "..", "{", "}", "(", ")", "[", "]", "[0]", ",", "|", "<", "@", ".", ":", "-", "1",
    "0", "-5", "'01'B", "'A0'H", "\"q\"", "\"\xc3\xa9\"", "\xc3\xa9", " ", "\n", "-- c --", "END",
};
constexpr std::size_t kPieceCount = sizeof kPieces / sizeof kPieces[0];
constexpr std::uint8_t kRaw = 0xFF;   // the next octet, itself
constexpr std::uint8_t kNext = 0xFE;  // the next module
static_assert(kPieceCount <= kNext);
constexpr std::size_t kMaxModules = 3;

struct Set {
  std::vector<std::string> texts;
  std::vector<std::string> names;
};

// Whether `piece` is a whole assignment: they come first.
bool whole(std::size_t piece) { return std::strstr(kPieces[piece], "::= ") != nullptr; }

// The modules the octets are; `turned`, with the pieces of each in the opposite order.
Set modules_of(const std::uint8_t *data, std::size_t size, bool turned = false) {
  std::vector<std::string> bodies(1);
  for (std::size_t k = 2; k < size; ++k) {
    if (data[k] == kRaw && k + 1 < size) {
      bodies.back().push_back(static_cast<char>(data[++k]));
    } else if (data[k] == kNext) {
      if (bodies.size() < kMaxModules) bodies.emplace_back();
    } else {
      const std::string piece = std::string(kPieces[data[k] % kPieceCount]) + (data[k] % 3 ? ' ' : '\n');
      bodies.back().insert(turned ? 0 : bodies.back().size(), piece);
    }
  }
  Set out;
  std::size_t n = bodies.size();
  for (std::size_t j = 0; j < n; ++j) {
    std::string name = "M" + std::to_string(j), next = "M" + std::to_string((j + 1) % n);
    const char *head = kHeads[size ? (data[0] >> (2 * j)) % kHeadCount : 0];
    std::string text;
    for (const char *p = head; *p; ++p) {
      if (p[0] == '%' && p[1] == 'm') text += name, ++p;
      else if (p[0] == '%' && p[1] == 'n') text += next, ++p;
      else if (p[0] == '%' && p[1] == 'k') text += std::to_string(j), ++p;
      else text.push_back(*p);
    }
    text += bodies[j];
    if (*head) text += "\nEND\n";
    out.texts.push_back(std::move(text));
    out.names.push_back(std::move(name));
  }
  return out;
}

// UTF-8 as RFC 3629 reads it: no overlong form, no surrogate, nothing past U+10FFFF.
bool utf8(const std::string &s) {
  std::size_t i = 0, n = s.size();
  while (i < n) {
    unsigned c = static_cast<unsigned char>(s[i]);
    std::size_t len = 0;
    if (c < 0x80) len = 1;
    else if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) len = 3;
    else if (c >= 0xF0 && c <= 0xF4) len = 4;
    if (!len || i + len > n) return false;
    unsigned c1 = len > 1 ? static_cast<unsigned char>(s[i + 1]) : 0x80;
    if (len > 1 && (c1 < 0x80 || c1 > 0xBF)) return false;
    if (c == 0xE0 && c1 < 0xA0) return false;  // overlong
    if (c == 0xED && c1 > 0x9F) return false;  // a surrogate
    if (c == 0xF0 && c1 < 0x90) return false;  // overlong
    if (c == 0xF4 && c1 > 0x8F) return false;  // past U+10FFFF
    for (std::size_t k = 2; k < len; ++k) {
      unsigned d = static_cast<unsigned char>(s[i + k]);
      if (d < 0x80 || d > 0xBF) return false;
    }
    i += len;
  }
  return true;
}

struct Answer {
  bcir_af_status status;
  std::string out;
};

const char kSource[] = "f";

std::vector<bcir_asn1_module> abi(const Set &set) {
  std::vector<bcir_asn1_module> mods;
  for (std::size_t j = 0; j < set.texts.size(); ++j)
    mods.push_back({kSource, 1, set.names[j].data(), set.names[j].size(), set.texts[j].data(), set.texts[j].size()});
  return mods;
}

// The census of a set: `bcir_asn1_census`, or with `reads` `bcir_asn1_census_read`, which names a form of an earlier
// edition for each module.
bcir_af_status facade(const Set &set, unsigned flags, const bcir_host_allocator *al, char *out, std::size_t cap,
                      std::size_t *len, const unsigned *reads = nullptr) {
  std::vector<bcir_asn1_module> mods = abi(set);  // built before the watch: the harness's own allocation
  static Watched watched;
  std::pmr::memory_resource *was = std::pmr::set_default_resource(&watched);
  g_global_news = 0;
  g_watching = true;
  bcir_af_status s =
      reads ? bcir_asn1_census_read(mods.data(), reads, mods.size(), nullptr, 0, flags, al, out, cap, len)
            : bcir_asn1_census(mods.data(), mods.size(), nullptr, 0, flags, al, out, cap, len);
  g_watching = false;
  std::pmr::set_default_resource(was);
  if (g_global_news) violated("the census allocated from the global heap");
  return s;
}

Answer run(const Set &set, unsigned flags, const bcir_host_allocator *al = nullptr, const unsigned *reads = nullptr) {
  std::size_t total = 256;
  for (const std::string &t : set.texts) total += t.size() * 2;
  std::vector<char> buf(total, '\x5a');
  for (;;) {
    std::size_t len = 0;
    bcir_af_status s = facade(set, flags, al, buf.data(), buf.size(), &len, reads);
    if (s == BCIR_AF_ERR_CAPACITY) {
      HOLD(len > buf.size());  // CAPACITY only where the answer does not fit
      buf.assign(len + 1, '\x5a');
      continue;
    }
    if (s == BCIR_AF_OK) {
      HOLD(len <= buf.size());
      if (len < buf.size()) HOLD(buf[len] == '\0');
      return {s, std::string(buf.data(), len)};
    }
    return {s, std::string()};
  }
}

Answer key_of(const std::string &text, const std::string &source) {
  std::vector<char> buf(text.size() * 4 + 4096, '\x5a');
  for (;;) {
    std::size_t len = 0;
    bcir_af_status s = bcir_asn1_ast_key(text.data(), text.size(), source.c_str(), nullptr, buf.data(), buf.size(), &len);
    if (s == BCIR_AF_ERR_CAPACITY) {
      HOLD(len > buf.size());
      buf.assign(len + 1, '\x5a');
      continue;
    }
    if (s == BCIR_AF_OK || s == BCIR_AF_ERR_SYNTAX) return {s, std::string(buf.data(), len)};
    return {s, std::string()};
  }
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

std::vector<std::string> lines_of(const std::string &s) {
  std::vector<std::string> out;
  std::size_t at = 0;
  while (at < s.size()) {
    std::size_t nl = s.find('\n', at);
    HOLD(nl != std::string::npos);  // every line ends
    out.push_back(s.substr(at, nl - at));
    at = nl + 1;
  }
  return out;
}

std::string hex_sha256(const std::string &text) {
  std::uint8_t d[32];
  bcir_sha256_digest(reinterpret_cast<const std::uint8_t *>(text.data()), text.size(), d);
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  for (std::uint8_t b : d) out += kHex[b >> 4], out += kHex[b & 15];
  return out;
}

bool starts(const std::string &s, const char *prefix) { return s.rfind(prefix, 0) == 0; }

// The value of `"field": "..."` in a row json.dumps wrote (ensure_ascii: no raw quote or backslash inside but escaped).
std::string field(const std::string &row, const char *name) {
  std::string at = std::string("\"") + name + "\": \"";
  std::size_t k = row.find(at);
  if (k == std::string::npos) return {};
  std::string out;
  for (k += at.size(); k < row.size() && row[k] != '"'; ++k) {
    if (row[k] == '\\' && k + 1 < row.size()) out.push_back(row[k]), ++k;
    out.push_back(row[k]);
  }
  return out;
}

// json.dumps's `"..."` of `text` with ensure_ascii, for the ASCII this file's own words are made of, and the escapes
// a refusal's words carry: the key and the parse refusal compared below are spelled by the same writer.
std::string json_escaped(const std::string &text) {
  std::string out;
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') out.push_back('\\'), out.push_back(static_cast<char>(c));
    else if (c == '\n') out += "\\n";
    else if (c == '\t') out += "\\t";
    else if (c == '\r') out += "\\r";
    else if (c < 0x20 || c >= 0x7f) return {};  // past what this reading spells: not compared
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

struct Row {
  std::string key, json;
  long long size = -1;  // what the module stands for (`N`), -1 where the row does not say
  std::vector<std::string> inventory;
};

std::vector<Row> rows_of(const std::string &out, bool inventories) {
  std::vector<Row> rows;
  for (const std::string &line : lines_of(out)) {
    if (starts(line, "M ")) {
      std::size_t space = line.find(' ', 2);
      while (space != std::string::npos && line[space - 1] != '"') space = line.find(' ', space + 1);
      HOLD(space != std::string::npos);
      rows.push_back({line.substr(2, space - 2), line.substr(space + 1), -1, {}});
    } else if (starts(line, "N ")) {
      HOLD(inventories && !rows.empty() && rows.back().size < 0 && rows.back().inventory.empty());
      HOLD(line.size() > 2 && line.size() < 9 && line.find_first_not_of("0123456789", 2) == std::string::npos);
      rows.back().size = std::atoll(line.c_str() + 2);
      HOLD(rows.back().size <= 1 << 19 && (line == "N 0" || line[2] != '0'));
    } else {
      HOLD(inventories && starts(line, "I ") && !rows.empty());
      rows.back().inventory.push_back(line.substr(2));
    }
  }
  return rows;
}

// What the modules of `rows` stand for together.
long long together(const std::vector<Row> &rows) {
  long long sum = 0;
  for (const Row &r : rows) sum += r.size;
  return sum;
}

struct Tally {
  std::size_t inputs = 0, sets = 0, compiled = 0, refused_parse = 0, refused_lower = 0, refused_import = 0,
              crashed = 0, without = 0, turned = 0, text = 0, deep = 0, nomem = 0;
} tally;

int one_input(const std::uint8_t *data, std::size_t size) {
  Set set = modules_of(data, size);
  tally.inputs++;
  Answer a = run(set, BCIR_AL_INVENTORY);
  bool all_utf8 = true;
  for (const std::string &t : set.texts) all_utf8 = all_utf8 && utf8(t);
  HOLD(a.status == BCIR_AF_OK || a.status == BCIR_AF_ERR_TEXT || a.status == BCIR_AF_ERR_DEPTH);
  HOLD((a.status == BCIR_AF_ERR_TEXT) == !all_utf8);
  Answer again = run(set, BCIR_AL_INVENTORY);
  HOLD(again.status == a.status && again.out == a.out);
  // `bcir_asn1_census_read`: with no form named for any module it is `bcir_asn1_census`; a form of an earlier edition
  // is read to an end as well; and a read that is none of them is an argument refused.
  std::vector<unsigned> reads(set.texts.size(), 0u);
  Answer plain = run(set, BCIR_AL_INVENTORY, nullptr, reads.data());
  HOLD(plain.status == a.status && plain.out == a.out);
  reads.assign(set.texts.size(), BCIR_AL_READ_USER_DEFINED_BESIDE);
  Answer earlier = run(set, BCIR_AL_INVENTORY, nullptr, reads.data());
  HOLD(earlier.status == a.status || earlier.status == BCIR_AF_OK || earlier.status == BCIR_AF_ERR_DEPTH);
  HOLD((earlier.status == BCIR_AF_ERR_TEXT) == !all_utf8);
  if (!reads.empty()) {
    char none[8];
    std::size_t len = 0;
    reads[size % reads.size()] = BCIR_AL_READ_USER_DEFINED_BESIDE << 1;
    HOLD(facade(set, BCIR_AL_INVENTORY, nullptr, none, sizeof none, &len, reads.data()) == BCIR_AF_ERR_ARG);
  }
  if (a.status == BCIR_AF_ERR_TEXT) {
    tally.text++;
  } else if (a.status == BCIR_AF_ERR_DEPTH) {
    tally.deep++;
  } else {
    tally.sets++;
    HOLD(utf8(a.out));
    std::vector<Row> rows = rows_of(a.out, true);
    Answer bare = run(set, 0);
    HOLD(bare.status == BCIR_AF_OK);
    std::vector<Row> bare_rows = rows_of(bare.out, false);
    HOLD(rows.size() == set.texts.size() && bare_rows.size() == rows.size());
    if (earlier.status == BCIR_AF_OK) {  // what X.680 (02/2021) reads, the earlier form reads as the same
      std::vector<Row> others = rows_of(earlier.out, true);
      HOLD(others.size() == rows.size());
      for (std::size_t j = 0; j < rows.size(); ++j)
        if (starts(rows[j].json, "{\"status\": \"compiled\""))
          HOLD(others[j].json == rows[j].json && others[j].inventory == rows[j].inventory);
    }
    Answer without = run(set, BCIR_AL_INVENTORY | BCIR_AL_ABSENT);
    HOLD(without.status == BCIR_AF_OK || without.status == BCIR_AF_ERR_DEPTH);
    if (without.status == BCIR_AF_OK) {
      std::vector<Row> others = rows_of(without.out, true);
      HOLD(others.size() == rows.size());
      for (std::size_t j = 0; j < rows.size(); ++j) {
        const bool was = starts(rows[j].json, "{\"status\": \"compiled\"");
        if (was) HOLD(others[j].json == rows[j].json && others[j].inventory == rows[j].inventory);
        else tally.without += starts(others[j].json, "{\"status\": \"compiled\"");
      }
    }
    bool assignments = true;
    for (std::size_t k = 2; k < size; ++k)
      assignments = assignments && data[k] != kRaw && (data[k] == kNext || whole(data[k] % kPieceCount));
    if (assignments) {
      Answer turned = run(modules_of(data, size, true), BCIR_AL_INVENTORY);
      HOLD(turned.status == BCIR_AF_OK || turned.status == BCIR_AF_ERR_DEPTH);
      if (turned.status == BCIR_AF_OK) {
        std::vector<Row> others = rows_of(turned.out, true);
        HOLD(others.size() == rows.size());
        bool all = true;
        for (std::size_t j = 0; j < rows.size(); ++j) {
          auto verdict = [](const std::string &json) {  // compiled, and to how many types; or refused
            return json.substr(0, starts(json, "{\"status\": \"compiled\"") ? json.find(", \"digest\"") : 20);
          };
          HOLD(verdict(others[j].json) == verdict(rows[j].json));
          const bool compiled = starts(rows[j].json, "{\"status\": \"compiled\"");
          tally.turned += compiled;
          all = all && compiled;
        }
        HOLD(!all || together(others) == together(rows));  // a refused one leaves what it had read uncounted
      }
    }
    for (std::size_t j = 0; j < rows.size(); ++j) {
      const Row &r = rows[j];
      std::string key = std::string(kSource) + "/" + set.names[j];
      HOLD(r.key == "\"" + key + "\"");  // input order, keyed as given
      HOLD(bare_rows[j].key == r.key && bare_rows[j].json == r.json);
      Answer k = key_of(set.texts[j], key);
      HOLD(k.status == BCIR_AF_OK || k.status == BCIR_AF_ERR_SYNTAX);
      if (starts(r.json, "{\"status\": \"compiled\", \"types\": ")) {
        tally.compiled++;
        std::string joined;
        for (std::size_t i = 0; i < r.inventory.size(); ++i) joined += (i ? "\n" : "") + r.inventory[i];
        HOLD(field(r.json, "digest") == hex_sha256(joined));
        HOLD(k.status == BCIR_AF_OK && r.size >= static_cast<long long>(r.inventory.empty() ? 0 : 1));
        continue;
      }
      HOLD(starts(r.json, "{\"status\": \"refused\", \"stage\": \"") && r.inventory.empty() && r.size < 0);
      std::string stage = field(r.json, "stage");
      HOLD(!field(r.json, "message").empty());
      if (stage == "parse") {
        tally.refused_parse++;
        HOLD(k.status == BCIR_AF_ERR_SYNTAX);
        std::string spelled = json_escaped(k.out);
        if (!spelled.empty()) HOLD(r.json.find("\"message\": \"" + spelled + "\"") != std::string::npos);
      } else {
        HOLD(k.status == BCIR_AF_OK);  // read, so refused later
        if (stage == "lower") {
          tally.refused_lower++;
        } else if (stage == "import") {
          tally.refused_import++;
        } else {
          HOLD(stage == "crash");
          tally.crashed++;
        }
      }
    }
  }
  if (a.status == BCIR_AF_OK && !a.out.empty()) {
    std::vector<char> shy(a.out.size(), '\x5a');  // offered one octet short of the answer
    std::size_t len = 0;
    bcir_af_status s = facade(set, BCIR_AL_INVENTORY, nullptr, shy.data(), a.out.size() - 1, &len);
    HOLD(s == BCIR_AF_ERR_CAPACITY && len == a.out.size());
    for (char c : shy) HOLD(c == '\x5a');
  }
  if (size > 1 && data[1]) {
    Counting c;
    c.fail_at = 1 + (data[1] - 1u) % 8;  // the census takes its arena's blocks a few at a time: refuse one of them
    bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
    std::vector<char> buf(a.out.size() + 1, '\x5a');
    std::size_t len = 77;
    bcir_af_status s = facade(set, BCIR_AL_INVENTORY, &al, buf.data(), buf.size(), &len);
    HOLD(c.live == 0);
    if (s == BCIR_AF_ERR_NOMEM) {
      tally.nomem++;
      HOLD(c.attempts >= c.fail_at && len == 77 && buf[0] == '\x5a');
    } else {
      HOLD(s == a.status);
      if (s == BCIR_AF_OK) HOLD(std::string(buf.data(), len) == a.out);
    }
  }
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) {
        std::fprintf(stderr, "fuzz_asn1_lower: cannot read %s\n", argv[k]);
        return 2;
      }
      std::vector<std::uint8_t> bytes;
      int ch;
      while ((ch = std::fgetc(f)) != EOF) bytes.push_back(static_cast<std::uint8_t>(ch));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    std::uint64_t state = 0x9E3779B97F4A7C15ull;  // a fixed stream: the same inputs on every host
    auto next = [&state] {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      return state;
    };
    auto piece = [](const char *want) {
      for (std::size_t k = 0; k < kPieceCount; ++k)
        if (std::strcmp(kPieces[k], want) == 0) return static_cast<std::uint8_t>(k);
      violated("a piece the stream uses is missing from the dictionary");
    };
    const std::uint8_t brace = piece("{"), sequence = piece("SEQUENCE"), of = piece("OF"), t = piece("T"),
                       assign = piece("::="), integer = piece("INTEGER");
    const char *const rings[][5] = {  // assignments that need one another, whichever comes first
        {"T ::= SEQUENCE { a [1] R OPTIONAL }", "R ::= SEQUENCE { c T DEFAULT { a {} } }"},
        {"R ::= SEQUENCE { n INTEGER, kids L DEFAULT {} }", "L ::= SEQUENCE OF R"},
        {"T ::= INTEGER { one(v) }", "v T ::= 5", "A ::= INTEGER (0..v)"},
        {"C ::= CLASS { &id INTEGER UNIQUE, &v T OPTIONAL }", "o C ::= { &id 5, &v { a 1 } }",
         "T ::= SEQUENCE { a INTEGER, b INTEGER (0..o.&id) OPTIONAL }", "A ::= INTEGER (0..o.&id)"},
        {"C ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL, &o C OPTIONAL }", "o C ::= { &id v, &Type W }",
         "S C ::= { o, ... }", "W ::= SEQUENCE { id C.&id ({S}), w W OPTIONAL }", "v INTEGER ::= 2"},
    };
    std::vector<std::uint8_t> bytes;
    for (std::size_t k = 0; k < 3000; k++) {
      bytes.clear();
      bool deep = k % 97 == 0;  // now and then a nest past the depth bound
      bytes.push_back(static_cast<std::uint8_t>(next() >> 24));                        // the heads
      bytes.push_back(k % 4 ? 0 : static_cast<std::uint8_t>(1 + next() % 120));        // an allocation refused
      if (deep) {
        bytes.push_back(t);
        bytes.push_back(assign);
        for (std::size_t j = 0; j < 200; j++) {
          if (k % 2) {
            bytes.push_back(brace);
          } else {
            bytes.push_back(sequence);
            bytes.push_back(of);
          }
        }
        bytes.push_back(integer);
      } else if (k % 3 == 0) {  // whole assignments and nothing else, one of a name, in some order
        std::string names(1, ' ');
        auto pick = [&](std::uint8_t one) {
          const std::string name(kPieces[one], std::strcspn(kPieces[one], " ") + 1);
          if (names.find(" " + name) != std::string::npos) return;
          names += name;
          const std::size_t after = next() % (bytes.size() - 1);
          bytes.insert(bytes.begin() + 2 + static_cast<std::ptrdiff_t>(after), one);
        };
        for (const char *want : rings[next() % (sizeof rings / sizeof rings[0])])
          if (want) pick(piece(want));
        for (std::size_t j = next() % 4; j; --j) pick(static_cast<std::uint8_t>(next() % t));
        if (next() % 4 == 0) bytes.push_back(kNext);
      } else {
        std::size_t len = 1 + next() % 28;
        for (std::size_t j = 0; j < len; j++) {
          std::uint64_t r = next();
          if (r % 50 == 0) {
            bytes.push_back(kRaw);
            bytes.push_back(static_cast<std::uint8_t>(next() >> 24));
          } else if (r % 9 == 0) {
            bytes.push_back(kNext);
          } else if (r % 3) {
            bytes.push_back(static_cast<std::uint8_t>(next() % t));  // a whole assignment, most of the time
          } else {
            bytes.push_back(static_cast<std::uint8_t>(next() % kPieceCount));
          }
        }
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_asn1_lower: %zu inputs, %zu censused; %zu modules compiled, refused %zu at parse, %zu lowering, "
              "%zu importing, %zu crashed, %zu but for a module that is not there; %zu compiled in the opposite order "
              "too; %zu not UTF-8, %zu past the depth bound; %zu an allocation refused\n",
              tally.inputs, tally.sets, tally.compiled, tally.refused_parse, tally.refused_lower, tally.refused_import,
              tally.crashed, tally.without, tally.turned, tally.text, tally.deep, tally.nomem);
  if (argc == 1 && (!tally.compiled || !tally.refused_parse || !tally.refused_lower || !tally.refused_import ||
                    !tally.without || !tally.turned || !tally.text || !tally.deep || !tally.nomem)) {
    std::printf("fuzz_asn1_lower: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
