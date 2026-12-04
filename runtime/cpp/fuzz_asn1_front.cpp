//===- fuzz_asn1_front.cpp - the ASN.1 front end's facade, under libFuzzer or replayed --------------------------===//
//
// PORT-9 (bcir_asn1_front.h). The input's octets decode to a text: the first picks a frame (a module around the
// rest, or none), the second an allocation for the allocator to refuse, and each one after it a piece of ASN.1 from
// this file's dictionary -- reserved words, references, numbers, strings, comments, punctuation, white space X.680
// names and white space it does not, characters outside ASCII -- or, after an escape octet, itself raw (so the text
// may be no UTF-8 at all). What must hold, whatever the octets, with code of this file's own:
//
//   - the status is one of the facade's, TEXT exactly where this file's UTF-8 reading refuses the text, and DEPTH,
//     SYNTAX and OK otherwise; a refusal's position lies inside the text;
//   - the printed module is UTF-8, ends with END, and re-read prints itself (the round-trip law), or meets the depth
//     bound, which the printed form of INSTANCE OF -- its associated SEQUENCE -- may cross where the input did not;
//   - a buffer one octet short is CAPACITY with the length reported and nothing written;
//   - an allocation refused is NOMEM with nothing written, or the same answer where the run needed fewer, and
//     nothing the allocator gave is still live on return;
//   - nothing reaches the global heap during a call: the facade allocates from its caller's allocator alone;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_asn1_front` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <memory_resource>
#include <new>
#include <vector>

#include "bcir_asn1_front.h"

// The global heap, watched around each call of the facade (`facade` below): every operator new counts, and so does
// every use of the default memory resource (where a polymorphic allocator copied by a copy constructor goes). Under
// libFuzzer, whose runtime allocates through its own operator new, the default resource alone is watched.
static std::size_t g_global_news = 0;
static bool g_watching = false;
#ifndef BCIR_LIBFUZZER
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
  std::fprintf(stderr, "fuzz_asn1_front: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond)                \
  do {                            \
    if (!(cond)) violated(#cond); \
  } while (0)

const char *const kFrames[] = {
    "%s",
    "M DEFINITIONS ::= BEGIN\n%s\nEND\n",
    "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nT ::= %s\nEND\n",
    "M DEFINITIONS ::= BEGIN\nv Values ::= %s\nEND\n",
    "M DEFINITIONS ::= BEGIN\nT ::= INTEGER (%s)\nEND\n",
    "M DEFINITIONS ::= BEGIN\nT ::= SEQUENCE { %s }\nEND\n",
    "M DEFINITIONS ::= BEGIN\nC ::= CLASS { &id INTEGER UNIQUE, &Type OPTIONAL, &Set C OPTIONAL } WITH SYNTAX { ID "
    "&id [TYPE &Type] [SET &Set] }\no C ::= { %s }\nS C ::= { o | { ID 2 }, ... }\nEND\n",
    "M { 1 2 } DEFINITIONS IMPLICIT TAGS ::= BEGIN\nIMPORTS A FROM N { 3 };\nP {X, INTEGER : n} ::= SEQUENCE SIZE "
    "(n) OF X\nT ::= %s\nEND\n",
};

const char *const kPieces[] = {
    // reserved words
    "SEQUENCE", "SET", "CHOICE", "OF", "INTEGER", "BOOLEAN", "NULL", "REAL", "ENUMERATED", "BIT", "OCTET", "STRING",
    "OBJECT", "IDENTIFIER", "CHARACTER", "EMBEDDED", "PDV", "EXTERNAL", "UTF8String", "IA5String", "BMPString",
    "RELATIVE-OID", "OID-IRI", "TIME", "DATE", "DURATION", "GeneralizedTime", "OPTIONAL", "DEFAULT", "COMPONENTS",
    "COMPONENT", "WITH", "SIZE", "FROM", "MIN", "MAX", "ALL", "EXCEPT", "UNION", "INTERSECTION", "INCLUDES",
    "PATTERN", "CONTAINING", "ENCODED", "BY", "CONSTRAINED", "TRUE", "FALSE", "PRESENT", "ABSENT", "CLASS", "UNIQUE",
    "SYNTAX", "INSTANCE", "TYPE-IDENTIFIER", "ABSTRACT-SYNTAX", "UNIVERSAL", "APPLICATION", "PRIVATE", "IMPLICIT",
    "EXPLICIT", "TAGS", "AUTOMATIC", "DEFINITIONS", "BEGIN", "END", "IMPORTS", "EXPORTS", "ENCODING-CONTROL",
    "EXTENSIBILITY", "IMPLIED", "SETTINGS", "PLUS-INFINITY", "NOT-A-NUMBER",
    // references, the X.208 words, fields
    "T", "Ty", "Values", "C", "S", "P", "M", "Other", "ANY", "DEFINED", "a", "b", "v", "id", "x-y", "o", "&id",
    "&Type", "&Set", "&val", "&", "ID", "TYPE",
    // numbers and strings
    "0", "1", "2", "7", "42", "01", "18446744073709551616", "-", "'0101'B", "'0 1'B", "'A0'H", "'ab c'H", "''B",
    "'1'", "'x'B", "\"\"", "\"a\"", "\"q\"\"q\"", "\"\xc3\xa9\"", "\"", "'",
    // punctuation
    "::=", "...", "..", "[[", "]]", "{", "}", "(", ")", "[", "]", "<", ">", ",", ".", ":", ";", "|", "^", "@", "!",
    "/", "=", "*",
    // comments and white space, of X.680 and not
    "--", "-- c --", "/*", "*/", "/* a /* b */ c */", " ", "\n", "\t", "\v", "\f", "\r", "\xc2\xa0", "\xe2\x80\xa8",
    "\x1c",
    // characters outside ASCII, and the C0 ones
    "\xc3\xa9", "\xd9\xa3", "\xce\x91", "\xf0\x9f\x98\x80", "\x7f", "\x01", "_", "$", "#", "\\",
    // longer forms
    "SEQUENCE { a INTEGER }", "SEQUENCE OF", "SET SIZE (1..2) OF", "[0] IMPLICIT", "[APPLICATION 1]",
    "(1..MAX)", "(MIN<..<5)", "(SIZE (1 | 2), ...)", "C.&id ({S}{@a})", "INSTANCE OF C", "a < T", "T : 1",
    "{ a 1, b TRUE }", "{ 1 2 x(3) }", "WITH SYNTAX {", "ENUMERATED { a, ..., b(5) }", "P { BOOLEAN, 3 }",
    "(CONSTRAINED BY { })", "(CONTAINING INTEGER ENCODED BY { 1 })", "WITH COMPONENTS { ..., a PRESENT }",
    // names, numbers and strings past any string's inline buffer
    "A-Long-Type-Reference-Name", "a-long-value-reference-name", "&a-long-field-reference-name",
    "&A-Long-Type-Field-Reference", "123456789012345678901234567890", "\"a character string longer than a buffer\"",
    "A-LONG-CLASS-REFERENCE-NAME", "'0123456789ABCDEF0123456789'H",
};
constexpr std::size_t kPieceCount = sizeof kPieces / sizeof kPieces[0];
constexpr std::uint8_t kRaw = 0xFF;  // the next octet, itself

std::string text_of(const std::uint8_t *data, std::size_t size) {
  std::string body;
  for (std::size_t k = 2; k < size; ++k) {
    if (data[k] == kRaw && k + 1 < size) {
      body.push_back(static_cast<char>(data[++k]));
    } else {
      body += kPieces[data[k] % kPieceCount];
      body.push_back(' ');
    }
  }
  const char *frame = kFrames[size ? data[0] % (sizeof kFrames / sizeof kFrames[0]) : 0];
  std::string out;
  for (const char *p = frame; *p; ++p) {
    if (p[0] == '%' && p[1] == 's') {
      out += body;
      ++p;
    } else {
      out.push_back(*p);
    }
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

bcir_af_status facade(const std::string &text, const bcir_host_allocator *al, char *out, std::size_t cap,
                      std::size_t *len) {
  static Watched watched;
  std::pmr::memory_resource *was = std::pmr::set_default_resource(&watched);
  g_global_news = 0;
  g_watching = true;
  bcir_af_status s = bcir_asn1_print_module(text.data(), text.size(), "fuzz", al, out, cap, len);
  g_watching = false;
  std::pmr::set_default_resource(was);
  if (g_global_news) violated("the facade allocated from the global heap");
  return s;
}

Answer run(const std::string &text, const bcir_host_allocator *al = nullptr) {
  std::vector<char> buf(text.size() * 2 + 256, '\x5a');
  for (;;) {
    std::size_t len = 0;
    bcir_af_status s = facade(text, al, buf.data(), buf.size(), &len);
    if (s == BCIR_AF_ERR_CAPACITY) {
      HOLD(len > buf.size());  // CAPACITY only where the text does not fit
      buf.assign(len + 1, '\x5a');
      continue;
    }
    if (s == BCIR_AF_OK || s == BCIR_AF_ERR_SYNTAX) {
      HOLD(len <= buf.size());  // exactly the length is enough: then no NUL is written
      if (len < buf.size()) HOLD(buf[len] == '\0');
      return {s, std::string(buf.data(), len)};
    }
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

// `source:line:col: words`, the position inside the text (columns count code points; a line's octets bound them).
void hold_position(const std::string &words, const std::string &text) {
  HOLD(words.rfind("fuzz:", 0) == 0);
  char *end = nullptr;
  long line = std::strtol(words.c_str() + 5, &end, 10);
  HOLD(end && *end == ':');
  long col = std::strtol(end + 1, &end, 10);
  HOLD(end && end[0] == ':' && end[1] == ' ' && end[2] != '\0');
  long lines = 1, longest = 0, current = 0;
  for (char ch : text) {
    if (ch == '\n') {
      ++lines;
      current = 0;
    } else if (++current > longest) {
      longest = current;
    }
  }
  HOLD(line >= 1 && line <= lines && col >= 1 && col <= longest + 1);
}

struct Tally {
  std::size_t inputs = 0, read = 0, refused = 0, text = 0, deep = 0, nomem = 0;
} tally;

int one_input(const std::uint8_t *data, std::size_t size) {
  std::string text = text_of(data, size);
  tally.inputs++;
  Answer a = run(text);
  HOLD(a.status == BCIR_AF_OK || a.status == BCIR_AF_ERR_SYNTAX || a.status == BCIR_AF_ERR_TEXT ||
       a.status == BCIR_AF_ERR_DEPTH);
  HOLD((a.status == BCIR_AF_ERR_TEXT) == !utf8(text));
  Answer again = run(text);
  HOLD(again.status == a.status && again.out == a.out);
  if (a.status == BCIR_AF_OK) {
    tally.read++;
    HOLD(utf8(a.out) && a.out.size() >= 4 && a.out.compare(a.out.size() - 4, 4, "END\n") == 0);
    Answer reread = run(a.out);
    HOLD(reread.status == BCIR_AF_ERR_DEPTH || (reread.status == BCIR_AF_OK && reread.out == a.out));
  } else if (a.status == BCIR_AF_ERR_SYNTAX) {
    tally.refused++;
    hold_position(a.out, text);
  } else if (a.status == BCIR_AF_ERR_TEXT) {
    tally.text++;
  } else {
    tally.deep++;
  }
  if ((a.status == BCIR_AF_OK || a.status == BCIR_AF_ERR_SYNTAX) && !a.out.empty()) {
    std::vector<char> shy(a.out.size(), '\x5a');  // offered one octet short of the text
    std::size_t len = 0;
    bcir_af_status s =
        facade(text, nullptr, shy.data(), a.out.size() - 1, &len);
    HOLD(s == BCIR_AF_ERR_CAPACITY && len == a.out.size());
    for (char c : shy) HOLD(c == '\x5a');
  }
  if (size > 1 && data[1]) {
    Counting c;
    c.fail_at = data[1];
    bcir_host_allocator al{&c, count_alloc, count_realloc, count_free};
    std::vector<char> buf(a.out.size() + 1 + text.size() * 2 + 256, '\x5a');
    std::size_t len = 77;
    bcir_af_status s = facade(text, &al, buf.data(), buf.size(), &len);
    HOLD(c.live == 0);
    if (s == BCIR_AF_ERR_NOMEM) {
      tally.nomem++;
      HOLD(c.attempts >= c.fail_at && len == 77 && buf[0] == '\x5a');
    } else {
      HOLD(s == a.status);
      if (s == BCIR_AF_OK || s == BCIR_AF_ERR_SYNTAX) HOLD(std::string(buf.data(), len) == a.out);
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
        std::fprintf(stderr, "fuzz_asn1_front: cannot read %s\n", argv[k]);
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
      violated("a piece the stream nests is missing from the dictionary");
    };
    const std::uint8_t brace = piece("{"), sequence_of = piece("SEQUENCE OF");
    std::vector<std::uint8_t> bytes;
    for (std::size_t k = 0; k < 6000; k++) {
      bytes.clear();
      bool deep = k % 97 == 0;  // now and then a nest past the depth bound: values, or types
      bytes.push_back(deep ? (k % 2 ? 3 : 2) : static_cast<std::uint8_t>(next() >> 24));  // the frame
      bytes.push_back(k % 3 ? 0 : static_cast<std::uint8_t>(1 + next() % 120));           // an allocation refused
      std::size_t len = 1 + next() % 24;
      for (std::size_t j = 0; j < (deep ? 200 : len); j++) {
        if (deep) {
          bytes.push_back(k % 2 ? brace : sequence_of);
        } else if (next() % 40 == 0) {
          bytes.push_back(kRaw);
          bytes.push_back(static_cast<std::uint8_t>(next() >> 24));
        } else {
          bytes.push_back(static_cast<std::uint8_t>(next() % kPieceCount));
        }
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_asn1_front: %zu inputs; %zu read, %zu refused, %zu not UTF-8, %zu past the depth bound; %zu an "
              "allocation refused\n",
              tally.inputs, tally.read, tally.refused, tally.text, tally.deep, tally.nomem);
  if (argc == 1 && (!tally.read || !tally.refused || !tally.text || !tally.deep || !tally.nomem)) {
    std::printf("fuzz_asn1_front: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
