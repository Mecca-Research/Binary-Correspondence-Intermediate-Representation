//===- bcir_asn1_front.cpp - the ASN.1 front end's lexer, parser and printer (PORT-9, slice 1) -------------------===//
//
// The oracle's `bcir/frontends/asn1/lexer.py`, `parser.py` and `printer.py`, with the parts of `bcir/asn1/
// constraints.py` a printed constraint is made of. Each function below is the oracle function of the same name, in the
// same order of decisions: the parser backtracks where the oracle catches `Asn1SyntaxError`, because which reading of
// the text succeeds decides what is printed (a braced value's readings, a table constraint against a subtype one, an
// object that falls back to its raw tokens). A syntax refusal is the exception `Syntax`, caught exactly where the
// oracle catches it; nesting past BCIR_AF_MAX_DEPTH is `TooDeep`, which no backtracking catches, as no `except
// Asn1SyntaxError` catches Python's RecursionError.
//
//===----------------------------------------------------------------------===//

#include "bcir_asn1_front.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory_resource>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "bcir_solver.hpp"

namespace {

using bcir::solver::host_resource;
using bcir::solver::phase_arena;
using Mem = std::pmr::memory_resource;
// A string and a vector of the arena, which cannot be copied without naming one. A polymorphic allocator copied by
// a copy constructor is the default resource -- the global heap -- so `S x = y.text;` or a conditional with a copy
// on one side put the parse's strings outside the caller's allocator, silently: the copy constructors are deleted,
// and every copy says where it goes (`S(y.text, m_)`). A record made of them (a token, a class's fields) is then
// uncopyable the same way. The contracts watch the global heap besides (`test_no_allocation_outside_the_callers`).
struct S : std::pmr::string {
  using std::pmr::string::string;
  S(const std::pmr::string &other, const allocator_type &a) : std::pmr::string(other, a) {}
  S(const S &) = delete;
  S(const S &other, const allocator_type &a) : std::pmr::string(other, a) {}
  S(S &&) = default;
  S(S &&other, const allocator_type &a) : std::pmr::string(std::move(other), a) {}
  S &operator=(const S &) = default;
  S &operator=(S &&) = default;
  S &operator=(std::string_view v) {
    assign(v);
    return *this;
  }
};
template <class T> struct V : std::pmr::vector<T> {
  using base = std::pmr::vector<T>;
  using base::base;
  V(const V &) = delete;
  V(const V &other, const typename base::allocator_type &a) : base(other, a) {}
  V(V &&) = default;
  V(V &&other, const typename base::allocator_type &a) : base(std::move(other), a) {}
  V &operator=(const V &) = default;
  V &operator=(V &&) = default;
};

struct TooDeep {};
struct Syntax {
  S message;  // `source:line:col: words`
};

// --- text ----------------------------------------------------------------------------------------------------------

// Strict UTF-8 to code points: no overlong form, no surrogate, nothing past U+10FFFF.
bool decode_utf8(const unsigned char *p, std::size_t n, V<char32_t> &out) {
  std::size_t i = 0;
  while (i < n) {
    unsigned c = p[i];
    if (c < 0x80) {
      out.push_back(c);
      ++i;
      continue;
    }
    int extra;
    char32_t cp, min;
    if ((c & 0xE0) == 0xC0) extra = 1, cp = c & 0x1F, min = 0x80;
    else if ((c & 0xF0) == 0xE0) extra = 2, cp = c & 0x0F, min = 0x800;
    else if ((c & 0xF8) == 0xF0) extra = 3, cp = c & 0x07, min = 0x10000;
    else return false;
    if (n - i <= static_cast<std::size_t>(extra)) return false;
    for (int k = 1; k <= extra; ++k) {
      unsigned d = p[i + k];
      if ((d & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (d & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    out.push_back(cp);
    i += extra + 1;
  }
  return true;
}

void put_utf8(S &s, char32_t c) {
  if (c < 0x80) {
    s.push_back(static_cast<char>(c));
  } else if (c < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (c >> 6)));
    s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else if (c < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (c >> 12)));
    s.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else {
    s.push_back(static_cast<char>(0xF0 | (c >> 18)));
    s.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  }
}

// A decimal into an arena's string, with no string of the global heap between (std::to_string's is one).
void put_int(S &s, long v) {
  char buf[24];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
  (void)ec;  // 24 octets hold any long
  s.append(buf, end);
}

bool is_ascii_alpha(char32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_digit(char32_t c) { return c >= '0' && c <= '9'; }
bool is_ascii_alnum(char32_t c) { return is_ascii_alpha(c) || is_digit(c); }
bool is_space(char32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

// Python's `repr` of a str, for the words of a refusal: the quote it chooses, the escapes it writes for ASCII. A
// character outside ASCII is kept as UTF-8 (the header's declared boundary: Python decides by Unicode category).
void put_repr(S &out, std::string_view utf8) {
  bool has_single = utf8.find('\'') != std::string_view::npos;
  bool has_double = utf8.find('"') != std::string_view::npos;
  char q = (has_single && !has_double) ? '"' : '\'';
  out.push_back(q);
  for (char ch : utf8) {
    unsigned char c = static_cast<unsigned char>(ch);
    if (ch == q || ch == '\\') {
      out.push_back('\\');
      out.push_back(ch);
    } else if (ch == '\t') {
      out += "\\t";
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else if (c < 0x20 || c == 0x7F) {
      static const char hex[] = "0123456789abcdef";
      out += "\\x";
      out.push_back(hex[c >> 4]);
      out.push_back(hex[c & 15]);
    } else {
      out.push_back(ch);
    }
  }
  out.push_back(q);
}

// --- the lexer (lexer.py) ------------------------------------------------------------------------------------------

enum class K : std::uint8_t { TypeRef, Ident, Number, BStr, HStr, CStr, Reserved, Punct, FieldRef, End };

const char *kind_name(K k) {
  switch (k) {
    case K::TypeRef: return "typereference";
    case K::Ident: return "identifier";
    case K::Number: return "number";
    case K::BStr: return "bstring";
    case K::HStr: return "hstring";
    case K::CStr: return "cstring";
    case K::Reserved: return "reserved";
    case K::Punct: return "punct";
    case K::FieldRef: return "fieldreference";
    case K::End: return "end";
  }
  return "end";
}

struct Tok {
  K kind;
  S text;
  long line, col;
};

constexpr std::string_view kReserved[] = {
    "ABSENT", "ABSTRACT-SYNTAX", "ALL", "APPLICATION", "AUTOMATIC", "BEGIN", "BIT", "BMPString", "BOOLEAN", "BY",
    "CHARACTER", "CHOICE", "CLASS", "COMPONENT", "COMPONENTS", "CONSTRAINED", "CONTAINING", "DATE", "DATE-TIME",
    "DEFAULT", "DEFINITIONS", "DURATION", "EMBEDDED", "ENCODED", "ENCODING-CONTROL", "END", "ENUMERATED", "EXCEPT",
    "EXPLICIT", "EXPORTS", "EXTENSIBILITY", "EXTERNAL", "FALSE", "FROM", "GeneralizedTime", "GeneralString",
    "GraphicString", "IA5String", "IDENTIFIER", "IMPLICIT", "IMPLIED", "IMPORTS", "INCLUDES", "INSTANCE",
    "INSTRUCTIONS", "INTEGER", "INTERSECTION", "ISO646String", "MAX", "MIN", "MINUS-INFINITY", "NOT-A-NUMBER", "NULL",
    "NumericString", "OBJECT", "ObjectDescriptor", "OCTET", "OF", "OID-IRI", "OPTIONAL", "PATTERN", "PDV",
    "PLUS-INFINITY", "PRESENT", "PrintableString", "PRIVATE", "REAL", "RELATIVE-OID", "RELATIVE-OID-IRI", "SEQUENCE",
    "SET", "SETTINGS", "SIZE", "STRING", "SYNTAX", "T61String", "TAGS", "TeletexString", "TIME", "TIME-OF-DAY", "TRUE",
    "TYPE-IDENTIFIER", "UNION", "UNIQUE", "UNIVERSAL", "UniversalString", "UTCTime", "UTF8String", "VideotexString",
    "VisibleString", "WITH"};

bool is_reserved(std::string_view w) {
  for (auto r : kReserved)
    if (r == w) return true;
  return false;
}

constexpr std::string_view kPunct[] = {"::=", "...", "[[", "]]", "..", "{", "}", "<", ">", ",", ".", "/",
                                       "(", ")", "[", "]", "-", ":", "=", ";", "@", "|", "!", "^"};

class Lexer {
 public:
  Lexer(const V<char32_t> &t, std::string_view src, Mem *m) : t_(t), src_(src), m_(m) {}

  V<Tok> tokens() {
    V<Tok> out(m_);
    for (;;) {
      skip_trivia();
      if (pos_ >= t_.size()) {
        out.push_back(Tok{K::End, S(m_), line_, col_});
        return out;
      }
      char32_t ch = t_[pos_];
      if (is_ascii_alpha(ch)) {
        out.push_back(word());
      } else if (is_digit(ch)) {
        out.push_back(number());
      } else if (ch == '"' || ch == '\'') {
        out.push_back(quoted());
      } else if (ch == '&') {
        long line = line_, col = col_;
        advance(1);
        S text("&", m_);
        if (pos_ < t_.size() && is_ascii_alpha(t_[pos_])) text += word().text;
        out.push_back(Tok{K::FieldRef, std::move(text), line, col});
      } else {
        bool matched = false;
        for (auto p : kPunct) {
          if (starts(p)) {
            long line = line_, col = col_;
            advance(p.size());
            out.push_back(Tok{K::Punct, S(p, m_), line, col});
            matched = true;
            break;
          }
        }
        if (!matched) {
          S word(m_);
          put_utf8(word, ch);
          S msg("unexpected character ", m_);
          put_repr(msg, word);
          fail(msg, line_, col_);
        }
      }
    }
  }

 private:
  [[noreturn]] void fail(std::string_view words, long line, long col) {
    S m(m_);
    m += src_;
    m += ':';
    put_int(m, line);
    m += ':';
    put_int(m, col);
    m += ": ";
    m += words;
    throw Syntax{std::move(m)};
  }
  bool starts(std::string_view s) const {
    if (t_.size() - pos_ < s.size()) return false;
    for (std::size_t i = 0; i < s.size(); ++i)
      if (t_[pos_ + i] != static_cast<unsigned char>(s[i])) return false;
    return true;
  }
  void advance(std::size_t n) {
    for (std::size_t i = 0; i < n && pos_ < t_.size(); ++i) {
      if (t_[pos_] == '\n') {
        ++line_;
        col_ = 1;
      } else {
        ++col_;
      }
      ++pos_;
    }
  }
  void skip_trivia() {
    while (pos_ < t_.size()) {
      char32_t ch = t_[pos_];
      if (is_space(ch)) {
        advance(1);
      } else if (starts("--")) {
        advance(2);  // X.680 12.6.3: to the next `--` or the end of the line
        while (pos_ < t_.size()) {
          if (t_[pos_] == '\n') break;
          if (starts("--")) {
            advance(2);
            break;
          }
          advance(1);
        }
      } else if (starts("/*")) {
        long line = line_, col = col_;
        int depth = 0;  // X.680 12.6.4: they nest
        for (;;) {
          if (pos_ >= t_.size()) fail("unterminated /* comment", line, col);
          if (starts("/*")) {
            advance(2);
            ++depth;
          } else if (starts("*/")) {
            advance(2);
            if (--depth == 0) break;
          } else {
            advance(1);
          }
        }
      } else {
        return;
      }
    }
  }
  Tok word() {
    long line = line_, col = col_;
    std::size_t start = pos_;
    advance(1);
    while (pos_ < t_.size()) {
      char32_t ch = t_[pos_];
      if (is_ascii_alnum(ch) || ch == '_') {
        advance(1);
      } else if (ch == '-' && pos_ + 1 < t_.size() && is_ascii_alnum(t_[pos_ + 1])) {
        advance(2);
      } else {
        break;
      }
    }
    S text(m_);
    for (std::size_t i = start; i < pos_; ++i) text.push_back(static_cast<char>(t_[i]));
    if (is_reserved(text)) return Tok{K::Reserved, std::move(text), line, col};
    K kind = (text[0] >= 'A' && text[0] <= 'Z') ? K::TypeRef : K::Ident;
    return Tok{kind, std::move(text), line, col};
  }
  Tok number() {
    long line = line_, col = col_;
    S text(m_);
    while (pos_ < t_.size() && is_digit(t_[pos_])) {
      text.push_back(static_cast<char>(t_[pos_]));
      advance(1);
    }
    if (text.size() > 1 && text[0] == '0') {
      S msg("number ", m_);
      put_repr(msg, text);
      msg += " has a leading zero (X.680 12.8)";
      fail(msg, line, col);
    }
    return Tok{K::Number, std::move(text), line, col};
  }
  Tok quoted() {
    long line = line_, col = col_;
    char32_t quote = t_[pos_];
    advance(1);
    V<char32_t> body(m_);
    for (;;) {
      if (pos_ >= t_.size()) fail("unterminated string", line, col);
      char32_t ch = t_[pos_];
      if (ch == quote) {
        advance(1);
        if (quote == '"' && pos_ < t_.size() && t_[pos_] == '"') {  // X.680 12.14: "" is one quote
          body.push_back('"');
          advance(1);
          continue;
        }
        break;
      }
      body.push_back(ch);
      advance(1);
    }
    if (quote == '"') {
      S text(m_);
      for (char32_t c : body) put_utf8(text, c);
      return Tok{K::CStr, std::move(text), line, col};
    }
    char32_t suffix = pos_ < t_.size() ? t_[pos_] : 0;
    S stripped(m_);
    bool ascii = true;
    for (char32_t c : body) {
      if (is_space(c)) continue;  // X.680 12.10, 12.12: white space only
      if (c >= 0x80) ascii = false;
      put_utf8(stripped, c);
    }
    if (suffix == 'B' || suffix == 'b') {
      advance(1);
      for (char c : stripped)
        if (c != '0' && c != '1') fail("bstring must contain only 0 and 1 (X.680 12.10)", line, col);
      if (!ascii) fail("bstring must contain only 0 and 1 (X.680 12.10)", line, col);
      return Tok{K::BStr, std::move(stripped), line, col};
    }
    if (suffix == 'H' || suffix == 'h') {
      advance(1);
      for (char &c : stripped) {
        bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) fail("hstring must be hexadecimal (X.680 12.12)", line, col);
        if (c >= 'a' && c <= 'f') c = static_cast<char>(c - 32);
      }
      if (!ascii) fail("hstring must be hexadecimal (X.680 12.12)", line, col);
      return Tok{K::HStr, std::move(stripped), line, col};
    }
    fail("a '...' literal must be followed by B or H (X.680 12.10/12.12)", line, col);
  }

  const V<char32_t> &t_;
  std::string_view src_;
  Mem *m_;
  std::size_t pos_ = 0;
  long line_ = 1, col_ = 1;
};

// --- the tree (ast.py, as much of it as printing reads) --------------------------------------------------------------

enum class T : std::uint8_t {
  // types
  TypeRef, Builtin, Tagged, Constrained, ParamRef, Open, SeqOf, SetOf, Seq, Set, Choice, Selection,
  // component-list items
  Comp, Marker, Group, CompsOf,
  // values
  VInt, VStr, VBool, VNull, VBits, VOid, VBraced, VRef, VChoice, VOpen, VField, VNamed,
  // constraints (X.680 49-51, X.682 9 and 11)
  CSingle, CRange, CSize, CFrom, CUnion, CInter, CExt, CTypeRef, CContents, CUser,
  // the rest
  NamedNum, Arc, ActName, ActBraced, Table, Field,
  TypeAssign, ValueAssign, ClassAssign, ObjAssign, ParamAssign, Import,
};

struct Node {
  Node(T kind, Mem *m) : t(kind), a(m), b(m), c(m), xs(m), ys(m), zs(m), ss(m) {}
  T t;
  S a, b, c;
  V<Node *> xs, ys, zs;
  V<S> ss;
  Node *p = nullptr, *q = nullptr;
  bool f = false, g = false, h = false;
};

// A class as the parser keeps it (`classes_seen`): what reading one of its objects needs.
struct FieldInfo {
  S name, kind, governor;
  bool is_type = false, has_governor = false;
};
struct ClassInfo {
  V<FieldInfo> fields;
  V<S> syntax;
};

// A signed decimal of any length, for the one sum the parser does (an enumeration's next implicit number).
struct Dec {
  bool neg = false;
  S digits;
};
int cmp_mag(const S &a, const S &b) {
  if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
  int r = a.compare(b);
  return r < 0 ? -1 : r > 0 ? 1 : 0;
}
int cmp(const Dec &x, const Dec &y) {
  if (x.neg != y.neg) return x.neg ? -1 : 1;
  int r = cmp_mag(x.digits, y.digits);
  return x.neg ? -r : r;
}
Dec plus_one(const Dec &from) {
  Dec x{from.neg, S(from.digits, from.digits.get_allocator())};  // a copy constructor would take the global heap
  if (!x.neg) {
    int i = static_cast<int>(x.digits.size()) - 1;
    while (i >= 0 && x.digits[i] == '9') x.digits[i--] = '0';
    if (i < 0) x.digits.insert(x.digits.begin(), '1');
    else ++x.digits[i];
    return x;
  }
  int i = static_cast<int>(x.digits.size()) - 1;  // -(m) + 1 = -(m - 1)
  while (x.digits[i] == '0') x.digits[i--] = '9';
  --x.digits[i];
  std::size_t lead = 0;
  while (lead + 1 < x.digits.size() && x.digits[lead] == '0') ++lead;
  x.digits.erase(0, lead);
  if (x.digits == "0") x.neg = false;
  return x;
}
S dec_text(const Dec &d, Mem *m) {
  S s(m);
  if (d.neg && d.digits != "0") s += '-';
  s += d.digits;
  return s;
}

// --- the parser (parser.py) ------------------------------------------------------------------------------------------

constexpr std::string_view kSimpleBuiltins[] = {
    "BOOLEAN", "NULL", "REAL", "UTF8String", "NumericString", "PrintableString", "TeletexString", "T61String",
    "VideotexString", "IA5String", "GraphicString", "VisibleString", "ISO646String", "GeneralString",
    "UniversalString", "BMPString", "ObjectDescriptor", "UTCTime", "GeneralizedTime", "DATE", "TIME-OF-DAY",
    "DATE-TIME", "DURATION", "EXTERNAL", "TIME", "OID-IRI", "RELATIVE-OID-IRI", "RELATIVE-OID"};

struct Restatable {
  std::string_view name;
  int number;
};
constexpr Restatable kRestatable[] = {{"UTF8String", 12},      {"NumericString", 18}, {"PrintableString", 19},
                                      {"TeletexString", 20},   {"T61String", 20},     {"VideotexString", 21},
                                      {"IA5String", 22},       {"GraphicString", 25}, {"VisibleString", 26},
                                      {"ISO646String", 26},    {"GeneralString", 27}, {"UniversalString", 28},
                                      {"BMPString", 30}};
int restatable(std::string_view w) {
  for (auto r : kRestatable)
    if (r.name == w) return r.number;
  return -1;
}

bool in(std::string_view w, std::initializer_list<std::string_view> set) {
  for (auto s : set)
    if (s == w) return true;
  return false;
}

bool has_lower(std::string_view w) {
  for (char c : w)
    if (c >= 'a' && c <= 'z') return true;
  return false;
}

constexpr const char *kTypeIdentifier =
    "CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type } WITH SYNTAX { &Type IDENTIFIED BY &id }";
constexpr const char *kAbstractSyntax =
    "CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type, &property BIT STRING { handles-invalid-encodings(0) } DEFAULT {} }"
    " WITH SYNTAX { &Type IDENTIFIED BY &id [HAS PROPERTY &property] }";

struct Module {
  explicit Module(Mem *m) : name(m), tag_default(m), exports(m), imports(m), assignments(m) {}
  S name;
  Node *oid = nullptr;
  S tag_default;
  bool extensible = false, has_exports = false;
  V<S> exports;
  V<Node *> imports;
  V<Node *> assignments;
};

class Parser {
 public:
  Parser(V<Tok> tokens, std::string_view src, Mem *m, bool bootstrap)
      : tk_(std::move(tokens)), src_(src), m_(m), nodes_(m), classes_(m), class_names_(m), types_(m), imported_(m) {
    for (auto &t : tk_)  // X.680 12.38 reserves the useful classes' names; as references they are classes
      if (t.kind == K::Reserved && (t.text == "TYPE-IDENTIFIER" || t.text == "ABSTRACT-SYNTAX")) t.kind = K::TypeRef;
    if (!bootstrap) seed_useful_classes();
  }
  Parser(const Parser &) = delete;
  Parser &operator=(const Parser &) = delete;
  // The tree's nodes are the arena's, but a container in one may have grown past the arena's largest class into the
  // caller's allocator directly: each node is destroyed here, on success and on every refusal alike.
  ~Parser() {
    for (Node *n : nodes_) {
      if (!n) continue;  // the slot of a node whose allocation was refused
      n->~Node();
      m_->deallocate(n, sizeof(Node), alignof(Node));
    }
  }

  Module parse_module() {
    Module mod(m_);
    mod.name = expect(K::TypeRef).text;
    if (at_punct("{")) mod.oid = parse_oid_value();
    expect_word("DEFINITIONS");
    mod.tag_default = S("EXPLICIT", m_);
    for (const char *kw : {"EXPLICIT", "IMPLICIT", "AUTOMATIC"}) {
      if (at_word(kw)) {
        take();
        expect_word("TAGS");
        mod.tag_default = S(kw, m_);
        break;
      }
    }
    if (at_word("EXTENSIBILITY")) {
      take();
      expect_word("IMPLIED");
      mod.extensible = true;
    }
    expect_punct("::=");
    expect_word("BEGIN");
    body_header(mod);
    while (!at_word("END")) {
      if (cur().kind == K::End) fail("module is missing its END (X.680 13.1)");
      Node *a = parse_assignment();
      Node *body = a->t == T::ParamAssign ? a->p : a;
      if (body->t == T::TypeAssign) types_.push_back(a->a);
      mod.assignments.push_back(a);
    }
    expect_word("END");
    return mod;
  }

  const Tok &cur() const { return tk_[i_]; }
  [[noreturn]] void fail(std::string_view words) { fail_at(words, cur()); }

  // The useful classes' fields and syntax, as the bootstrap module reads them.
  const V<S> &class_names_list() const { return class_names_; }
  const V<ClassInfo> &class_infos() const { return classes_; }
  void adopt_classes(const V<S> &names, const V<ClassInfo> &infos) {
    for (std::size_t k = 0; k < names.size(); ++k) {
      class_names_.push_back(names[k]);  // a string element is made with the vector's arena
      classes_.push_back(copy_of(infos[k]));
    }
  }
  // A class record in this parser's arena: a record's copy constructor would copy its strings onto the global heap
  // (a polymorphic allocator copied by a copy constructor is the default resource).
  ClassInfo copy_of(const ClassInfo &c) const {
    ClassInfo out{V<FieldInfo>(m_), V<S>(c.syntax, m_)};
    out.fields.reserve(c.fields.size());
    for (const FieldInfo &f : c.fields)
      out.fields.push_back(FieldInfo{S(f.name, m_), S(f.kind, m_), S(f.governor, m_), f.is_type, f.has_governor});
    return out;
  }

 private:
  // ---- tokens
  const Tok &peek(std::size_t off) const { return tk_[std::min(i_ + off, tk_.size() - 1)]; }
  [[noreturn]] void fail_at(std::string_view words, const Tok &t) {
    S m(m_);
    m += src_;
    m += ':';
    put_int(m, t.line);
    m += ':';
    put_int(m, t.col);
    m += ": ";
    m += words;
    throw Syntax{std::move(m)};
  }
  bool at(K k, std::string_view text = {}, std::size_t off = 0, bool any = true) const {
    const Tok &t = peek(off);
    return t.kind == k && (any || t.text == text);
  }
  bool at_kind(K k, std::size_t off = 0) const { return peek(off).kind == k; }
  bool at_punct(std::string_view p, std::size_t off = 0) const {
    const Tok &t = peek(off);
    return t.kind == K::Punct && t.text == p;
  }
  bool at_word(std::string_view w, std::size_t off = 0) const {
    const Tok &t = peek(off);
    return t.kind == K::Reserved && t.text == w;
  }
  const Tok &take() {
    const Tok &t = tk_[i_];
    if (t.kind != K::End) ++i_;
    return t;
  }
  bool accept_punct(std::string_view p) {
    if (at_punct(p)) {
      take();
      return true;
    }
    return false;
  }
  bool accept_word(std::string_view w) {
    if (at_word(w)) {
      take();
      return true;
    }
    return false;
  }
  [[noreturn]] void expected(std::string_view want_words) {
    S msg("expected ", m_);
    msg += want_words;
    msg += ", found ";
    put_repr(msg, cur().text);
    fail(msg);
  }
  const Tok &expect(K k) {
    if (!at_kind(k)) expected(kind_name(k));
    return take();
  }
  const Tok &expect_word(std::string_view w) {
    if (!at_word(w)) {
      S want(m_);
      put_repr(want, w);
      expected(want);
    }
    return take();
  }
  const Tok &expect_punct(std::string_view p) {
    if (!at_punct(p)) {
      S want(m_);
      put_repr(want, p);
      expected(want);
    }
    return take();
  }
  Node *node(T t) {
    nodes_.push_back(nullptr);  // the slot first: a refused growth leaves nothing unowned
    void *mem = m_->allocate(sizeof(Node), alignof(Node));
    Node *n = ::new (mem) Node(t, m_);  // constructs empty containers: allocates nothing
    nodes_.back() = n;
    return n;
  }
  S str(std::string_view s) { return S(s, m_); }

  struct Depth {
    explicit Depth(int &d) : d_(d) {
      if (++d_ > BCIR_AF_MAX_DEPTH) throw TooDeep{};
    }
    ~Depth() { --d_; }
    int &d_;
  };

  // ---- classes seen
  int class_index(std::string_view name) const {
    for (std::size_t k = 0; k < class_names_.size(); ++k)
      if (class_names_[k] == name) return static_cast<int>(k);
    return -1;
  }
  const ClassInfo *class_of(std::string_view name) const {
    int k = class_index(name);
    return k < 0 ? nullptr : &classes_[k];
  }
  void see_class(const S &name, ClassInfo info) {
    int k = class_index(name);
    if (k >= 0) {
      classes_[k] = std::move(info);
    } else {
      class_names_.push_back(name);
      classes_.push_back(std::move(info));
    }
  }
  bool type_seen(std::string_view name) const {
    for (auto &n : types_)
      if (n == name) return true;
    return false;
  }
  bool symbol_imported(std::string_view name) const {
    for (auto &n : imported_)
      if (n == name) return true;
    return false;
  }
  bool names_a_class(std::string_view name) const {
    if (class_index(name) >= 0) return true;
    if (type_seen(name) || name == "ANY") return false;  // ANY: X.208's open type, a typereference here
    return !has_lower(name);
  }
  void seed_useful_classes();

  // ---- clause 13
  void body_header(Module &mod) {
    if (at_word("EXPORTS")) {
      take();
      if (at_word("ALL")) {
        take();
      } else {
        mod.has_exports = true;
        mod.exports = symbol_list();
      }
      expect_punct(";");
    }
    if (at_word("IMPORTS")) {
      take();
      while (!at_punct(";")) {
        Node *g = node(T::Import);
        g->ss = symbol_list();
        for (auto &s : g->ss) imported_.push_back(s);
        expect_word("FROM");
        g->a = expect(K::TypeRef).text;
        if (at_punct("{")) {
          g->p = parse_oid_value();
        } else if (cur().kind == K::Ident && !(at_punct(",", 1) || at_word("FROM", 1) || at_punct("{", 1))) {
          g->b = take().text;  // an AssignedIdentifier that is a DefinedValue
          g->f = true;
        }
        if (at_word("WITH") && (peek(1).text == "SUCCESSORS" || peek(1).text == "DESCENDANTS")) {
          take();
          g->c = take().text;
          g->g = true;
        }
        mod.imports.push_back(g);
      }
      expect_punct(";");
    }
  }
  V<S> symbol_list() {
    V<S> out(m_);
    while (cur().kind == K::TypeRef || cur().kind == K::Ident ||
           (cur().kind == K::Reserved && restatable(cur().text) >= 0)) {
      out.push_back(take().text);
      if (at_punct("{") && at_punct("}", 1)) {
        take();
        take();
      }
      if (!accept_punct(",")) break;
    }
    return out;
  }

  Node *parse_assignment() {
    const Tok &tok = cur();
    if (tok.kind == K::Reserved && restatable(tok.text) >= 0 && at_punct("::=", 1)) return universal_restatement();
    if (at_word("ENCODING-CONTROL")) fail("X.692 encoding control sections are not supported (roadmap phase G)");
    if ((tok.kind == K::TypeRef || tok.kind == K::Ident) && peek(1).kind == K::TypeRef && at_punct("::=", 2) &&
        names_a_class(peek(1).text) && !(tok.kind == K::Ident && starts_a_literal(3)))
      return parse_object_or_set(nullptr);
    if ((tok.kind == K::TypeRef || tok.kind == K::Ident) && at_punct("{", 1)) {
      std::size_t save = i_;
      S name(take().text, m_);
      V<S> params(m_);
      V<Node *> governors(m_);
      if (parameter_list(params, governors)) {
        Node *pa = node(T::ParamAssign);
        pa->a = name;
        pa->ss = std::move(params);
        pa->xs = std::move(governors);
        pa->p = assignment_body(name);
        return pa;
      }
      i_ = save;
    }
    if (tok.kind == K::TypeRef) {
      S name(take().text, m_);
      if (!at_punct("::=")) {  // X.680 15.6 a ValueSetTypeAssignment
        Node *vt = parse_type();
        expect_punct("::=");
        Node *spec = value_set();
        Node *ta = node(T::TypeAssign);
        ta->a = name;
        if (!spec) {
          ta->p = vt;
        } else {
          Node *c = node(T::Constrained);
          c->p = vt;
          c->xs.push_back(spec);
          ta->p = c;
        }
        return ta;
      }
      expect_punct("::=");
      if (at_word("CLASS")) return parse_class(name);
      if (class_alias_ahead(name)) return class_alias(name);
      Node *ta = node(T::TypeAssign);
      ta->a = name;
      ta->p = parse_type();
      return ta;
    }
    if (tok.kind == K::Ident) {
      S name(take().text, m_);
      Node *va = node(T::ValueAssign);
      va->a = name;
      va->p = parse_type();
      expect_punct("::=");
      va->q = parse_value();
      return va;
    }
    S msg("expected an assignment, found ", m_);
    put_repr(msg, tok.text);
    fail(msg);
  }

  Node *universal_restatement() {
    const Tok &token = take();
    expect_punct("::=");
    Node *body = parse_type();
    int number = restatable(token.text);
    S want(m_);
    put_int(want, number);
    bool ok = body->t == T::Tagged && body->a == "UNIVERSAL" && body->b == want &&
              body->c == "IMPLICIT" && body->p->t == T::Builtin && body->p->a == "OCTET STRING";
    if (!ok) {
      S msg(token.text, m_);
      msg += " is X.680's own type; a module may restate it only as [UNIVERSAL ";
      put_int(msg, number);
      msg += "] IMPLICIT OCTET STRING (X.690 8.23.3)";
      fail_at(msg, token);
    }
    Node *ta = node(T::TypeAssign);
    ta->a = token.text;
    ta->p = body;
    return ta;
  }

  bool class_alias_ahead(const S &name) const {
    const Tok &target = cur();
    if (has_lower(name) || target.kind != K::TypeRef) return false;
    if (has_lower(target.text) || type_seen(target.text)) return false;
    if (at_punct(".", 1) || at_punct("{", 1) || at_punct("(", 1)) return false;
    return class_index(target.text) >= 0 || symbol_imported(target.text);
  }
  Node *class_alias(const S &name) {
    S target(take().text, m_);
    const ClassInfo *seen = class_of(target);
    Node *ca = node(T::ClassAssign);
    ca->a = name;
    ca->b = target;
    ca->f = true;  // an alias: printed `NAME ::= OTHER`
    ClassInfo info = seen ? copy_of(*seen) : ClassInfo{V<FieldInfo>(m_), V<S>(m_)};
    see_class(name, std::move(info));
    return ca;
  }

  bool starts_a_literal(std::size_t off) const {
    const Tok &t = peek(off);
    if (t.kind == K::Number || t.kind == K::CStr || t.kind == K::BStr || t.kind == K::HStr) return true;
    if (t.kind == K::Punct && t.text == "-") return true;
    return t.kind == K::Reserved &&
           in(t.text, {"TRUE", "FALSE", "NULL", "PLUS-INFINITY", "MINUS-INFINITY", "NOT-A-NUMBER"});
  }

  Node *value_set() {
    expect_punct("{");
    Node *root = unions();
    bool extensible = false;
    Node *additions = nullptr;
    if (accept_punct(",")) {
      expect_punct("...");
      extensible = true;
      if (accept_punct(",")) additions = unions();
    }
    expect_punct("}");
    if (!root) return nullptr;
    if (!extensible) return root;
    Node *e = node(T::CExt);
    e->p = root;
    e->q = additions;
    return e;
  }

  Node *assignment_body(const S &name) {
    if (at_kind(K::TypeRef) && at_punct("::=", 1) && names_a_class(cur().text) &&
        !(!name.empty() && name[0] >= 'a' && name[0] <= 'z' && starts_a_literal(2)))
      return parse_object_or_set(&name);
    if (at_punct("::=")) {
      take();
      if (at_word("CLASS")) return parse_class(name);
      Node *ta = node(T::TypeAssign);
      ta->a = name;
      ta->p = parse_type();
      return ta;
    }
    Node *va = node(T::ValueAssign);
    va->a = name;
    va->p = parse_type();
    expect_punct("::=");
    va->q = parse_value();
    return va;
  }

  // X.683 8.3: a ParameterList, or false with nothing consumed.
  bool parameter_list(V<S> &params, V<Node *> &governors) {
    std::size_t save = i_;
    if (!at_punct("{")) return false;
    take();
    while (!at_punct("}")) {
      Node *governor = nullptr;
      if (!(at_punct(",", 1) || at_punct("}", 1))) {
        try {
          governor = parse_type();
        } catch (const Syntax &) {
          i_ = save;
          return false;
        }
        if (!at_punct(":")) {
          i_ = save;
          return false;
        }
        take();
      }
      K k = cur().kind;
      if (!(k == K::TypeRef || k == K::Ident || k == K::FieldRef)) {
        i_ = save;
        return false;
      }
      params.push_back(take().text);
      governors.push_back(governor);
      if (!accept_punct(",")) break;
    }
    if (!at_punct("}") || params.empty()) {
      i_ = save;
      params.clear();
      governors.clear();
      return false;
    }
    take();
    if (!(at_punct("::=") || at_kind(K::TypeRef) || at_kind(K::Reserved) || at_kind(K::Ident))) {
      i_ = save;
      params.clear();
      governors.clear();
      return false;
    }
    return true;
  }

  // ---- X.681
  Node *parse_class(const S &name) {
    expect_word("CLASS");
    expect_punct("{");
    Node *ca = node(T::ClassAssign);
    ca->a = name;
    ClassInfo info{V<FieldInfo>(m_), V<S>(m_)};
    while (!at_punct("}")) {
      const Tok &token = expect(K::FieldRef);
      if (token.text.size() < 2) fail_at("a field reference needs a name after '&'", token);
      bool upper = token.text[1] >= 'A' && token.text[1] <= 'Z';
      FieldInfo fi{S(token.text, m_), str(upper ? "type" : "value"), S(m_), false, false};
      Node *f = node(T::Field);
      f->a = token.text;
      if (!(at_punct(",") || at_punct("}") || at_word("OPTIONAL") || at_word("UNIQUE") || at_word("DEFAULT"))) {
        if (cur().kind == K::TypeRef && names_a_class(cur().text) && !at_punct(".", 1)) {
          fi.governor = take().text;
          fi.has_governor = true;
          fi.kind = str(upper ? "object-set" : "object");
          f->b = fi.governor;
          f->f = true;
        } else if (cur().kind == K::FieldRef) {
          f->c = take().text;  // X.681 9.8, 9.9: the type field whose setting is this field's type
          fi.kind = str(upper ? "value-set" : "value");
        } else {
          f->p = parse_type();
          fi.kind = str(upper ? "value-set" : "value");
        }
      }
      f->g = accept_word("UNIQUE");
      f->h = accept_word("OPTIONAL");
      if (at_word("DEFAULT")) {
        take();
        skip_setting(fi.kind);
      }
      fi.is_type = fi.kind == "type";
      info.fields.push_back(std::move(fi));
      ca->xs.push_back(f);
      if (!accept_punct(",")) break;
    }
    expect_punct("}");
    if (at_word("WITH")) {
      take();
      expect_word("SYNTAX");
      std::size_t start = i_;
      if (!at_punct("{")) expect_punct("{");  // X.681 10.1: the SyntaxList is braced
      skip_balanced("{", "}");
      for (std::size_t k = start + 1; k + 1 < i_; ++k) {
        const S &text = tk_[k].text;
        if (text == "[[" || text == "]]") {  // two optional-group brackets, not a version bracket
          info.syntax.push_back(S(1, text[0], m_));
          info.syntax.push_back(S(1, text[0], m_));
        } else {
          info.syntax.push_back(text);
        }
      }
      long depth = 0;
      for (auto &text : info.syntax) {
        depth += text == "[" ? 1 : text == "]" ? -1 : 0;
        if (depth < 0) break;
      }
      if (depth != 0) fail("the WITH SYNTAX list's optional groups do not balance (X.681 10.5)");
    }
    ca->ss = info.syntax;
    see_class(name, std::move(info));
    return ca;
  }

  Node *parse_object_or_set(const S *given) {
    S name(given ? *given : take().text, m_);
    S object_class(expect(K::TypeRef).text, m_);
    expect_punct("::=");
    std::size_t start = i_;
    Node *oa = node(T::ObjAssign);
    oa->a = name;
    oa->b = object_class;
    if (!at_punct("{")) {
      take();
      oa->c = raw_span(start, i_);
      return oa;
    }
    bool is_set = name[0] >= 'A' && name[0] <= 'Z';
    const ClassInfo *cls = class_of(object_class);
    try {
      if (is_set) object_set_body(cls);
      else object_body(cls);
    } catch (const Syntax &) {
      // X.681 11.3's forms this front end cannot read yet: the raw span, which is what is printed.
      i_ = start;
      skip_balanced("{", "}");
    }
    oa->c = raw_span(start, i_);
    return oa;
  }

  void object_body(const ClassInfo *cls) {
    Depth d(depth_);
    expect_punct("{");
    if (cls && !cls->syntax.empty()) {
      match_syntax(cls, cls->syntax, 0, cls->syntax.size());
    } else {
      while (!at_punct("}")) {
        S field(expect(K::FieldRef).text, m_);
        parse_setting(cls, field);
        if (!accept_punct(",")) break;
      }
    }
    expect_punct("}");
  }

  void skip_setting(const S &kind) {
    if (kind == "type") parse_type();
    else if (at_punct("{")) skip_balanced("{", "}");
    else parse_value();
  }

  void match_syntax(const ClassInfo *cls, const V<S> &syntax, std::size_t from, std::size_t to) {
    Depth d(depth_);
    std::size_t k = from;
    while (k < to) {
      const S &token = syntax[k];
      if (token == "[") {
        long depth = 1;
        std::size_t j = k + 1;
        while (depth) {
          if (j == to) fail("an optional group of the WITH SYNTAX is not closed");
          depth += syntax[j] == "[" ? 1 : syntax[j] == "]" ? -1 : 0;
          ++j;
        }
        std::size_t g0 = k + 1, g1 = j - 1;  // the group, without its brackets
        bool present = g0 < g1 && !at_punct("}") &&
                       (syntax[g0][0] == '&' || syntax[g0] == "[" || cur().text == syntax[g0]);
        if (present) match_syntax(cls, syntax, g0, g1);
        k = j;
        continue;
      }
      if (!token.empty() && token[0] == '&') {
        parse_setting(cls, token);
      } else if (cur().text == token) {
        take();
      } else {
        S msg("object does not match the WITH SYNTAX of its class: expected ", m_);
        put_repr(msg, token);
        msg += " (X.681 11.4/11.6)";
        fail(msg);
      }
      accept_punct(",");
      ++k;
    }
  }

  void parse_setting(const ClassInfo *cls, const S &field_name) {
    const FieldInfo *field = nullptr;
    if (cls)
      for (auto &f : cls->fields)
        if (f.name == field_name) {
          field = &f;
          break;
        }
    S kind(m_);
    if (field && !field->kind.empty()) kind = field->kind;
    if (kind == "object" || kind == "object-set" || kind == "value-set") {
      if (at_punct("{")) {
        if (kind == "object") object_body(field->has_governor ? class_of(field->governor) : nullptr);
        else if (kind == "object-set") object_set_body(field->has_governor ? class_of(field->governor) : nullptr);
        else skip_balanced("{", "}");
      } else {
        take();
      }
      return;
    }
    bool is_type = field ? field->is_type : (field_name.size() > 1 && field_name[1] >= 'A' && field_name[1] <= 'Z');
    if (is_type) parse_type();
    else parse_value();
  }

  void object_set_body(const ClassInfo *cls) {
    Depth d(depth_);
    expect_punct("{");
    while (!at_punct("}")) {
      if (at_punct("...")) {
        take();
      } else if (at_punct("{")) {
        object_body(cls);
      } else if (at_kind(K::TypeRef) || at_kind(K::Ident)) {
        take();
        if (at_punct("{")) actual_parameter_list();
      } else {
        fail("an object set element must be an object, a reference or '...' (X.681 12.3)");
      }
      if (!(accept_punct("|") || accept_punct(","))) break;
    }
    expect_punct("}");
  }

  // X.682 10.3/10.7: `({ObjectSet} [{@...}])`, or nullptr with nothing consumed.
  Node *table_constraint(const S &class_name) {
    if (!(at_punct("(") && at_punct("{", 1))) return nullptr;
    std::size_t save = i_;
    take();
    Node *spec = nullptr;
    try {
      spec = table_object_set(class_name);
    } catch (const Syntax &) {
      spec = nullptr;
    }
    if (!spec) {
      i_ = save;
      return nullptr;
    }
    V<S> ats(m_);
    if (at_punct("{")) {
      take();
      while (!at_punct("}")) {
        if (!at_punct("@")) {
          i_ = save;
          return nullptr;
        }
        take();
        S text("@", m_);
        while (at_punct(".")) {
          take();
          text += '.';
        }
        text += expect(K::Ident).text;
        while (at_punct(".")) {
          take();
          text += '.';
          text += expect(K::Ident).text;
        }
        ats.push_back(text);
        if (!accept_punct(",")) break;
      }
      expect_punct("}");
    }
    if (!at_punct(")")) {
      i_ = save;
      return nullptr;
    }
    take();
    Node *table = node(T::Table);
    table->ss = std::move(ats);
    if (spec->xs.size() == 1 && spec->xs[0]->t == T::ActName && !spec->xs[0]->a.empty() &&
        spec->xs[0]->a[0] >= 'A' && spec->xs[0]->a[0] <= 'Z' && !spec->f) {
      table->a = spec->xs[0]->a;  // one plain object set reference
    } else {
      table->c = spec->c;  // the spec, printed as its tokens
      table->f = true;
    }
    return table;
  }
  // An ObjectSetSpec in a table constraint, or nullptr where the braces are a value.
  Node *table_object_set(const S &class_name) {
    std::size_t start = i_;
    expect_punct("{");
    const ClassInfo *cls = class_name.empty() ? nullptr : class_of(class_name);
    Node *spec = node(T::Table);
    while (!at_punct("}")) {
      if (at_punct("...")) {
        take();
        spec->f = true;
      } else if (at_punct("{")) {
        object_body(cls);
        spec->xs.push_back(node(T::ActBraced));
      } else if (at_kind(K::TypeRef) || at_kind(K::Ident)) {
        Node *e = node(T::ActName);
        e->a = take().text;
        if (at_punct("{")) {
          actual_parameter_list();
          e->t = T::ParamRef;
        }
        spec->xs.push_back(e);
      } else {
        return nullptr;
      }
      if (at_word("UNION")) take();
      else if (!(accept_punct("|") || accept_punct(","))) break;
    }
    expect_punct("}");
    if (spec->xs.empty() && !spec->f) return nullptr;
    spec->c = raw_span(start, i_);
    return spec;
  }

  S raw_span(std::size_t start, std::size_t stop) {
    S out(m_);
    bool first = true;
    for (std::size_t k = start; k < stop; ++k) {
      const Tok &t = tk_[k];
      if (t.kind == K::End) continue;
      if (!first) out += ' ';
      first = false;
      if (t.kind == K::CStr) {
        out += '"';
        for (char c : t.text) {
          if (c == '"') out += "\"\"";
          else out += c;
        }
        out += '"';
      } else if (t.kind == K::BStr) {
        out += '\'';
        out += t.text;
        out += "'B";
      } else if (t.kind == K::HStr) {
        out += '\'';
        out += t.text;
        out += "'H";
      } else {
        out += t.text;
      }
    }
    return out;
  }

  // ---- clauses 16-31: types
 public:
  Node *parse_type() {
    Depth d(depth_);
    Node *n = untagged_type();
    Node *c = nullptr;
    while (at_punct("(") || at_word("SIZE") || at_word("WITH") || at_word("FROM")) {
      Node *built = constraint();
      if (built) {
        if (!c) {
          c = node(T::Constrained);
          c->p = n;
        }
        c->xs.push_back(built);
      }
    }
    return c ? c : n;
  }

 private:
  Node *untagged_type() {
    if (at_punct("[")) return tagged_type();
    const Tok &tok = cur();
    if (tok.kind == K::Reserved) {
      if (tok.text == "INSTANCE") return instance_of();
      if (tok.text == "CLASS") fail("X.681 information object classes are not supported");
      if (tok.text == "ENCODING-CONTROL") fail("X.692 encoding control sections are not supported");
      for (auto b : kSimpleBuiltins)
        if (tok.text == b) {
          take();
          return builtin(b);
        }
      if (tok.text == "INTEGER") {
        take();
        Node *n = builtin("INTEGER");
        named_numbers(n->xs);
        return n;
      }
      if (tok.text == "ENUMERATED") {
        take();
        Node *n = builtin("ENUMERATED");
        enumerations(n);
        return n;
      }
      if (tok.text == "BIT") {
        take();
        expect_word("STRING");
        Node *n = builtin("BIT STRING");
        named_numbers(n->xs);
        return n;
      }
      if (tok.text == "OCTET") {
        take();
        expect_word("STRING");
        return builtin("OCTET STRING");
      }
      if (tok.text == "OBJECT") {
        take();
        expect_word("IDENTIFIER");
        return builtin("OBJECT IDENTIFIER");
      }
      if (tok.text == "CHARACTER") {
        take();
        expect_word("STRING");
        return builtin("CHARACTER STRING");
      }
      if (tok.text == "EMBEDDED") {
        take();
        expect_word("PDV");
        return builtin("EMBEDDED PDV");
      }
      if (tok.text == "SEQUENCE") return sequence();
      if (tok.text == "SET") return set();
      if (tok.text == "CHOICE") {
        take();
        Node *n = node(T::Choice);
        component_list(n->xs, true);
        return n;
      }
      S msg(m_);
      put_repr(msg, tok.text);
      msg += " is a reserved word, not a type";
      fail(msg);
    }
    if (tok.kind == K::Ident && at_punct("<", 1)) {  // X.680 30 a SelectionType
      Node *n = node(T::Selection);
      n->a = take().text;
      take();
      n->p = parse_type();
      return n;
    }
    if (tok.kind == K::TypeRef) {
      if (tok.text == "ANY") {  // the X.680:1988 spelling of an open type
        take();
        Node *n = node(T::Open);
        if (at(K::TypeRef) && cur().text == "DEFINED") {
          take();
          expect_word("BY");
          n->c = expect(K::Ident).text;
          n->g = true;
        }
        return n;
      }
      if (at_punct(".", 1) && peek(2).kind == K::FieldRef) {  // CLASS.&field
        Node *n = node(T::Open);
        n->f = true;
        n->a = take().text;
        take();
        n->b = take().text;
        n->p = table_constraint(n->a);
        return n;
      }
      if (at_punct(".", 1) && peek(2).kind == K::TypeRef) {  // Module.Type
        Node *n = node(T::TypeRef);
        n->b = take().text;
        n->g = true;
        take();
        n->a = take().text;
        return n;
      }
      S name(take().text, m_);
      if (at_punct("{")) {  // X.683 9.2
        Node *n = node(T::ParamRef);
        n->a = name;
        n->xs = actual_parameter_list();
        return n;
      }
      Node *n = node(T::TypeRef);
      n->a = name;
      return n;
    }
    S msg("expected a type, found ", m_);
    put_repr(msg, tok.text);
    fail(msg);
  }

  Node *builtin(std::string_view name) {
    Node *n = node(T::Builtin);
    n->a = str(name);
    return n;
  }

  Node *instance_of() {  // X.681 Annex C, built as its associated SEQUENCE
    expect_word("INSTANCE");
    expect_word("OF");
    S class_name(expect(K::TypeRef).text, m_);
    Node *id_table = table_constraint(class_name);
    Node *value_table = nullptr;
    if (id_table) {
      if (!id_table->ss.empty()) fail("INSTANCE OF takes a simple table constraint (X.681 C.10)");
      value_table = node(T::Table);
      value_table->a = id_table->a;
      value_table->c = id_table->c;
      value_table->f = id_table->f;
      value_table->ss.push_back(str("@.type-id"));
    }
    auto open = [&](std::string_view field, Node *table) {
      Node *o = node(T::Open);
      o->f = true;
      o->a = class_name;
      o->b = str(field);
      o->p = table;
      return o;
    };
    Node *seq = node(T::Seq);
    Node *c1 = node(T::Comp);
    c1->a = str("type-id");
    c1->p = open("&id", id_table);
    Node *c2 = node(T::Comp);
    c2->a = str("value");
    Node *inner = node(T::Tagged);
    inner->b = str("0");
    inner->c = str("EXPLICIT");
    inner->p = open("&Type", value_table);
    c2->p = inner;
    seq->xs.push_back(c1);
    seq->xs.push_back(c2);
    Node *outer = node(T::Tagged);
    outer->a = str("UNIVERSAL");
    outer->b = str("8");
    outer->c = str("IMPLICIT");
    outer->p = seq;
    return outer;
  }

  V<Node *> actual_parameter_list() {
    Depth d(depth_);
    expect_punct("{");
    V<Node *> actuals(m_);
    while (!at_punct("}")) {
      const Tok &tok = cur();
      if ((tok.kind == K::TypeRef || tok.kind == K::Ident) && (at_punct(",", 1) || at_punct("}", 1))) {
        Node *a = node(T::ActName);
        a->a = take().text;
        actuals.push_back(a);
      } else if (at_punct("{")) {
        std::size_t start = i_;
        skip_balanced("{", "}");
        Node *a = node(T::ActBraced);
        a->a = raw_span(start, i_);
        actuals.push_back(a);
      } else if (tok.kind == K::Number || tok.kind == K::CStr || tok.kind == K::BStr || tok.kind == K::HStr ||
                 at_punct("-") || (tok.kind == K::Reserved && (tok.text == "TRUE" || tok.text == "FALSE"))) {
        actuals.push_back(parse_value());
      } else {
        actuals.push_back(parse_type());
      }
      if (!accept_punct(",")) break;
    }
    expect_punct("}");
    return actuals;
  }

  Node *tagged_type() {
    expect_punct("[");
    Node *n = node(T::Tagged);
    for (const char *kw : {"UNIVERSAL", "APPLICATION", "PRIVATE"})
      if (at_word(kw)) {
        n->a = take().text;
        break;
      }
    n->b = expect(K::Number).text;
    expect_punct("]");
    if (at_word("IMPLICIT") || at_word("EXPLICIT")) n->c = take().text;
    n->p = parse_type();
    return n;
  }

  Node *of_type(T kind) {
    Node *c = nullptr;
    while (at_punct("(") || at_word("SIZE")) {
      Node *built = constraint();
      if (built) {
        if (!c) c = node(T::Constrained);
        c->xs.push_back(built);
      }
    }
    expect_word("OF");
    Node *n = node(kind);
    if (cur().kind == K::Ident && !at_punct(",", 1) && !at_punct("}", 1)) {
      n->a = take().text;
      n->f = true;
    }
    n->p = parse_type();
    if (!c) return n;
    c->p = n;
    return c;
  }
  Node *sequence() {
    expect_word("SEQUENCE");
    if (at_word("OF") || at_punct("(") || at_word("SIZE")) return of_type(T::SeqOf);
    Node *n = node(T::Seq);
    component_list(n->xs, false);
    return n;
  }
  Node *set() {
    expect_word("SET");
    if (at_word("OF") || at_punct("(") || at_word("SIZE")) return of_type(T::SetOf);
    Node *n = node(T::Set);
    component_list(n->xs, false);
    return n;
  }

  void component_list(V<Node *> &items, bool choice) {
    expect_punct("{");
    if (accept_punct("}")) return;
    for (;;) {
      if (at_punct("...")) {
        take();
        items.push_back(node(T::Marker));
      } else if (at_punct("[[")) {
        take();
        if (at_kind(K::Number) && at_punct(":", 1)) {
          take();
          take();
        }
        Node *g = node(T::Group);
        while (!at_punct("]]")) {
          g->xs.push_back(component(choice));
          if (!accept_punct(",")) break;
        }
        expect_punct("]]");
        items.push_back(g);
      } else if (at_word("COMPONENTS")) {
        if (choice) fail("COMPONENTS OF has no place in a CHOICE (X.680 29.1)");
        take();
        expect_word("OF");
        Node *c = node(T::CompsOf);
        c->p = parse_type();
        items.push_back(c);
      } else {
        items.push_back(component(choice));
      }
      if (!accept_punct(",")) break;
    }
    expect_punct("}");
  }

  Node *component(bool choice) {
    Node *c = node(T::Comp);
    c->a = expect(K::Ident).text;
    c->p = parse_type();
    if (!choice) {
      if (at_word("OPTIONAL")) {
        take();
        c->f = true;
      } else if (at_word("DEFAULT")) {
        take();
        c->q = parse_value();
        c->g = true;
      }
    }
    return c;
  }

  void named_numbers(V<Node *> &out) {
    if (!at_punct("{")) return;
    take();
    if (accept_punct("}")) return;
    for (;;) {
      Node *nn = node(T::NamedNum);
      nn->a = expect(K::Ident).text;
      expect_punct("(");
      nn->b = signed_number();
      expect_punct(")");
      out.push_back(nn);
      if (!accept_punct(",")) break;
    }
    expect_punct("}");
  }

  void enumerations(Node *n) {
    expect_punct("{");
    Dec next{false, S("0", m_)};
    bool any = false;
    Dec high{false, S(m_)};
    for (;;) {
      if (at_punct("...")) {
        take();
        n->f = true;
      } else {
        Node *nn = node(T::NamedNum);
        nn->a = expect(K::Ident).text;
        Dec number{false, S(m_)};
        if (accept_punct("(")) {
          bool neg = accept_punct("-");
          number = Dec{neg, S(expect(K::Number).text, m_)};
          if (number.digits == "0") number.neg = false;
          expect_punct(")");
        } else {
          number = next;
        }
        nn->b = dec_text(number, m_);
        (n->f ? n->ys : n->xs).push_back(nn);
        if (!any || cmp(number, high) > 0) high = number;
        any = true;
        next = plus_one(high);
      }
      if (!accept_punct(",")) break;
    }
    expect_punct("}");
  }

  S signed_number() {
    bool neg = accept_punct("-");
    S digits(expect(K::Number).text, m_);
    S out(m_);
    if (neg && digits != "0") out += '-';
    out += digits;
    return out;
  }

  // ---- clause 17: values
 public:
  Node *parse_value() {
    Depth d(depth_);
    const Tok &tok = cur();
    if (tok.kind == K::TypeRef || at_punct("[") ||
        (tok.kind == K::Reserved &&
         !in(tok.text, {"TRUE", "FALSE", "PLUS-INFINITY", "MINUS-INFINITY", "NOT-A-NUMBER", "CONTAINING"}))) {
      std::size_t save = i_;  // X.681 14.6 `Type : Value`
      try {
        Node *open_type = parse_type();
        if (at_punct(":")) {
          take();
          Node *v = node(T::VOpen);
          v->p = open_type;
          v->q = parse_value();
          return v;
        }
      } catch (const Syntax &) {
      }
      i_ = save;
    }
    if (cur().kind == K::Number || at_punct("-")) {
      Node *v = node(T::VInt);
      v->a = signed_number();
      return v;
    }
    const Tok &t = cur();
    if (t.kind == K::CStr) {
      Node *v = node(T::VStr);
      v->a = take().text;
      return v;
    }
    if (t.kind == K::BStr) {
      Node *v = node(T::VBits);
      v->a = take().text;  // the bits, left-aligned (X.680 22.9)
      return v;
    }
    if (t.kind == K::HStr) {
      Node *v = node(T::VBits);
      S bits(m_);
      for (char c : take().text) {
        int d4 = c <= '9' ? c - '0' : c - 'A' + 10;
        for (int b = 3; b >= 0; --b) bits += ((d4 >> b) & 1) ? '1' : '0';
      }
      v->a = std::move(bits);
      return v;
    }
    if (t.kind == K::Reserved) {
      if (t.text == "TRUE" || t.text == "FALSE") {
        Node *v = node(T::VBool);
        v->f = t.text == "TRUE";
        take();
        return v;
      }
      if (t.text == "NULL") {
        take();
        return node(T::VNull);
      }
    }
    if (t.kind == K::Ident) {
      if (at_punct(":", 1)) {  // X.680 29.11
        Node *v = node(T::VChoice);
        v->a = take().text;
        take();
        v->p = parse_value();
        return v;
      }
      if (at_punct(".", 1) && peek(2).kind == K::FieldRef) {  // X.681 15
        Node *v = node(T::VField);
        v->a = take().text;
        while (at_punct(".") && peek(1).kind == K::FieldRef) {
          take();
          v->b += '.';
          v->b += take().text;
        }
        return v;
      }
      Node *v = node(T::VRef);
      v->a = take().text;
      return v;
    }
    if (at_punct("{")) return braced_value();
    S msg("expected a value, found ", m_);
    put_repr(msg, t.text);
    fail(msg);
  }

 private:
  Node *braced_value() {
    std::size_t start = i_;
    expect_punct("{");
    Node *v = node(T::VBraced);
    v->f = try_value_list(start, v->xs);
    v->g = try_arc_list(start, v->ys);
    v->h = try_named_list(start, v->zs);
    if (!v->f && !v->g && !v->h)
      fail_at("brace content is neither a value list, a SEQUENCE value nor an object identifier", tk_[start]);
    i_ = start;
    skip_balanced("{", "}");
    return v;
  }
  bool try_named_list(std::size_t start, V<Node *> &out) {
    i_ = start;
    try {
      expect_punct("{");
      if (accept_punct("}")) return true;
      for (;;) {
        Node *nv = node(T::VNamed);
        nv->a = expect(K::Ident).text;
        nv->p = parse_value();
        out.push_back(nv);
        if (!accept_punct(",")) break;
      }
      expect_punct("}");
      return true;
    } catch (const Syntax &) {
      out.clear();
      return false;
    }
  }
  bool try_value_list(std::size_t start, V<Node *> &out) {
    i_ = start;
    try {
      expect_punct("{");
      if (accept_punct("}")) return true;
      for (;;) {
        out.push_back(parse_value());
        if (!accept_punct(",")) break;
      }
      expect_punct("}");
      return true;
    } catch (const Syntax &) {
      out.clear();
      return false;
    }
  }
  bool try_arc_list(std::size_t start, V<Node *> &out) {
    i_ = start;
    try {
      Node *oid = parse_oid_value();
      out = oid->xs;
      return true;
    } catch (const Syntax &) {
      out.clear();
      return false;
    }
  }

  Node *parse_oid_value() {
    expect_punct("{");
    Node *oid = node(T::VOid);
    while (!at_punct("}")) {
      const Tok &tok = take();
      Node *arc = node(T::Arc);
      if (tok.kind == K::Number) {
        arc->b = tok.text;
        arc->g = true;
      } else if (tok.kind == K::Ident) {
        arc->a = tok.text;
        arc->f = true;
        if (accept_punct("(")) {
          arc->b = expect(K::Number).text;
          arc->g = true;
          expect_punct(")");
        }
      } else {
        S msg("expected an object identifier arc, found ", m_);
        put_repr(msg, tok.text);
        fail_at(msg, tok);
      }
      oid->xs.push_back(arc);
    }
    expect_punct("}");
    return oid;
  }

  // ---- clause 49: constraints
  Node *constraint() {
    Depth d(depth_);
    if (at_punct("(") && (at_word("CONTAINING", 1) || at_word("ENCODED", 1))) return contents_constraint();
    if (at_punct("(") && at_word("CONSTRAINED", 1)) return user_defined_constraint();
    bool is_size = false, is_alphabet = false;
    if (at_word("SIZE")) {
      take();
      is_size = true;
    } else if (at_word("FROM")) {
      take();
      is_alphabet = true;
    } else if (at_word("WITH")) {
      take();
      if (at_word("COMPONENT") || at_word("COMPONENTS")) take();
    }
    if (!at_punct("(")) return nullptr;
    std::size_t start = i_;
    Node *inner = nullptr;
    try {
      inner = element_set_specs();
    } catch (const Syntax &) {
      inner = nullptr;
      i_ = start;
      consume_constraint();
    }
    if (!inner) return nullptr;
    if (is_size || is_alphabet) {
      Node *n = node(is_size ? T::CSize : T::CFrom);
      n->p = inner;
      return n;
    }
    return inner;
  }
  Node *contents_constraint() {
    expect_punct("(");
    Node *n = node(T::CContents);
    if (at_word("CONTAINING")) {
      take();
      n->p = parse_type();
    }
    if (at_word("ENCODED")) {
      take();
      expect_word("BY");
      n->q = parse_value();
    }
    expect_punct(")");
    return n;
  }
  Node *user_defined_constraint() {
    expect_punct("(");
    if (at_word("CONSTRAINED")) expect_word("CONSTRAINED");
    else take();
    if (at_word("BY")) take();
    std::size_t start = i_;
    if (at_punct("{")) skip_balanced("{", "}");
    Node *n = node(T::CUser);
    n->a = raw_span(start, i_);
    expect_punct(")");
    return n;
  }
  void consume_constraint() {
    long depth = 0;
    const Tok &start = cur();
    for (;;) {
      if (cur().kind == K::End) fail_at("unterminated constraint", start);
      if (at_word("CONTAINING") || at_word("ENCODED"))
        fail("a CONTAINING / ENCODED BY constraint changes the contents octets (X.680 36), so it cannot be "
             "discarded like a value-set constraint");
      if (at_punct("(")) {
        ++depth;
      } else if (at_punct(")")) {
        if (--depth == 0) {
          take();
          return;
        }
      }
      take();
    }
  }
  Node *element_set_specs() {
    Depth d(depth_);
    expect_punct("(");
    if (at_word("CONTAINING") || at_word("ENCODED"))
      fail("a CONTAINING / ENCODED BY constraint changes the contents octets (X.680 36), so it cannot be "
           "discarded like a value-set constraint");
    Node *root = unions();
    bool extensible = false;
    Node *additions = nullptr;
    if (accept_punct(",")) {
      expect_punct("...");
      extensible = true;
      if (accept_punct(",")) additions = unions();
    }
    expect_punct(")");
    if (!root) return nullptr;
    if (!extensible) return root;
    Node *e = node(T::CExt);
    e->p = root;
    e->q = additions;
    return e;
  }
  Node *unions() {
    V<Node *> parts(m_);
    parts.push_back(intersections());
    while (at_punct("|") || at_word("UNION")) {
      take();
      parts.push_back(intersections());
    }
    for (Node *p : parts)
      if (!p) return nullptr;
    if (parts.size() == 1) return parts[0];
    Node *u = node(T::CUnion);
    u->xs = std::move(parts);
    return u;
  }
  Node *intersections() {
    V<Node *> parts(m_);
    parts.push_back(constraint_element());
    while (at_punct("^") || at_word("INTERSECTION")) {
      take();
      parts.push_back(constraint_element());
    }
    if (at_word("EXCEPT")) {
      take();
      constraint_element();
      return nullptr;
    }
    for (Node *p : parts)
      if (!p) return nullptr;
    if (parts.size() == 1) return parts[0];
    Node *n = node(T::CInter);
    n->xs = std::move(parts);
    return n;
  }
  Node *constraint_element() {
    if (at_punct("(")) return element_set_specs();
    if (at_word("SIZE") || at_word("FROM")) {
      bool size = at_word("SIZE");
      take();
      Node *inner = element_set_specs();
      if (!inner) return nullptr;
      Node *n = node(size ? T::CSize : T::CFrom);
      n->p = inner;
      return n;
    }
    if (at_word("INCLUDES") && at_kind(K::TypeRef, 1)) take();
    if (at_kind(K::TypeRef) && !at_punct(".", 1) && !at_punct("{", 1)) {
      Node *n = node(T::CTypeRef);
      n->a = take().text;
      return n;
    }
    if (at_word("ALL") || at_word("WITH") || at_word("PATTERN") || at_word("SETTINGS") || at_word("INCLUDES")) {
      skip_element();
      return nullptr;
    }
    bool unrep = false, low_min = false;
    S low = endpoint_value(true, unrep, low_min);
    if (unrep) {
      skip_element();
      return nullptr;
    }
    bool lower_open = accept_punct("<");
    if (!at_punct("..")) {
      if (lower_open || low_min) return nullptr;
      Node *n = node(T::CSingle);
      n->a = std::move(low);
      return n;
    }
    take();
    bool upper_open = accept_punct("<");
    bool high_max = false;
    S high = endpoint_value(false, unrep, high_max);
    if (unrep) return nullptr;
    Node *n = node(T::CRange);
    n->a = low_min ? std::string_view("MIN") : std::string_view(low);  // assigned: the node's arena, no copy between
    n->b = high_max ? std::string_view("MAX") : std::string_view(high);
    n->f = lower_open;
    n->g = upper_open;
    return n;
  }
  // X.680 51.4.4 an endpoint, rendered as `constraints._render` writes it; `unbounded` is MIN or MAX.
  S endpoint_value(bool lower, bool &unrep, bool &unbounded) {
    unrep = unbounded = false;
    if (lower ? at_word("MIN") : at_word("MAX")) {
      take();
      unbounded = true;
      return S(m_);
    }
    const Tok &tok = cur();
    if (tok.kind == K::Number || at_punct("-")) return signed_number();
    if (tok.kind == K::CStr) {
      S out("\"", m_);
      for (char c : take().text) {
        if (c == '"') out += "\"\"";
        else out += c;
      }
      out += '"';
      return out;
    }
    // a string returned by copy would be the global heap's: each is made in the arena
    if (tok.kind == K::Reserved && (tok.text == "TRUE" || tok.text == "FALSE")) return S(take().text, m_);
    if (tok.kind == K::Ident) return S(take().text, m_);  // a DefinedValue endpoint, printed as written
    unrep = true;
    return S(m_);
  }
  void skip_element() {  // to the end of the element, or the `)` or `}` closing the spec around it
    long depth = 0;
    while (cur().kind != K::End) {
      if (at_punct("(") || at_punct("{")) {
        ++depth;
      } else if (at_punct(")") || at_punct("}")) {
        if (depth == 0) return;
        --depth;
      } else if (depth == 0 && (at_punct("|") || at_punct("^") || at_punct(","))) {
        return;
      }
      take();
    }
  }
  void skip_balanced(std::string_view opener, std::string_view closer) {
    long depth = 0;
    while (cur().kind != K::End) {
      if (at_punct(opener)) {
        ++depth;
      } else if (at_punct(closer)) {
        if (--depth == 0) {
          take();
          return;
        }
      }
      take();
    }
    S msg("unterminated ", m_);
    msg += opener;
    fail(msg);
  }

  V<Tok> tk_;
  std::string_view src_;
  Mem *m_;
  V<Node *> nodes_;
  std::size_t i_ = 0;
  int depth_ = 0;
  V<ClassInfo> classes_;
  V<S> class_names_;
  V<S> types_;
  V<S> imported_;
};

// The useful classes (X.681 Annex A, B), read by this parser from their definitions, as the oracle's are.
void Parser::seed_useful_classes() {
  S text("X681 DEFINITIONS ::= BEGIN\nTYPE-IDENTIFIER ::= ", m_);
  text += kTypeIdentifier;
  text += "\nABSTRACT-SYNTAX ::= ";
  text += kAbstractSyntax;
  text += "\nEND\n";
  V<char32_t> cps(m_);
  decode_utf8(reinterpret_cast<const unsigned char *>(text.data()), text.size(), cps);
  Lexer lex(cps, "<X.681 Annex A, Annex B>", m_);
  Parser boot(lex.tokens(), "<X.681 Annex A, Annex B>", m_, true);
  boot.parse_module();
  adopt_classes(boot.class_names_list(), boot.class_infos());
}

// --- the printer (printer.py) and constraints' text (constraints.py) ----------------------------------------------

class Printer {
 public:
  explicit Printer(Mem *m) : m_(m) {}

  S module(const Module &mod) {
    S out(m_);
    out += mod.name;
    if (mod.oid) {
      out += ' ';
      out += oid(mod.oid->xs);
    }
    out += "\nDEFINITIONS ";
    out += mod.tag_default;
    out += " TAGS ";
    if (mod.extensible) out += "EXTENSIBILITY IMPLIED ";
    out += "::= BEGIN\n\n";
    if (mod.has_exports) {
      out += "EXPORTS ";
      join(out, mod.exports, ", ");
      out += ";\n";
    } else if (!mod.imports.empty()) {
      out += "EXPORTS ALL;\n";
    }
    if (!mod.imports.empty()) {
      out += "IMPORTS ";
      bool first = true;
      for (Node *g : mod.imports) {
        if (!first) out += "\n    ";
        first = false;
        join(out, g->ss, ", ");
        out += " FROM ";
        out += g->a;
        if (g->p) {
          out += ' ';
          out += oid(g->p->xs);
        }
        if (g->f) {
          out += ' ';
          out += g->b;
        }
        if (g->g) {
          out += " WITH ";
          out += g->c;
        }
      }
      out += ";\n";
    }
    if (mod.has_exports || !mod.imports.empty()) out += '\n';
    for (Node *a : mod.assignments) {
      if (a->t == T::ParamAssign) {
        S params = parameters(a);
        out += assignment(a->p, &params);
      } else {
        out += assignment(a, nullptr);
      }
      out += "\n\n";
    }
    out += "END\n";
    return out;
  }

 private:
  void join(S &out, const V<S> &items, std::string_view sep) {
    for (std::size_t k = 0; k < items.size(); ++k) {
      if (k) out += sep;
      out += items[k];
    }
  }
  S oid(const V<Node *> &arcs) {
    S out("{ ", m_);
    for (std::size_t k = 0; k < arcs.size(); ++k) {
      if (k) out += ' ';
      Node *arc = arcs[k];
      if (arc->f && arc->g) {
        out += arc->a;
        out += '(';
        out += arc->b;
        out += ')';
      } else if (arc->f) {
        out += arc->a;
      } else {
        out += arc->b;
      }
    }
    out += " }";
    return out;
  }
  S quoted(const S &text) {
    S out("\"", m_);
    for (char c : text) {
      if (c == '"') out += "\"\"";
      else out += c;
    }
    out += '"';
    return out;
  }
  S value(Node *v) {
    switch (v->t) {
      case T::VInt: return S(v->a, m_);
      case T::VStr: return quoted(v->a);
      case T::VBool: return S(v->f ? "TRUE" : "FALSE", m_);
      case T::VNull: return S("NULL", m_);
      case T::VBits: {
        const S &bits = v->a;
        S out("'", m_);
        if (bits.size() % 4 == 0) {
          static const char hex[] = "0123456789ABCDEF";
          for (std::size_t k = 0; k < bits.size(); k += 4) {
            int d = (bits[k] - '0') * 8 + (bits[k + 1] - '0') * 4 + (bits[k + 2] - '0') * 2 + (bits[k + 3] - '0');
            out += hex[d];
          }
          out += "'H";
        } else {
          out += bits;
          out += "'B";
        }
        return out;
      }
      case T::VOid: return oid(v->xs);
      case T::VBraced: {
        if (v->f) {
          if (v->xs.empty()) return S("{}", m_);
          S out("{ ", m_);
          for (std::size_t k = 0; k < v->xs.size(); ++k) {
            if (k) out += ", ";
            out += value(v->xs[k]);
          }
          out += " }";
          return out;
        }
        if (v->g) return oid(v->ys);
        S out("{ ", m_);
        for (std::size_t k = 0; k < v->zs.size(); ++k) {
          if (k) out += ", ";
          out += v->zs[k]->a;
          out += ' ';
          out += value(v->zs[k]->p);
        }
        out += " }";
        return out;
      }
      case T::VRef: return S(v->a, m_);
      case T::VChoice: {
        S out(v->a, m_);
        out += " : ";
        out += value(v->p);
        return out;
      }
      case T::VOpen: {
        S out = type(v->p, 0);
        out += " : ";
        out += value(v->q);
        return out;
      }
      case T::VField: {
        S out(v->a, m_);
        out += v->b;
        return out;
      }
      default: return S(m_);
    }
  }
  // `str(constraint)`, and `_inner` for a part of a set spec.
  S cstr(Node *c) {
    S out(m_);
    switch (c->t) {
      case T::CSingle:
        out += '(';
        out += c->a;
        out += ')';
        return out;
      case T::CRange:
        out += '(';
        out += c->a;
        if (c->f) out += '<';
        out += "..";
        if (c->g) out += '<';
        out += c->b;
        out += ')';
        return out;
      case T::CSize:
      case T::CFrom:
        out += c->t == T::CSize ? "(SIZE " : "(FROM ";
        out += cstr(c->p);
        out += ')';
        return out;
      case T::CUnion:
      case T::CInter:
        out += '(';
        for (std::size_t k = 0; k < c->xs.size(); ++k) {
          if (k) out += c->t == T::CUnion ? " | " : " ^ ";
          Node *part = c->xs[k];  // X.680 46.1: `^` binds tighter than `|`; an extensible spec is whole
          bool keep = part->t == T::CExt || (c->t == T::CInter && part->t == T::CUnion);
          out += keep ? cstr(part) : inner(part);
        }
        out += ')';
        return out;
      case T::CExt:
        out += '(';
        out += c->p->t == T::CExt ? cstr(c->p) : inner(c->p);
        out += ", ...";
        if (c->q) {
          out += ", ";
          out += c->q->t == T::CExt ? cstr(c->q) : inner(c->q);
        }
        out += ')';
        return out;
      case T::CTypeRef:
        out += '(';
        out += c->a;
        out += ')';
        return out;
      case T::CContents: {
        out += '(';
        bool any = false;
        if (c->p) {
          out += "CONTAINING ";
          out += type(c->p, 0);
          any = true;
        }
        if (c->q) {
          if (any) out += ' ';
          out += "ENCODED BY ";
          out += value(c->q);
        }
        out += ')';
        return out;
      }
      case T::CUser:
        out += "(CONSTRAINED BY ";
        out += c->a.empty() ? std::string_view("{ }") : std::string_view(c->a);  // `{}`'s tokens render `{ }`
        out += ')';
        return out;
      default: return out;
    }
  }
  S inner(Node *c) {
    S text = cstr(c);
    if (text.size() >= 2 && text.front() == '(' && text.back() == ')') return S(std::string_view(text).substr(1, text.size() - 2), m_);
    return text;
  }
  S named_numbers(Node *b) {
    S out(" { ", m_);
    bool first = true;
    auto put = [&](Node *nn) {
      if (!first) out += ", ";
      first = false;
      out += nn->a;
      out += '(';
      out += nn->b;
      out += ')';
    };
    for (Node *nn : b->xs) put(nn);
    if (b->f) {
      if (!first) out += ", ";
      first = false;
      out += "...";
      for (Node *nn : b->ys) put(nn);
    }
    out += " }";
    return out;
  }
  S table(Node *t) {
    if (!t) return S(m_);
    S out(" (", m_);
    if (t->f) {
      out += t->c;
    } else {
      out += '{';
      out += t->a;
      out += '}';
    }
    if (!t->ss.empty()) {
      out += '{';
      join(out, t->ss, ", ");
      out += '}';
    }
    out += ')';
    return out;
  }

 public:
  S type(Node *n, int depth) {
    S out(m_);
    switch (n->t) {
      case T::Selection:
        out += n->a;
        out += " < ";
        out += type(n->p, depth);
        return out;
      case T::TypeRef:
        if (n->g) {
          out += n->b;
          out += '.';
        }
        out += n->a;
        return out;
      case T::Builtin:
        out += n->a;
        if (!n->xs.empty() || n->f) out += named_numbers(n);
        return out;
      case T::Tagged:
        out += '[';
        if (!n->a.empty()) {
          out += n->a;
          out += ' ';
        }
        out += n->b;
        out += ']';
        if (!n->c.empty()) {
          out += ' ';
          out += n->c;
        }
        out += ' ';
        out += type(n->p, depth);
        return out;
      case T::Constrained: {
        S rendered(m_);
        for (std::size_t k = 0; k < n->xs.size(); ++k) {
          if (k) rendered += ' ';
          rendered += cstr(n->xs[k]);
        }
        S inner_text = type(n->p, depth);
        if (n->p->t == T::SeqOf || n->p->t == T::SetOf) {
          std::size_t at = inner_text.find(" OF ");
          out += std::string_view(inner_text).substr(0, at);
          out += ' ';
          out += rendered;
          out += " OF ";
          out += std::string_view(inner_text).substr(at + 4);
          return out;
        }
        out += inner_text;
        out += ' ';
        out += rendered;
        return out;
      }
      case T::ParamRef:
        out += n->a;
        out += " { ";
        for (std::size_t k = 0; k < n->xs.size(); ++k) {
          if (k) out += ", ";
          out += actual(n->xs[k]);
        }
        out += " }";
        return out;
      case T::Open:
        if (n->f) {
          out += n->a;
          out += '.';
          out += n->b;
          out += table(n->p);
          return out;
        }
        if (n->g) {
          out += "ANY DEFINED BY ";
          out += n->c;
          return out;
        }
        out += "ANY";
        return out;
      case T::SeqOf:
      case T::SetOf:
        out += n->t == T::SeqOf ? "SEQUENCE OF " : "SET OF ";
        if (n->f) {
          out += n->a;
          out += ' ';
        }
        out += type(n->p, depth);
        return out;
      case T::Seq: out += "SEQUENCE "; out += components(n->xs, depth); return out;
      case T::Set: out += "SET "; out += components(n->xs, depth); return out;
      case T::Choice: out += "CHOICE "; out += components(n->xs, depth); return out;
      default: return out;
    }
  }

 private:
  S actual(Node *a) {
    if (a->t == T::ActName || a->t == T::ActBraced) return S(a->a, m_);
    switch (a->t) {
      case T::VInt: case T::VStr: case T::VBool: case T::VNull: case T::VBits: case T::VOid: case T::VBraced:
      case T::VRef:
        return value(a);
      default: return type(a, 1);
    }
  }
  S component(Node *c, int depth) {
    S out(c->a, m_);
    out += ' ';
    out += type(c->p, depth + 1);
    if (c->f) out += " OPTIONAL";
    else if (c->g) {
      out += " DEFAULT ";
      out += value(c->q);
    }
    return out;
  }
  S pad(int depth) {
    S out(m_);
    for (int k = 0; k < depth; ++k) out += "    ";
    return out;
  }
  S components(const V<Node *> &items, int depth) {
    if (items.empty()) return S("{}", m_);
    S out("{\n", m_);
    S p = pad(depth + 1);
    for (std::size_t k = 0; k < items.size(); ++k) {
      if (k) out += ",\n";
      Node *item = items[k];
      out += p;
      if (item->t == T::Marker) {
        out += "...";
      } else if (item->t == T::CompsOf) {
        out += "COMPONENTS OF ";
        out += type(item->p, depth + 1);
      } else if (item->t == T::Group) {
        out += "[[ ";
        for (std::size_t j = 0; j < item->xs.size(); ++j) {
          if (j) out += ", ";
          out += component(item->xs[j], depth + 1);
        }
        out += " ]]";
      } else {
        out += component(item, depth);
      }
    }
    out += '\n';
    out += pad(depth);
    out += '}';
    return out;
  }
  S parameters(Node *pa) {
    S out("{ ", m_);
    for (std::size_t k = 0; k < pa->ss.size(); ++k) {
      if (k) out += ", ";
      Node *g = k < pa->xs.size() ? pa->xs[k] : nullptr;
      if (g) {
        out += type(g, 1);
        out += " : ";
      }
      out += pa->ss[k];
    }
    out += " }";
    return out;
  }
  S class_fields(Node *ca) {
    if (ca->xs.empty()) return S("{}", m_);
    S out("{ ", m_);
    for (std::size_t k = 0; k < ca->xs.size(); ++k) {
      if (k) out += ", ";
      Node *f = ca->xs[k];
      out += f->a;
      if (f->f) {
        out += ' ';
        out += f->b;
      } else if (f->p) {
        out += ' ';
        out += type(f->p, 1);
      } else if (!f->c.empty()) {
        out += ' ';
        out += f->c;
      }
      if (f->g) out += " UNIQUE";
      if (f->h) out += " OPTIONAL";
    }
    out += " }";
    return out;
  }
  S assignment(Node *a, const S *params) {
    S out(a->a, m_);
    if (params) {
      out += ' ';
      out += *params;
    }
    switch (a->t) {
      case T::TypeAssign:
        out += " ::= ";
        out += type(a->p, 0);
        return out;
      case T::ValueAssign:
        out += ' ';
        out += type(a->p, 0);
        out += " ::= ";
        out += value(a->q);
        return out;
      case T::ClassAssign:
        if (a->f) {
          out += " ::= ";
          out += a->b;
          return out;
        }
        out += " ::= CLASS ";
        out += class_fields(a);
        if (!a->ss.empty()) {
          out += " WITH SYNTAX { ";
          join(out, a->ss, " ");
          out += " }";
        }
        return out;
      case T::ObjAssign:
        out += ' ';
        out += a->b;
        out += " ::= ";
        out += a->c;
        return out;
      default: return out;
    }
  }
  Mem *m_;
};

}  // namespace

extern "C" bcir_af_status bcir_asn1_print_module(const char *text, size_t len, const char *source,
                                                 const bcir_host_allocator *allocator, char *out, size_t cap,
                                                 size_t *out_len) {
  if ((!text && len) || !out_len || (!out && cap)) return BCIR_AF_ERR_ARG;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_AF_ERR_ARG;
  if (len > BCIR_AF_MAX_BYTES) return BCIR_AF_ERR_SIZE;
  std::string_view src = source ? std::string_view(source) : std::string_view("<asn1>");
  try {
    host_resource up(allocator);
    phase_arena arena(&up);
    V<char32_t> cps(&arena);
    if (!decode_utf8(reinterpret_cast<const unsigned char *>(text), len, cps)) return BCIR_AF_ERR_TEXT;
    S result(&arena);
    bcir_af_status status = BCIR_AF_OK;
    try {
      Lexer lex(cps, src, &arena);
      Parser parser(lex.tokens(), src, &arena, false);
      Module mod = parser.parse_module();
      if (parser.cur().kind != K::End) {
        S msg("unexpected ", &arena);
        put_repr(msg, parser.cur().text);
        msg += " after END";
        parser.fail(msg);
      }
      result = Printer(&arena).module(mod);
    } catch (const Syntax &refused) {
      result = refused.message;
      status = BCIR_AF_ERR_SYNTAX;
    }
    *out_len = result.size();
    if (result.size() >= cap) return result.size() == cap && cap ? (std::memcpy(out, result.data(), cap), status)
                                                                  : BCIR_AF_ERR_CAPACITY;
    std::memcpy(out, result.data(), result.size());
    out[result.size()] = '\0';
    return status;
  } catch (const TooDeep &) {
    return BCIR_AF_ERR_DEPTH;
  } catch (const std::bad_alloc &) {
    return BCIR_AF_ERR_NOMEM;
  } catch (...) {
    return BCIR_AF_ERR_NOMEM;
  }
}
