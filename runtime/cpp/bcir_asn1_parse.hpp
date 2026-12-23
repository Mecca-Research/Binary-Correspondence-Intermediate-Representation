//===- bcir_asn1_parse.hpp - the ASN.1 front end's lexer and parser (PORT-9) -----------------------------------===//
//
// The oracle's `bcir/frontends/asn1/lexer.py` and `parser.py`, shared by the printer (`bcir_asn1_front.cpp`, slice 1)
// and the lowering (`bcir_asn1_lower.cpp`, slice 2). Each function below is the oracle function of the same name, in
// the same order of decisions: the parser backtracks where the oracle catches `Asn1SyntaxError`, because which reading
// of the text succeeds decides the tree (a braced value's readings, a table constraint against a subtype one, an
// object that falls back to its raw tokens). A syntax refusal is the exception `Syntax`, caught exactly where the
// oracle catches it; nesting past BCIR_AF_MAX_DEPTH is `TooDeep`, which no backtracking catches, as no `except
// Asn1SyntaxError` catches Python's RecursionError. Internal to the hosted library: no symbol here is the C ABI's.
//
//===----------------------------------------------------------------------===//

#ifndef BCIR_ASN1_PARSE_HPP
#define BCIR_ASN1_PARSE_HPP

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory_resource>
#include <new>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "bcir_asn1_front.h"
#include "bcir_solver.hpp"

namespace bcir::asn1_front {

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
inline bool decode_utf8(const unsigned char *p, std::size_t n, V<char32_t> &out) {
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

inline void put_utf8(S &s, char32_t c) {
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

// `values.character_at`: the character X.680 41.8's Tuple `{column, row}` or Quadruple `{group, plane, row, cell}` names.
inline bool character_at(const long *cells, std::size_t count, char32_t &out) {
  if (count == 2 && cells[0] >= 0 && cells[0] <= 7 && cells[1] >= 0 && cells[1] <= 15) {
    out = static_cast<char32_t>(cells[0] << 4 | cells[1]);
    return true;
  }
  if (count != 4) return false;
  char32_t code = 0;
  for (std::size_t k = 0; k < 4; ++k) {
    if (cells[k] < 0 || cells[k] > 255) return false;
    code = code << 8 | static_cast<char32_t>(cells[k]);
  }
  if (code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) return false;
  out = code;
  return true;
}

// A decimal into an arena's string, with no string of the global heap between (std::to_string's is one).
inline void put_int(S &s, long v) {
  char buf[24];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
  (void)ec;  // 24 octets hold any long
  s.append(buf, end);
}

// A string value as `constraints._render` writes it: quoted, its quotes doubled (X.680 12.14), but a control character
// by its cells (X.680 41.8), since a cstring drops a line end and the white space around it.
inline void put_string_value(S &out, std::string_view utf8) {
  unsigned code = ' ';  // the lone character's when it can be a control one: C0 is one octet, C1 is 0xC2 and itself
  if (utf8.size() == 1) code = static_cast<unsigned char>(utf8[0]);
  else if (utf8.size() == 2 && static_cast<unsigned char>(utf8[0]) == 0xC2) code = static_cast<unsigned char>(utf8[1]);
  if (code < 0x20 || (code >= 0x7F && code < 0xA0)) {
    out += code < 0x80 ? "{" : "{0, 0, 0";
    if (code < 0x80) put_int(out, static_cast<long>(code >> 4));
    out += ", ";
    put_int(out, static_cast<long>(code < 0x80 ? code & 15 : code));
    out += '}';
    return;
  }
  out += '"';
  for (char c : utf8) {
    if (c == '"') out += '"';
    out += c;
  }
  out += '"';
}

inline bool is_ascii_alpha(char32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
inline bool is_digit(char32_t c) { return c >= '0' && c <= '9'; }
inline bool is_ascii_alnum(char32_t c) { return is_ascii_alpha(c) || is_digit(c); }
// X.680 12.1.6: the characters that end a line, and a `--` comment with it (12.6.3), and the white-space characters.
inline bool is_newline(char32_t c) { return c == '\n' || c == '\v' || c == '\f' || c == '\r'; }
inline bool is_space(char32_t c) { return c == ' ' || c == '\t' || c == 0xA0 || is_newline(c); }
// X.680 11.8: HYPHEN-MINUS and NON-BREAKING HYPHEN, one character in every name.
inline bool is_hyphen(char32_t c) { return c == '-' || c == 0x2011; }

// X.680 51.3.1: whether a contained subtype is the null type, before which INCLUDES is written: `(NULL)` is the value.
inline bool names_null(std::string_view type) { return type.substr(0, type.find(' ')) == "NULL"; }

// Python's `ascii` of a str, for the words of a refusal: the quote it chooses, and an escape for each control
// character and each character outside ASCII.
inline void put_repr(S &out, std::string_view utf8) {
  static const char hex[] = "0123456789abcdef";
  bool has_single = utf8.find('\'') != std::string_view::npos;
  bool has_double = utf8.find('"') != std::string_view::npos;
  char q = (has_single && !has_double) ? '"' : '\'';
  out.push_back(q);
  for (std::size_t k = 0; k < utf8.size(); ++k) {
    char ch = utf8[k];
    unsigned char c = static_cast<unsigned char>(ch);
    if (c >= 0x80) {
      int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
      std::uint32_t code = c & (0x3Fu >> more);
      for (; more > 0 && k + 1 < utf8.size(); --more) code = (code << 6) | (static_cast<unsigned char>(utf8[++k]) & 0x3Fu);
      int digits = code < 0x100 ? 2 : code < 0x10000 ? 4 : 8;
      out.push_back('\\');
      out.push_back(digits == 2 ? 'x' : digits == 4 ? 'u' : 'U');
      while (digits--) out.push_back(hex[(code >> (4 * digits)) & 15]);
    } else if (ch == q || ch == '\\') {
      out.push_back('\\');
      out.push_back(ch);
    } else if (ch == '\t') {
      out += "\\t";
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else if (c < 0x20 || c == 0x7F) {
      out += "\\x";
      out.push_back(hex[c >> 4]);
      out.push_back(hex[c & 15]);
    } else {
      out.push_back(ch);
    }
  }
  out.push_back(q);
}

inline S text_of(Mem *m, std::initializer_list<std::string_view> parts) {
  S out(m);
  for (std::string_view p : parts) out += p;
  return out;
}

// UTF-8 to code points; the front end's strings are the lexer's, so the text is valid.
inline char32_t next_cp(std::string_view s, std::size_t &i) {
  unsigned char c = static_cast<unsigned char>(s[i++]);
  if (c < 0x80) return c;
  int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
  char32_t cp = c & (0x3F >> n);
  while (n-- && i < s.size()) cp = (cp << 6) | (static_cast<unsigned char>(s[i++]) & 0x3F);
  return cp;
}

// --- X.680 34, 35: OID-IRI and RELATIVE-OID-IRI (values.py) ----------------------------------------------------------

// `_label_character`: RFC 3987 2.2's `iunreserved`, what a Unicode label is made of.
inline bool label_character(char32_t c) {
  if (c < 0x80) return is_ascii_alnum(c) || c == '-' || c == '.' || c == '_' || c == '~';
  if (c < 0x10000) return (c >= 0xA0 && c <= 0xD7FF) || (c >= 0xF900 && c <= 0xFDCF) || (c >= 0xFDF0 && c <= 0xFFEF);
  if (c < 0xE0000) return (c & 0xFFFF) <= 0xFFFD;
  return c >= 0xE1000 && c <= 0xEFFFD;
}
// `iri_violation`: why the text is not the notation of an OID-IRI (35) or a RELATIVE-OID-IRI (36).
inline S iri_violation(int universal, std::string_view text, Mem *m) {
  bool absolute = universal == 35;
  std::string_view name = absolute ? "an OID-IRI" : "a RELATIVE-OID-IRI";
  S shown(m);
  put_repr(shown, text);
  if ((!text.empty() && text[0] == '/') != absolute)
    return text_of(m, {shown, ": ", name, absolute ? " begins with" : " does not begin with",
                       " a solidus (X.680 34.3, 35.3)"});
  for (std::string_view rest = absolute ? text.substr(1) : text;;) {
    std::size_t slash = rest.find('/');
    std::string_view arc = rest.substr(0, slash);
    if (arc.empty()) return text_of(m, {shown, ": ", name, " has an empty arc (X.680 34.3)"});
    bool digits = std::all_of(arc.begin(), arc.end(), [](char c) { return is_digit(static_cast<unsigned char>(c)); });
    bool label = true;
    for (std::size_t i = 0; i < arc.size();) label = label_character(next_cp(arc, i)) && label;
    S quoted(m);
    put_repr(quoted, arc);
    if (digits && arc.size() > 1 && arc[0] == '0')
      return text_of(m, {shown, ": the arc ", quoted, " has a leading zero (X.680 12.26)"});
    if (!label) return text_of(m, {shown, ": the arc ", quoted, " is not a Unicode label (X.680 12.27)"});
    if (slash == std::string_view::npos) return S(m);
    rest.remove_prefix(slash + 1);
  }
}

// --- the lexer (lexer.py) ------------------------------------------------------------------------------------------

enum class K : std::uint8_t { TypeRef, Ident, Number, RealNumber, BStr, HStr, CStr, Reserved, Punct, FieldRef, End };

inline const char *kind_name(K k) {
  switch (k) {
    case K::TypeRef: return "typereference";
    case K::Ident: return "identifier";
    case K::Number: return "number";
    case K::RealNumber: return "realnumber";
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

inline bool is_reserved(std::string_view w) {
  for (auto r : kReserved)
    if (r == w) return true;
  return false;
}

constexpr std::string_view kPunct[] = {"::=", "...", "[[", "]]", "..", "{", "}", "<", ">", ",", ".", "/",
                                       "(", ")", "[", "]", "-", ":", "=", ";", "@", "|", "!", "^"};

constexpr std::size_t kMaxNumber = 4096;  // `lexer.MAX_NUMBER`: the most characters one number has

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
          if (is_newline(t_[pos_])) break;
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
      if (is_ascii_alnum(ch)) {
        advance(1);
      } else if (is_hyphen(ch) && pos_ + 1 < t_.size() && is_ascii_alnum(t_[pos_ + 1])) {
        advance(2);
      } else {
        break;
      }
    }
    if (pos_ < t_.size() && t_[pos_] == '_')
      fail("a name holds letters, digits and hyphens, and no '_' (X.680 12.2, 12.3)", line_, col_);
    S text(m_);
    for (std::size_t i = start; i < pos_; ++i) text.push_back(is_hyphen(t_[i]) ? '-' : static_cast<char>(t_[i]));
    if (is_reserved(text)) return Tok{K::Reserved, std::move(text), line, col};
    K kind = (text[0] >= 'A' && text[0] <= 'Z') ? K::TypeRef : K::Ident;
    return Tok{kind, std::move(text), line, col};
  }
  // `_REAL_TAIL`: how many characters past the integer part make a realnumber of it -- a decimal point that is no part
  // of `..`, digits after it, and an exponent -- or 0.
  std::size_t real_tail() const {
    auto ch = [&](std::size_t k) { return k < t_.size() ? t_[k] : U'\0'; };
    std::size_t at = pos_;
    if (ch(at) == '.' && ch(at + 1) != '.') {
      ++at;
      while (is_digit(ch(at))) ++at;
    }
    if (ch(at) == 'e' || ch(at) == 'E') {
      std::size_t digits = at + (ch(at + 1) == '-' ? 2 : 1), end = digits;
      while (is_digit(ch(end))) ++end;
      if (end > digits) at = end;
    }
    return at - pos_;
  }
  // `_ZERO_REAL`: X.680 12.9's realnumber whose first digit is 0 is `0.`, or `0.` and a fractional part with a digit
  // that is not zero: zero is `0`, never `0.0` or `0E5`.
  static bool zero_real(std::string_view text) {
    if (text[1] != '.') return false;
    std::string_view fraction = text.substr(2, text.find_first_of("eE") - 2);
    return text.size() == 2 || fraction.find_first_not_of('0') != std::string_view::npos;
  }
  Tok number() {
    long line = line_, col = col_;
    S text(m_);
    while (pos_ < t_.size() && is_digit(t_[pos_])) {
      text.push_back(static_cast<char>(t_[pos_]));
      advance(1);
    }
    std::size_t tail = real_tail();  // X.680 12.9
    for (std::size_t k = 0; k < tail; ++k) text.push_back(static_cast<char>(t_[pos_ + k]));
    advance(tail);
    if (text.size() > kMaxNumber) {
      S msg("a number of ", m_);
      put_int(msg, static_cast<long>(text.size()));
      msg += " characters is longer than the ";
      put_int(msg, static_cast<long>(kMaxNumber));
      msg += " this front end reads";
      fail(msg, line, col);
    }
    if (tail) {
      if (text[0] == '0' && !zero_real(text)) {
        S msg("realnumber ", m_);
        put_repr(msg, text);
        msg += " starts with a zero that no fractional part with a digit above 0 follows (X.680 12.9)";
        fail(msg, line, col);
      }
      return Tok{K::RealNumber, std::move(text), line, col};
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
      // X.680 12.14.1: graphic symbols and spacing characters, so no control character but the white space among them
      if (quote == '"' && (ch < 0x20 ? !is_space(ch) : ch >= 0x7F && ch < 0xA0)) {
        S msg("a cstring holds no control character, ", m_), at(m_);
        put_utf8(at, ch);
        put_repr(msg, at);
        msg += " (X.680 12.14.1)";
        fail(msg, line_, col_);
      }
      body.push_back(ch);
      advance(1);
    }
    if (quote == '"') {
      S text(m_);
      for (std::size_t k = 0; k < body.size();) {  // X.680 12.14: a line end and the white space around it are no part
        std::size_t end = k;
        bool line_end = false;
        for (; end < body.size() && is_space(body[end]); ++end) line_end |= is_newline(body[end]);
        if (!line_end)
          for (std::size_t j = k; j < end; ++j) put_utf8(text, body[j]);
        if (end < body.size()) put_utf8(text, body[end++]);
        k = end;
      }
      return Tok{K::CStr, std::move(text), line, col};
    }
    // A `'...'` literal is bstring or hstring depending on the letter that follows, an upper-case one, as an hstring's
    // digits are: ASN.1 tells the two cases apart (X.680 11.6).
    char32_t suffix = pos_ < t_.size() ? t_[pos_] : 0;
    S stripped(m_);
    for (char32_t c : body)
      if (!is_space(c)) put_utf8(stripped, c);  // X.680 12.10, 12.12: white space only
    if (suffix == 'B') {
      advance(1);
      for (char c : stripped)
        if (c != '0' && c != '1') fail("bstring must contain only 0 and 1 (X.680 12.10)", line, col);
      return Tok{K::BStr, std::move(stripped), line, col};
    }
    if (suffix == 'H') {
      advance(1);
      for (char c : stripped)
        if (!(is_digit(static_cast<unsigned char>(c)) || (c >= 'A' && c <= 'F')))
          fail("hstring must contain only 0 to 9 and A to F (X.680 12.12)", line, col);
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
  // values: what `parse_value` reads (ast.VALUES), then an item of a braced one
  VInt, VReal, VSpecial, VStr, VBool, VNull, VBits, VOid, VBraced, VRef, VChoice, VOpen, VContaining, VField, VNamed,
  // constraints (X.680 49-51, X.682 9 and 11)
  CSingle, CRange, CSize, CFrom, CUnion, CInter, CExt, CExcept, CUnmod, CTypeRef, CContents, CUser, CReal,
  // the rest; the number of a NamedNum, an Arc and a Tagged is `b`, and with `h` the name of the value that gives it
  NamedNum, Arc, ActName, ActBraced, Table, Field,
  TypeAssign, ValueAssign, ClassAssign, ObjAssign, ParamAssign, Import,
  // X.681's objects as the lowering reads them: an object set's assignment, a field setting, the setting of an object,
  // object set or value set field (ObjectsSetting), an object written in place among a set's elements
  ObjSetAssign, Setting, ObjsSetting, Inline,
  // X.681 15: `obj.&field[.&field...]` as an object set element (ObjectFromObject, ObjectSetFromObjects)
  ObjField,
};
inline bool is_value(T kind) { return kind >= T::VInt && kind <= T::VField; }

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
inline int cmp_mag(const S &a, const S &b) {
  if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
  int r = a.compare(b);
  return r < 0 ? -1 : r > 0 ? 1 : 0;
}
inline int cmp(const Dec &x, const Dec &y) {
  if (x.neg != y.neg) return x.neg ? -1 : 1;
  int r = cmp_mag(x.digits, y.digits);
  return x.neg ? -r : r;
}
inline Dec dec_of(std::string_view text, Mem *m) {
  bool neg = !text.empty() && text[0] == '-';
  return Dec{neg, S(neg ? text.substr(1) : text, m)};
}
inline Dec plus_one(const Dec &from) {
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
inline S dec_text(const Dec &d, Mem *m) {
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
inline int restatable(std::string_view w) {
  for (auto r : kRestatable)
    if (r.name == w) return r.number;
  return -1;
}

inline bool in(std::string_view w, std::initializer_list<std::string_view> set) {
  for (auto s : set)
    if (s == w) return true;
  return false;
}

inline bool has_lower(std::string_view w) {
  for (char c : w)
    if (c >= 'a' && c <= 'z') return true;
  return false;
}

constexpr const char *kTypeIdentifier =
    "CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type } WITH SYNTAX { &Type IDENTIFIED BY &id }";
constexpr const char *kAbstractSyntax =
    "CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type, &property BIT STRING { handles-invalid-encodings(0) } DEFAULT {} }"
    " WITH SYNTAX { &Type IDENTIFIED BY &id [HAS PROPERTY &property] }";

// `numbered_items`, half of it: X.680 20.3's and 20.6's values for the enumeration items written without one, whose
// numbers are `items` in the order written, an empty one where none is. In the root they are the integers from 0 up
// that no item of the root names; after the marker (`ascending`) each is the smallest that the root does not have and
// that is above every addition before it.
inline void number_items(const V<S *> &items, const V<S *> &root, bool ascending, Mem *m) {
  V<Dec> taken(m);
  for (const S *number : root)
    if (!number->empty()) taken.push_back(dec_of(*number, m));
  std::sort(taken.begin(), taken.end(), [](const Dec &x, const Dec &y) { return cmp(x, y) < 0; });
  std::size_t at = 0;  // the first taken value at or above `next`, which only grows
  Dec next{false, S("0", m)};
  for (S *number : items) {
    if (number->empty()) {
      for (; at < taken.size() && cmp(taken[at], next) <= 0; ++at)
        if (cmp(taken[at], next) == 0) next = plus_one(next);
      *number = dec_text(next, m);
      next = plus_one(next);
    } else if (ascending) {
      Dec above = plus_one(dec_of(*number, m));
      if (cmp(above, next) > 0) next = std::move(above);
    }
  }
}
// `numbered_items`: a number for every item of an enumeration's root and additions.
inline void numbered_items(const V<S *> &root, const V<S *> &additions, Mem *m) {
  number_items(root, root, false, m);
  number_items(additions, root, true, m);
}

struct Module {
  explicit Module(Mem *m) : name(m), iri(m), tag_default(m), exports(m), imports(m), assignments(m) {}
  S name;
  Node *oid = nullptr;
  S iri;  // the OID-IRI after the object identifier (X.680 13.1), empty where there is none
  S tag_default;
  bool extensible = false, has_exports = false;
  bool has_imports = false;  // `IMPORTS;` lists nothing, which is not the same as no such clause (X.680 13.16 NOTE 2)
  V<S> exports;
  V<Node *> imports;
  V<Node *> assignments;
};

class Parser {
 public:
  Parser(V<Tok> tokens, std::string_view src, Mem *m, bool bootstrap)
      : tk_(std::move(tokens)), src_(src), m_(m), nodes_(m), bootstrap_(bootstrap), classes_(m), class_names_(m),
        class_nodes_(m), types_(m), imported_(m), default_reference_("TAG", m) {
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

  // A module's name, spelled as a type reference is (X.680 12.5), so no reserved word: the useful classes' names are read
  // as references everywhere else.
  const Tok &module_reference() {
    if (cur().text == "TYPE-IDENTIFIER" || cur().text == "ABSTRACT-SYNTAX") expected(kind_name(K::TypeRef));
    return expect(K::TypeRef);
  }

  Module parse_module() {
    Module mod(m_);
    mod.name = module_reference().text;
    definitive_identification(mod);
    expect_word("DEFINITIONS");
    if (at_kind(K::TypeRef) && at_word("INSTRUCTIONS", 1)) {
      default_reference_ = encoding_reference();
      take();
    }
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
    std::size_t from = i_;
    std::pmr::unordered_set<std::string_view> assigned(m_);
    while (!at_word("END") && !at_word("ENCODING-CONTROL")) {
      const Tok &tok = cur();
      if (tok.kind == K::End) fail("module is missing its END (X.680 13.1)");
      Node *a = parse_assignment();
      if (!assigned.insert(a->a).second) {  // which of the two a reference means, nothing says
        S msg(a->a, m_);
        msg += " is assigned twice in this module";
        fail_at(msg, tok);
      }
      Node *body = a->t == T::ParamAssign ? a->p : a;
      if (body->t == T::TypeAssign) types_.push_back(a->a);
      mod.assignments.push_back(a);
    }
    hold_external_references(from, i_, mod);
    encoding_control_sections();
    expect_word("END");
    return mod;
  }

  const Tok &cur() const { return tk_[i_]; }
  [[noreturn]] void fail(std::string_view words) { fail_at(words, cur()); }

  // The useful classes' fields and syntax, as the bootstrap module reads them.
  // The bootstrap parser's classes, adopted with the nodes that define them: the nodes move into this parser, which
  // destroys them (`~Parser`), so a class alias of a useful class and the lowering's `predefined_classes` read them.
  void adopt_classes(Parser &boot) {
    for (std::size_t k = 0; k < boot.class_names_.size(); ++k) {
      class_names_.push_back(boot.class_names_[k]);  // a string element is made with the vector's arena
      classes_.push_back(copy_of(boot.classes_[k]));
      class_nodes_.push_back(boot.class_nodes_[k]);
    }
    nodes_.reserve(nodes_.size() + boot.nodes_.size());
    for (Node *n : boot.nodes_) nodes_.push_back(n);
    boot.nodes_.clear();
  }
  // The ClassAssign node of a class seen so far (the latest of that name), or nullptr.
  const Node *class_node(std::string_view name) const {
    int k = class_index(name);
    return k < 0 ? nullptr : class_nodes_[k];
  }
  // Where a class this parser has not seen is looked up (`Parser.class_lookup`): the lowering re-reads an object of an
  // imported class with the imports in hand (`Lowerer._reparse`).
  using ClassLookup = const ClassInfo *(*)(void *context, std::string_view name);
  void set_class_lookup(ClassLookup lookup, void *context) {
    lookup_ = lookup;
    lookup_context_ = context;
  }
  // The productions the lowering re-reads a braced actual or an object's text in (`Lowerer._reparse`): an object set's
  // body, an object's body (its settings), a value set; `parse_value` is the fourth.
  bool reparse_object_set(const ClassInfo *cls, V<Node *> &elements) { return object_set_body(cls, elements); }
  void reparse_object(const ClassInfo *cls, V<Node *> &settings) { object_body(cls, settings); }
  Node *reparse_value_set() { return value_set(); }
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
  void see_class(const S &name, ClassInfo info, Node *assignment) {
    int k = class_index(name);
    if (k >= 0) {
      classes_[k] = std::move(info);
      class_nodes_[k] = assignment;
    } else {
      class_names_.push_back(name);
      classes_.push_back(std::move(info));
      class_nodes_.push_back(assignment);
    }
  }
  const ClassInfo *lookup_class(std::string_view name) {
    const ClassInfo *found = class_of(name);
    if (!found && lookup_) found = lookup_(lookup_context_, name);
    return found;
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
  // `_definitive_identification`: X.680 13.1's: the module's own object identifier, written in numbers and X.660's names
  // and with no defined value (13.8), and the IRIValue that may follow it.
  void definitive_identification(Module &mod) {
    const Tok &opening = cur();
    if (!at_punct("{")) return;
    mod.oid = module_identifier();
    for (const Node *arc : mod.oid->xs)
      if (arc->h || (!arc->g && arc->a.find('.') != S::npos))
        fail_at("a module's own object identifier holds no defined value (X.680 13.8)", opening);
    if (!at_kind(K::CStr)) return;
    const Tok &label = take();
    S problem = iri_violation(35, label.text, m_);
    if (!problem.empty()) fail_at(problem, label);
    mod.iri = label.text;
  }
  // `_module_identifier`: the object identifier that names a module, its own or the one IMPORTS takes from.
  Node *module_identifier() {
    const Tok &opening = cur();
    Node *oid = parse_oid_value();
    if (oid->xs.empty()) fail_at("an object identifier value has at least one component (X.680 32.3)", opening);
    return oid;
  }

  // ---- encoding references (X.680 13.5, 31.3, 54)
  // `_encoding_reference`: a typereference with no lower-case letter (X.680 12.25).
  S encoding_reference() {
    const Tok &token = expect(K::TypeRef);
    if (has_lower(token.text))
      fail_at(text_of(m_, {token.text, " is no encoding reference, which has no lower-case letter (X.680 12.25)"}), token);
    return S(token.text, m_);
  }
  // `_ignore_instructions`: past the encoding instructions of `reference` to a prefix's `]` or, of a `section`, to the
  // next one or END. Those of a reference X.680 Annex E lists are refused by name; one it does not list says nothing to
  // the encoding rules known here and is passed over (31.3.2 NOTE 2, 54.4 NOTE 1).
  void ignore_instructions(std::string_view reference, const Tok &from, bool section) {
    std::string_view standard = reference == "XER"   ? "X.693"
                                : reference == "PER" ? "X.695"
                                : reference == "JER" ? "X.697"
                                                     : "";
    if (!standard.empty())
      fail_at(text_of(m_, {reference, " encoding instructions (", standard, ") are not supported"}), from);
    while (!(section ? at_word("END") || at_word("ENCODING-CONTROL") : at_punct("]"))) {
      if (at_kind(K::End) || (!section && (at_punct("[") || at_punct("[[") || at_punct("]]"))))
        fail_at(text_of(m_, {"the ", reference, " encoding instruction that begins here has no end"}), from);
      take();
    }
  }
  // `_encoding_control_sections`: X.680 54.1's, after the assignments, one for each encoding reference.
  void encoding_control_sections() {
    V<S> read(m_);
    while (at_word("ENCODING-CONTROL")) {
      const Tok &section = take();
      S reference = encoding_reference();
      bool tag = reference == "TAG";
      if (tag || std::find(read.begin(), read.end(), reference) != read.end())
        fail_at(text_of(m_, {reference, tag ? " has no" : " has one", " encoding control section (X.680 54.2, 54.3)"}),
                section);
      ignore_instructions(reference, section, true);
      read.push_back(std::move(reference));
    }
  }

  void body_header(Module &mod) {
    if (at_word("EXPORTS")) {
      take();
      if (at_word("ALL")) {
        take();
      } else {
        mod.has_exports = true;
        if (!at_punct(";")) mod.exports = symbol_list();
      }
      expect_punct(";");
    }
    if (at_word("IMPORTS")) {
      take();
      mod.has_imports = true;
      while (!at_punct(";")) {
        Node *g = node(T::Import);
        g->ss = symbol_list();
        for (auto &s : g->ss) imported_.push_back(s);
        expect_word("FROM");
        const Tok &from = module_reference();
        g->a = from.text;
        bool itself = g->a == mod.name;
        if (itself || std::any_of(mod.imports.begin(), mod.imports.end(), [&](Node *o) { return o->a == g->a; }))
          fail_at(text_of(m_, {"IMPORTS lists symbols of ", g->a, itself ? " itself" : " twice", " (X.680 13.16 e)"}), from);
        if (at_punct("{")) {
          g->p = module_identifier();
        } else if (cur().kind == K::Ident && !(at_punct(",", 1) || at_word("FROM", 1) || at_punct("{", 1))) {
          g->b = take().text;  // an AssignedIdentifier that is a DefinedValue
          g->f = true;
        }
        if (at_word("WITH") && (peek(1).text == "SUCCESSORS" || peek(1).text == "DESCENDANTS")) {
          take();
          g->c = take().text;
          g->g = true;
          if (!g->p && !g->f)
            fail_at(text_of(m_, {"WITH ", g->c, " selects by the object identifier of ", g->a,
                                 ", and none is given (X.680 13.16 f)"}),
                    from);
        }
        mod.imports.push_back(g);
      }
      expect_punct(";");
    }
  }
  // `parse_symbol_list`: X.680 13.1's SymbolList: one Symbol, or more with a comma between each two.
  V<S> symbol_list() {
    V<S> out(m_);
    do {
      const Tok &tok = cur();
      if (tok.kind != K::TypeRef && tok.kind != K::Ident && !(tok.kind == K::Reserved && restatable(tok.text) >= 0))
        expected("a symbol");
      out.push_back(take().text);
      if (at_punct("{") && at_punct("}", 1)) {  // `{}` marks a parameterized reference (X.683)
        take();
        take();
      }
    } while (accept_punct(","));
    return out;
  }
  // `_hold_external_references`: X.680 14.6, 14.7, 13.16 c: what tokens [from, to), the module's body, write as
  // `Module.name` names another module, and, where the module has an IMPORTS clause, a symbol that clause lists from it.
  void hold_external_references(std::size_t from, std::size_t to, const Module &mod) {
    for (std::size_t k = from; k + 2 < to; ++k) {
      const Tok &module = tk_[k], &dot = tk_[k + 1], &symbol = tk_[k + 2];
      if (module.kind != K::TypeRef || dot.kind != K::Punct || dot.text != "." ||
          !(symbol.kind == K::TypeRef || symbol.kind == K::Ident))
        continue;
      S named = text_of(m_, {module.text, ".", symbol.text});
      if (module.text == mod.name)
        fail_at(text_of(m_, {named, " names this module, and an external reference names another (X.680 14.6)"}), module);
      if (!mod.has_imports) continue;
      bool listed = std::any_of(mod.imports.begin(), mod.imports.end(), [&](const Node *g) {
        return g->a == module.text && std::find(g->ss.begin(), g->ss.end(), symbol.text) != g->ss.end();
      });
      if (!listed)
        fail_at(text_of(m_, {named, " refers to what IMPORTS does not list from ", module.text, " (X.680 13.16 c, 14.7)"}),
                module);
    }
  }

  Node *parse_assignment() {
    const Tok &tok = cur();
    if (tok.kind == K::Reserved && restatable(tok.text) >= 0 && at_punct("::=", 1)) return universal_restatement();
    bool useful = tok.text == "TYPE-IDENTIFIER" || tok.text == "ABSTRACT-SYNTAX";  // reserved (X.680 12.38)
    if ((tok.kind != K::TypeRef && tok.kind != K::Ident) || (useful && !bootstrap_)) {
      S msg("expected an assignment, found ", m_);
      put_repr(msg, tok.text);
      fail(msg);
    }
    S name(take().text, m_);
    V<S> params(m_);
    V<Node *> governors(m_);
    if (!parameter_list(params, governors)) return assignment_body(name);
    Node *pa = node(T::ParamAssign);  // X.683 8.2: an ordinary assignment, a ParameterList after its name
    pa->a = name;
    pa->ss = std::move(params);
    pa->xs = std::move(governors);
    pa->p = assignment_body(name);
    return pa;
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
    if (const Node *seen_node = class_node(target)) {  // the seen class's fields and syntax, as the oracle copies them
      ca->xs.assign(seen_node->xs.begin(), seen_node->xs.end());
      for (const S &w : seen_node->ss) ca->ss.push_back(w);
    }
    ClassInfo info = seen ? copy_of(*seen) : ClassInfo{V<FieldInfo>(m_), V<S>(m_)};
    see_class(name, std::move(info), ca);
    return ca;
  }

  // `_LITERALS`: the lexical items that are values as they stand.
  static bool is_literal(K k) {
    return k == K::Number || k == K::RealNumber || k == K::CStr || k == K::BStr || k == K::HStr;
  }
  // `_starts_no_object`: whether the token at `off` begins a value no information object can be. An object is braced, or a
  // reference, perhaps to another module's or from another object's field (X.681 11.3, 15): not a literal, not
  // `identifier : Value`, and not the `Type : Value` of an open type.
  bool starts_no_object(std::size_t off) const {
    const Tok &t = peek(off);
    if (t.kind == K::Ident) return at_punct(":", off + 1) || at_punct("<", off + 1);
    if (t.kind == K::TypeRef) return !(at_punct(".", off + 1) && at_kind(K::Ident, off + 2));
    return t.kind != K::Punct || t.text == "-" || t.text == "[";
  }
  // `_VALUE_WORDS`: the reserved words that begin a value and no type.
  static bool is_value_word(const S &word) {
    return in(word, {"TRUE", "FALSE", "PLUS-INFINITY", "MINUS-INFINITY", "NOT-A-NUMBER", "CONTAINING"});
  }

  Node *value_set() {  // X.680 16.7 `ValueSet ::= "{" ElementSetSpecs "}"`, as a constraint
    expect_punct("{");
    Node *spec = element_set_specs();
    expect_punct("}");
    return spec;
  }

  // `parse_assignment_body`: what `name`, already consumed with its ParameterList if it has one, is assigned.
  Node *assignment_body(const S &name) {
    bool a_value = name[0] >= 'a' && name[0] <= 'z';
    // X.681 11.1/12.1: `<name> CLASSNAME ::= { ... }`, two references before the `::=`; the second may name its module
    // (`Module.CLASSNAME`), of which only the spelling says what it is
    bool external = at_punct(".", 1) && at_kind(K::TypeRef, 2);
    std::size_t after = external ? 3 : 1;
    if (at_kind(K::TypeRef) && at_punct("::=", after) &&
        (external ? !has_lower(peek(2).text) : names_a_class(cur().text)) && !(a_value && starts_no_object(after + 1)))
      return parse_object_or_set(name);
    if (a_value) {
      Node *va = node(T::ValueAssign);
      va->a = name;
      va->p = parse_type();
      expect_punct("::=");
      va->q = parse_value();
      return va;
    }
    Node *ta = node(T::TypeAssign);
    ta->a = name;
    if (!at_punct("::=")) {  // X.680 15.6 a ValueSetTypeAssignment: a constrained type, and lowered as one
      Node *c = node(T::Constrained);
      c->p = parse_type();
      expect_punct("::=");
      c->xs.push_back(value_set());
      ta->p = c;
      return ta;
    }
    take();
    if (at_word("CLASS")) return parse_class(name);
    if (class_alias_ahead(name)) return class_alias(name);
    ta->p = parse_type();
    return ta;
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
    see_class(name, std::move(info), ca);
    return ca;
  }

  Node *parse_object_or_set(const S &name) {
    S object_class = object_reference();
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
    if (is_set) oa->t = T::ObjSetAssign;
    const ClassInfo *cls = class_of(object_class);
    try {
      if (is_set) oa->f = object_set_body(cls, oa->xs);
      else object_body(cls, oa->xs);
    } catch (const Syntax &) {
      // X.681 11.3's forms this front end cannot read yet: the raw span, which is what is printed.
      i_ = start;
      skip_balanced("{", "}");
      oa->xs.clear();
      oa->f = false;
    }
    oa->c = raw_span(start, i_);
    if (is_set)  // the set's `objects`: every reference among its tokens
      for (std::size_t k = start; k < i_; ++k)
        if (tk_[k].kind == K::TypeRef || tk_[k].kind == K::Ident) oa->ss.push_back(tk_[k].text);
    return oa;
  }

  // X.681 11.5 DefaultSyntax / 11.6 DefinedSyntax: the object's field settings, appended to `settings`.
  void object_body(const ClassInfo *cls, V<Node *> &settings) {
    Depth d(depth_);
    expect_punct("{");
    if (cls && !cls->syntax.empty()) {
      match_syntax(cls, cls->syntax, 0, cls->syntax.size(), settings);
    } else {
      while (!at_punct("}")) {
        S field(expect(K::FieldRef).text, m_);
        Node *value = parse_setting(cls, field);
        settings.push_back(setting(field, value));
        if (!accept_punct(",")) break;
      }
    }
    expect_punct("}");
  }
  Node *setting(const S &field, Node *value) {
    Node *s = node(T::Setting);
    s->a = field;
    s->p = value;
    return s;
  }

  void skip_setting(const S &kind) {
    if (kind == "type") parse_type();
    else if (at_punct("{")) skip_balanced("{", "}");
    else parse_value();
  }

  void match_syntax(const ClassInfo *cls, const V<S> &syntax, std::size_t from, std::size_t to,
                    V<Node *> &settings) {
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
        if (present) match_syntax(cls, syntax, g0, g1, settings);
        k = j;
        continue;
      }
      if (!token.empty() && token[0] == '&') {
        Node *value = parse_setting(cls, token);
        settings.push_back(setting(token, value));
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

  // X.681 11.7: the setting's value -- a type for a type field, a value for a value field, an ObjsSetting for an
  // object, object set or value set field.
  Node *parse_setting(const ClassInfo *cls, const S &field_name) {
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
      std::size_t start = i_;
      if (at_punct("{")) {
        V<Node *> scratch(m_);  // read to its end; the setting keeps its text (X.681 11.7)
        if (kind == "object") object_body(field->has_governor ? lookup_class(field->governor) : nullptr, scratch);
        else if (kind == "object-set")
          object_set_body(field->has_governor ? lookup_class(field->governor) : nullptr, scratch);
        else skip_balanced("{", "}");
      } else {
        take();
      }
      Node *o = node(T::ObjsSetting);
      o->a = kind;
      o->b = raw_span(start, i_);
      return o;
    }
    bool is_type = field ? field->is_type : (field_name.size() > 1 && field_name[1] >= 'A' && field_name[1] <= 'Z');
    if (is_type) return parse_type();
    return parse_value();
  }

  // X.681 12.3: the set's elements, appended to `elements` (ActName, ParamRef, Inline), and whether it is extensible.
  bool object_set_body(const ClassInfo *cls, V<Node *> &elements) {
    Depth d(depth_);
    expect_punct("{");
    bool extensible = false;
    while (!at_punct("}")) {
      if (at_punct("...")) {
        take();
        extensible = true;
      } else if (at_punct("{")) {
        Node *e = node(T::Inline);
        object_body(cls, e->xs);
        elements.push_back(e);
      } else if (at_kind(K::TypeRef) || at_kind(K::Ident)) {
        elements.push_back(set_reference());
      } else {
        fail("an object set element must be an object, a reference or '...' (X.681 12.3)");
      }
      if (!(accept_punct("|") || accept_punct(","))) break;
    }
    expect_punct("}");
    return extensible;
  }
  // `_object_reference`: a DefinedObject or DefinedObjectSet (X.681 11.1, 12.1), or X.680 14.6's external reference
  // `modulereference.reference`, kept as `Module.Name` -- no ASN.1 reference contains a dot, so the spelling is
  // unambiguous and the lowerer resolves it in the named module.
  S object_reference() {
    S name(take().text, m_);
    if (at_punct(".") && (at_kind(K::TypeRef, 1) || at_kind(K::Ident, 1))) {
      take();
      name += '.';
      name += take().text;
    }
    return name;
  }
  // `_set_element_reference`: a defined object or object set (ActName, possibly external), a parameterized one
  // (X.683 9.2, ParamRef), or an object field of an object (X.681 15, ObjField: the fields in `ss`, each with its `&`).
  Node *set_reference() {
    Node *e = node(T::ActName);
    e->a = object_reference();
    if (at_punct("{")) {
      e->xs = actual_parameter_list();
      e->t = T::ParamRef;
      std::size_t dot = e->a.find('.');
      if (dot != S::npos) {  // `Module.Set { ... }`: the module as a type's reference keeps it
        e->b.assign(e->a, 0, dot);
        e->g = true;
        e->a.erase(0, dot + 1);
      }
      return e;
    }
    if (at_punct(".") && peek(1).kind == K::FieldRef) {
      e->t = T::ObjField;
      while (at_punct(".") && peek(1).kind == K::FieldRef) {
        take();
        e->ss.push_back(S(take().text, m_));
      }
    }
    return e;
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
    exception_spec();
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
      table->q = spec;  // ObjectSetSpec: its elements (xs), its extension marker (f) and its text (c)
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
        Node *e = node(T::Inline);
        object_body(cls, e->xs);
        spec->xs.push_back(e);
      } else if (at_kind(K::TypeRef) || at_kind(K::Ident)) {
        spec->xs.push_back(set_reference());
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
    while (at_punct("(") || ((at_word("SIZE") || at_word("FROM")) && at_punct("(", 1))) {
      Node *built = constraint();
      if (!c) {
        c = node(T::Constrained);
        c->p = n;
      }
      c->xs.push_back(built);
    }
    return c ? c : n;
  }

 private:
  Node *untagged_type() {
    if (at_punct("[")) return tagged_type();
    const Tok &tok = cur();
    if (tok.kind == K::Reserved) {
      if (tok.text == "INSTANCE") return instance_of();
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
        named_numbers(n->xs, false);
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
      bool qualified = at_punct(".", 1) && at_kind(K::TypeRef, 2);
      std::size_t past = qualified ? 3 : 1;  // `Module.CLASS`, or `CLASS`
      if (at_punct(".", past) && at_kind(K::FieldRef, past + 1)) {  // CLASS.&field
        Node *n = node(T::Open);
        n->f = true;
        n->a = object_reference();
        take();
        n->b = take().text;
        n->p = table_constraint(n->a);
        return n;
      }
      Node *n = node(T::TypeRef);
      if (qualified) {  // Module.Type
        n->b = take().text;
        n->g = true;
        take();
      }
      n->a = take().text;
      if (at_punct("{")) {  // X.683 9.2
        n->t = T::ParamRef;
        n->xs = actual_parameter_list();
      }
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
      value_table->q = id_table->q;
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
      std::size_t end = external_value() ? 3 : 1;  // a reference, or `Module.value`
      if ((tok.kind == K::TypeRef || tok.kind == K::Ident) && (at_punct(",", end) || at_punct("}", end))) {
        Node *a = node(T::ActName);
        a->a = object_reference();
        actuals.push_back(a);
      } else if (at_punct("{")) {
        std::size_t start = i_;
        skip_balanced("{", "}");
        Node *a = node(T::ActBraced);
        a->a = raw_span(start, i_);
        actuals.push_back(a);
      } else if (starts_an_actual_value()) {
        actuals.push_back(parse_value());
      } else {
        Node *actual = parse_type();
        if (accept_punct(":")) {  // a value of an open type (X.681 14.6)
          Node *v = node(T::VOpen);
          v->p = actual;
          v->q = parse_value();
          actual = v;
        }
        actuals.push_back(actual);
      }
      if (!accept_punct(",")) break;
    }
    expect_punct("}");
    return actuals;
  }
  // `_starts_an_actual_value`: at an ActualParameter that is a Value by its first tokens (X.683 9.5): a literal,
  // `CONTAINING Value`, `identifier : Value`, or a value from an object, `object.&field` (X.681 15.1).
  bool starts_an_actual_value() const {
    const Tok &tok = cur();
    if (is_literal(tok.kind) || at_punct("-")) return true;
    if (tok.kind == K::Reserved) return is_value_word(tok.text);
    if (tok.kind == K::Ident && at_punct(":", 1)) return true;
    bool external = external_value();
    std::size_t end = external ? 3 : 1;
    const Tok &field = peek(end + 1);
    return (tok.kind == K::Ident || external) && at_punct(".", end) && field.kind == K::FieldRef && field.text.size() > 1 &&
           field.text[1] >= 'a' && field.text[1] <= 'z';
  }

  // `parse_tagged_type`: X.680 31.1.5's PrefixedType: a tag, `[ EncodingReference Class ClassNumber ]` with IMPLICIT or
  // EXPLICIT before the type (31.2.1), or the encoding instruction of an encoding reference that is not TAG (31.3.1). One
  // that names no reference has the module's default.
  Node *tagged_type() {
    const Tok &opening = expect_punct("[");
    S reference(default_reference_, m_);
    if (at_kind(K::TypeRef) && at_punct(":", 1)) {
      reference = encoding_reference();
      take();
    }
    if (reference != "TAG") {
      ignore_instructions(reference, opening, false);
      take();
      return parse_type();
    }
    Node *n = node(T::Tagged);
    for (const char *kw : {"UNIVERSAL", "APPLICATION", "PRIVATE"})
      if (at_word(kw)) {
        n->a = take().text;
        break;
      }
    defined_number(n, false);
    expect_punct("]");
    if (at_word("IMPLICIT") || at_word("EXPLICIT")) n->c = take().text;
    n->p = parse_type();
    return n;
  }

  Node *of_type(T kind) {
    Node *c = nullptr;
    while (at_punct("(") || at_word("SIZE")) {
      Node *built = constraint();
      if (!c) c = node(T::Constrained);
      c->xs.push_back(built);
    }
    expect_word("OF");
    Node *n = node(kind);
    if (cur().kind == K::Ident && !at_punct(",", 1) && !at_punct("}", 1) &&
        !at_punct("<", 1)) {  // not `identifier < Type`, a SelectionType (X.680 30.1)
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

  // `parse_component_list`: X.680 25.1's ComponentTypeLists, or a CHOICE's AlternativeTypeLists (29.1): the extension root,
  // a marker, the additions, and a second marker, after which a SEQUENCE or SET goes on with its root. A CHOICE has an
  // alternative before its marker, and nothing after the second.
  void component_list(V<Node *> &items, bool choice) {
    expect_punct("{");
    int markers = 0;
    S version("1", m_);  // of the last bracket: "the specification with no additions is version 1"
    if (!choice && accept_punct("}")) return;
    do {
      const Tok &first = cur();
      if (at_punct("...") && (!items.empty() || !choice)) {
        if (markers == 2) fail("a component list has two extension markers at most (X.680 25.1)");
        take();
        if (!markers) exception_spec();
        ++markers;
        items.push_back(node(T::Marker));
        if (choice && markers == 2) break;
      } else if (at_punct("[[")) {
        if (markers != 1)
          fail("a version bracket holds extension additions, which come after the first extension marker and before the "
               "second (X.680 25.1)");
        Node *group = extension_group(choice);
        hold_version(group->a, version, first);
        if (!group->a.empty()) version = group->a;
        items.push_back(group);
      } else {
        if (markers == 1) hold_version({}, version, first);
        items.push_back(component_type(choice));
      }
    } while (accept_punct(","));
    expect_punct("}");
  }
  // `_hold_version`: X.680 25.16, which 29.6 asks of a CHOICE too: a module numbers all of its extension additions, each in
  // a bracket `[[ 2: ... ]]`, or none; and the numbers of one insertion point ascend from 2. `number` is empty where the
  // addition has none.
  void hold_version(std::string_view number, const S &before, const Tok &from) {
    int numbered = !number.empty();
    if (versioned_ < 0) versioned_ = numbered;
    if (versioned_ != numbered)
      fail_at("a module gives every one of its extension additions a version number, or none of them (X.680 25.16)", from);
    if (numbered && cmp_mag(S(number, m_), before) <= 0)
      fail_at(text_of(m_, {"version number ", number, " is not above ", before, ", the version before it (X.680 25.16)"}),
              from);
  }
  // `parse_extension_group`: X.680 25.1's ExtensionAdditionGroup, `[[ a INTEGER, b BOOLEAN OPTIONAL ]]`, or a CHOICE's
  // ExtensionAdditionAlternativesGroup (29.1): one component or more, after the number of the version that added them
  // (`a`) where the module numbers its versions.
  Node *extension_group(bool choice) {
    expect_punct("[[");
    Node *g = node(T::Group);
    if (at_kind(K::Number) && at_punct(":", 1)) {
      g->a = take().text;
      take();
    }
    do g->xs.push_back(component_type(choice));
    while (accept_punct(","));
    expect_punct("]]");
    return g;
  }
  // `_component_type`: X.680 25.1's ComponentType, or the NamedType that is a CHOICE's alternative (29.1).
  Node *component_type(bool choice) {
    if (!at_word("COMPONENTS")) return component(choice);
    if (choice) fail("COMPONENTS OF has no place in a CHOICE (X.680 29.1)");
    take();
    expect_word("OF");
    Node *c = node(T::CompsOf);
    c->p = parse_type();
    return c;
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

  // `parse_named_numbers`: X.680 19.1, 22.1: `{ name(number), ... }` where the type has one: an INTEGER's has a sign, and a
  // named bit's has none.
  void named_numbers(V<Node *> &out, bool has_sign = true) {
    if (!accept_punct("{")) return;
    do out.push_back(named_number(has_sign, true));
    while (accept_punct(","));
    expect_punct("}");
  }
  // `_named_number`: `identifier ( SignedNumber | DefinedValue )`, or an enumeration's item, which may have no number, an
  // empty `b` (X.680 20.1).
  Node *named_number(bool has_sign, bool required) {
    Node *n = node(T::NamedNum);
    n->a = expect(K::Ident).text;
    if (!required && !at_punct("(")) return n;
    expect_punct("(");
    defined_number(n, has_sign);
    expect_punct(")");
    return n;
  }
  // `_defined_number`: the number of `n`, or the DefinedValue X.680 admits in its place: the INTEGER value a module names,
  // which the lowering looks up (19.4, 20.2, 22.3, 31.2.3, 32.4).
  void defined_number(Node *n, bool has_sign) {
    n->h = at_kind(K::Ident) || external_value();
    n->b = n->h ? object_reference() : has_sign ? signed_number() : S(expect(K::Number).text, m_);
  }

  // `parse_enumerations`: X.680 20.1: one item or more, and after them a marker, which additions may follow. An item
  // written without a number is given its own here, unless a value gives some item one: then the lowering does.
  void enumerations(Node *n) {
    expect_punct("{");
    do {
      if (!n->xs.empty() && !n->f && accept_punct("...")) {
        exception_spec();
        n->f = true;
      } else {
        (n->f ? n->ys : n->xs).push_back(named_number(true, false));
      }
    } while (accept_punct(","));
    expect_punct("}");
    V<S *> root(m_), additions(m_);
    for (const V<Node *> *items : {&n->xs, &n->ys})
      for (Node *item : *items) {
        if (item->h) return;
        (items == &n->xs ? root : additions).push_back(&item->b);
      }
    numbered_items(root, additions, m_);
  }

  S signed_number() {
    const Tok *sign = at_punct("-") ? &take() : nullptr;
    S digits(expect(K::Number).text, m_);
    if (sign && digits == "0") fail_at("-0 is no SignedNumber (X.680 19.2)", *sign);
    S out(m_);
    if (sign) out += '-';
    out += digits;
    return out;
  }

  // ---- clause 17: values
  // `_external_value`: at `Module.value`, a value or an object of another module (X.680 14.6).
  bool external_value() const { return at_kind(K::TypeRef) && at_punct(".", 1) && at_kind(K::Ident, 2); }

 public:
  Node *parse_value() {
    Depth d(depth_);
    const Tok &tok = cur();
    bool external = external_value();
    if (!external &&
        (tok.kind == K::TypeRef || at_punct("[") || (tok.kind == K::Ident && at_punct("<", 1)) ||
         (tok.kind == K::Reserved && !is_value_word(tok.text)))) {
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
    if (cur().kind == K::Number || cur().kind == K::RealNumber || at_punct("-")) {
      // X.680 21.6 `realnumber | "-" realnumber`: a number is kept as the integer until the lowering knows its type;
      // `-0` is only a REAL's
      bool neg = accept_punct("-");
      bool real = at_kind(K::RealNumber) || (neg && at_kind(K::Number) && cur().text == "0");
      Node *v = node(real ? T::VReal : T::VInt);
      if (neg) v->a += '-';
      v->a += real ? take().text : expect(K::Number).text;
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
      if (in(t.text, {"PLUS-INFINITY", "MINUS-INFINITY", "NOT-A-NUMBER"})) {
        Node *v = node(T::VSpecial);
        v->a = take().text;
        return v;
      }
    }
    if (accept_word("CONTAINING")) {  // X.680 22.9, 23.3
      Node *v = node(T::VContaining);
      v->p = parse_value();
      return v;
    }
    if (t.kind == K::Ident || external) {
      if (at_punct(":", 1)) {  // X.680 29.11
        Node *v = node(T::VChoice);
        v->a = take().text;
        take();
        v->p = parse_value();
        return v;
      }
      Node *v = node(T::VRef);
      v->a = object_reference();
      if (at_punct(".") && at_kind(K::FieldRef, 1)) {  // X.681 15
        v->t = T::VField;
        while (at_punct(".") && peek(1).kind == K::FieldRef) {
          take();
          v->b += '.';
          v->b += take().text;
        }
      }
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
      } else if (tok.kind == K::TypeRef && at_punct(".") && at_kind(K::Ident, 1)) {
        take();  // `Module.value`, an OBJECT IDENTIFIER or RELATIVE-OID value (X.680 32.3)
        arc->a = tok.text;
        arc->a += '.';
        arc->a += take().text;
        arc->f = true;
      } else if (tok.kind == K::Ident) {
        arc->a = tok.text;
        arc->f = true;
        if (accept_punct("(")) {
          defined_number(arc, false);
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
    if (at_punct("(") && at_word("WITH", 1) && at_word("COMPONENTS", 2) && at_punct("{", 3)) {
      std::size_t start = i_;
      Node *found = nullptr;
      try {
        found = real_components();
      } catch (const Syntax &) {
        found = nullptr;
      }
      if (found) return found;
      i_ = start;
    }
    if (at_word("SIZE") || at_word("FROM")) return specs_within();
    return constraint_spec();
  }
  // `_real_components`: `( WITH COMPONENTS { mantissa (a..b), base (2), exponent (c..d) } )` as a CReal node (a, b
  // the mantissa's bounds, c and ss[0] the exponent's, MIN / MAX where unstated), or nullptr for every other inner
  // subtype constraint: another component, a presence constraint, a bound that is not an integer literal, or a base
  // other than exactly 2.
  Node *real_components() {
    expect_punct("(");
    take();  // WITH
    take();  // COMPONENTS
    expect_punct("{");
    auto integral = [](std::string_view t) { return !t.empty() && (t[0] == '-' || (t[0] >= '0' && t[0] <= '9')); };
    S lo[3] = {S("MIN", m_), S("MIN", m_), S("MIN", m_)};
    S hi[3] = {S("MAX", m_), S("MAX", m_), S("MAX", m_)};
    bool seen[3] = {false, false, false};
    while (true) {
      if (!at_kind(K::Ident)) fail("expected identifier");  // caught by `constraint`, which consumes it unmodelled
      std::string_view name = take().text;
      int slot = name == "mantissa" ? 0 : name == "base" ? 1 : name == "exponent" ? 2 : -1;
      if (slot < 0 || seen[slot]) return nullptr;
      if (!at_punct("(")) return nullptr;  // a presence constraint alone, or nothing: not a bound
      Node *inner = constraint_spec();
      if (inner && inner->t == T::CSingle && integral(inner->a)) {
        lo[slot] = inner->a;
        hi[slot] = inner->a;
      } else if (inner && inner->t == T::CRange && !inner->f && !inner->g &&
                 (inner->a == "MIN" || integral(inner->a)) && (inner->b == "MAX" || integral(inner->b))) {
        lo[slot] = inner->a;
        hi[slot] = inner->b;
      } else {
        return nullptr;
      }
      seen[slot] = true;
      if (at_word("PRESENT") || at_word("ABSENT") || at_word("OPTIONAL")) return nullptr;
      if (accept_punct(",")) continue;
      break;
    }
    expect_punct("}");
    exception_spec();
    expect_punct(")");
    if (!seen[1] || lo[1] != "2" || hi[1] != "2") return nullptr;
    Node *n = node(T::CReal);
    n->a = lo[0];
    n->b = hi[0];
    n->c = lo[2];
    n->ss.push_back(hi[2]);
    return n;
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
    exception_spec();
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
    exception_spec();
    expect_punct(")");
    return n;
  }
  // `_constraint_spec`: X.680 49.6 `"(" ElementSetSpecs ExceptionSpec ")"`.
  Node *constraint_spec() {
    expect_punct("(");
    Node *spec = element_set_specs();
    exception_spec();
    expect_punct(")");
    return spec;
  }
  // `_element_set_specs`: X.680 50.1 `RootElementSetSpec [ "," "..." [ "," AdditionalElementSetSpec ] ]`.
  Node *element_set_specs() {
    Node *root = element_set_spec();
    if (!accept_punct(",")) return root;
    expect_punct("...");
    Node *e = node(T::CExt);
    e->p = root;
    if (accept_punct(",")) e->q = element_set_spec();
    return e;
  }
  // `_element_set_spec`: X.680 50.1 `ElementSetSpec ::= Unions | ALL Exclusions`: ALL EXCEPT is a whole set, or one in
  // parentheses, and never one side of another operator.
  Node *element_set_spec() {
    Depth d(depth_);
    if (!accept_word("ALL")) return unions();
    expect_word("EXCEPT");
    Node *n = node(T::CExcept);
    n->q = constraint_element();
    return n;
  }
  // `_exception_spec`: X.680 53's `"!" ExceptionIdentification`, which a constraint or an extension marker ends with. It
  // restricts no value and no encoding sees it: read, and not kept.
  void exception_spec() {
    if (!accept_punct("!")) return;
    if (at_kind(K::Number) || at_punct("-")) {
      signed_number();
    } else if (at_kind(K::Ident) && !at_punct("<", 1)) {
      take();
    } else if (at_kind(K::TypeRef) && at_punct(".", 1) && at_kind(K::Ident, 2)) {
      i_ += 3;  // X.680 14.6 `modulereference.valuereference`
    } else {
      parse_type();
      expect_punct(":");
      parse_value();
    }
  }
  // At SIZE or FROM: the constraint it writes. Every element of its specs decides octets, so one this model does not read
  // is refused there (`unread`), never kept (`_specs_within`).
  Node *specs_within() {
    struct Restore {
      ~Restore() { *slot = outer; }
      Within *slot, outer;
    } restore{&within_, within_};
    Node *n = node(at_word("SIZE") ? T::CSize : T::CFrom);
    within_ = n->t == T::CSize ? Within::Size : Within::Alphabet;
    take();
    n->p = constraint_spec();
    return n;
  }
  Node *unions() {  // X.680 50.1 `A | B`
    Node *first = intersections();
    if (!at_punct("|") && !at_word("UNION")) return first;
    Node *u = node(T::CUnion);
    u->xs.push_back(first);
    while (at_punct("|") || at_word("UNION")) {
      take();
      u->xs.push_back(intersections());
    }
    return u;
  }
  Node *intersections() {  // X.680 50.1 `A ^ B`
    Node *first = exclusion();
    if (!at_punct("^") && !at_word("INTERSECTION")) return first;
    Node *n = node(T::CInter);
    n->xs.push_back(first);
    while (at_punct("^") || at_word("INTERSECTION")) {
      take();
      n->xs.push_back(exclusion());
    }
    return n;
  }
  // `_exclusion`: X.680 50.1's `A EXCEPT B`, one element each side, bound more tightly than `^`.
  Node *exclusion() {
    Node *base = constraint_element();
    if (!accept_word("EXCEPT")) return base;
    Node *n = node(T::CExcept);
    n->p = base;
    n->q = constraint_element();
    return n;
  }
  // `_constraint_element`: an element of X.680 51 read, kept as its text (CUnmod), or refused.
  Node *constraint_element() {
    if (accept_punct("(")) {  // `"(" ElementSetSpec ")"`: no marker of its own (X.680 50.6)
      Node *spec = element_set_spec();
      expect_punct(")");
      return spec;
    }
    if (at_word("ALL")) fail("ALL EXCEPT among other elements is written in parentheses (X.680 50.1)");
    if (at_word("CONTAINING") || at_word("ENCODED"))
      fail("a contents constraint is a constraint of its own, and no element of a set of values (X.680 22.19, "
           "X.682 11.1)");
    if (at_word("SIZE") || at_word("FROM")) return specs_within();
    if (at_word("WITH") || at_word("PATTERN") || at_word("SETTINGS")) return unread(i_);
    if (at_word("INCLUDES")) {
      take();  // X.680 51.3 `INCLUDES Type`: the same element as a bare `Type`
      return contained_type();
    }
    const Tok &tok = cur();
    if ((tok.kind == K::TypeRef && !(at_punct(".", 1) && at_kind(K::Ident, 2))) ||
        (tok.kind == K::Reserved && !is_value_word(tok.text) && !in(tok.text, {"NULL", "MIN", "MAX"})) ||
        (tok.kind == K::Ident && at_punct("<", 1) && !at_punct("..", 2)))  // `identifier < Type`, no open end of a range
      return contained_type();
    std::size_t start = i_;
    S low(m_), high(m_);
    if (!endpoint_value(true, low)) return unread(start);
    bool lower_open = accept_punct("<");
    if (!at_punct("..")) {
      if (lower_open || low == "MIN") fail("MIN, MAX or `Value <` is a subtype element only in a range (X.680 51.4)");
      if (at_punct(":")) return unread(start);  // `identifier : Value`
      Node *n = node(T::CSingle);
      n->a = std::move(low);
      return n;
    }
    take();
    bool upper_open = accept_punct("<");
    if (!endpoint_value(false, high)) return unread(start);
    Node *n = node(T::CRange);
    n->a = std::move(low);
    n->b = std::move(high);
    n->f = lower_open;
    n->g = upper_open;
    return n;
  }
  // `_contained_type`: a type by its name, or by its text when it is written in place (X.680 51.3, 51.6).
  Node *contained_type() {
    std::size_t start = i_;
    parse_type();
    Node *n = node(T::CTypeRef);
    n->a = raw_span(start, i_);
    return n;
  }
  // `_unread`: the element that begins at token `start`, kept as its text.
  Node *unread(std::size_t start) {
    i_ = start;
    const Tok &tok = cur();
    skip_element();
    if (i_ == start) {
      S msg("expected a subtype element, found ", m_);
      put_repr(msg, tok.text);
      fail_at(msg, tok);
    }
    if (within_ != Within::None) {
      S msg(within_ == Within::Size ? "SIZE" : "a permitted alphabet", m_);
      msg += " holds an element this compiler does not read (X.680 51)";
      fail_at(msg, tok);
    }
    Node *n = node(T::CUnmod);
    n->a = raw_span(start, i_);
    return n;
  }
  // `_endpoint_value`: X.680 51.4.4's `Value | MIN` or `Value | MAX` as `constraints._render` writes it, into `out`; false
  // for a value the constraint model does not read (`_UNREAD`). No name is `MIN` or `MAX`: both are reserved words.
  bool endpoint_value(bool lower, S &out) {
    if (lower ? at_word("MIN") : at_word("MAX")) {
      out = take().text;
      return true;
    }
    const Tok &tok = cur();
    if (at_word("MIN") || at_word("MAX"))
      fail("MIN is a range's lower endpoint and MAX its upper one (X.680 51.4)");
    if (tok.kind == K::Number || (at_punct("-") && peek(1).kind != K::RealNumber)) {
      out = signed_number();
      return true;
    }
    if (tok.kind == K::CStr) {
      put_string_value(out, take().text);
      return true;
    }
    if (tok.kind == K::Reserved && (tok.text == "TRUE" || tok.text == "FALSE")) {
      out = take().text;
      return true;
    }
    bool external = external_value();
    if ((tok.kind == K::Ident || tok.kind == K::TypeRef) && at_punct(".", external ? 3 : 1))
      fail("a constraint's value is read when it is written or named, not taken from an object (`object.&field`)");
    if (tok.kind == K::Ident || external) {  // a DefinedValue, printed as written
      out = object_reference();
      return true;
    }
    return within_ == Within::Alphabet && at_punct("{") && cells(out);
  }
  // `_cells`: X.680 41.8's Quadruple or Tuple inside FROM, as the character it names; false, with nothing consumed, for
  // braces holding anything else.
  bool cells(S &out) {
    std::size_t start = i_;
    long cell[4] = {0, 0, 0, 0};
    int count = 0;
    take();
    while (at_kind(K::Number) && count < 4) {
      const S &digits = take().text;
      cell[count] = digits.size() > 3 ? 256 : 0;  // past every cell's range
      if (!cell[count])
        for (char c : digits) cell[count] = cell[count] * 10 + (c - '0');
      ++count;
      if (!accept_punct(",")) break;
    }
    char32_t c;
    if (!accept_punct("}") || !character_at(cell, count, c)) {
      i_ = start;
      return false;
    }
    S text(m_);
    put_utf8(text, c);
    put_string_value(out, text);
    return true;
  }
  void skip_element() {  // to the end of the element, or the `)` or `}` closing the spec around it
    long depth = 0;
    while (cur().kind != K::End) {
      if (at_punct("(") || at_punct("{")) {
        ++depth;
      } else if (at_punct(")") || at_punct("}")) {
        if (depth == 0) return;
        --depth;
      } else if (depth == 0 && (at_punct("|") || at_punct("^") || at_punct(",") || at_punct("!") || at_word("UNION") ||
                                at_word("INTERSECTION") || at_word("EXCEPT"))) {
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
  // Which constraint's elements are being read, a SIZE's or a FROM's (`Parser._within`).
  enum class Within : std::uint8_t { None, Size, Alphabet };
  Within within_ = Within::None;
  bool bootstrap_;
  // Whether the module's extension additions so far are all brackets with a version number, or none of them is
  // (X.680 25.16); -1 before the first.
  int versioned_ = -1;
  V<ClassInfo> classes_;
  V<S> class_names_;
  V<Node *> class_nodes_;
  ClassLookup lookup_ = nullptr;
  void *lookup_context_ = nullptr;
  V<S> types_;
  V<S> imported_;
  S default_reference_;  // the encoding reference of a `[...]` that names none (X.680 13.5)
};

// The useful classes (X.681 Annex A, B), read by this parser from their definitions, as the oracle's are.
inline void Parser::seed_useful_classes() {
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
  adopt_classes(boot);
}

}  // namespace bcir::asn1_front

#endif  // BCIR_ASN1_PARSE_HPP
