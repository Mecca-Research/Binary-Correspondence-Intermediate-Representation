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
#include <iterator>
#include <map>
#include <memory_resource>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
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
// `_UnreadRelation`: an at-notation in text that is kept and read apart from the components it names (`Parser::hold_kept`).
struct UnreadRelation : Syntax {};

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

// A decimal into an arena's string, with no string of the global heap between (std::to_string's is one).
inline void put_int(S &s, long v) {
  char buf[24];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
  (void)ec;  // 24 octets hold any long
  s.append(buf, end);
}

// `constraints._string_notation`: a character string as X.680 writes it: a cstring, its quotes doubled (12.14), but a
// control character by its cells (41.8), since a cstring drops a line's end and the spacing around it. The braces are
// spaced as the text of a value in braces is kept.
inline void put_string_value(S &out, std::string_view utf8) {
  const std::size_t start = out.size();
  const bool ia5 = std::none_of(utf8.begin(), utf8.end(), [](char c) { return static_cast<unsigned char>(c) >= 0x80; });
  std::size_t parts = 0;
  bool open = false;  // whether a cstring is being written
  for (std::size_t k = 0; k < utf8.size(); ++k) {
    const unsigned octet = static_cast<unsigned char>(utf8[k]);
    long code = -1;  // a control character's: C0 and DEL are one octet, C1 is 0xC2 and itself
    if (octet < 0x20 || octet == 0x7F)
      code = static_cast<long>(octet);
    else if (octet == 0xC2 && k + 1 < utf8.size() && static_cast<unsigned char>(utf8[k + 1]) < 0xA0)
      code = static_cast<unsigned char>(utf8[++k]);
    if (code < 0) {
      if (!open) out += parts++ ? " , \"" : "\"";
      open = true;
      if (octet == '"') out += '"';
      out += utf8[k];
      continue;
    }
    if (open) out += '"';
    open = false;
    if (parts++) out += " , ";
    out += ia5 ? "{ " : "{ 0 , 0 , 0";
    if (ia5) put_int(out, code >> 4);
    out += " , ";
    put_int(out, ia5 ? code & 15 : code);
    out += " }";
  }
  if (open) out += '"';
  if (!parts) out += "\"\"";
  if (parts > 1) {
    out.insert(start, "{ ");
    out += " }";
  }
}

// The characters of a string from what `put_string_value` writes: a cstring's, and the one that each group of cells is.
inline void read_string_value(std::string_view text, S &out) {
  for (std::size_t k = 0; k < text.size(); ++k) {
    if (text[k] == '"') {
      while (++k < text.size() && (text[k] != '"' || text.substr(k + 1, 1) == "\"")) {
        out += text[k];
        k += text[k] == '"';  // a doubled quote
      }
    } else if (text[k] >= '0' && text[k] <= '9') {
      const std::string_view cells = text.substr(k, text.substr(k).find('}'));
      const bool two = std::count(cells.begin(), cells.end(), ',') == 1;
      char32_t code = 0, cell = 0;
      for (char c : cells) {
        if (c >= '0' && c <= '9') cell = cell * 10 + static_cast<char32_t>(c - '0');
        if (c == ',') code = (code + cell) * (two ? 16 : 256), cell = 0;
      }
      put_utf8(out, code + cell);
      k += cells.size();
    }
  }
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
// The first `width` characters of `ascii(text)`, each of them an octet, as `f"{text!a:.{width}}"` has them.
inline S repr_cut(std::string_view text, std::size_t width, Mem *m) {
  S whole(m);
  put_repr(whole, text);
  if (whole.size() > width) whole.resize(width);
  return whole;
}

// --- X.680 34, 35: OID-IRI and RELATIVE-OID-IRI (values.py) ----------------------------------------------------------

// `_label_character`: RFC 3987 2.2's `iunreserved`, what a Unicode label is made of.
inline bool label_character(char32_t c) {
  if (c < 0x80) return is_ascii_alnum(c) || c == '-' || c == '.' || c == '_' || c == '~';
  if (c < 0x10000) return (c >= 0xA0 && c <= 0xD7FF) || (c >= 0xF900 && c <= 0xFDCF) || (c >= 0xFDF0 && c <= 0xFFEF);
  if (c < 0xE0000) return (c & 0xFFFF) <= 0xFFFD;
  return c >= 0xE1000 && c <= 0xEFFFD;
}
// `iri_violation`: why the text is not the notation of an OID-IRI (35) or a RELATIVE-OID-IRI (36): arcs apart by solidi,
// each a number with no leading zero (X.680 12.26) or a Unicode label (12.27, X.660 7.5); the first two of an OID-IRI, which
// begins at the root, are of those that X.660 7.6 has there.
inline S iri_violation(int universal, std::string_view text, Mem *m) {
  bool absolute = universal == 35;
  std::string_view name = absolute ? "an OID-IRI" : "a RELATIVE-OID-IRI";
  S shown = repr_cut(text, 80, m);
  if ((!text.empty() && text[0] == '/') != absolute)
    return text_of(m, {shown, ": ", name, absolute ? " begins with" : " does not begin with",
                       " a solidus (X.680 34.3, 35.3)"});
  auto all_digits = [](std::string_view arc) {
    return !arc.empty() && std::all_of(arc.begin(), arc.end(), [](char c) { return is_digit(static_cast<unsigned char>(c)); });
  };
  std::string_view from_root[2];
  std::size_t at = 0;
  for (std::string_view rest = absolute ? text.substr(1) : text;; ++at) {
    std::size_t slash = rest.find('/');
    std::string_view arc = rest.substr(0, slash);
    if (arc.empty()) return text_of(m, {shown, ": ", name, " has an empty arc (X.680 34.3)"});
    bool digits = all_digits(arc), label = true;
    int hyphens = 0;  // among its third and fourth characters
    for (std::size_t i = 0, k = 0; i < arc.size(); ++k) {
      char32_t c = next_cp(arc, i);
      label = label_character(c) && label;
      if (c == '-' && (k == 2 || k == 3)) ++hyphens;
    }
    S quoted = repr_cut(arc, 80, m);
    if (digits && arc.size() > 1 && arc[0] == '0')
      return text_of(m, {shown, ": the arc ", quoted, " has a leading zero (X.680 12.26)"});
    if (!label) return text_of(m, {shown, ": the arc ", quoted, " is not a Unicode label (X.680 12.27)"});
    if (arc.front() == '-' || arc.back() == '-' || hyphens == 2)
      return text_of(m, {shown, ": the arc ", quoted, " is not a Unicode label: a hyphen begins it or ends it, or two "
                         "are its third and fourth characters (X.660 7.5.4)"});
    if (at < 2) from_root[at] = arc;
    if (slash == std::string_view::npos) break;
    rest.remove_prefix(slash + 1);
  }
  std::string_view first = from_root[0], second = from_root[1];
  if (!absolute) return S(m);
  if (all_digits(first) && first != "0" && first != "1" && first != "2")
    return text_of(m, {shown, ": the arc of the root is 0, 1 or 2, or a label (X.660 7.6)"});
  if ((first == "0" || first == "ITU-T" || first == "1" || first == "ISO") && all_digits(second) &&
      (second.size() > 2 || (second.size() == 2 && second[0] > '3'))) {
    S quoted = repr_cut(first, 80, m);
    return text_of(m, {shown, ": under arc ", quoted, " a number is 0..39 (X.660 7.6)"});
  }
  return S(m);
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
constexpr std::size_t kMaxName = 1024;    // `lexer.MAX_NAME`: the most characters one name has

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
  [[noreturn]] void longer(std::string_view what, std::size_t size, std::size_t most, long line, long col) {
    S msg("a ", m_);
    msg += what;
    msg += " of ";
    put_int(msg, static_cast<long>(size));
    msg += " characters is longer than the ";
    put_int(msg, static_cast<long>(most));
    msg += " this front end reads";
    fail(msg, line, col);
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
    if (text.size() > kMaxName) longer("name", text.size(), kMaxName, line, col);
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
    if (text.size() > kMaxNumber) longer("number", text.size(), kMaxNumber, line, col);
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
  // types; a Prefixed (X.680 31.3) is the type `p` under the encoding prefix with the instruction `q`
  TypeRef, Builtin, Tagged, Prefixed, Constrained, ParamRef, Open, SeqOf, SetOf, Seq, Set, Choice, Selection,
  // component-list items
  Comp, Marker, Group, CompsOf,
  // values: what `parse_value` reads (ast.VALUES), then an item of a braced one
  VInt, VReal, VSpecial, VStr, VBool, VNull, VBits, VOid, VBraced, VRef, VChoice, VOpen, VContaining, VField, VNamed,
  // constraints (X.680 49-51, X.682 9 and 11); a CUnmod is its text `a`, with `f` where it is an inner type constraint
  // that holds a general constraint and `g` where one of those is a contents or a table constraint;
  // that holds a general constraint (51.8.3)
  CSingle, CRange, CSize, CFrom, CUnion, CInter, CExt, CExcept, CUnmod, CTypeRef, CContents, CUser,
  // an inner type constraint read: the components `xs` it names (`f`: it begins with `...`), and one of them, its name
  // `a`, the text of its constraint in `ss` where it has one, and its presence word `b` (`parse_component_constraints`);
  // a CComp without a name is what constrains every element of a list (`parse_item_constraint`)
  CComps, CComp,
  // a JER encoding instruction (X.697 9.1): its keyword `a`, with `f` where it is negated, and its changes `xs`, each of an
  // identifier `a` or `ALL`, none in a NAME, to the keyword `b` or, where that is empty, the value `p`; and an item of an
  // encoding control section (11.1): the instruction `q` for the targets `ss`, each as it is written
  Instr, Change, Targeted,
  // the rest; the number of a NamedNum, an Arc and a Tagged is `b`, and with `h` the name of the value that gives it, or
  // where that is an instance of a parameterized one its ParamRef `q`; an Import has its symbols in `ss`, those written
  // `Name {}` in `xs` (each an ActName) and a DefinedValue after the module's name in `b`, or a ParamRef `q`; a
  // ParamAssign has in `ys` the text of each exception specification in it (X.680 53, each an ActBraced); a TypeAssign
  // with `f` is written as a value set (X.680 16.6), and its type is that under one constraint
  NamedNum, Arc, ActName, ActBraced, Table, Field,
  TypeAssign, ValueAssign, ClassAssign, ObjAssign, ParamAssign, Import,
  // X.681: an object set's assignment; `ref.&field[.&field...]` where a type, an object or a set's element stands (15.1:
  // the reference `a`, or the ParamRef `p`, and the fields `ss`, as in the VField of a value); an ObjectSet (12.3: the
  // root `p` and the additions `q`, each nullptr where there is none, `f` with its marker) and elements joined by `a`,
  // one of `|`, `^` and `EXCEPT`; an InstanceOf (Annex C: the class `a`, the table `p`); and a field's setting in an
  // object, `a` and `p`. An object is an ActName, an ActBraced (its text), an ObjField or a ParamRef.
  ObjSetAssign, ObjField, SetSpec, SetOp, InstOf, Setting,
};
inline bool is_value(T kind) { return kind >= T::VInt && kind <= T::VField; }  // a ParamRef may be one (X.683 9.2)

struct Node {
  Node(T kind, Mem *m) : t(kind), a(m), b(m), c(m), xs(m), ys(m), zs(m), ss(m) {}
  T t;
  S a, b, c;
  V<Node *> xs, ys, zs;
  V<S> ss;
  Node *p = nullptr, *q = nullptr;
  bool f = false, g = false, h = false;
};

// The kind of a class's field (T::Field: its name `a`, the class `b` that governs it, with `f`, the type field `c` that
// gives its type, its own type `p`): "type", "value", "value-set", "object" or "object-set" (X.681 9.4).
inline std::string_view field_kind(const Node *field) {
  const bool a_set = field->a[1] >= 'A' && field->a[1] <= 'Z';
  if (field->f) return a_set ? "object-set" : "object";
  if (field->p || !field->c.empty()) return a_set ? "value-set" : "value";
  return "type";
}

// What reading an object of a class needs of the class: its fields' names and kinds, and its syntax.
struct FieldInfo {
  S name, kind;
};
using Places = std::pmr::vector<std::size_t>;
constexpr std::size_t kNowhere = static_cast<std::size_t>(-1);
inline bool is_field(const S &item) { return !item.empty() && item[0] == '&'; }
struct ClassInfo {
  explicit ClassInfo(Mem *m) : fields(m), syntax(m), places(m), goes_with(m) {}
  // Work out what the look-ups need, once the fields and the syntax are all there.
  void index() {
    for (std::size_t k = 0; k < fields.size(); ++k) places.emplace(fields[k].name, k);
    goes_with.assign(syntax.size(), kNowhere);
    Places open(goes_with.get_allocator());
    for (std::size_t k = 0; k < syntax.size(); ++k) {
      if (syntax[k] == "[") {
        open.push_back(k);
      } else if (syntax[k] == "]") {
        goes_with[k] = open.back();
        goes_with[open.back()] = k;
        open.pop_back();
      } else if (is_field(syntax[k])) {
        const auto named = places.find(syntax[k]);
        if (named != places.end()) goes_with[k] = named->second;
      }
    }
  }
  const FieldInfo *field(std::string_view name) const {
    const auto named = places.find(name);
    return named == places.end() ? nullptr : &fields[named->second];
  }
  V<FieldInfo> fields;
  V<S> syntax;
  std::pmr::unordered_map<std::string_view, std::size_t> places;  // of each field, among the fields
  // Of each item of the syntax: for the name of a field, its place among the fields; for a bracket, that of the one it goes
  // with among the items; for a name of no field, and any other item, none.
  Places goes_with;
};

// --- the syntax a class gives its objects (defined_syntax.py) --------------------------------------------------------
//
// X.681 clause 10's `WITH SYNTAX { ... }` as its items in order: a word, a comma, a field name, `[` and `]`. Items are
// named by their place in the list, and an optional group by the places its brackets are at.

// `NO_LITERAL`, X.681 10.6: the words a syntax cannot have, since each begins a setting, or ends the module.
inline bool no_literal(std::string_view word) {
  for (std::string_view w :
       {"ABSTRACT-SYNTAX", "BIT", "BOOLEAN", "CHARACTER", "CHOICE", "CONTAINING", "DATE", "DATE-TIME", "DURATION",
        "EMBEDDED", "END", "ENUMERATED", "EXTERNAL", "FALSE", "INSTANCE", "INTEGER", "MINUS-INFINITY", "NOT-A-NUMBER",
        "NULL", "OBJECT", "OCTET", "OID-IRI", "PLUS-INFINITY", "REAL", "RELATIVE-OID", "RELATIVE-OID-IRI", "SEQUENCE",
        "SET", "TIME", "TIME-OF-DAY", "TRUE", "TYPE-IDENTIFIER"})
    if (w == word) return true;
  return false;
}
// `first`: what the items from `k` up to `to` can begin with, a group's items among them while everything before is a
// group.
inline void first_of(const ClassInfo &cls, std::size_t k, std::size_t to, Places &out) {
  for (; k < to; k = cls.goes_with[k] + 1) {
    if (cls.syntax[k] != "[") {
      out.push_back(k);
      return;
    }
    first_of(cls, k + 1, cls.goes_with[k], out);
  }
}
// `After`: the place after an optional group, the item `past`, in a list whose items end at `to`; and after what holds that
// list, the place `around`: nullptr for the braces of the whole syntax.
struct After {
  std::size_t past, to;
  const After *around;
};
// `After.can_be`: whether `word` can come next where the group at the place is absent, or has ended: what the items after
// it can begin with, and where all of those can be absent, what comes after them.
inline bool can_be(const ClassInfo &cls, const After *place, std::string_view word, Mem *m) {
  for (; place; place = place->around)
    for (std::size_t k = place->past; k < place->to; k = cls.goes_with[k] + 1) {
      if (cls.syntax[k] != "[") return cls.syntax[k] == word;
      Places begin(m);
      first_of(cls, k + 1, cls.goes_with[k], begin);
      for (std::size_t j : begin)
        if (cls.syntax[j] == word) return true;
    }
  return false;
}
constexpr std::string_view kFieldKinds[] = {"type", "value", "value-set", "object", "object-set"};
// `_EITHER`: whether one setting could be that of a field of either kind. A type is never written as an object or a set
// is; but `NULL` is a type and a value, and braces hold a value, an object and a set alike.
inline bool either(std::string_view one, std::string_view other) {
  const bool a_type = one == "type" || other == "type";
  return !a_type || ((one == "type" || one == "value") && (other == "type" || other == "value"));
}
// `_Next`: what can come next at a place of a syntax: the words, and the first field of each kind, those of the list that
// the place is in before what can come after that list, `around`.
class Next {
 public:
  Next(const ClassInfo &cls, const Next *around, Mem *m) : cls_(cls), around_(around), words_(m) {}
  // Have the items at `places` able to come too, before all that could.
  void before(const Places &places) {
    for (std::size_t k = places.size(); k-- > 0;) before(places[k]);
  }
  void before(std::size_t place) {
    const S &item = cls_.syntax[place];
    if (!is_field(item)) {
      words_.insert(item);
      return;
    }
    const FieldInfo *field = cls_.field(item);
    for (std::size_t kind = 0; kind < std::size(kFieldKinds); ++kind)
      if (kFieldKinds[kind] == field->kind) fields_[kind] = place;
  }
  bool has(std::string_view word) const { return words_.count(word) || (around_ && around_->has(word)); }
  // The place of the first field for whose setting one of the kind could be taken, or of any where it is empty.
  std::size_t field(std::string_view kind) const {
    std::size_t found = kNowhere;
    for (std::size_t k = 0; k < std::size(kFieldKinds); ++k)
      if (kind.empty() || either(kind, kFieldKinds[k])) found = std::min(found, fields_[k]);
    return found != kNowhere || !around_ ? found : around_->field(kind);
  }

 private:
  const ClassInfo &cls_;
  const Next *around_;
  std::pmr::unordered_set<std::string_view> words_;
  std::size_t fields_[std::size(kFieldKinds)] = {kNowhere, kNowhere, kNowhere, kNowhere, kNowhere};
};
// `_ambiguous`: why the optional group of the items from `from` up to `to`, which can begin with those at `begin`, is none,
// where `follow` can come after it. Empty where it is one.
inline S ambiguous(const ClassInfo &cls, std::size_t from, std::size_t to, const Places &begin, const Next &follow, Mem *m) {
  const V<S> &syntax = cls.syntax;
  std::size_t words = from;
  while (words < to && !is_field(syntax[words]) && syntax[words] != "[") ++words;
  if (words == to) {
    S said("an optional group of its WITH SYNTAX, [", m);
    for (std::size_t k = from; k < to; ++k) {
      if (k > from) said += ' ';
      said += syntax[k];
    }
    said += "], has no field (X.681 10.12 a)";
    return said;
  }
  const S *word = nullptr, *again = nullptr;
  for (std::size_t k : begin) {
    if (!is_field(syntax[k])) {
      if (!word) word = &syntax[k];
      if (!again && follow.has(syntax[k])) again = &syntax[k];
      continue;
    }
    const std::size_t other = follow.field(cls.field(syntax[k])->kind);
    if (other != kNowhere)
      return text_of(m, {"in its WITH SYNTAX a setting could be that of ", syntax[k], " or of ", syntax[other],
                         " (X.681 10.12 b)"});
  }
  const std::size_t setting = word ? follow.field("") : kNowhere;
  if (setting != kNowhere) {
    S said("in its WITH SYNTAX the group that begins with ", m);
    put_repr(said, *word);
    return text_of(m, {said, " is followed by ", syntax[setting], ", not by a word (X.681 10.12 c)"});
  }
  S said(m);
  if (again) {
    said += "in its WITH SYNTAX ";
    put_repr(said, *again);
    said += " begins an optional group and what follows it (X.681 10.12 c)";
  }
  return said;
}
// `_ambiguity`: X.681 10.12 a) to c) for the groups among the items from `from` up to `to`, after which what is `around`
// them can come: why the first group that breaks one does, or an empty text. They are gone through from the last to the
// first, for what can come after each is known then.
inline S ambiguity(const ClassInfo &cls, std::size_t from, std::size_t to, const Next *around, Mem *m) {
  S found(m);
  std::optional<Next> follow;
  follow.emplace(cls, around, m);
  for (std::size_t k = to; k > from; --k) {
    const std::size_t last = k - 1;
    if (cls.syntax[last] != "]") {
      follow.emplace(cls, nullptr, m);
      follow->before(last);
      continue;
    }
    k = cls.goes_with[last] + 1;  // the `[`, before which the next one ends
    Places begin(m);
    first_of(cls, k, last, begin);
    S problem = ambiguous(cls, k, last, begin, *follow, m);
    if (problem.empty()) problem = ambiguity(cls, k, last, &*follow, m);
    if (!problem.empty()) found = std::move(problem);
    follow->before(begin);
  }
  return found;
}
// `violation`: why the class's syntax breaks the rules of X.681 10, or an empty text.
inline S syntax_violation(const ClassInfo &cls, Mem *m) {
  const V<S> &syntax = cls.syntax;
  Places named(m);    // the items that name a field, those of a group after what is around it
  Places pending(m);  // the ends of the lists still to be read, a pair each: its first item and past its last
  pending.push_back(0);
  pending.push_back(syntax.size());
  while (!pending.empty()) {
    const std::size_t to = pending.back();
    pending.pop_back();
    std::size_t k = pending.back();
    pending.pop_back();
    while (k < to) {
      if (syntax[k] == "[") {
        pending.push_back(k + 1);
        pending.push_back(cls.goes_with[k]);
        k = cls.goes_with[k];
      } else if (is_field(syntax[k])) {
        named.push_back(k);
      }
      ++k;
    }
  }
  Places times(cls.fields.size(), 0, m);  // of each field, how often
  for (std::size_t k : named)
    if (cls.goes_with[k] != kNowhere) ++times[cls.goes_with[k]];
  for (std::size_t k : named) {
    if (cls.goes_with[k] == kNowhere)
      return text_of(m, {"its WITH SYNTAX names ", syntax[k], ", which is no field of the class (X.681 10.9)"});
    if (times[cls.goes_with[k]] > 1) return text_of(m, {"its WITH SYNTAX has ", syntax[k], " twice (X.681 10.9)"});
  }
  for (std::size_t k = 0; k < times.size(); ++k)
    if (!times[k]) return text_of(m, {"its WITH SYNTAX leaves out ", cls.fields[k].name, " (X.681 10.9)"});
  return ambiguity(cls, 0, syntax.size(), nullptr, m);
}

// The digits `a` of a number of any length against `b`, neither with a zero before them: -1 below, 0 the same, 1 above.
inline int cmp_digits(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
  int r = a.compare(b);
  return r < 0 ? -1 : r > 0 ? 1 : 0;
}
// One more, the one sum that the parser does: an enumeration's next number.
inline void add_one(S &digits) {
  std::size_t at = digits.size();
  while (at > 0 && digits[at - 1] == '9') digits[--at] = '0';
  if (at == 0) digits.insert(digits.begin(), '1');
  else ++digits[at - 1];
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
  // those below zero are in the way of none, since the numbers counted off are 0 and up
  auto counts = [](const S *number) { return !number->empty() && number->front() != '-'; };
  V<const S *> taken(m);
  std::copy_if(root.begin(), root.end(), std::back_inserter(taken), counts);
  std::sort(taken.begin(), taken.end(), [](const S *x, const S *y) { return cmp_digits(*x, *y) < 0; });
  std::size_t at = 0;  // the first taken value at or above `next`, which only grows
  S next("0", m);
  for (S *number : items) {
    if (number->empty()) {
      for (; at < taken.size() && cmp_digits(*taken[at], next) <= 0; ++at)
        if (*taken[at] == next) add_one(next);
      *number = next;
      add_one(next);
    } else if (ascending && counts(number) && cmp_digits(*number, next) >= 0) {
      next = *number;
      add_one(next);
    }
  }
}
// `numbered_items`: a number for every item of an enumeration's root and additions.
inline void numbered_items(const V<S *> &root, const V<S *> &additions, Mem *m) {
  number_items(root, root, false, m);
  number_items(additions, root, true, m);
}

constexpr const char *kOnlyInARange = "MIN, MAX or `Value <` is a subtype element only in a range (X.680 51.4)";
constexpr const char *kNoObjects =
    "an object set is no value, and a table constraint is one on a field of a class, written alone (X.682 8.1, 10.1)";
constexpr const char *kAlone =
    "an inner type constraint that holds a contents, a table or a user-defined constraint is written alone, without an "
    "extension marker or another element (X.680 51.8.3)";

struct Module {
  explicit Module(Mem *m)
      : name(m), iri(m), tag_default(m), exports(m), exported_templates(m), externals(m), imports(m), assignments(m),
        instructions(m) {}
  S name;
  Node *oid = nullptr;
  S iri;  // the OID-IRI after the object identifier (X.680 13.1), empty where there is none
  S tag_default;
  bool extensible = false, has_exports = false;
  bool has_imports = false;  // `IMPORTS;` lists nothing, which is not the same as no such clause (X.680 13.16 NOTE 2)
  V<S> exports;
  V<S> exported_templates;  // those of `exports` written `Name {}`, each of a parameterized assignment (X.683 9.1)
  V<S> externals;  // the modules its external references name, where it has no IMPORTS clause (X.680 13.17)
  V<Node *> imports;
  V<Node *> assignments;
  V<Node *> instructions;  // the items of its JER encoding control section (X.680 54, X.697 11)
  bool user_defined_beside = false;  // how it was read (`Parser::user_defined_beside`), and no part of what it says
};

class Parser {
 public:
  Parser(V<Tok> tokens, std::string_view src, Mem *m, bool bootstrap)
      : tk_(std::move(tokens)), src_(src), m_(m), nodes_(m), around_(m), bootstrap_(bootstrap), exceptions_(m), classes_(m),
        types_(m), imported_(m), default_reference_("TAG", m), hidden_(m), braces_(m) {
    for (auto &t : tk_)  // X.680 12.38 reserves the useful classes' names; as references they are classes
      if (t.kind == K::Reserved && (t.text == "TYPE-IDENTIFIER" || t.text == "ABSTRACT-SYNTAX")) t.kind = K::TypeRef;
    if (bootstrap) return;
    classes_.add("TYPE-IDENTIFIER");
    classes_.add("ABSTRACT-SYNTAX");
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

  // `USER_DEFINED_BESIDE`: a form that a module of an earlier edition writes and X.680 (02/2021) refuses, an inner type
  // constraint with a user-defined constraint in it beside other elements (51.8.3). The caller's to set before it reads,
  // and nobody sets it by default: X.880's module of 1994 is written so. A contents or a table constraint beside other
  // elements stays refused, since it would be read of values that it does not constrain, and so does any of the three
  // in what an EXCEPT leaves out: a constraint that no model reads leaves nothing out.
  bool user_defined_beside = false;

  Module parse_module() {
    Module mod(m_);
    mod.user_defined_beside = user_defined_beside;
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
      if (body->t == T::TypeAssign && !may_name_a_class(body->p)) types_.add(a->a);
      mod.assignments.push_back(a);
    }
    external_references(from, i_, mod);
    encoding_control_sections(mod);
    expect_word("END");
    return mod;
  }

  const Tok &cur() const { return tk_[i_]; }
  [[noreturn]] void fail(std::string_view words) { fail_at(words, cur()); }

  // `templates`: whether a name is one of a parameterized assignment, for an object in the syntax of its class, read where
  // the module's assignments are known; without it, every name is taken to be (`takes_actuals`).
  using IsTemplate = bool (*)(void *module, std::string_view name);
  void known_templates(IsTemplate is_one, void *module) {
    is_template_ = is_one;
    templates_of_ = module;
  }
  // The productions the lowering re-reads kept text in (`Lowerer._reparse`), beside `parse_type` and `parse_value`: an
  // object's settings by its class, an object set, a value set and the parameters of a user-defined constraint.
  void reparse_object(const ClassInfo &cls, V<Node *> &settings) { object_settings(cls, settings); }
  Node *reparse_object_set() { return object_set(); }
  Node *reparse_value_set() { return value_set(); }
  // `constraint_parameters`: X.682 9.3's UserDefinedConstraintParameters in their braces, none or more: a type, an object
  // set or a class as a type is read, since a name in capitals can be each of them; and a value or an object after its
  // governor as a VOpen, one in braces as their text.
  void constraint_parameters(V<Node *> &found) {
    expect_punct("{");
    if (accept_punct("}")) return;
    {
      const Apart apart(*this, "a user-defined constraint");
      do {
        Node *parameter = parse_type();
        if (accept_punct(":")) {
          Node *v = node(T::VOpen);
          v->p = parameter;
          v->q = at_punct("{") ? braced() : parse_value();
          parameter = v;
        }
        found.push_back(parameter);
      } while (accept_punct(","));
    }
    expect_punct("}");
  }
  // `parse_value_element`: a value or a range (X.680 51.2, 51.4) that `constraint_element` keeps as its text, the type it
  // is of being what reads it: a CSingle or a CRange, each end the value's node (`p`, `q`) or nullptr for MIN and MAX.
  Node *parse_value_element() {
    Node *low = at_word("MIN") ? nullptr : element_value();
    if (!low) take();
    bool lower_open = accept_punct("<");
    Node *n = node(at_punct("..") ? T::CRange : T::CSingle);
    n->p = low;
    if (!accept_punct("..")) {
      if (lower_open || !low) fail(kOnlyInARange);
      return n;
    }
    n->f = lower_open;
    n->g = accept_punct("<");
    if (at_word("MAX")) take();
    else n->q = element_value();
    return n;
  }
  // `parse_pattern`: X.680 51.9's PatternConstraint: its value, a character string or a reference to one.
  Node *parse_pattern() {
    expect_word("PATTERN");
    if (!(at_kind(K::CStr) || at_kind(K::Ident) || external_value()))
      fail("PATTERN takes a character string, or a reference to one (X.680 51.9.2)");
    return parse_value();
  }
  // `parse_item_constraint`: X.680 51.8.4's constraint on every element of a list, `WITH COMPONENT (...)`: its text, the
  // list's type being what says how it is read (`parse_inner_constraint`).
  Node *parse_item_constraint() {
    expect_word("WITH");
    expect_word("COMPONENT");
    Node *all = node(T::CComp);
    all->ss.push_back(inner_text());
    return all;
  }
  // `parse_component_constraints`: X.680 51.8.5's MultipleTypeConstraints, `WITH COMPONENTS { ... }`, as a CComps.
  Node *parse_component_constraints() {
    expect_word("WITH");
    expect_word("COMPONENTS");
    expect_punct("{");
    Node *all = node(T::CComps);
    all->f = accept_punct("...");
    if (all->f) expect_punct(",");
    do {
      Node *one = node(T::CComp);
      one->a = expect(K::Ident).text;
      if (at_punct("(")) one->ss.push_back(inner_text());
      for (const char *word : {"PRESENT", "ABSENT", "OPTIONAL"})  // X.680 51.8.10's PresenceConstraint
        if (at_word(word)) {
          one->b = take().text;
          break;
        }
      all->xs.push_back(one);
    } while (accept_punct(","));
    expect_punct("}");
    return all;
  }
  // `parse_inner_constraint`: the one Constraint an inner type constraint puts on a component or an element (X.680 51.8.4,
  // 51.8.9): any that 49.6 has, a table constraint where it can be no other.
  Node *parse_inner_constraint() {
    const std::size_t start = i_;
    expect_punct("(");
    i_ = start;
    try {
      return constraint();
    } catch (const Syntax &) {
      i_ = start;
      Node *table = table_constraint();
      if (!table) throw;
      return table;
    }
  }

 private:
  // ---- tokens
  const Tok &peek(std::size_t off) const { return tk_[std::min(i_ + off, tk_.size() - 1)]; }
  S located(std::string_view words, const Tok &t) const {
    S m(m_);
    m += src_;
    m += ':';
    put_int(m, t.line);
    m += ':';
    put_int(m, t.col);
    m += ": ";
    m += words;
    return m;
  }
  [[noreturn]] void fail_at(std::string_view words, const Tok &t) { throw Syntax{located(words, t)}; }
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

  // ---- the names seen
  // Names this module has said something of, each with how many it had said before it last; it had said `before` when the
  // parameterized assignment began whose dummies are `hidden_` (`_hiding`).
  struct Seen {
    explicit Seen(Mem *mem) : m(mem), names(mem) {}
    void add(std::string_view name) { names.insert_or_assign(S(name, m), said++); }
    Mem *m;
    std::pmr::map<S, std::size_t, std::less<>> names;
    std::size_t said = 0, before = 0;
  };
  bool seen(const Seen &those, std::string_view name) const {
    const auto found = those.names.find(name);
    return found != those.names.end() && (found->second >= those.before || !hidden_.count(name));
  }
  bool class_seen(std::string_view name) const { return seen(classes_, name); }
  bool type_seen(std::string_view name) const { return seen(types_, name); }
  bool symbol_imported(std::string_view name) const { return seen(imported_, name); }
  // `_hiding`: while the rest of a parameterized assignment is read, its dummies hide what else has their names (X.683
  // 8.4), so what this module has said of those says nothing here; and none once it has been read.
  void hide(const V<S> &dummies) {
    hidden_ = std::pmr::unordered_set<std::string_view>(dummies.begin(), dummies.end(), 0, m_);
    for (Seen *those : {&classes_, &types_, &imported_}) those->before = those->said;
  }
  bool names_a_class(std::string_view name) const {
    if (class_seen(name)) return true;
    if (type_seen(name) || name == "ANY") return false;  // ANY: X.208's open type, a typereference here
    return !has_lower(name);
  }
  // `_may_name_a_class`: whether `n`, read as a type, is a reference spelled as a class's is and not known to be a type's,
  // with actual parameters or without: what is assigned it is a class or a type by what it turns out to name, further on
  // or in another module (`Lowerer.settle`).
  bool may_name_a_class(const Node *n) const {
    return (n->t == T::TypeRef || n->t == T::ParamRef) && !has_lower(n->a) && (n->g || !type_seen(n->a));
  }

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
  // next one or END. PER's are refused by name: X.695 has none that a type can be given, and one that PER does not know is
  // an error (X.691 9.3.1). XER's say nothing to BASIC-XER and CXER (X.693 8, 9), nor does a reference that X.680 Annex E
  // does not list to any encoding rule known here (31.3.2 NOTE 2, 54.4 NOTE 1).
  void ignore_instructions(std::string_view reference, const Tok &from, bool section) {
    if (reference == "PER") fail_at("PER encoding instructions (X.695) are not supported", from);
    while (!(section ? at_word("END") || at_word("ENCODING-CONTROL") : at_punct("]"))) {
      if (at_kind(K::End) || (!section && (at_punct("[") || at_punct("[[") || at_punct("]]"))))
        fail_at(text_of(m_, {"the ", reference, " encoding instruction that begins here has no end"}), from);
      take();
    }
  }
  // `_jer_instruction`: X.697 9.1's EncodingInstruction, from its keyword to the `]` after it. A negated one is its keyword
  // alone (16.1.2, 18.1.2).
  Node *jer_instruction() {
    Node *made = node(T::Instr);
    if (at_kind(K::TypeRef) && cur().text == "NOT") {
      made->f = true;
      take();
    }
    const Tok &word = cur();
    if ((word.kind != K::TypeRef && word.kind != K::Reserved) ||
        !in(word.text, {"ARRAY", "BASE64", "NAME", "OBJECT", "TEXT", "UNWRAPPED"}))
      expected("a JER encoding instruction (X.697 9.1)");
    made->a = take().text;
    if (made->a == "NAME" && !made->f) {
      as_new(made);
    } else if (made->a == "TEXT" && !made->f) {
      std::pmr::unordered_set<std::string_view> changed(m_);
      do {
        const Tok &of = cur();
        if (!at_word("ALL")) expect(K::Ident);
        else take();
        const Node *change = as_new(made, of.text);
        if (!changed.insert(of.text).second)
          fail_at(text_of(m_, {"a TEXT changes ", of.text, " twice (X.697 18.2.2)"}), of);
        if (of.text == "ALL" && change->p) fail_at("a TEXT changes ALL by a keyword (X.697 18.2.2)", of);
      } while (accept_punct(","));
    }
    expect_punct("]");
    return made;
  }
  // `_jer_name`, after its AS: what the instruction `made` has in place of `identifier` (X.697 16.1.1, 18.1.1): a keyword,
  // or a character string's value, which may be a reference to one (9.5).
  Node *as_new(Node *made, std::string_view identifier = {}) {
    if (!at_kind(K::TypeRef) || cur().text != "AS") expected("'AS'");
    take();
    Node *change = node(T::Change);
    change->a = identifier;
    if (at_kind(K::TypeRef) &&
        in(cur().text, {"CAPITALIZED", "UPPERCAMELCASED", "UPPERCASED", "LOWERCAMELCASED", "LOWERCASED"})) {
      change->b = take().text;
    } else {
      if (!at_kind(K::CStr) && !at_kind(K::Ident) && !at_punct("{") && !external_value())
        expected("a keyword of X.697 16.1.1 or a character string");
      change->p = parse_value();
    }
    made->xs.push_back(change);
    return change;
  }
  // `_jer_section`: X.697 11.1: what a JER encoding control section gives the types of its module, one item or more.
  void jer_section(Module &mod) {
    do {
      expect_punct("[");
      Node *item = node(T::Targeted);
      item->q = jer_instruction();
      do jer_target(mod, item->ss);
      while (accept_punct(","));
      mod.instructions.push_back(item);
    } while (at_punct("["));
  }
  // `_jer_target`: X.697 12.1.4's Targets: ALL, the types of the module's own type assignments; a built-in type, wherever it
  // stands; or ALL IMPORTS FROM a module that IMPORTS names (12.4.2).
  void jer_target(const Module &mod, V<S> &targets) {
    if (accept_word("ALL")) {
      targets.push_back(S("ALL", m_));
      if (!accept_word("IMPORTS")) return;
      expect_word("FROM");
      const Tok &from = module_reference();
      if (std::none_of(mod.imports.begin(), mod.imports.end(), [&](const Node *g) { return g->a == from.text; }))
        fail_at(text_of(m_, {"ALL IMPORTS FROM ", from.text, ", and the module takes nothing from ", from.text,
                             " in its IMPORTS (X.697 12.4.2)"}),
                from);
      targets.back() = text_of(m_, {"ALL IMPORTS FROM ", from.text});
      return;
    }
    for (std::string_view word : {"CHOICE", "ENUMERATED", "SEQUENCE"})
      if (accept_word(word)) return targets.push_back(S(word, m_));
    for (const auto &[one, other] : {std::pair{"OCTET", "STRING"}, std::pair{"SET", "OF"}})
      if (at_word(one) && at_word(other, 1)) {
        targets.push_back(text_of(m_, {take().text, " ", take().text}));
        return;
      }
    expected("ALL or one of CHOICE, ENUMERATED, OCTET STRING, SEQUENCE and SET OF (X.697 12.1.4)");
  }
  // `_encoding_control_sections`: X.680 54.1's, after the assignments, one for each encoding reference; JER's are kept.
  void encoding_control_sections(Module &mod) {
    std::pmr::set<S, std::less<>> read(m_);
    while (at_word("ENCODING-CONTROL")) {
      const Tok &section = take();
      S reference = encoding_reference();
      bool tag = reference == "TAG";
      if (tag || read.count(reference))
        fail_at(text_of(m_, {reference, tag ? " has no" : " has one", " encoding control section (X.680 54.2, 54.3)"}),
                section);
      if (reference == "JER") jer_section(mod);
      else ignore_instructions(reference, section, true);
      read.insert(std::move(reference));
    }
  }

  void body_header(Module &mod) {
    if (at_word("EXPORTS")) {
      take();
      if (at_word("ALL")) {
        take();
      } else {
        mod.has_exports = true;
        if (!at_punct(";")) mod.exports = symbol_list(mod.exported_templates);
      }
      expect_punct(";");
    }
    if (at_word("IMPORTS")) {
      take();
      mod.has_imports = true;
      std::pmr::unordered_set<std::string_view> named(m_);
      while (!at_punct(";")) {
        Node *g = node(T::Import);
        V<S> templates(m_);
        g->ss = symbol_list(templates);
        for (auto &s : g->ss) imported_.add(s);
        for (auto &s : templates) {
          Node *one = node(T::ActName);
          one->a = s;
          g->xs.push_back(one);
        }
        expect_word("FROM");
        const Tok &from = module_reference();
        g->a = from.text;
        bool itself = g->a == mod.name;
        if (itself || !named.insert(from.text).second)
          fail_at(text_of(m_, {"IMPORTS lists symbols of ", g->a, itself ? " itself" : " twice", " (X.680 13.16 e)"}), from);
        if (at_punct("{")) {
          g->p = module_identifier();
        } else if (external_value() ||
                   (at_kind(K::Ident) && !(at_punct(",", 1) || at_word("FROM", 1) ||
                                           (at_punct("{", 1) && at_punct("}", 2))))) {
          // X.680 13.1's AssignedIdentifier as a DefinedValue: an identifier after the module reference is the next
          // list's first symbol only when a comma, FROM or `{}` follows it
          defined_value(g->b, g->q);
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
  // `parse_symbol_list`: X.680 13.1's SymbolList: one Symbol, or more with a comma between each two; and those written
  // `Name {}`, as only what a parameterized assignment defines may be (X.683 9.1), into `templates`.
  V<S> symbol_list(V<S> &templates) {
    V<S> out(m_);
    do {
      const Tok &tok = cur();
      if (tok.kind != K::TypeRef && tok.kind != K::Ident && !(tok.kind == K::Reserved && restatable(tok.text) >= 0))
        expected("a symbol");
      out.push_back(take().text);
      if (at_punct("{") && at_punct("}", 1)) {
        take();
        take();
        templates.push_back(S(out.back(), m_));
      }
    } while (accept_punct(","));
    return out;
  }
  // `_external_references`: X.680 14.6, 14.7, 13.16 c: what tokens [from, to), the module's body, write as
  // `Module.name` names another module, and, where the module has an IMPORTS clause, a symbol that clause lists from it.
  // Where it has none, the modules named, each once, are its `externals` (13.17).
  void external_references(std::size_t from, std::size_t to, Module &mod) {
    std::pmr::unordered_map<std::string_view, std::pmr::unordered_set<std::string_view>> listed(m_);
    for (const Node *g : mod.imports) listed[g->a].insert(g->ss.begin(), g->ss.end());
    for (std::size_t k = from; k + 2 < to; ++k) {
      const Tok &module = tk_[k], &dot = tk_[k + 1], &symbol = tk_[k + 2];
      if (module.kind != K::TypeRef || dot.kind != K::Punct || dot.text != "." ||
          !(symbol.kind == K::TypeRef || symbol.kind == K::Ident))
        continue;
      S named = text_of(m_, {module.text, ".", symbol.text});
      if (module.text == mod.name)
        fail_at(text_of(m_, {named, " names this module, and an external reference names another (X.680 14.6)"}), module);
      if (!mod.has_imports) {
        if (listed.try_emplace(module.text).second) mod.externals.push_back(S(module.text, m_));
        continue;
      }
      const auto those = listed.find(module.text);
      if (those == listed.end() || !those->second.count(symbol.text))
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
    const std::size_t excepted = exceptions_.size();
    hide(pa->ss);
    pa->p = assignment_body(name);
    hide(V<S>(m_));
    for (std::size_t k = excepted; k < exceptions_.size(); ++k) {
      Node *exception = node(T::ActBraced);
      exception->a = exceptions_[k];
      pa->ys.push_back(exception);
    }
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
    return class_seen(target.text) || symbol_imported(target.text);
  }
  Node *class_alias(const S &name) {
    Node *ca = node(T::ClassAssign);
    ca->a = name;
    ca->b = take().text;
    ca->f = true;  // an alias: printed `NAME ::= OTHER`
    if (class_seen(ca->b)) classes_.add(name);  // and not only imported: it may be a type's name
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
      ta->f = true;
      Node *c = node(T::Constrained);
      c->p = parse_type();
      expect_punct("::=");
      c->xs.push_back(value_set());
      ta->p = c;
      return ta;
    }
    take();
    if (at_word("CLASS")) {
      classes_.add(name);
      return parse_class(name);
    }
    if (class_alias_ahead(name)) return class_alias(name);
    ta->p = parse_type();
    return ta;
  }

  // `_parameter_list`: X.683 8.3 `{ [Governor ":"] DummyReference , ... }`, or false with nothing consumed where the braces
  // are none: a braced value or an enumeration's items are not.
  bool parameter_list(V<S> &params, V<Node *> &governors) {
    if (!at_punct("{")) return false;
    const std::size_t save = i_;
    if (parameters_ahead(params, governors)) return true;
    i_ = save;
    params.clear();
    governors.clear();
    return false;
  }
  bool parameters_ahead(V<S> &params, V<Node *> &governors) {
    take();
    do {
      Node *governor = nullptr;
      if (!at_punct(",", 1) && !at_punct("}", 1)) {  // a Governor and its colon
        try {
          governor = parse_type();
        } catch (const Syntax &) {
          return false;
        }
        if (!accept_punct(":")) return false;
      }
      if (!at_kind(K::TypeRef) && !at_kind(K::Ident)) return false;
      if (cur().text == "TYPE-IDENTIFIER" || cur().text == "ABSTRACT-SYNTAX") return false;  // reserved (X.680 12.38)
      params.push_back(S(take().text, m_));
      governors.push_back(governor);
    } while (accept_punct(","));
    // the rest of the assignment follows a ParameterList; where nothing that can begin it does, the braces were another's
    return accept_punct("}") &&
           (at_punct("::=") || at_kind(K::TypeRef) || at_kind(K::Reserved) || at_kind(K::Ident));
  }

  // ---- X.681: information object classes, objects and object sets
  // `parse_class`: X.681 9.3's ObjectClassDefn, `CLASS { FieldSpec, ... }`, and the WITH SYNTAX clause. The syntax is how
  // an object of the class is written (10), and no choice: 11.4 makes every object of a class that has one use it. So the
  // list is kept whole, and an object is read back into its settings by it (`object_settings`).
  Node *parse_class(const S &name) {
    expect_word("CLASS");
    expect_punct("{");
    Node *ca = node(T::ClassAssign);
    ca->a = name;
    do ca->xs.push_back(field_spec());
    while (accept_punct(","));
    expect_punct("}");
    if (accept_word("WITH")) {
      expect_word("SYNTAX");
      syntax_list(ca->ss);
    }
    return ca;
  }

  // `_field_spec`: one of X.681 9.4's seven FieldSpecs. The letter after `&` and what follows the name say which: nothing,
  // a type field; another field, a value (set) field of the type that one holds (9.8, 9.10); a class, an object (set)
  // field; and a type, a value (set) field of that type. The DEFAULT is `q`, in the form a setting takes.
  Node *field_spec() {
    const Tok &token = expect(K::FieldRef);
    if (token.text.size() < 2) fail_at("a field reference needs a name after '&'", token);
    const bool a_set = token.text[1] >= 'A' && token.text[1] <= 'Z';
    Node *f = node(T::Field);
    f->a = token.text;
    if (at_punct(",") || at_punct("}") || at_word("UNIQUE") || at_word("OPTIONAL") || at_word("DEFAULT")) {
      if (!a_set) fail_at(text_of(m_, {"the value field ", token.text, " has no type (X.681 9.6)"}), token);
    } else if (at_kind(K::FieldRef)) {
      f->c = take().text;
      while (accept_punct(".")) {
        f->c += '.';
        f->c += expect(K::FieldRef).text;
      }
    } else if (class_ahead()) {
      f->b = class_reference();
      f->f = true;
    } else {
      f->p = parse_type();
      f->g = !a_set && accept_word("UNIQUE");
    }
    if (at_word("UNIQUE")) fail("UNIQUE is said of a value field with a type of its own (X.681 9.6)");
    f->h = accept_word("OPTIONAL");
    if (f->h || !at_word("DEFAULT")) return f;
    if (f->g) fail(text_of(m_, {f->a, " is UNIQUE, and such a field has no DEFAULT (X.681 9.6)"}));
    take();
    const std::size_t start = i_;
    try {
      f->q = setting(field_kind(f));
      if (!at_punct(",") && !at_punct("}")) expected("'}'");
    } catch (Syntax &problem) {
      if (!f->f || class_seen(f->b)) throw;
      // A type named in capitals, as in `parse_object_or_set`, and a value (set) of it.
      i_ = start;
      f->p = type_called(f->b);
      f->b = std::string_view();
      f->f = false;
      try {
        f->q = setting(field_kind(f));
      } catch (const Syntax &) {
        throw Syntax{std::move(problem.message)};
      }
    }
    return f;
  }
  // `ast.type_called`: the reference to a type that `name`, `Type` or `Module.Type`, writes.
  Node *type_called(std::string_view name) {
    Node *n = node(T::TypeRef);
    const std::size_t dot = name.rfind('.');
    n->g = dot != std::string_view::npos;
    if (n->g) n->b = name.substr(0, dot);
    n->a = n->g ? name.substr(dot + 1) : name;
    return n;
  }

  // `_class_ahead`: whether a class's name comes next, `CLASS` or `Module.CLASS`, and stands alone: `CLASS.&Type` is a
  // type, and so is a name with braces or a constraint after it.
  bool class_ahead() const {
    if (!at_kind(K::TypeRef)) return false;
    const bool external = at_punct(".", 1) && at_kind(K::TypeRef, 2);
    const std::size_t end = external ? 3 : 1;
    const bool a_class = external ? !has_lower(peek(2).text) : names_a_class(cur().text);
    if (at_word("UNIQUE", end) && (external || !class_seen(cur().text)))
      return false;  // it is a type's name: the one kind of field that can be UNIQUE has a type
    return a_class && !at_punct(".", end) && !at_punct("{", end) && !at_punct("(", end);
  }
  S class_reference() {  // X.681 9.2's DefinedObjectClass, `CLASS` or `Module.CLASS`
    S name(expect(K::TypeRef).text, m_);
    if (at_punct(".") && at_kind(K::TypeRef, 1)) {
      name += take().text;
      name += take().text;
    }
    return name;
  }

  // `_syntax_list`: X.681 10.5's SyntaxList: words, commas, field names and the brackets of its optional groups, in the
  // order written. `[[` and `]]` are two brackets each here (10.5 NOTE 2).
  void syntax_list(V<S> &items) {
    static constexpr const char *kUnbalanced = "the WITH SYNTAX list's optional groups do not balance (X.681 10.5)";
    const Tok &opening = expect_punct("{");
    Places held(1, 0, m_);  // how many items each open list has so far, the innermost last
    while (!at_punct("}")) {
      const Tok &token = cur();
      if (token.kind == K::Punct && in(token.text, {"[", "[[", "]", "]]"})) {
        for (char mark : token.text) {
          items.push_back(S(1, mark, m_));
          if (mark == '[') {
            if (held.size() > BCIR_AF_MAX_DEPTH) throw TooDeep{};
            ++held.back();
            held.push_back(0);
            continue;
          }
          if (held.size() == 1) fail(kUnbalanced);
          if (!held.back()) fail("an optional group of a WITH SYNTAX is empty (X.681 10.5)");
          held.pop_back();
        }
      } else {
        hold_syntax_item(token);
        items.push_back(S(token.text, m_));
        ++held.back();
      }
      take();
    }
    if (held.size() > 1) fail(kUnbalanced);
    if (items.empty()) fail_at("a WITH SYNTAX list is empty (X.681 10.5)", opening);
    take();
  }
  // `_hold_syntax_item`: refuse a token that is no field name, comma or word a syntax can have (X.681 7.9, 10.6, 10.7).
  void hold_syntax_item(const Tok &token) {
    if (token.kind == K::FieldRef || (token.kind == K::Punct && token.text == ",")) return;
    if (token.kind != K::TypeRef && token.kind != K::Reserved) {
      S said("a WITH SYNTAX has words, commas and field names, and ", m_);
      put_repr(said, token.text);
      said += " is none (X.681 10.5)";
      fail_at(said, token);
    }
    for (char c : token.text)
      if (!((c >= 'A' && c <= 'Z') || c == '-'))
        fail_at(text_of(m_, {token.text, " is no word of a WITH SYNTAX: one has capital letters and hyphens only "
                                         "(X.681 7.9)"}),
                token);
    if (no_literal(token.text))
      fail_at(text_of(m_, {token.text, " cannot be a word of a WITH SYNTAX (X.681 10.6)"}), token);
  }

  // `_setting`: X.681 11.7's Setting for a field of `kind`, which decides how it is read.
  Node *setting(std::string_view kind) {
    if (kind == "type") return parse_type();
    if (kind == "value") return parse_value();
    if (kind == "value-set") return value_set();
    return kind == "object" ? object() : object_set();
  }

  // `parse_object_or_set`: an information object (X.681 11.1), or for a capital `name` an object set (12.1). An object in
  // braces is kept as its text: what it says, only the syntax of its class tells, and that class may be defined further
  // on, or in another module.
  Node *parse_object_or_set(const S &name) {
    const S object_class = class_reference();
    expect_punct("::=");
    const bool a_set = name[0] >= 'A' && name[0] <= 'Z';
    Node *made = node(a_set ? T::ObjSetAssign : T::ObjAssign);
    made->a = name;
    made->b = object_class;
    const std::size_t start = i_;
    if (!a_set) {
      made->p = object();
      if (!at_punct(":") || class_seen(object_class)) return made;
      // `object.&Type : Value`: a value, of an open type named in capitals (X.681 14.6)
      i_ = start;
      Node *va = node(T::ValueAssign);
      va->a = name;
      va->p = type_called(object_class);
      va->q = parse_value();
      return va;
    }
    Node *values = nullptr;
    try {
      made->p = object_set();
      return made;
    } catch (Syntax &problem) {
      // A type named in capitals that this module assigns further on, or imports: a value set of it (X.680 16.6). A class
      // seen so far is a class, and the braces are then wrong.
      if (class_seen(object_class)) throw;
      i_ = start;
      try {
        values = value_set();
      } catch (const Syntax &) {
        throw Syntax{std::move(problem.message)};
      }
    }
    Node *ta = node(T::TypeAssign);
    ta->a = name;
    ta->f = true;
    ta->p = node(T::Constrained);
    ta->p->p = type_called(object_class);
    ta->p->xs.push_back(values);
    return ta;
  }

  Node *braced() {  // `_braced`: braces kept as their text
    const std::size_t start = i_;
    skip_braces();
    hold_kept(start, "braces");
    Node *n = node(T::ActBraced);
    n->a = raw_span(start, i_);
    return n;
  }
  // `_object`: X.681 11.3's Object: one written in braces, a reference, one taken from another object or a parameterized
  // one.
  Node *object() {
    if (at_punct("{")) return braced();
    if (at_kind(K::Ident) || external_value()) return referenced_objects();
    expected("an information object");
  }
  // `_object_set`: X.681 12.3's ObjectSet: `{ Root }`, `{ Root, ..., Additional }` and the forms between.
  Node *object_set() {
    expect_punct("{");
    if (at_punct("}")) fail("an object set has an object, or `...` (X.681 12.3)");
    Node *spec = node(T::SetSpec);
    spec->f = accept_punct("...");
    if (!spec->f) {
      spec->p = object_unions();
      if (accept_punct(",")) {
        expect_punct("...");
        spec->f = true;
      }
    }
    if (spec->f && accept_punct(",")) spec->q = object_unions();
    expect_punct("}");
    return spec;
  }
  // `_object_unions`: X.680 50.1's set arithmetic over objects (X.681 12.3): unions, of intersections, of elements with an
  // exclusion each.
  Node *object_unions() {
    Depth d(depth_);
    Node *first = object_intersections();
    if (!at_punct("|") && !at_word("UNION")) return first;
    Node *n = set_operation("|", first);
    while (at_punct("|") || at_word("UNION")) {
      take();
      n->xs.push_back(object_intersections());
    }
    return n;
  }
  Node *object_intersections() {
    Node *first = object_exclusion();
    if (!at_punct("^") && !at_word("INTERSECTION")) return first;
    Node *n = set_operation("^", first);
    while (at_punct("^") || at_word("INTERSECTION")) {
      take();
      n->xs.push_back(object_exclusion());
    }
    return n;
  }
  Node *object_exclusion() {
    Node *base = object_element();
    if (!accept_word("EXCEPT")) return base;
    Node *n = set_operation("EXCEPT", base);
    n->xs.push_back(object_element());
    return n;
  }
  Node *set_operation(std::string_view op, Node *first) {
    Node *n = node(T::SetOp);
    n->a = op;
    n->xs.push_back(first);
    return n;
  }
  // `_object_element`: X.681 12.10's ObjectSetElements, or an ElementSetSpec in parentheses.
  Node *object_element() {
    if (accept_punct("(")) {
      Node *held = object_unions();
      expect_punct(")");
      return held;
    }
    if (at_punct("{")) return braced();
    if (at_kind(K::Ident) || at_kind(K::TypeRef)) return referenced_objects();
    if (at_word("ALL")) fail("ALL EXCEPT is of values, not of objects (X.680 50.3)");
    fail("an object set element must be an object, a reference or '...' (X.681 12.3)");
  }

  // `_object_reference`: a DefinedObject or DefinedObjectSet (X.681 11.3, 12.3): a reference, or X.680 14.6's external
  // reference `modulereference.reference`, kept as `Module.Name` -- no ASN.1 reference contains a dot, so the spelling is
  // unambiguous and the lowerer resolves it in the named module.
  S object_reference() {
    S name(take().text, m_);
    if (capital(name) && at_punct(".") && (at_kind(K::TypeRef, 1) || at_kind(K::Ident, 1))) {
      name += take().text;
      name += take().text;
    }
    return name;
  }
  // Whether the reference `name`, perhaps `Module.Name`, begins with a capital letter after its module.
  static bool capital(std::string_view name) {
    const std::size_t at = name.rfind('.') + 1;  // npos + 1 is 0
    return at < name.size() && name[at] >= 'A' && name[at] <= 'Z';
  }
  // `_instance_or_name`: a reference to a value, an object or an object set: its name (ActName), or with actual parameters
  // a parameterized one (X.683 9.2, ParamRef).
  Node *instance_or_name() {
    Node *found = node(T::ActName);
    found->a = object_reference();
    if (!(at_punct("{") && takes_actuals(found->a))) return found;
    found->t = T::ParamRef;
    const std::size_t dot = found->a.rfind('.');
    if (dot != S::npos) {  // `Module.Set { ... }`: the module as a type's reference keeps it
      found->b.assign(found->a, 0, dot);
      found->g = true;
      found->a.erase(0, dot + 1);
    }
    found->xs = actual_parameter_list();
    return found;
  }
  // `_takes_actuals`: whether braces after the reference `name` are its actual parameters. Nothing else can come there,
  // except in an object written in the syntax of its class, `{v {1 | 2}}` for `&v &Set`: there it is what
  // `known_templates` says of the name.
  bool takes_actuals(std::string_view name) const { return !is_template_ || is_template_(templates_of_, name); }
  // `_defined_value`: X.680 14.1's DefinedValue, by its name (VRef) or with actual parameters (ParamRef); or into `name`
  // and `instance`, where what it gives a number to keeps it.
  Node *defined_value() {
    Node *found = instance_or_name();
    if (found->t == T::ActName) found->t = T::VRef;
    return found;
  }
  void defined_value(S &name, Node *&instance) {
    Node *found = instance_or_name();
    if (found->t == T::ActName) name = found->a;
    else instance = found;
  }
  // `_referenced_objects`: X.681 15.1's ReferencedObjects -- an object or an object set by its reference, or a
  // parameterized one -- and the FieldName after it, if there is one, which makes it information taken from them
  // (ObjField).
  Node *referenced_objects() {
    Node *found = instance_or_name();
    if (!at_punct(".") || !at_kind(K::FieldRef, 1)) return found;
    Node *taken = node(T::ObjField);
    if (found->t == T::ParamRef) taken->p = found;
    else taken->a = found->a;
    while (at_punct(".") && at_kind(K::FieldRef, 1)) {
      take();
      taken->ss.push_back(S(take().text, m_));
    }
    return taken;
  }
  // `_fields_ahead`: the FieldName after the reference that comes next, `ref.&a.&b`, `Module.ref.&a` or `ref { ... }.&a`:
  // how many fields it has, none where the reference is of something else, whether the name of each is a small one, and
  // whether the last one's is a capital one.
  struct FieldsAhead {
    std::size_t count = 0;
    bool all_small = true, last_capital = false;
  };
  FieldsAhead fields_ahead() const {
    std::size_t k = at_kind(K::TypeRef) && at_punct(".", 1) && (at_kind(K::TypeRef, 2) || at_kind(K::Ident, 2)) ? 3 : 1;
    FieldsAhead found;
    if (at_punct("{", k)) {
      const std::size_t closed = brace(i_ + k).closed;
      if (closed == kNowhere) return found;
      k = closed + 1 - i_;
    }
    for (; at_punct(".", k) && at_kind(K::FieldRef, k + 1); k += 2) {
      const S &name = peek(k + 1).text;
      const char letter = name.size() > 1 ? name[1] : '&';
      ++found.count;
      found.all_small = found.all_small && letter >= 'a' && letter <= 'z';
      found.last_capital = letter >= 'A' && letter <= 'Z';
    }
    return found;
  }

  // `object_settings`: the settings of an object written in braces. X.681 11.4 leaves no choice: a class with a WITH
  // SYNTAX has its objects in it (11.6), and any other in `{ &field Setting, ... }` (11.5).
  void object_settings(const ClassInfo &cls, V<Node *> &settings) {
    expect_punct("{");
    if (!cls.syntax.empty()) {
      defined_syntax(cls, 0, cls.syntax.size(), nullptr, settings);
    } else if (!at_punct("}")) {
      std::pmr::unordered_set<std::string_view> made(m_);
      do {
        const Tok &token = expect(K::FieldRef);
        const FieldInfo *field = cls.field(token.text);
        if (!field) fail_at(text_of(m_, {token.text, " is no field of the class (X.681 11.5)"}), token);
        if (!made.insert(token.text).second)
          fail_at(text_of(m_, {token.text, " is set twice (X.681 11.5)"}), token);
        set_field(*field, settings);
      } while (accept_punct(","));
    }
    expect_punct("}");
  }
  void set_field(const FieldInfo &field, V<Node *> &settings) {
    Node *value = setting(field.kind);
    Node *made = node(T::Setting);
    made->a = field.name;
    made->p = value;
    settings.push_back(made);
  }
  // `_defined_syntax`: read what the items of the syntax from `k` up to `to` ask for, which are a group at the place
  // `around` (X.681 11.6).
  void defined_syntax(const ClassInfo &cls, std::size_t k, std::size_t to, const After *around, V<Node *> &settings) {
    Depth d(depth_);
    while (k < to) {
      const S &item = cls.syntax[k];
      if (item == "[") {
        const std::size_t past = cls.goes_with[k] + 1;
        const After place{past, to, around};
        if (begins(cls, k + 1, past - 1, place)) {
          const std::size_t before = settings.size();
          const Tok &token = cur();
          defined_syntax(cls, k + 1, past - 1, &place, settings);
          if (settings.size() == before)
            fail_at(text_of(m_, {token.text, " is written without a setting of its optional group (X.681 10.12 d)"}),
                    token);
        }
        k = past;
        continue;
      }
      if (is_field(item)) {
        set_field(*cls.field(item), settings);
      } else if (const S *word = literal(); word && *word == item) {
        take();
      } else {
        S said("object does not match the WITH SYNTAX of its class: expected ", m_);
        put_repr(said, item);
        said += " (X.681 11.4/11.6)";
        fail(said);
      }
      ++k;
    }
  }
  // `_literal`: the word or the comma that comes next in an object, which a syntax can ask for (10.7), or nullptr.
  const S *literal() const {
    const Tok &token = cur();
    return token.kind == K::TypeRef || token.kind == K::Reserved || at_punct(",") ? &token.text : nullptr;
  }
  // `_begins`: X.681 10.10: whether the optional group from `k` up to `to` is there, since the next item can be its first.
  // A word the syntax has there is that word, and not a type's name in a setting (10.6 NOTE).
  bool begins(const ClassInfo &cls, std::size_t k, std::size_t to, const After &place) const {
    Places begin(m_);
    first_of(cls, k, to, begin);
    const S *word = literal();
    bool settings = false;
    for (std::size_t j : begin) {
      if (word && cls.syntax[j] == *word) return true;
      settings = settings || (is_field(cls.syntax[j]) && starts(cls.field(cls.syntax[j])->kind));
    }
    return settings && !(word && can_be(cls, &place, *word, m_));
  }
  // `_starts`: whether the next item can be the first of a setting of a field of that kind: a set is in braces, an object
  // in them or a reference, and a type is never in braces.
  bool starts(std::string_view kind) const {
    const bool in_braces = at_punct("{");
    if (kind == "value-set" || kind == "object-set") return in_braces;
    if (kind == "object") return in_braces || at_kind(K::Ident) || at_kind(K::TypeRef);
    return !at_punct("}") && !(in_braces && kind == "type");
  }

  // `_parse_table_constraint`: X.682 10.3 and 10.7, when `({ObjectSet})` or `({DefinedObjectSet} {@a, @.b})` comes next;
  // only the first of them where `simple` says why. nullptr otherwise, with nothing read, and it is an ordinary constraint
  // of a type: a fixed-type value field takes those too, whose value in braces, `({1 2 3})`, is no object set. What can be
  // both is a table constraint (X.681 14.3).
  static constexpr std::string_view kSimpleOnly = "INSTANCE OF takes a simple table constraint (X.681 C.10)";
  Node *table_constraint(std::string_view simple = {}) {
    if (!at_punct("(") || !at_punct("{", 1)) return nullptr;
    const std::size_t save = i_;
    const Tok &opening = take();
    Node *spec = nullptr;
    try {
      spec = object_set();
    } catch (const UnreadRelation &) {  // nor is one in a value
      throw;
    } catch (const Syntax &) {
      spec = nullptr;
    }
    if (!spec || !(at_punct("{") || at_punct("!") || at_punct(")"))) {
      i_ = save;
      return nullptr;
    }
    const bool named = spec->p && spec->p->t == T::ActName && capital(spec->p->a) && !spec->f;
    Node *table = node(T::Table);
    if (at_punct("{")) {
      if (!simple.empty()) fail_at(simple, opening);
      const bool of_a_template = spec->p && spec->p->t == T::ParamRef && capital(spec->p->a) && !spec->f;
      if (!(named || of_a_template) || tk_[save + 2].kind != K::TypeRef)
        fail_at("a component relation constraint names one object set (X.682 10.7)", tk_[save + 1]);
      take();
      do table->ss.push_back(at_notation());
      while (accept_punct(","));
      expect_punct("}");
    }
    exception_spec();
    expect_punct(")");
    if (named) {
      table->a = spec->p->a;  // one plain object set reference
    } else {
      table->f = true;
      table->q = spec;
    }
    return table;
  }
  // `_at_notation`: X.682 10.7's AtNotation as written: `@a.b`, or `@.a` and `@..a` with a dot for each level (10.10),
  // which is what the lowering counts.
  S at_notation() {
    const Tok &at = expect_punct("@");
    S text(at.text, m_);
    while (cur().kind == K::Punct && in(cur().text, {".", "..", "..."})) text += take().text;
    const std::size_t dots = text.size() - 1;
    text += expect(K::Ident).text;
    while (accept_punct(".")) {
      text += '.';
      text += expect(K::Ident).text;
    }
    hold_levels(text, dots, at);
    return text;
  }
  // The types the text can be inside of: the levels an at-notation goes up (X.682 10.10).
  enum class Level : std::uint8_t { Seq, Set, Choice, SeqOf, SetOf };
  // `_hold_levels`: X.682 10.10 of an at-notation: it is within a SEQUENCE or SET. With no dot, its first name is one of
  // the outermost SEQUENCE, SET or CHOICE around it, and with one of the innermost SEQUENCE or SET, or of what is a level
  // further out for each more dot. That has components, so it is no list (10.8), and is part of what the lowering reads
  // with it (`Apart`).
  void hold_levels(const S &written, std::size_t dots, const Tok &at) {
    const auto a_list = [&](std::size_t k) { return around_[k] == Level::SeqOf || around_[k] == Level::SetOf; };
    std::size_t innermost = around_.size();
    while (innermost && around_[innermost - 1] != Level::Seq && around_[innermost - 1] != Level::Set) --innermost;
    if (!innermost--) fail_at("an at-notation is for a component within a SEQUENCE or SET (X.682 10.10)", at);
    std::size_t parent = 0;
    if (!dots) {
      while (a_list(parent)) ++parent;
    } else if (dots - 1 > innermost) {
      S msg(written, m_);
      msg += " goes up ";
      put_int(msg, static_cast<long>(dots - 1));
      msg += dots == 2 ? " level" : " levels";
      msg += " from the innermost SEQUENCE or SET, which has ";
      put_int(msg, static_cast<long>(innermost));
      msg += " around it (X.682 10.10)";
      fail_at(msg, at);
    } else {
      parent = innermost - (dots - 1);
    }
    if (a_list(parent))
      fail_at(text_of(m_, {written, " goes up to a ", around_[parent] == Level::SeqOf ? "SEQUENCE OF" : "SET OF",
                           ", which has no component to name (X.682 10.8)"}),
              at);
    if (parent < beyond_)
      fail_at(text_of(m_, {written, " is in ", apart_, " and names a component outside of it, which this compiler does not "
                           "read (X.682 10.10)"}),
              at);
  }
  // `_inside`: while the parts of a type are read, one more level.
  struct Inside {
    Inside(Parser &of, Level kind) : around(of.around_) { around.push_back(kind); }
    ~Inside() { around.pop_back(); }
    Inside(const Inside &) = delete;
    Inside &operator=(const Inside &) = delete;
    V<Level> &around;
  };
  // `_apart`: while `what` is read, which the lowering reads apart from what is around it: an at-notation in it that points
  // out of it would be bound to nothing there, or to another component of the same name, so it is refused (`hold_levels`).
  struct Apart {
    Apart(Parser &parser, std::string_view what) : of(parser), beyond(parser.beyond_), before(parser.apart_) {
      of.beyond_ = of.around_.size();
      of.apart_ = what;
    }
    ~Apart() {
      of.beyond_ = beyond;
      of.apart_ = before;
    }
    Apart(const Apart &) = delete;
    Apart &operator=(const Apart &) = delete;
    Parser &of;
    std::size_t beyond;
    std::string_view before;
  };
  // `_hold_kept`: the tokens from `start` on are kept as text, `what`, and read apart from what is around them, where an
  // at-notation says which component it names (`Apart`).
  void hold_kept(std::size_t start, std::string_view what) {
    if (around_.empty()) return;
    for (std::size_t k = start; k < i_; ++k)
      if (tk_[k].kind == K::Punct && tk_[k].text == "@")
        throw UnreadRelation{
            {located(text_of(m_, {"an at-notation in ", what, " is not read by this compiler (X.682 10.10)"}), tk_[k])}};
  }

  // `_raw_span`: the tokens as text that is read again by itself, so with the encoding reference of a prefix that leaves
  // it to the module's default (X.680 31.3.3).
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
      if (default_reference_ == "TAG" || t.kind != K::Punct || t.text != "[") continue;
      const Tok &colon = tk_[std::min(k + 2, stop - 1)];
      if (tk_[k + 1].kind == K::TypeRef && colon.kind == K::Punct && colon.text == ":") continue;
      out += ' ';
      out += default_reference_;
      out += " :";
    }
    return out;
  }

  // ---- clauses 16-31: types
 public:
  Node *parse_type() {
    Depth d(depth_);
    Node *n = untagged_type();
    const bool of_a_class = n->t == T::InstOf || (n->t == T::Open && n->f);
    bool held_by_a_table = of_a_class && n->p;
    Node *c = nullptr;
    while (at_punct("(") || ((at_word("SIZE") || at_word("FROM")) && at_punct("(", 1))) {
      const Tok &opening = cur();
      Node *built = of_a_class ? table_constraint(n->t == T::InstOf ? kSimpleOnly : std::string_view{}) : nullptr;
      if (built && held_by_a_table)
        fail_at("a second table constraint of one type is not read by this compiler (X.682 10.21)", opening);
      held_by_a_table = held_by_a_table || built;
      if (!built) built = constraint();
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
        const Inside inside(*this, Level::Choice);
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
    if (tok.kind == K::Ident && fields_ahead().count) return field_type();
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
      if (fields_ahead().count) return field_type();
      Node *n = node(T::TypeRef);
      if (at_punct(".", 1) && at_kind(K::TypeRef, 2)) {  // Module.Type
        n->b = take().text;
        n->g = true;
        take();
      }
      n->a = take().text;
      if (at_punct("{") && takes_actuals(text_of(m_, {n->b, n->g ? "." : "", n->a}))) {  // X.683 9.2
        n->t = T::ParamRef;
        n->xs = actual_parameter_list();
      }
      return n;
    }
    S msg("expected a type, found ", m_);
    put_repr(msg, tok.text);
    fail(msg);
  }
  // `_field_type`: `CLASS.&Field` (X.681 14.1), or a type or a value set taken from an object or an object set, `obj.&Type`
  // and `Set.&id` (15.1). A table constraint applies to an ObjectClassFieldType alone (X.682 10.1), so it is read here and
  // not among a type's constraints: `({Set}{@a})` is no ElementSetSpec, and `({Set})` would read as a value in braces.
  Node *field_type() {
    Node *found = referenced_objects();
    if (found->p || !capital(found->a)) return found;
    Node *n = node(T::Open);
    n->f = true;
    n->a = found->a;
    for (const S &field : found->ss) {
      if (!n->b.empty()) n->b += '.';
      n->b += field;
    }
    n->p = table_constraint();
    return n;
  }

  Node *builtin(std::string_view name) {
    Node *n = node(T::Builtin);
    n->a = str(name);
    return n;
  }

  // `_instance_of`: X.681 Annex C: `INSTANCE OF Class`, and `INSTANCE OF Class ({Set})` with the set its objects are of.
  Node *instance_of() {
    expect_word("INSTANCE");
    expect_word("OF");
    Node *n = node(T::InstOf);
    n->a = class_reference();
    n->p = table_constraint(kSimpleOnly);
    return n;
  }

  // `_actual_parameter_list`: X.683 9.5 `{ ActualParameter , ... }`. A bare reference is kept as its name (ActName), and
  // braces as their text (ActBraced): only the dummy each binds says what it is (9.6).
  V<Node *> actual_parameter_list() {
    Depth d(depth_);
    expect_punct("{");
    V<Node *> actuals(m_);
    do {
      const Tok &tok = cur();
      const std::size_t end = external_value() ? 3 : 1;  // a reference, or `Module.value`
      if ((tok.kind == K::TypeRef || tok.kind == K::Ident) && (at_punct(",", end) || at_punct("}", end))) {
        Node *a = node(T::ActName);
        a->a = object_reference();
        actuals.push_back(a);
      } else if (at_punct("{")) {
        actuals.push_back(braced());
      } else if (starts_an_actual_value()) {
        actuals.push_back(parse_value());
      } else {
        Node *actual = nullptr;
        {
          const Apart apart(*this, "an actual parameter");
          actual = parse_type();
        }
        if (accept_punct(":")) {  // a value of an open type (X.681 14.6)
          Node *v = node(T::VOpen);
          v->p = actual;
          v->q = parse_value();
          actual = v;
        }
        actuals.push_back(actual);
      }
    } while (accept_punct(","));
    expect_punct("}");
    return actuals;
  }
  // `_starts_an_actual_value`: at an ActualParameter that is a Value by its first tokens (X.683 9.5): a literal,
  // `CONTAINING Value`, `identifier : Value`, a value from an object, `object.&field` (X.681 15.1), or a value or an
  // object with actual parameters of its own.
  bool starts_an_actual_value() const {
    const Tok &tok = cur();
    if (is_literal(tok.kind) || at_punct("-")) return true;
    if (tok.kind == K::Reserved) return is_value_word(tok.text);
    if (tok.kind == K::Ident && at_punct(":", 1)) return true;
    const bool external = external_value();
    if (at_punct("{", external ? 3 : 1) && !fields_ahead().count) return tok.kind == K::Ident || external;
    return from_object_value();
  }
  // `_from_object_value`: at `object.&field` or `object.&link.&field` with every name in it a small one: a value, or an
  // object, taken from an object (X.681 15.5). One of a set, or of a field that is a set or a type, is no single value.
  bool from_object_value() const {
    if (!at_kind(K::Ident) && !external_value()) return false;
    const FieldsAhead fields = fields_ahead();
    return fields.count && fields.all_small;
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
    if (reference == "JER") {
      Node *n = node(T::Prefixed);
      n->q = jer_instruction();
      n->p = parse_type();
      return n;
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
        !at_punct("<", 1) &&                           // `identifier < Type`, a SelectionType (X.680 30.1)
        !at_punct(".", 1) && !at_punct("{", 1)) {  // `object.&Type`, or a parameterized object's
      n->a = take().text;
      n->f = true;
    }
    {
      const Inside inside(*this, kind == T::SeqOf ? Level::SeqOf : Level::SetOf);
      n->p = parse_type();
    }
    if (!c) return n;
    c->p = n;
    return c;
  }
  Node *sequence() {
    expect_word("SEQUENCE");
    if (at_word("OF") || at_punct("(") || at_word("SIZE")) return of_type(T::SeqOf);
    const Inside inside(*this, Level::Seq);
    Node *n = node(T::Seq);
    component_list(n->xs, false);
    return n;
  }
  Node *set() {
    expect_word("SET");
    if (at_word("OF") || at_punct("(") || at_word("SIZE")) return of_type(T::SetOf);
    const Inside inside(*this, Level::Set);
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
    if (numbered && cmp_digits(number, before) <= 0)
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
    const Apart apart(*this, "the type of a COMPONENTS OF");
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
    if (n->h) defined_value(n->b, n->q);
    else n->b = has_sign ? signed_number() : S(expect(K::Number).text, m_);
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
    const bool external = external_value();
    const FieldsAhead taken = tok.kind == K::Ident || external ? fields_ahead() : FieldsAhead{};
    if (taken.last_capital ||
        (!external && (tok.kind == K::TypeRef || at_punct("[") || (tok.kind == K::Ident && at_punct("<", 1)) ||
                       (tok.kind == K::Reserved && !is_value_word(tok.text))))) {
      std::size_t save = i_;  // X.681 14.6 `Type : Value`
      try {
        Node *open_type = nullptr;
        {
          const Apart apart(*this, "the type of a value");
          open_type = parse_type();
        }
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
      if (taken.count) {  // X.681 15: a value from an object, through any object fields on the way
        Node *found = referenced_objects();
        found->t = T::VField;
        return found;
      }
      return defined_value();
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
    skip_braces();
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
      Node *arc = node(T::Arc);
      arc->f = at_kind(K::Ident) && at_punct("(", 1);
      if (arc->f) {
        arc->a = take().text;
        take();
        defined_number(arc, false);
        arc->g = true;
        expect_punct(")");
      } else if (at_kind(K::Ident) || external_value()) {
        // A name, or an OBJECT IDENTIFIER, RELATIVE-OID or INTEGER value (X.680 32.3)
        defined_value(arc->a, arc->q);
        arc->f = arc->q == nullptr;
        arc->g = arc->h = !arc->f;
      } else {
        const Tok &tok = take();
        if (tok.kind != K::Number) {
          S msg("expected an object identifier arc, found ", m_);
          put_repr(msg, tok.text);
          fail_at(msg, tok);
        }
        arc->b = tok.text;
        arc->g = true;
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
    if (at_word("SIZE") || at_word("FROM")) return sized();
    return constraint_spec();
  }
  // At SIZE or FROM: what constrains the length or the characters, a constraint of its own (X.680 51.5.3, 51.7.3).
  Node *sized() {
    Node *n = node(at_word("SIZE") ? T::CSize : T::CFrom);
    take();
    n->p = constraint_spec();
    return n;
  }
  // `_element_value`: a Value in a set of values. Braces that hold an object set are none: they are a table constraint out
  // of its place.
  Node *element_value() {
    const std::size_t start = i_;
    try {
      return parse_value();
    } catch (const Syntax &) {
      const std::size_t stop = i_;
      i_ = start;
      if (at_punct("{")) {
        bool objects = true;
        try {
          object_set();
        } catch (const Syntax &) {
          objects = false;
        }
        if (objects) fail_at(kNoObjects, tk_[start]);
      }
      i_ = stop;
      throw;
    }
  }
  S inner_text() {  // `_inner_text`
    const std::size_t start = i_;
    const Node *inner = parse_inner_constraint();
    if (holds_general(inner)) general_ = true;
    if (holds_read(inner)) read_ = true;
    return raw_span(start, i_);
  }
  // `_holds_read`: whether a contents or a table constraint is `c`, or is in an inner type constraint in it: the general
  // constraints that a model reads (`holds_general` has the user-defined ones too).
  static bool holds_read(const Node *c) {
    if (!c) return false;
    switch (c->t) {
      case T::CUnion:
      case T::CInter: return std::any_of(c->xs.begin(), c->xs.end(), holds_read);
      case T::CExt:
      case T::CExcept: return holds_read(c->p) || holds_read(c->q);
      case T::CContents:
      case T::Table: return true;
      case T::CUnmod: return c->g;
      default: return false;
    }
  }
  // `_leaves_out_general`: whether what an EXCEPT in `c` leaves out holds a general constraint (`holds_general`).
  static bool leaves_out_general(const Node *c) {
    if (!c) return false;
    switch (c->t) {
      case T::CUnion:
      case T::CInter: return std::any_of(c->xs.begin(), c->xs.end(), leaves_out_general);
      case T::CExt: return leaves_out_general(c->p) || leaves_out_general(c->q);
      case T::CExcept: return holds_general(c->q) || leaves_out_general(c->p);
      default: return false;
    }
  }
  // `_holds_general`: whether a general constraint is `c`, or is in an inner type constraint in it (X.680 51.8.3).
  static bool holds_general(const Node *c) {
    if (!c) return false;
    switch (c->t) {
      case T::CUnion:
      case T::CInter: return std::any_of(c->xs.begin(), c->xs.end(), holds_general);
      case T::CExt:
      case T::CExcept: return holds_general(c->p) || holds_general(c->q);
      case T::CContents:
      case T::CUser:
      case T::Table: return true;
      case T::CUnmod: return c->f;
      default: return false;
    }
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
  // `_user_defined_constraint`: X.682 9.1's `( CONSTRAINED BY { ... } )`. What the constraint is, its comments say; its
  // parameters are read here, for their notation, and their text is kept, which the lowering reads for what they name.
  Node *user_defined_constraint() {
    expect_punct("(");
    expect_word("CONSTRAINED");
    expect_word("BY");
    const std::size_t start = i_;
    V<Node *> parameters(m_);
    constraint_parameters(parameters);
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
    const Tok &first = cur();
    if (at_punct("...")) fail("a set of values has values before `...` (X.680 50.1)");
    Node *read = element_set_spec();
    if (accept_punct(",")) {
      expect_punct("...");
      Node *e = node(T::CExt);
      e->p = read;
      if (accept_punct(",")) e->q = element_set_spec();
      read = e;
    }
    if (read->t != T::CUnmod && holds_general(read) &&
        !(user_defined_beside && !holds_read(read) && !leaves_out_general(read)))
      fail_at(kAlone, first);
    return read;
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
  // restricts no value and no encoding sees it: read, and only its text kept, apart (`exceptions_`).
  void exception_spec() {
    if (!accept_punct("!")) return;
    const std::size_t start = i_;
    if (at_kind(K::Number) || at_punct("-")) {
      signed_number();
    } else if ((at_kind(K::Ident) || external_value()) && !at_punct("<", 1) && !fields_ahead().count) {
      defined_value();
    } else {
      {
        const Apart apart(*this, "an exception specification");
        parse_type();
      }
      expect_punct(":");
      parse_value();
    }
    exceptions_.push_back(raw_span(start, i_));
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
  // `_constraint_element`: an element of X.680 51 read, or read for its notation and kept as its text (CUnmod): what only
  // the type constrained can read, which the lowering does.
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
    if (at_word("SIZE") || at_word("FROM")) return sized();
    if (at_word("WITH") || at_word("PATTERN") || at_word("SETTINGS")) return kept(i_, [&] { worded_element(); });
    if (at_word("INCLUDES")) {
      take();  // X.680 51.3 `INCLUDES Type`: the same element as a bare `Type`
      return contained_type();
    }
    const Tok &tok = cur();
    if ((tok.kind == K::TypeRef && !(at_punct(".", 1) && at_kind(K::Ident, 2))) ||
        (tok.kind == K::Reserved && !is_value_word(tok.text) && !in(tok.text, {"NULL", "MIN", "MAX"})) || at_punct("[") ||
        (tok.kind == K::Ident && at_punct("<", 1) && !at_punct("..", 2)))  // `identifier < Type`, no open end of a range
      return contained_type();
    if (fields_ahead().count && !from_object_value()) return contained_type();  // `object.&Type` (X.681 15.5)
    const std::size_t start = i_;
    const auto by_its_type = [&] { return kept(start, [&] { parse_value_element(); }); };
    S low(m_), high(m_);
    if (!endpoint_value(true, low)) return by_its_type();
    bool lower_open = accept_punct("<");
    if (!at_punct("..")) {
      if (lower_open || low == "MIN") fail(kOnlyInARange);
      if (at_punct(":")) return by_its_type();  // `identifier : Value`
      Node *n = node(T::CSingle);
      n->a = std::move(low);
      return n;
    }
    take();
    bool upper_open = accept_punct("<");
    if (!endpoint_value(false, high)) return by_its_type();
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
    {
      const Apart apart(*this, "a constraint");
      parse_type();
    }
    if (at_punct(":"))  // `Type : Value`, a value of an open type (X.681 14.6)
      fail("an open type takes a type as its constraint, and no value (X.680 51.1, 51.6)");
    Node *n = node(T::CTypeRef);
    n->a = raw_span(start, i_);
    return n;
  }
  // `_kept`: the element that begins at token `start`, read by `read` for its notation and kept as its text (CUnmod): what
  // it says is the type's to tell, which the lowering has.
  template <class Read>
  Node *kept(std::size_t start, Read read) {
    i_ = start;
    const Tok &tok = cur();
    bool general = false, held = false;
    {
      struct Restore {
        ~Restore() { slot = outer; }
        bool &slot, outer;
      } restore{general_, general_}, restore_read{read_, read_};
      general_ = false;
      read_ = false;
      try {
        read();
      } catch (const Syntax &) {
        if (i_ != start) throw;
        S msg("expected a subtype element, found ", m_);
        put_repr(msg, tok.text);
        fail_at(msg, tok);
      }
      general = general_;
      held = read_;
    }
    hold_kept(start, "a constraint");
    Node *n = node(T::CUnmod);
    n->a = raw_span(start, i_);
    n->f = general;
    n->g = held;
    return n;
  }
  // `_worded_element`: an element that a word begins (X.680 51.1): a pattern, the property settings of a TIME (51.10), or
  // an inner type constraint.
  void worded_element() {
    if (at_word("PATTERN")) parse_pattern();
    else if (accept_word("SETTINGS")) expect(K::CStr);
    else if (at_word("COMPONENT", 1)) parse_item_constraint();
    else parse_component_constraints();
  }
  // `_endpoint_value`: X.680 51.4.4's `Value | MIN` or `Value | MAX` as `constraints._render` writes it, into `out`; false
  // for a value that only its type can read (`_UNREAD`). No name is `MIN` or `MAX`: both are reserved words.
  bool endpoint_value(bool lower, S &out) {
    if (lower ? at_word("MIN") : at_word("MAX")) {
      out = take().text;
      return true;
    }
    const Tok &tok = cur();
    if (at_word("MIN") || at_word("MAX"))
      fail("MIN is a range's lower endpoint and MAX its upper one (X.680 51.4)");
    if (at_punct("-") && (peek(1).kind == K::RealNumber || peek(1).text == "0"))
      return false;  // a REAL's value, minus zero among them (21.6)
    if (tok.kind == K::Number || at_punct("-")) {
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
    if (from_object_value()) {  // `object.&field` (X.681 15.5), kept as its text
      const std::size_t start = i_;
      referenced_objects();
      out = raw_span(start, i_);
      return true;
    }
    if (tok.kind == K::Ident || external_value()) {  // a DefinedValue, one with actual parameters kept as its text
      const std::size_t start = i_;
      Node *instance = nullptr;
      defined_value(out, instance);
      if (instance) out = raw_span(start, i_);
      return true;
    }
    return false;
  }
  // Of a token that opens a brace: the place of the one that closes it, `kNowhere` where the text ends before; and how many
  // braces there are within one another from it on.
  struct Brace {
    std::size_t closed = kNowhere, height = 0;
  };
  // `_closing`: what is in braces is read in each way that it may be meant, so braces within one another are asked for any
  // number of times: all are matched once.
  const Brace &brace(std::size_t opened) const {
    if (braces_.empty()) {
      braces_.resize(tk_.size());
      Places within(m_);
      auto close = [&](std::size_t at) {
        braces_[within.back()].closed = at;
        const std::size_t height = ++braces_[within.back()].height;
        within.pop_back();
        if (!within.empty()) braces_[within.back()].height = std::max(braces_[within.back()].height, height);
      };
      for (std::size_t at = 0; at < tk_.size(); ++at) {
        if (tk_[at].kind != K::Punct) continue;
        if (tk_[at].text == "{") within.push_back(at);
        else if (tk_[at].text == "}" && !within.empty()) close(at);
      }
      while (!within.empty()) close(kNowhere);
    }
    return braces_[opened];
  }
  // `_skip_braces`: past the braces that open here.
  void skip_braces() {
    const Brace &opened = brace(i_);
    if (opened.height > BCIR_AF_MAX_DEPTH) throw TooDeep{};  // what reads the braces goes as deep
    if (opened.closed == kNowhere) {
      i_ = tk_.size() - 1;
      fail("unterminated {");
    }
    i_ = opened.closed + 1;
  }

  V<Tok> tk_;
  std::string_view src_;
  Mem *m_;
  V<Node *> nodes_;
  std::size_t i_ = 0;
  int depth_ = 0;
  V<Level> around_;         // the types the text is inside of here, the outermost first (`Parser._around`)
  std::size_t beyond_ = 0;  // how many of those are around notation the lowering reads apart from them (`Apart`)
  std::string_view apart_;  // and what that is
  bool general_ = false;    // whether the inner type constraint being read holds a general constraint (`holds_general`)
  bool read_ = false;       // and whether one that a model reads (`holds_read`)
  bool bootstrap_;
  IsTemplate is_template_ = nullptr;
  void *templates_of_ = nullptr;
  V<S> exceptions_;                // the text of each exception specification read (`Parser.exceptions`)
  // Whether the module's extension additions so far are all brackets with a version number, or none of them is
  // (X.680 25.16); -1 before the first.
  int versioned_ = -1;
  Seen classes_;  // the names assigned a class so far, and those of the useful classes (`Parser.classes_seen`)
  Seen types_;
  Seen imported_;
  S default_reference_;  // the encoding reference of a `[...]` that names none (X.680 13.5)
  std::pmr::unordered_set<std::string_view> hidden_;  // the dummies of the parameterized assignment being read (`hide`)
  mutable V<Brace> braces_;                           // of each token, once one is asked for (`brace`)
};

// `PREDEFINED_CLASS_DEFINITIONS`: the module that defines the useful classes (X.681 Annex A, B), which a `bootstrap`
// parser reads: elsewhere their names are reserved.
inline constexpr const char *kUsefulSource = "<X.681 Annex A, Annex B>";
inline S useful_classes(Mem *m) {
  return text_of(m, {"X681 DEFINITIONS ::= BEGIN\nTYPE-IDENTIFIER ::= ", kTypeIdentifier, "\nABSTRACT-SYNTAX ::= ",
                     kAbstractSyntax, "\nEND\n"});
}

}  // namespace bcir::asn1_front

#endif  // BCIR_ASN1_PARSE_HPP
