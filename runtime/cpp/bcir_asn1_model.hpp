//===- bcir_asn1_model.hpp - what the ASN.1 lowering builds and how the oracle writes it (PORT-9, slice 2) --------===//
//
// The models `bcir/frontends/asn1/lower.py` builds, each with the text the oracle derives from it:
//
//   * a lowered VALUE (`Val`): the Python objects `Lowerer.value` returns -- int, str, bool, bytes, `BitString`,
//     `Oid`, `RelativeOid`, `codec.NULL`, a list, a tuple, a dict -- with Python's `repr` and `str` of each, the
//     inventory's `_value` (`corpus.py`) and the structural key `lower._key`;
//   * a CONSTRAINT (`Con`): `bcir/asn1/constraints.py`'s classes, their `str`, their bounds, `references`,
//     `resolve_references`, `without_extension` and the satisfiability check;
//   * the lowering's own copy of the PARSE TREE (`LNode`): `ast.py`'s dataclasses field for field, so `replace`,
//     `_substitute` and `_key` read the fields the oracle's do (the parser's `Node` keeps what printing reads);
//   * the TYPE MODEL (`Ty`, `Comp`, `Table`, `Row`): `bcir/asn1/schema.py`'s classes as far as lowering builds them,
//     with `Choice`'s tag check, `resolve` and the inventory's `_shape`.
//
// Integers are Python's: unbounded, held as canonical decimal text (`Big`), which is what `str`, `repr` and
// `json.dumps` write of one. Everything is the run's arena's (`Pool`), destroyed with the run. Internal to the hosted
// library: no symbol here is the C ABI's.
//
//===----------------------------------------------------------------------===//

#ifndef BCIR_ASN1_MODEL_HPP
#define BCIR_ASN1_MODEL_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory_resource>
#include <new>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "bcir_asn1_parse.hpp"

extern "C" {
#include "bcir_sha256.h"
}

namespace bcir::asn1_lower {

using namespace bcir::asn1_front;

// --- errors: the oracle's exceptions ---------------------------------------------------------------------------------

// `Asn1SemanticError`, and `SiblingRefused`: `message` is then the refusal the sibling's own, its `cause`.
struct SemErr {
  S message;
  S module, key;  // SiblingRefused: the sibling module whose refusal this is, and the key it is lowered under
};
// `Asn1SyntaxError` escaping the lowering (the census's "lower" stage, like a SemErr).
struct SynErr {
  S message;
};
// Any other exception the oracle lets out of the lowering: the census's "crash" row, `f"{type}: {exc}"`.
struct Crash {
  S type;
  S message;
};
// The schema model's refusal, `Asn1Error`: the module's own where the lowering met it (`refusing`).
inline Crash asn1_error(Mem *m, S msg) { return Crash{S("Asn1Error", m), std::move(msg)}; }

// --- ownership ---------------------------------------------------------------------------------------------------

struct Obj {
  virtual ~Obj() = default;
};

// Every object of a run, made in the arena and destroyed with the run, on success and on every refusal alike.
class Pool {
 public:
  explicit Pool(Mem *m) : m_(m), owned_(m) {}
  Pool(const Pool &) = delete;
  Pool &operator=(const Pool &) = delete;
  ~Pool() {
    for (auto it = owned_.rbegin(); it != owned_.rend(); ++it) {
      if (!it->p) continue;  // the slot of an object whose allocation was refused
      it->p->~Obj();
      m_->deallocate(it->mem, it->size, it->align);
    }
  }
  template <class T, class... A> T *make(A &&...args) {
    owned_.push_back(Slot{});  // the slot first: a refused growth leaves nothing unowned
    void *mem = m_->allocate(sizeof(T), alignof(T));
    T *t;
    try {
      t = ::new (mem) T(std::forward<A>(args)...);
    } catch (...) {
      m_->deallocate(mem, sizeof(T), alignof(T));
      throw;
    }
    owned_.back() = Slot{t, mem, sizeof(T), alignof(T)};
    return t;
  }
  Mem *mem() const { return m_; }

 private:
  struct Slot {
    Obj *p = nullptr;
    void *mem = nullptr;
    std::size_t size = 0, align = 0;
  };
  Mem *m_;
  V<Slot> owned_;
};
// A string of the run's: its text stays where it is, so a view of it does too.
struct KeyText : Obj {
  KeyText(std::string_view s, Mem *m) : text(s, m) {}
  S text;
};

// --- Python's integers: canonical decimal text ---------------------------------------------------------------------

inline bool big_neg(std::string_view a) { return !a.empty() && a[0] == '-'; }
inline std::string_view big_mag(std::string_view a) { return big_neg(a) ? a.substr(1) : a; }
inline int big_cmp(std::string_view a, std::string_view b) {
  bool na = big_neg(a), nb = big_neg(b);
  if (na != nb) return na ? -1 : 1;
  std::string_view x = big_mag(a), y = big_mag(b);
  int r = x.size() != y.size() ? (x.size() < y.size() ? -1 : 1) : (x < y ? -1 : x > y ? 1 : 0);
  return na ? -r : r;
}
// |m| + 1 and |m| - 1 (m > 0), on magnitudes.
inline void mag_inc(S &m) {
  int i = static_cast<int>(m.size()) - 1;
  while (i >= 0 && m[i] == '9') m[i--] = '0';
  if (i < 0) m.insert(m.begin(), '1');
  else ++m[i];
}
inline void mag_dec(S &m) {
  int i = static_cast<int>(m.size()) - 1;
  while (m[i] == '0') m[i--] = '9';
  --m[i];
  std::size_t lead = 0;
  while (lead + 1 < m.size() && m[lead] == '0') ++lead;
  m.erase(0, lead);
}
inline void mag_double(S &m) {
  int carry = 0;
  for (std::size_t k = m.size(); k-- > 0;) {
    int d = (m[k] - '0') * 2 + carry;
    carry = d / 10;
    m[k] = static_cast<char>('0' + d % 10);
  }
  if (carry) m.insert(m.begin(), '1');
}
// a + delta for delta in {-1, +1}.
inline S big_step(std::string_view a, int delta, Mem *m) {
  S mag(big_mag(a), m);
  bool neg = big_neg(a);
  if (mag == "0") return S(delta > 0 ? "1" : "-1", m);
  if (neg == (delta < 0)) mag_inc(mag);
  else mag_dec(mag);
  S out(m);
  if (neg && mag != "0") out += '-';
  out += mag;
  return out;
}
inline bool big_i64(std::string_view a, long long &out) {
  std::string_view g = big_mag(a);
  if (g.size() > 18) return false;
  long long v = 0;
  for (char c : g) v = v * 10 + (c - '0');
  out = big_neg(a) ? -v : v;
  return true;
}
inline S big_of(long long v, Mem *m) {
  S s(m);
  char buf[24];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
  (void)ec;
  s.append(buf, end);
  return s;
}

// --- text the oracle writes with Python's own functions ----------------------------------------------------------

inline void put_hex2(S &out, unsigned v) {
  static const char hex[] = "0123456789abcdef";
  out.push_back(hex[(v >> 4) & 15]);
  out.push_back(hex[v & 15]);
}
inline std::size_t cp_count(std::string_view s) {
  std::size_t n = 0;
  for (std::size_t i = 0; i < s.size();) {
    next_cp(s, i);
    ++n;
  }
  return n;
}
// `json.dumps(str)`, ensure_ascii: what `_key` writes of a string.
inline void put_json(S &out, std::string_view s) {
  out.push_back('"');
  for (std::size_t i = 0; i < s.size();) {
    char32_t c = next_cp(s, i);
    auto u4 = [&](unsigned v) {
      out += "\\u";
      put_hex2(out, v >> 8);
      put_hex2(out, v & 0xFF);
    };
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c == '\b') out += "\\b";
    else if (c == '\f') out += "\\f";
    else if (c >= 0x20 && c <= 0x7E) out.push_back(static_cast<char>(c));
    else if (c < 0x10000) u4(c);
    else {
      char32_t v = c - 0x10000;
      u4(0xD800 + (v >> 10));
      u4(0xDC00 + (v & 0x3FF));
    }
  }
  out.push_back('"');
}
// `repr(bytes)`.
inline void put_bytes_repr(S &out, std::string_view b) {
  bool has_single = b.find('\'') != std::string_view::npos;
  bool has_double = b.find('"') != std::string_view::npos;
  char q = (has_single && !has_double) ? '"' : '\'';
  out.push_back('b');
  out.push_back(q);
  for (char ch : b) {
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
    } else if (c < 0x20 || c >= 0x7F) {
      out += "\\x";
      put_hex2(out, c);
    } else {
      out.push_back(ch);
    }
  }
  out.push_back(q);
}
inline void put_hex(S &out, std::string_view b) {
  for (char c : b) put_hex2(out, static_cast<unsigned char>(c));
}
inline S sha16(std::string_view text, Mem *m) {
  std::uint8_t d[32];
  bcir_sha256_digest(reinterpret_cast<const std::uint8_t *>(text.data()), text.size(), d);
  S out(m);
  for (int k = 0; k < 8; ++k) put_hex2(out, d[k]);
  return out;
}
inline S sha64(std::string_view text, Mem *m) {
  std::uint8_t d[32];
  bcir_sha256_digest(reinterpret_cast<const std::uint8_t *>(text.data()), text.size(), d);
  S out(m);
  for (int k = 0; k < 32; ++k) put_hex2(out, d[k]);
  return out;
}
// `_brief`: `key`, what something is by its structure, as part of another key: a digest where it is long. A template may
// write each of its actuals twice into one that it hands on, and so may that one's.
inline S brief(S key, Mem *m) { return key.size() <= 64 ? std::move(key) : sha64(key, m); }

// --- lowered values ----------------------------------------------------------------------------------------------

enum class VK : std::uint8_t { None, Bool, Int, Real, Str, Bytes, BitStr, Oid, RelOid, Null, List, Tuple, Dict, Ref };

// The dummies that notation kept as text names, each with what it stands for in the template that wrote it (X.683 9.7):
// the lowering's map of them, and what `_key` writes of it, `,n=value:5` for each name in order.
struct Scope : Obj {
  explicit Scope(Mem *m) : key(m) {}
  Obj *bindings = nullptr;
  S key;
};

struct Val : Obj {
  Val(VK kind, Mem *m) : k(kind), s(m), arcs(m), items(m), keys(m) {}
  VK k;
  bool b = false;
  // Int: decimal; Real: its key (`RealParts`); Str: UTF-8; Bytes and BitStr: the octets; Ref (constraints.ValueReference):
  // the name
  S s;
  int unused = 0;    // BitStr
  V<S> arcs;         // Oid, RelOid: decimal arcs
  V<Val *> items;    // List, Tuple; Dict: the values
  V<S> keys;         // Dict: the keys, in insertion order
  // Ref: what the dummies stand for where the name is text to be read, `object . &field` (X.681 15)
  const Scope *scope = nullptr;
};

// A REAL is held as `values.real_key` writes it, content and not a host's print of a float: `inf`, `-inf`, `nan`, `0`,
// `-0`, or a finite one's sign, mantissa (odd in base 2, no trailing 0 in base 10), base and exponent, `-15*10^-1`.
struct RealParts {
  bool finite = false;  // and not a zero: the parts below are then its own
  bool neg = false;
  std::string_view mantissa;
  int base = 0;
  std::string_view exponent;
};
inline RealParts real_parts(std::string_view key) {
  RealParts r;
  std::size_t star = key.find('*'), caret = key.find('^');
  if (star == std::string_view::npos) return r;
  r.finite = true;
  r.neg = big_neg(key);
  r.mantissa = big_mag(key.substr(0, star));
  r.base = key[star + 1] == '2' ? 2 : 10;
  r.exponent = key.substr(caret + 1);
  return r;
}
// `real_notation`: the REAL in X.680 21.6's notation, one spelling for each value.
inline void put_real_notation(S &out, std::string_view key) {
  RealParts r = real_parts(key);
  if (!r.finite) {
    if (key == "inf") out += "PLUS-INFINITY";
    else if (key == "-inf") out += "MINUS-INFINITY";
    else if (key == "nan") out += "NOT-A-NUMBER";
    else out += key;
    return;
  }
  out += r.neg ? "{mantissa -" : "{mantissa ";
  out += r.mantissa;
  out += r.base == 2 ? ", base 2, exponent " : ", base 10, exponent ";
  out += r.exponent;
  out.push_back('}');
}

inline void put_py_repr(S &out, const Val *v);
inline void put_py_seq(S &out, const Val *v, char open, char close) {
  out.push_back(open);
  for (std::size_t k = 0; k < v->items.size(); ++k) {
    if (k) out += ", ";
    put_py_repr(out, v->items[k]);
  }
  if (v->k == VK::Tuple && v->items.size() == 1) out.push_back(',');
  out.push_back(close);
}
// `repr(value)`.
inline void put_py_repr(S &out, const Val *v) {
  switch (v->k) {
    case VK::None: out += "None"; return;
    case VK::Bool: out += v->b ? "True" : "False"; return;
    case VK::Int: out += v->s; return;
    case VK::Real: put_real_notation(out, v->s); return;  // no message prints a float: `shown` is this
    case VK::Str: put_repr(out, v->s); return;
    case VK::Bytes: put_bytes_repr(out, v->s); return;
    case VK::BitStr:
      out += "BitString(octets=";
      put_bytes_repr(out, v->s);
      out += ", unused=";
      put_int(out, v->unused);
      out += ')';
      return;
    case VK::Oid:
    case VK::RelOid:
      out.push_back('(');
      for (std::size_t k = 0; k < v->arcs.size(); ++k) {
        if (k) out += ", ";
        out += v->arcs[k];
      }
      if (v->arcs.size() == 1) out.push_back(',');
      out.push_back(')');
      return;
    case VK::Null: out += "NULL"; return;
    case VK::List: put_py_seq(out, v, '[', ']'); return;
    case VK::Tuple: put_py_seq(out, v, '(', ')'); return;
    case VK::Dict:
      out.push_back('{');
      for (std::size_t k = 0; k < v->keys.size(); ++k) {
        if (k) out += ", ";
        put_repr(out, v->keys[k]);
        out += ": ";
        put_py_repr(out, v->items[k]);
      }
      out.push_back('}');
      return;
    case VK::Ref:
      out += "ValueReference(name=";
      put_repr(out, v->s);
      out += ')';
      return;
  }
}
// `str(value)`.
inline void put_py_str(S &out, const Val *v) {
  if (v->k == VK::Str || v->k == VK::Ref) {
    out += v->s;
  } else if (v->k == VK::Oid || v->k == VK::RelOid) {
    for (std::size_t k = 0; k < v->arcs.size(); ++k) {
      if (k) out.push_back('.');
      out += v->arcs[k];
    }
  } else {
    put_py_repr(out, v);
  }
}
// `type(value).__name__`.
inline const char *py_type(const Val *v) {
  switch (v->k) {
    case VK::None: return "NoneType";
    case VK::Bool: return "bool";
    case VK::Int: return "int";
    case VK::Real: return real_parts(v->s).base == 10 ? "Decimal" : "float";
    case VK::Str: return "str";
    case VK::Bytes: return "bytes";
    case VK::BitStr: return "BitString";
    case VK::Oid: return "Oid";
    case VK::RelOid: return "RelativeOid";
    case VK::Null: return "Asn1Null";
    case VK::List: return "list";
    case VK::Tuple: return "tuple";
    case VK::Dict: return "dict";
    case VK::Ref: return "ValueReference";
  }
  return "object";
}
// The inventory's `_value`: a scalar by its repr, a sequence or a dict item by item, an object by its own rendering.
inline void put_inv_value(S &out, const Val *v) {
  switch (v->k) {
    case VK::None:
    case VK::Bool:
    case VK::Int:
    case VK::Str:
    case VK::Bytes: put_py_repr(out, v); return;
    case VK::Oid:
    case VK::RelOid:  // a tuple
      out.push_back('(');
      for (std::size_t k = 0; k < v->arcs.size(); ++k) {
        if (k) out.push_back(',');
        out += v->arcs[k];
      }
      out.push_back(')');
      return;
    case VK::List:
    case VK::Tuple:
      out.push_back('(');
      for (std::size_t k = 0; k < v->items.size(); ++k) {
        if (k) out.push_back(',');
        put_inv_value(out, v->items[k]);
      }
      out.push_back(')');
      return;
    case VK::Dict:
      out.push_back('{');
      for (std::size_t k = 0; k < v->keys.size(); ++k) {
        if (k) out.push_back(',');
        out += v->keys[k];
        out.push_back(':');
        put_inv_value(out, v->items[k]);
      }
      out.push_back('}');
      return;
    case VK::Real:
      out += "REAL:";
      out += v->s;
      return;
    case VK::BitStr: out += "BitString:"; break;
    case VK::Null: out += "Asn1Null:"; break;
    case VK::Ref: out += "ValueReference:"; break;
  }
  put_py_str(out, v);
}
// `lower._key(value)`.
inline void put_val_key(S &out, const Val *v) {
  switch (v->k) {
    case VK::None: out += "null"; return;
    case VK::Bool: out += v->b ? "true" : "false"; return;
    case VK::Int: out += v->s; return;
    case VK::Real:
      out += "real(";
      out += v->s;
      out.push_back(')');
      return;
    case VK::Str: put_json(out, v->s); return;
    case VK::Bytes:
      out.push_back('x');
      put_hex(out, v->s);
      return;
    case VK::BitStr:
      out += "BitString(octets=x";
      put_hex(out, v->s);
      out += ",unused=";
      put_int(out, v->unused);
      out.push_back(')');
      return;
    case VK::Oid:
    case VK::RelOid:
      out.push_back('[');
      for (std::size_t k = 0; k < v->arcs.size(); ++k) {
        if (k) out.push_back(',');
        out += v->arcs[k];
      }
      out.push_back(']');
      return;
    case VK::Null: out += "Asn1Null{}"; return;
    case VK::List:
    case VK::Tuple:
      out.push_back('[');
      for (std::size_t k = 0; k < v->items.size(); ++k) {
        if (k) out.push_back(',');
        put_val_key(out, v->items[k]);
      }
      out.push_back(']');
      return;
    case VK::Dict: {
      Mem *m = out.get_allocator().resource();
      V<S> parts(m);
      for (std::size_t k = 0; k < v->keys.size(); ++k) {
        S part(m);
        put_json(part, v->keys[k]);
        part.push_back(':');
        put_val_key(part, v->items[k]);
        parts.push_back(std::move(part));
      }
      std::sort(parts.begin(), parts.end());  // by the key's key: keys are distinct
      out.push_back('{');
      for (std::size_t k = 0; k < parts.size(); ++k) {
        if (k) out.push_back(',');
        out += parts[k];
      }
      out.push_back('}');
      return;
    }
    case VK::Ref:
      out += "ValueReference(name=";
      put_json(out, v->s);
      if (v->scope) out += v->scope->key;
      out.push_back(')');
      return;
  }
}

// `Universal(n).name`, nullptr for a number X.680 gives no type.
inline const char *universal_name(long n) {
  static const char *const names[] = {
      "END_OF_CONTENTS", "BOOLEAN",          "INTEGER",          "BIT_STRING",      "OCTET_STRING",
      "NULL",            "OBJECT_IDENTIFIER", "OBJECT_DESCRIPTOR", "EXTERNAL",        "REAL",
      "ENUMERATED",      "EMBEDDED_PDV",     "UTF8_STRING",      "RELATIVE_OID",    "TIME",
      nullptr,           "SEQUENCE",         "SET",              "NUMERIC_STRING",  "PRINTABLE_STRING",
      "TELETEX_STRING",  "VIDEOTEX_STRING",  "IA5_STRING",       "UTC_TIME",        "GENERALIZED_TIME",
      "GRAPHIC_STRING",  "VISIBLE_STRING",   "GENERAL_STRING",   "UNIVERSAL_STRING", "CHARACTER_STRING",
      "BMP_STRING",      "DATE",             "TIME_OF_DAY",      "DATE_TIME",       "DURATION",
      "OID_IRI",         "RELATIVE_OID_IRI"};
  return n >= 0 && n <= 36 ? names[n] : nullptr;
}

// --- constraints (constraints.py) ----------------------------------------------------------------------------------

// A constraint, by the class of `constraints.py` it is. Ext is an extensible one, Unmod an element kept as its text,
// Real the inner type constraint on REAL; and the elements whose value set nothing here evaluates (`Unevaluated`, as Unmod
// is one): OfType, the type constraint of an open type (X.680 51.6); Containing, a contents constraint inside an inner type
// constraint (X.682 11); WithComponent and WithComponents, the inner type constraints on a list (51.8.4) and on a type with
// components (51.8.5).
enum class CK : std::uint8_t {
  TypeRef, Single, Range, Size, From, Union, Inter, Ext, Except, Unmod, Real, OfType, Containing, WithComponent,
  WithComponents,
};

// A cell of an associated table: a type for a type field, a value for a value field, and for a value set field the
// constraint that is the set (X.681 13.1).
struct Cell {
  const struct Ty *ty = nullptr;
  const Val *val = nullptr;
  const struct Con *con = nullptr;
  std::string_view reference{};  // the type reference that an object writes the type as (schema.py's `Row.names`)
};

// A list that a type has in common with its copies. Under another tag, constraint or column a type still has the very
// components, items or numbers it had, and one type may be used any number of times: so what was told of the list
// (`Asn1Type.told`) is told once for all of them.
template <class T> class Common {
 public:
  explicit Common(Mem *m) : own_(m) {}
  V<T> &own() { return own_; }  // while the type is being made
  void set(V<T> &&list) {  // of a copy that has a list of its own, before anything is told of that
    of_ = nullptr;
    own_ = std::move(list);
  }
  void share(const Common &other) { of_ = &other.first(); }
  const V<T> &all() const { return first().own_; }
  const Obj *&told() const { return first().told_; }
  operator const V<T> &() const { return all(); }
  bool operator==(const Common &other) const { return all() == other.all(); }
  typename V<T>::const_iterator begin() const { return all().begin(); }
  typename V<T>::const_iterator end() const { return all().end(); }
  const T &operator[](std::size_t k) const { return all()[k]; }
  std::size_t size() const { return all().size(); }
  bool empty() const { return all().empty(); }

 private:
  const Common &first() const { return of_ ? *of_ : *this; }  // of the type it was copied from, which lasts as long
  V<T> own_;
  const Common *of_ = nullptr;
  mutable const Obj *told_ = nullptr;
};

struct AnyOf;
struct AnyCharacter;
struct Con : Obj {
  Con(CK kind, Mem *m) : k(kind), name(m), said(m), reference(m), column(m), parts(m), encoded_by(m), listed(m) {}
  CK k;
  S name;  // TypeRef: the type; Unmod: the text; OfType, Containing: which type, by the notation for it (`called`)
  S said;  // OfType, Containing: what the text of the constraint has for that type (`name`), and no part of its key
  S reference;  // OfType: the type reference that it is, its tags aside, which names a value of it in XER
  const Scope *scope = nullptr;                     // TypeRef, Unmod: what the dummies it names stand for
  // Unmod: whether it is what the objects of a set have in one field (`FromObjects`, X.681 15.7), the cells they have
  // there, and whether the set may gain more
  bool taken = false, open_ended = false;
  Common<Cell> column;
  const Val *value = nullptr;                       // Single
  const Val *lo = nullptr, *hi = nullptr;           // Range: nullptr is MIN / MAX
  bool lo_open = false, hi_open = false;
  bool general = false;                             // Unmod: one with a general constraint in it (X.680 51.8.3)
  const Con *inner = nullptr;                       // Size, From; WithComponent, nullptr for a user-defined one
  V<const Con *> parts;                             // Union, Inter
  const Con *root = nullptr, *additions = nullptr;  // Ext
  const Con *base = nullptr, *excluded = nullptr;   // Except: no base is ALL
  // Real: which of the mantissa, the base and the exponent the list names, and what constrains each (nullptr: nothing)
  bool names[3] = {false, false, false};
  const Con *of[3] = {nullptr, nullptr, nullptr};
  bool partial = false;                             // Real, WithComponents: whether the list begins with `...`
  // OfType, Containing: the type, nullptr for any; Containing: the arcs of the rules it names, where it names any
  const struct Ty *type = nullptr;
  bool has_encoded_by = false;
  V<S> encoded_by;
  // WithComponents: what the list names, in its order, each with the constraint on its value and its presence word, or
  // nothing
  struct Listed {
    std::string_view name, word;
    const Con *inner = nullptr;
  };
  V<Listed> listed;
  // What was worked out of it, once it was asked for (Python's cached properties): `any_of`, `letters_of`, `left_out`,
  // `characters_told`, `has_characters` and `real_bases`; -1 where it was not.
  mutable const AnyOf *any = nullptr;
  mutable const AnyCharacter *letters = nullptr;
  mutable const Obj *integers[2] = {nullptr, nullptr}, *alphabet = nullptr;  // `held`, and `alphabet`: each `Kept`
  mutable const Con *excluding = nullptr;
  mutable signed char excludes = -1, told = -1, characters = -1, bases = -1;
};
// `_kept`: what a constraint made of others leaves a value, by `work`, worked out once. It is asked of the constraint wherever
// that is a part, as it is of each that is written after it (X.680 50.11), and for each type that has it.
template <class T> struct Kept : Obj {
  explicit Kept(T of) : what(std::move(of)) {}
  T what;
};
template <class T, class Work> const T &kept(const Obj *&at, Pool &pool, Work &&work) {
  if (!at) at = pool.make<Kept<T>>(work());
  return static_cast<const Kept<T> *>(at)->what;
}
// `REAL_COMPONENTS`: the components of REAL's associated type, in order (X.680 21.5).
constexpr std::string_view kRealParts[3] = {"mantissa", "base", "exponent"};
inline bool closed_every(const Con *c) {  // `ValueRange(None, None)`: MIN..MAX
  return c->k == CK::Range && !c->lo && !c->hi && !c->lo_open && !c->hi_open;
}

inline void put_con(S &out, const Con *c);
// `_render`: a value as X.680 writes it, but an enumeration's item by the number it has and what an open type holds by its
// octets.
inline void put_render(S &out, const Val *v) {
  switch (v->k) {
    case VK::Ref: out += v->s; return;
    case VK::Str: put_string_value(out, v->s); return;
    case VK::Bool: out += v->b ? "TRUE" : "FALSE"; return;
    case VK::Real: put_real_notation(out, v->s); return;
    case VK::BitStr:
      out.push_back('\'');
      for (std::size_t at = 0; at < v->s.size() * 8 - static_cast<std::size_t>(v->unused); ++at)
        out.push_back(static_cast<unsigned char>(v->s[at / 8]) >> (7 - at % 8) & 1 ? '1' : '0');
      out += "'B";
      return;
    case VK::Bytes:
      out.push_back('\'');
      for (char c : v->s)
        for (int shift : {4, 0}) out.push_back("0123456789ABCDEF"[static_cast<unsigned char>(c) >> shift & 15]);
      out += "'H";
      return;
    case VK::Dict:
    case VK::List:
      out.push_back('{');
      for (std::size_t k = 0; k < v->items.size(); ++k) {
        if (k) out += ", ";
        if (v->k == VK::Dict) {
          out += v->keys[k];
          out.push_back(' ');
        }
        put_render(out, v->items[k]);
      }
      out.push_back('}');
      return;
    case VK::Tuple:  // an alternative of a CHOICE and its value
      out += v->items[0]->s;
      out += " : ";
      put_render(out, v->items[1]);
      return;
    case VK::Oid:
    case VK::RelOid:
      out.push_back('{');
      for (std::size_t k = 0; k < v->arcs.size(); ++k) {
        if (k) out.push_back(' ');
        out += v->arcs[k];
      }
      out.push_back('}');
      return;
    case VK::None:
    case VK::Int:
    case VK::Null: put_py_str(out, v); return;
  }
}
// `_inner`: a part's text without its one enclosing pair of parentheses, unless its kind is in `keep`, the ones that
// bind no tighter than the operator it is a part of (X.680 50.1). `ALL EXCEPT x` keeps them always.
constexpr unsigned kUnion = 1, kInter = 2, kExt = 4, kExcept = 8;
inline void put_con_inner(S &out, const Con *c, unsigned keep) {
  S text(out.get_allocator());
  put_con(text, c);
  bool kept = (c->k == CK::Union && (keep & kUnion)) || (c->k == CK::Inter && (keep & kInter)) ||
              (c->k == CK::Ext && (keep & kExt)) || (c->k == CK::Except && ((keep & kExcept) || !c->base));
  if (!kept && text.size() >= 2 && text.front() == '(' && text.back() == ')') out.append(text, 1, text.size() - 2);
  else out += text;
}
// `str(constraint)`.
inline void put_con(S &out, const Con *c) {
  switch (c->k) {
    case CK::TypeRef:
    case CK::Unmod:
      out.push_back('(');
      if (c->k == CK::TypeRef && names_null(c->name)) out += "INCLUDES ";
      out += c->name;
      out.push_back(')');
      return;
    case CK::Single:
      out.push_back('(');
      put_render(out, c->value);
      out.push_back(')');
      return;
    case CK::Range:
      out.push_back('(');
      if (c->lo) put_render(out, c->lo);
      else out += "MIN";
      if (c->lo_open) out.push_back('<');
      out += "..";
      if (c->hi_open) out.push_back('<');
      if (c->hi) put_render(out, c->hi);
      else out += "MAX";
      out.push_back(')');
      return;
    case CK::Size:
    case CK::From:
      out += c->k == CK::Size ? "(SIZE " : "(FROM ";
      put_con(out, c->inner);
      out.push_back(')');
      return;
    case CK::Union:
    case CK::Inter:
      out.push_back('(');
      for (std::size_t k = 0; k < c->parts.size(); ++k) {
        if (k) out += c->k == CK::Union ? " | " : " ^ ";
        put_con_inner(out, c->parts[k], c->k == CK::Union ? kUnion | kExt : kUnion | kInter | kExt);
      }
      out.push_back(')');
      return;
    case CK::Ext:
      out.push_back('(');
      put_con_inner(out, c->root, kExt);
      out += ", ...";
      if (c->additions) {
        out += ", ";
        put_con_inner(out, c->additions, kExt);
      }
      out.push_back(')');
      return;
    case CK::Except: {  // each side one Elements (X.680 50.5)
      constexpr unsigned element = kUnion | kInter | kExt | kExcept;
      out.push_back('(');
      if (c->base) put_con_inner(out, c->base, element);
      else out += "ALL";
      out += " EXCEPT ";
      put_con_inner(out, c->excluded, element);
      out.push_back(')');
      return;
    }
    case CK::Real: {
      out += "(WITH COMPONENTS {";
      if (c->partial) out += "...";
      bool first = !c->partial;
      for (int k = 0; k < 3; ++k) {
        if (!c->names[k]) continue;
        if (!first) out += ", ";
        first = false;
        out += kRealParts[k];
        if (!c->of[k]) continue;
        out.push_back(' ');
        put_con(out, c->of[k]);
      }
      out += "})";
      return;
    }
    case CK::OfType:
      out.push_back('(');
      out += c->said;
      out.push_back(')');
      return;
    case CK::Containing:
      out.push_back('(');
      if (c->type) {
        out += "CONTAINING ";
        out += c->said;
        if (c->has_encoded_by) out.push_back(' ');
      }
      if (c->has_encoded_by) {
        out += "ENCODED BY {";
        for (std::size_t k = 0; k < c->encoded_by.size(); ++k) {
          if (k) out.push_back(' ');
          out += c->encoded_by[k];
        }
        out.push_back('}');
      }
      out.push_back(')');
      return;
    case CK::WithComponent:
      out += "(WITH COMPONENT ";
      if (c->inner) put_con(out, c->inner);
      else out += "(CONSTRAINED BY {})";
      out.push_back(')');
      return;
    case CK::WithComponents: {
      out += "(WITH COMPONENTS {";
      if (c->partial) out += "...";
      bool first = !c->partial;
      for (const Con::Listed &one : c->listed) {
        if (!first) out += ", ";
        first = false;
        out += one.name;
        if (one.inner) {
          out.push_back(' ');
          put_con(out, one.inner);
        }
        if (one.word.empty()) continue;
        out.push_back(' ');
        out += one.word;
      }
      out += "})";
      return;
    }
  }
}
// `lower._key(constraint)`: the dataclass, field by field.
inline void put_con_key(S &out, const Con *c) {
  auto val = [&](const Val *v) {
    if (v) put_val_key(out, v);
    else out += "null";
  };
  auto con = [&](const Con *part) {
    if (part) put_con_key(out, part);
    else out += "null";
  };
  switch (c->k) {
    case CK::TypeRef:
    case CK::Unmod:
      out += c->k == CK::TypeRef ? "TypeReference(name=" : c->taken ? "FromObjects(text=" : "Unmodelled(text=";
      put_json(out, c->name);
      if (c->taken) {
        out += ",column=[";
        for (std::size_t k = 0; k < c->column.size(); ++k) {
          if (k) out.push_back(',');
          if (c->column[k].con) con(c->column[k].con);
          else val(c->column[k].val);
        }
        out += c->open_ended ? "],extensible=true" : "],extensible=false";
      }
      if (c->scope) out += c->scope->key;
      out.push_back(')');
      return;
    case CK::Single:
      out += "SingleValue(value=";
      val(c->value);
      out.push_back(')');
      return;
    case CK::Range:
      out += "ValueRange(lower=";
      val(c->lo);
      out += ",upper=";
      val(c->hi);
      out += ",lower_open=";
      out += c->lo_open ? "true" : "false";
      out += ",upper_open=";
      out += c->hi_open ? "true" : "false";
      out.push_back(')');
      return;
    case CK::Size:
    case CK::From:
      out += c->k == CK::Size ? "Size(inner=" : "PermittedAlphabet(inner=";
      con(c->inner);
      out.push_back(')');
      return;
    case CK::Union:
    case CK::Inter:
      out += c->k == CK::Union ? "Union(parts=[" : "Intersection(parts=[";
      for (std::size_t k = 0; k < c->parts.size(); ++k) {
        if (k) out.push_back(',');
        con(c->parts[k]);
      }
      out += "])";
      return;
    case CK::Ext:
      out += "Extensible(root=";
      con(c->root);
      out += ",additions=";
      con(c->additions);
      out.push_back(')');
      return;
    case CK::Except:
      out += "Except(base=";
      con(c->base);
      out += ",excluded=";
      con(c->excluded);
      out.push_back(')');
      return;
    case CK::Real: {
      out += "RealComponents(components=[";
      bool first = true;
      for (int k = 0; k < 3; ++k) {
        if (!c->names[k]) continue;
        out += first ? "[" : ",[";
        first = false;
        put_json(out, kRealParts[k]);
        out.push_back(',');
        con(c->of[k]);
        out.push_back(']');
      }
      out += c->partial ? "],partial=true)" : "],partial=false)";
      return;
    }
    case CK::OfType:
    case CK::Containing:  // the type itself is no part of it: what it is called says which one it is
      out += c->k == CK::OfType ? "OfType(called=" : "Containing(called=";
      put_json(out, c->name);
      if (c->k == CK::Containing) {
        out += ",encoded_by=";
        if (!c->has_encoded_by) out += "null";
        else {
          out.push_back('[');
          for (std::size_t k = 0; k < c->encoded_by.size(); ++k) {
            if (k) out.push_back(',');
            out += c->encoded_by[k];
          }
          out.push_back(']');
        }
      }
      out.push_back(')');
      return;
    case CK::WithComponent:
      out += "WithComponent(inner=";
      con(c->inner);
      out.push_back(')');
      return;
    case CK::WithComponents:
      out += "WithComponents(components=[";
      for (std::size_t k = 0; k < c->listed.size(); ++k) {
        const Con::Listed &one = c->listed[k];
        out += k ? ",[" : "[";
        put_json(out, one.name);
        out.push_back(',');
        con(one.inner);
        out.push_back(',');
        if (one.word.empty()) out += "null";
        else put_json(out, one.word);
        out.push_back(']');
      }
      out += c->partial ? "],partial=true)" : "],partial=false)";
      return;
  }
}
// `elements`: `use` of every element of the constraint, at any depth, each before those it is made of, in the order written,
// and as often as it is written out: the inner type constraint of a type is one with that of each type which contains it,
// twice in `WITH COMPONENTS {a (T), b (T)}`, and the front end bounds how much such a constraint stands for.
template <class Use> void elements(const Con *c, Use &&use) {
  if (!c) return;
  use(c);
  switch (c->k) {
    case CK::Union:
    case CK::Inter:
      for (const Con *part : c->parts) elements(part, use);
      return;
    case CK::Ext: elements(c->root, use), elements(c->additions, use); return;
    case CK::Except: elements(c->base, use), elements(c->excluded, use); return;
    case CK::Size:
    case CK::From:
    case CK::WithComponent: elements(c->inner, use); return;
    case CK::WithComponents:
      for (const Con::Listed &one : c->listed) elements(one.inner, use);
      return;
    default: return;
  }
}
// `types_in`: the types whose values the elements of the constraint hold, by type constraints and contents constraints.
inline void types_in(const Con *c, V<const struct Ty *> &out) {
  elements(c, [&](const Con *one) {
    if ((one->k == CK::OfType || one->k == CK::Containing) && one->type) out.push_back(one->type);
  });
}

// `f"{where}: constraint {constraint} {words}"`, as the schema's error.
[[noreturn]] inline void refuse_constraint(std::string_view where, const Con *c, std::string_view words, Mem *m) {
  S msg(where, m);
  msg += ": constraint ";
  put_con(msg, c);
  msg.push_back(' ');
  msg += words;
  throw asn1_error(m, std::move(msg));
}
[[noreturn]] inline void never_resolved(const Con *c, Mem *m) {
  S msg("contained subtype ", m);
  put_repr(msg, c->name);
  msg += " was never resolved";
  throw asn1_error(m, std::move(msg));
}

// --- sets of integers and of characters ---

// One closed run of integers (`Bounds`): each end an integer the run's pool or tree holds, nullptr for none.
struct Span {
  const S *lo = nullptr, *hi = nullptr;
};
// `Ranges`: a set of integers, its runs ascending and none touching the next; one of no ends is every integer.
using Ranges = V<Span>;

inline const S *pooled(S text, Pool &pool) { return &pool.make<KeyText>(text, pool.mem())->text; }
// `_either`: the runs of several sets, gathered in `r`, made one set.
inline void merge(Ranges &r, Mem *m) {
  std::sort(r.begin(), r.end(), [](const Span &a, const Span &b) {
    if (!a.lo || !b.lo) return !a.lo && b.lo;
    return big_cmp(*a.lo, *b.lo) < 0;
  });
  std::size_t kept = 0;
  for (std::size_t k = 0; k < r.size(); ++k) {
    Span next = r[k];
    Span *last = kept ? &r[kept - 1] : nullptr;
    if (last && (!last->hi || !next.lo || big_cmp(*next.lo, big_step(*last->hi, 1, m)) <= 0)) {
      if (last->hi && (!next.hi || big_cmp(*next.hi, *last->hi) > 0)) last->hi = next.hi;
      continue;
    }
    r[kept++] = next;
  }
  r.resize(kept);
}
// `_both`: the integers in `a` and in `b`.
inline Ranges both(const Ranges &a, const Ranges &b, Mem *m) {
  Ranges out(m);
  for (std::size_t i = 0, j = 0; i < a.size() && j < b.size();) {
    const Span &x = a[i], &y = b[j];
    Span met;
    met.lo = !x.lo ? y.lo : !y.lo ? x.lo : big_cmp(*x.lo, *y.lo) < 0 ? y.lo : x.lo;
    met.hi = !x.hi ? y.hi : !y.hi ? x.hi : big_cmp(*x.hi, *y.hi) > 0 ? y.hi : x.hi;
    if (!met.lo || !met.hi || big_cmp(*met.lo, *met.hi) <= 0) out.push_back(met);
    if (x.hi && (!y.hi || big_cmp(*x.hi, *y.hi) < 0)) ++i;
    else ++j;
  }
  return out;
}
// `_all`: what all of some sets have, by `meet`, half of them and the other half: one after another, a set of many runs
// would be gone through for each of the others.
template <class Set, class Meet> Set all_of(V<Set> &sets, std::size_t from, std::size_t to, Meet &&meet) {
  if (to - from == 1) return std::move(sets[from]);
  const std::size_t half = from + (to - from) / 2;
  Set first = all_of(sets, from, half, meet);
  return meet(std::move(first), all_of(sets, half, to, meet));
}
inline Ranges all_of(V<Ranges> &sets, Mem *m) {
  if (sets.empty()) {
    Ranges every(m);
    every.push_back(Span{});
    return every;
  }
  return all_of(sets, 0, sets.size(), [&](const Ranges &a, const Ranges &b) { return both(a, b, m); });
}
// `_hull`: the smallest run holding all of `r`; for the empty set 1..0, which holds nothing.
inline Span hull(const Ranges &r, Pool &pool) {
  if (!r.empty()) return Span{r.front().lo, r.back().hi};
  return Span{pooled(S("1", pool.mem()), pool), pooled(S("0", pool.mem()), pool)};
}
inline bool every(const Span &r) { return !r.lo && !r.hi; }

// `values()`, or `sizes()` when `size`: the integers the constraint leaves a value or its length, by what OER sees.
// An end is an integer here: each value in a constraint is one of the type it is on.
inline Ranges held(const Con *c, bool size, Pool &pool) {
  Mem *m = pool.mem();
  Ranges out(m);
  switch (c->k) {
    case CK::TypeRef: never_resolved(c, m);
    case CK::Single:
      if (size || c->value->k != VK::Int) break;
      out.push_back(Span{&c->value->s, &c->value->s});
      return out;
    case CK::Range: {
      if (size || (c->lo && c->lo->k == VK::Real) || (c->hi && c->hi->k == VK::Real)) break;
      Span r;
      if (c->lo) r.lo = c->lo_open ? pooled(big_step(c->lo->s, 1, m), pool) : &c->lo->s;
      if (c->hi) r.hi = c->hi_open ? pooled(big_step(c->hi->s, -1, m), pool) : &c->hi->s;
      if (!r.lo || !r.hi || big_cmp(*r.lo, *r.hi) <= 0) out.push_back(r);
      return out;
    }
    case CK::Size:
      if (!size) break;
      return held(c->inner, false, pool);
    case CK::Union:
      return Ranges(kept<Ranges>(c->integers[size], pool, [&] {
        for (const Con *p : c->parts) {
          Ranges one = held(p, size, pool);
          out.insert(out.end(), one.begin(), one.end());
        }
        merge(out, m);
        return std::move(out);
      }), m);
    case CK::Inter:
      return Ranges(kept<Ranges>(c->integers[size], pool, [&] {
        V<Ranges> sets(m);
        for (const Con *p : c->parts) sets.push_back(held(p, size, pool));
        return all_of(sets, m);
      }), m);
    case CK::Except:
      if (!c->base) break;
      return held(c->base, size, pool);
    default: break;
  }
  out.push_back(Span{});  // EVERY
  return out;
}
// `_without`: the integers in `a` and not in `b`.
inline Ranges without(const Ranges &a, const Ranges &b, Pool &pool) {
  Mem *m = pool.mem();
  Ranges gaps(m);
  Span gap;
  for (const Span &one : b) {
    if (one.lo) {
      gap.hi = pooled(big_step(*one.lo, -1, m), pool);
      gaps.push_back(gap);
    }
    if (!one.hi) return both(a, gaps, m);
    gap = Span{pooled(big_step(*one.hi, 1, m), pool), nullptr};
  }
  gaps.push_back(gap);
  return both(a, gaps, m);
}
// `_integers`: the integers an INTEGER's constraint holds, exactly, where `held` answers what an encoding sees. An
// extension marker holds everything a `later` version may add, else this version's root and additions.
inline Ranges integers(const Con *c, bool later, Pool &pool) {
  Mem *m = pool.mem();
  Ranges out(m);
  if (!c) {
    out.push_back(Span{});
    return out;
  }
  auto either = [&](const Con *part) {
    Ranges one = integers(part, later, pool);
    out.insert(out.end(), one.begin(), one.end());
  };
  switch (c->k) {
    case CK::Union:
      for (const Con *p : c->parts) either(p);
      merge(out, m);
      return out;
    case CK::Inter: {
      V<Ranges> sets(m);
      for (const Con *p : c->parts) sets.push_back(integers(p, later, pool));
      return all_of(sets, m);
    }
    case CK::Except: return without(integers(c->base, later, pool), integers(c->excluded, later, pool), pool);
    case CK::Ext:
      if (later) out.push_back(Span{});
      else either(c->root);
      if (!later && c->additions) either(c->additions);
      merge(out, m);
      return out;
    default: return held(c, false, pool);
  }
}

// --- a REAL and its constraints (X.680 21, 51.4, 51.8) ---

// `mag` times `by`, at most 2^30, in place.
inline void mag_mul(S &mag, std::uint32_t by) {
  std::uint64_t carry = 0;
  for (std::size_t k = mag.size(); k-- > 0;) {
    carry += static_cast<std::uint64_t>(mag[k] - '0') * by;
    mag[k] = static_cast<char>('0' + carry % 10);
    carry /= 10;
  }
  for (; carry; carry /= 10) mag.insert(mag.begin(), static_cast<char>('0' + carry % 10));
}
// `mag` times 2^count or 5^count, in place.
inline void mag_scale(S &mag, unsigned base, long long count) {
  const int step = base == 2 ? 29 : 12;
  for (; count > 0; count -= step) {
    std::uint32_t by = 1;
    for (long long k = 0; k < std::min<long long>(count, step); ++k) by *= base;
    mag_mul(mag, by);
  }
}

// `_place`: where a REAL is among the REALs, or just above (1) or below (-1) it, in the order of X.680 51.4.2's NOTE:
// `rank` 0 MINUS-INFINITY, 1 the numbers below zero, 2 minus zero, 3 zero, 4 the numbers above it, 5 PLUS-INFINITY and 6
// NOT-A-NUMBER. A number is its exact magnitude, `digits` times 10^`exponent`, or the first (-1) or last (1) of its
// rank, by `edge`.
struct RealPlace {
  int rank, edge = 0;
  S digits;
  long long exponent = 0;
  int side = 0;
};
inline RealPlace real_place(std::string_view key, int side, Mem *m) {
  RealPlace at{0, 0, S(m), 0, 0};
  RealParts r = real_parts(key);
  if (r.finite) {
    at.rank = r.neg ? 1 : 4;
    at.digits = r.mantissa;
    big_i64(r.exponent, at.exponent);
    if (r.base == 2 && at.exponent > 0) mag_scale(at.digits, 2, at.exponent), at.exponent = 0;
    else if (r.base == 2) mag_scale(at.digits, 5, -at.exponent);
    at.side = side;
    return at;
  }
  at.rank = (key == "-inf" ? 0 : key == "-0" ? 2 : key == "0" ? 3 : key == "inf" ? 5 : 6) + side;
  if (side && (at.rank == 1 || at.rank == 4)) at.edge = side > 0 ? -1 : 1;
  return at;
}
inline int real_place_cmp(const RealPlace &a, const RealPlace &b) {
  if (a.rank != b.rank) return a.rank < b.rank ? -1 : 1;
  if (a.rank != 1 && a.rank != 4) return 0;
  if (a.edge != b.edge) return a.edge < b.edge ? -1 : 1;
  int r = 0;
  if (!a.edge) {
    long long high = static_cast<long long>(a.digits.size()) + a.exponent;
    long long other = static_cast<long long>(b.digits.size()) + b.exponent;
    std::size_t shared = std::min(a.digits.size(), b.digits.size());
    r = high != other ? (high < other ? -1 : 1) : a.digits.compare(0, shared, b.digits, 0, shared);
    if (!r) r = (a.digits.find_first_not_of('0', shared) != S::npos) - (b.digits.find_first_not_of('0', shared) != S::npos);
    if (a.rank == 1) r = -r;
  }
  if (r) return r < 0 ? -1 : 1;
  return a.side != b.side ? (a.side < b.side ? -1 : 1) : 0;
}
struct RealEnds {
  RealPlace low, high;
  void hold(const Con *range, Mem *m) {
    auto real = [](const Val *end) { return end && end->k == VK::Real; };
    if (real(range->lo)) {
      RealPlace at = real_place(range->lo->s, range->lo_open ? 1 : 0, m);
      if (real_place_cmp(low, at) < 0) low = std::move(at);
    }
    if (real(range->hi)) {
      RealPlace at = real_place(range->hi->s, range->hi_open ? -1 : 0, m);
      if (real_place_cmp(at, high) < 0) high = std::move(at);
    }
  }
};
// `_real_ends()` of no range: MINUS-INFINITY, the least REAL value, and NOT-A-NUMBER, the greatest.
inline RealEnds all_reals(Mem *m) { return RealEnds{real_place("-inf", 0, m), real_place("nan", 0, m)}; }

// `_power`: with `least` x base^k growing in k, the least k that reaches `bound` (`up`), or the greatest that does not
// pass it. Both are magnitudes, `bound` no less than `least`.
inline long long real_power(std::string_view least, int base, std::string_view bound, bool up, Mem *m) {
  S at(least, m);
  long long k = 0;
  if (base == 10) {
    k = static_cast<long long>(bound.size() - at.size());
    at.append(static_cast<std::size_t>(k), '0');
    int r = big_cmp(at, bound);
    return up ? k + (r < 0) : k - (r > 0);
  }
  while (bound.size() > at.size() + 10) mag_mul(at, 1u << 29), k += 29;
  int r = big_cmp(at, bound);
  for (; r < 0; r = big_cmp(at, bound)) mag_double(at), ++k;
  return up || !r ? k : k - 1;
}
// `_spelled_within`: whether the REAL is M x B^E for some M, B and E of the three sets, no mantissa being 0. A number
// other than zero is M0 x B^E0 with M0 no multiple of B in one way, and every other spelling is M0 x B^k, E0 - k.
inline bool spelled_within(std::string_view key, const Ranges &mantissas, unsigned bases, const Ranges &exponents, Mem *m) {
  RealParts r = real_parts(key);
  if (!r.finite || !(bases & (r.base == 2 ? 1u : 2u))) return false;
  // An exponent past eighteen digits is past every one a value has, and stays on its side of each.
  constexpr long long far_off = 2'000'000'000'000'000'000;
  auto within = [](std::string_view n) {
    long long v = 0;
    return big_i64(n, v) ? v : big_neg(n) ? -far_off : far_off;
  };
  const long long exponent = within(r.exponent);
  for (const Span &run : mantissas) {
    // No run holds 0, so each is on one side of it: `near` is its end next to zero, and `far` the other.
    if (r.neg != (!run.lo || big_neg(*run.lo))) continue;
    const S *near = r.neg ? run.hi : run.lo, *far = r.neg ? run.lo : run.hi;
    if (far && big_cmp(big_mag(*far), r.mantissa) < 0) continue;
    std::string_view next = big_mag(*near);
    long long first = big_cmp(next, r.mantissa) <= 0 ? 0 : real_power(r.mantissa, r.base, next, true, m);
    for (const Span &power : exponents) {
      long long start = power.hi ? std::max(first, exponent - within(*power.hi)) : first;
      if (!far && !power.lo) return true;
      long long stop = far ? real_power(r.mantissa, r.base, big_mag(*far), false, m) : far_off * 2;
      if (power.lo) stop = std::min(stop, exponent - within(*power.lo));
      if (start <= stop) return true;
    }
  }
  return false;
}
// `RealComponents.spellings`: the mantissas without 0, the bases (1 for 2, 2 for 10) and the exponents.
struct Spellings {
  Ranges mantissas;
  unsigned bases = 0;
  Ranges exponents;
};
inline Spellings spellings(const Con *c, bool later, Pool &pool) {
  static const S zero("0");
  Ranges nothing(pool.mem());
  nothing.push_back(Span{&zero, &zero});
  Spellings out{without(integers(c->of[0], later, pool), nothing, pool), 0, integers(c->of[2], later, pool)};
  Ranges held = integers(c->of[1], later, pool);
  for (unsigned bit : {1u, 2u})
    for (const Span &run : held) {
      std::string_view base = bit == 1 ? "2" : "10";
      if ((!run.lo || big_cmp(*run.lo, base) <= 0) && (!run.hi || big_cmp(base, *run.hi) <= 0)) out.bases |= bit;
    }
  return out;
}
// `_bases_of` and `real_bases`: the bases a number of a REAL of `c` may have, by its value set.
inline unsigned real_bases(const Con *c, Pool &pool);
inline unsigned bases_of(const Con *c, Pool &pool) {
  unsigned bases = c->k == CK::Union ? 0 : 3;
  switch (c->k) {
    case CK::Real: return spellings(c, false, pool).bases;
    case CK::Single: {
      if (c->value->k != VK::Real) return 3;
      RealParts r = real_parts(c->value->s);
      return !r.finite ? 0 : r.base == 2 ? 1 : 2;
    }
    case CK::Union:
      for (const Con *p : c->parts) bases |= real_bases(p, pool);
      return bases;
    case CK::Inter:
      for (const Con *p : c->parts) bases &= real_bases(p, pool);
      return bases;
    case CK::Except: return real_bases(c->base, pool);
    case CK::Ext: return real_bases(c->root, pool) | (c->additions ? real_bases(c->additions, pool) : 0);
    default: return 3;
  }
}
inline unsigned real_bases(const Con *c, Pool &pool) {
  if (!c) return 3;
  if (c->bases < 0) c->bases = static_cast<signed char>(bases_of(c, pool));
  return static_cast<unsigned>(c->bases);
}

// A set of characters, as sorted disjoint closed intervals (`frozenset[str]`, which may hold a million of them).
struct Alpha {
  explicit Alpha(Mem *m) : iv(m) {}
  Alpha(const Alpha &of, Mem *m) : has(of.has), iv(of.iv, m) {}
  bool has = false;  // None when false
  V<std::pair<char32_t, char32_t>> iv;
};
inline void alpha_norm(Alpha &a) {
  std::sort(a.iv.begin(), a.iv.end());
  std::size_t w = 0;
  for (std::size_t r = 0; r < a.iv.size(); ++r) {
    if (w && a.iv[r].first <= a.iv[w - 1].second + 1) a.iv[w - 1].second = std::max(a.iv[w - 1].second, a.iv[r].second);
    else a.iv[w++] = a.iv[r];
  }
  a.iv.resize(w);
}
inline void alpha_and(Alpha &acc, const Alpha &b) {
  V<std::pair<char32_t, char32_t>> out(acc.iv.get_allocator());
  std::size_t i = 0, j = 0;
  while (i < acc.iv.size() && j < b.iv.size()) {
    char32_t lo = std::max(acc.iv[i].first, b.iv[j].first), hi = std::min(acc.iv[i].second, b.iv[j].second);
    if (lo <= hi) out.push_back({lo, hi});
    if (acc.iv[i].second < b.iv[j].second) ++i;
    else ++j;
  }
  acc.iv = std::move(out);
}
inline bool alpha_has(const Alpha &a, char32_t c) {
  const auto after = std::upper_bound(a.iv.begin(), a.iv.end(), c, [](char32_t ch, const auto &run) { return ch < run.first; });
  return after != a.iv.begin() && c <= std::prev(after)->second;
}
// The characters every part of `c` has a set of and is in one of (`Union`), or in every set the parts have (`Inter`).
using AlphaOf = Alpha (*)(const Con *, Pool &);
inline Alpha alpha_either(const Con *c, AlphaOf of, Pool &pool) {
  Alpha out(pool.mem());
  out.has = true;
  for (const Con *p : c->parts) {
    Alpha a = of(p, pool);
    out.has = out.has && a.has;
    out.iv.insert(out.iv.end(), a.iv.begin(), a.iv.end());
  }
  alpha_norm(out);
  return out;
}
inline Alpha alpha_both(const Con *c, AlphaOf of, Pool &pool) {
  V<Alpha> sets(pool.mem());
  for (const Con *p : c->parts)
    if (Alpha a = of(p, pool); a.has) sets.push_back(std::move(a));
  if (sets.empty()) return Alpha(pool.mem());
  return all_of(sets, 0, sets.size(), [](Alpha a, const Alpha &b) {
    alpha_and(a, b);
    return a;
  });
}
// `_marked`: whether an extension marker is anywhere in the constraint but behind an EXCEPT, and there too if `behind` is
// asked for.
inline bool marked(const Con *c, bool behind = false) {
  if (!c) return false;
  switch (c->k) {
    case CK::Ext: return true;
    case CK::Union:
    case CK::Inter:
      for (const Con *p : c->parts)
        if (marked(p, behind)) return true;
      return false;
    case CK::Except: return marked(c->base, behind) || (behind && marked(c->excluded, behind));
    case CK::Size:
    case CK::From: return marked(c->inner, behind);
    default: return false;
  }
}
// `_alphabet_of`: the characters a constraint admits, when it is written as characters.
inline Alpha alphabet_of(const Con *c, Pool &pool) {
  Mem *m = pool.mem();
  Alpha out(m);
  switch (c->k) {
    case CK::Single: {
      if (c->value->k != VK::Str) return out;
      out.has = true;
      std::string_view s = c->value->s;
      for (std::size_t i = 0; i < s.size();) {
        char32_t cp = next_cp(s, i);
        out.iv.push_back({cp, cp});
      }
      alpha_norm(out);
      return out;
    }
    case CK::From: return alphabet_of(c->inner, pool);
    case CK::Range: {
      const Val *lo = c->lo, *hi = c->hi;
      if (closed_every(c)) return out;  // every character the parent type has
      if (!lo || !hi)
        throw asn1_error(m, S("MIN or MAX in a permitted alphabet is the parent type's first or last character (X.680 "
                              "51.4.4), and the type was never asked for it (`closed_ends`)", m));
      if (lo->k != VK::Str || hi->k != VK::Str || cp_count(lo->s) != 1 || cp_count(hi->s) != 1) return out;
      std::size_t i = 0, j = 0;
      long start = static_cast<long>(next_cp(lo->s, i)) + (c->lo_open ? 1 : 0);
      long stop = static_cast<long>(next_cp(hi->s, j)) - (c->hi_open ? 1 : 0);
      out.has = true;
      if (start <= stop) out.iv.push_back({static_cast<char32_t>(start), static_cast<char32_t>(stop)});
      return out;
    }
    case CK::Union: return alpha_either(c, alphabet_of, pool);
    case CK::Inter:
      for (const Con *p : c->parts)
        if (marked(p)) return out;  // an intersection with an extensible part is extensible: not visible
      return alpha_both(c, alphabet_of, pool);
    case CK::Except:
      if (!c->base) return out;
      return alphabet_of(c->base, pool);
    default: return out;
  }
}
// `constraint.alphabet()`.
inline Alpha alphabet(const Con *c, Pool &pool) {
  switch (c->k) {
    case CK::From:
    case CK::Union:
    case CK::Inter:
      return Alpha(kept<Alpha>(c->alphabet, pool, [&] {
        return c->k == CK::From    ? alphabet_of(c->inner, pool)
               : c->k == CK::Union ? alpha_either(c, alphabet, pool)
                                   : alpha_both(c, alphabet, pool);
      }), pool.mem());
    case CK::Except:
      if (c->base) return alphabet(c->base, pool);
      break;
    default: break;
  }
  return Alpha(pool.mem());
}

// --- the restricted character string types (values.py) ---

// `is_restricted_string`: whether UNIVERSAL `n` is one (X.680 41), ObjectDescriptor's GraphicString among them.
inline bool is_restricted_string(int n) {
  return n == 7 || n == 12 || (n >= 18 && n <= 22) || (n >= 25 && n <= 28) || n == 30;
}
// `char_admitted`, as the set of the type's characters.
inline Alpha type_characters(int universal, Mem *m) {
  Alpha a(m);
  a.has = true;
  auto add = [&](char32_t lo, char32_t hi) { a.iv.push_back({lo, hi}); };
  switch (universal) {
    case 18: add(' ', ' '), add('0', '9'); break;
    case 19:
      add(' ', ' '), add('\'', ')'), add('+', ':'), add('=', '='), add('?', '?'), add('A', 'Z'), add('a', 'z');
      break;
    case 22: add(0, 0x7F); break;
    case 26: add(' ', '~'); break;
    case 30: add(0, 0xD7FF), add(0xE000, 0xFFFD); break;  // every cell of the plane but its last two (X.680 41.15)
    default: add(0, 0xD7FF), add(0xE000, 0x10FFFF); break;
  }
  return a;
}
// `first_and_last`: what MIN and MAX are in the type's permitted alphabet (X.680 51.4.4); no last for a
// UniversalString, whose last of 2^32 character values no character here has.
struct CharEnds {
  char32_t first, last;
  bool has_last = true;
};
inline CharEnds first_and_last(int universal) {
  switch (universal) {
    case 18: return {' ', '9'};
    case 19: return {' ', 'z'};
    case 26: return {' ', '~'};
    case 22: return {0, 0x7F};
    case 30: return {0, 0xFFFD};
    case 28: return {0, 0, false};
    default: return {0, 0x10FFFF};
  }
}
// `type_alphabet`: the characters string type `universal` keeps under a constraint (X.691 10.3.12).
inline Alpha type_alphabet(int universal, const Con *c, Pool &pool) {
  Alpha a = alphabet(c, pool);
  if (a.has) alpha_and(a, type_characters(universal, pool.mem()));
  return a;
}
inline const Val *char_val(char32_t c, Pool &pool) {
  Val *v = pool.make<Val>(VK::Str, pool.mem());
  put_utf8(v->s, c);
  return v;
}
// `BY_CHARACTERS`: the string types whose characters X.680 relates (Annex B), fewest first, each one's among the next
// one's. A range in a FROM is one of the characters of these types alone (Table 11).
inline constexpr int kByCharacters[] = {18, 19, 26, 22, 30, 28, 12};
// Where a type stands among them, and their number for one that does not.
inline int by_characters(int universal) {
  return static_cast<int>(std::find(std::begin(kByCharacters), std::end(kByCharacters), universal) -
                          std::begin(kByCharacters));
}
// `contained_characters`: the elements of a FROM that keep what string type `contained` shares with `parent`, or
// nullptr for a type whose characters nothing here relates to another's.
inline const Con *contained_characters(int parent, int contained, Pool &pool) {
  Mem *m = pool.mem();
  constexpr int count = static_cast<int>(std::size(kByCharacters));
  int own = by_characters(contained), other = by_characters(parent);
  if (parent != contained && own == count) return nullptr;
  Con *n = pool.make<Con>(CK::Range, m);
  if (parent == contained || own >= count - 2 || other < own) return n;  // every one
  if (own < 2) {
    Val *all = pool.make<Val>(VK::Str, m);
    for (const auto &[lo, hi] : type_characters(contained, m).iv)
      for (char32_t c = lo; c <= hi; ++c) put_utf8(all->s, c);
    n = pool.make<Con>(CK::Single, m);
    n->value = all;
    return n;
  }
  CharEnds ends = first_and_last(contained);
  n->lo = char_val(ends.first, pool);
  n->hi = char_val(ends.last, pool);
  return n;
}

// --- what a constraint is, and what it does to the one before it ---

// `_one_character`: whether every string a FROM's element set writes has one character, so its strings are its characters.
inline bool characters_told(const Con *c, Pool &pool);
inline bool permits(const Con *c, std::string_view n, Pool &pool);
inline bool one_character(const Con *c, Pool &pool) {
  if (!c) return false;
  if (c->k == CK::Single) return c->value->k == VK::Str && cp_count(c->value->s) == 1;
  if (c->k == CK::Union || c->k == CK::Inter)
    return std::all_of(c->parts.begin(), c->parts.end(), [&](const Con *p) { return one_character(p, pool); });
  if (c->k == CK::Except) return characters_told(c, pool);
  return c->k == CK::Range && c->lo && c->lo->k == VK::Str;
}
// Whether a SIZE of `c` has the size 1 in this version of a type, by its root or its additions.
inline bool has_size_one(const Con *c, Pool &pool) {
  if (c->k != CK::Ext) return permits(c, "1", pool);
  return has_size_one(c->root, pool) || (c->additions && has_size_one(c->additions, pool));
}
// `_characters_told`: whether `character_admitted` has an answer for each character.
inline bool characters_told(const Con *c, Pool &pool) {
  if (!c) return true;
  auto each = [&](const Con *p) { return characters_told(p, pool); };
  // each part holds each of its characters as a string of one character too (`_by_characters`)
  auto by_characters = [&](const Con *p) {
    if (one_character(p, pool)) return true;
    if (p->k == CK::Size) return has_size_one(p->inner, pool);
    return p->k != CK::Single && p->k != CK::Union && each(p);
  };
  switch (c->k) {
    case CK::Except:
      if (c->told < 0) c->told = one_character(c->base, pool) && one_character(c->excluded, pool);
      return c->told;
    case CK::Inter:
      if (c->told < 0) c->told = std::all_of(c->parts.begin(), c->parts.end(), by_characters);
      return c->told;
    case CK::Union: return std::all_of(c->parts.begin(), c->parts.end(), each);
    case CK::Ext: return each(c->root) && each(c->additions);
    case CK::From: return each(c->inner);
    default: return true;
  }
}
// `is_modelled`: whether every element of the constraint is one the model evaluates.
inline bool is_modelled(const Con *c, Pool &pool) {
  if (!c) return true;
  switch (c->k) {
    case CK::Unmod:
    case CK::OfType:
    case CK::Containing:
    case CK::WithComponent:
    case CK::WithComponents: return false;
    case CK::Size: return is_modelled(c->inner, pool);
    case CK::From: return is_modelled(c->inner, pool) && characters_told(c->inner, pool);
    case CK::Union:
    case CK::Inter:
      for (const Con *p : c->parts)
        if (!is_modelled(p, pool)) return false;
      return true;
    case CK::Ext: return is_modelled(c->root, pool) && is_modelled(c->additions, pool);
    case CK::Except: return is_modelled(c->base, pool) && is_modelled(c->excluded, pool);
    default: return true;
  }
}
// `_AnyCharacter`: the characters that some elements write, whatever union they are in, and those of the elements that are
// left to be asked, `others`.
struct AnyCharacter : Obj {
  AnyCharacter(const Con *c, Mem *m) : written(m), others(m) {
    V<const Con *> waiting(m);
    waiting.push_back(c);
    while (!waiting.empty()) {
      const Con *part = waiting.back();
      waiting.pop_back();
      switch (part->k) {
        case CK::Union: waiting.insert(waiting.end(), part->parts.begin(), part->parts.end()); break;
        case CK::Ext:
          waiting.push_back(part->root);
          if (part->additions) waiting.push_back(part->additions);
          break;
        case CK::From: waiting.push_back(part->inner); break;  // what a contained subtype has
        case CK::Single:
          for (std::size_t i = 0; part->value->k == VK::Str && i < part->value->s.size();) {
            const char32_t ch = next_cp(part->value->s, i);
            written.iv.push_back({ch, ch});
          }
          break;
        case CK::Range: add(part); break;
        default: others.push_back(part);
      }
    }
    alpha_norm(written);
  }
  void add(const Con *range) {
    if (!range->lo && !range->hi) {  // every value of the parent type
      written.iv.push_back({0, 0x10FFFF});
      return;
    }
    for (const Val *end : {range->lo, range->hi})
      if (!end || end->k != VK::Str || cp_count(end->s) != 1) return;
    std::size_t i = 0, j = 0;
    const char32_t low = next_cp(range->lo->s, i) + range->lo_open, high = next_cp(range->hi->s, j);
    if (high < low || (range->hi_open && high == low)) return;
    written.iv.push_back({low, high - range->hi_open});
  }
  Alpha written;
  V<const Con *> others;
};
// `character_admitted`: whether a FROM of `c` leaves a string the character `ch`: 1, 0, or -1 where that turns on what is not
// evaluated (X.680 51.7).
inline int character_admitted(const Con *c, char32_t ch, Pool &pool) {
  // what the parts say: `sure` where one of them does, else -1 where one has no answer, else the other
  auto of_parts = [&](const V<const Con *> &parts, int sure) {
    int answer = !sure;
    for (const Con *p : parts) {
      int said = character_admitted(p, ch, pool);
      if (said == sure) return sure;
      if (said < 0) answer = -1;
    }
    return answer;
  };
  switch (c->k) {
    case CK::Single:
    case CK::Range:
    case CK::Union:
    case CK::Ext:
    case CK::From:
      if (!c->letters) c->letters = pool.make<AnyCharacter>(c, pool.mem());
      return alpha_has(c->letters->written, ch) ? 1 : of_parts(c->letters->others, 1);
    case CK::Inter: {
      int left = of_parts(c->parts, 0);
      return left == 1 && !characters_told(c, pool) ? -1 : left;
    }
    case CK::Except: {
      int base = c->base ? character_admitted(c->base, ch, pool) : 1, excluded = character_admitted(c->excluded, ch, pool);
      if (excluded == 1 && !characters_told(c, pool)) excluded = -1;
      if (!base || excluded == 1) return 0;
      return base < 0 || excluded < 0 ? -1 : 1;
    }
    case CK::Size:  // `_has_characters`: whether one of the sizes is that of a string with a character
      if (c->characters < 0) {
        const Ranges sizes = integers(c->inner, false, pool);
        c->characters = std::any_of(sizes.begin(), sizes.end(), [](const Span &s) { return !s.hi || big_cmp(*s.hi, "0") > 0; });
      }
      return c->characters;
    default: return -1;
  }
}
// `without_extension` (X.680 50.11).
inline const Con *without_extension(const Con *c, Pool &pool) {
  if (!marked(c, true)) return c;
  if (c->k == CK::Ext) return without_extension(c->root, pool);
  Con *n = pool.make<Con>(c->k, pool.mem());
  switch (c->k) {
    case CK::Inter:
    case CK::Union:
      for (const Con *p : c->parts) n->parts.push_back(without_extension(p, pool));
      return n;
    case CK::Size:
    case CK::From: n->inner = without_extension(c->inner, pool); return n;
    case CK::Except:
      n->base = without_extension(c->base, pool);
      n->excluded = without_extension(c->excluded, pool);
      return n;
    default: return c;
  }
}
// `value == n` for the integer `n`: Python's equality, by which a BOOLEAN and a REAL equal the integer they are.
inline bool equals_integer(const Val *v, std::string_view n, Mem *m) {
  if (v->k == VK::Int) return v->s == n;
  if (v->k == VK::Bool) return n == (v->b ? "1" : "0");
  if (v->k != VK::Real) return false;
  if (v->s == "0" || v->s == "-0") return n == "0";
  RealParts r = real_parts(v->s);
  long long exponent = 0;
  std::string_view mag = big_mag(n);
  if (!r.finite || r.neg != big_neg(n) || !big_i64(r.exponent, exponent) || exponent < 0) return false;
  if (r.base == 10) {
    if (static_cast<unsigned long long>(exponent) != static_cast<unsigned long long>(mag.size()) - r.mantissa.size() ||
        mag.substr(0, r.mantissa.size()) != r.mantissa)
      return false;
    return mag.find_first_not_of('0', r.mantissa.size()) == std::string_view::npos;
  }
  S whole(r.mantissa, m);
  for (long long k = 0; k < exponent; ++k) mag_double(whole);  // at most 971 doublings: a binary64's exponent
  return mag == whole;
}
// `Except._left_out`: what is excluded, nullptr where the model does not evaluate it.
inline const Con *left_out(const Con *c, Pool &pool) {
  if (c->excludes < 0) {
    c->excluding = without_extension(c->excluded, pool);
    c->excludes = is_modelled(c->excluding, pool);
  }
  return c->excludes ? c->excluding : nullptr;
}
// `_AnyOf`: what a union, or a column taken from objects, has to look a value up in: the single values and the ranges, in
// whatever union or column they are, and the parts that are left to be asked, `others`.
struct AnyOf : Obj {
  AnyOf(const Con *c, Pool &pool);
  // Each has its table once it is asked: the integers of them, the REALs, and the keys of the values of any other type.
  bool has_integer(std::string_view n, Pool &pool) const {
    if (!integers_) {
      integers_.emplace(pool.mem());
      for (const Val *v : singles)
        if (v->k == VK::Int) integers_->push_back(Span{&v->s, &v->s});
        else if (v->k == VK::Bool || v->k == VK::Real) alike_.push_back(v);
      for (const Con *range : ranges) {
        const Ranges one = held(range, false, pool);
        integers_->insert(integers_->end(), one.begin(), one.end());
      }
      merge(*integers_, pool.mem());
    }
    const auto after = std::upper_bound(integers_->begin(), integers_->end(), n, [](std::string_view value, const Span &run) {
      return run.lo && big_cmp(value, *run.lo) < 0;
    });
    if (after != integers_->begin() && (!std::prev(after)->hi || big_cmp(n, *std::prev(after)->hi) <= 0)) return true;
    return std::any_of(alike_.begin(), alike_.end(), [&](const Val *v) { return equals_integer(v, n, pool.mem()); });
  }
  bool has_real(std::string_view key, Mem *m) const {
    if (!reals_) {
      reals_.emplace(m);
      for (const Val *v : singles)
        if (v->k == VK::Real) reals_->insert(v->s);
      V<RealEnds> all(m);
      for (const Con *range : ranges) {
        all.push_back(all_reals(m));
        all.back().hold(range, m);
      }
      std::sort(all.begin(), all.end(), [](const RealEnds &a, const RealEnds &b) { return real_place_cmp(a.low, b.low) < 0; });
      for (RealEnds &run : all) {
        if (!runs_.empty() && real_place_cmp(run.low, runs_.back().high) <= 0) {
          if (real_place_cmp(runs_.back().high, run.high) < 0) runs_.back().high = std::move(run.high);
        } else if (real_place_cmp(run.low, run.high) <= 0) {
          runs_.push_back(std::move(run));
        }
      }
    }
    if (reals_->count(key)) return true;
    const RealPlace at = real_place(key, 0, m);
    const auto after = std::upper_bound(runs_.begin(), runs_.end(), at,
                                        [](const RealPlace &p, const RealEnds &run) { return real_place_cmp(p, run.low) < 0; });
    return after != runs_.begin() && real_place_cmp(at, std::prev(after)->high) <= 0;
  }
  bool has_other(const Val *v, Pool &pool) const {
    Mem *m = pool.mem();
    if (!keys_) {
      keys_.emplace(m);
      for (const Val *one : singles) {
        S key(m);
        put_val_key(key, one);
        keys_->insert(*pooled(std::move(key), pool));
      }
    }
    S key(m);
    put_val_key(key, v);
    return keys_->count(key) != 0;
  }
  bool every = false;
  long long look_ups = 1;  // `Constraint.look_ups`
  V<const Val *> singles;
  V<const Con *> ranges, others;

 private:
  mutable std::optional<Ranges> integers_;
  mutable std::optional<std::pmr::unordered_set<std::string_view>> reals_, keys_;
  mutable V<RealEnds> runs_;
  mutable V<const Val *> alike_;  // no integers, of which one may equal an integer all the same
};
inline const AnyOf &any_of(const Con *c, Pool &pool) {
  if (!c->any) c->any = pool.make<AnyOf>(c, pool);
  return *c->any;
}
// `Constraint.look_ups`: how many times something is looked up at most to say whether one value is permitted, or one
// character: once for all the single values and the ranges of a union, and as often for each of the other parts it has, or
// that an intersection or an exclusion has.
inline long long look_ups(const Con *c, Pool &pool) {
  long long count = 0;
  switch (c->k) {
    case CK::Union: return any_of(c, pool).look_ups;
    case CK::Unmod: return c->taken ? any_of(c, pool).look_ups : 1;
    case CK::Inter:
      for (const Con *part : c->parts) count += look_ups(part, pool);
      return count;
    case CK::Except: {
      const Con *excluded = left_out(c, pool);
      return (c->base ? look_ups(c->base, pool) : 0) + (excluded ? look_ups(excluded, pool) : 0);
    }
    case CK::Size:
    case CK::From: return look_ups(c->inner, pool);
    default: return 1;
  }
}
inline AnyOf::AnyOf(const Con *c, Pool &pool)
    : singles(pool.mem()), ranges(pool.mem()), others(pool.mem()), runs_(pool.mem()), alike_(pool.mem()) {
  V<const Con *> waiting(pool.mem());
  waiting.push_back(c);
  while (!waiting.empty()) {
    const Con *part = waiting.back();
    waiting.pop_back();
    if (part->k == CK::Union) {
      waiting.insert(waiting.end(), part->parts.begin(), part->parts.end());
    } else if (part->k == CK::Unmod && part->taken && !part->open_ended) {
      for (const Cell &cell : part->column)
        if (cell.con) waiting.push_back(cell.con);
        else singles.push_back(cell.val);
    } else if (part->k == CK::Ext || (part->k == CK::Unmod && part->taken)) {
      every = true;  // by `Extensible.permits`; or there may be more objects
    } else if (part->k == CK::Single) {
      singles.push_back(part->value);
    } else if (part->k == CK::Range) {
      every = every || closed_every(part);
      ranges.push_back(part);
    } else {
      others.push_back(part);
      look_ups += asn1_lower::look_ups(part, pool);
    }
  }
}
// Whether a value is permitted by what a union or a column has: `found` among the single values and the ranges, or `one` of
// the others.
template <class Found, class One> bool admits(const Con *c, Found &&found, One &&one, Pool &pool) {
  if (c->k == CK::Unmod && !c->taken) return true;  // any other element that nothing here evaluates admits every value
  const AnyOf &any = any_of(c, pool);
  return any.every || found(any) || std::any_of(any.others.begin(), any.others.end(), one);
}
// `permits(value)`, for the REAL `key`.
inline bool permits_real(const Con *c, std::string_view key, Pool &pool) {
  Mem *m = pool.mem();
  auto one = [&](const Con *p) { return permits_real(p, key, pool); };
  switch (c->k) {
    case CK::TypeRef: never_resolved(c, m);
    case CK::Single: return c->value->k == VK::Real && c->value->s == key;
    case CK::Range: return any_of(c, pool).has_real(key, m);  // its ends are worked out once
    case CK::Inter: return std::all_of(c->parts.begin(), c->parts.end(), one);
    case CK::Except: return (!c->base || one(c->base)) && (!left_out(c, pool) || !one(left_out(c, pool)));
    case CK::Real: {
      Spellings by = spellings(c, true, pool);
      return spelled_within(key, by.mantissas, by.bases, by.exponents, m);
    }
    case CK::Size:
    case CK::From: return false;  // a REAL has no length and no characters
    case CK::Union:
    case CK::Unmod: return admits(c, [&](const AnyOf &any) { return any.has_real(key, m); }, one, pool);
    default: return true;
  }
}
// `_no_real`: whether the constraint provably holds no REAL: a range with nothing between its ends, a component list no
// number meets, or values and ranges with nothing in common.
inline bool no_real(const Con *c, Pool &pool) {
  if (c->k == CK::Real) {
    Spellings by = spellings(c, true, pool);
    return by.mantissas.empty() || !by.bases || by.exponents.empty();
  }
  V<const Con *> parts(pool.mem());
  if (c->k == CK::Inter) parts.assign(c->parts.begin(), c->parts.end());
  else parts.push_back(c);
  for (const Con *p : parts)
    if (p->k == CK::Single && p->value->k == VK::Real)
      return !std::all_of(parts.begin(), parts.end(),
                          [&](const Con *other) { return permits_real(other, p->value->s, pool); });
  RealEnds ends = all_reals(pool.mem());
  for (const Con *p : parts)
    if (p->k == CK::Range) ends.hold(p, pool.mem());
  return real_place_cmp(ends.low, ends.high) > 0;
}
// `_no_character`: whether a permitted alphabet leaves a string no character, of the type `universal` where one is given.
inline bool no_character(const Con *c, Pool &pool, int universal) {
  Alpha letters = universal < 0 ? alphabet(c, pool) : type_alphabet(universal, c, pool);
  return letters.has && letters.iv.empty();
}
// `is_unsatisfiable`: the value set is provably empty.
inline bool unsatisfiable(const Con *c, Pool &pool, int universal = -1) {
  if (!c || c->k == CK::Ext) return false;
  if (held(c, false, pool).empty()) return true;
  Ranges lengths = held(c, true, pool);
  if (lengths.empty() || no_real(c, pool)) return true;
  if (no_character(c, pool, universal) && std::none_of(lengths.begin(), lengths.end(), [](const Span &s) {
        return (!s.lo || big_cmp(*s.lo, "0") <= 0) && (!s.hi || big_cmp(*s.hi, "0") >= 0);  // the empty string
      }))
    return true;
  if (c->k == CK::Inter)
    for (const Con *p : c->parts)
      if (unsatisfiable(p, pool)) return true;
  return c->k == CK::Except && unsatisfiable(c->base, pool);
}
// `references`: every value the constraint names rather than states, in the order written.
inline void references(const Con *c, V<const S *> &out) {
  if (!c) return;
  switch (c->k) {
    case CK::TypeRef: out.push_back(&c->name); return;
    case CK::Single:
      if (c->value->k == VK::Ref) out.push_back(&c->value->s);
      return;
    case CK::Range:
      if (c->lo && c->lo->k == VK::Ref) out.push_back(&c->lo->s);
      if (c->hi && c->hi->k == VK::Ref) out.push_back(&c->hi->s);
      return;
    case CK::Size:
    case CK::From: references(c->inner, out); return;
    case CK::Union:
    case CK::Inter:
      for (const Con *p : c->parts) references(p, out);
      return;
    case CK::Ext:
      references(c->root, out);
      references(c->additions, out);
      return;
    case CK::Except:
      references(c->base, out);
      references(c->excluded, out);
      return;
    default: return;  // text, whatever it names, or read with every name in it resolved
  }
}
// `serial`: the one constraint a type ends with after these are applied to it one after another, of which the last
// alone can make it extensible; nullptr stands for one that restricts no value set, and for none at all.
inline const Con *serial(std::initializer_list<const Con *> before, const V<const Con *> &applied,
                         std::initializer_list<const Con *> after, Pool &pool) {
  Con *all = pool.make<Con>(CK::Inter, pool.mem());
  std::size_t left = before.size() + applied.size() + after.size();
  auto take = [&](const Con *c) {
    --left;
    if (c) all->parts.push_back(left ? without_extension(c, pool) : c);
  };
  for (const Con *c : before) take(c);
  for (const Con *c : applied) take(c);
  for (const Con *c : after) take(c);
  if (all->parts.empty()) return nullptr;
  return all->parts.size() == 1 ? all->parts[0] : all;
}

// --- the values a constraint writes, and its ends ---

// Where in a constraint a value stands: bounding a value, a length, or a permitted alphabet.
enum class Place : std::uint8_t { Value, Size, Alphabet };

// `constraints.written`: every value a constraint writes, in its root and its additions: each single value, and each
// end of a range but MIN and MAX. What a SIZE or a FROM within it writes is not its own.
inline void written(const Con *c, V<const Val *> &out) {
  if (!c) return;
  switch (c->k) {
    case CK::Single: out.push_back(c->value); return;
    case CK::Range:
      for (const Val *end : {c->lo, c->hi})
        if (end) out.push_back(end);
      return;
    case CK::Union:
    case CK::Inter:
      for (const Con *part : c->parts) written(part, out);
      return;
    case CK::Ext: written(c->root, out), written(c->additions, out); return;
    case CK::Except: written(c->base, out), written(c->excluded, out); return;
    default: return;
  }
}
// `_named`: every integer the constraint writes, in its root and its additions.
inline void named_integers(const Con *c, V<const S *> &out) {
  V<const Val *> all(out.get_allocator());
  written(c, all);
  for (const Val *v : all)
    if (v->k == VK::Int) out.push_back(&v->s);
}
// `permits(n)`, for an integer in decimal.
inline bool permits(const Con *c, std::string_view n, Pool &pool) {
  auto one = [&](const Con *p) { return permits(p, n, pool); };
  switch (c->k) {
    case CK::TypeRef: never_resolved(c, pool.mem());
    case CK::Single: return equals_integer(c->value, n, pool.mem());
    case CK::Range: {
      int low = c->lo ? big_cmp(n, c->lo->s) : 1, high = c->hi ? big_cmp(c->hi->s, n) : 1;
      return (c->lo_open ? low > 0 : low >= 0) && (c->hi_open ? high > 0 : high >= 0);
    }
    case CK::Inter: return std::all_of(c->parts.begin(), c->parts.end(), one);
    case CK::Except: return (!c->base || one(c->base)) && (!left_out(c, pool) || !one(left_out(c, pool)));
    case CK::Ext: return true;
    case CK::Size:
    case CK::From:
    case CK::Real: return false;  // an integer has no length, no characters and no mantissa
    default: return admits(c, [&](const AnyOf &any) { return any.has_integer(n, pool); }, one, pool);
  }
}
// `permits(value)`, for a value of any type.
inline bool permits_value(const Con *c, const Val *v, Pool &pool) {
  Mem *m = pool.mem();
  if (v->k == VK::Int) return permits(c, v->s, pool);
  if (v->k == VK::Real) return permits_real(c, v->s, pool);
  auto one = [&](const Con *p) { return permits_value(p, v, pool); };
  switch (c->k) {
    case CK::TypeRef: never_resolved(c, m);
    case CK::Single: {
      S mine(m), theirs(m);
      put_val_key(mine, v);
      put_val_key(theirs, c->value);
      return mine == theirs;
    }
    case CK::Size: {  // its characters, octets, bits or items
      long long length = -1;
      if (v->k == VK::Bytes) length = static_cast<long long>(v->s.size());
      if (v->k == VK::BitStr) length = static_cast<long long>(v->s.size()) * 8 - v->unused;
      if (v->k == VK::List) length = static_cast<long long>(v->items.size());
      if (v->k == VK::Str) {
        length = 0;
        for (std::size_t i = 0; i < v->s.size(); ++length) next_cp(v->s, i);
      }
      return length >= 0 && permits(c->inner, big_of(length, m), pool);
    }
    case CK::From: {
      if (v->k != VK::Str) return false;
      V<char32_t> letters(m);
      for (std::size_t i = 0; i < v->s.size();) letters.push_back(next_cp(v->s, i));
      std::sort(letters.begin(), letters.end());
      letters.erase(std::unique(letters.begin(), letters.end()), letters.end());
      return std::all_of(letters.begin(), letters.end(),
                         [&](char32_t ch) { return character_admitted(c->inner, ch, pool) != 0; });
    }
    case CK::Inter: return std::all_of(c->parts.begin(), c->parts.end(), one);
    case CK::Except: return (!c->base || one(c->base)) && (!left_out(c, pool) || !one(left_out(c, pool)));
    case CK::Ext: return true;
    case CK::Range: return closed_every(c);  // no other holds a value that no order has
    case CK::Real: return false;
    default: return admits(c, [&](const AnyOf &any) { return any.has_other(v, pool); }, one, pool);
  }
}
// `outside_root`: the first value `later` names that the root of the type it is applied to does not have, which has the
// constraint `parent`, if any that says something here, and among its additions only what `added` says (X.680 50.8, 50.10,
// 50.11).
template <class Added> const Val *outside_root(const Con *parent, const Con *later, Added &&added, Pool &pool) {
  const Con *root = parent ? without_extension(parent, pool) : nullptr;
  V<const Val *> named(pool.mem());
  written(later, named);
  for (const Val *v : named)
    if (added(v) || (root && !permits_value(root, v, pool))) return v;
  return nullptr;
}
// `reaches_below_zero`: whether what is in every one of the integer constraints `parts` begins, or ends, below zero.
inline bool reaches_below_zero(const V<const Con *> &parts, Pool &pool) {
  const Con *together = serial({}, parts, {}, pool);
  if (!together) return false;
  const Ranges runs = held(together, false, pool);
  return std::any_of(runs.begin(), runs.end(), [](const Span &run) {
    return (run.lo && big_neg(*run.lo)) || (run.hi && big_neg(*run.hi));
  });
}
// `size_below_zero`: the first size below zero that `c` writes, or nullptr: what is in a SIZE is a constraint on an INTEGER
// (0..MAX) (X.680 51.5.3), and names only what that has (50.8). One on a component, or on the elements of a list, is held
// where the constraint on that is read.
inline const S *size_below_zero(const Con *c, Mem *m) {
  if (!c) return nullptr;
  auto either = [&](const Con *a, const Con *b) {
    const S *first = size_below_zero(a, m);
    return first ? first : size_below_zero(b, m);
  };
  switch (c->k) {
    case CK::Size: {
      V<const Val *> sizes(m);
      written(c->inner, sizes);
      auto below = std::find_if(sizes.begin(), sizes.end(), [](const Val *size) { return big_neg(size->s); });
      return below == sizes.end() ? nullptr : &(*below)->s;
    }
    case CK::Union:
    case CK::Inter:
      for (const Con *part : c->parts)
        if (const S *size = size_below_zero(part, m)) return size;
      return nullptr;
    case CK::Ext: return either(c->root, c->additions);
    case CK::Except: return either(c->base, c->excluded);
    case CK::From: return size_below_zero(c->inner, m);
    default: return nullptr;
  }
}
// `_least_and_greatest`: the least and the greatest integer in the extension root of `parent`.
inline Span least_and_greatest(const Con *parent, std::string_view where, Pool &pool) {
  if (!parent) return Span{};
  const Con *root = without_extension(parent, pool);
  if (!is_modelled(root, pool)) {
    S msg(where, pool.mem());
    msg += ": `MIN<` or `<MAX` leaves out the end of a type this compiler does not know the values of (X.680 51.4)";
    throw asn1_error(pool.mem(), std::move(msg));
  }
  const Ranges all = integers(root, false, pool);
  return all.empty() ? hull(held(root, false, pool), pool) : hull(all, pool);
}

// `_least_and_greatest_real`: the least and the greatest REAL of the extension root of `parent`, nullptr where a range
// leaves it none, no number being next to an end it leaves out.
inline std::pair<const Val *, const Val *> least_and_greatest_real(const Con *parent, std::string_view where, Pool &pool) {
  Mem *m = pool.mem();
  RealEnds ends = all_reals(m);
  const Con *root = parent ? without_extension(parent, pool) : nullptr;
  V<const Con *> parts(m);
  if (root && root->k == CK::Inter) parts.assign(root->parts.begin(), root->parts.end());
  else if (root) parts.push_back(root);
  for (const Con *p : parts) {
    if (p->k != CK::Range) {
      S msg(where, m);
      msg += ": `MIN<` or `<MAX` leaves out the end of a type this compiler does not know the ends of (X.680 51.4)";
      throw asn1_error(m, std::move(msg));
    }
    ends.hold(p, m);
  }
  auto value = [&](const RealPlace &at) -> const Val * {
    if (at.side || at.edge) return nullptr;
    Val *v = pool.make<Val>(VK::Real, m);
    constexpr std::string_view special[] = {"-inf", "", "-0", "0", "", "inf", "nan"};
    v->s = special[at.rank];
    if (!v->s.empty()) return v;
    std::size_t kept = at.digits.find_last_not_of('0') + 1;  // `real_key` of the exact decimal
    if (at.rank == 1) v->s.push_back('-');
    v->s.append(at.digits, 0, kept);
    v->s += "*10^";
    v->s += big_of(at.exponent + static_cast<long long>(at.digits.size() - kept), m);
    return v;
  };
  return {value(ends.low), value(ends.high)};
}

// `closed_ends`: the constraint with each MIN and MAX that decides something written as the value it stands for, `parent`
// being what the type was constrained to before and `universal` its string type, 9 for a REAL (-1 for neither).
class ClosedEnds {
 public:
  ClosedEnds(const Con *parent, int universal, std::string_view where, Pool &pool)
      : parent_(parent), universal_(universal), where_(where), pool_(pool), m_(pool.mem()) {}
  const Con *operator()(const Con *c) {
    whole_ = c;
    return go(c, Place::Value);
  }

 private:
  const Con *go(const Con *c, Place at) {
    if (!c) return nullptr;
    Con *n = nullptr;
    switch (c->k) {
      case CK::From:
      case CK::Size: {
        const Con *inner = go(c->inner, c->k == CK::From ? Place::Alphabet : Place::Size);
        if (inner == c->inner) return c;
        n = pool_.make<Con>(c->k, m_);
        n->inner = inner;
        return n;
      }
      case CK::Range: return at == Place::Alphabet ? characters(c) : integers(c, at);
      case CK::Union:
      case CK::Inter: {
        n = pool_.make<Con>(c->k, m_);
        bool same = true;
        for (const Con *p : c->parts) {
          n->parts.push_back(go(p, at));
          same = same && n->parts.back() == p;
        }
        return same ? c : n;
      }
      case CK::Ext: {
        const Con *root = go(c->root, at), *additions = go(c->additions, at);
        if (root == c->root && additions == c->additions) return c;
        n = pool_.make<Con>(CK::Ext, m_);
        n->root = root;
        n->additions = additions;
        return n;
      }
      case CK::Except: {
        const Con *base = go(c->base, at), *excluded = go(c->excluded, at);
        if (base == c->base && excluded == c->excluded) return c;
        n = pool_.make<Con>(CK::Except, m_);
        n->base = base;
        n->excluded = excluded;
        return n;
      }
      default: return c;
    }
  }
  const Con *integers(const Con *c, Place at) {
    const bool ends_at_0 = at == Place::Size && c->hi && c->hi_open && c->hi->s == "0";
    bool below = !c->lo && (c->lo_open || ends_at_0), above = !c->hi && c->hi_open;
    if (!below && !above) return c;
    const Val *least = nullptr, *greatest = nullptr;
    if (at == Place::Size) least = integer(pooled(S("0", m_), pool_));
    else std::tie(least, greatest) = ends();
    Con *n = pool_.make<Con>(CK::Range, m_);
    n->lo = below ? least : c->lo;
    n->hi = above ? greatest : c->hi;
    n->lo_open = c->lo_open && !(below && !least);
    n->hi_open = c->hi_open && !(above && !greatest);
    return n;
  }
  const Con *characters(const Con *c) {
    for (const Val *end : {c->lo, c->hi}) {
      if (!end || cp_count(end->s) == 1) continue;
      S words("bounds a permitted alphabet's range by ", m_);
      put_repr(words, end->s);
      words += ", not a string of one character (X.680 51.4.4)";
      refuse_constraint(where_, whole_, words, m_);
    }
    if ((c->lo && c->hi) || closed_every(c)) return c;
    const CharEnds ends = first_and_last_before();
    if (!ends.has_last && !c->hi)
      fail("MAX in a UniversalString's permitted alphabet is the last of 2^32 character values (X.691 30.5.3), which "
           "no character here has: write the last one meant");
    Con *n = pool_.make<Con>(CK::Range, m_);
    n->lo = c->lo ? c->lo : char_val(ends.first, pool_);
    n->hi = c->hi ? c->hi : char_val(ends.last, pool_);
    n->lo_open = c->lo_open;
    n->hi_open = c->hi_open;
    return n;
  }
  // The least and the greatest value of the parent, and the first and the last character: each is worked out once.
  std::pair<const Val *, const Val *> ends() {
    if (!ends_ && universal_ == 9) ends_ = least_and_greatest_real(parent_, where_, pool_);
    if (!ends_) {
      const Span both = least_and_greatest(parent_, where_, pool_);
      ends_.emplace(integer(both.lo), integer(both.hi));
    }
    return *ends_;
  }
  CharEnds first_and_last_before() {
    if (characters_) return *characters_;
    characters_ = first_and_last(universal_);
    if (!parent_) return *characters_;
    const Alpha before = type_alphabet(universal_, without_extension(parent_, pool_), pool_);
    if (before.has && !before.iv.empty()) characters_ = {before.iv.front().first, before.iv.back().second};
    return *characters_;
  }
  const Val *integer(const S *text) {
    if (!text) return nullptr;
    Val *v = pool_.make<Val>(VK::Int, m_);
    v->s = *text;
    return v;
  }
  [[noreturn]] void fail(std::string_view words) {
    S msg(where_, m_);
    msg += ": ";
    msg += words;
    throw asn1_error(m_, std::move(msg));
  }

  const Con *parent_, *whole_ = nullptr;
  std::optional<std::pair<const Val *, const Val *>> ends_;
  std::optional<CharEnds> characters_;
  int universal_;
  std::string_view where_;
  Pool &pool_;
  Mem *m_;
};

// `require_satisfiable`, whose refusals are `Asn1Error`s (the lowering makes them the module's); `universal` is the
// string type the constraint is applied to, -1 for none.
inline void require_satisfiable(const Con *c, std::string_view where, int universal, Pool &pool) {
  Mem *m = pool.mem();
  if (!c) return;
  V<const S *> named(m);
  references(c, named);
  S words(m);
  if (!named.empty()) {
    words += "names ";
    put_repr(words, *named[0]);
    words += ", a value that was never resolved; under PER and OER the constraint decides the octets, so it is "
             "refused rather than dropped (X.680 51)";
    refuse_constraint(where, c, words, m);
  }
  if (unsatisfiable(c, pool, universal))
    refuse_constraint(where, c, "permits no value at all (X.680 49); a type with an empty value set can never be encoded",
                      m);
  if (universal < 0 || !no_character(c, pool, universal)) return;
  words += "permits no character of ";
  words += universal_name(universal);
  words += " (X.680 51.7), and this compiler reads no type whose one value is the empty string";
  refuse_constraint(where, c, words, m);
}

// --- what PER sees of a SIZE (constraints._per_seen) ---

struct Seen {
  explicit Seen(Mem *m) : set(m) { set.push_back(Span{}); }
  Ranges set;
  bool extensible = false, visible = true, sized = false;
};
// `_per_seen(constraint, "size" or "value")`: X.691 10.3 and the algebra of its Annex B.2.
inline Seen per_seen(const Con *c, bool size, Pool &pool) {
  Mem *m = pool.mem();
  Seen out(m);
  auto invisible = [&] {
    Seen none(m);
    none.visible = false;
    return none;
  };
  if (!c) return invisible();
  switch (c->k) {
    case CK::Ext: {
      Seen root = per_seen(c->root, size, pool);
      if (!root.visible || (c->additions && !per_seen(c->additions, size, pool).visible)) return invisible();
      if (size && !root.sized) return invisible();  // a permitted alphabet and a marker
      root.extensible = true;
      return root;
    }
    case CK::Size: {
      if (!size) return out;
      Seen inner = per_seen(c->inner, false, pool);
      inner.sized = inner.visible;
      return inner;
    }
    case CK::From: return out;  // B.2.2.13: visible or not, it hides no SIZE
    case CK::Except:
      if (c->base) return per_seen(c->base, size, pool);
      return size ? invisible() : std::move(out);
    case CK::Union:
    case CK::Inter: {
      std::size_t visible = 0;
      V<Ranges> sets(m);
      bool either = c->k == CK::Union;
      if (either) out.set.clear();
      for (const Con *p : c->parts) {
        Seen part = per_seen(p, size, pool);
        if (!part.visible) continue;
        ++visible;
        out.extensible = out.extensible || part.extensible;
        out.sized = out.sized || part.sized;
        if (either) out.set.insert(out.set.end(), part.set.begin(), part.set.end());
        else sets.push_back(std::move(part.set));
      }
      if (!visible || (either && visible != c->parts.size())) return invisible();
      if (either) merge(out.set, m);
      else out.set = all_of(sets, m);
      return out;
    }
    case CK::Single:
    case CK::Range:
      if (size) return invisible();
      out.set = held(c, false, pool);
      return out;
    default: return invisible();
  }
}
// `_additions`: what an extensible SIZE constraint's additional elements are, wherever its marker is.
inline const Con *size_additions(const Con *c, Pool &pool) {
  if (c->k == CK::Ext) return c->additions;
  if (c->k != CK::Size) return nullptr;
  const Con *inner = size_additions(c->inner, pool);
  if (!inner) return nullptr;
  Con *n = pool.make<Con>(CK::Size, pool.mem());
  n->inner = inner;
  return n;
}
// `size_carrying`: the smallest size of at least `count` in the constraint's effective size constraint, the extension
// root's and then an addition's, or `count` itself where neither has one (X.691 16.3).
inline S size_carrying(const Con *c, std::string_view count, Pool &pool) {
  Mem *m = pool.mem();
  if (c)
    for (const Con *part : {c, size_additions(c, pool)}) {
      if (!part) continue;
      for (const Span &r : per_seen(part, true, pool).set)
        if (!r.hi || big_cmp(*r.hi, count) >= 0) return S(r.lo && big_cmp(*r.lo, count) > 0 ? *r.lo : count, m);
    }
  return S(count, m);
}

// --- an insertion-ordered dict -------------------------------------------------------------------------------------

// A Python dict keyed by str: insertion order kept, a key set again keeps its place. Keys live in the pool, so the
// index's views stay put.
template <class T> class OMap : public Obj {
 public:
  OMap(Pool &pool) : pool_(&pool), keys_(pool.mem()), vals_(pool.mem()), index_(pool.mem()) {}
  T *find(std::string_view k) {
    auto it = index_.find(k);
    return it == index_.end() ? nullptr : &vals_[it->second];
  }
  const T *find(std::string_view k) const {
    auto it = index_.find(k);
    return it == index_.end() ? nullptr : &vals_[it->second];
  }
  bool has(std::string_view k) const { return index_.count(k) != 0; }
  void set(std::string_view k, T v) {
    auto it = index_.find(k);
    if (it != index_.end()) {
      vals_[it->second] = std::move(v);
      return;
    }
    KeyText *key = pool_->make<KeyText>(k, pool_->mem());
    keys_.push_back(key);
    vals_.push_back(std::move(v));
    index_.emplace(std::string_view(key->text), vals_.size() - 1);
  }
  void clear() {
    index_.clear();
    keys_.clear();
    vals_.clear();
  }
  std::size_t size() const { return keys_.size(); }
  std::string_view key(std::size_t i) const { return keys_[i]->text; }
  T &val(std::size_t i) { return vals_[i]; }
  const T &val(std::size_t i) const { return vals_[i]; }

 private:
  Pool *pool_;
  V<KeyText *> keys_;
  V<T> vals_;
  std::pmr::unordered_map<std::string_view, std::size_t> index_;
};

// --- the type model (schema.py) ------------------------------------------------------------------------------------

enum TagCls : int { UNIVERSAL = 0, APPLICATION = 1, CONTEXT = 2, PRIVATE = 3 };

struct OwnTag {
  int cls = CONTEXT;
  S number;
  bool ex = false;
};
struct NamedNum {
  S name, number;
};

enum class TK : std::uint8_t { Primitive, Sequence, Set, Choice, SequenceOf, SetOf, Forward, OpenType };

struct Comp;
struct Table;
struct LNode;
using Registry = OMap<struct Ty *>;

// What a component relation constraint names (X.682 10.7): the way down to each referenced component, how many SEQUENCE
// and SET types up from the innermost one around the type it begins (`levels`, empty where each begins in that one), and
// the field of the class it is of. The rows are selected in `table`, where the value is to be in the column of `field`;
// neither is said of an open type, which has both itself.
struct Relation : Obj {
  explicit Relation(Mem *m) : field(m), governing(m), fields(m), levels(m) {}
  const Table *table = nullptr;
  S field;
  V<V<S>> governing;
  V<S> fields;
  V<int> levels;
};

// Something to be done later, kept with all it needs for that.
struct Action : Obj {
  virtual void run() = 0;
};
// `_Count`: what is counted while something is read (`Lowerer::spend`): for good if that is read to its end, and not if it
// has to wait, since it is then read again. What is kept counts for itself, and what is `part_of` something else with that,
// whenever it is read. What is only looked at, and is read `again` as what it is, counts then. So a module counts the same
// in every order of its assignments, and what is counted of it is never more than it is in the end.
struct Count : Obj {
  enum class Kept : std::uint8_t { Reading, Yes, No };
  // The size of a module (`Lowerer::size`), and how much of it is counted here.
  struct Amount {
    long long *size = nullptr;
    long long amount = 0;
  };
  Count(Count *of, Mem *m, bool looked_at = false) : part_of(of), again(looked_at), others(m) {}
  // `amount` more, and how much that is now: of all that was read, or of what is only looked at.
  long long add(long long *size, long long amount) {
    Count *count = this;
    while (count->kept == Kept::Yes && count->part_of) count = count->part_of;
    if (count->kept == Kept::No) return *size;
    long long &counted = count->of(size).amount;
    counted += amount;
    return count->again ? counted : *size += amount;
  }
  // Whether what is counted is there: neither it nor what it is a part of was given up to be read again.
  bool counts() const {
    const Count *count = this;
    while (count && count->kept != Kept::No) count = count->part_of;
    return !count;
  }
  // What is counted was `read` to its end, or given up.
  void end(bool read) {
    kept = read && !again ? Kept::Yes : Kept::No;
    if (again || (read && !part_of)) return;
    hand_on(first, read);
    for (const Amount &one : others) hand_on(one, read);
  }
  Count *part_of;
  bool again;
  Kept kept = Kept::Reading;

 private:
  Amount &of(long long *size) {
    if (!first.size) first.size = size;
    if (first.size == size) return first;
    for (Amount &one : others)
      if (one.size == size) return one;
    return others.emplace_back(Amount{size, 0});
  }
  void hand_on(const Amount &one, bool read) {
    if (!one.size) return;
    *one.size -= one.amount;
    if (read) part_of->add(one.size, one.amount);
  }
  Amount first;  // of the one module that most of what is read is part of
  V<Amount> others;
};
// Something that is read once (lower.py's `_Unit`): a type of its own, what a constraint makes of a type (`_Narrowing`), a
// DEFAULT, a value, an object, a check. What needs one that is still being read is read again after it, so a module is
// legal, and says what it says, whatever the order of its assignments: X.680 3.8.61 lets one definition lead back to
// itself, and only what cannot be known without itself is refused, whichever part of it is read first.
struct Unit : Obj {
  Unit(std::string_view called, Mem *m) : name(called, m), problem(m), refusal{S(m), S(m), S(m)}, itself(m) {}
  S name;                        // what a type is called in the containment cycles it closes
  Action *read = nullptr;        // what reads it, where it is not `done`
  const Obj *inside = nullptr;   // the bodies it is read inside, and how many instances led to it
  bool busy = false, done = false;
  // The unit it had to wait for when it was last tried, one around it, and the words for what it needed it for.
  Unit *needs = nullptr;
  S problem;
  // Why there is no such thing, once it is refused, laid to its module; `absent` for a name of a module that is not there
  // (`NotAtHand`). What was finished before that may hold a reference to it, and what follows that reference is refused for
  // this, and for nothing of its own.
  bool refused = false, absent = false;
  SemErr refusal;
  const struct Ty *of = nullptr;    // of what a constraint makes of a type: that type, or a reference to it
  const struct Ty *type = nullptr;  // what a value is of, and what an actual that is a type is
  const Val *value = nullptr;       // what a value, and a DEFAULT, is
  Obj *held = nullptr;              // what an object, or an object set, is
  // The module it is part of, by a Lowerer of it: what is wrong with it is that one's refusal. What has no name of its own
  // there is part of what it is first read for.
  const void *whose = nullptr;
  // What counts it, where it is kept by no name or key: as a part of what it is first read for.
  Count *part_of = nullptr;
  void *lowerer = nullptr;          // of a DEFAULT that was put off: the Lowerer that reads it, and what is wrong with it
  S itself;                         // where it needs itself
};

// The JER encoding instructions (X.697 8.5) by the words of their notation, in whose order the inventory has them.
inline constexpr std::string_view kJerWords[] = {"ARRAY", "BASE64", "NAME", "OBJECT", "TEXT", "UNWRAPPED"};
inline constexpr std::size_t kJerKinds = 6, kJerName = 2;
// What an instruction that a module writes is to the types that it is given to (jer_instructions.py): one of `kind`, or, with
// `off`, that there is none of it (X.697 13.2). What a NAME or a TEXT changes: the identifier `of`, or ALL, and of a NAME
// nothing, `to` a string or by a keyword, which is that.
struct Jer : Obj {
  struct Change {
    S of, to;
    bool keyword;
  };
  Jer(std::size_t of, bool taken_off, Mem *m) : kind(of), off(taken_off), changes(m) {}
  std::size_t kind;
  bool off;
  V<Change> changes;
};
// An instruction of each kind, nullptr where nothing is said of it.
struct JerSet : Obj {
  const Jer *of[kJerKinds] = {};
};

struct Ty : Obj {
  Ty(TK kind, Mem *m)
      : k(kind), name(m), tags(m), table_values(m), encoded_by(m), enumeration(m), enum_extension(m), numbers(m),
        comps(m), identifier(m), reference(m), target(m), cycle(m), field(m), value_field(m) {}
  TK k;
  S name;
  V<OwnTag> tags;
  // Primitive
  int universal = 0;
  // Every kind but a Forward. An encoding rule reads those of a Primitive, a SequenceOf and a SetOf; one of a type with
  // components and of an open type says what a checker of values asks of them (`schema.subtype`).
  const Con *constraint = nullptr;
  // Every kind but a Forward: the column of a table its value is to be in (X.682 10.6), and whether the set of the table
  // may gain more
  bool has_table_values = false, table_extensible = false;
  Common<Cell> table_values;
  const Relation *relation = nullptr;  // schema.py's `table_relation`; of an open type its `governing` columns and levels
  const Ty *contains = nullptr;
  bool has_encoded_by = false;
  Common<S> encoded_by;
  bool has_enum = false;
  Common<NamedNum> enumeration;
  bool has_enum_ext = false;
  Common<NamedNum> enum_extension;
  bool enum_extensible = false;
  Common<NamedNum> numbers;  // an INTEGER's NamedNumberList or a BIT STRING's NamedBitList (X.680 19, 22)
  // Whether it is a BIT STRING with a NamedBitList, whose trailing 0 bits carry nothing (X.680 22.7).
  bool named_bits() const { return universal == 3 && !numbers.empty(); }
  // Sequence, Set, Choice
  Common<Comp *> comps;
  bool extensible = false;
  long trailing = 0;  // Sequence, Set: how many root components come after a second marker (X.680 25.1)
  bool tags_checked = true;
  // SequenceOf, SetOf: the element's type, and what the notation calls an item -- the identifier written before that
  // type (X.680 26.9, 26.12), and the type reference that it is, its tags aside (26.10), which a Primitive has of what it
  // `contains`; each empty where there is none
  const Ty *element = nullptr;
  S identifier, reference;
  // _Forward, or the plain schema.Reference that `cut` says it is
  S target;
  Registry *registry = nullptr;
  V<S> cycle;
  bool cut = false;
  // Whether what it names is `target` under a constraint that this one place puts on it, a type which no other place names
  // and which only this reference tells of (schema.py's `Reference.narrowed`)
  bool narrowed = false;
  Unit *unit = nullptr;               // the reading of its target (lower.py's `_Forward.unit`)
  void *lowerer = nullptr;            // the Lowerer building that (`_Forward.lowerer`)
  const LNode *definition = nullptr;  // what it is building, where no name of the module says it
  // OpenType
  const Table *table = nullptr;
  bool has_field = false, has_value_field = false;
  S field;        // the type field
  S value_field;  // the value field whose type that field has (X.681 9.8)
  // The JER encoding instructions that it has of its module in the end, but for a NAME, which is a component's
  // (`Asn1Type.final_instructions`); nullptr where none was given.
  const JerSet *instructions = nullptr;
};

struct Comp : Obj {
  explicit Comp(Mem *m) : name(m), tag(m), group(m) {}
  S name;
  const Ty *type = nullptr;
  bool has_tag = false;
  S tag;
  int tag_class = CONTEXT;
  bool ex = false;
  bool optional = false;
  bool has_default = false;
  const Val *def = nullptr;
  // The reading of the DEFAULT, where that had to wait: `def` is not made yet unless it is `done` (`schema.DefaultToRead`).
  const Unit *unread = nullptr;
  bool extension = false;
  bool has_group = false;
  V<Comp *> group;
  const Jer *called = nullptr;  // the NAME that its module gives it (`Component.instructions`)
};

struct Row : Obj {
  explicit Row(Mem *m) : fields(m), cells(m) {}
  V<S> fields;
  V<Cell> cells;
  void add(std::string_view f, Cell c) {  // a field the row does not have
    fields.push_back(S(f, fields.get_allocator()));
    cells.push_back(c);
  }
};
struct Table : Obj {
  explicit Table(Mem *m) : object_class(m), rows(m), identifiers(m) {}
  S object_class;
  V<const Row *> rows;
  bool extensible = false;
  V<S> identifiers;  // the UNIQUE fields of the set's class (X.681 9.9)
};


// --- the lowering's parse tree (ast.py) --------------------------------------------------------------------------

enum class A : std::uint8_t {
  Name, NamedNumber, OidArc, IntValue, RealNumber, SpecialReal, StrValue, BoolValue, NullValue, BitsValue, RefValue, OidValue,
  BracedValue, NamedValue, ChoiceValue, OpenTypeValue, ContainingValue, FieldValue, TypeRef, Builtin, Tagged, Constrained,
  OpenTypeNode, InstanceOf, ClassField, ClassAssignment, FieldSetting, ObjectAssignment, ObjectSetAssignment,
  ParameterizedAssignment, ParameterizedRef, ContentsConstraint, UserConstraint, TableConstraint, BracedActual,
  SetOperation, ObjectSetSpec, PreLowered, DummyType, SequenceOfType, SetOfType, ComponentNode, SelectionType, ComponentsOf, ExtensionMarker,
  ExtensionGroup, SequenceType, SetType, ChoiceType, TypeAssignment, ValueAssignment, SymbolsFromModule, ModuleNode,
  Constraint, ObjectFieldRef, Prefixed, JerInstruction, JerChange, TargetedInstruction,
};

// What a dummy reference stands for (X.683 8.3-8.4), and a PreLowered actual's kind.
enum class PK : std::uint8_t { Type, Value, ValueSet, Class, Object, ObjectSet };
inline const char *pk_name(PK k) {
  switch (k) {
    case PK::Type: return "type";
    case PK::Value: return "value";
    case PK::ValueSet: return "value-set";
    case PK::Class: return "class";
    case PK::Object: return "object";
    case PK::ObjectSet: return "object-set";
  }
  return "type";
}

// One ast.py object. The fields each kind uses, in its dataclass's order:
//   Name s | NamedNumber s number | OidArc s?h1 number c1(bound) | IntValue n |
//   RealNumber s | SpecialReal s | StrValue s | BoolValue f1 | BitsValue s(data) bits | RefValue s c1(bound) | OidValue l1 |
//   BracedValue l1?p1 l2?p2 l3?p3 |
//   NamedValue s c1 | ChoiceValue s c1 | OpenTypeValue c1 c2 | ContainingValue c1 |
//   FieldValue s ss, or c1 ss: the reference by name, or the ParameterizedRef it is | TypeRef s s2?h2 |
//   Builtin s l1 f1 l2 | Tagged s number c1 s2?h2 | Constrained c1 l1 | OpenTypeNode s?h1 s2?h2 s3?h3 c1 |
//   InstanceOf s c1 | ClassField s c1 f2 f3 s2 s3?h3 s4?h4 c2?f4 | ClassAssignment s l1 ss, s2?h2 or c1(alias) |
//   FieldSetting s c1 | ObjectAssignment s s2 c1 | ObjectSetAssignment s s2 c1 |
//   ParameterizedAssignment s ss c1 l1(governors) l2(exceptions) | ParameterizedRef s l1 s2?h2 | ContentsConstraint c1 c2 |
//   UserConstraint s scope | TableConstraint s ss c1 | BracedActual s scope | SetOperation s l1 |
//   ObjectSetSpec c1 f1 c2 written | PreLowered pk(kind) s2(key) payload tag s3?h3(reference), and of a type c2 owner(written)
//   unbuilt and f1(dummy), of a value gov, of a DEFAULT that is read by its module f1 and held(the reading of one that
//   waits), of a value set c1(governor), of an object a dummy names s(its name) |
//   DummyType c1 s2?h2(its key, once that is asked for) | SequenceOfType/SetOfType c1 s?h1 |
//   ComponentNode s c1 f1 c2 f2, and included inside around for the IncludedComponent | SelectionType s c1 | ComponentsOf c1 |
//   ExtensionGroup l1 n?hn | SequenceType/SetType/ChoiceType l1 | TypeAssignment s c1 f1 | ValueAssignment s c1 c2 |
//   SymbolsFromModule ss s c1, s2?h2 or c2(defined_value) s3?h3 l1(templates) |
//   ModuleNode s c1 s2 f1 l1 ss?hss l2 s3?h3 l3(exported_templates), c2 a list of each of its externals as a
//   SymbolsFromModule of none, with its instructions in l2 | Constraint con | ObjectFieldRef as FieldValue |
//   Prefixed c2(instruction) c1 | JerInstruction s f1 l1, each a JerChange s?h1 s2(keyword)?h2 c1(value) |
//   TargetedInstruction c1 ss
// A `number` is n?hn as the notation writes it, or c2: the RefValue or ParameterizedRef of the value that gives it, or the
// PreLowered one a template's dummy stands for. An object is a Name, a BracedActual, an ObjectFieldRef, a ParameterizedRef
// or a PreLowered. `bound` is the PreLowered value or object that a template's dummy of that name stands for in an instance.
struct LNode : Obj {
  LNode(A kind, Mem *m) : k(kind), s(m), s2(m), s3(m), s4(m), n(m), l1(m), l2(m), l3(m), ss(m), tag_num(m) {}
  A k;
  S s, s2, s3, s4;
  bool h1 = false, h2 = false, h3 = false, h4 = false;
  S n;
  bool hn = false;
  long bits = 0;
  bool f1 = false, f2 = false, f3 = false, f4 = false;
  LNode *c1 = nullptr, *c2 = nullptr;
  V<LNode *> l1, l2, l3;
  bool p1 = true, p2 = true, p3 = true;
  V<S> ss;
  bool hss = true;
  Con *con = nullptr;
  const Scope *scope = nullptr;   // BracedActual, UserConstraint: what the dummies its text names stand for (X.683 9.7)
  const Node *written = nullptr;  // ObjectSetSpec: the parser's node, whose text is a value set's where that is meant
  // PreLowered: what the dummy stands for, the payload -- a class, an object or an object set as the lowering `held` it --
  // and the actual's own tag as (class, number, explicit). A type is built where the instance asks for it, since it may
  // lead back to the reference it is an actual of: `unbuilt` until then, when neither `ty` nor `tag_explicit` is told.
  // One of a component whose type is a dummy says so in `f1`: an automatic tag over it is EXPLICIT (X.680 31.2.7).
  PK pk = PK::Type;
  const Ty *ty = nullptr;
  Val *val = nullptr;
  Con *vset = nullptr;
  Obj *held = nullptr;
  bool has_tag = false;
  int tag_cls = 0;
  S tag_num;
  bool tag_explicit = false;
  const Ty *gov = nullptr;    // of a value: the type that governs its dummy (X.680 C.6.1)
  void *owner = nullptr;      // of a type: the Lowerer that reads `c2`, the type as its module writes it without its tag
  Unit *unbuilt = nullptr;    // of a type that is not built yet: its reading
  bool included = false;      // a component that COMPONENTS OF brought into a list, whose type is read
  const Obj *inside = nullptr;  // `inside` the bodies that led to it (the lowering's `Inside`),
  const Obj *around = nullptr;  // and which has `around` it what the list it is written in has (its `Level`)
};

// A field-by-field copy (`dataclasses.replace` before the changes are made).
inline LNode *copy_node(const LNode *a, Pool &pool) {
  Mem *m = pool.mem();
  LNode *b = pool.make<LNode>(a->k, m);
  b->s = a->s;
  b->s2 = a->s2;
  b->s3 = a->s3;
  b->s4 = a->s4;
  b->h1 = a->h1, b->h2 = a->h2, b->h3 = a->h3, b->h4 = a->h4;
  b->n = a->n;
  b->hn = a->hn;
  b->bits = a->bits;
  b->f1 = a->f1, b->f2 = a->f2, b->f3 = a->f3, b->f4 = a->f4;
  b->c1 = a->c1, b->c2 = a->c2;
  b->l1.assign(a->l1.begin(), a->l1.end());
  b->l2.assign(a->l2.begin(), a->l2.end());
  b->l3.assign(a->l3.begin(), a->l3.end());
  b->p1 = a->p1, b->p2 = a->p2, b->p3 = a->p3;
  for (const S &x : a->ss) b->ss.push_back(x);
  b->hss = a->hss;
  b->con = a->con;
  b->scope = a->scope;
  b->written = a->written;
  b->pk = a->pk;
  b->ty = a->ty, b->val = a->val, b->vset = a->vset, b->held = a->held;
  b->has_tag = a->has_tag;
  b->tag_cls = a->tag_cls;
  b->tag_num = a->tag_num;
  b->tag_explicit = a->tag_explicit;
  b->gov = a->gov, b->owner = a->owner;
  b->unbuilt = a->unbuilt;
  b->included = a->included, b->inside = a->inside, b->around = a->around;
  return b;
}

// A constraint endpoint as the parser rendered it (`_render`), read back: a string, a control character's cells
// `{column, row}` or `{0, 0, 0, cell}`, a boolean, an integer or a name.
inline Val *endpoint_val(std::string_view text, Pool &pool) {
  Mem *m = pool.mem();
  if (!text.empty() && (text[0] == '"' || text[0] == '{')) {
    Val *v = pool.make<Val>(VK::Str, m);
    read_string_value(text, v->s);
    return v;
  }
  if (text == "TRUE" || text == "FALSE") {
    Val *v = pool.make<Val>(VK::Bool, m);
    v->b = text == "TRUE";
    return v;
  }
  if (!text.empty() && (text[0] == '-' || (text[0] >= '0' && text[0] <= '9'))) {
    Val *v = pool.make<Val>(VK::Int, m);
    v->s = text;
    return v;
  }
  Val *v = pool.make<Val>(VK::Ref, m);
  v->s = text;
  return v;
}

inline LNode *lnode(A k, Pool &pool) { return pool.make<LNode>(k, pool.mem()); }

// The parser's tree as ast.py's, field for field.
inline LNode *from_node(const Node *x, Pool &pool);
inline Con *con_of(const Node *x, Pool &pool) {
  Mem *m = pool.mem();
  Con *c = nullptr;
  switch (x->t) {
    case T::CSingle:
      c = pool.make<Con>(CK::Single, m);
      c->value = endpoint_val(x->a, pool);
      break;
    case T::CRange:
      c = pool.make<Con>(CK::Range, m);
      if (x->a != "MIN") c->lo = endpoint_val(x->a, pool);
      if (x->b != "MAX") c->hi = endpoint_val(x->b, pool);
      c->lo_open = x->f;
      c->hi_open = x->g;
      break;
    case T::CSize:
    case T::CFrom:
      c = pool.make<Con>(x->t == T::CSize ? CK::Size : CK::From, m);
      c->inner = con_of(x->p, pool);
      break;
    case T::CUnion:
    case T::CInter:
      c = pool.make<Con>(x->t == T::CUnion ? CK::Union : CK::Inter, m);
      for (const Node *p : x->xs) c->parts.push_back(con_of(p, pool));
      break;
    case T::CExt:
      c = pool.make<Con>(CK::Ext, m);
      c->root = con_of(x->p, pool);
      if (x->q) c->additions = con_of(x->q, pool);
      break;
    case T::CExcept:
      c = pool.make<Con>(CK::Except, m);
      if (x->p) c->base = con_of(x->p, pool);
      c->excluded = con_of(x->q, pool);
      break;
    case T::CUnmod:
      c = pool.make<Con>(CK::Unmod, m);
      c->name = x->a;
      c->general = x->f;
      break;
    default:  // CTypeRef
      c = pool.make<Con>(CK::TypeRef, m);
      c->name = x->a;
      break;
  }
  return c;
}
inline void from_list(const V<Node *> &xs, V<LNode *> &out, Pool &pool) {
  out.reserve(xs.size());
  for (const Node *x : xs) out.push_back(x ? from_node(x, pool) : nullptr);
}
// The number of a NamedNum, an Arc or a Tagged: digits, the value in their place by its name or as an instance of a
// parameterized one, or nothing.
inline void number_of(LNode *n, const Node *x, bool written, Pool &pool) {
  if (written && x->h && x->q) {
    n->c2 = from_node(x->q, pool);
  } else if (written && x->h) {
    n->c2 = lnode(A::RefValue, pool);
    n->c2->s = x->b;
  } else if (written) {
    n->n = x->b;
    n->hn = true;
  }
}
inline LNode *from_node(const Node *x, Pool &pool) {
  if (!x) return nullptr;
  LNode *n = nullptr;
  switch (x->t) {
    case T::TypeRef:
      n = lnode(A::TypeRef, pool);
      n->s = x->a;
      n->s2 = x->b;
      n->h2 = x->g;
      return n;
    case T::Builtin:
      n = lnode(A::Builtin, pool);
      n->s = x->a;
      from_list(x->xs, n->l1, pool);
      n->f1 = x->f;
      from_list(x->ys, n->l2, pool);
      return n;
    case T::Tagged:
      n = lnode(A::Tagged, pool);
      n->s = x->a;
      number_of(n, x, true, pool);
      n->c1 = from_node(x->p, pool);
      n->s2 = x->c;
      n->h2 = !x->c.empty();
      return n;
    case T::Prefixed:
      n = lnode(A::Prefixed, pool);
      n->c2 = from_node(x->q, pool);
      n->c1 = from_node(x->p, pool);
      return n;
    case T::Instr:
      n = lnode(A::JerInstruction, pool);
      n->s = x->a;
      n->f1 = x->f;
      from_list(x->xs, n->l1, pool);
      return n;
    case T::Change:
      n = lnode(A::JerChange, pool);
      n->s = x->a;
      n->h1 = !x->a.empty();
      n->s2 = x->b;
      n->h2 = !x->p;
      n->c1 = from_node(x->p, pool);
      return n;
    case T::Targeted:
      n = lnode(A::TargetedInstruction, pool);
      n->c1 = from_node(x->q, pool);
      for (const S &w : x->ss) n->ss.push_back(w);
      return n;
    case T::Constrained:
      n = lnode(A::Constrained, pool);
      n->c1 = from_node(x->p, pool);
      from_list(x->xs, n->l1, pool);
      return n;
    case T::ParamRef:
      n = lnode(A::ParameterizedRef, pool);
      n->s = x->a;
      n->s2 = x->b;
      n->h2 = x->g;
      from_list(x->xs, n->l1, pool);
      return n;
    case T::Open:
      n = lnode(A::OpenTypeNode, pool);
      n->s = x->c;
      n->h1 = x->g;
      if (x->f) {
        n->s2 = x->a;
        n->h2 = true;
        n->s3 = x->b;
        n->h3 = true;
      }
      n->c1 = from_node(x->p, pool);
      return n;
    case T::SeqOf:
    case T::SetOf:
      n = lnode(x->t == T::SeqOf ? A::SequenceOfType : A::SetOfType, pool);
      n->c1 = from_node(x->p, pool);
      n->s = x->a;
      n->h1 = x->f;
      return n;
    case T::Seq:
    case T::Set:
    case T::Choice:
      n = lnode(x->t == T::Seq ? A::SequenceType : x->t == T::Set ? A::SetType : A::ChoiceType, pool);
      from_list(x->xs, n->l1, pool);
      return n;
    case T::Selection:
      n = lnode(A::SelectionType, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      return n;
    case T::Comp:
      n = lnode(A::ComponentNode, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      n->f1 = x->f;
      n->c2 = from_node(x->q, pool);
      n->f2 = x->g;
      return n;
    case T::Marker: return lnode(A::ExtensionMarker, pool);
    case T::Group:
      n = lnode(A::ExtensionGroup, pool);
      from_list(x->xs, n->l1, pool);
      n->n = x->a;
      n->hn = !x->a.empty();
      return n;
    case T::CompsOf:
      n = lnode(A::ComponentsOf, pool);
      n->c1 = from_node(x->p, pool);
      return n;
    case T::VInt:
      n = lnode(A::IntValue, pool);
      n->n = x->a;
      n->hn = true;
      return n;
    case T::VReal:
    case T::VSpecial:
      n = lnode(x->t == T::VReal ? A::RealNumber : A::SpecialReal, pool);
      n->s = x->a;
      return n;
    case T::VStr:
      n = lnode(A::StrValue, pool);
      n->s = x->a;
      return n;
    case T::VBool:
      n = lnode(A::BoolValue, pool);
      n->f1 = x->f;
      return n;
    case T::VNull: return lnode(A::NullValue, pool);
    case T::VBits: {  // X.680 22.9: the bits, padded on the right to whole octets
      n = lnode(A::BitsValue, pool);
      const S &bits = x->a;
      n->bits = static_cast<long>(bits.size());
      std::size_t size = (bits.size() + 7) / 8;
      for (std::size_t k = 0; k < size; ++k) {
        unsigned v = 0;
        for (std::size_t b = 0; b < 8; ++b) {
          std::size_t at = k * 8 + b;
          v = (v << 1) | ((at < bits.size() && bits[at] == '1') ? 1u : 0u);
        }
        n->s.push_back(static_cast<char>(v));
      }
      return n;
    }
    case T::VOid:
      n = lnode(A::OidValue, pool);
      from_list(x->xs, n->l1, pool);
      return n;
    case T::Arc:
      n = lnode(A::OidArc, pool);
      n->s = x->a;
      n->h1 = x->f;
      number_of(n, x, x->g, pool);
      return n;
    case T::VBraced:
      n = lnode(A::BracedValue, pool);
      n->p1 = x->f;
      if (x->f) from_list(x->xs, n->l1, pool);
      n->p2 = x->g;
      if (x->g) from_list(x->ys, n->l2, pool);
      n->p3 = x->h;
      if (x->h) from_list(x->zs, n->l3, pool);
      return n;
    case T::VRef:
      n = lnode(A::RefValue, pool);
      n->s = x->a;
      return n;
    case T::VChoice:
    case T::VNamed:
      n = lnode(x->t == T::VChoice ? A::ChoiceValue : A::NamedValue, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      return n;
    case T::VOpen:
      n = lnode(A::OpenTypeValue, pool);
      n->c1 = from_node(x->p, pool);
      n->c2 = from_node(x->q, pool);
      return n;
    case T::VContaining:
      n = lnode(A::ContainingValue, pool);
      n->c1 = from_node(x->p, pool);
      return n;
    case T::VField:
    case T::ObjField:
      n = lnode(x->t == T::VField ? A::FieldValue : A::ObjectFieldRef, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      for (const S &f : x->ss) n->ss.push_back(f);
      return n;
    case T::CSingle:
    case T::CRange:
    case T::CSize:
    case T::CFrom:
    case T::CUnion:
    case T::CInter:
    case T::CExt:
    case T::CExcept:
    case T::CUnmod:
    case T::CTypeRef:
      n = lnode(A::Constraint, pool);
      n->con = con_of(x, pool);
      return n;
    case T::CContents:
      n = lnode(A::ContentsConstraint, pool);
      n->c1 = from_node(x->p, pool);
      n->c2 = from_node(x->q, pool);
      return n;
    case T::CUser:
      n = lnode(A::UserConstraint, pool);
      n->s = x->a;
      return n;
    case T::CComps:
    case T::CComp: return nullptr;  // read where they are parsed (`Lowerer::component_constraints`), and part of no tree
    case T::NamedNum:
      n = lnode(A::NamedNumber, pool);
      n->s = x->a;
      number_of(n, x, !x->b.empty() || x->q, pool);
      return n;
    case T::ActName:
      n = lnode(A::Name, pool);
      n->s = x->a;
      return n;
    case T::ActBraced:
      n = lnode(A::BracedActual, pool);
      n->s = x->a;
      return n;
    case T::Table:
      n = lnode(A::TableConstraint, pool);
      for (const S &at : x->ss) n->ss.push_back(at);
      if (x->f) n->c1 = from_node(x->q, pool);
      else n->s = x->a;
      return n;
    case T::SetSpec:
      n = lnode(A::ObjectSetSpec, pool);
      n->c1 = from_node(x->p, pool);
      n->f1 = x->f;
      n->c2 = from_node(x->q, pool);
      n->written = x;
      return n;
    case T::SetOp:
      n = lnode(A::SetOperation, pool);
      n->s = x->a;
      from_list(x->xs, n->l1, pool);
      return n;
    case T::InstOf:
      n = lnode(A::InstanceOf, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      return n;
    case T::Field:
      n = lnode(A::ClassField, pool);
      n->s = x->a;
      n->s2 = field_kind(x);
      n->c1 = from_node(x->p, pool);
      n->f2 = x->h;
      n->f3 = x->g;
      n->s3 = x->b;
      n->h3 = x->f;
      n->s4 = x->c;
      n->h4 = !x->c.empty();
      n->c2 = from_node(x->q, pool);
      n->f4 = x->q != nullptr;
      return n;
    case T::TypeAssign:
      n = lnode(A::TypeAssignment, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      n->f1 = x->f;
      return n;
    case T::ValueAssign:
      n = lnode(A::ValueAssignment, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      n->c2 = from_node(x->q, pool);
      return n;
    case T::ClassAssign:
      n = lnode(A::ClassAssignment, pool);
      n->s = x->a;
      from_list(x->xs, n->l1, pool);
      for (const S &w : x->ss) n->ss.push_back(w);
      n->s2 = x->b;
      n->h2 = x->f;
      return n;
    case T::ObjAssign:
      n = lnode(A::ObjectAssignment, pool);
      n->s = x->a;
      n->s2 = x->b;
      n->c1 = from_node(x->p, pool);
      return n;
    case T::ObjSetAssign:
      n = lnode(A::ObjectSetAssignment, pool);
      n->s = x->a;
      n->s2 = x->b;
      n->c1 = from_node(x->p, pool);
      return n;
    case T::ParamAssign:
      n = lnode(A::ParameterizedAssignment, pool);
      n->s = x->a;
      for (const S &w : x->ss) n->ss.push_back(w);
      n->c1 = from_node(x->p, pool);
      from_list(x->xs, n->l1, pool);
      from_list(x->ys, n->l2, pool);
      return n;
    case T::Import:
      n = lnode(A::SymbolsFromModule, pool);
      for (const S &w : x->ss) n->ss.push_back(w);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      n->s2 = x->b;
      n->h2 = x->f && !x->q;
      n->c2 = from_node(x->q, pool);
      n->s3 = x->c;
      n->h3 = x->g;
      from_list(x->xs, n->l1, pool);
      return n;
    case T::Setting:
      n = lnode(A::FieldSetting, pool);
      n->s = x->a;
      n->c1 = from_node(x->p, pool);
      return n;
  }
  return lnode(A::NullValue, pool);  // unreachable: every kind the parser makes is above
}
inline LNode *from_module(const Module &mod, Pool &pool) {
  LNode *n = lnode(A::ModuleNode, pool);
  n->s = mod.name;
  n->c1 = from_node(mod.oid, pool);
  n->s2 = mod.tag_default;
  n->f1 = mod.extensible;
  n->f2 = mod.user_defined_beside;  // how it was read: for what reads a piece of its text again, and in no key
  from_list(mod.imports, n->l1, pool);
  n->hss = mod.has_exports;
  for (const S &w : mod.exports) n->ss.push_back(w);
  from_list(mod.assignments, n->l2, pool);
  n->s3 = mod.iri;
  n->h3 = !mod.iri.empty();
  for (const S &w : mod.exported_templates) {
    n->l3.push_back(lnode(A::Name, pool));
    n->l3.back()->s = w;
  }
  n->c2 = lnode(A::Name, pool);
  for (const S &w : mod.externals) {
    n->c2->l1.push_back(lnode(A::SymbolsFromModule, pool));
    n->c2->l1.back()->s = w;
  }
  from_list(mod.instructions, n->c2->l2, pool);
  return n;
}

// `lower._key(node)`: the dataclass's name and every compared field's key; a string by `json.dumps`.
inline void put_key(S &out, const LNode *x);
inline void key_str(S &out, const char *field, std::string_view v, bool present = true) {
  out += field;
  out.push_back('=');
  if (present) put_json(out, v);
  else out += "null";
}
inline void key_node(S &out, const char *field, const LNode *v) {
  out += field;
  out.push_back('=');
  put_key(out, v);
}
inline void key_list(S &out, const char *field, const V<LNode *> &xs, bool present = true) {
  out += field;
  out.push_back('=');
  if (!present) {
    out += "null";
    return;
  }
  out.push_back('[');
  for (std::size_t k = 0; k < xs.size(); ++k) {
    if (k) out.push_back(',');
    put_key(out, xs[k]);
  }
  out.push_back(']');
}
inline void key_strs(S &out, const char *field, const V<S> &xs, bool present = true) {
  out += field;
  out.push_back('=');
  if (!present) {
    out += "null";
    return;
  }
  out.push_back('[');
  for (std::size_t k = 0; k < xs.size(); ++k) {
    if (k) out.push_back(',');
    put_json(out, xs[k]);
  }
  out.push_back(']');
}
inline void key_bool(S &out, const char *field, bool v) {
  out += field;
  out.push_back('=');
  out += v ? "true" : "false";
}
inline void key_int(S &out, const char *field, std::string_view v, bool present = true) {
  out += field;
  out.push_back('=');
  if (present) out += v;
  else out += "null";
}
inline void key_number(S &out, const LNode *x) {
  if (x->c2) key_node(out, "number", x->c2);
  else key_int(out, "number", x->n, x->hn);
}
inline void put_key(S &out, const LNode *x) {
  if (!x) {
    out += "null";
    return;
  }
  auto open = [&](const char *name) {
    out += name;
    out.push_back('(');
  };
  auto comma = [&] { out.push_back(','); };
  auto fields_of = [&](const char *name) {  // a reference and the fields of what it names (X.681 15.1)
    open(name);
    if (x->c1) key_node(out, "object", x->c1);
    else key_str(out, "object", x->s);
    comma(), key_strs(out, "fields", x->ss);
  };
  switch (x->k) {
    case A::Name: put_json(out, x->s); return;
    case A::Constraint: put_con_key(out, x->con); return;
    case A::PreLowered:
      out += "pre(";
      out += pk_name(x->pk);
      out.push_back(':');
      out += x->s2;
      out.push_back(')');
      return;
    case A::NamedNumber: open("NamedNumber"), key_str(out, "name", x->s), comma(), key_number(out, x); break;
    case A::OidArc:
      open("OidArc"), key_str(out, "name", x->s, x->h1), comma(), key_number(out, x), comma(),
          key_node(out, "bound", x->c1);
      break;
    case A::IntValue: open("IntValue"), key_int(out, "value", x->n); break;
    case A::RealNumber: open("RealNumber"), key_str(out, "text", x->s); break;
    case A::SpecialReal: open("SpecialReal"), key_str(out, "name", x->s); break;
    case A::StrValue: open("StrValue"), key_str(out, "value", x->s); break;
    case A::BoolValue: open("BoolValue"), key_bool(out, "value", x->f1); break;
    case A::NullValue: open("NullValue"); break;
    case A::BitsValue:
      open("BitsValue");
      out += "data=x";
      put_hex(out, x->s);
      out += ",bits=";
      put_int(out, x->bits);
      break;
    case A::RefValue: open("RefValue"), key_str(out, "name", x->s), comma(), key_node(out, "bound", x->c1); break;
    case A::OidValue: open("OidValue"), key_list(out, "arcs", x->l1); break;
    case A::BracedValue:
      open("BracedValue"), key_list(out, "items", x->l1, x->p1), comma(), key_list(out, "arcs", x->l2, x->p2),
          comma(), key_list(out, "named", x->l3, x->p3);
      break;
    case A::NamedValue: open("NamedValue"), key_str(out, "name", x->s), comma(), key_node(out, "value", x->c1); break;
    case A::ChoiceValue: open("ChoiceValue"), key_str(out, "name", x->s), comma(), key_node(out, "value", x->c1); break;
    case A::OpenTypeValue:
      open("OpenTypeValue"), key_node(out, "type", x->c1), comma(), key_node(out, "value", x->c2);
      break;
    case A::ContainingValue: open("ContainingValue"), key_node(out, "value", x->c1); break;
    case A::FieldValue: fields_of("FieldValue"); break;
    case A::ObjectFieldRef: fields_of("ObjectFieldRef"); break;
    case A::TypeRef: open("TypeRef"), key_str(out, "name", x->s), comma(), key_str(out, "module", x->s2, x->h2); break;
    case A::Builtin:
      open("Builtin"), key_str(out, "name", x->s), comma(), key_list(out, "named", x->l1), comma(),
          key_bool(out, "extensible", x->f1), comma(), key_list(out, "extension_named", x->l2);
      break;
    case A::Tagged:
      open("Tagged"), key_str(out, "tag_class", x->s), comma(), key_number(out, x), comma(),
          key_node(out, "inner", x->c1), comma(), key_str(out, "mode", x->s2, x->h2);
      break;
    case A::Prefixed: open("Prefixed"), key_node(out, "instruction", x->c2), comma(), key_node(out, "inner", x->c1); break;
    case A::JerInstruction:
      open("JerInstruction"), key_str(out, "keyword", x->s), comma(), key_bool(out, "negated", x->f1), comma(),
          key_list(out, "changes", x->l1);
      break;
    case A::JerChange:  // a pair, and no object of a class
      out.push_back('[');
      if (x->h1) put_json(out, x->s);
      else out += "null";
      comma();
      if (x->h2) put_json(out, x->s2);
      else put_key(out, x->c1);
      out.push_back(']');
      return;
    case A::TargetedInstruction:
      open("TargetedInstruction"), key_node(out, "instruction", x->c1), comma(), key_strs(out, "targets", x->ss);
      break;
    case A::DummyType: {
      LNode *dummy = const_cast<LNode *>(x);  // made by the lowering, which keeps the key with it
      if (!x->h2) {
        Mem *m = out.get_allocator().resource();
        S actual(m);
        put_key(actual, x->c1);
        dummy->s2 = brief(std::move(actual), m);
        dummy->h2 = true;
      }
      open("DummyType"), out += x->s2;
      break;
    }
    case A::Constrained:
      open("Constrained"), key_node(out, "inner", x->c1), comma(), key_list(out, "constraints", x->l1);
      break;
    case A::OpenTypeNode:
      open("OpenTypeNode"), key_str(out, "governed_by", x->s, x->h1), comma(),
          key_str(out, "object_class", x->s2, x->h2), comma(), key_str(out, "field", x->s3, x->h3), comma(),
          key_node(out, "table", x->c1);
      break;
    case A::InstanceOf: open("InstanceOf"), key_str(out, "object_class", x->s), comma(), key_node(out, "table", x->c1); break;
    case A::ClassField:
      open("ClassField"), key_str(out, "name", x->s), comma(), key_node(out, "type", x->c1), comma(),
          key_bool(out, "optional", x->f2), comma(),
          key_bool(out, "unique", x->f3), comma(), key_str(out, "kind", x->s2), comma(),
          key_str(out, "governor", x->s3, x->h3), comma(), key_str(out, "type_field", x->s4, x->h4), comma(),
          key_node(out, "default", x->c2), comma(), key_bool(out, "has_default", x->f4);
      break;
    case A::ClassAssignment:
      open("ClassAssignment"), key_str(out, "name", x->s), comma(), key_list(out, "fields", x->l1), comma(),
          key_strs(out, "with_syntax", x->ss), comma();
      if (x->c1) key_node(out, "alias", x->c1);
      else key_str(out, "alias", x->s2, x->h2);
      break;
    case A::FieldSetting: open("FieldSetting"), key_str(out, "name", x->s), comma(), key_node(out, "value", x->c1); break;
    case A::ObjectAssignment:
    case A::ObjectSetAssignment:
      open(x->k == A::ObjectAssignment ? "ObjectAssignment" : "ObjectSetAssignment"), key_str(out, "name", x->s), comma(),
          key_str(out, "object_class", x->s2), comma(),
          key_node(out, x->k == A::ObjectAssignment ? "object" : "spec", x->c1);
      break;
    case A::ParameterizedAssignment:
      open("ParameterizedAssignment"), key_str(out, "name", x->s), comma(), key_strs(out, "params", x->ss), comma(),
          key_node(out, "body", x->c1), comma(), key_list(out, "governors", x->l1);
      break;
    case A::ParameterizedRef:
      open("ParameterizedRef"), key_str(out, "name", x->s), comma(), key_list(out, "actuals", x->l1), comma(),
          key_str(out, "module", x->s2, x->h2);
      break;
    case A::ContentsConstraint:
      open("ContentsConstraintNode"), key_node(out, "contained", x->c1), comma(), key_node(out, "encoded_by", x->c2);
      break;
    case A::UserConstraint:
      open("UserDefinedConstraintNode"), key_str(out, "raw", x->s);
      if (x->scope) out += x->scope->key;
      break;
    case A::TableConstraint:
      open("TableConstraintNode"), key_str(out, "object_set", x->s), comma(), key_strs(out, "at_notations", x->ss),
          comma(), key_node(out, "spec", x->c1);
      break;
    case A::BracedActual:
      open("BracedActual"), key_str(out, "raw", x->s);
      if (x->scope) out += x->scope->key;
      break;
    case A::SetOperation: open("SetOperation"), key_str(out, "op", x->s), comma(), key_list(out, "parts", x->l1); break;
    case A::ObjectSetSpec:
      open("ObjectSetSpec"), key_node(out, "root", x->c1), comma(), key_bool(out, "extensible", x->f1), comma(),
          key_node(out, "additions", x->c2);
      break;
    case A::SequenceOfType:
    case A::SetOfType:
      open(x->k == A::SequenceOfType ? "SequenceOfType" : "SetOfType"), key_node(out, "element", x->c1), comma(),
          key_str(out, "element_name", x->s, x->h1);
      break;
    case A::ComponentNode:
      open("ComponentNode"), key_str(out, "name", x->s), comma(), key_node(out, "type", x->c1), comma(),
          key_bool(out, "optional", x->f1), comma(), key_node(out, "default", x->c2), comma(),
          key_bool(out, "has_default", x->f2);
      break;
    case A::SelectionType: open("SelectionType"), key_str(out, "name", x->s), comma(), key_node(out, "type", x->c1); break;
    case A::ComponentsOf: open("ComponentsOf"), key_node(out, "type", x->c1); break;
    case A::ExtensionMarker: open("ExtensionMarker"); break;
    case A::ExtensionGroup:
      open("ExtensionGroup"), key_list(out, "components", x->l1), comma(), key_int(out, "version", x->n, x->hn);
      break;
    case A::SequenceType: open("SequenceType"), key_list(out, "components", x->l1); break;
    case A::SetType: open("SetType"), key_list(out, "components", x->l1); break;
    case A::ChoiceType: open("ChoiceType"), key_list(out, "alternatives", x->l1); break;
    case A::TypeAssignment:
      open("TypeAssignment"), key_str(out, "name", x->s), comma(), key_node(out, "type", x->c1), comma(),
          key_bool(out, "value_set", x->f1);
      break;
    case A::ValueAssignment:
      open("ValueAssignment"), key_str(out, "name", x->s), comma(), key_node(out, "type", x->c1), comma(),
          key_node(out, "value", x->c2);
      break;
    case A::SymbolsFromModule:
      open("SymbolsFromModule"), key_strs(out, "symbols", x->ss), comma(), key_str(out, "module", x->s), comma(),
          key_node(out, "oid", x->c1), comma();
      if (x->c2) key_node(out, "defined_value", x->c2);
      else key_str(out, "defined_value", x->s2, x->h2);
      comma(), key_str(out, "selection", x->s3, x->h3), comma(), key_list(out, "templates", x->l1);
      break;
    case A::ModuleNode:
      open("ModuleNode"), key_str(out, "name", x->s), comma(), key_node(out, "oid", x->c1), comma(),
          key_str(out, "tag_default", x->s2), comma(), key_bool(out, "extensibility_implied", x->f1), comma(),
          key_list(out, "imports", x->l1), comma(), key_strs(out, "exports", x->ss, x->hss), comma(),
          key_list(out, "assignments", x->l2), comma(), key_str(out, "iri", x->s3, x->h3), comma(),
          key_list(out, "instructions", x->c2->l2), comma(), key_list(out, "exported_templates", x->l3);
      break;
  }
  out.push_back(')');
}

}  // namespace bcir::asn1_lower

#endif  // BCIR_ASN1_MODEL_HPP
