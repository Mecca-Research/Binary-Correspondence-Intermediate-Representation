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

#include "bcir_asn1_parse.hpp"
#include "bcir_solver.hpp"

namespace {

using namespace bcir::asn1_front;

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
    if (!mod.iri.empty()) {
      out += " \"";
      out += mod.iri;
      out += '"';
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
      case T::VInt:
      case T::VReal:
      case T::VSpecial: return S(v->a, m_);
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
      case T::VContaining: return text_of(m_, {"CONTAINING ", value(v->p)});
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
      case T::CExcept:  // EXCEPT binds more tightly than any other operator and takes one element each side
        out += '(';
        out += c->p ? element(c->p) : S("ALL", m_);
        out += " EXCEPT ";
        out += element(c->q);
        out += ')';
        return out;
      case T::CTypeRef:
      case T::CUnmod:
        out += '(';
        if (c->t == T::CTypeRef && names_null(c->a)) out += "INCLUDES ";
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
      case T::CReal: {
        // `RealComponents.__str__`
        auto span = [&](std::string_view lo, std::string_view hi) {
          out += '(';
          out += lo;
          if (!(lo != "MIN" && lo == hi)) {
            out += "..";
            out += hi;
          }
          out += ')';
        };
        out += "(WITH COMPONENTS {mantissa ";
        span(c->a, c->b);
        out += ", base (2), exponent ";
        span(c->c, c->ss[0]);
        out += "})";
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
  // `_element`: a constraint as one Elements of a set spec, in parentheses unless it is a single element.
  S element(Node *c) {
    bool whole = c->t == T::CUnion || c->t == T::CInter || c->t == T::CExt || c->t == T::CExcept;
    return whole ? cstr(c) : inner(c);
  }
  S inner(Node *c) {
    S text = cstr(c);
    if (c->t == T::CExcept && !c->p) return text;  // `ALL EXCEPT x` is a whole ElementSetSpec, never a part of one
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
      if (nn->b.empty()) return;  // an item whose number the lowering gives, among some that values give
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
        if (n->g) {
          out += n->b;
          out += '.';
        }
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
    return is_value(a->t) ? value(a) : type(a, 1);
  }
  S component(Node *c, int depth) {
    if (c->t == T::CompsOf) return text_of(m_, {"COMPONENTS OF ", type(c->p, depth + 1)});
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
      } else if (item->t == T::Group) {
        out += "[[ ";
        if (!item->a.empty()) {
          out += item->a;
          out += ": ";
        }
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
      case T::ObjSetAssign:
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
