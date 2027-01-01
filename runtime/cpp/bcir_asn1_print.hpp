//===- bcir_asn1_print.hpp - the ASN.1 front end's printer (PORT-9) --------------------------------------------===//
//
// The oracle's `bcir/frontends/asn1/printer.py`, with the parts of `bcir/asn1/constraints.py` a printed constraint is
// made of, over the parser's nodes: what `bcir_asn1_front.cpp` prints a module by, and what the lowering
// (`bcir_asn1_lower.cpp`) reads a set's text from where the name that governs it is a type's (X.680 12.2). Internal to
// the hosted library: no symbol here is the C ABI's.
//
//===----------------------------------------------------------------------===//

#ifndef BCIR_ASN1_PRINT_HPP
#define BCIR_ASN1_PRINT_HPP

#include <string_view>

#include "bcir_asn1_parse.hpp"

namespace bcir::asn1_front {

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
      const std::pmr::unordered_set<std::string_view> templates(mod.exported_templates.begin(),
                                                                mod.exported_templates.end(), 0, m_);
      symbols(out, mod.exports, [&](const S &name) { return templates.count(name) != 0; });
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
        std::pmr::unordered_set<std::string_view> templates(m_);
        for (const Node *one : g->xs) templates.insert(one->a);
        symbols(out, g->ss, [&](const S &name) { return templates.count(name) != 0; });
        out += " FROM ";
        out += g->a;
        if (g->p) {
          out += ' ';
          out += oid(g->p->xs);
        }
        if (g->f) {
          out += ' ';
          out += number(g);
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
    if (!mod.instructions.empty()) {
      out += "ENCODING-CONTROL JER\n";
      for (const Node *item : mod.instructions) {
        out += "    [";
        instruction(out, item->q);
        out += "] ";
        join(out, item->ss, ", ");
        out += '\n';
      }
      out += '\n';
    }
    out += "END\n";
    return out;
  }

  S object_set(const Node *spec) {  // X.681 12.3 `{ root, ..., additions }`
    S out("{ ", m_);
    if (spec->p) out += object(spec->p);
    if (spec->f) out += spec->p ? ", ..." : "...";
    if (spec->q) {
      out += ", ";
      out += object(spec->q);
    }
    out += " }";
    return out;
  }

 private:
  // `_instruction`: X.697 9.1's EncodingInstruction.
  void instruction(S &out, const Node *made) {
    if (made->f) out += "NOT ";
    out += made->a;
    for (std::size_t k = 0; k < made->xs.size(); ++k) {
      const Node *change = made->xs[k];
      out += k ? ", " : " ";
      if (!change->a.empty()) {
        out += change->a;
        out += ' ';
      }
      out += "AS ";
      if (change->p) out += value(change->p);
      else out += change->b;
    }
  }
  // `_symbols`: X.680 13.1's SymbolList, those of `templates` with the braces of X.683 9.1.
  template <class Templates>
  void symbols(S &out, const V<S> &names, const Templates &templates) {
    for (std::size_t k = 0; k < names.size(); ++k) {
      if (k) out += ", ";
      out += names[k];
      if (templates(names[k])) out += " {}";
    }
  }
  // `_number`: a number, or the value that is one (X.680 19.1, 20.1, 22.1, 31.2.1, 32.3), or that names a module (13.9).
  S number(Node *n) { return n->q ? reference(n->q) : S(n->b, m_); }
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
        out += number(arc);
        out += ')';
      } else if (arc->f) {
        out += arc->a;
      } else {
        out += number(arc);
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
      case T::ParamRef: return reference(v);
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
      case T::VField: return from_objects(v);
      case T::VContaining: return text_of(m_, {"CONTAINING ", value(v->p)});
      default: return S(m_);
    }
  }
  // `_reference`: a reference, or a parameterized one with its actual parameters (X.683 9.2).
  S reference(Node *n) {
    S out(m_);
    if (n->g) {
      out += n->b;
      out += '.';
    }
    out += n->a;
    if (n->t != T::ParamRef) return out;
    out += " { ";
    for (std::size_t k = 0; k < n->xs.size(); ++k) {
      if (k) out += ", ";
      out += actual(n->xs[k]);
    }
    out += " }";
    return out;
  }
  // `_from_objects`: `ref.&field`, a value, a type, an object or a set taken from objects (X.681 15.1).
  S from_objects(Node *n) {
    S out = n->p ? reference(n->p) : S(n->a, m_);
    for (const S &field : n->ss) {
      out += '.';
      out += field;
    }
    return out;
  }
  // `_BINDS`: how tightly each operator of an object set binds (X.680 50.1): EXCEPT the most, a union the least.
  static int binds(const S &op) { return op == "|" ? 0 : op == "^" ? 1 : 2; }
  // `_object`: an object (X.681 11.3), or an element of an object set (12.10): set arithmetic has parentheses where an
  // operator inside another would otherwise read as part of it.
  S object(Node *n) {
    if (n->t == T::ObjField) return from_objects(n);
    if (n->t != T::SetOp) return reference(n);  // an ActBraced is its text
    S out(m_);
    for (std::size_t k = 0; k < n->xs.size(); ++k) {
      if (k) {
        out += ' ';
        out += n->a;
        out += ' ';
      }
      Node *part = n->xs[k];
      const bool inner = part->t == T::SetOp && binds(part->a) <= binds(n->a);
      if (inner) out += '(';
      out += object(part);
      if (inner) out += ')';
    }
    return out;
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
          Node *part = c->xs[k];  // X.680 50.1: `^` binds tighter than `|`, and neither than itself
          bool keep = part->t == T::CUnion || (c->t == T::CInter && part->t == T::CInter);
          out += keep ? cstr(part) : inner(part);
        }
        out += ')';
        return out;
      case T::CExt:
        out += '(';
        out += inner(c->p);
        out += ", ...";
        if (c->q) {
          out += ", ";
          out += inner(c->q);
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
      case T::CUser:
        out += "(CONSTRAINED BY ";
        out += c->a;
        out += ')';
        return out;
      case T::Table: return S(std::string_view(table(c)).substr(1), m_);  // one after another constraint of its field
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
      if (nn->b.empty() && !nn->q) return;  // an item whose number the lowering gives, among some that values give
      out += '(';
      out += number(nn);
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
      out += object_set(t->q);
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
      case T::ParamRef: return reference(n);
      case T::ObjField: return from_objects(n);
      case T::InstOf: return text_of(m_, {"INSTANCE OF ", n->a, table(n->p)});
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
        out += number(n);
        out += ']';
        if (!n->c.empty()) {
          out += ' ';
          out += n->c;
        }
        out += ' ';
        out += type(n->p, depth);
        return out;
      case T::Prefixed:  // with its reference, whatever the module's default is (X.680 31.3.3)
        out += "[JER: ";
        instruction(out, n->q);
        out += "] ";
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
  // `_setting`: X.681 11.7's Setting for a field of `kind`.
  S setting(std::string_view kind, Node *made) {
    if (kind == "type") return type(made, 1);
    if (kind == "value") return value(made);
    if (kind == "value-set") return value_set(made);
    return kind == "object" ? object(made) : object_set(made);
  }
  // `_value_set`: X.680 16.7 `{ ElementSetSpecs }`: a constraint's elements, in braces for its parentheses.
  S value_set(Node *spec) {
    const S text = cstr(spec);
    return text_of(m_, {"{ ", std::string_view(text).substr(1, text.size() - 2), " }"});
  }
  S class_fields(Node *ca) {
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
      if (f->q) {
        out += " DEFAULT ";
        out += setting(field_kind(f), f->q);
      }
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
        if (a->f) {
          out += ' ';
          out += type(a->p->p, 0);
          out += " ::= ";
          out += value_set(a->p->xs[0]);
          return out;
        }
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
        out += a->t == T::ObjAssign ? object(a->p) : object_set(a->p);
        return out;
      default: return out;
    }
  }
  Mem *m_;
};

}  // namespace bcir::asn1_front

#endif  // BCIR_ASN1_PRINT_HPP
