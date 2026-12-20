//===- bcir_asn1_lower.cpp - the ASN.1 front end's lowering and IF-1's census (PORT-9, slice 2) ------------------===//
//
// The oracle's `bcir/frontends/asn1/lower.py` -- `Lowerer`, `lower`, `sibling_lowerers` -- and `corpus.py`'s
// `census`, `type_inventory` and `inventory_digest`, over the models of `bcir_asn1_model.hpp`. Each function below is
// the oracle function of the same name, in the same order of decisions: which name is looked up first, which refusal
// is raised first, and which object is shared (an instance is memoised under its structural key, so the first
// instantiation names the type every later one returns, as the oracle's memo does).
//
//===----------------------------------------------------------------------===//

#include "bcir_asn1_lower.h"

#include <cstring>
#include <memory_resource>
#include <new>
#include <string_view>
#include <unordered_map>

#include "bcir_asn1_model.hpp"
#include "bcir_asn1_parse.hpp"
#include "bcir_solver.hpp"

namespace {

using namespace bcir::asn1_front;
using namespace bcir::asn1_lower;

// --- the type model (schema.py) ------------------------------------------------------------------------------------

const char *cls_name(int c) {
  switch (c) {
    case UNIVERSAL: return "UNIVERSAL";
    case APPLICATION: return "APPLICATION";
    case CONTEXT: return "CONTEXT";
    default: return "PRIVATE";
  }
}

const char *universal_name(long n) {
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

const char *tk_name(TK k) {
  switch (k) {
    case TK::Primitive: return "Primitive";
    case TK::Sequence: return "Sequence";
    case TK::Set: return "Set";
    case TK::Choice: return "Choice";
    case TK::SequenceOf: return "SequenceOf";
    case TK::SetOf: return "SetOf";
    case TK::Forward: return "_Forward";
    case TK::OpenType: return "OpenType";
  }
  return "?";
}

Crash asn1_error(Mem *m, S msg) { return Crash{S("Asn1Error", m), std::move(msg)}; }

// A field-for-field copy (`dataclasses.replace`), the copy's fields then changed by the caller.
Ty *copy_ty(const Ty *a, Pool &pool) {
  Mem *m = pool.mem();
  Ty *b = pool.make<Ty>(a->k, m);
  b->name = a->name;
  for (const OwnTag &t : a->tags) b->tags.push_back(OwnTag{t.cls, S(t.number, m), t.ex});
  b->universal = a->universal;
  b->constraint = a->constraint;
  b->has_table_values = a->has_table_values;
  b->table_values.assign(a->table_values.begin(), a->table_values.end());
  b->contains = a->contains;
  b->has_encoded_by = a->has_encoded_by;
  for (const S &x : a->encoded_by) b->encoded_by.push_back(x);
  b->has_enum = a->has_enum;
  for (const NamedNum &x : a->enumeration) b->enumeration.push_back(NamedNum{S(x.name, m), S(x.number, m)});
  b->has_enum_ext = a->has_enum_ext;
  for (const NamedNum &x : a->enum_extension) b->enum_extension.push_back(NamedNum{S(x.name, m), S(x.number, m)});
  b->enum_extensible = a->enum_extensible;
  b->comps.assign(a->comps.begin(), a->comps.end());
  b->extensible = a->extensible;
  b->tags_checked = a->tags_checked;
  b->element = a->element;
  b->target = a->target;
  b->registry = a->registry;
  for (const S &x : a->cycle) b->cycle.push_back(x);
  b->lowerer = a->lowerer;
  b->table = a->table;
  b->has_field = a->has_field;
  b->field = a->field;
  for (const V<S> &path : a->governing) {
    V<S> p(m);
    for (const S &x : path) p.push_back(x);
    b->governing.push_back(std::move(p));
  }
  for (const S &x : a->governing_fields) b->governing_fields.push_back(x);
  return b;
}
Comp *copy_comp(const Comp *a, Pool &pool) {
  Mem *m = pool.mem();
  Comp *b = pool.make<Comp>(m);
  b->name = a->name;
  b->type = a->type;
  b->has_tag = a->has_tag;
  b->tag = a->tag;
  b->tag_class = a->tag_class;
  b->ex = a->ex;
  b->optional = a->optional;
  b->has_default = a->has_default;
  b->def = a->def;
  b->extension = a->extension;
  b->has_group = a->has_group;
  b->group.assign(a->group.begin(), a->group.end());
  return b;
}

// --- tags on the wire (schema.Tag, _own_tag, base_tag, outer_tag) --------------------------------------------------

constexpr int kMaxRecursion = 64;  // schema.MAX_RECURSION, the BER reader's nesting bound

struct Tag {
  int cls = UNIVERSAL;
  S number;
  bool constructed = false;
};
bool tag_eq(const Tag &a, const Tag &b) { return a.cls == b.cls && a.number == b.number && a.constructed == b.constructed; }
// `str(Tag)`.
void put_tag(S &out, const Tag &t) {
  if (t.cls == UNIVERSAL) {
    long long n = -1;
    const char *name = big_i64(t.number, n) ? universal_name(static_cast<long>(n)) : nullptr;
    if (name) {
      out += name;
    } else {
      out += "UNIVERSAL ";
      out += t.number;
    }
    return;
  }
  out.push_back('[');
  out += cls_name(t.cls);
  out.push_back(' ');
  out += t.number;
  out.push_back(']');
}

// `Reference.resolved()`.
const Ty *resolved(const Ty *ref, Mem *m) {
  Ty *const *found = ref->registry->find(ref->target);
  if (!found || !*found) {
    S msg(ref->target, m);
    msg += " is referenced while it is still being defined, where its tags are needed (an untagged CHOICE "
           "alternative, or an IMPLICIT tag on a type that contains itself); tag the reference EXPLICITly (X.680 "
           "31.2.7)";
    throw Crash{S("IncompleteReference", m), std::move(msg)};
  }
  if (*found == ref) {
    S msg("type ", m);
    put_repr(msg, ref->target);
    msg += " is defined as itself";
    throw asn1_error(m, std::move(msg));
  }
  return *found;
}
bool ready(const Ty *ref) {
  Ty *const *found = ref->registry->find(ref->target);
  return found && *found != ref;
}
// `schema.resolve`: the type a chain of references names.
const Ty *resolve(const Ty *kind, Mem *m) {
  for (int k = 0; k < kMaxRecursion; ++k) {
    if (kind->k != TK::Forward) return kind;
    kind = resolved(kind, m);
  }
  throw asn1_error(m, S("a chain of type references never reaches a type -- a reference cycle", m));
}

Tag base_tag(const Ty *t, Mem *m);
Tag untagged_tag(const Ty *t, Mem *m) {
  switch (t->k) {
    case TK::Primitive: {
      Tag g{UNIVERSAL, big_of(t->universal, m), t->universal == 16 || t->universal == 17};
      return g;
    }
    case TK::Sequence:
    case TK::SequenceOf: return Tag{UNIVERSAL, S("16", m), true};
    case TK::Set:
    case TK::SetOf: return Tag{UNIVERSAL, S("17", m), true};
    case TK::Choice: {
      S msg(t->name, m);
      msg += ": a CHOICE has no tag of its own (X.680 29.1); tag the component that references it, EXPLICITly "
             "(X.680 31.2.7)";
      throw asn1_error(m, std::move(msg));
    }
    case TK::OpenType: {
      S msg(t->name, m);
      msg += ": an open type has no tag of its own (X.681 14); it shows the tag of whatever value it contains";
      throw asn1_error(m, std::move(msg));
    }
    case TK::Forward: return base_tag(resolved(t, m), m);
  }
  return Tag{};
}
// `_own_tag(kind, index)`.
Tag own_tag(const Ty *t, std::size_t index, Mem *m) {
  const OwnTag &o = t->tags[index];
  if (o.ex) return Tag{o.cls, S(o.number, m), true};
  Tag below = index + 1 < t->tags.size() ? own_tag(t, index + 1, m) : untagged_tag(t, m);
  return Tag{o.cls, S(o.number, m), below.constructed};
}
Tag base_tag(const Ty *t, Mem *m) {
  if (!t->tags.empty()) return own_tag(t, 0, m);
  if (t->k == TK::Forward) return base_tag(resolved(t, m), m);
  return untagged_tag(t, m);
}

void alternative_tags(const Ty *t, V<Tag> &out, V<const Ty *> &in_progress, Mem *m);
// `Component.outer_tag()`: false when the component shows no one tag (an untagged CHOICE or open type).
bool outer_tag(const Comp *c, Tag &out, Mem *m) {
  if (!c->has_tag) {
    const Ty *kind = c->type;
    if (kind->k == TK::Forward && kind->tags.empty()) kind = resolved(kind, m);
    if ((kind->k == TK::Choice || kind->k == TK::OpenType) && kind->tags.empty()) return false;
    out = base_tag(kind, m);
    return true;
  }
  if (c->ex) {
    out = Tag{c->tag_class, S(c->tag, m), true};
    return true;
  }
  Tag base = base_tag(c->type, m);
  out = Tag{c->tag_class, S(c->tag, m), base.constructed};
  return true;
}
// `Component.expected_tags()`.
void expected_tags(const Comp *c, V<Tag> &out, V<const Ty *> &in_progress, Mem *m) {
  Tag t;
  if (outer_tag(c, t, m)) {
    out.push_back(std::move(t));
    return;
  }
  if (c->type->k == TK::OpenType) return;
  alternative_tags(c->type, out, in_progress, m);
}
// `Choice.alternative_tags()` and `Reference.alternative_tags()`.
void alternative_tags(const Ty *t, V<Tag> &out, V<const Ty *> &in_progress, Mem *m) {
  if (t->k == TK::Forward) {
    if (!t->tags.empty()) {
      out.push_back(base_tag(t, m));
      return;
    }
    const Ty *target = resolved(t, m);
    for (const Ty *p : in_progress)
      if (p == target) {
        S msg(t->target, m);
        msg += " contains itself as an untagged CHOICE alternative, so its set of tags is not defined (X.680 29.3); "
               "tag that alternative";
        throw asn1_error(m, std::move(msg));
      }
    in_progress.push_back(target);
    alternative_tags(target, out, in_progress, m);
    in_progress.pop_back();
    return;
  }
  if (t->k != TK::Choice) {
    S msg("'", m);
    msg += tk_name(t->k);
    msg += "' object has no attribute 'alternative_tags'";
    throw Crash{S("AttributeError", m), std::move(msg)};
  }
  if (!t->tags.empty()) {
    out.push_back(base_tag(t, m));
    return;
  }
  for (const Comp *alt : t->comps) expected_tags(alt, out, in_progress, m);
}
// `Choice.check_tags()`: X.680 29.3, the alternatives' tags distinct.
void check_tags(const Ty *choice, Mem *m) {
  V<Tag> tags(m);
  V<const Ty *> in_progress(m);
  for (const Comp *alt : choice->comps) expected_tags(alt, tags, in_progress, m);
  V<S> dup(m);
  for (std::size_t i = 0; i < tags.size(); ++i) {
    int count = 0;
    for (std::size_t j = 0; j < tags.size(); ++j) count += tag_eq(tags[i], tags[j]);
    if (count < 2) continue;
    bool seen = false;  // a set of Tags: one entry per distinct tag
    for (std::size_t j = 0; j < i; ++j) seen = seen || tag_eq(tags[i], tags[j]);
    if (seen) continue;
    S text(m);
    put_tag(text, tags[i]);
    dup.push_back(std::move(text));
  }
  if (dup.empty()) return;
  std::sort(dup.begin(), dup.end());
  S msg(choice->name, m);
  msg += ": alternatives share tag [";
  for (std::size_t k = 0; k < dup.size(); ++k) {
    if (k) msg += ", ";
    put_repr(msg, dup[k]);
  }
  msg += "]; X.680 29.3 requires distinct tags";
  throw asn1_error(m, std::move(msg));
}
// `Choice.__post_init__`: an implicit tag over an untagged CHOICE refused, and the tag check, which waits on a
// recursive alternative's type (`tags_checked` false) rather than refusing for it.
void choice_post_init(Ty *choice, Mem *m) {
  for (const Comp *alt : choice->comps)
    if (alt->has_tag && !alt->ex && alt->type->k == TK::Choice && alt->type->tags.empty()) {
      S msg(choice->name, m);
      msg += ": alternative ";
      put_repr(msg, alt->name);
      msg += " tags a CHOICE implicitly; X.680 31.2.7 requires EXPLICIT";
      throw asn1_error(m, std::move(msg));
    }
  try {
    check_tags(choice, m);
    choice->tags_checked = true;
  } catch (const Crash &c) {
    if (c.type != "IncompleteReference") throw;
    choice->tags_checked = false;
  }
}

// --- the type inventory (corpus.py) --------------------------------------------------------------------------------

class Inventory {
 public:
  explicit Inventory(Mem *m) : m_(m), memo_(m), active_(m) {}
  // `_shape(kind)`.
  S shape(const Ty *t) {
    S out(m_);
    out += tk_name(t->k);
    out.push_back('[');
    if (t->tags.empty()) out.push_back('-');
    for (std::size_t k = 0; k < t->tags.size(); ++k) {
      if (k) out.push_back(';');
      out += cls_name(t->tags[k].cls);
      out.push_back(':');
      out += t->tags[k].number;
      out += t->tags[k].ex ? ":E" : ":I";
    }
    out.push_back(']');
    if ((t->k == TK::Primitive || t->k == TK::SequenceOf || t->k == TK::SetOf) && t->constraint) {
      out.push_back('(');
      put_con(out, t->constraint);
      out.push_back(')');
    }
    switch (t->k) {
      case TK::Forward:
        out += "->";
        out += t->target;
        return out;
      case TK::Primitive:
        out.push_back('U');
        put_int(out, t->universal);
        if (t->has_enum) enumeration(out, t);
        if (t->contains) {  // X.682 11: the contents constraint, which `constraint` does not hold
          out.push_back('<');
          sub(out, t->contains);
          out.push_back('>');
        }
        if (t->has_encoded_by) {
          out.push_back('/');
          for (std::size_t k = 0; k < t->encoded_by.size(); ++k) {
            if (k) out.push_back('.');
            out += t->encoded_by[k];
          }
        }
        return out;
      case TK::SequenceOf:
      case TK::SetOf:
        out += "of(";
        sub(out, t->element);
        out.push_back(')');
        return out;
      case TK::OpenType: open_type(out, t); return out;
      default: break;
    }
    // `components or alternatives`: an empty SEQUENCE or SET has neither, and prints as its head alone
    bool members = t->k == TK::Choice || !t->comps.empty();
    if (!members) return out;
    if (t->extensible) out.push_back('+');
    out.push_back('(');
    for (std::size_t k = 0; k < t->comps.size(); ++k) {
      const Comp *c = t->comps[k];
      if (k) out.push_back('|');
      out += c->name;
      out.push_back(':');
      sub(out, c->type);
      out.push_back(':');
      if (!c->has_tag) {
        out.push_back('-');
      } else {
        out += cls_name(c->tag_class);
        out.push_back(':');
        out += c->tag;
        out += c->ex ? ":E" : ":I";
      }
      out.push_back(':');
      if (c->optional) out.push_back('O');
      if (c->extension) out.push_back('X');
      if (c->has_default) {
        out += "D=";
        put_inv_value(out, c->def);
      }
      if (c->has_group && !c->group.empty()) {
        out += "G=";
        for (std::size_t j = 0; j < c->group.size(); ++j) {
          if (j) out.push_back(',');
          out += c->group[j]->name;
        }
      }
    }
    out.push_back(')');
    return out;
  }

 private:
  void sub(S &out, const Ty *t) {
    out += tk_name(t->k);
    out.push_back(':');
    out += t->name;
    out.push_back('#');
    for (const Ty *a : active_)
      if (a == t) {
        out += "cycle";
        return;
      }
    auto it = memo_.find(t);
    if (it == memo_.end()) {
      active_.push_back(t);
      S text = shape(t);
      active_.pop_back();
      it = memo_.emplace(t, sha16(text, m_)).first;
    }
    out += it->second;
  }
  void enumeration(S &out, const Ty *t) {
    // the root by value (X.691 14.1 numbers it so), then the additions
    V<const NamedNum *> root(m_);
    for (const NamedNum &n : t->enumeration) root.push_back(&n);
    // entries equal in both are identical in the text: no order between them to keep (and `std::stable_sort` would
    // borrow its buffer from the global heap)
    std::sort(root.begin(), root.end(), [](const NamedNum *a, const NamedNum *b) {
      int c = big_cmp(a->number, b->number);
      return c != 0 ? c < 0 : a->name < b->name;
    });
    out.push_back('{');
    for (std::size_t k = 0; k < root.size(); ++k) {
      if (k) out.push_back(',');
      out += root[k]->name;
      out.push_back('=');
      out += root[k]->number;
    }
    if (t->enum_extensible) out += "|...";
    if (t->has_enum_ext && !t->enum_extension.empty()) {
      out.push_back('|');
      for (std::size_t k = 0; k < t->enum_extension.size(); ++k) {
        if (k) out.push_back(',');
        out += t->enum_extension[k].name;
        out.push_back('=');
        out += t->enum_extension[k].number;
      }
    }
    out.push_back('}');
  }
  void open_type(S &out, const Ty *t) {
    if (t->has_field) out += t->field;
    out.push_back('<');
    for (std::size_t k = 0; k < t->governing.size(); ++k) {
      if (k) out.push_back(',');
      for (std::size_t j = 0; j < t->governing[k].size(); ++j) {
        if (j) out.push_back('.');
        out += t->governing[k][j];
      }
    }
    out.push_back(':');
    for (std::size_t k = 0; k < t->governing_fields.size(); ++k) {
      if (k) out.push_back(',');
      out += t->governing_fields[k];
    }
    out.push_back('>');
    if (!t->table) return;
    V<S> cells(m_);
    for (const Row *row : t->table->rows) {
      V<std::size_t> order(m_);
      for (std::size_t k = 0; k < row->fields.size(); ++k) order.push_back(k);
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return row->fields[a] < row->fields[b]; });
      S text(m_);
      for (std::size_t j = 0; j < order.size(); ++j) {
        if (j) text.push_back(';');
        text += row->fields[order[j]];
        text.push_back('=');
        const Cell &c = row->cells[order[j]];
        if (c.ty) sub(text, c.ty);
        else put_inv_value(text, c.val);
      }
      cells.push_back(std::move(text));
    }
    std::sort(cells.begin(), cells.end());
    out += t->table->object_class;
    if (t->table->extensible) out.push_back('+');
    out.push_back('{');
    for (std::size_t k = 0; k < cells.size(); ++k) {
      if (k) out.push_back('|');
      out += cells[k];
    }
    out.push_back('}');
  }

  Mem *m_;
  std::pmr::unordered_map<const Ty *, S> memo_;
  V<const Ty *> active_;
};


// --- the lowering's environment ------------------------------------------------------------------------------------

class Lowerer;
struct Lowered;
// An imported module as the lowering sees it: a lowered one (`LoweredModule`), or a sibling lowered beside this one
// (`_Sibling`), whose types its own lowerer builds when first asked for. Each is an object of its own, as each
// `_Sibling` is in the oracle, so a walk that keeps the modules it passed through keeps these.
struct ModRef : Obj {
  Lowered *lowered = nullptr;
  Lowerer *sibling = nullptr;
};
using Env = OMap<ModRef *>;

struct Lowered : Obj {
  explicit Lowered(Mem *m) : name(m) {}
  S name;
  const LNode *node = nullptr;
  Registry *types = nullptr;               // module.types
  OMap<OMap<S> *> *enumerations = nullptr;  // shared with the lowerer that made it, as the oracle's is
  Env *imports = nullptr;
  ModRef *ref = nullptr;  // the one ModRef every importer holds
};

// One dummy bound by an instantiation (X.683 9.7): a node for a type, a value (PreLowered) or a value set (a
// constrained governor), a name for a class, an object or an object set.
struct Binding : Obj {
  explicit Binding(Mem *m) : name(m), key(m) {}
  PK kind = PK::Type;
  const LNode *node = nullptr;
  bool has_name = false;
  S name;
  const Con *element = nullptr;
  S key;
};
using Bindings = OMap<Binding *>;

// The census run: the arena, the pool, the X.681 useful classes and the INTEGER every SIZE bound is read against.
struct Run {
  Run(Mem *m) : mem(m), pool(m), predefined(pool) {}
  Mem *mem;
  Pool pool;
  OMap<const LNode *> predefined;
  Ty *integer = nullptr;
  Val *null = nullptr;
  int depth = 0;  // how deeply the lowering nests, over every lowerer of the run
};

// `_TAG_CLASSES`.
int tag_class_of(std::string_view spelled) {
  if (spelled.empty()) return CONTEXT;
  if (spelled == "UNIVERSAL") return UNIVERSAL;
  if (spelled == "APPLICATION") return APPLICATION;
  return PRIVATE;
}

// `_peel_tag(node)`: `[class n] IMPLICIT Type` split into (Type, n, mode, class); untagged when `tagged` is false.
struct Peeled {
  const LNode *inner = nullptr;
  bool tagged = false;
  S number;
  int mode = 0;  // 0 none, 1 IMPLICIT, 2 EXPLICIT
  int cls = CONTEXT;
};
Peeled peel_tag(const LNode *node, Pool &pool) {
  Mem *m = pool.mem();
  Peeled p{node, false, S(m), 0, CONTEXT};
  if (node && node->k == A::PreLowered && node->has_tag) {
    LNode *bare = copy_node(node, pool);
    bare->has_tag = false;
    p.inner = bare;
    p.tagged = true;
    p.number = node->tag_num;
    p.mode = node->tag_explicit ? 2 : 1;
    p.cls = node->tag_cls;
  } else if (node && node->k == A::Tagged) {
    p.inner = node->c1;
    p.tagged = true;
    p.number = node->n;
    p.mode = !node->h2 ? 0 : node->s2 == "EXPLICIT" ? 2 : 1;
    p.cls = tag_class_of(node->s);
  }
  return p;
}

// `type(node).__name__` for the words of a refusal.
const char *py_type_name(const LNode *x) {
  if (!x) return "NoneType";
  switch (x->k) {
    case A::Name: return "str";
    case A::Tuple: return "tuple";
    case A::NamedNumber: return "NamedNumber";
    case A::OidArc: return "OidArc";
    case A::IntValue: return "IntValue";
    case A::StrValue: return "StrValue";
    case A::BoolValue: return "BoolValue";
    case A::NullValue: return "NullValue";
    case A::BitsValue: return "BitsValue";
    case A::RefValue: return "RefValue";
    case A::OidValue: return "OidValue";
    case A::BracedValue: return "BracedValue";
    case A::NamedValue: return "NamedValue";
    case A::ChoiceValue: return "ChoiceValue";
    case A::OpenTypeValue: return "OpenTypeValue";
    case A::FieldValue: return "FieldValue";
    case A::TypeRef: return "TypeRef";
    case A::Builtin: return "Builtin";
    case A::Tagged: return "Tagged";
    case A::Constrained: return "Constrained";
    case A::OpenTypeNode: return "OpenTypeNode";
    case A::ClassField: return "ClassField";
    case A::ClassAssignment: return "ClassAssignment";
    case A::FieldSetting: return "FieldSetting";
    case A::ObjectsSetting: return "ObjectsSetting";
    case A::ObjectAssignment: return "ObjectAssignment";
    case A::ObjectSetAssignment: return "ObjectSetAssignment";
    case A::ParameterizedAssignment: return "ParameterizedAssignment";
    case A::ParameterizedRef: return "ParameterizedRef";
    case A::ContentsConstraint: return "ContentsConstraintNode";
    case A::UserConstraint: return "UserDefinedConstraintNode";
    case A::TableConstraint: return "TableConstraintNode";
    case A::BracedActual: return "BracedActual";
    case A::ObjectSetSpec: return "ObjectSetSpec";
    case A::PreLowered: return "PreLowered";
    case A::SequenceOfType: return "SequenceOfType";
    case A::SetOfType: return "SetOfType";
    case A::ComponentNode: return "ComponentNode";
    case A::SelectionType: return "SelectionType";
    case A::ComponentsOf: return "ComponentsOf";
    case A::ExtensionMarker: return "ExtensionMarker";
    case A::ExtensionGroup: return "ExtensionGroup";
    case A::SequenceType: return "SequenceType";
    case A::SetType: return "SetType";
    case A::ChoiceType: return "ChoiceType";
    case A::TypeAssignment: return "TypeAssignment";
    case A::ValueAssignment: return "ValueAssignment";
    case A::SymbolsFromModule: return "SymbolsFromModule";
    case A::ModuleNode: return "ModuleNode";
    case A::ObjectFieldRef: return "ObjectFieldRef";
    case A::Constraint:
      switch (x->con->k) {
        case CK::TypeRef: return "TypeReference";
        case CK::Single: return "SingleValue";
        case CK::Range: return "ValueRange";
        case CK::Size: return "Size";
        case CK::From: return "PermittedAlphabet";
        case CK::Union: return "Union";
        case CK::Inter: return "Intersection";
        case CK::Ext: return "Extensible";
        case CK::Real: return "RealComponents";
      }
  }
  return "object";
}
bool is_value_node(const LNode *x) {
  if (!x) return false;
  switch (x->k) {
    case A::IntValue:
    case A::StrValue:
    case A::BoolValue:
    case A::NullValue:
    case A::BitsValue:
    case A::OidValue:
    case A::BracedValue:
    case A::RefValue: return true;
    default: return false;
  }
}
// The `.name` of a node that has one (TypeRef, Builtin, ParameterizedRef, ...), or the AttributeError Python raises.
std::string_view node_name(const LNode *x, Mem *m) {
  if (x) switch (x->k) {
      case A::Name: break;
      case A::TypeRef:
      case A::Builtin:
      case A::ParameterizedRef:
      case A::SelectionType:
      case A::NamedNumber:
      case A::OidArc:
      case A::RefValue:
      case A::NamedValue:
      case A::ChoiceValue:
      case A::ClassField:
      case A::ClassAssignment:
      case A::FieldSetting:
      case A::ObjectAssignment:
      case A::ObjectSetAssignment:
      case A::ParameterizedAssignment:
      case A::ComponentNode:
      case A::TypeAssignment:
      case A::ValueAssignment:
      case A::ModuleNode: return x->s;
      default: break;
    }
  if (x && x->k == A::Name) return x->s;
  S msg("'", m);
  msg += py_type_name(x);
  msg += "' object has no attribute 'name'";
  throw Crash{S("AttributeError", m), std::move(msg)};
}
// `_render_name(node)`: the name SEQUENCE OF / SET OF is given for its element.
void put_render_name(S &out, const LNode *x) {
  if (x && (x->k == A::TypeRef || x->k == A::Builtin)) {
    out += x->s;
  } else if (x && (x->k == A::SequenceOfType || x->k == A::SetOfType)) {
    out += x->k == A::SequenceOfType ? "SEQUENCE OF " : "SET OF ";
    put_render_name(out, x->c1);
  } else if (x && x->k == A::SequenceType) {
    out += "SEQUENCE";
  } else if (x && x->k == A::SetType) {
    out += "SET";
  } else if (x && x->k == A::ChoiceType) {
    out += "CHOICE";
  } else {
    out += "TYPE";
  }
}
// The `.name` of a built type, or the AttributeError of `None.name`.
std::string_view ty_name(const Ty *t, Mem *m) {
  if (!t) throw Crash{S("AttributeError", m), S("'NoneType' object has no attribute 'name'", m)};
  return t->name;
}
bool is_asn1_error(const Crash &c) { return c.type == "Asn1Error" || c.type == "IncompleteReference"; }
// `_refusing(build)`: a schema-level refusal (`Asn1Error`) met while lowering is the module's, in the same words.
template <class F> auto refusing(F &&build) -> decltype(build()) {
  try {
    return build();
  } catch (const Crash &c) {
    if (!is_asn1_error(c)) throw;
    throw SemErr{S(c.message, c.message.get_allocator()), S(c.message.get_allocator())};
  }
}

// `render_tokens`: tokens as text that re-lexes to the same tokens.
S render_tokens(const V<Tok> &tokens, Mem *m) {
  S out(m);
  bool first = true;
  for (const Tok &t : tokens) {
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

// The last assignment of `kind` named `name` in a module node (`type_assignments()` and `value_assignments()` are
// dicts: a name assigned twice is its last assignment), or the first (`for assignment in node.assignments`).
const LNode *last_assignment(const LNode *module, A kind, std::string_view name) {
  const LNode *found = nullptr;
  for (const LNode *a : module->l2)
    if (a->k == kind && a->s == name) found = a;
  return found;
}
const LNode *first_assignment(const LNode *module, A kind, std::string_view name) {
  for (const LNode *a : module->l2)
    if (a->k == kind && a->s == name) return a;
  return nullptr;
}

// `_key(node)`, `_key(value)`, `_key(constraint)`, `_digest(key)`.
S key_of(const LNode *x, Mem *m) {
  S out(m);
  put_key(out, x);
  return out;
}
S key_of(const Val *v, Mem *m) {
  S out(m);
  put_val_key(out, v);
  return out;
}
S key_of(const Con *c, Mem *m) {
  S out(m);
  if (c) put_con_key(out, c);
  else out += "null";
  return out;
}

// `flat_components(components)`, as a value reads them: a version bracket's members in its place, each an extension
// addition, and an addition that may be absent OPTIONAL.
struct Flat {
  const Comp *c;
  bool optional, extension;
};
void flat_components(const V<Comp *> &comps, V<Flat> &out) {
  for (const Comp *c : comps) {
    if (c->has_group) {
      for (const Comp *mbr : c->group) {
        bool may_be_absent = true;  // a member
        out.push_back(Flat{mbr, mbr->optional || (may_be_absent && !mbr->has_default), true});
      }
      continue;
    }
    bool may_be_absent = c->optional || c->has_default || c->extension;
    out.push_back(Flat{c, c->optional || (may_be_absent && !c->has_default), c->extension});
  }
}

const Val *der_encode_value(const Ty *t, const Val *v, Run &run);  // `encode_tlv(t.encode(v))`, below

// Text made of parts, in the arena.
S cat(Mem *m, std::initializer_list<std::string_view> parts) {
  S out(m);
  for (std::string_view p : parts) out += p;
  return out;
}
S repr_of(std::string_view s, Mem *m) {
  S out(m);
  put_repr(out, s);
  return out;
}
[[noreturn]] void refuse(S msg) { throw SemErr{std::move(msg), S(msg.get_allocator())}; }

// A set of names (`set[str]`), membership kept by a flag so a name may be added again after it is discarded.
struct NameSet {
  explicit NameSet(Pool &pool) : map(pool) {}
  OMap<int> map;
  bool has(std::string_view k) const {
    const int *v = map.find(k);
    return v && *v;
  }
  void add(std::string_view k) { map.set(k, 1); }
  void discard(std::string_view k) {
    if (int *v = map.find(k)) *v = 0;
  }
  std::size_t count() const {
    std::size_t n = 0;
    for (std::size_t k = 0; k < map.size(); ++k) n += map.val(k) != 0;
    return n;
  }
};

// What `_reads_as_choice_or_open` has passed through: (lowerer, kind, name).
struct SeenKey {
  const void *owner;
  int kind;  // 0 a name, 1 a template
  std::string_view name;
};
struct Dummy;
using Dummies = V<Dummy>;
struct Dummy {
  std::string_view param;
  Lowerer *lowerer;
  const LNode *actual;
  const Dummies *outer;
};

constexpr int kMaxInstanceDepth = 64;  // `_MAX_INSTANCE_DEPTH`

class Lowerer : public Obj {
 public:
  // A COMPONENTS OF expansion, (owner, body); a reference followed, (owner, name).
  struct IncKey {
    const void *owner;
    const LNode *body;
    const S *name = nullptr;
  };
  struct SelKey {
    const void *owner;
    S choice, alt;
  };
  Lowerer(const LNode *module, Env *imports, Run &run)
      : run_(run), m_(run.mem), node(module), assignments(run.pool), classes(run.pool), objects(run.pool),
        object_sets(run.pool), parameterized(run.pool), imported(imports), types(run.pool), enumerations(run.pool),
        tables_(run.pool), instances_(run.pool), instances_in_progress_(run.pool), instance_bodies_(run.pool),
        children_(run.pool), prebuilt_rows_(run.pool), in_progress_(run.pool), building_(run.mem),
        forwards_(run.mem), deferred_choices_(run.mem), decided_early_(run.mem), values_in_progress_(run.pool),
        dummy_kinds_(run.pool) {
    for (const LNode *a : node->l2) {
      if (a->k == A::TypeAssignment) assignments.set(a->s, a->c1);
      else if (a->k == A::ClassAssignment) classes.set(a->s, a);
      else if (a->k == A::ObjectAssignment) objects.set(a->s, a);
      else if (a->k == A::ObjectSetAssignment) object_sets.set(a->s, a);
      else if (a->k == A::ParameterizedAssignment) parameterized.set(a->s, a);
    }
  }

  Run &run_;
  Mem *m_;
  const LNode *node;
  OMap<const LNode *> assignments, classes, objects, object_sets, parameterized;
  Env *imported;
  Registry types;
  OMap<OMap<S> *> enumerations;

  // --- entry point -----------------------------------------------------------------------------------------------

  Lowered *run() {
    for (std::size_t k = 0; k < assignments.size(); ++k) type_by_name(assignments.key(k));
    finish(node->s);
    if (node->c1) {
      V<S> arcs(m_);
      oid(node->c1, arcs);
    }
    Lowered *out = run_.pool.make<Lowered>(m_);
    out->name = node->s;
    out->node = node;
    out->types = &types;
    out->enumerations = &enumerations;
    Env *env = run_.pool.make<Env>(run_.pool);
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) env->set(imported->key(k), imported->val(k));
    out->imports = env;
    out->ref = run_.pool.make<ModRef>();
    out->ref->lowered = out;
    return out;
  }

  // `_finish`: what waited for the module to be complete, over this lowerer and the lowerers of imported modules
  // whose templates it instantiated, each check over all of them before the next.
  void finish(std::string_view module) {
    V<Lowerer *> lowerers(m_);
    V<Lowerer *> pending(m_);
    pending.push_back(this);
    while (!pending.empty()) {
      Lowerer *l = pending.back();
      pending.pop_back();
      if (std::find(lowerers.begin(), lowerers.end(), l) != lowerers.end()) continue;
      lowerers.push_back(l);
      for (std::size_t k = 0; k < l->children_.size(); ++k) pending.push_back(l->children_.val(k));
    }
    for (Lowerer *l : lowerers)
      for (Ty *f : l->forwards_) {
        try {
          resolve(f, m_);
        } catch (const Crash &c) {
          if (!is_asn1_error(c)) throw;
          S msg = cat(m_, {"module ", module, ": ", f->name, " is defined only as a reference to itself ("});
          for (std::size_t k = 0; k < f->cycle.size(); ++k) {
            if (k) msg += " -> ";
            msg += f->cycle[k];
          }
          msg += "); a recursive definition has to pass through a SEQUENCE, SET, CHOICE, SEQUENCE OF or SET OF, or "
                 "it names no type";
          refuse(std::move(msg));
        }
      }
    for (Lowerer *l : lowerers)
      for (auto &d : l->decided_early_)
        if (refusing([&] { return needs_explicit_tag_built(d.first); }) != d.second)
          refuse(cat(m_, {"module ", module, ": a tag over ", d.first->name, " was decided ",
                          d.second ? "EXPLICIT" : "IMPLICIT", " before ", d.first->name,
                          " was built, and the type built disagrees (X.680 31.2.7); tag the reference EXPLICITly"}));
    for (Lowerer *l : lowerers)
      for (Ty *kind : l->deferred_choices_) {
        try {
          check_tags(kind, m_);
        } catch (const Crash &c) {
          if (!is_asn1_error(c)) throw;
          refuse(cat(m_, {"module ", module, ": ", c.message}));
        }
        kind->tags_checked = true;
      }
    for (Lowerer *l : lowerers) {
      for (Ty *f : l->forwards_) f->lowerer = nullptr;  // the schema does not keep a lowerer alive
      l->forwards_.clear();
      l->decided_early_.clear();
      l->deferred_choices_.clear();
    }
  }

  // `_oid`: X.680 32.3, each component a number, a `name(number)`, an X.660 arc name, or a DefinedValue.
  void oid(const LNode *value, V<S> &arcs) {
    for (const LNode *arc : value->l1) {
      if (!arc->hn) {
        const Val *defined = defined_value(arc->s);
        if (defined) {
          if (defined->k != VK::Oid && defined->k != VK::RelOid)
            refuse(cat(m_, {"module ", node->s, ": object identifier component ", repr_of(arc->s, m_),
                            " is a value, but not an object identifier (X.680 32.3)"}));
          for (const S &a : defined->arcs) arcs.push_back(S(a, m_));
          continue;
        }
        const char *number = well_known_arc(arc->s);
        if (!number)
          refuse(cat(m_, {"module ", node->s, ": object identifier arc ", repr_of(arc->s, m_),
                          " has no number and is not a well-known arc name; write it as ", arc->s, "(n)"}));
        arcs.push_back(S(number, m_));
      } else {
        arcs.push_back(S(arc->n, m_));
      }
    }
  }
  static const char *well_known_arc(std::string_view name) {
    if (name == "itu-t" || name == "ccitt") return "0";
    if (name == "iso") return "1";
    if (name == "joint-iso-itu-t" || name == "joint-iso-ccitt") return "2";
    return nullptr;
  }
  // --- types -----------------------------------------------------------------------------------------------------

  const Ty *type_by_name(std::string_view name) {
    if (Ty **t = types.find(name)) return *t;
    if (in_progress_.has(name)) return forward(name, &types, name);  // a recursive definition
    if (!assignments.has(name)) {
      if (const Ty *found = imported_type(name)) return found;
      refuse(cat(m_, {"module ", node->s, ": type ", repr_of(name, m_),
                      " is referenced but never assigned, and no IMPORTS provides it"}));
    }
    S key(name, m_);  // the views below outlive nothing they point into
    in_progress_.add(key);
    building_.push_back(Building{S(key, m_), S(key, m_)});
    V<IncKey> including(std::move(including_), m_);  // a named type: its recursion is a Reference
    including_.clear();
    const Ty *built;
    try {
      built = type(*assignments.find(key), key);
    } catch (...) {
      in_progress_.discard(key);
      building_.pop_back();
      including_ = std::move(including);
      throw;
    }
    in_progress_.discard(key);
    building_.pop_back();
    including_ = std::move(including);
    types.set(key, const_cast<Ty *>(built));
    return built;
  }

  const Ty *imported_type(std::string_view name) {
    for (const LNode *item : node->l1) {
      bool listed = std::find(item->ss.begin(), item->ss.end(), name) != item->ss.end();
      if (!listed || !imported || !imported->has(item->s)) continue;
      V<const ModRef *> via(m_);
      if (const Ty *found = exported_type(*imported->find(item->s), name, via)) return found;
    }
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k)
        if (types_has(imported->val(k), name)) return types_get(imported->val(k), name);
    return nullptr;
  }

  Ty *forward(std::string_view key, Registry *registry, std::string_view name) {
    std::size_t start = building_.size();
    for (std::size_t k = 0; k < building_.size(); ++k)
      if (building_[k].key == key) {
        start = k;
        break;
      }
    Ty *f = run_.pool.make<Ty>(TK::Forward, m_);
    f->target = key;
    f->registry = registry;
    f->name = name.empty() ? key : name;
    for (std::size_t k = start; k < building_.size(); ++k) f->cycle.push_back(S(building_[k].name, m_));
    f->cycle.push_back(S(name, m_));
    f->lowerer = this;
    forwards_.push_back(f);
    return f;
  }

  // A bound of this ABI's own on how deeply one lowering nests: the oracle's is Python's stack (`BCIR_AF_MAX_DEPTH`'s
  // note), and every definition the oracle lowers within it nests far less deeply than this.
  struct Deep {
    explicit Deep(int &d) : d_(d) {
      if (++d_ > kMaxLowerDepth) throw TooDeep{};
    }
    ~Deep() { --d_; }
    int &d_;
  };
  static constexpr int kMaxLowerDepth = static_cast<int>(BCIR_AL_MAX_LOWER_DEPTH);

  const Ty *type(const LNode *x, std::string_view label) {
    Deep deep(run_.depth);
    if (x && x->k == A::PreLowered) {
      if (x->pk != PK::Type)
        refuse(cat(m_, {label, ": a ", pk_name(x->pk), " actual is used where a type is required"}));
      if (!x->has_tag) return x->ty;
      return with_tag(x->ty, x->tag_cls, x->tag_num, x->tag_explicit);
    }
    if (x && x->k == A::TypeRef) {
      if (x->h2) {
        ModRef *const *target = imported ? imported->find(x->s2) : nullptr;
        if (!target || !types_has(*target, x->s))
          refuse(cat(m_, {label, ": external reference ", x->s2, ".", x->s,
                          " is not available; pass the module in `imports`"}));
        return types_get(*target, x->s);
      }
      return type_by_name(x->s);
    }
    if (x && x->k == A::ParameterizedRef) return instantiate(x, label);
    if (x && x->k == A::Constrained) {
      const Ty *built = type(x->c1, label);
      return apply_constraints(built, x->l1, label);
    }
    if (x && x->k == A::OpenTypeNode) return open_type(x, label);
    if (x && x->k == A::Builtin) return builtin(x, label);
    if (x && x->k == A::Tagged) {
      Peeled p = peel_tag(x, run_.pool);
      const Ty *built = type(p.inner, label);
      return with_tag(built, p.cls, p.number, explicit_(p.mode, built));
    }
    if (x && (x->k == A::SequenceOfType || x->k == A::SetOfType)) {
      const Ty *element = type(x->c1, cat(m_, {label, " element"}));
      Ty *t = run_.pool.make<Ty>(x->k == A::SequenceOfType ? TK::SequenceOf : TK::SetOf, m_);
      t->element = element;
      t->name = std::string_view(x->k == A::SequenceOfType ? "SEQUENCE OF " : "SET OF ");
      put_render_name(t->name, x->c1);
      return t;
    }
    if (x && (x->k == A::SequenceType || x->k == A::SetType)) {
      Ty *t = run_.pool.make<Ty>(x->k == A::SequenceType ? TK::Sequence : TK::Set, m_);
      t->extensible = components(x->l1, label, false, x->k == A::SequenceType ? A::SequenceType : A::SetType,
                                 t->comps);
      t->name = label;
      return t;
    }
    if (x && x->k == A::SelectionType) return selection(x, label);
    if (x && x->k == A::ChoiceType) {
      Ty *t = run_.pool.make<Ty>(TK::Choice, m_);
      t->extensible = components(x->l1, label, true, A::SequenceType, t->comps);
      t->name = label;
      refusing([&] {
        choice_post_init(t, m_);
        return 0;
      });
      if (!t->tags_checked) deferred_choices_.push_back(t);  // a recursive alternative: decided once complete
      return t;
    }
    refuse(cat(m_, {label, ": unsupported type node ", py_type_name(x)}));
  }

  // `_apply_constraints`: a constraint attached to the type it constrains, checked for satisfiability first.
  const Ty *apply_constraints(const Ty *built, const V<LNode *> &given, std::string_view label) {
    const LNode *contents = nullptr;
    V<const LNode *> applied(m_);
    for (const LNode *c : given) {
      if (c && c->k == A::ContentsConstraint) {
        if (!contents) contents = c;
        continue;
      }
      if (c && c->k == A::UserConstraint) continue;
      applied.push_back(c);
    }
    if (contents) {
      if (built->k != TK::Primitive || (built->universal != 4 && built->universal != 3))
        refuse(cat(m_, {label, ": a contents constraint applies only to OCTET STRING and to BIT STRING without a "
                               "NamedBitList (X.682 11.3)"}));
      const Ty *contained = contents->c1 ? type(contents->c1, cat(m_, {label, " CONTAINING"})) : nullptr;
      V<S> arcs(m_);
      bool has = encoded_by(contents->c2, label, arcs);
      Ty *copy = copy_ty(built, run_.pool);
      copy->contains = contained;
      copy->has_encoded_by = has;
      copy->encoded_by.clear();
      for (S &a : arcs) copy->encoded_by.push_back(std::move(a));
      built = copy;
    }
    if (!(built->k == TK::Primitive && built->universal == 9)) {
      // REAL's mantissa, base and exponent are the only components the model reads (X.680 21.5); on any other
      // type the inner subtype constraint stays unmodelled
      V<const LNode *> kept(m_);
      for (const LNode *c : applied)
        if (!(c && c->k == A::Constraint && c->con && c->con->k == CK::Real)) kept.push_back(c);
      applied = std::move(kept);
    }
    if (applied.empty()) return built;
    V<Con *> parts(m_);
    for (const LNode *c : applied) parts.push_back(const_cast<Con *>(resolve_constraint(c ? c->con : nullptr, built, label)));
    const Con *combined;
    if (parts.size() == 1) {
      combined = parts[0];
    } else {
      Con *i = run_.pool.make<Con>(CK::Inter, m_);
      for (Con *p : parts) i->parts.push_back(p);
      combined = i;
    }
    bool carries = built->k == TK::Primitive || built->k == TK::SequenceOf || built->k == TK::SetOf;
    if (carries && built->constraint) {
      // SERIAL APPLICATION (X.680 50.11): the intersection, the parent's extension marker dropped
      Con *i = run_.pool.make<Con>(CK::Inter, m_);
      i->parts.push_back(const_cast<Con *>(without_extension(built->constraint, run_.pool)));
      i->parts.push_back(const_cast<Con *>(combined));
      combined = i;
    }
    refusing([&] {
      require_satisfiable(combined, label, m_);
      return 0;
    });
    if (!carries) return built;
    Ty *copy = copy_ty(built, run_.pool);
    copy->constraint = combined;
    return copy;
  }

  // `constraints.resolve_references`: a copy with each named element replaced; the same object where nothing is.
  template <class FV, class FS>
  const Con *resolve_refs(const Con *c, FV &value_of, FS &subtype_of, const char *context) {
    switch (c->k) {
      case CK::TypeRef: return subtype_of(c, context);
      case CK::Single: {
        if (c->value->k != VK::Ref) return c;
        const Val *v = value_of(c->value, context);
        if (v == c->value) return c;
        Con *n = run_.pool.make<Con>(CK::Single, m_);
        n->value = const_cast<Val *>(v);
        return n;
      }
      case CK::Range: {
        const Val *lo = c->lo, *hi = c->hi;
        if (lo && lo->k == VK::Ref) lo = value_of(lo, context);
        if (hi && hi->k == VK::Ref) hi = value_of(hi, context);
        if (lo == c->lo && hi == c->hi) return c;
        Con *n = run_.pool.make<Con>(CK::Range, m_);
        n->lo = const_cast<Val *>(lo);
        n->hi = const_cast<Val *>(hi);
        n->lo_open = c->lo_open;
        n->hi_open = c->hi_open;
        return n;
      }
      case CK::Size:
      case CK::From: {
        const Con *inner = resolve_refs(c->inner, value_of, subtype_of, c->k == CK::Size ? "size" : "alphabet");
        if (inner == c->inner) return c;
        Con *n = run_.pool.make<Con>(c->k, m_);
        n->inner = const_cast<Con *>(inner);
        return n;
      }
      case CK::Union:
      case CK::Inter: {
        V<Con *> parts(m_);
        bool same = true;
        for (const Con *p : c->parts) {
          const Con *r = resolve_refs(p, value_of, subtype_of, context);
          same = same && r == p;
          parts.push_back(const_cast<Con *>(r));
        }
        if (same) return c;
        Con *n = run_.pool.make<Con>(c->k, m_);
        n->parts = std::move(parts);
        return n;
      }
      case CK::Ext: {
        const Con *root = resolve_refs(c->root, value_of, subtype_of, context);
        const Con *additions = c->additions ? resolve_refs(c->additions, value_of, subtype_of, context) : nullptr;
        if (root == c->root && additions == c->additions) return c;
        Con *n = run_.pool.make<Con>(CK::Ext, m_);
        n->root = const_cast<Con *>(root);
        n->additions = const_cast<Con *>(additions);
        return n;
      }
      case CK::Real: return c;  // integer literals only: nothing to resolve
    }
    return c;
  }

  // `_resolve_constraint`: every name a subtype constraint mentions resolved (X.680 51).
  const Con *resolve_constraint(const Con *c, const Ty *built, std::string_view label) {
    if (!c) return c;
    V<const S *> named(m_);
    references(c, named);
    if (named.empty()) return c;
    auto value_of = [&](const Val *ref, const char *context) -> const Val * {
      return constraint_value(ref->s, context, built, label);
    };
    auto subtype_of = [&](const Con *ref, const char *context) -> const Con * {
      return contained_subtype(ref->name, context, built, label);
    };
    return resolve_refs(c, value_of, subtype_of, "value");
  }

  const Val *constraint_value(std::string_view name, std::string_view context, const Ty *built,
                              std::string_view label) {
    const Ty *governor = context == "size" ? run_.integer : built;
    const Val *value = named_value(name, governor, label, "the constraint names");
    if (context == "size") {
      if (value->k != VK::Int || big_neg(value->s)) {
        S r(m_);
        put_py_repr(r, value);
        refuse(cat(m_, {label, ": SIZE bound ", repr_of(name, m_), " is ", r,
                        ", not a non-negative integer (X.680 51.5)"}));
      }
    } else if (context == "alphabet") {
      if (value->k != VK::Str)
        refuse(cat(m_, {label, ": FROM bound ", repr_of(name, m_), " is not a character string (X.680 51.7)"}));
    } else if (built && built->k == TK::Primitive && built->universal == 2) {
      if (value->k != VK::Int) {
        S r(m_);
        put_py_repr(r, value);
        refuse(cat(m_, {label, ": value bound ", repr_of(name, m_), " is ", r, ", not an INTEGER value (X.680 51.4)"}));
      }
    }
    return value;
  }

  // `_contained_subtype` (X.680 51.3): every value of the named type -- its constraint, or MIN..MAX.
  const Con *contained_subtype(std::string_view name, std::string_view context, const Ty *built,
                               std::string_view label) {
    const Ty *target = type_by_name(name);
    if (target->k == TK::Forward) {
      if (!ready(target))
        refuse(cat(m_, {label, ": ", name, " is used as a contained subtype of itself (X.680 51.3)"}));
      target = refusing([&] { return resolve(target, m_); });
    }
    if (context == "value" && built && built->k == TK::Primitive && target->k == TK::Primitive &&
        built->universal != target->universal)
      refuse(cat(m_, {label, ": contained subtype ", name, " is a ", target->name, ", not a subtype of ", built->name,
                      " (X.680 51.3.1)"}));
    bool carries = target->k == TK::Primitive || target->k == TK::SequenceOf || target->k == TK::SetOf;
    const Con *constraint = carries ? target->constraint : nullptr;
    if (!constraint) return run_.pool.make<Con>(CK::Range, m_);
    if (context == "alphabet") {
      if (constraint->k == CK::From) return constraint->inner;
      refuse(cat(m_, {label, ": contained subtype ", name, " inside FROM states no permitted alphabet"}));
    }
    return constraint;
  }

  // `_open_type`: `ANY [DEFINED BY x]` and `CLASS.&field` (X.681 14, 15).
  const Ty *open_type(const LNode *x, std::string_view label) {
    if (x->h2) {
      auto [declared, home] = class_home(x->s2);
      if (!declared)
        refuse(cat(m_, {label, ": information object class ", repr_of(x->s2, m_),
                        " is referenced but never defined in this module"}));
      for (const LNode *field : declared->l1) {
        if (!x->h3 || field->s != x->s3) continue;
        const Table *table = table_for(x, label);
        if (field->f1) {
          Ty *t = run_.pool.make<Ty>(TK::OpenType, m_);
          t->name = cat(m_, {x->s2, x->s3});
          t->table = table;
          t->has_field = true;
          t->field = x->s3;
          governing(x, t->governing);
          return t;
        }
        if (!field->c1)
          refuse(cat(m_, {label, ": ", x->s2, x->s3, " is a value field with no declared type, so it has no encoding"}));
        const Ty *built = home->type(field->c1, label);
        if (table && built->k == TK::Primitive) {
          // X.682 10.6 b): a value field restricted to its column, on `table_values`, never `constraint`
          V<Cell> column(m_);
          for (const Row *row : table->rows)
            if (const Cell *c = row->get(x->s3)) column.push_back(*c);
          if (!column.empty()) {
            Ty *copy = copy_ty(built, run_.pool);
            copy->has_table_values = true;
            copy->table_values = std::move(column);
            built = copy;
          }
        }
        return built;
      }
      refuse(cat(m_, {label, ": ", x->s2, " has no field ", repr_of(x->h3 ? std::string_view(x->s3) : "None", m_)}));
    }
    Ty *t = run_.pool.make<Ty>(TK::OpenType, m_);
    t->name = x->h1 ? cat(m_, {"ANY DEFINED BY ", x->s}) : S("ANY", m_);
    return t;
  }

  // --- X.683 parameterization ------------------------------------------------------------------------------------

  struct TemplateRef {
    const LNode *assignment;
    Lowerer *owner;
  };

  // `_instantiate`: X.683 9.7, the type a parameterized reference denotes.
  const Ty *instantiate(const LNode *ref, std::string_view label) {
    TemplateRef t = template_(ref, label);
    check_arity(t.assignment, ref, label);
    const LNode *body = t.assignment->c1;
    if (!body || body->k != A::TypeAssignment)
      refuse(cat(m_, {label, ": only a parameterized TYPE assignment can be referenced as a type; ", ref->s,
                      " assigns a ", py_type_name(body)}));
    if (t.owner != this) {
      V<LNode *> actuals(m_);
      prelower_all(t.owner, t.assignment, ref, label, actuals);
      Bindings *b = t.owner->bind(t.assignment, actuals, label);
      return t.owner->lower_instance(t.assignment, b, label);
    }
    return lower_instance(t.assignment, bind(t.assignment, ref->l1, label), label);
  }

  void check_arity(const LNode *tmpl, const LNode *ref, std::string_view label) {
    if (ref->l1.size() != tmpl->ss.size())
      refuse(cat(m_, {label, ": ", ref->s, " takes ", big_of(static_cast<long long>(tmpl->ss.size()), m_),
                      " parameter(s), ", big_of(static_cast<long long>(ref->l1.size()), m_), " supplied (X.683 9.6)"}));
  }

  // `_template`: the parameterized assignment a reference names, and the lowerer of its module.
  TemplateRef template_(const LNode *ref, std::string_view label) {
    if (!ref->h2)
      if (const LNode *const *p = parameterized.find(ref->s)) return {*p, this};
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) {
        std::string_view module_name = imported->key(k);
        if (ref->h2 && module_name != ref->s2) continue;
        ModRef *mr = imported->val(k);
        const LNode *inner = mod_node(mr);
        if (!inner) continue;
        if (const LNode *a = first_assignment(inner, A::ParameterizedAssignment, ref->s))
          return {a, child(module_name, mr)};
      }
    if (!ref->h2) {
      std::pair<const LNode *, Lowerer *> found = imported_assignment(ref->s, A::ParameterizedAssignment);
      if (found.first) return {found.first, found.second};
    }
    refuse(cat(m_, {label, ": ", repr_of(ref->s, m_),
                    " is referenced with actual parameters but is not a parameterized assignment of this module or "
                    "of a module it imports (X.683 9.2)"}));
  }

  // `_child`: a lowerer for an imported module, so its templates lower in its own environment.
  Lowerer *child(std::string_view module_name, ModRef *mr) {
    if (mr->sibling) return mr->sibling;
    if (Lowerer **c = children_.find(module_name)) return *c;
    Lowered *lm = mr->lowered;
    Lowerer *c = run_.pool.make<Lowerer>(lm->node, lm->imports, run_);
    for (std::size_t k = 0; k < lm->types->size(); ++k) c->types.set(lm->types->key(k), lm->types->val(k));
    for (std::size_t k = 0; k < lm->enumerations->size(); ++k)
      c->enumerations.set(lm->enumerations->key(k), lm->enumerations->val(k));
    children_.set(module_name, c);
    return c;
  }

  const LNode *governor_of(const LNode *tmpl, std::size_t index) {
    return index < tmpl->l1.size() ? tmpl->l1[index] : nullptr;
  }

  // `_dummy_kind`: what the dummy at `index` stands for (X.683 8.3, 8.4), decided once per template.
  PK dummy_kind(const LNode *tmpl, std::size_t index) {
    S key = cat(m_, {tmpl->s, std::string_view("\0", 1), big_of(static_cast<long long>(index), m_)});
    if (const PK *k = dummy_kinds_.find(key)) return *k;
    if (classifying_.has(key))
      refuse(cat(m_, {tmpl->s, ": dummy ", tmpl->ss[index], " is governed by itself (X.683 8.3)"}));
    classifying_.add(key);
    PK kind;
    try {
      kind = classify_dummy(tmpl, index);
    } catch (...) {
      classifying_.discard(key);
      throw;
    }
    classifying_.discard(key);
    dummy_kinds_.set(key, kind);
    return kind;
  }
  PK classify_dummy(const LNode *tmpl, std::size_t index) {
    std::string_view dummy = tmpl->ss[index];
    const LNode *governor = governor_of(tmpl, index);
    bool lower = !dummy.empty() && dummy[0] >= 'a' && dummy[0] <= 'z';
    if (!governor) return used_as_class(tmpl->c1, dummy) ? PK::Class : PK::Type;
    if (governor->k == A::TypeRef && !governor->h2) {
      std::string_view other = governor->s;
      auto at = std::find(tmpl->ss.begin(), tmpl->ss.end(), other);
      if (at != tmpl->ss.end()) {
        PK governed = dummy_kind(tmpl, static_cast<std::size_t>(at - tmpl->ss.begin()));
        if (governed == PK::Class) return lower ? PK::Object : PK::ObjectSet;
        return lower ? PK::Value : PK::ValueSet;
      }
      if (class_(other)) return lower ? PK::Object : PK::ObjectSet;
    }
    return lower ? PK::Value : PK::ValueSet;
  }
  // `_used_as_class`: whether a template body uses `dummy` as an information object class (`dummy.&f`).
  static bool used_as_class(const LNode *x, std::string_view dummy) {
    if (!x) return false;
    if (x->k == A::OpenTypeNode) return (x->h2 && x->s2 == dummy) || (x->c1 && used_as_class(x->c1, dummy));
    if (x->k == A::Name || x->k == A::Constraint || x->k == A::PreLowered) return false;
    if (used_as_class(x->c1, dummy) || used_as_class(x->c2, dummy)) return true;
    for (const V<LNode *> *l : {&x->l1, &x->l2, &x->l3})
      for (const LNode *y : *l)
        if (used_as_class(y, dummy)) return true;
    return false;
  }

  // `_class`: a class definition visible here -- this module's, an imported module's, or one of X.681's useful
  // classes; an alias the parser could not fill in is the class it names, under its own name (X.681 9.1).
  const LNode *class_(std::string_view name, const V<S> *via = nullptr) { return class_home(name, via).first; }

  // `_class_home`: `class_`'s definition with the lowerer of the module that wrote its fields -- a value field's
  // declared type is a reference in that module (S1AP's `&id ProtocolIE-ID`, written in S1AP-Containers).
  std::pair<const LNode *, Lowerer *> class_home(std::string_view name, const V<S> *via = nullptr) {
    auto in_via = [&](std::string_view n) {
      if (via)
        for (const S &v : *via)
          if (v == n) return true;
      return false;
    };
    auto extended = [&](std::string_view n) {
      V<S> *next = run_.pool.make<VS>(m_);
      if (via)
        for (const S &v : *via) next->push_back(S(v, m_));
      next->push_back(S(n, m_));
      return static_cast<const V<S> *>(next);
    };
    const LNode *const *own = classes.find(name);
    const LNode *found = own ? *own : nullptr;
    if (!found && !in_via(name)) {
      std::pair<const LNode *, Lowerer *> imp = imported_assignment(name, A::ClassAssignment);
      if (imp.first) return imp.second->class_home(name, extended(name));
    }
    if (!found) {
      const LNode *const *p = run_.predefined.find(name);
      found = p ? *p : nullptr;
    }
    if (found && found->h2 && found->l1.empty()) {
      if (in_via(name)) {
        S msg = cat(m_, {"class ", name, " is defined in terms of itself: "});
        if (via)
          for (const S &v : *via) {
            msg += v;
            msg += " -> ";
          }
        msg += name;
        refuse(std::move(msg));
      }
      std::pair<const LNode *, Lowerer *> target = class_home(found->s2, extended(name));
      if (!target.first) return {nullptr, this};
      LNode *copy = copy_node(target.first, run_.pool);
      copy->s = name;
      copy->s2 = found->s2;
      copy->h2 = true;
      return {copy, target.second};
    }
    return {found, this};
  }
  struct VS : Obj, V<S> {
    explicit VS(Mem *m) : V<S>(m) {}
  };

  Bindings *bind(const LNode *tmpl, const V<LNode *> &actuals, std::string_view label) {
    Bindings *out = run_.pool.make<Bindings>(run_.pool);
    S where = cat(m_, {label, "[", tmpl->s, "]"});
    for (std::size_t k = 0; k < tmpl->ss.size() && k < actuals.size(); ++k)
      out->set(tmpl->ss[k], binding(tmpl, k, actuals[k], where, out));
    return out;
  }

  Binding *make_binding(PK kind) {
    Binding *b = run_.pool.make<Binding>(m_);
    b->kind = kind;
    return b;
  }

  // `_binding`: one dummy bound, checked against what it stands for (X.683 9.6).
  Binding *binding(const LNode *tmpl, std::size_t index, const LNode *actual, std::string_view label,
                   Bindings *bound) {
    std::string_view dummy = tmpl->ss[index];
    PK kind = dummy_kind(tmpl, index);
    const LNode *governor = governor_of(tmpl, index);
    if (bound && governor && governor->k == A::TypeRef && !governor->h2 &&
        std::find(tmpl->ss.begin(), tmpl->ss.end(), governor->s) != tmpl->ss.end() && bound->has(governor->s)) {
      // X.683 8.3 a DummyGovernor: what the earlier dummy is bound to, the class or type it names here
      const Binding *held = *bound->find(governor->s);
      if (held->kind == PK::Class) {
        LNode *g = lnode(A::TypeRef, run_.pool);
        g->s = held->name;
        governor = g;
      } else if (held->kind == PK::Type || held->kind == PK::ValueSet) {
        governor = as_type(held, governor->s);
      }
    }
    S where = cat(m_, {label, ": the actual for ", dummy});
    if (actual && actual->k == A::PreLowered) return adopt(kind, governor, actual, where);
    if (kind == PK::Type) {
      const LNode *a = actual;
      if (a && a->k == A::Name) {
        LNode *r = lnode(A::TypeRef, run_.pool);
        r->s = a->s;
        a = r;
      }
      if ((a && a->k == A::BracedActual) || is_value_node(a)) refuse(cat(m_, {where, " must be a type (X.683 9.6)"}));
      Binding *b = make_binding(PK::Type);
      b->node = a;
      b->key = cat(m_, {"type:", key_of(a, m_)});
      return b;
    }
    if (kind == PK::Value) {
      const LNode *v = actual;
      if (v && v->k == A::Name) {
        LNode *r = lnode(A::RefValue, run_.pool);
        r->s = v->s;
        v = r;
      } else if (v && v->k == A::BracedActual) {
        v = reparse_value(v->s, where);
      } else if (v && v->k == A::Builtin && v->s == "NULL") {
        v = lnode(A::NullValue, run_.pool);  // NULL is both a type and a value; the governor decides
      } else if (!is_value_node(v)) {
        refuse(cat(m_, {where, " must be a value (X.683 9.6)"}));
      }
      const Ty *governed = type(governor, cat(m_, {where, " governor"}));
      const Val *value = this->value(v, governed, where);
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->pk = PK::Value;
      pre->val = const_cast<Val *>(value);
      pre->s2 = key_of(value, m_);
      Binding *b = make_binding(PK::Value);
      b->node = pre;
      b->key = cat(m_, {"value:", key_of(value, m_)});
      return b;
    }
    if (kind == PK::ValueSet) {
      const Con *element = nullptr;
      if (actual && actual->k == A::BracedActual) {
        element = reparse_value_set(actual->s, where);
      } else if (actual && (actual->k == A::Name || actual->k == A::TypeRef)) {
        Con *c = run_.pool.make<Con>(CK::TypeRef, m_);
        c->name = actual->s;
        element = c;
      } else {
        refuse(cat(m_, {where, " must be a value set (X.683 9.6)"}));
      }
      if (!element) element = run_.pool.make<Con>(CK::Range, m_);  // the model cannot narrow it
      Binding *b = make_binding(PK::ValueSet);
      b->node = constrained(governor, element);
      b->element = element;
      b->key = cat(m_, {"valueset:", key_of(element, m_), "/", key_of(governor, m_)});
      return b;
    }
    if (kind == PK::Class) {
      bool is_str = actual && (actual->k == A::Name || (actual->k == A::TypeRef && !actual->h2));
      if (!is_str || !class_(actual->s)) refuse(cat(m_, {where, " must be an information object class (X.683 9.6)"}));
      Binding *b = make_binding(PK::Class);
      b->has_name = true;
      b->name = actual->s;
      b->key = cat(m_, {"class:", actual->s});
      return b;
    }
    // an object or an object set
    std::string_view class_name = governor && governor->k == A::TypeRef ? std::string_view(governor->s) : "";
    bool has_class = governor && governor->k == A::TypeRef;
    S name(m_);
    if (actual && actual->k == A::BracedActual) {
      name = register_inline(kind, actual->s, has_class ? &class_name : nullptr, where);
    } else if (actual && actual->k == A::ParameterizedRef) {
      name = object_instance(actual, where);
    } else if (actual && (actual->k == A::Name || actual->k == A::TypeRef)) {
      name = actual->s;
      bool known = kind == PK::ObjectSet ? object_sets.has(name) : objects.has(name);
      if (!known && !tables_.has(name) && !prebuilt_rows_.has(name))
        refuse(cat(m_, {where, " must be ", kind == PK::ObjectSet ? "an object set" : "an object", "; ",
                        repr_of(name, m_), " is not one (X.683 9.6)"}));
    } else {
      refuse(cat(m_, {where, " must be an object or object set (X.683 9.6)"}));
    }
    Binding *b = make_binding(kind);
    b->has_name = true;
    b->name = name;
    b->key = cat(m_, {pk_name(kind), ":", name});
    return b;
  }
  LNode *constrained(const LNode *governor, const Con *element) {
    LNode *c = lnode(A::Constrained, run_.pool);
    c->c1 = const_cast<LNode *>(governor);
    LNode *e = lnode(A::Constraint, run_.pool);
    e->con = const_cast<Con *>(element);
    c->l1.push_back(e);
    return c;
  }

  // `_Binding.as_type` / `as_value` / `as_name` / `as_actual`.
  const LNode *as_type(const Binding *b, std::string_view dummy) {
    if (b->kind == PK::Type || b->kind == PK::ValueSet) return b->node;
    refuse(cat(m_, {"dummy ", dummy, " stands for a ", pk_name(b->kind), ", not a type (X.683 9.6)"}));
  }
  const LNode *as_value(const Binding *b, std::string_view dummy) {
    if (b->kind == PK::Value) return b->node;
    refuse(cat(m_, {"dummy ", dummy, " stands for a ", pk_name(b->kind), ", not a value (X.683 9.6)"}));
  }
  std::string_view as_name(const Binding *b, std::string_view dummy, std::initializer_list<PK> kinds) {
    bool ok = false;
    for (PK k : kinds) ok = ok || k == b->kind;
    if (ok && b->has_name) return b->name;
    S msg = cat(m_, {"dummy ", dummy, " stands for a ", pk_name(b->kind), ", where "});
    bool first = true;
    for (PK k : kinds) {
      if (!first) msg += " or ";
      first = false;
      msg += pk_name(k);
    }
    msg += " is required (X.683 9.6)";
    refuse(std::move(msg));
  }
  const LNode *as_actual(const Binding *b) {
    if (b->kind == PK::ValueSet) {
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->pk = PK::ValueSet;
      pre->vset = const_cast<Con *>(b->element);
      pre->s2 = b->key;
      return pre;
    }
    if (b->has_name) {
      LNode *n = lnode(A::Name, run_.pool);
      n->s = b->name;
      return n;
    }
    return b->node;
  }

  // `_adopt`: an actual another module lowered (X.683 9.8), bound under a content-addressed name.
  Binding *adopt(PK kind, const LNode *governor, const LNode *actual, std::string_view where) {
    if (actual->pk != kind)
      refuse(cat(m_, {where, " must be a ", pk_name(kind), ", not a ", pk_name(actual->pk), " (X.683 9.6)"}));
    S key = cat(m_, {"pre:", pk_name(kind), ":", actual->s2});
    Binding *b = make_binding(kind);
    b->key = key;
    if (kind == PK::Type || kind == PK::Value) {
      b->node = actual;
      return b;
    }
    if (kind == PK::ValueSet) {
      b->node = constrained(governor, actual->vset);
      b->element = actual->vset;
      return b;
    }
    S name = synthetic("Imported", key);
    if (kind == PK::Class) {
      if (!classes.has(name)) {
        LNode *copy = copy_node(actual->cls, run_.pool);
        copy->s = name;
        classes.set(name, copy);
      }
    } else if (kind == PK::ObjectSet) {
      if (!tables_.has(name)) tables_.set(name, actual->table);
    } else if (!prebuilt_rows_.has(name)) {
      prebuilt_rows_.set(name, actual->row);
    }
    b->has_name = true;
    b->name = name;
    return b;
  }

  // `_prelower_all`: each actual lowered HERE, where it is written, for a template of another module.
  void prelower_all(Lowerer *owner, const LNode *tmpl, const LNode *ref, std::string_view label, V<LNode *> &out) {
    struct Written {
      std::string_view param;
      PK kind;
      const LNode *actual;
      const LNode *held;
    };
    V<Written> written(m_);
    S where = cat(m_, {label, "[", ref->s, "]"});
    for (std::size_t index = 0; index < ref->l1.size(); ++index) {
      const LNode *actual = ref->l1[index];
      PK kind = owner->dummy_kind(tmpl, index);
      const LNode *governor = owner->governor_of(tmpl, index);
      if (governor && governor->k == A::TypeRef && !governor->h2) {
        const Written *held = nullptr;  // the latest actual written for that dummy (a dict)
        for (const Written &w : written)
          if (w.param == governor->s) held = &w;
        if (held) {
          if (held->kind == PK::Class) {
            LNode *g = lnode(A::TypeRef, run_.pool);
            g->s = held->actual && held->actual->k == A::TypeRef ? held->actual->s : held->actual->s;
            governor = g;
          } else if (held->kind == PK::Type || held->kind == PK::ValueSet) {
            governor = held->held;
          }
        }
      }
      out.push_back(prelower(kind, governor, owner, actual, where));
      written.push_back(Written{tmpl->ss[index], kind, actual, out.back()});
    }
  }

  // `_prelower`: one actual, lowered in this module for a template of `owner`'s.
  LNode *prelower(PK kind, const LNode *governor, Lowerer *owner, const LNode *actual, std::string_view label) {
    std::string_view here = node->s;
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = kind;
    if (kind == PK::Type) {
      const LNode *n = actual;
      if (n && n->k == A::Name) {
        LNode *r = lnode(A::TypeRef, run_.pool);
        r->s = n->s;
        n = r;
      }
      Peeled p = peel_tag(n, run_.pool);
      const Ty *built = type(p.inner, label);
      if (p.tagged) {
        pre->has_tag = true;
        pre->tag_cls = p.cls;
        pre->tag_num = p.number;
        pre->tag_explicit = explicit_(p.mode, built);
      }
      pre->ty = const_cast<Ty *>(built);
      pre->s2 = cat(m_, {here, ":", key_of(n, m_)});
      return pre;
    }
    if (kind == PK::Value) {
      const LNode *v = actual;
      if (v && v->k == A::Name) {
        LNode *r = lnode(A::RefValue, run_.pool);
        r->s = v->s;
        v = r;
      } else if (v && v->k == A::BracedActual) {
        v = reparse_value(v->s, label);
      } else if (v && v->k == A::Builtin && v->s == "NULL") {
        v = lnode(A::NullValue, run_.pool);
      }
      const Ty *governed = owner->type(governor, cat(m_, {label, " governor"}));
      const Val *value = this->value(v, governed, label);
      pre->val = const_cast<Val *>(value);
      pre->s2 = key_of(value, m_);
      return pre;
    }
    if (kind == PK::ValueSet) {
      const Con *element;
      if (actual && actual->k == A::BracedActual) {
        element = reparse_value_set(actual->s, label);
      } else {
        Con *c = run_.pool.make<Con>(CK::TypeRef, m_);
        c->name = node_name(actual, m_);
        element = c;
      }
      if (!element) element = run_.pool.make<Con>(CK::Range, m_);  // as `_binding` does: the model cannot narrow it
      element = resolve_constraint(element, owner->type(governor, label), label);
      pre->vset = const_cast<Con *>(element);
      pre->s2 = cat(m_, {here, ":", key_of(element, m_)});
      return pre;
    }
    if (kind == PK::Class) {
      bool is_str = actual && (actual->k == A::Name || actual->k == A::TypeRef);
      const LNode *found = is_str ? class_(actual->s) : nullptr;
      if (!found) {
        S shown(m_);
        if (is_str) put_repr(shown, actual->s);
        else shown += py_type_name(actual);
        refuse(cat(m_, {label, ": ", shown, " is not an information object class (X.683 9.6)"}));
      }
      pre->cls = found;
      pre->s2 = cat(m_, {here, ":class:", actual->s});
      return pre;
    }
    std::string_view class_name = governor && governor->k == A::TypeRef ? std::string_view(governor->s) : "";
    bool has_class = governor && governor->k == A::TypeRef;
    S name(m_);
    if (actual && actual->k == A::BracedActual) name = register_inline(kind, actual->s, has_class ? &class_name : nullptr, label);
    else if (actual && actual->k == A::ParameterizedRef) name = object_instance(actual, label);
    else name = node_name(actual, m_);
    if (kind == PK::ObjectSet) {
      pre->table = const_cast<Table *>(object_set_table(name, label));
      pre->s2 = cat(m_, {here, ":set:", name});
      return pre;
    }
    const LNode *const *obj = objects.find(name);
    if (!obj) refuse(cat(m_, {label, ": ", repr_of(name, m_), " is not an object (X.683 9.6)"}));
    const LNode *o = *obj;
    pre->row = row(settings_of(o, label), o->s2, label);
    pre->s2 = cat(m_, {here, ":obj:", name});
    return pre;
  }

  // `_lower_instance`: an instance memoised under its structural key; a template naming itself with the same
  // actuals is a recursive type, a lazy reference to the instance being built.
  const Ty *lower_instance(const LNode *tmpl, Bindings *bindings, std::string_view label) {
    S key = cat(m_, {node->s, ".", tmpl->s, "{"});
    for (std::size_t k = 0; k < bindings->size(); ++k) {
      if (k) key += ",";
      key += bindings->val(k)->key;
    }
    key += "}";
    if (Ty **built = instances_.find(key)) return *built;
    S shown = cat(m_, {tmpl->s, "{...}"});
    if (instances_in_progress_.has(key)) return forward(key, &instances_, shown);
    if (instances_in_progress_.count() >= kMaxInstanceDepth)
      refuse(cat(m_, {label, ": instantiating ", tmpl->s, " nests 64 templates deep; a template whose recursive "
                             "reference changes its own actuals denotes an infinite family of types (X.683 9.7)"}));
    const LNode *substituted = substitute(tmpl->c1->c1, bindings);
    instances_in_progress_.add(key);
    instance_bodies_.set(key, substituted);
    building_.push_back(Building{S(key, m_), S(shown, m_)});
    V<IncKey> including(std::move(including_), m_);  // an instance: its recursion is a Reference
    including_.clear();
    const Ty *built;
    try {
      built = type(substituted, cat(m_, {label, "[", tmpl->s, "]"}));
    } catch (...) {
      instances_in_progress_.discard(key);
      instance_bodies_.set(key, nullptr);
      building_.pop_back();
      including_ = std::move(including);
      throw;
    }
    instances_in_progress_.discard(key);
    instance_bodies_.set(key, nullptr);
    building_.pop_back();
    including_ = std::move(including);
    instances_.set(key, const_cast<Ty *>(built));
    return built;
  }

  // `_object_instance`: a parameterized object or object set instantiated; its content-addressed name.
  S object_instance(const LNode *ref, std::string_view label) {
    TemplateRef t = template_(ref, label);
    check_arity(t.assignment, ref, label);
    const LNode *body = t.assignment->c1;
    if (!body || (body->k != A::ObjectSetAssignment && body->k != A::ObjectAssignment))
      refuse(cat(m_, {label, ": ", ref->s, " is a parameterized ", py_type_name(body),
                      ", used where an object or object set is required (X.683 9.2)"}));
    if (t.owner != this) {
      V<LNode *> actuals(m_);
      prelower_all(t.owner, t.assignment, ref, label, actuals);
      Bindings *b = t.owner->bind(t.assignment, actuals, label);
      S name = t.owner->object_instance_bound(t.assignment, b, label);
      S key = cat(m_, {t.owner->node->s, ":", name});
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->s2 = key;
      if (body->k == A::ObjectSetAssignment) {
        pre->pk = PK::ObjectSet;
        pre->table = const_cast<Table *>(t.owner->object_set_table(name, label));
        return S(adopt(PK::ObjectSet, nullptr, pre, label)->name, m_);
      }
      const LNode *obj = *t.owner->objects.find(name);
      pre->pk = PK::Object;
      pre->row = t.owner->row(t.owner->settings_of(obj, label), obj->s2, label);
      return S(adopt(PK::Object, nullptr, pre, label)->name, m_);
    }
    return object_instance_bound(t.assignment, bind(t.assignment, ref->l1, label), label);
  }

  S object_instance_bound(const LNode *tmpl, Bindings *bindings, std::string_view label) {
    S key = cat(m_, {tmpl->s, "{"});
    for (std::size_t k = 0; k < bindings->size(); ++k) {
      if (k) key += ",";
      key += bindings->val(k)->key;
    }
    key += "}";
    S name = synthetic(tmpl->s, key);
    const LNode *body = substitute(tmpl->c1, bindings);
    if (body->k == A::ObjectSetAssignment) {
      if (!object_sets.has(name)) {
        LNode *copy = copy_node(body, run_.pool);
        copy->s = name;
        copy->l1.clear();
        for (const LNode *e : body->l1) copy->l1.push_back(const_cast<LNode *>(set_element(e, label)));
        object_sets.set(name, copy);
      }
    } else if (!objects.has(name)) {
      LNode *copy = copy_node(body, run_.pool);
      copy->s = name;
      objects.set(name, copy);
    }
    return name;
  }

  // `_set_element`: a parameterized reference inside an object set becomes the instance's name.
  const LNode *set_element(const LNode *e, std::string_view label) {
    if (e && e->k == A::ParameterizedRef) {
      LNode *n = lnode(A::Name, run_.pool);
      n->s = object_instance(e, label);
      return n;
    }
    return e;
  }

  // `_synthetic`: a content-addressed name no assignment of the module can share.
  S synthetic(std::string_view prefix, std::string_view key) {
    S stem(m_);
    for (char c : prefix) stem.push_back(is_ascii_alnum(static_cast<unsigned char>(c)) ? c : '-');
    std::size_t b = 0, e = stem.size();
    while (b < e && stem[b] == '-') ++b;
    while (e > b && stem[e - 1] == '-') --e;
    stem = S(std::string_view(stem).substr(b, e - b), m_);
    if (stem.empty()) stem = std::string_view("X");
    S collapsed(m_);
    for (char c : stem)
      if (!(c == '-' && !collapsed.empty() && collapsed.back() == '-')) collapsed.push_back(c);
    S name = cat(m_, {"Bcir-", collapsed, "-", sha16(key, m_)});
    if (assignments.has(name) || parameterized.has(name))
      refuse(cat(m_, {"the module assigns ", repr_of(name, m_), ", a name the front end reserves"}));
    return name;
  }

  // `_register_inline`: an object or object set written as a braced actual, registered once by content.
  S register_inline(PK kind, std::string_view raw, const std::string_view *class_name, std::string_view label) {
    if (!class_name || !class_(*class_name))
      refuse(cat(m_, {label, ": a braced ", pk_name(kind), " needs its class as the governor"}));
    S name = synthetic("Inline", cat(m_, {pk_name(kind), std::string_view("\0", 1), *class_name,
                                          std::string_view("\0", 1), raw}));
    if (kind == PK::ObjectSet && !object_sets.has(name)) {
      V<LNode *> elements(m_);
      bool extensible = reparse_object_set(raw, label, *class_name, elements);
      LNode *a = lnode(A::ObjectSetAssignment, run_.pool);
      a->s = name;
      a->s2 = *class_name;
      a->s3 = raw;
      for (const LNode *e : elements) a->l1.push_back(const_cast<LNode *>(set_element(e, label)));
      a->f1 = extensible;
      object_sets.set(name, a);
    } else if (kind == PK::Object && !objects.has(name)) {
      LNode *a = lnode(A::ObjectAssignment, run_.pool);
      reparse_object(raw, label, class_name, a->l1);
      a->s = name;
      a->s2 = *class_name;
      a->s3 = raw;
      objects.set(name, a);
    }
    return name;
  }

  // --- `_reparse`: a braced actual or an object's text read in the production its dummy names (X.683 9.6) ----------

  // A class definition as the parser reads one of its objects by (`classes_seen` / `class_lookup`).
  const ClassInfo *class_info(const LNode *cls) {
    if (!cls) return nullptr;
    for (std::size_t k = 0; k < info_nodes_.size(); ++k)
      if (info_nodes_[k] == cls) return infos_[k];
    struct Info : Obj, ClassInfo {
      explicit Info(Mem *m) : ClassInfo{V<FieldInfo>(m), V<S>(m)} {}
    };
    Info *info = run_.pool.make<Info>(m_);
    for (const LNode *f : cls->l1)
      info->fields.push_back(FieldInfo{S(f->s, m_), S(f->s2, m_), S(f->s3, m_), f->f1, f->h3});
    for (const S &w : cls->ss) info->syntax.push_back(S(w, m_));
    info_nodes_.push_back(cls);
    infos_.push_back(info);
    return info;
  }
  static const ClassInfo *lookup_hook(void *self, std::string_view name) {
    Lowerer *l = static_cast<Lowerer *>(self);
    return l->class_info(l->class_(name));
  }

  struct Reread {
    Reread(Lowerer &l, std::string_view raw, std::string_view label) : cps(l.m_), source(cat(l.m_, {label, "<actual>"})) {
      decode_utf8(reinterpret_cast<const unsigned char *>(raw.data()), raw.size(), cps);
      Lexer lex(cps, source, l.m_);
      parser = l.run_.pool.make<Held>(lex.tokens(), source, l.m_);
      parser->p.set_class_lookup(&Lowerer::lookup_hook, &l);
    }
    struct Held : Obj {
      Held(V<Tok> tokens, std::string_view source, Mem *m) : p(std::move(tokens), source, m, false) {}
      Parser p;
    };
    V<char32_t> cps;
    S source;
    Held *parser = nullptr;
  };
  [[noreturn]] void not_a(std::string_view label, std::string_view raw, const char *production, const S &why) {
    refuse(cat(m_, {label, ": the braced actual ", repr_of(raw, m_), " is not a ", production, ": ", why}));
  }
  void at_end(Reread &r, std::string_view label, std::string_view raw, const char *production) {
    if (r.parser->p.cur().kind != K::End)
      refuse(cat(m_, {label, ": the braced actual ", repr_of(raw, m_), " has text after the ", production}));
  }
  bool reparse_object_set(std::string_view raw, std::string_view label, std::string_view class_name,
                          V<LNode *> &out) {
    Reread r(*this, raw, label);
    const ClassInfo *cls = class_name.empty() ? nullptr : class_info(class_(class_name));
    V<Node *> elements(m_);
    bool extensible = false;
    try {
      extensible = r.parser->p.reparse_object_set(cls, elements);
    } catch (const Syntax &exc) {
      not_a(label, raw, "object-set", exc.message);
    }
    at_end(r, label, raw, "object-set");
    for (const Node *e : elements) out.push_back(from_node(e, run_.pool));
    return extensible;
  }
  void reparse_object(std::string_view raw, std::string_view label, const std::string_view *class_name,
                      V<LNode *> &out) {
    Reread r(*this, raw, label);
    const ClassInfo *cls = class_name && !class_name->empty() ? class_info(class_(*class_name)) : nullptr;
    V<Node *> settings(m_);
    try {
      r.parser->p.reparse_object(cls, settings);
    } catch (const Syntax &exc) {
      not_a(label, raw, "object", exc.message);
    }
    at_end(r, label, raw, "object");
    for (const Node *s : settings) out.push_back(from_node(s, run_.pool));
  }
  const LNode *reparse_value(std::string_view raw, std::string_view label) {
    Reread r(*this, raw, label);
    const Node *v = nullptr;
    try {
      v = r.parser->p.parse_value();
    } catch (const Syntax &exc) {
      not_a(label, raw, "value", exc.message);
    }
    at_end(r, label, raw, "value");
    return from_node(v, run_.pool);
  }
  const Con *reparse_value_set(std::string_view raw, std::string_view label) {
    Reread r(*this, raw, label);
    const Node *v = nullptr;
    try {
      v = r.parser->p.reparse_value_set();
    } catch (const Syntax &exc) {
      not_a(label, raw, "value-set", exc.message);
    }
    at_end(r, label, raw, "value-set");
    return v ? con_of(v, run_.pool) : nullptr;
  }

  // `_encoded_by` (X.682 11.2): the ENCODED BY value, which shall be an OBJECT IDENTIFIER.
  bool encoded_by(const LNode *x, std::string_view label, V<S> &arcs) {
    if (!x) return false;
    if (x->k == A::OidValue) {
      oid(x, arcs);
      return true;
    }
    if (x->k == A::BracedValue && x->p2 && !x->l2.empty()) {
      LNode *o = lnode(A::OidValue, run_.pool);
      o->l1.assign(x->l2.begin(), x->l2.end());
      oid(o, arcs);
      return true;
    }
    refuse(cat(m_, {label, ": ENCODED BY takes an object identifier value (X.682 11.2)"}));
  }

  // --- X.681 associated tables (X.682 10) ----------------------------------------------------------------------

  const Table *table_for(const LNode *x, std::string_view label) {
    const LNode *table = x->c1;
    if (!table) return nullptr;
    if (table->c1) return object_set_table(spec_set(table->c1, x->s2, label), label);
    return object_set_table(table->s, label);
  }

  // `_spec_set` (X.682 10.3): a table constraint's ObjectSet written in place, registered by content.
  S spec_set(const LNode *spec, std::string_view class_name, std::string_view label) {
    V<const LNode *> elements(m_);
    for (const LNode *e : spec->l1) elements.push_back(set_element(e, label));
    S key("[", m_);
    put_json(key, class_name);
    key += ",[";
    for (std::size_t k = 0; k < elements.size(); ++k) {
      if (k) key += ",";
      put_key(key, elements[k]);
    }
    key += "],";
    key += spec->f1 ? "true" : "false";
    key += "]";
    S name = synthetic("Spec", key);
    if (!object_sets.has(name)) {
      LNode *a = lnode(A::ObjectSetAssignment, run_.pool);
      a->s = name;
      a->s2 = class_name;
      for (const LNode *e : elements) a->l1.push_back(const_cast<LNode *>(e));
      a->f1 = spec->f1;
      object_sets.set(name, a);
    }
    return name;
  }

  // `_object_set_table`: one object set's associated table, references and unions resolved.
  const Table *object_set_table(std::string_view name_in, std::string_view label) {
    S name(name_in, m_);
    if (const Table *const *t = tables_.find(name)) return *t;
    const LNode *const *found = object_sets.find(name);
    if (!found) {
      std::pair<const LNode *, Lowerer *> imp = imported_assignment(name, A::ObjectSetAssignment);
      if (imp.first) {  // an imported set: its table is built in its own module
        const Table *t = imp.second->object_set_table(imp.first->s, label);
        tables_.set(name, t);
        return t;
      }
      refuse(cat(m_, {label, ": table constraint names object set ", repr_of(name, m_),
                      ", which this module does not define (X.682 10.4)"}));
    }
    const LNode *assignment = *found;
    V<const LNode *> elements(m_);
    bool extensible = set_body(assignment, label, elements);
    Table *placeholder = run_.pool.make<Table>(m_);
    placeholder->object_class = assignment->s2;
    placeholder->extensible = extensible;
    tables_.set(name, placeholder);
    V<const Row *> rows(m_);
    auto splice = [&](const Table *inner) {
      for (const Row *r : inner->rows) rows.push_back(r);
      extensible = extensible || inner->extensible;
    };
    for (const LNode *element : elements) {
      S ename(m_);
      bool is_name = false;
      if (element && element->k == A::ParameterizedRef) {
        ename = object_instance(element, label);
        is_name = true;
      } else if (element && element->k == A::Name) {
        ename = element->s;
        is_name = true;
      }
      if (element && element->k == A::ObjectFieldRef) {
        bool inner_ext = objects_from_object(element, label, rows);
        extensible = extensible || inner_ext;
        continue;
      }
      if (is_name && std::string_view(ename).find('.') != std::string_view::npos) {
        // X.680 14.6: `Module.Name`, an external reference (the parser's `object_reference`)
        bool inner_ext = external_set_element(ename, label, rows);
        extensible = extensible || inner_ext;
        continue;
      }
      if (is_name) {
        if (const Row *const *pre = prebuilt_rows_.find(ename)) {  // an object lowered in another module
          rows.push_back(*pre);
          continue;
        }
        if (tables_.has(ename) && !object_sets.has(ename)) {  // a set lowered in another module
          splice(*tables_.find(ename));
          continue;
        }
        if (object_sets.has(ename)) {  // X.681 12.5: spliced in, its extension marker inherited
          splice(object_set_table(ename, label));
          continue;
        }
        const LNode *const *obj = objects.find(ename);
        if (!obj) {
          std::pair<const LNode *, Lowerer *> set = imported_assignment(ename, A::ObjectSetAssignment);
          if (set.first) {
            splice(set.second->object_set_table(set.first->s, label));
            continue;
          }
          std::pair<const LNode *, Lowerer *> o = imported_assignment(ename, A::ObjectAssignment);
          if (o.first) {
            rows.push_back(o.second->row(o.second->settings_of(o.first, label), o.first->s2, label));
            continue;
          }
          refuse(cat(m_, {label, ": object set ", repr_of(name, m_), " references ", repr_of(ename, m_),
                          ", which is neither a defined object nor a defined object set"}));
        }
        rows.push_back(row(settings_of(*obj, label), assignment->s2, label));
        continue;
      }
      rows.push_back(row(element ? element->l1 : empty_, assignment->s2, label));  // an inline object
    }
    Table *table = run_.pool.make<Table>(m_);
    table->object_class = assignment->s2;
    table->rows = std::move(rows);
    table->extensible = extensible;
    tables_.set(name, table);
    return table;
  }

  // `_set_body`: an object set's elements and extension marker. The parser reads a set's body in its class's syntax
  // only when it has seen the class; a set of an imported class written in that class's WITH SYNTAX (RFC 5912's
  // `HashAlgorithms DIGEST-ALGORITHM ::= { { IDENTIFIER id-sha1 PARAMS TYPE NULL ARE preferredPresent } | ... }`) is
  // kept as its text and read here, where the class is visible (X.681 12.1) -- never taken as an empty, inextensible
  // set.
  bool set_body(const LNode *assignment, std::string_view label, V<const LNode *> &out) {
    std::string_view body = ascii_strip(assignment->s3);
    S compact(m_);
    for (char c : body)
      if (c != ' ') compact.push_back(c);
    if (!assignment->l1.empty() || assignment->f1 || body.empty() || body[0] != '{' || compact == "{}") {
      for (const LNode *e : assignment->l1) out.push_back(e);
      return assignment->f1;
    }
    V<LNode *> elements(m_);
    bool extensible = reparse_object_set(body, label, assignment->s2, elements);
    for (const LNode *e : elements) out.push_back(e);
    return extensible;
  }
  static std::string_view ascii_strip(std::string_view s) {
    auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f'); };
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
  }

  // `_objects_from_object` (X.681 15): the rows an object set gains from `obj.&field[.&field...]` -- the object or
  // object set an object field of `obj` holds, read in the class the field governs (X.681 9.10, 9.11), appended to
  // `rows`; returns its extension marker. An OPTIONAL object field the object does not set contributes no row.
  bool objects_from_object(const LNode *ref, std::string_view label, V<const Row *> &rows) {
    std::pair<const LNode *, Lowerer *> held = object_named(ref->s, label);
    const LNode *obj = held.first;
    Lowerer *owner = held.second;
    S path(ref->s, m_);
    for (const S &f : ref->ss) {
      path += '.';
      path += f;
    }
    for (std::size_t index = 0; index < ref->ss.size(); ++index) {
      std::string_view field_name = ref->ss[index];
      const LNode *cls = owner->class_(obj->s2);
      const LNode *spec = nullptr;
      if (cls)
        for (const LNode *f : cls->l1)
          if (f->s == field_name) {
            spec = f;
            break;
          }
      if (!spec || (spec->s2 != "object" && spec->s2 != "object-set") || !spec->h3 || spec->s3.empty())
        refuse(cat(m_, {label, ": ", path, ": ", field_name, " is not an object or object set field of ", obj->s2,
                        " (X.681 15.2)"}));
      const LNode *setting = nullptr;
      for (const LNode *s : owner->settings_of(obj, label))
        if (s->s == field_name) {
          setting = s;
          break;
        }
      if (!setting) return false;  // an OPTIONAL field left unset: the set it denotes is empty
      std::string_view raw = ascii_strip(setting->c1 && setting->c1->k == A::ObjectsSetting
                                             ? std::string_view(setting->c1->s2)
                                             : std::string_view());
      bool last = index + 1 == ref->ss.size();
      std::string_view governor = spec->s3;
      if (spec->s2 == "object-set") {
        if (!last)
          refuse(cat(m_, {label, ": ", path, ": a field of an object set is not an object (X.681 15.3)"}));
        V<LNode *> elements(m_);
        bool extensible = owner->reparse_object_set(raw, label, governor, elements);
        S key("[", m_);  // `_key((spec.governor, raw))`
        put_json(key, governor);
        key += ",";
        put_json(key, raw);
        key += "]";
        S name = owner->synthetic("FromObject", key);
        if (!owner->object_sets.has(name)) {
          LNode *a = lnode(A::ObjectSetAssignment, run_.pool);
          a->s = name;
          a->s2 = governor;
          a->s3 = raw;
          for (LNode *e : elements) a->l1.push_back(e);
          a->f1 = extensible;
          owner->object_sets.set(name, a);
        }
        const Table *table = owner->object_set_table(name, label);
        for (const Row *r : table->rows) rows.push_back(r);
        return table->extensible;
      }
      if (!raw.empty() && raw[0] == '{') {
        LNode *inline_obj = lnode(A::ObjectAssignment, run_.pool);
        owner->reparse_object(raw, label, &governor, inline_obj->l1);
        inline_obj->s = cat(m_, {ref->s, ".", field_name});
        inline_obj->s2 = governor;
        inline_obj->s3 = raw;
        obj = inline_obj;
      } else {
        held = owner->object_named(raw, label);
        obj = held.first;
        owner = held.second;
      }
      if (last) {
        rows.push_back(owner->row(owner->settings_of(obj, label), governor, label));
        return false;
      }
    }
    return false;
  }

  // `_external_set_element` (X.680 14.6): the rows an object set gains from `Module.Name`, appended to `rows` -- an
  // object set of that module spliced in with its marker (X.681 12.5), or one object's row; returns the marker. The
  // module must be this one or one this module imports from.
  bool external_set_element(std::string_view element, std::string_view label, V<const Row *> &rows) {
    std::size_t dot = element.find('.');
    std::string_view module_name = element.substr(0, dot), name = element.substr(dot + 1);
    Lowerer *owner = this;
    const LNode *inner = node;
    if (module_name != node->s) {
      ModRef *const *mr = imported ? imported->find(module_name) : nullptr;
      inner = mr ? mod_node(*mr) : nullptr;
      if (!inner)
        refuse(cat(m_, {label, ": external reference ", element,
                        " names a module this one does not import (X.680 14.6)"}));
      owner = child(module_name, *mr);
    }
    for (const LNode *a : inner->l2) {
      if (a->s != name) continue;
      if (a->k == A::ObjectSetAssignment) {
        const Table *table = owner->object_set_table(name, label);
        for (const Row *r : table->rows) rows.push_back(r);
        return table->extensible;
      }
      if (a->k == A::ObjectAssignment) {
        rows.push_back(owner->row(owner->settings_of(a, label), a->s2, label));
        return false;
      }
    }
    refuse(cat(m_, {label, ": external reference ", element, ": ", module_name, " assigns no object or object set ",
                    repr_of(name, m_), " (X.680 14.6)"}));
  }

  // `_row`: one row of the associated table, field name -> cell (X.681 13.4 a)).
  const Row *row(const V<LNode *> &settings, std::string_view class_name, std::string_view label) {
    auto [declared, home] = class_home(class_name);
    Row *r = run_.pool.make<Row>(m_);
    for (const LNode *setting : settings) {
      const LNode *field = nullptr;  // `by_name`: a dict, a field named twice is the later one
      if (declared)
        for (const LNode *f : declared->l1)
          if (f->s == setting->s) field = f;
      const LNode *value = setting->c1;
      if (value && value->k == A::ObjectsSetting) continue;  // no column of the table (X.682 10)
      bool is_type = field ? field->f1 : setting->s.size() > 1 && setting->s[1] >= 'A' && setting->s[1] <= 'Z';
      if (is_type) {
        r->set(setting->s, Cell{type(value, cat(m_, {label, ".", setting->s})), nullptr});
      } else {
        const Ty *governor = field && field->c1 ? home->type(field->c1, label) : nullptr;
        r->set(setting->s, Cell{nullptr, this->value(value, governor, cat(m_, {label, ".", setting->s}))});
      }
    }
    return r;
  }

  // `_governing` (X.682 10.7): the AtNotation list as relative paths, leading dots stripped.
  void governing(const LNode *x, V<V<S>> &paths) {
    const LNode *table = x->c1;
    if (!table) return;
    for (const S &at : table->ss) {
      std::string_view body = at;
      while (!body.empty() && body[0] == '@') body.remove_prefix(1);
      while (!body.empty() && body[0] == '.') body.remove_prefix(1);
      V<S> path(m_);
      for (;;) {
        std::size_t dot = body.find('.');
        path.push_back(S(body.substr(0, dot), m_));
        if (dot == std::string_view::npos) break;
        body.remove_prefix(dot + 1);
      }
      paths.push_back(std::move(path));
    }
  }

  // `_builtin`: a built-in type by its X.680 keyword (Table 1).
  const Ty *builtin(const LNode *x, std::string_view label) {
    int universal = universal_of(x->s);
    if (universal < 0) refuse(cat(m_, {label, ": unknown built-in type ", repr_of(x->s, m_)}));
    if (!x->l1.empty() || !x->l2.empty()) {
      OMap<S> *table = run_.pool.make<OMap<S>>(run_.pool);
      for (const V<LNode *> *l : {&x->l1, &x->l2})
        for (const LNode *n : *l) table->set(n->s, S(n->n, m_));
      enumerations.set(label, table);
    }
    Ty *t = run_.pool.make<Ty>(TK::Primitive, m_);
    t->universal = universal;
    t->name = x->s;
    if (universal == 10) {  // ENUMERATED carries its enumeration (X.691 14.1)
      t->has_enum = true;
      for (const LNode *n : x->l1) t->enumeration.push_back(NamedNum{S(n->s, m_), S(n->n, m_)});
      t->enum_extensible = x->f1;
      t->has_enum_ext = !x->l2.empty();
      for (const LNode *n : x->l2) t->enum_extension.push_back(NamedNum{S(n->s, m_), S(n->n, m_)});
    }
    return t;
  }
  static int universal_of(std::string_view name) {
    struct U {
      std::string_view name;
      int number;
    };
    static constexpr U table[] = {
        {"BOOLEAN", 1},           {"INTEGER", 2},           {"BIT STRING", 3},       {"OCTET STRING", 4},
        {"NULL", 5},              {"OBJECT IDENTIFIER", 6}, {"ObjectDescriptor", 7}, {"EXTERNAL", 8},
        {"REAL", 9},              {"ENUMERATED", 10},       {"EMBEDDED PDV", 11},    {"UTF8String", 12},
        {"RELATIVE-OID", 13},     {"TIME", 14},             {"NumericString", 18},   {"PrintableString", 19},
        {"TeletexString", 20},    {"T61String", 20},        {"VideotexString", 21},  {"IA5String", 22},
        {"UTCTime", 23},          {"GeneralizedTime", 24},  {"GraphicString", 25},   {"VisibleString", 26},
        {"ISO646String", 26},     {"GeneralString", 27},    {"UniversalString", 28}, {"CHARACTER STRING", 29},
        {"BMPString", 30},        {"DATE", 31},             {"TIME-OF-DAY", 32},     {"DATE-TIME", 33},
        {"DURATION", 34},         {"OID-IRI", 35},          {"RELATIVE-OID-IRI", 36}};
    for (const U &u : table)
      if (u.name == name) return u.number;
    return -1;
  }

  // --- component lists ---------------------------------------------------------------------------------------------

  // `_components`: a SEQUENCE's, SET's or CHOICE's list, `...` splitting it into root and additions (X.680 25.1),
  // automatic tags decided on the list as written (25.3), COMPONENTS OF expanded (25.4). Returns `extensible`.
  bool components(const V<LNode *> &given, std::string_view label, bool choice, A of, V<Comp *> &out_comps) {
    V<const LNode *> written(m_);
    for (const LNode *n : given)
      if (n && n->k == A::ComponentNode) written.push_back(n);
    bool automatic = use_automatic_tags(written);
    V<const LNode *> nodes(m_);
    V<IncKey> included(m_);
    bool any_of = false;
    for (const LNode *n : given) any_of = any_of || (n && n->k == A::ComponentsOf);
    if (any_of) {
      V<const LNode *> in(m_);
      for (const LNode *n : given) in.push_back(n);
      V<IncKey> via(m_);
      for (const IncKey &k : including_) via.push_back(k);
      components_of(in, of, label, automatic, via, &included, nodes);
    } else {
      for (const LNode *n : given) nodes.push_back(n);
    }
    // `_component_entries`, the expansions it holds marked for its duration
    for (const IncKey &k : included) including_.push_back(k);
    struct Unmark {
      V<IncKey> &stack;
      std::size_t n;
      ~Unmark() { stack.resize(stack.size() - n); }
    } unmark{including_, included.size()};
    struct Entry {
      const LNode *item;  // a ComponentNode, or a version bracket
      bool group;
    };
    V<Entry> entries(m_);
    std::pmr::unordered_map<const LNode *, bool> extension_of(m_);
    int markers = 0;
    for (const LNode *n : nodes) {
      if (n && n->k == A::ExtensionMarker) {
        ++markers;
        continue;
      }
      if (n && n->k == A::ExtensionGroup) {
        entries.push_back(Entry{n, true});
        continue;
      }
      if (n && n->k == A::ComponentNode) {
        extension_of[n] = markers == 1;
        entries.push_back(Entry{n, false});
      }
    }
    V<Comp *> out(m_);
    long position = -1;
    for (const Entry &entry : entries) {
      ++position;
      if (entry.group) {
        V<Comp *> members(m_);
        components(entry.item->l1, cat(m_, {label, ".group", big_of(position, m_)}), choice, A::SequenceType, members);
        if (choice) {
          // X.691 23.8 NOTE: a bracket in a CHOICE is presentational; each member is its own alternative
          for (std::size_t i = 0; i < members.size(); ++i) {
            Comp *c = copy_comp(members[i], run_.pool);
            c->extension = true;
            if (automatic) {
              c->has_tag = true;
              c->tag = big_of(position + static_cast<long>(i), m_);
              c->tag_class = CONTEXT;
            }
            out.push_back(c);
          }
          position += static_cast<long>(members.size()) - 1;
          continue;
        }
        if (automatic) {
          for (std::size_t i = 0; i < members.size(); ++i) {
            Comp *c = copy_comp(members[i], run_.pool);
            c->has_tag = true;
            c->tag = big_of(position + static_cast<long>(i), m_);
            c->tag_class = CONTEXT;
            members[i] = c;
          }
          position += static_cast<long>(members.size()) - 1;
        }
        Ty *seq = run_.pool.make<Ty>(TK::Sequence, m_);
        for (Comp *mbr : members) seq->comps.push_back(mbr);
        seq->name = cat(m_, {label, ".group"});
        Comp *g = run_.pool.make<Comp>(m_);
        g->name = cat(m_, {"[[", big_of(position, m_), "]]"});
        g->type = seq;
        g->extension = true;
        g->optional = true;
        g->has_group = true;
        for (Comp *mbr : members) g->group.push_back(mbr);
        out.push_back(g);
        continue;
      }
      const LNode *item = entry.item;
      Peeled p = peel_tag(item->c1, run_.pool);
      if (!p.tagged && automatic) {
        p.tagged = true;
        p.number = big_of(position, m_);
        p.mode = 0;
        p.cls = CONTEXT;
      }
      S where = cat(m_, {label, ".", item->s});
      const Ty *built = type(p.inner, where);
      bool ex = explicit_(p.mode, built);
      const Val *def = item->f2 ? value(item->c2, built, where) : nullptr;
      Comp *c = run_.pool.make<Comp>(m_);
      c->name = item->s;
      c->type = built;
      c->has_tag = p.tagged;
      if (p.tagged) {
        c->tag = p.number;
        c->tag_class = p.cls;
      }
      c->ex = ex;
      c->optional = item->f1;
      c->extension = extension_of[item];
      c->has_default = item->f2;
      c->def = def;
      out.push_back(c);
    }
    bind_governing(out, entries.size() ? &entries : nullptr, label);
    for (Comp *c : out) out_comps.push_back(c);
    bool extensible = false;
    for (const LNode *n : nodes) extensible = extensible || (n && n->k == A::ExtensionMarker);
    return extensible;
  }

  // `_bind_governing` (X.682 10.15): each table-constrained open type's governing COLUMNS.
  template <class Entries> void bind_governing(V<Comp *> &built, const Entries *entries, std::string_view) {
    OMap<std::string_view> fields(run_.pool);
    if (entries)
      for (const auto &e : *entries) {
        if (e.group) continue;
        const LNode *n = e.item->c1;
        while (n && (n->k == A::Tagged || n->k == A::Constrained)) n = n->c1;
        if (n && n->k == A::OpenTypeNode && n->h3 && !n->s3.empty()) fields.set(e.item->s, std::string_view(n->s3));
      }
    // `bind`: `kind` with each unbound open type it holds bound to its sibling's column -- the component itself, or
    // held behind a CONTAINING constraint (`extnValue OCTET STRING (CONTAINING EXTENSION.&ExtnType({ExtensionSet}
    // {@extnID}))`, X.682 11 over 10), or as the element of a SEQUENCE OF or SET OF (not through a reference).
    auto bind = [&](auto &self, const Ty *kind) -> const Ty * {
      if (kind->k == TK::OpenType && !kind->governing.empty() && kind->governing_fields.empty()) {
        V<S> columns(m_);
        bool all = true;
        for (const V<S> &path : kind->governing) {
          const std::string_view *f = fields.find(path.back());
          columns.push_back(S(f ? *f : std::string_view(), m_));
          all = all && f && !f->empty();
        }
        if (!all) return kind;
        Ty *t = copy_ty(kind, run_.pool);
        t->governing_fields = std::move(columns);
        return t;
      }
      if (kind->k == TK::Primitive && kind->contains) {
        const Ty *contains = self(self, kind->contains);
        if (contains == kind->contains) return kind;
        Ty *t = copy_ty(kind, run_.pool);
        t->contains = contains;
        return t;
      }
      if ((kind->k == TK::SequenceOf || kind->k == TK::SetOf) && kind->element && kind->element->k != TK::Forward) {
        const Ty *element = self(self, kind->element);
        if (element == kind->element) return kind;
        Ty *t = copy_ty(kind, run_.pool);
        t->element = element;
        return t;
      }
      return kind;
    };
    for (Comp *&comp : built) {
      const Ty *inner = bind(bind, comp->type);
      if (inner == comp->type) continue;
      Comp *c = copy_comp(comp, run_.pool);
      c->type = inner;
      comp = c;
    }
  }

  // `_components_of` (X.680 25.4): each `COMPONENTS OF Type` replaced by the referenced type's extension root.
  // `via` is the expansions this one is inside of, `included` collects every expansion made, both as (owner, body).
  void components_of(const V<const LNode *> &nodes, A of, std::string_view label, bool automatic,
                     const V<IncKey> &via, V<IncKey> *included, V<const LNode *> &out) {
    for (const LNode *n : nodes) {
      if (!n || n->k != A::ComponentsOf) {
        out.push_back(n);
        continue;
      }
      Referenced r = referenced_body(n->c1, label, "a SEQUENCE or SET", nullptr);
      const char *kind = of == A::SequenceType ? "SEQUENCE" : "SET";
      if (r.body->k != of) refuse(cat(m_, {label, ": COMPONENTS OF ", r.name, " needs a ", kind, " type (X.680 25.4)"}));
      IncKey key{r.owner, r.body};
      for (const IncKey &k : via)
        if (k.owner == key.owner && k.body == key.body)
          refuse(cat(m_, {label, ": COMPONENTS OF ", r.name, " includes itself"}));
      if (included) included->push_back(key);
      V<const LNode *> root(m_);
      int markers = 0;
      for (const LNode *item : r.body->l1) {
        if (item && item->k == A::ExtensionMarker) ++markers;
        else if (markers != 1 && item && (item->k == A::ComponentNode || item->k == A::ComponentsOf))
          root.push_back(item);
      }
      V<IncKey> next(m_);
      for (const IncKey &k : via) next.push_back(k);
      next.push_back(key);
      V<const LNode *> spliced(m_);
      S where = cat(m_, {label, ".", r.name});
      r.owner->components_of(root, of, where, false, next, included, spliced);
      for (const LNode *item : spliced) {
        if (r.owner != this && item && item->k == A::ComponentNode) item = r.owner->pre_lowered_component(item, where);
        if (automatic && peel_tag(item->c1, run_.pool).tagged)
          refuse(cat(m_, {label, ": COMPONENTS OF ", r.name, " brings the tagged component ", repr_of(item->s, m_),
                          " into a list automatic tagging numbers; X.680 25.3 decides automatic tagging before the "
                          "inclusion, and this front end does not yet say what that does to a written tag"}));
        out.push_back(item);
      }
    }
  }

  // `_selection` (X.680 30): `alt < Choice`, the alternative's type as the CHOICE writes it.
  const Ty *selection(const LNode *x, std::string_view label) {
    Referenced r = referenced_body(x->c1, label, "a CHOICE", nullptr);
    if (r.body->k != A::ChoiceType)
      refuse(cat(m_, {label, ": ", x->s, " < ", r.name, " needs a CHOICE type (X.680 30.2)"}));
    V<const LNode *> alternatives(m_);
    for (const LNode *item : r.body->l1) {
      if (item && item->k == A::ExtensionGroup) {
        for (const LNode *mbr : item->l1) alternatives.push_back(mbr);
      } else if (item && item->k == A::ComponentNode) {
        alternatives.push_back(item);
      }
    }
    for (const SelKey &k : selecting_)
      if (k.owner == r.owner && k.choice == r.name && k.alt == x->s)
        refuse(cat(m_, {label, ": ", x->s, " < ", r.name, " selects itself (X.680 30)"}));
    for (const LNode *item : alternatives)
      if (item && item->k == A::ComponentNode && item->s == x->s) {
        selecting_.push_back(SelKey{r.owner, S(r.name, m_), S(x->s, m_)});
        struct Pop {
          V<SelKey> &stack;
          ~Pop() { stack.pop_back(); }
        } pop{selecting_};
        return r.owner->type(item->c1, cat(m_, {label, " (", x->s, " < ", r.name, ")"}));
      }
    refuse(cat(m_, {label, ": ", r.name, " has no alternative ", repr_of(x->s, m_), " (X.680 30.2)"}));
  }

  struct Referenced {
    const LNode *body;
    Lowerer *owner;
    S name;
  };
  // `_referenced_body`: the SEQUENCE, SET or CHOICE a COMPONENTS OF or a selection names, as written, with the
  // lowerer of the module that wrote it.
  Referenced referenced_body(const LNode *x, std::string_view label, const char *what, const V<IncKey> *seen) {
    while (x && (x->k == A::Tagged || x->k == A::Constrained)) x = x->c1;
    if (x && (x->k == A::SequenceType || x->k == A::SetType || x->k == A::ChoiceType))
      return Referenced{x, this, S("(inline)", m_)};
    if (!x || x->k != A::TypeRef) refuse(cat(m_, {label, ": ", what, " type is needed here"}));
    Lowerer *owner = this;
    S name(x->s, m_);
    const LNode *body = nullptr;
    if (!x->h2 && assignments.has(name)) {
      body = *assignments.find(name);
    } else {
      std::pair<const LNode *, Lowerer *> found{nullptr, nullptr};
      if (x->h2 && imported && imported->has(x->s2)) {
        ModRef *mr = *imported->find(x->s2);
        const LNode *inner = mod_node(mr);
        if (inner)
          if (const LNode *ta = last_assignment(inner, A::TypeAssignment, name)) found = {ta->c1, child(x->s2, mr)};
      }
      if (!found.second) found = imported_type_assignment(name, nullptr);
      if (!found.second) refuse(cat(m_, {label, ": COMPONENTS OF ", name, ": no such type is visible"}));
      body = found.first;
      owner = found.second;
    }
    while (body && (body->k == A::Tagged || body->k == A::Constrained)) body = body->c1;
    if (body && body->k == A::TypeRef) {  // `B ::= A`: followed, in the module that wrote it
      V<IncKey> next(m_);
      if (seen)
        for (const IncKey &k : *seen) {
          if (k.owner == owner && *k.name == name)
            refuse(cat(m_, {label, ": ", name, " is defined only as a reference to itself, so it is not ", what,
                            " type"}));
          next.push_back(k);
        }
      VS *store = run_.pool.make<VS>(m_);
      store->push_back(S(name, m_));
      const S *held = &store->back();
      next.push_back(IncKey{owner, nullptr, held});
      return owner->referenced_body(body, label, what, &next);
    }
    if (!body) refuse(cat(m_, {label, ": ", what, " type is needed here"}));
    return Referenced{body, owner, std::move(name)};
  }

  // `_imported_type_assignment`: a type assignment an imported module makes or re-exports, with its lowerer.
  std::pair<const LNode *, Lowerer *> imported_type_assignment(std::string_view name, const V<const LNode *> *via) {
    V<std::string_view> order(m_);
    for (const LNode *item : node->l1)
      if (std::find(item->ss.begin(), item->ss.end(), name) != item->ss.end()) order.push_back(item->s);
    std::size_t listed = order.size();
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k)
        if (std::find(order.begin(), order.begin() + static_cast<long>(listed), imported->key(k)) ==
            order.begin() + static_cast<long>(listed))
          order.push_back(imported->key(k));
    for (std::size_t i = 0; i < order.size(); ++i) {
      ModRef *const *mr = imported ? imported->find(order[i]) : nullptr;
      const LNode *inner = mr ? mod_node(*mr) : nullptr;
      if (!inner) continue;
      if (const LNode *ta = last_assignment(inner, A::TypeAssignment, name)) return {ta->c1, child(order[i], *mr)};
      bool in_via = via && std::find(via->begin(), via->end(), inner) != via->end();
      if (i < listed && !in_via) {
        V<const LNode *> next(m_);
        if (via)
          for (const LNode *v : *via) next.push_back(v);
        next.push_back(inner);
        std::pair<const LNode *, Lowerer *> found = child(order[i], *mr)->imported_type_assignment(name, &next);
        if (found.second) return found;
      }
    }
    return {nullptr, nullptr};
  }

  // `_pre_lowered_component`: a component this module wrote, lowered here for a list another module includes it in.
  const LNode *pre_lowered_component(const LNode *item, std::string_view label) {
    Peeled p = peel_tag(item->c1, run_.pool);
    S where = cat(m_, {label, ".", item->s});
    const Ty *built = type(p.inner, where);
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = PK::Type;
    pre->ty = const_cast<Ty *>(built);
    pre->s2 = cat(m_, {node->s, ":", where});
    if (p.tagged) {
      pre->has_tag = true;
      pre->tag_cls = p.cls;
      pre->tag_num = p.number;
      pre->tag_explicit = explicit_(p.mode, built);
    }
    LNode *out = copy_node(item, run_.pool);
    if (item->f2) {
      const Val *v = value(item->c2, built, where);
      LNode *d = lnode(A::PreLowered, run_.pool);
      d->pk = PK::Value;
      d->val = const_cast<Val *>(v);
      d->s2 = key_of(v, m_);
      out->c2 = d;
    }
    out->c1 = pre;
    return out;
  }

  // `_use_automatic_tags` (X.680 12.3): only when no component carries a tag.
  bool use_automatic_tags(const V<const LNode *> &entries) {
    if (node->s2 != "AUTOMATIC") return false;
    for (const LNode *item : entries)
      if (peel_tag(item->c1, run_.pool).tagged) return false;
    return true;
  }

  // --- tags (X.680 31) -----------------------------------------------------------------------------------------

  // `Lowerer._needs_explicit_tag` (31.2.7), including a recursive reference whose type is not built yet: decided
  // from its definition and confirmed once the module is complete (`finish`).
  bool needs_explicit_tag(const Ty *built) {
    if (built->k != TK::Forward) return (built->k == TK::Choice || built->k == TK::OpenType) && built->tags.empty();
    V<SeenKey> seen(m_);
    bool decided = built_choice_or_open(built, seen);
    decided_early_.push_back({const_cast<Ty *>(built), decided});
    return decided;
  }
  // The module-level `_needs_explicit_tag`, over a type built.
  bool needs_explicit_tag_built(const Ty *built) {
    for (int k = 0; k < kMaxRecursion; ++k) {
      if (!built->tags.empty()) return false;
      if (built->k != TK::Forward) break;
      built = resolved(built, m_);
    }
    return built->k == TK::Choice || built->k == TK::OpenType;
  }
  bool built_choice_or_open(const Ty *built, const V<SeenKey> &seen) {
    for (int k = 0; k < kMaxRecursion; ++k) {
      if (!built->tags.empty()) return false;
      if (built->k != TK::Forward) return built->k == TK::Choice || built->k == TK::OpenType;
      if (!ready(built))
        return built->lowerer && static_cast<Lowerer *>(built->lowerer)->forward_choice_or_open(built, seen);
      built = resolved(built, m_);
    }
    return false;
  }
  bool forward_choice_or_open(const Ty *fwd, const V<SeenKey> &seen) {
    for (const SeenKey &s : seen)
      if (s.owner == this && s.kind == 0 && s.name == fwd->target) return false;
    const LNode *definition = nullptr;
    if (fwd->registry == &instances_) {
      if (const LNode *const *b = instance_bodies_.find(fwd->target)) definition = *b;
    } else if (const LNode *const *a = assignments.find(fwd->target)) {
      definition = *a;
    }
    V<SeenKey> next(m_);
    for (const SeenKey &s : seen) next.push_back(s);
    next.push_back(SeenKey{this, 0, std::string_view(fwd->target)});
    Dummies none(m_);
    return reads_as_choice_or_open(definition, none, next);
  }
  // `_reads_as_choice_or_open`: whether the syntax `x` denotes a CHOICE or an open type, following what `type`
  // builds from it.
  bool reads_as_choice_or_open(const LNode *x, const Dummies &dummies_in, const V<SeenKey> &seen_in) {
    const Dummies *dummies = &dummies_in;
    Dummies none(m_);
    V<SeenKey> seen(m_);
    for (const SeenKey &s : seen_in) seen.push_back(s);
    for (;;) {
      if (!x) return false;
      if (x->k == A::Constrained) {
        x = x->c1;
      } else if (x->k == A::Tagged) {
        return false;
      } else if (x->k == A::ChoiceType) {
        return true;
      } else if (x->k == A::OpenTypeNode) {
        std::pair<const LNode *, Lowerer *> home = x->h2 ? class_home(x->s2) : std::pair<const LNode *, Lowerer *>{nullptr, this};
        const LNode *declared = home.first;
        const LNode *field = nullptr;
        if (declared)
          for (const LNode *f : declared->l1)
            if (x->h3 && f->s == x->s3) {
              field = f;
              break;
            }
        if (!field || field->f1 || !field->c1) return true;
        if (home.second != this) return home.second->reads_as_choice_or_open(field->c1, none, seen);
        x = field->c1;
        dummies = &none;
      } else if (x->k == A::PreLowered) {
        if (x->pk != PK::Type || x->has_tag) return false;
        return built_choice_or_open(x->ty, seen);
      } else if (x->k == A::Name || x->k == A::TypeRef) {
        bool has_module = x->k == A::TypeRef && x->h2;
        if (!has_module)
          for (const Dummy &d : *dummies)
            if (d.param == x->s) {
              const Dummy *last = &d;  // a dict: the latest binding of that name
              for (const Dummy &e : *dummies)
                if (e.param == x->s) last = &e;
              return last->lowerer->reads_as_choice_or_open(last->actual, *last->outer, seen);
            }
        if (has_module) {
          ModRef *const *mr = imported ? imported->find(x->s2) : nullptr;
          const Ty *found = mr && types_has(*mr, x->s) ? types_get(*mr, x->s) : nullptr;
          return found && built_choice_or_open(found, seen);
        }
        if (Ty **t = types.find(x->s)) return built_choice_or_open(*t, seen);
        if (!assignments.has(x->s)) {
          const Ty *found = nullptr;
          if (imported)
            for (std::size_t k = 0; k < imported->size() && !found; ++k)
              if (types_has(imported->val(k), x->s)) found = types_get(imported->val(k), x->s);
          return found && built_choice_or_open(found, seen);
        }
        for (const SeenKey &s : seen)
          if (s.owner == this && s.kind == 0 && s.name == x->s) return false;
        seen.push_back(SeenKey{this, 0, x->s});
        x = *assignments.find(x->s);
        dummies = &none;
      } else if (x->k == A::ParameterizedRef) {
        TemplateRef t{nullptr, nullptr};
        try {
          t = template_(x, "X.680 31.2.7");
        } catch (const SemErr &) {
          return false;  // refused where the reference itself is lowered
        }
        for (const SeenKey &s : seen)
          if (s.owner == t.owner && s.kind == 1 && s.name == t.assignment->s) return false;
        const LNode *body = t.assignment->c1;
        if (!body || body->k != A::TypeAssignment || t.assignment->ss.size() != x->l1.size()) return false;
        Dummies *inner = run_.pool.make<DummyList>(m_);
        for (std::size_t k = 0; k < t.assignment->ss.size(); ++k)
          inner->push_back(Dummy{t.assignment->ss[k], this, x->l1[k], dummies});
        seen.push_back(SeenKey{t.owner, 1, t.assignment->s});
        return t.owner->reads_as_choice_or_open(body->c1, *inner, seen);
      } else {
        return false;  // SEQUENCE, SET, their OFs and every builtin have a base tag
      }
    }
  }
  struct DummyList : Obj, Dummies {
    explicit DummyList(Mem *m) : Dummies(m) {}
  };

  // `_with_tag`: `built` under one more tag of its own, outermost, as a copy.
  const Ty *with_tag(const Ty *built, int cls, std::string_view number, bool ex) {
    V<OwnTag> tags(m_);
    if (ex || built->tags.empty()) {
      tags.push_back(OwnTag{cls, S(number, m_), ex});
      for (const OwnTag &t : built->tags) tags.push_back(OwnTag{t.cls, S(t.number, m_), t.ex});
    } else {  // IMPLICIT over a tagged type replaces its outermost tag, keeping that layer's form
      tags.push_back(OwnTag{cls, S(number, m_), built->tags[0].ex});
      for (std::size_t k = 1; k < built->tags.size(); ++k)
        tags.push_back(OwnTag{built->tags[k].cls, S(built->tags[k].number, m_), built->tags[k].ex});
    }
    if (built->k == TK::Forward) {  // a type still being built: the reference is tagged
      Ty *f = run_.pool.make<Ty>(TK::Forward, m_);
      f->target = built->target;
      f->registry = built->registry;
      f->name = built->name;
      for (const S &c : built->cycle) f->cycle.push_back(S(c, m_));
      f->lowerer = built->lowerer;
      f->tags = std::move(tags);
      forwards_.push_back(f);
      return f;
    }
    Ty *tagged = copy_ty(built, run_.pool);
    tagged->tags = std::move(tags);
    if (tagged->k == TK::Choice) {
      refusing([&] {
        choice_post_init(tagged, m_);
        return 0;
      });
      if (!tagged->tags_checked) deferred_choices_.push_back(tagged);
    }
    return tagged;
  }

  // `_explicit`: IMPLICIT or EXPLICIT for a tag (31.2.1, 31.2.7).
  bool explicit_(int mode, const Ty *built) {
    if (mode == 2) return true;
    if (mode == 1) {
      if (needs_explicit_tag(built))
        refuse(S("IMPLICIT cannot tag a CHOICE or an open type: an implicit tag replaces the base tag and neither has "
                 "one (X.680 29.1/31.2.7)",
                 m_));
      return false;
    }
    if (needs_explicit_tag(built)) return true;
    return node->s2 == "EXPLICIT";
  }

  // --- values ------------------------------------------------------------------------------------------------------

  Val *mkval(VK k) { return run_.pool.make<Val>(k, m_); }

  // `value`: a parsed value as the object the encoder model expects.
  const Val *value(const LNode *x, const Ty *built, std::string_view label) {
    Deep deep(run_.depth);
    if (x && x->k == A::PreLowered) {
      if (x->pk != PK::Value)
        refuse(cat(m_, {label, ": a ", pk_name(x->pk), " actual is used where a value is required"}));
      return x->val;
    }
    if (x && x->k == A::IntValue) {
      Val *v = mkval(VK::Int);
      v->s = x->n;
      return v;
    }
    if (x && x->k == A::StrValue) {
      Val *v = mkval(VK::Str);
      v->s = x->s;
      return v;
    }
    if (x && x->k == A::BoolValue) {
      Val *v = mkval(VK::Bool);
      v->b = x->f1;
      return v;
    }
    if (x && x->k == A::NullValue) return run_.null;
    if (x && x->k == A::BitsValue) {
      if (built && built->k == TK::Primitive && built->universal == 3) {  // a BIT STRING keeps its length in bits
        Val *v = mkval(VK::BitStr);
        v->s = x->s;
        v->unused = static_cast<int>(static_cast<long>(x->s.size()) * 8 - x->bits);
        return v;
      }
      Val *v = mkval(VK::Bytes);
      v->s = x->s;
      return v;
    }
    if (x && x->k == A::OidValue) {
      Val *v = mkval(VK::Oid);
      oid(x, v->arcs);
      return v;
    }
    if (x && x->k == A::BracedValue) return braced(x, built, label);
    if (x && x->k == A::RefValue) return named_value(x->s, built, label, "DEFAULT");
    if (x && x->k == A::ChoiceValue) return choice_value(x, built, label);
    if (x && x->k == A::OpenTypeValue) return open_type_value(x, label);
    if (x && x->k == A::FieldValue) return field_value(x, built, label);
    refuse(cat(m_, {label, ": unsupported value ", py_type_name(x)}));
  }

  // `_choice_value` (X.680 29.11): the (alternative, value) pair a CHOICE encodes.
  const Val *choice_value(const LNode *x, const Ty *built, std::string_view label) {
    built = resolved_or_self(built);
    if (!built || built->k != TK::Choice)
      refuse(cat(m_, {label, ": `", x->s, " : ...` is a CHOICE value, not a ", ty_name(built, m_)}));
    for (const Comp *alt : built->comps)
      if (alt->name == x->s) {
        Val *pair = mkval(VK::Tuple);
        Val *name = mkval(VK::Str);
        name->s = x->s;
        pair->items.push_back(name);
        pair->items.push_back(const_cast<Val *>(value(x->c1, alt->type, cat(m_, {label, ".", x->s}))));
        return pair;
      }
    refuse(cat(m_, {label, ": ", repr_of(x->s, m_), " is not an alternative of ", built->name}));
  }
  // `_resolved`: a recursive reference's target once the module is complete; any other type itself.
  const Ty *resolved_or_self(const Ty *built) {
    if (built && built->k == TK::Forward) {
      try {
        return resolve(built, m_);
      } catch (const Crash &c) {
        if (!is_asn1_error(c)) throw;
        return built;
      }
    }
    return built;
  }

  // `_open_type_value` (X.681 14.6): `Type : Value`, the complete encoding of the value.
  const Val *open_type_value(const LNode *x, std::string_view label) {
    const Ty *contained = type(x->c1, cat(m_, {label, " (open type value)"}));
    const Val *v = value(x->c2, contained, label);
    try {
      return der_encode_value(contained, v, run_);
    } catch (const Crash &c) {
      if (!is_asn1_error(c)) throw;
      refuse(cat(m_, {label, ": the open type value does not encode: ", c.message}));
    }
  }

  // `_settings_of`: an object's field settings; an object of a class the parser had not seen is read here.
  const V<LNode *> &settings_of(const LNode *obj, std::string_view label) {
    std::string_view raw = obj->s3;
    std::size_t b = 0;
    while (b < raw.size() && (raw[b] == ' ' || (raw[b] >= '\t' && raw[b] <= '\r'))) ++b;
    if (!obj->l1.empty() || raw.empty() || b >= raw.size() || raw[b] != '{') return obj->l1;
    LNode *copy = copy_node(obj, run_.pool);
    copy->l1.clear();
    std::string_view cls = obj->s2;
    reparse_object(raw, label, &cls, copy->l1);
    if (const LNode *const *own = objects.find(obj->s); own && *own == obj) objects.set(obj->s, copy);
    return copy->l1;
  }

  // `_imported_assignment`: an assignment of `kind` another module makes and this one imports, with its lowerer,
  // following a module that only re-exports the name (X.680 13.13).
  std::pair<const LNode *, Lowerer *> imported_assignment(std::string_view name, A kind,
                                                         const V<const LNode *> *via = nullptr) {
    V<std::string_view> order(m_);
    for (const LNode *item : node->l1)
      if (std::find(item->ss.begin(), item->ss.end(), name) != item->ss.end()) order.push_back(item->s);
    std::size_t listed = order.size();
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k)
        if (std::find(order.begin(), order.begin() + static_cast<long>(listed), imported->key(k)) ==
            order.begin() + static_cast<long>(listed))
          order.push_back(imported->key(k));
    for (std::size_t i = 0; i < order.size(); ++i) {
      ModRef *const *mr = imported ? imported->find(order[i]) : nullptr;
      const LNode *inner = mr ? mod_node(*mr) : nullptr;
      if (!inner) continue;
      if (const LNode *a = first_assignment(inner, kind, name)) return {a, child(order[i], *mr)};
      bool in_via = via && std::find(via->begin(), via->end(), inner) != via->end();
      if (i < listed && !in_via) {
        V<const LNode *> next(m_);
        if (via)
          for (const LNode *v : *via) next.push_back(v);
        next.push_back(inner);
        std::pair<const LNode *, Lowerer *> found = child(order[i], *mr)->imported_assignment(name, kind, &next);
        if (found.first) return found;
      }
    }
    return {nullptr, nullptr};
  }

  // `_object_named`: an information object by name, with the lowerer of the module that assigned it.
  std::pair<const LNode *, Lowerer *> object_named(std::string_view name, std::string_view label) {
    if (const LNode *const *o = objects.find(name)) return {*o, this};
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) {
        const LNode *inner = mod_node(imported->val(k));
        if (!inner) continue;
        if (const LNode *a = first_assignment(inner, A::ObjectAssignment, name))
          return {a, child(imported->key(k), imported->val(k))};
      }
    refuse(cat(m_, {label, ": ", repr_of(name, m_), " is not an information object (X.681 15)"}));
  }

  // `_field_value` (X.681 15): `obj.&field`, through any object fields on the way.
  const Val *field_value(const LNode *x, const Ty *built, std::string_view label) {
    std::pair<const LNode *, Lowerer *> held_obj = object_named(x->s, label);
    const LNode *obj = held_obj.first;
    Lowerer *owner = held_obj.second;
    for (std::size_t index = 0; index < x->ss.size(); ++index) {
      std::string_view field_name = x->ss[index];
      const V<LNode *> &settings = owner->settings_of(obj, label);
      const LNode *setting = nullptr;
      for (const LNode *s : settings)
        if (s->s == field_name) {
          setting = s;
          break;
        }
      if (!setting) refuse(cat(m_, {label, ": object ", obj->s, " sets no ", field_name, " (X.681 15)"}));
      if (index + 1 == x->ss.size()) {
        if (setting->c1 && setting->c1->k == A::ObjectsSetting)
          refuse(cat(m_, {label, ": ", obj->s, ".", field_name, " is an object or set, not a value"}));
        return owner->value(setting->c1, built, label);
      }
      const LNode *held = setting->c1;
      if (!(held && held->k == A::ObjectsSetting && held->s == "object"))
        refuse(cat(m_, {label, ": ", obj->s, ".", field_name, " is not an object field (X.681 15)"}));
      // `owner._class(obj.object_class)`: an object read from an object field has its field's governor for a class,
      // or none (`_class(None)` finds nothing)
      const LNode *declared = obj->s2.empty() ? nullptr : owner->class_(obj->s2);
      const LNode *governor = nullptr;
      if (declared)
        for (const LNode *f : declared->l1)
          if (f->s == field_name) {
            governor = f;
            break;
          }
      bool defined = true;  // `held.raw.replace("-", "").isalnum()`
      bool any = false;
      for (char c : held->s2) {
        if (c == '-') continue;
        any = true;
        defined = defined && is_ascii_alnum(static_cast<unsigned char>(c));
      }
      if (defined && any) {
        held_obj = owner->object_named(held->s2, label);
        obj = held_obj.first;
        owner = held_obj.second;
      } else {
        LNode *inline_obj = lnode(A::ObjectAssignment, run_.pool);
        std::string_view gov = governor && governor->h3 ? std::string_view(governor->s3) : std::string_view();
        owner->reparse_object(held->s2, label, governor && governor->h3 ? &gov : nullptr, inline_obj->l1);
        inline_obj->s = cat(m_, {obj->s, field_name});
        inline_obj->s2 = gov;
        inline_obj->h2 = governor && governor->h3;
        obj = inline_obj;
      }
    }
    refuse(cat(m_, {label, ": a value from an object names no field (X.681 15)"}));
  }

  // `_braced`: a `{ ... }` value resolved against the type that governs it.
  const Val *braced(const LNode *x, const Ty *built, std::string_view label) {
    const Ty *element = built && (built->k == TK::SequenceOf || built->k == TK::SetOf) ? built->element : nullptr;
    if (element || (built && (built->k == TK::SequenceOf || built->k == TK::SetOf))) {
      if (!x->p1)
        refuse(cat(m_, {label, ": ", built->name,
                        " needs a value list, but the braced value is an object identifier arc list"}));
      Val *list = mkval(VK::List);
      for (const LNode *v : x->l1) list->items.push_back(const_cast<Val *>(value(v, element, label)));
      return list;
    }
    if (built && built->k == TK::Primitive && (built->universal == 6 || built->universal == 13)) {
      if (!x->p2)
        refuse(cat(m_, {label, ": ", built->name,
                        " needs object identifier arcs, but the braced value is a comma-separated value list"}));
      Val *v = mkval(built->universal == 6 ? VK::Oid : VK::RelOid);
      LNode *o = lnode(A::OidValue, run_.pool);
      o->l1.assign(x->l2.begin(), x->l2.end());
      oid(o, v->arcs);
      return v;
    }
    const Ty *r = resolved_or_self(built);
    if (r && (r->k == TK::Sequence || r->k == TK::Set)) return component_values(x, r, label);
    if (built && built->k == TK::Primitive && built->universal == 3) return named_bits(x, built, label);
    if (x->p1 && x->l1.empty()) return mkval(VK::Dict);  // `{}` against a constructed type with no element
    refuse(cat(m_, {label, ": a braced value needs a SEQUENCE OF / SET OF or OBJECT IDENTIFIER type, not ",
                    ty_name(built, m_)}));
  }

  // `_named_bits`: a BIT STRING value as the named bits that are one.
  const Val *named_bits(const LNode *x, const Ty *built, std::string_view label) {
    bool all_refs = x->p1;
    if (x->p1)
      for (const LNode *v : x->l1) all_refs = all_refs && v && v->k == A::RefValue;
    if (!all_refs) refuse(cat(m_, {label, ": a BIT STRING value in braces lists named bits, `{ name, ... }`"}));
    V<long long> positions(m_);
    for (const LNode *v : x->l1) {
      const Val *p = named_value(v->s, built, label, "named bit");
      long long n = 0;
      if (p->k == VK::Bool) n = p->b ? 1 : 0;
      else if (p->k != VK::Int || !big_i64(p->s, n) || n > (1LL << 31))
        throw Crash{S("TypeError", m_), S("a named bit's number is not a small integer", m_)};
      positions.push_back(n);
    }
    Val *bits = mkval(VK::BitStr);
    if (positions.empty()) return bits;
    long long lo = *std::min_element(positions.begin(), positions.end());
    long long hi = *std::max_element(positions.begin(), positions.end());
    if (lo < 0) refuse(cat(m_, {label, ": a named bit has a negative number"}));
    long long length = hi + 1;
    bits->s.assign(static_cast<std::size_t>((length + 7) / 8), '\0');
    for (long long bit : positions) bits->s[static_cast<std::size_t>(bit / 8)] |= static_cast<char>(0x80 >> (bit % 8));
    bits->unused = static_cast<int>(static_cast<long long>(bits->s.size()) * 8 - length);
    return bits;
  }

  // `_component_values` (X.680 25.18): a SEQUENCE or SET value as the dict the encoder takes.
  const Val *component_values(const LNode *x, const Ty *built, std::string_view label) {
    if (!x->p3) refuse(cat(m_, {label, ": ", built->name, " needs a value { identifier value, ... } (X.680 25.18)"}));
    V<Flat> comps(m_);
    flat_components(built->comps, comps);
    auto position = [&](std::string_view name) -> long {
      long at = -1;  // a dict: a name listed twice is its later place
      for (std::size_t k = 0; k < comps.size(); ++k)
        if (comps[k].c->name == name) at = static_cast<long>(k);
      return at;
    };
    Val *out = mkval(VK::Dict);
    long last = -1;
    for (const LNode *named : x->l3) {
      long at = position(named->s);
      if (at < 0) refuse(cat(m_, {label, ": ", built->name, " has no component ", repr_of(named->s, m_)}));
      if (std::find(out->keys.begin(), out->keys.end(), named->s) != out->keys.end())
        refuse(cat(m_, {label, ": component ", repr_of(named->s, m_), " is given twice"}));
      if (built->k == TK::Sequence && at < last)
        refuse(cat(m_, {label, ": ", repr_of(named->s, m_), " is out of the SEQUENCE's order (X.680 25.18)"}));
      last = at;
      const Comp *component = comps[static_cast<std::size_t>(last)].c;
      const Val *v = value(named->c1, component->type, cat(m_, {label, ".", named->s}));
      out->keys.push_back(S(named->s, m_));
      out->items.push_back(const_cast<Val *>(v));
    }
    S missing(m_);
    for (const Flat &f : comps) {
      if (std::find(out->keys.begin(), out->keys.end(), f.c->name) != out->keys.end()) continue;
      if (f.optional || f.c->has_default || f.extension) continue;
      if (!missing.empty()) missing += ", ";
      missing += f.c->name;
    }
    if (!missing.empty()) refuse(cat(m_, {label, ": ", built->name, " value lacks ", missing}));
    return out;
  }

  // `_defined_value`: what a valuereference assigned here or in an imported module denotes; nullptr when none.
  const Val *defined_value(std::string_view name) {
    if (const LNode *a = last_assignment(node, A::ValueAssignment, name)) return assigned_value(a, name);
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) {
        const LNode *inner = mod_node(imported->val(k));
        const LNode *found = inner ? last_assignment(inner, A::ValueAssignment, name) : nullptr;
        if (found) return child(imported->key(k), imported->val(k))->assigned_value(found, name);
      }
    return nullptr;
  }

  // `_assigned_value` (X.680 16.2): a value assignment's value, read against the type IT was assigned.
  const Val *assigned_value(const LNode *a, std::string_view label) {
    S name(a->s, m_);
    if (values_in_progress_.has(name))
      refuse(cat(m_, {label, ": value ", repr_of(name, m_), " is defined in terms of itself (X.680 16.2)"}));
    values_in_progress_.add(name);
    try {
      const Ty *governor = type(a->c1, cat(m_, {label, " (value ", name, ")"}));
      const Val *v = value(a->c2, governor, label);
      values_in_progress_.discard(name);
      return v;
    } catch (...) {
      values_in_progress_.discard(name);
      throw;
    }
  }

  // `_named_value`: a bare identifier as a value -- an ENUMERATED/INTEGER item, or a valuereference.
  const Val *named_value(std::string_view name, const Ty *built, std::string_view label, const char *what) {
    auto number = [&](std::string_view n) {
      Val *v = mkval(VK::Int);
      v->s = n;
      return v;
    };
    if (built && built->k == TK::Primitive) {
      for (const NamedNum &n : built->enumeration)
        if (n.name == name) return number(n.number);
      for (const NamedNum &n : built->enum_extension)
        if (n.name == name) return number(n.number);
    }
    V<std::string_view> holders(m_);
    if (built && built->k == TK::Primitive && !built->name.empty()) holders.push_back(built->name);
    std::string_view first = label.substr(0, label.find(' '));
    V<std::string_view> parts(m_);
    for (std::string_view rest = first;;) {
      std::size_t dot = rest.find('.');
      parts.push_back(rest.substr(0, dot));
      if (dot == std::string_view::npos) break;
      rest.remove_prefix(dot + 1);
    }
    for (std::size_t n = parts.size(); n > 1; --n) {
      std::size_t len = 0;
      for (std::size_t k = 0; k < n; ++k) len += parts[k].size() + (k ? 1 : 0);
      holders.push_back(first.substr(0, len));
    }
    holders.push_back(label.substr(0, label.find('.')));
    for (std::string_view holder : holders) {
      OMap<S> *const *table = enumerations.find(holder);
      if (table && (*table)->size())
        if (const S *n = (*table)->find(name)) return number(*n);
    }
    for (std::size_t k = 0; k < enumerations.size(); ++k) {
      const S *n = enumerations.val(k)->find(name);
      if (!n) continue;
      Ty **t = types.find(enumerations.key(k));
      if (t && *t == built) return number(*n);
    }
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) {
        ModRef *mr = imported->val(k);
        OMap<OMap<S> *> *tables = mod_enumerations(mr);
        if (!tables) continue;
        for (std::size_t j = 0; j < tables->size(); ++j) {
          const S *n = tables->val(j)->find(name);
          if (!n || !types_has(mr, tables->key(j))) continue;
          if (types_get(mr, tables->key(j)) == built) return number(*n);
        }
      }
    if (const LNode *a = last_assignment(node, A::ValueAssignment, name)) return assigned_value(a, label);
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) {
        const LNode *inner = mod_node(imported->val(k));
        const LNode *found = inner ? last_assignment(inner, A::ValueAssignment, name) : nullptr;
        if (found) return child(imported->key(k), imported->val(k))->assigned_value(found, label);
      }
    std::string_view shown = ty_name(built, m_);
    if (std::string_view(what) != "DEFAULT")
      refuse(cat(m_, {label, ": ", what, " ", repr_of(name, m_), ", which is neither an enumeration item of ", shown,
                      " nor a value assigned in this module or one it imports"}));
    refuse(cat(m_, {label, ": DEFAULT ", repr_of(name, m_), " is neither an enumeration item of ", shown,
                    " nor a value assigned in this module or one it imports"}));
  }

  // --- imported modules: a LoweredModule's attributes, or a sibling's, live -----------------------------------------

  bool types_has(ModRef *mr, std::string_view name) {
    return mr->lowered ? mr->lowered->types->has(name) : mr->sibling->assignments.has(name);
  }
  // `module.types[name]`; a sibling builds it, its refusal its own (`SiblingRefused`).
  const Ty *types_get(ModRef *mr, std::string_view name) {
    if (mr->lowered) {
      Ty **t = mr->lowered->types->find(name);
      return t ? *t : nullptr;
    }
    Lowerer *sib = mr->sibling;
    try {
      return sib->type_by_name(name);
    } catch (const SemErr &e) {
      throw SemErr{cat(m_, {"imports from ", sib->node->s, ", which refuses: ", e.message}), S(sib->node->s, m_)};
    } catch (const SynErr &e) {
      throw SemErr{cat(m_, {"imports from ", sib->node->s, ", which refuses: ", e.message}), S(sib->node->s, m_)};
    }
  }
  static const LNode *mod_node(const ModRef *mr) { return mr->lowered ? mr->lowered->node : mr->sibling->node; }
  static Env *mod_imports(const ModRef *mr) { return mr->lowered ? mr->lowered->imports : mr->sibling->imported; }
  static OMap<OMap<S> *> *mod_enumerations(const ModRef *mr) {
    return mr->lowered ? mr->lowered->enumerations : &mr->sibling->enumerations;
  }
  // `_exported_type`: `name` as `module` offers it, its own or one it imports and so re-exports.
  const Ty *exported_type(ModRef *module, std::string_view name, V<const ModRef *> &via) {
    if (types_has(module, name)) return types_get(module, name);
    const LNode *n = mod_node(module);
    if (!n || std::find(via.begin(), via.end(), module) != via.end()) return nullptr;
    for (const LNode *item : n->l1) {
      if (std::find(item->ss.begin(), item->ss.end(), name) == item->ss.end()) continue;
      Env *env = mod_imports(module);
      ModRef *const *source = env ? env->find(item->s) : nullptr;
      if (source) {
        via.push_back(module);
        return exported_type(*source, name, via);
      }
    }
    return nullptr;
  }

  // --- `_substitute`: every dummy reference replaced by what its binding denotes (X.683 9.7) -------------------------

  const LNode *substitute(const LNode *x, Bindings *b) {
    if (!x || x->k == A::Name || x->k == A::PreLowered || x->k == A::Constraint) return x;
    if (x->k == A::TypeRef) {
      Binding *const *bound = x->h2 ? nullptr : b->find(x->s);
      return bound ? as_type(*bound, x->s) : x;
    }
    if (x->k == A::RefValue) {
      Binding *const *bound = b->find(x->s);
      return bound ? as_value(*bound, x->s) : x;
    }
    LNode *y = copy_node(x, run_.pool);
    switch (x->k) {
      case A::ParameterizedRef:
        for (LNode *&a : y->l1) a = const_cast<LNode *>(substitute_actual(a, b));
        return y;
      case A::TableConstraint:
        if (Binding *const *bound = b->find(x->s)) y->s = as_name(*bound, x->s, {PK::ObjectSet});
        if (x->c1) {
          LNode *spec = copy_node(x->c1, run_.pool);
          for (LNode *&e : spec->l1) e = const_cast<LNode *>(substitute_element(e, b));
          y->c1 = spec;
        }
        return y;
      case A::OpenTypeNode:
        if (x->h2)
          if (Binding *const *bound = b->find(x->s2)) y->s2 = as_name(*bound, x->s2, {PK::Class});
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        return y;
      case A::Constrained:
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        for (LNode *&c : y->l1) c = const_cast<LNode *>(substitute_constraint(c, b));
        return y;
      case A::ObjectSetAssignment:
        for (LNode *&e : y->l1) e = const_cast<LNode *>(substitute_element(e, b));
        return y;
      default:  // a tuple, or any other dataclass: every node and list field
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        y->c2 = const_cast<LNode *>(substitute(x->c2, b));
        for (V<LNode *> *l : {&y->l1, &y->l2, &y->l3})
          for (LNode *&e : *l) e = const_cast<LNode *>(substitute(e, b));
        return y;
    }
  }
  // `_substitute_actual`: an actual of a nested reference, a dummy name replaced by what it is bound to.
  const LNode *substitute_actual(const LNode *a, Bindings *b) {
    if (a && a->k == A::Name) {
      Binding *const *bound = b->find(a->s);
      return bound ? as_actual(*bound) : a;
    }
    if (a && a->k == A::BracedActual) return substitute_braced(a, b);
    return substitute(a, b);
  }
  // `_substitute_element`: an element of an object set.
  const LNode *substitute_element(const LNode *e, Bindings *b) {
    if (e && e->k == A::Name) {
      Binding *const *bound = b->find(e->s);
      if (!bound) return e;
      LNode *n = lnode(A::Name, run_.pool);
      n->s = as_name(*bound, e->s, {PK::Object, PK::ObjectSet});
      return n;
    }
    if (e && e->k == A::Tuple) {
      LNode *t = copy_node(e, run_.pool);
      for (LNode *&s : t->l1) s = const_cast<LNode *>(substitute(s, b));
      return t;
    }
    return substitute(e, b);
  }
  // `_substitute_constraint`: a value dummy becomes its value, a value-set dummy its element.
  const LNode *substitute_constraint(const LNode *c, Bindings *b) {
    if (c && (c->k == A::ContentsConstraint || c->k == A::UserConstraint)) return substitute(c, b);
    if (!c || c->k != A::Constraint) return c;
    auto value_of = [&](const Val *ref, const char *) -> const Val * {
      Binding *const *bound = b->find(ref->s);
      if (!bound) return ref;  // a module value: resolved when the constraint is attached
      if ((*bound)->kind != PK::Value)
        refuse(cat(m_, {"dummy ", ref->s, " stands for a ", pk_name((*bound)->kind),
                        ", but the constraint uses it as a value (X.683 9.6)"}));
      return (*bound)->node->val;
    };
    auto subtype_of = [&](const Con *ref, const char *) -> const Con * {
      Binding *const *bound = b->find(ref->name);
      if (!bound) return ref;
      if ((*bound)->kind == PK::ValueSet) return (*bound)->element;
      if ((*bound)->kind == PK::Type) {
        const LNode *a = (*bound)->node;
        if (!a || a->k != A::TypeRef) return ref;
        Con *t = run_.pool.make<Con>(CK::TypeRef, m_);
        t->name = a->s;
        return t;
      }
      refuse(cat(m_, {"dummy ", ref->name, " stands for a ", pk_name((*bound)->kind),
                      ", but the constraint uses it as a contained subtype (X.683 9.6)"}));
    };
    const Con *r = resolve_refs(c->con, value_of, subtype_of, "value");
    if (r == c->con) return c;
    LNode *n = lnode(A::Constraint, run_.pool);
    n->con = const_cast<Con *>(r);
    return n;
  }
  // `_substitute_braced`: a braced actual inside a template body, a dummy it names replaced token by token.
  const LNode *substitute_braced(const LNode *a, Bindings *b) {
    V<char32_t> cps(m_);
    decode_utf8(reinterpret_cast<const unsigned char *>(a->s.data()), a->s.size(), cps);
    Lexer lex(cps, "<actual>", m_);
    V<Tok> tokens = lex.tokens();
    bool any = false;
    for (const Tok &t : tokens)
      if ((t.kind == K::Ident || t.kind == K::TypeRef) && b->has(t.text)) any = true;
    if (!any) return a;
    S out(m_);
    bool first = true;
    for (const Tok &t : tokens) {
      if (t.kind == K::End) continue;
      if (!first) out += ' ';
      first = false;
      Binding *const *bound = (t.kind == K::Ident || t.kind == K::TypeRef) ? b->find(t.text) : nullptr;
      if (!bound) {
        V<Tok> one(m_);
        one.push_back(Tok{t.kind, S(t.text, m_), t.line, t.col});
        out += render_tokens(one, m_);
        continue;
      }
      const Binding *bd = *bound;
      if ((bd->kind == PK::Class || bd->kind == PK::Object || bd->kind == PK::ObjectSet) && bd->has_name) {
        out += bd->name;
        continue;
      }
      const Val *v = bd->kind == PK::Value ? bd->node->val : nullptr;
      if (v && v->k == VK::Bool) {
        out += v->b ? "TRUE" : "FALSE";
      } else if (v && v->k == VK::Int) {
        out += v->s;
      } else if (v && v->k == VK::Str) {
        out += '"';
        for (char c : v->s) {
          if (c == '"') out += "\"\"";
          else out += c;
        }
        out += '"';
      } else {
        refuse(cat(m_, {"the braced actual ", repr_of(a->s, m_), " names dummy ", t.text, ", bound to a ",
                        pk_name(bd->kind), " that has no single-token spelling; name it instead (X.683 9.7)"}));
      }
    }
    LNode *n = lnode(A::BracedActual, run_.pool);
    n->s = std::move(out);
    return n;
  }

  // --- state ---------------------------------------------------------------------------------------------------

  struct Building {
    S key, name;
  };
  V<IncKey> including_{m_};
  V<SelKey> selecting_{m_};
  OMap<const Table *> tables_;
  Registry instances_;
  NameSet instances_in_progress_;
  OMap<const LNode *> instance_bodies_;
  OMap<Lowerer *> children_;
  OMap<const Row *> prebuilt_rows_;
  NameSet in_progress_;
  V<Building> building_;
  V<Ty *> forwards_;
  V<Ty *> deferred_choices_;
  V<std::pair<Ty *, bool>> decided_early_;
  NameSet values_in_progress_;
  OMap<PK> dummy_kinds_;
  NameSet classifying_{run_.pool};
  V<const LNode *> info_nodes_{m_};
  V<const ClassInfo *> infos_{m_};
  V<LNode *> empty_{m_};
};

}  // namespace

namespace {

// --- `type_inventory` and `inventory_digest` ---------------------------------------------------------------------

void type_inventory(const Lowered *lm, V<S> &lines, Mem *m) {
  V<std::string_view> names(m);
  for (std::size_t k = 0; k < lm->types->size(); ++k) names.push_back(lm->types->key(k));
  std::sort(names.begin(), names.end());
  Inventory inv(m);
  for (std::string_view name : names) {
    S line(name, m);
    line += " = ";
    line += inv.shape(*lm->types->find(name));
    lines.push_back(std::move(line));
  }
}

// --- `corpus.census` -----------------------------------------------------------------------------------------------

struct Mod {
  explicit Mod(Mem *m) : source(m), name(m), key(m), text(m) {}
  S source, name, key, text;
};

struct RowOut {
  explicit RowOut(Mem *m) : stage(m), message(m), digest(m), notes(m), inventory(m) {}
  bool set = false;
  bool compiled = false;
  S stage, message, digest;
  std::size_t types = 0;
  V<S> notes;
  V<S> inventory;
};

void put_row_json(S &out, const RowOut &r) {
  if (r.compiled) {
    out += "{\"status\": \"compiled\", \"types\": ";
    put_int(out, static_cast<long>(r.types));
    out += ", \"digest\": ";
    put_json(out, r.digest);
  } else {
    out += "{\"status\": \"refused\", \"stage\": ";
    put_json(out, r.stage);
    out += ", \"message\": ";
    put_json(out, r.message);
  }
  if (!r.notes.empty()) {
    out += ", \"resolved_by_oid\": [";
    for (std::size_t k = 0; k < r.notes.size(); ++k) {
      if (k) out += ", ";
      put_json(out, r.notes[k]);
    }
    out += "]";
  }
  out += "}";
}

class Census {
 public:
  Census(Run &run) : run_(run), m_(run.mem), rows_(run.pool), nodes_(run.pool), lowered_(run.pool),
                     deps_(run.pool) {}

  void go(const V<Mod *> &modules, const V<S> &order_in, bool inventory, S &out) {
    Mem *m = m_;
    OMap<Mod *> by_key(run_.pool);
    for (Mod *mod : modules) by_key.set(mod->key, mod);
    V<S> sources(m);
    if (!order_in.empty()) {
      for (const S &s : order_in) sources.push_back(S(s, m));
    } else {
      for (Mod *mod : modules)
        if (std::find(sources.begin(), sources.end(), mod->source) == sources.end()) sources.push_back(S(mod->source, m));
      std::sort(sources.begin(), sources.end());
    }
    for (Mod *mod : modules) {  // parse each, in order; a later module of a key replaces the earlier
      row_of(mod->key);
      try {
        bool not_utf8 = false;
        V<char32_t> cps(m);
        not_utf8 = !decode_utf8(reinterpret_cast<const unsigned char *>(mod->text.data()), mod->text.size(), cps);
        if (not_utf8) throw NotUtf8{};
        Lexer lex(cps, mod->key, m);
        struct Holder : Obj {
          Holder(V<Tok> t, std::string_view src, Mem *mm) : parser(std::move(t), src, mm, false), mod(mm) {}
          Parser parser;
          Module mod;
        };
        Holder *h = run_.pool.make<Holder>(lex.tokens(), mod->key, m);
        h->mod = h->parser.parse_module();
        if (h->parser.cur().kind != K::End) {
          S msg("unexpected ", m);
          put_repr(msg, h->parser.cur().text);
          msg += " after END";
          h->parser.fail(msg);
        }
        nodes_.set(mod->key, from_module(h->mod, run_.pool));
      } catch (const Syntax &refused) {
        refuse_row(mod->key, "parse", refused.message);
      }
    }
    // a module identifier's numeric arcs, where each is written with one
    OMap<S> by_oid(run_.pool);
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      S arcs(m);
      if (numeric(nodes_.val(k)->c1, arcs) && !by_oid.has(arcs)) by_oid.set(arcs, S(nodes_.key(k), m));
    }
    OMap<V<S> *> renamed(run_.pool);
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      std::string_view key = nodes_.key(k);
      Deps *d = run_.pool.make<Deps>(m);
      for (const LNode *item : nodes_.val(k)->l1) {
        S dep(m);
        bool found = false;
        S arcs(m);
        if (numeric(item->c1, arcs) && by_oid.has(arcs)) {
          dep = *by_oid.find(arcs);
          found = true;
          if ((*nodes_.find(dep))->s != item->s) {
            V<S> **notes = renamed.find(key);
            if (!notes) {
              renamed.set(key, run_.pool.make<VSObj>(m));
              notes = renamed.find(key);
            }
            (*notes)->push_back(cat(m, {item->s, " -> ", dep}));
          }
        } else {
          S own = cat(m, {key.substr(0, key.find('/')), "/", item->s});
          if (by_key.has(own)) {
            dep = std::move(own);
            found = true;
          } else {
            for (std::size_t s = sources.size(); s-- > 0;) {
              S cand = cat(m, {sources[s], "/", item->s});
              if (by_key.has(cand)) {
                dep = std::move(cand);
                found = true;
                break;
              }
            }
          }
        }
        d->names.push_back(S(item->s, m));
        d->deps.push_back(std::move(dep));
        d->found.push_back(found);
      }
      deps_.set(key, d);
    }
    V<V<S> *> groups(m);
    components(groups);
    for (V<S> *group : groups) run_group(*group);
    for (std::size_t k = 0; k < renamed.size(); ++k) {
      V<S> notes(m);
      for (const S &n : *renamed.val(k))
        if (std::find(notes.begin(), notes.end(), n) == notes.end()) notes.push_back(S(n, m));
      std::sort(notes.begin(), notes.end());
      RowOut *r = row_of(renamed.key(k));
      r->notes = std::move(notes);
    }
    for (std::size_t k = 0; k < keys_.size(); ++k) {
      RowOut *r = *rows_.find(keys_[k]);
      out += "M ";
      put_json(out, keys_[k]);
      out += ' ';
      put_row_json(out, *r);
      out += '\n';
      if (inventory && r->compiled)
        for (const S &line : r->inventory) {
          out += "I ";
          out += line;
          out += '\n';
        }
    }
  }

  struct NotUtf8 {};

 private:
  struct VSObj : Obj, V<S> {
    explicit VSObj(Mem *m) : V<S>(m) {}
  };
  struct Deps : Obj {
    explicit Deps(Mem *m) : names(m), deps(m), found(m) {}
    V<S> names, deps;
    V<bool> found;
  };

  RowOut *row_of(std::string_view key) {
    if (RowOut **r = rows_.find(key)) return *r;
    struct RowObj : Obj, RowOut {
      explicit RowObj(Mem *m) : RowOut(m) {}
    };
    RowObj *r = run_.pool.make<RowObj>(m_);
    rows_.set(key, r);
    keys_.push_back(S(key, m_));
    return r;
  }
  bool has_row(std::string_view key) {
    RowOut **r = rows_.find(key);
    return r && (*r)->set;
  }
  bool row_compiled(std::string_view key) {
    RowOut **r = rows_.find(key);
    return r && (*r)->set && (*r)->compiled;
  }
  void refuse_row(std::string_view key, std::string_view stage, std::string_view message) {
    RowOut *r = row_of(key);
    r->set = true;
    r->compiled = false;
    r->stage = stage;
    r->message = message;
  }

  // `numeric(oid)`: a module identifier's arcs as numbers (one text, `a.b.c`), where each is written with one.
  static bool numeric(const LNode *oid, S &out) {
    if (!oid) return false;
    for (const LNode *arc : oid->l1) {
      std::string_view number;
      if (arc->hn) number = arc->n;
      else if (const char *w = Lowerer::well_known_arc(arc->s)) number = w;
      else return false;
      if (!out.empty()) out += '.';
      out += number;
    }
    out += '#';  // the empty identifier `{}` is a key of its own
    return true;
  }

  // Tarjan's strongly connected components of the import graph, each after the ones it imports from.
  void components(V<V<S> *> &out) {
    Mem *m = m_;
    OMap<long> index(run_.pool), low(run_.pool);
    NameSet on(run_.pool);
    V<std::string_view> stack(m);
    struct Frame {
      std::string_view key;
      std::size_t next;
    };
    for (std::size_t r = 0; r < nodes_.size(); ++r) {
      std::string_view root = nodes_.key(r);
      if (index.has(root)) continue;
      V<Frame> work(m);
      auto visit = [&](std::string_view key) {
        long n = static_cast<long>(index.size());
        index.set(key, n);
        low.set(key, n);
        stack.push_back(key);
        on.add(key);
        work.push_back(Frame{key, 0});
      };
      visit(root);
      while (!work.empty()) {
        Frame &f = work.back();
        Deps *d = *deps_.find(f.key);
        std::string_view nxt;
        bool have = false;
        while (f.next < d->deps.size()) {
          std::size_t i = f.next++;
          if (d->found[i] && nodes_.has(d->deps[i])) {
            nxt = d->deps[i];
            have = true;
            break;
          }
        }
        if (have) {
          if (!index.has(nxt)) {
            visit(nxt);
          } else if (on.has(nxt)) {
            long &lk = *low.find(f.key);
            lk = std::min(lk, *index.find(nxt));
          }
          continue;
        }
        std::string_view key = f.key;
        work.pop_back();
        if (!work.empty()) {
          long &lp = *low.find(work.back().key);
          lp = std::min(lp, *low.find(key));
        }
        if (*low.find(key) == *index.find(key)) {
          VSObj *group = run_.pool.make<VSObj>(m);
          for (;;) {
            std::string_view member = stack.back();
            stack.pop_back();
            on.discard(member);
            group->push_back(S(member, m));
            if (member == key) break;
          }
          out.push_back(group);
        }
      }
    }
  }

  void refuse_importers_of_refused(const V<S> &group, const V<S> &members) {
    bool changed = true;
    while (changed) {
      changed = false;
      for (const S &key : group) {
        if (has_row(key) && !row_compiled(key)) continue;
        Deps *d = *deps_.find(key);
        for (std::size_t i = 0; i < d->deps.size(); ++i) {
          const S &dep = d->deps[i];
          if (d->found[i] && std::find(members.begin(), members.end(), dep) != members.end() && has_row(dep) &&
              !row_compiled(dep)) {
            refuse_row(key, "import", cat(m_, {"imports ", d->names[i], " (", dep, "), which is refused"}));
            changed = true;
            break;
          }
        }
      }
    }
  }

  void run_group(const V<S> &group) {
    Mem *m = m_;
    for (const S &key : group) {
      Deps *d = *deps_.find(key);
      for (std::size_t i = 0; i < d->deps.size(); ++i) {
        if (!d->found[i]) {
          refuse_row(key, "import", cat(m, {"imports ", d->names[i], ", which no corpus source carries"}));
          break;
        }
        const S &dep = d->deps[i];
        bool member = std::find(group.begin(), group.end(), dep) != group.end();
        if (!member && !row_compiled(dep)) {
          refuse_row(key, "import", cat(m, {"imports ", d->names[i], " (", dep, "), which is refused"}));
          break;
        }
      }
    }
    refuse_importers_of_refused(group, group);
    V<S> live(m);
    for (const S &key : group)
      if (!has_row(key)) live.push_back(S(key, m));
    bool self_import = false;
    if (live.size() == 1) {
      Deps *d = *deps_.find(live[0]);
      for (std::size_t i = 0; i < d->deps.size(); ++i) self_import = self_import || (d->found[i] && d->deps[i] == live[0]);
    }
    if (group.size() == 1 && live.size() == 1 && !self_import) {
      Env *env = imports_of(live[0], nullptr);
      run_one(live[0], run_.pool.make<Lowerer>(*nodes_.find(live[0]), env, run_), nullptr);
      return;
    }
    if (!live.empty()) {
      // `sibling_lowerers`: one lowerer per module, each seeing the others as siblings and the rest as imports
      Env *outer = run_.pool.make<Env>(run_.pool);
      for (const S &k : live) {
        Deps *d = *deps_.find(k);
        for (std::size_t i = 0; i < d->deps.size(); ++i)
          if (std::find(group.begin(), group.end(), d->deps[i]) == group.end())
            outer->set(d->names[i], (*lowered_.find(d->deps[i]))->ref);
      }
      OMap<Lowerer *> lowerers(run_.pool);
      OMap<S> siblings(run_.pool);
      for (const S &k : live) {
        const LNode *n = *nodes_.find(k);
        lowerers.set(n->s, run_.pool.make<Lowerer>(n, nullptr, run_));
        siblings.set(n->s, S(k, m));
      }
      for (std::size_t i = 0; i < lowerers.size(); ++i) {
        Env *env = run_.pool.make<Env>(run_.pool);
        for (std::size_t k = 0; k < outer->size(); ++k) env->set(outer->key(k), outer->val(k));
        for (std::size_t j = 0; j < lowerers.size(); ++j) {
          if (lowerers.key(j) == lowerers.key(i)) continue;
          ModRef *mr = run_.pool.make<ModRef>();
          mr->sibling = lowerers.val(j);
          env->set(lowerers.key(j), mr);
        }
        lowerers.val(i)->imported = env;
      }
      for (const S &k : live) run_one(k, *lowerers.find((*nodes_.find(k))->s), &siblings);
    }
    refuse_importers_of_refused(group, group);
  }

  Env *imports_of(std::string_view key, const V<S> *within) {
    Env *env = run_.pool.make<Env>(run_.pool);
    Deps *d = *deps_.find(key);
    for (std::size_t i = 0; i < d->deps.size(); ++i) {
      if (within && std::find(within->begin(), within->end(), d->deps[i]) != within->end()) continue;
      Lowered **lm = lowered_.find(d->deps[i]);
      env->set(d->names[i], lm ? (*lm)->ref : nullptr);
    }
    return env;
  }

  void run_one(std::string_view key_in, Lowerer *lowerer, OMap<S> *siblings) {
    S key(key_in, m_);
    try {
      Lowered *lm = lowerer->run();
      lowered_.set(key, lm);
      V<S> lines(m_);
      type_inventory(lm, lines, m_);
      S joined(m_);
      for (std::size_t k = 0; k < lines.size(); ++k) {
        if (k) joined += '\n';
        joined += lines[k];
      }
      RowOut *r = row_of(key);
      r->set = true;
      r->compiled = true;
      r->types = lm->types->size();
      r->digest = sha64(joined, m_);
      r->inventory = std::move(lines);
    } catch (const SemErr &e) {
      if (!e.module.empty()) {  // the refusal is the sibling's: this module imports it
        const S *dep = siblings ? siblings->find(e.module) : nullptr;
        refuse_row(key, "import", cat(m_, {"imports ", e.module, " (", dep ? std::string_view(*dep) : std::string_view(e.module), "), which is refused"}));
      } else {
        refuse_row(key, "lower", e.message);
      }
    } catch (const SynErr &e) {
      refuse_row(key, "lower", e.message);
    } catch (const Syntax &e) {
      refuse_row(key, "lower", e.message);
    } catch (const Crash &c) {
      refuse_row(key, "crash", cat(m_, {c.type, ": ", c.message}));
    }
  }

  Run &run_;
  Mem *m_;
  V<S> keys_{m_};
  OMap<RowOut *> rows_;
  OMap<const LNode *> nodes_;
  OMap<Lowered *> lowered_;
  OMap<Deps *> deps_;
};

// The X.681 useful classes as ast.py's ClassAssignments (`predefined_classes`), and the run's constants.
void prepare(Run &run) {
  Mem *m = run.mem;
  S text("X681 DEFINITIONS ::= BEGIN\nTYPE-IDENTIFIER ::= ", m);
  text += kTypeIdentifier;
  text += "\nABSTRACT-SYNTAX ::= ";
  text += kAbstractSyntax;
  text += "\nEND\n";
  V<char32_t> cps(m);
  decode_utf8(reinterpret_cast<const unsigned char *>(text.data()), text.size(), cps);
  Lexer lex(cps, "<X.681 Annex A, Annex B>", m);
  struct Boot : Obj {
    Boot(V<Tok> t, Mem *mm) : parser(std::move(t), "<X.681 Annex A, Annex B>", mm, true), mod(mm) {}
    Parser parser;
    Module mod;
  };
  Boot *boot = run.pool.make<Boot>(lex.tokens(), m);
  boot->mod = boot->parser.parse_module();
  const LNode *module = from_module(boot->mod, run.pool);
  for (const LNode *a : module->l2) run.predefined.set(a->s, a);
  run.integer = run.pool.make<Ty>(TK::Primitive, m);
  run.integer->universal = 2;
  run.integer->name = std::string_view("INTEGER");
  run.null = run.pool.make<Val>(VK::Null, m);
}

}  // namespace

namespace {

// --- `encode_tlv(type.encode(value))`: DER, for an open type's value (X.681 14.6) ------------------------------------

// An encoding: its identifier, and its contents -- a constructed one's is its children's encodings, in order, so
// `encode_tlv` of it is the identifier, the length and these octets.
struct Enc {
  Tag tag;
  S body;
};

class Der {
 public:
  explicit Der(Run &run) : run_(run), m_(run.mem) {}

  // `encode_tlv(kind.encode(value))`.
  S encode(const Ty *t, const Val *v) {
    Enc e = encode_type(t, v);
    return tlv(e);
  }

 private:
  [[noreturn]] void fail(S msg, long offset = -1) {
    if (offset >= 0) {
      msg += " (at octet ";
      put_int(msg, offset);
      msg += ")";
    }
    throw asn1_error(m_, std::move(msg));
  }
  static const char *type_name(const Val *v) {
    switch (v->k) {
      case VK::None: return "NoneType";
      case VK::Bool: return "bool";
      case VK::Int: return "int";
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

  // --- decimal integers -> octets
  static unsigned divmod_small(S &mag, unsigned d) {  // mag /= d, in place; the remainder
    unsigned long long rem = 0;
    S q(mag.get_allocator());
    for (char c : mag) {
      rem = rem * 10 + static_cast<unsigned>(c - '0');
      q.push_back(static_cast<char>('0' + rem / d));
      rem %= d;
    }
    std::size_t lead = 0;
    while (lead + 1 < q.size() && q[lead] == '0') ++lead;
    mag.assign(q, lead);
    return static_cast<unsigned>(rem);
  }
  S base256(std::string_view mag_in) {  // big-endian, at least one octet
    S mag(mag_in, m_), out(m_);
    do out.insert(out.begin(), static_cast<char>(divmod_small(mag, 256)));
    while (mag != "0");
    return out;
  }
  void base128(S &out, std::string_view mag_in) {  // a subidentifier
    S mag(mag_in, m_), groups(m_);
    groups.push_back(static_cast<char>(divmod_small(mag, 128)));
    while (mag != "0") groups.push_back(static_cast<char>(divmod_small(mag, 128) | 0x80));
    for (std::size_t k = groups.size(); k-- > 0;) out.push_back(groups[k]);
  }
  S integer(std::string_view v) {  // X.690 8.3: two's complement in the fewest octets
    if (!big_neg(v)) {
      S b = base256(v);
      if (static_cast<unsigned char>(b[0]) & 0x80) b.insert(b.begin(), '\0');
      return b;
    }
    S mag = big_step(big_mag(v), -1, m_);  // |v| - 1
    S b = base256(mag);
    for (char &c : b) c = static_cast<char>(~static_cast<unsigned char>(c));
    if (!(static_cast<unsigned char>(b[0]) & 0x80)) b.insert(b.begin(), static_cast<char>(0xFF));
    return b;
  }

  S tlv(const Enc &e) {  // `encode_tlv`
    S out(m_);
    long long n = 0;
    unsigned lead = static_cast<unsigned>(e.tag.cls) << 6 | (e.tag.constructed ? 0x20u : 0u);
    if (big_i64(e.tag.number, n) && n <= 30) {
      out.push_back(static_cast<char>(lead | static_cast<unsigned>(n)));
    } else {
      out.push_back(static_cast<char>(lead | 0x1F));
      base128(out, e.tag.number);
    }
    std::size_t len = e.body.size();
    if (len <= 127) {
      out.push_back(static_cast<char>(len));
    } else {
      char octets[sizeof(std::size_t)];
      int count = 0;
      for (std::size_t x = len; x; x >>= 8) octets[count++] = static_cast<char>(x & 0xFF);
      out.push_back(static_cast<char>(0x80 | count));
      while (count) out.push_back(octets[--count]);
    }
    out += e.body;
    return out;
  }
  Enc prim(int universal, S body, bool constructed = false) {
    return Enc{Tag{UNIVERSAL, big_of(universal, m_), constructed}, std::move(body)};
  }

  // `_with_own_tags`: the encoding under the type's own tags, innermost first (X.690 8.14).
  Enc with_own_tags(const Ty *t, Enc e) {
    for (std::size_t k = t->tags.size(); k-- > 0;) {
      const OwnTag &o = t->tags[k];
      if (o.ex) e = Enc{Tag{o.cls, S(o.number, m_), true}, tlv(e)};
      else e.tag = Tag{o.cls, S(o.number, m_), e.tag.constructed};
    }
    return e;
  }
  // `_apply_tag`: a component's own tag over its type's encoding.
  Enc apply_tag(const Comp *c, Enc e) {
    if (!c->has_tag) return e;
    if (c->ex) return Enc{Tag{c->tag_class, S(c->tag, m_), true}, tlv(e)};
    e.tag = Tag{c->tag_class, S(c->tag, m_), e.tag.constructed};
    return e;
  }

  Enc encode_type(const Ty *t, const Val *v) {
    switch (t->k) {
      case TK::Forward: {  // `through`: one level deeper into the recursive reference, bounded
        if (level_ >= kMaxRecursion) {
          S msg = cat(m_, {"BER: ", t->target, " recurses deeper than 64 levels, the bound every rail keeps on a "
                                               "recursive type (the BER reader's nesting bound)"});
          fail(std::move(msg));
        }
        const Ty *target = resolved(t, m_);
        ++level_;
        Enc e = [&] {
          try {
            return encode_type(target, v);
          } catch (...) {
            --level_;
            throw;
          }
        }();
        --level_;
        return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
      }
      case TK::Primitive: return primitive(t, v);
      case TK::OpenType: {
        if (v->k != VK::Bytes)
          fail(cat(m_, {t->name, ": an open type value is the contained value's complete encoding, so it must be "
                                 "bytes, not ",
                        type_name(v)}));
        std::size_t pos = 0;
        Enc e = reread(v->s, pos, 0);
        if (pos != v->s.size()) {
          S msg(m_);
          put_int(msg, static_cast<long>(v->s.size() - pos));
          msg += " trailing octet(s) after a complete encoding";
          fail(std::move(msg), static_cast<long>(pos));
        }
        return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
      }
      case TK::SequenceOf:
      case TK::SetOf: {
        V<S> children(m_);
        each(v, [&](const Val *item) { children.push_back(tlv(encode_type(t->element, item))); });
        if (t->k == TK::SetOf) sort_set_of(children);
        S body(m_);
        for (const S &c : children) body += c;
        Enc e = prim(t->k == TK::SetOf ? 17 : 16, std::move(body), true);
        return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
      }
      case TK::Sequence:
      case TK::Set: return sequence(t, v);
      case TK::Choice: {
        if (v->k != VK::Tuple || v->items.size() != 2)
          fail(cat(m_, {t->name, ": value must be an (alternative, value) pair, got ", type_name(v)}));
        const Val *chosen = v->items[0];
        for (const Comp *alt : t->comps)
          if (chosen->k == VK::Str && alt->name == chosen->s) {
            Enc e = apply_tag(alt, encode_type(alt->type, v->items[1]));
            return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
          }
        S r(m_);
        put_py_repr(r, chosen);
        fail(cat(m_, {t->name, ": ", r, " is not an alternative"}));
      }
    }
    fail(S("unreachable", m_));
  }

  // Python's iteration of a value, item by item, as SEQUENCE OF and SET OF encode it.
  template <class F> void each(const Val *v, F &&f) {
    switch (v->k) {
      case VK::List:
      case VK::Tuple:
        for (const Val *x : v->items) f(x);
        return;
      case VK::Oid:
      case VK::RelOid:
        for (const S &a : v->arcs) {
          Val *x = run_.pool.make<Val>(VK::Int, m_);
          x->s = a;
          f(x);
        }
        return;
      case VK::Bytes:
        for (char c : v->s) {
          Val *x = run_.pool.make<Val>(VK::Int, m_);
          x->s = big_of(static_cast<unsigned char>(c), m_);
          f(x);
        }
        return;
      case VK::Str:
        for (std::size_t i = 0; i < v->s.size();) {
          std::size_t at = i;
          next_cp(v->s, i);
          Val *x = run_.pool.make<Val>(VK::Str, m_);
          x->s = std::string_view(v->s).substr(at, i - at);
          f(x);
        }
        return;
      case VK::Dict:
        for (const S &key : v->keys) {
          Val *x = run_.pool.make<Val>(VK::Str, m_);
          x->s = key;
          f(x);
        }
        return;
      default: throw Crash{S("TypeError", m_), cat(m_, {"'", type_name(v), "' object is not iterable"})};
    }
  }
  // X.690 11.6: ascending, shorter encodings padded with zero octets; equal ones in the order given (Python's sort
  // is stable), by their index, so no buffer is borrowed from the global heap as `std::stable_sort` would.
  void sort_set_of(V<S> &children) {
    if (children.size() < 2) return;
    std::size_t width = 0;
    for (const S &c : children) width = std::max(width, c.size());
    V<std::size_t> order(m_);
    for (std::size_t k = 0; k < children.size(); ++k) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      const S &a = children[i], &b = children[j];
      for (std::size_t k = 0; k < width; ++k) {
        unsigned char x = k < a.size() ? static_cast<unsigned char>(a[k]) : 0;
        unsigned char y = k < b.size() ? static_cast<unsigned char>(b[k]) : 0;
        if (x != y) return x < y;
      }
      return i < j;
    });
    V<S> sorted(m_);
    for (std::size_t k : order) sorted.push_back(std::move(children[k]));
    children = std::move(sorted);
  }

  Enc sequence(const Ty *t, const Val *v) {
    V<Flat> comps(m_);
    flat_components(t->comps, comps);
    if (v->k != VK::Dict) throw Crash{S("TypeError", m_), cat(m_, {"'", type_name(v), "' object is not iterable"})};
    V<S> unknown(m_);
    for (const S &key : v->keys) {
      bool known = false;
      for (const Flat &f : comps) known = known || f.c->name == key;
      if (!known) unknown.push_back(S(key, m_));
    }
    if (!unknown.empty()) {
      std::sort(unknown.begin(), unknown.end());
      S msg = cat(m_, {t->name, ": unknown component(s) ["});
      for (std::size_t k = 0; k < unknown.size(); ++k) {
        if (k) msg += ", ";
        put_repr(msg, unknown[k]);
      }
      msg += "]";
      fail(std::move(msg));
    }
    auto get = [&](std::string_view name) -> const Val * {
      for (std::size_t k = 0; k < v->keys.size(); ++k)
        if (v->keys[k] == name) return v->items[k];
      return nullptr;
    };
    for (const Comp *c : t->comps) {  // `bracket_violation`
      if (!c->has_group) continue;
      bool carried = false;
      for (const Comp *mbr : c->group) {
        const Val *x = get(mbr->name);
        carried = carried || (x && !(mbr->has_default && py_eq(x, mbr->def)));
      }
      if (!carried) continue;
      for (const Comp *mbr : c->group)
        if (!(mbr->optional || mbr->has_default) && !get(mbr->name)) {
          S members(m_);
          for (std::size_t k = 0; k < c->group.size(); ++k) {
            if (k) members += ", ";
            members += c->group[k]->name;
          }
          fail(cat(m_, {t->name, ": the version bracket [[", members, "]] is present without its mandatory component ",
                        repr_of(mbr->name, m_), " (X.680 25.1, X.691 19.9)"}));
        }
    }
    V<S> children(m_);
    for (const Flat &f : comps) {
      const Val *item = get(f.c->name);
      if (!item) {
        if (f.optional || f.c->has_default) continue;
        fail(cat(m_, {t->name, ": component ", repr_of(f.c->name, m_), " is mandatory"}));
      }
      if (f.c->has_default && py_eq(item, f.c->def)) continue;  // X.690 11.5
      children.push_back(tlv(apply_tag(f.c, encode_type(f.c->type, item))));
    }
    if (t->k == TK::Set) sort_set_of(children);
    S body(m_);
    for (const S &c : children) body += c;
    Enc e = prim(t->k == TK::Set ? 17 : 16, std::move(body), true);
    return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
  }

  // Python's `==` between two values, for X.690 11.5's DEFAULT.
  bool py_eq(const Val *a, const Val *b) {
    if (a == b) return true;
    auto as_int = [&](const Val *x, S &out) {
      if (x->k == VK::Int) {
        out = x->s;
        return true;
      }
      if (x->k == VK::Bool) {
        out = std::string_view(x->b ? "1" : "0");
        return true;
      }
      return false;
    };
    S x(m_), y(m_);
    if (as_int(a, x) || as_int(b, y)) return as_int(a, x) && as_int(b, y) && x == y;
    bool ta = a->k == VK::Tuple || a->k == VK::Oid || a->k == VK::RelOid;
    bool tb = b->k == VK::Tuple || b->k == VK::Oid || b->k == VK::RelOid;
    if (ta || tb) {
      if (!(ta && tb)) return false;
      V<const Val *> ia(m_), ib(m_);
      each(a, [&](const Val *e) { ia.push_back(e); });
      each(b, [&](const Val *e) { ib.push_back(e); });
      if (ia.size() != ib.size()) return false;
      for (std::size_t k = 0; k < ia.size(); ++k)
        if (!py_eq(ia[k], ib[k])) return false;
      return true;
    }
    if (a->k != b->k) return false;
    switch (a->k) {
      case VK::None:
      case VK::Null: return true;
      case VK::Str:
      case VK::Bytes:
      case VK::Ref: return a->s == b->s;
      case VK::BitStr: return a->s == b->s && a->unused == b->unused;
      case VK::List:
        if (a->items.size() != b->items.size()) return false;
        for (std::size_t k = 0; k < a->items.size(); ++k)
          if (!py_eq(a->items[k], b->items[k])) return false;
        return true;
      case VK::Dict:  // the same keys, each with an equal value, in any order
        if (a->keys.size() != b->keys.size()) return false;
        for (std::size_t k = 0; k < a->keys.size(); ++k) {
          bool match = false;
          for (std::size_t j = 0; j < b->keys.size(); ++j)
            if (a->keys[k] == b->keys[j]) match = py_eq(a->items[k], b->items[j]);
          if (!match) return false;
        }
        return true;
      default: return false;
    }
  }

  Enc primitive(const Ty *t, const Val *v) {
    static constexpr int kStrings[] = {12, 18, 19, 20, 21, 22, 25, 26, 27, 28, 30, 7};
    bool is_string = std::find(std::begin(kStrings), std::end(kStrings), t->universal) != std::end(kStrings);
    if (is_string) {
      if (v->k != VK::Str) fail(cat(m_, {t->name, ": expected str, got ", type_name(v)}));
      Enc e = prim(t->universal, string(t->universal, v->s));
      return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
    }
    if (t->universal == 5 && v->k != VK::Null) {  // `require_null`
      S r(m_);
      put_py_repr(r, v);
      fail(cat(m_, {t->name, ": the value of a NULL is codec.NULL, not ", r,
                    v->k == VK::None ? "; None means an absent component" : ""}));
    }
    Enc e = to_tlv(v);
    long long n = -1;
    big_i64(e.tag.number, n);
    if (e.tag.cls == UNIVERSAL && n == t->universal) return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
    if (t->universal == 10 && e.tag.cls == UNIVERSAL && n == 2) {  // X.690 8.4: ENUMERATED borrows INTEGER's octets
      e.tag = Tag{UNIVERSAL, S("10", m_), false};
      return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
    }
    S msg = cat(m_, {t->name, ": value maps to "});
    put_tag(msg, e.tag);
    msg += ", not ";
    put_tag(msg, Tag{UNIVERSAL, big_of(t->universal, m_), false});
    fail(std::move(msg));
  }

  // `codec.to_tlv`: the value-directed mapping.
  Enc to_tlv(const Val *v) {
    switch (v->k) {
      case VK::Null: return prim(5, S(m_));
      case VK::Bool: return prim(1, S(v->b ? "\xff" : std::string_view("\0", 1), m_));
      case VK::Int: return prim(2, integer(v->s));
      case VK::BitStr: {
        S body(m_);
        if (v->s.empty()) {
          body.push_back('\0');
        } else {
          body.push_back(static_cast<char>(v->unused));
          body += v->s;
          if (v->unused) body.back() = static_cast<char>(static_cast<unsigned char>(body.back()) & ((0xFF << v->unused) & 0xFF));
        }
        return prim(3, std::move(body));
      }
      case VK::Bytes: return prim(4, S(v->s, m_));
      case VK::Str: return prim(12, string(12, v->s));
      case VK::Oid: return prim(6, oid(v->arcs));
      case VK::RelOid: {
        S body(m_);
        for (const S &a : v->arcs) {
          if (big_neg(a)) fail(S("relative OID arcs must be non-negative", m_));
          base128(body, a);
        }
        return prim(13, std::move(body));
      }
      case VK::List:
      case VK::Tuple: {
        S body(m_);
        for (const Val *x : v->items) body += tlv(to_tlv(x));
        return prim(16, std::move(body), true);
      }
      default: fail(cat(m_, {"no ASN.1 universal type is mapped to ", type_name(v)}));
    }
  }
  S oid(const V<S> &arcs) {  // X.690 8.19
    if (arcs.size() < 2) fail(S("an object identifier has at least two components (X.690 8.19.4)", m_));
    for (const S &a : arcs)
      if (big_neg(a)) fail(S("object identifier components must be non-negative", m_));
    if (big_cmp(arcs[0], "2") > 0)
      fail(cat(m_, {"the first object identifier component is 0, 1 or 2 (X.690 8.19.4 NOTE), got ", arcs[0]}));
    if (big_cmp(arcs[0], "2") < 0 && big_cmp(arcs[1], "40") >= 0)
      fail(cat(m_, {"under arc ", arcs[0], " the second component is 0..39 (X.690 8.19.4 NOTE), got ", arcs[1]}));
    S first(arcs[1], m_);  // X * 40 + Y
    for (int k = 0; k < 40 * (arcs[0][0] - '0'); ++k) first = big_step(first, 1, m_);
    S body(m_);
    base128(body, first);
    for (std::size_t k = 2; k < arcs.size(); ++k) base128(body, arcs[k]);
    return body;
  }
  // `values.encode_string`: the octets of X.690 8.23.3, the repertoire checked first.
  S string(int universal, std::string_view value) {
    auto repertoire = [&](const char *name, const char *clause, auto allowed) {
      V<char32_t> bad(m_);
      for (std::size_t i = 0; i < value.size();) {
        char32_t c = next_cp(value, i);
        if (!allowed(c) && std::find(bad.begin(), bad.end(), c) == bad.end()) bad.push_back(c);
      }
      if (bad.empty()) return;
      std::sort(bad.begin(), bad.end());
      S msg("character(s) [", m_);
      for (std::size_t k = 0; k < bad.size(); ++k) {
        if (k) msg += ", ";
        S one(m_);
        put_utf8(one, bad[k]);
        put_repr(msg, one);
      }
      msg += "] are outside the ";
      msg += name;
      msg += " repertoire";
      msg += clause;
      fail(std::move(msg));
    };
    if (universal == 19) {
      repertoire("PrintableString", " (X.680 41.4)", [](char32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               std::string_view(" '()+,-./:=?").find(static_cast<char>(c < 128 ? c : 0)) != std::string_view::npos;
      });
    } else if (universal == 18) {
      repertoire("NumericString", " (X.680 41.2)", [](char32_t c) { return (c >= '0' && c <= '9') || c == ' '; });
    } else if (universal == 22 || universal == 26) {
      repertoire(universal == 22 ? "IA5_STRING" : "VISIBLE_STRING", "", [](char32_t c) { return c < 128; });
    }
    S out(m_);
    if (universal == 20 || universal == 21) {  // latin-1
      for (std::size_t i = 0; i < value.size();) {
        std::size_t at = i;
        char32_t c = next_cp(value, i);
        if (c > 0xFF) {
          std::size_t index = cp_count(value.substr(0, at)), end = index + 1;
          for (std::size_t j = i; j < value.size() && next_cp(value, j) > 0xFF;) ++end;
          S msg("value is outside the ", m_);
          msg += universal == 20 ? "TELETEX_STRING" : "VIDEOTEX_STRING";
          msg += " repertoire: 'latin-1' codec can't encode ";
          if (end - index == 1) {
            msg += "character ";
            S one(m_);
            put_utf8(one, c);
            put_repr(msg, one);
            msg += " in position ";
            put_int(msg, static_cast<long>(index));
          } else {
            msg += "characters in position ";
            put_int(msg, static_cast<long>(index));
            msg += "-";
            put_int(msg, static_cast<long>(end - 1));
          }
          msg += ": ordinal not in range(256)";
          fail(std::move(msg));
        }
        out.push_back(static_cast<char>(c));
      }
      return out;
    }
    if (universal == 28 || universal == 30) {  // utf-32-be, utf-16-be
      for (std::size_t i = 0; i < value.size();) {
        char32_t c = next_cp(value, i);
        if (universal == 28) {
          for (int s = 24; s >= 0; s -= 8) out.push_back(static_cast<char>((c >> s) & 0xFF));
        } else if (c < 0x10000) {
          out.push_back(static_cast<char>(c >> 8));
          out.push_back(static_cast<char>(c & 0xFF));
        } else {
          char32_t x = c - 0x10000, hi = 0xD800 + (x >> 10), lo = 0xDC00 + (x & 0x3FF);
          out.push_back(static_cast<char>(hi >> 8));
          out.push_back(static_cast<char>(hi & 0xFF));
          out.push_back(static_cast<char>(lo >> 8));
          out.push_back(static_cast<char>(lo & 0xFF));
        }
      }
      return out;
    }
    out = value;  // utf-8, and ascii once the repertoire holds
    return out;
  }

  // `decode_one` and `encode_tlv` together: a BER encoding read (X.690 8.1) and written back definite and minimal.
  Enc reread(std::string_view data, std::size_t &pos, int depth) {
    if (depth > kMaxRecursion) {
      S msg("constructed nesting deeper than the decoder bound (64)", m_);
      fail(std::move(msg), static_cast<long>(pos));
    }
    std::size_t start = pos;
    if (pos >= data.size()) fail(S("truncated identifier octets", m_), static_cast<long>(pos));
    unsigned char lead = static_cast<unsigned char>(data[pos]);
    Tag tag{static_cast<int>(lead >> 6), S(m_), (lead & 0x20) != 0};
    unsigned long long number = lead & 0x1F;
    ++pos;
    if (number == 0x1F) {
      if (pos >= data.size()) fail(S("truncated high-tag-number identifier octets", m_), static_cast<long>(start));
      if (static_cast<unsigned char>(data[pos]) == 0x80)
        fail(S("high-tag-number form has a redundant leading zero group (X.690 8.1.2.4.2 c: bits 7 to 1 of the first "
               "subsequent octet shall not all be zero)",
               m_),
             static_cast<long>(start));
      number = 0;
      for (;;) {
        if (pos >= data.size()) fail(S("truncated high-tag-number identifier octets", m_), static_cast<long>(start));
        unsigned char octet = static_cast<unsigned char>(data[pos]);
        number = (number << 7) | (octet & 0x7F);
        ++pos;
        if (number > 0xFFFFFFFFull) fail(S("tag number exceeds the 32-bit decode bound", m_), static_cast<long>(start));
        if (!(octet & 0x80)) break;
      }
      if (number <= 30) {
        S msg("tag number ", m_);
        put_int(msg, static_cast<long>(number));
        msg += " used the high-tag-number form but fits the short form (X.690 8.1.2.2 applies for numbers 0 to 30)";
        fail(std::move(msg), static_cast<long>(start));
      }
    }
    tag.number = big_of(static_cast<long long>(number), m_);
    if (tag.cls == UNIVERSAL && number == 0)
      fail(S("unexpected end-of-contents octets: no indefinite-length encoding is open", m_), static_cast<long>(start));
    // decode_length
    if (pos >= data.size()) fail(S("truncated length octets", m_), static_cast<long>(pos));
    std::size_t lstart = pos;
    unsigned char initial = static_cast<unsigned char>(data[pos++]);
    S body(m_);
    if (initial == 0x80) {
      if (!tag.constructed) {
        S msg(m_);
        put_tag(msg, tag);
        msg += " uses the indefinite length form but the encoding is primitive (X.690 8.1.3.2 a)";
        fail(std::move(msg), static_cast<long>(start));
      }
      for (;;) {
        if (pos >= data.size())
          fail(S("indefinite-length encoding is not terminated by end-of-contents octets", m_), static_cast<long>(start));
        if (pos + 1 < data.size() && data[pos] == 0 && data[pos + 1] == 0) {
          pos += 2;
          break;
        }
        body += tlv(reread(data, pos, depth + 1));
      }
      return Enc{std::move(tag), std::move(body)};
    }
    unsigned long long length = initial;
    if (initial & 0x80) {
      if (initial == 0xFF) fail(S("length initial octet 0xFF is reserved (X.690 8.1.3.5 c)", m_), static_cast<long>(lstart));
      unsigned count = initial & 0x7F;
      if (count > 8) {
        S msg("long-form length declares ", m_);
        put_int(msg, count);
        msg += " octets; the decoder bounds it at 8 to refuse a hostile size before allocating";
        fail(std::move(msg), static_cast<long>(lstart));
      }
      if (pos + count > data.size()) fail(S("truncated long-form length octets", m_), static_cast<long>(lstart));
      length = 0;
      for (unsigned k = 0; k < count; ++k) length = (length << 8) | static_cast<unsigned char>(data[pos++]);
    }
    if (length > data.size() - pos) {
      S msg(m_);
      put_tag(msg, tag);
      msg += " declares ";
      char digits[24];  // eight length octets may pass 2**63: the unsigned value, in decimal
      auto [stop, ec] = std::to_chars(digits, digits + sizeof digits, length);
      (void)ec;
      msg.append(digits, stop);
      msg += " contents octets but only ";
      put_int(msg, static_cast<long>(data.size() - pos));
      msg += " remain";
      fail(std::move(msg), static_cast<long>(start));
    }
    std::size_t end = pos + static_cast<std::size_t>(length);
    if (!tag.constructed) {
      body.assign(data.substr(pos, end - pos));
      pos = end;
      return Enc{std::move(tag), std::move(body)};
    }
    std::size_t inner = pos;
    while (inner < end) {
      std::string_view window = data.substr(0, end);  // a child may not read past its parent
      body += tlv(reread(window, inner, depth + 1));
    }
    if (inner != end) {
      S msg(m_);
      put_tag(msg, tag);
      msg += " children overrun the declared contents length";
      fail(std::move(msg), static_cast<long>(start));
    }
    pos = end;
    return Enc{std::move(tag), std::move(body)};
  }

  Run &run_;
  Mem *m_;
  int level_ = 0;
};

const Val *der_encode_value(const Ty *t, const Val *v, Run &run) {
  Der der(run);
  Val *out = run.pool.make<Val>(VK::Bytes, run.mem);
  out->s = der.encode(t, v);
  return out;
}

bcir_af_status emit(const S &result, bcir_af_status status, char *out, std::size_t cap, std::size_t *out_len) {
  *out_len = result.size();
  if (result.size() >= cap)
    return result.size() == cap && cap ? (std::memcpy(out, result.data(), cap), status) : BCIR_AF_ERR_CAPACITY;
  std::memcpy(out, result.data(), result.size());
  out[result.size()] = '\0';
  return status;
}

}  // namespace

extern "C" bcir_af_status bcir_asn1_census(const bcir_asn1_module *modules, size_t count, const char *order,
                                           size_t order_len, unsigned flags, const bcir_host_allocator *allocator,
                                           char *out, size_t cap, size_t *out_len) {
  if ((!modules && count) || (!order && order_len) || !out_len || (!out && cap)) return BCIR_AF_ERR_ARG;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_AF_ERR_ARG;
  if (flags & ~static_cast<unsigned>(BCIR_AL_INVENTORY)) return BCIR_AF_ERR_ARG;
  if (count > BCIR_AL_MAX_MODULES) return BCIR_AF_ERR_SIZE;
  for (size_t k = 0; k < count; ++k) {
    const bcir_asn1_module &mod = modules[k];
    if ((!mod.source && mod.source_len) || (!mod.name && mod.name_len) || (!mod.text && mod.text_len))
      return BCIR_AF_ERR_ARG;
    if (mod.text_len > BCIR_AF_MAX_BYTES || mod.source_len > BCIR_AF_MAX_BYTES || mod.name_len > BCIR_AF_MAX_BYTES)
      return BCIR_AF_ERR_SIZE;
  }
  try {
    bcir::solver::host_resource up(allocator);
    bcir::solver::phase_arena arena(&up);
    S result(&arena);
    {
      Run run(&arena);
      prepare(run);
      V<Mod *> mods(&arena);
      struct ModObj : Obj, Mod {
        explicit ModObj(Mem *m) : Mod(m) {}
      };
      for (size_t k = 0; k < count; ++k) {
        const bcir_asn1_module &mod = modules[k];
        ModObj *x = run.pool.make<ModObj>(&arena);
        x->source.assign(mod.source ? mod.source : "", mod.source_len);
        x->name.assign(mod.name ? mod.name : "", mod.name_len);
        x->text.assign(mod.text ? mod.text : "", mod.text_len);
        x->key = x->source;
        x->key += '/';
        x->key += x->name;
        V<char32_t> probe(&arena);
        if (!decode_utf8(reinterpret_cast<const unsigned char *>(x->key.data()), x->key.size(), probe))
          return BCIR_AF_ERR_TEXT;
        mods.push_back(x);
      }
      V<S> sources(&arena);
      std::string_view rest(order ? order : "", order_len);
      while (!rest.empty()) {
        std::size_t nl = rest.find('\n');
        std::string_view line = rest.substr(0, nl);
        if (!line.empty()) sources.push_back(S(line, &arena));
        if (nl == std::string_view::npos) break;
        rest.remove_prefix(nl + 1);
      }
      Census census(run);
      try {
        census.go(mods, sources, (flags & BCIR_AL_INVENTORY) != 0, result);
      } catch (const Census::NotUtf8 &) {
        return BCIR_AF_ERR_TEXT;
      }
    }
    return emit(result, BCIR_AF_OK, out, cap, out_len);
  } catch (const TooDeep &) {
    return BCIR_AF_ERR_DEPTH;
  } catch (const std::bad_alloc &) {
    return BCIR_AF_ERR_NOMEM;
  } catch (...) {
    return BCIR_AF_ERR_NOMEM;
  }
}

extern "C" bcir_af_status bcir_asn1_ast_key(const char *text, size_t len, const char *source,
                                            const bcir_host_allocator *allocator, char *out, size_t cap,
                                            size_t *out_len) {
  if ((!text && len) || !out_len || (!out && cap)) return BCIR_AF_ERR_ARG;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_AF_ERR_ARG;
  if (len > BCIR_AF_MAX_BYTES) return BCIR_AF_ERR_SIZE;
  std::string_view src = source ? std::string_view(source) : std::string_view("<asn1>");
  try {
    bcir::solver::host_resource up(allocator);
    bcir::solver::phase_arena arena(&up);
    S result(&arena);
    bcir_af_status status = BCIR_AF_OK;
    {
      Pool pool(&arena);
      try {
        V<char32_t> cps(&arena);
        if (!decode_utf8(reinterpret_cast<const unsigned char *>(text ? text : ""), len, cps)) return BCIR_AF_ERR_TEXT;
        Lexer lex(cps, src, &arena);
        struct Holder : Obj {
          Holder(V<Tok> t, std::string_view s, Mem *mm) : parser(std::move(t), s, mm, false), mod(mm) {}
          Parser parser;
          Module mod;
        };
        Holder *h = pool.make<Holder>(lex.tokens(), src, &arena);
        h->mod = h->parser.parse_module();
        if (h->parser.cur().kind != K::End) {
          S msg("unexpected ", &arena);
          put_repr(msg, h->parser.cur().text);
          msg += " after END";
          h->parser.fail(msg);
        }
        put_key(result, from_module(h->mod, pool));
      } catch (const Syntax &refused) {
        result = refused.message;
        status = BCIR_AF_ERR_SYNTAX;
      }
    }
    return emit(result, status, out, cap, out_len);
  } catch (const TooDeep &) {
    return BCIR_AF_ERR_DEPTH;
  } catch (const std::bad_alloc &) {
    return BCIR_AF_ERR_NOMEM;
  } catch (...) {
    return BCIR_AF_ERR_NOMEM;
  }
}
