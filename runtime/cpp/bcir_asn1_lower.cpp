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
#include <optional>
#include <string_view>
#include <unordered_map>

#include "bcir_asn1_model.hpp"
#include "bcir_asn1_parse.hpp"
#include "bcir_asn1_print.hpp"
#include "bcir_asn1_values.hpp"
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
const char *class_name(const Ty *t) { return t->cut ? "Reference" : tk_name(t->k); }
// `type(constraint).__name__`.
const char *class_name(const Con *c) {
  switch (c->k) {
    case CK::TypeRef: return "TypeReference";
    case CK::Single: return "SingleValue";
    case CK::Range: return "ValueRange";
    case CK::Size: return "Size";
    case CK::From: return "PermittedAlphabet";
    case CK::Union: return "Union";
    case CK::Inter: return "Intersection";
    case CK::Ext: return "Extensible";
    case CK::Except: return "Except";
    case CK::Unmod: return c->taken ? "FromObjects" : "Unmodelled";
    case CK::Real: return "RealComponents";
  }
  return "?";
}

// A field-for-field copy (`dataclasses.replace`), the copy's fields then changed by the caller.
Ty *copy_ty(const Ty *a, Pool &pool) {
  Mem *m = pool.mem();
  Ty *b = pool.make<Ty>(a->k, m);
  b->name = a->name;
  for (const OwnTag &t : a->tags) b->tags.push_back(OwnTag{t.cls, S(t.number, m), t.ex});
  b->universal = a->universal;
  b->constraint = a->constraint;
  b->has_table_values = a->has_table_values;
  b->table_extensible = a->table_extensible;
  b->table_values.assign(a->table_values.begin(), a->table_values.end());
  b->contains = a->contains;
  b->has_encoded_by = a->has_encoded_by;
  for (const S &x : a->encoded_by) b->encoded_by.push_back(x);
  b->has_enum = a->has_enum;
  for (const NamedNum &x : a->enumeration) b->enumeration.push_back(NamedNum{S(x.name, m), S(x.number, m)});
  b->has_enum_ext = a->has_enum_ext;
  for (const NamedNum &x : a->enum_extension) b->enum_extension.push_back(NamedNum{S(x.name, m), S(x.number, m)});
  b->enum_extensible = a->enum_extensible;
  for (const NamedNum &x : a->numbers) b->numbers.push_back(NamedNum{S(x.name, m), S(x.number, m)});
  b->comps.assign(a->comps.begin(), a->comps.end());
  b->extensible = a->extensible;
  b->trailing = a->trailing;
  b->tags_checked = a->tags_checked;
  b->element = a->element;
  b->identifier = a->identifier;
  b->reference = a->reference;
  b->target = a->target;
  b->registry = a->registry;
  for (const S &x : a->cycle) b->cycle.push_back(x);
  b->cut = a->cut;
  b->lowerer = a->lowerer;
  b->definition = a->definition;
  b->table = a->table;
  b->has_field = a->has_field;
  b->field = a->field;
  b->has_value_field = a->has_value_field;
  b->value_field = a->value_field;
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
// Whether two tags are one, as X.680 8.6 compares them: by class and number.
bool tag_eq(const Tag &a, const Tag &b) { return a.cls == b.cls && a.number == b.number; }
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
bool is_asn1_error(const Crash &c) { return c.type == "Asn1Error" || c.type == "IncompleteReference"; }
// `_resolved`: a recursive reference's target once that is built; any other type itself.
const Ty *known(const Ty *built, Mem *m) {
  if (!built || built->k != TK::Forward) return built;
  try {
    return resolve(built, m);
  } catch (const Crash &c) {
    if (!is_asn1_error(c)) throw;
    return built;
  }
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

// `_shown_by`: the type whose tag an encoding of `kind` begins with: `kind` itself, or what a reference without a tag of
// its own names.
const Ty *shown_by(const Ty *kind, Mem *m) {
  for (int k = 0; k < kMaxRecursion; ++k) {
    if (kind->k != TK::Forward || !kind->tags.empty()) return kind;
    kind = resolved(kind, m);
  }
  S msg(kind->name, m);
  msg += " is defined only as a reference to itself";
  throw asn1_error(m, std::move(msg));
}

void alternative_tags(const Ty *t, V<Tag> &out, V<const Ty *> &in_progress, Mem *m);
// `Component.outer_tag()`: false when the component shows no one tag (an untagged CHOICE or open type).
bool outer_tag(const Comp *c, Tag &out, Mem *m) {
  if (!c->has_tag) {
    const Ty *kind = shown_by(c->type, m);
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
  if (shown_by(c->type, m)->k == TK::OpenType) return;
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

// What the rules on tags see of one member: what it is called, the tags an encoding of it can begin with, and whether
// that can be one this version does not name (`_UNNAMED`) or whatever tag its value has (`_ANY`).
struct Shown {
  Shown(S name, Mem *m) : called(std::move(name)), tags(m) {}
  S called;
  V<Tag> tags;
  bool unnamed = false, any = false;
};
// `_LATER`.
Shown later_version(Mem *m) {
  Shown s(S("what a later version adds", m), m);
  s.unnamed = true;
  return s;
}
// `_marks(comp)`: an untagged open type begins with any tag, an alternative a later version adds to an untagged CHOICE
// (X.680 29.9) with one this version does not name, and an untagged CHOICE with what an alternative of it does.
void mark(Shown &s, const Comp *c, Mem *m) {
  const Ty *kind = shown_by(c->type, m);
  if (c->has_tag || !kind->tags.empty()) return;
  if (kind->k == TK::OpenType) s.any = true;
  if (kind->k != TK::Choice) return;
  if (kind->extensible) s.unnamed = true;
  for (const Comp *alt : kind->comps) mark(s, alt, m);
}
// `_shown_tags(comp)`, with what the component is called.
Shown shown_tags(const Comp *c, Mem *m) {
  S called(m);
  put_repr(called, c->name);
  Shown s(std::move(called), m);
  V<const Ty *> in_progress(m);
  expected_tags(c, s.tags, in_progress, m);
  mark(s, c, m);
  return s;
}
// `_hold_distinct`: two members of `run` that show one tag are refused. A tag that can be any is no other member's to
// share.
void hold_distinct(std::string_view name, const V<const Shown *> &run, const char *clause, Mem *m) {
  auto open = std::find_if(run.begin(), run.end(), [](const Shown *s) { return s->any; });
  if (open != run.end() && run.size() > 1) {
    auto other = std::find_if(run.begin(), run.end(), [&](const Shown *s) { return s->called != (*open)->called; });
    S msg(name, m);
    msg += ": ";
    msg += (*open)->called;
    msg += " is an open type without a tag, which begins with whatever tag its value has, so nothing tells it from ";
    msg += (other == run.end() ? *open : *other)->called;
    msg += " (X.681 14.2)";
    throw asn1_error(m, std::move(msg));
  }
  for (std::size_t at = 0; at < run.size(); ++at) {
    for (const Tag &tag : run[at]->tags)
      for (std::size_t first = 0; first < at; ++first)
        for (const Tag &held : run[first]->tags)
          if (tag_eq(held, tag)) {
            S msg(name, m);
            msg += ": ";
            msg += run[first]->called;
            msg += " and ";
            msg += run[at]->called;
            msg += " share the tag ";
            put_tag(msg, tag);
            msg += " (X.680 ";
            msg += clause;
            msg += ")";
            throw asn1_error(m, std::move(msg));
          }
    for (std::size_t first = 0; run[at]->unnamed && first < at; ++first)
      if (run[first]->unnamed) {
        S msg(name, m);
        msg += ": ";
        msg += run[first]->called;
        msg += " and ";
        msg += run[at]->called;
        msg += " can each begin with a tag this version does not name, so nothing tells them apart (X.680 52.7)";
        throw asn1_error(m, std::move(msg));
      }
  }
}
// `_hold_ascending`: an addition to a SET or CHOICE whose tag does not come after those of the additions before it, in
// the canonical order of X.680 8.6.
void hold_ascending(std::string_view name, const V<const Shown *> &additions, const char *clause, Mem *m) {
  const Shown *last = nullptr;
  const Tag *greatest = nullptr;
  auto below = [](const Tag *a, const Tag *b) {
    return a->cls != b->cls ? a->cls < b->cls : big_cmp(a->number, b->number) < 0;
  };
  for (const Shown *added : additions) {
    if (added->tags.empty()) continue;
    const Tag *least = &added->tags[0], *most = least;
    for (const Tag &tag : added->tags) {
      if (below(&tag, least)) least = &tag;
      if (below(most, &tag)) most = &tag;
    }
    if (last && below(least, greatest)) {
      S msg(name, m);
      msg += ": the tag of extension addition ";
      msg += added->called;
      msg += " is below that of ";
      msg += last->called;
      msg += ", an addition before it (X.680 ";
      msg += clause;
      msg += ")";
      throw asn1_error(m, std::move(msg));
    }
    greatest = most;
    last = added;
  }
}
// `insertion_point`: where in the flat list a later version has the additions this one does not name.
std::size_t insertion_point(const V<Flat> &flat, long trailing) {
  for (std::size_t at = flat.size(); at > 0; --at)
    if (flat[at - 1].extension) return at;
  return flat.size() - static_cast<std::size_t>(trailing);
}
// `Sequence.check_tags()` (X.680 25.6, 25.7), `Set.check_tags()` (27.3) and `Choice.check_tags()` (29.3, 29.7): the tags
// that tell a decoder which component it has are distinct, and the additions' of a SET or CHOICE ascend. What a later
// version adds stands where it goes (52.7.1).
void check_tags(const Ty *t, Mem *m) {
  struct Mark {
    bool optional, addition;
  };
  V<Shown> shown(m);
  V<Mark> marks(m);
  V<const Shown *> run(m);
  if (t->k == TK::Choice) {
    for (const Comp *alt : t->comps) {
      shown.push_back(shown_tags(alt, m));
      marks.push_back(Mark{false, alt->extension});
    }
    if (t->extensible) shown.push_back(later_version(m));
  } else {  // `_listed`
    V<Flat> flat(m);
    flat_components(t->comps, flat);
    std::size_t at = t->extensible ? insertion_point(flat, t->trailing) : flat.size() + 1;
    for (std::size_t k = 0; k <= flat.size(); ++k) {
      if (k == at) {
        shown.push_back(later_version(m));
        marks.push_back(Mark{false, true});
      }
      if (k == flat.size()) break;
      shown.push_back(shown_tags(flat[k].c, m));
      marks.push_back(Mark{flat[k].c->optional || flat[k].c->has_default, flat[k].extension});
    }
  }
  if (t->k != TK::Sequence) {
    for (const Shown &s : shown) run.push_back(&s);
    hold_distinct(t->name, run, t->k == TK::Set ? "27.3" : "29.3", m);
    run.clear();
    for (std::size_t k = 0; k < marks.size(); ++k)
      if (marks[k].addition) run.push_back(&shown[k]);
    hold_ascending(t->name, run, t->k == TK::Set ? "27.3" : "29.7", m);
    return;
  }
  for (bool root_only : {true, false}) {  // each run of OPTIONAL and DEFAULT components and the one after it
    run.clear();
    for (std::size_t k = 0; k < shown.size(); ++k) {
      if (root_only && marks[k].addition) continue;
      run.push_back(&shown[k]);
      if (marks[k].optional) continue;
      hold_distinct(t->name, run, "25.6", m);
      run.clear();
    }
    hold_distinct(t->name, run, "25.6", m);
  }
  if (!t->trailing) return;
  // 25.7: from the first addition as far as the first root component after them that has to be there
  run.clear();
  for (std::size_t k = 0; k < shown.size(); ++k) {
    if (run.empty() && !marks[k].addition) continue;
    run.push_back(&shown[k]);
    if (!marks[k].optional && !marks[k].addition) break;
  }
  hold_distinct(t->name, run, "25.7", m);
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
    out += class_name(t);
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
    if (t->has_table_values) {  // the column its value is to be in (X.682 10.6)
      V<S> cells(m_);
      for (const Cell &c : t->table_values) {
        S text(m_);
        cell(text, c);
        cells.push_back(std::move(text));
      }
      std::sort(cells.begin(), cells.end());
      out += t->table_extensible ? "in+{" : "in{";
      for (std::size_t k = 0; k < cells.size(); ++k) {
        if (k) out.push_back(',');
        out += cells[k];
      }
      out.push_back('}');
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
        if (t->named_bits()) out += "{bits}";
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
        for (const S *name : {&t->identifier, &t->reference})  // what an item is called, in a value and in XER
          if (!name->empty()) {
            out += *name;
            out += ' ';
          }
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
    if (t->trailing) out += std::to_string(t->trailing);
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
  // A cell of a table: a type by its shape, a value by its value, and a value set by its class and its text.
  void cell(S &out, const Cell &c) {
    if (c.ty) {
      sub(out, c.ty);
    } else if (c.con) {
      out += class_name(c.con);
      out.push_back(':');
      put_con(out, c.con);
    } else {
      put_inv_value(out, c.val);
    }
  }
  void sub(S &out, const Ty *t) {
    out += class_name(t);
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
    if (t->has_value_field) {
      out.push_back('=');
      out += t->value_field;
    }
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
        cell(text, row->cells[order[j]]);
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
  Registry *types = nullptr;  // module.types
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
  Ty *integer = nullptr, *real_base = nullptr;  // real_base: the base of a REAL, INTEGER (2 | 10) (X.680 21.5)
  Ty *external = nullptr, *embedded_pdv = nullptr, *character_string = nullptr;  // `pdv.py`'s, in its order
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
  const LNode *by_value = nullptr;  // what gives the number where it is written as no digits (X.680 31.2.3)
};
Peeled peel_tag(const LNode *node, Pool &pool) {
  Mem *m = pool.mem();
  Peeled p{node, false, S(m), 0, CONTEXT, nullptr};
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
    p.by_value = node->c2;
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
    case A::NamedNumber: return "NamedNumber";
    case A::OidArc: return "OidArc";
    case A::IntValue: return "IntValue";
    case A::RealNumber: return "RealNumber";
    case A::SpecialReal: return "SpecialReal";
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
    case A::ContainingValue: return "ContainingValue";
    case A::FieldValue: return "FieldValue";
    case A::TypeRef: return "TypeRef";
    case A::Builtin: return "Builtin";
    case A::Tagged: return "Tagged";
    case A::Constrained: return "Constrained";
    case A::OpenTypeNode: return "OpenTypeNode";
    case A::InstanceOf: return "InstanceOf";
    case A::ClassField: return "ClassField";
    case A::ClassAssignment: return "ClassAssignment";
    case A::FieldSetting: return "FieldSetting";
    case A::ObjectAssignment: return "ObjectAssignment";
    case A::ObjectSetAssignment: return "ObjectSetAssignment";
    case A::ParameterizedAssignment: return "ParameterizedAssignment";
    case A::ParameterizedRef: return "ParameterizedRef";
    case A::ContentsConstraint: return "ContentsConstraintNode";
    case A::UserConstraint: return "UserDefinedConstraintNode";
    case A::TableConstraint: return "TableConstraintNode";
    case A::BracedActual: return "BracedActual";
    case A::SetOperation: return "SetOperation";
    case A::ObjectSetSpec: return "ObjectSetSpec";
    case A::PreLowered: return "PreLowered";
    case A::DummyType: return "DummyType";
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
    case A::Constraint: return class_name(x->con);
  }
  return "object";
}
// Whether a node is one of the notations for a value (`ast.VALUES`).
bool is_value_node(const LNode *x) {
  if (!x) return false;
  switch (x->k) {
    case A::IntValue:
    case A::StrValue:
    case A::BoolValue:
    case A::NullValue:
    case A::SpecialReal:
    case A::RealNumber:
    case A::BitsValue:
    case A::OidValue:
    case A::BracedValue:
    case A::ChoiceValue:
    case A::OpenTypeValue:
    case A::ContainingValue:
    case A::FieldValue:
    case A::RefValue: return true;
    default: return false;
  }
}
// `_beneath(node)`: the type a node is, under its tags and constraints and the mark of a dummy.
const LNode *beneath(const LNode *x) {
  while (x && (x->k == A::Tagged || x->k == A::Constrained || x->k == A::DummyType)) x = x->c1;
  return x;
}
// `_root(nodes)`: the items of a component list's extension root: those before its first marker and after its second
// (X.680 25.1).
template <class Nodes> V<const LNode *> root_items(const Nodes &nodes, Mem *m) {
  V<const LNode *> out(m);
  int markers = 0;
  for (const LNode *n : nodes) {
    if (n->k == A::ExtensionMarker) ++markers;
    else if (markers != 1) out.push_back(n);
  }
  return out;
}
// `_unbracketed(nodes)`: the items of a component list, a version bracket's in its place.
template <class Nodes> V<const LNode *> unbracketed(const Nodes &nodes, Mem *m) {
  V<const LNode *> out(m);
  for (const LNode *n : nodes) {
    if (n->k == A::ExtensionGroup) out.insert(out.end(), n->l1.begin(), n->l1.end());
    else out.push_back(n);
  }
  return out;
}
// `_is_dummy(node)`: whether the type a tag is written over is a dummy reference, constrained or not.
bool is_dummy(const LNode *x) {
  while (x && x->k == A::Constrained) x = x->c1;
  return x && x->k == A::DummyType;
}
// `_reference_name(node)`: the type reference a node is written as under its tags and constraints, which names it in
// XML (X.680 26.10), or the empty string.
std::string_view reference_name(const LNode *x) {
  x = beneath(x);
  if (x && x->k == A::PreLowered) return x->s3;
  return x && x->k == A::TypeRef ? std::string_view(x->s) : std::string_view();
}
// `_names_a_value(name)`: whether `name`, or `Module.name`, is a valuereference and no typereference (X.680 12.2, 12.4).
bool names_a_value(std::string_view name) {
  std::size_t dot = name.rfind('.');
  if (dot != std::string_view::npos) name.remove_prefix(dot + 1);
  return !name.empty() && name[0] >= 'a' && name[0] <= 'z';
}
// `_exports(module, name)`: whether other modules may refer to `name` in the one `x` is: where it lists what it
// EXPORTS, only what it lists (X.680 13.13 b, 13.14).
bool exports(const LNode *x, std::string_view name) {
  return !x || !x->hss || std::find(x->ss.begin(), x->ss.end(), name) != x->ss.end();
}
// `_render_name(node)`: the name SEQUENCE OF / SET OF is given for its element.
void put_render_name(S &out, const LNode *x) {
  while (x && x->k == A::DummyType) x = x->c1;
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
// `_refusing(build)`: a schema-level refusal (`Asn1Error`) met while lowering is the module's, in the same words.
template <class F> auto refusing(F &&build) -> decltype(build()) {
  try {
    return build();
  } catch (const Crash &c) {
    if (!is_asn1_error(c)) throw;
    Mem *m = c.message.get_allocator().resource();
    throw SemErr{S(c.message, m), S(m), S(m)};
  }
}

// A kind of assignment that a name may be of, or either of two.
struct Kinds {
  Kinds(A kind) : one(kind), other(kind) {}
  Kinds(A first, A second) : one(first), other(second) {}
  bool has(A kind) const { return kind == one || kind == other; }
  A one, other;
};
// `_assigned`: the assignment of `kind` a module makes under `name`, or nullptr (the parser refuses a name assigned twice).
const LNode *assigned(const LNode *module, Kinds kind, std::string_view name) {
  for (const LNode *a : module->l2)
    if (kind.has(a->k) && a->s == name) return a;
  return nullptr;
}
// `_ARC_NAMES`: the number X.660 gives the arc `name` beneath the ones a value has come to, or the empty string: what
// an object identifier value may write with no number (X.680 32.7).
S arc_named(const V<S> &above, std::string_view name, Mem *m) {
  struct Named {
    std::string_view above, name, number;
  };
  static constexpr Named kNames[] = {
      {"", "itu-t", "0"}, {"", "ccitt", "0"}, {"", "iso", "1"}, {"", "joint-iso-itu-t", "2"},
      {"", "joint-iso-ccitt", "2"},
      {"0", "recommendation", "0"}, {"0", "question", "1"}, {"0", "administration", "2"},
      {"0", "network-operator", "3"}, {"0", "identified-organization", "4"}, {"0", "r-recommendation", "5"},
      {"1", "standard", "0"}, {"1", "registration-authority", "1"}, {"1", "member-body", "2"},
      {"1", "identified-organization", "3"}};
  if (above.size() == 2 && above[0] == "0" && above[1] == "0" && name.size() == 1 && name[0] >= 'a' && name[0] <= 'z')
    return big_of(name[0] - 'a' + 1, m);
  if (above.size() > 1) return S(m);
  std::string_view at = above.empty() ? std::string_view() : std::string_view(above[0]);
  for (const Named &n : kNames)
    if (n.above == at && n.name == name) return S(n.number, m);
  return S(m);
}
// `identifier(oid)`: the arcs of a module's object identifier, its own or the one IMPORTS gives it, where each is a
// number or a name X.660 gives one; none for one that names a defined value, whose module the name decides.
void identifier(const LNode *oid, V<S> &arcs, Mem *m) {
  if (!oid) return;
  for (const LNode *arc : oid->l1) {
    S number = arc->hn ? S(arc->n, m) : arc->c2 ? S(m) : arc_named(arcs, arc->s, m);
    if (number.empty()) {
      arcs.clear();
      return;
    }
    arcs.push_back(std::move(number));
  }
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

const Val *der_encode_value(const Ty *t, const Val *v, Run &run);  // `encode_tlv(t.encode(v))`, below
S additions_violation(const Ty *t, const Val *v, Run &run);        // `schema.additions_violation(t, v)`, below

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
[[noreturn]] void refuse(S msg) {
  Mem *m = msg.get_allocator().resource();
  throw SemErr{std::move(msg), S(m), S(m)};
}
// `_NotAtHand`: a name IMPORTS takes from a module that is not there to read. What needs it is refused where something
// uses it, and otherwise passed over, as the import itself is (`Lowerer::hold_objects`).
struct NotAtHand : SemErr {};
// `_EmptyColumn`: information from objects none of which has the field it is taken from (X.681 15.13): refused, but where
// it is all there is of the setting of a field that may be left out (`left_out`).
struct EmptyColumn : SemErr {};

// --- a value and the type it is written for (lower.py's `_misfit`, `_held_constraint`) ------------------------------

// How the model holds a type's values (`_HOLDS`), a character string and a time being a Str.
VK holds(const Ty *t) {
  switch (t->k) {
    case TK::Sequence:
    case TK::Set: return VK::Dict;
    case TK::SequenceOf:
    case TK::SetOf: return VK::List;
    case TK::Choice: return VK::Tuple;
    case TK::OpenType: return VK::Bytes;  // the encoding of a `Type : Value` (X.681 14.6)
    default: break;
  }
  switch (t->universal) {
    case 1: return VK::Bool;
    case 2:
    case 10: return VK::Int;
    case 3: return VK::BitStr;
    case 4: return VK::Bytes;
    case 5: return VK::Null;
    case 6: return VK::Oid;
    case 9: return VK::Real;
    case 13: return VK::RelOid;
    default: return VK::Str;
  }
}
// What a value is called where the type it is written for has none such (`_HELD_AS`).
const char *called(VK k) {
  switch (k) {
    case VK::Null: return "NULL";
    case VK::Bool: return "a BOOLEAN value";
    case VK::Int: return "an INTEGER value";
    case VK::Real: return "a REAL value";
    case VK::Str: return "a character string";
    case VK::BitStr: return "a BIT STRING value";
    case VK::Bytes: return "a bstring or hstring";
    case VK::Oid: return "an OBJECT IDENTIFIER value";
    case VK::RelOid: return "a RELATIVE-OID value";
    case VK::Dict: return "a SEQUENCE or SET value";
    case VK::List: return "a SEQUENCE OF or SET OF value";
    case VK::Tuple: return "a CHOICE value";
    case VK::None:
    case VK::Ref: break;
  }
  return "nothing";
}
// `_misfit`: why the value is none of `built`'s, or the empty string: the one check a DEFAULT, an assigned value, an
// actual parameter and an object's field are held to.
S misfit(const Ty *built, const Val *v, Mem *m) {
  built = known(built, m);
  if (!built || built->k == TK::Forward) return S(m);  // no governor is known, or one that is still being built
  if (v->k != holds(built)) return cat(m, {called(v->k), " is not a value of ", built->name});
  if (v->k != VK::Str) return S(m);
  int n = built->universal;
  if (n == 35 || n == 36) return iri_violation(n, v->s, m);
  if (!is_restricted_string(n)) return time_violation(n, v->s, m);
  Alpha held = type_characters(n, m);
  for (std::size_t i = 0; i < v->s.size();) {
    std::size_t at = i;
    if (alpha_has(held, next_cp(v->s, i))) continue;
    return cat(m, {repr_of(v->s, m), " holds ", repr_of(std::string_view(v->s).substr(at, i - at), m),
                   ", which is no character of ", built->name, " (X.680 41)"});
  }
  return S(m);
}

// `_maps_to`: whether a value of `governor` can stand where one of `wanted` is asked for (X.680 C.4-C.6): of two types
// with no components they are the same type under their tags, constraints and named numbers, or two strings of C.5.2.
bool maps_to(const Ty *governor, const Ty *wanted, Mem *m) {
  governor = known(governor, m);
  wanted = known(wanted, m);
  if (!governor || !wanted || governor->k != TK::Primitive || wanted->k != TK::Primitive) return true;
  auto mapped = [](int n) { return n == 12 || n == 18 || n == 19 || n == 22 || n == 26 || n == 28 || n == 30; };
  return governor->universal == wanted->universal || (mapped(governor->universal) && mapped(wanted->universal));
}

// `oid_violation` (X.680 32.11, X.690 8.19.4): why arcs identify no object, or the empty string.
S oid_violation(const V<S> &arcs, Mem *m) {
  if (arcs.size() < 2) return S("an object identifier has at least two components (X.690 8.19.4)", m);
  for (const S &a : arcs)
    if (big_neg(a)) return S("an object identifier component is a number, zero or above (X.680 32.9)", m);
  if (big_cmp(arcs[0], "2") > 0)
    return cat(m, {"the first object identifier component is 0, 1 or 2 (X.690 8.19.4 NOTE), got ", arcs[0]});
  if (big_cmp(arcs[0], "2") < 0 && big_cmp(arcs[1], "40") >= 0)
    return cat(m, {"under arc ", arcs[0], " the second component is 0..39 (X.690 8.19.4 NOTE), got ", arcs[1]});
  return S(m);
}

// `_writes_a_real`: whether a subtype element kept as `text` is a value, or a range with an end, in a notation that only a
// REAL has (X.680 21.6): a realnumber with a point or an exponent, minus zero, or a special value.
bool writes_a_real(std::string_view text, Mem *m) {
  V<char32_t> cps(m);
  decode_utf8(reinterpret_cast<const unsigned char *>(text.data()), text.size(), cps);
  Lexer lex(cps, "<element>", m);
  long depth = 0;
  bool starts = true, negative = false;
  for (const Tok &tok : lex.tokens()) {
    auto is = [&](std::string_view word) { return tok.text == word; };
    if (starts && !is("<") && !is("-")) {
      bool special = tok.kind == K::Reserved && (is("PLUS-INFINITY") || is("MINUS-INFINITY") || is("NOT-A-NUMBER"));
      if (tok.kind == K::RealNumber || special || (negative && is("0"))) return true;
      starts = false;
    }
    negative = is("-");
    depth += (is("(") || is("{")) - (is(")") || is("}"));
    starts = starts || (depth == 0 && is(".."));
  }
  return false;
}

// `_held_constraint`: a constraint once every value it writes is one of `built`'s and each of its elements is one that
// type has (X.680 51); a range of times, which no rule here orders, is kept by its text alone.
class HeldConstraint {
 public:
  HeldConstraint(const Con *whole, const Ty *built, std::string_view label, Pool &pool)
      : whole_(whole), built_(built), kind_(known(built, pool.mem())), label_(label), pool_(pool), m_(pool.mem()),
        universal_(kind_ && kind_->k == TK::Primitive ? kind_->universal : -1),
        described_(universal_ == 7),  // an ObjectDescriptor: a string, of no restricted string type
        strings_(is_restricted_string(universal_) && !described_),
        lists_(kind_ && (kind_->k == TK::SequenceOf || kind_->k == TK::SetOf)),
        fielded_((kind_ && (kind_->k == TK::Sequence || kind_->k == TK::Set || kind_->k == TK::Choice)) ||
                 universal_ == 9 || universal_ == 14) {}
  const Con *operator()() { return go(whole_); }

 private:
  void held(const Val *v) {
    S problem = misfit(built_, v, m_);
    if (universal_ == 10 && problem.empty()) {
      // One of its identifiers, or the number one of them has, which is the same item to every rail.
      auto is = [&](const NamedNum &item) { return item.number == v->s; };
      if (std::none_of(kind_->enumeration.begin(), kind_->enumeration.end(), is) &&
          std::none_of(kind_->enum_extension.begin(), kind_->enum_extension.end(), is))
        problem = cat(m_, {v->s, " is the number of no item of ", built_->name, " (X.680 20)"});
    }
    if (!problem.empty()) fail(problem);
  }
  void applies(bool applicable, std::string_view what, std::string_view clause) {
    if (!applicable) fail(cat(m_, {what, ", not ", kind_->name, " (X.680 ", clause, ")"}));
  }
  [[noreturn]] void fail(std::string_view words) {
    S msg = cat(m_, {label_, ": constraint "});
    put_con(msg, whole_);
    msg += ": ";
    msg += words;
    refuse(std::move(msg));
  }
  const Con *go(const Con *c) {
    if (!c) return nullptr;
    Con *n = nullptr;
    switch (c->k) {
      case CK::Single: held(c->value); return c;
      case CK::Size:
        applies(lists_ || strings_ || described_ || universal_ == 3 || universal_ == 4,
                "SIZE constrains a string, a SEQUENCE OF or a SET OF", "51.5");
        return c;
      case CK::From: {
        applies(strings_ || described_, "FROM constrains a restricted character string", "51.7");
        V<const Val *> all(m_);
        written(c->inner, all);  // the parent's values too (51.7.3)
        for (const Val *v : all)
          if (v->k == VK::Str) held(v);
        return c;
      }
      case CK::Unmod: {
        if (c->taken) return c;
        struct Applicable {
          std::string_view word;
          bool applicable;
          std::string_view what, clause;
        };
        for (const Applicable &a : {Applicable{"PATTERN ", strings_, "a restricted character string", "51.9"},
                                    Applicable{"WITH COMPONENT ", lists_, "a SEQUENCE OF or a SET OF", "51.8.4"},
                                    Applicable{"WITH COMPONENTS ", fielded_, "a type with components", "51.8.5"},
                                    Applicable{"SETTINGS ", universal_ == 14, "a TIME type", "51.10"}})
          if (std::string_view(c->name).substr(0, a.word.size()) == a.word)
            applies(a.applicable, cat(m_, {a.word, "constrains ", a.what}), a.clause);
        if (writes_a_real(c->name, m_)) applies(false, "a REAL value constrains a REAL", "51.2.2");
        if (kind_ && kind_->k == TK::OpenType && std::string_view(c->name).substr(0, 1) == "{")
          fail("a value of an open type is written `Type : Value` (X.681 14.6)");
        return c;
      }
      case CK::Range:
        if (universal_ >= 31 && universal_ <= 34) {
          for (const Val *end : {c->lo, c->hi})
            if (end) held(end);
          S text(m_);
          put_con(text, c);
          std::string_view bare = text;
          if (!bare.empty() && bare.front() == '(') bare.remove_prefix(1);
          if (!bare.empty() && bare.back() == ')') bare.remove_suffix(1);
          n = pool_.make<Con>(CK::Unmod, m_);
          n->name = bare;
          return n;
        }
        if (!closed_every(c))
          applies(universal_ == 2 || universal_ == 9,
                  "a value range constrains an INTEGER, a REAL or a DATE, TIME-OF-DAY, DATE-TIME or DURATION", "51.4.2");
        return c;
      case CK::Union:
      case CK::Inter:
        n = pool_.make<Con>(c->k, m_);
        for (const Con *p : c->parts) n->parts.push_back(go(p));
        return n;
      case CK::Ext:
        n = pool_.make<Con>(CK::Ext, m_);
        n->additions = go(c->additions);
        n->root = go(c->root);
        return n;
      case CK::Except:
        n = pool_.make<Con>(CK::Except, m_);
        n->base = go(c->base);
        n->excluded = go(c->excluded);
        return n;
      default: return c;
    }
  }

  const Con *whole_;
  const Ty *built_, *kind_;
  std::string_view label_;
  Pool &pool_;
  Mem *m_;
  int universal_;
  bool described_, strings_, lists_, fielded_;
};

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

// --- information objects (X.681) -------------------------------------------------------------------------------------

struct XObject;
struct XSet;
// What an object has in a field, as read: a cell of its row, or the object or the object set it is linked to; none of
// them for a value set that no model reads.
struct XCell {
  Cell cell;
  XObject *object = nullptr;
  XSet *set = nullptr;
};

// `_Class`, an information object class (X.681 9), but for its name: what every name for the class shares (8.2).
struct ClassDef : Obj {
  explicit ClassDef(Pool &pool)
      : fields(pool), info{V<FieldInfo>(pool.mem()), V<S>(pool.mem())}, identity(pool.mem()), types(pool), building(pool) {}
  // The name its definition has.
  std::string_view defined() const {
    std::string_view name = identity;
    return name.substr(name.rfind('.') + 1);
  }
  OMap<const LNode *> fields;  // its fields by name, in the order written
  ClassInfo info;              // their kinds, and the class's WITH SYNTAX, as the parser of an object asks for them
  // The lowerer of the module that defines it, whose names its fields' types and defaults use (X.680 14.4): S1AP's
  // `&id ProtocolIE-ID` is written in S1AP-Containers, which imports ProtocolIE-ID.
  Lowerer *home = nullptr;
  S identity;  // which definition it is, `Module{oid}.NAME`; the name alone of one of X.681's own
  // The types of its fixed-type value and value set fields, by the names `fixed_type` gives them, and those being built.
  Registry types;
  NameSet building;
};
struct XClass : Obj {
  XClass(ClassDef *definition, std::string_view called, Mem *m) : def(definition), name(called, m) {}
  ClassDef *def;
  S name;
};

// `_Object`: an information object (X.681 11): what it has in each field of its class. A value, a value set, an object
// and an object set are read when the object is; a type when something needs it, for good once the module's own types are
// all built, and so is a value whose type is one.
struct XObject : Obj {
  // A field's setting as written, a DEFAULT's among them (9.6), and the lowerer that reads it; no lowerer where the field
  // was left out after all (`left_out`).
  struct Setting {
    const LNode *node = nullptr;
    Lowerer *owner = nullptr;
  };
  XObject(const XClass *of, std::string_view called_so, Pool &pool)
      : cls(of), name(called_so, pool.mem()), settings(pool), cells(pool), row(pool.mem()), called(pool), typed(pool),
        building(pool), key(pool.mem()) {}
  const XClass *cls;
  S name;
  OMap<Setting> settings;  // in the class's order
  OMap<XCell> cells;
  Row row;           // the types, values and value sets of `cells`: its row of an associated table (13.4 a)
  OMap<S> called;    // the name of each type of the row, for a reference to it
  Registry typed;    // those types by the name `forward` gives them while they are being built
  NameSet building;
  S key;             // its content, by which one object is told from another (X.680 50 over X.681 12.3)
  bool completed = false;
};

// `_Objects`: an information object set (X.681 12), or the objects a field gives (15).
struct XSet : Obj {
  XSet(const XClass *of, std::string_view called, Mem *m) : cls(of), name(called, m), objects(m) {}
  S content(Mem *m) const;  // `_Objects.key`
  const XClass *cls;
  S name;
  V<XObject *> objects;
  bool extensible = false;
  Table *table = nullptr;  // its associated table (13), once a table constraint names it
  bool completed = false;
};
S XSet::content(Mem *m) const {
  V<std::string_view> keys(m);
  for (const XObject *obj : objects) keys.push_back(obj->key);
  std::sort(keys.begin(), keys.end());
  S text(cls->def->identity, m);
  if (extensible) text.push_back('+');
  for (std::size_t k = 0; k < keys.size(); ++k) {
    if (k) text.push_back(',');
    text += keys[k];
  }
  return sha16(text, m);
}
// Either of the two, as a notation without braces denotes it.
struct Denoted {
  const XClass *cls() const { return object ? object->cls : set->cls; }
  const S &name() const { return object ? object->name : set->name; }
  bool extensible() const { return set && set->extensible; }
  XObject *object = nullptr;
  XSet *set = nullptr;
};
// `_objects_in`: the objects a cell holds: an object field's one, an object set field's, and none of any other.
template <class Held> V<XObject *> objects_in(const Held &held, Mem *m) {
  V<XObject *> out(m);
  if (held.object) out.push_back(held.object);
  else if (held.set) out.assign(held.set->objects.begin(), held.set->objects.end());
  return out;
}

// `_Column`: what a reference to a field of an object or an object set names (X.681 15.2): the cells that `objects`, of
// the class `cls`, have in `field`; whether the first part of the notation is an object, not an object set (15.4), and
// whether there may be other objects, an extensible set's.
struct XColumn {
  explicit XColumn(Mem *m) : objects(m), text(m) {}
  // X.681 15.5's Table 1: which of the five things it is, nullptr for what it does not permit.
  const char *means() const {
    std::string_view kind = field->s2;
    if (field->h4) return single && kind == "value" ? "a value" : nullptr;
    if (kind == "type") return single ? "a type" : nullptr;
    if (kind == "value") return single ? "a value" : "a value set";
    if (kind == "object") return single ? "an object" : "an object set";
    return kind == "value-set" ? "a value set" : "an object set";
  }
  const XClass *cls = nullptr;
  const LNode *field = nullptr;
  V<XObject *> objects;
  bool single = false, extensible = false;
  S text;
};

// `_Shared`: what the lowerers of modules lowered together have in common: those of the modules, and one of each imported
// module whose templates or objects they use. A table of one may hold types of another, so what waits for the types to be
// built waits here.
struct Shared : Obj {
  // What is to be done once the types are built: the objects of `held` completed, or the rows of `wide` made of them, with
  // the columns `chains` of the objects they are linked to.
  struct Later : Obj {
    explicit Later(Mem *m) : chains(m) {}
    Lowerer *lowerer = nullptr;
    XSet *held = nullptr;
    Table *wide = nullptr;
    V<S> chains;
  };
  struct Wide {
    const Table *of;
    const V<S> *chains;
    Table *table;
  };
  explicit Shared(Mem *m) : sets(m), wide(m), later(m), rows(m), defining(m) {}
  std::pmr::unordered_map<const Table *, XSet *> sets;  // the set each associated table is of
  V<Wide> wide;  // the tables with columns of linked objects (X.681 13.4 b), by the set's own and the columns
  // It stays here until it is done, so what a refused module leaves is there for the module it belongs to.
  V<Later *> later;
  std::size_t done = 0;
  V<std::pair<Row *, const OMap<S> *>> rows;  // the rows whose types were read since `cut_cycles` last saw them
  struct Defining {
    const Lowerer *owner;
    S key;
    bool instance;  // of a parameterized one
  };
  V<Defining> defining;  // the objects and object sets being defined, the innermost last
};

// `_leads_to`: what a type, a row or a table holds: every type in it, and an open type's table. A reference to a type by
// its name holds none.
struct Holder {
  const void *id() const {
    return ty ? static_cast<const void *>(ty) : row ? static_cast<const void *>(row) : static_cast<const void *>(table);
  }
  const Ty *ty = nullptr;
  const Row *row = nullptr;
  const Table *table = nullptr;
};
void leads_to(const Holder &at, V<Holder> &out) {
  if (at.row) {
    for (const Cell &cell : at.row->cells)
      if (cell.ty) out.push_back(Holder{cell.ty});
  } else if (at.table) {
    for (const Row *row : at.table->rows) out.push_back(Holder{nullptr, row});
  } else if (at.ty->k == TK::OpenType) {
    if (at.ty->table) out.push_back(Holder{nullptr, nullptr, at.ty->table});
  } else if (at.ty->k == TK::Primitive) {
    if (at.ty->contains) out.push_back(Holder{at.ty->contains});
  } else if (at.ty->k == TK::SequenceOf || at.ty->k == TK::SetOf) {
    out.push_back(Holder{at.ty->element});
  } else {
    for (const Comp *comp : at.ty->comps) out.push_back(Holder{comp->type});
  }
}
// `_cut_cycles`: a reference put in each row where a type of it leads back to the row, as a type that contains itself has
// one: a message's object holds the message, whose parameters are an open type over the object set that object is in. Which
// strongly connected component each thing is in is Tarjan's algorithm's (`_strong_components`).
void cut_cycles(Shared &shared, Pool &pool) {
  Mem *m = pool.mem();
  struct Frame {
    Frame(const void *id, Mem *mem) : at(id), others(mem) {}
    const void *at;
    V<Holder> others;
    std::size_t next = 0;
  };
  std::pmr::unordered_map<const void *, std::size_t> index(m), low(m);
  std::pmr::unordered_map<const void *, const void *> found(m);
  V<const void *> stack(m);
  for (const auto &[root, called] : shared.rows) {
    if (index.count(root)) continue;
    V<Frame> work(m);
    auto visit = [&](const Holder &one) {
      std::size_t n = index.size();
      index.emplace(one.id(), n);
      low.emplace(one.id(), n);
      stack.push_back(one.id());
      work.emplace_back(one.id(), m);
      leads_to(one, work.back().others);
    };
    visit(Holder{nullptr, root});
    while (!work.empty()) {
      const void *at = work.back().at;
      if (work.back().next < work.back().others.size()) {
        Holder other = work.back().others[work.back().next++];
        if (!index.count(other.id())) visit(other);
        else if (!found.count(other.id())) low[at] = std::min(low[at], index[other.id()]);  // on the stack
        continue;
      }
      work.pop_back();
      if (!work.empty()) low[work.back().at] = std::min(low[work.back().at], low[at]);
      if (low[at] != index[at]) continue;
      for (const void *member = nullptr; member != at;) {
        member = stack.back();
        stack.pop_back();
        found.emplace(member, at);
      }
    }
  }
  struct Cut {
    Row *row;
    std::size_t at;
    std::string_view called;
  };
  V<Cut> cuts(m);
  for (const auto &[row, called] : shared.rows)
    for (std::size_t k = 0; k < row->cells.size(); ++k) {
      if (!row->cells[k].ty || found[row->cells[k].ty] != found[row]) continue;
      const S *name = called->find(row->fields[k]);
      cuts.push_back(Cut{row, k, name && !name->empty() ? *name : row->fields[k]});
    }
  shared.rows.clear();
  for (const Cut &cut : cuts) {
    Ty *back = pool.make<Ty>(TK::Forward, m);
    back->cut = true;
    back->target = cut.called;
    back->name = cut.called;
    back->registry = pool.make<Registry>(pool);
    back->registry->set(cut.called, const_cast<Ty *>(cut.row->cells[cut.at].ty));
    for (int k = 0; k < 2; ++k) back->cycle.push_back(S(cut.called, m));
    cut.row->cells[cut.at].ty = back;
  }
}

// The names of a FieldName, `&link.&field` (X.681 9.14).
V<std::string_view> links_of(std::string_view chain, Mem *m) {
  V<std::string_view> out(m);
  for (;;) {
    std::size_t dot = chain.find('.');
    out.push_back(chain.substr(0, dot));
    if (dot == std::string_view::npos) return out;
    chain.remove_prefix(dot + 1);
  }
}

// What `_reads_as_choice_or_open` has passed through: (lowerer, kind, name).
struct SeenKey {
  const void *owner;
  int kind;  // 0 a name, 1 a template, 2 a type as it is written, which `owner` then is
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
constexpr std::size_t kMaxRows = 65536;  // `_MAX_ROWS`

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
  Lowerer(const LNode *module, Env *imports, Run &run, Shared *shared = nullptr)
      : run_(run), m_(run.mem), node(module), assignments(run.pool), classes(run.pool), objects(run.pool),
        object_sets(run.pool), parameterized(run.pool), imported(imports), types(run.pool), key(run.mem),
        shared_(shared ? shared : run.pool.make<Shared>(run.mem)), called_(module->s, run.mem), read_classes_(run.pool), class_names_(run.pool),
        read_objects_(run.pool), read_sets_(run.pool), instances_(run.pool), instances_in_progress_(run.pool),
        instance_bodies_(run.pool), children_(run.pool), in_progress_(run.pool), building_(run.mem),
        forwards_(run.mem), deferred_tags_(run.mem), decided_early_(run.mem), values_in_progress_(run.pool) {
    V<S> arcs(m_);
    identifier(module->c1, arcs, m_);
    for (std::size_t k = 0; k < arcs.size(); ++k) {
      called_ += k ? ' ' : '{';
      called_ += arcs[k];
    }
    if (!arcs.empty()) called_ += '}';
    enter(module);
  }
  // `_enter`: the module this lowerer reads, and its assignments by kind and name.
  void enter(const LNode *module) {
    node = module;
    for (OMap<const LNode *> *by_name : {&assignments, &classes, &objects, &object_sets, &parameterized}) by_name->clear();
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
  S key;  // which of the modules lowered together this is
  // The lowerer of the module this works for: itself, or for a module read for its templates the one that reads it.
  const Lowerer *lowered_for = this;

  // --- names in capitals (X.680 12.2, X.681 7.1) -------------------------------------------------------------------

  // `settle`: what the parser had to take by its spelling settled. A class's name has no lower-case letter (X.681 7.1) and
  // a type's may have none (X.680 12.2), so `x SEQ ::= {a 1}`, `Few SEQ ::= {x | y}`, `&v SEQ` and `TMSI ::= IMSI` are of a
  // class or of a type by what SEQ and IMSI turn out to be, further on in the module or in another. To be asked once the
  // modules it imports from are known, and before anything of it is read.
  void settle() {
    LNode *settled = nullptr;
    for (std::size_t k = 0; k < node->l2.size(); ++k) {
      const LNode *made = settled_as(node->l2[k], nullptr);
      if (made == node->l2[k]) continue;
      if (!settled) settled = copy_node(node, run_.pool);
      settled->l2[k] = const_cast<LNode *>(made);
    }
    if (settled) enter(settled);
  }
  // `_settled_as`: the assignment `made`, or the one of another kind its text is; `dummies` are what names in it denote
  // before anything else has them (X.683 8.4).
  const LNode *settled_as(const LNode *made, const V<S> *dummies) {
    if (made->k == A::ParameterizedAssignment) {
      const LNode *body = settled_as(made->c1, &made->ss);
      if (body == made->c1) return made;
      LNode *copy = copy_node(made, run_.pool);
      copy->c1 = const_cast<LNode *>(body);
      return copy;
    }
    auto of = [&](std::string_view name) {
      return dummies && std::find(dummies->begin(), dummies->end(), name) != dummies->end() ? Is::Unknown : is_class(name);
    };
    auto type_called = [&](std::string_view name) {  // `ast.type_called`
      LNode *type = lnode(A::TypeRef, run_.pool);
      std::size_t dot = name.rfind('.');
      type->h2 = dot != std::string_view::npos;
      if (type->h2) type->s2 = name.substr(0, dot);
      type->s = type->h2 ? name.substr(dot + 1) : name;
      return type;
    };
    if (made->k == A::TypeAssignment && made->c1->k == A::TypeRef) {
      S named = reference(made->c1);
      if (of(named) != Is::Class) return made;
      LNode *alias = lnode(A::ClassAssignment, run_.pool);
      alias->s = made->s;
      alias->s2 = named;
      alias->h2 = true;
      return alias;
    }
    if (made->k == A::ClassAssignment) {
      if (made->h2 && of(made->s2) == Is::Type) {
        LNode *type = lnode(A::TypeAssignment, run_.pool);
        type->s = made->s;
        type->c1 = type_called(made->s2);
        return type;
      }
      LNode *copy = nullptr;
      for (std::size_t k = 0; k < made->l1.size(); ++k) {
        const LNode *field = made->l1[k];
        if (!field->h3 || of(field->s3) != Is::Type) continue;
        // `_of_a_type`: the field, read as one of objects, of the type its governor turned out to be
        LNode *typed = copy_node(field, run_.pool);
        bool value = field->s2 == "object";
        typed->c1 = type_called(field->s3);
        typed->h3 = false;
        typed->s3.clear();
        typed->s2 = std::string_view(value ? "value" : "value-set");
        if (field->f4) typed->c2 = value ? as_value(field->c2) : as_values(field->c2);
        if (!copy) copy = copy_node(made, run_.pool);
        copy->l1[k] = typed;
      }
      return copy ? copy : made;
    }
    if ((made->k == A::ObjectAssignment || made->k == A::ObjectSetAssignment) && of(made->s2) == Is::Type) {
      bool value = made->k == A::ObjectAssignment;
      LNode *other = lnode(value ? A::ValueAssignment : A::TypeAssignment, run_.pool);
      other->s = made->s;
      other->c1 = type_called(made->s2);
      if (value) {
        other->c2 = as_value(made->c1);
      } else {
        LNode *held = lnode(A::Constrained, run_.pool);
        held->c1 = other->c1;
        held->l1.push_back(as_values(made->c1));
        other->c1 = held;
      }
      return other;
    }
    return made;
  }
  // `_as_value`: what an object's notation says where the class it was read for is a type: a value by its reference, or
  // from an object's field, or in braces, kept as text.
  LNode *as_value(LNode *object) {
    if (object->k == A::Name) {
      LNode *named = lnode(A::RefValue, run_.pool);
      named->s = object->s;
      return named;
    }
    if (object->k != A::ObjectFieldRef) return object;
    LNode *taken = copy_node(object, run_.pool);
    taken->k = A::FieldValue;
    return taken;
  }
  // `_as_values`: what an object set's notation says where its class is a type: a value set, kept as text.
  LNode *as_values(const LNode *spec) {
    LNode *text = lnode(A::BracedActual, run_.pool);
    text->s = Printer(m_).object_set(spec->written);
    return text;
  }
  // What a name denotes, as far as anything at hand says.
  enum class Is : std::uint8_t { Class, Type, Unknown };
  // The names a lookup has come through, each with the lowerer it was asked of.
  struct Via {
    const Lowerer *owner;
    std::string_view name;
    const Via *before;
    bool has(const Lowerer *l, std::string_view n) const {
      for (const Via *v = this; v; v = v->before)
        if (v->owner == l && v->name == n) return true;
      return false;
    }
  };
  // `_is_class`: whether `name` denotes a class here, or a type; Unknown where nothing at hand says, as of a name that is
  // only another one for itself. It is asked once of each name on the way.
  Is is_class(std::string_view asked) {
    constexpr A kClass = A::ClassAssignment, kType = A::TypeAssignment;
    V<std::pair<Lowerer *, S>> through(m_);
    Lowerer *at = this;
    S name(asked, m_);
    Is says = Is::Unknown;
    for (;;) {
      if (const Is *known_one = at->class_names_.find(name)) {
        says = *known_one;
        break;
      }
      at->class_names_.set(name, Is::Unknown);
      through.emplace_back(at, S(name, m_));
      const LNode *made = assigned(at->node, Kinds(kClass, kType), name);
      Lowerer *owner = at;
      if (!made) {
        try {
          Found found = at->elsewhere(name, Kinds(kClass, kType));
          if (found.first) std::tie(made, owner) = found;
        } catch (const SemErr &) {  // a name of two things, which its use refuses
        }
      }
      if (!made) {
        says = run_.predefined.has(name) ? Is::Class : Is::Unknown;
        break;
      }
      const bool a_class = made->k == kClass;
      if (!(a_class ? made->h2 : made->c1->k == A::TypeRef)) {
        says = a_class ? Is::Class : Is::Type;
        break;
      }
      S another = a_class ? S(made->s2, m_) : reference(made->c1);
      if (has_lower(std::string_view(another).substr(another.rfind('.') + 1))) {
        says = a_class ? Is::Class : Is::Type;
        break;
      }
      at = owner;
      name = another;
    }
    for (const auto &[owner, each] : through) owner->class_names_.set(each, says);
    return says;
  }

  // --- entry point -----------------------------------------------------------------------------------------------

  // `run`: the module lowered. What is wrong in it may be come upon in lowering a module it imports from, and is this
  // one's own refusal still.
  Lowered *run() {
    try {
      return lowered();
    } catch (const SemErr &e) {
      if (e.module.empty() || e.key != key) throw;
      throw SemErr{S(e.message, m_), S(m_), S(m_)};
    }
  }
  // `_lowered`.
  Lowered *lowered() {
    for (std::size_t k = 0; node->hss && k < node->ss.size(); ++k) {
      const S &name = node->ss[k];
      std::size_t made = 0;
      for (const LNode *item : node->l1) made += static_cast<std::size_t>(std::count(item->ss.begin(), item->ss.end(), name));
      for (const LNode *a : node->l2)
        if (a->s == name) {
          ++made;
          break;
        }
      if (made != 1)
        refuse(cat(m_, {"module ", node->s, ": EXPORTS lists ", repr_of(name, m_), ", which the module ",
                        made ? "assigns or imports more than once" : "neither assigns nor imports", " (X.680 13.13 a)"}));
    }
    for (std::size_t k = 0; k < assignments.size(); ++k) type_by_name(assignments.key(k));
    finish(node->s);
    for (const LNode *a : node->l2)
      if (a->k == A::ValueAssignment) assigned_value(a);  // one no type uses is held to its type too
    hold_objects();
    finish(node->s);
    if (node->c1) {
      V<S> arcs(m_);
      oid(node->c1->l1, cat(m_, {"module ", node->s}), arcs, false, true);
    }
    Lowered *out = run_.pool.make<Lowered>(m_);
    out->name = node->s;
    out->node = node;
    out->types = &types;
    Env *env = run_.pool.make<Env>(run_.pool);
    if (imported)
      for (std::size_t k = 0; k < imported->size(); ++k) env->set(imported->key(k), imported->val(k));
    out->imports = env;
    out->ref = run_.pool.make<ModRef>();
    out->ref->lowered = out;
    return out;
  }

  // `_finish`: what waited for the module to be complete: the associated tables its types hold, whose own types may be any
  // of the module's (`use`), and then, over this lowerer and the lowerers of imported modules whose templates it
  // instantiated, each check over all of them before the next.
  void finish(std::string_view module) {
    complete_tables();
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
      for (const S &message : l->unapplied_) refuse(S(message, m_));
    for (Lowerer *l : lowerers)
      for (auto &d : l->decided_early_)
        if (refusing([&] { return needs_explicit_tag_built(d.first); }) != d.second)
          refuse(cat(m_, {"module ", module, ": a tag over ", d.first->name, " was decided ",
                          d.second ? "EXPLICIT" : "IMPLICIT", " before ", d.first->name,
                          " was built, and the type built disagrees (X.680 31.2.7); tag the reference EXPLICITly"}));
    for (Lowerer *l : lowerers)
      for (Ty *kind : l->deferred_tags_) {
        try {
          check_tags(kind, m_);
        } catch (const Crash &c) {
          if (!is_asn1_error(c)) throw;
          refuse(cat(m_, {"module ", module, ": ", c.message}));
        }
        kind->tags_checked = true;
      }
    for (Lowerer *l : lowerers) {
      for (Ty *f : l->forwards_) f->lowerer = nullptr, f->definition = nullptr;  // the schema keeps no lowerer alive
      l->forwards_.clear();
      l->decided_early_.clear();
      l->deferred_tags_.clear();
    }
  }
  // `_complete_tables`: what waited for the types to be built done, and what that makes wait, in order. What is refused
  // stays, and is refused of every module that comes to it: its table has not all its types.
  void complete_tables() {
    while (shared_->done < shared_->later.size()) {
      const Shared::Later &next = *shared_->later[shared_->done];
      Lowerer *l = next.lowerer;
      asking(l, [&] {
        if (next.wide) {
          l->fill(next.wide, next.held, next.chains);
        } else {
          for (XObject *obj : next.held->objects) l->complete(obj);
          next.held->completed = true;
        }
      });
      ++shared_->done;
    }
    cut_cycles(*shared_, run_.pool);
  }
  // `_asking`: what `read` makes while `owner` reads what its module says: what it refuses is that module's refusal,
  // whichever module's lowering came to it, and stays the first one's it is laid to.
  template <class F>
  auto asking(const Lowerer *owner, F read) -> decltype(read()) {
    try {
      return read();
    } catch (const NotAtHand &) {
      throw;
    } catch (const SemErr &e) {
      if (!e.module.empty() || owner->lowered_for == lowered_for) throw;
      sibling_refused(owner->lowered_for, e.message);
    } catch (const SynErr &e) {
      if (owner->lowered_for == lowered_for) throw;
      sibling_refused(owner->lowered_for, e.message);
    }
  }
  // `SiblingRefused`.
  [[noreturn]] void sibling_refused(const Lowerer *sibling, const S &cause) {
    throw SemErr{S(cause, m_), S(sibling->node->s, m_), S(sibling->key, m_)};
  }
  // `_held_tags`: a SEQUENCE or SET once the tags of its components are known to be distinct.
  const Ty *held_tags(Ty *built) {
    try {
      check_tags(built, m_);
    } catch (const Crash &c) {
      if (c.type == "IncompleteReference") deferred_tags_.push_back(built);  // decided once the module is complete
      else if (is_asn1_error(c)) refuse(S(c.message, m_));
      else throw;
    }
    return built;
  }

  // `_oid`: the arcs an object identifier value lists (X.680 32.3), or a RELATIVE-OID one (33.3). Each is a number,
  // `name(number)`, a name X.660 gives an arc from where the value has come to -- which wins over a value of that name
  // (32.8), and which a RELATIVE-OID value has no use for -- or a DefinedValue: an INTEGER's one arc, or all of an
  // OBJECT IDENTIFIER value's at the start (32.5) and of a RELATIVE-OID value's from the second arc on (32.6). A
  // module's own object identifier (`definitive`) names no defined value (13.8).
  void oid(const V<LNode *> &written, std::string_view label, V<S> &arcs, bool relative = false,
           bool definitive = false) {
    bool first = true;
    for (const LNode *arc : written) {
      bool at_start = std::exchange(first, false);
      bool dummy = !arc->h1 && arc->c2 && arc->c2->k == A::PreLowered;  // a template's (X.683 9.7)
      if ((arc->hn || arc->c2) && !dummy) {
        arcs.push_back(number(arc->c2, arc->n, label, "32.4"));
        continue;
      }
      S known_arc = relative ? S(m_) : arc_named(arcs, arc->s, m_);
      if (!known_arc.empty()) {
        arcs.push_back(std::move(known_arc));
        continue;
      }
      const Val *defined;
      if (dummy) {
        defined = arc->c2->val;
      } else {
        Found found = definitive ? Found{nullptr, nullptr} : value_named(arc->s);
        if (!found.first) {
          S msg = cat(m_, {label, ": object identifier arc ", repr_of(arc->s, m_)});
          if (arc->s.find('.') != S::npos) msg += " names no value";
          else msg += cat(m_, {" has no number and is not a well-known arc name; write it as ", arc->s, "(n)"});
          refuse(std::move(msg));
        }
        defined = value_of(found, arc->s);
      }
      if (defined->k == VK::Int) {
        const LNode *by = arc->c2;
        if (!dummy) {
          LNode *r = lnode(A::RefValue, run_.pool);
          r->s = arc->s;
          by = r;
        }
        arcs.push_back(number(by, S(m_), label, "32.4"));
      } else if ((defined->k == VK::RelOid && (relative || arcs.size() > 1)) ||
                 (defined->k == VK::Oid && !relative && at_start)) {
        for (const S &a : defined->arcs) arcs.push_back(S(a, m_));
      } else {
        refuse(cat(m_, {label, ": object identifier component ", dummy ? S("a dummy", m_) : repr_of(arc->s, m_), " is ",
                        called(defined->k), ", which has no place there (X.680 ", relative ? "33.5" : "32.5, 32.6", ")"}));
      }
    }
    if (relative) {
      if (arcs.empty()) refuse(cat(m_, {label, ": a relative object identifier has an arc (X.680 33.3)"}));
      return;
    }
    S problem = oid_violation(arcs, m_);
    if (!problem.empty()) refuse(cat(m_, {label, ": ", problem}));
  }
  // `_number`: a number as the notation writes it, or the INTEGER value named in its place: the module's value of that
  // name, never the name the type itself gives a number (X.680 19.4, 22.5).
  S number(const LNode *by_value, std::string_view digits, std::string_view label, std::string_view clause,
           bool is_signed = false) {
    if (!by_value && (is_signed || !big_neg(digits))) return S(digits, m_);
    std::string_view name = by_value && by_value->k == A::RefValue ? std::string_view(by_value->s) : "a dummy";
    const Val *value = by_value ? by_value->val : nullptr;
    if (by_value && by_value->k == A::RefValue) {
      Found found = value_named(by_value->s);
      if (!found.first)
        refuse(cat(m_, {label, ": ", repr_of(by_value->s, m_), " stands for a number and names no value (X.680 ", clause,
                        ")"}));
      value = value_of(found, by_value->s, run_.integer);
    }
    if (!value || value->k != VK::Int || (!is_signed && big_neg(value->s)))
      refuse(cat(m_, {label, ": ", name, " is no ", is_signed ? "" : "non-negative ", "INTEGER value (X.680 ", clause,
                      ")"}));
    return S(value->s, m_);
  }
  // `_peel`: `peel_tag`, its number read where a value gives it (X.680 31.2.3).
  Peeled peel(const LNode *x, std::string_view label) {
    Peeled p = peel_tag(x, run_.pool);
    if (p.tagged && p.by_value) p.number = number(p.by_value, p.number, label, "31.2.3");
    return p;
  }

  // --- types -----------------------------------------------------------------------------------------------------

  const Ty *type_by_name(std::string_view name) {
    if (Ty **t = types.find(name)) return *t;
    if (in_progress_.has(name)) return forward(name, &types, name);  // a recursive definition
    if (!assignments.has(name)) {
      if (const Ty *found = imported_type(name)) return found;
      S msg = cat(m_, {"module ", node->s, ": type ", repr_of(name, m_)});
      if (std::optional<std::string_view> from = source(name)) {
        msg += cat(m_, {" is imported from ", *from, ", which "});
        msg += mod_ref(*from) ? "does not offer it" : "is not available";
      } else {
        msg += " is referenced but never assigned, and no IMPORTS provides it";
      }
      unknown(name, std::move(msg));
    }
    S key(name, m_);  // the views below outlive nothing they point into
    const Ty *built = entered(key, key, in_progress_, [&] { return type(*assignments.find(key), key); });
    types.set(key, const_cast<Ty *>(built));
    return built;
  }
  // `_entering`: what `build` gives, the type `key` stands for, called `name`: a type of its own, so its recursion is a
  // reference to it (`forward`), and no COMPONENTS OF expansion is open inside it.
  template <class Build>
  const Ty *entered(std::string_view key, std::string_view name, NameSet &building, Build &&build) {
    struct Entered {
      Entered(Lowerer &lowerer, NameSet &names, std::string_view k, std::string_view n)
          : l(lowerer), within(names), at(k, l.m_), including(std::move(l.including_), l.m_) {
        l.including_.clear();
        within.add(at);
        l.building_.push_back(Building{S(k, l.m_), S(n, l.m_)});
      }
      ~Entered() {
        within.discard(at);
        l.building_.pop_back();
        l.including_ = std::move(including);
      }
      Lowerer &l;
      NameSet &within;
      S at;
      V<IncKey> including;
    } inside(*this, building, key, name);
    return build();
  }
  // `_unknown`: the refusal of a reference that nothing answers: of its own kind (`NotAtHand`) where a module IMPORTS takes
  // it from is not there to ask.
  [[noreturn]] void unknown(std::string_view name, S message) {
    std::size_t dot = name.rfind('.');
    V<std::string_view> asked(m_);
    if (dot != std::string_view::npos) asked.push_back(name.substr(0, dot));
    else asked = sources(node, name);
    for (std::string_view module : asked)
      if (!mod_ref(module)) throw NotAtHand{{std::move(message), S(m_), S(m_)}};
    refuse(std::move(message));
  }

  // --- names of other modules (X.680 13) -------------------------------------------------------------------------

  // `_reference`: a type's, template's or object's reference as written, `Name` or `Module.Name`.
  S reference(const LNode *x) { return x->h2 ? cat(m_, {x->s2, ".", x->s}) : S(x->s, m_); }
  ModRef *mod_ref(std::string_view module_name) {
    ModRef *const *mr = imported ? imported->find(module_name) : nullptr;
    return mr ? *mr : nullptr;
  }
  // `_sources`: the modules a module's IMPORTS lists `name` from, each once.
  V<std::string_view> sources(const LNode *module, std::string_view name) {
    V<std::string_view> out(m_);
    for (const LNode *item : module->l1)
      if (std::find(item->ss.begin(), item->ss.end(), name) != item->ss.end() &&
          std::find(out.begin(), out.end(), std::string_view(item->s)) == out.end())
        out.push_back(item->s);
    return out;
  }
  // `_source`: the module IMPORTS lists `name` from. A name two modules' lists share means neither by itself.
  std::optional<std::string_view> source(std::string_view name) {
    V<std::string_view> all = sources(node, name);
    if (all.size() > 1) {
      S msg = cat(m_, {"module ", node->s, ": ", repr_of(name, m_), " is imported from "});
      for (std::size_t k = 0; k < all.size(); ++k) msg += cat(m_, {k ? " and from " : "", all[k]});
      msg += cat(m_, {"; write it with its module, as ", all[0], ".", name, " (X.680 13)"});
      refuse(std::move(msg));
    }
    if (all.empty()) return std::nullopt;
    return all[0];
  }
  // `_named_modules`: the modules IMPORTS takes something from, in its order: where a name it does not list may still
  // come from. A module it does not mention is out of reach, whatever file it is in.
  V<std::pair<std::string_view, ModRef *>> named_modules() {
    V<std::pair<std::string_view, ModRef *>> out(m_);
    for (const LNode *item : node->l1) {
      ModRef *mr = mod_ref(item->s);
      bool seen = false;
      for (const auto &had : out) seen = seen || had.first == item->s;
      if (mr && !seen) out.emplace_back(item->s, mr);
    }
    return out;
  }
  // `_only`: refuses `name`, which IMPORTS does not list, when more than one imported module assigns it.
  void only(std::string_view name, const V<std::string_view> &found) {
    if (found.size() < 2) return;
    S msg = cat(m_, {"module ", node->s, ": ", repr_of(name, m_), " is not imported, and "});
    for (std::size_t k = 0; k < found.size(); ++k) msg += cat(m_, {k ? " and " : "", found[k]});
    msg += " each assign one; name its module in IMPORTS";
    refuse(std::move(msg));
  }
  // `_imported_type`: the type `name`, which this module does not assign, denotes, or nullptr.
  const Ty *imported_type(std::string_view name) {
    V<const ModRef *> via(m_);
    if (std::optional<std::string_view> from = source(name)) return exported_type(mod_ref(*from), name, via);
    V<std::string_view> found(m_);
    ModRef *made = nullptr;
    for (const auto &[module_name, mr] : named_modules())
      if (types_has(mr, name) && exports(mod_node(mr), name)) {
        found.push_back(module_name);
        made = mr;
      }
    only(name, found);
    return made ? types_get(made, name) : nullptr;
  }
  // `_named_type`: the type a reference denotes, nullptr when its module offers none of that name.
  const Ty *named_type(const LNode *x) {
    if (!x->h2 || x->s2 == node->s) return type_by_name(x->s);
    V<const ModRef *> via(m_);
    return exported_type(mod_ref(x->s2), x->s, via);
  }
  using Found = std::pair<const LNode *, Lowerer *>;
  // `_imported_assignment`: the assignment of `kind` that `name`, which this module does not assign, denotes, with the
  // lowerer of the module that makes it; no assignment when no module does.
  Found imported_assignment(std::string_view name, Kinds kind) {
    if (std::optional<std::string_view> from = source(name)) return offered(*from, name, kind, nullptr);
    V<std::string_view> found(m_);
    const LNode *made = nullptr;
    ModRef *maker = nullptr;
    for (const auto &[module_name, mr] : named_modules()) {
      const LNode *inner = mod_node(mr);
      const LNode *a = inner ? assigned(inner, kind, name) : nullptr;
      if (!a || !exports(inner, name)) continue;
      found.push_back(module_name);
      made = a;
      maker = mr;
    }
    only(name, found);
    return made ? Found{made, child(found[0], maker)} : Found{nullptr, nullptr};
  }
  // `_offered`: the assignment of `kind` a module offers under `name`: one it makes, or one it imports from one module,
  // and so passes on.
  Found offered(std::string_view module_name, std::string_view name, Kinds kind, const V<const LNode *> *via) {
    ModRef *mr = mod_ref(module_name);
    const LNode *inner = mr ? mod_node(mr) : nullptr;
    if (!inner || (via && std::find(via->begin(), via->end(), inner) != via->end()) || !exports(inner, name))
      return {nullptr, nullptr};
    if (const LNode *a = assigned(inner, kind, name)) return {a, child(module_name, mr)};
    V<std::string_view> from = sources(inner, name);
    if (from.size() != 1) return {nullptr, nullptr};
    V<const LNode *> next(m_);
    if (via) next.assign(via->begin(), via->end());
    next.push_back(inner);
    return child(module_name, mr)->offered(from[0], name, kind, &next);
  }
  // `_elsewhere`: `imported_assignment` for a reference as written: `Module.name` is what that module offers, or this
  // module's own when it names this one.
  Found elsewhere(std::string_view name, Kinds kind) {
    std::size_t dot = name.rfind('.');
    if (dot == std::string_view::npos) return imported_assignment(name, kind);
    std::string_view module_name = name.substr(0, dot), plain = name.substr(dot + 1);
    if (module_name != node->s) return offered(module_name, plain, kind, nullptr);
    if (const LNode *a = assigned(node, kind, plain)) return {a, this};
    return imported_assignment(plain, kind);
  }

  // `_forward`: a reference to the type or instance `key`, still being built, whose definition is `definition` where no
  // name of the module says it: it closes the containment cycle from `key` through everything entered since.
  Ty *forward(std::string_view key, Registry *registry, std::string_view name, const LNode *definition = nullptr) {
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
    f->definition = definition;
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
    if (x && x->k == A::DummyType) return type(x->c1, label);
    if (x && x->k == A::TypeRef) {
      if (const Ty *found = named_type(x)) return found;
      refuse(cat(m_, {label, ": external reference ", x->s2, ".", x->s,
                      " is not available; pass the module in `imports`"}));
    }
    if (x && x->k == A::ParameterizedRef) return instantiate(x, label);
    if (x && x->k == A::Constrained) {
      const Ty *built = type(x->c1, label);
      return apply_constraints(built, x->l1, label);
    }
    if (x && x->k == A::OpenTypeNode) return open_type(x, label);
    if (x && x->k == A::ObjectFieldRef) return type_from(x, label);
    if (x && x->k == A::InstanceOf) return instance_of(x, label);
    if (x && x->k == A::Builtin) return builtin(x, label);
    if (x && x->k == A::Tagged) {
      Peeled p = peel(x, label);
      const Ty *built = type(p.inner, label);
      return with_tag(built, p.cls, p.number, explicit_(p.mode, built, p.inner));
    }
    if (x && (x->k == A::SequenceOfType || x->k == A::SetOfType)) {
      const Ty *element = type(x->c1, cat(m_, {label, " element"}));
      Ty *t = run_.pool.make<Ty>(x->k == A::SequenceOfType ? TK::SequenceOf : TK::SetOf, m_);
      t->element = element;
      t->name = std::string_view(x->k == A::SequenceOfType ? "SEQUENCE OF " : "SET OF ");
      put_render_name(t->name, x->c1);
      if (x->h1) t->identifier = x->s;  // what it calls its items (X.680 26.9, 26.10)
      t->reference = reference_name(x->c1);
      return t;
    }
    if (x && (x->k == A::SequenceType || x->k == A::SetType)) {
      Ty *t = run_.pool.make<Ty>(x->k == A::SequenceType ? TK::Sequence : TK::Set, m_);
      t->extensible = components(x->l1, label, x->k, t->comps, &t->trailing);
      t->name = label;
      return held_tags(t);
    }
    if (x && x->k == A::SelectionType) return selection(x, label);
    if (x && x->k == A::ChoiceType) {
      Ty *t = run_.pool.make<Ty>(TK::Choice, m_);
      t->extensible = components(x->l1, label, A::ChoiceType, t->comps);
      t->name = label;
      refusing([&] {
        choice_post_init(t, m_);
        return 0;
      });
      if (!t->tags_checked) deferred_tags_.push_back(t);  // a recursive alternative: decided once complete
      return t;
    }
    refuse(cat(m_, {label, ": unsupported type node ", py_type_name(x)}));
  }

  // `pdv_name`: which of EXTERNAL, EMBEDDED PDV and CHARACTER STRING the type is, under whatever tags; "" for none.
  // `comps` holds pointers, so equal lists are that type's own components, not a SEQUENCE's that reads like it.
  std::string_view pdv_name(const Ty *t) const {
    if (t && t->k == TK::Sequence)
      for (const Ty *pdv : {run_.external, run_.embedded_pdv, run_.character_string})
        if (t->comps == pdv->comps) return pdv->name;
    return {};
  }

  // `_apply_constraints`: a constraint attached to the type it constrains, checked for satisfiability first.
  const Ty *apply_constraints(const Ty *built, const V<LNode *> &given, std::string_view label) {
    built = followed(built);
    // Each constraint in its place in the series, nullptr for one that restricts no value set the model reads: it
    // still ends the extensibility of the ones before it (X.691 10.3.20).
    V<const Con *> applied(m_), listed(m_);
    const LNode *contents = nullptr;
    const Ty *kind = known(built, m_);
    V<const LNode *> written(m_);
    for (const LNode *c : given) written.push_back(set_written(c, label));
    // A component list on any type but REAL says nothing about an encoding, and REAL's are read.
    bool read = false, real = kind && kind->k == TK::Primitive && kind->universal == 9;
    for (const LNode *c : written) {
      if (!contents && c && c->k == A::ContentsConstraint) contents = c;
      read = read || !(c && c->k == A::UserConstraint);
      const Con *con = c && c->k == A::Constraint ? c->con : nullptr;
      (!real && con && component_lists_only(con) ? listed : applied).push_back(con);
    }
    std::string_view identified = pdv_name(built);
    if (read && !identified.empty() && identified != "EXTERNAL")
      refuse(cat(m_, {label, ": a constraint on ", identified,
                      " can fix its identification, and PER then encodes the data value alone (X.691 10.3.15, 28.1, "
                      "31.1); this compiler does not read one"}));
    if (built->k != TK::Forward)
      for (const Con *c : listed) HeldConstraint(c, built, label, run_.pool)();
    if (contents) {
      if (built->k != TK::Primitive || (built->universal != 4 && built->universal != 3) || built->named_bits())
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
    if (applied.empty()) return built;
    if (built->k == TK::Forward) {
      // Refused once the module is complete (`finish`): a type that names only itself is that before it is a type
      // this constraint cannot be read on.
      auto unread = std::find_if(applied.begin(), applied.end(), [](const Con *c) { return c != nullptr; });
      if (unread != applied.end()) {
        S msg = cat(m_, {label, ": constraint "});
        put_con(msg, *unread);
        msg += cat(m_, {" is applied to ", built->name, ", a type that contains itself and is still being built here; "
                                                        "write it where ",
                        built->name, " is defined"});
        unapplied_.push_back(std::move(msg));
        return built;
      }
    }
    const Con *whole = combined(built, applied, label);
    if (built->k != TK::Primitive && built->k != TK::SequenceOf && built->k != TK::SetOf) return built;
    Ty *copy = copy_ty(built, run_.pool);
    copy->constraint = whole;
    return copy;
  }

  // `_combined`: the one constraint that `applied`, each after the other, and the one `built` has make.
  const Con *combined(const Ty *built, const V<const Con *> &applied, std::string_view label) {
    const Con *whole = serial({}, read_constraints(built, applied, label), {}, run_.pool);
    // SERIAL APPLICATION (X.680 50.11): the intersection, the parent's extension marker dropped
    if (built->constraint) whole = serial({built->constraint, whole}, V<const Con *>(m_), {}, run_.pool);
    int characters = built->k == TK::Primitive && is_restricted_string(built->universal) ? built->universal : -1;
    refusing([&] {
      require_satisfiable(whole, label, characters, run_.pool);
      return 0;
    });
    return whole;
  }

  // `_read_constraints`: each of the constraints `applied` to `built` one after another, nullptr for one that holds no
  // values, with its names and contained subtypes replaced by what they stand for and every value it writes one that the
  // type has.
  V<const Con *> read_constraints(const Ty *built, const V<const Con *> &applied, std::string_view label) {
    int universal = built->k == TK::Primitive ? built->universal : -1;
    int ended = universal == 9 || is_restricted_string(universal) ? universal : -1;
    V<const Con *> resolved(m_);
    for (const Con *c : applied) {
      if (c) {
        const Con *before = serial({built->constraint}, resolved, {nullptr}, run_.pool);
        if (universal == 9) {
          Ty *governor = copy_ty(built, run_.pool);
          governor->constraint = before;
          c = real_constraint(c, governor, label);
        }
        // The parent type holds what the constraint itself writes. A contained subtype may be wider than its parent,
        // and then contributes the values the two share (X.680 51.3).
        const Con *whole = resolve_constraint(c, built, label, false);
        whole = HeldConstraint(whole, built, label, run_.pool)();
        whole = resolve_constraint(whole, built, label, true, before);
        c = refusing([&] { return ClosedEnds(before, ended, label, run_.pool)(whole); });
      }
      resolved.push_back(c);
    }
    if (universal == 2) {
      V<const Con *> earlier(m_);
      for (std::size_t k = 0; k < applied.size(); earlier.push_back(resolved[k++])) {
        const Con *parent = serial({built->constraint}, earlier, {nullptr}, run_.pool);
        if (!parent || !applied[k]) continue;
        // Only the values the constraint itself writes: a contained subtype may be wider than its parent, and then
        // contributes the values the two share.
        const Con *written = resolve_constraint(applied[k], built, label, false);
        if (const S *n = outside_root(parent, written, run_.pool)) {
          S msg = cat(m_, {label, ": constraint "});
          put_con(msg, written);
          msg += cat(m_, {" names ", *n, ", which the type it is applied to does not have in its extension root (X.680 "
                                         "50.11; X.691 B.3)"});
          refuse(std::move(msg));
        }
      }
    }
    return resolved;
  }

  // `_real_constraint`: a constraint of the REAL `governor` with the elements read that the parser kept as text, not
  // knowing the type: its component lists, and the values and ranges only a REAL has. A number is a REAL value here, base
  // 2 where `governor`, held to the constraint so far, has no other (X.680 21.8).
  const Con *real_constraint(const Con *c, const Ty *governor, std::string_view label) {
    auto go = [&](const Con *part) { return part ? real_constraint(part, governor, label) : nullptr; };
    auto number = [&](const Val *v) -> const Val * {
      if (!v || v->k != VK::Int) return v;  // MIN or MAX, a name, a dummy's value or one of another type
      LNode *n = lnode(A::IntValue, run_.pool);
      n->n = v->s;
      return value(n, governor, label);
    };
    Con *n = nullptr;
    switch (c->k) {
      case CK::Unmod: {
        auto begins = [&](std::string_view word) { return std::string_view(c->name).substr(0, word.size()) == word; };
        if (begins("WITH COMPONENTS ")) return real_components(c, label);
        if (begins("WITH ") || begins("PATTERN ") || begins("SETTINGS ")) return c;  // refused by `HeldConstraint`
        const Node *read = reparse_notation(c->name, label, "REAL value or range", &Parser::parse_real_element);
        auto end = [&](const Node *x) -> const Val * {
          if (!x) return nullptr;
          const LNode *v = from_node(x, run_.pool);
          return value(c->scope ? substitute(v, dummies(c->scope)) : v, governor, label);
        };
        n = run_.pool.make<Con>(read->t == T::CRange ? CK::Range : CK::Single, m_);
        (n->k == CK::Range ? n->lo : n->value) = end(read->p);
        n->hi = end(read->q);
        n->lo_open = read->f;
        n->hi_open = read->g;
        return n;
      }
      case CK::Single:
        n = run_.pool.make<Con>(CK::Single, m_);
        n->value = number(c->value);
        return n;
      case CK::Range:
        n = run_.pool.make<Con>(CK::Range, m_);
        n->lo = number(c->lo);
        n->hi = number(c->hi);
        n->lo_open = c->lo_open;
        n->hi_open = c->hi_open;
        return n;
      case CK::Union:
      case CK::Inter:
        n = run_.pool.make<Con>(c->k, m_);
        for (const Con *p : c->parts) n->parts.push_back(go(p));
        return n;
      case CK::Ext:
        n = run_.pool.make<Con>(CK::Ext, m_);
        n->root = go(c->root);
        n->additions = go(c->additions);
        return n;
      case CK::Except:
        n = run_.pool.make<Con>(CK::Except, m_);
        n->base = go(c->base);
        n->excluded = go(c->excluded);
        return n;
      default: return c;
    }
  }

  // `_real_components`: X.680 51.8's inner type constraint on REAL's associated type (21.5), kept as the text of
  // `listed`: its components in order, each at most once, none of them OPTIONAL, and each constraint one of an INTEGER.
  const Con *real_components(const Con *listed, std::string_view label) {
    const Node *all = reparse_notation(listed->name, label, "component list", &Parser::parse_real_components);
    Con *out = run_.pool.make<Con>(CK::Real, m_);
    out->partial = all->f;
    int left = 0;  // the first component that is still to come
    for (const Node *one : all->xs) {
      int at = 0;
      while (at < 3 && kRealParts[at] != one->a) ++at;
      if (at == 3 || at < left)
        refuse(cat(m_, {label, ": ", repr_of(one->a, m_),
                        " in a REAL's WITH COMPONENTS: it has the components mantissa, base and exponent, ",
                        at == 3 ? "and no other (21.5)" : "once each, in that order (X.680 51.8.6)"}));
      left = at + 1;
      if (!one->b.empty())
        refuse(cat(m_, {label, ": ", one->b, " constrains a component marked OPTIONAL (X.680 51.8.10.1), and a REAL's ",
                        one->a, " is not"}));
      const LNode *written = one->p ? from_node(one->p, run_.pool) : nullptr;
      if (written && written->k == A::ContentsConstraint)
        refuse(cat(m_, {label, ": a contents constraint applies only to OCTET STRING and to BIT STRING without a "
                               "NamedBitList (X.682 11.3), not to a REAL's ",
                        one->a}));
      out->names[at] = true;
      if (written && written->k != A::UserConstraint) {
        S where = cat(m_, {label, ".", one->a});
        if (listed->scope) written = substitute_constraint(written, dummies(listed->scope));
        const Ty *kind = at == 1 ? run_.real_base : run_.integer;
        V<const Con *> applied(m_);
        applied.push_back(written->k == A::Constraint ? written->con : nullptr);
        const Con *read = read_constraints(kind, applied, where)[0];
        refusing([&] {
          require_satisfiable(serial({kind->constraint, read}, V<const Con *>(m_), {}, run_.pool), where, -1, run_.pool);
          return 0;
        });
        out->of[at] = read;
      }
    }
    return out;
  }

  // `constraints.resolve_references`: a copy with each named element replaced, and `unread` for one kept as text; the
  // same object where nothing is.
  template <class FV, class FS, class FU>
  const Con *resolve_refs(const Con *c, FV &value_of, FS &subtype_of, FU &unread, const char *context) {
    if (!c) return nullptr;
    switch (c->k) {
      case CK::TypeRef: return subtype_of(c, context);
      case CK::Single: {
        if (c->value->k != VK::Ref) return c;
        const Val *v = value_of(c->value, context);
        if (v == c->value) return c;
        Con *n = run_.pool.make<Con>(CK::Single, m_);
        n->value = v;
        return n;
      }
      case CK::Range: {
        const Val *lo = c->lo, *hi = c->hi;
        if (lo && lo->k == VK::Ref) lo = value_of(lo, context);
        if (hi && hi->k == VK::Ref) hi = value_of(hi, context);
        if (lo == c->lo && hi == c->hi) return c;
        Con *n = run_.pool.make<Con>(CK::Range, m_);
        n->lo = lo;
        n->hi = hi;
        n->lo_open = c->lo_open;
        n->hi_open = c->hi_open;
        return n;
      }
      case CK::Size:
      case CK::From: {
        const Con *inner = resolve_refs(c->inner, value_of, subtype_of, unread, c->k == CK::Size ? "size" : "alphabet");
        if (inner == c->inner) return c;
        Con *n = run_.pool.make<Con>(c->k, m_);
        n->inner = inner;
        return n;
      }
      case CK::Union:
      case CK::Inter: {
        Con *n = run_.pool.make<Con>(c->k, m_);
        bool same = true;
        for (const Con *p : c->parts) {
          n->parts.push_back(resolve_refs(p, value_of, subtype_of, unread, context));
          same = same && n->parts.back() == p;
        }
        return same ? c : n;
      }
      case CK::Ext: {
        const Con *root = resolve_refs(c->root, value_of, subtype_of, unread, context);
        const Con *additions = resolve_refs(c->additions, value_of, subtype_of, unread, context);
        if (root == c->root && additions == c->additions) return c;
        Con *n = run_.pool.make<Con>(CK::Ext, m_);
        n->root = root;
        n->additions = additions;
        return n;
      }
      case CK::Except: {
        const Con *base = resolve_refs(c->base, value_of, subtype_of, unread, context);
        const Con *excluded = resolve_refs(c->excluded, value_of, subtype_of, unread, context);
        if (base == c->base && excluded == c->excluded) return c;
        Con *n = run_.pool.make<Con>(CK::Except, m_);
        n->base = base;
        n->excluded = excluded;
        return n;
      }
      case CK::Unmod: return unread(c);
      case CK::Real: return c;  // read already
    }
    return c;
  }

  // `_resolve_constraint`: every name a subtype constraint mentions resolved (X.680 51); not `contained`, a contained
  // subtype stays the name it is, for a reader of what the constraint itself writes; `contained`, one that has no value
  // of the type `parent` leaves is refused (C.6.2).
  const Con *resolve_constraint(const Con *c, const Ty *built, std::string_view label, bool contained = true,
                                const Con *parent = nullptr) {
    if (!c) return c;
    V<const S *> named(m_);
    references(c, named);
    if (named.empty()) return c;
    auto value_of = [&](const Val *ref, const char *context) -> const Val * {
      return constraint_value(ref, context, built, label);
    };
    auto unread = [](const Con *text) { return text; };
    auto subtype_of = [&](const Con *ref, std::string_view context) -> const Con * {
      if (!contained) return ref;
      const Con *shared = contained_subtype(ref, context, built, label), *there = shared, *governing = parent;
      if (context == "alphabet") {
        Con *from = run_.pool.make<Con>(CK::From, m_);
        from->inner = shared;
        there = from;
      } else if (context == "size") {
        Con *lengths = run_.pool.make<Con>(CK::Range, m_);
        Val *none = mkval(VK::Int);
        none->s = std::string_view("0");
        lengths->lo = none;
        governing = lengths;
      }
      int characters = built->k == TK::Primitive && is_restricted_string(built->universal) ? built->universal : -1;
      if (unsatisfiable(serial({governing, there}, V<const Con *>(m_), {}, run_.pool), run_.pool, characters))
        refuse(cat(m_, {label, ": contained subtype ", ref->name, " shares no value with the type that governs it (X.680 "
                                                                  "C.6.2)"}));
      return shared;
    };
    return resolve_refs(c, value_of, subtype_of, unread, "value");
  }

  const Val *constraint_value(const Val *ref, std::string_view context, const Ty *built, std::string_view label) {
    const Ty *governor = context == "size" ? run_.integer : built;
    std::string_view name = ref->s;
    const Val *value = name.find('&') == std::string_view::npos
                           ? named_value(name, governor, label, "the constraint names")
                           // information from an object (X.681 15)
                           : this->value(reparse_value(name, label, ref->scope), governor, label);
    if (context == "size") {
      if (value->k != VK::Int || big_neg(value->s)) {
        S r(m_);
        put_shown(r, value);
        refuse(cat(m_, {label, ": SIZE bound ", repr_of(name, m_), " is ", r,
                        ", not a non-negative integer (X.680 51.5)"}));
      }
    } else if (context == "alphabet") {
      if (value->k != VK::Str)
        refuse(cat(m_, {label, ": FROM bound ", repr_of(name, m_), " is not a character string (X.680 51.7)"}));
    } else if (built && built->k == TK::Primitive && built->universal == 2) {
      if (value->k != VK::Int) {
        S r(m_);
        put_shown(r, value);
        refuse(cat(m_, {label, ": value bound ", repr_of(name, m_), " is ", r, ", not an INTEGER value (X.680 51.4)"}));
      }
    }
    return value;
  }

  // `_contained_subtype` (X.680 51.3): every value of the type named or written there that the type constrained has
  // too -- its constraint without its extension (52.4), or MIN..MAX, and between two string types the characters they
  // share. On an open type it is 51.6's TypeConstraint, which changes no octets. A value set taken from objects,
  // `INTEGER (Set.&id)`, is that field's type under a table constraint (X.681 15.8), which no encoding rule sees.
  const Con *contained_subtype(const Con *ref, std::string_view context, const Ty *built, std::string_view label) {
    std::string_view name = ref->name;
    const Ty *target = type(reparse_type(name, label, ref->scope), cat(m_, {label, ".contained"}));
    const Con *everything = run_.pool.make<Con>(CK::Range, m_);
    if (built->k == TK::OpenType) return everything;
    if (target->k == TK::Forward) {
      if (!ready(target))
        refuse(cat(m_, {label, ": ", name, " is used as a contained subtype of itself (X.680 51.3)"}));
      target = refusing([&] { return resolve(target, m_); });
    }
    bool alphabet = context == "alphabet";
    const Ty *parent = context == "size" ? run_.integer : built;
    V<const Con *> parts(m_);
    auto primitive = [](const Ty *t) { return t->k == TK::Primitive; };
    if (parent->k != TK::Forward &&
        (parent->k != target->k || (primitive(parent) && parent->universal != target->universal))) {
      const Con *shared = nullptr;
      if (primitive(parent) && primitive(target) && is_restricted_string(parent->universal) &&
          is_restricted_string(target->universal))
        shared = contained_characters(parent->universal, target->universal, run_.pool);
      if (!shared)
        refuse(cat(m_, {label, ": contained subtype ", name, " is of type ", target->name, ", not a subtype of ",
                        parent->name, " (X.680 51.3)"}));
      if (!closed_every(shared)) {
        if (!alphabet) {
          Con *from = run_.pool.make<Con>(CK::From, m_);
          from->inner = shared;
          shared = from;
        }
        parts.push_back(shared);
      }
    }
    if (target->constraint) {
      const Con *c = without_extension(target->constraint, run_.pool);
      parts.push_back(alphabet && c->k == CK::From ? c->inner : c);  // its characters, as FROM itself reads them
    }
    if (target->has_table_values) {
      if (context != "value")
        refuse(cat(m_, {label, ": ", name, " takes its values from objects, and this compiler does not read a ",
                        alphabet ? "FROM" : "SIZE", " that does"}));
      Con *from = run_.pool.make<Con>(CK::Unmod, m_);
      from->name = name;
      from->taken = true;
      from->open_ended = target->table_extensible;
      from->column.assign(target->table_values.begin(), target->table_values.end());
      parts.push_back(from);
    }
    if (parts.empty()) return everything;
    if (parts.size() == 1) return parts[0];
    Con *both = run_.pool.make<Con>(CK::Inter, m_);
    both->parts = std::move(parts);
    return both;
  }

  // --- information object classes (X.681 9, 10) -------------------------------------------------------------------
  //
  // A class, an object and an object set are each read once, when something first names them, by the lowerer of the module
  // that defines them, and those no type uses before the module is done.

  // `_class`: the class `name` denotes here, nullptr for none: one this module or an imported one defines, under any name
  // either has for it (X.681 8.2, 9.2), or one of X.681's own (8.4).
  const XClass *class_named(std::string_view name, const Via *via = nullptr) {
    if (const XClass *const *read = read_classes_.find(name); read && *read) return *read;
    Deep deep(run_.depth);
    if (via && via->has(this, name)) {
      V<std::string_view> names(m_);
      names.push_back(name);
      for (const Via *v = via; v; v = v->before)
        if (v->name != names.back()) names.push_back(v->name);
      S msg = cat(m_, {"class ", name, " is defined in terms of itself: "});
      for (std::size_t k = names.size(); k-- > 0;) {
        msg += names[k];
        if (k) msg += " -> ";
      }
      refuse(std::move(msg));
    }
    Via here{this, name, via};
    const LNode *const *own = classes.find(name);
    Found made = own ? Found{*own, this} : elsewhere(name, A::ClassAssignment);
    if (!made.first) {
      const LNode *const *known_one = run_.predefined.find(name);
      return known_one ? defined_class(*known_one, name) : nullptr;
    }
    const XClass *cls = nullptr;
    if (made.second != this || made.first->s != name) {
      cls = asking(made.second, [&] { return made.second->class_named(made.first->s, &here); });
    } else if (!made.first->h2) {
      return defined_class(made.first, cat(m_, {called_, ".", name}));
    } else if (const XClass *target = class_named(made.first->s2, &here)) {
      cls = run_.pool.make<XClass>(target->def, name, m_);
    }
    if (cls) read_classes_.set(name, cls);
    return cls;
  }
  const XClass *class_of(std::string_view name, std::string_view label) {
    const XClass *cls = class_named(name);
    if (!cls)
      unknown(name, cat(m_, {label, ": information object class ", repr_of(name, m_),
                             " is referenced but never defined in this module"}));
    return cls;
  }
  const XClass *defined_class(const LNode *made, std::string_view identity) {
    ClassDef *def = run_.pool.make<ClassDef>(run_.pool);
    for (const LNode *f : made->l1) {
      def->fields.set(f->s, f);
      def->info.fields.push_back(FieldInfo{S(f->s, m_), S(f->s2, m_)});
    }
    if (def->fields.size() < made->l1.size())
      for (const LNode *f : made->l1)
        if (std::count_if(made->l1.begin(), made->l1.end(), [&](const LNode *g) { return g->s == f->s; }) > 1)
          refuse(cat(m_, {"class ", made->s, " has two fields ", f->s, " (X.681 9.13)"}));
    for (const S &word : made->ss) def->info.syntax.push_back(S(word, m_));
    def->home = this;
    def->identity = identity;
    const XClass *cls = run_.pool.make<XClass>(def, made->s, m_);
    read_classes_.set(made->s, cls);  // a field may be of objects of the class itself (9.11)
    try {
      for (const LNode *f : made->l1) try {
          if (f->h3) governor_class(cls, f);
          else if (f->h4) hold_type_field(cls, f);
        } catch (const NotAtHand &) {  // which the objects with that field mind
        }
      hold_finite(cls);
      S problem = def->info.syntax.empty() ? S(m_) : syntax_violation(def->info, m_);
      if (!problem.empty()) refuse(cat(m_, {"class ", made->s, ": ", problem}));
    } catch (const SemErr &) {
      read_classes_.set(made->s, nullptr);
      throw;
    }
    return cls;
  }
  // `_hold_class`: the class this module defines as `name`, with what only its objects would read: the types of its
  // fields, and their defaults (X.681 9.5 to 9.12).
  void hold_class(std::string_view name) {
    const XClass *cls = class_named(name);
    const LNode *made = *classes.find(name);
    if (has_lower(name))
      refuse(cat(m_, {"class ", name, ": a class's name has no lower-case letter (X.681 7.1)"}));
    if (!cls)
      unknown(made->s2, cat(m_, {"class ", name, ": ", repr_of(made->s2, m_),
                                 " is no information object class (X.681 9.2)"}));
    for (const LNode *f : made->l1) {
      S where = cat(m_, {name, ".", f->s});
      if (f->c1 && has_field_type(fixed_type(cls, f)))
        refuse(cat(m_, {"class ", name, ": the type of ", f->s,
                        " holds the open type of a class's field (X.681 14.2 a)"}));
      if (!f->f4) continue;
      if (f->s2 == "type") {
        type(f->c2, where);
      } else if (!f->h4) {
        setting(cls, f, f->c2, where);
      } else {  // the DEFAULT is of the one the type field has, in this class or a linked one (9.8 b)
        Reached named = reached_field(cls, f->s4, where);
        ClassDef *holder = named.cls->def;
        const Ty *kind = holder->home->type(named.field->c2, cat(m_, {holder->defined(), ".", named.field->s}));
        read_as(f, f->c2, kind, where);
      }
    }
  }
  // `_field`: the field a FieldName reaches from `cls` (X.681 9.14), with the class that has it, and whether an object
  // set field is on the way.
  struct Reached {
    const XClass *cls;
    const LNode *field;
    bool sets;
  };
  Reached reached_field(const XClass *cls, std::string_view name, std::string_view label) {
    V<std::string_view> links = links_of(name, m_);
    std::string_view last = links.back();
    links.pop_back();
    bool sets = false;
    for (std::string_view link : links) {
      const LNode *const *f = cls->def->fields.find(link);
      if (!f || !(*f)->h3)
        refuse(cat(m_, {label, ": ", link, " is not an object or object set field of ", cls->name, " (X.681 9.14)"}));
      sets = sets || (*f)->s2 == "object-set";
      cls = governor_class(cls, *f);
    }
    const LNode *const *f = cls->def->fields.find(last);
    if (!f) refuse(cat(m_, {label, ": ", cls->name, " has no field ", repr_of(last, m_)}));
    return Reached{cls, *f, sets};
  }
  // `_governor_class`: the class that governs an object or object set field of `cls` (X.681 9.11, 9.12).
  const XClass *governor_class(const XClass *cls, const LNode *f) {
    Lowerer *home = cls->def->home;
    const XClass *governor = home->class_named(f->s3);
    if (!governor)
      home->unknown(f->s3, cat(m_, {"class ", cls->def->defined(), ": its field ", f->s, " is governed by ",
                                    repr_of(f->s3, m_), ", which is no information object class (X.681 ",
                                    f->s2 == "object" ? "9.11" : "9.12", ")"}));
    return governor;
  }
  // `_hold_type_field` (X.681 9.8, 9.10): the field that has the type of a variable-type value or value set field is a
  // type field, of the class itself or of one its object fields lead to; and it may be left out, or has a DEFAULT, as the
  // values do that need it.
  void hold_type_field(const XClass *cls, const LNode *f) {
    const char *clause = f->s2 == "value" ? "9.8" : "9.10";
    V<std::string_view> links = links_of(f->s4, m_);
    const XClass *holder = cls;
    const LNode *named = nullptr;
    for (std::size_t k = 0; k < links.size() && holder; ++k) {
      const LNode *const *step = holder->def->fields.find(links[k]);
      if (k + 1 == links.size()) named = step ? *step : nullptr;
      else holder = step && (*step)->s2 == "object" ? governor_class(holder, *step) : nullptr;
    }
    if (!named || named->s2 != "type")
      refuse(cat(m_, {"class ", cls->name, ": ", f->s, " takes its type from ", f->s4,
                      ", which is no type field of the class or of one that its object fields lead to (X.681 ", clause,
                      ")"}));
    if (named->f2 && !f->f2)
      refuse(cat(m_, {"class ", cls->name, ": ", f->s, " is not OPTIONAL, and ", f->s4,
                      ", which has its type, is (X.681 ", clause, " a)"}));
    if (f->f4 && !named->f4)
      refuse(cat(m_, {"class ", cls->name, ": ", f->s, " has a DEFAULT, and ", f->s4,
                      ", which has its type, has none (X.681 ", clause, " b)"}));
  }
  // `_hold_finite` (X.681 9.15): where an object of a class needs others, and those one of that class again, one of the
  // fields on the way is OPTIONAL or has a DEFAULT; there would be no first object of it.
  void hold_finite(const XClass *cls) {
    struct Way {
      Way(const XClass *c, S names, std::size_t n) : at(c), fields(std::move(names)), count(n) {}
      const XClass *at;
      S fields;
      std::size_t count;
    };
    NameSet seen(run_.pool);
    V<Way> pending(m_);
    pending.emplace_back(cls, S(m_), 0);
    while (!pending.empty()) {
      Way way = std::move(pending.back());
      pending.pop_back();
      for (std::size_t k = 0; k < way.at->def->fields.size(); ++k) {
        const LNode *f = way.at->def->fields.val(k);
        if (!f->h3 || f->f2 || f->f4) continue;
        const XClass *governor = nullptr;
        try {
          governor = governor_class(way.at, f);
        } catch (const NotAtHand &) {
          continue;
        }
        S fields = cat(m_, {way.fields, way.count ? ", " : "", way.at->def->defined(), ".", f->s});
        if (governor->def->identity == cls->def->identity)
          refuse(cat(m_, {"class ", cls->name, " has no finite object: ", fields, way.count ? " lead" : " leads",
                          " back to it, and ", way.count ? "none of them is" : "is not",
                          " OPTIONAL or given a DEFAULT (X.681 9.15)"}));
        if (seen.has(governor->def->identity)) continue;
        seen.add(governor->def->identity);
        pending.emplace_back(governor, std::move(fields), way.count + 1);
      }
    }
  }
  // `_fixed_type`: the type a value or value set field is given in the class (X.681 9.6, 9.9), built once, by the names of
  // the module that defines the class, and called `CLASS.&field`.
  const Ty *fixed_type(const XClass *cls, const LNode *f) {
    ClassDef *def = cls->def;
    Lowerer *home = def->home;
    S where = cat(m_, {def->defined(), ".", f->s});
    if (Ty **built = def->types.find(where)) return *built;
    if (def->building.has(where)) return home->forward(where, &def->types, where, f->c1);
    const Ty *built =
        asking(home, [&] { return home->entered(where, where, def->building, [&] { return home->type(f->c1, where); }); });
    if (built->k != TK::Forward) def->types.set(where, const_cast<Ty *>(built));
    return built;
  }
  // `_has_field_type`: whether `kind` is, or holds, the open type of a class's field.
  bool has_field_type(const Ty *kind) {
    std::pmr::unordered_set<const void *> seen(m_);
    V<Holder> pending(m_);
    pending.push_back(Holder{kind});
    while (!pending.empty()) {
      Holder at = pending.back();
      pending.pop_back();
      if (!seen.insert(at.id()).second) continue;
      if (at.ty && at.ty->k == TK::OpenType) {
        if (at.ty->has_field) return true;
      } else if (at.ty && at.ty->k == TK::Forward) {
        if (ready(at.ty)) pending.push_back(Holder{resolved(at.ty, m_)});
      } else {
        leads_to(at, pending);
      }
    }
    return false;
  }
  // `_of_class`: `held` is of `cls`: the class its own assignment names, under whatever name (X.681 8.2). Two definitions
  // alike in every way are two classes.
  void of_class(const Denoted &held, const XClass *cls, std::string_view label, std::string_view clause) {
    if (held.cls()->def->identity == cls->def->identity) return;
    std::string_view theirs = held.cls()->name, ours = cls->name;
    if (theirs == ours) theirs = held.cls()->def->identity, ours = cls->def->identity;
    refuse(cat(m_, {label, ": ", held.name(), " is an object", held.set ? " set" : "", " of ", theirs, ", not of ", ours,
                    " (", clause, ")"}));
  }

  // --- information objects (X.681 11) ----------------------------------------------------------------------------

  // `_hold_objects`: what the module says of classes, objects and object sets, all of it read: what no type uses is held
  // to X.681 too. What is out of reach is left, as an import no type uses is.
  void hold_objects() {
    auto at_hand = [](auto &&read) {
      try {
        read();
      } catch (const NotAtHand &) {
      }
    };
    for (std::size_t k = 0; k < classes.size(); ++k) at_hand([&] { hold_class(classes.key(k)); });
    V<XObject *> pending(m_);
    for (std::size_t k = 0; k < objects.size(); ++k)
      at_hand([&] { pending.push_back(object_named(objects.key(k), objects.key(k))); });
    for (std::size_t k = 0; k < object_sets.size(); ++k)
      at_hand([&] {
        const XSet *held = object_set(object_sets.key(k), object_sets.key(k));
        pending.insert(pending.end(), held->objects.begin(), held->objects.end());
      });
    std::pmr::unordered_set<const XObject *> seen(m_);
    for (std::size_t at = 0; at < pending.size(); ++at) {  // which grows by the objects each of them is linked to
      XObject *obj = pending[at];
      if (!seen.insert(obj).second) continue;
      at_hand([&] { complete(obj); });
      for (std::size_t k = 0; k < obj->cells.size(); ++k)
        for (XObject *other : objects_in(obj->cells.val(k), m_)) pending.push_back(other);
    }
  }
  // `_has_objects`: whether `name` denotes an object, or an object set, here.
  bool has_objects(std::string_view name, bool set) {
    return (set ? read_sets_.has(name) || object_sets.has(name) : read_objects_.has(name) || objects.has(name)) ||
           elsewhere(name, set ? A::ObjectSetAssignment : A::ObjectAssignment).first;
  }
  // `_defining`: what `build` gives, the object or object set its definition says, or an `instance` of a parameterized one:
  // it shall not need itself, nor instances without end.
  template <class Build>
  auto once(std::string_view key, std::string_view what, std::string_view clause, bool instance, Build &&build) {
    V<Shared::Defining> &defining = shared_->defining;
    int instances = 0;
    for (const Shared::Defining &each : defining) {
      if (each.owner == this && each.key == key)
        refuse(cat(m_, {what, " is defined in terms of itself (X.681 ", clause, ")"}));
      instances += each.instance;
    }
    if (instance && instances >= kMaxInstanceDepth)
      refuse(cat(m_, {what, " is ", big_of(kMaxInstanceDepth, m_),
                      " instances deep; an instance that changes its own actuals has no end (X.683 9.7)"}));
    struct Step {
      ~Step() { of.pop_back(); }
      V<Shared::Defining> &of;
    };
    defining.push_back(Shared::Defining{this, S(key, m_), instance});
    Step step{defining};
    return build();
  }
  // `_object`: the information object `name` denotes: one written under that name, or the one that name's assignment
  // refers to (X.681 11.3).
  XObject *object_named(std::string_view name, std::string_view label) {
    if (XObject **read = read_objects_.find(name)) return *read;
    Deep deep(run_.depth);
    const LNode *const *own = objects.find(name);
    Found made = own ? Found{*own, this} : elsewhere(name, A::ObjectAssignment);
    if (!made.first)
      unknown(name, cat(m_, {label, ": ", repr_of(name, m_), " is not an information object (X.681 15)"}));
    const LNode *a = made.first;
    XObject *obj = made.second != this || a->s != name
                       ? asking(made.second, [&] { return made.second->object_named(a->s, label); })
                       : once(name, cat(m_, {"object ", name}), "11.2", false,
                              [&] { return object_of(a->c1, class_of(a->s2, name), name, name); });
    read_objects_.set(name, obj);
    return obj;
  }
  // `_object_of`: the object one of X.681 11.3's notations defines, of the class `cls`; one written in place is called
  // `name`.
  XObject *object_of(const LNode *x, const XClass *cls, std::string_view name, std::string_view label) {
    if (x->k == A::BracedActual) return written_object(x, cls, name, label);
    Denoted held = denoted(x, label);
    if (!held.object) refuse(cat(m_, {label, ": ", held.name(), " is an object set, not an object"}));
    of_class(held, cls, label, "X.681 11.3");
    return held.object;
  }
  // `_denoted`: the object or the object set a notation without braces denotes (X.681 11.3, 12.10).
  Denoted denoted(const LNode *x, std::string_view label) {
    if (x->k == A::ParameterizedRef) return object_instance(x, label);
    if (x->k == A::ObjectFieldRef || x->k == A::FieldValue) return objects_from(x, label);
    return denoted(x->s, label);
  }
  Denoted denoted(std::string_view name, std::string_view label) {
    if (XObject **obj = read_objects_.find(name)) return Denoted{*obj, nullptr};
    if (XSet **set = read_sets_.find(name)) return Denoted{nullptr, *set};
    return names_a_value(name) ? Denoted{object_named(name, label), nullptr} : Denoted{nullptr, object_set(name, label)};
  }
  // `_written_object`: an object in braces, in the syntax of its class (X.681 11.4), called `name`. A field the text
  // leaves out has its DEFAULT, if there is one (9.5 to 9.12).
  XObject *written_object(const LNode *x, const XClass *cls, std::string_view name, std::string_view label) {
    Deep deep(run_.depth);
    const ClassDef *def = cls->def;
    V<LNode *> written(m_);
    reparse_object(x->s, label, x->scope, def->info, written);
    XObject *obj = run_.pool.make<XObject>(cls, name, run_.pool);
    for (std::size_t k = 0; k < def->fields.size(); ++k) {
      const LNode *f = def->fields.val(k);
      auto given = std::find_if(written.begin(), written.end(), [&](const LNode *s) { return s->s == f->s; });
      if (given != written.end()) obj->settings.set(f->s, XObject::Setting{(*given)->c1, this});
      else if (f->f4) obj->settings.set(f->s, XObject::Setting{f->c2, def->home});
      else if (!f->f2)
        refuse(cat(m_, {label, ": ", f->s, " is not set, and every object of ", cls->name, " has one (X.681 11.5)"}));
    }
    for (std::size_t k = 0; k < def->fields.size(); ++k) {
      const LNode *f = def->fields.val(k);
      if (f->s2 == "type" || f->h4) continue;
      while (!obj->cells.has(f->s)) {
        const XObject::Setting *held = obj->settings.find(f->s);
        if (!held || !held->owner) break;
        XObject::Setting as_set = *held;
        try {
          XCell cell = as_set.owner->setting(cls, f, as_set.node, cat(m_, {name, ".", f->s}));
          obj->cells.set(f->s, cell);
          if (!f->h3) obj->row.set(f->s, cell.cell);
        } catch (const EmptyColumn &problem) {
          left_out(obj, f, problem);
        }
      }
    }
    S content(def->identity, m_);
    for (std::size_t k = 0; k < obj->settings.size(); ++k) {
      const XObject::Setting &held = obj->settings.val(k);
      if (!held.owner) continue;
      const XCell *cell = obj->cells.find(obj->settings.key(k));
      content += cat(m_, {"\n", obj->settings.key(k), " "});
      if (cell && cell->object) content += cell->object->key;
      else if (cell && cell->set) content += cell->set->content(m_);
      else if (cell && cell->cell.val) content += key_of(cell->cell.val, m_);
      else if (cell && cell->cell.con) content += key_of(cell->cell.con, m_);
      else content += cat(m_, {held.owner->called_, " ", key_of(held.node, m_)});
    }
    obj->key = sha16(content, m_);
    return obj;
  }
  // `_setting`: what `x` sets a field of `cls` to that is no type, nor has one for its type (X.681 11.7).
  XCell setting(const XClass *cls, const LNode *f, const LNode *x, std::string_view where) {
    XCell out;
    if (f->s2 == "object") out.object = object_of(x, governor_class(cls, f), where, where);
    else if (f->s2 == "object-set") out.set = objects_of(x, governor_class(cls, f), where, where);
    else out.cell = read_as(f, x, fixed_type(cls, f), where);
    return out;
  }
  // `_read_as`: the value, or for a value set field the constraint its values meet, that `x` writes of the type `kind`.
  Cell read_as(const LNode *f, const LNode *x, const Ty *kind, std::string_view where) {
    kind = followed(kind);
    if (kind->k == TK::Forward)
      refuse(cat(m_, {where, ": ", kind->name,
                      ", the type of the field, is still being built here, and needs what the field has"}));
    Cell out;
    if (f->s2 == "value") {
      out.val = value(x, kind, where);
    } else {
      const LNode *written = set_written(x, where);
      V<const Con *> applied(m_);
      applied.push_back(written && written->k == A::Constraint ? written->con : nullptr);
      out.con = combined(kind, applied, where);
    }
    return out;
  }
  // `_cell`: what `obj` has in the field `name`, read if it is not yet; none of the things a cell holds for nothing.
  XCell cell_of(XObject *obj, std::string_view name) {
    if (const XCell *read = obj->cells.find(name)) return *read;
    const XObject::Setting *held = obj->settings.find(name);
    if (!held || !held->owner) return XCell{};
    const LNode *f = *obj->cls->def->fields.find(name), *x = held->node;
    Lowerer *owner = held->owner;
    S where = cat(m_, {obj->name, ".", name});
    XCell cell;
    if (obj->building.has(where)) {
      cell.cell.ty = owner->forward(where, &obj->typed, where, x);
      return cell;
    }
    const bool there = asking(owner, [&] {
      try {
        if (f->s2 != "type")  // a value or a value set whose type another field has
          cell.cell = owner->read_as(f, x, type_field(obj, f, where), where);
        else
          cell.cell.ty = owner->entered(where, where, obj->building, [&] { return owner->type(x, where); });
        return true;
      } catch (const EmptyColumn &problem) {
        left_out(obj, f, problem);
        return false;
      }
    });
    if (!there) return cell_of(obj, name);
    if (f->s2 == "type") {
      cell.cell.ty = followed(cell.cell.ty);  // a name for a recursive type is a reference to it for good
      if (cell.cell.ty->k == TK::Forward) return cell;  // a type still being built, read again when it is not
      obj->typed.set(where, const_cast<Ty *>(cell.cell.ty));
      std::string_view said = reference_name(x);
      obj->called.set(name, S(said.empty() ? std::string_view(where) : said, m_));
    }
    obj->cells.set(name, cell);
    obj->row.set(name, cell.cell);
    return cell;
  }
  // `_type_field`: the type `obj` has for the field `f`, which is set, in the field that holds it (X.681 11.8, 11.9). A
  // field set to information from objects that have none is not set (15.13).
  const Ty *type_field(XObject *obj, const LNode *f, std::string_view where) {
    if (const Ty *kind = linked_cell(obj, f->s4).cell.ty) return kind;
    const XObject::Setting *held = obj->settings.find(f->s);
    held->owner->hold_taken(held->node, where);
    refuse(cat(m_, {where, ": it is set, and ", f->s4, ", which has its type, is not (X.681 ",
                    f->s2 == "value" ? "11.8" : "11.9", ")"}));
  }
  // `_hold_taken`: a value or a value set taken from objects held to be there to take (X.681 15.13).
  void hold_taken(const LNode *x, std::string_view label) {
    if (x->k == A::FieldValue) taken_value(x, label);
    else if (takes_values(x)) type(reparse_type(x->con->name, label, x->con->scope), cat(m_, {label, ".contained"}));
  }
  // `_linked_cell`: `cell_of` for a FieldName that goes through object fields (X.681 9.8).
  XCell linked_cell(XObject *obj, std::string_view name) {
    V<std::string_view> links = links_of(name, m_);
    for (std::size_t k = 0; k + 1 < links.size(); ++k) {
      const XCell *cell = obj->cells.find(links[k]);
      if (!cell || !cell->object) return XCell{};
      obj = cell->object;
    }
    return cell_of(obj, links.back());
  }
  // `_complete`: what is left of `obj` read, its types and the values that have one for their type. The types of the
  // module are all built by now, so none of them is a reference to one that is not.
  void complete(XObject *obj) {
    if (obj->completed) return;
    for (std::size_t k = 0; k < obj->settings.size(); ++k) cell_of(obj, obj->settings.key(k));
    shared_->rows.emplace_back(&obj->row, &obj->called);
    obj->completed = true;
  }
  // `_takes_values`: whether a value set is all of it one taken from objects, `{Set.&id}` (X.681 15.8).
  static bool takes_values(const LNode *x) {
    return x->k == A::Constraint && x->con->k == CK::TypeRef && x->con->name.find('&') != S::npos;
  }
  // `_left_out` (X.681 15.13): information from objects that have none is no setting, except of a field that may be left
  // out, and nothing else beside it. Such a field is left out, or has its DEFAULT.
  void left_out(XObject *obj, const LNode *f, const EmptyColumn &problem) {
    const LNode *x = obj->settings.find(f->s)->node;
    bool alone = x->k == A::FieldValue || x->k == A::ObjectFieldRef || x->k == A::OpenTypeNode || takes_values(x);
    if (!alone || x == f->c2 || !(f->f2 || f->f4)) refuse(S(problem.message, m_));
    obj->settings.set(f->s, f->f4 ? XObject::Setting{f->c2, obj->cls->def->home} : XObject::Setting{});
  }

  // --- information object sets (X.681 12) --------------------------------------------------------------------------

  // `_object_set`: the information object set `name` denotes (X.681 12.1).
  XSet *object_set(std::string_view name, std::string_view label) {
    if (XSet **read = read_sets_.find(name)) return *read;
    const LNode *const *own = object_sets.find(name);
    Found made = own ? Found{*own, this} : elsewhere(name, A::ObjectSetAssignment);
    if (!made.first)
      unknown(name, cat(m_, {label, ": ", repr_of(name, m_), " is not an information object set (X.681 12)"}));
    const LNode *a = made.first;
    XSet *held = made.second != this || a->s != name
                     ? asking(made.second, [&] { return made.second->object_set(a->s, label); })
                     : once(name, cat(m_, {"object set ", name}), "12.2", false,
                            [&] { return objects_of(a->c1, class_of(a->s2, name), name, name); });
    read_sets_.set(name, held);
    return held;
  }
  // `_objects_of`: the set an ObjectSetSpec gives: its root and its additions (X.681 12.3), by X.680 50's set arithmetic,
  // an object being itself by its content. A set that has a part in it, one that is taken away among them, makes it
  // extensible when it is (X.681 12.5, X.680 50.9).
  XSet *objects_of(const LNode *spec, const XClass *cls, std::string_view name, std::string_view label) {
    XSet *out = run_.pool.make<XSet>(cls, name, m_);
    out->extensible = spec->f1;
    std::size_t number = 0;
    OMap<XObject *> found(run_.pool), later(run_.pool);
    gather(spec->c1, *out, label, number, found);
    gather(spec->c2, *out, label, number, later);
    united(found, later);
    for (std::size_t k = 0; k < found.size(); ++k) out->objects.push_back(found.val(k));
    hold_identifiers(cls, out->objects, label);
    return out;
  }
  static void united(OMap<XObject *> &found, const OMap<XObject *> &others) {
    for (std::size_t k = 0; k < others.size(); ++k)
      if (!found.has(others.key(k))) found.set(others.key(k), others.val(k));
  }
  // What the part `x` of the set `out` holds, by their content; `number` counts the objects written in place. A set names
  // another in such a part alone, so a chain of them is as deep as its parts are.
  void gather(const LNode *x, XSet &out, std::string_view label, std::size_t &number, OMap<XObject *> &found) {
    if (!x) return;
    Deep deep(run_.depth);
    if (x->k == A::BracedActual) {
      ++number;
      S name = cat(m_, {out.name, ".", big_of(static_cast<long long>(number), m_)});
      XObject *obj = written_object(x, out.cls, name, label);
      found.set(obj->key, obj);
      return;
    }
    if (x->k != A::SetOperation) {
      Denoted held = denoted(x, label);
      if (!held.set || !held.set->objects.empty() || !held.set->extensible)  // RFC 5958 has `{...}` of another class
        of_class(held, out.cls, label, "X.681 12.10");
      out.extensible = out.extensible || held.extensible();
      for (XObject *obj : objects_in(held, m_)) found.set(obj->key, obj);
      return;
    }
    V<OMap<XObject *> *> parts(m_);
    for (const LNode *part : x->l1) {
      parts.push_back(run_.pool.make<OMap<XObject *>>(run_.pool));
      gather(part, out, label, number, *parts.back());
    }
    united(found, *parts[0]);
    for (std::size_t k = 1; k < parts.size(); ++k) {
      if (x->s == "|") {
        united(found, *parts[k]);
        continue;
      }
      OMap<XObject *> kept(run_.pool);
      for (std::size_t j = 0; j < found.size(); ++j)
        if (parts[k]->has(found.key(j)) == (x->s == "^")) kept.set(found.key(j), found.val(j));
      found.clear();
      united(found, kept);
    }
  }
  // `_hold_identifiers` (X.681 9.7): a value of a UNIQUE field is one object's among the objects of a set.
  void hold_identifiers(const XClass *cls, const V<XObject *> &held, std::string_view label) {
    for (std::size_t k = 0; k < cls->def->fields.size(); ++k) {
      const LNode *f = cls->def->fields.val(k);
      if (!f->f3) continue;
      OMap<XObject *> first(run_.pool);
      for (XObject *obj : held) {
        const XCell *cell = obj->cells.find(f->s);
        if (!cell) continue;
        S key = key_of(cell->cell.val, m_);
        XObject **other = first.find(key);
        if (!other) first.set(key, obj);
        else if (*other != obj)
          refuse(cat(m_, {label, ": ", (*other)->name, " and ", obj->name, " have one value in ", f->s,
                          ", which is UNIQUE (X.681 9.7)"}));
      }
    }
  }

  // --- information from objects (X.681 15) -------------------------------------------------------------------------

  // `_linked`: the objects that `links`, names of object and object set fields, lead to from `held` one after another, and
  // whether there may be others: an extensible set's (X.681 15.3).
  bool linked(const Denoted &held, const V<std::string_view> &links, V<XObject *> &out) {
    out = objects_in(held, m_);
    bool extensible = held.extensible();
    for (std::string_view link : links) {
      V<XObject *> next(m_);
      for (const XObject *obj : out) {
        const XCell *cell = obj->cells.find(link);
        if (!cell) continue;
        extensible = extensible || (cell->set && cell->set->extensible);
        for (XObject *other : objects_in(*cell, m_)) next.push_back(other);
      }
      out = std::move(next);
    }
    return extensible;
  }
  // `_column_of`: what `x`, a reference to a field of an object or of an object set, denotes, which is to be one of
  // `wanted` (X.681 15.5).
  XColumn column_of(const LNode *x, std::string_view label, std::initializer_list<std::string_view> wanted) {
    Denoted held = x->c1 ? denoted(x->c1, label) : denoted(std::string_view(x->s), label);
    XColumn out(m_);
    S chain(m_);
    V<std::string_view> links(m_);
    for (const S &f : x->ss) {
      if (!chain.empty()) chain += '.';
      chain += f;
      links.push_back(f);
    }
    links.pop_back();
    out.text = cat(m_, {held.name(), ".", chain});
    Reached reached = reached_field(held.cls(), chain, cat(m_, {label, ": ", out.text}));
    out.cls = reached.cls;
    out.field = reached.field;
    out.extensible = linked(held, links, out.objects);
    out.single = held.object && !reached.sets;
    const char *means = out.means();
    if (!means) {
      S field = out.field->s2 == "type"
                    ? S("a type", m_)
                    : cat(m_, {"a variable-type ", out.field->s2 == "value" ? "value" : "value set"});
      refuse(cat(m_, {label, ": ", out.text, ": ", field, " field of ", out.single ? "an object" : "a set",
                      " gives nothing (X.681 15.5, 15.11)"}));
    }
    if (std::find(wanted.begin(), wanted.end(), std::string_view(means)) == wanted.end()) {
      S msg = cat(m_, {label, ": ", out.text, " is ", means, ", and "});
      for (const std::string_view &one : wanted) msg += cat(m_, {&one == wanted.begin() ? "" : " or ", one});
      msg += " is needed here (X.681 15.5)";
      refuse(std::move(msg));
    }
    return out;
  }
  // `_Column.empty`: the refusal where not one of the objects has the field (X.681 15.13).
  [[noreturn]] void none_there(const XColumn &column, std::string_view label) {
    throw EmptyColumn{{cat(m_, {label, ": ", column.text, ": no object has a ", column.field->s, " there (X.681 15.13)"}),
                       S(m_), S(m_)}};
  }
  // What each of the objects that has the field `name` has there.
  V<Cell> cells_there(const V<XObject *> &held, std::string_view name) {
    V<Cell> out(m_);
    for (XObject *obj : held) {
      Cell cell = cell_of(obj, name).cell;
      if (cell.ty || cell.val || cell.con) out.push_back(cell);
    }
    return out;
  }
  // `_type_from`: the type an object has in a type field; or the values objects have in a value or a value set field, which
  // are the type of that field under a table constraint (X.681 15.7, 15.8).
  const Ty *type_from(const LNode *x, std::string_view label) {
    XColumn column = column_of(x, label, {"a type", "a value set"});
    V<Cell> cells = cells_there(column.objects, column.field->s);
    if (cells.empty() && !column.extensible) none_there(column, label);
    if (column.field->s2 == "type") return cells[0].ty;
    return with_column(fixed_type(column.cls, column.field), std::move(cells), column.extensible, label);
  }
  // `_objects_from`: the object an object field of an object holds, or the union of what such a field, or an object set
  // field, holds for each of a set's objects (X.681 15.10), which may be empty (15.12).
  Denoted objects_from(const LNode *x, std::string_view label) {
    XColumn column = column_of(x, label, {"an object", "an object set"});
    if (std::string_view(column.means()) == "an object") {
      const XCell *cell = column.objects.empty() ? nullptr : column.objects[0]->cells.find(column.field->s);
      if (!cell || !cell->object) none_there(column, label);
      return Denoted{cell->object, nullptr};
    }
    OMap<XObject *> found(run_.pool);
    bool extensible = column.extensible;
    for (const XObject *from : column.objects) {
      const XCell *cell = from->cells.find(column.field->s);
      if (!cell) continue;
      extensible = extensible || (cell->set && cell->set->extensible);
      for (XObject *obj : objects_in(*cell, m_))
        if (!found.has(obj->key)) found.set(obj->key, obj);
    }
    XSet *out = run_.pool.make<XSet>(governor_class(column.cls, column.field), column.text, m_);
    for (std::size_t k = 0; k < found.size(); ++k) out->objects.push_back(found.val(k));
    out->extensible = extensible;
    return Denoted{nullptr, out};
  }
  // `_field_value`: the value an object has in a value field (X.681 15.1), read with that object, of a type whose values
  // are ones of `built` (X.680 C.6.1).
  const Val *field_value(const LNode *x, const Ty *built, std::string_view label) {
    XColumn column(m_);
    const Val *held = taken_value(x, label, &column);
    const LNode *f = column.field;
    const Ty *governor = f->h4 ? linked_cell(column.objects[0], f->s4).cell.ty : fixed_type(column.cls, f);
    if (!maps_to(governor, built, m_))
      refuse(cat(m_, {label, ": ", column.text, " is a value of ", known(governor, m_)->name, ", which is none of ",
                      known(built, m_)->name, " (X.680 C.6.1)"}));
    return held;
  }
  // `_taken_value`: the value the object of the column `x` names has there; no object where a link on the way is not set.
  const Val *taken_value(const LNode *x, std::string_view label, XColumn *named = nullptr) {
    XColumn column = column_of(x, label, {"a value"});
    const Val *held = column.objects.empty() ? nullptr : cell_of(column.objects[0], column.field->s).cell.val;
    if (!held) none_there(column, label);
    if (named) *named = std::move(column);
    return held;
  }

  // --- the types of a class's fields, and associated tables (X.681 13, 14) -------------------------------------------

  // `_open_type`: `ANY [DEFINED BY x]`; the type of a class's field, `CLASS.&field` (X.681 14); or the type a field of an
  // object set gives, `Set.&field` (15.8), which reads the same. A type field, and a value or value set field whose type is
  // one, is an open type; a value field with a type of its own is that type.
  const Ty *open_type(const LNode *x, std::string_view label) {
    if (!x->h2) {
      Ty *any = run_.pool.make<Ty>(TK::OpenType, m_);
      any->name = x->h1 ? cat(m_, {"ANY DEFINED BY ", x->s}) : S("ANY", m_);
      return any;
    }
    if (!class_named(x->s2) && has_objects(x->s2, true)) {
      if (x->c1)
        refuse(cat(m_, {label, ": a table constraint is one on a field of a class, and ", x->s2,
                        " is an object set (X.682 10.1)"}));
      LNode *from = lnode(A::ObjectFieldRef, run_.pool);
      from->s = x->s2;
      for (std::string_view link : links_of(x->s3, m_)) from->ss.push_back(S(link, m_));
      return type_from(from, label);
    }
    const XClass *cls = class_of(x->s2, label);
    Reached reached = reached_field(cls, x->s3, label);
    const LNode *f = reached.field;
    if (f->h3)
      refuse(cat(m_, {label, ": ", cls->name, ".", x->s3, " is an ", f->s2 == "object" ? "object" : "object set",
                      " field, and the type of a field is that of one with values or a type (X.681 14.5)"}));
    XSet *held = x->c1 ? table_for(x->c1, cls, label) : nullptr;
    if (f->c1) {
      const Ty *built = fixed_type(reached.cls, f);
      if (!held) return built;
      V<std::string_view> links = links_of(x->s3, m_);
      links.pop_back();
      V<XObject *> there(m_);
      bool extensible = linked(Denoted{nullptr, held}, links, there);
      return with_column(built, cells_there(there, f->s), extensible, label);
    }
    Ty *built = run_.pool.make<Ty>(TK::OpenType, m_);
    built->name = cat(m_, {cls->name, x->s3});  // alike whether or not the reference names the class's module
    built->has_field = true;  // after `&link.` for each link on the way
    built->field = cat(m_, {std::string_view(x->s3).substr(0, x->s3.size() - f->s.size()), f->h4 ? f->s4 : f->s});
    built->has_value_field = f->h4;
    if (f->h4) built->value_field = x->s3;
    if (held) {
      V<std::string_view> columns(m_);
      columns.push_back(built->field);
      if (f->h4) columns.push_back(built->value_field);
      built->table = spread(held, columns);
      governing(x->c1, built->governing);
    }
    return built;
  }
  // `_table_for`: the object set a table constraint on a field of `cls` names, or writes in place (X.682 10.3), which is
  // of that class (10.4).
  XSet *table_for(const LNode *x, const XClass *cls, std::string_view label) {
    XSet *held = nullptr;
    if (!x->c1) {
      held = object_set(x->s, label);
    } else {
      S name = synthetic("Spec", cat(m_, {cls->def->identity, " ", key_of(x->c1, m_)}));
      XSet **read = read_sets_.find(name);
      held = read ? *read : objects_of(x->c1, cls, cls->name, label);
      if (!read) read_sets_.set(name, held);
    }
    of_class(Denoted{nullptr, held}, cls, label, "X.682 10.4");
    if (held->objects.empty() && !held->extensible)
      refuse(cat(m_, {label, ": a table constraint's object set is empty (X.681 12.3, 15.12)"}));
    return held;
  }
  // `_with_column`: `built`, the type of a value or value set field, whose values are to be in a column of an associated
  // table (X.682 10.6 b). It rides on `table_values`, never `constraint`: PER does not see it (X.691 10.3.4).
  const Ty *with_column(const Ty *built, V<Cell> cells, bool extensible, std::string_view label) {
    built = followed(built);
    if (built->k == TK::Forward) {
      unapplied_.push_back(cat(m_, {label, ": a table constraint is applied to ", built->name,
                                    ", a type that contains itself and is still being built here"}));
      return built;
    }
    if (built->k == TK::OpenType) return built;  // ANY: no value of it is told from another here
    if (built->has_table_values && !built->table_extensible) {
      // A field whose own type is taken from an object set: a value is in both columns.
      if (extensible) cells.assign(built->table_values.begin(), built->table_values.end());
      else cells = cells_shared(built->table_values, cells);
      extensible = false;
    }
    Ty *copy = copy_ty(built, run_.pool);
    copy->has_table_values = true;
    copy->table_values = std::move(cells);
    copy->table_extensible = extensible;
    if (copy->k == TK::Choice) {
      refusing([&] {
        choice_post_init(copy, m_);
        return 0;
      });
      if (!copy->tags_checked) deferred_tags_.push_back(copy);
    }
    return copy;
  }
  // `_cells_shared`: what a cell of one column and a cell of another both hold: each is a value, or a value set as the
  // constraint its values meet.
  V<Cell> cells_shared(const V<Cell> &known_ones, const V<Cell> &cells) {
    V<Cell> out(m_);
    for (const Cell &one : known_ones)
      for (const Cell &other : cells) {
        if (one.con && other.con) {
          Con *both_of = run_.pool.make<Con>(CK::Inter, m_);
          both_of->parts.push_back(one.con);
          both_of->parts.push_back(other.con);
          out.push_back(Cell{nullptr, nullptr, both_of});
        } else if (one.con ? cell_admits(one, other.val) : cell_admits(other, one.val)) {
          out.push_back(one.con ? other : one);
        }
      }
    return out;
  }
  // `constraints.cell_admits`: whether a cell of an associated table is `v`, or the value set that holds it.
  bool cell_admits(const Cell &cell, const Val *v) {
    return cell.con ? permits_value(cell.con, v, run_.pool) : key_of(cell.val, m_) == key_of(v, m_);
  }
  // `_use`: the associated table of an object set (X.681 13), which a type is now to hold. Its rows are the objects' own,
  // and have their types once the module's are built (`finish`): one of them may be the type being built here.
  Table *use(XSet *held) {
    if (!held->table) {
      held->table = run_.pool.make<Table>(m_);
      held->table->object_class = held->cls->name;
      held->table->extensible = held->extensible;
      for (const XObject *obj : held->objects) held->table->rows.push_back(&obj->row);
      shared_->sets.emplace(held->table, held);
    }
    if (!held->completed) {
      Shared::Later *whole = run_.pool.make<Shared::Later>(m_);
      whole->lowerer = this;
      whole->held = held;
      shared_->later.push_back(whole);
    }
    return held->table;
  }
  // `_spread`: the associated table of `held` with those of `columns` that belong to linked objects, named `&link.&field`
  // (X.681 13.2 b). A table with every such column has no end where a class is linked to itself (13.2 NOTE), and what a
  // link nothing names holds is no reason for a row.
  const Table *spread(XSet *held, const V<std::string_view> &columns) {
    const Table *table = use(held);
    V<S> chains(m_);
    for (std::string_view column : columns)
      if (column.find('.') != std::string_view::npos) chains.push_back(S(column, m_));
    if (chains.empty()) return table;
    std::sort(chains.begin(), chains.end());
    chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
    for (const Shared::Wide &made : shared_->wide)
      if (made.of == table && *made.chains == chains) return made.table;
    Shared::Later *rows = run_.pool.make<Shared::Later>(m_);
    rows->lowerer = this;
    rows->held = held;
    rows->wide = run_.pool.make<Table>(m_);
    rows->wide->object_class = held->cls->name;
    rows->wide->extensible = held->extensible;
    rows->chains = std::move(chains);
    shared_->wide.push_back(Shared::Wide{table, &rows->chains, rows->wide});
    shared_->sets.emplace(rows->wide, held);
    shared_->later.push_back(rows);
    return rows->wide;
  }
  // `_fill`: the rows of a table with columns of linked objects (X.681 13.4 b): each object's, once for each row of what its
  // links hold. A link that is not set leaves the row, its cells empty; one that holds an empty set leaves none.
  struct Filled {
    std::string_view column;
    Cell cell;
    const S *called;  // what the cell's type is called
  };
  using FilledRows = V<V<Filled>>;
  void fill(Table *wide, const XSet *held, const V<S> &chains) {
    bool extensible = held->extensible;
    V<std::string_view> wanted(m_);
    for (const S &chain : chains) wanted.push_back(chain);
    FilledRows filled(m_);
    for (XObject *obj : held->objects) {
      complete(obj);
      V<std::string_view> own(m_);
      for (const S &name : obj->row.fields) own.push_back(name);
      for (V<Filled> &row : rows_of(obj, own, wanted, *held, extensible)) filled.push_back(std::move(row));
      hold_rows(filled.size(), *held);
    }
    for (const V<Filled> &row : filled) {
      Row *made = run_.pool.make<Row>(m_);
      OMap<S> *called = run_.pool.make<OMap<S>>(run_.pool);
      for (const Filled &one : row) {
        made->set(one.column, one.cell);
        if (one.called) called->set(one.column, S(*one.called, m_));
      }
      wide->rows.push_back(made);
      shared_->rows.emplace_back(made, called);
    }
    wide->extensible = extensible;
  }
  void hold_rows(std::size_t count, const XSet &held) {
    if (count > kMaxRows)
      refuse(cat(m_, {held.name, ": its associated table with the columns of linked objects takes more than ",
                      big_of(static_cast<long long>(kMaxRows), m_), " rows to make"}));
  }
  // The rows `obj` gives, of its own columns `names` and of `chains`.
  FilledRows rows_of(XObject *obj, const V<std::string_view> &names, const V<std::string_view> &chains, const XSet &held,
                     bool &extensible) {
    complete(obj);
    FilledRows found(m_);
    found.emplace_back();
    for (std::string_view name : names) found[0].push_back(Filled{name, *obj->row.get(name), obj->called.find(name)});
    V<std::string_view> links(m_);
    for (std::string_view chain : chains) {
      std::string_view link = chain.substr(0, chain.find('.'));
      if (std::find(links.begin(), links.end(), link) == links.end()) links.push_back(link);
    }
    for (std::string_view link : links) {
      const XCell *cell = obj->cells.find(link);
      if (!cell) continue;
      extensible = extensible || (cell->set && cell->set->extensible);
      V<std::string_view> inner(m_), further(m_);
      for (std::string_view chain : chains)
        if (chain.size() > link.size() && chain.starts_with(link) && chain[link.size()] == '.') {
          inner.push_back(chain.substr(link.size() + 1));
          if (inner.back().find('.') != std::string_view::npos) further.push_back(inner.back());
        }
      FilledRows more(m_);
      for (XObject *other : objects_in(*cell, m_)) {
        complete(other);
        V<std::string_view> own(m_);
        for (std::size_t k = 0; k < other->cls->def->fields.size(); ++k) {
          std::string_view name = other->cls->def->fields.key(k);
          if (std::find(inner.begin(), inner.end(), name) != inner.end() && other->row.get(name)) own.push_back(name);
        }
        for (V<Filled> &row : rows_of(other, own, further, held, extensible)) more.push_back(std::move(row));
        hold_rows(more.size() * found.size(), held);  // before they are made
      }
      FilledRows joined(m_);
      for (const V<Filled> &row : found)
        for (const V<Filled> &each : more) {
          joined.emplace_back(row.begin(), row.end());
          for (const Filled &one : each)
            joined.back().push_back(Filled{
                run_.pool.make<KeyText>(cat(m_, {link, ".", one.column}), m_)->text, one.cell, one.called});
        }
      found = std::move(joined);
    }
    return found;
  }
  // `_instance_of` (X.681 Annex C): `INSTANCE OF Class` is the SEQUENCE of C.7 with the tag of C.4, and under a table
  // constraint that of X.682 Annex A.
  const Ty *instance_of(const LNode *x, std::string_view label) {
    const XClass *cls = class_of(x->s, label);
    if (cls->def->identity != "TYPE-IDENTIFIER")
      refuse(cat(m_, {label, ": INSTANCE OF is of a class that is TYPE-IDENTIFIER, and ", cls->name,
                      " is another one (X.681 C.1)"}));
    auto component = [&](std::string_view name, std::string_view field, LNode *table) {
      LNode *open = lnode(A::OpenTypeNode, run_.pool);
      open->s2 = x->s;
      open->s3 = field;
      open->h2 = open->h3 = true;
      open->c1 = table;
      LNode *made = lnode(A::ComponentNode, run_.pool);
      made->s = name;
      made->c1 = open;
      return made;
    };
    LNode *chosen = x->c1 ? copy_node(x->c1, run_.pool) : nullptr;
    if (chosen) {
      chosen->ss.clear();
      chosen->ss.push_back(S("@.type-id", m_));
    }
    LNode *held = lnode(A::SequenceType, run_.pool);
    held->l1.push_back(component("type-id", "&id", x->c1));
    held->l1.push_back(component("value", "&Type", chosen));
    LNode *tagged = lnode(A::Tagged, run_.pool);
    tagged->n = std::string_view("0");
    tagged->hn = true;
    tagged->s2 = std::string_view("EXPLICIT");
    tagged->h2 = true;
    tagged->c1 = held->l1[1]->c1;
    held->l1[1]->c1 = tagged;
    Ty *built = copy_ty(type(held, label), run_.pool);
    built->extensible = false;
    return with_tag(built, UNIVERSAL, big_of(8, m_), false);
  }
  // `_governing` (X.682 10.7): the AtNotation list as relative paths, leading dots stripped.
  void governing(const LNode *table, V<V<S>> &paths) {
    for (const S &at : table->ss) {
      std::string_view body = at;
      body.remove_prefix(std::min(body.find_first_not_of("@."), body.size()));
      V<S> path(m_);
      for (std::string_view name : links_of(body, m_)) path.push_back(S(name, m_));
      paths.push_back(std::move(path));
    }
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
    return t.owner->lower_instance(t.assignment, bound(t, ref, label), label);
  }
  // `_bound`: what the dummies of a template stand for in the reference `ref` written here: an actual for a template of
  // another module is lowered first (X.683 9.8).
  Bindings *bound(const TemplateRef &t, const LNode *ref, std::string_view label) {
    return t.owner == this ? bind(t.assignment, ref->l1, label)
                           : t.owner->bind(t.assignment, prelower_all(t.owner, t.assignment, ref, label), label);
  }

  void check_arity(const LNode *tmpl, const LNode *ref, std::string_view label) {
    if (ref->l1.size() != tmpl->ss.size())
      refuse(cat(m_, {label, ": ", ref->s, " takes ", big_of(static_cast<long long>(tmpl->ss.size()), m_),
                      " parameter(s), ", big_of(static_cast<long long>(ref->l1.size()), m_), " supplied (X.683 9.6)"}));
  }

  // `_template`: the parameterized assignment a reference names, and the lowerer of its module.
  TemplateRef template_(const LNode *ref, std::string_view label) {
    if (!ref->h2 || ref->s2 == node->s)
      if (const LNode *const *p = parameterized.find(ref->s)) return {*p, this};
    Found found = elsewhere(reference(ref), A::ParameterizedAssignment);
    if (found.first) return {found.first, found.second};
    unknown(reference(ref), cat(m_, {label, ": ", repr_of(reference(ref), m_),
                                     " is referenced with actual parameters but is not a parameterized assignment of "
                                     "this module or of a module it imports (X.683 9.2)"}));
  }

  // `_child`: a lowerer for an imported module, so its templates lower in its own environment.
  Lowerer *child(std::string_view module_name, ModRef *mr) {
    if (mr->sibling) return mr->sibling;
    if (Lowerer **c = children_.find(module_name)) return *c;
    Lowered *lm = mr->lowered;
    Lowerer *c = run_.pool.make<Lowerer>(lm->node, lm->imports, run_, shared_);
    c->lowered_for = lowered_for;
    for (std::size_t k = 0; k < lm->types->size(); ++k) c->types.set(lm->types->key(k), lm->types->val(k));
    children_.set(module_name, c);
    return c;
  }

  // What governs a dummy (X.683 8.3), with the kind of thing the dummy then stands for: a class, or a type as the node
  // this module reads it from. Neither for no governor, and for the class or type an ungoverned dummy is bound to.
  struct Governor {
    explicit operator bool() const { return cls || type; }
    const XClass *cls = nullptr;
    const LNode *type = nullptr;
    PK kind = PK::Type;
  };
  // `_governor`. A DummyGovernor is what the dummy it names is `bound` to.
  Governor governor(const LNode *tmpl, std::size_t index, const OMap<Governor> &bound) {
    Governor out;
    out.type = index < tmpl->l1.size() ? tmpl->l1[index] : nullptr;
    if (!out.type) return out;
    std::string_view dummy = tmpl->ss[index];
    bool lower = !dummy.empty() && dummy[0] >= 'a' && dummy[0] <= 'z';
    if (out.type->k == A::TypeRef) {
      S name = reference(out.type);
      if (name == dummy) refuse(cat(m_, {tmpl->s, ": dummy ", dummy, " is governed by itself (X.683 8.3)"}));
      if (std::find(tmpl->ss.begin(), tmpl->ss.end(), name) != tmpl->ss.end()) {
        const Governor *held = bound.find(name);
        if (!held)
          refuse(cat(m_, {tmpl->s, ": dummy ", dummy, " is governed by ", name,
                          ", which has a governor of its own (X.683 8.9)"}));
        out = *held;
      } else if (const XClass *cls = class_named(name)) {
        out.cls = cls;
      }
    }
    out.kind = out.cls ? (lower ? PK::Object : PK::ObjectSet) : (lower ? PK::Value : PK::ValueSet);
    return out;
  }
  // `_dummies`: the dummies of a template by number, those a governor may name, which have none themselves (X.683 8.9),
  // before the others.
  V<std::size_t> dummies_of(const LNode *tmpl) {
    V<std::size_t> out(m_);
    for (bool governed : {false, true})
      for (std::size_t k = 0; k < tmpl->ss.size(); ++k)
        if ((k < tmpl->l1.size() && tmpl->l1[k]) == governed) out.push_back(k);
    return out;
  }
  static bool is_reference(const LNode *x) { return x && (x->k == A::Name || x->k == A::TypeRef); }
  // `_ungoverned`: whether a dummy without a governor stands for a class or for a type (X.683 8.3 a): what its actual is,
  // and where that is neither, what the template uses it as.
  PK ungoverned(const LNode *tmpl, std::string_view dummy, const LNode *actual) {
    if (actual && actual->k == A::PreLowered) return actual->pk;
    if (is_reference(actual))
      if (S name = reference(actual); !names_a_value(name) && class_named(name)) return PK::Class;
    return used_as_class(tmpl->c1, dummy) ? PK::Class : PK::Type;
  }
  // `_used_as_class`: whether a template body uses `dummy` as an information object class: for a field, for what it
  // assigns, or for what governs a field of a class.
  static bool used_as_class(const LNode *x, std::string_view dummy) {
    if (!x || x->k == A::Name || x->k == A::Constraint || x->k == A::PreLowered) return false;
    if (x->k == A::OpenTypeNode && x->h2 && x->s2 == dummy) return true;
    if ((x->k == A::ObjectAssignment || x->k == A::ObjectSetAssignment) && x->s2 == dummy) return true;
    if (x->k == A::InstanceOf && x->s == dummy) return true;
    if (x->k == A::ClassField && x->h3 && x->s3 == dummy) return true;
    if (used_as_class(x->c1, dummy) || used_as_class(x->c2, dummy)) return true;
    for (const V<LNode *> *l : {&x->l1, &x->l2, &x->l3})
      for (const LNode *y : *l)
        if (used_as_class(y, dummy)) return true;
    return false;
  }

  // `_bind`: one binding per dummy, each checked against what its dummy stands for (X.683 9.6).
  Bindings *bind(const LNode *tmpl, const V<LNode *> &actuals, std::string_view label) {
    Bindings made(run_.pool);
    OMap<Governor> bound(run_.pool);
    for (std::size_t index : dummies_of(tmpl)) {
      std::string_view dummy = tmpl->ss[index];
      const LNode *actual = actuals[index];
      S where = cat(m_, {label, "[", tmpl->s, "]: the actual for ", dummy});
      Governor held = governor(tmpl, index, bound);
      if (held) {
        made.set(dummy, binding(held, actual, where));
        continue;
      }
      held.kind = ungoverned(tmpl, dummy, actual);
      const Binding *b = binding(held, actual, where);
      made.set(dummy, const_cast<Binding *>(b));
      if (held.kind == PK::Class) held.cls = class_named(b->name);
      else held.type = b->node;
      bound.set(dummy, held);
    }
    Bindings *out = run_.pool.make<Bindings>(run_.pool);
    for (const S &dummy : tmpl->ss) out->set(dummy, *made.find(dummy));
    return out;
  }

  Binding *make_binding(PK kind, S key) {
    Binding *b = run_.pool.make<Binding>(m_);
    b->kind = kind;
    b->key = std::move(key);
    return b;
  }
  Binding *named_binding(PK kind, S name, S key) {
    Binding *b = make_binding(kind, std::move(key));
    b->has_name = true;
    b->name = std::move(name);
    return b;
  }

  // `_binding`: a dummy of the kind that `held` says, bound to `actual`.
  Binding *binding(const Governor &held, const LNode *actual, std::string_view where) {
    if (actual && actual->k == A::PreLowered) return adopt(held, actual, where);
    if (held.kind == PK::Type) {
      const LNode *a = type_actual(actual, where);
      Binding *b = make_binding(PK::Type, cat(m_, {"type:", key_of(a, m_)}));
      b->node = a;
      return b;
    }
    if (held.kind == PK::Value) {
      const LNode *v = value_actual(actual, where);
      const Ty *governed = type(held.type, cat(m_, {where, " governor"}));
      const Val *value = this->value(v, governed, where);
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->pk = PK::Value;
      pre->val = const_cast<Val *>(value);
      pre->s2 = key_of(value, m_);
      Binding *b = make_binding(PK::Value, cat(m_, {"value:", pre->s2}));
      b->node = pre;
      return b;
    }
    if (held.kind == PK::ValueSet) {
      const Con *element = set_actual(actual, where);
      Binding *b =
          make_binding(PK::ValueSet, cat(m_, {"valueset:", key_of(element, m_), "/", key_of(held.type, m_)}));
      b->node = constrained(held.type, element);
      b->element = element;
      return b;
    }
    if (held.kind == PK::Class)
      return named_binding(PK::Class, reference(actual), cat(m_, {"class:", class_actual(actual, where)->def->identity}));
    ObjectActual made = object_actual(held.kind, held.cls, actual, where);
    return named_binding(held.kind, std::move(made.name), cat(m_, {pk_name(held.kind), ":", content_of(made.held)}));
  }
  // `_Object.key` / `_Objects.key`
  S content_of(const Denoted &held) { return held.object ? S(held.object->key, m_) : held.set->content(m_); }
  // `_type_actual`: the type an actual names or writes (X.683 9.6).
  const LNode *type_actual(const LNode *actual, std::string_view where) {
    bool named = actual && actual->k == A::Name && !names_a_value(actual->s);
    if (!named && ((actual && (actual->k == A::Name || actual->k == A::BracedActual)) || is_value_node(actual)))
      refuse(cat(m_, {where, " must be a type (X.683 9.6)"}));
    if (!named) return actual;
    LNode *r = lnode(A::TypeRef, run_.pool);
    r->s = actual->s;
    return r;
  }
  // `_value_actual`: the value an actual names or writes (X.683 9.6), or a dummy passes on.
  const LNode *value_actual(const LNode *actual, std::string_view where) {
    if (actual && actual->k == A::PreLowered && actual->pk == PK::Value) return actual;
    if (actual && actual->k == A::Name && names_a_value(actual->s)) {
      LNode *r = lnode(A::RefValue, run_.pool);
      r->s = actual->s;
      return r;
    }
    // NULL is both a type and a value; the governor decides
    if (actual && actual->k == A::Builtin && actual->s == "NULL") return lnode(A::NullValue, run_.pool);
    if ((actual && actual->k == A::BracedActual) || is_value_node(actual)) return actual;
    refuse(cat(m_, {where, " must be a value (X.683 9.6)"}));
  }
  // `_spelled`: a reference as the parser keeps one inside a constraint, `Module . Name` for an external one.
  S spelled(const LNode *reference) {
    return reference->k == A::TypeRef && reference->h2 ? cat(m_, {reference->s2, " . ", reference->s})
                                                       : S(reference->s, m_);
  }
  // `_set_actual`: the element an actual names or writes for a value set (X.683 9.6), or a dummy passes on.
  const Con *set_actual(const LNode *actual, std::string_view where) {
    if (actual && actual->k == A::PreLowered && actual->pk == PK::ValueSet) return actual->vset;
    if (actual && actual->k == A::BracedActual) return set_written(actual, where)->con;
    if (!is_reference(actual)) refuse(cat(m_, {where, " must be a value set (X.683 9.6)"}));
    Con *c = run_.pool.make<Con>(CK::TypeRef, m_);
    c->name = spelled(actual);
    return c;
  }
  // `_set_written`: the constraint a value set in braces is (X.680 16.7), one kept as its text read now.
  const LNode *set_written(const LNode *x, std::string_view label) {
    if (!x || x->k != A::BracedActual) return x;
    LNode *read = lnode(A::Constraint, run_.pool);
    read->con = reread(x->s, label, "value-set", [&](Parser &p) -> Con * {
      const Node *v = p.reparse_value_set();
      return v ? con_of(v, run_.pool) : nullptr;
    });
    return x->scope ? substitute_constraint(read, dummies(x->scope)) : read;
  }
  // `_class_actual`: the class an actual names (X.683 9.6).
  const XClass *class_actual(const LNode *actual, std::string_view where) {
    const XClass *cls = is_reference(actual) ? class_named(reference(actual)) : nullptr;
    if (!cls) refuse(cat(m_, {where, " must be an information object class (X.683 9.6)"}));
    return cls;
  }
  // `_object_actual`: the object or object set an actual names or writes in place (X.683 9.6), of the class that governs
  // its dummy, and the name the instance uses for it.
  struct ObjectActual {
    S name;
    Denoted held;
  };
  ObjectActual object_actual(PK kind, const XClass *cls, const LNode *actual, std::string_view where) {
    bool set = kind == PK::ObjectSet;
    const char *what = set ? "an object set" : "an object";
    if (actual && actual->k == A::BracedActual) {
      S name = synthetic("Inline", cat(m_, {pk_name(kind), " ", cls->def->identity, " ", key_of(actual, m_)}));
      if (set) {
        XSet **read = read_sets_.find(name);
        XSet *held = read ? *read
                          : objects_of(reparse_object_set(actual->s, where, actual->scope), cls, cls->name, where);
        if (!read) read_sets_.set(name, held);
        return {std::move(name), {nullptr, held}};
      }
      XObject **read = read_objects_.find(name);
      XObject *obj = read ? *read : written_object(actual, cls, cls->name, where);
      if (!read) read_objects_.set(name, obj);
      return {std::move(name), {obj, nullptr}};
    }
    S name(m_);
    Denoted held;
    if (is_reference(actual)) {
      name = reference(actual);
      if (!has_objects(name, set))
        unknown(name, cat(m_, {where, " must be ", what, "; ", repr_of(name, m_), " is not one (X.683 9.6)"}));
      if (set) held.set = object_set(name, where);
      else held.object = object_named(name, where);
    } else if (actual &&
               (actual->k == A::ParameterizedRef || actual->k == A::ObjectFieldRef || actual->k == A::FieldValue)) {
      held = denoted(actual, where);
      if (set != (held.set != nullptr)) refuse(cat(m_, {where, " must be ", what, " (X.683 9.6)"}));
      name = filed(kind, held, content_of(held));
    } else {
      refuse(cat(m_, {where, " must be an object or object set (X.683 9.6)"}));
    }
    of_class(held, cls, where, "X.683 8.12");
    return {std::move(name), held};
  }
  // `_filed`: the name under which this module's notation can say a class, an object or an object set that has none here:
  // named by its content, and it keeps its own name for a reader.
  S filed(PK kind, const Denoted &held, std::string_view key, const XClass *cls = nullptr) {
    S name = synthetic("Actual", cat(m_, {pk_name(kind), " ", key}));
    if (cls && !read_classes_.has(name)) read_classes_.set(name, cls);
    if (held.object && !read_objects_.has(name)) read_objects_.set(name, held.object);
    if (held.set && !read_sets_.has(name)) read_sets_.set(name, held.set);
    return name;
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
      constexpr std::string_view of_set = "valueset:";
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->pk = PK::ValueSet;
      pre->vset = const_cast<Con *>(b->element);
      pre->s2 = std::string_view(b->key).substr(of_set.size());
      return pre;
    }
    if (b->has_name) {
      LNode *n = lnode(A::Name, run_.pool);
      n->s = b->name;
      return n;
    }
    return b->node;
  }

  // `_adopt`: an actual another module lowered (X.683 9.8). Its key is its content, wherever it was lowered, so that a
  // template's reference to itself is the instance it is.
  Binding *adopt(const Governor &held, const LNode *actual, std::string_view where) {
    PK kind = held.kind;
    if (actual->pk != kind)
      refuse(cat(m_, {where, " must be a ", pk_name(kind), ", not a ", pk_name(actual->pk), " (X.683 9.6)"}));
    if (kind == PK::Type || kind == PK::Value) {
      Binding *b = make_binding(kind, cat(m_, {kind == PK::Value ? "value:" : "pre:type:", actual->s2}));
      b->node = actual;
      return b;
    }
    if (kind == PK::ValueSet) {
      Binding *b = make_binding(kind, cat(m_, {"valueset:", actual->s2}));
      b->node = constrained(held.type, actual->vset);
      b->element = actual->vset;
      return b;
    }
    const XClass *cls = kind == PK::Class ? static_cast<const XClass *>(actual->held) : nullptr;
    Denoted object;
    if (kind == PK::Object) object.object = static_cast<XObject *>(actual->held);
    if (kind == PK::ObjectSet) object.set = static_cast<XSet *>(actual->held);
    return named_binding(kind, filed(kind, object, actual->s2, cls), cat(m_, {pk_name(kind), ":", actual->s2}));
  }

  // `_prelower_all`: each actual lowered HERE, where it is written, for a template of another module.
  V<LNode *> prelower_all(Lowerer *owner, const LNode *tmpl, const LNode *ref, std::string_view label) {
    OMap<LNode *> made(run_.pool);
    OMap<Governor> bound(run_.pool);
    S where = cat(m_, {label, "[", ref->s, "]"});
    for (std::size_t index : dummies_of(tmpl)) {
      std::string_view dummy = tmpl->ss[index];
      const LNode *actual = ref->l1[index];
      Governor held = owner->governor(tmpl, index, bound);
      if (held) {
        made.set(dummy, prelower(held, owner, actual, where, dummy));
        continue;
      }
      held.kind = ungoverned(tmpl, dummy, actual);
      LNode *lowered = prelower(held, owner, actual, where, dummy);
      made.set(dummy, lowered);
      if (held.kind == PK::Class) held.cls = static_cast<const XClass *>(lowered->held);
      else held.type = lowered;
      bound.set(dummy, held);
    }
    V<LNode *> out(m_);
    for (const S &dummy : tmpl->ss) out.push_back(*made.find(dummy));
    return out;
  }

  // `_prelower`: one actual, lowered in this module for a template of `owner`'s.
  LNode *prelower(const Governor &held, Lowerer *owner, const LNode *actual, std::string_view label,
                  std::string_view dummy) {
    S where = cat(m_, {label, ": the actual for ", dummy});
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = held.kind;
    switch (held.kind) {
      case PK::Type: {
        const LNode *n = type_actual(actual, where);
        Peeled p = peel(n, label);
        const Ty *built = type(p.inner, label);
        if (p.tagged) {
          pre->has_tag = true;
          pre->tag_cls = p.cls;
          pre->tag_num = p.number;
          pre->tag_explicit = explicit_(p.mode, built, p.inner);
        }
        pre->ty = const_cast<Ty *>(built);
        pre->s3 = reference_name(n);
        pre->h3 = !pre->s3.empty();
        pre->s2 = cat(m_, {called_, ":", key_of(n, m_)});
        return pre;
      }
      case PK::Value: {
        const LNode *v = value_actual(actual, where);
        const Ty *governed = owner->type(held.type, cat(m_, {where, " governor"}));
        const Val *value = this->value(v, governed, where);
        pre->val = const_cast<Val *>(value);
        pre->s2 = key_of(value, m_);
        return pre;
      }
      case PK::ValueSet: {
        const Con *element = set_actual(actual, where);
        const Ty *governed = owner->type(held.type, label);
        element = resolve_constraint(element, governed, label, true, governed->constraint);
        pre->vset = const_cast<Con *>(element);
        pre->s2 = cat(m_, {called_, ":", key_of(element, m_)});
        return pre;
      }
      case PK::Class: {
        const XClass *cls = class_actual(actual, where);
        pre->held = const_cast<XClass *>(cls);
        pre->s2 = cls->def->identity;
        return pre;
      }
      case PK::Object:
      case PK::ObjectSet: {
        Denoted object = object_actual(held.kind, held.cls, actual, where).held;
        if (object.object) pre->held = object.object;
        else pre->held = object.set;
        pre->s2 = content_of(object);
        return pre;
      }
    }
    return pre;
  }

  // `Name{actual,...}`, what an instance of a template is, by what its dummies are bound to.
  S instance_key(const LNode *tmpl, const Bindings &bindings) {
    S key = cat(m_, {tmpl->s, "{"});
    for (std::size_t k = 0; k < bindings.size(); ++k) {
      if (k) key += ",";
      key += bindings.val(k)->key;
    }
    key += "}";
    return key;
  }
  // `_lower_instance`: an instance memoised under its structural key; a template naming itself with the same
  // actuals is a recursive type, a lazy reference to the instance being built.
  const Ty *lower_instance(const LNode *tmpl, Bindings *bindings, std::string_view label) {
    S key = cat(m_, {node->s, ".", instance_key(tmpl, *bindings)});
    if (Ty **built = instances_.find(key)) return *built;
    S shown = cat(m_, {tmpl->s, "{...}"});
    if (instances_in_progress_.has(key)) return forward(key, &instances_, shown);
    if (instances_in_progress_.count() >= kMaxInstanceDepth)
      refuse(cat(m_, {label, ": instantiating ", tmpl->s, " nests 64 templates deep; a template whose recursive "
                             "reference changes its own actuals denotes an infinite family of types (X.683 9.7)"}));
    const LNode *substituted = substitute(tmpl->c1->c1, bindings);
    struct Body {
      ~Body() { of.set(key, nullptr); }
      OMap<const LNode *> &of;
      const S &key;
    };
    instance_bodies_.set(key, substituted);
    Body body{instance_bodies_, key};
    const Ty *built = entered(key, shown, instances_in_progress_,
                              [&] { return type(substituted, cat(m_, {label, "[", tmpl->s, "]"})); });
    instances_.set(key, const_cast<Ty *>(built));
    return built;
  }

  // `_object_instance`: the object or object set a parameterized reference denotes (X.683 9.2, 9.7).
  Denoted object_instance(const LNode *ref, std::string_view label) {
    TemplateRef t = template_(ref, label);
    check_arity(t.assignment, ref, label);
    const LNode *body = t.assignment->c1;
    if (!body || (body->k != A::ObjectSetAssignment && body->k != A::ObjectAssignment))
      refuse(cat(m_, {label, ": ", ref->s, " is a parameterized ", py_type_name(body),
                      ", used where an object or object set is required (X.683 9.2)"}));
    return t.owner->object_instance_bound(t.assignment, bound(t, ref, label), label);
  }
  Denoted object_instance_bound(const LNode *tmpl, Bindings *bindings, std::string_view label) {
    S name = synthetic(tmpl->s, instance_key(tmpl, *bindings));
    if (XObject **read = read_objects_.find(name)) return {*read, nullptr};
    if (XSet **read = read_sets_.find(name)) return {nullptr, *read};
    const LNode *body = substitute(tmpl->c1, bindings);
    const XClass *cls = class_of(body->s2, label);
    if (body->k == A::ObjectAssignment) {
      XObject *obj = once(name, cat(m_, {"object ", tmpl->s}), "11.2", true,
                          [&] { return object_of(body->c1, cls, tmpl->s, label); });
      read_objects_.set(name, obj);
      return {obj, nullptr};
    }
    XSet *held = once(name, cat(m_, {"object set ", tmpl->s}), "12.2", true,
                      [&] { return objects_of(body->c1, cls, tmpl->s, label); });
    read_sets_.set(name, held);
    return {nullptr, held};
  }

  // `_synthetic`: a content-addressed name for something written in place: a lexable reference, for it may be read again
  // inside a braced actual, that no assignment of the module can share.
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

  // `_reparse`: a braced actual read in the production its dummy names (X.683 9.6), an object in braces in the syntax of
  // its class, or what a constraint writes in place and only its type can read: another type, or a REAL's value, range or
  // components. The `scope` of each is what the dummies in it stand for.
  template <class Read>
  std::invoke_result_t<Read, Parser &> reread(std::string_view raw, std::string_view label, std::string_view production,
                                              Read &&read) {
    struct Held : Obj {
      Held(V<Tok> tokens, std::string_view source, Mem *m) : p(std::move(tokens), source, m, false) {}
      Parser p;
    };
    V<char32_t> cps(m_);
    S source = cat(m_, {label, "<actual>"});
    decode_utf8(reinterpret_cast<const unsigned char *>(raw.data()), raw.size(), cps);
    Lexer lex(cps, source, m_);
    Parser &parser = run_.pool.make<Held>(lex.tokens(), source, m_)->p;
    try {
      auto out = read(parser);
      if (parser.cur().kind != K::End)
        refuse(cat(m_, {label, ": ", repr_of(raw, m_), " has text after the ", production}));
      return out;
    } catch (const Syntax &exc) {
      refuse(cat(m_, {label, ": ", repr_of(raw, m_), " is not ", production[0] == 'o' ? "an " : "a ", production, ": ",
                      exc.message}));
    }
  }
  const LNode *scoped(const LNode *x, const Scope *scope) { return scope ? substitute(x, dummies(scope)) : x; }
  const LNode *reparse_object_set(std::string_view raw, std::string_view label, const Scope *scope) {
    const Node *spec = reread(raw, label, "object-set", [](Parser &p) { return p.reparse_object_set(); });
    return scoped(from_node(spec, run_.pool), scope);
  }
  void reparse_object(std::string_view raw, std::string_view label, const Scope *scope, const ClassInfo &cls,
                      V<LNode *> &out) {
    V<Node *> settings(m_);
    reread(raw, label, "object", [&](Parser &p) {
      p.reparse_object(cls, settings);
      return 0;
    });
    for (const Node *s : settings) out.push_back(const_cast<LNode *>(scoped(from_node(s, run_.pool), scope)));
  }
  const LNode *reparse_value(std::string_view raw, std::string_view label, const Scope *scope) {
    return scoped(from_node(reparse_notation(raw, label, "value", &Parser::parse_value), run_.pool), scope);
  }
  const LNode *reparse_type(std::string_view raw, std::string_view label, const Scope *scope) {
    return scoped(from_node(reparse_notation(raw, label, "type", &Parser::parse_type), run_.pool), scope);
  }
  const Node *reparse_notation(std::string_view raw, std::string_view label, const char *production,
                               Node *(Parser::*read)()) {
    return reread(raw, label, production, [&](Parser &p) { return (p.*read)(); });
  }

  // `_encoded_by` (X.682 11.2): the ENCODED BY value, which shall be an OBJECT IDENTIFIER.
  bool encoded_by(const LNode *x, std::string_view label, V<S> &arcs) {
    if (!x) return false;
    if (x->k == A::OidValue) {
      oid(x->l1, label, arcs);
      return true;
    }
    if (x->k == A::BracedValue && x->p2 && !x->l2.empty()) {
      oid(x->l2, label, arcs);
      return true;
    }
    refuse(cat(m_, {label, ": ENCODED BY takes an object identifier value (X.682 11.2)"}));
  }

  // `_builtin`: a built-in type by its X.680 keyword (Table 1).
  const Ty *builtin(const LNode *x, std::string_view label) {
    int universal = universal_of(x->s);
    if (universal < 0) refuse(cat(m_, {label, ": unknown built-in type ", repr_of(x->s, m_)}));
    V<NamedNum> named(m_), added(m_);
    numbered(x, label, named, added);
    check_named(x->s, named, added, label);
    for (const Ty *pdv : {run_.external, run_.embedded_pdv, run_.character_string})
      if (pdv->name == x->s) return copy_ty(pdv, run_.pool);  // the SEQUENCE that encodes each
    Ty *t = run_.pool.make<Ty>(TK::Primitive, m_);
    t->universal = universal;
    t->name = x->s;
    if (universal == 10) {  // ENUMERATED carries its enumeration (X.691 14.1)
      t->has_enum = true;
      t->enumeration = std::move(named);
      t->enum_extensible = x->f1 || node->f1;  // or EXTENSIBILITY IMPLIED (X.680 13.4)
      t->has_enum_ext = !added.empty();
      t->enum_extension = std::move(added);
    } else {
      t->numbers = std::move(named);
    }
    return t;
  }
  // `_numbered`: the names a type lists, each with its number: the value a DefinedValue names (X.680 19.1, 20.1, 22.1),
  // and one for each enumeration item written without (20.3, 20.6), which waits for those.
  void numbered(const LNode *x, std::string_view label, V<NamedNum> &named, V<NamedNum> &added) {
    bool all = true;
    for (const V<LNode *> *l : {&x->l1, &x->l2})
      for (const LNode *n : *l) all = all && n->hn && !n->c2;
    std::string_view clause = x->s == "INTEGER" ? "19.4" : x->s == "ENUMERATED" ? "20.1" : "22.3";
    for (auto [from, to] : {std::pair{&x->l1, &named}, std::pair{&x->l2, &added}})
      for (const LNode *n : *from)
        to->push_back(NamedNum{S(n->s, m_), all               ? S(n->n, m_)
                                            : n->hn || n->c2 ? number(n->c2, n->n, label, clause, x->s != "BIT STRING")
                                                             : S(m_)});
    if (all || x->s != "ENUMERATED") return;
    V<S *> root(m_), additions(m_);
    for (NamedNum &n : named) root.push_back(&n.number);
    for (NamedNum &n : added) additions.push_back(&n.number);
    numbered_items(root, additions, m_);
  }
  // `_check_named`: the identifiers of a type's named numbers, items or named bits are distinct and so are their
  // numbers (X.680 19, 20, 22), and an enumeration's additions ascend (X.691 14.1).
  void check_named(std::string_view kind, const V<NamedNum> &named, const V<NamedNum> &added, std::string_view label) {
    const char *clause = kind == "INTEGER" ? "19" : kind == "ENUMERATED" ? "20" : "22";
    std::pmr::unordered_map<std::string_view, const NamedNum *> by_name(m_), by_number(m_);
    for (const V<NamedNum> *l : {&named, &added})
      for (const NamedNum &n : *l) {
        if (!by_name.emplace(n.name, &n).second)
          refuse(cat(m_, {label, ": ", kind, " names ", repr_of(n.name, m_), " twice (X.680 ", clause, ")"}));
        auto held = by_number.emplace(n.number, &n);
        if (!held.second)
          refuse(cat(m_, {label, ": ", kind, " gives ", repr_of(held.first->second->name, m_), " and ",
                          repr_of(n.name, m_), " the one value ", n.number, " (X.680 ", clause, ")"}));
      }
    for (std::size_t k = 1; k < added.size(); ++k) {
      const NamedNum &before = added[k - 1], &n = added[k];
      if (big_cmp(n.number, before.number) < 0)
        refuse(cat(m_, {label, ": ENUMERATED's addition ", repr_of(n.name, m_), " has the value ", n.number,
                        ", below the ", before.number, " of ", repr_of(before.name, m_),
                        " before it (X.680 20, X.691 14.1)"}));
    }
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
  // automatic tags decided on the list as written (25.3), COMPONENTS OF expanded (25.5). Returns `extensible`, and
  // in `trailing` how many root components come after a second marker.
  bool components(const V<LNode *> &given, std::string_view label, A of, V<Comp *> &out, long *trailing = nullptr) {
    bool automatic = automatic_tags(given, label, of), including = false;
    for (const LNode *n : unbracketed(given, m_)) including = including || n->k == A::ComponentsOf;
    V<const LNode *> nodes(given.begin(), given.end(), m_);
    V<IncKey> included(m_);
    if (including) {
      V<IncKey> via(including_.begin(), including_.end(), m_);
      V<const LNode *> expanded(m_);
      components_of(nodes, of, label, via, included, expanded);
      nodes = std::move(expanded);
    }
    // `_component_entries`, the expansions it holds marked for its duration
    including_.insert(including_.end(), included.begin(), included.end());
    struct Unmark {
      V<IncKey> &stack;
      std::size_t n;
      ~Unmark() { stack.resize(stack.size() - n); }
    } unmark{including_, included.size()};
    bool choice = of == A::ChoiceType;
    std::pmr::unordered_map<std::string_view, bool> names(m_);
    for (const LNode *item : unbracketed(nodes, m_))
      if (item->k == A::ComponentNode && !names.emplace(item->s, true).second)
        refuse(cat(m_, {label, ": ", repr_of(item->s, m_), " names two ",
                        choice ? "alternatives (X.680 29.10)" : "components (X.680 25.14)"}));
    // X.680 25.10: automatic tags number the root first, what follows a second marker with it, and the additions after
    // all of it, a bracket's members each on its own, so that a later version's addition gives no component a new tag.
    long root_tag = 0, added_tag = 0, after = 0;
    for (const LNode *n : root_items(nodes, m_)) added_tag += n->k == A::ComponentNode;
    V<const LNode *> written(m_);  // what each entry of `out` was built from
    int markers = 0;
    for (const LNode *item : nodes) {
      if (item->k == A::ExtensionMarker) {
        ++markers;
        continue;
      }
      bool bracket = item->k == A::ExtensionGroup;
      V<const LNode *> members(m_);
      if (bracket) members.assign(item->l1.begin(), item->l1.end());
      else members.push_back(item);
      S place = big_of(static_cast<long>(out.size()), m_);
      S within = bracket ? cat(m_, {label, ".group", place}) : S(label, m_);
      V<Comp *> made(m_);
      for (const LNode *member : members) {
        S where = cat(m_, {within, ".", member->s});
        // Automatic: over the type as it is written or included, a tag of its own and all. Otherwise a type ASSIGNED a
        // tag carries it itself, and a tag of the component's own is one more layer.
        Peeled p{member->c1, true, S(m_), 0, CONTEXT, nullptr};
        if (automatic) p.number = big_of(markers == 1 ? added_tag++ : root_tag++, m_);
        else p = peel(member->c1, where);
        Comp *c = run_.pool.make<Comp>(m_);
        c->name = member->s;
        c->type = type(p.inner, where);
        c->ex = explicit_(p.mode, c->type, p.inner);
        c->has_tag = p.tagged;
        if (p.tagged) {
          c->tag = p.number;
          c->tag_class = p.cls;
        }
        c->optional = member->f1;
        c->extension = markers == 1 && (choice || !bracket);
        c->has_default = member->f2;
        c->def = member->f2 ? value(member->c2, c->type, where) : nullptr;
        made.push_back(c);
      }
      if (bracket && !choice) {
        // An addition of its own: one open type to PER and OER, which hold its members as a SEQUENCE (X.691 19.9,
        // X.696 16.5). A CHOICE's is only a way to write them (X.691 23.8 NOTE): each is an alternative.
        bind_governing(made, members);
        Ty *held = run_.pool.make<Ty>(TK::Sequence, m_);
        held->comps.assign(made.begin(), made.end());
        held->name = cat(m_, {label, ".group"});
        Comp *g = run_.pool.make<Comp>(m_);
        g->name = cat(m_, {"[[", place, "]]"});
        g->type = held;
        g->extension = true;
        g->optional = true;
        g->has_group = true;
        g->group.assign(made.begin(), made.end());
        out.push_back(g);
        written.push_back(item);
      } else {
        out.insert(out.end(), made.begin(), made.end());
        written.insert(written.end(), members.begin(), members.end());
      }
      after += markers == 2;
    }
    bind_governing(out, written);
    if (trailing) *trailing = after;
    return markers > 0 || node->f1;
  }

  // `_bind_governing` (X.682 10.15): each table-constrained open type's governing COLUMNS.
  template <class Entries> void bind_governing(V<Comp *> &built, const Entries &entries) {
    OMap<std::string_view> fields(run_.pool);
    for (const LNode *item : entries) {
      if (item->k != A::ComponentNode) continue;  // a version bracket
      const LNode *n = beneath(item->c1);
      if (n && n->k == A::OpenTypeNode && n->h3 && !n->s3.empty()) fields.set(item->s, std::string_view(n->s3));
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
        if (auto held = shared_->sets.find(kind->table); held != shared_->sets.end()) {
          V<std::string_view> wanted(m_);
          wanted.push_back(kind->field);
          if (kind->has_value_field) wanted.push_back(kind->value_field);
          for (const S &column : columns) wanted.push_back(column);
          t->table = spread(held->second, wanted);
        }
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

  // `_components_of` (X.680 25.5, 27.2): each `COMPONENTS OF Type` replaced by the components the referenced type writes
  // in its extension ROOT -- before the first `...` and after the second, never an addition, a version bracket or a
  // marker -- in order, nested inclusions expanded in the referenced type's own module, and as they are written:
  // automatic tagging of that type is not theirs (25.10 NOTE 3). `via` is the expansions this one is inside of,
  // `included` collects every expansion made, both as (owner, body).
  void components_of(const V<const LNode *> &nodes, A of, std::string_view label, const V<IncKey> &via,
                     V<IncKey> &included, V<const LNode *> &out) {
    for (const LNode *n : nodes) {
      if (n->k == A::ExtensionGroup) {
        V<const LNode *> held(n->l1.begin(), n->l1.end(), m_), members(m_);
        components_of(held, of, label, via, included, members);
        LNode *bracket = copy_node(n, run_.pool);
        bracket->l1.clear();
        for (const LNode *member : members) bracket->l1.push_back(const_cast<LNode *>(member));
        n = bracket;
      }
      if (n->k != A::ComponentsOf) {
        out.push_back(n);
        continue;
      }
      Referenced r = referenced_body(n->c1, label, "a SEQUENCE or SET", nullptr);
      bool sequence = of == A::SequenceType;
      if (r.body->k != of)
        refuse(cat(m_, {label, ": COMPONENTS OF ", r.name, " needs a ", sequence ? "SEQUENCE" : "SET",
                        " type (X.680 ", sequence ? "25.5" : "27.2", ")"}));
      bool any = !sequence;
      for (const LNode *item : unbracketed(r.body->l1, m_))
        any = any || item->k == A::ComponentNode || item->k == A::ComponentsOf;
      if (!any) refuse(cat(m_, {label, ": COMPONENTS OF ", r.name, " has no component to include (X.680 25.5)"}));
      IncKey key{r.owner, r.body};
      for (const IncKey &k : via)
        if (k.owner == key.owner && k.body == key.body)
          refuse(cat(m_, {label, ": COMPONENTS OF ", r.name, " includes itself"}));
      included.push_back(key);
      V<IncKey> next(via.begin(), via.end(), m_);
      next.push_back(key);
      V<const LNode *> spliced(m_);
      S where = cat(m_, {label, ".", r.name});
      r.owner->components_of(root_items(r.body->l1, m_), of, where, next, included, spliced);
      for (const LNode *item : spliced)
        out.push_back(r.owner != this && item->k == A::ComponentNode ? r.owner->pre_lowered_component(item, where)
                                                                     : item);
    }
  }

  // `_selection` (X.680 30): `alt < Choice`, the alternative's type as the CHOICE writes it: a tag written on the
  // alternative included, an automatic tag (a transformation of the CHOICE, not of the alternative's type) not.
  const Ty *selection(const LNode *x, std::string_view label) {
    Referenced r = referenced_body(x->c1, label, "a CHOICE", nullptr);
    if (r.body->k != A::ChoiceType)
      refuse(cat(m_, {label, ": ", x->s, " < ", r.name, " needs a CHOICE type (X.680 30.2)"}));
    for (const SelKey &k : selecting_)
      if (k.owner == r.owner && k.choice == r.name && k.alt == x->s)
        refuse(cat(m_, {label, ": ", x->s, " < ", r.name, " selects itself (X.680 30)"}));
    for (const LNode *item : unbracketed(r.body->l1, m_))
      if (item->k == A::ComponentNode && item->s == x->s) {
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
    x = beneath(x);
    if (x && (x->k == A::SequenceType || x->k == A::SetType || x->k == A::ChoiceType))
      return Referenced{x, this, S("(inline)", m_)};
    if (!x || x->k != A::TypeRef) refuse(cat(m_, {label, ": ", what, " type is needed here"}));
    Lowerer *owner = this;
    S name(x->s, m_);
    const LNode *body = nullptr;
    if ((!x->h2 || x->s2 == node->s) && assignments.has(name)) {
      body = *assignments.find(name);
    } else {
      Found found = elsewhere(reference(x), A::TypeAssignment);
      if (!found.first)
        refuse(cat(m_, {label, ": ", what, " type is needed here, and no type ", reference(x), " is visible"}));
      body = found.first->c1;
      owner = found.second;
    }
    body = beneath(body);
    if (body && body->k == A::TypeRef) {  // `B ::= A`: followed, in the module that wrote it
      V<IncKey> next(m_);
      if (seen)
        for (const IncKey &k : *seen) {
          if (k.owner == owner && *k.name == name)
            refuse(cat(m_, {label, ": ", name, " is defined only as a reference to itself, so it is not ", what,
                            " type"}));
          next.push_back(k);
        }
      next.push_back(IncKey{owner, nullptr, &run_.pool.make<KeyText>(name, m_)->text});
      return owner->referenced_body(body, label, what, &next);
    }
    if (!body) refuse(cat(m_, {label, ": ", what, " type is needed here"}));
    return Referenced{body, owner, std::move(name)};
  }

  // `_pre_lowered_component`: a component this module wrote, lowered here for a list another module includes it in.
  const LNode *pre_lowered_component(const LNode *item, std::string_view label) {
    S where = cat(m_, {label, ".", item->s});
    Peeled p = peel(item->c1, where);
    const Ty *built = type(p.inner, where);
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = PK::Type;
    pre->ty = const_cast<Ty *>(built);
    pre->s2 = cat(m_, {node->s, ":", where});
    if (p.tagged) {
      pre->has_tag = true;
      pre->tag_cls = p.cls;
      pre->tag_num = p.number;
      pre->tag_explicit = explicit_(p.mode, built, p.inner);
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

  // `_automatic_tags` (X.680 25.3, 29.2): whether automatic tagging numbers this list's components. It does in a module
  // of AUTOMATIC TAGS when none of them is written with a tag, a bracket's members included; what COMPONENTS OF brings in
  // has no say (25.4). An addition with a tag would take the numbers of a root written without one, so it is refused
  // (25.9, 29.4).
  bool automatic_tags(const V<LNode *> &nodes, std::string_view label, A of) {
    if (node->s2 != "AUTOMATIC") return false;
    auto written_with_a_tag = [&](const LNode *item) {
      return item->k == A::ComponentNode && peel_tag(item->c1, run_.pool).tagged;
    };
    bool root = false;
    for (const LNode *item : root_items(nodes, m_)) {
      root = root || item->k == A::ComponentNode;
      if (written_with_a_tag(item)) return false;
    }
    for (const LNode *item : unbracketed(nodes, m_)) {
      if (!written_with_a_tag(item)) continue;
      if (!root) return false;
      refuse(cat(m_, {label, ": extension addition ", repr_of(item->s, m_),
                      " has a tag, and automatic tagging numbers the root, which has none (X.680 ",
                      of == A::ChoiceType ? "29.4" : "25.9", ")"}));
    }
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
    const LNode *definition = fwd->definition;  // of a type of a class's field, or of an object's (`fixed_type`, `cell_of`)
    const void *owner = definition ? static_cast<const void *>(fwd->registry) : this;
    for (const SeenKey &s : seen)
      if (s.owner == owner && s.kind == 0 && s.name == fwd->target) return false;
    if (definition) {
    } else if (fwd->registry == &instances_) {
      if (const LNode *const *b = instance_bodies_.find(fwd->target)) definition = *b;
    } else if (const LNode *const *a = assignments.find(fwd->target)) {
      definition = *a;
    }
    V<SeenKey> next(m_);
    for (const SeenKey &s : seen) next.push_back(s);
    next.push_back(SeenKey{owner, 0, std::string_view(fwd->target)});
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
      if (x->k == A::Constrained || x->k == A::DummyType) {
        x = x->c1;
      } else if (x->k == A::Tagged) {
        return false;
      } else if (x->k == A::ChoiceType) {
        return true;
      } else if (x->k == A::OpenTypeNode || x->k == A::ObjectFieldRef) {
        std::pair<const LNode *, Lowerer *> home{nullptr, nullptr};
        try {
          home = written_as(x, *dummies);
        } catch (const SemErr &) {
          return false;  // refused where the reference itself is lowered
        }
        if (!home.first) return true;
        for (const SeenKey &s : seen)
          if (s.owner == home.first && s.kind == 2) return false;
        seen.push_back(SeenKey{home.first, 2, std::string_view()});
        return home.second->reads_as_choice_or_open(home.first, none, seen);
      } else if (x->k == A::PreLowered) {
        if (x->pk != PK::Type || x->has_tag) return false;
        return built_choice_or_open(x->ty, seen);
      } else if (x->k == A::Name || x->k == A::TypeRef) {
        bool has_module = x->k == A::TypeRef && x->h2;
        if (!has_module)
          if (const Dummy *d = dummy_named(*dummies, x->s))
            return d->lowerer->reads_as_choice_or_open(d->actual, *d->outer, seen);
        bool own = !has_module || x->s2 == node->s;
        if (own)
          if (Ty **t = types.find(x->s)) return built_choice_or_open(*t, seen);
        if (!own || !assignments.has(x->s)) {
          const Ty *found = own ? imported_type(x->s) : named_type(x);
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
  // What a template's dummy `name` stands for, nullptr for no dummy; the latest where two parameters have one name.
  static const Dummy *dummy_named(const Dummies &dummies, std::string_view name) {
    for (std::size_t k = dummies.size(); k-- > 0;)
      if (dummies[k].param == name) return &dummies[k];
    return nullptr;
  }
  // `_written_as`: the type a reference to a field denotes, as it is written in the class or in the object that gives it,
  // and the lowerer that reads it there; no type for an open type (X.681 14, 15).
  std::pair<const LNode *, Lowerer *> written_as(const LNode *x, const Dummies &dummies) {
    constexpr std::string_view what = "X.680 31.2.7";
    if (x->k == A::OpenTypeNode) {
      if (!x->h2) return {nullptr, this};
      Lowerer *lowerer = this;
      S name(x->s2, m_);
      const Dummies *given = &dummies;
      while (const Dummy *d = dummy_named(*given, name)) {
        if (!is_reference(d->actual))
          refuse(cat(m_, {what, ": an actual written in place is read when it is bound"}));
        lowerer = d->lowerer;
        name = reference(d->actual);
        given = d->outer;
      }
      if (const XClass *cls = lowerer->class_named(name)) {
        Reached reached = lowerer->reached_field(cls, x->s3, what);
        return {reached.field->c1, reached.cls->def->home};
      }
      LNode *from = lnode(A::ObjectFieldRef, run_.pool);
      from->s = name;
      for (std::string_view link : links_of(x->s3, m_)) from->ss.push_back(S(link, m_));
      return lowerer->written_as(from, Dummies(m_));
    }
    XColumn column = column_of(x, what, {"a type", "a value set"});
    if (column.field->s2 != "type") return {column.field->c1, column.cls->def->home};
    for (const XObject *obj : column.objects)
      if (const XObject::Setting *held = obj->settings.find(column.field->s); held && held->owner)
        return {held->node, held->owner};
    none_there(column, what);
  }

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
      if (!tagged->tags_checked) deferred_tags_.push_back(tagged);
    }
    return tagged;
  }

  // `_followed`: the type a recursive reference names, once that is built, under the tags the reference was given; any
  // other type itself.
  const Ty *followed(const Ty *built) {
    if (!built || built->k != TK::Forward || known(built, m_)->k == TK::Forward) return built;
    const Ty *target = followed(resolved(built, m_));
    for (std::size_t k = built->tags.size(); k-- > 0;)
      target = with_tag(target, built->tags[k].cls, built->tags[k].number, built->tags[k].ex);
    return target;
  }

  // `_explicit` (X.680 31.2.7, 31.2.9): whether a tag written with `mode` over `x`, the type `built`, is EXPLICIT. Over a
  // CHOICE or an open type without a tag it is, whatever the module's default, and over a dummy reference, which may
  // stand for one.
  bool explicit_(int mode, const Ty *built, const LNode *x) {
    if (mode == 2) return true;
    bool dummy = is_dummy(x);
    bool untagged = dummy || needs_explicit_tag(built);
    if (mode == 0) return untagged || node->s2 == "EXPLICIT";
    if (untagged)
      refuse(cat(m_, {"IMPLICIT cannot tag ", dummy ? "a dummy reference" : "a CHOICE or an open type",
                      ": an implicit tag replaces the base tag and ",
                      dummy ? "it may stand for a type without one" : "neither has one", " (X.680 31.2.9)"}));
    return false;
  }

  // --- values ------------------------------------------------------------------------------------------------------

  Val *mkval(VK k) { return run_.pool.make<Val>(k, m_); }

  // `value`: a parsed value as the object the encoder model expects, one `built` has.
  const Val *value(const LNode *x, const Ty *built, std::string_view label) {
    Deep deep(run_.depth);
    built = known(built, m_);
    const Val *v = value_as(x, built, label);
    S problem = misfit(built, v, m_);
    if (!problem.empty()) refuse(cat(m_, {label, ": ", problem}));
    return v;
  }
  // `_value`: `built` is what `known` answers.
  const Val *value_as(const LNode *x, const Ty *built, std::string_view label) {
    if (x && x->k == A::PreLowered) {
      if (x->pk != PK::Value)
        refuse(cat(m_, {label, ": a ", pk_name(x->pk), " actual is used where a value is required"}));
      return x->val;
    }
    if (pdv_name(built) == "EXTERNAL" && !(x && x->k == A::RefValue))
      refuse(cat(m_, {label, ": a value of EXTERNAL is written as X.680 37.5's associated type, not the SEQUENCE that "
                             "encodes it (X.690 8.18.1), and this compiler does not read one"}));
    if (x && x->k == A::BracedActual) return value_as(reparse_value(x->s, label, x->scope), built, label);
    int universal = built && built->k == TK::Primitive ? built->universal : -1;
    if (x && x->k == A::IntValue) {
      if (universal == 9) return real(x->n, built, label);
      if (universal == 10)
        refuse(cat(m_, {label, ": a value of ", built->name, " is one of its identifiers, not the number ", x->n,
                        " (X.680 20)"}));
      Val *v = mkval(VK::Int);
      v->s = x->n;
      return v;
    }
    if (x && x->k == A::RealNumber) return real(x->s, built, label);
    if (x && x->k == A::SpecialReal) {
      Val *v = mkval(VK::Real);
      v->s = std::string_view(x->s == "PLUS-INFINITY" ? "inf" : x->s == "MINUS-INFINITY" ? "-inf" : "nan");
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
    if (x && x->k == A::NullValue) {
      if (!built || built->k != TK::OpenType) return run_.null;
      // `parameters NULL` of X.208's ANY (RFC 3370): the one value that names its type, held as every open type's
      // value is, by its encoding
      Val *v = mkval(VK::Bytes);
      v->s.assign("\x05\0", 2);
      return v;
    }
    if (x && x->k == A::BitsValue) {
      if (built && built->k == TK::OpenType)
        refuse(cat(m_, {label, ": a bstring or hstring is not a value of ", built->name,
                        ", which is `Type : Value` (X.681 14.6)"}));
      Val *v = mkval(universal == 3 ? VK::BitStr : VK::Bytes);
      v->s = x->s;
      if (universal != 3) return v;
      v->unused = static_cast<int>(static_cast<long>(x->s.size()) * 8 - x->bits);  // its length is in bits
      return settled(built, v, label);
    }
    if (x && x->k == A::OidValue) {
      Val *v = mkval(VK::Oid);
      oid(x->l1, label, v->arcs);
      return v;
    }
    if (x && x->k == A::BracedValue) return braced(x, built, label);
    if (x && x->k == A::RefValue) return named_value(x->s, built, label);
    if (x && x->k == A::ChoiceValue) return choice_value(x, built, label);
    if (x && x->k == A::OpenTypeValue) return open_type_value(x, built, label);
    if (x && x->k == A::FieldValue) return field_value(x, built, label);
    if (x && x->k == A::ContainingValue)
      refuse(cat(m_, {label, ": a CONTAINING value is what an encoding of the value in it holds, which depends on the "
                             "rules in use (X.680 22.9, 23.3), and this compiler does not write one"}));
    refuse(cat(m_, {label, ": unsupported value ", py_type_name(x)}));
  }
  // What `make` answers, the model's refusal the value's own.
  template <class F>
  auto held_to(std::string_view label, F make) {
    try {
      return make();
    } catch (const Crash &c) {
      if (!is_asn1_error(c)) throw;
      refuse(cat(m_, {label, ": ", c.message}));
    }
  }
  // `_real` (X.680 21.8): the base-10 value a realnumber writes, or, of a REAL held to base 2, the nearest of base 2.
  const Val *real(std::string_view text, const Ty *built, std::string_view label) {
    Val *v = mkval(VK::Real);
    v->s = held_to(label, [&] {
      return built && real_bases(built->constraint, run_.pool) == 1 ? binary64(text, m_) : base10_value(text, m_);
    });
    return v;
  }
  // `_settled`: the value that stands for every one that differs from it in trailing 0 bits alone (X.680 22.7).
  const Val *settled(const Ty *built, const Val *bits, std::string_view label) {
    return held_to(label, [&] { return settled_bits(built, bits, run_.pool); });
  }

  // `_choice_value` (X.680 29.11): the (alternative, value) pair a CHOICE encodes.
  const Val *choice_value(const LNode *x, const Ty *built, std::string_view label) {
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
  // `_open_type_value` (X.681 14.6): `Type : Value`, the complete encoding of the value.
  const Val *open_type_value(const LNode *x, const Ty *built, std::string_view label) {
    if (built && built->k != TK::OpenType && built->k != TK::Forward)
      refuse(cat(m_, {label, ": `Type : Value` is a value of an open type, not of ", built->name, " (X.681 14.6)"}));
    const Ty *contained = type(x->c1, cat(m_, {label, " (open type value)"}));
    const Val *v = value(x->c2, contained, label);
    try {
      return der_encode_value(contained, v, run_);
    } catch (const Crash &c) {
      if (!is_asn1_error(c)) throw;
      refuse(cat(m_, {label, ": the open type value does not encode: ", c.message}));
    }
  }

  // `_braced`: a `{ ... }` value resolved against the type that governs it.
  const Val *braced(const LNode *x, const Ty *built, std::string_view label) {
    if (built && (built->k == TK::SequenceOf || built->k == TK::SetOf)) {
      V<const LNode *> items(x->l1.begin(), x->l1.end(), m_);
      bool listed = x->p1;
      if (!built->identifier.empty() && !(x->p1 && x->l1.empty())) {  // X.680 26.12: each item with its name
        listed = x->p3;
        items.clear();
        for (const LNode *named : x->l3) {
          listed = listed && named->s == built->identifier;
          items.push_back(named->c1);
        }
        if (!listed)
          refuse(cat(m_, {label, ": ", built->name, " needs a value { ", built->identifier, " value, ... } (X.680 26.12)"}));
      }
      if (!listed) refuse(cat(m_, {label, ": ", built->name, " needs a value list, { value, ... } (X.680 26.11)"}));
      Val *list = mkval(VK::List);
      for (const LNode *v : items) list->items.push_back(const_cast<Val *>(value(v, built->element, label)));
      return list;
    }
    if (built && built->k == TK::Primitive && (built->universal == 6 || built->universal == 13)) {
      if (!x->p2)
        refuse(cat(m_, {label, ": ", built->name,
                        " needs object identifier arcs, but the braced value is a comma-separated value list"}));
      bool relative = built->universal == 13;
      Val *v = mkval(relative ? VK::RelOid : VK::Oid);
      oid(x->l2, label, v->arcs, relative);
      return v;
    }
    if (built && (built->k == TK::Sequence || built->k == TK::Set)) return component_values(x, built, label);
    if (built && built->k == TK::Primitive && built->universal == 3) return named_bits(x, built, label);
    if (built && built->k == TK::Primitive && is_restricted_string(built->universal))
      return characters(x, built, label);
    if (built && built->k == TK::Primitive && built->universal == 9) return real_sequence(x, label);
    if (x->p1 && x->l1.empty()) return mkval(VK::Dict);  // `{}` against a constructed type with no element
    refuse(cat(m_, {label, ": a braced value needs a SEQUENCE OF / SET OF or OBJECT IDENTIFIER type, not ",
                    ty_name(built, m_)}));
  }

  // `_real_sequence`: X.680 21.5's associated type, the one notation that says which base a value has.
  const Val *real_sequence(const LNode *x, std::string_view label) {
    constexpr std::string_view names[] = {"mantissa", "base", "exponent"};
    bool written = x->p3 && x->l3.size() == 3;
    for (std::size_t k = 0; written && k < 3; ++k) written = x->l3[k]->s == names[k];
    if (!written) refuse(cat(m_, {label, ": a REAL in braces is {mantissa M, base B, exponent E} (X.680 21.5)"}));
    std::string_view parts[3];
    for (std::size_t k = 0; k < 3; ++k)
      parts[k] = value(x->l3[k]->c1, run_.integer, cat(m_, {label, ".", names[k]}))->s;
    if (parts[0] == "0" || (parts[1] != "2" && parts[1] != "10"))
      refuse(cat(m_, {label, ": a REAL in braces has a mantissa that is not 0 and base 2 or 10 (X.680 21.5), not "
                             "mantissa ",
                      parts[0], " and base ", parts[1]}));
    Val *v = mkval(VK::Real);
    v->s = held_to(label, [&] {
      if (parts[1] == "10") return base10_value(cat(m_, {parts[0], "E", parts[2]}), m_);
      bool negative = parts[0][0] == '-';
      return exact_binary64(negative, parts[0].substr(negative), parts[2], m_);
    });
    return v;
  }

  // `_characters` (X.680 41.8): a character by its cells, or strings, characters and references end to end.
  const Val *characters(const LNode *x, const Ty *built, std::string_view label) {
    std::size_t count = x->p1 ? x->l1.size() : 0, cells = 0;
    for (std::size_t k = 0; k < count; ++k) cells += x->l1[k] && x->l1[k]->k == A::IntValue;
    Val *out = mkval(VK::Str);
    if (cells && cells == count) {
      bool wide = built->universal == 28 || built->universal == 12 || built->universal == 30;
      bool found = (wide || built->universal == 22) && count == (wide ? 4 : 2);
      char32_t code = 0;
      for (std::size_t k = 0; found && k < count; ++k) {
        long long cell = -1;
        found = big_i64(x->l1[k]->n, cell) && cell >= 0 && cell <= (wide ? 255 : k ? 15 : 7);
        code = wide ? code << 8 | static_cast<char32_t>(cell) : code << 4 | static_cast<char32_t>(cell);
      }
      if (!found || code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) {
        S listed(m_);
        for (const LNode *v : x->l1) {
          if (!listed.empty()) listed += ", ";
          listed += v->n;
        }
        refuse(cat(m_, {label, ": {", listed, "} is no character of ", built->name,
                        ": a UniversalString, UTF8String or BMPString one is {group, plane, row, cell} and an "
                        "IA5String one {column, row} (X.680 41.8)"}));
      }
      put_utf8(out->s, code);
      return out;
    }
    bool strings = count && !cells;
    for (std::size_t k = 0; k < count; ++k) {
      if (x->l1[k] && x->l1[k]->k == A::IntValue) continue;
      const Val *part = value(x->l1[k], built, label);
      strings = strings && part->k == VK::Str;
      out->s += part->s;
    }
    if (!strings)
      refuse(cat(m_, {label, ": a character string value in braces lists strings, characters by their cells and value "
                             "references (X.680 41.8)"}));
    return out;
  }

  // `_named_bits`: a BIT STRING value as the named bits that are one, and no more after the last of them than the
  // type's SIZE asks for.
  const Val *named_bits(const LNode *x, const Ty *built, std::string_view label) {
    bool all_refs = x->p1;
    if (x->p1)
      for (const LNode *v : x->l1) all_refs = all_refs && v && v->k == A::RefValue;
    if (!all_refs) refuse(cat(m_, {label, ": a BIT STRING value in braces lists named bits, `{ name, ... }`"}));
    Val *bits = mkval(VK::BitStr);
    long long length = 0;
    for (const LNode *v : x->l1) {
      const S *number = item_value(v->s, built);
      if (!number)
        refuse(cat(m_, {label, ": ", repr_of(v->s, m_), " is no named bit of ", built->name, " (X.680 22)"}));
      long long bit = 0;
      if (!big_i64(*number, bit) || bit >= kMaxNamedBits)
        refuse(cat(m_, {label, ": ", repr_of(v->s, m_), " is bit ", *number,
                        ", and a value of named bits has at most ", big_of(kMaxNamedBits, m_), " here"}));
      if (bit < 0) throw Crash{S("IndexError", m_), S("bytearray index out of range", m_)};
      if (bit >= length) {
        length = bit + 1;
        bits->s.resize(static_cast<std::size_t>((length + 7) / 8), '\0');
      }
      bits->s[static_cast<std::size_t>(bit / 8)] |= static_cast<char>(0x80 >> (bit % 8));
    }
    bits->unused = static_cast<int>(static_cast<long long>(bits->s.size()) * 8 - length);
    return settled(built, bits, label);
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
    S violation = additions_violation(built, out, run_);
    if (!violation.empty()) refuse(cat(m_, {label, ": ", violation}));
    return out;
  }

  // `_value_named`: the value assignment a reference names, with the lowerer of the module that makes it.
  Found value_named(std::string_view name) {
    if (const LNode *a = assigned(node, A::ValueAssignment, name)) return {a, this};
    return elsewhere(name, A::ValueAssignment);
  }

  // `_assigned_value`: the type a value assignment gives its value, and the value read against that type (X.680 16.2), by
  // the names of this module. What is wrong with it is said of it, whatever it is needed for.
  std::pair<const Ty *, const Val *> assigned_value(const LNode *a) {
    S name(a->s, m_);
    if (values_in_progress_.has(name))
      refuse(cat(m_, {"value ", repr_of(name, m_), " is defined in terms of itself (X.680 16.2)"}));
    values_in_progress_.add(name);
    try {
      const Ty *governor = type(a->c1, name);
      const Val *v = value(a->c2, governor, name);
      values_in_progress_.discard(name);
      return {governor, v};
    } catch (...) {
      values_in_progress_.discard(name);
      throw;
    }
  }
  // `_value_of`: the value of `found`, an assignment `value_named` found. It is not read against the type that names it,
  // `wanted`, which has to be one its values map to (X.680 C.6.1).
  const Val *value_of(const Found &found, std::string_view label, const Ty *wanted = nullptr) {
    const auto [governor, v] = asking(found.second, [&] { return found.second->assigned_value(found.first); });
    if (!maps_to(governor, wanted, m_))
      refuse(cat(m_, {label, ": ", repr_of(found.first->s, m_), " is a value of ", known(governor, m_)->name,
                      ", which is none of ", known(wanted, m_)->name, " (X.680 C.6.1)"}));
    return v;
  }

  // `_item_value`: the number `built` gives an identifier -- an ENUMERATED's item, an INTEGER's named number or a BIT
  // STRING's named bit; nullptr where it gives it none.
  static const S *item_value(std::string_view name, const Ty *built) {
    if (!built || built->k != TK::Primitive) return nullptr;
    for (const V<NamedNum> *items : {&built->enumeration, &built->enum_extension, &built->numbers})
      for (const NamedNum &n : *items)
        if (n.name == name) return &n.number;
    return nullptr;
  }

  // `_named_value`: a bare identifier as a value, one the type names or a valuereference.
  const Val *named_value(std::string_view name, const Ty *built, std::string_view label,
                         std::string_view what = "DEFAULT") {
    if (const S *n = item_value(name, built)) {
      Val *v = mkval(VK::Int);
      v->s = *n;
      return v;
    }
    Found found = value_named(name);
    if (found.first) return value_of(found, label, built);
    refuse(cat(m_, {label, ": ", what, " ", repr_of(name, m_), what == "DEFAULT" ? " is" : ", which is",
                    " neither an enumeration item of ", ty_name(built, m_),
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
      if (!e.module.empty()) throw;
      sibling_refused(sib, e.message);
    } catch (const SynErr &e) {
      sibling_refused(sib, e.message);
    }
  }
  static const LNode *mod_node(const ModRef *mr) { return mr->lowered ? mr->lowered->node : mr->sibling->node; }
  static Env *mod_imports(const ModRef *mr) { return mr->lowered ? mr->lowered->imports : mr->sibling->imported; }
  // `_exported_type`: `name` as `module` offers it, its own or one it imports and so re-exports.
  const Ty *exported_type(ModRef *module, std::string_view name, V<const ModRef *> &via) {
    if (!module || std::find(via.begin(), via.end(), module) != via.end() || !exports(mod_node(module), name))
      return nullptr;
    if (types_has(module, name)) return types_get(module, name);
    const LNode *n = mod_node(module);
    V<std::string_view> from = n ? sources(n, name) : V<std::string_view>(m_);
    if (from.size() != 1) return nullptr;  // none, or two: X.680 13 lets a module pass on neither of those
    via.push_back(module);
    Env *env = mod_imports(module);
    ModRef *const *next = env ? env->find(from[0]) : nullptr;
    return exported_type(next ? *next : nullptr, name, via);
  }

  // --- `_substitute`: every dummy reference replaced by what its binding denotes (X.683 9.7) -------------------------

  const LNode *substitute(const LNode *x, Bindings *b) {
    if (!x || x->k == A::Name || x->k == A::PreLowered || x->k == A::Constraint) return x;
    if (x->k == A::TypeRef) {
      Binding *const *bound = x->h2 ? nullptr : b->find(x->s);
      if (!bound) return x;
      LNode *dummy = lnode(A::DummyType, run_.pool);  // no tag written on it is IMPLICIT (X.680 31.2.9)
      dummy->c1 = const_cast<LNode *>(as_type(*bound, x->s));
      return dummy;
    }
    if (x->k == A::RefValue) {
      Binding *const *bound = b->find(x->s);
      return bound ? as_value(*bound, x->s) : x;
    }
    if (x->k == A::OidArc && !x->hn && !x->c2) {
      Binding *const *bound = b->find(x->s);
      if (!bound) return x;
      LNode *arc = lnode(A::OidArc, run_.pool);
      arc->c2 = const_cast<LNode *>(as_value(*bound, x->s));
      return arc;
    }
    if (x->k == A::BracedActual && x->scope) return x;
    LNode *y = copy_node(x, run_.pool);
    switch (x->k) {
      case A::BracedActual:  // text, read where what it is for is known, and the dummies it names with it
        y->scope = named_in(x->s, b);
        return y;
      case A::ParameterizedRef:
        for (LNode *&a : y->l1) a = const_cast<LNode *>(substitute_actual(a, b));
        return y;
      case A::FieldValue:
      case A::ObjectFieldRef:  // `obj.&field` (X.681 15)
        if (!x->c1) y->s = renamed(x->s, b, {PK::Object, PK::ObjectSet});
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        return y;
      case A::SetOperation:
        for (LNode *&part : y->l1) part = const_cast<LNode *>(substitute_element(part, b));
        return y;
      case A::ObjectSetSpec:
        y->c1 = const_cast<LNode *>(substitute_element(x->c1, b));
        y->c2 = const_cast<LNode *>(substitute_element(x->c2, b));
        return y;
      case A::TableConstraint:
        y->s = renamed(x->s, b, {PK::ObjectSet});
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        return y;
      case A::OpenTypeNode:
        if (x->h2) y->s2 = renamed(x->s2, b, {PK::Class, PK::ObjectSet});
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        return y;
      case A::InstanceOf:
        y->s = renamed(x->s, b, {PK::Class});
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        return y;
      case A::Constrained:
        y->c1 = const_cast<LNode *>(substitute(x->c1, b));
        for (LNode *&c : y->l1) c = const_cast<LNode *>(substitute_constraint(c, b));
        return y;
      case A::ObjectSetAssignment:
      case A::ObjectAssignment:
        y->s2 = renamed(x->s2, b, {PK::Class});
        y->c1 = const_cast<LNode *>(substitute_element(x->c1, b));
        return y;
      case A::FieldSetting:
        y->c1 = const_cast<LNode *>(x->c1 && x->c1->k == A::Constraint ? substitute_constraint(x->c1, b)
                                                                      : substitute_element(x->c1, b));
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
    if (a && (a->k == A::Name || (a->k == A::TypeRef && !a->h2))) {
      if (Binding *const *bound = b->find(a->s)) return as_actual(*bound);
      if (a->k == A::Name) return a;
      LNode *n = lnode(A::Name, run_.pool);
      n->s = a->s;
      return n;
    }
    return substitute(a, b);
  }
  // `_renamed`: `name`, or the name of what it stands for where it is a dummy, which is to be one of `kinds`.
  S renamed(std::string_view name, Bindings *b, std::initializer_list<PK> kinds) {
    Binding *const *bound = b->find(name);
    return S(bound ? as_name(*bound, name, kinds) : name, m_);
  }
  // `_substitute_element`: an object or object set where one is written: a reference, or another notation for one.
  const LNode *substitute_element(const LNode *e, Bindings *b) {
    if (!e || e->k != A::Name) return substitute(e, b);
    LNode *n = lnode(A::Name, run_.pool);
    n->s = renamed(e->s, b, {PK::Object, PK::ObjectSet});
    return n;
  }
  // `_substitute_constraint`: a value dummy becomes its value, a value-set dummy its element.
  const LNode *substitute_constraint(const LNode *c, Bindings *b) {
    if (c && (c->k == A::ContentsConstraint || c->k == A::UserConstraint || c->k == A::BracedActual))
      return substitute(c, b);
    if (!c || c->k != A::Constraint) return c;
    auto value_of = [&](const Val *ref, const char *) -> const Val * {
      Binding *const *bound = b->find(ref->s);
      if (!bound) {  // a module value, or an object's: read when the constraint is attached
        const Scope *scope = ref->s.find('&') == S::npos ? nullptr : named_in(ref->s, b);
        if (!scope) return ref;
        Val *read = mkval(VK::Ref);
        read->s = ref->s;
        read->scope = scope;
        return read;
      }
      if ((*bound)->kind != PK::Value)
        refuse(cat(m_, {"dummy ", ref->s, " stands for a ", pk_name((*bound)->kind),
                        ", but the constraint uses it as a value (X.683 9.6)"}));
      return (*bound)->node->val;
    };
    auto subtype_of = [&](const Con *ref, const char *) -> const Con * {
      Binding *const *bound = b->find(ref->name);
      if (!bound || (*bound)->kind == PK::Type) {  // a type written in place may name dummies
        Con *t = run_.pool.make<Con>(CK::TypeRef, m_);
        t->name = ref->name;
        t->scope = named_in(ref->name, b);
        return t;
      }
      if ((*bound)->kind == PK::ValueSet)  // a contained subtype, so without its marker (X.680 52.4)
        return without_extension((*bound)->element, run_.pool);
      refuse(cat(m_, {"dummy ", ref->name, " stands for a ", pk_name((*bound)->kind),
                      ", but the constraint uses it as a contained subtype (X.683 9.6)"}));
    };
    auto unread = [&](const Con *text) -> const Con * {  // read once its type is known, and the dummies it names with it
      Con *n = run_.pool.make<Con>(CK::Unmod, m_);
      n->name = text->name;
      n->taken = text->taken;
      n->open_ended = text->open_ended;
      n->column.assign(text->column.begin(), text->column.end());
      n->scope = named_in(text->name, b);
      return n;
    };
    const Con *r = resolve_refs(c->con, value_of, subtype_of, unread, "value");
    if (r == c->con) return c;
    LNode *n = lnode(A::Constraint, run_.pool);
    n->con = const_cast<Con *>(r);
    return n;
  }
  // The dummies that notation kept as text is read with.
  static Bindings *dummies(const Scope *scope) { return static_cast<Bindings *>(scope->bindings); }
  // `_named_in`: the dummies that notation kept as its `text` names, each with what it stands for, or nullptr. The
  // others are no part of what the text means: a key that held them told a template's reference to itself from the
  // instance it is, as soon as one of its actuals held such a text.
  const Scope *named_in(std::string_view text, Bindings *b) {
    Bindings *named = run_.pool.make<Bindings>(run_.pool);
    V<std::string_view> names(m_);
    for (const Tok &t : lexed(text))
      if (t.kind == K::Ident || t.kind == K::TypeRef)
        if (Binding *const *bound = b->find(t.text); bound && !named->has(t.text)) named->set(t.text, *bound);
    if (!named->size()) return nullptr;
    for (std::size_t k = 0; k < named->size(); ++k) names.push_back(named->key(k));
    std::sort(names.begin(), names.end());
    Scope *scope = run_.pool.make<Scope>(m_);
    scope->bindings = named;
    for (std::string_view name : names) scope->key += cat(m_, {",", name, "=", (*named->find(name))->key});
    return scope;
  }
  V<Tok> lexed(std::string_view raw) {
    V<char32_t> cps(m_);
    decode_utf8(reinterpret_cast<const unsigned char *>(raw.data()), raw.size(), cps);
    Lexer lex(cps, "<actual>", m_);
    return lex.tokens();
  }
  // --- state ---------------------------------------------------------------------------------------------------

  struct Building {
    S key, name;
  };
  V<IncKey> including_{m_};
  V<SelKey> selecting_{m_};
  Shared *shared_;
  S called_;  // the module as the keys of what is lowered in it say it, `Name{1 3 6}` where it has an identifier
  // The classes, objects and object sets read so far, by each name this module has for them, `filed`'s among them; no
  // class for one whose definition is refused.
  OMap<const XClass *> read_classes_;
  OMap<Is> class_names_;  // `is_class`, as far as it has been asked
  OMap<XObject *> read_objects_;
  OMap<XSet *> read_sets_;
  Registry instances_;
  NameSet instances_in_progress_;
  OMap<const LNode *> instance_bodies_;
  OMap<Lowerer *> children_;
  NameSet in_progress_;
  V<Building> building_;
  V<Ty *> forwards_;
  V<Ty *> deferred_tags_;  // the SEQUENCEs, SETs and CHOICEs whose distinct tags wait for a type still being built
  V<S> unapplied_{m_};  // the constraints written on a type still being built, each as its refusal
  V<std::pair<Ty *, bool>> decided_early_;
  NameSet values_in_progress_;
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
    V<V<S> *> identifiers(m);  // each module's object identifier (`identifier`), empty for none
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      identifiers.push_back(run_.pool.make<VSObj>(m));
      identifier(nodes_.val(k)->c1, *identifiers.back(), m);
    }
    OMap<V<S> *> renamed(run_.pool);
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      std::string_view key = nodes_.key(k);
      Deps *d = run_.pool.make<Deps>(m);
      for (const LNode *item : nodes_.val(k)->l1) {
        // by its name: the module in the importing one's own source first, then in the latest source that carries one
        S named = cat(m, {key.substr(0, key.find('/')), "/", item->s});
        for (std::size_t s = sources.size(); s > 0 && !by_key.has(named); --s) named = cat(m, {sources[s - 1], "/", item->s});
        if (!by_key.has(named)) named.clear();
        S dep = denoted(item, identifiers, k, named);
        if (const LNode *const *from = dep.empty() ? nullptr : nodes_.find(dep); from && (*from)->s != item->s) {
          if (!renamed.has(key)) renamed.set(key, run_.pool.make<VSObj>(m));
          (*renamed.find(key))->push_back(cat(m, {item->s, " -> ", dep}));
        }
        d->names.push_back(S(item->s, m));
        d->found.push_back(!dep.empty());
        d->deps.push_back(std::move(dep));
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

  // `denoted(item, known, named)`: which module an IMPORTS list of the module at `self` takes from, or the empty
  // string; `named` is the one of that name. The object identifier decides where a module has it (X.680 13.11): that
  // module; WITH SUCCESSORS, the latest of it and those that differ from it by a greater last arc; WITH DESCENDANTS, the
  // largest of it and those beneath it (13.16 f). Where none has it the name decides, whatever its module's identifier,
  // but for a selection, which said what else would do.
  S denoted(const LNode *item, const V<V<S> *> &identifiers, std::size_t self, const S &named) {
    V<S> wanted(m_);
    identifier(item->c1, wanted, m_);
    if (wanted.empty()) return S(named, m_);
    bool successors = item->h3 && item->s3 == "SUCCESSORS", descendants = item->h3 && item->s3 == "DESCENDANTS";
    auto meets = [&](const V<S> &arcs) {
      if (descendants ? arcs.size() < wanted.size() : arcs.size() != wanted.size()) return false;
      if (!std::equal(wanted.begin(), wanted.end() - successors, arcs.begin())) return false;
      return !successors || big_cmp(arcs.back(), wanted.back()) >= 0;
    };
    auto precedes = [](const V<S> &a, const V<S> &b) {
      for (std::size_t k = 0; k < a.size() && k < b.size(); ++k)
        if (int by = big_cmp(a[k], b[k])) return by < 0;
      return a.size() < b.size();
    };
    std::size_t found = nodes_.size();
    for (std::size_t k = 0; k < nodes_.size(); ++k)
      if (k != self && !identifiers[k]->empty() && meets(*identifiers[k]) &&
          (found == nodes_.size() || precedes(*identifiers[found], *identifiers[k])))
        found = k;
    if (found < nodes_.size()) return S(nodes_.key(found), m_);
    if (successors || descendants)
      for (std::size_t k = 0; k < nodes_.size(); ++k)
        if (k != self && nodes_.key(k) == named && !identifiers[k]->empty()) return S(m_);
    return S(named, m_);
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
      Lowerer *lowerer = run_.pool.make<Lowerer>(*nodes_.find(live[0]), imports_of(live[0], nullptr), run_);
      lowerer->settle();
      run_one(live[0], lowerer);
      return;
    }
    if (!live.empty()) {
      // `sibling_lowerers`: one lowerer per module, each seeing what the names in its IMPORTS denote: a sibling, live,
      // or a module lowered already
      OMap<ModRef *> siblings(run_.pool);
      Shared *shared = run_.pool.make<Shared>(m);
      for (const S &k : live) {
        ModRef *mr = run_.pool.make<ModRef>();
        mr->sibling = run_.pool.make<Lowerer>(*nodes_.find(k), nullptr, run_, shared);
        mr->sibling->key = k;
        siblings.set(k, mr);
      }
      for (const S &k : live) (*siblings.find(k))->sibling->imported = imports_of(k, &siblings);
      for (const S &k : live) (*siblings.find(k))->sibling->settle();
      for (const S &k : live) run_one(k, (*siblings.find(k))->sibling);
    }
    refuse_importers_of_refused(group, group);
  }

  // What the names in the IMPORTS of `key` denote: a module lowered already, or one lowered `beside` it.
  Env *imports_of(std::string_view key, const OMap<ModRef *> *beside) {
    Env *env = run_.pool.make<Env>(run_.pool);
    Deps *d = *deps_.find(key);
    for (std::size_t i = 0; i < d->deps.size(); ++i) {
      ModRef *const *sibling = beside ? beside->find(d->deps[i]) : nullptr;
      Lowered **lm = lowered_.find(d->deps[i]);
      env->set(d->names[i], sibling ? *sibling : lm ? (*lm)->ref : nullptr);
    }
    return env;
  }

  void run_one(std::string_view key_in, Lowerer *lowerer) {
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
        refuse_row(key, "import", cat(m_, {"imports ", e.module, " (", e.key, "), which is refused"}));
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

// EXTERNAL, EMBEDDED PDV and CHARACTER STRING, as the SEQUENCEs that encode them (pdv.py; X.690 8.17, 8.18, 8.24).
void prepare_pdvs(Run &run) {
  Mem *m = run.mem;
  auto type = [&](TK k, std::string_view name, int universal = 0) {
    Ty *t = run.pool.make<Ty>(k, m);
    t->name = name;
    t->universal = universal;
    return t;
  };
  auto add = [&](Ty *to, std::string_view name, const Ty *kind, int tag = -1, bool ex = false, bool optional = false) {
    Comp *c = run.pool.make<Comp>(m);
    c->name = name;
    c->type = kind;
    c->has_tag = tag >= 0;
    if (tag >= 0) c->tag = big_of(tag, m);
    c->ex = ex;
    c->optional = optional;
    to->comps.push_back(c);
  };
  auto own = [&](std::string_view name, int universal) {
    Ty *t = type(TK::Sequence, name);
    t->tags.push_back(OwnTag{UNIVERSAL, big_of(universal, m), false});
    return t;
  };
  const Ty *oid = type(TK::Primitive, "OBJECT IDENTIFIER", 6), *octets = type(TK::Primitive, "OCTET STRING", 4);

  Ty *syntaxes = type(TK::Sequence, "syntaxes");
  add(syntaxes, "abstract", oid, 0);
  add(syntaxes, "transfer", oid, 1);
  Ty *negotiation = type(TK::Sequence, "context-negotiation");
  add(negotiation, "presentation-context-id", run.integer, 0);
  add(negotiation, "transfer-syntax", oid, 1);
  Ty *identification = type(TK::Choice, "identification");
  add(identification, "syntaxes", syntaxes, 0);
  add(identification, "syntax", oid, 1);
  add(identification, "presentation-context-id", run.integer, 2);
  add(identification, "context-negotiation", negotiation, 3);
  add(identification, "transfer-syntax", oid, 4);
  add(identification, "fixed", type(TK::Primitive, "NULL", 5), 5);

  run.embedded_pdv = own("EMBEDDED PDV", 11);
  add(run.embedded_pdv, "identification", identification, 0, true);
  add(run.embedded_pdv, "data-value", octets, 2);
  run.character_string = own("CHARACTER STRING", 29);
  add(run.character_string, "identification", identification, 0, true);
  add(run.character_string, "string-value", octets, 2);

  Ty *any = type(TK::OpenType, "ABSTRACT-SYNTAX.&Type");
  any->has_field = true;
  any->field = std::string_view("&Type");
  Ty *encoding = type(TK::Choice, "encoding");
  add(encoding, "single-ASN1-type", any, 0, true);
  add(encoding, "octet-aligned", octets, 1);
  add(encoding, "arbitrary", type(TK::Primitive, "BIT STRING", 3), 2);
  run.external = own("EXTERNAL", 8);
  add(run.external, "direct-reference", oid, -1, false, true);
  add(run.external, "indirect-reference", run.integer, -1, false, true);
  add(run.external, "data-value-descriptor", type(TK::Primitive, "ObjectDescriptor", 7), -1, false, true);
  add(run.external, "encoding", encoding);
}

// The X.681 useful classes as ast.py's ClassAssignments (`predefined_classes`), and the run's constants.
void prepare(Run &run) {
  Mem *m = run.mem;
  S text = useful_classes(m);
  V<char32_t> cps(m);
  decode_utf8(reinterpret_cast<const unsigned char *>(text.data()), text.size(), cps);
  Lexer lex(cps, kUsefulSource, m);
  struct Boot : Obj {
    Boot(V<Tok> t, Mem *mm) : parser(std::move(t), kUsefulSource, mm, true), mod(mm) {}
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
  run.real_base = copy_ty(run.integer, run.pool);
  Con *bases = run.pool.make<Con>(CK::Union, m);
  for (const char *base : {"2", "10"}) {
    Val *v = run.pool.make<Val>(VK::Int, m);
    v->s = std::string_view(base);
    Con *one = run.pool.make<Con>(CK::Single, m);
    one->value = v;
    bases->parts.push_back(one);
  }
  run.real_base->constraint = bases;
  run.null = run.pool.make<Val>(VK::Null, m);
  prepare_pdvs(run);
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

  // `additions_violation`: why the extension additions in a value are those of no version of the SEQUENCE or SET `t`, or
  // the empty string. A version bracket is there with its mandatory members or not at all (X.680 25.13), and an addition
  // to a SEQUENCE only with every mandatory one before it, since each version adds to the last (25.15); an addition is
  // there when it has a value other than its DEFAULT.
  S additions_violation(const Ty *t, const Val *v) {
    std::string_view lacking;  // the first mandatory addition to a SEQUENCE the value is without
    for (const Comp *c : t->comps) {
      if (!c->has_group && !c->extension) continue;
      V<const Comp *> members(m_);
      if (c->has_group) members.assign(c->group.begin(), c->group.end());
      else members.push_back(c);
      std::string_view missing;
      for (const Comp *mbr : members)
        if (missing.empty() && !held(v, mbr->name) && !mbr->optional && !mbr->has_default) missing = mbr->name;
      if (!lacking.empty() || !missing.empty())
        for (const Comp *mbr : members) {
          const Val *x = held(v, mbr->name);
          if (!x || holds_default(mbr, x)) continue;
          if (!lacking.empty())
            return cat(m_, {t->name, ": extension addition ", repr_of(mbr->name, m_), " is present without ",
                            repr_of(lacking, m_), ", a mandatory one before it (X.680 25.15)"});
          S listed(m_);
          for (const Comp *each : members) listed += cat(m_, {listed.empty() ? "" : ", ", each->name});
          return cat(m_, {t->name, ": the version bracket [[", listed,
                          "]] is present without its mandatory component ", repr_of(missing, m_), " (X.680 25.13)"});
        }
      if (lacking.empty() && t->k == TK::Sequence) lacking = missing;
    }
    return S(m_);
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
  static const char *type_name(const Val *v) { return py_type(v); }

  void base128(S &out, std::string_view mag_in) {  // a subidentifier
    S mag(mag_in, m_), groups(m_);
    groups.push_back(static_cast<char>(mag_divmod(mag, 128)));
    while (mag != "0") groups.push_back(static_cast<char>(mag_divmod(mag, 128) | 0x80));
    for (std::size_t k = groups.size(); k-- > 0;) out.push_back(groups[k]);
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
          fail(cat(m_, {t->name, ": a CHOICE value must be an (alternative, value) pair, or a mapping of the one "
                                 "alternative to it; got ",
                        type_name(v)}));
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
    S violation = additions_violation(t, v);
    if (!violation.empty()) fail(std::move(violation));
    V<Enc> children(m_);
    for (const Flat &f : comps) {
      const Val *item = held(v, f.c->name);
      if (!item) {
        if (f.optional || f.c->has_default) continue;
        fail(cat(m_, {t->name, ": component ", repr_of(f.c->name, m_), " is mandatory"}));
      }
      if (holds_default(f.c, item)) continue;  // X.690 11.5
      children.push_back(apply_tag(f.c, encode_type(f.c->type, item)));
    }
    V<std::size_t> order(m_);
    for (std::size_t k = 0; k < children.size(); ++k) order.push_back(k);
    if (t->k == TK::Set)  // X.690 10.3: by tag, an untagged CHOICE by its chosen alternative's
      std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
        const Tag &a = children[i].tag, &b = children[j].tag;
        if (a.cls != b.cls) return a.cls < b.cls;
        int by = big_cmp(a.number, b.number);
        return by ? by < 0 : i < j;
      });
    S body(m_);
    for (std::size_t k : order) body += tlv(children[k]);
    Enc e = prim(t->k == TK::Set ? 17 : 16, std::move(body), true);
    return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
  }

  // The value a SEQUENCE's or SET's holds for the component `name`, or nullptr.
  static const Val *held(const Val *v, std::string_view name) {
    for (std::size_t k = 0; k < v->keys.size(); ++k)
      if (v->keys[k] == name) return v->items[k];
    return nullptr;
  }
  // `holds_default`: whether the value is the component's DEFAULT (X.690 11.5) -- DER being canonical, whether their
  // DER is one.
  bool holds_default(const Comp *c, const Val *v) {
    if (!c->has_default) return false;
    const Val *own = c->def;
    if (v->k == own->k) {
      if (v->k == VK::Bool) return v->b == own->b;
      if (v->k == VK::Int || v->k == VK::Str || v->k == VK::Bytes) return v->s == own->s;
      if (v->k == VK::List && v->items.size() != own->items.size()) return false;
    }
    S want(m_);
    try {
      want = encode(c->type, own);
    } catch (const Crash &x) {  // a type the DER rail does not carry
      if (!is_asn1_error(x)) throw;
      return v->k == own->k && py_eq(v, own);
    }
    try {
      return encode(c->type, v) == want;
    } catch (const Crash &x) {
      if (!is_asn1_error(x)) throw;
      return false;  // a value outside its type, for the encoder to refuse
    }
  }

  // Python's `==` between two values, for a DEFAULT DER does not carry.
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
      case VK::Real: {
        auto zero = [](const Val *x) { return x->s == "0" || x->s == "-0"; };
        return zero(a) && zero(b) ? true : a->s != "nan" && a->s == b->s;
      }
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
    int n_type = t->universal;
    bool iri = n_type == 35 || n_type == 36, is_string = is_restricted_string(n_type);
    if (is_string || iri) {
      if (v->k != VK::Str) fail(cat(m_, {t->name, ": expected str, got ", type_name(v)}));
      if (iri) {
        S problem = iri_violation(n_type, v->s, m_);
        if (!problem.empty()) fail(std::move(problem));
      }
      Enc e = prim(n_type, iri ? S(v->s, m_) : string(n_type, v->s));
      return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
    }
    if (n_type == 14 || n_type == 23 || n_type == 24 || (n_type >= 31 && n_type <= 34)) {
      if (v->k != VK::Str)
        fail(cat(m_, {"UNIVERSAL ", big_of(n_type, m_), ": a time value is a str, not ", type_name(v)}));
      Enc e = prim(n_type, time_octets(n_type, v->s, m_));
      return t->tags.empty() ? std::move(e) : with_own_tags(t, std::move(e));
    }
    if (t->universal == 5 && v->k != VK::Null) {  // `require_null`
      S r(m_);
      put_py_repr(r, v);
      fail(cat(m_, {t->name, ": the value of a NULL is codec.NULL, not ", r,
                    v->k == VK::None ? "; None means an absent component" : ""}));
    }
    if (t->named_bits() && v->k == VK::BitStr && !padding_set(v)) v = trimmed_bits(v, run_.pool);  // X.690 11.2.2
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
      case VK::Int: return prim(2, integer_octets(v->s, m_));
      case VK::Real: return prim(9, real_octets(v->s, m_));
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
    S problem = oid_violation(arcs, m_);
    if (!problem.empty()) fail(std::move(problem));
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

S additions_violation(const Ty *t, const Val *v, Run &run) { return Der(run).additions_violation(t, v); }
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
