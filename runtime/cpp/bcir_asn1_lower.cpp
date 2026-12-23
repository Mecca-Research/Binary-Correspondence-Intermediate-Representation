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
// that can be one this version does not name (`_UNNAMED`).
struct Shown {
  Shown(S name, Mem *m) : called(std::move(name)), tags(m) {}
  S called;
  V<Tag> tags;
  bool unnamed = false;
};
constexpr const char *kUnnamed = "a tag this version does not name";
// `_LATER`.
Shown later_version(Mem *m) {
  Shown s(S("what a later version adds", m), m);
  s.unnamed = true;
  return s;
}
// `_shows_unnamed(comp)`: an untagged open type, or an alternative a later version adds to an untagged CHOICE (X.680
// 29.9), begins with a tag this version does not name.
bool shows_unnamed(const Comp *c, Mem *m) {
  const Ty *kind = shown_by(c->type, m);
  if (c->has_tag || !kind->tags.empty()) return false;
  if (kind->k == TK::Choice)
    return kind->extensible ||
           std::any_of(kind->comps.begin(), kind->comps.end(), [&](const Comp *alt) { return shows_unnamed(alt, m); });
  return kind->k == TK::OpenType;
}
// `_shown_tags(comp)`, with what the component is called.
Shown shown_tags(const Comp *c, Mem *m) {
  S called(m);
  put_repr(called, c->name);
  Shown s(std::move(called), m);
  V<const Ty *> in_progress(m);
  expected_tags(c, s.tags, in_progress, m);
  s.unnamed = shows_unnamed(c, m);
  return s;
}
// `_hold_distinct`: two members of `run` that show one tag are refused.
void hold_distinct(std::string_view name, const V<const Shown *> &run, const char *clause, Mem *m) {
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
        msg += " can each begin with ";
        msg += kUnnamed;
        msg += ", so nothing tells them apart (X.680 52.7)";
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
  std::string_view key;  // the key a sibling is lowered under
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
    case A::Tuple: return "tuple";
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
        case CK::Except: return "Except";
        case CK::Unmod: return "Unmodelled";
        case CK::Real: return "RealComponents";
      }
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

// `_assigned`: the assignment of `kind` a module makes under `name`, or nullptr (the parser refuses a name assigned twice).
const LNode *assigned(const LNode *module, A kind, std::string_view name) {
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
    if (big_neg(a)) return S("object identifier components must be non-negative", m);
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
        object_sets(run.pool), parameterized(run.pool), imported(imports), types(run.pool), tables_(run.pool), instances_(run.pool), instances_in_progress_(run.pool), instance_bodies_(run.pool),
        children_(run.pool), prebuilt_rows_(run.pool), in_progress_(run.pool), building_(run.mem),
        forwards_(run.mem), deferred_tags_(run.mem), decided_early_(run.mem), values_in_progress_(run.pool),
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

  // --- entry point -----------------------------------------------------------------------------------------------

  Lowered *run() {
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
      if (a->k == A::ValueAssignment) assigned_value(a, a->s);  // one no type uses is held to its type too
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
      for (Ty *f : l->forwards_) f->lowerer = nullptr;  // the schema does not keep a lowerer alive
      l->forwards_.clear();
      l->decided_early_.clear();
      l->deferred_tags_.clear();
    }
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
        defined = found.second->assigned_value(found.first, arc->s);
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
  // `_ARC_NAMES`: the number X.660 gives the arc `name` beneath the ones a value has come to, or the empty string: what
  // an object identifier value may write with no number (X.680 32.7).
  static S arc_named(const V<S> &above, std::string_view name, Mem *m) {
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
      value = found.second->assigned_value(found.first, by_value->s, run_.integer);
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
      refuse(std::move(msg));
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
  Found imported_assignment(std::string_view name, A kind) {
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
  Found offered(std::string_view module_name, std::string_view name, A kind, const V<const LNode *> *via) {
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
  Found elsewhere(std::string_view name, A kind) {
    std::size_t dot = name.rfind('.');
    if (dot == std::string_view::npos) return imported_assignment(name, kind);
    std::string_view module_name = name.substr(0, dot), plain = name.substr(dot + 1);
    if (module_name != node->s) return offered(module_name, plain, kind, nullptr);
    if (const LNode *a = assigned(node, kind, plain)) return {a, this};
    return imported_assignment(plain, kind);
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
    // A component list on any type but REAL says nothing about an encoding, and REAL's are read.
    bool read = false, real = kind && kind->k == TK::Primitive && kind->universal == 9;
    for (const LNode *c : given) {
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
    bool primitive = built->k == TK::Primitive;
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
    V<const Con *> resolved = read_constraints(built, applied, label);
    int characters = primitive && is_restricted_string(built->universal) ? built->universal : -1;
    const Con *combined = serial({}, resolved, {}, run_.pool);
    // SERIAL APPLICATION (X.680 50.11): the intersection, the parent's extension marker dropped
    if (built->constraint) combined = serial({built->constraint, combined}, V<const Con *>(m_), {}, run_.pool);
    refusing([&] {
      require_satisfiable(combined, label, characters, run_.pool);
      return 0;
    });
    if (!primitive && built->k != TK::SequenceOf && built->k != TK::SetOf) return built;
    Ty *copy = copy_ty(built, run_.pool);
    copy->constraint = combined;
    return copy;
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
          return value(c->scope ? substitute(v, dummies(c)) : v, governor, label);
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
        if (listed->scope) written = substitute_constraint(written, dummies(listed));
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

  // `constraints.resolve_references`: a copy with each named element replaced; the same object where nothing is.
  template <class FV, class FS>
  const Con *resolve_refs(const Con *c, FV &value_of, FS &subtype_of, const char *context) {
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
        const Con *inner = resolve_refs(c->inner, value_of, subtype_of, c->k == CK::Size ? "size" : "alphabet");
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
          n->parts.push_back(resolve_refs(p, value_of, subtype_of, context));
          same = same && n->parts.back() == p;
        }
        return same ? c : n;
      }
      case CK::Ext: {
        const Con *root = resolve_refs(c->root, value_of, subtype_of, context);
        const Con *additions = resolve_refs(c->additions, value_of, subtype_of, context);
        if (root == c->root && additions == c->additions) return c;
        Con *n = run_.pool.make<Con>(CK::Ext, m_);
        n->root = root;
        n->additions = additions;
        return n;
      }
      case CK::Except: {
        const Con *base = resolve_refs(c->base, value_of, subtype_of, context);
        const Con *excluded = resolve_refs(c->excluded, value_of, subtype_of, context);
        if (base == c->base && excluded == c->excluded) return c;
        Con *n = run_.pool.make<Con>(CK::Except, m_);
        n->base = base;
        n->excluded = excluded;
        return n;
      }
      case CK::Unmod:
      case CK::Real: return c;  // text, and what is read already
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
      return constraint_value(ref->s, context, built, label);
    };
    auto subtype_of = [&](const Con *ref, std::string_view context) -> const Con * {
      if (!contained) return ref;
      const Con *shared = contained_subtype(ref->name, context, built, label), *there = shared, *governing = parent;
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
    return resolve_refs(c, value_of, subtype_of, "value");
  }

  const Val *constraint_value(std::string_view name, std::string_view context, const Ty *built,
                              std::string_view label) {
    const Ty *governor = context == "size" ? run_.integer : built;
    const Val *value = named_value(name, governor, label, "the constraint names");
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
  // share. On an open type it is 51.6's TypeConstraint, which changes no octets.
  const Con *contained_subtype(std::string_view name, std::string_view context, const Ty *built,
                               std::string_view label) {
    const Ty *target = type(reparse_type(name, label), cat(m_, {label, ".contained"}));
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
    if (parts.empty()) return everything;
    if (parts.size() == 1) return parts[0];
    Con *both = run_.pool.make<Con>(CK::Inter, m_);
    both->parts = std::move(parts);
    return both;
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
          t->name = cat(m_, {declared->s, x->s3});  // alike whether or not the reference names the class's module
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
    if (!ref->h2 || ref->s2 == node->s)
      if (const LNode *const *p = parameterized.find(ref->s)) return {*p, this};
    Found found = elsewhere(reference(ref), A::ParameterizedAssignment);
    if (found.first) return {found.first, found.second};
    refuse(cat(m_, {label, ": ", repr_of(reference(ref), m_),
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
    if (governor->k == A::TypeRef) {
      S other = reference(governor);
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
      Found imp = elsewhere(name, A::ClassAssignment);
      if (imp.first) return imp.second->class_home(imp.first->s, extended(name));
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
      const LNode *a = type_actual(actual, where);
      Binding *b = make_binding(PK::Type);
      b->node = a;
      b->key = cat(m_, {"type:", key_of(a, m_)});
      return b;
    }
    if (kind == PK::Value) {
      const LNode *v = value_actual(actual, where);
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
      const Con *element = set_actual(actual, where);
      Binding *b = make_binding(PK::ValueSet);
      b->node = constrained(governor, element);
      b->element = element;
      b->key = cat(m_, {"valueset:", key_of(element, m_), "/", key_of(governor, m_)});
      return b;
    }
    if (kind == PK::Class) {
      bool is_str = actual && (actual->k == A::Name || actual->k == A::TypeRef);
      S name = is_str ? reference(actual) : S(m_);
      if (!is_str || !class_(name)) refuse(cat(m_, {where, " must be an information object class (X.683 9.6)"}));
      Binding *b = make_binding(PK::Class);
      b->has_name = true;
      b->name = name;
      b->key = cat(m_, {"class:", name});
      return b;
    }
    Binding *b = make_binding(kind);
    b->has_name = true;
    b->name = object_actual(kind, governor, actual, where);
    b->key = cat(m_, {pk_name(kind), ":", b->name});
    return b;
  }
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
  // `_value_actual`: the value an actual names or writes (X.683 9.6).
  const LNode *value_actual(const LNode *actual, std::string_view where) {
    if (actual && actual->k == A::Name && names_a_value(actual->s)) {
      LNode *r = lnode(A::RefValue, run_.pool);
      r->s = actual->s;
      return r;
    }
    if (actual && actual->k == A::BracedActual) return reparse_value(actual->s, where);
    // NULL is both a type and a value; the governor decides
    if (actual && actual->k == A::Builtin && actual->s == "NULL") return lnode(A::NullValue, run_.pool);
    if (is_value_node(actual)) return actual;
    refuse(cat(m_, {where, " must be a value (X.683 9.6)"}));
  }
  // `_spelled`: a reference as the parser keeps one inside a constraint, `Module . Name` for an external one.
  S spelled(const LNode *reference) {
    return reference->k == A::TypeRef && reference->h2 ? cat(m_, {reference->s2, " . ", reference->s})
                                                       : S(reference->s, m_);
  }
  // `_set_actual`: the element an actual names or writes for a value set (X.683 9.6).
  const Con *set_actual(const LNode *actual, std::string_view where) {
    if (actual && actual->k == A::BracedActual) return reparse_value_set(actual->s, where);
    if (!actual || (actual->k != A::Name && actual->k != A::TypeRef))
      refuse(cat(m_, {where, " must be a value set (X.683 9.6)"}));
    Con *c = run_.pool.make<Con>(CK::TypeRef, m_);
    c->name = spelled(actual);
    return c;
  }
  // `_object_actual`: the name of the object or object set an actual names or writes in place (X.683 9.6).
  S object_actual(PK kind, const LNode *governor, const LNode *actual, std::string_view where) {
    bool set = kind == PK::ObjectSet, has_class = governor && governor->k == A::TypeRef;
    S governed = has_class ? reference(governor) : S(m_);
    std::string_view class_name = governed;
    const std::string_view *cls = has_class ? &class_name : nullptr;
    if (actual && actual->k == A::BracedActual) return register_inline(kind, actual->s, cls, where);
    if (actual && actual->k == A::ParameterizedRef) return object_instance(actual, where);
    if (!actual || (actual->k != A::Name && actual->k != A::TypeRef))
      refuse(cat(m_, {where, " must be an object or object set (X.683 9.6)"}));
    S name = reference(actual);
    if (!(set ? object_sets.has(name) : objects.has(name)) && !tables_.has(name) && !prebuilt_rows_.has(name) &&
        !elsewhere(name, set ? A::ObjectSetAssignment : A::ObjectAssignment).first)
      refuse(cat(m_, {where, " must be ", set ? "an object set" : "an object", "; ", repr_of(name, m_),
                      " is not one (X.683 9.6)"}));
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
    // the key of a value is its content, wherever it was lowered
    S key = kind == PK::Value ? cat(m_, {"value:", actual->s2}) : cat(m_, {"pre:", pk_name(kind), ":", actual->s2});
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
          if (held->kind == PK::Class && held->actual->k == A::TypeRef) {
            governor = held->actual;
          } else if (held->kind == PK::Class) {
            LNode *g = lnode(A::TypeRef, run_.pool);
            g->s = held->actual->s;
            governor = g;
          } else if (held->kind == PK::Type || held->kind == PK::ValueSet) {
            governor = held->held;
          }
        }
      }
      out.push_back(prelower(kind, governor, owner, actual, where, tmpl->ss[index]));
      written.push_back(Written{tmpl->ss[index], kind, actual, out.back()});
    }
  }

  // `_prelower`: one actual, lowered in this module for a template of `owner`'s.
  LNode *prelower(PK kind, const LNode *governor, Lowerer *owner, const LNode *actual, std::string_view label,
                  std::string_view dummy) {
    std::string_view here = node->s;
    S where = cat(m_, {label, ": the actual for ", dummy});
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = kind;
    if (kind == PK::Type) {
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
      pre->s2 = cat(m_, {here, ":", key_of(n, m_)});
      return pre;
    }
    if (kind == PK::Value) {
      const LNode *v = value_actual(actual, where);
      const Ty *governed = owner->type(governor, cat(m_, {where, " governor"}));
      const Val *value = this->value(v, governed, where);
      pre->val = const_cast<Val *>(value);
      pre->s2 = key_of(value, m_);
      return pre;
    }
    if (kind == PK::ValueSet) {
      const Con *element = set_actual(actual, where);
      const Ty *governed = owner->type(governor, label);
      element = resolve_constraint(element, governed, label, true, governed->constraint);
      pre->vset = const_cast<Con *>(element);
      pre->s2 = cat(m_, {here, ":", key_of(element, m_)});
      return pre;
    }
    if (kind == PK::Class) {
      bool is_str = actual && (actual->k == A::Name || actual->k == A::TypeRef);
      S name = is_str ? reference(actual) : S(m_);
      const LNode *found = is_str ? class_(name) : nullptr;
      if (!found) {
        S shown(m_);
        if (is_str) put_repr(shown, name);
        else shown += py_type_name(actual);
        refuse(cat(m_, {label, ": ", shown, " is not an information object class (X.683 9.6)"}));
      }
      pre->cls = found;
      pre->s2 = cat(m_, {here, ":class:", name});
      return pre;
    }
    S name = object_actual(kind, governor, actual, where);
    if (kind == PK::ObjectSet) {
      pre->table = const_cast<Table *>(object_set_table(name, label));
      pre->s2 = cat(m_, {here, ":set:", name});
      return pre;
    }
    if (const Row *const *built = prebuilt_rows_.find(name)) {
      pre->row = const_cast<Row *>(*built);
    } else {
      std::pair<const LNode *, Lowerer *> held = object_named(name, label);
      pre->row = held.second->row(held.second->settings_of(held.first, label), held.first->s2, label);
    }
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
    refuse(cat(m_, {label, ": ", repr_of(raw, m_), " is not a ", production, ": ", why}));
  }
  void at_end(Reread &r, std::string_view label, std::string_view raw, const char *production) {
    if (r.parser->p.cur().kind != K::End)
      refuse(cat(m_, {label, ": ", repr_of(raw, m_), " has text after the ", production}));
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
    return reparse_node(raw, label, "value", &Parser::parse_value);
  }
  const LNode *reparse_type(std::string_view raw, std::string_view label) {  // a type a constraint writes in place
    return reparse_node(raw, label, "type", &Parser::parse_type);
  }
  const LNode *reparse_node(std::string_view raw, std::string_view label, const char *production,
                            Node *(Parser::*read)()) {
    return from_node(reparse_notation(raw, label, production, read), run_.pool);
  }
  const Node *reparse_notation(std::string_view raw, std::string_view label, const char *production,
                               Node *(Parser::*read)()) {
    Reread r(*this, raw, label);
    const Node *v = nullptr;
    try {
      v = (r.parser->p.*read)();
    } catch (const Syntax &exc) {
      not_a(label, raw, production, exc.message);
    }
    at_end(r, label, raw, production);
    return v;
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
      oid(x->l1, label, arcs);
      return true;
    }
    if (x->k == A::BracedValue && x->p2 && !x->l2.empty()) {
      oid(x->l2, label, arcs);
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
      Found imp = elsewhere(name, A::ObjectSetAssignment);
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
    std::string_view of_class = std::string_view(assignment->s2).substr(assignment->s2.rfind('.') + 1);
    placeholder->object_class = of_class;  // without its module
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
          Found set = elsewhere(ename, A::ObjectSetAssignment);  // `ename` may name its module (X.680 14.6)
          if (set.first) {
            splice(set.second->object_set_table(set.first->s, label));
            continue;
          }
          Found o = elsewhere(ename, A::ObjectAssignment);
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
    table->object_class = of_class;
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
      VS *store = run_.pool.make<VS>(m_);
      store->push_back(S(name, m_));
      const S *held = &store->back();
      next.push_back(IncKey{owner, nullptr, held});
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
      if (x->k == A::Constrained || x->k == A::DummyType) {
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

  // `_object_named`: an information object by name, with the lowerer of the module that assigned it.
  std::pair<const LNode *, Lowerer *> object_named(std::string_view name, std::string_view label) {
    if (const LNode *const *o = objects.find(name)) return {*o, this};
    Found found = elsewhere(name, A::ObjectAssignment);
    if (found.first) return found;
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

  // `_assigned_value` (X.680 16.2): a value assignment's value, read against the type IT was assigned, which has to be
  // one whose values map to those of the type that names it, `wanted` (C.6.1).
  const Val *assigned_value(const LNode *a, std::string_view label, const Ty *wanted = nullptr) {
    S name(a->s, m_);
    if (values_in_progress_.has(name))
      refuse(cat(m_, {label, ": value ", repr_of(name, m_), " is defined in terms of itself (X.680 16.2)"}));
    values_in_progress_.add(name);
    try {
      const Ty *governor = type(a->c1, cat(m_, {label, " (value ", name, ")"}));
      if (!maps_to(governor, wanted, m_))
        refuse(cat(m_, {label, ": ", repr_of(name, m_), " is a value of ", known(governor, m_)->name,
                        ", which is none of ", known(wanted, m_)->name, " (X.680 C.6.1)"}));
      const Val *v = value(a->c2, governor, label);
      values_in_progress_.discard(name);
      return v;
    } catch (...) {
      values_in_progress_.discard(name);
      throw;
    }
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
    Found found = value_named(name);  // lowered in ITS module: its names, its enumerations
    if (found.first) return found.second->assigned_value(found.first, label, built);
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
      throw SemErr{cat(m_, {"imports from ", sib->node->s, ", which refuses: ", e.message}), S(sib->node->s, m_),
                   S(mr->key, m_)};
    } catch (const SynErr &e) {
      throw SemErr{cat(m_, {"imports from ", sib->node->s, ", which refuses: ", e.message}), S(sib->node->s, m_),
                   S(mr->key, m_)};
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
    LNode *y = copy_node(x, run_.pool);
    switch (x->k) {
      case A::ParameterizedRef:
        for (LNode *&a : y->l1) a = const_cast<LNode *>(substitute_actual(a, b));
        return y;
      case A::FieldValue:
      case A::ObjectFieldRef:  // `obj.&field` (X.681 15)
        if (Binding *const *bound = b->find(x->s)) y->s = as_name(*bound, x->s, {PK::Object});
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
    if (a && (a->k == A::Name || (a->k == A::TypeRef && !a->h2))) {
      if (Binding *const *bound = b->find(a->s)) return as_actual(*bound);
      if (a->k == A::Name) return a;
      LNode *n = lnode(A::Name, run_.pool);
      n->s = a->s;
      return n;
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
      if (!bound || (*bound)->kind == PK::Type) {  // a type written in place may name dummies
        Con *t = run_.pool.make<Con>(CK::TypeRef, m_);
        t->name = substitute_text(ref->name, b);
        return t;
      }
      if ((*bound)->kind == PK::ValueSet)  // a contained subtype, so without its marker (X.680 52.4)
        return without_extension((*bound)->element, run_.pool);
      refuse(cat(m_, {"dummy ", ref->name, " stands for a ", pk_name((*bound)->kind),
                      ", but the constraint uses it as a contained subtype (X.683 9.6)"}));
    };
    const Con *r = in_scope(resolve_refs(c->con, value_of, subtype_of, "value"), b);
    if (r == c->con) return c;
    LNode *n = lnode(A::Constraint, run_.pool);
    n->con = const_cast<Con *>(r);
    return n;
  }
  // The constraint with each element kept as text read, once its type is known, with the dummies it names.
  const Con *in_scope(const Con *c, Bindings *b) {
    if (c->k == CK::Unmod) {
      Con *n = run_.pool.make<Con>(CK::Unmod, m_);
      n->name = c->name;
      n->scope = named_in(c->name, b);
      return n;
    }
    if (c->k == CK::Union || c->k == CK::Inter) {
      Con *n = run_.pool.make<Con>(c->k, m_);
      bool same = true;
      for (const Con *p : c->parts) {
        n->parts.push_back(in_scope(p, b));
        same = same && n->parts.back() == p;
      }
      return same ? c : n;
    }
    if (c->k == CK::Ext || c->k == CK::Except) {
      const Con *one = c->k == CK::Ext ? c->root : c->base, *other = c->k == CK::Ext ? c->additions : c->excluded;
      const Con *first = one ? in_scope(one, b) : nullptr, *second = other ? in_scope(other, b) : nullptr;
      if (first == one && second == other) return c;
      Con *n = run_.pool.make<Con>(c->k, m_);
      (c->k == CK::Ext ? n->root : n->base) = first;
      (c->k == CK::Ext ? n->additions : n->excluded) = second;
      return n;
    }
    return c;
  }
  // The dummies a constraint kept as text is read with.
  static Bindings *dummies(const Con *c) { return static_cast<Bindings *>(c->scope->bindings); }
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
  // `_substitute_braced`: a braced actual inside a template body, its dummies replaced.
  const LNode *substitute_braced(const LNode *a, Bindings *b) {
    S text = substitute_text(a->s, b);
    if (text == a->s) return a;
    LNode *n = lnode(A::BracedActual, run_.pool);
    n->s = std::move(text);
    return n;
  }
  // `_substitute_text`: a braced actual, or a type a constraint writes in place, kept as tokens inside a template
  // body: a dummy it names is replaced, the whole token, by the name or literal value it is bound to.
  S substitute_text(std::string_view raw, Bindings *b) {
    V<Tok> tokens = lexed(raw);
    bool any = false;
    for (const Tok &t : tokens)
      if ((t.kind == K::Ident || t.kind == K::TypeRef) && b->has(t.text)) any = true;
    if (!any) return S(raw, m_);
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
      if (bd->kind == PK::Type && bd->node && bd->node->k == A::TypeRef) {
        if (bd->node->h2) out += cat(m_, {bd->node->s2, " . "});
        out += bd->node->s;
        continue;
      }
      if (bd->kind == PK::Type && bd->node && bd->node->k == A::Builtin && bd->node->l1.empty() &&
          bd->node->l2.empty() && !bd->node->f1) {
        out += bd->node->s;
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
        refuse(cat(m_, {repr_of(raw, m_), " names dummy ", t.text, ", bound to a ", pk_name(bd->kind),
                        " that has no single-token spelling; name it instead (X.683 9.7)"}));
      }
    }
    return out;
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
  V<Ty *> deferred_tags_;  // the SEQUENCEs, SETs and CHOICEs whose distinct tags wait for a type still being built
  V<S> unapplied_{m_};  // the constraints written on a type still being built, each as its refusal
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
    V<V<S> *> identifiers(m);  // each module's object identifier (`identifier`), empty for none
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      identifiers.push_back(run_.pool.make<VSObj>(m));
      identifier(nodes_.val(k)->c1, *identifiers.back());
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

  // `identifier(oid)`: the arcs of a module's object identifier, its own or the one IMPORTS gives it, where each is a
  // number or a name X.660 gives one; none for one that names a defined value, whose module the name decides.
  void identifier(const LNode *oid, V<S> &arcs) {
    if (!oid) return;
    for (const LNode *arc : oid->l1) {
      S number = arc->hn ? S(arc->n, m_) : arc->c2 ? S(m_) : Lowerer::arc_named(arcs, arc->s, m_);
      if (number.empty()) {
        arcs.clear();
        return;
      }
      arcs.push_back(std::move(number));
    }
  }
  // `denoted(item, known, named)`: which module an IMPORTS list of the module at `self` takes from, or the empty
  // string; `named` is the one of that name. The object identifier decides where a module has it (X.680 13.11): that
  // module; WITH SUCCESSORS, the latest of it and those that differ from it by a greater last arc; WITH DESCENDANTS, the
  // largest of it and those beneath it (13.16 f). Where none has it the name decides, whatever its module's identifier,
  // but for a selection, which said what else would do.
  S denoted(const LNode *item, const V<V<S> *> &identifiers, std::size_t self, const S &named) {
    V<S> wanted(m_);
    identifier(item->c1, wanted);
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
      run_one(live[0], run_.pool.make<Lowerer>(*nodes_.find(live[0]), imports_of(live[0], nullptr), run_));
      return;
    }
    if (!live.empty()) {
      // `sibling_lowerers`: one lowerer per module, each seeing what the names in its IMPORTS denote: a sibling, live,
      // or a module lowered already
      OMap<ModRef *> siblings(run_.pool);
      for (const S &k : live) {
        ModRef *mr = run_.pool.make<ModRef>();
        mr->sibling = run_.pool.make<Lowerer>(*nodes_.find(k), nullptr, run_);
        mr->key = k;
        siblings.set(k, mr);
      }
      for (const S &k : live) (*siblings.find(k))->sibling->imported = imports_of(k, &siblings);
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

// The X.681 useful classes as ast.py's ClassAssignments (`predefined_classes`), and the run's constants.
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
