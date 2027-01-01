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
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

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
    case CK::OfType: return "OfType";
    case CK::Containing: return "Containing";
    case CK::WithComponent: return "WithComponent";
    case CK::WithComponents: return "WithComponents";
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
  b->table_values.share(a->table_values);
  b->relation = a->relation;
  b->contains = a->contains;
  b->has_encoded_by = a->has_encoded_by;
  b->encoded_by.share(a->encoded_by);
  b->has_enum = a->has_enum;
  b->enumeration.share(a->enumeration);
  b->has_enum_ext = a->has_enum_ext;
  b->enum_extension.share(a->enum_extension);
  b->enum_extensible = a->enum_extensible;
  b->numbers.share(a->numbers);
  b->comps.share(a->comps);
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
  b->narrowed = a->narrowed;
  b->unit = a->unit;
  b->lowerer = a->lowerer;
  b->definition = a->definition;
  b->table = a->table;
  b->has_field = a->has_field;
  b->field = a->field;
  b->has_value_field = a->has_value_field;
  b->value_field = a->value_field;
  b->instructions = a->instructions;
  return b;
}

// --- tags on the wire (schema.Tag, _own_tag, base_tag, outer_tag) --------------------------------------------------

constexpr int kMaxRecursion = 64;  // schema.MAX_RECURSION, the BER reader's nesting bound

struct Tag {
  int cls = UNIVERSAL;
  S number;
  bool constructed = false;
};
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

void settle_forward(const Ty *ref);                     // `_Forward.settle`, below
const Val *default_there(const Comp *c);                // `_DefaultToRead.value`, below
[[noreturn]] void say_again(const Unit &unit, Mem *m);  // below, with the kinds of refusal
// `_Forward.resolved()`: the type a reference names. Where the reading of that type is refused, that refusal again.
const Ty *resolved(const Ty *ref, Mem *m) {
  settle_forward(ref);
  Ty *const *found = ref->registry->find(ref->target);
  if (ref->unit && ref->unit->refused && (!found || !*found || *found == ref)) say_again(*ref->unit, m);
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
// Whether that is there by now, of itself.
bool is_there(const Ty *ref) {
  Ty *const *found = ref->registry->find(ref->target);
  return found && *found && *found != ref;
}
bool ready(const Ty *ref) {
  settle_forward(ref);
  return is_there(ref);
}
// `schema.Way`: a way along references, from each to what it names. It ends at a type, or comes back to where it has been, for
// definitions may lead in a circle: that is what is asked here, and never how many steps there were, for a module may have a
// chain of any length. One place is kept in mind, and after twice as many steps each time a later one (Brent).
class Way {
 public:
  // Whether the way goes on at `kind`, which it has come to: not where it is back there.
  bool on(const Ty *kind) {
    if (kind == mark_) return false;
    if (left_ == 0) {
      mark_ = kind;
      left_ = stretch_;
      stretch_ *= 2;
    }
    --left_;
    return true;
  }

 private:
  const Ty *mark_ = nullptr;
  std::size_t left_ = 0;
  std::size_t stretch_ = 1;
};
// `schema.resolve`: the type a chain of references names.
const Ty *resolve(const Ty *kind, Mem *m) {
  for (Way way; way.on(kind);) {
    if (kind->k != TK::Forward) return kind;
    kind = resolved(kind, m);
  }
  throw asn1_error(m, S("a chain of type references never reaches a type -- a reference cycle", m));
}
bool is_asn1_error(const Crash &c) { return c.type == "Asn1Error" || c.type == "IncompleteReference"; }
// `_as_far`: the type `built` names, as far as its references lead by now.
const Ty *as_far(const Ty *built, Mem *m) {
  try {
    for (Way way; built && built->k == TK::Forward && way.on(built);) built = resolved(built, m);
  } catch (const Crash &c) {
    if (!is_asn1_error(c)) throw;
  }
  return built;
}
// `_Forward.defined()`: what a reference names, or, of a type under a constraint that is still to be read
// (`Lowerer::once_built`), the type constrained: a constraint leaves its tags, and what a value of it is written as, what
// they are.
const Ty *defined_as(const Ty *ref, Mem *m) {
  return ref->unit && ref->unit->of && !is_there(ref) ? ref->unit->of : resolved(ref, m);
}
// `_defined`: the type `built` names, as far as its references lead by now, but for the constraints that are still to be
// read.
const Ty *defined(const Ty *built, Mem *m) {
  try {
    for (Way way; built && built->k == TK::Forward && way.on(built);) built = defined_as(built, m);
  } catch (const Crash &c) {
    if (!is_asn1_error(c)) throw;
  }
  return built;
}
// `_resolved`: a recursive reference's target once that is built; any other type itself.
const Ty *known(const Ty *built, Mem *m) {
  const Ty *there = as_far(built, m);
  return there && there->k == TK::Forward ? built : there;
}

// `_shown_by`: the type whose tag an encoding of `kind` begins with: `kind` itself, or what a reference without a tag of
// its own names.
[[noreturn]] void no_end(const Ty *ref, Mem *m) {
  S msg(ref->name, m);
  msg += " is defined only as a reference to itself";
  throw Crash{S("IncompleteReference", m), std::move(msg)};
}
const Ty *shown_by(const Ty *kind, Mem *m) {
  const Ty *first = kind;
  for (Way way; way.on(kind);) {
    if (kind->k != TK::Forward || !kind->tags.empty()) return kind;
    kind = defined_as(kind, m);
  }
  no_end(first, m);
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
    case TK::Forward: {
      // An IMPLICIT tag on the way is constructed where what it is on is, so only a type or an EXPLICIT one ends the way.
      const OwnTag *shown = nullptr;
      const Ty *kind = t;
      for (Way way; way.on(kind);) {
        kind = defined_as(kind, m);
        if (kind->k != TK::Forward ||
            std::any_of(kind->tags.begin(), kind->tags.end(), [](const OwnTag &own) { return own.ex; })) {
          Tag below = base_tag(kind, m);
          if (!shown) return below;
          return Tag{shown->cls, S(shown->number, m), below.constructed};
        }
        if (!shown && !kind->tags.empty()) shown = &kind->tags[0];
      }
      no_end(t, m);
    }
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
  if (t->k == TK::Forward) return base_tag(shown_by(t, m), m);
  return untagged_tag(t, m);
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
  Tag t{UNIVERSAL, S(m)};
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
    const Ty *target = shown_by(t, m);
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

// A tag as X.680 8.6 tells it from another: by its class and its number.
using TagKey = std::pair<int, std::string_view>;
struct TagHash {
  std::size_t operator()(const TagKey &tag) const noexcept {
    return std::hash<std::string_view>()(tag.second) * 4 + static_cast<std::size_t>(tag.first);
  }
};
// The tags that an encoding of a CHOICE without one of its own can begin with, and whether that can be one this version
// does not name (`_UNNAMED`) or whatever tag its value has (`_ANY`).
struct Tags : Obj {
  explicit Tags(Mem *m) : list(m), each(m) {}
  V<Tag> list;
  std::pmr::unordered_set<TagKey, TagHash> each;
  const Tag *least = nullptr, *greatest = nullptr;  // in the canonical order of X.680 8.6
  bool unnamed = false, any = false;
};
// What was told of the components of a SEQUENCE or SET, or of the alternatives of a CHOICE, for the type and all its
// copies (`Asn1Type.told`).
struct Parts : Obj {
  explicit Parts(Mem *m) : flat(m), at(m), unread(m) {}
  const Comp *named(std::string_view name) const {
    const auto found = at.find(name);
    return found == at.end() ? nullptr : flat[found->second].c;
  }
  V<Flat> flat;  // `flat_components`
  std::pmr::unordered_map<std::string_view, std::size_t> at;  // where each of them is, by its name
  mutable const Tags *shown = nullptr;  // `shown_tags` of a CHOICE without a tag
  // `_unread`: the components whose DEFAULTs may still be to be read, the first last, once they are `sought`.
  mutable V<const Comp *> unread;
  mutable bool sought = false;
};
const Parts &parts_of(const Ty *t, Pool &pool) {
  const Obj *&told = t->comps.told();
  if (!told) {
    Parts *made = pool.make<Parts>(pool.mem());
    flat_components(t->comps, made->flat);
    for (std::size_t k = 0; k < made->flat.size(); ++k) made->at.insert_or_assign(made->flat[k].c->name, k);
    told = made;
  }
  return *static_cast<const Parts *>(told);
}
// The same of an enumeration's items, or of the numbers or the bits that a type names.
struct Numbers : Obj {
  explicit Numbers(Mem *m) : named(m), items(m), added(m), sorted(m), alike(m) {}
  std::pmr::unordered_map<std::string_view, const S *> named;  // `Primitive.named`: the number of each identifier
  std::pmr::unordered_set<std::string_view> items, added;      // the numbers of the items; those of the additions
  V<const NamedNum *> sorted;  // `_root_items`, or the numbers or bits: in the order of their names
  mutable std::pmr::unordered_set<const Numbers *> alike;  // the others it was compared with, and has the same as
};
const Numbers &numbers_of(const Ty *t, Pool &pool) {
  const Common<NamedNum> &named = t->universal == 10 ? t->enumeration : t->numbers;
  const Obj *&told = named.told();
  if (!told) {
    Numbers *made = pool.make<Numbers>(pool.mem());
    for (const Common<NamedNum> *some : {&t->enumeration, &t->enum_extension, &t->numbers})
      for (const NamedNum &item : *some) made->named.insert_or_assign(item.name, &item.number);
    for (const auto &[name, number] : made->named) made->items.insert(*number);
    for (const NamedNum &item : t->enum_extension) made->added.insert(item.number);
    for (const NamedNum &item : named) made->sorted.push_back(&item);
    std::sort(made->sorted.begin(), made->sorted.end(),
              [](const NamedNum *a, const NamedNum *b) { return a->name < b->name; });
    told = made;
  }
  return *static_cast<const Numbers *>(told);
}
// What the rules on tags see of one member: what it is called, and what an encoding of it can begin with.
struct Shown {
  Shown(S name, Mem *m) : called(std::move(name)), one{UNIVERSAL, S(m)} {}
  std::span<const Tag> tags() const { return of ? std::span<const Tag>(of->list) : std::span<const Tag>(&one, single); }
  S called;
  Tag one;                   // its tag, where it is a `single` one,
  std::size_t single = 0;
  const Tags *of = nullptr;  // or those of the CHOICE that it is of
  bool unnamed = false, any = false;
};
// The canonical order of tags (X.680 8.6).
bool below(const Tag &a, const Tag &b) {
  return a.cls != b.cls ? a.cls < b.cls : big_cmp(a.number, b.number) < 0;
}
// `_LATER`.
Shown later_version(Mem *m) {
  Shown s(S("what a later version adds", m), m);
  s.unnamed = true;
  return s;
}
// `_marks(comp)`: an untagged open type begins with any tag, an alternative a later version adds to an untagged CHOICE
// (X.680 29.9) with one this version does not name, and an untagged CHOICE with what an alternative of it does.
void mark(Tags &s, const Comp *c, Mem *m) {
  if (c->has_tag) return;  // which is what it begins with, whatever its type may be
  const Ty *kind = shown_by(c->type, m);
  if (!kind->tags.empty()) return;
  if (kind->k == TK::OpenType) s.any = true;
  if (kind->k != TK::Choice) return;
  if (kind->extensible) s.unnamed = true;
  for (const Comp *alt : kind->comps) mark(s, alt, m);
}
// `_shown_tags(comp)`, with what the component is called. Those of an untagged CHOICE, which has any number of them, are
// kept for the next that has it for its type.
Shown shown_tags(const Comp *c, Pool &pool) {
  Mem *m = pool.mem();
  S called(m);
  put_repr(called, c->name);
  Shown s(std::move(called), m);
  if (outer_tag(c, s.one, m)) {
    s.single = 1;
    return s;
  }
  const Ty *kind = shown_by(c->type, m);
  if (kind->k == TK::OpenType) {
    s.any = true;
    return s;
  }
  const Parts &parts = parts_of(kind, pool);
  if (!parts.shown) {
    Tags *shown = pool.make<Tags>(m);
    V<const Ty *> in_progress(m);
    expected_tags(c, shown->list, in_progress, m);
    mark(*shown, c, m);
    for (const Tag &tag : shown->list) {
      shown->each.insert({tag.cls, tag.number});
      if (!shown->least || below(tag, *shown->least)) shown->least = &tag;
      if (!shown->greatest || below(*shown->greatest, tag)) shown->greatest = &tag;
    }
    parts.shown = shown;
  }
  s.of = parts.shown;
  s.unnamed = s.of->unnamed;
  s.any = s.of->any;
  return s;
}
// `_are_distinct`: whether no two of `run` show one tag, nor any of them one that can be any. The widest, which a CHOICE
// used any number of times can be, is looked up and not gone through.
bool are_distinct(const V<const Shown *> &run, Mem *m) {
  const Shown *widest = nullptr;
  bool unnamed = false;
  for (const Shown *s : run) {
    if (s->any || (s->unnamed && unnamed)) return false;
    unnamed = unnamed || s->unnamed;
    if (s->of && (!widest || s->of->list.size() > widest->of->list.size())) widest = s;
  }
  std::pmr::unordered_set<TagKey, TagHash> seen(m);
  for (const Shown *s : run) {
    if (s == widest) continue;
    for (const Tag &tag : s->tags()) {
      const TagKey key{tag.cls, tag.number};
      if ((widest && widest->of->each.count(key)) || !seen.insert(key).second) return false;
    }
  }
  return true;
}
// `_hold_distinct`: two members of `run` that show one tag are refused. A tag that can be any is no other member's to
// share.
void hold_distinct(std::string_view name, const V<const Shown *> &run, const char *clause, Mem *m) {
  if (run.size() < 2 || are_distinct(run, m)) return;
  auto open = std::find_if(run.begin(), run.end(), [](const Shown *s) { return s->any; });
  if (open != run.end()) {
    auto other = std::find_if(run.begin(), run.end(), [&](const Shown *s) { return s->called != (*open)->called; });
    S msg(name, m);
    msg += ": ";
    msg += (*open)->called;
    msg += " is an open type without a tag, which begins with whatever tag its value has, so nothing tells it from ";
    msg += (other == run.end() ? *open : *other)->called;
    msg += " (X.681 14.2)";
    throw asn1_error(m, std::move(msg));
  }
  std::pmr::unordered_map<TagKey, const Shown *, TagHash> shown(m);  // the first with each
  const Shown *unnamed = nullptr;
  auto both = [&](const Shown *first, const Shown *again) {
    S msg(name, m);
    msg += ": ";
    msg += first->called;
    msg += " and ";
    msg += again->called;
    return msg;
  };
  for (const Shown *at : run) {
    for (const Tag &tag : at->tags()) {
      const Shown *first = shown.try_emplace({tag.cls, tag.number}, at).first->second;
      if (first == at) continue;
      S msg = both(first, at);
      msg += " share the tag ";
      put_tag(msg, tag);
      msg += " (X.680 ";
      msg += clause;
      msg += ")";
      throw asn1_error(m, std::move(msg));
    }
    if (!at->unnamed) continue;
    if (unnamed) {
      S msg = both(unnamed, at);
      msg += " can each begin with a tag this version does not name, so nothing tells them apart (X.680 52.7)";
      throw asn1_error(m, std::move(msg));
    }
    unnamed = at;
  }
}
// `_hold_ascending`: an addition to a SET or CHOICE whose tag does not come after those of the additions before it, in
// the canonical order of X.680 8.6.
void hold_ascending(std::string_view name, const V<const Shown *> &additions, const char *clause, Mem *m) {
  const Shown *last = nullptr;
  const Tag *greatest = nullptr;
  for (const Shown *added : additions) {
    const Tag *least = added->of ? added->of->least : added->single ? &added->one : nullptr;
    if (!least) continue;
    if (last && below(*least, *greatest)) {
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
    greatest = added->of ? added->of->greatest : least;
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
void check_tags(const Ty *t, Pool &pool) {
  Mem *m = pool.mem();
  struct Mark {
    bool optional, addition;
  };
  V<Shown> shown(m);
  V<Mark> marks(m);
  V<const Shown *> run(m);
  if (t->k == TK::Choice) {
    for (const Comp *alt : t->comps) {
      shown.push_back(shown_tags(alt, pool));
      marks.push_back(Mark{false, alt->extension});
    }
    if (t->extensible) shown.push_back(later_version(m));
  } else {  // `_listed`
    const V<Flat> &flat = parts_of(t, pool).flat;
    std::size_t at = t->extensible ? insertion_point(flat, t->trailing) : flat.size() + 1;
    for (std::size_t k = 0; k <= flat.size(); ++k) {
      if (k == at) {
        shown.push_back(later_version(m));
        marks.push_back(Mark{false, true});
      }
      if (k == flat.size()) break;
      shown.push_back(shown_tags(flat[k].c, pool));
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
void choice_post_init(Ty *choice, Pool &pool) {
  for (const Comp *alt : choice->comps)
    if (alt->has_tag && !alt->ex && alt->type->k == TK::Choice && alt->type->tags.empty()) {
      Mem *m = pool.mem();
      S msg(choice->name, m);
      msg += ": alternative ";
      put_repr(msg, alt->name);
      msg += " tags a CHOICE implicitly; X.680 31.2.7 requires EXPLICIT";
      throw asn1_error(m, std::move(msg));
    }
  try {
    check_tags(choice, pool);
    choice->tags_checked = true;
  } catch (const Crash &c) {
    if (c.type != "IncompleteReference") throw;
    choice->tags_checked = false;
  }
}

// --- the type inventory (corpus.py) --------------------------------------------------------------------------------

// The octets a part of a type has at most where it stands in the type's shape (`_LONG_PART`). A longer one -- a constraint,
// the items of an enumeration, the components, a column or a table: what types share that one definition makes of another --
// is a line of its own in the inventory, and each type has the digest of it.
#ifndef BCIR_AL_LONG_PART
#define BCIR_AL_LONG_PART 1024
#endif

// `_Shapes`.
class Inventory {
 public:
  explicit Inventory(Mem *m) : m_(m), memo_(m), parts_(m), long_(m), active_(m) {}
  // The long parts of the shapes made so far, a line each, by digest.
  V<S> take_long() {
    std::sort(long_.begin(), long_.end());
    long_.erase(std::unique(long_.begin(), long_.end()), long_.end());
    return std::move(long_);
  }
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
    // What a constraint makes of a type that contains it is told by the reference to it alone.
    const Ty *under = t->k == TK::Forward && t->narrowed ? resolved(t, m_) : t;
    if (under->constraint)
      part(out, under->constraint, [&](S &text) {
        text.push_back('(');
        put_con(text, under->constraint);
        text.push_back(')');
        beyond(text, under->constraint);
      });
    if (under->has_table_values) {  // the column its value is to be in (X.682 10.6)
      among(out, under->table_values, under->table_extensible);
      if (const Relation *of = under->relation) {  // and what selects its rows
        out += "by ";
        out += of->field;
        related(out, of, of->table);
        out.push_back(' ');
      }
    }
    // The place that a type leads back to itself from may give it others than it has elsewhere, or none.
    while (under->k == TK::Forward) under = resolved(under, m_);
    if (under->instructions)
      for (const Jer *made : under->instructions->of) instructed(out, made);
    switch (t->k) {
      case TK::Forward:
        out += "->";
        out += t->target;
        return out;
      case TK::Primitive:
        out.push_back('U');
        put_int(out, t->universal);
        if (t->has_enum) part(out, &t->enumeration.all(), [&](S &text) { enumeration(text, t); });
        if (t->named_bits()) out += "{bits}";
        if (t->contains) {  // X.682 11: the contents constraint, which `constraint` does not hold
          out.push_back('<');
          said(out, t->reference);
          sub(out, t->contains);
          out.push_back('>');
        }
        if (t->has_encoded_by)
          part(out, &t->encoded_by.all(), [&](S &text) {
            text.push_back('/');
            for (std::size_t k = 0; k < t->encoded_by.size(); ++k) {
              if (k) text.push_back('.');
              text += t->encoded_by[k];
            }
          });
        return out;
      case TK::SequenceOf:
      case TK::SetOf:
        out += "of(";
        said(out, t->identifier);  // what an item is called, in a value and in XER
        said(out, t->reference);
        sub(out, t->element);
        out.push_back(')');
        return out;
      case TK::OpenType:
        if (t->has_field) out += t->field;
        if (t->has_value_field) {
          out.push_back('=');
          out += t->value_field;
        }
        related(out, t->relation, t->table);
        return out;
      default: break;
    }
    // `components or alternatives`: an empty SEQUENCE or SET has neither, and prints as its head alone
    bool members = t->k == TK::Choice || !t->comps.empty();
    if (!members) return out;
    if (t->extensible) out.push_back('+');
    if (t->trailing) put_int(out, t->trailing);
    part(out, &t->comps.all(), [&](S &text) { members_of(text, t->comps); });
    return out;
  }

 private:
  // `part`: what `text` writes, which is all that depends on the object `whole`, or what stands for it.
  template <class Text> void part(S &out, const void *whole, Text &&text) {
    const auto known = parts_.find(whole);
    if (known != parts_.end()) {
      out += known->second;
      return;
    }
    S written(m_);
    text(written);
    if (written.size() <= BCIR_AL_LONG_PART) {
      out += written;
      return;
    }
    S digest("#", m_);
    digest += sha16(written, m_);
    out += digest;
    S line(digest, m_);
    line += " = ";
    line += written;
    long_.push_back(std::move(line));
    parts_.insert_or_assign(whole, std::move(digest));  // one that leads back to itself was written within itself
  }
  void members_of(S &out, const V<Comp *> &members) {
    out.push_back('(');
    for (std::size_t k = 0; k < members.size(); ++k) {
      const Comp *c = members[k];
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
        put_inv_value(out, c->unread ? c->unread->value : c->def);
      }
      if (c->has_group && !c->group.empty()) {
        out += "G=";
        for (std::size_t j = 0; j < c->group.size(); ++j) {
          if (j) out.push_back(',');
          out += c->group[j]->name;
        }
      }
      instructed(out, c->called);
    }
    out.push_back(')');
  }
  // `_instructed`: a JER encoding instruction (X.697 14 to 19), which no other rule sees, by its word, and what it says
  // besides: the string that a NAME gives, or the keyword, and those that a TEXT gives, each to its identifier or to ALL.
  void instructed(S &out, const Jer *made) {
    if (!made || made->off) return;
    out.push_back('[');
    out += kJerWords[made->kind];
    part(out, made, [&](S &text) {
      for (std::size_t k = 0; k < made->changes.size(); ++k) {
        const Jer::Change &change = made->changes[k];
        text.push_back(k ? ',' : ' ');
        if (made->kind != kJerName) {
          text += change.of;
          text.push_back('=');
        }
        if (change.keyword) text += change.to;
        else put_repr(text, change.to);
      }
    });
    out.push_back(']');
  }
  static void listed(S &out, const V<S> &names) {
    for (std::size_t k = 0; k < names.size(); ++k) {
      if (k) out.push_back(',');
      out += names[k];
    }
  }
  // `_said`: what something is called, where the notation says that.
  static void said(S &out, std::string_view name) {
    if (name.empty()) return;
    out += name;
    out += ' ';
  }
  // A cell of a table: a type by its shape, a value by its value, and a value set by its class, its text and what that
  // only names.
  void cell(S &out, const Cell &c) {
    if (c.ty) {
      sub(out, c.ty);
    } else if (c.con) {
      out += class_name(c.con);
      out.push_back(':');
      put_con(out, c.con);
      beyond(out, c.con);
    } else {
      put_inv_value(out, c.val);
    }
  }
  // The cells of a column, as a set, with a `+` where there may be more.
  void among(S &out, const V<Cell> &column, bool extensible) {
    out += extensible ? "in+" : "in";
    part(out, &column, [&](S &text) {
      V<S> cells(m_);
      for (const Cell &c : column) {
        S one(m_);
        cell(one, c);
        cells.push_back(std::move(one));
      }
      std::sort(cells.begin(), cells.end());
      text.push_back('{');
      listed(text, cells);
      text.push_back('}');
    });
  }
  // `beyond`: what the text of a constraint only names: the shape of each type in it (X.680 51.6, X.682 11), and what each
  // element that takes its values from objects takes (X.681 15.7, 15.8).
  void beyond(S &out, const Con *constraint) {
    elements(constraint, [&](const Con *one) {
      if ((one->k == CK::OfType || one->k == CK::Containing) && one->type) {
        out.push_back('<');
        said(out, one->reference);
        sub(out, one->type);
        out.push_back('>');
      } else if (one->k == CK::Unmod && one->taken) {
        among(out, one->column, one->open_ended);
      }
    });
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
  // `related`: what an open type, or a value field, is related to and by which `table` (X.682 10): the components, each
  // with a `^` for every SEQUENCE or SET that its at-notation goes up, and their fields; the class with its identifier
  // fields; and each row's cells, the rows as a set.
  void related(S &out, const Relation *of, const Table *table) {
    out.push_back('<');
    for (std::size_t k = 0; of && k < of->governing.size(); ++k) {
      if (k) out.push_back(',');
      if (!of->levels.empty()) out.append(static_cast<std::size_t>(of->levels[k]), '^');
      for (std::size_t j = 0; j < of->governing[k].size(); ++j) {
        if (j) out.push_back('.');
        out += of->governing[k][j];
      }
    }
    out.push_back(':');
    if (of) listed(out, of->fields);
    out.push_back('>');
    if (!table) return;
    out += table->object_class;
    if (!table->identifiers.empty()) {
      out.push_back('[');
      listed(out, table->identifiers);
      out.push_back(']');
    }
    if (table->extensible) out.push_back('+');
    part(out, table, [&](S &text) { rows_of(text, table); });
  }
  void rows_of(S &out, const Table *table) {
    V<S> cells(m_);
    for (const Row *row : table->rows) {
      V<std::size_t> order(m_);
      for (std::size_t k = 0; k < row->fields.size(); ++k) order.push_back(k);
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return row->fields[a] < row->fields[b]; });
      S text(m_);
      for (std::size_t j = 0; j < order.size(); ++j) {
        if (j) text.push_back(';');
        text += row->fields[order[j]];
        text.push_back('=');
        said(text, row->cells[order[j]].reference);  // what the type is written as in the object
        cell(text, row->cells[order[j]]);
      }
      cells.push_back(std::move(text));
    }
    std::sort(cells.begin(), cells.end());
    out.push_back('{');
    for (std::size_t k = 0; k < cells.size(); ++k) {
      if (k) out.push_back('|');
      out += cells[k];
    }
    out.push_back('}');
  }

  Mem *m_;
  std::pmr::unordered_map<const Ty *, S> memo_;
  std::pmr::unordered_map<const void *, S> parts_;  // what stands for a long part, by object
  V<S> long_;
  V<const Ty *> active_;
};


// --- the lowering's environment ------------------------------------------------------------------------------------

class Lowerer;
struct Lowered;
// An imported module as the lowering sees it: a lowered one (`LoweredModule`), or a sibling lowered beside this one
// (`_Sibling`), whose types its own lowerer builds when first asked for, until all of those are run (`all_run`).
struct ModRef : Obj {
  Lowered *lowered = nullptr;
  Lowerer *sibling = nullptr;
};
using Env = OMap<ModRef *>;

class Index;
struct Lowered : Obj {
  explicit Lowered(Mem *m) : name(m), identified(m) {}
  S name;
  const LNode *node = nullptr;
  Registry *types = nullptr;  // module.types
  Index *index = nullptr;     // what its text says of names, for the modules that import from it
  Env *imports = nullptr;
  ModRef *ref = nullptr;  // what a module that is lowered after it holds of it
  long long size = 0;     // how many types, values and elements of constraints its definitions stand for
  // What its IMPORTS identifies a module by where a value reference is in that: the SymbolsFromModule, and the arcs.
  V<std::pair<const LNode *, V<S>>> identified;
};

// One dummy bound by an instantiation (X.683 9.7): a node for a type, a value (PreLowered) or a value set (a
// constrained governor), a name for a class, an object or an object set.
struct Binding : Obj {
  explicit Binding(Mem *m) : name(m), key(m) {}
  PK kind = PK::Type;
  const LNode *node = nullptr;
  bool has_name = false;
  S name;
  S key;
  // `_Use`: what stands for a dummy where its template is read for what it is used as (`uses`): it does for every use, and
  // `fits` has a bit for each kind of thing the dummy can stand for in all of them (X.683 8.5). What it governs is read as
  // of `kind`, a class or a type.
  bool use = false;
  mutable unsigned fits = ~0u;
};
// What the dummies of a template stand for, in the order of its list.
struct Bindings : OMap<Binding *> {
  explicit Bindings(Pool &pool) : OMap<Binding *>(pool), pool_(&pool) {}
  // `_Trial`: each of `dummies` bound to what it is used as, when it is first asked for.
  Bindings(Pool &pool, const OMap<std::size_t> &dummies, PK reads) : Bindings(pool) {
    dummies_ = &dummies;
    reads_ = reads;
  }
  bool none() const { return !size() && !dummies_; }
  const Binding *get(std::string_view name) const {
    if (Binding *const *found = find(name)) return *found;
    if (!dummies_ || !dummies_->has(name)) return nullptr;
    Binding *b = pool_->make<Binding>(pool_->mem());
    LNode *itself = lnode(A::TypeRef, *pool_);
    itself->s = name;
    b->kind = reads_;
    b->node = itself;
    b->has_name = b->use = true;
    b->name = name;
    const_cast<Bindings *>(this)->set(name, b);
    return b;
  }

 private:
  Pool *pool_;
  const OMap<std::size_t> *dummies_ = nullptr;
  PK reads_ = PK::Type;
};

// The census run: the arena, the pool, the X.681 useful classes and the INTEGER every SIZE bound is read against.
struct Run {
  Run(Mem *m) : mem(m), pool(m), predefined(pool) {}
  Mem *mem;
  Pool pool;
  OMap<const LNode *> predefined;
  Ty *integer = nullptr, *real_base = nullptr;  // real_base: the base of a REAL, INTEGER (2 | 10) (X.680 21.5)
  Ty *object_identifier = nullptr;  // what the value after ENCODED BY is of (X.682 11.2)
  Ty *a_pattern = nullptr;          // and the one after PATTERN: a UniversalString, any character (X.680 51.9.2)
  Ty *utf8_string = nullptr, *ia5_string = nullptr;  // what the string of an encoding instruction is read as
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
  } else if (node && node->k == A::Prefixed) {  // tagged where the type after the prefix is (X.680 25.2)
    p = peel_tag(node->c1, pool);
    if (p.tagged) {
      LNode *bare = copy_node(node, pool);
      bare->c1 = const_cast<LNode *>(p.inner);
      node = bare;
    }
    p.inner = node;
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
    case A::Prefixed: return "Prefixed";
    case A::JerInstruction: return "JerInstruction";
    case A::JerChange: return "tuple";
    case A::TargetedInstruction: return "TargetedInstruction";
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
// `_with_its_table(node)`: `x` with a table constraint that comes after another constraint of a class's field given to the
// field, as one that comes first is (X.682 10.1). It keeps its place among the constraints.
const LNode *with_its_table(const LNode *x, Pool &pool) {
  for (LNode *c : x->l1) {
    if (!c || c->k != A::TableConstraint) continue;
    LNode *field = copy_node(x->c1, pool), *out = copy_node(x, pool);
    field->c1 = c;
    out->c1 = field;
    return out;
  }
  return x;
}
// `_beneath(node)`: the type a node is, under its tags, encoding prefixes and constraints and the mark of a dummy: a field
// of a class with its table, given a `pool` to make that in.
const LNode *beneath(const LNode *x, Pool *pool = nullptr) {
  while (x && (x->k == A::Tagged || x->k == A::Prefixed || x->k == A::Constrained || x->k == A::DummyType))
    x = (pool && x->k == A::Constrained ? with_its_table(x, *pool) : x)->c1;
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
// `_is_dummy(node)`: whether the type a tag is written over is a dummy reference, constrained or not, and under an encoding
// prefix or none.
bool is_dummy(const LNode *x) {
  while (x && (x->k == A::Constrained || x->k == A::Prefixed)) x = x->c1;
  return x && (x->k == A::DummyType || (x->k == A::PreLowered && x->pk == PK::Type && x->f1));
}
// `_in_a_string(item)`: whether the value `x` may stand in a CharacterStringList (X.680 41.8): a string, a character by its
// cells or a reference, and no list.
bool in_a_string(const LNode *x) {
  if (x->k != A::BracedValue) return x->k != A::IntValue;
  return std::all_of(x->l1.begin(), x->l1.end(), [](const LNode *cell) { return cell->k == A::IntValue; });
}
// `_target(node)`: what a JER encoding control section calls the types of the kind of `x`, written in place (X.697
// 12.3.1), or the empty string.
std::string_view target_of(const LNode *x) {
  switch (x->k) {
    case A::Builtin: return x->s == "ENUMERATED" || x->s == "OCTET STRING" ? std::string_view(x->s) : std::string_view();
    case A::SequenceType: return "SEQUENCE";
    case A::SetOfType: return "SET OF";
    case A::ChoiceType: return "CHOICE";
    default: return {};
  }
}
// Which of the kinds of JER encoding instructions the one written `x` is.
std::size_t jer_kind(const LNode *x) {
  return static_cast<std::size_t>(std::find(std::begin(kJerWords), std::end(kJerWords), std::string_view(x->s)) -
                                  std::begin(kJerWords));
}
// `_reference_name(node)`: the type reference a node is written as under its tags and constraints, or the empty string.
std::string_view reference_name(const LNode *x) {
  x = beneath(x);
  if (x && x->k == A::PreLowered) return x->s3;
  return x && x->k == A::TypeRef ? std::string_view(x->s) : std::string_view();
}
// `_reference_itself(node)`: the type reference that a node is, its prefixes aside: the name that XML has for a value of it
// (X.680 26.10, X.681 14.12). It is empty for any other type, a constrained reference too, which has the name of Table 4
// there. A dummy is what its actual is (X.683 9.7).
std::string_view reference_itself(const LNode *x) {
  while (x->k == A::Tagged || x->k == A::Prefixed || x->k == A::DummyType) x = x->c1;
  if (x->k == A::PreLowered && x->c2) return reference_itself(x->c2);
  return x->k == A::TypeRef ? std::string_view(x->s) : std::string_view();
}
// `_names_a_value(name)`: whether `name`, or `Module.name`, is a valuereference and no typereference (X.680 12.2, 12.4).
bool names_a_value(std::string_view name) {
  std::size_t dot = name.rfind('.');
  if (dot != std::string_view::npos) name.remove_prefix(dot + 1);
  return !name.empty() && name[0] >= 'a' && name[0] <= 'z';
}
// `_render_name(node)`: the name SEQUENCE OF / SET OF is given for its element.
void put_render_name(S &out, const LNode *x) {
  while (x && (x->k == A::DummyType || x->k == A::Prefixed)) x = x->c1;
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

// A kind of assignment that a name may be of, or either of two, or any.
struct Kinds {
  Kinds(A kind) : Kinds(kind, kind) {}
  Kinds(A first, A second) : Kinds(first, second, second) {}
  Kinds(A first, A second, A third) : one(first), other(second), third_one(third) {}
  static Kinds any() {
    Kinds kinds(A::Name);
    kinds.all = true;
    return kinds;
  }
  bool has(A kind) const { return all || kind == one || kind == other || kind == third_one; }
  A one, other, third_one;
  bool all = false;
};
struct Fits;
// `_Index`: what the text of a module says of names, each looked up and not searched for. It is one for all that read the
// module, its own lowerer and those of the modules that import from it.
void references(const LNode *x, V<S> &names, Mem *m);
class Index : public Obj {
 public:
  Index(const LNode *module, Pool &pool, Mem *m)
      : node(module), types(pool), classes(pool), objects(pool), object_sets(pool), parameterized(pool), held(pool),
        makers(pool), modules(m), assigned_(m), groups_(m), by_reference_(m), listed_(m), braced_(m), exported_(m),
        all_exported_(!module->hss) {
    for (const LNode *a : module->l2) {
      assigned_.try_emplace(a->s, a);  // a name is assigned once: the parser refuses it twice
      if (a->k == A::TypeAssignment) types.set(a->s, a->c1);
      else if (a->k == A::ClassAssignment) classes.set(a->s, a);
      else if (a->k == A::ObjectAssignment) objects.set(a->s, a);
      else if (a->k == A::ObjectSetAssignment) object_sets.set(a->s, a);
      else if (a->k == A::ParameterizedAssignment) parameterized.set(a->s, a);
    }
    for (const LNode *item : module->l1) {
      modules.push_back(item->s);
      groups_.try_emplace(item->s, item);
      V<S> names(m);
      references(item, names, m);
      if (!names.empty()) by_reference_.insert(item->s);
      for (const S &name : item->ss) listed_[name].push_back(item->s);
      for (const LNode *name : item->l1) braced_[name->s].push_back(item->s);
    }
    for (const S &name : module->ss) exported_.insert(name);
  }
  // The assignment of `kind` the module makes under `name`, nullptr where it makes none.
  const LNode *assigned(std::string_view name, Kinds kind) const {
    const auto at = assigned_.find(name);
    return at != assigned_.end() && kind.has(at->second->k) ? at->second : nullptr;
  }
  // The module of each place at which its IMPORTS lists `name`; and of those that write it with braces (X.683 9.1).
  std::span<const std::string_view> listed(std::string_view name) const { return at_places(listed_, name); }
  std::span<const std::string_view> braced(std::string_view name) const { return at_places(braced_, name); }
  // The modules its IMPORTS lists `name` from, each once.
  V<std::string_view> sources(std::string_view name, Mem *m) const {
    V<std::string_view> out(m);
    for (std::string_view module : listed(name))
      if (std::find(out.begin(), out.end(), module) == out.end()) out.push_back(module);
    return out;
  }
  // Whether other modules may refer to `name` in it: where it lists what it EXPORTS, only what it lists (X.680 13.13 b,
  // 13.14).
  bool exports(std::string_view name) const { return all_exported_ || exported_.count(name); }
  // What its IMPORTS takes from `module`, or nullptr; and whether it identifies that by a value reference, or with one in
  // the object identifier (13.9).
  const LNode *group(std::string_view module) const {
    const auto at = groups_.find(module);
    return at == groups_.end() ? nullptr : at->second;
  }
  bool by_reference(std::string_view module) const { return by_reference_.count(module) != 0; }

  const LNode *node;
  OMap<const LNode *> types, classes, objects, object_sets, parameterized;  // its assignments by kind and name
  // Those of the last that were found to be ones (`hold_template`), each with what its uses of each dummy let that stand
  // for.
  OMap<OMap<Fits> *> held;
  OMap<ModRef *> makers;  // the module that makes what this one offers by a name, once that was asked for (`maker`)
  V<std::string_view> modules;  // those its IMPORTS takes something from, none of them twice (13.16 e)

 private:
  using Places = std::pmr::unordered_map<std::string_view, V<std::string_view>>;
  static std::span<const std::string_view> at_places(const Places &places, std::string_view name) {
    const auto at = places.find(name);
    return at == places.end() ? std::span<const std::string_view>() : std::span<const std::string_view>(at->second);
  }
  std::pmr::unordered_map<std::string_view, const LNode *> assigned_, groups_;
  std::pmr::unordered_set<std::string_view> by_reference_;
  Places listed_, braced_;
  std::pmr::unordered_set<std::string_view> exported_;
  bool all_exported_;
};
// `arc_number`: the number of the arc that X.660 calls `name` beneath the ones a value has come to, or the empty string.
S arc_number(const V<S> &above, std::string_view name, Mem *m) {
  struct Named {
    std::string_view above, name, number;
  };
  static constexpr Named kNames[] = {
      {"", "itu-t", "0"}, {"", "ccitt", "0"}, {"", "iso", "1"}, {"", "joint-iso-itu-t", "2"},
      {"", "joint-iso-ccitt", "2"},
      {"0", "recommendation", "0"}, {"0", "question", "1"}, {"0", "administration", "2"},
      {"0", "network-operator", "3"}, {"0", "identified-organization", "4"}, {"0", "r-recommendation", "5"},
      {"0", "data", "9"},
      {"1", "standard", "0"}, {"1", "registration-authority", "1"}, {"1", "member-body", "2"},
      {"1", "identified-organization", "3"},
      {"2", "country", "16"}, {"2", "registration-procedures", "17"},
      {"2.17", "module", "1"}, {"2.17", "document-types", "2"}, {"2.17", "asn-1", "3"},
      {"2.17", "international-md", "5"}, {"2.17", "international-organization", "6"}};
  if (above.size() == 2 && above[0] == "0" && above[1] == "0" && name.size() == 1 && name[0] >= 'a' && name[0] <= 'z')
    return big_of(name[0] - 'a' + 1, m);
  std::string_view at = above.empty() ? std::string_view() : std::string_view(above[0]);
  if (above.size() == 2 && at == "2" && above[1] == "17") at = "2.17";
  else if (above.size() > 1) return S(m);
  for (const Named &n : kNames)
    if (n.above == at && n.name == name) return S(n.number, m);
  return S(m);
}
// `number_needed`: why the arc that X.660 calls `name` beneath the arcs `above` does not go by that alone, or the empty
// string where it does. Of each table of arcs but those beneath joint-iso-itu-t it says whether the names may. `root` is
// what the first of the arcs was called before its number, if it was: a name of the root's arcs that X.660 did not give
// them at first lets no name beneath it stand alone.
S number_needed(const V<S> &above, std::string_view name, std::optional<std::string_view> root, Mem *m) {
  if (above.size() == 1 && (name == "r-recommendation" || name == "data")) return S(" (X.660 A.3.2)", m);
  if (!above.empty() && above[0] == "2") return S(name == "country" ? " (X.660 A.5.5)" : " (X.660 A.5.4)", m);
  if (!root || arc_number(V<S>(m), *root, m) == above[0]) return S(m);
  S why(", beneath ", m);
  put_repr(why, *root);
  why += ", a name that arc of the root did not have at first (X.660 A.6.2)";
  return why;
}
// `_numbers`: the arcs `written`, each a number or a name X.660 gives one, or none where one is neither.
void numbers(const V<LNode *> &written, V<S> &arcs, Mem *m) {
  for (const LNode *arc : written) {
    S number = arc->hn ? S(arc->n, m) : arc->c2 ? S(m) : arc_number(arcs, arc->s, m);
    if (number.empty()) return arcs.clear();
    arcs.push_back(std::move(number));
  }
}
// `identifier(oid)`: the arcs of a module's object identifier, its own or the one IMPORTS gives it, where each is a
// number or a name X.660 gives one. None for none, and for one with a value reference in it (`Census::arcs_of`).
void identifier(const LNode *oid, V<S> &arcs, Mem *m) {
  if (oid) numbers(oid->l1, arcs, m);
}
// The arcs of a value that is written as an object identifier's, or as one that may be (`BracedValue`); or nullptr.
const V<LNode *> *arcs_in(const LNode *value) {
  if (value && value->k == A::OidValue) return &value->l1;
  return value && value->k == A::BracedValue && value->p2 ? &value->l2 : nullptr;
}
// `_references`: the value references in an OBJECT IDENTIFIER value as it is written (X.680 32.3), or in what a
// SymbolsFromModule identifies its module by. A name that X.660 gives a number there is none (32.8).
void references(const LNode *x, V<S> &names, Mem *m) {
  if (x && x->k == A::SymbolsFromModule) {
    if (!x->c1 && !x->c2 && x->h2) names.push_back(S(x->s2, m));
    x = x->c1 ? x->c1 : x->c2;
  }
  if (x && x->k == A::OpenTypeValue) x = x->c2;  // an actual parameter with what governs it
  if (x && (x->k == A::RefValue || x->k == A::Name)) {
    const std::size_t dot = x->s.rfind('.'), at = dot == S::npos ? 0 : dot + 1;
    if (at < x->s.size() && x->s[at] >= 'a' && x->s[at] <= 'z') names.push_back(S(x->s, m));
  }
  if (x && x->k == A::ParameterizedRef) {
    names.push_back(x->h2 ? S(x->s2, m) : S(m));
    if (x->h2) names.back() += '.';
    names.back() += x->s;
    for (const LNode *actual : x->l1) references(actual, names, m);
  }
  const V<LNode *> *arcs = arcs_in(x);
  if (!arcs) return;
  V<S> above(m);  // the arcs before this one, as far as they are written: past a value reference, none that has a name
  bool known = true;
  for (const LNode *arc : *arcs) {
    S number = arc->hn ? S(arc->n, m) : arc->c2 || !known ? S(m) : arc_number(above, arc->s, m);
    if (number.empty()) {
      if (arc->c2) references(arc->c2, names, m);
      else names.push_back(S(arc->s, m));
      known = false;
    }
    above.push_back(std::move(number));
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
bool holds_default(const Comp *c, const Val *v, Run &run);         // `schema.holds_default(c, v)`, below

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
// `_Wait`: what is being read needs what `unit` is, which is still being read itself. It is no refusal, so all pass it on:
// to the innermost of what is being read that can wait, a type, a constraint, a DEFAULT or a check, which is read again
// later; or, where nothing on the way can, to `unit` itself, which is then defined in terms of itself and refused in the
// words of its last need, `problem`.
struct Wait {
  Unit *unit;
  S problem;
};
// Of what is refused: that refusal, once more.
[[noreturn]] void say_again(const Unit &unit, Mem *m) {
  const SemErr &why = unit.refusal;
  if (unit.absent) throw NotAtHand{{S(why.message, m), S(why.module, m), S(why.key, m)}};
  throw SemErr{S(why.message, m), S(why.module, m), S(why.key, m)};
}
// `_Unit.held_up`: that what needs `unit` now has to wait, and for which: itself while it is being read, or what that waits
// for, whose words are then the ones that count; none where it can be read. One that was refused stays so: what it needs
// is the same whatever else is read. The words are a view, of the ones given or of a unit's.
struct Waits {
  Unit *unit = nullptr;
  std::string_view problem;
};
Waits held_up(Unit *unit, std::string_view problem, Mem *m) {
  if (unit->refused) say_again(*unit, m);
  for (; !unit->done; unit = unit->needs) {
    if (unit->busy) return Waits{unit, problem};
    if (!unit->needs) return Waits{};
    problem = unit->problem;
  }
  return Waits{};
}
// `_only_itself`: what is wrong with a definition that comes back to itself and to no type on the way.
S only_itself(std::string_view module, const Ty *reference, Mem *m) {
  S msg = cat(m, {"module ", module, ": ", reference->name, " is defined only as a reference to itself ("});
  for (std::size_t k = 0; k < reference->cycle.size(); ++k) {
    if (k) msg += " -> ";
    msg += reference->cycle[k];
  }
  msg += "); a recursive definition has to pass through a SEQUENCE, SET, CHOICE, SEQUENCE OF or SET OF, or it names no type";
  return msg;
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
  built = defined(built, m);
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

// `pdv_name`: which of EXTERNAL, EMBEDDED PDV and CHARACTER STRING the type is, under whatever tags; "" for none. `comps`
// holds pointers, so equal lists are that type's own components, not a SEQUENCE's that reads like it.
std::string_view pdv_named(const Ty *t, const Run &run) {
  if (t && t->k == TK::Sequence)
    for (const Ty *pdv : {run.external, run.embedded_pdv, run.character_string})
      if (t->comps == pdv->comps) return pdv->name;
  return {};
}
bool has_parts(const Ty *t) { return t->k == TK::Sequence || t->k == TK::Set || t->k == TK::Choice; }

// The first that only one of two lists of named numbers has there, the second's if there is one; nullptr for none.
const NamedNum *named_apart(const V<const NamedNum *> &mine, const V<const NamedNum *> &theirs) {
  for (std::size_t k = 0; k < std::max(mine.size(), theirs.size()); ++k) {
    if (k >= theirs.size()) return mine[k];
    if (k >= mine.size() || mine[k]->name != theirs[k]->name || mine[k]->number != theirs[k]->number) return theirs[k];
  }
  return nullptr;
}
// `_item_apart`: the first item that only one of two enumerations has, or has there: those of the root in the order of their
// names, each with its number (X.680 C.3.2.2 c), and then the additions as they are written. "..." where only one of two
// enumerations, SEQUENCEs, SETs or CHOICEs has the marker; nothing for any other two types.
std::optional<std::string_view> item_apart(const Ty *one, const Ty *other, Pool &pool) {
  if (one->k != other->k) return std::nullopt;
  bool marked = one->extensible, theirs = other->extensible;
  if (!has_parts(one)) {
    if (one->k != TK::Primitive || one->universal != 10 || other->universal != 10) return std::nullopt;
    const Numbers &mine = numbers_of(one, pool), &itself = numbers_of(other, pool);
    if (!mine.alike.count(&itself)) {
      if (const NamedNum *item = named_apart(mine.sorted, itself.sorted)) return item->name;
      for (std::size_t k = 0; k < std::max(one->enum_extension.size(), other->enum_extension.size()); ++k) {
        if (k >= other->enum_extension.size()) return one->enum_extension[k].name;
        const NamedNum &item = other->enum_extension[k];
        if (k >= one->enum_extension.size() || one->enum_extension[k].name != item.name ||
            one->enum_extension[k].number != item.number)
          return item.name;
      }
      mine.alike.insert(&itself);
    }
    marked = one->enum_extensible;
    theirs = other->enum_extensible;
  }
  if (marked == theirs) return std::nullopt;
  return "...";
}
// `_one_kind`: whether two types are the same but for what is in them, under their tags, their constraints and the names of
// their numbers or bits (X.680 C.4.2 to C.4.6): an enumeration by its items, and an open type by the field that it is of,
// `ANY DEFINED BY a` being an ANY. What is in two that have types in them is compared once those are read (`Definitions`).
bool one_kind(const Ty *one, const Ty *other, Run &run) {
  if (one->k != other->k) return false;
  if (one->k == TK::Primitive) return one->universal == other->universal && !item_apart(one, other, run.pool);
  if (one->k == TK::OpenType) return one->name == other->name || !(one->has_field || other->has_field);
  if (one->k == TK::SequenceOf || one->k == TK::SetOf) return one->identifier == other->identifier;
  return one->extensible == other->extensible && pdv_named(one, run) == pdv_named(other, run);
}
// `_maps_to`: whether a value of `governor` can stand where one of `wanted` is asked for (X.680 C.4-C.6), as far as the
// types in them do not tell: of two of one kind, of two strings of C.5.2 or the times that are VisibleStrings under a tag
// (46.3, 47.3), and of a GraphicString and an ObjectDescriptor, which is one under a tag (48.3). Which of its values does
// is asked of each (`misfit`).
bool maps_to(const Ty *governor, const Ty *wanted, Run &run) {
  governor = defined(governor, run.mem);
  wanted = defined(wanted, run.mem);
  if (one_kind(governor, wanted, run)) return true;
  if (governor->k != TK::Primitive || wanted->k != TK::Primitive) return false;
  auto group = [](int n) {
    constexpr int kStrings[] = {12, 18, 19, 22, 23, 24, 26, 28, 30};
    if (std::find(std::begin(kStrings), std::end(kStrings), n) != std::end(kStrings)) return 1;
    return n == 7 || n == 25 ? 2 : 0;
  };
  return group(governor->universal) && group(governor->universal) == group(wanted->universal);
}
// `_two_definitions`: the words for two types that are not of one definition, which `said` begins: with the way to where
// they are apart, if that is within them.
S two_definitions(std::string_view said, std::string_view way, std::string_view clause, Mem *m) {
  return cat(m, {said, way.empty() ? "" : ": the two definitions are apart at ", way, " (X.680 ", clause, ")"});
}

// `_Definitions`: which of the types that were compared are of identical definitions (X.680 C.3), whatever tags and
// constraints each has itself (C.4.2, C.4.3).
//
// The standard compares two notations once every name in them is replaced by what it stands for. Here it is what they were
// read as, so nothing is apart that is identical there, but some ways to write other things are one: `lower.py` says which,
// and why.
class Definitions {
 public:
  explicit Definitions(Mem *m) : toward_(m), many_(m) {}

  // `apart`: the way to the first place where the definitions of two types are apart, by the names of components: empty for
  // the types themselves, nothing where they are identical. What leads back to what is being compared is alike there.
  std::optional<S> apart(const Ty *one, const Ty *other, Run &run) {
    struct Forget {  // what was taken for alike on the way may be none, if the whole is not
      Definitions &of;
      bool alike = false;
      ~Forget() {
        if (alike) return;
        of.toward_.clear();
        of.many_.clear();
      }
    } forget{*this};
    V<Place> places(run.mem);
    places.push_back(Place{0, {}});  // that of the types themselves
    std::size_t at = found_apart(one, other, run, places);
    forget.alike = at == kNowhere;
    if (forget.alike) return std::nullopt;
    V<std::string_view> names(run.mem);
    for (; at; at = places[at].in)
      if (!places[at].name.empty()) names.push_back(places[at].name);
    S way(run.mem);
    for (std::size_t k = names.size(); k--;) {
      if (names[k][0] != ' ') way.push_back('.');
      way += names[k];
    }
    return way.empty() ? std::move(way) : S(std::string_view(way).substr(1), run.mem);
  }

 private:
  static constexpr std::size_t kNowhere = static_cast<std::size_t>(-1);
  static constexpr std::string_view kElement = " element";
  struct Place {
    std::size_t in;
    std::string_view name;
  };
  // Two types to compare, and what the place of both is called in the one before it.
  struct Next {
    std::string_view name;
    const Ty *mine, *theirs;
  };
  using Types = V<Next>;
  // The class and number of a tag, if there is one.
  struct Outer {
    bool there = false;
    int cls = 0;
    std::string_view number;
    bool operator==(const Outer &) const = default;
  };
  // `_Part`: a component, an alternative or an element, and what a definition says of it beside its type.
  struct Part {
    std::string_view name;
    bool extension;
    std::size_t bracket;  // which among those of its definition, or 0 if it is in none
    bool optional, has_default;
    Outer tag;  // the outermost
    const Ty *type;
    const Comp *held;  // itself, where its DEFAULT is to be compared
    bool like(const Part &other, bool whatever_its_tag) const {
      return name == other.name && extension == other.extension && bracket == other.bracket && optional == other.optional &&
             has_default == other.has_default && (whatever_its_tag || tag == other.tag);
    }
  };

  // The place that `apart` answers, among `places`.
  std::size_t found_apart(const Ty *one, const Ty *other, Run &run, V<Place> &places) {
    struct Pair {
      std::size_t at;
      const Ty *mine, *theirs;
    };
    struct Defaults {
      std::size_t at;
      const Comp *mine, *theirs;
    };
    Mem *m = run.mem;
    auto place = [&](std::size_t in, std::string_view name) {
      places.push_back(Place{in, name});
      return places.size() - 1;
    };
    V<Defaults> defaults(m);
    V<Pair> todo(m);
    todo.push_back(Pair{0, one, other});
    while (!todo.empty()) {
      const Pair pair = todo.back();
      todo.pop_back();
      const Ty *mine = known(pair.mine, m), *theirs = known(pair.theirs, m);
      if (mine == theirs) continue;
      if (!one_kind(mine, theirs, run)) {
        const std::optional<std::string_view> item = item_apart(mine, theirs, run.pool);
        return item ? place(pair.at, *item) : pair.at;
      }
      Types types(m);  // what is next
      if (pair.at && !said_alike(mine, theirs, types, run)) return pair.at;
      if (!known_alike(inside(mine), inside(theirs))) {
        const V<Part> a = listed(mine, m), b = listed(theirs, m);
        const bool by_place = mine->k == TK::Choice && tagged_by_place(a, m) && tagged_by_place(b, m);
        for (std::size_t k = 0; k < std::max(a.size(), b.size()); ++k) {
          if (k >= a.size() || k >= b.size() || !a[k].like(b[k], by_place && !a[k].extension))
            return place(pair.at, k < b.size() ? b[k].name : a[k].name);
          if (a[k].held) defaults.push_back(Defaults{place(pair.at, a[k].name), a[k].held, b[k].held});
          types.push_back(Next{a[k].name, a[k].type, b[k].type});
        }
      }
      for (std::size_t k = types.size(); k--;)
        todo.push_back(Pair{place(pair.at, types[k].name), types[k].mine, types[k].theirs});
    }
    for (const Defaults &each : defaults) {
      const Val *mine = default_there(each.mine);
      if (key_of(mine, m) != key_of(default_there(each.theirs), m) && !holds_default(each.theirs, mine, run)) return each.at;
    }
    return kNowhere;
  }

  // `_known`: whether two are known to be alike, as they are from now on, if nothing is found apart.
  bool known_alike(const void *a, const void *b) {
    auto stands_for = [&](const void *each) {
      for (auto it = toward_.find(each); it != toward_.end(); it = toward_.find(each)) each = it->second;
      return each;
    };
    auto many = [&](const void *each) {
      const auto it = many_.find(each);
      return it == many_.end() ? std::size_t{1} : it->second;
    };
    a = stands_for(a);
    b = stands_for(b);
    if (a == b) return true;
    const std::size_t both = many(a) + many(b);
    if (many(a) > many(b)) std::swap(a, b);
    toward_[a] = b;
    many_[b] = both;
    return false;
  }
  // `_inside`: what is in a type, which is its own whatever tags and constraints it is under: its element, or its first
  // component, which no other definition has; nullptr of one without parts.
  static const void *inside(const Ty *t) {
    if (has_parts(t)) return t->comps.empty() ? nullptr : t->comps[0];
    return t->k == TK::SequenceOf || t->k == TK::SetOf ? t->element : nullptr;
  }

  // `_listed`: the parts of a definition in the order in which two are compared: the additions after the root, and the root of
  // a SET or a CHOICE by its names (X.680 C.3.2.2 g, h; C.3.2.4).
  static V<Part> listed(const Ty *t, Mem *m) {
    V<Part> out(m);
    if (!has_parts(t)) {
      out.push_back(Part{kElement, false, 0, false, false, outermost(t->element, m), t->element, nullptr});
      return out;
    }
    V<const Comp *> order(m);
    for (const Comp *c : t->comps)
      if (!c->extension) order.push_back(c);
    if (t->k != TK::Sequence)
      std::sort(order.begin(), order.end(), [](const Comp *a, const Comp *b) { return a->name < b->name; });
    for (const Comp *c : t->comps)
      if (c->extension) order.push_back(c);
    std::size_t brackets = 0;
    for (const Comp *c : order) {
      auto add = [&](const Comp *each, std::size_t bracket) {
        const Outer tag = each->has_tag ? Outer{true, each->tag_class, each->tag} : outermost(each->type, m);
        const Comp *held = each->has_default && !is_a_time(each->type, m) ? each : nullptr;
        out.push_back(Part{each->name, c->extension, bracket, each->optional, each->has_default, tag, each->type, held});
      };
      if (!c->has_group) {
        add(c, 0);
        continue;
      }
      ++brackets;
      for (const Comp *each : c->group) add(each, brackets);
    }
    return out;
  }
  // `_tagged_by_place`: whether the alternatives of a CHOICE's root have the tags [0], [1] and so on, in some order.
  static bool tagged_by_place(const V<Part> &parts, Mem *m) {
    std::size_t root = 0;
    for (const Part &part : parts) root += !part.extension;
    V<bool> taken(root, false, m);
    for (const Part &part : parts) {
      if (part.extension) continue;
      long long n = -1;
      if (!part.tag.there || part.tag.cls != CONTEXT || !big_i64(part.tag.number, n)) return false;
      if (n < 0 || static_cast<std::size_t>(n) >= root || taken[static_cast<std::size_t>(n)]) return false;
      taken[static_cast<std::size_t>(n)] = true;
    }
    return true;
  }
  // `_is_a_time` (X.680 38, 46, 47).
  static bool is_a_time(const Ty *t, Mem *m) {
    t = known(t, m);
    const int n = t->k == TK::Primitive ? t->universal : 0;
    return n == 14 || n == 23 || n == 24 || (n >= 31 && n <= 34);
  }
  // `_outermost`: the class and number of the outermost tag that a part of the type `t` has, if it has one but that of its
  // built-in type.
  static Outer outermost(const Ty *t, Mem *m) {
    while (t->tags.empty() && t->k == TK::Forward) t = resolved(t, m);
    return t->tags.empty() ? Outer{} : Outer{true, t->tags[0].cls, t->tags[0].number};
  }

  // `_said_alike`: whether two definitions say the same of a part of the type `mine` and of one of the type `theirs`, two of
  // one kind (`one_kind`), beside what is in those types. The types in what they say go to `types`, to be compared after that.
  static bool said_alike(const Ty *mine, const Ty *theirs, Types &types, Run &run) {
    Mem *m = run.mem;
    if (mine->k == TK::OpenType && mine->name != theirs->name) return false;  // `KLT.&T`, `ANY DEFINED BY a`
    if (named_apart(numbers_of(mine, run.pool).sorted, numbers_of(theirs, run.pool).sorted)) return false;
    const bool vague = is_a_time(mine, m) || !pdv_named(mine, run).empty();
    if (vague ? !mine->constraint != !theirs->constraint : !alike(mine->constraint, theirs->constraint, types, m))
      return false;
    return alike(mine->contains, theirs->contains, types, m) && mine->has_encoded_by == theirs->has_encoded_by &&
           mine->encoded_by == theirs->encoded_by && mine->has_table_values == theirs->has_table_values &&
           alike(mine->table_values, theirs->table_values, types, m) &&
           mine->table_extensible == theirs->table_extensible && alike(mine->relation, theirs->relation, types, m) &&
           alike(mine->table, theirs->table, types, m) && mine->has_field == theirs->has_field &&
           mine->field == theirs->field && mine->has_value_field == theirs->has_value_field &&
           mine->value_field == theirs->value_field;
  }
  // `_alike`: whether two constraints, two tables or whatever else definitions say come to the same: the parts of a union or an
  // intersection in the order written, however they are put in parentheses.
  static bool alike(const Ty *a, const Ty *b, Types &types, Mem *m) {
    if (a == b) return true;
    if (!a || !b) return false;
    types.push_back(Next{{}, a, b});
    return outermost(a, m) == outermost(b, m);
  }
  static bool alike(const Cell &a, const Cell &b, Types &types, Mem *m) {
    if (!a.ty != !b.ty || !a.con != !b.con) return false;
    if (a.ty) return alike(a.ty, b.ty, types, m);
    if (a.con) return alike(a.con, b.con, types, m);
    return a.val == b.val || (a.val && b.val && a.val->k == b.val->k && key_of(a.val, m) == key_of(b.val, m));
  }
  static bool alike(const V<Cell> &a, const V<Cell> &b, Types &types, Mem *m) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [&](const Cell &x, const Cell &y) { return alike(x, y, types, m); });
  }
  static bool alike(const Table *a, const Table *b, Types &types, Mem *m) {
    if (a == b) return true;
    if (!a || !b || a->object_class != b->object_class || a->extensible != b->extensible || a->identifiers != b->identifiers)
      return false;
    return std::equal(a->rows.begin(), a->rows.end(), b->rows.begin(), b->rows.end(), [&](const Row *x, const Row *y) {
      if (x == y) return true;
      if (x->fields.size() != y->fields.size()) return false;
      std::pmr::unordered_map<std::string_view, const Cell *> cells(m);  // of `y`, once a field has another place there
      for (std::size_t k = 0; k < x->fields.size(); ++k) {
        const Cell *there = &y->cells[k];
        if (x->fields[k] != y->fields[k]) {
          if (cells.empty())
            for (std::size_t j = 0; j < y->fields.size(); ++j) cells.emplace(y->fields[j], &y->cells[j]);
          const auto found = cells.find(x->fields[k]);
          if (found == cells.end()) return false;
          there = found->second;
        }
        if (!alike(x->cells[k], *there, types, m)) return false;
      }
      return true;
    });
  }
  static bool alike(const Relation *a, const Relation *b, Types &types, Mem *m) {
    if (a == b) return true;
    return a && b && alike(a->table, b->table, types, m) && a->field == b->field && a->governing == b->governing &&
           a->fields == b->fields && a->levels == b->levels;
  }
  static bool alike(const Con *a, const Con *b, Types &types, Mem *m) {
    if (a == b) return true;
    if (!a || !b || a->k != b->k || a->taken != b->taken) return false;
    switch (a->k) {
      case CK::OfType:
      case CK::Containing:
        return a->has_encoded_by == b->has_encoded_by && a->encoded_by == b->encoded_by && alike(a->type, b->type, types, m);
      case CK::Unmod:
        if (!a->taken) break;
        return a->open_ended == b->open_ended && alike(a->column, b->column, types, m);
      case CK::Union:
      case CK::Inter: {
        V<const Con *> mine(m), theirs(m);
        flattened(a, mine);
        flattened(b, theirs);
        return std::equal(mine.begin(), mine.end(), theirs.begin(), theirs.end(),
                          [&](const Con *x, const Con *y) { return alike(x, y, types, m); });
      }
      case CK::Size:
      case CK::From:
      case CK::WithComponent: return alike(a->inner, b->inner, types, m);
      case CK::Ext: return alike(a->root, b->root, types, m) && alike(a->additions, b->additions, types, m);
      case CK::Except: return alike(a->base, b->base, types, m) && alike(a->excluded, b->excluded, types, m);
      case CK::WithComponents:
        return a->partial == b->partial &&
               std::equal(a->listed.begin(), a->listed.end(), b->listed.begin(), b->listed.end(),
                          [&](const Con::Listed &x, const Con::Listed &y) {
                            return x.name == y.name && x.word == y.word && alike(x.inner, y.inner, types, m);
                          });
      default: break;
    }
    return key_of(a, m) == key_of(b, m);
  }
  // `_flattened`: the parts of a union, or of an intersection, those of one in it among them.
  static void flattened(const Con *held, V<const Con *> &out) {
    for (const Con *part : held->parts) {
      if (part->k == held->k) flattened(part, out);
      else out.push_back(part);
    }
  }

  // Of what was found to be alike, by identity, each toward the one that stands for all that are alike to it, and for how many
  // that one stands: what is alike to one of them is alike to every other.
  std::pmr::unordered_map<const void *, const void *> toward_;
  std::pmr::unordered_map<const void *, std::size_t> many_;
};

// `oid_violation` (X.680 32.11, X.690 8.19.4): why arcs identify no object, or the empty string; of a RELATIVE-OID's, which
// has some, that one is past what is written and read.
S oid_violation(const V<S> &arcs, Mem *m, bool relative = false) {
  constexpr std::string_view kMost = "340282366920938463463374607431768211456";        // 2^128: `values.MAX_SUBIDENTIFIER`
  constexpr std::string_view kMostUnder2 = "340282366920938463463374607431768211376";  // and 40 * 2 less
  bool too_great = !relative && arcs.size() > 1 && big_cmp(arcs[1], kMostUnder2) > 0;
  for (const S &a : arcs) too_great = too_great || big_cmp(a, kMost) > 0;
  const std::string_view past = "a subidentifier of an object identifier is at most 2^128 here (X.690 8.19.2 has no bound)";
  if (relative) return too_great ? S(past, m) : S(m);
  if (arcs.size() < 2) return S("an object identifier has at least two components (X.690 8.19.4)", m);
  for (const S &a : arcs)
    if (big_neg(a)) return S("an object identifier component is a number, zero or above (X.680 32.9)", m);
  if (big_cmp(arcs[0], "2") > 0)
    return cat(m, {"the first object identifier component is 0, 1 or 2 (X.690 8.19.4 NOTE), got ",
                   std::string_view(arcs[0]).substr(0, 80)});
  if (big_cmp(arcs[0], "2") < 0 && big_cmp(arcs[1], "40") >= 0)
    return cat(m, {"under arc ", arcs[0], " the second component is 0..39 (X.690 8.19.4 NOTE), got ",
                   std::string_view(arcs[1]).substr(0, 80)});
  return too_great ? S(past, m) : S(m);
}

// `_is_a_string`: whether the type is a restricted character string type, which ObjectDescriptor is not (X.680 41, 48).
bool is_a_string(const Ty *t) { return t && t->k == TK::Primitive && is_restricted_string(t->universal) && t->universal != 7; }
// `_told_apart`: whether a value of the type has one form in the model, so that a constraint which names one is held to the
// constraints before it (X.680 50.10, 50.11).
bool told_apart(const Ty *t) {
  if (!t || t->k != TK::Primitive || (t->universal == 3 && t->numbers.size())) return false;
  constexpr int kTold[] = {1, 2, 3, 4, 5, 6, 9, 10, 13};
  return std::find(std::begin(kTold), std::end(kTold), t->universal) != std::end(kTold) || is_restricted_string(t->universal);
}
// `_additions`: whether `v` is one that the type has among its extension additions: an item, an alternative or a
// component that its extension root does not have (X.680 50.8).
bool is_an_addition(const Ty *t, const Val *v, Pool &pool) {
  if (!t) return false;
  if (t->k == TK::Primitive)
    return !t->enum_extension.empty() && v->k == VK::Int && numbers_of(t, pool).added.count(v->s);
  if (!has_parts(t)) return false;
  const Parts &parts = parts_of(t, pool);
  auto added = [&](std::string_view name) {
    const auto found = parts.at.find(name);
    return found != parts.at.end() && parts.flat[found->second].extension;
  };
  return t->k == TK::Choice ? added(v->items[0]->s) : std::any_of(v->keys.begin(), v->keys.end(), added);
}
// `_characters_of`: the number of the string type whose characters a constraint on `t` ranges over, or -1.
int characters_of(const Ty *t) { return t->k == TK::Primitive && is_restricted_string(t->universal) ? t->universal : -1; }
// `_told_by_its_text`: whether a value set is told from another by its notation, as a type is: one with a type in it, or with
// an inner type constraint, whose own parts may still wait for a type (X.680 51.6, 51.8).
bool told_by_its_text(const Con *c) {
  bool has = false;
  elements(c, [&](const Con *one) {
    has = has || one->k == CK::OfType || one->k == CK::Containing || one->k == CK::WithComponent ||
          one->k == CK::WithComponents;
  });
  return has;
}

// `_held_constraint`: a constraint once every value it writes is one of `built`'s and each of its elements is one that
// type has (X.680 51); a range of times, which no rule here orders, is kept by its text alone.
class HeldConstraint {
 public:
  // `integer` is the type that a SIZE is a constraint on (51.5.3).
  HeldConstraint(const Con *whole, const Ty *built, std::string_view label, const Ty *integer, Pool &pool)
      : whole_(whole), built_(built), kind_(known(built, pool.mem())), integer_(integer), label_(label), pool_(pool),
        m_(pool.mem()), universal_(kind_ && kind_->k == TK::Primitive ? kind_->universal : -1),
        described_(universal_ == 7),  // an ObjectDescriptor: a string, of no restricted string type
        strings_(is_a_string(kind_)), lists_(kind_ && (kind_->k == TK::SequenceOf || kind_->k == TK::SetOf)),
        fielded_((kind_ && (kind_->k == TK::Sequence || kind_->k == TK::Set || kind_->k == TK::Choice)) ||
                 universal_ == 9 || universal_ == 14 || universal_ == 34) {}
  const Con *operator()() { return go(whole_, false); }

 private:
  void held(const Val *v) {
    S problem = misfit(built_, v, m_);
    // One of its identifiers, or the number one of them has, which is the same item to every rail.
    if (universal_ == 10 && problem.empty() && !numbers_of(kind_, pool_).items.count(v->s))
      problem = cat(m_, {v->s, " is the number of no item of ", built_->name, " (X.680 20)"});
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
  // `alphabet`: inside a FROM, whose constraint is one on its string type (51.7.3).
  const Con *go(const Con *c, bool alphabet) {
    if (!c) return nullptr;
    Con *n = nullptr;
    if (alphabet && (c->k == CK::From || c->k == CK::Unmod)) {
      S msg = cat(m_, {label_, ": constraint "});
      put_con(msg, c);
      msg += ": FROM holds a value, a type, a range or a SIZE, and no other element (X.680 51.7.3)";
      refuse(std::move(msg));
    }
    switch (c->k) {
      case CK::Single: held(c->value); return c;
      case CK::Size:
        applies(lists_ || strings_ || described_ || universal_ == 3 || universal_ == 4,
                "SIZE constrains a string, a SEQUENCE OF or a SET OF", "51.5");
        n = pool_.make<Con>(CK::Size, m_);
        n->inner = HeldConstraint(c->inner, integer_, label_, integer_, pool_)();
        return n;
      case CK::From:
        applies(strings_ || described_, "FROM constrains a restricted character string", "51.7");
        n = pool_.make<Con>(CK::From, m_);
        n->inner = go(c->inner, true);
        return n;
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
        n = pool_.make<Con>(CK::Unmod, m_);
        n->name = c->name;
        return n;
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
        applies(!alphabet || by_characters(universal_) < static_cast<int>(std::size(kByCharacters)),
                "a range in a FROM is of the characters of a BMPString, IA5String, NumericString, PrintableString, "
                "UTF8String, UniversalString or VisibleString",
                "51.1");
        applies(alphabet || universal_ == 2 || universal_ == 9,
                "a value range constrains an INTEGER, a REAL or a DATE, TIME-OF-DAY, DATE-TIME or DURATION", "51.4.2");
        for (const Val *end : {c->lo, c->hi})
          if (end) held(end);
        return c;
      case CK::Union:
      case CK::Inter:
        n = pool_.make<Con>(c->k, m_);
        for (const Con *p : c->parts) n->parts.push_back(go(p, alphabet));
        return n;
      case CK::Ext:
        n = pool_.make<Con>(CK::Ext, m_);
        n->additions = go(c->additions, alphabet);
        n->root = go(c->root, alphabet);
        return n;
      case CK::Except:
        n = pool_.make<Con>(CK::Except, m_);
        n->base = go(c->base, alphabet);
        n->excluded = go(c->excluded, alphabet);
        return n;
      default: return c;
    }
  }

  const Con *whole_;
  const Ty *built_, *kind_, *integer_;
  std::string_view label_;
  Pool &pool_;
  Mem *m_;
  int universal_;
  bool described_, strings_, lists_, fielded_;
};

// A set of names (`set[str]`), membership kept by a flag so a name may be added again after it is discarded.
struct NameSet : Obj {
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
      : fields(pool), unique(pool.mem()), info(pool.mem()), identity(pool.mem()),
        types(pool), units(pool) {}
  // The name its definition has.
  std::string_view defined() const {
    std::string_view name = identity;
    name = name.substr(name.rfind('.') + 1);
    return name.substr(0, name.find('#'));
  }
  OMap<const LNode *> fields;  // its fields by name, in the order written
  V<const LNode *> unique;     // those that are identifier fields (X.681 9.9)
  ClassInfo info;              // their kinds, and the class's WITH SYNTAX, as the parser of an object asks for them
  // The lowerer of the module that defines it, whose names its fields' types and defaults use (X.680 14.4): S1AP's
  // `&id ProtocolIE-ID` is written in S1AP-Containers, which imports ProtocolIE-ID.
  Lowerer *home = nullptr;
  // Which definition it is, `Module{oid}.NAME`, and `#` with a digest of its actuals for an instance of a parameterized
  // one; the name alone of one of X.681's own.
  S identity;
  // Whose refusal it is where what it gives a field is wrong (`Shared::whose`): its module's, or an instance's of the one
  // that it was made for.
  const Lowerer *whose = nullptr;
  // The types of its fixed-type value and value set fields, by the names `fixed_type` gives them, and the reading of each.
  Registry types;
  OMap<Unit *> units;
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
      : cls(of), name(called_so, pool.mem()), settings(pool), cells(pool), row(pool.mem()), called(pool),
        key(pool.mem()) {}
  // Whose refusal it is where what it has in `f` is wrong.
  const Lowerer *told_of(const LNode *f) const {
    return settings.find(f->s)->node == f->c2 ? cls->def->whose : whose;
  }
  const XClass *cls;
  S name;
  const Lowerer *whose = nullptr;  // where a setting of its own is wrong, as `ClassDef::whose` is of a DEFAULT
  OMap<Setting> settings;          // in the class's order
  OMap<XCell> cells;
  Row row;           // the types, values and value sets of `cells`: its row of an associated table (13.4 a)
  OMap<S> called;    // the name of each type of the row, for a reference to it
  S key;             // its content, by which one object is told from another (X.680 50 over X.681 12.3)
  bool completed = false;
};

// `_Objects`: an information object set (X.681 12), or the objects a field gives (15).
struct XSet : Obj {
  XSet(const XClass *of, std::string_view called, Mem *m) : cls(of), name(called, m), objects(m) {}
  const S &content(Mem *m) const;  // `_Objects.key`, worked out once
  const XClass *cls;
  S name;
  V<XObject *> objects;
  bool extensible = false;
  Table *table = nullptr;  // its associated table (13), once a table constraint names it
  bool completed = false;
  mutable std::optional<S> key;
};
const S &XSet::content(Mem *m) const {
  if (key) return *key;
  V<std::string_view> keys(m);
  for (const XObject *obj : objects) keys.push_back(obj->key);
  std::sort(keys.begin(), keys.end());
  S text(cls->def->identity, m);
  if (extensible) text.push_back('+');
  for (std::size_t k = 0; k < keys.size(); ++k) {
    if (k) text.push_back(',');
    text += keys[k];
  }
  return key.emplace(sha16(text, m));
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
template <class Held> long long count_in(const Held &held) {
  return held.object ? 1 : held.set ? static_cast<long long>(held.set->objects.size()) : 0;
}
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

// The bodies being read in place of a reference to each (`_Shared.inside`), the innermost first: what a COMPONENTS OF
// includes, and what a selection takes, as its lowerer and it; and how many instances of parameterized types led there.
// One that holds nothing says that alone.
struct Inside : Obj {
  Inside(const Inside *outer, const void *lowerer, const void *notation, int made)
      : before(outer), owner(lowerer), held(notation), instances(made) {}
  const Inside *before;
  const void *owner, *held;
  int instances;
};

// `_by_name(nodes)`: the components, or the alternatives, of a list by their names.
struct Items : Obj {
  explicit Items(Mem *m) : by_name(m) {}
  Items(const Items &other, Mem *m) : by_name(other.by_name, m) {}
  Items(const V<const LNode *> &nodes, Mem *m) : Items(m) {
    for (const LNode *item : unbracketed(nodes, m))
      if (item->k == A::ComponentNode) by_name.try_emplace(item->s, item);
  }
  std::pmr::unordered_map<std::string_view, const LNode *> by_name;
};

// `_Level`: one of the types around the one being built, as they are written: a SEQUENCE, SET, CHOICE, SEQUENCE OF or SET
// OF, which is a level of X.682 10.10. `items` are the components or alternatives by their names, with those that
// COMPONENTS OF brought in, nullptr in a list; `name` is the one on the way down to that type, empty in a list; and
// `outer` is what is around this one.
struct Level : Obj {
  Level(const LNode *of, std::string_view called, const Items *its, std::string_view down, const Level *out)
      : node(of), label(called), items(its), name(down), outer(out) {}
  const LNode *node;
  std::string_view label;
  const Items *items;
  std::string_view name;
  const Level *outer;
};
bool is_a_list(const LNode *x) { return x->k == A::SequenceOfType || x->k == A::SetOfType; }

// `_digits`: how many digits a number has, if it is a long one: what holds up to 18 is one value like any other.
long long digits_of(std::string_view number) {
  const std::size_t digits = big_mag(number).size();
  return digits > 18 ? static_cast<long long>(digits) : 0;
}
// A sum of weights, each at most `kHeaviest`, which is far more than any module may count.
constexpr long long kHeaviest = 1LL << 40;
long long weigh_both(long long a, long long b) { return std::min(a + b, kHeaviest); }
// `_weight_of_a_value`: how many values `v` is made of, itself among them, and how many characters, octets, arcs and digits.
long long weight_of(const Val *v) {
  long long weight = 1;
  switch (v->k) {
    case VK::Int: return 1 + digits_of(v->s);
    case VK::Real: {
      const RealParts parts = real_parts(v->s);
      return 1 + (parts.finite && parts.base == 10 ? digits_of(parts.mantissa) : 0);
    }
    case VK::Str: return 1 + static_cast<long long>(cp_count(v->s));
    case VK::Bytes:
    case VK::BitStr: return 1 + static_cast<long long>(v->s.size());
    case VK::Oid:
    case VK::RelOid:
      for (const S &arc : v->arcs) weight = weigh_both(weight, 1 + digits_of(arc));
      return weight;
    case VK::List:
    case VK::Tuple:
    case VK::Dict:
      for (const Val *item : v->items) weight = weigh_both(weight, weight_of(item));
      return weight;
    default: return weight;
  }
}
// `_weight`: how many elements `c` is written out as, each as often as it is part of it, with what the values among them
// are made of. `known` has the weight of each inner type constraint: one may be part of many.
using Weights = std::pmr::unordered_map<const Con *, long long>;
long long weight_of(const Con *c, Weights &known) {
  if (!c) return 0;
  long long weight = 1;
  auto part = [&](const Con *one) { weight = weigh_both(weight, weight_of(one, known)); };
  switch (c->k) {
    case CK::Single: return weight_of(c->value);
    case CK::Range:
      for (const Val *end : {c->lo, c->hi})
        if (end && (end->k == VK::Int || end->k == VK::Real)) weight += weight_of(end) - 1;
      return weight;
    case CK::Union:
    case CK::Inter:
      for (const Con *one : c->parts) part(one);
      return weight;
    case CK::Ext:
      part(c->root);
      part(c->additions);
      return weight;
    case CK::Except:
      part(c->base);
      part(c->excluded);
      return weight;
    case CK::Size:
    case CK::From: part(c->inner); return weight;
    case CK::Unmod:
      if (!c->taken) return 1 + static_cast<long long>(cp_count(c->name));
      for (const Cell &cell : c->column) {
        if (cell.con) part(cell.con);
        else weight = weigh_both(weight, weight_of(cell.val));
      }
      return weight;
    case CK::Containing: return 1 + static_cast<long long>(c->encoded_by.size());
    case CK::WithComponent:
    case CK::WithComponents: {
      if (auto there = known.find(c); there != known.end()) return there->second;
      auto one_part = [&](const Con *one) {
        ++weight;
        part(one);
      };
      if (c->k == CK::WithComponent) one_part(c->inner);
      for (const Con::Listed &one : c->listed) one_part(one.inner);
      weight = std::min(weight, kHeaviest);
      known.emplace(c, weight);
      return weight;
    }
    default: return weight;
  }
}

// `_Shared`: what the lowerers of modules lowered together have in common: those of the modules, and one of each imported
// module whose templates or objects they use. A table of one may hold types of another, so what waits for the types to be
// built waits here.
struct Shared : Obj {
  // Something that is done, or checked, once all that is being read is there, and whose it is.
  template <class T>
  struct Last {
    const Lowerer *whose;
    T what;
  };
  // A table's columns `chains`, of the objects that its own are linked to.
  struct Columns : Obj {
    explicit Columns(Mem *m) : chains(m) {}
    V<S> chains;
  };
  // What a table's columns want of the objects at one link (X.681 13.2 b): fields of theirs, and what those are linked to.
  struct Link : Obj {
    Link(std::string_view called, Mem *m) : name(called), own(m), further(m), links(m) {}
    std::string_view name;
    V<std::string_view> own, further;
    // `further` by link, once there is an object that may have it: a column can be longer than any chain of objects is.
    V<Link *> links;
  };
  // What an object has in a field that is a type, or has its type in another field: the reading of it, by its name, and
  // what that made: a type, or once it is `read` a value or a value set.
  struct Field : Obj {
    Field(std::string_view called, Pool &pool) : unit(called, pool.mem()), typed(pool) {}
    Unit unit;
    Registry typed;
    Cell cell;
    bool read = false;
  };
  Shared(Pool &pool, Mem *m)
      : wide(pool), fields(pool), later(m), forwards(m), decided_early(m), deferred_tags(m), to_be_alike(m), definitions(m),
        completing(m), rows(m), components(m), all(nullptr, m), count(&all), weighed(m), finite(pool), without_fields(m) {}
  // The tables with columns of linked objects (X.681 13.4 b), by the columns and the set's content.
  OMap<Table *> wide;
  // By the field and what the object is: all objects that say the same have the one of the first. None for one that was
  // left out after all.
  OMap<Field *> fields;
  // Whose refusal it would be were something wrong with what is being read: the lowerer of the module that it is part of.
  // An instance of a parameterized assignment, a constraint, a check or whatever else is written in place is part of what
  // it is read for, whichever module's lowerer reads it.
  const Lowerer *whose = nullptr;
  // What is to be done once the types are built. It stays here until it is done, so what a refused module leaves is there
  // for the module it belongs to.
  V<Last<Action *>> later;
  std::size_t done = 0;
  // What is checked then (`finish`): every recursive reference made; the tags decided over a reference before its type was
  // built, with the decision; the SEQUENCEs, SETs and CHOICEs whose distinct tags waited for a type still being built; and
  // the two types of which one was named where the other was asked for, with the refusal and the clause where they are not
  // alike.
  V<Last<Ty *>> forwards;
  V<Last<std::pair<Ty *, bool>>> decided_early;
  V<Last<Ty *>> deferred_tags;
  struct Alike {
    const Ty *one, *other;
    const S *said;
    const char *clause;
  };
  V<Last<Alike>> to_be_alike;
  Definitions definitions;
  V<const Con *> completing;  // the inner type constraints that are being completed, the innermost last
  V<std::pair<Row *, const OMap<S> *>> rows;  // the rows whose types were read since `cut_cycles` last saw them
  // Which strongly connected component each thing is in that the rows it saw lead to.
  std::pmr::unordered_map<const void *, const void *> components;
  // The bodies being read since the last type with a name of its own was entered, nullptr inside none (`_NOWHERE`). One
  // inside itself has no end: `S ::= SEQUENCE { c SEQUENCE { COMPONENTS OF S } }`.
  const Inside *inside = nullptr;
  // What counts what is being read, `all` where nothing else does; and what was counted of which there may be more, with
  // how much it was then and what counted it: a constraint with an inner type constraint, and a tagged reference.
  Count all, *count;
  struct Weighed {
    const Con *con;
    const Ty *kind;
    long long weight;
    const Count *count;
  };
  V<Last<Weighed>> weighed;
  // The classes that are known to have a finite object (`hold_finite`), by their identity; and what is known to hold no open
  // type of a class's field (`has_field_type`).
  NameSet finite;
  std::pmr::unordered_set<const void *> without_fields;
};

// `_leads_to`: what a type, a row or a table holds: every type in it, and an open type's table. A reference to a type by
// its name holds none. A type holds the list of its components or alternatives, as the one that it is under another tag or
// constraint does, and what is in that is asked of the list.
struct Holder {
  const void *id() const {
    return list    ? static_cast<const void *>(list)
           : con   ? static_cast<const void *>(con)
           : ty    ? static_cast<const void *>(ty)
           : row   ? static_cast<const void *>(row)
                   : static_cast<const void *>(table);
  }
  const Ty *ty = nullptr;
  const Row *row = nullptr;
  const Table *table = nullptr;
  const V<Comp *> *list = nullptr;
  const Con *con = nullptr;
};
void leads_to(const Holder &at, V<Holder> &out) {
  if (at.list) {
    for (const Comp *comp : *at.list) out.push_back(Holder{comp->type});
  } else if (at.row) {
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
  } else if (!at.ty->comps.empty()) {
    out.push_back(Holder{nullptr, nullptr, nullptr, &at.ty->comps.all()});
  }
}
// `_reaches`: what `leads_to` says, and what is no part of its type: the table of the relation a value is in, and its
// constraint, which leads to the types that it names.
void reaches(const Holder &at, V<Holder> &out) {
  if (at.con) {
    V<const Ty *> named(out.get_allocator());
    types_in(at.con, named);
    for (const Ty *t : named) out.push_back(Holder{t});
    return;
  }
  if (at.ty && at.ty->relation && at.ty->relation->table) out.push_back(Holder{nullptr, nullptr, at.ty->relation->table});
  if (at.ty && at.ty->constraint) out.push_back(Holder{nullptr, nullptr, nullptr, nullptr, at.ty->constraint});
  leads_to(at, out);
}
// `_cut_cycles`: a reference put in each row where a type of it leads back to the row, as a type that contains itself has
// one: a message's object holds the message, whose parameters are an open type over the object set that object is in. Which
// strongly connected component each thing is in is Tarjan's algorithm's (`_strong_components`). No row waits for a type by
// now, so what one leads to is what it will be.
void cut_cycles(Shared &shared, Pool &pool) {
  Mem *m = pool.mem();
  struct Frame {
    Frame(const void *id, Mem *mem) : at(id), others(mem) {}
    const void *at;
    V<Holder> others;
    std::size_t next = 0;
  };
  std::pmr::unordered_map<const void *, std::size_t> index(m), low(m);
  auto &found = shared.components;
  V<const void *> stack(m);
  for (const auto &[root, called] : shared.rows) {
    if (found.count(root)) continue;
    V<Frame> work(m);
    auto visit = [&](const Holder &one) {
      std::size_t n = index.size();
      index.emplace(one.id(), n);
      low.emplace(one.id(), n);
      stack.push_back(one.id());
      work.emplace_back(one.id(), m);
      reaches(one, work.back().others);
    };
    visit(Holder{nullptr, root});
    while (!work.empty()) {
      const void *at = work.back().at;
      if (work.back().next < work.back().others.size()) {
        Holder other = work.back().others[work.back().next++];
        if (found.count(other.id())) continue;
        if (!index.count(other.id())) visit(other);
        else low[at] = std::min(low[at], index[other.id()]);  // on the stack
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

// What `reads_as` has passed through: a lowerer, and a name of its module, an instance of a template of it (`made`), or a
// type as that writes it.
struct SeenKey {
  const void *owner;
  std::string_view name;
  const void *node = nullptr;
  bool made = false;
};

// What the uses of a dummy, or its spelling and its governor, let it stand for (X.683 8.3, 8.5).
struct Fits {
  Fits() = default;
  Fits(std::initializer_list<PK> of) {
    for (PK kind : of) add(kind);
  }
  void add(PK kind) { kinds[count++] = kind; }
  const PK *begin() const { return kinds; }
  const PK *end() const { return kinds + count; }
  PK kinds[4] = {};
  int count = 0;
};
// `_CALLED`: what each assignment a parameterized one may be (X.683 8.2) is called.
const char *assigned_kind(A k) {
  switch (k) {
    case A::TypeAssignment: return "type";
    case A::ValueAssignment: return "value";
    case A::ClassAssignment: return "class";
    case A::ObjectAssignment: return "object";
    default: return "object set";
  }
}

constexpr int kMaxInstanceDepth = 64;  // `_MAX_INSTANCE_DEPTH`
constexpr std::size_t kMaxRows = 65536;  // `_MAX_ROWS`
constexpr long long kMaxExpansion = 1 << 19;  // `_MAX_EXPANSION`

class Lowerer : public Obj {
 public:
  // An assignment, and the lowerer of the module that makes it; neither for none.
  using Found = std::pair<const LNode *, Lowerer *>;
  Lowerer(const LNode *module, Env *imports, Run &run, Shared *shared = nullptr, Index *said = nullptr)
      : run_(run), m_(run.mem), imported(imports), types(run.pool.make<Registry>(run.pool)), key(run.mem),
        shared_(shared ? shared : run.pool.make<Shared>(run.pool, run.mem)), called_(module->s, run.mem),
        read_classes_(run.pool), class_names_(run.pool), class_templates_(run.pool), read_objects_(run.pool), read_sets_(run.pool),
        object_units_(run.pool), value_units_(run.pool), governors_(run.pool), governor_units_(run.pool), cycles_(run.pool),
        endless_(run.pool), circular_(run.pool), instances_(run.pool), instance_units_(run.pool), instance_bodies_(run.pool),
        written_instances_(run.pool), type_actuals_(run.pool), targeted_(run.pool), type_units_(run.pool),
        building_(run.mem) {
    V<S> arcs(m_);
    identifier(module->c1, arcs, m_);
    for (std::size_t k = 0; k < arcs.size(); ++k) {
      called_ += k ? ' ' : '{';
      called_ += arcs[k];
    }
    if (!arcs.empty()) called_ += '}';
    enter(said ? said : run.pool.make<Index>(module, run.pool, m_));
  }
  // `_enter`: the module this lowerer reads, by what its text says of names.
  void enter(Index *said) {
    index = said;
    node = said->node;
    has_cycles_ = has_circular_ = false;
    gives_ = !node->c2->l2.empty();
    gives_all_ = std::any_of(node->c2->l2.begin(), node->c2->l2.end(), [](const LNode *item) { return has_target(item, "ALL"); });
  }

  Run &run_;
  Mem *m_;
  const LNode *node;
  Index *index;
  Env *imported;
  Registry *types;
  S key;  // which of the modules lowered together this is
  // The lowerer of the module this works for: itself, or for a module read for its templates the one that reads it.
  const Lowerer *lowered_for = this;
  mutable long long size = 0;  // what of the module has been read so far, counted (`spend`)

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
    if (settled) enter(run_.pool.make<Index>(settled, run_.pool, m_));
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
    auto known_as = [&](std::string_view name) {
      return dummies && std::find(dummies->begin(), dummies->end(), name) != dummies->end() ? Known{} : this->known_as(name);
    };
    auto of = [&](std::string_view name) { return known_as(name).is; };
    auto class_named_by = [&](std::string_view name, LNode *instance) {
      LNode *alias = lnode(A::ClassAssignment, run_.pool);
      alias->s = made->s;
      alias->s2 = name;
      alias->h2 = !name.empty();
      alias->c1 = instance;
      return alias;
    };
    if (made->k == A::TypeAssignment && made->c1->k == A::ParameterizedRef)  // of a class's template (X.683 9.2)
      return makes_a_class(made->c1) ? class_named_by({}, made->c1) : made;
    if (made->k == A::TypeAssignment && made->c1->k == A::TypeRef) {
      S named = reference(made->c1);
      const Known known = known_as(named);  // one that leads away is a class's for all that anything at hand says
      const bool a_class = known.is == Is::Class || (!known.away.empty() && !has_lower(made->s));
      return a_class ? class_named_by(named, nullptr) : made;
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
        if (!copy) copy = copy_node(made, run_.pool);
        copy->l1[k] = of_a_type(field);
      }
      return copy ? copy : made;
    }
    if ((made->k == A::ObjectAssignment || made->k == A::ObjectSetAssignment) && of(made->s2) == Is::Type)
      return made_of_a_type(made);
    return made;
  }
  // `ast.type_called`: the reference that `Name` or `Module.Name` is.
  LNode *type_called(std::string_view name) {
    LNode *type = lnode(A::TypeRef, run_.pool);
    std::size_t dot = name.rfind('.');
    type->h2 = dot != std::string_view::npos;
    if (type->h2) type->s2 = name.substr(0, dot);
    type->s = type->h2 ? name.substr(dot + 1) : name;
    return type;
  }
  // `_made_of_a_type`: the object or object set assignment `made`, read as one of a value or of a value set: what its
  // class was taken for is a type.
  LNode *made_of_a_type(const LNode *made) {
    bool value = made->k == A::ObjectAssignment;
    LNode *other = lnode(value ? A::ValueAssignment : A::TypeAssignment, run_.pool);
    other->s = made->s;
    other->c1 = type_called(made->s2);
    other->f1 = !value;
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
  // `_of_a_type`: the field of a class, read as one of objects, of the type its governor turned out to be.
  LNode *of_a_type(const LNode *field) {
    LNode *typed = copy_node(field, run_.pool);
    bool value = field->s2 == "object";
    typed->c1 = type_called(field->s3);
    typed->h3 = false;
    typed->s3.clear();
    typed->s2 = std::string_view(value ? "value" : "value-set");
    if (field->f4) typed->c2 = value ? as_value(field->c2) : as_values(field->c2);
    return typed;
  }
  // `_as_value`: what an object's notation says where the class it was read for is a type: a value by its reference, or
  // from an object's field, or in braces.
  LNode *as_value(LNode *object) {
    if (object->k == A::Name) {
      LNode *named = lnode(A::RefValue, run_.pool);
      named->s = object->s;
      return named;
    }
    if (object->k == A::BracedActual) return read_at_last(object, false);
    if (object->k != A::ObjectFieldRef) return object;
    LNode *taken = copy_node(object, run_.pool);
    taken->k = A::FieldValue;
    return taken;
  }
  // `_as_values`: what an object set's notation says where its class is a type: a value set.
  LNode *as_values(const LNode *spec) {
    LNode *text = lnode(A::BracedActual, run_.pool);
    text->s = Printer(m_).object_set(spec->written);
    return read_at_last(text, true);
  }
  // `_read_at_last`: `text` read as the value or the value set it turned out to be; it stays text where it is none, for
  // what asks for it to say so.
  LNode *read_at_last(LNode *text, bool set) {
    Parser &parser = parser_of(text->s, "<text>");
    const Node *read = nullptr;
    try {
      read = set ? parser.reparse_value_set() : parser.parse_value();
    } catch (const Syntax &) {
      return text;
    }
    return parser.cur().kind == K::End ? from_node(read, run_.pool) : text;
  }
  // `_makes_a_class`: whether the parameterized assignment `ref` names defines a class, or names one that does. It is asked
  // once of each on the way.
  bool makes_a_class(const LNode *ref) {
    V<std::pair<Lowerer *, S>> through(m_);
    Lowerer *at = this;
    int says = 0;
    for (;;) {
      S name = reference(ref);
      if (const int *known_one = at->class_templates_.find(name)) {
        says = *known_one;
        break;
      }
      at->class_templates_.set(name, 0);
      through.emplace_back(at, S(name, m_));
      Found found{nullptr, nullptr};
      try {
        found = at->parameterized_named(name);
      } catch (const SemErr &) {  // a name of two things, as in `is_class`
      }
      if (!found.first) break;
      const LNode *tmpl = found.first, *body = tmpl->c1;
      at = found.second;
      if (body->k == A::ClassAssignment) {
        says = 1;
        break;
      }
      ref = body->k == A::TypeAssignment || body->k == A::ValueAssignment ? body->c1 : nullptr;
      if (ref && ref->k == A::TypeRef)
        if (S named = reference(ref); std::find(tmpl->ss.begin(), tmpl->ss.end(), named) == tmpl->ss.end()) {
          says = at->is_class(named) == Is::Class;
          break;
        }
      if (!ref || ref->k != A::ParameterizedRef) break;
    }
    for (const auto &[owner, each] : through) owner->class_templates_.set(each, says);
    return says != 0;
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
    std::size_t count() const {
      std::size_t n = 0;
      for (const Via *v = this; v; v = v->before) ++n;
      return n;
    }
  };
  // Whether a name denotes a class here, or a type (`_is_class`); and the name in capitals that IMPORTS takes from a module
  // that is not at hand, if it is that, or is another one for it (`_leads_away`): nothing at hand says of which it is.
  struct Known {
    Is is = Is::Unknown;
    std::string_view away;
  };
  Is is_class(std::string_view name) { return known_as(name).is; }
  // `_known_as`: what there is to say of `asked`; neither of one that is nothing, or only another name for itself. It is
  // asked once of each name on the way.
  Known known_as(std::string_view asked) {
    constexpr A kClass = A::ClassAssignment, kType = A::TypeAssignment;
    V<std::pair<Lowerer *, S>> through(m_);
    Lowerer *at = this;
    S name(asked, m_);
    Known says;
    for (;;) {
      if (const Known *known_one = at->class_names_.find(name)) {
        says = *known_one;
        break;
      }
      at->class_names_.set(name, Known{});
      through.emplace_back(at, S(name, m_));
      const LNode *made = at->index->assigned(name, Kinds(kClass, kType));
      Lowerer *owner = at;
      if (!made) {
        try {
          Found found = at->elsewhere(name, Kinds(kClass, kType));
          if (found.first) std::tie(made, owner) = found;
        } catch (const SemErr &) {  // a name of two things, which its use refuses
        }
      }
      if (!made) {
        const bool spelled = !has_lower(std::string_view(name).substr(name.rfind('.') + 1));  // as a class's, or a type's
        if (run_.predefined.has(name)) says.is = Is::Class;
        else if (spelled && at->absent(name)) says.away = run_.pool.make<KeyText>(name, m_)->text;
        break;
      }
      bool a_class = made->k == kClass;
      S another(m_);
      if (a_class) another = made->s2;
      else if (made->c1->k == A::TypeRef) another = reference(made->c1);
      else if (made->c1->k == A::ParameterizedRef) a_class = owner->makes_a_class(made->c1);
      if (another.empty() || has_lower(std::string_view(another).substr(another.rfind('.') + 1))) {
        says.is = a_class ? Is::Class : Is::Type;
        break;
      }
      at = owner;
      name = another;
    }
    for (const auto &[owner, each] : through) owner->class_names_.set(each, says);
    return says;
  }

  // --- entry point -----------------------------------------------------------------------------------------------

  // `read`: what the module says of types read, for `run`. Modules that are lowered together are all read before the first of
  // them is run: that passes over what is not at hand and no type of any of them uses.
  void read() {
    if (!read_) lowering([this] { read_all(); });
    read_ = true;
  }
  // `run`: the module lowered.
  Lowered *run() {
    read();
    Lowered *out = run_.pool.make<Lowered>(m_);
    lowering([this, out] {
      // What no type uses is held to its own rules too: instructions, values, and classes with their objects.
      for (const LNode *item : node->c2->l2) instruction(item->c1);
      for (const LNode *a : node->l2)
        if (a->k == A::ValueAssignment) at_hand(true, [&] { assigned_value(a); });
      hold_objects();
      finish(true);
      const S label = cat(m_, {"module ", node->s});
      V<S> own(m_);
      if (node->c1) oid(node->c1->l1, label, own, false, true);
      identified(std::move(own), label, out->identified);
    });
    out->name = node->s;
    out->node = node;
    out->types = types;
    out->index = index;
    out->size = size;
    out->imports = imported;
    out->ref = run_.pool.make<ModRef>();
    out->ref->lowered = out;
    return out;
  }
  // `_identified`: what the IMPORTS of the module, whose own object identifier is `own`, identifies each of the others by is a
  // value of that type (X.680 13.9), and none of them is another's or `own` (13.16 e). Those with a value reference in them go
  // into `out`, each with its arcs (`Census::hold`). One whose value is of a module that is not at hand is passed over.
  void identified(V<S> own, std::string_view label, V<std::pair<const LNode *, V<S>>> &out) {
    OMap<S> held(run_.pool);  // by the arcs, each with a point after it
    auto written = [&](const V<S> &arcs) {
      S out(m_);
      for (const S &arc : arcs) (out += arc) += '.';
      return out;
    };
    if (!own.empty()) held.set(written(own), cat(m_, {node->s, " itself"}));
    NameSet seen(run_.pool);
    for (const LNode *item : node->l1) {
      if (!item->c1 && !item->c2 && !item->h2) continue;
      const S where = cat(m_, {label, ": IMPORTS from ", item->s});
      V<S> names(m_), arcs(m_);
      references(item, names, m_);
      const bool defined = !names.empty();
      hold_apart(std::move(names), seen, where);
      at_hand(true, [&] {
        if (item->c1) return oid(item->c1->l1, where, arcs);
        const LNode *value = item->c2;
        if (!value) {
          LNode *named = lnode(A::RefValue, run_.pool);
          named->s = item->s2;
          value = named;
        }
        for (const S &arc : this->value(value, run_.object_identifier, where)->arcs) arcs.push_back(S(arc, m_));
      });
      if (arcs.empty()) continue;
      const S key = written(arcs);
      if (const S *whose = held.find(key))
        refuse(cat(m_, {where, ": its object identifier is that of ", *whose, " (X.680 13.16 e)"}));
      held.set(key, S(item->s, m_));
      if (defined) out.emplace_back(item, std::move(arcs));
    }
  }
  // `_hold_apart` (X.680 13.9 a, b): each of the value references `names`, which are in what IMPORTS identifies a module by, is
  // of a value that the module assigns, with such references alone in it, or of one that it takes from a module which it
  // identifies without any. Those that were `seen` are so.
  void hold_apart(V<S> names, NameSet &seen, std::string_view where) {
    while (!names.empty()) {
      const S name = std::move(names.back());
      names.pop_back();
      if (seen.has(name)) continue;
      seen.add(name);
      if (const LNode *made = index->assigned(name, Kinds::any())) {
        const LNode *body = made->k == A::ParameterizedAssignment ? made->c1 : made;
        V<S> within(m_);
        if (body->k == A::ValueAssignment) references(body->c2, within, m_);
        for (S &each : within)  // but for the dummies of the assignment
          if (body == made || std::find(made->ss.begin(), made->ss.end(), each) == made->ss.end())
            names.push_back(std::move(each));
        continue;
      }
      const std::size_t dot = name.rfind('.');
      const std::string_view module = std::string_view(name).substr(0, dot == S::npos ? 0 : dot);
      for (std::string_view other : dot == S::npos ? index->listed(name) : std::span<const std::string_view>(&module, 1))
        if (index->by_reference(other))
          refuse(cat(m_, {where, ": ", repr_of(name, m_), " is from ", other,
                          ", which a value reference identifies itself (X.680 13.9 b)"}));
    }
  }
  // `_lowering`: `what` done while this module is lowered for itself. What is wrong in it may be come upon in reading one that
  // it imports from, and is its own refusal still.
  template <class F>
  void lowering(F &&what) {
    try {
      asking(this, what);
    } catch (const SemErr &e) {
      if (e.module.empty() || e.key != key) throw;
      throw SemErr{S(e.message, m_), S(m_), S(m_)};
    }
  }
  void read_all() {
    for (std::size_t k = 0; node->hss && k < node->ss.size(); ++k) {
      const S &name = node->ss[k];
      const std::size_t made = index->listed(name).size() + (index->assigned(name, Kinds::any()) ? 1 : 0);
      if (made != 1)
        refuse(cat(m_, {"module ", node->s, ": EXPORTS lists ", repr_of(name, m_), ", which the module ",
                        made ? "assigns or imports more than once" : "neither assigns nor imports", " (X.680 13.13 a)"}));
    }
    hold_symbols();
    for (std::size_t k = 0; k < index->parameterized.size(); ++k) hold_template(index->parameterized.val(k));
    for (std::size_t k = 0; k < index->types.size(); ++k) type_by_name(index->types.key(k));
    finish();
  }

  // `_hold_symbols` (X.683 9.1): what EXPORTS or IMPORTS writes `Name {}` is what a parameterized assignment defines,
  // where the module that makes it is at hand.
  void hold_symbols() {
    struct Listed {
      const char *clause;
      std::string_view name;
      Found found;
    };
    V<Listed> listed(m_);
    for (const LNode *each : node->l3) listed.push_back(Listed{"EXPORTS", each->s, any_named(each->s)});
    for (const LNode *item : node->l1)
      for (const LNode *each : item->l1)
        listed.push_back(Listed{"IMPORTS", each->s, offered(item->s, each->s, Kinds::any())});
    for (const Listed &one : listed)
      if (one.found.first && one.found.first->k != A::ParameterizedAssignment)
        refuse(cat(m_, {"module ", node->s, ": ", one.clause, " lists ", one.name,
                        " {}, which is no parameterized assignment (X.683 9.1)"}));
  }
  // `_any`: the assignment `name` denotes here, whatever its kind, with its module's lowerer.
  Found any_named(std::string_view name) {
    const LNode *made = index->assigned(name, Kinds::any());
    return made ? Found{made, this} : elsewhere(name, Kinds::any());
  }

  // `_finish`: what waited for all that is being read to be there: the associated tables that types hold, whose own types
  // may be any of a module's (`use`), and then each check, before the next over all that was made since the last time, by
  // whichever lowerer: one module's instance of another's template is made by that other's, which may have been run. Each is
  // the refusal of the module that it was made for. `passing`, over what is not at hand, which no type uses (`run`). What was
  // counted while something in it waited is counted again, now that it is there.
  void finish(bool passing = false) {
    complete_tables(passing);
    Shared &shared = *shared_;
    V<Ty *> there(m_);
    // What a check has read may add to what it goes through.
    for (std::size_t k = 0; k < shared.forwards.size(); ++k) {
      const auto [whose, forward] = shared.forwards[k];
      at_hand(passing, [&, whose = whose, forward = forward] {
        asking(whose, [&] {
          try {
            resolve(forward, m_);
          } catch (const Crash &c) {
            if (!is_asn1_error(c)) throw;
            refuse(only_itself(whose->node->s, forward, m_));
          }
        });
        there.push_back(forward);
      });
    }
    Weights known(m_);
    for (std::size_t k = 0; k < shared.weighed.size(); ++k) {
      const auto [whose, held] = shared.weighed[k];
      if (!held.count->counts()) continue;
      at_hand(passing, [&, whose = whose, held = held] {
        asking(whose, [&] {
          spend((held.kind ? tags_of(held.kind, true) : weight_of(held.con, known)) - held.weight);
        });
      });
    }
    for (std::size_t k = 0; k < shared.decided_early.size(); ++k) {
      const auto [whose, early] = shared.decided_early[k];
      at_hand(passing, [&, whose = whose, reference = early.first, decided = early.second] {
        asking(whose, [&] {
          if (refusing([&] { return needs_explicit_tag_built(reference); }) != decided)
            refuse(cat(m_, {"module ", whose->node->s, ": a tag over ", reference->name, " was decided ",
                            decided ? "EXPLICIT" : "IMPLICIT", " before ", reference->name,
                            " was built, and the type built disagrees (X.680 31.2.7); tag the reference EXPLICITly"}));
        });
      });
    }
    for (std::size_t k = 0; k < shared.deferred_tags.size(); ++k) {
      const auto [whose, kind] = shared.deferred_tags[k];
      at_hand(passing, [&, whose = whose, kind = kind] {
        asking(whose, [&] {
          try {
            check_tags(kind, run_.pool);
          } catch (const Crash &c) {
            if (!is_asn1_error(c)) throw;
            refuse(cat(m_, {"module ", whose->node->s, ": ", c.message}));
          }
        });
        kind->tags_checked = true;
      });
    }
    for (std::size_t k = 0; k < shared.to_be_alike.size(); ++k) {
      const auto [whose, two] = shared.to_be_alike[k];
      at_hand(passing, [&, whose = whose, two = two] {
        asking(whose, [&] {
          if (const std::optional<S> way = shared.definitions.apart(two.one, two.other, run_))
            refuse(two_definitions(*two.said, *way, two.clause, m_));
        });
      });
    }
    for (Ty *f : there) {  // the schema keeps no lowerer alive
      f->lowerer = nullptr;
      f->definition = nullptr;
      f->unit = nullptr;
    }
    shared.forwards.clear();
    shared.decided_early.clear();
    shared.deferred_tags.clear();
    shared.to_be_alike.clear();
    shared.weighed.clear();
  }
  // `what` done; `passing`, passed over where it needs what is not at hand.
  template <class F>
  static void at_hand(bool passing, F &&what) {
    try {
      what();
    } catch (const NotAtHand &) {
      if (!passing) throw;
    }
  }

  // --- what is read once, and may have to wait for what is still being read ------------------------------------------

  // What `does` does, kept by the pool with what it owns.
  template <class F>
  Action *action(F does) {
    struct Kept : Action {
      explicit Kept(F f) : does(std::move(f)) {}
      void run() override { does(); }
      F does;
    };
    return run_.pool.make<Kept>(std::move(does));
  }
  // `_later`: `what` done once the types being built are (`complete_tables`).
  void later(Action *what) { checked_last(shared_->later, what); }
  // `what` kept on `list`, one of `Shared`'s, with whose it is.
  template <class T>
  void checked_last(V<Shared::Last<T>> &list, T what) {
    list.push_back(Shared::Last<T>{shared_->whose, what});
  }
  // Of a type, or of an instance: the bodies it is read inside, none, and how many instances led to it.
  const Inside *nowhere(int instances) {
    return instances ? run_.pool.make<Inside>(nullptr, nullptr, nullptr, instances) : nullptr;
  }
  // How many instances of parameterized types led to what is being read.
  int instances_made() const { return shared_->inside ? shared_->inside->instances : 0; }
  // The reading of `key` among `units`: the one there is, or a new one, called `name`, that what `reader` answers of it reads.
  template <class G>
  Unit *unit_of(OMap<Unit *> &units, std::string_view key, std::string_view name, G &&reader) {
    if (Unit **there = units.find(key); there && *there) return *there;
    Unit *unit = run_.pool.make<Unit>(name, m_);
    unit->read = reader(unit);
    units.set(key, unit);
    return unit;
  }
  // `_spend`: `amount` more types, values and elements of constraints counted for the module whose they are.
  void spend(long long amount) {
    const Lowerer *whose = shared_->whose ? shared_->whose : this;
    if (shared_->count->add(&whose->size, amount) > kMaxExpansion)
      refuse(cat(m_, {"module ", whose->node->s, ": its definitions stand for more than ", big_of(kMaxExpansion, m_),
                      " types, values and elements of constraints"}));
  }
  // `_counted`: while something is read that is kept once it is read, or is `part_of` something else, or is only looked at
  // and is read `again` as what it is (`Count`). It is given up if it has to wait, since nothing else is read again: not
  // what is refused, passed over or left out.
  struct Counting {
    Counting(Lowerer &by, Count *part_of, bool again = false)
        : shared(*by.shared_), count(by.run_.pool.make<Count>(part_of, by.m_, again)),
          outer(std::exchange(shared.count, count)) {}
    Counting(const Counting &) = delete;
    Counting &operator=(const Counting &) = delete;
    ~Counting() {
      count->end(!waits);
      shared.count = outer;
    }
    Shared &shared;
    Count *count, *outer;
    bool waits = false;
  };
  template <class F>
  auto counted(F &&read, bool again = false) -> decltype(read()) {
    Counting now(*this, nullptr, again);
    try {
      return read();
    } catch (const Wait &) {
      now.waits = true;
      throw;
    }
  }
  // `_weigh`: the elements of a constraint counted, each as often as it is part of it, or the tags of a type: what is there
  // now, and the rest in the end (`finish`).
  void weigh(const Con *held) {
    if (!held) return;
    Weights known(m_);
    const long long weight = weight_of(held, known);
    spend(weight);
    if (!known.empty()) checked_last(shared_->weighed, Shared::Weighed{held, nullptr, weight, shared_->count});
  }
  const Ty *weigh(const Ty *held) {
    const long long weight = tags_of(held, false);
    spend(weight);
    if (held->k == TK::Forward) checked_last(shared_->weighed, Shared::Weighed{nullptr, held, weight, shared_->count});
    return held;
  }
  // `_tags_of`: how many tags a tagged type has one within another, those that an IMPLICIT one took the place of left out,
  // and with `leads` those of what a reference stands for, down to the type (`_leads`).
  long long tags_of(const Ty *kind, bool leads) const {
    long long tags = 1;
    for (;; kind = resolved(kind, m_)) {
      for (const OwnTag &tag : kind->tags) tags += tag.ex;
      if (!leads || kind->k != TK::Forward) return tags;
    }
  }
  // `_doing`: `what` done, by which `unit` is read. What is wrong with it is told as `asking` does.
  template <class F>
  void doing(Unit *unit, F &&what) {
    struct Busy {
      Busy(Unit *u, Shared &s)
          : unit(u), shared(s), outer(std::exchange(s.inside, static_cast<const Inside *>(u->inside))), asked_by(s.whose) {
        if (unit->whose) shared.whose = static_cast<const Lowerer *>(unit->whose)->lowered_for;
        unit->whose = shared.whose;
        unit->busy = true;
        unit->refused = false;
        unit->needs = nullptr;
      }
      Busy(const Busy &) = delete;
      Busy &operator=(const Busy &) = delete;
      ~Busy() {
        unit->busy = false;
        shared.inside = outer;
        shared.whose = asked_by;
      }
      Unit *unit;
      Shared &shared;
      const Inside *outer;
      const Lowerer *asked_by;
    } busy(unit, *shared_);
    Counting now(*this, unit->part_of);
    try {
      what();
      unit->done = true;
    } catch (const Wait &waiting) {
      if (waiting.unit != unit) {
        now.waits = true;
        unit->needs = waiting.unit;
        unit->problem = waiting.problem;
        throw;
      }
      refused(unit, waiting.problem, {}, {}, false);  // it needs itself
      if (busy.asked_by != unit->whose) say_again(*unit, m_);
      refuse(S(waiting.problem, m_));
    } catch (const NotAtHand &e) {
      refused(unit, e.message, e.module, e.key, true);
      throw;
    } catch (const SemErr &e) {
      refused(unit, e.message, e.module, e.key, false);
      if (busy.asked_by != unit->whose) say_again(*unit, m_);
      throw;
    } catch (const SynErr &e) {
      refused(unit, e.message, {}, {}, false);
      if (busy.asked_by != unit->whose) say_again(*unit, m_);
      throw;
    }
  }
  // Why there is no such thing as `unit` was to be: as another module would be told, laid to its own (`SiblingRefused`)
  // unless it is laid to one already.
  static void refused(Unit *unit, std::string_view message, std::string_view module, std::string_view module_key,
                      bool absent) {
    const bool laid = absent || !module.empty();
    const Lowerer *whose = static_cast<const Lowerer *>(unit->whose);
    unit->refused = true;
    unit->absent = absent;
    unit->refusal.message = message;
    unit->refusal.module = laid ? module : std::string_view(whose->node->s);
    unit->refusal.key = laid ? module_key : std::string_view(whose->key);
  }
  // `unit`, which has to wait, read by `what` once that no longer has to, and before that by what asks for it.
  template <class F>
  void put_off(Unit *unit, F what) {
    unit->read = action([this, unit, does = std::move(what)]() mutable {
      if (!unit->done) doing(unit, does);
    });
    later(unit->read);
  }
  // `first`, which was tried and has to wait, for good: where it was is gone by the time it is read again.
  Unit *kept(const Unit &first) {
    Unit *unit = run_.pool.make<Unit>(first.name, m_);
    unit->inside = first.inside;
    unit->needs = first.needs;
    unit->problem = first.problem;
    unit->of = first.of;
    unit->whose = first.whose;
    unit->part_of = first.part_of;
    return unit;
  }
  // `_do`: `now` done, or, where that needs what is still being read, what `owned` answers, which has all that it needs,
  // once that is there.
  template <class F, class G>
  void do_(F &&now, G &&owned) {
    Unit first({}, m_);  // nothing can come to it, so it is kept only where it has to wait
    first.inside = shared_->inside;
    first.part_of = shared_->count;
    try {
      doing(&first, now);
    } catch (const Wait &) {
      put_off(kept(first), owned());
    }
  }
  // `_asked`: `unit`, no type, once it is read, which is now if it is not and need not wait. If what asks is on the way of
  // reading it, it is defined in terms of itself: `problem`.
  Unit *asked(Unit *unit, std::string_view problem) {
    if (!unit->done) {
      if (Waits waits = held_up(unit, problem, m_); waits.unit) throw Wait{waits.unit, S(waits.problem, m_)};
      Deep deep(run_.depth);
      unit->read->run();
    }
    return unit;
  }
  // `_wait`: put off what is being read, which needs the type that `reference` names: one still being read, or one that waits
  // for such a one. If that is what is being read itself, this is what is wrong with it (`problem`), as it is if the type
  // waits for none and so names nothing.
  [[noreturn]] void wait(const Ty *reference, std::string_view problem = {}) const {
    reference = as_far(reference, m_);
    S itself = only_itself(node->s, reference, m_);
    if (reference->unit)
      if (Waits waits = held_up(reference->unit, problem.empty() ? std::string_view(itself) : problem, m_); waits.unit)
        throw Wait{waits.unit, S(waits.problem, m_)};
    refuse(std::move(itself));
  }
  // `_there`: the type `built` is or names, which what is being read needs, without the tags of a reference to it.
  const Ty *there(const Ty *built, std::string_view problem = {}) {
    if (built->k != TK::Forward) return built;
    if (known(built, m_)->k == TK::Forward) wait(built, problem);
    return followed(resolved(built, m_));
  }
  // `_NEEDED`: what is wrong with a type whose definition needs a value of itself.
  S needed(std::string_view label, std::string_view name) const {
    return cat(m_, {label, ": a value of ", name, " is needed for the definition of that type itself (X.680 3.8.61)"});
  }
  // `_complete_tables`: what waited for the types to be built done, and what that makes wait, in order. What is refused
  // stays, and is refused of every module that comes to it: its table has not all its types. `passing`, what needs what is
  // not at hand is passed over.
  void complete_tables(bool passing = false) {
    for (; shared_->done < shared_->later.size(); ++shared_->done) {
      const Shared::Last<Action *> next = shared_->later[shared_->done];
      at_hand(passing, [&] { asking(next.whose, [&] { next.what->run(); }); });
    }
    cut_cycles(*shared_, run_.pool);
  }
  // `_asking`: what `read` makes while what the module of `owner` says is read: what is wrong there is that module's refusal,
  // whichever module's lowering came to it, and stays its refusal through all that needs it.
  template <class F>
  auto asking(const Lowerer *owner, F &&read) -> decltype(read()) {
    struct Whose {
      Whose(Shared &s, const Lowerer *of) : shared(s), asked_by(std::exchange(s.whose, of)) {}
      Whose(const Whose &) = delete;
      Whose &operator=(const Whose &) = delete;
      ~Whose() { shared.whose = asked_by; }
      Shared &shared;
      const Lowerer *asked_by;
    } whose(*shared_, owner->lowered_for);
    try {
      return read();
    } catch (const NotAtHand &) {
      throw;
    } catch (const SemErr &e) {
      if (!e.module.empty() || whose.asked_by == owner->lowered_for) throw;
      sibling_refused(owner->lowered_for, e.message);
    } catch (const SynErr &e) {
      if (whose.asked_by == owner->lowered_for) throw;
      sibling_refused(owner->lowered_for, e.message);
    }
  }
  // `SiblingRefused`.
  [[noreturn]] void sibling_refused(const Lowerer *sibling, const S &cause) const {
    throw SemErr{S(cause, m_), S(sibling->node->s, m_), S(sibling->key, m_)};
  }
  // `_held_tags`: a SEQUENCE or SET once the tags of its components are known to be distinct.
  const Ty *held_tags(Ty *built) {
    try {
      check_tags(built, run_.pool);
    } catch (const Crash &c) {
      if (c.type == "IncompleteReference") checked_last(shared_->deferred_tags, built);  // once its types are there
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
    std::optional<std::string_view> root;  // what the first arc is called before its number
    for (const LNode *arc : written) {
      bool at_start = std::exchange(first, false);
      // an instance of a parameterized value, of any of the three types a component may be a value of
      const LNode *instance = !arc->h1 && arc->c2 && arc->c2->k == A::ParameterizedRef ? arc->c2 : nullptr;
      if (!instance && (arc->hn || arc->c2)) {
        if (at_start && arc->h1) root = arc->s;
        arcs.push_back(number(arc->c2, arc->n, label, "32.4"));
        continue;
      }
      S name = instance ? reference(instance) : S(arc->s, m_);
      S known_arc = relative || instance ? S(m_) : arc_number(arcs, name, m_);
      if (!known_arc.empty()) {
        S why = number_needed(arcs, name, root, m_);
        if (!why.empty())
          refuse(cat(m_, {label, ": object identifier arc ", repr_of(name, m_), " is written with its number, ", name, "(",
                          known_arc, ")", why}));
        arcs.push_back(std::move(known_arc));
        continue;
      }
      const Val *defined;
      if (instance) {
        defined = value_instance(instance, label);
      } else if (arc->c1) {
        defined = mapped(arc->c1, cat(m_, {"dummy ", name}), nullptr, label);  // X.683 9.7
      } else {
        Found found = definitive ? Found{nullptr, nullptr} : value_named(name);
        if (!found.first) {
          S msg = cat(m_, {label, ": object identifier arc ", repr_of(name, m_)});
          if (name.find('.') != S::npos) msg += " names no value";
          else msg += cat(m_, {" has no number and is not a well-known arc name; write it as ", name, "(n)"});
          if (definitive) refuse(std::move(msg));
          unknown(name, label, std::move(msg));
        }
        defined = value_of(found, name);
      }
      if (defined->k == VK::Int) {
        const LNode *by = instance;
        if (!by) {
          LNode *r = lnode(A::RefValue, run_.pool);
          r->s = name;
          r->c1 = arc->c1;
          by = r;
        }
        arcs.push_back(number(by, S(m_), label, "32.4"));
      } else if ((defined->k == VK::RelOid && (relative || arcs.size() > 1)) ||
                 (defined->k == VK::Oid && !relative && at_start)) {
        spend(weight_of(defined));
        for (const S &a : defined->arcs) arcs.push_back(S(a, m_));
      } else {
        refuse(cat(m_, {label, ": object identifier component ", repr_of(name, m_), " is ", called(defined->k),
                        ", which has no place there (X.680 ", relative ? "33.5" : "32.5, 32.6", ")"}));
      }
    }
    if (relative) {
      if (arcs.empty()) refuse(cat(m_, {label, ": a relative object identifier has an arc (X.680 33.3)"}));
    }
    S problem = oid_violation(arcs, m_, relative);
    if (!problem.empty()) refuse(cat(m_, {label, ": ", problem}));
  }
  // `_number`: a number as the notation writes it, or the INTEGER value named in its place: the module's value of that
  // name, never the name the type itself gives a number (X.680 19.4, 22.5).
  S number(const LNode *by_value, std::string_view digits, std::string_view label, std::string_view clause,
           bool is_signed = false) {
    const Val *value = nullptr;
    if (!by_value) {
      if (is_signed || !big_neg(digits)) return S(digits, m_);
    } else if (by_value->k == A::ParameterizedRef) {
      value = value_instance(by_value, label, run_.integer);
    } else if (by_value->c1) {
      value = mapped(by_value->c1, cat(m_, {"dummy ", by_value->s}), run_.integer, label);
    } else {
      Found found = value_named(by_value->s);
      if (!found.first)
        unknown(by_value->s, label, cat(m_, {label, ": ", repr_of(by_value->s, m_),
                                             " stands for a number and names no value (X.680 ", clause, ")"}));
      value = value_of(found, by_value->s, run_.integer);
    }
    if (!value || value->k != VK::Int || (!is_signed && big_neg(value->s)))
      refuse(cat(m_, {label, ": ", by_value ? std::string_view(by_value->s) : digits, " is no ",
                      is_signed ? "" : "non-negative ", "INTEGER value (X.680 ", clause, ")"}));
    return S(value->s, m_);
  }
  // `_peel`: `peel_tag`, its number read where a value gives it (X.680 31.2.3).
  Peeled peel(const LNode *x, std::string_view label) {
    if (x && x->k == A::PreLowered && x->has_tag) x = built_actual(x);  // whose tag is EXPLICIT over some types
    Peeled p = peel_tag(x, run_.pool);
    if (p.tagged && p.by_value) p.number = number(p.by_value, p.number, label, "31.2.3");
    return p;
  }

  // --- types -----------------------------------------------------------------------------------------------------

  const Ty *type_by_name(std::string_view name) {
    if (Ty **t = types->find(name)) return *t;
    if (!index->types.has(name)) {
      if (const Ty *found = imported_type(name)) return found;
      S msg = cat(m_, {"module ", node->s, ": type ", repr_of(name, m_)});
      if (std::optional<std::string_view> from = source(name))
        msg += cat(m_, {" is imported from ", *from, ", which does not offer it"});
      else
        msg += " is referenced but never assigned, and no IMPORTS provides it";
      unknown(name, cat(m_, {"module ", node->s}), std::move(msg));
    }
    Unit *unit = unit_of(type_units_, name, name, [this](Unit *of) {
      of->whose = this;
      return action([this, of] { type_by_name(of->name); });
    });
    name = unit->name;  // which stays, whatever the one given is a view of
    if (!held_up(unit, {}, m_).unit)
      entering(unit, [&] {
        types->set(name, const_cast<Ty *>(as_assigned(type(*index->types.find(name), name), name)));
      });
    if (Ty **t = types->find(name)) return *t;
    return forward(name, types, unit);
  }
  // `_entering`: `build` done, which makes the type that `unit` is, one of its own: its recursion is a reference to it
  // (`forward`), and it is inside no body read in place. One that has to wait is built later, and what asked for it has a
  // reference meanwhile.
  template <class Build>
  void entering(Unit *unit, Build &&build) {
    struct Entered {
      Entered(V<Unit *> &those, Unit *u) : building(those) { building.push_back(u); }
      Entered(const Entered &) = delete;
      Entered &operator=(const Entered &) = delete;
      ~Entered() { building.pop_back(); }
      V<Unit *> &building;
    };
    try {
      Entered entered(building_, unit);
      doing(unit, build);
    } catch (const Wait &) {
      later(unit->read);
    }
  }
  // `_reading`: while what is `inside` those bodies is read (`Shared::inside`).
  struct Reading {
    Reading(Shared &shared, const Inside *inside) : s(shared), outer(std::exchange(shared.inside, inside)) {}
    Reading(const Reading &) = delete;
    Reading &operator=(const Reading &) = delete;
    ~Reading() { s.inside = outer; }
    Shared &s;
    const Inside *outer;
  };
  // `_unknown`: the refusal, at `where`, of a reference that nothing answers: `message`, unless the name is a parameterized
  // assignment's and is written as if it were not, or is one that leads away.
  [[noreturn]] void unknown(std::string_view name, std::string_view where, S message) {
    if (is_template(name))
      refuse(cat(m_, {where, ": ", name, " is parameterized, and is written without its actual parameters (X.683 9.2)"}));
    if (std::string_view away = known_as(name).away; !away.empty() && away != name)
      throw NotAtHand{{cat(m_, {where, ": ", name, " is another name for ", away, ", whose module is not available"}), S(m_), S(m_)}};
    unanswered(name, where, std::move(message));
  }
  // `_unanswered`: the refusal, at `where`, of a reference that nothing answers: `message` or, where it is one to another
  // module, that this offers nothing by that name, or that it is not there to ask, which is a refusal of its own kind
  // (`NotAtHand`).
  [[noreturn]] void unanswered(std::string_view name, std::string_view where, S message) {
    const std::size_t dot = name.rfind('.');
    const bool direct = dot == std::string_view::npos;
    V<std::string_view> listed(m_);
    if (direct) listed = index->sources(name, m_);
    else listed.push_back(name.substr(0, dot));
    if (const std::optional<std::string_view> away = absent(name)) {
      const bool imports = direct && std::find(listed.begin(), listed.end(), *away) != listed.end();
      throw NotAtHand{{cat(m_, {where, ": ", repr_of(name, m_), imports ? " is imported from " : " is of ", *away,
                                ", which is not available"}),
                       S(m_), S(m_)}};
    }
    if (listed.size() == 1 && !maker(mod_ref(listed[0]), direct ? name : name.substr(dot + 1)))
      refuse(cat(m_, {where, ": ", repr_of(name, m_), direct ? " is imported from " : " is of ", listed[0],
                      ", which does not offer it"}));
    refuse(std::move(message));
  }
  // `_absent`: the module that is not there to ask what `name` is: one that IMPORTS takes it from, the one that `name` says
  // itself, or one that either passes it on from (`maker`). None where each is at hand.
  std::optional<std::string_view> absent(std::string_view name) {
    const std::size_t dot = name.rfind('.');
    const std::string_view plain = dot == std::string_view::npos ? name : name.substr(dot + 1);
    V<std::string_view> from(m_);
    if (dot != std::string_view::npos) from.push_back(name.substr(0, dot));
    else from = index->sources(name, m_);
    for (std::string_view asked : from) {
      std::pmr::unordered_set<const Index *> seen(m_);
      for (Env *at = imported;;) {
        ModRef *const *held = at ? at->find(asked) : nullptr;
        if (!held || !*held) return asked;
        const Index *one = mod_index(*held);
        if (!seen.insert(one).second || !one->exports(plain) || one->assigned(plain, Kinds::any())) break;
        const V<std::string_view> sources = one->sources(plain, m_);
        if (sources.size() != 1) break;
        asked = sources[0];
        at = mod_imports(*held);
      }
    }
    return std::nullopt;
  }

  // --- names of other modules (X.680 13) -------------------------------------------------------------------------

  // `_reference`: a type's, template's or object's reference as written, `Name` or `Module.Name`.
  S reference(const LNode *x) { return x->h2 ? cat(m_, {x->s2, ".", x->s}) : S(x->s, m_); }
  ModRef *mod_ref(std::string_view module_name) {
    ModRef *const *mr = imported ? imported->find(module_name) : nullptr;
    return mr ? *mr : nullptr;
  }
  // `_maker`: the module that makes what `module` offers by `name`: itself or, where it imports that from one module and so
  // passes it on (RFC 5912's PKIX1Explicit-2009 passes ORAddress on), that one. nullptr where it offers none, or one on the
  // way is not there to ask. It is asked once of each of them.
  ModRef *maker(ModRef *module, std::string_view name) {
    V<Index *> way(m_);
    while (module) {
      Index *at = mod_index(module);
      if (ModRef *const *known = at->makers.find(name)) {
        module = *known;
        break;
      }
      at->makers.set(name, nullptr);  // so far: it may lead back to itself
      way.push_back(at);
      if (at->exports(name) && at->assigned(name, Kinds::any())) break;
      V<std::string_view> from = at->exports(name) ? at->sources(name, m_) : V<std::string_view>(m_);
      // none, or two: X.680 13 lets a module pass on neither of those
      Env *env = from.size() == 1 ? mod_imports(module) : nullptr;
      ModRef *const *next = env ? env->find(from[0]) : nullptr;
      module = next ? *next : nullptr;
    }
    for (Index *at : way) at->makers.set(name, module);
    return module;
  }
  // `_exported_type`: the type `name` as `module` offers it, its own or one that it passes on (`maker`), or nullptr.
  const Ty *exported_type(ModRef *module, std::string_view name) {
    ModRef *made = maker(module, name);
    return made && types_has(made, name) ? types_get(made, name) : nullptr;
  }
  // `_source`: the module IMPORTS lists `name` from. A name two modules' lists share means neither by itself.
  std::optional<std::string_view> source(std::string_view name) {
    V<std::string_view> all = index->sources(name, m_);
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
    for (std::string_view module : index->modules)
      if (ModRef *mr = mod_ref(module)) out.emplace_back(module, mr);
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
    if (std::optional<std::string_view> from = source(name)) return exported_type(mod_ref(*from), name);
    V<std::string_view> found(m_);
    ModRef *made = nullptr;
    for (const auto &[module_name, mr] : named_modules())
      if (types_has(mr, name) && mod_index(mr)->exports(name)) {
        found.push_back(module_name);
        made = mr;
      }
    only(name, found);
    return made ? types_get(made, name) : nullptr;
  }
  // `_named_type`: the type a reference denotes, nullptr when its module offers none of that name.
  const Ty *named_type(const LNode *x) {
    return x->h2 ? exported_type(mod_ref(x->s2), x->s) : type_by_name(x->s);
  }
  // `_imported_assignment`: the assignment of `kind` that `name`, which this module does not assign, denotes, with the
  // lowerer of the module that makes it; no assignment when no module does.
  Found imported_assignment(std::string_view name, Kinds kind) {
    if (std::optional<std::string_view> from = source(name)) return offered(*from, name, kind);
    V<std::string_view> found(m_);
    const LNode *made = nullptr;
    ModRef *by = nullptr;
    for (const auto &[module_name, mr] : named_modules()) {
      const Index *said = mod_index(mr);
      const LNode *a = said->assigned(name, kind);
      if (!a || !said->exports(name)) continue;
      found.push_back(module_name);
      made = a;
      by = mr;
    }
    only(name, found);
    return made ? Found{made, child(by)} : Found{nullptr, nullptr};
  }
  // `_offered`: the assignment of `kind` a module offers under `name`, with its lowerer: one it makes, or one that it passes
  // on (`maker`).
  Found offered(std::string_view module_name, std::string_view name, Kinds kind) {
    ModRef *by = maker(mod_ref(module_name), name);
    const LNode *made = by ? mod_index(by)->assigned(name, kind) : nullptr;
    return made ? Found{made, child(by)} : Found{nullptr, nullptr};
  }
  // `_elsewhere`: `imported_assignment` for a reference as written: `Module.name` is what that module offers.
  Found elsewhere(std::string_view name, Kinds kind) {
    std::size_t dot = name.rfind('.');
    if (dot == std::string_view::npos) return imported_assignment(name, kind);
    return offered(name.substr(0, dot), name.substr(dot + 1), kind);
  }

  // `_forward`: a reference to the type or instance `key`, which `unit` is still to be, and whose definition is `definition`
  // where no name of the module says it: while it is being built it closes the containment cycle from it through everything
  // entered since, back to it.
  Ty *forward(std::string_view key, Registry *registry, Unit *unit, const LNode *definition = nullptr) {
    Ty *f = run_.pool.make<Ty>(TK::Forward, m_);
    f->target = key;
    f->registry = registry;
    f->name = unit->name.empty() ? key : std::string_view(unit->name);
    for (auto at = std::find(building_.begin(), building_.end(), unit); at != building_.end(); ++at)
      f->cycle.push_back(S((*at)->name, m_));
    f->cycle.push_back(S(unit->name, m_));
    f->lowerer = this;
    f->definition = definition;
    f->unit = unit;
    checked_last(shared_->forwards, f);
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

  // `_type`: the type `x` denotes. `around` is what it is written in, which an at-notation in it counts (X.682 10.10): a
  // tag, a constraint and a contents constraint are no level, and what a reference leads to is written elsewhere.
  const Ty *type(const LNode *x, std::string_view label, const Level *around = nullptr) {
    Deep deep(run_.depth);
    spend(1);
    if (x && x->k == A::PreLowered) {
      if (x->pk != PK::Type)
        refuse(cat(m_, {label, ": a ", pk_name(x->pk), " actual is used where a type is required"}));
      x = built_actual(x);
      if (!x->has_tag) return x->ty;
      return weigh(with_tag(x->ty, x->tag_cls, x->tag_num, x->tag_explicit));
    }
    if (x && x->k == A::DummyType) return type(x->c1, label);
    if (x && x->k == A::TypeRef) {
      if (const Ty *found = named_type(x)) return as_imported(found, x);
      unknown(reference(x), label, cat(m_, {label, ": ", repr_of(reference(x), m_), " is no type of ", x->s2}));
    }
    if (x && x->k == A::ParameterizedRef) return as_imported(instantiate(x, label), x);
    if (x && x->k == A::Constrained) {
      x = with_its_table(x, run_.pool);
      const Ty *built = type(x->c1, label, around);
      hold_contents(x, built, label);
      return apply_constraints(built, x->l1, label, around);
    }
    if (x && x->k == A::OpenTypeNode) return open_type(x, label, around);
    if (x && x->k == A::ObjectFieldRef) return type_from(x, label);
    if (x && x->k == A::InstanceOf) return instance_of(x, label);
    if (x && x->k == A::Builtin) return as_written(builtin(x, label), x);
    if (x && x->k == A::Tagged) {
      Peeled p = peel(x, label);
      const Ty *built = type(p.inner, label, around);
      return weigh(with_tag(built, p.cls, p.number, explicit_(p.mode, built, p.inner)));
    }
    if (x && x->k == A::Prefixed) {
      JerSet given;
      const Jer *made = instruction(x->c2);
      given.of[made->kind] = made;
      return instructed(type(x->c1, label, around), given);
    }
    if (x && (x->k == A::SequenceOfType || x->k == A::SetOfType)) {
      const Level within(x, label, nullptr, {}, around);
      const Ty *element = type(x->c1, cat(m_, {label, " element"}), &within);
      Ty *t = run_.pool.make<Ty>(x->k == A::SequenceOfType ? TK::SequenceOf : TK::SetOf, m_);
      t->element = element;
      t->name = std::string_view(x->k == A::SequenceOfType ? "SEQUENCE OF " : "SET OF ");
      put_render_name(t->name, x->c1);
      if (x->h1) t->identifier = x->s;  // what it calls its items (X.680 26.9, 26.10)
      t->reference = reference_itself(x->c1);
      return as_written(t, x);
    }
    if (x && (x->k == A::SequenceType || x->k == A::SetType)) {
      Ty *t = run_.pool.make<Ty>(x->k == A::SequenceType ? TK::Sequence : TK::Set, m_);
      t->extensible = components(x, label, around, t->comps.own(), &t->trailing);
      t->name = label;
      return as_written(held_tags(t), x);
    }
    if (x && x->k == A::SelectionType) return selection(x, label);
    if (x && x->k == A::ChoiceType) {
      Ty *t = run_.pool.make<Ty>(TK::Choice, m_);
      t->extensible = components(x, label, around, t->comps.own());
      t->name = label;
      return as_written(held_choice(t), x);
    }
    refuse(cat(m_, {label, ": unsupported type node ", py_type_name(x)}));
  }

  // --- encoding instructions (X.680 31.3, 54; X.697 8 to 13) ---------------------------------------------------------

  // Whether `target` is one of those an instruction of the encoding control section, `item`, is for.
  static bool has_target(const LNode *item, std::string_view target) {
    return std::find(item->ss.begin(), item->ss.end(), target) != item->ss.end();
  }
  // `_instruction`: the instruction `x`, which this module writes: one for every type that it is given to. No type depends on
  // a string in it, and the type of that may have the instruction itself: they are read once the types are there, and the
  // module has them all.
  const Jer *instruction(const LNode *x) {
    const auto [known, first] = instructions_.try_emplace(x, nullptr);
    if (first) {
      Jer *made = run_.pool.make<Jer>(jer_kind(x), x->f1, m_);
      if (!x->l1.empty()) later(action([this, x, made] { read_strings(x, made); }));
      known->second = made;
    }
    return known->second;
  }
  // `_read_strings`: what the instruction `x` has after each AS (X.697 16.1, 18.1) given to `made`: a keyword, or a
  // character string, which counts for nothing that is read (`counted`).
  void read_strings(const LNode *x, Jer *made) {
    const S label = cat(m_, {"module ", node->s, ": a JER ", x->s});
    V<Jer::Change> changes(m_);
    counted(
        [&] {
          for (const LNode *change : x->l1)
            changes.push_back(Jer::Change{S(change->s, m_), change->h2 ? S(change->s2, m_) : string(change->c1, label),
                                          change->h2});
        },
        true);
    made->changes = std::move(changes);
  }
  // `_string`: the value `x` of a restricted character string type, where nothing says which of them it is (X.697 9.5): two
  // numbers are an IA5String's character and four another's (X.680 41.8).
  S string(const LNode *x, std::string_view label) {
    std::size_t cells = 0;
    if (x->k == A::BracedValue && !x->l1.empty()) {
      if (std::all_of(x->l1.begin(), x->l1.end(), in_a_string)) {
        S whole(m_);
        for (const LNode *item : x->l1) whole += string(item, label);
        return whole;
      }
      for (const LNode *item : x->l1) cells += item->k == A::IntValue;
    }
    return S(value(x, cells == 2 ? run_.ia5_string : run_.utf8_string, label)->s, m_);
  }
  // `_given`: what the JER encoding control section gives the types that `target` stands for, and to one that is a type
  // assignment's what it gives ALL of those too: the last of each kind in the order of the section (X.697 12.2, 12.3,
  // 13.1.3). It is this module's, whichever the type is read for.
  const JerSet *given(std::string_view target, bool assigned = false) {
    const S key = cat(m_, {assigned ? "ALL " : "", target});
    if (const JerSet *const *known = targeted_.find(key)) return *known;
    JerSet *out = run_.pool.make<JerSet>();
    asking(this, [&] {
      for (const LNode *item : node->c2->l2) {
        if (!has_target(item, target) && !(assigned && has_target(item, "ALL"))) continue;
        const Jer *made = instruction(item->c1);
        out->of[made->kind] = made;
      }
    });
    targeted_.set(key, out);
    return out;
  }
  // `_instructed`: `built` with the instructions `given` to it: a type of its own, for they are nothing to what it is made
  // of. A NAME is a component's (`name_given`), and no type has one.
  const Ty *instructed(const Ty *built, const JerSet &given) {
    JerSet *put_on = run_.pool.make<JerSet>(given);
    put_on->of[kJerName] = nullptr;
    if (std::none_of(std::begin(put_on->of), std::end(put_on->of), [](const Jer *made) { return made; })) return built;
    auto make = [this, put_on](const Ty *of) -> const Ty * {
      Ty *made = copy_ty(of, run_.pool);
      JerSet *all = run_.pool.make<JerSet>(*put_on);
      for (std::size_t k = 0; k < kJerKinds; ++k)
        if (!all->of[k] && of->instructions) all->of[k] = of->instructions->of[k];
      made->instructions = all;
      return made;
    };
    return once_built(followed(built), make, [&] { return make; });
  }
  // `_as_written`: `built`, just made of `x`, a type that this module writes in place, with what the control section gives
  // every one of its kind (X.697 12.3).
  const Ty *as_written(const Ty *built, const LNode *x) {
    return gives_ ? instructed(built, *given(target_of(x))) : built;
  }
  // `_as_imported`: `found`, the type that the reference `x` denotes, with what the control section gives all that IMPORTS
  // lists from its module: here alone, for what another module takes of this one is without it (X.697 12.4).
  const Ty *as_imported(const Ty *found, const LNode *x) {
    if (!gives_ || (!x->h2 && index->assigned(x->s, Kinds::any()))) return found;
    const std::optional<std::string_view> from = x->h2 ? std::string_view(x->s2) : source(x->s);
    const std::span<const std::string_view> listed = index->listed(x->s);
    if (!from || std::find(listed.begin(), listed.end(), *from) == listed.end()) return found;
    const JerSet *all = given(cat(m_, {"ALL IMPORTS FROM ", *from}));
    std::pmr::unordered_map<const Ty *, const Ty *> &made = imported_as_[all];
    if (const auto known = made.find(found); known != made.end()) return known->second;
    const Ty *here = instructed(found, *all);
    made.emplace(found, here);
    return here;
  }
  // `_as_assigned`: `built`, the type that this module assigns to `name`, with what the control section gives ALL of those
  // (X.697 12.2). The prefixes that the type is written under come after that, from the inside out (13.1.4).
  const Ty *as_assigned(const Ty *built, std::string_view name) {
    if (!gives_all_ || index->assigned(name, A::TypeAssignment)->f1) return built;
    const LNode *x = *index->types.find(name);
    bool after[kJerKinds] = {};
    for (; x->k == A::Prefixed || x->k == A::Tagged || x->k == A::Constrained; x = x->c1)
      if (x->k == A::Prefixed) after[jer_kind(x->c2)] = true;
    JerSet all = *given(target_of(x), true);
    for (std::size_t k = 0; k < kJerKinds; ++k)
      if (after[k]) all.of[k] = nullptr;
    return instructed(built, all);
  }
  // `_name_given`: the NAME of a component whose type is written `x` (X.697 16.1.3): of its prefixes the outermost that is
  // one or takes one off, else what the control section gives the types of its kind. What a reference names has none for it
  // (9.9).
  const Jer *name_given(const LNode *x) {
    for (;; x = x->c1) {
      if (x->k == A::Prefixed && jer_kind(x->c2) == kJerName) return instruction(x->c2);
      if (x->k == A::PreLowered && x->c2) return static_cast<Lowerer *>(x->owner)->name_given(x->c2);
      if (x->k != A::Prefixed && x->k != A::Tagged && x->k != A::Constrained && x->k != A::DummyType)
        return gives_ ? given(target_of(x))->of[kJerName] : nullptr;
    }
  }

  // The CHOICE just made, once the tags of its alternatives are known to be distinct: now or, where an alternative is of a
  // type still being built, once the module is complete. What a tag, a constraint or a column makes of it has the same
  // alternatives, which are not held to that again (`schema.another`).
  const Ty *held_choice(Ty *made) {
    refusing([&] {
      choice_post_init(made, run_.pool);
      return 0;
    });
    if (!made->tags_checked) checked_last(shared_->deferred_tags, made);
    return made;
  }

  std::string_view pdv_name(const Ty *t) const { return pdv_named(t, run_); }

  // `_hold_contents` (X.682 11.3): a type with a contents constraint has no other constraint, beside it or by the
  // references it is reached through, which say so of a type that is still being built. A table constraint is one of a
  // class's field, not of the type it has.
  void hold_contents(const LNode *x, const Ty *built, std::string_view label) {
    std::size_t applied = 0;
    bool contents = false, held = built->contains || built->has_encoded_by;
    for (const LNode *c : x->l1) {
      applied += !(c && c->k == A::TableConstraint);
      contents = contents || (c && c->k == A::ContentsConstraint);
    }
    V<const LNode *> before(m_);
    if (contents || (applied && built->k == TK::Forward))
      counted([&] { return reads_as(x->c1, V<SeenKey>(m_), true, &before); }, true);
    for (const LNode *c : before) held = held || (c && c->k == A::ContentsConstraint);
    if (contents) held = held || applied > 1 || !before.empty() || built->constraint;
    if (applied && held) refuse(one_constraint(label));
  }
  // `_ONE_CONSTRAINT`.
  S one_constraint(std::string_view label) {
    return cat(m_, {label, ": a type with a contents constraint has no other constraint, written with it or by a "
                           "reference (X.682 11.3)"});
  }
  // `_hold_a_string` (X.682 11.3): the types that a contents constraint is one on.
  void hold_a_string(const Ty *built, std::string_view label) {
    if (built->k != TK::Primitive || (built->universal != 4 && built->universal != 3) || built->named_bits())
      refuse(cat(m_, {label, ": a contents constraint applies only to OCTET STRING and to BIT STRING without a "
                             "NamedBitList (X.682 11.3)"}));
  }
  // `_contents`: what a contents constraint says a string holds (X.682 11): the type and how it is written, nothing where
  // none is said, and whether it names the rules of its encoding, by their `arcs`.
  bool contents_of(const LNode *x, std::string_view label, const Level *around, const Ty *&contained,
                   std::string_view &written, V<S> &arcs) {
    contained = x->c1 ? type(x->c1, cat(m_, {label, " CONTAINING"}), around) : nullptr;
    if (contained) written = reference_itself(x->c1);
    return encoded_by(x->c2, label, arcs);
  }
  // `_hold_parameters` (X.682 9.3): each parameter of a user-defined constraint is a type, an object set or a class that
  // there is, or a value of its governor, a type, or an object of it, a class.
  void hold_parameters(const LNode *x, std::string_view label) {
    V<Node *> parameters(m_);
    reread(x->s.empty() ? std::string_view("{}") : std::string_view(x->s), label, "parameter list", [&](Parser &p) {
      p.constraint_parameters(parameters);
      return 0;
    });
    const Bindings *scope = x->scope ? dummies(x->scope) : nullptr;
    for (const Node *parameter : parameters) {
      const LNode *governor = from_node(parameter, run_.pool), *held = nullptr;
      if (governor->k == A::OpenTypeValue) {
        held = governor->c2;
        governor = governor->c1;
      }
      const Named of = names(governor, scope, label);
      if (!held) continue;
      if (held->k == A::BracedActual) {
        LNode *text = copy_node(held, run_.pool);
        text->scope = x->scope;
        held = text;
      } else if (scope && !(of.cls && held->k == A::RefValue)) {
        held = substitute(held, scope);
      }
      if (of.cls) {
        hold_object(held, of.cls, scope, label);
      } else if (of.type) {
        value(held, of.type, label);
      } else {
        refuse(cat(m_, {label, ": a value in a user-defined constraint has a type, or a class, before it (X.682 9.3)"}));
      }
    }
  }
  // `_hold_object`: an object after its class in a user-defined constraint (X.682 9.3), as a value is read.
  void hold_object(const LNode *x, const XClass *cls, const Bindings *scope, std::string_view label) {
    if (x->k == A::RefValue) {
      LNode *named = lnode(A::Name, run_.pool);
      named->s = scope ? renamed(x->s, scope, {PK::Object}) : S(x->s, m_);
      x = named;
    }
    if (x->k != A::Name && x->k != A::BracedActual && x->k != A::FieldValue && x->k != A::ParameterizedRef)
      refuse(cat(m_, {label, ": an object of ", cls->name, " follows it in a user-defined constraint (X.682 9.3)"}));
    XObject *read = object_of(x, cls, cat(m_, {cls->name, " object"}), label);
    later(action([this, read] { complete(read); }));
  }
  // `_names`: what a parameter of a user-defined constraint names, or the governor of one: a class, a type, or neither for
  // an object set.
  struct Named {
    const XClass *cls = nullptr;
    const Ty *type = nullptr;
  };
  Named names(const LNode *x, const Bindings *scope, std::string_view label) {
    if (x->k == A::TypeRef) {
      if (const Binding *bound = scope && !x->h2 ? scope->get(x->s) : nullptr) {
        if (bound->kind == PK::Class) return Named{class_of(as_name(bound, x->s, {PK::Class}), label), nullptr};
        if (bound->kind != PK::ObjectSet) return Named{nullptr, type(substitute(x, scope), label)};
        object_set(as_name(bound, x->s, {PK::ObjectSet}), label);
        return Named{};
      }
      const S name = reference(x);
      if (const XClass *cls = class_named(name)) return Named{cls, nullptr};
      if (has_objects(name, true)) {
        object_set(name, label);
        return Named{};
      }
    }
    if (scope) x = substitute(x, scope);
    if (x->k == A::ParameterizedRef) {
      Instance of = instance(x, {A::TypeAssignment, A::ClassAssignment, A::ObjectSetAssignment},
                             "a type, an object set or a class", label);
      if (of.assignment->c1->k == A::ClassAssignment) return Named{class_instance(x, label, nullptr), nullptr};
      if (of.assignment->c1->k == A::ObjectSetAssignment) {
        complete_later(object_instance(x, label).set);
        return Named{};
      }
    }
    return Named{nullptr, type(x, label)};
  }
  // The objects of `held` completed once the types are built (`complete`).
  void complete_later(XSet *held) {
    later(action([this, held] {
      for (XObject *obj : held->objects) complete(obj);
      held->completed = true;
    }));
  }

  // `_apply_constraints`: `built` under the constraints written after it, each applied after the ones before it. An
  // encoding rule reads those of an integer, a string, a REAL and a list (X.691 10.3, X.696 8.2). Of a SEQUENCE, a SET, a
  // CHOICE and an open type none does, and a checker of values holds values to them. A general constraint (X.682 8.1) is no
  // subtype constraint, and has no place in the series: the extensibility of the ones before it is what it was (X.680
  // 50.11's NOTE).
  const Ty *apply_constraints(const Ty *built, const V<LNode *> &given, std::string_view label,
                              const Level *around = nullptr) {
    built = followed(built);
    V<const LNode *> written(m_);
    for (const LNode *c : given) written.push_back(set_written(c, label));
    for (const LNode *c : written)
      if (c && c->k == A::UserConstraint)
        do_([&] { hold_parameters(c, label); },
            [&] { return [this, c, where = S(label, m_)] { hold_parameters(c, where); }; });
    bool table = false;
    const LNode *contents = nullptr;
    V<const Con *> subtypes(m_);
    for (const LNode *c : written) {
      table = table || (c && c->k == A::TableConstraint);
      if (!contents && c && c->k == A::ContentsConstraint) contents = c;
      if (c && c->k == A::Constraint) subtypes.push_back(c->con);
    }
    if (!contents && subtypes.empty()) {
      if (table)
        do_([&] { hold_no_pdv(there(built), label); },
            [&] { return [this, built, where = S(label, m_)] { hold_no_pdv(there(built), where); }; });
      return built;
    }
    return once_built(
        built, [&](const Ty *of) { return constrained(of, contents, subtypes, label, around); },
        [&] {
          return [this, contents, applied = V<const Con *>(subtypes.begin(), subtypes.end(), m_), where = S(label, m_),
                  within = kept(around)](const Ty *of) { return constrained(of, contents, applied, where, within); };
        });
  }
  // What is around a type, for good: the levels of one that has to wait are gone by the time it is read.
  const Level *kept(const Level *around) {
    if (!around) return nullptr;
    const Items *items = around->items ? run_.pool.make<Items>(*around->items, m_) : nullptr;
    std::string_view label = run_.pool.make<KeyText>(around->label, m_)->text;
    return run_.pool.make<Level>(around->node, label, items, around->name, kept(around->outer));
  }
  // `of` under a constraint on its contents, where there is one, and the subtype constraints after that.
  const Ty *constrained(const Ty *of, const LNode *contents, const V<const Con *> &subtypes, std::string_view label,
                        const Level *around) {
    hold_no_pdv(of, label);
    if (contents) {
      hold_a_string(of, label);
      Ty *copy = copy_ty(of, run_.pool);
      V<S> arcs(m_);
      std::string_view written;
      copy->has_encoded_by = contents_of(contents, label, around, copy->contains, written, arcs);
      copy->reference = written;
      copy->encoded_by.set(std::move(arcs));
      of = copy;
    }
    return subtypes.empty() ? of : under(of, subtypes, label);
  }
  void hold_no_pdv(const Ty *built, std::string_view label) {
    std::string_view identified = pdv_name(built);
    if (!identified.empty() && identified != "EXTERNAL")
      refuse(cat(m_, {label, ": a constraint on ", identified,
                      " can fix its identification, and PER then encodes the data value alone (X.691 10.3.15, 28.1, "
                      "31.1); this compiler does not read one"}));
  }
  // `_under`: `built` under the subtype constraints `applied`.
  const Ty *under(const Ty *built, const V<const Con *> &applied, std::string_view label) {
    const Con *whole = combined(built, applied, label);
    Ty *copy = copy_ty(built, run_.pool);
    copy->constraint = whole;
    return copy;
  }
  // `_once_built`: what `make` makes of `built` by a constraint, if all that it needs is there. If something it needs is
  // still being read, `built` itself or what the constraint has a value or the values of, it is a reference, whose own name
  // for it no other reference has, to what is made once that is there, by what `owned` answers, which has all it needs.
  template <class F, class G>
  const Ty *once_built(const Ty *built, F &&make, G &&owned) {
    const bool forward = built->k == TK::Forward;
    const Ty *made = nullptr;
    Unit first(built->name, m_);
    first.inside = shared_->inside;
    first.part_of = shared_->count;
    first.of = built;
    try {
      doing(&first, [&] { made = make(there(built)); });
    } catch (const Wait &) {
    }
    if (made && !forward) return made;
    Ty *f = run_.pool.make<Ty>(TK::Forward, m_);
    f->target = forward ? built->target : built->name;
    f->registry = run_.pool.make<Registry>(run_.pool);
    f->name = built->name;
    f->lowerer = this;
    if (forward) {
      for (const S &c : built->cycle) f->cycle.push_back(S(c, m_));
      for (const OwnTag &t : built->tags) f->tags.push_back(OwnTag{t.cls, S(t.number, m_), t.ex});
    }
    f->narrowed = true;
    f->unit = kept(first);
    f->unit->done = first.done;
    checked_last(shared_->forwards, f);
    if (made)
      f->registry->set(f->target, const_cast<Ty *>(made));
    else
      put_off(f->unit, [this, built, f, make_it = owned()]() mutable {
        f->registry->set(f->target, const_cast<Ty *>(make_it(there(built))));
      });
    return f;
  }

  // `_combined`: the one constraint that `applied`, each after the other, and the one `built` has make.
  const Con *combined(const Ty *built, const V<const Con *> &applied, std::string_view label) {
    const Con *whole = serial({}, read_constraints(built, applied, label), {}, run_.pool);
    // SERIAL APPLICATION (X.680 50.11): the intersection, the parent's extension marker dropped
    if (built->constraint) whole = serial({built->constraint, whole}, V<const Con *>(m_), {}, run_.pool);
    refusing([&] {
      require_satisfiable(whole, label, characters_of(built), run_.pool);
      return 0;
    });
    return whole;
  }

  // `_read_constraints`: each of the constraints `applied` to `built` one after another, with its names and contained
  // subtypes replaced by what they stand for and every value it writes one that the type has.
  V<const Con *> read_constraints(const Ty *built, const V<const Con *> &applied, std::string_view label) {
    int universal = built->k == TK::Primitive ? built->universal : -1;
    int ended = universal == 9 || is_restricted_string(universal) ? universal : -1;
    V<const Con *> resolved(m_), written(m_), earlier(m_);
    for (const Con *c : applied) {
      const Con *before = serial({built->constraint}, resolved, {nullptr}, run_.pool);
      weigh(before);  // what each is applied to is a type too (X.680 50.8)
      // The parent type holds what the constraint itself writes. A contained subtype may be wider than its parent, and
      // then contributes the values the two share (X.680 51.3).
      written.push_back(written_constraint(c, built, before, label));
      const Con *whole = resolve_constraint(written.back(), built, label, true, before);
      resolved.push_back(refusing([&] { return ClosedEnds(before, ended, label, run_.pool)(whole); }));
      weigh(resolved.back());
    }
    const Ty *kind = defined(built, m_);
    for (std::size_t k = 0; k < applied.size(); earlier.push_back(resolved[k++])) {
      const Con *parent = told_apart(kind) ? serial({built->constraint}, earlier, {nullptr}, run_.pool) : nullptr;
      if (parent) {  // each value is looked up in it
        V<const Val *> values(m_);
        bcir::asn1_lower::written(written[k], values);
        long long letters = 0;
        for (const Val *v : values) letters += weight_of(v);
        spend(bcir::asn1_lower::look_ups(parent, run_.pool) * letters);
      }
      const Val *named =
          outside_root(parent, written[k], [&](const Val *v) { return is_an_addition(kind, v, run_.pool); }, run_.pool);
      const S *size = named ? nullptr : size_below_zero(written[k], m_);
      if (!named && !size) continue;
      S msg = cat(m_, {label, ": constraint "});
      put_con(msg, written[k]);
      msg += " names ";
      if (named) {
        put_render(msg, named);
        msg += ", which the type it is applied to does not have in its extension root (X.680 50.8, 50.10, 50.11)";
      } else {
        msg += cat(m_, {"the size ", *size, ", and a size is an INTEGER (0..MAX) (X.680 51.5.3)"});
      }
      refuse(std::move(msg));
    }
    return resolved;
  }

  // `_written_constraint`: `c`, applied to `built` after what `before` says of it, with each name of a value in it replaced
  // by that value, one of the type's. A contained subtype stays the name it is.
  const Con *written_constraint(const Con *c, const Ty *built, const Con *before, std::string_view label) {
    const Con *read = resolve_constraint(kept_constraint(c, built, before, label), built, label, false);
    return HeldConstraint(read, built, label, run_.integer, run_.pool)();
  }

  // `_kept_constraint`: `c` on `built` with the elements read that the parser kept as text, not knowing the type: an inner
  // type constraint, a pattern, and a value, or a range, that is written in braces, as a bstring or hstring, as a real
  // number, a NULL or a CHOICE value. What says nothing of this type stays its text, and is refused with it
  // (`HeldConstraint`). A number is a REAL's value where the type is one, base 2 where `before`, the constraint so far,
  // leaves no other (X.680 21.8).
  const Con *kept_constraint(const Con *c, const Ty *built, const Con *before, std::string_view label) {
    const Ty *kind = known(built, m_);
    OnType on{kind, kind, label};
    if (on.real()) {
      Ty *governor = copy_ty(kind, run_.pool);
      governor->constraint = before;
      on.governor = governor;
    }
    return kept(c, on);
  }
  // The type `kind` that a constraint is on, which `label` says; `governor` is that of a value written in it.
  struct OnType {
    const Ty *kind, *governor;
    std::string_view label;
    bool real() const { return kind->k == TK::Primitive && kind->universal == 9; }
  };
  const Con *kept(const Con *c, const OnType &on) {
    if (!c) return nullptr;
    Con *n = nullptr;
    switch (c->k) {
      case CK::Unmod: return c->taken ? c : kept_text(c, on);
      case CK::Single:
        n = run_.pool.make<Con>(CK::Single, m_);
        n->value = kept_value(c->value, on);
        return n;
      case CK::Range:
        n = run_.pool.make<Con>(CK::Range, m_);
        n->lo = kept_value(c->lo, on);
        n->hi = kept_value(c->hi, on);
        n->lo_open = c->lo_open;
        n->hi_open = c->hi_open;
        return n;
      case CK::Size:
        n = run_.pool.make<Con>(CK::Size, m_);
        n->inner = kept_constraint(c->inner, run_.integer, nullptr, on.label);
        return n;
      case CK::From:
        n = run_.pool.make<Con>(CK::From, m_);
        n->inner = kept(c->inner, on);
        return n;
      case CK::Union:
      case CK::Inter:
        n = run_.pool.make<Con>(c->k, m_);
        for (const Con *p : c->parts) n->parts.push_back(kept(p, on));
        return n;
      case CK::Ext:
        n = run_.pool.make<Con>(CK::Ext, m_);
        n->root = kept(c->root, on);
        n->additions = kept(c->additions, on);
        return n;
      case CK::Except:
        n = run_.pool.make<Con>(CK::Except, m_);
        n->base = kept(c->base, on);
        n->excluded = kept(c->excluded, on);
        return n;
      default: return c;
    }
  }
  void hold_no_value(const OnType &on) {
    if (on.kind->k == TK::OpenType)
      refuse(cat(m_, {on.label, ": an open type takes a type as its constraint, and no value (X.680 51.1, 51.6)"}));
  }
  // An end of an element that the parser read: a value, a name, or nullptr for MIN and MAX.
  const Val *kept_value(const Val *v, const OnType &on) {
    hold_no_value(on);
    if (!on.real() || !v || v->k != VK::Int) return v;
    LNode *number = lnode(A::IntValue, run_.pool);
    number->n = v->s;
    return value_as(number, on.governor, on.label);
  }
  // And of one it kept as text, whose dummies are of `scope`.
  const Val *kept_value(const Node *x, const Scope *scope, const OnType &on) {
    hold_no_value(on);
    return x ? value_as(scoped(from_node(x, run_.pool), scope), on.governor, on.label) : nullptr;
  }
  const Con *kept_text(const Con *c, const OnType &on) {
    std::string_view text = c->name;
    auto begins = [&](std::string_view word) { return text.substr(0, word.size()) == word; };
    const TK k = on.kind->k;
    Con *made = nullptr;
    if (begins("WITH COMPONENTS ")) {
      if (on.real()) return real_components(c, on.label);
      const bool fielded = (k == TK::Sequence || k == TK::Set || k == TK::Choice) && pdv_name(on.kind).empty();
      return fielded ? component_constraints(c, on.kind, on.label) : c;
    }
    if (begins("WITH ")) {
      if (k != TK::SequenceOf && k != TK::SetOf) return c;
      const Node *item = reparse_notation(text, on.label, "constraint on elements", &Parser::parse_item_constraint);
      made = run_.pool.make<Con>(CK::WithComponent, m_);
      constrain(made, 0, item->ss[0], on.kind->element, cat(m_, {on.label, " element"}), c->scope);
      return made;
    }
    if (begins("PATTERN ")) {
      if (!is_a_string(on.kind)) return c;
      const Node *read = reparse_notation(text, on.label, "pattern", &Parser::parse_pattern);
      made = run_.pool.make<Con>(CK::Unmod, m_);
      made->name = std::string_view("PATTERN ");
      put_render(made->name, value(scoped(from_node(read, run_.pool), c->scope), run_.a_pattern, on.label));
      return made;
    }
    if (begins("SETTINGS ")) return c;
    if (text == "NULL" && k == TK::OpenType) return named_subtype(text, c->scope);  // its TypeConstraint
    const Node *read = reparse_notation(text, on.label, "value or range", &Parser::parse_value_element);
    if (read->t != T::CRange) {
      made = run_.pool.make<Con>(CK::Single, m_);
      made->value = kept_value(read->p, c->scope, on);
      return made;
    }
    made = run_.pool.make<Con>(CK::Range, m_);
    made->lo = kept_value(read->p, c->scope, on);
    made->hi = kept_value(read->q, c->scope, on);
    made->lo_open = read->f;
    made->hi_open = read->g;
    return made;
  }

  // `_component_constraints`: X.680 51.8.5's inner type constraint on `kind`, a SEQUENCE, a SET or a CHOICE, kept as the
  // text of `written`: each component it names is one there is, named once, a SEQUENCE's in their order (51.8.6). PRESENT,
  // ABSENT or OPTIONAL is said of one marked OPTIONAL (51.8.10.1), and of a CHOICE's alternative the first of them at most
  // once, or the second (51.8.10.2).
  const Con *component_constraints(const Con *written, const Ty *kind, std::string_view label) {
    const Node *all = reparse_notation(written->name, label, "component list", &Parser::parse_component_constraints);
    const bool chosen = kind->k == TK::Choice;
    const Parts &told = parts_of(kind, run_.pool);
    const V<Flat> &parts = told.flat;
    spend(static_cast<long long>(parts.size()));
    V<char> seen(parts.size(), '\0', m_);
    V<const Comp *> held(m_);
    const S said = cat(m_, {label, ": WITH COMPONENTS"});
    std::size_t last = 0;
    const Node *present = nullptr;
    Con *made = run_.pool.make<Con>(CK::WithComponents, m_);
    made->partial = all->f;
    for (const Node *one : all->xs) {
      const S name = repr_of(one->a, m_);
      const std::string_view word = one->b;
      const auto found = told.at.find(one->a);
      if (found == told.at.end())
        refuse(cat(m_, {said, " names ", name, ", and ", kind->name, " has no such ",
                        chosen ? "alternative" : "component", " (X.680 51.8.6)"}));
      const std::size_t at = found->second;
      if (seen[at]) refuse(cat(m_, {said, " names ", name, " twice (X.680 51.8.6)"}));
      if (kind->k == TK::Sequence && at < last)
        refuse(cat(m_, {said, " names ", name, " out of the order of ", kind->name, "'s components (X.680 51.8.6)"}));
      seen[at] = 1;
      last = at;
      if (chosen && word == "OPTIONAL")
        refuse(cat(m_, {label, ": an alternative is constrained to be PRESENT or ABSENT (X.680 51.8.10.2), and ", name,
                        " of ", kind->name, " is OPTIONAL there"}));
      if (chosen && word == "PRESENT") {
        if (present)
          refuse(cat(m_, {said, " has PRESENT for ", repr_of(present->a, m_), " and for ", name,
                          ", and a value has one alternative (X.680 51.8.10.2)"}));
        present = one;
      }
      if (!word.empty() && !chosen && !parts[at].c->optional)
        refuse(cat(m_, {label, ": ", word, " constrains a component marked OPTIONAL (X.680 51.8.10.1), and ", name,
                        " of ", kind->name, " is not"}));
      made->listed.push_back(Con::Listed{one->a, one->b, nullptr});
      held.push_back(parts[at].c);
    }
    for (std::size_t k = 0; k < held.size(); ++k)
      if (const Node *one = all->xs[k]; !one->ss.empty())
        constrain(made, k, one->ss[0], held[k]->type, cat(m_, {label, ".", one->a}), written->scope);
    return made;
  }
  // What `made`, an inner type constraint, says of an element, or of the component it lists at `at`.
  static void give(Con *made, std::size_t at, const Con *inner) {
    (made->k == CK::WithComponent ? made->inner : made->listed[at].inner) = inner;
  }
  // `_constrain`: `made`, an inner type constraint, completed at `at` by the constraint that `text` puts on a component or on
  // the elements, a `kind`: now, or once what it needs is there.
  void constrain(Con *made, std::size_t at, std::string_view text, const Ty *kind, std::string_view where,
                 const Scope *scope) {
    do_([&] { completed(made, at, text, kind, where, scope); }, [&] {
      return [this, made, at, kind, scope, notation = S(text, m_), label = S(where, m_)] {
        completed(made, at, notation, kind, label, scope);
      };
    });
  }
  void completed(Con *made, std::size_t at, std::string_view text, const Ty *kind, std::string_view where,
                 const Scope *scope) {
    struct Completing {
      Completing(Shared &shared, const Con *con) : s(shared) { s.completing.push_back(con); }
      Completing(const Completing &) = delete;
      Completing &operator=(const Completing &) = delete;
      ~Completing() { s.completing.pop_back(); }
      Shared &s;
    };
    const Ty *of = there(kind);
    Completing completing(*shared_, made);
    give(made, at, inner_constraint(text, of, where, scope));
  }
  // `_inner_constraint`: the constraint that an inner type constraint puts on a component or an element, a `kind`, from its
  // `text` (X.680 51.8): as it is written, without what the type itself says, and nullptr for one that no model reads.
  const Con *inner_constraint(std::string_view text, const Ty *kind, std::string_view where, const Scope *scope) {
    Deep deep(run_.depth);
    const LNode *x = from_node(reparse_notation(text, where, "constraint", &Parser::parse_inner_constraint), run_.pool);
    if (scope) x = substitute_constraint(x, dummies(scope));
    if (x->k == A::UserConstraint) {
      hold_parameters(x, where);
      return nullptr;
    }
    if (x->k == A::TableConstraint)
      refuse(cat(m_, {where, ": a table constraint in an inner type constraint is one this compiler does not read (X.680 "
                             "51.8.3, X.682 10.1)"}));
    const bool contents = x->k == A::ContentsConstraint;
    if (kind->contains || kind->has_encoded_by || (contents && kind->constraint)) refuse(one_constraint(where));
    if (contents) {
      hold_a_string(kind, where);
      Con *made = run_.pool.make<Con>(CK::Containing, m_);
      std::string_view written;
      made->has_encoded_by = contents_of(x, where, nullptr, made->type, written, made->encoded_by);
      if (made->type) called_as(made, x->c1);
      return made;
    }
    V<const Con *> applied(m_);
    applied.push_back(x->con);
    const Con *read = read_constraints(kind, applied, where)[0];
    refusing([&] {
      const Con *whole = serial({kind->constraint, read}, V<const Con *>(m_), {}, run_.pool);
      require_satisfiable(whole, where, characters_of(kind), run_.pool);
      return 0;
    });
    return read;
  }

  // `_real_components`: X.680 51.8's inner type constraint on REAL's associated type (21.5), kept as the text of
  // `written`: its components in order, each at most once, none of them OPTIONAL, and each constraint one of an INTEGER.
  const Con *real_components(const Con *written, std::string_view label) {
    const Node *all = reparse_notation(written->name, label, "component list", &Parser::parse_component_constraints);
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
      out->names[at] = true;
      if (one->ss.empty()) continue;
      const Ty *kind = at == 1 ? run_.real_base : run_.integer;
      out->of[at] = inner_constraint(one->ss[0], kind, cat(m_, {label, ".", one->a}), written->scope);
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
      case CK::Real:  // read already, as what they are on is known
      case CK::OfType:
      case CK::Containing:
      case CK::WithComponent:
      case CK::WithComponents: return c;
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
      const bool alphabet = context == "alphabet";
      V<const Con *> parts = contained_subtype(ref, context, built, label);
      // what a FROM names is a string of the type, whatever a constraint before leaves of that
      const Con *governing = alphabet ? nullptr : parent;
      if (context == "size") {
        Con *lengths = run_.pool.make<Con>(CK::Range, m_);
        Val *none = mkval(VK::Int);
        none->s = std::string_view("0");
        lengths->lo = none;
        governing = lengths;
      }
      if (unsatisfiable(serial({governing}, parts, {}, run_.pool), run_.pool, characters_of(built)))
        refuse(cat(m_, {label, ": contained subtype ", ref->name, " shares no value with the type that governs it (X.680 "
                                                                  "C.6.2)"}));
      if (context == "size" && reaches_below_zero(parts, run_.pool)) parts.insert(parts.begin(), governing);
      if (parts.empty()) return run_.pool.make<Con>(CK::Range, m_);  // every one
      // the characters of its values, as FROM itself reads them
      if (parts.size() == 1) return alphabet && parts[0]->k == CK::From ? parts[0]->inner : parts[0];
      Con *both = run_.pool.make<Con>(CK::Inter, m_);
      both->parts = std::move(parts);
      return both;
    };
    return resolve_refs(c, value_of, subtype_of, unread, "value");
  }

  const Val *constraint_value(const Val *ref, std::string_view context, const Ty *built, std::string_view label) {
    const Ty *governor = context == "size" ? run_.integer : built;
    std::string_view name = ref->s;
    const Binding *dummy = ref->scope ? dummies(ref->scope)->get(name) : nullptr;
    const Val *value;
    if (dummy) {
      LNode *named = lnode(A::RefValue, run_.pool);
      named->s = name;
      named->c1 = const_cast<LNode *>(as_named(dummy));
      value = this->value(named, governor, label);
    } else if (name.find_first_of("&{") != std::string_view::npos) {
      // from an object (X.681 15), or with actual parameters
      value = this->value(reparse_value(name, label, ref->scope), governor, label);
    } else {
      value = named_value(name, governor, label, "the constraint names");
    }
    if (context == "size" && big_neg(value->s))
      refuse(cat(m_, {label, ": SIZE bound ", repr_of(name, m_), " is ", value->s,
                      ", not a non-negative integer (X.680 51.5)"}));
    return value;
  }

  // `_contained_subtype` (X.680 51.3): every value of the type named or written there that the type constrained has
  // too -- its constraint without its extension (52.4), or MIN..MAX, and between two string types the characters they
  // share. On an open type it is 51.6's TypeConstraint, which says what the octets hold and changes none. A type with
  // components, a list and an enumeration has the values of its own definition (C.4), and what it contains is a subtype of
  // that one. A value set taken from objects, `INTEGER (Set.&id)`, is that field's type under a table constraint (X.681
  // 15.8), which no encoding rule sees and a checker of values does.
  V<const Con *> contained_subtype(const Con *ref, std::string_view context, const Ty *built, std::string_view label) {
    std::string_view name = ref->name;
    V<const Con *> parts(m_);
    const LNode *of = contained_type(ref, label);
    const Ty *target = type(of, cat(m_, {label, ".contained"}));
    if (built->k == TK::OpenType) {
      Con *made = run_.pool.make<Con>(CK::OfType, m_);
      made->type = target;
      called_as(made, of);
      made->reference = reference_itself(of);
      parts.push_back(made);
      return parts;
    }
    if (!pdv_name(built).empty())
      refuse(cat(m_, {label, ": contained subtype ", name, " constrains ", built->name, ", which takes none (X.680 51.1)"}));
    const S itself = cat(m_, {label, ": ", name, " is used as a contained subtype of itself (X.680 51.3)"});
    target = as_far(target, m_);
    if (target->k == TK::Forward) wait(target, itself);
    const Ty *parent = context == "size" ? run_.integer : built;
    const S no_subtype = cat(m_, {label, ": contained subtype ", name, " is of type ", target->name, ", not a subtype of ",
                                  parent->name});
    if (one_kind(parent, target, run_)) {
      hold_alike(target, parent, no_subtype, "51.3, C.3");
    } else {
      const Con *shared = nullptr;
      if (characters_of(parent) >= 0 && characters_of(target) >= 0)
        shared = contained_characters(parent->universal, target->universal, run_.pool);
      if (!shared) refuse(two_definitions(no_subtype, item_apart(target, parent, run_.pool).value_or(""), "51.3", m_));
      if (!closed_every(shared)) {
        Con *from = run_.pool.make<Con>(CK::From, m_);
        from->inner = shared;
        parts.push_back(from);
      }
    }
    if (target->constraint) {
      weigh(target->constraint);
      if (!shared_->completing.empty())
        elements(target->constraint, [&](const Con *held) {
          if (std::find(shared_->completing.begin(), shared_->completing.end(), held) != shared_->completing.end())
            refuse(S(itself, m_));
        });
      parts.push_back(without_extension(target->constraint, run_.pool));
    }
    if (target->has_table_values) {
      if (context != "value")
        refuse(cat(m_, {label, ": ", name, " takes its values from objects, and this compiler does not read a ",
                        context == "size" ? "SIZE" : "FROM", " that does"}));
      Con *from = run_.pool.make<Con>(CK::Unmod, m_);
      from->name = name;
      from->taken = true;
      from->open_ended = target->table_extensible;
      from->column.share(target->table_values);
      parts.push_back(from);
    }
    return parts;
  }
  // `_contained_type`: the type a contained subtype names or writes, as a node: what its `scope` has for all of it, a
  // dummy's or one built where it was written, or its text read here.
  const LNode *contained_type(const Con *ref, std::string_view label) {
    const Binding *held = ref->scope ? dummies(ref->scope)->get(ref->name) : nullptr;
    return held ? as_type(held, ref->name) : reparse_type(ref->name, label, ref->scope);
  }

  // `_told`: which type the notation `x` of this module is, by that notation; and with it what the type of `made` is
  // called there.
  S told(const LNode *x) {
    return x->k == A::PreLowered ? S(x->s2, m_) : cat(m_, {called_, ":", brief(key_of(x, m_), m_)});
  }
  void called_as(Con *made, const LNode *x) {
    made->name = told(x);
    made->said = reference_name(x);
    if (made->said.empty()) put_render_name(made->said, beneath(x));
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
    if (via && via->has(this, name)) {  // a circle, of what this module says too
      V<std::string_view> names(m_);
      names.push_back(name);
      for (const Via *v = via; v; v = v->before)
        if (v->name != names.back()) names.push_back(v->name);
      S msg = cat(m_, {"class ", name, " is defined in terms of itself: "});
      for (std::size_t k = names.size(); k-- > 0;) {
        msg += names[k];
        if (k) msg += " -> ";
      }
      asking(this, [&] { refuse(std::move(msg)); });
    }
    Via here{this, name, via};
    const LNode *const *own = index->classes.find(name);
    Found made = own ? Found{*own, this} : elsewhere(name, A::ClassAssignment);
    if (!made.first) {
      const LNode *const *known_one = run_.predefined.find(name);
      return known_one ? defined_class(*known_one, name, (*known_one)->s) : nullptr;
    }
    const XClass *cls = nullptr;
    if (made.second != this || made.first->s != name)
      cls = made.second->class_named(made.first->s, &here);
    else
      cls = asking(this, [&] {
        const bool alias = made.first->h2 || made.first->c1;
        return alias ? class_called(made.first, name, cat(m_, {"class ", name}), &here)
                     : defined_class(made.first, cat(m_, {called_, ".", name}), name);
      });
    if (cls) read_classes_.set(name, cls);
    return cls;
  }
  // `_class_called`: the class that `made` names another for, called `name`: a class's name, or with actual parameters a
  // parameterized one's (X.681 9.2, X.683 9.2).
  const XClass *class_called(const LNode *made, std::string_view name, std::string_view label, const Via *via) {
    const XClass *target = made->c1 ? class_instance(made->c1, label, via) : class_named(made->s2, via);
    return target ? run_.pool.make<XClass>(target->def, name, m_) : nullptr;
  }
  // `_class_instance`: the class a parameterized reference denotes (X.683 9.7), the same one for the same actuals: its
  // fields are those of the template, read where that is.
  const XClass *class_instance(const LNode *ref, std::string_view label, const Via *via) {
    Deep deep(run_.depth);
    Instance of = instance(ref, A::ClassAssignment, "a class", label);
    Lowerer *owner = of.owner;
    std::string_view called = of.assignment->s;
    const S &name = run_.pool.make<KeyText>(owner->synthetic(called, instance_key(of.assignment, *of.bindings)), m_)->text;
    if (const XClass *const *read = owner->read_classes_.find(name); read && *read) return *read;
    if (via && via->count() > kMaxInstanceDepth)
      refuse(cat(m_, {label, ": ", called, " is ", big_of(kMaxInstanceDepth, m_),
                      " instances deep; an instance that changes its own actuals has no end (X.683 9.7)"}));
    const LNode *made = owner->substitute(of.assignment->c1, of.bindings);
    if (!made->h2 && !made->c1)
      return owner->defined_class(
          made, cat(m_, {owner->called_, ".", called, "#", std::string_view(name).substr(name.rfind('-') + 1)}), name);
    Via here{owner, name, via};
    const XClass *cls = owner->class_called(made, called, label, &here);
    if (!cls)
      owner->unknown(made->s2, label, cat(m_, {label, ": ", repr_of(made->s2, m_), " is no class (X.681 9.2)"}));
    owner->read_classes_.set(name, cls);
    return cls;
  }
  const XClass *class_of(std::string_view name, std::string_view label) {
    const XClass *cls = class_named(name);
    if (!cls)
      unknown(name, label, cat(m_, {label, ": information object class ", repr_of(name, m_),
                                    " is referenced but never defined in this module"}));
    return cls;
  }
  // `_defined_class`: the class an ObjectClassDefn defines (X.681 9.3), `known_as` that here: its name or, an instance of a
  // parameterized one, another.
  const XClass *defined_class(const LNode *made, std::string_view identity, std::string_view known_as) {
    ClassDef *def = run_.pool.make<ClassDef>(run_.pool);
    for (const LNode *f : made->l1) {
      def->fields.set(f->s, f);
      def->info.fields.push_back(FieldInfo{S(f->s, m_), S(f->s2, m_)});
    }
    if (def->fields.size() < made->l1.size()) {  // the first of the names that come again
      std::pmr::unordered_map<std::string_view, std::size_t> times(m_);
      for (const LNode *f : made->l1) ++times[f->s];
      for (const LNode *f : made->l1)
        if (times[f->s] > 1) refuse(cat(m_, {"class ", made->s, " has two fields ", f->s, " (X.681 9.13)"}));
    }
    for (const LNode *f : made->l1)
      if (f->f3) def->unique.push_back(f);
    for (const S &word : made->ss) def->info.syntax.push_back(S(word, m_));
    def->info.index();
    def->home = this;
    def->identity = identity;
    def->whose = shared_->whose;
    const XClass *cls = run_.pool.make<XClass>(def, made->s, m_);
    read_classes_.set(known_as, cls);  // a field may be of objects of the class itself (9.11)
    try {
      for (const LNode *f : made->l1) try {
          if (f->h3) governor_class(cls, f);
          else if (f->h4) hold_type_field(cls, f);
        } catch (const NotAtHand &) {  // which the objects with that field mind
        }
      hold_finite(cls);
      S problem = def->info.syntax.empty() ? S(m_) : syntax_violation(def->info, m_);
      if (!problem.empty()) refuse(cat(m_, {"class ", made->s, ": ", problem}));
    } catch (...) {  // refused, or it has to wait
      read_classes_.set(known_as, nullptr);
      throw;
    }
    return cls;
  }
  // `_hold_class`: the class this module defines as `name`, there or as an instance of a parameterized one, with what only
  // its objects would read: the types of its fields, and their defaults (X.681 9.5 to 9.12).
  void hold_class(std::string_view name) {
    const XClass *cls = class_named(name);
    const LNode *made = *index->classes.find(name);
    if (has_lower(name))
      refuse(cat(m_, {"class ", name, ": a class's name has no lower-case letter (X.681 7.1)"}));
    if (!cls)
      unknown(made->s2, cat(m_, {"class ", name}),
              cat(m_, {"class ", name, ": ", repr_of(made->s2, m_), " is no information object class (X.681 9.2)"}));
    if (!made->c1 && made->h2) return;  // another name for a class, which is held where that is
    Lowerer *home = cls->def->home;
    for (std::size_t k = 0; k < cls->def->fields.size(); ++k) {
      const LNode *f = cls->def->fields.val(k);
      S where = cat(m_, {name, ".", f->s});
      if (f->c1 && has_field_type(fixed_type(cls, f)))
        refuse(cat(m_, {"class ", name, ": the type of ", f->s,
                        " holds the open type of a class's field (X.681 14.2 a)"}));
      if (!f->f4) continue;
      if (f->s2 == "type") {
        home->type(f->c2, where);
      } else if (!f->h4) {
        home->setting(cls, f, f->c2, where);
      } else {  // the DEFAULT is of the one the type field has, in this class or a linked one (9.8 b)
        Reached named = reached_field(cls, f->s4, where);
        ClassDef *holder = named.cls->def;
        const Ty *kind = holder->home->type(named.field->c2, cat(m_, {holder->defined(), ".", named.field->s}));
        home->read_as(f, f->c2, kind, where);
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
      home->unknown(f->s3, cat(m_, {"class ", cls->def->defined()}),
                    cat(m_, {"class ", cls->def->defined(), ": its field ", f->s, " is governed by ", repr_of(f->s3, m_),
                             ", which is no information object class (X.681 ", f->s2 == "object" ? "9.11" : "9.12", ")"}));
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
  // fields on the way is OPTIONAL or has a DEFAULT; there would be no first object of it. Those that are known to have one,
  // and so need none that has not, are `finite`: each class is gone through once.
  void hold_finite(const XClass *cls) {
    struct Way {
      Way(const XClass *c, S through) : needing(c), name(std::move(through)) {}
      const XClass *needing;
      S name;  // of the field that led to it
      std::size_t next = 0;
    };
    V<Way> way(m_);
    OMap<std::size_t> at(run_.pool);
    way.emplace_back(cls, S(m_));
    at.set(cls->def->identity, 0);
    while (!way.empty()) {
      const XClass *needing = way.back().needing, *needed = nullptr;
      while (!needed && way.back().next < needing->def->fields.size()) {
        const LNode *f = needing->def->fields.val(way.back().next++);
        if (!f->h3 || f->f2 || f->f4) continue;
        try {
          needed = governor_class(needing, f);
        } catch (const NotAtHand &) {
          continue;
        }
        if (shared_->finite.has(needed->def->identity)) {
          needed = nullptr;
          continue;
        }
        S name = cat(m_, {needing->def->defined(), ".", f->s});
        if (const std::size_t *back = at.find(needed->def->identity)) {
          const bool alone = *back + 1 == way.size();
          S fields(m_);
          for (std::size_t k = *back + 1; k < way.size(); ++k) fields += cat(m_, {way[k].name, ", "});
          refuse(cat(m_, {"class ", way[*back].needing->name, " has no finite object: ", fields, name,
                          alone ? " leads" : " lead", " back to it, and ", alone ? "is not" : "none of them is",
                          " OPTIONAL or given a DEFAULT (X.681 9.15)"}));
        }
        at.set(needed->def->identity, way.size());
        way.emplace_back(needed, std::move(name));
      }
      if (needed) continue;
      shared_->finite.add(needing->def->identity);
      way.pop_back();
    }
  }
  // `_fixed_type`: the type a value or value set field is given in the class (X.681 9.6, 9.9), built once, by the names of
  // the module that defines the class, and called `CLASS.&field`.
  const Ty *fixed_type(const XClass *cls, const LNode *f) {
    ClassDef *def = cls->def;
    Lowerer *home = def->home;
    const S where = cat(m_, {def->defined(), ".", f->s});
    if (!def->types.has(where)) {
      Unit *unit = unit_of(def->units, where, where, [&](Unit *of) {
        of->whose = def->whose;
        return action([this, cls, f] { fixed_type(cls, f); });
      });
      if (!held_up(unit, {}, m_).unit)
        home->entering(unit, [&] { def->types.set(where, const_cast<Ty *>(home->type(f->c1, where))); });
      if (!def->types.has(where)) return home->forward(where, &def->types, unit, f->c1);
    }
    const Ty *built = followed(*def->types.find(where));
    if (built->k != TK::Forward)  // a name for a type that was being built is a reference to it
      def->types.set(where, const_cast<Ty *>(built));
    return built;
  }
  // `_has_field_type`: whether `kind` is, or holds, the open type of a class's field. What is known to hold none is
  // `without_fields`.
  bool has_field_type(const Ty *kind) {
    std::pmr::unordered_set<const void *> seen(m_);
    V<Holder> pending(m_);
    pending.push_back(Holder{kind});
    while (!pending.empty()) {
      Holder at = pending.back();
      pending.pop_back();
      if (shared_->without_fields.count(at.id()) || !seen.insert(at.id()).second) continue;
      if (at.ty && at.ty->k == TK::OpenType) {
        if (at.ty->has_field) return true;
      } else if (at.ty && at.ty->k == TK::Forward) {  // one that is not ready is refused, or names no type
        if (ready(at.ty)) pending.push_back(Holder{resolved(at.ty, m_)});
      } else {
        leads_to(at, pending);
      }
    }
    shared_->without_fields.insert(seen.begin(), seen.end());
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
    for (std::size_t k = 0; k < index->classes.size(); ++k) at_hand(true, [&] { hold_class(index->classes.key(k)); });
    V<XObject *> pending(m_);
    for (std::size_t k = 0; k < index->objects.size(); ++k)
      at_hand(true, [&] { pending.push_back(object_named(index->objects.key(k), index->objects.key(k))); });
    for (std::size_t k = 0; k < index->object_sets.size(); ++k)
      at_hand(true, [&] {
        const XSet *held = object_set(index->object_sets.key(k), index->object_sets.key(k));
        pending.insert(pending.end(), held->objects.begin(), held->objects.end());
      });
    std::pmr::unordered_set<const XObject *> seen(m_);
    for (std::size_t at = 0; at < pending.size(); ++at) {  // which grows by the objects each of them is linked to
      XObject *obj = pending[at];
      if (!seen.insert(obj).second) continue;
      at_hand(true, [&] { complete(obj); });
      for (std::size_t k = 0; k < obj->cells.size(); ++k)
        for (XObject *other : objects_in(obj->cells.val(k), m_)) pending.push_back(other);
    }
  }
  // `_has_objects`: whether `name` denotes an object, or an object set, here.
  bool has_objects(std::string_view name, bool set) {
    return (set ? read_sets_.has(name) || index->object_sets.has(name) : read_objects_.has(name) || index->objects.has(name)) ||
           elsewhere(name, set ? A::ObjectSetAssignment : A::ObjectAssignment).first;
  }
  // `_once`: the value, object or object set that `build` makes, read once and kept in `units` by its `key`, or an
  // `instance` of a parameterized one: it (`what`) shall not need itself (`clause`), nor instances without end.
  template <class Build>
  Unit *once(OMap<Unit *> &units, std::string_view key, std::string_view what, std::string_view clause, bool instance,
             Build &&build) {
    Unit **found = units.find(key);
    Unit *unit = found ? *found : nullptr;
    if (!unit) {
      const int depth = instance ? instances_made() + 1 : 0;
      if (depth > kMaxInstanceDepth)
        refuse(cat(m_, {what, " is ", big_of(kMaxInstanceDepth, m_),
                        " instances deep; an instance that changes its own actuals has no end (X.683 9.7)"}));
      unit = run_.pool.make<Unit>(key, m_);
      unit->inside = nowhere(depth);
      if (!instance) unit->whose = this;
      units.set(key, unit);
    }
    if (!unit->done) {
      const S itself = cat(m_, {what, " is defined in terms of itself (", clause, ")"});
      if (Waits waits = held_up(unit, itself, m_); waits.unit) throw Wait{waits.unit, S(waits.problem, m_)};
      doing(unit, [&] { build(*unit); });
    }
    return unit;
  }
  // `_object`: the information object `name` denotes: one written under that name, or the one that name's assignment
  // refers to (X.681 11.3).
  XObject *object_named(std::string_view name, std::string_view label) {
    if (XObject **read = read_objects_.find(name)) return *read;
    Deep deep(run_.depth);
    const LNode *const *own = index->objects.find(name);
    Found made = own ? Found{*own, this} : elsewhere(name, A::ObjectAssignment);
    if (!made.first)
      unknown(name, label, cat(m_, {label, ": ", repr_of(name, m_), " is not an information object (X.681 15)"}));
    const LNode *a = made.first;
    XObject *obj;
    if (made.second != this || a->s != name) {
      obj = made.second->object_named(a->s, label);
    } else {
      Unit *unit = once(object_units_, name, cat(m_, {"object ", name}), "X.681 11.2", false, [&](Unit &made_by) {
        made_by.held = object_of(a->c1, class_of(a->s2, name), name, name);
      });
      obj = static_cast<XObject *>(unit->held);
    }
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
    V<LNode *> settings(m_);
    reparse_object(x->s, label, x->scope, def->info, settings);
    std::pmr::unordered_map<std::string_view, const LNode *> written(m_);
    for (const LNode *setting : settings) written.emplace(setting->s, setting);
    XObject *obj = run_.pool.make<XObject>(cls, name, run_.pool);
    obj->whose = shared_->whose;
    spend(static_cast<long long>(def->fields.size()));
    for (std::size_t k = 0; k < def->fields.size(); ++k) {
      const LNode *f = def->fields.val(k);
      const auto given = written.find(f->s);
      if (given != written.end()) obj->settings.set(f->s, XObject::Setting{given->second->c1, this});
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
          XCell cell = asking(obj->told_of(f), [&] {
            return as_set.owner->setting(cls, f, as_set.node, cat(m_, {name, ".", f->s}));
          });
          obj->cells.set(f->s, cell);
          if (!f->h3) obj->row.add(f->s, cell.cell);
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
      else if (cell && cell->cell.con && !told_by_its_text(cell->cell.con)) content += key_of(cell->cell.con, m_);
      else content += cat(m_, {held.owner->called_, " ", key_of(held.node, m_)});
    }
    obj->key = sha16(content, m_);
    // `_complete_at_hand`: held to X.681 in all that it says, whichever of its fields are used, but for what is out of reach.
    later(action([this, obj] { at_hand(true, [&] { complete(obj); }); }));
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
    if (kind->k == TK::Forward)
      kind = there(kind, cat(m_, {where, ": ", kind->name,
                                  ", the type of the field, needs what the field has for its own definition (X.681 11.2, "
                                  "12.2)"}));
    Cell out;
    if (f->s2 == "value") {
      out.val = value(x, kind, where);
    } else {
      const LNode *written = set_written(x, where);
      V<const Con *> applied(m_);
      if (written && written->k == A::Constraint) applied.push_back(written->con);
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
    const S content = cat(m_, {name, " ", obj->key});
    Shared::Field **known = shared_->fields.find(content), *field = known ? *known : nullptr;
    if (!field) {
      field = run_.pool.make<Shared::Field>(cat(m_, {obj->name, ".", name}), run_.pool);
      field->unit.whose = obj->told_of(f);
      field->unit.read = action([this, obj, f] { cell_of(obj, f->s); });
      shared_->fields.set(content, field);
    }
    Unit *unit = &field->unit;
    const S &where = unit->name;
    const bool type = f->s2 == "type";
    const bool there = asking(obj->whose, [&] {
      try {
        if (!type && !field->read) {  // a value or a value set whose type another field has
          field->cell = owner->counted([&] { return owner->read_as(f, x, type_field(obj, f, where), where); });
          field->read = true;
        } else if (type && !field->typed.has(where) && !held_up(unit, {}, m_).unit) {
          owner->entering(unit, [&] { field->typed.set(where, const_cast<Ty *>(owner->type(x, where))); });
        }
        return true;
      } catch (const EmptyColumn &problem) {
        left_out(obj, f, problem);
        shared_->fields.set(content, nullptr);  // it has another setting now, or none
        return false;
      }
    });
    if (!there) return cell_of(obj, name);
    XCell cell;
    cell.cell = field->cell;
    if (type) {
      Ty **typed = field->typed.find(where);
      if (!typed) {
        cell.cell.ty = owner->forward(where, &field->typed, unit, x);
        return cell;
      }
      cell.cell.ty = followed(*typed);
      if (cell.cell.ty->k == TK::Forward) return cell;  // a type still being built, read again when it is not
      // a name for a type that was being built is a reference to it for good
      field->typed.set(where, const_cast<Ty *>(cell.cell.ty));
      std::string_view said = reference_name(x);
      obj->called.set(name, S(said.empty() ? std::string_view(where) : said, m_));
      cell.cell.reference = reference_itself(x);
    }
    obj->cells.set(name, cell);
    obj->row.add(name, cell.cell);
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
    const LNode *const *own = index->object_sets.find(name);
    Found made = own ? Found{*own, this} : elsewhere(name, A::ObjectSetAssignment);
    if (!made.first)
      unknown(name, label, cat(m_, {label, ": ", repr_of(name, m_), " is not an information object set (X.681 12)"}));
    const LNode *a = made.first;
    XSet *held;
    if (made.second != this || a->s != name) {
      held = made.second->object_set(a->s, label);
    } else {
      Unit *unit = once(object_units_, name, cat(m_, {"object set ", name}), "X.681 12.2", false, [&](Unit &made_by) {
        made_by.held = objects_of(a->c1, class_of(a->s2, name), name, name);
      });
      held = static_cast<XSet *>(unit->held);
    }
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
    if (const std::size_t unique = cls->def->unique.size(); unique > 1)
      spend(static_cast<long long>(out->objects.size() * (unique - 1)));
    hold_identifiers(out, label);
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
      spend(count_in(held));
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
  // `_hold_identifiers` (X.681 9.7): a value of a UNIQUE field is one object's among the objects of a set. A value that may
  // have several forms, as a time has its texts, is told by its DER.
  void hold_identifiers(const XSet *held, std::string_view label) {
    for (const LNode *f : held->cls->def->unique) {
      V<XObject *> told(m_);
      for (XObject *obj : held->objects)
        if (obj->cells.find(f->s)) told.push_back(obj);
      if (told.size() < 2) continue;
      const Ty *kind = fixed_type(held->cls, f);
      const bool one_form = told_apart(kind);
      OMap<XObject *> first(run_.pool);
      for (XObject *obj : told) {
        const Val *value = obj->cells.find(f->s)->cell.val;
        const S key = one_form ? key_of(value, m_) : der_key(kind, value);
        XObject **other = first.find(key);
        if (!other) first.set(key, obj);
        else if (*other != obj)
          refuse(cat(m_, {label, ": ", (*other)->name, " and ", obj->name, " have one value in ", f->s,
                          ", which is UNIQUE (X.681 9.7)"}));
      }
    }
  }
  // `_der_key`: what two values of `kind` have alike in any two forms of one value: their DER, and where there is none, as of
  // a local time (X.690 11.7.1), what they are in the model. An octet before it says which.
  S der_key(const Ty *kind, const Val *value) {
    try {
      return cat(m_, {"d", der_encode_value(kind, value, run_)->s});
    } catch (const Crash &x) {
      if (!is_asn1_error(x)) throw;
      return cat(m_, {"k", key_of(value, m_)});
    }
  }

  // --- information from objects (X.681 15) -------------------------------------------------------------------------

  // `_linked`: the objects that `links`, names of object and object set fields, lead to from `held` one after another, and
  // whether there may be others: an extensible set's (X.681 15.3).
  bool linked(const Denoted &held, const V<std::string_view> &links, V<XObject *> &out) {
    bool extensible = held.extensible();
    spend(count_in(held));
    out = objects_in(held, m_);
    for (std::string_view link : links) {
      V<const XCell *> cells(m_);
      long long count = 0;
      for (const XObject *obj : out) {
        const XCell *cell = obj->cells.find(link);
        if (!cell) continue;
        extensible = extensible || (cell->set && cell->set->extensible);
        count += count_in(*cell);
        cells.push_back(cell);
      }
      spend(count);  // before there are so many
      out.clear();
      for (const XCell *cell : cells)
        for (XObject *other : objects_in(*cell, m_)) out.push_back(other);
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
    return with_column(fixed_type(column.cls, column.field), cells, column.extensible, label);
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
    long long count = 0;
    for (const XObject *from : column.objects)
      if (const XCell *cell = from->cells.find(column.field->s)) count += count_in(*cell);
    spend(count);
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
    hold_mapping(column.text, f->h4 ? linked_cell(column.objects[0], f->s4).cell.ty : fixed_type(column.cls, f), built,
                 label);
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
  const Ty *open_type(const LNode *x, std::string_view label, const Level *around = nullptr) {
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
    Relation *related = held ? relation(x->c1, cls, held, around, label) : nullptr;
    V<std::string_view> columns(m_);  // those of the table that the type needs
    if (related) columns.assign(related->fields.begin(), related->fields.end());
    if (f->c1) {
      const Ty *built = fixed_type(reached.cls, f);
      if (!held) return built;
      V<std::string_view> links = links_of(x->s3, m_);
      links.pop_back();
      V<XObject *> there(m_);
      bool extensible = linked(Denoted{nullptr, held}, links, there);
      V<Cell> cells = cells_there(there, f->s);
      if (related) {
        columns.push_back(x->s3);
        related->table = spread(held, columns);
        related->field = x->s3;
      }
      return with_column(built, std::move(cells), extensible, label, related);
    }
    Ty *built = run_.pool.make<Ty>(TK::OpenType, m_);
    built->name = cat(m_, {cls->name, x->s3});  // alike whether or not the reference names the class's module
    built->has_field = true;  // after `&link.` for each link on the way
    built->field = cat(m_, {std::string_view(x->s3).substr(0, x->s3.size() - f->s.size()), f->h4 ? f->s4 : f->s});
    built->has_value_field = f->h4;
    if (f->h4) built->value_field = x->s3;
    if (held) {
      columns.push_back(built->field);
      if (f->h4) columns.push_back(built->value_field);
      built->table = spread(held, columns);
      built->relation = related;
    }
    return built;
  }
  // `_relation`: what the at-notations of a component relation constraint name (X.682 10.7), for the type that has it: the
  // way down to each referenced component, how many SEQUENCE and SET types up it begins, and the field each is of, whose
  // column its value is looked for in. nullptr where the constraint has none.
  Relation *relation(const LNode *table, const XClass *cls, const XSet *held, const Level *around,
                     std::string_view label) {
    if (table->ss.empty()) return nullptr;
    Relation *out = run_.pool.make<Relation>(m_);
    bool up = false;
    for (const S &at : table->ss) {
      out->governing.emplace_back();
      out->levels.push_back(referenced(at, cls, held, around, label, out->governing.back(), out->fields));
      up = up || out->levels.back();
    }
    if (!up) out->levels.clear();
    return out;
  }
  // `_referenced`: the referenced component `at` names from a component of `cls` constrained by `held`, `around` which is
  // what encloses it: how many SEQUENCE and SET types up the innermost one with both of them is; into `path` the names that
  // lead down from there, and into `fields` the field of the class it is of.
  int referenced(std::string_view at, const XClass *cls, const XSet *held, const Level *around, std::string_view label,
                 V<S> &path, V<S> &fields) {
    const std::size_t first = std::min(at.find_first_not_of("@."), at.size()), dots = first - 1;
    const V<std::string_view> names = links_of(at.substr(first), m_);
    V<const Level *> way(m_);  // from the innermost out
    for (const Level *level = around; level; level = level->outer) way.push_back(level);
    V<std::size_t> structures(m_);
    std::size_t here = way.size();
    for (std::size_t k = 0; k < way.size(); ++k) {
      if (way[k]->node->k == A::SequenceType || way[k]->node->k == A::SetType) structures.push_back(k);
      if (!is_a_list(way[k]->node)) here = k;  // 10.10 a): the outermost one that has components
    }
    if (structures.empty())
      refuse(cat(m_, {label, ": an at-notation is for a component within a SEQUENCE or SET (X.682 10.10)"}));
    if (dots) here = structures[0] + dots - 1;  // 10.10 b)
    if (here >= way.size() || is_a_list(way[here]->node))
      refuse(cat(m_, {label, ": ", at, " goes up to no SEQUENCE, SET or CHOICE (X.682 10.10)"}));
    const S said = cat(m_, {label, ": ", at});
    // As long as the names lead down the way to the referencing component, the two are in one structure.
    std::size_t next = 0;  // the first of the names that lead down from there
    const LNode *item = nullptr;
    for (;; --here, ++next) {
      item = item_named(way[here]->items, names[next], way[here]->node, way[here]->label, said);
      if (next + 1 == names.size() || !here || way[here]->name != names[next] ||
          beneath(item->c1) != way[here - 1]->node)
        break;
    }
    const Level &level = *way[here];
    if (level.node->k == A::ChoiceType && level.name != names[next])
      refuse(cat(m_, {said, ": ", names[next], " and ", level.name,
                      " are alternatives of one CHOICE, and a value has only one of them (X.682 10.14)"}));
    // From there on the names lead down by themselves, through what a reference names too.
    Lowerer *owner = this;
    for (std::size_t k = next + 1; k < names.size(); ++k) {
      Body body = owner->written_body(item->c1, said, 0, "a SEQUENCE, SET or CHOICE", nullptr, names[k - 1]);
      if (body.node->k != A::SequenceType && body.node->k != A::SetType && body.node->k != A::ChoiceType)
        refuse(cat(m_, {said, ": ", names[k - 1], " is no SEQUENCE, SET or CHOICE, and has no ", names[k],
                        " (X.682 10.8)"}));
      owner = body.owner;
      item = item_named(owner->items_of(body.node, said), names[k], body.node, names[k - 1], said);
    }
    fields.push_back(owner->hold_referenced(item, names.back(), cls, held, said));
    if (next + 1 == names.size() && level.name == names[next])
      refuse(cat(m_, {said, ": ", names[next],
                      " is the component this constraint is on, and a relation is with others (X.682 3.4.1)"}));
    for (std::size_t k = next; k < names.size(); ++k) path.push_back(S(names[k], m_));
    return static_cast<int>(std::find(structures.begin(), structures.end(), here) - structures.begin());
  }
  // `_item`: the component, or the alternative, `name` of the structure `x`, which is called `of` (X.682 10.9).
  const LNode *item_named(const Items *items, std::string_view name, const LNode *x, std::string_view of,
                          std::string_view said) {
    if (items)
      if (auto found = items->by_name.find(name); found != items->by_name.end()) return found->second;
    refuse(cat(m_, {said, ": ", of, " has no ", x->k == A::ChoiceType ? "alternative " : "component ", name,
                    " (X.682 10.9)"}));
  }
  // `_items_of`: the components of a SEQUENCE or SET this module writes, those it includes among them, or the alternatives
  // of a CHOICE, by their names.
  const Items *items_of(const LNode *x, std::string_view label) {
    if (auto known = read_items_.find(x); known != read_items_.end()) return known->second;
    V<const LNode *> nodes = counted([&] { return expanded(x, label, nullptr); }, true);
    return read_items_.emplace(x, run_.pool.make<Items>(nodes, m_)).first->second;
  }
  // `_hold_referenced`: X.682 10.15 of a referenced component this module writes: its type is that of a field of `cls` that
  // has a value or a value set, constrained by the object set `held`. That field.
  S hold_referenced(const LNode *item, std::string_view name, const XClass *cls, const XSet *held,
                    std::string_view said) {
    Body body = written_body(item->c1, said, 0, "a field's", nullptr, name, true);
    const LNode *x = body.node;
    const XClass *of = x->k == A::OpenTypeNode && x->h2 ? body.owner->class_named(x->s2) : nullptr;
    if (!of)
      refuse(cat(m_, {said, ": ", name, " is of no field of ", cls->name, ", as a referenced component is (X.682 10.15)"}));
    if (of->def->identity != cls->def->identity) {
      const bool named_alike = of->name == cls->name;
      refuse(cat(m_, {said, ": ", name, " is of a field of ", named_alike ? of->def->identity : of->name, ", not of ",
                      named_alike ? cls->def->identity : cls->name, " (X.682 10.15)"}));
    }
    const LNode *f = body.owner->reached_field(of, x->s3, said).field;
    if (f->s2 != "value" && f->s2 != "value-set")
      refuse(cat(m_, {said, ": ", name, " is of ", x->s3, ", which is no value or value set field (X.682 10.15)"}));
    const XSet *by = x->c1 ? body.owner->table_for(x->c1, of, said) : nullptr;
    if (!by || (by != held && by->content(m_) != held->content(m_)))
      refuse(cat(m_, {said, ": ", name, " is not constrained by ", held->name,
                      ", as a referenced component is (X.682 10.15)"}));
    if (!f->c1)
      refuse(cat(m_, {said, ": the type of ", name, ", ", x->s3, ", is what ", f->s4,
                      " holds, and a relation with one is not read by this compiler (X.682 10.19)"}));
    return S(x->s3, m_);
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
      held = read ? *read : counted([&] { return objects_of(x->c1, cls, cls->name, label); });
      if (!read) read_sets_.set(name, held);
    }
    of_class(Denoted{nullptr, held}, cls, label, "X.682 10.4");
    if (held->objects.empty() && !held->extensible)
      refuse(cat(m_, {label, ": a table constraint's object set is empty (X.681 12.3, 15.12)"}));
    return held;
  }
  // `_with_column`: `built`, the type of a field that has a value or a value set, whose values are to be in a column of an
  // associated table (X.682 10.6 b). It rides on `table_values`, never `constraint`: PER does not see it (X.691 10.3.4).
  // `related` is what selects the rows of it, where a relation does.
  const Ty *with_column(const Ty *built, const V<Cell> &cells, bool extensible, std::string_view label,
                        const Relation *related = nullptr) {
    built = followed(built);
    if (built->k == TK::Forward)
      return once_built(
          built, [&](const Ty *of) { return with_column(of, cells, extensible, label, related); },
          [&] {
            return [this, extensible, related, held = V<Cell>(cells.begin(), cells.end(), m_),
                    where = S(label, m_)](const Ty *of) { return with_column(of, held, extensible, where, related); };
          });
    if (built->k == TK::OpenType) return built;  // ANY: no value of it is told from another here
    V<Cell> held(m_);
    // A field whose own type is taken from an object set: a value is in both columns.
    const bool both_of = built->has_table_values && !built->table_extensible;
    if (both_of && !extensible) spend(look_ups(built->table_values) * look_ups(cells));
    if (both_of && !extensible) held = cells_shared(built->table_values, cells, told_apart(built));
    else held.assign((both_of ? built->table_values : cells).begin(), (both_of ? built->table_values : cells).end());
    Ty *copy = copy_ty(built, run_.pool);
    copy->has_table_values = true;
    copy->table_values.set(std::move(held));
    copy->table_extensible = extensible && !both_of;
    if (related) copy->relation = related;
    return copy;
  }
  // `_look_ups`: how many times something is looked up at most to say whether the cells of a column have a value.
  long long look_ups(const V<Cell> &cells) {
    long long count = 0;
    for (const Cell &cell : cells) count += cell.con ? bcir::asn1_lower::look_ups(cell.con, run_.pool) : 1;
    return count;
  }
  // `_cells_shared`: what a cell of one column and a cell of another both hold: each is a value, or a value set as the
  // constraint its values meet. Where one value has several forms, two that differ may be one, which is found out where a
  // value is looked up with its type.
  V<Cell> cells_shared(const V<Cell> &known_ones, const V<Cell> &cells, bool one_form) {
    V<Cell> out(m_);
    auto as_a_set = [&](const Cell &cell) {
      if (cell.con) return cell.con;
      Con *single = run_.pool.make<Con>(CK::Single, m_);
      single->value = cell.val;
      return static_cast<const Con *>(single);
    };
    for (const Cell &one : known_ones)
      for (const Cell &other : cells) {
        const bool told = one_form || (!one.con && !other.con && key_of(one.val, m_) == key_of(other.val, m_));
        if ((one.con && other.con) || !told) {
          Con *both_of = run_.pool.make<Con>(CK::Inter, m_);
          both_of->parts.push_back(as_a_set(one));
          both_of->parts.push_back(as_a_set(other));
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
      held->table = table_of(*held);
      for (const XObject *obj : held->objects) held->table->rows.push_back(&obj->row);
    }
    if (!held->completed) complete_later(held);
    return held->table;
  }
  // `_table_of`: a table of `held`, its rows still to come. The identifier fields are those of its own class (X.681 9.9):
  // several of its objects may be linked to one object, with one value of an identifier field there.
  Table *table_of(const XSet &held) {
    Table *table = run_.pool.make<Table>(m_);
    table->object_class = held.cls->name;
    table->extensible = held.extensible;
    for (const LNode *f : held.cls->def->unique) table->identifiers.push_back(S(f->s, m_));
    return table;
  }
  // `_spread`: the associated table of `held` with those of `columns` that belong to linked objects, named `&link.&field`
  // (X.681 13.2 b). A table with every such column has no end where a class is linked to itself (13.2 NOTE), and what a
  // link nothing names holds is no reason for a row.
  const Table *spread(XSet *held, const V<std::string_view> &columns) {
    const Table *table = use(held);
    Shared::Columns *columns_of = run_.pool.make<Shared::Columns>(m_);
    V<S> &chains = columns_of->chains;
    for (std::string_view column : columns)
      if (column.find('.') != std::string_view::npos) chains.push_back(S(column, m_));
    if (chains.empty()) return table;
    std::sort(chains.begin(), chains.end());
    chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
    S key(m_);
    for (const S &chain : chains) key.append(chain).append(" ");
    key += held->content(m_);
    if (Table **there = shared_->wide.find(key)) return *there;
    Table *wide = table_of(*held);
    shared_->wide.set(key, wide);
    later(action([this, wide, held, columns_of] { fill(wide, held, columns_of->chains); }));
    return wide;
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
    long long asked = 0;
    V<std::string_view> wanted(m_);
    for (const S &chain : chains) wanted.push_back(chain);
    V<Shared::Link *> links(m_);
    by_link(wanted, links);
    FilledRows filled(m_);
    for (XObject *obj : held->objects) {
      complete(obj);
      V<std::string_view> own(m_);
      for (const S &name : obj->row.fields) own.push_back(name);
      for (V<Filled> &row : rows_of(obj, own, links, *held, extensible, asked)) filled.push_back(std::move(row));
      hold_rows(filled.size(), *held);
    }
    for (const V<Filled> &row : filled) asked += static_cast<long long>(row.size());
    spend(asked);
    for (const V<Filled> &row : filled) {
      Row *made = run_.pool.make<Row>(m_);
      OMap<S> *called = run_.pool.make<OMap<S>>(run_.pool);
      for (const Filled &one : row) {
        made->add(one.column, one.cell);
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
  // `_by_link`: the columns `chains` of linked objects by the link that each begins with.
  void by_link(const V<std::string_view> &chains, V<Shared::Link *> &links) {
    std::pmr::unordered_map<std::string_view, Shared::Link *> known(m_);
    for (std::string_view chain : chains) {
      const std::size_t dot = chain.find('.');
      const std::string_view name = chain.substr(0, dot), rest = chain.substr(dot + 1);
      Shared::Link *&link = known[name];
      if (!link) links.push_back(link = run_.pool.make<Shared::Link>(name, m_));
      (rest.find('.') == std::string_view::npos ? link->own : link->further).push_back(rest);
    }
  }
  // The rows `obj` gives, of its own columns `names` and of those that its `links` are to give; `asked` counts what is
  // looked at for them.
  FilledRows rows_of(XObject *obj, const V<std::string_view> &names, const V<Shared::Link *> &links, const XSet &held,
                     bool &extensible, long long &asked) {
    asked += static_cast<long long>(1 + names.size() + links.size());
    complete(obj);
    FilledRows found(m_);
    found.emplace_back();
    for (std::string_view name : names)
      if (const XCell *cell = obj->cells.find(name))  // a column is of no field that holds objects (14.5)
        found[0].push_back(Filled{name, cell->cell, obj->called.find(name)});
    for (Shared::Link *link : links) {
      const XCell *cell = obj->cells.find(link->name);
      if (!cell) continue;
      extensible = extensible || (cell->set && cell->set->extensible);
      FilledRows more(m_);
      for (XObject *other : objects_in(*cell, m_)) {
        if (link->links.empty()) by_link(link->further, link->links);
        for (V<Filled> &row : rows_of(other, link->own, link->links, held, extensible, asked))
          more.push_back(std::move(row));
        hold_rows(more.size() * found.size(), held);  // before they are made
      }
      FilledRows joined(m_);
      for (const V<Filled> &row : found)
        for (const V<Filled> &each : more) {
          joined.emplace_back(row.begin(), row.end());
          for (const Filled &one : each)
            joined.back().push_back(Filled{
                run_.pool.make<KeyText>(cat(m_, {link->name, ".", one.column}), m_)->text, one.cell, one.called});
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
    built->instructions = nullptr;  // which no module writes, so that no target stands for it (X.697 12.3.1)
    return with_tag(built, UNIVERSAL, big_of(8, m_), false);
  }

  // --- X.683 parameterization ------------------------------------------------------------------------------------

  struct TemplateRef {
    const LNode *assignment;
    Lowerer *owner;
  };
  // What a parameterized reference is an instance of: the template, its body the assignment that it makes there, the
  // lowerer of its module, and what its dummies stand for.
  struct Instance {
    const LNode *assignment;
    Lowerer *owner;
    Bindings *bindings;
  };
  // Of an instance with only its actuals that are types, classes and objects bound: what the first of them that has to wait
  // waits for.
  struct Partly {
    explicit Partly(Mem *m) : problem(m) {}
    void add(const Wait &waiting) {
      if (!unit) unit = waiting.unit, problem = waiting.problem;
    }
    Unit *unit = nullptr;
    S problem;
  };

  // `_instantiate`: X.683 9.7, the type a parameterized reference denotes.
  const Ty *instantiate(const LNode *ref, std::string_view label) {
    std::optional<Instance> of;
    try {
      of = instance(ref, A::TypeAssignment, "a type", label);
    } catch (const Wait &waiting) {
      return instantiated_later(ref, label, waiting);
    }
    return of->owner->lower_instance(of->assignment, *of->bindings, label);
  }
  // `_instantiated_later`: a reference to the type of `ref`, one of whose actual parameters is a value of a type that is still
  // being read, and with it all that tells which instance it is.
  const Ty *instantiated_later(const LNode *ref, std::string_view label, const Wait &waiting) {
    Unit *unit = run_.pool.make<Unit>(cat(m_, {reference(ref), "{...}"}), m_);
    unit->inside = shared_->inside;
    unit->needs = waiting.unit;
    unit->problem = waiting.problem;
    unit->whose = shared_->whose;
    Registry *registry = run_.pool.make<Registry>(run_.pool);
    put_off(unit, [this, unit, ref, registry, where = S(label, m_)] {
      Instance of = instance(ref, A::TypeAssignment, "a type", where);
      registry->set(unit->name, const_cast<Ty *>(of.owner->lower_instance(of.assignment, *of.bindings, where)));
    });
    return forward(unit->name, registry, unit, ref);
  }
  // `_instance`: what a parameterized reference used where `what` is required is an instance of (X.683 9.2 to 9.8): its
  // template assigns one of `kinds`. A reference read again, or one written like it, is what it was found to be, which is
  // known while the types of its actuals are built.
  Instance instance(const LNode *ref, Kinds kinds, std::string_view what, std::string_view label) {
    auto held = [&](const LNode *body) {
      if (!kinds.has(body->k))
        refuse(cat(m_, {label, ": ", ref->s, " is a parameterized ", assigned_kind(body->k), ", used where ", what,
                        " is required (X.683 9.2)"}));
    };
    if (auto known = known_instances_.find(ref); known != known_instances_.end()) {
      held(known->second.assignment->c1);
      return known->second;
    }
    const S written = brief(key_of(ref, m_), m_);
    if (const Instance *known = written_instances_.find(written)) {
      held(known->assignment->c1);
      return known_instances_.emplace(ref, *known).first->second;
    }
    TemplateRef t = template_(ref, label);
    check_arity(t.assignment, ref, label);
    const LNode *body = t.assignment->c1;
    if (!governed_by_dummy(body, t.assignment->ss)) held(body);
    Bindings *stand_for = counted([&] { return bound(t, ref, label); });
    const LNode *of = t.owner->made(body, *stand_for);
    held(of);
    if (of != body) {
      LNode *copy = copy_node(t.assignment, run_.pool);
      copy->c1 = const_cast<LNode *>(of);
      t.assignment = copy;
    }
    const Instance of_it{t.assignment, t.owner, stand_for};
    written_instances_.set(written, of_it);
    return known_instances_.emplace(ref, of_it).first->second;
  }
  // Whether what a template assigns is an object or an object set of what one of its `dummies` stands for.
  static bool governed_by_dummy(const LNode *body, const V<S> &dummies) {
    return (body->k == A::ObjectAssignment || body->k == A::ObjectSetAssignment) &&
           std::find(dummies.begin(), dummies.end(), body->s2) != dummies.end();
  }
  // `_made`: what a template's body assigns once its dummies are bound. One governed by a dummy in capitals was taken for
  // an object or an object set, and is that where the dummy stands for a class (X.683 8.5 NOTE).
  const LNode *made(const LNode *body, const Bindings &bindings) {
    if (!body || (body->k != A::ObjectAssignment && body->k != A::ObjectSetAssignment)) return body;
    const Binding *governor = bindings.get(body->s2);
    return !governor || governor->kind == PK::Class ? body : made_of_a_type(body);
  }
  // `_bound`: what the dummies of a template stand for in the reference `ref` written here: an actual for a template of
  // another module is lowered first (X.683 9.8). For `partly` see `bind`.
  Bindings *bound(const TemplateRef &t, const LNode *ref, std::string_view label, Partly *partly = nullptr) {
    if (t.owner == this) return bind(t.assignment, ref->l1, label, partly);
    return t.owner->bind(t.assignment, prelower_all(t.owner, t.assignment, ref, label, partly), label, partly);
  }
  // `_partly_bound`: the type that `ref` is an instance of, as it is written with its actuals that are types, classes and
  // objects, the lowerer that reads it, the key of those, and why any of them has to wait: which kind of type it is depends
  // on no value and on no set (`reads_as`). No type for a reference to none, which is refused where it is lowered.
  struct Outlined {
    explicit Outlined(Mem *m) : key(m), waits(m) {}
    const LNode *type = nullptr;
    Lowerer *owner = nullptr;
    S key;
    Partly waits;
  };
  Outlined partly_bound(const LNode *ref) {
    Outlined out(m_);
    constexpr std::string_view label = "X.683 9.7";
    std::optional<TemplateRef> t;
    const Bindings *held = nullptr;
    const LNode *body = nullptr;
    try {
      t = template_(ref, label);
      check_arity(t->assignment, ref, label);
      held = bound(*t, ref, label, &out.waits);
      body = t->owner->made(t->assignment->c1, *held);
    } catch (const SemErr &) {
      return out;
    } catch (const SynErr &) {
      return out;
    }
    if (body->k != A::TypeAssignment) return out;
    out.type = t->owner->substitute(body->c1, held);
    out.owner = t->owner;
    out.key = instance_key(t->assignment, *held);
    return out;
  }

  void check_arity(const LNode *tmpl, const LNode *ref, std::string_view label) {
    if (ref->l1.size() != tmpl->ss.size())
      refuse(cat(m_, {label, ": ", ref->s, " takes ", big_of(static_cast<long long>(tmpl->ss.size()), m_),
                      " parameter(s), ", big_of(static_cast<long long>(ref->l1.size()), m_), " supplied (X.683 9.6)"}));
  }

  // `_template`: the parameterized assignment a reference names, and the lowerer of its module, which refuses one that is
  // none (X.683 8).
  TemplateRef template_(const LNode *ref, std::string_view label) {
    S name = reference(ref);
    Found found = parameterized_named(name);
    if (!found.first)
      unanswered(name, label,
                 cat(m_, {label, ": ", repr_of(name, m_),
                                " is referenced with actual parameters but is not a parameterized assignment of this "
                                "module or of a module it imports (X.683 9.2)"}));
    asking(found.second, [&] { found.second->hold_template(found.first); });
    return {found.first, found.second};
  }
  // `_parameterized`: the parameterized assignment `name` denotes, with the lowerer of its module; neither for none.
  Found parameterized_named(std::string_view name) {
    if (const LNode *const *own = index->parameterized.find(name)) return {*own, this};
    return elsewhere(name, A::ParameterizedAssignment);
  }
  // `_is_template`: whether `name` is known to be of a parameterized assignment: one at hand, or one IMPORTS writes with
  // braces (X.683 9.1). A name of two things is taken for one, which the reference is refused for.
  bool is_template(std::string_view name) {
    try {
      if (parameterized_named(name).first) return true;
    } catch (const SemErr &) {
      return true;
    }
    std::size_t dot = name.rfind('.');
    std::string_view module = dot == std::string_view::npos ? std::string_view() : name.substr(0, dot);
    for (std::string_view each : index->braced(name.substr(dot + 1)))
      if (module.empty() || module == each) return true;
    return false;
  }
  // `_may_be_template`: `is_template`, and of a name whose module is not at hand, which alone could say, that it may be:
  // `unsure` is the first such one.
  bool may_be_template(std::string_view name, S &unsure) {
    if (is_template(name)) return true;
    const bool away = absent(name).has_value();
    if (away && unsure.empty()) unsure = name;
    return away;
  }

  // --- what a parameterized assignment is (X.683 8) ---------------------------------------------------------------

  // `_hold_template`: a parameterized assignment of this module held to what X.683 8 says of it whatever its actuals are.
  // Whether the notation in it is right for what a dummy stands for is asked of each instance (8.2 NOTE 2).
  void hold_template(const LNode *tmpl) {
    if (!index->held.has(tmpl->s)) index->held.set(tmpl->s, uses_held(tmpl));
  }
  // `_uses_held`: what the uses of each dummy of the template let it stand for, each held to agree (X.683 8).
  OMap<Fits> *uses_held(const LNode *tmpl) {
    const S &name = tmpl->s;
    const V<S> &params = tmpl->ss;
    const LNode *body = tmpl->c1;
    auto governor_at = [&](std::size_t k) { return k < tmpl->l1.size() ? tmpl->l1[k] : nullptr; };
    OMap<std::size_t> place(run_.pool);
    for (std::size_t k = 0; k < params.size(); ++k) {
      if (place.has(params[k])) refuse(cat(m_, {name, " has two dummies ", params[k], " (X.683 8.4)"}));
      place.set(params[k], k);
    }
    for (std::size_t k = 0; k < params.size(); ++k)
      if (!governor_at(k) && names_a_value(params[k]))
        refuse(cat(m_, {name, ": dummy ", params[k], " stands for a value or an object, and has no governor (X.683 8.3)"}));
    NameSet used(run_.pool);  // by a governor or an exception specification
    for (std::size_t k = 0; k < params.size(); ++k) {
      const OMap<unsigned> *named = uses(governor_at(k), place);
      V<std::size_t> others(m_);
      for (std::size_t j = 0; j < named->size(); ++j) others.push_back(*place.find(named->key(j)));
      std::sort(others.begin(), others.end());
      for (std::size_t other : others) {
        if (other == k) refuse(cat(m_, {name, ": dummy ", params[k], " is governed by itself (X.683 8.11)"}));
        if (governor_at(other))
          refuse(cat(m_, {name, ": dummy ", params[k], " is governed by ", params[other],
                          ", which has a governor of its own (X.683 8.9)"}));
        used.add(params[other]);
      }
    }
    // text is what it cannot be read as (`read_at_last`)
    if (body->k == A::ValueAssignment && body->c2 && body->c2->k == A::BracedActual)
      reparse_value(body->c2->s, name, nullptr);
    if (body->k == A::TypeAssignment && body->c1->k == A::Constrained)
      for (const LNode *held : body->c1->l1)
        if (held && held->k == A::BracedActual) set_written(held, name);
    if (std::string_view alone = right_side(body);
        place.has(alone) && !(body->k == A::ValueAssignment && has_item(body->c1, alone, place) == Has::Item))
      refuse(cat(m_, {name, " is assigned its dummy ", alone, " alone (X.683 8.10)"}));
    Bindings excepted(run_.pool, place, PK::Type);
    for (const LNode *text : tmpl->l2) named_in(text->s, &excepted);
    for (std::size_t k = 0; k < excepted.size(); ++k) used.add(excepted.key(k));
    OMap<Fits> *fits = run_.pool.make<OMap<Fits>>(run_.pool);
    const OMap<unsigned> *in_body = uses(body, place);
    std::pmr::vector<std::pair<const LNode *, std::string_view>> values(m_);
    typed_values(body, values);
    for (std::size_t k = 0; k < params.size(); ++k) {
      const unsigned *can = in_body->find(params[k]);
      Fits left;
      for (PK kind : kinds_of(params[k], governor_at(k)))
        if (!can || (*can & bit(kind))) left.add(kind);
      const bool an_object = left.count == 1 && left.kinds[0] == PK::Object;
      if (!left.count || (an_object && std::any_of(values.begin(), values.end(), [&](const auto &value) {
                            return value.second == params[k] && has_item(value.first, params[k], place) == Has::None;
                          })))
        refuse(cat(m_, {name, ": the uses of dummy ", params[k],
                        " do not agree with one another, or not with its governor (X.683 8.5)"}));
      fits->set(params[k], left);
      if (!can && !used.has(params[k])) refuse(cat(m_, {name, ": dummy ", params[k], " is not used (X.683 8.6)"}));
    }
    hold_recursion(tmpl, place);
    return fits;
  }
  // `_has_item`: whether `name` is an item or a number of the type written as `x` in a template that has `dummies`, and so
  // no reference where a value of the type is written (X.680 19.12, 20.11). Unknown where an instance alone can say.
  enum class Has { Item, None, Unknown };
  Has has_item(const LNode *x, std::string_view name, const OMap<std::size_t> &dummies) {
    x = beneath(x);
    Lowerer *owner = this;
    std::pmr::unordered_set<const LNode *> seen(m_);
    if (dummies.has(lone_name(x))) return Has::Unknown;
    while (x && x->k == A::TypeRef) {
      const LNode *const *own = x->h2 ? nullptr : owner->index->types.find(x->s);
      const LNode *body = own ? *own : nullptr;
      if (!body) {
        Found found = owner->elsewhere(reference(x), A::TypeAssignment);
        if (!found.first) return Has::Unknown;
        body = found.first->c1;
        owner = found.second;
      }
      if (!seen.insert(body).second) return Has::Unknown;
      x = beneath(body);
    }
    if (!x) return Has::Unknown;
    switch (x->k) {
      case A::Builtin:
        if (x->s != "BIT STRING")
          for (const V<LNode *> *items : {&x->l1, &x->l2})
            for (const LNode *item : *items)
              if (item->s == name) return Has::Item;
        return Has::None;
      case A::SequenceType:
      case A::SetType:
      case A::ChoiceType:
      case A::SequenceOfType:
      case A::SetOfType: return Has::None;
      default: return Has::Unknown;
    }
  }
  // `_typed_values`: each reference in small letters that is a value of a type written with it, in `x`: the type and the
  // name.
  static void typed_values(const LNode *x, std::pmr::vector<std::pair<const LNode *, std::string_view>> &out) {
    if (!x) return;
    const bool typed = x->k == A::ComponentNode || x->k == A::ClassField || x->k == A::ValueAssignment ||
                       x->k == A::OpenTypeValue;
    if (typed && x->c1 && x->c2 && x->c2->k == A::RefValue) out.emplace_back(x->c1, x->c2->s);
    typed_values(x->c1, out);
    typed_values(x->c2, out);
    for (const V<LNode *> *l : {&x->l1, &x->l2, &x->l3})
      for (const LNode *y : *l) typed_values(y, out);
  }
  // `_kinds`: what a dummy may stand for (X.683 8.3), by its spelling and by what governs it, where that is known to be a
  // type or a class.
  Fits kinds_of(std::string_view dummy, const LNode *governor) {
    if (!governor) return {PK::Type, PK::Class};
    const bool value = names_a_value(dummy);
    const PK plain = value ? PK::Value : PK::ValueSet, held = value ? PK::Object : PK::ObjectSet;
    switch (governor->k == A::TypeRef ? is_class(reference(governor)) : Is::Type) {
      case Is::Class: return {held};
      case Is::Type: return {plain};
      default: return {plain, held};
    }
  }
  // `_uses`: the `dummies` that a template's `notation` names, each with what it can stand for wherever that is (X.683
  // 8.5), which what an instance does with it (`substitute`) says. What a dummy in capitals governs is of a class or of a
  // type, and is read as either.
  const OMap<unsigned> *uses(const LNode *notation, const OMap<std::size_t> &dummies) {
    OMap<unsigned> *out = run_.pool.make<OMap<unsigned>>(run_.pool);
    for (PK kind : {PK::Class, PK::Type}) {
      Bindings trial(run_.pool, dummies, kind);
      substitute(made(notation, trial), &trial);
      for (std::size_t k = 0; k < trial.size(); ++k) {
        const unsigned *before = out->find(trial.key(k));
        out->set(trial.key(k), trial.val(k)->fits | (before ? *before : 0u));
      }
    }
    return out;
  }
  static constexpr unsigned bit(PK kind) { return 1u << static_cast<int>(kind); }
  // `_alone`: the name a governor or an actual parameter consists of, empty where it is more.
  static std::string_view lone_name(const LNode *notation) {
    return is_reference(notation) && !notation->h2 ? std::string_view(notation->s) : std::string_view();
  }
  // `_right_side`: the name that is all of what an assignment assigns, or empty (X.683 8.10).
  static std::string_view right_side(const LNode *body) {
    switch (body->k) {
      case A::ValueAssignment: return body->c2 && body->c2->k == A::RefValue ? std::string_view(body->c2->s) : "";
      case A::ClassAssignment: return body->h2 ? std::string_view(body->s2) : std::string_view();
      case A::TypeAssignment:
      case A::ObjectAssignment: return lone_name(body->c1);
      default: return {};
    }
  }

  // `_hold_recursion`: what X.683 8.6 to 8.8 and 8.11 say of a parameterized assignment that leads back to itself, by
  // references with actual parameters and, a type, by any.
  void hold_recursion(const LNode *tmpl, const OMap<std::size_t> &dummies) {
    if (!has_cycles_) find_cycles();
    const LNode *body = tmpl->c1;
    const std::size_t *around = cycles_.find(tmpl->s);
    auto back = [&](const LNode *notation) {
      V<const LNode *> all(m_), out(m_);
      if (around) with_actuals(notation, all);
      for (const LNode *ref : all)
        if (const std::size_t *there = of_here(ref) ? cycles_.find(ref->s) : nullptr; there && *there == *around)
          out.push_back(ref);
      return out;
    };
    for (std::size_t k = 0; k < tmpl->l1.size() && k < tmpl->ss.size(); ++k)
      if (!back(tmpl->l1[k]).empty() || governed_by_its_own(tmpl->s, tmpl->ss[k]))
        refuse(cat(m_, {tmpl->s, ": the governor of dummy ", tmpl->ss[k], " needs ", tmpl->s, " itself (X.683 8.11)"}));
    if (around && body->k != A::TypeAssignment && body->k != A::ClassAssignment)
      refuse(cat(m_, {assigned_kind(body->k), " ", tmpl->s, " is defined in terms of itself (X.683 8.6)"}));
    for (const LNode *ref : back(body))
      for (const LNode *actual : ref->l1)
        if (!dummies.has(lone_name(actual)) && uses(actual, dummies)->size())
          refuse(cat(m_, {tmpl->s, ": ", ref->s, " leads back to it, and has an actual that holds a dummy among other "
                                                 "notation (X.683 8.7)"}));
    if (endless_.has(tmpl->s))
      refuse(cat(m_, {assigned_kind(body->k), " ", tmpl->s,
                      " leads back to itself, and neither through what is OPTIONAL nor through a choice with an "
                      "alternative that does not (X.683 8.8)"}));
  }
  // Whether a reference is to the module that it is written in: one with a module names another (X.680 14.6), which the
  // parser sees to.
  static bool of_here(const LNode *ref) { return !ref->h2; }
  // `_cycles`: of a number of things that each lead to others, which lie on a cycle, each with a number of its strongly
  // connected component, kNone for the rest: one whose component has more than one member, or that leads to itself (Tarjan's
  // algorithm, iterative so a long chain of definitions cannot exhaust the stack).
  static constexpr std::size_t kNone = static_cast<std::size_t>(-1);
  V<std::size_t> cycles_of(const V<V<std::size_t>> &leads) {
    struct At {
      std::size_t index = kNone, low = 0;
      bool on_stack = false;
    };
    V<At> at(leads.size(), m_);
    V<std::size_t> out(leads.size(), kNone, m_), stack(m_);
    std::size_t counter = 0;
    V<std::pair<std::size_t, std::size_t>> work(m_);  // each with the edge it goes on from
    auto enter_ = [&](std::size_t k) {
      at[k].index = at[k].low = counter++;
      at[k].on_stack = true;
      stack.push_back(k);
      work.emplace_back(k, 0);
    };
    for (std::size_t root = 0; root < leads.size(); ++root) {
      if (at[root].index != kNone) continue;
      enter_(root);
      while (!work.empty()) {
        const std::size_t k = work.back().first;
        if (work.back().second < leads[k].size()) {
          const std::size_t next = leads[k][work.back().second++];
          if (at[next].index == kNone) enter_(next);
          else if (at[next].on_stack) at[k].low = std::min(at[k].low, at[next].index);
          continue;
        }
        work.pop_back();
        if (!work.empty()) at[work.back().first].low = std::min(at[work.back().first].low, at[k].low);
        if (at[k].low != at[k].index) continue;
        const bool around = stack.back() != k || std::find(leads[k].begin(), leads[k].end(), k) != leads[k].end();
        for (std::size_t member = kNone; member != k;) {
          member = stack.back();
          stack.pop_back();
          at[member].on_stack = false;
          if (around) out[member] = k;
        }
      }
    }
    return out;
  }
  // What `hold_recursion` asks of all the templates of this module at once: which lead back to themselves by references
  // with actual parameters, and which without an end.
  void find_cycles() {
    std::pmr::unordered_map<std::string_view, std::size_t> number(m_);
    for (std::size_t k = 0; k < index->parameterized.size(); ++k) number.emplace(index->parameterized.key(k), k);
    V<V<std::size_t>> leads(index->parameterized.size(), m_);
    for (std::size_t k = 0; k < index->parameterized.size(); ++k) {
      const LNode *tmpl = index->parameterized.val(k);
      V<const LNode *> refs(m_);
      for (const LNode *governor : tmpl->l1) with_actuals(governor, refs);
      with_actuals(tmpl->c1, refs);
      for (const LNode *ref : refs)
        if (auto other = of_here(ref) ? number.find(ref->s) : number.end(); other != number.end())
          leads[k].push_back(other->second);
    }
    cycles_.clear();
    const V<std::size_t> around = cycles_of(leads);
    for (std::size_t k = 0; k < around.size(); ++k)
      if (around[k] != kNone) cycles_.set(index->parameterized.key(k), around[k]);
    endless_.map.clear();
    without_end();
    has_cycles_ = true;
  }
  // `_governed_by_their_own`: whether the governor of a dummy of the parameterized assignment `name` of this module is a type
  // that holds one of that assignment (X.683 8.11): by the definitions that the types written in it name, as they are
  // written, in whichever module. A dummy's name in its own assignment names none, and what the field of a class has for its
  // type is not followed.
  bool governed_by_its_own(std::string_view name, std::string_view dummy) {
    if (!has_circular_) find_circular();
    return circular_.has(cat(m_, {name, " ", dummy}));
  }
  void find_circular() {
    struct Definition {
      const LNode *of;
      Lowerer *at;
    };
    V<Definition> defined(m_);
    std::pmr::unordered_map<const Lowerer *, OMap<std::size_t> *> numbers(m_);  // by where each is, and its name
    // The definitions that the types in `x`, which `at` reads, name.
    auto named = [&](Lowerer *at, const LNode *x, const V<S> *dummies) {
      V<const LNode *> refs(m_);
      types_held(x, refs);
      V<std::size_t> out(m_);
      for (const LNode *ref : refs) {
        if (!ref->h2 && dummies && std::find(dummies->begin(), dummies->end(), ref->s) != dummies->end()) continue;
        Found made{nullptr, nullptr};
        try {  // a name of two, which its use refuses
          if (ref->k == A::ParameterizedRef) made = at->parameterized_named(reference(ref));
          else if (of_here(ref) && at->index->types.has(ref->s)) made = Found{*at->index->types.find(ref->s), at};
          else made = at->elsewhere(reference(ref), A::TypeAssignment);
        } catch (const SemErr &) {
        }
        if (!made.first) continue;
        OMap<std::size_t> *&there = numbers[made.second];
        if (!there) there = run_.pool.make<OMap<std::size_t>>(run_.pool);
        if (!there->has(ref->s)) {
          there->set(ref->s, defined.size());
          defined.push_back(Definition{made.first, made.second});
        }
        out.push_back(*there->find(ref->s));
      }
      return out;
    };
    struct Governed {
      std::string_view name, dummy;
      V<std::size_t> by;
    };
    V<Governed> governed(m_);
    for (std::size_t k = 0; k < index->parameterized.size(); ++k) {
      const LNode *tmpl = index->parameterized.val(k);
      for (std::size_t j = 0; j < tmpl->l1.size() && j < tmpl->ss.size(); ++j)
        governed.push_back(Governed{tmpl->s, tmpl->ss[j], named(this, tmpl->l1[j], &tmpl->ss)});
    }
    V<V<std::size_t>> leads(m_);
    while (leads.size() < defined.size()) {  // which grows by what each names
      const Definition each = defined[leads.size()];
      leads.push_back(named(each.at, each.of, each.of->k == A::ParameterizedAssignment ? &each.of->ss : nullptr));
    }
    const V<std::size_t> around = cycles_of(leads);
    circular_.map.clear();
    for (const Governed &each : governed) {
      const OMap<std::size_t> *here = numbers.count(this) ? numbers[this] : nullptr;
      const std::size_t *itself = here ? here->find(each.name) : nullptr;
      if (!itself || around[*itself] == kNone) continue;
      for (std::size_t by : each.by)
        if (around[by] == around[*itself]) circular_.add(cat(m_, {each.name, " ", each.dummy}));
    }
    has_circular_ = true;
  }
  // `_types_held`: every reference to a type by which `x` holds one: a component's, an element's, an alternative's, an actual
  // parameter's, and none of a constraint's. An actual without a small letter may be a type's name, or a class's or an object
  // set's.
  void types_held(const LNode *x, V<const LNode *> &out) {
    V<const LNode *> stack(m_);
    stack.push_back(x);
    while (!stack.empty()) {
      const LNode *at = stack.back();
      stack.pop_back();
      if (!at) continue;
      if (at->k == A::TypeRef || at->k == A::ParameterizedRef) {
        out.push_back(at);
        for (const LNode *actual : at->l1)
          stack.push_back(actual->k == A::Name && !names_a_value(actual->s) ? type_called(actual->s) : actual);
        continue;
      }
      stack.push_back(at->c1);
      if (at->k == A::Constrained) continue;
      stack.push_back(at->c2);
      for (const V<LNode *> *l : {&at->l1, &at->l2, &at->l3}) stack.insert(stack.end(), l->begin(), l->end());
    }
  }
  // `_without_end`: the parameterized types and classes of this module of which each instance needs another of the same
  // (X.683 8.8), by the definitions of this module.
  void without_end() {
    struct Definition {
      std::string_view name;
      const LNode *of;
      const NameSet *hidden;
    };
    V<Definition> defined(m_);
    std::pmr::unordered_map<std::string_view, std::size_t> number(m_);
    for (std::size_t k = 0; k < index->parameterized.size(); ++k) {
      const LNode *tmpl = index->parameterized.val(k);
      const bool a_type = tmpl->c1->k == A::TypeAssignment || tmpl->c1->k == A::ClassAssignment;
      NameSet *hidden = run_.pool.make<NameSet>(run_.pool);
      for (const S &dummy : tmpl->ss) hidden->add(dummy);
      defined.push_back({index->parameterized.key(k), a_type ? tmpl->c1->c1 : nullptr, hidden});
    }
    for (std::size_t k = 0; k < index->types.size(); ++k) defined.push_back({index->types.key(k), index->types.val(k), nullptr});
    for (std::size_t k = 0; k < defined.size(); ++k) number.emplace(defined[k].name, k);
    auto needs_of = [&](std::size_t k, auto &&leads) {
      return needs(defined[k].of, [&](const LNode *ref) {
        auto other = of_here(ref) ? number.find(ref->s) : number.end();
        const bool dummy = defined[k].hidden && defined[k].hidden->has(ref->s);
        return other != number.end() && !dummy && leads(other->second);
      });
    };
    V<V<std::size_t>> needed_by(defined.size(), m_);
    for (std::size_t k = 0; k < defined.size(); ++k)
      needs_of(k, [&](std::size_t other) {
        if (needed_by[other].empty() || needed_by[other].back() != k) needed_by[other].push_back(k);
        return false;
      });
    const V<std::size_t> around = cycles_of(needed_by);
    V<char> endless(defined.size(), 0, m_);
    V<std::size_t> waiting(m_);
    for (std::size_t k = 0; k < defined.size(); ++k)
      if (around[k] != kNone) {
        endless[k] = 1;
        waiting.push_back(k);
      }
    while (!waiting.empty()) {  // one that has a value without any of its component ends the others that need it
      const std::size_t k = waiting.back();
      waiting.pop_back();
      if (!endless[k] || needs_of(k, [&](std::size_t other) { return endless[other] && around[other] == around[k]; }))
        continue;
      endless[k] = 0;
      for (std::size_t other : needed_by[k])
        if (endless[other]) waiting.push_back(other);
    }
    for (std::size_t start = 0; start < index->parameterized.size(); ++start) {
      if (!endless[start]) continue;
      V<char> back(defined.size(), 0, m_);  // what holds one of `start` in each of its values
      back[start] = 1;
      waiting.assign(1, start);
      bool again = false;
      while (!waiting.empty() && !again) {
        const std::size_t at = waiting.back();
        waiting.pop_back();
        for (std::size_t k : needed_by[at]) {
          if (!endless[k] || !needs_of(k, [&](std::size_t other) { return back[other] != 0; })) continue;
          again = again || k == start;
          if (back[k]) continue;
          back[k] = 1;
          waiting.push_back(k);
        }
      }
      if (again) endless_.add(defined[start].name);
    }
  }
  // `_with_actuals`: every reference with actual parameters in `x`, in its order: those of its actual parameters and of
  // what its constraints write too, and none of what is kept as its text, which only a class or a governor can read. Of a
  // value in braces, those that every reading of it has: as components, where it can be a list of them, it has no others.
  void with_actuals(const LNode *x, V<const LNode *> &out) {
    if (!x) return;
    if (x->k == A::Constraint) return with_actuals(x->con, out);
    if (x->k == A::BracedValue) {
      for (const LNode *item : x->p3 ? x->l3 : x->p1 ? x->l1 : x->l2) with_actuals(item, out);
      return;
    }
    if (x->k == A::ParameterizedRef) out.push_back(x);
    const bool c2_first = x->k == A::Tagged || x->k == A::OidArc || x->k == A::Prefixed;  // a number, or an instruction
    with_actuals(c2_first ? x->c2 : x->c1, out);
    with_actuals(c2_first ? x->c1 : x->c2, out);
    for (const V<LNode *> *l : {&x->l1, &x->l2, &x->l3})
      for (const LNode *y : *l) with_actuals(y, out);
  }
  void with_actuals(const Con *c, V<const LNode *> &out) {
    if (!c) return;
    auto value = [&](const Val *v) {
      if (v && v->k == VK::Ref && v->s.find('{') != S::npos) with_actuals(written_there(v->s, false), out);
    };
    switch (c->k) {
      case CK::TypeRef:
        if (c->name.find('{') != S::npos) with_actuals(written_there(c->name, true), out);
        return;
      case CK::Single: return value(c->value);
      case CK::Range: value(c->lo); return value(c->hi);
      case CK::Size:
      case CK::From: return with_actuals(c->inner, out);
      case CK::Union:
      case CK::Inter:
        for (const Con *part : c->parts) with_actuals(part, out);
        return;
      case CK::Ext: with_actuals(c->root, out); return with_actuals(c->additions, out);
      case CK::Except: with_actuals(c->base, out); return with_actuals(c->excluded, out);
      default: return;
    }
  }
  // `_written(reference)`: what a constraint names or writes in place, read from its text.
  const LNode *written_there(std::string_view text, bool a_type) {
    Parser &parser = parser_of(text, "<constraint>");
    return from_node(a_type ? parser.parse_type() : parser.parse_value(), run_.pool);
  }
  // `_needs`: whether every value of the type `x` holds one of a type that `leads` says yes of, each reference it needs
  // asked: not what an OPTIONAL component or an extension addition holds, nor a list, which may be empty, nor an
  // alternative beside one that needs none (X.683 8.8).
  template <class Leads> bool needs(const LNode *x, Leads &&leads) {
    if (!x) return false;
    bool any = false, every = true;
    switch (x->k) {
      case A::TypeRef:
      case A::ParameterizedRef: return leads(x);
      case A::Tagged:
      case A::Prefixed: return needs(x->c1, leads);
      case A::Constrained: {
        any = needs(x->c1, leads);
        V<const LNode *> held(m_);
        for (const LNode *c : x->l1) contained_in(c, held);
        for (const LNode *each : held) any = needs(each, leads) || any;
        return any;
      }
      case A::SequenceType:
      case A::SetType:
        for (const LNode *item : root_items(x->l1, m_))
          if (item->k != A::ComponentNode || !item->f1) any = needs(item->c1, leads) || any;
        return any;
      case A::ChoiceType:
        for (const LNode *item : unbracketed(x->l1, m_)) {
          if (item->k != A::ComponentNode) continue;
          any = true;
          every = needs(item->c1, leads) && every;
        }
        return any && every;
      default: return false;
    }
  }
  // `_contained_in`: the types whose values a constraint says something is, or holds the encoding of.
  void contained_in(const LNode *c, V<const LNode *> &out) {
    if (c && c->k == A::ContentsConstraint) out.push_back(c->c1);
    if (c && c->k == A::Constraint) contained_in(c->con, out);
  }
  void contained_in(const Con *c, V<const LNode *> &out) {
    if (!c) return;
    if (c->k == CK::TypeRef) out.push_back(written_there(c->name, true));
    for (const Con *part : {c->inner, c->root, c->additions, c->base, c->excluded}) contained_in(part, out);
    for (const Con *part : c->parts) contained_in(part, out);
  }

  // `_child`: the lowerer of an imported module, so its templates lower in its own environment. One that is lowered beside
  // this one has its own; and of one that is lowered already there is one for all that is read of it for the module that
  // this works for, whichever way that comes there.
  Lowerer *child(ModRef *mr) {
    Lowered *lm = mr->lowered;
    if (!lm) return mr->sibling;
    Lowerer *&held = lowered_for->children_[lm];
    if (!held) {
      held = run_.pool.make<Lowerer>(lm->node, lm->imports, run_, shared_, lm->index);
      held->lowered_for = lowered_for;
      held->types = lm->types;
    }
    return held;
  }

  // What governs a dummy (X.683 8.3), a class, or a type as the node this module reads it from, and the kind of thing the
  // dummy then stands for. Neither for no governor.
  struct Governor {
    explicit operator bool() const { return cls || type; }
    PK kind = PK::Type;
    const XClass *cls = nullptr;
    const LNode *type = nullptr;
  };
  // `_governor`: what governs the dummy at `index`. What it names dummies for, itself one or not, they are `held` to.
  Governor governor(const LNode *tmpl, std::size_t index, const Bindings &held) {
    Governor out;
    const LNode *written = index < tmpl->l1.size() ? tmpl->l1[index] : nullptr;
    if (!written) return out;
    out.type = written;
    if (written->k != A::TypeRef) {
      out.type = substitute(written, &held);
    } else if (S name = reference(written); const Binding *dummy = held.get(name)) {
      if (dummy->kind == PK::Class) out.cls = class_named(dummy->name);
      else out.type = dummy->node;
    } else {
      out.cls = class_named(name);
    }
    if (out.cls) out.type = nullptr;
    const std::string_view dummy = tmpl->ss[index];
    const bool lower = !dummy.empty() && dummy[0] >= 'a' && dummy[0] <= 'z';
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
  // `_is_a_value`: whether an actual parameter is a value or an object by the spelling of the reference it is, with
  // actual parameters or without.
  static bool is_a_value(const LNode *x) {
    return (x->k == A::Name || x->k == A::ParameterizedRef) && names_a_value(x->s);
  }
  // `_ungoverned`: whether a dummy without a governor stands for a class or for a type (X.683 8.3 a): which its template,
  // one of `owner`'s, uses it as, and where it may be either, which its actual is.
  PK ungoverned(const Lowerer *owner, const LNode *tmpl, std::string_view dummy, const LNode *actual) {
    const Fits *fits = (*owner->index->held.find(tmpl->s))->find(dummy);
    if (fits->count == 1) return fits->kinds[0];
    if (actual->k == A::PreLowered) return actual->pk == PK::Class ? PK::Class : PK::Type;
    if (is_reference(actual))
      if (S name = reference(actual); !names_a_value(name) && class_named(name)) return PK::Class;
    return PK::Type;
  }

  // `_bind`: one binding per dummy, each checked against what its dummy stands for (X.683 9.6). With `partly`, one for each
  // type, class and object that needs nothing that is still being read, and why another has to wait goes there.
  Bindings *bind(const LNode *tmpl, const V<LNode *> &actuals, std::string_view label, Partly *partly = nullptr) {
    Bindings made(run_.pool), before(run_.pool);
    for (std::size_t index : dummies_of(tmpl)) {
      std::string_view dummy = tmpl->ss[index];
      const LNode *actual = actuals[index];
      if (!actual) continue;  // of an instance bound `partly`
      S where = cat(m_, {label, "[", tmpl->s, "]: the actual for ", dummy});
      try {
        Governor held = governor(tmpl, index, before);
        const bool governed = static_cast<bool>(held);
        if (!governed) held.kind = ungoverned(this, tmpl, dummy, actual);
        else if (partly && held.kind != PK::Object) continue;
        Binding *b = binding(held, actual, where, dummy);
        made.set(dummy, b);
        if (!governed) before.set(dummy, b);
      } catch (const Wait &waiting) {
        if (!partly) throw;
        partly->add(waiting);
      }
    }
    Bindings *out = run_.pool.make<Bindings>(run_.pool);
    for (const S &dummy : tmpl->ss)
      if (Binding *const *b = made.find(dummy)) out->set(dummy, *b);
    return out;
  }

  Binding *make_binding(PK kind, S key, const LNode *of = nullptr) {
    Binding *b = run_.pool.make<Binding>(m_);
    b->kind = kind;
    b->key = std::move(key);
    b->node = of;
    return b;
  }
  Binding *named_binding(PK kind, S name, S key) {
    Binding *b = make_binding(kind, std::move(key));
    b->has_name = true;
    b->name = std::move(name);
    return b;
  }

  // `_hold_kind` (X.683 9.6): what a dummy that is passed on stands for is of the `kind` asked for. A value set does for a
  // type (8.5), and a type for a value set (X.680 C.6.4).
  // `_passed_on`: an actual for a dummy that stands for a `kind`: where it is a dummy of the template it is written in, in
  // small letters, and no value is asked for, what that one stands for, whatever it is called.
  const LNode *passed_on(PK kind, const LNode *actual) {
    if (kind == PK::Value || actual->k != A::RefValue || !actual->c1) return actual;
    if (actual->c1->pk == PK::Value) return actual->c1;
    LNode *n = lnode(A::Name, run_.pool);
    n->s = actual->c1->s;
    return n;
  }
  void hold_kind(PK kind, const LNode *actual, std::string_view where) {
    if (actual->k != A::PreLowered || actual->pk == kind) return;
    auto of_types = [](PK k) { return k == PK::Type || k == PK::ValueSet; };
    if (!of_types(kind) || !of_types(actual->pk))
      refuse(cat(m_, {where, " must be a ", pk_name(kind), ", not a ", pk_name(actual->pk), " (X.683 9.6)"}));
  }
  // `_binding`: what binds a dummy of the kind that `held` says to its actual: one written here, one of its kind another
  // module lowered (X.683 9.8), or one a dummy of this module passes on.
  Binding *binding(const Governor &held, const LNode *actual, std::string_view where, std::string_view dummy) {
    actual = passed_on(held.kind, actual);
    hold_kind(held.kind, actual, where);
    const bool passed = actual->k == A::PreLowered && actual->pk == held.kind;
    if (held.kind == PK::Value) {
      const Ty *wanted = type(held.type, cat(m_, {where, " governor"}));
      const LNode *value = held_value(value_actual(actual, where), wanted, where);
      return make_binding(PK::Value, cat(m_, {"value:", value->s2}), value);
    }
    if (held.kind == PK::ValueSet) {
      const Con *element = held_set(actual, type(held.type, cat(m_, {where, " governor"})), where, dummy);
      return make_binding(PK::ValueSet, cat(m_, {"valueset:", passed ? S(actual->s2, m_) : set_key(element, actual)}),
                          constrained(held.type, element));
    }
    if (passed) return adopt(held.kind, actual);
    if (held.kind == PK::Type) {
      const LNode *a = type_actual(actual, where);
      return make_binding(PK::Type, cat(m_, {"type:", brief(key_of(a, m_), m_)}), a);
    }
    if (held.kind == PK::Class) {
      const XClass *cls = class_actual(actual, where);
      return named_binding(PK::Class, reference(actual), cat(m_, {"class:", cls->def->identity}));
    }
    ObjectActual made = object_actual(held.kind, held.cls, actual, where);
    return named_binding(held.kind, std::move(made.name), cat(m_, {pk_name(held.kind), ":", content_of(made.held)}));
  }
  // `_held_value`: the actual `x` for a value, one of the type that governs its dummy (X.680 C.6.3). Its key is it, and the
  // types it maps to (`_value_key`).
  LNode *held_value(const LNode *x, const Ty *governor, std::string_view where) {
    const Ty *kind = written_by(governor, x, where);
    const Val *read = value(x, kind, where);
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = PK::Value;
    pre->val = const_cast<Val *>(read);
    pre->gov = governor;
    pre->s2 = cat(m_, {kind->k == TK::Primitive ? big_of(kind->universal, m_) : S(class_name(kind), m_), " ",
                       brief(key_of(read, m_), m_)});
    return pre;
  }
  // `_held_set`: the actual for a value set, a constraint on the type that governs its dummy, whose values it selects (X.680
  // C.6.3, C.6.4): one that says the same wherever it is read again, with its names replaced by what they stand for here,
  // and by its type each contained subtype.
  const Con *held_set(const LNode *actual, const Ty *governor, std::string_view where, std::string_view dummy) {
    const Con *element;
    if (actual->k == A::PreLowered && actual->pk == PK::ValueSet) {
      element = actual->vset;
      if (actual->c1) hold_mapping("each value of the set", type(actual->c1, where), governor, where);
    } else {
      element = set_actual(actual, where, dummy);
    }
    if (governor->k == TK::Forward) governor = there(governor, needed(where, governor->name));
    element = written_constraint(element, governor, governor->constraint, where);
    V<const Con *> applied(m_);
    applied.push_back(element);
    read_constraints(governor, applied, where);
    auto value_of = [](const Val *ref, const char *) { return ref; };
    auto unread = [](const Con *text) { return text; };
    auto contained = [&](const Con *ref, const char *) -> const Con * {
      const LNode *of = contained_type(ref, where);
      if (of->k != A::PreLowered) {
        LNode *pre = lnode(A::PreLowered, run_.pool);
        pre->pk = PK::Type;
        pre->s2 = told(of);
        pre->ty = const_cast<Ty *>(type(of, cat(m_, {where, ".contained"})));
        of = pre;
      }
      return named_subtype(ref->name, scope_of(ref->name, make_binding(PK::Type, S(of->s2, m_), of)));
    };
    return resolve_refs(element, value_of, contained, unread, "value");
  }
  // A contained subtype by the name or the notation it is written as, which `scope` says the dummies of.
  const Con *named_subtype(std::string_view name, const Scope *scope) {
    Con *c = run_.pool.make<Con>(CK::TypeRef, m_);
    c->name = name;
    c->scope = scope;
    return c;
  }
  // What `name` alone stands for.
  const Scope *scope_of(std::string_view name, Binding *b) {
    Bindings *held = run_.pool.make<Bindings>(run_.pool);
    held->set(name, b);
    Scope *scope = run_.pool.make<Scope>(m_);
    scope->bindings = held;
    scope->key = cat(m_, {",", name, "=", b->key});
    return scope;
  }
  // `_Object.key` / `_Objects.key`
  const S &content_of(const Denoted &held) { return held.object ? held.object->key : held.set->content(m_); }
  // `_type_actual`: the type an actual names or writes (X.683 9.6).
  const LNode *type_actual(const LNode *actual, std::string_view where) {
    if (actual->k == A::BracedActual || is_value_node(actual) || is_a_value(actual) ||
        (is_reference(actual) && is_class(reference(actual)) == Is::Class))
      refuse(cat(m_, {where, " must be a type (X.683 9.6)"}));
    if (actual->k == A::PreLowered && actual->pk == PK::ValueSet) return constrained(actual->c1, actual->vset);
    return actual->k == A::Name ? type_called(actual->s) : actual;
  }
  // `_value_actual`: the value an actual names or writes (X.683 9.6), or a dummy passes on.
  const LNode *value_actual(const LNode *actual, std::string_view where) {
    if (actual->k == A::PreLowered && actual->pk == PK::Value) return actual;
    // NULL is both a type and a value; the governor decides
    if (actual->k == A::Builtin && actual->s == "NULL") return lnode(A::NullValue, run_.pool);
    if (actual->k == A::BracedActual || is_value_node(actual)) return actual;
    if (!is_a_value(actual)) refuse(cat(m_, {where, " must be a value (X.683 9.6)"}));
    if (actual->k == A::ParameterizedRef) return actual;
    LNode *named = lnode(A::RefValue, run_.pool);
    named->s = actual->s;
    return named;
  }
  // `_spelled`: a reference as the parser keeps one inside a constraint, `Module . Name` for an external one.
  S spelled(const LNode *reference) {
    return reference->k == A::TypeRef && reference->h2 ? cat(m_, {reference->s2, " . ", reference->s})
                                                       : S(reference->s, m_);
  }
  // `_set_key`: the structural identity of the value set that `actual` writes in this module, the constraint `element`: by
  // what that says or, as parts of it may still wait to be read, by the notation (`told_by_its_text`).
  S set_key(const Con *element, const LNode *actual) {
    S key = told_by_its_text(element) ? key_of(actual, m_) : key_of(element, m_);
    return cat(m_, {called_, ":", brief(std::move(key), m_)});
  }
  // `_set_actual`: the element an actual writes for a value set (X.683 9.6), or the one that a type is, which selects the
  // values of the governor that are values of it (X.680 C.6.4).
  const Con *set_actual(const LNode *actual, std::string_view where, std::string_view dummy) {
    if (actual->k == A::BracedActual) return set_written(actual, where)->con;
    if (is_value_node(actual) || is_a_value(actual)) refuse(cat(m_, {where, " must be a value set (X.683 9.6)"}));
    if (is_reference(actual)) return named_subtype(spelled(actual), nullptr);
    return named_subtype(dummy,
                         scope_of(dummy, make_binding(PK::Type, cat(m_, {"type:", brief(key_of(actual, m_), m_)}), actual)));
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
    const bool named = is_reference(actual);
    if (const XClass *cls = named ? class_named(reference(actual)) : nullptr) return cls;
    S problem = cat(m_, {where, " must be an information object class (X.683 9.6)"});
    if (named) unknown(reference(actual), where, std::move(problem));
    refuse(std::move(problem));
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
    if (actual->k == A::BracedActual) {
      S name = synthetic("Inline", cat(m_, {pk_name(kind), " ", cls->def->identity, " ", key_of(actual, m_)}));
      Denoted written;
      if (set) {
        XSet **read = read_sets_.find(name);
        if (read) {
          written.set = *read;
        } else {
          const LNode *spec = reparse_object_set(actual->s, where, actual->scope);
          Unit *unit = once(object_units_, name, where, "X.681 12.2", false,
                            [&](Unit &made_by) { made_by.held = objects_of(spec, cls, cls->name, where); });
          written.set = static_cast<XSet *>(unit->held);
          read_sets_.set(name, written.set);
        }
      } else if (XObject **read = read_objects_.find(name)) {
        written.object = *read;
      } else {
        Unit *unit = once(object_units_, name, where, "X.681 11.2", false,
                          [&](Unit &made_by) { made_by.held = written_object(actual, cls, cls->name, where); });
        written.object = static_cast<XObject *>(unit->held);
        read_objects_.set(name, written.object);
      }
      return {std::move(name), written};
    }
    S name(m_);
    Denoted held;
    if (is_reference(actual)) {
      name = reference(actual);
      if (!has_objects(name, set))
        unknown(name, where, cat(m_, {where, " must be ", what, "; ", repr_of(name, m_), " is not one (X.683 9.6)"}));
      if (set) held.set = object_set(name, where);
      else held.object = object_named(name, where);
    } else if (actual->k == A::ParameterizedRef || actual->k == A::ObjectFieldRef || actual->k == A::FieldValue) {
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

  // `_Use`: a use of a dummy that one of `kinds` alone is right for.
  static const LNode *used(const Binding *b, std::initializer_list<PK> kinds) {
    unsigned right = 0;
    for (PK kind : kinds) right |= bit(kind);
    b->fits &= right;
    return b->node;
  }
  // `_Binding.with_actuals`: a reference to a dummy with actual parameters, which it does not take.
  void with_its_own_actuals(const Binding *b, std::string_view dummy) {
    if (!b->use)
      refuse(cat(m_, {"dummy ", dummy, " stands for a ", pk_name(b->kind), ", and takes no actual parameters (X.683 9.3)"}));
    used(b, {});
  }
  // `_Binding.as_type` / `as_named` / `as_name` / `as_actual`.
  const LNode *as_type(const Binding *b, std::string_view dummy) {
    if (b->use) return used(b, {PK::Type, PK::ValueSet});
    if (b->kind == PK::Type || b->kind == PK::ValueSet) return b->node;
    refuse(cat(m_, {"dummy ", dummy, " stands for a ", pk_name(b->kind), ", not a type (X.683 9.6)"}));
  }
  // What a name in small letters is bound to where a value is written, or an actual parameter that may be one: the value,
  // or an object by its name here, which is no value but where the type has an item of the dummy's name (X.683 8.4 NOTE).
  LNode *as_named(const Binding *b) {
    if (b->use) return const_cast<LNode *>(used(b, {PK::Value, PK::Object}));
    if (b->kind == PK::Value) return const_cast<LNode *>(b->node);
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = b->kind;
    pre->s = b->name;
    pre->s2 = b->key;
    return pre;
  }
  std::string_view as_name(const Binding *b, std::string_view dummy, std::initializer_list<PK> kinds) {
    bool ok = false;
    for (PK k : kinds) ok = ok || k == b->kind;
    if (b->use) used(b, kinds);
    if (b->use || (ok && b->has_name)) return b->name;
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
  // The binding as the actual parameter of a reference in its template. A value set is passed on as the one it is, so that
  // a template that hands its own to itself is the instance it is.
  const LNode *as_actual(const Binding *b) {
    if (b->kind == PK::ValueSet) {
      std::string_view key = b->key;
      constexpr std::string_view of_set = "valueset:";
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->pk = PK::ValueSet;
      pre->vset = b->node->l1[0]->con;
      pre->c1 = b->node->c1;
      pre->s2 = key.substr(0, of_set.size()) == of_set ? key.substr(of_set.size()) : key;
      return pre;
    }
    if (b->has_name) {
      LNode *n = lnode(A::Name, run_.pool);
      n->s = b->name;
      return n;
    }
    return b->node;
  }

  // `_adopt`: a type, a class, an object or an object set another module lowered (X.683 9.8), bound here. Its key is its
  // content, wherever it was lowered, so that a template's reference to itself is the instance it is.
  Binding *adopt(PK kind, const LNode *actual) {
    if (kind == PK::Type) return make_binding(kind, cat(m_, {"pre:type:", actual->s2}), actual);
    const XClass *cls = kind == PK::Class ? static_cast<const XClass *>(actual->held) : nullptr;
    Denoted object;
    if (kind == PK::Object) object.object = static_cast<XObject *>(actual->held);
    if (kind == PK::ObjectSet) object.set = static_cast<XSet *>(actual->held);
    return named_binding(kind, filed(kind, object, actual->s2, cls), cat(m_, {pk_name(kind), ":", actual->s2}));
  }

  // `_prelower_all`: each actual lowered HERE, where it is written, for a template of another module. For `partly`, with
  // which there is none for some dummies, see `bind`.
  V<LNode *> prelower_all(Lowerer *owner, const LNode *tmpl, const LNode *ref, std::string_view label, Partly *partly) {
    OMap<LNode *> made(run_.pool);
    Bindings before(run_.pool);
    S where = cat(m_, {label, "[", ref->s, "]"});
    for (std::size_t index : owner->dummies_of(tmpl)) {
      std::string_view dummy = tmpl->ss[index];
      const LNode *actual = ref->l1[index];
      try {
        Governor held = owner->governor(tmpl, index, before);
        const bool governed = static_cast<bool>(held);
        if (!governed) held.kind = ungoverned(owner, tmpl, dummy, actual);
        else if (partly && held.kind != PK::Object) continue;
        LNode *lowered = prelower(held, owner, actual, where, dummy);
        made.set(dummy, lowered);
        if (!governed) before.set(dummy, owner->adopt(held.kind, lowered));
      } catch (const Wait &waiting) {
        if (!partly) throw;
        partly->add(waiting);
      }
    }
    V<LNode *> out(m_);
    for (const S &dummy : tmpl->ss) {
      LNode **lowered = made.find(dummy);
      out.push_back(lowered ? *lowered : nullptr);
    }
    return out;
  }

  // `_prelower`: one actual, lowered in this module for a template of `owner`'s.
  LNode *prelower(const Governor &held, Lowerer *owner, const LNode *actual, std::string_view label,
                  std::string_view dummy) {
    S where = cat(m_, {label, ": the actual for ", dummy});
    actual = passed_on(held.kind, actual);
    hold_kind(held.kind, actual, where);
    const bool passed = actual->k == A::PreLowered && actual->pk == held.kind;
    // by its own key: templates that hand a type to one another come to an end
    if (held.kind == PK::Type && passed) return const_cast<LNode *>(actual);
    if (held.kind == PK::Value) {
      const Ty *wanted = owner->type(held.type, cat(m_, {where, " governor"}));
      return held_value(value_actual(actual, where), wanted, where);
    }
    if (held.kind == PK::Type) {
      const LNode *n = type_actual(actual, where);
      const S key = cat(m_, {called_, ":", brief(key_of(n, m_), m_)});
      if (LNode **known = type_actuals_.find(key)) return *known;
      LNode *pre = lnode(A::PreLowered, run_.pool);
      pre->pk = PK::Type;
      Peeled p = peel(n, label);
      pre->has_tag = p.tagged;
      pre->tag_cls = p.cls;
      pre->tag_num = p.number;
      pre->unbuilt = run_.pool.make<Unit>(where, m_);
      pre->unbuilt->read = action([this, pre, held = S(label, m_), mode = p.mode] { build_actual(pre, held, mode); });
      pre->c2 = const_cast<LNode *>(p.inner);
      pre->owner = this;
      pre->s3 = reference_name(n);
      pre->h3 = !pre->s3.empty();
      pre->s2 = key;
      type_actuals_.set(key, pre);
      return pre;
    }
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = held.kind;
    switch (held.kind) {
      case PK::ValueSet: {
        const Ty *wanted = owner->type(held.type, cat(m_, {where, " governor"}));
        const Con *element = held_set(actual, wanted, where, dummy);
        pre->vset = const_cast<Con *>(element);
        pre->s2 = passed ? S(actual->s2, m_) : set_key(element, actual);
        return pre;
      }
      case PK::Class: {
        const XClass *cls = class_actual(actual, where);
        pre->held = const_cast<XClass *>(cls);
        pre->s2 = cls->def->identity;
        return pre;
      }
      default: {
        Denoted object = object_actual(held.kind, held.cls, actual, where).held;
        if (object.object) pre->held = object.object;
        else pre->held = object.set;
        pre->s2 = content_of(object);
        return pre;
      }
    }
  }

  // `_built_actual`: `actual` with the type it is, which the lowerer that wrote it builds when it is first asked for: by
  // then the reference it is an actual of is known for the instance it denotes. It counts for itself, and not with what
  // asks first, which may have to wait for something else. It is read once: an instance that it leads to and that has it for
  // an actual too, the first or another one, waits for it.
  const LNode *built_actual(const LNode *actual) {
    if (!actual->unbuilt) return actual;
    LNode *held = const_cast<LNode *>(actual);
    held->ty = asked(held->unbuilt, cat(m_, {held->unbuilt->name, " is defined in terms of itself (X.680 3.8.61)"}))->type;
    held->unbuilt = nullptr;
    return actual;
  }
  // `_build_actual`: the type that `actual` is read, which this module writes, tagged as `mode` says.
  void build_actual(LNode *actual, std::string_view label, int mode) {
    Unit *unit = actual->unbuilt;
    unit->inside = nowhere(instances_made());
    doing(unit, [&] {
      unit->type = type(actual->c2, label);
      if (actual->has_tag) actual->tag_explicit = explicit_(mode, unit->type, actual->c2);
    });
  }

  // `_instance_key`: `Name{actual,...}`, what an instance of a template is, by what its dummies are bound to.
  S instance_key(const LNode *tmpl, const Bindings &bindings) {
    S key = cat(m_, {tmpl->s, "{"});
    for (std::size_t k = 0; k < bindings.size(); ++k) {
      if (k) key += ",";
      key += bindings.val(k)->key;
    }
    key += "}";
    return key;
  }
  // `_endless`
  [[noreturn]] void endless(std::string_view label, std::string_view name) {
    refuse(cat(m_, {label, ": instantiating ", name, " nests ", big_of(kMaxInstanceDepth, m_),
                    " templates deep; a template whose recursive reference changes its own actuals denotes an infinite "
                    "family of types (X.683 9.7)"}));
  }
  // `_lower_instance`: the type an instance of `tmpl` is, one for every reference with the same actuals. It is called by the
  // place of the first that is read, which is a name for messages and no part of what it is: of modules that import from one
  // another, any may be read first. A template that refers to itself with the same actuals is a recursive type, which X.680
  // permits, and one that changes them on the way has no end.
  const Ty *lower_instance(const LNode *tmpl, const Bindings &bindings, std::string_view label) {
    const S key = cat(m_, {node->s, ".", instance_key(tmpl, bindings)});
    if (Ty **built = instances_.find(key)) return *built;
    const int depth = instances_made() + 1;
    Unit *unit = unit_of(instance_units_, key, cat(m_, {tmpl->s, "{...}"}), [&](Unit *of) {
      of->inside = nowhere(depth);
      return action([this, tmpl, held = &bindings, where = S(label, m_)] { lower_instance(tmpl, *held, where); });
    });
    if (!held_up(unit, {}, m_).unit) {
      if (static_cast<const Inside *>(unit->inside)->instances > kMaxInstanceDepth) endless(label, tmpl->s);
      const LNode *body = instance_body(tmpl, bindings);
      entering(unit, [&] {
        instances_.set(key, const_cast<Ty *>(type(body, cat(m_, {label, "[", tmpl->s, "]"}))));
      });
      for (std::size_t k = 0; k < bindings.size(); ++k)  // one that perhaps only an exception names
        if (const LNode *actual = bindings.val(k)->node; actual && actual->unbuilt)
          do_([&] { built_actual(actual); }, [&] { return [this, actual] { built_actual(actual); }; });
    }
    if (Ty **built = instances_.find(key)) return *built;
    return forward(key, &instances_, unit);
  }
  // `_instance_body`: the type an instance of `tmpl` is, as it is written with the actuals for the dummies: the same
  // notation for the same actuals, whose identity `Shared::inside` goes by.
  const LNode *instance_body(const LNode *tmpl, const Bindings &bindings) {
    S key = cat(m_, {node->s, ".", instance_key(tmpl, bindings)});
    if (const LNode *const *read = instance_bodies_.find(key)) return *read;
    const LNode *body = substitute(tmpl->c1->c1, &bindings);
    instance_bodies_.set(key, body);
    return body;
  }

  // `_value_instance`: the value a parameterized reference denotes (X.683 9.2, 9.7), one that maps to a value of `wanted`
  // as one an assignment names does (`value_of`).
  const Val *value_instance(const LNode *ref, std::string_view label, const Ty *wanted = nullptr) {
    Deep deep(run_.depth);
    Instance of = instance(ref, A::ValueAssignment, "a value", label);
    const LNode *tmpl = of.assignment;
    Lowerer *owner = of.owner;
    const S key = instance_key(tmpl, *of.bindings);
    const Unit *unit =
        owner->once(owner->value_units_, key, cat(m_, {"value ", tmpl->s}), "X.683 8.6", true, [&](Unit &made_by) {
          const LNode *body = owner->substitute(tmpl->c1, of.bindings);
          owner->governed_value(made_by, key, body, cat(m_, {label, "[", tmpl->s, "]"}));
        });
    hold_mapping(repr_of(reference(ref), m_), unit->type, wanted, label);
    return unit->value;
  }

  // `_object_instance`: the object or object set a parameterized reference denotes (X.683 9.2, 9.7).
  Denoted object_instance(const LNode *ref, std::string_view label) {
    Instance of = instance(ref, {A::ObjectSetAssignment, A::ObjectAssignment}, "an object or object set", label);
    return of.owner->object_instance_bound(of.assignment, *of.bindings, label);
  }
  Denoted object_instance_bound(const LNode *tmpl, const Bindings &bindings, std::string_view label) {
    const bool single = tmpl->c1->k == A::ObjectAssignment;
    const S name = synthetic(tmpl->s, instance_key(tmpl, bindings));
    if (XObject **read = read_objects_.find(name); read && single) return {*read, nullptr};
    if (XSet **read = read_sets_.find(name); read && !single) return {nullptr, *read};
    Denoted held;
    const Unit *unit = once(object_units_, name, cat(m_, {single ? "object " : "object set ", tmpl->s}),
                            single ? "X.681 11.2" : "X.681 12.2", true, [&](Unit &made_by) {
                              const LNode *body = substitute(tmpl->c1, &bindings);
                              const XClass *cls = class_of(body->s2, label);
                              if (single) made_by.held = object_of(body->c1, cls, tmpl->s, label);
                              else made_by.held = objects_of(body->c1, cls, tmpl->s, label);
                            });
    if (single) read_objects_.set(name, held.object = static_cast<XObject *>(unit->held));
    else read_sets_.set(name, held.set = static_cast<XSet *>(unit->held));
    return held;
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
    if (index->types.has(name) || index->parameterized.has(name))
      refuse(cat(m_, {"the module assigns ", repr_of(name, m_), ", a name the front end reserves"}));
    return name;
  }

  // A parser of `text`, called `source` in what it refuses. The pool keeps it, for what it reads is its own.
  Parser &parser_of(std::string_view text, std::string_view source) {
    struct Held : Obj {
      Held(V<Tok> tokens, std::string_view called, Mem *m) : p(std::move(tokens), called, m, false) {}
      Parser p;
    };
    const S &called = run_.pool.make<KeyText>(source, m_)->text;
    V<char32_t> cps(m_);
    decode_utf8(reinterpret_cast<const unsigned char *>(text.data()), text.size(), cps);
    Lexer lex(cps, called, m_);
    Parser &made = run_.pool.make<Held>(lex.tokens(), called, m_)->p;
    made.user_defined_beside = node != nullptr && node->f2;  // a piece of a module is read as the module was
    return made;
  }
  // `_reparse`: a braced actual read in the production its dummy names (X.683 9.6), an object in braces in the syntax of
  // its class, or what a constraint writes in place and only its type can read: another type, or a REAL's value, range or
  // components. The `scope` of each is what the dummies in it stand for.
  template <class Read>
  std::invoke_result_t<Read, Parser &> reread(std::string_view raw, std::string_view label, std::string_view production,
                                              Read &&read) {
    Parser &parser = parser_of(raw, cat(m_, {label, "<actual>"}));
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
    struct Known {
      Lowerer *in;
      const Scope *scope;
      S unsure;
    } known_there{this, scope, S(m_)};
    V<Node *> settings(m_);
    reread(raw, label, "object", [&](Parser &p) {
      if (!cls.syntax.empty())
        p.known_templates(
            [](void *of, std::string_view name) {
              Known &there = *static_cast<Known *>(of);
              return !(there.scope && dummies(there.scope)->has(name)) && there.in->may_be_template(name, there.unsure);
            },
            &known_there);
      try {
        p.reparse_object(cls, settings);
      } catch (const Syntax &) {
        if (known_there.unsure.empty()) throw;
        throw NotAtHand{{cat(m_, {label, ": ", known_there.unsure,
                                  " is of a module that is not available, which alone says whether the braces after it "
                                  "are its actual parameters (X.683 9.2)"}),
                         S(m_), S(m_)}};
      }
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

  // `_encoded_by` (X.682 11.2): the value after ENCODED BY, which is one of type OBJECT IDENTIFIER, however written.
  bool encoded_by(const LNode *x, std::string_view label, V<S> &arcs) {
    if (!x) return false;
    for (const S &arc : value(x, run_.object_identifier, cat(m_, {label, " ENCODED BY"}))->arcs)
      arcs.push_back(S(arc, m_));
    return true;
  }

  // `_builtin`: a built-in type by its X.680 keyword (Table 1).
  const Ty *builtin(const LNode *x, std::string_view label) {
    int universal = universal_of(x->s);
    if (universal < 0) refuse(cat(m_, {label, ": unknown built-in type ", repr_of(x->s, m_)}));
    spend(static_cast<long long>(x->l1.size() + x->l2.size()));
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
      t->enumeration.own() = std::move(named);
      t->enum_extensible = x->f1 || node->f1;  // or EXTENSIBILITY IMPLIED (X.680 13.4)
      t->has_enum_ext = !added.empty();
      t->enum_extension.own() = std::move(added);
    } else {
      t->numbers.own() = std::move(named);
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
  // automatic tags decided on the list as written (25.3), COMPONENTS OF expanded (25.5). `around` is what the type `x` is
  // written in (`type`). Returns `extensible`, and in `trailing` how many root components come after a second marker.
  bool components(const LNode *x, std::string_view label, const Level *around, V<Comp *> &out,
                  long *trailing = nullptr) {
    const bool automatic = automatic_tags(x->l1, label, x->k), choice = x->k == A::ChoiceType;
    const V<const LNode *> nodes = expanded(x, label, shared_->inside);
    for (const LNode *item : unbracketed(x->l1, m_))
      if (item->k == A::ComponentsOf && item->c1->k != A::TypeRef)  // as what has a name is by its assignment
        later(action([this, held = item->c1, where = S(label, m_), instances = instances_made()] {
          hold_included(held, where, instances);
        }));
    // `_component_entries`
    Items items(m_);
    for (const LNode *item : unbracketed(nodes, m_))
      if (item->k == A::ComponentNode && !items.by_name.emplace(item->s, item).second)
        refuse(cat(m_, {label, ": ", repr_of(item->s, m_), " names two ",
                        choice ? "alternatives (X.680 29.10)" : "components (X.680 25.14)"}));
    // X.680 25.10: automatic tags number the root first, what follows a second marker with it, and the additions after
    // all of it, a bracket's members each on its own, so that a later version's addition gives no component a new tag.
    long root_tag = 0, added_tag = 0, after = 0;
    for (const LNode *n : root_items(nodes, m_)) added_tag += n->k == A::ComponentNode;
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
        {
          // One that COMPONENTS OF brought in is read where it is written.
          Reading reading(*shared_, member->included ? static_cast<const Inside *>(member->inside) : shared_->inside);
          const Level here(x, label, &items, member->s, around);
          c->type = type(p.inner, where, member->included ? static_cast<const Level *>(member->around) : &here);
          c->ex = explicit_(p.mode, c->type, p.inner);
          c->has_default = member->f2;
          if (member->f2) default_of(member->c2, c->type, where, c->def, c->unread);
          c->called = name_given(p.inner);
        }
        c->has_tag = p.tagged;
        if (p.tagged) {
          c->tag = p.number;
          c->tag_class = p.cls;
        }
        c->optional = member->f1;
        c->extension = markers == 1 && (choice || !bracket);
        made.push_back(c);
      }
      if (bracket && !choice) {
        // An addition of its own: one open type to PER and OER, which hold its members as a SEQUENCE (X.691 19.9,
        // X.696 16.5). A CHOICE's is only a way to write them (X.691 23.8 NOTE): each is an alternative.
        Ty *held = run_.pool.make<Ty>(TK::Sequence, m_);
        held->comps.own().assign(made.begin(), made.end());
        held->name = cat(m_, {label, ".group"});
        Comp *g = run_.pool.make<Comp>(m_);
        g->name = cat(m_, {"[[", place, "]]"});
        g->type = held;
        g->extension = true;
        g->optional = true;
        g->has_group = true;
        g->group.assign(made.begin(), made.end());
        out.push_back(g);
      } else {
        out.insert(out.end(), made.begin(), made.end());
      }
      after += markers == 2;
    }
    if (trailing) *trailing = after;
    return markers > 0 || node->f1;
  }

  // `_hold_included`: the type `x`, which COMPONENTS OF includes the components of, held to what a type has to be, which it
  // is itself: its additions and the tags that its components have there are not those that are included (X.680 25.5).
  void hold_included(const LNode *x, std::string_view label, int instances) {
    S where(label, m_);
    if (x->k != A::ParameterizedRef) where += ".(inline)";
    Reading reading(*shared_, nowhere(instances));
    counted([&] { return type(x, where); }, true);
  }

  // The items of the component list `x` as they are written, with those that COMPONENTS OF includes, read `inside` what
  // led to it.
  V<const LNode *> expanded(const LNode *x, std::string_view label, const Inside *inside) {
    V<const LNode *> nodes(x->l1.begin(), x->l1.end(), m_);
    const V<const LNode *> listed = unbracketed(nodes, m_);
    if (std::none_of(listed.begin(), listed.end(), [](const LNode *n) { return n->k == A::ComponentsOf; })) return nodes;
    V<const LNode *> whole(m_);
    components_of(nodes, x->k, label, inside, whole);
    return whole;
  }
  // `_components_of` (X.680 25.5, 27.2): each `COMPONENTS OF Type` replaced by the components the referenced type writes
  // in its extension ROOT -- before the first `...` and after the second, never an addition, a version bracket or a
  // marker -- in order, nested inclusions expanded in the referenced type's own module, and as they are written:
  // automatic tagging of that type is not theirs (25.10 NOTE 3). Type is a SEQUENCE in a SEQUENCE and a SET in a SET. A
  // component another module wrote is lowered there, with its tag resolved by that module's TagDefault, and arrives here
  // pre-lowered; one of this module keeps what it is to be read `inside`, and what is `around` it where it is written: the
  // components included with it, and no others.
  void components_of(const V<const LNode *> &nodes, A of, std::string_view label, const Inside *inside,
                     V<const LNode *> &out) {
    Deep deep(run_.depth);
    const bool sequence = of == A::SequenceType;
    for (const LNode *n : nodes) {
      if (n->k == A::ExtensionGroup) {
        V<const LNode *> held(n->l1.begin(), n->l1.end(), m_), members(m_);
        components_of(held, of, label, inside, members);
        LNode *bracket = copy_node(n, run_.pool);
        bracket->l1.clear();
        for (const LNode *member : members) bracket->l1.push_back(const_cast<LNode *>(member));
        n = bracket;
      }
      if (n->k != A::ComponentsOf) {
        out.push_back(n);
        continue;
      }
      Body body = written_body(n->c1, label, inside ? inside->instances : 0, "a SEQUENCE or SET");
      if (body.node->k != of)
        refuse(cat(m_, {label, ": COMPONENTS OF ", body.name, " needs a ", sequence ? "SEQUENCE" : "SET",
                        " type (X.680 ", sequence ? "25.5" : "27.2", ")"}));
      bool any = !sequence;
      for (const LNode *item : unbracketed(body.node->l1, m_))
        any = any || item->k == A::ComponentNode || item->k == A::ComponentsOf;
      if (!any) refuse(cat(m_, {label, ": COMPONENTS OF ", body.name, " has no component to include (X.680 25.5)"}));
      const Inside *within =
          step(inside, body, body.node, cat(m_, {label, ": COMPONENTS OF ", body.name, " includes itself"}));
      V<const LNode *> spliced(m_);
      const S &where = run_.pool.make<KeyText>(cat(m_, {label, ".", body.name}), m_)->text;
      body.owner->components_of(root_items(body.node->l1, m_), of, where, within, spliced);
      spend(static_cast<long long>(spliced.size()));
      const Items *items = run_.pool.make<Items>(spliced, m_);
      for (const LNode *item : spliced) {
        if (item->k == A::ComponentNode && !item->included) {
          LNode *own = copy_node(item, run_.pool);
          own->included = true;
          own->inside = within;
          own->around = run_.pool.make<Level>(body.node, where, items, item->s, body.around);
          item = own;
        }
        if (item->k == A::ComponentNode && body.owner != this && item->c1->k != A::PreLowered) {
          // one that a third module wrote is lowered already
          Reading reading(*shared_, static_cast<const Inside *>(item->inside));
          item = body.owner->pre_lowered_component(item, where);
        }
        out.push_back(item);
      }
    }
  }

  // What COMPONENTS OF, a selection or an at-notation names, as it is written, the lowerer that reads it, what a refusal
  // calls it, how many instances of parameterized types led to it, and what is around it (`_Body`).
  struct Body {
    const LNode *node;
    Lowerer *owner;
    S name;
    int instances;
    const Level *around = nullptr;
  };
  // `_in_a_choice`: what is around the type of `item`, an alternative of the CHOICE `body`.
  const Level *in_a_choice(const LNode *item, const Body &body) {
    const S &label = run_.pool.make<KeyText>(body.name, m_)->text;
    return run_.pool.make<Level>(body.node, label, body.owner->items_of(body.node, label), item->s, body.around);
  }
  // `_step`: `inside`, and in it `held`, which is the notation of `body` or a part of it, unless it is there.
  const Inside *step(const Inside *inside, const Body &body, const LNode *held, S refusal) {
    for (const Inside *at = inside; at; at = at->before)
      if (at->owner == body.owner && at->held == held) refuse(std::move(refusal));
    return run_.pool.make<Inside>(inside, body.owner, held, body.instances);
  }

  // `_selection` (X.680 30): `alt < Choice`, the type of the alternative as the CHOICE writes it: a tag written on the
  // alternative included, an automatic tag (a transformation of the CHOICE, not of the alternative's type) not; built in
  // the module that wrote it.
  const Ty *selection(const LNode *x, std::string_view label) {
    const Inside *inside = shared_->inside;
    std::pair<const LNode *, Body> found = alternative(x, label, inside ? inside->instances : 0);
    const Body &body = found.second;
    S chosen = cat(m_, {x->s, " < ", body.name});
    Reading reading(*shared_,
                    step(inside, body, found.first, cat(m_, {label, ": ", chosen, " selects itself (X.680 30)"})));
    return body.owner->type(found.first->c1, cat(m_, {label, " (", chosen, ")"}), in_a_choice(found.first, body));
  }
  struct End : Obj {
    explicit End(Body &&held) : body(std::move(held)) {}
    const Body body;
  };
  // The types a reference is being followed through, each as it is written, with the lowerer of what writes it.
  using Seen = std::pmr::set<std::pair<const void *, const void *>>;
  // `_alternative`: the alternative a selection names, as its CHOICE writes it, and that CHOICE.
  std::pair<const LNode *, Body> alternative(const LNode *x, std::string_view label, int instances,
                                             Seen *seen = nullptr) {
    Body body = written_body(x->c1, label, instances, "a CHOICE", seen);
    if (body.node->k != A::ChoiceType)
      refuse(cat(m_, {label, ": ", x->s, " < ", body.name, " needs a CHOICE type (X.680 30.2)"}));
    const Items *items = body.owner->items_of(body.node, label);
    if (const auto found = items->by_name.find(x->s); found != items->by_name.end())
      return {found->second, std::move(body)};
    refuse(cat(m_, {label, ": ", body.name, " has no alternative ", repr_of(x->s, m_), " (X.680 30.2)"}));
  }
  // `_written`: the SEQUENCE, SET or CHOICE that COMPONENTS OF, a selection or an at-notation names, as it is written: an
  // inline type, or what a reference leads to, whatever kind it is of (X.680 14, 16.3): the name of a type of this module
  // or of one it imports, an instance of a parameterized type (X.683 9.2), a type given for a dummy, the type of a field
  // (X.681 14, 15) and that of an alternative. A tag and a constraint are not the body's. `name` is the last of the
  // references gone through, which are `seen`, and `instances` how many of parameterized types led here. With `field` a
  // field of a class, `CLASS.&field`, is what is looked for, and not the type it has. Each definition keeps what it leads
  // to (`ends_`), so that of n uses of a chain of n definitions one alone goes along it.
  Body written_body(const LNode *x, std::string_view label, int instances, const char *what, Seen *seen = nullptr,
                    std::string_view name = {}, bool field = false) {
    Deep deep(run_.depth);
    Seen own(m_);
    if (!seen) seen = &own;
    struct Passed {
      Lowerer *owner;
      const LNode *held;
      int instances;
    };
    V<Passed> passed(m_);
    Led led{S(name, m_), x, this, instances, nullptr};
    Body end{nullptr, nullptr, S(m_), 0, nullptr};
    S named(m_);  // what a reference behind the last one that is passed is called, if there is one
    while (true) {
      const LNode *at = beneath(led.body, &run_.pool);
      while (at && at->k == A::PreLowered && at->c2) {
        led.owner = static_cast<Lowerer *>(at->owner);
        at = beneath(at->c2, &run_.pool);
      }
      Lowerer *by = led.owner;
      if (at && (at->k == A::SequenceType || at->k == A::SetType || at->k == A::ChoiceType)) {
        end = Body{at, by, S(led.name.empty() ? std::string_view("(inline)") : led.name, m_), led.instances, led.around};
        break;
      }
      if (field && at && at->k == A::OpenTypeNode && at->h2 && by->class_named(at->s2)) {
        end = Body{at, by, S(led.name, m_), led.instances, nullptr};
        break;
      }
      Led to = by->led_to(at, label, led.instances, what, *seen);
      if (!to.body) {  // a builtin type, or an open one
        named = to.name;
        if (named.empty() && led.name.empty()) refuse(cat(m_, {label, ": ", what, " type is needed here"}));
        end = Body{at, by, S(named.empty() ? led.name : named, m_), led.instances, nullptr};
        break;
      }
      led = std::move(to);
      const auto &ends = field ? led.owner->field_ends_ : led.owner->ends_;
      if (const auto known = ends.find(led.body);
          known != ends.end() && led.instances + known->second->instances <= kMaxInstanceDepth) {
        const Body &kept = *known->second;
        named = kept.name.empty() ? led.name : kept.name;
        end = Body{kept.node, kept.owner, S(named, m_), led.instances + kept.instances, kept.around};
        break;
      }
      if (!seen->emplace(led.owner, led.body).second)
        refuse(cat(m_, {label, ": ", led.name, " is defined only as a reference to itself, so it is not ", what, " type"}));
      passed.push_back({led.owner, led.body, led.instances});
    }
    for (auto each = passed.rbegin(); each != passed.rend(); ++each) {
      seen->erase({each->owner, each->held});
      auto &ends = field ? each->owner->field_ends_ : each->owner->ends_;
      Body kept{end.node, end.owner, S(named, m_), end.instances - each->instances, end.around};
      ends.insert_or_assign(each->held, &run_.pool.make<End>(std::move(kept))->body);
      named = end.name;
    }
    return end;
  }
  // `_led_to`: the definition that `x`, a type this module writes, leads to: what it is called, the type as it is written
  // there (none for an open type), the lowerer that reads it, how many instances led there and what is around it. No name
  // for a type that leads to none.
  struct Led {
    S name;
    const LNode *body;
    Lowerer *owner;
    int instances;
    const Level *around;
  };
  Led led_to(const LNode *x, std::string_view label, int instances, const char *what, Seen &seen) {
    if (x && x->k == A::TypeRef) {
      if (const LNode *const *own = x->h2 ? nullptr : index->types.find(x->s))
        return Led{S(x->s, m_), *own, this, instances, nullptr};
      S asked = reference(x);
      Found found = elsewhere(asked, A::TypeAssignment);
      if (!found.first)
        unknown(asked, label, cat(m_, {label, ": ", what, " type is needed here, and no type ", asked, " is visible"}));
      return Led{S(x->s, m_), found.first->c1, found.second, instances, nullptr};
    }
    if (x && x->k == A::ParameterizedRef) {
      if (instances >= kMaxInstanceDepth) endless(label, x->s);
      Instance of = instance(x, A::TypeAssignment, "a type", label);
      const LNode *body = of.owner->instance_body(of.assignment, *of.bindings);
      return Led{cat(m_, {reference(x), "{...}"}), body, of.owner, instances + 1, nullptr};
    }
    if (x && (x->k == A::ObjectFieldRef || (x->k == A::OpenTypeNode && x->h3))) {
      const LNode *held = x->k == A::ObjectFieldRef ? x->c1 : nullptr;  // an instance of a parameterized object or set
      if (held && instances >= kMaxInstanceDepth) endless(label, held->s);
      S called = held ? cat(m_, {reference(held), "{...}"}) : S(x->k == A::ObjectFieldRef ? x->s : x->s2, m_);
      if (x->k == A::OpenTypeNode) called += cat(m_, {".", x->s3});
      else for (const S &field : x->ss) called += cat(m_, {".", field});
      const auto [body, owner] = written_as(x, label);
      return Led{std::move(called), body, owner, instances + (held != nullptr), nullptr};
    }
    if (x && x->k == A::SelectionType) {
      std::pair<const LNode *, Body> found = alternative(x, label, instances, &seen);
      const Body &held = found.second;
      return Led{cat(m_, {x->s, " < ", held.name}), found.first->c1, held.owner, held.instances,
                 in_a_choice(found.first, held)};
    }
    return Led{S(m_), nullptr, this, instances, nullptr};
  }

  // `_pre_lowered_component`: a component this module wrote, lowered here for a list another module includes it in, its
  // DEFAULT too: a value, or the reading of one that had to wait (`default_of`).
  const LNode *pre_lowered_component(const LNode *item, std::string_view label) {
    S where = cat(m_, {label, ".", item->s});
    Peeled p = peel(item->c1, where);
    const Ty *built = type(p.inner, where, static_cast<const Level *>(item->around));
    LNode *pre = lnode(A::PreLowered, run_.pool);
    pre->pk = PK::Type;
    pre->ty = const_cast<Ty *>(built);
    pre->c2 = const_cast<LNode *>(p.inner);
    pre->owner = this;
    pre->s2 = cat(m_, {node->s, ":", where});
    pre->f1 = is_dummy(item->c1);
    if (p.tagged) {
      pre->has_tag = true;
      pre->tag_cls = p.cls;
      pre->tag_num = p.number;
      pre->tag_explicit = explicit_(p.mode, built, p.inner);
    }
    LNode *out = copy_node(item, run_.pool);
    if (item->f2) {
      const Val *v = nullptr;
      const Unit *unread = nullptr;
      default_of(item->c2, built, where, v, unread);
      LNode *d = lnode(A::PreLowered, run_.pool);
      d->pk = PK::Value;
      d->f1 = true;
      d->val = const_cast<Val *>(v);
      d->held = const_cast<Unit *>(unread);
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
    checked_last(shared_->decided_early, std::pair(const_cast<Ty *>(built), decided));
    return decided;
  }
  // The module-level `_needs_explicit_tag`, over a type built.
  bool needs_explicit_tag_built(const Ty *built) {
    for (Way way; way.on(built);) {
      if (!built->tags.empty()) return false;
      if (built->k != TK::Forward) break;
      built = resolved(built, m_);
    }
    return built->k == TK::Choice || built->k == TK::OpenType;
  }
  // `_built_choice_or_open`: whether `built` is a CHOICE or an open type, through any chain of references: one still being
  // built is answered by the lowerer building it.
  bool built_choice_or_open(const Ty *built, const V<SeenKey> &seen) {
    for (Way way; way.on(built);) {
      if (!built->tags.empty()) return false;  // it has a tag that an IMPLICIT one can replace
      if (built->k != TK::Forward) return built->k == TK::Choice || built->k == TK::OpenType;
      if (built->unit && built->unit->of) built = built->unit->of;  // a constraint leaves its type what it is
      else if (ready(built)) built = resolved(built, m_);
      else return built->lowerer && static_cast<Lowerer *>(built->lowerer)->forward_choice_or_open(built, seen);
    }
    return false;
  }
  // `_forward_choice_or_open`: whether the type or instance this lowerer is still building under the name of `fwd` is a
  // CHOICE or an open type, read from its definition.
  bool forward_choice_or_open(const Ty *fwd, const V<SeenKey> &seen) {
    const ReadsAs at = notation_of(fwd, seen, false);
    if (at.built) return built_choice_or_open(at.built, at.seen);
    return at.written && (at.written->k == A::ChoiceType || at.written->k == A::OpenTypeNode);
  }
  static bool passed(const V<SeenKey> &seen, const SeenKey &key) {
    return std::any_of(seen.begin(), seen.end(), [&](const SeenKey &s) {
      return s.owner == key.owner && s.name == key.name && s.node == key.node && s.made == key.made;
    });
  }
  // What `reads_as` answers: a type as it is written or as it was built, neither for one that has no end; the lowerer that
  // reads what is in it, and what was passed through.
  struct ReadsAs {
    const LNode *written;
    const Ty *built;
    Lowerer *owner;
    V<SeenKey> seen;
  };
  // `_notation_of`: `reads_as` of the type or instance this lowerer is to build under the name of `fwd`.
  ReadsAs notation_of(const Ty *fwd, const V<SeenKey> &seen, bool body) {
    // Of an instance that is still to be found, the type of a value, or one of a class's field or of an object's, it is with
    // the reference.
    const LNode *definition = fwd->definition;
    const SeenKey key{definition ? static_cast<const void *>(fwd->registry) : this, fwd->target};
    V<SeenKey> next(seen.begin(), seen.end(), m_);
    if (passed(seen, key)) return ReadsAs{nullptr, nullptr, this, std::move(next)};  // refused when the module completes
    if (definition) {
    } else if (fwd->registry == &instances_) {
      if (const LNode *const *b = instance_bodies_.find(fwd->target)) definition = *b;
    } else if (const LNode *const *a = index->types.find(fwd->target)) {
      definition = *a;
    }
    next.push_back(key);
    return counted([&] { return reads_as(definition, std::move(next), body); }, true);
  }
  // `_reads_as`: what the syntax `x` denotes in this module, read without building anything: the type at the end of its
  // references as it is written, or as it was built where it is already; none for one that has no end, or is refused where
  // the reference itself is lowered. It follows what `type` builds from it: a constraint is looked through, a name is
  // followed to its definition, a selection to its alternative, and a reference with actual parameters to the instance it
  // was found to be, or to what its actuals that tell a type make of its template (`partly_bound`). With `body` it looks
  // through a tag too and takes no type that was built, as `written_body` does. Every constraint it looks through is added
  // to `constraints`.
  ReadsAs reads_as(const LNode *x, V<SeenKey> seen, bool body, V<const LNode *> *constraints = nullptr) {
    Deep deep(run_.depth);
    auto ends_at = [&](const LNode *written, const Ty *built, Lowerer *owner) {
      return ReadsAs{written, built, owner, std::move(seen)};
    };
    auto end = [&] { return ends_at(nullptr, nullptr, this); };
    // The type `node` of `owner`'s module, once; no end where it was passed through before.
    auto leads_to = [&](const LNode *node, Lowerer *owner) {
      if (!node || passed(seen, SeenKey{owner, {}, node})) return end();
      seen.push_back(SeenKey{owner, {}, node});
      return owner->reads_as(node, std::move(seen), body, constraints);
    };
    for (;;) {
      if (!x) return end();
      if (constraints && x->k == A::Constrained) constraints->insert(constraints->end(), x->l1.begin(), x->l1.end());
      if (x->k == A::Constrained || x->k == A::DummyType || x->k == A::Prefixed || (body && x->k == A::Tagged)) {
        x = x->c1;
      } else if (x->k == A::OpenTypeNode || x->k == A::ObjectFieldRef) {
        std::pair<const LNode *, Lowerer *> home{nullptr, nullptr};
        try {
          home = written_as(x, "X.680 31.2.7");
        } catch (const SemErr &) {
          return end();  // refused where the reference itself is lowered
        }
        if (!home.first) return ends_at(lnode(A::OpenTypeNode, run_.pool), nullptr, home.second);
        return leads_to(home.first, home.second);
      } else if (x->k == A::PreLowered) {
        if (x->pk != PK::Type || (x->has_tag && !body)) return end();  // a tagged actual is tagged
        if (!body && !x->unbuilt) return ends_at(nullptr, x->ty, this);
        if (!x->c2) return end();
        return static_cast<Lowerer *>(x->owner)->reads_as(x->c2, std::move(seen), body, constraints);
      } else if (is_reference(x)) {
        const bool own = !(x->k == A::TypeRef && x->h2);
        if (Ty **t = own && !body ? types->find(x->s) : nullptr) return ends_at(nullptr, *t, this);
        if (!own || !index->types.has(x->s)) {
          if (!body) return ends_at(nullptr, own ? imported_type(x->s) : named_type(x), this);
          Found found = elsewhere(reference(x), A::TypeAssignment);
          return leads_to(found.first ? found.first->c1 : nullptr, found.second);
        }
        if (passed(seen, SeenKey{this, x->s})) return end();
        seen.push_back(SeenKey{this, x->s});
        x = *index->types.find(x->s);
      } else if (x->k == A::ParameterizedRef) {
        if (auto found = known_instances_.find(x); found != known_instances_.end()) {
          const Instance of = found->second;
          return leads_to(of.owner->instance_body(of.assignment, *of.bindings), of.owner);
        }
        // Its body is made anew each time, so one that changes its actuals ends by a bound.
        if (std::count_if(seen.begin(), seen.end(), [](const SeenKey &key) { return key.made; }) >= kMaxInstanceDepth) return end();
        const Outlined of = partly_bound(x);
        if (!of.type) return end();
        const SeenKey key{of.owner, run_.pool.make<KeyText>(of.key, m_)->text, nullptr, true};
        if (passed(seen, key)) return end();
        seen.push_back(key);
        ReadsAs told = of.owner->reads_as(of.type, std::move(seen), body, constraints);
        if (of.waits.unit && !told.written && !told.built) throw Wait{of.waits.unit, S(of.waits.problem, m_)};
        return told;
      } else if (x->k == A::SelectionType) {
        ReadsAs choice = reads_as(x->c1, V<SeenKey>(seen.begin(), seen.end(), m_), true);
        if (!choice.written || choice.written->k != A::ChoiceType) return end();
        const Items *items = choice.owner->items_of(choice.written, x->s);
        const auto found = items->by_name.find(x->s);
        return found == items->by_name.end() ? end() : leads_to(found->second->c1, choice.owner);
      } else {
        return ends_at(x, nullptr, this);  // a tagged type, SEQUENCE, SET, their OFs and every builtin
      }
    }
  }
  // `_written_as`: the type a reference to a field denotes, as it is written in the class or in the object that gives it,
  // and the lowerer that reads it there; no type for an open type (X.681 14, 15). `what` says where a refusal is.
  std::pair<const LNode *, Lowerer *> written_as(const LNode *x, std::string_view what) {
    if (x->k == A::OpenTypeNode) {
      if (!x->h2) return {nullptr, this};
      if (const XClass *cls = class_named(x->s2)) {
        Reached reached = reached_field(cls, x->s3, what);
        return {reached.field->c1, reached.cls->def->home};
      }
      LNode *from = lnode(A::ObjectFieldRef, run_.pool);
      from->s = x->s2;
      for (std::string_view link : links_of(x->s3, m_)) from->ss.push_back(S(link, m_));
      x = from;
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
      f->definition = built->definition;
      f->unit = built->unit;
      f->narrowed = built->narrowed;  // the two name one type
      f->tags = std::move(tags);
      checked_last(shared_->forwards, f);
      return f;
    }
    Ty *tagged = copy_ty(built, run_.pool);
    tagged->tags = std::move(tags);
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

  // `_default`: the DEFAULT `x` of a component of the type `built`: its value, `held`, or, where it needs what is still being
  // read, the reading of it, `unread`.
  void default_of(const LNode *x, const Ty *built, std::string_view label, const Val *&held, const Unit *&unread) {
    if (x->k == A::PreLowered && x->pk == PK::Value && x->f1) {  // which another module has read, or is to
      held = x->val;
      unread = static_cast<const Unit *>(x->held);
      return;
    }
    Unit first(label, m_);
    first.inside = shared_->inside;
    first.part_of = shared_->count;
    try {
      doing(&first, [&] { held = default_value(x, built, label); });
      return;
    } catch (const Wait &) {
    }
    held = nullptr;
    Unit *unit = kept(first);
    unit->lowerer = this;
    unit->itself = cat(m_, {label, ": the DEFAULT is defined in terms of itself (X.680 3.8.61)"});
    put_off(unit, [this, unit, x, built] { unit->value = default_value(x, built, unit->name); });
    unread = unit;
  }
  const Val *default_value(const LNode *x, const Ty *built, std::string_view label) {
    const Val *made = value(x, built, label);
    hold_defaults_in(built, made);
    return made;
  }
  // `_hold_defaults_in`: the DEFAULT of each component there that `v`, one of the type `built`, has components of: one it
  // leaves out has that value (X.680 25.12), and one it gives is held against it wherever a DEFAULT is not to be written
  // (X.690 11.5). So no DEFAULT is a part of its own value, which would have no end.
  void hold_defaults_in(const Ty *built, const Val *v) {
    V<std::pair<const Ty *, const Val *>> parts(m_);
    parts.emplace_back(built, v);
    while (!parts.empty()) {
      const auto [of, has] = parts.back();
      parts.pop_back();
      const Ty *kind = there(of);
      if (!misfit(kind, has, m_).empty()) continue;  // a value of another definition, named here, which `finish` refuses
      if (kind->k == TK::SequenceOf || kind->k == TK::SetOf) {
        for (const Val *item : has->items) parts.emplace_back(kind->element, item);
      } else if (kind->k == TK::Choice) {
        if (const Comp *alt = parts_of(kind, run_.pool).named(has->items[0]->s)) parts.emplace_back(alt->type, has->items[1]);
      } else if (kind->k == TK::Sequence || kind->k == TK::Set) {
        const Parts &told = parts_of(kind, run_.pool);
        if (!told.sought)
          for (std::size_t k = told.flat.size(); k-- > 0;)
            if (told.flat[k].c->unread) told.unread.push_back(told.flat[k].c);
        told.sought = true;
        for (; !told.unread.empty(); told.unread.pop_back()) default_there(told.unread.back());  // one that waits stays
        V<std::pair<std::size_t, std::size_t>> named(m_);  // where each component given is in the type, and in the value
        for (std::size_t k = 0; k < has->keys.size(); ++k)
          if (const auto found = told.at.find(has->keys[k]); found != told.at.end()) named.emplace_back(found->second, k);
        std::sort(named.begin(), named.end());
        for (const auto &[at, k] : named) parts.emplace_back(told.flat[at].c->type, has->items[k]);
      }
    }
  }

  // `value`: a parsed value as the object the encoder model expects, one `built` has.
  const Val *value(const LNode *x, const Ty *built, std::string_view label) {
    Deep deep(run_.depth);
    built = written_by(built, x, label);
    const Val *v = value_as(x, built, label);
    spend(weight_of(v));
    S problem = misfit(built, v, m_);
    if (!problem.empty()) refuse(cat(m_, {label, ": ", problem}));
    return v;
  }
  // `_written_by`: the type `built` names, for its value `x` to be read by. A constraint on it that is still to be read says
  // nothing of how its values are written, but of a BIT STRING's bits and of a REAL's base (X.680 22.7, 21.8); nor do the
  // numbers that an INTEGER gives names, but of one of those names.
  const Ty *written_by(const Ty *built, const LNode *x, std::string_view label) {
    const Ty *kind = defined(built, m_);
    if (kind && kind->k == TK::Primitive && (kind->universal == 3 || kind->universal == 9)) kind = as_far(built, m_);
    if (!kind || kind->k != TK::Forward) return kind;
    Lowerer *lowerer = static_cast<Lowerer *>(kind->lowerer);
    if (lowerer && !kind->narrowed) {
      const LNode *at = lowerer->notation_of(kind, V<SeenKey>(m_), true).written;
      const S *called = x && x->k == A::RefValue ? &x->s : nullptr;
      if (at && at->k == A::Builtin && at->s == "INTEGER" &&
          (!called || std::none_of(at->l1.begin(), at->l1.end(), [&](const LNode *item) { return item->s == *called; })))
        return run_.integer;
    }
    wait(kind, needed(label, kind->name));
  }
  // `_value`: `built` is what `written_by` or `known` answers.
  const Val *value_as(const LNode *x, const Ty *built, std::string_view label) {
    if (x && x->k == A::PreLowered) {
      if (x->pk != PK::Value)
        refuse(cat(m_, {label, ": a ", pk_name(x->pk), " actual is used where a value is required"}));
      return mapped(x, "the actual", built, label);
    }
    if (x && x->k == A::ParameterizedRef) return value_instance(x, label, built);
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
    if (x && x->k == A::RefValue)
      return x->c1 && !item_value(x->s, built) ? mapped(x->c1, cat(m_, {"dummy ", x->s}), built, label)
                                               : named_value(x->s, built, label);
    if (x && x->k == A::ChoiceValue) return choice_value(x, built, label);
    if (x && x->k == A::OpenTypeValue) return open_type_value(x, built, label);
    if (x && x->k == A::FieldValue) return field_value(x, built, label);
    if (x && x->k == A::ContainingValue)
      refuse(cat(m_, {label, ": a CONTAINING value is what an encoding of the value in it holds, which depends on the "
                             "rules in use (X.680 22.9, 23.3), and this compiler does not write one"}));
    refuse(cat(m_, {label, ": unsupported value ", py_type_name(x)}));
  }
  // `_mapped`: the value an actual parameter is, read where the instance is written (X.683 9.8): one of the type that
  // governs its dummy, which maps to one of the type `wanted` where the dummy stands. An object is none.
  const Val *mapped(const LNode *held, std::string_view what, const Ty *wanted, std::string_view label) {
    if (held->pk != PK::Value)
      refuse(cat(m_, {label, ": ", what, " stands for a ", pk_name(held->pk), ", not a value (X.683 9.6)"}));
    hold_mapping(what, held->gov, wanted, label);
    return held->val;
  }
  // `_hold_mapping`: X.680 C.6.1: `what`, a value of `governor`, is written where a value of `wanted` is asked for.
  void hold_mapping(std::string_view what, const Ty *governor, const Ty *wanted, std::string_view label) {
    if (!governor || !wanted) return;
    do_([&] { mapping_held(what, governor, wanted, label); }, [&] {
      return [this, governor, wanted, said = S(what, m_), where = S(label, m_)] {
        mapping_held(said, governor, wanted, where);
      };
    });
  }
  void mapping_held(std::string_view what, const Ty *governor, const Ty *wanted, std::string_view label) {
    for (const Ty *each : {governor, wanted})
      if (const Ty *kind = defined(each, m_); kind->k == TK::Forward) wait(kind, needed(label, kind->name));
    hold_alike(governor, wanted, cat(m_, {label, ": ", what, " is a value of ", defined(governor, m_)->name,
                                          ", which is none of ", defined(wanted, m_)->name}), "C.6.1");
  }
  // `_hold_alike`: hold that the values of the type `one` are values of `other`'s, which `said` denies by `clause`: at once as
  // far as the two are different types, and of two with types in them once those are all read.
  void hold_alike(const Ty *one, const Ty *other, std::string_view said, const char *clause) {
    const Ty *mine = defined(one, m_);
    if (!maps_to(one, other, run_))
      refuse(two_definitions(said, item_apart(mine, defined(other, m_), run_.pool).value_or(""), clause, m_));
    if (mine->k != TK::Primitive)
      checked_last(shared_->to_be_alike, Shared::Alike{one, other, &run_.pool.make<KeyText>(said, m_)->text, clause});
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
    const Comp *alt = parts_of(built, run_.pool).named(x->s);
    if (!alt) refuse(cat(m_, {label, ": ", repr_of(x->s, m_), " is not an alternative of ", built->name}));
    Val *pair = mkval(VK::Tuple);
    Val *name = mkval(VK::Str);
    name->s = x->s;
    pair->items.push_back(name);
    pair->items.push_back(const_cast<Val *>(value(x->c1, alt->type, cat(m_, {label, ".", x->s}))));
    return pair;
  }
  // `_open_type_value` (X.681 14.6): `Type : Value`, the complete encoding of the value.
  const Val *open_type_value(const LNode *x, const Ty *built, std::string_view label) {
    if (built && built->k != TK::OpenType && built->k != TK::Forward)
      refuse(cat(m_, {label, ": `Type : Value` is a value of an open type, not of ", built->name, " (X.681 14.6)"}));
    const Ty *contained = type(x->c1, cat(m_, {label, " (open type value)"}));
    const Val *v = value(x->c2, contained, label);
    hold_defaults_in(contained, v);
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
    bool strings = count && std::all_of(x->l1.begin(), x->l1.end(), in_a_string);
    for (std::size_t k = 0; strings && k < count; ++k) {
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
    const Numbers &named = numbers_of(built, run_.pool);
    for (const LNode *v : x->l1) {
      const auto found = named.named.find(v->s);
      const S *number = found == named.named.end() ? nullptr : found->second;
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
    const Parts &parts = parts_of(built, run_.pool);
    const V<Flat> &comps = parts.flat;
    spend(static_cast<long long>(comps.size()));
    Val *out = mkval(VK::Dict);
    V<char> given(comps.size(), '\0', m_);
    std::size_t last = 0;
    for (const LNode *named : x->l3) {
      const auto at = parts.at.find(named->s);
      if (at == parts.at.end()) refuse(cat(m_, {label, ": ", built->name, " has no component ", repr_of(named->s, m_)}));
      if (given[at->second]) refuse(cat(m_, {label, ": component ", repr_of(named->s, m_), " is given twice"}));
      if (built->k == TK::Sequence && at->second < last)
        refuse(cat(m_, {label, ": ", repr_of(named->s, m_), " is out of the SEQUENCE's order (X.680 25.18)"}));
      last = at->second;
      given[last] = 1;
      const Val *v = value(named->c1, comps[last].c->type, cat(m_, {label, ".", named->s}));
      out->keys.push_back(S(named->s, m_));
      out->items.push_back(const_cast<Val *>(v));
    }
    S missing(m_);
    for (std::size_t k = 0; k < comps.size(); ++k) {
      const Flat &f = comps[k];
      if (given[k] || f.optional || f.c->has_default || f.extension) continue;
      if (!missing.empty()) missing += ", ";
      missing += f.c->name;
    }
    if (!missing.empty()) refuse(cat(m_, {label, ": ", built->name, " value lacks ", missing}));
    do_([&] { hold_additions(built, out, label); },
        [&] { return [this, built, out, where = S(label, m_)] { hold_additions(built, out, where); }; });
    return out;
  }
  // Which additions a value has (X.680 25.13, 25.15), which can need the DEFAULT of one.
  void hold_additions(const Ty *built, const Val *v, std::string_view label) {
    S violation = additions_violation(built, v, run_);
    if (!violation.empty()) refuse(cat(m_, {label, ": ", violation}));
  }

  // `_value_named`: the value assignment a reference names, with the lowerer of the module that makes it.
  Found value_named(std::string_view name) {
    if (const LNode *a = index->assigned(name, A::ValueAssignment)) return {a, this};
    return elsewhere(name, A::ValueAssignment);
  }

  // `_assigned_value`: the type a value assignment of this module gives its value, and that value. One that needs itself is
  // refused. What is wrong with it is said of it, whatever it is needed for.
  const Unit *assigned_value(const LNode *a) {
    return once(value_units_, a->s, cat(m_, {"value ", repr_of(a->s, m_)}), "X.680 16.2", false,
                [&](Unit &made_by) { governed_value(made_by, a->s, a, a->s); });
  }
  // `_governed_value`: what the assignment `a` gives, a value by its name or an instance's by its `key`: the type written
  // there, and the value read against that type (X.680 16.2), by the names of this module.
  void governed_value(Unit &made_by, std::string_view key, const LNode *a, std::string_view label) {
    const Ty *governor = governing(key, a->c1, label);
    made_by.value = value(a->c2, governor, label);
    made_by.type = governor;
  }
  // `_governing`: the type `x` of the value `key`, one of its own: the value can be known before all of that is, as where it
  // is an end of a range in it.
  const Ty *governing(std::string_view key, const LNode *x, std::string_view label) {
    if (Ty **built = governors_.find(key)) return *built;
    const int depth = instances_made();
    Unit *unit = unit_of(governor_units_, key, label, [&](Unit *of) {
      of->inside = nowhere(depth);
      return action([this, x, of, called = S(key, m_)] { governing(called, x, of->name); });
    });
    if (!held_up(unit, {}, m_).unit)
      entering(unit, [&] { governors_.set(key, const_cast<Ty *>(type(x, label))); });
    if (Ty **built = governors_.find(key)) return *built;
    return forward(key, &governors_, unit, x);
  }
  // `_value_of`: the value of `found`, an assignment `value_named` found. It is not read against the type that names it,
  // `wanted`, which has to be one its values map to (X.680 C.6.1).
  const Val *value_of(const Found &found, std::string_view label, const Ty *wanted = nullptr) {
    const Unit *made = found.second->assigned_value(found.first);
    hold_mapping(repr_of(found.first->s, m_), made->type, wanted, label);
    return made->value;
  }

  // `_item_value`: the number `built` gives an identifier -- an ENUMERATED's item or an INTEGER's named number; nullptr
  // where it gives it none. A BIT STRING's bits are named in braces, and nowhere else (X.680 22.9).
  const S *item_value(std::string_view name, const Ty *built) {
    if (!built || built->k != TK::Primitive || built->universal == 3) return nullptr;
    const Numbers &named = numbers_of(built, run_.pool);
    const auto found = named.named.find(name);
    return found == named.named.end() ? nullptr : found->second;
  }

  // `_named_value`: a bare identifier as a value, one the type names or a valuereference.
  const Val *named_value(std::string_view name, const Ty *built, std::string_view label,
                         std::string_view what = {}) {
    if (const S *n = item_value(name, built)) {
      Val *v = mkval(VK::Int);
      v->s = *n;
      return v;
    }
    Found found = value_named(name);
    if (found.first) return value_of(found, label, built);
    unknown(name, label,
            cat(m_, {label, ": ", what, what.empty() ? "" : " ", repr_of(name, m_), what.empty() ? " is" : ", which is",
                     " neither an enumeration item of ", ty_name(built, m_),
                     " nor a value assigned in this module or one it imports"}));
  }

  // --- imported modules: a LoweredModule's attributes, or a sibling's, live -----------------------------------------

  bool types_has(ModRef *mr, std::string_view name) {
    return mr->lowered ? mr->lowered->types->has(name) : mr->sibling->index->types.has(name);
  }
  // `module.types[name]`; a sibling builds it, its refusal its own (`SiblingRefused`).
  const Ty *types_get(ModRef *mr, std::string_view name) {
    if (mr->lowered) {
      Ty **t = mr->lowered->types->find(name);
      return t ? *t : nullptr;
    }
    try {
      return mr->sibling->type_by_name(name);
    } catch (const NotAtHand &e) {  // which its own module is refused for
      sibling_refused(mr->sibling, e.message);
    }
  }
  static Index *mod_index(const ModRef *mr) { return mr->lowered ? mr->lowered->index : mr->sibling->index; }
  static Env *mod_imports(const ModRef *mr) { return mr->lowered ? mr->lowered->imports : mr->sibling->imported; }

  // --- `_substitute`: every dummy reference replaced by what its binding denotes (X.683 9.7) -------------------------

  const LNode *substitute(const LNode *x, const Bindings *b) {
    if (!x || x->k == A::Name || x->k == A::PreLowered || x->k == A::Constraint) return x;
    auto within = [&](const LNode *y) { return const_cast<LNode *>(substitute(y, b)); };
    if (x->k == A::TypeRef) {
      const Binding *bound = x->h2 ? nullptr : b->get(x->s);
      if (!bound) return x;
      LNode *dummy = lnode(A::DummyType, run_.pool);  // no tag written on it is IMPLICIT (X.680 31.2.9)
      dummy->c1 = const_cast<LNode *>(as_type(bound, x->s));
      return dummy;
    }
    if (x->k == A::RefValue || (x->k == A::OidArc && !x->hn && !x->c2)) {
      // A name the type has for an item, a number or a bit, or X.660 for an arc, is that still (X.683 8.4 NOTE), so the
      // name stays with what it stands for elsewhere.
      const Binding *bound = b->get(x->s);
      if (!bound) return x;
      LNode *named = copy_node(x, run_.pool);
      named->c1 = as_named(bound);
      return named;
    }
    if ((x->k == A::BracedActual || x->k == A::UserConstraint) && x->scope) return x;
    LNode *y = copy_node(x, run_.pool);
    switch (x->k) {
      case A::Prefixed:  // the instruction before the type
        y->c2 = within(x->c2);
        y->c1 = within(x->c1);
        return y;
      case A::JerInstruction:
        for (LNode *&change : y->l1) change = within(change);
        if (key_of(y, m_) != key_of(x, m_))
          refuse(cat(m_, {"a JER ", x->s, " names a dummy, and a value in an encoding instruction is one that its module "
                                          "defines or imports (X.697 9.5)"}));
        return x;
      case A::BracedActual:  // text, read where what it is for is known, and the dummies it names with it
      case A::UserConstraint:
        y->scope = named_in(x->s, b);
        return y;
      case A::ParameterizedRef:
        if (const Binding *bound = x->h2 ? nullptr : b->get(x->s)) with_its_own_actuals(bound, x->s);
        for (LNode *&a : y->l1) a = const_cast<LNode *>(substitute_actual(a, b));
        return y;
      case A::FieldValue:
      case A::ObjectFieldRef:  // `obj.&field` (X.681 15)
        if (!x->c1) y->s = renamed(x->s, b, {PK::Object, PK::ObjectSet});
        y->c1 = within(x->c1);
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
        y->c1 = within(x->c1);
        return y;
      case A::OpenTypeNode:
        if (x->h2) y->s2 = renamed(x->s2, b, {PK::Class, PK::ObjectSet});
        y->c1 = within(x->c1);
        return y;
      case A::InstanceOf:
        y->s = renamed(x->s, b, {PK::Class});
        y->c1 = within(x->c1);
        return y;
      case A::Constrained:
        y->c1 = within(x->c1);
        for (LNode *&c : y->l1) c = const_cast<LNode *>(substitute_constraint(c, b));
        return y;
      case A::ObjectSetAssignment:
      case A::ObjectAssignment:
        y->s2 = renamed(x->s2, b, {PK::Class});
        y->c1 = const_cast<LNode *>(substitute_element(x->c1, b));
        return y;
      case A::FieldSetting:
        y->c1 = const_cast<LNode *>(substitute_setting(x->c1, b));
        return y;
      case A::ClassField: {
        const Binding *governor = x->h3 ? b->get(x->s3) : nullptr;
        if (governor && governor->kind != PK::Class) {  // a type in capitals (`made`)
          x = of_a_type(x);
          y = copy_node(x, run_.pool);
        }
        y->c1 = within(x->c1);
        if (x->h3) y->s3 = renamed(x->s3, b, {PK::Class});
        y->c2 = const_cast<LNode *>(substitute_setting(x->c2, b));
        return y;
      }
      default:  // a tuple, or any other dataclass: every node and list field
        y->c1 = within(x->c1);
        y->c2 = within(x->c2);
        for (V<LNode *> *l : {&y->l1, &y->l2, &y->l3})
          for (LNode *&e : *l) e = within(e);
        return y;
    }
  }
  // `_substitute_actual`: an actual of a nested reference, a dummy name replaced by what it is bound to. One in small
  // letters stays with it: the type that governs the nested dummy may have an item of the name, which is what it is then
  // (X.680 19.12, 20.11).
  const LNode *substitute_actual(const LNode *a, const Bindings *b) {
    if (a && (a->k == A::Name || (a->k == A::TypeRef && !a->h2))) {
      if (const Binding *bound = b->get(a->s)) {
        if (!names_a_value(a->s)) return as_actual(bound);
        LNode *named = lnode(A::RefValue, run_.pool);
        named->s = a->s;
        named->c1 = as_named(bound);
        return named;
      }
      if (a->k == A::Name) return a;
      LNode *n = lnode(A::Name, run_.pool);
      n->s = a->s;
      return n;
    }
    return substitute(a, b);
  }
  // `_substitute_setting`: what a field of a class is set to, or defaults to.
  const LNode *substitute_setting(const LNode *setting, const Bindings *b) {
    return setting && setting->k == A::Constraint ? substitute_constraint(setting, b) : substitute_element(setting, b);
  }
  // `_renamed`: `name`, or the name of what it stands for where it is a dummy, which is to be one of `kinds`.
  S renamed(std::string_view name, const Bindings *b, std::initializer_list<PK> kinds) {
    const Binding *bound = b->get(name);
    return S(bound ? as_name(bound, name, kinds) : name, m_);
  }
  // `_substitute_element`: an object or object set where one is written: a reference, or another notation for one.
  const LNode *substitute_element(const LNode *e, const Bindings *b) {
    if (!e || e->k != A::Name) return substitute(e, b);
    LNode *n = lnode(A::Name, run_.pool);
    n->s = renamed(e->s, b, {PK::Object, PK::ObjectSet});
    return n;
  }
  // `_substitute_constraint`: a subtype constraint: what it names keeps the dummies it names with it, and is read when the
  // constraint is attached, by the type that tells an item of its own from a value.
  const LNode *substitute_constraint(const LNode *c, const Bindings *b) {
    if (c && (c->k == A::ContentsConstraint || c->k == A::UserConstraint || c->k == A::TableConstraint ||
              c->k == A::BracedActual))
      return substitute(c, b);
    if (!c || c->k != A::Constraint) return c;
    auto value_of = [&](const Val *ref, const char *) -> const Val * {
      const Scope *scope = named_in(ref->s, b);
      if (!scope && !ref->scope) return ref;
      Val *read = mkval(VK::Ref);
      read->s = ref->s;
      read->scope = scope;
      return read;
    };
    auto subtype_of = [&](const Con *ref, const char *) -> const Con * {
      if (const Binding *bound = b->get(ref->name)) as_type(bound, ref->name);
      return named_subtype(ref->name, named_in(ref->name, b));
    };
    auto unread = [&](const Con *text) -> const Con * {  // read once its type is known, and the dummies it names with it
      Con *n = run_.pool.make<Con>(CK::Unmod, m_);
      n->name = text->name;
      n->general = text->general;
      n->taken = text->taken;
      n->open_ended = text->open_ended;
      n->column.share(text->column);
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
  const Scope *named_in(std::string_view text, const Bindings *b) {
    if (b->none()) return nullptr;
    Bindings *named = run_.pool.make<Bindings>(run_.pool);
    V<std::string_view> names(m_);
    for (const Tok &t : lexed(text))
      if (t.kind == K::Ident || t.kind == K::TypeRef)
        if (const Binding *bound = b->get(t.text); bound && !named->has(t.text))
          named->set(t.text, const_cast<Binding *>(bound));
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

  Shared *shared_;
  S called_;  // the module as the keys of what is lowered in it say it, `Name{1 3 6}` where it has an identifier
  // The classes, objects and object sets read so far, by each name this module has for them, `filed`'s among them; no
  // class for one whose definition is refused.
  OMap<const XClass *> read_classes_;
  OMap<Known> class_names_;  // `known_as`, as far as it has been asked
  OMap<int> class_templates_;  // `makes_a_class`, as far as that has
  OMap<XObject *> read_objects_;
  OMap<XSet *> read_sets_;
  // The readings of the objects and object sets this module makes, and of its values, by name; of an instance of a
  // parameterized one, by its structural key.
  OMap<Unit *> object_units_, value_units_;
  Registry governors_;  // the types of those values, with the reading of each
  OMap<Unit *> governor_units_;
  // Which of its parameterized assignments lead back to themselves, each with a number of its component, and which without an
  // end, once asked for (`find_cycles`); and which of their dummies have a governor that needs its own template
  // (`find_circular`).
  bool has_cycles_ = false;
  OMap<std::size_t> cycles_;
  NameSet endless_;
  bool has_circular_ = false;
  NameSet circular_;
  Registry instances_;  // of parameterized types, by their structural key, with the reading of each
  OMap<Unit *> instance_units_;
  OMap<const LNode *> instance_bodies_;
  // What each reference with actual parameters read here is an instance of, by the reference itself: known before the
  // types of its actuals are built, which may lead back to it.
  std::pmr::unordered_map<const LNode *, Instance> known_instances_{m_};
  // The same by what a reference says, and each type that is an actual for a template of another module, by its key: what is
  // written twice is read once, so it is no matter which of the two is read first.
  OMap<Instance> written_instances_;
  OMap<LNode *> type_actuals_;
  // Whether the module has a JER encoding control section, and whether that gives ALL of its types something; each
  // instruction of the module's text that was read; what the section gives the types that a target stands for (`given`); and
  // by that the types imported, as each is with it.
  bool gives_ = false, gives_all_ = false;
  std::pmr::unordered_map<const LNode *, const Jer *> instructions_{m_};
  OMap<const JerSet *> targeted_;
  std::pmr::unordered_map<const JerSet *, std::pmr::unordered_map<const Ty *, const Ty *>> imported_as_{m_};
  std::pmr::unordered_map<const LNode *, const Items *> read_items_{m_};  // `items_of`, by the component list
  std::pmr::unordered_map<const LNode *, const Body *> ends_{m_}, field_ends_{m_};  // `_ends`, without and with `field`
  // The lowerers of modules lowered already, for what is read of them for this one (`child`).
  mutable std::pmr::unordered_map<const Lowered *, Lowerer *> children_{m_};
  OMap<Unit *> type_units_;  // the readings of this module's types, by name
  V<Unit *> building_;       // the types and instances being read, one inside the other
  bool read_ = false;        // whether `read` is done
};

// `_Forward.settle`: the type a reference names read, if it is not and no longer has to wait.
void settle_forward(const Ty *ref) {
  Unit *unit = ref->unit;
  if (!unit || unit->done || unit->refused) return;
  Lowerer *lowerer = static_cast<Lowerer *>(ref->lowerer);
  if (held_up(unit, {}, lowerer->m_).unit) return;
  Lowerer::Deep deep(lowerer->run_.depth);
  try {
    unit->read->run();
  } catch (const Wait &) {
  }
}

// `_DefaultToRead.value`: the DEFAULT of `c`, read now if it is not and need not wait.
const Val *default_there(const Comp *c) {
  if (!c->unread) return c->def;
  Unit *unit = const_cast<Unit *>(c->unread);
  if (unit->done) return unit->value;
  return static_cast<Lowerer *>(unit->lowerer)->asked(unit, unit->itself)->value;
}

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
  for (S &line : inv.take_long()) lines.push_back(std::move(line));
}

// --- `corpus.census` -----------------------------------------------------------------------------------------------

struct Mod {
  explicit Mod(Mem *m) : source(m), name(m), key(m), text(m) {}
  S source, name, key, text;
  bool user_defined_beside = false;  // BCIR_AL_READ_USER_DEFINED_BESIDE
};

struct RowOut {
  explicit RowOut(Mem *m) : stage(m), message(m), digest(m), notes(m), inventory(m) {}
  bool set = false;
  bool compiled = false;
  S stage, message, digest;
  std::size_t types = 0;
  long long size = 0;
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
  Census(Run &run) : run_(run), m_(run.mem), by_key_(run.pool), rows_(run.pool), nodes_(run.pool), said_(run.pool),
                     taken_(run.pool), lowered_(run.pool), deps_(run.pool), told_(run.pool) {}

  // With `absent`, a module is read without those it imports from that are not among `modules`.
  void go(const V<Mod *> &modules, const V<S> &order_in, bool inventory, bool absent, S &out) {
    Mem *m = m_;
    absent_ = absent;
    for (Mod *mod : modules) by_key_.set(mod->key, mod);
    V<S> &sources = sources_;
    if (!order_in.empty()) {
      for (const S &s : order_in) sources.push_back(S(s, m));
    } else {
      NameSet known(run_.pool);
      for (Mod *mod : modules)
        if (!known.has(mod->source)) {
          known.add(mod->source);
          sources.push_back(S(mod->source, m));
        }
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
        h->parser.user_defined_beside = mod->user_defined_beside;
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
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      identifiers_.push_back(run_.pool.make<VSObj>(m));
      identifier(nodes_.val(k)->c1, *identifiers_.back(), m);
    }
    OMap<V<S> *> renamed(run_.pool);
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      std::string_view key = nodes_.key(k);
      Deps *d = run_.pool.make<Deps>(m);
      V<const LNode *> taken_from(m);  // by its IMPORTS, or by the external references of one without (X.680 13.17)
      for (const LNode *item : nodes_.val(k)->l1) taken_from.push_back(item);
      for (const LNode *item : nodes_.val(k)->c2->l1) taken_from.push_back(item);
      for (const LNode *item : taken_from) {
        S dep = taken(key, item);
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
      for (const S &n : *renamed.val(k)) notes.push_back(S(n, m));
      std::sort(notes.begin(), notes.end());
      notes.erase(std::unique(notes.begin(), notes.end()), notes.end());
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
      if (!inventory || !r->compiled) continue;
      out += cat(m, {"N ", big_of(r->size, m), "\n"});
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

  // `denoted`: which module `item`, an IMPORTS list of the module `self`, takes from, or the empty string. The object
  // identifier decides where a module has it (X.680 13.11), of which the arcs are `wanted`: that module; WITH SUCCESSORS,
  // the latest of it and those that differ from it by a greater last arc; WITH DESCENDANTS, the largest of it and those
  // beneath it (13.16 f). Of two with one identifier it is the one that `item` names, and of others the one in the source
  // where a name is sought first, whatever order they are in. Where none has it the name decides, whatever its module's
  // identifier, but for a selection, which said what else would do.
  S denoted(const V<S> &wanted, const LNode *item, std::string_view self) {
    // by its name: the module in the importing one's own source first, then in the latest source that carries one
    S named = cat(m_, {self.substr(0, self.find('/')), "/", item->s});
    for (std::size_t s = sources_.size(); s > 0 && !by_key_.has(named); --s) named = cat(m_, {sources_[s - 1], "/", item->s});
    if (!by_key_.has(named)) named.clear();
    if (wanted.empty()) return named;
    bool successors = item->h3 && item->s3 == "SUCCESSORS", descendants = item->h3 && item->s3 == "DESCENDANTS";
    auto meets = [&](const V<S> &arcs) {
      if (descendants ? arcs.size() < wanted.size() : arcs.size() != wanted.size()) return false;
      if (!std::equal(wanted.begin(), wanted.end() - successors, arcs.begin())) return false;
      return !successors || big_cmp(arcs.back(), wanted.back()) >= 0;
    };
    auto order = [](const V<S> &a, const V<S> &b) {
      for (std::size_t k = 0; k < a.size() && k < b.size(); ++k)
        if (int by = big_cmp(a[k], b[k])) return by;
      return a.size() < b.size() ? -1 : a.size() > b.size();
    };
    auto source_of = [](std::string_view key) { return key.substr(0, key.find('/')); };
    auto near = [&](std::string_view key) {
      const std::string_view source = source_of(key);
      const auto at = std::find(sources_.begin(), sources_.end(), source);
      return std::tuple(key == named, source == source_of(self), at == sources_.end() ? -1 : at - sources_.begin(), key);
    };
    std::size_t found = nodes_.size();
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      if (nodes_.key(k) == self || identifiers_[k]->empty() || !meets(*identifiers_[k])) continue;
      const int by = found == nodes_.size() ? -1 : order(*identifiers_[found], *identifiers_[k]);
      if (by < 0 || (by == 0 && near(nodes_.key(found)) < near(nodes_.key(k)))) found = k;
    }
    if (found < nodes_.size()) return S(nodes_.key(found), m_);
    if (successors || descendants)
      for (std::size_t k = 0; k < nodes_.size(); ++k)
        if (nodes_.key(k) != self && nodes_.key(k) == named && !identifiers_[k]->empty()) return S(m_);
    return named;
  }

  // `Links`: which module each list of IMPORTS takes from, found before any of them is lowered, since the names in the list
  // are that one's. `taken`: the key of the one that `item`, of the IMPORTS of the module `key`, takes from, or the empty
  // string for none at hand.
  S taken(std::string_view key, const LNode *item) {
    const S both = cat(m_, {key, "\n", item->s});
    if (const S *found = taken_.find(both)) return S(*found, m_);
    V<S> arcs(m_);
    arcs_of(key, item, arcs);
    S found = denoted(arcs, item, key);
    taken_.set(both, S(found, m_));
    return found;
  }
  // `_arcs`: those of what `item` identifies its module by: a value reference (X.680 13.9) that is all of that, or its start,
  // stands for the value it is of. None where there is no such, or one is not written so: then the name decides, and is
  // held to the value when that is read (`hold`).
  void arcs_of(std::string_view at, const LNode *item, V<S> &out) {
    constexpr int kMost = 64;  // how many definitions, and lists of IMPORTS that pass one on, are followed to a value
    std::size_t room = 128;    // and over how many arcs in all of them: as many as RFC 2578 3.5 lets an identifier have
    S key(at, m_);
    const LNode *value = item->c1 ? item->c1 : item;
    V<const V<LNode *> *> parts(m_);
    for (int k = 0; k < kMost; ++k) {
      V<S> names(m_);
      references(value, names, m_);
      const V<LNode *> *arcs = arcs_in(value);
      if (names.empty()) {
        if (!arcs) return;
        V<LNode *> written(arcs->begin(), arcs->end(), m_);
        for (std::size_t part = parts.size(); part > 0; --part)
          written.insert(written.end(), parts[part - 1]->begin() + 1, parts[part - 1]->end());
        return numbers(written, out, m_);
      }
      if (arcs) {
        const LNode *first = arcs->front();
        if (first->hn || first->c2 || !arc_number(V<S>(m_), first->s, m_).empty()) return;  // it is a later arc
        parts.push_back(arcs);
      }
      value = leads(key, names[0]);
      if (const V<LNode *> *more = arcs_in(value)) {
        if (more->size() > room) return;
        room -= more->size();
      }
    }
  }
  // `_leads`: what the value reference `name` in the module `key` leads to: the value that is assigned there, or, where it is
  // taken from another, which `key` is then, the reference in that; or nullptr. 13.9 b has it from one that no such
  // reference identifies.
  const LNode *leads(S &key, const S &name) {
    const LNode *const *node = nodes_.find(key);
    if (!node) return nullptr;
    if (!said_.has(key)) said_.set(key, run_.pool.make<Index>(*node, run_.pool, m_));
    const Index *index = *said_.find(key);
    if (const LNode *made = index->assigned(name, A::ValueAssignment)) return made->c2;
    const std::size_t dot = name.rfind('.');
    V<std::string_view> sources(m_);
    if (dot == S::npos) sources = index->sources(name, m_);
    else sources.push_back(std::string_view(name).substr(0, dot));
    const LNode *item = sources.size() == 1 ? index->group(sources[0]) : nullptr;
    if (!item || index->by_reference(item->s)) return nullptr;
    key = taken(key, item);
    LNode *there = lnode(A::RefValue, run_.pool);
    there->s = dot == S::npos ? std::string_view(name) : std::string_view(name).substr(dot + 1);
    return there;
  }
  // X.680 13.11 for the module `key`, which is `lm` as it is lowered: what a value reference in its IMPORTS says of another is
  // what that was `taken` for before there was the value.
  void hold(std::string_view key, const Lowered *lm) {
    for (const auto &[item, arcs] : lm->identified) {
      const S meant = denoted(arcs, item, key);
      if (meant == taken(key, item)) continue;
      const LNode *const *other = nodes_.find(meant);
      refuse(cat(m_, {"module ", lm->name, ": IMPORTS from ", item->s, ": its object identifier is that of ",
                      other ? std::string_view((*other)->s) : meant.empty() ? "no module at hand" : std::string_view(meant),
                      ", and has to be written as arcs to be found by (X.680 13.11)"}));
    }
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

  void refuse_importers_of_refused(const V<S> &group, const NameSet &members) {
    bool changed = true;
    while (changed) {
      changed = false;
      for (const S &key : group) {
        if (has_row(key) && !row_compiled(key)) continue;
        Deps *d = *deps_.find(key);
        for (std::size_t i = 0; i < d->deps.size(); ++i) {
          const S &dep = d->deps[i];
          if (d->found[i] && members.has(dep) && has_row(dep) && !row_compiled(dep)) {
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
    NameSet members(run_.pool);
    for (const S &key : group) members.add(key);
    for (const S &key : group) {
      Deps *d = *deps_.find(key);
      for (std::size_t i = 0; i < d->deps.size(); ++i) {
        if (!d->found[i]) {
          if (absent_) continue;
          refuse_row(key, "import", cat(m, {"imports ", d->names[i], ", which no corpus source carries"}));
          break;
        }
        const S &dep = d->deps[i];
        if (!members.has(dep) && !row_compiled(dep)) {
          refuse_row(key, "import", cat(m, {"imports ", d->names[i], " (", dep, "), which is refused"}));
          break;
        }
      }
    }
    refuse_importers_of_refused(group, members);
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
      Shared *shared = run_.pool.make<Shared>(run_.pool, m);
      for (const S &k : live) {
        ModRef *mr = run_.pool.make<ModRef>();
        mr->sibling = run_.pool.make<Lowerer>(*nodes_.find(k), nullptr, run_, shared);
        mr->sibling->key = k;
        siblings.set(k, mr);
      }
      for (const S &k : live) (*siblings.find(k))->sibling->imported = imports_of(k, &siblings);
      for (const S &k : live) (*siblings.find(k))->sibling->settle();
      for (const S &k : live) attempt(k, [&] { (*siblings.find(k))->sibling->read(); });
      for (const S &k : live)
        if (!has_row(k)) run_one(k, (*siblings.find(k))->sibling);
      // `all_run`: a module stands for more by now where one that was run after it had more of it read. And each has the
      // others as they are lowered, as what imports from it later has them: what that needs of any of them is read for it and
      // is part of it (`child`).
      for (const S &k : live)
        if (row_compiled(k)) {
          ModRef *mr = *siblings.find(k);
          mr->lowered = *lowered_.find(k);
          mr->lowered->size = row_of(k)->size = mr->sibling->size;
        }
      for (const S &k : live)  // of two that are each wrong, each may come upon the other's first
        if (const S *words = told_.find(k); words && (row_compiled(k) || row_of(k)->stage == "import"))
          refuse_row(k, "lower", *words);
    }
    refuse_importers_of_refused(group, members);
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

  void run_one(std::string_view key, Lowerer *lowerer) {
    attempt(key, [&] {
      Lowered *lm = lowerer->run();
      hold(key, lm);
      V<S> lines(m_);
      type_inventory(lm, lines, m_);
      S joined(m_);
      for (std::size_t k = 0; k < lines.size(); ++k) {
        if (k) joined += '\n';
        joined += lines[k];
      }
      lowered_.set(key, lm);
      RowOut *r = row_of(key);
      r->set = true;
      r->compiled = true;
      r->types = lm->types->size();
      r->size = lm->size;
      r->digest = sha64(joined, m_);
      r->inventory = std::move(lines);
    });
  }
  // `lowering` done for the module `key`, whose row says why where that is refused.
  template <class F>
  void attempt(std::string_view key, F &&lowering) {
    try {
      lowering();
    } catch (const SemErr &e) {
      if (!e.module.empty()) {  // the refusal is the sibling's: this module imports it
        refuse_row(key, "import", cat(m_, {"imports ", e.module, " (", e.key, "), which is refused"}));
        if (!told_.has(e.key)) told_.set(e.key, S(e.message, m_));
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
  bool absent_ = false;
  V<S> keys_{m_}, sources_{m_};  // each module's, and the order of the sources
  OMap<Mod *> by_key_;
  OMap<RowOut *> rows_;
  OMap<const LNode *> nodes_;
  V<V<S> *> identifiers_{m_};  // each one's object identifier (`identifier`), empty for none
  OMap<Index *> said_;         // what the text says of names of each that `leads` came to
  OMap<S> taken_;              // the module that each list of IMPORTS takes from, once that was asked for (`taken`)
  OMap<Lowered *> lowered_;
  OMap<Deps *> deps_;
  OMap<S> told_;  // what is wrong with a module as another came upon it, which imports from it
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
    to->comps.own().push_back(c);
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
  auto primitive = [&](std::string_view name, int universal) {
    Ty *type = run.pool.make<Ty>(TK::Primitive, m);
    type->universal = universal;
    type->name = name;
    return type;
  };
  run.object_identifier = primitive("OBJECT IDENTIFIER", 6);
  run.a_pattern = primitive("UniversalString", 28);
  run.utf8_string = primitive("UTF8String", 12);
  run.ia5_string = primitive("IA5String", 22);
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
    const Given given(v, m_);
    std::string_view lacking;  // the first mandatory addition to a SEQUENCE the value is without
    for (const Comp *c : t->comps) {
      if (!c->has_group && !c->extension) continue;
      V<const Comp *> members(m_);
      if (c->has_group) members.assign(c->group.begin(), c->group.end());
      else members.push_back(c);
      std::string_view missing;
      for (const Comp *mbr : members)
        if (missing.empty() && !given[mbr->name] && !mbr->optional && !mbr->has_default) missing = mbr->name;
      if (!lacking.empty() || !missing.empty())
        for (const Comp *mbr : members) {
          const Val *x = given[mbr->name];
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

  // `holds_default`: whether the value is the component's DEFAULT (X.690 11.5) -- DER being canonical, whether their
  // DER is one.
  bool holds_default(const Comp *c, const Val *v) {
    if (!c->has_default) return false;
    const Val *own = default_there(c);
    if (v->k == own->k) {
      if (v->k == VK::Bool) return v->b == own->b;
      if (v->k == VK::Str && one_time(known(c->type, m_)->universal, v->s, own->s, m_)) return true;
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

 private:
  // What the value of a SEQUENCE or SET has for the component of a name, or nullptr.
  class Given {
   public:
    Given(const Val *v, Mem *m) : items_(m) {
      for (std::size_t k = 0; k < v->keys.size(); ++k) items_.emplace(v->keys[k], v->items[k]);
    }
    const Val *operator[](std::string_view name) const {
      const auto found = items_.find(name);
      return found == items_.end() ? nullptr : found->second;
    }

   private:
    std::pmr::unordered_map<std::string_view, const Val *> items_;
  };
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
        if (const Comp *alt = chosen->k == VK::Str ? parts_of(t, run_.pool).named(chosen->s) : nullptr) {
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
  // X.690 11.6: ascending, the shorter of two padded with zero octets. That is the order of the octets as they are, since
  // no TLV is what another one begins with (`values.set_of_key` is for encodings of which one can be). Equal ones are in
  // the order given (Python's sort is stable), by their index, so no buffer is borrowed from the global heap as
  // `std::stable_sort` would.
  void sort_set_of(V<S> &children) {
    if (children.size() < 2) return;
    V<std::pair<std::string_view, std::size_t>> order(m_);  // `string_view` compares octets as unsigned
    for (std::size_t k = 0; k < children.size(); ++k) order.emplace_back(children[k], k);
    std::sort(order.begin(), order.end());
    V<S> sorted(m_);
    for (const auto &[key, k] : order) sorted.push_back(std::move(children[k]));
    children = std::move(sorted);
  }

  Enc sequence(const Ty *t, const Val *v) {
    const Parts &parts = parts_of(t, run_.pool);
    if (v->k != VK::Dict) throw Crash{S("TypeError", m_), cat(m_, {"'", type_name(v), "' object is not iterable"})};
    V<S> unknown(m_);
    for (const S &key : v->keys)
      if (!parts.named(key)) unknown.push_back(S(key, m_));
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
    const Given given(v, m_);
    V<Enc> children(m_);
    for (const Flat &f : parts.flat) {
      const Val *item = given[f.c->name];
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

  bool has_all(const Val *v, const Given &others) {
    for (std::size_t k = 0; k < v->keys.size(); ++k) {
      const Val *other = others[v->keys[k]];
      if (!other || !py_eq(v->items[k], other)) return false;
    }
    return true;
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
        return has_all(a, Given(b, m_));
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
        fail(S("high-tag-number form has a redundant leading zero group (X.690 8.1.2.4.2 c)", m_),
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
bool holds_default(const Comp *c, const Val *v, Run &run) { return Der(run).holds_default(c, v); }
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
  return bcir_asn1_census_read(modules, nullptr, count, order, order_len, flags, allocator, out, cap, out_len);
}

extern "C" bcir_af_status bcir_asn1_census_read(const bcir_asn1_module *modules, const unsigned *reads, size_t count,
                                                const char *order, size_t order_len, unsigned flags,
                                                const bcir_host_allocator *allocator, char *out, size_t cap,
                                                size_t *out_len) {
  if ((!modules && count) || (!order && order_len) || !out_len || (!out && cap)) return BCIR_AF_ERR_ARG;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_AF_ERR_ARG;
  if (flags & ~(BCIR_AL_INVENTORY | BCIR_AL_ABSENT)) return BCIR_AF_ERR_ARG;
  if (count > BCIR_AL_MAX_MODULES) return BCIR_AF_ERR_SIZE;
  for (size_t k = 0; reads && k < count; ++k)
    if (reads[k] & ~BCIR_AL_READ_USER_DEFINED_BESIDE) return BCIR_AF_ERR_ARG;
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
        x->user_defined_beside = reads != nullptr && (reads[k] & BCIR_AL_READ_USER_DEFINED_BESIDE) != 0;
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
        census.go(mods, sources, (flags & BCIR_AL_INVENTORY) != 0, (flags & BCIR_AL_ABSENT) != 0, result);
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
