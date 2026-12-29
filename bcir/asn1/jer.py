"""JSON Encoding Rules — Rec. ITU-T X.697 (02/2021) | ISO/IEC 8825-8:2021.

JER is the rail that makes a BCIR artifact readable by tooling that will never speak
ASN.1. Like XER it is a text encoding and a poor fit for a digested artifact; unlike XER,
JSON is what the surrounding world actually reads, which is why the roadmap puts JER in the
*selection candidate set* and keeps XER out of it.

**X.697 DEFINES NO CANONICAL VARIANT**, which changes what this module can honestly claim.
§42.2 assigns exactly one object identifier, {2 1 7}, and there is no second name, no "CJER"
clause and no annex for one. What the standard does have is options of the sender, each of
which every decoder reads (§6.3, §6.5):

* the order of a sequence's members (§27.3.3) and of a set-of's items (§30.2, §30.3.3);
* an absent component left out, or a member that is `null` (§27.3.4), and of the `null`s at the
  end of an array any number (§27.2.2);
* two forms of a string that has a contents constraint (§24.1 b), §25.1 b));
* the case of a hexadecimal digit (§24.2.1, §25.3), and line breaks in Base64 (§25.2);
* the spelling of a number (§23.3, §23.4), of a time (§40), and of the arcs of an object
  identifier, by number or by name (§32, §33);
* any escape in any string (§7.6.3), and white space between the tokens.

So a value has many legal JER encodings, and the repo's standing rule — *no encoding rule
ships without a canonical variant on the emit path* — cannot be satisfied by citing X.697.
`JerRules.CANONICAL` is therefore **BCIR's own profile, not a standardized one**, and it
deliberately has **no object identifier**: inventing an arc under `jer-encoding(7)` would
claim a registration that does not exist. A peer is told "JER, with the BCIR canonical
profile", never "CJER" as though ITU-T had defined it. What the profile pins is listed on
`JerRules`, with the clause that leaves it open.

WHAT JER READS FROM A TYPE, and why that is the interesting contrast. PER's whole size
advantage comes from §10.3's PER-visible constraints. JER's §7.2 list is far shorter, and
§7.2.2 l) is the striking entry: no constraint on the values of an INTEGER is JER-visible, so
that `INTEGER (0..255)` and plain `INTEGER` produce identical JSON. Only four things actually
reach the encoder:

* §7.2.1 a) — a non-extensible SIZE on a **bitstring** type, which chooses between the
  fixed-size string of §24.2 and the `{"value", "length"}` object of §24.3;
* §7.2.1 b)-d) — constraints on a real type's base, which choose between §23.3's JSON
  number and §23.4's `{"base10Value": …}` object for a base-10 value, and single values of
  the reals that no number's spelling has, zero and Table 2's;
* §7.2.1 e) — a contents constraint that has CONTAINING and no ENCODED BY, which unlocks
  the `{"containing": …}` form of §24.4 and §25.4;
* §7.2.1 f) — a contained subtype constraint whose constraining type carries one of those.

That is the whole of it. A rail that consulted a SIZE on an OCTET STRING, or a permitted
alphabet, would be reading constraints §7.2.2 h) and j) explicitly exclude.

THE ENCODING INSTRUCTIONS of clauses 14-19 — `ARRAY`, `BASE64`, `NAME`, `OBJECT`, `TEXT`
and `UNWRAPPED` — are built, and they are what makes JER a *schema* notation rather than a
fixed projection. Each one changes the shape of the JSON rather than its content, which is
exactly what an application needs when the JSON has to match a shape someone else already
published. A module writes them as type prefixes and in its JER encoding control section
(clauses 10 and 11), and the front end puts them on the types that it builds of it
(`Asn1Type.instructions`, `Component.instructions`), where every other rule passes them by. A
caller gives them to types of a module that writes none, or others than it writes, in a
`JerInstructions` side table, which leaves the types what they are.

`UNWRAPPED` is the interesting one. §31.2 drops the wrapping object, so nothing in the
encoding says which alternative was chosen: a decoder has to see that from the JSON value
alone. §19.2.2 to §19.2.4 are precisely the conditions that make that possible: at most one
alternative for each kind of JSON value, and object-producing alternatives told apart by a
mandatory member name. So the restrictions and the decoder are two halves of one mechanism, and
`_json_kinds` computes both.

What the final instructions are held to -- the *restrictions* of clauses 14 to 19 -- is asked of a
type and of every type in it when it is first encoded or decoded with them (`JerInstructions.hold`),
because the final ones alone decide (§6.6): an instruction that a later assignment takes off again
is held to nothing. So a module whose types have some that no type can have is read, and is refused
by this rule alone: to every other it means what it does without them.
"""

from __future__ import annotations

import base64 as _base64
import contextlib
import contextvars
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from itertools import repeat

from .admit import admits
from .arcs import xml_arcs, xml_iri
from .codec import NULL, Oid, RelativeOid, require_null
from .constraints import (
    Except,
    Intersection,
    RealComponents,
    SingleValue,
    Union,
    ValueRange,
    effective_size_constraint,
    size_carrying,
    size_violation,
    sizes_seen,
    types_in,
)
from .jer_instructions import (
    CATEGORIES,
    Array,
    Base64,
    Name,
    NameKeyword,
    Not,
    ObjectAs,
    Text,
    Unwrapped,
    apply_name_keyword,
)
from .pdv import NEVER_PRESENT, external_violation, pdv_name

# X.680 §25.1: a version bracket's members are each their own JSON member (`flat_components`).
from .schema import (
    BER,
    TEXT,
    Asn1Type,
    Choice,
    Component,
    IncompleteReference,
    Later,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    additions_violation,
    asked_once,
    contained_value,
    finished,
    from_contents,
    from_open,
    held_component,
    hold_later,
    holds_default,
    insertion_point,
    later_octets,
    one_message,
    opened,
    own_contents,
    placed,
    require_components,
    require_items,
    resolve,
    settled_bits,
    string_octets,
    through,
    typed_value,
    unknown_components,
    ways_told,
)
from .schema import flat_components as _flatten
from .spelling import Read, hold_spelling, or_mark
from .tags import Asn1Error, Universal
from .values import (
    TIME_TYPES,
    BitString,
    base10_parts,
    base10_value,
    binary64,
    canonical_time,
    decimal_integer,
    dotted_arcs,
    integer_text,
    oid_violation,
    padding_set,
    real_key,
    real_notation,
    real_violation,
    text_violation,
    trimmed_bits,
    value_shown,
    widened_bits,
)

#: §42.2 — the ONE object identifier X.697 assigns, and its object descriptor.
JER_OID: tuple[int, ...] = (2, 1, 7)
JER_OID_DESCRIPTOR: str = "JER encoding of a single ASN.1 type"


class JerRules(Enum):
    """Which profile to emit or accept.

    `BASIC` is X.697 as written. `CANONICAL` is **BCIR's** profile — X.697 registers no
    canonical variant (see the module docstring), so this name is local and carries no
    object identifier. It pins exactly the encoder's options the standard leaves open:

    * member order for a sequence or set is **definition order** (§27.3.3 allows any), and what a
      later version of the type adds comes where its encoder has it (`insertion_point`);
    * set-of items are sorted by their own encoding (§30.2 and §30.3.3 allow any);
    * a component holding its DEFAULT is **omitted** — X.697 states no rule either way, so
      this follows X.690 §11.5 and COER rather than CXER §9.5, because JER earns its place
      in the candidate set on size;
    * an absent component is left out (§27.3.4 allows `null`), and so is every `null` at the end
      of an array (§27.2.2 allows any number of them there);
    * a string with a JER-visible contents constraint is what it contains (§24.1 b) and §25.1 b)
      allow its octets);
    * a REAL is the shortest number that reads back to it (§23.3 and §23.4 ask for a JSON number
      denoting the value, and a value has many): `repr`'s for a base-2 value, a binary64 here, and
      a base-10 value's own digits, with no trailing 0;
    * a UTCTime, a GeneralizedTime and a DURATION are spelt as X.690 §11.7, §11.8 and §11.9.1 have
      DER spell them (§40 takes any value notation);
    * a value of named bits has the fewest 0 bits at its end that its size allows (X.680 22.7), where
      a SIZE with a marker says nothing: every version of a type has one text for a value;
    * the arcs of an object identifier are numbers (§32 and §33 allow names);
    * hexadecimal digits are upper-case (§24.2.1/§25.3 permit either case), and Base64 is one line
      (§25.2 allows line breaks);
    * no insignificant white-space anywhere;
    * only the escapes ECMA-404 requires, never a gratuitous `\\uXXXX` (§7.6.3 permits any).

    A `CANONICAL` decode is *stricter*, not different: it refuses every document that is not what
    the encoder writes for the value in it, so what BCIR digests is what BCIR would have produced.
    """

    BASIC = 0
    CANONICAL = 1


# --- clauses 14-19: the JER encoding instructions ----------------------------------------


class JerInstructions:
    """The final encoding instructions of clauses 14-19: those that a module gives its types, which are on
    them (`Asn1Type.instructions`), and after them those that a caller assigns here, keyed by identity.

    Identity keying is not a shortcut, it models §9.9. A `typereference` inherits the final
    instructions of the type assigned to it, and the lowerer hands out one object per
    assigned name — so an instruction attached to that object reaches every reference,
    which is what inheritance means. What a tag or a constraint makes of that type is an object
    of its own, which knows the other (`schema.derived`): it has the other's instructions to begin
    with, and then those that it is itself given or denied, which are nothing to the other (§13.1.2).

    The exception §9.9 carves out is `NAME`, which is *not* inherited; that is why `NAME` is
    assigned against the **`Component`** rather than against the component's type, so two
    components sharing one referenced type can carry different member names. On a type it has no
    effect, as on any that is no component's (§16.1.3).
    """

    __slots__ = ("_by_id", "_held", "_keep", "_same")

    def __init__(self) -> None:
        #: By the object and the category what it was given, None for one that was taken off.
        self._by_id: dict[int, dict[type, object]] = {}
        self._keep: list[object] = []
        #: The types that `hold` has found nothing wrong with, by identity.
        self._held: dict[int, Asn1Type] = {}
        #: What `same` has said of two types.
        self._same: dict = {}

    def assign(self, target, *instructions) -> "JerInstructions":
        """Clause 13 — assign one or more instructions to a type or component.

        §13.3.1/§13.3.2: a positive instruction is added if its category is absent, and
        otherwise *replaces* the one already there — which is how §9.8's "never more than
        one associated instruction of a given category" holds however many assignments
        happen. §13.2: a negating instruction removes the instruction of that category, one that
        the type has from another too, and never becomes part of the set itself. What a type may
        carry is `hold`'s to say.
        """
        _hold_told_apart(target)
        target = _filed_under(target)
        self._held.clear()
        self._same.clear()
        current = self._by_id.setdefault(id(target), {})
        if not any(target is kept for kept in self._keep):
            self._keep.append(target)
        for instruction in instructions:
            if isinstance(instruction, Not):
                current[instruction.category] = None  # §13.2
                continue
            _hold_form(target, instruction)
            current[type(instruction)] = instruction  # §13.3.1/§13.3.2
        return self

    def get(self, target, category: type):
        """The final instruction of `category` on `target`, or None: what it was given itself, or else,
        but for a NAME, what the type has that it is made of (§9.9, §13.1.2)."""
        target = _filed_under(target)
        while target is not None:
            for given in (self._by_id.get(id(target)), target.instructions):
                if given and category in given:
                    return given[category]
            target = None if category is Name else getattr(target, "parent", None)
        return None

    def has(self, target, category: type) -> bool:
        return self.get(target, category) is not None

    def hold(self, kind: Asn1Type) -> None:
        """Refuse `kind` if its final instructions, or those of a type in it, are none that the
        restrictions of clauses 14 to 19 let a type have: a schema with them does not conform to
        X.697 (§6.6), whichever of its values is to be encoded."""
        if self._held.get(id(kind)) is kind:
            return
        opts = _Opts(instructions=self)
        types, all_there = _every_type(kind)
        for of in types:
            for category, restriction in _RESTRICTIONS.items():
                if self.has(of, category):
                    restriction(of, opts)
            _hold_names(of, opts)
        if all_there:
            self._held[id(kind)] = kind

    def same(self, one: Asn1Type, other: Asn1Type) -> bool:
        """Whether two types, which without their instructions are one, have the same final ones, and the types and
        components in them."""

        def alike(mine, theirs) -> bool:
            return all(
                self.get(mine, category) == self.get(theirs, category)
                for category in CATEGORIES.values()
            )

        return asked_once(self._same, one, other, alike)


def as_written(kind: Asn1Type) -> "JerInstructions | None":
    """The instructions that its module gives `kind` and the types in it, held to what clauses 14 to 19 say of them:
    a codec's, where its caller gives none. None where the module gives none either, so that nothing is asked of a type
    without any. It is told once of each type, as soon as all that it names are there."""
    kept = kind.__dict__
    if "_as_written" in kept:
        return kept["_as_written"]
    types, all_there = _every_type(kind)
    written = None
    if any(_given_some(of) for of in types):
        written = JerInstructions()
        written.hold(kind)
    if all_there:
        kept["_as_written"] = written
    return written


def _given_some(kind: Asn1Type) -> bool:
    """Whether a module gives `kind`, a type that it is made of or one of its components an instruction."""
    if isinstance(kind, (Sequence, Set, Choice)):
        parts = kind.alternatives if isinstance(kind, Choice) else kind.components
        if any(_filed_under(comp).instructions for comp in _flatten(parts)):
            return True
    return any(made_of.instructions for made_of in _made_of(kind))


def _made_of(kind: Asn1Type | None):
    """`kind`, the type that a tag, a constraint or an instruction made it of, and so on (`schema.derived`)."""
    while kind is not None:
        yield kind
        kind = kind.parent


def _every_type(kind: Asn1Type) -> tuple[list[Asn1Type], bool]:
    """`kind` and each type in it, once, and whether that is all of them: a name whose type is still being defined is
    left out, for a value may be encoded meanwhile that has nothing of it."""
    asked: dict[int, Asn1Type] = {}
    todo, all_there = [kind], True
    while todo:
        try:
            of = resolve(todo.pop())
        except IncompleteReference:
            all_there = False
            continue
        if id(of) not in asked:
            asked[id(of)] = of
            todo += _types_in(of)
    return list(asked.values()), all_there


def _filed_under(target):
    """The object an instruction on `target` is filed under. A version bracket's member as the
    enclosing type sees it may be a copy (`flat_components`); its instructions are filed under
    the member the bracket holds (`Component.origin`), the one a schema names -- otherwise a
    NAME on a mandatory member would be filed under one object and looked up under another. One on
    a recursive reference is on the type that it names."""
    if isinstance(target, Component):
        return target.origin or target
    return resolve(target)


def _hold_told_apart(target) -> None:
    """Refuse `C ::= [5] R` where `R` has a C in it, as the type of an instruction. It is a type of its own, whose
    instructions are nothing to R (§13.1.2), and the front end has for it R under the tag of a reference."""
    while isinstance(target, Reference):
        if target.tags and not target.narrowed:
            raise Asn1Error(
                f"JER: {target.target_name} under a tag, where that stands in its own definition, is no type "
                f"of its own here: an instruction on it would be one on {target.target_name} (13.1.2)"
            )
        target = target.resolved()


def _instruction(opts: "_Opts", target, category: type):
    """The final instruction of `category` on `target`, or None when there is none."""
    if opts.instructions is None:
        return None
    return opts.instructions.get(target, category)


def _hold_form(target, instruction) -> None:
    """What no later assignment changes: that `instruction` is one of Table 1's, on a component only a
    NAME, and §18.2.2 for a TEXT."""
    category = type(instruction)
    if category not in CATEGORIES.values():
        raise Asn1Error(f"JER: {category.__name__} is not one of the Table 1 encoding instructions")
    if isinstance(target, Component) and category is not Name:
        raise Asn1Error(
            f"JER: {category.__name__} is assigned to a type and not to the component {target.name!r}, "
            f"which only a NAME is (9.9)"
        )
    if category is not Text:
        return
    duplicate = _twice(name for name, _new in instruction.changes)
    if duplicate:
        raise Asn1Error(
            f"JER: 18.2.2 admits each enumeration identifier at most once in a TEXT "
            f"instruction, and ALL at most once; {sorted(duplicate)} repeats"
        )
    if any(name == "ALL" and not isinstance(new, NameKeyword) for name, new in instruction.changes):
        raise Asn1Error(
            "JER: 18.2.2 requires the NewTextOrKeyword to be a Keyword when the "
            "IdentifierOrAll is ALL"
        )


def _twice(names) -> set[str]:
    """Those of `names` that are there more than once."""
    return {name for name, count in Counter(names).items() if count > 1}


def _types_in(kind: Asn1Type) -> list[Asn1Type]:
    """The types that `kind` is made of and that JER may have to encode in it: a component's, an
    element's, what a string contains, and what a table or a type constraint has for an open type (§13.3.3)."""
    if isinstance(kind, (Sequence, Set)):
        return [comp.type for comp in _flatten(kind.components)]
    if isinstance(kind, Choice):
        return [alt.type for alt in _flatten(kind.alternatives)]
    if isinstance(kind, (SequenceOf, SetOf)):
        return [kind.element]
    if isinstance(kind, Primitive) and kind.contains is not None:
        return [kind.contains]
    if isinstance(kind, OpenType):
        related = kind.table is not None and kind.field is not None
        return [*(kind.table.column(kind.field) if related else ()), *types_in(kind.constraint)]
    return []


def _notation(kind) -> str:
    """What a diagnostic calls a type that is not of the kind it should be: its kind of notation, and one of
    X.680 36, 37 and 44's by its name, for it is modelled as the SEQUENCE that X.690 has for it and is
    none."""
    return pdv_name(kind) or (kind if isinstance(kind, Primitive) else type(kind)).name


def _is_a(kind, *kinds) -> bool:
    return isinstance(kind, kinds) and not pdv_name(kind)


def _hold_array(kind, opts: "_Opts") -> None:
    """§14.2. The array has no names, so that `null` is what tells an absent component: one that is marked
    OPTIONAL or DEFAULT, and an extension addition, which each is here (`flat_components`)."""
    if not _is_a(kind, Sequence):
        raise Asn1Error(f"JER: 14.2 restricts ARRAY to a sequence type; got {_notation(kind)}")
    for comp in _flatten(kind.components):
        if not (comp.optional or comp.has_default):
            continue
        if _untold(comp.type, opts):
            raise Asn1Error(
                f"JER: 14.2 forbids an open type and an extensible choice that is UNWRAPPED as an "
                f"optional or extension component of an ARRAY sequence; {comp.name!r} is one"
            )
        if _may_be_null(comp.type, opts):
            null = "is a NULL" if isinstance(resolve(comp.type), Primitive) else "has a NULL in it"
            raise Asn1Error(
                f"JER: 14.2 forbids a component that produces the JSON token null as "
                f"an optional or extension component of an ARRAY sequence; {comp.name!r} {null}"
            )


def _hold_base64(kind, opts: "_Opts") -> None:
    """§15.2."""
    if not (isinstance(kind, Primitive) and kind.universal == Universal.OCTET_STRING):
        raise Asn1Error("JER: 15.2 restricts BASE64 to an octetstring type")


def _hold_names(kind, opts: "_Opts") -> None:
    """§16.2, of the names that the components or the alternatives of a type have and are given, those
    of the additions with them."""
    if isinstance(kind, Choice):
        parts = kind.alternatives
    elif isinstance(kind, (Sequence, Set)):
        parts = kind.components
    else:
        return
    named: dict[str, str] = {}
    for comp in _flatten(parts):
        name = _member_name(opts, comp)
        if name in named:
            raise Asn1Error(
                f"JER: 16.2 has no two components of a type share one name; {named[name]!r} and "
                f"{comp.name!r} of {kind.name} are both {name!r}"
            )
        named[name] = comp.name


#: §17.2 — the types the "key" component of an OBJECT map may be.
_OBJECT_KEY_STRINGS = frozenset(
    {
        Universal.IA5_STRING,
        Universal.VISIBLE_STRING,
        Universal.NUMERIC_STRING,
        Universal.PRINTABLE_STRING,
        Universal.BMP_STRING,
        Universal.UNIVERSAL_STRING,
        Universal.UTF8_STRING,
        Universal.ENUMERATED,
    }
)


def _hold_object(kind, opts: "_Opts") -> None:
    """§17.2 — every clause of it, because an OBJECT map is only unambiguous if all hold."""
    if not isinstance(kind, SetOf):
        raise Asn1Error(f"JER: 17.2 restricts OBJECT to a set-of type; got {_notation(kind)}")
    element = resolve(kind.element)
    if not _is_a(element, Sequence):
        raise Asn1Error(
            f"JER: 17.2 requires the component of an OBJECT set-of to be a sequence type; got "
            f"{_notation(element)}"
        )
    if element.extensible:
        raise Asn1Error('JER: 17.2 requires that sequence type to be "without an extension marker"')
    components = _flatten(element.components)
    if len(components) != 2:
        raise Asn1Error(
            f"JER: 17.2 requires exactly two components (a key and a value); got {len(components)}"
        )
    if any(c.optional or c.has_default for c in components):
        raise Asn1Error("JER: 17.2 forbids either component being OPTIONAL or DEFAULT")
    key = resolve(components[0].type)
    if not (isinstance(key, Primitive) and key.universal in _OBJECT_KEY_STRINGS):
        raise Asn1Error(
            "JER: 17.2 restricts the first component of an OBJECT map to one of the "
            "eight string types or an enumerated type -- it becomes a JSON member name, "
            "which ECMA-404 6 requires to be a JSON string"
        )


def _hold_text(kind, opts: "_Opts") -> None:
    """§18.2.1 and §18.2.3, and that each item is one of the type's which an instruction given to that type names."""
    if not (isinstance(kind, Primitive) and kind.universal == Universal.ENUMERATED):
        raise Asn1Error("JER: 18.2.1 restricts TEXT to an enumerated type")
    instruction = _instruction(opts, kind, Text)
    items = dict(kind.enum_items())
    unknown = {name for name, _new in instruction.changes if name != "ALL" and name not in items}
    if unknown and not instruction.targeted:
        raise Asn1Error(
            f"JER: a TEXT instruction names {sorted(unknown)}, which is not an "
            f"enumeration identifier of {kind.name}"
        )
    clash = _twice(instruction.applied(name) for name in items)
    if clash:
        raise Asn1Error(
            f"JER: 18.2.3 forbids two identical strings in the final set; "
            f"{sorted(clash)} appears twice"
        )


def _hold_unwrapped(kind, opts: "_Opts") -> None:
    """§19.2: what lets a decoder see from a JSON value alone which alternative it is of."""
    if not isinstance(kind, Choice):
        raise Asn1Error(f"JER: 19.2.1 restricts UNWRAPPED to a choice type; got {_notation(kind)}")
    of_kind: dict[str, str] = {}
    objects: list[Component] = []
    for alt in _flatten(kind.alternatives):
        if _untold(alt.type, opts):
            raise Asn1Error(
                f"JER: 19.2.4 forbids an open type and an extensible choice that is UNWRAPPED as "
                f"an alternative of an UNWRAPPED choice; {alt.name!r} of {kind.name} is one"
            )
        for shape in sorted(_json_kinds(alt.type, opts)):
            if shape == "object":
                objects.append(alt)
            elif shape in of_kind:
                raise Asn1Error(
                    f"JER: 19.2.2 admits at most one alternative of an UNWRAPPED choice producing a "
                    f"JSON {shape}; {of_kind[shape]!r} and {alt.name!r} of {kind.name} both do"
                )
            else:
                of_kind[shape] = alt.name
    if len(objects) < 2:
        return
    for alt in objects:
        if not _told_by_names(alt):
            of = resolve(alt.type)
            marked = " with an extension marker" if _is_a(of, Sequence, Set) else ""
            raise Asn1Error(
                f"JER: 19.2.3 has each of several alternatives that are JSON objects be a sequence or "
                f"set type without an extension marker; {alt.name!r} of {kind.name} is of "
                f"{_notation(of)}{marked}"
            )
    names = [(alt.name, *_told_by(resolve(alt.type), opts)) for alt in objects]
    for at, (one, has, needs) in enumerate(names):
        for other, others, wants in names[at + 1 :]:
            if needs <= others and wants <= has:
                raise Asn1Error(
                    f"JER: 19.2.3 has one of two alternatives that produce a JSON object have a "
                    f"mandatory component whose name the other has none of; {one!r} and {other!r} of "
                    f"{kind.name} have no such one"
                )


def _told_by(kind, opts: "_Opts") -> tuple[set[str], set[str]]:
    """The member names of a SEQUENCE or SET, and those that a value of it always has (§19.2.3)."""
    parts = _flatten(kind.components)
    return {_member_name(opts, comp) for comp in parts}, {
        _member_name(opts, comp) for comp in parts if not (comp.optional or comp.has_default)
    }


#: What a type with each instruction is held to; `_hold_names` is of every one, for a name that is given
#: may be one that another component has already.
_RESTRICTIONS: dict[type, Callable] = {
    Array: _hold_array,
    Base64: _hold_base64,
    ObjectAs: _hold_object,
    Text: _hold_text,
    Unwrapped: _hold_unwrapped,
}


@dataclass(frozen=True)
class _Opts:
    """The rule profile and the encoding instructions, carried together down the walk."""

    rules: JerRules = JerRules.CANONICAL
    instructions: JerInstructions | None = None
    #: Of a CANONICAL decode, and of the text that its document is held to (`spelling`).
    read: Read | None = field(default=None, compare=False)
    #: Whether this is in an open type or a string with a contents constraint, of which a value has the DER.
    held: bool = False

    @property
    def syntax(self) -> str:
        """What the transfer syntax of the rules is called."""
        return f"{self.rules.name}-JER"


#: §23.2 Table 2 — the four real values that are JSON strings rather than numbers.
_SPECIAL_REALS: dict[str, float] = {
    "-0": -0.0,
    "-INF": float("-inf"),
    "INF": float("inf"),
    "NaN": float("nan"),
}

#: §38.1 — the restricted character string types whose value IS a JSON string.
_TEXT_STRINGS = frozenset(
    {
        Universal.IA5_STRING,
        Universal.VISIBLE_STRING,
        Universal.NUMERIC_STRING,
        Universal.PRINTABLE_STRING,
        Universal.BMP_STRING,
        Universal.UNIVERSAL_STRING,
        Universal.UTF8_STRING,
    }
)

#: §38.2 — the remaining restricted string types: the hexadecimal digits of the octets that X.690
#: 8.23.5 has for a value.
_OCTET_STRINGS = frozenset(
    {
        Universal.TELETEX_STRING,
        Universal.VIDEOTEX_STRING,
        Universal.GRAPHIC_STRING,
        Universal.GENERAL_STRING,
        Universal.OBJECT_DESCRIPTOR,  # a GraphicString (§7.4.5, X.680 48.3)
    }
)

#: §40, §34, §35 and §7.4.5 — the time types, the two IRI types, and the useful types that are a
#: VisibleString (X.680 46.3, 47.3). All are JSON strings holding the value notation.
_TIME_STRINGS = frozenset(
    {
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
        Universal.TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
        Universal.DURATION,
        Universal.OID_IRI,
        Universal.RELATIVE_OID_IRI,
    }
)


# --- the serializer ----------------------------------------------------------------------
#
# Written out rather than delegated to `json.dumps`, for the same reason `xer.py` writes its
# own reader: every encoder's option in this file is a decision the standard left open, and
# a general serializer makes those decisions somewhere this module cannot see them. Number
# formatting is the sharp case -- §21 forbids a fractional part, an exponent and a
# superfluous leading zero, and `repr` of a Python float supplies all three.


def _string(value: str) -> str:
    """A JSON string (ECMA-404 clause 9), with only the escapes it requires.

    §7.6.3 permits any of ECMA-404's escapes, so a conforming encoder may spell every
    character as `\\uXXXX`. Emitting the minimum is what makes the output stable, and is one
    of the options `JerRules.CANONICAL` pins.
    """
    out = ['"']
    for character in value:
        code = ord(character)
        if character == '"':
            out.append('\\"')
        elif character == "\\":
            out.append("\\\\")
        elif character == "\b":
            out.append("\\b")
        elif character == "\f":
            out.append("\\f")
        elif character == "\n":
            out.append("\\n")
        elif character == "\r":
            out.append("\\r")
        elif character == "\t":
            out.append("\\t")
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        elif 0xD800 <= code <= 0xDFFF:
            # A lone surrogate is not a Unicode scalar and cannot be encoded in the UTF-8
            # §7.6.2 requires. Refusing beats emitting an escape that no decoder can turn
            # back into a character.
            raise Asn1Error(
                f"JER: U+{code:04X} is an unpaired surrogate and has no UTF-8 encoding (7.6.2)"
            )
        else:
            out.append(character)
    out.append('"')
    return "".join(out)


def _integer(value: int, where: str) -> str:
    """§21 — a JSON number that has no fraction and no exponent."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise Asn1Error(f"{where}: expected int, got {type(value).__name__}")
    # A Python int in decimal never has a leading zero, a "+", or "-0", which is exactly
    # what §21's NOTE forbids.
    return integer_text(value)


def _hex(octets: bytes) -> str:
    """§24.2.1/§25.3 — an even number of hexadecimal digits. Case is an encoder's option."""
    return octets.hex().upper()


# --- encoding ----------------------------------------------------------------------------


def _encode(kind: Asn1Type, value, opts: "_Opts", node=None) -> str:
    """The JSON text of `value`. Where a document is held to its canonical text (`opts.read`), `node` is
    the JSON value there that `value` was read from, and what of it only a later version of its type
    names is written as it came."""
    if isinstance(kind, Primitive):
        if opts.read is None:
            return _encode_primitive(kind, value, opts)
        return or_mark(opts.read, _encode_primitive, kind, value, opts, node)
    if isinstance(kind, (Sequence, Set)):
        return _encode_components(kind, value, opts, node)
    if isinstance(kind, SequenceOf):
        return _encode_list(kind, value, opts, node, sort=False)
    if isinstance(kind, SetOf):
        # §30.2: "in any order". CANONICAL sorts so one abstract value has one encoding.
        return _encode_list(kind, value, opts, node, sort=opts.rules is JerRules.CANONICAL)
    if isinstance(kind, Choice):
        return _encode_choice(kind, value, opts, node)
    if isinstance(kind, OpenType):
        return _encode_open_type(kind, value, opts, node)
    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("JER", kind, _encode, kind.resolved(), value, opts, node)
    raise Asn1Error(f"JER: no encoding for schema type {type(kind).__name__}")


def _encode_primitive(kind: Primitive, value, opts: "_Opts", node=None) -> str:
    universal = kind.universal

    if universal == Universal.BOOLEAN:  # §20
        if not isinstance(value, bool):
            raise Asn1Error(f"{kind.name}: expected bool, got {type(value).__name__}")
        return "true" if value else "false"

    if universal == Universal.INTEGER:  # §21
        return _integer(value, kind.name)

    if universal == Universal.ENUMERATED:  # §22.1: a JSON *string*
        if isinstance(value, Later):  # of an item that this version has no number for
            ours = {_item_text(opts, kind, name) for name, _number in kind.enum_items()}
            hold_later(kind, value, opts.syntax, str, ours)
            return _string(value.key)
        return _string(_item_text(opts, kind, _enumeration_identifier(kind, value)))

    if universal == Universal.REAL:  # §23
        return _encode_real(kind, value)

    if universal == Universal.NULL:  # §26
        require_null(value, kind.name)
        return "null"

    if universal == Universal.BIT_STRING:  # §24
        return _encode_bitstring(kind, value, opts, node)

    if universal == Universal.OCTET_STRING:  # §25
        return _encode_octetstring(kind, value, opts, node)

    if universal in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):
        return _string(_oid_text(kind, value))  # §32, §33

    if universal in _TEXT_STRINGS:  # §38.1
        return _string(_held_text(kind, value))

    if universal in _OCTET_STRINGS:  # §38.2
        # The octets BER and DER carry for this value, so one codec (`values.encode_string`).
        from .values import encode_string

        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
        return _string(_hex(encode_string(universal, value)))

    if universal in _TIME_STRINGS:  # §40 with §7.4.5
        return _string(_time_text(kind, value, opts.rules, opts.held))

    raise Asn1Error(f"JER: no encoding for UNIVERSAL {int(universal)} in this rail")


def _held_text(kind: Primitive, value) -> str:
    """`value`, a string, a time or an IRI, once it is one of the type's (`values.text_violation`):
    the JSON string could hold any text, and the rules of octets have none of what it refuses."""
    if not isinstance(value, str):
        raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
    problem = text_violation(kind.universal, value)
    if problem:
        raise Asn1Error(f"{kind.name}: {problem}")
    return value


def _time_text(kind: Primitive, value, rules: JerRules, held: bool = False) -> str:
    """The notation of a `_TIME_STRINGS` value, held to its type: under CANONICAL what X.690 §11 writes of the time that
    it names (`values.canonical_time`), and under BASIC the text of a UTCTime or a GeneralizedTime as it is, which in
    what an open type or a string holds is one of a time that DER has a text of, as the decoder has it."""
    text, number = _held_text(kind, value), kind.universal
    kept = rules is JerRules.BASIC and number in (Universal.UTC_TIME, Universal.GENERALIZED_TIME)
    if number not in TIME_TYPES or (kept and not held):
        return text
    canonical = canonical_time(number, text)
    return text if kept else canonical


def _item_text(opts: "_Opts", kind: Primitive, identifier: str) -> str:
    """§22.2 with clause 18 — the string that stands for an item: its identifier, or what a TEXT instruction makes of
    that."""
    text = _instruction(opts, kind, Text)
    return text.applied(identifier) if text else identifier


def _enumeration_identifier(kind: Primitive, value) -> str:
    """§22.2 — the identifier of the item that the JSON string names."""
    items = kind.enum_items()
    if not items:
        raise Asn1Error(
            f"{kind.name}: ENUMERATED has no enumeration; JER encodes the identifier "
            f"(22.2), which -- unlike BER's value (X.690 8.4) -- cannot be derived from "
            f"the number alone"
        )
    if isinstance(value, str):
        if value not in {name for name, _n in items}:
            raise Asn1Error(f"{kind.name}: {value!r:.80} is not an enumeration identifier")
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise Asn1Error(f"{kind.name}: expected int or str, got {type(value).__name__}")
    for name, number in items:
        if number == value:
            return name
    raise Asn1Error(
        f"{kind.name}: {value_shown(value)} names no enumeration item, and 22.1 gives an enumerated "
        f"value no numeric spelling"
    )


def _seen(constraint, element) -> frozenset | None:
    """What JER sees of a constraint (§7.2.3 to §7.2.6), as the set of what it leaves, or None where it
    sees nothing: `element` says that of one element. An extensible constraint is not seen, nor a union
    with a part that is not, and what follows EXCEPT is passed over."""
    if isinstance(constraint, Except):
        return _seen(constraint.base, element)
    if isinstance(constraint, (Union, Intersection)):
        parts = [_seen(part, element) for part in constraint.parts]
        seen = [part for part in parts if part is not None]
        if isinstance(constraint, Union):
            return frozenset().union(*seen) if len(seen) == len(parts) else None
        return frozenset.intersection(*seen) if seen else None
    return element(constraint)


#: What `_reals` tells apart: a number by its base, and each other value of a REAL by its `real_key`.
_REALS = (2, 10, "0", "-0", "inf", "-inf", "nan")


def _reals(kind: Primitive) -> frozenset | None:
    """Which of `_REALS` the constraints that JER sees leave the type (§7.2.1 b) to d)), or None where it
    sees none."""

    def base(constraint) -> frozenset | None:
        if not isinstance(constraint, (SingleValue, ValueRange)):
            return None
        return frozenset(base for base in (2, 10) if constraint.permits(base))

    def element(constraint) -> frozenset | None:
        if isinstance(constraint, RealComponents):
            return _seen(constraint.of("base"), base)
        if isinstance(constraint, SingleValue) and isinstance(constraint.value, (float, Decimal)):
            key = real_key(constraint.value)
            return None if "*" in key else frozenset((key,))
        return None

    return _seen(kind.constraint, element)


def _one_base(kind: Primitive) -> int | None:
    """The base of every number a REAL has, None where it has numbers of both, or of neither."""
    bases = {2, 10} & (_reals(kind) or {2, 10})
    return bases.pop() if len(bases) == 1 else None


def _held_real(kind: Primitive, value):
    """`value`, a REAL, once it is one that the constraints JER sees leave the type: what JSON has for
    another is that of another value (§23.1.4), or of another alternative (§19.2.2)."""
    problem = real_violation(value)
    if not problem:
        seen, number = _reals(kind), "*" in real_key(value)
        what = (10 if isinstance(value, Decimal) else 2) if number else real_key(value)
        if seen is not None and what not in seen:
            only = _one_base(kind)
            problem = f"{real_notation(value)} is no value of {kind.constraint}"
            if number and only:
                problem = (
                    f"{real_notation(value)} is not base {only}, which every number of the type is: "
                    f"its JSON number would be read back as another value"
                )
    if problem:
        raise Asn1Error(f"{kind.name}: {problem}")
    return value


def _encode_real(kind: Primitive, value) -> str:
    """§23. A float is a base-2 value, which §23.1.2 sends straight to §23.3, and a Decimal a
    base-10 one, which §23.4's `{"base10Value": …}` object tells from it: §23.1.3-§23.1.5 leave
    the object out where the effective value constraint of the *base* admits base 10 alone.
    """
    _held_real(kind, value)
    only = _one_base(kind)
    if isinstance(value, Decimal):
        negative, digits, exponent = base10_parts(value)
        number = str(Decimal((int(negative), tuple(map(int, digits)), exponent)))
        return number if only else "{" + _string("base10Value") + ":" + number + "}"
    number = value
    if number != number:  # §23.1.1 with Table 2
        return _string("NaN")
    if number == float("inf"):
        return _string("INF")
    if number == float("-inf"):
        return _string("-INF")
    if number == 0.0:
        # Table 2 spells minus zero as a string; plus zero is §23.1.2's "the real value
        # is 0", which is a JSON number.
        import math

        return _string("-0") if math.copysign(1.0, number) < 0 else "0"
    # §23.3: "a JSON number denoting the value". `repr` gives the shortest round-tripping
    # decimal; JSON has no `inf`/`nan` literals, both already handled above.
    return repr(number)


def _has_containing(kind: Primitive, opts: "_Opts") -> bool:
    """§24.1, §25.1 — whether a string is written as what it contains: where its contents constraint is
    JER-visible (§7.2.1 e), but not where a SIZE fixes its length in bits, nor under BASE64, which each
    clause asks first."""
    if not own_contents(kind):
        return False
    if kind.universal == Universal.BIT_STRING:
        low, high = _bitstring_size(kind)
        return low is None or low != high
    return _instruction(opts, kind, Base64) is None


def _containing(inner: str) -> str:
    """§24.4, §25.4: the member `containing`, which this rail writes for a string with a JER-visible
    contents constraint; the octets are the sender's other option."""
    return "{" + _string("containing") + ":" + inner + "}"


def _encode_contained(kind: Primitive, value, opts: "_Opts", node) -> str:
    """The JSON text of what a string with a JER-visible contents constraint contains (§7.2.1 e)."""
    found = opts.read and opts.read.inside.get((id(node), id(kind)))
    if found:
        of, inside, at = found
        return _encode(of, inside, opts, at)
    return _encode(kind.contains, contained_value(kind, value), replace(opts, held=True))


def _encode_bitstring(kind: Primitive, value, opts: "_Opts", node=None) -> str:
    """§24. The one place a SIZE constraint reaches a JER encoder (§7.2.1 a))."""
    low, high = _bitstring_size(kind)
    if own_contents(kind):
        inner = _encode_contained(kind, value, opts, node)
        if _has_containing(kind, opts):  # §24.1 b), after a)
            return _containing(inner)
        value = BitString(inner.encode("utf-8"), 0)  # its bits are that encoding (X.682 11.4)
    value = string_octets(kind, value, BER)
    if not isinstance(value, BitString):
        raise Asn1Error(f"{kind.name}: expected BitString, got {type(value).__name__}")
    if padding_set(value):
        raise Asn1Error(f"{kind.name}: a padding bit is set (X.697 24.2.1)")
    if kind.named_bits:
        # X.680 22.7, §24.2.2: the fewest 0 bits at the end that the sizes seen here allow. One with a marker is not
        # seen (§7.2.2 g), so that a version of the type with other additions writes the value as this one does.
        short = trimmed_bits(value)
        value = widened_bits(short, size_carrying(sizes_seen(kind.constraint), short.bit_length))
    _hold_size(kind, value.bit_length)
    if low is not None and low == high:  # §24.1 a) -> §24.2
        return _string(_hex(bytes(value.octets)))
    # §24.3: a JSON object carrying the octets and the true bit length.
    return (
        "{"
        + _string("value")
        + ":"
        + _string(_hex(bytes(value.octets)))
        + ","
        + _string("length")
        + ":"
        + _integer(value.bit_length, kind.name)
        + "}"
    )


def _hold_size(kind: Primitive, bits: int) -> None:
    """A BIT STRING is held to its effective size constraint (§7.2.8) by the encoder and by the decoder: what no
    encoder writes no decoder reads. The sizes of the other types are not seen here (§7.2.2 h)."""
    problem = size_violation(kind.constraint, bits, "bits")
    if problem:
        raise Asn1Error(f"{kind.name}: {problem} (X.697 24.1)")


def _bitstring_size(kind: Primitive) -> tuple[int | None, int | None]:
    """§7.2.8 — the effective size constraint, which is made as the one of OER (X.696 8.2.3 to 8.2.8).

    An extensible constraint is not seen (§7.2.2 g), so that a `BIT STRING (SIZE (10, ...))` has no fixed
    size, whatever its root has. Of constraints one after another, each is asked on its own (§7.2.3): one
    with a marker that comes last is not seen, and those before it are; and the marker of one before the
    last says nothing. PER asks another question, of what the whole series is (X.691 10.3.10).
    """
    return effective_size_constraint(kind.constraint)


def _encode_octetstring(kind: Primitive, value, opts: "_Opts", node=None) -> str:
    """§25. Note what is absent: no SIZE is consulted, because §7.2.2 h) excludes it."""
    if own_contents(kind):
        inner = _encode_contained(kind, value, opts, node)
        if _has_containing(kind, opts):  # §25.1 b), after a)
            return _containing(inner)
        value = inner.encode("utf-8")  # its octets are that encoding (X.682 11.4)
    value = string_octets(kind, value, BER)
    if not isinstance(value, (bytes, bytearray)):
        raise Asn1Error(f"{kind.name}: expected bytes, got {type(value).__name__}")
    if _instruction(opts, kind, Base64) is not None:  # §25.1 a) -> §25.2
        # RFC 2045 §6.8, but with no limit of 76 characters to a line: `b64encode`, and not
        # `encodebytes`, which folds there.
        return _string(_base64.b64encode(bytes(value)).decode("ascii"))
    return _string(_hex(bytes(value)))  # §25.3


def _oid_text(kind: Primitive, value) -> str:
    """§32/§33 — the `XMLObjectIdentifierValue` production, i.e. dot-separated numbers."""
    if isinstance(value, str):
        arcs = dotted_arcs(kind.name, value)
    elif isinstance(value, (tuple, list)):
        arcs = tuple(value)
    else:
        raise Asn1Error(f"{kind.name}: expected a tuple of arcs, got {type(value).__name__}")
    _hold_arcs(kind, arcs)
    return ".".join(map(integer_text, arcs))


def _hold_arcs(kind: Primitive, arcs: tuple) -> None:
    """The value a JSON string spells is one of the type's, reading and writing (`oid_violation`)."""
    problem = oid_violation(arcs, relative=kind.universal == Universal.RELATIVE_OID)
    if problem:
        raise Asn1Error(f"{kind.name}: {problem}")


def _encode_components(kind, value, opts: "_Opts", node=None) -> str:
    """§27 for a sequence, and §29 for a set, which has no ARRAY (§14.2) and is encoded as a
    sequence is. So are the types of §36, §37 and §39, each as the sequence that X.680 36.5, X.691 29.1
    and X.680 44.5 have for it (`pdv`)."""
    value = placed(kind, require_components(kind, value), TEXT)
    components = _flatten(kind.components)
    unknown = unknown_components(components, value)
    if unknown:
        raise Asn1Error(f"{kind.name}: unknown component(s) {value_shown(unknown)}")
    _hold_components(kind, value)
    if _instruction(opts, kind, Array) is not None:
        return _encode_array(kind, value, opts, node)  # §27.1 -> §27.2
    there = {} if node is None else dict(node.members)
    # A member that no value has can be there as `null` alone, which the canonical rule leaves out (§27.3.4).
    there.pop(NEVER_PRESENT.get(pdv_name(kind)), None)
    members: list[str] = []
    at = 0  # where among the members those of a later version come
    for index, comp in enumerate(components):
        name = _member_name(opts, comp)
        text = _component_text(kind, comp, value, opts, there.pop(name, None))
        if text is not None:
            members.append(f"{_string(name)}:{text}")
        if index < insertion_point(kind):
            at = len(members)
    if there:  # what this version does not name
        opts.read.later += len(there)
        members[at:at] = [
            or_mark(opts.read, lambda n, item: f"{_string(n)}:{_written(item)}", *member)
            for member in there.items()
        ]
    return "{" + ",".join(members) + "}"


def _hold_components(kind, value: dict, later: bool = False) -> None:
    """What the components of a SEQUENCE or SET are held to together: the additions, with others of a later
    version there or not, and what §37.2 has of X.691 29 for an EXTERNAL."""
    violation = additions_violation(kind, value, later) or external_violation(kind, value)
    if violation:
        raise Asn1Error(violation)


def _component_text(kind, comp: Component, value: dict, opts: "_Opts", node) -> str | None:
    """The JSON text of one component of `value`, None for one that is left out: absent, or, in the
    canonical profile, at its DEFAULT. X.697 has no rule for that, and the profile follows X.690 §11.5
    (`JerRules`). A value that is its DEFAULT but for what a later version of its type names is another
    value to that version, and is written.

    BASIC-JER leaves out an extension addition at its DEFAULT, which is not there (`additions_violation`).
    With a mandatory addition before it absent, an earlier version, which does not know this one, would
    refuse a text that has it (X.680 25.15)."""
    if comp.name not in value:
        if comp.optional or comp.has_default:
            return None
        raise Asn1Error(f"{kind.name}: component {comp.name!r} is mandatory")
    item = value[comp.name]
    left_out = (opts.rules is JerRules.CANONICAL or comp.extension) and holds_default(comp, item)
    if left_out and node is None:  # JSON's null, which has nothing in it, or no JSON value
        return None
    later = opts.read and opts.read.later
    text = _encode(comp.type, item, opts, node)
    if text == "null" and (comp.optional or comp.has_default) and not _may_be_null(comp.type, opts):
        raise Asn1Error(
            f"{kind.name}: the value of {comp.name!r} is none of its type, and JSON's null says that "
            f"the component is absent (27.2.1, 27.3.4)"
        )
    return None if left_out and opts.read.later == later else text


def _member_name(opts: "_Opts", comp: Component) -> str:
    """§27.3.2 a) / §31.3.2 a) — the identifier, or the name a NAME instruction produces.

    Looked up against the COMPONENT, not against its type: §9.9 excludes NAME from the
    instructions a `typereference` inherits, so two components referencing one assigned type
    must be able to carry different member names.
    """
    instruction = _instruction(opts, comp, Name)
    return instruction.applied(comp.name) if instruction else comp.name


def _array_order(kind) -> list[Component]:
    """§27.2.1's order of a sequence's components: the extension root as written, on both sides of the
    additions, and then the additions, a version bracket's members among them."""
    return sorted(_flatten(kind.components), key=lambda comp: comp.extension)


def _encode_array(kind, value, opts: "_Opts", node=None) -> str:
    """§27.2 — a JSON array with one element per component, positional rather than named.

    A component absent from the value is the JSON token `null`, which is why §14.2 forbids
    an optional component that could *itself* produce `null`: the two would be
    indistinguishable, and the array has no names to tell them apart. The elements that a later
    version of the type added come last.
    """
    ordered = _array_order(kind)
    there = [] if node is None else node
    elements: list[str] = []
    for at, comp in enumerate(ordered):
        text = _component_text(kind, comp, value, opts, there[at] if at < len(there) else None)
        elements.append("null" if text is None else text)
    for item in there[len(ordered) :]:
        opts.read.later += item is not None
        elements.append(or_mark(opts.read, _written, item))
    if opts.rules is JerRules.CANONICAL:
        # §27.2.2: a sender may leave any number of `null`s out at the end. The canonical profile
        # leaves out each, a mandatory NULL's too, as it leaves out a component at its DEFAULT.
        while elements and elements[-1] == "null":
            elements.pop()
    return "[" + ",".join(elements) + "]"


def _encode_list(kind, value, opts: "_Opts", node=None, *, sort: bool) -> str:
    """§28 for a sequence-of (order preserved) and §30.2 for a set-of (order free)."""
    require_items(kind, value)
    if isinstance(kind, SetOf) and _instruction(opts, kind, ObjectAs) is not None:
        return _encode_object_map(kind, value, opts, node)  # §30.1 -> §30.3
    there = repeat(None) if node is None else node
    items = [_encode(kind.element, item, opts, at) for item, at in zip(value, there)]
    if sort:
        items.sort()
    return "[" + ",".join(items) + "]"


def _encode_object_map(kind: SetOf, value, opts: "_Opts", node=None) -> str:
    """§30.3 — a set-of of two-component sequences as a JSON object, i.e. a map: one member for each
    item, so that a key two items have is a name two members have.

    §30.3.2 a): the member NAME is the JER encoding of the first component's value, and
    §17.2 is what makes that legal — the first component is restricted to a string type or
    an enumerated type, both of which encode as a JSON string, and ECMA-404 clause 6 admits
    nothing else as a member name. So the quotation marks are already there and the encoded
    key is spliced in whole rather than re-quoted.
    """
    of = resolve(kind.element)
    both = _flatten(of.components)
    there = repeat((None, None)) if node is None else node.members
    members: list[str] = []
    for item, pair in zip(value, there):
        item = placed(of, require_components(of, item), TEXT)
        unknown = unknown_components(both, item)
        if unknown:
            raise Asn1Error(f"{of.name}: unknown component(s) {value_shown(unknown)}")
        for comp in both:
            if comp.name not in item:
                raise Asn1Error(f"{of.name}: component {comp.name!r} is mandatory")
        members.append(
            ":".join(_encode(comp.type, item[comp.name], opts, at) for comp, at in zip(both, pair))
        )
    if opts.rules is JerRules.CANONICAL:
        members.sort()  # §30.3.3 leaves order free
    return "{" + ",".join(members) + "}"


def _encode_choice(kind: Choice, value, opts: "_Opts", node=None) -> str:
    """§31.3 — a JSON object with exactly one member, named for the chosen alternative."""
    if not (isinstance(value, tuple) and len(value) == 2):
        raise Asn1Error(
            f"{kind.name}: value must be an (alternative, value) pair, got {type(value).__name__}"
        )
    chosen, payload = value
    if isinstance(chosen, Later):
        return _encode_later(kind, chosen, payload, opts, node)
    for alt in _flatten(kind.alternatives):
        if alt.name == chosen:
            if _instruction(opts, kind, Unwrapped) is not None:
                # §31.2: the encoding of the alternative and nothing that names it (`_decode_unwrapped`).
                return _encode(alt.type, payload, opts, node)
            if node is not None:
                ((_name, node),) = node.members
            return (
                "{"
                + _string(_member_name(opts, alt))
                + ":"
                + _encode(alt.type, payload, opts, node)
                + "}"
            )
    raise Asn1Error(f"{kind.name}: {value_shown(chosen)} is not an alternative")


def _encode_later(kind: Choice, later: Later, payload, opts: "_Opts", node) -> str:
    """The alternative that a later version of `kind` added: a member as any other is (§31.3), or, of a CHOICE that is
    UNWRAPPED, a JSON value that is of no alternative here (§31.2)."""
    unwrapped = _instruction(opts, kind, Unwrapped) is not None
    if node is None:
        ours = [] if unwrapped else [_member_name(opts, alt) for alt in _flatten(kind.alternatives)]
        hold_later(kind, later, opts.syntax, type(None) if unwrapped else str, ours)
        text = _later_text(kind, later, later_octets(kind, payload), opts)
    else:
        text = _written(node if unwrapped else node.members[0][1])
    return text if unwrapped else "{" + _string(later.key) + ":" + text + "}"


def _later_text(kind: Choice, later: Later, octets: bytes, opts: "_Opts") -> str:
    """The JSON text of `octets`, held to what a decoder of these rules has of the alternative `later`: one JSON
    value, which under CANONICAL is as `_written` has it, and in a CHOICE that is UNWRAPPED is of none that this
    version names."""
    try:
        text = octets.decode("utf-8")
        node = _parse(text)
        written = _written(node)
    except (UnicodeDecodeError, Asn1Error) as error:
        raise Asn1Error(f"{kind.name}: {later}: its octets are no JSON text: {error}") from None
    if opts.rules is JerRules.CANONICAL and text != written:
        why = "its octets are the alternative's CANONICAL-JER, and these are not"
    elif later.key is None and (alt := _alternative_of(node, kind, opts)) is not None:
        why = f"its octets are a value of {alt.name!r}, which this version has"
    else:
        return written
    raise Asn1Error(f"{kind.name}: {later}: {why} (X.680 6)")


def _encode_open_type(kind: OpenType, value, opts: "_Opts", node=None) -> str:
    """§41 — the encoding of the value that the open type holds.

    JER offers no hexadecimal fallback the way XER's §8.5 does, so an open type is
    encodable exactly when its X.682 §10.19 table resolves it, or its constraint names its type (X.680
    §51.6). Refusing otherwise is the only honest option: there is no spelling for "some octets whose
    type I do not know".
    """
    found = opts.read and opts.read.inside.get((id(node), id(kind)))
    if found:
        of, inside, at = found
        return _encode(of, inside, opts, at)
    typed = typed_value(kind, value)
    if typed is None:
        raise _no_type(kind)
    _hold_one_way(kind, ways_told(kind, value), opts)
    return _encode(*typed, replace(opts, held=True))


def _hold_one_way(kind: Asn1Type, ways: tuple, opts: "_Opts") -> None:
    """§13.3.3: a type in a table constraint or in a type constraint is encoded by its own final instructions, so
    where an open type is told its type in several `ways`, they have to be the same in all."""
    if opts.instructions is None:
        return
    if not all(opts.instructions.same(ways[0].type, way.type) for way in ways[1:]):
        raise Asn1Error(
            f"JER: {kind.name}: its table, or its constraint, has the type of the value with several sets of "
            f"encoding instructions, and nothing says which one its encoding goes by (X.697 13.3.3)"
        )


def _no_type(kind: OpenType) -> Asn1Error:
    return Asn1Error(
        f"JER: 41 encodes an open type AS its contained type, and {kind.name} could "
        f"not be resolved by its table (X.682 10.19) nor by a type constraint (X.680 51.6); JER "
        f"has no hexadecimal alternative to fall back to"
    )


@one_message
def encode_jer(
    kind: Asn1Type,
    value,
    *,
    rules: JerRules = JerRules.CANONICAL,
    instructions: "JerInstructions | None" = None,
) -> bytes:
    """Encode `value` as a complete JER encoding of `kind` (§7.6.2), with the instructions that its module
    gives it (`as_written`), and those of the caller after them where there are some.

    The result is octets, the JSON text in UTF-8: those are the complete encoding of a value
    (§7.6.2), not the character string.
    """
    instructions = _instructions_of(kind, instructions)
    with in_force(instructions):
        return _encode(kind, value, _Opts(rules, instructions)).encode("utf-8")


def _instructions_of(
    kind: Asn1Type, instructions: "JerInstructions | None"
) -> "JerInstructions | None":
    """The instructions that `kind` is encoded with, held to their restrictions: `instructions`, which know what its module
    gives it, or that alone (`as_written`)."""
    if instructions is None:  # what is no type at all is for the codec to refuse
        return as_written(kind) if isinstance(kind, Asn1Type) else None
    instructions.hold(kind)
    return instructions


#: The instructions of the encoding that is being written or read (`in_force`).
_IN_FORCE: contextvars.ContextVar = contextvars.ContextVar("bcir_jer_instructions", default=None)


@contextlib.contextmanager
def in_force(instructions: "JerInstructions | None"):
    """While an encoding with `instructions` is written or read: what a string in it contains that is
    ENCODED BY JER has the final ones of its types too (§13.3.3), and comes by way of `CARRIERS`."""
    before = _IN_FORCE.set(instructions)
    try:
        yield
    finally:
        _IN_FORCE.reset(before)


# --- decoding ----------------------------------------------------------------------------


class _Raw:
    """A JSON number kept as its source lexeme.

    `json` hands back an `int` or a `float`, and both lose what §21 needs: whether the text
    had a fractional part or an exponent, which §21 forbids for an integer. Keeping the
    lexeme is what lets `1.0` be refused where `1` is accepted.

    Deliberately NOT a `str` subclass. It would be the convenient spelling, and it would
    silently make every "is this a JSON string?" check in this decoder accept a JSON number
    -- so `3.5` would satisfy §23.2's Table 2 lookup, §38.1's character string and §32's
    object identifier alike. The type distinction between a JSON number and a JSON string
    is load-bearing throughout clause 20-41, so it is kept in the Python types too.
    """

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


class _Object:
    """A JSON object as its text has it: the members in their order, a repeated name among them, as
    ECMA-404 permits. A map has one member for each item of its SET OF (§30.3.1), so that two items
    of one key repeat a name; everywhere else `_members` refuses it."""

    __slots__ = ("members",)

    def __init__(self, members: list) -> None:
        self.members = members


def _members(node, kind, clause: str) -> dict:
    """The members of a JSON object that names each of them once.

    `json`'s default keeps the last occurrence silently, which would let a peer hide one
    value behind another in an encoding that hashes differently but decodes identically.
    """
    members = _want(node, _Object, kind, "a JSON object", clause).members
    named = dict(members)
    if len(named) != len(members):
        seen: set = set()
        twice = next(name for name, _item in members if name in seen or seen.add(name))
        raise Asn1Error(f"JER: member {twice!r:.80} appears more than once in one object")
    return named


def _constant(name: str):
    """`json` accepts the non-standard `NaN`, `Infinity` and `-Infinity` literals.

    None of them is JSON (ECMA-404 clause 8 has no such token), and §23.2 spells those
    values as the *strings* "NaN", "INF" and "-INF". Accepting the literals would admit an
    encoding no conforming JER encoder can produce.
    """
    raise Asn1Error(
        f"JER: {name!r} is not a JSON token (ECMA-404 8); 23.2 spells the special real "
        f"values as JSON strings"
    )


def _parse(text: str):
    try:
        return json.loads(
            text,
            parse_int=_Raw,
            parse_float=_Raw,
            parse_constant=_constant,
            object_pairs_hook=_Object,
        )
    except json.JSONDecodeError as error:
        raise Asn1Error(f"JER: not a JSON text (ECMA-404): {error}") from None


#: The escape of one half of a surrogate pair (§7.6.3), whose other half may stand beside it.
_HALF = re.compile(r"\\u[dD][89a-fA-F]")


def _hold_characters(node) -> None:
    """Refuse half of a surrogate pair that stands alone in a string or in a name: an escape can say it, and it
    has no UTF-8 encoding (§7.6.2). In what only a later version of a type names, nothing else looks for one."""
    todo = [node]
    while todo:
        item = todo.pop()
        if isinstance(item, str):
            _string(item)
        elif isinstance(item, list):
            todo += item
        elif isinstance(item, _Object):
            todo += [part for member in item.members for part in member]


def _decode(node, kind: Asn1Type, opts: "_Opts"):
    if isinstance(kind, Primitive):
        return _decode_primitive(node, kind, opts)
    if isinstance(kind, (Sequence, Set)):
        return _decode_components(node, kind, opts)
    if isinstance(kind, (SequenceOf, SetOf)):
        return _decode_list(node, kind, opts)
    if isinstance(kind, Choice):
        return _decode_choice(node, kind, opts)
    if isinstance(kind, OpenType):
        return _decode_open_type(node, kind, opts)
    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("JER", kind, _decode, node, kind.resolved(), opts)
    raise Asn1Error(f"JER: no decoding for schema type {type(kind).__name__}")


def _want(node, want: type, kind, what: str, clause: str):
    if not isinstance(node, want) or (want is not bool and isinstance(node, bool)):
        raise Asn1Error(
            f"{getattr(kind, 'name', kind)}: expected {what} ({clause}), got {_describe(node)}"
        )
    return node


def _describe(node) -> str:
    if node is None:
        return "the JSON token null"
    if isinstance(node, bool):
        return f"the JSON token {'true' if node else 'false'}"
    if isinstance(node, _Raw):
        return f"the JSON number {node.text:.80}"
    if isinstance(node, str):
        return "a JSON string"
    if isinstance(node, list):
        return "a JSON array"
    return "a JSON object"


def _decode_integer(node, kind) -> int:
    """§21 — no fractional part, no exponent, no superfluous leading zeros."""
    text = _want(node, _Raw, kind, "a JSON number", "21").text
    if "." in text or "e" in text or "E" in text:
        raise Asn1Error(
            f"{kind.name}: 21 requires an integer to be a JSON number with no fractional part "
            f"and no exponent; got {text:.80}"
        )
    return decimal_integer(text)


def _decode_real(node, kind: Primitive) -> float | Decimal:
    """§23: Table 2's strings, §23.3's number for a base-2 value and §23.4's object for a base-10
    one, or a number alone where every number of the type is of one base."""
    only = _one_base(kind)
    if isinstance(node, str):
        if node not in _SPECIAL_REALS:
            raise Asn1Error(
                f"{kind.name}: {node!r:.80} is not one of Table 2's special real values"
            )
        return _SPECIAL_REALS[node]
    if isinstance(node, _Object):  # §23.4
        if only:
            raise Asn1Error(
                f"{kind.name}: 23.4's object tells a base-10 value from a base-2 one, and every "
                f"number of this type is base {only}: it is a JSON number (23.3)"
            )
        members = _members(node, kind, "23.4")
        if list(members) != ["base10Value"]:
            raise Asn1Error(
                f"{kind.name}: 23.4 gives a real object exactly one member named "
                f'"base10Value"; got {value_shown(sorted(members))}'
            )
        written = _want(members["base10Value"], _Raw, kind, "a JSON number", "23.4").text
        value = base10_value(written)
        if not value:
            raise Asn1Error(
                f"{kind.name}: 23.1.2 encodes 0 as a JSON number, whatever the base, and no zero "
                f"as an object"
            )
        return value
    written = _want(node, _Raw, kind, "a JSON number", "23.3").text
    # A JSON number is no minus zero, which Table 2 writes as a string: `-0` denotes 0.
    return (base10_value(written) if only == 10 else binary64(written)) or 0.0


def _decode_primitive(node, kind: Primitive, opts: "_Opts"):
    universal = kind.universal

    if universal == Universal.BOOLEAN:  # §20
        return _want(node, bool, kind, "the JSON token true or false", "20")

    if universal == Universal.INTEGER:  # §21
        return _decode_integer(node, kind)

    if universal == Universal.ENUMERATED:  # §22
        name = _want(node, str, kind, "a JSON string", "22.1")
        if not kind.enum_items():
            raise Asn1Error(
                f"{kind.name}: ENUMERATED has no enumeration, so {name!r:.80} cannot be "
                f"mapped to a value (22.2)"
            )
        for item, number in kind.enum_items():  # §22.2
            if _item_text(opts, kind, item) == name:
                return number
        if kind.enum_extensible:
            return Later(opts.syntax, name)
        raise Asn1Error(f"{kind.name}: {name!r:.80} is not an enumeration identifier")

    if universal == Universal.REAL:  # §23
        return _held_real(kind, _decode_real(node, kind))

    if universal == Universal.NULL:  # §26
        if node is not None:
            raise Asn1Error(
                f"{kind.name}: expected the JSON token null (26), got {_describe(node)}"
            )
        return NULL

    if universal == Universal.BIT_STRING:  # §24
        return _decode_bitstring(node, kind, opts)

    if universal == Universal.OCTET_STRING:  # §25
        return _decode_octetstring(node, kind, opts)

    if universal in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):  # §32, §33
        relative = universal == Universal.RELATIVE_OID
        text = _want(node, str, kind, "a JSON string", "33" if relative else "32")
        arcs = xml_arcs(kind.name, text, relative=relative)
        _hold_arcs(kind, arcs)
        # An `Oid` or `RelativeOid`, the value model's on every rail (see per.py's decoder).
        return RelativeOid(arcs) if relative else Oid(arcs)

    if universal in _TEXT_STRINGS:  # §38.1
        return _held_text(kind, _want(node, str, kind, "a JSON string", "38.1"))

    if universal in _OCTET_STRINGS:  # §38.2: the hex of X.690 8.23.5's octets, read as text
        from .values import decode_string_octets

        return decode_string_octets(
            universal, _unhex(_want(node, str, kind, "a JSON string", "38.2"), kind)
        )

    if universal in _TIME_STRINGS:  # §40
        text = _want(node, str, kind, "a JSON string", "40")
        if universal not in TIME_TYPES:  # §34, §35
            text = xml_iri(text)
        return _time_text(kind, text, JerRules.BASIC, opts.held)

    raise Asn1Error(f"JER: no decoding for UNIVERSAL {int(universal)} in this rail")


_HEXADECIMAL = re.compile("(?:[0-9A-Fa-f]{2})*")


def _unhex(text: str, kind) -> bytes:
    """§24.2.1, §25.3: pairs of hexadecimal digits and nothing else (`bytes.fromhex` passes over white
    space)."""
    if not _HEXADECIMAL.fullmatch(text):
        raise Asn1Error(
            f"{kind.name}: {text!r:.80} is not an even number of hexadecimal digits "
            f"({'24.2.1' if kind.universal == Universal.BIT_STRING else '25.3'})"
        )
    return bytes.fromhex(text)


def _unbase64(text: str, kind) -> bytes:
    """§25.2: RFC 2045 §6.8's encoding, whose lines may be of any length here, so that a sender may
    break them anywhere: a carriage return and a line feed are passed over. Any other character that
    is none of its 65 is refused, and so are bits after the last octet that are not zero. No sender
    writes either, though that RFC has its own decoders pass over such characters."""
    whole = text.replace("\r", "").replace("\n", "")
    try:
        octets = _base64.b64decode(whole)
    except ValueError:  # of a wrong length, or a character outside ASCII
        octets = None
    if octets is None or _base64.b64encode(octets) != whole.encode():
        raise Asn1Error(f"{kind.name}: {text!r:.80} is not Base64 (25.2, RFC 2045 6.8)")
    return octets


def _decode_contents(node, kind: Primitive, opts: "_Opts", inner):
    """What the string that `node` is contains, from the JSON value `inner` that is its encoding: the
    member `containing` of §24.4 and §25.4 has it as it is, and the octets of the other forms are its
    text (X.682 11.4).

    The model holds such a value as the contained value's octets, so decoding the JSON form
    means re-encoding what it denotes. Sound because those octets are canonical (DER) by
    construction, and the JSON -- not some earlier octet string -- is what the peer sent. Where a later
    version added something in it, it is held as itself (`from_contents`).
    """
    return from_contents(kind, _reader(node, kind, opts, inner))


def _reader(node, kind, opts: "_Opts", inner):
    """What reads `inner`, the encoding of what the string or open type `kind` holds at `node`, as a
    value of the type told it. A CANONICAL decode keeps note of it (`Read.inside`)."""

    def read(of: Asn1Type, ways: tuple):
        _hold_one_way(kind, ways, opts)
        value = _decode(inner, of, replace(opts, held=True))
        if opts.read:
            opts.read.inside[id(node), id(kind)] = (of, value, inner)
        return value

    return read


def _contained_text(octets: bytes, kind: Primitive):
    """The JSON value whose text a string's octets are."""
    try:
        return _parse(octets.decode("utf-8"))
    except (UnicodeDecodeError, Asn1Error) as error:
        raise Asn1Error(
            f"{kind.name}: the octets are no JER encoding of what the string contains "
            f"(X.682 11.4): {error}"
        ) from None


def _member_containing(node: _Object, kind: Primitive):
    members = _members(node, kind, "25.4")
    if list(members) != ["containing"]:
        raise Asn1Error(
            f"{kind.name}: 25.4 gives a contents-constrained value exactly one member "
            f'named "containing"; got {value_shown(sorted(members))}'
        )
    return members["containing"]


def _decode_octetstring(node, kind: Primitive, opts: "_Opts"):
    """§25: Base64 where that is the final instruction, or else the member `containing` or
    hexadecimal digits, of which the first is for a JER-visible contents constraint alone."""
    if isinstance(node, _Object) and _has_containing(kind, opts):  # §25.4
        return _decode_contents(node, kind, opts, _member_containing(node, kind))
    base64 = _instruction(opts, kind, Base64) is not None
    text = _want(node, str, kind, "a JSON string", "25.2" if base64 else "25.3")
    octets = _unbase64(text, kind) if base64 else _unhex(text, kind)
    if not own_contents(kind):
        return octets
    return _decode_contents(node, kind, opts, _contained_text(octets, kind))


def _decode_bitstring(node, kind: Primitive, opts: "_Opts"):
    if (
        isinstance(node, _Object)
        and any(name == "containing" for name, _item in node.members)
        and _has_containing(kind, opts)
    ):  # §24.4
        return _decode_contents(node, kind, opts, _member_containing(node, kind))
    bits = _decode_bits(node, kind)
    if not own_contents(kind):
        return bits
    if bits.unused:
        raise Asn1Error(f"{kind.name}: a complete encoding is whole octets (X.682 11.4)")
    return _decode_contents(node, kind, opts, _contained_text(bits.octets, kind))


def _decode_bits(node, kind: Primitive) -> BitString:
    low, high = _bitstring_size(kind)
    if isinstance(node, _Object):  # §24.3
        members = _members(node, kind, "24.3")
        if sorted(members) != ["length", "value"]:
            raise Asn1Error(
                f"{kind.name}: 24.3 gives a variable-size bitstring the members "
                f'"value" and "length"; got {value_shown(sorted(members))}'
            )
        if low is not None and low == high:
            raise Asn1Error(
                f"{kind.name}: the effective size constraint fixes the length at {low} bits, and "
                f"24.1 a) gives such a value 24.2's JSON string alone"
            )
        octets = _unhex(_want(members["value"], str, kind, "a JSON string", "24.3"), kind)
        bits = _decode_integer(members["length"], kind)
        if not 0 <= bits <= len(octets) * 8 or (len(octets) * 8 - bits) >= 8:
            raise Asn1Error(
                f'{kind.name}: "length" of {bits} bits does not match '
                f'{len(octets)} octet(s) of "value" (24.3)'
            )
        _hold_size(kind, bits)
        return _jer_bits(octets, len(octets) * 8 - bits, kind)
    text = _want(node, str, kind, "a JSON string", "24.2")  # §24.2
    if low is None or low != high:
        raise Asn1Error(
            f"{kind.name}: 24.1 c) gives a variable-size bitstring the 24.3 object form, "
            f"not a bare JSON string"
        )
    octets = _unhex(text, kind)
    if not low <= len(octets) * 8 < low + 8:
        raise Asn1Error(
            f"{kind.name}: the effective size constraint fixes the length at {low} bits, "
            f"which {len(octets)} octet(s) cannot carry (24.2)"
        )
    return _jer_bits(octets, len(octets) * 8 - low, kind)


def _jer_bits(octets: bytes, unused: int, kind) -> BitString:
    """§24's octets as a value. §24.2.1 has the bits after the last one zero, for every sender: a set
    one would be a second spelling of the value without it, as in OER (X.696 13.3.3)."""
    bits = BitString(octets, unused)
    if padding_set(bits):
        raise Asn1Error(f"{kind.name}: a padding bit is set (X.697 24.2.1)")
    return settled_bits(kind, bits)


def _decode_component(item, comp: Component, opts: "_Opts"):
    def read(held: bool):
        return _decode(item, comp.type, opts if held is opts.held else replace(opts, held=held))

    return held_component(comp, opts.held, read)


def _decode_components(node, kind, opts: "_Opts") -> dict:
    """§27.3 — a sender adds the members in any order (§27.3.3), so the decoder matches by name and
    never by position."""
    if _instruction(opts, kind, Array) is not None:
        return _decode_array(node, kind, opts)  # §27.2
    by_name = {_member_name(opts, comp): comp for comp in _flatten(kind.components)}
    never = NEVER_PRESENT.get(pdv_name(kind))
    out: dict = {}
    passed = False  # an addition of a later version is there
    for name, item in _members(node, kind, "27.3.1").items():
        comp = by_name.get(name)
        if comp is None:
            if name == never and item is None:
                continue  # §27.3.4: absent, as it is from every value (X.680 36.5, 44.5)
            if not kind.extensible:
                raise Asn1Error(
                    f"{kind.name}: member {name!r:.80} matches no component, and the type carries "
                    f"no extension marker"
                )
            # JSON tells where a member that this version does not name ends. A `null` one may be a
            # component that is absent.
            passed = passed or item is not None
        elif item is not None or not _written_absent(comp, opts):
            out[comp.name] = _decode_component(item, comp, opts)
    return _whole(kind, out, passed)


def _whole(kind, out: dict, passed: bool) -> dict:
    """The value of the SEQUENCE or SET `kind` whose components in a document are `out`, with the rest
    of them and with a later version's additions there or not (`passed`)."""
    for comp in _flatten(kind.components):
        if comp.name in out:
            continue
        if comp.has_default:
            out[comp.name] = comp.default  # X.680 §25.12
        elif not comp.optional:
            raise Asn1Error(f"{kind.name}: mandatory component {comp.name!r} is missing")
    opened(kind, out, TEXT)
    _hold_components(kind, out, passed)
    return out


def _written_absent(comp: Component, opts: "_Opts") -> bool:
    """§27.3.4: whether a member that is JSON's `null` says that the component is absent. It does where
    the definition marks that OPTIONAL or DEFAULT, which a mandatory extension addition is not."""
    marked = comp.origin or comp
    return (marked.optional or marked.has_default) and not _may_be_null(comp.type, opts)


def _may_be_null(kind: Asn1Type, opts: "_Opts") -> bool:
    """§14.2, §27.3.4: whether `null` can be the encoding of a value of the type, as far as this version
    of it tells (`_untold`)."""
    if _untold(kind, opts):
        return True
    value = _null_value(kind, opts)
    return value is not None and admits(kind, value)


def _null_value(kind: Asn1Type, opts: "_Opts", through=()):
    """The value whose encoding is `null`, or None: NULL's, or that of an alternative of a choice that is
    UNWRAPPED. Whether a constraint has it is another question, which is not of what JER sees."""
    kind = resolve(kind)
    if isinstance(kind, Primitive):
        return NULL if kind.universal == Universal.NULL else None
    if isinstance(kind, Choice) and _instruction(opts, kind, Unwrapped) is not None:
        for alt in () if id(kind) in through else _flatten(kind.alternatives):
            inner = _null_value(alt.type, opts, (*through, id(kind)))
            if inner is not None:
                return alt.name, inner
    return None


def _untold(kind: Asn1Type, opts: "_Opts") -> bool:
    """Whether a value of the type may have an encoding that this version knows nothing of: an open type's,
    and an extensible choice's that is UNWRAPPED, with which X.697 always names it."""
    kind = resolve(kind)
    return isinstance(kind, OpenType) or (
        isinstance(kind, Choice)
        and kind.extensible
        and _instruction(opts, kind, Unwrapped) is not None
    )


def _decode_array(node, kind, opts: "_Opts") -> dict:
    """§27.2 read back — positional, with `null` for an absent component.

    §27.2.2 lets a sender leave out any number of `null`s at the end, so a short array is not a
    truncated one: each element that it does not have is a `null`, an absent component's or the
    value of a mandatory one.
    """
    elements = _want(node, list, kind, "a JSON array", "27.2.1")
    ordered = _array_order(kind)
    later = elements[len(ordered) :]  # what a later version of the type added
    if later and not kind.extensible:
        raise Asn1Error(
            f"{kind.name}: the ARRAY encoding has {len(elements)} elements for {len(ordered)} "
            f"component(s), and the type carries no extension marker (27.2.1)"
        )
    out: dict = {}
    for at, comp in enumerate(ordered):
        element = elements[at] if at < len(elements) else None
        if element is None and (comp.optional or comp.has_default):
            continue  # §27.2.1: absent
        if at < len(elements) or _may_be_null(comp.type, opts):
            out[comp.name] = _decode_component(element, comp, opts)
    return _whole(kind, out, any(element is not None for element in later))


def _decode_list(node, kind, opts: "_Opts") -> list:
    if isinstance(kind, SetOf) and _instruction(opts, kind, ObjectAs) is not None:
        return _decode_object_map(node, kind, opts)  # §30.3
    items = _want(node, list, kind, "a JSON array", "28")
    return [_decode(item, kind.element, opts) for item in items]


def _decode_object_map(node, kind: SetOf, opts: "_Opts") -> list:
    """§30.3 read back — each member becomes one two-component sequence value, members of one name
    among them."""
    of = resolve(kind.element)
    both = _flatten(of.components)
    return [
        opened(of, {comp.name: _decode(at, comp.type, opts) for comp, at in zip(both, pair)}, TEXT)
        for pair in _want(node, _Object, kind, "a JSON object", "30.3.1").members
    ]


def _node_kind(node) -> str:
    """Which of §19.2.2's kinds of JSON value a parsed node is."""
    if node is None:
        return "null"
    if isinstance(node, bool):
        return "true" if node else "false"
    if isinstance(node, _Raw):
        return "number"
    if isinstance(node, str):
        return "string"
    if isinstance(node, list):
        return "array"
    return "object"


def _json_kinds(kind: Asn1Type, opts: "_Opts") -> frozenset:
    """Every kind of JSON value a type can produce, of the values that the constraints JER sees leave it
    — §19.2.2's discriminator.

    This is what makes the unwrapped encoding decodable at all: an unwrapped choice carries no
    name, so the *shape* of the JSON has to name the alternative. Anything this function gets
    wrong is a value silently decoded as the wrong alternative, which is why it is derived from
    the same branches the encoder takes rather than guessed at.

    A recursive unwrapped choice asks for its own kinds through its alternatives; the answer
    is the least fixpoint, so a type already being asked contributes nothing new.
    """
    if isinstance(kind, Reference):
        kind = resolve(kind)
        asking = _KINDS_IN_PROGRESS.get()
        if id(kind) in asking:
            return frozenset()
        token = _KINDS_IN_PROGRESS.set(asking | {id(kind)})
        try:
            return _json_kinds(kind, opts)
        finally:
            _KINDS_IN_PROGRESS.reset(token)
    if isinstance(kind, Primitive):
        universal = kind.universal
        if universal == Universal.BOOLEAN:
            return frozenset({"true", "false"})
        if universal == Universal.INTEGER:
            return frozenset({"number"})
        if universal == Universal.REAL:
            # §23.1.1 sends the four special values to a JSON string, §23.3 zero and a base-2 value
            # to a JSON number, and §23.4 a base-10 one to an object, unless every number is one.
            kinds = {"0": "number", 2: "number", 10: "number" if _one_base(kind) else "object"}
            seen = _reals(kind)
            return frozenset(kinds.get(one, "string") for one in (_REALS if seen is None else seen))
        if universal == Universal.NULL:
            return frozenset({"null"})
        if universal == Universal.BIT_STRING:  # §24.4 is an object too
            low, high = _bitstring_size(kind)
            return (
                frozenset({"string"}) if low is not None and low == high else frozenset({"object"})
            )  # §24.2 / §24.3
        if universal == Universal.OCTET_STRING:
            if _has_containing(kind, opts):
                return frozenset({"object", "string"})  # §25.4, §25.3
            return frozenset({"string"})
        return frozenset({"string"})  # every remaining type
    if isinstance(kind, (Sequence, Set)):
        return (
            frozenset({"array"})
            if _instruction(opts, kind, Array) is not None
            else frozenset({"object"})
        )
    if isinstance(kind, SequenceOf):
        return frozenset({"array"})
    if isinstance(kind, SetOf):
        return (
            frozenset({"object"})
            if _instruction(opts, kind, ObjectAs) is not None
            else frozenset({"array"})
        )
    if isinstance(kind, Choice):
        if _instruction(opts, kind, Unwrapped) is None:
            return frozenset({"object"})  # §31.3
        kinds: set = set()
        for alt in _flatten(kind.alternatives):
            kinds |= _json_kinds(alt.type, opts)
        return frozenset(kinds)
    raise Asn1Error("JER: 19.2.4 forbids an open type as an alternative of an unwrapped choice")


#: The types (by identity) whose JSON kinds are being computed: `_json_kinds` over a
#: recursive choice.
_KINDS_IN_PROGRESS: contextvars.ContextVar = contextvars.ContextVar(
    "bcir_jer_kinds_in_progress", default=frozenset()
)


def _decode_choice(node, kind: Choice, opts: "_Opts") -> tuple:
    """§31.3.1 — a JSON object with one member — or §31.2 when UNWRAPPED. One that a later version added has a name
    that is no other's, and its value's JSON text here (`Later`)."""
    if _instruction(opts, kind, Unwrapped) is not None:
        return _decode_unwrapped(node, kind, opts)
    members = _want(node, _Object, kind, "a JSON object", "31.3.1").members
    if len(members) != 1:
        raise Asn1Error(
            f"{kind.name}: 31.3.1 gives a choice value exactly one member; got {len(members)}"
        )
    ((name, item),) = members
    for alt in _flatten(kind.alternatives):
        if _member_name(opts, alt) == name:
            return (alt.name, _decode(item, alt.type, opts))
    if kind.extensible:
        return Later(opts.syntax, name), _written(item).encode("utf-8")
    raise Asn1Error(f"{kind.name}: {name!r:.80} matches no alternative")


def _decode_unwrapped(node, kind: Choice, opts: "_Opts") -> tuple:
    """§31.2 — the JSON value is the alternative's own, and nothing there names that one."""
    alt = _alternative_of(node, kind, opts)
    if alt is not None:
        return (alt.name, _decode(node, alt.type, opts))
    if kind.extensible:
        return Later(opts.syntax, None), _written(node).encode("utf-8")
    what = _describe(node)
    if isinstance(node, _Object):
        what += f" with the members {value_shown(sorted({name for name, _item in node.members}))}"
    raise Asn1Error(f"{kind.name}: no alternative of this unwrapped choice produces {what} (31.2)")


def _alternative_of(node, kind: Choice, opts: "_Opts") -> Component | None:
    """The alternative of a CHOICE that is UNWRAPPED that the JSON value `node` is of, None where it is of none that
    this version has. The restrictions of §19.2 leave one that it can be (`JerInstructions.hold`): for each kind of
    JSON value but the object there is one, and of two that are objects one has a member that the other has not. What
    a later version adds is held to them too, so that a value of a kind that an alternative here has is that one's,
    but for an object, whose names tell it where that one is of a type that they do tell (§19.2.3)."""
    shape = _node_kind(node)
    alternatives = [
        alt for alt in _flatten(kind.alternatives) if shape in _json_kinds(alt.type, opts)
    ]
    if shape == "object" and (
        len(alternatives) > 1 or (kind.extensible and all(map(_told_by_names, alternatives)))
    ):
        there = {name for name, _item in node.members}
        alternatives = [alt for alt in alternatives if _is_of(there, alt, opts)]
    return alternatives[0] if alternatives else None


def _told_by_names(alt: Component) -> bool:
    """Whether §19.2.3 lets another alternative that is a JSON object be beside `alt`, which is one."""
    of = resolve(alt.type)
    return _is_a(of, Sequence, Set) and not of.extensible


def _is_of(there: set[str], alt: Component, opts: "_Opts") -> bool:
    """Whether the names `there` are those of a value of the alternative `alt`, a SEQUENCE or SET with
    no extension marker (§19.2.3)."""
    names, mandatory = _told_by(resolve(alt.type), opts)
    return mandatory <= there <= names


def _decode_open_type(node, kind: OpenType, opts: "_Opts"):
    """§41: the value of the type that its constraint names, or that the components around it tell, which are not all
    read yet."""

    def untold(error: Asn1Error | None):
        raise error or _no_type(kind)

    return from_open(kind, _reader(node, kind, opts, node), untold)


@one_message
def decode_jer(
    data: bytes | str,
    kind: Asn1Type,
    *,
    rules: JerRules = JerRules.CANONICAL,
    instructions: "JerInstructions | None" = None,
) -> object:
    """Decode a complete JER encoding of `kind`.

    `rules` selects what the decoder *accepts*. `BASIC` reads every alternative that X.697 leaves
    a sender (§6.3). `CANONICAL` refuses each that the BCIR profile does not emit, so what is
    digested is what BCIR would have produced.
    """
    value, hold = whole_document(data, kind, rules, instructions)
    hold(value)
    return value


def whole_document(
    data: bytes | str,
    kind: Asn1Type,
    rules: JerRules,
    instructions: "JerInstructions | None" = None,
) -> tuple[object, Callable[[object], None]]:
    """`read_document`, of a document that stands alone: nothing around it tells more of its value."""
    instructions = _instructions_of(kind, instructions)
    with in_force(instructions):
        value, hold = read_document(data, kind, rules, instructions)
        return finished(kind, value, TEXT), hold


def read_document(
    data: bytes | str,
    kind: Asn1Type,
    rules: JerRules,
    instructions: "JerInstructions | None" = None,
) -> tuple[object, Callable[[object], None]]:
    """The value of a JER encoding of `kind`, with what waits for components around it `Unread`, and
    what refuses it, once that is read, where CANONICAL-JER writes the value in another way.

    A document is read as BASIC-JER, which has every spelling (§6.3), and the encoder alone says which
    is the canonical one: `_encode` writes the value again, with what only a later version of a type
    names where its encoder has it."""
    instructions = _instructions_of(kind, instructions)
    try:  # §7.6.2
        text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
        if not isinstance(text, str):
            raise Asn1Error("JER: expected bytes or str")
        text.encode("utf-8")
    except UnicodeError as error:
        raise Asn1Error(f"JER: the encoding is UTF-8 (7.6.2): {error}") from None
    node = _parse(text)
    if _HALF.search(text):
        _hold_characters(node)
    opts = _Opts(rules, instructions, Read() if rules is JerRules.CANONICAL else None)

    def hold(value) -> None:
        if opts.read:
            hold_spelling("JER", "CANONICAL-JER", _encode(kind, value, opts, node), text, opts.read)

    return _decode(node, kind, opts), hold


#: JER by its object identifier, as ENCODED BY names it (X.682 11.6): BCIR writes the one text of the
#: canonical profile, which has no identifier of its own (`JER_OID`), and reads every one.
CARRIERS = {
    JER_OID: TEXT._replace(
        name="JER",
        contents=TEXT,
        written=lambda kind, value: encode_jer(kind, value, instructions=_IN_FORCE.get()),
        read=lambda kind, octets: read_document(octets, kind, JerRules.BASIC, _IN_FORCE.get()),
    )
}


def _written(node) -> str:
    """A JSON value as CANONICAL-JER has one that no type here names: with no white space, with the
    escapes that JSON requires and no other, and with its members and numbers as they came. What nests
    in it is as deep as its sender chose, so that this keeps a stack of its own."""
    out: list[str] = []
    todo = [node]
    while todo:
        item = todo.pop()
        if isinstance(item, _Raw):
            out.append(item.text)
        elif isinstance(item, str):
            out.append(_string(item))
        elif isinstance(item, (list, _Object)):
            array = isinstance(item, list)
            out.append("[" if array else "{")
            todo.append(_Raw("]" if array else "}"))
            pairs = [("", each) for each in item] if array else item.members
            for at in range(len(pairs) - 1, -1, -1):
                name, inner = pairs[at]
                todo += (inner, _Raw(("," if at else "") + ("" if array else _string(name) + ":")))
        else:
            out.append("null" if item is None else "true" if item else "false")
    return "".join(out)


__all__ = [
    "JER_OID",
    "JER_OID_DESCRIPTOR",
    "Array",
    "Base64",
    "JerInstructions",
    "JerRules",
    "Name",
    "NameKeyword",
    "Not",
    "ObjectAs",
    "Text",
    "Unwrapped",
    "apply_name_keyword",
    "as_written",
    "decode_jer",
    "encode_jer",
]
