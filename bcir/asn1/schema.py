"""A minimal ASN.1 type model — enough to own the rules a schema-free walk cannot.

`der.py` checks every clause 10/11 rule that is visible in the octets alone. Two are
not, because they are stated in terms of the *type definition*:

* **§8.9.3** — a component referenced with OPTIONAL or DEFAULT may be absent, and if
  present must appear at the position the definition gives it. Without the definition
  a decoder cannot tell an omitted optional component from a misplaced one.
* **§11.5** — a DER encoder shall not emit a component whose value equals its DEFAULT.
  Without the definition there is no DEFAULT to compare against.

So this module carries just enough of X.680: a component list with tags, optionality
and defaults, and the SEQUENCE / SEQUENCE OF / CHOICE constructors the BCIR ABI
projection needs. It is not a general ASN.1 compiler and does not try to be — X.680's
information object classes (X.681), constraints (X.682) and parameterization (X.683)
are out of scope, and a type this module cannot express is a type the projection does
not use.

Tagging follows an IMPLICIT TAGS environment (X.690 §8.14.4): a context tag replaces
the base type's tag and the encoding stays primitive unless the base is constructed.
`explicit=True` on a component selects §8.14.3 instead, wrapping the base encoding in
a constructed tag.
"""

from __future__ import annotations

import contextvars
import reprlib
from dataclasses import dataclass, field, fields, replace
from dataclasses import field as _field  # OpenType has a member named `field`

from .codec import Strictness, from_tlv, require_null, to_tlv
from .der import set_of_ordered, tag_ordered
from .tags import Asn1Error, Tag, TagClass, Universal
from .tlv import DEFAULT_MAX_DEPTH, Tlv, decode_one, encode_tlv
from .values import BitString, padding_set, trimmed_bits, widened_bits

#: How many times one value may pass through a recursive type reference, on every encoding
#: rule and in both directions. A recursive type admits values of any depth; a codec that
#: follows attacker-chosen depth by recursion is a stack-exhaustion surface, and one that
#: follows a caller's cyclic value never returns. The bound is the constructed nesting the BER
#: reader follows (`tlv.DEFAULT_MAX_DEPTH`), so no rail admits a recursion every other rail
#: refuses for depth alone.
MAX_RECURSION = DEFAULT_MAX_DEPTH

_RECURSION_LEVEL = contextvars.ContextVar("bcir_asn1_recursion_level", default=0)


def through(rail: str, reference: "Reference", fn, *args, **kwargs):
    """`fn(*args, **kwargs)` one level deeper into the recursive `reference`, refused past
    MAX_RECURSION: the one guard every rail takes when it passes through a `Reference`
    (laws.md L14). The level is a context variable, restored on every exit, so concurrent
    codecs do not share a count and a refusal unwinds it. A plain call rather than a context
    manager: it runs once per level of every recursive value."""
    level = _RECURSION_LEVEL.get()
    if level >= MAX_RECURSION:
        raise Asn1Error(
            f"{rail}: {reference.target_name} recurses deeper than {MAX_RECURSION} levels, "
            f"the bound every rail keeps on a recursive type (the BER reader's nesting bound)"
        )
    token = _RECURSION_LEVEL.set(level + 1)
    try:
        return fn(*args, **kwargs)
    finally:
        _RECURSION_LEVEL.reset(token)


#: How many list elements that take no bits of it one message may have. A NULL, an empty SEQUENCE and,
#: in PER, any type of one value are encoded as nothing, so nothing a peer sends bounds how many of
#: them it claims: `SEQUENCE OF NULL` is a count of up to 2^1016 in OER, and in PER a `SIZE (60000)`
#: list of such lists is 3.6 billion elements in no bits at all. One bound for the whole message,
#: since a bound on each list is multiplied by however many lists the message has.
MAX_EMPTY_ELEMENTS = 1 << 20

_EMPTY_ELEMENTS = contextvars.ContextVar("bcir_asn1_empty_elements", default=None)


def one_message(fn, *args, **kwargs):
    """`fn(*args, **kwargs)`, a decoder of one message, with one count of its empty list elements
    (`empty_element`). A rail's entry point calls it and nothing inside the message does, so every list
    of the message is under the one count."""
    token = _EMPTY_ELEMENTS.set([0])
    try:
        return fn(*args, **kwargs)
    finally:
        _EMPTY_ELEMENTS.reset(token)


def empty_element(rail: str, kind) -> None:
    """Count one element of the list `kind` that took no bits, refused past MAX_EMPTY_ELEMENTS."""
    count = _EMPTY_ELEMENTS.get()
    count[0] += 1
    if count[0] > MAX_EMPTY_ELEMENTS:
        raise Asn1Error(
            f"{rail}: {kind.name}: the message has more than {MAX_EMPTY_ELEMENTS} list elements "
            f"that take no bits, the bound this decoder keeps on them"
        )


class _NoDefault:
    """Sentinel distinguishing "no DEFAULT" from "DEFAULT is None".

    A class with a fixed `__repr__` rather than a bare `object()`, because this value is
    reachable from `repr(schema)` -- it is the default of `Component.default`, so every
    SEQUENCE and CHOICE component that does not declare a DEFAULT carries it -- and
    `bcir.asn1.certified` builds a certificate's `schema_digest` as
    `sha256(repr(kind))`. A bare `object()` reprs as `<object object at 0x7f...>`, so that
    digest was a function of where CPython happened to place one sentinel in the heap:
    three runs of the same program over the same schema produced three different
    certificates. Stable within a process, which is why no test caught it, and different
    on every run, which is the opposite of what a content address is for.

    It is compared by identity, so there is one: a copy of a component, or one unpickled, that
    came with a sentinel of its own would have that for its DEFAULT.
    """

    __slots__ = ()
    _instance: "_NoDefault | None" = None

    def __new__(cls) -> "_NoDefault":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<no-default>"


_NO_DEFAULT = _NoDefault()


@dataclass(frozen=True)
class Component:
    """One component of a SEQUENCE, with its X.680 optionality."""

    name: str
    type: "Asn1Type"
    #: Tag number, or None to keep the base type's tag.
    tag: int | None = None
    #: The tag's class. X.680 §31 allows [APPLICATION n] and [PRIVATE n] as well as the
    #: bare [n] that means context-specific, and the class is not cosmetic: X.680 §8.6
    #: orders tags by class first, which is what fixes the component order of a SET in
    #: every canonical encoding (X.690 §11.6, X.696 §18.2).
    tag_class: TagClass = TagClass.CONTEXT
    #: §8.14.3 (explicit) versus §8.14.4 (implicit) tagging for this component.
    explicit: bool = False
    optional: bool = False
    default: object = _NO_DEFAULT
    #: True when this component appears AFTER the `...` extension marker, i.e. it is an
    #: extension addition rather than part of the extension root (X.680 §25.1). Invisible
    #: to BER/DER/OER, which encode a component the same way wherever it sits; PER splits
    #: the two hard (X.691 §19.1/§19.7-§19.9: the root gets a presence bitmap, additions
    #: get a separate bitmap and are each wrapped as an open type).
    extension: bool = False
    #: For an extension addition GROUP (`[[ a, b ]]`, X.680 §25.1): the members of the
    #: bracket. X.691 §19.9 encodes the whole group as ONE open type holding a SEQUENCE of
    #: these, so a single bit in the addition bitmap covers the bracket however many
    #: components it holds -- and a group whose members are all absent is itself absent.
    #: Only PER and OER see the bracket; to every other rule, and to the value, its members
    #: are components of the enclosing type (`flat_components`).
    group: tuple["Component", ...] | None = None
    #: How this component reads in its enclosing type's value where that is not as written
    #: (`flat_components`): a bracket's members as components of the enclosing type, or an
    #: extension addition that is mandatory as written as an OPTIONAL stand-in
    #: (`may_be_absent`). Made once, so a type's flat view is the same objects on every call.
    flat: tuple["Component", ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    #: For a stand-in in some component's `flat`: the component it stands for, a bracket's
    #: member or the addition itself. That is the one a schema names, so it is the object an
    #: encoding instruction on it is filed under (`jer.JerInstructions` files them by identity).
    origin: "Component | None" = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.group is not None:
            flat = tuple(_as_component(m, member=True) for m in self.group)
        else:
            view = _as_component(self)
            flat = None if view is self else (view,)
        object.__setattr__(self, "flat", flat)

    @property
    def has_default(self) -> bool:
        return self.default is not _NO_DEFAULT

    def tagged(self, base: Tag) -> Tag:
        if self.tag is None:
            return base
        # §8.14.4 a): implicit tagging keeps the base's constructed bit; §8.14.3:
        # explicit tagging is always constructed, since it nests a full encoding.
        return Tag(self.tag_class, self.tag, True if self.explicit else base.constructed)

    def outer_tag(self) -> Tag | None:
        """The single tag this component shows on the wire, or None if it has no one tag.

        None means an UNTAGGED CHOICE, which shows whichever alternative was chosen
        (X.680 §29.1). Note that an EXPLICIT tag is computed WITHOUT consulting the base
        type: §8.14.3 wraps the base encoding in a new constructed tag, so the base tag
        moves inside and stops being observable from outside. That distinction is what
        lets `[4] Name` work when `Name` is a CHOICE and has no base tag to ask for.
        """
        if self.tag is None:
            kind = _shown_by(self.type)
            if isinstance(kind, (Choice, OpenType)) and not kind.tags:
                return None
            return kind.base_tag()
        if self.explicit:  # §8.14.3
            return Tag(self.tag_class, self.tag, True)
        return Tag(
            self.tag_class,
            self.tag,  # §8.14.4
            self.type.base_tag().constructed,
        )

    def expected_tags(self) -> tuple[Tag, ...]:
        """Every tag this component may present on the wire.

        Empty means "any tag": an untagged open type does not constrain what arrives.
        """
        tag = self.outer_tag()
        if tag is None:
            if isinstance(_shown_by(self.type), OpenType):
                return ()
            return self.type.alternative_tags()
        return (tag,)


def canonical_rank(comp: Component) -> tuple[int, int]:
    """Where X.680 8.6's canonical order puts a SET's component or a CHOICE's alternative: its tag,
    class before number. An untagged CHOICE, which shows no one tag, is ranked by the smallest tag
    in the EXTENSION ROOT of that CHOICE or of any untagged CHOICE nested in it (X.691 21 and 23.3,
    X.696 18.2, X.693 9.6.1): an alternative a later version adds must not be able to move the
    component it is added to."""
    tag = comp.outer_tag()
    if tag is not None:
        return int(tag.cls), tag.number
    if not comp.expected_tags():  # which also refuses a CHOICE that is its own alternative (29.3)
        raise Asn1Error(
            f"component {comp.name!r} is an untagged open type, which shows no tag, so it has no "
            f"place in the canonical order of X.680 8.6"
        )
    return min(
        canonical_rank(alt) for alt in _shown_by(comp.type).alternatives if not alt.extension
    )


def split_root(kind) -> tuple[tuple[Component, ...], tuple[Component, ...]]:
    """(extension root, extension additions) of a SEQUENCE, SET or CHOICE, each in the order PER, OER
    and canonical XER take it: the root of a SET, and of a CHOICE, in X.680 8.6's canonical order
    (X.691 21 and 23.2, X.696 18.2, X.693 9.6.1), a SEQUENCE's as written; the additions always as
    written, a version bracket standing where it does among them. Sorting the additions too put
    every bracket of a SET before its other additions, since what holds a bracket is a SEQUENCE."""
    members = kind.alternatives if isinstance(kind, Choice) else kind.components
    root = [c for c in members if not c.extension]
    if not isinstance(kind, Sequence):
        root.sort(key=canonical_rank)
    return tuple(root), tuple(c for c in members if c.extension)


def flat_components(components: tuple[Component, ...]) -> tuple[Component, ...]:
    """The components a SEQUENCE or SET value is made of: each version bracket replaced, in
    place, by its members. A bracket (X.680 §25.1, `[[ c, d ]]`) groups extension additions;
    it is not a component itself, and a value names its members directly on every rule. JER
    and XER spell each member as its own member or element; BER, CER and DER encode each as a
    component of the enclosing type, in the definition's order and identified by its tag (X.690
    §8.9.2, §8.11.2), as asn1tools 0.169.0 and pycrate 0.8.1 do; only PER and OER wrap a bracket
    into one open type (X.691 §19.9, X.696 §16.5), which they read from `Component.group`.

    Each component is listed as the enclosing type's value sees it (`_as_component`). A
    bracket's member is an extension addition, which is where JER's ARRAY (X.697 §27.2.1) and
    canonical XER's SET (X.693 §9.6.2) put it. Every extension addition that is mandatory as
    written -- a bracket's member or not -- is OPTIONAL here, because a value of an earlier
    version lacks it (`may_be_absent`); `additions_violation` holds a present bracket to its
    mandatory members. The view is made once per component (`Component.flat`), so every call
    returns the same objects, and a copy leads back to the component it stands for
    (`Component.origin`).

    The one predicate for this: JER, XER and BER/DER each had a copy of it, or none -- the
    typed BER/DER rail encoded a bracket as a nested SEQUENCE and refused its members by name,
    and JER's and XER's copies dropped the bracket's optionality and the members' place among
    the additions, so a value without a bracket holding a mandatory member was refused there
    and accepted by PER and OER; and all three refused a value without a mandatory addition
    outside any bracket, which PER and OER carry. A list that reads as written is returned as
    it is."""
    if all(comp.flat is None for comp in components):
        return components
    out: list[Component] = []
    for comp in components:
        if comp.flat is None:
            out.append(comp)
        else:
            out.extend(comp.flat)
    return tuple(out)


def may_be_absent(comp: Component, *, member: bool = False) -> bool:
    """Whether a SEQUENCE or SET value may lack `comp` -- the one predicate every rule reads,
    through `flat_components`. An OPTIONAL or DEFAULT component may be absent, and so may an
    extension addition, mandatory or not, a version bracket's `member` included: a value
    without it is a value of an earlier version of the type, which X.691 §19.8 and X.696 §16.4
    carry with one presence bit per addition, so every rule encodes and decodes it
    (docs/BCIR_LANGREF.md §17.3). It answers for one component: which additions a value may lack
    together is `additions_violation`'s to say, since a bracket is absent whole or present with its
    mandatory members, and a SEQUENCE that has one addition has every mandatory one before it
    (X.680 §25.13, §25.15). A mandatory root component may not be absent."""
    return comp.optional or comp.has_default or comp.extension or member


def insertion_point(kind) -> int:
    """Where in `flat_components(kind.components)` a later version of an extensible SEQUENCE or SET
    has the additions this one does not name: after the last it names, or at the marker when it
    names none (X.680 §25.1). A SEQUENCE's value has one nowhere else, on any rule that writes
    components in the definition's order: before a root component it is a component out of place.
    """
    flat = flat_components(kind.components)
    for at in range(len(flat), 0, -1):
        if flat[at - 1].extension:
            return at
    return len(flat) - kind.trailing


def _hold_later(child: Tlv, strictness: Strictness) -> None:
    """An addition of a later version, passed over: this version knows no type to hold it to, and
    under DER it is still DER as far as an encoding shows without one."""
    if strictness is Strictness.DER:
        from .der import require_der

        require_der(child, schema=True)


def _as_component(comp: Component, *, member: bool = False) -> Component:
    """`comp` as a component of its enclosing type's value. A bracket's `member` is an extension
    addition there (X.680 §25.1 lists a bracket among the ExtensionAdditions), and a component
    that may be absent (`may_be_absent`) but is neither OPTIONAL nor DEFAULT as written is
    OPTIONAL there. A component that already reads so is returned as it is; any other is a copy
    whose `origin` is it."""
    extension = comp.extension or member
    optional = comp.optional or (may_be_absent(comp, member=member) and not comp.has_default)
    if extension == comp.extension and optional == comp.optional:
        return comp
    return replace(comp, extension=extension, optional=optional, origin=comp)


def additions_violation(kind, value, later: bool = False) -> str | None:
    """Why the extension additions in `value` are those of no version of the SEQUENCE or SET `kind`,
    or None. Every rule asks it of the value an encoder is given and of the one a decoder returns.

    A version bracket is there with its mandatory members, or not at all (X.680 25.13). And an
    addition to a SEQUENCE is there only with every mandatory one before it, a bracket's members
    among them, since each version adds to the last (25.15, which 27.4 does not extend to a SET).
    The rule on distinct tags counts on that (25.6.3): BER read `{a 1, c 3}` of `SEQUENCE {a INTEGER,
    ..., b INTEGER, c INTEGER}` back as `{a 1, b 3}`. What a `later` version added comes after every
    addition this one names.

    An addition is there when it has a value other than its DEFAULT -- PER's §19.5 reading
    (`_supplied`), and the one a decoder can apply to its finished value, since a DEFAULT it fills
    in never counts."""
    if not isinstance(value, dict):
        return None
    lacking = None  # the first mandatory addition to a SEQUENCE the value is without
    for comp in kind.components:
        if comp.group is None and not comp.extension:
            continue
        members = (comp,) if comp.group is None else comp.group
        missing = next(
            (m.name for m in members if m.name not in value and not (m.optional or m.has_default)),
            None,
        )
        if lacking is not None or missing is not None:
            for member in members:
                if member.name not in value or holds_default(member, value[member.name]):
                    continue
                if lacking is not None:
                    return (
                        f"{kind.name}: extension addition {member.name!r} is present without "
                        f"{lacking!r}, a mandatory one before it (X.680 25.15)"
                    )
                return (
                    f"{kind.name}: the version bracket [[{', '.join(m.name for m in members)}]] is "
                    f"present without its mandatory component {missing!r} (X.680 25.13)"
                )
        if lacking is None and isinstance(kind, Sequence):
            lacking = missing
    if later and lacking is not None:
        return (
            f"{kind.name}: an addition of a later version is present without {lacking!r}, a "
            f"mandatory one before it (X.680 25.15)"
        )
    return None


#: Where tags are compared, the one of what a later version adds: no type of this version has it
#: (X.680 52.7.3).
_UNNAMED = "a tag this version does not name"
#: The one of an untagged open type, which is whatever its value has, and so distinct from none (X.681
#: 14.2 b) and its NOTE 2).
_ANY = "whatever tag its value has"


def _shown_tags(comp: Component) -> list:
    """The tags an encoding of `comp` can begin with, as X.680 8.6 compares them: class and number,
    and what stands for those the schema does not name."""
    return [Tag(tag.cls, tag.number) for tag in comp.expected_tags()] + _marks(comp)


def _marks(comp: Component) -> list:
    """`_ANY` for an untagged open type, `_UNNAMED` for what a later version adds to an untagged CHOICE
    (X.680 29.9), and for one of those that is an alternative of an untagged CHOICE, the same."""
    kind = _shown_by(comp.type)
    if comp.tag is not None or kind.tags:
        return []
    if isinstance(kind, OpenType):
        return [_ANY]
    if not isinstance(kind, Choice):
        return []
    found = [_UNNAMED] if kind.extensible else []
    for alt in kind.alternatives:
        found += [mark for mark in _marks(alt) if mark not in found]
    return found


def _hold_distinct(name: str, run, clause: str) -> None:
    """Refuse two members of `run` that show one tag: each is what it is called, and its tags. A tag
    that can be any is no other member's to share."""
    open_ones = [called for called, tags in run if _ANY in tags]
    if open_ones and len(run) > 1:
        other = next((called for called, _ in run if called != open_ones[0]), open_ones[0])
        raise Asn1Error(
            f"{name}: {open_ones[0]} is an open type without a tag, which begins with {_ANY}, so "
            f"nothing tells it from {other} (X.681 14.2)"
        )
    shown: dict = {}
    for at, (called, tags) in enumerate(run):
        for tag in tags:
            first, other = shown.setdefault(tag, (at, called))
            if first == at:
                continue
            if tag is _UNNAMED:
                raise Asn1Error(
                    f"{name}: {other} and {called} can each begin with {tag}, so nothing tells them "
                    f"apart (X.680 52.7)"
                )
            raise Asn1Error(f"{name}: {other} and {called} share the tag {tag} (X.680 {clause})")


def _hold_ascending(name: str, additions, clause: str) -> None:
    """Refuse an addition to a SET or CHOICE whose tag does not come after those of the additions
    before it, in the canonical order of X.680 8.6."""
    last = None
    for called, tags in additions:
        ranked = [(int(tag.cls), tag.number) for tag in tags if isinstance(tag, Tag)]
        if not ranked:
            continue
        if last is not None and min(ranked) < last[0]:
            raise Asn1Error(
                f"{name}: the tag of extension addition {called} is below that of {last[1]}, an "
                f"addition before it (X.680 {clause})"
            )
        last = (max(ranked), called)


def _listed(kind) -> tuple[list, list]:
    """The components of a SEQUENCE or SET as the rules on their tags read them, in the order
    written: each as (what it is called, the tags it shows), with what a later version adds where it
    goes (X.680 52.7.1); and beside each, whether it is OPTIONAL or DEFAULT, and an addition."""
    shown, marks = [], []
    for seen in flat_components(kind.components):
        comp = seen.origin or seen
        shown.append((repr(comp.name), _shown_tags(comp)))
        marks.append((comp.optional or comp.has_default, seen.extension))
    if kind.extensible:
        at = insertion_point(kind)
        shown.insert(at, _LATER)
        marks.insert(at, (False, True))
    return shown, marks


_LATER = ("what a later version adds", (_UNNAMED,))


#: The key a decoder adds beside a component whose octets it resolves -- an open type selected
#: by its table, an octet string under CONTAINING (`_resolve_open_type`) -- holding the decoded
#: contained value: `<name>.resolved`. An enrichment of a decoded value, not a component.
RESOLVED_SUFFIX = ".resolved"


def unknown_components(components, value: dict) -> list:
    """The names in a SEQUENCE or SET `value` that are no component of the type, in a fixed
    order: the one predicate every encoder refuses unknown components by (laws.md L14). A
    component's `.resolved` enrichment is not unknown -- every decoder may add it, so every
    encoder must take back what a decoder gave; only XER and JER did, and a value the DER, PER
    or OER rail decoded with a resolvable open type in it was refused by that rail's own
    encoder, and by JER's and XER's open-type decoders, which re-encode the contents through
    DER (IF-3's differential found it). Only `<component>.resolved` is excused, not every key
    that happens to end so."""
    names = {c.name for c in components}
    return sorted((k for k in value if k not in names and not _is_enrichment(k, names)), key=repr)


def holds_default(comp: "Component", value) -> bool:
    """Whether `value` is `comp`'s DEFAULT -- the question X.690 §11.5, X.691 §19.5 and the
    canonical text rules each ask before omitting a component: the one predicate for it (laws.md
    L14). DER is canonical, so two values are one exactly when their DER is one.

    Comparing the Python objects answered it wrongly both ways, and each wrong answer was DER this
    module's own strict decoder refuses (X.690 11.5), or a value lost. Unequal objects that are one
    value: a SET OF in another order; an open type's octets and the `Contained` a reader resolved
    them to; a decoder's `.resolved` enrichment; a component left out and the same at its DEFAULT;
    `'1'B` and `'1000'B` where the type has a NamedBitList (X.680 22.7). Equal objects that are
    two: `0.0 == -0.0`, and `True == 1`."""
    if not comp.has_default:
        return False
    default = comp.default
    if type(value) is type(default) and isinstance(value, (bool, int, str, bytes)):
        return value == default  # one object for one value, whatever the type
    if isinstance(value, list) and isinstance(default, list) and len(value) != len(default):
        return False
    try:
        want = encode_tlv(comp.type.encode(default))
    except (Asn1Error, RecursionError):  # a type the DER rail does not carry
        return type(value) is type(default) and _plain(value) == _plain(default)
    try:
        return encode_tlv(comp.type.encode(value)) == want
    except (Asn1Error, RecursionError):
        return False  # a value outside its type, for the caller's own encoder to refuse


def choice_parts(kind, value) -> tuple[str, object]:
    """The (alternative, value) pair of a CHOICE value. It is a pair (`Choice`); PER took a
    single-entry mapping before it was, and both forms stay read, here for every rule that asks."""
    if isinstance(value, tuple) and len(value) == 2:
        return value[0], value[1]
    if isinstance(value, dict) and len(value) == 1:
        ((name, inner),) = value.items()
        return name, inner
    raise Asn1Error(
        f"{kind.name}: a CHOICE value must be an (alternative, value) pair, or a mapping of the "
        f"one alternative to it; got {type(value).__name__}"
    )


def _plain(value):
    """`value` without the decoder enrichment `unknown_components` excuses."""
    if isinstance(value, dict):
        names = set(value)
        return {k: _plain(v) for k, v in value.items() if not _is_enrichment(k, names)}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        return (value[0], _plain(value[1]))
    return value


def _is_enrichment(key, names) -> bool:
    return (
        isinstance(key, str)
        and key.endswith(RESOLVED_SUFFIX)
        and key[: -len(RESOLVED_SUFFIX)] in names
    )


def addition_defaults(additions):
    """(name, default) of every DEFAULT component among a SEQUENCE's extension `additions`,
    a version bracket's members included. An addition the encoding leaves out has its DEFAULT
    value -- alone, or as a member of a bracket left out whole (X.680 §25.12: an absent DEFAULT
    component takes its default) -- so a decoder fills these in on every rule. The bracket's
    members were the case PER and OER skipped while JER and XER filled them: one abstract
    value decoded two ways depending on the encoding rule."""
    for member in flat_components(tuple(additions)):
        if member.has_default:
            yield member.name, member.default


class Asn1Type:
    """Base of the type model. Subclasses encode/decode a Python value."""

    name: str = "?"
    #: The type's own tags, outermost first, each `(class, number, explicit)`. X.680 §31 makes
    #: a tagged type a TYPE: `Ticket ::= [APPLICATION 1] SEQUENCE {...}` is a SEQUENCE carrying
    #: one, and the tag travels with it into every component, element and direct encode that
    #: names it. A tag written over a tagged type (`ticket [3] Ticket`) is one more layer on
    #: the component -- or, IMPLICIT, replaces the outermost (§8.14.4). Only BER/DER put tags
    #: on the wire; PER's and OER's tag-ordered choices and sets read them through `base_tag`,
    #: and the text rules never see them.
    tags: tuple = ()

    def encode(self, value) -> Tlv:  # pragma: no cover - abstract
        raise NotImplementedError

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> object:  # pragma: no cover
        raise NotImplementedError

    def base_tag(self) -> Tag:
        """The tag this type shows on the wire: its outermost own tag, else its untagged one."""
        if self.tags:
            return _own_tag(self, 0)
        return self.untagged_tag()

    def untagged_tag(self) -> Tag:  # pragma: no cover - abstract
        """The tag of the type without its own tags: a universal tag, or none for a CHOICE
        and an open type, which raise."""
        raise NotImplementedError

    @reprlib.recursive_repr()
    def __repr__(self) -> str:
        """A dataclass's repr, with `tags`, a BIT STRING's `named_bits`, the `trailing` root
        components of a SEQUENCE, the names of a list's items and what a table constraint says of a
        constructed type shown only when there are some: a type without them reprs as it did before
        types carried any, and `certified.py` digests it."""
        shown = [f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if f.repr]
        if getattr(self, "named_bits", False):
            shown.append("named_bits=True")
        if getattr(self, "trailing", 0):
            shown.append(f"trailing={self.trailing}")
        shown += [
            f"{name}={getattr(self, name)!r}"
            for name in ("identifier", "reference", "value_field", "table_extensible")
            if getattr(self, name, None)
        ]
        if getattr(self, "table_values", None) is not None and not isinstance(self, Primitive):
            shown.append(f"table_values={self.table_values!r}")
        if self.tags:
            shown.append(f"tags={self.tags!r}")
        return f"{type(self).__qualname__}({', '.join(shown)})"

    def require_tag(self, tlv: Tlv) -> None:
        """X.690 §8.1.2: refuse an encoding whose identifier octets are not this type's.

        A schema-DIRECTED decode is told which type to expect, so the tag on the wire is a
        claim to check, not information to follow. Without this the decoder fell through to
        the value-directed path and returned whatever the octets happened to spell: an
        INTEGER schema handed `01 01 ff` returned `True`, and a SEQUENCE schema accepted a
        SET or a constructed context tag over identical contents. That is not a decode of
        the requested type -- it is the octets choosing the type, at the exact boundary
        where untrusted bytes become a value.

        Class and number only. Whether the constructed bit is legal is a per-type question
        that each `decode` already answers: §8.9.1 requires a SEQUENCE to be constructed,
        while §8.23.6 lets BER spell a character string either way, so a shared check here
        would have to be wrong for one of them.

        Types that genuinely have no tag of their own -- CHOICE (§8.13/X.680 §29.1) and an
        open type (X.681 §14) -- override or do not call this: a CHOICE checks the tag
        against its alternatives instead, and an open type accepts what it contains.
        """
        want = self.untagged_tag()
        if tlv.tag.cls is not want.cls or tlv.tag.number != want.number:
            raise Asn1Error(
                f"{self.name}: expected {want} but the encoding carries {tlv.tag} (X.690 8.1.2)",
                tlv.offset,
            )


class IncompleteReference(Asn1Error):
    """A recursive reference asked about before the type it names was finished."""


class Reference(Asn1Type):
    """A reference to a type that is still being defined: a recursive definition (X.680 §17).

    The front end builds `Node ::= SEQUENCE { children SEQUENCE OF Node }` while `Node` is
    not yet a type, so the inner `Node` is this placeholder, resolved through `registry` once
    the module is complete. Every rail follows it the same way: `resolve` for what it names,
    and `through` for each pass through it, so a value is held to MAX_RECURSION levels
    whichever encoding rule carries it.

    `cycle` is the containment cycle the reference closes (`Node -> Node`, `A -> B -> A`),
    for the diagnostics of a rail that cannot carry recursion."""

    def __init__(
        self, target_name: str, registry: dict, name: str | None = None, cycle=(), tags=()
    ):
        self.target_name = target_name
        self.registry = registry
        self.name = name or target_name
        self.cycle = tuple(cycle)
        #: Tags written over the reference itself (`T2 ::= [5] T` while T is being built).
        self.tags = tuple(tags)

    def __repr__(self) -> str:
        own = f", tags={self.tags!r}" if self.tags else ""
        return f"Reference({self.target_name!r}{own})"

    def ready(self) -> bool:
        return self.target_name in self.registry and self.registry[self.target_name] is not self

    def resolved(self) -> Asn1Type:
        target = self.registry.get(self.target_name)
        if target is None:
            raise IncompleteReference(
                f"{self.target_name} is referenced while it is still being defined, where "
                f"its tags are needed (an untagged CHOICE alternative, or an IMPLICIT tag "
                f"on a type that contains itself); tag the reference EXPLICITly "
                f"(X.680 31.2.7)"
            )
        if target is self:
            raise Asn1Error(f"type {self.target_name!r} is defined as itself")
        return target

    # The tag-first rails (BER/DER) go through these, so they take the same guard.
    def untagged_tag(self) -> Tag:
        return self.resolved().base_tag()

    def base_tag(self) -> Tag:  # one call on the untagged path, as before tags were the type's
        return _own_tag(self, 0) if self.tags else self.resolved().base_tag()

    def alternative_tags(self) -> tuple[Tag, ...]:
        if self.tags:
            return (self.base_tag(),)
        target = self.resolved()
        if id(target) in _TAGS_IN_PROGRESS.get():
            raise Asn1Error(
                f"{self.target_name} contains itself as an untagged CHOICE alternative, so "
                f"its set of tags is not defined (X.680 29.3); tag that alternative"
            )
        token = _TAGS_IN_PROGRESS.set(_TAGS_IN_PROGRESS.get() | {id(target)})
        try:
            return target.alternative_tags()
        finally:
            _TAGS_IN_PROGRESS.reset(token)

    def encode(self, value) -> Tlv:
        tlv = through("BER", self, self.resolved().encode, value)
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness):
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        return through("BER", self, self.resolved().decode, tlv, strictness=strictness)


#: The types (by identity) whose CHOICE tag set is being computed: a recursive untagged
#: CHOICE would otherwise ask itself forever.
_TAGS_IN_PROGRESS: contextvars.ContextVar = contextvars.ContextVar(
    "bcir_asn1_tags_in_progress", default=frozenset()
)


def _shown_by(kind: Asn1Type) -> Asn1Type:
    """The type whose tag an encoding of `kind` begins with: `kind` itself, or what a reference
    without a tag of its own names."""
    for _ in range(MAX_RECURSION):
        if not isinstance(kind, Reference) or kind.tags:
            return kind
        kind = kind.resolved()
    raise Asn1Error(f"{kind.name} is defined only as a reference to itself")


def resolve(kind: Asn1Type) -> Asn1Type:
    """The type `kind` names, through any chain of references (every rail's one predicate)."""
    for _ in range(MAX_RECURSION):
        if not isinstance(kind, Reference):
            return kind
        kind = kind.resolved()
    raise Asn1Error("a chain of type references never reaches a type -- a reference cycle")


@dataclass(repr=False)
class Primitive(Asn1Type):
    """A universal type named by the schema, encoded *tag-first*.

    The value mapping in `codec` is value-directed: a Python `int` becomes INTEGER, a
    `str` becomes UTF8String. A schema knows better — it may declare ENUMERATED or
    PrintableString for the same Python value — so the declared tag wins here and the
    mapping is only consulted for types where it is unambiguous.

    Two equivalences make this sound rather than a loose retag:
      * §8.4 — "the encoding of an enumerated value shall be that of the integer value
        with which it is associated", so ENUMERATED and INTEGER share contents octets;
      * §8.23.3 — every restricted character string is encoded "as if it had been
        declared [UNIVERSAL x] IMPLICIT OCTET STRING", so a `str` can be re-encoded
        into whichever string type the schema names, with that type's repertoire
        enforced by `encode_string`.
    Anything else must map exactly, and a mismatch is an error rather than a coercion.
    """

    universal: int
    name: str = "PRIMITIVE"
    #: The X.680 clause 51 subtype constraint, when the module stated one. Invisible to
    #: BER/DER -- a constraint restricts the value set, and X.690 encodes a value the same
    #: way regardless -- but load-bearing for OER and PER, which CHOOSE the encoding from
    #: it (X.696 §8.2.7/§8.2.8).
    constraint: object | None = None
    #: X.682 §10.6 b): the permitted values of a table-constrained VALUE field, i.e. one
    #: column of an associated table. Deliberately NOT `constraint`: X.691 §10.3.4 and
    #: §10.3.5 make table and component relation constraints NOT PER-visible, and X.696 is
    #: the same, so putting these in `constraint` would narrow a PER field's WIDTH from a
    #: constraint the standard says the encoder must not see. A verifier reads this; no
    #: encoder does. An entry is a value, or for a value SET field the `Constraint` its values
    #: meet; and with none at all, which only an object set that is empty so far gives, no value
    #: the set admits today is one of the type's (X.681 15.9).
    table_values: tuple | None = None
    #: X.682 §11.4: the type whose ENCODING this octet/bit string's value is. Set by a
    #: `CONTAINING` constraint. Like a table-constrained open type this is resolvable -- the
    #: octets are a complete encoding of `contains` -- and like it, resolution is an
    #: enrichment: the octets stay exactly as they arrived.
    contains: object | None = None
    #: §11.5's `ENCODED BY`: the object identifier of the rules that produced the contents.
    #: Recorded, not dispatched on -- naming a rule this rail does not implement is a
    #: statement about the data, not licence to guess at it.
    encoded_by: tuple | None = None
    #: For ENUMERATED: the `identifier(number)` list of the enumeration ROOT, in source
    #: order. BER, DER and OER encode the enumeration *value* (X.690 §8.4, X.696 §11), and hold
    #: it to this list when the type has no marker (`enumerator_violation`); PER encodes the
    #: enumeration *INDEX* (X.691 §14.1/§14.2: sort the root ascending by value, number from
    #: zero, then encode as a constrained whole number with lb=0 and ub=the largest index).
    #: Without the enumeration a PER codec cannot know either the index or the bit width, so a
    #: bare ENUMERATED is encodable under the other three rules and not under this one.
    enumeration: tuple[tuple[str, int], ...] | None = None
    #: §20.1's items declared AFTER the `...`. Held apart from `enumeration`, which is the
    #: extension ROOT: X.691 §14.2 encodes a root value as an INDEX into the sorted root, so
    #: an extension item placed in that list would be encoded as -- and would mean -- a
    #: different enumerator. Invisible to BER/DER/OER, which encode the value itself.
    enum_extension: tuple[tuple[str, int], ...] | None = None
    #: True when the "Enumerations" production carried an extension marker (X.680 §20.1).
    #: X.691 §10.3.22 a) makes such a type extensible for PER, which adds the §14.3 bit.
    enum_extensible: bool = False
    #: The identifiers an INTEGER's NamedNumberList or a BIT STRING's NamedBitList gives numbers, which
    #: value notation may write for them (X.680 19, 22) wherever the type is used (13.18).
    numbers: tuple[tuple[str, int], ...] = _field(default=(), repr=False)
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: Whether the object set `table_values` comes from is extensible, which lets a peer use an
    #: object, and so a value, that is not in it (X.681 12.9).
    table_extensible: bool = _field(default=False, repr=False)

    @property
    def named_bits(self) -> bool:
        """Whether this is a BIT STRING defined with a NamedBitList. Such a value's trailing 0 bits
        carry nothing (X.680 22.7), and each rule says which of them it writes: X.690 11.2.2 and
        X.693 9.3.2 none, X.691 16.3 as few as the type's SIZE allows (`settled_bits`)."""
        return bool(self.numbers) and self.universal == Universal.BIT_STRING

    def enum_items(self) -> tuple[tuple[str, int], ...]:
        """Every item this version of an ENUMERATED names, the root's and then the additions': what
        a rule that writes the identifier, or the value itself, carries."""
        return (self.enumeration or ()) + (self.enum_extension or ())

    def enum_indices(self) -> dict[int, int]:
        """X.691 §14.1: enumeration value -> enumeration index, root sorted ascending."""
        if not self.enumeration:
            raise Asn1Error(
                f"{self.name}: ENUMERATED has no enumeration; PER encodes the enumeration "
                f"index (X.691 §14.1), which cannot be derived from the value alone"
            )
        ordered = sorted({number for _name, number in self.enumeration})
        return {number: index for index, number in enumerate(ordered)}

    def untagged_tag(self) -> Tag:
        constructed = self.universal in (Universal.SEQUENCE, Universal.SET)
        return Tag(TagClass.UNIVERSAL, self.universal, constructed)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        constructed = self.universal in (Universal.SEQUENCE, Universal.SET)
        return Tag(TagClass.UNIVERSAL, self.universal, constructed)

    def encode(self, value) -> Tlv:
        from .values import encode_string

        if self.universal in _STRING_UNIVERSALS:
            if not isinstance(value, str):
                raise Asn1Error(f"{self.name}: expected str, got {type(value).__name__}")
            tlv = Tlv(self.untagged_tag(), encode_string(self.universal, value))
            return _with_own_tags(self, tlv) if self.tags else tlv

        if self.universal in _TIME_UNIVERSALS:
            from .codec import encode_time_value

            tlv = Tlv(self.untagged_tag(), encode_time_value(self.universal, value))
            return _with_own_tags(self, tlv) if self.tags else tlv

        if self.universal in _IRIS:
            if not isinstance(value, str):
                raise Asn1Error(f"{self.name}: expected str, got {type(value).__name__}")
            from .values import encode_oid_iri, encode_relative_oid_iri

            write = (
                encode_oid_iri if self.universal == Universal.OID_IRI else encode_relative_oid_iri
            )
            tlv = Tlv(self.untagged_tag(), write(value))
            return _with_own_tags(self, tlv) if self.tags else tlv

        if self.universal == Universal.NULL:
            require_null(value, self.name)
        if self.named_bits and isinstance(value, BitString) and not padding_set(value):
            value = trimmed_bits(value)  # X.690 11.2.2
        tlv = to_tlv(value)
        if tlv.tag.is_universal and tlv.tag.number == self.universal:
            tlv = tlv
            return _with_own_tags(self, tlv) if self.tags else tlv
        # §8.4: ENUMERATED borrows the integer contents octets.
        if (
            self.universal == Universal.ENUMERATED
            and tlv.tag.is_universal
            and tlv.tag.number == Universal.INTEGER
        ):
            problem = enumerator_violation(self, value)
            if problem:
                raise Asn1Error(problem)
            tlv = Tlv(self.untagged_tag(), tlv.content)
            return _with_own_tags(self, tlv) if self.tags else tlv
        raise Asn1Error(
            f"{self.name}: value maps to {tlv.tag}, not {Tag(TagClass.UNIVERSAL, self.universal)}"
        )

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> object:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        self.require_tag(tlv)
        value = from_tlv(tlv, strictness=strictness)
        if self.named_bits and isinstance(value, BitString):
            if strictness is Strictness.DER and trimmed_bits(value) != value:
                raise Asn1Error(
                    f"{self.name}: the last bit is 0, and DER writes a BIT STRING with a "
                    f"NamedBitList without its trailing 0 bits (X.690 11.2.2)",
                    tlv.offset,
                )
            return settled_bits(self, value)
        if self.universal == Universal.ENUMERATED:
            problem = enumerator_violation(self, value)
            if problem:
                raise Asn1Error(problem, tlv.offset)
        return value


def enumerator_violation(kind: "Primitive", value: int) -> str | None:
    """Why `value` is no value of the ENUMERATED `kind`, or None. The rules that write the number
    itself (X.690 8.4, X.696 11) could carry any; a type with no extension marker has the numbers
    it names and no other, and with one, a number it does not name is a later version's. (X.680
    requires an enumerator; a model with none listed names no set to hold the value to.)"""
    if kind.enum_extensible or not kind.enumeration:
        return None
    if value in {number for _name, number in kind.enumeration}:
        return None
    return f"{kind.name}: {value} names none of its enumerators (X.680 20)"


def settled_bits(kind: "Primitive", value, canonical: str | None = None):
    """The value that stands for every one a BIT STRING with a NamedBitList has that differs from
    it in trailing 0 bits alone: the shortest its SIZE allows. PER writes that one (X.691 16.2,
    16.3), and a DER decoder, which reads none of those bits, hands it back (X.690 11.2.2 NOTE 1);
    every rail reads it, so one value is one value whichever rule carried it. A value of any other
    type is returned as it is, and so is one with a padding bit set, for its encoder to refuse.
    `canonical` names the rule a decoder reads under, which writes that value and no other: read
    under one, any other is a second spelling, and refused."""
    if not (kind.named_bits and isinstance(value, BitString)) or padding_set(value):
        return value
    from .constraints import size_carrying

    short = trimmed_bits(value)
    settled = widened_bits(short, size_carrying(kind.constraint, short.bit_length))
    if canonical and settled != value:
        raise Asn1Error(
            f"{kind.name}: {value.bit_length} bits, and {canonical} carries a BIT STRING with a "
            f"NamedBitList in the {settled.bit_length} that hold its value within its SIZE"
        )
    return settled


#: The time types (X.680 §38, §46, §47), each a `str` in its value notation on every rail: the
#: schema-free value mapping sends a `str` to UTF8String, so only the schema can say a string is
#: a time, and until it did the typed BER/DER rail refused every UTCTime and GeneralizedTime
#: value (IF-3's generator found it: X.509 validity and CMS signing times were unencodable).
_TIME_UNIVERSALS = frozenset(
    {
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
        Universal.TIME,
        Universal.DURATION,
    }
)

#: The two types whose value is the `str` of an IRI's path (X.680 34.3, 35.3), which only the
#: schema tells from a UTF8String.
_IRIS = frozenset({Universal.OID_IRI, Universal.RELATIVE_OID_IRI})

#: The restricted character string types of X.680 §41, which §8.23.3 unifies as
#: implicitly-tagged octet strings and which therefore all accept a Python `str`.
_STRING_UNIVERSALS = frozenset(
    {
        Universal.UTF8_STRING,
        Universal.NUMERIC_STRING,
        Universal.PRINTABLE_STRING,
        Universal.TELETEX_STRING,
        Universal.VIDEOTEX_STRING,
        Universal.IA5_STRING,
        Universal.GRAPHIC_STRING,
        Universal.VISIBLE_STRING,
        Universal.GENERAL_STRING,
        Universal.UNIVERSAL_STRING,
        Universal.BMP_STRING,
        Universal.OBJECT_DESCRIPTOR,
    }
)


@dataclass(frozen=True)
class ObjectSetTable:
    """The ASSOCIATED TABLE of an information object set — X.681 §13.

    §13.1: "Every information object or information object set can be viewed as a table."
    Columns are the class's fields, rows are its objects. A cell holds a VALUE for a value
    field and an `Asn1Type` for a type field, which is the whole point: the type-field
    column is a column of types, and selecting a row selects a type.

    This is what makes an open type resolvable. X.682 §10.19/§10.20 select rows by matching
    the referenced components' values, then constrain the referencing component to the
    selected rows -- so for a type field, a selected row names the type the open type's
    octets actually are.

    A value set field's cell is the `Constraint` its values meet. A table is as wide as the columns
    something uses: a column of a linked object, `&link.&field` (§13.2 b), §13.4), is there only
    in the table of a constraint that names one.

    `extensible` records §12.3's `...`. It matters at resolution time rather than encoding
    time: §12.9 lets a conforming peer use an object outside an extensible set, so an
    unmatched row is a legitimate "cannot resolve", not a malformed value.
    """

    object_class: str
    rows: tuple[dict, ...] = ()
    extensible: bool = False

    def column(self, field: str) -> tuple:
        """Every non-empty cell of one column, in row order (§13.2 a))."""
        return tuple(row[field] for row in self.rows if field in row)

    def select(self, criteria: dict) -> tuple[dict, ...]:
        """§10.19: the rows whose referenced columns all equal the given values, or hold them where
        the column is a value set field's."""
        from .constraints import cell_admits

        return tuple(
            row
            for row in self.rows
            if all(
                field in row and cell_admits(row[field], want) for field, want in criteria.items()
            )
        )


@dataclass(repr=False)
class OpenType(Asn1Type):
    """An OPEN TYPE — X.681 §14: a field whose type is not fixed by the schema.

    This is the construct that X.509 cannot be written without. `AlgorithmIdentifier`'s
    `parameters` component holds *whatever the algorithm identified by the sibling
    `algorithm` component says it holds*: NULL for RSA, an OID for most EC curves, a
    SEQUENCE for RSASSA-PSS. No fixed type can describe it.

    An open type value is carried here as the **complete encoding of the contained
    value** (X.690: an open type field is the contained type's encoding, unchanged).
    Keeping it as octets rather than a decoded object is the honest representation: this
    layer does not know the contained type, and inventing one would be worse than
    admitting it. A caller who *does* know -- because it read the governing field -- can
    decode the octets with the right type as a second step.

    Two consequences the rest of the model has to respect:

    * **No tag of its own.** Like a CHOICE (X.680 §29.1), an open type shows whichever
      tag the contained value has, so `base_tag` raises and matching is by position.
    * **IMPLICIT tagging is impossible on it.** An implicit tag replaces the base tag,
      and there is no base tag to replace (X.680 §31.2.7 names open types alongside
      CHOICE for exactly this reason).
    """

    name: str = "OPEN TYPE"
    #: The X.682 §10 constraining table, when a table constraint named one.
    table: ObjectSetTable | None = None
    #: The class field this open type IS (`&Type`), i.e. which column of `table` to select.
    field: str | None = None
    #: The AtNotation component paths of §10.7, as dotted paths relative to the constrained
    #: type. `("errorCategory",)` for `@errorCategory`. Empty for a SimpleTableConstraint,
    #: which selects no rows and therefore cannot resolve to a single type.
    governing: tuple[tuple[str, ...], ...] = ()
    #: The class fields the governing paths correspond to, positionally -- §10.15 requires
    #: the referenced components to be ObjectClassFieldTypes of the same class, so each
    #: governing path has a column that its value must match.
    governing_fields: tuple[str, ...] = ()
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: For a variable-type value or value set field (X.681 9.8, 9.10, 14.4), its own column: `field` is
    #: then that of the type field its values are of, and the value one that this column has.
    value_field: str | None = _field(default=None, repr=False)

    def resolve(self, context: dict):
        """The contained type, per §10.19/§10.20, or None when it cannot be determined.

        `context` maps a governing path to the value already decoded for it. Returning None
        rather than raising is deliberate: §12.9 permits a peer to use an object outside an
        extensible set, and §10.21 only requires exactly one selected row when a referenced
        component is an identifier field. An unresolvable open type keeps its octets, which
        is what this type models anyway -- resolution is an enrichment, not a precondition.
        """
        row = self.selected_row(context)
        return None if row is None else row.get(self.field)

    def selected_row(self, context: dict) -> dict | None:
        """The one row of the table that the values of the governing components select, `context` as
        in `resolve`; None where there is none, or more than one."""
        if self.table is None or self.field is None or not self.governing:
            return None
        criteria = {}
        for path, column in zip(self.governing, self.governing_fields):
            if path not in context:
                return None  # §10.18: a referenced component
            criteria[column] = context[path]  #         is absent
        selected = self.table.select(criteria)
        if len(selected) != 1:
            # §10.21 wants exactly one row when the field is a type field and a referenced
            # component is an identifier field. Zero rows is an unknown object; more than
            # one is genuinely ambiguous. Neither is a type this layer may invent.
            return None
        return selected[0]

    def untagged_tag(self) -> Tag:
        raise Asn1Error(
            f"{self.name}: an open type has no tag of its own (X.681 14); it shows the "
            f"tag of whatever value it contains"
        )

    def base_tag(self) -> Tag:
        return _own_tag(self, 0) if self.tags else self.untagged_tag()

    def encode(self, value) -> Tlv:
        if not isinstance(value, (bytes, bytearray)):
            raise Asn1Error(
                f"{self.name}: an open type value is the contained value's complete "
                f"encoding, so it must be bytes, not {type(value).__name__}"
            )
        tlv = decode_one(bytes(value))
        # DER out is DER inside an open type too: octets a sender chose -- `01 01 01` for TRUE,
        # an indefinite length, a constructed string -- were written as given (lengths respelled
        # by encode_tlv, nothing else), a second spelling of the contained value. Refused by the
        # walk's rules a schema-free reader can see (`schema=True`: a universal SET may close a
        # SET or a SET OF); a contained value given as `Contained` is written as DER already.
        from .der import der_violations

        bad = der_violations(tlv, schema=True)
        if bad:
            raise Asn1Error(
                f"{self.name}: an open type's octets are the contained value's DER, and these "
                f"are not: {bad[0]}"
            )
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> bytes:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        return encode_tlv(tlv)


@dataclass(repr=False)
class SequenceOf(Asn1Type):
    """SEQUENCE OF (X.690 §8.10): order is significant and is preserved."""

    element: Asn1Type
    name: str = "SEQUENCE OF"
    #: A SIZE constraint on the number of occurrences (X.680 §51.5).
    constraint: object | None = None
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: What the notation calls an item, in a value and in XER, shown in the repr only when present:
    #: the identifier written before the element's type (X.680 §26.9, §26.12), and the type reference
    #: that type is written as, under its tags and constraints (§26.10).
    identifier: str | None = _field(default=None, repr=False)
    reference: str | None = _field(default=None, repr=False)
    #: As `Primitive.table_values` and `Primitive.table_extensible`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)

    def untagged_tag(self) -> Tag:
        return Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        return Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True)

    def encode(self, value) -> Tlv:
        tlv = Tlv(self.untagged_tag(), b"", [self.element.encode(v) for v in value])
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> list:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        self.require_tag(tlv)
        if not tlv.constructed:
            raise Asn1Error(f"{self.name} must be constructed (X.690 8.10.1)", tlv.offset)
        return [self.element.decode(c, strictness=strictness) for c in tlv.children]


@dataclass(repr=False)
class Sequence(Asn1Type):
    """SEQUENCE (X.690 §8.9): components in definition order, OPTIONAL/DEFAULT aware.

    Values are dicts keyed by component name — the projection is a data mapping, not a
    code generator, so there is no generated class to keep in sync with the module.
    """

    components: tuple[Component, ...]
    name: str = "SEQUENCE"
    #: True when the component list carried a `...` extension marker (X.680 §25.1).
    extensible: bool = False
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: How many of its root components come after a second marker (X.680 §25.1), which is where an
    #: addition goes when none is named yet (`insertion_point`).
    trailing: int = _field(default=0, repr=False)
    #: As `Primitive.table_values` and `Primitive.table_extensible`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)

    def untagged_tag(self) -> Tag:
        return Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        return Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True)

    def check_tags(self) -> None:
        """X.680 §25.6, §25.7: the tags that tell a decoder which component it has are distinct.
        Those are the tags of each run of OPTIONAL and DEFAULT components and of the component after
        it, in the root and in the whole list; and an addition's and those of everything after it, as
        far as the first root component that has to be there."""
        shown, marks = _listed(self)
        root = [at for at, (_optional, addition) in enumerate(marks) if not addition]
        for places in (root, range(len(shown))):
            run = []
            for at in places:
                run.append(shown[at])
                if not marks[at][0]:
                    _hold_distinct(self.name, run, "25.6")
                    run = []
            _hold_distinct(self.name, run, "25.6")
        if self.trailing:
            first = next(at for at, (_optional, addition) in enumerate(marks) if addition)
            window = []
            for at in range(first, len(shown)):
                window.append(shown[at])
                if marks[at] == (False, False):
                    break
            _hold_distinct(self.name, window, "25.7")

    def encode(self, value: dict) -> Tlv:
        # A version bracket's members are components of this SEQUENCE (X.690 §8.9.2).
        components = flat_components(self.components)
        unknown = unknown_components(components, value)
        if unknown:
            raise Asn1Error(f"{self.name}: unknown component(s) {unknown}")
        violation = additions_violation(self, value)
        if violation:
            raise Asn1Error(violation)
        children: list[Tlv] = []
        for comp in components:
            if comp.name not in value:
                if comp.optional or comp.has_default:
                    continue
                raise Asn1Error(f"{self.name}: component {comp.name!r} is mandatory")
            item = open_type_octets(
                comp, value, value[comp.name], lambda t, v: encode_tlv(t.encode(v))
            )
            # §11.5: DER shall not encode a component equal to its DEFAULT.
            if holds_default(comp, item):
                continue
            children.append(_apply_tag(comp, comp.type.encode(item)))
        tlv = Tlv(self.untagged_tag(), b"", children)
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> dict:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        self.require_tag(tlv)
        if not tlv.constructed:
            raise Asn1Error(f"{self.name} must be constructed (X.690 8.9.1)", tlv.offset)
        out: dict[str, object] = {}
        children = list(tlv.children)
        index = known = 0
        flat = flat_components(self.components)
        later = insertion_point(self) if self.extensible else -1
        for at, comp in enumerate(flat):
            if at == later:
                known = index
                index = _after_additions(self, children, index, flat, at, strictness)
                known = index - known
            if index < len(children) and _matches_any(children[index], comp):
                out[comp.name] = comp.type.decode(
                    _strip_tag(comp, children[index]), strictness=strictness
                )
                _refuse_present_default(
                    self, comp, out[comp.name], strictness, children[index].offset
                )
                _resolve_open_type(comp, out, strictness)
                index += 1
            elif comp.has_default:
                out[comp.name] = comp.default  # §11.5: absent means DEFAULT
            elif comp.optional:
                continue
            else:
                shown = " | ".join(str(t) for t in comp.expected_tags())
                raise Asn1Error(
                    f"{self.name}: mandatory component {comp.name!r} ({shown}) is "
                    f"missing or out of order (X.690 8.9.2)",
                    tlv.offset,
                )
        if later == len(flat):
            known = index
            index = _after_additions(self, children, index, flat, later, strictness)
            known = index - known
        if index != len(children):
            raise Asn1Error(
                f"{self.name}: {len(children) - index} unexpected trailing component(s)", tlv.offset
            )
        violation = additions_violation(self, out, later=known > 0)
        if violation:
            raise Asn1Error(violation, tlv.offset)
        return out


@dataclass(repr=False)
class SetOf(Asn1Type):
    """SET OF (X.690 §8.12): unordered as an abstract value.

    DER fixes the order the octets appear in -- §11.6 requires ascending order of the
    component encodings -- so the encoder SORTS rather than preserving input order.
    That is the whole point of a canonical encoding: two peers holding the same set
    must produce the same octets, and therefore the same digest.
    """

    element: Asn1Type
    name: str = "SET OF"
    #: A SIZE constraint on the number of occurrences (X.680 §51.5).
    constraint: object | None = None
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: What the notation calls an item, in a value and in XER, shown in the repr only when present:
    #: the identifier written before the element's type (X.680 §26.9, §26.12), and the type reference
    #: that type is written as, under its tags and constraints (§26.10).
    identifier: str | None = _field(default=None, repr=False)
    reference: str | None = _field(default=None, repr=False)
    #: As `Primitive.table_values` and `Primitive.table_extensible`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)

    def untagged_tag(self) -> Tag:
        return Tag(TagClass.UNIVERSAL, Universal.SET, True)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        return Tag(TagClass.UNIVERSAL, Universal.SET, True)

    def encode(self, value) -> Tlv:
        children = [self.element.encode(v) for v in value]
        tlv = Tlv(self.untagged_tag(), b"", _sorted_set_of(children))
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> list:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        self.require_tag(tlv)
        if not tlv.constructed:
            raise Asn1Error(f"{self.name} must be constructed (X.690 8.12.1)", tlv.offset)
        # §11.6, here and not only in the schema-free walk, which sees no SET OF under an
        # IMPLICIT tag: `[0] IMPLICIT SET OF INTEGER` read `a0 06 02 01 02 02 01 01` as DER.
        if strictness is Strictness.DER and not set_of_ordered(tlv.children):
            raise Asn1Error(
                f"{self.name}: components are not in ascending order (X.690 11.6)", tlv.offset
            )
        return [self.element.decode(c, strictness=strictness) for c in tlv.children]


@dataclass(repr=False)
class Set(Asn1Type):
    """SET (X.690 §8.11): components identified by tag, not by position.

    Because the wire order carries no information, DER fixes it: the components are
    emitted in ascending tag order. Decoding accepts them in any order, which is what
    makes a SET a SET rather than a SEQUENCE with a different tag.
    """

    components: tuple[Component, ...]
    name: str = "SET"
    #: True when the component list carried a `...` extension marker (X.680 §25.1).
    extensible: bool = False
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: As `Sequence.trailing`: only the rules that write a SET in the definition's order read it.
    trailing: int = _field(default=0, repr=False)
    #: As `Primitive.table_values` and `Primitive.table_extensible`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)

    def untagged_tag(self) -> Tag:
        return Tag(TagClass.UNIVERSAL, Universal.SET, True)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        return Tag(TagClass.UNIVERSAL, Universal.SET, True)

    def check_tags(self) -> None:
        """X.680 §27.3: the components' tags are distinct, and each addition's comes after those of
        the additions before it."""
        shown, marks = _listed(self)
        _hold_distinct(self.name, shown, "27.3")
        additions = [item for item, (_optional, addition) in zip(shown, marks) if addition]
        _hold_ascending(self.name, additions, "27.3")

    def encode(self, value: dict) -> Tlv:
        # A version bracket's members are components of this SET (X.690 §8.11.2).
        components = flat_components(self.components)
        unknown = unknown_components(components, value)
        if unknown:
            raise Asn1Error(f"{self.name}: unknown component(s) {unknown}")
        violation = additions_violation(self, value)
        if violation:
            raise Asn1Error(violation)
        children: list[Tlv] = []
        for comp in components:
            if comp.name not in value:
                if comp.optional or comp.has_default:
                    continue
                raise Asn1Error(f"{self.name}: component {comp.name!r} is mandatory")
            item = open_type_octets(
                comp, value, value[comp.name], lambda t, v: encode_tlv(t.encode(v))
            )
            if holds_default(comp, item):  # §11.5
                continue
            children.append(_apply_tag(comp, comp.type.encode(item)))
        # §10.3: by tag (X.680 8.6), an untagged CHOICE by its chosen alternative's. Sorted as
        # a SET OF's octets (§11.6) instead, `[1] INTEGER` (81) went before `[0] SEQUENCE` (A0).
        children.sort(key=lambda c: (int(c.tag.cls), c.tag.number))
        tlv = Tlv(self.untagged_tag(), b"", children)
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> dict:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        self.require_tag(tlv)
        if not tlv.constructed:
            raise Asn1Error(f"{self.name} must be constructed (X.690 8.11.1)", tlv.offset)
        if strictness is Strictness.DER and not tag_ordered(tlv.children):
            raise Asn1Error(
                f"{self.name}: components are not in ascending tag order (X.690 10.3)", tlv.offset
            )
        remaining = list(tlv.children)
        out: dict[str, object] = {}
        flat = flat_components(self.components)
        for comp in flat:
            for position, child in enumerate(remaining):
                if _matches_any(child, comp):
                    out[comp.name] = comp.type.decode(
                        _strip_tag(comp, child), strictness=strictness
                    )
                    _refuse_present_default(self, comp, out[comp.name], strictness, child.offset)
                    del remaining[position]
                    break
            else:
                if comp.has_default:
                    out[comp.name] = comp.default
                elif not comp.optional:
                    raise Asn1Error(
                        f"{self.name}: mandatory component {comp.name!r} is missing (X.690 8.11.2)",
                        tlv.offset,
                    )
        if self.extensible:  # what is left is a later version's, or a component written twice
            twice = [child for child in remaining if any(_matches_any(child, c) for c in flat)]
            for child in remaining:
                _hold_later(child, strictness)
            remaining = twice
        if remaining:
            raise Asn1Error(
                f"{self.name}: {len(remaining)} component(s) match no alternative", tlv.offset
            )
        violation = additions_violation(self, out)
        if violation:
            raise Asn1Error(violation, tlv.offset)
        return out


@dataclass(repr=False)
class Choice(Asn1Type):
    """CHOICE (X.680 §29): exactly one alternative, identified by its tag.

    A CHOICE has NO TAG OF ITS OWN (§29.1) -- the encoding is the chosen alternative's
    encoding, unchanged. Two consequences the model has to carry:

    * `base_tag` cannot answer, so it raises rather than inventing one. A CHOICE
      component is matched through `Component.expected_tags` instead.
    * X.680 §31.2.7 forbids an IMPLICIT tag on a CHOICE: an implicit tag REPLACES the
      base tag, and replacing the tag of an untagged type would erase the only thing
      that says which alternative was chosen. A context tag on a CHOICE must therefore
      be explicit, and `Component` is checked for that here.

    Values are `(alternative_name, value)` pairs -- a bare value would be ambiguous
    whenever two alternatives accept the same Python type.
    """

    alternatives: tuple[Component, ...]
    name: str = "CHOICE"
    #: True when the alternative list carried a `...` extension marker (X.680 §25.1).
    extensible: bool = False
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: As `Primitive.table_values` and `Primitive.table_extensible`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)

    def __post_init__(self) -> None:
        for alt in self.alternatives:
            if (
                alt.tag is not None
                and not alt.explicit
                and isinstance(alt.type, Choice)
                and not alt.type.tags
            ):
                raise Asn1Error(
                    f"{self.name}: alternative {alt.name!r} tags a CHOICE implicitly; "
                    f"X.680 31.2.7 requires EXPLICIT"
                )
        try:
            self.check_tags()
        except IncompleteReference:
            # A recursive alternative whose tags need the type still being built: the front
            # end checks again once the module is complete (`check_tags`).
            self.tags_checked = False
        else:
            self.tags_checked = True

    def check_tags(self) -> None:
        """X.680 §29.3, §29.7: the alternatives' tags are distinct, and each addition's comes after
        those of the additions before it."""
        shown = [(repr(alt.name), _shown_tags(alt)) for alt in self.alternatives]
        _hold_distinct(self.name, shown + [_LATER] * self.extensible, "29.3")
        additions = [item for item, alt in zip(shown, self.alternatives) if alt.extension]
        _hold_ascending(self.name, additions, "29.7")

    def untagged_tag(self) -> Tag:
        raise Asn1Error(
            f"{self.name}: a CHOICE has no tag of its own (X.680 29.1); tag the "
            f"component that references it, EXPLICITly (X.680 31.2.7)"
        )

    def base_tag(self) -> Tag:
        return _own_tag(self, 0) if self.tags else self.untagged_tag()

    def alternative_tags(self) -> tuple[Tag, ...]:
        if self.tags:  # a tagged CHOICE shows its own tag (X.680 31.2.7)
            return (self.base_tag(),)
        return tuple(t for alt in self.alternatives for t in alt.expected_tags())

    def encode(self, value) -> Tlv:
        chosen, payload = choice_parts(self, value)
        for alt in self.alternatives:
            if alt.name == chosen:
                tlv = _apply_tag(alt, alt.type.encode(payload))
                return _with_own_tags(self, tlv) if self.tags else tlv
        raise Asn1Error(f"{self.name}: {chosen!r} is not an alternative")

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> tuple:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        for alt in self.alternatives:
            if _matches_any(tlv, alt):
                return (alt.name, alt.type.decode(_strip_tag(alt, tlv), strictness=strictness))
        raise Asn1Error(f"{self.name}: {tlv.tag} matches no alternative (X.680 29.1)", tlv.offset)


@dataclass(frozen=True)
class Contained:
    """An open type's value as the ABSTRACT value of the type its table selects (X.681 14,
    X.682 10.19-10.20), for every encoding rule to write with its own rules: the contained
    value's DER inside DER, its PER inside a PER open type (X.691 11.2), its OER inside an OER
    one (X.696 30), its JER and XER in theirs. An open type given as bytes is carried as the
    octets it is -- the contained value's encoding under the rule writing it -- which is the
    one representation left when no table names the type; given as `Contained`, the type is
    resolved from the enclosing value's governing components, and a value no row selects is
    refused by name rather than written in some rule's octets. A decoder hands the octets back
    with `<name>.resolved` beside them (`resolve_open_type`), which a transcoder wraps here."""

    value: object


def selected_type(comp: Component, siblings: dict):
    """The type `comp`'s table selects (X.682 10.19-10.20) given the enclosing value's
    `siblings`, or None: no table, a governing component absent, or no single row."""
    inner = comp.type
    if not isinstance(inner, OpenType) or inner.table is None or not inner.governing:
        return None
    context = {path: siblings[path[-1]] for path in inner.governing if path[-1] in siblings}
    return inner.resolve(context)


def open_type_octets(comp: Component, siblings: dict, value, encode):
    """`value`, an open type component's, as the octets the caller's rule carries: bytes as
    they are; a `Contained` value encoded by `encode(type, inner)` as the type its table
    selects -- one helper for every rule, so none can resolve differently."""
    if not isinstance(value, Contained):
        return value
    contained = selected_type(comp, siblings)
    if contained is None:
        raise Asn1Error(
            f"{comp.name}: a Contained value names no type -- the open type's table selects no "
            f"single row for the governing values given (X.682 10.19-10.21)"
        )
    return encode(contained, value.value)


def as_contained(kind, value, depth: int = 0):
    """`value`, a decoded value of `kind`, with every open type its decoder resolved
    (`<name>.resolved`) replaced by `Contained` of that resolution, and the `.resolved` keys
    dropped: a value whose open types any rule can encode with its own rules, which is what
    transcoding one rule's octets into another's needs (X.691 11.2, X.696 30). An open type the
    decoder left unresolved stays the octets it arrived in."""
    if depth > MAX_RECURSION:
        raise Asn1Error(f"{getattr(kind, 'name', '?')}: nested past {MAX_RECURSION} levels")
    if isinstance(kind, Reference):
        return as_contained(kind.resolved(), value, depth + 1)
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        out = {}
        for comp in flat_components(kind.components):
            if comp.name not in value:
                continue
            resolved_key = f"{comp.name}{RESOLVED_SUFFIX}"
            if isinstance(comp.type, OpenType) and resolved_key in value:
                contained = selected_type(comp, value)
                out[comp.name] = (
                    Contained(as_contained(contained, value[resolved_key], depth + 1))
                    if contained is not None
                    else value[comp.name]
                )
            else:
                out[comp.name] = as_contained(comp.type, value[comp.name], depth + 1)
        return out
    if isinstance(kind, (SequenceOf, SetOf)) and isinstance(value, list):
        return [as_contained(kind.element, item, depth + 1) for item in value]
    if isinstance(kind, Choice) and isinstance(value, tuple) and len(value) == 2:
        for alt in flat_components(kind.alternatives):
            if alt.name == value[0]:
                return (value[0], as_contained(alt.type, value[1], depth + 1))
    return value


def resolve_open_type(comp: Component, decoded: dict, decode) -> None:
    """X.682 10.19/10.20 for any rule: once the governing siblings are in `decoded`, the open
    type's octets decoded by `decode(type, octets)` -- the rule's own decoder, held to a
    complete encoding -- as the type its table selects, beside them under `<name>.resolved`.
    PER and OER carried the octets and resolved nothing; DER resolved them (`_resolve_open_type`
    below, which calls this). A row the octets do not decode as leaves them unresolved."""
    octets = decoded.get(comp.name)
    if not isinstance(octets, (bytes, bytearray)):
        return
    contained = selected_type(comp, decoded)
    if contained is None:
        return
    try:
        decoded[f"{comp.name}.resolved"] = decode(contained, bytes(octets))
    except Asn1Error:
        return


def _resolve_open_type(comp: Component, decoded: dict, strictness: Strictness) -> None:
    """X.682 §10.19/§10.20: decode a table-constrained open type as its selected type.

    An open type's octets are the contained value's COMPLETE encoding, so once the governing
    siblings are known the contained type is decodable in place. Because a SEQUENCE decodes
    its components in definition order and §10.15 requires the referenced components to be
    in the same enclosing type, the governing values are already in `decoded` by the time the
    referencing component arrives -- which is the whole reason this can happen during the
    walk rather than in a second pass.

    The resolved value is added ALONGSIDE the octets rather than replacing them, under
    `<name>.resolved`. Replacing them would break the encode/decode round trip (the encoder
    needs the octets back) and would also throw away the one honest representation when the
    row is unknown. §12.9 permits a peer to use an object outside an extensible set, so an
    unresolvable open type is ordinary traffic, not a fault.
    """
    inner = comp.type
    if isinstance(inner, Primitive) and inner.contains is not None:
        # X.682 §11.4: the octets ARE an encoding of `contains`, so no sibling is needed.
        octets = decoded.get(comp.name)
        if isinstance(octets, (bytes, bytearray)):
            try:
                decoded[f"{comp.name}.resolved"] = inner.contains.decode(
                    decode_one(bytes(octets)), strictness=strictness
                )
            except Asn1Error:
                pass
        return
    # The row said one type and the octets may be another. That is a real disagreement, but it
    # belongs to the caller that chose to trust the table, not to the structural decode -- the
    # octets are still exactly what arrived, and they stay available.
    resolve_open_type(
        comp, decoded, lambda t, octets: t.decode(decode_one(octets), strictness=strictness)
    )


def _sorted_set_of(children: list[Tlv]) -> list[Tlv]:
    """X.690 §11.6 ordering: ascending, shorter encodings padded with zero octets.

    The padding is what makes the comparison a total order on encodings of unequal
    length; it mirrors `der.py`, so what the encoder emits is exactly what
    `der_violations` accepts.
    """
    if len(children) < 2:
        return children
    encoded = [encode_tlv(c) for c in children]
    width = max(len(e) for e in encoded)
    return [
        c for _, c in sorted(zip(encoded, children), key=lambda pair: pair[0].ljust(width, b"\x00"))
    ]


def _matches(tlv: Tlv, expected: Tag) -> bool:
    return tlv.tag.cls is expected.cls and tlv.tag.number == expected.number


def _matches_any(tlv: Tlv, comp: Component) -> bool:
    # An untagged open type accepts ANY tag: the schema does not fix its contained type,
    # so there is nothing to compare against (X.681 14). This is what lets
    # `parameters ANY OPTIONAL` sit at the end of AlgorithmIdentifier and absorb whatever
    # the algorithm actually carries.
    if comp.tag is None:
        kind = _shown_by(comp.type)
        if isinstance(kind, OpenType) and not kind.tags:
            return True
    return any(_matches(tlv, tag) for tag in comp.expected_tags())


def _after_additions(kind, children, index: int, flat, at: int, strictness: Strictness) -> int:
    """Where a SEQUENCE's `children` go on after the additions of a later version, which start at
    `index` when there are any, before the component `flat[at]`: at the first that one of the root
    components after them takes, up to the first of those that has to be there. X.680 §25.7 keeps the
    two apart by their tags, and §25.6 the first addition from the OPTIONAL and DEFAULT components
    just before it: with the tag of one of those, it is that one out of its place, or there twice."""
    stops = []
    for comp in flat[at:]:
        stops.append(comp)
        if not (comp.optional or comp.has_default):
            break
    first = index
    while index < len(children) and not any(_matches_any(children[index], c) for c in stops):
        child = children[index]
        for comp in reversed(flat[:at]) if index == first else ():
            written = comp.origin or comp
            if not (written.optional or written.has_default):
                break
            if any(_matches(child, tag) for tag in comp.expected_tags()):
                raise Asn1Error(
                    f"{kind.name}: component {comp.name!r} is out of its place or there twice "
                    f"(X.690 8.9.2, X.680 25.6)",
                    child.offset,
                )
        _hold_later(child, strictness)
        index += 1
    return index


def _refuse_present_default(
    kind, comp: Component, value, strictness: Strictness, offset: int
) -> None:
    """X.690 §11.5: under DER a component equal to its DEFAULT shall not be encoded.

    The encoders have always honoured this -- `encode` skips such a component -- but the
    decoders did not, so `30 06 02 01 01 02 01 07` and `30 03 02 01 07` BOTH decoded to
    the same abstract value under strict DER. Two accepted byte strings for one value is
    exactly what a canonical encoding exists to prevent, and StreamPack digests the octets
    it receives, so the looser half of the pair was a second spelling of an attested
    artifact.

    Only under DER. §11.5 is a clause-11 restriction; BER permits the redundant component
    and the BER decode path must keep accepting it.
    """
    if strictness is not Strictness.DER or not comp.has_default:
        return
    if holds_default(comp, value):
        raise Asn1Error(
            f"{kind.name}: component {comp.name!r} is present and equal to its DEFAULT "
            f"{comp.default!r}; DER shall not encode it (X.690 11.5)",
            offset,
        )


def _own_tag(kind, index: int) -> Tag:
    """Layer `index` of `kind`'s own tags as the wire shows it: constructed when EXPLICIT
    (§8.14.3), else with the constructed bit of what it replaces (§8.14.4)."""
    cls, number, explicit = kind.tags[index]
    if explicit:
        return Tag(cls, number, True)
    below = _own_tag(kind, index + 1) if index + 1 < len(kind.tags) else kind.untagged_tag()
    return Tag(cls, number, below.constructed)


def _with_own_tags(kind, tlv: Tlv) -> Tlv:
    """`tlv` under `kind`'s own tags, innermost first (X.690 §8.14)."""
    for cls, number, explicit in reversed(kind.tags):
        if explicit:  # §8.14.3: wrap
            tlv = Tlv(Tag(cls, number, True), b"", [tlv])
        else:  # §8.14.4: replace, keeping the constructed bit
            tlv = Tlv(
                Tag(cls, number, tlv.tag.constructed), tlv.content, tlv.children, offset=tlv.offset
            )
    return tlv


def _without_own_tags(kind, tlv: Tlv) -> Tlv:
    """The encoding inside `kind`'s own tags, each one checked as it is taken off (X.690
    §8.1.2, §8.14): a schema-directed decode is told the tag to expect."""
    for index, (cls, number, explicit) in enumerate(kind.tags):
        if tlv.tag.cls is not cls or tlv.tag.number != number:
            raise Asn1Error(
                f"{kind.name}: expected {Tag(cls, number, explicit)} but the encoding carries "
                f"{tlv.tag} (X.690 8.1.2)",
                tlv.offset,
            )
        if explicit:  # §8.14.3: unwrap the nesting
            if not tlv.constructed or len(tlv.children) != 1:
                raise Asn1Error(
                    f"{kind.name}: explicitly tagged [{number}] must wrap exactly one "
                    f"encoding (X.690 8.14.3)",
                    tlv.offset,
                )
            tlv = tlv.children[0]
        else:  # §8.14.4: restore the tag this one replaced
            below = _own_tag(kind, index + 1) if index + 1 < len(kind.tags) else kind.untagged_tag()
            tlv = Tlv(
                Tag(below.cls, below.number, tlv.tag.constructed),
                tlv.content,
                tlv.children,
                offset=tlv.offset,
            )
    return tlv


def _apply_tag(comp: Component, base: Tlv) -> Tlv:
    if comp.tag is None:
        return base
    if comp.explicit:  # §8.14.3
        return Tlv(Tag(comp.tag_class, comp.tag, True), b"", [base])
    return Tlv(
        Tag(comp.tag_class, comp.tag, base.tag.constructed),  # §8.14.4
        base.content,
        base.children,
        offset=base.offset,
    )


def _strip_tag(comp: Component, tlv: Tlv) -> Tlv:
    if comp.tag is None:
        return tlv
    if comp.explicit:  # §8.14.3: unwrap the nesting
        if len(tlv.children) != 1:
            raise Asn1Error(
                f"explicitly tagged [{comp.tag}] must wrap exactly one encoding (X.690 8.14.3)",
                tlv.offset,
            )
        return tlv.children[0]
    base = comp.type.base_tag()  # §8.14.4: restore the base tag
    return Tlv(
        Tag(base.cls, base.number, tlv.tag.constructed),
        tlv.content,
        tlv.children,
        offset=tlv.offset,
    )


@dataclass
class Module:
    """A named collection of types, with the OID that identifies it on the wire."""

    name: str
    oid: tuple[int, ...]
    types: dict[str, Asn1Type] = field(default_factory=dict)

    def encode(self, type_name: str, value) -> bytes:
        return encode_tlv(self.types[type_name].encode(value))

    def decode(self, type_name: str, data: bytes, *, strictness: Strictness = Strictness.DER):
        tlv = decode_one(data)
        if strictness is Strictness.DER:
            from .der import require_der

            # The schema tells a SET (10.3) from a SET OF (11.6); the walk checks the rest.
            require_der(tlv, schema=True)
        return self.types[type_name].decode(tlv, strictness=strictness)


__all__ = [
    "MAX_RECURSION",
    "Asn1Type",
    "as_contained",
    "Choice",
    "choice_parts",
    "Component",
    "Contained",
    "IncompleteReference",
    "Module",
    "OpenType",
    "Primitive",
    "Reference",
    "Sequence",
    "SequenceOf",
    "RESOLVED_SUFFIX",
    "Set",
    "SetOf",
    "resolve",
    "resolve_open_type",
    "holds_default",
    "open_type_octets",
    "selected_type",
    "settled_bits",
    "through",
    "unknown_components",
]
