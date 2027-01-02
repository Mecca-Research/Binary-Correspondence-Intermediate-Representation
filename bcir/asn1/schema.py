"""The types of ASN.1 as every rail here has them, and X.690's encoding of them.

`der.py` checks what is visible in the octets alone. The rest is said of the *type definition*: a component with
OPTIONAL or DEFAULT may be absent, and stands where the definition has it (X.690 8.9.3); DER leaves out a component
whose value is its DEFAULT's (11.5); the tag of what is absent, added or unknown decides whose a tag is (X.680 25.6,
52.7). So this module has the components and alternatives with their tags, optionality, defaults and extensions, and
the constructors over them; what a table or a type constraint tells an open type (X.682 10, X.680 51.6); what a string
contains (X.682 11); and what a later version added (`Later`). Each encodes and decodes itself by X.690, and the
other rules (`per`, `oer`, `xer`, `jer`, `gser`) walk the same objects.

The front end (`bcir.frontends.asn1.lower`) makes them of a module, with classes, parameters and constraints
resolved: what is left of a constraint is a `constraints.Constraint` beside the type. They can be written by
hand as well, as BCIR's own ABI projections are.

A tag written with a component is IMPLICIT, replacing the tag of the type (X.690 8.14.4), unless it says
`explicit=True`, which wraps the encoding in a constructed one (8.14.3).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import reprlib
from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass, replace
from dataclasses import field as _field  # OpenType has a member named `field`
from decimal import Decimal
from typing import NamedTuple

from .codec import Strictness, from_tlv, require_null, to_tlv
from .der import set_of_ordered, tag_ordered
from .tags import Asn1Error, Tag, TagClass, Universal
from .tlv import DEFAULT_MAX_DEPTH, Tlv, decode_one, encode_tlv
from .values import (
    TIME_TYPES,
    BitString,
    padding_set,
    real_key,
    set_of_key,
    trimmed_bits,
    value_shown,
    widened_bits,
)

#: How many times one value may pass through a recursive type reference, on every encoding
#: rule and in both directions. A recursive type admits values of any depth; a codec that
#: follows attacker-chosen depth by recursion is a stack-exhaustion surface, and one that
#: follows a caller's cyclic value never returns. The bound is the constructed nesting the BER
#: reader follows (`tlv.DEFAULT_MAX_DEPTH`), so no rail admits a recursion every other rail
#: refuses for depth alone.
MAX_RECURSION = DEFAULT_MAX_DEPTH

_RECURSION_LEVEL = contextvars.ContextVar("bcir_asn1_recursion_level", default=0)


class BoundReached(Asn1Error):
    """A message has reached a bound of BCIR's own, which says nothing of a value in it. Who takes a refusal for an
    answer, as that an element is not there, lets this one pass."""


def _too_deep(rail: str, reference: "Reference") -> BoundReached:
    return BoundReached(
        f"{rail}: {reference.target_name} recurses deeper than {MAX_RECURSION} levels, "
        f"the bound every rail keeps on a recursive type (the BER reader's nesting bound)"
    )


def through(rail: str, reference: "Reference", fn, *args, **kwargs):
    """`fn(*args, **kwargs)` one level deeper into the recursive `reference`, refused past
    MAX_RECURSION: the one guard every rail takes when it passes through a `Reference`
    (laws.md L14). The level is a context variable, restored on every exit, so concurrent
    codecs do not share a count and a refusal unwinds it. A plain call rather than a context
    manager: it runs once per level of every recursive value."""
    level = _RECURSION_LEVEL.get()
    if level >= MAX_RECURSION:
        raise _too_deep(rail, reference)
    token = _RECURSION_LEVEL.set(level + 1)
    try:
        return fn(*args, **kwargs)
    finally:
        _RECURSION_LEVEL.reset(token)


class _Message:
    """The message that is being written or read: what all that is in it has taken of a bound together."""

    __slots__ = ("empty", "inner", "most", "texts")

    def __init__(self) -> None:
        #: The list elements and the characters that took no bits of it (`empty_element`), and how many of them it
        #: may have: the bound of every message, or what a caller has set below it (`fewer_empty`).
        self.empty = 0
        self.most = MAX_EMPTY_ELEMENTS
        #: The texts being written now that strings contain, each a part of the one before, and how many octets
        #: those have had that were a part of another (`text_within`).
        self.texts = self.inner = 0


_MESSAGE: contextvars.ContextVar = contextvars.ContextVar("bcir_asn1_message", default=None)


def in_message(fn, *args, **kwargs):
    """`fn(*args, **kwargs)`, which writes or reads a value inside another's encoding, within the message that
    is being written or read; and where there is none, a type's own method having been called, within one of
    its own."""
    if _MESSAGE.get() is not None:
        return fn(*args, **kwargs)
    token = _MESSAGE.set(_Message())
    try:
        return fn(*args, **kwargs)
    finally:
        _MESSAGE.reset(token)


def one_message(fn):
    """`fn`, which writes or reads a whole message, as its callers have it. All that is in the message is under
    one set of bounds (`_Message`), and one that nests deeper than the interpreter's stack has room for is
    refused by name.

    How much room there is depends on where the call comes from, and on nothing in the message: a
    `RecursionError` says nothing of a value. So no handler on its way may take it for an answer, as
    `holds_default` takes a refusal, or what a decoder gives would depend on its caller; and it becomes a
    refusal here alone, where all of the message is undone. Within a message `fn` is the codec of a value in
    it and lets it pass, as a type's own `encode` and `decode` do, of which the codecs are made."""

    @functools.wraps(fn)
    def called(*args, **kwargs):
        if _MESSAGE.get() is not None:
            return fn(*args, **kwargs)
        try:
            return in_message(fn, *args, **kwargs)
        except RecursionError:
            names = [each.name for each in (*args, *kwargs.values()) if isinstance(each, Asn1Type)]
            raise BoundReached(f"{(names or ['ASN.1'])[0]}: {TOO_DEEP}") from None

    return called


#: What a message is refused with that the interpreter's stack has no room for.
TOO_DEEP = "the value nests deeper than the stack of this interpreter has room for"

#: How many list elements, and in UNALIGNED PER characters of strings, that take no bits of it one message
#: may have. A NULL, an empty SEQUENCE and, in PER, any type of one value, and in its UNALIGNED variant each
#: character of an alphabet of one, are encoded as nothing, so nothing a peer sends bounds how many it claims:
#: `SEQUENCE OF NULL` is a count of up to 2^1016 in OER, in PER a `SIZE (60000)` list of such lists is
#: 3.6 billion elements in no bits at all, and `IA5String (FROM ("a"))` has 64K characters in an octet.
#: One bound for the whole message, since a bound on each list is multiplied by however many lists the
#: message has.
MAX_EMPTY_ELEMENTS = 1 << 20


def empty_element(rail: str, kind, many: int = 1) -> None:
    """Count `many` elements of the list, or characters of the string, `kind` that take no bits, refused
    past MAX_EMPTY_ELEMENTS, or past what a caller has set below it for this message."""
    message = _MESSAGE.get()
    message.empty += many
    if message.empty > message.most:
        raise BoundReached(
            f"{rail}: {kind.name}: the message has more than {message.most} list elements "
            f"that take no bits, or characters that take none, the bound this decoder keeps on them"
        )


def fewer_empty(most: int) -> None:
    """A caller's bound on the list elements and the characters without bits of the message that is being read. A
    bound is made tighter and never wider: above the one that the message has, it changes nothing."""
    message = _MESSAGE.get()
    message.most = min(message.most, max(most, 0))


def elements_to_read(count: int, octets: int) -> int:
    """How far to count the elements of a list that says it has `count` of them, with `octets` behind that. Each of them
    takes an octet or is an `empty_element`, so with one more than the octets and the empty ones there may be the list is
    refused, and the number that its sender wrote is not what a loop counts to: a step of `range` takes as long as its
    end is, and a quantity of 16 KiB was six seconds."""
    return min(count, octets + MAX_EMPTY_ELEMENTS + 1)


#: How many octets the texts may have, in one message, that strings contain within the text that another string
#: contains. A rule of text writes the octets of a string as digits, two for each or, of a BIT STRING in XER, eight,
#: and what a string contains may be such a text (X.682 11.4, 11.6). So each string doubles the text in it, and of n
#: of them, each in the next, the outermost has 2^n times the text of the innermost, for a value and in every other
#: rule an encoding that grows by a few octets with each.
MAX_INNER_TEXT = 1 << 22


def text_within(kind: "Primitive", write, *args) -> bytes:
    """`write(*args)`, the text that a value of the string type `kind` contains, held to MAX_INNER_TEXT."""
    message = _MESSAGE.get()
    if message is None:
        return in_message(text_within, kind, write, *args)
    message.texts += 1
    try:
        text = write(*args)
    finally:
        message.texts -= 1
    if message.texts:
        message.inner += len(text)
        if message.inner > MAX_INNER_TEXT:
            raise BoundReached(
                f"{kind.name}: the texts that strings contain, within the text that another string contains, have "
                f"more than {MAX_INNER_TEXT} octets in this message, the bound this encoder keeps on them: each "
                f"string doubles the text in it, whose octets it has as digits"
            )
    return text


class _NoDefault:
    """Sentinel distinguishing "no DEFAULT" from "DEFAULT is None".

    A class with a fixed `__repr__` rather than a bare `object()`, because this value is
    reachable from `repr(schema)` -- it is the default of `Component.default`, so every
    SEQUENCE and CHOICE component that does not declare a DEFAULT carries it. A bare
    `object()` reprs as `<object object at 0x7f...>`, so a certificate's `schema_digest`,
    which was that of the type's repr then (`identity.schema_identity` now), was a function
    of where CPython happened to place one sentinel in the heap: three runs of the same
    program over the same schema produced three different certificates. Stable within a
    process, which is why no test caught it, and different on every run, which is the
    opposite of what a content address is for.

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


class DefaultToRead:
    """What stands for a DEFAULT, in each component that has it, until a front end has read it: the value of a
    type whose definition is not complete yet, as where the type contains itself (X.680 3.8.61). The front end
    says what it is once it can (`settle`), and to what asks before, if it can by then (`value`)."""

    def __init__(self) -> None:
        self._holders: list[Component] = []

    def held_by(self, component: "Component") -> None:
        self._holders.append(component)

    def settle(self, value) -> None:
        for component in self._holders:
            object.__setattr__(component, "default", value)
        self._holders = []

    def value(self):
        raise NotImplementedError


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
    #: How the type is written, which the structures of X.692 11 show and no encoding rule does: the number of the
    #: first tag there, or None; and of the type reference that it is under its tags and constraints the names of
    #: the module whose text has it (`LoweredModule.index`), the module written before it, or None, and the name,
    #: which is "" for a type that is written in full.
    notation: tuple | None = field(default=None, repr=False, compare=False)
    #: The NAME that its module gives it, by its category, or None (`jer_instructions`): one of the type written here,
    #: which no type that is referred to by its name passes on (X.697 9.9, 16.1.3).
    instructions: dict | None = field(default=None, repr=False, compare=False)

    @reprlib.recursive_repr()
    def __repr__(self) -> str:
        """A dataclass's repr, with a NAME shown only where there is one (`Asn1Type.__repr__`)."""
        shown = [f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if f.repr]
        if self.instructions:
            shown.append(f"instructions={list(self.instructions.values())!r}")
        return f"Component({', '.join(shown)})"

    def __post_init__(self) -> None:
        if self.group is not None:
            flat = tuple(_as_component(m, member=True) for m in self.group)
        else:
            view = _as_component(self)
            flat = None if view is self else (view,)
        object.__setattr__(self, "flat", flat)
        if isinstance(self.default, DefaultToRead):
            self.default.held_by(self)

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
    if len(root) > 1 and not isinstance(kind, Sequence):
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
    """What a later version added: this version knows no type to hold it to, and under DER it is
    still DER as far as an encoding shows without one."""
    if strictness is Strictness.DER:
        from .der import require_der

        require_der(child, schema=True)


def _der_tlv(what: str, octets: bytes) -> Tlv:
    """`octets`, an encoding of a type that is not known here, for an encoder of DER to write as they are: refused with
    `what` they are to be where they are not DER, as far as an encoding shows that without its type."""
    from .der import der_violations

    tlv = decode_one(octets)
    bad = der_violations(tlv, schema=True)
    if bad:
        raise Asn1Error(f"{what}'s DER, and these are not: {bad[0]}")
    return tlv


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


def additions_violation(
    kind,
    value,
    later: bool = False,
    rule: "Carrier | None" = None,
    around: "Enclosing | None" = None,
    left_out: "set[str] | None" = None,
) -> str | None:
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
    in, the component's own object, never counts. `rule` is as in `holds_default`, and `around` what
    is around `kind`, for the types that the components there tell.

    `left_out` is given the names of those that a mandatory one is absent before or beside, each at
    its DEFAULT: an encoder writes none of them, and asks about none again."""
    if not isinstance(value, dict):
        return None
    lacking = None  # the first mandatory addition to a SEQUENCE the value is without
    told = None  # `value` with the types of its open types, worked out where one is asked for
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
                at_default = value.get(member.name, member.default) is member.default
                if not at_default:
                    told = _all_told(kind, value, rule, around) if told is None else told
                    at_default = holds_default(member, told[member.name], rule)
                if at_default:
                    if left_out is not None:
                        left_out.add(member.name)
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


class _Shown(tuple):
    """The tags an encoding can begin with, as X.680 8.6 compares them, class and number, and what stands for
    those the schema does not name: in the order of the alternatives they are of, and looked up."""

    @functools.cached_property
    def each(self) -> frozenset:
        return frozenset(self)

    @functools.cached_property
    def ends(self) -> tuple | None:
        """The least and the greatest of the tags in the canonical order of X.680 8.6, None where there is none."""
        ranked = [(int(tag.cls), tag.number) for tag in self if isinstance(tag, Tag)]
        return (min(ranked), max(ranked)) if ranked else None


def _shown_tags(comp: Component) -> _Shown:
    """What an encoding of `comp` can begin with. An untagged CHOICE has any number of tags, and is told them
    once."""

    def shown() -> _Shown:
        return _Shown((*(Tag(tag.cls, tag.number) for tag in comp.expected_tags()), *_marks(comp)))

    kind = _shown_by(comp.type) if comp.tag is None else None
    return kind.told("shown", shown) if isinstance(kind, Choice) and not kind.tags else shown()


def _marks(comp: Component) -> list:
    """`_ANY` for an untagged open type, `_UNNAMED` for what a later version adds to an untagged CHOICE
    (X.680 29.9), and for one of those that is an alternative of an untagged CHOICE, the same."""
    if comp.tag is not None:  # which is what it begins with, whatever its type may be
        return []
    kind = _shown_by(comp.type)
    if kind.tags:
        return []
    if isinstance(kind, OpenType):
        return [_ANY]
    if not isinstance(kind, Choice):
        return []
    found = [_UNNAMED] if kind.extensible else []
    for alt in kind.alternatives:
        found += [mark for mark in _marks(alt) if mark not in found]
    return found


def _added_to(comp: Component) -> bool:
    """Whether `comp` can begin with a tag that this version does not name: it is an untagged CHOICE, and a later
    version adds to it, or to such a one among its alternatives."""
    kind = _shown_by(comp.type) if comp.tag is None else None
    return isinstance(kind, Choice) and not kind.tags and _UNNAMED in _shown_tags(comp).each


def later_in(kind: "Choice") -> Component | None:
    """The alternative of `kind` that has what begins with a tag of none of them: the untagged CHOICE to which a later
    version adds, None where there is none."""
    return kind.told("later in", lambda: next(filter(_added_to, kind.alternatives), None))


def open_ended(kind: "Choice") -> bool:
    """Whether a tag that no alternative of `kind` has can be one a later version added: to `kind`, or to an
    untagged CHOICE that is one of its alternatives (X.680 29.3, 52.7)."""
    return kind.extensible or later_in(kind) is not None


def _instead_of(flat, at: int) -> list[Component]:
    """The components that an encoding of a SEQUENCE without `flat[at]` can have in its place: those after it, as far
    as the first root component that has to be there. An addition is there only with each mandatory one before it, a
    version bracket's members among them (X.680 25.13, 25.15)."""

    def mandatory(comp: Component) -> bool:
        written = comp.origin or comp
        return not (written.optional or written.has_default)

    found, lacking = [], False
    for comp in flat[at:]:
        if comp.extension and lacking:
            continue
        found.append(comp)
        if mandatory(comp):
            if not comp.extension:
                break
            lacking = True
    return found[1:]


def others_there(kind, comp: Component) -> list[Component]:
    """The other components of `kind`, a SEQUENCE, SET or CHOICE, that an encoding can have where `comp` would be."""

    def others():
        flat = kind.alternatives if isinstance(kind, Choice) else flat_components(kind.components)
        at = [member.name for member in flat].index(comp.name)
        return _instead_of(flat, at) if isinstance(kind, Sequence) else flat[:at] + flat[at + 1 :]

    return kind.told(f"instead of {comp.name}", others)


def _instead(kind, comp: Component, tag: Tag) -> Component | None:
    """The one of `others_there` that begins with `tag`. Where `comp` can begin with a tag that this version does not
    name (`_added_to`), each one that is none of theirs is its own: X.680 25.6, 25.7, 27.3 and 29.3 keep their tags apart
    from those that it has in any version, and 52.7 has nothing that a later version adds among them."""
    return next((other for other in others_there(kind, comp) if _begins(other, tag)), None)


def _is_in_place(kind, comp: Component, tag: Tag) -> bool:
    """Whether what begins with `tag`, where an encoding of `kind` can have `comp`, is that: by its tag, or, of a tag
    that this version does not name, by its place (`_instead`)."""
    return _begins(comp, tag) or (_added_to(comp) and _instead(kind, comp, tag) is None)


def _is_later(value) -> bool:
    """Whether the encoding of `value` can begin with an alternative that a later version added: it is of a CHOICE that
    has one (`Later`), or that has such a value for an alternative of its own."""
    while True:
        if isinstance(value, tuple) and len(value) == 2:
            name, value = value
        elif isinstance(value, dict) and len(value) == 1:
            ((name, value),) = value.items()
        else:
            return False
        if isinstance(name, Later):
            return True


def hold_place(kind, comp: Component, value, tag: Tag) -> None:
    """Refuse the `value` that an encoder has for `comp`, whose encoding begins with `tag`, where a decoder would have
    another component of `kind` there: an alternative that a later version added elsewhere, with a tag that is another's
    here (X.680 52.7). Of any other value nothing is asked, for one is written while the types beside it are read
    (`IncompleteReference`): a DEFAULT, or what a module has in an open type."""
    taken = _instead(kind, comp, tag) if _is_later(value) else None
    if taken is not None:
        raise Asn1Error(
            f"{kind.name}: {comp.name!r} has an alternative that a later version added, with the tag {tag}, and here "
            f"that is {taken.name!r} (X.680 52.7)"
        )


def _hold_distinct(name: str, run, clause: str) -> None:
    """Refuse two members of `run` that show one tag: each is what it is called, and its tags. A tag
    that can be any is no other member's to share."""
    if len(run) < 2 or _are_distinct([tags for _, tags in run]):
        return
    open_ones = [called for called, tags in run if _ANY in tags]
    if open_ones:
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
            if tag == _UNNAMED:
                raise Asn1Error(
                    f"{name}: {other} and {called} can each begin with {tag}, so nothing tells them "
                    f"apart (X.680 52.7)"
                )
            raise Asn1Error(f"{name}: {other} and {called} share the tag {tag} (X.680 {clause})")


def _are_distinct(run: list[_Shown]) -> bool:
    """Whether no two of `run` show one tag, nor any of them one that can be any. The widest, which a CHOICE
    used any number of times can be, is looked up and not gone through."""
    widest = max(range(len(run)), key=lambda at: len(run[at]))
    seen: set = {_ANY}
    if _ANY in run[widest].each:
        return False
    for at, tags in enumerate(run):
        if at == widest:
            continue
        if not (seen.isdisjoint(tags) and run[widest].each.isdisjoint(tags)):
            return False
        seen.update(tags)
    return True


def _hold_ascending(name: str, additions, clause: str) -> None:
    """Refuse an addition to a SET or CHOICE whose tag does not come after those of the additions
    before it, in the canonical order of X.680 8.6."""
    last = None
    for called, tags in additions:
        if tags.ends is None:
            continue
        least, greatest = tags.ends
        if last is not None and least < last[0]:
            raise Asn1Error(
                f"{name}: the tag of extension addition {called} is below that of {last[1]}, an "
                f"addition before it (X.680 {clause})"
            )
        last = (greatest, called)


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


_LATER = ("what a later version adds", _Shown((_UNNAMED,)))


#: The key a decoder adds beside a component whose octets it resolves -- an open type selected
#: by its table, a string whose constraint says what it contains (`opened`) -- holding the decoded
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


def holds_default(comp: "Component", value, rule: "Carrier | None" = None) -> bool:
    """Whether `value` is `comp`'s DEFAULT -- the question X.690 §11.5, X.691 §19.5 and the
    canonical text rules each ask before omitting a component: the one predicate for it (laws.md
    L14). DER is canonical, so two values are one exactly when their DER is one. `rule` is the one
    that the octets in `value` are of, an open type's and a string's contents, where that is not DER,
    of which they are in the DEFAULT; and None for a value that is `comparable` as it is.

    Comparing the Python objects answered it wrongly both ways, and each wrong answer was DER this
    module's own strict decoder refuses (X.690 11.5), or a value lost. Unequal objects that are one
    value: a SET OF in another order; an open type's octets and the `Contained` a reader resolved
    them to; a decoder's `.resolved` enrichment; a component left out and the same at its DEFAULT;
    `'1'B` and `'1000'B` where the type has a NamedBitList (X.680 22.7). Equal objects that are
    two: `0.0 == -0.0`, and `True == 1`."""
    if not comp.has_default:
        return False
    if rule is not None and not rule.tlv:
        try:
            value = _place_all(comp.type, value, rule)
        except Asn1Error:
            return False
    try:
        return _beside_default(comp, value)[0]
    except Asn1Error:
        return False  # a value outside its type, for the caller's own encoder to refuse


def _beside_default(comp: "Component", value) -> tuple[bool, Tlv | None]:
    """`holds_default`, of a component that has one, and the DER of `value` where that took it: for
    the DER encoder to write and not to encode again, which for n components at a DEFAULT, one in
    another, would be 2^n times. So would the DER of the DEFAULT be, which the component keeps."""
    default = comp.default
    if isinstance(default, DefaultToRead):
        default = default.value()
    if type(value) is type(default) and isinstance(value, (bool, int, str, bytes)):
        # One object for one value, but of a time, which more than one text names (X.690 11.7 to 11.9).
        same, number = value == default, getattr(resolve(comp.type), "universal", 0)
        if same or not isinstance(value, str) or number not in TIME_TYPES:
            return same, None
    if isinstance(value, list) and isinstance(default, list) and len(value) != len(default):
        return False, None
    want = comp.__dict__.get("_default_der")
    if want is None:
        try:
            want = encode_tlv(comp.type.encode(default))
        except Asn1Error:  # a type the DER rail does not carry
            return type(value) is type(default) and _plain(value) == _plain(default), None
        object.__setattr__(comp, "_default_der", want)
    tlv = comp.type.encode(value)
    return encode_tlv(tlv) == want, tlv


def _component_der(comp: "Component", value) -> Tlv | None:
    """What DER writes for `comp` at `value`: nothing where that is its DEFAULT (X.690 11.5)."""
    same, tlv = _beside_default(comp, value) if comp.has_default else (False, None)
    return None if same else _apply_tag(comp, comp.type.encode(value) if tlv is None else tlv)


@dataclass(frozen=True, repr=False)
class Later:
    """What a later version of a type added to it, as a decoder of this version has it (X.680 6, 7.2): an item of an
    ENUMERATED, or the alternative that a CHOICE has. The value of that is the pair `(Later, octets)`, where one that
    this version names is the pair of a name and a value: the octets that the encoding has for the alternative, which
    are its TLV in BER and DER, in OER and PER those of the open type that holds it, in XER its element, and in JER
    and GSER the text of its value.

    `key` is what tells it from the others in the encoding: its tag in BER, DER and OER, by class and number, its
    index among the additions in PER, and its name in XER, JER and GSER, None where a CHOICE has none in JER (X.697
    31.2). An item that BER, DER or OER sends is its number, as each other is. `syntax` is the transfer syntax that it
    was read in, which is the one that it can be sent on in (`hold_later`)."""

    syntax: str
    key: object

    def __post_init__(self) -> None:
        if isinstance(self.key, Tag) and self.key.constructed:
            object.__setattr__(self, "key", Tag(self.key.cls, self.key.number))

    def __repr__(self) -> str:
        """All of it: a peer can send an index of more digits than Python writes, which is hexadecimal here."""
        key = self.key
        if isinstance(key, int) and key.bit_length() > 64:
            key = hex(key)
        elif not isinstance(key, Tag):
            key = repr(key)
        return f"Later({self.syntax!r}, {key})"

    def __str__(self) -> str:
        key = self.key
        if key is None:
            key = "a value with no name"
        elif not isinstance(key, Tag):
            key = f"{'addition ' if isinstance(key, int) else ''}{value_shown(key)}"
        return f"{key} under {self.syntax}"

    def canonical(self) -> "Later":
        """This one where the canonical rule of its variant has read it. With the same octets it is the same value."""
        return Later(_canonical_of(self.syntax), self.key)


def _canonical_of(syntax: str) -> str:
    return "DER" if syntax == "BER" else syntax.replace("BASIC-", "CANONICAL-")


def _sends_on(read: str, syntax: str) -> bool:
    """Whether what a decoder of the transfer syntax `read` had no name for may be written in `syntax`: in the same
    one (X.680 6, last paragraph), and what a canonical rule sent by the basic rule of its variant too, of which it is
    an encoding. Not the other way about: nothing here can hold the octets of a type that is not known to a canonical
    rule, and two spellings of one value would make two canonical encodings of it. BER's alone show in their tags
    what DER asks of what it passes over (`_hold_later`), and are held to that where they are written (`_der_tlv`)."""
    return read in (syntax, _canonical_of(syntax)) or (read, syntax) == ("BER", "DER")


#: What tells an addition from the others in an encoding, by the type of its `Later.key`; None is an item's number.
_TOLD_BY = {
    None: "its number",
    int: "its index among the additions",
    Tag: "its tag",
    str: "its name",
    type(None): "its value alone here (X.697 31.2)",
}


class OtherSyntax(Asn1Error):
    """An encoder's refusal of what a later version added and another transfer syntax sent (`hold_later`)."""


def hold_later(kind, later: Later, syntax: str, key: type | None = None, ours=()) -> None:
    """Refuse `later`, given to the encoder of `syntax` as a value of the ENUMERATED `kind` or in one of the CHOICE
    `kind`, where it is no addition of a version after this one, or came in another transfer syntax. An addition is told
    by a `key` there, None where an item is a number like any other, and `ours` are those of this version."""
    if not (kind.extensible if isinstance(kind, Choice) else kind.enum_extensible):
        why = "the type has no extension marker, and so no version adds to it (X.680 6)"
    elif not _sends_on(later.syntax, syntax):
        why = f"what has no name here is sent on in the transfer syntax it came in, not in {syntax} (X.680 6)"
        raise OtherSyntax(f"{kind.name}: {later}: {why}")
    elif key is None or type(later.key) is not key:
        why = f"{syntax} tells an addition by {_TOLD_BY[key]}"
    elif later.key in ours:
        why = "it is one that this version has a name for"
    else:
        return
    raise Asn1Error(f"{kind.name}: {later}: {why}")


def later_octets(kind, octets) -> bytes:
    """The `octets` beside a `Later` in a value of the CHOICE `kind`, once they are seen to be octets."""
    if not isinstance(octets, (bytes, bytearray)):
        raise Asn1Error(
            f"{kind.name}: the value of an alternative that a later version added is the octets it came in, not "
            f"{type(octets).__name__}"
        )
    return bytes(octets)


def tags_named(kind: "Choice") -> frozenset:
    """The tags, by class and number, that this version of the CHOICE `kind` has."""

    def tags() -> frozenset:
        shown = (tag for alt in kind.alternatives for tag in alt.expected_tags())
        return frozenset(Tag(tag.cls, tag.number) for tag in shown)

    return kind.told("tags named", tags)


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


def require_components(kind, value) -> dict:
    """`value`, given for a SEQUENCE or SET, once it is seen to be a mapping of component names: what every
    encoder asks before it looks one up."""
    if not isinstance(value, dict):
        raise Asn1Error(f"{kind.name}: expected a dict, got {type(value).__name__}")
    return value


def require_items(kind, value) -> list | tuple:
    """`value`, given for a SEQUENCE OF or SET OF, once it is seen to be a list: Python goes through a string
    and a mapping as well, by its characters and by its names, and neither is a list of values."""
    if not isinstance(value, (list, tuple)):
        raise Asn1Error(f"{kind.name}: expected a list, got {type(value).__name__}")
    return value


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
    #: The type this one is but for a constraint that no encoding rule sees (`subtype`), or None.
    unconstrained: "Asn1Type | None" = None
    #: The type that a tag, a constraint or an encoding instruction makes this one of (`derived`), or None.
    parent: "Asn1Type | None" = None
    #: The JER encoding instructions that its module gives this type and not `parent`, by their categories, with None for
    #: one that it takes off; or None (`jer_instructions`). To every other rule the type is what it is without them.
    instructions: dict | None = None

    def final_instructions(self) -> dict:
        """The JER encoding instructions that the type has of its module, by their categories: its own, and what it has
        of the types that it is made of (X.697 9.9, 13.1)."""
        final, of = {}, self
        while of is not None:
            for category, instruction in (of.instructions or {}).items():
                final.setdefault(category, instruction)
            of = of.parent
        return {category: given for category, given in final.items() if given is not None}

    @property
    def _made_of(self) -> tuple:
        """The lists the type is made of: its items and numbers, its components or its alternatives."""
        return ()

    def _known(self) -> tuple[tuple, dict]:
        """What was told of the lists that the type is made of, with those."""
        made_of, known = self._made_of, self.__dict__.get("_told")
        if known is None or any(one is not other for one, other in zip(known[0], made_of)):
            known = self.__dict__["_told"] = made_of, {}
        return known

    def told(self, what: str, tell):
        """What `tell` says of what the type is made of: once for the type and all that are `derived` from it."""
        _, known = self._known()
        if what not in known:
            known[what] = tell()
        return known[what]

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
        components of a SEQUENCE, the names of a list's items, what a constraint or a table
        constraint says of a constructed type and the encoding instructions shown only when there are
        some: a type without them reprs as it did before types carried any, and `certified.py` digests
        it."""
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
        shown += [
            f"{name}={getattr(self, name)!r}"
            for name in ("governing_levels", "table_relation")
            if getattr(self, name, None)
        ]
        shows = isinstance(self, (Primitive, SequenceOf, SetOf))  # which are printed with theirs
        if not shows and getattr(self, "constraint", None):
            shown.append(f"constraint={self.constraint!r}")
        if getattr(self, "table_values", None) is not None and not isinstance(self, Primitive):
            shown.append(f"table_values={self.table_values!r}")
        if self.tags:
            shown.append(f"tags={self.tags!r}")
        instructions = self.final_instructions().values()
        if instructions:  # whatever the order they were given in (X.697 9.8)
            shown.append(f"instructions={sorted(instructions, key=repr)!r}")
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


class Way:
    """A way along references, from each to what it names. It ends at a type, or comes back to where it has been, for
    definitions may lead in a circle: that is what is asked here, and never how many steps there were, for a module may have
    a chain of any length. One place is kept in mind, and after twice as many steps each time a later one (Brent)."""

    __slots__ = ("_mark", "_left", "_stretch")

    def __init__(self) -> None:
        self._mark, self._left, self._stretch = None, 0, 1

    def on(self, kind) -> bool:
        """Whether the way goes on at `kind`, which it has come to: not where it is back there."""
        if kind is self._mark:
            return False
        if self._left == 0:
            self._mark, self._left, self._stretch = kind, self._stretch, 2 * self._stretch
        self._left -= 1
        return True


class Reference(Asn1Type):
    """A reference to a type that is still being defined: a recursive definition (X.680 §17).

    The front end builds `Node ::= SEQUENCE { children SEQUENCE OF Node }` while `Node` is
    not yet a type, so the inner `Node` is this placeholder, resolved through `registry` once
    the module is complete. Every rail follows it the same way: `resolve` for what it names,
    and `through` for each pass through it, so a value is held to MAX_RECURSION levels
    whichever encoding rule carries it.

    `cycle` is the containment cycle the reference closes (`Node -> Node`, `A -> B -> A`),
    for the diagnostics of a rail that cannot carry recursion."""

    #: Whether what it names is `target_name` under a constraint that this one place puts on it, a type which
    #: no other place names and which only this reference tells of.
    narrowed = False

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

    def defined(self) -> Asn1Type:
        """What it names, or a type of the same tags and the same kind, where that is all there is of it yet."""
        return self.resolved()

    # The tag-first rails (BER/DER) go through these, so they take the same guard.
    def untagged_tag(self) -> Tag:
        """The tag that what it names begins with. An IMPLICIT one on the way there is constructed where what
        it is on is (X.690 8.14.4), so only a type or an EXPLICIT tag ends the way."""
        shown, kind, way = None, self, Way()
        while way.on(kind):
            kind = kind.defined()
            if not isinstance(kind, Reference) or any(explicit for *_, explicit in kind.tags):
                below = kind.base_tag()
                return below if shown is None else Tag(*shown, below.constructed)
            if kind.tags and shown is None:
                shown = kind.tags[0][:2]
        raise IncompleteReference(f"{self.name} is defined only as a reference to itself")

    def base_tag(self) -> Tag:
        return _own_tag(self, 0) if self.tags else _shown_by(self).base_tag()

    def alternative_tags(self) -> tuple[Tag, ...]:
        if self.tags:
            return (self.base_tag(),)
        target = _shown_by(self)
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


@contextlib.contextmanager
def anew():
    """While a front end reads a definition that a question about a type came to, its tags or what a value
    of it is encoded as: which types that has gone through, and how deep, is nothing to what is read, of
    which the same is asked from its beginning."""
    over, level = _TAGS_IN_PROGRESS.set(frozenset()), _RECURSION_LEVEL.set(0)
    try:
        yield
    finally:
        _RECURSION_LEVEL.reset(level)
        _TAGS_IN_PROGRESS.reset(over)


def derived(kind: Asn1Type, **put_on) -> Asn1Type:
    """The type that a tag or a constraint `put_on` makes of `kind`: one of its own, which tells what it is
    made of (`parent`), for it has the encoding instructions of that until it is given others (X.697 9.9,
    13.1.2). One type may be put under any number of tags and constraints, and none of them changes the lists
    that it is made of. So what was told of those is told of the new type, and the alternatives of a CHOICE,
    held to have distinct tags when it was made, are not held to it again."""
    if isinstance(kind, Choice):
        made = object.__new__(Choice)
        made.__dict__.update({each.name: getattr(kind, each.name) for each in fields(kind)})
        made.__dict__.update(put_on, tags_checked=kind.tags_checked)
    else:
        made = replace(kind, **put_on)
    made.__dict__["_told"] = kind._known()
    made.parent = kind
    return made


def subtype(kind: Asn1Type, constraint) -> Asn1Type:
    """`kind` under `constraint`, which no encoding rule sees: to those it is `kind` still, and what tells
    types apart by their identity, as the generated C's structs do, asks which (`unconstrained`)."""
    made = derived(kind, constraint=constraint)
    made.unconstrained = kind.unconstrained or kind
    return made


def instructed(kind: Asn1Type, instructions: dict) -> Asn1Type:
    """`kind` with the JER encoding `instructions` that its module gives it (`Asn1Type.instructions`), which no other
    encoding rule sees: to those it is `kind` still, as under a constraint of that kind (`subtype`)."""
    made = derived(kind)
    made.unconstrained = kind.unconstrained or kind
    made.instructions = instructions
    return made


def _shown_by(kind: Asn1Type) -> Asn1Type:
    """The type whose tag an encoding of `kind` begins with: `kind` itself, or what a reference
    without a tag of its own names."""
    first, way = kind, Way()
    while way.on(kind):
        if not isinstance(kind, Reference) or kind.tags:
            return kind
        kind = kind.defined()
    raise IncompleteReference(f"{first.name} is defined only as a reference to itself")


def resolve(kind: Asn1Type) -> Asn1Type:
    """The type `kind` names, through any chain of references (every rail's one predicate)."""
    if not isinstance(kind, Reference):
        return kind
    way = Way()
    while way.on(kind):
        kind = kind.resolved()
        if not isinstance(kind, Reference):
            return kind
    raise Asn1Error("a chain of type references never reaches a type -- a reference cycle")


@dataclass(repr=False)
class Primitive(Asn1Type):
    """A universal type named by the schema, encoded *tag-first*.

    The value mapping in `codec` is value-directed: a Python `int` becomes INTEGER, a
    `str` becomes UTF8String. A schema knows better — it may declare ENUMERATED or
    PrintableString for the same Python value — so the declared tag wins here and the
    mapping is only consulted for types where it is unambiguous.

    Two equivalences make this sound rather than a loose retag:
      * §8.4 — an enumeration's item is encoded as the integer that it stands for, so
        ENUMERATED and INTEGER share contents octets;
      * §8.23.3 — every restricted character string is encoded as an OCTET STRING under
        the implicit tag of its own type, so a `str` can be re-encoded into whichever
        string type the schema names, with that type's repertoire enforced by
        `encode_string`.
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
    #: The component relation constraint that `table_values` is of (X.682 10.7), if it is of one: which of
    #: those values may be here is what other components' values say.
    table_relation: Relation | None = _field(default=None, repr=False)
    #: The type reference that `contains` is written as, as a `SequenceOf` has that of its items: the name of
    #: the element in which XER has what the string contains (X.680 §22.11, §23.4).
    reference: str | None = _field(default=None, repr=False)
    #: And how it is written, as in `Component.notation`.
    notation: tuple | None = _field(default=None, repr=False, compare=False)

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

    @property
    def _made_of(self) -> tuple:
        return self.enumeration, self.enum_extension, self.numbers

    def named(self) -> dict[str, int]:
        """The number that each identifier of the type stands for in value notation: its items', and those
        that `numbers` holds."""
        return self.told("named", lambda: dict(self.enum_items() + self.numbers))

    def enum_indices(self) -> dict[int, int]:
        """X.691 §14.1: enumeration value -> enumeration index, root sorted ascending."""
        if not self.enumeration:
            raise Asn1Error(
                f"{self.name}: ENUMERATED has no enumeration; PER encodes the enumeration "
                f"index (X.691 §14.1), which cannot be derived from the value alone"
            )

        def indices() -> dict[int, int]:
            ordered = sorted({number for _name, number in self.enumeration})
            return {number: index for index, number in enumerate(ordered)}

        return self.told("indices", indices)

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

        # The schema-free value mapping sends a `str` to UTF8String, so only the schema can say that one is a time.
        if self.universal in TIME_TYPES:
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
        if isinstance(value, Contained):
            value = string_octets(self, value, DER)
        if self.named_bits and isinstance(value, BitString) and not padding_set(value):
            value = trimmed_bits(value)  # X.690 11.2.2
        if isinstance(value, Later) and self.universal == Universal.ENUMERATED:
            hold_later(self, value, "DER")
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
    if value in kind.told("root numbers", lambda: frozenset(n for _name, n in kind.enumeration)):
        return None
    return f"{kind.name}: {value_shown(value)} names none of its enumerators (X.680 20)"


def settled_bits(kind: "Primitive", value):
    """The value that stands for every one a BIT STRING with a NamedBitList has that differs from
    it in trailing 0 bits alone: the shortest its SIZE allows. PER writes that one (X.691 16.2,
    16.3), and a DER decoder, which reads none of those bits, hands it back (X.690 11.2.2 NOTE 1);
    every rail reads it, so one value is one value whichever rule carried it. (What PER carried from
    another version of the type keeps that one's bits: `per._decode_bits`.) A value of any other
    type is returned as it is, and so is one with a padding bit set, for its encoder to refuse."""
    if not (kind.named_bits and isinstance(value, BitString)) or padding_set(value):
        return value
    from .constraints import size_carrying, size_ranges

    # X.691 16.3: a size of the extension root, then one of an addition.
    short = trimmed_bits(value)
    return widened_bits(short, size_carrying(size_ranges(kind.constraint), short.bit_length))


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


class Told(NamedTuple):
    """A type that something says an open type's value is of, the type reference that it is there, its tags aside: "" for
    a type that is written in any other way, None where no notation says (`Row.names`, X.681 14.12), and how it is
    written there, as `Component.notation` has it: of that ECN makes its class (X.692 11.3)."""

    type: "Asn1Type"
    reference: str | None = None
    notation: tuple | None = None


class Row(dict):
    """A row of an `ObjectSetTable`, by the names of its columns. `names` has, for a type among the cells, the
    type reference that it is in its object, its tags aside, "" for one that is written in any other way: it is
    the name of the element in which XER has a value of that type (X.681 §14.12). `notations` has how the object
    writes it, as in `Component.notation`: of that ECN makes its class (X.692 11.3)."""

    __slots__ = ("names", "notations")

    def __init__(self, cells=(), names: dict[str, str] | None = None, notations=None):
        super().__init__(cells)
        self.names = {} if names is None else names
        self.notations = {} if notations is None else notations


@dataclass(frozen=True)
class ObjectSetTable:
    """The ASSOCIATED TABLE of an information object set — X.681 §13.

    Columns are the class's fields, rows are the set's objects (§13.1). A cell holds a VALUE for a value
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
    #: The columns of the class's identifier fields (X.681 9.9). No object of an extensible set, not
    #: one that this version does not know either, has the value there that a row has (X.681 12.9).
    identifiers: tuple[str, ...] = _field(default=(), repr=False)

    def column(self, field: str) -> tuple:
        """Every non-empty cell of one column, in row order (§13.2 a))."""
        return tuple(row[field] for row in self.rows if field in row)

    def select(self, criteria) -> tuple[dict, ...]:
        """§10.19: the rows whose referenced columns all equal the given values, or hold them where
        the column is a value set field's. `criteria` maps a column to its value, or lists each
        column, two referenced components can be of one, with what `governed` gives for it."""
        listed = criteria.items() if isinstance(criteria, dict) else criteria
        wanted = [(column, cell_test(*given)) for column, *given in listed]
        return tuple(
            row
            for row in self.rows
            if all(column in row and is_in(row[column]) for column, is_in in wanted)
        )

    def types(self, rows, column: str) -> tuple[Told, ...]:
        """The types that `rows` have in `column`, in their order: of those that are one type the first."""
        kept = self.__dict__.setdefault("_types", {}) if rows is self.rows else {}
        if column not in kept:
            types: list[Told] = []
            for way in self._ways(rows, column):
                if not any(self.is_one(way.type, one.type) for one in types):
                    types.append(way)
            kept[column] = tuple(types)
        return kept[column]

    def one_type(self, rows, column: str) -> tuple[Told, ...]:
        """How the selected `rows` have the one type that is in `column`, or () where none is or several are. There is
        one row where a referenced component is an identifier field (X.682 10.21); several leave no doubt where they
        agree."""
        ways = self._ways(rows, column)
        return ways if all(self.is_one(way.type, ways[0].type) for way in ways) else ()

    @staticmethod
    def _ways(rows, column: str) -> tuple[Told, ...]:
        """Each type in `column` of `rows` with what it is there, once and in their order."""
        ways: dict[tuple, Told] = {}
        for row in rows:
            if column in row:
                said = (getattr(row, each, {}).get(column) for each in ("names", "notations"))
                way = Told(row[column], *said)
                ways.setdefault((id(way.type), *way[1:]), way)
        return tuple(ways.values())

    def is_one(self, one: Asn1Type, other: Asn1Type) -> bool:
        """`one_type`, asked once of each two types of the table."""
        return one is other or asked_once(self.__dict__.setdefault("_one", {}), one, other)

    def complete(self, columns) -> bool:
        """Whether the rows that values of `columns` select are all the objects that have those: the set
        has no others, or one of them is an identifier field's (X.682 10.21)."""
        return not self.extensible or any(column in self.identifiers for column in columns)


@dataclass(frozen=True)
class Relation:
    """A component relation constraint (X.682 10.7) on a type that the schema fixes, a value or a value set
    field's: a value of it is in the column `field` of the rows of `table` that the referenced components'
    values select. Those are given as an `OpenType` has them. No encoding is another for it (X.691 10.3.5)."""

    table: ObjectSetTable
    field: str
    governing: tuple[tuple[str, ...], ...] = ()
    governing_fields: tuple[str, ...] = ()
    governing_levels: tuple[int, ...] = ()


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
    #: The referenced components of X.682 10.7's at-notations: the names that lead to each from the
    #: innermost SEQUENCE or SET with it and this type in it. `("desk",)` for `@desk`.
    #: Empty for a SimpleTableConstraint, which selects no rows and so cannot resolve to a single type.
    governing: tuple[tuple[str, ...], ...] = ()
    #: The class fields the governing paths correspond to, positionally -- §10.15 requires
    #: the referenced components to be ObjectClassFieldTypes of the same class, so each
    #: governing path has a column that its value must match.
    governing_fields: tuple[str, ...] = ()
    #: How many SEQUENCE and SET types up from the innermost one around this type each path begins,
    #: positionally; empty where all begin in that one, which is most of them.
    governing_levels: tuple[int, ...] = _field(default=(), repr=False)
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: For a variable-type value or value set field (X.681 9.8, 9.10, 14.4), its own column: `field` is
    #: then that of the type field its values are of, and the value one that this column has.
    value_field: str | None = _field(default=None, repr=False)
    #: As in a `Sequence`: the types it is restricted to values of (X.680 §51.6).
    constraint: object | None = _field(default=None, repr=False)

    def resolve(self, context: dict):
        """The contained type, per §10.19/§10.20, or None when it cannot be determined.

        `context` maps a governing path to the value of the component it leads to, whatever level
        it begins at; every encoding rule asks `governed`, which finds the values itself.
        """
        if (
            self.table is None
            or not self.governing
            or any(p not in context for p in self.governing)
        ):
            return None  # §10.18: a referenced component is absent
        pairs = [(column, context[p]) for p, column in zip(self.governing, self.governing_fields)]
        ways = self.table.one_type(self.table.select(pairs), self.field)
        return ways[0].type if ways else None

    def untagged_tag(self) -> Tag:
        raise Asn1Error(
            f"{self.name}: an open type has no tag of its own (X.681 14); it shows the "
            f"tag of whatever value it contains"
        )

    def base_tag(self) -> Tag:
        return _own_tag(self, 0) if self.tags else self.untagged_tag()

    def encode(self, value) -> Tlv:
        given = value.given if isinstance(value, Placed) else value
        if isinstance(given, Contained) or (isinstance(value, Placed) and not value.rule.tlv):
            known = typed_value(self, value)
            if known is None:
                raise Asn1Error(
                    f"{self.name}: the octets are {value.rule.name}'s, and no table says of which type"
                )
            tlv = known[0].encode(known[1])
            return _with_own_tags(self, tlv) if self.tags else tlv
        # DER out is DER inside an open type too: octets a sender chose -- `01 01 01` for TRUE,
        # an indefinite length, a constructed string -- were written as given (lengths respelled
        # by encode_tlv, nothing else), a second spelling of the contained value. Refused by the
        # walk's rules a schema-free reader can see (`schema=True`: a universal SET may close a
        # SET or a SET OF); a contained value given as `Contained` is written as DER already.
        what = f"{self.name}: an open type's octets are the contained value"
        tlv = _der_tlv(what, _as_octets(self, given))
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
    #: that type is, its tags aside (§26.10): "" for one that is written in any other way, and None where
    #: no notation says how.
    identifier: str | None = _field(default=None, repr=False)
    reference: str | None = _field(default=None, repr=False)
    #: And how the element's type is written, as in `Component.notation`.
    notation: tuple | None = _field(default=None, repr=False, compare=False)
    #: As in a `Primitive`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)
    table_relation: Relation | None = _field(default=None, repr=False)

    def untagged_tag(self) -> Tag:
        return Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        return Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True)

    def encode(self, value) -> Tlv:
        items = require_items(self, value)
        tlv = Tlv(self.untagged_tag(), b"", [self.element.encode(v) for v in items])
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
    #: As in a `Primitive`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)
    table_relation: Relation | None = _field(default=None, repr=False)
    #: What a subtype constraint says of its values (X.680 §51), which no encoding rule sees: a
    #: checker of values does (`admit`).
    constraint: object | None = _field(default=None, repr=False)

    @property
    def _made_of(self) -> tuple:
        return (self.components,)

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
        unknown = unknown_components(components, require_components(self, value))
        if unknown:
            raise Asn1Error(f"{self.name}: unknown component(s) {value_shown(unknown)}")
        value, left_out = placed(self, value, DER), set()
        violation = additions_violation(self, value, left_out=left_out)
        violation = violation or _external_violation(self, value)
        if violation:
            raise Asn1Error(violation)
        children: list[Tlv] = []
        for comp in components:
            if comp.name not in value:
                if comp.optional or comp.has_default:
                    continue
                raise Asn1Error(f"{self.name}: component {comp.name!r} is mandatory")
            if comp.name in left_out:
                continue
            child = _component_der(comp, value[comp.name])
            if child is None:
                continue
            hold_place(self, comp, value[comp.name], child.tag)
            children.append(child)
        tlv = Tlv(self.untagged_tag(), b"", children)
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> dict:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        self.require_tag(tlv)
        if not tlv.constructed:
            raise Asn1Error(f"{self.name} must be constructed (X.690 8.9.1)", tlv.offset)
        out: dict[str, object] = {}
        there: dict[str, bytes] = {}
        children = list(tlv.children)
        index = known = 0
        flat = flat_components(self.components)
        later = insertion_point(self) if self.extensible else -1
        for at, comp in enumerate(flat):
            if at == later:
                known = index
                index = _after_additions(self, children, index, flat, at, strictness)
                known = index - known
            if index < len(children) and _is_in_place(self, comp, children[index].tag):
                out[comp.name] = _decode_component(comp, children[index], strictness, there)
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
        violation = violation or _external_violation(self, out)
        if violation:
            raise Asn1Error(violation, tlv.offset)
        return _hold_der_defaults(self, out, there, strictness, tlv.offset)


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
    #: that type is, its tags aside (§26.10).
    identifier: str | None = _field(default=None, repr=False)
    reference: str | None = _field(default=None, repr=False)
    #: And how the element's type is written, as in `Component.notation`.
    notation: tuple | None = _field(default=None, repr=False, compare=False)
    #: As in a `Primitive`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)
    table_relation: Relation | None = _field(default=None, repr=False)

    def untagged_tag(self) -> Tag:
        return Tag(TagClass.UNIVERSAL, Universal.SET, True)

    def base_tag(self) -> Tag:
        if self.tags:
            return _own_tag(self, 0)
        return Tag(TagClass.UNIVERSAL, Universal.SET, True)

    def encode(self, value) -> Tlv:
        children = [self.element.encode(v) for v in require_items(self, value)]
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
    #: As in a `Primitive`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)
    table_relation: Relation | None = _field(default=None, repr=False)
    #: What a subtype constraint says of its values (X.680 §51), which no encoding rule sees: a
    #: checker of values does (`admit`).
    constraint: object | None = _field(default=None, repr=False)

    @property
    def _made_of(self) -> tuple:
        return (self.components,)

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
        unknown = unknown_components(components, require_components(self, value))
        if unknown:
            raise Asn1Error(f"{self.name}: unknown component(s) {value_shown(unknown)}")
        value, left_out = placed(self, value, DER), set()
        violation = additions_violation(self, value, left_out=left_out)
        if violation:
            raise Asn1Error(violation)
        children: list[Tlv] = []
        for comp in components:
            if comp.name not in value:
                if comp.optional or comp.has_default:
                    continue
                raise Asn1Error(f"{self.name}: component {comp.name!r} is mandatory")
            if comp.name in left_out:
                continue
            child = _component_der(comp, value[comp.name])
            if child is None:
                continue
            hold_place(self, comp, value[comp.name], child.tag)
            children.append(child)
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
        there: dict[str, bytes] = {}
        flat = flat_components(self.components)
        for comp in flat:
            for position, child in enumerate(remaining):
                if _is_in_place(self, comp, child.tag):
                    out[comp.name] = _decode_component(comp, child, strictness, there)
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
        return _hold_der_defaults(self, out, there, strictness, tlv.offset)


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
    whenever two alternatives accept the same Python type. Of an alternative that a later
    version added the pair is of what tells it and its octets (`Later`).
    """

    alternatives: tuple[Component, ...]
    name: str = "CHOICE"
    #: True when the alternative list carried a `...` extension marker (X.680 §25.1).
    extensible: bool = False
    #: The type's own tags (`Asn1Type.tags`), shown in the repr only when present.
    tags: tuple = _field(default=(), repr=False)
    #: As in a `Primitive`.
    table_values: tuple | None = _field(default=None, repr=False)
    table_extensible: bool = _field(default=False, repr=False)
    table_relation: Relation | None = _field(default=None, repr=False)
    #: What a subtype constraint says of its values (X.680 §51), which no encoding rule sees: a
    #: checker of values does (`admit`).
    constraint: object | None = _field(default=None, repr=False)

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

    @property
    def _made_of(self) -> tuple:
        return (self.alternatives,)

    def named(self) -> dict[str, Component]:
        """The alternatives by their identifiers."""
        return self.told("named", lambda: {alt.name: alt for alt in self.alternatives})

    def encode(self, value) -> Tlv:
        chosen, payload = choice_parts(self, value)
        if isinstance(chosen, Later):
            hold_later(self, chosen, "DER", Tag, tags_named(self))
            what = f"{self.name}: {chosen}: the octets are the alternative"
            tlv = _der_tlv(what, later_octets(self, payload))
            if Tag(tlv.tag.cls, tlv.tag.number) != chosen.key:
                raise Asn1Error(f"{self.name}: {chosen}: its octets begin with {tlv.tag}")
        else:
            alt = self.named().get(chosen) if isinstance(chosen, str) else None
            if alt is None:
                raise Asn1Error(f"{self.name}: {value_shown(chosen)} is not an alternative")
            tlv = _apply_tag(alt, alt.type.encode(payload))
            hold_place(self, alt, payload, tlv.tag)
        return _with_own_tags(self, tlv) if self.tags else tlv

    def decode(self, tlv: Tlv, *, strictness: Strictness) -> tuple:
        if self.tags:
            tlv = _without_own_tags(self, tlv)
        for alt in self.alternatives:
            if _matches_any(tlv, alt):
                return (alt.name, alt.type.decode(_strip_tag(alt, tlv), strictness=strictness))
        if self.extensible:
            _hold_later(tlv, strictness)
            return Later(strictness.name, tlv.tag), encode_tlv(tlv)
        alt = later_in(self)
        if alt is None:
            raise Asn1Error(
                f"{self.name}: {tlv.tag} matches no alternative (X.680 29.1)", tlv.offset
            )
        return alt.name, alt.type.decode(tlv, strictness=strictness)


@dataclass(frozen=True)
class Contained:
    """What an open type's value is, or what a string with a contents constraint has in it, as the
    ABSTRACT value and not as octets, for every encoding rule to write with its own rules: the
    contained value's DER inside DER, its PER inside a PER open type (X.691 11.2), its OER inside an
    OER one (X.696 30), its JER and XER in theirs; and a string's by the rule after ENCODED BY where
    there is one (X.682 11.4, 11.6). An open type given as bytes is carried as the octets it is, the
    contained value's encoding under the rule writing it, which is the one representation left when
    no table names the type; given as `Contained`, its type is what its table selects for the
    components it is related to (`told_type`), and a value no row selects is refused by name rather
    than written in some rule's octets. A decoder hands the octets back with `<name>.resolved` beside
    them (`opened`), which a transcoder wraps here (`as_contained`); one of a text rule, whose octets there
    are DER's, hands back a value itself in which a later version added something (`_made`)."""

    value: object


class Carrier(NamedTuple):
    """How an encoding rule has one value inside another's encoding, which is as octets: an open
    type's (X.681 14) and what a string contains (X.682 11.4)."""

    name: str
    #: A value's complete encoding, and the value of one: each takes the type first.
    encode: Callable[["Asn1Type", object], bytes]
    decode: Callable[["Asn1Type", bytes], object]
    #: Whether the octets are BER's, as they are in a value of DER, BER and the text rules.
    tlv: bool = False
    #: The rule of a string's contents, where it is not this one.
    contents: "Carrier | None" = None
    #: Whether the rule writes what a string contains itself, in the place of its octets.
    text: bool = False
    #: Whether it writes a component that is absent as one at its DEFAULT (X.693 9.5).
    defaults: bool = False
    #: Of a canonical rule whose decoder compares octets: that it leaves out a component at its DEFAULT.
    omits: str = ""
    #: Of a rule of text, whose values have BER's octets in them, where its text is itself the octets of a
    #: string (X.682 11.6): the text of a value; and what its decoder has of one, for `read_contents`: the
    #: value, with what the components around the string are to tell `Unread`, and what refuses the text,
    #: once that is read, where it is not the one the rule writes for that value.
    written: "Callable[[Asn1Type, object], bytes] | None" = None
    read: "Callable[[Asn1Type, bytes], tuple[object, Callable[[object], None]]] | None" = None
    #: Of a rule whose text has the name of its type (X.693 8.3.1): the rule for a type that is written as this
    #: type reference (`Primitive.reference`).
    called: "Callable[[str], Carrier] | None" = None
    #: Of a rule whose encoding is no whole number of octets where a BIT STRING contains it (X.691 11.1.3.2):
    #: the bits of a value there, and the value of such bits.
    encode_bits: "Callable[[Asn1Type, object], BitString] | None" = None
    decode_bits: "Callable[[Asn1Type, BitString], object] | None" = None


def _der_of(kind, value) -> bytes:
    return encode_tlv(kind.encode(value))


def _of_der_contents(kind, octets: bytes):
    """X.682 11.4: what a string in DER contains is DER too, which the walk of the encoding around
    it cannot tell."""
    from .der import require_der

    tlv = decode_one(octets)
    require_der(tlv, schema=True)
    return kind.decode(tlv, strictness=Strictness.DER)


DER = Carrier(
    "DER",
    _der_of,
    lambda kind, octets: kind.decode(decode_one(octets), strictness=Strictness.DER),
    tlv=True,
    contents=Carrier("DER", _der_of, _of_der_contents, tlv=True),
    omits="DER shall not encode it (X.690 11.5)",
)
#: DER out and BER in: also what a text rule's open types have in a value.
BER = Carrier(
    "BER",
    _der_of,
    lambda kind, octets: kind.decode(decode_one(octets), strictness=Strictness.BER),
    tlv=True,
)
#: As `BER`, of a rule that writes what a string contains itself (X.697 24, 25; X.693 9).
TEXT = BER._replace(text=True)


def _as_the_schema(rule: Carrier) -> bool:
    """Whether an open type has in a message of `rule` the octets that it has in the schema, in a DEFAULT:
    in DER, and in BER, which has those too. Other rules have octets of their own there, or the value."""
    return rule.tlv and not rule.text


class Placed(NamedTuple):
    """An open type's value as an encoder has it: what was `given`, the octets of `rule` or a
    `Contained`, and the type that it is told in this place, None where it is told none."""

    given: object
    told: "Asn1Type | None"
    rule: Carrier
    #: Each of the ways in which it is told that type (`_told`).
    ways: tuple[Told, ...] = ()


class Unread(NamedTuple):
    """An open type's value, or what a string contains, that a decoder has found and can read only
    once its type is told: `read` gives the abstract value for a type and the ways in which it is told
    (`Placed.ways`), and `untold` what is left where none is, or where that failed with the
    error it is given: the octets, or a refusal. Of a DEFAULT, which the schema has in DER, `octets` gives
    those of the rule first, that the value is read from."""

    read: Callable[["Asn1Type", tuple], object]
    untold: Callable[["Asn1Error | None"], object]
    octets: Callable[["Asn1Type"], bytes] | None = None


class Enclosing(NamedTuple):
    """A SEQUENCE or SET value around a place, and the one around that: where the components that an
    at-notation names are (X.682 10.10). `rule` is the one whose octets are in the value, None for DER."""

    kind: "Sequence | Set"
    values: dict
    outer: "Enclosing | None" = None
    rule: Carrier | None = None


def governed(relation, around: Enclosing | None) -> list[tuple] | None:
    """The field of each component that an open type, or a `Relation`, is related to (X.682 10.10), with what
    `cell_test` is given: its value, its type, or None where that says nothing of it, and the rule whose
    octets it has. None for them all where one is absent (10.18)."""
    levels = relation.governing_levels or (0,) * len(relation.governing)
    pairs = []
    for path, column, level in zip(relation.governing, relation.governing_fields, levels):
        place = around
        while level and place is not None:
            place, level = place.outer, level - 1
        found = None if place is None else _referenced(place.kind, place.values, path)
        if found is None:
            return None
        pairs.append((column, *found, place.rule))
    return pairs


def cell_test(
    value, kind: Asn1Type | None = None, rule: Carrier | None = None
) -> Callable[[object], bool]:
    """A test of whether a cell of an associated table is `value`, of the type `kind` where that is told and with
    the octets of `rule` in it, or is the value set that has it (X.682 10.19).

    One value may have several forms: a time its texts, a SET OF any order, a SEQUENCE a component at its
    DEFAULT or none. It is then in the cells in which the checker finds it, in any form (`admit`), so that a
    table selects by what a value is, and not by how a sender or a module wrote it. An extensible value
    set may have any (`Extensible.permits`)."""
    from .constraints import Extensible, cell_admits

    kind = None if kind is None else resolve(kind)
    if kind is None or not _has_forms(kind):
        return lambda cell: cell_admits(cell, value)
    from .admit import found_in

    is_in = found_in(kind, value, rule or DER)
    return lambda cell: isinstance(cell, Extensible) or is_in(cell)


def _has_forms(kind: Asn1Type) -> bool:
    """Whether one value of `kind` may have several forms."""
    if not isinstance(kind, Primitive):
        return True
    return kind.contains is not None or kind.named_bits or kind.universal in TIME_TYPES


_ABSENT = object()


def _referenced(kind, value, path: tuple[str, ...]) -> "tuple[object, Asn1Type | None] | None":
    """The value of the component that `path` leads to from a SEQUENCE or SET `value`, by way of
    SEQUENCE, SET and CHOICE values (X.682 10.8), and its type, None for that where the value is an integer or
    no type is given; None where it is absent. One left out at its DEFAULT has that value."""
    for at, name in enumerate(path):
        if at == len(path) - 1 and isinstance(value, dict) and name in value:
            if kind is None or isinstance(value[name], int):
                return value[name], None
        kind = resolve(kind)
        if isinstance(kind, Choice):
            chosen = _parts(value)
            if chosen is None or chosen[0] != name:
                return None
            comp, value = _named(kind.alternatives, name), chosen[1]
        elif isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
            comp = _named(kind.components, name)
            if name in value:
                value = value[name]
            elif comp is not None and comp.has_default:
                value = comp.default
            else:
                return None
        else:
            return None
        if comp is None:
            return None
        kind = comp.type
    return value, kind


def _named(components, name: str) -> Component | None:
    return next((c for c in flat_components(components) if c.name == name), None)


def _parts(value) -> tuple[str, object] | None:
    """`choice_parts`, or None where `value` is no CHOICE value."""
    if isinstance(value, tuple) and len(value) == 2:
        return value
    if isinstance(value, dict) and len(value) == 1:
        return next(iter(value.items()))
    return None


def told_type(kind: OpenType, around: Enclosing | None) -> Asn1Type | None:
    """The type that `kind`'s table selects in this place (X.682 10.19, 10.20), or else the one that its constraint
    names (X.680 51.6), or None: no table, a referenced component that is absent (10.18), a value in no row (X.681
    12.9 lets a peer use an object outside of an extensible set), or rows that do not agree."""
    ways = _told(kind, around)
    return ways[0].type if ways else None


def _told(kind: OpenType, around: Enclosing | None) -> tuple[Told, ...]:
    """How an open type's value is told the type that `told_type` gives: that as each of the selected objects has it, or
    as its constraint names it, each once and in their order. They are one type, but may have different names, and
    different encoding instructions."""
    if kind.table is not None and kind.governing:
        pairs = governed(kind, around)
        rows = () if pairs is None else kind.table.select(pairs)
        ways = kind.table.one_type(rows, kind.field)
        if ways:
            return ways
    return _said(kind)


def _said(kind: OpenType, unready: list | None = None) -> tuple[Told, ...]:
    """The type that the constraint on an open type says every value of it is of (X.680 51.6), whatever is around it, as
    `_told` gives it. Of several types that it names one may still be defined, while the front end has the DER of a
    DEFAULT made. That says nothing yet, which is added to `unready`: the value has the octets of its own type there."""
    known = kind.__dict__.get("_said")
    if known is None or known[0] is not kind.constraint:
        from .constraints import type_of_all

        try:
            ways = type_of_all(kind.constraint, one_type)
        except IncompleteReference:
            if unready is not None:
                unready.append(kind)
            return ()
        known = kind._said = kind.constraint, tuple(Told(*way) for way in ways)
    return known[1]


def one_type(
    one: Asn1Type, other: Asn1Type, also: Callable[[object, object], bool] | None = None
) -> bool:
    """Whether two types are one: they are made of the same (`made_of`), under the same tags and constraints, and what
    leads back to the one leads back to the other in the same place. `also` is asked of each two types and components in
    one place, whether they are one in what this does not compare."""
    seen: set[tuple[int, int]] = set()
    todo: list[tuple] = [(one, other)]
    while todo:
        mine, theirs = todo.pop()
        over = their_over = ()
        if isinstance(mine, Component) and isinstance(theirs, Component):
            if also is not None and not also(mine, theirs):
                return False
            todo += zip(made_of(mine)[1], made_of(theirs)[1])
            over, their_over = tag_over(mine), tag_over(theirs)
            mine, theirs = mine.type, theirs.type
        if isinstance(mine, Asn1Type) and isinstance(theirs, Asn1Type):
            tags, mine = under_tags(mine, over)
            their_tags, theirs = under_tags(theirs, their_over)
            if tags != their_tags:
                return False
        if mine is theirs or (id(mine), id(theirs)) in seen:
            continue
        (what, parts), (their_what, their_parts) = made_of(mine), made_of(theirs)
        if what != their_what:
            return False
        if also is not None and isinstance(mine, Asn1Type) and not also(mine, theirs):
            return False
        if parts:
            seen.add((id(mine), id(theirs)))  # which the two types keep
            todo += zip(parts, their_parts)
    return True


def made_of(one) -> tuple[object, tuple]:
    """What `one`, a type or a part of one, is told from others by: what it is itself, and the parts that it is made of,
    in their order. What a type is called says nothing, but the name that XER has for the items of a list does; nor does
    how a constraint is written. The tags of a type are those of the place where it is (`under_tags`)."""
    if isinstance(one, (float, Decimal)):
        return real_key(one), ()
    if isinstance(one, (tuple, list)):
        return (type(one), len(one)), tuple(one)
    if isinstance(one, dict):
        names = tuple(sorted(one))
        return (type(one), names), (*(one[name] for name in names), getattr(one, "names", None))
    if is_dataclass(one):
        of = _compared(type(one))
        if isinstance(one, (SequenceOf, SetOf)) and item_identifier(one):
            of = tuple(name for name in of if name != "reference")
        return type(one), tuple(getattr(one, name) for name in of)
    return (type(one), one), ()


@functools.cache
def _compared(of: type) -> tuple[str, ...]:
    from .constraints import FromObjects, OfType

    if of is OfType:
        return "type", "reference"
    written = {Component: ("type", "tag", "tag_class", "explicit"), FromObjects: ("text",)}
    skip = written.get(of, ("name", "tags") if issubclass(of, Asn1Type) else ())
    return tuple(f.name for f in fields(of) if f.compare and f.name not in skip)


def item_identifier(kind) -> str | None:
    """The identifier written before the type of a list's items where it is the name of an item in XER (X.680 26.9), or
    None where that of the type is (26.10): a NULL has no delimited item, only `<NonParameterizedTypeName/>`, so an
    identifier never names it."""
    if not kind.identifier or getattr(resolve(kind.element), "universal", None) == Universal.NULL:
        return None
    return kind.identifier


def asked_once(known: dict, one: Asn1Type, other: Asn1Type, also=None) -> bool:
    """`one_type`, which `known` has of two types that it was asked of before. It has the types too: a copy of what it is
    kept on has others, and none of theirs may have the identity of another one."""
    pair = id(one), id(other)
    kept = known.get(pair)
    if kept is None or kept[0] is not one or kept[1] is not other:
        kept = known[pair] = one, other, one_type(one, other, also)
    return kept[2]


def tag_over(comp: Component) -> tuple:
    """The tag that a component has over those of its type, as `under_tags` takes it."""
    return () if comp.tag is None else ((comp.tag_class, comp.tag, comp.explicit),)


def under_tags(kind: Asn1Type, over: tuple = ()) -> tuple[tuple, Asn1Type]:
    """The type that `kind` leads to, and the tags that it has here, those of `over` among them: those of a reference
    are over those of what it names, an IMPLICIT one in the place of the outermost of them, in its form (X.690
    8.14.4)."""
    over, way = list(over), Way()
    while isinstance(kind, Reference) and way.on(kind):
        over += kind.tags
        kind = kind.resolved()
    tags = tuple(kind.tags)
    for cls, number, explicit in reversed(over):
        if explicit or not tags:
            tags = ((cls, number, explicit), *tags)
        else:
            tags = ((cls, number, tags[0][2]), *tags[1:])
    return tags, kind


def selected_type(comp: Component, siblings: dict) -> Asn1Type | None:
    """The type that the table of `comp`, an open type, selects among the components `siblings`."""
    kind = comp.type
    return told_type(kind, Enclosing(None, siblings)) if isinstance(kind, OpenType) else None


# --- where an open type's value and a string's contents are complete ---------------------------------
#
# A component relation reaches as far out as its at-notation says (X.682 10.10), so a decoder can read
# an open type's value only when the SEQUENCE or SET with the last of the referenced components is
# there, and an encoder has to tell its type from there on the way in. Both ask `_plan`, which is worked
# out once for each type: every open type and every string with contents is dealt with once, by the one
# SEQUENCE or SET that makes it complete. Twice would be 2^n times for n of them, one in another.


class _Held(NamedTuple):
    """A component that is an open type or a string with contents, or a list or CHOICE of them, and
    that is complete `level` SEQUENCE and SET types up from its own; or that has a SEQUENCE or SET in it
    with such components, each complete at one of the levels `deeper`, counted from here too."""

    component: Component
    level: int | None
    deeper: frozenset


class _Levels(NamedTuple):
    """`_Held.level` and `_Held.deeper` of a type, whether any of it waits for a component around the
    type, which a string's contents alone do not, and whether a component relation constrains any of
    it, an open type or a value."""

    level: int | None = None
    deeper: frozenset = frozenset()
    waits: bool = False
    relates: bool = False


class _Plan(NamedTuple):
    components: tuple
    held: tuple[_Held, ...]
    #: The components whose DEFAULT has an open type's octets in it, which are DER.
    defaults: tuple[Component, ...]
    #: Those with a DEFAULT and a component relation in their type, and whether any has the latter.
    related: tuple[Component, ...]
    relates: bool


_NOTHING = _Levels()
_AT_ONCE = _Levels(0)
_RELATED = _Levels(relates=True)


def _levels(kind, unready: list | None = None) -> _Levels:
    """Where what a component of type `kind` holds is complete. A type of its own name is a scope of its
    own, out of which nothing reaches; one still being defined is added to `unready`."""
    unready = [] if unready is None else unready
    if isinstance(kind, OpenType):
        if kind.table is None or kind.field is None or not kind.governing:
            return _AT_ONCE if _said(kind, unready) else _NOTHING
        return _Levels(max(kind.governing_levels, default=0), waits=True, relates=True)
    related = getattr(kind, "table_relation", None) is not None
    if isinstance(kind, Primitive):
        if kind.contains is None:
            return _RELATED if related else _NOTHING
        inside = _levels(kind.contains, unready)  # read at once, with all that is in it
        level = max((0, inside.level or 0, *inside.deeper))
        return _Levels(level, waits=inside.waits, relates=related or inside.relates)
    if isinstance(kind, (SequenceOf, SetOf)):
        inside = _levels(kind.element, unready)
        return inside._replace(relates=True) if related else inside
    if isinstance(kind, Choice):
        known = kind.__dict__.get("_levels")
        if known is not None and known[0] is kind.alternatives:
            return known[1]
        before = len(unready)
        each = [_levels(alt.type, unready) for alt in flat_components(kind.alternatives)]
        found = _Levels(
            max((one.level for one in each if one.level is not None), default=None),
            frozenset().union(*(one.deeper for one in each)),
            any(one.waits for one in each),
            related or any(one.relates for one in each),
        )
        if len(unready) == before:
            kind._levels = (kind.alternatives, found)
        return found
    if isinstance(kind, (Sequence, Set)):
        plan = _plan(kind, unready)
        up = (u for held in plan.held for u in (held.level, *held.deeper))
        outside = frozenset(u - 1 for u in up if u)
        return _Levels(None, outside, bool(outside), related or plan.relates)
    if isinstance(kind, Reference):
        return _Levels(0) if _has_contents(kind, unready) else _NOTHING
    return _NOTHING


def waits(kind) -> bool:
    """Whether a value of `kind` can be read only together with components around it: what a decoder
    that reads the values itself leaves `Unread`."""
    return _levels(kind).waits


def _has_contents(kind, unready: list) -> bool:
    """Whether a type of its own name is a string with contents, or a list or CHOICE of them."""
    pending, seen = [kind], set()
    while pending:
        kind = pending.pop()
        if id(kind) in seen:
            continue
        seen.add(id(kind))
        if isinstance(kind, Reference):
            if kind.ready():
                pending.append(kind.resolved())
            else:
                unready.append(kind)
        elif isinstance(kind, (SequenceOf, SetOf)):
            pending.append(kind.element)
        elif isinstance(kind, Choice):
            pending += [alt.type for alt in flat_components(kind.alternatives)]
        elif isinstance(kind, Primitive) and kind.contains is not None:
            return True
    return False


def _plan(kind, unready: list | None = None) -> _Plan:
    """What a SEQUENCE or SET holds that `opened` and `placed` deal with, worked out once."""
    known = kind.__dict__.get("_plan")
    if known is not None and known.components is kind.components:
        return known
    unready = [] if unready is None else unready
    before = len(unready)
    held, defaults, related, relates = [], [], [], False
    for comp in flat_components(kind.components):
        found = _levels(comp.type, unready)
        if found.level is not None or found.deeper:
            held.append(_Held(comp, found.level, found.deeper))
        if isinstance(comp.default, DefaultToRead):
            unready.append(comp)
        elif comp.has_default and _has_open_type(comp.type, comp.default):
            defaults.append(comp)
        if comp.has_default and found.relates:
            related.append(comp)
        relates = relates or found.relates
    plan = _Plan(kind.components, tuple(held), tuple(defaults), tuple(related), relates)
    if len(unready) == before:
        kind._plan = plan
    return plan


def _endless(kind) -> tuple[Component, ...]:
    """The components of the SEQUENCE or SET `kind` whose DEFAULT can hold `kind` again, in the octets of an open
    type or of a string with contents. What a decoder would read of one can have the same one left out, and would
    have no end. Asked for by decoders alone, which the front end calls on no type: its tables are full by then."""
    known = kind.__dict__.get("_endless")
    if known is None or known[0] is not kind.components:
        held = (held.component for held in _plan(kind).held)
        found = tuple(comp for comp in held if comp.has_default and _can_hold(comp.type, kind))
        known = kind._endless = kind.components, found
    return known[1]


def _can_hold(kind, wanted) -> bool:
    """Whether a value of the type `kind` can have one of the SEQUENCE or SET `wanted` in the octets of an open
    type that a table governs or a constraint gives a type, or of a string with contents."""
    pending, seen = [(kind, False)], set()
    while pending:
        kind, inside = pending.pop()
        if (id(kind), inside) in seen:
            continue
        seen.add((id(kind), inside))
        if inside and kind is wanted:
            return True
        if isinstance(kind, Reference):
            pending.append((kind.resolved(), inside))
        elif isinstance(kind, (SequenceOf, SetOf)):
            pending.append((kind.element, inside))
        elif isinstance(kind, (Sequence, Set, Choice)):
            parts = kind.alternatives if isinstance(kind, Choice) else kind.components
            pending += [(part.type, inside) for part in flat_components(parts)]
        elif isinstance(kind, Primitive):
            if kind.contains is not None:
                pending.append((kind.contains, True))
        elif isinstance(kind, OpenType):
            if kind.table is not None and kind.field is not None:
                pending += [(cell, True) for cell in kind.table.column(kind.field)]
            said = told_type(kind, None)
            if said is not None:
                pending.append((said, True))
    return False


def _has_open_type(kind, value) -> bool:
    """Whether a DEFAULT has the octets of an open type in it."""
    kind = resolve(kind)
    if isinstance(kind, OpenType):
        return True
    if isinstance(kind, (SequenceOf, SetOf)):
        return any(_has_open_type(kind.element, item) for item in value)
    if isinstance(kind, Choice):
        name, inner = choice_parts(kind, value)
        comp = _named(kind.alternatives, name)
        return comp is not None and _has_open_type(comp.type, inner)
    if isinstance(kind, (Sequence, Set)):
        return any(
            _has_open_type(comp.type, value[comp.name])
            for comp in flat_components(kind.components)
            if comp.name in value
        )
    return False


def _due(level: int | None, depth: int, beyond: bool) -> bool:
    """Whether what is complete `level` types up from a SEQUENCE or SET, `depth` down from the one now
    read, is to be dealt with: what that one completes, or, `beyond` it, what a string's contents
    leave to the components around the string."""
    return level is not None and (level > depth if beyond else level == depth)


def contents_rule(kind: Primitive, rule: Carrier) -> Carrier | None:
    """The rule of what a string contains: the one after ENCODED BY (X.682 11.6), None where that is
    not one BCIR has, or else that of the string (11.4)."""
    if kind.encoded_by is None:
        return rule.contents or rule
    from .contents import named

    own = named(kind.encoded_by)
    if own is None or own.called is None or kind.reference is None:
        return own
    return own.called(kind.reference)


# --- decoding ----------------------------------------------------------------------------------------

#: What became of the open types and contents that a component is, or is a list or CHOICE of: there is
#: none, each was read, or one could not be. The greatest is that of a list.
_NONE, _READ, _UNTOLD = range(3)


def opened(
    kind, values: dict, rule: Carrier, there: dict[str, bytes] | None = None, offset=-1
) -> dict:
    """`values`, which a decoder of `rule` has read of the SEQUENCE or SET `kind`, with what its
    components complete the relation of (X.682 10.19, 10.20) or that contains a value (11.4) read as
    that, `<name>.resolved` beside the octets of the component `name`: a list for a list, and an
    alternative with its name for a CHOICE.

    The octets stay: an encoder takes them back, and they are the one honest representation where no
    row is selected, or where they do not decode as the type that is. X.681 12.9 permits a peer to use
    an object outside of an extensible set, so that is ordinary traffic and no fault. A text rule, which
    has read the value itself (`Unread`), gives its DER in their place.

    A component that was left out has its DEFAULT in `values`, that object itself; one whose DEFAULT may
    have no end stays left out (`_endless`), which says the same (X.680 25.12). `there`, from the decoder
    of a canonical rule, is as in `_hold_defaults`, and `offset` where the SEQUENCE or SET began, for the
    refusal."""
    plan = _plan(kind)
    for comp in _endless(kind) if plan.held else ():
        if values.get(comp.name) is comp.default:
            del values[comp.name]
    absent = [comp for comp in plan.defaults if values.get(comp.name) is comp.default]
    for comp in absent:
        if _as_the_schema(rule):
            values[comp.name] = _as_read(comp.type, comp.default, rule)
        else:
            del values[comp.name]
    if plan.held:
        _open_in(kind, values, 0, None, rule, False)
    if there:
        _hold_defaults(kind, values, there, rule, offset)
    if absent and not _as_the_schema(rule):
        _fill_in(kind, values, absent, rule)
    return values


#: Where a SEQUENCE or SET that a decoder has read keeps what `_hold_defaults` cannot ask yet, and what
#: `_fill_in` cannot give.
_SENT, _LEFT = object(), object()


def _hold_defaults(
    kind, values: dict, there: dict[str, bytes], rule: Carrier, offset=-1, up=(0, None, False)
) -> None:
    """A canonical rule leaves out a component that is at its DEFAULT (X.690 11.5, X.691 19.5, X.696
    31.9), so an encoding with one there is refused: a second spelling of one value. `there` has the
    octets, as an encoding of its own, of each component with a DEFAULT that was in the encoding of
    `values`, a SEQUENCE or SET `kind`.

    The octets are compared, and not the value read encoded again: what a later version has added in
    it is passed over in that, and one with such an addition is not at the DEFAULT; and for n
    components with a DEFAULT, one in another, it would be 2^n times. A DEFAULT with an open type in
    it, whose type a component further out than `kind` tells, is asked for from there, `up`; where
    nothing tells it, what was sent may be of any type, and no DEFAULT."""
    depth, outer, beyond = up
    waiting = {}
    for comp in flat_components(kind.components):
        if comp.name not in there:
            continue
        if not rule.tlv and not beyond and _told_at(kind, comp) > depth:
            waiting[comp.name] = there[comp.name]
            continue
        try:
            default = _default_here(kind, comp, values, rule, outer)[comp.name]
            same = rule.encode(comp.type, default) == there[comp.name]
        except Asn1Error:
            continue  # it is not told, or no value that the rule has an encoding of
        if same:
            raise Asn1Error(
                f"{kind.name}: component {comp.name!r} is present and equal to its DEFAULT "
                f"{value_shown(comp.default)}; {rule.omits}",
                offset,
            )
    values.pop(_SENT, None)
    if waiting:
        values[_SENT] = waiting


def _fill_in(kind, values: dict, absent, rule: Carrier, up=(0, None, False)) -> None:
    """`absent` are the components of `values`, a SEQUENCE or SET `kind`, that were left out of the
    encoding and have a DEFAULT with an open type in it: each is given that, with the octets of `rule`
    there and not the schema's DER, once the type is told, `up` being as in `_hold_defaults`.

    Where nothing tells it, no one here knows those octets, and the component stays left out, which says
    the same under every rule (X.680 25.12). The DER would be another value to a peer that does: 5 is
    `020105` there, and that is 261 in OER and PER."""
    depth, outer, beyond = up
    waiting = []
    for comp in absent:
        if not beyond and _told_at(kind, comp) > depth:
            waiting.append(comp)
            continue
        try:
            values.update(_default_here(kind, comp, values, rule, outer))
        except Asn1Error:
            continue
    values.pop(_LEFT, None)
    if waiting:
        values[_LEFT] = waiting


def _told_at(kind, comp: Component) -> int:
    """How many types up from the SEQUENCE or SET `kind` the last of the components is that tell the
    open types in the DEFAULT of `comp`: 0 where there are none, or none that a component tells."""
    held = (held for held in _plan(kind).held if held.component is comp)
    levels = (level for one in held for level in (one.level or 0, *one.deeper))
    return max(levels, default=0) if has_open_default(kind, comp) else 0


def default_by(kind, comp: Component, rule: Carrier):
    """The DEFAULT of `comp`, a component of the SEQUENCE or SET `kind`, as a decoder of `rule` gives it:
    with that rule's octets in its open types, and not the schema's DER (X.691 11.2, X.696 30). One with
    an open type that nothing in it tells the type of is refused, but for a rule that has DER there."""
    return _default_here(kind, comp, {}, rule)[comp.name]


def default_told(comp: Component, around: Enclosing) -> bool:
    """Whether something tells the type of each open type in the DEFAULT of `comp`, a component of `around`,
    a SEQUENCE or SET value. A DEFAULT of which that is not so has the octets of the schema, DER's, and no
    others: under a rule that has its own, the component can only be left out."""
    try:
        _default_here(around.kind, comp, around.values, TEXT, around.outer)
    except Asn1Error:
        return False
    return True


def has_open_default(kind, comp: Component) -> bool:
    """Whether the DEFAULT of `comp`, of the SEQUENCE or SET `kind`, has an open type in it."""
    return any(one is comp for one in _plan(kind).defaults)


def related_defaults(kind) -> tuple[Component, ...]:
    """The components of the SEQUENCE or SET `kind` whose DEFAULT may be right beside one value of the
    components around it and wrong beside another: a component relation is in their type."""
    return _plan(kind).related


def _default_here(kind, comp: Component, values: dict, rule: Carrier, outer=None) -> dict:
    """The DEFAULT of `comp` as `rule` has it beside `values`, by its name, and by that of `.resolved`
    what is read of it: with the rule's own octets in an open type, one whose type nothing tells being
    refused."""
    name, typed = comp.name, comp.name + RESOLVED_SUFFIX
    if not has_open_default(kind, comp):
        return {name: comp.default}
    values = {key: value for key, value in values.items() if key != typed}
    values[name] = _as_read(comp.type, comp.default, rule)
    here = Enclosing(kind, values, outer, rule)
    for held in _plan(kind).held:
        if held.component is comp:
            _open_component(held, values, 0, here, rule, False)
            _open_component(held, values, 0, here, rule, True)
    return {key: values[key] for key in (name, typed) if key in values}


def finished(kind, value, rule: Carrier):
    """`value`, all that a decoder of `rule` was given: what would need a component around `kind`
    has none, and is what `Unread.untold` says."""
    return _open_beyond(kind, value, None, rule)[0] if _levels(kind).waits else value


def _open_in(kind, values: dict, depth: int, outer, rule: Carrier, beyond: bool) -> None:
    here = Enclosing(kind, values, outer, rule)
    for held in _plan(kind).held:
        if held.component.name in values:
            _open_component(held, values, depth, here, rule, beyond)
    if _SENT in values:
        _hold_defaults(kind, values, values[_SENT], rule, up=(depth, outer, beyond))
    if _LEFT in values:
        _fill_in(kind, values, values[_LEFT], rule, up=(depth, outer, beyond))


def _open_component(
    held: _Held, values: dict, depth: int, here, rule: Carrier, beyond: bool
) -> None:
    comp, level, deeper = held
    name = comp.name
    if _due(level, depth, beyond):
        values[name], typed, state = _open(comp.type, values[name], here, rule)
        if state is _READ:
            values[name + RESOLVED_SUFFIX] = typed
    if any(_due(u, depth, beyond) for u in deeper):
        _open_below(comp.type, values[name], depth + 1, here, rule, beyond)


def _open_below(kind, value, depth: int, around, rule: Carrier, beyond: bool) -> None:
    """`_open_in` of each SEQUENCE and SET in `value`, reached by way of lists and CHOICEs."""
    if isinstance(kind, (Sequence, Set)):
        _open_in(kind, value, depth, around, rule, beyond)
    elif isinstance(kind, (SequenceOf, SetOf)):
        for item in value:
            _open_below(kind.element, item, depth, around, rule, beyond)
    elif isinstance(kind, Choice):
        name, inner = value
        alt = _named(kind.alternatives, name)
        if alt is not None:  # and not one that a later version added (`Later`)
            _open_below(alt.type, inner, depth, around, rule, beyond)


def _open_beyond(kind, value, around, rule: Carrier):
    """`_open`, of what a string contains: of that which is complete only with the components around
    the string. The rest is, the contents having been decoded as a value of their own."""
    found = _levels(kind)
    if found.deeper:
        _open_below(kind, value, 0, around, rule, True)
    return (value, value, _NONE) if found.level is None else _open(kind, value, around, rule)


def _open(kind, value, around, rule: Carrier):
    """What a decoder has read of `kind`: its value with octets in every place, the same with the
    values that those are of, and which of `_NONE`, `_READ`, `_UNTOLD` it is."""
    if isinstance(kind, Reference):
        kind = kind.resolved()
    if isinstance(kind, (SequenceOf, SetOf)):
        typed, state = [], _NONE
        for at, item in enumerate(value):
            value[at], inner, its = _open(kind.element, item, around, rule)
            typed.append(inner)
            state = max(state, its)
        return value, typed, state
    if isinstance(kind, Choice):
        name, inner = value
        alt = _named(kind.alternatives, name)
        if alt is None:  # as in `_open_below`
            return value, value, _NONE
        given, typed, state = _open(alt.type, inner, around, rule)
        return (value if given is inner else (name, given)), (name, typed), state
    if isinstance(kind, Primitive) and kind.contains is not None:
        return _open_contents(kind, value, around, rule)
    if not isinstance(kind, OpenType) or _levels(kind).level is None:
        return value, value, _NONE
    ways = _told(kind, around)
    if not ways:
        return (value.untold(None) if isinstance(value, Unread) else value), None, _UNTOLD
    told = ways[0].type
    if isinstance(value, Unread):
        try:
            if value.octets is None:
                typed = value.read(told, ways)
                return _to_write(told, _made(told, typed, rule), rule), typed, _READ
            octets = value.octets(told)
            return octets, rule.decode(told, octets), _READ
        except Asn1Error as error:
            return value.untold(error), None, _UNTOLD
    if isinstance(value, Contained):  # which a decoder of a text rule has read (`from_open`)
        return _to_write(told, value, rule), value.value, _READ
    try:
        return value, rule.decode(told, value), _READ
    except Asn1Error:
        # The row said one type and the octets are another. That is for whoever trusts the table to
        # judge, not for the decoder: the octets are what arrived.
        return value, None, _UNTOLD


def _open_contents(kind: Primitive, value, around, rule: Carrier):
    """`_open`, of a string with a contents constraint (X.682 11.4, 11.6)."""
    own = contents_rule(kind, rule)
    if isinstance(value, Unread):  # a text rule's, which has the value itself
        read = value.read(kind.contains, (Told(kind.contains, kind.reference, kind.notation),))
        inside, typed, state = _open_beyond(kind.contains, read, around, rule)
        written = _beside(kind, inside, around, BER, kind.name)
        value = _as_string(kind, _made(kind.contains, inside, rule, written))
        if isinstance(value, Contained):
            return _to_write(kind.contains, value, rule, around), typed, max(state, _READ)
    if isinstance(value, Contained):  # which a decoder of a text rule has read all of (`_made`)
        _given, typed, state = _open_beyond(kind.contains, value.value, around, rule)
        return _to_write(kind.contains, value, rule, around), typed, max(state, _READ)
    if own is None:
        return value, None, _UNTOLD
    try:
        _given, typed, state = read_contents(kind, value, around, own)
    except Asn1Error:
        return value, None, _UNTOLD
    return value, typed, max(state, _READ)


def read_contents(kind: Primitive, value, around: Enclosing | None, own: Carrier):
    """What `value`, of a string with a contents constraint, holds, an encoding by `own`: as `_open` has
    it, with what the components `around` the string tell of it."""
    if own.decode_bits is not None and kind.universal == Universal.BIT_STRING:
        if not isinstance(value, BitString):
            raise Asn1Error(f"{kind.name}: expected a BitString, got {type(value).__name__}")
        return _open_beyond(kind.contains, own.decode_bits(kind.contains, value), around, own)
    octets = _whole_octets(value)
    if octets is None:
        raise Asn1Error(f"{kind.name}: a CONTAINING string holds whole octets (X.682 11.4)")
    if own.read is None:
        return _open_beyond(kind.contains, own.decode(kind.contains, octets), around, own)
    value, hold = own.read(kind.contains, octets)
    given, typed, state = _open_beyond(kind.contains, value, around, own)
    hold(_beside(kind, given, around, own, kind.name))
    return given, typed, state


def _made(kind, value, rule: Carrier, written=_ABSENT):
    """The octets that `rule` has for `value`, which a decoder of a text rule has read in an open type or a string, or
    `Contained` where a later version added something in it. No other rule has octets of that, and the rule that sent
    it sends it on (X.680 6). `written` is `value` with what the components around the string tell of it (`_beside`)."""
    try:
        return rule.encode(kind, value if written is _ABSENT else written)
    except OtherSyntax:
        return Contained(value)


def _to_write(kind, made, rule: Carrier, around: Enclosing | None = None):
    """`made`, for the place beside which the value itself is (`<name>.resolved`): the octets, or `Contained` of that
    value as an encoder takes it (`as_contained`). The one that was read would have what it holds twice as well, and so
    be 2^n times as long to show, or to compare, where n of them are in one another."""
    if not isinstance(made, Contained):
        return made
    return Contained(as_contained(kind, made.value, rule, around=around))


def _as_string(kind: Primitive, made):
    """The value of the string `kind` whose octets are `made`, or that has what is `Contained`."""
    if kind.universal == Universal.OCTET_STRING or isinstance(made, Contained):
        return made
    return BitString(made, 0)


def _whole_octets(value) -> bytes | None:
    """The octets of a string that contains an encoding by a rule of octets; None of bits that are none."""
    if isinstance(value, BitString):
        return None if value.unused else value.octets
    return bytes(value) if isinstance(value, (bytes, bytearray)) else None


def _as_read(kind, value, rule: Carrier):
    """A DEFAULT, `value`, as a decoder of `rule` gives a component that is there: a copy, with
    `.resolved` in it, and in an open type's place the octets of that rule and not the schema's DER,
    `Unread` until its type is told, and refused where nothing does."""
    kind = resolve(kind)
    if isinstance(kind, OpenType):
        if _as_the_schema(rule):
            return value

        def untold(error):
            raise error or Asn1Error(f"{kind.name}: no table says of which type the DEFAULT is")

        def octets(of):
            return _default_octets(kind, value, of, rule)

        def read(of, _ways):
            return rule.decode(of, octets(of))

        if _levels(kind).waits:
            return Unread(read, untold, octets)
        said = told_type(kind, None)
        return untold(None) if said is None else octets(said)
    if isinstance(kind, (SequenceOf, SetOf)):
        return [_as_read(kind.element, item, rule) for item in value]
    if isinstance(kind, Choice):
        name, inner = choice_parts(kind, value)
        return name, _as_read(_named(kind.alternatives, name).type, inner, rule)
    if isinstance(kind, (Sequence, Set)):
        out = {
            comp.name: _as_read(comp.type, value[comp.name], rule)
            for comp in flat_components(kind.components)
            if comp.name in value
        }
        return opened(kind, out, rule)
    return value


def _default_octets(kind: OpenType, value: bytes, of: Asn1Type, rule: Carrier) -> bytes:
    """What `rule` has for `value`, the DER that a DEFAULT has in its open type `kind`, as a value of the
    type `of`. That is kept, for it may have such a DEFAULT in it in turn, and n of them, each in the one
    before, would be made 2^n times."""
    made = kind.__dict__.setdefault("_made", {}).setdefault((bytes(value), rule.name), [])
    for one, octets in made:
        if one is of:
            return octets
    octets = rule.encode(of, as_contained(of, BER.decode(of, value), BER))
    made.append((of, octets))
    return octets


def as_contained(kind, value, rule: Carrier, depth: int = 0, *, around: Enclosing | None = None):
    """`value`, which a decoder of `rule` gave for `kind`, with every open type and every string's
    contents that it read (`<name>.resolved`) replaced by `Contained` of that, and the `.resolved` keys
    dropped: a value that any rule can encode with its own rules, which is what transcoding one rule's
    octets into another's needs (X.691 11.2, X.696 30, X.682 11.4). An open type whose type no table
    told stays the octets it arrived in, in a string too; so does a string with ENCODED BY, whose octets
    no rule changes (11.6), and one that is no encoding of what it is to contain. A component at its
    DEFAULT is left out where that has such an open type in it: its octets, the schema's, are DER's.
    A component that the type does not have stays, for an encoder to refuse."""
    if isinstance(kind, Reference):
        # Every value within one of its own type, or in an open type of its own table, passes here, as
        # it does in a decoder (`through`).
        if depth >= MAX_RECURSION:
            raise _too_deep(rule.name, kind)
        return as_contained(kind.resolved(), value, rule, depth + 1)
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        here, flat = Enclosing(kind, value, around, rule), flat_components(kind.components)
        out = {name: value[name] for name in unknown_components(flat, value)}
        for comp in flat:
            if comp.name not in value:
                continue
            given, typed = value[comp.name], value.get(comp.name + RESOLVED_SUFFIX, _ABSENT)
            if rule.tlv and has_open_default(kind, comp) and holds_default(comp, given, rule):
                if not default_told(comp, here):
                    continue
            out[comp.name] = (
                as_contained(comp.type, given, rule, depth, around=here)
                if typed is _ABSENT
                else _wrapped(comp.type, given, typed, rule, depth, here)
            )
        return out
    if isinstance(kind, (SequenceOf, SetOf)) and isinstance(value, list):
        return [as_contained(kind.element, v, rule, depth, around=around) for v in value]
    if isinstance(kind, Choice) and isinstance(value, tuple) and len(value) == 2:
        alt = _named(kind.alternatives, value[0])
        if alt is not None:
            return value[0], as_contained(alt.type, value[1], rule, depth, around=around)
    if isinstance(kind, OpenType):  # in a list with one that no table told, or as an encoder has it
        told = value.told if isinstance(value, Placed) else told_type(kind, around)
        value = value.given if isinstance(value, Placed) else value
        if told is not None and isinstance(value, Contained):  # as in a string, below
            return Contained(as_contained(told, value.value, rule, depth))
        try:
            typed = None if told is None else rule.decode(told, _as_octets(kind, value))
        except Asn1Error:
            return value
        return value if told is None else Contained(as_contained(told, typed, rule, depth))
    if isinstance(kind, Primitive) and own_contents(kind):
        own = rule.contents or rule
        if isinstance(value, Contained):  # as a decoder of a text rule gives it (`_made`)
            return Contained(as_contained(kind.contains, value.value, own, depth, around=around))
        try:
            given = read_contents(kind, value, around, own)[0]
        except Asn1Error:
            return value
        return Contained(as_contained(kind.contains, given, own, depth, around=around))
    return value


def _wrapped(kind, given, typed, rule: Carrier, depth: int, around):
    """What `as_contained` gives for a component of type `kind` that its decoder read: `typed` is
    what stands in its `.resolved`, and `given` in its own place."""
    if isinstance(given, Contained):  # as an encoder takes it (`_to_write`)
        return given
    if isinstance(kind, Reference):
        return _wrapped(kind.resolved(), given, typed, rule, depth, around)
    if isinstance(kind, OpenType):
        told = told_type(kind, around)
        return given if told is None else Contained(as_contained(told, typed, rule, depth))
    if isinstance(kind, Primitive) and kind.contains is not None:
        if kind.encoded_by is not None:
            return given
        own = rule.contents or rule
        if _levels(kind.contains).level is None:
            return Contained(as_contained(kind.contains, typed, own, depth, around=around))
        inner = read_contents(kind, given, around, own)[0]
        return Contained(_wrapped(kind.contains, inner, typed, own, depth, around))
    if isinstance(kind, (SequenceOf, SetOf)):
        return [_wrapped(kind.element, g, t, rule, depth, around) for g, t in zip(given, typed)]
    if isinstance(kind, Choice):
        alt = _named(kind.alternatives, given[0])
        if alt is None:  # as in `_open_below`
            return given
        return given[0], _wrapped(alt.type, given[1], typed[1], rule, depth, around)
    return as_contained(kind, given, rule, depth, around=around)


# --- encoding ----------------------------------------------------------------------------------------


def placed(kind, values, rule: Carrier):
    """`values`, of the SEQUENCE or SET `kind` that `rule` is about to encode, with each open type's
    value that its components complete the relation of `Placed`: the type told beside what was given.
    The caller's values are not changed."""
    if not isinstance(values, dict) or not _plan(kind).held:
        return values
    return _place_in(kind, values, 0, None, rule, False)


def comparable(kind, values: dict, rule: Carrier) -> dict:
    """`placed`, for a rule that is not DER, with each component that has a DEFAULT as `holds_default` compares it
    and the encoder then writes it: with the octets of `rule` for what a string in it contains. Those are
    made here, once: made for the question and again to be written, they would be made 2^n times for n
    strings that have a DEFAULT, each in the one before."""
    values = out = placed(kind, values, rule)
    for comp in flat_components(kind.components):
        if comp.has_default and comp.name in values:
            made = _place_all(comp.type, values[comp.name], rule)
            if made is not values[comp.name]:
                out = dict(values) if out is values else out
                out[comp.name] = made
    return out


def _all_told(kind, values: dict, rule: Carrier | None, around: Enclosing | None) -> dict:
    """`placed`, with what the components further out, `around`, tell as well: `values` as they are for
    a rule that needs no type to read them, None, or where a value has none here."""
    if rule is None:
        return values
    try:
        values = placed(kind, values, rule)
        return values if around is None else _place_in(kind, values, 0, around, rule, True)
    except Asn1Error:
        return values


def _place_in(kind, values: dict, depth: int, outer, rule: Carrier, beyond: bool) -> dict:
    here, out = Enclosing(kind, values, outer, rule), values
    for comp, level, deeper in _plan(kind).held:
        now, below = _due(level, depth, beyond), any(_due(u, depth, beyond) for u in deeper)
        if not now and not below:
            continue
        if comp.name in values:
            given = made = values[comp.name]
        elif rule.defaults and comp.has_default:
            given, made = _ABSENT, comp.default
        else:
            continue
        if now:
            made = _place(comp.type, made, here, rule, comp.name)
        if below:
            made = _place_below(comp.type, made, depth + 1, here, rule, beyond)
        if made is not given:
            out = dict(values) if out is values else out
            out[comp.name] = made
    return out


def _each(kind, value, put):
    """`value`, a list or CHOICE value, with `put(type, value)` for what is in it. One that is no value
    of `kind` stays as it is, for the encoder to refuse."""
    if isinstance(kind, Choice):
        parts = _parts(value)
        alt = parts and _named(kind.alternatives, parts[0])
        if not alt:
            return value
        made = put(alt.type, parts[1])
        return value if made is parts[1] else (parts[0], made)
    if not isinstance(value, (list, tuple)):
        return value
    items = [put(kind.element, item) for item in value]
    return items if any(new is not old for new, old in zip(items, value)) else value


def _place_below(kind, value, depth: int, around, rule: Carrier, beyond: bool):
    """`_place_in` of each SEQUENCE and SET in `value`, reached by way of lists and CHOICEs."""
    if isinstance(kind, (Sequence, Set)):
        if not isinstance(value, dict):
            return value
        return _place_in(kind, value, depth, around, rule, beyond)
    if isinstance(kind, (SequenceOf, SetOf, Choice)):
        return _each(
            kind, value, lambda of, inner: _place_below(of, inner, depth, around, rule, beyond)
        )
    return value


def _place(kind, value, around, rule: Carrier, name: str):
    """`value`, of the component `name` of type `kind`, with the type told of each open type that it is
    or is a list or CHOICE of, and of those in what a string contains that need this place."""
    if isinstance(kind, (SequenceOf, SetOf, Choice)):
        return _each(kind, value, lambda of, inner: _place(of, inner, around, rule, name))
    if isinstance(kind, Primitive) and kind.contains is not None:
        own = contents_rule(kind, rule)
        if own is None or not _levels(kind.contains).waits:
            return value
        if rule.text and own_contents(kind) and not isinstance(value, Contained):
            octets = _whole_octets(value)
            try:
                value = value if octets is None else Contained(own.decode(kind.contains, octets))
            except Asn1Error:
                return value  # no encoding of the type: for the encoder to say so
        if not isinstance(value, Contained):
            return value
        made = _beside(kind, value.value, around, own, name)
        return value if made is value.value else Contained(made)
    if not isinstance(kind, OpenType) or isinstance(value, Placed):
        return value
    if _levels(kind).level is None:
        return value
    ways = _told(kind, around)
    if not ways and isinstance(value, Contained):
        raise Asn1Error(
            f"{name}: a Contained value names no type -- the open type's table selects no "
            f"single row for the governing values given (X.682 10.19-10.21), and no constraint on it names one "
            f"(X.680 51.6)"
        )
    return _placed(value, rule, ways)


def _placed(value, rule: Carrier, ways: tuple[Told, ...]) -> Placed:
    return Placed(value, ways[0].type if ways else None, rule, ways)


def _beside(kind: Primitive, value, around, own: Carrier, name: str):
    """`value`, which a string of the component `name` contains and `own` writes, with what the components
    `around` the string tell of it."""
    inside = _levels(kind.contains)
    if inside.level is not None:
        value = _place(kind.contains, value, around, own, name)
    if inside.deeper:
        value = _place_below(kind.contains, value, 0, around, own, True)
    return value


def _place_all(kind, value, rule: Carrier):
    """`value` with every open type's in it `Placed`, not only those that need the components around
    `kind`, and every string's octets in it: one that another rule can be asked for."""
    kind = resolve(kind)
    if isinstance(kind, OpenType):
        if isinstance(value, Placed):
            return value
        return _placed(value, rule, _said(kind))
    if isinstance(kind, (SequenceOf, SetOf, Choice)):
        return _each(kind, value, lambda of, inner: _place_all(of, inner, rule))
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        out = dict(placed(kind, value, rule))
        for comp in flat_components(kind.components):
            if comp.name in out:
                out[comp.name] = _place_all(comp.type, out[comp.name], rule)
        return out
    if isinstance(kind, Primitive) and isinstance(value, Contained):
        return string_octets(kind, value, rule)
    return value


def as_octets(kind, value, rule: Carrier):
    """`value` with the octets of `rule` in the place of each `Contained` that it has them for, as a decoder of that rule
    gives it: the inverse of `as_contained`."""
    kind = resolve(kind)
    if isinstance(kind, OpenType):
        return _or_itself(open_octets, kind, value, rule)
    if isinstance(kind, (SequenceOf, SetOf, Choice)):
        return _each(kind, value, lambda of, inner: as_octets(of, inner, rule))
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        types = {comp.name: comp.type for comp in flat_components(kind.components)}
        return {
            name: as_octets(types[name], inner, rule) if name in types else inner
            for name, inner in placed(kind, value, rule).items()
        }
    return _or_itself(string_octets, kind, value, rule) if isinstance(value, Contained) else value


def typed_value(kind: OpenType, value) -> tuple[Asn1Type, object] | None:
    """The type of an open type's `value` and the value itself, which a rule encodes that writes it or
    that has other octets than the ones given; None where only octets are there, of a type not told."""
    given, told, rule = (
        value[:3] if isinstance(value, Placed) else (value, told_type(kind, None), BER)
    )
    if isinstance(given, Contained):
        if told is None:
            raise Asn1Error(
                f"{kind.name}: a Contained value names no type -- no table of the open type selects "
                f"one here (X.682 10.19-10.21), and no constraint on it names one (X.680 51.6)"
            )
        return told, given.value
    if told is None:
        return None
    return told, as_contained(told, rule.decode(told, _as_octets(kind, given)), rule)


def ways_told(kind: OpenType, value) -> tuple[Told, ...]:
    """Each of the ways in which an open type's `value` is told its type, where `typed_value` has one: by the objects that
    its table selects, or by its constraint."""
    return value.ways if isinstance(value, Placed) else _said(kind)


def all_ways(kind: OpenType) -> tuple[Told, ...]:
    """Every way in which a value of an open type can be told its type: by the objects of its table, where components
    around it select them, and by its constraint."""
    by_objects = kind.table is not None and kind.governing
    ways = kind.table._ways(kind.table.rows, kind.field) if by_objects else ()
    return (*ways, *_said(kind))


def from_open(kind: OpenType, read: Callable[["Asn1Type", tuple], object], untold):
    """The value of an open type, for a decoder that `read`s what is in it: `Unread` where the components around it
    tell its type; or of the type that its constraint names, the octets of that in DER, or the value itself, as
    `from_contents` has those of a string; or what `untold` says."""
    if waits(kind):
        return Unread(read, untold)
    ways = _said(kind)
    if not ways:
        return untold(None)
    return _made(ways[0].type, read(ways[0].type, ways), BER)


def own_contents(kind: Primitive) -> bool:
    """Whether a string has a contents constraint with no ENCODED BY: it contains an encoding by the
    rule the string itself is written with (X.682 11.4), and a rule that writes text has a form for
    the value itself (X.697 7.2.1 e, X.680 22.11, 23.4)."""
    return kind.contains is not None and kind.encoded_by is None


def from_contents(kind: Primitive, read: Callable[["Asn1Type", tuple], object]):
    """The value of a string, for a decoder that `read`s what it contains (`Unread.read`): the octets of that
    in DER, canonical and so the same for every spelling, or by the rules after ENCODED BY; the value itself where
    these have none (`OtherSyntax`); or `Unread` where the components around the string are needed to read it."""
    if waits(kind):
        return Unread(read, lambda _error: None)
    way = Told(kind.contains, kind.reference, kind.notation)
    return _or_itself(string_octets, kind, Contained(read(way.type, (way,))), BER)


def _or_itself(octets, kind, given, rule: Carrier):
    """What `octets` has for what is `given`; or the `Contained` that this is, where a later version added something in it,
    of which `rule` has no octets (X.680 6)."""
    try:
        return octets(kind, given, rule)
    except OtherSyntax:
        return given.given if isinstance(given, Placed) else given


def held_component(comp: Component, held: bool, read: Callable[[bool], object]):
    """The value of a component that is there, for a decoder of a text rule that `read`s it, `held` or not to what DER
    has octets of: in an open type and in a string it is, whose value has them. DER leaves out a component at its
    DEFAULT, so that one has octets there whatever that is."""
    try:
        return read(held)
    except Asn1Error:
        if not (held and comp.has_default):
            raise
        value = read(False)
        if not holds_default(comp, value):
            raise
        return value


def contained_value(kind: Primitive, value):
    """What the string `value` contains, a `Contained` or the octets of BER, as a value that a rule
    writes itself (X.682 11.4)."""
    if isinstance(value, Contained):
        return value.value
    if not isinstance(value, (bytes, bytearray, BitString)):
        raise Asn1Error(
            f"{kind.name}: expected the string or a Contained value, got {type(value).__name__}"
        )
    octets = _whole_octets(value)
    if octets is None:
        raise Asn1Error(
            f"{kind.name}: a CONTAINING bitstring's bits are a complete encoding (X.682 11.4), so "
            f"it cannot end {value.unused} bits into an octet"
        )
    return as_contained(kind.contains, BER.decode(kind.contains, octets), BER)


def open_octets(kind: OpenType, value, rule: Carrier) -> bytes:
    """The octets that an open type has in an encoding of `rule` for `value` (X.691 11.2, X.696 30)."""
    given = value.given if isinstance(value, Placed) else value
    if isinstance(given, Contained):
        return rule.encode(*typed_value(kind, value))
    return _as_octets(kind, given)


def _as_octets(kind: OpenType, given) -> bytes:
    if not isinstance(given, (bytes, bytearray)):
        raise Asn1Error(
            f"{kind.name}: an open type value is the contained value's complete encoding, so it "
            f"must be bytes, not {type(given).__name__}"
        )
    return bytes(given)


def string_octets(kind: Primitive, value, rule: Carrier):
    """The value of a string that is given as `Contained`, what its contents constraint says it
    contains: the encoding of that by the rule the string is written with (X.682 11.4), or by the one
    after ENCODED BY (11.6). Any other `value` is the string's own."""
    if not isinstance(value, Contained):
        return value
    if getattr(kind, "contains", None) is None:
        raise Asn1Error(
            f"{kind.name}: a Contained value is one of an open type, or of a string whose "
            f"constraint says what it contains (X.682 11)"
        )
    own = contents_rule(kind, rule)
    if own is None:
        raise Asn1Error(
            f"{kind.name}: ENCODED BY {{{' '.join(map(str, kind.encoded_by))}}} is no encoding rule "
            f"of BCIR's: give the octets (X.682 11.6)"
        )
    if own.encode_bits is not None and kind.universal == Universal.BIT_STRING:
        return own.encode_bits(kind.contains, value.value)
    if own.written is None:
        return _as_string(kind, own.encode(kind.contains, value.value))
    return _as_string(kind, text_within(kind, own.written, kind.contains, value.value))


def _sorted_set_of(children: list[Tlv]) -> list[Tlv]:
    """X.690 §11.6 ordering: ascending, shorter encodings padded with zero octets.

    The padding is what makes the comparison a total order on encodings of unequal
    length; it mirrors `der.py`, so what the encoder emits is exactly what
    `der_violations` accepts.
    """
    if len(children) < 2:
        return children
    return sorted(children, key=lambda c: set_of_key(encode_tlv(c)))


def _matches(tlv: Tlv, expected: Tag) -> bool:
    return tlv.tag.cls is expected.cls and tlv.tag.number == expected.number


def _matches_any(tlv: Tlv, comp: Component) -> bool:
    return _begins(comp, tlv.tag)


def _begins(comp: Component, tag: Tag) -> bool:
    """Whether an encoding of `comp` can begin with `tag`, one of those that this version names."""
    # An untagged open type accepts ANY tag: the schema does not fix its contained type,
    # so there is nothing to compare against (X.681 14). This is what lets
    # `parameters ANY OPTIONAL` sit at the end of AlgorithmIdentifier and absorb whatever
    # the algorithm actually carries. So does an untagged CHOICE of one alone (X.681 14.2 b).
    if comp.tag is None:
        kind = _shown_by(comp.type)
        if isinstance(kind, OpenType) and not kind.tags:
            return True
        if isinstance(kind, Choice) and not kind.tags:
            each = _shown_tags(comp).each
            return _ANY in each or Tag(tag.cls, tag.number) in each
    return any(tag.cls is one.cls and tag.number == one.number for one in comp.expected_tags())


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


def _decode_component(comp: Component, child: Tlv, strictness: Strictness, there: dict):
    """What `child` holds of `comp`; its octets go into `there` for `_hold_der_defaults`."""
    tlv = _strip_tag(comp, child)
    if comp.has_default and strictness is Strictness.DER:
        there[comp.name] = encode_tlv(tlv)
    return comp.type.decode(tlv, strictness=strictness)


def _external_violation(kind: "Sequence", value: dict) -> str | None:
    """`pdv.external_violation` as BER and DER have it."""
    from .pdv import external_violation

    return external_violation(kind, value, BER)


def _hold_der_defaults(kind, out: dict, there: dict, strictness: Strictness, offset: int) -> dict:
    """`out`, all that was read of a SEQUENCE or SET, `opened`: and under DER held to X.690 §11.5, a
    component equal to its DEFAULT shall not be encoded.

    The encoders have always honoured this -- `encode` skips such a component -- but the
    decoders did not, so `30 06 02 01 01 02 01 07` and `30 03 02 01 07` BOTH decoded to
    the same abstract value under strict DER. Two accepted byte strings for one value is
    exactly what a canonical encoding exists to prevent, and StreamPack digests the octets
    it receives, so the looser half of the pair was a second spelling of an attested
    artifact.

    Only under DER. §11.5 is a clause-11 restriction; BER permits the redundant component
    and the BER decode path must keep accepting it.
    """
    return opened(kind, out, DER if strictness is Strictness.DER else BER, there, offset)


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


@one_message
def encode_x690(kind: Asn1Type, value) -> bytes:
    """The DER of `value`, a value of `kind`: BER has no encoder, DER being the one spelling of it."""
    return _der_of(kind, value)


@one_message
def decode_x690(kind: Asn1Type, data: bytes, *, strictness: Strictness = Strictness.DER):
    """The value of `kind` of which `data` is the DER, or a BER encoding."""
    tlv = decode_one(data)
    if strictness is Strictness.DER:
        from .der import require_der

        # The schema tells a SET (10.3) from a SET OF (11.6); the walk checks the rest.
        require_der(tlv, schema=True)
    return kind.decode(tlv, strictness=strictness)


@dataclass
class Module:
    """A named collection of types, with the OID that identifies it on the wire."""

    name: str
    oid: tuple[int, ...]
    types: dict[str, Asn1Type] = field(default_factory=dict)

    def encode(self, type_name: str, value) -> bytes:
        return encode_x690(self.types[type_name], value)

    def decode(self, type_name: str, data: bytes, *, strictness: Strictness = Strictness.DER):
        return decode_x690(self.types[type_name], data, strictness=strictness)


__all__ = [
    "MAX_RECURSION",
    "Asn1Type",
    "decode_x690",
    "encode_x690",
    "one_message",
    "as_contained",
    "Choice",
    "choice_parts",
    "Component",
    "Contained",
    "DefaultToRead",
    "derived",
    "IncompleteReference",
    "Later",
    "Module",
    "OpenType",
    "open_ended",
    "Primitive",
    "Reference",
    "Sequence",
    "SequenceOf",
    "RESOLVED_SUFFIX",
    "Set",
    "SetOf",
    "resolve",
    "comparable",
    "holds_default",
    "selected_type",
    "settled_bits",
    "subtype",
    "through",
    "unknown_components",
]
