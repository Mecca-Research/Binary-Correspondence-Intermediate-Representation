"""Subtype constraints — Rec. ITU-T X.680 (02/2021) clauses 49–51.

A constraint restricts the *value set* of a type. In BER/DER that is invisible in the
octets, which is why `der.py` never needed it. In OER and PER it is the opposite: the
encoding **is chosen from the constraint**. `INTEGER (0..255)` is one octet with no
length determinant; unconstrained `INTEGER` is a length determinant plus a variable-size
signed number. Same abstract value, four times the octets.

That is also the BCIR payoff the roadmap points at: *a constrained ASN.1 type is a claim
geometry.* `INTEGER (0..255)` is an 8-bit lane, `SEQUENCE (SIZE(1..64)) OF` a bounded
extent — exactly the information a cost model needs to price a decode.

WHAT IS MODELLED. All of clause 51: single values, value ranges with open endpoints and
MIN/MAX, SIZE, FROM (permitted alphabet), inner type constraints, the type constraint of an
open type, and the UNION / INTERSECTION / EXCEPT composition of clause 49. What an element
says of a value with parts, or of an encoding, takes that value's type to answer, which the
checker has (`admit`); here such an element admits everything (`Unevaluated`). One that nothing
evaluates (PATTERN, a property setting, a range of times) is kept as `Unmodelled`, its text with
it: X.691 10.3.20 and 10.3.21 say what one does to the constraint around it, and that is an
encoding decision even where the element is not. Table and component-relation constraints
(X.682 §10) are not here — they select a *type*, not a value set, and belong with the
open type in phase F.

THE ONE RULE THAT SURPRISES PEOPLE. An **extensible** constraint — one written
`(0..255, ...)` — is *not* OER-visible at all (X.696 §8.2.2 g). The extension marker
says the value set may grow in a later version of the protocol, so an encoder that sized
a field from today's bounds would produce octets tomorrow's peer cannot read. Such a type
encodes as though it had no bounds. `effective_value_constraint` therefore returns
`(None, None)` for it, and that is a correctness rule rather than a conservatism.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cache, cached_property, wraps

from .tags import Asn1Error, Universal
from .values import (
    BitString,
    base2_parts,
    base10_parts,
    char_admitted,
    first_and_last,
    integer_text,
    real_key,
    real_notation,
    real_order,
    type_characters,
)

#: An effective constraint: (lower, upper), where None means "no finite bound".
Bounds = tuple[int | None, int | None]

#: The empty bound pair, meaning "unconstrained as far as the encoding is concerned".
UNBOUNDED: Bounds = (None, None)

#: A set of integers: closed ranges, ascending, none touching the next, None for no end on that
#: side; `()` is the empty set. Set arithmetic is done on these and an encoding's bounds are taken
#: at the end, because the bounds PER counts from are themselves permitted values (X.691 3.7.7, and
#: B.2.3.8 for sizes). Intersecting the bounds of each side made `(3 | 7..10) ^ 4..9` the range
#: 4..9, three bits, where its values are 7, 8 and 9 and take two.
Ranges = tuple[Bounds, ...]

EVERY: Ranges = (UNBOUNDED,)


def any_of(answers) -> bool | None:
    """Whether one of `answers` is yes: None when only an answer nobody has could say so."""
    found: bool | None = False
    for answer in answers:
        if answer:
            return True
        if answer is None:
            found = None
    return found


def all_of(answers) -> bool | None:
    """Whether every one of `answers` is yes, None as in `any_of`."""
    held: bool | None = True
    for answer in answers:
        if answer is None:
            held = None
        elif not answer:
            return False
    return held


def not_so(answer: bool | None) -> bool | None:
    return None if answer is None else not answer


def _either(sets) -> Ranges:
    """The integers in any of `sets`."""
    ranges = sorted((r for one in sets for r in one), key=lambda r: (r[0] is not None, r[0] or 0))
    found: list[Bounds] = []
    for low, high in ranges:
        if found and (found[-1][1] is None or low is None or low <= found[-1][1] + 1):
            start, stop = found[-1]
            found[-1] = (start, None if stop is None or high is None else max(stop, high))
        else:
            found.append((low, high))
    return tuple(found)


def _both(a: Ranges, b: Ranges) -> Ranges:
    """The integers in `a` and in `b`."""
    found: list[Bounds] = []
    i = j = 0
    while i < len(a) and j < len(b):
        (a_low, a_high), (b_low, b_high) = a[i], b[j]
        low = b_low if a_low is None else a_low if b_low is None else max(a_low, b_low)
        high = b_high if a_high is None else a_high if b_high is None else min(a_high, b_high)
        if low is None or high is None or low <= high:
            found.append((low, high))
        if a_high is not None and (b_high is None or a_high < b_high):
            i += 1
        else:
            j += 1
    return tuple(found)


def _all(sets) -> Ranges:
    """The integers in all of `sets`, half of them and the other half: one after another, a set of many ranges would
    be gone through for each of the others."""
    sets = tuple(sets)
    if len(sets) < 2:
        return sets[0] if sets else EVERY
    half = len(sets) // 2
    return _both(_all(sets[:half]), _all(sets[half:]))


def _hull(ranges: Ranges) -> Bounds:
    """The smallest range holding all of `ranges`: for the empty set 1..0, which holds nothing."""
    return (ranges[0][0], ranges[-1][1]) if ranges else (1, 0)


def _held(bounds: Bounds) -> Ranges:
    """The integers a pair of bounds holds."""
    low, high = bounds
    return () if low is not None and high is not None and low > high else (bounds,)


def _without(a: Ranges, b: Ranges) -> Ranges:
    """The integers in `a` and not in `b`."""
    gaps: list[Bounds] = []
    low: int | None = None
    for start, stop in b:
        if start is not None:
            gaps.append((low, start - 1))
        if stop is None:
            return _both(a, tuple(gaps))
        low = stop + 1
    return _both(a, (*gaps, (low, None)))


@dataclass(frozen=True)
class ValueReference:
    """A value written by NAME in a constraint: X.680 §51 lets every `Value` be a DefinedValue.

    `INTEGER (0..ub)` and `SEQUENCE (SIZE (1..maxNrofCells)) OF ...` are how real modules are
    written -- PKIX names its upper bounds, 3GPP its maxima -- and the parser cannot know what
    `ub` is: a value assigned later in the module, one imported from another, or a dummy of a
    parameterized assignment that only an instantiation binds (X.683 §9.7). So it records the
    name, and the front end resolves it before the constraint is attached.

    The parser used to treat a named endpoint as unrepresentable and DROP the constraint. That
    was harmless for BER/DER, which encode a value the same way whatever constrains it, and
    wrong for PER and OER, which choose the encoding from the constraint: `INTEGER (0..ub)`
    with `ub INTEGER ::= 255` encoded 200 as `0200c8` where every conforming encoder writes
    `c8`. A constraint that still carries a reference is refused (`require_satisfiable`), so
    an unresolved name is a refusal and never a different encoding.

    It may be a value taken from an information object, `object.&field` (X.681 15), whose text is
    then the name.
    """

    name: str
    #: As `Unmodelled.scope`, for a name that is text a reader has to read.
    scope: object = field(default=None, compare=False, repr=False)

    def __str__(self) -> str:
        return self.name


def _kept(method):
    """`method` of a constraint worked out once: what a constraint leaves a value is asked of it wherever it is a part, as
    it is of each that is written after it (X.680 50.11), and for each type that has it."""
    name = f"_{method.__name__}"

    @wraps(method)
    def told(self):
        if name not in self.__dict__:
            self.__dict__[name] = method(self)
        return self.__dict__[name]

    return told


class Constraint:
    """Base of the constraint model. Subclasses describe a set of permitted values."""

    def values(self) -> Ranges:
        """The integers this constraint leaves a value, by what OER sees of it."""
        return EVERY

    def sizes(self) -> Ranges:
        """The lengths this constraint leaves a value, by what OER sees of it."""
        return EVERY

    def value_bounds(self) -> Bounds:
        """The (lower, upper) integer bounds this constraint imposes on a value."""
        return _hull(self.values())

    def size_bounds(self) -> Bounds:
        """The (lower, upper) bounds this constraint imposes on a value's SIZE."""
        return _hull(self.sizes())

    def characters(self) -> Ranges | None:
        """The code points of the permitted characters, or None when the constraint does not restrict them."""
        return None

    def alphabet(self) -> frozenset[str] | None:
        """The permitted characters, one by one, or None when the constraint does not restrict them."""
        return _spelled_out(self.characters())

    @property
    def look_ups(self) -> int:
        """How many times something is looked up at most to say whether one value is permitted, or one character: once for
        all the single values and the ranges of a union, and as often for each of the other parts it has, or that an
        intersection or an exclusion has."""
        return 1

    @cached_property
    def _letters(self) -> "_AnyCharacter":
        return _AnyCharacter((self,))

    @cached_property
    def _told(self) -> bool:
        return _characters_told(self)

    @cached_property
    def _seen(self) -> "RealSeen":
        return _real_seen(self) or _ANY_REAL

    @cached_property
    def bases(self) -> frozenset[int]:
        """The bases a number of a REAL under this constraint may have, by its value set (`real_bases`)."""
        return _bases_of(self)

    def permits(self, value) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass(frozen=True)
class TypeReference(Constraint):
    """§51.3 a ContainedSubtype: `INTEGER (Small ^ 0..3)`, `(INCLUDES Small)`, or a type written in
    place, `GeneralString (IA5String)`, whose text is then the name.

    The element is every value of the named type, which only the front end can look up; it
    is replaced by that type's own constraint before the constraint is attached, and refused
    if it survives (`require_satisfiable`), for the same reason a `ValueReference` is: the
    parser used to drop the whole constraint, and under PER that changed the octets."""

    name: str
    #: As `Unmodelled.scope`.
    scope: object = field(default=None, compare=False, repr=False)

    def values(self) -> Ranges:  # pragma: no cover - never attached unresolved
        raise Asn1Error(f"contained subtype {self.name!a} was never resolved")

    def sizes(self) -> Ranges:  # pragma: no cover - never attached unresolved
        raise Asn1Error(f"contained subtype {self.name!a} was never resolved")

    def permits(self, value) -> bool:  # pragma: no cover - never attached unresolved
        raise Asn1Error(f"contained subtype {self.name!a} was never resolved")

    def __str__(self) -> str:
        # §51.3.1: of the null type the word is written, for `(NULL)` is the single value.
        return f"({'INCLUDES ' if self.name.split(' ')[0] == 'NULL' else ''}{self.name})"


@dataclass(frozen=True)
class SingleValue(Constraint):
    """§51.2 `(3)` — exactly one value."""

    value: object

    def values(self) -> Ranges:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            return EVERY
        return ((self.value, self.value),)

    def permits(self, value) -> bool:
        if isinstance(value, (float, Decimal)) and isinstance(self.value, (float, Decimal)):
            return real_key(value) == real_key(self.value)  # -0 is not 0, and 1 has two bases
        return value == self.value

    def __str__(self) -> str:
        return f"({_render(self.value)})"


@dataclass(frozen=True)
class ValueRange(Constraint):
    """§51.4 `(0..255)`, `(0<..255)`, `(MIN..MAX)`.

    `None` is MIN/MAX — an unspecified endpoint, which §51.4.4 says extends as far as the
    parent type allows. The `*_open` flags are the `<` of §51.4.3: `(0<..255)` excludes 0.
    They are normalized away by `values`, because for an integer an open endpoint is
    just the adjacent closed one, and the encoding only ever sees the closed form.

    `(MIN..MAX)` stands on a type of any kind for every value of it: a contained subtype that has no
    constraint of its own.

    A REAL's range ends at REAL values and is in the order of §51.4.2's NOTE (`real_order`). No
    encoding sees one (X.691 10.3.14, X.696 8.2.2 l)).
    """

    lower: int | None = None
    upper: int | None = None
    lower_open: bool = False
    upper_open: bool = False

    def values(self) -> Ranges:
        if any(isinstance(end, (float, Decimal)) for end in (self.lower, self.upper)):
            return EVERY
        low = None if self.lower is None else self.lower + (1 if self.lower_open else 0)
        high = None if self.upper is None else self.upper - (1 if self.upper_open else 0)
        return ((low, high),) if low is None or high is None or low <= high else ()

    def permits(self, value) -> bool:
        if self == ValueRange():
            return True
        if isinstance(value, (float, Decimal)):
            low, high = self._places
            return low <= _place(value) <= high
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        return any(_within(bounds, value) for bounds in self.values())

    @cached_property
    def _places(self) -> tuple:
        return _real_ends((self,))

    def __str__(self) -> str:
        low = "MIN" if self.lower is None else _render(self.lower)
        high = "MAX" if self.upper is None else _render(self.upper)
        return f"({low}{'<' if self.lower_open else ''}..{'<' if self.upper_open else ''}{high})"


@dataclass(frozen=True)
class Size(Constraint):
    """§51.5 `SIZE (1..64)` — a constraint on the value's length, not its value.

    §51.5.2 limits it to bit string, octet string, character string, SET OF and
    SEQUENCE OF types, which is why it reports through `sizes` and leaves
    `values` unconstrained: a SIZE says nothing about what the elements are.
    """

    inner: Constraint

    def sizes(self) -> Ranges:
        return self.inner.values()

    def permits(self, value) -> bool:
        size = size_of(value)
        return size is not None and self.inner.permits(size)

    @property
    def look_ups(self) -> int:
        return self.inner.look_ups

    @cached_property
    def _has_characters(self) -> bool:
        """Whether one of the sizes is that of a string with a character."""
        return any(most is None or most > 0 for _least, most in _integers(self.inner, False))

    def __str__(self) -> str:
        return f"(SIZE {self.inner})"


@dataclass(frozen=True)
class PermittedAlphabet(Constraint):
    """§51.7 `FROM ("0".."9")` — the sub-alphabet a string may draw from."""

    inner: Constraint

    def value_bounds(self) -> Bounds:
        return UNBOUNDED

    @_kept
    def characters(self) -> Ranges | None:
        return _characters_of(self.inner)

    def permits(self, value) -> bool:
        return isinstance(value, str) and all(
            character_admitted(self.inner, ch) is not False for ch in set(value)
        )

    @property
    def look_ups(self) -> int:
        return self.inner.look_ups

    def __str__(self) -> str:
        return f"(FROM {self.inner})"


@dataclass(frozen=True)
class Union(Constraint):
    """§49.6 `A | B` — the union of two element sets.

    The effective bounds of a union are the SMALLEST RANGE THAT INCLUDES BOTH (X.696
    §8.2.7's "least permitted value" / "greatest permitted value"), not the union of the
    two ranges: an encoding is a single field width, so `(0..3 | 100..103)` is encoded as
    `0..103`. The hole is kept until the bounds are taken: `(0..3 | 100..103) ^ 50..200` is
    `100..103`, not `50..103`.
    """

    parts: tuple[Constraint, ...]

    @_kept
    def values(self) -> Ranges:
        return _either(part.values() for part in self.parts)

    @_kept
    def sizes(self) -> Ranges:
        return _either(part.sizes() for part in self.parts)

    @_kept
    def characters(self) -> Ranges | None:
        found = [part.characters() for part in self.parts]
        return None if any(item is None for item in found) else _either(found)

    def permits(self, value) -> bool:
        return self._any.permits(value)

    @cached_property
    def _any(self) -> _AnyOf:
        return _AnyOf(self.parts)

    @property
    def look_ups(self) -> int:
        return self._any.look_ups

    def __str__(self) -> str:
        return "(" + " | ".join(_inner(p, (Union, Extensible)) for p in self.parts) + ")"


class _AnyOf:
    """Whether any of some constraints permits a value: which looks the value up among the single values and the ranges,
    whatever union or column of objects they are in, and asks only what is left, `others`. Each of n values a constraint
    names was asked of each of the m its parent has."""

    def __init__(self, parts):
        #: The single values, those that are no REALs among them, the keys of those that are, and those not to be
        #: looked up, with parts.
        self._listed, self._plain, self._reals, self._unlisted = set(), set(), set(), []
        self._ranges, self.others, self._every = [], [], False
        waiting = list(reversed(parts))
        while waiting:
            part = waiting.pop()
            if isinstance(part, Union):
                waiting.extend(reversed(part.parts))
            elif isinstance(part, FromObjects) and not part.extensible:
                waiting.extend(
                    cell if isinstance(cell, Constraint) else SingleValue(cell)
                    for cell in reversed(part.column)
                )
            elif isinstance(part, (Extensible, FromObjects)):
                self._every = True  # by `Extensible.permits`; or there may be more objects
            elif isinstance(part, ValueRange):
                self._ranges.append(part)
            elif not isinstance(part, SingleValue):
                self.others.append(part)
            elif not _has_hash(part.value):
                self._unlisted.append(part)
            else:
                self._listed.add(part.value)
                if isinstance(part.value, (float, Decimal)):
                    self._reals.add(real_key(part.value))
                else:
                    self._plain.add(part.value)
        self._every = self._every or ValueRange() in self._ranges
        #: `Constraint.look_ups` of the union of them.
        self.look_ups = 1 + sum(part.look_ups for part in self.others)

    def permits(self, value) -> bool:
        if self._every:
            return True
        if isinstance(value, (float, Decimal)):
            found = real_key(value) in self._reals or value in self._plain
            found = found or _in_one_of(self._real_spans, _place(value))
        else:
            found = _has_hash(value) and value in self._listed
            if not found and isinstance(value, int) and not isinstance(value, bool):
                found = _in_one_of(self._spans, value)
        return found or any(part.permits(value) for part in (*self._unlisted, *self.others))

    @cached_property
    def _spans(self) -> tuple[list, list]:
        return _in_order(
            (-math.inf if low is None else low, math.inf if high is None else high)
            for part in self._ranges
            for low, high in part.values()
        )

    @cached_property
    def _real_spans(self) -> tuple[list, list]:
        return _in_order(_real_ends((part,)) for part in self._ranges)


class _AnyCharacter:
    """`character_admitted` of any of some elements: which looks the character up among those that they write, and asks
    only what is left."""

    def __init__(self, parts):
        spans, self._others = [], []
        waiting = list(reversed(parts))
        while waiting:
            part = waiting.pop()
            if isinstance(part, Union):
                waiting.extend(reversed(part.parts))
            elif isinstance(part, Extensible):
                waiting.extend(one for one in (part.additions, part.root) if one is not None)
            elif isinstance(part, PermittedAlphabet):  # what a contained subtype has
                waiting.append(part.inner)
            elif isinstance(part, SingleValue):
                if isinstance(part.value, str):
                    spans.extend((ord(ch), ord(ch)) for ch in set(part.value))
            elif not isinstance(part, ValueRange):
                self._others.append(part)
            elif part.lower is None and part.upper is None:  # every value of the parent type
                spans.append((0, math.inf))
            elif all(isinstance(end, str) and len(end) == 1 for end in (part.lower, part.upper)):
                spans.append((ord(part.lower) + part.lower_open, ord(part.upper) - part.upper_open))
        self._spans = _in_order(spans)

    def admitted(self, ch: str) -> bool | None:
        if _in_one_of(self._spans, ord(ch)):
            return True
        return any_of(character_admitted(part, ch) for part in self._others)


def _has_hash(value) -> bool:
    """Whether `value` can be looked up: a value with parts is a list or a dict, or holds one."""
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _in_order(spans) -> tuple[list, list]:
    """Closed ranges as the lists of their lower and of their upper ends, ascending, those that meet made one. Nothing is
    found in one that ends before it begins."""
    lows, highs = [], []
    for low, high in sorted(spans):
        if highs and low <= highs[-1]:
            highs[-1] = max(highs[-1], high)
        else:
            lows.append(low)
            highs.append(high)
    return lows, highs


def _in_one_of(spans: tuple[list, list], place) -> bool:
    lows, highs = spans
    at = bisect_right(lows, place)
    return at > 0 and place <= highs[at - 1]


@dataclass(frozen=True)
class Intersection(Constraint):
    """§49.7 `A ^ B` — the values both sides hold."""

    parts: tuple[Constraint, ...]

    @_kept
    def values(self) -> Ranges:
        return _all(part.values() for part in self.parts)

    @_kept
    def sizes(self) -> Ranges:
        return _all(part.sizes() for part in self.parts)

    @_kept
    def characters(self) -> Ranges | None:
        found = [item for item in (part.characters() for part in self.parts) if item is not None]
        return _all(found) if found else None

    def permits(self, value) -> bool:
        return all(part.permits(value) for part in self.parts)

    @cached_property
    def look_ups(self) -> int:
        return sum(part.look_ups for part in self.parts)

    def __str__(self) -> str:
        return (
            "(" + " ^ ".join(_inner(p, (Union, Intersection, Extensible)) for p in self.parts) + ")"
        )


@dataclass(frozen=True)
class Extensible(Constraint):
    """§49.4 `(0..255, ...)` — a constraint with an extension marker — and `(0..7, ..., 8..255)`,
    the same with the AdditionalElementSetSpec after the marker.

    This is the one that changes an encoding by *removing* information. X.696 §8.2.2 g)
    makes an extensible subtype constraint **not OER-visible**: the marker says the value
    set may grow in a later version, so an encoder that sized the field from today's
    bounds would emit octets a future peer cannot read. The type therefore encodes as if
    unbounded, and `values`/`sizes`, which this class leaves alone, say so.

    `root` is kept because it is still the value set a *verifier* should check today —
    only the ENCODER has to ignore it — and `additions` for the same reason: this version's
    value set is the root and the additions together (`known`). No encoder reads the
    additions: PER encodes a value of them exactly as one beyond them, as an extension against
    no bounds (X.691 §13.1), and OER, BER/DER, XER and JER read neither half. The codecs keep
    the RELAY posture (`permits`, docs/BCIR_LANGREF.md §17.3).
    """

    root: Constraint
    #: The AdditionalElementSetSpec (X.680 §49.4), or None when the marker has none. The
    #: parser used to drop it, so `(0..7, ..., 8..255)` and `(0..7, ...)` were one constraint
    #: to the model, its printer and every structural key built from it.
    additions: Constraint | None = None

    def permits(self, value) -> bool:
        # The relay posture (docs/BCIR_LANGREF.md §17.3): an extensible constraint admits its
        # root, its additions and anything a later version adds, so an encoder cannot refuse
        # a value on the strength of this version's sets -- a relay re-encodes values it
        # decoded from a newer peer.
        return True

    def known(self, value) -> bool:
        """Whether `value` is in this version's value set, the root and the additions together:
        the question a verifier asks of a value, and one no encoder does (`permits`)."""
        return self.root.permits(value) or (
            self.additions is not None and self.additions.permits(value)
        )

    def __str__(self) -> str:
        root = _inner(self.root, (Extensible,))
        if self.additions is None:
            return f"({root}, ...)"
        return f"({root}, ..., {_inner(self.additions, (Extensible,))})"


@dataclass(frozen=True)
class Except(Constraint):
    """§50.8 `A EXCEPT B`, and `ALL EXCEPT B` where `base` is None.

    Every encoding rule reads it as `A`, as if nothing stood after it (X.691 10.3.21), so
    `INTEGER (0..255 EXCEPT 128)` is eight bits, whichever side of a protocol wrote it. The parser
    used to call the whole constraint unrepresentable and leave the type unconstrained, which no
    conforming peer reads. The value set is `A` without `B`, which `permits` answers wherever the
    model evaluates `B`."""

    base: Constraint | None
    excluded: Constraint

    def values(self) -> Ranges:
        return EVERY if self.base is None else self.base.values()

    def sizes(self) -> Ranges:
        return EVERY if self.base is None else self.base.sizes()

    def characters(self) -> Ranges | None:
        return None if self.base is None else self.base.characters()

    def permits(self, value) -> bool:
        if self.base is not None and not self.base.permits(value):
            return False
        return self._left_out is None or not self._left_out.permits(value)

    @cached_property
    def _left_out(self) -> Constraint | None:
        """What is excluded, None where the model does not evaluate it."""
        excluded = without_extension(self.excluded)
        return excluded if is_modelled(excluded) else None

    @cached_property
    def look_ups(self) -> int:
        return sum(part.look_ups for part in (self.base, self._left_out) if part is not None)

    def __str__(self) -> str:
        base = "ALL" if self.base is None else _element(self.base)
        return f"({base} EXCEPT {_element(self.excluded)})"


class Unevaluated(Constraint):
    """A subtype element whose value set nothing here evaluates: it bounds nothing and admits every value.

    What it is kept for is what it does to its neighbours. In X.691's terms it is not PER-visible,
    so a union with one is not visible at all, an intersection is its other parts, `(V, ..., I)` is
    not visible (10.3.21, B.2.2.10), and applied after an extensible constraint it removes that one's
    extensibility (10.3.20) -- all of which the parser lost by dropping it."""

    def permits(self, value) -> bool:
        return True


@dataclass(frozen=True)
class Unmodelled(Unevaluated):
    """An element that no part of the model reads, as its normalized text: `PATTERN "a*"`, `SETTINGS
    "..."`, a range of times. The parser gives one for each element that only the type constrained can
    read, `WITH COMPONENTS { ... }` and `{1, 2}` too, and the front end what it says of that type."""

    text: str
    #: What the dummies of the parameterized assignment that wrote `text` stand for (X.683 9.7), for a
    #: reader of it; None outside one.
    scope: object = field(default=None, compare=False, repr=False)
    #: Whether it is an inner type constraint with a contents, table or user-defined constraint in it, at
    #: any depth (§51.8.3).
    general: bool = field(default=False, compare=False, repr=False)
    #: Whether one of those is a contents or a table constraint, which a model reads.
    read: bool = field(default=False, compare=False, repr=False)

    def __str__(self) -> str:
        return f"({self.text})"


@dataclass(frozen=True)
class OfType(Unevaluated):
    """§51.6's type constraint on an open type: the values of `type`, whose encodings its octets are. `called`
    says which type that is, by the notation for it: two constraints are one where it is one. `name` is what the
    text of the constraint has for it, which is not the type's own: that says how far the type was built."""

    type: object = field(default=None, compare=False)
    called: str = ""
    name: str = field(default="", compare=False)
    #: The type reference that the type is written as, its tags aside, "" for any other: the name of a value of it in
    #: XER (X.681 §14.12). None where no notation says.
    reference: str | None = field(default=None, compare=False)
    #: How it is written, as `schema.Component.notation` has it.
    notation: tuple | None = field(default=None, compare=False)

    def __str__(self) -> str:
        return f"({self.name})"


@dataclass(frozen=True)
class Containing(OfType):
    """X.682 11's contents constraint as part of an inner type constraint: the strings that are an encoding
    of a value of `type`, by the rules `encoded_by` names. None is any type, and the rules in use."""

    encoded_by: tuple | None = None

    def __str__(self) -> str:
        parts = [] if self.type is None else [f"CONTAINING {self.name}"]
        parts += [] if self.encoded_by is None else [f"ENCODED BY {_render(self.encoded_by)}"]
        return f"({' '.join(parts)})"


@dataclass(frozen=True)
class WithComponent(Unevaluated):
    """§51.8.4's inner type constraint on a SEQUENCE OF or a SET OF, `WITH COMPONENT (...)`: the values
    every element of which meets `inner`; None is a user-defined constraint, which no model reads."""

    inner: Constraint | None = None

    def complete(self, inner: Constraint | None) -> None:
        """What constrains the elements, read once their type is there to read it on."""
        object.__setattr__(self, "inner", inner)

    def __str__(self) -> str:
        return f"(WITH COMPONENT {self.inner or '(CONSTRAINED BY {})'})"


@dataclass(frozen=True)
class WithComponents(Unevaluated):
    """§51.8.5's inner type constraint on a SEQUENCE, a SET or a CHOICE, `WITH COMPONENTS { ..., a (0..5)
    PRESENT, b ABSENT }`.

    `components` is what the list names, in its order, each with the constraint on its value and its
    presence word, or None, and `partial` whether the list begins with `...`. One that does not says
    of each it leaves out that it is absent, and of an OPTIONAL one it names without a word that it is
    there (§51.8.7, §51.8.10.3): which those are is the type's to tell."""

    components: tuple[tuple[str, Constraint | None, str | None], ...] = ()
    partial: bool = False

    def complete(self, at: int, inner: Constraint | None) -> None:
        """What constrains the component listed `at`, read once its type is there to read it on."""
        (name, _none, word), held = self.components[at], list(self.components)
        held[at] = (name, inner, word)
        object.__setattr__(self, "components", tuple(held))

    def __str__(self) -> str:
        parts = ["..."] if self.partial else []
        parts += [" ".join(str(part) for part in each if part) for each in self.components]
        return f"(WITH COMPONENTS {{{', '.join(parts)}}})"


def parts_of(constraint: Constraint | None) -> tuple:
    """What `constraint` is made of, in the order written; None in place of what is not there."""
    if isinstance(constraint, (Union, Intersection)):
        return constraint.parts
    if isinstance(constraint, Extensible):
        return (constraint.root, constraint.additions)
    if isinstance(constraint, Except):
        return (constraint.base, constraint.excluded)
    if isinstance(constraint, (Size, PermittedAlphabet, WithComponent)):
        return (constraint.inner,)
    if isinstance(constraint, WithComponents):
        return tuple(inner for _name, inner, _word in constraint.components)
    return ()


def elements(constraint: Constraint | None):
    """Every element of `constraint`, at any depth, each before those it is made of, in the order written, and as often as
    it is written out: the inner type constraint of a type is one with that of each type which contains it, twice in
    `WITH COMPONENTS {a (T), b (T)}`, and a front end that reads such a constraint bounds how much it stands for."""
    waiting = [constraint]
    while waiting:
        one = waiting.pop()
        if one is not None:
            yield one
            waiting.extend(reversed(parts_of(one)))


def types_in(constraint: Constraint | None) -> tuple:
    """The types whose values the elements of `constraint` hold, by type constraints and contents constraints."""
    held = (one.type for one in elements(constraint) if isinstance(one, OfType))
    return tuple(kind for kind in held if kind)


def type_of_all(constraint: Constraint | None, one_type) -> tuple[tuple, ...]:
    """The type of which a type constraint says that every value of an open type under `constraint` is (X.680 51.6), as it
    is there each time, with the type reference that it is and how it is written: one type, as `one_type` tells of two. Or
    (): where nothing says that, where they are of several types, and behind an extension marker, where a later version
    may have another."""
    if isinstance(constraint, OfType):
        return ((constraint.type, constraint.reference, constraint.notation),)
    if isinstance(constraint, Except):
        return type_of_all(constraint.base, one_type)
    if not isinstance(constraint, (Union, Intersection)):
        return ()
    said = [type_of_all(part, one_type) for part in constraint.parts]
    if isinstance(constraint, Union) and not all(said):
        return ()
    ways = {(id(of), *called): (of, *called) for each in said for of, *called in each}
    first, *others = ways.values() if ways else ((None,),)
    return tuple(ways.values()) if all(one_type(other[0], first[0]) for other in others) else ()


@dataclass(frozen=True)
class FromObjects(Unmodelled):
    """The values the objects of a set give one field, `INTEGER (Set.&id)`, or what one object's value
    set field holds (X.681 15.7, 15.8). It is the field's type under a table constraint, which no
    encoding sees (X.691 10.3.4, 10.3.6), so to every encoding rule it is an element it does not
    evaluate. A checker does: `column` is every value, or value set as its `Constraint`, that a row
    of the set's associated table has there, and a set that is `extensible` may gain more."""

    column: tuple = ()
    extensible: bool = False

    def permits(self, value) -> bool:
        return self.extensible or self._any.permits(value)

    @cached_property
    def _any(self) -> _AnyOf:
        return _AnyOf((self,))

    @property
    def look_ups(self) -> int:
        return self._any.look_ups


def cell_admits(cell, value) -> bool:
    """Whether a cell of an associated table is `value`, or the value set that holds it."""
    if isinstance(cell, Constraint):
        return cell.permits(value)
    return SingleValue(cell).permits(value) if isinstance(cell, (float, Decimal)) else cell == value


def size_of(value) -> int | None:
    """What a SIZE counts of `value`: its characters, octets, bits or items. None where it has no size."""
    if isinstance(value, BitString):
        return value.bit_length
    if isinstance(value, (str, bytes, bytearray, list, tuple)):
        return len(value)
    return None


def is_modelled(constraint: Constraint | None) -> bool:
    """Whether every element of `constraint` is one this model evaluates."""
    if isinstance(constraint, Unevaluated):
        return False
    if isinstance(constraint, Size):
        return is_modelled(constraint.inner)
    if isinstance(constraint, PermittedAlphabet):
        return is_modelled(constraint.inner) and _characters_told(constraint.inner)
    if isinstance(constraint, (Union, Intersection)):
        return all(is_modelled(part) for part in constraint.parts)
    if isinstance(constraint, Extensible):
        return is_modelled(constraint.root) and is_modelled(constraint.additions)
    if isinstance(constraint, Except):
        return is_modelled(constraint.base) and is_modelled(constraint.excluded)
    return True


def character_admitted(inner, ch: str) -> bool | None:
    """Whether a FROM of `inner` leaves a string the character `ch`, None where that turns on what is not
    evaluated. Its element set is written in the parent string's notation, and its characters are those of
    the strings that are left (X.680 51.7), so a single value names a SET OF characters (`FROM ("ABC")`) and
    a range runs between two one-character strings (`FROM ("A".."Z")`).

    Excluding "Q" from "A".."Z" takes the Q away, and from "QR" takes nothing: "QR" still has it. So what an
    intersection or an exclusion leaves is told by its characters only where `_characters_told` says so."""
    if isinstance(inner, Intersection):
        left = all_of(character_admitted(part, ch) for part in inner.parts)
        return None if left and not inner._told else left
    if isinstance(inner, Except):
        base = inner.base is None or character_admitted(inner.base, ch)
        excluded = character_admitted(inner.excluded, ch)
        if excluded and not inner._told:
            excluded = None
        return all_of((base, not_so(excluded)))
    if isinstance(inner, Size):
        return inner._has_characters
    if isinstance(inner, (SingleValue, ValueRange, Union, Extensible, PermittedAlphabet)):
        return inner._letters.admitted(ch)
    return None


def _characters_told(inner) -> bool:
    """Whether `character_admitted` has an answer for each character. It has one of an intersection where
    every part holds the string of one character that it holds a longer one with, and of an exclusion
    where every string on both of its sides has one."""
    if isinstance(inner, Except):
        return _one_character(inner.base) and _one_character(inner.excluded)
    if isinstance(inner, Intersection):
        return all(_one_character(part) or _by_characters(part) for part in inner.parts)
    if isinstance(inner, Union):
        return all(_characters_told(part) for part in inner.parts)
    if isinstance(inner, Extensible):
        return _characters_told(inner.root) and _characters_told(inner.additions)
    return not isinstance(inner, PermittedAlphabet) or _characters_told(inner.inner)


def _by_characters(part) -> bool:
    """Whether a part of an intersection holds each of its characters as a string too: no string or union
    that is longer, and a SIZE where it has the size 1."""
    if isinstance(part, Size):
        return bool(_both(_integers(part.inner, False), ((1, 1),)))
    return not isinstance(part, (SingleValue, Union)) and _characters_told(part)


def _one_character(inner) -> bool:
    """Whether every string `inner` writes has one character, so its strings are its characters."""
    if isinstance(inner, SingleValue):
        return isinstance(inner.value, str) and len(inner.value) == 1
    if isinstance(inner, (Union, Intersection)):
        return all(_one_character(part) for part in inner.parts)
    if isinstance(inner, Except):
        return _characters_told(inner)
    return isinstance(inner, ValueRange) and isinstance(inner.lower, str)


@dataclass(frozen=True)
class RealComponents(Constraint):
    """§51.8's inner type constraint on REAL, `WITH COMPONENTS { mantissa (a..b), base (2), exponent
    (c..d) }`, read through REAL's associated type (X.680 §21.5): three INTEGERs, of which the base is
    2 or 10.

    `components` is what the list names, in its order, each with its constraint or None, and
    `partial` whether the list begins with `...`. That changes nothing: what it takes away is that
    a component the list leaves out is absent (§51.8.7), and none of the three can be.

    A REAL's abstract value is the number, not its spelling (§21.3): `{1, 2, 0}` and `{2, 2, -1}`
    are one value. So the constraint admits a value when SOME spelling M x B^E meets every
    component's constraint. Zero, minus zero, the infinities and NOT-A-NUMBER have no spelling, M
    being non-zero, so a component list never holds one: they are added by set arithmetic, `0 |
    WITH COMPONENTS { ... }` (§21.5 NOTE 2)."""

    components: tuple[tuple[str, Constraint | None], ...] = ()
    partial: bool = False

    def of(self, name: str) -> Constraint | None:
        """What constrains component `name`, or None."""
        return dict(self.components).get(name)

    def permits(self, value) -> bool:
        return self._holds(value, later=True)

    def known(self, value) -> bool:
        """Whether `value` is in this version's value set (`Extensible.known`)."""
        return self._holds(value, later=False)

    def spellings(self, later: bool = False) -> tuple[Ranges, tuple[int, ...], Ranges]:
        """The mantissas, the bases and the exponents of this version's spellings, or of a `later`
        one's too."""
        mantissas, bases, exponents = (_integers(self.of(name), later) for name in REAL_COMPONENTS)
        return _without(mantissas, ((0, 0),)), _bases(bases), exponents

    def _holds(self, value, later: bool) -> bool:
        return _spelled_within(value, *self.spellings(later))

    def __str__(self) -> str:
        parts = ["..."] if self.partial else []
        parts += [name if held is None else f"{name} {held}" for name, held in self.components]
        return f"(WITH COMPONENTS {{{', '.join(parts)}}})"


def _place(value, side: int = 0) -> tuple:
    """Where `value` is among the REALs, or just above (1) or below (-1) it. Beside a number is no
    next one; beside zero, minus zero, an infinity or NOT-A-NUMBER is the value next in the order of
    X.680 51.4.2, or the first or last of the numbers there."""
    rank, exact = real_order(value)
    if side and rank not in (1, 4):
        rank += side
        exact = Decimal("-Infinity" if side > 0 else "Infinity") if rank in (1, 4) else Decimal(0)
        side = 0
    return rank, exact, side


#: The places of MINUS-INFINITY, the least REAL value, and NOT-A-NUMBER, the greatest.
_ALL_REALS = ((0, Decimal(0), 0), (6, Decimal(0), 0))


def _real_ends(ranges) -> tuple:
    """The places between which every one of `ranges` holds a REAL: none, if the first is above the
    second."""
    low, high = _ALL_REALS
    for one in ranges:
        if isinstance(one.lower, (int, float, Decimal)):
            low = max(low, _place(one.lower, 1 if one.lower_open else 0))
        if isinstance(one.upper, (int, float, Decimal)):
            high = min(high, _place(one.upper, -1 if one.upper_open else 0))
    return low, high


#: The components of REAL's associated type, in order (X.680 §21.5).
REAL_COMPONENTS = ("mantissa", "base", "exponent")


def _integers(constraint: Constraint | None, later: bool) -> Ranges:
    """The integers an INTEGER's constraint holds, exactly: `Constraint.values` answers what an
    encoding sees, which an EXCEPT does not move. An extension marker holds everything a `later`
    version may add, else this version's root and additions."""
    if constraint is None:
        return EVERY
    if isinstance(constraint, Union):
        return _either(_integers(part, later) for part in constraint.parts)
    if isinstance(constraint, Intersection):
        return _all(_integers(part, later) for part in constraint.parts)
    if isinstance(constraint, Except):
        return _without(_integers(constraint.base, later), _integers(constraint.excluded, later))
    if isinstance(constraint, Extensible):
        if later:
            return EVERY
        held = [part for part in (constraint.root, constraint.additions) if part is not None]
        return _either(_integers(part, later) for part in held)
    return constraint.values()


def _bases(held: Ranges) -> tuple[int, ...]:
    """Which of REAL's two bases are among the integers of `held`."""
    return tuple(base for base in (2, 10) if any(_within(part, base) for part in held))


def _spelled_within(value, mantissas: Ranges, bases: tuple[int, ...], exponents: Ranges) -> bool:
    """Whether REAL `value` is M x B^E for some M, B and E of the three sets.

    A number other than zero is M0 x B^E0 with M0 no multiple of B in exactly one way, and every
    other spelling is M0 x B^k, E0 - k for some k >= 0. One range of mantissas and one of
    exponents each leave k a range. The arithmetic is on the size of the bounds and never on that
    of the value, whose exponent may have 17 digits."""
    if "*" not in real_key(value):
        return False  # zero, minus zero, an infinity or NOT-A-NUMBER
    if isinstance(value, Decimal):
        base = 10
        negative, digits, exponent = base10_parts(value)
        widest = max((abs(end) for held in mantissas for end in held if end is not None), default=0)
        # Of a mantissa with more digits than any bound, that it is past them all is enough.
        least = int(digits) if len(digits) <= len(integer_text(widest)) else widest + 1
    else:
        base = 2
        negative, least, exponent = base2_parts(value)
    if base not in bases:
        return False
    for low, high in mantissas:
        if negative:
            low, high = (None if high is None else -high), (None if low is None else -low)
        if high is not None and high < least:
            continue
        first = 0 if low is None or low <= least else _power(base, -(-low // least), up=True)
        last = None if high is None else _power(base, high // least, up=False)
        for bottom, top in exponents:
            start = first if top is None else max(first, exponent - top)
            stop = last if bottom is None else _least(last, exponent - bottom)
            if stop is None or start <= stop:
                return True
    return False


def _least(a: int | None, b: int) -> int:
    return b if a is None else min(a, b)


def _power(base: int, bound: int, up: bool) -> int:
    """For `bound` >= 1, the least k with base^k >= bound (`up`), or the greatest with base^k <=
    bound."""
    if base == 2:
        return (bound - 1).bit_length() if up else bound.bit_length() - 1
    k = len(integer_text(bound)) - 1  # 10^k <= bound < 10^(k + 1)
    return k + 1 if up and bound != 10**k else k


def _within(bounds: Bounds, n: int) -> bool:
    low, high = bounds
    return (low is None or n >= low) and (high is None or n <= high)


@dataclass(frozen=True)
class RealSeen:
    """What an encoding sees of a REAL's constraint (X.696 8.2.1 b) and e), 12.1): the effective
    value constraints of the mantissa, the base and the exponent, whether a number other than zero
    is in the type at all, and which of zero, minus zero, the infinities and NOT-A-NUMBER are, by
    `real_key`. `listed` says that an inner type constraint, and not only a value, is behind it."""

    mantissa: Bounds = UNBOUNDED
    base: Bounds = (2, 10)
    exponent: Bounds = UNBOUNDED
    numbers: bool = True
    specials: frozenset[str] = frozenset(("0", "-0", "inf", "-inf", "nan"))
    listed: bool = False

    def holds(self, value) -> bool:
        key = real_key(value)
        if "*" not in key:
            return key in self.specials
        return self.numbers and _spelled_within(
            value, _held(self.mantissa), _bases(_held(self.base)), _held(self.exponent)
        )


#: What an encoding sees of a REAL that nothing it sees constrains (X.696 12.1 a)).
_ANY_REAL = RealSeen()
_BASES: Ranges = ((2, 2), (10, 10))


def _real_seen(constraint: Constraint | None) -> RealSeen | None:
    """`constraint` of a REAL as an encoding sees it, or None where it sees nothing: X.696 8.2.4 to
    8.2.6 and 12.1 c) to e). A union is the smallest range that includes each part's, component by
    component, and is not seen when one part is not; an intersection is of the parts that are."""
    if isinstance(constraint, RealComponents):
        mantissa, base, exponent = (
            effective_value_constraint(constraint.of(name)) for name in REAL_COMPONENTS
        )
        return RealSeen(
            mantissa, _hull(_both(_BASES, _held(base))), exponent, True, frozenset(), listed=True
        )
    if isinstance(constraint, SingleValue):
        key = real_key(constraint.value) if isinstance(constraint.value, (float, Decimal)) else "*"
        if "*" in key:  # 8.2.2 l)
            return None
        return RealSeen(numbers=False, specials=frozenset((key,)))
    if isinstance(constraint, Except):
        return _real_seen(constraint.base)
    if not isinstance(constraint, (Union, Intersection)):
        return None
    parts = [_real_seen(part) for part in constraint.parts]
    seen = [part for part in parts if part is not None]
    if not seen or (isinstance(constraint, Union) and len(seen) != len(parts)):
        return None
    if isinstance(constraint, Union):
        listed = [part for part in seen if part.listed] or [_ANY_REAL]

        def joined(name: str) -> Bounds:
            return _hull(_either(_held(getattr(part, name)) for part in listed))

        numbers = any(part.numbers for part in seen)
        specials = frozenset().union(*(part.specials for part in seen))
    else:

        def joined(name: str) -> Bounds:
            return _hull(_all(_held(getattr(part, name)) for part in seen))

        numbers = all(part.numbers for part in seen)
        specials = frozenset.intersection(*(part.specials for part in seen))
    return RealSeen(
        *(joined(name) for name in REAL_COMPONENTS),
        numbers,
        specials,
        listed=any(part.listed for part in seen),
    )


def real_seen(constraint: Constraint | None) -> RealSeen:
    """What an encoding sees of a REAL's constraint. The codecs hold a value to this much of it, as
    they hold an INTEGER to its bounds: the rest is the constraint checker's (`admit`)."""
    return _ANY_REAL if constraint is None else constraint._seen


def real_violation_of(constraint: Constraint | None, value) -> str | None:
    """Why no codec carries REAL `value` for a type of `constraint`, or None."""
    if real_seen(constraint).holds(value):
        return None
    written = real_notation(value)
    added = ""
    if real_seen(constraint).listed and "*" not in real_key(value):
        added = (
            f": a component list never holds it, and `{written} | WITH COMPONENTS {{ ... }}` adds it "
            f"(X.680 21.5 NOTE 2)"
        )
    return f"{written} is not a value of {constraint}{added}"


def real_bases(constraint: Constraint | None) -> frozenset[int]:
    """The bases a number of a REAL of `constraint` may have, by its value set: what decides whether
    a realnumber written for it is a base-2 value (X.680 21.8), and so what XER sees of the constraint."""
    return frozenset((2, 10)) if constraint is None else constraint.bases


def _bases_of(constraint: Constraint) -> frozenset[int]:
    if isinstance(constraint, RealComponents):
        return frozenset(constraint.spellings()[1])
    if isinstance(constraint, SingleValue):
        if not isinstance(constraint.value, (float, Decimal)):
            return frozenset((2, 10))
        named = "*" in real_key(constraint.value)
        return frozenset((10 if isinstance(constraint.value, Decimal) else 2,) if named else ())
    if isinstance(constraint, Union):
        return frozenset().union(*(part.bases for part in constraint.parts))
    if isinstance(constraint, Intersection):
        return frozenset.intersection(*(part.bases for part in constraint.parts))
    if isinstance(constraint, Except):
        return real_bases(constraint.base)
    if isinstance(constraint, Extensible):
        added = frozenset() if constraint.additions is None else constraint.additions.bases
        return constraint.root.bases | added
    return frozenset((2, 10))


def real_spelling_held(constraint: Constraint | None, content: bytes) -> bool:
    """Whether X.690 contents octets are a spelling a REAL of `constraint` may take under PER
    (X.691 15) and OER (X.696 12.4). Where every number of the type is base 2, X.690 11.3.1 spells
    one in the binary form only, so a decimal one is no encoding of the type, whatever number it
    names."""
    decimal = bool(content) and not content[0] & 0xC0
    return not decimal or real_seen(constraint).base != (2, 2)


#: X.696 §12.2 and §12.3: the bounds within which a base-2 REAL is IEEE 754 binary32 and
#: binary64 (|M| < 2^24 and 2^53, E from the least subnormal's to the greatest finite's).
IEEE_FORMS = (
    (4, (-(2**24 - 1), 2**24 - 1), (-149, 104)),
    (8, (-(2**53 - 1), 2**53 - 1), (-1074, 971)),
)


def ieee_width(constraint: Constraint | None) -> int | None:
    """4 or 8 when X.696 §12.2 or §12.3 sends a REAL of this constraint as IEEE 754 binary32 or
    binary64, else None (§12.4: a length and X.690 contents): the effective base is 2 and the
    effective bounds of the mantissa and the exponent lie within the form's."""
    seen = real_seen(constraint)
    if seen.base != (2, 2):
        return None
    for width, mantissa, exponent in IEEE_FORMS:
        if _inside(seen.mantissa, mantissa) and _inside(seen.exponent, exponent):
            return width
    return None


def _inside(bounds: Bounds, limits: Bounds) -> bool:
    (low, high), (least, most) = bounds, limits
    return low is not None and high is not None and least <= low and high <= most


@dataclass(frozen=True)
class _Seen:
    """What PER sees of a constraint along one dimension: what the extension root holds, whether a
    marker makes the type extensible, whether the constraint is PER-visible at all, and whether a
    SIZE is part of what is."""

    held: Ranges = EVERY
    extensible: bool = False
    visible: bool = True
    sized: bool = False


_INVISIBLE = _Seen(visible=False)


def _per_seen(constraint: Constraint | None, dimension: str) -> _Seen:
    """`constraint` as PER sees it, by X.691 10.3 and the algebra of its Annex B.2.

    `values`/`sizes` deliberately collapse an extensible constraint to EVERY, because
    X.696 §8.2.2 g) makes such a constraint invisible to OER: the marker says the value set may
    grow, so an encoder that sized a field from today's bounds would emit octets a future peer
    could not read.

    PER makes the opposite choice and needs both halves. X.691 §13.1/§17.3/§20.4/§30.4 all
    have the same shape: emit ONE bit saying whether the value falls inside the extension
    root, then encode it against the ROOT's bounds if it does and unconstrained if it does
    not. So a PER encoder needs the root bounds that OER discards, plus the flag -- and
    collapsing to EVERY would silently cost every constrained field its width.

    Which elements count is where the two dimensions differ. An INTEGER's single values and
    ranges are visible (10.3.18). Along "size" only SIZE and FROM are: a single value of a string
    type is not (10.3.17), nor is an element the model cannot evaluate. Then, V for visible and I
    for not (B.2.2.10): `V | I` is I, `V ^ I` is V, `V EXCEPT x` is V and `I EXCEPT x` I,
    `(V, ..., I)` and `(I, ..., V)` are I. An extensible permitted alphabet is no constraint at all
    (10.3.11), and hides no SIZE beside it (B.2.2.13): but where it is all there is, the type is
    unconstrained and not extensible (B.2.2.3), with no bit for its marker."""
    if constraint is None:
        return _INVISIBLE
    if isinstance(constraint, Extensible):
        root = _per_seen(constraint.root, dimension)
        if not root.visible:
            return _INVISIBLE
        if constraint.additions is not None:
            if not _per_seen(constraint.additions, dimension).visible:
                return _INVISIBLE
        if dimension == "size" and not root.sized:
            return _INVISIBLE  # a permitted alphabet and a marker
        return _Seen(root.held, True, True, root.sized)
    if isinstance(constraint, Size):
        # SIZE crosses dimensions: its sizes are its inner constraint's VALUES (`sizes`
        # delegates exactly so). The extension marker in `SIZE(8, ..., 9..20)`
        # sits on that inner constraint, so a walk that does not cross here never sees the
        # `Extensible` and reports the type as non-extensible with unbounded size.
        if dimension != "size":
            return _Seen()
        inner = _per_seen(constraint.inner, "value")
        return _Seen(inner.held, inner.extensible, inner.visible, inner.visible)
    if isinstance(constraint, PermittedAlphabet):
        return _Seen()  # B.2.2.13: visible or not, it hides no SIZE
    if isinstance(constraint, Except):
        if constraint.base is None:  # ALL: every value, which bounds an INTEGER by nothing
            return _Seen() if dimension == "value" else _INVISIBLE
        return _per_seen(constraint.base, dimension)
    if isinstance(constraint, (Union, Intersection)):
        parts = [_per_seen(part, dimension) for part in constraint.parts]
        seen = [part for part in parts if part.visible]
        if not seen or (isinstance(constraint, Union) and len(seen) != len(parts)):
            return _INVISIBLE
        extensible = any(part.extensible for part in seen)
        sized = any(part.sized for part in seen)
        held = [part.held for part in seen]
        if isinstance(constraint, Union):
            return _Seen(_either(held), extensible, True, sized)
        return _Seen(_all(held), extensible, True, sized)
    if dimension == "value" and isinstance(constraint, (SingleValue, ValueRange)):
        return _Seen(constraint.values())
    return _INVISIBLE


def _root_bounds(constraint: Constraint, dimension: str) -> tuple[Bounds, bool]:
    """The EXTENSION ROOT's bounds along `dimension`, and whether the type is extensible for PER
    encodings (X.691 3.7.11), by what PER sees of the constraint (`_per_seen`)."""
    seen = _per_seen(constraint, dimension)
    return (_hull(seen.held), seen.extensible) if seen.visible else (UNBOUNDED, False)


def without_extension(constraint: Constraint) -> Constraint:
    """Strip every extension marker from a constraint tree (X.680 §50.11).

    A constraint that is written after another one applies to what the root of that one leaves:
    neither its marker nor what is added behind it counts any more. So `Called (SIZE (1))`,
    where Called is `VisibleString (SIZE (1..30, ...) ^ FROM (...))`, is NOT extensible.

    PER shows it and no other rule: a component of that type has no extension bit and no length
    determinant at all, while one of type `Called` beside it has both.

    What EXCEPT leaves of two roots is a root too (§50.5), so what is behind one loses its markers with
    the rest.
    """
    if not _marked(constraint, behind=True):
        return constraint
    if isinstance(constraint, Extensible):
        return without_extension(constraint.root)
    if isinstance(constraint, Intersection):
        return Intersection(tuple(without_extension(p) for p in constraint.parts))
    if isinstance(constraint, Union):
        return Union(tuple(without_extension(p) for p in constraint.parts))
    if isinstance(constraint, Size):
        return Size(without_extension(constraint.inner))
    if isinstance(constraint, PermittedAlphabet):
        return PermittedAlphabet(without_extension(constraint.inner))
    if isinstance(constraint, Except):
        base = None if constraint.base is None else without_extension(constraint.base)
        return Except(base, without_extension(constraint.excluded))
    return constraint


def serial(constraints) -> Constraint | None:
    """The one constraint a type ends with after `constraints` are applied to it one after another.

    Each applies to what the one before it left (X.680 §50.11), so the result is their
    intersection, and only the LAST can make it extensible: an earlier marker, and the additions
    behind it, are gone whether or not the later constraint is one PER sees (X.691 10.3.20 and its
    NOTE 1). `IA5String (SIZE (1..10, ..., 29)) (FROM ("A".."D"))` takes no extension bit, and
    `IA5String (FROM ("A".."D"), ...) (SIZE (1..10))` gets back the alphabet its marker had
    hidden, two bits a character where the unconstrained string takes seven (B.3's A14 and A17).

    A None says that something restricting nothing here comes in its place: what is before one is
    without its marker. None when nothing else is left. (A general constraint, as CONSTRAINED BY, is
    no subtype constraint and has no place in the series: X.680 §50.11's NOTE.)"""
    applied = list(constraints)
    kept = [
        part if index == len(applied) - 1 else without_extension(part)
        for index, part in enumerate(applied)
        if part is not None
    ]
    if not kept:
        return None
    return kept[0] if len(kept) == 1 else Intersection(tuple(kept))


def root_value_bounds(constraint: Constraint | None) -> tuple[Bounds, bool]:
    """`((low, high), extensible)` for the VALUE dimension (X.691 §13.1)."""
    if constraint is None:
        return UNBOUNDED, False
    return _root_bounds(constraint, "value")


def root_size_bounds(constraint: Constraint | None) -> tuple[Bounds, bool]:
    """`((low, high), extensible)` for the SIZE dimension (§17.3/§20.4/§30.4)."""
    if constraint is None:
        return UNBOUNDED, False
    return _root_bounds(constraint, "size")


def _element(constraint: Constraint) -> str:
    """A constraint as one Elements of a set spec (X.680 §50.5): in parentheses unless it is a
    single element, since EXCEPT binds more tightly than any other operator and takes one each
    side."""
    return _inner(constraint, (Union, Intersection, Extensible, Except))


def _inner(constraint, keep: tuple = ()) -> str:
    """A constraint's text without its one enclosing pair of parentheses, for a part of a set
    spec. `str.strip("()")` removed every parenthesis at either end, so `(SIZE (1..2))` became
    `SIZE (1..2` and a union of SIZE or FROM parts printed text that did not re-read.

    A part of a kind in `keep` keeps its parentheses: the ones that bind no tighter than the
    operator they sit under (X.680 50.1: `^` binds tighter than `|`, and an extensible spec is a
    whole ElementSetSpecs, so only parentheses make it a part). Without them `((A | B) ^ C)`
    printed `(A | B ^ C)`, and `(A | (B | C))` printed `(A | B | C)`, each another tree, and
    `((A, ...) | B)` printed `(A, ... | B)`, which does not re-read at all: the printed module
    was not the module."""
    text = str(constraint)
    if isinstance(constraint, keep) or (isinstance(constraint, Except) and constraint.base is None):
        return text  # `ALL EXCEPT x` is a whole ElementSetSpec, never a part of one
    return text[1:-1] if text.startswith("(") and text.endswith(")") else text


#: The characters a cstring does not write (X.680 12.14.1).
_CONTROL = re.compile("([\x00-\x1f\x7f-\x9f])")


def _string_notation(value: str) -> str:
    """A character string as X.680 writes it: a cstring, its quotes doubled (12.14), but a control
    character by its cells (41.8), since a cstring drops a line's end and the spacing around it: the two of
    an IA5String where that type has every character, since the text does not know which type it is for.
    The braces are spaced as the text of a value in braces is kept."""
    parts = []
    for run in filter(None, _CONTROL.split(value)):
        if _CONTROL.match(run):
            code = ord(run)
            cells = (code >> 4, code & 15) if value.isascii() else (0, 0, 0, code)
            parts.append(f"{{ {' , '.join(map(str, cells))} }}")
        else:
            parts.append('"' + run.replace('"', '""') + '"')
    return f"{{ {' , '.join(parts)} }}" if len(parts) > 1 else "".join(parts) or '""'


def _render(value) -> str:
    """Render an endpoint the way X.680 writes it.

    A permitted-alphabet endpoint is a CHARACTER STRING value (§51.7, and §51.4.4's NOTE
    requires it to be size 1), so it must keep its quotes: printing `FROM ("0".."9")` as
    `FROM (0..9)` re-parses as an integer range, and the alphabet silently becomes None.
    An enumeration's item is the number that it has, and what an open type holds is its octets.
    """
    if isinstance(value, ValueReference):
        return value.name  # an unresolved name prints as the reference the module wrote
    if isinstance(value, str):
        return _string_notation(value)
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, Decimal)):
        return real_notation(value)
    if isinstance(value, BitString):
        return f"'{''.join(str(value[at]) for at in range(value.bit_length))}'B"
    if isinstance(value, (bytes, bytearray)):
        return f"'{value.hex().upper()}'H"
    if isinstance(value, dict):
        return f"{{{', '.join(f'{name} {_render(held)}' for name, held in value.items())}}}"
    if isinstance(value, list):
        return f"{{{', '.join(map(_render, value))}}}"
    if isinstance(value, tuple):  # an alternative of a CHOICE and its value, or arcs
        if value and isinstance(value[0], str):
            return f"{value[0]} : {_render(value[1])}"
        return f"{{{' '.join(map(str, value))}}}"
    return str(value)


def _spelled_out(characters: Ranges | None) -> frozenset[str] | None:
    """The characters of some ranges of code points, one by one: a million of them for `FROM ("a"..MAX)` on a
    UTF8String, so only for who needs each."""
    if characters is None:
        return None
    return frozenset(chr(code) for low, high in characters for code in range(low, high + 1))


def _characters_of(constraint: Constraint) -> Ranges | None:
    """The code points of the characters a constraint admits, when it is written as characters.

    A `FROM` constraint's inner element set is written in the *parent string's* value
    notation, so `FROM ("A".."Z")` is a ValueRange over one-character strings, not over
    integers — which is why this walks the constraint rather than reading bounds.
    """
    if isinstance(constraint, SingleValue):
        if not isinstance(constraint.value, str):
            return None
        return _either(((ord(ch), ord(ch)),) for ch in set(constraint.value))
    if isinstance(constraint, PermittedAlphabet):  # FROM (FROM (...)): the inner one's characters
        return _characters_of(constraint.inner)
    if isinstance(constraint, ValueRange):
        low, high = constraint.lower, constraint.upper
        if low is None and high is None and not (constraint.lower_open or constraint.upper_open):
            return None  # every character the parent type has
        if low is None or high is None:
            raise Asn1Error(
                "MIN or MAX in a permitted alphabet is the parent type's first or last character "
                "(X.680 51.4.4), and the type was never asked for it (`closed_ends`)"
            )
        if not (
            isinstance(low, str) and isinstance(high, str) and len(low) == 1 and len(high) == 1
        ):
            return None  # §51.4.4 NOTE requires size-1 endpoints
        start = ord(low) + (1 if constraint.lower_open else 0)
        stop = ord(high) - (1 if constraint.upper_open else 0)
        return ((start, stop),) if start <= stop else ()
    if isinstance(constraint, Union):
        found = [_characters_of(part) for part in constraint.parts]
        return None if any(item is None for item in found) else _either(found)
    if isinstance(constraint, Intersection):
        if any(_marked(part) for part in constraint.parts):
            return None  # an intersection with an extensible part is extensible: not visible
        found = [_characters_of(part) for part in constraint.parts]
        found = [item for item in found if item is not None]
        return _all(found) if found else None
    if isinstance(constraint, Except):
        return None if constraint.base is None else _characters_of(constraint.base)
    return None


def _marked(constraint: Constraint | None, behind: bool = False) -> bool:
    """Whether an extension marker is anywhere in `constraint` but behind an EXCEPT, which hides from an
    encoding what follows it, and there too if `behind` is asked for."""
    if isinstance(constraint, Extensible):
        return True
    if isinstance(constraint, (Union, Intersection)):
        return any(_marked(part, behind) for part in constraint.parts)
    if isinstance(constraint, Except):
        return _marked(constraint.base, behind) or (behind and _marked(constraint.excluded, behind))
    if isinstance(constraint, (Size, PermittedAlphabet)):
        return _marked(constraint.inner, behind)
    return False


# --- the effective constraints the encoding rules ask for --------------------------------


def effective_value_constraint(constraint: Constraint | None) -> Bounds:
    """X.696 §8.2.7 — the smallest integer range including every permitted value.

    `(None, None)` when there is no OER-visible bound, which is the case both for an
    unconstrained type and for an extensible one.
    """
    return UNBOUNDED if constraint is None else constraint.value_bounds()


def effective_size_constraint(constraint: Constraint | None) -> Bounds:
    """X.696 §8.2.8 — the same, over the lengths of a string / SET OF / SEQUENCE OF."""
    return UNBOUNDED if constraint is None else constraint.size_bounds()


def size_violation(constraint: Constraint | None, count: int, what: str) -> str | None:
    """Why a string of `count` bits, octets or characters (`what`) is no value of a type of `constraint` by all that OER
    and JER see of it, which is one range of sizes (X.696 8.2.8, X.697 7.2.8), or None. Their codecs hold a string to
    this much, as they hold an INTEGER to its bounds: the rest is the constraint checker's (`admit`)."""
    low, high = effective_size_constraint(constraint)
    if (low is None or low <= count) and (high is None or count <= high):
        return None
    sizes = high if low == high else f"{low or 0}..{'MAX' if high is None else high}"
    return f"{count} {what}, and the effective size constraint is SIZE ({sizes})"


def _additions(constraint: Constraint | None) -> Constraint | None:
    """What an extensible SIZE constraint's additional elements are, wherever its marker is."""
    if isinstance(constraint, Extensible):
        return constraint.additions
    if isinstance(constraint, Size):
        inner = _additions(constraint.inner)
        return None if inner is None else Size(inner)
    return None


def size_ranges(constraint: Constraint | None, *, additions: bool = True) -> tuple:
    """The (low, high) runs of sizes `constraint`'s effective size constraint holds: the extension
    root's in order, then its additions', or the root's alone without `additions`."""
    return tuple(
        (low or 0, high)
        for part in (constraint, _additions(constraint) if additions else None)
        if part is not None
        for low, high in _per_seen(part, "size").held
    )


def sizes_seen(constraint: Constraint | None) -> tuple:
    """The (low, high) runs of sizes that the constraints which OER and JER see leave a string (X.696 8.2, X.697 7.2):
    every size where the only one has a marker, whatever its root has."""
    runs = EVERY if constraint is None else constraint.sizes()
    return tuple((low or 0, high) for low, high in runs)


def size_carrying(runs: tuple, count: int) -> int:
    """The smallest size of at least `count` in the first of `runs` that has one, or `count` itself where none has."""
    for low, high in runs:
        if high is None or high >= count:
            return max(low, count)
    return count


def _no_character(constraint: Constraint, universal: int | None) -> bool:
    """Whether a permitted alphabet leaves a string no character, of the type `universal` where one is given."""
    left = constraint.characters()
    if left is not None and universal is not None:
        left = _both(left, type_characters(universal))
    return left is not None and not left


def is_unsatisfiable(constraint: Constraint | None, universal: int | None = None) -> bool:
    """True when the constraint's value set is provably EMPTY, on the string type `universal` when
    one is given, whose characters a permitted alphabet is made of.

    An empty value set is a static fault in the same family as two SET components sharing
    a tag: no value of the type can ever be written, so every use of it is dead. Verifier
    law R24 rejects it for that reason. Only the arithmetic case is decided here —
    `(10..1)` or an intersection with nothing in common — because deciding emptiness in general
    would require evaluating every constraint form, and a false ACCEPT is much safer than
    a false REJECT for a rule that refuses a schema. A string that is left no character still has a value,
    the empty string, unless its size says otherwise.
    """
    if constraint is None:
        return False
    if isinstance(constraint, Extensible):
        # The marker says later versions may add values, so the set is not empty even if
        # today's root admits nothing.
        return False
    if not constraint.values() or not constraint.sizes() or _no_real(constraint):
        return True
    if isinstance(constraint, Size):
        low, _ = constraint.size_bounds()
        if low is not None and low < 0:
            return True  # made by hand, as R24 holds it: a front end refuses the size (`size_below_zero`)
    if _no_character(constraint, universal) and not _both(constraint.sizes(), ((0, 0),)):
        return True
    if isinstance(constraint, Intersection):
        return any(is_unsatisfiable(part) for part in constraint.parts)
    if isinstance(constraint, Except):  # what is left after an exclusion is not decided here
        return is_unsatisfiable(constraint.base)
    return False


def _no_real(constraint: Constraint) -> bool:
    """Whether `constraint` provably holds no REAL value: a range with nothing between its ends, a
    component list no number meets, or values and ranges with nothing in common."""
    if isinstance(constraint, RealComponents):
        return not all(constraint.spellings(later=True))
    parts = constraint.parts if isinstance(constraint, Intersection) else (constraint,)
    for part in parts:
        if isinstance(part, SingleValue) and isinstance(part.value, (float, Decimal)):
            return not all(other.permits(part.value) for other in parts)
    low, high = _real_ends(part for part in parts if isinstance(part, ValueRange))
    return low > high


def references(constraint: Constraint | None) -> tuple[str, ...]:
    """Every value the constraint names rather than states, in the order written."""
    found: list[str] = []

    def walk(node) -> None:
        if isinstance(node, TypeReference):
            found.append(node.name)
        elif isinstance(node, SingleValue):
            if isinstance(node.value, ValueReference):
                found.append(node.value.name)
        elif isinstance(node, ValueRange):
            for end in (node.lower, node.upper):
                if isinstance(end, ValueReference):
                    found.append(end.name)
        elif isinstance(node, (Size, PermittedAlphabet)):
            walk(node.inner)
        elif isinstance(node, (Union, Intersection)):
            for part in node.parts:
                walk(part)
        elif isinstance(node, Extensible):
            walk(node.root)
            if node.additions is not None:
                walk(node.additions)
        elif isinstance(node, Except):
            if node.base is not None:
                walk(node.base)
            walk(node.excluded)

    walk(constraint)
    return tuple(found)


def resolve_references(
    constraint: Constraint | None, lookup, subtype=None, unread=None
) -> Constraint | None:
    """A copy of `constraint` with each named element replaced.

    `lookup(reference, context)` answers a `ValueReference`; `context` says what the value
    bounds: `"size"` inside SIZE (a length, so a non-negative integer), `"alphabet"` inside FROM
    (a character string), `"value"` elsewhere (a value of the constrained type). `subtype(
    reference, context)` answers a `TypeReference` with a constraint element (or returns the
    reference to leave it). Either may return the reference itself to leave a name for a later
    pass; the lookups decide and refuse, and this walk only rebuilds the tree, so a constraint
    with nothing to replace is returned as the same object. `unread(node)` answers an `Unmodelled`,
    whose text may hold names too."""

    def go(node, context: str):
        if isinstance(node, TypeReference):
            return node if subtype is None else subtype(node, context)
        if isinstance(node, SingleValue):
            if isinstance(node.value, ValueReference):
                value = lookup(node.value, context)
                return node if value is node.value else SingleValue(value)
            return node
        if isinstance(node, ValueRange):
            low, high = node.lower, node.upper
            if isinstance(low, ValueReference):
                low = lookup(low, context)
            if isinstance(high, ValueReference):
                high = lookup(high, context)
            if low is node.lower and high is node.upper:
                return node
            return ValueRange(low, high, node.lower_open, node.upper_open)
        if isinstance(node, Size):
            inner = go(node.inner, "size")
            return node if inner is node.inner else Size(inner)
        if isinstance(node, PermittedAlphabet):
            inner = go(node.inner, "alphabet")
            return node if inner is node.inner else PermittedAlphabet(inner)
        if isinstance(node, (Union, Intersection)):
            parts = tuple(go(part, context) for part in node.parts)
            if all(a is b for a, b in zip(parts, node.parts)):
                return node
            return type(node)(parts)
        if isinstance(node, Extensible):
            root = go(node.root, context)
            additions = None if node.additions is None else go(node.additions, context)
            if root is node.root and additions is node.additions:
                return node
            return Extensible(root, additions)
        if isinstance(node, Except):
            base = None if node.base is None else go(node.base, context)
            excluded = go(node.excluded, context)
            if base is node.base and excluded is node.excluded:
                return node
            return Except(base, excluded)
        if isinstance(node, Unmodelled) and unread is not None:
            return unread(node)
        return node

    return None if constraint is None else go(constraint, "value")


def type_alphabet(universal: int, constraint: Constraint | None) -> frozenset[str] | None:
    """The characters a string type of tag `universal` keeps under `constraint`, or None when the
    constraint restricts none: the effective permitted alphabet of X.691 10.3.12. An extensible
    alphabet restricts none (10.3.11): there is no encoding against its root, as a size has.

    A permitted alphabet holds characters of the PARENT TYPE (X.680 51.7), and `constraint`
    alone does not know the type. `PrintableString (FROM (" ".."1"))` has the 11 PrintableString
    characters between its ends, four bits each. Counting the 18 code points there gave five,
    which no conforming peer reads, and sent `#`, which no PrintableString holds."""
    letters = None if constraint is None else constraint.characters()
    return None if letters is None else _spelled_out(_both(letters, type_characters(universal)))


#: The string types whose characters X.680 relates (Annex B), fewest first: each one's are among
#: the next one's. A range in a FROM is one of the characters of these types alone (Table 11).
BY_CHARACTERS = (
    Universal.NUMERIC_STRING,
    Universal.PRINTABLE_STRING,
    Universal.VISIBLE_STRING,
    Universal.IA5_STRING,
    Universal.BMP_STRING,
    Universal.UNIVERSAL_STRING,
    Universal.UTF8_STRING,
)


def contained_characters(parent: int, contained: int) -> Constraint | None:
    """The elements of a FROM that keep the characters string type `contained` shares with string
    type `parent`: every one (`MIN..MAX`) when `parent` has no other. A contained subtype is the
    parent's values that are also its own (X.680 51.3), so in `PrintableString (NumericString)`
    ten digits and SPACE are the effective permitted alphabet (X.691 10.3.12), four bits each.
    None for a type whose characters nothing here relates to another's, as TeletexString's."""
    if parent == contained:
        return ValueRange(None, None)
    if contained not in BY_CHARACTERS:
        return None
    if contained in BY_CHARACTERS[-2:]:
        return ValueRange(None, None)
    if parent in BY_CHARACTERS[: BY_CHARACTERS.index(contained)]:
        return ValueRange(None, None)
    if contained in BY_CHARACTERS[:2]:
        return SingleValue("".join(chr(c) for c in range(128) if char_admitted(contained, c)))
    return ValueRange(*first_and_last(contained))


def _least_and_greatest(parent: Constraint | None, where: str) -> Bounds:
    """The least and the greatest integer in the extension root of `parent`, None where it has none. Not its bounds:
    those are what an encoding counts from, and an EXCEPT does not move them (X.691 10.3.21)."""
    if parent is None:
        return UNBOUNDED
    root = without_extension(parent)
    if not is_modelled(root):
        raise Asn1Error(
            f"{where}: `MIN<` or `<MAX` leaves out the end of a type this compiler does not know the values of "
            f"(X.680 51.4)"
        )
    held = _integers(root, False)
    return _hull(held) if held else root.value_bounds()


def _least_and_greatest_real(parent: Constraint | None, where: str) -> tuple:
    """The least and the greatest REAL of the extension root of `parent`, None where a range leaves
    it none: no number is next to an end it leaves out."""
    root = None if parent is None else without_extension(parent)
    parts = root.parts if isinstance(root, Intersection) else () if root is None else (root,)
    if not all(isinstance(part, ValueRange) for part in parts):
        raise Asn1Error(
            f"{where}: `MIN<` or `<MAX` leaves out the end of a type this compiler does not know the "
            f"ends of (X.680 51.4)"
        )
    named = {0: -math.inf, 2: -0.0, 3: 0.0, 5: math.inf, 6: math.nan}
    return tuple(
        None if side or exact.is_infinite() else named.get(rank, exact)
        for rank, exact, side in _real_ends(parts)
    )


def closed_ends(
    constraint: Constraint | None, parent: Constraint | None, universal: int | None, where: str
) -> Constraint | None:
    """`constraint` with each MIN and MAX that decides something written as the value it stands for: the least
    or the greatest that the parent type has (X.680 51.4.4), `parent` being what the type was constrained
    to before.

    A closed MIN beside an integer decides nothing, since the parent's own bound is intersected with it. Two kinds
    do. One in a FROM stands for a character of string type `universal`: `VisibleString (FROM (MIN.."Z"))` is SPACE
    to Z, six bits a character, and read as no alphabet it was seven. An open one leaves the parent's end out: in
    `INTEGER (0..10) (MIN<..5)` MIN is 0 and the values are 1 to 5, as in any `SIZE (MIN<..5)`, where no size is
    below 0 (51.5); both were read as 0 to 5. So `SIZE (MIN..<0)` has no size either. Of a REAL, MIN is MINUS-INFINITY and MAX is NOT-A-NUMBER (51.4.2
    NOTE). An end in a FROM that is not one character is refused here, before anything counts from it."""

    @cache
    def ends() -> tuple:
        real = universal == Universal.REAL
        return (_least_and_greatest_real if real else _least_and_greatest)(parent, where)

    @cache
    def characters() -> tuple:
        before = None if parent is None else without_extension(parent).characters()
        before = None if before is None else _both(before, type_characters(universal))
        if before:
            return chr(before[0][0]), chr(before[-1][1])
        return first_and_last(universal)

    def go(node, inside: str):
        if isinstance(node, PermittedAlphabet):
            inner = go(node.inner, "alphabet")
            return node if inner is node.inner else PermittedAlphabet(inner)
        if isinstance(node, Size):
            inner = go(node.inner, "size")
            return node if inner is node.inner else Size(inner)
        if isinstance(node, ValueRange) and inside != "alphabet":
            ends_at_0 = inside == "size" and node.upper_open and node.upper == 0
            below = node.lower is None and (node.lower_open or ends_at_0)
            above = node.upper is None and node.upper_open
            if not (below or above):
                return node
            least, greatest = (0, None) if inside == "size" else ends()
            return ValueRange(
                least if below else node.lower,
                greatest if above else node.upper,
                node.lower_open and not (below and least is None),
                node.upper_open and not (above and greatest is None),
            )
        if isinstance(node, ValueRange):
            for end in (node.lower, node.upper):
                if end is not None and len(end) != 1:
                    raise Asn1Error(
                        f"{where}: constraint {constraint} bounds a permitted alphabet's range by "
                        f"{end!a}, not a string of one character (X.680 51.4.4)"
                    )
            if node.lower is not None and node.upper is not None:
                return node
            if node == ValueRange():
                return node  # every character
            first, last = characters()
            if last is None and node.upper is None:
                raise Asn1Error(
                    f"{where}: MAX in a UniversalString's permitted alphabet is the last of 2^32 "
                    f"character values (X.691 30.5.3), which no character here has: write the last "
                    f"one meant"
                )
            return ValueRange(
                first if node.lower is None else node.lower,
                last if node.upper is None else node.upper,
                node.lower_open,
                node.upper_open,
            )
        if isinstance(node, (Union, Intersection)):
            parts = tuple(go(part, inside) for part in node.parts)
            return node if all(a is b for a, b in zip(parts, node.parts)) else type(node)(parts)
        if isinstance(node, Extensible):
            root = go(node.root, inside)
            additions = None if node.additions is None else go(node.additions, inside)
            if root is node.root and additions is node.additions:
                return node
            return Extensible(root, additions)
        if isinstance(node, Except):
            base = None if node.base is None else go(node.base, inside)
            excluded = go(node.excluded, inside)
            if base is node.base and excluded is node.excluded:
                return node
            return Except(base, excluded)
        return node

    return go(constraint, "value")


def written(constraint) -> tuple:
    """Every value `constraint` writes, in its root and its additions: each single value, and each
    end of a range but MIN and MAX. What a SIZE or a FROM within it writes is not its own."""
    if isinstance(constraint, SingleValue):
        return (constraint.value,)
    if isinstance(constraint, ValueRange):
        return tuple(end for end in (constraint.lower, constraint.upper) if end is not None)
    if isinstance(constraint, (Union, Intersection)):
        parts = constraint.parts
    elif isinstance(constraint, Extensible):
        parts = (constraint.root, constraint.additions)
    elif isinstance(constraint, Except):
        parts = (constraint.base, constraint.excluded)
    else:
        parts = ()
    return tuple(value for part in parts for value in written(part))


def _named(constraint) -> tuple[int, ...]:
    """Every integer `constraint` writes."""
    return tuple(value for value in written(constraint) if type(value) is int)


def outside_root(parent: Constraint | None, later: Constraint | None, added=lambda value: False):
    """The first value `later` names that the root of the type it is applied to does not have, as a
    one-element tuple, or None: X.680 §50.8, §50.10 and §50.11 forbid it. That type has the constraint
    `parent`, which is what `serial` leaves of the constraints before this one and so has no additions; None where
    there is none or where one value has several notations, which the caller knows and this does not. `added` says
    what the type itself has only among its additions.

    X.691 B.3 works three of them -- `(1..32, ..., 33..128) (1..128)`, `(1..32) (MIN..63)`, where MIN is 1,
    and `(1..32, ..., B) (1..256)`, whatever B holds. The intersection the model computed for one is a
    value set the module's author did not write."""
    for value in written(later):
        if added(value) or not (parent is None or parent.permits(value)):
            return (value,)
    return None


def reaches_below_zero(parts) -> bool:
    """Whether what is in every one of the integer constraints `parts` begins, or ends, below zero."""
    together = serial(parts)
    held = () if together is None else together.values()
    return any(end is not None and end < 0 for run in held for end in run)


def size_below_zero(constraint: Constraint | None) -> int | None:
    """The first size below zero that `constraint` writes, or None: what is in a SIZE is a constraint on an
    INTEGER (0..MAX) (X.680 51.5.3), and names only what that has (50.8). One on a component, or on the
    elements of a list, is held where the constraint on that is read."""
    if isinstance(constraint, Size):
        return next((size for size in written(constraint.inner) if size < 0), None)
    if isinstance(constraint, (WithComponent, WithComponents)):
        return None
    found = (size_below_zero(part) for part in parts_of(constraint))
    return next((size for size in found if size is not None), None)


def require_satisfiable(
    constraint: Constraint | None, where: str, universal: int | None = None
) -> None:
    """Refuse a constraint the encodings could not be chosen from: one that still carries a name, or
    leaves no value at all. `universal` is the string type it is applied to, whose own characters its
    permitted alphabet is made of. One that leaves it no
    character has the empty string as its one value, and PER has no encoding of a character there (X.691
    30.5.2, 30.5.4): that type is not read, and is told by name."""
    named = references(constraint)
    if named:
        raise Asn1Error(
            f"{where}: constraint {constraint} names {named[0]!a}, a value that was never "
            f"resolved; under PER and OER the constraint decides the octets, so it is "
            f"refused rather than dropped (X.680 51)"
        )
    if is_unsatisfiable(constraint, universal):
        raise Asn1Error(
            f"{where}: constraint {constraint} permits no value at all (X.680 49); a "
            f"type with an empty value set can never be encoded"
        )
    if universal is not None and _no_character(constraint, universal):
        raise Asn1Error(
            f"{where}: constraint {constraint} permits no character of {Universal(universal).name} "
            f"(X.680 51.7), and this compiler reads no type whose one value is the empty string"
        )


__all__ = [
    "BY_CHARACTERS",
    "Bounds",
    "Constraint",
    "Containing",
    "Except",
    "Extensible",
    "FromObjects",
    "Intersection",
    "OfType",
    "PermittedAlphabet",
    "REAL_COMPONENTS",
    "RealComponents",
    "Size",
    "SingleValue",
    "TypeReference",
    "UNBOUNDED",
    "Unevaluated",
    "Union",
    "Unmodelled",
    "ValueRange",
    "ValueReference",
    "WithComponent",
    "WithComponents",
    "all_of",
    "any_of",
    "cell_admits",
    "character_admitted",
    "closed_ends",
    "contained_characters",
    "effective_size_constraint",
    "effective_value_constraint",
    "is_unsatisfiable",
    "not_so",
    "outside_root",
    "parts_of",
    "references",
    "require_satisfiable",
    "resolve_references",
    "serial",
    "size_carrying",
    "size_ranges",
    "size_violation",
    "sizes_seen",
    "type_alphabet",
    "elements",
    "types_in",
]
