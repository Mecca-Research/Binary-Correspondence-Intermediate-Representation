"""Subtype constraints — Rec. ITU-T X.680 (02/2021) clauses 49–51.

A constraint restricts the *value set* of a type. In BER/DER that is invisible in the
octets, which is why `der.py` never needed it. In OER and PER it is the opposite: the
encoding **is chosen from the constraint**. `INTEGER (0..255)` is one octet with no
length determinant; unconstrained `INTEGER` is a length determinant plus a variable-size
signed number. Same abstract value, four times the octets.

That is also the BCIR payoff the roadmap points at: *a constrained ASN.1 type is a claim
geometry.* `INTEGER (0..255)` is an 8-bit lane, `SEQUENCE (SIZE(1..64)) OF` a bounded
extent — exactly the information a cost model needs to price a decode.

WHAT IS MODELLED. The set-arithmetic core of clause 51: single values, value ranges with
open endpoints and MIN/MAX, SIZE, FROM (permitted alphabet), and the UNION /
INTERSECTION / EXCEPT composition of clause 49. An element whose value set the model does not
evaluate (PATTERN, an inner type constraint, a property setting) is kept as `Unmodelled`, its
text with it: X.691 10.3.20 and 10.3.21 say what one does to the constraint around it, and that
is an encoding decision even where the element is not. Table and component-relation constraints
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
from dataclasses import dataclass, field
from decimal import Decimal
from functools import reduce

from .tags import Asn1Error, Universal
from .values import (
    base2_parts,
    base10_parts,
    char_admitted,
    first_and_last,
    integer_text,
    real_key,
    real_notation,
    real_order,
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

    def alphabet(self) -> frozenset[str] | None:
        """The permitted characters, or None when the constraint does not restrict them."""
        return None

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
        if isinstance(value, (float, Decimal)):
            low, high = _real_ends((self,))
            return low <= _place(value) <= high
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        return any(_within(bounds, value) for bounds in self.values())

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
        try:
            length = len(value)
        except TypeError:
            return False
        return self.inner.permits(length)

    def __str__(self) -> str:
        return f"(SIZE {self.inner})"


@dataclass(frozen=True)
class PermittedAlphabet(Constraint):
    """§51.7 `FROM ("0".."9")` — the sub-alphabet a string may draw from."""

    inner: Constraint

    def value_bounds(self) -> Bounds:
        return UNBOUNDED

    def alphabet(self) -> frozenset[str] | None:
        return _alphabet_of(self.inner)

    def permits(self, value) -> bool:
        allowed = self.alphabet()
        if allowed is None or not isinstance(value, str):
            return False
        return all(character in allowed for character in value)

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

    def values(self) -> Ranges:
        return _either(part.values() for part in self.parts)

    def sizes(self) -> Ranges:
        return _either(part.sizes() for part in self.parts)

    def alphabet(self) -> frozenset[str] | None:
        found = [part.alphabet() for part in self.parts]
        if any(item is None for item in found):
            return None
        return frozenset().union(*found)

    def permits(self, value) -> bool:
        return any(part.permits(value) for part in self.parts)

    def __str__(self) -> str:
        return "(" + " | ".join(_inner(p, (Extensible,)) for p in self.parts) + ")"


@dataclass(frozen=True)
class Intersection(Constraint):
    """§49.7 `A ^ B` — the values both sides hold."""

    parts: tuple[Constraint, ...]

    def values(self) -> Ranges:
        return reduce(_both, (part.values() for part in self.parts), EVERY)

    def sizes(self) -> Ranges:
        return reduce(_both, (part.sizes() for part in self.parts), EVERY)

    def alphabet(self) -> frozenset[str] | None:
        found = [part.alphabet() for part in self.parts if part.alphabet() is not None]
        if not found:
            return None
        result = found[0]
        for item in found[1:]:
            result &= item
        return result

    def permits(self, value) -> bool:
        return all(part.permits(value) for part in self.parts)

    def __str__(self) -> str:
        return "(" + " ^ ".join(_inner(p, (Union, Extensible)) for p in self.parts) + ")"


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

    Every encoding rule reads it as `A`: "the EXCEPT and the following value set is completely
    ignored" (X.691 10.3.21), so `INTEGER (0..255 EXCEPT 128)` is eight bits, whichever side of a
    protocol wrote it. The parser used to call the whole constraint unrepresentable and leave the
    type unconstrained, which no conforming peer reads. The value set is `A` without `B`, which
    `permits` answers wherever the model evaluates `B`."""

    base: Constraint | None
    excluded: Constraint

    def values(self) -> Ranges:
        return EVERY if self.base is None else self.base.values()

    def sizes(self) -> Ranges:
        return EVERY if self.base is None else self.base.sizes()

    def alphabet(self) -> frozenset[str] | None:
        return None if self.base is None else self.base.alphabet()

    def permits(self, value) -> bool:
        if self.base is not None and not self.base.permits(value):
            return False
        return not is_modelled(self.excluded) or not self.excluded.permits(value)

    def __str__(self) -> str:
        base = "ALL" if self.base is None else _element(self.base)
        return f"({base} EXCEPT {_element(self.excluded)})"


@dataclass(frozen=True)
class Unmodelled(Constraint):
    """A subtype element, or a whole constraint, whose value set this model does not evaluate, as
    its normalized text: `PATTERN "a*"`, `WITH COMPONENTS { ... }`, `SETTINGS "..."`, a lone MIN.

    It bounds nothing and admits every value (nothing here can say it does not). What it is kept
    for is what it does to its neighbours. In X.691's terms it is not PER-visible, so a union with
    one is not visible at all, an intersection is its other parts, `(V, ..., I)` is not visible
    (10.3.21, B.2.2.10), and applied after an extensible constraint it removes that one's
    extensibility (10.3.20) -- all of which the parser lost by dropping it."""

    text: str
    #: What the dummies of the parameterized assignment that wrote `text` stand for (X.683 9.7), for a
    #: reader of it; None outside one.
    scope: object = field(default=None, compare=False, repr=False)

    def permits(self, value) -> bool:
        return True

    def __str__(self) -> str:
        return f"({self.text})"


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
        return self.extensible or any(cell_admits(cell, value) for cell in self.column)


def cell_admits(cell, value) -> bool:
    """Whether a cell of an associated table is `value`, or the value set that holds it."""
    if isinstance(cell, Constraint):
        return cell.permits(value)
    return SingleValue(cell).permits(value) if isinstance(cell, (float, Decimal)) else cell == value


def component_lists_only(constraint) -> bool:
    """Whether every element of `constraint` is an inner type constraint on a component list
    (`WITH COMPONENTS { ... }`). Of the types that take one -- SEQUENCE, SET, CHOICE, REAL and the
    types defined as one -- only EMBEDDED PDV and CHARACTER STRING have a PER- or OER-visible
    constraint (X.691 10.3.14, 10.3.15, 10.3.18). On any other it says nothing about an encoding, not
    even that an earlier constraint's extensibility is gone, since those types' own markers outlive
    any constraint (10.3.22)."""
    if isinstance(constraint, Unmodelled):
        return constraint.text.startswith("WITH COMPONENTS")
    if isinstance(constraint, (Union, Intersection)):
        return all(component_lists_only(part) for part in constraint.parts)
    if isinstance(constraint, Extensible):
        return component_lists_only(constraint.root) and (
            constraint.additions is None or component_lists_only(constraint.additions)
        )
    if isinstance(constraint, Except):
        return (constraint.base is None or component_lists_only(constraint.base)) and (
            component_lists_only(constraint.excluded)
        )
    return False


def is_modelled(constraint: Constraint | None) -> bool:
    """Whether every element of `constraint` is one this model evaluates."""
    if isinstance(constraint, Unmodelled):
        return False
    if isinstance(constraint, (Size, PermittedAlphabet)):
        return is_modelled(constraint.inner)
    if isinstance(constraint, (Union, Intersection)):
        return all(is_modelled(part) for part in constraint.parts)
    if isinstance(constraint, Extensible):
        return is_modelled(constraint.root) and is_modelled(constraint.additions)
    if isinstance(constraint, Except):
        return is_modelled(constraint.base) and is_modelled(constraint.excluded)
    return True


@dataclass(frozen=True)
class RealComponents(Constraint):
    """§51.8's inner type constraint on REAL, `WITH COMPONENTS { mantissa (a..b), base (2), exponent
    (c..d) }`, read through REAL's associated type (X.680 §21.5: `SEQUENCE { mantissa INTEGER, base
    INTEGER (2|10), exponent INTEGER }`).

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
        return reduce(_both, (_integers(part, later) for part in constraint.parts), EVERY)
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
            return _hull(reduce(_both, (_held(getattr(part, name)) for part in seen), EVERY))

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
    return _real_seen(constraint) or _ANY_REAL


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
    a realnumber written for it is a base-2 value (X.680 21.8)."""
    if isinstance(constraint, RealComponents):
        return frozenset(constraint.spellings()[1])
    if isinstance(constraint, SingleValue):
        if not isinstance(constraint.value, (float, Decimal)):
            return frozenset((2, 10))
        named = "*" in real_key(constraint.value)
        return frozenset((10 if isinstance(constraint.value, Decimal) else 2,) if named else ())
    if isinstance(constraint, Union):
        return frozenset().union(*(real_bases(part) for part in constraint.parts))
    if isinstance(constraint, Intersection):
        return frozenset.intersection(*(real_bases(part) for part in constraint.parts))
    if isinstance(constraint, Except):
        return real_bases(constraint.base)
    if isinstance(constraint, Extensible):
        added = frozenset() if constraint.additions is None else real_bases(constraint.additions)
        return real_bases(constraint.root) | added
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
        return _Seen(reduce(_both, held), extensible, True, sized)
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

    §50.11: when a subtype constraint is SERIALLY applied to a parent that is extensible,
    "the result of the second (serially applied) constraint is defined to be the same as if
    the constraint had been applied to the parent type without its extension marker and
    possible extension additions". So `NameString (SIZE(1))`, where NameString is
    `VisibleString (FROM(...) ^ SIZE(1..64, ...))`, is NOT extensible -- the outer SIZE(1)
    erases the inner marker.

    That is visible in the encoding and nowhere else: X.691 Annex A.3 encodes `initial`
    with no extension bit and no length determinant at all, while the sibling `givenName`
    of the same base type keeps both.
    """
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
    if isinstance(constraint, Except) and constraint.base is not None:
        return Except(without_extension(constraint.base), constraint.excluded)
    return constraint


def serial(constraints) -> Constraint | None:
    """The one constraint a type ends with after `constraints` are applied to it one after another.

    Each applies to what the one before it left (X.680 §50.11), so the result is their
    intersection, and only the LAST can make it extensible: an earlier marker, and the additions
    behind it, are gone whether or not the later constraint is one PER sees (X.691 10.3.20 and its
    NOTE 1). `IA5String (SIZE (1..10, ..., 29)) (FROM ("A".."D"))` takes no extension bit, and
    `IA5String (FROM ("A".."D"), ...) (SIZE (1..10))` gets back the alphabet its marker had
    hidden, two bits a character where the unconstrained string takes seven (B.3's A14 and A17).

    CONSTRAINED BY and CONTAINING restrict no value set and are passed as None: they end the
    extensibility before them all the same. None when nothing else is left."""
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

    A part of a kind in `keep` keeps its parentheses: the ones that bind more loosely than the
    operator they sit under (X.680 46.1: `^` binds tighter than `|`, and an extensible spec is a
    whole ElementSetSpecs, so only parentheses make it a part). Without them `((A | B) ^ C)`
    printed `(A | B ^ C)`, another tree, and `((A, ...) | B)` printed `(A, ... | B)`, which does
    not re-read at all: the printed module was not the module."""
    text = str(constraint)
    if isinstance(constraint, keep) or (isinstance(constraint, Except) and constraint.base is None):
        return text  # `ALL EXCEPT x` is a whole ElementSetSpec, never a part of one
    return text[1:-1] if text.startswith("(") and text.endswith(")") else text


def _render(value) -> str:
    """Render an endpoint the way X.680 writes it.

    A permitted-alphabet endpoint is a CHARACTER STRING value (§51.7, and §51.4.4's NOTE
    requires it to be size 1), so it must keep its quotes: printing `FROM ("0".."9")` as
    `FROM (0..9)` re-parses as an integer range, and the alphabet silently becomes None.
    A control character is written by its cells (§41.8), since a cstring drops a newline
    and the spacing around it (§12.14.1).
    """
    if isinstance(value, ValueReference):
        return value.name  # an unresolved name prints as the reference the module wrote
    if isinstance(value, str) and len(value) == 1 and (value < " " or "\x7f" <= value < "\xa0"):
        code = ord(value)
        return f"{{{code >> 4}, {code & 15}}}" if code < 0x80 else f"{{0, 0, 0, {code}}}"
    if isinstance(value, str):
        return '"' + value.replace('"', '""') + '"'
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, Decimal)):
        return real_notation(value)
    return str(value)


def shown(value) -> str:
    """`value` as a refusal names it: a number or a character string as itself (a character outside
    ASCII by its escape, so the words are no interpreter's Unicode tables' choice), a REAL in X.680's
    notation, and any other by how the model holds it."""
    if isinstance(value, (float, Decimal)):
        return real_notation(value)
    if isinstance(value, (bool, int, str)):
        return ascii(value)
    return f"a {type(value).__name__}"


def _alphabet_of(constraint: Constraint) -> frozenset[str] | None:
    """The characters a constraint admits, when it is written as characters.

    A `FROM` constraint's inner element set is written in the *parent string's* value
    notation, so `FROM ("A".."Z")` is a ValueRange over one-character strings, not over
    integers — which is why this walks the constraint rather than reading bounds.
    """
    if isinstance(constraint, SingleValue):
        return frozenset(constraint.value) if isinstance(constraint.value, str) else None
    if isinstance(constraint, PermittedAlphabet):  # FROM (FROM (...)): the inner one's characters
        return _alphabet_of(constraint.inner)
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
        return frozenset(chr(code) for code in range(start, stop + 1))
    if isinstance(constraint, Union):
        found = [_alphabet_of(part) for part in constraint.parts]
        if any(item is None for item in found):
            return None
        return frozenset().union(*found)
    if isinstance(constraint, Intersection):
        if any(_marked(part) for part in constraint.parts):
            return None  # an intersection with an extensible part is extensible: not visible
        found = [_alphabet_of(part) for part in constraint.parts]
        found = [item for item in found if item is not None]
        if not found:
            return None
        result = found[0]
        for item in found[1:]:
            result &= item
        return result
    if isinstance(constraint, Except):
        return None if constraint.base is None else _alphabet_of(constraint.base)
    return None


def _marked(constraint: Constraint | None) -> bool:
    """Whether an extension marker is anywhere in `constraint` but behind an EXCEPT, which hides
    what follows it."""
    if isinstance(constraint, Extensible):
        return True
    if isinstance(constraint, (Union, Intersection)):
        return any(_marked(part) for part in constraint.parts)
    if isinstance(constraint, Except):
        return _marked(constraint.base)
    if isinstance(constraint, (Size, PermittedAlphabet)):
        return _marked(constraint.inner)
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


def _additions(constraint: Constraint | None) -> Constraint | None:
    """What an extensible SIZE constraint's additional elements are, wherever its marker is."""
    if isinstance(constraint, Extensible):
        return constraint.additions
    if isinstance(constraint, Size):
        inner = _additions(constraint.inner)
        return None if inner is None else Size(inner)
    return None


def size_ranges(constraint: Constraint | None) -> tuple:
    """The (low, high) runs of sizes `constraint`'s effective size constraint holds: the extension
    root's in order, then its additions'."""
    return tuple(
        (low or 0, high)
        for part in (constraint, _additions(constraint))
        if part is not None
        for low, high in _per_seen(part, "size").held
    )


def size_carrying(constraint: Constraint | None, count: int) -> int:
    """The smallest size of at least `count` in `constraint`'s effective size constraint: the
    extension root's, then an addition's, or `count` itself where neither has one (X.691 16.3)."""
    for low, high in size_ranges(constraint):
        if high is None or high >= count:
            return max(low, count)
    return count


def is_unsatisfiable(constraint: Constraint | None, universal: int | None = None) -> bool:
    """True when the constraint's value set is provably EMPTY, on the string type `universal` when
    one is given, whose characters a permitted alphabet is made of.

    An empty value set is a static fault in the same family as two SET components sharing
    a tag: no value of the type can ever be written, so every use of it is dead. Verifier
    law R24 rejects it for that reason. Only the arithmetic case is decided here —
    `(10..1)` or an intersection with nothing in common — because deciding emptiness in general
    would require evaluating every constraint form, and a false ACCEPT is much safer than
    a false REJECT for a rule that refuses a schema.
    """
    if constraint is None:
        return False
    if universal is not None and type_alphabet(universal, constraint) == frozenset():
        return True
    if isinstance(constraint, Extensible):
        # The marker says later versions may add values, so the set is not empty even if
        # today's root admits nothing.
        return False
    if not constraint.values() or not constraint.sizes() or _no_real(constraint):
        return True
    if isinstance(constraint, Size):
        low, _ = constraint.size_bounds()
        if low is not None and low < 0:
            return True  # a negative length is unsatisfiable
    alphabet = constraint.alphabet()
    if alphabet is not None and not alphabet:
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
    letters = None if constraint is None else constraint.alphabet()
    if letters is None:
        return None
    return frozenset(ch for ch in letters if char_admitted(universal, ord(ch)))


#: The string types whose characters X.680 relates (Annex B), fewest first: each one's are among
#: the next one's.
_BY_CHARACTERS = (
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
    if contained not in _BY_CHARACTERS:
        return None
    if contained in _BY_CHARACTERS[-2:]:
        return ValueRange(None, None)
    if parent in _BY_CHARACTERS[: _BY_CHARACTERS.index(contained)]:
        return ValueRange(None, None)
    if contained in _BY_CHARACTERS[:2]:
        return SingleValue("".join(chr(c) for c in range(128) if char_admitted(contained, c)))
    return ValueRange(*first_and_last(contained))


def _least_and_greatest(parent: Constraint | None, where: str) -> Bounds:
    """The least and the greatest integer in the extension root of `parent`, None where it has none. Not its bounds:
    those are what an encoding counts from, and an EXCEPT does not move them (X.691 10.3.21)."""
    if parent is None:
        return UNBOUNDED
    root = without_extension(parent)
    low, high = root.value_bounds()
    if (low, high) == UNBOUNDED:
        return UNBOUNDED
    if not is_modelled(root):
        raise Asn1Error(
            f"{where}: `MIN<` or `<MAX` leaves out the end of a type this compiler does not know the values of "
            f"(X.680 51.4)"
        )
    # The root is a union of intervals, each ending at a value it names or beside one it excludes.
    ends = [n for end in _named(root) for n in (end - 1, end, end + 1) if root.permits(n)]
    return (
        (None if low is None else min(ends), None if high is None else max(ends))
        if ends
        else (low, high)
    )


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
    """`constraint` with each MIN and MAX that decides something written as the value it stands for: "as far as the
    parent type allows" (X.680 51.4.4), `parent` being what the type was constrained to before.

    A closed MIN beside an integer decides nothing, since the parent's own bound is intersected with it. Two kinds
    do. One in a FROM stands for a character of string type `universal`: `VisibleString (FROM (MIN.."Z"))` is SPACE
    to Z, six bits a character, and read as no alphabet it was seven. An open one leaves the parent's end out: in
    `INTEGER (0..10) (MIN<..5)` MIN is 0 and the values are 1 to 5, as in any `SIZE (MIN<..5)`, where no size is
    below 0 (51.5); both were read as 0 to 5. Of a REAL, MIN is MINUS-INFINITY and MAX is NOT-A-NUMBER (51.4.2
    NOTE). An end of another kind than the place holds is refused here, before anything counts from it."""

    def go(node, inside: str):
        if isinstance(node, PermittedAlphabet):
            inner = go(node.inner, "alphabet")
            return node if inner is node.inner else PermittedAlphabet(inner)
        if isinstance(node, Size):
            inner = go(node.inner, "size")
            return node if inner is node.inner else Size(inner)
        if isinstance(node, ValueRange) and inside != "alphabet":
            below = node.lower is None and node.lower_open
            above = node.upper is None and node.upper_open
            if not (below or above):
                return node
            if universal == Universal.REAL:
                least, greatest = _least_and_greatest_real(parent, where)
            elif inside == "size":
                least, greatest = 0, None
            else:
                least, greatest = _least_and_greatest(parent, where)
            return ValueRange(
                least if below else node.lower,
                greatest if above else node.upper,
                node.lower_open and not (below and least is None),
                node.upper_open and not (above and greatest is None),
            )
        if isinstance(node, ValueRange):
            if node.lower is not None and node.upper is not None:
                return node
            if node == ValueRange(None, None):
                return node  # every character
            if universal is None:
                raise Asn1Error(
                    f"{where}: MIN or MAX in a permitted alphabet is the parent type's first or "
                    f"last character (X.680 51.4.4), and this type has none"
                )
            first, last = first_and_last(universal)
            before = None if parent is None else type_alphabet(universal, without_extension(parent))
            if before:
                first, last = min(before), max(before)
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

    if constraint is None:
        return None
    misplaced = _misplaced(constraint)
    if misplaced:
        raise Asn1Error(f"{where}: constraint {constraint} {misplaced}")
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


def outside_root(parent: Constraint | None, later: Constraint | None):
    """The first integer `later` names that its parent's extension root does not hold, as a
    one-element tuple, or None: X.680 §50.11 forbids it of a constraint applied to a constrained
    INTEGER. X.691 B.3 works three of them -- `(1..32, ..., 33..128) (1..128)`, `(1..32) (MIN..63)`,
    where MIN is 1, and `(1..32, ..., B) (1..256)`, whatever B holds. The intersection the model
    computed for one is a value set the module's author did not write."""
    if parent is None or later is None:
        return None
    root = without_extension(parent)
    if not is_modelled(root):
        return None

    return next(((value,) for value in _named(later) if not root.permits(value)), None)


def _misplaced(constraint, context: str = "value") -> str | None:
    """What makes the first endpoint or single value of `constraint` one its place cannot hold, or None. A value
    range bounds an integer or a real type (X.680 51.4.2); a SIZE holds integers (51.5); a FROM holds character
    strings, a range's ends one character each (51.4.4 NOTE, 51.7). Misplaced, each was no bound and no alphabet,
    and the type was encoded as an unconstrained one."""
    if isinstance(constraint, ValueRange):
        for end in (constraint.lower, constraint.upper):
            if end is None:
                continue
            if context == "alphabet":
                if not (isinstance(end, str) and len(end) == 1):
                    return (
                        f"bounds a permitted alphabet's range by {shown(end)}, not a string of one "
                        f"character (X.680 51.4.4)"
                    )
            elif isinstance(end, bool) or not isinstance(end, (int, float, Decimal)):
                return (
                    f"bounds a value range by {shown(end)}, not an integer; a value range constrains "
                    f"an integer or real type, or is a permitted alphabet's characters (X.680 "
                    f"51.4.2)"
                )
        return None
    if isinstance(constraint, SingleValue):
        value = constraint.value
        if context == "alphabet" and not isinstance(value, str):
            return (
                f"names {shown(value)} in a permitted alphabet, not a character string (X.680 51.7)"
            )
        if context == "size" and (isinstance(value, bool) or not isinstance(value, int)):
            return f"names the size {shown(value)}, not an integer (X.680 51.5)"
        return None
    if isinstance(constraint, PermittedAlphabet):
        return _misplaced(constraint.inner, "alphabet")
    if isinstance(constraint, Size):
        return _misplaced(constraint.inner, "size")
    if isinstance(constraint, (Union, Intersection)):
        found = (_misplaced(part, context) for part in constraint.parts)
        return next((message for message in found if message), None)
    if isinstance(constraint, Extensible):
        found = _misplaced(constraint.root, context)
        if found is None and constraint.additions is not None:
            found = _misplaced(constraint.additions, context)
        return found
    if isinstance(constraint, Except):
        found = None if constraint.base is None else _misplaced(constraint.base, context)
        return found or _misplaced(constraint.excluded, context)
    return None


def require_satisfiable(
    constraint: Constraint | None, where: str, universal: int | None = None
) -> None:
    """Refuse a constraint the encodings could not be chosen from: one that still carries a name,
    puts a value where it cannot stand, or leaves no value at all. `universal` is the string
    type it is applied to, whose own characters its permitted alphabet is made of."""
    named = references(constraint)
    if named:
        raise Asn1Error(
            f"{where}: constraint {constraint} names {named[0]!a}, a value that was never "
            f"resolved; under PER and OER the constraint decides the octets, so it is "
            f"refused rather than dropped (X.680 51)"
        )
    misplaced = _misplaced(constraint)
    if misplaced:
        raise Asn1Error(f"{where}: constraint {constraint} {misplaced}")
    if is_unsatisfiable(constraint):
        raise Asn1Error(
            f"{where}: constraint {constraint} permits no value at all (X.680 49); a "
            f"type with an empty value set can never be encoded"
        )
    if is_unsatisfiable(constraint, universal):
        raise Asn1Error(
            f"{where}: constraint {constraint} permits no character of {Universal(universal).name} "
            f"(X.680 51.7); a permitted alphabet is made of the parent type's characters"
        )


__all__ = [
    "Bounds",
    "Constraint",
    "Except",
    "Extensible",
    "FromObjects",
    "Intersection",
    "PermittedAlphabet",
    "REAL_COMPONENTS",
    "RealComponents",
    "Size",
    "SingleValue",
    "TypeReference",
    "UNBOUNDED",
    "Union",
    "Unmodelled",
    "ValueRange",
    "ValueReference",
    "cell_admits",
    "closed_ends",
    "contained_characters",
    "effective_size_constraint",
    "effective_value_constraint",
    "is_unsatisfiable",
    "outside_root",
    "references",
    "require_satisfiable",
    "resolve_references",
    "serial",
    "shown",
    "size_carrying",
    "size_ranges",
    "type_alphabet",
]
