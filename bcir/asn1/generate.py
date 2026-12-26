"""IF-3 — schema-driven random values: `random_value(kind, seed)`.

One generator of abstract values, so every rail can be held to every other on the same inputs:
a value is generated once, encoded by each rule on each rail (the Python oracle, the plan
interpreters and their C twins, the codecs `cgen` compiles), decoded back and compared. A
per-rail corpus of hand-written values would test each rail against its author's reading of
the schema; a generated one tests them all against the schema.

**Only values the schema admits.** Every value is a value of its type in this version, as
`admit.violations` reads X.680-X.683, and the IF-3 gate holds the generator to the checker
rather than to itself (a generator that ignores a SIZE is caught by the checker, not by the
generator agreeing with its own idea of the size). An extensible constraint contributes its root
and its additions, never a value of a later version; an extensible enumeration, SEQUENCE or
CHOICE contributes its additions alongside its root.

**Boundary-biased.** Integers favour the ends of their range and the widths where an encoding
changes form (one octet to two, 2^31, 2^63, 2^64); sizes favour their bounds; strings draw on
their whole repertoire, multi-octet and control characters included where the type admits them.
The point is to visit the places a codec gets wrong, uniformly sampling a range of 2^64 values
visits none of them.

**Bounded and deterministic.** `Budget` caps unbounded sizes and recursive depth, so a value of
any type is finite and small; the same `(kind, seed, budget)` gives the same value on every
host and every run (no hash-ordered iteration reaches a choice). A type that admits no value the
generator can reach within its budget -- an unsatisfiable constraint, a recursion with no exit --
is refused with `GenerationRefused` naming why, never answered with a value outside the type.

**Relations are generated consistently.** Where a component relation constraint (X.682 §10.7)
relates an open type or a value to other components, the generator chooses one row of the table for
those, gives them the row's values, and has the open type hold a value of the row's type: whichever
SEQUENCE or SET around it the components are in, and for every relation that names them at once.

**What contains a value contains an abstract one.** An open type whose type a table tells, and a
string with a contents constraint (X.682 §11), are generated as `Contained`, which every encoding
rule writes with its own rules. `random_value` gives one rule's octets in their place, DER's unless
told otherwise; octets of DER are what a value model without a rule carries, and what PER and OER
then relay. An open type whose type nothing tells has octets of that rule from the start.
"""

from __future__ import annotations

import decimal
import math
import random
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import NamedTuple

from . import constraints as _c
from .admit import NUMERIC, PRINTABLE, _in_column, _outside, default_violations, violations
from .codec import NULL, Oid, RelativeOid
from .pdv import reference_violation
from .schema import (
    DER,
    Asn1Type,
    Carrier,
    Choice,
    Component,
    Contained,
    Enclosing,
    OpenType,
    Primitive,
    Reference,
    Relation,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    _contents_rule,
    additions_violation,
    as_contained,
    as_octets,
    default_told,
    flat_components,
    governed,
    has_open_default,
    may_be_absent,
    related_defaults,
    resolve,
    settled_bits,
    told_type,
)
from .tags import Asn1Error, Universal
from .tlv import encode_tlv
from .values import DURATION_ELEMENTS, BitString, base10_value, duration_text


class GenerationRefused(Asn1Error):
    """The generator cannot produce a value of this type within its budget: the type's value set
    is empty, or every value it can reach is refused by a constraint it cannot aim at."""


@dataclass(frozen=True)
class Budget:
    """What bounds a generated value. Each cap applies only where the schema sets no smaller one;
    a SIZE that demands more than the cap is honoured up to its lower bound and refused beyond
    it, never silently shortened below what the type requires."""

    #: How many recursive references one value passes through. Past it, every choice goes the
    #: way that ends the recursion: an absent OPTIONAL, an empty SEQUENCE OF, a non-recursive
    #: alternative.
    depth: int = 4
    #: Elements in a SEQUENCE OF or SET OF whose SIZE leaves the count open.
    items: int = 3
    #: Characters or octets in a string whose SIZE leaves the length open.
    length: int = 10
    #: Bits in a BIT STRING whose SIZE leaves the length open.
    bits: int = 40
    #: The chance an OPTIONAL component, or an extension addition, is present.
    present: float = 0.5
    #: Attempts at one constrained value before the type is refused.
    attempts: int = 64


DEFAULT_BUDGET = Budget()

#: Integers at which encodings change form: octet widths in both signs, and the 2^63/2^64 edge
#: of a C `int64_t`/`uint64_t`, where a native codec most often truncates (test_c_emit.py's
#: `2**64 + 7` was such a value).
_EDGES = sorted(
    {e for k in range(1, 10) for e in (1 << (8 * k - 1), (1 << (8 * k - 1)) - 1, 1 << (8 * k))}
    | {0, 1, 2, 127, 128, 255, 256, 65535, 65536, (1 << 63) - 1, 1 << 63, (1 << 64) - 1, 1 << 64}
)

#: Characters a string of a large repertoire draws on: ASCII graphics, the XML/JSON escapes and
#: controls, Latin-1, Greek, CJK and astral planes, so every width of UTF-8 and UTF-16 appears.
_WIDE = (
    [chr(c) for c in range(0x20, 0x7F)]
    + ["\t", "\n", "\r", "\x00", "\x1f", "\x7f", "<", ">", "&", '"', "'", "\\", "/"]
    + [chr(c) for c in (0xA0, 0xE9, 0xFF, 0x3B1, 0x416, 0x2028, 0x4E2D, 0xFFFD, 0xFEFF)]
    + [chr(c) for c in (0x10000, 0x1F600, 0x10FFFF)]
)


def _repertoire(universal: int) -> list[str]:
    """The characters a string of `universal` may hold, as a sorted list (deterministic)."""
    if universal == Universal.NUMERIC_STRING:
        return sorted(NUMERIC)
    if universal == Universal.PRINTABLE_STRING:
        return sorted(PRINTABLE)
    if universal == Universal.VISIBLE_STRING:
        return [chr(c) for c in range(0x20, 0x7F)]
    if universal == Universal.IA5_STRING:
        return [chr(c) for c in range(0x80)]
    if universal in (Universal.TELETEX_STRING, Universal.VIDEOTEX_STRING):
        return [chr(c) for c in range(0x100)]
    if universal == Universal.BMP_STRING:
        return [ch for ch in _WIDE if ord(ch) <= 0xFFFD]
    return list(_WIDE)


class _Reach(NamedTuple):
    """An open type or a value in a type, and what relates it to components around that type."""

    relation: "OpenType | Relation"
    #: How many SEQUENCE and SET types up from the innermost one around the type each of
    #: `relation.governing` begins; one in the type itself has a negative one.
    levels: tuple[int, ...]
    #: The names that lead to it, down from the innermost SEQUENCE or SET around; None through a list
    #: or a string.
    own: tuple[str, ...] | None
    #: Whether a value of the type can be without it.
    spare: bool


class _Gen:
    def __init__(self, rng: random.Random, budget: Budget, rule: Carrier = DER) -> None:
        self.rng = rng
        self.budget = budget
        #: Whose octets an open type has here that no table tells the type of.
        self.rule = rule
        self.depth = 0
        self.reached: dict[int, tuple] = {}  # id(type) -> (type, reaching(type))

    # -- entry --

    def value(self, kind: Asn1Type, around: Enclosing | None, fixed: dict | None = None):
        """A value of `kind`, in the SEQUENCE and SET values `around` it. `fixed` has the values of the
        components that relations name in it, by the names that lead to each."""
        if fixed and () in fixed:
            return fixed[()]
        if isinstance(kind, Reference):
            if self.depth >= self.budget.depth + 8:
                raise GenerationRefused(
                    f"{kind.target_name}: the recursion has no exit within the budget"
                )
            self.depth += 1
            try:
                return self.value(kind.resolved(), around, fixed)
            finally:
                self.depth -= 1
        if getattr(kind, "table_values", None) is not None:
            cells = self.cells(kind, around)
            if cells:
                return self.constrained(kind, lambda: self.from_cell(kind, cells))
        if isinstance(kind, Primitive):
            return self.constrained(kind, lambda: self.primitive(kind, around))
        if isinstance(kind, (Sequence, Set)):
            return self.record(kind, around, fixed or {})
        if isinstance(kind, (SequenceOf, SetOf)):
            return self.collection(kind, around)
        if isinstance(kind, Choice):
            return self.choice(kind, around, fixed or {})
        if isinstance(kind, OpenType):
            return self.open_type(kind, around)
        raise GenerationRefused(f"{type(kind).__name__}: no generator for this type")

    def cells(self, kind: Asn1Type, around: Enclosing | None) -> tuple:
        """The cells that a value of a value field, of the type `kind`, is of: those of its column of an
        object set (X.682 10.6 b, c), in the rows that the components it is related to select
        (10.20). None where the set is extensible and has no object for it: any value then."""
        cells, extensible = kind.table_values, kind.table_extensible
        if kind.table_relation is not None:
            rows = self.rows(kind.table_relation, kind.name, around)
            column = kind.table_relation.field
            extensible = extensible and not rows
            cells = tuple(row[column] for row in rows if column in row)
        if not cells and not extensible:
            raise GenerationRefused(f"{kind.name}: no object of its table's set gives it a value")
        return cells

    def rows(self, relation, name: str, around: Enclosing | None) -> tuple[dict, ...]:
        """The rows that the components `relation` names select, by the values those have."""
        pairs = governed(relation, around)
        if pairs is None:
            raise GenerationRefused(f"{name}: a component it is related to is absent (X.682 10.18)")
        return relation.table.select(pairs)

    def exhausted(self) -> bool:
        return self.depth >= self.budget.depth

    def from_cell(self, kind: Asn1Type, cells):
        """A value of `kind` that one of `cells`, a column of a table, has: the cell, or a value of the
        value set it is."""
        cell = cells[self.rng.randrange(len(cells))]
        if not isinstance(cell, _c.Constraint):
            return cell if isinstance(resolve(kind), Primitive) else as_contained(kind, cell, DER)
        kind = replace(
            resolve(kind), table_values=None, table_extensible=False, table_relation=None
        )
        if not isinstance(kind, (Primitive, SequenceOf, SetOf)):
            for _ in range(self.budget.attempts):
                value = self.value(kind, None)
                if _in_column((cell,), value):
                    return value
            raise GenerationRefused(
                f"{kind.name}: no value of {cell} within {self.budget.attempts} attempts"
            )
        both = cell if kind.constraint is None else _c.Intersection((kind.constraint, cell))
        return self.value(replace(kind, constraint=both), None)

    def constrained(self, kind: Asn1Type, propose):
        """Propose until the checker admits the value: a constraint the proposal does not aim at
        exactly (an intersection, a union with holes) is satisfied by search, and a type none of
        `attempts` proposals satisfy is refused."""
        last = None
        for _ in range(self.budget.attempts):
            candidate = propose()
            problems = violations(kind, candidate, self.rule)
            if not problems:
                return candidate
            last = problems[0]
        raise GenerationRefused(
            f"{kind.name}: no value within {self.budget.attempts} attempts ({last})"
        )

    # -- primitives --

    def primitive(self, kind: Primitive, around: Enclosing | None):
        u = kind.universal
        if kind.contains is not None:  # X.682 11.4; what is in it can be related to what is around
            outside, self.rule = self.rule, _contents_rule(kind, self.rule) or self.rule
            try:
                return Contained(self.value(kind.contains, around))
            finally:
                self.rule = outside
        if u == Universal.BOOLEAN:
            single = self.pick_single(kind.constraint, bool)
            return single if single is not None else self.rng.random() < 0.5
        if u == Universal.INTEGER:
            return self.integer(kind.constraint)
        if u == Universal.ENUMERATED:
            numbers = [number for _name, number in kind.enum_items()]
            if not numbers:
                return self.integer(kind.constraint)
            return numbers[self.rng.randrange(len(numbers))]
        if u == Universal.NULL:
            return NULL
        if u == Universal.REAL:
            return self.real(kind.constraint)
        if u == Universal.BIT_STRING:
            return settled_bits(kind, self.bits(kind.constraint))
        if u == Universal.OCTET_STRING:
            return bytes(
                self.rng.randrange(256)
                for _ in range(self.size(kind.constraint, self.budget.length))
            )
        if u in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):
            relative = u == Universal.RELATIVE_OID
            single = self.pick_single(kind.constraint, tuple)
            arcs = single if single is not None else self.arcs(relative=relative)
            return RelativeOid(arcs) if relative else Oid(arcs)
        if u == Universal.UTC_TIME:
            return self.instant(utc=True)
        if u == Universal.GENERALIZED_TIME:
            return self.instant(utc=False)
        if u == Universal.DATE:
            y, mo, d = self.date()
            return f"{y:04d}-{mo:02d}-{d:02d}"
        if u == Universal.TIME_OF_DAY:
            h, mi, s = self.clock_of_day()
            return f"{h:02d}:{mi:02d}:{s:02d}"
        if u == Universal.DATE_TIME:
            (y, mo, d), (h, mi, s) = self.date(), self.clock_of_day()
            return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}"
        if u == Universal.DURATION:
            return self.duration()
        if u in (Universal.OID_IRI, Universal.RELATIVE_OID_IRI):
            arcs = "/".join(self.iri_arc() for _ in range(self.rng.randint(1, 5)))
            return f"/{arcs}" if u == Universal.OID_IRI else arcs
        if u in (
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
        ):
            return self.string(u, kind.constraint)
        raise GenerationRefused(f"{kind.name}: UNIVERSAL {u} has no generator (X.680 38 settings)")

    def integer(self, constraint) -> int:
        single = self.pick_single(constraint, int)
        if single is not None:
            return single
        (low, high), _ext = _c.root_value_bounds(constraint)
        if isinstance(constraint, _c.Extensible) and constraint.additions is not None:
            if self.rng.random() < 0.25:
                (low, high), _ = _c.root_value_bounds(constraint.additions)
        return self.in_range(low, high)

    def pick_single(self, constraint, kind):
        """A SingleValue of `kind` from the constraint's root or additions, some of the time: a
        union of single values (`(1 | 3 | 7)`, `(id-a | id-b)`) has holes no range or random
        proposal aims at."""
        singles = [v for v in _singles(constraint) if _of_kind(v, kind)]
        if singles and self.rng.random() < 0.7:
            return singles[self.rng.randrange(len(singles))]
        return None

    def in_range(self, low: int | None, high: int | None) -> int:
        rng = self.rng
        if low is not None and high is not None:
            if low >= high:
                return low
            edges = [low, high, low + 1, high - 1, (low + high) // 2]
            edges += [e for e in _EDGES if low <= e <= high] + [
                -e for e in _EDGES if low <= -e <= high
            ]
            if rng.random() < 0.6:
                return edges[rng.randrange(len(edges))]
            span = high - low
            if span.bit_length() > 24 and rng.random() < 0.5:
                return low + rng.getrandbits(rng.randrange(1, span.bit_length())) % (span + 1)
            return rng.randint(low, high)
        magnitude = self.magnitude()
        if low is not None:
            return low + magnitude
        if high is not None:
            return high - magnitude
        return magnitude if rng.random() < 0.5 else -magnitude

    def magnitude(self) -> int:
        rng = self.rng
        roll = rng.random()
        if roll < 0.3:
            return rng.randrange(4)
        if roll < 0.7:
            return _EDGES[rng.randrange(len(_EDGES))]
        return rng.getrandbits(rng.randrange(1, 130))

    def size(self, constraint, cap: int) -> int:
        """A length for a string or collection: its SIZE's root bounds (or additions), biased to
        the ends, with an open upper end capped at `cap` above the lower one."""
        single = None
        sizes: list[int] = []

        def collect(c) -> None:
            if isinstance(c, _c.Size):
                inner = c.inner
                stack = [inner]
                while stack:
                    item = stack.pop()
                    if isinstance(item, _c.SingleValue) and isinstance(item.value, int):
                        sizes.append(item.value)
                    elif isinstance(item, (_c.Union, _c.Intersection)):
                        stack.extend(item.parts)
                    elif isinstance(item, _c.Extensible):
                        stack.append(item.root)
                        if item.additions is not None:
                            stack.append(item.additions)
                    elif isinstance(item, _c.Except) and item.base is not None:
                        stack.append(item.base)
            elif isinstance(c, (_c.Union, _c.Intersection)):
                for part in c.parts:
                    collect(part)
            elif isinstance(c, _c.Extensible):
                collect(c.root)
                if c.additions is not None:
                    collect(c.additions)
            elif isinstance(c, _c.Except) and c.base is not None:
                collect(c.base)

        collect(constraint)
        if sizes and self.rng.random() < 0.5:
            single = sizes[self.rng.randrange(len(sizes))]
            return single
        (low, high), _ = _c.root_size_bounds(constraint)
        if isinstance(constraint, _c.Extensible) and constraint.additions is not None:
            if self.rng.random() < 0.25:
                (low, high), _ = _c.root_size_bounds(constraint.additions)
        low = 0 if low is None else max(low, 0)
        top = low + cap if high is None else min(high, low + max(cap, 4))
        if top <= low:
            return low
        choices = [low, top, low + 1, top - 1]
        if self.rng.random() < 0.5:
            return choices[self.rng.randrange(len(choices))]
        return self.rng.randint(low, top)

    def string(self, universal: int, constraint) -> str:
        literal = self.pick_single(constraint, str)
        if literal is not None:
            return literal
        alphabet = self.alphabet(constraint)
        if alphabet is None:
            alphabet = _repertoire(universal)
        else:
            allowed = (
                set(_repertoire(universal))
                if universal
                not in (
                    Universal.UTF8_STRING,
                    Universal.UNIVERSAL_STRING,
                    Universal.GRAPHIC_STRING,
                    Universal.GENERAL_STRING,
                    Universal.OBJECT_DESCRIPTOR,
                )
                else None
            )
            alphabet = [ch for ch in alphabet if allowed is None or ch in allowed]
        if not alphabet:
            raise GenerationRefused(f"UNIVERSAL {universal}: the permitted alphabet is empty")
        n = self.size(constraint, self.budget.length)
        return "".join(alphabet[self.rng.randrange(len(alphabet))] for _ in range(n))

    def alphabet(self, constraint) -> list[str] | None:
        """The characters a FROM in `constraint` permits (root or additions), sorted."""
        found: list[frozenset] = []

        def collect(c) -> None:
            if isinstance(c, _c.PermittedAlphabet):
                inner = c.inner
                pool = _c.without_extension(inner)
                letters = _c._alphabet_of(pool)
                if isinstance(inner, _c.Extensible) and inner.additions is not None:
                    more = _c._alphabet_of(_c.without_extension(inner.additions))
                    if letters is not None and more is not None:
                        letters = letters | more
                if letters is not None:
                    found.append(letters)
            elif isinstance(c, (_c.Union, _c.Intersection)):
                for part in c.parts:
                    collect(part)
            elif isinstance(c, _c.Extensible):
                collect(c.root)
            elif isinstance(c, _c.Except) and c.base is not None:
                collect(c.base)

        collect(constraint)
        if not found:
            return None
        result = found[0]
        for item in found[1:]:
            result = result & item if isinstance(constraint, _c.Intersection) else result | item
        return sorted(result)

    def bits(self, constraint) -> BitString:
        n = self.size(constraint, self.budget.bits)
        octets = bytearray(self.rng.getrandbits(8) for _ in range((n + 7) // 8))
        unused = (8 - n % 8) % 8
        if unused and octets:
            octets[-1] &= 0xFF ^ ((1 << unused) - 1)
        return BitString(bytes(octets), unused)

    def real(self, constraint=None) -> float | Decimal:
        """A REAL aimed at one of the elements its constraint is written of, or any at all: the
        checker holds it to the rest (`constrained`)."""
        rng = self.rng
        aims = [one for one in _elements(constraint) if _bounds_a_real(one)]
        if aims:
            one = aims[rng.randrange(len(aims))]
            if isinstance(one, _c.SingleValue):
                return one.value
            return (
                self.real_spelt(one)
                if isinstance(one, _c.RealComponents)
                else self.real_between(one)
            )
        roll = rng.random()
        if roll < 0.15:
            specials = (0.0, -0.0, 1.0, -1.0, 0.5, float("inf"), float("-inf"), float("nan"))
            return specials[rng.randrange(len(specials))]
        if roll < 0.3:
            return float(rng.randrange(-(1 << 20), 1 << 20))
        if roll < 0.4:
            tiny = (5e-324, 2.2250738585072014e-308, 1.7976931348623157e308)
            return tiny[rng.randrange(len(tiny))] * (1 if rng.random() < 0.5 else -1)
        if roll < 0.55:  # a base-10 value: up to 30 digits, and past binary64's range now and then
            digits = rng.randrange(1, 10 ** rng.randrange(1, 31))
            sign = "-" if rng.random() < 0.5 else ""
            return base10_value(f"{sign}{digits}E{rng.randrange(-400, 400)}")
        return rng.uniform(-1e6, 1e6) * 2.0 ** rng.randrange(-60, 60)

    def clock_of_day(self) -> tuple[int, int, int]:
        """A TIME-OF-DAY's clock, which has a midnight that ends the day and a leap second (X.691
        32.3.7), where a UTCTime's and a GeneralizedTime's have not."""
        roll = self.rng.random()
        if roll < 0.05:
            return 24, 0, 0
        h, mi, s = self.clock()
        return h, mi, 60 if roll < 0.1 else s

    def duration(self) -> str:
        """A DURATION: weeks alone, or some of the other elements, the last of them with a fraction
        now and then, and each number at an end of its small range, inside it or past it."""
        rng = self.rng
        elements = [e for e in DURATION_ELEMENTS if e != "weeks" and rng.random() < 0.5]
        if not elements:
            elements = ["weeks"]

        def number() -> str:
            wide = 10 ** rng.randrange(1, 12)
            return str(rng.choice((1, 15, 16, 31, 32, 63, 64, rng.randrange(1, 100), wide)))

        parts = [(element, number(), "") for element in elements]
        element, digits, _ = parts[-1]
        fraction = ""
        if rng.random() < 0.3:
            fraction = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 6)))
        parts[-1] = (element, "0" if rng.random() < 0.2 else digits, fraction)
        return duration_text(parts)

    def iri_arc(self) -> str:
        if self.rng.random() < 0.3:
            return str(self.rng.randrange(1 << self.rng.randrange(1, 40)))
        letters = "abcXYZ019-._~\u00e9\u65e5\U00020000"
        label = "".join(self.rng.choice(letters) for _ in range(self.rng.randint(1, 8)))
        return f"a{label}"  # a label of digits alone would be a number, with no leading zero

    def real_spelt(self, listed) -> float | Decimal:
        """A REAL that a mantissa, a base and an exponent of a component list spell, each of them an
        end of what the list holds now and then: a binary32 bound yields binary32 values from the
        least subnormal to the greatest finite."""
        rng = self.rng
        mantissas, bases, exponents = listed.spellings()
        for _ in range(self.budget.attempts):
            base = bases[rng.randrange(len(bases))]
            mantissa = self.in_range(*mantissas[rng.randrange(len(mantissas))])
            low, high = exponents[rng.randrange(len(exponents))]
            most = 1023 if base == 2 else 400
            low = min(-most, high) if low is None and high is not None else low
            low, high = -most if low is None else low, max(most, low or 0) if high is None else high
            exponent = self.in_range(low, high)
            try:
                if base == 10:
                    return base10_value(f"{mantissa}E{exponent}")
                value = math.ldexp(float(mantissa), exponent)
            except (Asn1Error, OverflowError):
                continue  # past what this model holds, as a value of the type may be
            if value:
                return value
        raise GenerationRefused(f"no REAL value that this model holds within {listed}")

    def real_between(self, one) -> float | Decimal:
        """A REAL of a range: an end of it, a value that is no number, or a number between the ends
        with few digits or many, in either base."""
        rng = self.rng
        ends = [end for end in (one.lower, one.upper) if end is not None]
        if rng.random() < 0.3:
            return rng.choice([*ends, 0.0, -0.0, math.inf, -math.inf, math.nan])
        exact = decimal.Context(prec=60, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN, traps=[])
        low, high = (
            None if end is None or not Decimal(end).is_finite() else Decimal(end)
            for end in (one.lower, one.upper)
        )
        wide = Decimal(10**6)
        if low is None:
            low = exact.subtract(high, max(exact.abs(high), wide)) if high is not None else -wide
        if high is None:
            high = exact.add(low, max(exact.abs(low), wide))
        part = Decimal(rng.random()).scaleb(-rng.randrange(20) if rng.random() < 0.3 else 0, exact)
        at = exact.add(low, exact.multiply(exact.subtract(high, low), part))
        digits = rng.choice((1, 2, 5, 17, 40))
        rounded = decimal.Context(
            prec=digits, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN, traps=[]
        ).plus(at)
        if rng.random() < 0.5:
            fraction, exponent = math.frexp(float(at))
            bits = min(53, 3 * digits)
            if not math.isfinite(fraction):
                return fraction
            return math.ldexp(round(math.ldexp(fraction, bits)), exponent - bits)
        sign, figures, exponent = rounded.as_tuple()
        try:
            return base10_value(f"{'-' * sign}{''.join(map(str, figures))}E{exponent}")
        except Asn1Error:
            return ends[0]  # past the exponents this model holds, beside an end of the range

    def arcs(self, *, relative: bool) -> list[int]:
        rng = self.rng
        out: list[int] = []
        if not relative:
            first = rng.randrange(3)
            second = rng.randrange(40) if first < 2 else self.small_arc()
            out = [first, second]
        count = rng.randrange(1 if relative else 0, 6)
        out += [self.small_arc() for _ in range(count)]
        return out

    def small_arc(self) -> int:
        roll = self.rng.random()
        if roll < 0.6:
            return self.rng.randrange(200)
        if roll < 0.9:
            return (127, 128, 16383, 16384, 2097151, 2097152, (1 << 32) - 1, 1 << 32)[
                self.rng.randrange(8)
            ]
        return self.rng.getrandbits(self.rng.randrange(1, 100))

    def date(self) -> tuple[int, int, int]:
        y = (
            self.rng.choice((1950, 1999, 2000, 2024, 2049, 2050, 2099, 2400))
            if self.rng.random() < 0.3
            else self.rng.randrange(1950, 2100)
        )
        mo = self.rng.randrange(1, 13)
        days = (
            31,
            29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28,
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        )
        return y, mo, self.rng.randrange(1, days[mo - 1] + 1)

    def clock(self) -> tuple[int, int, int]:
        return self.rng.randrange(24), self.rng.randrange(60), self.rng.randrange(60)

    def instant(self, *, utc: bool) -> str:
        """The DER spelling of an instant (X.690 §11.7-§11.8): UTC, seconds present, and for
        GeneralizedTime a fraction without trailing zeros. The checker admits every X.680
        spelling; the generator produces the one every canonical rule can carry."""
        y, mo, d = self.date()
        h, mi, s = self.clock()
        if utc:
            y = min(max(y, 1950), 2049)
            return f"{y % 100:02d}{mo:02d}{d:02d}{h:02d}{mi:02d}{s:02d}Z"
        text = f"{y:04d}{mo:02d}{d:02d}{h:02d}{mi:02d}{s:02d}"
        if self.rng.random() < 0.3:
            frac = str(self.rng.randrange(1, 1000)).rjust(3, "0").rstrip("0")
            text += "." + frac
        return text + "Z"

    # -- constructed --

    def record(self, kind, around: Enclosing | None, fixed: dict) -> dict:
        components = flat_components(kind.components)
        for _ in range(self.budget.attempts):
            chosen = self.choose_rows(kind, around, fixed)
            within: dict = {}  # component -> what is chosen in it, by the names down from there
            for path, value in chosen.items():
                within.setdefault(path[0], {})[path[1:]] = value
            named = {path[0] for reach in self.here(kind) for path in _from_here(reach)}
            # What a relation is on needs the values of the components it names, so these are there
            # first: as far as they are chosen, and then whole.
            made = {c.name: _part(c.type, within[c.name]) for c in components if c.name in within}
            here = Enclosing(kind, made, around)
            present = set()
            for comp in sorted(
                components, key=lambda c: (c.name not in within, c.name not in named)
            ):
                may_go = may_be_absent(comp) and self.at_default(kind, comp, here) is None
                if comp.name not in within and may_go:
                    if self.exhausted() or self.rng.random() >= self.budget.present:
                        if comp.has_default and self.rng.random() < 0.3:
                            given = self.default(comp, here)
                            made.update(given)
                            present.update(given)
                        continue
                    if comp.has_default and self.rng.random() < 0.2:
                        given = self.default(comp, here)
                        made.update(given)
                        present.update(given)
                        continue
                try:
                    made[comp.name] = self.value(comp.type, here, within.get(comp.name))
                except GenerationRefused:  # no value of it is here, but one without it may be
                    if comp.name in within or not may_be_absent(comp):
                        raise
                    continue
                present.add(comp.name)
            out = {c.name: made[c.name] for c in components if c.name in present}
            broken = additions_violation(kind, out, rule=self.rule, around=around)
            broken = broken or reference_violation(kind, out)
            for comp in related_defaults(kind):
                if comp.name not in out:
                    here = Enclosing(kind, out, around)
                    broken = broken or self.at_default(kind, comp, here)
            if broken is None:
                return out
        raise GenerationRefused(f"{kind.name}: no value found; the last had this fault: {broken}")

    def at_default(self, kind, comp: Component, here: Enclosing) -> str | None:
        """Why `comp`, a component of `kind`, cannot be left out of `here` and so be at its DEFAULT there,
        which a component relation has it be with some values around it and not with others; or None."""
        if not any(comp is one for one in related_defaults(kind)):
            return None
        return next(iter(default_violations(comp, here, self.rule)), None)

    def default(self, comp: Component, here: Enclosing) -> dict:
        """The DEFAULT of `comp`, a component of `here`, by its name, as this generator has a value: what an
        open type in it has, which the module has in DER, as a value too. Nothing where no table tells of
        which type that is, for then a value for every rule can only leave the component out."""
        if not has_open_default(here.kind, comp):
            return {comp.name: comp.default}
        if not default_told(comp, here):
            return {}
        return {comp.name: as_contained(comp.type, comp.default, DER, around=here)}

    def collection(self, kind, around: Enclosing | None) -> list:
        cap = 0 if self.exhausted() else self.budget.items
        for _ in range(self.budget.attempts):
            n = self.size(kind.constraint, cap)
            outside = _outside(kind.constraint, [None] * n)
            if outside is None:
                try:
                    return [self.value(kind.element, around) for _ in range(n)]
                except GenerationRefused:  # no element is a value here, but no element may be one
                    if _outside(kind.constraint, []) is not None:
                        raise
                    return []
        raise GenerationRefused(
            f"{kind.name}: no length within {self.budget.attempts} attempts ({n} is {outside})"
        )

    def choice(self, kind: Choice, around: Enclosing | None, fixed: dict):
        alternatives = list(flat_components(kind.alternatives))
        if not alternatives:
            raise GenerationRefused(f"{kind.name}: a CHOICE without alternatives has no value")
        if fixed:  # `choose_rows` has them all in one alternative
            name = next(iter(fixed))[0]
            alt = next(alt for alt in alternatives if alt.name == name)
            return name, self.value(alt.type, around, {p[1:]: v for p, v in fixed.items()})
        order = list(range(len(alternatives)))
        self.rng.shuffle(order)
        if self.exhausted():  # prefer an alternative that does not recurse
            order.sort(key=lambda i: _recurses(alternatives[i].type))
        last = None
        for i in order:
            alt = alternatives[i]
            try:
                return (alt.name, self.value(alt.type, around))
            except GenerationRefused as exc:
                last = exc
        raise GenerationRefused(f"{kind.name}: no alternative has a value ({last})")

    def open_type(self, kind: OpenType, around: Enclosing | None):
        table = kind.table
        if table is None:
            return self.anything()
        rows = self.rows(kind, kind.name, around) if kind.governing else table.rows
        typed = [row for row in rows if _types(kind, row)]
        if not typed:
            if table.extensible and not rows:
                return self.anything()  # an object that this version does not know
            raise GenerationRefused(
                f"{kind.name}: its table has no row here that sets {kind.value_field or kind.field}, "
                f"so no value of it exists (X.682 10.6, 10.20)"
            )
        row = typed[self.rng.randrange(len(typed))]
        of = row[kind.field]
        if kind.value_field is not None:  # a variable-type value field: the value its object has
            value = self.from_cell(of, (row[kind.value_field],))
        else:
            value = self.value(of, None)
        if told_type(kind, around) is not None:
            return Contained(value)
        # A simple table constraint tells no type, nor do rows that differ in it: then it is octets.
        return self.rule.encode(of, value)

    def anything(self) -> bytes:
        """Any one complete encoding, where no type is told. An INTEGER is the simplest value whose
        octets every rule carries."""
        return self.rule.encode(Primitive(Universal.INTEGER), self.in_range(None, None))

    # -- relations (X.682 10.7) --

    def reaching(self, kind: Asn1Type) -> tuple[_Reach, ...]:
        """What is in `kind` that a relation relates to components around it. A type of its own name is
        a scope of its own, out of which none reaches."""
        known = self.reached.get(id(kind))
        if known is not None:
            return known[1]
        out: list[_Reach] = []
        relation = kind if isinstance(kind, OpenType) else getattr(kind, "table_relation", None)
        if relation is not None and relation.table is not None and relation.governing:
            levels = relation.governing_levels or (0,) * len(relation.governing)
            out.append(_Reach(relation, tuple(levels), (), False))
        if isinstance(kind, Primitive) and kind.contains is not None:
            out += [one._replace(own=None) for one in self.reaching(kind.contains)]
        elif isinstance(kind, (SequenceOf, SetOf)):
            spare = _outside(kind.constraint, []) is None
            for one in self.reaching(kind.element):
                out.append(one._replace(own=None, spare=one.spare or spare))
        elif isinstance(kind, Choice):
            alternatives = flat_components(kind.alternatives)
            spare = len(alternatives) > 1
            out += [one._replace(spare=one.spare or spare) for one in self.members(alternatives)]
        elif isinstance(kind, (Sequence, Set)):
            for one in self.here(kind):
                if max(one.levels) > 0:
                    out.append(one._replace(levels=tuple(level - 1 for level in one.levels)))
        self.reached[id(kind)] = (kind, tuple(out))
        return tuple(out)

    def members(self, components) -> list[_Reach]:
        return [
            one._replace(own=None if one.own is None else (comp.name, *one.own))
            for comp in components
            for one in self.reaching(comp.type)
        ]

    def here(self, kind) -> list[_Reach]:
        """What is in the SEQUENCE or SET `kind` that a relation relates to components of it, or to
        ones further out. One with a DEFAULT has a value there also when it is left out."""
        return [
            one._replace(spare=one.spare or (may_be_absent(comp) and not comp.has_default))
            for comp in flat_components(kind.components)
            for one in self.members((comp,))
        ]

    def choose_rows(self, kind, around: Enclosing | None, fixed: dict) -> dict:
        """`fixed`, with the values that components of the SEQUENCE or SET `kind` have, by the names
        that lead to them, in one row for each relation that names any."""
        reaching = [reach for reach in self.here(kind) if _from_here(reach)]
        if not reaching:
            return fixed
        named = {path for reach in reaching for path in _from_here(reach)}
        for _ in range(self.budget.attempts):
            self.rng.shuffle(reaching)
            chosen, missed = dict(fixed), None
            for reach in sorted(reaching, key=lambda one: one.spare):
                if reach.spare and self.rng.random() < 0.1:
                    continue  # what it is on may be absent, and then its components are free
                if not self.choose_row(kind, around, chosen, named, reach) and not reach.spare:
                    missed = reach.relation
                    break
            if missed is None:
                return chosen
        raise GenerationRefused(
            f"{kind.name}: no row of a table has values for {', '.join(map('.'.join, missed.governing))} "
            f"and a {missed.field} (X.682 10.20)"
        )

    def choose_row(self, kind, around, chosen: dict, named: set, reach: _Reach) -> bool:
        """Add to `chosen` what one row gives the components that `reach` relates to. False where no row
        has all of them, and what the relation is on."""
        relation = reach.relation
        wanted = []  # the components of `kind`, and their columns
        rows = list(relation.table.rows)
        for path, column, level in zip(relation.governing, relation.governing_fields, reach.levels):
            rows = [row for row in rows if column in row]
            if level == 0:
                wanted.append((path, column))
            elif level > 0:  # further out: its value is there, or was chosen
                one = replace(
                    relation,
                    governing=(path,),
                    governing_fields=(column,),
                    governing_levels=(level - 1,),
                )
                pairs = governed(one, around)
                if pairs is None:
                    return False
                rows = [row for row in rows if _c.cell_admits(row[column], pairs[0][1])]
        if isinstance(relation, OpenType):
            rows = [row for row in rows if _types(relation, row)]
        else:
            rows = [row for row in rows if relation.field in row]
            if reach.own in named:  # another relation names what this one is on
                wanted.append((reach.own, relation.field))
        self.rng.shuffle(rows)
        for row in rows:
            new = dict(chosen)
            if all(self.choose_value(kind, new, path, row[column]) for path, column in wanted):
                chosen.update(new)
                return True
        return relation.table.extensible  # an object that this version does not know

    def choose_value(self, kind, chosen: dict, path: tuple[str, ...], cell) -> bool:
        """Have the component of `kind` that `path` leads to be of the `cell` of a table."""
        if path in chosen:
            return _c.cell_admits(cell, chosen[path])
        for at, name in enumerate(path):
            kind = resolve(kind)
            if isinstance(kind, Choice):
                if any(p[:at] == path[:at] and p[at] != name for p in chosen if len(p) > at):
                    return False  # another alternative of it is chosen
                components = kind.alternatives
            else:
                components = kind.components
            kind = next(c.type for c in flat_components(components) if c.name == name)
        try:
            value = self.from_cell(kind, (cell,))
        except GenerationRefused:
            return False
        if violations(kind, value, self.rule):  # it has another constraint than the table's
            return False
        chosen[path] = value
        return True


def _from_here(reach: _Reach) -> list[tuple[str, ...]]:
    """The components that `reach` relates to which are of the SEQUENCE or SET around it."""
    return [path for path, level in zip(reach.relation.governing, reach.levels) if level == 0]


def _part(kind: Asn1Type, chosen: dict):
    """A value of `kind` as far as it is `chosen`: values by the names that lead to each."""
    if () in chosen:
        return chosen[()]
    kind = resolve(kind)
    components = kind.alternatives if isinstance(kind, Choice) else kind.components
    within: dict = {}
    for path, value in chosen.items():
        within.setdefault(path[0], {})[path[1:]] = value
    parts = {
        comp.name: _part(comp.type, within[comp.name])
        for comp in flat_components(components)
        if comp.name in within
    }
    return next(iter(parts.items())) if isinstance(kind, Choice) else parts


def _types(kind: OpenType, row: dict) -> bool:
    """Whether `row` gives the open type `kind` a type, and the value it is to have where it is the
    type of a value field."""
    return kind.field in row and (kind.value_field is None or kind.value_field in row)


def _elements(constraint) -> list:
    """The elements the root and the additions of a constraint are written of, inside no other and
    not excluded by one."""
    out: list = []
    stack = [constraint]
    while stack:
        c = stack.pop()
        if isinstance(c, (_c.Union, _c.Intersection)):
            stack.extend(reversed(c.parts))
        elif isinstance(c, _c.Extensible):
            stack.extend(part for part in (c.additions, c.root) if part is not None)
        elif isinstance(c, _c.Except):
            stack.append(c.base)
        elif c is not None:
            out.append(c)
    return out


def _singles(constraint) -> list:
    """The single values among those elements: not one under SIZE or FROM, where a single value is a
    length or a set of characters."""
    return [one.value for one in _elements(constraint) if isinstance(one, _c.SingleValue)]


def _bounds_a_real(one) -> bool:
    if isinstance(one, _c.SingleValue):
        return isinstance(one.value, (float, Decimal))
    if isinstance(one, _c.ValueRange):
        return one.lower is not None or one.upper is not None
    return isinstance(one, _c.RealComponents)


def _of_kind(value, kind) -> bool:
    if kind is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if kind is tuple:
        return isinstance(value, (tuple, list)) and all(isinstance(a, int) for a in value)
    return isinstance(value, kind)


def _recurses(kind) -> bool:
    return isinstance(kind, Reference) or (
        isinstance(kind, (SequenceOf, SetOf)) and isinstance(kind.element, Reference)
    )


def der_seeds(modules: dict, *, per_type: int = 1, max_len: int = 8192, limit: int = 600):
    """IF-3's fuzz seeds: the DER encoding of `random_value(kind, seed)` for every type of every
    module in `modules` (`source/name` -> `LoweredModule`, e.g. `corpus.compiled_vendored()`),
    seeds `0..per_type-1`, in a fixed order -- a libFuzzer campaign seeded inside the format
    mutates real certificates and CMS structures from its first run. Returns `(seeds, tally)`;
    a value DER refuses or longer than `max_len` is counted, never raised (laws.md L1)."""
    out: list[bytes] = []
    tally = {"types": 0, "refused": 0, "too-long": 0}
    for key in sorted(modules):
        types = modules[key].module.types
        for name in sorted(types):
            tally["types"] += 1
            for seed in range(per_type):
                if len(out) >= limit:
                    return out, tally
                try:
                    octets = encode_tlv(types[name].encode(random_value(types[name], seed)))
                except Asn1Error:
                    tally["refused"] += 1
                    continue
                if len(octets) > max_len:
                    tally["too-long"] += 1
                    continue
                out.append(octets)
    return out, tally


def random_value(
    kind: Asn1Type,
    seed: int | random.Random,
    *,
    budget: Budget = DEFAULT_BUDGET,
    octets: Carrier | None = DER,
):
    """A random value of `kind`, determined by `seed` (an int or a `random.Random`) and
    `budget`. Raises `GenerationRefused`, naming the type, when no value is reachable.

    What an open type has whose type a table tells, and what a string with a contents constraint
    contains, is there in the `octets` of an encoding rule, or with None as that itself, `Contained`.
    An open type of no such type is there in octets always, with None in DER's."""
    rng = seed if isinstance(seed, random.Random) else random.Random(seed)
    value = _Gen(rng, budget, octets or DER).value(kind, None)
    return value if octets is None else as_octets(kind, value, octets)


__all__ = ["DEFAULT_BUDGET", "Budget", "GenerationRefused", "der_seeds", "random_value"]
