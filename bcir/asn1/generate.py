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

**Open types are generated consistently.** Where a table constraint governs an open type
(X.682 §10), the generator chooses one row of the table for the governing components, gives them
the row's values, and generates the open type's contents as a value of the row's type -- encoded
as the complete DER encoding the value model carries. A CONTAINING octet string (X.682 §11.4)
holds the DER encoding of a generated value of its contained type.
"""

from __future__ import annotations

import decimal
import math
import random
from dataclasses import dataclass, replace
from decimal import Decimal

from . import constraints as _c
from .admit import NUMERIC, PRINTABLE, _in_column, _outside, violations
from .codec import NULL, Oid, RelativeOid
from .pdv import reference_violation
from .schema import (
    Asn1Type,
    Choice,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    additions_violation,
    flat_components,
    may_be_absent,
    resolve,
    settled_bits,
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


class _Gen:
    def __init__(self, rng: random.Random, budget: Budget) -> None:
        self.rng = rng
        self.budget = budget
        self.depth = 0

    # -- entry --

    def value(self, kind: Asn1Type, context: dict):
        if isinstance(kind, Reference):
            if self.depth >= self.budget.depth + 8:
                raise GenerationRefused(
                    f"{kind.target_name}: the recursion has no exit within the budget"
                )
            self.depth += 1
            try:
                return self.value(kind.resolved(), context)
            finally:
                self.depth -= 1
        cells = getattr(kind, "table_values", None)  # its column of an object set (X.682 10.6 b)
        if cells:
            return self.constrained(kind, lambda: self.from_cell(kind, cells, context))
        if cells is not None and not kind.table_extensible:
            raise GenerationRefused(f"{kind.name}: no object of its table's set gives it a value")
        if isinstance(kind, Primitive):
            return self.constrained(kind, lambda: self.primitive(kind, context))
        if isinstance(kind, (Sequence, Set)):
            return self.record(kind, context)
        if isinstance(kind, (SequenceOf, SetOf)):
            return self.collection(kind, context)
        if isinstance(kind, Choice):
            return self.choice(kind, context)
        if isinstance(kind, OpenType):
            return self.open_type(kind, context)
        raise GenerationRefused(f"{type(kind).__name__}: no generator for this type")

    def exhausted(self) -> bool:
        return self.depth >= self.budget.depth

    def from_cell(self, kind: Asn1Type, cells, context: dict):
        """A value of `kind` that one of `cells`, a column of a table, has: the cell, or a value of the
        value set it is."""
        cell = cells[self.rng.randrange(len(cells))]
        if not isinstance(cell, _c.Constraint):
            return cell
        kind = replace(resolve(kind), table_values=None, table_extensible=False)
        if not isinstance(kind, (Primitive, SequenceOf, SetOf)):
            for _ in range(self.budget.attempts):
                value = self.value(kind, context)
                if _in_column((cell,), value):
                    return value
            raise GenerationRefused(
                f"{kind.name}: no value of {cell} within {self.budget.attempts} attempts"
            )
        both = cell if kind.constraint is None else _c.Intersection((kind.constraint, cell))
        return self.value(replace(kind, constraint=both), context)

    def constrained(self, kind: Asn1Type, propose):
        """Propose until the checker admits the value: a constraint the proposal does not aim at
        exactly (an intersection, a union with holes) is satisfied by search, and a type none of
        `attempts` proposals satisfy is refused."""
        last = None
        for _ in range(self.budget.attempts):
            candidate = propose()
            problems = violations(kind, candidate)
            if not problems:
                return candidate
            last = problems[0]
        raise GenerationRefused(
            f"{kind.name}: no value within {self.budget.attempts} attempts ({last})"
        )

    # -- primitives --

    def primitive(self, kind: Primitive, context: dict):
        u = kind.universal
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
            if kind.contains is not None:
                return BitString(self.contained(kind.contains, context), 0)
            return settled_bits(kind, self.bits(kind.constraint))
        if u == Universal.OCTET_STRING:
            if kind.contains is not None:
                return self.contained(kind.contains, context)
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

    def contained(self, kind: Asn1Type, context: dict) -> bytes:
        """X.682 §11.4: the DER encoding of a generated value of the contained type. The
        enclosing values go with it: `extnValue OCTET STRING (CONTAINING EXTENSION.&ExtnType
        ({ExtensionSet}{@extnID}))` holds an open type its sibling `extnID` governs."""
        value = self.value(kind, context)
        return encode_tlv(kind.encode(value))

    # -- constructed --

    def record(self, kind, context: dict) -> dict:
        components = flat_components(kind.components)
        forced = self.governing_rows(kind, components, context)
        barred = _barred_open_types(components)
        for comp in components:
            if comp.name in barred and not may_be_absent(comp):
                raise GenerationRefused(
                    f"{kind.name}.{comp.name}: its inextensible table has no row setting "
                    f"{barred[comp.name]}, so no value of it exists (X.682 10.20)"
                )
        for _ in range(self.budget.attempts):
            out: dict = {}
            scope = {**context, **forced}
            for comp in components:
                if comp.name in barred:
                    continue  # an open type no row of its inextensible table can type
                if comp.name in forced:
                    out[comp.name] = forced[comp.name]
                    continue
                if may_be_absent(comp) and (
                    self.exhausted() or self.rng.random() >= self.budget.present
                ):
                    if comp.has_default and self.rng.random() < 0.3:
                        out[comp.name] = comp.default
                    continue
                if comp.has_default and self.rng.random() < 0.2:
                    out[comp.name] = comp.default
                    continue
                out[comp.name] = self.value(comp.type, {**scope, **out})
            broken = additions_violation(kind, out)
            broken = broken or reference_violation(kind, out)
            if broken is None:
                return out
        raise GenerationRefused(f"{kind.name}: no value found; the last had this fault: {broken}")

    def governing_rows(self, kind, components, context: dict) -> dict:
        """X.682 §10: for each table-constrained open type governed by components of `kind`
        (directly, or as the element of a SEQUENCE OF or SET OF), one row of the table, its
        governing values forced onto those components so the open type can be generated as a
        value of the row's type."""
        types = {c.name: c.type for c in components}
        forced: dict = {}
        for comp in components:
            for open_type in _open_types_under(comp.type):
                if open_type.table is None or not open_type.governing:
                    continue
                paths = [p for p in open_type.governing if p[-1] in types]
                if len(paths) != len(open_type.governing):
                    continue
                if any(p[-1] in forced for p in paths):
                    continue
                rows = [r for r in open_type.table.rows if _types(open_type, r)]
                rows = [r for r in rows if all(f in r for f in open_type.governing_fields)]
                if not rows:
                    continue
                row = rows[self.rng.randrange(len(rows))]
                for path, column in zip(open_type.governing, open_type.governing_fields):
                    cell = row[column]
                    if isinstance(cell, _c.Constraint):  # a value set: any one of its values
                        cell = self.from_cell(types[path[-1]], (cell,), context)
                    forced[path[-1]] = cell
        return forced

    def collection(self, kind, context: dict) -> list:
        cap = 0 if self.exhausted() else self.budget.items
        for _ in range(self.budget.attempts):
            n = self.size(kind.constraint, cap)
            outside = _outside(kind.constraint, [None] * n)
            if outside is None:
                return [self.value(kind.element, context) for _ in range(n)]
        raise GenerationRefused(
            f"{kind.name}: no length within {self.budget.attempts} attempts ({n} is {outside})"
        )

    def choice(self, kind: Choice, context: dict):
        alternatives = list(flat_components(kind.alternatives))
        if not alternatives:
            raise GenerationRefused(f"{kind.name}: a CHOICE without alternatives has no value")
        order = list(range(len(alternatives)))
        self.rng.shuffle(order)
        if self.exhausted():  # prefer an alternative that does not recurse
            order.sort(key=lambda i: _recurses(alternatives[i].type))
        last = None
        for i in order:
            alt = alternatives[i]
            try:
                return (alt.name, self.value(alt.type, context))
            except GenerationRefused as exc:
                last = exc
        raise GenerationRefused(f"{kind.name}: no alternative has a value ({last})")

    def open_type(self, kind: OpenType, context: dict) -> bytes:
        row = None
        if kind.table is not None and kind.governing:
            governing = {p: context[p[-1]] for p in kind.governing if p[-1] in context}
            row = kind.selected_row(governing)
        contained = None if row is None else row.get(kind.field)
        if contained is None:
            # Ungoverned, or governed by nothing this value holds: any one complete encoding.
            # An INTEGER is the simplest value whose octets every rule carries.
            return encode_tlv(Primitive(Universal.INTEGER).encode(self.in_range(None, None)))
        if kind.value_field in row:  # a variable-type value field: the value its object has
            value = self.from_cell(contained, (row[kind.value_field],), {})
        else:
            value = self.value(contained, {})
        return encode_tlv(contained.encode(value))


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


def _barred_open_types(components) -> dict:
    """Component name -> field, for each open type among `components` whose table is
    inextensible and has no row setting its field: X.682 §10.20 selects the open type's type
    from a row, so with no such row no value of it exists, and the component must be absent
    (a PKIX `AlgorithmIdentifier` whose algorithm set defines no parameters)."""
    names = {c.name for c in components}
    out: dict = {}
    for comp in components:
        kind = comp.type
        while isinstance(kind, Reference):
            kind = kind.resolved()
        if not isinstance(kind, OpenType) or kind.table is None or kind.table.extensible:
            continue
        if not kind.governing or any(p[-1] not in names for p in kind.governing):
            continue
        if not any(_types(kind, row) for row in kind.table.rows):
            out[comp.name] = kind.value_field or kind.field
    return out


def _open_types_under(kind, seen: frozenset = frozenset()):
    """The open types a component's value holds directly or as collection elements."""
    if id(kind) in seen:
        return
    if isinstance(kind, Reference):
        yield from _open_types_under(kind.resolved(), seen | {id(kind)})
    elif isinstance(kind, OpenType):
        yield kind
    elif isinstance(kind, (SequenceOf, SetOf)):
        yield from _open_types_under(kind.element, seen | {id(kind)})
    elif isinstance(kind, Primitive) and kind.contains is not None:
        yield from _open_types_under(kind.contains, seen | {id(kind)})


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


def random_value(kind: Asn1Type, seed: int | random.Random, *, budget: Budget = DEFAULT_BUDGET):
    """A random value of `kind`, determined by `seed` (an int or a `random.Random`) and
    `budget`. Raises `GenerationRefused`, naming the type, when no value is reachable."""
    rng = seed if isinstance(seed, random.Random) else random.Random(seed)
    return _Gen(rng, budget).value(kind, {})


__all__ = ["DEFAULT_BUDGET", "Budget", "GenerationRefused", "der_seeds", "random_value"]
