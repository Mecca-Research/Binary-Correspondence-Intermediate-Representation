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

**Inner type constraints are aimed at.** What a constraint says of the parts of a value (X.680 §51.8)
says of each component whether it is there, and which values it has, so each is generated as that: a
union's parts, and an extensible constraint's root and additions, are ways to meet it that are tried one
after the other. What cannot be aimed at, an exclusion for one, the checker decides, value by value.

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
from functools import partial, reduce
from typing import NamedTuple

from . import constraints as _c
from .admit import (
    NUMERIC,
    PRINTABLE,
    _leads_to,
    default_violations,
    said_of,
    same_value,
    size_admits,
    violations,
    written,
)
from .codec import NULL, Oid, RelativeOid
from .pdv import external_violation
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
    additions_violation,
    as_contained,
    as_octets,
    contents_rule,
    default_told,
    flat_components,
    governed,
    has_open_default,
    may_be_absent,
    related_defaults,
    resolve,
    settled_bits,
    string_octets,
    subtype,
    told_type,
)
from .tags import Asn1Error, Universal
from .tlv import encode_tlv
from .values import (
    DURATION_ELEMENTS,
    BitString,
    base10_value,
    duration_text,
    type_characters,
)


class GenerationRefused(Asn1Error):
    """The generator cannot produce a value of this type within its budget: the type's value set
    is empty, or every value it can reach is refused by a constraint it cannot aim at."""


class _OtherRow(GenerationRefused):
    """What one row of a table gives a component, or an open type, cannot be there. Another row may do."""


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
    #: Values of types with parts that are made in vain, at any depth of the one asked for, refused by a
    #: constraint or given up for want of a part: each attempt at one takes attempts at its parts. Past it
    #: every choice goes the way that ends a recursion, as past `depth`, and past twice as many the type is
    #: refused.
    search: int = 256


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


#: The types whose values are a text with a syntax of its own.
_TIMES_AND_IRIS = frozenset(
    {
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
        Universal.DURATION,
        Universal.OID_IRI,
        Universal.RELATIVE_OID_IRI,
    }
)
#: The years drawn now and then beside those near this one: a UTCTime's ends, as X.509 reads its two digits, a DATE's
#: (X.680 38.4.1, Table 6), and the years at which PER writes a year another way (X.691 32.2.3).
_UTC_YEARS = (1950, 1999, 2000, 2024, 2049)
_GENERALIZED_YEARS = (*_UTC_YEARS, 2050, 2099, 2400)
_BASIC_YEARS = (1582, 1748, 1749, 2004, 2005, 2020, 2021, 2276, 2277, 2400, 9999)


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


def _nth_of(letters: _c.Ranges, at: int) -> str:
    """The character `at` places after the first of some ranges of code points."""
    for low, high in letters:
        if at <= high - low:
            return chr(low + at)
        at -= high - low + 1
    raise IndexError(at)


#: What an inner type constraint says of a component that it says nothing of: no constraint on its
#: value, and not whether it is there.
_UNSAID = (None, None)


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
        self.vain = (
            0  # how many values of types with parts were refused or given up (`Budget.search`)
        )
        self.reached: dict[int, tuple] = {}  # id(type) -> (type, reaching(type))

    # -- entry --

    def value(self, kind: Asn1Type, around: Enclosing | None, fixed=None, inner=None):
        """A value of `kind`, in the SEQUENCE and SET values `around` it. `fixed` has the values of the
        components that relations name in it, by the names that lead to each, and `inner` is what an
        inner type constraint has on it besides its own constraint."""
        if fixed and () in fixed:
            if inner is not None and violations(_under(resolve(kind), inner), fixed[()], self.rule):
                raise _OtherRow(
                    f"{kind.name}: a table's row has {fixed[()]!r:.40} here, outside {inner}"
                )
            return fixed[()]
        if self.vain >= 2 * self.budget.search:
            raise GenerationRefused(f"{kind.name}: no value within a search of {self.vain}")
        if isinstance(kind, Reference):
            if self.depth >= self.budget.depth + 8:
                raise GenerationRefused(
                    f"{kind.target_name}: the recursion has no exit within the budget"
                )
            self.depth += 1
            try:
                return self.value(kind.resolved(), around, fixed, inner)
            finally:
                self.depth -= 1
        own = kind
        if inner is not None:
            kind = _under(kind, inner)
        if getattr(kind, "table_values", None) is not None:
            cells = self.cells(kind, around)
            if cells:
                return self.constrained(kind, lambda: self.from_cell(kind, cells))
        if isinstance(kind, Primitive):
            return self.constrained(kind, lambda: self.primitive(kind, around))
        if not isinstance(kind, (Sequence, Set, SequenceOf, SetOf, Choice, OpenType)):
            raise GenerationRefused(f"{type(kind).__name__}: no generator for this type")
        if _of_sizes(kind.constraint):
            return self.built(kind, around, fixed or {}, (), own)
        ways = _ways(kind.constraint)
        self.rng.shuffle(ways)
        last = None
        for way in ways:
            make = partial(self.built, kind, around, fixed or {}, way, own)
            try:
                return self.constrained(kind, make)
            except GenerationRefused as exc:
                last = exc
        raise last

    def built(self, kind: Asn1Type, around: Enclosing | None, fixed: dict, way: tuple, own):
        """A value of `kind`, a type whose values have parts, that is aimed at the elements of `way`, one of
        the ways to meet its constraint. `own` is the type without what an inner type constraint has on it."""
        try:
            for one in way:
                if isinstance(one, _c.SingleValue):
                    return self.given(kind, one.value, fixed, around)
            if isinstance(kind, (Sequence, Set)):
                return self.record(kind, around, fixed, way)
            if isinstance(kind, (SequenceOf, SetOf)):
                return self.collection(kind, around, way)
            if isinstance(kind, Choice):
                return self.choice(kind, around, fixed, way)
            return self.open_type(kind, around, way, own)
        except GenerationRefused:
            self.vain += 1
            raise

    def given(self, kind: Asn1Type, value, fixed: dict, around: Enclosing | None):
        """`value`, which the module gives, as a value of `kind` here, if it has what is `fixed` in it
        and is one beside what is `around` it."""
        value = as_contained(kind, value, DER)
        for names, want in fixed.items():
            there = _leads_to(kind, value, names)
            if there is None or not same_value(there[0], there[1], want, self.rule):
                raise _OtherRow(f"{kind.name}: {'.'.join(names)} has another value here")
        for said in violations(kind, value, self.rule, around):
            raise _OtherRow(f"{kind.name}: a value of its constraint is none here ({said})")
        return value

    def said(self, kind: Asn1Type, way: tuple) -> dict[str, tuple]:
        """What the inner type constraints of `way` say together of each component of `kind`: the constraint
        on its value, and whether it is there, or None for either."""
        out: dict = {}
        for listed in way:
            if not isinstance(listed, _c.WithComponents):
                continue
            for name, (inner, there) in said_of(listed, kind).items():
                held, before = out.get(name, _UNSAID)
                if before is not None and there is not None and there != before:
                    raise GenerationRefused(f"{kind.name}: {name} is to be there and to be absent")
                both = [one for one in (held, inner) if one is not None]
                out[name] = _c.serial(both), there if before is None else before
        return out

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
        return self.depth >= self.budget.depth or self.vain >= self.budget.search

    def from_cell(self, kind: Asn1Type, cells):
        """A value of `kind` that one of `cells`, a column of a table, has: the cell, or a value of the
        value set it is."""
        cell = cells[self.rng.randrange(len(cells))]
        if not isinstance(cell, _c.Constraint):
            if isinstance(resolve(kind), Primitive):
                return cell
            return as_contained(kind, cell, written(self.rule))
        kind = resolve(kind)
        kind = replace(kind, table_values=None, table_extensible=False, table_relation=None)
        return self.value(kind, None, inner=cell)

    def constrained(self, kind: Asn1Type, propose):
        """Propose until the checker admits the value: a constraint the proposal does not aim at
        exactly (an intersection, a union with holes) is satisfied by search, and a type none of
        `attempts` proposals satisfy is refused."""
        made, last = 0, None
        while made < self.budget.attempts:
            candidate = propose()
            problems = violations(kind, candidate, self.rule)
            if not problems:
                return candidate
            made, last = made + 1, problems[0]
            if not isinstance(kind, Primitive):
                self.vain += 1
                if self.vain >= 2 * self.budget.search:
                    break
        raise GenerationRefused(f"{kind.name}: no value within {made} attempts ({last})")

    # -- primitives --

    def primitive(self, kind: Primitive, around: Enclosing | None):
        u = kind.universal
        for one in _elements(kind.constraint):  # what an inner type constraint has it contain
            if isinstance(one, _c.Containing) and one.type is not None:
                string = replace(
                    kind, constraint=None, contains=one.type, encoded_by=one.encoded_by
                )
                return string_octets(string, self.primitive(string, None), self.rule)
        if kind.contains is not None:  # X.682 11.4; what is in it can be related to what is around
            outside, self.rule = self.rule, contents_rule(kind, self.rule) or self.rule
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
            single = self.pick_single(kind.constraint, int)
            return single if single is not None else numbers[self.rng.randrange(len(numbers))]
        if u == Universal.NULL:
            return NULL
        if u == Universal.REAL:
            return self.real(kind.constraint)
        if u == Universal.BIT_STRING:
            single = self.pick_single(kind.constraint, BitString)
            return settled_bits(kind, self.bits(kind.constraint) if single is None else single)
        if u == Universal.OCTET_STRING:
            single = self.pick_single(kind.constraint, bytes)
            if single is not None:
                return single
            return bytes(
                self.rng.randrange(256)
                for _ in range(self.size(kind.constraint, self.budget.length))
            )
        if u in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):
            relative = u == Universal.RELATIVE_OID
            single = self.pick_single(kind.constraint, tuple)
            arcs = single if single is not None else self.arcs(relative=relative)
            return RelativeOid(arcs) if relative else Oid(arcs)
        if u in _TIMES_AND_IRIS:
            single = self.pick_single(kind.constraint, str)
            if single is not None:
                return single
        if u == Universal.UTC_TIME:
            return self.instant(utc=True)
        if u == Universal.GENERALIZED_TIME:
            return self.instant(utc=False)
        if u == Universal.DATE:
            y, mo, d = self.date(_BASIC_YEARS)
            return f"{y:04d}-{mo:02d}-{d:02d}"
        if u == Universal.TIME_OF_DAY:
            h, mi, s = self.clock_of_day()
            return f"{h:02d}:{mi:02d}:{s:02d}"
        if u == Universal.DATE_TIME:
            (y, mo, d), (h, mi, s) = self.date(_BASIC_YEARS), self.clock_of_day()
            return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}"
        if u == Universal.DURATION:
            return self.duration()
        if u == Universal.RELATIVE_OID_IRI:
            return "/".join(self.iri_arc() for _ in range(self.rng.randint(1, 5)))
        if u == Universal.OID_IRI:
            root = self.rng.choice(["0", "1", "2", "ITU-T", "ISO", self.iri_label()])
            forty = 40 if root in ("0", "1", "ITU-T", "ISO") else None  # beneath which (X.660 7.6)
            arcs = [self.iri_arc(None if at else forty) for at in range(self.rng.randint(0, 4))]
            return "".join(f"/{arc}" for arc in (root, *arcs))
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
        letters = self.characters(constraint)
        if letters is None:
            sample = _repertoire(universal)
            count, nth = len(sample), sample.__getitem__
        else:
            by_octets = universal in (Universal.TELETEX_STRING, Universal.VIDEOTEX_STRING)
            own = ((0, 0xFF),) if by_octets else type_characters(universal)
            letters = _c._both(letters, own)
            count, nth = sum(high - low + 1 for low, high in letters), partial(_nth_of, letters)
        if not count:
            return ""  # the one string there is without a character
        n = self.size(constraint, self.budget.length)
        return "".join(nth(self.rng.randrange(count)) for _ in range(n))

    def characters(self, constraint) -> _c.Ranges | None:
        """The code points of the characters a FROM in `constraint` permits (root or additions)."""
        found: list[_c.Ranges] = []

        def collect(c) -> None:
            if isinstance(c, _c.PermittedAlphabet):
                inner = c.inner
                pool = _c.without_extension(inner)
                letters = _c._characters_of(pool)
                if isinstance(inner, _c.Extensible) and inner.additions is not None:
                    more = _c._characters_of(_c.without_extension(inner.additions))
                    if letters is not None and more is not None:
                        letters = _c._either((letters, more))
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
        if isinstance(constraint, _c.Intersection):
            return reduce(_c._both, found)
        return _c._either(found)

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
        32.3.7), where a UTCTime's has neither and a GeneralizedTime's the second alone."""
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

    def iri_arc(self, below: int | None = None) -> str:
        """An arc of an OID-IRI: a number, `below` that where there are no more, or a label."""
        if self.rng.random() < 0.3:
            return str(self.rng.randrange(below or 1 << self.rng.randrange(1, 40)))
        return self.iri_label()

    def iri_label(self) -> str:
        """A Unicode label: not of digits alone, no hyphen at an end and not two as its third and fourth
        characters (X.660 7.5)."""
        letters = "abcXYZ019-._~\u00e9\u65e5\U00020000"
        parts = "".join(self.rng.choice(letters) for _ in range(self.rng.randint(1, 8))).split("-")
        return "-".join(["a", *filter(None, parts)])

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

    def date(self, years: tuple[int, ...]) -> tuple[int, int, int]:
        """A day of one of `years`, or of one from 1950 to 2049, which every type of time has."""
        rng = self.rng
        y = rng.choice(years) if rng.random() < 0.3 else rng.randrange(1950, 2050)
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
        y, mo, d = self.date(_UTC_YEARS if utc else _GENERALIZED_YEARS)
        h, mi, s = self.clock()
        if utc:
            return f"{y % 100:02d}{mo:02d}{d:02d}{h:02d}{mi:02d}{s:02d}Z"
        if self.rng.random() < 0.05:
            s = 60  # a leap second (X.680 46.3), where a UTCTime has none (47.3)
        text = f"{y:04d}{mo:02d}{d:02d}{h:02d}{mi:02d}{s:02d}"
        if self.rng.random() < 0.3:
            frac = str(self.rng.randrange(1, 1000)).rjust(3, "0").rstrip("0")
            text += "." + frac
        return text + "Z"

    # -- constructed --

    def record(self, kind, around: Enclosing | None, fixed: dict, way: tuple = ()) -> dict:
        said, tried, broken = self.said(kind, way), set(), None
        left = self.budget.attempts
        while left:
            chosen, rows = self.choose_rows(kind, around, fixed, said, tried)
            again = tried.issuperset(map(id, rows or ()))
            tried.update(map(id, rows or ()))
            try:
                out = self.parts(kind, around, chosen, said)
            except _OtherRow as why:
                if rows is None or self.vain >= 2 * self.budget.search:
                    raise  # it was chosen further out, or there is no end of it
                self.vain, broken = self.vain + 1, why
                left -= again  # each row has a turn, however many there are
                continue
            left -= 1
            broken = additions_violation(kind, out, rule=self.rule, around=around)
            broken = broken or external_violation(kind, out)  # one that every rule writes
            for comp in related_defaults(kind):
                if comp.name not in out:
                    here = Enclosing(kind, out, around, self.rule)
                    broken = broken or self.at_default(kind, comp, here)
            if broken is None:
                return out
        refusal = _OtherRow if fixed else GenerationRefused
        raise refusal(f"{kind.name}: no value found; the last had this fault: {broken}")

    def parts(self, kind, around: Enclosing | None, chosen: dict, said: dict) -> dict:
        """The components of one value of the SEQUENCE or SET `kind`, with what is `chosen` in them and as
        far as an inner type constraint has `said` what they are."""
        components = flat_components(kind.components)
        within: dict = {}  # component -> what is chosen in it, by the names down from there
        for path, value in chosen.items():
            within.setdefault(path[0], {})[path[1:]] = value
        named = {path[0] for reach in self.here(kind, said) for path in _from_here(reach)}
        # What a relation is on needs the values of the components it names, so these are there
        # first: as far as they are chosen, and then whole.
        made = {c.name: _part(c.type, within[c.name]) for c in components if c.name in within}
        here, present = Enclosing(kind, made, around, self.rule), set()
        for comp in sorted(components, key=lambda c: (c.name not in within, c.name not in named)):
            inner, there = said.get(comp.name, _UNSAID)
            if there is False:
                if comp.name in within:
                    raise _OtherRow(
                        f"{comp.name} is to be absent, and a table's row gives it a value"
                    )
                continue
            may_go = there is None and may_be_absent(comp)
            may_go = may_go and self.at_default(kind, comp, here, inner) is None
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
                made[comp.name] = self.value(comp.type, here, within.get(comp.name), inner)
            except GenerationRefused as why:
                if comp.name in within:  # with what a row has in it, which may be why
                    raise _OtherRow(str(why)) from why
                if not there and may_be_absent(comp):
                    continue  # no value of it is here, but one without it may be
                if any(_from_here(reach) for reach in self.members((comp,))):
                    raise _OtherRow(str(why)) from why  # as may be what a row says of a part of it
                raise
            present.add(comp.name)
        return {c.name: made[c.name] for c in components if c.name in present}

    def at_default(self, kind, comp: Component, here: Enclosing, inner=None) -> str | None:
        """Why `comp`, a component of `kind`, cannot be left out of `here` and so be at its DEFAULT there,
        which a component relation has it be with some values around it and not with others, and
        `inner`, an inner type constraint's on its value, with none if the DEFAULT is not in it; or None."""
        if inner is not None and comp.has_default:
            comp = replace(comp, type=_under(resolve(comp.type), inner))
        elif not any(comp is one for one in related_defaults(kind)):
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

    def collection(self, kind, around: Enclosing | None, way: tuple = ()) -> list:
        cap = 0 if self.exhausted() else self.budget.items
        sizes = _c.Intersection(way) if way else kind.constraint
        on_each = [one.inner for one in way if isinstance(one, _c.WithComponent) and one.inner]
        inner = _c.serial(on_each)
        for _ in range(self.budget.attempts):
            n = self.size(sizes, cap)
            if size_admits(kind.constraint, n) is not False:
                try:
                    return [self.value(kind.element, around, inner=inner) for _ in range(n)]
                except GenerationRefused:  # no element is a value here, but no element may be one
                    if size_admits(kind.constraint, 0) is False:
                        raise
                    return []
        raise GenerationRefused(
            f"{kind.name}: no length within {self.budget.attempts} attempts ({n} is outside the "
            f"constraint {kind.constraint})"
        )

    def choice(self, kind: Choice, around: Enclosing | None, fixed: dict, way: tuple = ()):
        said = self.said(kind, way)
        listed = [
            (alt, said.get(alt.name, _UNSAID)[1]) for alt in flat_components(kind.alternatives)
        ]
        alternatives = [alt for alt, there in listed if there]
        alternatives = alternatives or [alt for alt, there in listed if there is None]
        if not alternatives:
            raise GenerationRefused(f"{kind.name}: a CHOICE without alternatives has no value")
        if fixed:  # `choose_rows` has them all in one alternative
            name = next(iter(fixed))[0]
            alt = next((alt for alt in alternatives if alt.name == name), None)
            if alt is None:
                raise _OtherRow(f"{kind.name}: {name} is to be absent, and is chosen here")
            fixed = {path[1:]: value for path, value in fixed.items()}
            return name, self.value(alt.type, around, fixed, said.get(name, _UNSAID)[0])
        order = list(range(len(alternatives)))
        self.rng.shuffle(order)
        if self.exhausted():  # prefer an alternative that does not recurse
            order.sort(key=lambda i: _recurses(alternatives[i].type))
        last = None
        for i in order:
            alt = alternatives[i]
            try:
                inner = said.get(alt.name, _UNSAID)[0]
                return (alt.name, self.value(alt.type, around, inner=inner))
            except GenerationRefused as exc:
                last = exc
        raise GenerationRefused(f"{kind.name}: no alternative has a value ({last})")

    def open_type(self, kind: OpenType, around: Enclosing | None, way: tuple, own: OpenType):
        table = kind.table
        named = _named_types(way)
        # What an inner type constraint names is told to no codec: such a value is the octets of its encoding.
        told = told_type(own, around) is not None
        if table is None:
            if not named:
                return self.anything()
            value = self.value(named[0], None)
            return Contained(value) if told else self.rule.encode(named[0], value)
        rows = self.rows(kind, kind.name, around) if kind.governing else table.rows
        typed = [row for row in rows if _types(kind, row)]
        if not typed:
            if table.extensible and not rows:
                return self.anything()  # an object that this version does not know
            raise GenerationRefused(
                f"{kind.name}: its table has no row here that sets {kind.value_field or kind.field}, "
                f"so no value of it exists (X.682 10.6, 10.20)"
            )
        # Of the types that a constraint names, only one that a row has is of any use here.
        typed = [row for row in typed if _is_each(row[kind.field], named)]
        if not typed:
            raise _OtherRow(f"{kind.name}: no row here has the type that its constraint names")
        row = typed[self.rng.randrange(len(typed))]
        of = row[kind.field]
        if kind.value_field is not None:  # a variable-type value field: the value its object has
            value = self.from_cell(of, (row[kind.value_field],))
        else:
            held = [one for one in (resolve(one).constraint for one in named) if one is not None]
            value = self.value(of, None, inner=_c.serial(held))
        if told:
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
            spare = size_admits(kind.constraint, 0) is not False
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

    def here(self, kind, said: dict | None = None) -> list[_Reach]:
        """What is in the SEQUENCE or SET `kind` that a relation relates to components of it, or to
        ones further out. One with a DEFAULT has a value there also when it is left out, and one that
        an inner type constraint has `said` is to be there, or to be absent, is."""
        out = []
        for comp in flat_components(kind.components):
            there = (said or {}).get(comp.name, _UNSAID)[1]
            if there is False:
                continue
            spare = there is None and may_be_absent(comp) and not comp.has_default
            out += [one._replace(spare=one.spare or spare) for one in self.members((comp,))]
        return out

    def choose_rows(
        self, kind, around: Enclosing | None, fixed: dict, said: dict, tried: set
    ) -> tuple[dict, list | None]:
        """`fixed`, with the values that components of the SEQUENCE or SET `kind` have, by the names
        that lead to them, in one row for each relation that names any, and those rows, or None where no
        relation does; `said` is what an inner type constraint says of those components, and `tried` has
        the rows, by identity, that were chosen before, in vain."""
        reaching = [reach for reach in self.here(kind, said) if _from_here(reach)]
        if not reaching:
            return fixed, None
        named = {path for reach in reaching for path in _from_here(reach)}
        for _ in range(self.budget.attempts):
            self.rng.shuffle(reaching)
            chosen, rows, missed = dict(fixed), [], None
            for reach in sorted(reaching, key=lambda one: one.spare):
                if reach.spare and self.rng.random() < 0.1:
                    continue  # what it is on may be absent, and then its components are free
                row = self.choose_row(kind, around, chosen, named, reach, said, tried)
                if row:
                    rows.append(row)
                elif row is None and not reach.spare:
                    missed = reach.relation
                    break
            if missed is None:
                return chosen, rows
        refusal = _OtherRow if fixed else GenerationRefused
        raise refusal(
            f"{kind.name}: no row of a table has values for {', '.join(map('.'.join, missed.governing))} "
            f"and a {missed.field} (X.682 10.20)"
        )

    def choose_row(
        self, kind, around, chosen: dict, named: set, reach: _Reach, said, tried: set
    ) -> dict | None:
        """Add to `chosen` what one row gives the components that `reach` relates to, and answer it, one
        that was not `tried` if there is any. None where no row has all of them, and what the relation
        is on; an empty one where that may be of an object that this version does not know."""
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
                    return None
                rows = [row for row in rows if _c.cell_admits(row[column], pairs[0][1])]
        own = (None, []) if reach.own is None else self.target(kind, reach.own, said)
        if isinstance(relation, OpenType):
            rows = [row for row in rows if _types(relation, row)]
        else:
            rows = [row for row in rows if relation.field in row]
            if reach.own in named or reach.own in chosen:  # another names what this one is on
                wanted.append((reach.own, relation.field))
                own = (None, [])
        self.rng.shuffle(rows)
        rows.sort(key=lambda row: id(row) in tried)
        targets = [(path, column, *self.target(kind, path, said)) for path, column in wanted]
        for row in rows:
            new = dict(chosen)
            if all(self.choose_value(new, at, row[column], *of) for at, column, *of in targets):
                if self.may_do(reach, row, *own):
                    chosen.update(new)
                    return row
        return {} if relation.table.extensible else None

    def may_do(self, reach: _Reach, row: dict, kind: Asn1Type | None, choices: list) -> bool:
        """Whether `row` has a type or a value for what `reach` relates to components, of the type `kind`
        with all the constraints on it there (`target`). None of it is chosen by this."""
        constraint = None if kind is None else resolve(kind).constraint
        if constraint is None:
            return True
        cell = row[reach.relation.field]
        if isinstance(reach.relation, OpenType):
            return any(_is_each(cell, _named_types(way)) for way in _ways(constraint))
        return self.choose_value({}, reach.own, cell, kind, choices)

    def target(self, kind, path: tuple[str, ...], said: dict) -> tuple[Asn1Type | None, list]:
        """The type of the component of `kind` that `path` leads to, under all that the constraints on
        the way there have on it, or None where one has it absent; and how many names of `path` lead to
        each CHOICE. `said` is what one says of the components of `kind` itself."""
        choices = []
        for at, name in enumerate(path):
            kind = resolve(kind)
            if at:  # a union says one thing or another
                ways = _ways(kind.constraint)
                said = self.said(kind, ways[0]) if len(ways) == 1 else {}
            if isinstance(kind, Choice):
                choices.append(at)
            components = kind.alternatives if isinstance(kind, Choice) else kind.components
            kind = next(c.type for c in flat_components(components) if c.name == name)
            inner, there = said.get(name, _UNSAID)
            if there is False:
                return None, choices
            if inner is not None:
                kind = _under(resolve(kind), inner)
        return kind, choices

    def choose_value(self, chosen: dict, path: tuple[str, ...], cell, kind, choices) -> bool:
        """Have the component that `path` leads to, of the type `kind` and in an alternative of each of
        `choices` (`target`), be of the `cell` of a table."""
        if path in chosen:
            return _c.cell_admits(cell, chosen[path])
        others = [(p, at) for p in chosen for at in choices if len(p) > at and p[:at] == path[:at]]
        if kind is None or any(p[at] != path[at] for p, at in others):
            return False  # it is to be absent, or another alternative is chosen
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


def _named_types(way: tuple) -> list[Asn1Type]:
    """The types that the elements of `way`, one of the ways to meet a constraint on an open type, name."""
    return [one.type for one in way if isinstance(one, _c.OfType)]


def _is_each(kind: Asn1Type, named: list[Asn1Type]) -> bool:
    return all(_one_but_for(kind, one) for one in named)


def _one_but_for(one: Asn1Type, other: Asn1Type) -> bool:
    """Whether two types are one but for the constraints on them."""
    one, other = resolve(one), resolve(other)
    if isinstance(one, Primitive) and isinstance(other, Primitive):
        return replace(one, name="", constraint=None) == replace(other, name="", constraint=None)
    return (one.unconstrained or one) == (other.unconstrained or other)


def _under(kind: Asn1Type, inner) -> Asn1Type:
    """`kind`, not a reference, under the constraint `inner` after its own."""
    return subtype(kind, _c.serial([kind.constraint, inner]))


def _of_sizes(constraint) -> bool:
    """Whether a constraint says of a list nothing but how many elements it has."""
    if isinstance(constraint, (_c.Union, _c.Intersection)):
        return all(_of_sizes(part) for part in constraint.parts)
    if isinstance(constraint, _c.Extensible):
        return _of_sizes(constraint.root) and _of_sizes(constraint.additions)
    if isinstance(constraint, _c.Except):
        return _of_sizes(constraint.base) and _of_sizes(constraint.excluded)
    return constraint is None or isinstance(constraint, _c.Size)


#: The most ways to meet a constraint that are tried.
_MOST_WAYS = 64


def _ways(constraint) -> list[tuple]:
    """The ways to meet a constraint, each with the elements that a value would be in: of a union those of
    one part, of an intersection those of every part."""
    if constraint is None:
        return [()]
    if isinstance(constraint, _c.Except):
        return _ways(constraint.base)
    if isinstance(constraint, _c.Extensible):
        parts = [part for part in (constraint.root, constraint.additions) if part is not None]
        return [way for part in parts for way in _ways(part)][:_MOST_WAYS]
    if isinstance(constraint, _c.Union):
        return [way for part in constraint.parts for way in _ways(part)][:_MOST_WAYS]
    if isinstance(constraint, _c.Intersection):
        out: list[tuple] = [()]
        for part in constraint.parts:
            out = [one + more for one in out for more in _ways(part)][:_MOST_WAYS]
        return out
    return [(constraint,)]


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
