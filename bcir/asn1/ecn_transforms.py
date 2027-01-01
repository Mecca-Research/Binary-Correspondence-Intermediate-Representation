"""The transforms of the Encoding Control Notation: Rec. ITU-T X.692 (02/2021) clause 24.

A `Transform` is what an object of the class #TRANSFORM says. An ordered list of them becomes a `Chain` where it is
used: the source is known there, with the bounds and the characters of its class, so that every step is a plain
operation with numbers in it (`Step`), which the generated C takes over as it stands. `Chain.apply` goes from the source
to the result, `Chain.back` from the result to the one source that gives it, and refuses a result that none gives.

A value is an int, a bool or a str, bytes for an octetstring; a bitstring is a str of 0 and 1, and a composite (24.2.5)
the tuple of its elements.

Readings, where the text leaves something open or says two things:

* 24.2.7 has an octetstring go into a first transform as a bitstring, which would leave 24.16 without a source: such a
  class is the source of either.
* The same clause lets the last transform have an octetstring class for its target where it has "MULTIPLE OF" 8, and
  names one that has no such clause: any transform is taken whose results all have a multiple of eight bits.
* 24.5's production asks for AS, whose property has a default: BOOL-TO-INT alone is `true-one` (B.15).
* A bitstring that COMPOSITE-BITS-TO-BITS puts together does not tell its own end, also where each has as many bits
  (24.18.5). So the transforms of a string's elements do not end with that one (23.2.3.5, 23.4.3.5, 23.9.3.5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from .ecn_notation import EcnError
from .values import MAX_DECIMAL_DIGITS, value_shown

#: 21.15: the size of a result.
VARIABLE, FIXED_TO_MAX = -1, 0
#: 24.10.11.3: the greatest number of a character without a permitted alphabet.
MAX_CHARACTER = 32767

Ranges = tuple  # of (low, high)


def within(number: int, ranges: Ranges) -> bool:
    return any(low <= number <= high for low, high in ranges)


def overlap(ranges: Sequence[tuple[int, int]]) -> bool:
    """Whether two of the ranges have a number in common."""
    ordered = sorted(ranges)
    return any(b[0] <= a[1] for a, b in zip(ordered, ordered[1:]))


def self_delimiting(codes) -> bool:
    """3.2.42: that no bitstring of the set begins another one of it."""
    ordered = sorted(codes)
    return all(not b.startswith(a) for a, b in zip(ordered, ordered[1:]))


@dataclass(frozen=True)
class Kind:
    """What a source or a result is: `integer`, `boolean`, `characterstring`, `bitstring`, `octetstring`, `character`
    or `bit`, or a composite of them (`many`). Of bitstrings, `size` is the number of bits of each where all have the
    same, else 0; `codes` are all that there can be, where a list says them. A composite of always as many elements has
    their number in `count`, and one that was `joined` to a bitstring does not tell the end of that (24.18.5)."""

    name: str
    many: bool = False
    size: int = 0
    codes: tuple[str, ...] | None = field(default=None, repr=False)
    count: int = 0
    joined: bool = False

    def __str__(self) -> str:
        article = "an" if self.name in ("integer", "octetstring") else "a"
        return f"a composite of {self.name}s" if self.many else f"{article} {self.name}"

    @property
    def delimited(self) -> bool:
        """Whether a reader finds the end of each of these bitstrings by itself (24.8.18, 24.10, 24.12.10, 24.13.11)."""
        if self.many or self.joined:
            return False
        return self.size > 0 or (self.codes is not None and self_delimiting(self.codes))


@dataclass(frozen=True)
class Transform:
    """An object of the class #TRANSFORM (24.1). `how` is the operation of INT-TO-INT, or what AS says; `table` the
    pairs of a mapping or of two lists; `true` and `false` the numbers of TRUE-IS and FALSE-IS."""

    name: str
    how: str = ""
    number: int = 0
    size: int = VARIABLE
    unit: int = 1
    plus: bool = False
    pad: str = "0"
    true: Ranges | None = None
    false: Ranges | None = None
    table: tuple[tuple, ...] = ()

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Step:
    """One operation of a chain, with every number that it needs. `each` says that it is done to each element."""

    op: str
    number: int = 0
    size: int = 0
    signed: bool = False
    plus: bool = False
    pad: str = "0"
    true: Ranges | None = None
    false: Ranges | None = None
    table: tuple[tuple, ...] = ()
    each: bool = False


# --- the operations -------------------------------------------------------------------------------------------------


def _towards_zero(value: int, by: int) -> int:
    return -(-value // by) if value < 0 else value // by


def to_bits(value: int, signed: bool) -> str:
    """The shortest bitstring that is the number (24.8.11)."""
    if not signed:
        if value < 0:
            raise EcnError(
                f"{value_shown(value)} is negative, and a positive-int is to be made of it"
            )
        return f"{value:b}"
    size = (value if value >= 0 else ~value).bit_length() + 1
    return f"{value & ((1 << size) - 1):0{size}b}"


def sized_bits(value: int, signed: bool, size: int) -> str:
    """The number in `size` bits, or in as few as it needs where that is 0 (24.8.13 to 24.8.17)."""
    out = to_bits(value, signed)
    if size and len(out) > size:
        raise EcnError(f"{value_shown(value)} does not fit into {size} bits (X.692 24.8.16)")
    return out.rjust(size, out[0] if signed else "0")


def from_bits(bits: str, signed: bool) -> int:
    if not bits:
        raise EcnError("no bits are no number")
    value = int(bits, 2)
    return value - (1 << len(bits)) if signed and bits[0] == "1" else value


def _decimal(value: int, step: Step) -> str:
    if abs(value) >= 10**MAX_DECIMAL_DIGITS:
        raise EcnError(
            f"{value_shown(value)} has more than {MAX_DECIMAL_DIGITS} digits, a bound of BCIR's own"
        )
    out = f"+{value}" if step.plus and value > 0 else str(value)
    if step.size and len(out) > step.size:
        raise EcnError(
            f"{value_shown(out)} does not fit into {step.size} characters (X.692 24.7.12)"
        )
    return out.rjust(step.size, step.pad)


def _from_decimal(text: str, step: Step) -> int:
    """The number that is written so: the padding stands before the sign (24.7.13)."""
    digits = text.lstrip(step.pad if step.size else "") or "0"
    number = digits[1:] if digits[0] in "+-" else digits
    if not (number.isascii() and number.isdigit()) or len(number) > MAX_DECIMAL_DIGITS:
        raise EcnError(f"{value_shown(text)} is no number that INT-TO-CHARS writes")
    return -int(number) if digits[0] == "-" else int(number)


def _listed(value, step: Step, clause: str):
    for source, result in step.table:
        if source == value:
            return result
    raise EcnError(f"{value_shown(value)} is not in the list (X.692 {clause})")


def _mapped(value: int, step: Step) -> int:
    for source, result in step.table:
        if within(value, source):
            return result
    raise EcnError(f"{value_shown(value)} is in no source of the mapping (X.692 24.3.10)")


def _truth(value: int, step: Step) -> bool:
    if step.true is not None and within(value, step.true):
        return True
    if step.false is not None and within(value, step.false):
        return False
    if step.true is not None and step.false is not None:
        raise EcnError(f"{value_shown(value)} is neither true nor false (X.692 24.6.8)")
    return step.true is None


def _character(bits: str, step: Step) -> str:
    code = from_bits(bits, False)
    if code > step.number:
        raise EcnError(
            f"{value_shown(code)} is no number of a character here (X.692 24.10.11.3, 24.11.5)"
        )
    return chr(code)


def _code(char: str, step: Step) -> str:
    if ord(char) > step.number:
        raise EcnError(f"{value_shown(char)} is not among the characters here (X.692 24.10.11.3)")
    return sized_bits(ord(char), False, step.size)


def _units(bits: str, size: int) -> tuple[str, ...]:
    if len(bits) % size:
        raise EcnError(f"{len(bits)} bits are no multiple of {size} (X.692 24.15.6)")
    return tuple(bits[i : i + size] for i in range(0, len(bits), size))


def bits_of(octets: bytes) -> str:
    return "".join(f"{octet:08b}" for octet in octets)


def octets_of(bits: str) -> bytes:
    if len(bits) % 8:
        raise EcnError(f"{len(bits)} bits are no whole number of octets")
    return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""


def _swapped(step: Step) -> Step:
    return replace(step, table=tuple((result, source) for source, result in step.table))


#: Each operation, from the source to the result.
_FORWARD = {
    "add": lambda v, s: v + s.number,
    "multiply": lambda v, s: v * s.number,
    "divide": lambda v, s: _towards_zero(v, s.number),
    "negate": lambda v, s: -v,
    "modulo": lambda v, s: v - _towards_zero(v, s.number) * s.number,
    "map": _mapped,
    "not": lambda v, s: not v,
    "truth-to-int": lambda v, s: s.number if v else 1 - s.number,
    "int-to-truth": _truth,
    "int-to-chars": _decimal,
    "int-to-bits": lambda v, s: sized_bits(v, s.signed, s.size),
    "bits-to-int": lambda v, s: from_bits(v, s.signed),
    "char-to-bits": _code,
    "char-in-list": lambda v, s: _listed(v, s, "24.10.10.4"),
    "bits-to-char": _character,
    "bits-in-list": lambda v, s: _listed(v, s, "24.11.6.4, 24.13.10"),
    "bit-to-bits": lambda v, s: _listed(v, s, "24.12"),
    "split-chars": lambda v, s: tuple(v),
    "split-bits": lambda v, s: _units(v, s.size),
    "split-octets": lambda v, s: _units(bits_of(v), 8),
    "join-chars": lambda v, s: "".join(v),
    "join-bits": lambda v, s: "".join(v),
    "join-octets": lambda v, s: octets_of("".join(v)),
}
#: And from the result to a source, which `Chain.back` sees to be one that gives this result.
_BACK = {
    "add": lambda v, s: v - s.number,
    "multiply": lambda v, s: _towards_zero(v, s.number),
    "divide": lambda v, s: v * s.number,
    "negate": lambda v, s: -v,
    "map": lambda v, s: _listed(v, _swapped(s), "24.3.10")[0][0],
    "not": lambda v, s: not v,
    "truth-to-int": lambda v, s: v == s.number,
    "int-to-truth": lambda v, s: (s.true if v else s.false)[0][0],
    "int-to-chars": _from_decimal,
    "int-to-bits": lambda v, s: from_bits(v, s.signed),
    "char-to-bits": _character,
    "char-in-list": lambda v, s: _listed(v, _swapped(s), "24.10.10.3"),
    "bits-to-char": _code,
    "bits-in-list": lambda v, s: _listed(v, _swapped(s), "24.13.8"),
    "bit-to-bits": lambda v, s: _listed(v, _swapped(s), "24.12.8"),
    "split-chars": lambda v, s: "".join(v),
    "split-bits": lambda v, s: "".join(v),
    "split-octets": lambda v, s: octets_of("".join(v)),
    "join-chars": lambda v, s: tuple(v),
    "join-bits": lambda v, s: _units(v, s.size),
    "join-octets": lambda v, s: _units(bits_of(v), s.size),
}


def _done(table, step: Step, value):
    if step.each:
        return tuple(table[step.op](one, step) for one in value)
    return table[step.op](value, step)


@dataclass(frozen=True)
class Chain:
    """An ordered list of transforms, from `source` to `result`. Only a `reversible` one goes `back`, and takes no value
    that would not come back as itself (24.2.8)."""

    steps: tuple[Step, ...]
    source: Kind
    result: Kind
    reversible: bool

    def apply(self, value):
        out = value
        for step in self.steps:
            out = _done(_FORWARD, step, out)
        if self.reversible and self.back(out) != value:
            raise EcnError(
                f"{value_shown(value)} does not come back from its transform (X.692 24.2.8)"
            )
        return out

    def back(self, value):
        """The source that gives this result. A result that none gives is an error of the encoding."""
        for step in reversed(self.steps):
            before = _done(_BACK, step, value)
            if _done(_FORWARD, step, before) != value:
                raise EcnError(f"{value_shown(value)} is no result of the transform")
            value = before
        return value

    def reach(self, low: int, high: int) -> tuple[int, int]:
        """The least and the greatest number that a chain of INT-TO-INT makes of those from `low` to `high`: each of its
        steps keeps their order or turns it round, but for a mapping, whose results are looked through."""
        for step in self.steps:
            if step.op == "map":
                results = [
                    result
                    for source, result in step.table
                    if any(a <= high and b >= low for a, b in source)
                ]
            else:
                results = [_FORWARD[step.op](n, step) for n in (low, high)]
            if not results:
                raise EcnError(f"a mapping has no result for a number from {low} to {high}")
            low, high = min(results), max(results)
        return low, high


# --- a list of transforms for a source ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """What the first transform of a list gets: its kind, and what is known of the class that it comes from: its
    bounds, and the characters of a string's effective alphabet."""

    kind: Kind
    bounds: tuple[int | None, int | None] = (None, None)
    alphabet: str | None = None
    #: The first source of a value mapping (19.4), where 24.8.8 lets INT-TO-BITS be `fixed-to-max`.
    mapping: bool = False


def _bounded(source: Source, first: bool, what: str, clause: str) -> tuple[int, int]:
    low, high = source.bounds
    if not first or low is None or high is None:
        raise EcnError(
            f"{what} is fixed-to-max, which only the first transform of a class with both bounds is (X.692 {clause})"
        )
    return low, high


def _rounded(size: int, unit: int) -> int:
    return -(-size // unit) * unit


def _int_to_int(t: Transform, source: Source, kind: Kind, first: bool) -> tuple[Step, Kind, bool]:
    if t.how in ("increment", "decrement"):
        return Step("add", number=t.number if t.how == "increment" else -t.number), kind, True
    if t.how == "subtract":
        low = source.bounds[0]
        if not first or low is None:
            raise EcnError(
                "subtract:lower-bound is the first transform of a class with a lower bound (X.692 24.3.9)"
            )
        return Step("add", number=-low), kind, True
    if t.how == "mapping":
        single = all(len(source) == 1 for source, _ in t.table)
        distinct = len({result for _, result in t.table}) == len(t.table)
        return Step("map", table=t.table), kind, single and distinct
    # 24.3.11: a quotient has one source where the value is a multiple. That of a composite has none, and no composite of
    # integers stands in a list that is reversible, as BITS-TO-INT, which makes them, never is.
    return Step(t.how, number=t.number), kind, t.how != "modulo"


def _int_to_chars(t: Transform, source: Source, kind: Kind, first: bool):
    size = max(t.size, 0)
    if t.size == FIXED_TO_MAX:
        plain = Step("", plus=t.plus)
        size = max(len(_decimal(n, plain)) for n in _bounded(source, first, str(t), "24.7.8"))
    return (
        Step("int-to-chars", size=size, plus=t.plus, pad=t.pad),
        Kind("characterstring", kind.many),
        True,
    )


def _int_to_bits(t: Transform, source: Source, kind: Kind, first: bool):
    signed = t.how == "twos-complement"
    size = max(t.size, 0) * t.unit
    if kind.many and t.size <= 0:
        raise EcnError(f"{t} of a composite needs a SIZE (X.692 24.8.7)")
    if t.size == FIXED_TO_MAX:
        ends = _bounded(source, first and source.mapping, str(t), "24.8.8")
        size = _rounded(max(len(to_bits(n, signed)) for n in ends), t.unit)
    return Step("int-to-bits", size=size, signed=signed), Kind("bitstring", kind.many, size), True


def _char_to_bits(t: Transform, source: Source, kind: Kind, first: bool):
    if t.how == "mapped":
        codes = tuple(bits for _, bits in t.table)
        sizes = {len(bits) for bits in codes}
        if kind.many and len(sizes) > 1:
            raise EcnError(f"{t} of a composite has bitstrings of one size (X.692 24.10.6)")
        result = Kind("bitstring", kind.many, sizes.pop() if len(sizes) == 1 else 0, codes)
        return Step("char-in-list", table=t.table), result, len(set(codes)) == len(codes)
    alphabet = source.alphabet if first else None
    if t.how == "compact":
        if not alphabet:
            raise EcnError(f"{t} AS compact needs an effective permitted alphabet (X.692 24.10.12)")
        most = len(alphabet) - 1
    else:
        most = max(map(ord, alphabet)) if alphabet else MAX_CHARACTER
    size = max(t.size, 0) * t.unit
    if t.size == FIXED_TO_MAX:
        size = _rounded(len(to_bits(most, False)), t.unit)
    elif t.size == VARIABLE and kind.many:
        raise EcnError(f"{t} of a composite needs a SIZE (X.692 24.8.7)")
    result = Kind("bitstring", kind.many, size)
    if t.how == "compact":
        ordered = enumerate(sorted(set(alphabet)))
        table = tuple((char, sized_bits(i, False, size)) for i, char in ordered)
        return Step("char-in-list", table=table), result, True
    return Step("char-to-bits", number=most, size=size), result, True


def _bits_to_char(t: Transform, source: Source, kind: Kind, first: bool):
    result = Kind("character", kind.many)
    if t.how == "mapped":
        return Step("bits-in-list", table=t.table), result, True
    return Step("bits-to-char", number=MAX_CHARACTER, size=kind.size), result, True


def _bits_to_bits(t: Transform, source: Source, kind: Kind, first: bool):
    codes = tuple(result for _, result in t.table)
    sizes = {len(bits) for bits in codes}
    if kind.many and len(sizes) > 1:
        raise EcnError(f"{t} of a composite has results of one size (X.692 24.13.9)")
    result = Kind("bitstring", kind.many, sizes.pop() if len(sizes) == 1 else 0, codes)
    return Step("bits-in-list", table=t.table), result, len(set(codes)) == len(codes)


def _bit_to_bits(t: Transform, source: Source, kind: Kind, first: bool):
    codes = tuple(bits for _, bits in t.table)
    if kind.many and len(codes[0]) != len(codes[1]):
        raise EcnError(f"{t} of a composite has patterns of one size (X.692 24.12.5)")
    size = len(codes[0]) if len(codes[0]) == len(codes[1]) else 0
    return Step("bit-to-bits", table=t.table), Kind("bitstring", kind.many, size, codes), True


def _int_to_bool(t: Transform, source: Source, kind: Kind, first: bool):
    single = all(
        ranges is not None and len(ranges) == 1 and ranges[0][0] == ranges[0][1]
        for ranges in (t.true, t.false)
    )
    return Step("int-to-truth", true=t.true, false=t.false), Kind("boolean", kind.many), single


#: For each transform the kinds that it takes, and what it becomes for a source of one of them.
_TRANSFORMS = {
    "INT-TO-INT": (("integer",), _int_to_int),
    "BOOL-TO-BOOL": (("boolean",), lambda t, s, k, f: (Step("not"), k, True)),
    "BOOL-TO-INT": (
        ("boolean",),
        lambda t, s, k, f: (
            Step("truth-to-int", number=int(t.how == "true-one")),
            Kind("integer", k.many),
            True,
        ),
    ),
    "INT-TO-BOOL": (("integer",), _int_to_bool),
    "INT-TO-CHARS": (("integer",), _int_to_chars),
    "INT-TO-BITS": (("integer",), _int_to_bits),
    "BITS-TO-INT": (
        ("bitstring",),
        lambda t, s, k, f: (
            Step("bits-to-int", signed=t.how == "twos-complement"),
            Kind("integer", k.many),
            False,
        ),
    ),
    "CHAR-TO-BITS": (("character",), _char_to_bits),
    "BITS-TO-CHAR": (("bitstring",), _bits_to_char),
    "BIT-TO-BITS": (("bit",), _bit_to_bits),
    "BITS-TO-BITS": (("bitstring",), _bits_to_bits),
}
#: Those that make a composite of one value, or one value of a composite: what they take and give, and the operation.
_COMPOSITES = {
    "CHARS-TO-COMPOSITE-CHAR": ("characterstring", False, "split-chars", Kind("character", True)),
    "BITS-TO-COMPOSITE-BITS": ("bitstring", False, "split-bits", Kind("bitstring", True)),
    "OCTETS-TO-COMPOSITE-BITS": ("octetstring", False, "split-octets", Kind("bitstring", True, 8)),
    "COMPOSITE-CHAR-TO-CHARS": ("character", True, "join-chars", Kind("characterstring")),
    "COMPOSITE-BITS-TO-BITS": ("bitstring", True, "join-bits", Kind("bitstring", joined=True)),
    "COMPOSITE-BITS-TO-OCTETS": ("bitstring", True, "join-octets", Kind("octetstring")),
}


def chain(transforms: Sequence[Transform], source: Source, reversible: bool = True) -> Chain:
    """The transforms of an ordered list for a source, each getting what the one before it gives (24.2.4.1). Where they
    are to be `reversible`, one that never is so is refused (24.2.8)."""
    steps, kind = [], source.kind
    for i, t in enumerate(transforms):
        if t.name in _COMPOSITES:
            wanted, many, op, result = _COMPOSITES[t.name]
            if kind.name != wanted or kind.many != many:
                raise EcnError(f"{t} does not take {kind} (X.692 24.2.4.1)")
            size = kind.size
            if op == "split-bits":
                size = t.unit
                result = replace(result, size=size, count=kind.size // size)
            elif op == "join-octets" and kind.size != 8:
                raise EcnError(f"{t} takes elements of eight bits (X.692 24.19.1)")
            elif op == "join-bits" and not kind.size:
                raise EcnError(f"{t} does not tell how many elements of no bits there are")
            elif op == "join-bits":
                result = replace(result, size=kind.count * size)
            steps.append(Step(op, size=size))
            kind = result
            continue
        takes, prepare = _TRANSFORMS[t.name]
        name = "bit" if t.name == "BIT-TO-BITS" and kind.many and kind.size == 1 else kind.name
        if name not in takes:
            raise EcnError(f"{t} does not take {kind} (X.692 24.2.4.1)")
        many, count = kind.many, kind.count
        step, kind, fits = prepare(t, source, kind, i == 0)
        kind = replace(kind, count=count)
        if reversible and not fits:
            raise EcnError(f"{t} is not reversible, as it is to be here (X.692 24.2.8)")
        steps.append(replace(step, each=many))
    return Chain(tuple(steps), source.kind, kind, reversible)


__all__ = [
    "FIXED_TO_MAX",
    "VARIABLE",
    "Chain",
    "Kind",
    "Source",
    "Step",
    "Transform",
    "bits_of",
    "chain",
    "from_bits",
    "octets_of",
    "overlap",
    "self_delimiting",
    "sized_bits",
    "to_bits",
    "within",
]
