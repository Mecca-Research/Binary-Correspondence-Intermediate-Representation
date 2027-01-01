"""Fixed views: a field of an encoding, read and written where it lies.

A decoder makes a value of an encoding, and a value takes room: a structure, and an arena for what the structure
leads to. On a ring between a driver and its server there is no room to take, and no need for it. Where every
value of a type has the same length and each field the same place, a field is read at its place, and nothing is
decoded. `placement.py` finds two such shapes on BCIR's boundaries, and this module writes the C for them from the
schema alone (the driver roadmap's "fixed-width generated views", 3.1):

* **A record under COER** (X.696): a SEQUENCE without OPTIONAL, DEFAULT or an extension marker, whose components
  are numbers with bounds, items of an enumeration that is not extensible, truths, octets of a fixed size, and
  such records again. It has no preamble (16.2), and each component is whole octets: a word of 1, 2, 4 or 8 octets
  by its bounds (10.3, 10.4), one octet for an item (11.3) or a truth (9).
* **An array under UPER or COER**: a SEQUENCE OF a fixed SIZE, of numbers with bounds. Under UPER there is no
  length below 64K elements (X.691 20.6), and each element has the bits that its range needs (13.2.5). Under COER
  the quantity goes first (X.696 17.2), and each element is a word.

What is written is one header and no unit: `static inline` functions over `<stddef.h>` and `<stdint.h>`, which
allocate nothing, call nothing and keep nothing. `<P><T>_check` answers 0 exactly where the octets are an encoding
of the type, so one call says all that a decoder would: the length, each number within its bounds, each item one
of its enumeration, each truth as X.696 9.2 has it, the padding of a last octet zero. After it each getter is a
load. A setter writes what it is given: what is outside the field's bounds is the caller's, and `check` tells.

`View.check`, `View.get` and `View.read` are the same rules in Python. They hold the places to the oracle's own
encoder and decoder where no compiler is at hand, and the header to themselves where one is.

The extents are the layout report's (`layout.py`): a view is refused where the report and this module's own
reading of the clauses are apart, so there is one truth about where a field lies. What has no fixed place is
refused by name.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .layout import layout
from .tags import Asn1Error, Universal

VIEWS_VERSION = 1

#: The widest element of an array: a token is no wider, and a load of five octets holds any place of it.
MAX_ELEMENT_BITS = 32


@dataclass(frozen=True)
class Field:
    """One component of a record: where it lies, and what its octets are."""

    path: str  # from the root on, components apart by "."
    name: str  # the same as an identifier of C
    at: int  # its first octet
    octets: int
    kind: str  # "unsigned", "signed", "item", "truth" or "octets"
    low: int = 0
    high: int = 0
    items: tuple[int, ...] = ()


@dataclass(frozen=True)
class View:
    """A type whose every encoding under a rule has the same places."""

    root: str
    rule: str  # "coer" or "uper"
    prefix: str
    octets: int
    fields: tuple[Field, ...] = ()
    #: An array's: how many elements, the bits of each, its bounds, and where the first one begins (in bits).
    count: int = 0
    bits: int = 0
    low: int = 0
    high: int = 0
    first: int = 0
    header_name: str = ""
    header: str = ""

    # --- the same rules in Python -----------------------------------------------------------------------------

    def field(self, path: str) -> Field:
        for one in self.fields:
            if one.path == path:
                return one
        raise Asn1Error(f"views: {self.root} has no field {path!r}")

    def get(self, octets: bytes, path: str):
        """A field of a record's encoding, which `check` has accepted."""
        f = self.field(path)
        raw = octets[f.at : f.at + f.octets]
        if f.kind == "octets":
            return bytes(raw)
        if f.kind == "truth":
            return raw[0] != 0
        return int.from_bytes(raw, "big", signed=f.kind == "signed")

    def at(self, octets: bytes, i: int) -> int:
        """An element of an array's encoding."""
        if not 0 <= i < self.count:
            raise Asn1Error(f"views: {self.root} has no element {i}")
        start = self.first + i * self.bits
        whole = int.from_bytes(octets, "big")
        field = (whole >> (8 * len(octets) - start - self.bits)) & ((1 << self.bits) - 1)
        if self.rule == "coer" and self.low < 0:
            return field - (1 << self.bits) if field >> (self.bits - 1) else field
        return field if self.rule == "coer" else self.low + field

    def read(self, octets: bytes) -> list[int]:
        return [self.at(octets, i) for i in range(self.count)]

    def check(self, octets: bytes) -> bool:
        """Whether the octets are an encoding of the type."""
        if len(octets) != self.octets:
            return False
        if self.count:
            if self.rule == "coer" and octets[: self.first // 8] != _quantity(self.count):
                return False
            used = self.first + self.count * self.bits
            if used % 8 and octets[-1] & ((1 << (8 - used % 8)) - 1):
                return False
            return all(self.low <= value <= self.high for value in self.read(octets))
        for f in self.fields:
            value = self.get(octets, f.path)
            if f.kind == "truth":
                if octets[f.at] not in (0x00, 0xFF):
                    return False
            elif f.kind == "item":
                if value not in f.items:
                    return False
            elif f.kind != "octets" and not f.low <= value <= f.high:
                return False
        return True


def _c_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _quantity(count: int) -> bytes:
    """X.696 17.2: how many octets the quantity has, then the quantity."""
    size = max(1, (count.bit_length() + 7) // 8)
    return bytes([size]) + count.to_bytes(size, "big")


def _bounds(kind, where: str) -> tuple[int, int]:
    """The two bounds of a number, which it has to have. With an extension marker beside them it has none that
    hold for good, and `value_bounds` gives none."""
    constraint = getattr(kind, "constraint", None)
    if constraint is None:
        raise Asn1Error(f"views: {where} is a number without two bounds, so it has no fixed place")
    low, high = constraint.value_bounds()
    if low is None or high is None:
        raise Asn1Error(f"views: {where} is a number without two bounds, so it has no fixed place")
    return low, high


def _word(low: int, high: int, where: str) -> tuple[int, str]:
    """X.696 10.3 and 10.4: the octets of a number by its bounds, and whether it has a sign."""
    if low >= 0:
        for octets in (1, 2, 4, 8):
            if high < 1 << (8 * octets):
                return octets, "unsigned"
    else:
        for octets in (1, 2, 4, 8):
            if low >= -(1 << (8 * octets - 1)) and high < 1 << (8 * octets - 1):
                return octets, "signed"
    raise Asn1Error(f"views: {where} has bounds beyond 64 bits, so it is no word")


def _resolved(kind):
    """A type behind its references."""
    seen = 0
    while type(kind).__name__ == "Reference":
        kind = kind.resolve()
        seen += 1
        if seen > 64:
            raise Asn1Error("views: a reference leads to itself")
    return kind


def _fields(kind, path: str, at: int, out: list) -> int:
    """The fields of a record from octet `at` on; returns where it ends."""
    kind = _resolved(kind)
    name = type(kind).__name__
    if name != "Sequence":
        raise Asn1Error(f"views: {path} is no SEQUENCE, so it is no record")
    if kind.extensible:
        raise Asn1Error(
            f"views: {path} has an extension marker, so a later version moves its fields"
        )
    for comp in kind.components:
        where = f"{path}.{comp.name}"
        if comp.optional or comp.has_default:
            raise Asn1Error(
                f"views: {where} is OPTIONAL or has a DEFAULT, so the record has no fixed places"
            )
        inner = _resolved(comp.type)
        if type(inner).__name__ == "Sequence":
            at = _fields(inner, where, at, out)
            continue
        universal = getattr(inner, "universal", None)
        c_name = _c_name(where.split(".", 1)[1])
        if universal == Universal.INTEGER:
            low, high = _bounds(inner, where)
            octets, kind_of = _word(low, high, where)
            out.append(Field(where, c_name, at, octets, kind_of, low, high))
        elif universal == Universal.ENUMERATED:
            numbers = tuple(sorted(number for _name, number in inner.enumeration))
            if inner.enum_extensible or not numbers or numbers[0] < 0 or numbers[-1] > 127:
                raise Asn1Error(
                    f"views: {where} is an enumeration that one octet does not hold for good"
                )
            octets = 1
            out.append(Field(where, c_name, at, 1, "item", numbers[0], numbers[-1], numbers))
        elif universal == Universal.BOOLEAN:
            octets = 1
            out.append(Field(where, c_name, at, 1, "truth", 0, 1))
        elif universal == Universal.OCTET_STRING:
            from .per import _size_bounds

            low, high, extensible = _size_bounds(inner)
            if extensible or high is None or low != high or low == 0:
                raise Asn1Error(
                    f"views: {where} is octets of no fixed size, so it has no fixed place"
                )
            octets = low
            out.append(Field(where, c_name, at, low, "octets"))
        else:
            raise Asn1Error(
                f"views: {where} is a {getattr(inner, 'name', name)}, which has no fixed place"
            )
        at += octets
    return at


def _held_to_the_report(kind, root: str, rule: str, fields, bits: int) -> None:
    """The layout report has the same extents, or there is no view."""
    report = layout(kind, rule, root)
    rows = {row.path: row for row in report.rows}
    if report.min_bits != bits or report.max_bits != bits:
        raise Asn1Error(
            f"views: {root} has {bits} bits here and {report.min_bits}..{report.max_bits} in the layout report"
        )
    for f in fields:
        row = rows.get(f.path)
        if row is None or row.min_bits != 8 * f.octets or row.max_bits != 8 * f.octets:
            raise Asn1Error(
                f"views: {f.path} has {8 * f.octets} bits here and others in the layout report"
            )


def record_view(types: dict, root: str, *, prefix: str) -> View:
    """The view of a record under COER."""
    _a_prefix(prefix)
    if root not in types:
        raise Asn1Error(f"views: no type is called {root!r}")
    fields: list[Field] = []
    octets = _fields(types[root], root, 0, fields)
    if not fields:
        raise Asn1Error(f"views: {root} has no field")
    names = [f.name for f in fields]
    if (
        len(set(names)) != len(names)
        or "check" in names
        or any(n.startswith("set_") for n in names)
    ):
        raise Asn1Error(f"views: two fields of {root} would have one name in C")
    _held_to_the_report(types[root], root, "coer", fields, 8 * octets)
    view = View(root, "coer", prefix, octets, tuple(fields))
    name = f"{prefix}{_c_name(root).lower()}_view.h"
    return View(
        root,
        "coer",
        prefix,
        octets,
        tuple(fields),
        header_name=name,
        header=_record_header(view, name),
    )


def array_view(types: dict, root: str, *, prefix: str, rule: str = "uper") -> View:
    """The view of an array of a fixed size, under UPER or COER."""
    from .per import _size_bounds, _size_root

    _a_prefix(prefix)
    if rule not in ("uper", "coer"):
        raise Asn1Error(f"views: an array has a view under uper or coer, not under {rule!r}")
    if root not in types:
        raise Asn1Error(f"views: no type is called {root!r}")
    kind = _resolved(types[root])
    if type(kind).__name__ != "SequenceOf":
        raise Asn1Error(f"views: {root} is no SEQUENCE OF, so it is no array")
    # X.691 11.9's pair forgets an upper bound of 64K and beyond: the root's own bounds have it
    _low, _high, extensible = _size_bounds(kind)
    low_size, high_size = _size_root(kind)
    if extensible or high_size is None or low_size != high_size or low_size == 0:
        raise Asn1Error(f"views: {root} has no fixed SIZE, so its elements have no fixed places")
    count = low_size
    element = _resolved(kind.element)
    if getattr(element, "universal", None) != Universal.INTEGER:
        raise Asn1Error(f"views: the elements of {root} are no numbers")
    low, high = _bounds(element, f"{root}'s element")
    if rule == "uper":
        if count >= 65536:
            raise Asn1Error(
                f"views: {root} has 64K elements or more, which X.691 11.9 writes in fragments"
            )
        bits, first = (high - low).bit_length(), 0
        if bits == 0:
            raise Asn1Error(f"views: the elements of {root} have one value and no bits")
    else:
        octets, _signed = _word(low, high, f"{root}'s element")
        bits, first = 8 * octets, 8 * len(_quantity(count))
    if bits > MAX_ELEMENT_BITS:
        raise Asn1Error(
            f"views: the elements of {root} have {bits} bits, more than {MAX_ELEMENT_BITS}"
        )
    total = first + count * bits
    _held_to_the_report(types[root], root, rule, (), total)
    size = (total + 7) // 8
    view = View(root, rule, prefix, size, (), count, bits, low, high, first)
    name = f"{prefix}{_c_name(root).lower()}_{rule}_view.h"
    return View(
        root, rule, prefix, size, (), count, bits, low, high, first, name, _array_header(view, name)
    )


def view(types: dict, root: str, *, prefix: str, rule: str | None = None) -> View:
    """The view of a type by its shape: a record's under COER, an array's under `rule` (UPER where none is said)."""
    if root in types and type(_resolved(types[root])).__name__ == "SequenceOf":
        return array_view(types, root, prefix=prefix, rule=rule or "uper")
    if rule not in (None, "coer"):
        raise Asn1Error(f"views: a record has a view under coer, not under {rule!r}")
    return record_view(types, root, prefix=prefix)


def _a_prefix(prefix: str) -> None:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix):
        raise Asn1Error(f"views: prefix {prefix!r} is not a C identifier prefix")


# --- the header -------------------------------------------------------------------------------------------------------

_C_TYPES = {("unsigned", 1): "uint8_t", ("unsigned", 2): "uint16_t", ("unsigned", 4): "uint32_t",
            ("unsigned", 8): "uint64_t", ("signed", 1): "int8_t", ("signed", 2): "int16_t",
            ("signed", 4): "int32_t", ("signed", 8): "int64_t"}  # fmt: skip


def _number(value: int) -> str:
    """A constant of C for a number of up to 64 bits."""
    if value == -(1 << 63):
        return "INT64_MIN"
    if value < 0:
        return f"(-INT64_C({-value}))"
    return f"UINT64_C({value})" if value >= 1 << 31 else f"{value}"


def _unsigned(octets: int) -> str:
    """The type of C that a word of so many octets is loaded as: the narrowest, which a compiler knows as a swap."""
    return "uint64_t" if octets > 4 else "uint32_t"


def _load(at: int, octets: int, name: str = "r") -> str:
    """The octets of a word as one unsigned number."""
    u = _unsigned(octets)
    parts = [f"({u}){name}[{at + i}] << {8 * (octets - 1 - i)}" for i in range(octets - 1)]
    parts.append(f"({u}){name}[{at + octets - 1}]")
    return (
        " | ".join(parts)
        if octets < 8
        else " |\n      ".join(" | ".join(parts[i : i + 4]) for i in (0, 4))
    )


def _stores(at: int, octets: int, name: str = "r") -> list[str]:
    """A word's octets from an unsigned number `u`."""
    parts = [f"{name}[{at + i}] = (uint8_t)(u >> {8 * (octets - 1 - i)});" for i in range(octets)]
    return ["  " + " ".join(parts[i : i + 4]) for i in range(0, octets, 4)]


def _value(ctype: str, signed: bool, bits: int) -> str:
    """The number that the unsigned `u` of so many bits stands for: as it is, or by two's complement."""
    if not signed:
        return f"({ctype})u"
    if bits == 64:
        return "(u >> 63) ? (int64_t)(u & INT64_MAX) + INT64_MIN : (int64_t)u"
    sign = 1 << (bits - 1)
    return f"({ctype})((u & {sign}u) ? (int64_t)(u & {sign - 1}u) - {sign} : (int64_t)u)"


def _head(name: str, said: str) -> list[str]:
    guard = _c_name(name).upper()
    return [
        "/* Generated by bcir.asn1.views -- do not edit.",
        f"   {said} */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
    ]


def _record_header(view: View, name: str) -> str:
    P, T = view.prefix, _c_name(view.root)
    out = _head(
        name, f"{view.root} under COER (X.696): {view.octets} octets, each field at its place."
    )
    out += [f"#define {P.upper()}{T.upper()}_OCTETS {view.octets}u", ""]
    checks = []
    for f in view.fields:
        get, put = f"{P}{T}_{f.name}", f"{P}{T}_set_{f.name}"
        out.append(f"/* {f.path}: octets {f.at} to {f.at + f.octets - 1} */")
        if f.kind == "octets":
            out += [
                f"static inline const uint8_t *{get}(const uint8_t *r) {{ return r + {f.at}; }}",
                f"static inline void {put}(uint8_t *r, const uint8_t *v) {{",
                "  size_t i;",
                f"  for (i = 0; i < {f.octets}u; i++) r[{f.at}u + i] = v[i];",
                "}",
            ]
            continue
        if f.kind == "truth":
            out += [
                f"static inline int {get}(const uint8_t *r) {{ return r[{f.at}] != 0u; }}",
                f"static inline void {put}(uint8_t *r, int v) {{ r[{f.at}] = v ? 0xFFu : 0x00u; }}",
            ]
            checks.append(f"  if (r[{f.at}] != 0x00u && r[{f.at}] != 0xFFu) return 1;")
            continue
        if f.kind == "item":
            out += [
                f"static inline uint32_t {get}(const uint8_t *r) {{ return r[{f.at}]; }}",
                f"static inline void {put}(uint8_t *r, uint32_t v) {{ r[{f.at}] = (uint8_t)v; }}",
            ]
            if f.items == tuple(range(f.items[0], f.items[-1] + 1)):
                low = f"r[{f.at}] < {f.items[0]}u || " if f.items[0] else ""
                checks.append(f"  if ({low}r[{f.at}] > {f.items[-1]}u) return 1;")
            else:
                among = " && ".join(f"r[{f.at}] != {n}u" for n in f.items)
                checks.append(f"  if ({among}) return 1;")
            continue
        ctype = _C_TYPES[(f.kind, f.octets)]
        out += [
            f"static inline {ctype} {get}(const uint8_t *r) {{",
            f"  const {_unsigned(f.octets)} u = {_load(f.at, f.octets)};",
            f"  return {_value(ctype, f.kind == 'signed', 8 * f.octets)};",
            "}",
            f"static inline void {put}(uint8_t *r, {ctype} v) {{",
            "  const uint64_t u = (uint64_t)v;",
            *_stores(f.at, f.octets),
            "}",
        ]
        widest = (0, (1 << (8 * f.octets)) - 1) if f.kind == "unsigned" else (
            -(1 << (8 * f.octets - 1)), (1 << (8 * f.octets - 1)) - 1)  # fmt: skip
        tests = []
        if f.low > widest[0]:
            tests.append(f"{get}(r) < {_number(f.low)}")
        if f.high < widest[1]:
            tests.append(f"{get}(r) > {_number(f.high)}")
        if tests:
            checks.append(f"  if ({' || '.join(tests)}) return 1;")
    out += [
        "",
        f"/* 0 where the {view.octets} octets are an encoding of {view.root}: what a decoder would refuse is refused. */",
        f"static inline int {P}{T}_check(const uint8_t *r, size_t n) {{",
        f"  if (n != {view.octets}u) return 1;",
        *(checks or ["  (void)r; /* every octet of every field is a value of it */"]),
        "  return 0;",
        "}",
        "",
        "#endif",
        "",
    ]
    return _fitted(out)


def _fitted(lines: list[str]) -> str:
    """The lines of a header, none longer than 120: a long one is broken behind an operator."""
    fitted = []
    for line in lines:
        while len(line) > 118:
            cut = max(
                line.rfind(" | ", 0, 112), line.rfind(" || ", 0, 112), line.rfind(" & ", 0, 112)
            )
            if cut < 40:
                break
            end = line.index(" ", cut + 1)
            fitted.append(line[:end])
            line = " " * (len(line) - len(line.lstrip()) + 4) + line[end + 1 :]
        fitted.append(line)
    return "\n".join(fitted)


def _group_reads(view: View, of, per: int) -> list[str]:
    """Each element of a group from the octets that have its bits."""
    out, mask = [], (1 << view.bits) - 1
    for j in range(per):
        first, last = j * view.bits // 8, (j * view.bits + view.bits - 1) // 8
        octets = [
            f"(uint64_t)s[{k}] << {8 * (last - k)}" if k < last else f"(uint64_t)s[{k}]"
            for k in range(first, last + 1)
        ]
        down = 8 * (last + 1) - (j + 1) * view.bits
        out.append(f"    f = (({' | '.join(octets)}) >> {down}) & UINT64_C({mask});")
        if view.high - view.low != mask:
            out.append(f"    bad |= (uint64_t)(f > UINT64_C({view.high - view.low}));")
        out.append(f"    dst[i + {j}u] = {of('f')};")
    return out


def _group_writes(view: View, back, per: int, stride: int) -> list[str]:
    """Each octet of a group from the elements that have bits in it."""
    out, mask = [], (1 << view.bits) - 1
    for j in range(per):
        out.append(f"    const uint64_t v{j} = {back(f'src[i + {j}u]')} & UINT64_C({mask});")
    for k in range(stride):
        parts = []
        for j in range(per):
            start, end = j * view.bits, (j + 1) * view.bits
            if start >= 8 * k + 8 or end <= 8 * k:
                continue
            shift = end - (8 * k + 8)
            parts.append(f"v{j} >> {shift}" if shift >= 0 else f"v{j} << {-shift}")
        out.append(f"    s[{k}] = (uint8_t)({' | '.join(parts)});")
    return out


def _outside(view: View, value: str, signed: bool, mask: int) -> list[str]:
    """The tests that a word is outside the bounds of its element, where the word can be."""
    widest = (-(1 << (view.bits - 1)), (1 << (view.bits - 1)) - 1) if signed else (0, mask)
    out = []
    if view.low > widest[0]:
        out.append(f"{value} < {_number(view.low)}")
    if view.high < widest[1]:
        out.append(f"{value} > {_number(view.high)}")
    return out


def _refusing(outside: list[str], octets: int) -> list[str]:
    """What a bulk read does about a word outside its bounds. Narrow words are gathered and told at the end, which
    a compiler turns into wide loads and compares; wide ones end the read at once, which it predicts."""
    if not outside:
        return []
    if octets <= 2:
        return [f"    bad |= (unsigned)({' || '.join(outside)});"]
    return [f"    if ({' || '.join(outside)}) return 1;"]


def _array_header(view: View, name: str) -> str:
    P, T, R = view.prefix, _c_name(view.root), view.rule
    U = f"{P.upper()}{T.upper()}"
    signed = view.low < 0
    if R == "coer":
        width = view.bits
    elif signed:
        width = next(
            w for w in (8, 16, 32, 64) if -(1 << (w - 1)) <= view.low and view.high < 1 << (w - 1)
        )
    else:
        width = next(w for w in (8, 16, 32) if view.high < 1 << w)
    ctype = f"int{width}_t" if signed else f"uint{width}_t"
    # what an element's bits stand for: the bits themselves above a bound that is not below zero, else by int64_t
    of = (lambda f: f"({ctype})((int64_t)({f}) + {_number(view.low)})") if signed else (
        lambda f: f"({ctype})({_number(view.low)} + ({f}))" if view.low else f"({ctype})({f})")  # fmt: skip
    back = (lambda v: f"(uint64_t)((int64_t){v} - {_number(view.low)})") if signed else (
        lambda v: f"((uint64_t){v} - {_number(view.low)})" if view.low else f"(uint64_t){v}")  # fmt: skip
    rule = "UPER (X.691)" if R == "uper" else "COER (X.696)"
    out = _head(
        name,
        f"{view.root} under {rule}: {view.count} elements of {view.bits} bits from bit {view.first} on, "
        f"{view.octets} octets.",
    )
    out += [
        f"#define {U}_COUNT {view.count}u",
        f"#define {U}_{R.upper()}_OCTETS {view.octets}u",
        "",
    ]
    mask = (1 << view.bits) - 1
    # X.691 writes an element's bits behind the last one's: every `per` elements end at an octet, `stride` on
    per, stride = 8 // math.gcd(view.bits, 8), view.bits // math.gcd(view.bits, 8)
    if R == "uper":
        # a field of up to 32 bits from any bit of an octet on lies in five octets at the most
        out += [
            f"/* The bits of the element `i`, which is below {view.count}: how far it is above the lower bound. */",
            f"static inline uint64_t {P}{T}_{R}_bits(const uint8_t *s, size_t i) {{",
            f"  const size_t bit = i * {view.bits}u, need = ((bit & 7u) + {view.bits}u + 7u) >> 3;",
            "  uint64_t acc = 0;",
            "  size_t k;",
            "  for (k = 0; k < need; k++) acc = acc << 8 | s[(bit >> 3) + k];",
            f"  return (acc >> (need * 8u - (bit & 7u) - {view.bits}u)) & UINT64_C({mask});",
            "}",
            "",
            f"/* The element `i`, which is below {view.count}. */",
            f"static inline {ctype} {P}{T}_{R}_at(const uint8_t *s, size_t i) {{",
            f"  return {of(f'{P}{T}_{R}_bits(s, i)')};",
            "}",
            "",
            f"/* All of them into `dst`, which has room for {view.count}; 0 where the `n` octets are an encoding, "
            "as `check` has it.",
            f"   {per} elements end at an octet, {stride} octets on: those go by whole groups, each octet read "
            "once, and",
            "   what is left bit by bit. */",
            f"static inline int {P}{T}_{R}_read(const uint8_t *s, size_t n, {ctype} *dst) {{",
            "  uint64_t acc = 0, f, bad = 0;",
            "  unsigned have = 0;",
            "  size_t i = 0, at;",
            f"  if (n != {view.octets}u) return 1;",
            f"  for (; i + {per}u <= {view.count}u; i += {per}u, s += {stride}u) {{",
            *_group_reads(view, of, per),
            "  }",
            f"  for (at = 0; i < {view.count}u; i++) {{",
            f"    while (have < {view.bits}u) {{",
            "      acc = acc << 8 | s[at++];",
            "      have += 8u;",
            "    }",
            f"    have -= {view.bits}u;",
            f"    f = (acc >> have) & UINT64_C({mask});",
            f"    bad |= (uint64_t)(f > UINT64_C({view.high - view.low}));",
            f"    dst[i] = {of('f')};",
            "  }",
            "  if (have) bad |= acc & ((UINT64_C(1) << have) - 1u); /* the bits behind the last element are zeros */",
            "  return bad != 0u;",
            "}",
            "",
            f"/* The encoding of the {view.count} elements of `src`, each within its bounds, into `s`. */",
            f"static inline void {P}{T}_{R}_write(const {ctype} *src, uint8_t *s) {{",
            "  uint64_t acc = 0;",
            "  unsigned have = 0;",
            "  size_t i = 0, at;",
            f"  for (; i + {per}u <= {view.count}u; i += {per}u, s += {stride}u) {{",
            *_group_writes(view, back, per, stride),
            "  }",
            f"  for (at = 0; i < {view.count}u; i++) {{",
            f"    acc = acc << {view.bits}u | ({back('src[i]')} & UINT64_C({mask}));",
            f"    have += {view.bits}u;",
            "    while (have >= 8u) {",
            "      have -= 8u;",
            "      s[at++] = (uint8_t)(acc >> have);",
            "    }",
            "  }",
            "  if (have) s[at] = (uint8_t)(acc << (8u - have));",
            "}",
            "",
        ]
        spare = (8 - (view.count * view.bits) % 8) % 8
        tests = [f"  if (n != {view.octets}u) return 1;"]
        if spare:
            tests.append(f"  if (s[{view.octets - 1}] & {(1 << spare) - 1}u) return 1;")
        if view.high - view.low != mask:
            tests += [
                f"  for (i = 0; i < {view.count}u; i++)",
                f"    if ({P}{T}_{R}_bits(s, i) > UINT64_C({view.high - view.low})) return 1;",
            ]
    else:
        octets, head = view.bits // 8, view.first // 8
        load, value = _load(0, octets, "e"), _value(ctype, signed, view.bits)
        stores = _stores(0, octets, "e")[0].strip()
        quantity = _quantity(view.count)
        out += [
            f"/* The element `i`, which is below {view.count}. */",
            f"static inline {ctype} {P}{T}_{R}_at(const uint8_t *s, size_t i) {{",
            f"  const uint8_t *e = s + {head}u + i * {octets}u;",
            f"  const {_unsigned(octets)} u = {load};",
            f"  return {value};",
            "}",
            "",
            f"/* All of them into `dst`, which has room for {view.count}; 0 where the `n` octets are an encoding, "
            "as `check` has it. */",
            f"static inline int {P}{T}_{R}_read(const uint8_t *s, size_t n, {ctype} *dst) {{",
            "  unsigned bad = 0;",
            "  size_t i;",
            f"  if (n != {view.octets}u) return 1;",
            *(f"  if (s[{i}] != {octet}u) return 1;" for i, octet in enumerate(quantity)),
            f"  for (i = 0; i < {view.count}u; i++) {{",
            f"    const {ctype} v = {P}{T}_{R}_at(s, i);",
            *_refusing(_outside(view, "v", signed, mask), octets),
            "    dst[i] = v;",
            "  }",
            "  return bad != 0u;",
            "}",
            "",
            f"/* The encoding of the {view.count} elements of `src`, each within its bounds, into `s`. */",
            f"static inline void {P}{T}_{R}_write(const {ctype} *src, uint8_t *s) {{",
            "  size_t i;",
            *(f"  s[{i}] = {octet}u;" for i, octet in enumerate(quantity)),
            f"  for (i = 0; i < {view.count}u; i++) {{",
            f"    uint8_t *e = s + {head}u + i * {octets}u;",
            "    const uint64_t u = (uint64_t)src[i];",
            f"    {stores}",
            "  }",
            "}",
            "",
        ]
        tests = [f"  if (n != {view.octets}u) return 1;"]
        tests += [f"  if (s[{i}] != {octet}u) return 1;" for i, octet in enumerate(quantity)]
        bounds = _outside(view, f"{P}{T}_{R}_at(s, i)", signed, mask)
        if bounds:
            tests += [
                f"  for (i = 0; i < {view.count}u; i++)",
                f"    if ({' || '.join(bounds)}) return 1;",
            ]
    loops = any("for (i" in line for line in tests)
    if len(tests) == 1:
        tests.insert(0, "  (void)s; /* every bit of every element is a value of it */")
    out += [
        f"/* 0 where the octets are an encoding of {view.root}: what a decoder would refuse is refused. */",
        f"static inline int {P}{T}_{R}_check(const uint8_t *s, size_t n) {{",
        *(["  size_t i;"] if loops else []),
        *tests,
        "  return 0;",
        "}",
        "",
        "#endif",
        "",
    ]
    return _fitted(out)


# --- the header, asked ------------------------------------------------------------------------------------------------

_ASKS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int nibble(int c) {
  return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}

static void hex(const uint8_t *at, size_t n) {
  size_t i;
  for (i = 0; i < n; i++) printf("%02x", at[i]);
}

/* One line a question: the octets in hex, `-` for none. The answer is what `check` says and, where that is 0, what
   @SAYS@. With a number for an argument it asks nothing: it reads every line, and then times going over all of them,
   in so many rounds of as many passes as fill about twenty milliseconds, and prints the nanoseconds of the shortest
   round and its passes. */
int main(int argc, char **argv) {
  static char line[1 << 17];
  unsigned rounds = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 0u, passes = 0, r, p;
  uint8_t **kept = NULL;
  size_t lines = 0, room = 0, i;
  uint64_t best = UINT64_MAX, sum = 0;
  while (fgets(line, sizeof line, stdin)) {
    size_t n = 0;
    const char *at = line;
    uint8_t *in = (uint8_t *)malloc(strlen(line) / 2 + 1);
    uint8_t *octets;
    if (in == NULL) return 3;
    for (; nibble(at[0]) >= 0 && nibble(at[1]) >= 0; at += 2) in[n++] = (uint8_t)(nibble(at[0]) << 4 | nibble(at[1]));
    /* in memory of its own size, so that a sanitizer sees a read beyond it */
    octets = (uint8_t *)malloc(n ? n : 1u);
    if (octets == NULL) return 3;
    memcpy(octets, in, n);
    free(in);
    if (rounds) {
      if (CHECK(octets, n) != 0) return 5;
      if (lines == room) {
        room = room ? 2 * room : 64;
        kept = (uint8_t **)realloc(kept, room * sizeof *kept);
        if (kept == NULL) return 3;
      }
      kept[lines++] = octets;
      continue;
    }
    if (CHECK(octets, n) != 0) {
@REFUSED@
      puts("refused");
    } else {
@ANSWER@
    }
    free(octets);
  }
  for (r = 0; r < rounds + 1u && rounds; r++) {
    struct timespec a, b;
    uint64_t took;
    const unsigned times = passes ? passes : 1u;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (p = 0; p < times; p++)
      for (i = 0; i < lines; i++) {
@TIMED@
      }
    clock_gettime(CLOCK_MONOTONIC, &b);
    took = (uint64_t)(b.tv_sec - a.tv_sec) * 1000000000u + (uint64_t)b.tv_nsec - (uint64_t)a.tv_nsec;
    if (passes == 0u) { /* the first time over says how many passes a round has */
      passes = took >= 20000000u ? 1u : (unsigned)(20000000u / (took ? took : 1u));
      if (passes > 10000000u) passes = 10000000u;
      if (passes == 0u) passes = 1u;
    } else if (took < best) {
      best = took;
    }
  }
  if (rounds) printf("%llu %u %llu\n", (unsigned long long)best, passes, (unsigned long long)sum);
  for (i = 0; i < lines; i++) free(kept[i]);
  free(kept);
  return 0;
}
"""


def asks(view: View) -> str:
    """A program that answers for the header: what `check` says of each line of octets and, where it accepts them,
    each field as its getter has it and the octets that the setters make of those; of an array the elements as
    `read` and as `at` have them and the octets that `write` makes."""
    P, T = view.prefix, _c_name(view.root)
    if view.count:
        R = f"{P}{T}_{view.rule}"
        ctype = re.search(rf"static inline (\w+) {R}_at", view.header).group(1)
        answer = [
            f"static {ctype} all[{view.count}];",
            f"static uint8_t back[{view.octets}];",
            "size_t k;",
            f"if ({R}_read(octets, n, all) != 0) return 6;",
            f"for (k = 0; k < {view.count}u; k++) {{",
            f"  if ({R}_at(octets, k) != all[k]) return 6;",
            '  printf("%lld ", (long long)all[k]);',
            "}",
            f"{R}_write(all, back);",
            f"hex(back, {view.octets}u);",
            'puts("");',
        ]
        timed = [
            f"static {ctype} all[{view.count}];",
            f"if ({R}_read(kept[i], {view.octets}u, all) != 0) return 5;",
            f"sum += all[i % {view.count}u];",
        ]
        says, check = "each element and the octets that writing them makes", f"{R}_check"
    else:
        answer = [f"uint8_t back[{view.octets}];", f"memset(back, 0xA5, {view.octets}u);"]
        timed = []
        for f in view.fields:
            get, put = f"{P}{T}_{f.name}", f"{P}{T}_set_{f.name}"
            if f.kind == "octets":
                answer += [
                    f"hex({get}(octets), {f.octets}u);",
                    'printf(" ");',
                    f"{put}(back, {get}(octets));",
                ]
                timed.append(f"sum += {get}(kept[i])[0];")
            elif f.kind == "signed":
                answer += [
                    f'printf("%lld ", (long long){get}(octets));',
                    f"{put}(back, {get}(octets));",
                ]
                timed.append(f"sum += (uint64_t){get}(kept[i]);")
            else:
                answer += [
                    f'printf("%llu ", (unsigned long long){get}(octets));',
                    f"{put}(back, {get}(octets));",
                ]
                timed.append(f"sum += (uint64_t){get}(kept[i]);")
        answer += [f"hex(back, {view.octets}u);", 'puts("");']
        timed.insert(0, f"if ({P}{T}_check(kept[i], {view.octets}u) != 0) return 5;")
        says, check = "each field and the octets that setting them makes", f"{P}{T}_check"
    body = _ASKS.replace("@SAYS@", says)
    # what `check` refuses, `read` refuses too
    body = body.replace(
        "@REFUSED@",
        f"      static {ctype} none[{view.count}];\n      if ({R}_read(octets, n, none) == 0) return 7;"
        if view.count
        else "",
    )
    body = body.replace("@ANSWER@", "\n".join("      " + line for line in answer))
    body = body.replace("@TIMED@", "\n".join("        " + line for line in timed))
    return (
        "#define _POSIX_C_SOURCE 200809L\n"
        f'#include "{view.header_name}"\n'
        f"#define CHECK {check}\n" + body
    )


def answer(view: View, octets: bytes) -> str:
    """What `asks`'s program says of some octets, by the rules in Python."""
    if not view.check(octets):
        return "refused"
    if view.count:
        return "".join(f"{value} " for value in view.read(octets)) + octets.hex()
    said = []
    for f in view.fields:
        value = view.get(octets, f.path)
        said.append(value.hex() if f.kind == "octets" else str(int(value)))
    return "".join(one + " " for one in said) + octets.hex()


def run(
    view: View, lines: list[bytes], *, cc: str, flags: tuple[str, ...] = ("-O2",), rounds: int = 0
):
    """The header at work: its answers to `lines`, one for each, or with `rounds` the nanoseconds that one time
    over all lines took in the shortest round (each of which `check` has to accept). Raises where it does not
    compile."""
    import os
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for name, body in ((view.header_name, view.header), ("asks.c", asks(view))):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(body)
        binary = os.path.join(tmp, "asks")
        argv = [
            cc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            *flags,
            "-I",
            tmp,
            os.path.join(tmp, "asks.c"),
        ]
        built = subprocess.run([*argv, "-o", binary], capture_output=True, text=True, timeout=600)
        if built.returncode != 0:
            raise Asn1Error(
                f"views: the header of {view.root} does not compile: {built.stderr[:800]}"
            )
        ran = subprocess.run(
            [binary, *([str(rounds)] if rounds else [])],
            input="".join((one.hex() or "-") + "\n" for one in lines),
            capture_output=True,
            text=True,
            timeout=600,
        )
    if ran.returncode != 0:
        raise Asn1Error(
            f"views: the header of {view.root} ended with {ran.returncode}: {ran.stderr[-600:]}"
        )
    if rounds:
        best, passes = (int(word) for word in ran.stdout.split()[:2])
        return best / passes
    return ran.stdout.splitlines()


__all__ = [
    "MAX_ELEMENT_BITS",
    "VIEWS_VERSION",
    "Field",
    "View",
    "answer",
    "array_view",
    "asks",
    "record_view",
    "run",
    "view",
]
