"""IF-7: the bit-layout report -- an interface control document, in asn1scc's intent though not in
its format, rendered from the schema for UPER, APER and COER.

A certificate (`certified.Certificate`) says which rule was chosen for a value; an auditor then
asks what that rule makes of each field. This answers it per field: the form the rule gives the
field (with the clause it follows), and how many bits the field can take -- exact where the rule
makes it fixed-size, a range where it does not, no upper bound (None) where nothing in the schema
gives one. The certificate carries the report for the rule it selected
(`select_certified(..., layout=True)`).

**The bounds are sound, not approximate.** Every encoding of every value of the type lies inside
its row's [min, max] -- that is the gate (`bcir/tests/test_asn1_if7.py` holds every corpus type's
generated values to it, under each rule) -- and a field the rule makes fixed-size has min == max.
Where a form's exact extent would need the value (an aligned field's padding, which depends on the
bit offset; a length's width past 127), the range covers every case rather than guessing one.

DER is not laid out: its lengths are self-describing, so its layout is the TLV tree a decoder
already prints (`python -m bcir.frontends.asn1 --decode`), and a report of bit positions would
describe nothing a reader could not see.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from .constraints import ieee_width
from .oer import encode_tag
from .oer_time import OER_TIMES
from .per_time import PER_TIMES
from .schema import split_root
from .tags import Asn1Error, Universal
from .values import CONTENTS_CODECS, time_violation

#: The rules laid out, and the name each goes by in a selection certificate.
LAYOUT_RULES = {
    "uper": "CANONICAL-PER-UNALIGNED",
    "aper": "CANONICAL-PER-ALIGNED",
    "coer": "COER",
}
LAYOUT_VERSION = 1

#: The fewest bits of X.690's contents octets: an OBJECT IDENTIFIER has two arcs in one octet at
#: least, a RELATIVE-OID and a RELATIVE-OID-IRI one arc, and an OID-IRI a solidus and an arc.
_LEAST_CONTENTS = {
    Universal.OBJECT_IDENTIFIER: 8,
    Universal.RELATIVE_OID: 8,
    Universal.OID_IRI: 16,
    Universal.RELATIVE_OID_IRI: 8,
}

#: Nesting a recursive type is laid out to before its rows say "recursive" and stop bounding.
_MAX_DEPTH = 12


@dataclass(frozen=True)
class Row:
    """One field: where it is, what it is, what the rule makes of it, and its extent in bits."""

    path: str
    depth: int
    asn1: str
    form: str
    min_bits: int
    max_bits: int | None


@dataclass(frozen=True)
class Layout:
    rule: str
    root: str
    rows: tuple[Row, ...]
    version: int = LAYOUT_VERSION

    @property
    def min_bits(self) -> int:
        return self.rows[0].min_bits

    @property
    def max_bits(self) -> int | None:
        return self.rows[0].max_bits

    def as_dict(self) -> dict:
        return asdict(self)

    def serialize(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.serialize().encode()).hexdigest()

    def text(self) -> str:
        """The report as a reader takes it: one line per field, indented by depth."""
        lines = [f"{self.root} under {self.rule.upper()} (bits: min..max, '*' unbounded)"]
        for row in self.rows:
            extent = (
                f"{row.min_bits}"
                if row.max_bits == row.min_bits
                else f"{row.min_bits}..{'*' if row.max_bits is None else row.max_bits}"
            )
            name = row.path.rsplit(".", 1)[-1]
            lines.append(f"{'  ' * row.depth}{name:<28} {extent:>12}  {row.asn1}: {row.form}")
        return "\n".join(lines)


def _add(a, b):
    return None if a is None or b is None else a + b


def _times(n, bits):
    return None if n is None or bits is None else n * bits


def _octets_for(n: int) -> int:
    return max(1, (n.bit_length() + 7) // 8)


def _type_name(kind) -> str:
    name = getattr(kind, "name", "") or type(kind).__name__
    return name


class _Walk:
    def __init__(self, rule: str):
        if rule not in LAYOUT_RULES:
            raise Asn1Error(
                f"no bit layout for {rule!r}: the report covers {', '.join(LAYOUT_RULES)} "
                f"(DER's lengths are self-describing)"
            )
        self.rule = rule
        self.aligned = rule == "aper"
        self.rows: list[Row] = []

    # -- the walk -----------------------------------------------------------------------------

    def node(self, kind, path: str, depth: int, stack=()):
        from .schema import (
            Choice,
            OpenType,
            Primitive,
            Reference,
            Sequence,
            SequenceOf,
            Set,
            SetOf,
        )

        while isinstance(kind, Reference):
            if kind.target_name in stack or depth > _MAX_DEPTH:
                return self._row(path, depth, kind, "recursive: not bounded here", 0, None)
            stack = stack + (kind.target_name,)
            kind = kind.resolved()
        index = len(self.rows)
        self.rows.append(None)  # placeholder: the row is written once its children are known
        if isinstance(kind, (Sequence, Set)):
            low, high, form = self._sequence(kind, path, depth, stack)
        elif isinstance(kind, Choice):
            low, high, form = self._choice(kind, path, depth, stack)
        elif isinstance(kind, (SequenceOf, SetOf)):
            low, high, form = self._sequence_of(kind, path, depth, stack)
        elif isinstance(kind, OpenType):
            low, high, form = self._open()
        elif isinstance(kind, Primitive):
            low, high, form = self._primitive(kind)
        else:  # pragma: no cover - every lowered type is one of the above
            raise Asn1Error(f"no bit layout for {type(kind).__name__}")
        self.rows[index] = Row(path, depth, _type_name(kind), form, low, high)
        return low, high

    def _row(self, path, depth, kind, form, low, high):
        self.rows.append(Row(path, depth, _type_name(kind), form, low, high))
        return low, high

    # -- pieces every rule shares ---------------------------------------------------------------

    def _pad(self) -> int:
        """The most bits an octet alignment can add (X.691 11.1.4's ALIGNED padding)."""
        return 7 if self.aligned else 0

    def _cnum(self, span: int) -> tuple[int, int, str]:
        """X.691 11.5.7 (APER) / 13.2.6 (UPER): a constrained whole number over 0..span."""
        if span == 0:
            return 0, 0, "absent: one value"
        bits = span.bit_length()
        if not self.aligned or span + 1 <= 255:
            return bits, bits, f"{bits}-bit field"
        if span + 1 == 256:
            return 8, 15, "one octet, aligned (11.5.7.2)"
        if span + 1 <= 65536:
            return 16, 23, "two octets, aligned (11.5.7.3)"
        most = _octets_for(span)
        lb, lh, _ = self._cnum(most - 1)
        return lb + 8, lh + 7 + 8 * most, f"a length of 1..{most} octets, then they, aligned"

    def _length(self, low: int, high, ext: bool) -> tuple[int, int | None]:
        """A PER length determinant (11.9) for counts low..high, or COER's (X.696 8.6)."""
        if self.rule == "coer":
            if high is not None and high < 128:
                return 8, 8
            return 8, None if high is None else 8 + 8 * _octets_for(high)
        extra = 1 if ext else 0
        if high is not None and high < 65536:
            if high == low:
                return extra, None if ext else extra
            lo, hi, _ = self._cnum(high - low)
            return extra + lo, None if ext else extra + hi
        return extra + 8, None  # 11.9.3.5-8: 8 or 16 bits, or fragments, aligned in APER

    # -- primitives -----------------------------------------------------------------------------

    def _primitive(self, kind):
        u = kind.universal
        if u == Universal.NULL:
            return 0, 0, "no bits"
        if u == Universal.BOOLEAN:
            return (
                (8, 8, "one octet (X.696 9)") if self.rule == "coer" else (1, 1, "1 bit (X.691 12)")
            )
        if u == Universal.INTEGER:
            return self._integer(kind)
        if u == Universal.ENUMERATED:
            return self._enumerated(kind)
        if u in (Universal.OCTET_STRING, Universal.BIT_STRING):
            return self._string(
                kind, 8 if u == Universal.OCTET_STRING else 1, bits=u == Universal.BIT_STRING
            )
        if u in CONTENTS_CODECS:
            form = "a length, then X.690's contents octets (X.691 24 to 27, X.696 21 to 24)"
            return 8 + _LEAST_CONTENTS[u], None, form
        if u in (Universal.UTC_TIME, Universal.GENERALIZED_TIME):
            width = 8 if (self.rule == "coer" or self.aligned) else 7
            least = 13 if u == Universal.UTC_TIME else 15
            high = 13 * width + 8 if u == Universal.UTC_TIME else None
            return (
                8 + least * width,
                None if high is None else high + self._pad(),
                f"a VisibleString: a length, then {width}-bit characters",
            )
        if u == Universal.REAL:
            width = ieee_width(kind.constraint) if self.rule == "coer" else None
            if width is not None:
                clause = "12.2" if width == 4 else "12.3"
                return 8 * width, 8 * width, f"IEEE 754 binary{8 * width} (X.696 {clause})"
            return 8, None, "a length, then X.690's contents octets"
        if u == Universal.TIME:
            raise Asn1Error(time_violation(u, ""))
        times = OER_TIMES if self.rule == "coer" else PER_TIMES
        if u in times.types:
            low, high = _Walk(self.rule).node(times.types[u], "", 0)
            return low, high, "a SEQUENCE of integers (X.691 32, X.696 29)"
        return self._characters(kind)

    def _integer(self, kind):
        from .oer import _integer_form
        from .per import _value_bounds

        if self.rule == "coer":
            width, signed = _integer_form(kind)
            if width is not None:
                sign = "signed" if signed else "unsigned"
                return 8 * width, 8 * width, f"{width}-octet {sign} word (X.696 10.3, 10.4)"
            return 16, None, "a length, then the value's octets (X.696 10.3 e, 10.4 e)"
        (low, high), ext = _value_bounds(kind)
        extra = 1 if ext else 0
        if low is not None and high is not None:
            lo, hi, form = self._cnum(high - low)
            if ext:
                return extra + min(lo, 16), None, f"extension bit, then {form} or unconstrained"
            return lo, hi, f"constrained whole number: {form} (X.691 13.2.6)"
        return extra + 16, None, "a length, then the value's octets (X.691 13.2.4-5)"

    def _enumerated(self, kind):
        numbers = [n for _name, n in kind.enumeration]
        if self.rule == "coer":
            if not kind.enum_extensible and all(0 <= n <= 127 for n in numbers):
                return 8, 8, "one octet (X.696 11.3)"
            return 8, None, "one octet, or a count and the number (X.696 11.3-11.4)"
        bits = (len(numbers) - 1).bit_length() if len(numbers) > 1 else 0
        if kind.enum_extensible:
            return 1 + min(bits, 7), None, f"extension bit, then a {bits}-bit index (X.691 14)"
        return bits, bits, f"{bits}-bit index (X.691 14)"

    def _string(self, kind, unit: int, bits: bool):
        from .oer import _fixed_size
        from .per import _size_bounds

        noun = "bits" if bits else "octets"
        if self.rule == "coer":
            fixed = _fixed_size(kind)
            if fixed is not None:
                size = 8 * ((fixed + 7) // 8) if bits else 8 * fixed
                return size, size, f"{fixed} {noun}, no length (X.696 13.2, 14.1)"
            low, high, _ext = _size_bounds(kind)
            from .per import _size_root

            _rl, root_high = _size_root(kind)
            lo, hi = self._length(low, root_high if not _ext else None, False)
            body = (lambda n: 8 + 8 * ((n + 7) // 8)) if bits else (lambda n: 8 * n)
            return (
                lo + body(low),
                None if hi is None or root_high is None or _ext else hi + body(root_high),
                f"a length, then the {noun} (X.696 13.3, 14.2)",
            )
        low, high, ext = _size_bounds(kind)
        from .per import _size_root

        _rl, root_high = _size_root(kind)
        if high is not None and low == high and not ext:
            size = low * unit
            pad = 0 if (low * unit <= 16) else self._pad()
            return size, size + pad, f"{low} {noun}, no length (X.691 16.9-10, 17.6-7)"
        lo, hi = self._length(low, high, ext)
        top = None if hi is None or root_high is None else hi + self._pad() + root_high * unit
        return lo + low * unit, top, f"a length, then the {noun} (X.691 16.11, 17.8)"

    def _characters(self, kind):
        from .cgen import _CGEN_STRINGS
        from .oer import _fixed_size
        from .per import (
            PerVariant,
            _alphabet_of,
            _size_bounds,
            _size_root,
            char_bits_for,
            characters_aligned,
        )

        u = int(kind.universal)
        width = _CGEN_STRINGS.get(u, 0)
        low, high, ext = _size_bounds(kind)
        _rl, root_high = _size_root(kind)
        if width == 0:  # UTF-8 and the latin-1 types: octets, a character 1 to 4 of them
            lo, hi = self._length(0, None, False)
            return lo + 8 * low, None, "a length, then the contents octets (X.691 30.6, X.696 27)"
        if self.rule == "coer":
            fixed = _fixed_size(kind)
            if fixed is not None:
                return (
                    8 * width * fixed,
                    8 * width * fixed,
                    f"{fixed} characters, no length (X.696 27.2)",
                )
            lo, hi = self._length(
                low * width, None if root_high is None else root_high * width, False
            )
            top = None if hi is None or root_high is None or ext else hi + 8 * width * root_high
            return lo + 8 * width * low, top, "a length, then the characters (X.696 27.3)"
        variant = PerVariant.ALIGNED if self.aligned else PerVariant.UNALIGNED
        b, _fwd, _back = char_bits_for(u, _alphabet_of(kind), variant)
        if high is not None and low == high and not ext:
            size = low * b
            pad = self._pad() if characters_aligned(low, high, b) else 0
            return size, size + pad, f"{low} characters of {b} bits, no length (X.691 30.5.6)"
        lo, hi = self._length(low, high, ext)
        # an extensible SIZE's own characters outside its root are aligned (30.4), so the most a
        # root value takes is by the root's bounds and the most the type takes is unbounded
        pad = self._pad() if characters_aligned(low, high, b) else 0
        top = None if hi is None or root_high is None else hi + pad + root_high * b
        return lo + low * b, top, f"a length, then {b}-bit characters (X.691 30.5.7)"

    def _open(self):
        return 8, None, "an open type: a length, then the contained value's encoding"

    # -- constructed types ----------------------------------------------------------------------

    def _sequence(self, kind, path, depth, stack):
        root, additions = split_root(kind)
        flags = sum(1 for c in root if c.optional or c.has_default)
        ext = bool(kind.extensible)
        if self.rule == "coer":
            nbits = (1 if ext else 0) + flags
            preamble = 8 * ((nbits + 7) // 8)
        else:
            preamble = (1 if ext else 0) + flags
        low = high = preamble
        for comp in root:
            lo, hi = self.node(comp.type, f"{path}.{comp.name}", depth + 1, stack)
            if comp.optional or comp.has_default:
                lo = 0
            low, high = low + lo, _add(high, hi)
        if ext:
            for comp in additions:
                self.node(comp.type, f"{path}.{comp.name}", depth + 1, stack)
            high = None if additions or ext else high
        what = "preamble octets" if self.rule == "coer" else "preamble bits"
        form = f"{preamble} {what}" + (", extension additions" if ext else "")
        return low, high, form

    def _oer_choice(self, kind, path, depth, stack):
        """X.696 20: the alternative's outermost tag, then its value, which an extension alternative
        has in an open type (20.2). An untagged CHOICE's row counts the tag it begins with, and
        that tag is in front of it once more (20.1 NOTE 3)."""
        lows, highs = [], []
        for comp in kind.alternatives:
            lo, hi = self.node(comp.type, f"{path}.{comp.name}", depth + 1, stack)
            tags = [8 * len(encode_tag(tag)) for tag in comp.expected_tags()]
            if not tags:
                raise Asn1Error(f"{path}.{comp.name} shows no tag for a CHOICE to begin with")
            lows.append(min(tags) + (8 if comp.extension else 0) + lo)
            highs.append(None if hi is None else max(tags) + hi)
        high = None if kind.extensible or None in highs else max(highs)
        return min(lows), high, "the alternative's tag, then its value (X.696 20)"

    def _choice(self, kind, path, depth, stack):
        if self.rule == "coer":
            return self._oer_choice(kind, path, depth, stack)
        root, additions = split_root(kind)
        lows, highs = [], []
        for comp in root:
            lo, hi = self.node(comp.type, f"{path}.{comp.name}", depth + 1, stack)
            lows.append(lo)
            highs.append(hi)
        for comp in additions:
            self.node(comp.type, f"{path}.{comp.name}", depth + 1, stack)
        bits = (len(root) - 1).bit_length() if len(root) > 1 else 0
        lo_i, hi_i, _ = self._cnum(len(root) - 1) if len(root) > 1 else (0, 0, "")
        ext = 1 if kind.extensible else 0
        low = ext + lo_i + min(lows, default=0)
        if additions:
            # An extension alternative is an open type after the extension bit and a normally
            # small index (X.691 23.8): 1 bit, 7, and at least the 8 of its length.
            low = min(low, 16)
        high = None if kind.extensible or None in highs else ext + hi_i + max(highs, default=0)
        return (
            low,
            high,
            f"{'extension bit, ' if ext else ''}{bits}-bit index, then the alternative",
        )

    def _sequence_of(self, kind, path, depth, stack):
        from .per import _size_bounds, _size_root

        lo_e, hi_e = self.node(kind.element, f"{path}.item", depth + 1, stack)
        low, high, ext = _size_bounds(kind)
        _rl, root_high = _size_root(kind)
        if self.rule == "coer":
            # X.696 17.2: a length octet, then the quantity in the fewest octets that hold it: those of the
            # smallest count at the least, so a list of a fixed size has a quantity of a fixed size. A size
            # with an extension marker may be any, and its quantity one octet.
            least = 8 + 8 * _octets_for(0 if ext else low)
            most = None if root_high is None or ext else 8 + 8 * _octets_for(root_high)
            return (
                least + low * lo_e,
                None if most is None else _add(most, _times(root_high, hi_e)),
                "the quantity, then the elements (X.696 17)",
            )
        lo, hi = self._length(low, high, ext)
        top = None if hi is None or root_high is None else _add(hi, _times(root_high, hi_e))
        return lo + low * lo_e, top, "a length, then the elements (X.691 20)"


def layout(kind, rule: str, root: str = "") -> Layout:
    """The bit-layout report of `kind` under `rule` (uper, aper or coer)."""
    walk = _Walk(rule)
    walk.node(kind, root or _type_name(kind), 0)
    return Layout(rule=rule, root=root or _type_name(kind), rows=tuple(walk.rows))


def encoded_bits_fit(report: Layout, octets: bytes) -> bool:
    """Whether an encoding's length agrees with the report's root row: the encoding is the
    field's bits padded to an octet (a PER encoding of no bits is one octet, X.691 11.1)."""
    least = max(1, (report.min_bits + 7) // 8) if report.rule != "coer" else report.min_bits // 8
    if report.rule != "coer" and report.min_bits == 0:
        least = 1
    if len(octets) < least:
        return False
    if report.max_bits is None:
        return True
    most = (report.max_bits + 7) // 8 if report.rule != "coer" else report.max_bits // 8
    return len(octets) <= max(most, 1 if report.rule != "coer" else 0)


__all__ = ["LAYOUT_RULES", "LAYOUT_VERSION", "Layout", "Row", "encoded_bits_fit", "layout"]
