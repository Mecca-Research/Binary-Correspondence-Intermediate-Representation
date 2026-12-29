"""ABNF-7: GSER, the Generic String Encoding Rules (RFC 3641), over the shared value model.

GSER writes an ASN.1 value as text, for directory protocols. It is the first standardized
ASN.1-to-text bridge IF-12 builds, and it is an **optional interoperability provider, never a
canonical encoding**. RFC 3641 §1 says it defines none, and some character strings do not come
back octet for octet after a transcoding. So no selection certificate, realization or digest ever
names GSER (`CANONICAL = False`, and `bcir.asn1.tool` keeps it out of the rules a certificate may
select).

The writer has one spelling per value, the decoder takes the forms RFC 3641 §3 gives:

* `TRUE`/`FALSE`, `NULL`, and integers as RFC 3641's IntegerValue (no leading zero, `-0` refused);
* REAL as `0`, `PLUS-INFINITY` or `MINUS-INFINITY`; a base-10 value as a realnumber
  `d[.ddd]E[-]n`, which RFC 3641 §3.19 calls a "base 10 REAL value"; and a base-2 value as the
  SequenceValue `{ mantissa m, base 2, exponent e }`, its mantissa odd. The decoder also takes a
  SequenceValue of base 10. RFC 3641 has no form for minus zero or NaN, and both are refused by
  name;
* OCTET STRING as an hstring `'0A1B'H` (uppercase, whole octets); BIT STRING as a bstring
  `'0101'B` (an hstring is read too);
* OBJECT IDENTIFIER and RELATIVE-OID as dotted decimal;
* every character string, UTCTime and GeneralizedTime as a StringValue: UTF-8 between double
  quotes, a quote doubled, and held to its type on both sides, a string to its repertoire and a
  time to its notation and the calendar (`values.text_violation`);
* ENUMERATED as its identifier;
* SEQUENCE and SET as `{ name value, ... }` in definition order (a SET is read in any order,
  RFC 3641 §3.13), with a component equal to its DEFAULT left out; SEQUENCE OF and SET OF as
  `{ value, ... }`; CHOICE as `name:value`.

An open type is written by its specific type (RFC 3641 §3), the one its table selects from the
components it is related to (X.682 10.19), and read back as that type's DER octets, the value model
every rail shares. One the table does not resolve is refused by name, as JER refuses it. A string
with a contents constraint is written as the string it is, since RFC 3641 gives the constraint no
form of its own, and what is in it is GSER text (X.682 11.4), or what ENCODED BY names. Also refused
by name: the TIME and IRI types of X.680 (2008), which RFC 3641 predates, and a named-bit or
named-number spelling the decoder has no table for.

An alternative or an item that a later version of its type added is known by its identifier, and is sent on
as it came (`schema.Later`, X.680 6). A component that this version does not name is refused, though RFC 3641
3.13 has an implementation be able to pass over one.

`grammar_for(kind)` derives an ABNF grammar from the ASN.1 type, for the GSER this module writes:
interoperability level A2, a schema generating an eligible ABNF grammar. ABNF-7's gate recognizes
every encoding with it, with exactly one derivation (ABNF-3), and decodes it back to the same
abstract value (`admit.same_value`).

Every exit of the decoder is a value or an `Asn1Error` (docs/security/laws.md L1). The text is
scanned by its own grammar before any conversion, never by a host parser (`int()` sees only
ASCII digits the scanner has matched; a real is read exactly, in the base it is written in).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from decimal import Decimal

from . import schema
from .codec import NULL, Asn1Error, Oid, RelativeOid, require_null
from .pdv import external_violation
from .values import (
    TIME_TYPES,
    BitString,
    base2_parts,
    base10_parts,
    base10_value,
    canonical_time,
    decimal_integer,
    exact_binary64,
    integer_text,
    oid_violation,
    padding_set,
    real_violation,
    text_violation,
    value_shown,
)

CANONICAL = False
#: RFC 3641 §4: what ENCODED BY names these rules with (X.682 11.6).
GSER_OID: tuple[int, ...] = (1, 2, 36, 79672281, 0, 0)
MAX_DEPTH = 64
MAX_INPUT = 1 << 22

_STRINGS = frozenset({7, 12, 18, 19, 20, 21, 22, 25, 26, 27, 28, 30, 23, 24})
_X680_2008 = frozenset({14, 31, 32, 33, 34, 35, 36})
#: What a value of each of these types is in Python, and how a refusal calls it, as every rail does.
_GIVEN: dict = {
    1: (bool, "bool"),
    2: (int, "int"),
    3: (BitString, "BitString"),
    4: ((bytes, bytearray), "bytes"),
    6: ((tuple, list), "a tuple of arcs"),
    10: (int, "int"),
    13: ((tuple, list), "a tuple of arcs"),
    **dict.fromkeys(_STRINGS, (str, "str")),
}
_REAL = re.compile(rb"([1-9][0-9]*)(?:\.([0-9]*))?E(0|-?[1-9][0-9]*)")
_REAL_SMALL = re.compile(rb"0\.(0*)([1-9][0-9]*)E(0|-?[1-9][0-9]*)")
_IDENT = re.compile(rb"[a-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
_INT = re.compile(rb"0|-?[1-9][0-9]*")
_ARC = re.compile(rb"0|[1-9][0-9]*")
_BASE = re.compile(rb"10|2")
#: A value whose type nobody here knows, but for one in quotes or in braces (RFC 3641 3): a word of BOOLEAN, NULL and
#: REAL, a number, the arcs of an object identifier or an identifier, up to what ends each value.
_WORD = re.compile(
    rb"(?:TRUE|FALSE|NULL|(?:PLUS|MINUS)-INFINITY|-?(?:%b|%b)|%b|(?:%b)(?:\.(?:%b))+|%b)(?=[ ,}]|\Z)"
    % tuple(each.pattern for each in (_REAL, _REAL_SMALL, _INT, _ARC, _ARC, _IDENT))
)
_DIGITS = re.compile(rb"'(?:[01]*'B|[0-9A-F]*'H)")
_CHOSEN = re.compile(rb"%b:" % _IDENT.pattern)
#: What `_Reader.skip` looks at: a StringValue, a string of digits, or a mark outside of both.
_OUTSIDE = re.compile(rb"\"[^\"]*\"?|'[^']*'?|[{},]")


def _kind(kind):
    return schema.resolve(kind)


def _universal(kind):
    return getattr(kind, "universal", None) if isinstance(kind, schema.Primitive) else None


# --- writing --------------------------------------------------------------------------------------


def _real_text(x: float | Decimal) -> str:
    problem = real_violation(x)
    if problem:
        raise Asn1Error(problem)
    if isinstance(x, Decimal):
        negative, digits, exponent = base10_parts(x)
        fraction = f".{digits[1:]}" if digits[1:] else ""
        return f"{'-' * negative}{digits[0]}{fraction}E{exponent + len(digits) - 1}"
    if x == 0.0:
        if math.copysign(1.0, x) < 0:
            raise Asn1Error("RFC 3641 gives REAL no form for minus zero")
        return "0"
    if math.isnan(x):
        raise Asn1Error("RFC 3641 gives REAL no form for NOT-A-NUMBER")
    if math.isinf(x):
        return "PLUS-INFINITY" if x > 0 else "MINUS-INFINITY"
    negative, mantissa, exponent = base2_parts(x)
    return f"{{ mantissa {'-' * negative}{mantissa}, base 2, exponent {exponent} }}"


@schema.one_message
def encode_gser(kind, value) -> bytes:
    """The GSER text of `value`, a value of `kind`, as UTF-8 octets."""
    return _text(kind, value, 0)


def _text(kind, value, depth: int, held: bool = False) -> bytes:
    out: list = []
    _write(kind, value, out, depth, held)
    return "".join(out).encode("utf-8")


def _external_violation(kind, value: dict) -> str | None:
    """RFC 3641 §3.17 writes an EXTERNAL as X.690 8.18.1's SEQUENCE, whose sender may choose what holds
    the data."""
    return external_violation(kind, value, schema.BER)


def _write(kind, value, out: list, depth: int, held: bool = False) -> None:
    """The text of `value` at the end of `out`. `held` says that it is in an open type or in a string with a contents
    constraint, whose values have the DER of what they hold."""
    if depth > MAX_DEPTH:
        raise Asn1Error(f"a GSER value nests past {MAX_DEPTH} levels")
    kind = _kind(kind)
    if isinstance(kind, schema.OpenType):
        # RFC 3641 §3: "A value of an open type ... is encoded according to the specific type
        # of the value" -- the type its table selects from the components it is related to
        typed = schema.typed_value(kind, value)
        if typed is None:
            raise Asn1Error(
                f"{kind.name}: GSER writes an open type as its specific type, and the table "
                f"selects none for the governing values given (X.682 10.19), nor does a constraint "
                f"name it (X.680 51.6)"
            )
        _write(*typed, out, depth + 1, True)
        return
    if isinstance(kind, (schema.Sequence, schema.Set)):
        components = schema.flat_components(kind.components)
        unknown = schema.unknown_components(components, schema.require_components(kind, value))
        if unknown:
            raise Asn1Error(f"{kind.name}: unknown component(s) {value_shown(unknown)}")
        value = schema.placed(kind, value, schema.TEXT)
        violation = schema.additions_violation(kind, value)
        violation = violation or _external_violation(kind, value)
        if violation:
            raise Asn1Error(violation)
        parts = []
        for comp in components:
            if comp.name not in value:
                if not schema.may_be_absent(comp):
                    raise Asn1Error(f"{kind.name}: component {comp.name!r} is mandatory")
                continue
            if comp.default is not schema._NO_DEFAULT and schema.holds_default(
                comp, value[comp.name]
            ):
                continue
            inner: list = []
            _write(comp.type, value[comp.name], inner, depth + 1, held)
            parts.append(f"{comp.name} {''.join(inner)}")
        out.append("{ " + ", ".join(parts) + " }" if parts else "{ }")
        return
    if isinstance(kind, (schema.SequenceOf, schema.SetOf)):
        element = kind.element
        parts = []
        for item in schema.require_items(kind, value):
            inner = []
            _write(element, item, inner, depth + 1, held)
            parts.append("".join(inner))
        out.append("{ " + ", ".join(parts) + " }" if parts else "{ }")
        return
    if isinstance(kind, schema.Choice):
        name, inner_value = schema.choice_parts(kind, value)
        if isinstance(name, schema.Later):  # an alternative that this version has no type for
            ours = [alt.name for alt in kind.alternatives]
            out += (_later_name(kind, name, ours), ":", _later_text(kind, name, inner_value))
            return
        for alt in kind.alternatives:
            if alt.name == name:
                out.append(f"{name}:")
                _write(alt.type, inner_value, out, depth + 1, held)
                return
        raise Asn1Error(f"CHOICE has no alternative {value_shown(name)}")
    u = _universal(kind)
    if u == 10 and isinstance(value, schema.Later):  # an item that this version has no number for
        out.append(_later_name(kind, value, [name for name, _number in kind.enum_items()]))
        return
    if u in (3, 4):
        value = _octets(kind, value, depth)
    wanted, called = _GIVEN.get(u, (object, ""))
    if not isinstance(value, wanted) or (wanted is int and isinstance(value, bool)):
        raise Asn1Error(f"{kind.name}: expected {called}, got {type(value).__name__}")
    if u == 1:
        out.append("TRUE" if value else "FALSE")
    elif u == 2:
        out.append(integer_text(value))
    elif u == 5:
        require_null(value, kind.name)
        out.append("NULL")
    elif u == 9:
        out.append(_real_text(value))
    elif u == 4:
        out.append("'" + bytes(value).hex().upper() + "'H")
    elif u == 3:
        if padding_set(value):
            raise Asn1Error(f"{kind.name}: a padding bit is set (X.690 11.2.1)")
        value = schema.settled_bits(kind, value)
        out.append("'" + "".join(str(value[i]) for i in range(value.bit_length)) + "'B")
    elif u in (6, 13):
        problem = oid_violation(value, relative=u == 13)
        if problem:
            raise Asn1Error(f"GSER: {problem}")
        out.append(".".join(map(integer_text, value)))
    elif u == 10:
        out.append(_enum_name(kind, value))
    elif u in _STRINGS:
        problem = text_violation(u, value)
        if problem:
            raise Asn1Error(f"{kind.name}: {problem}")
        if held and u in TIME_TYPES:
            canonical_time(
                u, value
            )  # which refuses a time that DER has no text of, as the reader does
        out.append('"' + value.replace('"', '""') + '"')
    elif u in _X680_2008:
        raise Asn1Error(f"RFC 3641 predates {kind.name} (X.680 2008) and gives it no form")
    else:
        raise Asn1Error(f"GSER here has no form for {getattr(kind, 'name', type(kind).__name__)}")


def _octets(kind, value, depth: int):
    """A string's own value: with a contents constraint, the GSER text of what it contains (X.682
    11.4), or the octets of the rules that ENCODED BY names (11.6)."""
    if not schema.own_contents(kind):
        return schema.string_octets(kind, value, schema.TEXT)
    inside = schema.contained_value(kind, value)
    octets = schema.text_within(kind, _text, kind.contains, inside, depth + 1, True)
    return octets if _universal(kind) == 4 else BitString(octets, 0)


def _later_name(kind, later: schema.Later, ours) -> str:
    """The identifier of `later` in the CHOICE or the ENUMERATED `kind`, whose own ones are `ours`."""
    schema.hold_later(kind, later, "GSER", str, ours)
    if not _IDENT.fullmatch(later.key.encode("utf-8", "replace")):
        raise Asn1Error(f"{kind.name}: {later}: it is no identifier (RFC 3641 3.7, 3.12)")
    return later.key


def _later_text(kind, later: schema.Later, octets) -> str:
    """The text of the value of an alternative that a later version added: one value and nothing beside it."""
    r = _Reader(schema.later_octets(kind, octets))
    try:
        r.any_value()
        if r.i != len(r.d):
            r.fail("octets follow the value")
    except Asn1Error as error:
        raise Asn1Error(f"{kind.name}: {later}: its octets are no GSER value: {error}") from None
    return r.d.decode("utf-8")


def _enum_name(kind, number: int) -> str:
    for name, n in kind.enum_items():
        if n == number:
            return name
    raise Asn1Error(f"{value_shown(number)} is no value of the enumeration")


# --- reading --------------------------------------------------------------------------------------


class _Reader:
    def __init__(self, data: bytes, held: bool = False):
        self.d = data
        self.i = 0
        #: Whether this is in an open type or a string with a contents constraint, whose value has the DER of it.
        self.held = held

    def fail(self, message: str):
        raise Asn1Error(f"GSER offset {self.i}: {message}")

    def peek(self) -> int:
        return self.d[self.i] if self.i < len(self.d) else -1

    def sp(self) -> None:
        while self.peek() == 0x20:
            self.i += 1

    def msp(self) -> None:
        if self.peek() != 0x20:
            self.fail("a space is required here (RFC 3641 msp)")
        self.sp()

    def lit(self, text: bytes) -> bool:
        if self.d.startswith(text, self.i):
            self.i += len(text)
            return True
        return False

    def want(self, text: bytes, what: str) -> None:
        if not self.lit(text):
            self.fail(f"{what}: expected {text.decode()!r}")

    def match(self, pattern) -> bytes:
        m = pattern.match(self.d, self.i)
        if not m:
            self.fail(f"expected {pattern.pattern.decode()!r}")
        self.i = m.end()
        return m.group(0)

    def ident(self) -> str:
        return self.match(_IDENT).decode("ascii")

    def value(self, kind, depth: int):
        if depth > MAX_DEPTH:
            self.fail(f"nesting past {MAX_DEPTH} levels")
        kind = _kind(kind)
        if isinstance(kind, schema.OpenType):
            return self.open_type(kind, depth)
        if isinstance(kind, (schema.Sequence, schema.Set)):
            return self.sequence(kind, depth, isinstance(kind, schema.Set))
        if isinstance(kind, (schema.SequenceOf, schema.SetOf)):
            element = kind.element
            self.want(b"{", "SEQUENCE OF")
            self.sp()
            items = []
            if not self.lit(b"}"):
                while True:
                    items.append(self.value(element, depth + 1))
                    if self.lit(b","):
                        self.sp()
                        continue
                    self.sp()
                    self.want(b"}", "SEQUENCE OF")
                    break
            return items
        if isinstance(kind, schema.Choice):
            name = self.ident()
            self.want(b":", "CHOICE")
            for alt in kind.alternatives:
                if alt.name == name:
                    return (name, self.value(alt.type, depth + 1))
            if kind.extensible:
                start = self.i
                self.any_value()
                return schema.Later("GSER", name), self.d[start : self.i]
            self.fail(f"CHOICE has no alternative {name!r:.80}")
        read = self.primitive(kind)
        if _universal(kind) in (3, 4) and schema.own_contents(kind):
            return self.contents(kind, read, depth)
        return read

    def open_type(self, kind, depth: int):
        """An open type's value, for whoever knows the components that tell its type: they may be after
        it, and around the SEQUENCE it is in."""
        start = self.i

        def untold(error: Asn1Error | None):
            raise error or Asn1Error(
                f"GSER offset {start}: {kind.name}: the open type's table selects no type for the "
                f"components it is related to (X.682 10.19), and no constraint on it names one (X.680 51.6)"
            )

        self.skip()
        end = self.i

        def read(told, _ways):
            here, held, self.i, self.held = self.i, self.held, start, True
            try:
                value = self.value(told, depth + 1)
                if self.i != end:
                    self.fail(f"octets follow a value of {told.name}")
                return value
            finally:
                self.i, self.held = here, held

        return schema.from_open(kind, read, untold)

    def skip(self) -> None:
        """Pass a value of any type: up to the "," or the "}" of what it is in, and the spaces before
        that, outside its own braces and quotes."""
        start, depth = self.i, 0
        for m in _OUTSIDE.finditer(self.d, start):
            c = m.group()[0]
            if c == 0x7B:  # {
                depth += 1
            elif c == 0x7D and depth:  # }
                depth -= 1
            elif c in b",}" and not depth:
                self.i = m.start()
                while self.i > start and self.d[self.i - 1] == 0x20:
                    self.i -= 1
                return
        self.i = len(self.d)

    def any_value(self) -> None:
        """Pass a value whose type nobody here knows, held to what RFC 3641 3 has as one: a word or what is in quotes,
        an identifier with ":" and a value, or braces round values, or round identifiers each with a space and a value.
        What nests in it is as deep as its sender chose, so that this keeps a stack of its own."""
        within: list[bool | None] = []  # of each brace that is open, whether its values have names
        while True:
            if within:
                name, at = _IDENT.match(self.d, self.i), self.i
                if name:
                    self.i = name.end()
                    self.sp()
                named = self.i != at and self.d[self.i - 1] == 0x20 and self.peek() != 0x7D
                if within[-1] is None:
                    within[-1] = named
                if named is not within[-1]:
                    self.fail("some of the values in braces have a name, and some have none")
                self.i = self.i if named else at
            while name := _CHOSEN.match(self.d, self.i):
                self.i = name.end()
            if self.lit(b"{"):
                self.sp()
                if not self.lit(b"}"):
                    within.append(None)
                    continue
            elif self.peek() == 0x22:
                self.string()
            elif word := (_DIGITS if self.peek() == 0x27 else _WORD).match(self.d, self.i):
                self.i = word.end()
            else:
                self.fail("expected a value")
            while within:  # a value has ended
                if self.lit(b","):
                    self.sp()
                    break
                self.sp()
                self.want(b"}", "a value in braces")
                within.pop()
            else:
                return

    def contents(self, kind, value, depth: int):
        """What a string with a contents constraint contains, from the GSER text that it is."""
        if _universal(kind) == 3:
            if value.unused:
                self.fail(f"{kind.name}: a complete encoding is whole octets (X.682 11.4)")
            value = value.octets
        return schema.from_contents(kind, lambda of, _ways: _read(value, of, depth + 1, held=True))

    def sequence(self, kind, depth: int, any_order: bool) -> dict:
        comps = list(schema.flat_components(kind.components))
        names = [c.name for c in comps]
        self.want(b"{", kind.name)
        self.sp()
        out: dict = {}
        if self.lit(b"}"):
            return self._finish(kind, comps, out)
        at = 0
        while True:
            start = self.i
            name = self.ident()
            if name not in names:
                self.i = start
                self.fail(f"{kind.name} has no component {name!r:.80}")
            k = names.index(name)
            if name in out:
                self.i = start
                self.fail(f"component {name!r} appears twice")
            if not any_order and k < at:
                self.i = start
                self.fail(f"component {name!r} is out of definition order")
            at = k + 1
            self.msp()
            out[name] = self.component(comps[k], depth + 1)
            if self.lit(b","):
                self.sp()
                continue
            self.sp()
            self.want(b"}", kind.name)
            return self._finish(kind, comps, out)

    def component(self, comp, depth: int):
        start, around = self.i, self.held

        def read(held: bool):
            self.i, self.held = start, held
            try:
                return self.value(comp.type, depth)
            finally:
                self.held = around

        return schema.held_component(comp, around, read)

    def _finish(self, kind, comps, out: dict) -> dict:
        for c in comps:
            if c.name not in out and not schema.may_be_absent(c):
                self.fail(f"{kind.name} lacks its mandatory component {c.name!r}")
        schema.opened(kind, out, schema.TEXT)
        violation = schema.additions_violation(kind, out)
        violation = violation or _external_violation(kind, out)
        if violation:
            self.fail(violation)
        return out

    def primitive(self, kind):
        u = _universal(kind)
        if u == 1:
            if self.lit(b"TRUE"):
                return True
            if self.lit(b"FALSE"):
                return False
            self.fail("BOOLEAN is TRUE or FALSE")
        if u == 2:
            return decimal_integer(self.match(_INT).decode("ascii"))
        if u == 5:
            self.want(b"NULL", "NULL")
            return NULL
        if u == 9:
            return self.real()
        if u == 4:
            digits = self.quoted_digits(b"H", b"0123456789ABCDEF")
            if len(digits) % 2:
                self.fail("an OCTET STRING hstring holds whole octets")
            return bytes.fromhex(digits.decode("ascii"))
        if u == 3:
            start = self.i
            if self.peek() != 0x27:
                self.fail("a BIT STRING is a bstring or an hstring")
            end = self.d.find(b"'", self.i + 1)
            suffix = self.d[end + 1 : end + 2] if end > 0 else b""
            self.i = start
            if suffix == b"H":
                digits = self.quoted_digits(b"H", b"0123456789ABCDEF")
                bits = "".join(format(int(chr(c), 16), "04b") for c in digits)
            else:
                bits = self.quoted_digits(b"B", b"01").decode("ascii")
            return schema.settled_bits(kind, _bits(bits))
        if u in (6, 13):
            arcs = [decimal_integer(self.match(_ARC).decode("ascii"))]
            while self.lit(b"."):
                arcs.append(decimal_integer(self.match(_ARC).decode("ascii")))
            problem = oid_violation(arcs, relative=u == 13)
            if problem:
                self.fail(problem)
            return Oid(arcs) if u == 6 else RelativeOid(arcs)
        if u == 10:
            name = self.ident()
            for n, number in kind.enum_items():
                if n == name:
                    return number
            if kind.enum_extensible:
                return schema.Later("GSER", name)
            self.fail(f"{name!r:.80} is no identifier of the enumeration")
        if u in _STRINGS:
            start, text = self.i, self.string()
            problem = text_violation(u, text)
            if problem:
                self.i = start
                self.fail(f"{kind.name}: {problem}")
            if self.held and u in TIME_TYPES:
                canonical_time(u, text)  # which refuses a time that DER has no text of
            return text
        if u in _X680_2008:
            self.fail(f"RFC 3641 predates {kind.name} (X.680 2008) and gives it no form")
        self.fail(f"GSER here has no form for {getattr(kind, 'name', type(kind).__name__)}")

    def quoted_digits(self, suffix: bytes, allowed: bytes) -> bytes:
        self.want(b"'", "a quoted string of digits")
        start = self.i
        while self.peek() != -1 and self.peek() in allowed:
            self.i += 1
        digits = self.d[start : self.i]
        self.want(b"'" + suffix, f"a {'bstring' if suffix == b'B' else 'hstring'}")
        return digits

    def string(self) -> str:
        self.want(b'"', "a StringValue")
        out = bytearray()
        while True:
            c = self.peek()
            if c == -1:
                self.fail("a StringValue is not closed")
            if c == 0x22:
                if self.d[self.i + 1 : self.i + 2] == b'"':
                    out.append(0x22)
                    self.i += 2
                    continue
                self.i += 1
                break
            out.append(c)
            self.i += 1
        try:
            return out.decode("utf-8")
        except UnicodeDecodeError:
            self.fail("a StringValue is not UTF-8")

    def real(self) -> float | Decimal:
        if self.lit(b"PLUS-INFINITY"):
            return math.inf
        if self.lit(b"MINUS-INFINITY"):
            return -math.inf
        if self.peek() == 0x7B:  # {
            return self.real_sequence()
        negative = self.lit(b"-")
        m = _REAL.match(self.d, self.i) or _REAL_SMALL.match(self.d, self.i)
        if m is None:
            if (
                not negative
                and self.lit(b"0")
                and not (0x30 <= self.peek() <= 0x39 or self.peek() == 0x2E)
            ):
                return 0.0
            self.fail("a REAL is 0, PLUS-INFINITY, MINUS-INFINITY or a realnumber")
        self.i = m.end()
        return base10_value(f"{'-' * negative}{m.group().decode('ascii')}")

    def real_sequence(self) -> float | Decimal:
        self.want(b"{", "REAL")
        self.sp()
        self.want(b"mantissa", "REAL")
        self.msp()
        mantissa = self.match(_INT).decode("ascii")
        if mantissa == "0":
            self.fail("RFC 3641 3.19 writes the REAL zero as 0, and a SequenceValue is not zero")
        self.want(b",", "REAL")
        self.sp()
        self.want(b"base", "REAL")
        self.msp()
        base = self.match(_BASE)
        self.want(b",", "REAL")
        self.sp()
        self.want(b"exponent", "REAL")
        self.msp()
        exponent = self.match(_INT).decode("ascii")
        self.sp()
        self.want(b"}", "REAL")
        if base == b"10":
            return base10_value(f"{mantissa}E{exponent}")
        number = decimal_integer(mantissa)
        return exact_binary64(number < 0, abs(number), decimal_integer(exponent))


def _bits(bits: str) -> BitString:
    n = len(bits)
    padded = bits + "0" * (-n % 8)
    octets = bytes(int(padded[i : i + 8], 2) for i in range(0, len(padded), 8))
    return BitString(octets, (-n) % 8)


@schema.one_message
def decode_gser(data: bytes, kind):
    """The value of `kind` that the GSER text `data` writes, all of it; `Asn1Error` otherwise."""
    return schema.finished(kind, read_document(data, kind)[0], schema.TEXT)


def read_document(data: bytes, kind) -> tuple[object, Callable[[object], None]]:
    """The value of a GSER text of `kind`, with what waits for components around it `Unread`; no text of
    a value is refused for another, GSER having no canonical form."""
    if not isinstance(data, (bytes, bytearray)):
        raise Asn1Error("GSER is read from octets")
    if len(data) > MAX_INPUT:
        raise Asn1Error(f"a GSER text past {MAX_INPUT} octets")
    return _read(bytes(data), kind, 0), lambda value: None


def _read(data: bytes, kind, depth: int, held: bool = False):
    r = _Reader(data, held)
    value = r.value(kind, depth)
    if r.i != len(r.d):
        r.fail("octets follow the value")
    return value


#: GSER by its object identifier, as ENCODED BY names it (X.682 11.6).
CARRIERS = {
    GSER_OID: schema.TEXT._replace(
        name="GSER",
        contents=schema.TEXT,
        written=encode_gser,
        read=lambda kind, octets: read_document(octets, kind),
    )
}


# --- the derived grammar (A2) ---------------------------------------------------------------------

_SHARED = """\
gser-sp     = *%x20
gser-msp    = 1*%x20
gser-int    = "0" / ["-"] %x31-39 *%x30-39
gser-arc    = "0" / %x31-39 *%x30-39
gser-hex    = %x30-39 / %x41-46
gser-string = %x22 *( %x00-21 / %x23-7F / %x22 %x22 / gser-utf8 ) %x22
gser-utf8   = %xC2-DF gser-tail / %xE0 %xA0-BF gser-tail / %xE1-EC 2gser-tail /
              %xED %x80-9F gser-tail / %xEE-EF 2gser-tail / %xF0 %x90-BF 2gser-tail /
              %xF1-F3 3gser-tail / %xF4 %x80-8F 2gser-tail
gser-tail   = %x80-BF
gser-unwritable = %x00   ; no GSER value begins with NUL: an open type of no type that is told
gser-real   = "0" / %s"PLUS-INFINITY" / %s"MINUS-INFINITY" / ["-"] gser-realnumber /
              "{" gser-sp %s"mantissa" gser-msp gser-int "," gser-sp %s"base" gser-msp
              ("2" / "10") "," gser-sp %s"exponent" gser-msp gser-int gser-sp "}"
gser-realnumber = ( %x31-39 *%x30-39 [ "." *%x30-39 ] / "0." *"0" %x31-39 *%x30-39 )
              "E" ( "0" / ["-"] %x31-39 *%x30-39 )
"""


def grammar_for(kind, root: str = "gser-value") -> str:
    """An ABNF grammar (RFC 5234, octet profile) whose rule `root` derives the GSER this module
    writes for `kind`: each type a rule, a SEQUENCE's components in definition order with
    the OPTIONAL and DEFAULT ones optional, recursion through the type's own references. An open
    type is the union of the types its table names and the one its constraint does: the row a value
    takes is chosen by a sibling, which no context-free grammar sees, so two rows that write alike make
    a match ambiguous. Nor
    does it see which extension additions a value may lack together (X.680 25.13, 25.15), or which
    characters a string's type has and which times a calendar, which the reader holds. What a later
    version of a type added is no part of this one's values, and has no rule."""
    rules: dict = {}
    names: dict = {}

    def rule_of(k) -> str:
        k = _kind(k)
        key = id(k)
        if isinstance(k, schema.Primitive) and names:
            key = ("leaf", body(k, ""))  # leaves that write alike share one rule
        if key in names:
            return names[key]
        name = root if not names else f"gser-t{len(names)}"
        names[key] = name
        rules[name] = None
        rules[name] = body(k, name)
        return name

    def body(k, name: str) -> str:
        if isinstance(k, schema.OpenType):
            tabled = k.table is not None and k.field is not None
            told = [*(k.table.column(k.field) if tabled else ()), schema.told_type(k, None)]
            arms = list(dict.fromkeys(rule_of(t) for t in told if t is not None))
            # where neither names a type, no value of it is ever written or read (the writer and the
            # reader refuse it), so its arm is one no GSER value begins with
            return " / ".join(arms) if arms else "gser-unwritable"
        if isinstance(k, (schema.Sequence, schema.Set)):
            comps = list(schema.flat_components(k.components))
            if not comps:
                return '"{" gser-sp "}"'
            n = len(comps)
            for idx in range(n, -1, -1):
                for first in (True, False):
                    rname = f"{name}-{idx}{'f' if first else 'n'}"
                    if idx == n:
                        rules[rname] = '""'
                        continue
                    c = comps[idx]
                    item = f'%s"{c.name}" gser-msp {rule_of(c.type)}'
                    lead = "gser-sp " if first else '"," gser-sp '  # RFC 3641: sp inside [ ]
                    take = f"{lead}{item} {name}-{idx + 1}n"
                    optional = (
                        c.optional or c.default is not schema._NO_DEFAULT or schema.may_be_absent(c)
                    )
                    skip = f" / {name}-{idx + 1}{'f' if first else 'n'}" if optional else ""
                    rules[rname] = f"( {take} ){skip}"
            return f'"{{" {name}-0f gser-sp "}}"'
        if isinstance(k, (schema.SequenceOf, schema.SetOf)):
            element = rule_of(k.element)
            return f'"{{" [ gser-sp {element} *( "," gser-sp {element} ) ] gser-sp "}}"'
        if isinstance(k, schema.Choice):
            return " / ".join(f'%s"{a.name}" ":" {rule_of(a.type)}' for a in k.alternatives)
        u = _universal(k)
        if u == 1:
            return '%s"TRUE" / %s"FALSE"'
        if u == 2:
            return "gser-int"
        if u == 5:
            return '%s"NULL"'
        if u == 9:
            return "gser-real"
        if u == 4:
            return '"\'" *( gser-hex gser-hex ) "\'" %s"H"'
        if u == 3:
            return '"\'" *%x30-31 "\'" %s"B" / "\'" *gser-hex "\'" %s"H"'
        if u == 6:
            return 'gser-arc 1*( "." gser-arc )'
        if u == 13:
            return 'gser-arc *( "." gser-arc )'
        if u == 10:
            return " / ".join(f'%s"{n}"' for n, _ in k.enum_items())
        if u in _STRINGS:
            return "gser-string"
        raise Asn1Error(f"no derived GSER grammar for {getattr(k, 'name', type(k).__name__)}")

    rule_of(kind)
    lines = [f"{n} = {b}" for n, b in rules.items()]
    return "\n".join(lines) + "\n" + _SHARED


__all__ = ["CANONICAL", "GSER_OID", "decode_gser", "encode_gser", "grammar_for"]
