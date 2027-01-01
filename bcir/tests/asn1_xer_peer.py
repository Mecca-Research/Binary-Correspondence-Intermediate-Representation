"""A peer of the XER rail: X.693 (02/2021) a second time, written from its clauses and not from `bcir.asn1.xer`.

`Peer.read` goes through a text and its type together, one level of elements after the other, and notes each choice in it
that clause 9 takes from a sender, where the rail makes a tree of the whole document first and writes the value again.
`Peer.canonical` says whether there was none. `Peer.write` writes a value as CXER has it, or with a `random.Random`, as
some sender of BASIC-XER may. So a rule of clause 9 is a question to a text here, and what is written.

It shares the types with the rail (`bcir.asn1.schema`), and the conversions of a leaf's text (`values`, `arcs`), which
have tests of their own. A string that contains a value has `Contained` of it, and so has an open type that a component
beside it tells its type; for one that something farther off tells, this peer has no answer (`Unknown`). The rail's own
value of either is its DER, or the value where a later version added to it. What is of this version and has no DER is
refused there (`_held`): a GeneralizedTime that does not say how far it is from UTC (X.690 11.7.1), and an open type of
other octets than those of a value. An alternative or an item that a later version added is as BASIC-XER has it (`Later`).
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import NamedTuple

from bcir.asn1 import tool
from bcir.asn1.admit import same_value
from bcir.asn1.arcs import xml_arcs
from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.constraints import real_bases
from bcir.asn1.pdv import external_violation
from bcir.asn1.schema import (
    Choice,
    Contained,
    Later,
    OpenType,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    resolve,
    settled_bits,
)
from bcir.asn1.tags import Asn1Error, Tag, TagClass, Universal
from bcir.asn1.tlv import Tlv, encode_tlv
from bcir.asn1.values import (
    BitString,
    base10_value,
    binary64,
    canonical_time,
    oid_violation,
    text_violation,
)
from bcir.tests.asn1_jer_peer import iri_of, spelt_iri
from bcir.tests.asn1_random_schemas import told_type
from bcir.tests.asn1_x693_rows import CONTROLS

PROLOG = '<?xml version="1.0" encoding="UTF-8"?>'
#: The transfer syntax that what a later version added came in, for this peer reads BASIC-XER.
SYNTAX = "BASIC-XER"


class Refused(Exception):
    """A text that is no encoding of the type."""


class Unknown(Exception):
    """A type that this peer does not read."""


def _refuse_unless(holds, why: str) -> None:
    if not holds:
        raise Refused(why)


# --- a text, one level of elements at a time ------------------------------------------------------------

_BLANK = "\t\n\r "
_TAG = re.compile("<(/?)([^<>/\\s]+)([\t\n\r ]*)(/?)>")
_WORD = re.compile("[A-Za-z][A-Za-z0-9]*(-[A-Za-z0-9]+)*")
#: The names of X.680 Table 4 that are no `typereference`.
_WITH_LOW_LINES = frozenset(
    "BIT_STRING OCTET_STRING OBJECT_IDENTIFIER RELATIVE_OID OID_IRI RELATIVE_OID_IRI TIME_OF_DAY DATE_TIME SEQUENCE_OF "
    "SET_OF OPEN_TYPE".split()
)


class Part(NamedTuple):
    """An element: what stands before it, beside it and the one before; its name; what is in it, None of an empty-element
    tag; its own text; and whether one of its tags has white-space in it."""

    before: str
    name: str
    inside: str | None
    own: str
    blank: bool


def _is_name(name: str) -> bool:
    guarded = name.removeprefix("_") if name.startswith("_XML") else name
    return name in _WITH_LOW_LINES or _WORD.fullmatch(guarded) is not None


def parts(text: str) -> tuple[list[Part], str]:
    """The elements that `text` has side by side, and what stands after the last."""
    found, at = [], 0
    while (start := text.find("<", at)) >= 0:
        around: list[str] = []
        first, here, blank = None, start, False
        while True:
            tag = _TAG.match(text, here)
            _refuse_unless(tag and not (tag[1] and tag[4]) and _is_name(tag[2]), "no tag")
            if tag[1]:
                _refuse_unless(around and around.pop() == tag[2], "another end tag")
            elif not tag[4]:
                around.append(tag[2])
            first = first or tag
            blank = blank or bool(tag[3]) and (tag is first or not around)
            if not around:
                break
            here = text.find("<", tag.end())
            _refuse_unless(here >= 0, "no end tag")
        inside = None if tag is first else text[first.end() : here]
        found.append(Part(text[at:start], first[2], inside, text[start : tag.end()], blank))
        at = tag.end()
    return found, text[at:]


# --- the characters of a string (X.680 12.15) -----------------------------------------------------------

_PIECE = re.compile("&(?:(amp|lt|gt)|#([0-9]+)|#x([0-9A-Fa-f]+));|<([a-z0-9]+)/>|([^<>&])")
_MARKUP = {"amp": "&", "lt": "<", "gt": ">"}
_OF_CONTROL = {name: chr(code) for code, name in CONTROLS.items()}


def _may_stand(character: str) -> bool:
    return (
        character in "\t\n\r"
        or " " <= character <= "\ud7ff"
        or "\ue000" <= character <= "\ufffd"
        or character >= "\U00010000"
    )


def _is_control(part: Part) -> bool:
    return part.name in _OF_CONTROL and part.inside is None and not part.blank


def _escaped(value: str) -> str:
    """The characters as CXER has them (9.1.3)."""
    text = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "".join(f"<{CONTROLS[ord(c)]}/>" if ord(c) in CONTROLS else c for c in text)


# --- what a sender may choose ---------------------------------------------------------------------------


def _gap(r) -> str:
    return r.choice(("", "", "", " ", "\n", "\t ", "\r\n")) if r else ""


def _around(text: str, r) -> str:
    return f"{_gap(r)}{text}{_gap(r)}"


def _spread(digits: str, r) -> str:
    """The digits of a string with white-space among them and round them (8.3.4, X.680 12.11, 12.13)."""
    return (
        _around("".join(c + _gap(r) if r.random() < 0.1 else c for c in digits), r) if r else digits
    )


def _clocks(universal: int, text: str) -> list[str]:
    """`text`, a GeneralizedTime or a UTCTime, and others of the same instant (X.680 46.3, 47.3)."""
    try:
        clock = canonical_time(universal, text)[:-1]
    except Asn1Error:
        return [text]
    ways = [text, clock + "Z", clock + "+0000"]
    if clock.endswith("00") and "." not in clock:
        ways.append(clock[:-2] + "Z")
    if universal == Universal.GENERALIZED_TIME:
        ways += [clock + "+00", clock + (".0Z" if "." not in clock else "0Z")]
        ways.append(clock.replace(".", ",") + "Z")
    return ways


def _number(value: Decimal, r) -> str:
    """A `realnumber` (X.680 12.9) for `value`, which is not zero: 9.2's, or some other."""
    sign, digits, exponent = value.as_tuple()
    kept = "".join(map(str, digits)).strip("0")
    exponent += len(digits) - len("".join(map(str, digits)).rstrip("0"))
    minus = "-" if sign else ""
    if r is None:
        return f"{minus}{kept[0]}.{kept[1:] or '0'}E{exponent + len(kept) - 1}"
    point = r.randrange(len(kept) + 3)
    if point:
        whole, fraction = kept[:point].ljust(point, "0"), kept[point:]
        exponent += len(kept) - point
    else:  # 0.00…
        zeros = r.randrange(3)
        whole, fraction = "0", "0" * zeros + kept
        exponent += len(kept) + zeros
    fraction += "0" * r.randrange(3)
    text = minus + whole + (f".{fraction}" if fraction else r.choice(("", ".")))
    if exponent or r.random() < 0.3:
        signs = ("-",) if exponent < 0 else ("", "+") if exponent else ("", "+", "-")
        text += r.choice("eE") + r.choice(signs) + "0" * r.randrange(3) + str(abs(exponent))
    return text


# --- the peer -------------------------------------------------------------------------------------------

_SPECIAL = {
    "PLUS-INFINITY": float("inf"),
    "MINUS-INFINITY": float("-inf"),
    "NOT-A-NUMBER": float("nan"),
}
_TEXTS = frozenset(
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
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
    }
)
_INSTANTS = (Universal.UTC_TIME, Universal.GENERALIZED_TIME)
_TIMES = (Universal.DATE, Universal.TIME_OF_DAY, Universal.DATE_TIME, Universal.DURATION)
_IRIS = (Universal.OID_IRI, Universal.RELATIVE_OID_IRI)
_OIDS = (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID)


def _of(kind, *numbers) -> bool:
    return getattr(kind, "universal", None) in numbers


def _mandatory(comp) -> bool:
    return not (comp.optional or comp.has_default)


def _rank(comp) -> tuple[int, int]:
    """Where X.680 8.6 has a component of a SET: an untagged CHOICE by the smallest tag of its root (9.6.1)."""
    tag = comp.outer_tag()
    if tag is None:
        return min(_rank(a) for a in resolve(comp.type).alternatives if not a.extension)
    return int(tag.cls), tag.number


class _Shape:
    """The components of a SEQUENCE or SET: all of them by their names as the type has them, and the extension additions
    by their versions, a bracket's together."""

    def __init__(self, kind) -> None:
        self.every = {m.name: m for comp in kind.components for m in comp.group or (comp,)}
        self.additions = [c.group or (c,) for c in kind.components if c.group or c.extension]
        self.added = [m.name for group in self.additions for m in group]
        self.grows = isinstance(
            kind, Sequence
        )  # so that one version has all of the one before (X.680 25.15)
        written = list(self.every)
        if self.grows:
            last = written.index(self.added[-1]) + 1 if self.added else len(written) - kind.trailing
            self.order = (
                written[:last],
                written[last:],
            )  # and between the two what is not known here (8.6.2)
        else:  # 9.6.1, 9.6.2
            root = [name for name in written if name not in self.added]
            self.order = sorted(root, key=lambda name: _rank(self.every[name])) + self.added, []

    def lacking(self, names) -> list[bool]:
        """Of each addition whether it is not all there: a mandatory part of it is not (25.13)."""
        return [
            any(_mandatory(m) and m.name not in names for m in group) for group in self.additions
        ]

    def gone(self, names, known: int | None = None) -> list[bool]:
        """Of each addition whether no part of it can be there, for want of it or of one before it (25.15)."""
        lacking = self.lacking(names)
        return [any(lacking[: at + 1]) if self.grows else lack for at, lack in enumerate(lacking)]


def _as_of_der(value):
    """`value`, with something that DER reads as a later version's wherever BASIC-XER has had that."""
    if isinstance(value, Later):  # an item, which has a number there
        return 1 << 62
    if isinstance(value, Contained):
        return Contained(_as_of_der(value.value))
    if isinstance(value, dict):
        return {name: _as_of_der(part) for name, part in value.items()}
    if isinstance(value, list):
        return [_as_of_der(part) for part in value]
    if isinstance(value, tuple) and isinstance(value[0], Later):
        tag = Tag(TagClass.PRIVATE, 0)
        return Later("DER", tag), encode_tlv(Tlv(tag, b""))
    return (value[0], _as_of_der(value[1])) if type(value) is tuple else value


class Peer:
    """Of the type `name` in the module that has `types`."""

    def __init__(self, types: dict, name: str = "T") -> None:
        self.types = types
        self.name = name
        self.loose = (
            False  # whether the text that was read last has something that CXER does not write
        )

    def _called(self, kind, reference: str) -> str:
        """The name of a value that no identifier names: the `reference` that its type is (X.680 14.2, 26.10), or
        that of the built-in type, `kind` (Table 4)."""
        if reference:
            return f"_{reference}" if reference.startswith("XML") else reference
        kind = resolve(kind)
        for of, name in (
            (Sequence, "SEQUENCE"),
            (Set, "SET"),
            (SequenceOf, "SEQUENCE_OF"),
            (SetOf, "SET_OF"),
            (Choice, "CHOICE"),
            (OpenType, "OPEN_TYPE"),
        ):
            if isinstance(kind, of):
                return name
        if kind.name in ("T61String", "ISO646String"):
            return kind.name
        words = Universal(kind.universal).name
        if kind.universal not in _TEXTS:
            return words
        return "".join(
            w if w.startswith(("UTF", "IA5", "BMP", "UTC")) else w.title() for w in words.split("_")
        )

    # --- reading ---------------------------------------------------------------------------------------

    def read(self, text: str):
        """The value whose encoding `text` is, as BASIC-XER reads it."""
        self.loose = False
        return self._document(text, self.types[self.name], self.name)

    def canonical(self, text: str) -> bool:
        """Whether `text`, an encoding, is the one that CXER has for its value, in its sender's version of the type."""
        self.read(text)
        return not self.loose

    def _document(self, text: str, kind, name: str):
        rest = text.removeprefix("\ufeff").removeprefix(PROLOG)
        self.loose |= rest != text  # 9.1.1
        part = self._one(rest)
        _refuse_unless(part.name == name, f"<{part.name}> for <{name}>")
        return self._inside(kind, part)

    def _blanks(self, texts) -> None:
        _refuse_unless(not any(text.strip(_BLANK) for text in texts), "a text beside elements")
        self.loose |= any(texts)  # 9.1.2

    def _elements(self, text: str) -> list[Part]:
        found, after = parts(text)
        self._blanks([part.before for part in found] + [after])
        return found

    def _one(self, text: str) -> Part:
        found = self._elements(text)
        _refuse_unless(len(found) == 1, "one element and no other")
        return found[0]

    def _bare(self, part: Part) -> str:
        """The name of an element that is a value itself, for which there is an empty-element tag alone."""
        _refuse_unless(part.inside is None, f"<{part.name}> with an end tag")
        self.loose |= part.blank
        return part.name

    def _inside(self, kind, part: Part):
        self.loose |= part.blank or part.inside == ""  # 9.1.4
        return self._value(resolve(kind), part.inside or "")

    def _stripped(self, text: str) -> str:
        left = text.strip(_BLANK)
        self.loose |= left != text
        return left

    def _value(self, kind, text: str):
        if isinstance(kind, (Sequence, Set)):
            return self._components(kind, text)
        if isinstance(kind, (SequenceOf, SetOf)):
            return self._items(kind, text)
        if isinstance(kind, OpenType):
            return self._open(kind, text, {})
        if isinstance(kind, Choice) or _of(kind, Universal.BOOLEAN, Universal.ENUMERATED):
            return self._alone(kind, self._one(text))
        if _of(kind, Universal.REAL):
            return self._real(kind, text)
        if _of(kind, *_TEXTS):
            return self._string(kind, text)
        if _of(kind, Universal.BIT_STRING, Universal.OCTET_STRING):
            if kind.contains is not None and kind.encoded_by is None:
                return self._containing(kind, text)
            return self._digits(kind, text)
        text = self._stripped(text)
        _refuse_unless("<" not in text, "an element in a text")
        if _of(kind, Universal.NULL):
            _refuse_unless(not text, "a text in a NULL")
            return NULL
        if _of(kind, Universal.INTEGER):
            _refuse_unless(re.fullmatch("0|-?[1-9][0-9]*", text), "no number")
            return int(text)
        if _of(kind, *_OIDS):
            relative = _of(kind, Universal.RELATIVE_OID)
            arcs = xml_arcs(kind.name, text, relative=relative)
            _refuse_unless(not oid_violation(arcs, relative=relative), "no object identifier")
            self.loose |= not re.fullmatch(r"[0-9]+(\.[0-9]+)*", text)  # 9.8, 9.9
            return RelativeOid(arcs) if relative else Oid(arcs)
        if _of(kind, *_IRIS):
            value = iri_of(text)
        elif _of(kind, *_TIMES):
            _refuse_unless(not text_violation(kind.universal, text), "no time")
            value = canonical_time(kind.universal, text)  # 9.13
        else:
            raise Refused(f"no XER for {kind.name}")
        self.loose |= value != text
        _refuse_unless(not text_violation(kind.universal, value), f"no {kind.name}")
        return value

    def _alone(self, kind, part: Part):
        """A value that is one element: of a CHOICE, of a BOOLEAN (8.3.5) or of an ENUMERATED (8.3.7)."""
        if isinstance(kind, Choice):
            for alt in (m for a in kind.alternatives for m in a.group or (a,)):
                if alt.name == part.name:
                    # 8.4.5: of an EXTERNAL's nothing tells the type
                    _refuse_unless(alt.name != "single-ASN1-type", "an open type of no type")
                    return alt.name, self._inside(alt.type, part)
            self._later(kind, [part])
            return Later(SYNTAX, part.name), part.own.encode()
        name = self._bare(part)
        if _of(kind, Universal.BOOLEAN):
            _refuse_unless(name in ("true", "false"), "no BOOLEAN")
            return name == "true"
        numbers = dict(kind.enum_items())
        _refuse_unless(name in numbers or kind.enum_extensible and name[0].islower(), "no item")
        return numbers.get(name, Later(SYNTAX, name))

    def _real(self, kind, text: str):
        if "<" in text:
            name = self._bare(self._one(text))
            _refuse_unless(name in _SPECIAL, "no special value")
            return _SPECIAL[name]
        text = self._stripped(text)
        found = re.fullmatch(r"-?(0|[1-9][0-9]*)(\.[0-9]*)?([eE][-+]?[0-9]+)?", text)
        _refuse_unless(found, "no real number")
        fraction = (found[2] or "").strip(".")
        if found[1] == "0":
            _refuse_unless(fraction.strip("0") or not (fraction or found[3]), "a zero too many")
        # 9.2
        self.loose |= not re.fullmatch(r"-?(0|[1-9]\.(0|[0-9]*[1-9])E(0|-?[1-9][0-9]*))", text)
        bases = real_bases(kind.constraint)
        if bases != {2}:
            value = base10_value(text)
            _refuse_unless(bases or not value, "a number, where the type has none")  # X.680 21.8
            return value
        value = binary64(text)
        if value - value == 0:  # the shortest that is the number's
            self.loose |= Decimal(repr(value)) != Decimal(text)
        return value

    def _characters(self, text: str) -> str:
        out, at = [], 0
        while at < len(text):
            piece = _PIECE.match(text, at)
            _refuse_unless(piece, "markup in a string")
            name, number, digits, control, itself = piece.groups()
            if number or digits:
                code = int(number or digits, 10 if number else 16)
                itself = chr(code) if code <= 0x10FFFF else "\0"
                self.loose = True  # 9.1.3
            if control:
                _refuse_unless(control in _OF_CONTROL, "an element in a string")
            else:
                _refuse_unless(name or _may_stand(itself), "a character that XML has not")
            out.append(_MARKUP.get(name) or _OF_CONTROL.get(control) or itself)
            at = piece.end()
        return "".join(out)

    def _string(self, kind, text: str) -> str:
        value = self._characters(text)
        _refuse_unless(not text_violation(kind.universal, value), f"no {kind.name}")
        if _of(kind, *_INSTANTS):  # 9.10, 9.11
            try:
                self.loose |= canonical_time(kind.universal, value) != value
            except Asn1Error:  # a local time, which has none
                self.loose = True
        return value

    def _digits(self, kind, text: str):
        """The octets, or the bits, that the digits of a string or of an open type are."""
        digits = re.sub(f"[{_BLANK}]", "", text)
        if _of(kind, Universal.BIT_STRING):
            _refuse_unless(re.fullmatch("[01]*", digits), "no bits")
            self.loose |= digits != text or bool(kind.named_bits) and digits.endswith("0")  # 9.3
            octets = bytes(
                int(digits[at : at + 8].ljust(8, "0"), 2) for at in range(0, len(digits), 8)
            )
            return settled_bits(kind, BitString(octets, -len(digits) % 8))
        _refuse_unless(re.fullmatch("([0-9A-Fa-f]{2})*", digits), "no octets")
        self.loose |= digits.upper() != text  # 9.4
        return bytes.fromhex(digits)

    def _held(self, kind, value) -> Contained:
        """`value`, which a string or an open type contains: what is of this version in it has a DER."""
        try:
            tool.encode(kind, _as_of_der(value), "der")
        except Asn1Error:
            raise Refused("a value that has no DER") from None
        return Contained(value)

    def _containing(self, kind, text: str) -> Contained:
        name = self._called(kind.contains, kind.reference)
        if "<" in text:
            value = self._typed(name, kind.contains, self._one(text))
        else:  # 9.3.1, 9.4, and the octets are a BASIC-XER document (X.682 11.4)
            octets = self._digits(kind, text)
            if isinstance(octets, BitString):
                _refuse_unless(not octets.unused, "whole octets")
                octets = octets.octets
            value = self._document(octets.decode(), kind.contains, name)
            self.loose = True
        return self._held(kind.contains, value)

    def _typed(self, name: str, kind, part: Part):
        """A value in the tags of its own type (X.680 16.2)."""
        _refuse_unless(part.name == name, f"<{part.name}> for <{name}>")
        return self._inside(kind, part)

    def _open(self, kind: OpenType, text: str, beside: dict):
        """X.681 14.6."""
        if kind.governing and not beside or any(map(bool, kind.governing_levels)):
            raise Unknown(kind.name)
        try:
            told, references = told_type(kind, beside)
        except (AttributeError, KeyError, ValueError):  # no table, no such component, no such row
            told = None
        if "<" in text:
            _refuse_unless(told is not None, "an open type of no type")
            names, one = [self._called(told, each) for each in references], self._one(text)
            _refuse_unless(one.name in names, f"<{one.name}> for one of {names}")
            self.loose |= one.name != names[0]
            return self._held(told, self._inside(told, one))
        octets = self._digits(kind, text)
        _refuse_unless(octets, "an open type of nothing")
        self.loose = True  # 9.12
        return octets

    def _later(self, kind, found: list[Part]) -> None:
        """Elements of a later version of the type (8.6), whose own types nobody here knows: each is the encoding of a
        string, or of what has elements and no text."""
        _refuse_unless(kind.extensible, f"no extension marker in {kind.name}")
        _refuse_unless(
            all(part.name[0].islower() for part in found), "a part without an identifier"
        )
        for part in found:
            self._of_no_type(part)

    def _of_no_type(self, part: Part) -> None:
        self.loose |= part.blank or part.inside == ""
        within, after = parts(part.inside or "")
        if all(map(_is_control, within)):
            self._characters(part.inside or "")
            return
        self._blanks([each.before for each in within] + [after])
        for each in within:
            self._of_no_type(each)

    def _items(self, kind, text: str) -> list:
        found, of = self._elements(text), resolve(kind.element)
        if isinstance(of, Choice) or _of(of, Universal.BOOLEAN, Universal.ENUMERATED):
            values = [self._alone(of, part) for part in found]
        elif _of(of, Universal.NULL):
            name = self._item_name(kind)
            _refuse_unless(all(self._bare(part) == name for part in found), f"an item for <{name}>")
            values = [NULL for _part in found]
        else:
            name = self._item_name(kind)
            _refuse_unless(all(part.name == name for part in found), f"an item for <{name}>")
            values = [self._inside(of, part) for part in found]
        texts = [part.own for part in found]
        self.loose |= isinstance(kind, SetOf) and texts != sorted(texts)  # 9.7
        return values

    def _item_name(self, kind) -> str:
        """X.680 26.9, 26.10; and 26.4: a NULL's is its type's."""
        if kind.identifier and not _of(resolve(kind.element), Universal.NULL):
            return kind.identifier
        return self._called(kind.element, kind.reference)

    def _components(self, kind, text: str) -> dict:
        shape, found = _Shape(kind), self._elements(text)
        names = [part.name for part in found]
        later = [part for part in found if part.name not in shape.every]
        _refuse_unless(len(set(names)) == len(names), "an element twice")
        if later:
            self._later(kind, later)
        first, last = shape.order
        order = [name for name in first + [part.name for part in later] + last if name in names]
        _refuse_unless(names == order or not shape.grows, "elements out of order")
        self.loose |= names != order

        value, opens = {}, []
        for part in found:
            comp = shape.every.get(part.name)
            if comp is None:
                continue
            if isinstance(resolve(comp.type), OpenType):
                opens.append((comp, part))
            else:
                value[comp.name] = self._inside(comp.type, part)
        for name, comp in shape.every.items():
            if name not in names:
                _refuse_unless(name in shape.added or not _mandatory(comp), f"no <{name}>")
                if comp.has_default:
                    value[name] = comp.default
        for comp, part in opens:
            self.loose |= part.blank or part.inside == ""
            value[comp.name] = self._open(
                resolve(comp.type), part.inside or "", value or {"": None}
            )
        _refuse_unless(not external_violation(kind, value), "no EXTERNAL")

        gone = shape.gone(names)
        for group, away in zip(shape.additions, gone):
            _refuse_unless(
                not away
                or not any(
                    m.name in names and not self._at_default(m, value[m.name]) for m in group
                ),
                "an addition without one before it, or a part of a bracket",
            )
        _refuse_unless(not (later and shape.grows and gone and gone[-1]), "a later addition alone")
        self.loose |= not self._of_a_version(shape, set(names), bool(later))
        return value

    def _at_default(self, comp, value) -> bool:
        return comp.has_default and same_value(comp.type, value, comp.default)

    def _of_a_version(self, shape: _Shape, names: set, later: bool) -> bool:
        """Whether a sender of CXER with some version of the type writes these elements (9.5, 9.6.3): all that have a
        DEFAULT of the root and of the additions that the version knows, but for those that cannot be there."""
        root = (comp for name, comp in shape.every.items() if name not in shape.added)
        if any(comp.has_default and comp.name not in names for comp in root):
            return False
        gone = shape.gone(names)
        for known in range(len(shape.additions), -1, -1):
            if any(m.name in names for group in shape.additions[known:] for m in group):
                break
            if all(
                (m.name in names) != away
                for group, away in zip(shape.additions[:known], gone)
                for m in group
                if m.has_default
            ):
                return True
            if later:  # and it knew more than all of these
                break
        return False

    # --- writing ---------------------------------------------------------------------------------------

    def write(self, value, r=None) -> str:
        """The CXER of `value`, or with `r`, a text that some sender may write for it."""
        return self._written(self.name, self.types[self.name], value, r)

    def _written(self, name: str, kind, value, r) -> str:
        text = self._tags(name, self._text(kind, value, r), r)
        if r is None:
            return text
        return r.choice(("", "", "\ufeff")) + r.choice(("", PROLOG)) + _around(text, r)

    def _tags(self, name: str, inside: str, r) -> str:
        if not inside and (r is None or r.random() < 0.6):
            return f"<{name}{_gap(r)}/>"
        return f"<{name}{_gap(r)}>{inside}</{name}{_gap(r)}>"

    def _beside(self, texts: list[str], r) -> str:
        return "".join(_gap(r) + text for text in texts) + _gap(r)

    def _text(self, kind, value, r) -> str:
        """What stands between the tags of `value`."""
        kind = resolve(kind)
        if isinstance(kind, OpenType):
            return self._open_text(kind, value, {}, r)
        if isinstance(kind, (Sequence, Set)):
            return self._beside(self._parts_of(kind, value, r), r)
        if isinstance(kind, (SequenceOf, SetOf)):
            texts = [self._item(kind, each, r) for each in value]
            if isinstance(kind, SetOf):
                texts = r.sample(texts, len(texts)) if r else sorted(texts)
            return self._beside(texts, r)
        if isinstance(kind, Choice) or _of(kind, Universal.BOOLEAN, Universal.ENUMERATED):
            return _around(self._element(kind, value, r), r)
        if _of(kind, *_TEXTS):
            return self._string_text(kind, value, r)
        if _of(kind, Universal.BIT_STRING, Universal.OCTET_STRING):
            return self._string_digits(kind, value, r)
        if _of(kind, Universal.REAL):
            return _around(self._real_text(value, r), r)
        if _of(kind, *_OIDS):
            return _around(self._arcs_text(kind, value, r), r)
        if _of(kind, *_IRIS) and r:
            value = spelt_iri(value, lambda: _gap(r))
        if _of(kind, *_TIMES):
            value = canonical_time(kind.universal, value)
            if r and r.random() < 0.5:
                value = re.sub(r"^P(\d+)Y(\d+)D", r"P\1Y0M\2D", value.replace(".", ","))
        return _around("" if _of(kind, Universal.NULL) else str(value), r)

    def _element(self, kind, value, r) -> str:
        """A value that is one element."""
        if isinstance(kind, Choice):
            name, inner = value
            if isinstance(name, Later):  # as it came
                return inner.decode()
            alt = next(m for a in kind.alternatives for m in a.group or (a,) if m.name == name)
            return self._tags(name, self._text(alt.type, inner, r), r)
        if _of(kind, Universal.BOOLEAN):
            name = "true" if value else "false"
        elif isinstance(value, Later):
            name = value.key
        else:
            name = next(name for name, number in kind.enum_items() if value in (name, number))
        return f"<{name}{_gap(r)}/>"

    def _item(self, kind, value, r) -> str:
        of = resolve(kind.element)
        if isinstance(of, Choice) or _of(of, Universal.BOOLEAN, Universal.ENUMERATED):
            return self._element(of, value, r)
        if _of(of, Universal.NULL):
            return f"<{self._item_name(kind)}{_gap(r)}/>"
        return self._tags(self._item_name(kind), self._text(of, value, r), r)

    def _parts_of(self, kind, value: dict, r) -> list[str]:
        shape = _Shape(kind)
        gone = {
            m.name for group, away in zip(shape.additions, shape.gone(value)) for m in group if away
        }
        texts = []
        for name in shape.order[0] + shape.order[1]:
            comp = shape.every[name]
            if name not in value and not comp.has_default:
                continue
            given = value.get(name, comp.default)
            if self._at_default(comp, given) and (name in gone or r and r.random() < 0.5):
                continue
            of = resolve(comp.type)
            inside = (
                self._open_text(of, given, value, r)
                if isinstance(of, OpenType)
                else self._text(of, given, r)
            )
            texts.append(self._tags(name, inside, r))
        return r.sample(texts, len(texts)) if r and not shape.grows else texts

    def _open_text(self, kind: OpenType, value, beside: dict, r) -> str:
        if isinstance(value, bytes):  # read as its octets
            return _spread(value.hex(), r)
        if kind.governing and not beside:
            raise Unknown(kind.name)
        told, references = told_type(kind, beside)
        reference = r.choice(references) if r else references[0]
        if r and r.random() < 0.3:
            try:
                return _spread(tool.encode(told, value.value, "der").hex(), r)
            except Asn1Error:  # a time that DER has no text of
                pass
        inside = self._text(told, value.value, r)
        return _around(self._tags(self._called(told, reference), inside, r), r)

    def _string_digits(self, kind, value, r) -> str:
        if isinstance(value, Contained):
            of, name = kind.contains, self._called(kind.contains, kind.reference)
            if not (r and r.random() < 0.4):
                return _around(self._tags(name, self._text(of, value.value, r), r), r)
            octets = self._written(name, of, value.value, r).encode()
            value = BitString(octets, 0) if _of(kind, Universal.BIT_STRING) else octets
        if isinstance(value, BitString):
            digits = "".join(f"{octet:08b}" for octet in value.octets)[: value.bit_length]
            if kind.named_bits:
                digits = digits.rstrip("0") + "0" * (r.randrange(10) if r else 0)
            return _spread(digits, r)
        digits = value.hex().upper()
        return _spread("".join(r.choice((c, c.lower())) for c in digits) if r else digits, r)

    def _string_text(self, kind, value: str, r) -> str:
        if _of(kind, *_INSTANTS):
            value = (
                r.choice(_clocks(kind.universal, value))
                if r
                else canonical_time(kind.universal, value)
            )
        if r is None:
            return _escaped(value)
        texts = []
        for character in value:
            code = ord(character)
            ways = [_escaped(character)]
            if _may_stand(character):
                ways += (
                    f"&#{'0' * r.randrange(3)}{code};",
                    f"&#x{'0' * r.randrange(3)}{code:{r.choice('xX')}};",
                )
            texts.append(ways[0] if r.random() < 0.8 else r.choice(ways))
        return "".join(texts)

    def _real_text(self, value, r) -> str:
        if value != value or value in (float("inf"), float("-inf")):
            name = next(n for n, v in _SPECIAL.items() if v == value or v != v and value != value)
            return f"<{name}{_gap(r)}/>"
        if not value:
            return ("-0" if str(value).startswith("-") else "0") + (
                r.choice(("", ".")) if r else ""
            )
        return _number(value if isinstance(value, Decimal) else Decimal(repr(value)), r)

    def _arcs_text(self, kind, value, r) -> str:
        arcs = [str(arc) for arc in value]
        if r:
            arcs = [r.choice((arc, arc, f"some-name({arc})")) for arc in arcs]
            if (
                _of(kind, Universal.OBJECT_IDENTIFIER) and r.random() < 0.5
            ):  # X.660 names those of the root
                arcs[0] = ("itu-t", "iso", "joint-iso-itu-t")[value[0]]
        return ".".join(arcs)
