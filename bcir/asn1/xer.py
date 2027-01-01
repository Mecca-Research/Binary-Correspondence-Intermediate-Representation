"""XML Encoding Rules — Rec. ITU-T X.693 (02/2021) | ISO/IEC 8825-4:2021: BASIC-XER (clause 8) and CXER
(clause 9), each out and in.

An XER document is X.680's XML value notation, an `XMLTypedValue` (16.2) with a prolog or none, so most of
what decides a spelling here is a clause of X.680, of X.681 for an open type, or of X.691 for an EXTERNAL.
X.693 takes some of the forms that the notation has away from every sender (8.3.5 to 8.3.10), and clause 9
all but one.

**BASIC-XER leaves a sender choices.** This rail writes one of each and reads all: white-space wherever the
notation has it, an empty-element tag or a start tag and an end tag, characters by their numbers, a component
at its DEFAULT or none, a SET's components in any order, a number in either form of 12.9, names in an object
identifier, and an open type or the content of a string as a value or as the digits of its octets.

**CXER leaves none.** Its decoder reads a document as BASIC-XER does, writes the value again, and refuses the
document at the first octet that is another one (`spelling`), so that each rule of clause 9 stands once, in the
encoder. What an encoder adds to the value for that is what only the document knows: what a later version of a
SEQUENCE or a SET has in it (8.6.2), and which of a type's extension additions its sender did not know (`_left_out`).

**An alternative or an item that a later version added is in the value** (8.6.3, 8.6.4; `schema.Later`): its name, and
of an alternative the element as it came, which the rule that read it writes again (X.680 6).

CXER is DER's opposite in one thing: a component at its DEFAULT is always written (9.5, 9.6.3), where X.690 11.5
has it never written.

**EXTENDED-XER is not here** (clause 10, and the encoding instructions of clauses 18 to 39): it is what brings
attributes, qualified names, comments and processing instructions into a document, and changes neither of the
other two. The parser refuses each of those by its name, and the front end the instructions in a module.

**A document is parsed before its type is asked** (`parse`), by a parser for what clause 8 has of XML and no
more. It has a stack of its own, so that what a peer nests is no recursion here. `runtime/c/bcir_xer.c` is the
C twin of that half, and what it decides is said in its header: UTF-8, tags and their names, the characters and
the escapes of a string. The types, the elements they expect, the DEFAULTs, the orders and the canonical text
are this module's alone.

A REAL's base is not in the notation. A base-2 value and a base-10 one are two (X.680 21.5), and `realnumber`
writes both alike. It names the base-10 value, or the base-2 one where the type is constrained to base 2
(21.8), so this rail reads a `Decimal`, exact at any length, or under that constraint a float. A base-2 value of
a REAL with no such constraint is read back as the base-10 value of its shortest decimal, which `float` turns
into it again; every other rule keeps the two apart.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from itertools import repeat

from .arcs import xml_arcs, xml_iri
from .codec import NULL, Oid, RelativeOid, require_null
from .constraints import real_bases
from .pdv import SINGLE_ASN1_TYPE, external_violation
from .schema import (
    BER,
    TEXT,
    Asn1Type,
    Carrier,
    Choice,
    Component,
    Contained,
    Later,
    Module,
    OpenType,
    OtherSyntax,
    Placed,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    additions_violation,
    canonical_rank,
    contained_value,
    finished,
    from_contents,
    from_open,
    held_component,
    hold_later,
    holds_default,
    insertion_point,
    item_identifier,
    later_octets,
    one_message,
    open_octets,
    opened,
    own_contents,
    placed,
    require_components,
    require_items,
    resolve,
    settled_bits,
    string_octets,
    through,
    typed_value,
    unknown_components,
    ways_told,
)

# X.680 §25.1: a version bracket's members are each their own XML element (`flat_components`).
from .schema import flat_components as _flatten
from .spelling import Read, hold_spelling, or_mark
from .tags import Asn1Error, Universal
from .values import (
    BitString,
    base10_parts,
    base10_value,
    binary64,
    canonical_time,
    decimal_integer,
    dotted_arcs,
    integer_text,
    oid_violation,
    padding_set,
    real_key,
    real_notation,
    real_violation,
    text_violation,
    trimmed_bits,
    value_shown,
)

#: §40.2 — the object identifiers that name these encoding rules.
BASIC_XER_OID: tuple[int, ...] = (2, 1, 5, 0)
CANONICAL_XER_OID: tuple[int, ...] = (2, 1, 5, 1)
EXTENDED_XER_OID: tuple[int, ...] = (2, 1, 5, 2)
#: §40.3/§16.9 — the ASN.1 namespace, `urn:oid:2.1.5.2.0.1`, recommended prefix `asn1`.
ASN1_NAMESPACE_OID: tuple[int, ...] = (2, 1, 5, 2, 0, 1)
ASN1_NAMESPACE: str = "urn:oid:2.1.5.2.0.1"


class XerRules(Enum):
    """Which of the two rule sets clause 5 distinguishes and this module implements."""

    BASIC = 0
    CANONICAL = 1


#: §8.2.1 b) and §8.2.2: the one XML prolog there is beside an empty one.
XML_PROLOG: str = '<?xml version="1.0" encoding="UTF-8"?>'

#: §8.1.4: what is white-space in a document, a part of what is in a module (X.680 12.1.6).
_WHITE = "\t\n\r "
_SPACE = re.compile(f"[{_WHITE}]*")

#: X.680 Table 4 (§12.36.2) — the `xmlasn1typename` for each built-in type, plus §12.36.3's
#: rule that a useful type is named by the `typereference` used in its definition and
#: §41's rule that a restricted character string type is named by its own type name.
_XMLASN1TYPENAME: dict[int, str] = {
    Universal.BIT_STRING: "BIT_STRING",
    Universal.BOOLEAN: "BOOLEAN",
    Universal.INTEGER: "INTEGER",
    Universal.NULL: "NULL",
    Universal.OBJECT_IDENTIFIER: "OBJECT_IDENTIFIER",
    Universal.OCTET_STRING: "OCTET_STRING",
    Universal.REAL: "REAL",
    Universal.RELATIVE_OID: "RELATIVE_OID",
    Universal.OID_IRI: "OID_IRI",
    Universal.RELATIVE_OID_IRI: "RELATIVE_OID_IRI",
    Universal.ENUMERATED: "ENUMERATED",
    Universal.DATE: "DATE",
    Universal.TIME_OF_DAY: "TIME_OF_DAY",
    Universal.DATE_TIME: "DATE_TIME",
    Universal.DURATION: "DURATION",
    Universal.TIME: "TIME",
    # §12.36.3: the useful types keep their own typereference.
    Universal.UTC_TIME: "UTCTime",
    Universal.GENERALIZED_TIME: "GeneralizedTime",
    Universal.OBJECT_DESCRIPTOR: "ObjectDescriptor",
    # The restricted character string types by their own names, of which two have a second one.
    Universal.UTF8_STRING: "UTF8String",
    Universal.NUMERIC_STRING: "NumericString",
    Universal.PRINTABLE_STRING: "PrintableString",
    Universal.TELETEX_STRING: "TeletexString",
    Universal.VIDEOTEX_STRING: "VideotexString",
    Universal.IA5_STRING: "IA5String",
    Universal.GRAPHIC_STRING: "GraphicString",
    Universal.VISIBLE_STRING: "VisibleString",
    Universal.GENERAL_STRING: "GeneralString",
    Universal.UNIVERSAL_STRING: "UniversalString",
    Universal.BMP_STRING: "BMPString",
}

#: X.680 §41.1's second names for two of them. Table 4 has the name that stands in the notation, so that an item
#: of `SEQUENCE OF ISO646String` is no `<VisibleString>`.
_SECOND_NAMES = {
    "T61String": Universal.TELETEX_STRING,
    "ISO646String": Universal.VISIBLE_STRING,
}

#: The names of the types that are no `Primitive` (X.680 Table 4; X.681 14.11 for the open type, in
#: which the value has the name of its own type). An EXTERNAL, an EMBEDDED PDV and a CHARACTER STRING are each a
#: `Sequence` here (`pdv`), and have that name in the Table too.
_CONSTRUCTED: tuple[tuple[type, str], ...] = (
    (Sequence, "SEQUENCE"),
    (Set, "SET"),
    (SequenceOf, "SEQUENCE_OF"),
    (SetOf, "SET_OF"),
    (Choice, "CHOICE"),
    (OpenType, "OPEN_TYPE"),
)

#: What an element is named by (X.680 14.2, 25.18, 26.9, 29.11): an `identifier` or a `typereference` (12.2,
#: 12.3), the latter after a LOW LINE where it begins with XML, or a name of Table 4, of which some have more.
_NAME = "(?:_XML|[A-Za-z])(?:-?[A-Za-z0-9])*" + "".join(
    f"|{name}"
    for name in sorted({*_XMLASN1TYPENAME.values(), *(name for _kind, name in _CONSTRUCTED)})
    if "_" in name
)
_TAG = re.compile(f"<(/?)({_NAME})[{_WHITE}]*(/?)>")
#: A `typereference` as a tag has it, unless it is a reserved word (12.2, 14.2), and the names of Table 4.
_TYPE = re.compile("(?:_XML|[A-Z])(?:-?[A-Za-z0-9])*")
_TABLE_4 = frozenset(
    {*_XMLASN1TYPENAME.values(), *_SECOND_NAMES, *(name for _kind, name in _CONSTRUCTED)}
)

#: The types whose XMLValue is an `xmlcstring`: the restricted character string types (X.680 §41.9) and the
#: useful types that are one of those with a tag of their own (§46.5, §47.5, §48.5).
_STRINGS = frozenset(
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
        Universal.GENERALIZED_TIME,
        Universal.UTC_TIME,
    }
)
#: The two of them that name an instant: CXER has one text of it (§9.10, §9.11), and BASIC-XER the value's.
_INSTANTS = frozenset({Universal.UTC_TIME, Universal.GENERALIZED_TIME})
#: X.680 §34.3, §35.3 and §38.3.
_IRIS = frozenset({Universal.OID_IRI, Universal.RELATIVE_OID_IRI})
_TIMES = frozenset(
    {
        Universal.TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
        Universal.DURATION,
    }
)

#: X.680 Table 3 (§12.15.5): the control characters that an `xmlcstring` has as elements. HORIZONTAL TABULATION,
#: LINE FEED and CARRIAGE RETURN are none of them and stand there as themselves.
_CONTROL_ELEMENT: dict[int, str] = {
    0: "nul",
    1: "soh",
    2: "stx",
    3: "etx",
    4: "eot",
    5: "enq",
    6: "ack",
    7: "bel",
    8: "bs",
    11: "vt",
    12: "ff",
    14: "so",
    15: "si",
    16: "dle",
    17: "dc1",
    18: "dc2",
    19: "dc3",
    20: "dc4",
    21: "nak",
    22: "syn",
    23: "etb",
    24: "can",
    25: "em",
    26: "sub",
    27: "esc",
    28: "is4",
    29: "is3",
    30: "is2",
    31: "is1",
}
_CONTROL_CHARACTER: dict[str, str] = {name: chr(code) for code, name in _CONTROL_ELEMENT.items()}


#: §40.2 — the object identifier of each rule set, as ENCODED BY names one (X.682 11.6).
XER_OIDS: dict[XerRules, tuple[int, ...]] = {
    XerRules.BASIC: BASIC_XER_OID,
    XerRules.CANONICAL: CANONICAL_XER_OID,
}

#: What `placed` is told of each: both write what an open type and a string contain as elements, and
#: CXER a component that is at its DEFAULT (§9.5).
_PLACED = {XerRules.BASIC: TEXT, XerRules.CANONICAL: TEXT._replace(defaults=True)}


def _syntax(rules: XerRules) -> str:
    """What the transfer syntax of `rules` is called."""
    return f"{rules.name}-XER"


def rules_oid(rules: XerRules) -> tuple[int, ...]:
    """§40.2 — the object identifier for a rule set."""
    return XER_OIDS[rules]


# --- §14.2 the XML tag name of a type ---------------------------------------------------


class XerTypeNames:
    """The names of types that no notation gives one: the outermost where a caller says none, and what a list, a
    string or a table that was built in Python holds. What the front end reads keeps the type reference that each of
    those is written as (`element_name`).

    A type and a reference to it are one object once lowered, so a name is looked up by *identity*: a module's `types`
    has one object for each assigned name, and of two names of one object the first counts, as a tag has it. The types are
    kept, so that no `id()` here comes to mean another one.
    """

    __slots__ = ("_by_id", "_keep")

    def __init__(self, types=None) -> None:
        self._by_id: dict[int, str] = {}
        self._keep: list[Asn1Type] = []
        if types is not None:
            mapping = types.types if isinstance(types, Module) else types
            for name, kind in mapping.items():
                self.add(name, kind)

    def add(self, name: str, kind: Asn1Type) -> "XerTypeNames":
        if id(kind) not in self._by_id:
            self._by_id[id(kind)] = _name_given(name)
            self._keep.append(kind)
        return self

    def name_of(self, kind: Asn1Type) -> str | None:
        return self._by_id.get(id(kind))


def _guarded(name: str) -> str:
    """§14.2: XML keeps every name that begins with those three letters for itself, so a type of such a
    name has a LOW LINE before it in a tag."""
    return "_" + name if name.startswith("XML") else name


def _name_given(name: str) -> str:
    """The `NonParameterizedTypeName` (§14.2) of the type that a caller calls `name`: a typereference, which begins with a
    capital letter and is no reserved word (§12.2), or a name of Table 4."""
    from bcir.frontends.asn1.lexer import RESERVED

    called = _guarded(name)
    if name not in _TABLE_4 and (name in RESERVED or not _TYPE.fullmatch(called)):
        raise Asn1Error(f"XER: {name!r:.80} is no name of a type (X.680 12.2, 14.2)")
    return called


def _builtin_xml_name(kind: Asn1Type) -> str:
    if isinstance(kind, Primitive):
        if _SECOND_NAMES.get(kind.name) == kind.universal:
            return kind.name
        name = _XMLASN1TYPENAME.get(kind.universal)
        if name is None:
            raise Asn1Error(
                f"XER: UNIVERSAL {int(kind.universal)} has no xmlasn1typename (X.680 Table 4)"
            )
        return name
    for of, name in _CONSTRUCTED:
        if isinstance(kind, of):
            return name
    raise Asn1Error(f"XER: {type(kind).__name__} has no XML tag name")


def element_name(kind: Asn1Type, reference: str | None, names: XerTypeNames | None = None) -> str:
    """The `NonParameterizedTypeName` (X.680 §14.2) of a value of `kind` where no identifier names it: the type
    `reference` that it is, its tags aside (§26.10, X.681 §14.12), the name of Table 4 for a type that is written in any
    other way, "", and what `names` says of one that no notation has, None."""
    if reference is None:
        return xml_type_name(kind, names)
    return _guarded(reference) if reference else xml_type_name(kind)


def xml_type_name(kind: Asn1Type, names: XerTypeNames | None = None) -> str:
    """The name of `kind` in `names`, or that of Table 4. A recursive reference has that of the type it names."""
    if names is not None:
        reference = names.name_of(kind)
        if reference is not None:
            return reference
    if isinstance(kind, Reference):
        return xml_type_name(kind.resolved(), names)
    return _guarded(_builtin_xml_name(kind))


# --- X.680 §12.15 the xmlcstring lexical item -------------------------------------------

#: The characters that stand in an `xmlcstring` as themselves (§12.15.1, §12.15.2), but for the three that are
#: markup.
_PLAIN = re.compile("[\t\n\r -%'-;=?-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]*")
#: A reference to a character (§12.15.4, §12.15.8). Leading zeros say nothing, and what is left of a number
#: that names a character is short, whatever a peer sends.
_REFERENCE = re.compile("&(?:(amp|lt|gt)|#(?:x0*([0-9A-Fa-f]{1,6})|0*([0-9]{1,7})));")
_NAMED = {"amp": "&", "lt": "<", "gt": ">"}

#: How CXER has the characters that do not stand as themselves (§12.15.4 b, §12.15.5; X.693 9.1.3), which is how this
#: rail writes them under both rules.
_ESCAPED = str.maketrans(
    {
        **{character: f"&{name};" for name, character in _NAMED.items()},
        **{character: f"<{name}/>" for name, character in _CONTROL_CHARACTER.items()},
    }
)
_NOWHERE = re.compile("[\ud800-\udfff\ufffe\uffff]")


def escape_xmlcstring(value: str) -> str:
    """The `xmlcstring` of a character string (X.680 §12.15). A character that has no place in one, as itself or
    by an escape, makes the value one that XER does not carry (§41.10, NOTE)."""
    found = _NOWHERE.search(value)
    if found:
        raise Asn1Error(
            f"XER: U+{ord(found[0]):04X} is not an xmlcstring character (X.680 12.15.1) and "
            f"has no escape; the value cannot be transferred in XER (X.680 41.10)"
        )
    return value.translate(_ESCAPED)


def _unescaped(text: str, at: int, stop: int) -> str:
    """The characters that a document has from `at` up to `stop`, where no tag is."""
    out = []
    while True:
        plain = _PLAIN.match(text, at, stop)
        out.append(plain[0])
        at = plain.end()
        if at == stop:
            return "".join(out)
        reference = _REFERENCE.match(text, at, stop)
        if reference is None:
            raise _refused(text, at, _no_character(text, at, stop))
        name, hexadecimal, digits = reference.groups()
        character = _NAMED.get(name) or _numbered(
            int(hexadecimal or digits, 16 if hexadecimal else 10)
        )
        if not character:
            raise _refused(
                text,
                at,
                f"{reference[0]} is a reference to no character that a string can have as itself "
                f"(X.680 12.15.8)",
            )
        out.append(character)
        at = reference.end()


def _numbered(code: int) -> str:
    """The character of a number that §12.15.8 lets a reference have: one that may stand as itself, or that is
    markup (§12.15.4 a); of any other number none."""
    character = chr(code) if code <= 0x10FFFF else ""
    return character if character in _NAMED.values() or _PLAIN.fullmatch(character) else ""


def _no_character(text: str, at: int, stop: int) -> str:
    """Why the character at `at` stands for none in an `xmlcstring`."""
    if text[at] == "&":
        end = text.find(";", at, stop)
        return (
            f"{text[at : end + 1 if end > 0 else at + 12]!r:.80} is none of the escapes of a string: those are "
            f"&amp;, &lt;, &gt; and a character's number, and XER has no other entity (X.680 12.15.4, 12.15.8)"
        )
    if text[at] == ">":
        return '">" stands in a string as "&gt;" or by its number alone (X.680 12.15.2)'
    code = ord(text[at])
    name = _CONTROL_ELEMENT.get(code)
    return f"U+{code:04X} is no character of an XER document" + (
        f": a string has it as <{name}/> (X.680 12.15.5)" if name else " (X.680 12.15.1)"
    )


# --- the document -----------------------------------------------------------------------


class Element:
    """An element of a document: its name, the elements in it, and where in the text of the document its start
    tag begins (`start`) and ends (`inner`), its end tag begins (`close`) and it ends (`end`). An empty-element
    tag has the last three in one place."""

    __slots__ = ("text", "name", "start", "inner", "close", "end", "children")

    def __init__(self, text: str, name: str, start: int, inner: int) -> None:
        self.text = text
        self.name = name
        self.start = start
        self.inner = self.close = self.end = inner
        self.children: list[Element] | tuple = ()

    @property
    def whole(self) -> str:
        """The element's own text, its tags included."""
        return self.text[self.start : self.end]

    @property
    def tag(self) -> str:
        """What a refusal calls it, however long a name its sender gave it."""
        return f"<{self.name:.80}>"

    def alone(self) -> "Element":
        """What has this element and nothing else between its tags: where an item of a list is, that has no tags
        of its own (X.680 26.5)."""
        around = Element(self.text, "", self.start, self.start)
        around.close = around.end = self.end
        around.children = (self,)
        return around


def _refused(text: str, at: int, why: str) -> Asn1Error:
    """A refusal of the document `text` for what is at the character `at`, by the octet that it is."""
    return Asn1Error(f"XER: {why}", len(text[:at].encode("utf-8")))


def _wrong(node: Element, kind: Asn1Type, why: str) -> Asn1Error:
    """A refusal of the element `node` as what has a value of `kind`."""
    return _refused(node.text, node.start, f"{kind.name}: {why}")


def parse(data: bytes | str) -> Element:
    """The document element of an XER document, with the elements in it (§8.1, §8.2). What of XML is no part of
    clause 8 is refused by its name (`scan_tag`). The texts between the tags are for whoever knows what they
    are of: `_unescaped` in a string, and `_written` where nobody does.

    §8.1.1 has white-space in one place outside of the document element, after the prolog. This reader takes
    it round that element, and a byte order mark at the front, as XML has them (2.8, 4.3.3 of W3C XML 1.0):
    neither says anything, and an editor puts both there. CXER has neither."""
    try:  # §8.1.3
        text = bytes(data).decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
        if not isinstance(text, str):
            raise Asn1Error("XER: expected bytes or str")
        text.encode("utf-8")
    except UnicodeError as error:
        raise Asn1Error(f"XER: the encoding is a UTF-8 XML document (8.1.3): {error}") from None
    at = 1 if text.startswith("\ufeff") else 0
    if text.startswith(XML_PROLOG, at):
        at += len(XML_PROLOG)
    elif text.startswith("<?xml", at):
        raise _refused(
            text, at, f"the only XML prolog of an XER document is {XML_PROLOG} (8.2.1, 8.2.2)"
        )
    at = _SPACE.match(text, at).end()
    if at == len(text) or text[at] != "<":
        raise _refused(text, at, "a document has one element, and none begins here (8.1.1)")
    within: list[Element] = []  # the elements whose end tag is still to come
    while True:
        what, name, end = scan_tag(text, at)
        if what == "end":
            if not within or within[-1].name != name:
                raise _refused(text, at, f"</{name:.80}> ends no element that is open here")
            element = within.pop()
            element.close, element.end = at, end
        else:
            element = Element(text, name, at, end)
            if within:
                around = within[-1]
                around.children = around.children or []
                around.children.append(element)
            if what == "start":
                within.append(element)
        if not within:
            break
        at = text.find("<", end)
        if at < 0:
            raise _refused(text, len(text), f"{within[-1].tag} has no end tag")
    end = _SPACE.match(text, element.end).end()
    if end != len(text):
        if text[end] == "<":
            scan_tag(text, end)  # which names what is no part of a document at all
        raise _refused(text, end, "a document has one element, and more comes after it (8.1.1)")
    return element


def scan_tag(text: str, at: int) -> tuple[str, str, int]:
    """The tag that begins at `at`: "start", "end" or "empty", the element's name, and where the tag ends."""
    found = _TAG.match(text, at)
    if found is None or (found[1] and found[3]):
        raise _refused(text, at, _no_tag(text, at))
    return "end" if found[1] else "empty" if found[3] else "start", found[2], found.end()


#: What XML has that begins as a tag does and is none, and that clause 8 leaves out (§8.1.2, NOTE).
_NOT_TAGS = (
    ("<!--", "a comment"),
    ("<![CDATA[", "a CDATA section"),
    ("<!", "a document type declaration"),
    ("<?", "a processing instruction"),
)


_BEGINS = re.compile("</?([^<>/=\"']*)")


def _no_tag(text: str, at: int) -> str:
    """Why no tag of an XER document begins at `at`."""
    for begins, what in _NOT_TAGS:
        if text.startswith(begins, at):
            return f"{what} is no part of a BASIC-XER encoding (8.1.2)"
    name = _BEGINS.match(text, at)
    if name is None:
        return f"a tag begins with '<', and {text[at : at + 12]!r} does not"
    written, _space, more = re.fullmatch(
        f"([^{_WHITE}]*)([{_WHITE}]*)(.*)", name[1], re.DOTALL
    ).groups()
    if ":" in written:
        return (
            f"{written:.80} is a qualified name, which comes with the NAMESPACE instruction of EXTENDED-XER "
            f"(clause 29) and is not in BASIC-XER"
        )
    if not re.fullmatch(_NAME, written):
        return (
            f"{written!r:.80} is no name of an XER element: an identifier, a type reference or a name of X.680 "
            f"Table 4 (X.680 12.2, 12.3, 14.2)"
        )
    if more or text.startswith("=", name.end()):
        return (
            f"the element {written} has an attribute, which comes with the ATTRIBUTE instruction of EXTENDED-XER "
            f"(clause 20) and is not in BASIC-XER"
        )
    return f"{text[at : at + 12]!r} is no tag: one ends at once, or after white-space, with '>' or with '/>'"


def _is_character(element: Element) -> bool:
    """Whether an element is a control character of a string (X.680 §12.15.5), which has no white-space in it."""
    return (
        element.name in _CONTROL_CHARACTER and element.end - element.start == len(element.name) + 3
    )


def _written(element: Element) -> str:
    """The CXER of an element that no type here names, as far as that shows without one: no white-space beside
    an element, an empty-element tag for what has nothing in it, and characters as `escape_xmlcstring` has them.
    What no type has an encoding like is refused: a text beside an element that is none of its characters.
    White-space may be a string's, and stays where no element says otherwise. What nests in it is as deep as its
    sender chose, so that this has a stack of its own."""
    out: list[str] = []
    todo: list[Element | str] = [element]
    while todo:
        item = todo.pop()
        if isinstance(item, str):
            out.append(item)
            continue
        text, at, string = item.text, item.inner, all(map(_is_character, item.children))
        within: list[Element | str] = []
        for child in item.children:
            within += (_between(text, at, child.start, string), child)
            at = child.end
        within.append(_between(text, at, item.close, string))
        if within == [""]:
            out.append(f"<{item.name}/>")
        else:
            out.append(f"<{item.name}>")
            todo.append(f"</{item.name}>")
            todo += reversed(within)
    return "".join(out)


def _between(text: str, at: int, stop: int, string: bool) -> str:
    """What CXER has of the text from `at` to `stop`: a string's as it is, and between elements nothing."""
    if string:
        return escape_xmlcstring(_unescaped(text, at, stop))
    end = _SPACE.match(text, at, stop).end()
    if end != stop:
        raise _refused(text, end, "a text beside an element is part of no value")
    return ""


# --- clause 9 canonical spellings -------------------------------------------------------


def canonical_realnumber(value: float | Decimal) -> str:
    """§9.2.3-§9.2.5 — one non-zero integer digit, a trimmed fraction, `E`, no `+`, for a base-2
    value, a float, in the fewest digits that read back to it, and for a base-10 one, a Decimal.

    The fraction keeps at least one digit even when it is zero (§9.2.3 says so explicitly),
    so `1.0` is `1.0E0` and not `1E0`.
    """
    if value == 0:  # §9.2.1; minus zero is a value of its own, and `-0` is how it is read back
        return "-0" if math.copysign(1.0, value) < 0 else "0"
    negative, digits, exponent = base10_parts(
        value if isinstance(value, Decimal) else Decimal(repr(value))
    )
    # The scientific exponent is the one that leaves a single digit ahead of the point.
    body = f"{digits[0]}.{digits[1:] or '0'}E{exponent + len(digits) - 1}"
    return ("-" + body) if negative else body  # §9.2.5: no "+"


def _hold_notation(kind: Primitive, text: str) -> str:
    """`text`, once it is a value of `kind` (`values.text_violation`): XER carries a string, a time
    and an IRI as its characters, and the element could hold any, as `A` for a NumericString and
    `991331235959Z` for a UTCTime, which the octet rails refuse."""
    problem = text_violation(kind.universal, text)
    if problem:
        raise Asn1Error(f"{kind.name}: {problem}")
    return text


# --- encoding ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Opts:
    """The rules and the names of the types, carried together down the walk."""

    rules: XerRules = XerRules.CANONICAL
    names: XerTypeNames | None = None
    #: Of a CXER decode, and of the text that its document is held to (`spelling`).
    read: Read | None = field(default=None, compare=False)
    #: Whether this is in an open type or a string with a contents constraint (`beneath`).
    held: bool = False

    @property
    def syntax(self) -> str:
        return _syntax(self.rules)

    def beneath(self) -> "_Opts":
        """The same for what an open type or a string holds. A value has the DER of it, so the encoder and the decoder
        refuse there what has none (`_OF_DER`), which a document of its own may have."""
        return self if self.held else replace(self, held=True)


#: Why something is refused there that is legal by X.693.
_OF_DER = (
    "what an open type or a string holds is kept as its DER here, and DER has no octets of this"
)


def _no_octets(kind: Asn1Type, value) -> str:
    """Why DER has no octets of `value`, which is a time or the octets of an open type; "" where it has."""
    try:
        kind.encode(value)
    except Asn1Error as error:
        return f"{str(error).removeprefix(f'{kind.name}: ')}; {_OF_DER}"
    return ""


def _ordered(kind, rules: XerRules) -> tuple[Component, ...]:
    """The components in the order that the rules write them: a SEQUENCE's as they are defined, and so a SET's
    under BASIC-XER. Under CXER the root of a SET is in the canonical order of its tags (§9.6.1), and its
    extension additions follow as they are defined (§9.6.2), so that none can move what was there before it."""
    components = _flatten(kind.components)
    if rules is not XerRules.CANONICAL or not isinstance(kind, Set):
        return components
    root = sorted((c for c in components if not c.extension), key=canonical_rank)
    return tuple(root + [c for c in components if c.extension])


def _typed(name: str, kind: Asn1Type, value, opts: _Opts, node: Element | None = None) -> str:
    """The element `name` with `value` between its tags: an `XMLTypedValue` (X.680 §16.2), and a named value
    of a SEQUENCE, a SET or a CHOICE, or an item of a list, whose name is another (§25.18, §26.4, §29.11). One
    with nothing in it is an empty-element tag, which §9.1.4 asks of CXER."""
    body = _encode(kind, value, opts, node)
    return f"<{name}>{body}</{name}>" if body else f"<{name}/>"


def _encode(kind: Asn1Type, value, opts: _Opts, node: Element | None = None) -> str:
    """The `XMLValue` of `value` (X.680 §17.7), what is between the tags. Where a document is held to its
    canonical text (`opts.read`), `node` is the element there that `value` was read from, and what of it only a
    later version of its type names is written as it came."""
    if isinstance(kind, (Primitive, OpenType)):
        write = _encode_primitive if isinstance(kind, Primitive) else _encode_open_type
        if opts.read is None:
            return write(kind, value, opts)
        return or_mark(opts.read, write, kind, value, opts, node)
    if isinstance(kind, (Sequence, Set)):
        return _encode_components(kind, value, opts, node)
    if isinstance(kind, (SequenceOf, SetOf)):
        return _encode_list(kind, value, opts, node)
    if isinstance(kind, Choice):
        return _encode_choice(kind, value, opts, node)
    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("XER", kind, _encode, kind.resolved(), value, opts, node)
    raise Asn1Error(f"XER: no encoding for schema type {type(kind).__name__}")


def _encode_primitive(kind: Primitive, value, opts: _Opts, node: Element | None = None) -> str:
    universal = kind.universal

    if universal == Universal.BOOLEAN:  # §8.3.5
        if not isinstance(value, bool):
            raise Asn1Error(f"{kind.name}: expected bool, got {type(value).__name__}")
        return "<true/>" if value else "<false/>"

    if universal == Universal.INTEGER:  # §8.3.6, and no `-0` (X.680 §19.13)
        if isinstance(value, bool) or not isinstance(value, int):
            raise Asn1Error(f"{kind.name}: expected int, got {type(value).__name__}")
        return integer_text(value)

    if universal == Universal.ENUMERATED:  # §8.3.7
        return _encode_enumerated(kind, value, opts)

    if universal == Universal.REAL:
        return _encode_real(kind, value)

    if universal == Universal.NULL:
        require_null(value, kind.name)
        return ""  # X.680 §24.3: `empty`

    if universal == Universal.BIT_STRING:  # §8.3.9, §9.3
        return _encode_bitstring(kind, value, opts, node)

    if universal == Universal.OCTET_STRING:  # §9.4
        return _encode_octetstring(kind, value, opts, node)

    if universal in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):
        return _encode_oid(kind, value)

    if universal in _STRINGS or universal in _TIMES or universal in _IRIS:
        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
        _hold_notation(kind, value)
        if universal in _TIMES or (opts.rules is XerRules.CANONICAL and universal in _INSTANTS):
            return canonical_time(universal, value)  # §9.10, §9.11, §9.13
        if opts.held and universal in _INSTANTS and (why := _no_octets(kind, value)):
            raise Asn1Error(f"{kind.name}: {why}")
        return escape_xmlcstring(value) if universal in _STRINGS else value

    raise Asn1Error(f"XER: no XMLValue notation for UNIVERSAL {int(universal)} in this rail")


def _encode_enumerated(kind: Primitive, value, opts: _Opts) -> str:
    """§8.3.7 — the identifier of the item, as an empty element, one that a later version added among them (§8.6.4)."""
    items = kind.enum_items()
    if not items:
        raise Asn1Error(
            f"{kind.name}: ENUMERATED has no enumeration; XER encodes the enumeration "
            f"IDENTIFIER (X.680 20.8), which — unlike BER's value (X.690 8.4) — cannot "
            f"be derived from the number alone"
        )
    if isinstance(value, Later):
        return f"<{_later_name(kind, value, opts, (name for name, _number in items))}/>"
    if isinstance(value, str):
        if value not in {name for name, _number in items}:
            raise Asn1Error(f"{kind.name}: {value!r:.80} is not an enumeration identifier")
        return f"<{value}/>"
    if isinstance(value, bool) or not isinstance(value, int):
        raise Asn1Error(f"{kind.name}: expected int or str, got {type(value).__name__}")
    for name, number in items:
        if number == value:
            return f"<{name}/>"
    raise (OtherSyntax if kind.enum_extensible else Asn1Error)(
        f"{kind.name}: {value_shown(value)} names no enumeration item, and XER has no numeric "
        f"spelling to fall back to (X.680 20.8)"
    )


#: §8.3.8 — the real values that are no number, as the names of the elements that say them.
_SPECIAL_REALS: dict[str, float] = {
    "PLUS-INFINITY": float("inf"),
    "MINUS-INFINITY": float("-inf"),
    "NOT-A-NUMBER": float("nan"),
}


def _held_base(kind: Primitive, value: float | Decimal) -> float | Decimal:
    """A `realnumber` does not say its base: the type does (X.680 §21.8). A number of a base that no number of the
    type has would be read as another value, and is refused by the encoder and by the decoder."""
    bases = real_bases(kind.constraint)
    base = 10 if isinstance(value, Decimal) else 2
    if base not in bases and "*" in real_key(value):  # a zero has no base (§21.5 NOTE 2)
        raise Asn1Error(
            f"{kind.name}: {real_notation(value)} is a number of base {base}, and "
            f"{f'those of the type have base {max(bases)}' if bases else 'the type has none'} (X.680 21.8)"
        )
    return value


def _encode_real(kind: Primitive, value) -> str:
    """§9.2's normalized form is a `realnumber` (X.680 §12.9), and is written under both rules."""
    problem = real_violation(value)
    if problem:
        raise Asn1Error(f"REAL: {problem}")
    _held_base(kind, value)
    if isinstance(value, Decimal) or math.isfinite(value):
        return canonical_realnumber(value)
    return (
        "<NOT-A-NUMBER/>" if value != value else f"<{'PLUS' if value > 0 else 'MINUS'}-INFINITY/>"
    )


def _encode_contained(kind: Primitive, value, opts: _Opts, node: Element | None) -> str:
    """X.680 §22.11, §23.4: what a string with a contents constraint has in it, in the tags of its own type.

    The octets of such a string are an encoding by the rules that the string itself is written with (X.682
    §11.4). CXER writes the value that they are of (§9.3.1, §9.4), and so does this rail under BASIC-XER, which
    leaves a sender the digits of those octets too: of the text of an XML document, and never of the DER that
    the value model has there."""
    known = _known(kind, opts, node)
    if known is None:
        name = element_name(kind.contains, kind.reference, opts.names)
        known = name, kind.contains, contained_value(kind, value), None
    return _typed(*known[:3], opts.beneath(), known[3])


def _known(kind, opts: _Opts, node: Element | None):
    """The name, the type and the value of what a decoder has read at `node`, where `kind` holds another type's
    encoding, and the element that has them, or None (`Read.inside`)."""
    return opts.read.inside.get((id(node), id(kind))) if opts.read else None


def _encode_open_type(kind: OpenType, value, opts: _Opts, node: Element | None = None) -> str:
    """§8.5 with X.681 §14.6: the value in the tags of its own type, which is all that §9.12 leaves CXER. Without
    a type there are only octets, and BASIC-XER may write those as digits, which say nothing of the rules they
    are of (§8.5, NOTE): of a value that came by another rule, or whose type no table here tells. So it has the
    digits of DER's octets where what a later version added is in the value as DER had it, which says no name of it.

    An EXTERNAL's `single-ASN1-type` has the value alone under both rules (§8.4.5), and nothing tells its type."""
    known = _known(kind, opts, node)
    if known is not None:
        return _typed(*known[:3], opts, known[3])
    typed, basic = None, opts.rules is XerRules.BASIC
    try:
        typed = typed_value(kind, value)
    except Asn1Error:  # the octets are of another type than the one told (X.681 §12.9)
        given = value.given if isinstance(value, Placed) else value
        if not basic or isinstance(given, Contained):
            raise
    if typed is not None:
        name = element_name(typed[0], ways_told(kind, value)[0].reference, opts.names)
        try:
            return _typed(name, *typed, opts.beneath())
        except OtherSyntax:
            if not (basic and _has_der(kind, value)):
                raise
    elif not basic or kind is SINGLE_ASN1_TYPE:
        raise _no_type(kind)
    octets = open_octets(kind, value, BER)
    if opts.held and (why := _no_octets(kind, octets)):
        raise Asn1Error(f"{kind.name}: {why}")
    return _digits(kind, octets)


def _has_der(kind: OpenType, value) -> bool:
    try:
        return bool(open_octets(kind, value, BER))
    except OtherSyntax:
        return False


def _no_type(kind: OpenType) -> Asn1Error:
    clause = "8.4.5" if kind is SINGLE_ASN1_TYPE else "9.12"
    return Asn1Error(
        f"XER: {kind.name} is a value in the tags of its own type ({clause}), and nothing here tells "
        f"which type that is (X.682 10.19, X.680 51.6)"
    )


def _digits(kind: Asn1Type, octets: bytes) -> str:
    """The digits of an open type's octets, which are the encoding of a value and so never none."""
    if not octets:
        raise Asn1Error(f"{kind.name}: no octets are the encoding of no value (X.681 14)")
    return octets.hex().upper()


def _encode_bitstring(kind: Primitive, value, opts: _Opts, node: Element | None) -> str:
    if own_contents(kind):  # §9.3.1 with X.680 §22.11
        return _encode_contained(kind, value, opts, node)
    value = string_octets(kind, value, BER)
    if not isinstance(value, BitString):
        raise Asn1Error(f"{kind.name}: expected BitString, got {type(value).__name__}")
    if padding_set(value):
        raise Asn1Error(f"{kind.name}: a padding bit is set (X.690 11.2.1)")
    value = settled_bits(kind, value)
    if kind.named_bits and opts.rules is XerRules.CANONICAL:
        value = trimmed_bits(value)  # §9.3.2
    digits = value.octets.hex()  # X.680 §12.11's `xmlbstring`
    return bin(int("1" + digits, 16))[3 : 3 + value.bit_length] if digits else ""


def _encode_octetstring(kind: Primitive, value, opts: _Opts, node: Element | None) -> str:
    if own_contents(kind):  # §9.4 with X.680 §23.4
        return _encode_contained(kind, value, opts, node)
    value = string_octets(kind, value, BER)
    if not isinstance(value, (bytes, bytearray)):
        raise Asn1Error(f"{kind.name}: expected bytes, got {type(value).__name__}")
    return bytes(value).hex().upper()  # §9.4


def _encode_oid(kind: Primitive, value) -> str:
    """§9.8, §9.9: numbers alone, under BASIC-XER too, which has names for them as well (`_decode_primitive`)."""
    if isinstance(value, str):
        arcs = dotted_arcs(kind.name, value)
    elif isinstance(value, (tuple, list)):
        arcs = tuple(value)
    else:
        raise Asn1Error(f"{kind.name}: expected a tuple of arcs, got {type(value).__name__}")
    _hold_arcs(kind, arcs)
    return ".".join(map(integer_text, arcs))


def _hold_arcs(kind: Primitive, arcs: tuple) -> None:
    """The value a text spells is one of the type's, reading and writing (`oid_violation`)."""
    problem = oid_violation(arcs, relative=kind.universal == Universal.RELATIVE_OID)
    if problem:
        raise Asn1Error(f"{kind.name}: {problem}")


def _hold_components(kind, value: dict, later: bool = False) -> None:
    """What the components of a SEQUENCE or SET are held to together: the additions, with others of a later
    version there or not, and what §8.4 has of X.690 8.18 and X.691 29 for an EXTERNAL."""
    violation = additions_violation(kind, value, later) or external_violation(kind, value)
    if violation:
        raise Asn1Error(violation)


def _encode_components(kind, value, opts: _Opts, node: Element | None = None) -> str:
    """X.680 §25.18, §27.8: an element for each component, by the component's name and never its type's. So are
    the three types that are SEQUENCEs here: EMBEDDED PDV and CHARACTER STRING, as X.680 36.8 and 44.7 have it, and
    an EXTERNAL as the one of X.691 29.1, which §8.3.10 and §8.4.1 put in the place of X.680 37.5's (`pdv`).

    A component at its DEFAULT is written under CXER (§9.5, §9.6.3), but for those of `_left_out`, and not under
    BASIC-XER, which lets a sender do either. What a later version of the type added comes after this one's
    additions, in a document that has such (§8.6.2)."""
    components = _ordered(kind, opts.rules)
    unknown = unknown_components(components, require_components(kind, value))
    if unknown:
        raise Asn1Error(f"{kind.name}: unknown component(s) {value_shown(unknown)}")
    value = placed(kind, value, _PLACED[opts.rules])
    _hold_components(kind, value)
    there = None if node is None else {child.name: child for child in node.children}
    canonical = opts.rules is XerRules.CANONICAL
    left_out = _left_out(kind, value, there) if canonical and kind.extensible else ()
    parts: list[str] = []
    for comp in components:
        text = ""
        if comp.name in value:
            item = value[comp.name]
            if comp.name not in left_out and (canonical or not holds_default(comp, item)):
                text = _typed(
                    comp.name, comp.type, item, opts, there.get(comp.name) if there else None
                )
        elif comp.has_default:
            if canonical and comp.name not in left_out:
                text = _typed(comp.name, comp.type, comp.default, opts)
        elif not comp.optional:
            raise Asn1Error(f"{kind.name}: component {comp.name!r} is mandatory")
        parts.append(text)
    if there:
        known = {comp.name for comp in components}
        at = len(parts) if isinstance(kind, Set) else insertion_point(kind)
        parts[at:at] = [_written(child) for name, child in there.items() if name not in known]
    return "".join(parts)


def _left_out(kind, value: dict, there: dict[str, Element] | None) -> set[str]:
    """The extension additions with a DEFAULT that are not in the CXER of `value`, though §9.5 and §9.6.3 have an
    encoding of every component that has one. They are no components of the value's version of the type: each
    version has the additions of the one before it, so without a mandatory member a version bracket is not there
    (X.680 25.13), nor in a SEQUENCE anything after a mandatory addition that is not (25.15).

    `there`, the elements of a document, tells of a version that `value` does not show. Its sender knew every addition
    up to the last one that is in it, and where none of the rest is there, it may have known none of those."""
    out: set[str] = set()
    behind: list[str] = []  # the additions after the last one that is in the document
    lacking = False
    for comp in kind.components:
        if comp.group is None and not comp.extension:
            continue
        members = (comp,) if comp.group is None else comp.group
        names = [member.name for member in members]
        missing = any(
            member.name not in value and not (member.optional or member.has_default)
            for member in members
        )
        if lacking or missing:
            out.update(names)
        lacking = lacking or (missing and isinstance(kind, Sequence))
        behind = [] if there and any(name in there for name in names) else behind + names
    if there is not None and there.keys() <= {comp.name for comp in _flatten(kind.components)}:
        out.update(behind)
    return out


def _stands_alone(kind: Asn1Type) -> bool:
    """Whether an item of a list has no tags round its value, which is an element itself (X.680 Table 5): that
    of a CHOICE, and of a BOOLEAN or an ENUMERATED, since §8.3.5 and §8.3.7 leave those no other form. A NULL has
    no value to stand there, and is its type's name as an empty-element tag (§26.4)."""
    of = resolve(kind)
    return isinstance(of, Choice) or (
        isinstance(of, Primitive) and of.universal in (Universal.BOOLEAN, Universal.ENUMERATED)
    )


def _item_name(kind, names: XerTypeNames | None) -> str:
    """The tag name of a list's items: the identifier that names them, or the name of their type."""
    if (identifier := item_identifier(kind)) is not None:
        return identifier
    return element_name(kind.element, kind.reference, names)


def _encode_list(kind, value, opts: _Opts, node: Element | None = None) -> str:
    """X.680 §26.4, §28.3. The items of a SET OF are in any order under BASIC-XER, and under CXER in that of
    their texts by the numbers of the characters, a text before each that goes on after it (§9.7.2, §9.7.3): the
    order of Python's strings."""
    name, alone = _item_name(kind, opts.names), _stands_alone(kind.element)
    there = repeat(None) if node is None else node.children
    parts: list[str] = []
    for item, at in zip(require_items(kind, value), there):
        if alone:
            parts.append(_encode(kind.element, item, opts, at and at.alone()))
        else:
            parts.append(_typed(name, kind.element, item, opts, at))
    if isinstance(kind, SetOf) and opts.rules is XerRules.CANONICAL:
        parts.sort()
    return "".join(parts)


def _encode_choice(kind: Choice, value, opts: _Opts, node: Element | None = None) -> str:
    """X.680 §29.11 — an element of the alternative's name with its value."""
    if not (isinstance(value, tuple) and len(value) == 2):
        raise Asn1Error(
            f"{kind.name}: value must be an (alternative, value) pair, got {type(value).__name__}"
        )
    chosen, payload = value
    element = None if node is None else node.children[0]
    alternatives = _flatten(kind.alternatives)
    if isinstance(chosen, Later):  # §8.6.3, of an alternative that this version has no type for
        if element is not None:
            return _written(element)
        name = _later_name(kind, chosen, opts, (alt.name for alt in alternatives))
        return _later_element(kind, name, later_octets(kind, payload), opts)
    for alt in alternatives:
        if alt.name == chosen:
            return _typed(alt.name, alt.type, payload, opts, element)
    raise Asn1Error(f"{kind.name}: {value_shown(chosen)} is not an alternative")


def _later_name(kind, later: Later, opts: _Opts, ours) -> str:
    """The name that XER has for `later` of the CHOICE or the ENUMERATED `kind`, whose own names are `ours`."""
    hold_later(kind, later, opts.syntax, str, frozenset(ours))
    if not (re.fullmatch(_NAME, later.key) and _is_identifier(later.key)):
        raise Asn1Error(
            f"{kind.name}: {later}: it is no identifier, as each part of a type has (8.6)"
        )
    return later.key


def _later_element(kind: Choice, name: str, octets: bytes, opts: _Opts) -> str:
    """The text of `octets`, held to what a decoder of these rules has of an alternative that a later version added:
    the element of that `name` and nothing beside it, which under CXER is as `_written` has it."""
    try:
        node = parse(octets)
        text, canonical = node.text, _written(node)
    except Asn1Error as error:
        raise Asn1Error(f"{kind.name}: its octets are no element of XER: {error}") from None
    if node.name != name or node.whole != text:
        why = f"its octets are the element <{name:.80}> and nothing beside it"
    elif opts.rules is XerRules.CANONICAL and text != canonical:
        why = "its octets are the alternative's CXER, and these are not"
    else:
        return text
    raise Asn1Error(f"{kind.name}: {value_shown(name)} under {opts.syntax}: {why} (X.680 6)")


def _document_name(name: str | None, kind: Asn1Type, names: XerTypeNames | None) -> str:
    """The name of the document element (§8.3.1): of the type `name` that a caller gives, or the type's own."""
    return xml_type_name(kind, names) if name is None else _name_given(name)


@one_message
def encode_xer(
    kind: Asn1Type,
    value,
    *,
    name: str | None = None,
    rules: XerRules = XerRules.CANONICAL,
    names: XerTypeNames | None = None,
    prolog: bool = False,
) -> bytes:
    """Encode `value` as a complete XER encoding of `kind` (§8.1).

    The result is octets, the document in UTF-8: those are the encoding (§8.1.3), not the character string.

    `name` is the type reference that names the document element (§8.3); it defaults to the
    type's own name via `names`, falling back to X.680 Table 4.
    """
    if prolog and rules is XerRules.CANONICAL:
        raise Asn1Error("XER: CXER requires an empty XML prolog (9.1.1)")
    document = _typed(_document_name(name, kind, names), kind, value, _Opts(rules, names))
    return ((XML_PROLOG if prolog else "") + document).encode("utf-8")


# --- decoding ----------------------------------------------------------------------------


def _decode(node: Element, kind: Asn1Type, opts: _Opts):
    """The value of `kind` whose `XMLValue` is what the element `node` has between its tags."""
    if isinstance(kind, Primitive):
        return _decode_primitive(node, kind, opts)
    if isinstance(kind, (Sequence, Set)):
        return _decode_components(node, kind, opts)
    if isinstance(kind, (SequenceOf, SetOf)):
        return _decode_list(node, kind, opts)
    if isinstance(kind, Choice):
        return _decode_choice(node, kind, opts)
    if isinstance(kind, OpenType):
        return _decode_open_type(node, kind, opts)
    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("XER", kind, _decode, node, kind.resolved(), opts)
    raise Asn1Error(f"XER: no decoding for schema type {type(kind).__name__}")


def _elements(node: Element, kind: Asn1Type) -> list[Element] | tuple:
    """The elements in `node`, whose type has no text of its own: white-space alone is beside them."""
    at = node.inner
    for child in node.children:
        if at != child.start:
            _hold_white(node, kind, at, child.start)
        at = child.end
    if at != node.close:
        _hold_white(node, kind, at, node.close)
    return node.children


def _hold_white(node: Element, kind: Asn1Type, at: int, stop: int) -> None:
    end = _SPACE.match(node.text, at, stop).end()
    if end != stop:
        raise _refused(
            node.text,
            end,
            f"{kind.name}: a value of this type is elements alone, and {node.text[end : end + 24]!r} is text",
        )


def _only(node: Element, kind: Asn1Type, clause: str) -> Element:
    """The one element that a value of `kind` is."""
    elements = _elements(node, kind)
    if len(elements) != 1:
        raise _wrong(
            node, kind, f"a value of this type is one element, not {len(elements)} ({clause})"
        )
    return elements[0]


def _text(node: Element, kind: Asn1Type) -> str:
    """The text of a value that has no element in it, without the white-space round it (X.680 §16.2)."""
    if node.children:
        raise _wrong(node.children[0], kind, "an element is in a value that is a text alone")
    return node.text[node.inner : node.close].strip(_WHITE)


def _string(node: Element, kind: Asn1Type) -> str:
    """The characters of an `xmlcstring` (X.680 §12.15): all that is there, since white-space round it is its
    own (§41.9)."""
    out, at = [], node.inner
    for child in node.children:
        if not _is_character(child):
            raise _wrong(
                child, kind, f"{child.whole:.80} is no character of a string (X.680 12.15.5)"
            )
        out += (_unescaped(node.text, at, child.start), _CONTROL_CHARACTER[child.name])
        at = child.end
    out.append(_unescaped(node.text, at, node.close))
    return "".join(out)


def _empty_tag(element: Element, kind: Asn1Type, clause: str) -> str:
    """The name of an element that is itself the value, and is an empty-element tag in every spelling."""
    if element.inner != element.end:
        raise _wrong(
            element,
            kind,
            f"{element.tag} is an empty-element tag here, and no pair of tags ({clause})",
        )
    return element.name


#: X.680 §12.8, with the sign of §19.9; and §12.9, with that of §21.6. A digit 0 leads a number alone or
#: before a fraction that is not zero.
_NUMBER = re.compile("-?(?:0|[1-9][0-9]*)")
_REALNUMBER = re.compile(
    r"-?(?:0\.?|(?:0\.(?=0*[1-9])[0-9]+|[1-9][0-9]*(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?)"
)
_BITS, _HEXADECIMAL = re.compile("[01]*"), re.compile("(?:[0-9A-Fa-f]{2})*")
_WHITE_RUN = re.compile(f"[{_WHITE}]+")


def _decode_primitive(node: Element, kind: Primitive, opts: _Opts):
    universal = kind.universal

    if universal == Universal.BOOLEAN:  # §8.3.5
        name = _empty_tag(_only(node, kind, "8.3.5"), kind, "8.3.5")
        if name not in ("true", "false"):
            raise _wrong(node, kind, f"a value is <true/> or <false/>, not {name!r:.80} (8.3.5)")
        return name == "true"

    if universal == Universal.ENUMERATED:  # §8.3.7
        return _decode_enumerated(node, kind, opts)

    if universal == Universal.REAL:
        return _decode_real(node, kind)

    if universal in _STRINGS:  # X.680 §41.9
        text = _hold_notation(kind, _string(node, kind))
        if opts.held and universal in _INSTANTS and (why := _no_octets(kind, text)):
            raise _wrong(node, kind, why)
        return text

    if own_contents(kind):
        return _decode_contained(node, kind, opts)

    text = _text(node, kind)

    if universal == Universal.NULL:  # X.680 §24.3
        if text:
            raise _wrong(node, kind, f"a NULL has nothing in it, not {text!r:.80} (X.680 24.3)")
        return NULL

    if universal == Universal.INTEGER:  # §8.3.6
        if not _NUMBER.fullmatch(text) or text == "-0":
            raise _wrong(
                node, kind, f"{text!r:.80} is no XMLSignedNumber (X.680 12.8, 19.9, 19.13)"
            )
        return decimal_integer(text)

    if universal == Universal.BIT_STRING:
        return settled_bits(kind, _bits(node, kind, text))

    if universal == Universal.OCTET_STRING:
        return _octets(node, kind, text)

    if universal in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):
        relative = universal == Universal.RELATIVE_OID
        arcs = xml_arcs(kind.name, text, relative=relative)
        _hold_arcs(kind, arcs)
        # An `Oid` or `RelativeOid`, the value model's on every rail (see per.py's decoder).
        return RelativeOid(arcs) if relative else Oid(arcs)

    if universal in _IRIS:
        return _hold_notation(kind, xml_iri(text))

    if universal in _TIMES:
        return canonical_time(universal, _hold_notation(kind, text))

    raise Asn1Error(f"XER: no XMLValue notation for UNIVERSAL {int(universal)} in this rail")


def _decode_enumerated(node: Element, kind: Primitive, opts: _Opts):
    """§8.3.7. An item that a later version of the type added is its identifier (§8.6.4), which this version has no
    number for (`Later`)."""
    element = _only(node, kind, "8.3.7")
    name = _empty_tag(element, kind, "8.3.7")
    if not kind.enum_items():
        raise _wrong(
            element,
            kind,
            f"ENUMERATED has no enumeration, so {name!r:.80} names no value (X.680 20.8)",
        )
    for item, number in kind.enum_items():
        if item == name:
            return number
    if not kind.enum_extensible or not _is_identifier(name):
        raise _wrong(element, kind, f"{name!r:.80} is not an enumeration identifier")
    return Later(opts.syntax, name)


def _is_identifier(name: str) -> bool:
    """Whether the name of an element is an `identifier` (X.680 §12.3), as what a later version adds has."""
    return "a" <= name[0] <= "z"


def _decode_real(node: Element, kind: Primitive) -> float | Decimal:
    if node.children:  # §8.3.8
        name = _empty_tag(_only(node, kind, "8.3.8"), kind, "8.3.8")
        if name not in _SPECIAL_REALS:
            raise _wrong(node, kind, f"{name!r:.80} is not an XMLSpecialRealValue (X.680 21.6)")
        return _SPECIAL_REALS[name]
    text = _text(node, kind)
    if not _REALNUMBER.fullmatch(text):
        raise _wrong(node, kind, f"{text!r:.80} is not a realnumber (X.680 12.9)")
    base2 = real_bases(kind.constraint) == {2}
    return _held_base(kind, binary64(text) if base2 else base10_value(text))


def _bits(node: Element, kind: Asn1Type, text: str) -> BitString:
    """X.680 §12.11's `xmlbstring`, white-space in it and all."""
    bits = _WHITE_RUN.sub("", text)
    if not _BITS.fullmatch(bits):
        raise _wrong(node, kind, f"{text!r:.80} is not an xmlbstring (X.680 12.11)")
    unused = -len(bits) % 8
    octets = int(bits or "0", 2) << unused
    return BitString(octets.to_bytes((len(bits) + unused) // 8, "big"), unused)


def _octets(node: Element, kind: Asn1Type, text: str) -> bytes:
    """X.680 §12.13's `xmlhstring`, white-space in it and all, of whole octets."""
    digits = _WHITE_RUN.sub("", text)
    if not _HEXADECIMAL.fullmatch(digits):
        raise _wrong(node, kind, f"{text!r:.80} is not an xmlhstring of whole octets (X.680 12.13)")
    return bytes.fromhex(digits)


def _reader(node: Element, kind, inner: Element, opts: _Opts):
    """What reads `inner`, the element in `node` that has the value which `kind`, a string or an open type,
    holds, as one of the type that it is told. A CXER decode keeps note of it (`Read.inside`)."""

    def read(of: Asn1Type, ways: tuple):
        names = [element_name(way.type, way.reference, opts.names) for way in ways]
        if inner.name not in names:
            raise _wrong(
                inner, kind, f"a value of the type here is in <{names[0]}>, and this is {inner.tag}"
            )
        value = _decode(inner, of, opts.beneath())
        if opts.read:
            opts.read.inside[id(node), id(kind)] = (names[0], of, value, inner)
        return value

    return read


def _decode_contained(node: Element, kind: Primitive, opts: _Opts):
    """What a string with a contents constraint has in it: a value in the tags of its type (X.680 §22.11, §23.4),
    or the digits of the octets that are the encoding of one, here the text of an XML document (X.682 §11.4).

    The value model has the octets of that value in DER, whatever its text was, or the value itself (`from_contents`)."""
    if node.children:
        return from_contents(kind, _reader(node, kind, _only(node, kind, "X.682 11.4"), opts))
    text = _text(node, kind)
    if kind.universal == Universal.OCTET_STRING:
        octets = _octets(node, kind, text)
    else:
        bits = _bits(node, kind, text)
        if bits.unused:
            raise _wrong(node, kind, "a complete encoding is whole octets (X.682 11.4)")
        octets = bits.octets

    def read(of: Asn1Type, ways: tuple):
        name = element_name(of, ways[0].reference, opts.names)
        try:
            inner = _document(octets, of, name)
            return _decode(inner, of, replace(opts, read=None, held=True))
        except Asn1Error as error:
            why = f"in its octets, the text of what it contains (X.682 11.4): {error}"
            raise _wrong(node, kind, why) from None

    return from_contents(kind, read)


def _decode_open_type(node: Element, kind: OpenType, opts: _Opts):
    """X.681 §14.6: a value in the tags of its type, which its constraint names or the components around the open
    type tell once they are read, or the digits of octets, which stay what they are."""
    if not node.children and kind is not SINGLE_ASN1_TYPE:
        octets = _octets(node, kind, _text(node, kind))
        if not octets:
            raise _wrong(node, kind, "no octets are the encoding of no value (X.681 14)")
        if opts.held and (why := _no_octets(kind, octets)):
            raise _wrong(node, kind, why)
        return octets
    inner = _only(node, kind, "X.681 14.6")

    def untold(error: Asn1Error | None):
        raise error or _wrong(
            inner, kind, f"nothing here tells which type {inner.tag} has a value of (X.682 10.19)"
        )

    return from_open(kind, _reader(node, kind, inner, opts), untold)


def _hold_unknown(element: Element, kind: Asn1Type) -> None:
    """An element that this version of `kind` does not name, from a later one (§8.6). Nothing here tells of which
    type it is, but it is named by an `identifier`, and is the encoding of some type's value (`_written`)."""
    if not kind.extensible:
        raise _wrong(
            element, kind, f"{element.tag} is none of its parts, and it has no extension marker"
        )
    if not _is_identifier(element.name):
        raise _wrong(
            element, kind, f"{element.tag} is no identifier, as each part of a type has (8.6)"
        )
    _written(element)


def _decode_component(element: Element, comp: Component, opts: _Opts):
    def read(held: bool):
        here = opts if held is opts.held else replace(opts, held=held)
        return _decode(element, comp.type, here)

    return held_component(comp, opts.held, read)


def _decode_components(node: Element, kind, opts: _Opts) -> dict:
    """A SEQUENCE's components in their order (X.680 §25.20), and a SET's in any (§27.8). An element that no component
    is named by is an addition of a later version, which this one passes over (§8.6.1, §8.6.2): in a SEQUENCE where
    those begin that this version knows none of (`insertion_point`)."""
    components = _flatten(kind.components)
    places = {comp.name: place for place, comp in enumerate(components)}
    later = len(components) if isinstance(kind, Set) else insertion_point(kind)
    out: dict = {}
    seen: set[str] = set()
    at = 0  # of a SEQUENCE: before which place no element can come any more
    for element in _elements(node, kind):
        name = element.name
        if name in seen:
            raise _wrong(element, kind, f"{element.tag} is there twice")
        seen.add(name)
        place = places.get(name)
        if place is None:
            _hold_unknown(element, kind)
        if isinstance(kind, Sequence):
            here = later if place is None else place
            if here < at:
                raise _wrong(
                    element, kind, f"{element.tag} is out of the order of the type (X.680 25.20)"
                )
            at = here if place is None else here + 1
        if place is not None:
            out[name] = _decode_component(element, components[place], opts)
    for comp in components:
        if comp.name in out:
            continue
        if comp.has_default:
            out[comp.name] = comp.default  # X.680 §25.12
        elif not comp.optional:
            raise _wrong(node, kind, f"mandatory component {comp.name!r} is missing (X.680 25.20)")
    opened(kind, out, TEXT)
    _hold_components(kind, out, not seen <= places.keys())
    return out


def _decode_list(node: Element, kind, opts: _Opts) -> list:
    items = _elements(node, kind)
    if _stands_alone(kind.element):
        return [_decode(item.alone(), kind.element, opts) for item in items]
    name = _item_name(kind, opts.names)
    null = getattr(resolve(kind.element), "universal", None) == Universal.NULL
    for item in items:
        if item.name != name:
            raise _wrong(
                item, kind, f"each item is a <{name}>, and this is {item.tag} (X.680 26.9, 26.10)"
            )
        if null:
            _empty_tag(item, kind, "X.680 26.4")
    return [_decode(item, kind.element, opts) for item in items]


def _decode_choice(node: Element, kind: Choice, opts: _Opts) -> tuple:
    """X.680 §29.11. Of an alternative that a later version added (§8.6.3) the value has the element as it came
    (`Later`): nothing here can read it."""
    element = _only(node, kind, "X.680 29.11")
    for alt in _flatten(kind.alternatives):
        if alt.name == element.name:
            return alt.name, _decode(element, alt.type, opts)
    _hold_unknown(element, kind)
    return Later(opts.syntax, element.name), element.whole.encode("utf-8")


@one_message
def decode_xer(
    data: bytes | str,
    kind: Asn1Type,
    *,
    name: str | None = None,
    rules: XerRules = XerRules.CANONICAL,
    names: XerTypeNames | None = None,
) -> object:
    """Decode a complete XER encoding of `kind` (§8.1.1).

    `rules` selects what the decoder accepts: BASIC every text that clause 8 leaves a sender, CXER's among them,
    and CANONICAL that one alone.
    """
    value, hold = read_document(data, kind, rules, names, name)
    value = finished(kind, value, TEXT)
    hold(value)
    return value


def _document(data: bytes | str, kind: Asn1Type, name: str) -> Element:
    """The document element of `data`, which has the `name` of the type (§8.3.1)."""
    node = parse(data)
    if node.name != name:
        raise _wrong(node, kind, f"the document element is {node.tag}, and not <{name}> (8.3.1)")
    return node


def read_document(
    data: bytes | str,
    kind: Asn1Type,
    rules: XerRules,
    names: XerTypeNames | None = None,
    name: str | None = None,
) -> tuple[object, Callable[[object], None]]:
    """The value of an XER encoding of `kind`, with what waits for components around it `Unread`, and
    what refuses it, once that is read, where CXER writes the value in another way."""
    expected = _document_name(name, kind, names)
    node = _document(data, kind, expected)
    opts = _Opts(rules, names, Read() if rules is XerRules.CANONICAL else None)

    def hold(value) -> None:
        if opts.read:
            again = _typed(expected, kind, value, opts, node)
            hold_spelling("XER", "CXER", again, node.text, opts.read)

    return _decode(node, kind, opts), hold


def _as_carrier(rules: XerRules, reference: str | None = None) -> Carrier:
    """The rules for what a string contains, whose document is named as the type is written in the constraint."""

    def write(kind: Asn1Type, value) -> bytes:
        return encode_xer(kind, value, name=element_name(kind, reference), rules=rules)

    def read(kind: Asn1Type, octets: bytes):
        return read_document(octets, kind, rules, name=element_name(kind, reference))

    within = _PLACED[rules]
    return within._replace(
        name=_syntax(rules),
        contents=within,
        written=write,
        read=read,
        called=lambda reference: _as_carrier(rules, reference),
    )


#: The two by their object identifiers, as ENCODED BY names one (X.682 11.6).
CARRIERS = {oid: _as_carrier(rules) for rules, oid in XER_OIDS.items()}


__all__ = [
    "ASN1_NAMESPACE",
    "ASN1_NAMESPACE_OID",
    "BASIC_XER_OID",
    "CANONICAL_XER_OID",
    "EXTENDED_XER_OID",
    "Element",
    "XER_OIDS",
    "XML_PROLOG",
    "XerRules",
    "XerTypeNames",
    "canonical_realnumber",
    "decode_xer",
    "element_name",
    "encode_xer",
    "escape_xmlcstring",
    "parse",
    "rules_oid",
    "scan_tag",
    "xml_type_name",
]
