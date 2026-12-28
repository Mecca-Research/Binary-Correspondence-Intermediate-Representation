"""The encoding classes that ECN has built in: Rec. ITU-T X.692 (02/2021) 8.5, 11.2 and 16.1.14.

A built-in class is primitive, which only an object of its own class can encode, or it stands for another
one: `#INTEGER` for `#INT`, `#SEQUENCE` for `#CONCATENATION`. The class at the end of that chain gives the
category, and the category says which objects a class may have and where its name may stand. Three classes
are neither: `#CHARACTER-STRING`, `#EMBEDDED-PDV` and `#EXTERNAL` stand for the structures of the types that
X.680 associates with them (11.4.3).

BCIR's own classes (`ecn_bcir`) are not X.692's; a module may name one only where its reader was told so."""

from __future__ import annotations

from .tags import Universal

#: The primitive class of each category (16.1.14).
PRIMITIVE = {
    "#ALTERNATIVES": "alternatives",
    "#BITS": "bitstring",
    "#BOOL": "boolean",
    "#CHARS": "characterstring",
    "#CONCATENATION": "concatenation",
    "#CONDITIONAL-INT": "procedure",
    "#CONDITIONAL-REPETITION": "procedure",
    "#INT": "integer",
    "#NUL": "null",
    "#OBJECT-IDENTIFIER": "objectidentifier",
    "#OCTETS": "octetstring",
    "#OPEN-TYPE": "opentype",
    "#OPTIONAL": "optionality",
    "#OUTER": "procedure",
    "#PAD": "pad",
    "#REAL": "real",
    "#REPETITION": "repetition",
    "#TAG": "tag",
    "#TIME": "time",
    "#TRANSFORM": "procedure",
}

#: The class of each character string type: all of them stand for `#CHARS`.
STRING_CLASS = {
    Universal.OBJECT_DESCRIPTOR: "#ObjectDescriptor",
    Universal.UTF8_STRING: "#UTF8String",
    Universal.NUMERIC_STRING: "#NumericString",
    Universal.PRINTABLE_STRING: "#PrintableString",
    Universal.TELETEX_STRING: "#TeletexString",
    Universal.VIDEOTEX_STRING: "#VideotexString",
    Universal.IA5_STRING: "#IA5String",
    Universal.UTC_TIME: "#UTCTime",
    Universal.GENERALIZED_TIME: "#GeneralizedTime",
    Universal.GRAPHIC_STRING: "#GraphicString",
    Universal.VISIBLE_STRING: "#VisibleString",
    Universal.GENERAL_STRING: "#GeneralString",
    Universal.UNIVERSAL_STRING: "#UniversalString",
    Universal.BMP_STRING: "#BMPString",
}

#: What each built-in class that is not primitive stands for (11.2.2, 16.1.14).
DERIVED = {
    "#BIT-STRING": "#BITS",
    "#BOOLEAN": "#BOOL",
    "#CHOICE": "#ALTERNATIVES",
    "#ENUMERATED": "#INT",
    "#INTEGER": "#INT",
    "#NULL": "#NUL",
    "#OCTET-STRING": "#OCTETS",
    "#RELATIVE-OID": "#OBJECT-IDENTIFIER",
    "#SEQUENCE": "#CONCATENATION",
    "#SEQUENCE-OF": "#REPETITION",
    "#SET": "#CONCATENATION",
    "#SET-OF": "#REPETITION",
    "#DATE": "#TIME",
    "#DATE-TIME": "#TIME",
    "#DURATION": "#TIME",
    "#TIME-OF-DAY": "#TIME",
    **{name: "#CHARS" for name in STRING_CLASS.values()},
}

#: The classes whose structures are those of X.680's associated types (11.4.3).
ASSOCIATED = ("#CHARACTER-STRING", "#EMBEDDED-PDV", "#EXTERNAL")

#: `#ENCODINGS` governs an encoding object set (18.1.2). It is a reserved name (8.5) and no class.
ENCODINGS = "#ENCODINGS"

#: Every reserved class name (8.5).
BUILTIN = frozenset((*PRIMITIVE, *DERIVED, *ASSOCIATED))
RESERVED_CLASSES = BUILTIN | {ENCODINGS}

#: BCIR's own classes and their categories (`ecn_bcir`). X.692 has none of them.
OWN = {"#BCIR-CHECKSUM": "checksum"}

#: The categories of the classes that are fields of an encoding (16.1.7), and those that build structures.
BITFIELD = frozenset(
    """null boolean integer bitstring octetstring characterstring pad objectidentifier opentype real time
    structure checksum""".split()
)
CONSTRUCTOR = frozenset(("alternatives", "concatenation", "repetition"))

#: The built-in classes that take bounds, and those that take a size, where they stand as a field (16.2.6).
BOUNDED = frozenset(("#INT", "#INTEGER", "#ENUMERATED"))
SIZED = frozenset(
    ("#BITS", "#OCTETS", "#CHARS", "#BIT-STRING", "#OCTET-STRING", *STRING_CLASS.values())
) - {"#GeneralizedTime", "#UTCTime"}


def primitive(name: str) -> str:
    """The primitive class that a built-in class stands for."""
    return DERIVED.get(name, name)


def category(name: str) -> str:
    """The category of a built-in class (16.1.14)."""
    return OWN.get(name) or PRIMITIVE.get(primitive(name), "structure")


__all__ = [
    "ASSOCIATED",
    "BITFIELD",
    "BOUNDED",
    "BUILTIN",
    "CONSTRUCTOR",
    "DERIVED",
    "ENCODINGS",
    "OWN",
    "PRIMITIVE",
    "RESERVED_CLASSES",
    "SIZED",
    "STRING_CLASS",
    "category",
    "primitive",
]
