"""X.692 (02/2021) 18.2, the built-in encoding object sets: X.690 clause 9 octet by octet, which no other rail of BCIR
writes, and structures that no type generated beside the types that they correspond to.

`CANONICAL` has the clause of X.690, the body of an ASN.1 module, values of its type Load with the octets that CER has for
them, worked out by hand, and octets that are no encoding by CER, with a part of the refusal. `ALIKE` has a structure and
a type, and values that both take. The names and values are our own."""

from __future__ import annotations

from typing import NamedTuple

from bcir.asn1.codec import NULL, Oid
from bcir.asn1.values import BitString


class Canonical(NamedTuple):
    clause: str
    types: str
    values: tuple = ()
    unread: tuple = ()
    #: What the module says of tags.
    tags: str = "AUTOMATIC"


_A, _B = "61" * 1000, "aa" * 999
_CLASS = (
    "CL ::= CLASS { &id INTEGER, &V } WITH SYNTAX { ID &id IS &V } "
    "S CL ::= { {ID 1 IS SEQUENCE { a BOOLEAN }} | {ID 2 IS BOOLEAN}, ... } "
)
_LENGTHS = "the indefinite form of the length"
_SERIES = "one primitive encoding of at most 1000 contents octets, or a series of such"

CANONICAL = (
    # 9.1: what is constructed has the indefinite form, and what is primitive the fewest octets
    Canonical("9.1", "Load ::= SEQUENCE { a BOOLEAN, b INTEGER DEFAULT 5 }",
              (({"a": True, "b": 6}, "3080 8001ff 810106 0000"), ({"a": False, "b": 5}, "3080 800100 0000")),
              (("3006 8001ff 810106", _LENGTHS), ("3080 808101ff 0000", _LENGTHS), ("3080 800101 0000", "X.690 11.1"),
               ("3080 8001ff 810105 0000", "equal to its DEFAULT"), ("3080 8001ff", "not terminated"))),
    Canonical("9.1", "Load ::= [5] EXPLICIT CHOICE { a [0] INTEGER, b [1] EXPLICIT NULL }",
              ((("a", 3), "a580 800103 0000"), (("b", NULL), "a580 a180 0500 0000 0000")),
              (("a503 800103", _LENGTHS), ("a580 a102 0500 0000", _LENGTHS)), "IMPLICIT"),
    Canonical("9.1", "Load ::= SEQUENCE { a INTEGER, ... }", (({"a": 1}, "3080 800101 0000"),),
              (("3080 800101 a203 800101 0000", _LENGTHS), ("3080 800101 6280 2480 0401 61 0401 62 0000 0000 0000", _SERIES))),
    # 9.2: strings of more than 1000 contents octets
    Canonical("9.2", "Load ::= OCTET STRING",
              ((b"a" * 1000, f"048203e8 {_A}"), (b"a" * 1001, f"2480 048203e8 {_A} 040161 0000"),
               (b"a" * 2000, f"2480 048203e8 {_A} 048203e8 {_A} 0000"), (b"", "0400")),
              ((f"048203e9 {_A} 61", _SERIES), ("2480 040161 0000", _SERIES), ("2480 0000", _SERIES),
               (f"2480 040161 048203e8 {_A} 0000", _SERIES), (f"2480 048203e8 {_A} 0400 0000", _SERIES),
               (f"2480 048203e8 {_A} 0c0161 0000", _SERIES), (f"2480 048203e8 {_A} 2480 040161 0000 0000", _SERIES),
               (f"248203ef 048203e8 {_A} 040161", _LENGTHS))),
    Canonical("9.2", "Load ::= UTF8String", (("a" * 1001, f"2c80 048203e8 {_A} 040161 0000"),),
              ((f"2c80 0c8203e8 {_A} 0c0161 0000", _SERIES),)),
    Canonical("9.2", "Load ::= [APPLICATION 3] OCTET STRING", ((b"a" * 1001, f"6380 048203e8 {_A} 040161 0000"),),
              (), "IMPLICIT"),
    Canonical("9.2", "Load ::= INTEGER", ((int("61" * 1001, 16), f"028203e9 {_A} 61"),)),
    # each part of a BIT STRING has the number of its unused bits, and only the last has any
    Canonical("9.2", "Load ::= BIT STRING",
              ((BitString(b"\xaa" * 999, 0), f"038203e8 00 {_B}"), (BitString(b"\xaa" * 1000, 1), f"2380 038203e8 00 {_B} 030201aa 0000"),
               (BitString(b"\xaa" * 1998, 0), f"2380 038203e8 00 {_B} 038203e8 00 {_B} 0000")),
              ((f"2380 038203e8 01 {_B} 030201aa 0000", _SERIES), (f"2380 038203e8 00 {_B} 030100 0000", _SERIES),
               ("2380 030200aa 0000", _SERIES), (f"2380 038203e8 00 {_B} 040201aa 0000", _SERIES))),
    # 9.3: a SET by its tags, an untagged CHOICE by the least one in it, whichever it has
    Canonical("9.3", "Load ::= SET { a [3] INTEGER, b [1] CHOICE { c [2] INTEGER, d [4] INTEGER }, "
                     "e CHOICE { f CHOICE { g [5] INTEGER, h [6] INTEGER }, i CHOICE { j [0] INTEGER } } }",
              (({"a": 1, "b": ("d", 2), "e": ("f", ("h", 3))}, "3180 860103 a180 840102 0000 830101 0000"),
               ({"a": 1, "b": ("d", 2), "e": ("i", ("j", 3))}, "3180 800103 a180 840102 0000 830101 0000")),
              (("3180 a180 840102 0000 830101 860103 0000", "'e' stands behind a component of a greater tag"),
               ("3180 860103 830101 a180 840102 0000 0000", "'b' stands behind a component of a greater tag")), "IMPLICIT"),
    # its letter has every alternative of the type, those too that were added
    Canonical("9.3", "Load ::= SET { a [3] INTEGER, e CHOICE { f [5] INTEGER, ..., g [1] INTEGER } }",
              (({"a": 1, "e": ("f", 2)}, "3180 850102 830101 0000"),),
              (("3180 830101 850102 0000", "'e' stands behind a component of a greater tag"),), "IMPLICIT"),
    # 11.6: the elements of a SET OF by their encodings, which are those of CER
    Canonical("11.6", "Load ::= SET OF OCTET STRING", (([b"b", b"a" * 1001], f"3180 040162 2480 048203e8 {_A} 040161 0000 0000",
                                                        [b"b", b"a" * 1001]),),
              ((f"3180 2480 048203e8 {_A} 040161 0000 040162 0000", "element 1 is before one that comes first"),)),
    # what stands in a value is CER's too, unless an object identifier says another rule
    Canonical("X.682 11.4", "Load ::= OCTET STRING (CONTAINING SEQUENCE { a BOOLEAN })",
              ((bytes.fromhex("30038001ff"), "0407 3080 8001ff 0000"),), (("0405 3003 8001ff", _LENGTHS),)),
    Canonical("X.682 11.6", "Load ::= OCTET STRING (CONTAINING SEQUENCE { a BOOLEAN } ENCODED BY {2 1 2 1})",
              ((bytes.fromhex("30038001ff"), "0405 3003 8001ff"),)),
    Canonical("X.681 14", _CLASS + "Load ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) }",
              (({"i": 1, "v": bytes.fromhex("30038001ff")}, "3080 800101 a180 3080 8001ff 0000 0000 0000"),
               ({"i": 2, "v": bytes.fromhex("0101ff")}, "3080 800102 a180 0101ff 0000 0000"),
               # of a type that no table tells: the octets of the rule itself
               ({"i": 3, "v": bytes.fromhex("30800000")}, "3080 800103 a180 30800000 0000 0000")),
              (("3080 800102 a180 020105 0000 0000", "no encoding by CER of BOOLEAN"),
               ("3080 800103 a180 3000 0000 0000", _LENGTHS))),
    Canonical("11.5", _CLASS + "Load ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) DEFAULT SEQUENCE { a BOOLEAN }:{a TRUE} }",
              (({"i": 1, "v": bytes.fromhex("30038001ff")}, "3080 800101 0000"),
               ({"i": 1, "v": bytes.fromhex("3003800100")}, "3080 800101 a180 3080 800100 0000 0000 0000")),
              (("3080 800101 a180 3080 8001ff 0000 0000 0000", "equal to its DEFAULT"),)),
)  # fmt: skip


class Alike(NamedTuple):
    structure: str
    kind: str
    values: tuple
    #: Whether BER, CER and DER have it as well: a textual tag that no type gave is for the order alone (18.2.3).
    tagged: bool = False


ALIKE = (
    Alike("#SEQUENCE { a #BOOLEAN, b #INTEGER (0..7) OPTIONAL-ENCODING #OPTIONAL, c #NULL }",
          "SEQUENCE { a BOOLEAN, b INTEGER (0..7) OPTIONAL, c NULL }",
          ({"a": True, "b": 5, "c": NULL}, {"a": False, "c": NULL})),
    Alike("#CHOICE { a #OCTET-STRING, b #BOOLEAN, c #INTEGER (0..7) }", "CHOICE { a OCTET STRING, b BOOLEAN, c INTEGER (0..7) }",
          (("a", b"\x01"), ("b", True), ("c", 5))),
    Alike("#SET { a #OCTET-STRING (SIZE (2)), b #INTEGER, c #BIT-STRING (SIZE (0..3)) }",
          "SET { a OCTET STRING (SIZE (2)), b INTEGER, c BIT STRING (SIZE (0..3)) }",
          ({"a": b"\x01\x02", "b": -4, "c": BitString(b"\xa0", 5)},)),
    Alike("#SET { a [#TAG(3)] #BOOLEAN, b [#TAG(1)] #BOOLEAN }", "SET { a [3] BOOLEAN, b [1] BOOLEAN }",
          ({"a": True, "b": False},), True),
    Alike("#CHOICE { a [#TAG(3)] #BOOLEAN, b [#TAG(1)] #NULL }", "CHOICE { a [3] BOOLEAN, b [1] NULL }",
          (("a", True), ("b", NULL)), True),
    Alike("#SEQUENCE-OF { #INTEGER (0..7) } (SIZE (0..3))", "SEQUENCE (SIZE (0..3)) OF INTEGER (0..7)", ([], [1, 7])),
    Alike("#SET-OF { #OCTET-STRING }", "SET OF OCTET STRING", ([b"\x01", b"\x02\x03"],)),
    Alike("#SEQUENCE { r #REAL, o #OBJECT-IDENTIFIER, s #UTF8String, n #NumericString (SIZE (3)) }",
          "SEQUENCE { r REAL, o OBJECT IDENTIFIER, s UTF8String, n NumericString (SIZE (3)) }",
          ({"r": 0.5, "o": Oid((2, 1, 7)), "s": "q", "n": "1 2"},)),
    Alike("#SEQUENCE { a #BOOLEAN, n #Load OPTIONAL-ENCODING #OPTIONAL }", "SEQUENCE { a BOOLEAN, n Load OPTIONAL }",
          ({"a": True, "n": {"a": False}},)),
)  # fmt: skip

#: What a structure without a type does not say (18.2.3), with the sets that ask for it.
UNLIKE = (
    ("#ENUMERATED", "PER-BASIC-ALIGNED", "no enumeration is known for this #ENUMERATED"),
    ("#CHOICE { a #BOOLEAN, b #BOOLEAN }", "PER-BASIC-UNALIGNED", "they have not each one of its own"),
    ("#SET { a [#TAG(1)] #BOOLEAN, b [#TAG(1)] #NULL }", "PER-CANONICAL-ALIGNED", "they have not each one of its own"),
    ("#SEQUENCE { a [#TAG(1)] #BOOLEAN }", "DER", "BER, CER and DER ask for more than the number of the tag"),
)  # fmt: skip
