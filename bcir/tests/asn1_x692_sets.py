"""X.692 (02/2021) 18.2, the built-in encoding object sets: X.690 clause 9 octet by octet, which no other rail of BCIR
writes, and structures that no type generated beside the types that they correspond to.

`CANONICAL` has the clause of X.690, the body of an ASN.1 module, values of its type Load with the octets that CER has for
them, worked out by hand, values that have none, and octets that are no encoding by CER, with a part of the refusal.
`EDGES` has types that a random one seldom is, each with values and with octets that every rule reads or refuses by
itself. `ALIKE` has a structure and a type, and values that both take. The names and values are our own."""

from __future__ import annotations

from typing import NamedTuple

from bcir.asn1.codec import NULL, Oid
from bcir.asn1.schema import Later
from bcir.asn1.tags import Tag, TagClass
from bcir.asn1.values import BitString


class Canonical(NamedTuple):
    clause: str
    types: str
    values: tuple = ()
    unread: tuple = ()
    #: What the module says of tags.
    tags: str = "AUTOMATIC"
    unwritten: tuple = ()
    #: Encodings of a later version, with the values that this one reads.
    later: tuple = ()


_A, _B = "61" * 1000, "aa" * 999
_CLASS = (
    "CL ::= CLASS { &id INTEGER, &V } WITH SYNTAX { ID &id IS &V } "
    "S CL ::= { {ID 1 IS SEQUENCE { a BOOLEAN }} | {ID 2 IS BOOLEAN}, ... } "
)
_WIDER = "Load ::= SET { a [3] INTEGER, e CHOICE { f [5] INTEGER, ... } }"
_SET = Later("CER", Tag(TagClass.UNIVERSAL, 17, True))


def _later(number: int, constructed: bool = False) -> Later:
    """What CER calls an alternative that a later version added with a context tag."""
    return Later("CER", Tag(TagClass.CONTEXT, number, constructed))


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
    # an addition of a later version is held to what its tags say of it: a string, a BOOLEAN; a SET's order is its type's
    Canonical("9.2, 11.1", "Load ::= SEQUENCE { a INTEGER, ... }", (),
              (("3080 800101 a280 010101 0000 0000", "X.690 11.1"),), unwritten=(({"a": 1, "z": 2}, "unknown component(s) ['z']"),),
              later=tuple((f"3080 800101 {one} 0000", {"a": 1}) for one in (
                  "a480 0101ff 0000", "a280 3080 0101ff 0000 0000", "a280 3180 a280 0101ff 0000 810101 0000 0000",
                  f"a280 3180 0c0161 2480 048203e8 {_A} 040161 0000 0000 0000", "a280 a480 040161 040162 0000 0000"))),
    Canonical("9.1", "Load ::= SEQUENCE { a BOOLEAN, b INTEGER, ..., c BOOLEAN, d BOOLEAN }", (),
              unwritten=(({"a": True}, "component 'b' is mandatory"), ({"a": True, "b": 1, "d": True}, "'d' is present without 'c'"))),
    Canonical("9.1, 8.18.4", "Load ::= EXTERNAL", (({"indirect-reference": 3, "encoding": ("octet-aligned", b"a")}, "2880 020103 810161 0000"),),
              (("2880 810161 0000", "has a direct-reference, an indirect-reference or both"),),
              unwritten=(({"encoding": ("octet-aligned", b"a")}, "has a direct-reference, an indirect-reference or both"),)),
    Canonical("9.1", "Load ::= CHOICE { a BOOLEAN }", unwritten=((("b", True), "'b' is not an alternative"),)),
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
    Canonical("9.2", "Load ::= [5] OCTET STRING", ((b"a", "a580 040161 0000"), (b"a" * 1001, f"a580 2480 048203e8 {_A} 040161 0000 0000")),
              (("a580 2480 040161 0000 0000", _SERIES),), "EXPLICIT"),
    # what stands behind a component is not taken for one before it
    Canonical("9.2", "Load ::= SEQUENCE { a SEQUENCE OF INTEGER OPTIONAL, b BOOLEAN, c SEQUENCE { d OCTET STRING } }",
              (({"b": True, "c": {"d": b"a" * 1001}}, f"3080 0101ff 3080 2480 048203e8 {_A} 040161 0000 0000 0000"),), (), "EXPLICIT"),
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
              (("3180 a180 840102 0000 830101 860103 0000", "e stands behind a component of a greater tag"),
               ("3180 860103 830101 a180 840102 0000 0000", "b stands behind a component of a greater tag")), "IMPLICIT"),
    # its letter has every alternative of the type, those too that were added
    Canonical("9.3", "Load ::= SET { a [3] INTEGER, e CHOICE { f [5] INTEGER, ..., g [1] INTEGER } }",
              (({"a": 1, "e": ("f", 2)}, "3180 850102 830101 0000"),),
              (("3180 830101 850102 0000", "e stands behind a component of a greater tag"),), "IMPLICIT"),
    # one that this version does not know has at most the place of its tag, and so has a CHOICE that a later version adds to
    Canonical("9.3", "Load ::= SET { a [3] INTEGER, ..., b [7] INTEGER }", (({"a": 1, "b": 2}, "3180 830101 870102 0000"),),
              (("3180 830101 820100 0000", "[CONTEXT 2] stands behind a component of a greater tag"),
               ("3180 830101 870102 840100 0000", "[CONTEXT 4] stands behind a component of a greater tag")), "IMPLICIT",
              later=tuple((one, {"a": 1, "b": 2}) for one in (
                  "3180 820100 830101 870102 0000", "3180 830101 840100 870102 0000", "3180 830101 890100 870102 0000"))),
    Canonical("9.3", _WIDER, (({"a": 1, "e": ("f", 2)}, "3180 830101 850102 0000"),
                              ({"a": 1, "e": (_later(6), b"\x86\x01\x02")}, "3180 830101 860102 0000"),
                              ({"a": 1, "e": (_later(1), b"\x81\x01\x02")}, "3180 810102 830101 0000")),
              (("3180 830101 810102 0000", "e stands behind a component of a greater tag"),), "IMPLICIT",
              later=(("3180 850102 830101 0000", {"a": 1, "e": ("f", 2)}),
                     ("3180 860102 830101 0000", {"a": 1, "e": (_later(6), b"\x86\x01\x02")}))),
    # X.680 6: an alternative that a later version added keeps its octets, and is sent on by CER alone
    Canonical("X.680 6", "Load ::= CHOICE { a BOOLEAN, ... }",
              (((_later(5, True), bytes.fromhex("a5800101ff0000")), "a580 0101ff 0000"),
               ((_later(5, True), bytes.fromhex(f"a5802480048203e8{_A}04016100000000")), f"a580 2480 048203e8 {_A} 040161 0000 0000")),
              (("a503 0101ff", _LENGTHS), ("a580 010101 0000", "X.690 11.1"), ("a580 2480 040161 0000 0000", _SERIES)),
              unwritten=(((_later(5, True), bytes.fromhex("a5030101ff")), _LENGTHS), ((_later(5, True), bytes.fromhex("a5800101010000")), "X.690 11.1"),
                         ((_later(5, True), bytes.fromhex("a6800000")), "its octets begin with"), ((_later(5, True), 5), "is the octets it came in"),
                         ((_later(0), b"\x80\x01\xff"), "it is one that this version has a name for"),
                         ((Later("DER", _later(5, True).key), bytes.fromhex("a5030101ff")), "is sent on in the transfer syntax it came in"),
                         (("z", True), "'z' is not an alternative"), ((["a"], True), "['a'] is not an alternative"))),
    # the same octets by DER in two of them, whose types have their components in other orders
    Canonical("X.680 6", "Load ::= SEQUENCE { a CHOICE { b [0] INTEGER, ... }, c CHOICE { d [1] INTEGER, ... } }",
              (({"a": (_SET, bytes.fromhex("31808501018301010000")), "c": (_SET, bytes.fromhex("31808301018501010000"))},
                "3080 3180 850101 830101 0000 3180 830101 850101 0000 0000"),), (), "IMPLICIT"),
    Canonical("X.680 29.3", "Load ::= CHOICE { a CHOICE { b NULL, ... }, c [3] BOOLEAN }",
              ((("a", (_later(5, True), bytes.fromhex("a58005000000"))), "a580 0500 0000"),), (), "EXPLICIT",
              ((("a", (_later(3, True), bytes.fromhex("a38005000000"))), "and here that is 'c' (X.680 52.7)"),)),
    # what stands before a mandatory component is an addition of the SEQUENCE's
    Canonical("X.680 25.7", "Load ::= SEQUENCE { a INTEGER, ..., ..., e BOOLEAN, c CHOICE { d NULL, ... } }",
              (({"a": 1, "e": True, "c": (_later(3, True), bytes.fromhex("a38005000000"))}, "3080 020101 0101ff a380 0500 0000 0000"),),
              (), "EXPLICIT",
              later=(("3080 020101 a480 0500 0000 0101ff a380 0500 0000 0000",
                      {"a": 1, "e": True, "c": (_later(3, True), bytes.fromhex("a38005000000"))}),
                     (f"3080 020101 a480 0500 0000 0101ff a380 2480 048203e8 {_A} 040161 0000 0000 0000",
                      {"a": 1, "e": True, "c": (_later(3, True), bytes.fromhex(f"a3802480048203e8{_A}04016100000000"))}))),
    Canonical("X.680 52.7", "Load ::= SEQUENCE { c CHOICE { d NULL, ... } OPTIONAL, e [3] BOOLEAN }",
              (({"c": (_later(4), b"\x84\x00"), "e": True}, "3080 8400 a380 0101ff 0000 0000"),), (), "EXPLICIT",
              (({"c": (_later(3), b"\x83\x00"), "e": True}, "and here that is 'e' (X.680 52.7)"),)),
    # an open type without a tag is alone in its SET (X.681 14.2), and has no place in an order
    Canonical("9.3", _CLASS + "Load ::= SET { v CL.&V }", (({"v": bytes.fromhex("0101ff")}, "3180 0101ff 0000"),), (), "EXPLICIT"),
    # 11.6: the elements of a SET OF by their encodings, which are those of CER
    Canonical("11.6", "Load ::= SET OF OCTET STRING",
              (([b"b", b"a" * 1001], f"3180 040162 2480 048203e8 {_A} 040161 0000 0000"),
               ([b"b" * 1001, b"a" * 1002], f"3180 2480 048203e8 {_A} 04026161 0000 2480 048203e8 {'62' * 1000} 040162 0000 0000")),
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
               ("3080 800103 a180 3000 0000 0000", _LENGTHS), ("3080 800103 a180 2480 040161 0000 0000 0000", _SERIES),
               ("3080 800103 a180 010101 0000 0000", "X.690 11.1")),
              unwritten=(({"i": 3, "v": bytes.fromhex("3000")}, _LENGTHS), ({"i": 3, "v": bytes.fromhex("2480 040161 0000")}, _SERIES),
                         ({"i": 3, "v": bytes.fromhex("010101")}, "X.690 11.1"))),
    Canonical("11.5", _CLASS + "Load ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) DEFAULT SEQUENCE { a BOOLEAN }:{a TRUE} }",
              (({"i": 1, "v": bytes.fromhex("30038001ff")}, "3080 800101 0000"),
               ({"i": 1, "v": bytes.fromhex("3003800100")}, "3080 800101 a180 3080 800100 0000 0000 0000")),
              (("3080 800101 a180 3080 8001ff 0000 0000 0000", "equal to its DEFAULT"),)),
)  # fmt: skip


class Edge(NamedTuple):
    types: str
    values: tuple = ()
    #: Bits of the UNALIGNED variant that BASIC-PER takes, with zeros up to an octet, and whether CANONICAL-PER does.
    bits: tuple = ()
    tags: str = "AUTOMATIC"


_EXTENDED = "Load ::= SEQUENCE { n INTEGER (0..7), ..., [[ b INTEGER DEFAULT 5, c BOOLEAN OPTIONAL ]], d BOOLEAN DEFAULT TRUE }"

EDGES = (
    # fields of no bits
    Edge("Load ::= SEQUENCE { a BIT STRING (SIZE (0)), b IA5String (FROM (\"a\")), c BOOLEAN }",
         ({"a": BitString(b"", 0), "b": "aa", "c": True},)),
    # octets of another value beneath each constructor
    Edge("Load ::= CHOICE { a OCTET STRING (CONTAINING INTEGER), b BOOLEAN }", (("a", bytes.fromhex("020105")), ("b", True))),
    Edge("Load ::= SEQUENCE { b BOOLEAN, l SET OF CHOICE { a OCTET STRING (CONTAINING INTEGER) } }",
         ({"b": True, "l": [("a", bytes.fromhex("020105"))]},)),
    # additions: one that tells the type of another, one that stands where no octet begins, and those without a value
    Edge(_CLASS + "Load ::= SEQUENCE { b BOOLEAN, ..., i CL.&id ({S}), v CL.&V ({S}{@i}) }",
         ({"b": True, "i": 1, "v": bytes.fromhex("30038001ff")}, {"b": True, "i": 2, "v": bytes.fromhex("0101ff")})),
    Edge("Load ::= SEQUENCE { n INTEGER (0..7), c CHOICE { a BOOLEAN, ..., b OCTET STRING, d BOOLEAN } }",
         ({"n": 5, "c": ("a", True)}, {"n": 5, "c": ("b", b"\x01\x02")}, {"n": 2, "c": ("d", True)})),
    Edge(_EXTENDED, ({"n": 5, "b": 5, "d": True}, {"n": 5, "b": 6, "d": False}, {"n": 5, "b": 5, "c": True, "d": True}),
         (("1 101 0000001 00", False), ("1 101 0000001 10 00000001 00000000", False),
          ("1 101 0000001 01 00000001 10000000", False), ("1 101 0000001 01 00000001 00000000", True),
          ("1 101 0000001 10 00000001 01000000", True))),
    # more additions and alternatives than X.691 has short forms for (11.6, 11.5.7.3)
    Edge(f"Load ::= SEQUENCE {{ b BOOLEAN, ..., {', '.join(f'a{i} BOOLEAN OPTIONAL' for i in range(70))} }}",
         ({"b": True}, {"b": True, "a0": True, "a69": False})),
    Edge(f"Load ::= SEQUENCE {{ b BOOLEAN, c CHOICE {{ {', '.join(f'a{i} BOOLEAN' for i in range(300))}, ..., "
         f"{', '.join(f'b{i} INTEGER (0..7)' for i in range(70))} }} }}",
         ({"b": True, "c": ("a299", True)}, {"b": True, "c": ("b3", 5)}, {"b": False, "c": ("b69", 5)})),
    # a DEFAULT of a constructor, which BASIC-PER lets be written and CANONICAL-PER does not
    Edge("Load ::= SEQUENCE { b BOOLEAN, l SEQUENCE OF BOOLEAN DEFAULT {TRUE} }",
         ({"b": True, "l": [True]}, {"b": True, "l": [False]}), (("1 1 00000001 1", False), ("0 1", True), ("1 1 00000001 0", True))),
    # one in a version bracket whose mandatory component is not there, as a decoder of an older encoding gives it
    Edge("Load ::= SEQUENCE { b BOOLEAN, ..., [[ c BOOLEAN, l SEQUENCE OF BOOLEAN DEFAULT {TRUE} ]] }",
         ({"b": True, "l": [True]}, {"b": True, "c": True, "l": [True]})),
    # a list that begins within an octet, of elements that ALIGNED PER has at the beginning of one
    Edge("Load ::= SEQUENCE { b BOOLEAN, l SEQUENCE (SIZE (2)) OF SEQUENCE { i INTEGER (0..1000), b BOOLEAN } }",
         ({"b": True, "l": [{"i": 7, "b": True}, {"i": 1000, "b": False}]},)),
    # tags of the type itself
    Edge("Load ::= [5] EXPLICIT [6] IMPLICIT OCTET STRING", (b"", b"a" * 1001), tags="IMPLICIT"),
    Edge("Load ::= SET { a [3] BOOLEAN, b [1] CHOICE { c INTEGER, d BOOLEAN }, e [2] EXPLICIT NULL }",
         ({"a": True, "b": ("d", False), "e": NULL},), tags="IMPLICIT"),
)  # fmt: skip


class Alike(NamedTuple):
    structure: str
    kind: str
    values: tuple
    #: The sets of BER have it as well, those of PER have it: a textual tag that no type gave is for the order alone, and
    #: a number of an enumeration is no index in it (18.2.3).
    ber: bool = True
    per: bool = True


_PDV = {"identification": ("syntax", Oid((2, 1, 7))), "data-value": b"\x01"}

ALIKE = (
    Alike("#SEQUENCE { e #EXTERNAL, p #EMBEDDED-PDV, c #CHARACTER-STRING, b #BOOLEAN }",
          "SEQUENCE { e EXTERNAL, p EMBEDDED PDV, c CHARACTER STRING, b BOOLEAN }",
          ({"e": {"direct-reference": Oid((2, 1, 7)), "encoding": ("octet-aligned", b"\x01")}, "p": _PDV,
            "c": {"identification": ("syntax", Oid((2, 1, 7))), "string-value": b"\x01"}, "b": True},)),
    Alike("#CHOICE { o #OCTET-STRING, e #EXTERNAL, b #BOOLEAN, p #EMBEDDED-PDV, s #SEQUENCE { b #BOOLEAN }, l #SET-OF { #INTEGER } }",
          "CHOICE { o OCTET STRING, e EXTERNAL, b BOOLEAN, p EMBEDDED PDV, s SEQUENCE { b BOOLEAN }, l SET OF INTEGER }",
          (("o", b"\x01"), ("b", True), ("p", _PDV), ("s", {"b": True}), ("l", [3]))),
    Alike("#ENUMERATED", "ENUMERATED { near (0), far (5) }", (0, 5), per=False),
    Alike("#SEQUENCE { a #BOOLEAN, b #INTEGER (0..7) OPTIONAL-ENCODING #OPTIONAL, c #NULL }",
          "SEQUENCE { a BOOLEAN, b INTEGER (0..7) OPTIONAL, c NULL }",
          ({"a": True, "b": 5, "c": NULL}, {"a": False, "c": NULL})),
    Alike("#CHOICE { a #OCTET-STRING, b #BOOLEAN, c #INTEGER (0..7) }", "CHOICE { a OCTET STRING, b BOOLEAN, c INTEGER (0..7) }",
          (("a", b"\x01"), ("b", True), ("c", 5))),
    Alike("#SET { a #OCTET-STRING (SIZE (2)), b #INTEGER, c #BIT-STRING (SIZE (0..3)) }",
          "SET { a OCTET STRING (SIZE (2)), b INTEGER, c BIT STRING (SIZE (0..3)) }",
          ({"a": b"\x01\x02", "b": -4, "c": BitString(b"\xa0", 5)},)),
    Alike("#SET { a [#TAG(3)] #BOOLEAN, b [#TAG(1)] #BOOLEAN }", "SET { a [3] BOOLEAN, b [1] BOOLEAN }",
          ({"a": True, "b": False},), ber=False),
    Alike("#CHOICE { a [#TAG(3)] #BOOLEAN, b [#TAG(1)] #NULL }", "CHOICE { a [3] BOOLEAN, b [1] NULL }",
          (("a", True), ("b", NULL)), ber=False),
    # a tag before what has none of its own (X.680 31.2.7)
    Alike("#SET { a [#TAG(1)] #CHOICE { x #BOOLEAN, y #NULL }, b [#TAG(0)] #BOOLEAN }", "SET { a [1] CHOICE { x BOOLEAN, y NULL }, b [0] BOOLEAN }",
          ({"a": ("x", True), "b": False}, {"a": ("y", NULL), "b": True}), ber=False),
    Alike("#CHOICE { a [#TAG(1)] #CHOICE { x #BOOLEAN, y #NULL }, b [#TAG(0)] #OPEN-TYPE }",
          "CHOICE { a [1] CHOICE { x BOOLEAN, y NULL }, b [0] CL.&V } CL ::= CLASS { &V }", (("a", ("x", True)), ("b", b"\x05\x00")), ber=False),
    Alike("#SET { a [#TAG(1)] #OPEN-TYPE, b [#TAG(0)] #BOOLEAN }", "SET { a [1] CL.&V, b [0] BOOLEAN } CL ::= CLASS { &V }",
          ({"a": b"\x05\x00", "b": True},), ber=False),
    # without a tag of its own for each, only a type with automatic ones has such parts, in the order of the text (X.680 25.7)
    Alike("#CHOICE { a #INTEGER (0..7), b #BOOLEAN, c #INTEGER (0..1) }", "CHOICE { a [0] INTEGER (0..7), b [1] BOOLEAN, c [2] INTEGER (0..1) }",
          (("a", 5), ("b", True), ("c", 1)), ber=False),
    Alike("#SET { a #NULL, b #INTEGER (0..7), c #BOOLEAN, d #BOOLEAN }", "SET { a [0] NULL, b [1] INTEGER (0..7), c [2] BOOLEAN, d [3] BOOLEAN }",
          ({"a": NULL, "b": 5, "c": True, "d": False},), ber=False),
    Alike("#CHOICE { a [#TAG(3)] #Low, b [#TAG(2)] #NULL } #Low ::= [#TAG(1)] #BOOLEAN", "CHOICE { a [3] [1] BOOLEAN, b [2] NULL }",
          (("a", True), ("b", NULL)), ber=False),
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
    ("#CHOICE { a #BOOLEAN, b #BOOLEAN }", "DER", "they have not each one of its own"),
    ("#SET { a [#TAG(1)] #BOOLEAN, b [#TAG(1)] #NULL }", "PER-CANONICAL-ALIGNED", "they have not each one of its own"),
    ("#CHOICE { a #CHOICE { c #BOOLEAN }, b #NULL }", "PER-BASIC-ALIGNED", "they have not each one of its own"),
    ("#SEQUENCE { a [#TAG(1)] #BOOLEAN }", "DER", "BER, CER and DER ask for more than the number of the tag"),
    ("#CONCATENATION { a [#TAG(1)] #BOOLEAN }", "CER", "BER, CER and DER ask for more than the number of the tag #TAG(1)"),
    ("#CONCATENATION { a #Mid } #Mid ::= [#TAG(1)] #BOOLEAN", "BER", "BER, CER and DER ask for more than the number of the tag #TAG(1)"),
    ("[#TAG(1)] #BOOLEAN", "DER", "BER, CER and DER ask for more than the number of the tag #TAG(1)"),
    (" ".join(f"#{'Load' if i == 0 else f'L{i}'} ::= #SEQUENCE {{ a #L{i + 1} }}" for i in range(102)).removeprefix("#Load ::= ")
     + " #L102 ::= #BOOLEAN", "DER", "a structure is more than 100 deep"),
)  # fmt: skip
