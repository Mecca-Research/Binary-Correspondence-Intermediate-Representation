"""X.692 (02/2021) 17.4 and clause 19, value by value: the bits that a mapping onto another structure fixes.

`MAPPED`, `FIELDS` and `UNPLANNED` have the rows of `asn1_x692_bits`, whose tests run them. The bits are worked out by
hand: the value that the mapping has for the one that is given, and then those of the target."""

from __future__ import annotations

from decimal import Decimal

from bcir.asn1.codec import NULL, Oid
from bcir.asn1.schema import Contained
from bcir.asn1.values import BitString
from bcir.tests.asn1_x692_bits import (
    _BY_NAMES,
    _FORMS,
    _GIVEN,
    _LINE,
    _MORE,
    _SMALL,
    _T3,
    _TWO,
    _VARIES,
    _WIDER,
    Coded,
    Long,
    Unplanned,
    Way,
    dock,
    octets,
    options,
)


_PER = "PER-BASIC-UNALIGNED"


def onto(
    target: str,
    by: str,
    more: str = "",
    objects: str = "load",
    encoded: str = "PER-BASIC-UNALIGNED",
) -> str:
    """#Load by a mapping onto #Other, which the set or the object `encoded` encodes."""
    return dock(
        f"load #Load ::= {{ USE #Other MAPPING {by} WITH {encoded} }} #Other ::= {target} {more}",
        objects,
    )


#: A string by its bits alone, whose end nothing tells.
_ALONE = "alone #BITS ::= { REPETITION-ENCODING { REPETITION-SPACE } }"
#: Codes of one, two and three bits, none of which begins another one.
_CODES = "TO BITS { 0 TO '0'B, 1 TO '10'B, 2 .. 3 TO '110'B .. '111'B }"
_NEAR = "#CHOICE { near #INT (0..3), far #INT (4..19) }"
_APART = "DISTRIBUTION { 0 .. 3 TO near, REMAINDER TO far }"
#: A tag in three bits, and an integer or a boolean behind it.
_SHED = "Shed #ENCODINGS ::= { t } COMPLETED BY PER-BASIC-UNALIGNED"

MAPPED = (
    # 19.4: by transforms
    Coded("19.4.6", onto("#INT (1..11)", "TRANSFORMS { { INT-TO-INT divide:3 }, { INT-TO-INT increment:1 } }"),
          ((0, "0000"), (3, "0001"), (30, "1010")), ((4, "does not come back"), (31, "outside the bounds of its class"),
          (True, "a value of the category integer is needed, and bool is given")), (("1011", "outside the range"),),
          types="Load ::= INTEGER (0..30)"),
    Coded("19.4.7", onto("#INT (0..255)", "TRANSFORMS { { INT-TO-INT divide:2 } }"), ((510, "11111111"),),
          ((512, "256"), (511, "does not come back"), (-2, "outside the bounds of its class")), types="Load ::= INTEGER (0..MAX)"),
    Coded("19.4.5", onto("#BOOL", "TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }"), ((True, "0"), (False, "1")),
          ((1, "a value of the category boolean is needed"),), types="Load ::= BOOLEAN"),
    Coded("24.2.7", onto("#BITS (SIZE (3))", "TRANSFORMS { { BITS-TO-BITS SOURCE-LIST { '00'B, '01'B, '10'B } RESULT-LIST { '111'B, "
                         "'010'B, '001'B } } }"), ((BitString(b"\x40", 6), "010"), (BitString(b"\x00", 6), "111")),
          ((BitString(b"\xc0", 6), "'11' is not in the list"), (BitString(b"\x40", 5), "a size of 3 is outside the bounds")),
          (("000", "'000' is not in the list"),), types="Load ::= BIT STRING (SIZE (2))"),
    Coded("24.2.7", onto("#BITS (SIZE (1))", "TRANSFORMS { { BITS-TO-BITS SOURCE-LIST { '0102'H, '0304'H } RESULT-LIST { '0'B, '1'B } } }"),
          ((b"\x01\x02", "0"), (b"\x03\x04", "1")), ((b"\x01", "a size of 1 is outside the bounds"), (b"\x01\x03", "is not in the list")),
          types="Load ::= OCTET STRING (SIZE (2))"),
    Coded("24.2.7", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { INT-TO-BITS AS positive-int SIZE 16 } }"),
          ((258, "00000001 00000010"),), types="Load ::= INTEGER (0..65535)"),
    Coded("24.14.4", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble }, { BITS-TO-BITS SOURCE-LIST { '0001'B, "
                          "'0010'B } RESULT-LIST { '1000'B, '0100'B } }, { COMPOSITE-BITS-TO-BITS } }"),
          ((BitString(b"\x12\x21", 0), "10000100 01001000"),), ((BitString(b"\x13\x21", 0), "'0011' is not in the list"),),
          types="Load ::= BIT STRING (SIZE (16))"),
    Coded("24.14.4", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble }, { BITS-TO-BITS SOURCE-LIST { '0001'B, "
                          "'0010'B } RESULT-LIST { '1000'B, '0100'B } }, { COMPOSITE-BITS-TO-BITS } }"),
          ((b"\x12\x21", "10000100 01001000"),), types="Load ::= OCTET STRING (SIZE (2))"),
    Coded("11.3.4.3", onto("#INT (0..15)", "TRANSFORMS { { INT-TO-INT increment:1 } }"), ((1, "0010"), (9, "1010")),
          ((2, "2 is no value of its type"), (0, "0 is outside the bounds")), (("0011", "2 is no value of its type"),
          ("0001", "0 is outside the")), types="Load ::= ENUMERATED { one (1), nine (9) }"),
    Coded("24.8.8", onto("#BITS (SIZE (5))", "TRANSFORMS { { INT-TO-BITS AS positive-int SIZE fixed-to-max } }"),
          ((3, "00011"), (20, "10100")), types="Load ::= INTEGER (0..20)"),
    Coded("24.16", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { OCTETS-TO-COMPOSITE-BITS }, { BITS-TO-BITS SOURCE-LIST { '01'H, '0F'H, "
                        "'1111'B } RESULT-LIST { '80'H, 'F0'H, '11'H } }, { COMPOSITE-BITS-TO-OCTETS } }"),
          ((b"\x01\x0f", "10000000 11110000"),), ((b"\x01\xff", "'11111111' is not in the list"),),
          (("00010001 10000000", "12 bits are no whole number of octets"), ("00010001 00010001", "is no result of the transform")),
          types="Load ::= OCTET STRING (SIZE (2))"),
    Coded("24.17", onto("#CHARS (SIZE (2))", "TRANSFORMS { { OCTETS-TO-COMPOSITE-BITS }, { BITS-TO-CHAR }, { COMPOSITE-CHAR-TO-CHARS } }"),
          ((b"ab", "00000010 01100001 01100010"),), types="Load ::= OCTET STRING (SIZE (2))"),
    Coded("24.6", onto("#CHARS", "TRANSFORMS { { INT-TO-CHARS SIZE variable PLUS-SIGN FALSE } }", "digits #CHARS ::= { TRANSFORMS { { "
                       "CHAR-TO-BITS AS mapped CHAR-LIST { \"0\", \"1\", \"2\", \"3\", \"4\", \"5\", \"6\", \"7\", \"8\", \"9\" } "
                       "BITS-LIST { '0001'B, '0010'B, '0011'B, '0100'B, '0101'B, '0110'B, '0111'B, '1000'B, '1001'B, '1010'B } } } "
                       "REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY pattern PATTERN "
                       "bits:'0000'B } }", encoded="digits"),
          ((47, "0101 1000 0000"), (0, "0001 0000")), (), (("0001 0101 0000", "'04' is no result of the transform"),),
          types="Load ::= INTEGER (0..MAX)"),
    Coded("24.13", onto("#BITS (SIZE (16))", "TRANSFORMS { { CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS iso10646 SIZE 8 }, { "
                        "COMPOSITE-BITS-TO-BITS } }"), (("4a", "00110100 01100001"),),
          (("4", "a size of 1 is outside the bounds"), ("4z", "'z' is no character of its class")),
          types="Load ::= IA5String (SIZE (2)) (FROM (\"0\"..\"9\" | \"a\"..\"f\"))"),
    # 19.5: by the order of the values
    Coded("19.5.5", onto("#INT (0..2)", "ORDERED VALUES"), ((3, "00"), (10, "01"), (25, "10")),
          ((4, "4 is no value of the source"),), (("11", "outside the range"),),
          types="Load ::= ENUMERATED { low (3), top (25), mid (10) }"),
    Coded("19.5.6", onto("#INT (0..3)", "ORDERED VALUES"), ((-4, "00"), (1, "01"), (2, "10"), (9, "11")),
          ((3, "3 is no value of the source"), ("1", "is no value of the source"), (True, "True is no value of the source")),
          types="Load ::= INTEGER (9 | 1..2 | -4)"),
    Coded("19.5.6", onto("#INT (0..7)", "ORDERED VALUES"), ((0, "000"), (5, "001")), ((3, "3 is no value of the source"),),
          (("010", "2 is value 3 in its order, where the other has 2"),), types="Load ::= INTEGER (0 | 5, ..., 3)"),
    Coded("11.3.4.3", onto("#INT (0..7)", "ORDERED VALUES"), ((4, "100"), (7, "111")), types="Load ::= INTEGER (0..7 EXCEPT 3)"),
    Coded("19.5.5", onto("#INT (0..1)", "ORDERED VALUES"), ((True, "0"), (False, "1")), ((0, "0 is no value of the source"),),
          types="Load ::= BOOLEAN"),
    Coded("19.5.5", onto("#INT (6..6)", "ORDERED VALUES"), ((NULL, ""),), types="Load ::= NULL"),
    Coded("19.5.7", onto("#INT (0..5)", "ORDERED VALUES"),
          ((("a", 0), "000"), (("a", 2), "010"), (("b", True), "011"), (("b", False), "100"), (("c", NULL), "101")),
          ((("a", 3), "is no value of the source"), (("d", 3), "is no value of the source"), (3, "3 is no value of the source"),
           (("c", [1]), "is no value of the source"), ((), "is no value of the source"), (("b", True, 1), "is no value of the source"),
           (([1], 2), "is no value of the source")),
          types="Load ::= CHOICE { a INTEGER (0..2), b BOOLEAN, c NULL }"),
    Coded("19.5.7", onto(_NEAR, "ORDERED VALUES"), ((0, "0 00"), (3, "0 11"), (4, "1 0000"), (19, "1 1111")),
          types="Load ::= INTEGER (0..19)"),
    Coded("19.5.7", onto("#CHOICE { near #INT (0..3), far #INTEGER (0..MAX) }", "ORDERED VALUES"),
          ((3, "0 11"), (4, "1 00000001 00000000"), (300, "1 00000010 00000001 00101000")), ((-1, "is no value of the source"),),
          types="Load ::= INTEGER (0..MAX)"),
    Coded("19.5.7", onto("#CHOICE { a #CHOICE { b #INT (0..1), c #BOOL }, d #INT (0..3) }", "ORDERED VALUES"),
          ((0, "0 0 0"), (1, "0 0 1"), (2, "0 1 1"), (3, "0 1 0"), (4, "1 00"), (7, "1 11")),
          types="Load ::= INTEGER (0..7)"),
    Coded("19.5.8", onto("#INT (0..1)", "ORDERED VALUES"), (({"a": True}, "0"), ({"a": False}, "1")),
          (({"a": True, "b": 1}, "is no value of the source"), (True, "True is no value of the source"),
           ({}, "{} is no value of the source")), types="Load ::= SEQUENCE { a BOOLEAN }"),
    Coded("19.5.8", onto("#CONCATENATION { a #CONCATENATION { b #INT (5..8) } }", "ORDERED VALUES"), ((0, "00"), (3, "11")),
          types="Load ::= INTEGER (0..3)"),
    Coded("19.5.11", onto("#INT (0..3)", "ORDERED VALUES"), ((3, "11"),),
          ((4, "4 is value 5 in its order, where the other has 4 (X.692 19.5.11, 19.5.12)"),), types="Load ::= INTEGER (0..9)"),
    Coded("19.5.12", onto("#INT (0..7)", "ORDERED VALUES"), ((2, "010"),), (),
          (("011", "3 is value 4 in its order, where the other has 3"),), types="Load ::= INTEGER (0..2)"),
    # 19.5.13: a class without an order, alone in the target
    Coded("19.5.13", onto("#CONCATENATION { only [#TAG(2)] #OCTET-STRING (SIZE (1)) }", "ORDERED VALUES"), ((b"\x05", "00000101"),),
          ((b"\x05\x06", "a size of 2 is outside the bounds"), ("a", "a value of the category octetstring is needed")),
          types="Load ::= OCTET STRING (SIZE (1))"),
    Coded("19.5.13", onto("#Load", "ORDERED VALUES", "lines #Load ::= { ENCODE STRUCTURE { a one, b two STRUCTURED WITH line } } line "
                          "#CONCATENATION ::= { ENCODING-SPACE } one #BOOL ::= { ENCODING-SPACE } " + _TWO.replace("#BOOLEAN", "#BOOL"),
                          encoded="lines", objects="load | one"),
          (({"a": True, "b": False}, "1 01"),), types="Load ::= SEQUENCE { a BOOLEAN, b BOOLEAN }"),
    Coded("19.5.13", onto("#CHOICE { a #CONCATENATION { b #BIT-STRING (SIZE (0..8)) } }", "ORDERED VALUES"),
          ((BitString(b"\x50", 4), "0100 0101"), (BitString(b"", 0), "0000")), ((BitString(b"\x50", 2), "a size of 6 is outside the bounds"),),
          (("0101 01010", "a size of 5 is outside the bounds"),), types="Load ::= BIT STRING (SIZE (0..4))"),
    # 19.6: over the fields of a structure
    Coded("19.6.9", onto(_NEAR, _APART), ((0, "0 00"), (3, "0 11"), (4, "1 0000"), (19, "1 1111")),
          ((20, "20 is outside the bounds of its class"),), types="Load ::= INTEGER (0..19)"),
    Coded("19.6.11", onto("#CHOICE { edge #INT (0..15), inner #INT (2..13) }", "DISTRIBUTION { 0 .. 1 TO edge, 2 .. 13 TO inner, 14 "
                          "TO edge, 15 TO edge }"), ((0, "0 0000"), (15, "0 1111"), (2, "1 0000"), (13, "1 1011")), (),
          (("0 0010", "2 stands in the field edge, and is not mapped to it"),), types="Load ::= INTEGER (0..15)"),
    Coded("19.6.9", onto("#CHOICE { near #INT (0..3), other #INT (0..3) }", "DISTRIBUTION { 0 .. 2 TO near }"), ((2, "0 10"),),
          ((3, "3 is mapped to no field"),), (("0 11", "3 stands in the field near, and is not mapped to it"),
          ("1 01", "not one field is there that values are mapped to")), types="Load ::= INTEGER (0..15)"),
    Coded("19.6.12", onto("#CHOICE { near #INT (0..3), far #INT (0..15) }", "DISTRIBUTION { 0 .. 7 TO near, REMAINDER TO far }"),
          ((3, "0 11"), (8, "1 1000")), ((4, "4"),), types="Load ::= INTEGER (0..15)"),
    Coded("19.6.13", onto("#CONCATENATION { near #Near OPTIONAL-ENCODING #There, far #Far OPTIONAL-ENCODING #There }", _APART,
                          "#Near ::= #INT (0..3) #Far ::= #INT (4..19) #There ::= #OPTIONAL there #There ::= { PRESENCE DETERMINED BY "
                          "handle HANDLE \"form\" } near #Near ::= { ENCODING { ENCODING-SPACE SIZE 3 ENCODING positive-int EXHIBITS "
                          "HANDLE \"form\" AT {0} AS bits:'0'B } } far #Far ::= { ENCODING { ENCODING-SPACE SIZE 6 TRANSFORMS { { "
                          "INT-TO-INT increment:32 } } ENCODING positive-int EXHIBITS HANDLE \"form\" AT {0} AS bits:'1'B } } "
                          "line #CONCATENATION ::= { ENCODING-SPACE } Set "
                          "#ENCODINGS ::= { near | far | there | line } COMPLETED BY PER-BASIC-UNALIGNED", encoded="Set"),
          ((2, "010"), (5, "100101")), types="Load ::= INTEGER (0..19)"),
    Coded("19.6.9", onto("#CHOICE { mid #INT (2..3), rest #INT (0..7) }", "DISTRIBUTION { 2 .. 3 TO mid, REMAINDER TO rest }"),
          ((0, "1 000"), (3, "0 1"), (4, "1 100")), ((6, "6 is outside the bounds"),), (("1 110", "6 is outside the bounds"),),
          types="Load ::= INTEGER (0..5)"),
    Coded("19.6.13", onto("#SEQUENCE { near #INT (0..3) OPTIONAL-ENCODING #OPTIONAL, far #INT (4..19) OPTIONAL-ENCODING #OPTIONAL, more "
                          "#INT (0..1) OPTIONAL-ENCODING #OPTIONAL }", _APART), ((3, "100 11"), (4, "010 0000")), (),
          (("000", "not one field is there"), ("110 11 0000", "not one field is there")), (("101 11 1", 3),),
          types="Load ::= INTEGER (0..19)"),
    Coded("19.6.4", onto("#CHOICE { near #INT (0..3), far #INT (4..19), more #More } #More ::= #SEQUENCE-OF { #More }", _APART),
          ((2, "00 10"), (4, "01 0000")), (), (("10 00000000", "not one field is there"),), types="Load ::= INTEGER (0..19)"),
    # 19.7: onto bits, whose end the bits themselves tell
    Coded("19.7.12", onto("#BITS", _CODES, _ALONE, encoded="alone"), ((0, "0"), (1, "10"), (2, "110"), (3, "111")),
          ((4, "4 is outside the bounds of its class"),), types="Load ::= INTEGER (0..3)"),
    Coded("19.7.9", onto("#BITS", "TO BITS { 1 TO '0'B, 2 TO '10'B, 4 .. 5 TO '1100'B .. '1101'B }", _ALONE, encoded="alone"),
          ((1, "0"), (5, "1101")), ((0, "0 is mapped to no bitstring"), (3, "3 is mapped to no bitstring"), (6, "6 is mapped to no")),
          (("1110", "none of its values begins here"),), types="Load ::= INTEGER (0..7)"),
    Coded("23.2.3.9", dock(f"#Load ::= #SEQUENCE {{ a #Item, b #Item, c #BOOL }} #Item ::= #INT (0..3) item #Item ::= {{ USE #BITS "
                           f"MAPPING {_CODES} WITH alone }} {_ALONE}", "item"),
          (({"a": 2, "b": 0, "c": True}, "110 0 1"), ({"a": 0, "b": 1, "c": False}, "0 10 0"))),
    Coded("19.7.12", onto("#BITS", "TO BITS { 100004 .. 100005 TO '10'B .. '11'B, 100002 .. 100003 TO '00'B .. '01'B }", _ALONE,
                          encoded="alone"), ((100002, "00"), (100003, "01"), (100004, "10")), ((100005, "is outside the bounds"),),
          (("11", "100005 is outside the bounds"),), types="Load ::= INTEGER (100000..100004)"),
    # by a string of PER, which has its size before it
    Coded("19.7.12", onto("#BIT-STRING", "TO BITS { 0 TO '0'B, 1 TO '01'B, 2 TO ''B }"),
          ((0, "00000001 0"), (1, "00000010 01"), (2, "00000000")), (), (("00000001 1", "no integer is mapped to the bits '1'"),
          ("00000011 011", "no integer is mapped to the bits '011'")), types="Load ::= INTEGER (0..7)"),
    Coded("19.7.19", onto("#BITS (SIZE (20))", "TO BITS { 0 .. 1000000 TO '00000000000000000001'B .. '11110100001001000001'B }"),
          ((0, "0" * 19 + "1"), (1000000, "11110100001001000001")), (), (("0" * 20, "no integer is mapped to the bits"),),
          types="Load ::= INTEGER (0..1000000)"),
    # 19.2: values, one by one
    Coded("19.2.6", onto("#INT (0..3)", "VALUES { \"red\" TO 2, \"green\" TO 0, { \"b\", \"lue\" } TO 1 }"),
          (("red", "10"), ("green", "00"), ("blue", "01")), (("pink", "'pink' is mapped to nothing"),),
          (("11", "3 is mapped from nothing"),), types="Load ::= IA5String"),
    Coded("19.2.2", onto("[#TAG] #INT (0..3)", "VALUES { \"red\" TO 2 }", f"{_T3} {_SHED}", encoded="Shed"), (("red", "101 10"),),
          types="Load ::= [5] Colour Colour ::= IA5String"),
    Coded("23.2.3.9", onto("#BITS", "VALUES { TRUE TO '11'B, FALSE TO '0'B }", _ALONE, encoded="alone"),
          ((True, "11"), (False, "0")), ((1, "a value of the category boolean is needed"),), (("10", "none of its values begins here"),),
          types="Load ::= BOOLEAN"),
    Coded("19.2.4", onto("#INT (0..7)", "VALUES { 0.5 TO 0, MINUS-INFINITY TO 1, { mantissa 1, base 2, exponent 3 } TO 2, -25E-1 TO 3, 0 "
                         "TO 4, -0 TO 5, NOT-A-NUMBER TO 6, 8 TO 7 }"),
          ((Decimal("0.5"), "000"), (float("-inf"), "001"), (8.0, "010"), (Decimal("-2.5"), "011"), (0.0, "100"), (-0.0, "101"),
           (Decimal(8), "111")), ((0.5, "0.5 is mapped to nothing"),), types="Load ::= REAL"),
    Coded("19.2.4", onto("#INT (0..3)", "VALUES { { 2 1 7 } TO 0, { iso(1) standard(0) 8571 } TO 1, { joint-iso-itu-t(2) 5 } TO 2 }"),
          ((Oid((2, 1, 7)), "00"), (Oid((1, 0, 8571)), "01"), (Oid((2, 5)), "10")), ((Oid((2, 5, 1)), "is mapped to nothing"),
                                                                                                         ((2, [1]), "is mapped to nothing")),
          types="Load ::= OBJECT IDENTIFIER"),
    Coded("19.2.4", onto("#INT (0..3)", "VALUES { \"2026-12-28\" TO 3 }"), (("2026-12-28", "11"),),
          (("2026-12-29", "is mapped to nothing"),), types="Load ::= DATE"),
    Coded("19.2.4", onto("#OCTETS (SIZE (2))", "VALUES { '1'B TO '0102'H, 'F0'H TO '0000000011111111'B }"),
          ((BitString(b"\x80", 7), "00000001 00000010"), (BitString(b"\xf0", 0), "00000000 11111111")),
          ((BitString(b"\xf0", 1), "is mapped to nothing"),), types="Load ::= BIT STRING"),
    Coded("19.2.4", onto("#CHARS (SIZE (1))", "VALUES { -3 TO \"m\" }"), ((-3, "00000001 01101101"),),
          ((3, "3 is mapped to nothing"),), types="Load ::= INTEGER"),
    Coded("19.2.4", onto("#INT (0..7)", "VALUES { NULL TO 5 }"), ((NULL, "101"),), ((0, "a value of the category null is needed"),),
          (("100", "4 is mapped from nothing"),), types="Load ::= NULL"),
    Coded("19.2.7", onto("#INT (0..3)", "VALUES { 5 TO 1, 9 TO 2 }"), ((5, "01"),), ((9, "9 is outside the bounds"),),
          (("10", "9 is outside the bounds"),), types="Load ::= INTEGER (0..7)"),
    # 19.1.3, 19.1.4: tags, whose numbers go with the values
    Coded("19.1.3", onto("[#TAG] #BOOL", "TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }", f"{_T3} {_SHED}", encoded="Shed"),
          ((True, "101 0"), (False, "101 1")), (), (("100 0", "4"),), types="Load ::= [5] BOOLEAN"),
    Coded("19.1.3", onto("[#TAG(5)] #Inner #Inner ::= [#TAG] #BOOL", "TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }", f"{_T3} {_SHED}",
                         encoded="Shed"), ((True, "101 110 0"),), types="Load ::= [5] Mid Mid ::= [6] BOOLEAN"),
    Coded("19.1.4", onto("[#TAG(6)] #BOOL", "TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }", f"{_T3} {_SHED}", encoded="Shed"),
          ((True, "110 0"),), types="Load ::= BOOLEAN"),
    Coded("19.1.3", onto("[#TAG] #BOOL", "TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }", "other #Other ::= { ENCODING-SPACE SIZE 2 "
                         "TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'01'B }", encoded="other"), ((True, "01"), (False, "10")),
          types="Load ::= [5] BOOLEAN"),
    Coded("19.5.14", onto("#CHOICE { a [#TAG(6)] #INT (0..1), b [#TAG(2)] #BOOL }", "ORDERED VALUES", f"{_T3} {_SHED}", encoded="Shed"),
          ((0, "1 110 0"), (1, "1 110 1"), (2, "0 010 1"), (3, "0 010 0")), types="Load ::= INTEGER (0..3)"),
    # 17.4.5: a mapping by a mapping
    Coded("17.4.5", onto("#INT (0..3)", "ORDERED VALUES", _ALONE, encoded=f"{{ USE #BITS MAPPING {_CODES} WITH alone }}"),
          ((2, "0"), (4, "10"), (6, "110"), (8, "111")), types="Load ::= INTEGER (2 | 4 | 6 | 8)"),
    # among determinants, handles, options and other forms of an object
    Coded("21.3.4", dock("#Load ::= #CONCATENATION { n #Count, v #Item } #Count ::= #INT (0..20) #Item ::= #OCTETS count #Count ::= { USE "
                         "#Two MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED } #Two ::= #CHOICE { near #INT (0..3), far #INT (0..16) } "
                         f"item {{< REFERENCE:r >}} #Item ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} MULTIPLE OF repetitions "
                         "USING r } } load #Load ::= { ENCODE STRUCTURE { n count, v item {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"v": b"a"}, "0 01 01100001", {"n": 1, "v": b"a"}), ({"v": b"abcde"}, "1 00001 01100001 01100010 01100011 01100100 01100101",
            {"n": 5, "v": b"abcde"}), ({"n": 0, "v": b""}, "0 00")),
          (({"n": 1, "v": b""}, "the value given is 1, and what it tells is 0"), ({"v": b"a" * 21}, "21 is no value of the source")),
          (("1 10001", "17 is"),)),
    Coded("17.4.8", dock("#Load ::= #ALTERNATIVES { a #A, b #B } #A ::= #INT (4..7) #B ::= #INT (0..15) a #A ::= { USE #INT MAPPING TRANSFORMS "
                         "{ { INT-TO-INT decrement:4 } } WITH small } b #B ::= { USE #INT MAPPING TRANSFORMS { { INT-TO-INT increment:1 } } "
                         f"WITH wide }} {_SMALL} {_WIDER} load #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY handle HANDLE \"form\" }}",
                         "load | a | b"), ((("a", 7), "011"), (("b", 15), "110000"), (("b", 0), "100001")), ((("a", 3), "3 is outside the "
                                                                                                             "bounds of its class"),)),
    Coded("17.6", dock("load #Load ::= { ENCODE-DECODE { USE #Other MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED } DECODE AS IF { USE "
                       "#More MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED } } #Other ::= #INT (0..5) #More ::= #CHOICE { a #INT (0..3), "
                       "b #INT (4..7) }", "load"), ((0, "000"), (5, "101")), ((6, "6 is value 7 in its order, where the other has 6"),), (),
          (("111", 7),), types="Load ::= INTEGER (0..7)"),
    Coded("17.7.6", options("near, far", more="near #INT ::= { USE #INT MAPPING TRANSFORMS { { INT-TO-INT divide:2 } } WITH small } far #INT ::= "
                                              f"{{ USE #INT MAPPING TRANSFORMS {{ {{ INT-TO-INT increment:1 }} }} WITH wide }} {_FORMS}"),
          ((0, "000"), (1, "100010"), (6, "011"), (8, "101001"), (30, "111111")), ((31, "no option of 2 encodes the value"),)),
    # a null needs no value, nor does a structure of nulls
    Coded("23.8.4.1", dock("#Load ::= #CONCATENATION { a #Nil, b #Rec, c #BOOL } #Nil ::= #NUL #Rec ::= #CONCATENATION { n #Nil } nil #Nil ::= { "
                           "USE #Other MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED } #Other ::= #INT (0..1) rec #Rec ::= { USE #Other MAPPING "
                           f"ORDERED VALUES WITH PER-BASIC-UNALIGNED }} {_LINE}", "nil | rec | line"),
          (({"c": True}, "0 0 1", {"a": NULL, "b": {"n": NULL}, "c": True}), ({"a": NULL, "b": {}, "c": True}, "0 0 1", {"a": NULL, "b": {"n":
            NULL}, "c": True})), (({"a": 0, "c": True}, "0 is no value of the source"), ({"b": {"m": NULL}, "c": True}, "is no value of the source"))),
    # a value that comes back to its own object has no end
    Coded("17.4.1", dock("load #Load ::= { USE #Other MAPPING ORDERED VALUES WITH Dock } #Other ::= #SEQUENCE { a #Load }", "load"),
          unwritten=((1, "within itself deeper than 64 levels"),), unread=(("00000000", "within itself deeper than 64 levels"),),
          types="Load ::= INTEGER (0..7)"),
)  # fmt: skip

_FLIP = "TRANSFORMS { { BOOL-TO-BOOL AS logical:not } }"
#: What an optional field is told by, where another field has that to say.
_THERE = "#There ::= #OPTIONAL there {< REFERENCE:r >} #There ::= { PRESENCE DETERMINED BY field-to-be-set USING r }"
#: A string and an open type, each in a space whose size a field before it has.
_OCTETS = f"octets {{< REFERENCE:r >}} #OCTETS ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} MULTIPLE OF repetitions USING r }} }}"
_ANY = f"any {{< REFERENCE:r >}} #OPEN-TYPE ::= {{ ENCODING-SPACE {_VARIES} USING r }}"
#: A table that tells the type of a component by the number in another one.
_TABLE = (
    "CL ::= CLASS { &id INTEGER (0..7) UNIQUE, &T } WITH SYNTAX { &id &T } S CL ::= { { 1 INTEGER (0..15) } | { 2 BOOLEAN } "
    "| { 3 Load } }"
)


def by_fields(target: str, encoded: str, more: str = "", objects: str = "load") -> str:
    """#Load by a mapping of its fields onto #Other, which the set or the object `encoded` encodes."""
    return onto(target, "FIELDS", more, objects, encoded)


def flagged(target: str) -> str:
    """#Load by a mapping of its fields onto #Other, whose field `f` says whether its field `a` is there."""
    return by_fields(
        target,
        f"{{ ENCODE STRUCTURE {{ a USE-SET {_GIVEN} there {{< f >}} STRUCTURED WITH line }} WITH {_PER} }}",
        f"{_LINE} {_THERE}",
    )


_ONE = "Load ::= SEQUENCE { a BOOLEAN }"
#: A set whose booleans are the other way round.
_FLIPS = (
    "flip #BOOLEAN ::= { ENCODING-SPACE SIZE 1 TRUE-PATTERN bits:'0'B FALSE-PATTERN bits:'1'B } "
    "Flips #ENCODINGS ::= { flip } COMPLETED BY PER-BASIC-UNALIGNED"
)
#: A null in a bit of its own, and a list whose end the first bit of what stands behind it tells.
_MARKS = (
    "mark #NULL ::= { ENCODING-SPACE SIZE 1 NULL-PATTERN bits:'0'B } "
    "Marks #ENCODINGS ::= { mark } COMPLETED BY PER-BASIC-UNALIGNED"
)
_ROWS = (
    "#Rows ::= #REPETITION { #CONCATENATION { a #INTEGER (0..15) } } list #List ::= { USE #Rows MAPPING FIELDS WITH rows } "
    "rows #Rows ::= { ENCODE STRUCTURE { { ENCODE STRUCTURE { a five STRUCTURED WITH line } } STRUCTURED WITH more } WITH "
    f"PER-BASIC-UNALIGNED }} {_MORE} five #INTEGER ::= {{ ENCODING {{ ENCODING-SPACE SIZE 5 ENCODING positive-int }} }} "
    "line #CONCATENATION ::= { ENCODING-SPACE EXHIBITS HANDLE \"kind\" AT { 0 } AS bits:'0'B } "
)
_LISTS = "List ::= SEQUENCE OF a INTEGER (0..15) Load ::= SEQUENCE { l List, b BOOLEAN }"

FIELDS = (
# 19.3.1: with a length or a selector before what it tells of, which has an encoding of its own
    Coded("19.3.1", by_fields("#CONCATENATION { n #Count, list #List }", f"{{ ENCODE STRUCTURE {{ n count, list {{ ENCODE STRUCTURE {{ STRUCTURED "
                              f"WITH {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} MULTIPLE OF repetitions USING n }} }} }} WITH {_PER} }} }} "
                              f"WITH {_PER} }}", f"#Count ::= #INT (0..300) count #Count ::= {{ USE #Two MAPPING ORDERED VALUES WITH {_PER} }} "
                              "#Two ::= #CHOICE { few #INT (0..15), many #INT (16..300) }"),
          (({"list": [1, 2, 3]}, "0 0011 01 10 11"), ({"list": []}, "0 0000"), ({"list": [1] * 20}, "1 000000100" + " 01" * 20)),
          (({"n": 3, "list": []}, "'n' is no component of Harbour.#Load"), ({"list": 5}, "expected a list, got int"), (7, "expected a dict, got int"),
           ({}, "the component list is missing")), (("1 111111111 000000", "511 is outside the range"),),
          types="Load ::= SEQUENCE { list List } List ::= SEQUENCE (SIZE (0..300)) OF INTEGER (0..3)"),
    Coded("19.3.1", by_fields("#CONCATENATION { n #INT (0..15), one #One, two #Two }", f"{{ ENCODE STRUCTURE {{ one one {{< n >}}, two two {{< n >}} "
                              f"}} WITH {_PER} }}", f"one {{< REFERENCE:r >}} #One ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH by {{< r >}} }} WITH "
                              f"{_PER} }} two {{< REFERENCE:r >}} #Two ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH by {{< r >}} }} WITH {_PER} }} by "
                              f"{{< REFERENCE:r >}} #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} MULTIPLE OF repetitions "
                              "USING r } }"), (({"one": [True, False], "two": [2, 2]}, "0010 10 11"),),
          (({"one": [True], "two": []}, "one field is set to 1 and to 0"),),
          types="Load ::= SEQUENCE { one One, two Two } One ::= SEQUENCE (SIZE (0..15)) OF BOOLEAN Two ::= SEQUENCE (SIZE (0..15)) OF INTEGER (1..2)"),
    Coded("19.3.1", by_fields("#CONCATENATION { sel #Sel, v #Pick }", f"{{ ENCODE STRUCTURE {{ sel sel, v {{ ENCODE STRUCTURE {{ STRUCTURED WITH {{ "
                              f"ALTERNATIVE DETERMINED BY field-to-be-set USING sel }} }} WITH {_PER} }} }} WITH {_PER} }}", "#Sel ::= #INT (0..2) sel "
                              f"#Sel ::= {{ USE #BITS MAPPING TO BITS {{ 0 TO '1'B, 1 .. 2 TO '00'B .. '01'B }} WITH alone }} {_ALONE}"),
          (({"v": ("a", True)}, "1 1"), ({"v": ("b", 2)}, "00 10"), ({"v": ("c", NULL)}, "01")),
          types="Load ::= SEQUENCE { v Pick } Pick ::= CHOICE { a BOOLEAN, b INTEGER (0..3), c NULL }"),
    # what a decoder passes over, as a later version may have more there
    Coded("17.6.3", dock(f"load #Load ::= {{ ENCODE-DECODE {{ ENCODE WITH {_PER} }} DECODE AS IF later }} later #Load ::= {{ USE #Other MAPPING FIELDS "
                         f"WITH {{ ENCODE STRUCTURE {{ rest rest {{< OUTER >}} }} WITH {_PER} }} }} #Other ::= #CONCATENATION {{ a #BOOL, b #INT "
                         "(0..20), rest #PAD } rest {< REFERENCE:r >} #PAD ::= { ENCODING-SPACE SIZE encoder-option-with-determinant DETERMINED BY "
                         "container USING r }", "load"), (({"a": True, "b": 9}, "1 01001"),),
          unread=(("1 11111 00", "31 is outside the range"),), read=(("1 01001 11 01011101", {"a": True, "b": 9}),),
          types="Load ::= SEQUENCE { a BOOLEAN, b INTEGER (0..20) }"),
    # 19.3.14: as many elements, each in a structure with a field of its own
    Coded("19.3.14", by_fields("#Many", "chain", f"#Many ::= #SEQUENCE-OF {{ #SEQUENCE {{ more #BOOLEAN, spare #PAD, id #INTEGER (0..31) }} "
                               f"}} chain #Other ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH more {{< more >}} }} WITH {{ spare }} COMPLETED BY "
                               f"{_PER} }} spare #PAD ::= {{ ENCODING-SPACE SIZE 2 PAD-PATTERN bits:'0'B }} more {{< REFERENCE:m >}} #SEQUENCE-OF ::= {{ "
                               f"REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING m }} }}"),
          (([5, 31, 0], "1 00 00101 1 00 11111 0 00 00000"), ([9], "0 00 01001")), (([], "there is no element with a flag that ends it"),
           ([32], "32 outside the constrained range 0..31"), ({}, "expected a list, got dict")), read=(("1 11 00001 0 01 00010", [1, 2]),),
          types="Load ::= SEQUENCE OF id INTEGER (0..31)"),
    Coded("19.3.14", by_fields("#SEQUENCE-OF { #CONCATENATION { nil #NUL, v #SEQUENCE { a #BOOLEAN, b #BOOLEAN } } } (SIZE (1..2))", _PER),
          (([{"a": True, "b": False}], "0 10"), ([{"a": True, "b": False}, {"a": False, "b": True}], "1 10 01")), (([], "outside"),),
          types="Load ::= SEQUENCE (SIZE (0..7)) OF v SEQUENCE { a BOOLEAN, b BOOLEAN }"),
    # 19.3.9: what is absent in one is in the other, and a DEFAULT goes with its component
    Coded("19.3.9", flagged(f"#CONCATENATION {{ f #BOOL, b #BOOLEAN, a #INTEGER (0..7) {_GIVEN} #There }}"),
          (({"a": 5, "b": True}, "1 1 101"), ({"b": False}, "0 0")), (({"a": 9, "b": True}, "9 outside the constrained range 0..7"),
           ({"a": 5}, "the component b is missing")), types="Load ::= SEQUENCE { a INTEGER (0..7) OPTIONAL, b BOOLEAN }"),
    Coded("19.3.9", flagged(f"#CONCATENATION {{ f #BOOL, b #BOOLEAN, a #INTEGER (0..7) {_GIVEN} #There }}"),
          (({"a": 6, "b": True}, "1 1 110"), ({"b": False}, "0 0", {"a": 5, "b": False}), ({"a": 5, "b": True}, "0 1")),
          types="Load ::= SEQUENCE { a INTEGER (0..7) DEFAULT 5, b BOOLEAN }"),
    Coded("19.3.9", by_fields(f"#SEQUENCE {{ nil #NULL, a #INTEGER (0..7) {_GIVEN} #OPTIONAL, b #BOOLEAN }}", _PER),
          (({"a": 6, "b": True}, "1 110 1"), ({"b": False}, "0 0", {"a": 5, "b": False}), ({"a": 5, "b": True}, "0 1")),
          types="Load ::= SEQUENCE { a INTEGER (0..7) DEFAULT 5, b BOOLEAN }"),
    Coded("19.3.9", by_fields(f"#SEQUENCE {{ nil #NULL, a #INTEGER (0..7) {_GIVEN} #OPTIONAL, b #BOOLEAN }}", "DER"),
          (({"a": 6, "b": True}, "00110000 00001000 00000101 00000000 10000000 00000001 00000110 10000001 00000001 11111111"),
           ({"b": False}, "00110000 00000101 00000101 00000000 10000001 00000001 00000000", {"a": 5, "b": False})),
          types="Load ::= SEQUENCE { a INTEGER (0..7) DEFAULT 5, b BOOLEAN }"),
    # 19.3.10, 19.3.11: the number of a tag goes along, and with it what an ASN.1 type says of the tag besides
    Coded("19.3.10", by_fields("#CONCATENATION { b [#TAG(2)] #INT (0..7), a [#TAG] #BOOL }", "Shed", f"{_T3} {_SHED}"),
          (({"a": True, "b": 6}, "010 110 101 1"),), types="Load ::= SEQUENCE { a [5] BOOLEAN, b [2] INTEGER (0..7) }"),
    Coded("19.3.11", by_fields("#CONCATENATION { a [#TAG(4)] #BOOL }", "Shed", f"{_T3} {_SHED}"), (({"a": True}, "100 1"),),
          types="Load ::= SEQUENCE { a BOOLEAN }"),
    Coded("19.3.11", dock(f"#Load ::= #CONCATENATION {{ a #BOOL }} load #Load ::= {{ USE #Other MAPPING FIELDS WITH Shed }} #Other ::= "
                          f"#CONCATENATION {{ a [#TAG(4)] #BOOL }} {_T3} {_SHED}", "load"), (({"a": True}, "100 1"),)),
    Coded("19.3.4", by_fields("[#TAG] #Deep #Deep ::= #SEQUENCE { a #BOOLEAN }", "DER"),
          (({"a": True}, "10100101 00000011 10000000 00000001 11111111"),), types="Load ::= [5] SEQUENCE { a BOOLEAN }"),
    Coded("19.3.4", by_fields("[#TAG] #Deep #Deep ::= #CONCATENATION { nil #NUL, a #BOOL }", f"{{ ENCODE STRUCTURE {{ STRUCTURED WITH [t] USE-SET }} "
                              f"WITH {_PER} }}", _T3), (({"a": True}, "101 1"),), types="Load ::= [5] SEQUENCE { a BOOLEAN }"),
    Coded("19.3.10", by_fields("#SET { a [#TAG] #BOOL, b [#TAG] #INT (0..7) }", _PER), (({"a": True, "b": 6}, "110 1"),),
          types="Load ::= SET { a [5] BOOLEAN, b [2] INTEGER (0..7) }"),
    Coded("19.3.10", by_fields("#SEQUENCE { a [#TAG] #BOOLEAN, b [#TAG(9)] #BOOLEAN }", "DER"),
          (({"a": True, "b": False}, "00110000 00001000 01000011 00000001 11111111 10101001 00000011 00000001 00000001 00000000"),),
          types="Load ::= SEQUENCE { a [APPLICATION 3] BOOLEAN, b [9] EXPLICIT BOOLEAN }"),
    Coded("11.3.4.3", by_fields("#SEQUENCE { b #BOOLEAN, a #BOOLEAN }", "DER"),
          (({"a": True, "b": False}, "00110000 00000110 10000001 00000001 00000000 10000000 00000001 11111111"),),
          types="Load ::= SEQUENCE { a BOOLEAN, b BOOLEAN }"),
    Coded("11.3.4.3", by_fields("#SEQUENCE { a [#TAG] #BOOLEAN, c [#TAG] #Two }", "DER"),
          (({"a": True, "c": False}, "00110000 00001010 10100001 00000011 10000010 00000001 11111111 10100011 00000011 10000100 00000001 00000000"),),
          types="Load ::= SEQUENCE { a [1] EXPLICIT [2] BOOLEAN, c [3] EXPLICIT [4] Two } Two ::= BOOLEAN"),
    Coded("11.3.4.3", by_fields("#SEQUENCE { a [#TAG(5)] #Flags }", "DER"), (({"a": [True]}, octets("3007 A505 6703 0101FF")),),
          types="Flags ::= SEQUENCE OF BOOLEAN Load ::= SEQUENCE { a [5] EXPLICIT [APPLICATION 7] Flags }"),
    Coded("11.3.4.3", by_fields("#CONCATENATION { a [#TAG] #BOOLEAN, c [#TAG] #Two }", "DER"),
          (({"a": True, "c": False}, "10100001 00000011 10000010 00000001 11111111 10100011 00000011 10000100 00000001 00000000"),),
          types="Load ::= SEQUENCE { a [1] EXPLICIT [2] BOOLEAN, c [3] EXPLICIT [4] Two } Two ::= BOOLEAN"),
    Coded("11.3.4.3", by_fields("#SEQUENCE-OF { #SEQUENCE { id [#TAG] #INTEGER } }", "DER"),
          (([5], "00110000 00000101 00110000 00000011 01000011 00000001 00000101"),), types="Load ::= SEQUENCE OF id [APPLICATION 3] INTEGER"),
    Coded("11.3.4.3", by_fields("#SEQUENCE { v #SEQUENCE-OF { [#TAG(3)] #Two } }", "DER"),
          (({"v": [True]}, "00110000 00000101 10100000 00000011 10000011 00000001 11111111"),),
          types="Load ::= SEQUENCE { v SEQUENCE OF [3] Two } Two ::= BOOLEAN"),
    # 19.3.12: in the place of a field one that is written like it, but for bounds, or its class by whatever name
    Coded("19.3.12", by_fields(f"#SEQUENCE {{ a #SEQUENCE {{ x #BOOLEAN {_GIVEN} #OPTIONAL, y [#TAG(2)] #BOOLEAN }}, nil #NULL }}", _PER),
          (({"a": {"y": True}}, "0 1", {"a": {"x": True, "y": True}}), ({"a": {"x": False, "y": True}}, "1 0 1")),
          types="Load ::= SEQUENCE { a SEQUENCE { x BOOLEAN DEFAULT TRUE, y [2] BOOLEAN } }"),
    Coded("19.3.12", by_fields("#SEQUENCE { a #SEQUENCE-OF { e #INTEGER (0..3) } (SIZE (0..3)), nil #NULL }", _PER),
          (({"a": [1, 2]}, "10 01 10"),), (({"a": [4]}, "4 outside the constrained range 0..3"), ({"a": [1] * 4}, "4 unit(s) is outside")),
          types="Load ::= SEQUENCE { a SEQUENCE (SIZE (0..7)) OF e INTEGER (0..7) }"),
    Coded("19.3.12", dock("#Load ::= #CONCATENATION { a #Crate, b #INTEGER } #Crate ::= #INT (0..7) load #Load ::= { USE #Other MAPPING FIELDS WITH "
                          f"{_PER} }} #Other ::= #CONCATENATION {{ b #Whole, a #Crate }} #Whole ::= #INTEGER (0..3)", "load"),
          (({"a": 5, "b": 3}, "11 101"),)),
    # 17.4.7, 19.3.13: the values are those that the source has, where the field takes others too, in both directions
    Coded("17.4.7", by_fields("#CONCATENATION { a #INTEGER (0..15) }", _PER), (({"a": 7}, "0111"),),
          (({"a": 8}, "#Load: a: 8 is outside the bounds of its class"),), (("1111", "#Load: a: 15 is outside the bounds of its class"),),
          types="Load ::= SEQUENCE { a INTEGER (0..7) }"),
    Coded("17.4.7", dock(f"#Load ::= #CONCATENATION {{ a #INT (2..7) }} load #Load ::= {{ USE #Other MAPPING FIELDS WITH {_PER} }} #Other ::= "
                         "#CONCATENATION { a #INT (0..15) }", "load"), (({"a": 7}, "0111"), ({"a": 2}, "0010")),
          (({"a": 1}, "a: 1 is outside the bounds"),), (("1000", "a: 8 is outside the bounds"), ("0001", "a: 1 is outside the bounds"))),
    Coded("17.4.7", by_fields("#CONCATENATION { a #INT (0..3) }", _PER), (({"a": 3}, "11"), ({"a": 0}, "00")),
          (({"a": 1}, "a: 1 is no value of its type"),), (("01", "a: 1 is no value of its type"),),
          types="Load ::= SEQUENCE { a ENUMERATED { x(0), y(3) } }"),
    Coded("17.4.7", by_fields("#CONCATENATION { a #IA5String (SIZE (0..3)) }", _PER), (({"a": "ab"}, "10 1100001 1100010"),),
          (({"a": "z"}, "a: 'z' is no character of its class"), ({"a": ""}, "a: a size of 0 is outside the bounds"),
           ({"a": 5}, "a: a value of the category characterstring is needed, and int is given")),
          (("01 1111010", "a: 'z' is no character of its class"), ("00", "a: a size of 0 is outside the bounds")),
          types='Load ::= SEQUENCE { a IA5String (SIZE (1..3)) (FROM ("a".."d")) }'),
    Coded("17.4.7", by_fields("#CONCATENATION { a #IA5String (SIZE (2)) }", _PER), (({"a": "ab"}, "1100001 1100010"),),
          (({"a": "az"}, "a: 'z' is no character of its class"),), (("1100001 1111010", "a: 'z' is no character of its class"),),
          types='Load ::= SEQUENCE { a IA5String (SIZE (2)) (FROM ("a".."d")) }'),
    Coded("17.4.7", by_fields("#CONCATENATION { a #OCTET-STRING (SIZE (0..3)), b #BIT-STRING (SIZE (0..3)) }", _PER),
          (({"a": b"\x05\x06", "b": BitString(b"\xc0", 6)}, "10 00000101 00000110 10 11"),),
          (({"a": b"\x05", "b": BitString(b"\xc0", 6)}, "a: a size of 1 is outside"), ({"a": b"\x05\x06", "b": BitString(b"\x80", 7)}, "b: a size of 1")),
          (("01 00000101 10 11", "a: a size of 1 is outside"), ("10 00000101 00000110 01 1", "b: a size of 1 is outside")),
          types="Load ::= SEQUENCE { a OCTET STRING (SIZE (2..3)), b BIT STRING (SIZE (2..3)) }"),
    Coded("17.4.7", by_fields("#SEQUENCE-OF { #CONCATENATION { nil #NUL, id #INTEGER (0..15) } } (SIZE (0..3))", _PER),
          (([5, 6], "10 0101 0110"),), (([], "#Load: a size of 0 is outside"), ([5], "a size of 1 is outside"), ([5, 8], "#Load: 8 is outside"),
                                        (5, "a value of the category repetition is needed, and int is given")),
          (("01 0101", "a size of 1 is outside"), ("10 0101 1000", "#Load: 8 is outside the bounds")),
          types="Load ::= SEQUENCE (SIZE (2..3)) OF id INTEGER (0..7)"),
    Coded("17.4.7", by_fields("#SEQUENCE-OF { #CONCATENATION { nil #NUL, id #INTEGER (0..15) } } (SIZE (0..3))", _PER), (([5, 6], "10 0101 0110"), ([], "00")),
          (([5, 8], "#Load: 8 is outside"), (5, "expected a list, got int"), ("56", "expected a list, got str")), (("01 1000", "#Load: 8 is outside the bounds"),),
          types="Load ::= SEQUENCE (SIZE (0..3)) OF id INTEGER (0..7)"),
    Coded("17.4.7", by_fields("#SEQUENCE { a #SEQUENCE { x #INTEGER (0..7), c #CHOICE { p #INTEGER (0..7), q #BOOLEAN }, l #SEQUENCE-OF { #INTEGER "
                              "(0..7) } (SIZE (0..3)) }, nil #NULL }", _PER),
          (({"a": {"x": 3, "c": ("p", 2), "l": [1]}}, "011 0 010 01 001"), ({"a": {"x": 3, "c": ("q", True), "l": [1, 3]}}, "011 1 1 10 001 011")),
          (({"a": {"x": 4, "c": ("p", 2), "l": [1]}}, "#Load: a: x: 4 is outside"), ({"a": {"x": 3, "c": ("p", 4), "l": [1]}}, "a: c: p: 4 is outside"),
           ({"a": {"x": 3, "c": ("p", 2), "l": []}}, "a: l: a size of 0 is outside"), ({"a": {"x": 3, "c": ("p", 2), "l": [1, 4]}}, "a: l: 4 is outside"),
           ({"a": {"x": 3, "c": 5, "l": [1]}}, "must be an (alternative, value) pair"), ({"a": 5}, "expected a dict, got int")),
          (("100 0 010 01 001", "a: x: 4 is outside"), ("011 0 100 01 001", "a: c: p: 4 is outside"), ("011 0 010 00", "a: l: a size of 0 is outside"),
           ("011 0 010 01 100", "a: l: 4 is outside")),
          types="Load ::= SEQUENCE { a SEQUENCE { x INTEGER (0..3), c CHOICE { p INTEGER (0..3), q BOOLEAN }, l SEQUENCE (SIZE (1..2)) OF INTEGER (0..3) } }"),
    Coded("17.4.7", by_fields(f"#SEQUENCE {{ a #INTEGER (0..7) {_GIVEN} #OPTIONAL, nil #NULL }}", _PER), (({"a": 3}, "1 011"), ({}, "0")),
          (({"a": 4}, "a: 4 is outside"),), (("1 100", "a: 4 is outside"),), types="Load ::= SEQUENCE { a INTEGER (0..3) OPTIONAL }"),
    # 19.3.13: a field that nothing maps to has no value, and one that may be absent is
    Coded("19.3.13", by_fields(f"#SEQUENCE {{ x #BOOLEAN {_GIVEN} #OPTIONAL, a #INTEGER (0..7) }}", _PER), (({"a": 5}, "0 101"),),
          unread=(("1 1 101 000", "the field x is there, and nothing gives it a value"),), types="Load ::= SEQUENCE { a INTEGER (0..7) }"),
    Coded("19.3.13", by_fields(f"#SEQUENCE-OF {{ #SEQUENCE {{ x #BOOLEAN {_GIVEN} #OPTIONAL, a #INTEGER (0..7) }} }} (SIZE (2))", _PER),
          (([5, 6], "0 101 0 110"),), unread=(("0 101 1 1 110 0000000", "the field x is there, and nothing gives it a value"),),
          types="Load ::= SEQUENCE OF a INTEGER (0..7)"),
    Coded("19.3.13", by_fields("#CONCATENATION { x #INT (0..1), a #INTEGER (0..7) }", _PER),
          unwritten=(({"a": 5}, "no value is given for it, and nothing sets it"),), types="Load ::= SEQUENCE { a INTEGER (0..7) }"),
    Coded("19.3.13", by_fields("#SEQUENCE { x #SEQUENCE { y #NULL, z #SEQUENCE { } }, a #INTEGER }", "DER"),
          (({"a": 5}, "00110000 00001001 00110000 00000100 00000101 00000000 00110000 00000000 10000000 00000001 00000101"),),
          types="Load ::= SEQUENCE { a INTEGER (0..7) }"),
    Coded("22.1.2.6", dock("load #Load ::= { ENCODING { REPLACE STRUCTURE WITH #C ENCODED BY how } } #C {< #V >} ::= #SEQUENCE { h #SEQUENCE { x "
                           f"#BOOLEAN {_GIVEN} #OPTIONAL, v #V, y #NULL }}, z #NULL }} how {{< #V >}} #C {{< #V >}} ::= {{ ENCODE WITH DER }}", "load"),
          ((5, "00110000 00001001 00110000 00000101 00000010 00000001 00000101 00000101 00000000 00000101 00000000"),),
          unread=(("00110000 00001100 00110000 00001000 00000001 00000001 11111111 00000010 00000001 00000101 00000101 00000000 00000101 00000000",
                   "the field x is there, and nothing gives it a value"),), types="Load ::= INTEGER (0..7)"),
    Coded("19.3.13", by_fields("#CONCATENATION { a #BOOL, x #CHOICE { p #NUL, q #NUL } }", _PER),
          unwritten=(({"a": True}, "#Load.x: no value is given for it, and nothing sets it"),), types=_ONE),
    Coded("19.3.13", by_fields("#CONCATENATION { a #BOOL, r #Rec }", _PER, "#Rec ::= #CONCATENATION { r #Rec }"),
          unwritten=(({"a": True}, "within itself deeper than 64 levels"),), types=_ONE),
    Coded("19.3.13", by_fields("#CONCATENATION { a #BOOL, r #A0 }", _PER, " ".join(f"#A{i} ::= #CONCATENATION {{ a #A{i + 1}, b #A{i + 1} }}"
                                                                                    for i in range(40)) + " #A40 ::= #NUL"), types=_ONE),
    # 19.3.15: what a string contains, and by which rules, goes with its values
    Coded("19.3.15", by_fields("#CONCATENATION { n #INT (0..255), v #OCTETS }", f"{{ ENCODE STRUCTURE {{ v octets {{< n >}} }} WITH {_PER} }}", _OCTETS),
          (({"v": Contained({"a": 7, "b": True})}, "00000010 00000111 10000000", {"v": b"\x30\x06\x80\x01\x07\x81\x01\xff"}),),
          unread=(("00000010 00000111 11000000", "its padding has a bit that is no zero"),),
          types="Load ::= SEQUENCE { v OCTET STRING (CONTAINING Inner) } Inner ::= SEQUENCE { a INTEGER (0..255), b BOOLEAN }"),
    Coded("19.3.15", by_fields("#SEQUENCE { nil #NULL, v #OCTET-STRING }", _PER),
          (({"v": Contained(True)}, "00000011 00000001 00000001 11111111", {"v": b"\x01\x01\xff"}),),
          types="Load ::= SEQUENCE { v OCTET STRING (CONTAINING BOOLEAN ENCODED BY { joint-iso-itu-t asn1(1) ber-derived(2) distinguished-encoding(1) }) }"),
    # 11.3.4.4 a: the items of an enumeration, and as integers their numbers
    Coded("11.3.4.4", by_fields("#SEQUENCE { nil #NULL, v #ENUMERATED, w #ENUMERATED (1..9) }", _PER), (({"v": 9, "w": 1}, "1 0"),),
          (({"v": 2, "w": 1}, "2 is not an enumeration value"),),
          types="Load ::= SEQUENCE { v ENUMERATED { a (1), b (9) }, w ENUMERATED { a (1), b (9) } }"),
    Coded("11.3.4.4", by_fields("#SEQUENCE { nil #NULL, v #INT (0..9) }", _PER), (({"v": 9}, "1001"),),
          types="Load ::= SEQUENCE { v ENUMERATED { a (1), b (9) } }"),
    # a structure within itself, each time by its fields
    Coded("19.3.3", by_fields(f"#CONCATENATION {{ a #BOOLEAN, f #BOOL, n #Load {_GIVEN} #There }}", f"{{ ENCODE STRUCTURE {{ n load {_GIVEN} there "
                              f"{{< f >}} STRUCTURED WITH line }} WITH {_PER} }}", f"{_LINE} {_THERE}"),
          (({"a": True}, "10"), ({"a": True, "n": {"a": False, "n": {"a": True}}}, "11 01 10")),
          types="Load ::= SEQUENCE { a BOOLEAN, n Load OPTIONAL }"),
    Coded("19.3.3", by_fields(f"#CONCATENATION {{ a #BOOLEAN, f #BOOL, n #OCTET-STRING {_GIVEN} #There }}", f"{{ ENCODE STRUCTURE {{ n USE-SET {_GIVEN} "
                              f"there {{< f >}} STRUCTURED WITH line }} WITH Dock }}", f"{_LINE} {_THERE}"),
          (({"a": True}, "10"), ({"a": True, "n": Contained({"a": False})}, "11 00000001 00000000", {"a": True, "n": b"\x30\x03\x80\x01\x00"})),
          types="Load ::= SEQUENCE { a BOOLEAN, n OCTET STRING (CONTAINING Load) OPTIONAL }"),
    Coded("19.3.3", by_fields("#SEQUENCE-OF { #SEQUENCE { n [#TAG] #Load, nil #NULL } }", "In", "In #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED"),
          (([[], [[]]], "00000010 00000000 00000001 00000000"),), types="Load ::= SEQUENCE OF n [8] Load"),
    # X.682 10.7: the types that components tell for others, in the structure, around it and in a list
    Coded("23.10.2.1", by_fields("#CONCATENATION { id #INTEGER (0..7), n #INT (0..63), v #OPEN-TYPE }", f"{{ ENCODE STRUCTURE {{ v any {{< n >}} }} WITH "
                                 f"{_PER} }}", _ANY),
          (({"id": 1, "v": Contained(9)}, "001 000100 1001", {"id": 1, "v": b"\x02\x01\x09"}),
           ({"id": 2, "v": Contained(True)}, "010 000001 1", {"id": 2, "v": b"\x01\x01\xff"}),
           ({"id": 3, "v": Contained({"id": 2, "v": Contained(False)})}, "011 010011 010 00000001 00000000",
            {"id": 3, "v": b"\x30\x08\x80\x01\x02\xa1\x03\x01\x01\x00"})),
          (({"id": 2, "v": Contained(9)}, "BOOLEAN"),), types=f"{_TABLE} Load ::= SEQUENCE {{ id CL.&id ({{S}}), v CL.&T ({{S}}{{@id}}) }}"),
    Coded("23.10.2.1", by_fields("#CONCATENATION { n #INT (0..63), v #OPEN-TYPE, id #INTEGER (0..7) }", f"{{ ENCODE STRUCTURE {{ v any {{< n >}} }} WITH "
                                 f"{_PER} }}", _ANY), (({"id": 2, "v": Contained(True)}, "000001 1 010", {"id": 2, "v": b"\x01\x01\xff"}),),
          types=f"{_TABLE} Load ::= SEQUENCE {{ id CL.&id ({{S}}), v CL.&T ({{S}}{{@id}}) }}"),
    Coded("18.2.6", by_fields("#SEQUENCE { id #INTEGER (0..7), nil #NULL, v #OPEN-TYPE }", _PER),
          (({"id": 2, "v": Contained(True)}, "010 00000001 10000000", {"id": 2, "v": b"\x01\x01\xff"}),),
          types=f"{_TABLE} Load ::= SEQUENCE {{ id CL.&id ({{S}}), v CL.&T ({{S}}{{@id}}) }}"),
    Coded("18.2.6", by_fields("#SEQUENCE { id #INTEGER (0..7), in #SEQUENCE-OF { v #CHOICE { a #OPEN-TYPE, b #NULL } } }", _PER),
          (({"id": 2, "in": [("a", Contained(True)), ("b", NULL)]}, "010 00000010 0 00000001 10000000 1",
            {"id": 2, "in": [("a", b"\x01\x01\xff"), ("b", NULL)]}),),
          types=f"{_TABLE} Load ::= SEQUENCE {{ id CL.&id ({{S}}), in SEQUENCE OF v CHOICE {{ a CL.&T ({{S}}{{@id}}), b NULL }} }}"),
    Coded("18.2.6", by_fields("#SEQUENCE { id #INTEGER (0..7), in #SEQUENCE { b #BOOLEAN, v #OPEN-TYPE } }", "DER"),
          (({"id": 2, "in": {"b": False, "v": Contained(True)}}, "00110000 00001101 10000000 00000001 00000010 10100001 00001000 10000000 00000001 "
            "00000000 10100001 00000011 00000001 00000001 11111111", {"id": 2, "in": {"b": False, "v": b"\x01\x01\xff"}}),),
          types=f"{_TABLE} Load ::= SEQUENCE {{ id CL.&id ({{S}}), in SEQUENCE {{ b BOOLEAN, v CL.&T ({{S}}{{@id}}) }} }}"),
    # among fields that are told: a value of the type says how long another one is
    Coded("22.4.2.5", by_fields("#CONCATENATION { n #INTEGER (0..7), v #OCTETS }", f"{{ ENCODE STRUCTURE {{ v {{ REPETITION-ENCODING {{ REPETITION-SPACE "
                                f"{_VARIES} MULTIPLE OF repetitions DETERMINED BY field-to-be-used USING n }} }} }} WITH {_PER} }}"),
          (({"n": 1, "v": b"a"}, "001 01100001"),), (({"n": 2, "v": b"a"}, "2"),), types="Load ::= SEQUENCE { n INTEGER (0..7), v OCTET STRING }"),
    Coded("21.3.4", by_fields("#CONCATENATION { n #INTEGER (0..7), v #OCTETS }", f"{{ ENCODE STRUCTURE {{ v octets {{< n >}} }} WITH {_PER} }}", _OCTETS),
          (({"n": 1, "v": b"a"}, "001 01100001"),), (({"n": 2, "v": b"a"}, "the value given is 2, and what it tells is 1"),),
          types="Load ::= SEQUENCE { n INTEGER (0..7), v OCTET STRING }"),
    Coded("23.10.2.1", by_fields("#CONCATENATION { id #INTEGER (0..7), n #INT (0..63), v #OPEN-TYPE }", "{ ENCODE STRUCTURE { v any {< n >} } WITH "
                                 "In }", f"{_ANY} In #ENCODINGS ::= {{ load }} COMPLETED BY {_PER}"),
          (({"id": 3, "v": Contained({"id": 2, "v": Contained(False)})}, "011 001010 010 000001 0",
            {"id": 3, "v": b"\x30\x08\x80\x01\x02\xa1\x03\x01\x01\x00"}),), (({"id": 2, "v": Contained(9)}, "BOOLEAN"),),
          types=f"{_TABLE} Load ::= SEQUENCE {{ id CL.&id ({{S}}), v CL.&T ({{S}}{{@id}}) }}"),
    # the order of a SET is that of the tags of the fields, whose classes the source has
    Coded("19.3.10", by_fields("#SET { x [#TAG(1)] #BOOLEAN, y [#TAG(2)] #BOOLEAN }", "Flips", _FLIPS),
          (({"x": True, "y": False}, "1 0"), ({"x": True, "y": True}, "0 0"), ({"x": False, "y": True}, "0 1")),
          types="Load ::= SET { x [1] BOOLEAN, y [APPLICATION 2] BOOLEAN }"),
    Coded("19.3.10", by_fields("#SET { x [#TAG(1)] #BOOLEAN, y [#TAG(2)] #BOOLEAN }", "PER-BASIC-UNALIGNED"),
          (({"x": True, "y": False}, "0 1"),), types="Load ::= SET { x [1] BOOLEAN, y [APPLICATION 2] BOOLEAN }"),
    Coded("19.3.10", by_fields("#SEQUENCE-OF { #SET { n [#TAG(1)] #NULL, a [#TAG(2)] #BOOLEAN } }", "Marks", _MARKS),
          (([True], "00000001 1 0"),), types="Load ::= SEQUENCE OF a [APPLICATION 2] BOOLEAN"),
    # the nulls beside what each element goes to have their only value
    Coded("19.3.13", by_fields("#SEQUENCE-OF { #SEQUENCE { a #BOOLEAN, n #NULL } }", "DER"),
          (([True], octets("30073005 0101FF 0500")), ([], octets("3000"))), types="Load ::= SEQUENCE OF a BOOLEAN"),
    # 21.7.10: a handle tells the end of the list that one of a type is mapped to
    Coded("17.4.8", dock(f"{_ROWS} last #BOOLEAN ::= {{ ENCODING-SPACE SIZE 2 TRUE-PATTERN bits:'11'B FALSE-PATTERN bits:'10'B "
                         "EXHIBITS HANDLE \"kind\" AT { 0 } AS bits:'1'B }", "list | last"),
          (({"l": [1, 2], "b": True}, "00001 00010 11"), ({"l": [], "b": False}, "10")), types=_LISTS),
)  # fmt: skip

_ORDER = "ORDERED VALUES"
_EIGHT = "Load ::= INTEGER (0..7)"

_ANY_NUMBER = "#Load ::= #INT (MIN..MAX)"
_TO_THE_END = (
    "ENCODING { ENCODING-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER }"
)
#: Numbers of more digits than Python writes, given or read.
LONG = (
    Long("19.4", onto("#INT (0..100)", "TRANSFORMS { { INT-TO-INT increment:1 } }", "#Load ::= #INT (0..MAX)"), -(1 << 20000),
         "a number of 20001 bits is outside the bounds"),
    Long("19.6.9", onto("#CHOICE { a #INT (0..9) }", "DISTRIBUTION { 0..9 TO a }", _ANY_NUMBER), 1 << 20000,
         "a number of 20001 bits is mapped to no field"),
    Long("19.7.9", onto("#BITS (SIZE (1))", "TO BITS { 0..1 TO '0'B..'1'B }", _ANY_NUMBER), 1 << 20000,
         "a number of 20001 bits is mapped to no bitstring"),
    Long("19.5.11", onto("#INT (0..MAX)", "ORDERED VALUES", f"#Load ::= #INT (0..100) all #Other ::= {{ {_TO_THE_END} }}", encoded="all"),
         "01" + "0" * 19998, "a number of 19999 bits is value a number of 19999 bits in its order, where the other has 101"),
)  # fmt: skip

UNPLANNED = (
    # 19.4
    Unplanned("19.4.5", onto("#BOOL", _FLIP), "#Load is of no category that transforms have", "Load ::= NULL"),
    Unplanned("19.4.5", onto("#CONCATENATION { a #BOOL }", _FLIP), "#Other is of no category that transforms have", "Load ::= BOOLEAN"),
    Unplanned("24.9.6", onto("#INT (0..3)", "TRANSFORMS { { BITS-TO-INT AS positive-int } }"), "BITS-TO-INT is not reversible",
              "Load ::= BIT STRING (SIZE (2))"),
    Unplanned("24.2.7", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { INT-TO-BITS AS positive-int SIZE 12 } }"),
              "the transforms make a bitstring, and Yard.#Other is of the category octetstring", _EIGHT),
    Unplanned("24.2.7", onto("#OCTETS", "TRANSFORMS { { INT-TO-BITS AS positive-int SIZE variable } }"),
              "and Yard.#Other is of the category octetstring", _EIGHT),
    Unplanned("24.2.7", onto("#INT (0..7)", "TRANSFORMS { { INT-TO-CHARS } }"), "and Yard.#Other is of the category integer", _EIGHT),
    Unplanned("24.2.7", onto("#CHARS (SIZE (2))", "TRANSFORMS { { OCTETS-TO-COMPOSITE-BITS }, { BITS-TO-CHAR } }"),
              "and Yard.#Other is of the category characterstring", "Load ::= OCTET STRING (SIZE (2))"),
    Unplanned("24.2.7", onto("#BITS", "TRANSFORMS { { BOOL-TO-BOOL } }"), "BOOL-TO-BOOL", _EIGHT),
    # 19.5
    Unplanned("19.5.3", onto("#INT (0..7)", _ORDER), "#Load has no order of values", "Load ::= SEQUENCE { a BOOLEAN, b BOOLEAN }"),
    Unplanned("19.5.3", onto("#INT (0..7)", _ORDER), "#Load has no order of values", "Load ::= SEQUENCE { a BOOLEAN OPTIONAL }"),
    Unplanned("19.5.3", onto("#INT (0..7)", _ORDER), "#Load has no order of values", "Load ::= SEQUENCE OF BOOLEAN"),
    Unplanned("19.5.3", onto("#BITS (SIZE (1))", _ORDER), "#Other has no order of values", "Load ::= BOOLEAN"),
    Unplanned("19.5.4.1", onto("#INT (0..7)", _ORDER), "#Load has no end of its values", "Load ::= REAL (0 | 1)"),
    Unplanned("19.5.4.2", onto("#CHOICE { a #INTEGER (0..MAX), b #BOOLEAN }", _ORDER), "has values without an end, and is not the last one",
              _EIGHT),
    Unplanned("19.5.10", onto(_NEAR, _ORDER), "integers without a least one have no order", "Load ::= INTEGER (MIN..7)"),
    Unplanned("19.5.10", onto("#INTEGER", _ORDER), "integers without a least one have no order", "Load ::= BOOLEAN"),
    Unplanned("19.5.4", onto("#CHOICE { more #Other, none #NUL }", _ORDER), "#Other stands within itself, and has no order", _EIGHT),
    Unplanned("19.5.14", onto("#CHOICE { a [#TAG(1)] #BOOL, b [#TAG] #BOOL }", _ORDER), "b begins with a tag that has no number", _EIGHT),
    Unplanned("19.5.13", onto("#CONCATENATION { a #BITS, b #BITS }", _ORDER), "#Load has no order of values", "Load ::= BIT STRING"),
    Unplanned("19.5.13", onto("#CONCATENATION { a #BITS OPTIONAL-ENCODING #OPTIONAL }", _ORDER), "#Load has no order", "Load ::= BIT STRING"),
    Unplanned("19.5.13", onto("#SEQUENCE-OF { #BITS } (SIZE (1))", _ORDER), "#Load has no order of values", "Load ::= BIT STRING"),
    Unplanned("19.5.13", onto("#CONCATENATION { a #OCTETS }", _ORDER), "#Load has no order of values", "Load ::= BIT STRING"),
    Unplanned("19.5.13", onto("#CONCATENATION { a #Other }", _ORDER), "#Load has no order of values", "Load ::= BIT STRING"),
    Unplanned("19.5.7", onto("#A0", _ORDER, " ".join(f"#A{i} ::= #CHOICE {{ a #A{i + 1} }}" for i in range(64)) + " #A64 ::= #CHOICE { a #NUL }"),
              "structures stand more than 64 deep within one another", _EIGHT),
    # 19.6
    Unplanned("19.6.3", onto(_NEAR, _APART), "#Load is of no integer category", "Load ::= BOOLEAN"),
    Unplanned("19.6.4", onto("#INT", _APART), "#Other is no structure of alternatives", _EIGHT),
    Unplanned("19.6.4", onto("#CONCATENATION { near #INT (0..3), far #INT (4..19) OPTIONAL-ENCODING #OPTIONAL }", _APART),
              "nor one whose components are all optional", _EIGHT),
    Unplanned("19.6.4", onto("#CHOICE { near #INT (0..3), far #INT (4..19), more #CHOICE { more #BOOL } }", _APART),
              "two fields of the structure are called more", _EIGHT),
    Unplanned("19.6.4", onto("#CHOICE { near #INT (0..3), far #INT (4..19), c #Two, d #Two }", _APART, "#Two ::= #CONCATENATION { x #BOOL }"),
              "two fields of the structure are called x", _EIGHT),
    Unplanned("19.6.4", onto("#CHOICE { near #INT (0..3), far #INT (4..19), c #CONCATENATION { x [#TAG] #BOOL } }", _APART),
              "x begins with a tag that has no number", _EIGHT),
    Unplanned("19.6.4", onto("#CHOICE { near #INT (0..3), far #INT (4..19), c #SEQUENCE-OF { [#TAG] #BOOL } }", _APART),
              "an element begins with a tag that has no number", _EIGHT),
    Unplanned("19.6.4", onto("#CHOICE { near #INT (0..3), far #INT (4..19), c #More } #More ::= #CONCATENATION { d #More OPTIONAL-ENCODING "
                             "#OPTIONAL }", _APART), "two fields of the structure are called d", _EIGHT),
    Unplanned("19.6.5", onto("#CHOICE { near #INT (0..3), other #INT (4..19) }", _APART), "far is no field at the top of Yard.#Other", _EIGHT),
    Unplanned("19.6.5", onto("#CHOICE { near #INT (0..3), c #CHOICE { far #INT (4..19) } }", _APART), "far is no field at the top of", _EIGHT),
    Unplanned("19.6.5", onto("#CHOICE { near #INT (0..3), far #BOOL }", _APART), "far is of no integer category", _EIGHT),
    # 19.7
    Unplanned("19.7.2", onto("#BITS", _CODES), "Harbour.#Load is mapped to Yard.#Other, and not an integer to a bitstring", "Load ::= BOOLEAN"),
    Unplanned("19.7.3", onto("#OCTETS", _CODES), "Harbour.#Load is mapped to Yard.#Other, and not an integer to a bitstring", _EIGHT),
    Unplanned("19.7.19", onto("#BITS (SIZE (2..3))", _CODES), "a size of 1 is outside the bounds of its class", _EIGHT),
    Unplanned("19.1.6", onto("#BITS", "TO BITS { 0 TO '01'B, 1 TO '01'B }"), "two integers are mapped to one bitstring", _EIGHT),
    Unplanned("19.1.6", onto("#BITS", "TO BITS { 0 .. 2 TO '000'B .. '010'B, 5 .. 6 TO '010'B .. '011'B }"),
              "two integers are mapped to one bitstring", _EIGHT),
    Unplanned("23.2.3.9", onto("#BITS", "TO BITS { 0 TO '0'B, 1 TO '01'B }", _ALONE, encoded="alone"),
              "one of its values begins another one", _EIGHT),
    Unplanned("23.2.3.9", onto("#BITS", "VALUES { 0 TO '0'B, 1 TO ''B }", _ALONE, encoded="alone"), "one of its values begins another one", _EIGHT),
    Unplanned("23.2.3.9", onto("#BITS", "TO BITS { 0 .. 65536 TO '00000000000000000'B .. '10000000000000000'B }", _ALONE, encoded="alone"),
              "which of its 65537 values it is, and BCIR reads 65536 of them at most", _EIGHT),
    Unplanned("23.2.3.9", onto("#BITS", _CODES, "alone #BITS ::= { REPETITION-ENCODING { ALIGNED TO 2 REPETITION-SPACE ALIGNMENT aligned } }",
                               encoded="alone"),
              "only where its bits stand one behind another", _EIGHT),
    # 19.2
    Unplanned("19.2.4", onto("#BOOL", "VALUES { 1 TO 1 }"), "1 is no value of Yard.#Other", _EIGHT),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { 1 TO TRUE }"), "TRUE is no value of Yard.#Other", _EIGHT),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { 1.0 TO 1 }"), "1.0 is no value of Harbour.#Load", _EIGHT),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { \"a\" TO 1 }"), "is no value of Harbour.#Load", "Load ::= OCTET STRING"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { { a TRUE } TO 1 }"), "#Load is of a category without a value notation",
              "Load ::= SEQUENCE { a BOOLEAN }"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { \"a\" TO 1 }"), "(X.692 19.2.4)", "Load ::= NumericString"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { \"P1Y\" TO 1 }"), "(X.692 19.2.4)", "Load ::= TIME"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { \"2026-13-01\" TO 1 }"), "(X.692 19.2.4)", "Load ::= DATE"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { { 2 5 6 } TO 1 }"), "#Load has relative object identifiers", "Load ::= RELATIVE-OID"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { { 1 40 } TO 1 }"), "is no object identifier", "Load ::= OBJECT IDENTIFIER"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { 1 2 TO 3 }"), "1 2 is no value of Harbour.#Load", _EIGHT),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { -'01'B TO 3 }"), "(X.692 19.2.4)", "Load ::= BIT STRING"),
    Unplanned("24.14.4", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble }, { COMPOSITE-BITS-TO-BITS } }"),
              "the transforms make a bitstring, and Yard.#Other is of the category octetstring", "Load ::= BIT STRING (SIZE (8..16))"),
    Unplanned("24.14.4", onto("#OCTETS (SIZE (2))", "TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble }, { COMPOSITE-BITS-TO-BITS } }"),
              "the transforms make a bitstring, and Yard.#Other is of the category octetstring", "Load ::= OCTET STRING"),
    Unplanned("19.2.4", onto("#INT (0..7)", "VALUES { x TO 1 }"), "x is no value of Harbour.#Load", _EIGHT),
    Unplanned("19.2.7", onto("#INT (0..7)", "VALUES { 1 TO 8 }"), "8 is outside the bounds of its class", _EIGHT),
    Unplanned("19.2.7", onto("#BITS (SIZE (2))", "VALUES { 1 TO '1'B }"), "a size of 1 is outside the bounds of its class", _EIGHT),
    Unplanned("19.1.6", onto("#INT (0..7)", "VALUES { '0A'H TO 1, '00001010'B TO 2 }"), "is mapped twice", "Load ::= OCTET STRING"),
    Unplanned("19.1.6", onto("#OCTETS (SIZE (1))", "VALUES { 1 TO '0A'H, 2 TO '00001010'B }"), "is mapped twice", _EIGHT),
    Unplanned("19.1.6", onto("#INT (0..7)", "VALUES { 1.0 TO 1, 10E-1 TO 2 }"), "is mapped twice", "Load ::= REAL"),
    # 19.3
    Unplanned("19.3.4", by_fields("[#TAG] #CONCATENATION { a #BOOL }", _PER), "Harbour.#Load begins with two tags",
              "Load ::= [1] Two Two ::= [2] SEQUENCE { a BOOLEAN }"),
    Unplanned("19.3.4", by_fields("[#TAG(1)] #Deep #Deep ::= [#TAG(2)] #CONCATENATION { a #BOOL }", _PER), "Yard.#Other begins with two tags", _ONE),
    Unplanned("19.3.4", by_fields("#SEQUENCE-OF { [#TAG(1)] #CONCATENATION { a #BOOL } }", _PER), "what Yard.#Other repeats begins with a tag",
              "Load ::= SEQUENCE OF a BOOLEAN"),
    Unplanned("19.3.5", by_fields("#INT (0..7)", _PER), "is no structure", _EIGHT),
    Unplanned("19.3.5", by_fields("#INT (0..7)", _PER), "is no structure", _ONE),
    Unplanned("19.3.5", by_fields("#CHOICE { a #BOOL }", _PER), "is a structure by #CHOICE, and Yard.#Other by #CHOICE", "Load ::= CHOICE { a BOOLEAN }"),
    Unplanned("19.3.5", by_fields("#SEQUENCE-OF { #CONCATENATION { a #BOOL } }", _PER), "is a structure by #SEQUENCE, and Yard.#Other by #SEQUENCE-OF",
              _ONE),
    Unplanned("19.3.5", by_fields("#CONCATENATION { a #BOOL }", _PER), "by #SEQUENCE-OF, and Yard.#Other by #CONCATENATION",
              "Load ::= SEQUENCE OF a BOOLEAN"),
    Unplanned("19.3.5", by_fields("#SEQUENCE-OF { #SEQUENCE-OF { a #BOOL } }", _PER), "repeats #SEQUENCE-OF, which is no concatenation",
              "Load ::= SEQUENCE OF a BOOLEAN"),
    Unplanned("19.3.8", by_fields("#CONCATENATION { b #BOOL }", _PER), "a is no field at the top of Yard.#Other", _ONE),
    Unplanned("19.3.8", by_fields("#CONCATENATION { b #CONCATENATION { a #BOOL } }", _PER), "a is no field at the top of Yard.#Other", _ONE),
    Unplanned("19.3.8", by_fields("#SEQUENCE-OF { #CONCATENATION { a #BOOL } }", _PER), "what Harbour.#Load repeats has no identifier",
              "Load ::= SEQUENCE OF BOOLEAN"),
    Unplanned("19.3.9", by_fields(f"#SEQUENCE {{ a #BOOL {_GIVEN} #OPTIONAL }}", _PER), "a is optional on one side alone", _ONE),
    Unplanned("19.3.9", by_fields("#SEQUENCE { a #BOOL }", _PER), "a is optional on one side alone", "Load ::= SEQUENCE { a BOOLEAN OPTIONAL }"),
    Unplanned("19.3.10", by_fields("#CONCATENATION { a [#TAG(4)] #BOOL }", _PER), "a has the tag number 4, and what is mapped to it has 5",
              "Load ::= SEQUENCE { a [5] BOOLEAN }"),
    Unplanned("19.3.10", by_fields("#CONCATENATION { a #BOOL }", _PER), "a begins with no tag, and what is mapped to it has one",
              "Load ::= SEQUENCE { a [5] BOOLEAN }"),
    Unplanned("19.3.11", by_fields("#CONCATENATION { a [#TAG] #BOOL }", _PER), "a begins with a tag that has no number", _ONE),
    Unplanned("18.2.3", by_fields("#SEQUENCE { a [#TAG(4)] #BOOLEAN }", "DER"), "ask for more than the number of the tag #TAG(4)", _ONE),
    Unplanned("18.2.3", by_fields("#CONCATENATION { a [#TAG(4)] #BOOLEAN }", "DER"), "ask for more than the number of the tag #TAG(4)", _ONE),
    Unplanned("19.3.12", by_fields("#CONCATENATION { a #INT }", _PER), "a is not of the same class on both sides", _ONE),
    Unplanned("19.3.12", by_fields("#CONCATENATION { a #SEQUENCE { y #BOOL } }", _PER), "a is not of the same class on both sides",
              "Load ::= SEQUENCE { a SEQUENCE { x BOOLEAN } }"),
    Unplanned("19.3.12", by_fields("#CONCATENATION { a #SEQUENCE { x [#TAG(1)] #BOOL } }", _PER), "a is not of the same class on both sides",
              "Load ::= SEQUENCE { a SEQUENCE { x [2] BOOLEAN } }"),
    Unplanned("19.3.12", by_fields("#CONCATENATION { a #SEQUENCE { x #BOOL } }", _PER), "a is not of the same class on both sides",
              "Load ::= SEQUENCE { a SEQUENCE { x BOOLEAN OPTIONAL } }"),
    Unplanned("19.3.12", by_fields("#CONCATENATION { a #SEQUENCE { x #INT } }", _PER), "x is not of the same class on both sides",
              "Load ::= SEQUENCE { a SEQUENCE { x BOOLEAN } }"),
    Unplanned("19.3.12", by_fields("#CONCATENATION { a #SET { x #BOOL } }", _PER), "a is not of the same class on both sides",
              "Load ::= SEQUENCE { a SEQUENCE { x BOOLEAN } }"),
    Unplanned("19.3.15", by_fields("#SEQUENCE { v #OCTET-STRING (SIZE (2)) }", _PER), "v has a size, and what goes there is a string with contents",
              "Load ::= SEQUENCE { v OCTET STRING (CONTAINING BOOLEAN) }"),
    Unplanned("18.2.3", by_fields("#SEQUENCE { v #ENUMERATED (0..9) }", _PER), "no enumeration is known for this #ENUMERATED",
              "Load ::= SEQUENCE { v ENUMERATED { a (1), b (9) } }"),
    Unplanned("17.4.2", by_fields("#Crate", _PER), "has the components of an ASN.1 type", _ONE + " Crate ::= SEQUENCE { a BOOLEAN }"),
    Unplanned("22.5.2.6", flagged(f"#CONCATENATION {{ f #BOOLEAN, a #INTEGER (0..7) {_GIVEN} #There }}"),
              "f has a value of the ASN.1 type, and a field that is set has none",
              "Load ::= SEQUENCE { f BOOLEAN, a INTEGER (0..7) OPTIONAL }"),
    # 19.1
    Unplanned("19.1.3", onto("[#TAG(4)] #BOOL", _FLIP), "#Other has the tag number 4, and what is mapped to it has 5", "Load ::= [5] BOOLEAN"),
    Unplanned("19.1.3", onto("#BOOL", _FLIP), "#Other begins with no tag, and what is mapped to it has one", "Load ::= [5] BOOLEAN"),
    Unplanned("19.1.4", onto("[#TAG] #BOOL", _FLIP), "#Other begins with a tag that has no number", "Load ::= BOOLEAN"),
    Unplanned("19.1.4", onto("[#TAG] #Inner #Inner ::= [#TAG] #BOOL", _FLIP), "#Other begins with a tag that has no number", "Load ::= [5] BOOLEAN"),
    # 17.4
    Unplanned("17.1.4", dock("load #Load ::= { USE #Load MAPPING ORDERED VALUES WITH Dock }", "load"), "encodes it by itself, without an end",
              _EIGHT),
    Unplanned("17.1.4", dock("load #Load ::= { USE #Other MAPPING ORDERED VALUES WITH Dock } #Other ::= #INT (0..7) other #Other ::= { USE #Load "
                             "MAPPING ORDERED VALUES WITH Dock }", "load | other"), "encodes it by itself, without an end", _EIGHT),
    Unplanned("17.4.1", dock(f"#Load ::= #CONCATENATION {{ h #Head, v #BOOL OPTIONAL-ENCODING #There }} #There ::= #OPTIONAL #Head ::= "
                             "#CONCATENATION { f #BOOL } #Deep ::= #CONCATENATION { g #Head } head #Head ::= { USE #Deep MAPPING ORDERED VALUES "
                             "WITH PER-BASIC-UNALIGNED } there {< REFERENCE:r >} #There ::= { PRESENCE DETERMINED BY field-to-be-set USING r } load "
                             f"#Load ::= {{ ENCODE STRUCTURE {{ h head, v USE-SET OPTIONAL-ENCODING there {{< h.f >}} STRUCTURED WITH line }} WITH "
                             f"PER-BASIC-UNALIGNED }} {_LINE}", "load"), "a reference leads into it, where the values of another structure stand"),
    Unplanned("21.7.10", dock(_ROWS, "list"), "#Load.b does not exhibit the handle 'kind', which tells it", _LISTS),
)  # fmt: skip

WAYS = (
    # 19.1.2: what both sides stand for is found at the end of their names, however many these are
    Way("19.1.2", "#Load ::= #A0 load #Load ::= { USE #Other MAPPING TRANSFORMS { { INT-TO-INT increment:1 } } WITH PER-BASIC-UNALIGNED } #Other "
        "::= #INT (1..6)", "#A{i} ::= #A{j}", "#A{i} ::= #INT (0..5)", "load", 5, "10100000", _BY_NAMES),
    Way("19.1.4", f"#Load ::= #INT (0..5) load #Load ::= {{ USE #A0 MAPPING TRANSFORMS {{ {{ INT-TO-INT increment:1 }} }} WITH Shed }} {_T3} {_SHED}",
        "#A{i} ::= #A{j}", "#A{i} ::= [#TAG(5)] #INT (1..6)", "load", 5, "10110100", _BY_NAMES),
    Way("19.5.3", "#Load ::= #BOOL load #Load ::= { USE #A0 MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED }", "#A{i} ::= #A{j}",
        "#A{i} ::= #CONCATENATION {{ a #INT (0..1) }}", "load", False, "10000000", _BY_NAMES),
    Way("19.5.13", "#Load ::= #BITS (SIZE (8)) load #Load ::= { USE #A0 MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED }", "#A{i} ::= #A{j}",
        "#A{i} ::= #CONCATENATION {{ a #BITS (SIZE (8)) }}", "load", BitString(b"\x55", 0), "01010101", _BY_NAMES),
    # 19.3.3: the fields of both sides, and what the target repeats, are found at the end of their names as well
    Way("19.3.3", f"#Load ::= #A0 load #Load ::= {{ USE #Other MAPPING FIELDS WITH {_PER} }} #Other ::= #CONCATENATION {{ b #BOOL, a #INT "
        "(0..7) }", "#A{i} ::= #A{j}", "#A{i} ::= #CONCATENATION {{ a #INT (0..7), b #BOOL }}", "load", {"a": 5, "b": True}, "11010000",
        _BY_NAMES),
    Way("19.3.3", f"#Load ::= #CONCATENATION {{ a #INT (0..7), b #BOOL }} load #Load ::= {{ USE #A0 MAPPING FIELDS WITH {_PER} }}",
        "#A{i} ::= #A{j}", "#A{i} ::= #CONCATENATION {{ b #BOOL, a #INT (0..7) }}", "load", {"a": 5, "b": True}, "11010000", _BY_NAMES),
    Way("19.3.3", f"#Load ::= #SEQUENCE-OF {{ a #BOOL }} (SIZE (2)) load #Load ::= {{ USE #Other MAPPING FIELDS WITH {_PER} }} #Other ::= "
        "#SEQUENCE-OF { #A0 } (SIZE (2))", "#A{i} ::= #A{j}", "#A{i} ::= #CONCATENATION {{ n #NUL, a #BOOL }}", "load", [True, False], "10000000",
        _BY_NAMES),
    Way("19.3.12", f"#Load ::= #CONCATENATION {{ a #A0 }} load #Load ::= {{ USE #Other MAPPING FIELDS WITH {_PER} }} #Other ::= #CONCATENATION "
        "{ a #INT (0..7) }", "#A{i} ::= #A{j}", "#A{i} ::= #INT (0..5)", "load", {"a": 5}, "10100000", _BY_NAMES),
)  # fmt: skip
