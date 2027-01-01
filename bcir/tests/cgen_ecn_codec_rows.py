"""Specifications that hold the compiled tables of X.692 (`bcir.asn1.cgen_ecn_codec`) and their runtime to the oracle,
beside the rows that hold the oracle to its clauses (`asn1_x692_bits`, `asn1_x692_maps`).

The oracle says what is right here, so a row has only what to ask it: values to write, and bits to read beside those that
are written. `TABLES` has them by what they are about, `FAR` what goes beyond the 64 bits of the runtime's numbers. The
names are our own (X.692 Annex D's are not used)."""

from __future__ import annotations

from typing import NamedTuple

from bcir.asn1.codec import NULL
from bcir.asn1.ecn_codec import MISSING
from bcir.asn1.schema import Contained
from bcir.asn1.values import BitString
from bcir.tests.asn1_x692_bits import (
    SIDED,
    _BY_KIND,
    _ENDED,
    _FIXED,
    _FREE,
    _KINDS,
    _LEFT,
    _LINE,
    _MAY,
    _OF,
    _OUT,
    _THERE,
    _TO_THE_END,
    _VARIES,
    after,
    dock,
    doubtful,
    ended,
    item,
    kind,
    led,
    number,
    one,
    pointed,
    row,
    swapped,
    text,
)
from bcir.tests.asn1_x692_maps import _ALONE, by_fields, onto


class Asked(NamedTuple):
    """`what` it is about, the text of the specification, the ASN.1 types it is for, the values and the bits. `none` says
    that no value of the row has an encoding, `scratch` how many octets of memory the program needs for one."""

    what: str
    text: str
    types: str = ""
    values: tuple = ()
    read: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()
    none: bool = False
    scratch: int = 1 << 17


def bits(text: str) -> BitString:
    octets = int(text.ljust(-(-len(text) // 8) * 8, "0") or "0", 2)
    return BitString(octets.to_bytes(-(-len(text) // 8), "big"), -len(text) % 8)


def _by_steps(*steps: str) -> str:
    return "TRANSFORMS { " + ", ".join(f"{{ {step} }}" for step in steps) + " }"


_LAST = (1 << 63) - 1
_PER = "Dock #ENCODINGS ::= PER-BASIC-UNALIGNED"
_SET, _USED = "DETERMINED BY field-to-be-set USING r", "DETERMINED BY field-to-be-used USING r"
#: An integer or a string whose space a field tells, and an optional component that one tells.
_NUMBER = f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }}"
_ASKED = f"there {{< REFERENCE:r >}} #OPTIONAL ::= {{ PRESENCE {_USED} }}"
_LENGTHS = tuple(bits(("10110" * 4)[:n]) for n in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13))


def _in_parts(parts: str, more: str = "") -> str:
    """#Load with these components encoded one by one."""
    return dock(
        f"load #Load ::= {{ ENCODE STRUCTURE {{ {parts} }} WITH PER-BASIC-UNALIGNED }} {more}",
        "load",
    )


# --- what PER writes by itself -------------------------------------------------------------------------------------

_PLAIN = "Load ::= SEQUENCE { a INTEGER (0..3), s SEQUENCE { x NULL }, l SEQUENCE OF NULL, c CHOICE { y NULL } }"
_FINE = {"a": 1, "s": {"x": NULL}, "l": [NULL], "c": ("y", NULL)}
_WRONG = (
    *({**_FINE, name: value} for name in _FINE for value in (1, True, b"1", "1", bits("1"), NULL, [NULL, NULL])),
    *({name: value for name, value in _FINE.items() if name != gone} for gone in _FINE),
    5, NULL, "a",
)  # fmt: skip
_NESTED = ({}, {"a": {"c": 5}}, {"a": {"b": 3, "c": 5}}, {"a": {"b": 4, "c": 5}}, {"a": {"c": 6}})
_EACH = {"l": [("x", True), ("y", "ab")], "b": bits("101"), "h": b"\xa5", "e": 1}


def _behind_its_length(octets: str) -> str:
    """The bits of octets, and in front of them the octet that says how many they are."""
    return "".join(f"{one:08b}" for one in (len(octets) // 2, *bytes.fromhex(octets)))


def _within(levels: int) -> list:
    """An empty list within so many others."""
    out: list = []
    for _ in range(levels):
        out = [out]
    return out


BY_PER = (
    Asked("bits in blocks of 16K", _PER, "Load ::= BIT STRING",
          tuple(bits("1" * n) for n in (127, 128, 16383, 16384, 16385, 65536, 81925))),
    Asked("octets in blocks", _PER, "Load ::= OCTET STRING (SIZE (100..MAX))",
          tuple(bytes(i % 251 for i in range(n)) for n in (99, 100, 128, 16384, 20000))),
    Asked("characters of one bit in blocks", _PER, 'Load ::= SEQUENCE OF IA5String (FROM ("ab"))', (["ab" * 8200, "", "b"],)),
    Asked("a list in blocks", _PER, "Load ::= SEQUENCE OF BOOLEAN", tuple([i % 3 == 0 for i in range(n)] for n in (5, 200, 16390)),
          scratch=1 << 22),
    Asked("characters without bits", _PER, 'Load ::= IA5String (FROM ("a"))', ("", "a", "aaa", "ab", "a" * 81921),
          ("11000001 11000001 00000000", "11000010 00000000", "11000100 11000001 00000000"), scratch=1 << 22),
    Asked("any character of seven bits", _PER, "Load ::= IA5String (SIZE (0..3))", ("", "ab", "abcd", "\x7f\x00", "\x80", "\u00e9")),
    Asked("characters by their number among the others", _PER, 'Load ::= IA5String (FROM ("aceg")) (SIZE (2))', ("ac", "ge", "ab", "a", "zz")),
    Asked("a number that no character has", _PER, 'Load ::= NumericString (FROM ("0".."4")) (SIZE (2))', ("04", "35", "  ")),
    Asked("a number that is itself a character", _PER, "Load ::= IA5String (FROM ({0,5}..{0,9})) (SIZE (2))", ("\x05\x09", "\x04\x05")),
    Asked("UTF-8", _PER, "Load ::= UTF8String", ("", "a", "\x7f\x80", "\u07ff\u0800", "\uffff\U00010000\U0010ffff", "\ud800", "a\udfffb"),
          ("00000001 01111111", "00000010 11000010 10000000", "00000010 11000001 10111111", "00000011 11100000 10011111 10111111",
           "00000011 11101101 10100000 10000000", "00000100 11110000 10001111 10111111 10111111",
           "00000100 11110100 10001111 10111111 10111111", "00000100 11110100 10010000 10000000 10000000", "00000001 11000010",
           "00000010 11000010 01000000", "00000001 10000000", "00000001 11111000",
           "00000101 11111000 10000000 10000000 10000000 10000000")),
    Asked("characters of two octets and of four", _PER,
          "Load ::= SEQUENCE { b BMPString (SIZE (0..2)), u UniversalString (SIZE (1)), v VisibleString (SIZE (1)), p PrintableString (SIZE (1)) }",
          ({"b": "a\ufffd", "u": "\U0010ffff", "v": "~", "p": "?"}, {"b": "\U00010000", "u": "a", "v": "a", "p": "a"},
           {"b": "", "u": "\ud800", "v": "a", "p": "a"}, {"b": "", "u": "a", "v": "\x7f", "p": "a"}, {"b": "", "u": "a", "v": "a", "p": "*"})),
    Asked("an integer without bounds", _PER, "Load ::= INTEGER", (0, 127, 128, -128, -129, 1 << 31, -_LAST - 1, _LAST),
          ("00000000", "00000001 11111111", "00000010 00000000 01111111", "00000010 00000000 10000000", "00000010 11111111 10000000",
           "00000010 11111111 01111111", "00001000 10000000" + "00000000" * 7, "00001001 11111111" + "0" * 64,
           "00001001 00000000 1" + "0" * 63, "10000000 00000001")),
    Asked("an integer with a least value", _PER, "Load ::= INTEGER (-5..MAX)", (-6, -5, 250, 251, _LAST),
          ("00000000", "00000010 00000000 00000001", "00000001 00000000", "00001000 01111111" + "1" * 56, "00001000 10000000" + "0" * 56,
           "00001001 00000001" + "0" * 64)),
    Asked("one whose least value is far away", _PER, "Load ::= INTEGER (-9223372036854775808..MAX)", (-_LAST - 1, 0, _LAST),
          ("00001000 " + "1" * 64, "00001001 00000001" + "0" * 64)),
    Asked("one from five to the last", _PER, "Load ::= INTEGER (5..MAX)", (5, _LAST), ("00001000 0" + "1" * 63, "00001000 01111111" + "1" * 48 + "11111011")),
    Asked("bounds that PER does not see", _PER, 'Load ::= SEQUENCE { a INTEGER (MIN..5), t UTF8String (SIZE (1..2)), u UTF8String (SIZE (2)) (FROM ("ab")) }',
          ({"a": 5, "t": "a", "u": "ab"}, {"a": 6, "t": "", "u": "abc"}, {"a": -7, "t": "abc", "u": "xy"})),
    # the same bounds, which no type of ASN.1 gave: the class has them
    Asked("bounds of classes that PER does not see", f"#Load ::= #SEQUENCE {{ a #INTEGER (MIN..5), t #UTF8String (SIZE (1..2)) }} {_PER}", "",
          ({"a": 5, "t": "a"}, {"a": 6, "t": "a"}, {"a": -7, "t": "ab"}, {"a": 5, "t": ""}, {"a": 5, "t": "abc"}),
          ("00000001 00000110 00000001 01100001", "00000001 00000101 00000000", "00000001 00000101 00000011 01100001 01100001 01100001")),
    Asked("a choice of one", _PER, "Load ::= CHOICE { a CHOICE { b NULL } }", (("a", ("b", NULL)),)),
    Asked("an enumeration of one", _PER, "Load ::= SEQUENCE { a ENUMERATED { b(7) }, c ENUMERATED { d(-3), e(300), f(5) } }",
          (*({"a": 7, "c": c} for c in (-3, 300, 5, 0)), {"a": 0, "c": 5})),
    # `op`, `parts-1` and `member-1` are what the tables themselves are called
    Asked("names that are one in C", _PER, "Load ::= SEQUENCE { a SEQUENCE { b-c NULL, b SEQUENCE { c NULL } }, a-b SEQUENCE { c NULL }, op NULL, parts-1 NULL, "
          "member-1 BOOLEAN }", ({"a": {"b-c": NULL, "b": {"c": NULL}}, "a-b": {"c": NULL}, "op": NULL, "parts-1": NULL, "member-1": True},)),
    Asked("values of another kind", _PER, _PLAIN, (_FINE, *_WRONG), scratch=1 << 22),
    Asked("the same part by part", _in_parts("STRUCTURED WITH line", _LINE), _PLAIN, (_FINE, *_WRONG), scratch=1 << 22),
    Asked("a list within itself", _PER, "Load ::= SEQUENCE OF Load",
          ([], [[]], [[], [[]]], *([_within(3), _within(n)] for n in (62, 63, 64)), [_within(60), _within(63)])),
    Asked("a DEFAULT in a DEFAULT", _PER, "Load ::= SEQUENCE { a SEQUENCE { b INTEGER DEFAULT 3, c INTEGER } DEFAULT { c 5 } }", _NESTED),
    Asked("a DEFAULT with others of each kind", _PER,
          "Load ::= SEQUENCE { a BOOLEAN, d SEQUENCE { n NULL, o INTEGER OPTIONAL, l SEQUENCE OF CHOICE { x BOOLEAN, y IA5String }, "
          "b BIT STRING, h OCTET STRING, e ENUMERATED { p, q } } DEFAULT { n NULL, l { x : TRUE, y : \"ab\" }, b '101'B, h 'A5'H, e q } }",
          ({"a": True}, *({"a": True, "d": {**_EACH, **more}} for more in (
              {}, {"n": NULL}, {"o": 1}, {"l": []}, {"l": [("x", True), ("y", "ac")]}, {"l": [("x", True), ("y", "a")]},
              {"l": [("y", "ab"), ("x", True)]}, {"l": [("x", False), ("y", "ab")]}, {"b": bits("100")}, {"b": bits("1010")},
              {"h": b"\xa4"}, {"h": b""}, {"e": 0})))),
    Asked("characters without bits by PER", _PER, 'Load ::= IA5String (FROM ("a"))', ("", "a", "a" * 127, "a" * 128, "b"),
          ("11000000 10000000", "10000000 10000000", "10000000 01111111", "10000000", "11000000", "11000101 00000000", "01111111"), scratch=1 << 20),
    Asked("a UTF8String at the edges of its forms", _PER, "Load ::= UTF8String",
          ("\x7f", "\x80", "\u07ff", "\u0800", "\ud7ff", "\ue000", "\uffff", "\U00010000", "\U0010ffff"), tuple(map(_behind_its_length, (
              "80", "bf", "c080", "c1bf", "c280", "dfbf", "e08080", "e09fbf", "e0a080", "ed9fbf", "eda080", "edbfbf", "ee8080", "efbfbf", "f0808080", "f08fbfbf",
              "f0908080", "f48fbfbf", "f4908080", "f7bfbfbf", "f8908080", "ff", "e0a0", "c2", "c2c2")))),
    Asked("DEFAULTs of strings", _PER, "Load ::= SEQUENCE { a BIT STRING DEFAULT '101'B, b OCTET STRING DEFAULT 'A5'H, c IA5String DEFAULT \"ab\" }",
          ({}, *({"a": bits(a), "b": b, "c": c} for a, b, c in (
              ("101", b"\xa5", "ab"), ("100", b"\xa5", "ab"), ("101", b"\xa4", "ab"), ("101", b"\xa5", "ac"), ("10", b"", "a"))))),
    Asked("a DEFAULT in a type within itself", _PER, "Load ::= SEQUENCE { a INTEGER (0..3) DEFAULT 2, n Load OPTIONAL }",
          ({}, {"a": 2}, {"a": 1, "n": {}}, {"n": {"a": 2, "n": {"a": 3}}})),
)  # fmt: skip


# --- values that others stand for ----------------------------------------------------------------------------------


def _mapped(what: str, kind: str, target: str, how: str, values, *more: str, **others) -> Asked:
    """A type whose values go to those of a class."""
    return Asked(
        what, onto(target, how, " ".join(more), **others), f"Load ::= {kind}", tuple(values)
    )


#: Six characters of three bits each, as a string whose end its size or the whole encoding tells.
_SIX = (
    "six #CHARS ::= { TRANSFORMS { { CHAR-TO-BITS AS mapped CHAR-LIST { \" \", \"+\", \"-\", \"0\", \"1\", \"9\" } "
    "BITS-LIST { '000'B, '001'B, '010'B, '011'B, '100'B, '101'B } } } REPETITION-ENCODING { REPETITION-SPACE "
)  # fmt: skip
_SIXED = _SIX + "SIZE self-delimiting-values MULTIPLE OF repetitions } }"
_SIXES = _SIX + "SIZE variable-with-determinant DETERMINED BY container USING OUTER } }"
_TO_THE_LAST = (
    _ALONE.replace("REPETITION-SPACE }", _ENDED + "container USING OUTER }")
    + " fill #OUTER ::= { PADDING MULTIPLE OF bit }"
)
_NUMBERS = (0, 1, 9, 19, 91, 199, 100, 2, -1, -9, -19, -91, -100)
_ABC = 'CHAR-LIST { "a", "b", "c" }'
_SIGNS = ("positive-int", "twos-complement")

STEPS = (
    *(_mapped(f"INT-TO-INT {how}", "INTEGER (-9..9)", "#INT (-25..25)", _by_steps(f"INT-TO-INT {how}"), range(-9, 10)) for how in (
        "increment:5", "decrement:5", "multiply:2", "divide:3", "negate:value",
        "mapping:{ { source { -9 }, result 7 }, { source { 1 }, result -2 }, { source { 5 }, result 0 } }")),
    *(_mapped(f"INT-TO-BOOL {how}", "INTEGER (0..6)", "#BOOL", _by_steps(f"INT-TO-BOOL {how}"), range(7)) for how in (
        "TRUE-IS { 2 } FALSE-IS { 3 }", "TRUE-IS { 0 } FALSE-IS { 6 }")),
    *(_mapped(f"booleans by {how}", "BOOLEAN", "#INT (0..3)", _by_steps(*how), (True, False)) for how in (
        ("BOOL-TO-INT AS true-one",), ("BOOL-TO-INT AS true-zero",), ("BOOL-TO-BOOL AS logical:not", "BOOL-TO-INT"))),
    *(_mapped(f"INT-TO-BITS AS {how} in four bits", "INTEGER (-20..20)", "#BITS (SIZE (4))", _by_steps(f"INT-TO-BITS AS {how} SIZE 4"),
              range(-20, 21)) for how in _SIGNS),
    *(_mapped(f"INT-TO-BITS AS {how} {more} in as many bits as it needs", "INTEGER (-20..20)", "#BITS",
              _by_steps(f"INT-TO-BITS AS {how} SIZE variable {more}"), range(-20, 21), _TO_THE_LAST, encoded="alone", objects="load | fill")
      for how in _SIGNS for more in ("", "MULTIPLE OF nibble")),
    *(_mapped(f"INT-TO-BITS AS {how} in 64 bits", "INTEGER (-9223372036854775808..18446744073709551615)", "#BITS (SIZE (64))",
              _by_steps(f"INT-TO-BITS AS {how} SIZE 64"), (0, 1, -1, _LAST, _LAST + 1, -_LAST - 1)) for how in _SIGNS),
    *(_mapped(f"INT-TO-CHARS {how} in three characters", "INTEGER (-200..200)", "#CHARS (SIZE (3))", _by_steps(f"INT-TO-CHARS SIZE 3 {how}"),
              _NUMBERS, _SIXED, encoded="six") for how in ("", "PADDING spaces", "PLUS-SIGN TRUE", "PLUS-SIGN TRUE PADDING spaces")),
    *(_mapped(f"INT-TO-CHARS {how} in as many characters as it needs", "INTEGER (-200..200)", "#CHARS",
              _by_steps(f"INT-TO-CHARS SIZE variable {how}"), _NUMBERS, _SIXES, encoded="six") for how in ("", "PLUS-SIGN TRUE")),
    *(_mapped(f"two characters of {size} bits each", "IA5String (SIZE (2))", f"#BITS (SIZE ({2 * size}))", _by_steps(
        "CHARS-TO-COMPOSITE-CHAR", f"CHAR-TO-BITS AS iso10646 SIZE {size}", "COMPOSITE-BITS-TO-BITS"), ("ab", "\x7f\x00", "?0", "  ", "a", "a\xff"))
      for size in (8, 6)),
    _mapped("a number by its characters to bits", "INTEGER (0..99)", "#BITS (SIZE (16))", _by_steps(
        "INT-TO-CHARS SIZE 2 PADDING zeros", "CHARS-TO-COMPOSITE-CHAR", "CHAR-TO-BITS AS iso10646 SIZE 8", "COMPOSITE-BITS-TO-BITS"), (0, 7, 42, 99, 100)),
    _mapped("a number by as many bits as it needs to others", "INTEGER (-2..1)", "#BITS (SIZE (2))", _by_steps(
        "INT-TO-BITS AS twos-complement SIZE variable",
        "BITS-TO-BITS SOURCE-LIST { '0'B, '1'B, '01'B, '10'B } RESULT-LIST { '00'B, '01'B, '10'B, '11'B }"), range(-2, 2)),
    _mapped("a character beyond those that iso10646 has", "UTF8String (SIZE (1))", "#BITS (SIZE (16))", _by_steps(
        "CHARS-TO-COMPOSITE-CHAR", "CHAR-TO-BITS AS iso10646 SIZE 16", "COMPOSITE-BITS-TO-BITS"), ("a", "\u7fff", "\u8000", "\ufffd")),
    _mapped("a number by its bits to others", "INTEGER (0..15)", "#BITS (SIZE (4))", _by_steps(
        "INT-TO-BITS AS positive-int SIZE 4", "BITS-TO-COMPOSITE-BITS UNIT 2",
        "BITS-TO-BITS SOURCE-LIST { '00'B, '01'B, '10'B } RESULT-LIST { '11'B, '10'B, '00'B }",
        "COMPOSITE-BITS-TO-BITS"), range(16)),
    _mapped("characters by their bits to others", 'IA5String (SIZE (2)) (FROM ("abc"))', "#CHARS (SIZE (2))", _by_steps(
        "CHARS-TO-COMPOSITE-CHAR", f"CHAR-TO-BITS AS mapped {_ABC} BITS-LIST {{ '00'B, '01'B, '11'B }}",
        "BITS-TO-CHAR AS mapped BITS-LIST { '11'B, '00'B, '01'B } CHAR-LIST { \"0\", \"1\", \"9\" }", "COMPOSITE-CHAR-TO-CHARS"),
        ("ab", "cc", "ad", "ca"), _SIXED, encoded="six"),
    _mapped("octets as characters", "OCTET STRING (SIZE (2))", "#CHARS (SIZE (2))", _by_steps(
        "OCTETS-TO-COMPOSITE-BITS", "BITS-TO-CHAR AS mapped BITS-LIST { '00'H, '1B'H, '24'H } CHAR-LIST { \"0\", \"1\", \"9\" }",
        "COMPOSITE-CHAR-TO-CHARS"), (b"\x00\x1b", b"\x1b\x24", b"\x24\x24", b"\x92\x00", b"\x00"), _SIXED, encoded="six"),
    # a unit that divides what is there
    *(_mapped(f"nibbles of a string of {size} bits", f"BIT STRING (SIZE ({size}))", "#BITS (SIZE (8))", _by_steps(
        "BITS-TO-COMPOSITE-BITS UNIT nibble", "BITS-TO-BITS SOURCE-LIST { '0001'B, '0010'B } RESULT-LIST { '1000'B, '0100'B }",
        "COMPOSITE-BITS-TO-BITS"), (BitString(b"\x12", 0), BitString(b"\x21", 0), BitString(b"\x10", 1), BitString(b"\x10", 2)))
      for size in ("8", "6..8")),
    *(_mapped(f"{what} by characters of other bits than they have", kind, "#CHARS", _by_steps(
        first, f"BITS-TO-CHAR AS mapped BITS-LIST {{ {codes} }} CHAR-LIST {{ \"0\", \"1\", \"9\", \" \" }}", "COMPOSITE-CHAR-TO-CHARS"), values, _SIXES, encoded="six")
      for what, kind, first, codes, values in (
          ("bits", "BIT STRING (SIZE (4))", "BITS-TO-COMPOSITE-BITS UNIT 2", "'00'B, '01'B, '1'B, '111'B", (bits("0001"), bits("0100"), bits("1111"))),
          ("octets", "OCTET STRING (SIZE (2))", "OCTETS-TO-COMPOSITE-BITS", "'00'H, '1B'H, '1111'B, '000011110000'B",
           (b"\0\x1b", b"\x1b\0", b"\x0f\x0f")))),
    _mapped("bits by patterns", "BIT STRING (SIZE (3))", "#BITS (SIZE (6))", _by_steps(
        "BITS-TO-COMPOSITE-BITS", "BIT-TO-BITS ZERO-PATTERN bits:'01'B ONE-PATTERN bits:'10'B", "COMPOSITE-BITS-TO-BITS"),
        (BitString(bytes([i << 5]), 5) for i in range(8))),
)  # fmt: skip

_ORDERED = "Load ::= CHOICE { a One, b NULL, c Of, d INTEGER (3..5) } One ::= SEQUENCE { n NULL } Of ::= SEQUENCE { b BOOLEAN }"
_WIDE = "alone #INT ::= { ENCODING { ENCODING-SPACE SIZE 80 } }"
_TWO = "SEQUENCE { a INTEGER (0..7), b INTEGER (0..7) }"
_PAIRS = tuple({"a": a, "b": b} for a in (1, 2) for b in (1, 2))
_SIXTY_FOUR = "10" * 32

MAPPED = (
    Asked("an order with nulls in it", onto("#INT (0..9)", "ORDERED VALUES"), _ORDERED,
          (("a", {}), ("a", {"n": NULL}), ("b", NULL), ("c", {"b": True}), ("c", {"b": False}), ("d", 3), ("d", 5), ("d", 6), ("d", 2), ("c", {}),
           ("a", 5), ("d", NULL), ("c", ("b", True)))),
    _mapped("far in an order", "INTEGER (0..MAX)", "#INT (5..MAX)", "ORDERED VALUES", (0, 7, _LAST - 5), _WIDE, encoded="alone"),
    _mapped("an order of as many values as there are numbers", "INTEGER (0..9223372036854775806)", "#INT (0..9223372036854775806)",
            "ORDERED VALUES", (0, 1 << 62, _LAST - 1), _WIDE, encoded="alone"),
    _mapped("behind others in an order", "CHOICE { a INTEGER (0..9223372036854775806), b INTEGER (-5..MAX) }", "#INT (0..MAX)",
            "ORDERED VALUES", (("a", 0), ("a", _LAST - 1), ("b", -5)), _WIDE, encoded="alone"),
    _mapped("a value of an order that nobody can say", "ENUMERATED { a(5), b(-7), c(300) }", "#INT (0..7)", "ORDERED VALUES", (5, -7, 300, 0)),
    Asked("numbers without an end by ranges", dock(
        "load #Load ::= { USE #Which MAPPING DISTRIBUTION { 0..3 TO small, REMAINDER TO large } WITH which } #Which ::= #CHOICE { small #INT (0..3), "
        "large #Large } #Large ::= #INT (4..MAX) which #Which ::= { ENCODE STRUCTURE { large alone } WITH PER-BASIC-UNALIGNED } "
        + _WIDE.replace("#INT", "#Large"), "load"),
        "Load ::= INTEGER (0..MAX)", (0, 3, 4, 1000, _LAST)),
    _mapped("values of 64 bits", "INTEGER (0..5)", "#BITS", f"TO BITS {{ 0 TO '{_SIXTY_FOUR}'B, 1..2 TO '00'B..'01'B, 5 TO '111'B }}",
            range(6), _ALONE, encoded="alone"),
    Asked("nulls that nobody gives", dock(
        "load #Load ::= { USE #Other MAPPING FIELDS WITH PER-BASIC-UNALIGNED } #Other ::= #CONCATENATION { h #Nulls, a #INTEGER, g #Nulls }", "load"),
        "Load ::= SEQUENCE { a INTEGER (0..7) } Nulls ::= SEQUENCE { p NULL, q SEQUENCE { r NULL }, s NULL }", ({"a": 3}, {"a": 8}, {})),
    Asked("a null in whose place stands the null itself", swapped(
        "#Load ::= #CONCATENATION { a #INT (0..7), v #Nil } #Nil ::= #NUL v #Nil ::= { REPLACE STRUCTURE WITH #Same ENCODED BY same } #Same {< #E >} ::= "
        "#E same {< #E >} #Same {< #E >} ::= { ENCODING-SPACE SIZE 2 NULL-PATTERN bits:'10'B }", "v"), "", ({"a": 5}, {"a": 5, "v": NULL}, {"a": 5, "v": 3}, {})),
    Asked("values of another kind for the parts of a field", by_fields(
        "#SEQUENCE { a #SEQUENCE { x #INTEGER (0..7), l #SEQUENCE-OF { #INTEGER (0..7) } }, nil #NULL }", "PER-BASIC-UNALIGNED"),
        "Load ::= SEQUENCE { a SEQUENCE { x INTEGER (0..3), l SEQUENCE OF INTEGER (0..3) } }",
        ({"a": {"x": 1, "l": [1, 2]}}, *({"a": {"x": 1, "l": one}} for one in ([4], 7, True, NULL, "1")), *({"a": one} for one in (5, True)))),
    Asked("a DEFAULT that a field asks for", _in_parts("d USE-SET OPTIONAL-ENCODING there {< f >}", _ASKED),
          f"Load ::= SEQUENCE {{ f BOOLEAN, d {_TWO} DEFAULT {{ a 1, b 2 }} }}",
          tuple({"f": f, **more} for f in (True, False) for more in ({}, *({"d": pair} for pair in _PAIRS)))),
    Asked("a component that may be absent, and one with a DEFAULT, each with a structure in its place", swapped(
        "maybe #OPTIONAL ::= { REPLACE STRUCTURE WITH #Flagged ENCODED BY flagged }", "maybe"),
        "Load ::= SEQUENCE { a INTEGER (0..15) OPTIONAL, b INTEGER (0..15), c BOOLEAN DEFAULT TRUE }",
        ({"a": 5, "b": 3, "c": False}, {"b": 3, "c": True}, {"b": 3}), ("0 0011 1 1", "0 0011 0")),
    Asked("a field that nobody gives beside a structure", by_fields(
        "#SEQUENCE { a #SEQUENCE { x #INTEGER (0..7), y #INTEGER (0..7) }, o #INTEGER (0..7) OPTIONAL-ENCODING #OPTIONAL }", "PER-BASIC-UNALIGNED"),
        "Load ::= SEQUENCE { a SEQUENCE { x INTEGER (0..7), y INTEGER (0..7) } }", ({"a": {"x": 1, "y": 2}}, {"a": {"x": 1}}, {})),
    Asked("one with others in it", _in_parts("a USE-SET OPTIONAL-ENCODING there {< f >}", _ASKED),
          "Load ::= SEQUENCE { f BOOLEAN, a SEQUENCE { b INTEGER (0..7) DEFAULT 3, c INTEGER (0..7), d INTEGER (0..7) DEFAULT 1 } DEFAULT { c 5 } }",
          tuple({"f": f, **more} for f in (True, False) for more in (*_NESTED, {"a": {"c": 5, "d": 1}}))),
)  # fmt: skip


# --- what tells something ------------------------------------------------------------------------------------------


def _sizes(space: str, how: str, field: str, values=None) -> Asked:
    """A field, and a bitstring whose number of bits it tells: the field first, then what of it is transformed."""
    body = f"REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} {space} {how} }}"
    if values is None:
        values = tuple({"v": v} for v in _LENGTHS)
    return Asked(
        f"a size by {field} {how}",
        after("#BITS", body, field),
        "",
        tuple(values),
        ("0011 0101 1011 0010",),
    )


def _set(field: str, *steps: str, space: str = "") -> Asked:
    return _sizes(space, f"{_SET} ENCODER-{_by_steps(*steps)}", field)


def _used(field: str, given, *steps: str) -> Asked:
    values = ({"n": n, "v": v} for n in given for v in _LENGTHS[:6])
    return _sizes("", f"{_USED} DECODER-{_by_steps(*steps)}", field, values)


def _presence(what: str, how: str, field: str, given) -> Asked:
    """An optional component that a field tells, which is given or set."""
    return Asked(f"presence {what}", row(f"n {field}, v #BOOL {_MAY}", f"{_THERE} {{ PRESENCE {how} }}", "", "v USE-SET OPTIONAL-ENCODING there {< n >}"),
                 "", tuple({**n, **more} for n in given for more in ({}, {"v": True})))  # fmt: skip


_EIGHT = tuple({"n": n} for n in range(8))
_AS_TRUE = (
    "AS zero-true",
    "AS zero-false",
    "TRUE-IS { 2 | 4..5 }",
    "FALSE-IS { 1 | 3..4 }",
    "TRUE-IS { 1 } FALSE-IS { 0 | 2 }",
)

TELLING = (
    *(_set("#CHARS (SIZE (2))", f"INT-TO-CHARS SIZE 2 {how}") for how in ("", "PADDING spaces", "PLUS-SIGN TRUE")),
    _set("#CHARS (SIZE (1))", "INT-TO-CHARS SIZE 1"),
    _set("#BITS (SIZE (3))", "INT-TO-BITS AS positive-int SIZE 3"),
    _set("#BITS (SIZE (4))", "INT-TO-BITS SIZE 4"),
    _set("#BOOL", "INT-TO-BOOL TRUE-IS { 1 } FALSE-IS { 3 }"),
    _set("#INT (0..7)", "INT-TO-INT multiply:2", "INT-TO-INT increment:1", space="MULTIPLE OF nibble"),
    _set("#INT (0..3)", "INT-TO-INT mapping:{ { source { 0 }, result 3 }, { source { 3 }, result 0 }, { source { 8 }, result 1 } }"),
    *(_used(f"#BITS (SIZE ({n}))", map(bits, sorted({"0" * n, "0101"[:n], "1" * n, "0011"[:n]})), f"BITS-TO-INT AS {how}")
      for how in _SIGNS for n in (1, 4)),
    _used("#INT (0..7)", range(8), "INT-TO-INT modulo:3"),
    _used("#INT (-4..3)", range(-4, 4), "INT-TO-INT negate:value"),
    _used("#BOOL", (True, False), "BOOL-TO-INT"),
    _used("#INT (-8..7)", range(-8, 8), "INT-TO-BITS SIZE 4", "BITS-TO-INT AS positive-int"),
    _used("#BIT-STRING (SIZE (0..4))", map(bits, ("", "0", "101", "0011")), "BITS-TO-INT AS positive-int"),
    *(_presence(how, f"{_USED} DECODER-{_by_steps(f'INT-TO-BOOL {how}')}", "#INT (0..7)", _EIGHT) for how in _AS_TRUE),
    *(_presence(f"set by {how}", f"{_SET} ENCODER-{_by_steps(f'BOOL-TO-INT AS {how}', 'INT-TO-INT increment:3')}", "#INT (0..7)", ({}, *_EIGHT))
      for how in ("true-one", "true-zero")),
    _presence("in a character", f"{_SET} ENCODER-{_by_steps('BOOL-TO-INT', 'INT-TO-CHARS')}", "#CHARS (SIZE (1))", ({}, {"n": "0"}, {"n": "1"}, {"n": "2"})),
    _presence("that its field cannot say", f"{_SET} ENCODER-{_by_steps('BOOL-TO-INT', 'INT-TO-INT increment:1')}", "#INT (0..1)", ({},)),
    Asked("a field that is set and used", row(
        f"n #INT (0..7), v #Item, w #INT (0..15) {_MAY}",
        f"{_THERE} {{ PRESENCE {_USED} DECODER-{_by_steps('INT-TO-BOOL TRUE-IS { 2..4 }')} }} {item(_NUMBER, '#INT (0..MAX)', 'r')}", "",
        "v item {< n >}, w USE-SET OPTIONAL-ENCODING there {< n >}"), "",
        (*({"v": v, **w} for v in (0, 1, 2, 5, 15, 16, 127, 128) for w in ({}, {"w": 6})), {"n": 3, "v": 5, "w": 1}, {"n": 2, "v": 5, "w": 1})),
    _used("#INT (-8..7)", (-1, -5, 3, 5), "INT-TO-BITS AS positive-int SIZE 4", "BITS-TO-INT AS positive-int"),
    _used("#CHARS (SIZE (1))", ("\x03", "\u7ffb", "\u8003"), "CHARS-TO-COMPOSITE-CHAR", "CHAR-TO-BITS AS iso10646 SIZE 16", "COMPOSITE-BITS-TO-BITS",
          "BITS-TO-INT AS positive-int", "INT-TO-INT modulo:8"),
    _used("#BITS (SIZE (5))", (bits("00011"), bits("11000")), "BITS-TO-COMPOSITE-BITS UNIT 2", "COMPOSITE-BITS-TO-BITS",
          "BITS-TO-INT AS positive-int")._replace(none=True),  # which has no two bits for the last
    Asked("presence by a field behind what the padding is not", row(
        f"n #BOOL, v #INT (0..255) OPTIONAL-ENCODING #OPTIONAL, w #BOOL {_MAY}", "last #OPTIONAL ::= { PRESENCE DETERMINED BY container USING OUTER } "
        f"{_THERE} {{ PRESENCE {_SET} }}", "", "v USE-SET OPTIONAL-ENCODING last, w USE-SET OPTIONAL-ENCODING there {< n >}"), "",
        ({}, {"v": 5}, {"v": 5, "w": True}, {"w": True}), ("1 0000000", "0 0000000", "1 00000101 1", "0 00000101")),
    Asked("a structure within itself, and behind the inner one what the outer one tells", dock(
        f"item {{< REFERENCE:r >}} #Item ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} {_USED} ENCODING positive-int }} }} {_ASKED} load #Load ::= {{ ENCODE "
        "STRUCTURE { i USE-SET OPTIONAL-ENCODING there {< m >}, v item {< n >} STRUCTURED WITH line } WITH Rest } line #SEQUENCE ::= { ENCODING-SPACE } "
        "Rest #ENCODINGS ::= { load | line } COMPLETED BY PER-BASIC-UNALIGNED", "load"),
        "Load ::= SEQUENCE { m BOOLEAN, n INTEGER (0..7), i Load OPTIONAL, v Item } Item ::= INTEGER (0..15)",
        ({"m": False, "n": 3, "v": 5}, {"m": True, "n": 3, "i": {"m": False, "n": 4, "v": 9}, "v": 5}, {"m": True, "n": 3, "i": {"m": False, "n": 2, "v": 1}, "v": 5},
         {"m": True, "n": 4, "i": {"m": True, "n": 2, "i": {"m": False, "n": 1, "v": 1}, "v": 3}, "v": 9}), ("1 011 0 010 01 101 0 00",)),
    Asked("two checksums in a message whose fields are told", dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..255), v #Item, f #Front, s #BCIR-CHECKSUM }} #Front ::= #BCIR-CHECKSUM front #Front ::= {{ ALGORITHM "
        f"octets-sum-to-zero COVERS preceding }} sum #BCIR-CHECKSUM ::= {{ ALGORITHM octets-sum-to-zero }} {_LINE} "
        f"{item(f'ENCODING {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r ENCODING positive-int }}', '#INT', 'r')} load #Load ::= {{ ENCODE STRUCTURE "
        "{ v item {< n >} STRUCTURED WITH line } WITH Rest } Rest #ENCODINGS ::= { sum | front | line } COMPLETED BY PER-BASIC-UNALIGNED", "load"), "",
        ({"v": 5}, {"v": 300}, {"n": 1, "v": 5}, {"n": 2, "v": 5}), ("00000001 00000101 11111010 00000000", "00000001 00000101 11111010 00000001"), ("checksum",)),
    *(Asked(f"a field in a structure that is absent and tells a size, {what}", row(
        "a #BOOL, s #S, v #Item, b #BOOL", f"#S ::= #CONCATENATION {{ n #INT (0..3) {_OF} }} {_ASKED} {item(syntax, '#INT (0..15)', 'r')} "
        "inner {< REFERENCE:r >} #S ::= { ENCODE STRUCTURE { n USE-SET OPTIONAL-ENCODING there {< r >} STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }",
        "", "s inner {< a >}, v item {< s.n >}"), "",
        ({"a": True, "s": {"n": 2}, "v": 3, "b": True}, *({"a": a, "s": {}, "v": v, "b": True} for a, v in ((True, 3), (False, 3), (False, 0)))),
        ("0 0011 000", "0 1 000000", "1 10 11 1 00"))
      for what, syntax in (("set", _NUMBER), ("used", _NUMBER.replace("USING r", _USED)))),
    *(Asked(f"a field that is absent and tells a size, {what}", row(
        f"a #BOOL, n #INT (0..3) {_OF}, v #Item, b #BOOL", f"{_ASKED} {item(syntax, '#INT (0..15)', 'r')}", "",
        "n USE-SET OPTIONAL-ENCODING there {< a >}, v item {< n >}"), "",
        ({"a": True, "n": 2, "v": 3, "b": True}, {"a": True, "v": 3, "b": True}, {"a": False, "v": 3, "b": True}, {"a": False, "v": 0, "b": True}),
        ("0 0011 000", "0 1 000000", "1 10 11 1 00"))
      for what, syntax in (("set", _NUMBER), ("used", _NUMBER.replace("USING r", _USED)))),
    *(Asked(f"units of {cls} as somebody wants them", after(cls, body, more=more), "", tuple({"n": n, "v": v} for n in range(8) for v in values))
      for cls, body, more, values in (
          ("#INT (0..99)", f"ENCODING {{ ENCODING-SPACE SIZE encoder-option-with-determinant MULTIPLE OF nibble {_USED} ENCODING positive-int }}", "",
           (0, 15, 16, 99)),
          ("#BOOL", f"ENCODING-SPACE SIZE encoder-option-with-determinant MULTIPLE OF 3 {_USED} {_LEFT}", "", (True, False)),
          ("#BITS", f"REPETITION-ENCODING {{ REPETITION-SPACE SIZE encoder-option-with-determinant MULTIPLE OF 3 {_USED} VALUE-PADDING JUSTIFIED left:0 "
           f"{_FREE} }}", "(SIZE (4))", (bits("1011"),)))),
    Asked("two that ask for elements beneath one component", dock(
        f"#Load ::= #CONCATENATION {{ s #S, v #Item }} #S ::= #CONCATENATION {{ c #C, w #Item }} #C ::= #CONCATENATION {{ n #INT (0..7), m #INT (0..7) }} "
        f"#Item ::= #INT (0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ {_NUMBER} }} inner #S ::= {{ ENCODE STRUCTURE {{ w item {{< c.m >}} }} WITH "
        "PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { s inner, v item {< s.c.n >} } WITH PER-BASIC-UNALIGNED }", "load"), "",
        (*({"s": {"w": w}, "v": v} for w in (0, 5, 127, 128) for v in (1, 9)), {"s": {"c": {"n": 4, "m": 3}, "w": 5}, "v": 9},
         {"s": {"c": {"n": 3, "m": 3}, "w": 5}, "v": 9})),
    Asked("the same beneath an alternative", dock(
        f"#Load ::= #CONCATENATION {{ s #S, v #Item }} #S ::= #CONCATENATION {{ c #C, w #Item }} #C ::= #CHOICE {{ x #P, y #NUL }} #P ::= #CONCATENATION {{ "
        f"n #INT (0..7), m #INT (0..7) }} #Item ::= #INT (0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ {_NUMBER} }} inner #S ::= {{ ENCODE STRUCTURE {{ w "
        "item {< c.x.m >} } WITH PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { s inner, v item {< s.c.x.n >} } WITH PER-BASIC-UNALIGNED }", "load"), "",
        (*({"s": {"c": ("x", {}), "w": w}, "v": v} for w in (0, 5, 127, 128) for v in (1, 9)), {"s": {"c": ("y", NULL), "w": 5}, "v": 9},
         {"s": {"c": ("x", {"n": 1, "m": 3}), "w": 5}, "v": 9})),
)  # fmt: skip


# --- strings and lists ---------------------------------------------------------------------------------------------

_CODES = (
    "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\", \"c\" } BITS-LIST { '0'B, '10'B, '110'B } }"
)
_NO_BITS = "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\" } BITS-LIST { ''B } }"
_BY_NUMBER = f"{_VARIES} MULTIPLE OF repetitions {_SET}"
_NO_CODE = "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\", \"c\" } BITS-LIST { '001'B, '010'B, '100'B } }"
_TEXTS = ("", "a", "b", "ab", "ba", "cab", "ccc", "aaaa", "abcabcab", "d", "ad")
_TO_OUTER = f"REPETITION-SPACE {_VARIES} DETERMINED BY container USING OUTER"


def _coded(what: str, space: str, codes: str = _CODES, size: str = "", **more) -> Asked:
    """A string whose characters have codes, behind a field for its size."""
    how = f"TRANSFORMS {{ {codes} }} REPETITION-ENCODING {{ REPETITION-SPACE {space} }}"
    return Asked(
        what,
        after("#CHARS", how, "#INT (0..15)", size),
        "",
        tuple({**more, "v": v} for v in _TEXTS),
    )


def _aligned(what: str, space: str, field: str, more: str = "", read=()) -> Asked:
    """Characters each of which begins on a nibble, behind a field."""
    return Asked(what, dock(
        f"#Load ::= #CONCATENATION {{ n {field}, v #Item, c #BOOL }} #Item ::= #CHARS item {{< REFERENCE:r >}} #Item ::= {{ TRANSFORMS {{ {_CODES} }} "
        f"REPETITION-ENCODING {{ ALIGNED TO NEXT nibble PADDING one REPETITION-SPACE {space} ALIGNMENT aligned {more} }} }} load #Load ::= {{ ENCODE STRUCTURE "
        "{ v item {< n >} } WITH PER-BASIC-UNALIGNED }", "load"), "", tuple({"v": v, "c": True} for v in _TEXTS), read)  # fmt: skip


def _last(
    what: str,
    element: str,
    cls: str,
    size: str,
    syntax: str,
    values,
    fill: str = "MULTIPLE OF octet",
) -> Asked:
    """A string or a list up to the end of the whole, behind a boolean, with an own object for what is added there."""
    listed = "{ ENCODE STRUCTURE { STRUCTURED WITH all } WITH Dock }" if element else "all"
    return Asked(what, dock(
        f"#Load ::= #CONCATENATION {{ b #BOOL, s {cls} {element} {size} }} load #Load ::= {{ ENCODE STRUCTURE {{ s {listed} STRUCTURED WITH line }} WITH Dock }} "
        f"{_LINE} fill #OUTER ::= {{ PADDING {fill} }} all {cls} ::= {{ {syntax} }}", "load | fill"), "",
        tuple({"b": True, "s": value} for value in values))  # fmt: skip


_QUARTERS = tuple([n] * n for n in range(5)) + tuple([0] * n for n in range(1, 4))
_IN_ALL = f"REPETITION-ENCODING {{ {_TO_OUTER} }}"

STRINGS = (
    _coded("codes of one bit to three, told in bits", f"{_VARIES} {_SET}"),
    _coded("no more than three of them", f"{_VARIES} {_SET}", size="(SIZE (2..3))"),
    _coded("no more than three of them, told in characters", f"{_VARIES} MULTIPLE OF repetitions {_SET}", size="(SIZE (2..3))"),
    _coded("no more than three of them that a pattern ends", f"{_VARIES} DETERMINED BY pattern PATTERN bits:'111'B", size="(SIZE (2..3))", n=5),
    _coded("a pattern at the very end of an encoding", f"{_VARIES} DETERMINED BY pattern PATTERN bits:'111'B", size="(SIZE (0..3))", n=5),
    _coded("characters without bits told by their number", _BY_NUMBER, _NO_BITS),
    _coded("characters without bits told in bits", f"{_VARIES} {_SET}", _NO_BITS),
    Asked("characters whose bits are turned over, and ones behind the last", dock(
        "#Load ::= #CONCATENATION { b #BOOL, s #REPETITION { #CHARS (SIZE (1)) } } char #CHARS ::= { TRANSFORMS { { CHAR-TO-BITS AS mapped CHAR-LIST "
        "{ \"a\", \"b\", \"c\" } BITS-LIST { '00'B, '01'B, '10'B } } } REPETITION-ENCODING { REPETITION-SPACE SIZE 1 MULTIPLE OF 2 BIT-REVERSAL "
        f"reverse-bits-in-units }} }} list #REPETITION ::= {{ REPETITION-ENCODING {{ {_TO_OUTER} }} }} {_LINE} fill #OUTER ::= {{ PADDING MULTIPLE OF octet "
        "POST-PADDING one } load #Load ::= { ENCODE STRUCTURE { s { ENCODE STRUCTURE { STRUCTURED WITH list } WITH Dock } STRUCTURED WITH line } WITH Dock }",
        "load | fill | char | line"), "", tuple({"b": True, "s": list(s)} for s in ("", "a", "ab", "abc", "ccba", "d", "bcab")),
        ("1 00 10 01 1", "1 00 11 11 1", "1 00 11 01 1", "1 1111111")),
    *(Asked(f"characters of {alphabet} AS {how}", dock(
        f"load #Load ::= {{ TRANSFORMS {{ {{ CHAR-TO-BITS AS {how} SIZE fixed-to-max }} }} REPETITION-ENCODING {{ {_TO_OUTER} }} }}", "load"),
        f'Load ::= IA5String (FROM ("{alphabet}"))', ("", "a", "aa", "bc", "cab", "bcab", "x"), ("", "0", "00000000"))
      for how in ("compact", "iso10646") for alphabet in ("a", "abc")),
    _aligned("aligned characters told by their number", f"{_VARIES} MULTIPLE OF repetitions {_SET}", "#INT (0..7)",
             read=("010 0000", "010 1 0111", "111 1 0111 0111 1011")),
    _aligned("aligned characters told in bits", f"{_VARIES} {_SET}", "#INT (0..31)"),
    *(_aligned(f"aligned characters that lean {lean}, ended by a pattern", f"{_VARIES} MULTIPLE OF octet DETERMINED BY pattern PATTERN bits:'111'B",
               "#INT (0..7)", f"VALUE-PADDING JUSTIFIED {lean} UNUSED BITS USING r") for lean in ("left:0", "left:1", "right:0", "right:1")),
    # behind the last element is what #OUTER adds, whatever number of them there may be
    *(_last(f"{size} of two bits up to the end", "{ #INT (0..3) }", "#REPETITION", f"(SIZE ({size}))", _IN_ALL, _QUARTERS) for size in ("0..3", "2..3", "3")),
    _last("no more than three before ones", "{ #INT (0..3) }", "#REPETITION", "(SIZE (0..3))", _IN_ALL, _QUARTERS, "MULTIPLE OF octet POST-PADDING one"),
    *(_last(f"{size} bits up to the end", "", "#BITS", f"(SIZE ({size}))", _IN_ALL,
            map(bits, ("", "1", "10", "101", "1011", "10110", "000", "00000", "000000"))) for size in ("0..5", "5")),
    _last("no more than two octets, the whole in words", "", "#OCTETS", "(SIZE (0..2))", _IN_ALL, (b"", b"\1", b"\1\2", b"\1\2\3", b"\0", b"\0\0"),
          "MULTIPLE OF word16"),
    _last("each in a nibble", "{ #INT (0..3) }", "#REPETITION", "(SIZE (0..3))", f"REPETITION-ENCODING {{ {_TO_OUTER} ALIGNMENT aligned }}",
          _QUARTERS),
    _last("each on an octet, the whole in nibbles", "{ #INT (0..3) }", "#REPETITION", "(SIZE (0..3))",
          f"REPETITION-ENCODING {{ ALIGNED TO NEXT octet {_TO_OUTER} ALIGNMENT aligned }}", _QUARTERS, "MULTIPLE OF nibble"),
    _last("codes on octets, the whole in nibbles", "", "#CHARS", "",
          f"TRANSFORMS {{ {_NO_CODE} }} REPETITION-ENCODING {{ ALIGNED TO NEXT octet {_TO_OUTER} ALIGNMENT aligned }}",
          ("", "a", "b", "ab", "d"), "MULTIPLE OF nibble"),
    *(_last(f"three bits for each, {unit} {fill}", "", "#CHARS", "", f"TRANSFORMS {{ {_NO_CODE} }} REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} {unit} "
            "DETERMINED BY container USING OUTER }", ("", "a", "b", "abc", "cab" * 3, "d"), f"MULTIPLE OF octet {fill}")
      for unit in ("", "MULTIPLE OF repetitions") for fill in ("", "POST-PADDING one")),
    Asked("parts of octets, which are none", text("#OCTETS", _TO_OUTER, "{ BITS-TO-BITS SOURCE-LIST { '0000'B, '1111'B, '00000001'B } RESULT-LIST { '00'B, "
                                                  "'01'B, '10'B } }"), "", (b"\x01", b"\x0f", b"\x01" * 4)),
    *(_mapped(f"a list {what}", f"BIT STRING (SIZE ({size}))", f"#BITS (SIZE ({to}))",
              _by_steps(f"BITS-TO-BITS SOURCE-LIST {{ {one}, {other} }} RESULT-LIST {{ {results} }}"),
              (BitString(bytes(8), -size % 8), BitString(int("1" * size + "0" * (-size % 8), 2).to_bytes(-(-size // 8), "big"), -size % 8)))
      for what, size, to, one, other, results in (
          ("of 63 bits", 63, 1, f"'{'1' * 63}'B", f"'{'0' * 63}'B", "'1'B, '0'B"),
          ("to 64 bits", 1, 64, "'1'B", "'0'B", f"'{_SIXTY_FOUR}'B, '{'0' * 64}'B"))),
    Asked("codes of 64 bits", text(
        "#CHARS", _FIXED, f"{{ CHAR-TO-BITS AS mapped CHAR-LIST {{ \"a\", \"b\" }} BITS-LIST {{ '{_SIXTY_FOUR}'B, '{'0' * 64}'B }} }}", "(SIZE (2))"),
        "", ("ab", "ba", "a", "ac")),
    Asked("two strings with contents, each its own each time over the value", dock(
        "#Load ::= #CONCATENATION { a #Held, n #INT (0..7), b #Other, z #Bits } #Bits ::= #BITS z {< REFERENCE:r >} #Bits ::= { REPETITION-ENCODING { "
        f"REPETITION-SPACE {_VARIES} {_SET} }} }} load #Load ::= {{ ENCODE STRUCTURE {{ z z {{< n >}} }} WITH PER-BASIC-UNALIGNED }}", "load"),
        "Held ::= OCTET STRING (CONTAINING INTEGER (0..255)) Other ::= OCTET STRING (CONTAINING SEQUENCE { x BOOLEAN, y INTEGER (0..7) })",
        tuple({"a": Contained(a), "b": Contained({"x": True, "y": 3}), "z": bits(z)} for a, z in ((5, "101"), (6, ""), (256, "1")))),
    *(Asked(f"one step after another, {what}", dock(f"load {cls} ::= {{ TRANSFORMS {{ {steps} }} REPETITION-ENCODING {{ {_TO_OUTER} }} }}", "load"),
            f"Load ::= {kind}", values) for what, cls, kind, steps, values in (
          ("by the numbers in an alphabet", "#Load", 'IA5String (FROM ("abc"))', "{ CHAR-TO-BITS AS compact SIZE fixed-to-max }, "
           "{ BITS-TO-BITS SOURCE-LIST { '00'B, '01'B, '10'B } RESULT-LIST { '001'B, '01'B, '1'B } }", ("", "a", "abc", "ccc", "ad")),
          ("without an alphabet", "#Load", "IA5String", "{ CHAR-TO-BITS AS iso10646 SIZE 8 }, { BITS-TO-BITS SOURCE-LIST { '61'H, '62'H, 'E9'H } RESULT-LIST "
           "{ '01'B, '1'B, '001'B } }", ("", "a", "bab", "ac")),
          ("of octets", "#Load", "OCTET STRING", "{ BITS-TO-BITS SOURCE-LIST { '01'H, 'FF'H, '00'H } RESULT-LIST { '0'B, '10'B, '11'B } }, { BITS-TO-BITS "
           "SOURCE-LIST { '0'B, '10'B, '11'B } RESULT-LIST { '1'B, '01'B, '001'B } }", (b"", b"\1", b"\xff\0\1", b"\2")),
          ("of bits", "#Load", "BIT STRING", "{ BIT-TO-BITS ZERO-PATTERN bits:'01'B ONE-PATTERN bits:'10'B }, { BITS-TO-BITS SOURCE-LIST { '01'B, '10'B } "
           "RESULT-LIST { '1'B, '01'B } }", tuple(map(bits, ("", "0", "1", "0110")))))),
)  # fmt: skip


# --- places and spaces ---------------------------------------------------------------------------------------------

_SHOWS = 'EXHIBITS HANDLE "kind" AT { 0 } AS bits:'
_AT_TWO = _SHOWS.replace("0", "2")
_APART = "n #INT (0..255), a #INT (0..7), v #Item"
_NINE = ({"a": 5, "v": 9}, {"a": 0, "v": 0})
_THERE_OUTER = "v USE-SET OPTIONAL-ENCODING there {< OUTER >}"


def _any(unit, step) -> str:
    return pointed(f"ALIGNED TO ANY {unit} PADDING one START-POINTER r MULTIPLE OF {step}")


def _pointing(
    what: str, parts: str, how: str, objects: str = "", encoded: str = "", values=_NINE, read=()
) -> Asked:
    return Asked(
        what, row(parts, how, objects, f"{encoded}v item {{< n >}}"), "", tuple(values), read
    )


def _leading(field: str, unit: str, values, read=()) -> Asked:
    """An optional element that a handle tells, in the place where a pointer leads."""
    return Asked(f"a handle where a pointer of {field} leads", dock(
        f"#Load ::= #CONCATENATION {{ n {field}, a #INT (0..3), v #One {_OF}, z #Two }} #One ::= #INT (0..7) #Two ::= #INT (0..7) one #One ::= {{ ENCODING {{ "
        f"ENCODING-SPACE SIZE 4 {_by_steps('INT-TO-INT increment:8')} ENCODING positive-int {_SHOWS}'1'B }} }} two #Two ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 "
        f"ENCODING positive-int {_SHOWS}'0'B }} }} {_LINE} there {{< REFERENCE:r >}} #OPTIONAL ::= {{ ALIGNED TO ANY nibble PADDING one START-POINTER r MULTIPLE OF "
        f"{unit} PRESENCE DETERMINED BY handle HANDLE \"kind\" }} load #Load ::= {{ ENCODE STRUCTURE {{ v one OPTIONAL-ENCODING there {{< n >}}, z two "
        "STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }", "load"), "", tuple(values), read)  # fmt: skip


_FAR = (1 << 61) + 2
_HOLE = (
    "num #Num ::= { USE #Which MAPPING DISTRIBUTION { 0..1 TO small, 5..255 TO large } WITH PER-BASIC-UNALIGNED } #Num ::= #INT (0..255) "
    "#Which ::= #CHOICE { small #INT (0..1), large #INT (5..255) }"
)  # fmt: skip
_AS_ONE = (
    "num #Num ::= { USE #Which MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED } #Num ::= #INT (0..255) #Which ::= #CONCATENATION { x #INT (0..255) }"
)  # fmt: skip
_ON_A_NIBBLE = "#Num ::= #INT (0..255) num #Num ::= { ENCODING { ALIGNED TO NEXT nibble PADDING one ENCODING-SPACE SIZE 8 ENCODING positive-int } }"
_NUM = _APART.replace("#INT (0..255)", "#Num")

_FAR_OCTETS = "ALIGNED TO ANY bit PADDING one START-POINTER r MULTIPLE OF octet"

PLACES = (
    *(_pointing(f"a multiple of {unit} by steps of {step}", _APART, _any(unit, step))
      for unit, step in ((3, 8), (5, 12), (7, 12), (6, 4), (12, 8), (8, 6), (9, 15), (4, 14))),
    *(_pointing(f"a multiple of {unit} by steps of {step} behind a boolean", f"b #BOOL, {_APART}", _any(unit, step), values=({"b": True, **v} for v in _NINE))
      for unit, step in ((3, 8), (5, 12), (7, 12))),
    # no place is a multiple of the one and as many steps of the other behind the first bit
    *(_pointing(f"a multiple of {unit} by steps of {step} where there is none", f"b #BOOL, {_APART}", _any(unit, step),
                values=({"b": True, **v} for v in _NINE))._replace(none=True) for unit, step in ((6, 4), (9, 15))),
    Asked("a number that a field can say once the others have their bits", row(
        "a #BOOL, m #INT (0..15), p #INT (0..6), v #Item", "#Item ::= #INT (0..15) item {< REFERENCE:r, REFERENCE:q >} #Item ::= { ENCODING { ALIGNED TO NEXT octet "
        f"START-POINTER q ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }} }}", "", "v item {< m, p >}"), "",
        ({"a": True, "v": 5}, {"a": False, "v": 9}), ("1 0011 011 101 00000",)),
    Asked("a number that a field can say once the others have their bits, by a transform", row(
        "a #BOOL, m #Many, p #Num, v #Item", "#Many ::= #INT (0..15) many #Many ::= { ENCODING { ENCODING-SPACE SIZE 4 ENCODING positive-int } } "
        "#Num ::= #INT (0..7) num #Num ::= { ENCODING { ENCODING-SPACE SIZE 3 ENCODING positive-int } } "
        "#Item ::= #INT (0..15) item {< REFERENCE:r, REFERENCE:q >} #Item ::= { ENCODING { ALIGNED TO NEXT dword32 "
        f"START-POINTER q ENCODER-{_by_steps('INT-TO-INT decrement:22')} ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }} }}", "", "m many, p num, v item {< m, p >}"),
        "", ({"a": True, "v": 5}, {"a": False, "v": 9})),
    Asked("a handle in an aligned structure", dock(
        f"#Load ::= #CONCATENATION {{ a #INT (0..3), v #One {_OF}, z #Two }} #One ::= #INT (0..7) #Two ::= #INT (0..7) one #One ::= {{ ENCODING {{ ENCODING-SPACE "
        f"SIZE 4 {_by_steps('INT-TO-INT increment:8')} ENCODING positive-int {_SHOWS}'1'B }} }} two #Two ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 ENCODING "
        f"positive-int {_SHOWS}'0'B }} }} apart #CONCATENATION ::= {{ ALIGNED TO NEXT nibble PADDING one ENCODING-SPACE CONCATENATION ALIGNMENT aligned }} "
        "there #OPTIONAL ::= { PRESENCE DETERMINED BY handle HANDLE \"kind\" } load #Load ::= { ENCODE STRUCTURE { v one OPTIONAL-ENCODING there, z two "
        "STRUCTURED WITH apart } WITH PER-BASIC-UNALIGNED }", "load"), "",
        tuple({"a": a, **v, "z": 3} for a in (0, 3) for v in ({"v": 5}, {})), ("01 11 1101 0011", "01 11 0011", "01 00 0011", "01 00 1101 0011")),
    Asked("an optional component behind the container whose end is to tell it", row(
        f"n #INT (0..15), s #Box, v #INT (0..9) {_MAY}", "#Box ::= #CONCATENATION { b #BOOL } box {< REFERENCE:r >} #Box ::= { ENCODE STRUCTURE { STRUCTURED WITH "
        f"long {{< r >}} }} WITH PER-BASIC-UNALIGNED }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} {_THERE} {{ PRESENCE "
        "DETERMINED BY container USING r }", "", "s box {< n >}, v USE-SET OPTIONAL-ENCODING there {< s >}"), "",
        ({"s": {"b": True}}, {"s": {"b": True}, "v": 5}), ("0001 1 000", "0001 1 0101"), none=True),
    Asked("a handle where a far pointer leads", led("#ALTERNATIVES", 'ALTERNATIVE DETERMINED BY handle HANDLE "kind"', kind("a", "0", _FAR_OCTETS) + kind(
        "b", "1", _FAR_OCTETS)).replace("#INT (0..255)", "#INT (0..4611686018427387903)"), "", ({"x": True, "s": ("a", 9)}, {"x": True, "s": ("b", 9)}),
        tuple(format(n, "062b") + "1 1 01001" for n in (8, (1 << 60) + 8, (1 << 61) + 8, (1 << 62) - 1, 0, 1))),
    Asked("a null of PER behind the last aligned place", dock(
        "#Load ::= #CONCATENATION { s #S, z #BOOL } #S ::= #CONCATENATION { b #BOOL, n #NULL } s #S ::= { ENCODE STRUCTURE { STRUCTURED WITH apart } WITH "
        "PER-BASIC-UNALIGNED } apart #CONCATENATION ::= { ALIGNED TO NEXT nibble ENCODING-SPACE CONCATENATION ALIGNMENT aligned }", "s"), "",
        ({"s": {"b": True, "n": NULL}, "z": True}, {"s": {"b": True}, "z": True}, {"s": {"b": False}, "z": True}), ("1 000 1 000", "1 1 000000")),
    *(Asked(f"a pad that begins with 0 and says that it shows {bit}", row(
        "p #PAD, b #BOOL", f"p #PAD ::= {{ ENCODING-SPACE SIZE 4 PAD-PATTERN bits:'0101'B {_SHOWS}'{bit}'B }}", "p"), "", ({"b": True}, {"b": False}),
        none=bit == "1") for bit in "01"),
    Asked("alternatives that show something else than one of them has", dock(
        "#Load ::= #CONCATENATION { n #INT (0..3), v #Either } #Either ::= #ALTERNATIVES { a #A, b #B } #A ::= #INT (0..7) #B ::= #INT (0..7) a #A ::= { ENCODING { "
        f"ENCODING-SPACE SIZE 4 ENCODING positive-int }} }} b #B ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 {_by_steps('INT-TO-INT increment:8')} ENCODING positive-int }} }} "
        f"either {{< REFERENCE:r >}} #ALTERNATIVES ::= {{ ALTERNATIVE USING r {_SHOWS}'1'B }} v {{< REFERENCE:r >}} #Either ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH "
        "either {< r >} } WITH Both } Both #ENCODINGS ::= { a | b } load #Load ::= { ENCODE STRUCTURE { v v {< n >} } WITH PER-BASIC-UNALIGNED }", "load"), "",
        ({"v": ("a", 5)}, {"v": ("b", 5)}), ("00 0101 00", "01 1101 00")),
    *(Asked(f"a pointer that takes no bits and says {n}", after("#INT", "ENCODING { START-POINTER r ENCODING-SPACE SIZE 4 }", f"#INT ({n}..{n})"), "",
            ({"v": 5}, {"v": -8}), ("0101",), none=True) for n in (0, 1)),
    _pointing("a field that cannot say the first place", _APART.replace("0..255", "5..20"), _any(4, 8)),
    _pointing("one that cannot say any but those before", _APART.replace("0..255", "0..9"), _any(4, 1)),
    _pointing("a field whose number goes to alternatives with a hole", _NUM, f"{_HOLE} {_any(4, 8)}", "num", "n num, ",
              (*_NINE, *({"n": n, **_NINE[0]} for n in (5, 2, 6)))),
    _pointing("a field whose number goes to a structure", _NUM, f"{_AS_ONE} {_any(4, 8)}", "num", "n num, "),
    _pointing("a field that is aligned itself", f"b #BOOL, {_NUM}", f"{_ON_A_NIBBLE} {_any(4, 1)}", "num", "n num, ", ({"b": True, **v} for v in _NINE)),
    _pointing("more octets than there are places", _APART.replace("0..255", "0..4611686018427387903"), pointed("START-POINTER r MULTIPLE OF octet"),
              values=(), read=tuple(format(n, "062b") + "101" + "0" * 7 + "1001" for n in (9, _FAR, (1 << 61) + 9, (1 << 62) - 1, 0, 1)))._replace(none=True),
    _leading("#INT (0..15)", "bit", (*({"a": a, "v": 5, "z": 3} for a in (0, 3)), *({"a": a, "z": 3} for a in (0, 3))),
             ("0110 01 1101 0011", "0111 01 0 1101 0011", "0101 01 1101 0011", "1000 01 01 1101 0011")),  # any place behind `a`
    Asked("a handle behind an alignment to any place", dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..15), a #INT (0..3), v #One {_OF}, z #Two }} #One ::= #INT (0..7) #Two ::= #INT (0..7) "
        f"one {{< REFERENCE:r >}} #One ::= {{ ENCODING {{ ALIGNED TO ANY nibble PADDING one START-POINTER r ENCODING-SPACE SIZE 4 "
        f"{_by_steps('INT-TO-INT increment:8')} ENCODING positive-int {_SHOWS}'1'B }} }} two #Two ::= {{ ENCODING {{ ALIGNED TO NEXT nibble "
        f"ENCODING-SPACE SIZE 4 ENCODING positive-int {_SHOWS}'0'B }} }} {_LINE} there #OPTIONAL ::= {{ PRESENCE DETERMINED BY handle HANDLE "
        "\"kind\" } load #Load ::= { ENCODE STRUCTURE { v one {< n >} OPTIONAL-ENCODING there, z two STRUCTURED WITH line } WITH "
        "PER-BASIC-UNALIGNED }", "load"), "", tuple({"a": a, **v, "z": 3} for a in (0, 3) for v in ({"v": 5}, {})),
        ("0110 01 1101 00 0011", "0111 01 0 1101 0 0011", "0101 01 1101 0011", "0110 01 0101 00 0011", "1000 01 01 1101 0011")),
    Asked("a handle whose last bit is behind the end", row(
        f"a #INT (0..127), v #One {_OF}", f"#One ::= #INT (0..3) one #One ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 ENCODING positive-int EXHIBITS HANDLE \"kind\" AT "
        f"{{ 1 }} AS bits:'0'B }} }} there #OPTIONAL ::= {_BY_KIND}", "", "v one OPTIONAL-ENCODING there"), "", ({"a": 5}, {"a": 5, "v": 3}, {"a": 5, "v": 0}),
        ("0000101 0", "0000101 1", "0000101 0 011 00000")),
    Asked("a handle behind the last bit of its element", row(
        f"n #INT (0..7), v #One {_OF}, z #Two", f"#One ::= #INT (0..15) #Two ::= #INT (0..7) one {{< REFERENCE:r >}} #One ::= {{ ENCODING {{ ENCODING-SPACE "
        f"{_VARIES} USING r ENCODING positive-int {_AT_TWO}'0'B }} }} two #Two ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 {_by_steps('INT-TO-INT increment:8')} "
        f"ENCODING positive-int {_AT_TWO}'1'B }} }} there #OPTIONAL ::= {{ PRESENCE DETERMINED BY handle HANDLE \"kind\" }}", "",
        "v one {< n >} OPTIONAL-ENCODING there, z two"), "", tuple({"v": v, "z": 2} for v in (4, 3, 2, 5, 0)), ("010 1110 0", "000 1010 0", "011 100 1010 000000")),
    _leading("#INT (0..4611686018427387903)", "octet", ({"a": 0, "v": 5, "z": 3}, {"a": 3, "z": 3}),
             tuple(format(n, "062b") + "01 1101 0011" for n in (8, _FAR + 6, (1 << 61) + 8, (1 << 62) - 1, 0, 1))),
    *(Asked(f"{what} {more} up to the end of its container", ended(parts, item(syntax, cls, "r"), "a item"), "", values, read, none="before" in more)
      for what, cls, syntax, ways, read in (
          ("a boolean", "#BOOL", _TO_THE_END, (True, False), ("0001 1", "0001 0")), ("a null", "#NUL", f"{_TO_THE_END} NULL-PATTERN bits:'101'B", (NULL,), ("0011 101",)))
      for more, parts, values in (("behind another one", "z #BOOL, a #Item", tuple({"s": {"z": True, "a": a}} for a in ways)),
                                  ("before what has no bits", "a #Item, z #NUL", tuple({"s": {"a": a, "z": NULL}} for a in ways)))),
    Asked("an optional element without bits that the end tells", row(
        f"a #INT (0..255), v #NUL {_MAY}", f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }}", "", _THERE_OUTER), "",
        ({"a": 1}, {"a": 1, "v": NULL}), ("00000001 00000000", "00000001 1")),
    *(Asked(f"an optional element with {near} that the end tells", row(
        f"b #BOOL, a #INT (0..127), v #INT (0..255) {_MAY}", f"{_THERE} {{ ALIGNED TO {near} PRESENCE DETERMINED BY container USING r }}", "", _THERE_OUTER), "",
        ({"b": True, "a": 1}, {"b": True, "a": 1, "v": 5}), ("10000001", "10000001 11111111", "10000001 11111110", "10000001 11111111 0000"))
      for near in ("NEXT word16 PADDING one", "NEXT octet")),
    *(Asked(f"an optional element by {turned}, or padding", row(
        f"a #INT (0..7), v #Item {_MAY}", f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }} " + item(
            f"ENCODING {{ ENCODING-SPACE SIZE 1 MULTIPLE OF nibble ENCODING positive-int BIT-REVERSAL {turned} }}", "#INT (1..14)"), "",
        "v item OPTIONAL-ENCODING there {< OUTER >}"), "", ({"a": 1}, *({"a": 1, "v": v} for v in (1, 5, 8, 14, 15))), ("001 00001", "001 00000", "001 11110"))
      for turned in ("reverse-bits-in-units", "reverse-half-units", "reverse-bits-in-half-units")),
    *(Asked(f"what stands behind an absent one, {what}", dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..255), a #INT (0..65535) {_MAY}, s {cls} }} load #Load ::= {{ ENCODE STRUCTURE {{ "
        f"a USE-SET OPTIONAL-ENCODING there, s {how} STRUCTURED WITH line }} WITH Dock }} {_LINE} fill #OUTER ::= {{ PADDING MULTIPLE OF word16 }} "
        f"there #There ::= {{ PRESENCE DETERMINED BY container USING OUTER }} #There ::= #OPTIONAL all {of} ::= {{ {syntax} }}", "load | fill"), "",
        tuple({"n": 1, **a, "s": value} for a in ({}, {"a": 5}) for value in values), ("00000001", "00000001 00000000", "00000001 00000001"))
      for what, cls, of, how, syntax, values in (
          ("octets", "#OCTETS", "#OCTETS", "all", _IN_ALL, (b"", b"\0", b"\1")),
          ("a list", "#REPETITION { #INT (0..255) }", "#REPETITION", "{ ENCODE STRUCTURE { STRUCTURED WITH all } WITH Dock }", _IN_ALL, ([], [0], [1])),
          ("a number", "#INT (0..255)", "#INT", "all", f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY container USING OUTER }}", (0, 1)))),
)  # fmt: skip

_SPACE = (
    "#Load ::= #CONCATENATION {{ a #BOOL, s #Inner, b #BOOL }} #Inner ::= #CONCATENATION {{ m #INT (0..7), n #INT (0..{}) }} inner #Inner ::= {{ ENCODE STRUCTURE {{ "
    "STRUCTURED WITH {{ ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF {} {} }} }} WITH PER-BASIC-UNALIGNED }}"
)  # fmt: skip
#: A number that says how many bits another one has, which says how many a bitstring has, in a space that leans to the right.
_LATE = (
    f"#Size ::= #INT (0..63) size {{< REFERENCE:r >}} #Size ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} {_SET} ENCODING positive-int }} }} "
    f"#Item ::= #BITS item {{< REFERENCE:r >}} #Item ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} {_SET} }} }} "
    "late {< REFERENCE:u >} #Late ::= { ENCODE STRUCTURE { n size {< m >}, v item {< n >} STRUCTURED WITH space {< u >} } WITH PER-BASIC-UNALIGNED } "
    "space {< REFERENCE:u >} #CONCATENATION ::= { ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF word16 VALUE-PADDING JUSTIFIED right:0 "
    "UNUSED BITS USING u } #Late ::= #CONCATENATION { m #INT (0..7), n #Size, v #Item }"
)  # fmt: skip
_MANY = tuple({"v": bits(("10110" * 9)[:n])} for n in (0, 1, 3, 4, 7, 8, 9, 10, 15, 16, 20, 40))
_PADS = tuple(f"VALUE-PADDING JUSTIFIED {lean} {_FREE}" for lean in ("left:0", "left:3", "right:3"))


def _partly(space: str, more: str = "") -> Asked:
    """A structure of one bit or of four in a space, which a field before it may tell."""
    return Asked(f"a part of one bit or four in {space}{more}", dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..3), s #Part{more} }} #Part ::= #CONCATENATION {{ p #BOOL, m #INT (0..7) {_MAY} }} {_THERE} {{ PRESENCE {_SET} }} "
        f"part {{< REFERENCE:r >}} #Part ::= {{ ENCODE STRUCTURE {{ m USE-SET OPTIONAL-ENCODING there {{< p >}} STRUCTURED WITH {{ ENCODING-SPACE {space} }} }} "
        "WITH PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { s part {< n >} } WITH PER-BASIC-UNALIGNED }", "load"), "",
        tuple({"n": 1, "s": s, **({"z": True} if more else {})} for s in ({}, {"m": 5})),
        ("01 0", "01 1 101", "01 1 0000 0", "01 0000 1", "01 1 111 1", "01 00 1 101 1", "01 001 0000 0"))  # fmt: skip


SPACES = (
    *(Asked(f"a truth of any other pattern, leaning {lean}", row(
        "v #Flag, w #INT (0..3)", "#Flag ::= #BOOL flag #Flag ::= { ENCODING-SPACE SIZE 4 TRUE-PATTERN different:any FALSE-PATTERN bits:'01'B VALUE-PADDING "
        f"JUSTIFIED {lean} PRE-PADDING one POST-PADDING one UNUSED BITS DETERMINED BY not-needed }}", "", "v flag"), "", ({"v": True, "w": 1}, {"v": False, "w": 2}),
        ("1101 01 00", "0111 01 00", "1100 01 00", "1011 01 00", "1001 01 00")) for lean in ("left:0", "right:0", "right:1")),
    Asked("the last of a list has a space that ends behind the end of the whole", dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..3), s #REPETITION {{ #Part }} }} #Part ::= #CONCATENATION {{ p #BOOL, m #INT (0..7) {_MAY} }} {_THERE} "
        f"{{ PRESENCE {_SET} }} part #Part ::= {{ ENCODE STRUCTURE {{ m USE-SET OPTIONAL-ENCODING there {{< p >}} STRUCTURED WITH {{ ENCODING-SPACE "
        f"SIZE self-delimiting-values MULTIPLE OF nibble {_LEFT} }} }} WITH PER-BASIC-UNALIGNED }} all #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE "
        f"{_VARIES} DETERMINED BY container USING OUTER }} }} {_LINE} fill #OUTER ::= {{ PADDING MULTIPLE OF bit }} load #Load ::= {{ ENCODE STRUCTURE {{ s {{ "
        "ENCODE STRUCTURE { part STRUCTURED WITH all } WITH PER-BASIC-UNALIGNED } STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }", "load | fill"), "",
        tuple({"n": 1, "s": s} for s in ([], [{}], [{"m": 5}], [{}, {"m": 5}], [{"m": 5}, {}])), ("01 0000 0000 01", "01 0000 01", "01 1101 0000 00")),
    *(_partly(space, more) for space in (
        "SIZE self-delimiting-values MULTIPLE OF nibble", f"SIZE self-delimiting-values MULTIPLE OF nibble {_LEFT}",
        *(f"SIZE self-delimiting-values MULTIPLE OF {unit} VALUE-PADDING JUSTIFIED left:2 {_FREE}" for unit in ("nibble", "word16")),
        *(f"{_VARIES} MULTIPLE OF nibble USING r {pads}" for pads in ("", _LEFT, f"VALUE-PADDING JUSTIFIED left:2 {_FREE}")))
      for more in ("", ", z #BOOL")),
    Asked("a bound beyond 64 bits", number("#INT (-1180591620717411303424..5)", "ENCODING-SPACE SIZE 8"), "", (-129, -128, 0, 5, 6)),
    *(Asked(f"{3 + size} bits in units of an {unit} {pads}", dock(_SPACE.format((1 << size) - 1, unit, pads), "inner"), "",
            tuple({"a": True, "s": {"m": 5, "n": n}, "b": True} for n in (0, 1, 3)), ("1 10111000 1", "1 10111", "1 10111 001 1"))
      for size, unit, pads in ((5, "octet", ""), *((2, "octet", pads) for pads in _PADS), (2, "nibble", f"VALUE-PADDING JUSTIFIED right:1 {_FREE}"))),
    *(Asked(f"5 bits in units of an octet {pads}", dock(_SPACE.format(3, "octet", pads), "inner"), "", ({"a": True, "s": {"m": 5, "n": 1}, "b": True},),
            ("1 10111000 1", "1 10111", "1 10111 001 1"), none=True) for pads in ("", *(f"VALUE-PADDING JUSTIFIED {lean} {_FREE}" for lean in ("left:4", "right:4")))),
    *(Asked(f"a boolean of one bit or three that leans {lean}", after(
        "#BOOL", f"ENCODING-SPACE {_VARIES} MULTIPLE OF nibble {_SET} TRUE-PATTERN bits:'1'B FALSE-PATTERN bits:'010'B VALUE-PADDING JUSTIFIED {lean} {_FREE}"), "",
        ({"v": True}, {"v": False}), ("001 0100", "001 0001", "010 01000000", "010 00000001")) for lean in ("left:2", "right:2", "left:0", "right:0")),
    Asked("a space that is cut within its padding", one("#BOOL", f"ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF word16 {_LEFT}"), "", (True, False),
          ("1", "10000000", "10000000 0000000", "10000000 00000001")),
    Asked("one that is cut before a value that leans to the right", row(
        "v #Item, b #BOOL", item(f"ENCODING-SPACE SIZE 1 MULTIPLE OF word16 VALUE-PADDING JUSTIFIED right:3 {_FREE}", "#BOOL"), "", "v item"), "",
        tuple({"v": v, "b": b} for v in (True, False) for b in (True, False)), ("1", "10000000", "00000000 00001000")),
    *(Asked(f"sizes that are known late {where}", dock(
        f"#Load ::= #CONCATENATION {{ u #INT (0..15), {parts} }} load #Load ::= {{ ENCODE STRUCTURE {{ l late {{< u >}} }} WITH PER-BASIC-UNALIGNED }} "
        + _LATE, "load"), "",
        tuple({**more, "l": value} for value in _MANY)) for where, parts, more in (
            ("at the end", "l #Late", {}), ("between booleans", "a #BOOL, l #Late, b #BOOL", {"a": True, "b": True}))),
    Asked("a checksum where no octet begins", row("a #INT (0..15), c #Sum, b #INT (0..15)", "#Sum ::= #BCIR-CHECKSUM sum #Sum ::= { ALGORITHM "
          "octets-sum-to-zero COVERS preceding }", "sum"), "", ({"a": 0, "b": 0}, {"a": 1, "b": 2}), ("0" * 16,), ("checksum",), True),
    Asked("a checksum in an element that is only padding", dock(
        f"#Load ::= #CONCATENATION {{ a #INT (0..255), s #Sum, v #Part {_OF} }} #Part ::= #CONCATENATION {{ x #INT (0..255), t #Sum, y #INT (1..255) }} #Sum ::= "
        f"#BCIR-CHECKSUM sum #Sum ::= {{ ALGORITHM octets-sum-to-zero COVERS preceding }} {_OUT} {_LINE} outer #OUTER ::= {{ PADDING MULTIPLE OF dword32 }}",
        "there | line | sum | outer"), "", ({"a": 0}, {"a": 1}, {"a": 1, "v": {"x": 2, "y": 3}}, {"a": 0, "v": {"x": 0, "y": 3}}),
        ("00000000" * 4, "00000001 11111111 00000000 00000000"), ("checksum",)),
)  # fmt: skip


# --- what is read back ---------------------------------------------------------------------------------------------

#: Two numbers of which the first bit tells the class, and the choice of one of them, which an encoder reads back.
_ONE_OF = (
    f"a #A ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 ENCODING positive-int {_SHOWS}'0'B }} }} b #B ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 "
    f"{_by_steps('INT-TO-INT increment:8')} ENCODING positive-int {_SHOWS}'1'B }} }} which #CHOICE ::= {{ ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }}"
)  # fmt: skip
_WHICH = "{ ENCODE STRUCTURE { a a, b b STRUCTURED WITH which } WITH PER-BASIC-UNALIGNED }"

READ_BACK = (
    Asked("a DEFAULT that a field asks for", _in_parts(f"v USE-SET OPTIONAL-ENCODING there {{< p >}}, c {_WHICH} STRUCTURED WITH line", (
        f"{_ONE_OF} {_ASKED} line #SEQUENCE ::= {{ ENCODING-SPACE }}")),
        "Load ::= SEQUENCE { p BOOLEAN, v INTEGER (0..15) DEFAULT 7, c CHOICE { a A, b B } } A ::= INTEGER (0..7) B ::= INTEGER (0..7)",
        tuple({"p": p, "c": (c, 5), **v} for p in (True, False) for c in "ab" for v in ({}, {"v": 7}, {"v": 5}))),
    Asked("a DEFAULT that a field asks for, in what an encoder reads", _in_parts(
        "v USE-SET OPTIONAL-ENCODING there {< p >}, o a OPTIONAL-ENCODING shown, c b STRUCTURED WITH line", (
            f"{_ONE_OF.partition(' which ')[0]} {_ASKED} shown #OPTIONAL ::= {{ PRESENCE DETERMINED BY handle HANDLE \"kind\" }} line #SEQUENCE ::= {{ "
            "ENCODING-SPACE }")),
        "Load ::= SEQUENCE { p BOOLEAN, v INTEGER (0..15) DEFAULT 7, o A OPTIONAL, c B } A ::= INTEGER (0..7) B ::= INTEGER (0..7)",
        tuple({"p": p, "c": 5, **o, **v} for p in (True, False) for o in ({}, {"o": 5}) for v in ({}, {"v": 7}, {"v": 5}))),
    Asked("fields that are set within alternatives and lists", _in_parts(f"l {{ ENCODE WITH Lists }}, c {_WHICH}", (
        f"{_ONE_OF} #Load ::= #CONCATENATION {{ l #List, c #Pick }} #List ::= #SEQUENCE-OF {{ #Cell }} (SIZE (0..3)) #Cell ::= #CONCATENATION {{ n #INT (0..7), v "
        f"#Item }} #Pick ::= #CHOICE {{ a #A, b #B }} #A ::= #INT (0..7) #B ::= #INT (0..7) #Item ::= #INT (0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ "
        f"{_NUMBER} }} "
        "cell #Cell ::= { ENCODE STRUCTURE { v item {< n >} } WITH PER-BASIC-UNALIGNED } Lists #ENCODINGS ::= { cell } COMPLETED BY PER-BASIC-UNALIGNED")), "",
        (*({"l": [{"v": v} for v in vs], "c": (c, 5)} for vs in ((), (1,), (5, 200, 3)) for c in "ab"), {"l": [{"n": 4, "v": 5}], "c": ("a", 1)},
         {"l": [{"n": 3, "v": 5}], "c": ("a", 1)})),
    *(Asked(f"{one.clause}: a value that its own side reads, {i}", one.text, "", (one.value,), (one.bits,)) for i, one in enumerate(SIDED)),
    Asked("an alternative and elements that are nulls, which nobody gives", doubtful(
        "n #INT (0..1), c #ALTERNATIVES { a #NUL, b #INT (0..7) }, m #INT (0..3), l #REPETITION { #NUL }", (
            f"which {{< REFERENCE:r >}} #ALTERNATIVES ::= {{ ALTERNATIVE USING r }} many {{< REFERENCE:r >}} #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE "
            f"{_VARIES} MULTIPLE OF repetitions USING r }} }} nil #NUL ::= {{ ENCODING-SPACE SIZE 1 NULL-PATTERN bits:'1'B }}"),
        "c which {< n >}, l { ENCODE STRUCTURE { STRUCTURED WITH many {< m >} } WITH Dock },", "| nil"), "",
        tuple({"c": c, "l": some, **o, "z": 0} for c in (("a", MISSING), ("a", NULL), ("b", 5), ("a", 1))
              for some in ([], [MISSING, MISSING], [NULL, MISSING]) for o in ({}, {"o": 1}))),
    Asked("a structure of nulls that nobody gives", dock(
        f"#Load ::= #CONCATENATION {{ h #Head, a #A {_MAY}, c #C, s #Nulls }} #Head ::= #CONCATENATION {{ p #NUL, q #Nulls }} #Nulls ::= #CONCATENATION {{ r #NUL }} "
        f"{_KINDS} #There ::= #OPTIONAL there #There ::= {_BY_KIND} {_LINE}", "a | c | there | line"), "",
        ({"a": 5, "c": 200}, {"c": 200}, {"h": {}, "c": 200, "s": {}}, {"h": {"p": NULL, "q": {"r": NULL}}, "c": 200, "s": {"r": NULL}})),
)  # fmt: skip

TABLES = {
    "by PER": BY_PER,
    "by steps": STEPS,
    "mapped": MAPPED,
    "telling": TELLING,
    "strings": STRINGS,
    "places": PLACES,
    "spaces": SPACES,
    "read back": READ_BACK,
}


# --- the other sets of PER -----------------------------------------------------------------------------------------

#: The sets of PER beside PER-BASIC-UNALIGNED (X.692 18.2).
OTHERS = ("PER-BASIC-ALIGNED", "PER-CANONICAL-ALIGNED", "PER-CANONICAL-UNALIGNED")


def under(by: str) -> dict:
    """The rows above that name PER-BASIC-UNALIGNED, with another set in its place, by the names of their tables."""
    return {
        f"{name}, {by}": tuple(
            row._replace(what=f"{row.what}, {by}", text=row.text.replace("PER-BASIC-UNALIGNED", by))
            for row in table
            if "PER-BASIC-UNALIGNED" in row.text
        )
        for name, table in TABLES.items()
    }


UNDER = {by: under(by) for by in OTHERS}

#: Objects that say what X.691 says of a BOOLEAN and of a NULL: with one of them in it, a type is encoded part by part
#: on the Python rail too.
_AS_PER = "flag #BOOLEAN ::= { ENCODING-SPACE } nil #NULL ::= { ENCODING-SPACE }"


def _whole(by: str) -> str:
    return f"Dock #ENCODINGS ::= {by}"


def _parted(by: str) -> str:
    return f"{_AS_PER} Dock #ENCODINGS ::= {{ flag | nil }} COMPLETED BY {by}"


def _after_a_bit(what: str, kind: str, values, read=(), more: str = "", **how) -> tuple:
    """A type behind one bit, where the ALIGNED variant has to fill up to an octet before what it aligns (X.691 11.1.4),
    by each of its two sets, as one and part by part."""
    types = f"Load ::= SEQUENCE {{ b BOOLEAN, v {kind} }} {more}"
    given = tuple({"b": True, "v": value} for value in values)
    return tuple(
        Asked(f"{what} behind a bit, {by}{parts}", set_of(by), types, given, tuple(read), **how)
        for by in ("PER-BASIC-ALIGNED", "PER-CANONICAL-ALIGNED")
        for parts, set_of in (("", _whole), (", part by part", _parted))
    )


def _items(count: int) -> str:
    return ", ".join(f"v{i}" for i in range(count))


def _nulls(count: int) -> str:
    """So many alternatives, the last of which has bits."""
    return ", ".join([*(f"c{i} NULL" for i in range(count - 1)), f"c{count - 1} INTEGER (0..3)"])


_OCTETS = tuple(
    bytes(i % 251 for i in range(n)) for n in (0, 1, 2, 3, 127, 128, 254, 255, 256, 257, 300)
)
_BYTES = "01100001 01100010 01100011"
_FAR_OFF = "INTEGER (-9223372036854775808..9223372036854775807)"

#: What the ALIGNED variant has otherwise than the other one (X.691 11.1.4, 11.5.7, 11.9, 16, 17, 30.5), behind a bit.
#: The bits to read have another bit than a zero before an octet, a number in more octets than it needs, or in more
#: than its bounds have, and encodings that end before the octet.
ALIGNED = (
    *_after_a_bit("a number of 255 values, which is not aligned", "INTEGER (0..254)", (0, 1, 254, 255),
                  ("1 00000101", "1 11111111", "1 0000")),
    *_after_a_bit("a number of 256 values in an octet", "INTEGER (0..255)", (0, 5, 255, 256, -1),
                  ("1 0000000 00000101", "1 0000001 00000101", "1 1000000 00000101", "1 0000000 0000010", "1 000", "1")),
    *_after_a_bit("a number from 1 to 256 in an octet", "INTEGER (1..256)", (1, 2, 256, 0, 257)),
    *_after_a_bit("a number of 257 values in two octets", "INTEGER (0..256)", (0, 255, 256, 257),
                  ("1 0000000 00000001 00000000", "1 0000000 00000001 00000001", "1 0010000 00000000 00000101",
                   "1 0000000 00000000")),
    *_after_a_bit("a number of 64K values in two octets", "INTEGER (-1..65534)", (-1, 0, 65534, 65535, -2)),
    *_after_a_bit("a number of 64K values and one in as few octets as hold it", "INTEGER (0..65536)",
                  (0, 255, 256, 65535, 65536, 65537),
                  ("1 00 00000 00000101", "1 01 00000 00000000 00000101", "1 11 00000 00000000 00000000 00000000 00000101",
                   "1 10 00000 00000001 00000000 00000001", "1 00 10000 00000101", "1 10 00000 00000001 00000000",
                   "1 01 00000 00000001 00000000", "1 0")),
    *_after_a_bit("a number of any 64 bits in as few octets as hold it", _FAR_OFF, (-_LAST - 1, -_LAST, -1, 0, 255, 256, _LAST),
                  ("1 000 0000 00000000", "1 111 0000 " + "1" * 64, "1 001 0000 00000000 00000001", "1 111 1000 " + "1" * 64)),
    *_after_a_bit("a number of 2^32 values and one", "INTEGER (1..4294967297)", (1, 256, 4294967296, 4294967297, 0, 4294967298),
                  ("1 100 0000 00000001 00000000 00000000 00000000 00000000", "1 100 0000 00000001 00000000 00000000 00000000 00000001",
                   "1 101 0000 00000001 00000000 00000000 00000000 00000000 00000000")),
    *_after_a_bit("a number without bounds", "INTEGER", (0, 127, 128, -128, -129, 1 << 40, -_LAST - 1, _LAST),
                  ("1 0000000 00000001 00000101", "1 0100000 00000001 00000101", "1 0000000 00000010 00000000 00000101",
                   "1 0000000 00000000", "1 0000000 00001001 00000001" + "0" * 64, "1 0000000")),
    *_after_a_bit("a number with a least value", "INTEGER (5..MAX)", (5, 260, 261, 70000, _LAST, 4),
                  ("1 0000000 00000001 00000000", "1 0000000 00000010 00000000 00000001", "1 0000001 00000001 00000000")),
    *_after_a_bit("an enumeration of 255 items, which is not aligned", f"ENUMERATED {{ {_items(255)} }}", (0, 1, 254, 255),
                  ("1 11111110", "1 11111111")),
    *_after_a_bit("an enumeration of 256 items in an octet", f"ENUMERATED {{ {_items(256)} }}", (0, 1, 255, 256),
                  ("1 0000000 11111111", "1 0001000 11111111", "1 0000000 1111111")),
    *_after_a_bit("an enumeration of 257 items in two octets", f"ENUMERATED {{ {_items(257)} }}", (0, 255, 256, 257),
                  ("1 0000000 00000001 00000000", "1 0000000 00000001 00000001", "1 0000010 00000001 00000000")),
    *_after_a_bit("a choice of 255, which is not aligned", f"CHOICE {{ {_nulls(255)} }}",
                  (("c0", NULL), ("c253", NULL), ("c254", 3), ("c255", NULL)), ("1 11111110 11", "1 11111111 11")),
    *_after_a_bit("a choice of 256 by an octet", f"CHOICE {{ {_nulls(256)} }}",
                  (("c0", NULL), ("c254", NULL), ("c255", 3)), ("1 0000000 11111111 11", "1 0000100 11111111 11", "1 0000000 1111111")),
    *_after_a_bit("a choice of 257 by two octets", f"CHOICE {{ {_nulls(257)} }}",
                  (("c0", NULL), ("c255", NULL), ("c256", 3)),
                  ("1 0000000 00000001 00000000 11", "1 0000000 00000001 00000001 11", "1 1000000 00000001 00000000 11")),
    *(one for size, read in (
        ("0..254", ("1 00000011" + _BYTES, "1 11111111")),
        ("0..255", ("1 0000000 00000011" + _BYTES, "1 0000010 00000011" + _BYTES, "1 0000000 0000001")),
        ("1..256", ("1 0000000 00000010" + _BYTES, "1 0000000 11111111")),
        ("0..256", ("1 0000000 00000000 00000011" + _BYTES, "1 0000000 00000001 00000001", "1 0100000 00000000 00000011" + _BYTES)),
        ("0..65535", ("1 0000000 00000000 00000011" + _BYTES,)),
        ("0..65536", ("1 0000000 00000011" + _BYTES, "1 0000001 00000011" + _BYTES)),
    ) for one in _after_a_bit(f"octets of the sizes {size} behind their number", f"OCTET STRING (SIZE ({size}))", _OCTETS, read)),
    *_after_a_bit("two octets, which are not aligned", "OCTET STRING (SIZE (2))", (b"ab", b"\0\xff", b"a", b"abc"),
                  ("1 01100001 01100010", "1 0110000")),
    *_after_a_bit("three octets, which are", "OCTET STRING (SIZE (3))", (b"abc", b"\0\xff\0", b"ab", b"abcd"),
                  ("1 0000000" + _BYTES, "1 0000100" + _BYTES, "1" + _BYTES, "1 0000000 01100001 01100010")),
    *_after_a_bit("no more than two octets behind their number", "OCTET STRING (SIZE (0..2))", (b"", b"a", b"ab", b"abc"),
                  ("1 00", "1 01 00000 01100001", "1 01 01000 01100001", "1 10 00000 01100001 01100010", "1 11 00000" + _BYTES)),
    *_after_a_bit("octets of any number", "OCTET STRING", (b"", b"a", bytes(127), bytes(128), bytes(16384), bytes(16385)),
                  ("1 0000000 00000000", "1 0000000 00000001 01100001", "1 0001000 00000001 01100001", "1 00000001 01100001"),
                  scratch=1 << 20),
    *_after_a_bit("sixteen bits, which are not aligned", "BIT STRING (SIZE (16))", (bits("10" * 8), bits("1" * 16), bits("1" * 15)),
                  ("1 1010101010101010", "1 101010101010101")),
    *_after_a_bit("seventeen bits, which are", "BIT STRING (SIZE (17))", (bits("10" * 8 + "1"), bits("0" * 17), bits("1" * 16)),
                  ("1 0000000 10101010 10101010 1", "1 0000001 10101010 10101010 1", "1 10101010 10101010 1")),
    *_after_a_bit("no more than seventeen bits behind their number", "BIT STRING (SIZE (0..17))",
                  (bits(""), bits("1"), bits("10" * 8), bits("10" * 8 + "1"), bits("1" * 18)),
                  ("1 00000", "1 00001 00 1", "1 00001 01 1", "1 10001 00 10101010 10101010 1", "1 10010 00 10101010 10101010 10")),
    *_after_a_bit("bits of any number", "BIT STRING", (bits(""), bits("1"), bits("1" * 127), bits("1" * 128), bits("10" * 8192), bits("1" * 16385)),
                  ("1 0000000 00000000", "1 0000000 00000001 1", "1 0000010 00000001 1"), scratch=1 << 20),
    *(one for what, kind, values, read in (
        ("four characters of four bits each, which are not aligned", "NumericString (SIZE (4))", ("1234", " 0 9", "123", "12345", "12a4"),
         ("1 0010 0011 0100 0101", "1 1111 0011 0100 0101")),
        ("five of them, which are", "NumericString (SIZE (5))", ("12345", "     ", "1234"),
         ("1 0000000 0010 0011 0100 0101 0110", "1 0000001 0010 0011 0100 0101 0110")),
        ("no more than three of them behind their number", "NumericString (SIZE (0..3))", ("", "1", "123", "1234"),
         ("1 00", "1 01 0010", "1 11 0010 0011 0100")),
        ("no more than four of them, which are aligned", "NumericString (SIZE (0..4))", ("", "1", "1234", "12345"),
         ("1 000", "1 001 0000 0010", "1 001 0100 0010", "1 100 0000 0010 0011 0100 0101", "1 101 0000 0010 0011 0100 0101 0110")),
        ("two characters of an octet each, which are not aligned", "IA5String (SIZE (2))", ("ab", "\x7f\x00", "a", "\x80b"),
         ("1 01100001 01100010", "1 11100001 01100010")),
        ("no more than two of them, which are", "IA5String (SIZE (0..2))", ("", "a", "ab", "abc"),
         ("1 00", "1 01 00000 01100001", "1 01 00100 01100001", "1 10 00000 01100001 01100010", "1 10 00000 11100001 01100010")),
        ("three of them", "IA5String (SIZE (3))", ("abc", "ab"), ("1 0000000" + _BYTES, "1 1000000" + _BYTES)),
        ("characters of one bit each", 'IA5String (FROM ("ab")) (SIZE (0..20))', ("", "a", "ab" * 8, "b" * 17, "ab" * 10, "c"),
         ("1 00000", "1 10000 000 01010101 01010101", "1 10000 100 01010101 01010101")),
        ("characters of two bits each", 'IA5String (FROM ("abc")) (SIZE (8))', ("abcabcab", "a" * 8, "a" * 7, "abcabcad"),
         ("1 0001100001100001", "1 1101100001100001")),
        ("nine of them", 'IA5String (FROM ("abc")) (SIZE (9))', ("abcabcabc", "a" * 8), ("1 0000000 00011000 01100001 10", "1 0000011 00011000 01100001 10")),
        ("characters of four bits each where three would tell them apart", 'IA5String (FROM ("abcde")) (SIZE (0..7))', ("", "abcde", "eeeeeee", "f"),
         ("1 000", "1 010 0000 0000 0001", "1 010 0100 0000 0001", "1 010 0000 0000 0101")),
        ("characters of an octet where five bits would tell them apart", 'IA5String (FROM ("a".."q")) (SIZE (0..3))', ("", "aq", "qqq", "r"),
         ("1 00", "1 10 00000 01100001 01110001", "1 10 00000 00000000 00010000")),
        ("a character of two octets, which is not aligned", "BMPString (SIZE (1))", ("a", "\ufffd", "", "ab"), ("1 00000000 01100001",)),
        ("no more than one of them, which is", "BMPString (SIZE (0..1))", ("", "a", "\u4e2d", "ab"),
         ("1 0", "1 1 000000 00000000 01100001", "1 1 000010 00000000 01100001")),
        ("a character of four octets", "UniversalString (SIZE (1))", ("a", "\U0010ffff", "\ud800"),
         ("1 0000000 00000000 00000000 00000000 01100001", "1 0000000 00000000 00010001 00000000 00000000")),
        ("characters of any number", "VisibleString", ("", "a", "abc", "a" * 128, "\x7f"),
         ("1 0000000 00000001 01100001", "1 0000100 00000001 01100001")),
        ("UTF-8", "UTF8String", ("", "a", "\u00e9", "\u4e2d\U0010ffff", "a" * 128),
         ("1 0000000 00000001 01100001", "1 0000000 00000010 11000011 10101001", "1 0010000 00000001 01100001")),
    ) for one in _after_a_bit(what, kind, values, read)),
    *_after_a_bit("a list of octets behind its number", "SEQUENCE OF INTEGER (0..255)",
                  ([], [1], [1, 2, 3], list(range(128)), [256]),
                  ("1 0000000 00000000", "1 0000000 00000001 00000101", "1 0000001 00000001 00000101")),
    *_after_a_bit("no more than 300 numbers of a bit and of an octet", "SEQUENCE (SIZE (0..300)) OF Pair",
                  ([], [{"f": True, "n": 5}], [{"f": i % 2 == 0, "n": i % 256} for i in range(300)], [{"f": True, "n": 256}]),
                  ("1 0000000 00000000 00000000", "1 0000000 00000000 00000001 1 0000000 00000101",
                   "1 0000000 00000000 00000001 1 0010000 00000101"), "Pair ::= SEQUENCE { f BOOLEAN, n INTEGER (0..255) }"),
    *_after_a_bit("a list in blocks", "SEQUENCE OF INTEGER (0..1)", tuple([i % 3 % 2 for i in range(n)] for n in (127, 128, 16383, 16384, 16390)),
                  ("1 0000000 11000001" + "01" * 8192 + "00000000", "1 0000000 11000001" + "01" * 8192 + "0000000 00000000"),
                  scratch=1 << 22),
    *_after_a_bit("two numbers in as few octets as hold them", "SEQUENCE (SIZE (2)) OF INTEGER (0..70000)", ([0, 70000], [255, 256], [1])),
    *_after_a_bit("a set as a list", "SET OF INTEGER (0..70000)", ([], [66000, 3, 300, 0], [5, 5])),
    *_after_a_bit("a structure whose components may be absent", "SEQUENCE { o OCTET STRING (SIZE (3)) OPTIONAL, p INTEGER (0..255) OPTIONAL, "
                  "q Inner DEFAULT { x 1 } }", ({}, {"o": b"abc"}, {"p": 7}, {"o": b"abc", "p": 7, "q": {"x": 2}}, {"q": {"x": 1}}),
                  (), "Inner ::= SEQUENCE { x INTEGER (0..3) }"),
    *(Asked(f"{what} of no elements before a bit, {by}{parts}", set_of(by), f"Load ::= SEQUENCE {{ b BOOLEAN, v {kind}, z BOOLEAN }}",
            tuple({"b": True, "v": value, "z": True} for value in values), read)
      for what, kind, values, read in (
          ("octets", "OCTET STRING (SIZE (0..2))", (b"", b"ab"), ("1 00 1", "1 00 00000 1", "1 01 00000 01100001 1")),
          ("bits", "BIT STRING (SIZE (0..17))", (bits(""), bits("1" * 17)), ("1 00000 1", "1 00000 00 1")),
          ("characters of an octet", "IA5String (SIZE (0..2))", ("", "ab"), ("1 00 1", "1 00 00000 1")),
          ("characters of four bits", "NumericString (SIZE (0..4))", ("", "1234"), ("1 000 1", "1 000 0000 1")),
          ("a list of octets", "SEQUENCE (SIZE (0..2)) OF INTEGER (0..255)", ([], [1, 2]), ("1 00 1", "1 00 00000 1")))
      for by in ("PER-BASIC-ALIGNED", "PER-CANONICAL-ALIGNED")
      for parts, set_of in (("", _whole), (", part by part", _parted))),
    *_after_a_bit("octets that contain an encoding", "OCTET STRING (CONTAINING Inner)",
                  (Contained({"x": True, "y": 0}), Contained({"x": False, "y": 70000})),
                  ("1 0000000 00000010 10000000 00000000", "1 0000000 00000010 10100000 00000000", "1 0000000 00000001 10000000",
                   "1 0000000 00000011 10000000 00000000 00000000"), "Inner ::= SEQUENCE { x BOOLEAN, y INTEGER (0..70000) }"),
    *_after_a_bit("bits that contain one, in whole octets", "BIT STRING (CONTAINING Inner)",
                  (Contained({"x": True, "y": 0}), Contained({"x": False, "y": 70000})),
                  ("1 0000000 00010000 10000000 00000000", "1 0000000 00001101 10000000 00000", "1 0000000 00001001 10000000 0",
                   "1 0000000 00011000 10000000 00000000 00000000"), "Inner ::= SEQUENCE { x BOOLEAN, y INTEGER (0..70000) }"),
)  # fmt: skip


# --- what CANONICAL-PER leaves no choice of --------------------------------------------------------------------------

_SIMPLE = (
    'Load ::= SEQUENCE { a BOOLEAN DEFAULT TRUE, b INTEGER (0..7) DEFAULT 3, c IA5String (SIZE (2)) DEFAULT "ab", '
    "d ENUMERATED { p, q } DEFAULT q, e OCTET STRING (SIZE (1)) DEFAULT 'A5'H, f BIT STRING (SIZE (3)) DEFAULT '101'B, z BOOLEAN }"
)
_SIMPLY = {"a": True, "b": 3, "c": "ab", "d": 1, "e": b"\xa5", "f": bits("101")}
_OTHERWISE = {"a": False, "b": 4, "c": "ac", "d": 0, "e": b"\xa4", "f": bits("100")}
_BUILT = (
    "Load ::= SEQUENCE { s Inner DEFAULT { y 2 }, l SEQUENCE OF INTEGER (0..3) DEFAULT { 1, 2 }, c CHOICE { u INTEGER (0..3), w NULL } "
    "DEFAULT u : 2, z BOOLEAN } Inner ::= SEQUENCE { x INTEGER (0..3) DEFAULT 1, y INTEGER (0..3) }"
)
_DEEP = "11 10 " + "01 " * 65 + "00"


def _sets(by: str) -> tuple:
    """(how the set is named, what is said of it): as one, and part by part, where a component's own DEFAULT is said
    at once and that of a type within it, which PER has as one, at its end."""
    return (_whole(by), f", {by}"), (_parted(by), f", {by}, part by part")


def _canonical(by: str) -> tuple:
    """X.691 19.5, as one and part by part; and a set in order within what is part by part, which PER has as one."""
    return tuple(row for objects, said in _sets(by) for row in (
        Asked(f"a DEFAULT of each simple type{said}", objects, _SIMPLE,
              ({"z": True}, {**_SIMPLY, "z": True}, {**_OTHERWISE, "z": False},
               *({**_SIMPLY, name: _OTHERWISE[name], "z": True} for name in _SIMPLY),
               *({name: _SIMPLY[name], "z": False} for name in _SIMPLY)),
              ("000000 1", "100000 1 1", "100000 0 1", "010000 011 1", "010000 100 1", "000100 1 1", "000100 0 1", "110000 0 011 1")),
        Asked(f"a DEFAULT of each type with parts{said}", objects, _BUILT,
              ({"z": True}, {"s": {"y": 2}, "l": [1, 2], "c": ("u", 2), "z": True}, {"s": {"x": 1, "y": 2}, "z": True},
               {"s": {"x": 2, "y": 2}, "l": [2, 1], "c": ("w", NULL), "z": False}, {"s": {"y": 3}, "l": [], "c": ("u", 0), "z": True}),
              ("000 1", "100 0 10 1", "100 1 01 10 1", "100 0 11 1", "001 0 10 1", "001 0 11 1", "001 1 1")),
        Asked(f"a DEFAULT that is written, and a number beyond 64 bits behind it{said}", objects,
              "Load ::= SEQUENCE { a INTEGER (0..3) DEFAULT 2, z BOOLEAN, n Far } Far ::= SEQUENCE { m INTEGER (0..MAX) }",
              ({"z": True, "n": {"m": 5}}, {"a": 2, "z": True, "n": {"m": _LAST}}, {"a": 1, "z": False, "n": {"m": 0}}),
              (*(f"1 10 1 {filled} 00001001 00000001" + "0" * 64 for filled in ("", "0000")), "1 01 1 00000001 00000101",
               "0 1 00001001 00000001" + "0" * 64)),
        Asked(f"a DEFAULT that is written above more levels than there may be{said}", objects,
              "Load ::= SEQUENCE { a INTEGER (0..3) DEFAULT 2, z BOOLEAN, n Load OPTIONAL }",
              ({"z": True}, {"a": 2, "z": True, "n": {"z": False}}, {"a": 1, "z": True, "n": {"a": 3, "z": True}}),
              ("11 10 1 " + "01 1 " * 65 + "00 1", "11 10 1 " + "01 1 " * 62 + "00 1", "01 1 " * 65 + "00 1", "11 10 1 00 1")),
        Asked(f"a set in order beside a bit{said}", objects,
              "Load ::= SEQUENCE { z BOOLEAN, s SET OF INTEGER (0..255), t SET (SIZE (2..3)) OF Pair } "
              "Pair ::= SEQUENCE { x INTEGER (0..3) DEFAULT 1, y INTEGER (0..3) }",
              ({"z": True, "s": [], "t": [{"y": 1}, {"y": 0}]},
               {"z": False, "s": [3, 1, 2], "t": [{"x": 2, "y": 0}, {"y": 3}, {"x": 1, "y": 0}]},
               {"z": True, "s": [255, 0, 255, 0], "t": [{"x": 0, "y": 0}, {"x": 0, "y": 0}]}, {"z": True, "s": [5], "t": [{"y": 1}]})),
    ))  # fmt: skip


_AB = "A ::= INTEGER (0..7) B ::= INTEGER (0..7)"


def _back(by: str, more: str = "") -> str:
    """Objects by which an encoder reads back what it has written: a handle tells whether the component `o` is there
    (X.692 22.9), and no other place may show it."""
    return _in_parts(f"o a OPTIONAL-ENCODING shown, c b{more} STRUCTURED WITH line", (
        f"{_ONE_OF.partition(' which ')[0]} shown #OPTIONAL ::= {{ PRESENCE DETERMINED BY handle HANDLE \"kind\" }} "
        "line #SEQUENCE ::= { ENCODING-SPACE }")).replace("PER-BASIC-UNALIGNED", by)  # fmt: skip


def _in_order(by: str) -> tuple:
    """X.691 22.1, for what PER has as one: another order of the elements is no encoding."""
    objects, said, octet = _whole(by), f", {by}", "" if "UNALIGNED" in by else "0000000 "
    return (
        Asked(f"a set of numbers{said}", objects, "Load ::= SET OF INTEGER (0..255)", ([], [7], [3, 1, 2], [5, 5, 0], [255, 0, 255], [256]),
              ("00000010 00000001 00000010", "00000010 00000010 00000001", "00000010 00000010 00000010",
               "00000011 00000001 00000011 00000010", "00000011 00000001 00000010")),
        Asked(f"a set of numbers and a number beyond 64 bits behind one that is out of order{said}", objects, "Load ::= SET OF INTEGER",
              ([], [5, -5, 300, 0], [1 << 40, -1]),
              ("00000010 00000001 00000101 00000001 00000100", "00000010 00000001 00000101 00000001 00000110",
               "00000011 00000001 00000101 00000001 00000100 00001001 00000001" + "0" * 64,
               "00000011 00000001 00000100 00000001 00000101 00001001 00000001" + "0" * 64)),
        Asked(f"a set whose elements begin with a bit, before what PER aligns{said}", objects,
              "Load ::= SET OF CHOICE { a BOOLEAN, b OCTET STRING (SIZE (3)), c INTEGER (0..70000), d NULL }",
              ([], [("b", b"abc"), ("a", True), ("d", NULL), ("a", False)], [("a", True), ("b", b"\0\0\0"), ("a", True), ("b", b"\0\0\1")],
               [("c", 70000), ("c", 0), ("c", 256), ("a", False), ("c", 255)], [("d", NULL)] * 3, [("b", b"abc")] * 2 + [("a", True)])),
        Asked(f"a set of sets{said}", objects, "Load ::= SET OF SET OF INTEGER (0..7)",
              ([], [[]], [[3, 1], [0], [], [7, 7, 1]], [[1], [0]], [[1, 2], [2, 1], [1, 2]], [[7] * 9, [7] * 8]),
              ("00000010 00000001 001 00000001 000", "00000010 00000001 000 00000001 001", "00000001 00000010 001 000", "00000001 00000010 000 001")),
        Asked(f"a set of structures with what may be absent{said}", objects,
              "Load ::= SET OF SEQUENCE { o OCTET STRING OPTIONAL, x INTEGER (0..3) DEFAULT 1, y BOOLEAN }",
              ([], [{"y": True}, {"x": 1, "y": True}, {"o": b"", "y": False}, {"o": b"zz", "x": 0, "y": True}, {"x": 3, "y": False}],
               [{"o": bytes(200), "y": True}, {"o": bytes(199) + b"\1", "y": True}, {"y": False}])),
        Asked(f"a set of nulls{said}", objects, "Load ::= SET OF NULL", ([], [NULL], [NULL] * 5, [NULL] * 200), ("00000011", "10000000 10000000"),
              scratch=1 << 23),
        Asked(f"a set in blocks{said}", objects, "Load ::= SET OF INTEGER (0..1)",
              tuple([i % 3 % 2 for i in range(n)] for n in (127, 128, 16384, 16390)),
              ("11000001" + "0" * 8192 + "1" * 8192 + "00000000", "11000001" + "0" * 8191 + "1" * 8193 + "00000000",
               "11000001" + "0" * 8193 + "1" * 8190 + "01" + "00000000", "11000001" + "1" * 16384 + f"{octet}00000001 0"),
              scratch=1 << 23),
        Asked(f"a set of two or three{said}", objects, "Load ::= SET (SIZE (2..3)) OF IA5String (SIZE (0..3))",
              (["b", "a"], ["", "abc", "ab"], ["a"], ["a"] * 4, ["b", "a", "ab"])),
        Asked(f"a set within itself{said}", objects, "Load ::= SET OF Load",
              ([], [[]], [[], [[]]], [[[]], []], *([_within(3), _within(n)] for n in (62, 63, 64)), [_within(60), _within(63)]), scratch=1 << 20),
        Asked(f"a set of what contains an encoding{said}", objects, "Load ::= SET OF OCTET STRING (CONTAINING INTEGER (0..70000))",
              ([], [Contained(70000), Contained(0), Contained(300)], [Contained(5), Contained(5)], [Contained(70001)])),
        Asked(f"sets in order beside what an encoder reads back{said}", _back(by),
              f"Load ::= SEQUENCE {{ o A OPTIONAL, c B, s SET OF INTEGER (0..300), t SET OF SET OF INTEGER (0..1) }} {_AB}",
              tuple({"c": 5, **o, "s": s, "t": t} for o in ({}, {"o": 5}) for s in ([], [300, 1, 2], [5, 5, 0, 260])
                    for t in ([], [[1, 0], [], [0]], [[1], [0, 1], [1], [0, 0]]))),
        Asked(f"sets in order in the alternatives that an encoder reads back{said}", _back(by),
              f"Load ::= SEQUENCE {{ o A OPTIONAL, c B, u CHOICE {{ s SET OF INTEGER (0..300), n NULL }}, t SET OF CHOICE {{ s SET OF "
              f"INTEGER (0..1), n NULL }} }} {_AB}",
              tuple({"c": 5, **o, "u": u, "t": t} for o in ({}, {"o": 5}) for u in (("n", NULL), ("s", [300, 1, 2]), ("s", [5, 5, 0, 260]))
                    for t in ([], [("s", [1, 0]), ("n", NULL), ("s", [])], [("s", [1]), ("s", [0, 1]), ("n", NULL), ("s", [0, 0])]))),
        Asked(f"a set in order for the elements of a list{said}", dock(
            "load #Load ::= { USE #Other MAPPING FIELDS WITH In } #Other ::= #SET-OF { #SEQUENCE { v #INTEGER (0..255) } } "
            f"In #ENCODINGS ::= {by}", "load", f" COMPLETED BY {by}"), "Load ::= SET OF v INTEGER (0..255)",
            ([], [3, 1, 2], [255, 0, 255], [7], [256]), ("00000010 00000001 00000010", "00000010 00000010 00000001")),
        Asked(f"the same beside what an encoder reads back{said}", _back(by, ", s sets").replace("line #SEQUENCE", (
            "sets #S ::= { USE #Other MAPPING FIELDS WITH In } #Other ::= #SET-OF { #SEQUENCE { v #INTEGER (0..255) } } "
            f"In #ENCODINGS ::= {by} line #SEQUENCE")),
            f"Load ::= SEQUENCE {{ o A OPTIONAL, c B, s S }} S ::= SET OF v INTEGER (0..255) {_AB}",
            tuple({"c": 5, **o, "s": s} for o in ({}, {"o": 5}) for s in ([], [3, 1, 2], [255, 0, 255], [7]))),
        Asked(f"what contains a set in order{said}", objects,
              "Load ::= SEQUENCE { b BOOLEAN, c OCTET STRING (CONTAINING SET OF INTEGER (0..300)) }",
              ({"b": True, "c": Contained([])}, {"b": False, "c": Contained([300, 1, 2])}, {"b": True, "c": Contained([5, 5, 0, 260])})),
        Asked(f"the same in what an encoder reads back{said}", _back(by),
              f"Load ::= SEQUENCE {{ o A OPTIONAL, c B, k OCTET STRING (CONTAINING SET OF INTEGER (0..300)), "
              f"l BIT STRING (CONTAINING SEQUENCE {{ s SET OF BOOLEAN }}) }} {_AB}",
              tuple({"c": 5, **o, "k": Contained(k), "l": Contained({"s": l})} for o in ({}, {"o": 5})
                    for k in ([], [300, 1, 2], [5, 5, 0, 260]) for l in ([], [True, False, True]))),
    )  # fmt: skip


def _told(by: str) -> tuple:
    """X.691 19.5 says nothing of a component whose presence an object of the specification tells: PER has no bit for
    it, and its DEFAULT may be written."""
    return (
        Asked(f"a DEFAULT that a field tells, which PER says nothing of, {by}",
              _in_parts("v USE-SET OPTIONAL-ENCODING there {< p >}", _ASKED).replace("PER-BASIC-UNALIGNED", by),
              "Load ::= SEQUENCE { p BOOLEAN, v INTEGER (0..15) DEFAULT 7, w INTEGER (0..3) DEFAULT 2 }",
              tuple({"p": p, **v, **w} for p in (True, False) for v in ({}, {"v": 7}, {"v": 5}) for w in ({}, {"w": 2}, {"w": 1})),
              ("1 0111 0", "1 0111 1 10", "1 0111 1 01", "0 0", "0 1 10")),
    )  # fmt: skip


CANONICAL = tuple(
    row for by in OTHERS[1:] for make in (_canonical, _in_order, _told) for row in make(by)
)

#: What CANONICAL-PER has no encoding for on any rail of BCIR: a set in the order of its elements' encodings, where an
#: object of the specification has these (X.691 22.1). (What is said, the objects, the types.)
UNORDERED = tuple(
    ("orders the elements of a #SET-OF by their encodings", objects, types)
    for by in OTHERS[1:]
    for objects, types in (
        (_parted(by), "Load ::= SET OF BOOLEAN"),
        (_parted(by), "Load ::= SEQUENCE { a INTEGER (0..3), s SET OF SEQUENCE { n NULL } }"),
        (_in_parts("s { ENCODE STRUCTURE { USE-SET } WITH Dock }").replace("PER-BASIC-UNALIGNED", by),
         "Load ::= SEQUENCE { s SET OF INTEGER (0..3) }"),
        (_in_parts("s { ENCODE STRUCTURE { four } WITH Dock }", "four #INTEGER ::= { ENCODING { ENCODING-SPACE SIZE 4 } }")
         .replace("PER-BASIC-UNALIGNED", by), "Load ::= SEQUENCE { s SET OF INTEGER (0..3) }"),
    )
)  # fmt: skip

#: Each table by its name: those above, the same by each other set, and what is of the other sets alone.
EVERY = {
    **TABLES,
    **{name: table for by in OTHERS for name, table in UNDER[by].items()},
    "aligned": ALIGNED,
    "canonical": CANONICAL,
}


# --- beyond 64 bits ------------------------------------------------------------------------------------------------


class Far(NamedTuple):
    """`way` and what is asked that is a number of more than 64 bits, or more elements than a transform has room for, and
    what is next to that and has an answer of the oracle, None where there is nothing."""

    text: str
    types: str
    way: str
    beyond: object
    next_to: object


def _in_two(n: int, size: int) -> str:
    return format(n % (1 << size), f"0{size}b")


def _number_by(step: str = "") -> str:
    return number(
        "#INT", f"ENCODING-SPACE SIZE 72 {_by_steps('INT-TO-INT ' + step) if step else ''}"
    )


_TWENTY = onto(
    "#OCTETS (SIZE (0..20))",
    _by_steps("BITS-TO-COMPOSITE-BITS UNIT 8", "COMPOSITE-BITS-TO-OCTETS"),
    f"alone #OCTETS ::= {{ REPETITION-ENCODING {{ {_TO_OUTER} }} }}",
    encoded="alone",
)
_FAR_ON = onto("#INT (5..MAX)", "ORDERED VALUES", _WIDE, encoded="alone")
_BEHIND = onto("#INT (0..MAX)", "ORDERED VALUES", _WIDE, encoded="alone")
_TWO_RANGES = "Load ::= CHOICE { a INTEGER (0..9223372036854775806), b INTEGER (-5..MAX) }"
_BY_BITS = after(
    "#INT",
    f"ENCODING {{ ENCODING-SPACE {_VARIES} {_USED} DECODER-{_by_steps('BITS-TO-INT AS positive-int')} }}",
    "#BITS (SIZE (64))",
)

#: A number in twenty characters, and octets each of which is a character of three bits.
_DECIMAL = onto("#CHARS (SIZE (20))", _by_steps("INT-TO-CHARS SIZE 20 PADDING zeros"))
_AS_TEXT = onto(
    "#CHARS",
    _by_steps(
        "OCTETS-TO-COMPOSITE-BITS",
        "BITS-TO-CHAR AS mapped BITS-LIST { '00'H, '1B'H, '24'H } CHAR-LIST { \"0\", \"1\", \"9\" }",
        "COMPOSITE-CHAR-TO-CHARS",
    ),
    _SIXES,
    encoded="six",
)


def _in_text(number: int) -> str:
    """A number of twenty characters as PER writes it, behind the number of its octets."""
    return format(int.from_bytes(b"\x14" + b"%020d" % number, "big"), "0168b")


FAR = (
    Far(_number_by("increment:1"), "", "e", _LAST, _LAST - 1),
    Far(_number_by("decrement:1"), "", "e", -_LAST - 1, -_LAST),
    Far(_number_by("multiply:2"), "", "e", 1 << 62, (1 << 62) - 1),
    Far(_number_by("multiply:2"), "", "e", -(1 << 62) - 1, -(1 << 62)),
    Far(_number_by("negate:value"), "", "e", -_LAST - 1, -_LAST),
    Far(_number_by("decrement:1"), "", "d", _in_two(_LAST, 72), _in_two(_LAST - 1, 72)),
    Far(_number_by("increment:1"), "", "d", _in_two(-_LAST - 1, 72), _in_two(-_LAST, 72)),
    Far(_number_by("decrement:9223372036854775808"), "", "d", _in_two(0, 72), _in_two(-1, 72)),
    Far(_number_by("divide:2"), "", "d", _in_two(1 << 62, 72), _in_two((1 << 62) - 1, 72)),
    Far(_number_by("divide:2"), "", "d", _in_two(-(1 << 62) - 1, 72), _in_two(-(1 << 62), 72)),
    Far(_number_by("negate:value"), "", "d", _in_two(-_LAST - 1, 72), _in_two(-_LAST, 72)),
    Far(_number_by(), "", "d", _in_two(_LAST + 1, 72), _in_two(_LAST, 72)),
    Far(_number_by(), "", "d", _in_two(-_LAST - 2, 72), _in_two(-_LAST - 1, 72)),
    Far(number("#INT (MIN..0)", "ENCODING-SPACE SIZE 72"), "", "d", _in_two(-_LAST - 2, 72), _in_two(-_LAST - 1, 72)),
    Far(number("#INT (0..MAX)", "ENCODING-SPACE SIZE 72"), "", "d", _in_two(_LAST + 1, 72), _in_two(_LAST, 72)),
    Far(number("#INT", "ENCODING-SPACE SIZE 64 ENCODING positive-int"), "", "d", _in_two(_LAST + 1, 64), _in_two(_LAST, 64)),
    Far(number("#INT", "ENCODING-SPACE SIZE 64 ENCODING reverse-positive-int"), "", "d", _in_two(_LAST + 1, 64)[::-1], _in_two(_LAST, 64)[::-1]),
    Far(onto("#BITS (SIZE (64))", _by_steps("INT-TO-BITS AS positive-int SIZE 64")), "Load ::= INTEGER (0..MAX)", "d",
        _in_two(_LAST + 1, 64), _in_two(_LAST, 64)),
    Far(_TWENTY, "Load ::= BIT STRING", "e", BitString(bytes(9), 0), BitString(bytes(range(1, 9)), 0)),
    Far(_TWENTY, "Load ::= BIT STRING", "d", _in_two(5, 72), _in_two(5, 64)),
    Far(_DECIMAL, "Load ::= INTEGER", "d", _in_text(_LAST + 1), _in_text(_LAST)),
    Far(_DECIMAL, "Load ::= INTEGER", "d", _in_text(-_LAST - 2), _in_text(-_LAST - 1)),
    Far(_DECIMAL, "Load ::= INTEGER", "d", _in_text(10 * _LAST), _in_text(_LAST - 7)),
    Far(_AS_TEXT, "Load ::= OCTET STRING", "e", b"\x1b" * 65, b"\x1b" * 64),
    Far(_AS_TEXT, "Load ::= OCTET STRING", "d", "100" * 65, "100" * 64),
    Far(_BY_BITS, "", "d", _in_two(1 << 63 | 4, 64) + "0101", _in_two(4, 64) + "0101"),
    Far(_BY_BITS.replace("SIZE (64)", "SIZE (72)"), "", "d", _in_two(4, 72) + "0101", None),
    Far(_BY_BITS.replace("SIZE (64)", "SIZE (260)"), "", "d", "0100" + "0" * 256 + "0101", None),
    Far(_FAR_ON, "Load ::= INTEGER (0..MAX)", "e", _LAST - 4, _LAST - 5),
    Far(_FAR_ON, "Load ::= INTEGER (0..MAX)", "d", _in_two(_LAST + 1, 80), _in_two(_LAST, 80)),
    Far(_BEHIND, _TWO_RANGES, "e", ("b", -4), ("b", -5)),
    Far(_BEHIND, _TWO_RANGES.replace("-5", str(-_LAST - 1)), "e", ("b", _LAST), ("b", -_LAST - 1)),
    Far(_BEHIND, _TWO_RANGES, "d", _in_two(_LAST + 1, 80), _in_two(_LAST, 80)),
)  # fmt: skip
