"""X.692 (02/2021) clauses 13 and 17 to 25, value by value: the bits that a specification fixes.

A row has the clause that decides it, the body of an encoding definition module, and what comes of the values of its
structure `#Load` with its set `Dock`:

* `bits`: a value, the bits up to the last one that an object asks for, and what a decoder gives where that is more than
  the value (the fields that nobody gives). The bits are worked out by hand from the clause, never by the rail. What
  #OUTER adds to them without an object of its own, zeros up to a whole octet, is left out;
* `unwritten`: values that no encoding exists for, with a part of the refusal;
* `unread`: bits that are no encoding, with a part of the refusal;
* `read`: bits that no encoder writes and that a decoder takes, with their value.

`UNPLANNED` has what is wrong before any value is given. Every module, name and value here is our own."""

from __future__ import annotations

from typing import NamedTuple

from bcir.asn1.codec import NULL
from bcir.asn1.ecn_codec import MISSING
from bcir.asn1.schema import Contained, Later
from bcir.asn1.values import BitString


class Coded(NamedTuple):
    clause: str
    text: str
    bits: tuple = ()
    unwritten: tuple = ()
    unread: tuple = ()
    read: tuple = ()
    #: The types of an ASN.1 module with automatic tags, whose type Load then generates #Load.
    types: str = ""


class Unplanned(NamedTuple):
    clause: str
    text: str
    refused: str
    types: str = ""


def dock(text: str, objects: str, more: str = " COMPLETED BY PER-BASIC-UNALIGNED") -> str:
    """Definitions with the set `Dock`. What it lacks, the simple classes above all, comes from a built-in set: a
    #CONCATENATION has its components one behind another, a #BOOL is one bit, an #INT of both bounds has as many as they
    need (18.2.5)."""
    return f"{text} Dock #ENCODINGS ::= {{ {objects} }}{more}"


def plain(structure: str, more: str = " COMPLETED BY PER-BASIC-UNALIGNED") -> str:
    """A structure that a built-in set has all of."""
    return dock(f"#Load ::= {structure} none #NUL ::= {{ ENCODING-SPACE }}", "none", more)


def one(cls: str, syntax: str, more: str = "") -> str:
    """An object of defined syntax for the class of #Load itself."""
    return dock(f"#Load ::= {cls} {more} load #Load ::= {{ {syntax} }}", "load")


def number(cls: str, syntax: str, more: str = "") -> str:
    return one(cls, f"ENCODING {{ {syntax} }}", more)


def after(cls: str, syntax: str, first: str = "#INT (0..7)", more: str = "") -> str:
    """An element behind a field `n`, that its object may refer to by `r`."""
    return dock(
        f"#Load ::= #CONCATENATION {{ n {first}, v #Item }} #Item ::= {cls} {more} "
        f"item {{< REFERENCE:r >}} #Item ::= {{ {syntax} }} "
        f"load #Load ::= {{ ENCODE STRUCTURE {{ v item {{< n >}} }} WITH PER-BASIC-UNALIGNED }}",
        "load",
    )


_BYTE = "ENCODING-SPACE SIZE 8"
_VARIES = "SIZE variable-with-determinant"
_FREE = "UNUSED BITS DETERMINED BY not-needed"
_AS = "MULTIPLE OF repetitions"
#: As many units as an encoder likes, of which ours takes the fewest, with the value at their beginning.
_MOST = "SIZE encoder-option-with-determinant MULTIPLE OF nibble USING r"
_LEFT = f"VALUE-PADDING JUSTIFIED left:0 {_FREE}"
#: The two ways to say that nothing tells how many units there are, and a boolean of one bit or of two.
_WHOLE = (
    f"{_VARIES} MULTIPLE OF {{}} DETERMINED BY not-needed",
    "SIZE self-delimiting-values MULTIPLE OF {}",
)
_ONE_OR_TWO = "#Two ::= #BOOL two #Two ::= { ENCODING-SPACE SIZE self-delimiting-values FALSE-PATTERN bits:'01'B } "

_TWO = "two #BOOLEAN ::= { ENCODING-SPACE SIZE 2 TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'01'B }"
_CANONICAL = " COMPLETED BY PER-CANONICAL-UNALIGNED"
_NOTHING = "nil #NULL ::= { ENCODING-SPACE SIZE 0 }"
_LINE = "line #CONCATENATION ::= { ENCODING-SPACE } "
_ROW = "line #SEQUENCE ::= { ENCODING-SPACE } "
_T3 = "t #TAG ::= { ENCODING-SPACE SIZE 3 } "
_PAIR = f"TRUE-PATTERN bits:'1'B FALSE-PATTERN bits:'10'B VALUE-PADDING JUSTIFIED left:0 {_FREE}"
_SAID = "there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY field-to-be-used USING r } "


def by_table(*pairs: tuple[int, int]) -> str:
    """An integer from 2 to 5 for which others stand, in as many bits as the greatest of these needs."""
    table = ", ".join(f"{{ source {{ {one} }}, result {other} }}" for one, other in pairs)
    return number("#INT (2..5)", "IF bounded-without-negatives ENCODING-SPACE SIZE fixed-to-max TRANSFORMS { { INT-TO-INT "
                                 f"mapping:{{ {table} }} }} }} ENCODING positive-int")  # fmt: skip


SCALARS = (
    # 23.3: a boolean
    Coded("23.3.1.2", one("#BOOL", "ENCODING-SPACE"), ((True, "1"), (False, "0"))),
    Coded("23.3.2.5", one("#BOOLEAN", "ENCODING-SPACE TRUE-PATTERN bits:'10'B"), ((True, "10"), (False, "0")),
          unread=(("", "neither TRUE nor FALSE"), ("11", "neither TRUE nor FALSE"))),
    Coded("23.3.3.1", one("#BOOL", f"{_BYTE} TRUE-PATTERN octets:'FF'H FALSE-PATTERN octets:'00'H"),
          ((True, "11111111"), (False, "00000000")), ((1, "a boolean is needed"),),
          (("11111110", "neither TRUE nor FALSE"), ("1111111", "its space of 8 bits is longer than the encoding"))),
    # an encoder may take more units than the fewest, so it does where #OUTER would add bits that a decoder has for some of
    Coded("23.3.3.3", one("#BOOL", f"ENCODING-SPACE SIZE encoder-option-with-determinant DETERMINED BY container USING OUTER VALUE-PADDING "
                                   f"JUSTIFIED right:0 PRE-PADDING one {_FREE}"),
          ((True, "11111111"), (False, "11111110")), read=(("00000001", True), ("00000000", False))),
    Coded("22.8.3.4", one("#BOOL", f"{_BYTE} TRUE-PATTERN bits:'11'B FALSE-PATTERN bits:'00'B VALUE-PADDING "
                                   f"JUSTIFIED left:3 PRE-PADDING pattern PATTERN bits:'10'B {_FREE}"),
          ((True, "101 11 000"), (False, "101 00 000"))),
    Coded("22.8.3.4", one("#BOOL", f"{_BYTE} TRUE-PATTERN bits:'11'B FALSE-PATTERN bits:'00'B VALUE-PADDING "
                                   f"JUSTIFIED right:1 POST-PADDING one {_FREE}"),
          ((True, "00000 11 1"), (False, "00000 00 1"))),
    Coded("22.8.3.3", one("#BOOL", f"{_BYTE} VALUE-PADDING PRE-PADDING one {_FREE}"),
          ((True, "1111111 1"), (False, "1111111 0"))),
    # 23.3.2.7: an encoder that may take more units has nothing to say of them here, and so nobody writes them
    Coded("23.3.2.7", after("#BOOL", "ENCODING-SPACE SIZE encoder-option-with-determinant USING r"),
          (({"n": 1, "v": True}, "001 1"), ({"n": 1, "v": False}, "001 0")),
          unread=(("010 10 000", "are neither TRUE nor FALSE"), ("010 01 000", "are neither TRUE nor FALSE"))),
    Coded("23.3.2.4", after("#BOOL", f"ENCODING-SPACE {_VARIES} USING r TRUE-PATTERN any-of-length:3 "
                                     "FALSE-PATTERN any-of-length:2"),
          (({"v": True}, "011 000", {"n": 3, "v": True}), ({"v": False}, "010 00", {"n": 2, "v": False})),
          (({"n": 2, "v": True}, "the value given is 2, and what it tells is 3"),),
          (("001 0", "neither TRUE nor FALSE"), ("100 0000", "neither TRUE nor FALSE"))),
    Coded("21.10.9", one("#BOOL", "ENCODING-SPACE SIZE 3 TRUE-PATTERN bits:'101'B FALSE-PATTERN different:any"),
          ((True, "101"), (False, "010"))),
    # a space that the end of the encoding ends is no larger than the value needs, and what #OUTER adds stands behind it
    Coded("25.2.3", dock(f"#Load ::= #BOOL load #BOOL ::= {{ ENCODING-SPACE {_VARIES} DETERMINED BY container USING OUTER {_PAIR} }} "
                         "outer #OUTER ::= { PADDING MULTIPLE OF bit }", "load | outer"), ((True, "1"), (False, "10")),
          unread=(("11", "neither TRUE nor FALSE"), ("100", "neither TRUE nor FALSE"))),
    Coded("23.3.2.6", one("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY container USING OUTER {_PAIR}"),
          unwritten=((True, "its bits can be TRUE and FALSE"), (False, "its bits can be TRUE and FALSE")),
          unread=(("10000000", "its bits can be TRUE and FALSE"),)),
    # 23.6, 23.7: an integer, by the first conditional encoding that its bounds let be used
    Coded("23.7.3.3", number("#INT (0..255)", "ENCODING-SPACE SIZE 4 ENCODING positive-int"),
          ((0, "0000"), (5, "0101"), (15, "1111")),
          ((16, "5 bits do not fit into its space of 4"), (-1, "outside the bounds of its class"),
           (True, "an integer is needed"), ("5", "an integer is needed")),
          (("101", "longer than the encoding"),)),
    Coded("23.7.3.3", number("#INT", "ENCODING-SPACE SIZE 4"),
          ((0, "0000"), (7, "0111"), (-1, "1111"), (-8, "1000")), ((8, "do not fit"), (-9, "do not fit"))),
    Coded("23.7.3.3", number("#INT", "ENCODING-SPACE SIZE 4 ENCODING reverse-positive-int"),
          ((1, "1000"), (3, "1100"), (8, "0001")), ((-1, "is negative"),)),
    Coded("23.7.3.3", number("#INT", "ENCODING-SPACE SIZE 4 ENCODING reverse-twos-complement"),
          ((1, "1000"), (-2, "0111"), (-8, "0001"))),
    Coded("21.2.8", number("#INT (0..300)", "IF bounded-without-negatives ENCODING-SPACE SIZE fixed-to-max "
                                            "MULTIPLE OF octet ENCODING positive-int"),
          ((5, "00000000 00000101"), (300, "00000001 00101100")), ((301, "outside the bounds"),),
          (("00000001 00101101", "outside the bounds"),)),
    Coded("21.2.8", number("#INT (-3..4)", "IF bounded-with-negatives ENCODING-SPACE SIZE fixed-to-max"),
          ((-3, "1101"), (4, "0100"))),
    Coded("24.3.1", number("#INT (20..300)", "IF bounded-without-negatives ENCODING-SPACE SIZE fixed-to-max TRANSFORMS "
                           "{ { INT-TO-INT subtract:lower-bound }, { INT-TO-INT divide:4 } } ENCODING positive-int"),
          ((20, "0000000"), (24, "0000001"), (300, "1000110")), ((22, "does not come back"),),
          (("1000111", "outside the bounds"),)),
    # behind a mapping, those of the numbers within the bounds of the class
    Coded("21.2.8", by_table((1, 1000), (2, 100), (3, 1), (4, 0), (5, 60), (6, 2000)),
          ((2, "1100100"), (3, "0000001"), (5, "0111100"))),
    Coded("21.2.8", by_table((1, 1000), (2, 60), (5, 100), (6, 2000)), ((2, "0111100"), (5, "1100100")),
          ((3, "is in no source of the mapping"),)),
    Coded("23.7.2.2", one("#INT (100..115)", "ENCODINGS { { IF test-lower-bound greater-than-or-equal-to 200 "
                          "ENCODING-SPACE SIZE 1 ENCODING positive-int }, { IF-ALL { test-lower-bound, test-range, "
                          "bounded-without-negatives } { equal-to, less-than } { 100, 16 } ENCODING-SPACE SIZE 4 "
                          "TRANSFORMS { { INT-TO-INT subtract:lower-bound } } ENCODING positive-int }, { ELSE "
                          "ENCODING-SPACE SIZE 32 } }"),
          ((100, "0000"), (115, "1111"))),
    Coded("22.4.3.3", after("#INT", f"ENCODING {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r }}"),
          (({"v": 0}, "001 00000000", {"n": 1, "v": 0}), ({"v": 300}, "010 00000001 00101100", {"n": 2, "v": 300}),
           ({"n": 1, "v": -128}, "001 10000000")),
          (({"n": 2, "v": 0}, "the value given is 2, and what it tells is 1"),
           ({"v": 1 << 60}, "8 outside the constrained range 0..7")),
          (("010 00000000 00000001", "its space has 2 units, where 1 hold its value"),
           ("000", "a number stands in no bits"), ("011 00000001 000000", "longer than the encoding"))),
    Coded("22.4.3.3", after("#INT", f"ENCODING {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r "
                                    "ENCODER-TRANSFORMS { { INT-TO-INT decrement:1 } } }", "#INT (0..1)"),
          (({"v": 7}, "0 00000111", {"n": 0, "v": 7}), ({"v": 300}, "1 00000001 00101100", {"n": 1, "v": 300})),
          (({"v": 1 << 20}, "2 outside the constrained range 0..1"),)),
    Coded("22.4.3.5", after("#INT", f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING r "
                                    "DECODER-TRANSFORMS { { INT-TO-INT multiply:4 } } ENCODING positive-int }"),
          (({"n": 1, "v": 9}, "001 1001"), ({"n": 2, "v": 200}, "010 11001000")),
          (({"n": 2, "v": 9}, "what tells it says 8, and it is 4"), ({"v": 9}, "no value is given for it")),
          (("010 00001001", "its space has 8 units, where 4 hold"),)),
    Coded("22.4.3.4", after("#INT", "ENCODING { ENCODING-SPACE SIZE encoder-option-with-determinant MULTIPLE OF octet "
                                    "USING r ENCODING positive-int }"),
          (({"v": 7}, "001 00000111", {"n": 1, "v": 7}),), unread=(("000", "a number stands in no bits"),)),
    # a number has one bit at least, zero too, which the table of 23.7.3.4 by itself has in none
    Coded("23.7.3.8", number("#INT (0..0)", "IF bounded-without-negatives ENCODING-SPACE SIZE fixed-to-max ENCODING positive-int"),
          ((0, "0"),), unread=(("10000000", "outside the bounds"),)),
    Coded("23.7.3.9", after("#INT (0..255)", f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }}"),
          (({"v": 0}, "001 0", {"n": 1, "v": 0}), ({"v": 1}, "001 1", {"n": 1, "v": 1})),
          unread=(("000 00000", "a number stands in no bits"),)),
    Coded("23.7.3.7", number("#INT (0..255)", f"{_BYTE} ENCODING positive-int VALUE-PADDING JUSTIFIED right:2 "
                                              f"POST-PADDING one {_FREE}"),
          ((5, "000101 11"), (63, "111111 11")), ((64, "9 bits do not fit into its space of 8"),)),
    Coded("23.7.3.7", number("#INT (0..255)", f"{_BYTE} ENCODING positive-int VALUE-PADDING JUSTIFIED left:3 {_FREE}"),
          ((5, "000 00101"),)),
    Coded("22.12.3", number("#INT (0..65535)", "ENCODING-SPACE SIZE 1 MULTIPLE OF word16 ENCODING positive-int "
                                               "BIT-REVERSAL reverse-half-units"), ((0x1234, "0011 0100 0001 0010"),)),
    Coded("22.12.3", number("#INT (0..65535)", "ENCODING-SPACE SIZE 2 MULTIPLE OF octet ENCODING positive-int "
                                               "BIT-REVERSAL reverse-bits-in-units"), ((0x1234, "0100 1000 0010 1100"),)),
    Coded("22.12.3", number("#INT (0..65535)", "ENCODING-SPACE SIZE 2 MULTIPLE OF octet ENCODING positive-int "
                                               "BIT-REVERSAL reverse-bits-in-half-units"),
          ((0x1234, "1000 0100 1100 0010"),)),
    # 23.8, 23.12: a null and a pad
    Coded("21.14.5", number("#INT (0..65535)", "ENCODING-SPACE SIZE 2 MULTIPLE OF octet ENCODING positive-int BIT-REVERSAL no-reversal"),
          ((0x1234, "0001 0010 0011 0100"),)),
    Coded("23.8.3.1", one("#NUL", "ENCODING-SPACE NULL-PATTERN bits:'101'B"), ((NULL, "101"),),
          ((0, "it has no value but"),)),
    Coded("23.8.4.2", dock("#Load ::= #CONCATENATION { z #NUL, b #BOOL } z #NUL ::= { ENCODING-SPACE NULL-PATTERN "
                           "bits:'101'B }", "z"), (({"b": True}, "101 1", {"z": NULL, "b": True}),)),
    Coded("23.12.3.2", dock("#Load ::= #CONCATENATION { p #PAD, b #BOOL } p #PAD ::= { ENCODING-SPACE SIZE 5 "
                            "PAD-PATTERN bits:'110'B }", "p"), (({"b": True}, "11011 1"),)),
    Coded("23.12.3.2", dock("#Load ::= #CONCATENATION { p #PAD, b #BOOL } p #PAD ::= { ENCODING-SPACE SIZE 2 "
                            "PAD-PATTERN bits:'0111'B }", "p"), (({"b": True}, "01 1"),)),
    Coded("23.12.3.3", dock("#Load ::= #CONCATENATION { p #PAD, b #BOOL } p #PAD ::= { ENCODING-SPACE SIZE "
                            "fixed-to-max MULTIPLE OF nibble PAD-PATTERN bits:'01111'B }", "p"),
          (({"b": True}, "01111011 1"),)),
    # 23.15: a tag
    Coded("23.15.3.2", dock("#Load ::= [#TAG(5)] #INT (0..3) t #TAG ::= { ENCODING-SPACE SIZE 4 }", "t"),
          ((2, "0101 10"),), unread=(("0100 10", "the tag 4 stands where 5 is"),)),
    Coded("23.15.3.2", dock("#Load ::= [#TAG(0)] #INT (0..3) t #TAG ::= { ENCODING-SPACE SIZE 1 }", "t"),
          ((2, "0 10"),)),
    # a space that varies has room for what is set aside, and what is told of its unused bits has to be right
    Coded("22.8.3.5", after("#INT (0..255)", f"ENCODING {{ {_BYTE} ENCODING positive-int VALUE-PADDING JUSTIFIED left:3 "
                                             "UNUSED BITS USING r }"),
          (({"v": 5}, "011 000 00101", {"n": 3, "v": 5}),), (({"n": 2, "v": 5}, "the value given is 2, and what it tells is 3"),),
          (("010 000 00101", "2 bits are unused, where JUSTIFIED sets 3 aside"), ("100 000 00101", "4 bits are unused, where JUSTIFIED "
                  "leaves 3"))),
    Coded("22.8.3.5", after("#BOOL", f"{_BYTE} VALUE-PADDING JUSTIFIED left:3 POST-PADDING one UNUSED BITS USING r"),
          (({"v": True}, "111 000 1 1111", {"n": 7, "v": True}), ({"v": False}, "111 000 0 1111", {"n": 7, "v": False})),
          unread=(("110 000 1 1111", "neither TRUE nor FALSE"),)),
    Coded("22.8.2.1", one("#BOOL", f"{_BYTE} TRUE-PATTERN bits:'10101'B FALSE-PATTERN bits:'0'B VALUE-PADDING JUSTIFIED left:3 {_FREE}"),
          ((True, "000 10101"), (False, "000 0 0000"))),
    Coded("22.4.3.7", one("#BOOL", f"ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF nibble VALUE-PADDING JUSTIFIED left:0 "
                                   f"POST-PADDING one {_FREE}"),
          ((True, "1111"), (False, "0111")), unread=(("111", "neither TRUE nor FALSE"),)),
    Coded("22.4.3.3", after("#BOOL", f"ENCODING-SPACE {_VARIES} MULTIPLE OF nibble USING r VALUE-PADDING JUSTIFIED left:0 {_FREE}"),
          (({"v": True}, "001 1000", {"n": 1, "v": True}),), unread=(("010 10000000", "neither TRUE nor FALSE"),)),
    Coded("22.4.3.4", after("#NUL", f"ENCODING-SPACE {_MOST} NULL-PATTERN bits:'1'B {_LEFT}"),
          (({"v": NULL}, "001 1000", {"n": 1, "v": NULL}),), read=(("010 10000000", {"n": 2, "v": NULL}),)),
    Coded("22.4.3.4", after("#BOOL", f"ENCODING-SPACE {_MOST} {_LEFT}"),
          (({"v": True}, "001 1000", {"n": 1, "v": True}),), (({"n": 2, "v": True}, "the value given is 2, and what it tells is 1"),),
          read=(("010 10000000", {"n": 2, "v": True}),)),
    Coded("22.4.3.6", one("#BOOL", f"ENCODING-SPACE {_VARIES} MULTIPLE OF nibble DETERMINED BY container USING OUTER VALUE-PADDING "
                                   f"JUSTIFIED left:0 {_FREE}"), ((True, "1000"), (False, "0000"))),
    Coded("22.4.3.7", one("#NUL", "ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF nibble NULL-PATTERN bits:'10101'B "
                                  f"VALUE-PADDING JUSTIFIED left:1 PRE-PADDING one {_FREE}"), ((NULL, "1 10101 00"),),
          unread=(("1101010", "its space of 8 bits is longer than the encoding"),)),
    Coded("22.4.3.3", after("#NUL", f"ENCODING-SPACE {_VARIES} USING r NULL-PATTERN bits:'101'B"),
          (({"v": NULL}, "011 101", {"n": 3, "v": NULL}),),
          unread=(("010 10", "its space of 2 bits does not hold its pattern"), ("100 1010", "its space has 4 units, where 3 hold"))),
    Coded("23.8.3.2", one("#NUL", f"{_BYTE} NULL-PATTERN bits:''B VALUE-PADDING JUSTIFIED left:0 POST-PADDING one {_FREE}"),
          ((NULL, "11111111"),)),
    Coded("23.12.3.3", after("#PAD", f"ENCODING-SPACE {_VARIES} USING r PAD-PATTERN bits:'101'B"), (({}, "011 101", {"n": 3}),),
          unread=(("010 10", "its space of 2 bits does not hold its pattern"),)),
    Coded("22.4.3.6", one("#NUL", f"ENCODING-SPACE {_VARIES} DETERMINED BY container USING OUTER NULL-PATTERN bits:'101'B"),
          ((NULL, "101"),), unread=(("10100000 000", "its space has 11 units, where 3 hold its value"),)),
    # 22.4.4.3: the end of the encoding stands at the end of a unit, but for what #OUTER adds
    Coded("22.4.4.3", number("#INT (0..255)", f"ENCODING-SPACE {_VARIES} MULTIPLE OF word16 DETERMINED BY container USING OUTER ENCODING positive-int"),
          ((5, "00000000 00000101"),), unread=(("00000000 00000101 00000000", "its container ends within a unit of its space"),)),
    # 21.1.1, 21.9.1, 21.10.1: what the words for a unit, a padding and a pattern stand for
    *(Coded("21.1.1", number("#INT (0..1)", f"ENCODING-SPACE SIZE 1 MULTIPLE OF {unit} ENCODING positive-int"),
            ((1, "0" * (size - 1) + "1"),))
      for unit, size in (("bit", 1), ("nibble", 4), ("octet", 8), ("word16", 16), ("dword32", 32), ("5", 5))),
    *(Coded("21.10.1", one("#NUL", f"ENCODING-SPACE NULL-PATTERN {text}"), ((NULL, bits),))
      for text, bits in (("bits:'101'B", "101"), ("bits:'A5'H", "10100101"), ("octets:'A5C'H", "1010010111000000"),
                         ("octets:'101'B", "10100000"), ('char8:"aB"', "0110000101000010"), ('char16:"\u00e9"', "0000000011101001"),
                         ('char32:"\U0001f600"', "00000000000000011111011000000000"), ("any-of-length:3", "000"))),
    Coded("21.10.1", one("#NUL", "ENCODING-SPACE SIZE 16 NULL-PATTERN octets:'A5C'H"), ((NULL, "10100101 11000000"),)),
    # 21.10.7, 21.10.9: a pattern of any bits, and one that differs from it
    Coded("21.10.9", one("#BOOL", "ENCODING-SPACE SIZE 6 VALUE-PADDING JUSTIFIED left:2 PRE-PADDING pattern PATTERN different:any "
                                  f"POST-PADDING pattern PATTERN any-of-length:2 {_FREE}"), ((True, "11 1 000"),)),
    *(Coded("21.9.1", dock(f"#Load ::= #CONCATENATION {{ a #BOOL, v #Item }} #Item ::= #BOOL #One ::= #BOOL one #One ::= {{ "
                           f"ENCODING-SPACE }} item #Item ::= {{ ALIGNED TO nibble PADDING {how} ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED "
                           f"right:3 PRE-PADDING {how} POST-PADDING {how} {_FREE} }} {_LINE} outer #OUTER ::= {{ PADDING MULTIPLE OF 16 POST-PADDING "
                           f"{how} }}", "item | line | outer"), (({"a": False, "v": True}, f"0{fill[:3]} {fill}1{fill[:3]} {fill}"),))
      for how, fill in (("zero", "0000"), ("one", "1111"), ("pattern PATTERN bits:'10'B", "1010"), ("pattern PATTERN bits:'100'B", "1001"),
                        ("encoder-option", "0000"))),
)  # fmt: skip


#: Rows of one component behind others, with the objects for each written out.
def row(components: str, text: str, objects: str = "", encoded: str = "") -> str:
    """A #CONCATENATION, and what the text of an ENCODE STRUCTURE has for its components."""
    objects = f"{objects} | line" if objects else "line"
    return dock(
        f"#Load ::= #CONCATENATION {{ {components} }} {text} line #CONCATENATION ::= {{ ENCODING-SPACE }} "
        f"Rest #ENCODINGS ::= {{ {objects} }} COMPLETED BY PER-BASIC-UNALIGNED "
        f"load #Load ::= {{ ENCODE STRUCTURE {{ {encoded} }} WITH Rest }}",
        "load",
    )


#: An element of its own class behind others.
_FOUR = "ENCODING-SPACE SIZE 4 ENCODING positive-int"


def item(syntax: str, cls: str = "#INT (0..9)", by: str = "") -> str:
    """The class #Item and its object, with a REFERENCE if one is named."""
    return (
        f"#Item ::= {cls} item {f'{{< REFERENCE:{by} >}} ' if by else ''}#Item ::= {{ {syntax} }}"
    )


def built(cls: str, parts: str, syntax: str, rest: str = "PER-BASIC-UNALIGNED") -> str:
    """The class #Item, which is a constructor, and its object, which has a REFERENCE for that of the constructor."""
    return (
        f"#Item ::= {cls} {{ {parts} }} how {{< REFERENCE:r >}} {cls} ::= {{ {syntax} }} item {{< REFERENCE:r >}} "
        f"#Item ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH how {{< r >}} }} WITH {rest} }}"
    )


def pointed(syntax: str, by: str = "r") -> str:
    return item(f"ENCODING {{ {syntax} {_FOUR} }}", by=by)


#: The bounds of integers and the sizes of lists that the conditions of 21.11 and 21.13 are asked of.
INTEGERS = "|(MIN..9)|(-3..MAX)|(-3..9)|(0..MAX)|(0..9)|(4..9)".split("|")
SIZES = "|(0..MAX)|(0..3)|(2..MAX)|(2..3)|(3)|(0)".split("|")
#: Each condition, with those that it holds for. A bound that is not there passes no test.
CONDITIONS = (
    ("21.11.4", "unbounded-or-no-lower-bound", INTEGERS, "|(MIN..9)"),
    ("21.11.4", "semi-bounded-with-negatives", INTEGERS, "(-3..MAX)"),
    ("21.11.4", "bounded-with-negatives", INTEGERS, "(-3..9)"),
    ("21.11.4", "semi-bounded-without-negatives", INTEGERS, "(0..MAX)"),
    ("21.11.4", "bounded-without-negatives", INTEGERS, "(0..9)|(4..9)"),
    ("21.12.4", "test-lower-bound equal-to 0", INTEGERS, "(0..MAX)|(0..9)"),
    ("21.12.4", "test-lower-bound not-equal-to 0", INTEGERS, "(-3..MAX)|(-3..9)|(4..9)"),
    ("21.12.4", "test-lower-bound greater-than 0", INTEGERS, "(4..9)"),
    ("21.12.4", "test-lower-bound less-than 0", INTEGERS, "(-3..MAX)|(-3..9)"),
    ("21.12.4", "test-lower-bound greater-than-or-equal-to 0", INTEGERS, "(0..MAX)|(0..9)|(4..9)"),
    (
        "21.12.4",
        "test-lower-bound less-than-or-equal-to 0",
        INTEGERS,
        "(-3..MAX)|(-3..9)|(0..MAX)|(0..9)",
    ),
    ("21.11.5", "test-upper-bound equal-to 9", INTEGERS, "(MIN..9)|(-3..9)|(0..9)|(4..9)"),
    ("21.11.5", "test-upper-bound not-equal-to 8", INTEGERS, "(MIN..9)|(-3..9)|(0..9)|(4..9)"),
    ("21.11.5", "test-range less-than-or-equal-to 9", INTEGERS, "(0..9)|(4..9)"),
    ("21.11.5", "test-range greater-than 5", INTEGERS, "(-3..9)|(0..9)"),
    ("21.13.4", "no-ub-with-zero-lb", SIZES, "|(0..MAX)"),
    ("21.13.4", "ub-with-zero-lb", SIZES, "(0..3)|(0)"),
    ("21.13.4", "no-ub-with-non-zero-lb", SIZES, "(2..MAX)"),
    ("21.13.4", "ub-with-non-zero-lb", SIZES, "(2..3)|(3)"),
    ("21.13.4", "fixed-size", SIZES, "(3)|(0)"),
    ("21.13.5", "test-lower-bound greater-than 0", SIZES, "(2..MAX)|(2..3)|(3)"),
    ("21.13.5", "test-upper-bound greater-than-or-equal-to 3", SIZES, "(0..3)|(2..3)|(3)"),
    ("21.13.5", "test-range less-than 3", SIZES, "(2..3)|(3)|(0)"),
)


def conditional(condition: str, bounds: str, sizes: bool) -> str:
    """An integer of 9 bits where the condition holds and of 11 elsewhere, or a list of booleans that a 1 ends, or two."""
    if not sizes:
        return one(
            f"#INT {bounds}",
            f"ENCODINGS {{ {{ IF {condition} ENCODING-SPACE SIZE 9 }}, {{ ELSE ENCODING-SPACE SIZE 11 }} }}",
        )
    space = "REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY pattern PATTERN bits:"
    return one(f"#REPETITION {{ #BOOL }} {bounds and f'(SIZE {bounds})'}",
               f"REPETITION-ENCODINGS {{ {{ IF {condition} {space}'1'B }}, {{ {space}'11'B }} }}").replace("load #Load", "load #REPETITION")  # fmt: skip


_MAY = "OPTIONAL-ENCODING #There"


def lined_up(parts: str, more: str = "", objects: str = "") -> str:
    """A boolean, and a structure that an octet begins, some of whose components may have no bits: #May holds nothing but
    a boolean that is optional."""
    return dock(
        f"#Load ::= #CONCATENATION {{ a #BOOL, o #SEQUENCE {{ {parts} }} }} #May ::= #CONCATENATION {{ x #BOOL {_MAY} }} {more} "
        "#There ::= #OPTIONAL there #There ::= { PRESENCE DETERMINED BY container USING OUTER } line #CONCATENATION ::= { "
        "ENCODING-SPACE } al #SEQUENCE ::= { ALIGNED TO octet ENCODING-SPACE } none #NUL ::= { ENCODING-SPACE }",
        f"there | line | al | none{f' | {objects}' if objects else ''}",
    )


PLACES = (
    # 22.2: an element that begins on a multiple of a unit
    Coded("22.2.3", row("a #BOOL, v #Item", item(f"ENCODING {{ ALIGNED TO nibble PADDING one {_FOUR} }}"), "item"),
          (({"a": True, "v": 9}, "1 111 1001"),), read=(("0 010 1001", {"a": False, "v": 9}),)),
    Coded("22.2.3.3", row("a #BOOL, v #Item", item("ENCODING { ALIGNED TO NEXT octet PADDING pattern PATTERN bits:'011'B "
                                                   f"{_FOUR} }}"), "item"), (({"a": True, "v": 9}, "1 0110110 1001"),)),
    # 22.3: an element that a pointer leads to
    Coded("22.3.3.1", row("n #INT (0..255), a #INT (0..7), v #Item",
                          pointed("ALIGNED TO ANY octet PADDING one START-POINTER r MULTIPLE OF octet"), "", "v item {< n >}"),
          (({"a": 5, "v": 9}, "00000010 101 11111 1001", {"n": 2, "a": 5, "v": 9}),),
          (({"n": 1, "a": 5, "v": 9}, "the value given is 1, and what it tells is 2"),),
          (("00000001 101 00000 1001", "leads backwards"), ("00000000 101 00000 1001", "says that it is absent"),
           ("00000111 101 00000 1001", "the encoding ends before it")),
          (("00000011 101 11111 11111111 1001", {"n": 3, "a": 5, "v": 9}),)),
    Coded("22.3.1.4", row("b #BOOL, n #INT (0..255), v #Item", pointed("ALIGNED TO ANY bit START-POINTER r MULTIPLE OF "
                          "octet"), "", "v item {< n >}"),
          (({"b": True, "v": 9}, "1 00000001 1001", {"b": True, "n": 1, "v": 9}),)),
    Coded("22.3.1.4", row("b #BOOL, n #INT (0..255), v #Item", pointed("ALIGNED TO ANY nibble START-POINTER r MULTIPLE "
                          "OF octet"), "", "v item {< n >}"),
          unwritten=(({"b": True, "v": 9}, "no number of units leads from its pointer to it"),)),
    Coded("22.3.1.4", row("n #INT (0..255), v #Item", pointed("START-POINTER r MULTIPLE OF nibble ENCODER-TRANSFORMS "
                          "{ { INT-TO-INT multiply:3 } }"), "", "v item {< n >}"),
          (({"v": 9}, "00000110 1001", {"n": 6, "v": 9}),), unread=(("00000111 1001", "7 is no result of the transform"),)),
    # 22.10.3.5: every component of a concatenation that is aligned
    Coded("22.10.3.5", dock("#Load ::= #CONCATENATION { a #BOOL, b #BOOL, c #INT (0..3) } load #CONCATENATION ::= { ALIGNED TO "
                            "nibble PADDING one ENCODING-SPACE CONCATENATION ALIGNMENT aligned }", "load"),
          (({"a": True, "b": False, "c": 2}, "1 111 0 111 10"),)),
    # 22.10.2.7: one that is aligned has a bit whichever components are absent, or never has one
    Coded("22.10.2.7", lined_up("b #BOOL, i #May"),
          (({"a": True, "o": {"b": True, "i": {}}}, "1 0000000 1"),
           ({"a": True, "o": {"b": True, "i": {"x": True}}}, "1 0000000 1 0000000 1"))),
    Coded("22.10.2.7", lined_up("n #NUL"), (({"a": True, "o": {"n": NULL}}, "1 0000000"),)),
    Coded("22.10.2.7", lined_up("l #REPETITION { #May } (SIZE (0))", "list #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE "
                                f"self-delimiting-values {_AS} }} }}", "list"), (({"a": True, "o": {"l": []}}, "1 0000000"),)),
    Coded("22.10.2.7", lined_up("l #REPETITION { #May }", f"list #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} "
                                "DETERMINED BY pattern PATTERN bits:'01'B } }", "list"),
          (({"a": True, "o": {"l": []}}, "1 0000000 01"),)),
    *(Coded("22.10.2.7", lined_up(parts), ((value, bits),)) for parts, value, bits in (
        ("l #SEQUENCE-OF { #May } (SIZE (0..1))", {"a": True, "o": {"l": []}}, "1 0000000 0"),
        ("l #SEQUENCE-OF { #May } (SIZE (0))", {"a": True, "o": {"l": []}}, "1 0000000"),
        ("c #CHOICE { i #May, j #NUL }", {"a": True, "o": {"c": ("i", {"x": True})}}, "1 0000000 0 1"),
    )),
    Coded("22.10.2.7", dock("there #OPTIONAL ::= { PRESENCE DETERMINED BY container USING OUTER } line #SET ::= { "
                            "ENCODING-SPACE } al #SEQUENCE ::= { ALIGNED TO octet ENCODING-SPACE }", "there | line | al"),
          (({"a": True, "o": {"c": ("i", {"x": True})}}, "1 0000000 0 1"),),
          types="Load ::= SET { a BOOLEAN, o SEQUENCE { c CHOICE { i May, ... } } } May ::= SET { x BOOLEAN OPTIONAL }"),
    Coded("22.10.2.3", dock("#Load ::= #CONCATENATION { a #BOOL, v #Item } load #CONCATENATION ::= { ALIGNED TO nibble PADDING "
                            f"one ENCODING-SPACE }} {item(f'ENCODING {{ ALIGNED TO octet {_FOUR} }}')}", "load | item"),
          (({"a": True, "v": 9}, "1 111 0000 1001"),)),
    Coded("22.10.1.4", dock("#Load ::= #CONCATENATION { a #BOOL, b #BOOL } load #CONCATENATION ::= { ALIGNED TO nibble "
                            "ENCODING-SPACE CONCATENATION ALIGNMENT none }", "load"), (({"a": True, "b": True}, "1 1"),)),
    Coded("22.3.1.4", row("n #INT (0..255), b #BOOL, v #Item", pointed("ALIGNED TO ANY bit START-POINTER r MULTIPLE OF octet"),
                          "", "v item {< n >}"), (({"b": True, "v": 9}, "00000010 1 0000000 1001", {"n": 2, "b": True, "v": 9}),)),
    Coded("22.3.1.4", row("n #INT (0..255), b #BOOL, v #Item", pointed("ALIGNED TO NEXT bit START-POINTER r MULTIPLE OF octet"),
                          "", "v item {< n >}"), unwritten=(({"b": True, "v": 9}, "no number of units leads from its pointer to it"),)),
    Coded("22.3.4.2", row("n #INT (0..0), v #Item", pointed("START-POINTER r"), "", "v item {< n >}"),
          unwritten=(({"v": 9}, "no number of units leads from its pointer to it"),)),
    Coded("22.3.4.5", row("n #INT (0..255), a #INT (0..7), v #Item", pointed("ALIGNED TO ANY octet START-POINTER r"), "",
                          "v item {< n >}"), (({"a": 5, "v": 9}, "00010000 101 00000 1001", {"n": 16, "a": 5, "v": 9}),),
          read=(("00001100 101 0 1001", {"n": 12, "a": 5, "v": 9}),)),
    Coded("22.10.3.5", dock("#Load ::= #CONCATENATION { a #BOOL, b #BOOL } load #CONCATENATION ::= { ALIGNED TO nibble PADDING one "
                            "ENCODING-SPACE }", "load"), (({"a": True, "b": False}, "1 111 0"),),
          unread=(("111", "#Load.b: the encoding ends before it"),)),
    # 17.6.4: what an object of both sides is made of may lead to itself
    Coded("17.6.4", dock("load #Load ::= { ENCODE-DECODE inner DECODE AS IF inner } inner #Load ::= { ENCODE STRUCTURE { n USE-SET "
                         "OPTIONAL-ENCODING there {< f >} STRUCTURED WITH line } WITH Rest } line #SEQUENCE ::= { ENCODING-SPACE } there "
                         "{< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY field-to-be-used USING r } Rest #ENCODINGS ::= { inner "
                         "} COMPLETED BY PER-BASIC-UNALIGNED", "load"),
          (({"f": True, "n": {"f": True, "n": {"f": False}}}, "1 1 0"),), types="Load ::= SEQUENCE { f BOOLEAN, n Load OPTIONAL }"),
    # 17.5.2, 17.5.12: a tag that a text has an object for, or that the set has one for
    Coded("17.5.2", dock(f"{_TWO} {_T3} load #Load ::= {{ ENCODE STRUCTURE {{ a two STRUCTURED WITH [t] whole }} WITH PER-BASIC-UNALIGNED "
                         f"}} whole "
                         "#SEQUENCE ::= { ENCODING-SPACE }", "load"), (({"a": True}, "011 10"),), types="Load ::= [3] SEQUENCE { a BOOLEAN "
                             "}"),
    Coded("17.5.2", dock(f"{_TWO} {_T3} load #Load ::= {{ ENCODE STRUCTURE {{ a two STRUCTURED WITH [USE-SET] whole }} WITH Mine }} whole "
                         "#SEQUENCE ::= { ENCODING-SPACE } Mine #ENCODINGS ::= { t } COMPLETED BY PER-BASIC-UNALIGNED", "load"),
          (({"a": True}, "011 10"),), types="Load ::= [3] SEQUENCE { a BOOLEAN }"),
    Coded("17.5.2", dock(f"{_TWO} load #Load ::= {{ ENCODE STRUCTURE {{ a two STRUCTURED WITH [USE-SET] whole }} WITH PER-BASIC-UNALIGNED "
                         f"}} whole "
                         "#SEQUENCE ::= { ENCODING-SPACE }", "load"), (({"a": True}, "10"),), types="Load ::= [3] SEQUENCE { a BOOLEAN }"),
    Coded("17.5.12", dock(f"#Load ::= #CONCATENATION {{ a [#TAG(5)] #INT (0..3) }} two #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 }} }} "
                          f"{_T3} load "
                          "#Load ::= { ENCODE STRUCTURE { a [t] two } WITH PER-BASIC-UNALIGNED }", "load"), (({"a": 2}, "101 0010"),)),
    Coded("17.5.12", dock(f"#Load ::= #CONCATENATION {{ a [#TAG(5)] #INT (0..3) }} two #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 }} }} "
                          f"{_T3} load "
                          "#Load ::= { ENCODE STRUCTURE { a [USE-SET] two } WITH Mine } Mine #ENCODINGS ::= { t } COMPLETED BY "
                          "PER-BASIC-UNALIGNED", "load"),
          (({"a": 2}, "101 0010"),)),
    Coded("17.5.12", dock("#Load ::= #CONCATENATION { a [#TAG(5)] #INT (0..3) } two #INT ::= { ENCODING { ENCODING-SPACE SIZE 4 } } "
                          "load #Load ::= { ENCODE STRUCTURE { a [USE-SET] two } WITH PER-BASIC-UNALIGNED }", "load"), (({"a": 2}, "0010"),)),
    Coded("17.5.12", dock(f"#Load ::= #CONCATENATION {{ a [#TAG(5)] #INT (0..3) }} other #TAG ::= {{ ENCODING-SPACE SIZE 5 }} {_T3} load "
                          "#Load ::= { ENCODE STRUCTURE { a [t] USE-SET } WITH Mine } Mine #ENCODINGS ::= { other } COMPLETED BY "
                          "PER-BASIC-UNALIGNED", "load"),
          (({"a": 2}, "101 10"),)),
    # 11.3.4.1 e: a type has the first of the tags before it
    Coded("11.3.4.1", dock(f"{_T3} whole #SEQUENCE ::= {{ ENCODING-SPACE }} {_TWO} load #Load ::= {{ ENCODE STRUCTURE {{ a [t] two "
                           f"STRUCTURED WITH whole }} }}", "load"), (({"a": True}, "101 10"),),
          types="Load ::= SEQUENCE { a [5] [6] BOOLEAN }"),
    # 18.2.4: CANONICAL-PER's list of elements that another object encodes, where their order is that of the value
    Coded("18.2.4", dock(_TWO, "two", _CANONICAL), (([True, False], "00000010 10 01"),), types="Load ::= SEQUENCE OF BOOLEAN"),
    # one type at two places, of which a set of PER has neither as one
    Coded("18.2.4", dock(f"{_TWO} a #A ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH whole }} WITH Dock }} whole #SEQUENCE ::= {{ "
                         f"ENCODING-SPACE }}", "two | a"),
          (({"t": {"f": True, "g": 1}, "a": {"v": {"x": {"f": False, "g": 2}}}}, "10 01 01 10"),),
          types="T ::= SEQUENCE { f BOOLEAN, g INTEGER (0..3) } V ::= SEQUENCE { x T } A ::= SEQUENCE { v V } Load ::= SEQUENCE { t T, a A "
                "}"),
    # 17.5.18: a reference into what PER has as one, behind a tag, on both sides of ENCODE-DECODE, and in an option
    Coded("17.5.18", dock(f"#Load ::= #CONCATENATION {{ h #SEQUENCE {{ n #INTEGER (0..7) }}, v #Item }} #Item ::= #INT (0..MAX) item {{< "
                          f"REFERENCE:r >}} #Item ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING r "
                          f"ENCODING positive-int }} }} load #Load ::= {{ ENCODE STRUCTURE {{ v item {{< h.n >}} }} WITH "
                          "PER-BASIC-UNALIGNED }", "load"), (({"h": {"n": 3}, "v": 5}, "011 101"),), (({"h": {"n": 5},
                                  "v": 5}, "what tells it says 5, and it is 3"),)),
    Coded("17.5.18", dock(f"#Load ::= #CONCATENATION {{ h [#TAG(2)] #SEQUENCE {{ n #INTEGER (0..7) }}, v #Item }} #Item ::= #INT (0..MAX) "
                          f"item {{< REFERENCE:r >}} #Item ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used "
                          f"USING r ENCODING positive-int }} }} {_T3} load #Load ::= {{ ENCODE STRUCTURE {{ h [t] USE-SET, v item "
                          "{< h.n >} } WITH PER-BASIC-UNALIGNED }", "load"), (({"h": {"n": 3}, "v": 5}, "010 011 101"),)),
    Coded("17.5.18", dock(f"#Load ::= #CONCATENATION {{ h #Head, v #Item }} #Head ::= #SEQUENCE {{ n #INTEGER (0..7) }} #Item ::= #INT "
                          f"(0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY "
                          f"field-to-be-used USING r ENCODING positive-int }} }} load #Load ::= {{ ENCODE STRUCTURE {{ h both, v item {{< "
                          f"h.n >}} }} "
                          "WITH PER-BASIC-UNALIGNED } both #Head ::= { ENCODE-DECODE { ENCODE WITH PER-BASIC-UNALIGNED } DECODE AS IF { "
                          "ENCODE WITH PER-BASIC-ALIGNED } }",
                          "load"), (({"h": {"n": 3}, "v": 5}, "011 101"),)),
    # 22.8.4.1: no unused bits where the space is as long as its value
    Coded("22.8.4.1", dock(f"#Load ::= #CONCATENATION {{ a #Two }} {_ONE_OR_TWO} line #CONCATENATION ::= {{ ENCODING-SPACE VALUE-PADDING "
                           f"JUSTIFIED right:0 {_FREE} }}", "line | two"), (({"a": True}, "1"), ({"a": False}, "01"))),
    # before each component of a concatenation there is as little as brings it to the unit
    Coded("22.10.3.5", dock("#Load ::= #CONCATENATION { p #INT (0..15), s #Box, n #INT (0..3) } #Box ::= #CONCATENATION { a #INT (0..3), "
                            "b #BOOL } box {< REFERENCE:r >} #CONCATENATION ::= { ALIGNED TO ANY nibble START-POINTER r ENCODING-SPACE } whole "
                            "{< REFERENCE:r >} #Box ::= { ENCODE STRUCTURE { STRUCTURED WITH box {< r >} } WITH PER-BASIC-UNALIGNED } load "
                            "#Load ::= { ENCODE STRUCTURE { s whole {< p >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"a": 1, "b": True}, "n": 2}, "0100 01 00 1 10", {"p": 4, "s": {"a": 1, "b": True}, "n": 2}),),
          read=(("1000 1111 01 11 1 10", {"p": 8, "s": {"a": 1, "b": True}, "n": 2}),)),
)  # fmt: skip

_THERE = "#There ::= #OPTIONAL there {< REFERENCE:r >} #There ::= "
_LAST = "there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY container USING r } "
_LAST_ONE = _LAST.replace("there", "last")


def _filled(pads: str = "") -> str:
    """Three bits, and a component of 1 to 14 in four bits where the encoding goes on. `pads` fills its last octet."""
    text = row(
        "a #INT (0..7), v #Item OPTIONAL-ENCODING #OPTIONAL",
        f"{_LAST} {item(f'ENCODING {{ {_FOUR} }}', '#INT (1..14)')}",
        "",
        "v item OPTIONAL-ENCODING there {< OUTER >}",
    )
    if not pads:
        return text
    return (
        text.replace("{ load }", "{ load | outer }")
        + f" outer #OUTER ::= {{ PADDING POST-PADDING {pads} }}"
    )


_OF = "OPTIONAL-ENCODING #OPTIONAL"
_OUT = "there #OPTIONAL ::= { PRESENCE DETERMINED BY container USING OUTER }"


#: A structure within itself as long as there are bits.
_ONWARD = dock(
    f"#Load ::= #CONCATENATION {{ f #BOOL, n #Load {_OF} }} {_OUT} {_LINE}", "there | line"
)


def chained(depth: int, last: bool = False) -> dict:
    """A Load within a Load, and so on."""
    value = {"f": last}
    for _ in range(depth):
        value = {"f": True, "n": value}
    return value


def ended(parts: str, text: str, component: str) -> str:
    """A structure `s` in a space of its own, whose size `n` tells. The end of that is `r` for one of its components."""
    return dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box }} #Box ::= #CONCATENATION {{ {parts} }} {text} "
        f"box {{< REFERENCE:r >}} #Box ::= {{ ENCODE STRUCTURE {{ {component} {{< STRUCTURE >}} STRUCTURED WITH long {{< r >}} }} "
        f"WITH PER-BASIC-UNALIGNED }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} "
        "load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED }",
        "load",
    )


_TO_THE_END = f"ENCODING-SPACE {_VARIES} DETERMINED BY container USING r"

PARTS = (
    # 22.4.4.3: what stands at the end of a container takes the rest of it, which is no more than an encoder gives it
    Coded("22.4.2.7", ended("a #Item, b #INT (0..3)", item(f"ENCODING {{ {_TO_THE_END} ENCODING positive-int }}", "#INT", "r"), "a item"),
          unwritten=(({"s": {"a": 5, "b": 1}}, "something stands behind what its end ends"),),
          unread=(("0101 101 01", "past the end"),)),
    Coded("23.7.3.9", ended("a #INT (0..3), v #Item", item(f"ENCODING {{ {_TO_THE_END} ENCODING positive-int }}", "#INT", "r"), "v item"),
          (({"s": {"a": 1, "v": 5}}, "0101 01 101", {"n": 5, "s": {"a": 1, "v": 5}}),),
          unread=(("0111 01 00101", "its space has 5 units, where 3 hold its value"),)),
    Coded("23.8.4.2", ended("a #INT (0..3), v #Item", item(f"{_TO_THE_END} NULL-PATTERN bits:'101'B VALUE-PADDING JUSTIFIED left:0 "
                                                           f"{_FREE}", "#NUL", "r"), "v item"),
          (({"s": {"a": 1}}, "0101 01 101", {"n": 5, "s": {"a": 1, "v": NULL}}),),
          unread=(("0110 01 1010", "its space has 4 units, where 3 hold its value"),)),
    Coded("23.5.3.2", ended("a #INT (0..3), v #Item", built("#CONCATENATION", "b #BOOL", f"{_TO_THE_END} VALUE-PADDING JUSTIFIED left:0 "
                                                            f"{_FREE}"), "v item"),
          (({"s": {"a": 1, "v": {"b": True}}}, "0011 01 1", {"n": 3, "s": {"a": 1, "v": {"b": True}}}),),
          unread=(("0100 01 10", "its space has 2 units, where 1 hold its value"),)),
    # 23.7.3.7, 23.15.3.5: a space that varies has the bits that are set aside as well
    Coded("23.7.3.9", row("n #INT (0..255), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r ENCODING positive-int "
                                                         f"VALUE-PADDING JUSTIFIED right:2 {_FREE} }}", "#INT", "r"), "", "v item {< n >}"),
          (({"v": 63}, "00000001 111111 00", {"n": 1, "v": 63}), ({"v": 64}, "00000010 00000001000000 00", {"n": 2, "v": 64})),
          unread=(("00000010 00000000111111 00", "its space has 2 units, where 1 hold its value"),)),
    # 22.4.2.7: nothing stands behind what the end of a container ends, not even what takes no bits
    Coded("22.4.2.7", ended("a #Item, z #NUL", item(f"ENCODING {{ {_TO_THE_END} ENCODING positive-int }}", "#INT", "r"), "a item"),
          unwritten=(({"s": {"a": 5}}, "#Load.s: something stands behind what its end ends"),),
          unread=(("0011 101 0", "#Load.s: something stands behind what its end ends"),)),
    Coded("22.7.2.8", row("a #INT (0..255), l #SEQUENCE-OF { #BOOL }, z #NUL", f"list #SEQUENCE-OF ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE "
                          f"{_VARIES} DETERMINED BY container USING OUTER }} }}", "list"),
          unwritten=(({"a": 1, "l": [True] * 8}, "#Load: something stands behind what its end ends"),),
          unread=(("00000001 11111111", "#Load: something stands behind what its end ends"),)),
    # 21.3.6: the end of a container is known while a reader is within it
    Coded("21.3.6", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box, v #Item }} #Box ::= #CONCATENATION {{ b #BOOL }} box "
                         f"{{< REFERENCE:r >}} #Box ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH long {{< r >}} }} WITH PER-BASIC-UNALIGNED }} long "
                         f"{{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} "
                         f"{item(f'ENCODING {{ {_TO_THE_END} ENCODING positive-int }}', '#INT', 'r')} load #Load ::= {{ ENCODE STRUCTURE {{ s box "
                         "{< n >}, v item {< s >} } WITH PER-BASIC-UNALIGNED }", "load"),
          unwritten=(({"s": {"b": True}, "v": 1}, "the container that ends it is not around it"),),
          unread=(("0001 1 1", "the end of its container is not known"),)),
    # 23.8, 22.4.2.3: a null needs no value by a built-in set either, and a structure none but those of its parts
    Coded("23.8.1.3", row("a #Item, n #NUL", item(f"ENCODING {{ {_FOUR} }}"), "", "a item"), (({"a": 5}, "0101", {"a": 5, "n": NULL}),)),
    Coded("22.4.2.3", row("h #Head, v #Item", f"#Head ::= #CONCATENATION {{ n #INT (0..7) }} "
                          f"{item(f'ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }}', '#INT', 'r')}", "", "v item {< h.n >}"),
          (({"v": 5}, "011 101", {"h": {"n": 3}, "v": 5}), ({"h": {"n": 3}, "v": 5}, "011 101")),
          (({"h": {"n": 4}, "v": 5}, "the value given is 4, and what it tells is 3"), ({"h": {}}, "no value is given"))),
    # 22.5, 23.11: what tells that an optional component is there
    Coded("22.5.3.1", row(f"p #BOOL, v #INT (0..15) {_MAY}, w #BOOL", f"{_THERE} {{ PRESENCE USING r }}", "",
                          "v USE-SET OPTIONAL-ENCODING there {< p >}"),
          (({"v": 5, "w": True}, "1 0101 1", {"p": True, "v": 5, "w": True}), ({"w": True}, "0 1", {"p": False, "w": True})),
          (({"p": True, "w": True}, "the value given is True, and what it tells is False"), ({"v": 5}, "no value is given"))),
    Coded("22.5.3.1", row(f"n #INT (0..7), v #INT (0..15) {_MAY}", f"{_THERE} {{ PRESENCE USING r ENCODER-TRANSFORMS {{ "
                          "{ BOOL-TO-INT AS true-one }, { INT-TO-INT multiply:5 } } }", "", "v USE-SET OPTIONAL-ENCODING there {< n >}"),
          (({"v": 5}, "101 0101", {"n": 5, "v": 5}), ({}, "000", {"n": 0})), unread=(("001 0101", "1 is no result of the transform"),)),
    Coded("22.5.3.2", row(f"n #INT (0..7), v #INT (0..15) {_MAY}, w #INT (0..3) {_MAY}",
                          f"{_THERE} {{ PRESENCE DETERMINED BY field-to-be-used USING r DECODER-TRANSFORMS {{ {{ "
                          "INT-TO-BOOL TRUE-IS { 0 | 4..7 } } } } "
                          "#Else ::= #OPTIONAL", "", "v USE-SET OPTIONAL-ENCODING there {< n >}, w USE-SET OPTIONAL-ENCODING there {< n >}"),
          (({"n": 0, "v": 5, "w": 1}, "000 0101 01"), ({"n": 3}, "011"), ({"n": 6, "v": 5, "w": 1}, "110 0101 01")),
          (({"n": 1, "v": 5, "w": 1}, "what tells it says False, and it is True"), ({"v": 5, "w": 1}, "no value is given"))),
    Coded("22.5.3.4", row(f"a #INT (0..255), v #INT (0..65535) {_MAY}",
                          f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }}", "", "v USE-SET OPTIONAL-ENCODING there {< OUTER >}"),
          (({"a": 1, "v": 5}, "00000001 00000000 00000101"), ({"a": 1}, "00000001")),
          unread=(("00000001 00000000", "truncated encoding"),)),
    Coded("25.3.4", row(f"a #INT (0..7), v #INT (0..15) {_MAY}", f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }}",
                        "", "v USE-SET OPTIONAL-ENCODING there {< OUTER >}"),
          (({"a": 1, "v": 5}, "001 0101"),), (({"a": 1}, "does not tell the value from another one"),)),
    # 25.3.4: what stands in the last octet is padding where it is what #OUTER adds, and else a component that is damaged
    Coded("25.3.4", _filled(), (({"a": 1, "v": 5}, "001 0101"), ({"a": 1}, "001")),
          unread=(("001 11110", "15 is outside the bounds"), ("001 00001", "0 is outside the bounds"),
                  ("001 00000 00000000", "0 is outside the bounds"))),
    Coded("25.3.4", _filled("one"), (({"a": 1, "v": 5}, "001 0101 1"), ({"a": 1}, "001 11111")),
          unread=(("001 00000", "0 is outside the bounds"), ("001 11110", "15 is outside the bounds"))),
    # 22.5.3.5: what the end of its container says is absent ends the container for whatever stands behind it
    Coded("22.5.3.5", row("a #INT (0..255), v #INT (0..255) OPTIONAL-ENCODING #OPTIONAL, l #SEQUENCE-OF { #BOOL }",
                          f"{_LAST} list #SEQUENCE-OF ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY "
                          "container USING OUTER } }", "list", "v USE-SET OPTIONAL-ENCODING there {< OUTER >}"),
          (({"a": 1, "v": 5, "l": [True] * 8}, "00000001 00000101 11111111"),),
          (({"a": 1, "l": []}, "stands behind what the end of its container ends"),),
          (("00000001", "stands behind what the end of its container ends"),)),
    Coded("22.5.2.11", row(f"a #INT (0..255), v #NUL {_MAY}", f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }}",
                           "", "v USE-SET OPTIONAL-ENCODING there {< OUTER >}"),
          (({"a": 1}, "00000001"),), (({"a": 1, "v": NULL}, "no bits do not tell that it is there"),)),
    Coded("22.5.2.10", row(f"a #INT (0..255), v #INT (0..255) {_MAY}, b #INT (0..255)",
                           f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }}", "", "v USE-SET OPTIONAL-ENCODING there {< OUTER >}"),
          (({"a": 1, "v": 5, "b": 2}, "00000001 00000101 00000010"),), (({"a": 1, "b": 2}, "stands behind what its end ends"),)),
    # 23.11.4.1: what aligns an optional component stands there without it as well
    Coded("23.11.4.1", row(f"p #BOOL, v #INT (0..15) {_MAY}", f"{_THERE} {{ ALIGNED TO NEXT word16 PRESENCE USING r }}", "",
                           "v USE-SET OPTIONAL-ENCODING there {< p >}"),
          (({"v": 5}, "1 000000000000000 0101", {"p": True, "v": 5}), ({}, "0 000000000000000", {"p": False})),
          unread=(("0 0000000", "the encoding ends before it"), ("1 0000000", "the encoding ends before it"))),
    # 22.4.2.6: what a component that is not there would have had tells nothing
    Coded("22.4.2.6", row(f"a #INT (0..7), x #Pair OPTIONAL-ENCODING #OPTIONAL, y #INT (0..15) {_MAY}",
                          f"#Pair ::= #CONCATENATION {{ n #INT (0..3), v #INT (0..255) }} {_LAST_ONE} {_THERE} {{ PRESENCE DETERMINED BY "
                          "field-to-be-used USING r DECODER-TRANSFORMS { { INT-TO-BOOL AS zero-false } } }", "",
                          "x USE-SET OPTIONAL-ENCODING last {< OUTER >}, y USE-SET OPTIONAL-ENCODING there {< x.n >}"),
          (({"a": 1, "x": {"n": 1, "v": 5}, "y": 5}, "001 01 00000101 0101"), ({"a": 1, "x": {"n": 0, "v": 5}}, "001 00 00000101")),
          (({"a": 1}, "what tells it does not stand before it"),), (("001 00000", "what tells it does not stand before it"),)),
    Coded("22.4.2.6", row(f"a #INT (0..7), x #Pair OPTIONAL-ENCODING #OPTIONAL, y #INT (0..15) {_MAY}",
                          f"#Pair ::= #CONCATENATION {{ n #INT (0..3), v #INTEGER (0..MAX) }} {_LAST_ONE} {_THERE} {{ PRESENCE DETERMINED BY "
                          "field-to-be-used USING r DECODER-TRANSFORMS { { INT-TO-BOOL AS zero-false } } }", "",
                          "x USE-SET OPTIONAL-ENCODING last {< OUTER >}, y USE-SET OPTIONAL-ENCODING there {< x.n >}"),
          (({"a": 1, "x": {"n": 1, "v": 5}, "y": 5}, "001 01 00000001 00000101 0101"), ({"a": 1, "x": {"n": 0, "v": 5}}, "001 00 00000001 00000101")),
          (({"a": 1}, "what tells it does not stand before it"),), (("001 00000", "what tells it does not stand before it"),)),
    # a container whose length a field tells, with a component at its end that may be absent
    Coded("22.5.3.4", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box, b #BOOL }} #Box ::= #CONCATENATION {{ "
                           f"a #INT (0..3), v #INT (0..15) {_MAY} }} {_THERE} {{ PRESENCE DETERMINED BY container USING r }} "
                           f"box {{< REFERENCE:r >}} #Box ::= {{ ENCODE STRUCTURE {{ v USE-SET OPTIONAL-ENCODING there "
                           f"{{< STRUCTURE >}} STRUCTURED WITH long {{< r >}} }} WITH PER-BASIC-UNALIGNED }} "
                           f"long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} "
                           "load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"a": 1, "v": 5}, "b": True}, "0110 01 0101 1", {"n": 6, "s": {"a": 1, "v": 5}, "b": True}),
           ({"s": {"a": 1}, "b": True}, "0010 01 1", {"n": 2, "s": {"a": 1}, "b": True})),
          unread=(("0011 01 1 0", "past the end"), ("0001 0 1", "past the end"))),
    # a pointer that is zero for what is absent
    Coded("22.5.3.6", row(f"n #INT (0..15), m #INT (0..15), v #INT (0..15) {_MAY}, w #INT (0..15) {_MAY}", f"{_THERE} {{ "
                          "ALIGNED TO ANY nibble PADDING one START-POINTER r MULTIPLE OF nibble PRESENCE DETERMINED BY pointer }",
                          "", "v USE-SET OPTIONAL-ENCODING there {< n >}, w USE-SET OPTIONAL-ENCODING there {< m >}"),
          (({"v": 5, "w": 6}, "0010 0010 0101 0110", {"n": 2, "m": 2, "v": 5, "w": 6}),
           ({"w": 6}, "0000 0001 0110", {"n": 0, "m": 1, "w": 6}), ({}, "0000 0000", {"n": 0, "m": 0})),
          (({"n": 1, "w": 6}, "the value given is 1, and what it tells is 0"),),
          (("0001 0000 0101", "leads backwards"), ("0011 0000 0101", "truncated encoding"),
           ("0100 0000 0101", "the encoding ends before it")),
          (("0011 0000 1010 0101", {"n": 3, "m": 0, "v": 5}),)),
    # 22.6, 23.1: what tells an alternative
    Coded("22.6.3.1", row("n #INT (0..7), v #Item", built("#ALTERNATIVES", "a #BOOL, b #INT (0..15), c #NUL",
                          "ALTERNATIVE USING r"), "", "v item {< n >}"),
          (({"v": ("a", True)}, "000 1", {"n": 0, "v": ("a", True)}), ({"v": ("b", 5)}, "001 0101", {"n": 1, "v": ("b", 5)}),
           ({"n": 2, "v": ("c", NULL)}, "010")),
          (({"n": 0, "v": ("c", NULL)}, "the value given is 0, and what it tells is 2"), ({"v": ("d", 0)}, "no alternative 'd'"),
           ({"v": 5}, "must be an (alternative, value) pair")), (("011 0", "there is no alternative 3"),)),
    Coded("22.6.3.4", row("n #INT (0..7), v #Item", built("#ALTERNATIVES", "a [#TAG(5)] #BOOL, b [#TAG(2)] #INT (0..15)",
                          "ALTERNATIVE USING r ORDER tag ENCODER-TRANSFORMS { { INT-TO-INT increment:3 } }", "Tags") +
                          " t #TAG ::= { ENCODING-SPACE SIZE 3 } Tags #ENCODINGS ::= { t } COMPLETED BY "
                          "PER-BASIC-UNALIGNED", "", "v item {< n >}"),
          (({"v": ("a", True)}, "100 101 1", {"n": 4, "v": ("a", True)}), ({"v": ("b", 9)}, "011 010 1001", {"n": 3, "v": ("b", 9)})),
          unread=(("010 010 1001", "says -1"), ("100 010 1001", "the tag 2 stands where 5 is"))),
    Coded("22.6.3.2", row("n #INT (0..7), v #Item", built("#ALTERNATIVES", "a #BOOL, b #INT (0..15)", "ALTERNATIVE "
                          "DETERMINED BY field-to-be-used USING r DECODER-TRANSFORMS { { INT-TO-INT modulo:2 } }"), "",
                          "v item {< n >}"),
          (({"n": 6, "v": ("a", True)}, "110 1"), ({"n": 3, "v": ("b", 5)}, "011 0101")),
          (({"n": 2, "v": ("b", 5)}, "what tells it says 0, and it is 1"), ({"v": ("b", 5)}, "no value is given"))),
    Coded("22.6.4.4", dock("#Load ::= #ALTERNATIVES { a #One, b #Two } #One ::= #INT (0..7) #Two ::= #CONCATENATION { "
                           "h #INT (4..7), v #INT (0..15) } load #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle } "
                           "one #One ::= { ENCODING { ENCODING-SPACE SIZE 5 ENCODING positive-int EXHIBITS HANDLE "
                           "\"default-handle\" AT { 0 } AS bits:'0'B } } two #CONCATENATION ::= { ENCODING-SPACE EXHIBITS "
                           "HANDLE \"default-handle\" AT { 0 } AS number:1 } four #INT ::= { ENCODING { ENCODING-SPACE SIZE 3 "
                           "ENCODING positive-int } }", "load | one | two | four"),
          ((("a", 5), "00101"), (("b", {"h": 6, "v": 3}), "110 011")),
          ((("b", {"h": 6, "v": 9}), "do not fit"),), (("", "no handle tells its alternative"),)),
    # 22.4.2.6: a field that is absent tells nothing
    Coded("22.4.2.6", row(f"p #BOOL, n #INT (1..8) {_MAY}, v #Item", f"{_THERE} {{ PRESENCE USING r }} " +
                          item(f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }}", "#INT", "r"), "",
                          "n USE-SET OPTIONAL-ENCODING there {< p >}, v item {< n >}"),
          (({"n": 4, "v": 9}, "1 011 1001", {"p": True, "n": 4, "v": 9}),), (({"v": 9}, "what tells it does not stand before it"),),
          (("0 1001", "what tells it does not stand before it"),)),
    # 23.11.3.1: what is absent is aligned, too, but for ANY
    Coded("23.11.3.1", row(f"p #BOOL, v #INT (0..15) {_MAY}, w #BOOL", f"{_THERE} {{ ALIGNED TO NEXT nibble PADDING one PRESENCE USING r "
                           f"}}",
                           "", "v USE-SET OPTIONAL-ENCODING there {< p >}"),
          (({"v": 5, "w": True}, "1 111 0101 1", {"p": True, "v": 5, "w": True}), ({"w": True}, "0 111 1", {"p": False, "w": True})),
          unread=(("011", "the encoding ends before it"),)),
    Coded("22.5.2.11", row(f"p #BOOL, v #NUL {_MAY}", f"{_THERE} {{ PRESENCE USING r }}", "", "v USE-SET OPTIONAL-ENCODING there {< p >}"),
          (({"v": NULL}, "1", {"p": True, "v": NULL}), ({}, "0", {"p": False}))),
    Coded("22.3.3.1", row(f"p #BOOL, n #INT (0..7), v #INT (0..15) {_MAY}", "#There ::= #OPTIONAL there {< REFERENCE:r, REFERENCE:s >} "
                          "#There ::= { START-POINTER s PRESENCE USING r }", "", "v USE-SET OPTIONAL-ENCODING there {< p, n >}"),
          (({"v": 5}, "1 011 0101", {"p": True, "n": 3, "v": 5}), ({}, "0 000", {"p": False, "n": 0})),
          unread=(("0 011 0101", "it is absent, and its pointer leads somewhere"), ("1 000 0101", "its pointer says that it is absent"))),
    # 22.4.2.7: the same end cannot come twice
    Coded("22.4.2.7", row(f"a #INT (0..255), v #INT (0..255) {_MAY}, l #List", f"{_THERE} {{ PRESENCE DETERMINED BY container USING r }} "
                          "#List ::= #REPETITION { #INT (0..255) } list #List ::= { ENCODE WITH Lists } Lists #ENCODINGS ::= { some } "
                          "COMPLETED BY PER-BASIC-UNALIGNED some #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE "
                          "variable-with-determinant MULTIPLE OF repetitions DETERMINED BY container USING OUTER } }", "",
                          "v USE-SET OPTIONAL-ENCODING there {< OUTER >}, l list"),
          (({"a": 1, "v": 5, "l": [2, 3]}, "00000001 00000101 00000010 00000011"), ({"a": 1, "v": 5, "l": []}, "00000001 00000101")),
          (({"a": 1, "l": [2]}, "stands behind what the end of its container ends"), ({"a": 1, "l": []}, "stands behind what the end"))),
    # 22.4.2.3, 22.5.2.6 ask for an auxiliary field, 22.6 and 22.8 do not
    Coded("22.6.2.4", dock("either {< REFERENCE:r >} #ALTERNATIVES ::= { ALTERNATIVE USING r } load #Load ::= { ENCODE STRUCTURE { v { "
                           "ENCODE STRUCTURE { STRUCTURED WITH how {< n >} } WITH PER-BASIC-UNALIGNED } } WITH PER-BASIC-UNALIGNED } how "
                           "{< REFERENCE:r >} #CHOICE ::= { ALTERNATIVE USING r }",
                           "load"),
          (({"n": 1, "v": ("b", 5)}, "01 101"),), (({"n": 2, "v": ("b", 5)}, "the value given is 2, and what it tells is 1"),),
          types="Load ::= SEQUENCE { n INTEGER (0..3), v CHOICE { a BOOLEAN, b INTEGER (0..7) } }"),
    Coded("22.6.2.5", row("n #BOOL, v #Item", built("#ALTERNATIVES", "a #BOOL, b #INT (0..15)", "ALTERNATIVE USING r ENCODER-TRANSFORMS { "
                                                    "{ INT-TO-BOOL TRUE-IS { 1 } FALSE-IS { 0 } } }"), "", "v item {< n >}"),
          (({"v": ("a", True)}, "0 1", {"n": False, "v": ("a", True)}), ({"v": ("b", 5)}, "1 0101", {"n": True, "v": ("b", 5)}))),
    # 24.8: the bits of a field that is used are those of a number
    Coded("22.4.2.5", row("n #BITS (SIZE (3)), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING "
            f"r DECODER-TRANSFORMS {{ {{ "
                          "BITS-TO-INT AS positive-int } } ENCODING positive-int }", "#INT (0..MAX)", "r"), "", "v item {< n >}"),
          (({"n": BitString(b"\x60", 5), "v": 5}, "011 101"),), (({"n": BitString(b"\x40", 5), "v": 5}, "what tells it says 2, and it is "
                  "3"),)),
    # 24.3: numbers without bounds, and with them
    Coded("22.4.2.5", dock(f"#Load ::= #CONCATENATION {{ n #Count, v #Item }} #Count ::= #INT count #Count ::= {{ ENCODING {{ "
                           f"ENCODING-SPACE SIZE 4 }} }} #Item ::= #INT (0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ ENCODING {{ "
                           f"ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING r DECODER-TRANSFORMS {{ {{ INT-TO-INT "
                           f"decrement:2 }} }} ENCODING positive-int }} }} load #Load ::= {{ ENCODE STRUCTURE {{ n count, v item {{< n >}} "
                           f"}} WITH PER-BASIC-UNALIGNED }}", "load"),
          (({"n": 5, "v": 5}, "0101 101"),)),
    Coded("22.4.2.5", row("n #INT (4..7), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING r "
                                                         f"DECODER-TRANSFORMS {{ {{ "
                          "INT-TO-INT subtract:lower-bound } } ENCODING positive-int }", "#INT (0..MAX)", "r"),
                              "", "v item {< n >}"), (({"n": 7, "v": 5}, "11 101"),)),
    # 17.5.10: USE-SET for an optionality
    Coded("17.5.10", dock(f"#Load ::= #CONCATENATION {{ a #BOOL, v #INT (0..15) {_MAY} }} #There ::= #OPTIONAL there #There ::= {{ "
                          f"PRESENCE DETERMINED BY container USING OUTER }} "
                          "two #INT ::= { ENCODING { ENCODING-SPACE SIZE 7 } } load #Load ::= { ENCODE STRUCTURE { v two OPTIONAL-ENCODING "
                          "USE-SET STRUCTURED WITH line } WITH Mine "
                          f"}} {_LINE} Mine #ENCODINGS ::= {{ there }} COMPLETED BY PER-BASIC-UNALIGNED", "load"),
                                  (({"a": True, "v": 5}, "1 0000101"),)),
    # 17.5.15: a reference to what is in the alternative that it stands in
    Coded("17.5.15", dock(f"#Load ::= #CONCATENATION {{ k #INT (0..1), c #Which }} #Which ::= #ALTERNATIVES {{ a #Pair, b #BOOL }} #Pair "
                          f"::= #CONCATENATION {{ n #INT (0..7), v #Item }} #Item ::= #INT (0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ "
                          f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }} }} pair {{< REFERENCE:r >}} #Pair ::= {{ "
                          f"ENCODE STRUCTURE {{ v "
                          "item {< r >} STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED } which {< REFERENCE:r >} #Which ::= { ENCODE "
                          "STRUCTURE { a pair {< a.n >} STRUCTURED WITH how {< r >} } WITH PER-BASIC-UNALIGNED } how {< REFERENCE:r >} "
                          "#ALTERNATIVES ::= { ALTERNATIVE USING r } load #Load ::= { ENCODE STRUCTURE { c which {< k >} } WITH "
                          "PER-BASIC-UNALIGNED } "
                          f"{_LINE}", "load"), (({"c": ("a", {"v": 5})}, "0 011 101", {"k": 0, "c": ("a", {"n": 3, "v": 5})}), ({"k": 1,
                                  "c": ("b", True)}, "1 1"))),
    # 24.8.18: a number that the field has no bits for
    Coded("22.4.2.4", row("n #BITS (SIZE (2)), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODER-TRANSFORMS {{ {{ "
            f"INT-TO-BITS AS positive-int SIZE 2 }} }} "
                          "ENCODING positive-int }", "#INT (0..MAX)", "r"), "", "v item {< n >}"),
          (({"v": 5}, "11 101", {"n": BitString(b"\xc0", 6), "v": 5}),), (({"v": 9}, "4 does not fit into 2 bits"),)),
    # 24.5: a number that is neither
    Coded("22.5.3.2", row(f"n #INT (0..3), v #INT (0..15) {_MAY}", f"{_THERE} {{ PRESENCE DETERMINED BY field-to-be-used USING r "
                          f"DECODER-TRANSFORMS {{ {{ INT-TO-BOOL TRUE-IS {{ 1 }} FALSE-IS {{ 0 }} }} }} }}", "",
                          "v USE-SET OPTIONAL-ENCODING there {< n >}"),
          (({"n": 1, "v": 5}, "01 0101"), ({"n": 0}, "00")), (({"n": 2}, "#Load.v: 2 is neither true nor "
                  "false"),), (("10 0101", "2 is neither true nor false"),)),
    # 23.11.4: a DEFAULT that a field says is there
    Coded("22.5.3.2", dock(f"load #Load ::= {{ ENCODE STRUCTURE {{ v USE-SET OPTIONAL-ENCODING there {{< p >}} STRUCTURED WITH line }} "
                           f"WITH PER-BASIC-UNALIGNED }} {_ROW} {_SAID}", "load"),
          (({"p": True, "w": 1}, "1 0111 01", {"p": True, "v": 7, "w": 1}), ({"p": True, "v": 7, "w": 1}, "1 0111 01"),
           ({"p": False, "w": 1}, "0 01", {"p": False, "v": 7, "w": 1}),
           ({"p": False, "v": 7, "w": 1}, "0 01"), ({"p": True, "v": 5, "w": 1}, "1 0101 01")), (({"p": False,
                   "v": 5, "w": 1}, "what tells it says False, and it is True"),),
          types="Load ::= SEQUENCE { p BOOLEAN, v INTEGER (0..15) DEFAULT 7, w INTEGER (0..3) }"),
    # 22.5.2.10: behind what the end of the encoding says is absent stands nothing, whatever its padding could be
    Coded("22.5.2.10", dock(f"#Load ::= #CONCATENATION {{ p #BOOL, a #INT (1..15) {_OF}, b #BOOL {_OF} }} {_OUT} {_LINE} four #INT ::= {{ "
                            f"ENCODING {{ {_FOUR} }} }}", "there | line | four"),
          (({"p": True}, "1"), ({"p": True, "a": 5, "b": True}, "1 0101 1")),
          unwritten=(({"p": True, "b": True}, "something stands behind what its end ends"),
                     ({"p": True, "a": 5}, "does not tell the value from another one"))),
    # what an element that is not there had in it has ended nothing
    Coded("22.5.2.10", dock(f"#Load ::= #CONCATENATION {{ p #BOOL, a #Part {_OF} }} #Part ::= #CONCATENATION {{ x #BOOL, y #INT (1..15) "
                            f"{_OF}, z #INT (1..15) }} {_OUT} {_LINE} three #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 3 ENCODING "
                            f"positive-int }} }}", "there | line | three"),
          (({"p": True}, "1"), ({"p": True, "a": {"x": True, "y": 5, "z": 2}}, "1 1 101 010"))),
    # an element that is within itself where it begins has no encoding that ends, and is not there
    Coded("22.5.4.3", dock(f"#Load ::= #CONCATENATION {{ p #BOOL, t #T {_OF} }} #T ::= #CONCATENATION {{ a #T {_OF}, b #T {_OF} }} {_OUT} "
                           f"{_LINE}", "there | line"),
          (({"p": True}, "1"),), unwritten=(({"p": True, "t": {}}, "no bits do not tell that it is there"),)),
    # a bound that is reached does not say that an element is not there
    Coded("22.5.4.3", _ONWARD,
          ((chained(7, True), "1" * 8), (chained(63, True), "1" * 64)),
          unwritten=((chained(2, True), "does not tell the value from another one"),
                     (chained(64, True), "is within itself deeper than 64 levels")),
          unread=(("1" * 65 + "0" * 7, "is within itself deeper than 64 levels"),)),
    Coded("23.15.3.7", row("n #INT (0..7), v [#TAG(5)] #BOOL", f"t {{< REFERENCE:r >}} #TAG ::= {{ ENCODING-SPACE {_MOST} }}", "",
                           "v [t {< n >}] USE-SET"),
          (({"v": True}, "001 0101 1", {"n": 1, "v": True}),), read=(("010 00000101 1", {"n": 2, "v": True}),)),
)  # fmt: skip

_HANDLED = 'EXHIBITS HANDLE "kind" AT { 0..1 } AS '

#: Three elements that show in their first two bits which of them each is.
_KINDS = (
    f"#A ::= #INT (0..255) #B ::= #INT (0..255) #C ::= #INT (0..255) "
    f"a #A ::= {{ ENCODING {{ {_BYTE} ENCODING positive-int {_HANDLED} range:{{ low 0, high 1 }} }} }} "
    f"b #B ::= {{ ENCODING {{ {_BYTE} ENCODING positive-int {_HANDLED} number:2 }} }} "
    f"c #C ::= {{ ENCODING {{ {_BYTE} ENCODING positive-int {_HANDLED} bits:'11'B }} }} "
)  # fmt: skip

_BY_KIND = '{ PRESENCE DETERMINED BY handle HANDLE "kind" }'
_MORE = (
    "more #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF repetitions "
    'DETERMINED BY handle HANDLE "kind" } }'
)
_MIXED = 'mix #CONCATENATION ::= { ENCODING-SPACE CONCATENATION ORDER random HANDLE "kind" }'

#: Two integers and a list, told apart by the first bit of each, and a SEQUENCE whose component `a` is told by that.
_FIRST = 'EXHIBITS HANDLE "kind" AT { 0 } AS'
_MANY_A = (
    f"a #A ::= {{ ENCODING {{ ENCODING-SPACE SIZE 5 ENCODING positive-int {_FIRST} bits:'0'B }} }} b #B ::= {{ ENCODING {{ "
    f"ENCODING-SPACE SIZE 5 TRANSFORMS {{ {{ INT-TO-INT increment:16 }} }} ENCODING positive-int {_FIRST} bits:'1'B }} }} "
    f"{_MORE.replace('#REPETITION', '#SEQUENCE-OF')} "
)
_MAY_A = (
    f'{_MANY_A} there #OPTIONAL ::= {{ PRESENCE DETERMINED BY handle HANDLE "kind" }} load #Load ::= {{ ENCODE STRUCTURE {{ '
    "a USE-SET OPTIONAL-ENCODING there } WITH Dock } "
)
_TWO_TYPES = "A ::= INTEGER (0..15) B ::= INTEGER (0..15)"


def doubtful(first: str, text: str, encoded: str, objects: str = "") -> str:
    """The components `first`, and behind them one that may be absent and another, each of the bit that tells which of them it
    is: so an encoder reads back what it wrote (21.5.7)."""
    return dock(
        f"#Load ::= #CONCATENATION {{ {first}, o #One {_MAY}, z #Zero }} #There ::= #OPTIONAL there #There ::= {_BY_KIND} "
        f"#One ::= #INT (1) #Zero ::= #INT (0) one #One ::= {{ ENCODING {{ ENCODING-SPACE SIZE 1 ENCODING positive-int "
        f"{_FIRST} number:1 }} }} zero #Zero ::= {{ ENCODING {{ ENCODING-SPACE SIZE 1 ENCODING positive-int {_FIRST} "
        f"number:0 }} }} {_LINE} {text} load #Load ::= {{ ENCODE STRUCTURE {{ {encoded} o one OPTIONAL-ENCODING there "
        f"STRUCTURED WITH line }} WITH Dock }}",
        f"load | one | zero | line {objects}",
    )  # fmt: skip


HANDLES = (
    Coded("22.9.3.1", dock(f"#Load ::= #A {_KINDS}", "a"), ((5, "00000101"), (100, "01100100")),
          ((128, "its handle is 2, none of its values"),)),
    Coded("22.10.4.3", dock(f"#Load ::= #CONCATENATION {{ a #A, b #B, c #C }} {_KINDS} mix #CONCATENATION ::= {{ "
                            "ENCODING-SPACE CONCATENATION ORDER random HANDLE \"kind\" }", "a | b | c | mix"),
          (({"a": 5, "b": 130, "c": 200}, "00000101 10000010 11001000"),),
          (({"a": 130, "b": 130, "c": 200}, "none of its values"),),
          (("00000101 00000110 11001000", "stands twice"), ("00000101 10000010", "its space of 24 bits is longer than the encoding")),
          (("11001000 00000101 10000010", {"a": 5, "b": 130, "c": 200}),)),
    Coded("22.10.4.4", dock(f"#Load ::= #CONCATENATION {{ a #A, b #B }} {_KINDS} mix #CONCATENATION ::= {{ "
                            "ENCODING-SPACE CONCATENATION ORDER random HANDLE \"kind\" }", "a | b | mix"),
          (({"a": 5, "b": 130}, "00000101 10000010"),), unread=(("00000101 11000010", "#Load.b: no handle tells it"),)),
    # 22.10.1.2: the handle by which the components are told is no part of what tells the end of the space
    Coded("22.10.1.2", dock(f"#Load ::= #CONCATENATION {{ a #A, b #B }} {_KINDS} mix #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} "
                            f"DETERMINED BY container USING OUTER CONCATENATION ORDER random HANDLE \"kind\" }}", "a | b | mix"),
          (({"a": 5, "b": 130}, "00000101 10000010"),), (({"a": 130, "b": 130}, "none of its values"),),
          read=(("10000010 00000101", {"a": 5, "b": 130}),)),
    Coded("22.10.1.2", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Both }} #Both ::= #CONCATENATION {{ a #A, b #B }} {_KINDS} "
                            f"mix {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r CONCATENATION "
                            f"ORDER random HANDLE \"kind\" }} both {{< REFERENCE:r >}} #Both ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH mix "
                            f"{{< r >}} }} WITH Dock }} load #Load ::= {{ ENCODE STRUCTURE {{ s both {{< n >}} }} WITH Dock }}", "load | a | b"),
          (({"s": {"a": 5, "b": 130}}, "0010 00000101 10000010", {"n": 2, "s": {"a": 5, "b": 130}}),)),
    Coded("22.10.3.2", dock("#Load ::= #CONCATENATION { a [#TAG(5)] #INT (0..3), b [#TAG(2)] #INT (0..3) } t #TAG ::= { "
                            "ENCODING-SPACE SIZE 3 } line #CONCATENATION ::= { ENCODING-SPACE CONCATENATION ORDER tag }",
                            "t | line"), (({"a": 1, "b": 3}, "010 11 101 01"),)),
    Coded("22.5.3.5", row(f"a #A {_MAY}, b #B {_MAY}, c #C", f"{_KINDS} #There ::= #OPTIONAL there #There ::= {{ PRESENCE "
                          "DETERMINED BY handle HANDLE \"kind\" }", "a | b | c | there"),
          (({"a": 5, "b": 130, "c": 200}, "00000101 10000010 11001000"), ({"b": 130, "c": 200}, "10000010 11001000"),
           ({"a": 5, "c": 200}, "00000101 11001000"), ({"c": 200}, "11001000"))),
    Coded("22.7.4.8", dock(f"#Load ::= #CONCATENATION {{ l #REPETITION {{ #A }}, b #B }} {_KINDS} line #CONCATENATION ::= {{ "
                           "ENCODING-SPACE } more #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE "
                           "variable-with-determinant MULTIPLE OF repetitions DETERMINED BY handle HANDLE \"kind\" } }",
                           "a | b | line | more"),
          (({"l": [1, 100], "b": 130}, "00000001 01100100 10000010"), ({"l": [], "b": 130}, "10000010"))),
    # what follows the structure around may show the same handle: an encoder reads back what it wrote
    Coded("21.5.7", dock(f"#Load ::= #CONCATENATION {{ s #Box, c #A }} #Box ::= #CONCATENATION {{ n #INT (0..1), x #INT (0..1), a #A "
                         f"{_MAY} }} {_KINDS} "
                         "#There ::= #OPTIONAL there #There ::= { PRESENCE DETERMINED BY handle HANDLE \"kind\" } line #CONCATENATION ::= "
                         "{ ENCODING-SPACE } bit {< REFERENCE:r >} #INT ::= { ENCODING { ENCODING-SPACE SIZE variable-with-determinant "
                         "USING r ENCODING positive-int } } box #Box ::= { ENCODE STRUCTURE { x bit {< n >} } WITH Now } Now #ENCODINGS "
                         "::= { a | there | line } COMPLETED BY PER-BASIC-UNALIGNED", "a | box | line"),
          (({"s": {"x": 1, "a": 5}, "c": 7}, "1 1 00000101 00000111", {"s": {"n": 1, "x": 1, "a": 5}, "c": 7}),),
          (({"s": {"x": 1}, "c": 7}, "the encoding does not tell the value"),)),
    # what an encoder sets in an alternative or an element is given by nobody, and is no other value when it reads it back
    Coded("21.3.4", doubtful("n #INT (0..1), c #ALTERNATIVES { a #INT (0..7), b #INT (0..7) }, s #BITS",
                             f"which {{< REFERENCE:r >}} #ALTERNATIVES ::= {{ ALTERNATIVE USING r }} text {{< REFERENCE:r >}} #BITS ::= {{ "
                             f"REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} USING r }} }}", "c which {< n >}, s text {< c.a >},"),
          (({"c": ("a", MISSING), "s": BitString(b"\xc0", 6), "o": 1, "z": 0}, "0 010 11 1 0",
            {"n": 0, "c": ("a", 2), "s": BitString(b"\xc0", 6), "o": 1, "z": 0}),
           ({"c": ("a", MISSING), "s": BitString(b"\xc0", 6), "z": 0}, "0 010 11 0",
            {"n": 0, "c": ("a", 2), "s": BitString(b"\xc0", 6), "z": 0}),
           ({"c": ("a", 2), "s": BitString(b"\xc0", 6), "z": 0}, "0 010 11 0",
            {"n": 0, "c": ("a", 2), "s": BitString(b"\xc0", 6), "z": 0})),
          (({"c": ("a", 3), "s": BitString(b"\xc0", 6), "z": 0}, "the value given is 3, and what it tells is 2"),)),
    Coded("21.3.4", doubtful("l #List", f"#List ::= #REPETITION {{ more #BOOL }} list #List ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH "
                             f"flags {{< more >}} }} WITH Dock }} flags {{< REFERENCE:r >}} #REPETITION ::= {{ REPETITION-ENCODING {{ "
                             f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING r }} }}", "", "| list"),
          (({"l": [MISSING, MISSING], "z": 0}, "1 0 0", {"l": [True, False], "z": 0}), ({"l": [True, False], "z": 0}, "1 0 0")),
          (({"l": [MISSING, True], "z": 0}, "the value given is True, and what it tells is False"),)),
    # nor is what a type has that nobody gives, while a structure that nobody gives has nothing in it
    Coded("21.5.7", doubtful("h #Two, n #Four", "", ""),
          (({"z": 0}, "0 0", {"h": {}, "n": NULL, "z": 0}), ({"h": {"a": True}, "o": 1, "z": 0}, "11 1 0", {"h": {"a": True}, "n": NULL,
                                                                                                       "o": 1, "z": 0})),
          types="Two ::= SEQUENCE { a BOOLEAN OPTIONAL } Four ::= NULL"),
    Coded("21.5.7", dock(f"#Load ::= #CONCATENATION {{ h #Head, p #NUL }} #Head ::= #CONCATENATION {{ o #INT {_OF} }} there #OPTIONAL ::= "
                         f"{_BY_KIND} one #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 1 ENCODING positive-int {_FIRST} number:1 }} }} {_LINE} "
                         f"head #Head ::= {{ ENCODE STRUCTURE {{ o USE-SET OPTIONAL-ENCODING there STRUCTURED WITH line }} WITH Inner }} "
                         f"Inner #ENCODINGS ::= {{ one | line }} COMPLETED BY PER-BASIC-UNALIGNED "
                         f"mark #NUL ::= {{ ENCODING-SPACE SIZE 1 NULL-PATTERN bits:'1'B }}", "head | mark | line"),
          (({"h": {"o": 1}}, "1 1", {"h": {"o": 1}, "p": NULL}),),
          (({}, "does not tell the value from another one"), ({"h": {}}, "does not tell the value from another one"))),
    # an encoding with no bit where the handle has one
    Coded("22.9.3.1", after("#INT", f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int EXHIBITS HANDLE \"kind\" AT {{ 1 "
                                    f"}} AS number:1 }}"),
          (({"v": 3}, "010 11", {"n": 2, "v": 3}),), (({"v": 1}, "has no bit at position 1 of its handle"), ({"v": 2}, "its handle is 0"))),
    # 22.9.1.9: a tag shows its own number
    Coded("22.9.1.9", dock("#Load ::= #ALTERNATIVES { a [#TAG(2)] #BOOL, b [#TAG(5)] #INT (0..7) } t #TAG ::= { ENCODING-SPACE SIZE 4 "
                           "EXHIBITS HANDLE \"kind\" AT { 1..3 } AS tag:any } load #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle "
                           "HANDLE \"kind\" }",
                           "t | load"), ((("a", True), "0010 1"), (("b", 6), "0101 110")), unread=(("0011 1", "no handle tells its "
                                   "alternative"),)),
    # 22.10.4: what may be absent, and what stands behind them all
    Coded("22.10.4.3", dock(f"#Load ::= #CONCATENATION {{ s #Box, d #A }} #Box ::= #CONCATENATION {{ a #A, b #B {_MAY}, c #C }} {_KINDS} "
                            f"#There ::= #OPTIONAL there #There ::= {_BY_KIND} {_MIXED} box #Box ::= {{ ENCODE STRUCTURE {{ b USE-SET "
                            f"OPTIONAL-ENCODING there "
                            "STRUCTURED WITH mix } WITH Now } Now #ENCODINGS ::= { a | b | c } COMPLETED BY PER-BASIC-UNALIGNED", "a | box"),
          (({"s": {"a": 5, "b": 130, "c": 200}, "d": 7}, "00000101 10000010 11001000 00000111"),),
          (({"s": {"a": 5, "c": 200}, "d": 7}, "the encoding does not tell the value: #Load.s.a stands twice"),),
          read=(("11001000 10000010 00000101 00000111", {"s": {"a": 5, "b": 130, "c": 200}, "d": 7}),)),
    Coded("22.10.4.3", dock(f"#Load ::= #CONCATENATION {{ a #A, b #B {_MAY}, c #C }} {_KINDS} #There ::= #OPTIONAL there #There ::= "
                            f"{_BY_KIND} {_MIXED}",
                            "a | b | c | there | mix"),
          (({"a": 5, "b": 130, "c": 200}, "00000101 10000010 11001000"), ({"a": 5, "c": 200}, "00000101 11001000"))),
    # 22.9.2.3: the handle stands behind the alignment that is before the element
    Coded("22.9.2.3", row(f"p #BOOL, a #A {_MAY}, c #C", f"{_KINDS} #There ::= #OPTIONAL there #There ::= {{ ALIGNED TO NEXT nibble "
                                                         f"PADDING one PRESENCE "
                          "DETERMINED BY handle HANDLE \"kind\" }", "a | c | there"),
          (({"p": True, "a": 5, "c": 200}, "1 111 00000101 11001000"), ({"p": True, "c": 200}, "1 111 11001000"))),
    Coded("22.9.2.3", dock(f"#Load ::= #CONCATENATION {{ p #BOOL, v #ALTERNATIVES {{ a #A, b #B }} }} "
                           f"{_KINDS.replace('{ ENCODING {', '{ ENCODING { ALIGNED TO nibble PADDING one')} "
                           "how #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }", "a | b | how"),
          (({"p": True, "v": ("a", 5)}, "1 111 00000101"), ({"p": False, "v": ("b", 130)}, "0 111 10000010"))),
    # 22.5.3.6, 21.5.7: the handle tells the presence, and the pointer has to agree
    Coded("22.3.3.1", row(f"n #INT (0..15), a #A {_MAY}, c #C", f"{_KINDS} {_THERE} {{ START-POINTER r PRESENCE DETERMINED BY handle "
                          f"HANDLE \"kind\" }}",
                          "a | c", "a USE-SET OPTIONAL-ENCODING there {< n >}"),
          (({"a": 5, "c": 200}, "0100 00000101 11001000", {"n": 4, "a": 5, "c": 200}), ({"c": 200}, "0000 11001000", {"n": 0, "c": 200})),
          unread=(("0100 11001000", "it is absent, and its pointer leads somewhere"),)),
    # 17.6.5: the handle of an object that has a decoder of its own is that which both have
    Coded("17.6.5", dock(f"#Load ::= #ALTERNATIVES {{ a #A, b #B }} {_KINDS} either #A ::= {{ ENCODE-DECODE {{ ENCODE WITH First }} DECODE "
                         f"AS IF {{ ENCODE WITH "
                         "Second } } First #ENCODINGS ::= { a } Second #ENCODINGS ::= { wide } wide #A ::= { ENCODING { ENCODING-SPACE "
                         "SIZE 16 ENCODING positive-int "
                         f"{_HANDLED} range:{{ low 0, high 1 }} }} }} how #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY handle HANDLE "
                         f"\"kind\" }}",
                         "either | b | how"), unwritten=((("d", 5), "no alternative"),), unread=(("00000101", "longer than the encoding"),),
          read=(("00000000 00000101", ("a", 5)),)),
    # 21.5.7: whatever may follow, up to the first that always does
    Coded("21.5.7", row(f"a #A {_MAY}, b #B {_MAY}, c #C", f"{_KINDS} #There ::= #OPTIONAL there #There ::= {{ PRESENCE DETERMINED BY "
                                                           f"handle HANDLE \"kind\" }}", "a | b | c | there"),
          (({"a": 5, "b": 130, "c": 200}, "00000101 10000010 11001000"), ({"c": 200}, "11001000"), ({"b": 130,
                  "c": 200}, "10000010 11001000"))),
    # 22.7.4.9, 25.3.4: what is left behind the last element is no element
    Coded("22.7.3.3", dock("#Load ::= #REPETITION { #ALTERNATIVES { a #One, b #Two } } #One ::= #INT (0..15) #Two ::= #INT (4..7) one #One "
                           "::= { ENCODING { ENCODING-SPACE SIZE 5 ENCODING positive-int EXHIBITS HANDLE \"kind\" AT { 0 } AS bits:'0'B } "
                           "} two #Two ::= { ENCODING { ENCODING-SPACE SIZE 3 ENCODING positive-int EXHIBITS HANDLE \"kind\" AT { 0 } AS "
                           "bits:'1'B } } either #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" } all #REPETITION "
                           "::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING "
                           "OUTER } }",
                           "one | two | either | all"),
          (([("a", 5)], "00101 000"), ([("b", 5), ("a", 9)], "101 01001"), ([], "")), (([("b", 5)], "does not tell the value from another "
                  "one"),)),
    # 21.5.7: a DEFAULT that is absent, as its handle is not there
    Coded("21.5.7", dock(f"{_ROW} a #A ::= {{ ENCODING {{ ENCODING-SPACE SIZE 8 ENCODING positive-int EXHIBITS HANDLE \"kind\" AT {{ 0 }} "
                         f"AS bits:'0'B }} }} b #B ::= {{ ENCODING {{ ENCODING-SPACE SIZE 8 ENCODING "
                         "positive-int EXHIBITS HANDLE \"kind\" AT { 0 } AS bits:'1'B } } there #OPTIONAL ::= { PRESENCE DETERMINED BY "
                         "handle HANDLE \"kind\" }", "line | a | b | there"),
          (({"b": 130}, "10000010", {"a": 5, "b": 130}), ({"a": 5, "b": 130}, "10000010"), ({"a": 9, "b": 130}, "00001001 10000010")),
          types="A ::= INTEGER (0..255) B ::= INTEGER (0..255) Load ::= SEQUENCE { a A DEFAULT 5, b B }"),
    # what PER's own object for a SEQUENCE has behind a component that a handle tells, or behind a list that one ends
    Coded("21.5.7", dock(_MAY_A, "load | a | b"), (({"a": 5, "b": 9}, "00101 11001"), ({"b": 9}, "11001")), types=f"{_TWO_TYPES} Load ::= SEQUENCE {{ a A OPTIONAL, b B }}"),
    Coded("21.5.7", dock(_MAY_A, "load | a | b"), (({"a": 5, "b": 9, "c": 1}, "1 00101 11001 1"), ({"b": 9}, "0 11001"), ({"b": 9, "c": 0}, "1 11001 0")),
          types=f"{_TWO_TYPES} Load ::= SEQUENCE {{ a A OPTIONAL, b B, c INTEGER (0..1) OPTIONAL }}"),
    Coded("21.7.10", dock(_MANY_A, "more | a | b"),
          (({"l": [5, 6], "b": 9}, "00101 00110 11001"), ({"l": [], "b": 9}, "11001")), types=f"{_TWO_TYPES} Load ::= SEQUENCE {{ l SEQUENCE OF A, b B }}"),
    Coded("21.7.10", dock(_MANY_A, "more | a | b"),
          (({"x": True, "l": [5, 6], "b": 9}, "1 1 0000000 1 00000010 00101001 10110010"),), types=f"{_TWO_TYPES} Load ::= SEQUENCE {{ x BOOLEAN, ..., [[ l SEQUENCE OF A, b B ]] }}"),
)  # fmt: skip


def listed(
    syntax: str, element: str = "#INT (0..15)", size: str = "", rest: str = "PER-BASIC-UNALIGNED"
) -> str:
    """The class #Item, a list, and its object, which has a REFERENCE for that of the repetition."""
    return (
        f"#Item ::= #REPETITION {{ {element} }} {size} how {{< REFERENCE:r >}} #REPETITION ::= {{ REPETITION-ENCODING {{ "
        f"{syntax} }} }} item {{< REFERENCE:r >}} #Item ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH how {{< r >}} }} WITH "
        f"{rest} }}"
    )


def several(
    syntax: str, element: str = "#INT (0..15)", size: str = "", more: str = "", objects: str = ""
) -> str:
    """A list, by an object that refers to nothing."""
    objects = f"load | {objects}" if objects else "load"
    return dock(
        f"#Load ::= #REPETITION {{ {element} }} {size} load #REPETITION ::= {{ REPETITION-ENCODING {{ {syntax} }} }} "
        f"{more}",
        objects,
    )


_IN_ALL = (
    "SIZE variable-with-determinant MULTIPLE OF repetitions DETERMINED BY container USING OUTER"
)

LISTS = (
    # 22.7: what tells the end of a repetition
    Coded("22.7.3.2", several(f"REPETITION-SPACE SIZE 3 {_AS}"), (([1, 2, 3], "0001 0010 0011"),),
          (([1, 2], "2 elements stand where 3 do"),), (("0001 0010", "its space of 12 bits is longer than the encoding"),)),
    Coded("22.7.3.2", several(f"REPETITION-SPACE SIZE 3 {_AS}", size="(SIZE (2..4))"), (([1, 2, 3], "0001 0010 0011"),),
          (([1, 2, 3, 4], "4 elements stand where 3 do"),)),
    Coded("22.7.4.3", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE SIZE variable-with-determinant {_AS} DETERMINED BY "
                          "field-to-be-used USING r", size="(SIZE (2))"), "", "v item {< n >}"),
          (({"n": 2, "v": [1, 2]}, "010 0001 0010"),), (({"n": 3, "v": [1, 2]}, "what tells it says 3, and it is 2"),),
          (("011 0001 0010 0011", "3 elements are outside the bounds of its class"),)),
    Coded("22.7.3.1", several("REPETITION-SPACE SIZE 2 MULTIPLE OF octet VALUE-PADDING JUSTIFIED left:0 POST-PADDING one "
                              f"{_FREE}", size="(SIZE (3))"), (([1, 2, 3], "0001 0010 0011 1111"),)),
    Coded("22.7.3.1", several("REPETITION-SPACE SIZE 2 MULTIPLE OF octet", size="(SIZE (4))"),
          (([1, 2, 3, 4], "0001 0010 0011 0100"),)),
    Coded("22.7.3.1", several("REPETITION-SPACE SIZE 2 MULTIPLE OF octet", size="(SIZE (0..4))"),
          (([1, 2, 3, 4], "0001 0010 0011 0100"),), (([1, 2, 3], "4 bits of its space are unused, and no VALUE-PADDING"),)),
    Coded("21.7.11", several(f"REPETITION-SPACE SIZE variable-with-determinant {_AS} DETERMINED BY not-needed",
                             size="(SIZE (2))"), (([1, 2], "0001 0010"),), (([1], "1 elements are outside the bounds"),)),
    Coded("23.14.2.6", several(f"REPETITION-SPACE SIZE self-delimiting-values {_AS}", size="(SIZE (2))"),
          (([1, 2], "0001 0010"),)),
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} {_AS} USING r"), "", "v item {< n >}"),
          (({"v": [1, 2]}, "010 0001 0010", {"n": 2, "v": [1, 2]}), ({"v": []}, "000", {"n": 0, "v": []})),
          (({"v": [1] * 8}, "8 outside the constrained range 0..7"), ({"v": 5}, "expected a list")),
          (("011 0001 0010", "its space of 12 bits is longer than the encoding"),)),
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} {_AS} USING r", size="(SIZE (1..3))"),
                          "", "v item {< n >}"),
          (({"v": [1, 2]}, "010 0001 0010", {"n": 2, "v": [1, 2]}),), (({"v": []}, "0 elements are outside the bounds"),),
          (("100 0001 0001 0001 0001", "4 elements are outside the bounds"), ("000", "0 elements are outside"))),
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} MULTIPLE OF nibble USING r",
                          "#CONCATENATION { n #INT (0..15), m #INT (0..15) }"), "", "v item {< n >}"),
          (({"v": [{"n": 1, "m": 2}]}, "010 0001 0010", {"n": 2, "v": [{"n": 1, "m": 2}]}),),
          unread=(("001 0001 0010", "truncated encoding"),)),
    Coded("22.7.3.4", row("n #INT (0..255), l #Item", built("#SEQUENCE-OF", "#INT (0..15)", f"REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} "
                                                            "MULTIPLE OF octet USING r }"), "", "l item {< n >}"),
          (({"l": [1, 2, 3, 4]}, "00000010 0001 0010 0011 0100", {"n": 2, "l": [1, 2, 3, 4]}), ({"l": []}, "00000000", {"n": 0, "l": []})),
          (({"l": [1]}, "4 bits of its space are unused"),), (("00000001 0001", "is longer than the encoding"),)),
    # as many elements as the class says, however much the space is
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} MULTIPLE OF octet USING r", size="(SIZE (4))"),
                          "", "v item {< n >}"), (({"v": [1, 2, 3, 4]}, "010 0001 0010 0011 0100", {"n": 2, "v": [1, 2, 3, 4]}),)),
    Coded("22.7.3.5", row("n #INT (0..7), u #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} MULTIPLE OF octet USING "
                          "r VALUE-PADDING JUSTIFIED left:0 UNUSED BITS USING u").replace("REFERENCE:r >", "REFERENCE:r, REFERENCE:u >")
                          .replace("{< r >}", "{< r, u >}"), "", "v item {< n, u >}"),
          (({"v": [1, 2, 3]}, "010 100 0001 0010 0011 0000", {"n": 2, "u": 4, "v": [1, 2, 3]}),
           ({"v": [1, 2]}, "001 000 0001 0010", {"n": 1, "u": 0, "v": [1, 2]}))),
    Coded("22.7.3.7", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} {_AS} DETERMINED BY field-to-be-used "
                          "USING r DECODER-TRANSFORMS { { INT-TO-INT increment:1 } }"), "", "v item {< n >}"),
          (({"n": 1, "v": [1, 2]}, "001 0001 0010"),), (({"n": 2, "v": [1, 2]}, "what tells it says 3, and it is 2"),)),
    Coded("22.7.3.9", dock("#Load ::= #REPETITION { #CONCATENATION { v #INT (0..7), more #BOOL } } how {< REFERENCE:f >} "
                           f"#REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY "
                           "flag-to-be-set USING f } } load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH how {< more >} } "
                           "WITH PER-BASIC-UNALIGNED }", "load"),
          (([{"v": 1}, {"v": 2}], "001 1 010 0", [{"v": 1, "more": True}, {"v": 2, "more": False}]),),
          (([], "no element with a flag"), ([{"v": 1, "more": True}], "the value given is True, and what it tells is False")),
          (("001 1", "truncated encoding"),)),
    Coded("22.7.3.9", dock("#Load ::= #REPETITION { #CONCATENATION { v #INT (0..7), last #INT (0..3) } } how {< REFERENCE:f "
                           f">}} #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY "
                           "flag-to-be-used USING f DECODER-TRANSFORMS { { INT-TO-BOOL FALSE-IS { 3 } } } } } load #Load ::= { "
                           "ENCODE STRUCTURE { STRUCTURED WITH how {< last >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (([{"v": 1, "last": 0}, {"v": 2, "last": 3}], "001 00 010 11"),),
          (([{"v": 1, "last": 0}], "what tells it says True, and it is False"), ([{"v": 1}], "no value is given"))),
    Coded("22.7.3.6", several("REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF repetitions DETERMINED BY "
                              "container USING OUTER", "#INT (0..255)"),
          (([1, 2], "00000001 00000010"), ([], "")), unread=()),
    Coded("22.7.3.6", several("REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER", "#BOOL"),
          (([True] * 8, "1" * 8),), (([True] * 7, "does not tell the value from another one"),)),
    Coded("22.7.3.6", several("REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER", "#NUL"),
          (([], ""),), (([NULL], "does not tell elements of no bits"),)),
    # behind the last element that there can be stands what #OUTER adds, and nothing else
    Coded("25.3.4", several("REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER", "#INT (0..3)",
                            "(SIZE (0..3))"),
          (([1, 2, 3], "01 10 11 00"), ([], "")), (([1, 2], "does not tell the value from another one"),),
          (("01 10 11 01", "more than 3 elements are outside the bounds"),)),
    Coded("25.2.3", several(f"ALIGNED TO NEXT octet REPETITION-SPACE {_VARIES} DETERMINED BY container USING OUTER ALIGNMENT aligned",
                            "#INT (0..3)", more="fill #OUTER ::= { PADDING MULTIPLE OF nibble POST-PADDING one }", objects="fill"),
          (([1], "01 11"), ([1, 2], "01 000000 10 11")), unread=(("01 000000 10 01", "the encoding ends within it"),)),
    Coded("22.7.3.12", several("REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY pattern PATTERN bits:'1111'B"),
          (([1, 2], "0001 0010 1111"), ([], "1111")), (([1, 15], "the pattern that ends it stands where an element begins"),),
          (("0001 0010", "truncated encoding"),)),
    Coded("22.7.3.12", dock("#Load ::= #CONCATENATION { l #REPETITION { #BOOL }, b #BOOL } more #REPETITION ::= { "
                            "REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY pattern "
                            "PATTERN bits:'00'B } }", "more"),
          (({"l": [True, False, True], "b": True}, "1 0 1 00 1"),),
          (({"l": [True, False], "b": True}, "the pattern that ends it stands"),)),
    Coded("23.14.3.3", several(f"ALIGNED TO nibble PADDING one REPETITION-SPACE SIZE 2 {_AS} ALIGNMENT aligned", "#INT (0..7)"),
          (([1, 2], "001 1 010"),)),
    Coded("22.12.3", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} MULTIPLE OF octet USING r "
                          "BIT-REVERSAL reverse-half-units"), "", "v item {< n >}"),
          (({"v": [1, 2, 3, 4]}, "010 0010 0001 0100 0011", {"n": 2, "v": [1, 2, 3, 4]}),)),
    Coded("23.14.3.3", dock("#Load ::= #REPETITION { #Item } (SIZE (2)) " + item("ENCODING { ALIGNED TO octet PADDING one ENCODING-SPACE "
            "SIZE 3 ENCODING positive-int }", "#INT (0..7)") + " load #REPETITION ::= { REPETITION-ENCODING { ALIGNED TO "
                            f"nibble REPETITION-SPACE SIZE 2 {_AS} ALIGNMENT aligned }} }}", "load | item"),
          (([1, 2], "001 0 1111 010"),), unread=(("001", "#Load: the encoding ends within it"),)),
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} {_AS} USING r", size="(SIZE (2))"), "",
                          "v item {< n >}"), (({"v": [1, 2]}, "010 0001 0010", {"n": 2, "v": [1, 2]}),),
          unread=(("011 0001 0010 0011", "3 elements"),)),
    # elements of no bits: a number tells them, the end of a space does not
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_VARIES} {_AS} USING r", "#NUL"), "", "v item {< n >}"),
          (({"v": [NULL, NULL]}, "010", {"n": 2, "v": [NULL, NULL]}),)),
    Coded("22.7.3.6", several(f"REPETITION-SPACE {_IN_ALL}", "#NUL"), unread=(("00000000", "does not tell elements of no bits"),)),
    Coded("22.7.3.6", several(f"REPETITION-SPACE {_IN_ALL}", "#INT (0..255)", "(SIZE (0..2))"), (([1, 2], "00000001 00000010"),),
          (([1, 2, 3], "3 elements are outside the bounds"),),
          (("00000001 00000010 00000011", "more than 2 elements are outside the bounds"),)),
    Coded("22.7.2.8", dock("#Load ::= #CONCATENATION { l #REPETITION { #INT (0..255) }, b #INT (0..255) } some #REPETITION ::= { "
                           f"REPETITION-ENCODING {{ REPETITION-SPACE {_IN_ALL} }} }}", "some"),
          unwritten=(({"l": [1], "b": 2}, "stands behind what its end ends"),)),
    # what follows the structure around may show the handle of an element
    Coded("22.7.4.8", dock(f"#Load ::= #CONCATENATION {{ s #Box, c #A }} #Box ::= #CONCATENATION {{ l #REPETITION {{ #A }} }} {_KINDS} "
                           "more #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF "
                           "repetitions DETERMINED BY handle HANDLE \"kind\" } }", "a | more"),
          unwritten=(({"s": {"l": [1]}, "c": 2}, "the encoding does not tell the value"),)),
    # 22.7.2.7: the flag is in every element
    Coded("22.7.2.7", dock("#Load ::= #REPETITION { #SEQUENCE { p #BOOL, more #BOOL OPTIONAL-ENCODING #OPTIONAL } } how {< REFERENCE:f >} "
                           f"#REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-used USING f }} "
                           f"}} "
                           "load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH how {< more >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (([{"p": True, "more": True}, {"p": False, "more": False}], "1 1 1 1 0 0"),),
          (([{"p": True, "more": True}, {"p": False}], "what tells it does not stand before it"),),
          (("1 1 1 0 0", "what tells it does not stand before it"),)),
    # 22.12.3: a space that is measured by its elements is one unit
    Coded("22.12.2.3", several(f"REPETITION-SPACE {_IN_ALL} BIT-REVERSAL reverse-bits-in-units", "#INT (0..255)"),
          (([1, 2], "01000000 10000000"), ([], ""))),
    # 22.8: what is told of the unused bits
    Coded("22.8.4.3", row("n #INT (0..7), u #INT (0..15), v #Item", listed(f"REPETITION-SPACE {_VARIES} MULTIPLE OF octet USING "
                          "r VALUE-PADDING JUSTIFIED left:3 PRE-PADDING one UNUSED BITS USING u").replace("REFERENCE:r >", "REFERENCE:r, "
                                  "REFERENCE:u >")
                          .replace("{< r >}", "{< r, u >}"), "", "v item {< n, u >}"),
          (({"v": [1]}, "001 0100 111 0001 0", {"n": 1, "u": 4, "v": [1]}),),
          (({"v": [1, 2, 3, 4]}, "JUSTIFIED sets 3 bits aside, where 0 are unused"),),
          (("001 1001 111 0001 0", "more bits are unused than its space has"),
           ("001 0010 111 0001 0", "2 bits are unused, where JUSTIFIED sets 3 aside"),
           ("001 0101 111 0001 0", "PER: truncated encoding"))),
    # one field, two lists
    Coded("21.3.4", row("n #INT (0..7), v #Item, w #Item", listed(f"REPETITION-SPACE {_VARIES} {_AS} USING r", "#BOOL"), "",
                        "v item {< n >}, w item {< n >}"),
          (({"v": [True], "w": [False]}, "001 1 0", {"n": 1, "v": [True], "w": [False]}),),
          (({"v": [True], "w": []}, "one field is set to 1 and to 0"),)),
    Coded("22.7.3.2", several(f"REPETITION-SPACE SIZE 3 {_AS}"), (([1, 2, 3], "0001 0010 0011"),), (([1, 2], "2 elements stand where 3 "
            "do"),)),
    # 22.12: the bits of a space that has an end of its own
    Coded("22.12.3", several("REPETITION-SPACE SIZE 2 MULTIPLE OF octet BIT-REVERSAL reverse-bits-in-units", "#INT (0..15)"),
          (([1, 2, 3, 4], "01001000 00101100"),), (([1, 2, 3], "4 bits of its space are unused, and no VALUE-PADDING says how"),)),
    Coded("22.12.3", several("REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF nibble DETERMINED BY container USING OUTER "
                             "BIT-REVERSAL reverse-bits-in-units",
                             "#INT (0..15)"), (([1, 2], "1000 0100"),)),
    Coded("23.14.3.5", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE {_MOST} {_LEFT}", "#INT (0..3)", "(SIZE (1))"), "",
                           "v item {< n >}"),
          (({"v": [2]}, "001 1000", {"n": 1, "v": [2]}),), read=(("010 10000000", {"n": 2, "v": [2]}),)),
)  # fmt: skip


def text(
    cls: str, repeated: str, transforms: str = "", size: str = "", more: str = "", first: str = ""
) -> str:
    """A string by an object that refers to nothing."""
    transforms = f"TRANSFORMS {{ {transforms} }}" if transforms else ""
    return one(cls, f"{first} {transforms} REPETITION-ENCODING {{ {repeated} }} {more}", size)


_CHAR = "{ CHAR-TO-BITS AS iso10646 SIZE 8 }"
_FIXED = f"REPETITION-SPACE SIZE self-delimiting-values {_AS}"
_ENDED = "REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY "


def by_size(cls: str, size: str, first: str = "") -> str:
    """A string of a fixed size by its bits alone, one that may be empty up to the end of the encoding, and no other."""
    ways = f"{{ IF fixed-size {_FIXED} }}, {{ IF ub-with-zero-lb {_ENDED} container USING OUTER }}"
    return one(cls, f"{first} REPETITION-ENCODINGS {{ {ways} }}", size)


_THIRD = BitString(b"\xa0", 5)
_TURNED = "BIT-REVERSAL reverse-bits-in-units"


def spaced(
    cls: str, space: str, value, bits: str, more: str = "", first: str = ""
) -> tuple[Coded, ...]:
    """A list or a string of so many elements in a space of its own, which nothing has to tell, with a boolean behind it:
    both ways to say so, in units of the size that `space` begins with. What follows that says where the value leans."""
    unit, _, pads = space.partition(" ")
    return tuple(
        Coded("23.14.3.4", dock(
            f"#Load ::= #CONCATENATION {{ s {cls}, b #BOOL }} in-units {cls.split()[0]} ::= {{ {first} REPETITION-ENCODING {{ "
            f"REPETITION-SPACE {how.format(unit)} VALUE-PADDING JUSTIFIED {pads} {_FREE} {more} }} }}", "in-units"),
              (({"s": value, "b": True}, bits),))
        for how in _WHOLE
    )  # fmt: skip


def _tagged(size: str) -> str:
    """The object `box` for a structure of one component with a tag, whose value leans to the right in whole octets."""
    return (
        f"t {{< REFERENCE:r >}} #TAG ::= {{ ENCODING-SPACE {_VARIES} {size} }} box {{< REFERENCE:r >}} #Box ::= {{ ENCODE STRUCTURE {{ "
        "a [t {< r >}] USE-SET STRUCTURED WITH { ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF octet VALUE-PADDING "
        f"JUSTIFIED right:0 {_FREE} }} }} WITH PER-BASIC-UNALIGNED }}"
    )


def told_free(cls: str, space: str, value, bits: str, first: str = "") -> Coded:
    """And one whose unused bits the field `u` before it tells."""
    unit, _, pads = space.partition(" ")
    size = int(bits.split()[0], 2)
    return Coded("22.8.4.2", row(
        "u #INT (0..15), s #Item, b #BOOL",
        f"#Item ::= {cls} by {{< REFERENCE:r >}} {cls.split()[0]} ::= {{ {first} REPETITION-ENCODING {{ REPETITION-SPACE "
        f"{_WHOLE[0].format(unit)} VALUE-PADDING JUSTIFIED {pads} UNUSED BITS USING r }} }}", "", "s by {< u >}"),
          (({"s": value, "b": True}, bits, {"u": size, "s": value, "b": True}),))  # fmt: skip


#: Strings of eight bits and a null that the first two of them tell apart.
_KIND = 'EXHIBITS HANDLE "kind" AT { 0..1 } AS number:'
_SHOWN = (
    f"a #OCTETS ::= {{ REPETITION-ENCODING {{ {_FIXED} }} {_KIND}0 }} b #BITS ::= {{ REPETITION-ENCODING {{ {_FIXED} }} {_KIND}1 }} "
    f"c #CHARS ::= {{ TRANSFORMS {{ {_CHAR} }} REPETITION-ENCODING {{ {_FIXED} }} {_KIND}2 }} "
    f"n #NUL ::= {{ ENCODING-SPACE NULL-PATTERN bits:'11001100'B {_KIND}3 }}"
)

STRINGS = (
    # 23.2: a bitstring
    Coded("23.2.4.2", text("#BITS", _FIXED, size="(SIZE (5))"), ((BitString(b"\xa8", 3), "10101"),),
          ((BitString(b"\xa0", 4), "4 elements are outside the bounds"), (b"\xa0", "a BitString is needed")),
          (("1010", "its space of 5 bits is longer than the encoding"),)),
    Coded("23.2.4.2 a", text("#BITS", _FIXED, size="(SIZE (5))", first="VALUE-REVERSAL TRUE"),
          ((BitString(b"\xc0", 3), "00011"),)),
    Coded("23.2.4.2 c", text("#BITS", _FIXED, "{ BIT-TO-BITS ZERO-PATTERN bits:'01'B ONE-PATTERN bits:'10'B }", "(SIZE (3))"),
          ((BitString(b"\xa0", 5), "10 01 10"),), unread=(("10 11 10", "'11' is not in the list"),)),
    Coded("23.2.4.2 c", text("#BITS", _FIXED, "{ BIT-TO-BITS ZERO-PATTERN bits:'0'B ONE-PATTERN bits:'101'B }", "(SIZE (3))"),
          ((BitString(b"\xa0", 5), "101 0 101"),), unread=(("101 0 11", "has the code that stands here"),)),
    Coded("22.7.3.12", text("#BITS", _ENDED + "pattern PATTERN bits:'00000000'B"),
          ((BitString(b"\xa8", 3), "10101 00000000"), (BitString(b"", 0), "00000000")),
          ((BitString(b"\xa0", 4), "the pattern that ends it stands"),)),
    # 23.9: an octet string
    Coded("23.9.4.2", text("#OCTETS", _FIXED, size="(SIZE (2))"), ((b"\x01\x02", "00000001 00000010"),),
          ((b"\x01", "1 elements are outside"), ("a", "bytes are needed"))),
    Coded("23.9.4.2 a", text("#OCTETS", _FIXED, size="(SIZE (2))", first="VALUE-REVERSAL TRUE"),
          ((b"\x01\x02", "00000010 00000001"),)),
    Coded("23.9.4.2 c", text("#OCTETS", _FIXED, "{ BITS-TO-COMPOSITE-BITS }, { BIT-TO-BITS ZERO-PATTERN bits:'1'B ONE-PATTERN "
                             "bits:'0'B }, { COMPOSITE-BITS-TO-BITS }, { BITS-TO-BITS SOURCE-LIST { 'F0'H, '00'H } RESULT-LIST { "
                             "'0'B, '10'B } }", "(SIZE (2))"),
          ((b"\x0f\xff", "0 10"), (b"\xff\x0f", "10 0")), ((b"\x0f\x0e", "is not in the list"),)),
    Coded("22.7.3.6", text("#OCTETS", _ENDED + "container USING OUTER"), ((b"\x01\x02", "00000001 00000010"), (b"", ""))),
    Coded("23.9.3.5", text("#OCTETS", _ENDED + "container USING OUTER", "{ BITS-TO-BITS SOURCE-LIST { '0'B, 'FF'H } RESULT-LIST { "
                           "'0000'B, '1111'B } }"), ((b"\xff\xff", "1111 1111"), (b"\xff", "1111 0000")), ((b"\0", "is not in the list"),),
          (("1111 0000 00000000", "'0000' stands for '0', which is no element of a string"),)),
    Coded("24.13.8", text("#OCTETS", _ENDED + "pattern PATTERN bits:'11111111'B", "{ BITS-TO-BITS SOURCE-LIST { '0000'B, '1111'B, "
                          "'00000001'B } RESULT-LIST { '00'B, '01'B, '10'B } }"), ((b"\1\1", "10 10 11111111"),),
          ((b"\x0f", "is not in the list"),), (("00 01 11111111", "'00' stands for '0000', which is no element of a string"),)),
    Coded("22.7.3.6", dock("#Load ::= #CONCATENATION { a #BOOL, v #OCTETS } o #OCTETS ::= { ALIGNED TO octet PADDING one "
                           f"REPETITION-ENCODING {{ {_ENDED} container USING OUTER }} }}", "o"),
          (({"a": True, "v": b"\x05"}, "1 1111111 00000101"), ({"a": True, "v": b""}, "1 1111111"))),
    # nor is what #OUTER adds an element that a string can have
    Coded("25.3.4", text("#BITS", _ENDED + "container USING OUTER", size="(SIZE (0..5))"),
          ((BitString(b"\xb0", 3), "10110 000"), (BitString(b"", 0), "")),
          ((BitString(b"\xb0", 4), "does not tell the value from another one"),),
          (("10110 001", "more than 5 elements are outside the bounds"),)),
    Coded("25.3.4", text("#CHARS", _ENDED + "container USING OUTER", "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\", \"c\" } BITS-LIST "
                         "{ '001'B, '010'B, '111'B } }"),
          (("a", "001 00000"), ("ab", "001 010 00"), ("cab", "111 001 010 0000000"), ("", "")),
          unread=(("001 00001", "is not in the list"), ("001 010 111 0000001", "is not in the list")), read=(("001 010 01", "ab"),)),
    # 23.4: a string of characters
    Coded("23.4.4.2", text("#CHARS", _ENDED + "pattern PATTERN bits:'00000000'B", _CHAR), (("ab", "01100001 01100010 00000000"),
          ("", "00000000")), (("a\0b", "the pattern that ends it stands"), ("\u0100", "256 does not fit into 8 bits"), (b"a", "a str is needed")),
          (("01100001 01100010", "ends within"),)),
    Coded("24.10.7", text("#CHARS", _FIXED, "{ CHAR-TO-BITS AS mapped CHAR-LIST { \"a\", \"b\", \"c\" } BITS-LIST { '0'B, "
                          "'10'B, '11'B } }", "(SIZE (3))"), (("cab", "11 0 10"),), (("cad", "'d' is not in the list"),)),
    Coded("22.9.3.1", text("#CHARS", _FIXED, _CHAR, "(SIZE (2))", 'EXHIBITS HANDLE "kind" AT { 0..2 } AS number:3'),
          (("ab", "01100001 01100010"),), (("Ab", "its handle is 2, none of its values"),)),
    Coded("23.2.4.2", text("#BITS", "ALIGNED TO 7 PADDING one REPETITION-SPACE SIZE self-delimiting-values MULTIPLE OF repetitions "
                                    "ALIGNMENT aligned", size="(SIZE (2))"), ((BitString(b"\x40", 6), "0 111111 1"),)),
    Coded("23.2.4.2", text("#BITS", "ALIGNED TO 7 PADDING one REPETITION-SPACE SIZE 8 ALIGNMENT aligned", size="(SIZE (2))"),
          ((BitString(b"\x40", 6), "0 111111 1"),)),
    Coded("22.8.3.4", dock("#Load ::= #CONCATENATION { s #BITS (SIZE (3)), b #BOOL } bits #BITS ::= { REPETITION-ENCODING { "
                           "REPETITION-SPACE "
                           f"SIZE 8 VALUE-PADDING JUSTIFIED left:1 POST-PADDING one {_FREE} }} }}", "bits"),
          (({"s": BitString(b"\xa0", 5), "b": True}, "0 101 1111 1"),)),
    # what has a size that the class fixes takes the units that hold it, and the bits that are left of them
    *spaced("#BITS (SIZE (3))", "octet left:0", _THIRD, "101 00000 1"),
    *spaced("#BITS (SIZE (3))", "octet left:2 PRE-PADDING one", _THIRD, "11 101 000 1"),
    *spaced("#BITS (SIZE (3))", "2 left:1 PRE-PADDING one", _THIRD, "1 101 1"),
    *spaced("#BITS (SIZE (3))", "nibble left:0", _THIRD, "110 001 110 000 1", "", "TRANSFORMS { { BIT-TO-BITS ZERO-PATTERN "
            "bits:'001'B ONE-PATTERN bits:'110'B } }"),
    *spaced("#OCTETS (SIZE (3))", "word16 left:0 POST-PADDING one", b"abc", "01100001 01100010 01100011 11111111 1"),
    *spaced("#OCTETS (SIZE (0))", "word16 left:0", b"", "1"),
    *spaced("#CHARS (SIZE (3))", "word16 left:3", "abc", "000 01100001 01100010 01100011 00000 1", "", f"TRANSFORMS {{ {_CHAR} }}"),
    *spaced("#REPETITION { #BOOL } (SIZE (3))", "octet left:2", [True, False, True], "00 101 000 1"),
    told_free("#BITS (SIZE (3))", "octet left:0", _THIRD, "0101 101 00000 1"),
    told_free("#BITS (SIZE (3))", "octet right:0", _THIRD, "0101 00000 101 1"),
    told_free("#BITS (SIZE (3))", "octet right:2 POST-PADDING one", _THIRD, "0101 000 101 11 1"),
    told_free("#OCTETS (SIZE (1))", "12 right:1", b"a", "0100 000 01100001 0 1"),
    told_free("#CHARS (SIZE (1))", "12 left:1", "a", "0100 0 01100001 000 1", f"TRANSFORMS {{ {_CHAR} }}"),
    told_free("#REPETITION { #BOOL } (SIZE (3))", "octet right:0", [True, False, True], "0101 00000 101 1"),
    # 21.4.6: where the sizes of the value and of its space are fixed, a value that leans to the right needs nothing either
    Coded("21.4.6", dock("#Load ::= #OCTETS (SIZE (2)) str #OCTETS ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE 24 "
                         f"VALUE-PADDING JUSTIFIED right:0 {_FREE} }} }}", "str"), ((b"ab", "00000000 01100001 01100010"),)),
    *spaced("#BITS (SIZE (3))", "octet right:0 PRE-PADDING one", _THIRD, "11111 101 1"),
    *spaced("#BITS (SIZE (3))", "octet right:2 PRE-PADDING one", _THIRD, "111 101 00 1"),
    *spaced("#REPETITION { #INT (0..15) } (SIZE (2))", "word16 right:0", [1, 3], "00000000 0001 0011 1"),
    # 22.12.4.1: nor does one whose bits are turned over, in units that begin with those of the value or in one unit
    *spaced("#OCTETS (SIZE (2))", "octet left:0", b"\1\2", "10000000 01000000 1", _TURNED),
    *spaced("#BITS (SIZE (3))", "octet left:0", BitString(b"\x80", 5), "00000001 1", _TURNED),
    *spaced("#BITS (SIZE (3))", "octet right:0", BitString(b"\x80", 5), "00100000 1", _TURNED),
    *spaced("#CHARS (SIZE (1))", "octet left:0", "a", "10000110 1", _TURNED, f"TRANSFORMS {{ {_CHAR} }}"),
    Coded("22.12.4.1", several(f"REPETITION-SPACE SIZE self-delimiting-values {_AS} {_TURNED}", size="(SIZE (2))"),
          (([1, 3], "1100 1000"),)),
    Coded("22.12.4.1", row("n #INT (0..7), v #Item", listed(f"REPETITION-SPACE SIZE {_VARIES[5:]} {_AS} USING r {_TURNED}"), "",
                           "v item {< n >}"),
          (({"v": [1, 3]}, "010 1100 1000", {"n": 2, "v": [1, 3]}), ({"v": []}, "000", {"n": 0, "v": []})), (),
          (("111 1100 1000 00000", "its space of 28 bits is longer than the encoding"),)),
    # 21.4.6: more bits set aside than there are, where nothing but the sizes says so
    *(Coded("22.8.2.1", dock(f"#Load ::= #BITS (SIZE (3)) str #BITS ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {how.format('nibble')} "
                             f"VALUE-PADDING JUSTIFIED right:2 {_FREE} }} }}", "str"),
            unwritten=((_THIRD, "JUSTIFIED sets 2 bits aside, where 1 are unused"),),
            unread=(("1010", "1 bits are unused, where JUSTIFIED sets 2 aside"),)) for how in _WHOLE),
    # an alignment to a unit of one bit moves nothing
    *(Coded("22.2.3.1", dock(f"#Load ::= {load} line #CONCATENATION ::= {{ {own} ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF "
                             f"octet VALUE-PADDING JUSTIFIED right:0 {_FREE} }} list #REPETITION ::= {{ REPETITION-ENCODING {{ {own} "
                             "REPETITION-SPACE SIZE self-delimiting-values MULTIPLE OF octet ALIGNMENT aligned VALUE-PADDING JUSTIFIED "
                             f"right:0 {_FREE} }} }} {item(f'ENCODING {{ {each} {_FOUR} }}')}", "line | list | item"), ((value, bits),))
      for load, own, each, value, bits in (
          ("#CONCATENATION { v #Item }", "", "ALIGNED TO NEXT bit", {"v": 9}, "0000 1001"),
          ("#CONCATENATION { v #Item }", "ALIGNED TO NEXT bit", "", {"v": 9}, "0000 1001"),
          ("#REPETITION { #Item } (SIZE (1))", "ALIGNED TO NEXT bit", "", [9], "0000 1001"),
      )),
    # the number of a tag is in the specification, and with it how many bits it has
    Coded("21.4.6", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box }} #Box ::= #CONCATENATION {{ a [#TAG(5)] #BOOL }} "
                         f"{_tagged('USING r')} load #Load ::= {{ ENCODE STRUCTURE {{ s box {{< n >}} }} WITH PER-BASIC-UNALIGNED }}", "load"),
          (({"s": {"a": True}}, "0011 0000 101 1", {"n": 3, "s": {"a": True}}),)),
    # 21.3.6: a container whose end the sizes of what is in it tell, and one where these differ
    *(Coded("21.3.6", dock(f"#Load ::= #CONCATENATION {{ s #Box, b #BOOL }} #Box ::= #CONCATENATION {{ a #BOOL, l #SEQUENCE-OF {{ #INT "
                           f"(0..15) }} {size} }} {_LINE} list {{< REFERENCE:c >}} #SEQUENCE-OF ::= {{ REPETITION-ENCODING {{ "
                           f"REPETITION-SPACE {_VARIES} {_AS} DETERMINED BY container USING c }} }} box #Box ::= {{ ENCODE STRUCTURE {{ l "
                           "list {< STRUCTURE >} STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }", "box | line"), *rows)
      for size, rows in (
          ("(SIZE (2))", ((({"s": {"a": True, "l": [1, 3]}, "b": True}, "1 0001 0011 1"),),)),
          ("(SIZE (0..2))", ((), (({"s": {"a": True, "l": [1, 3]}, "b": True}, "nothing tells its own end"),),
                             (("1 0001 0011 1", "the end of its container is not known"),))),
      )),
    # 22.4.4.3: where the whole encoding ends, a structure whose own size is told ends too, but for what #OUTER adds
    *(Coded("22.4.4.3", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box }} #Box ::= #CONCATENATION {{ a #INT (0..3), l #SEQUENCE-OF "
                             f"{{ #BOOL }} }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} list "
                             f"#SEQUENCE-OF ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} {_AS} DETERMINED BY container USING OUTER "
                             "} } box {< REFERENCE:r >} #Box ::= { ENCODE STRUCTURE { STRUCTURED WITH long {< r >} } WITH { list } COMPLETED BY "
                             "PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED } o #OUTER ::= { "
                             f"PADDING MULTIPLE OF octet ADDED BITS DECODING {how} }}", "load | o"),
            (({"s": {"a": 1, "l": [True, False, True]}}, "0101 01 101", {"n": 5, "s": {"a": 1, "l": [True, False, True]}}),),
            unread=(("0101 01 101 0000000 00000000", "its space of 18 bits is longer than the encoding"),)) for how in ("hard-error", "silently-ignore")),
    # 23.3.4.2: a boolean whose longer pattern has no place there any more
    Coded("25.2.2", dock(f"#Load ::= #Two {_ONE_OR_TWO} o #OUTER ::= {{ PADDING MULTIPLE OF bit }}", "two | o"),
          ((True, "1"), (False, "01"))),
    # and what #OUTER adds behind them is none of their space
    Coded("22.4.4.3", several(f"REPETITION-SPACE {_VARIES} {_AS} DETERMINED BY container USING OUTER", size="(SIZE (2))"),
          (([1, 3], "0001 0011"),)),
    Coded("22.4.4.3", dock(f"#Load ::= #BITS (SIZE (3)) str #BITS ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} {_AS} "
                           "DETERMINED BY container USING OUTER } }", "str"), ((_THIRD, "101"),)),
    Coded("22.4.4.3", dock(f"#Load ::= #CONCATENATION {{ a #INT (0..7) }} line #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} MULTIPLE OF "
                           f"nibble DETERMINED BY container USING OUTER VALUE-PADDING JUSTIFIED right:0 {_FREE} }}", "line"),
          (({"a": 5}, "0101"),)),
    Coded("22.12.4.1", several(f"REPETITION-SPACE {_VARIES} {_AS} DETERMINED BY container USING OUTER {_TURNED}", "#INT (0..7)",
                               "(SIZE (2))"), (([1, 3], "110 100"),)),
    Coded("22.7.3.5", row("n #INT (0..7), v #Item", "#Item ::= #BITS (SIZE (2..4)) item {< REFERENCE:r >} #Item ::= { REPETITION-ENCODING "
                                                    "{ "
                          f"REPETITION-SPACE {_VARIES} USING r }} }}", "", "v item {< n >}"),
          (({"v": BitString(b"\xa0", 5)}, "011 101", {"n": 3, "v": BitString(b"\xa0", 5)}),),
          unread=(("101 10101", "5 elements are outside the bounds"),)),
    # 22.3: a pointer to a string
    Coded("22.3.4", dock("#Load ::= #CONCATENATION { p #INT (0..15), v #Item } #Item ::= #BITS item {< REFERENCE:r >} #Item ::= { "
                         "ALIGNED TO ANY octet START-POINTER r REPETITION-ENCODING { REPETITION-SPACE SIZE 3 } } load #Load ::= { ENCODE "
                         "STRUCTURE { v item {< p >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"v": BitString(b"\xa0", 5)}, "1000 0000 101", {"p": 8, "v": BitString(b"\xa0", 5)}),), read=(("0100 101", {"p": 4,
                  "v": BitString(b"\xa0", 5)}),)),
    # the characters of a class, by an object of its own
    Coded("23.4.3.8", dock("load #IA5String ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { "
                           "REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER } "
                           "}", "load"), (("abd", "01100001 01100010 01100100"),), (("abe", "'e'"),),
                               (("01100001 01100101", "101 is no number of a character here"),), types='Load ::= IA5String (FROM '
                                   '("a".."d"))'),
    Coded("23.14.3.5", after("#BITS (SIZE (3))", f"REPETITION-ENCODING {{ REPETITION-SPACE {_MOST} {_LEFT} }}"),
          (({"v": BitString(b"\xa0", 5)}, "001 1010", {"n": 1, "v": BitString(b"\xa0", 5)}),),
          read=(("010 10100000", {"n": 2, "v": BitString(b"\xa0", 5)}),)),
    Coded("23.4.4.3 a", text("#CHARS", _ENDED + "pattern PATTERN bits:'00000000'B", _CHAR, first="VALUE-REVERSAL TRUE"),
          (("ab", "01100010 01100001 00000000"), ("", "00000000"))),
    # the first repetition encoding whose condition the size of the class meets
    Coded("23.2.4.3", by_size("#BITS", "(SIZE (3))"), ((BitString(b"\xa0", 5), "101"),)),
    Coded("23.2.4.3", by_size("#BITS", "(SIZE (0..16))"), ((BitString(b"\xaa", 0), "10101010"), (BitString(b"", 0), ""))),
    Coded("23.9.4.3", by_size("#OCTETS", "(SIZE (2))"), ((b"\x01\x02", "00000001 00000010"),)),
    Coded("23.9.4.3", by_size("#OCTETS", "(SIZE (0..2))"), ((b"\x01", "00000001"), (b"", ""))),
    Coded("23.4.4.3", by_size("#CHARS", "(SIZE (1))", f"TRANSFORMS {{ {_CHAR} }}"), (("a", "01100001"),)),
    Coded("23.4.4.3", by_size("#CHARS", "(SIZE (0..1))", f"TRANSFORMS {{ {_CHAR} }}"), (("a", "01100001"), ("", ""))),
    # what a string shows, and a null and a pad beside it
    Coded("22.9.3.1", dock(f"#Load ::= #ALTERNATIVES {{ a #OCTETS (SIZE (1)), b #BITS (SIZE (8)), c #CHARS (SIZE (1)), n #NUL }} {_SHOWN} "
                           "which #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }", "a | b | c | n | which"),
          ((("a", b"\x05"), "00000101"), (("b", BitString(b"\x41", 0)), "01000001"), (("c", "\x81"), "10000001"), (("n", NULL), "11001100")),
          ((("a", b"\x85"), "its handle is 2, none of its values"), (("b", BitString(b"\x05", 0)), "its handle is 0, none of its values"),
           (("c", "a"), "its handle is 1, none of its values")), read=(("11111111", ("n", NULL)),)),
    Coded("22.10.3.3", dock(f"#Load ::= #CONCATENATION {{ p #PAD, a #OCTETS (SIZE (1)) }} {_SHOWN} p #PAD ::= {{ ENCODING-SPACE SIZE 8 "
                            f"PAD-PATTERN bits:'1100'B {_KIND}3 }} mix #CONCATENATION ::= {{ ENCODING-SPACE CONCATENATION ORDER random HANDLE "
                            "\"kind\" }", "p | a | mix"),
          (({"a": b"\x05"}, "11001100 00000101"),), unread=(("00000101 00000110", "stands twice"),),
          read=(("00000101 11001100", {"a": b"\x05"}),)),
)  # fmt: skip

#: A number up to the end of the whole, in units of so many bits.
_TO_THE_LAST = f"ENCODING {{{{ ENCODING-SPACE {_VARIES} MULTIPLE OF {{}} DETERMINED BY container USING OUTER ENCODING positive-int }}}}"

WHOLES = (
    # 25: what the whole encoding has beside that of the value
    Coded("25.2.3", dock("#Load ::= #BOOL o #OUTER ::= { PADDING MULTIPLE OF nibble POST-PADDING one }", "o"),
          ((True, "1 111"),), read=(("1 000 0000", True),)),
    Coded("25.2.3", dock("#Load ::= #BOOL o #OUTER ::= { PADDING MULTIPLE OF bit }", "o"), ((True, "1"),)),
    Coded("25.2.3", dock("#Load ::= #BOOL o #OUTER ::= { PADDING POST-PADDING pattern PATTERN bits:'10'B }", "o"),
          ((True, "1 1010101"),)),
    Coded("25.2.5", dock("#Load ::= #INT (0..255) o #OUTER ::= { PADDING MULTIPLE OF octet BIT-REVERSAL "
                         "reverse-bits-in-units }", "o"), ((5, "10100000"),)),
    Coded("25.2.5", dock("#Load ::= #INT (0..2047) o #OUTER ::= { PADDING MULTIPLE OF word16 BIT-REVERSAL "
                         "reverse-half-units }", "o"), ((1, "00100000 00000000"),)),
    # an integer that the end of the whole encoding ends takes the bits that would be added behind it
    Coded("22.4.3.6", dock("#Load ::= #CONCATENATION { a #INT (0..7), v #Item } " + item(f"ENCODING {{ ENCODING-SPACE "
                           f"{_VARIES} DETERMINED BY container USING OUTER ENCODING positive-int }}", "#INT (0..MAX)"), "item"),
          (({"a": 1, "v": 5}, "001 00101"), ({"a": 1, "v": 32}, "001 00000 00100000"), ({"a": 1, "v": 0}, "001 00000"))),
    Coded("22.4.3.6", one("#INT", "ENCODING { ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF octet DETERMINED BY "
                                  "container USING OUTER }"),
          ((0, "00000000"), (-129, "11111111 01111111"))),
    # 22.5.3.4, 21.3.6: a container within the encoding, whose end has to be known
    Coded("21.3.6", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), u #INT (0..15), s #Box, b #BOOL }} #Box ::= #CONCATENATION {{ a "
                         f"#INT (0..3), v #INT (0..15) {_MAY} }} {_THERE} {{ PRESENCE DETERMINED BY container USING r }} box {{< "
                         f"REFERENCE:r, REFERENCE:u >}} #Box ::= {{ ENCODE STRUCTURE {{ v USE-SET OPTIONAL-ENCODING there {{< STRUCTURE "
                         f">}} STRUCTURED WITH long {{< r, u >}} }} WITH PER-BASIC-UNALIGNED }} long {{< REFERENCE:r, REFERENCE:u >}} "
                         f"#CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r "
                         "VALUE-PADDING JUSTIFIED left:0 POST-PADDING one UNUSED BITS USING u } load #Load ::= { ENCODE STRUCTURE { s box "
                         "{< n, u >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"a": 1, "v": 5}, "b": True}, "0001 0010 01 0101 11 1", {"n": 1, "u": 2, "s": {"a": 1, "v": 5}, "b": True}),
           ({"s": {"a": 1}, "b": True}, "0001 0110 01 111111 1", {"n": 1, "u": 6, "s": {"a": 1}, "b": True}))),
    Coded("21.3.6", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box, b #BOOL }} #Box ::= #CONCATENATION {{ a #INT (0..3), v #INT "
                         f"(0..15) {_MAY} }} {_THERE} {{ PRESENCE DETERMINED BY container USING r }} box {{< REFERENCE:r >}} #Box ::= {{ "
                         f"ENCODE STRUCTURE {{ v USE-SET OPTIONAL-ENCODING there {{< STRUCTURE >}} STRUCTURED WITH long {{< r >}} }} WITH "
                         f"PER-BASIC-UNALIGNED }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} MULTIPLE OF "
                         f"octet USING r VALUE-PADDING JUSTIFIED left:0 POST-PADDING one {_FREE} }} "
                         "load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          unwritten=(({"s": {"a": 1}, "b": True}, "nothing tells its own end"), ({"s": {"a": 1, "v": 5}, "b": True}, "nothing tells its "
                  "own end")),
          unread=(("0001 01 0101 11 1", "the end of its container is not known"),)),
    Coded("22.4.4.3", dock("#Load ::= #CONCATENATION { n #INT (0..15), s #Box } #Box ::= #CONCATENATION { a #INT (0..3), v #Item } "
                           + item(f"ENCODING {{ ENCODING-SPACE {_VARIES} MULTIPLE OF nibble DETERMINED BY container USING r ENCODING "
                                  f"positive-int }}",
                                  "#INT", "r") + " box {< REFERENCE:r >} #Box ::= { ENCODE STRUCTURE { v item {< STRUCTURE >} STRUCTURED "
                                                 "WITH "
                           f"long {{< r >}} }} WITH PER-BASIC-UNALIGNED }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE "
                           f"{_VARIES} "
                           "USING r } load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"a": 1, "v": 5}}, "0110 01 0101", {"n": 6, "s": {"a": 1, "v": 5}}), ({"s": {"a": 1, "v": 50}},
                  "1010 01 00110010", {"n": 10, "s": {"a": 1, "v": 50}})),
          unread=(("0111 01 01010", "its container ends within a unit of its space"),)),
    # 22.8: a constructor that leans to one side of its space
    Coded("22.8.3.4", dock("#Load ::= #CONCATENATION { a #BOOL, b #BOOL } load #CONCATENATION ::= { ENCODING-SPACE SIZE "
                           "self-delimiting-values "
                           f"MULTIPLE OF octet VALUE-PADDING JUSTIFIED left:3 PRE-PADDING one {_FREE} }}", "load"), (({"a": True,
                                   "b": False}, "111 1 0 000"),)),
    Coded("22.8.3.4", row("u #INT (0..7), v #Item", built("#CONCATENATION", "a #INT (0..7)", "ENCODING-SPACE SIZE self-delimiting-values "
                                                          "MULTIPLE OF octet VALUE-PADDING JUSTIFIED right:1 POST-PADDING one UNUSED BITS "
                                                          "USING r"), "", "v item {< u >}"),
          (({"v": {"a": 5}}, "101 0000 101 1", {"u": 5, "v": {"a": 5}}),),
          unread=(("101 0000 101", "its space of 11 bits is longer than the encoding"), ("100 0000 101 1", "belong to nothing in it"),
                  ("000 0000 101 1", "0 bits are unused, where JUSTIFIED sets 1 aside"))),
    Coded("22.8.4.2", row("u #INT (0..7), v #Item", _ONE_OR_TWO + built(
        "#CONCATENATION", "a #Two", "ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF octet VALUE-PADDING JUSTIFIED left:0 "
        "UNUSED BITS USING r", "{ two } COMPLETED BY PER-BASIC-UNALIGNED"), "", "v item {< u >}"),
          (({"v": {"a": True}}, "111 1 0000000", {"u": 7, "v": {"a": True}}),
           ({"v": {"a": False}}, "110 01 000000", {"u": 6, "v": {"a": False}})),
          unread=(("110 1 0000000", "7 bits of its space are unused, and not as many as is told"),)),
    Coded("22.8.3.4", row("u #INT (0..7), v #Item", built("#CONCATENATION", "a #INT (0..7)", "ENCODING-SPACE SIZE self-delimiting-values "
                                                          "MULTIPLE OF octet VALUE-PADDING JUSTIFIED left:2 PRE-PADDING one UNUSED BITS "
                                                          "USING r"), "", "v item {< u >}"),
          (({"v": {"a": 5}}, "101 11 101 000", {"u": 5, "v": {"a": 5}}),)),
    Coded("23.5.3.2", row("n #INT (0..7), v #Item", built("#CONCATENATION", "a #INT (0..7)", f"ENCODING-SPACE {_VARIES} MULTIPLE OF octet "
                                                          f"USING r VALUE-PADDING JUSTIFIED left:0 {_FREE}"), "", "v item {< n >}"),
          (({"v": {"a": 5}}, "001 101 00000", {"n": 1, "v": {"a": 5}}),),
          unread=(("010 101 00000 00000000", "its space of 16 bits is longer than the encoding"),)),
    Coded("22.8.2.2", dock("#Load ::= #CONCATENATION { a #INT (0..7) } load #CONCATENATION ::= { ENCODING-SPACE SIZE "
                           "self-delimiting-values MULTIPLE OF octet }", "load"), unwritten=(({"a": 5}, "5 bits of its space are unused, "
                           "and no VALUE-PADDING"),),
          unread=(("101 00000", "5 bits of its space belong to nothing in it"),)),
    # what leans to the right begins where its size lets it, and what is aligned in it has a size by that
    Coded("22.8.3.4", row("u #INT (0..15), v #Item", item(f"ENCODING {{ ALIGNED TO nibble {_FOUR} "
                                                          f"}}").replace("Item", "Four").replace("item", "four") +
                          " #Item ::= #CONCATENATION { a #BOOL, b #Four } item {< REFERENCE:r >} #Item ::= { ENCODE STRUCTURE { b "
                          "four STRUCTURED WITH how {< r >} } WITH PER-BASIC-UNALIGNED } how {< REFERENCE:r >} #CONCATENATION ::= { "
                          "ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF word16 VALUE-PADDING JUSTIFIED right:0 PRE-PADDING one "
                          "UNUSED BITS USING r }", "", "v item {< u >}"),
          (({"v": {"a": True, "b": 9}}, "1000 11111111 1 000 1001", {"u": 8, "v": {"a": True, "b": 9}}),)),
    Coded("22.8.3.4", row("u #INT (0..15), v #Item", item(f"ENCODING {{ ALIGNED TO nibble {_FOUR} "
                                                          f"}}").replace("Item", "Four").replace("item", "four") +
                          " #Item ::= #CONCATENATION { a #BOOL, b #Four } item {< REFERENCE:r >} #Item ::= { ENCODE STRUCTURE { b "
                          "four STRUCTURED WITH how {< r >} } WITH PER-BASIC-UNALIGNED } how {< REFERENCE:r >} #CONCATENATION ::= { "
                          "ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF 15 VALUE-PADDING JUSTIFIED right:0 PRE-PADDING one "
                          "UNUSED BITS USING r }", "", "v item {< u >}"),
          unwritten=(({"v": {"a": True, "b": 9}}, "the lengths in it do not settle"),)),
    # 22.4.3.6: of the bits that #OUTER would add behind a number, as many whole units are the number's as a decoder takes
    Coded("22.4.3.6", dock("#Load ::= #CONCATENATION { a #BOOL, v #Item } " + item(_TO_THE_LAST.format(2), "#INT (0..MAX)"), "item"),
          (({"a": True, "v": 5}, "1 000101 0"), ({"a": True, "v": 300}, "1 00000100101100 0"))),
    Coded("22.4.3.6", dock("#Load ::= #REPETITION { #CONCATENATION { a #BOOL, v #Item } } (SIZE (1)) " + item(_TO_THE_LAST.format(2), "#INT (0..MAX)") +
                           f" load #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE SIZE 1 {_AS} }} }}", "load | item"),
          (([{"a": True, "v": 5}], "1 000101 0"),)),
    Coded("22.4.3.6", dock("#Load ::= #CONCATENATION { n #INT (0..15), v #Item } " + item(_TO_THE_LAST.format(3)), "item"),
          (({"n": 1, "v": 5}, "0001 101 0"), ({"n": 1, "v": 9}, "0001 000000001001")),
          unread=(("0001 000000000101", "its space has 4 units, where 1 hold its value"),)),
    # 22.4.2.7: behind what the end of the whole ends stands no bit, also where #OUTER has added some
    *(Coded("22.4.2.7", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), v [#TAG(5)] #Item }} #Item ::= {cls} mark #TAG ::= {{ ENCODING-SPACE {_VARIES} "
                             f"MULTIPLE OF 3 DETERMINED BY container USING OUTER }} {text} load #Load ::= {{ ENCODE STRUCTURE {{ v [mark] {how} }} "
                             "WITH PER-BASIC-UNALIGNED }", "load"), encoded, ((value, "stands behind what"),), unread, read)
      for cls, how, text, encoded, value, unread, read in (
          ("#BITS", "all", f"all #Item ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY container USING OUTER }} }}",
           (({"n": 1, "v": BitString(b"", 0)}, "0001 101 0"),), {"n": 1, "v": BitString(b"\0", 7)}, (), (("0001 101 1", {"n": 1, "v": BitString(b"", 0)}),)),
          ("#INT (0..1)", "USE-SET", "", (), {"n": 1, "v": 0}, (("0001 101 0", "stands behind what"),), ()),
          ("#NUL", "nil", "nil #Item ::= { ENCODING-SPACE SIZE 1 NULL-PATTERN bits:'0'B }", (), {"n": 1, "v": NULL}, (("0001 101 0", "stands behind what"),), ()))),
    Coded("22.4.2.7", dock("#Load ::= #CONCATENATION { n #INT (0..15), v #REPETITION { #Item } } stop #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE "
                           f"{_VARIES} DETERMINED BY pattern PATTERN bits:'0'B }} }} load #Load ::= {{ ENCODE STRUCTURE {{ v {{ ENCODE STRUCTURE {{ item "
                           "STRUCTURED WITH stop } WITH PER-BASIC-UNALIGNED } } WITH PER-BASIC-UNALIGNED } " + item(_TO_THE_LAST.format(3)), "load"),
          (({"n": 1, "v": []}, "0001 0 000"),), unwritten=(({"n": 1, "v": [5]}, "stands behind what"),), unread=(("0001 101 0", "stands behind what"),)),
    Coded("22.5.2.10", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box }} #Box ::= #CONCATENATION {{ b #INT (0..7), v #INT (0..15) {_MAY} }} "
                            f"#There ::= #OPTIONAL there #There ::= {{ PRESENCE DETERMINED BY container USING OUTER }} box #Box ::= {{ ENCODE STRUCTURE {{ "
                            f"v USE-SET OPTIONAL-ENCODING there STRUCTURED WITH {{ ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF nibble {_LEFT} }} }} "
                            "WITH PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { s box } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"n": 1, "s": {"b": 2, "v": 5}}, "0001 0100 1010 0000"),), unwritten=(({"n": 1, "s": {"b": 2}}, "stands behind what"),),
          unread=(("0001 010 0", "stands behind what"),)),
    Coded("25.2.5", dock("#Load ::= #INT (0..255) o #OUTER ::= { PADDING MULTIPLE OF octet BIT-REVERSAL reverse-bits-in-units }", "o"),
          unread=(("1010000", "7 bits are no whole number of units"),)),
    # 17.6: a decoder has a structure of its own
    Coded("23.15.3.2", dock("#Load ::= #CONCATENATION { v [#TAG(5)] #Item } t #TAG ::= { ENCODING-SPACE SIZE 3 } "
                            "" + item(f"ENCODING {{ ALIGNED TO nibble PADDING one {_FOUR} }}") +
                            " load #Load ::= { ENCODE STRUCTURE { v [t] item } WITH PER-BASIC-UNALIGNED }", "load"), (({"v": 9},
                                    "101 1 1001"),)),
    Coded("17.6", dock("#Load ::= #CONCATENATION { a #A, v #Item } #A ::= #CONCATENATION { n #INT (0..7) } a #A ::= { ENCODE-DECODE { "
                       "ENCODE WITH PER-BASIC-UNALIGNED } DECODE AS IF { ENCODE WITH PER-BASIC-UNALIGNED } } "
                       + item(f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r ENCODING positive-int }}", "#INT", "r") +
                       " load #Load ::= { ENCODE STRUCTURE { a a, v item {< a.n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"v": 5, "a": {}}, "011 101", {"a": {"n": 3}, "v": 5}),)),
    # 25.1.5: the whole message begins where its first bit does
    Coded("25.2.1", dock("#Load ::= #INT (0..7) o #OUTER ::= { ALIGNMENT unchanged PADDING MULTIPLE OF nibble }", "o"), ((5, "1010"),)),
    # 22.12: octets in a space that is turned over, behind three bits
    Coded("22.12.3", dock("#Load ::= #CONCATENATION { n #INT (0..7), v #Item } #Item ::= #CONCATENATION { x #INTEGER, y #INTEGER } "
                          "turned {< REFERENCE:r >} #CONCATENATION ::= { ENCODING-SPACE SIZE "
                          "variable-with-determinant MULTIPLE OF octet USING r BIT-REVERSAL reverse-bits-in-units } load #Load ::= { "
                          "ENCODE STRUCTURE { v { ENCODE STRUCTURE { STRUCTURED WITH turned {< n >} } WITH PER-BASIC-UNALIGNED } } WITH "
                          "PER-BASIC-UNALIGNED }", "load"),
          (({"v": {"x": 5, "y": -1}}, "100 10000000 10100000 10000000 11111111", {"n": 4, "v": {"x": 5, "y": -1}}),)),
    # so does a tag with nothing but an element without bits behind it
    Coded("23.15.3.7", dock("#Load ::= #CONCATENATION { a #BOOL, v [#TAG(5)] #NUL } t #TAG ::= { ENCODING-SPACE "
                            f"{_VARIES} MULTIPLE OF nibble DETERMINED BY container USING OUTER }}", "t"), (({"a": True}, "1 0101", {"a": True, "v": NULL}),), (),
          (("1 0111", "the tag 7 stands where 5 is"),)),
)  # fmt: skip


_CHAIN = "Load ::= SEQUENCE { f BOOLEAN, n Load OPTIONAL }"


def octets(text: str) -> str:
    """The bits of octets."""
    return "".join(f"{one:08b} " for one in bytes.fromhex(text))


def tagged(by: str, types: str, bits: tuple, **rest) -> Coded:
    """The components of a SEQUENCE by a set of BER, one behind the other."""
    text = dock(
        f"load #Load ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH line }} WITH {by} }} {_ROW}", "load"
    )
    return Coded("18.2.3", text, bits, types=f"Load ::= SEQUENCE {{ {types} }}", **rest)


_FLAT = "a BOOLEAN, b INTEGER"
_MANY = (
    "many {< REFERENCE:r >} #Many ::= { ENCODE STRUCTURE { STRUCTURED WITH listed {< r >} } WITH PER-BASIC-UNALIGNED } "
    "listed {< REFERENCE:r >} #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant "
    "MULTIPLE OF repetitions DETERMINED BY field-to-be-used USING r } } "
)
_NOT = "flip #BOOLEAN ::= { ENCODING-SPACE SIZE 1 TRUE-PATTERN bits:'0'B FALSE-PATTERN bits:'1'B } "
TYPES = (
    # 17.3.5: the object that another set has, for a name that leads to a tag and for a tag alone
    Coded("17.3.5", dock("#Load ::= #CONCATENATION { v #Item } #Item ::= [#TAG(5)] #INT (0..7) item #Item ::= { ENCODE WITH Shed } "
                         f"{_T3} Shed #ENCODINGS ::= {{ t }} COMPLETED BY PER-BASIC-UNALIGNED {_LINE}", "item | line"), (({"v": 6}, "101 110"),)),
    Coded("17.3.5", dock("#Load ::= #CONCATENATION { v [#TAG(5)] #INT (0..7) } tag #TAG ::= { ENCODE WITH Shed } "
                         f"{_T3} Shed #ENCODINGS ::= {{ t }} COMPLETED BY PER-BASIC-UNALIGNED {_LINE}", "tag | line"), (({"v": 6}, "101 110"),)),
    # PER's object for alternatives without tags, whose classes no type or more than one of them has
    Coded("18.2.3", plain("#CHOICE { a #INT (0..7), b #BOOL }"), ((("a", 5), "0 101"), (("b", True), "1 1"))),
    Coded("18.2.3", plain("#CHOICE { a #A, b #BOOLEAN, c #INTEGER (0..1) } #A ::= #INTEGER (0..3)"),
          ((("a", 2), "00 10"), (("b", True), "01 1"), (("c", 1), "10 1"))),
    Coded("18.2.3", plain("#CHOICE { a #CONCATENATION { c #BOOL }, b #CHOICE { d #BOOL } }"), ((("a", {"c": True}), "0 1"), (("b", ("d", True)),
          "1 1"))),
    Coded("18.2.3", plain("#CHOICE { a #INTEGER (0..3), b #BOOLEAN }"), ((("a", 2), "1 10"), (("b", True), "0 1"))),
    # the structure that a type generates, with objects for its classes (11.2, 13.2.10)
    Coded("13.2.10.2", dock("i #INTEGER ::= { ENCODING { ENCODING-SPACE SIZE 8 } }", "i"), ((-1, "11111111"),),
          ((128, "do not fit"),), types="Load ::= INTEGER"),
    Coded("13.2.10.1", dock("a #Small ::= { ENCODING { ENCODING-SPACE SIZE 6 } } #Small ::= #INTEGER i #INTEGER ::= { ENCODING { "
                            "ENCODING-SPACE SIZE 8 } }", "i"), ((-1, "11111111"),), types="Load ::= INTEGER"),
    Coded("11.3.4.3", dock("e #ENUMERATED ::= { ENCODING { ENCODING-SPACE SIZE 4 ENCODING positive-int } }", "e"),
          ((1, "0001"), (9, "1001")), ((2, "is no value of its type"),), (("0010", "is no value of its type"),),
          types="Load ::= ENUMERATED { one(1), nine(9) }"),
    Coded("22.7.3.1", dock("l #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE "
                           "OF repetitions DETERMINED BY container USING OUTER } }", "l"),
          (([1, 2, 3], "00000001 00000010 00000011"),), (([1], "1 elements are outside the bounds"),),
          (("00000001", "1 elements are outside"),), types="Load ::= SEQUENCE (SIZE (2..4)) OF INTEGER (0..255)"),
    Coded("23.4.4.2", dock("s #IA5String ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { REPETITION-SPACE "
                           f"{_IN_ALL} }} }}", "s"), (("ac", "01100001 01100011"),), (("ad", "'d'"), ("ab", "'b'")),
                               (("01100001 01100010", "'b'"), ("01100001 01100100", "100 is no number of a character")),
          types="Load ::= IA5String (FROM (\"a\" | \"c\"))"),
    Coded("23.4.4.2", dock("s #NumericString ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { "
                           "REPETITION-SPACE "
                           f"{_IN_ALL} }} }}", "s"), (("1 2", "00110001 00100000 00110010"),), (("a", "'a'"),), (("00101111", "'/'"),),
          types="Load ::= NumericString"),
    # 18.2: what a type says of its values and its rules do not see is asked no more within a structure than of the type
    # alone, and part by part no less than of the structure as one; the bounds of a class that no type gave are held
    *(Coded("18.2.3", dock(f"#Load ::= #SEQUENCE {{ a #Few, n #INTEGER (3..MAX), b #BOOLEAN }} {more}", name),
            (({"a": 2, "n": 5, "b": True}, "0001 00000001 00000010 1"),),
            unwritten=(({"a": 13, "n": 5, "b": True}, "13 "), ({"a": 2, "n": 2, "b": True}, "2 ")),
            types="Few ::= INTEGER (1 | 9..12)")
      for name, more in (("none", "none #NUL ::= { ENCODING-SPACE }"), ("flag", "flag #BOOLEAN ::= { ENCODING-SPACE }"))),
    # 9.12: a structure within itself, by objects, is as deep as one by a built-in set may be
    Coded("9.12", dock("load #Load ::= { ENCODE STRUCTURE { n USE-SET OPTIONAL-ENCODING there {< f >} STRUCTURED WITH line } WITH Rest } "
                       "line #SEQUENCE ::= { ENCODING-SPACE } there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY "
                       "field-to-be-used USING r } Rest #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED", "load"),
          ((chained(3), "1 1 1 0"), (chained(64), "1" * 64 + "0")), ((chained(65), "is within itself deeper than 64 levels"),),
          (("1" * 65 + "0" * 7, "is within itself deeper than 64 levels"),), types=_CHAIN),
    # 18.2.4: no version of PER's extensible type has the additions behind a mandatory one that is not there (X.680 25.15)
    Coded("18.2.4", dock(_TWO, "two"), (({"a": True}, "0 10", {"a": True, "c": [True]}), ({"a": True, "c": [True]}, "0 10"),
                                        ({"a": True, "b": False, "c": [True]},
                                         "1 10 0000001 11 00000001 01000000 00000010 00000001 10000000")),
          unwritten=(({"a": True, "c": [False]}, "b"),),
          types="Load ::= SEQUENCE { a BOOLEAN, ..., b BOOLEAN, c SEQUENCE OF BOOLEAN DEFAULT { TRUE } }"),
    # a part that a built-in set has as one needs a value where it has one
    Coded("21.3", plain("#CONCATENATION { a #BOOL, c #CHOICE { x #BOOLEAN }, s #SEQUENCE { b #BOOLEAN OPTIONAL-ENCODING #OPTIONAL } }"),
          (({"a": True, "c": ("x", True)}, "11 0", {"a": True, "c": ("x", True), "s": {}}),),
          (({"a": True}, "#Load.c: no value is given for it"), ({"c": ("x", True)}, "#Load.a: no value is given for it"))),
    # 11.3.4.1 e: all tags before the name of a type that is still being defined there are of what it stands for
    Coded("11.3.4.1", dock("list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container "
                           "USING OUTER } } load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH list } WITH DER }", "load"),
          (([], ""), ([[]], "10100001 00000100 10101000 00000010 00110000 00000000")),
          types="Load ::= SEQUENCE OF [1] EXPLICIT [8] EXPLICIT Load"),
    # 18.2.3: what BER, CER and DER write of a component, its tags among it, where another object has the constructor
    tagged("DER", _FLAT, (({"a": True, "b": 5}, octets("8001ff 810105")),),
           unread=((octets("8101ff 810105"), "stands where"), (octets("800101 810105"), "X.690 11.1"),
                   (octets("808101ff 810105"), "minimum number of octets"), (octets("8001ff 8102"), "only 0 remain"))),
    tagged("BER", _FLAT, (({"a": True, "b": 5}, octets("8001ff 810105")),),
           read=((octets("800101 810105"), {"a": True, "b": 5}), (octets("808101ff 81810105"), {"a": True, "b": 5}))),
    # the class of a tag that a type has counts before its number, also where another object encodes what stands behind it
    Coded("18.2.3", dock(f"#Load ::= #CHOICE {{ b [#TAG(1)] #BOOLEAN, a #Two }} {_NOT}", "flip"), ((("a", True), "0 0"), (("b", False), "1 1")),
          types="Two ::= [APPLICATION 2] BOOLEAN"),
    # 11.3.4.1 e: the tags before the name of a type are those of the element or the component, also where that type stands around it
    Coded("11.3.4.1", dock("list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container "
                           "USING OUTER } } load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH list } WITH DER }", "load"),
          (([[]], octets("A1 04 A8 02 30 00")), ([[[]], []], octets("A1 0A A8 08 30 06 A1 04 A8 02 30 00 A1 04 A8 02 30 00"))),
          types="Load ::= SEQUENCE OF [1] EXPLICIT [8] EXPLICIT Load"),
    tagged("DER", "a BOOLEAN, n [1] EXPLICIT [8] EXPLICIT More } More ::= CHOICE { x [2] EXPLICIT [9] EXPLICIT More, z [3] More, y BOOLEAN",
           (({"a": True, "n": ("x", ("z", ("y", False)))}, octets("0101ff a10b a809 a207 a905 a303 010100")),)),
    tagged("BER", "a [0] BOOLEAN, c CHOICE { x [1] INTEGER, y [2] BOOLEAN }",
           (({"a": True, "c": ("x", 5)}, octets("8001ff 810105")), ({"a": True, "c": ("y", True)}, octets("8001ff 8201ff")))),
    tagged("CER", "a SEQUENCE { c BOOLEAN }, b INTEGER", (({"a": {"c": True}, "b": 5}, octets("a080 8001ff 0000 810105")),),
           unread=((octets("a003 8001ff 810105"), "indefinite"), (octets("a180 8001ff 0000 810105"), "stands where"))),
    Coded("22.4.4.3", dock("#Load ::= #CONCATENATION { n #INT (0..255), s #Box } #Box ::= #CONCATENATION { v #INTEGER } box {< "
                           "REFERENCE:r >} #Box ::= { ENCODE STRUCTURE { v { ENCODE WITH DER } STRUCTURED WITH long {< r >} } WITH "
                           f"PER-BASIC-UNALIGNED }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} "
                           "load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"v": 5}}, octets("18 020105"), {"n": 24, "s": {"v": 5}}),),
          unread=((octets("10 020105"), "longer than what it stands in"),)),
    # a component that is not there tells nothing, whatever an element before had for it
    Coded("22.4.2.6", dock(f"cell #Cell ::= {{ ENCODE STRUCTURE {{ v many {{< a.n >}} }} WITH PER-BASIC-UNALIGNED }} {_MANY}", "cell"),
          (([{"a": {"n": 2}, "v": [True, False]}], "00000001 1 010 10"),),
          (([{"a": {"n": 2}, "v": [True, False]}, {"v": [True, False]}], "does not stand before it"),),
          (("00000010 1 010 10 0 10", "does not stand before it"),),
          types="Load ::= SEQUENCE OF Cell Cell ::= SEQUENCE { a SEQUENCE { n INTEGER (0..7) } OPTIONAL, v Many } Many ::= SEQUENCE OF BOOLEAN"),
    # a DEFAULT that a field says is there, where the rules leave each that they tell out
    Coded("22.5.3.2", dock(f"{_SAID} load #Load ::= {{ ENCODE STRUCTURE {{ v USE-SET OPTIONAL-ENCODING there {{< p >}} }} WITH "
                           "PER-CANONICAL-UNALIGNED }", "load"),
          (({"p": True, "v": 5}, "1 101"), ({"p": True, "v": 2}, "1 010"), ({"p": False}, "0", {"p": False, "v": 5})),
          types="Load ::= SEQUENCE { p BOOLEAN, v INTEGER (0..7) DEFAULT 5 }"),
    Coded("25.1.3", dock(_NOTHING, "nil"), unwritten=(({"v": Contained({"w": b"\x12\x34"})}, "has no octets by BER"),),
          unread=(("00000011 00000010 00010010 00110100", "has no octets by BER"),),
          types="CL ::= CLASS { &V } Load ::= SEQUENCE { v OCTET STRING (CONTAINING SEQUENCE { w CL.&V }) }"),
)  # fmt: skip


def beside(
    types: str,
    bits: tuple = (),
    more: str = " COMPLETED BY PER-BASIC-UNALIGNED",
    clause: str = "18.2.3",
    **rest,
) -> Coded:
    """A type whose BOOLEANs have two bits by an object, and the rest of which a set of PER encodes."""
    return Coded(clause, dock(_TWO, "two", more), bits, types=f"Load ::= {types}", **rest)


#: Which transfer syntax an alternative of a later version came in.
_BASIC, _CANON = "BASIC-PER, UNALIGNED", "CANONICAL-PER, UNALIGNED"

#: The parts of X.691's encodings around a part that another object encodes. What X.691 pads up to an octet, an encoding
#: in an open type, is so here too (11.2).
OPENED = (
    # X.691 19: the extension bit, the bitmap, the root, the additions
    beside("SEQUENCE { a BOOLEAN OPTIONAL, b INTEGER (0..7), ..., c BOOLEAN, [[ d BOOLEAN, e BOOLEAN OPTIONAL ]] }",
           (({"a": True, "b": 5}, "0 1 10 101"), ({"b": 5}, "0 0 101"),
            ({"b": 5, "c": True}, "1 0 101 0000001 10 00000001 10000000"),
            ({"b": 5, "c": False, "d": True}, "1 0 101 0000001 11 00000001 01000000 00000001 01000000"),
            ({"b": 5, "c": False, "d": True, "e": False}, "1 0 101 0000001 11 00000001 01000000 00000001 11001000")),
           unwritten=(({"b": 5, "d": True}, "'d' is present without 'c'"), ({"b": 5, "z": 1}, "has no component 'z'"),
                      ({"a": True}, "the component b is missing"), ({"b": 5, "c": True, "e": True}, "without its mandatory component 'd'")),
           unread=(("1 0 101 0000001 10 00000010 10000000 00000000", "1 octets stand behind it in its open type"),
                   ("1 0 101 0000001 01 00000001 01000000", "'d' is present without 'c'"),
                   ("1 0 101 0000001 10 00000001 11000000", "neither TRUE nor FALSE"),
                   ("1 0 101 0000001 10 00000001 10100000", "its padding has a bit that is no zero"))),
    beside("SEQUENCE { b BOOLEAN, ... }", (({"b": True}, "0 10"),),
           read=(("1 10 0000000 1 00000001 11111111", {"b": True}), ("1 10 0000001 01 00000000", {"b": True}))),
    beside("SEQUENCE { b BOOLEAN, ..., ..., c INTEGER (0..3) }", (({"b": True, "c": 1}, "0 10 01"),),
           read=(("1 10 01 0000000 1 00000001 11111111", {"b": True, "c": 1}),)),
    beside("SEQUENCE { a BOOLEAN DEFAULT TRUE, b BOOLEAN }", (({"a": False, "b": True}, "1 01 10"),
           ({"a": True, "b": True}, "0 10"), ({"b": True}, "0 10", {"a": True, "b": True})),
           read=(("1 10 10", {"a": True, "b": True}),)),
    beside("SEQUENCE { a BOOLEAN DEFAULT TRUE, b BOOLEAN, ..., [[ c BOOLEAN OPTIONAL ]] }", (({"a": False, "b": True}, "0 1 01 10"),),
           _CANONICAL, unread=(("0 1 10 10", "its DEFAULT is written"), ("1 0 10 0000000 0", "no addition is there"),
                               ("1 0 10 0000000 1 00000001 00000000", "a version bracket without a component"))),
    beside("SEQUENCE { b BOOLEAN, ..., c BOOLEAN DEFAULT TRUE }", (({"b": True, "c": False}, "1 10 0000000 1 00000001 01000000"),
           ({"b": True, "c": True}, "0 10"), ({"b": True}, "0 10", {"b": True, "c": True})), _CANONICAL,
           unread=(("1 10 0000000 1 00000001 10000000", "its DEFAULT is written"),)),
    # 21: the root of a SET in the order of the tags
    beside("SET { a [1] BOOLEAN, b [0] INTEGER (0..7) }", (({"a": True, "b": 5}, "101 10"),)),
    # 23: the index of an alternative, or a small number and an open type, which one of a later version keeps as it came
    beside("CHOICE { a BOOLEAN, b INTEGER (0..3), ..., c BOOLEAN }",
           ((("a", True), "0 0 10"), (("b", 2), "0 1 10"), (("c", True), "1 0000000 00000001 10000000"),
            ((Later(_BASIC, 1), b"\x80"), "1 0000001 00000001 10000000"),
            ((Later(_BASIC, 64), b"\x80\x01"), "1 1 00000001 01000000 00000010 10000000 00000001")),
           unwritten=((("d", 1), "has no alternative 'd'"),
                      ((Later(_BASIC, 0), b"\x80"), "it is one that this version has a name for"),
                      ((Later("BASIC-PER, ALIGNED", 1), b"\x80"), "is sent on in the transfer syntax it came in"),
                      ((Later(_BASIC, 1), b""), "is empty (PER 11.1.4)"), ((Later(_BASIC, 1), 5), "is the octets it came in")),
           unread=(("1 0000001 00000000", "is empty (PER 11.1.4)"),
                   ("1 0000000 00000010 10000000 00000000", "1 octets stand behind it"))),
    beside("SEQUENCE { a BOOLEAN, e ENUMERATED { x, ... } }", (({"a": True, "e": Later(_BASIC, 1)}, "10 1 0000001"),),
           unwritten=(({"a": True, "e": Later(_CANON.replace("UN", ""), 1)}, "is sent on in the transfer syntax it came in"),)),
    beside("OCTET STRING (CONTAINING CHOICE { a BOOLEAN, ... })",
           ((Contained((Later(_BASIC, 3), b"\x55")), "00000011 10000011 00000001 01010101"),
            (Contained(("a", True)), "00000001 01000000", b"\x80\x01\xff"))),
    Coded("18.2.3", "Dock #ENCODINGS ::= PER-BASIC-UNALIGNED",
          (([("a", True), (Later(_BASIC, 3), b"\x55")], "00000010 01 1 0000011 00000001 01010101"),),
          types="Load ::= SEQUENCE OF CHOICE { a BOOLEAN, ... }"),
    beside("SEQUENCE OF CHOICE { a BOOLEAN, ... }", (([("a", True), (Later(_CANON, 0), b"\x80")],
           "00000010 0 10 1 0000000 00000001 10000000"),), _CANONICAL,
           unwritten=(([(Later(_BASIC, 0), b"\x80")], "is sent on in the transfer syntax it came in"),)),
    beside("CHOICE { a [1] BOOLEAN, b [0] INTEGER (0..3), c [2] BOOLEAN }",
           ((("a", True), "01 10"), (("b", 2), "00 10"), (("c", False), "10 01")), unread=(("11 00", "outside"),)),
    beside("CHOICE { a BOOLEAN }", ((("a", True), "10"),)),
    # 20: the number of elements, where the type does not fix it
    beside("SEQUENCE (SIZE (0..3)) OF BOOLEAN", (([True, False], "10 10 01"), ([], "00"))),
    beside("SEQUENCE (SIZE (2)) OF BOOLEAN", (([True, False], "10 01"),), unwritten=(([True], "1 unit(s) is outside"),)),
    beside("SEQUENCE OF BOOLEAN", (([True, False], "00000010 10 01"),), unread=(("00000010 10 11", "neither TRUE nor FALSE"),)),
    beside("SEQUENCE (SIZE (1..2, ...)) OF BOOLEAN", (([True], "0 0 10"), ([True, False, True], "1 00000011 10 01 10")),
           unread=(("1 00000010 10 01", "yet the extension bit is set"),)),
    beside("SET OF BOOLEAN", (([True, False], "00000010 10 01"),)),
    # 11.9 and 17 in the aligned variant: an octet string of more than two octets begins an octet
    beside("SEQUENCE { a BOOLEAN, b OCTET STRING (SIZE (3)) }", (({"a": True, "b": b"\x01\x02\x03"},
           "10 000000 00000001 00000010 00000011"),), " COMPLETED BY PER-BASIC-ALIGNED"),
    beside("SEQUENCE { a BOOLEAN, ..., b BOOLEAN }", (({"a": True, "b": False}, "1 10 0000000 1 00000 00000001 01000000"),),
           " COMPLETED BY PER-BASIC-ALIGNED"),
    # an encoding within itself
    beside("SEQUENCE { a BOOLEAN, n Load OPTIONAL }", (({"a": True, "n": {"a": False}}, "1 10 0 01"),)),
    # 17.5: an object for a part, that refers to another one
    Coded("17.5.10", dock("load #Load ::= { ENCODE STRUCTURE { v list {< n >} } WITH PER-BASIC-UNALIGNED } list {< REFERENCE:r >} "
                          "#SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF "
                          "repetitions DETERMINED BY field-to-be-used USING r } }", "load"),
          (({"n": 2, "v": [True, False], "w": True}, "010 1 0 1"),),
          (({"n": 3, "v": [True, False], "w": True}, "what tells it says 3, and it is 2"),),
          types="Load ::= SEQUENCE { n INTEGER (0..7), v SEQUENCE OF BOOLEAN, w BOOLEAN }"),
    Coded("17.5.10", dock("load #Load ::= { ENCODE STRUCTURE { a USE-SET OPTIONAL-ENCODING there {< f >} } WITH "
                          "PER-BASIC-UNALIGNED } there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY field-to-be-used "
                          "USING r }", "load"),
          (({"f": True, "a": 5}, "0 1 101"), ({"f": False, "b": 3}, "1 0 011"), ({"f": True, "a": 5, "b": 3}, "1 1 101 011")),
          (({"f": False, "a": 5}, "what tells it says False, and it is True"),),
          types="Load ::= SEQUENCE { f BOOLEAN, a INTEGER (0..7) OPTIONAL, b INTEGER (0..7) OPTIONAL }"),
    # 18.2.3: a constructor of PER that no type gave, around what no type could have
    Coded("18.2.3", dock("#Load ::= #SEQUENCE { a #BOOL, p #PAD, b #Own, c #INT (0..7) } #Own ::= #INT (0..3) own #Own ::= { ENCODING { "
                         "ENCODING-SPACE SIZE 4 } } pad #PAD ::= { ENCODING-SPACE SIZE 2 PAD-PATTERN bits:'10'B }", "own | pad"),
          (({"a": True, "b": 1, "c": 5}, "1 10 0001 101"),), (({"a": True, "b": 4, "c": 5}, "4 is outside"),)),
    Coded("18.2.3", plain("#SEQUENCE { a #BOOL OPTIONAL-ENCODING #OPTIONAL, b #INT (0..7) }"),
          (({"a": True, "b": 5}, "1 1 101"), ({"b": 5}, "0 101"))),
    Coded("18.2.3", plain("#CHOICE { a [#TAG(1)] #BOOL, b [#TAG(0)] #INT (0..7) }"), ((("a", True), "1 1"), (("b", 5), "0 101"))),
    Coded("18.2.3", plain("#SET { a #SEQUENCE { x #BOOL }, b #INTEGER (0..7) }"), (({"a": {"x": True}, "b": 5}, "101 1"),)),
    Coded("18.2.3", plain("#SEQUENCE-OF { #SEQUENCE-OF { #BOOL } (SIZE (2)) } (SIZE (0..3))"),
          (([[True, False], [False, True]], "10 10 01"),), (([[True]], "outside"),)),
    # a class's bounds that X.691 does not see
    Coded("18.2.5.3", plain("#CHARS (SIZE (2))"), (("ab", "00000010 01100001 01100010"),), (("abc", "outside the constraint (SIZE"),),
          (("00000001 01100001", "outside the constraint (SIZE"),)),
    Coded("18.2.3", plain("#SEQUENCE { a #Two, b #BOOLEAN }", " COMPLETED BY DER"),
          (({"a": True, "b": False}, "00110000 00000110 10000010 00000001 11111111 00000001 00000001 00000000"),), types="Two ::= [2] BOOLEAN"),
    Coded("18.2.3", plain("#INTEGER (0..7)", " COMPLETED BY BER"), ((7, "00000010 00000001 00000111"),),
          ((8, "outside the constraint (0..7)"),), (("00000010 00000001 00001000", "outside the constraint (0..7)"),)),
    # an open type whose type nothing tells has a space, a pointer and a structure in its place as any class has them
    Coded("23.10.4.3", after("#OPEN-TYPE", f"ENCODING-SPACE {_VARIES} MULTIPLE OF octet DETERMINED BY field-to-be-set USING r"),
          (({"v": b"\x12\x34"}, "010 00010010 00110100", {"n": 2, "v": b"\x12\x34"}),)),
    Coded("22.3.3.1", after("#OPEN-TYPE", "ALIGNED TO ANY nibble PADDING one START-POINTER r MULTIPLE OF 3 ENCODING-SPACE SIZE 1 MULTIPLE OF "
                                          "octet BIT-REVERSAL reverse-half-units"),
          (({"v": b"\x12"}, "100 111111111 00100001", {"n": 4, "v": b"\x12"}),)),
    Coded("22.8.3.3", row("n #INT (0..7), u #INT (0..15), v #OPEN-TYPE", "open {< REFERENCE:s, REFERENCE:u >} #OPEN-TYPE ::= { ENCODING-SPACE "
                          f"{_VARIES} MULTIPLE OF 12 USING s VALUE-PADDING JUSTIFIED right:0 PRE-PADDING one UNUSED BITS USING u BIT-REVERSAL "
                          "reverse-bits-in-half-units }", "", "v open {< n, u >}"),
          (({"v": b"\x12"}, "001 0100 001111 010010", {"n": 1, "u": 4, "v": b"\x12"}),
           ({"v": b"\x12\x34\x56"}, "010 0000 001000 110001 100010 011010", {"n": 2, "u": 0, "v": b"\x12\x34\x56"}))),
    Coded("22.8.3.4", row("n #INT (0..63), u #INT (0..15), v #OPEN-TYPE", "open {< REFERENCE:s, REFERENCE:u >} #OPEN-TYPE ::= { ALIGNED TO "
                          "NEXT octet PADDING pattern PATTERN bits:'10'B ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF 12 USING s "
                          "ENCODER-TRANSFORMS { { INT-TO-INT multiply:12 } } VALUE-PADDING JUSTIFIED right:1 PRE-PADDING pattern PATTERN "
                          "bits:'01'B POST-PADDING pattern PATTERN bits:'1'B UNUSED BITS DETERMINED BY field-to-be-set USING u "
                          "ENCODER-TRANSFORMS { { INT-TO-INT increment:3 } } BIT-REVERSAL no-reversal }", "", "v open {< n, u >}"),
          (({"v": b"\x12"}, "001100 0111 101010 010 00010010 1", {"n": 12, "u": 7, "v": b"\x12"}),),
          read=(("001100 0111 000000 111 00010010 0", {"n": 12, "u": 7, "v": b"\x12"}),)),
    Coded("22.8.3.4", row("n #INT (0..63), u #INT (0..15), v #OPEN-TYPE", "open {< REFERENCE:s, REFERENCE:u >} #OPEN-TYPE ::= { ENCODING-SPACE "
                          "SIZE variable-with-determinant MULTIPLE OF 12 DETERMINED BY field-to-be-used USING s VALUE-PADDING JUSTIFIED left:1 "
                          "PRE-PADDING one POST-PADDING pattern PATTERN bits:'10'B UNUSED BITS DETERMINED BY field-to-be-used USING u "
                          "DECODER-TRANSFORMS { { INT-TO-INT decrement:3 } } }", "", "v open {< n, u >}"),
          (({"n": 1, "u": 7, "v": b"\x12"}, "000001 0111 1 00010010 101"),),
          (({"n": 1, "u": 4, "v": b"\x12"}, "what tells"),)),
)  # fmt: skip

# An open type whose type the component `id` tells, and what a set or an object of its own says of it.
_CARGO = (
    "CARGO ::= CLASS { &id INTEGER (0..7), &Type } WITH SYNTAX { NUMBER &id HOLDS &Type } Cargo CARGO ::= { { NUMBER 1 HOLDS "
    "BOOLEAN } | { NUMBER 2 HOLDS Count } | { NUMBER 3 HOLDS SEQUENCE { a BOOLEAN, b Count } } | { NUMBER 5 HOLDS "
    "INTEGER (0..65535) } } Count ::= INTEGER (0..255) Load ::= "
)
_ID, _ANY = "id CARGO.&id ({Cargo})", "CARGO.&Type ({Cargo}{@id})"
_YES, _NO, _FIVE = b"\x01\x01\xff", b"\x01\x01\x00", b"\x02\x01\x05"


def told(
    types: str,
    bits: tuple = (),
    objects: str = "",
    names: str = "two",
    clause: str = "23.10.2.1",
    **rest,
) -> Coded:
    """A type whose BOOLEANs have two bits, with an open type that holds one of the types of `Cargo`."""
    text = dock(f"{_TWO} {objects}", names, rest.pop("more", " COMPLETED BY PER-BASIC-UNALIGNED"))
    return Coded(clause, text, bits, types=rest.pop("cargo", _CARGO) + types, **rest)


def held(*values: tuple) -> tuple:
    """Rows of (number, value of its type, bits, its octets by BER) for a SEQUENCE of `id` and `v`."""
    return tuple(
        ({"id": n, "v": Contained(v)}, bits, {"id": n, "v": octets})
        for n, v, bits, octets in values
    )


def nested(depth: int) -> str:
    """A Load in an open type in a Load, and so on, whose every length is right."""
    bits = "001 00000001 10000000"
    for _ in range(depth):
        inside = bits.replace(" ", "")
        inside += "0" * (-len(inside) % 8)
        bits = (
            f"110 {len(inside) // 8:08b} {inside}"
            if len(inside) < 1024
            else f"110 10{len(inside) // 8:014b} {inside}"
        )
    return bits


_SPACE = "open #OPEN-TYPE ::= {{ ENCODING-SPACE {} }}"
_LEANING = "VALUE-PADDING JUSTIFIED left:0 POST-PADDING one UNUSED BITS DETERMINED BY"

TOLD = (
    # X.691 11.2: the complete encoding of the type that is told, in octets, after their number
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
         (*held((1, True, "001 00000001 10000000", _YES), (2, 5, "010 00000001 00000101", _FIVE),
                (3, {"a": False, "b": 255}, "011 00000010 01111111 11000000", b"\x30\x07\x80\x01\x00\x81\x02\x00\xff")),
          ({"id": 1, "v": _NO}, "001 00000001 01000000"), ({"id": 4, "v": b"\x12\x34"}, "100 00000010 00010010 00110100")),
         clause="18.2.6",
         unwritten=(({"id": 4, "v": Contained(5)}, "names no type"), ({"id": 1, "v": Contained(5)}, "a boolean is needed"),
                    ({"id": 1, "v": _FIVE}, "BOOLEAN")),
         unread=(("001 00000001 11000000", "what it contains is no encoding of BOOLEAN"),
                 ("001 00000001 10100000", "its padding has a bit that is no zero"),
                 ("001 00000010 10000000 00000000", "1 octets stand behind it in its open type"))),
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
         held((6, {"id": 1, "v": Contained(True)}, "110 00000011 00100000 00110000 00000000",
               b"\x30\x08\x80\x01\x01\xa1\x03" + _YES)), clause="18.2.6",
         cargo=_CARGO.replace("NUMBER 5 HOLDS INTEGER (0..65535)", "NUMBER 6 HOLDS Load")),
    told(f"SEQUENCE {{ v {_ANY}, {_ID} }}",
         (({"id": 1, "v": Contained(True)}, "00000001 10000000 001", {"id": 1, "v": _YES}),
          ({"id": 4, "v": b"\x12\x34"}, "00000010 00010010 00110100 100")), clause="18.2.6",
         unread=(("00000001 11000000 001", "what it contains is no encoding of BOOLEAN"),)),
    # X.682 10.7: from a level further out, in a list and in an alternative
    told(f"SEQUENCE {{ {_ID}, more SEQUENCE {{ v {_ANY}, many SEQUENCE (SIZE (0..3)) OF {_ANY}, one CHOICE {{ a {_ANY}, b NULL }} }} }}",
         (({"id": 1, "more": {"v": Contained(True), "many": [Contained(False), Contained(True)], "one": ("a", Contained(False))}},
           "001 00000001 10000000 10 00000001 01000000 00000001 10000000 0 00000001 01000000",
           {"id": 1, "more": {"v": _YES, "many": [_NO, _YES], "one": ("a", _NO)}}),), clause="18.2.6"),
    told(f"SEQUENCE {{ more SEQUENCE {{ v {_ANY}, many SEQUENCE (SIZE (0..3)) OF {_ANY}, one CHOICE {{ a {_ANY}, b NULL }} }}, {_ID} }}",
         (({"id": 1, "more": {"v": Contained(True), "many": [Contained(False)], "one": ("a", Contained(True))}},
           "00000001 10000000 01 00000001 01000000 0 00000001 10000000 001",
           {"id": 1, "more": {"v": _YES, "many": [_NO], "one": ("a", _YES)}}),), clause="18.2.6"),
    # an addition, and a DEFAULT, which the canonical rules leave out
    told(f"SEQUENCE {{ {_ID}, v {_ANY} OPTIONAL, ..., w {_ANY} }}",
         (({"id": 1, "w": Contained(True)}, "1 0 001 0000000 1 00000010 00000001 10000000", {"id": 1, "w": _YES}),
          ({"id": 1, "v": Contained(False)}, "0 1 001 00000001 01000000", {"id": 1, "v": _NO})), clause="18.2.6"),
    told(f"SEQUENCE {{ {_ID}, v {_ANY} DEFAULT BOOLEAN : TRUE }}",
         (({"id": 1}, "0 001", {"id": 1, "v": _YES}), ({"id": 1, "v": Contained(True)}, "0 001", {"id": 1, "v": _YES}),
          ({"id": 1, "v": Contained(False)}, "1 001 00000001 01000000", {"id": 1, "v": _NO})), clause="18.2.6",
         more=_CANONICAL, unread=(("1 001 00000001 10000000", "'v' is present and equal to its DEFAULT"),)),
    told(f"SEQUENCE {{ more SEQUENCE {{ v {_ANY} DEFAULT BOOLEAN : TRUE }}, {_ID} }}",
         (({"id": 1, "more": {}}, "0 001", {"id": 1, "more": {"v": _YES}}),
          ({"id": 1, "more": {"v": Contained(False)}}, "1 00000001 01000000 001", {"id": 1, "more": {"v": _NO}})), clause="18.2.6",
         more=_CANONICAL, unread=(("1 00000001 10000000 001", "'v' is present and equal to its DEFAULT"),)),
    # what a later version added to the type that is told has no octets by BER
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
         (({"id": 2, "v": Contained((Later(_BASIC, 3), b"\x55"))}, "010 00000011 10000011 00000001 01010101"),
          ({"id": 2, "v": Contained(("a", True))}, "010 00000001 01000000", {"id": 2, "v": b"\x80\x01\xff"})), clause="18.2.6",
         unwritten=(({"id": 2, "v": Contained((Later(_CANON, 0), b""))}, "is empty (PER 11.1.4)"),),
         cargo=_CARGO.replace("Count ::= INTEGER (0..255)", "Count ::= CHOICE { a BOOLEAN, ... }")),
    # X.680 51.6: a type that a constraint tells, alone, in a list, and beside a table, which goes first
    told("SEQUENCE { v CARGO.&Type (Count), w CARGO.&Type (BOOLEAN) OPTIONAL }",
         (({"v": Contained(5), "w": Contained(True)}, "1 00000001 00000101 00000001 10000000", {"v": _FIVE, "w": _YES}),
          ({"v": Contained(6)}, "0 00000001 00000110", {"v": b"\x02\x01\x06"})), clause="X.680 51.6",
         unwritten=(({"v": _YES}, "INTEGER but the encoding carries BOOLEAN"), ({"v": Contained(True)}, "maps to BOOLEAN, not INTEGER")),
         unread=(("0 00000010 00000101 00000000", "no encoding by BASIC-PER, UNALIGNED of INTEGER: PER 11.2: 1 trailing octet(s)"),)),
    *(told(f"SEQUENCE {{ v {inside}, w BOOLEAN }}", (({"v": given, "w": True}, "00000001 00000101 10"),), clause="X.680 51.6",
           unwritten=(({"v": other, "w": True}, "INTEGER but the encoding carries BOOLEAN"),))
      for inside, given, other in (("CARGO.&Type (Count)", _FIVE, _YES), ("SEQUENCE { x CARGO.&Type (Count) }", {"x": _FIVE}, {"x": _YES}),
                                   ("SEQUENCE (SIZE (1)) OF CARGO.&Type (Count)", [_FIVE], [_YES]),
                                   ("CHOICE { x CARGO.&Type (Count) }", ("x", _FIVE), ("x", _YES)))),
    told("SEQUENCE OF CARGO.&Type (BOOLEAN)", (([Contained(True), Contained(False)], "00000010 00000001 10000000 00000001 01000000", [_YES, _NO]),),
         clause="X.680 51.6", unwritten=(([_YES, _FIVE], "BOOLEAN but the encoding carries INTEGER"),)),
    told(f"SEQUENCE {{ {_ID}, v {_ANY} (Count) }}",
         held((2, 5, "010 00000001 00000101", _FIVE), (4, 5, "100 00000001 00000101", _FIVE)), clause="X.680 51.6",
         unwritten=(({"id": 1, "v": Contained(5)}, "a boolean is needed"), ({"id": 4, "v": Contained(True)}, "expected int"))),
    told("SEQUENCE { v CARGO.&Type (Count (0..5)), w CARGO.&Type (INTEGER (0..255)) }",
         (({"v": Contained(5), "w": Contained(5)}, "00000010 00000101 11000000 00000001 00000101", {"v": _FIVE, "w": _FIVE}),),
         "count #Count ::= { ENCODING { ENCODING-SPACE SIZE 10 TRANSFORMS { { INT-TO-INT multiply:4 }, { INT-TO-INT "
         "increment:3 } } ENCODING positive-int } }", "two | count", clause="13.2.10.2, X.680 51.6"),
    # 13.2.10.2: an object for the name that a table gives a type, constrained there or an actual (11.4.2)
    *(told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
           held((2, 5, "010 00000010 00000101 11000000", _FIVE), (3, {"a": True, "b": 5}, "011 00000010 10000001 01110000",
                                                                 b"\x30\x06\x80\x01\xff\x81\x01\x05")),
           "count #Count ::= { ENCODING { ENCODING-SPACE SIZE 10 TRANSFORMS { { INT-TO-INT multiply:4 }, { INT-TO-INT "
           "increment:3 } } ENCODING positive-int } }", "two | count", clause="13.2.10.2",
           cargo=_CARGO.replace("{ NUMBER 2 HOLDS Count }", second).replace("Load ::=", "boxed {T} CARGO ::= { NUMBER 2 HOLDS T } Load ::="))
      for second in ("{ NUMBER 2 HOLDS Count }", "{ NUMBER 2 HOLDS Count (0..5) }", "boxed {Count (2..200)}")),
    # and where several objects are selected, one for each way to write the type
    *(Coded("13.2.10.2", dock("wide #Wide ::= { ENCODING-SPACE SIZE 3 TRUE-PATTERN bits:'001'B FALSE-PATTERN bits:'000'B }", "wide"),
            (({"id": 2, "v": Contained(True)}, "010 00000001 00100000", {"id": 2, "v": _YES}),
             ({"id": 3, "v": Contained(True)}, "011 00000001 10000000", {"id": 3, "v": _YES})),
            (({"id": 1, "v": Contained(True)}, "what tells its type gives it in full and as Wide, and each has an encoding of its own"),),
            (("001 00000001 00100000", "what tells its type gives it in full and as Wide"),),
            types="CARGO ::= CLASS { &id INTEGER (0..7), &Type } WITH SYNTAX { NUMBER &id HOLDS &Type } Cargo CARGO ::= { { NUMBER 1 "
                  f"HOLDS BOOLEAN{said} }} | {{ NUMBER 1 HOLDS Wide{said} }} | {{ NUMBER 2 HOLDS Wide{said} }} | {{ NUMBER 3 HOLDS "
                  f"BOOLEAN{said} }} }} Wide ::= BOOLEAN Load ::= SEQUENCE {{ {_ID}, v {_ANY} }}")
      for said in ("", " (TRUE)")),
    # so does a constraint that gives it in two ways (X.680 51.6)
    Coded("13.2.10.2, X.680 51.6", dock("wide #Wide ::= { ENCODING-SPACE SIZE 3 TRUE-PATTERN bits:'001'B FALSE-PATTERN bits:'000'B }", "wide"),
          (({"v": Contained(True), "n": 1}, "100 00000001 00100000 1", {"v": _YES, "n": 1}),
           ({"w": Contained(True), "n": 1}, "010 00000001 00100000 1", {"w": _YES, "n": 1})),
          (({"x": Contained(True), "n": 1}, "what tells its type gives it in full and as Wide"),),
          types="CL ::= CLASS { &Type } Wide ::= BOOLEAN Load ::= SEQUENCE { v CL.&Type (Wide) OPTIONAL, w CL.&Type (Wide ^ Wide) OPTIONAL, "
                "x CL.&Type (BOOLEAN ^ Wide) OPTIONAL, n INTEGER (0..1) }"),
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}", (({"id": 1, "v": Contained(True)}, "001 00000001 10000000", {"id": 1, "v": _YES}),),
         clause="13.2.10.2", cargo=_CARGO.replace("HOLDS &Type }", "[HOLDS &Type] }").replace(", &Type }", ", &Type OPTIONAL }").replace(
             "CARGO ::= { {", "CARGO ::= { { NUMBER 1 } | {")),
    # 23.10: an object of its own. A type that is told ends itself in a space that is longer
    told("SEQUENCE { v CARGO.&Type (BOOLEAN) }", (({"v": Contained(True)}, "10 11111111111111", {"v": _YES}),),
         _SPACE.format(f"SIZE 16 {_LEANING} not-needed"), "two | open", clause="23.10, X.680 51.6"),
    # whose encoder reads the message again: what a later version added is the same there, in parts and in one piece
    *(told(f"SEQUENCE {{ {_ID}, s OCTET STRING (CONTAINING {count}), v {_ANY} }}",
           (({"id": 2, "s": Contained((Later(_BASIC, 2), b"\x66")), "v": Contained((Later(_BASIC, 3), b"\x55"))},
             "010 00000011 10000010 00000001 01100110 10000011 00000001 01010101 11111111"),),
           _SPACE.format(f"SIZE 32 {_LEANING} not-needed"), "two | open", clause="23.10, X.680 6",
           cargo=_CARGO.replace("Count ::= INTEGER (0..255)", f"Count ::= {count}"))
      for count in ("CHOICE { a BOOLEAN, ... }", "CHOICE { a INTEGER (0..3), ... }")),
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
         held((1, True, "001 10 11111111111111", _YES), (2, 5, "010 00000101 11111111", _FIVE),
              (3, {"a": False, "b": 5}, "011 01 00000101 111111", b"\x30\x06\x80\x01\x00\x81\x01\x05")),
         _SPACE.format(f"SIZE 16 {_LEANING} not-needed"), "two | open",
         unwritten=(({"id": 4, "v": b"\x12\x34"}, "nothing before it tells its type, and nothing where it ends"),)),
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
         (*held((5, 258, "101 00000001 00000010", b"\x02\x02\x01\x02")), ({"id": 4, "v": b"\x12\x34"}, "100 00010010 00110100")),
         _SPACE.format("SIZE 16"), "two | open", "23.10.5.3",
         unwritten=(({"id": 1, "v": Contained(True)}, "14 bits of its space are unused"),),
         unread=(("001 10 00000000000000", "14 bits of its space belong to nothing in it"),)),
    # 23.10.2.1 d: the structure that tells where a value ends whose type is not told, or not yet
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}",
         (*held((1, True, "001 10", _YES), (2, 5, "010 00000101", _FIVE)), ({"id": 4, "v": b"\x12"}, "100 00010010")),
         _SPACE.format("UNKNOWN IS #Eight") + " #Eight ::= #INT (0..255)", "two | open",
         unwritten=(({"id": 4, "v": b"\x12\x34"}, "does not tell the value"),)),
    told(f"SEQUENCE {{ v {_ANY}, {_ID} }}",
         (({"id": 2, "v": Contained(5)}, "00000101 010", {"id": 2, "v": _FIVE}), ({"id": 4, "v": b"\x12"}, "00010010 100")),
         _SPACE.format("UNKNOWN IS #Eight") + " #Eight ::= #INT (0..255)", "two | open",
         unwritten=(({"id": 1, "v": Contained(True)}, "does not tell the value"),)),
    # 23.10.2.1 b, d: sets of its own for the two
    told(f"SEQUENCE {{ v {_ANY}, {_ID}, w BOOLEAN }}",
         (({"id": 1, "v": Contained(True), "w": True}, "0111 001 10", {"id": 1, "v": _YES, "w": True}),),
         _SPACE.format("ENCODED WITH Far UNKNOWN IS #Eight ENCODED WITH Far") + " #Eight ::= #INTEGER Far #ENCODINGS ::= { four | far } "
         "COMPLETED BY PER-BASIC-UNALIGNED far #INTEGER ::= { ENCODING { ENCODING-SPACE SIZE 4 } } four #BOOLEAN ::= { "
         "ENCODING-SPACE SIZE 4 TRUE-PATTERN bits:'0111'B FALSE-PATTERN bits:'0000'B }", "two | open"),
    # an addition and a version bracket, which are encodings of their own in PER's open types
    told(f"SEQUENCE {{ {_ID}, ..., [[ v {_ANY}, n INTEGER (0..3) ]], w {_ANY} }}",
         (({"id": 1, "v": Contained(True), "n": 1, "w": Contained(False)}, "1 001 0000001 11 00000001 10 01 0000 00000001 01 000000",
           {"id": 1, "v": _YES, "n": 1, "w": _NO}),
          ({"id": 2, "v": Contained(5), "n": 3}, "1 010 0000001 10 00000010 00000101 11 000000", {"id": 2, "v": _FIVE, "n": 3})),
         _SPACE.format("UNKNOWN IS #Eight") + " #Eight ::= #INT (0..255)", "two | open"),
    # 22.5.4: a component whose DEFAULT is of a type that is told, and a field that says whether it is there
    told(f"SEQUENCE {{ f BOOLEAN, {_ID}, v {_ANY} DEFAULT BOOLEAN : TRUE }}",
         (({"f": False, "id": 1}, "0 001", {"f": False, "id": 1, "v": _YES}),
          ({"f": True, "id": 1, "v": Contained(False)}, "1 001 00000001 01000000", {"f": True, "id": 1, "v": _NO})),
         "load #Load ::= { ENCODE STRUCTURE { v USE-SET OPTIONAL-ENCODING there {< f >} } WITH { bit | open } COMPLETED BY "
         "PER-BASIC-UNALIGNED } bit #BOOLEAN ::= { ENCODING-SPACE } there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED "
         "BY field-to-be-used USING r } open #OPEN-TYPE ::= { ENCODING-SPACE SIZE 16 ENCODED WITH Far } Far #ENCODINGS ::= { far } "
         "COMPLETED BY PER-BASIC-UNALIGNED far #BOOLEAN ::= { ENCODING-SPACE SIZE 16 TRUE-PATTERN octets:'0180'H FALSE-PATTERN "
         "octets:'0140'H }", "load", "22.5.4.2",
         unwritten=(({"f": True, "id": 1}, "DEFAULT"),)),
    # 22.4, 22.8: what tells the space and the padding in it, for a type that is told and for one that is not
    told(f"SEQUENCE {{ s INTEGER (0..31), u INTEGER (0..15), v {_ANY}, {_ID} }}",
         (({"s": 8, "u": 6, "id": 1, "v": Contained(True)}, "01000 0110 10 111111 001", {"s": 8, "u": 6, "id": 1, "v": _YES}),
          ({"s": 12, "u": 4, "id": 4, "v": b"\x12"}, "01100 0100 00010010 1111 100")),
         "open {< REFERENCE:s, REFERENCE:u >} #OPEN-TYPE ::= { ENCODING-SPACE SIZE encoder-option-with-determinant MULTIPLE OF nibble "
         f"DETERMINED BY field-to-be-used USING s DECODER-TRANSFORMS {{ {{ INT-TO-INT divide:4 }} }} {_LEANING} field-to-be-used "
         "USING u } load #Load ::= { ENCODE STRUCTURE { v open {< s, u >} } WITH { two } COMPLETED BY PER-BASIC-UNALIGNED }", "load",
         "22.8.3.3"),
    # 22.2, 22.12, 22.9
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}", (*held((2, 5, "010 00000 10100000", _FIVE)), ({"id": 4, "v": b"\x05"}, "100 00000 10100000")),
         "open #OPEN-TYPE ::= { ALIGNED TO octet ENCODING-SPACE SIZE 1 MULTIPLE OF octet BIT-REVERSAL reverse-bits-in-units }",
         "two | open", "22.12.3"),
    Coded("22.9.3.1", dock("#Load ::= #ALTERNATIVES { a #OPEN-TYPE, b #INT (0..63) } a #OPEN-TYPE ::= { ENCODING-SPACE SIZE 8 EXHIBITS HANDLE "
                           "\"kind\" AT { 0..1 } AS number:2 } b #INT ::= { ENCODING { ENCODING-SPACE SIZE 8 ENCODING positive-int EXHIBITS "
                           "HANDLE \"kind\" AT { 0..1 } AS number:0 } } load #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE "
                           "\"kind\" }", "a | b | load"),
          ((("a", b"\x9a"), "10 011010"), (("b", 26), "00 011010")), ((("a", b"\x1a"), "handle"),)),
    # an open type that nothing knows more of
    Coded("23.10.5.3", one("#OPEN-TYPE", "ENCODING-SPACE SIZE 16"), ((b"\x12\x34", "00010010 00110100"),),
          ((b"\x12", "8 bits of its space are unused"), (b"\x12\x34\x56", "do not fit"), (Contained(5), "names no type"))),
    Coded("23.10.5.3", one("#OPEN-TYPE", "ENCODING-SPACE SIZE 12"), unwritten=((b"\x12", "4 bits of its space are unused"),),
          unread=(("00010010 0011", "its 12 bits are no whole octets"),)),
    # what tells a type stands around the value, and its end is that of the type
    told(f"SEQUENCE {{ {_ID}, s SEQUENCE {{ x BOOLEAN, v CARGO.&Type ({{Cargo}}{{@id}}) }} }}",
         (({"id": 2, "s": {"x": True, "v": Contained(5)}}, "010 10 00000101", {"id": 2, "s": {"x": True, "v": b"\x02\x01\x05"}}),
          ({"id": 1, "s": {"x": True, "v": Contained(True)}}, "001 10 10", {"id": 1, "s": {"x": True, "v": _YES}})),
         "#Two ::= #INT (0..3) open #OPEN-TYPE ::= { ENCODING-SPACE SIZE self-delimiting-values UNKNOWN IS #Two }", "two | open"),
    told(f"SEQUENCE {{ {_ID}, x BOOLEAN, v {_ANY} }}",
         (({"id": 2, "x": True, "v": Contained(5)}, "010 10 00000101", {"id": 2, "x": True, "v": b"\x02\x01\x05"}),),
         "#Two ::= #INT (0..3) open #OPEN-TYPE ::= { ENCODING-SPACE SIZE self-delimiting-values UNKNOWN IS #Two }", "two | open"),
    # an addition that tells the type of another one, each an encoding of its own (X.691 19.9)
    told(f"SEQUENCE {{ x INTEGER (0..3), ..., {_ID}, v {_ANY} }}",
         (({"x": 1, "id": 2, "v": Contained(5)}, "1 01 0000001 11 00000001 01000000 00000001 00000101", {"x": 1, "id": 2, "v": _FIVE}),),
         "#Two ::= #INT (0..3) open #OPEN-TYPE ::= { ENCODING-SPACE SIZE self-delimiting-values UNKNOWN IS #Two }", "two | open"),
    # a set that has nothing but PER's objects, where a component outside of what it encodes tells the type
    told(f"SEQUENCE {{ {_ID}, x SEQUENCE {{ b BOOLEAN, v CARGO.&Type ({{Cargo}}{{@id}}) }} }}",
         (({"id": 2, "x": {"b": True, "v": Contained(5)}}, "010 1 00000001 00000101", {"id": 2, "x": {"b": True, "v": _FIVE}}),),
         "load #Load ::= { ENCODE STRUCTURE { x { ENCODE WITH PER-BASIC-UNALIGNED } STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED } line "
         "#SEQUENCE ::= { ENCODING-SPACE }", "load"),
    told(f"SEQUENCE {{ {_ID}, x SEQUENCE {{ b BOOLEAN, v CARGO.&Type ({{Cargo}}{{@id}}) }} }}",
         (({"id": 2, "x": {"b": True, "v": Contained(5)}}, "010 10100001 00001000 10000000 00000001 11111111 10100001 00000011 00000010 "
                                                           "00000001 00000101",
           {"id": 2, "x": {"b": True, "v": _FIVE}}),),
         "load #Load ::= { ENCODE STRUCTURE { x { ENCODE WITH DER } STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED } line #SEQUENCE ::= { "
         "ENCODING-SPACE }", "load"),
    # 13.2.10.2: one type in full and by a name, by the same encoding, beside others in full
    told(f"SEQUENCE {{ {_ID}, v {_ANY} }}", (({"id": 1, "v": Contained(5)}, "001 00000001 00000101", {"id": 1, "v": _FIVE}),
                                             ({"id": 2, "v": Contained(True)}, "010 00000001 10000000", {"id": 2, "v": _YES})),
         cargo="CARGO ::= CLASS { &id INTEGER (0..7), &Type } WITH SYNTAX { NUMBER &id HOLDS &Type } Cargo CARGO ::= { { NUMBER 1 HOLDS "
               "Count } | { NUMBER 1 HOLDS INTEGER (0..255) } | { NUMBER 2 HOLDS BOOLEAN } } Count ::= INTEGER (0..255) Load ::= "),
    # a DEFAULT that tells the type
    told(f"SEQUENCE {{ {_ID} DEFAULT 2, v {_ANY} }}", (({"v": Contained(5)}, "0 00000001 00000101", {"id": 2, "v": _FIVE}), ({"id": 1,
            "v": Contained(True)}, "1 001 00000001 10000000", {"id": 1, "v": _YES})),
         "line #SEQUENCE ::= { ENCODING-SPACE } #There ::= #OPTIONAL maybe #OPTIONAL ::= { REPLACE STRUCTURE WITH #Flagged ENCODED BY "
         "flagged } #Flagged {< #E >} ::= #CONCATENATION { flag #BOOL, held #E OPTIONAL-ENCODING #There } there {< REFERENCE:r >} #There "
         "::= { PRESENCE DETERMINED BY field-to-be-set USING r } fence #CONCATENATION ::= { ENCODING-SPACE } flagged {< #E >} #Flagged {< "
         "#E >} ::= { ENCODE STRUCTURE { held USE-SET OPTIONAL-ENCODING there {< flag >} STRUCTURED WITH fence } WITH PER-BASIC-UNALIGNED "
         "}", "two | line | maybe"),
    # a type that a DEFAULT behind the value tells, in the last octet
    told(f"SEQUENCE {{ v {_ANY}, {_ID} DEFAULT 1 }}", (({"v": Contained(True)}, "10", {"v": _YES, "id": 1}), ({"v": Contained(False),
            "id": 1}, "01", {"v": _NO, "id": 1})),
         f"{_ROW} open #OPEN-TYPE ::= {{ ENCODING-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER }} there "
         f"#OPTIONAL ::= {{ PRESENCE DETERMINED BY container USING OUTER }}",
         "two | line | open | there", unwritten=(({"v": Contained(5), "id": 2}, "something stands behind what its end ends"),)),
)  # fmt: skip

# 22.11, 13.2.10.6, 25.1.3 b: what a string contains is an encoding of its own.
_HOLD = " Hold ::= SEQUENCE { a INTEGER (0..7), b BOOLEAN }"
_HELD, _HAS, _PACKED = Contained({"a": 5, "b": True}), b"\x30\x06\x80\x01\x05\x81\x01\xff", b"\xb0"
_BY_PER = "ENCODED BY {joint-iso-itu-t asn1(1) packed-encoding(3) basic(0) unaligned(1)}"


def containing(
    words: str,
    bits: tuple,
    by: str = "",
    holds: str = "Hold",
    behind: str = "",
    before: str = "Load ::= ",
    **rest,
) -> Coded:
    """A string whose octets the component `n` counts, `words` being what its object says of the contents."""
    text = (
        f"{_TWO} wide #BOOLEAN ::= {{ ENCODING-SPACE SIZE 3 TRUE-PATTERN bits:'111'B FALSE-PATTERN bits:'000'B }} "
        "string {< REFERENCE:r >} #OCTETS ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE "
        f"OF octet DETERMINED BY field-to-be-used USING r }} {words} }} load #Load ::= {{ ENCODE STRUCTURE {{ v string {{< n >}} "
        "} WITH { two } COMPLETED BY PER-BASIC-UNALIGNED }"
    )
    types = f"{before}SEQUENCE {{ n INTEGER (0..7), v OCTET STRING (CONTAINING {holds} {by}){behind} }}{_HOLD}"
    return Coded("13.2.10.6", dock(text, "load"), bits, types=types, **rest)


def _unplanned(clause: str, row: Coded, refused: str) -> Unplanned:
    return Unplanned(clause, row.text, refused, row.types)


_RESET = "o #OUTER ::= { PADDING MULTIPLE OF octet }"
_WIDE = "CONTENTS-ENCODING { wide } COMPLETED BY PER-BASIC-UNALIGNED"

_THREE = "i #INTEGER ::= { ENCODING { ENCODING-SPACE SIZE 3 ENCODING positive-int } }"
_ALIGNED = " COMPLETED BY PER-BASIC-ALIGNED"
_BIT = "Load ::= SEQUENCE {{ v BIT STRING (CONTAINING {}), w BOOLEAN }}"

CONTENTS = (
    # 13.2.10.6 d: the set that is being applied
    containing("", (({"n": 1, "v": _HELD}, "001 10110000", {"n": 1, "v": _HAS}), ({"n": 1, "v": _HAS}, "001 10110000")),
               unwritten=(({"n": 2, "v": _HELD}, "what tells it says 2, and it is 1"),
                          ({"n": 1, "v": _HAS[:-1]}, "remain"), ({"n": 1, "v": Contained({"a": 5})}, "b")),
               unread=(("001 10110100", "its padding has a bit that is no zero"),
                       ("001 10100000", "v: what it contains is damaged: #Load.v(contents).b: its bits are neither"),
                       ("010 10110000 00000000", "8 bits stand behind what it contains"))),
    # c: the set of the object
    containing(_WIDE, (({"n": 1, "v": _HELD}, "001 10111100", {"n": 1, "v": _HAS}),),
               unread=(("001 10110000", "neither TRUE nor FALSE"),)),
    # a: what ENCODED BY says, whose octets are the value; b: OVERRIDE has the object's set in their place
    containing("", (({"n": 1, "v": _HELD}, "001 10110000", {"n": 1, "v": _PACKED}), ({"n": 1, "v": b"\xff"}, "001 11111111")), _BY_PER),
    containing(_WIDE, (({"n": 1, "v": _PACKED}, "001 10110000"),), _BY_PER),
    containing(f"{_WIDE} OVERRIDE TRUE", (({"n": 1, "v": _HELD}, "001 10111100", {"n": 1, "v": _PACKED}),
                                         ({"n": 1, "v": _PACKED}, "001 10111100")), _BY_PER,
               unwritten=(({"n": 1, "v": b"\xb4"}, "non-zero trailing pad bit"),)),
    containing(f"{_WIDE} OVERRIDE TRUE", (({"n": 1, "v": _HELD}, "001 10111100", {"n": 1, "v": _HAS}),)),
    # what waits for a component around the string
    containing(_WIDE, (({"n": 2, "v": Contained(Contained(True)), "id": 1}, "010 00000001 11100000 001", {"n": 2, "v": _YES, "id": 1}),
                       ({"n": 2, "v": _FIVE, "id": 2}, "010 00000001 00000101 010")), holds=_ANY, behind=f", {_ID}", before=_CARGO,
               unwritten=(({"n": 3, "v": Contained(b"\x12\x34"), "id": 4}, "has no octets by BER"),),
               unread=(("011 00000010 00010010 00110100 100", "has no octets by BER"),)),
    # 25.1.3 b: complete by itself, as the set says of #OUTER
    Coded("25.2.3", dock("o #OUTER ::= { PADDING MULTIPLE OF octet POST-PADDING one }", "o"),
          (({"v": _HELD, "w": True}, "00000001 10111111 1 1111111", {"v": _HAS, "w": True}),),
          types=f"Load ::= SEQUENCE {{ v OCTET STRING (CONTAINING Hold), w BOOLEAN }}{_HOLD}"),
    Coded("25.2.3", dock("o #OUTER ::= { PADDING MULTIPLE OF bit }", "o"), ((_HELD, "00000100 1011", BitString(_HAS, 0)),),
          types=f"Load ::= BIT STRING (CONTAINING Hold){_HOLD}"),
    Coded("25.2.4", dock("o #OUTER ::= { PADDING MULTIPLE OF bit }", "o"),
          unwritten=((_HELD, "the 4 bits of what it contains are no whole octets"),),
          types=f"Load ::= OCTET STRING (CONTAINING Hold){_HOLD}"),
    Coded("25.3.5", dock("o #OUTER ::= { ADDED BITS DECODING silently-ignore }", "o"), ((_HELD, "00000001 10110000", _HAS),),
          read=(("00000010 10110000 11111111", _HAS),), types=f"Load ::= OCTET STRING (CONTAINING Hold){_HOLD}"),
    # a decoder goes on behind the string: what it gives has no place for the signal, and the next value is none of its own
    Coded("25.3.5 b", dock("o #OUTER ::= { ADDED BITS DECODING signal-application }", "o"),
          (({"v": _HELD, "w": True}, "00000001 10110000 1 0000000", {"v": _HAS, "w": True}),),
          read=(("00000010 10110000 11111111 1 0000000", {"v": _HAS, "w": True}),),
          types=f"Load ::= SEQUENCE {{ v OCTET STRING (CONTAINING Hold), w BOOLEAN }}{_HOLD}"),
    *(Coded("25.3.5", dock(f"o #OUTER ::= {{ ADDED BITS DECODING {added} }}", "o"), (({"v": _HELD, "w": True}, "00000001 10110000 1 0000000",
                                                                                      {"v": _HAS, "w": True}),),
            unread=(("00000010 10110000 11111111 1 0000000", "8 bits stand behind what it contains"),),
            types=f"Load ::= SEQUENCE {{ v OCTET STRING (CONTAINING Hold), w BOOLEAN }}{_HOLD}") for added in ("hard-error", "next-value")),
    # 21.3: OUTER is the end of what the string contains, and not that of the message
    Coded("22.7.2.8", dock(f"{_TWO} all #SEQUENCE-OF ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE SIZE variable-with-determinant "
                           "DETERMINED BY container USING OUTER } }", "two | all"),
          (({"v": Contained({"a": 5, "b": [True, False]}), "w": True}, "00000001 101 1001 0 10",
            {"v": b"\x30\x0b\x80\x01\x05\xa1\x06" + _YES + _NO, "w": True}),),
          types="Load ::= SEQUENCE { v OCTET STRING (CONTAINING SEQUENCE { a INTEGER (0..7), b SEQUENCE OF BOOLEAN }), w BOOLEAN }"),
    # an encoder that reads back what it wrote has what a string contains, too
    Coded("22.11.4", dock("v #OCTET-STRING ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF octet "
                          "DETERMINED BY container USING OUTER } } line #SEQUENCE ::= { ENCODING-SPACE }", "v | line"),
          (({"a": True, "v": Contained(5)}, "1 101 00000", {"a": True, "v": b"\x02\x01\x05"}),
           ({"a": True, "v": b"\x02\x01\x05"}, "1 101 00000")),
          types="Load ::= SEQUENCE { a BOOLEAN, v OCTET STRING (CONTAINING INTEGER (0..7)) }"),
    Coded("22.11.4", dock("v #BIT-STRING ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY "
                          "container USING OUTER } CONTENTS-ENCODING { either } COMPLETED BY PER-BASIC-UNALIGNED } either #INTEGER ::= { "
                          "ENCODE-DECODE { ENCODING { ENCODING-SPACE SIZE 8 ENCODING positive-int } } DECODE AS IF { ENCODING { "
                          "ENCODING-SPACE SIZE 16 ENCODING positive-int } } }", "v"),
          unread=(("00000101", "its space of 16 bits is longer than the encoding"),), read=(("00000000 00000101",
                  {"v": BitString(b"\x02\x01\x05", 0)}),),
          types="Load ::= SEQUENCE { v BIT STRING (CONTAINING INTEGER (0..7)) }"),
    # 22.11.2.2: contents within contents, whose rules another set takes the place of
    containing(f"{_WIDE} OVERRIDE TRUE", (({"n": 3, "v": Contained({"a": True, "w": Contained(True)})}, "011 111 00000001 11100000 "
                                           "00000", {"n": 3, "v": b"\x80\xc0\x00"}),), _BY_PER, "SEQUENCE { a BOOLEAN, w OCTET STRING "
                                        "(CONTAINING BOOLEAN) }"),
    # 25.1.8: what a bit string contains stands alone as PER has it where PER's own object encodes it (X.691 11.1.3.2, 11.1.4)
    Coded("25.1.8", dock(_THREE, "i"), (({"v": Contained({"a": True, "n": 2}), "w": True}, "00000100 1 010 1",
                                         {"v": BitString(b"\x30\x06\x80\x01\xff\x81\x01\x02", 0), "w": True}),),
          unread=(("00000101 1 010 0 1", "1 bits stand behind what it contains"),),
          types=_BIT.format("SEQUENCE { a BOOLEAN, n INTEGER (0..3) }")),
    Coded("25.1.8", dock(_THREE, "i", _ALIGNED), (({"v": Contained({"a": True, "n": 2}), "w": True}, "00001000 1 010 0000 1",
                                                   {"v": BitString(b"\x30\x06\x80\x01\xff\x81\x01\x02", 0), "w": True}),),
          unread=(("00000100 1 010 1", "ends within its padding"),), types=_BIT.format("SEQUENCE { a BOOLEAN, n INTEGER (0..3) }")),
    Coded("25.1.8", dock(_NOTHING, "nil"), (({"v": Contained({"n": NULL}), "w": True}, "00000001 0 1",
                                             {"v": BitString(b"\x30\x02\x80\x00", 0), "w": True}),),
          unread=(("00000000 1", "ends within its padding"), ("00000001 1 1", "its padding has a bit that is no zero")),
          types=_BIT.format("SEQUENCE { n NULL }")),
    Coded("25.1.8", dock(_NOTHING, "nil", _ALIGNED), (({"v": Contained({"n": NULL}), "w": True}, "00001000 00000000 1",
                                                       {"v": BitString(b"\x30\x02\x80\x00", 0), "w": True}),),
          types=_BIT.format("SEQUENCE { n NULL }")),
    # and as an object for #OUTER without a word in it says where another object does
    Coded("25.1.8", dock(_TWO, "two"), (({"v": Contained(True), "w": True}, "00001000 10 000000 10",
                                         {"v": BitString(b"\x01\x01\xff", 0), "w": True}),),
          unread=(("00000010 10 10", "ends within its padding"),), types=_BIT.format("BOOLEAN")),
    # b, of a bit string that the end of the encoding ends
    Coded("13.2.10.6", dock(f"{_TWO} wide #BOOLEAN ::= {{ ENCODING-SPACE SIZE 3 TRUE-PATTERN bits:'111'B FALSE-PATTERN bits:'000'B }} string "
                            f"#BIT-STRING ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY container USING OUTER }} "
                            f"{_WIDE} OVERRIDE TRUE }}", "two | string"),
          ((_HELD, "00101111", BitString(b"\x2c", 2)), (BitString(b"\x2c", 2), "00101111")),
          ((BitString(b"\x2c", 3), "truncated"), (BitString(b"\x2c", 1), "here it is 6 of 7 bits")),
          types=f"Load ::= BIT STRING (CONTAINING Hold {_BY_PER}) Hold ::= SEQUENCE {{ a INTEGER (0..31), b BOOLEAN }}"),
)  # fmt: skip

# 22.1: what stands in the place of another structure. #Marked has a pad of two bits before that, #Flagged a bit that says
# whether it is there, and #Counted a number of three bits that its own object sets.
_SWAPS = (
    "#Marked {< #E >} ::= #CONCATENATION { mark #PAD, held #E } mark #PAD ::= { ENCODING-SPACE SIZE 2 PAD-PATTERN bits:'10'B } "
    "marked {< #E >} #Marked {< #E >} ::= { ENCODE STRUCTURE { mark mark } WITH PER-BASIC-UNALIGNED } "
    "marked-by {< #E, #ENCODINGS:Set >} #Marked {< #E >} ::= { ENCODE STRUCTURE { mark mark STRUCTURED WITH line } WITH Set } "
    "line #CONCATENATION ::= { ENCODING-SPACE } #There ::= #OPTIONAL "
    "#Flagged {< #E >} ::= #CONCATENATION { flag #BOOL, held #E OPTIONAL-ENCODING #There } "
    "there {< REFERENCE:r >} #There ::= { PRESENCE DETERMINED BY field-to-be-set USING r } "
    "flagged {< #E, #ENCODINGS:Set >} #Flagged {< #E >} ::= { ENCODE STRUCTURE { held USE-SET OPTIONAL-ENCODING "
    "there {< flag >} STRUCTURED WITH line } WITH Set } #Counted {< #E >} ::= #CONCATENATION { count #INT (0..7), held #E } "
)
_MARKED = "REPLACE STRUCTURE WITH #Marked ENCODED BY marked"


def swapped(load: str, objects: str = "load") -> str:
    return dock(f"{load} {_SWAPS}", objects)


def counted(held: str) -> str:
    """The object of #Counted whose text for what it holds is `held`."""
    return f"counted {{< #E >}} #Counted {{< #E >}} ::= {{ ENCODE STRUCTURE {{ held {held} }} WITH PER-BASIC-UNALIGNED }}"


def replaced(words: str) -> str:
    """A concatenation of a component that is always there and one that may lack, with a replacement."""
    return swapped("#Load ::= #CONCATENATION { a #INT (0..15), b #INT (0..7) OPTIONAL-ENCODING #Maybe } #Maybe ::= #OPTIONAL "
                   f"maybe #Maybe ::= {{ PRESENCE DETERMINED BY container USING OUTER }} load #CONCATENATION ::= {{ REPLACE {words} "
                   "ENCODING-SPACE }", "load | maybe")  # fmt: skip


#: An optional component that a pointer of six bits leads to, which stands before all components.
_POINTED = (
    "#Pointed {< #E >} ::= #CONCATENATION { held #E OPTIONAL-ENCODING #There } #Ptr ::= #INT (0..63) "
    "leads {< REFERENCE:r >} #There ::= { ALIGNED TO ANY octet START-POINTER r PRESENCE DETERMINED BY pointer } "
    "pointed {< #E, REFERENCE:r, #ENCODINGS:Set >} #Pointed {< #E >} ::= { ENCODE STRUCTURE { held USE-SET OPTIONAL-ENCODING "
    "leads {< r >} STRUCTURED WITH line } WITH Set } "
    "load #CONCATENATION ::= { REPLACE OPTIONALS WITH #Pointed ENCODED BY pointed INSERT AT HEAD #Ptr ENCODING-SPACE }"
)
_LINKED = (
    "#Linked {< #E >} ::= #CONCATENATION { more #BOOL, held #E } list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPLACE COMPONENT "
    "WITH #Linked REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY flag-to-be-set USING more } }"
)


def beside_each_other(many: int) -> str:
    """Components of which each has a class and an object of its own."""
    parts = ", ".join(f"c{i} #C{i}" for i in range(many))
    named = " ".join(f"#C{i} ::= #BOOL o{i} #C{i} ::= {{ ENCODING-SPACE }}" for i in range(many))
    return dock(
        f"#Load ::= #CONCATENATION {{ {parts} }} {_LINE} {named}",
        " | ".join(("line", *(f"o{i}" for i in range(many)))),
    )


def boxes(depth: int) -> str:
    """A boolean in a structure of one component, and that one's constructor in another such structure, and so on."""
    row = "".join(
        f"#C{i} {{< #E >}} ::= #CONCATENATION {{ held #E }} c{i} {{< #E >}} #C{i} {{< #E >}} ::= {{ ENCODE STRUCTURE {{ "
        f"STRUCTURED WITH l{i} }} WITH PER-BASIC-UNALIGNED }} l{i} #CONCATENATION ::= {{ "
        + (
            f"REPLACE STRUCTURE WITH #C{i + 1} ENCODED BY c{i + 1} }} "
            if i < depth
            else "ENCODING-SPACE } "
        )
        for i in range(depth + 1)
    )
    return dock(
        f"#Load ::= #BOOL {row}load #Load ::= {{ REPLACE STRUCTURE WITH #C0 ENCODED BY c0 }}",
        "load",
    )


SWAPS = (
    # 22.1.3.1: a field, by its name
    Coded("22.1.3.1", swapped(f"#Load ::= #BOOL load #Load ::= {{ {_MARKED} }}"), ((True, "10 1"), (False, "10 0")),
          ((1, "expected bool"),), (("10", "truncated"),), (("01 1", True),)),
    Coded("22.1.3.1", swapped(f"#Load ::= #NUL load #Load ::= {{ {_MARKED} }}"), ((NULL, "10"),)),
    Coded("22.1.3.1", swapped(f"#Load ::= #CHARS (SIZE (1)) load #Load ::= {{ REPETITION-ENCODING {{ {_MARKED} }} }}"),
          (("a", "10 00000001 01100001"),), (("ab", "outside"),), (("10 00000010 01100001 01100001", "outside"),)),
    Coded("23.7.2.5", swapped("#Load ::= #CONCATENATION { a #INT (0..15), b #INT (0..255) } i #INT ::= { ENCODINGS { { IF "
                              f"test-upper-bound less-than 100 {_MARKED} }}, {{ ELSE ENCODING-SPACE SIZE 8 ENCODING positive-int }} }} }}",
                              "i"), (({"a": 5, "b": 9}, "10 0101 00001001"),), (({"a": 16, "b": 9}, "16 outside"),)),
    # a length before an octet string, and a number before a list: fields that nobody gives a value (22.1.2.6)
    Coded("22.1.1.7", swapped("#Load ::= #OCTETS load #Load ::= { REPETITION-ENCODING { REPLACE STRUCTURE WITH #Counted ENCODED BY "
                              f"counted }} }} {counted('sized {< count >}')} sized {{< REFERENCE:r >}} #OCTETS ::= {{ REPETITION-ENCODING {{ "
                              "REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF octet DETERMINED BY field-to-be-set USING r } }"),
          ((b"", "000"), (b"\x01\x02", "010 00000001 00000010")), ((bytes(8), "8 outside the constrained range 0..7"),),
          (("011 00000001 00000010", "longer than the encoding"),)),
    Coded("22.1.3.2", swapped("#Load ::= #SEQUENCE-OF { #INT (0..15) } load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH list } WITH "
                              "PER-BASIC-UNALIGNED } list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPLACE STRUCTURE WITH #Counted ENCODED BY counted } } "
                              f"{counted('{ ENCODE STRUCTURE { STRUCTURED WITH some {< count >} } WITH PER-BASIC-UNALIGNED }')} some "
                              "{< REFERENCE:r >} #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant "
                              "MULTIPLE OF repetitions DETERMINED BY field-to-be-set USING r } }"),
          (([], "000"), ([1, 2, 3], "011 0001 0010 0011")), (([0] * 8, "8 outside"),), (("010 0001", "its space of 8 bits is longer than the encoding"),)),
    # a constructor, with all that is in it
    Coded("22.1.3.2", swapped("#Load ::= #CONCATENATION { a #INT (0..15), b #BOOL } load #CONCATENATION ::= { REPLACE STRUCTURE WITH #Counted "
                              f"ENCODED BY counted }} {counted('{ ENCODE STRUCTURE { STRUCTURED WITH long {< count >} } WITH PER-BASIC-UNALIGNED }')} "
                              "long {< REFERENCE:r >} #CONCATENATION ::= { ENCODING-SPACE SIZE variable-with-determinant USING r }"),
          (({"a": 5, "b": True}, "101 0101 1"),), (({"a": 5}, "no value is given for it"),),
          (("110 0101 1 0", "belong to nothing in it"), ("100 0101 1", "truncated"))),
    Coded("22.1.3.2", swapped("#Load ::= #ALTERNATIVES { a #INT (0..15), b #BOOL } load #ALTERNATIVES ::= { REPLACE STRUCTURE WITH #Counted "
                              f"ENCODED BY counted }} {counted('{ ENCODE STRUCTURE { STRUCTURED WITH which {< count >} } WITH PER-BASIC-UNALIGNED }')} "
                              "which {< REFERENCE:r >} #ALTERNATIVES ::= { ALTERNATIVE USING r }"),
          ((("a", 5), "000 0101"), (("b", True), "001 1")), unread=(("010 1", "there is no alternative 2"),)),
    # 22.1.1.7 b to e: components, each with its absence
    Coded("22.1.1.7", replaced("ALL COMPONENTS WITH #Flagged ENCODED BY flagged"),
          (({"a": 5, "b": 2}, "1 0101 1 010"), ({"a": 5}, "1 0101 0")), (({"b": 2}, "no value is given for it"),),
          (("0 1 010", "has no value for it"),)),
    Coded("22.1.1.8", replaced("COMPONENT WITH #Flagged ENCODED BY flagged"), (({"a": 5, "b": 2}, "1 0101 1 010"),)),
    Coded("22.1.1.7", replaced("OPTIONALS WITH #Flagged ENCODED BY flagged"), (({"a": 5, "b": 2}, "0101 1 010"), ({"a": 5}, "0101 0"))),
    Coded("22.1.1.7", replaced("NON-OPTIONALS WITH #Marked ENCODED BY marked"),
          (({"a": 5, "b": 2}, "10 0101 010"), ({"a": 5}, "10 0101"))),
    Coded("22.1.1.7", replaced("NON-OPTIONALS WITH #Marked ENCODED BY marked AND OPTIONALS WITH #Flagged ENCODED BY flagged"),
          (({"a": 5, "b": 2}, "10 0101 1 010"), ({"a": 5}, "10 0101 0"))),
    Coded("22.1.3.4", replaced("OPTIONALS WITH #Marked ENCODED BY marked"), (({"a": 5, "b": 2}, "0101 10 010"),),
          (({"a": 5}, "is absent, and the structure in its place always has it"),)),
    # without ENCODED BY, the set encodes the structure (22.1.3.8)
    Coded("22.1.3.8", swapped("#Load ::= #CONCATENATION { a #INT (0..15), b #BOOL } #Pair {< #E >} ::= #Two { mark #PAD, held #E } #Two ::= "
                              "#CONCATENATION two #Two ::= { ENCODING-SPACE } load #CONCATENATION ::= { REPLACE COMPONENT WITH #Pair "
                              "ENCODING-SPACE }", "load | two | mark"), (({"a": 5, "b": True}, "10 0101 10 1"),)),
    Coded("22.1.3.8", swapped("#Load ::= #CONCATENATION { a #INTEGER (0..15) } #Pair {< #E >} ::= #SEQUENCE { none #NULL, mark #PAD, held #E } "
                              "load #CONCATENATION ::= { REPLACE COMPONENT WITH #Pair ENCODING-SPACE }", "load | mark"),
          (({"a": 5}, "10 0101"),)),
    # 22.1.3.6: one head for each component that is replaced, before them all. A pointer counts from its own start
    Coded("22.1.3.6", swapped("#Load ::= #CONCATENATION { a #INT (0..15) OPTIONAL-ENCODING #OPTIONAL, c #INT (0..255), b #INT (0..15) "
                              f"OPTIONAL-ENCODING #OPTIONAL }} {_POINTED}"),
          (({"a": 5, "b": 3, "c": 255}, "010000 011010 0000 0101 11111111 0000 0011"), ({"c": 1}, "000000 000000 00000001"),
           ({"b": 3, "c": 1}, "000000 010010 00000001 0000 0011"), ({"a": 9, "c": 1}, "010000 000000 0000 1001 00000001")),
          unread=(("001011 000000 0000 1001 00000001", "leads backwards"), ("010000 001010 0000 0101 00000001", "leads backwards"),
                  ("111111 000000 00000001", "ends before it"))),
    # 22.1.3.3: a component by the object for its optionality
    Coded("22.1.3.3", swapped("#Load ::= #CONCATENATION { a #INT (0..15) OPTIONAL-ENCODING #Maybe, b #BOOL } #Maybe ::= #OPTIONAL maybe #Maybe "
                              "::= { REPLACE STRUCTURE WITH #Flagged ENCODED BY flagged } load #CONCATENATION ::= { ENCODING-SPACE }",
                              "load | maybe"), (({"a": 5, "b": True}, "1 0101 1"), ({"b": True}, "0 1"))),
    Coded("22.1.3.3", swapped("maybe #OPTIONAL ::= { REPLACE STRUCTURE WITH #Flagged ENCODED BY flagged }", "maybe"),
          (({"a": 5, "b": 3, "c": False}, "0 1 0101 0011 1 0"), ({"b": 3, "c": True}, "0 0 0011 0"),
           ({"b": 3}, "0 0 0011 0", {"b": 3, "c": True})), read=(("0 0 0011 1 1", {"b": 3, "c": True}),),
          types="Load ::= SEQUENCE { a INTEGER (0..15) OPTIONAL, b INTEGER (0..15), c BOOLEAN DEFAULT TRUE, ... }"),
    # an element deeper in the structure, and the absence of what it is in
    Coded("22.1.3.5", swapped("#Load ::= #CONCATENATION { a #INT (0..15) OPTIONAL-ENCODING #Maybe, b #BOOL } #Maybe ::= #OPTIONAL maybe #Maybe "
                              "::= { REPLACE STRUCTURE WITH #Boxed ENCODED BY boxed } load #CONCATENATION ::= { ENCODING-SPACE } "
                              "#Boxed {< #E >} ::= #CONCATENATION { flag #BOOL, box #Box {< #E >} OPTIONAL-ENCODING #There } "
                              "#Box {< #E >} ::= #CONCATENATION { none #NUL, held #E, tail #PAD } tail #PAD ::= { ENCODING-SPACE PAD-PATTERN "
                              "bits:'01'B } boxed {< #E >} #Boxed {< #E >} ::= { ENCODE STRUCTURE { box USE-SET OPTIONAL-ENCODING "
                              "there {< flag >} STRUCTURED WITH line } WITH { tail } COMPLETED BY PER-BASIC-UNALIGNED }", "load | maybe"),
          (({"a": 5, "b": True}, "1 0101 01 1"), ({"b": True}, "0 1"))),
    # structures within structures, and a type within itself
    Coded("22.1.4", swapped(f"#Load ::= #BOOL inner #BOOL ::= {{ {_MARKED} }} outer {{< #E >}} #Marked {{< #E >}} ::= {{ ENCODE STRUCTURE {{ mark "
                            "mark, held inner } WITH PER-BASIC-UNALIGNED } load #Load ::= { REPLACE STRUCTURE WITH #Marked ENCODED BY outer }"),
          ((True, "10 10 1"),)),
    Coded("22.1.4", swapped("maybe #OPTIONAL ::= { REPLACE STRUCTURE WITH #Flagged ENCODED BY flagged }", "maybe"),
          (({"n": 1}, "001 0"), ({"n": 1, "next": {"n": 2, "next": {"n": 3}}}, "001 1 010 1 011 0")),
          types="Load ::= SEQUENCE { n INTEGER (0..7), next Load OPTIONAL }"),
    # 22.7.2.7: a flag beside each element
    Coded("22.7.2.7", dock(f"#Load ::= #SEQUENCE-OF {{ #INT (0..15) }} {_LINKED}", "list"),
          (([7], "0 0111"), ([1, 2, 3], "1 0001 1 0010 0 0011")), (([], "no element with a flag that ends it"),),
          (("1 0001", "truncated"),)),
    Coded("22.7.2.7", dock(_LINKED.replace("#CONCATENATION", "#SEQUENCE").replace("#BOOL", "#BOOLEAN"), "list"),
          (([[1, 2], [3]], "1 1 01 0 10 0 0 11"),), types="Load ::= SEQUENCE OF SEQUENCE OF INTEGER (0..3)"),
    Coded("22.7.2.7", dock(_LINKED, "list"),
          (([("n", 1), ("l", [("n", 2), ("n", 3)]), ("n", 0)], "1 0 01 1 1 1 0 10 0 0 11 0 0 00"),),
          types="Load ::= SEQUENCE OF CHOICE { n INTEGER (0..3), l Load }"),
    # the tags of a component go with it, those that BER has and those of the text (22.1.3.4)
    Coded("22.1.3.4", swapped("held {< #E >} #Marked {< #E >} ::= { ENCODE STRUCTURE { mark mark } WITH DER } load #SEQUENCE ::= { REPLACE "
                              "COMPONENT WITH #Marked ENCODED BY held ENCODING-SPACE }"),
          (({"a": 5, "b": ("x", True), "c": 7, "d": True}, "10 10000000 00000001 00000101 10 10100001 00000011 10000000 00000001 11111111 "
            "10 10000010 00000001 00000111 10 10100011 00000011 00000001 00000001 11111111"),),
          types="Load ::= SEQUENCE { a INTEGER, b CHOICE { x BOOLEAN, y NULL }, c Three, d Nine } Three ::= [APPLICATION 3] INTEGER "
                "Nine ::= [9] EXPLICIT BOOLEAN"),
    Coded("22.10.2.4", swapped("#Load ::= #CONCATENATION { a [#TAG(2)] #BOOL, b [#TAG(1)] #INT (0..3) } #Same {< #E >} ::= #E tag #TAG ::= { "
                               "ENCODING-SPACE SIZE 2 } load #CONCATENATION ::= { REPLACE COMPONENT WITH #Same ENCODING-SPACE CONCATENATION "
                               "ORDER tag }", "load | tag"), (({"a": True, "b": 2}, "01 10 10 1"),)),
    # 22.1.1.11: an object exhibits the handle that the one of the structure does
    Coded("22.1.1.11", swapped("#Load ::= #ALTERNATIVES { a #A, b #B } #A ::= #INT (0..15) #B ::= #BOOL one {< #E >} #Marked {< #E >} ::= { ENCODE "
                               "STRUCTURE { mark first STRUCTURED WITH one-line } WITH PER-BASIC-UNALIGNED } two {< #E >} #Marked {< #E >} ::= { "
                               "ENCODE STRUCTURE { mark mark STRUCTURED WITH two-line } WITH PER-BASIC-UNALIGNED } first #PAD ::= { "
                               "ENCODING-SPACE SIZE 2 PAD-PATTERN bits:'01'B } one-line #CONCATENATION ::= { ENCODING-SPACE EXHIBITS HANDLE "
                               "\"kind\" AT { 0..1 } AS bits:'01'B } two-line #CONCATENATION ::= { ENCODING-SPACE EXHIBITS HANDLE \"kind\" AT "
                               "{ 0..1 } AS bits:'10'B } a #A ::= { ENCODING { REPLACE STRUCTURE WITH #Marked ENCODED BY one } } b #B ::= { "
                               "REPLACE STRUCTURE WITH #Marked ENCODED BY two } load #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle "
                               "HANDLE \"kind\" }", "load | a | b"),
          ((("a", 9), "01 1001"), (("b", True), "10 1")), unread=(("11 1001", "no handle tells its alternative"),)),
    # a pad that is replaced needs no value, a flag that is absent is not that of the element before
    Coded("22.1.4", swapped("#Load ::= #CONCATENATION { p #PAD, b #BOOL } pad #PAD ::= { REPLACE STRUCTURE WITH #Marked ENCODED BY "
                            "marked-pad } marked-pad {< #E >} #Marked {< #E >} ::= { ENCODE STRUCTURE { mark mark, held blank STRUCTURED "
                            "WITH line } WITH PER-BASIC-UNALIGNED } blank #PAD ::= { ENCODING-SPACE SIZE 2 PAD-PATTERN bits:'10'B "
                            "}", "pad"), (({"b": True}, "10 10 1"),)),
    Coded("22.7.2.7", dock("#Load ::= #SEQUENCE-OF { #INT (0..7) } #Flagged {< #E >} ::= #SEQUENCE { more #BOOL OPTIONAL-ENCODING "
                           "#OPTIONAL, v #E } list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPLACE COMPONENT WITH #Flagged "
                           "REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY flag-to-be-set USING more } }", "list"),
          unwritten=(([1], "what tells it does not stand before it"),), unread=(("0 001", "what tells it does not stand before it"),
                                                                                ("1 1 001 0 010", "the field more is there, and nothing gives it a value"))),
    Coded("22.1.2.6", dock("load #Load ::= { ENCODING { REPLACE STRUCTURE WITH #C ENCODED BY how } } #C {< #V >} ::= #SEQUENCE { x #BOOLEAN "
                           "OPTIONAL-ENCODING #OPTIONAL, v #V } how {< #V >} #C {< #V >} ::= { ENCODE WITH PER-BASIC-UNALIGNED }", "load"),
          ((5, "0 101"),), unread=(("1 1 101 000", "the field x is there, and nothing gives it a value"),), types="Load ::= INTEGER (0..7)"),
    # 22.1.2.6: the others are auxiliary, and a null needs no value, where the set encodes the structure as one
    Coded("22.1.2.6", dock("#Load ::= #CONCATENATION { a #BOOLEAN, b #INTEGER (0..15) } #Other {< #E >} ::= #SEQUENCE { none #NULL, held "
                           "#E } load #CONCATENATION ::= { REPLACE COMPONENT WITH #Other ENCODING-SPACE }", "load"), (({"a": True,
                           "b": 5}, "1 0101"),)),
    Coded("22.1.3.5", dock(f"#Load ::= #CONCATENATION {{ a #BOOL, b #INT (0..15) }} #Other {{< #E >}} ::= #CONCATENATION {{ held [#TAG(5)] "
                           f"#E }} {_T3} other {{< #E >}} #Other {{< #E >}} ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH line }} WITH Tags "
                           f"}} Tags #ENCODINGS ::= {{ t }} COMPLETED BY PER-BASIC-UNALIGNED {_LINE} load #CONCATENATION ::= {{ REPLACE "
                           f"COMPONENT WITH #Other ENCODED BY other ENCODING-SPACE }}", "load"),
          (({"a": True, "b": 5}, "101 1 101 0101"),), unread=(("100 1 101 0101", "the tag 4 stands where 5 is"),)),
    # by DER, whose set has an object for every class of a type, in a structure that DER does not encode
    Coded("22.1.3.8", dock("#Other {< #E >} ::= #SEQUENCE { held #E } whole #SEQUENCE ::= { REPLACE COMPONENT WITH #Other ENCODED BY "
                           "by-der ENCODING-SPACE } by-der {< #E >} #Other {< #E >} ::= { ENCODE WITH DER }", "whole"), (({"a": True},
                           "00110000 00000011 10000000 00000001 11111111"),), types="Load ::= SEQUENCE { a BOOLEAN }"),
    Coded("22.1.3.8", dock("#Other {< #E >} ::= #SEQUENCE { held #E } whole #SEQUENCE ::= { REPLACE COMPONENT WITH #Other ENCODED BY "
                           "by-der ENCODING-SPACE } by-der {< #E >} #Other {< #E >} ::= { ENCODE WITH DER }", "whole"),
          (({"a": 5, "b": True}, "00110000 00000011 10000011 00000001 00000101 00110000 00000101 01100101 00000011 00000001 00000001 11111111"),),
          types="Load ::= SEQUENCE { a [3] INTEGER, b [APPLICATION 5] EXPLICIT BOOLEAN }"),
    Coded("22.1.3.8", dock("#Other {< #E >} ::= #SEQUENCE { held #E OPTIONAL-ENCODING #OPTIONAL } whole #SEQUENCE ::= { REPLACE OPTIONALS "
                           "WITH #Other ENCODED BY by-der ENCODING-SPACE } by-der {< #E >} #Other {< #E >} ::= { ENCODE WITH DER "
                           "}", "whole"), (({"a": 5, "b": True}, "101 00110000 00000011 00000001 00000001 "
                                            "11111111"), ({"a": 5}, "101 00110000 00000000")),
          types="Load ::= SEQUENCE { a [3] INTEGER (0..7), b BOOLEAN OPTIONAL }"),
    Coded("22.1.3.8", dock("#Other {< #E >} ::= #SEQUENCE { h #SEQUENCE { z #NULL, held #E OPTIONAL-ENCODING #OPTIONAL } } whole #SEQUENCE ::= { "
                           "REPLACE OPTIONALS WITH #Other ENCODED BY by-der ENCODING-SPACE } by-der {< #E >} #Other {< #E >} ::= { ENCODE WITH "
                           "DER }", "whole"), (({"b": True}, "00110000 00000111 00110000 00000101 00000101 00000000 10000000 00000001 11111111"),
                                               ({}, "00110000 00000100 00110000 00000010 00000101 00000000")),
          types="Load ::= SEQUENCE { b BOOLEAN OPTIONAL }"),
    # 22.1.3.3: the outermost of what may lack is without it
    Coded("22.1.3.3", swapped("#Load ::= #CONCATENATION { a #INT (0..15) OPTIONAL-ENCODING #Maybe, b #BOOL } #Maybe ::= #OPTIONAL maybe "
                              "#Maybe ::= { REPLACE STRUCTURE WITH #Twice ENCODED BY twice } load #CONCATENATION ::= { ENCODING-SPACE } "
                              "#Twice {< #E >} ::= #CONCATENATION { f #BOOL, box #Box {< #E >} OPTIONAL-ENCODING #There } #Box {< #E >} "
                              "::= #CONCATENATION { g #BOOL, held #E OPTIONAL-ENCODING #There } twice {< #E >} #Twice {< #E >} ::= { "
                              "ENCODE STRUCTURE { box box {< #E >} OPTIONAL-ENCODING there {< f >} STRUCTURED WITH line } WITH "
                              "PER-BASIC-UNALIGNED } box {< #E >} #Box {< #E >} ::= { ENCODE STRUCTURE { held USE-SET OPTIONAL-ENCODING "
                              "there {< g >} STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }",
                              "load | maybe"), (({"a": 5, "b": True}, "1 1 0101 1"), ({"b": True}, "0 1")), read=(("1 0 1", {"b": True}),)),
    # 22.1.3.7 c: no set is asked for where the object says all
    Coded("22.1.3.7", swapped("#Load ::= #CONCATENATION { a #BOOL } inner #BOOL ::= { REPLACE STRUCTURE WITH #Marked ENCODED BY marked } "
                              "load #Load ::= { ENCODE STRUCTURE { a inner STRUCTURED WITH line } }"),
          (({"a": True}, "10 1"),)),
    # 22.7.2.7: a flag in a structure of its own, which the set would encode as one
    Coded("22.7.2.7", dock("#Load ::= #SEQUENCE-OF { #INTEGER (0..7) } #Flagged {< #E >} ::= #SEQUENCE { h #SEQUENCE { x #BOOLEAN, more "
                           "#BOOLEAN }, v #E } list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPLACE COMPONENT WITH #Flagged "
                           "REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY flag-to-be-set USING more } }", "list"),
          unwritten=(([1, 2], "#Load.*.h.x: no value is given for it, and nothing sets it"),), read=(("0 1 001 1 0 010", [1, 2]),)),
    # 17.1.4: definitions within one another, and any number of them beside each other
    Coded("17.1.4", boxes(30), ((True, "1"),)),
    Coded("17.1.4", beside_each_other(70), (({f"c{i}": i % 3 > 0 for i in range(70)}, "011" * 23 + "0"),)),
    # 22.1.1.7 e: two replacements, each with heads of its own
    Coded("22.1.3.6", swapped("#Load ::= #CONCATENATION { a #INT (0..15), b #INT (0..7) OPTIONAL-ENCODING #OPTIONAL } #One ::= #INT (0..3) "
                              "#Sized {< #E >} ::= #CONCATENATION { held #E } sized {< #E, REFERENCE:r, #ENCODINGS:Set >} #Sized {< #E >} ::= { "
                              "ENCODE STRUCTURE { STRUCTURED WITH long {< r >} } WITH Set } long {< REFERENCE:r >} #CONCATENATION ::= { "
                              "ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF nibble USING r } " + _POINTED.replace(
                                  "REPLACE", "REPLACE NON-OPTIONALS WITH #Sized ENCODED BY sized INSERT AT HEAD #One AND")),
          (({"a": 5, "b": 3}, "01 001110 0101 0000 011"), ({"a": 5}, "01 000000 0101"))),
    Coded("22.1.3.1", swapped("#Load ::= #OPEN-TYPE load #Load ::= { REPLACE STRUCTURE WITH #Counted ENCODED BY counted } sized {< REFERENCE:r "
                              ">} #OPEN-TYPE ::= { ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF octet USING r } "
                              f"{counted('sized {< count >}')}"), ((b"\x12\x34", "010 00010010 00110100"), (b"", "000"))),
)  # fmt: skip


def swap(structure: str) -> str:
    """A boolean with `structure` in its place, whose parameter is #E."""
    return dock(f"#Load ::= #BOOL #Other {{< #E >}} ::= {structure} other {{< #E >}} #Other {{< #E >}} ::= {{ ENCODE STRUCTURE {{ }} WITH "
                "PER-BASIC-UNALIGNED } load #Load ::= { REPLACE STRUCTURE WITH #Other ENCODED BY other }", "load")  # fmt: skip


#: A number in three bits, the first of them 0, or in six behind a bit 1.
_SMALL = "small #INT ::= { ENCODING { ENCODING-SPACE SIZE 3 ENCODING positive-int EXHIBITS HANDLE \"form\" AT {0} AS bits:'0'B } }"
_WIDER = (
    "wide #INT ::= { ENCODING { ENCODING-SPACE SIZE 6 TRANSFORMS { { INT-TO-INT increment:32 } } ENCODING positive-int "
    "EXHIBITS HANDLE \"form\" AT {0} AS bits:'1'B } }"
)
_HOW = 'how #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE "form" }'
_FORMS = f"{_SMALL} {_WIDER} {_HOW}"


def options(names: str = "small, wide", cls: str = "#INT", more: str = _FORMS) -> str:
    """An encoder may choose from these."""
    return one(cls, f"OPTIONS {{ {names} }} WITH how", more)


def linked(depth: int, last: int) -> dict:
    """A value within itself, `last` in the innermost one."""
    value = {"c": last, "d": ("none", NULL)}
    for _ in range(depth):
        value = {"c": 1, "d": ("more", value)}
    return value


def _marked(name: str, bit: str) -> str:
    """A structure behind a bit that tells the option."""
    return (
        f"{name} #CONCATENATION ::= {{ REPLACE STRUCTURE WITH #Marked ENCODED BY {name}-by }} {name}-by {{< #V, "
        f"#ENCODINGS:Now >}} #Marked {{< #V >}} ::= {{ ENCODE STRUCTURE {{ m {name}-bit, v line STRUCTURED WITH {{ "
        f"ENCODING-SPACE EXHIBITS HANDLE \"form\" AT {{0}} AS bits:'{bit}'B }} }} WITH Now }} {name}-bit #PAD ::= {{ "
        f"ENCODING-SPACE SIZE 1 PAD-PATTERN bits:'{bit}'B }}"
    )


#: A structure within itself that has two options in each place.
_EITHER = dock(
    f"{_HOW} load #Load ::= {{ OPTIONS {{ near, far }} WITH how }} #Marked {{< #V >}} ::= #CONCATENATION {{ m #PAD, v #V }} "
    f"line #CONCATENATION ::= {{ ENCODING-SPACE }} {_marked('near', '0')} {_marked('far', '1')} bit #Count ::= {{ ENCODING {{ "
    "ENCODING-SPACE SIZE 1 ENCODING positive-int } }",
    "load | bit",
)
_NESTED = (
    "Count ::= INTEGER (0..3) Load ::= SEQUENCE { c Count, d CHOICE { none NULL, more Load } }"
)

OPTIONS = (
    # 17.7: what an encoder may choose from
    Coded("17.7.6", options(), ((0, "000"), (3, "011"), (4, "100100"), (31, "111111")),
          ((32, "no option of 2 encodes the value (X.692 17.7.6); by the last one, #Load: 7 bits do not fit into its "
                "space of 6"), (-1, "its handle is 0, none of its values"), ("a", "an integer is needed")),
          (("", "no handle tells which option"), ("10010", "longer than the encoding")), (("100 001", 1),)),
    Coded("17.7.6", options("wide, small"), ((0, "100000"), (4, "100100")), read=(("011", 3),)),
    Coded("17.7.5", options("small, rest", more=f"{_SMALL} {_HOW} rest #INT ::= {{ OPTIONS {{ ten, eleven }} WITH other }} ten "
                            "#INT ::= { ENCODING { ENCODING-SPACE SIZE 5 TRANSFORMS { { INT-TO-INT increment:16 } } ENCODING "
                            "positive-int EXHIBITS HANDLE \"more\" AT {1} AS bits:'0'B } } eleven #INT ::= { ENCODING { "
                            "ENCODING-SPACE SIZE 7 TRANSFORMS { { INT-TO-INT increment:96 } } ENCODING positive-int EXHIBITS "
                            "HANDLE \"more\" AT {1} AS bits:'1'B } } other #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle "
                            "HANDLE \"more\" EXHIBITS HANDLE \"form\" AT {0} AS bits:'1'B }"),
          ((3, "0 11"), (4, "10 100"), (7, "10 111"), (8, "11 01000"), (31, "11 11111")),
          ((32, "no option of 2 encodes"),), (("1", "no handle tells"),), (("11 00001", 1), ("10 001", 1))),
    Coded("17.7.3", dock(f"#Load ::= #CONCATENATION {{ p #BOOL, v #Item }} #Item ::= #INT {_SMALL} {_WIDER} item #Item ::= {{ "
                         "OPTIONS { small, wide } WITH { ALIGNED TO NEXT octet PADDING one ALTERNATIVE DETERMINED BY handle "
                         "HANDLE \"form\" } }", "item"),
          (({"p": False, "v": 2}, "0 1111111 010"), ({"p": True, "v": 9}, "1 1111111 101001"))),
    Coded("17.7.3", after("#INT", "OPTIONS { small, wide } WITH how {< r >}", "#INT (0..15)", f"{_SMALL} {_WIDER} how {{< "
                          "REFERENCE:p >} #ALTERNATIVES ::= { START-POINTER p ALTERNATIVE DETERMINED BY handle HANDLE "
                          "\"form\" }"),
          (({"v": 2}, "0100 010", {"n": 4, "v": 2}), ({"v": 9}, "0100 101001", {"n": 4, "v": 9})),
          read=(("0110 11 101001", {"n": 6, "v": 9}),)),
    # what one element takes says nothing of the next one, and a field is set by any of its options
    Coded("17.7.6", dock(f"#Load ::= #SEQUENCE-OF {{ #Item }} (SIZE (0..7)) #Item ::= #INT {_FORMS} item #Item ::= {{ OPTIONS {{ "
                         "small, wide } WITH how }", "item"),
          (([1, 9, 3], "011 001 101001 011"), ([9] * 5, "101" + " 101001" * 5), ([], "000")),
          (([1, 9, 32], "no option of 2 encodes"),)),
    Coded("17.7.6", dock(f"#Load ::= #CONCATENATION {{ n #INT, v #Text }} #Text ::= #OCTETS {_FORMS} len #INT ::= {{ OPTIONS {{ "
                         "small, wide } WITH how } text {< REFERENCE:r >} #Text ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE "
                         "variable-with-determinant MULTIPLE OF bit USING r ENCODER-TRANSFORMS { { INT-TO-INT divide:8 } } } } load "
                         "#Load ::= { ENCODE STRUCTURE { n len, v text {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"v": b"\x01" * 3}, "011" + " 00000001" * 3, {"n": 3, "v": b"\x01" * 3}),
           ({"v": b"\x01" * 4}, "100100" + " 00000001" * 4, {"n": 4, "v": b"\x01" * 4})),
          (({"v": b"\x01" * 32}, "no option of 2 encodes"),)),
    # an option of a constructor has the components that a text encodes; within itself, each has its own
    Coded("17.7.6", dock("#Load ::= #CONCATENATION { a #INT (0..3), b #INT (0..3) } close #CONCATENATION ::= { ENCODING-SPACE "
                         "EXHIBITS HANDLE \"form\" AT {0} AS bits:'0'B } apart #CONCATENATION ::= { ENCODING-SPACE "
                         f"SIZE self-delimiting-values MULTIPLE OF 6 VALUE-PADDING JUSTIFIED left:0 {_FREE} EXHIBITS HANDLE \"form\" AT {{0}} AS bits:'1'B }} "
                         f"two #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 2 ENCODING positive-int }} }} {_HOW} load #Load ::= {{ ENCODE "
                         "STRUCTURE { a two STRUCTURED WITH { OPTIONS { close, apart } WITH how } } WITH PER-BASIC-UNALIGNED }",
                         "load"),
          (({"a": 1, "b": 2}, "0110"), ({"a": 2, "b": 1}, "10 01 00")), (({"a": 4, "b": 1}, "outside the bounds"),)),
    Coded("17.7.6", dock(f"{_SMALL} {_WIDER} {_HOW} number #Count ::= {{ OPTIONS {{ small, wide }} WITH how }} load #Load ::= {{ OPTIONS {{ near, far "
                         "} WITH how } near #CONCATENATION ::= { REPLACE STRUCTURE WITH #Near ENCODED BY near-by } #Near {< #V >} ::= "
                         "#CONCATENATION { n #INT, v #V } near-by {< #V, #ENCODINGS:Now >} #Near {< #V >} ::= { ENCODE STRUCTURE { "
                         "n small, v sized {< n >} STRUCTURED WITH { ENCODING-SPACE EXHIBITS HANDLE \"form\" AT {0} AS bits:'0'B } } "
                         "WITH Now } far #CONCATENATION ::= { REPLACE STRUCTURE WITH #Near ENCODED BY far-by } far-by {< #V, #ENCODINGS:Now "
                         ">} #Near {< #V >} ::= { ENCODE STRUCTURE { n wide, v sized {< n >} STRUCTURED WITH { ENCODING-SPACE EXHIBITS "
                         "HANDLE \"form\" AT {0} AS bits:'1'B } } WITH Now } sized {< REFERENCE:r >} #CONCATENATION ::= { ENCODING-SPACE "
                         f"{_VARIES} MULTIPLE OF 5 USING r VALUE-PADDING JUSTIFIED left:0 {_FREE} }}", "load | number"),
          (({"c": 1, "d": ("none", NULL)}, "001 001 0 0"), ({"c": 4, "d": ("none", NULL)}, "010 100100 0 000"),
           ({"c": 1, "d": ("more", {"c": 2, "d": ("none", NULL)})}, "011 001 1 001 010 0 0 000"),
           ({"c": 4, "d": ("more", {"c": 4, "d": ("none", NULL)})}, "100100 100100 1 010 100100 0 000")),
          types="Count ::= INTEGER Load ::= SEQUENCE { c Count, d CHOICE { none NULL, more Load } }"),
    Coded("17.7.6", _EITHER,
          ((linked(0, 1), "0 1 0"), (linked(2, 0), "0 1 1 0 1 1 0 0 0")),
          ((linked(3, 2), "no option of 2 encodes"), (linked(12, 2), "given up for others more than 1000 times")),
          read=(("1 1 1 0 0 0", linked(1, 0)),), types=_NESTED),
    Coded("17.7.6", one("#INT", "ENCODE-DECODE { OPTIONS { small } WITH how } DECODE AS IF { OPTIONS { small, wide } WITH how }", _FORMS),
          ((3, "011"),), ((4, "no option of 1 encodes"),), (), (("100100", 4),)),
)  # fmt: skip

#: What leads to an element behind a pointer `r`: the next octet that it can say, or the next place that is a number of
#: nibbles behind it.
_OCTETS = "ALIGNED TO ANY octet START-POINTER r MULTIPLE OF octet"
_NIBBLES = "ALIGNED TO ANY bit PADDING one START-POINTER r MULTIPLE OF nibble"
_SOME = "OPTIONAL-ENCODING #OPTIONAL"
_SENT = "there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE USING r }"
_SHORT = "t #TAG ::= { ENCODING-SPACE SIZE 3 }"
_NOWHERE = "it is absent, and its pointer leads somewhere"


def may_lead(text: str, encoded: str = "item {< n >}", tag: str = "") -> str:
    """An optional component `v` whose own object has a pointer `n`, and whose presence `p` says."""
    return row(
        f"n #INT (0..255), p #BOOL, v {tag}#Item {_SOME}",
        f"{_SENT} {text}",
        "",
        f"v {encoded} OPTIONAL-ENCODING there {{< p >}}",
    )


def two_sides(encoders: str, decoders: str) -> str:
    """The class #Item, whose object has encoders do the one, and decoders take them to have done the other."""
    objects = " ".join(
        f"{name} {{< REFERENCE:r >}} #Item ::= {{ ENCODING {{ {syntax} {_FOUR} }} }}"
        for name, syntax in (("mine", encoders), ("theirs", decoders))
    )
    return (
        f"#Item ::= #INT (0..9) {objects} item {{< REFERENCE:r >}} #Item ::= {{ ENCODE-DECODE mine {{< r >}} DECODE AS IF "
        "theirs {< r >} }"
    )


def kind(name: str, bit: str, lead: str = _NIBBLES) -> str:
    """A class for a number of four bits behind the one that tells it from others, and its object, which `lead` leads to."""
    more = "TRANSFORMS { { INT-TO-INT increment:16 } } " if bit == "1" else ""
    return (
        f"#{name.upper()} ::= #INT (0..15) {name} {{< REFERENCE:r >}} #{name.upper()} ::= {{ ENCODING {{ {lead} "
        f"ENCODING-SPACE SIZE 5 {more}ENCODING positive-int {_FIRST} bits:'{bit}'B }} }} "
    )


def sided(name: str, bit: str, encoders: str, decoders: str) -> str:
    """The same, which decoders take to stand where another thing leads."""
    mine, theirs = kind(name, bit, encoders), kind(name, bit, decoders).partition(" (0..15) ")[2]
    return (
        f"{mine.replace(f' {name} ', f' {name}-mine ')} {name}-theirs {theirs.removeprefix(name)} {name} {{< REFERENCE:r >}} "
        f"#{name.upper()} ::= {{ ENCODE-DECODE {name}-mine {{< r >}} DECODE AS IF {name}-theirs {{< r >}} }} "
    )


def behind(lead: str) -> str:
    """The two forms of a number that a handle tells, each behind what `lead` says."""
    forms = f"{_SMALL} {_WIDER}".replace("#INT", "{< REFERENCE:r >} #Item")
    return f"{forms.replace('{ ENCODING-SPACE', f'{{ {lead} ENCODING-SPACE')} {_HOW}"


def led(structure: str, syntax: str, kinds: str, first: str = "x #BOOL", more: str = "") -> str:
    """A structure `s` of two elements, `a` and `b`, and in front of it the field `n`, which the pointers in it set. The
    `more` is for the optionality of `a`."""
    may = _SOME if more else ""
    return dock(
        f"#Load ::= #CONCATENATION {{ n #INT (0..255), {first}, s #Box }} #Box ::= {structure} {{ a #A {may}, b #B }} {kinds} "
        f"how {structure} ::= {{ {syntax} }} box {{< REFERENCE:r >}} #Box ::= {{ ENCODE STRUCTURE {{ a a {{< r >}} {more}, "
        "b b {< r >} STRUCTURED WITH how } WITH PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { s box {< n >} } WITH "
        "PER-BASIC-UNALIGNED }",
        "load",
    )


def either(kinds: str, first: str = "x #BOOL") -> str:
    """Two alternatives that a handle tells."""
    return led("#ALTERNATIVES", 'ALTERNATIVE DETERMINED BY handle HANDLE "kind"', kinds, first)


def far(first: str, value: dict, how: str, bits: str, told: dict, field: str = "") -> Coded:
    """Four bits for 9 behind `first`, of which `how` says in the field `n` where they begin. As long as that has no
    bits of its own, they seem to begin earlier. `field` is for the encoding of what is `told`."""
    text, _, encoded = field.partition(" | ")
    text = row(
        f"{first}, v #Item", f"{pointed(how)} {text}", "", f"{encoded or ''}v item {{< n >}}"
    )
    return Coded("22.3.3.2", text, (({**value, "v": 9}, bits, {**value, **told, "v": 9}),))


def said(transforms: str) -> str:
    return f"ENCODER-TRANSFORMS {{ {transforms} }}"


#: The classes of a field that has no value under 2, and an encoding of it in four bits.
_FROM_2 = f"#Num ::= #INT (2..9) num #Num ::= {{ ENCODING {{ {_FOUR} }} }}"
_IN_NIBBLES = "START-POINTER r MULTIPLE OF nibble"
#: The transforms of a pointer that say 12 for nine units, and 1 for ten.
_NOT_9 = said("{ INT-TO-INT mapping:{ { source { 9 }, result 12 }, { source { 10 }, result 1 } } }")

#: The class #Box, in whose space a second number is at an octet, and its object, whose constructor has `long`.
_AT_AN_OCTET = (
    "#Box ::= #CONCATENATION {{ a #INT (0..15), b #Next }} #Next ::= #INT (0..{0}) next #Next ::= {{ ENCODING {{ ALIGNED TO octet "
    "ENCODING-SPACE SIZE {1} ENCODING positive-int }} }} box {{< REFERENCE:r >}} #Box ::= {{ ENCODE STRUCTURE {{ b next "
    "STRUCTURED WITH long {{< r >}} }} WITH PER-BASIC-UNALIGNED }}"
)

POINTERS = (
    # 22.3.3.1: the pointer to an optional component that is absent is zero, whatever tells that, and whose object has it
    *(Coded("22.3.3.1", may_lead(*how), (({"v": 9}, f"00000010 1 {bits}", {"n": 2, "p": True, "v": 9}), ({}, "00000000 0", {"n": 0, "p": False})),
            (({"n": 7}, "the value given is 7, and what it tells is 0"),), (("00000111 0 0000000", _NOWHERE),))
      for bits, *how in (
          ("0000000 1001", pointed(_OCTETS)),
          ("101 0000 1001", f"{pointed(_OCTETS)} {_SHORT}", "[t] item {< n >}", "[#TAG(5)] "),
          ("0000000 101 1001", f"{item(f'ENCODING {{ {_FOUR} }}')} t {{< REFERENCE:r >}} #TAG ::= {{ {_OCTETS} ENCODING-SPACE SIZE 3 }}",
           "[t {< n >}] item", "[#TAG(5)] "),
          ("0000000 1001", f"#Item ::= #INT (0..9) #Four ::= #INT (0..9) four {{< REFERENCE:r >}} #Four ::= {{ ENCODING {{ {_OCTETS} {_FOUR} }} }} "
                           "item {< REFERENCE:r >} #Item ::= { USE #Four MAPPING ORDERED VALUES WITH four {< r >} }"),
          ("0000000 1001", two_sides(_OCTETS, _OCTETS)),
      )),
    *(Coded("22.3.3.1", may_lead(text), (({"v": value}, "00000010 1 0000000 1001", {"n": 2, "p": True, "v": value}), ({}, "00000000 0", {"n": 0, "p": False})),
            unread=(("00000111 0 0000000", _NOWHERE),))
      for value, text in (
          (BitString(b"\x90", 4), f"#Item ::= #BITS (SIZE (4)) item {{< REFERENCE:r >}} #Item ::= {{ {_OCTETS} REPETITION-ENCODING {{ REPETITION-SPACE "
                                  f"SIZE self-delimiting-values {_AS} }} }}"),
          ({"a": 9}, built("#CONCATENATION", "a #INT (0..15)", f"{_OCTETS} ENCODING-SPACE")),
      )),
    Coded("22.3.3.1", dock(f"item {{< REFERENCE:r >}} #V ::= {{ ENCODING {{ ALIGNED TO ANY bit START-POINTER r MULTIPLE OF octet {_FOUR} }} }} load #Load "
                           "::= { ENCODE STRUCTURE { v item {< n >} OPTIONAL-ENCODING USE-SET } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"n": 1, "v": 9}, "1 00000001 1001"), ({"n": 0}, "0 00000000")), (({"n": 7}, "the value given is 7, and what it tells is 0"),),
          (("0 00000111 0000000", _NOWHERE),), types="V ::= INTEGER (0..15) Load ::= SEQUENCE { n INTEGER (0..255), v V OPTIONAL }"),
    Coded("22.3.3.1", dock("text {< REFERENCE:r >} #OCTET-STRING ::= { ALIGNED TO ANY bit START-POINTER r MULTIPLE OF octet REPETITION-ENCODING { "
                           "REPETITION-SPACE SIZE 1 MULTIPLE OF octet } } load #Load ::= { ENCODE STRUCTURE { v text {< n >} OPTIONAL-ENCODING USE-SET } "
                           "WITH PER-BASIC-UNALIGNED }", "load"),
          (({"n": 1, "v": Contained(True)}, "1 00000001 10000000", {"n": 1, "v": b"\x01\x01\xff"}), ({"n": 0}, "0 00000000")),
          unread=(("0 00000111 0000000", _NOWHERE),), types="Load ::= SEQUENCE { n INTEGER (0..255), v OCTET STRING (CONTAINING BOOLEAN) OPTIONAL }"),
    # where the field is absent as well, nothing has to say it; the object for an optionality asks its pointer in any case
    Coded("22.3.3.1", row(f"p #BOOL, q #BOOL, n #INT (0..255) {_SOME}, v #Item {_SOME}", f"{pointed(_NIBBLES)} {_SENT}", "",
                          "n USE-SET OPTIONAL-ENCODING there {< p >}, v item {< n >} OPTIONAL-ENCODING there {< q >}"),
          (({}, "0 0", {"p": False, "q": False}), ({"n": 2, "v": 9}, "1 1 00000010 1001", {"p": True, "q": True, "n": 2, "v": 9}),
           ({"n": 0}, "1 0 00000000", {"p": True, "q": False, "n": 0})),
          (({"v": 9}, "what tells it does not stand before it"), ({"n": 5}, "the value given is 5, and what it tells is 0")),
          (("1 0 00000111 000000", _NOWHERE), ("0 1 1001 00", "what tells it does not stand before it"))),
    Coded("22.5.2.5", row(f"p #BOOL, n #INT (0..255) {_SOME}, v #INT (0..9) {_SOME}", f"{_SENT} led {{< REFERENCE:r >}} #OPTIONAL ::= {{ {_IN_NIBBLES} "
                          "PRESENCE DETERMINED BY pointer }", "", "n USE-SET OPTIONAL-ENCODING there {< p >}, v USE-SET OPTIONAL-ENCODING led {< n >}"),
          (({"n": 2, "v": 9}, "1 00000010 1001", {"p": True, "n": 2, "v": 9}), ({"n": 0}, "1 00000000", {"p": True, "n": 0})),
          (({}, "what tells it does not stand before it"),), (("0 0000000", "what tells it does not stand before it"),)),
    # 17.6: on each side what its own object has
    Coded("17.6.4", may_lead(two_sides(_OCTETS, "ALIGNED TO NEXT octet")),
          (({"v": 9}, "00000010 1 0000000 1001", {"n": 2, "p": True, "v": 9}), ({}, "00000000 0", {"n": 0, "p": False})),
          read=(("00000111 0", {"n": 7, "p": False}),)),
    Coded("17.6.4", may_lead(two_sides("ALIGNED TO NEXT octet", _OCTETS)),
          (({"n": 2, "v": 9}, "00000010 1 0000000 1001", {"n": 2, "p": True, "v": 9}), ({"n": 0}, "00000000 0", {"n": 0, "p": False})),
          (({}, "no value is given for it, and nothing sets it"),), (("00000111 0 0000000", _NOWHERE),)),
    # 17.5.12, 17.5.18: a component begins with its tag, behind what that is aligned by, and so the units count from there
    *(Coded("17.5.18", row(f"{first}p [#TAG(1)] #Num, v #Item", f"#Num ::= #INT (0..15) num #Num ::= {{ ENCODING {{ {lead}{_FOUR} }} }} t #TAG ::= {{ {tag} }} "
                           f"{pointed(_IN_NIBBLES)}", "t", f"p {by}, v item {{< p >}}"),
            (({**({"b": True} if first else {}), "v": 9}, bits, {**({"b": True} if first else {}), "p": 2, "v": 9}),),
            unread=((bits.replace("0010", "0001"), "leads backwards"),))
      for first, lead, tag, by, bits in (
          ("", "", "ENCODING-SPACE SIZE 4", "USE-SET", "0001 0010 1001 0000"), ("", "", "ENCODING-SPACE SIZE 4", "[t] num", "0001 0010 1001 0000"),
          ("", "", "ENCODING-SPACE SIZE 4", "[t] USE-SET", "0001 0010 1001 0000"),
          ("b #BOOL, ", "", "ALIGNED TO nibble ENCODING-SPACE SIZE 4", "[t] num", "1 000 0001 0010 1001"),
          ("", "ALIGNED TO nibble ", "ENCODING-SPACE SIZE 3", "[t] num", "001 0 0010 1001 0000"),
      )),
    # 22.3.3.2: a pointer that its field cannot say is wrong only where it is so once all fields have their bits
    far("n #INT (0..15), a #BOOL", {"a": True}, f"ALIGNED TO ANY bit START-POINTER r {said('{ INT-TO-INT divide:4 }')}", "0010 1 000 1001", {"n": 2}),
    *(far("n #INT (0..15), a #INT (0..15)", {"a": 1}, f"{how} {said(f'{{ INT-TO-INT {by} }}')}", bits, {"n": n}) for how, by, bits, n in (
        ("ALIGNED TO ANY octet START-POINTER r", "divide:4", "0010 0001 1001", 2), ("START-POINTER r", "divide:8", "0001 0001 1001", 1),
        ("ALIGNED TO ANY nibble START-POINTER r", "divide:8", "0001 0001 1001", 1), (_IN_NIBBLES, "decrement:2", "0000 0001 1001", 0),
        (f"ALIGNED TO ANY nibble {_IN_NIBBLES}", "decrement:3", "0000 0001 0000 1001", 0),
    )),
    far("n #INT (0..15), a #INT (0..7)", {"a": 1}, f"ALIGNED TO ANY 6 START-POINTER r MULTIPLE OF 4 {said('{ INT-TO-INT decrement:19 }')}",
        "0010 001 " + "0" * 77 + " 1001", {"n": 2}),
    far("n #Num, a #INT (0..4294967295)", {"a": 1}, f"ALIGNED TO ANY nibble {_IN_NIBBLES} {_NOT_9}", f"001 0 {1:032b} 0000 1001", {"n": 1},
        f"#Num ::= #INT (0..15) num #Num ::= {{ ENCODING {{ {_FOUR} VALUE-PADDING JUSTIFIED right:1 {_FREE} }} }} | n num, "),
    *(far("n #BOOL, a #INT (0..127)", {"a": 1}, f"{_IN_NIBBLES} {said('{ INT-TO-BOOL TRUE-IS { 2 } FALSE-IS { 3 } }')}", "1 0000001 1001", {"n": True}, field)
      for field in ("", "flag #BOOL ::= { ENCODING-SPACE SIZE 1 } | n flag, ")),
    # whatever encodes the field
    *(far(f"n {tag}#Num, a #INT (0..{high})", {"a": 1}, _IN_NIBBLES, bits, {"n": n}, f"{text} | n {by}, ") for tag, high, bits, n, text, by in (
        ("", 31, "000 00001 1001", 2, _FROM_2, "USE-SET"), ("", 15, "0010 0001 1001", 2, _FROM_2, "num"),
        ("[#TAG(1)] ", 15, "0001 0011 0001 1001", 3, f"{_FROM_2} t #TAG ::= {{ ENCODING-SPACE SIZE 4 }}", "[t] num"),
        ("", 15, "0010 0001 1001", 2, f"{_FROM_2} both #Num ::= {{ ENCODE-DECODE num DECODE AS IF num }}", "both"),
        ("", 15, "0000 0001 1001", 2, f"#Num ::= #INT (2..9) #Less ::= #INT (0..7) less #Less ::= {{ ENCODING {{ {_FOUR} }} }} num #Num ::= {{ USE #Less "
                                      "MAPPING TRANSFORMS { { INT-TO-INT decrement:2 } } WITH less }", "num"),
        ("", 7, "10 000 001 1001", 2, f"#Num ::= #INT (2..9) {_SWAPS.partition('marked-by')[0]} num #Num ::= {{ ENCODING {{ {_MARKED} }} }}", "num"),
        ("", 7, "10 000 001 1001", 2, f"#Num ::= #INT (2..9) {_SWAPS.partition('marked-by')[0]} two {{< #E >}} #Marked {{< #E >}} ::= {{ ENCODE-DECODE marked "
                                      f"{{< #E >}} DECODE AS IF marked {{< #E >}} }} num #Num ::= {{ ENCODING {{ {_MARKED.replace('BY marked', 'BY two')} }} }}", "num"),
        ("", 15, "0111 001 0 0001 1001", 3, "#Num ::= #INT (2..9) #Marked {< #E >} ::= #CONCATENATION { in #CONCATENATION { size #INT (0..15), held #E }, end #PAD } "
                                            "end {< REFERENCE:r >} #PAD ::= { START-POINTER r ENCODING-SPACE SIZE 1 PAD-PATTERN bits:'0'B } marked {< #E >} #Marked {< #E "
                                            ">} ::= { ENCODE STRUCTURE { end end {< in.size >} } WITH PER-BASIC-UNALIGNED } num #Num ::= { ENCODING { "
                                            f"{_MARKED} }} }}", "num"),
        *(("", high, bits, 2, "#Num ::= #INT (2..9) #Marked {< #E >} ::= #CONCATENATION { held #E } #Other ::= " f"{other} marked {{< #E >}} #Marked {{< #E >}} ::= {{ "
           f"USE #Other MAPPING {by} WITH Pads }} num #Num ::= {{ ENCODING {{ {_MARKED} }} }} x #PAD ::= {{ ENCODING-SPACE SIZE 1 PAD-PATTERN bits:'1'B }} Pads "
           "#ENCODINGS ::= { x } COMPLETED BY PER-BASIC-UNALIGNED", "num")
          for high, bits, other, by in ((7, "1 0010 001 1001", "#CONCATENATION { x #PAD, held #INT (0..15) }", "FIELDS"),
                                        (31, "000 00001 1001", "#INT (0..7)", "ORDERED VALUES"))),
        ("", 15, "00000010 00000001 00000111 0001 1001", 7, "#Num ::= #INTEGER (2..9) num #Num ::= { ENCODE WITH DER }", "num"),
        ("", 31, "010 00001 1001", 2, f"#Num ::= #INT (2..9) {_FORMS} num #Num ::= {{ OPTIONS {{ small, wide }} WITH how }}", "num"),
    )),
    far("n #Num, a #INT (0..67108863)", {"a": 1}, _NIBBLES, f"1 01000 {1:026b} 1001", {"n": 8}, f"#Num ::= #INT (2..9) {_FORMS} num #Num ::= {{ OPTIONS {{ small, "
        "wide } WITH how } | n num, "),
    far("k #INT (0..7), n #Text, a #INT (0..63)", {"a": 1}, f"{_IN_NIBBLES} {said('{ INT-TO-BITS AS positive-int }')}", "010 10 000001 1001",
        {"k": 2, "n": BitString(b"\x80", 6)}, "#Text ::= #BITS (SIZE (2..4)) text {< REFERENCE:r >} #Text ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE "
        "variable-with-determinant MULTIPLE OF repetitions USING r } } | n text {< k >}, "),
    # and one that has no bits for a zero, which is what it would say at first
    *(far("k #INT (0..7), n #Num", {}, lead, "001 1 1001", {"k": 1, "n": 1}, "#Num ::= #INT (0..2) num {< REFERENCE:r >} #Num ::= { USE #Text MAPPING TO BITS "
          "{ 0 TO ''B, 1 TO '1'B, 2 TO '01'B } WITH text {< r >} } #Text ::= #BITS text {< REFERENCE:r >} #Text ::= { REPETITION-ENCODING { REPETITION-SPACE "
          "SIZE variable-with-determinant MULTIPLE OF repetitions USING r } } | n num {< k >}, ") for lead in ("START-POINTER r", "ALIGNED TO ANY bit START-POINTER r")),
    # and a length that is another one while the field before it has no bits: 3 nibbles then, 16 bits
    Coded("22.4.3.7", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..15), s #Box }} {_AT_AN_OCTET.format(15, 4)} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ "
                           f"ENCODING-SPACE {_VARIES} MULTIPLE OF nibble USING r {said('{ INT-TO-INT mapping:{ { source { 2 }, result 7 } } }')} }} load #Load "
                           "::= { ENCODE STRUCTURE { s box {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"a": 1, "b": 9}}, "0111 0001 1001", {"n": 7, "s": {"a": 1, "b": 9}}),)),
    Coded("22.4.3.7", dock(f"#Load ::= #CONCATENATION {{ n #Num, s #Box }} {_AT_AN_OCTET.format(255, 8)} #Num ::= #INT (0..255) num #Num ::= {{ ENCODING {{ {_FOUR} "
                           f"}} }} long {{< REFERENCE:r >}} #CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} USING r }} load #Load ::= {{ ENCODE STRUCTURE {{ n "
                           "num, s box {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"s": {"a": 1, "b": 9}}, "1100 0001 00001001", {"n": 12, "s": {"a": 1, "b": 9}}),)),
    # 22.9.1.5, 22.2.4.2: the bits of a handle count from where the pointer leads, whatever stands before
    Coded("22.9.1.5", either(kind("a", "0") + kind("b", "1")),
          (({"x": True, "s": ("a", 9)}, "00000011 1 111 01001", {"n": 3, "x": True, "s": ("a", 9)}),
           ({"x": True, "s": ("b", 9)}, "00000011 1 111 11001", {"n": 3, "x": True, "s": ("b", 9)})),
          unread=(("00000010 1 111 01001 0000000", "no handle tells its alternative"), ("00000000 1 111 01001 0000000", "no handle tells its alternative"),
                  ("00000110 1 111 01001 0000000", "no handle tells its alternative")),
          read=(("00000100 1 0000000 01001", {"n": 4, "x": True, "s": ("a", 9)}),)),
    # and one that stands there for the reader of another alternative is taken for that
    Coded("22.9.1.5", either(kind("a", "0", _NIBBLES.replace("one", "zero")) + kind("b", "1", "")),
          (({"x": True, "s": ("a", 9)}, "00000011 1 000 01001", {"n": 3, "x": True, "s": ("a", 9)}),)),
    Coded("22.9.1.5", either(kind("a", "0") + kind("b", "1", "")), unwritten=(({"x": True, "s": ("a", 9)}, "more than one handle tells its alternative"),),
          unread=(("00000011 1 111 01001 0000000", "more than one handle tells its alternative"),)),
    Coded("17.6.4", either(sided("a", "0", _NIBBLES, "") + kind("b", "1", "")),
          unwritten=(({"x": True, "s": ("a", 9)}, "more than one handle tells its alternative"),)),
    Coded("22.9.1.5", either(kind("a", "0", f"{_IN_NIBBLES} {said('{ INT-TO-INT multiply:3 }')}") + kind("b", "1"), "x #INT (0..15)"),
          (({"x": 5, "s": ("a", 9)}, "00001001 0101 01001", {"n": 9, "x": 5, "s": ("a", 9)}), ({"x": 5, "s": ("b", 9)}, "00000011 0101 11001",
              {"n": 3, "x": 5, "s": ("b", 9)})), read=(("00000111 0101 0000000000000000 11001", {"n": 7, "x": 5, "s": ("b", 9)}),)),
    Coded("22.9.1.5", led("#CONCATENATION", "ENCODING-SPACE", f"{kind('a', '0')} {kind('b', '1', '')} there #OPTIONAL ::= {_BY_KIND}",
                          more="OPTIONAL-ENCODING there"),
          (({"x": True, "s": {"a": 9, "b": 3}}, "00000011 1 111 01001 10011", {"n": 3, "x": True, "s": {"a": 9, "b": 3}}),
           ({"x": True, "s": {"b": 3}}, "00000000 1 10011", {"n": 0, "x": True, "s": {"b": 3}})), unread=(("00000011 1 10011 00", _NOWHERE),)),
    Coded("22.9.1.5", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..255), x #BOOL, l #List, b #B }} #List ::= #REPETITION {{ i #A }} {kind('a', '0')} "
                           f"{kind('b', '1', '')} {_MORE} list {{< REFERENCE:r >}} #List ::= {{ ENCODE STRUCTURE {{ i a {{< r >}} STRUCTURED WITH more }} "
                           "WITH PER-BASIC-UNALIGNED } load #Load ::= { ENCODE STRUCTURE { l list {< n >}, b b {< n >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"x": True, "l": [9], "b": 3}, "00000011 1 111 01001 10011", {"n": 3, "x": True, "l": [9], "b": 3}),),
          (({"x": True, "l": [], "b": 3}, "nothing sets it"), ({"x": True, "l": [9, 9], "b": 3}, "one field is set to 3 and to 5"))),
    # in any order, what begins first comes first
    Coded("22.10.4.3", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..255), m #INT (0..255), x #BOOL, s #Box }} #Box ::= #CONCATENATION {{ a #A {_SOME}, b #B }} "
                            f"{kind('a', '0')} {kind('b', '1')} there #OPTIONAL ::= {_BY_KIND} {_MIXED} box {{< REFERENCE:r, REFERENCE:q >}} #Box ::= {{ ENCODE "
                            "STRUCTURE { a a {< r >} OPTIONAL-ENCODING there, b b {< q >} STRUCTURED WITH mix } WITH PER-BASIC-UNALIGNED } load #Load ::= { "
                            "ENCODE STRUCTURE { s box {< n, m >} } WITH PER-BASIC-UNALIGNED }", "load"),
          (({"x": True, "s": {"a": 9, "b": 3}}, "00000101 00000101 1 111 01001 111 10011", {"n": 5, "m": 5, "x": True, "s": {"a": 9, "b": 3}}),
           ({"x": True, "s": {"b": 3}}, "00000000 00000011 1 111 10011", {"n": 0, "m": 3, "x": True, "s": {"b": 3}})),
          unread=(("00001001 00000011 1 111 10011 0000000", _NOWHERE),),
          read=(("00000111 00000011 1 111 10011 111 01001", {"n": 7, "m": 3, "x": True, "s": {"a": 9, "b": 3}}),)),
    # the options of an encoder
    Coded("17.7.3", may_lead(f"#Item ::= #INT (0..31) {behind(_NIBBLES)} item {{< REFERENCE:r >}} #Item ::= {{ OPTIONS {{ small {{< r >}}, wide {{< r >}} }} WITH "
                             "how }"),
          (({"v": 2}, "00000011 1 111 010", {"n": 3, "p": True, "v": 2}), ({"v": 9}, "00000011 1 111 101001", {"n": 3, "p": True, "v": 9}),
           ({}, "00000000 0", {"n": 0, "p": False})), unread=(("00000111 0 0000000", _NOWHERE),)),
    Coded("17.7.3", may_lead(f"#Item ::= #INT (0..31) {_FORMS.replace('how #ALTERNATIVES ::= {', f'how {{< REFERENCE:r >}} #ALTERNATIVES ::= {{ {_NIBBLES}')} "
                             "item {< REFERENCE:r >} #Item ::= { OPTIONS { small, wide } WITH how {< r >} }"),
          (({"v": 2}, "00000011 1 111 010", {"n": 3, "p": True, "v": 2}), ({"v": 9}, "00000011 1 111 101001", {"n": 3, "p": True, "v": 9}),
           ({}, "00000000 0", {"n": 0, "p": False})), unread=(("00000111 0 0000000", _NOWHERE),)),
    Coded("17.7.3", may_lead(f"#Item ::= #INT (0..31) {behind(_NIBBLES)} {_WIDER.replace('wide #INT', 'near #Item')} item {{< REFERENCE:r >}} #Item ::= {{ OPTIONS "
                             "{ small {< r >}, near } WITH how }"),
          unwritten=(({"v": 2}, "more than one handle tells which option"),), unread=(("00000011 1 111 010 0", "more than one handle tells which option"),)),
)  # fmt: skip


class Sided(NamedTuple):
    """What an encoder writes, and what a decoder that takes it for something else has of it: a value and its bits, or a
    refusal."""

    clause: str
    text: str
    value: object
    bits: str
    read: object


SIDED = (
    # 17.6.4: an encoder that reads what it wrote does so by its own object
    Sided("17.6.4", either(sided("a", "0", _NIBBLES.replace("one", "zero"), "") + kind("b", "1", "")), {"x": True, "s": ("a", 9)},
          "00000011 1 000 01001 0000000", ({"n": 3, "x": True, "s": ("a", 1)}, 16)),
    Sided("17.6.4", either(sided("a", "0", _NIBBLES, "") + sided("b", "1", _NIBBLES, "")), {"x": True, "s": ("a", 9)},
          "00000011 1 111 01001 0000000", ({"n": 3, "x": True, "s": ("b", 13)}, 16)),
    Sided("17.6.4", led("#CONCATENATION", "ENCODING-SPACE", f"{sided('a', '0', '', _NIBBLES)} {kind('b', '1', '')} there #OPTIONAL ::= {_BY_KIND}",
                        more="OPTIONAL-ENCODING there"), {"n": 7, "x": True, "s": {"b": 3}}, "00000111 1 10011 00", _NOWHERE),
)  # fmt: skip


#: Objects for #Item: four bits, bits up to the end of the encoding, and a structure that may have none.
_ITEMS = {
    "four": f"item #Item ::= {{ ENCODING {{ {_FOUR} }} }}",
    "more": f"item #Item ::= {{ ENCODING {{ {_TO_THE_END.replace(' r', ' OUTER')} ENCODING positive-int }} }}",
    "some": f"item #Item ::= {{ ENCODE STRUCTURE {{ p USE-SET OPTIONAL-ENCODING there STRUCTURED WITH line }} WITH "
    f"PER-BASIC-UNALIGNED }} {_LINE} there #OPTIONAL ::= {{ PRESENCE DETERMINED BY container USING OUTER }}",
}


def by_parts(item: str, types: str) -> tuple[str, str]:
    """The type #Load, which PER's own objects encode but for the values of `Item` in it."""
    many = "SEQUENCE { p BOOLEAN OPTIONAL }" if item == "some" else "INTEGER (0..15)"
    return dock(_ITEMS[item], "item"), f"Load ::= {types} Item ::= {many}"


#: X.691 11.5.7, 20.5 and 23.5: how many bits PER's constructors have for each value, None where they differ, and whether
#: a value can have none because something in it is optional and absent (X.692 22.10.2.7).
SIZED = (
    ("four", "CHOICE { x Item }", 4, False), ("four", "CHOICE { x Item, y Item }", 5, False), ("four", "CHOICE { x Item, y Item, z Item }", 6, False),
    ("four", "CHOICE { x Item, ... }", None, False), ("more", "CHOICE { x Item }", None, False), ("some", "CHOICE { x Item }", None, True),
    ("some", "CHOICE { x Item, y Item }", None, False), ("some", "CHOICE { x Item, ... }", None, False),
    ("four", "SEQUENCE (SIZE (2)) OF Item", 8, False), ("four", "SEQUENCE (SIZE (2, ...)) OF Item", None, False),
    ("four", "SEQUENCE (SIZE (1..2)) OF Item", None, False), ("four", "SEQUENCE (SIZE (0)) OF Item", 0, False),
    ("four", "SEQUENCE (SIZE (65535)) OF Item", 262140, False), ("four", "SEQUENCE (SIZE (65536)) OF Item", None, False),
    ("some", "SEQUENCE (SIZE (2)) OF Item", None, True), ("some", "SEQUENCE (SIZE (0)) OF Item", None, False),
    ("four", "SEQUENCE { a Item, b Item }", 8, False), ("four", "SEQUENCE { a Item, b Item OPTIONAL }", None, False),
)  # fmt: skip

UNPLANNED = (
    # 13.2: no object, or none that ends
    Unplanned("13.2.10.8", plain("#CONCATENATION { p #PAD } n #NUL ::= { ENCODING-SPACE }"), "#Load.p: "),
    Unplanned("13.2.10.8", dock("#Load ::= #BOOL n #NUL ::= { ENCODING-SPACE }", "n", ""), "#Load: "),
    Unplanned("17.1.4", dock(f"#Load ::= #CONCATENATION {{ v [#TAG(5)] #INT (0..7) }} t #TAG ::= {{ ENCODE WITH Dock }} {_LINE}", "t | line"),
              "encodes it by itself, without an end"),
    Unplanned("17.1.4", dock("#Load ::= #Item #Item ::= #INT (0..7) load #Load ::= { ENCODE WITH Dock }", "load"), "encodes it by itself, without an end"),
    Unplanned("17.1.4", dock("#Load ::= #INT (0..7) load #Load ::= { ENCODE WITH Other } other #Load ::= { ENCODE WITH Dock } Other #ENCODINGS ::= { "
                             "other } COMPLETED BY PER-BASIC-UNALIGNED", "load"), "encodes it by itself, without an end"),
    Unplanned("17.1.4", options("small, load", more=f"{_SMALL} how #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY handle HANDLE \"form\" EXHIBITS "
                              "HANDLE \"form\" AT {0} AS bits:'1'B }"), "encodes it by itself, without an end"),
    Unplanned("17.1.4", dock("#Load ::= #BOOL load #Load ::= { ENCODE WITH Dock }", "load"), "encodes it by itself, without an end"),
    Unplanned("17.1.4", dock("#Load ::= #CONCATENATION { a #BOOL } load #Load ::= { ENCODE WITH Other } Other #ENCODINGS ::= { "
                             "other } other #Load ::= { ENCODE WITH Dock }", "load"), "encodes it by itself, without an end"),
    # 17.7: the options of an encoder
    Unplanned("17.7.4", options("small, small"), "one number of the handle means two elements"),
    Unplanned("17.7.4", options("small, bare", more=f"{_FORMS} bare #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 6 }} }}"),
              "Yard.bare does not exhibit the handle 'form'"),
    Unplanned("17.7.3", after("#INT", "OPTIONS { small, wide } WITH how {< r >}", "#INT (0..1)", f"{_SMALL} {_WIDER} how {{< "
                              "REFERENCE:p >} #ALTERNATIVES ::= { ALTERNATIVE USING p }"), "tells the options by no handle"),
    Unplanned("17.7.3", options(more=f"{_SMALL} {_WIDER} how #ALTERNATIVES ::= {{ REPLACE STRUCTURE WITH #In ENCODED BY in }} #In "
                                "{< #V >} ::= #CONCATENATION { v #V } in {< #V >} #In {< #V >} ::= { ENCODE STRUCTURE { STRUCTURED "
                                "WITH line } WITH PER-BASIC-UNALIGNED } line #CONCATENATION ::= { ENCODING-SPACE }"),
              "has a REPLACE, and options have none"),
    Unplanned("17.7.3", options(more=f"{_SMALL} {_WIDER} how #ALTERNATIVES ::= {{ ENCODE WITH PER-BASIC-UNALIGNED }}"),
              "BCIR reads the options of an encoder where the object behind WITH is one by defined syntax"),
    # 18.2.5: what the built-in sets have for the simple classes
    Unplanned("18.2.5.1", plain("#INT (0..MAX)") + " n #NUL ::= { ENCODING-SPACE }", "#INT has not both bounds"),
    Unplanned("18.2.5.3", plain("#OCTETS (SIZE (1..2))") + " n #NUL ::= { ENCODING-SPACE }", "has not a single size"),
    Unplanned("18.2.5.4", dock(f"#Load ::= #CONCATENATION {{ a #BOOL {_MAY} }} #There ::= #OPTIONAL", "n") +
              " n #NUL ::= { ENCODING-SPACE }", "no encoding for an optional component of a #CONCATENATION"),
    Unplanned("18.2.4", dock("#Load ::= [#TAG(1)] #Item #Item ::= #INT i #Item ::= { ENCODING { ENCODING-SPACE SIZE 4 } }", "i",
                             " COMPLETED BY DER"), "encodes its tag, and another object what is behind it"),
    Unplanned("18.2.4", dock("#Load ::= [#TAG(1)] #INTEGER t #TAG ::= { ENCODING-SPACE SIZE 4 }", "t", " COMPLETED BY DER"),
              "an object encodes its tag, which BER, CER and DER"),
    Unplanned("18.2.4", dock(_TWO, "two", " COMPLETED BY DER"), "#Load: BCIR has DER encode #SEQUENCE only with all that is in it",
              "Load ::= SEQUENCE { a BOOLEAN }"),
    Unplanned("18.2.4", dock(_TWO, "two", " COMPLETED BY CER"), "#Load: BCIR has CER encode #SET-OF only with all that is in it",
              "Load ::= SET OF BOOLEAN"),
    Unplanned("18.2.4", dock(_TWO, "two", _CANONICAL), "CANONICAL-PER orders the elements of a #SET-OF by their encodings",
              "Load ::= SET OF BOOLEAN"),
    Unplanned("18.2.4", dock("may #OPTIONAL ::= { PRESENCE DETERMINED BY container USING OUTER }", "may"),
              "#Load.a: PER tells the presence of an extension addition itself", "Load ::= SEQUENCE { ..., a BOOLEAN OPTIONAL }"),
    # 17.2.5, 21.3 to 21.7: what a REFERENCE leads to
    Unplanned("22.4.2.5", row("n #CONCATENATION { a #BOOL }, v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r }}",
                              "#INT", "r"), "", "v item {< n >}"), "a field of the category concatenation does not tell it"),
    Unplanned("22.4.2.5", row("n #BOOL, v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r }}", "#INT", "r"), "",
                              "v item {< n >}"), "a field of the category boolean does not tell it"),
    Unplanned("22.3.2.1", after("#BOOL", "ALIGNED TO ANY nibble START-POINTER r ENCODING-SPACE", "#BOOL"),
              "an integer is what the transforms give, where a boolean is needed"),
    Unplanned("22.3.2.2", after("#BOOL", "START-POINTER r ENCODER-TRANSFORMS { { INT-TO-BITS SIZE 4 } } ENCODING-SPACE", "#INT (0..15)"),
              "a bitstring is what the transforms give, where an integer is needed"),
    Unplanned("22.4.2.4", row("n #BITS (SIZE (4)), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} USING r }}", "#INT", "r"),
                              "", "v item {< n >}"), "an integer is what the transforms give, where a bitstring is needed"),
    Unplanned("22.4.2.5", row("n #BITS (SIZE (4)), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY "
                              "field-to-be-used USING r }", "#INT", "r"), "", "v item {< n >}"),
              "a bitstring is what the transforms give, where an integer is needed"),
    Unplanned("22.4.2.7", row("n #INT (0..7), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY container "
                              "USING r }", "#INT", "r"), "", "v item {< n >}"), "is no concatenation, repetition or string"),
    # 21.4, 21.7: what tells an end
    Unplanned("21.7.11", several(f"REPETITION-SPACE SIZE variable-with-determinant {_AS} DETERMINED BY not-needed",
                                 size="(SIZE (1..2))"), "nothing tells how many elements there are"),
    Unplanned("23.14.2.6", several(f"REPETITION-SPACE SIZE self-delimiting-values {_AS}"), "nothing tells how many elements"),
    Unplanned("21.4", several(f"REPETITION-SPACE SIZE 2 MULTIPLE OF octet VALUE-PADDING JUSTIFIED left:0 {_FREE}"),
              "its unused bits have to be told"),
    Unplanned("22.12.4", several(f"REPETITION-SPACE SIZE self-delimiting-values {_AS} {_TURNED}", "#Two", "(SIZE (2))", _ONE_OR_TWO,
                                 "two"), "its bits are turned over, and its end is told by what stands in them"),
    Unplanned("22.12.4", several(f"ALIGNED TO octet REPETITION-SPACE SIZE self-delimiting-values {_AS} ALIGNMENT aligned "
                                 f"{_TURNED}", size="(SIZE (2))"), "its end is told by what stands in them"),
    # 22.6, 22.10: orders
    Unplanned("22.10.2.5", dock("#Load ::= #CONCATENATION { a [#TAG(1)] #BOOL, b [#TAG(1)] #BOOL } line #CONCATENATION ::= { "
                                "ENCODING-SPACE CONCATENATION ORDER tag }", "line"), "two tags have one number"),
    Unplanned("22.10.2.4", dock("#Load ::= #CONCATENATION { a [#TAG(1)] #BOOL, b #BOOL } line #CONCATENATION ::= { "
                                "ENCODING-SPACE CONCATENATION ORDER tag }", "line"), "does not start with a tag"),
    Unplanned("22.10.2.7", dock(f"#Load ::= #CONCATENATION {{ a #BOOL {_MAY} }} #There ::= #OPTIONAL line #CONCATENATION ::= {{ "
                                "ALIGNED TO octet ENCODING-SPACE } there #There ::= { PRESENCE DETERMINED BY container USING OUTER }",
                                "line | there"), "nothing that has some is always there"),
    # and through the components of its components, however deep they are and wherever one may be absent
    *(Unplanned("22.10.2.7", lined_up(parts, more, *names),
                "o is aligned, and it can have no bits, as nothing that has some is always there")
      for parts, more, *names in (
          ("i #May", ""), ("n #NUL, i #May", ""), (f"i #Inner, j #May {_MAY}", "#Inner ::= #CONCATENATION { i #May, n #NUL }"),
          ("l #REPETITION { #May } (SIZE (1..2))", "list #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE 2 MULTIPLE OF "
           "repetitions } }", "list"),
          ("l #SEQUENCE-OF { #May } (SIZE (2))", ""), ("c #CHOICE { i #May }", ""),
          ("i #In0", " ".join(f"#In{i} ::= #CONCATENATION {{ i #In{i + 1} }}" for i in range(1100)) +
           f" #In1100 ::= #CONCATENATION {{ x #BOOL {_MAY} }}"),
      )),
    Unplanned("22.10.2.7", row("n #INT (0..1), a #BOOL, v #Item", "#Item ::= #SEQUENCE { c #Either } #Either ::= #ALTERNATIVES { b #BOOL, "
                               f"i #May }} #May ::= #CONCATENATION {{ x #BOOL {_MAY} }} #There ::= #OPTIONAL there #There ::= {{ PRESENCE "
                               "DETERMINED BY container USING OUTER } al #SEQUENCE ::= { ALIGNED TO octet ENCODING-SPACE } pick {< "
                               "REFERENCE:r >} #ALTERNATIVES ::= { ALTERNATIVE USING r } either {< REFERENCE:r >} #Either ::= { ENCODE "
                               "STRUCTURE { STRUCTURED WITH pick {< r >} } WITH { line | there } COMPLETED BY PER-BASIC-UNALIGNED } item {< "
                               "REFERENCE:r >} #Item ::= { ENCODE STRUCTURE { c either {< r >} STRUCTURED WITH al } WITH "
                               "PER-BASIC-UNALIGNED }", "there", "v item {< n >}"), "nothing that has some is always there"),
    Unplanned("18.2.3", plain("#CHOICE { a #A, b #NULL } #A ::= #CHOICE { c #BOOLEAN }"), "have not each one of its own"),
    Unplanned("18.2.3", plain("#CONCATENATION { a [#TAG(7)] #Two }", " COMPLETED BY DER"), "for more than the number of the tag #TAG(7)",
              "Two ::= BOOLEAN"),
    Unplanned("18.2.3", plain("#SEQUENCE { a [#TAG(7)] #Two }", " COMPLETED BY DER"), "for more than the number of the tag #TAG(7)",
              "Two ::= BOOLEAN"),
    Unplanned("18.2.3", plain("#SEQUENCE { a [#TAG(7)] #Two }", " COMPLETED BY DER"), "for more than the number of the tag #TAG(7)",
              "Two ::= [2] BOOLEAN"),
    Unplanned("18.2.3", plain("#CHOICE { a [#TAG(1)] #INT (0..7), b #BOOL }"), "have not each one of its own"),
    # 22.1: replacement
    Unplanned("22.1.2.3", swap("#CONCATENATION { a #NUL }"), "has to be one of its components"),
    Unplanned("22.1.2.3", swap("#CONCATENATION { a #E, b #E }"), "has to be one of its components"),
    Unplanned("22.1.2.3", swap("#CONCATENATION { a #ALTERNATIVES { b #E, c #NUL } }"), "has to be one of its components"),
    Unplanned("22.1.2.3", swap("#CONCATENATION { a #REPETITION { #E } }"), "has to be one of its components"),
    Unplanned("22.1.3.1", swapped(f"#Load ::= [#TAG(1)] #BOOL tag #TAG ::= {{ {_MARKED} }}", "tag"), "in the place of a tag"),
    Unplanned("17.5.4", swapped("#Load ::= #CONCATENATION { a #BOOL } two #BOOL ::= { ENCODING-SPACE SIZE 2 TRUE-PATTERN bits:'11'B "
                                "FALSE-PATTERN bits:'00'B } all #CONCATENATION ::= { REPLACE COMPONENT WITH #Marked ENCODED BY marked "
                                "ENCODING-SPACE } load #Load ::= { ENCODE STRUCTURE { a two STRUCTURED WITH all } }"),
              "its components have encodings here"),
    Unplanned("17.5.4", swapped(f"#Load ::= #CONCATENATION {{ a #BOOL }} whole #CONCATENATION ::= {{ {_MARKED} }} load #Load ::= {{ ENCODE "
                                "STRUCTURE { a USE-SET STRUCTURED WITH whole } WITH PER-BASIC-UNALIGNED }"),
              "its components have encodings here"),
    Unplanned("17.5.4", swapped("#Load ::= #SEQUENCE-OF { a #BOOL } list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPLACE COMPONENT WITH #Marked "
                                "ENCODED BY marked REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING OUTER } } load "
                                "#Load ::= { ENCODE STRUCTURE { a USE-SET STRUCTURED WITH list } WITH PER-BASIC-UNALIGNED }"),
              "its components have encodings here"),
    Unplanned("22.1.3.6", swapped("#Load ::= #SEQUENCE-OF { #BOOL } #Head ::= #INT (0..3) one {< #E, REFERENCE:r >} #Marked {< #E >} ::= { ENCODE "
                                  "STRUCTURE { mark mark } WITH PER-BASIC-UNALIGNED } list #SEQUENCE-OF ::= { REPETITION-ENCODING { REPLACE "
                                  "COMPONENT WITH #Marked ENCODED BY one INSERT AT HEAD #Head REPETITION-SPACE SIZE "
                                  "variable-with-determinant DETERMINED BY container USING OUTER } }", "list"),
              "inserts at the head of a concatenation alone"),
    Unplanned("22.1.3.6", swapped(f"#Load ::= #CONCATENATION {{ a [#TAG(1)] #BOOL {_MAY} }} "
                                  f"{_POINTED.replace('ENCODING-SPACE }', 'ENCODING-SPACE CONCATENATION ORDER tag }')}"),
              "only where the components stand in the order of the text"),
    Unplanned("22.1.3.7", swapped("#Load ::= #BOOL inner #BOOL ::= { REPLACE STRUCTURE WITH #Marked ENCODED BY marked-by } outer {< #E >} "
                                  "#Marked {< #E >} ::= { ENCODE STRUCTURE { mark mark, held inner STRUCTURED WITH line } } load #Load ::= { "
                                  "REPLACE STRUCTURE WITH #Marked ENCODED BY outer }"), "#Load.held: no set is applied here"),
    Unplanned("17.1.4", swapped("#Load ::= #CONCATENATION { a #BOOL } load #CONCATENATION ::= { REPLACE STRUCTURE WITH #Marked ENCODED BY "
                                "marked-by }"), "its encoding is defined by itself"),
    Unplanned("17.1.4", swapped("#Load ::= #CONCATENATION { a #BOOL } load #CONCATENATION ::= { REPLACE COMPONENT WITH #Marked ENCODING-SPACE }",
                                "load | mark"), "64 deep: a definition without an end"),
    Unplanned("17.1.4", boxes(31), "#Load: definitions stand more than 64 deep within one another"),
    Unplanned("22.1.3", swapped(f"#Load ::= #CONCATENATION {{ a #A, v #Item }} #A ::= #CONCATENATION {{ n #INT (0..7) }} #Item ::= #INT a #A ::= "
                                f"{{ ENCODE STRUCTURE {{ STRUCTURED WITH whole }} WITH PER-BASIC-UNALIGNED }} whole #CONCATENATION ::= {{ {_MARKED} }} "
                                "item {< REFERENCE:r >} #Item ::= { ENCODING { ENCODING-SPACE SIZE variable-with-determinant USING r } } load "
                                "#Load ::= { ENCODE STRUCTURE { a a, v item {< a.n >} } WITH PER-BASIC-UNALIGNED }"),
              "a reference leads into it, where another structure stands"),
    Unplanned("23.11.3.2", swapped(f"#Load ::= #CONCATENATION {{ a #BOOL {_MAY} }} two #BOOL ::= {{ ENCODING-SPACE }} may #There ::= {{ REPLACE "
                                   "STRUCTURE WITH #Flagged ENCODED BY flagged } load #Load ::= { ENCODE STRUCTURE { a two OPTIONAL-ENCODING may "
                                   "STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }"), "an object is given for it"),
    Unplanned("19.7", swapped("maybe #OPTIONAL ::= { REPLACE STRUCTURE WITH #Flagged ENCODED BY flagged }", "maybe"),
              "PER tells the presence of an extension addition itself", types="Load ::= SEQUENCE { a NULL, ..., b BOOLEAN OPTIONAL }"),
    # 13.2.12, 22.9: handles
    Unplanned("13.2.12", dock("#Load ::= #ALTERNATIVES { a #A, b #BOOL } "
                              f"{_KINDS} load #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }}",
                              "load | a"), "does not exhibit the handle 'kind'"),
    Unplanned("21.6.6", dock("#Load ::= #ALTERNATIVES { a #A, b #A } "
                             f"{_KINDS} load #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }}",
                             "load | a"), "one number of the handle means two elements"),
    Unplanned("21.5.7", row(f"a #A {_MAY}, b #A", f"{_KINDS} #There ::= #OPTIONAL there #There ::= {{ PRESENCE DETERMINED BY "
                            "handle HANDLE \"kind\" }", "a | there"), "one number of the handle means two elements"),
    Unplanned("21.7.10", dock(f"#Load ::= #CONCATENATION {{ l #REPETITION {{ #A }}, b #BOOL }} {_KINDS} {_MORE} {_LINE}", "a | more | line"), "does not exhibit"),
    Unplanned("21.7.10", dock(f"#Load ::= #CONCATENATION {{ l #REPETITION {{ #A }}, b #A }} {_KINDS} {_MORE} {_LINE}", "a | more | line"), "means two elements"),
    Unplanned("21.7.10", dock(f"#Load ::= #CONCATENATION {{ l #Rows, b #BOOL }} #Rows ::= #REPETITION {{ #A }} {_KINDS} {_MORE} {_LINE}", "a | more | line"), "does not exhibit"),
    Unplanned("21.5.7", dock(_MAY_A, "load | a | b"), "#Load.c does not exhibit", f"{_TWO_TYPES} Load ::= SEQUENCE {{ a A OPTIONAL, c BOOLEAN }}"),
    Unplanned("21.5.7", dock(_MAY_A, "load | a | b"), "#Load.c does not exhibit", f"{_TWO_TYPES} Load ::= SEQUENCE {{ a A OPTIONAL, b B OPTIONAL, c BOOLEAN }}"),
    Unplanned("21.5.7", dock(_MAY_A, "load | a | b"), "means two elements", f"{_TWO_TYPES} Load ::= SEQUENCE {{ a A OPTIONAL, c A }}"),
    Unplanned("21.5.7", dock(_MAY_A, "load | a | b"), "#Load.c does not exhibit", f"{_TWO_TYPES} Load ::= SET {{ c [1] BOOLEAN, a [0] A OPTIONAL }}"),
    Unplanned("21.5.7", dock(_MAY_A, "load | a | b"), "extension additions may stand behind it", f"{_TWO_TYPES} Load ::= SEQUENCE {{ a A OPTIONAL, b B OPTIONAL, ..., c BOOLEAN }}"),
    Unplanned("21.7.10", dock(_MANY_A, "more | a | b"), "#Load.b does not exhibit", f"{_TWO_TYPES} Load ::= SEQUENCE {{ l SEQUENCE OF A, b BOOLEAN }}"),
    Unplanned("21.7.10", dock(_MANY_A, "more | a | b"), "extension additions may stand behind it", f"{_TWO_TYPES} Load ::= SEQUENCE {{ l SEQUENCE OF A, ..., b BOOLEAN }}"),
    Unplanned("21.7.10", dock(_MANY_A, "more | a | b"), "b does not exhibit", f"{_TWO_TYPES} Load ::= SEQUENCE {{ x BOOLEAN, ..., [[ l SEQUENCE OF A, b BOOLEAN ]] }}"),
    Unplanned("21.7.10", dock(_MANY_A + "both #SEQUENCE-OF ::= { ENCODE-DECODE more DECODE AS IF { ENCODE WITH PER-BASIC-UNALIGNED } }", "both | a | b"), "#Load.b does not exhibit",
              f"{_TWO_TYPES} Load ::= SEQUENCE {{ l SEQUENCE OF A, b BOOLEAN }}"),
    Unplanned("21.7.10", dock(_MANY_A + "few #SEQUENCE-OF ::= { ENCODE WITH PER-BASIC-UNALIGNED } both #SEQUENCE-OF ::= { ENCODE-DECODE few DECODE AS IF more }", "both | a | b"),
              "#Load.b does not exhibit", f"{_TWO_TYPES} Load ::= SEQUENCE {{ l SEQUENCE OF A, b BOOLEAN }}"),
    Unplanned("21.7.10", dock(_MANY_A.replace('DETERMINED BY handle HANDLE "kind" } }', 'DETERMINED BY handle HANDLE "kind" EXHIBITS HANDLE "form" AT { 1 } AS bits:\'0\'B } }')
                              + "many #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE 1 MULTIPLE OF repetitions EXHIBITS HANDLE \"form\" AT { 1 } AS "
                              "bits:'1'B } } pick #SEQUENCE-OF ::= { OPTIONS { more, many } WITH how } how #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle "
                              "HANDLE \"form\" }", "pick | a | b"), "#Load.b does not exhibit", f"{_TWO_TYPES} Load ::= SEQUENCE {{ l SEQUENCE OF A, b BOOLEAN }}"),
    Unplanned("22.9.2.1", dock(f"#Load ::= #CONCATENATION {{ a #A, d #D }} {_KINDS} #D ::= #INT (0..255) d #D ::= {{ ENCODING {{ "
                               f"{_BYTE} EXHIBITS HANDLE \"kind\" AT {{ 0..2 }} AS number:1 }} }}", "a | d"), "has other bits"),
    # 22.11, 23.10: what a string contains, and the types that are told for an open type
    Unplanned("18.2.4", dock(_TWO, "two", " COMPLETED BY DER"), "#Load: BCIR has DER encode #OCTET-STRING only with all that is in it (",
              f"Load ::= OCTET STRING (CONTAINING Hold){_HOLD}"),
    Unplanned("18.2.4", dock(_RESET, "o", " COMPLETED BY DER"), "#Load: BCIR has DER encode #OCTET-STRING only with all that is in it (",
              f"Load ::= OCTET STRING (CONTAINING Hold){_HOLD}"),
    Unplanned("18.2.4", dock("line #SEQUENCE ::= { ENCODING-SPACE }", "line", " COMPLETED BY CER"),
              "#Load.v: BCIR has CER encode #OPEN-TYPE only with all that is in it and tells its types",
              f"{_CARGO}SEQUENCE {{ {_ID}, v {_ANY} }}"),
    Unplanned("25.2.1", dock("o #OUTER ::= { ALIGNMENT unchanged }", "o"), "from its own start",
              f"Load ::= OCTET STRING (CONTAINING Hold){_HOLD}"),
    _unplanned("22.11.2.2", containing(f"{_WIDE} OVERRIDE TRUE", (), _BY_PER, _ANY, f", {_ID}", _CARGO),
               "nothing around the string tells a type in it"),
    _unplanned("22.11.2.2", containing(f"{_WIDE} OVERRIDE TRUE", (), "ENCODED BY {2 1 2 0}"), "only where it knows these"),
    Unplanned("22.4.2.7", dock("load #Load ::= { ENCODE STRUCTURE { v string {< v >} } WITH PER-BASIC-UNALIGNED } string {< REFERENCE:c "
                               ">} #OCTETS ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY "
                               "container USING OUTER } CONTENTS-ENCODING { rest {< c >} } COMPLETED BY PER-BASIC-UNALIGNED } rest {< "
                               "REFERENCE:c >} #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant "
                               "DETERMINED BY container USING c } }", "load"), "has the end of that told by OUTER",
              "Load ::= SEQUENCE { v OCTET STRING (CONTAINING SEQUENCE OF BOOLEAN) }"),
    Unplanned("21.2.8", one("#OPEN-TYPE", "ENCODING-SPACE SIZE fixed-to-max"), "no value of an open type is the longest one"),
    Unplanned("22.12.4", one("#OPEN-TYPE", "ENCODING-SPACE SIZE self-delimiting-values MULTIPLE OF octet UNKNOWN IS #Eight BIT-REVERSAL "
                             "reverse-bits-in-units").replace("#OPEN-TYPE", "#OPEN-TYPE #Eight ::= #INT (0..255)", 1),
              "its end is told by what stands in them"),
    Unplanned("22.8.4.1", one("#OPEN-TYPE", f"ENCODING-SPACE SIZE 16 VALUE-PADDING JUSTIFIED right:0 {_FREE}"),
              "its unused bits have to be told"),
    Unplanned("21.2.8", by_table((1, 1000), (6, 2000)), "a mapping has no result for a number from 2 to 5"),
    # 23: conditions, tags
    Unplanned("23.6.3", one("#INT (0..5)", "ENCODINGS { { IF test-lower-bound equal-to 1 ENCODING-SPACE SIZE 1 } }"),
              "meet the condition of no encoding of the list"),
    *(Unplanned(clause, by_size(cls, "(SIZE (1..3))", first), "meet the condition of no encoding of the list")
      for clause, cls, first in (("23.2.4.3", "#BITS", ""), ("23.4.4.3", "#CHARS", f"TRANSFORMS {{ {_CHAR} }}"), ("23.9.4.3", "#OCTETS", ""))),
    # 23.3, 23.8: a pattern that does not fit into its space, or leaves bits of it that nothing says anything of
    *(Unplanned(clause, one(cls, f"ENCODING-SPACE {syntax}"), said) for clause, cls, syntax, said in (
        ("23.3.2.7", "#BOOL", "SIZE 3", "2 bits of its space are unused"), ("23.3.2.7", "#BOOL", "SIZE 2 TRUE-PATTERN bits:'10'B", "1 bits of its space are unused"),
        ("23.3.2.7", "#BOOL", "SIZE 2 FALSE-PATTERN bits:'10'B", "1 bits of its space are unused"),
        ("23.3.2.7", "#BOOL", "SIZE fixed-to-max FALSE-PATTERN bits:'10'B", "1 bits of its space are unused"),
        ("23.3.2.7", "#BOOL", f"{_VARIES} MULTIPLE OF nibble DETERMINED BY container USING OUTER", "3 bits of its space are unused"),
        ("23.8.2.3", "#NUL", "SIZE 2 NULL-PATTERN bits:'101'B", "3 bits do not fit into its space of 2"),
        ("23.8.2.3", "#NUL", f"SIZE 4 NULL-PATTERN bits:'101'B VALUE-PADDING JUSTIFIED left:2 {_FREE}", "5 bits do not fit into its space of 4"),
        ("23.8.2.4", "#NUL", "SIZE 4 NULL-PATTERN bits:'101'B", "1 bits of its space are unused"),
        ("23.8.2.4", "#NUL", f"{_VARIES} MULTIPLE OF nibble DETERMINED BY container USING OUTER NULL-PATTERN bits:'101'B", "1 bits of its space are unused"))),
    Unplanned("23.15.3", dock("#Load ::= [#TAG] #BOOL t #TAG ::= { ENCODING-SPACE SIZE 4 }", "t"), "has no number to encode"),
    Unplanned("22.9.1.9", dock(f"#Load ::= #CONCATENATION {{ n #INT (0..7), v #ALTERNATIVES {{ a [#TAG(2)] #BOOL }} }} t {{< REFERENCE:r "
                               f">}} #TAG ::= {{ ENCODING-SPACE {_VARIES} USING r EXHIBITS "
                               "HANDLE \"kind\" AT { 0 } AS tag:any } how #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE "
                               "\"kind\" } load #Load ::= { ENCODE STRUCTURE { v { ENCODE STRUCTURE { a [t {< n >}] USE-SET STRUCTURED "
                               "WITH how } WITH PER-BASIC-UNALIGNED } } WITH PER-BASIC-UNALIGNED }", "load"), "a handle of tag:any is "
                               "known only where the tag has a fixed size"),
    Unplanned("22.9.1.9", dock("#Load ::= #ALTERNATIVES { a [#TAG(2)] #BOOL } t #TAG ::= { ENCODING-SPACE SIZE 3 EXHIBITS HANDLE \"kind\" "
                               "AT { 0..3 } AS tag:any } load #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }",
                               "t | load"), "#Load.a: its handle has a bit behind its end"),
    Unplanned("17.6.5", dock(f"#Load ::= #ALTERNATIVES {{ a #A, b #B }} {_KINDS} either #A ::= {{ ENCODE-DECODE {{ ENCODE WITH First }} "
                             f"DECODE AS IF {{ ENCODE WITH "
                         "Second } } First #ENCODINGS ::= { a } Second #ENCODINGS ::= { wide } wide #A ::= { ENCODING { ENCODING-SPACE "
                         "SIZE 16 ENCODING positive-int } } how #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }",
                         "either | b | how"), "#Load.a does not exhibit the handle 'kind'"),
    Unplanned("17.6.5", dock(f"#Load ::= #ALTERNATIVES {{ a #A, b #B }} {_KINDS} either #A ::= {{ ENCODE-DECODE wide DECODE AS IF a }} wide #A ::= {{ ENCODING {{ "
                             "ENCODING-SPACE SIZE 16 ENCODING positive-int } } how #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE \"kind\" }",
                             "either | b | how"), "#Load.a does not exhibit the handle 'kind'"),
    Unplanned("17.6.5", dock(f"#Load ::= #ALTERNATIVES {{ a #A, b #B }} {_KINDS} either #A ::= {{ ENCODE-DECODE a DECODE AS IF wide }} wide #A ::= {{ ENCODING {{ "
                             f"ENCODING-SPACE SIZE 16 ENCODING positive-int {_HANDLED} range:{{ low 0, high 2 }} }} }} how #ALTERNATIVES ::= {{ ALTERNATIVE "
                             "DETERMINED BY handle HANDLE \"kind\" }", "either | b | how"), "#Load.a does not exhibit the handle 'kind'"),
    Unplanned("17.2", dock("#Load ::= #INT load #Load ::= { ENCODING inner } inner #CONDITIONAL-INT ::= { ENCODE-DECODE { ENCODING-SPACE "
                           "SIZE 4 } DECODE AS IF { ENCODING-SPACE SIZE 4 } }", "load"), "Yard.inner: BCIR reads an object of its class by "
                           "defined syntax"),
    Unplanned("17.2", dock("#Load ::= #BOOL o #OUTER ::= { ENCODE-DECODE { PADDING MULTIPLE OF nibble } DECODE AS IF { PADDING MULTIPLE OF "
                           "octet } }", "o"),
              "Yard.o: BCIR reads an object of its class by defined syntax"),
    # 17.3.4, 17.5.10: a structure without a set, with what needs one within it
    Unplanned("17.3.4", dock("load #Load ::= { ENCODE STRUCTURE { v string STRUCTURED WITH line } } line #SEQUENCE ::= { ENCODING-SPACE } "
                             "string #OCTET-STRING ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF "
                             "octet DETERMINED BY container USING OUTER } }", "load"), "#Load.v(contents): nothing encodes "
                                 "it", "Load ::= SEQUENCE { v OCTET STRING (CONTAINING BOOLEAN) }"),
    Unplanned("17.5.10", dock(f"#Load ::= #CONCATENATION {{ v #CONCATENATION {{ x #BOOL {_MAY} }} }} #There ::= #OPTIONAL load #Load ::= "
                              f"{{ ENCODE STRUCTURE {{ v line STRUCTURED WITH line }} }} {_LINE}", "load"),
              "nothing encodes its optionality"),
    Unplanned("17.1.4", dock("#Load ::= #BOOL o #OUTER ::= { ENCODE WITH Mine } Mine #ENCODINGS ::= { o }", "o"), "the object for #OUTER "
              "is defined by sets alone, without an end"),
    Unplanned("17.3.4", dock("#Load ::= #BOOL o #OUTER ::= { ENCODE WITH PER-BASIC-UNALIGNED }", "o"), "Yard.o: the set that it applies "
              "has no object for #OUTER"),
    Unplanned("17.6.4", dock("#Load ::= #BOOL a #BOOL ::= { ENCODING-SPACE } both #BOOL ::= { ENCODE-DECODE a DECODE AS IF a } load #BOOL "
                             "::= { ENCODE-DECODE both DECODE AS IF a }",
                             "load"), "#Load: Yard.both is defined by ENCODE-DECODE within another"),
    Unplanned("17.6.4", dock("#Load ::= #BOOL a #BOOL ::= { ENCODING-SPACE } both #BOOL ::= { ENCODE-DECODE a DECODE AS IF a } same #BOOL "
                             "::= both load #BOOL ::= { ENCODE-DECODE a DECODE AS IF same }", "load"), "#Load: Yard.both is defined by "
                             "ENCODE-DECODE within another"),
    Unplanned("17.6.4", dock("#Load ::= #CONCATENATION { v #BOOL } a #BOOL ::= { ENCODING-SPACE } both #BOOL ::= { ENCODE-DECODE a "
                             "DECODE AS IF a } load #Load ::= { ENCODE-DECODE { ENCODE STRUCTURE { v both } WITH PER-BASIC-UNALIGNED "
                             "} DECODE AS IF { ENCODE WITH PER-BASIC-UNALIGNED } }", "load"), "#Load: Yard.both is defined by "
                             "ENCODE-DECODE within another"),
    Unplanned("17.6.4", dock(f"#Load ::= #CONCATENATION {{ v #BOOL }} a #BOOL ::= {{ ENCODING-SPACE }} both #BOOL ::= {{ ENCODE-DECODE a "
                             f"DECODE AS IF a }} load #Load ::= {{ ENCODE-DECODE {{ ENCODE STRUCTURE {{ STRUCTURED WITH line }} WITH Mine "
                             f"}} DECODE AS IF {{ ENCODE WITH PER-BASIC-UNALIGNED }} }} {_LINE} Mine #ENCODINGS "
                             "::= { both }", "load"), "#Load: Yard.both is defined by ENCODE-DECODE within another"),
    Unplanned("18.2.4", dock(f"{_TWO} load #Load ::= {{ ENCODE STRUCTURE {{ a two STRUCTURED WITH whole }} WITH DER }} whole #SEQUENCE ::= "
                             f"{{ ENCODING-SPACE }}", "load"),
              "#Load: BER, CER or DER encodes its tag, and another object what is behind it", "Load ::= [3] SEQUENCE { a BOOLEAN }"),
    Unplanned("18.2.4", dock(f"{_TWO} load #Load ::= {{ ENCODE STRUCTURE {{ a two STRUCTURED WITH [t] whole }} WITH DER }} whole #SEQUENCE "
                             f"::= {{ ENCODING-SPACE }} t #TAG ::= {{ "
                             "ENCODE WITH PER-BASIC-UNALIGNED }", "load"), "a built-in set encodes a tag alone", "Load ::= [3] SEQUENCE { "
                                 "a BOOLEAN }"),
    Unplanned("18.2.5.1", plain("#INT") + " n #NUL ::= { ENCODING-SPACE }", "#INT has not both bounds"),
    Unplanned("18.2.5.1", plain("#INT (MIN..5)") + " n #NUL ::= { ENCODING-SPACE }", "#INT has not both bounds"),
    Unplanned("18.2.5.3", plain("#BITS") + " n #NUL ::= { ENCODING-SPACE }", "#BITS has not a single size"),
    Unplanned("18.2.4", dock("load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH { ENCODE WITH PER-BASIC-UNALIGNED } } WITH DER "
                             "}", "load"), "the object of DER for #OPTIONAL",
              "Load ::= SEQUENCE { a BOOLEAN OPTIONAL }"),
    Unplanned("18.2.4", dock("line #SEQUENCE ::= { ENCODING-SPACE }", "line"), "the object of PER-BASIC-UNALIGNED for #OPTIONAL tells a "
              "presence only where",
              "Load ::= SEQUENCE { a BOOLEAN OPTIONAL }"),
    Unplanned("17.2.5", dock(f"#Load ::= #CONCATENATION {{ l #List, v #Item }} #List ::= #SEQUENCE-OF {{ e #SEQUENCE {{ n #INTEGER (0..3) "
                             f"}} }} (SIZE (2)) #Item ::= #INT (0..MAX) item {{< REFERENCE:r >}} #Item ::= {{ ENCODING {{ ENCODING-SPACE "
                             f"{_VARIES} USING r }} }} load #Load ::= {{ ENCODE STRUCTURE {{ v item {{< l.e.n >}} }} WITH "
                             f"PER-BASIC-UNALIGNED }}", "load"),
              "#Load.v: what tells it is a component of a repeated element"),
    Unplanned("22.7.2.7", dock("#Load ::= #CONCATENATION { f #BOOL, l #List } #List ::= #REPETITION { #BOOL } list {< REFERENCE:r "
                               ">} #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE "
                               "variable-with-determinant DETERMINED BY flag-to-be-set USING r } } load #Load ::= { ENCODE STRUCTURE { l { "
                               "ENCODE STRUCTURE { STRUCTURED WITH list {< f >} } WITH PER-BASIC-UNALIGNED } } WITH PER-BASIC-UNALIGNED "
                               "}", "load"), "#Load.l: its flag is no field of the repeated element"),
    # the flag is a field of an element of the repetition that it ends, and not of another one within it or beside it
    Unplanned("22.7.2.7", dock("#Load ::= #REPETITION { #CONCATENATION { l #SEQUENCE-OF { #SEQUENCE { more #BOOL, v #INT (0..7) } } } } "
                               f"how {{< REFERENCE:f >}} #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED "
                               "BY flag-to-be-set USING f } } load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH how {< more >} } WITH "
                               f"Rest }} {_LINE} Rest #ENCODINGS ::= {{ line }} COMPLETED BY PER-BASIC-UNALIGNED", "load"),
              "#Load: its flag is no field of the repeated element"),
    Unplanned("22.7.2.7", dock("#Load ::= #CONCATENATION { a #SEQUENCE-OF { e #SEQUENCE { more #BOOL } }, l #List } #List ::= "
                               "#REPETITION { #BOOL } list {< REFERENCE:f >} #List ::= { ENCODE STRUCTURE { STRUCTURED WITH how {< f >} } "
                               f"WITH PER-BASIC-UNALIGNED }} how {{< REFERENCE:f >}} #REPETITION ::= {{ REPETITION-ENCODING {{ "
                               f"REPETITION-SPACE {_VARIES} DETERMINED BY flag-to-be-set USING f }} }} load #Load ::= {{ ENCODE STRUCTURE {{ "
                               "l list {< a.e.more >} } WITH PER-BASIC-UNALIGNED }", "load"),
              "#Load.l: its flag is no field of the repeated element"),
    Unplanned("22.4.2.3", dock(f"load #Load ::= {{ ENCODE STRUCTURE {{ v item {{< n >}} }} WITH PER-BASIC-UNALIGNED }} item {{< "
                               f"REFERENCE:r >}} #INTEGER ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} "
                               "USING r } }", "load"), "n has a value of the ASN.1 type, and a field that is set has "
                                                       "none", "Load ::= SEQUENCE { n INTEGER (0..7), v INTEGER }"),
    Unplanned("22.4.2.5", row("n #BITS (SIZE (4)), v #Item", item(f"ENCODING {{ ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used "
            f"USING r DECODER-TRANSFORMS {{ {{ "
                              "BITS-TO-COMPOSITE-BITS UNIT nibble }, { BITS-TO-INT AS positive-int } } "
                              "}", "#INT", "r"), "", "v item {< n >}"), "a composite of integers is what the transforms give"),
    Unplanned("22.12.4", dock(f"#Load ::= #CONCATENATION {{ a #Two }} {_ONE_OR_TWO} line #CONCATENATION ::= {{ ENCODING-SPACE SIZE "
                              f"self-delimiting-values MULTIPLE OF octet {_TURNED} }}", "line | two"),
              "its end is told by what stands in them"),
    Unplanned("22.12.4", row("n #INT (0..7), v #Item", _ONE_OR_TWO + listed(
        f"REPETITION-SPACE SIZE {_VARIES[5:]} {_AS} USING r {_TURNED}", "#Two", rest="{ two } COMPLETED BY PER-BASIC-UNALIGNED"),
                             "", "v item {< n >}"), "its end is told by what stands in them"),
    Unplanned("22.8.4.1", row("n #INT (0..255), v #Item", _ONE_OR_TWO + built(
        "#CONCATENATION", "a #Two", f"ENCODING-SPACE {_VARIES} USING r VALUE-PADDING JUSTIFIED right:0 {_FREE}",
        "{ two } COMPLETED BY PER-BASIC-UNALIGNED"), "", "v item {< n >}"), "its unused bits have to be told"),
    Unplanned("22.8.4.1", dock(f"#Load ::= #CONCATENATION {{ a #Two }} {_ONE_OR_TWO} line #CONCATENATION ::= {{ ENCODING-SPACE SIZE "
                               f"self-delimiting-values MULTIPLE OF octet VALUE-PADDING JUSTIFIED right:0 {_FREE} }}", "line | two"),
              "its unused bits have to be told"),
    Unplanned("22.8.4.1", dock(f"#Load ::= #CONCATENATION {{ s #Box }} #Box ::= #CONCATENATION {{ a [#TAG(5)] #NULL }} "
                               f"{_tagged('DETERMINED BY container USING r')} load #Load ::= {{ ENCODE STRUCTURE {{ s box {{< OUTER >}} }} "
                               "WITH PER-BASIC-UNALIGNED }", "load"), "its unused bits have to be told"),
    # an index of X.691 11.5.7 is a bit field, but a type that may have further alternatives says no size
    *(Unplanned("21.4.6", dock("two #Two ::= { ENCODING-SPACE } line #SEQUENCE ::= { ENCODING-SPACE SIZE self-delimiting-values MULTIPLE "
                               f"OF octet VALUE-PADDING JUSTIFIED right:0 {_FREE} }} load #Load ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH "
                               f"line }} WITH {{ two }} COMPLETED BY {of} }}", "load"), "its unused bits have to be told",
                types=f"Load ::= SEQUENCE {{ c CHOICE {{ a Two, b [1] Two{more} }} }} Two ::= BOOLEAN")
      for of, more in (("PER-BASIC-UNALIGNED", ", ..."), ("PER-BASIC-ALIGNED", ""))),
    Unplanned("23.2.3.5", dock("#Load ::= #CHARS load #CHARS ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE variable MULTIPLE OF bit } "
                               "} REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container USING "
                               "OUTER } }", "load"), "the transforms give a bitstring, and no bitstring whose end can be told"),
    Unplanned("23.2.3.5", dock("#Load ::= #CHARS load #CHARS ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 }, { BITS-TO-CHAR AS "
                               "iso10646 } } REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY container "
                               "USING OUTER } }", "load"), "the transforms give a character, and no bitstring whose end can be told"),
    Unplanned("22.7.2.7", dock("#Load ::= #CONCATENATION { f #BOOL, s #BITS } string {< REFERENCE:r >} #BITS ::= { REPETITION-ENCODING { "
                               "REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY flag-to-be-set USING r } } load #Load ::= { "
                               "ENCODE STRUCTURE { s string {< f >} } WITH PER-BASIC-UNALIGNED }", "load"), "#Load.s: its flag is no field "
                               "of the repeated element"),
    Unplanned("21.7.10", dock("#Load ::= #BITS string #BITS ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant "
                              "DETERMINED BY handle } }", "string"), "#Load: its bits, octets or characters have no handle that tells its "
                              "end"),
    Unplanned("23.11", dock(f"#Load ::= #CONCATENATION {{ a #BOOL {_MAY} }} #There ::= #OPTIONAL a #There ::= {{ PRESENCE DETERMINED BY "
                            f"container USING OUTER }} there #There ::= {{ ENCODE-DECODE a DECODE AS IF a }} {_LINE}", "there | line"),
                            "is no defined syntax, as BCIR asks for an optionality"),
    Unplanned("22.6.2.11", row("n #INT (0..7), v #Item", built("#ALTERNATIVES", "a [#TAG(1)] #BOOL, b [#TAG(1)] #BOOL", "ALTERNATIVE USING "
            "r ORDER tag"), "", "v item {< n >}"), "two tags have one number"),
    Unplanned("22.1.3.8", swapped("#Load ::= #CONCATENATION { a #BOOL } all #CONCATENATION ::= { REPLACE COMPONENT WITH #Marked "
                                  "ENCODING-SPACE } load #Load ::= { ENCODE STRUCTURE { STRUCTURED WITH all } }"), "a has no encoding, and "
                                  "there is no set"),
    Unplanned("22.1.3.8", swapped("#Load ::= #CONCATENATION { a #BOOL } #Head ::= #INT (0..3) one {< #E, REFERENCE:r >} #Marked {< #E >} "
                                  "::= { ENCODE STRUCTURE { mark mark } WITH PER-BASIC-UNALIGNED } all #CONCATENATION ::= { REPLACE "
                                  "COMPONENT WITH #Marked ENCODED BY one INSERT AT HEAD #Head ENCODING-SPACE } load #Load ::= { ENCODE "
                                  "STRUCTURE { STRUCTURED WITH all } }"), "a has no encoding, and there is no set"),
    Unplanned("22.1.2.7", swapped("#Load ::= #BOOL one {< #E, REFERENCE:r >} #Marked {< #E >} ::= { ENCODE STRUCTURE { mark mark } WITH "
                                  "PER-BASIC-UNALIGNED } load #Load ::= { REPLACE STRUCTURE WITH #Marked ENCODED BY one "
                                  "}"), "a REFERENCE if, and only if, something is inserted at the head"),
    Unplanned("22.1.2.3", swap("#CONCATENATION { a #ALTERNATIVES { b #CONCATENATION { c #E } } }"), "has to be one of its components"),
    Unplanned("22.1.2.3", swap("#W0 {< #E >} " + "".join(f"#W{i} {{< #V >}} ::= #CONCATENATION {{ a #W{i + 1} {{< #V >}}, b #W{i + 1} {{< "
                                                         f"#V >}} }} " for i in range(14)) + "#W14 {< #V >} ::= #BOOL"),
              "has more than 10000 parts"),
    # 17.1.4: a value that comes to one object again, through a tag, a second object, two sides and what PER encodes
    Unplanned("17.1.4", dock(f"#Load ::= #CONCATENATION {{ a #BOOL }} #Other {{< #E >}} ::= #CONCATENATION {{ held [#TAG(5)] #E }} {_T3} "
                             f"by {{< #E, #ENCODINGS:Set >}} #Other {{< #E >}} ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH line }} WITH Set "
                             f"}} {_LINE} load #CONCATENATION ::= {{ REPLACE STRUCTURE WITH #Other ENCODED BY by "
                             f"}}", "load | t"), "its encoding is defined by itself"),
    Unplanned("17.1.4", dock(f"#Load ::= #CONCATENATION {{ a #BOOL }} #Other {{< #E >}} ::= #CONCATENATION {{ held #E }} by {{< #E, "
                             f"#ENCODINGS:Set >}} #Other {{< #E >}} ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH line }} WITH Set }} {_LINE} "
                             f"load #CONCATENATION ::= {{ ENCODE-DECODE {{ REPLACE STRUCTURE WITH #Other ENCODED BY by }} DECODE AS IF "
                             f"line }}", "load"),
              "its encoding is defined by itself"),
    Unplanned("17.1.4", dock("#Load ::= #CONCATENATION { a #BOOL } #Other {< #E >} ::= #SEQUENCE { held #E } load #CONCATENATION "
                             "::= { REPLACE STRUCTURE WITH #Other ENCODED BY by } by {< #E, "
                             "#ENCODINGS:Set >} #Other {< #E >} ::= { ENCODE WITH Set }", "load"), "its encoding is defined by itself"),
    Unplanned("13.2.12", dock(f"#Load ::= #ALTERNATIVES {{ a #A, b #B }} {_KINDS} load #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY "
                              f"handle HANDLE \"other\" }}", "load | a | b"), "does not exhibit the handle 'other'"),
    Unplanned("22.10.4.3", dock(f"#Load ::= #CONCATENATION {{ a #A, b #B {_MAY} }} {_KINDS} #There ::= #OPTIONAL there #There ::= {{ "
                                f"PRESENCE DETERMINED BY container USING OUTER }} mix #CONCATENATION ::= {{ "
                                "ENCODING-SPACE CONCATENATION ORDER random HANDLE \"kind\" }", "a | b | there | mix"), "only where a "
                                        "handle tells its presence"),
    Unplanned("21.5.7", row(f"a #A {_MAY}, b #B {_MAY}, d #A", f"{_KINDS} #There ::= #OPTIONAL there #There ::= {{ PRESENCE DETERMINED BY "
                            f"handle HANDLE \"kind\" }}", "a | b | there"),
              "one number of the handle means two elements"),
)  # fmt: skip


class Long(NamedTuple):
    """A number of more digits than Python writes, which an encoding has or somebody gives, and what a refusal shows."""

    clause: str
    text: str
    #: The bits that are read, or the value that is given.
    value: object
    said: str


_LONG = 1 << 20000
#: A number of 20000 bits behind the count of these: the least one, and the greatest power of two.
_LEAST, _MOST_OF_ALL = (format(20000, "016b") + bits.ljust(20000, "0") for bits in ("1", "01"))
_AS_LONG = (
    f"wide {{< REFERENCE:r >}} #INT ::= {{ ENCODING {{ ENCODING-SPACE {_VARIES} USING r }} }} "
)


def _by_a_long_one(cls: str, syntax: str, built: bool = False) -> str:
    """An element `v` that the field `m` tells something, which is as long as the field `n` says."""
    how = (
        "{ ENCODE STRUCTURE { STRUCTURED WITH what {< m >} } WITH PER-BASIC-UNALIGNED }"
        if built
        else "what {< m >}"
    )
    return row(f"n #INT (0..65535), m #INT, v {cls}", f"{_AS_LONG} what {{< REFERENCE:r >}} {cls.split()[0]} ::= {{ {syntax} }}",
               "", f"m wide {{< n >}}, v {how}")  # fmt: skip


_TOLD = f"ENCODING-SPACE {_VARIES} USING r"
LONG = (
    Long("23.7.4", after("#INT (0..MAX)", f"ENCODING {{ {_TOLD} }}", "#INT (0..65535)"), _LEAST,
         "a number of 20000 bits is outside the bounds of its class"),
    Long("23.7.3", after("#INT (0..MAX)", f"ENCODING {{ {_TOLD} }}", "#INT (0..65535)"), {"v": -_LONG},
         "a number of 20001 bits is outside the bounds of its class"),
    Long("23.15.4", row("n #INT (0..65535), v [#TAG(5)] #INTEGER", f"t {{< REFERENCE:r >}} #TAG ::= {{ {_TOLD} }}", "", "v [t {< n >}] USE-SET"),
         _LEAST, "the tag a number of 20000 bits stands where 5 is"),
    Long("22.4.4.2", _by_a_long_one("#BOOL", _TOLD), _LEAST, "what tells its size says a number of 20000 bits"),
    Long("22.4.4.2", _by_a_long_one("#BOOL", _TOLD), _MOST_OF_ALL, "its space of a number of 19999 bits bits is longer"),
    Long("22.4.3.8", _by_a_long_one("#BOOL", f"ENCODING-SPACE {_VARIES} DETERMINED BY field-to-be-used USING r"), {"m": _LONG, "v": True},
         "what tells it says a number of 20001 bits, and it is 1"),
    Long("21.3.4", _by_a_long_one("#BOOL", _TOLD), {"m": _LONG, "v": True}, "the value given is a number of 20001 bits, and what"),
    Long("22.3.4", _by_a_long_one("#BOOL", "START-POINTER r ENCODING-SPACE"), _MOST_OF_ALL, "the encoding ends before it"),
    Long("22.6.4", _by_a_long_one("#ALTERNATIVES { a #BOOL, b #NUL }", "ALTERNATIVE USING r", True), _MOST_OF_ALL,
         "there is no alternative a number of 19999 bits"),
    Long("22.7.4", _by_a_long_one("#REPETITION { #BOOL } (SIZE (0..3))", f"REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} MULTIPLE OF "
                                  "repetitions USING r }", True), _MOST_OF_ALL, "a number of 19999 bits elements are outside the bounds"),
    Long("22.8.4", _by_a_long_one("#INT", "ENCODING { ENCODING-SPACE SIZE 8 VALUE-PADDING JUSTIFIED left:2 UNUSED BITS USING r }"),
         _MOST_OF_ALL + "00000000", "a number of 19999 bits bits are unused"),
    Long("24.3.10", _by_a_long_one("#BOOL", f"{_TOLD} ENCODER-TRANSFORMS {{ {{ INT-TO-INT mapping:{{ {{ source {{ 1 }}, result 2 }} }} }} }}"),
         _MOST_OF_ALL, "a number of 19999 bits is not in the list"),
)  # fmt: skip


class Way(NamedTuple):
    """Definitions that lead to one another by what they name."""

    clause: str
    #: What stands before them, each of them, which leads from `{i}` to `{j}`, and the last one.
    before: str
    each: str
    last: str
    dock: str
    value: object
    bits: str
    #: What is said where the last one leads to the first one again.
    refused: str

    def text(self, long: int, circle: bool = False) -> str:
        row = [self.each.format(i=i, j=i + 1) for i in range(long)]
        row.append(self.each.format(i=long, j=0) if circle else self.last.format(i=long))
        return dock(f"{self.before} {' '.join(row)}", self.dock)


_BY_NAMES = "is defined by names alone, without an end"
_GIVEN = "OPTIONAL-ENCODING"
_LOAD = f"#Load ::= #CONCATENATION {{ p #BOOL, v #BOOL {_GIVEN} #OPTIONAL }} {_LINE} outer #OUTER ::= {{ PADDING MULTIPLE OF bit }}"

WAYS = (
    # 16.1, 13.2.10.7: a class that is another one, for whose category, encoding object, type and components it stands
    Way("16.1", "#Load ::= #A0 load #BOOL ::= { ENCODING-SPACE SIZE 2 TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'00'B }", "#A{i} ::= #A{j}",
        "#A{i} ::= #BOOL", "load", True, "10000000", _BY_NAMES),
    Way("18.2.3", "#Load ::= #A0 load #Load ::= { ENCODE WITH PER-BASIC-UNALIGNED }", "#A{i} ::= #A{j}", "#A{i} ::= #BOOLEAN",
        "load", True, "10000000", _BY_NAMES),
    Way("17.5.2", f"#Load ::= #A0 {_LINE} load #Load ::= {{ ENCODE STRUCTURE {{ STRUCTURED WITH line }} WITH PER-BASIC-UNALIGNED "
        "}", "#A{i} ::= #A{j}", "#A{i} ::= #CONCATENATION {{ v #BOOL }}", "load", {"v": True}, "10000000", _BY_NAMES),
    Way("23.7.2.2", "#Load ::= #A0 load #Load ::= { ENCODING { IF bounded-without-negatives ENCODING-SPACE SIZE fixed-to-max "
        "ENCODING positive-int } }", "#A{i} ::= #A{j}", "#A{i} ::= #INT (0..5)", "load", 5, "10100000", _BY_NAMES),
    Way("22.6.2.7", f"#Load ::= #ALTERNATIVES {{ a #A0 }} {_T3} load #ALTERNATIVES ::= {{ ALTERNATIVE DETERMINED BY handle "
        "HANDLE \"tag\" }".replace("{ ENCODING-SPACE SIZE 3 }", "{ ENCODING-SPACE SIZE 3 EXHIBITS HANDLE \"tag\" AT { 0..2 } AS "
                                   "tag:any }"),
        "#A{i} ::= #A{j}", "#A{i} ::= [#TAG(5)] #BOOL", "load | t", ("a", True), "10110000", _BY_NAMES),
    Way("22.6.2.10", "#Load ::= #CONCATENATION { n #INT (0..7), v #ALTERNATIVES { a #A0, b [#TAG(5)] #BOOL } } how {< "
        "REFERENCE:r >} #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY field-to-be-set USING r ORDER tag } load #Load ::= { ENCODE "
        "STRUCTURE { v { ENCODE STRUCTURE { STRUCTURED WITH how {< n >} } WITH PER-BASIC-UNALIGNED } } WITH PER-BASIC-UNALIGNED }",
        "#A{i} ::= #A{j}", "#A{i} ::= [#TAG(6)] #BOOL", "load", {"n": 1, "v": ("a", True)}, "00110000", _BY_NAMES),
    Way("18.2.3", f"#Load ::= #CHOICE {{ a #A0, b #BOOLEAN }} {_TWO}", "#A{i} ::= #A{j}", "#A{i} ::= #INTEGER (0..3)", "two",
        ("a", 2), "11000000", _BY_NAMES),
    # 17.1.4: an object that is another one, or that applies the set which has another one
    Way("17.1.7", "#Load ::= #A0 load #Load ::= given given #BOOL ::= { ENCODING-SPACE }", "#A{i} ::= #A{j}", "#A{i} ::= #BOOL",
        "load", True, "10000000", _BY_NAMES),
    Way("17.1.4", "#Load ::= #BOOL", "o{i} #Load ::= o{j}", "o{i} #Load ::= {{ ENCODING-SPACE }}", "o0", True, "10000000", _BY_NAMES),
    Way("17.3", "#Load ::= #BOOL", "o{i} #Load ::= {{ ENCODE WITH S{i} }} S{i} #ENCODINGS ::= {{ o{j} }}",
        "o{i} #Load ::= {{ ENCODING-SPACE }}", "o0", True, "10000000", "encodes it by itself, without an end"),
    Way("17.3", f"{_LOAD}", "o{i} #OPTIONAL ::= {{ ENCODE WITH S{i} }} S{i} #ENCODINGS ::= {{ o{j} }}",
        "o{i} #OPTIONAL ::= {{ PRESENCE DETERMINED BY container USING OUTER }}", "line | o0 | outer", {"p": True, "v": True}, "11",
        "is defined by sets alone, without an end"),
    Way("17.3", "#Load ::= #BOOL", "o{i} #OUTER ::= {{ ENCODE WITH S{i} }} S{i} #ENCODINGS ::= {{ o{j} }}",
        "o{i} #OUTER ::= {{ PADDING MULTIPLE OF nibble }}", "o0", True, "1000", "is defined by sets alone, without an end"),
    # 18.1.3: a set that another one is in
    Way("18.1.3", "#Load ::= #BOOL load #Load ::= { ENCODING-SPACE }", "S{i} #ENCODINGS ::= {{ S{j} }}",
        "S{i} #ENCODINGS ::= {{ load }}", "S0", True, "10000000", "contains itself"),
)  # fmt: skip
