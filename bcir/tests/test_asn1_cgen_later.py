"""The generated C of `cgen.generate(..., later=True)`: what a later version added to a type is a value, and is sent on.

An encoding has it as it stands in the transfer syntax it came in, so it is sent on in that one alone, or in the basic
rules of the variant whose canonical ones it was read by (X.680 6, 7.1). COER, BER and DER send an item of an ENUMERATED
as its number (X.696 11, X.690 8.4), which C has whatever version named it. PER sends an index among the additions
(X.691 14.3), and one of the last 65536 numbers of the C type stands for that: 16384 for each of PER's four syntaxes. An
alternative of a CHOICE is `u.later_`: the index or the tag that tells it, its octets, and the syntax.

`test_asn1_later_versions` has the oracle's side, and that without the option the answer is `P_E_LIMIT`.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import os
import random
from collections import Counter

from bcir.asn1 import cgen, tool
from bcir.asn1.codec import NULL
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.schema import Contained, Later
from bcir.asn1.tags import Asn1Error, TagClass
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import (
    READS,
    WRITES,
    Codecs,
    Given,
    compilers,
    damaged,
    has_later,
    in_octets,
    no_warning,
    oracles,
    sanitized,
)
from bcir.tests.asn1_random_schemas import versions
from bcir.tests.test_asn1_later_versions import (
    _PLACES,
    _SENT,
    _TAGGED,
    _contents,
    _hex,
    _legal,
    _octets,
    _tag,
    _Tagged,
)
from bcir.tests.test_asn1_later_versions import _types as _tagged_types
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_RULES = ("coer", "uper", "aper", "der")
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
#: Of each reading rule of PER, the name of the syntax that `Later` has, and its number in C.
_SYNTAX = {rule: (tool.carrier(rule).name, at) for at, rule in enumerate(("uper", "buper", "aper", "baper"), 1)}  # fmt: skip
#: And of each reading rule. The decoder that the C of DER calls `decode` reads BER.
_SYNTAXES = _SYNTAX | {
    "der!": (tool.carrier("der").name, 5),
    "der": (tool.carrier("ber").name, 6),
    "coer": (tool.carrier("coer").name, 7),
}
#: The rules that send on what each has read of a later version: for PER, whose index no other has, ...
_SENDS_ON = {
    "uper": ("uper", "buper"),
    "buper": ("buper",),
    "aper": ("aper", "baper"),
    "baper": ("baper",),
}
#: ... an alternative that came by the others, ...
_ALTERNATIVE = _SENDS_ON | {"coer": ("coer",), "der": ("der",), "der!": ("der",)}
#: ... and an item, which is its number there.
_SENDS_ON |= {rule: ("coer", "der") for rule in ("coer", "der", "der!")}
#: The first number that stands for an index, in each C type of an ENUMERATED.
_U32, _I64 = (1 << 32) - (1 << 16), (1 << 63) - (1 << 16)


@functools.cache
def _types(body: str) -> dict:
    text = f"Later DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND"
    return compile_module(text, "later.asn1").module.types


def _how() -> dict:
    """In the thorough tier C runs under the sanitizers."""
    return sanitized() if _THOROUGH and _CC else {}


def _own(reading: str) -> str:
    """The rule of the oracle that reads what the C does by `reading`."""
    return {"der!": "der", "der": "ber"}.get(reading, reading)


def _agree(types, asks, wants, *, rules=_RULES, **how) -> list[str]:
    """What the C of `rules` says to `asks`, each of which is among the answers that `wants` has for it. Of those, `ERR`
    and `UNWRITABLE` alone are with whatever number."""
    basic = "uper" in rules
    codecs = Codecs(types, list(types), rules, basic=basic, later=True, **how, **_how())
    said = codecs.ask(asks)
    for ask, want, got in zip(asks, wants, said, strict=True):
        assert got in want or got.split()[0] in want, (*ask[:3], ask[3].hex(), ask[4:], got, want)
    return said


# --- X.680 6 and X.691 14.3: an item ------------------------------------------------------------

#: An ENUMERATED in either C type, whose `c` is the addition with the index 0; one without an addition, and one with
#: more of them than an expression tells apart, whose last has the index 69; and a later version of each.
_ITEMS = f"""E ::= ENUMERATED {{ a, b, ..., c }}
S ::= ENUMERATED {{ a(-1), b(0), ..., c(2) }}
N ::= ENUMERATED {{ a, b, ... }}
M ::= ENUMERATED {{ a, ..., {", ".join(f"b{n}" for n in range(70))} }}"""
_MORE = _ITEMS.replace(" }", ", d, e, f, g }")
#: An index, behind the 1 of an extension by X.691 11.6 in the fields of `in_octets`.
_INDICES = (
    (1, "1 0 000001"),
    (63, "1 0 111111"),
    (64, "1 1 | 00000001 01000000"),
    (255, "1 1 | 00000001 11111111"),
    (256, "1 1 | 00000010 00000001 00000000"),
    (16383, "1 1 | 00000010 00111111 11111111"),
    (16384, "1 1 | 00000010 01000000 00000000"),
    (65535, "1 1 | 00000010 11111111 11111111"),
    ((1 << 64) - 1, "1 1 | 00001000 11111111 11111111 11111111 11111111 11111111 11111111 11111111 11111111"),
    (1 << 64, "1 1 | 00001001 00000001 00000000 00000000 00000000 00000000 00000000 00000000 00000000 00000000"),
)  # fmt: skip
#: A number, by the rules that send it: the octets of X.696 11, those of X.690 8.4, and whether C has it.
_NUMBERS = (
    ("E", 3, "03", "0a 01 03", True),
    ("E", 127, "7f", "0a 01 7f", True),
    ("E", 128, "82 00 80", "0a 02 00 80", True),
    ("E", _U32 - 1, "85 00 ff fe ff ff", "0a 05 00 ff fe ff ff", True),
    ("E", _U32, "85 00 ff ff 00 00", "0a 05 00 ff ff 00 00", False),
    ("E", (1 << 32) - 1, "85 00 ff ff ff ff", "0a 05 00 ff ff ff ff", False),
    ("E", 1 << 32, "85 01 00 00 00 00", "0a 05 01 00 00 00 00", False),
    ("S", -2, "81 fe", "0a 01 fe", True),
    ("S", _U32, "85 00 ff ff 00 00", "0a 05 00 ff ff 00 00", True),
    ("S", _I64 - 1, "88 7f ff ff ff ff fe ff ff", "0a 08 7f ff ff ff ff fe ff ff", True),
    ("S", _I64, "88 7f ff ff ff ff ff 00 00", "0a 08 7f ff ff ff ff ff 00 00", False),
    ("S", (1 << 63) - 1, "88 7f ff ff ff ff ff ff ff", "0a 08 7f ff ff ff ff ff ff ff", False),
)


def test_an_item_is_there_and_is_sent_on_as_it_came():
    """At both sides of every bound: of X.691 11.6.1's six bits, of one octet and of two, of the indices that C has a
    number for, and of the numbers that stand for those, which no other rule sends an item with (`P_E_LIMIT`)."""
    types = _types(_ITEMS)
    rows = []  # (root, reading, octets, the oracle's value, C's, or None where it has none)
    for root, first in (("E", _U32), ("S", _I64)):
        for reading, (syntax, at) in _SYNTAX.items():
            for index, bits in _INDICES:
                octets = in_octets(bits, reading in ("aper", "baper"))
                number = None if index >= 16384 else first + 16384 * (at - 1) + index
                rows.append((root, reading, octets, Later(syntax, index), number))
            rows.append((root, reading, in_octets("1 0 000000", False), 2, 2))
    for root, number, coer, der, has in _NUMBERS:
        for reading, octets in (("coer", coer), ("der", der), ("der!", der)):
            rows.append((root, reading, bytes.fromhex(octets), number, number if has else None))
    for root, reading, octets, value, _number in rows:
        rule = READS[reading][0] if reading == "der!" else reading
        got = tool.decode(types[root], octets, rule)
        assert got == value, (root, reading, got)
        assert tool.encode(types[root], got, rule) == octets, (root, reading, got)
    probes = {root: "(uint64_t)v->value" for root in types}
    for cc in compilers():
        with no_warning():
            codecs = Codecs(
                types, list(types), _RULES, basic=True, later=True, cc=cc, probes=probes
            )
        said = codecs.ask([("dec", reading, root, octets) for root, reading, octets, *_ in rows])
        for (root, reading, octets, value, number), got in zip(rows, said, strict=True):
            want = "ERR 5" if number is None else f"OK {octets.hex()} {number % (1 << 64)}"
            assert got == want, (cc, root, reading, value, got, want)


def test_an_item_is_sent_on_in_the_syntax_it_came_in_alone():
    """X.680 6. What a canonical decoder read is an encoding of the basic rules of its variant too, and what a basic
    one read is not known to be one of the canonical rules: `encode` refuses it, and `encode_basic` sends it on. All
    else is written by every rule, and by those two alike."""
    old, new = _types(_ITEMS), _types(_MORE)
    asks, wants = [], []
    items = {  # the numbers of the later version, and the index of the last, which the earlier one does not know
        "E": ((0, 1, 2, 5), 3),
        "S": ((-1, 0, 2, 5), 3),
        "N": ((0, 1, 2), 0),
        "M": ((0, 1, 70, 73), 72),
    }
    for root, (numbers, index) in items.items():
        for number in numbers:
            for reading, sends_on in _SENDS_ON.items():
                rule = READS[reading][0] if reading == "der!" else reading
                octets = tool.encode(new[root], number, rule)
                value = tool.decode(old[root], octets, rule)
                known, by_index = number != numbers[-1], reading in _SYNTAX
                has = Later(_SYNTAX[reading][0], index) if by_index and not known else number
                assert value == has, (root, reading, value, has)
                for writing in (*_RULES, *WRITES):
                    asks.append(("dec", reading, root, octets, writing))
                    if known or writing in sends_on:
                        sent = tool.encode(old[root], value, writing)
                        assert sent == tool.encode(new[root], number, writing), (*asks[-1], sent)
                        wants.append((f"OK {sent.hex()}",))
                        continue
                    try:
                        raise AssertionError((*asks[-1], tool.encode(old[root], value, writing)))
                    except Asn1Error:
                        wants.append(("UNWRITABLE 4",))
    if _CC is not None:
        _agree(old, asks, wants)


def test_a_number_that_stands_for_an_index_is_held_to_it():
    """What a caller puts in the struct: an index that this version has a name for, or one of another syntax, is
    `P_E_VALUE`, as is to a rule of numbers any that stands for an index, and to PER a number that no item has."""
    types = _types(_ITEMS)
    rows = [  # (root, the number, the rules that write it, and as what)
        ("E", "T_LATER_ITEM_U32", {}),  # `c` has the index 0
        ("N", "T_LATER_ITEM_U32", {"uper": "80", "buper": "80"}),
        ("M", "T_LATER_ITEM_U32 + 69u", {}),
        ("M", "T_LATER_ITEM_U32 + 70u", {"uper": "c05180", "buper": "c05180"}),
        ("E", "T_LATER_ITEM_U32 + 1u", {"uper": "81", "buper": "81"}),
        ("E", "T_LATER_ITEM_U32 + 16384u * (T_SYNTAX_BASIC_UPER - 1u) + 1u", {"buper": "81"}),
        ("E", "T_LATER_ITEM_U32 + 16384u * (T_SYNTAX_BASIC_UPER - 1u)", {}),
        ("E", "T_LATER_ITEM_U32 + 16384u * (T_SYNTAX_APER - 1u) + 64u", {"aper": "c00140", "baper": "c00140"}),
        ("E", "T_LATER_ITEM_U32 + 16384u * (T_SYNTAX_BASIC_APER - 1u) + 64u", {"baper": "c00140"}),
        ("E", "UINT32_MAX", {"baper": "c0023fff"}),
        ("E", "T_LATER_ITEM_U32 - 1u", {"coer": "8500fffeffff", "der": "0a0500fffeffff"}),
        ("E", "3u", {"coer": "03", "der": "0a0103"}),
        ("S", "T_LATER_ITEM_I64", {}),
        ("S", "T_LATER_ITEM_I64 + 1", {"uper": "81", "buper": "81"}),
        ("S", "INT64_MAX", {"baper": "c0023fff"}),
        ("S", "T_LATER_ITEM_I64 - 1", {"coer": "887ffffffffffeffff", "der": "0a087ffffffffffeffff"}),
        ("S", "(int64_t)T_LATER_ITEM_U32 + 1", {"coer": "8500ffff0001", "der": "0a0500ffff0001"}),
        ("S", "INT64_MIN", {"coer": "888000000000000000", "der": "0a088000000000000000"}),
    ]  # fmt: skip
    if _CC is None:
        return
    given = [(root, Given(f"{{{number}}}")) for root, number, _each in rows]
    codecs = Codecs(types, list(types), _RULES, given, basic=True, later=True, **_how())
    asks = [("enc", rule, at) for at in range(len(rows)) for rule in (*_RULES, *WRITES)]
    for (_enc, rule, at), got in zip(asks, codecs.ask(asks), strict=True):
        want = rows[at][2].get(rule)
        assert got == ("ERR 4" if want is None else f"OK {want}"), (rule, *rows[at], got)


def test_two_items_are_one_where_their_index_and_variant_are():
    """Equality, which a SET OF, a DEFAULT and `t_eq_T` ask, of what the canonical decoder of a variant read and its
    basic one, as `same_value` has it; and of no two others, of which some are apart by the same bit."""
    types = _types(_ITEMS)
    first = {"E": "T_LATER_ITEM_U32", "S": "T_LATER_ITEM_I64"}
    asks, wants = [], []
    others = [(at, index) for at in range(4) for index in (0, 1, 2)]  # `c` has the index 0
    for root in "ES":
        for reading, (_name, number) in _SYNTAX.items():
            octets = in_octets("1 0 000001", False)
            asks.append(("dec", reading, root, octets))
            same = [at // 2 == (number - 1) // 2 and index == 1 for at, index in others]
            bits = sum(1 << i for i, one in enumerate(same) if one)
            assert bin(bits).count("1") == 2
            wants.append((f"OK {octets.hex()} {bits}",))
        asks.append(("dec", "coer", root, b"\3"))
        wants.append((f"OK 03 {1 << len(others)}",))
    probes = {
        root: " | ".join(
            f"((unsigned long long)t_eq_{root}(v, &(const t_{root}){{{x}}}) << {i})"
            for i, x in enumerate([*(f"{first[root]} + {16384 * at + index}" for at, index in others), "3", "3 + 16384"])
        )
        for root in first
    }  # fmt: skip
    if _CC is not None:
        _agree(types, asks, wants, probes=probes, equality=True)


def test_a_type_with_an_item_among_those_numbers_has_no_such_c():
    """No item of either C type may have a number that stands for an index: that type is refused, by name, where the C
    is generated. One that no later version adds to has no such numbers."""
    text = "E ::= ENUMERATED {{ low, {}high({}){} }}"
    for body in (
        text.format("..., ", _U32, ""),
        text.format("..., ", (1 << 32) - 1, ""),
        text.format("..., ", _I64, ""),
        text.format("..., ", (1 << 63) - 1, ""),
        text.format("", _I64, ", ..."),
    ):
        cgen.generate(_types(body), ["E"], prefix="t_", rules=["uper"], basic=True)
        try:
            cgen.generate(_types(body), ["E"], prefix="t_", rules=["uper"], later=True)
        except Asn1Error as refusal:
            says = "E has an item 'high' among the last 65536 numbers of its C type"
            assert says in str(refusal), refusal
        else:
            raise AssertionError(f"generated: {body}")
    for body, ctype in (
        (text.format("..., ", _U32 - 1, ""), "uint32_t"),
        (text.format("..., ", 1 << 32, ""), "int64_t"),
        (text.format("..., ", _I64 - 1, ""), "int64_t"),
        (text.format("", _U32, ", ..."), "int64_t"),
        (text.format("", _I64, ""), "int64_t"),
    ):
        source = cgen.generate(_types(body), ["E"], prefix="t_", rules=["uper"], later=True)
        assert f"{ctype} value;" in source.header, body


def test_a_constant_in_c_has_the_number_of_its_item():
    """`ValueWriter`: an item as a decoder of the oracle has it, and no number that stands for one of another, nor an
    index past those that have a number, nor what a rule read that sends numbers. Without the option it has none."""
    types = _types(_ITEMS)
    writer = cgen.ValueWriter(cgen.CModel(types, list(types), "t_", later=True), "uper")
    plain = cgen.ValueWriter(cgen.CModel(types, list(types), "t_"), "uper")

    def refused(writer, root, value) -> None:
        try:
            text = writer.define("w", root, value)
        except Asn1Error as refusal:
            assert "value is" in str(refusal) and "stand" in str(refusal), refusal
        else:
            raise AssertionError((root, value, text))

    for root, first in (("E", _U32), ("S", _I64)):
        for at, (syntax, number) in enumerate(_SYNTAX.values()):
            text = writer.define(f"v{at}", root, Later(syntax, 9))
            assert f"= {first + 16384 * (number - 1) + 9}" in text.splitlines()[-1], text
            refused(plain, root, Later(syntax, 9))
        for value in (
            Later(_SYNTAX["uper"][0], 16384),
            Later("DER", 1),
            Later("XER", "d"),
            first,
            first + 65535,
        ):
            refused(writer, root, value)
        for one in (writer, plain):
            assert ".value = 3" in one.define("known", root, 3)
        assert f".value = {first}" in plain.define("last", root, first)


# --- X.680 6 and 29.1: an alternative -------------------------------------------------------------

_CHOICES = """C ::= CHOICE {{ a [0] INTEGER, ..., b [1] BOOLEAN{0} }}
N ::= CHOICE {{ a [0] NULL, ...{0} }}
M ::= CHOICE {{ a [0] NULL, ..., {1}{0} }}
W ::= CHOICE {{ a [0] NULL, ..., b [1000] NULL{0} }}
U ::= CHOICE {{ u CHOICE {{ a [0] INTEGER, b [1] BOOLEAN }}, v [3] NULL, ..., c [2] NULL{0} }}
D ::= CHOICE {{ c C, n [3] NULL }}
V ::= CHOICE {{ c C, n [200] NULL }}
P ::= SEQUENCE {{ c C OPTIONAL, j [3] INTEGER }}
Q ::= SEQUENCE {{ c C, j [3] INTEGER }}
R ::= SET {{ c C, j [3] INTEGER }}"""


def _choices(names: str, more: str = "") -> dict:
    """Of `names`. A CHOICE whose `b` is the addition with the index 0; one without an addition, and with no value for
    what it has; one with more additions than an expression tells apart, whose last has the index 69; one whose tags
    take more octets than one; and one that has another in it, whose tags are its own then. Behind them are the places
    that such a one can have: 25.6, 27.3 and 29.3 keep what is added to it apart from [3] and [200], but in Q, where `c`
    has to be there."""
    types = _types(_CHOICES.format(more, ", ".join(f"b{n} [{n + 1}] NULL" for n in range(70))))
    return {name: types[name] for name in names}


#: A tag: its class and number, and its octets by X.696 8.7.2 and by X.690 8.1.2.
_TAGS = (
    (TagClass.UNIVERSAL, 2, "02", "02"),
    (TagClass.APPLICATION, 3, "43", "43"),
    (TagClass.PRIVATE, 0, "c0", "c0"),
    (TagClass.CONTEXT, 30, "9e", "9e"),
    (TagClass.CONTEXT, 31, "9f", "9f 1f"),
    (TagClass.CONTEXT, 62, "be", "9f 3e"),
    (TagClass.CONTEXT, 63, "bf 3f", "9f 3f"),
    (TagClass.CONTEXT, 127, "bf 7f", "9f 7f"),
    (TagClass.CONTEXT, 128, "bf 81 00", "9f 81 00"),
    (TagClass.APPLICATION, 16383, "7f ff 7f", "5f ff 7f"),
    (TagClass.PRIVATE, 16384, "ff 81 80 00", "df 81 80 00"),
    (TagClass.CONTEXT, (1 << 32) - 1, "bf 8f ff ff ff 7f", "9f 8f ff ff ff 7f"),
    (TagClass.CONTEXT, 1 << 32, "bf 90 80 80 80 00", "9f 90 80 80 80 00"),
)
#: How many octets an alternative has: at the bounds of the lengths of X.696 8.6 and X.690 8.1.3, and of X.691 11.9,
#: whose fragments are of 16K, 32K, 48K and 64K.
_LENGTHS = (0, 1, 127, 128, 255, 256, 16383, 16384, 65535, 65536, 81920)


def _definite(octets: bytes) -> bytes:
    """`octets` behind their length by X.696 8.6 and by X.690 8.1.3 and 10.1."""
    n = len(octets)
    size = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return (bytes([n]) if n < 128 else bytes([0x80 | len(size)]) + size) + octets


def _in_pieces(octets: bytes) -> bytes:
    """`octets` behind their lengths by X.691 11.9.3.6 to 11.9.3.8."""
    out = b""
    while len(octets) >= 16384:
        n = min(4, len(octets) // 16384)
        out, octets = out + bytes([0xC0 | n]) + octets[: n * 16384], octets[n * 16384 :]
    n = len(octets)
    return out + (bytes([n]) if n < 128 else bytes([0x80 | n >> 8, n & 255])) + octets


#: What BER alone reads, and what DER sends of it: what shows without its type is held to X.690 10 and 11.
_OF_BER = (
    ("a1 80 02 01 05 00 00", "a1 03 02 01 05"),
    ("a1 81 03 02 01 05", "a1 03 02 01 05"),
    ("a1 03 01 01 01", None),  # a TRUE that is not ff (11.1)
    ("a1 07 24 05 04 03 01 02 03", None),  # an OCTET STRING in pieces (10.2)
    ("a1 08 31 06 02 01 02 01 01 ff", None),  # a SET in no order (10.3)
)


def _key(key) -> int:
    """`t_later.key` for what tells an alternative in a `Later`."""
    return key if isinstance(key, int) else key.cls << 62 | key.number


def test_an_alternative_is_there_and_is_sent_on_as_it_came():
    """At both sides of every bound: of X.691 11.6.1's six bits and of X.696 8.7.2's and X.690 8.1.2's one octet, of the
    64 bits that C has for an index and of the 32 that every decoder has for the number of a tag, and of the lengths. No
    octets are what the open type of a NULL has in OER, and nothing in PER, where any encoding has one (11.1.4)."""
    types = _choices("CNUW")
    five = "00000010 00000001 00000101"  # an INTEGER, 5, in an open type
    rows = []  # (root, reading, octets, the oracle's value, or None, and the status of C, 0 where it has it)
    for root in types:
        for reading in _SYNTAX:
            unknown, aligned = _SYNTAX[reading][0], reading in ("aper", "baper")
            for index, bits in _INDICES:
                octets = in_octets(f"{bits} | {five}", aligned)
                rows.append(
                    (root, reading, octets, (Later(unknown, index), b"\1\5"), 5 * (index >> 64))
                )
        for cls, number, coer, der in _TAGS:
            tag, wide = _tag(number, cls), number >> 32
            for reading, octets in (("coer", coer), ("der", der), ("der!", der)):
                value = Later(_SYNTAXES[reading][0], tag), b"\1\5"
                if reading != "coer":
                    value = value[0], _hex(der) + b"\1\5"
                sent = _hex(octets) + (b"\2" if reading == "coer" else b"") + b"\1\5"
                status = wide * (5 if reading == "coer" else 3)
                rows.append((root, reading, sent, None if wide else value, status))
    for n in _LENGTHS:
        has = bytes(i * 7 & 255 for i in range(n))
        for reading in _SYNTAX:  # an octet has all that is in front, so both variants have the same
            value = (Later(_SYNTAX[reading][0], 1), has) if n else None
            rows.append(("N", reading, b"\x81" + _in_pieces(has), value, 0 if n else 3))
        rows.append(
            ("N", "coer", b"\x82" + _definite(has), (Later(_SYNTAXES["coer"][0], _tag(2)), has), 0)
        )
        for reading in ("der", "der!"):
            octets = b"\x82" + _definite(has)
            rows.append(("N", reading, octets, (Later(_SYNTAXES[reading][0], _tag(2)), octets), 0))
    for root, reading, octets, value, _status in rows:
        where = (root, reading, octets[:20].hex())
        try:
            got = tool.decode(types[root], octets, _own(reading))
        except Asn1Error:
            assert value is None, where
            continue
        assert got == value, (*where, got)
        assert tool.encode(types[root], got, reading.strip("!")) == octets, where
    later = "v->u.later_"
    probes = {
        root: f"v->tag == T_{root}_later_ ? ({later}.key << 3 | {later}.key >> 61) ^ {later}.syntax : 0u"
        for root in types
    }
    for cc in compilers():
        with no_warning():
            codecs = Codecs(
                types, list(types), _RULES, basic=True, later=True, cc=cc, probes=probes
            )
        said = codecs.ask([("dec", reading, root, octets) for root, reading, octets, *_ in rows])
        for (root, reading, octets, value, status), got in zip(rows, said, strict=True):
            want = f"ERR {status}"
            if not status:
                key = _key(value[0].key)
                turned = (key << 3 & (1 << 64) - 1 | key >> 61) ^ _SYNTAXES[reading][1]
                want = f"OK {octets.hex()} {turned}"
            assert got == want, (cc, root, reading, octets[:20].hex(), got[-60:], want[-60:])


def test_an_alternative_is_sent_on_in_the_syntax_it_came_in_alone():
    """X.680 6. What a canonical decoder read is an encoding of the basic rules of its variant too, and what a basic
    one read is not known to be one of the canonical rules, but where the octets show it, which is BER to DER. All else
    is written by every rule."""
    old, new = (
        _choices("CNMUW", more) for more in ("", ", k [70001] INTEGER, l [PRIVATE 5] BOOLEAN")
    )
    asks, wants = [], []
    for root, known in (
        ("C", ("b", True)),
        ("N", ("a", NULL)),
        ("M", ("b69", NULL)),
        ("U", ("u", ("b", False))),
        ("W", ("b", NULL)),
    ):
        for value in (known, ("k", 7), ("l", True)):
            for reading, sends_on in _ALTERNATIVE.items():
                octets = tool.encode(new[root], value, reading.strip("!"))
                got = tool.decode(old[root], octets, _own(reading))
                assert has_later(got) == (value != known), (root, reading, got)
                for writing in (*_RULES, *WRITES):
                    asks.append(("dec", reading, root, octets, writing))
                    if value == known or writing in sends_on:
                        wants.append((f"OK {tool.encode(new[root], value, writing).hex()}",))
                        assert tool.encode(old[root], got, writing).hex() == wants[-1][0][3:]
                        continue
                    try:
                        raise AssertionError((*asks[-1], tool.encode(old[root], got, writing)))
                    except Asn1Error:
                        wants.append(("UNWRITABLE 4",))
    for sent, want in _OF_BER:
        asks += [("dec", reading, "N", _hex(sent)) for reading in ("der", "der!")]
        wants += [("UNWRITABLE 4" if want is None else f"OK {_hex(want).hex()}",), ("ERR",)]
        for ask, (said, *_) in zip(asks[-2:], wants[-2:]):
            assert oracles(old["N"], ask[3], ask[1], later=True)[0] == said.replace(" 4", ""), ask
    if _CC is not None:
        _agree(old, asks, wants, level="-O0")


def test_an_encoder_of_c_takes_only_what_a_later_version_can_have_added():
    """What a caller puts in the struct: an alternative of this version, or one of another syntax, is `P_E_VALUE`, and
    so are octets that are none of it, and one that a decoder would take for what can be in its place."""
    types, own = _choices("CNMUWDVPQR"), {rule: name for rule, (name, _at) in _SYNTAXES.items()}
    five, tlv, most = b"\1\5", _hex("820105"), (1 << 32) - 1

    def each(rule: str, octets: str) -> dict:
        return dict.fromkeys(_ALTERNATIVE[rule], _hex(octets).hex())

    rows = [  # (root, the value, the rules that write it, and as what)
        ("C", (Later(own["uper"], 0), five), {}),  # `b` has the index 0
        ("C", (Later(own["uper"], 1), five), each("uper", "81 02 0105")),
        ("C", (Later(own["buper"], 1), five), each("buper", "81 02 0105")),
        ("C", (Later(own["aper"], 1), five), each("aper", "81 02 0105")),
        ("C", (Later(own["baper"], 1), five), each("baper", "81 02 0105")),
        ("N", (Later(own["uper"], 0), five), each("uper", "80 02 0105")),
        ("M", (Later(own["aper"], 69), five), {}),
        ("M", (Later(own["aper"], 70), five), each("aper", "c0 01 46 02 0105")),
        ("C", (Later(own["aper"], (1 << 64) - 1), five), each("aper", "c0 08 ffffffffffffffff 02 0105")),
        ("C", (Later(own["uper"], 1), b""), {}),  # X.691 11.1.4
        ("C", (Later(own["coer"], _tag(1)), five), {}),
        ("C", (Later(own["coer"], _tag(0)), five), {}),
        ("C", (Later(own["coer"], _tag(2)), five), {"coer": "82020105"}),
        ("C", (Later(own["coer"], _tag(2)), b""), {"coer": "8200"}),
        ("C", (Later(own["coer"], _tag(1, TagClass.PRIVATE)), five), {"coer": "c1020105"}),
        ("C", (Later(own["coer"], _tag(62)), five), {"coer": "be020105"}),
        ("C", (Later(own["coer"], _tag(63)), five), {"coer": "bf3f020105"}),
        ("C", (Later(own["coer"], _tag(128)), five), {"coer": "bf8100020105"}),
        ("C", (Later(own["coer"], _tag(most, TagClass.APPLICATION)), five), {"coer": "7f8fffffff7f020105"}),
        ("U", (Later(own["coer"], _tag(1)), five), {}),  # which is of a `u`
        ("U", (Later(own["der!"], _tag(1)), _hex("8101ff")), {}),
        ("U", (Later(own["coer"], _tag(4)), five), {"coer": "84020105"}),
        ("W", (Later(own["coer"], _tag(1000)), five), {}),
        ("W", (Later(own["coer"], _tag(1001)), five), {"coer": "bf8769020105"}),
        ("C", (Later(own["der!"], _tag(2)), tlv), {"der": "820105"}),
        ("C", (Later(own["der"], _tag(2)), tlv), {"der": "820105"}),
        ("C", (Later(own["der!"], _tag(4)), tlv), {}),  # whose octets are of another
        ("C", (Later(own["coer"], _tag(2)), tlv), {"coer": "8203820105"}),  # which are DER's all the same
        ("C", (Later(own["aper"], 1 << 63 | 2), tlv), each("aper", "c0 08 8000000000000002 03 820105")),
        ("C", (Later(own["der!"], _tag(2, TagClass.PRIVATE)), tlv), {}),
        ("C", (Later(own["der!"], _tag(1)), _hex("8101ff")), {}),
        ("C", (Later(own["der!"], _tag(2)), tlv + tlv), {}),
        ("C", (Later(own["der!"], _tag(2)), tlv[:2]), {}),
        ("C", (Later(own["der!"], _tag(2)), b""), {}),
        ("C", (Later(own["der"], _tag(2)), _hex("a28002010500 00")), {}),
        ("D", ("c", (Later(own["coer"], _tag(3)), five)), {}),  # `n` has the tag [3]
        ("D", ("c", (Later(own["coer"], _tag(2)), five)), {"coer": "8282020105"}),  # X.696 20.1 NOTE 3
        ("D", ("c", (Later(own["coer"], _tag(3, TagClass.PRIVATE)), five)), {"coer": "c3c3020105"}),
        ("D", ("c", (Later(own["coer"], _tag(131)), five)), {"coer": "bf8103bf8103020105"}),
        ("V", ("c", (Later(own["coer"], _tag(200)), five)), {}),
        ("V", ("c", (Later(own["coer"], _tag(201)), five)), {"coer": "bf8149bf8149020105"}),
        ("V", ("c", (Later(own["der!"], _tag(200)), _hex("9f8148 0105"))), {}),
        ("V", ("c", (Later(own["der!"], _tag(201)), _hex("9f8149 0105"))), {"der": "9f81490105"}),
        ("D", ("c", (Later(own["der!"], _tag(3)), _hex("830105"))), {}),
        ("D", ("c", (Later(own["der!"], _tag(2)), tlv)), {"der": "820105"}),
        ("P", {"c": (Later(own["der!"], _tag(3)), _hex("830105")), "j": 1}, {}),
        ("P", {"c": (Later(own["der!"], _tag(2)), tlv), "j": 1}, {"der": "3006820105830101"}),
        ("Q", {"c": (Later(own["der!"], _tag(3)), _hex("830105")), "j": 1}, {"der": "3006830105830101"}),
        ("R", {"c": (Later(own["der!"], _tag(3)), _hex("830105")), "j": 1}, {}),
        ("R", {"c": (Later(own["der!"], _tag(2)), tlv), "j": 1}, {"der": "3106820105830101"}),
        ("R", {"c": (Later(own["der!"], _tag(4)), _hex("840105")), "j": 1}, {"der": "3106830101840105"}),  # 10.3
        ("P", {"c": (Later(own["coer"], _tag(3)), five), "j": 1}, {"coer": "80830201050101"}),  # which has no tags
        ("P", {"c": (Later(own["uper"], 1), five), "j": 1}, each("uper", "c081008280 8080")),
    ]  # fmt: skip
    writings = (*_RULES, *WRITES)
    for root, value, wants in rows:
        for rule in writings:
            try:
                got = tool.encode(types[root], value, rule).hex()
            except Asn1Error:
                got = None
            assert got == wants.get(rule), (root, value, rule, got)
    # What no constant has: octets that are nowhere, a tag past what a decoder reads, and a syntax that there is not.
    two = '(const uint8_t *)"\\1\\5", 2u'
    given = (
        ("1u, {NULL, 2u}, T_SYNTAX_UPER", {}),
        ("UINT64_C(0x8000000000000002), {NULL, 2u}, T_SYNTAX_COER", {}),
        ("UINT64_C(0x8000000000000002), {NULL, 0u}, T_SYNTAX_COER", {"coer": "8200"}),
        ("UINT64_C(0x8000000000000002), {NULL, 3u}, T_SYNTAX_DER", {}),
        (f"UINT64_C(0x80000000FFFFFFFF), {{{two}}}, T_SYNTAX_COER", {"coer": "bf8fffffff7f020105"}),
        (f"UINT64_C(0x8000000100000000), {{{two}}}, T_SYNTAX_COER", {}),
        (f"1u, {{{two}}}, 0u", {}),
        (f"1u, {{{two}}}, 8u", {}),
        (f"1u, {{{two}}}, T_SYNTAX_UPER", each("uper", "81 02 0105")),
    )
    rows += [
        ("C", Given(f"{{.tag = T_C_later_, .u.later_ = {{{init}}}}}"), wants)
        for init, wants in given
    ]
    if _CC is None:
        return
    values = [(root, value) for root, value, _wants in rows]
    codecs = Codecs(
        types, list(types), _RULES, values, basic=True, later=True, level="-O0", **_how()
    )
    asks = [("enc", rule, at) for at in range(len(rows)) for rule in writings]
    for (_enc, rule, at), got in zip(asks, codecs.ask(asks), strict=True):
        want = rows[at][2].get(rule)
        assert got == ("ERR 4" if want is None else f"OK {want}"), (rule, *rows[at], got)


def test_an_alternative_is_sent_on_in_the_room_that_its_octets_take():
    """Every encoder that sends one on answers `P_E_SPACE` to each room that is too small, wherever that ends: in what
    tells the alternative, in the length or in the octets. It writes nothing past it, and all where it is enough."""
    types, asks = _choices("CDPQ"), []
    for n in (1, 2, 127, 128, 300):
        has = bytes(i * 7 & 255 for i in range(n))
        held = " ".join(f"{octet:08b}" for octet in _in_pieces(has))
        for reading, (_index, bits) in itertools.product(_SYNTAX, _INDICES[:5]):
            octets = in_octets(f"{bits} | {held}", reading in ("aper", "baper"))
            asks.append((reading, "C", octets))
        for tag in ("82", "be", "bf 3f", "bf 81 00", "7f 8f ff ff ff 7f"):
            octets = _hex(tag) + _definite(has)
            asks += [
                ("coer", "C", octets),
                ("coer", "D", _hex(tag) + octets),
                ("coer", "Q", octets + b"\1\1"),
            ]
        for tag in ("82", "9f 81 00"):
            octets, last = _hex(tag) + _definite(has), _hex("83 01 01")
            asks += [("der", "C", octets), ("der", "P", b"\x30" + _definite(octets + last))]
    asks = [("room", *ask, writing) for ask in asks for writing in _ALTERNATIVE[ask[0]]]
    if _CC is not None:
        _agree(types, asks, [(f"OK {octets.hex()}",) for _room, _rule, _root, octets, _to in asks])


def test_a_tag_of_a_later_version_is_c_s_too_the_one_choices_that_may_have_more():
    """X.680 52.7 by the oracle's rows: what a tag that this version does not name begins, beside the other components
    of a SEQUENCE or SET and the alternatives of a CHOICE; and what is sent on of it."""
    types, asks, wants, passed = {}, [], [], set()
    for at, (_clause, body, contents, has) in enumerate(_PLACES):
        types[f"T{at}"] = kind = _tagged_types(f"T ::= {body}", "IMPLICIT TAGS")["T"]
        octets = _contents(body, _hex(contents))
        for reading in ("der", "der!"):
            asks.append(("dec", reading, f"T{at}", octets))
            wants.append(oracles(kind, octets, reading, later=True))
            if has is None:
                assert wants[-1] == ("ERR",), (body, contents, wants[-1])
            elif (
                wants[-1][0] != f"OK {octets.hex()}"
            ):  # behind it was what a version added to the SEQUENCE
                assert wants[-1][0] == "ERR 5" or reading == "der", (body, contents, wants[-1])
                passed.add(at)
    assert len(passed) == 4, passed
    if _CC is not None:
        _agree(types, asks, wants, rules=("der",))


def test_c_sends_on_what_a_later_version_sends():
    """The oracle's rows of octets by hand, of each rule: what an earlier version has of them, and the same again."""
    for rows, tags in ((_SENT, "AUTOMATIC TAGS"), (_TAGGED, "IMPLICIT TAGS")):
        types, asks, wants = {}, [], []
        for at, row in enumerate(rows):
            types[f"T{at}"] = _tagged_types(f"T ::= {row[0].replace('+', '')}", tags)["T"]
            for reading in _SYNTAXES:
                made = _octets(row, _own(reading))
                if made is not None:
                    asks.append(("dec", reading, f"T{at}", made[0]))
                    wants.append((f"OK {made[0].hex()}",))
        assert len(asks) >= 7 * len(rows) - 4
        if _CC is not None:
            _agree(types, asks, wants)


def test_two_alternatives_are_one_where_their_key_and_octets_and_variant_are():
    """Equality, as `same_value` has it: what the canonical decoder of a variant read is what its basic one read, and
    DER's what BER's did; and no two others are one, whichever of the three tells them apart."""
    types, asks, wants = _choices("C"), [], []
    v, last = "v->u.later_", "v->u.later_.o.n, v->u.later_.syntax"
    held = {  # the same at another place, and others: by the key, by an octet and by the number of them
        "same": f'{v}.key, {{(const uint8_t *)&"\\x82\\1\\5"[3u - {v}.o.n], {v}.o.n}}',
        "key": f"{v}.key + 1u, {{{v}.o.p, {v}.o.n}}",
        "octet": f'{v}.key, {{(const uint8_t *)&"\\x82\\1\\6"[3u - {v}.o.n], {v}.o.n}}',
        "fewer": f"{v}.key, {{{v}.o.p, {v}.o.n - 1u}}",
    }
    terms = [
        f"((unsigned long long)t_eq_C(v, &(const t_C){{.tag = T_C_later_, .u.later_ = {{{init}, {at}u}}}}) << {bit})"
        for bit, (at, init) in enumerate(itertools.product(range(1, 8), held.values()))
    ]
    known = "((unsigned long long)t_eq_C(v, &(const t_C){.tag = T_C_a, .u.a = 5}) << 28)"
    probe = f"(v->tag == T_C_later_ ? {' | '.join(terms)} : 0u) | {known}"
    sent = dict.fromkeys(_SYNTAX, "81 02 0105") | {
        "coer": "82 02 0105",
        "der": "82 0105",
        "der!": "82 0105",
    }
    for reading, octets in sent.items():
        number = _SYNTAXES[reading][1]
        ones = [at for at in range(1, 8) if (at - 1) // 2 == (number - 1) // 2]
        assert len(ones) == 1 + (reading != "coer")
        asks.append(("dec", reading, "C", _hex(octets)))
        wants.append((f"OK {_hex(octets).hex()} {sum(1 << 4 * (at - 1) for at in ones)}",))
    asks.append(("dec", "coer", "C", _hex("80 0105")))
    wants.append((f"OK 800105 {1 << 28}",))
    if _CC is not None:
        _agree(types, asks, wants, probes={"C": probe}, equality=True)


def test_a_constant_in_c_has_an_alternative_as_the_decoder_of_its_syntax():
    """`ValueWriter`: of a CHOICE that a later version adds to, by a syntax that this compiler has, and by what that
    tells it. Without the option there is none, and no value for it."""
    types = _choices("CD")
    writer = cgen.ValueWriter(cgen.CModel(types, list(types), "t_", later=True), "uper")
    plain = cgen.ValueWriter(cgen.CModel(types, list(types), "t_"), "uper")
    uper, coer, der = (_SYNTAXES[rule][0] for rule in ("uper", "coer", "der!"))
    known = writer.define("v", "C", (Later(coer, _tag(2)), b"\1\5")).splitlines()[-1]
    assert (
        ".tag = 2u, .u.later_ = {UINT64_C(0x8000000000000002), " in known and "2u}, 7u}" in known
    ), known
    for one, root, value in (
        (plain, "C", (Later(coer, _tag(2)), b"\1\5")),
        (writer, "D", (Later(coer, _tag(2)), b"\1\5")),  # to which no version adds
        (writer, "C", (Later("BASIC-OER", _tag(2)), b"\1\5")),
        (writer, "C", (Later("CANONICAL-XER", "k"), b"<k/>")),
        (writer, "C", (Later(uper, _tag(2)), b"\1\5")),
        (writer, "C", (Later(der, 1), b"\1\5")),
        (writer, "C", (Later(uper, 1 << 64), b"\1\5")),
        (writer, "C", (Later(uper, -1), b"\1\5")),
        (writer, "C", (Later(coer, _tag(1 << 62)), b"\1\5")),
    ):
        try:
            text = one.define("w", root, value)
        except Asn1Error as refusal:
            says = "for which C has no value", "past what C has the bits for"
            assert str(refusal).endswith(says), refusal
        else:
            raise AssertionError((root, value, text))


def test_a_struct_has_room_for_an_alternative_where_a_version_may_add_one():
    """`u.later_` of every CHOICE with an extension marker, with a constant for its tag, whatever the names of its own
    are; and of no other, and of none without the option."""
    types = _types("""Later ::= CHOICE { later NULL, ..., later1 BOOLEAN }
E ::= CHOICE { a NULL, ... }\nF ::= CHOICE { a NULL }\nG ::= CHOICE { a BOOLEAN }""")
    roots = list(types)
    header = cgen.generate(types, roots, prefix="t_", rules=_RULES, later=True).header
    structs = {name: header.split(f"struct t_{name} {{")[1].split("\n};")[0] for name in roots}
    assert [name for name in roots if "t_later later_;" in structs[name]] == ["Later", "E"], structs
    assert "#define T_Later_later_ 2u\n" in header and "#define T_E_later_ 1u\n" in header
    assert header.count("_later_ ") == 2, header
    plain = cgen.generate(types, ["E", "F", "G"], prefix="t_", rules=_RULES)
    assert "later" not in plain.header, plain.header
    asks = [("dec", "coer", "Later", _hex(sent)) for sent in ("80", "8101ff", "8200", "8300")]
    if _CC is not None:
        _agree(types, asks, [("OK 80",), ("OK 8101ff",), ("OK 8200",), ("OK 8300",)])


# --- in a value -----------------------------------------------------------------------------------

_IN = """KIND ::= CLASS {{ &id INTEGER UNIQUE, &T }} WITH SYNTAX {{ ID &id TYPE &T }}
Set KIND ::= {{ {{ ID 1 TYPE E }} | {{ ID 2 TYPE S }}, ... }}
E ::= ENUMERATED {{ a, b, ..., c{0} }}
S ::= ENUMERATED {{ a(-1), b(0), ..., c(2){0} }}
O ::= SEQUENCE {{ id KIND.&id ({{Set}}), v KIND.&T ({{Set}}{{@id}}) }}
T ::= SEQUENCE {{ e E OPTIONAL, d E DEFAULT b, l SEQUENCE OF E, s SET OF S, p CHOICE {{ e [0] E, s S }},
  o O OPTIONAL, ..., x S DEFAULT c, [[ y E OPTIONAL, z SEQUENCE {{ e E }} ]] }}
B ::= SEQUENCE {{ b BIT STRING (CONTAINING E), z BIT STRING (CONTAINING Z) }}
Z ::= SEQUENCE {{ e E, s S OPTIONAL, c CHOICE {{ a NULL, ...{1} }} OPTIONAL }}"""

_AT = """KIND ::= CLASS {{ &id INTEGER UNIQUE, &T }} WITH SYNTAX {{ ID &id TYPE &T }}
Set KIND ::= {{ {{ ID 1 TYPE C }} | {{ ID 2 TYPE L }}, ... }}
C ::= CHOICE {{ a INTEGER, ..., b BOOLEAN{0} }}
L ::= SEQUENCE OF C
R ::= CHOICE {{ a NULL, r SEQUENCE OF R, ...{0} }}
O ::= SEQUENCE {{ id KIND.&id ({{Set}}), v KIND.&T ({{Set}}{{@id}}) }}
T ::= SEQUENCE {{ e C OPTIONAL, d C DEFAULT a:1, l L, s SET OF C, p CHOICE {{ e C, f NULL }}, r R,
  o O OPTIONAL, ..., x C DEFAULT a:2, [[ y C OPTIONAL, z SEQUENCE {{ e C }} ]] }}"""


def _sent_on(old: dict, new: dict, values) -> None:
    """`values` of the later version of `T`, by each rule: the C of the earlier one sends on what it has read as it
    came; and what the open type `o.v` contains is a value there, `v_sel`, that is written anew, but by DER."""
    asks, wants = [], []
    for value in values:
        if "o" in value:
            value["o"]["v"] = Contained(value["o"]["v"])
        for reading in (*_SYNTAX, "coer", "der", "der!"):
            rule = READS.get(reading, (reading,))[0]  # by which C writes what each has read
            octets = tool.encode(new["T"], value, rule)
            asks.append(("dec", reading, "T", octets))
            wants.append((f"OK {octets.hex()} {int('o' in value and rule != 'der')}",))
            assert oracles(old["T"], octets, reading, later=True)[0] == wants[-1][0][:-2], reading
    if _CC is not None:
        _agree(old, asks, wants, probes={"T": "v->has_o && v->o.v_sel != 0u"})


def test_an_item_is_one_wherever_an_enumerated_stands():
    """As a component that may be absent or has a DEFAULT, in a list and in a SET OF, whose order the octets give, as an
    alternative, as an addition and in a version bracket, and as all that an open type contains."""
    old, new = (_types(_IN.format(*more)) for more in (("", ""), (", d, e, f", ", k INTEGER")))
    _sent_on(old, new, [
        {"e": 5, "d": 4, "l": [0, 5, 3, 2], "s": [5, -1, 3, 0], "p": ("e", 3), "o": {"id": 1, "v": 4}},
        {"d": 1, "l": [], "s": [4, 4], "p": ("s", 5), "x": 5, "y": 3, "z": {"e": 5}},
        {"e": 2, "d": 3, "l": [5], "s": [], "p": ("e", 1), "o": {"id": 2, "v": 3}, "x": 2, "z": {"e": 1}},
    ])  # fmt: skip


def test_an_alternative_is_one_wherever_a_choice_stands():
    """In the same places, within itself and in what is in an open type."""
    old, new = (_types(_AT.format(more)) for more in ("", ", k INTEGER, m SEQUENCE { i INTEGER, o OCTET STRING }"))  # fmt: skip
    k, m = ("k", 7), ("m", {"i": 300, "o": b"later"})
    _sent_on(old, new, [
        {"e": k, "d": m, "l": [k, ("a", 1), m, ("b", True)], "s": [m, k, ("a", 5)], "p": ("e", k),
         "r": ("r", [k, ("r", [m, ("a", NULL)]), ("a", NULL)]), "o": {"id": 1, "v": m}},
        {"d": ("a", 1), "l": [], "s": [k, k], "p": ("f", NULL), "r": m, "x": k, "y": m, "z": {"e": k}},
        {"d": k, "l": [m], "s": [], "p": ("e", ("a", 2)), "r": ("a", NULL), "o": {"id": 2, "v": [("a", 3), k, m]},
         "x": ("a", 2), "z": {"e": ("b", False)}},
    ])  # fmt: skip


def test_what_a_bit_string_contains_has_both_encoders_too():
    """X.682 11 under UPER, where that has no padding: `encode_basic_bits` sends on what `decode_basic_bits` read, which
    `encode_bits` does not."""
    old, new = (_types(_IN.format(*more)) for more in (("", ""), (", d, e, f", ", k INTEGER")))
    names = {f"t_uper_{verb}_bits_{root}" for root in "EZ" for verb in ("encode", "encode_basic", "decode", "decode_basic")}  # fmt: skip
    source = cgen.generate(
        old, ["B", "E", "Z"], prefix="t_", rules=["uper"], basic=True, later=True
    )
    assert {name for name in source.entry_points if "_bits_" in name} == names, source.entry_points
    canonical = cgen.generate(old, ["B", "E", "Z"], prefix="t_", rules=["uper"], later=True)
    assert not any("_basic_" in name for name in canonical.entry_points), canonical.entry_points
    asks, wants = [], []
    for root, value, bits in (
        ("E", 5, "1 0 000011"),
        ("Z", {"e": 4, "s": 5}, "1 0 1 0 000010 1 0 000011"),
        ("Z", {"e": 1}, "0 0 0 1"),
        ("Z", {"e": 1, "c": ("k", 5)}, "0 1 0 1 1 0 000000 00000010 00000001 00000101"),
    ):
        whole = bits.replace(" ", "")
        octets = in_octets(bits, False)
        assert tool.encode(new[root], value, "uper") == octets, (root, value)
        given = BitString(octets, -len(whole) % 8)
        for reading in ("uper", "buper"):
            asks.append(("dec bits", reading, root, given))
            wants.append((f"OK {octets.hex()} {len(whole)}",))
    if _CC is None:
        return
    said = Codecs(old, ["B", "E", "Z"], ["uper"], basic=True, later=True, **_how()).ask(asks)
    assert said == [want for (want,) in wants], said


# --- X.680 7.1: random types in two versions ------------------------------------------------------

_SMALL = Budget(depth=2, items=2, length=4, bits=12)
_TYPES = 64 if _THOROUGH else 8
_COPIES = 6 if _THOROUGH else 3


def _automatic(r: random.Random):
    """Two versions of two random types, an earlier one and a later one, with the tags of `AUTOMATIC TAGS`."""
    old, new = (
        compile_module(text, "drawn").module.types for text in versions(r, told=True, every=True)
    )
    return [(old[name], new[name]) for name in "TR"]


def _tagged(r: random.Random):
    """Those of one with tags of its own, whose CHOICEs mostly have none, or none where one breaks a rule of X.680."""
    drawn = _Tagged(r).structure(0)
    old, new = (_legal(drawn(version)) for version in (1, 2))
    return [(old["T"], new["T"])] if old and new else []


def _drawn(want: int, pairs):
    """`want` random types of an earlier version, {root: type}, whose later version has values with something that the
    earlier one does not know; and (root, rule, octets) for some of those and for damaged copies of them. A type that
    C does not have, by a TIME in it, is left out."""
    olds, sent = {}, []
    for seed in itertools.count():
        r = random.Random(seed)
        for at, (old, new) in enumerate(pairs(r)):
            root, values = f"T{seed}x{at}", []
            for _ in range(9):
                with contextlib.suppress(GenerationRefused):
                    value = random_value(new, r, budget=_SMALL, octets=None)
                    if has_later(tool.decode(old, tool.encode(new, value, "uper"), "uper")):
                        values.append(value)
            if not values:
                continue
            try:
                cgen.generate({root: old}, [root], prefix="t_", rules=_RULES, later=True)
            except Asn1Error as refusal:
                assert "is a TIME" in str(refusal), refusal
                continue
            olds[root] = old
            for value, rule in itertools.product(values[:3], _RULES):
                octets = tool.encode(new, value, rule)
                copies = (damaged(octets, r) for _ in range(_COPIES))
                sent += ((root, rule, each) for each in (octets, *copies))
            if len(olds) == want:
                return olds, sent


def _relayed(pairs) -> None:
    olds, sent = _drawn(_TYPES, pairs)
    reads = {rule: [rule, *(r for r, (of, _) in READS.items() if of == rule)] for rule in _RULES}
    asks, wants, seen = [], [], Counter()
    for root, rule, octets in sent:
        for reading, writing in itertools.product(reads[rule], (*_RULES, *WRITES)):
            asks.append(("dec", reading, root, octets, writing))
            wants.append(oracles(olds[root], octets, reading, None, later=True, writing=writing))
            if wants[-1][0].startswith("OK "):
                got = tool.decode(olds[root], octets, _own(reading))
                seen[reading, writing] += has_later(got)
    for reading, sends_on in _ALTERNATIVE.items():
        for writing in (*_RULES, *WRITES):
            least = 2 * _TYPES if reading in _SYNTAX else _TYPES // 4
            assert (seen[reading, writing] > least) == (writing in sends_on), seen
            assert writing in sends_on or not seen[reading, writing], seen
    if _CC is None:
        return
    answers: Counter = Counter()
    for at in range(
        0, len(olds), 16
    ):  # more of them at once take a sanitizing compiler too much memory
        types = {root: olds[root] for root in list(olds)[at : at + 16]}
        held = [(ask, want) for ask, want in zip(asks, wants, strict=True) if ask[2] in types]
        said = _agree(types, [ask for ask, _ in held], [want for _, want in held], level="-O0")
        answers.update(got.split()[0] for got in said)
    assert answers.keys() == {"OK", "ERR", "UNWRITABLE"} and sum(answers.values()) == len(asks)


def test_c_relays_what_the_oracle_relays_of_random_types_in_two_versions():
    """What the later version of a type writes, and damaged copies of it, read by the C of the earlier one and written
    again by every rule: what a syntax sends on, and what is no value of it, are the oracle's."""
    _relayed(_automatic)


def test_c_relays_what_the_oracle_relays_of_random_types_with_their_own_tags():
    """The same where whose a tag is follows from the rules of X.680 that keep the tags of two versions apart."""
    _relayed(_tagged)
