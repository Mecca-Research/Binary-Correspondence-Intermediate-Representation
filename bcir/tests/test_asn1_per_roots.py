"""A constraint with an extension marker by PER: its root, what is past the root, and what no version of the type has.

One bit in front of a value says whether the value is in the root, and its form follows from that (X.691 13.1, 16.6,
17.3, 20.4, 30.4). The bit is not left to the sender, by BASIC-PER either, so one that says what is not so is no
encoding. What a later version adds to the root it takes from the type that the constraint is applied to (X.680 50.7):
the oracle reads a value past that too and leaves it to `admit`, and the generated C, whose types are no wider,
refuses it under every rule.
"""

from __future__ import annotations

import os

from bcir.asn1 import tool
from bcir.asn1.admit import violations
from bcir.asn1.cgen import CModel, ValueWriter
from bcir.asn1.codec import NULL
from bcir.asn1.tags import Asn1Error
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import (
    READS,
    Codecs,
    by_hand,
    compilers,
    held,
    in_octets,
    no_warning,
    sanitized,
)
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_RULES = ("uper", "aper")


def _types(rows, more: str = "") -> tuple[dict, dict]:
    """The types that `rows` begin with, compiled as T0, T1, ...; and their names."""
    names = {text: f"T{at}" for at, text in enumerate(dict.fromkeys(row[0] for row in rows))}
    lines = "\n".join(f"{name} ::= {text}" for text, name in names.items())
    text = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {more} {lines} END"
    return compile_module(text, "t").module.types, names


def _how() -> dict:
    return sanitized() if _THOROUGH and _CC else {"level": "-O0"}


def _bits(n: int) -> BitString:
    return BitString((((1 << n) - 1) << (-n % 8)).to_bytes(-(-n // 8), "big"), -n % 8)


def _each(fields: list[str]) -> dict:
    """The octets that one or two texts of fields are, the second the ALIGNED variant's."""
    return {rule: in_octets(of, rule == "aper") for rule, of in zip(_RULES, fields * 2)}


# --- the bit in front ---------------------------------------------------------------------------

#: "KLM" in seven bits a character, and in eight.
_KLM = "1001011 1001100 1001101", "01001011 01001100 01001101"
#: A type, a value, and its fields: a `|` is where ALIGNED PER goes on at the start of an octet, and a second text is
#: ALIGNED PER's where the fields are of another width there.
_IN_FRONT = (
    ("INTEGER (0..7, ...)", 7, "0 111"),
    ("INTEGER (0..7, ...)", 8, "1 | 00000001 00001000"),
    ("INTEGER (5..MAX, ...)", 5, "0 | 00000001 00000000"),
    ("INTEGER (5..MAX, ...)", 4, "1 | 00000001 00000100"),
    # A root without a least number gives its field no width (13.2.4), and has a greatest one all the same.
    ("INTEGER (MIN..255, ...)", -1, "0 | 00000001 11111111"),
    ("INTEGER (MIN..255, ...)", 255, "0 | 00000010 00000000 11111111"),
    ("INTEGER (MIN..255, ...)", 256, "1 | 00000010 00000001 00000000"),
    ("INTEGER (MIN..-1, ...)", 0, "1 | 00000001 00000000"),
    ("INTEGER (MIN..-9 | 3, ...)", 4, "1 | 00000001 00000100"),
    ("INTEGER (MIN..255) (MIN..3, ...)", 4, "1 | 00000001 00000100"),
    ("OCTET STRING (SIZE (2, ...))", b"KL", "0 01001011 01001100"),
    ("OCTET STRING (SIZE (2, ...))", b"K", "1 | 00000001 01001011"),
    ("BIT STRING (SIZE (4, ...))", BitString(b"\xa0", 4), "0 1010"),
    ("BIT STRING (SIZE (4, ...))", BitString(b"\xa0", 5), "1 | 00000011 101"),
    ("IA5String (SIZE (1..4, ...))", "KLM", f"0 10 {_KLM[0]}", f"0 10 | {_KLM[1]}"),
    ("IA5String (SIZE (1..2, ...))", "KLM", f"1 00000011 {_KLM[0]}", f"1 | 00000011 {_KLM[1]}"),
    ("SEQUENCE (SIZE (1..2, ...)) OF BOOLEAN", [True] * 2, "0 1 11"),
    ("SEQUENCE (SIZE (1..2, ...)) OF BOOLEAN", [True] * 3, "1 | 00000011 111"),
    ("SEQUENCE (SIZE (1..3, ...)) OF BOOLEAN", [True] * 3, "0 10 111"),
    ("OCTET STRING (SIZE (1..3, ...))", b"KLM", f"0 10 | {_KLM[1]}"),
    ("NumericString (SIZE (1..3, ...))", "012", "0 10 0001 0010 0011"),
)  # fmt: skip
#: Fields of the same types with a bit in front that says what is not so.
_NOT_SO = (
    ("INTEGER (0..7, ...)", "1 | 00000001 00000101"),
    ("INTEGER (5..MAX, ...)", "1 | 00000001 00000101"),
    ("INTEGER (MIN..255, ...)", "1 | 00000010 00000000 11111111"),
    ("INTEGER (MIN..255, ...)", "0 | 00000010 00000001 00000000"),
    ("INTEGER (MIN..-1, ...)", "0 | 00000001 00000000"),
    ("INTEGER (MIN..-9 | 3, ...)", "0 | 00000001 00000100"),
    ("INTEGER (MIN..255) (MIN..3, ...)", "0 | 00000001 00000100"),
    ("OCTET STRING (SIZE (2, ...))", "1 | 00000010 01001011 01001100"),
    ("BIT STRING (SIZE (4, ...))", "1 | 00000100 1010"),
    ("IA5String (SIZE (1..4, ...))", f"1 00000011 {_KLM[0]}", f"1 | 00000011 {_KLM[1]}"),
    ("SEQUENCE (SIZE (1..2, ...)) OF BOOLEAN", "1 | 00000010 11"),
    # the field of a length that has room for one more
    ("SEQUENCE (SIZE (1..3, ...)) OF BOOLEAN", "0 11 1111"),
    ("OCTET STRING (SIZE (1..3, ...))", f"0 11 | {_KLM[1]} 01001110"),
    ("NumericString (SIZE (1..3, ...))", "0 11 0001 0010 0011 0100"),
)  # fmt: skip


def test_the_bit_in_front_of_a_value_says_what_is_so():
    """X.691 13.1, 16.6, 17.3, 20.4 and 30.4, in both variants and by the readers of BASIC-PER too."""
    types, names = _types(_IN_FRONT)
    rows = [(names[text], value, _each(fields)) for text, value, *fields in _IN_FRONT]
    refused = [
        (names[text], reads, of)
        for text, *fields in _NOT_SO
        for rule, of in _each(fields).items()
        for reads in (rule, *(name for name, (of_rule, _) in READS.items() if of_rule == rule))
    ]
    assert len(refused) == 4 * len(_NOT_SO)
    by_hand(types, rows, refused=refused, **_how())


def test_the_bit_in_front_is_so_of_a_root_past_64k_too():
    """Such a root has the length of a string without a SIZE (11.9.3.8), so the bit is all that differs between the
    encodings of a value in the root and of one past it."""
    size = "(SIZE (3..70000, ...))"
    values_of = {
        f"SEQUENCE {size} OF BOOLEAN": lambda n: [at % 3 == 0 for at in range(n)],
        f"OCTET STRING {size}": lambda n: (b"KLMNO" * n)[:n],
        f"BIT STRING {size}": _bits,
        f"IA5String {size}": lambda n: ("klmno" * n)[:n],
    }
    types, names = _types([(text,) for text in values_of])
    rows, refused = [], []
    for text, value_of in values_of.items():
        for n in (2, 3, 70_000, 70_001):
            value, each = value_of(n), {}
            for rule in _RULES:
                each[rule] = tool.encode(types[names[text]], value, rule)
                assert each[rule][0] >> 7 == (not 3 <= n <= 70_000), (text, n, rule)
                refused.append((names[text], rule, bytes([each[rule][0] ^ 0x80]) + each[rule][1:]))
            rows.append((names[text], value, each))
    by_hand(types, rows, refused=refused, **_how())


# --- what no version of the type has ------------------------------------------------------------


_LISTS = """
Truths ::= SEQUENCE (SIZE (2..9)) OF BOOLEAN       Threes ::= SEQUENCE (SIZE (2..9)) OF INTEGER (3)
Sorted ::= SET (SIZE (2..9)) OF INTEGER (0..7)     Nulls ::= SEQUENCE (SIZE (2..9)) OF NULL
Many ::= SEQUENCE (SIZE (2..40000)) OF BOOLEAN     ManyNulls ::= SEQUENCE (SIZE (2..40000)) OF NULL
"""
_SIZES = "(SIZE (2..9)) (SIZE (4..5, ...))"
#: A type whose last constraint has a marker; whether what follows are numbers, or sizes of the values that a function
#: makes; those that some version of the type may have, in the root and past it; and those that none has.
_LATER = (
    ("INTEGER (0..255) (3, ...)", None, (3, 0, 255), (-1, 256, 300)),
    ("INTEGER (0..200) (3, ...)", None, (3, 0, 200), (201, 255, 256, 257)),
    ("INTEGER (5..MAX) (7, ...)", None, (7, 5, (1 << 63) - 1), (4, -1)),
    ("INTEGER (-128..127) (-1, ...)", None, (-1, -128, 127), (-129, 128)),
    ("INTEGER (MIN..255) (3, ...)", None, (3, -(1 << 63), 255), (256,)),
    ("INTEGER (0..200) (MIN..9, ...) (3, ...)", None, (3, 9), (-1, 10)),
    ("INTEGER (MIN..255)", None, (255, -1), (256,)),  # whose field has no width, and no bit in front
    # one size, whose type in C has no room for another
    ("OCTET STRING (SIZE (2)) (SIZE (2, ...))", lambda n: b"K" * n, (2,), (1, 3)),
    ("OCTET STRING (SIZE (0)) (SIZE (0, ...))", lambda n: b"K" * n, (0,), (1,)),
    ("OCTET STRING (SIZE (3) ^ SIZE (1..3, ...))", lambda n: b"K" * n, (3,), (2, 4)),
    (f"OCTET STRING {_SIZES}", lambda n: b"K" * n, (4, 2, 9), (0, 1, 10)),
    ("OCTET STRING (SIZE (2..9) ^ SIZE (4..5, ...))", lambda n: b"K" * n, (5, 2, 9), (1, 10)),
    ("OCTET STRING (SIZE (0..70000)) (SIZE (4, ...))", lambda n: b"K" * n, (4, 0, 70_000), (70_001,)),
    (f"BIT STRING {_SIZES}", _bits, (4, 2, 9), (0, 1, 10)),
    (f"BIT STRING {{ a(0), b(1) }} {_SIZES}", _bits, (4, 9), (10, 17)),
    (f"IA5String {_SIZES}", lambda n: "K" * n, (4, 2, 9), (0, 1, 10)),
    (f"BMPString {_SIZES}", lambda n: "K" * n, (4, 2, 9), (0, 1, 10)),
    # a length that says octets, and characters that no rule but PER sees, of the first type alone
    (f"UTF8String {_SIZES}", lambda n: "\u20ac" * n, (4, 2, 9), (0, 1, 10)),
    (f"TeletexString {_SIZES}", lambda n: "\u00e9" * n, (4, 2, 9), (0, 1, 10)),
    ('IA5String (FROM ("b".."d")) (FROM ("b", ...))', chr, (0x62, 0x64), (0x61, 0x65)),
    ('UTF8String (FROM ("\u00e8".."\u00ea")) (FROM ("\u00e8", ...))', chr, (0xE8, 0xEA), (0xE7, 0xEB)),
    ("IA5String (SIZE (0..40000)) (SIZE (4, ...))", lambda n: "K" * n, (4, 40_000), (40_001,)),
    ("Truths (SIZE (4..5, ...))", lambda n: [True] * n, (4, 2, 9), (0, 1, 10)),
    ("Threes (SIZE (4..5, ...))", lambda n: [3] * n, (4, 2, 9), (0, 1, 10)),
    ("Sorted (SIZE (4..5, ...))", lambda n: [3] * n, (4, 2, 9), (0, 1, 10)),
    ("Nulls (SIZE (4..5, ...))", lambda n: [NULL] * n, (4, 2, 9), (0, 1, 10)),
    # in fragments, whose last length says how many there are
    ("Many (SIZE (4..5, ...))", lambda n: [True] * n, (4, 40_000), (1, 40_001, 49_152)),
    ("ManyNulls (SIZE (4..5, ...))", lambda n: [NULL] * n, (4, 40_000), (1, 40_001, 49_152)),
)  # fmt: skip


def test_the_c_has_no_value_for_what_no_version_of_a_type_has():
    """Under every rule. The oracle writes and reads such a value where the rule has octets for it, and `admit` objects
    to it; the C does neither, whether or not its type has room, and whether or not the octets show it."""
    types, names = _types(_LATER, _LISTS)
    writer = ValueWriter(CModel(types, list(names.values()), "t_"), "uper")
    values, asks, wants = [], [], []
    for text, make, some, none in _LATER:
        root = names[text]
        for n in some + none:
            value = n if make is None else make(n)
            assert n in some or violations(types[root], value), (text, n)
            try:
                writer.define(f"v{len(values)}", root, value)
                in_c = True
            except Asn1Error:  # another size than the only one, or a number past the C type
                in_c = False
                assert n in none, (text, n)
            values += [(root, value)] if in_c else []
            for rule in (*_RULES, "der", "coer"):
                try:
                    octets = tool.encode(types[root], value, rule)
                except Asn1Error:  # no octets of COER, or no place in PER's alphabet
                    assert n in none and (rule == "coer" or "FROM" in text), (text, n, rule)
                    octets = None
                if in_c:
                    asks.append(("enc", rule, len(values) - 1))
                    wants.append(f"OK {octets.hex()}" if n in some else "ERR 4")
                if octets is not None:
                    back = value if rule == "coer" else tool.decode(types[root], octets, rule)
                    assert back == value, (text, n, rule)
                    asks.append(("dec", rule, root, octets))
                    wants.append(f"OK {octets.hex()}" if n in some else "ERR 3")
    assert wants.count("ERR 3") > 100 and wants.count("ERR 4") > 100, (
        wants.count("ERR 3"),
        wants.count("ERR 4"),
    )
    if _CC is None:
        return
    codecs = Codecs(types, list(names.values()), (*_RULES, "coer", "der"), values, **_how())
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        at = str(types[ask[2] if ask[0] == "dec" else values[ask[2]][0]])[:200]
        assert got == want, (*ask[:2], at, str(ask[-1])[:60], "C", got[:80], "and not", want[:80])


def test_no_compiler_warns_of_a_number_that_is_held_to_its_type():
    """A `uint8_t` is neither below 0 nor above 255. Of a comparison with either gcc says that it is always false,
    where Clang says nothing, and every warning is an error."""
    types, names = _types(_LATER, _LISTS)
    for cc in compilers():
        with no_warning():
            Codecs(
                types,
                list(names.values()),
                (*_RULES, "coer", "der"),
                basic=True,
                cc=cc,
                level="-O0",
            )


def test_a_number_past_the_root_is_carried_in_64_bits():
    """The generated C has an unsigned number for `INTEGER (0..MAX) (3, ...)`, and PER's form for one past the root is a
    signed one: what is past 2^63 - 1 is a limit of this codec, and no other number."""
    types, names = _types(
        [("INTEGER (0..MAX) (3, ...)",), ("INTEGER (0..18446744073709551615) (3, ...)",)]
    )
    values = [(root, n) for root in names.values() for n in ((1 << 63) - 1, 1 << 63, (1 << 64) - 1)]
    asks, wants = [], []
    for rule in _RULES:
        for at, (root, n) in enumerate(values):
            octets = tool.encode(types[root], n, rule)
            asks += [("enc", rule, at), ("dec", rule, root, octets)]
            wants += [f"OK {octets.hex()}" if n < 1 << 63 else "ERR 5"] * 2
    if _CC is not None:
        assert Codecs(types, list(names.values()), _RULES, values, **_how()).ask(asks) == wants


def test_a_typed_array_takes_no_more_than_a_version_of_the_type_may_have():
    """The same of the decoder that reads a list into the caller's own array, one length after another."""
    text = "Octets (SIZE (4..5, ...))"
    types, names = _types([(text,)], "Octets ::= SEQUENCE (SIZE (2..40000)) OF INTEGER (0..255)")
    root, asks, wants = names[text], [], []
    for n in (2, 4, 9, 16_384, 40_000, 1, 40_001, 49_152):
        for rule in (*_RULES, "coer"):
            asks.append(("into", rule, root, tool.encode(types[root], [7] * n, rule)))
            wants.append(f"OK {n} {7 * n}" if 2 <= n <= 40_000 else "ERR 3")
    if _CC is not None:
        codecs = Codecs(types, [root], (*_RULES, "coer"), sinks={root: "uint8_t"}, **_how())
        assert codecs.ask(asks) == wants


# --- a root without a value ---------------------------------------------------------------------

#: Constraints that no value of a root is left by.
_ROOTLESS = """
Number ::= INTEGER (3 ^ 4, ..., 3)                 Octets ::= OCTET STRING (SIZE (3 ^ 4, ..., 3))
Bits ::= BIT STRING (SIZE (3 ^ 4, ...))            Named ::= BIT STRING { a(0), b(5) } (SIZE (3 ^ 4, ...))
Text ::= IA5String (SIZE (3 ^ 4, ...))             List ::= SEQUENCE (SIZE (3 ^ 4, ..., 3)) OF BOOLEAN
Set ::= SET (SIZE (3 ^ 4, ...)) OF INTEGER (0..5)  Nulls ::= SEQUENCE (SIZE (3 ^ 4, ...)) OF NULL
Fixed ::= OCTET STRING (SIZE (2)) (SIZE (2 ^ 3, ...))
In ::= SEQUENCE { a BOOLEAN, n Number, f Octets, l List, t Text }
"""


def test_a_root_without_a_value_has_the_bit_in_front_of_every_value():
    """No value is in such a root, so the bit in front is 1 with each, and a 0 there begins no encoding."""
    rows = (
        ("Number", 3, "1 | 00000001 00000011"),
        ("Octets", b"KLM", f"1 | 00000011 {_KLM[1]}"),
        ("Fixed", b"KL", "1 | 00000010 01001011 01001100"),
        ("Bits", BitString(b"\xa0", 5), "1 | 00000011 101"),
        ("Named", BitString(b"\x84", 2), "1 | 00000110 100001"),
        ("Text", "KLM", f"1 00000011 {_KLM[0]}", f"1 | 00000011 {_KLM[1]}"),
        ("List", [True] * 3, "1 | 00000011 111"),
        ("Set", [1, 5], "1 | 00000010 001 101"),
        ("Nulls", [NULL] * 2, "1 | 00000010"),
    )
    module = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {_ROOTLESS} END"
    types, refused = compile_module(module, "t").module.types, []
    for root, _, *fields in rows:
        for ends in (
            "",
            " 0",
            " 00000000",
            " 00000001",
        ):  # a 0 in front, and each form of nothing behind it
            for each in (_each(["0" + of[1:] for of in fields]), _each(["0" + ends])):
                refused += [(root, rule, octets) for rule, octets in each.items()]
    given = [(root, value, _each(fields)) for root, value, *fields in rows]
    by_hand(types, given, refused=dict.fromkeys(refused), **_how())
    values = {root: [value] for root, value, *_ in rows if root != "Fixed"}
    values["In"] = [{"a": True, "n": -5, "f": b"KL", "l": [], "t": ""}]
    values["List"] += [[], [True, False] * 10_000]
    values["Named"] += [BitString(b"\x84\x00", 0)]  # the 0 bits at the end are no part of the value
    held_types = {root: types[root] for root in values}
    seen = held(held_types, _RULES, values, copies=40 if _THOROUGH else 8, **_how())
    assert all(seen[rule, "OK"] > 12 and seen[rule, "ERR"] > 40 for rule in _RULES), seen


def test_no_compiler_warns_of_a_root_without_a_value():
    """Between the ends of such a root nothing lies, so a comparison with both is true, or false, of every value:
    Clang says so, and every warning is an error."""
    types = compile_module(
        f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {_ROOTLESS} END", "t"
    ).module.types
    for cc in compilers():
        with no_warning():
            Codecs(types, list(types), (*_RULES, "coer", "der"), basic=True, cc=cc)
