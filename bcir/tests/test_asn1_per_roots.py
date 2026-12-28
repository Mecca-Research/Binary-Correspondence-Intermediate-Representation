"""A constraint with an extension marker by PER: its root, and what is past the root.

One bit in front of a value says whether the value is in the root, and its form follows from that (X.691 13.1, 16.6,
17.3, 20.4, 30.4). The bit is not left to the sender, by BASIC-PER either, so one that says what is not so is no
encoding.
"""

from __future__ import annotations

import os

from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import READS, by_hand, in_octets, sanitized
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_RULES = ("uper", "aper")


def _types(rows) -> tuple[dict, dict]:
    """The types that `rows` begin with, compiled as T0, T1, ...; and their names."""
    names = {text: f"T{at}" for at, text in enumerate(dict.fromkeys(row[0] for row in rows))}
    lines = "\n".join(f"{name} ::= {text}" for text, name in names.items())
    text = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {lines} END"
    return compile_module(text, "t").module.types, names


def _how() -> dict:
    return sanitized() if _THOROUGH and _CC else {"level": "-O0"}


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
