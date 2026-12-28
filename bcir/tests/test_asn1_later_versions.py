"""What a later version of a type adds to a CHOICE or an ENUMERATED, as a system of an earlier version has it.

X.680 (02/2021) 6 lets no decoder signal an error at an alternative or an item that its version of the type does not
name, and lets a system send it on, in the transfer syntax that it came in. In a value it is a `schema.Later`: what
tells it in the encoding, and of an alternative the octets that it came in. So of three systems, of which the first
and the last know a version that the one between them does not, the last has every such part as the first sent it
(7.1).

The octets below are worked by hand from X.690, X.691 and X.696 (02/2021). Two other implementations were given the
same types in the earlier version, and have of each row what BCIR has: Erlang/OTP 25's asn1 application by BER and by
both variants of PER, and pycrate 0.8.1 by OER and by PER, and by BER where the unknown one is not between other
components, which its reader fails at. Neither reads the row whose CHOICE is an untagged alternative of another one,
and neither has BER's rule for an untagged one that is OPTIONAL, in a SET or in a CHOICE: there the clauses alone
speak.
"""

from __future__ import annotations

import os
import random
from collections import Counter
from functools import partial

from bcir.asn1 import tool
from bcir.asn1.admit import canonical, same_value, violations
from bcir.asn1.codec import NULL, Strictness
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.schema import (
    RESOLVED_SUFFIX,
    Choice,
    Component,
    Contained,
    Later,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    as_contained,
    flat_components,
    resolve,
)
from bcir.asn1.tags import Asn1Error, Tag, TagClass
from bcir.asn1.tlv import decode_one
from bcir.frontends.asn1 import Asn1SemanticError, compile_module
from bcir.tests.asn1_c_codecs import Codecs, has_later, held, in_octets
from bcir.tests.asn1_random_schemas import known, versions
from bcir.tests.test_asn1_canonical_bytes import _calls
from bcir.toolchain import host_c_compiler

#: Each rule that a value is read by, and what it is called where a value has it.
_RULES = ("der", "ber", "coer", "boer", "uper", "aper", "buper", "baper")
SYNTAX = {rule: tool.carrier(rule).name for rule in _RULES}
#: The canonical rule that has the octets of each other one's writer.
OWN = {"ber": "der", "boer": "coer", "buper": "uper", "baper": "aper"}


def _types(body: str, tags: str = "AUTOMATIC TAGS") -> dict:
    return compile_module(f"M DEFINITIONS {tags} ::= BEGIN\n{body}\nEND", "later").module.types


def _both(body: str, more: str, tags: str = "AUTOMATIC TAGS") -> tuple:
    """The type `body` without what a later version adds to it, which is `more`, and with that."""
    return tuple(_types(f"T ::= {body.replace('+', each)}", tags)["T"] for each in ("", more))


def _hex(spaced: str) -> bytes:
    return bytes.fromhex(spaced)


def _tag(number: int, cls: TagClass = TagClass.CONTEXT, constructed: bool = False) -> Tag:
    return Tag(cls, number, constructed)


def _writes(rule: str) -> str:
    """The rule that writes what `rule` read: BER has no writer but DER."""
    return "der" if rule == "ber" else rule


def _refused(call, *args) -> str:
    try:
        got = call(*args)
    except (Asn1Error, Asn1SemanticError) as refusal:
        return str(refusal)
    raise AssertionError(f"{args}: accepted, giving {got!r}")


# --- what is sent, what an earlier version has of it, and what it sends on
# ----------------------------------------------

#: What stands in a value for the part that a later version added.
_NEW = object()
#: A type with a `+` where a later version adds something, that, a value of the later version, the value that the
#: earlier one has of it with `_NEW` in it, and what is sent of it by DER, by COER and by PER, there as bits
#: (`in_octets`). With each is what `_NEW` is: its key and its octets, a key alone for an item, or an item's number.
_SENT = (
    # X.690 8.13: the alternative's own encoding. X.696 20.2: its tag, and an open type. X.691 23.5, 23.8: a 1, its
    # number among the additions as a normally small number (11.6), and an open type, which begins at an octet in
    # ALIGNED.
    ("CHOICE { a INTEGER, ...+ }", ", k INTEGER", ("k", 7), _NEW,
     "81 01 07", (_tag(1), "81 01 07"), "81 02 01 07", (_tag(1), "01 07"),
     "1 0 000000 | 00000010 00000001 00000111", (0, "01 07")),
    ("CHOICE { a INTEGER, ...+ }", ", j NULL, [[ k BOOLEAN, l SEQUENCE { x INTEGER, y BOOLEAN } ]]",
     ("l", {"x": 5, "y": True}), _NEW,
     "a3 06 80 01 05 81 01 ff", (_tag(3), "a3 06 80 01 05 81 01 ff"), "83 03 01 05 ff", (_tag(3), "01 05 ff"),
     "1 0 000010 | 00000011 00000001 00000101 10000000", (2, "01 05 80")),
    # A tag number and an index that take the long form, and a NULL, of which the open type of X.696 30 has no octets
    # and that of X.691 11.2 a zero one (11.1.4).
    ("CHOICE { a INTEGER, ...+ }", "".join(f", k{n} NULL" for n in range(65)), ("k64", NULL), _NEW,
     "9f 41 00", (_tag(65), "9f 41 00"), "bf 41 00", (_tag(65), ""),
     "1 1 | 00000001 01000000 | 00000001 00000000", (64, "00")),
    # Behind a BOOLEAN and before one, and within the EXPLICIT tag that AUTOMATIC TAGS gives a CHOICE (X.680 31.2.7).
    ("SEQUENCE { f BOOLEAN, c CHOICE { a INTEGER, ...+ }, g BOOLEAN }", ", k INTEGER",
     {"f": True, "c": ("k", 7), "g": True}, {"f": True, "c": _NEW, "g": True},
     "30 0b 80 01 ff a1 03 81 01 07 82 01 ff", (_tag(1), "81 01 07"), "ff 81 02 01 07 ff", (_tag(1), "01 07"),
     "1 1 0 000000 | 00000010 00000001 00000111 1", (0, "01 07")),
    # An item, which PER numbers among the additions (14.3) and the others send as the number that it stands for.
    ("ENUMERATED { a, ...+ }", ", k", 1, _NEW, "0a 01 01", 1, "01", 1, "1 0 000000", 0),
    ("ENUMERATED { a, b(-200), ...+ }", ", j, k(300)", 300, _NEW, "0a 02 01 2c", 300, "82 01 2c", 300, "1 0 000001", 1),
    ("ENUMERATED { a, ...+ }", "".join(f", k{n}" for n in range(65)), 65, _NEW,
     "0a 01 41", 65, "41", 65, "1 1 | 00000001 01000000", 64),
    ("SEQUENCE OF ENUMERATED { a(5), ...+ }", ", k(9)", [5, 9], [5, _NEW],
     "30 06 0a 01 05 0a 01 09", 9, "01 02 05 09", 9, "00000010 0 1 0 000000", 0),
    # One in one that a later version added is a part of its octets, and no value of its own.
    ("CHOICE { a INTEGER, ...+ }", ", k CHOICE { x BOOLEAN, ..., y ENUMERATED { p, ..., q } }", ("k", ("y", 1)), _NEW,
     "a1 03 81 01 01", (_tag(1), "a1 03 81 01 01"), "81 03 81 01 01", (_tag(1), "81 01 01"),
     "1 0 000000 | 00000011 1 0 000000 | 00000001 1 0 000000", (0, "80 01 80")),
)  # fmt: skip

#: The same with IMPLICIT TAGS, where a tag can be of any class and a CHOICE that is a component has none of its own.
#: The tag of an untagged CHOICE is before its encoding once more in COER (X.696 20.1 NOTE 3), and so is what it
#: holds.
_TAGGED = (
    ("CHOICE { a [0] INTEGER, ...+ }", ", k [APPLICATION 3] BOOLEAN", ("k", True), _NEW,
     "43 01 ff", (_tag(3, TagClass.APPLICATION), "43 01 ff"), "43 01 ff", (_tag(3, TagClass.APPLICATION), "ff"),
     "1 0 000000 | 00000001 10000000", (0, "80")),
    ("CHOICE { a [0] INTEGER, ...+ }", ", k BOOLEAN", ("k", False), _NEW,
     "01 01 00", (_tag(1, TagClass.UNIVERSAL), "01 01 00"), "01 01 00", (_tag(1, TagClass.UNIVERSAL), "00"),
     "1 0 000000 | 00000001 00000000", (0, "00")),
    ("CHOICE { a [0] INTEGER, ...+ }", ", k CHOICE { x [5] INTEGER, y [6] NULL }", ("k", ("x", 3)), _NEW,
     "85 01 03", (_tag(5), "85 01 03"), "85 03 85 01 03", (_tag(5), "85 01 03"),
     None, None),
    ("SEQUENCE { a INTEGER, b CHOICE { c [0] INTEGER, ...+ }, d BOOLEAN }", ", k [1] INTEGER",
     {"a": 1, "b": ("k", 7), "d": True}, {"a": 1, "b": _NEW, "d": True},
     "30 09 02 01 01 81 01 07 01 01 ff", (_tag(1), "81 01 07"), "01 01 81 02 01 07 ff", (_tag(1), "01 07"),
     "00000001 00000001 1 0 000000 | 00000010 00000001 00000111 1", (0, "01 07")),
    # The root of a CHOICE is numbered by tag (X.691 23.2): d, whose is [UNIVERSAL 1], a and then b.
    ("CHOICE { a INTEGER, b CHOICE { c [0] INTEGER, ...+ }, d BOOLEAN }", ", k [1] INTEGER",
     ("b", ("k", 7)), ("b", _NEW),
     "81 01 07", (_tag(1), "81 01 07"), "81 81 02 01 07", (_tag(1), "01 07"),
     "10 1 0 000000 | 00000010 00000001 00000111", (0, "01 07")),
    ("CHOICE { a INTEGER, ..., b [7] CHOICE { c [0] INTEGER, ...+ } }", ", k [1] INTEGER", ("b", ("k", 7)), ("b", _NEW),
     "a7 03 81 01 07", (_tag(1), "81 01 07"), "87 04 81 02 01 07", (_tag(1), "01 07"),
     "1 0 000000 | 00000100 1 0 000000 00000010 00000001 00000111", (0, "01 07")),
    ("SEQUENCE OF CHOICE { c [0] INTEGER, ...+ }", ", k [1] INTEGER", [("c", 1), ("k", 2)], [("c", 1), _NEW],
     "30 06 80 01 01 81 01 02", (_tag(1), "81 01 02"), "01 02 80 01 01 81 02 01 02", (_tag(1), "01 02"),
     "00000010 0 | 00000001 00000001 1 0 000000 | 00000010 00000001 00000010", (0, "01 02")),
)  # fmt: skip


def _told(value, new):
    """`value` with `new` where it has `_NEW`."""
    if value is _NEW:
        return new
    if isinstance(value, dict):
        return {name: _told(part, new) for name, part in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_told(part, new) for part in value)
    return value


def _octets(row, rule: str):
    """What is sent of the `row` by `rule`, and what the earlier version has of it; None of a row that has no such
    octets."""
    *_, has, der, tlv, coer, oer, bits, index = row
    own = OWN.get(rule, rule)
    spaced, unknown = {"der": (der, tlv), "coer": (coer, oer)}.get(own, (bits, index))
    if spaced is None:
        return None
    if isinstance(unknown, tuple):
        unknown = Later(SYNTAX[rule], unknown[0]), _hex(unknown[1])
    elif own in ("uper", "aper"):
        unknown = Later(SYNTAX[rule], unknown)
    octets = in_octets(spaced, own == "aper") if own in ("uper", "aper") else _hex(spaced)
    return octets, _told(has, unknown)


def test_what_a_later_version_added_is_told_and_sent_on_as_it_came():
    """X.680 6 and 7.1, by each rule: the octets that a later version sends, what an earlier one has of them, the same
    octets from that, and what the later one reads there."""
    for rows, tags in ((_SENT, "AUTOMATIC TAGS"), (_TAGGED, "IMPLICIT TAGS")):
        for row in rows:
            body, more, value = row[:3]
            old, new = _both(body, more, tags)
            for rule in SYNTAX:
                if _octets(row, rule) is None:
                    assert rule in ("uper", "aper", "buper", "baper"), (rule, body)
                    continue
                octets, has = _octets(row, rule)
                where = (rule, body, more, octets.hex())
                assert tool.encode(new, value, OWN.get(rule, rule)) == octets, where
                got = tool.decode(old, octets, rule)
                assert got == has, (*where, got, has)
                assert tool.encode(old, got, _writes(rule)) == octets, where
                read = tool.decode(new, octets, rule)
                assert same_value(new, value, read, tool.carrier(rule)), where


#: The rows of `_TAGGED` with an untagged CHOICE beside other components.
_AMONG = ("SEQUENCE { a INTEGER, b CHOICE {", "CHOICE { a INTEGER, b CHOICE {")


def test_the_generated_codec_has_a_status_for_one_and_no_value():
    """`P_E_LIMIT` (5) by each rule, but for an item that the encoding has as a number, which is read and written as
    that. Where an untagged CHOICE is one of other components, DER's C tells it by the tags of its own version alone,
    and what begins with another is malformed to it (3)."""
    for rows, tags in ((_SENT, "AUTOMATIC TAGS"), (_TAGGED, "IMPLICIT TAGS")):
        bodies = [row[0].replace("+", "") for row in rows]
        types = _types("\n".join(f"T{at} ::= {body}" for at, body in enumerate(bodies)), tags)
        asks, wants = [], []
        # DER's codec has a decoder that reads BER, and one that holds what it reads to DER; and OER's is COER's.
        reads = {"ber": "der", "der": "der!", "boer": None}
        for at, (row, body) in enumerate(zip(rows, bodies)):
            for rule in SYNTAX:
                if reads.get(rule, rule) is None or _octets(row, rule) is None:
                    continue
                octets, has = _octets(row, rule)
                asks.append(("dec", reads.get(rule, rule), f"T{at}", octets))
                among = rule in ("der", "ber") and body.startswith(_AMONG)
                refused = "ERR 3" if among else "ERR 5"
                wants.append(refused if has_later(has) else f"OK {octets.hex()}")
        assert "ERR 5" in wants and ("OK 0a0101" if rows is _SENT else "ERR 3") in wants, wants
        if host_c_compiler() is not None:
            said = Codecs(types, list(types), ("der", "coer", "uper", "aper"), basic=True).ask(asks)
            for ask, want, got in zip(asks, wants, said, strict=True):
                assert got == want, (*ask, got, want)


# --- X.680 52.7: whose a tag is that this version does not name
# ---------------------------------------------------------

_C = "CHOICE { c [0] INTEGER, ... }"
_ONE, _TWO = _tag(1), _tag(2)
_BOOLEAN, _NULL = _tag(1, TagClass.UNIVERSAL), _tag(5, TagClass.UNIVERSAL)
#: (clause, a type of IMPLICIT TAGS, its contents by X.690, its value or None where there is none). An untagged CHOICE
#: that a later version may add to begins with whatever tag that has, and 52.7 has what is added to it told from each
#: thing that could be in its place, in this version and in every other: 25.6 and 25.7 of a SEQUENCE's components,
#: 27.3 of a SET's and 29.3 of a CHOICE's alternatives. So such a tag is its own where it is none of theirs.
_PLACES = (
    # A mandatory component has its place alone, and what comes there is it, even with the tag of the one after it.
    ("25.6", f"SEQUENCE {{ a INTEGER, b {_C}, d BOOLEAN }}", "020101 810107 0101ff",
     {"a": 1, "b": (_ONE, "810107"), "d": True}),
    ("25.6", f"SEQUENCE {{ b {_C}, d BOOLEAN }}", "010100 0101ff", {"b": (_BOOLEAN, "010100"), "d": True}),
    ("25.6", f"SEQUENCE {{ b {_C}, d BOOLEAN }}", "0101ff", None),
    # In the place of an OPTIONAL one is the next where it has that one's tag, and in no version can the two share it.
    ("25.6", f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN }}", "0101ff", {"d": True}),
    ("25.6", f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN }}", "810107 0101ff", {"b": (_ONE, "810107"), "d": True}),
    ("25.6", f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN OPTIONAL, e NULL }}", "0500", {"e": NULL}),
    ("25.6", f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN OPTIONAL, e NULL }}", "810107 0500",
     {"b": (_ONE, "810107"), "e": NULL}),
    # After the first mandatory one there is nothing that it could be instead: [2] is the later version's of b.
    ("25.6", f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN, e [2] NULL }}", "820107 0101ff 8200",
     {"b": (_TWO, "820107"), "d": True, "e": NULL}),
    ("25.6", f"SEQUENCE {{ d BOOLEAN, b {_C} OPTIONAL }}", "0101ff 810107 820108", None),
    # Beside additions to the SEQUENCE itself: the first is that of b, which has to be there, and the others are its
    # own.
    ("52.7.3", f"SEQUENCE {{ b {_C}, ... }}", "810107 820108", {"b": (_ONE, "810107")}),
    ("52.7.3", f"SEQUENCE {{ b {_C}, ... }}", "800101 820108", {"b": ("c", 1)}),
    # An addition that has to be there is there wherever a later one is (25.15), and its CHOICE has the first tag of
    # them.
    ("25.15", f"SEQUENCE {{ a INTEGER, ..., b {_C} }}", "020101 810107", {"a": 1, "b": (_ONE, "810107")}),
    ("25.15", f"SEQUENCE {{ a INTEGER, ..., b {_C} }}", "020101 810107 820108", {"a": 1, "b": (_ONE, "810107")}),
    ("25.15", f"SEQUENCE {{ a INTEGER, ..., b {_C} }}", "020101", {"a": 1}),
    # So what comes first is not e, whose tag it may have: that is there with b alone.
    ("25.15", f"SEQUENCE {{ a INTEGER, ..., b {_C}, e NULL }}", "020101 0500", {"a": 1, "b": (_NULL, "0500")}),
    ("25.15", f"SEQUENCE {{ a INTEGER, ..., b {_C}, e NULL }}", "020101 0500 0500",
     {"a": 1, "b": (_NULL, "0500"), "e": NULL}),
    ("25.13", f"SEQUENCE {{ a INTEGER, ..., [[ b {_C} OPTIONAL, e NULL ]] }}", "020101 0500", {"a": 1, "e": NULL}),
    ("25.13", f"SEQUENCE {{ a INTEGER, ..., [[ b {_C} OPTIONAL, e NULL ]] }}", "020101 810107 0500",
     {"a": 1, "b": (_ONE, "810107"), "e": NULL}),
    # What is added in the middle of a root stands behind its first part.
    ("25.7", f"SEQUENCE {{ b {_C}, ..., ..., d BOOLEAN }}", "0101ff 0101ff", {"b": (_BOOLEAN, "0101ff"), "d": True}),
    ("25.7", f"SEQUENCE {{ b {_C}, ..., ..., d BOOLEAN }}", "810107 820108 0101ff", {"b": (_ONE, "810107"), "d": True}),
    # In a SET, whose components have different tags in every version, wherever it stands; and there is one of them.
    ("27.3, 52.8", f"SET {{ b {_C}, d BOOLEAN }}", "0101ff 810107", {"b": (_ONE, "810107"), "d": True}),
    ("27.3, 52.8", f"SET {{ b {_C}, d BOOLEAN }}", "0101ff 800107", {"b": ("c", 7), "d": True}),
    ("27.3, 52.8", f"SET {{ b {_C}, d BOOLEAN }}", "0101ff 810107 820108", None),
    ("27.3, 52.8", f"SET {{ b {_C}, d BOOLEAN }}", "0101ff 800107 820108", None),
    ("27.3, 52.8", f"SET {{ b {_C} OPTIONAL, d BOOLEAN }}", "0101ff", {"d": True}),
    # Of a CHOICE, the one alternative of its that has more in a later version, however deep that is; and with a tag
    # of its own such a one is told by that, so that another is the outer CHOICE's.
    ("29.3", f"CHOICE {{ a INTEGER, b {_C}, d BOOLEAN }}", "810107", ("b", (_ONE, "810107"))),
    ("29.3", f"CHOICE {{ a INTEGER, b {_C}, d BOOLEAN }}", "0101ff", ("d", True)),
    ("29.3", f"CHOICE {{ a CHOICE {{ e INTEGER, b {_C} }}, d BOOLEAN }}", "810107", ("a", ("b", (_ONE, "810107")))),
    ("29.3", f"SEQUENCE {{ a CHOICE {{ e INTEGER, b {_C} }}, d BOOLEAN }}", "810107 0101ff",
     {"a": ("b", (_ONE, "810107")), "d": True}),
    ("29.3", f"CHOICE {{ a INTEGER, ..., b [7] {_C} }}", "a703 810107", ("b", (_ONE, "810107"))),
    ("29.3", f"CHOICE {{ a INTEGER, ..., b [7] {_C} }}", "880105", (_tag(8), "880105")),
    ("29.3", f"CHOICE {{ a INTEGER, b [7] {_C} }}", "880105", None),
    ("29.3", f"SEQUENCE OF {_C}", "800101 810102 820103", [("c", 1), (_ONE, "810102"), (_TWO, "820103")]),
)  # fmt: skip


def _contents(body: str, octets: bytes) -> bytes:
    """What X.690 has round the contents `octets` of a type of `body`: nothing for a CHOICE."""
    outer = {"SEQUENCE": b"\x30", "SET": b"\x31", "CHOICE": b""}[body.split()[0]]
    return outer + bytes([len(octets)]) + octets if outer else octets


def _keyed(value, syntax: str):
    """`value` with what each pair of a tag and octets stands for."""
    if isinstance(value, dict):
        return {name: _keyed(part, syntax) for name, part in value.items()}
    if isinstance(value, list):
        return [_keyed(part, syntax) for part in value]
    if isinstance(value, tuple) and isinstance(value[0], Tag):
        return Later(syntax, value[0]), _hex(value[1])
    return (value[0], _keyed(value[1], syntax)) if isinstance(value, tuple) else value


def test_a_tag_that_no_component_has_is_the_one_choices_that_may_have_more():
    """By BER and by DER alike, and an earlier version sends on what it has read but for what was added to a
    SEQUENCE."""
    for clause, body, contents, has in _PLACES:
        kind = _types(f"T ::= {body}", "IMPLICIT TAGS")["T"]
        octets = _contents(body, _hex(contents))
        for rule in ("der", "ber"):
            where = (clause, body, contents, rule)
            if has is None:
                _refused(tool.decode, kind, octets, rule)
                continue
            got = tool.decode(kind, octets, rule)
            assert got == _keyed(has, SYNTAX[rule]), (*where, got)
            again = tool.encode(kind, got, "der")
            assert len(again) == len(octets) or "..." in body.replace(_C, ""), (*where, again.hex())
            assert tool.decode(kind, again, "der") == _keyed(has, "DER"), (*where, again.hex())


def test_a_type_that_could_not_tell_whose_a_tag_is_does_not_compile():
    """X.680 52.7.4 and the examples of 52.8: two places for what a later version adds, where one of them can be in the
    place of the other. So there is never more than one CHOICE for a tag that this version does not name."""
    for body in (
        f"SEQUENCE {{ b {_C} OPTIONAL, ... }}",
        f"SEQUENCE {{ b {_C} OPTIONAL, e CHOICE {{ f [3] NULL, ... }} }}",
        f"SET {{ b {_C}, ... }}",
        f"SET {{ b {_C}, e CHOICE {{ f [3] NULL, ... }} }}",
        f"CHOICE {{ b {_C}, ... }}",
        f"CHOICE {{ b {_C}, e CHOICE {{ f [3] NULL, ... }} }}",
        f"SEQUENCE {{ a INTEGER, ..., b {_C} OPTIONAL }}",
        f"SEQUENCE {{ a INTEGER, ..., b {_C}, ..., d BOOLEAN }}",
        f"SEQUENCE {{ a INTEGER, ..., ..., b {_C} }}",
    ):
        said = _refused(_types, f"T ::= {body}", "IMPLICIT TAGS")
        assert "begin with a tag this version does not name" in said, (body, said)


# --- what a writer takes
# ------------------------------------------------------------------------------------------------

#: The rules that write what each has read and has no name for: the same transfer syntax (X.680 6), and of a canonical
#: rule the basic one of its variant, which its encodings are of too. BER has no writer but DER.
_SENDS = {"der": ("der",), "ber": ("der",), "coer": ("coer", "boer"), "boer": ("boer",), "uper": ("uper", "buper"),
          "buper": ("buper",), "aper": ("aper", "baper"), "baper": ("baper",)}  # fmt: skip


def _own_types() -> dict:
    """`c` and `e` are of an earlier version, and in the ones named with a `1` is one addition."""
    return _types(
        "C ::= CHOICE { a INTEGER, ... }\nE ::= ENUMERATED { a, ... }\n"
        "C1 ::= CHOICE { a INTEGER, ..., k INTEGER }\nE1 ::= ENUMERATED { a, ..., k }\n"
        "C0 ::= CHOICE { a INTEGER }\nE0 ::= ENUMERATED { a }\nCS ::= CHOICE { s SEQUENCE { }, ... }"
    )


def test_it_is_sent_on_in_the_transfer_syntax_that_it_came_in_and_in_no_other():
    """X.680 6: by the encoder, and by `transcode`, which is a reader and a writer of two rules. An item that has a
    number in the encoding is passed between those that have it so."""
    types, writers = _own_types(), [rule for rule in SYNTAX if rule != "ber"]
    numbers, taken = ("der", "ber", "coer", "boer"), 0
    for read, sends in _SENDS.items():
        for name, value in (("C", ("k", 7)), ("E", 1)):
            octets = tool.encode(types[name + "1"], value, OWN.get(read, read))
            got = tool.decode(types[name], octets, read)
            for rule in writers:
                carried = name == "E" and read in numbers and rule in numbers
                if rule in sends or carried:
                    want = tool.encode(types[name + "1"], value, rule)
                    assert tool.encode(types[name], got, rule) == want, (read, rule, got)
                    assert tool.transcode(types[name], octets, read, rule) == want, (read, rule)
                    taken += 1
                    continue
                words = "in the transfer syntax it came in, not in "
                if name == "E" and read in numbers:
                    words = "1 is not an enumeration value"
                for said in (
                    _refused(tool.encode, types[name], got, rule),
                    _refused(tool.transcode, types[name], octets, read, rule),
                ):
                    assert words in said, (read, rule, said)
    assert taken == 11 + 4 * 3 + 6, taken


def test_a_writer_of_der_holds_to_it_what_ber_let_a_sender_choose():
    """X.690 10 and 11, as far as an encoding shows them without its type: a length of BER is written as DER has it,
    what a primitive has in it not. Read by DER it is held to that before, in a message and in a node of one that
    somebody else has read."""
    kind = _own_types()["C"]
    node_decoder = partial(kind.decode, strictness=Strictness.DER)
    for sent, want in (
        ("a1 80 02 01 05 00 00", "a1 03 02 01 05"),
        ("a1 81 03 02 01 05", "a1 03 02 01 05"),
        ("a1 03 01 01 01", None),  # a TRUE that is not ff (11.1)
        ("a1 07 24 05 04 03 01 02 03", None),  # an OCTET STRING in pieces (10.2)
        ("a1 08 31 06 02 01 02 01 01 ff", None),  # a SET in no order (10.3)
    ):
        octets = _hex(sent)
        got = tool.decode(kind, octets, "ber")
        assert _refused(tool.decode, kind, octets, "der"), sent
        assert _refused(node_decoder, decode_one(octets)), sent
        if want is not None:
            assert got == (Later("BER", _ONE), _hex(want)), got
            assert tool.encode(kind, got, "der") == _hex(want), got
            continue
        said = _refused(tool.encode, kind, got, "der")
        assert "the octets are the alternative's DER, and these are not" in said, (sent, said)


def test_an_encoder_takes_only_what_a_later_version_can_have_added():
    """A `Later` that no decoder gave: at a type that no version adds to, with a key that this version has a name for or
    another rule's, and beside it what is no encoding of an alternative."""
    types, uper = _own_types(), SYNTAX["uper"]
    index, tag, own = Later(uper, 0), Later("DER", _ONE), Later("DER", _tag(0))
    oer = Later("CANONICAL-OER", _ONE)
    for name, value, rule, words in (
        ("C0", (index, b"\x01\x07"), "uper", "no extension marker"),
        ("C0", (tag, _hex("810107")), "der", "no extension marker"),
        ("C0", (oer, b"\x01\x07"), "coer", "no extension marker"),
        ("E0", index, "uper", "no extension marker"),
        ("C1", (index, b"\x01\x07"), "uper", "one that this version has a name for"),
        ("C", (own, _hex("800107")), "der", "one that this version has a name for"),
        ("C", (Later("DER", _tag(0, constructed=True)), _hex("800107")), "der", "one that this version has a name for"),
        ("CS", (own, _hex("a000")), "der", "one that this version has a name for"),
        ("C1", (oer, b"\x01\x07"), "coer", "one that this version has a name for"),
        ("E1", index, "uper", "one that this version has a name for"),
        ("C", (Later("DER", 1), _hex("810107")), "der", "DER tells an addition by its tag"),
        ("C", (Later("CANONICAL-OER", 1), b"\x01\x07"), "coer", "CANONICAL-OER tells an addition by its tag"),
        ("C", (Later(uper, _ONE), b"\x01\x07"), "uper", "tells an addition by its index among the additions"),
        ("C", (Later(uper, True), b"\x01\x07"), "uper", "tells an addition by its index among the additions"),
        ("E", Later(uper, "k"), "uper", "tells an addition by its index among the additions"),
        ("E", Later("DER", 1), "der", "DER tells an addition by its number"),
        ("E", Later("CANONICAL-OER", 1), "coer", "CANONICAL-OER tells an addition by its number"),
        ("C", (Later(uper, -1), b"\x01\x07"), "uper", "cannot be negative"),
        ("E", Later(uper, -1), "uper", "cannot be negative"),
        ("C", (index, 7), "uper", "is the octets it came in, not int"),
        ("C", (tag, "810107"), "der", "is the octets it came in, not str"),
        ("C", (oer, Contained(7)), "coer", "is the octets it came in, not Contained"),
        ("C", (tag, _hex("820107")), "der", "its octets begin with [CONTEXT 2]"),
        ("C", (tag, _hex("81010700")), "der", "trailing"),
        ("C", (tag, _hex("810207")), "der", "octet"),
        ("C", (tag, b""), "der", "octet"),
        # X.691 11.1.4: an encoding of no bits is one octet, so the open type of an alternative is never empty
        ("C", (index, b""), "uper", "is empty (PER 11.1.4)"),
    ):  # fmt: skip
        said = _refused(tool.encode, types[name], value, rule)
        assert words in said, (name, value, rule, said)
    for rule in ("uper", "aper", "buper", "baper"):
        octets = in_octets("1 0 000000 | 00000000", rule[-4:] == "aper")
        said = _refused(tool.decode, types["C"], octets, rule)
        assert "is empty (PER 11.1.4)" in said, (rule, said)
    # Where no ENUMERATED or CHOICE is it is a value of no type, by itself or with octets.
    for body in (
        "INTEGER", "BOOLEAN", "NULL", "REAL", "OCTET STRING", "BIT STRING", "UTF8String", "OBJECT IDENTIFIER",
        "UTCTime", "DURATION", "SEQUENCE { a NULL }", "SET { a NULL }", "SEQUENCE OF NULL", "SET OF NULL",
    ):  # fmt: skip
        kind = _types(f"T ::= {body}")["T"]
        for rule, key in (("der", _ONE), ("coer", _ONE), ("uper", 0), ("aper", 0)):
            unknown = Later(SYNTAX[rule], key)
            for value in (unknown, (unknown, b"\x81\x01\x07")):
                assert _refused(tool.encode, kind, value, rule), (body, rule, value)
                assert violations(kind, value, tool.carrier(rule)), (body, rule, value)
    # OER has a NULL's encoding there, which is of no octets (X.696 15)
    assert tool.decode(types["C"], _hex("8100"), "coer") == (oer, b"")
    assert tool.encode(types["C"], (oer, bytearray()), "coer") == _hex("8100")


def test_an_encoder_refuses_one_where_its_tag_is_told_for_another_component():
    """X.680 52.7: a version of the CHOICE with that alternative could not stand there, whatever it may do elsewhere."""
    unknown = Later("DER", _BOOLEAN), _hex("0101ff")
    for body, value, taken in (
        (f"SEQUENCE {{ b {_C}, d BOOLEAN }}", {"b": unknown, "d": True}, None),
        (f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN }}", {"b": unknown, "d": True}, "d"),
        (f"SEQUENCE {{ b {_C} OPTIONAL, d BOOLEAN OPTIONAL }}", {"b": unknown}, "d"),
        (f"SEQUENCE {{ b {_C} OPTIONAL, e NULL, d BOOLEAN }}", {"b": unknown, "e": NULL, "d": True}, None),
        (f"SET {{ b {_C}, d BOOLEAN OPTIONAL }}", {"b": unknown}, "d"),
        (f"CHOICE {{ b {_C}, d BOOLEAN }}", ("b", unknown), "d"),
        (f"CHOICE {{ b CHOICE {{ e {_C}, f NULL }}, d BOOLEAN }}", ("b", ("e", unknown)), "d"),
        (f"CHOICE {{ b {_C}, d BOOLEAN }}", {"b": dict([unknown])}, "d"),
        (f"SEQUENCE OF {_C}", [unknown], None),
    ):  # fmt: skip
        kind = _types(f"T ::= {body}", "IMPLICIT TAGS")["T"]
        if taken is None:
            octets = tool.encode(kind, value, "der")
            assert tool.decode(kind, octets, "der") == value, (body, octets.hex())
            continue
        said = _refused(tool.encode, kind, value, "der")
        assert f"and here that is {taken!r} (X.680 52.7)" in said, (body, said)
    kind = _types(f"T ::= CHOICE {{ b {_C}, d BOOLEAN }}", "IMPLICIT TAGS")["T"]
    for syntax, rule in (("CANONICAL-OER", "coer"), ("BASIC-OER", "boer")):
        said = _refused(tool.encode, kind, ("b", (Later(syntax, _BOOLEAN), b"\xff")), rule)
        assert "and here that is 'd' (X.680 52.7)" in said, said


def test_a_value_is_written_beside_a_type_that_is_not_known_yet():
    """The front end writes values, a DEFAULT or what a module has in an open type, while it reads the types beside
    theirs. What is not in a value is asked for nothing then, and a reader asks no more of it."""
    ours = _types("I ::= INTEGER\nC ::= CHOICE { x BOOLEAN, ... }", "IMPLICIT TAGS")
    kinds = ("i", ours["I"]), ("c", ours["C"]), ("q", Reference("Q", {}))
    values = ("i", 5, "02 01 05"), ("c", ("x", True), "01 01 FF")
    for make, tag in ((Sequence, "30 03"), (Set, "31 03")):
        kind = make(tuple(Component(name, of, optional=True) for name, of in kinds), "T")
        for name, value, octets in values:
            sent = _hex(f"{tag} {octets}")
            assert tool.encode(kind, {name: value}, "der") == sent, (kind, name)
            assert tool.decode(kind, sent, "der") == {name: value}, (kind, name)
    kind = Choice(tuple(Component(name, of) for name, of in kinds), "T")
    for name, value, octets in values:
        assert tool.encode(kind, (name, value), "der") == _hex(octets), name
        assert tool.decode(kind, _hex(octets), "der") == (name, value), name


# --- what the rest of the model says of one
# -----------------------------------------------------------------------------


def test_the_checker_says_that_it_is_no_value_of_this_version():
    """In words of its own, so that who relays a value may pass over them, and at its place; the rest of the value is
    held to its type as it always is."""
    kind = _types(
        "T ::= SEQUENCE { l SEQUENCE (SIZE (0..1)) OF CHOICE { a INTEGER (0..9), ... },\n"
        "e ENUMERATED { a, ... } (a) OPTIONAL }"
    )["T"]
    index = Later(SYNTAX["uper"], 0)
    unknown = "addition 0 under CANONICAL-PER, UNALIGNED is an "
    why = " that a later version added, and so no value of this one (X.680 6)"
    alternative, item = f"{unknown}alternative{why}", f"{unknown}item{why}"
    for value, said in (
        ({"l": [(index, b"\x01\x07")]}, [f".l[0]: T.l element: {alternative}"]),
        ({"l": [("a", 1)], "e": index}, [f".e: ENUMERATED: {item}"]),
        ({"l": [(index, b"\0"), ("a", 10)]}, [
            ".l: SEQUENCE OF CHOICE: 2 element(s) is outside the constraint (SIZE (0..1))",
            f".l[0]: T.l element: {alternative}",
            ".l[1]:a: INTEGER: 10 is outside the constraint (0..9)",
        ]),
    ):  # fmt: skip
        found = violations(kind, value, tool.carrier("uper"))
        assert found == said, found


def test_two_of_them_are_one_value_where_their_octets_are():
    """By BER and DER, or by a basic and a canonical rule: `same_value`, in a SET OF in either order."""
    types = _types("T ::= SET OF CHOICE { a INTEGER, ... }\nE ::= ENUMERATED { a, ... }")
    one, two = (Later("DER", _ONE), _hex("810107")), (Later("DER", _TWO), _hex("820107"))
    basic = [(Later("BER", key.key), bytearray(octets)) for key, octets in (one, two)]
    for other in ([two, one], basic):
        assert same_value(types["T"], [one, two], other), other
    others = two[0], _hex("820108")
    for other in ([one, one], [one], [one, others], [one, (Later("CANONICAL-OER", _TWO), two[1])]):
        assert not same_value(types["T"], [one, two], other), other
    # two with one key, which their octets alone put in an order, whatever type of octets each is given in
    assert same_value(types["T"], [two, others], [others, (two[0], bytearray(two[1]))])
    uper, buper, aper = (Later(SYNTAX[rule], 3) for rule in ("uper", "buper", "aper"))
    assert same_value(types["E"], uper, buper) and canonical(types["E"], buper) == uper
    for other in (aper, Later(SYNTAX["uper"], 4), 3):
        assert not same_value(types["E"], uper, other), other


def test_it_is_at_no_default_and_a_set_of_has_it_by_its_octets():
    """X.691 19.5, X.690 11.5 and 11.6: it is written where a component has a DEFAULT, and in the order of any other."""
    text = "T ::= SEQUENCE {{ e ENUMERATED {{ a, ...{0} }} DEFAULT a,\n"
    text += "c CHOICE {{ x NULL, ...{0} INTEGER }} DEFAULT x:NULL, s SET OF CHOICE {{ x [5] INTEGER, ...{1} }} }}"
    old = _types(text.format("", "").replace("... INTEGER", "..."))["T"]
    new = _types(text.format(", k", ", y [6] INTEGER, z [7] INTEGER"))["T"]
    value = {"e": 1, "c": ("k", 0), "s": [("z", 1), ("x", 2), ("y", 3), ("z", 0)]}
    for rule in ("der", "coer", "uper", "aper"):
        octets = tool.encode(new, value, rule)
        got = tool.decode(old, octets, rule)
        assert {"e", "c", "s"} == set(got) and has_later(got["c"]), (rule, got)
        assert tool.encode(old, got, rule) == octets, (rule, got)
        mixed = {**got, "s": got["s"][::-1]}
        assert tool.encode(old, mixed, rule) == octets, (rule, got)


_TABLE = """KIND ::= CLASS { &id Key UNIQUE, &T } WITH SYNTAX { ID &id TYPE &T }
Key ::= ENUMERATED { one, two, ...%s }
Set KIND ::= { { ID one TYPE INTEGER } | { ID two TYPE Pick }, ... }
Pick ::= CHOICE { a INTEGER, ...%s }
T ::= SEQUENCE { l SEQUENCE OF SEQUENCE { id KIND.&id ({Set}), v KIND.&T ({Set}{@.id}) },
                 s OCTET STRING (CONTAINING Pick) }"""


def test_it_selects_no_row_of_a_table_and_may_be_in_what_one_selects():
    """X.682 10: an open type beside it has the octets that came, as one that no row is for. One within what a row or a
    contents constraint has a type for is told there, and the octets go on as they came."""
    old = _types(_TABLE % ("", ""))["T"]
    new = _types(_TABLE % (", three", ", k INTEGER"))["T"]
    rules = ("der", "coer", "uper", "aper")
    five, pick = {"id": 0, "v": Contained(5)}, {"id": 1, "v": Contained(("k", 7))}
    for rule in rules:
        third = {"id": 2, "v": {"der": b"\x05\x00", "coer": b"\x05"}.get(rule, b"\x50")}
        value = {"l": [five, pick, third], "s": Contained(("k", 8))}
        octets = tool.encode(new, value, rule)
        got = tool.decode(old, octets, rule)
        first, second, last = got["l"]
        assert first["v" + RESOLVED_SUFFIX] == 5 and not has_later(first), (rule, got)
        assert has_later(second["v" + RESOLVED_SUFFIX]) and not has_later(second), (rule, got)
        unknown = 2 if rule in ("der", "coer") else Later(SYNTAX[rule], 0)
        assert last == {"id": unknown, "v": third["v"]}, (rule, got)
        assert has_later(got["s" + RESOLVED_SUFFIX]) and isinstance(got["s"], bytes), (rule, got)
        assert tool.encode(old, got, rule) == octets, (rule, got)
        assert same_value(new, value, tool.decode(new, octets, rule), tool.carrier(rule)), rule
        # And as what the open types and the string contain, of which the value is written anew.
        anew = as_contained(old, got, tool.carrier(rule))
        for opened in (anew["l"][1]["v"], anew["s"]):
            assert isinstance(opened, Contained), (rule, anew)
        assert tool.encode(old, anew, rule) == octets, (rule, anew)
    # C has no value for one, and so none for what an open type with one in it contains: that stays octets.
    value = {"l": [five, pick], "s": Contained(("k", 8))}
    sent = [("T", rule, tool.encode(new, value, rule)) for rule in rules]
    said = held({"T": old}, rules, {"T": []}, extra=sent)
    assert set(said) == {(rule, "OK") for rule in (*rules, "der!", "buper", "baper")}, said


# --- X.680 7.1: from a later version to an earlier one and on to a later one
# -------------------------------------------

_SEEDS = 600 if os.environ.get("BCIR_THOROUGH") == "1" else 60
_SMALL = Budget(depth=2, items=2, length=4, bits=12)
#: Each reader, with the rule that a value is written by for it and the one that it is written again by.
_RELAYS = (("der", "der", "der"), ("der", "ber", "der"), ("coer", "coer", "coer"), ("coer", "boer", "boer"),
           ("uper", "uper", "uper"), ("uper", "uper", "buper"), ("uper", "buper", "buper"), ("aper", "aper", "aper"),
           ("aper", "baper", "baper"))  # fmt: skip


def _passed_on(kind, value):
    """What a relay that has `kind` leaves of `value`, which a decoder of a later version has: a component of a
    SEQUENCE or SET that `kind` does not name is passed over (X.680 25), at any depth, and an alternative or an item
    that it does not name is there whole, as are the octets of an open type and of a string that contains a value."""
    kind = resolve(kind)
    if isinstance(kind, (Sequence, Set)):
        named = {comp.name: comp.type for comp in flat_components(kind.components)}
        resolved = {name + RESOLVED_SUFFIX for name in named}
        return {
            name: part if name in resolved else _passed_on(named[name], part)
            for name, part in value.items()
            if name in named or name in resolved
        }
    if isinstance(kind, (SequenceOf, SetOf)):
        return [_passed_on(kind.element, part) for part in value]
    if isinstance(kind, Choice) and value[0] in kind.named():
        return value[0], _passed_on(kind.named()[value[0]].type, value[1])
    return value


def _relayed(old, new, value, seen: Counter, said) -> None:
    """`value`, of `new`, is written by each rule, read and written again by a system that knows `old` alone, and read
    by one that knows `new`, which has what the first sent but for what was added to a SEQUENCE or SET. What the open
    types and the strings of it contain is once passed on as the octets that came, and once written anew."""
    less = known(old, known(new, value))  # a string with ENCODED BY has the octets of the first
    for writes, reads, again in _RELAYS:
        octets = tool.encode(new, value, writes)
        got = tool.decode(old, octets, reads)
        sent = tool.encode(old, got, again)
        have = tool.decode(new, sent, again)
        want = _passed_on(old, tool.decode(new, octets, reads))
        # both came by the same rule, or by the basic and the canonical one of a variant, whose octets are the same
        assert canonical(new, have, tool.carrier(again)) == canonical(new, want, tool.carrier(reads)), (
            *said, reads, value, octets.hex(), got, sent.hex(), have)  # fmt: skip
        anew = tool.encode(old, as_contained(old, got, tool.carrier(reads)), again)
        have = tool.decode(new, anew, again)
        assert canonical(new, have, tool.carrier(again)) == canonical(new, less), (
            *said, reads, value, octets.hex(), got, anew.hex(), have)  # fmt: skip
        seen["relays"] += 1
        seen["later"] += has_later(got)
        alternatives = repr(got).count("(Later(")  # each the first of a pair
        seen["alternatives"] += alternatives
        seen["items"] += repr(got).count("Later(") - alternatives
        seen["the same octets"] += sent == octets
        seen["written anew"] += anew != sent


def test_no_alternative_and_no_item_is_lost_between_two_systems_of_a_later_version():
    """Over random types in two versions (`asn1_random_schemas`), whose later one adds to each kind of type."""
    seen: Counter = Counter()
    for seed in range(_SEEDS):
        r = random.Random(seed)
        notation = versions(r, told=True, every=True)
        old, new = (compile_module(text, "drawn").module.types for text in notation)
        for name in ("T", "R"):
            for _ in range(3):
                try:
                    value = random_value(new[name], r, budget=_SMALL, octets=None)
                except GenerationRefused:
                    continue
                assert not has_later(value), value  # which is a value of no version (X.680 6)
                _relayed(old[name], new[name], value, seen, (seed, *notation, name))
    assert seen["alternatives"] > _SEEDS and seen["items"] > _SEEDS // 4, seen
    assert seen["the same octets"] > seen["relays"] // 2, seen
    assert seen["written anew"] > _SEEDS // 6, seen


class _Tagged:
    """A type with tags of its own, drawn from `r` as a function of the version. Its CHOICEs mostly have none, so that
    whose a tag is that the earlier version does not name follows from the rules that keep tags apart. Most of what is
    drawn breaks one of them, in one version or the other, and does not compile."""

    _LEAVES = ("INTEGER", "BOOLEAN", "NULL", "OCTET STRING", "SEQUENCE OF BOOLEAN")

    def __init__(self, r) -> None:
        self.r = r

    def tag(self) -> str:
        return f"[{self.r.randrange(16)}] "

    def part(self, depth: int):
        r = self.r
        if depth > 2 or r.random() < 0.4:
            leaf = (self.tag() if r.random() < 0.6 else "") + r.choice(self._LEAVES)
            return lambda _version: leaf
        return self.structure(depth)

    def structure(self, depth: int):
        r = self.r
        keyword = r.choice(("SEQUENCE", "SET", "CHOICE", "CHOICE"))
        own = self.tag() if r.random() < (0.2 if keyword == "CHOICE" else 0.5) else ""
        marked = r.random() < (0.7 if keyword == "CHOICE" else 0.3)
        names = iter("abcdefgh")

        def member():
            of, name = self.part(depth + 1), next(names)
            after = " OPTIONAL" if keyword != "CHOICE" and r.random() < 0.4 else ""
            return lambda version: f"{name} {of(version)}{after}"

        root = [member() for _ in range(r.randint(1, 3))]
        added = [member() for _ in range(r.randint(1, 2))] if marked else []
        after = [member()] if marked and keyword != "CHOICE" and r.random() < 0.3 else []

        def written(version: int) -> str:
            parts = [one(version) for one in root] + ["..."] * marked
            parts += [one(version) for one in added] if version == 2 else []
            parts += ["...", *(one(version) for one in after)] if after else []
            return f"{own}{keyword} {{ {', '.join(parts)} }}"

        return written


def _legal(notation: str) -> dict | None:
    try:
        return _types(f"T ::= {notation}", "IMPLICIT TAGS")
    except Asn1SemanticError:
        return None


def test_whose_a_tag_is_does_not_depend_on_what_a_later_version_added():
    """Over random types of untagged CHOICEs that X.680 lets both versions be: what an encoder of the later one has
    under a component is there for a decoder of the earlier one under the same, whatever tag it begins with."""
    seen: Counter = Counter()
    for seed in range(20 * _SEEDS):
        r = random.Random(seed)
        drawn = _Tagged(r).structure(0)
        notation = drawn(1), drawn(2)
        old = _legal(notation[0])
        new = old and _legal(notation[1])
        if not new:
            continue
        seen["types"] += 1
        for _ in range(4):
            value = random_value(new["T"], r, budget=_SMALL)
            _relayed(old["T"], new["T"], value, seen, (seed, *notation))
    assert seen["types"] > 4 * _SEEDS and seen["later"] > seen["relays"] // 9, seen


# --- what one costs, and what stands beside it
# -------------------------------------------------------------------------


def test_one_costs_what_its_octets_do_wherever_it_stands():
    """It is octets, and no tree of what is in them, however many parts that has: BER's parser goes over them once, as
    over any message, and OER and PER take them whole. A type that it stands deep in goes over none of them again."""
    texts = "R ::= CHOICE { r SEQUENCE OF R, ...%s }"
    old, new = (_types(texts % more)["R"] for more in ("", ", k SEQUENCE OF INTEGER"))
    for rule in SYNTAX:
        own, costs = OWN.get(rule, rule), {}
        # the first of them works out what is asked of the type
        for parts, depth in ((1, 1), (1000, 1), (1000, 20), (2000, 1)):
            value = ("k", [7] * parts)
            for _ in range(depth):
                value = ("r", [value])
            sent = tool.encode(new, value, own)
            got, reading = _calls(tool.decode, old, sent, rule)
            octets, writing = _calls(tool.encode, old, got, _writes(rule))
            assert octets == sent, (rule, parts, depth)
            for _ in range(depth):
                got = got[1][0]
            assert type(got[1]) is bytes and len(got[1]) > 2 * parts, (rule, parts, got[0])
            costs[parts, depth] = reading, writing
        for thousand, deep, twice in zip(costs[1000, 1], costs[1000, 20], costs[2000, 1]):
            if own == "der":
                assert twice < 2.1 * thousand and deep < 1.5 * thousand, (rule, costs)
            else:
                assert twice == thousand, (rule, costs)


def test_it_stays_as_it_came_beside_what_a_string_contains():
    """Where the rest of a list is written anew of what its strings contain (`as_contained`)."""
    text = "T ::= SEQUENCE { l SEQUENCE OF CHOICE { a OCTET STRING (CONTAINING INTEGER), ...%s } }"
    old, new = (_types(text % more)["T"] for more in ("", ", k INTEGER"))
    for rule, name in SYNTAX.items():
        own = OWN.get(rule, rule)
        octets = tool.encode(new, {"l": [("a", Contained(5)), ("k", 7)]}, own)
        got = tool.decode(old, octets, rule)
        key = _ONE if own in ("der", "coer") else 0
        unknown = Later(name, key), _hex("810107" if own == "der" else "0107")
        assert got["l" + RESOLVED_SUFFIX] == [("a", 5), unknown], (rule, got)
        anew = as_contained(old, got, tool.carrier(rule))
        assert anew == {"l": [("a", Contained(5)), unknown]}, (rule, anew)
        assert tool.encode(old, anew, _writes(rule)) == octets, rule
