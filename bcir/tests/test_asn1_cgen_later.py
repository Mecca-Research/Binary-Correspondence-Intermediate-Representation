"""The generated C of `cgen.generate(..., later=True)`: what a later version added to a type is a value, and is sent on.

An encoding has it as it stands in the transfer syntax it came in, so it is sent on in that one alone, or in the basic
rules of the variant whose canonical ones it was read by (X.680 6, 7.1). COER, BER and DER send an item of an ENUMERATED
as its number (X.696 11, X.690 8.4), which C has whatever version named it. PER sends an index among the additions
(X.691 14.3), and one of the last 65536 numbers of the C type stands for that: 16384 for each of PER's four syntaxes.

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
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.schema import Contained, Later
from bcir.asn1.tags import Asn1Error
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
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_RULES = ("coer", "uper", "aper", "der")
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
#: Of each reading rule, the name of the syntax that `Later` has, and its number in C.
_SYNTAX = {rule: (tool.carrier(rule).name, at) for at, rule in enumerate(("uper", "buper", "aper", "baper"), 1)}  # fmt: skip
#: And the rules that send on what it read of a later version: for PER, whose index no other has, and by number.
_SENDS_ON = {
    "uper": ("uper", "buper"),
    "buper": ("buper",),
    "aper": ("aper", "baper"),
    "baper": ("baper",),
}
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


def _agree(types, asks, wants, **how) -> list[str]:
    """What the C says to `asks`, each of which is among the answers that `wants` has for it. Of those, `ERR` and
    `UNWRITABLE` alone are with whatever number."""
    codecs = Codecs(types, list(types), _RULES, basic=True, later=True, **how, **_how())
    said = codecs.ask(asks)
    for ask, want, got in zip(asks, wants, said, strict=True):
        assert got in want or got.split()[0] in want, (*ask[:3], ask[3].hex(), ask[4:], got, want)
    return said


# --- X.680 6 and X.691 14.3: an item ------------------------------------------------------------

#: An ENUMERATED in either C type, whose `c` is the addition with the index 0; one without an addition, and one with more
#: of them than an expression tells apart, whose last has the index 69; and a later version of each.
_ITEMS = f"""E ::= ENUMERATED {{ a, b, ..., c }}
S ::= ENUMERATED {{ a(-1), b(0), ..., c(2) }}
N ::= ENUMERATED {{ a, b, ... }}
M ::= ENUMERATED {{ a, ..., {", ".join(f"b{n}" for n in range(70))} }}"""
_MORE = _ITEMS.replace(" }", ", d, e, f, g }")
#: An index, by X.691 11.6 in the fields of `in_octets`, or None where C has no number for it.
_INDICES = (
    (1, "1 0 000001"),
    (63, "1 0 111111"),
    (64, "1 1 | 00000001 01000000"),
    (255, "1 1 | 00000001 11111111"),
    (256, "1 1 | 00000010 00000001 00000000"),
    (16383, "1 1 | 00000010 00111111 11111111"),
    (None, "1 1 | 00000010 01000000 00000000"),
    (None, "1 1 | 00000010 11111111 11111111"),
    (None, "1 1 | 00001000 11111111 11111111 11111111 11111111 11111111 11111111 11111111 11111111"),
    (None, "1 1 | 00001001 00000001 00000000 00000000 00000000 00000000 00000000 00000000 00000000 00000000"),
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
                number = None if index is None else first + 16384 * (at - 1) + index
                rows.append((root, reading, octets, index and Later(syntax, index), number))
            rows.append((root, reading, in_octets("1 0 000000", False), 2, 2))
    for root, number, coer, der, has in _NUMBERS:
        for reading, octets in (("coer", coer), ("der", der), ("der!", der)):
            rows.append((root, reading, bytes.fromhex(octets), number, number if has else None))
    for root, reading, octets, value, _number in rows:
        rule = READS[reading][0] if reading == "der!" else reading
        got = tool.decode(types[root], octets, rule)
        assert value is None and isinstance(got, Later) or got == value, (root, reading, got)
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


# --- in a value -----------------------------------------------------------------------------------

_IN = """KIND ::= CLASS {{ &id INTEGER UNIQUE, &T }} WITH SYNTAX {{ ID &id TYPE &T }}
Set KIND ::= {{ {{ ID 1 TYPE E }} | {{ ID 2 TYPE S }}, ... }}
E ::= ENUMERATED {{ a, b, ..., c{0} }}
S ::= ENUMERATED {{ a(-1), b(0), ..., c(2){0} }}
O ::= SEQUENCE {{ id KIND.&id ({{Set}}), v KIND.&T ({{Set}}{{@id}}) }}
T ::= SEQUENCE {{ e E OPTIONAL, d E DEFAULT b, l SEQUENCE OF E, s SET OF S, p CHOICE {{ e [0] E, s S }},
  o O OPTIONAL, ..., x S DEFAULT c, [[ y E OPTIONAL, z SEQUENCE {{ e E }} ]] }}
B ::= SEQUENCE {{ b BIT STRING (CONTAINING E), z BIT STRING (CONTAINING Z) }}
Z ::= SEQUENCE {{ e E, s S OPTIONAL }}"""


def test_an_item_is_one_wherever_an_enumerated_stands():
    """As a component that may be absent or has a DEFAULT, in a list and in a SET OF, whose order the octets give, as an
    alternative, as an addition and in a version bracket, and as all that an open type contains, which is then a value
    in C, `v_sel`, and is written anew."""
    old, new = (_types(_IN.format(more)) for more in ("", ", d, e, f"))
    values = [
        {"e": 5, "d": 4, "l": [0, 5, 3, 2], "s": [5, -1, 3, 0], "p": ("e", 3), "o": {"id": 1, "v": 4}},
        {"d": 1, "l": [], "s": [4, 4], "p": ("s", 5), "x": 5, "y": 3, "z": {"e": 5}},
        {"e": 2, "d": 3, "l": [5], "s": [], "p": ("e", 1), "o": {"id": 2, "v": 3}, "x": 2, "z": {"e": 1}},
    ]  # fmt: skip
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


def test_what_a_bit_string_contains_has_both_encoders_too():
    """X.682 11 under UPER, where that has no padding: `encode_basic_bits` sends on what `decode_basic_bits` read, which
    `encode_bits` does not."""
    old, new = (_types(_IN.format(more)) for more in ("", ", d, e, f"))
    names = {f"t_uper_{verb}_bits_{root}" for root in "EZ" for verb in ("encode", "encode_basic", "decode", "decode_basic")}  # fmt: skip
    source = cgen.generate(
        old, ["B", "E", "Z"], prefix="t_", rules=["uper"], basic=True, later=True
    )
    assert {name for name in source.entry_points if "_bits_" in name} == names, source.entry_points
    canonical = cgen.generate(old, ["B", "E", "Z"], prefix="t_", rules=["uper"], later=True)
    assert not any("_basic_" in name for name in canonical.entry_points), canonical.entry_points
    asks, wants = [], []
    for root, value, bits in (("E", 5, "1 0 000011"), ("Z", {"e": 4, "s": 5}, "1 1 0 000010 1 0 000011"), ("Z", {"e": 1}, "0 0 1")):  # fmt: skip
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
_TYPES = 160 if _THOROUGH else 8
_COPIES = 6 if _THOROUGH else 3


def _drawn(want: int):
    """`want` random types of an earlier version, {root: type}, whose later version has values with something that the
    earlier one does not know; and (root, rule, octets) for some of those and for damaged copies of them. A type that
    C does not have, by a TIME in it, is left out."""
    olds, sent = {}, []
    for seed in itertools.count():
        r = random.Random(seed)
        texts = versions(r, told=True, every=True)
        old, new = (compile_module(text, "drawn").module.types for text in texts)
        for name in "TR":
            root, values = f"{name}{seed}", []
            for _ in range(9):
                with contextlib.suppress(GenerationRefused):
                    value = random_value(new[name], r, budget=_SMALL, octets=None)
                    if has_later(
                        tool.decode(old[name], tool.encode(new[name], value, "uper"), "uper")
                    ):
                        values.append(value)
            if not values:
                continue
            try:
                cgen.generate({root: old[name]}, [root], prefix="t_", rules=_RULES, later=True)
            except Asn1Error as refusal:
                assert "is a TIME" in str(refusal), refusal
                continue
            olds[root] = old[name]
            for value, rule in itertools.product(values[:3], _RULES):
                octets = tool.encode(new[name], value, rule)
                copies = (damaged(octets, r) for _ in range(_COPIES))
                sent += ((root, rule, each) for each in (octets, *copies))
            if len(olds) == want:
                return olds, sent


def test_c_relays_what_the_oracle_relays_of_random_types_in_two_versions():
    """What the later version of a type writes, and damaged copies of it, read by the C of the earlier one and written
    again by every rule: what a syntax sends on, and what is no value of it, are the oracle's."""
    olds, sent = _drawn(_TYPES)
    reads = {rule: [rule, *(r for r, (of, _) in READS.items() if of == rule)] for rule in _RULES}
    asks, wants, items = [], [], Counter()
    for root, rule, octets in sent:
        for reading, writing in itertools.product(reads[rule], (*_RULES, *WRITES)):
            asks.append(("dec", reading, root, octets, writing))
            wants.append(oracles(olds[root], octets, reading, None, later=True, writing=writing))
            if wants[-1][0].startswith("OK "):
                items[reading, writing] += (
                    has_later(tool.decode(olds[root], octets, reading)) if reading in _SYNTAX else 0
                )
    for reading, sends_on in _SENDS_ON.items():
        for writing in (*_RULES, *WRITES):
            assert (items[reading, writing] > _TYPES) == (
                reading in _SYNTAX and writing in sends_on
            ), items
    if _CC is not None:
        said = _agree(olds, asks, wants, level="-O0")
        assert Counter(got.split()[0] for got in said).keys() == {"OK", "ERR", "UNWRITABLE"}
