"""What PER says of a component that need not be there, and of an alternative and an item behind a marker.

A SEQUENCE begins with one bit for each OPTIONAL or DEFAULT component of its root (X.691 19.2, 19.3), and what is behind
its marker with one bit for each addition (19.7, 19.8) after their number, a normally small length (11.9.3.4): seven
bits up to 64, and past that a bit and a length as any other. An alternative of a CHOICE or an item of an ENUMERATED
behind the marker is a normally small number (11.6), whose two forms meet at 63 and 64. Runs of bits this long are where
a codec that keeps them in a word goes wrong. The octets are put together here from the clauses, for the oracle, for
the generated C and for each in the other variant; a preamble of 64K bits and a bitmap of 16K, which the generated C
refuses by name, are the oracle's alone.
"""

from __future__ import annotations

import os
import random

from bcir.asn1 import tool
from bcir.asn1.codec import NULL
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, by_hand, in_octets, sanitized
from bcir.tests.asn1_per_reference import Fields
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_RULES = ("uper", "aper")


def _types(text: str) -> dict:
    return compile_module(f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {text} END", "t").module.types


def _hold(types: dict, rows: list, few: tuple) -> None:
    """`by_hand`; and in the thorough tier the types `few` again, under ASan and UBSan, whose C for all of them would
    take a compiler minutes: each addition has functions of its own."""
    by_hand(types, rows, level="-O0")
    if _THOROUGH and _CC:
        few = {root: types[root] for root in few}
        by_hand(few, [row for row in rows if row[0] in few], **sanitized() | {"level": "-O0"})


def _in_type(fields: Fields, bits: str) -> None:
    """An open type (11.2.1): the octets of a complete encoding whose bits are `bits`."""
    bits = (bits or "0").ljust(max(1, -(-len(bits) // 8)) * 8, "0")
    fields.counted([bits[at : at + 8] for at in range(0, len(bits), 8)], 0, None, True)


def _root(fields: Fields, root: list) -> None:
    """19.2 to 19.4: `root`, the OPTIONAL components of a root or a bracket, texts of bits, None for what is not
    there."""
    presence = [str(int(one is not None)) for one in root]
    if len(root) < 1 << 16:
        fields.bits += "".join(presence)
    else:  # 19.3
        fields.counted(presence, len(root), len(root), False)
    fields.bits += "".join(one for one in root if one is not None)


def _sequence(root: list, additions: list | None, aligned: bool) -> bytes:
    """19: the components of a root, and the `additions` behind a marker, where there is one."""
    fields = Fields(aligned)
    later = [at for at, one in enumerate(additions or ()) if one is not None]
    if additions is not None:
        fields.field(bool(later), 1)
    _root(fields, root)
    if later:
        presence = [str(int(one is not None)) for one in additions]
        if len(presence) <= 64:  # 11.9.3.4
            fields.field(len(presence) - 1, 7)
            fields.bits += "".join(presence)
        else:
            fields.field(1, 1)
            fields.counted(presence, 0, None, False)
        for at in later:
            _in_type(fields, additions[at])
    return fields.octets()


def _each(root: list, additions: list | None) -> dict:
    return {rule: _sequence(root, additions, rule == "aper") for rule in _RULES}


#: The kinds of component, one after another: its notation, and its values with their bits.
_KINDS = (
    ("BOOLEAN", ((True, "1"), (False, "0"))),
    ("INTEGER (0..7)", ((5, "101"), (0, "000"))),
    ("NULL", ((NULL, ""),)),
)


def _components(many: int, name: str) -> list[str]:
    return [f"{name}{at} {_KINDS[at % 3][0]} OPTIONAL" for at in range(many)]


def _version(root: int, added: int | None) -> str:
    """A SEQUENCE of so many components and additions."""
    behind = [] if added is None else ["...", *_components(added, "a")]
    return f"SEQUENCE {{ {', '.join(_components(root, 'r') + behind)} }}"


def _some(rng: random.Random, many: int, name: str, share: float) -> tuple[dict, list]:
    """Values of so many components, and their bits: each there by a chance of `share`."""
    value, bits = {}, []
    for at in range(many):
        held, one = rng.choice(_KINDS[at % 3][1])
        there = rng.random() < share
        bits.append(one if there else None)
        value |= {f"{name}{at}": held} if there else {}
    return value, bits


def test_a_root_and_its_additions_have_a_bit_for_each_component():
    """19.1 to 19.9: numbers of bits about those of an octet, of a word, and of the two forms of a normally small length;
    none there, all there and some there."""
    alone = (1, 8, 9, 63, 64, 65, 129)
    pairs = [(0, 1), (1, 2), (2, 63), (7, 64), (8, 65), (63, 8), (64, 9), (65, 0), (3, 129)]
    pairs += [(127, 127), (61, 128)] if _THOROUGH else []  # what one octet says, and what two do
    names = {f"S{root}": (root, None) for root in alone}
    names |= {f"S{root}-{added}": (root, added) for root, added in pairs}
    types = _types("\n".join(f"{name} ::= {_version(*size)}" for name, size in names.items()))
    rng, rows = random.Random(19), []
    for name, (root, added) in names.items():
        for share in (0, 1, 0.5, 0.5, 0.04, 0.96):
            value, bits = _some(rng, root, "r", share)
            more, later = _some(rng, added or 0, "a", share if rng.random() < 0.8 else 0)
            rows.append((name, value | more, _each(bits, None if added is None else later)))
    _hold(types, rows, ("S9", "S64", "S65", "S1-2", "S8-65"))


def test_a_version_passes_over_the_additions_of_a_later_one():
    """19.7's NOTE and 19.8: the number of bits is that of the sender's version. What a reader's version has not is
    passed over; what the sender's has not is not there."""
    many = (1, 2, 63, 64, 65, 130)
    types = _types("\n".join(f"V{of} ::= {_version(2, of)}" for of in many))
    rng, asks, wants = random.Random(7), [], []
    for sent in many:
        for share in (1, 0.5, 0.05):
            value, bits = _some(rng, 2, "r", 0.5)
            more, later = _some(rng, sent, "a", share)
            for read in many:
                known = value | {name: more[name] for name in more if int(name[1:]) < read}
                again = _each(bits, (later + [None] * read)[:read])
                for rule, octets in _each(bits, later).items():
                    assert tool.decode(types[f"V{read}"], octets, rule) == known, (sent, read, rule)
                    asks.append(("dec", rule, f"V{read}", octets))
                    wants.append("OK " + again[rule].hex())
    if _CC is None:
        return
    _answered(types, asks, wants, level="-O0")
    if _THOROUGH:  # as in `_hold`
        few = {name: types[name] for name in ("V2", "V65")}
        both = [(ask, want) for ask, want in zip(asks, wants) if ask[2] in few]
        _answered(few, *zip(*both), **sanitized() | {"level": "-O0"})


def _answered(types: dict, asks, wants, **how) -> None:
    codecs = Codecs(types, list(types), _RULES, **how)
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        assert got == want, (*ask[:3], ask[3].hex(), got, "and not", want)


def test_a_bracket_has_the_bits_of_a_root():
    """19.9: a version bracket is one addition, a SEQUENCE without a marker, and is not there where nothing of it is."""
    many = (1, 2, 8, 64, 65, 129)
    lines = []
    for of in many:
        inner = ", ".join(_components(of, "r"))
        lines.append(f"B{of} ::= SEQUENCE {{ ..., [[ {inner} ]], z BOOLEAN OPTIONAL }}")
    types, rng, rows = _types("\n".join(lines)), random.Random(9), []
    for of in many:
        for share in (0, 1, 0.5, 0.03):
            value, bits = _some(rng, of, "r", share)
            fields = Fields(False)
            _root(fields, bits)
            bracket = fields.bits if value else None
            rows.append((f"B{of}", value | {"z": True}, _each([], [bracket, "1"])))
    _hold(types, rows, tuple(types))


def _place(fields: Fields, at: int) -> None:
    """11.6, behind the bit that says that there is one."""
    fields.field(1, 1)
    if at < 64:
        fields.field(at, 7)
    else:
        fields.field(1, 1)
        fields.free(at, 0)


def test_an_alternative_and_an_item_behind_the_marker_are_a_normally_small_number():
    """11.6, 14.3, 23.5 and 23.8: a bit and six bits up to 63, and past that a bit and the octets of a number from 0."""
    types, rows = {}, []
    for of in (66, 300):
        alternatives = ", ".join(f"a{at} {_KINDS[at % 3][0]}" for at in range(of))
        items = ", ".join(f"i{at}" for at in range(of))
        types |= _types(f"""
          C{of} ::= CHOICE {{ r NULL, ..., {alternatives} }}
          E{of} ::= ENUMERATED {{ r, ..., {items} }}""")
        for at in (0, 1, 62, 63, 64, 65, 127, 128, 255, 256, 299):
            if at >= of:
                continue
            held, bits = _KINDS[at % 3][1][0]
            chosen, named = {}, {}
            for rule in _RULES:
                fields = Fields(rule == "aper")
                _place(fields, at)
                named[rule] = fields.octets()
                _in_type(fields, bits)
                chosen[rule] = fields.octets()
            rows += [(f"C{of}", (f"a{at}", held), chosen), (f"E{of}", at + 1, named)]
    _hold(types, rows, ("C66", "E66"))


def test_a_number_that_seven_bits_hold_has_no_longer_form():
    """11.6.1 and 11.9.3.4, which BASIC-PER does not leave to the sender either."""
    types = _types(f"""
      S ::= {_version(0, 64)}
      C ::= CHOICE {{ r NULL, ..., {", ".join(f"a{at} NULL" for at in range(64))} }}
      E ::= ENUMERATED {{ r, ..., {", ".join(f"a{at}" for at in range(64))} }}""")
    number = "1 1 | 00000001 00111111"  # 63
    longer = {
        "S": f"1 1 | 01000000 1{'0' * 63} | 00000001 10000000",
        "C": f"{number} | 00000001 00000000",
        "E": number,
    }
    refused = []
    for rule in (*_RULES, "buper", "baper"):
        aligned = rule.endswith("aper")
        refused += [(root, rule, in_octets(fields, aligned)) for root, fields in longer.items()]
    by_hand(types, [], refused=refused, level="-O0")


#: What a SEQUENCE has so many of, and the octets of ALIGNED PER where the first alone is there, worked by hand.
_MANY = (
    ("r", 65535, b"\x80" + bytes(8191)),
    ("r", 65536, b"\xc4\x80" + bytes(8191) + b"\x00"),
    ("a", 16383, b"\xc0\xbf\xff\x80" + bytes(2047) + b"\x01\x00"),
    ("a", 16384, b"\xc0\xc1\x80" + bytes(2047) + b"\x00\x01\x00"),
)


def test_bits_of_many_components_are_sent_in_fragments():
    """19.3, 19.8 and 11.9.3.8: a preamble of 64K bits, one less, and a bitmap of 16K."""
    for name, many, first in _MANY:
        lines = ", ".join(f"{name}{at} NULL OPTIONAL" for at in range(many))
        kind = _types(f"S ::= SEQUENCE {{ {'..., ' * (name == 'a')}{lines} }}")["S"]
        for there in ((0,), (many - 1,), range(3, many, 1000)):
            value, bits = {f"{name}{at}": NULL for at in there}, [None] * many
            for at in there:
                bits[at] = ""
            each = _each(bits, None) if name == "r" else _each([], bits)
            assert there != (0,) or each["aper"] == first, (name, many, each["aper"][:9].hex())
            for rule, octets in each.items():
                where = (name, many, len(there), rule)
                assert tool.encode(kind, value, rule) == octets, where
                assert tool.decode(kind, octets, rule) == value, where
