"""An extensible type's additions, in one version and between two, on every encoding rule.

X.680 25.13 and 25.15 say which additions a value may have: a mandatory one brings every mandatory one before it, and a
version bracket comes whole or not at all. Clause 7 has a system of one version read what another wrote, 25.6 and 52.7
say where an addition this version does not know can stand, and X.691 21 and 23.2 and X.696 18.2 say in which order a
SET's components and a CHOICE's alternatives go once there are additions. Each rule is stated here a second time, by a
table or by a few lines that use nothing of `bcir.asn1`, and every rail is held to the statement: BER, DER, PER in both
variants, OER, XER, JER and GSER as the oracle interprets them, and the C the generator writes.

The octets below are worked by hand from X.690, X.691 and X.696 (02/2021); asn1c numbers the CHOICEs' alternatives as
they do.
"""

from __future__ import annotations

import copy
import itertools
import pickle
import random
import re
from dataclasses import replace

from bcir.asn1 import cgen, generate, tool
from bcir.asn1.admit import same_value
from bcir.asn1.cgen_der import DER
from bcir.asn1.codec import NULL, Strictness
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.oer import decode_oer, encode_oer
from bcir.asn1.per import PerVariant, decode_per, encode_per
from bcir.asn1.schema import Choice, Contained, Sequence, SequenceOf, Set, SetOf, flat_components
from bcir.asn1.tags import Asn1Error
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.frontends.asn1 import compile_module
from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec


def _types(definitions: dict[str, str], tags: str = "AUTOMATIC TAGS") -> dict:
    return compile_module(_text(definitions, tags), "additions").module.types


def _text(definitions: dict[str, str], tags: str = "AUTOMATIC TAGS") -> str:
    lines = "\n".join(f"{name} ::= {body}" for name, body in definitions.items())
    return f"M DEFINITIONS {tags} ::= BEGIN\n{lines}\nEND"


#: Each rule's encoder and decoder; BER reads what DER writes.
_RULES = {
    "coer": (encode_oer, lambda kind, data: decode_oer(kind, data)),
    "uper": (encode_per, lambda kind, data: decode_per(data, kind)),
    "aper": (
        lambda kind, value: encode_per(kind, value, variant=PerVariant.ALIGNED),
        lambda kind, data: decode_per(data, kind, variant=PerVariant.ALIGNED),
    ),
    "der": (
        lambda kind, value: encode_tlv(kind.encode(value)),
        lambda kind, data: kind.decode(decode_one(data), strictness=Strictness.DER),
    ),
    "ber": (
        lambda kind, value: encode_tlv(kind.encode(value)),
        lambda kind, data: kind.decode(decode_one(data), strictness=Strictness.BER),
    ),
    "xer": (
        lambda kind, value: encode_xer(kind, value, name="T", rules=XerRules.BASIC),
        lambda kind, data: decode_xer(data, kind, name="T", rules=XerRules.BASIC),
    ),
    "cxer": (
        lambda kind, value: encode_xer(kind, value, name="T"),
        lambda kind, data: decode_xer(data, kind, name="T"),
    ),
    "jer": (encode_jer, lambda kind, data: decode_jer(data, kind)),
    "gser": (encode_gser, lambda kind, data: decode_gser(data, kind)),
}


def _tried(call, *args, **named):
    try:
        return True, call(*args, **named)
    except Asn1Error as refusal:
        return False, refusal


# --- 25.13, 25.15: the additions a value may have -------------------------------------------------------------------------

#: Types of additions in every arrangement. Beside each is the same type with every addition OPTIONAL and one more, `x`,
#: that only this second type knows: what it writes, legal or not, is what a decoder is held to. PER and OER write a
#: version bracket as one addition, the SEQUENCE of its members (X.691 19.9, X.696 16.5.3), so for them there is a third,
#: with each bracket so written out, which can lack one bracket and have a later one. The DEFAULT is a number Python has
#: no one object for: a value at it is equal to the component's own and is another object, as a caller's is.
_VERSIONS = {
    "T1": (
        "SEQUENCE { a INTEGER, ..., b INTEGER, c INTEGER }",
        "SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, c INTEGER OPTIONAL, x INTEGER OPTIONAL }",
    ),
    "T2": (
        "SEQUENCE { a INTEGER, ..., b INTEGER, c INTEGER OPTIONAL, d INTEGER, e INTEGER DEFAULT 70000, ..., z INTEGER }",
        "SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, c INTEGER OPTIONAL, d INTEGER OPTIONAL, "
        "e INTEGER DEFAULT 70000, x INTEGER OPTIONAL, ..., z INTEGER }",
    ),
    "T3": (
        "SEQUENCE { a INTEGER, ..., [[ b INTEGER, c INTEGER OPTIONAL ]], [[ d INTEGER OPTIONAL, e INTEGER DEFAULT 70000 ]], "
        "[[ f INTEGER, g INTEGER ]], h INTEGER OPTIONAL }",
        "SEQUENCE { a INTEGER, ..., [[ b INTEGER OPTIONAL, c INTEGER OPTIONAL ]], "
        "[[ d INTEGER OPTIONAL, e INTEGER DEFAULT 70000 ]], [[ f INTEGER OPTIONAL, g INTEGER OPTIONAL ]], "
        "h INTEGER OPTIONAL, x INTEGER OPTIONAL }",
        "SEQUENCE { a INTEGER, ..., g1 SEQUENCE { b INTEGER, c INTEGER OPTIONAL } OPTIONAL, "
        "g2 SEQUENCE { d INTEGER OPTIONAL, e INTEGER DEFAULT 70000 } OPTIONAL, "
        "g3 SEQUENCE { f INTEGER, g INTEGER } OPTIONAL, h INTEGER OPTIONAL, x INTEGER OPTIONAL }",
    ),
    "T4": (
        "SET { a INTEGER, ..., b INTEGER, [[ c INTEGER, d INTEGER OPTIONAL ]], e INTEGER }",
        "SET { a INTEGER, ..., b INTEGER OPTIONAL, [[ c INTEGER OPTIONAL, d INTEGER OPTIONAL ]], e INTEGER OPTIONAL, "
        "x INTEGER OPTIONAL }",
        "SET { a INTEGER, ..., b INTEGER OPTIONAL, g1 SEQUENCE { c INTEGER, d INTEGER OPTIONAL } OPTIONAL, "
        "e INTEGER OPTIONAL, x INTEGER OPTIONAL }",
    ),
    "T5": (
        "SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, c INTEGER DEFAULT 70000 }",
        "SEQUENCE { a INTEGER, ..., b INTEGER OPTIONAL, c INTEGER DEFAULT 70000, x INTEGER OPTIONAL }",
    ),
    "T6": (
        "SEQUENCE { ..., b INTEGER }",
        "SEQUENCE { ..., b INTEGER OPTIONAL, x INTEGER OPTIONAL }",
    ),
}
_WHOLE_BRACKETS = ("coer", "uper", "aper")

#: The additions of each, in order: the name, whether it is mandatory, its DEFAULT, and the bracket it is in (0: none).
_ADDITIONS = {
    "T1": (("b", True, None, 0), ("c", True, None, 0)),
    "T2": (
        ("b", True, None, 0),
        ("c", False, None, 0),
        ("d", True, None, 0),
        ("e", False, 70000, 0),
    ),
    "T3": (
        ("b", True, None, 1),
        ("c", False, None, 1),
        ("d", False, None, 2),
        ("e", False, 70000, 2),
        ("f", True, None, 3),
        ("g", True, None, 3),
        ("h", False, None, 0),
    ),
    "T4": (("b", True, None, 0), ("c", True, None, 1), ("d", False, None, 1), ("e", True, None, 0)),
    "T5": (("b", False, None, 0), ("c", False, 70000, 0)),
    "T6": (("b", True, None, 0),),
}


def _legal(name: str, value: dict, later: bool) -> bool:
    """Whether a value may have the additions it has, `later` where one this version does not know follows them.

    What is there is what is not at its DEFAULT. A mandatory addition that is lacking lacks its whole bracket, and in a
    SEQUENCE everything after it; a SET's additions are in no order a value could follow (X.680 27.4), so there it is
    the bracket alone."""
    additions, ordered = _ADDITIONS[name], name != "T4"
    there = {n for n, _m, default, _g in additions if n in value and value[n] != default}
    for at, (missing, mandatory, _default, bracket) in enumerate(additions):
        if not mandatory or missing in value:
            continue
        for after, (other, _m, _d, group) in enumerate(additions):
            if other in there and (bracket and group == bracket or ordered and after > at):
                return False
        if later and ordered:
            return False
    return True


def _written_by_cxer(name: str, value: dict, later: bool) -> bool:
    """Whether CXER of some version of the type has the additions of `value` as they are here: X.693 9.5 and 9.6.3 have an
    element for each that has a DEFAULT, at it too, but one that is no component of the value is not there.

    A version has the additions of the ones before it and one addition or bracket more. What its sender has not from an
    earlier one it writes: the bracket of a mandatory addition that is lacking is not there, nor in a SEQUENCE what is
    after it (25.13, 25.15), and of every other bracket all that is neither OPTIONAL nor lacking is."""
    units: list[list[tuple]] = []
    for addition in _ADDITIONS[name]:
        if units and addition[3] and units[-1][0][3] == addition[3]:
            units[-1].append(addition)
        else:
            units.append([addition])

    def writes(version: list[list[tuple]]) -> bool:
        lacking = False
        for unit in version:
            names = {n for n, *_ in unit}
            misses = any(mandatory and n not in value for n, mandatory, *_ in unit)
            if misses or (lacking and name != "T4"):
                lacking = True
                if names & set(value):
                    return False
            elif any(default is not None and n not in value for n, _m, default, _g in unit):
                return False
        known = {n for unit in version for n, *_ in unit}
        return not any(n in value and n not in known for n, *_ in _ADDITIONS[name])

    if later:  # which is after all of them
        return _legal(name, value, later) and writes(units)
    return any(writes(units[:count]) for count in range(len(units) + 1))


def _values(name: str, root: list[str]):
    """The values of a type with each of its additions absent, there, and at its DEFAULT where it has one."""
    additions = _ADDITIONS[name]
    for states in itertools.product(("absent", "there", "default"), repeat=len(additions)):
        value = {r: 7 for r in root}
        for (addition, _m, default, _g), state in zip(additions, states, strict=True):
            if state == "default" and default is None:
                break
            if state != "absent":
                value[addition] = default if state == "default" else 9
        else:
            yield value


def _root(kind) -> list[str]:
    return [c.name for c in kind.components if not c.extension]


def _relaxed(name: str) -> dict:
    """For each rule, the type that writes what `name` may not have, and its form of a value of `name`'s."""
    flat = _types({name: _VERSIONS[name][1]})[name]
    whole = _types({name: _VERSIONS[name][-1]})[name]

    def bracketed(value: dict) -> dict:
        out = dict(value)
        for addition, _mandatory, default, bracket in _ADDITIONS[name]:
            if bracket and addition in out and (member := out.pop(addition)) != default:
                out.setdefault(f"g{bracket}", {})[addition] = member
        return out

    out = {rule: (whole, bracketed) if rule in _WHOLE_BRACKETS else (flat, dict) for rule in _RULES}
    # CXER writes a DEFAULT, so what is there and what is not is told by a type that has none.
    plain = _VERSIONS[name][1].replace("DEFAULT 70000", "OPTIONAL")
    return out | {"cxer": (_types({name: plain})[name], dict)}


def test_every_rule_holds_a_values_additions_to_the_ones_before_them():
    """Every subset of six types' additions, encoded and decoded, against `_legal`, and under CXER, which is one text of
    a value for each version of the type, against `_written_by_cxer`."""
    held = {}
    for name, (own, *_) in _VERSIONS.items():
        kind, relaxed = _types({name: own})[name], _relaxed(name)
        for value in _values(name, _root(kind)):
            for later in (False, True):
                legal = _legal(name, value, later)
                other = dict(value, x=3) if later else value
                for rule, (encode, decode) in _RULES.items():
                    if not later and rule != "ber":
                        taken, said = _tried(encode, kind, value)
                        assert taken == legal, (name, rule, "encode", value, said)
                        held["encoded", legal] = held.get(("encoded", legal), 0) + 1
                    if later and rule == "gser":
                        continue  # RFC 3641 has a value of a type both sides know
                    wide, form = relaxed[rule]
                    written, octets = _tried(encode, wide, form(other))
                    if not written:  # half a bracket, which PER and OER have no octets for
                        assert not legal and rule in _WHOLE_BRACKETS, (name, rule, other, octets)
                        continue
                    taken, said = _tried(decode, kind, octets)
                    want = _written_by_cxer(name, value, later) if rule == "cxer" else legal
                    assert taken == want, (name, rule, "decode", other, said)
                    held["decoded", want] = held.get(("decoded", want), 0) + 1
    assert held == _HELD, held


#: How many of them, by what was done and whether the value is legal: 244 values, each encoded by eight rules, and read
#: by nine and, with an unknown addition after them, by eight, but for the 744 encodings PER and OER have no octets for.
_HELD = {
    ("encoded", True): 584,
    ("encoded", False): 1368,
    ("decoded", True): 1031,
    ("decoded", False): 2373,
}


def _generated_additions(name: str) -> int:
    """The same subsets through the generated codec of the type `name`, its answers told by its status."""
    own = _VERSIONS[name][0]
    kind, relaxed = _types({name: own})[name], _relaxed(name)
    defaults = {n: d for n, _m, d, _g in _ADDITIONS[name] if d is not None}
    values = []
    for value in _values(name, _root(kind)):
        value = {**defaults, **value}  # the C value always holds a DEFAULT component
        if value not in values:
            values.append(value)
    lines, answers = [], []
    for index, value in enumerate(values):
        for rule in ("coer", "uper", "aper", "der"):
            legal = _legal(name, value, False)
            lines.append(f"enc {rule} {index}")
            answers.append("OK " + _RULES[rule][0](kind, value).hex() if legal else "ERR 4")
        for later in (False, True):
            legal, other = _legal(name, value, later), dict(value, x=3) if later else value
            for rule in ("coer", "uper", "aper", "der", "ber"):
                encode, (wide, form) = _RULES[rule][0], relaxed[rule]
                written, octets = _tried(encode, wide, form(other))
                if not written:
                    continue
                lines.append(
                    f"dec { {'der': 'der!', 'ber': 'der'}.get(rule, rule) } {_ARENA} {octets.hex() or '-'}"
                )
                if not legal:
                    answers.append("ERR 3")  # malformed, whatever a later version has to say
                elif rule == "der" and later:
                    answers.append(
                        "ERR 5"
                    )  # DER's one encoding of a value holds the addition this codec cannot keep
                else:
                    answers.append(("OK", encode(kind, value).hex()))
    run = _schema_codec(_text({name: own}), name, [cgen.COER, cgen.UPER, cgen.APER, DER], values)
    if run is None:
        return 0
    for line, got, want in zip(lines, run(lines), answers, strict=True):
        if isinstance(want, tuple):
            words = got.split()
            assert (words[0], words[-1]) == want, (name, line, got, want)
        else:
            assert got == want, (name, line, got, want)
    return len(lines)


def test_the_generated_codec_holds_a_sequences_additions_to_the_ones_before_them():
    assert _generated_additions("T1") in (0, 56)
    assert _generated_additions("T2") in (0, 224)


def test_the_generated_codec_holds_a_brackets_additions_to_the_ones_before_them():
    assert _generated_additions("T3") in (0, 1312)


def test_the_generated_codec_holds_a_sets_additions_to_the_ones_before_them():
    assert _generated_additions("T4") in (0, 200)
    assert _generated_additions("T5") in (0, 56)
    assert _generated_additions("T6") in (0, 28)


# --- clause 7: one version reads another ------------------------------------------------------------------------------------

_FIRST = {
    "Item": "SEQUENCE { n INTEGER (0..255), ... }",
    "Flat": "SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, ... }",
    "Split": "SEQUENCE { a INTEGER (0..7), ..., ..., z OCTET STRING (SIZE (2)) }",
    "Known": "SEQUENCE { a INTEGER, ..., k INTEGER (0..7), ..., z BOOLEAN }",
    "Members": "SET { a INTEGER, b BOOLEAN, ... }",
    "Nested": "SEQUENCE { items SEQUENCE OF Item, one Item OPTIONAL, pick CHOICE { i Item, n NULL }, ... }",
    "Empty": "SEQUENCE { ... }",
}
_SECOND = {
    "Item": "SEQUENCE { n INTEGER (0..255), ..., m UTF8String, [[ p NULL, q INTEGER OPTIONAL ]] }",
    "Flat": "SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, ..., c SEQUENCE OF INTEGER, d BIT STRING OPTIONAL }",
    "Split": "SEQUENCE { a INTEGER (0..7), ..., k INTEGER, [[ l BOOLEAN, m Item ]], ..., z OCTET STRING (SIZE (2)) }",
    "Known": "SEQUENCE { a INTEGER, ..., k INTEGER (0..7), l SET OF INTEGER, m ENUMERATED { x, y }, ..., z BOOLEAN }",
    "Members": "SET { a INTEGER, b BOOLEAN, ..., c Item, [[ d REAL, e INTEGER DEFAULT 3 ]] }",
    "Nested": "SEQUENCE { items SEQUENCE OF Item, one Item OPTIONAL, pick CHOICE { i Item, n NULL }, ..., w Item }",
    "Empty": "SEQUENCE { ..., a INTEGER, b Item }",
}


def _projection(kind, value):
    """What `kind`, the older version, has of a newer version's value."""
    if isinstance(kind, (Sequence, Set)):
        return {
            c.name: _projection(c.type, value[c.name]) for c in kind.components if c.name in value
        }
    if isinstance(kind, (SequenceOf, SetOf)):
        return [_projection(kind.element, item) for item in value]
    if isinstance(kind, Choice):
        name, inner = value
        return name, _projection(next(a.type for a in kind.alternatives if a.name == name), inner)
    return value


def test_an_older_version_reads_a_newer_ones_values_and_the_reverse():
    """Each rule over random values of the newer types: the older version has its own components of them and passes over
    the rest, at any depth. The newer version reads an older one's values as they are, with no addition but those that
    have a DEFAULT: an absent one is that value (25.12), in a bracket left out whole too."""
    first, second = _types(_FIRST), _types(_SECOND)
    rng = random.Random(1961)
    seen = 0
    for name in _FIRST:
        for _ in range(12):
            value = generate.random_value(second[name], rng)
            older = generate.random_value(first[name], rng)
            for rule, (encode, decode) in _RULES.items():
                if rule == "gser":
                    continue
                got = decode(first[name], encode(second[name], value))
                want = _projection(first[name], value)
                assert same_value(first[name], got, want), (name, rule, value, got, want)
                back = decode(second[name], encode(first[name], older))
                filled = {c.name for c in flat_components(second[name].components) if c.has_default}
                assert filled <= set(back), (name, rule, older, back)
                assert same_value(first[name], _projection(first[name], back), older), (
                    name,
                    rule,
                    older,
                    back,
                )
                seen += 1
    assert seen == 12 * 8 * len(_FIRST), seen


# --- 25.6, 52.7: where an addition this version does not know can stand ---------------------------------------------------

_PLACES = {
    "Last": "SEQUENCE { a INTEGER, b BOOLEAN, ... }",
    "Mid": "SEQUENCE { a [0] INTEGER, ..., ..., b [5] BOOLEAN }",
    "After": "SEQUENCE { a [0] INTEGER, ..., x [3] INTEGER, ..., b [5] BOOLEAN }",
    "Closed": "SEQUENCE { a INTEGER, b BOOLEAN }",
    "Any": "SET { a INTEGER, b BOOLEAN, ... }",
}

#: A type, its contents, and what BER and DER say of them: True (read, the addition passed over) or False (refused).
_STANDS = (
    ("Last", "800105 8101ff 820107", True, True),  # at the marker, which ends the type
    ("Last", "800105 820107 8101ff", False, False),  # between two components of the root
    ("Last", "820107 800105 8101ff", False, False),
    ("Closed", "800105 8101ff 820107", False, False),  # no marker, no addition
    ("Mid", "800105 810107 8501ff", True, True),
    ("Mid", "800105 8501ff 860107", False, False),  # after the second root
    ("After", "800105 830107 840107 8501ff", True, True),
    ("After", "800105 810107 830107 8501ff", False, False),  # before an addition this version knows
    ("After", "800105 830107 8501ff 860107", False, False),
    ("Any", "800105 8101ff 820107", True, True),
    # a SET is in any order, and in DER's by tag (X.690 10.3)
    ("Any", "820107 800105 8101ff", True, False),
    ("Any", "820107", False, False),  # and lacks a and b
    ("Last", "800105 8101ff a205 020107 0500", True, True),
    # an unknown one is still a whole encoding
    ("Last", "800105 8101ff a204 020507 05", False, False),
    ("Last", "800105 8101ff a280 020107 0000", True, False),  # and under DER a DER one: definite,
    ("Last", "800105 8101ff 82810107", True, False),  # of the shortest length,
    ("Last", "800105 8101ff a203 010101", True, False),  # and its TRUE FF where its tag tells
    # b is not OPTIONAL, so after it any tag may stand (25.6)
    ("Last", "800105 8101ff 800107", True, True),
    ("Any", "800105 8101ff 800107", False, False),  # but not in a SET, whose tags all differ (27.3)
)


def _read(kind, octets: bytes, strictness: Strictness):
    return kind.decode(decode_one(octets), strictness=strictness)


def _framed(name: str, contents: str) -> str:
    octets = "".join(contents.split())
    return f"{'31' if name == 'Any' else '30'}{len(octets) // 2:02x}{octets}"


def test_an_unknown_addition_stands_where_additions_do():
    """The front end counts the components after a second marker. A type written in the model need not: the additions it
    names tell where a later version's go."""
    kinds = _types(_PLACES)
    assert kinds["Mid"].trailing == kinds["After"].trailing == 1
    kinds["Uncounted"] = replace(kinds["After"], trailing=0)
    uncounted = tuple(("Uncounted", *row[1:]) for row in _STANDS if row[0] == "After")
    for name, contents, ber, der in _STANDS + uncounted:
        octets = bytes.fromhex(_framed(name, contents))
        for strictness, want in ((Strictness.BER, ber), (Strictness.DER, der)):
            taken, said = _tried(_read, kinds[name], octets, strictness)
            assert taken == want, (name, contents, strictness.name, said)
            assert not taken or (said["a"], said["b"]) == (5, True), (name, contents, said)


def test_the_generated_codec_passes_over_an_unknown_addition_where_it_stands():
    """BER reads past it, or says that the encoding is malformed (3) or truncated (2). DER's one encoding of the value
    holds the addition, for which the C value has no place, so of whatever BER reads this rule says that it is over its
    limits (5): the codec cannot tell a DER one from another."""
    value = {"After": {"a": 5, "x": 7, "b": True}}
    for name in _PLACES:
        mine = [row for row in _STANDS if row[0] == name]
        run = _schema_codec(_text(_PLACES), name, [DER], [value.get(name, {"a": 5, "b": True})])
        if run is None:
            return
        lines = [
            f"dec {r} {_ARENA} {_framed(name, c)}"
            for _n, c, _b, _d in mine
            for r in ("der", "der!")
        ]
        got = iter(run(lines))
        for _name, contents, ber, _der in mine:
            lenient, strict = next(got), next(got)
            if ber:
                assert lenient.startswith("OK ") and strict == "ERR 5", (
                    name,
                    contents,
                    lenient,
                    strict,
                )
            else:
                assert lenient == strict and strict in ("ERR 2", "ERR 3"), (
                    name,
                    contents,
                    lenient,
                    strict,
                )


#: X.680 25.6 with 52.7: an unknown addition carries none of the tags of the OPTIONAL run before it, or a decoder of the
#: next version would take it for one of them. asn1c's compiler tests have these encodings (check-213), the first three
#: malformed. The types are by hand.
_RUN = {"V": "SEQUENCE { a [1] OCTET STRING OPTIONAL, b [4] OCTET STRING OPTIONAL, c CHOICE { c1 [2] INTEGER, "
             "c2 [3] INTEGER } OPTIONAL, ... }"}  # fmt: skip
_AFTER_A_RUN = (
    ("810100 810100", False),
    ("810100 810100 850100", False),
    ("810100 840100 820100 810100", False),
    ("810100 840100 820100 840100", False),
    ("810100 840100 820100 830100", False),
    ("810100 840100", True),
    ("810100 850100", True),
    # past the first unknown one a tag of the run is a later version's
    ("810100 850100 810100 840100", True),
    ("850100", True),
)


def test_the_first_unknown_addition_is_told_from_the_optional_run_before_it():
    kind = _types(_RUN, "IMPLICIT TAGS")["V"]
    for contents, legal in _AFTER_A_RUN:
        octets = bytes.fromhex(_framed("V", contents))
        for strictness in (Strictness.BER, Strictness.DER):
            taken, said = _tried(_read, kind, octets, strictness)
            assert taken == legal, (contents, strictness.name, said)
    run = _schema_codec(_text(_RUN, "IMPLICIT TAGS"), "V", [DER], [{"a": b"\0"}])
    if run is None:
        return
    for (contents, legal), got in zip(
        _AFTER_A_RUN,
        run([f"dec der {_ARENA} {_framed('V', c)}" for c, _ in _AFTER_A_RUN]),
        strict=True,
    ):
        assert got.startswith("OK" if legal else "ERR 3"), (contents, got)


def test_an_unknown_member_of_a_text_encoding():
    """JER's object members are in any order under BASIC-JER and in the type's under CANONICAL-JER; an XML element of a
    SEQUENCE is in the type's order under both. An unknown one is passed over where an addition could be, and refused
    of a type with no marker."""
    kinds = _types(_PLACES)
    rows = (
        ("Last", '{"a":5,"b":true,"x":7}', True, True),
        ("Last", '{"a":5,"b":true,"a":7}', False, False),
        ("Last", '{"a":5,"x":7,"b":true}', True, False),
        ("Mid", '{"a":5,"x":7,"b":true}', True, True),
        ("Closed", '{"a":5,"b":true,"x":7}', False, False),
        ("Any", '{"a":5,"b":true,"x":7}', True, True),
        ("Last", "<T><a>5</a><b><true/></b><x>7</x></T>", True, True),
        ("Last", "<T><a>5</a><x>7</x><b><true/></b></T>", False, False),
        ("Any", "<T><a>5</a><b><true/></b><a>7</a></T>", False, False),
        ("Mid", "<T><a>5</a><x>7</x><b><true/></b></T>", True, True),
        ("Closed", "<T><a>5</a><b><true/></b><x>7</x></T>", False, False),
        ("Any", "<T><x>7</x><b><true/></b><a>5</a></T>", True, False),
        ("Any", "<T><a>5</a><b><true/></b><x>7</x></T>", True, True),
    )
    for name, text, basic, canonical in rows:
        for rules, want in (("BASIC", basic), ("CANONICAL", canonical)):
            kind, octets = kinds[name], text.encode()
            if text.startswith("{"):
                taken, said = _tried(decode_jer, octets, kind, rules=JerRules[rules])
            else:
                taken, said = _tried(decode_xer, octets, kind, name="T", rules=XerRules[rules])
            assert taken == want, (name, text, rules, said)
            assert not taken or said == {"a": 5, "b": True}, (name, text, said)


def test_an_unknown_alternative_or_item_is_told_by_name():
    """An alternative or an enumeration item a newer version added has no name here, and no rail has a value for one
    yet but the rules that carry an ENUMERATED's number, which they hand on, and XER, whose element says its own name
    (X.693 8.6.3, 8.6.4)."""
    old = _types({"C": "CHOICE { a INTEGER, ... }", "E": "ENUMERATED { a, ... }"})
    new = _types({"C": "CHOICE { a INTEGER, ..., k INTEGER }", "E": "ENUMERATED { a, ..., k }"})
    values = {"C": ("k", 7), "E": 1}
    known = {("E", rule): 1 for rule in ("coer", "der", "ber")}
    known |= {
        (name, rule): said
        for rule in ("xer", "cxer")
        for name, said in (("C", ("k", "<k>7</k>")), ("E", "k"))
    }
    for (name, value), (rule, (encode, decode)) in itertools.product(
        values.items(), _RULES.items()
    ):
        if rule == "gser":
            continue
        taken, said = _tried(decode, old[name], encode(new[name], value))
        if (name, rule) in known:
            assert taken and said == known[name, rule], (name, rule, said)
        else:
            assert not taken, (name, rule, said)
            assert any(
                w in str(said)
                for w in (
                    "unknown to this version",
                    "a newer version added",
                    "matches no alternative",
                    "is not an enum",
                )
            ), (name, rule, said)


# --- X.691 21, 23.2; X.696 18.2: the order additions leave -----------------------------------------------------------------

_ORDERED = {
    # c, d, e and f are additions, in their own order after the root's, which is sorted
    "S": "SET { a [5] INTEGER (0..255), b [1] BOOLEAN, ..., c [6] BOOLEAN, [[ d [7] BOOLEAN, e [8] INTEGER (0..255) ]], "
         "f [9] INTEGER (0..255) }",
    # b stands where the smallest tag of its root puts it: [4], after a's [3], and not z's [1]
    "N": "SET { a [3] INTEGER (0..255), b CHOICE { x [9] BOOLEAN, y [4] BOOLEAN, ..., z [1] BOOLEAN } }",
    # the root's alternatives are numbered by tag, b before a, and the additions as they are written
    "Q": "CHOICE { a [3] INTEGER (0..255), b [0] BOOLEAN, ..., c [4] BOOLEAN, d [6] BOOLEAN }",
    # t ranks by the tag of w, two CHOICEs down, and so before q and p; and y before u, in t
    "A": "SET { p [7] INTEGER, q [2] CHOICE { r [5] INTEGER, s [6] INTEGER }, "
         "t CHOICE { u CHOICE { v [4] INTEGER, x [9] INTEGER }, y CHOICE { w [1] INTEGER } } }",
}  # fmt: skip
#: A value of each with its COER, unaligned PER and aligned PER.
_ORDER = (
    ("S", {"a": 1, "b": True, "c": False, "d": True, "e": 7, "f": 9},
     "80ff010205e0010002ff070109", "c0417010002838001090", "c00105c001000280070109"),
    ("N", {"a": 1, "b": ("x", True)}, "0189ff", "0160", "0160"),
    ("N", {"a": 1, "b": ("z", True)}, "018101ff", "01800180", "01800180"),
    ("Q", ("a", 1), "8301", "4040", "4001"),
    ("Q", ("b", True), "80ff", "20", "20"),
    ("Q", ("c", True), "8401ff", "800180", "800180"),
    ("Q", ("d", True), "8601ff", "810180", "810180"),
    ("A", {"p": 11, "q": ("s", 12), "t": ("y", ("w", 13))}, "8181010d86010c010b", "0086c0430042c0", "00010d80010c010b"),
)  # fmt: skip


def test_the_root_is_sorted_and_the_additions_are_not():
    kinds = _types(_ORDERED, "IMPLICIT TAGS")
    for name, value, *octets in _ORDER:
        for rule, want in zip(("coer", "uper", "aper"), octets, strict=True):
            encode, decode = _RULES[rule]
            assert encode(kinds[name], value).hex() == want, (name, rule, value)
            assert decode(kinds[name], bytes.fromhex(want)) == value, (name, rule, value)
    text = encode_xer(kinds["S"], _ORDER[0][1], name="S").decode()
    assert [text.index(f"<{c}>") for c in "bacdef"] == sorted(
        text.index(f"<{c}>") for c in "bacdef"
    ), text


def test_the_generated_codec_keeps_the_same_order():
    for name in ("S", "N", "Q"):
        mine = [row for row in _ORDER if row[0] == name]
        rules = [cgen.COER, cgen.UPER, cgen.APER]
        run = _schema_codec(_text(_ORDERED, "IMPLICIT TAGS"), name, rules, [row[1] for row in mine])
        if run is None:
            return
        lines = [f"enc {rule} {k}" for k in range(len(mine)) for rule in ("coer", "uper", "aper")]
        assert run(lines) == [f"OK {octets}" for row in mine for octets in row[2:]], name


# --- what a canonical rule compares --------------------------------------------------------------------------------------------
#
# A canonical rule has an absent component for one at its DEFAULT and the elements of a SET OF in the order of their
# encodings (X.690 11.5, 11.6; X.691 19.5, 22.1; X.696 31.8, 31.9). A decoder of an earlier version sees less of a value
# than was sent: with an addition that it passes over, a component differs from its DEFAULT and an element sorts elsewhere
# than what it has read of them does. So it is the octets that arrived that are compared.

#: The two versions of E: what the later one adds is `b`.
_E = "SEQUENCE { a INTEGER (0..7), ... }", "SEQUENCE { a INTEGER (0..7), ..., b INTEGER OPTIONAL }"
_LATE = {"a": 5, "b": 6}
_PLAIN = {"a": 5}

#: Types with a component whose DEFAULT is between `<<` and `>>`, or a list, and values: whether an earlier version's
#: decoder reads what a later one's sender encodes, by hand. The sender writes what it is given, a DEFAULT included, which
#: no canonical sender does: such an encoding is refused by either version.
_SENT = {
    "D": (
        "SEQUENCE { d E <<DEFAULT {a 5}>>, z INTEGER (0..7) }",
        [
            ({"d": _LATE, "z": 1}, True),
            ({"d": _PLAIN, "z": 1}, False),
            ({"d": {"a": 4, "b": 2}, "z": 1}, True),
            ({"z": 1}, True),
        ],
    ),
    "Two": (
        "SEQUENCE { d E <<DEFAULT {a 5}>>, e E <<DEFAULT {a 5}>>, z INTEGER (0..7) }",
        [
            ({"d": _LATE, "e": _PLAIN, "z": 1}, False),
            ({"d": _PLAIN, "e": _LATE, "z": 1}, False),
            ({"d": _LATE, "e": _LATE, "z": 1}, True),
        ],
    ),
    "Members": (
        "SET { d E <<DEFAULT {a 5}>>, z INTEGER (0..7) }",
        [({"d": _LATE, "z": 1}, True), ({"d": _PLAIN, "z": 1}, False)],
    ),
    "Added": (
        "SEQUENCE { z INTEGER (0..7), ..., d E <<DEFAULT {a 5}>> }",
        [({"d": _LATE, "z": 1}, True), ({"d": _PLAIN, "z": 1}, False), ({"z": 1}, True)],
    ),
    # A bracket is there for a member that is not at its DEFAULT, and holds none that is.
    "Bracket": (
        "SEQUENCE { z INTEGER (0..7), ..., [[ d E <<DEFAULT {a 5}>>, y BOOLEAN <<DEFAULT TRUE>> ]] }",
        [
            ({"d": _LATE, "z": 1}, True),
            ({"d": _PLAIN, "z": 1}, False),
            ({"d": _LATE, "y": True, "z": 1}, False),
            ({"d": _LATE, "y": False, "z": 1}, True),
            ({"d": _PLAIN, "y": False, "z": 1}, False),
            ({"y": False, "z": 1}, True),
        ],
    ),
    "Mixed": (
        "SEQUENCE { z INTEGER (0..7), ..., [[ d E <<DEFAULT {a 5}>>, y BOOLEAN ]] }",
        [
            ({"d": _LATE, "y": True, "z": 1}, True),
            ({"d": _PLAIN, "y": True, "z": 1}, False),
            ({"y": True, "z": 1}, True),
        ],
    ),
    # The addition may be at any depth of the DEFAULT: in a component, a list, an alternative or an open type.
    "Deep": (
        "SEQUENCE { o SEQUENCE { d E, k BOOLEAN OPTIONAL } <<DEFAULT {d {a 5}}>>, z INTEGER (0..7) }",
        [({"o": {"d": _LATE}, "z": 1}, True), ({"o": {"d": _PLAIN}, "z": 1}, False)],
    ),
    "List": (
        "SEQUENCE { l SEQUENCE OF E <<DEFAULT {{a 5}, {a 6}}>>, z INTEGER (0..7) }",
        [
            ({"l": [_LATE, {"a": 6}], "z": 1}, True),
            ({"l": [_PLAIN, {"a": 6}], "z": 1}, False),
            ({"l": [_PLAIN, {"a": 6, "b": 1}], "z": 1}, True),
        ],
    ),
    "Pick": (
        "SEQUENCE { c CHOICE { p NULL, q E } <<DEFAULT q:{a 5}>>, z INTEGER (0..7) }",
        [
            ({"c": ("q", _LATE), "z": 1}, True),
            ({"c": ("q", _PLAIN), "z": 1}, False),
            ({"c": ("p", NULL), "z": 1}, True),
        ],
    ),
    "Open": (
        "SEQUENCE { f F <<DEFAULT {id 1, v E : {a 5}}>>, z INTEGER (0..7) }",
        [
            ({"f": {"id": 1, "v": Contained(_LATE)}, "z": 1}, True),
            ({"f": {"id": 1, "v": Contained(_PLAIN)}, "z": 1}, False),
            ({"f": {"id": 2, "v": Contained(True)}, "z": 1}, True),
        ],
    ),
    # In the order of what is sent, `{a 2}` comes before `{a 1, b 5}`, which sorts first by what is left of it.
    "Set": ("SET OF E", [([{"a": 2}, {"a": 1, "b": 5}], True), ([{"a": 0}, {"a": 7}], True)]),
    "Same": ("SET OF E", [([{"a": 1, "b": 5}, {"a": 1, "b": 9}, {"a": 1}], True)]),
    "Picks": (
        "SET OF CHOICE { p NULL, q E }",
        [([("q", {"a": 3}), ("q", {"a": 1, "b": 1}), ("p", NULL)], True)],
    ),
}  # fmt: skip


def _sent(name: str) -> tuple[str, str, str]:
    """The modules of `name` in the earlier version, in the later one, and in the later one with OPTIONAL for each DEFAULT:
    a sender that writes a component at its DEFAULT too."""
    body = _SENT[name][0]
    earlier, later = (
        f"""M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
KLT ::= CLASS {{ &id INTEGER UNIQUE, &Type }}
E ::= {of}
S KLT ::= {{ {{&id 1, &Type E}} | {{&id 2, &Type BOOLEAN}} }}
F ::= SEQUENCE {{ id KLT.&id ({{S}}), v KLT.&Type ({{S}}{{@.id}}) }}
R ::= {body}
END"""
        for of in _E
    )
    plain = [text.replace("<<", "").replace(">>", "") for text in (earlier, later)]
    return plain[0], plain[1], re.sub("<<.*?>>", "OPTIONAL", later)


def _without_b(value):
    """What the earlier version reads of a value."""
    if isinstance(value, Contained):
        return Contained(_without_b(value.value))
    if isinstance(value, dict):
        return {name: _without_b(inner) for name, inner in value.items() if name != "b"}
    if isinstance(value, list):
        return [_without_b(item) for item in value]
    return (value[0], _without_b(value[1])) if isinstance(value, tuple) else value


_CANONICAL = ("coer", "uper", "aper", "der")


def test_a_canonical_decoder_compares_what_was_sent_and_not_what_it_read_of_it():
    """The basic rules read each of these; so does canonical XER, whose sender writes every component at its DEFAULT."""
    seen = refused = 0
    for name, (_body, rows) in _SENT.items():
        one, two, free = (compile_module(text, name).module.types["R"] for text in _sent(name))
        for value, read in rows:
            for rule in (*_CANONICAL, "boer", "buper", "baper", "ber", "xer", "jer", "cxer"):
                sender = two if rule == "cxer" else free
                octets = tool.encode(sender, value, "der" if rule == "ber" else rule)
                taken, said = _tried(tool.decode, one, octets, rule)
                assert taken == (read or rule not in _CANONICAL), (name, value, rule, said)
                if not taken:
                    assert "DEFAULT" in str(said), (name, rule, said)
                    refused += 1
                    continue
                want = _without_b(value)
                assert same_value(one, want, said, tool.carrier(rule)), (name, value, rule, said)
                seen += 1
    assert (seen, refused) == (344, 52), (seen, refused)


def test_the_octets_of_a_later_versions_message_are_the_ones_worked_by_hand():
    """`{a 2}` is the bits 0 010 and `{a 1, b 5}` 1 001 0000000 1 with the open type `02 01 05`: the first sorts before
    the other, and not before 0 001, all that an earlier version reads of the other."""
    want = {
        ("Set", 0): "310d 3003800102 3006 800101 810105 | 02 29 01 020105 | 02 29 01 020105"
        " | 0102 0002 8001 020780 020105",
        ("D", 0): "300b a006800105810106 810101 | e8 08 10 08 31 | e8 08 020106 20"
        " | 80 8005 020780 020106 01",
        ("D", 1): "3008 a003800105 810101 | a9 | a9 | 80 0005 01",
    }
    for (name, row), hexed in want.items():
        sender = compile_module(_sent(name)[2], name).module.types["R"]
        value = _SENT[name][1][row][0]
        made = [tool.encode(sender, value, rule).hex() for rule in ("der", "uper", "aper", "coer")]
        assert made == ["".join(part.split()) for part in hexed.split("|")], (name, made)


def _generated_compares(*names: str) -> None:
    """The generated decoders read and refuse the same, and write back what the oracle writes of what is read. DER's
    answers `ERR 5` for an addition that it does not know (see above), and both it and BER's keep the octets of an open
    type, which has a type of its own in the other rules' C."""
    for name in names:
        rows = _SENT[name][1]
        one, two, sender = (compile_module(text, name).module.types["R"] for text in _sent(name))
        run = _schema_codec(_sent(name)[0], "R", [cgen.COER, cgen.UPER, cgen.APER, DER])
        if run is None:
            return
        asked = [(rule, value, read) for rule in (*_CANONICAL, "ber") for value, read in rows]
        octets = [
            tool.encode(sender, value, "der" if rule == "ber" else rule)
            for rule, value, _r in asked
        ]
        called = {"der": "der!", "ber": "der"}
        answers = run(
            f"dec {called.get(rule, rule)} {_ARENA} {data.hex()}"
            for (rule, _value, _read_), data in zip(asked, octets)
        )
        for (rule, value, read), data, got in zip(asked, octets, answers):
            if rule == "der" and "'b'" in repr(value) and name != "Open":
                assert got == "ERR 5" or not read and got == "ERR 3", (name, value, rule, got)
            elif rule != "ber" and not read:
                assert got == "ERR 3", (name, value, rule, got)
            else:
                keeps = name == "Open" and rule in called
                own = tool.encode(
                    two if keeps else one,
                    value if keeps else _without_b(value),
                    "der" if rule in called else rule,
                )
                assert got.startswith("OK ") and got.endswith(" " + own.hex()), (
                    name,
                    value,
                    rule,
                    data.hex(),
                    got,
                    own.hex(),
                )


def test_the_generated_codec_compares_what_was_sent_of_a_component():
    _generated_compares("D", "Two", "Members", "Deep")


def test_the_generated_codec_compares_what_was_sent_of_an_addition():
    _generated_compares("Added", "Bracket", "Mixed")


def test_the_generated_codec_compares_what_was_sent_within_a_component():
    _generated_compares("List", "Pick", "Open")


def test_the_generated_codec_compares_what_was_sent_of_a_set_of():
    _generated_compares("Set", "Same", "Picks")


# --- the model ----------------------------------------------------------------------------------------------------------------


def test_what_a_decoder_passes_over_is_no_part_of_the_type():
    """The model says where additions go by `trailing`, the components after a second marker. A type without one is
    the type it always was, whatever reads its text or copies it."""
    kinds = _types(_PLACES)
    assert "trailing" not in repr(kinds["Last"]) and "trailing" not in repr(kinds["Any"])
    for kind in kinds.values():
        for other in (copy.deepcopy(kind), pickle.loads(pickle.dumps(kind))):
            assert repr(other) == repr(kind)
            octets = encode_tlv(other.encode({"a": 5, "b": True}))
            assert kind.decode(decode_one(octets), strictness=Strictness.DER) == {"a": 5, "b": True}
    assert (
        encode_tlv(_types({"T": "SEQUENCE { a NULL, ... }"})["T"].encode({"a": NULL})).hex()
        == "30028000"
    )
