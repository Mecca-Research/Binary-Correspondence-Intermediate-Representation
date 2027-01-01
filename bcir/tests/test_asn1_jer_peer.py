"""A peer that has the octets of a plan's descriptor and nothing else (`asn1_jer_peer`) answers as the JER rail does.

What is asked of both, over the rows of X.697's clauses and over random schemas in two versions with random final encoding
instructions (`asn1_jer_random`): each writes the one text of CANONICAL-JER for a value, reads each other text that X.697
leaves a sender as that value, and refuses the same ones of the texts that are near to an encoding. `decode_jer`,
`decode_bounded` and the C reader of JSON (`runtime/c/bcir_jer.c`) are held to the same texts.
"""

from __future__ import annotations

import functools
import os
import random
import tempfile
from collections import Counter
from typing import NamedTuple

from bcir.asn1.admit import same_value
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.jer import JerInstructions, JerRules, decode_jer, encode_jer
from bcir.asn1.jer_bounded import JerBoundedError, JerErrorCode, JerLimits, decode_bounded
from bcir.asn1.jer_plan import compile_plan
from bcir.asn1.schema import (
    DER,
    Asn1Type,
    Choice,
    Contained,
    Primitive,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    as_contained,
    flat_components,
    resolve,
    string_octets,
)
from bcir.asn1.tags import Asn1Error
from bcir.tests import test_c_jer
from bcir.tests.asn1_jer_peer import Peer, Refused, load, nesting, spelt, tree
from bcir.tests.asn1_jer_random import changed, cut, drawn, whence
from bcir.tests.asn1_random_schemas import known
from bcir.tests.asn1_x697_rows import LATER, NO_SPELLING, ROWS, instructed, types

BASIC, CANONICAL = JerRules.BASIC, JerRules.CANONICAL
_SEEDS = 1500 if os.environ.get("BCIR_THOROUGH") == "1" else 60
#: In 684 the later version has a type first in a component that the earlier one does not have, and then where both do.
_DRAWN = sorted({*range(_SEEDS), 684})
_SMALL = Budget(depth=2, items=2, length=4, bits=12)
#: The reals of a generated value have more digits than the default lets a number have.
_WIDE = JerLimits(integer_digits=2000, number_bytes=4000)


def _peer(kind: Asn1Type, instructions: JerInstructions | None) -> Peer:
    plan = compile_plan(kind, module="M", type_name="T", instructions=instructions)
    return Peer(plan.serialize())


class _Case(NamedTuple):
    seed: int
    notation: str
    kind: Asn1Type
    instructions: JerInstructions
    peer: Peer
    values: list
    #: The earlier version of the type and its peer, of a later one.
    earlier: Asn1Type | None
    earlier_peer: Peer | None

    def said(self, *what) -> str:
        return "\n".join(map(str, (f"seed {self.seed}", self.notation, *what)))


@functools.cache
def _cases() -> tuple[_Case, ...]:
    cases: list[_Case] = []
    for seed in _DRAWN:
        r = random.Random(seed)
        one = drawn(r)
        before: tuple = (None, None)
        for notation, kind in zip(one.notation, one.kinds):
            values = []
            for _ in range(3):
                try:
                    value = random_value(kind, r, budget=_SMALL, octets=None)
                except GenerationRefused:
                    continue
                values.append(known(kind, value))
            peer = _peer(kind, one.instructions)
            cases.append(_Case(seed, notation, kind, one.instructions, peer, values, *before))
            before = kind, peer
    return tuple(cases)


def _answer(read, *args, **options):
    """What `read` gives, in a list, or None where it refuses."""
    try:
        return [read(*args, **options)]
    except (Asn1Error, Refused, UnicodeDecodeError):
        return None


# --- the clauses -------------------------------------------------------------------------------------


def test_the_peer_answers_each_row_of_x697_as_the_clauses_do():
    planned = 0
    for row in (*ROWS, *LATER, *NO_SPELLING):
        named = types(row.body)
        kind, instructions = named["T"], instructed(named, row.at)
        try:
            peer = _peer(kind, instructions)
        # 41: a table has not what a value beside an open type tells.
        except JerBoundedError as error:
            assert "41 encodes an open type" in str(error), (row, error)
            continue
        planned += 1
        if row in LATER:
            got = peer.read(row.text)
            assert same_value(kind, got, row.read) and peer.canonical(row.text), (row, got)
            continue
        if row in NO_SPELLING:
            got = peer.read(row.text)
            assert same_value(kind, got, row.value) and not peer.canonical(row.text), (row, got)
            continue
        value = known(kind, as_contained(kind, row.value, DER))
        assert peer.write(value) == row.text, (row, peer.write(value))
        for text in (row.text, *row.others):
            got = peer.read(text)
            assert same_value(kind, got, row.value), (row, text, got)
            assert peer.canonical(text) == (text == row.text), (row, text)
        for text, why in row.refused:
            assert _answer(peer.read, text) is None, (row, text, why)
    assert planned > 3 * len(ROWS) // 4, planned


# --- random schemas ----------------------------------------------------------------------------------


def test_a_descriptor_is_enough_to_write_the_canonical_text_of_a_value():
    """And to say how long and how deep one can be, of the version of the type that it describes."""
    kinds, instructions, sources, bounded = set(), set(), set(), 0
    for case in _cases():
        sources |= whence(case.kind, case.instructions)
        for node in case.peer.nodes.values():
            kinds.add(node.kind)
            instructions.update(node.instructions)
        root = case.peer.nodes["."]
        for value in case.values:
            text = encode_jer(case.kind, value, instructions=case.instructions).decode()
            mine = case.peer.write(value)
            assert mine == text, case.said(value, text, mine)
            deep, octets = nesting(tree(text)), len(text.encode())
            assert root.depth is None or deep <= root.depth, case.said(text, deep, root.depth)
            assert root.octets is None or octets <= root.octets, case.said(text, octets)
            bounded += root.octets is not None or root.depth is not None
    assert kinds >= {"array", "object-map", "unwrapped-choice", "ref", "set-of", "real"}, kinds
    assert instructions == {"-", "ARRAY", "BASE64", "OBJECT", "TEXT", "UNWRAPPED"}, instructions
    assert sources == {"itself", "is made of", "neither"}, sources
    assert bounded > len(_cases()) // 8, bounded


def test_each_text_that_a_sender_may_write_is_read_as_its_value_by_all():
    """X.697 6.3 and 6.5, and CANONICAL-JER reads none but its own."""
    read = 0
    for case in _cases():
        r, options = random.Random(case.seed), {"instructions": case.instructions}
        for value in case.values:
            canonical = case.peer.write(value)
            for text in (canonical, *(case.peer.write(value, r) for _ in range(2))):
                given = text.encode()
                for got in (
                    _answer(decode_jer, given, case.kind, rules=BASIC, **options),
                    _answer(decode_bounded, given, case.kind, rules=BASIC, limits=_WIDE, **options),
                    _answer(case.peer.read, text),
                ):
                    assert got and same_value(case.kind, got[0], value), case.said(value, text, got)
                own = text == canonical
                assert bool(_answer(decode_jer, given, case.kind, **options)) == own, case.said(
                    text
                )
                read += not own
    assert read > 2 * len(_cases()), read


def _in_a_string(value) -> bool:
    """Whether `value` has something of a later version in what a string contains."""
    if isinstance(value, Contained):
        return "Later(" in repr(value.value)
    parts = value.values() if isinstance(value, dict) else value
    return isinstance(value, (dict, list, tuple)) and any(map(_in_a_string, parts))


def test_an_earlier_version_has_what_a_later_one_writes_and_sends_it_on():
    """X.680 25: a component that it does not name is passed over. X.680 6 and 7.1: an alternative and an item have the
    name and the text that came, so that the later version reads them again from what the earlier one writes of its value.
    CANONICAL-JER, of either version, has one text."""
    seen: Counter = Counter()
    for case in _cases():
        if case.earlier is None:
            continue
        r, options = random.Random(case.seed), {"instructions": case.instructions}
        for value in case.values:
            canonical, less = case.peer.write(value), known(case.earlier, value)
            for text in (canonical, case.peer.write(value, r)):
                given = text.encode()
                found = (
                    _answer(decode_jer, given, case.earlier, rules=BASIC, **options),
                    _answer(
                        decode_bounded, given, case.earlier, rules=BASIC, limits=_WIDE, **options
                    ),
                    _answer(case.earlier_peer.read, text),
                )
                for got in found:
                    assert got and same_value(case.earlier, got[0], found[0][0]), case.said(
                        text, got, found[0]
                    )
                told = "Later(" in repr(found[2])
                assert told or same_value(case.earlier, found[2][0], less), case.said(less, found)
                sent = encode_jer(case.earlier, found[0][0], rules=BASIC, **options)
                back = _answer(decode_jer, sent, case.kind, rules=BASIC, **options)
                assert back and same_value(case.kind, back[0], less), case.said(text, sent, back)
                sent = case.earlier_peer.write(found[2][0])  # with the components passed over
                back = _answer(case.peer.read, sent)
                assert back and same_value(case.kind, back[0], value), case.said(text, sent, back)
                said = _answer(decode_jer, given, case.earlier, **options)
                assert (said is not None) == case.earlier_peer.canonical(text), case.said(text)
                # A sender may have taken a choice in a part whose type the earlier version does not know.
                assert (said is not None) == (text == canonical) or told, case.said(text, said)
                assert said or text != canonical, case.said(text)
                if said:
                    again = encode_jer(case.earlier, said[0], **options).decode()
                    assert again == case.peer.write(less), case.said(text, again)
                    seen["as it came"] += again == text
                    seen["less"] += again != text
                seen["told"] += told
                seen["in a string"] += _in_a_string(found[2])
    assert seen["less"] > _SEEDS // 4 and seen["as it came"] > _SEEDS // 2, seen
    assert seen["told"] > _SEEDS // 2 and seen["in a string"], seen


def _near(case: _Case, r) -> list[bytes]:
    """Texts that differ in one thing from one of a value: an octet, or a JSON value in it."""
    texts = []
    for value in case.values:
        canonical, sent = case.peer.write(value), case.peer.write(value, r)
        texts += (cut(sent, r), spelt(changed(tree(sent), r), r).encode())
        texts += (spelt(changed(tree(canonical), r)).encode() for _ in range(2))
    return texts


def _read(peer: Peer, octets: bytes):
    return peer.read(octets.decode())


def test_a_text_that_is_near_to_an_encoding_is_read_or_refused_by_all():
    answers = dict.fromkeys(((rules, read) for rules in JerRules for read in (True, False)), 0)
    for case in _cases():
        r = random.Random(case.seed)
        options = {"instructions": case.instructions}
        for text in _near(case, r):
            for kind, peer in ((case.kind, case.peer), (case.earlier, case.earlier_peer)):
                if kind is None:
                    continue
                for rules in JerRules:
                    mine = _answer(_read, peer, text)
                    if rules is CANONICAL and mine and not peer.canonical(text.decode()):
                        mine = None
                    answers[rules, mine is not None] += 1
                    for read, more in ((decode_jer, {}), (decode_bounded, {"limits": _WIDE})):
                        got = _answer(read, text, kind, rules=rules, **more, **options)
                        assert (got is None) == (mine is None), case.said(rules, text, got, mine)
                        assert got is None or same_value(kind, got[0], mine[0]), case.said(
                            text, got, mine
                        )
    assert min(answers.values()) > 2 * _SEEDS, answers


# --- the reader in C ---------------------------------------------------------------------------------

#: Refusals of the bounded decoder that the C reader does not share: it asks no type, and `json` finds there what the
#: reader's own grammar does.
_NO_TWIN = (JerErrorCode.SCHEMA,)


def test_the_c_reader_reads_each_text_that_the_rail_reads_and_gives_its_events():
    """It knows no type: what it refuses the rail refuses, with the same code at the same octet where that is found
    before a type is asked, and of what it reads the events are those of the JSON value."""
    texts, asked = [], []
    for case in _cases():
        r = random.Random(case.seed)
        for value in case.values:
            texts += (case.peer.write(value).encode(), case.peer.write(value, r).encode())
            asked += (case, case)
        near = _near(case, r)
        texts += near
        asked += [case] * len(near)
    with tempfile.TemporaryDirectory() as folder:
        binary = test_c_jer._build(folder)
        if binary is None:
            return
        lines = [f"parse 0 {test_c_jer._hex(text)}" for text in texts]
        blocks = test_c_jer._blocks(test_c_jer._run(binary, lines))
    assert len(blocks) == len(texts)
    refused = 0
    for case, text, block in zip(asked, texts, blocks):
        said = None
        try:
            decode_bounded(text, case.kind, rules=BASIC, instructions=case.instructions)
        except JerBoundedError as error:
            said = error.diagnostic
        if block[-1] == "OK":
            assert said is None or said.code in _NO_TWIN, case.said(text, said)
            assert test_c_jer._strip_offsets(block[:-1]) == test_c_jer._reference(text), case.said(
                text
            )
            continue
        refused += 1
        status, offset = map(int, block[-1].split()[1:3])
        assert said is not None, case.said(text, block[-1])
        if said.code in _NO_TWIN:  # `json` refuses it
            assert test_c_jer._reference(text) is None, case.said(text, block[-1], said)
        else:
            assert (test_c_jer._STATUS[status], offset) == (said.code, said.offset), case.said(
                text, block
            )
    assert 2 * _SEEDS < refused < len(texts) - 4 * _SEEDS, (refused, len(texts))


# --- the peer itself ----------------------------------------------------------------------------------


def test_a_peer_refuses_a_descriptor_that_says_what_it_does_not_know():
    """`docs/BCIR_ASN1_JSON_ROADMAP.md` 5.1: what it does not know could decide the reading of a text."""
    named = types("T ::= SEQUENCE { b BIT STRING (SIZE (8)) }")
    given = compile_plan(named["T"], module="M", type_name="T").serialize()
    load(given)
    for old, new in (
        (b"plan-version 4", b"plan-version 5"),
        (b"jer-plan/3", b"jer-plan/4"),
        (b"kind=bitstring", b"kind=bits"),
        (b"constraint=size=8..8", b"constraint=size=8..8;sorted"),
        (b" universal=3", b" universal=3 tag=1"),
        (b"dispatch . b 0", b"alias . b 0"),
    ):
        assert given.count(old) == 1, old
        assert _answer(load, given.replace(old, new)) is None, new
