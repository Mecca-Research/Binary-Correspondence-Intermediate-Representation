"""A peer of the XER rail that is written from the clauses of X.693 alone (`asn1_xer_peer`) answers as the rail does.

What is asked of both, over the rows of X.693's clauses and over random schemas in two versions
(`asn1_random_schemas`): each writes the one text of CXER for a value, reads each other text that BASIC-XER leaves a
sender as that value, and refuses the same ones of the texts that are near to an encoding (`asn1_xer_random`). A text
that they read is well-formed XML to two readers that know nothing of X.693, and a value is the same one after each of
the other rails.
"""

from __future__ import annotations

import functools
import os
import random
import re
from collections import Counter
from decimal import Decimal
from itertools import permutations
from typing import NamedTuple
from xml.etree import ElementTree

from bcir.asn1 import tool
from bcir.asn1.admit import same_value
from bcir.asn1.constraints import real_bases
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.schema import DER, Asn1Type, Contained, as_contained
from bcir.asn1.tags import Asn1Error
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.formats import xml10
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_random_schemas import known, versions
from bcir.tests.asn1_x693_rows import (
    CONTROLS,
    DOCUMENTS,
    NO_SPELLING,
    ROWS,
    VERSIONS,
    document,
    types,
)
from bcir.tests.asn1_xer_peer import Peer, Refused, Unknown
from bcir.tests.asn1_xer_random import changed, cut

BASIC, CANONICAL = XerRules.BASIC, XerRules.CANONICAL
_SEEDS = 1500 if os.environ.get("BCIR_THOROUGH") == "1" else 60
_SMALL = Budget(depth=2, items=2, length=4, bits=12)


class _Kind(NamedTuple):
    """A version of the type T: what the rail is told of it, and the peer."""

    type: Asn1Type
    named: dict
    peer: Peer

    @classmethod
    def of(cls, types: dict) -> "_Kind":
        return cls(types["T"], {"name": "T"}, Peer(types))

    def encode(self, value, rules: XerRules = CANONICAL) -> str:
        return encode_xer(self.type, value, rules=rules, **self.named).decode()

    def decode(self, text, rules: XerRules):
        data = text.encode() if isinstance(text, str) else text
        return decode_xer(data, self.type, rules=rules, **self.named)


def _lines_of(*what) -> str:
    return "\n".join(map(str, what))


class _Case(NamedTuple):
    seed: int
    notation: str
    kind: _Kind
    values: list  # as an XER document can have them (`_in_notation`)
    given: list  # and as they were drawn
    #: The earlier version of the type, of a later one.
    earlier: _Kind | None

    def said(self, *what) -> str:
        return _lines_of(f"seed {self.seed}", self.notation, *what)


def _in_notation(kind: Asn1Type, value):
    """A REAL of base 2 as the one of base 10 with its decimal digits, which is what these say (X.680 21.8) but for a
    type that has no other than base 2."""
    if (
        isinstance(value, float)
        and value - value == 0
        and value
        and real_bases(kind.constraint) != {2}
    ):
        return Decimal(repr(value))
    return value


#: The DEFAULT of base 2 that a REAL of either base has in some schemas, and what it has here: CXER writes a component
#: that is at its DEFAULT (9.5), and with the digits of that one says the value of base 10, which is another.
_DEFAULT = "{mantissa 5, base 2, exponent -1}", "{mantissa 25, base 10, exponent -1}"


@functools.cache
def _cases() -> tuple[_Case, ...]:
    cases: list[_Case] = []
    for seed in range(_SEEDS):
        r, before = random.Random(seed), None
        for notation in versions(r, told=True, every=True):
            notation = notation.replace(*_DEFAULT)
            kind = _Kind.of(compile_module(notation, "drawn").module.types)
            given = []
            for _ in range(3):
                try:
                    value = random_value(kind.type, r, budget=_SMALL, octets=None)
                except GenerationRefused:
                    continue
                given.append(known(kind.type, value))
            values = [known(kind.type, value, _in_notation) for value in given]
            cases.append(_Case(seed, notation, kind, values, given, before))
            before = kind
    return tuple(cases)


def _answer(read, *args):
    """What `read` gives, in a list, or None where it refuses."""
    try:
        return [read(*args)]
    except (Asn1Error, Refused, UnicodeDecodeError):
        return None


# --- the clauses -------------------------------------------------------------------------------------


def test_the_peer_answers_each_row_of_x693_as_the_clauses_do():
    unknown = 0
    rows = [*((row, str) for row in DOCUMENTS), *((row, document) for row in ROWS)]
    for row, whole in rows:
        kind = _Kind.of(types(row.body))
        value = known(kind.type, as_contained(kind.type, row.value, DER))
        try:
            text = kind.peer.write(value)
        except Unknown:
            unknown += 1
            continue
        assert text == whole(row.text), (row, text)
        for text in map(whole, (row.text, *row.others)):
            got = kind.peer.read(text)
            assert same_value(kind.type, got, value), (row, text, got)
            assert kind.peer.canonical(text) == (text == whole(row.text)), (row, text)
        for text, why in row.refused:
            assert _answer(kind.peer.read, whole(text)) is None, (row, text, why)
    for row in VERSIONS:
        kind, text = _Kind.of(types(row.body)), document(row.text)
        got = kind.peer.read(text)
        assert got == row.read or same_value(kind.type, got, row.read), (row, got)
        assert kind.peer.canonical(text), row
    for row in NO_SPELLING:
        kind, text = _Kind.of(types(row.body)), document(row.text)
        assert kind.peer.read(text) == row.value and not kind.peer.canonical(text), row
    assert unknown < 3, unknown


# --- random schemas ----------------------------------------------------------------------------------


def _canonical(case: _Case, kind: _Kind, text: str) -> bool:
    """Whether `text` is CXER, to the rail as to the peer."""
    said = _answer(kind.decode, text, CANONICAL) is not None
    assert said == kind.peer.canonical(text), case.said(text, said)
    return said


def test_each_text_that_a_sender_may_write_is_read_as_its_value():
    """X.693 7.3, and CXER reads none but its own (7.4): of another text it reads the ones where an extension addition
    at its DEFAULT is left out, as a sender does whose version has it not (9.5)."""
    other = older = 0
    for case in _cases():
        r, kind = random.Random(case.seed), case.kind
        for value, given in zip(case.values, case.given):
            canonical = kind.peer.write(value)
            for one in (value, given):
                assert kind.encode(one) == canonical, case.said(one, kind.encode(one), canonical)
            for text in (
                canonical,
                kind.encode(value, BASIC),
                *(kind.peer.write(value, r) for _ in range(2)),
            ):
                for got in (_answer(kind.decode, text, BASIC), _answer(kind.peer.read, text)):
                    assert got and same_value(kind.type, got[0], value), case.said(value, text, got)
                held, own = _canonical(case, kind, text), text == canonical
                assert held or not own, case.said(text)
                other, older = other + (not own), older + (held and not own)
    assert other > 4 * len(_cases()) and older < other // 50, (other, older)


def _in_a_contained(value) -> bool:
    """Whether `value` has something of a later version in what a string or an open type contains."""
    if isinstance(value, Contained):
        return "Later(" in repr(value.value)
    parts = value.values() if isinstance(value, dict) else value
    return isinstance(value, (dict, list, tuple)) and any(map(_in_a_contained, parts))


def test_an_earlier_version_has_what_a_later_one_writes_and_sends_it_on():
    """X.693 8.6: a component that it does not name is passed over. X.680 6 and 7.1: an alternative and an item have the
    name and the text that came, so that the later version reads them again from what the earlier one writes of its value.
    CXER, of either version, has one text."""
    seen: Counter = Counter()
    for case in _cases():
        if case.earlier is None:
            continue
        r, kind = random.Random(case.seed), case.earlier
        for value in case.values:
            canonical = case.kind.peer.write(value)
            less = known(kind.type, value, _in_notation)
            for text in (canonical, case.kind.peer.write(value, r)):
                found = _answer(kind.decode, text, BASIC), _answer(kind.peer.read, text)
                assert found[0] and found[1], case.said(text, found)
                assert same_value(kind.type, found[0][0], found[1][0]), case.said(text, found)
                told = "Later(" in repr(found)
                assert told or same_value(kind.type, found[1][0], less), case.said(less, found)
                for sent in (kind.encode(found[0][0], BASIC), kind.peer.write(found[1][0], r)):
                    back = _answer(case.kind.decode, sent, BASIC)
                    assert back, case.said(text, found, sent)
                    # The digits of an open type's octets are sent on whole.
                    back = known(kind.type, as_contained(case.kind.type, back[0], DER))
                    assert same_value(case.kind.type, back, less), case.said(text, found, sent)
                assert _canonical(case, kind, text) or text != canonical, case.said(text)
                said = _answer(kind.decode, text, CANONICAL)
                if said:
                    again = kind.encode(said[0])
                    assert again == kind.peer.write(found[1][0]), case.said(text, again)
                    seen["as it came"] += again == text
                    seen["less"] += again != text
                seen["told"] += told
                seen["contained"] += _in_a_contained(found[1])
    assert seen["less"] > _SEEDS // 4 and seen["as it came"] > _SEEDS // 2, seen
    assert seen["told"] > _SEEDS // 2 and seen["contained"], seen


def _near(case: _Case, r) -> list[bytes]:
    """Texts that differ in one thing from one of a value."""
    texts = []
    for value in case.values:
        canonical, sent = case.kind.peer.write(value), case.kind.peer.write(value, r)
        texts += (cut(sent, r), cut(canonical, r))
        texts += (changed(canonical, r).encode() for _ in range(4))
    return texts


def _read(peer: Peer, octets: bytes):
    return peer.read(octets.decode())


def _alike(kind: _Kind, text: bytes, said) -> list[tuple[XerRules, bool]]:
    """Each rule, with whether the two read `text` by it, which they do as one value; `said` says where that was."""
    answers, mine = [], _answer(_read, kind.peer, text)
    for rules in XerRules:
        if rules is CANONICAL and mine and not kind.peer.canonical(text.decode()):
            mine = None
        got = _answer(kind.decode, text, rules)
        assert (got is None) == (mine is None), said(rules, text, got, mine)
        assert got is None or same_value(kind.type, got[0], mine[0]), said(text, got, mine)
        answers.append((rules, got is not None))
    return answers


def test_a_text_that_is_near_to_an_encoding_is_read_or_refused_alike():
    answers: Counter = Counter()
    for case in _cases():
        r = random.Random(case.seed)
        for text in _near(case, r):
            for kind in filter(None, (case.kind, case.earlier)):
                answers.update(_alike(kind, text, case.said))
    assert len(answers) == 4 and min(answers.values()) > 2 * _SEEDS, answers


def test_the_components_of_a_set_have_one_order_with_what_a_later_version_added():
    """X.693 9.6: the root by its tags, what this version added, and then what a later one did, which is in a component's
    place nowhere before those. Few draws have a SET with components on either side of its additions."""
    parts = "<a>1</a>", "<z/>", "<b><true/></b>", "<c>2</c>"
    for later in ("", ", c INTEGER"):
        kind = _Kind.of(types(f"T ::= SET {{ a INTEGER, ..., b BOOLEAN{later}, ..., z NULL }}"))
        read = []
        for order in permutations(parts):
            text = f"<T>{''.join(order)}</T>".encode()
            read += [(rules, order) for rules, there in _alike(kind, text, _lines_of) if there]
        assert [order for rules, order in read if rules is CANONICAL] == [parts], (later, read)
        assert len(read) == 1 + 24, (later, read)


# --- the other rails and other readers ---------------------------------------------------------------


def test_a_value_is_the_same_after_each_other_rail():
    """`tool.transcode`, from each canonical rule to CXER and back again."""
    done = 0
    for case in _cases():
        kind = case.kind.type
        for value in case.values:
            text = tool.encode(kind, value, "cxer")
            for rule in ("der", "coer", "uper", "aper", "cjer"):
                octets = tool.encode(kind, value, rule)
                assert tool.transcode(kind, octets, rule, "cxer") == text, case.said(value, text)
                assert tool.transcode(kind, text, "cxer", rule) == octets, case.said(value, text)
                done += 1
    assert done > 20 * _SEEDS, done


def _by_expat(one: ElementTree.Element) -> list:
    """The name of an element, in a tuple, and the texts and the elements in it."""
    found = [(one.tag,), one.text or ""]
    for each in one:
        found += (*_by_expat(each), each.tail or "")
    return [each for each in found if each]


def _by_xml10(one: xml10.Element) -> list:
    found = [(one.name,)]
    for each in one.children:
        found += [each.data] if isinstance(each, xml10.Text) else _by_xml10(each)
    return found


def _well_formed(text: bytes) -> list:
    """What two readers of XML that know nothing of X.693 find in `text`, which is the same."""
    found = _by_expat(ElementTree.fromstring(text))
    assert found == _by_xml10(xml10.read(text).root), text
    named = [each[0] for each in found if isinstance(each, tuple)]
    assert named == re.findall("<([^/?>\\s]+)", text.decode()), text
    return found


def _lines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def test_a_text_that_is_read_is_well_formed_xml():
    """With the elements that stand in it, and of a string with its characters, but for the ends of its lines, which
    XML has one way alone (XML 1.0 2.11)."""
    read = 0
    for case in _cases():
        r = random.Random(case.seed)
        sent = [case.kind.peer.write(value, r).encode() for value in case.values]
        for text in (*sent, *_near(case, r)):
            if _answer(case.kind.decode, text, BASIC):
                _well_formed(text)
                read += 1
    assert read > 6 * _SEEDS, read

    controls, strings = {(name,): chr(code) for code, name in CONTROLS.items()}, 0
    for row in ROWS:
        if row.body != "T ::= UTF8String":
            continue
        for text in (row.text, *row.others):
            _name, *found = _well_formed(document(text).encode())
            characters = "".join(controls.get(each, each) for each in found)
            assert _lines(characters) == _lines(row.value), (row, text)
            strings += 1
    assert strings > len(CONTROLS), strings
