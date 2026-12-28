"""One message, on every encoding rule: what all that is in it may take together, and what a value is refused with
that the interpreter's stack has no room for.

How deep a value may nest is bounded by the levels of a recursive type (`schema.MAX_RECURSION`). A turn of the
recursion may have any number of types in it, though, and types nest without any recursion, so that the stack may end
first: at 27 turns of a SEQUENCE in twelve others the text rules raised `RecursionError`. Worse than that was where
it was caught: as an answer. A component that the stack had no room to compare with its DEFAULT was one that differs
from it, and was written into DER, which has it nowhere; which octets a value had depended on the caller.

So the first test cuts the stack off at every depth that a call can come to, and asks that what comes back is what
comes back with all of it, or the refusal that names it."""

from __future__ import annotations

import sys
import traceback
from unittest import mock

from bcir.asn1 import admit, gser, jer, jer_bounded, oer, per, schema, tool, xer
from bcir.asn1.codec import NULL
from bcir.asn1.schema import Contained
from bcir.asn1.tags import Asn1Error, Universal
from bcir.frontends.asn1 import compile_module

_JER = "{joint-iso-itu-t asn1(1) json-encoding(7)}"
_CXER = "{joint-iso-itu-t asn1(1) xml-encoding(5) canonical(1)}"
_UPER = "{joint-iso-itu-t asn1(1) packed-encoding(3) canonical(1) unaligned(1)}"
_GSER = "{" + " ".join(map(str, gser.GSER_OID)) + "}"

#: What a codec asks of a value whose refusal is an answer to it: whether a component has its DEFAULT, in which a value
#: may be written in two ways; which type an open type has, by a table, whose key may be; whether a string is of the
#: type it contains.
_MODULE = f"""M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
  KIND ::= CLASS {{ &id INTEGER UNIQUE, &Type }} WITH SYNTAX {{ &Type IDENTIFIED BY &id }}
  Kinds KIND ::= {{ {{Leaf IDENTIFIED BY 1}} | {{Tree IDENTIFIED BY 2}} | {{BOOLEAN IDENTIFIED BY 3}} }}
  KEY ::= CLASS {{ &key Leaves UNIQUE, &Type }}
  Keys KEY ::= {{ {{&key {{ a {{ c {{ {{}}, {{e 3}} }} }} }}, &Type Leaf}} | {{&key {{ a {{ b 2, c {{}} }} }}, &Type NULL}} }}
  Leaves ::= SEQUENCE {{ a SEQUENCE {{ b INTEGER DEFAULT 1, c SEQUENCE OF SEQUENCE {{ e INTEGER DEFAULT 2 }} }} }}
  Keyed ::= SEQUENCE {{ key KEY.&key ({{Keys}}), t KEY.&Type ({{Keys}}{{@key}}) }}
  Leaf ::= SEQUENCE {{ a INTEGER, b SEQUENCE {{ c OCTET STRING, d SEQUENCE OF BOOLEAN }} }}
  Tree ::= SEQUENCE {{ v INTEGER, kids SEQUENCE OF Tree DEFAULT {{}}, only Tree OPTIONAL }}
  Open ::= SEQUENCE {{ i KIND.&id ({{Kinds}}), t KIND.&Type ({{Kinds}}{{@i}}), more Open OPTIONAL }}
  Text ::= SEQUENCE {{
    own OCTET STRING (CONTAINING Leaf),
    jer OCTET STRING (CONTAINING Leaf ENCODED BY {_JER}),
    xer BIT STRING (CONTAINING Leaf ENCODED BY {_CXER}),
    per OCTET STRING (CONTAINING Leaf ENCODED BY {_UPER}) }}
  Same ::= SEQUENCE {{
    leaf Leaf DEFAULT {{ a 1, b {{ c '00'H, d {{TRUE, FALSE}} }} }},
    leaves SET OF Leaf DEFAULT {{ {{ a 1, b {{ c '01'H, d {{}} }} }}, {{ a 2, b {{ c ''H, d {{}} }} }} }},
    text OCTET STRING (CONTAINING Short ENCODED BY {_JER}) DEFAULT '7B2261223A317D'H,
    last INTEGER, ..., [[ more Leaf, most SEQUENCE OF Leaf ]] }}
  Short ::= SEQUENCE {{ a INTEGER }}
  Behind ::= SEQUENCE {{ last INTEGER, ..., a BOOLEAN,
    text OCTET STRING (CONTAINING Short ENCODED BY {_JER}) DEFAULT '7B2261223A317D'H }}
  Told ::= SEQUENCE {{
    open SEQUENCE {{ i KIND.&id ({{Kinds}}), t KIND.&Type ({{Kinds}}{{@.i}}) }}
      DEFAULT {{ i 1, t Leaf : {{ a 1, b {{ c '01'H, d {{}} }} }} }},
    last INTEGER }}
  Alt ::= CHOICE {{ leaf Leaf, alts SEQUENCE OF Alt, ..., more Leaf }}
  Within ::= OCTET STRING (CONTAINING CHOICE {{ a OCTET STRING (CONTAINING CHOICE {{ a BIT STRING (CONTAINING Leaf) }}) }})
END"""

_LEAF = {"a": 5, "b": {"c": b"\x01\x02", "d": [True, False]}}
_ONE = {"a": 1, "b": {"c": b"\x01", "d": []}}
_TWO = {"a": 2, "b": {"c": b"", "d": []}}
_VALUES = {
    "Tree": {
        "v": 1,
        "kids": [
            {"v": 2, "kids": [{"v": 3, "only": {"v": 4, "only": {"v": 5, "kids": [{"v": 6}]}}}]},
            {"v": 7},
        ],
    },
    "Open": {
        "i": 1,
        "t": Contained(_LEAF),
        "more": {
            "i": 2,
            "t": Contained({"v": 1, "kids": [{"v": 2, "kids": [{"v": 3, "only": {"v": 4}}]}]}),
            "more": {"i": 3, "t": Contained(True)},
        },
    },
    # The key is written in full, and the table has it without what is at its DEFAULT.
    "Keyed": {"key": {"a": {"b": 1, "c": [{"e": 2}, {"e": 3}]}}, "t": Contained(_LEAF)},
    "Text": {name: Contained(_LEAF) for name in ("own", "jer", "xer", "per")},
    # Each component with a DEFAULT is there and has it, two of the three in other words than the schema's.
    "Same": {
        "leaf": {"a": 1, "b": {"c": b"\x00", "d": [True, False]}},
        "leaves": [_TWO, _ONE],
        "text": Contained({"a": 1}),
        "last": 7,
        "more": _LEAF,
        "most": [_ONE],
    },
    "Alt": ("alts", [("leaf", _LEAF), ("alts", [("more", _ONE)])]),
    "Within": Contained(("a", Contained(("a", Contained(_LEAF))))),
}
_RULES = (*tool.RULE_NAMES, "gser")


def _encode(kind, value, rule: str) -> bytes:
    return gser.encode_gser(kind, value) if rule == "gser" else tool.encode(kind, value, rule)


def _decode(kind, data: bytes, rule: str):
    return gser.decode_gser(data, kind) if rule == "gser" else tool.decode(kind, data, rule)


def _written(rule: str) -> str:
    """The rule that what `rule` reads is written by: BCIR writes DER alone of X.690's."""
    return "der" if rule == "ber" else rule


def _again(kind, data: bytes, rule: str) -> bytes:
    """What the value that `data` is read as is written as."""
    return _encode(kind, _decode(kind, data, rule), _written(rule))


def _with_room(frames: int, call, *args):
    """`call(*args)` with `frames` left of the interpreter's stack."""
    kept = sys.getrecursionlimit()
    sys.setrecursionlimit(sum(1 for _ in traceback.walk_stack(None)) + frames)
    try:
        return call(*args)
    finally:
        sys.setrecursionlimit(kept)


#: With fewer frames than these a call has no room to refuse anything in: a structured refusal takes eleven.
_LEAST = 16


def _hold_with_any_room(label, right, call, *args) -> list[Asn1Error]:
    """`call(*args)` is `right` with all the room there is, and with less that or refused by name: the refusals, of
    which there are none where it needs as little of the stack as a refusal does."""
    assert call(*args) == right, label
    refusals, frames = [], _LEAST
    while True:
        try:
            made = _with_room(frames, call, *args)
        except Asn1Error as exc:
            assert label[0] in str(exc) and str(exc).endswith(schema.TOO_DEEP), (label, frames, exc)
            refusals.append(exc)
        else:
            assert made == right, (label, frames, made)
            if (
                frames > _LEAST + len(refusals) + 8
            ):  # with this much and more it has all that it needs
                break
        frames += 1
    return refusals


def test_the_room_that_the_stack_has_changes_no_value():
    types = compile_module(_MODULE, "m").module.types
    for name, value in _VALUES.items():
        kind = types[name]
        for rule in _RULES:
            data = _encode(kind, value, _written(rule))
            refused = _hold_with_any_room(
                (kind.name, rule, "read"), _decode(kind, data, rule), _decode, kind, data, rule
            )
            if rule != "ber":
                refused += _hold_with_any_room(
                    (kind.name, rule, "written"), data, _encode, kind, value, rule
                )
            if rule != "gser":
                into = "cxer" if rule in ("uper", "buper", "aper", "baper", "ber") else "uper"
                right = _encode(kind, value, into)
                refused += _hold_with_any_room(
                    (kind.name, rule, "sent on"), right, tool.transcode, kind, data, rule, into
                )
            assert refused, (kind.name, rule, "needs none of the stack")


def test_what_the_stack_has_no_room_to_compare_is_not_said_to_differ():
    """An open type may be given as its octets, of the rule that the message is written with. Writing those takes little
    of the stack, and comparing them with a DEFAULT, whose octets are DER's, all that reading them takes."""
    types = compile_module(_MODULE, "m").module.types
    kind, leaf = types["Told"], types["Leaf"]
    for rule in ("coer", "uper", "aper"):
        given = {"open": {"i": 1, "t": _encode(leaf, _ONE, rule)}, "last": 7}
        assert _hold_with_any_room(
            ("Told", rule), _encode(kind, {"last": 7}, rule), _encode, kind, given, rule
        )


def test_the_checker_finds_nothing_else_wrong_where_the_stack_ends():
    """A finding says something of the value, or that the checker had no room to look at it."""
    types = compile_module(_MODULE, "m").module.types
    # An addition behind one that is absent may be there at its DEFAULT alone (X.680 25.15), as this one is.
    values, ended = _VALUES | {"Behind": {"last": 7, "text": Contained({"a": 1})}}, set()
    for name, value in values.items():
        for rule in tool.RULE_NAMES:
            check = admit.violations, types[name], value, tool.carrier(rule)
            assert check[0](*check[1:]) == [], (name, rule)
            for frames in range(_LEAST, 400):
                found = _with_room(frames, *check)
                if not found:
                    break
                assert len(found) == 1 and "nests deeper than the checker's stack" in found[0], (
                    name,
                    rule,
                    frames,
                    found,
                )
                ended.add((name, rule))
            assert found == [], (name, rule)
    # `Same` needs no more room than the least that is tried.
    assert {name for name, _rule in ended} >= set(values) - {"Same"}, ended


def test_what_a_type_keeps_is_not_what_the_stack_ended_in():
    """A type keeps the DER of its DEFAULTs. A call that had no room to make it leaves nothing to the calls after it, and
    takes nothing else for it: here a value that is written as nothing has the DEFAULT, whose DER is all there is that
    takes much of the stack. In each DEFAULT the next one is left out, so that Python has the two for different values."""
    integer, last = schema.Primitive(Universal.INTEGER, "INTEGER"), {"last": 7}

    def whole():
        kind, told = integer, 1
        for name in "abcdefgh":
            kind = schema.Sequence((schema.Component(name, kind, default=told),), name.upper())
            told = {name: 1 if told == 1 else {}}
        return schema.Sequence(
            (schema.Component("whole", kind, default=told), schema.Component("last", integer)),
            "Whole",
        )

    for rule in ("der", "coer", "uper", "cjer"):
        right, refused = _encode(whole(), last, rule), 0
        for frames in range(_LEAST, 200):
            kind = whole()
            try:
                made = _with_room(frames, _encode, kind, {"whole": {}} | last, rule)
            except Asn1Error as exc:
                assert schema.TOO_DEEP in str(exc), (rule, frames, exc)
                made, refused = None, refused + 1
            assert made in (None, right), (rule, frames, made)
            assert _encode(kind, {"whole": {}} | last, rule) == right, (rule, frames)
            if made is not None:
                break
        assert refused, rule


def test_each_entry_refuses_by_name_what_the_stack_has_no_room_for():
    """A codec has one entry for a value and one for an encoding, and each is asked on its own: a refusal is made there,
    and nowhere on the way to it."""
    module = compile_module(_MODULE, "m").module
    kind, value = module.types["Tree"], _VALUES["Tree"]
    aligned = per.PerVariant.ALIGNED
    text, octets, packed = (
        jer.encode_jer(kind, value),
        oer.encode_oer(kind, value),
        per.encode_per(kind, value),
    )
    entries = {
        "Module.encode": (module.encode, "Tree", value),
        "Module.decode": (module.decode, "Tree", module.encode("Tree", value)),
        "encode_x690": (schema.encode_x690, kind, value),
        "decode_x690": (schema.decode_x690, kind, module.encode("Tree", value)),
        "encode_value": (oer.encode_value, kind, value),
        "decode_value": (oer.decode_value, kind, octets),
        "encode_oer": (oer.encode_oer, kind, value),
        "decode_oer": (oer.decode_oer, kind, octets),
        "encode_per": (per.encode_per, kind, value),
        "decode_per": (per.decode_per, packed, kind),
        "encode_xer": (xer.encode_xer, kind, value),
        "decode_xer": (xer.decode_xer, xer.encode_xer(kind, value), kind),
        "encode_jer": (jer.encode_jer, kind, value),
        "decode_jer": (jer.decode_jer, text, kind),
        "encode_gser": (gser.encode_gser, kind, value),
        "decode_gser": (gser.decode_gser, gser.encode_gser(kind, value), kind),
        "decode_bounded": (jer_bounded.decode_bounded, text, kind),
        "transcode": (tool.transcode, kind, packed, "uper", "aper"),
    }
    assert entries["transcode"][0](*entries["transcode"][1:]) == per.encode_per(
        kind, value, variant=aligned
    )
    for name, (call, *args) in entries.items():
        call(*args)
        try:
            _with_room(_LEAST, call, *args)
        except Asn1Error as exc:
            assert schema.TOO_DEEP in str(exc), (name, exc)
        else:
            raise AssertionError(f"{name} needs none of the stack")


def test_a_bounded_reading_says_depth_where_the_stack_ends():
    kind = compile_module(_MODULE, "m").module.types["Tree"]
    text = jer.encode_jer(kind, _VALUES["Tree"])
    right = jer.decode_jer(text, kind)
    refused = _hold_with_any_room(
        ("depth-exceeded",), right, jer_bounded.decode_bounded, text, kind
    )
    assert refused and {each.diagnostic.code for each in refused} == {
        jer_bounded.JerErrorCode.DEPTH_EXCEEDED
    }


def _turns(form: str, types: int):
    """A type that leads back to itself through `types` constructed types, and its value of so many turns."""
    around = {
        "SEQUENCE": ("SEQUENCE {{ a{0} {1} }}", lambda i, v: {f"a{i}": v}),
        "SEQUENCE OF": ("SEQUENCE OF {1}", lambda i, v: [v]),
        "CHOICE": ("CHOICE {{ a{0} {1} }}", lambda i, v: (f"a{i}", v)),
        "CONTAINING": ("OCTET STRING (CONTAINING {1})", lambda i, v: Contained(v)),
    }
    text, made = around[form]
    body = "T"
    for i in range(types - 1):
        body = text.format(i, body)
    source = f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN T ::= SEQUENCE {{ v INTEGER, n {body} OPTIONAL }} END"

    def value(turns: int):
        told = {"v": 1}
        for _ in range(turns - 1):
            for i in range(types - 1):
                told = made(i, told)
            told = {"v": 1, "n": told}
        return told

    return compile_module(source, "m").module.types["T"], value


#: What a value is refused with that nests too deep, by whichever bound it meets first: the levels of a recursion, those
#: of a TLV, of an XML or a GSER document, the stack, and the texts within texts.
_DEEP = (
    "recurses deeper",
    "constructed nesting deeper",
    "nests past",
    "nests deeper",
    "the texts that strings contain",
)


def _refused(call, *args) -> str | None:
    """What `call(*args)` is refused with, held to be for depth, or None. Any other exception goes on."""
    try:
        call(*args)
    except Asn1Error as exc:
        assert any(words in str(exc) for words in _DEEP), exc
        return str(exc)
    return None


#: The stack of a peer that writes what is read here with less.
_PEER = 60_000


def _hold_turns(form: str) -> None:
    """A value of any number of turns is written and read, or refused by name, whatever a turn has in it."""
    for types in (5, 12):
        kind, value = _turns(form, types)
        for rule in _RULES:
            # A string in a string doubles in the text of some rules, so that no peer sends many of them.
            most = (
                10
                if form == "CONTAINING" and rule in ("cxer", "xer", "cjer", "jer", "gser")
                else 66
            )
            told = set()
            for turns in [n for n in (1, 2, 6, 14, 26, 38, 50, 66) if n < most] + [most]:
                label = form, types, rule, turns
                if rule != "ber":
                    told.add(_refused(_encode, kind, value(turns), rule))
                try:
                    data = _with_room(_PEER, _encode, kind, value(turns), _written(rule))
                except Asn1Error:
                    continue
                refusal = _refused(_decode, kind, data, rule)
                told.add(refusal)
                # A string's value is read as its octets: what is read is held to be what was written.
                assert refusal is not None or _with_room(_PEER, _again, kind, data, rule) == data, (
                    label
                )
            assert None in told, (form, types, rule, "refuses every value")
            assert most == 10 or len(told) > 1, (form, types, rule, "refuses none")


def test_a_turn_of_a_recursion_may_have_any_number_of_sequences_in_it():
    _hold_turns("SEQUENCE")


def test_a_turn_of_a_recursion_may_have_any_number_of_lists_in_it():
    _hold_turns("SEQUENCE OF")


def test_a_turn_of_a_recursion_may_have_any_number_of_choices_in_it():
    _hold_turns("CHOICE")


def test_a_turn_of_a_recursion_may_have_any_number_of_strings_in_it():
    _hold_turns("CONTAINING")


def test_types_nest_without_a_recursion():
    """Nothing bounds how many types stand in one another, so that a value may nest past the stack in a type that never
    leads back to itself."""
    for levels in (100, 400):
        lines = [f"T{i} ::= SEQUENCE {{ a T{i + 1} }}" for i in reversed(range(levels))]
        source = f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN T{levels} ::= INTEGER {chr(10).join(lines)} END"
        kind = compile_module(source, "m").module.types["T0"]
        value = 7
        for _ in range(levels):
            value = {"a": value}
        for rule in _RULES:
            if rule != "ber":
                _refused(_encode, kind, value, rule)
            try:
                data = _with_room(_PEER, _encode, kind, value, _written(rule))
            except Asn1Error:
                continue
            if _refused(_decode, kind, data, rule) is None:
                assert _with_room(_PEER, _again, kind, data, rule) == data, (levels, rule)


#: Strings in strings, each ENCODED BY a rule whose text has the octets of a string as digits.
_WITHIN = f"""M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
  Leaf ::= SEQUENCE {{ a OCTET STRING }}
  One ::= SEQUENCE {{ s OCTET STRING (CONTAINING Leaf ENCODED BY {_GSER}) }}
  Two ::= SEQUENCE {{ s OCTET STRING (CONTAINING One ENCODED BY {_CXER}) }}
  Three ::= SEQUENCE {{ s OCTET STRING (CONTAINING Two ENCODED BY {_JER}) }}
  Ones ::= SEQUENCE OF One
  Twos ::= SEQUENCE OF Two
  Own ::= SEQUENCE {{ s OCTET STRING (CONTAINING Leaf) }}
  Owner ::= SEQUENCE {{ s OCTET STRING (CONTAINING Own) }}
END"""


def test_the_texts_within_the_texts_that_strings_contain_have_a_bound():
    """A string has its text as digits in the text around it, so that a few hundred octets of a message, with one string
    in another in another, would be gigabytes. What is counted is what doubles: the text of a string in the text of
    another, for all the strings of a message together. A string that is in no other is as long as its value makes it."""
    types = compile_module(_WITHIN, "m").module.types
    leaf = {"a": b"\x01"}
    one = {"s": Contained(leaf)}
    two = {"s": Contained(one)}
    inner = len(gser.encode_gser(types["Leaf"], leaf))
    middle = len(xer.encode_xer(types["One"], one, name="One"))
    for rule in _RULES:
        if rule == "ber":
            continue
        # In a text rule the outermost string is within that text, but is no string's own.
        for name, value, counted in (
            ("One", one, 0),
            ("Ones", [one] * 3, 0),
            ("Two", two, inner),
            ("Twos", [two] * 3, 3 * inner),
            ("Three", {"s": Contained(two)}, inner + middle),
        ):
            with mock.patch.object(schema, "MAX_INNER_TEXT", counted):
                data = _encode(types[name], value, rule)
            assert data == _encode(types[name], value, rule)
            if counted:
                with mock.patch.object(schema, "MAX_INNER_TEXT", counted - 1):
                    refusal = _refused(_encode, types[name], value, rule)
                assert refusal is not None and f"more than {counted - 1} octets" in refusal, (
                    rule,
                    name,
                    refusal,
                )
    # A string without ENCODED BY has the text of the rule around it, where that rule is one of text for GSER alone.
    own = {"s": Contained({"s": Contained(leaf)})}
    with mock.patch.object(schema, "MAX_INNER_TEXT", 0):
        for rule in _RULES:
            if rule not in ("ber", "gser"):
                _encode(types["Owner"], own, rule)
        refusal = _refused(gser.encode_gser, types["Owner"], own)
    assert refusal is not None and "more than 0 octets" in refusal, refusal


def test_what_one_message_has_taken_is_nothing_to_the_next():
    """The bound is a message's: what was counted of one, written or refused, is not counted of another."""
    types = compile_module(_WITHIN, "m").module.types
    value = [{"s": Contained({"s": Contained({"a": b"\x01"})})}] * 3
    inner = len(gser.encode_gser(types["Leaf"], {"a": b"\x01"}))
    for rule in _RULES:
        if rule == "ber":
            continue
        with mock.patch.object(schema, "MAX_INNER_TEXT", 3 * inner):
            right = [_encode(types["Twos"], value, rule) for _ in range(3)]
        with mock.patch.object(schema, "MAX_INNER_TEXT", 2 * inner):
            for _ in range(3):
                assert _refused(_encode, types["Twos"], value, rule) is not None, rule
                assert _encode(types["Twos"], value[:2], rule), rule
        assert right == [_encode(types["Twos"], value, rule)] * 3, rule


def test_what_strings_contain_counts_with_the_rest_of_the_message():
    """An element that takes no bits is one of the message's, in whichever string of it the list is. A string whose
    contents would have more than the message may is left as its octets, which are its value (X.682 11.4)."""
    source = """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
      Nulls ::= SEQUENCE OF NULL
      T ::= SEQUENCE { n Nulls, a OCTET STRING (CONTAINING Nulls), b BIT STRING (CONTAINING Nulls) } END"""
    kind = compile_module(source, "m").module.types["T"]
    value = {"n": [NULL] * 2, "a": Contained([NULL] * 3), "b": Contained([NULL] * 4)}
    for rule in ("coer", "boer", "uper", "aper", "buper", "baper"):
        data = _encode(kind, value, rule)
        for many in range(2, 12):
            with mock.patch.object(schema, "MAX_EMPTY_ELEMENTS", many):
                told = _decode(kind, data, rule)
            assert (told.get("a.resolved") == [NULL] * 3) is (many >= 5), (rule, many, told)
            assert (told.get("b.resolved") == [NULL] * 4) is (many >= 9), (rule, many, told)


def test_the_checker_reads_what_a_string_contains_as_the_codecs_do():
    """X.682 11.4, 11.6: octets that a string of a type may hold are an encoding by the rules that ENCODED BY names, whose
    document XML names after the type as it is referenced there."""
    types = compile_module(_MODULE, "m").module.types
    value = _decode(types["Text"], _encode(types["Text"], _VALUES["Text"], "der"), "der")
    assert all(not isinstance(value[name], Contained) for name in value)
    for rule in tool.RULE_NAMES:
        told = _decode(
            types["Text"],
            _encode(types["Text"], _VALUES["Text"], "der" if rule == "ber" else rule),
            rule,
        )
        assert admit.violations(types["Text"], told, tool.carrier(rule)) == [], rule
        assert admit.violations(types["Text"], _VALUES["Text"], tool.carrier(rule)) == [], rule
    for name in ("own", "jer", "xer", "per"):
        wrong = value | {name: value["own" if name != "own" else "jer"]}
        if name == "xer":
            wrong[name] = schema.BitString(value["own"], 0)
        found = admit.violations(types["Text"], wrong)
        assert len(found) == 1 and f".{name}: " in found[0] and "not an encoding" in found[0], (
            name,
            found,
        )
