"""X.697 (02/2021), the JSON Encoding Rules, clause by clause.

`asn1_x697_rows` has the types, the values and the texts, each by the clause that decides it. What is asked of them here:
a value has one text under CANONICAL-JER, BCIR's profile, which its decoder reads and holds every other text of the value
to; BASIC-JER reads each text that a sender may choose; and what is no encoding of the type is refused under both, in the
same words. `decode_jer` and `decode_bounded` answer alike.
"""

from __future__ import annotations

import itertools

from bcir.asn1.admit import same_value
from bcir.asn1.codec import BitString
from bcir.asn1.jer import Array, JerInstructions, JerRules, Name, decode_jer, encode_jer
from bcir.asn1.jer_bounded import JerBoundedError, JerErrorCode, decode_bounded
from bcir.asn1.jer_plan import compile_plan
from bcir.asn1.schema import Contained, Later, resolve
from bcir.asn1.tags import Asn1Error
from bcir.tests.asn1_c_codecs import has_later
from bcir.tests.asn1_x697_rows import (
    LATER,
    NO_SPELLING,
    NO_VALUE,
    ROWS,
    SCHEMAS,
    instructed,
    types,
)

BASIC, CANONICAL = JerRules.BASIC, JerRules.CANONICAL
#: What `decode_jer` says of a text that is no JSON, and the codes of `decode_bounded`, which finds most in its scan.
_NOT_READ = (JerErrorCode.MALFORMED, JerErrorCode.SCHEMA)
_NO_JSON = {"ECMA-404": _NOT_READ, "not a JSON token": _NOT_READ, "UTF-8": (JerErrorCode.NOT_UTF8,)}


def _refusal(read, *args, **options) -> Asn1Error:
    try:
        got = read(*args, **options)
    except Asn1Error as error:
        return error
    raise AssertionError((args, options, got))


def _there(text: str, canonical: str) -> int:
    """The octet at which `text` first differs from `canonical`, or ends."""
    a, b = text.encode(), canonical.encode()
    return next((at for at, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def test_a_value_has_one_canonical_text_and_the_basic_rule_reads_every_other():
    for row in ROWS:
        named = types(row.body)
        kind, instructions = named["T"], instructed(named, row.at)
        assert encode_jer(kind, row.value, instructions=instructions).decode() == row.text, row
        basic = encode_jer(kind, row.value, rules=BASIC, instructions=instructions).decode()
        for text in (row.text, basic, *row.others):
            for rules in (BASIC, CANONICAL):
                options = {"rules": rules, "instructions": instructions}
                if rules is BASIC or text == row.text:
                    for read in (decode_jer, decode_bounded):
                        got = read(text.encode(), kind, **options)
                        assert same_value(kind, got, row.value), (row.clause, text, got)
                    continue
                said = _refusal(decode_jer, text.encode(), kind, **options)
                assert "CANONICAL-JER writes this value with" in str(said), (row.clause, text, said)
                assert said.offset == _there(text, row.text), (row.clause, text, said)
                coded = _refusal(decode_bounded, text.encode(), kind, **options)
                assert isinstance(coded, JerBoundedError), (row.clause, text, coded)
                assert coded.diagnostic.code is JerErrorCode.NOT_CANONICAL, (row.clause, text)
                assert coded.offset == said.offset, (row.clause, text, coded, said)


def test_what_is_no_encoding_of_the_type_is_refused_under_both_rules():
    for row in ROWS:
        named = types(row.body)
        kind, instructions = named["T"], instructed(named, row.at)
        for text, why in row.refused:
            for rules in (BASIC, CANONICAL):
                options = {"rules": rules, "instructions": instructions}
                said = _refusal(decode_jer, text.encode(), kind, **options)
                assert why in str(said), (row.clause, text, said)
                coded = _refusal(decode_bounded, text.encode(), kind, **options)
                if why in _NO_JSON:
                    assert coded.diagnostic.code in _NO_JSON[why], (row.clause, text, coded)
                    continue
                assert coded.diagnostic.code is JerErrorCode.SCHEMA, (row.clause, text, coded)
                assert why in coded.diagnostic.detail, (row.clause, text, coded)


def test_final_instructions_that_x697_restricts_are_refused_with_whatever_value():
    """X.697 6.6: a schema with them does not conform, so that each function that takes them refuses it, before it looks
    at a value or a text; and one that conforms is taken by each."""
    for row in SCHEMAS:
        named = types(row.body)
        kind, instructions = named["T"], JerInstructions()
        instructions.hold(kind)  # those that are assigned later are held too
        instructed(named, row.at, instructions)
        plan = {"module": "M", "type_name": "T"}
        if not row.why:
            instructions.hold(kind)
            for asked, given in ((encode_jer, (kind, None)), (decode_jer, ("[", kind))):
                assert "JER: 1" not in str(_refusal(asked, *given, instructions=instructions)), row
            if "&V" not in row.body:  # 41: no plan tells what an open type has
                compile_plan(kind, **plan, instructions=instructions)
            continue
        for asked, given in (
            (encode_jer, (kind, None)),
            (decode_jer, ("[", kind)),
            (decode_bounded, ("[]", kind)),
            (compile_plan, (kind,)),
        ):
            more = plan if asked is compile_plan else {}
            said = _refusal(asked, *given, **more, instructions=instructions)
            assert row.why in str(said), (row, asked.__name__, said)
            assert asked in (encode_jer, decode_jer) or said.diagnostic.code is JerErrorCode.SCHEMA


def test_a_type_tells_what_a_tag_or_a_constraint_made_it_of():
    """`Asn1Type.parent`, for X.697 9.9, which has the final instructions of a type be those of each use of it; a type
    that is named once more is the same one."""
    named = types("""A ::= OCTET STRING
        B ::= A
        C ::= [5] A
        D ::= A (SIZE (1..4)) (SIZE (2))
        E ::= [6] D
        F A ::= { '01'H }
        G ::= A (CONTAINING NULL)
        L ::= SEQUENCE OF A
        M ::= L (SIZE (2))
        S ::= SEQUENCE { a A OPTIONAL, m M, f CL.&f ({O}) }
        T ::= S (WITH COMPONENTS {..., a ABSENT})
        U ::= OCTET STRING
        CL ::= CLASS { &f A } WITH SYNTAX { &f }
        O CL ::= { {'01'H} }""")
    assert named["B"] is named["A"] and named["M"].element is named["A"]
    made = {"C": "A", "D": "A", "E": "D", "F": "A", "G": "A", "M": "L", "T": "S"}
    assert {of: named[of].parent is named[parent] for of, parent in made.items()} == dict.fromkeys(
        made, True
    )
    assert named["S"].components[2].type.parent is named["A"]  # under a table constraint
    assert all(named[of].parent is None for of in "ABLSU")


def test_a_type_that_stands_in_its_own_definition_has_the_instructions_of_what_it_is_made_of():
    """X.697 9.9 and 13.1.2, of C, which stands in R and is made of it, whichever is read first. The one corner without
    an answer is refused by name: where the front end has for C a reference to R under a tag, an instruction on C would
    be one on R. A NAME is no type's to hand on."""
    of = "T ::= SEQUENCE {{ r R }}\nR ::= SEQUENCE {{ n INTEGER, c C OPTIONAL }}\nC ::= {}"
    value, refused = {"r": {"n": 1, "c": {"n": 2}}}, 0
    for made, on, text in (
        ("[5] R", "R", '{"r":[1,[2]]}'),
        ("[5] R", "C", '{"r":{"n":1,"c":[2]}}'),
        ("R", "C", '{"r":[1,[2]]}'),  # which is R by another name
        ("R (WITH COMPONENTS {..., n (2)})", "R", '{"r":[1,[2]]}'),
        ("R (WITH COMPONENTS {..., n (2)})", "C", '{"r":{"n":1,"c":[2]}}'),
        ("[5] R (WITH COMPONENTS {..., n (2)})", "R", '{"r":[1,[2]]}'),
        ("[5] R (WITH COMPONENTS {..., n (2)})", "C", '{"r":{"n":1,"c":[2]}}'),
    ):
        lines = of.format(made).splitlines()
        for body in ("\n".join(lines), "\n".join(reversed(lines))):  # R is read first, or C is
            named, instructions = types(body), JerInstructions()
            try:
                instructions.assign(named[on], Array(), Name("x"))
            except Asn1Error as said:
                assert (made, on) == ("[5] R", "C"), (body, said)
                assert "R under a tag, where that stands in its own definition" in str(said), said
                refused += 1
                continue
            got = encode_jer(named["T"], value, instructions=instructions).decode()
            assert got == text, (body, on, got)
            other = resolve(named["R" if on == "C" else "C"])
            assert (instructions.get(other, Name) is None) == (other is not resolve(named[on]))
    assert refused == 1


def test_a_string_encoded_by_jer_contains_what_the_final_instructions_say():
    """X.697 13.3.3: they are those of a type that a contents constraint names too, whether the string's own octets
    are to be its JER by X.682 11.4 or by ENCODED BY. Another rule after that word has no use for them."""
    named = types("""T ::= SEQUENCE { own OCTET STRING (CONTAINING S), jer OCTET STRING (CONTAINING S ENCODED BY {2 1 7}),
        der OCTET STRING (CONTAINING U ENCODED BY {2 1 2 1}) }
      S ::= SEQUENCE { x INTEGER, y BOOLEAN }
      U ::= SEQUENCE { in OCTET STRING (CONTAINING S ENCODED BY {2 1 7}) }""")
    kind, inner = named["T"], {"x": 1, "y": True}
    value = {
        "own": Contained(inner),
        "jer": Contained(inner),
        "der": Contained({"in": Contained(inner)}),
    }
    for instructions, own, octets in (
        (None, '{"x":1,"y":true}', b'{"x":1,"y":true}'),
        (JerInstructions().assign(named["S"], Array()), "[1,true]", b"[1,true]"),
    ):
        der = bytes((0x30, len(octets) + 2, 0x80, len(octets))) + octets
        text = f'{{"own":{{"containing":{own}}},"jer":"{octets.hex().upper()}","der":"{der.hex().upper()}"}}'
        assert encode_jer(kind, value, instructions=instructions).decode() == text
        for read in (decode_jer, decode_bounded):
            got = read(text, kind, instructions=instructions)
            assert got["jer"] == octets and got["der"] == der, got
            assert got["own.resolved"] == got["jer.resolved"] == inner, got
            assert got["der.resolved"]["in.resolved"] == inner, got


def test_a_value_that_is_none_of_the_type_is_refused_in_each_form_that_the_type_has():
    for row in NO_VALUE:
        named = types(row.body)
        for rules in (BASIC, CANONICAL):
            options = {"rules": rules, "instructions": instructed(named, row.at)}
            said = _refusal(encode_jer, named["T"], row.value, **options)
            assert row.why in str(said), (row, said)


def test_a_value_that_the_canonical_rule_has_no_spelling_of_is_refused_where_it_stands():
    """In a document as in a value, with the words of the rule that has no spelling."""
    for row in NO_SPELLING:
        named = types(row.body)
        kind, instructions = named["T"], instructed(named, row.at)
        read = decode_jer(row.text, kind, rules=BASIC, instructions=instructions)
        assert read == row.value, (row, read)
        for refused in (
            _refusal(encode_jer, kind, read, instructions=instructions),
            _refusal(decode_jer, row.text, kind, instructions=instructions),
            _refusal(decode_bounded, row.text, kind, instructions=instructions),
        ):
            assert row.why in str(refused), (row, refused)
        assert refused.diagnostic.code is JerErrorCode.NOT_CANONICAL, (row, refused)


def test_what_a_later_version_sent_is_written_again_however_deep_it_nests():
    """The sender of a member that this version does not name chooses how deep it nests: as deep as the JSON is read,
    it is held to its spelling."""
    kind = types("T ::= SEQUENCE { a INTEGER, ... }")["T"]
    for opening, closing in (("[", "]"), ('{"k":', "}")):
        deep = opening * 700 + "1" + closing * 700
        text = f'{{"a":1,"later":{deep}}}'
        assert decode_jer(text, kind) == {"a": 1}
        spaced = text.replace("1" + closing, " 1" + closing)
        assert decode_jer(spaced, kind, rules=BASIC) == {"a": 1}
        assert _refusal(decode_jer, spaced, kind).offset == spaced.index(" 1")


def test_an_addition_at_its_default_is_not_there_for_an_earlier_version():
    """X.680 25.15 with X.697 27.3.4: a value that lacks a mandatory addition has none after it. One that has its
    DEFAULT is not there, so that BASIC-JER writes none, which a version that does not know it would refuse; its own
    version reads one that a sender wrote."""
    root, first = "T ::= SEQUENCE { a INTEGER, d INTEGER DEFAULT 6", ", ..., b INTEGER"
    early, late = (types(f"{root}{first}{more} }}")["T"] for more in ("", ", c INTEGER DEFAULT 5"))
    for at, text, whole, given in (
        ((), '{"a":1,"d":6}', '{"a":1,"d":6,"b":2}', '{"a":1,"d":6,"c":5}'),
        ((Array(),), "[1,6,null,null]", "[1,6,2,null]", "[1,6,null,5]"),
    ):
        old, new = (JerInstructions().assign(kind, *at) for kind in (early, late))
        for value, written in (
            ({"a": 1, "d": 6, "c": 5}, text),
            ({"a": 1, "d": 6, "b": 2, "c": 5}, whole),
        ):
            sent = encode_jer(late, value, rules=BASIC, instructions=new)
            assert sent.decode() == written, (value, sent)
            assert decode_jer(sent, late, rules=BASIC, instructions=new) == value
            value.pop("c")
            assert decode_jer(sent, early, rules=BASIC, instructions=old) == value
        assert decode_jer(given, late, rules=BASIC, instructions=new) == {"a": 1, "d": 6, "c": 5}
        said = _refusal(decode_jer, given, early, rules=BASIC, instructions=old)
        assert "a later version is present without 'b'" in str(said), said


def _by(rules: JerRules, value):
    """`value`, read by CANONICAL-JER, as `rules` has it: with their name where a later version added something."""
    if isinstance(value, Later):
        return Later(f"{rules.name}-JER", value.key)
    if isinstance(value, dict):
        return {name: _by(rules, part) for name, part in value.items()}
    return (
        type(value)(_by(rules, part) for part in value) if type(value) in (list, tuple) else value
    )


def test_each_version_of_a_type_writes_named_bits_as_the_others_do():
    """A SIZE with a marker has other additions in another version of the type (X.680 7), of which one may hold a value
    in fewer or in more bits. JER sees none of that (7.2.2 g): a value has one canonical text, whoever sent it."""
    additions = ("...", "..., 9", "..., 1 | 6 | 12")
    for before, least in (("", 0), ("(SIZE (3..20))", 3)):
        kinds = [
            types(f"T ::= BIT STRING {{ a(0), b(4), c(6), d(10) }} {before} (SIZE (4, {more}))")[
                "T"
            ]
            for more in additions
        ]
        for bits in itertools.chain.from_iterable(
            itertools.combinations((0, 4, 6, 10), n) for n in range(5)
        ):
            count = max(least, bits[-1] + 1 if bits else 0)
            octets = sum(0x8000 >> bit for bit in bits).to_bytes(2, "big")[: (count + 7) // 8]
            value, text = (
                BitString(octets, -count % 8),
                f'{{"value":"{octets.hex().upper()}","length":{count}}}',
            )
            for kind in kinds:
                assert encode_jer(kind, value).decode() == text, (kind.constraint, text)
                for rules in (BASIC, CANONICAL):
                    assert same_value(kind, decode_jer(text.encode(), kind, rules=rules), value), (
                        kind,
                        text,
                    )


def test_a_later_versions_text_is_read_and_what_this_version_knows_of_it_is_held():
    """What this version does not name is passed over, or told as what a later one added, and the rest of the text is held
    to its spelling: with a blank before any octet that stands in no string, the text is another one of the same value."""
    for row in LATER:
        old, new = types(row.body), types(row.later)
        kind, instructions = old["T"], instructed(old, row.at)
        sent = encode_jer(new["T"], row.value, instructions=instructed(new, row.at)).decode()
        assert sent == row.text, (row.clause, sent)
        for read in (decode_jer, decode_bounded):
            for rules in (BASIC, CANONICAL):
                got = read(sent.encode(), kind, rules=rules, instructions=instructions)
                assert got == _by(rules, row.read), (row.clause, sent, got)
        # This version writes what it read, an alternative or an item as it came. What it passed over is not there, so
        # that this is another text.
        again = encode_jer(kind, row.read, instructions=instructions).decode()
        assert (again == sent) == has_later(row.read), (row, again)
        within = False
        for at, character in enumerate(sent):
            if not within and character != '"' and not sent[at - 1 : at + 1].isalnum():
                spaced = f"{sent[:at]} {sent[at:]}".encode()
                got = decode_jer(spaced, kind, rules=BASIC, instructions=instructions)
                assert got == _by(BASIC, row.read), (row.clause, spaced, got)
                said = _refusal(decode_jer, spaced, kind, instructions=instructions)
                assert said.offset == at, (row.clause, spaced, said)
            within ^= character == '"' and sent[at - 1] != "\\"
