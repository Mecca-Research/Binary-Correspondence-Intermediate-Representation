"""X.697 (02/2021), the JSON Encoding Rules, clause by clause.

`asn1_x697_rows` has the types, the values and the texts, each by the clause that decides it. What is asked of them here:
a value has one text under CANONICAL-JER, BCIR's profile, which its decoder reads and holds every other text of the value
to; BASIC-JER reads each text that a sender may choose; and what is no encoding of the type is refused under both, in the
same words. `decode_jer` and `decode_bounded` answer alike.
"""

from __future__ import annotations

from bcir.asn1.admit import same_value
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.jer_bounded import JerBoundedError, JerErrorCode, decode_bounded
from bcir.asn1.tags import Asn1Error
from bcir.tests.asn1_x697_rows import LATER, NO_SPELLING, NO_VALUE, ROWS, instructed, types

BASIC, CANONICAL = JerRules.BASIC, JerRules.CANONICAL
#: What `decode_jer` says of a text that is no JSON; `decode_bounded` finds most in its scan, in words of its own.
_NO_JSON = ("ECMA-404", "not a JSON token")
_NOT_READ = (JerErrorCode.MALFORMED, JerErrorCode.SCHEMA)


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
                    assert coded.diagnostic.code in _NOT_READ, (row.clause, text, coded)
                    continue
                assert coded.diagnostic.code is JerErrorCode.SCHEMA, (row.clause, text, coded)
                assert why in coded.diagnostic.detail, (row.clause, text, coded)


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


def test_a_later_versions_text_is_read_and_what_this_version_knows_of_it_is_held():
    """What this version does not name is passed over, and the rest of the text is held to its spelling: with a blank
    before any octet that stands in no string, the text is another one of the same value."""
    for row in LATER:
        old, new = types(row.body), types(row.later)
        kind, instructions = old["T"], instructed(old, row.at)
        sent = encode_jer(new["T"], row.value, instructions=instructed(new, row.at)).decode()
        assert sent == row.text, (row.clause, sent)
        for read in (decode_jer, decode_bounded):
            for rules in (BASIC, CANONICAL):
                got = read(sent.encode(), kind, rules=rules, instructions=instructions)
                assert got == row.read, (row.clause, sent, got)
        # This version writes what it read, and that is another text: the version it has it from added something.
        assert encode_jer(kind, row.read, instructions=instructions).decode() != sent, row
        within = False
        for at, character in enumerate(sent):
            if not within and character != '"' and not sent[at - 1 : at + 1].isalnum():
                spaced = f"{sent[:at]} {sent[at:]}".encode()
                assert decode_jer(spaced, kind, rules=BASIC, instructions=instructions) == row.read
                said = _refusal(decode_jer, spaced, kind, instructions=instructions)
                assert said.offset == at, (row.clause, spaced, said)
            within ^= character == '"' and sent[at - 1] != "\\"
