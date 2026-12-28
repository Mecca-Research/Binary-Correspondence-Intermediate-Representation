"""X.693 (02/2021), the XML Encoding Rules, clause by clause: BASIC-XER (clause 8) and CXER (clause 9).

`asn1_x693_rows` has the types, the values and the texts, each by the clause that decides it. What is asked of them here:
a value has one text under CXER, which its decoder reads and holds every other text of the value to; BASIC-XER reads each
text that a sender may choose; and what is no encoding of the type is refused under both, in the same words.
"""

from __future__ import annotations

from decimal import Decimal

from bcir.asn1.admit import same_value
from bcir.asn1.schema import Component, Primitive, Reference, Sequence
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.xer import XerRules, XerTypeNames, decode_xer, encode_xer
from bcir.frontends.asn1 import Asn1SyntaxError, compile_module
from bcir.tests.asn1_x693_rows import (
    CONTROLS,
    DOCUMENTS,
    NO_SPELLING,
    NO_VALUE,
    ROWS,
    VERSIONS,
    document,
    types,
)

BASIC, CANONICAL = XerRules.BASIC, XerRules.CANONICAL
#: Every row and what makes a document of its texts.
_ALL = [*((row, str) for row in DOCUMENTS), *((row, document) for row in ROWS)]


def _type(body: str) -> tuple:
    """T, and what the functions of the rail are told of its name and the others'."""
    named = types(body)
    return named["T"], {"name": "T", "names": XerTypeNames(named)}


def _refusal(does, *args, **options) -> Asn1Error:
    try:
        got = does(*args, **options)
    except Asn1Error as error:
        return error
    raise AssertionError((args, options, got))


def _there(text: str, canonical: str) -> int:
    """The octet at which `text` first differs from `canonical`, or ends."""
    a, b = text.encode(), canonical.encode()
    return next((at for at, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def test_a_value_has_one_cxer_and_basic_xer_reads_every_other_text_of_it():
    for row, whole in _ALL:
        kind, named = _type(row.body)
        text = whole(row.text)
        assert encode_xer(kind, row.value, **named).decode() == text, row
        basic = encode_xer(kind, row.value, rules=BASIC, **named).decode()
        for other in (text, basic, *map(whole, row.others)):
            for rules in (BASIC, CANONICAL):
                if rules is BASIC or other == text:
                    got = decode_xer(other.encode(), kind, rules=rules, **named)
                    assert same_value(kind, got, row.value), (row.clause, other, got)
                    continue
                said = _refusal(decode_xer, other.encode(), kind, rules=rules, **named)
                assert "CXER writes this value with" in str(said), (row.clause, other, said)
                assert said.offset == _there(other, text), (row.clause, other, said)


def test_what_is_no_encoding_of_the_type_is_refused_under_both_rules():
    for row, whole in _ALL:
        kind, named = _type(row.body)
        for text, why in row.refused:
            for rules in (BASIC, CANONICAL):
                said = _refusal(decode_xer, whole(text).encode(), kind, rules=rules, **named)
                assert why in str(said), (row.clause, text, said)


def test_a_value_that_is_none_of_the_type_is_refused_by_the_encoder():
    for row in NO_VALUE:
        kind, named = _type(row.body)
        if row.basic:
            text = encode_xer(kind, row.value, rules=BASIC, **named).decode()
            assert text == document(row.basic), (row, text)
        for rules in (CANONICAL,) if row.basic else (BASIC, CANONICAL):
            said = _refusal(encode_xer, kind, row.value, rules=rules, **named)
            assert row.why in str(said), (row, said)


def test_a_value_that_cxer_has_no_text_of_is_refused_where_it_stands():
    """In a document as in a value, with the words of the clause that has no text for it."""
    for row in NO_SPELLING:
        kind, named = _type(row.body)
        text = document(row.text)
        read = decode_xer(text, kind, rules=BASIC, **named)
        assert read == row.value, (row, read)
        refused = _refusal(decode_xer, text, kind, **named)
        for said in (_refusal(encode_xer, kind, read, **named), refused):
            assert row.why in str(said), (row, said)
        # Where the value stands there is no other text of it to speak of; a component that is not there has no place.
        assert ("CXER writes this value with" in str(refused)) is (row.clause == "9.5"), refused


def test_a_later_versions_text_is_read_and_held_to_its_spelling():
    """What this version does not name is passed over (8.6), and is CXER all the same: with a blank where BASIC-XER lets
    a sender put one, beside a tag or before the end of one, the text is another one of the same value."""
    for row in VERSIONS:
        kind, named = _type(row.body)
        sender, sent = _type(row.sender)
        text = document(row.text)
        assert encode_xer(sender, row.value, **sent).decode() == text, row
        read = decode_xer(text, kind, rules=BASIC, **named)
        assert read == row.read or same_value(kind, read, row.read), (row, read)
        assert decode_xer(text, kind, **named) == read, (row, read)
        controls = tuple(f"<{name}" for name in CONTROLS.values())
        for at in range(1, len(text)):
            ends = text.startswith("/>", at) or (text[at] == ">" and text[at - 1] != "/")
            if not (ends or text.startswith("><", at - 1)) or text[:at].endswith(controls):
                continue
            spaced = f"{text[:at]} {text[at:]}"
            again = decode_xer(spaced, kind, rules=BASIC, **named)
            # an alternative of a later version is its text, blanks and all
            assert repr(again).replace(" ", "") == repr(read).replace(" ", ""), (spaced, again)
            said = _refusal(decode_xer, spaced, kind, **named)
            assert said.offset == at, (row.clause, spaced, said)


def test_what_a_later_version_sent_is_held_to_its_spelling_however_deep_it_nests():
    """The sender of an element that this version does not name chooses how deep it nests, and no recursion follows."""
    kind, named = _type("T ::= SEQUENCE { a INTEGER, ... }")
    deep = "<b>" * 20000 + "1" + "</b>" * 20000
    text = document(f"<a>1</a>{deep}<c/>")
    assert decode_xer(text, kind, **named) == {"a": 1}
    for old, new in (("<c/>", "<c />"), ("1</b>", "1</b >"), ("<b>1", "<b >1")):
        spaced = text.replace(old, new)
        assert decode_xer(spaced, kind, rules=BASIC, **named) == {"a": 1}
        said = _refusal(decode_xer, spaced, kind, **named)
        assert said.offset == _there(spaced, text), (new, said)
    wrong = text.replace("</b><c/>", "</a><c/>")
    assert "ends no element that is open here" in str(_refusal(decode_xer, wrong, kind, **named))


def test_a_document_is_utf_8():
    """8.1.3, and 8.2.1's prolog says nothing else."""
    kind, named = _type("T ::= UTF8String")
    for octets in (
        b"<T>\xff</T>",
        b"<T>\xc0\xbc</T>",  # "<" in two octets
        b"<T>\xe2\x82</T>",
        b"<T>\xed\xa0\x80</T>",  # a surrogate
        b"<T>\xf4\x90\x80\x80</T>",  # past U+10FFFF
        "<T>a</T>".encode("utf-16"),
        "<T>\u00e9</T>".encode("latin-1"),
        "<T>\ud800</T>",
    ):
        for rules in (BASIC, CANONICAL):
            assert "(8.1.3)" in str(_refusal(decode_xer, octets, kind, rules=rules, **named))
    for data in ("<T>\u00e9</T>", b"<T>\xc3\xa9</T>", bytearray(b"<T>\xc3\xa9</T>")):
        assert decode_xer(data, kind, **named) == "\u00e9"
    assert encode_xer(kind, "\u00e9", **named) == b"<T>\xc3\xa9</T>"
    assert "bytes or str" in str(_refusal(decode_xer, ["<T/>"], kind, **named))


def test_a_real_of_base_2_comes_back_as_one_of_base_10():
    """9.2 with X.680 21.8: `realnumber` names the base-10 value, or the base-2 one where the type is constrained to
    that. So a type that has both cannot say in XER which a value is, and a DEFAULT of base 2, which CXER writes (9.5), is
    another value to whoever reads it."""
    two = "{mantissa 5, base 2, exponent -1}"
    kind, named = _type(f"T ::= SEQUENCE {{ r REAL DEFAULT {two} }}")
    text = document("<r>2.5E0</r>")
    for value in ({"r": 2.5}, {"r": Decimal("2.5")}, {}):
        assert encode_xer(kind, value, **named).decode() == text, value
    read = decode_xer(text, kind, **named)
    assert read == {"r": Decimal("2.5")} and type(read["r"]) is Decimal
    assert encode_xer(kind, {"r": 2.5}, rules=BASIC, **named) == b"<T/>"  # at its DEFAULT
    assert encode_xer(kind, read, rules=BASIC, **named).decode() == text
    held, named = _type(
        f"T ::= SEQUENCE {{ r REAL (WITH COMPONENTS {{..., base (2)}}) DEFAULT {two} }}"
    )
    read = decode_xer(text, held, **named)
    assert read == {"r": 2.5} and type(read["r"]) is float


def test_the_instructions_of_extended_xer_are_refused_in_a_module():
    """X.680 31.3 and 54, X.693 13 to 15: what gives a type another encoding than BASIC-XER's has a place in a module,
    and a compiler that passed over one would take the module for another."""
    for text in (
        'M DEFINITIONS ::= BEGIN T ::= [XER: NAME AS "x"] INTEGER END',
        'M DEFINITIONS XER INSTRUCTIONS ::= BEGIN T ::= [NAME AS "x"] INTEGER END',
        'M DEFINITIONS ::= BEGIN T ::= INTEGER ENCODING-CONTROL XER NAME T AS "x" END',
    ):
        try:
            compile_module(text, "x693")
        except Asn1SyntaxError as error:
            assert "XER encoding instructions (X.693) are not supported" in str(error), text
        else:
            raise AssertionError(text)


def test_a_default_that_has_itself_in_it_has_no_cxer():
    """9.5: a component at its DEFAULT is written, and what is in that too. One without an end, which no module has
    (X.680 3.8.61) and a type that is built in Python may, is refused by the type's name; BASIC-XER leaves it out."""
    recursive: dict = {}
    parts = (
        Component("a", Primitive(Universal.INTEGER, "INTEGER")),
        Component("t", Reference("T", recursive), default={"a": 1}),
    )
    kind = recursive["T"] = Sequence(parts, "T")
    text = document("<a>1</a>")
    assert encode_xer(kind, {"a": 1}, name="T", rules=BASIC).decode() == text
    assert decode_xer(text, kind, name="T", rules=BASIC) == {"a": 1, "t": {"a": 1}}
    for said in (
        _refusal(encode_xer, kind, {"a": 1}, name="T"),
        _refusal(decode_xer, text, kind, name="T"),
    ):
        assert "T recurses deeper than" in str(said), said
