"""X.693 (02/2021), the XML Encoding Rules, clause by clause: BASIC-XER (clause 8) and CXER (clause 9).

`asn1_x693_rows` has the types, the values and the texts, each by the clause that decides it. What is asked of them here:
a value has one text under CXER, which its decoder reads and holds every other text of the value to; BASIC-XER reads each
text that a sender may choose; and what is no encoding of the type is refused under both, in the same words.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Decimal
from typing import NamedTuple

from bcir.asn1 import tool, xer
from bcir.asn1.admit import same_value
from bcir.asn1.schema import Component, Contained, Primitive, Reference, Sequence
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.values import BitString
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.frontends.asn1 import compile_module, lower_modules
from bcir.frontends.asn1.parser import parse_module
from bcir.tests.asn1_x693_rows import (
    APART,
    CONTROLS,
    DOCUMENTS,
    HELD,
    NO_SPELLING,
    NO_VALUE,
    NUMBERS,
    ROWS,
    VERSIONS,
    WRITTEN,
    document,
    types,
)

BASIC, CANONICAL = XerRules.BASIC, XerRules.CANONICAL
_OF_DER = (
    "what an open type or a string holds is kept as its DER here, and DER has no octets of this"
)
#: Every row and what makes a document of its texts.
_ALL = [*((row, str) for row in DOCUMENTS), *((row, document) for row in ROWS)]


def _type(body: str) -> tuple:
    """T, and its name, which its values do not say. Every other name in a document is in the type."""
    return types(body)["T"], {"name": "T"}


def _refusal(does, *args, **options) -> Asn1Error:
    try:
        got = does(*args, **options)
    except Asn1Error as error:
        return error
    raise AssertionError((args, options, got))


def _of_later(value) -> bool:
    """Whether something that a later version added is in `value`, at any depth."""
    return "Later(" in repr(value)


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


#: Types that hold a T: strings with a contents constraint, and an open type.
_HOLDERS = """
H1 ::= OCTET STRING (CONTAINING T)
H2 ::= BIT STRING (CONTAINING T)
H3 ::= SEQUENCE { h HOLDER.&h ({Holders}), v HOLDER.&V ({Holders}{@h}) }
HOLDER ::= CLASS { &h INTEGER UNIQUE, &V } WITH SYNTAX { &h &V }
Holders HOLDER ::= { {1 T} }"""


class Holder(NamedTuple):
    """A type that holds a T, with what makes a document of it from one of T and a value of it from one of T or from the
    octets of that; and what a value of it has of T, its octets or a `Contained`."""

    name: str
    around: Callable[[str], str]
    put: Callable[[object], object]
    kept: Callable[[object], bytes]


HOLDERS = (
    Holder("H1", lambda text: f"<H1>{text}</H1>", lambda held: held, lambda value: value),
    Holder("H1", lambda text: f"<H1>{text.encode().hex()}</H1>", lambda held: held, lambda value: value),
    Holder("H2", lambda text: f"<H2>{text}</H2>",
           lambda held: BitString(held, 0) if isinstance(held, bytes) else held,
           lambda value: value.octets if isinstance(value, BitString) else value),
    Holder("H3", lambda text: f"<H3><h>1</h><v>{text}</v></H3>", lambda held: {"h": 1, "v": held}, lambda value: value["v"]),
)  # fmt: skip


def _der(kind, value) -> bytes | None:
    """The DER of a value, or None where it has none."""
    try:
        return tool.encode(kind, value, "der")
    except Asn1Error:
        return None


def test_an_open_type_or_a_string_holds_what_der_has_octets_of():
    """8.5, X.680 22.11, 23.4, X.682 11.4. What is held is read and written as a document of its own would be, and a value
    has the DER of it. That what has none is refused there is BCIR's own, and the encoder does as the decoder. What has
    something of a later version in it is held as it was read, and is sent on (X.680 6)."""
    for clause, body, value, *texts in (
        *((row.clause, row.body, row.value, row.text, *row.others) for row in ROWS),
        *((row.clause, row.body, row.read, row.text) for row in VERSIONS),
        *((row.clause, row.body, row.value, row.text) for row in NO_SPELLING),
    ):
        held = types(body + _HOLDERS)
        octets = _der(held["T"], value)
        for name, around, put, kept in HOLDERS:
            kind, named = held[name], {"name": name, "rules": BASIC}
            documents = [around(document(text)) for text in texts]
            if _of_later(value):
                documents.append(encode_xer(kind, put(Contained(value)), **named).decode())
                for text in documents:
                    read = decode_xer(text, kind, **named)
                    assert same_value(held["T"], kept(read).value, value), (clause, text, read)
                    again = encode_xer(kind, read, **named).decode()
                    assert again == documents[-1], (clause, text, again)
                continue
            if octets is None:
                for text in documents:
                    said = _refusal(decode_xer, text, kind, **named)
                    assert _OF_DER in str(said) and said.offset is not None, (clause, text, said)
                said = _refusal(encode_xer, kind, put(Contained(value)), **named)
                assert _OF_DER in str(said), (clause, name, said)
                continue
            for given in (Contained(value), octets):
                documents.append(encode_xer(kind, put(given), **named))
            for text in documents:
                assert kept(decode_xer(text, kind, **named)) == octets, (clause, text)


def test_what_der_has_no_octets_of_is_refused_where_it_stands_in_an_open_type_or_a_string():
    for clause, body, text, at, why in HELD:
        held = types(body + _HOLDERS)
        whole = document(text)
        decode_xer(whole, held["T"], name="T", rules=BASIC)
        for name, around, _put, _kept in HOLDERS:
            place = max(around(whole).rfind(at), 0)  # of digits, where the string is
            for rules in (BASIC, CANONICAL):
                said = _refusal(decode_xer, around(whole), held[name], name=name, rules=rules)
                assert why in str(said) and said.offset == place, (clause, around(whole), said)


def test_a_component_with_a_default_is_read_again_once_for_each_level_around_it():
    """What is refused in a string is read a second time where the component around it has a DEFAULT, which DER leaves out,
    and so by each such component around that one: n times for n of them, and not 2^n times."""
    body = "T ::= SEQUENCE { t CHOICE { end NULL, more T } DEFAULT end:NULL, at GeneralizedTime OPTIONAL }"
    kind = types(body + _HOLDERS)["H1"]
    counted, decode = [], xer._decode
    try:
        xer._decode = lambda *args: counted.append(1) or decode(*args)
        for levels in (4, 8, 16):
            for time in ("202609171234", "noon"):
                text = f"{'<t><more>' * levels}<at>{time}</at>{'</more></t>' * levels}"
                counted.clear()
                said = _refusal(decode_xer, f"<H1><T>{text}</T></H1>", kind, name="H1", rules=BASIC)
                assert "GeneralizedTime" in str(said), said
                assert len(counted) <= 8 * levels**2, (levels, time, len(counted))
    finally:
        xer._decode = decode


def test_a_type_of_another_module_has_its_reference_alone_for_a_name():
    """8.3.2, and X.681 14.12: `N.Foo` is called Foo, and an actual parameter that a module hands over what it is called
    where it is written. What is taken out of a type, a class or an object of another module has no name (X.680 26.10)."""
    for order in (("N", "M"), ("M", "N")):
        lowered = lower_modules({name: parse_module(APART[name], name) for name in order})
        kind = lowered["M"].module.types["T"]
        for name, value, text in (
            ("a", [5], "<Foo>5</Foo>"),
            ("b", [5], "<INTEGER>5</INTEGER>"),
            ("c", [5], "<INTEGER>5</INTEGER>"),
            ("d", [5], "<INTEGER>5</INTEGER>"),
            ("e", [5], "<INTEGER>5</INTEGER>"),
            ("f", [5], "<Foo>5</Foo>"),
            ("g", ["5"], "<UTF8String>5</UTF8String>"),
            ("h", Contained(5), "<INTEGER>5</INTEGER>"),
            ("i", [5], "<INTEGER>5</INTEGER>"),
            ("j", {"i": 1, "v": Contained(5)}, "<i>1</i><v><Foo>5</Foo></v>"),
            ("j", {"i": 3, "v": Contained("5")}, "<i>3</i><v><Foo>5</Foo></v>"),
            ("j", {"i": 4, "v": Contained(5)}, "<i>4</i><v><INTEGER>5</INTEGER></v>"),
            ("j", {"i": 5, "v": Contained(5)}, "<i>5</i><v><INTEGER>5</INTEGER></v>"),
            ("j", {"i": 6, "v": Contained(5)}, "<i>6</i><v><Bar>5</Bar></v>"),
            ("k", Contained(5), "<Fob>5</Fob>"),
            ("l", {"i": 1, "v": Contained(5)}, "<i>1</i><v><INTEGER>5</INTEGER></v>"),
        ):
            text = document(f"<{name}>{text}</{name}>")
            assert encode_xer(kind, (name, value), name="T").decode() == text, (order, name)
            assert same_value(kind, decode_xer(text, kind, name="T"), (name, value)), (order, name)


def test_a_string_that_is_encoded_by_xer_has_a_document_of_its_own():
    """Clause 40, X.682 11.6: a whole document, and its element has the name that the type is written with there. Octets
    that are one of another name are no encoding by the rule, and are left as the octets that they are."""
    for clause, of, name in WRITTEN:
        for number, rules in (("0", BASIC), ("1", CANONICAL)):
            body = f"T ::= SEQUENCE {{ s OCTET STRING (CONTAINING {of} ENCODED BY {{2 1 5 {number}}}) }}"
            kind, named = _type(f"{body}\n{NUMBERS}")
            inside = f"<{name}>5</{name}>".encode()
            text = document(f"<s>{inside.hex().upper()}</s>")
            assert encode_xer(kind, {"s": Contained(5)}, **named).decode() == text, (clause, of)
            read = decode_xer(text, kind, rules=rules, **named)
            assert read == {"s": inside, "s.resolved": 5}, (clause, of, read)
            other = document(f"<s>{b'<Other>5</Other>'.hex().upper()}</s>")
            read = decode_xer(other, kind, rules=rules, **named)
            assert read == {"s": b"<Other>5</Other>"}, (clause, of, read)
    # The octets are of that rule and not DER's, so that they can have a time that DER has none of.
    kind, named = _type("T ::= OCTET STRING (CONTAINING GeneralizedTime ENCODED BY {2 1 5 0})")
    inside = b"<GeneralizedTime>202609171234</GeneralizedTime>"
    text = encode_xer(kind, Contained("202609171234"), rules=BASIC, **named)
    assert text.decode() == document(inside.hex().upper())
    assert decode_xer(text, kind, rules=BASIC, **named) == inside


def test_a_later_versions_text_is_read_and_held_to_its_spelling():
    """What this version does not name is passed over (8.6), or told as what a later one added, and is CXER all the same:
    with a blank where BASIC-XER lets a sender put one, beside a tag or before the end of one, the text is another one of
    the same value. An alternative and an item are sent on (X.680 6)."""
    for row in VERSIONS:
        kind, named = _type(row.body)
        sender, sent = _type(row.sender)
        text = document(row.text)
        assert encode_xer(sender, row.value, **sent).decode() == text, row
        read = decode_xer(text, kind, rules=BASIC, **named)
        assert read == row.read or same_value(kind, read, row.read), (row, read)
        canonical = decode_xer(text, kind, **named)
        assert canonical == read or same_value(kind, canonical, read), (row, canonical)
        for rules, given in ((BASIC, read), (BASIC, canonical), (CANONICAL, canonical)):
            again = encode_xer(kind, given, rules=rules, **named).decode()
            assert (again == text) or not _of_later(row.read), (row, rules, again)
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


def test_a_number_has_a_base_that_its_type_has():
    """X.680 21.8: the type says the base of a `realnumber`. A number of another base was written as the text of a value
    that it is not, and one that is too long or too large for base 2 as a text that the reader refused."""
    only = "REAL (0 | -0 | PLUS-INFINITY | WITH COMPONENTS {{..., base ({})}})"
    more = Decimal("9.06139012921147333205269501E55")
    of_two = (Decimal("1.5"), more, Decimal("1E400"))
    for text, holds, refuses, why in (
        (
            only.format(2),
            (1.5, -0.0, 0.0, math.inf),
            of_two,
            "a number of base 10, and those of the type have base 2",
        ),
        (
            only.format(10),
            (Decimal("1.5"), more, -0.0, 0.0, math.inf),
            (1.5,),
            "of base 2, and those of the type have",
        ),
        ("REAL (0 | PLUS-INFINITY)", (0.0, math.inf), (1.5, *of_two), "and the type has none"),
        ("REAL", (1.5, 0.0, math.inf, *of_two), (), ""),
        (
            "REAL (0..1)",
            (1.5, Decimal("1.5"), -0.0),
            (),
            "",
        ),  # to its bounds only the checker holds it
    ):
        kind, named = _type(f"T ::= {text}")
        for rules in (BASIC, CANONICAL):
            for value in holds:
                wrote = encode_xer(kind, value, rules=rules, **named)
                read = decode_xer(wrote, kind, rules=rules, **named)
                assert encode_xer(kind, read, rules=rules, **named) == wrote, (text, value)
            for value in refuses:
                told = str(_refusal(encode_xer, kind, value, rules=rules, **named))
                assert why in told and "21.8" in told, (text, value, told)
    none, named = _type("T ::= REAL (0 | PLUS-INFINITY)")
    for rules in (BASIC, CANONICAL):
        told = str(_refusal(decode_xer, "<T>1.5E0</T>", none, rules=rules, **named))
        assert "a number of base 10, and the type has none (X.680 21.8)" in told, told


def test_the_instructions_of_extended_xer_say_nothing_to_these_rules():
    """X.693 8 and 9 have no word on encoding instructions, which clause 10 and those after it give EXTENDED-XER alone. So
    a module with them has the BASIC-XER and the CXER that it has without, and it says which of them it has, at each
    line (X.680 31.3.2 NOTE 2, 54.4 NOTE 1)."""
    plain = "T ::= SEQUENCE {\na INTEGER,\nb SEQUENCE OF B,\nc UTF8String\n}\nB ::= INTEGER"
    prefixed = (
        plain.replace("a INTEGER", "a [XER: ATTRIBUTE] INTEGER")
        .replace("OF B", 'OF [XER: NAME AS "bit"] B')
        .replace("c UTF8", "c [5] [XER: WHITESPACE REPLACE] UTF8")
    )
    value = {"a": 5, "b": [1, 2], "c": " x"}
    text = document("<a>5</a><b><B>1</B><B>2</B></b><c> x</c>")
    for lines, header, body in (
        ((), "", plain),
        ((3, 4, 5), "", prefixed),
        ((3, 4, 5), "XER INSTRUCTIONS ", prefixed.replace("[XER: ", "[").replace("[5]", "[TAG: 5]")),
        ((8,), "", plain + '\nENCODING-CONTROL XER NAME T.a AS "x" GLOBAL-DEFAULTS MODIFIED-ENCODINGS'),
    ):  # fmt: skip
        source = f"M DEFINITIONS {header}AUTOMATIC TAGS ::= BEGIN\n{body}\nEND"
        node, kind = parse_module(source, "M"), compile_module(source, "M").module.types["T"]
        assert [line for line, reference in node.ignored if reference == "XER"] == list(lines), body
        assert encode_xer(kind, value, name="T").decode() == text, body
        assert decode_xer(text, kind, name="T") == value, body
        assert decode_xer(text.replace("5", " 5 "), kind, name="T", rules=BASIC) == value, body
        assert encode_xer(kind, value, name="T", rules=BASIC).decode() == text, body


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
