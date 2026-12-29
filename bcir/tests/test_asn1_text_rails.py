"""The two TEXT transfer syntaxes read digits with Python's idea of a digit, not X.680's.

Found by sweeping the root cause named in the 2026-08-12 audit — "a wire format parsed with
a host-language parser" — into every place it could still be hiding. It was hiding in five,
all of them in XER and JER, and the reason those two and no others is worth stating: they
carry **UTF-8 by design**. The octet-based rails decode their contents as ASCII first, so a
non-ASCII digit never reaches `int()` there; `decode_utctime` refuses `١٢٣٤٥٦٧٨٩٠١٢Z` at
the ASCII decode and never consults its `\\d` regex. In a text rail there is no such earlier
gate, and `str.isdigit()`, `re`'s `\\d` and `int()` are all Unicode-aware.

X.680 does not leave this open to interpretation. §12.26 names the characters of an arc one
by one, **DIGIT ZERO to DIGIT NINE** of ISO/IEC 10646 and no other, and lets a zero stand
first only where it stands alone.

  * X.680 §19.9  — `<S>٤٢</S>` decoded to the INTEGER 42 (`str.isdigit()`).
  * X.680 §12.9  — the same for a realnumber.
  * X.680 §9.8   — the same for an XER object identifier, which ALSO accepted `1.2.0840`,
                   a second spelling of `1.2.840`. Three functions earlier in the same file
                   `_parse_integer` already refused a leading zero citing §12.8; the arc
                   production needed it just as much and did not have it.
  * X.697 §32    — the same two defects in JER's object-identifier string.
  * X.680 §12.15.8 — the numeric character escape was `int(digits, 16 if x else 10)`, which
                   accepts PEP 515 underscores, a leading PLUS SIGN, surrounding whitespace,
                   every Unicode decimal digit, and — for the hex form — a SECOND `0x`
                   prefix, because `int(s, 16)` strips one. Nine accepted spellings of `A`.

The fix is one predicate the whole model shares rather than five local repairs, because five
local repairs is how there came to be five.

The same gate is missing for the characters of a string and for a time. The octets of a
PrintableString cannot be written for an asterisk, and a JSON string, an XML element and a GSER
StringValue hold one like any other character, so each rule of text asks what the octets answer of
themselves: `values.text_violation`, of what it writes and of what it reads.
"""

from __future__ import annotations

import json
from decimal import Decimal
from functools import partial

from bcir.asn1 import admit, tool
from bcir.asn1.encode_plan import compile_encode_plan
from bcir.asn1.emit import flatten
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.schema import Component, Primitive, Sequence
from bcir.asn1.tags import Universal
from bcir.asn1.values import (
    Asn1Error,
    is_ascii_digits,
    is_number_form,
    is_restricted_string,
    text_violation,
)
from bcir.asn1.xer import XerRules, decode_xer, encode_xer, escape_xmlcstring

#: ARABIC-INDIC DIGIT ZERO..NINE (U+0660..U+0669) and FULLWIDTH DIGIT ZERO..NINE
#: (U+FF10..U+FF19). Both answer True to `str.isdigit()`; neither is in X.680's range.
_ARABIC = "٠١٢٣٤٥٦٧٨٩"
_FULLWIDTH = "０１２３４５６７８９"


def _foreign(ascii_digits: str, table: str = _ARABIC) -> str:
    return "".join(table[int(c)] for c in ascii_digits)


def _refused(fn, what: str) -> str:
    try:
        result = fn()
    except Asn1Error as exc:
        return str(exc)
    raise AssertionError(f"{what}: accepted, returning {result!r}")


def _xer(body: str, universal: int, name: str, rules: XerRules = XerRules.BASIC):
    return decode_xer(f"<S>{body}</S>", Primitive(universal, name), rules=rules, name="S")


# --- the shared predicate ------------------------------------------------------------------


def test_the_digit_predicate_means_what_x680_says() -> None:
    """One predicate, so a sixth site cannot quietly disagree with the other five."""
    for good in ("0", "9", "42", "1234567890"):
        assert is_ascii_digits(good), good
    for bad in ("", "٤٢", "４２", "4_2", "-4", "+4", " 4", "4 ", "٤", "四"):
        assert not is_ascii_digits(bad), bad

    # §12.8 / §12.26 add the leading-zero rule on top.
    for good in ("0", "9", "42", "840"):
        assert is_number_form(good), good
    for bad in ("00", "007", "0840", "٤٢", ""):
        assert not is_number_form(bad), bad


# --- X.693 XER ------------------------------------------------------------------------------


def test_xer_numbers_are_spelled_with_ascii_digits() -> None:
    """§19.9's XMLSignedNumber and §12.9's realnumber, in both foreign digit families."""
    assert _xer("42", Universal.INTEGER, "INTEGER") == 42
    assert _xer("-42", Universal.INTEGER, "INTEGER") == -42
    assert _xer("1.5", Universal.REAL, "REAL") == 1.5

    for table, family in ((_ARABIC, "ARABIC-INDIC"), (_FULLWIDTH, "FULLWIDTH")):
        assert "XMLSignedNumber" in _refused(
            lambda t=table: _xer(_foreign("42", t), Universal.INTEGER, "INTEGER"),
            f"{family} digits as an XER INTEGER",
        )
        assert "XMLSignedNumber" in _refused(
            lambda t=table: _xer("-" + _foreign("42", t), Universal.INTEGER, "INTEGER"),
            f"a negative {family} XER INTEGER",
        )
        assert "realnumber" in _refused(
            lambda t=table: _xer(_foreign("1", t) + "." + _foreign("5", t), Universal.REAL, "REAL"),
            f"{family} digits as an XER REAL",
        )

    assert "XMLSignedNumber" in _refused(
        lambda: _xer("0042", Universal.INTEGER, "INTEGER"), "an XER INTEGER with a leading zero"
    )


def test_an_xer_object_identifier_arc_is_a_number_form() -> None:
    """§9.8 with §12.26: ASCII digits, and no leading zero unless the arc is one digit.

    `1.2.٨٤٠`, `1.2.0840` and `1.2.840` were three spellings of one object identifier.
    """
    oid = Universal.OBJECT_IDENTIFIER
    assert _xer("1.2.840", oid, "OID") == (1, 2, 840)
    assert _xer("2.0.1", oid, "OID") == (2, 0, 1), "a single-digit zero arc is legal"

    for body, why in (
        (f"1.2.{_foreign('840')}", "ARABIC-INDIC digits"),
        (f"1.2.{_foreign('840', _FULLWIDTH)}", "FULLWIDTH digits"),
        ("1.2.0840", "a leading zero"),
        ("1.2.00", "a two-digit zero"),
    ):
        assert "XMLObjectIdentifierValue" in _refused(
            lambda b=body: _xer(b, oid, "OID"), f"{why} in an XER arc"
        )


def test_the_xer_numeric_escape_is_x680s_escape_and_not_pythons_int() -> None:
    """§12.15.8. Nine byte strings decoded to the single character `A`.

    The `&#x0x41;` case is the one that shows this was never a near-miss: `int(s, 16)`
    strips a `0x` prefix, so the hex form accepted its own prefix twice.
    """
    text = Universal.UTF8_STRING
    assert _xer("&#65;", text, "UTF8String") == "A"
    assert _xer("&#x41;", text, "UTF8String") == "A"
    # §12.15.8 says "decimal digits" with no leading-zero rule, unlike `number`, so this
    # stays legal. Pinned so a future tightening is a deliberate decision, not a slip.
    assert _xer("&#0065;", text, "UTF8String") == "A"

    for escape, why in (
        ("&#6_5;", "a PEP 515 underscore"),
        ("&#x4_1;", "a PEP 515 underscore in the hex form"),
        ("&#+65;", "a PLUS SIGN"),
        ("&# 65 ;", "surrounding whitespace"),
        (f"&#{_foreign('65')};", "ARABIC-INDIC digits"),
        (f"&#{_foreign('65', _FULLWIDTH)};", "FULLWIDTH digits"),
        ("&#x0x41;", "a second 0x prefix, which int(s, 16) strips"),
        ("&#-65;", "a MINUS SIGN"),
    ):
        assert "12.15.8" in _refused(
            lambda e=escape: _xer(e, text, "UTF8String"), f"{why} in a numeric escape"
        )

    # The three named escapes are untouched, and so is a document that uses none.
    assert _xer("&amp;&lt;&gt;", text, "UTF8String") == "&<>"
    assert _xer("plain", text, "UTF8String") == "plain"


# --- X.697 JER -------------------------------------------------------------------------------


def test_a_jer_object_identifier_arc_is_a_number_form() -> None:
    """§32 and §33 borrow the same arc production, and had the same two defects.

    JER's own INTEGER path was already safe: its scanner enforces the JSON number grammar
    before converting, which is the pattern the rest of this now follows. An object
    identifier arrives as a JSON *string*, so no number grammar ever guarded it.
    """
    for universal, name, notation in (
        (Universal.OBJECT_IDENTIFIER, "OBJECT IDENTIFIER", "XMLObjectIdentifierValue"),
        (Universal.RELATIVE_OID, "RELATIVE-OID", "XMLRelativeOIDValue"),
    ):
        kind = Primitive(universal, name)
        assert decode_jer('"1.2.840"', kind) == (1, 2, 840)
        assert decode_jer('"2.0.1"', kind) == (2, 0, 1)

        for text, why in (
            (f'"1.2.{_foreign("840")}"', "ARABIC-INDIC digits"),
            (f'"1.2.{_foreign("840", _FULLWIDTH)}"', "FULLWIDTH digits"),
            ('"1.2.0840"', "a leading zero"),
            ('"1.2.8_40"', "a PEP 515 underscore"),
            ('"1.2.+840"', "a PLUS SIGN"),
        ):
            assert notation in _refused(
                lambda t=text, k=kind: decode_jer(t, k), f"{why} in a JER arc"
            )


def test_the_text_rails_still_round_trip_everything_they_encode() -> None:
    """The other half: a guard that rejects the encoder's own output is the worse bug."""
    cases = [
        (Universal.INTEGER, "INTEGER", [0, 1, -1, 42, -42, 10**30, -(10**30)]),
        (Universal.REAL, "REAL", [0.0, Decimal("1.5"), Decimal("-1.5e10"), Decimal("1e-10")]),
        (Universal.OBJECT_IDENTIFIER, "OID", [(1, 2, 840, 113549), (2, 0, 1), (0, 0)]),
        (Universal.UTF8_STRING, "UTF8String", ["", "plain", "&<>", "héllo ✓", "٤٢"]),
    ]
    for universal, name, values in cases:
        kind = Primitive(universal, name)
        for value in values:
            xml = encode_xer(kind, value, name="S")
            assert decode_xer(xml, kind, name="S") == value, (name, value, xml)
            js = encode_jer(kind, value)
            assert decode_jer(js, kind) == value, (name, value, js)

    # A string may of course CONTAIN foreign digits -- they are characters there, not a
    # number, and that distinction is the entire point of the fix.
    text = Primitive(Universal.UTF8_STRING, "UTF8String")
    assert decode_xer(encode_xer(text, "٤٢", name="S"), text, name="S") == "٤٢"


def test_a_number_too_long_to_write_is_refused_by_the_rails_own_error() -> None:
    """DER brings a number of any length, and Python writes none of more than 4,300 digits: a value that a rail has no
    text of is refused as such. One of an enumeration that has no such item is refused for that, and the refusal says how
    long its number is."""
    long = b"\x82\x07\xd0\x01" + bytes(1999)
    integer = Primitive(Universal.INTEGER, "INTEGER")
    listed = Primitive(
        Universal.ENUMERATED, "ENUMERATED", enumeration=(("one", 1),), enum_extensible=True
    )
    rails = {rule: partial(tool.encode, rule=rule) for rule in ("xer", "cxer", "jer", "cjer")}
    rails["GSER"] = encode_gser
    cases = (integer, b"\x02" + long, "digits)"), (listed, b"\x0a" + long, "a number of 15993 bits")
    for kind, octets, words in cases:
        value = tool.decode(kind, octets, "der")
        assert value == 1 << 8 * 1999, kind
        for name, write in rails.items():
            said = _refused(partial(write, kind, value), f"{name} of {kind.name}")
            assert words in said, (kind.name, name, said)
    for name, write in rails.items():
        said = _refused(partial(write, listed, 7), name)
        assert "7 names no enumeration item" in said or name == "GSER" and "7 is no value" in said


# --- the characters of a string, and the instant of a time -----------------------------------

#: Where a repertoire of X.680 41 or the reach of a codec begins or ends, and what lies beside it.
_EDGES = tuple(
    map(
        chr,
        (0x00, 0x08, 0x09, 0x1F, 0x20, 0x29, 0x2A, 0x2B, 0x2F, 0x30, 0x39, 0x3A, 0x3B, 0x3F, 0x40)
        + (0x41, 0x5A, 0x5B, 0x60, 0x61, 0x7A, 0x7B, 0x7E, 0x7F, 0x80, 0xFF, 0x100, 0x800, 0xD7FF)
        + (0xD800, 0xDFFF, 0xE000, 0xFFFD, 0xFFFE, 0xFFFF, 0x10000, 0x10FFFF),
    )
)
_STRING_TYPES = tuple(u for u in Universal if is_restricted_string(u))
#: X.680 41.10: the characters no rule of XML carries, whatever type they are in.
_NOT_IN_XML = frozenset("\ufffe\uffff")
#: X.697 38.2, 7.4.5: the types whose JSON string is the hexadecimal digits of X.690 8.23.5's octets.
_AS_OCTETS = frozenset(
    {
        Universal.TELETEX_STRING,
        Universal.VIDEOTEX_STRING,
        Universal.GRAPHIC_STRING,
        Universal.GENERAL_STRING,
        Universal.OBJECT_DESCRIPTOR,
    }
)


def _takes(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except Asn1Error:
        return False
    return True


def _own(universal: int, character: str) -> bool:
    """Whether the checker, whose repertoires are its own, has `character` in the type."""
    return admit.violations(Primitive(universal, "S"), character) == []


def test_a_rule_of_text_writes_the_characters_that_the_octet_rules_have() -> None:
    """Every restricted string type, at every edge: a character that is not of the type is refused
    by JER, XER and GSER as by DER, OER and PER, and one that is of it is written by all of them,
    but for the two that XML has no place for."""
    refused = 0
    for universal in _STRING_TYPES:
        kind = Primitive(universal, "S")
        for character in _EDGES:
            want = _own(universal, character)
            refused += not want
            assert (text_violation(universal, character) is None) is want, (universal, character)
            for rule in tool.RULE_NAMES:
                if rule == "ber":
                    continue  # it has no encoder of its own
                has = want and not (rule in ("cxer", "xer") and character in _NOT_IN_XML)
                took = _takes(tool.encode, kind, character, rule)
                assert took is has, (universal.name, hex(ord(character)), rule)
            took = _takes(encode_gser, kind, character)
            assert took is want, (universal.name, hex(ord(character)), "gser")
    assert refused > 100, refused


def test_a_rule_of_text_reads_the_characters_that_the_octet_rules_have() -> None:
    """The same of a peer's document, written here by hand: a JSON escape can name any character, and even
    half of a surrogate pair, which is none. An XML numeric escape can name those alone that may stand as
    themselves (X.680 12.15.8), and a control character is an element (12.15.5)."""
    for universal in _STRING_TYPES:
        kind = Primitive(universal, "S")
        for character in _EDGES:
            want, where = _own(universal, character), (universal.name, hex(ord(character)))
            if universal not in _AS_OCTETS:
                took = _takes(decode_jer, json.dumps(character), kind, rules=JerRules.BASIC)
                assert took is want, where
            control = character < " " and character not in "\t\n\r"
            escaped = f"<S>&#{ord(character)};</S>"
            took = _takes(decode_xer, escaped, kind, rules=XerRules.BASIC, name="S")
            assert took is (want and not control and character not in _NOT_IN_XML), where
            if control:
                element = f"<S>{escape_xmlcstring(character)}</S>"
                assert _takes(decode_xer, element, kind, name="S") is want, where
            if not 0xD800 <= ord(character) <= 0xDFFF:  # a surrogate has no UTF-8
                assert _takes(decode_gser, f'"{character}"'.encode(), kind) is want, where


def test_a_rule_of_text_holds_a_time_to_its_notation_and_the_calendar() -> None:
    """X.680 46 and 47: what is no time in the octet rules is none in a JSON string, in an XML
    element or in a GSER StringValue, and each spelling that the notation has is one in all three."""
    utc, generalized = Universal.UTC_TIME, Universal.GENERALIZED_TIME
    for universal, text, is_one in (
        (utc, "9901010000Z", True),
        (utc, "990101000000+0100", True),
        (utc, "991331235959Z", False),  # a thirteenth month
        (utc, "990101000000", False),  # neither Z nor an offset
        (utc, "today", False),
        (utc, "", False),
        (generalized, "2024022923", True),
        (generalized, "20240229235959,5Z", True),
        (generalized, "20240229235959.5-0330", True),
        (generalized, "20230229235959Z", False),  # no such day in 2023
        (generalized, "2024-02-29", False),
        (generalized, "\u0662\u0660240229235959Z", False),  # two Arabic-Indic digits
    ):
        kind = Primitive(universal, "T")
        for write, read, document, basic in (
            (encode_jer, decode_jer, json.dumps(text), {"rules": JerRules.BASIC}),
            (encode_xer, decode_xer, f"<T>{text}</T>", {"rules": XerRules.BASIC, "name": "T"}),
            (encode_gser, decode_gser, f'"{text}"'.encode(), {}),
        ):
            assert _takes(write, kind, text, **basic) is is_one, (universal.name, text)
            assert _takes(read, document, kind, **basic) is is_one, (universal.name, text)
            assert not is_one or read(document, kind, **basic) == text, (universal.name, text)


def test_a_value_stream_holds_the_characters_of_its_string_types() -> None:
    """The plan rail writes every rule from one stream (`emit.flatten`), in Python and in C, which
    has no type to hold a string to: so the stream is where one is held."""
    for universal in (
        Universal.UTF8_STRING,
        Universal.NUMERIC_STRING,
        Universal.PRINTABLE_STRING,
        Universal.IA5_STRING,
        Universal.VISIBLE_STRING,
    ):
        kind = Sequence((Component("s", Primitive(universal, "S")),), "T")
        plan = compile_encode_plan(kind, module="M", type_name="T")
        for character in _EDGES:
            took = _takes(flatten, plan, {"s": character})
            assert took is _own(universal, character), (universal.name, hex(ord(character)))
        assert not _takes(flatten, plan, {"s": 1}), universal.name
