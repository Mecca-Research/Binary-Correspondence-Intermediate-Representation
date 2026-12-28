"""X.693 (02/2021) clause by clause: a type and a value of it, the one text that CXER has for the value, the other
texts of it that a BASIC-XER sender may choose, and texts that are no encoding of the type.

BASIC-XER reads each text of a value (X.693 7.3) and writes one of them; CXER writes and reads the first alone (7.4).
`ROWS` is what one version of a type has, and `VERSIONS` what a decoder makes of the text of another one (8.6), where
CXER is what a `Later` came in. `NO_VALUE` is what an encoder refuses, and `NO_SPELLING` the texts of values that CXER
has none for.

Every type is T, and a text is what stands between `<T>` and `</T>`: `document` has both round it. `DOCUMENTS` is about
what is round a value, and has whole documents. An XER document is a value in X.680's XML value notation, so that most
of the clauses here are that standard's; those without a name are X.693's.
"""

from __future__ import annotations

from decimal import Decimal
from typing import NamedTuple

from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.schema import Contained, Later
from bcir.asn1.values import BitString
from bcir.asn1.xer import XML_PROLOG
from bcir.frontends.asn1 import compile_module


class Row(NamedTuple):
    clause: str
    body: str  # of a module in which T is the type
    value: object
    text: str  # CXER's
    others: tuple[str, ...] = ()  # and what else is an encoding of the value
    refused: tuple[tuple[str, str], ...] = ()  # and what is none of the type, with why


class NoValue(NamedTuple):
    clause: str
    body: str
    value: object
    why: str
    basic: str = ""  # what BASIC-XER writes, whose sender may take digits for a value


class NoSpelling(NamedTuple):
    clause: str
    body: str
    text: str
    value: object  # which BASIC-XER reads
    why: str  # CXER refuses it


class Held(NamedTuple):
    clause: str
    body: str
    text: str  # which BASIC-XER reads
    at: str  # the first tag of the element that is refused
    why: str


class Version(NamedTuple):
    clause: str
    body: str
    sender: str  # the module's body in the version of who sent the text
    value: object  # of that version
    text: str  # its CXER
    read: object  # what is read there


def types(body: str, tags: str = "AUTOMATIC TAGS") -> dict:
    return compile_module(f"M DEFINITIONS {tags} ::= BEGIN\n{body}\nEND", "x693").module.types


def document(text: str) -> str:
    return f"<T>{text}</T>" if text else "<T/>"


def _each(why: str, *texts: str) -> tuple:
    return tuple((text, why) for text in texts)


#: X.680 Table 3 (12.15.5): the element of a string for each control character that it cannot have as itself.
CONTROLS = {
    code: name
    for code, name in zip(
        (code for code in range(32) if chr(code) not in "\t\n\r"),
        "nul soh stx etx eot enq ack bel bs vt ff so si dle dc1 dc2 dc3 dc4 nak syn etb can em sub esc "
        "is4 is3 is2 is1".split(),
        strict=True,
    )
}

_ONE = "a document has one element"
_NO_TAG = "is no tag"
_NO_NAME = "is no name of an XER element"
_ALONE = "a value of this type is elements alone"
_ONE_ELEMENT = "a value of this type is one element"
_PAIR = "is an empty-element tag here, and no pair of tags"
_NO_NUMBER = "is no XMLSignedNumber"
_NO_REAL = "is not a realnumber (X.680 12.9)"
_NO_ESCAPE = "is none of the escapes of a string"
_NO_CHARACTER = "is a reference to no character"
_TEXT_ALONE = "an element is in a value that is a text alone"

_INT, _TEXT = "T ::= INTEGER", "T ::= UTF8String"

DOCUMENTS = (
    # 8.1.1, 8.2.1: a prolog or none, with white-space after it, and one element. This reader takes a byte order mark
    # and white-space round the element without a prolog too, which say nothing.
    Row("8.1.1", _INT, 5, "<T>5</T>", (
        XML_PROLOG + "<T>5</T>",
        XML_PROLOG + "\r\n\t <T>5</T>",
        " <T>5</T>",
        "<T>5</T>\r\n",
        "\ufeff<T>5</T>",
        "\ufeff" + XML_PROLOG + "<T>5</T>",
    ), (
        *_each(_ONE, "", "5", XML_PROLOG, "<T>5</T><T>5</T>", "<T>5</T>5", "<T/><T/>", "<T>5</T></T>"),
        *_each(_ONE, "\ufeff\ufeff<T>5</T>", "<T>5</T>\ufeff"),
        *_each("<T> has no end tag", "<T>5", "<T><T>5</T>"),
        ("<T>5</U>", "</U> ends no element that is open here"),
        *_each("</T> ends no element that is open here", "</T>", "<T><U>5</T></U>"),
    )),
    # 8.1.2: what XML has and BASIC-XER has not, wherever it stands.
    Row("8.1.2", _INT, 5, "<T>5</T>", (), (
        *_each("a comment is no part", "<!-- 5 --><T>5</T>", "<T><!-- 5 -->5</T>", "<T>5<!----></T>", "<T>5</T><!---->"),
        *_each("a processing instruction is no part", "<?go?><T>5</T>", "<T>5<?go?></T>", "<T>5</T><?go?>"),
        ("<T><![CDATA[5]]></T>", "a CDATA section is no part"),
        *_each("a document type declaration is no part", "<!DOCTYPE T><T>5</T>", "<T>5</T><!DOCTYPE T>"),
        *_each("the ATTRIBUTE instruction of EXTENDED-XER", '<T a="5">5</T>', "<T a>5</T>", '<T xmlns="urn:x">5</T>'),
        ("<x:T>5</x:T>", "the NAMESPACE instruction of EXTENDED-XER"),
    )),
    # 8.2.1, 8.2.2: one prolog, to the octet.
    Row("8.2.1", _INT, 5, "<T>5</T>", (XML_PROLOG + "<T>5</T>",), (
        *_each("the only XML prolog of an XER document", *(prolog + "<T>5</T>" for prolog in (
            '<?xml version="1.0"?>',
            '<?xml version="1.0" encoding="utf-8"?>',
            '<?xml version="1.0" encoding="UTF-16"?>',
            '<?xml version="1.1" encoding="UTF-8"?>',
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            "<?xml version='1.0' encoding='UTF-8'?>",
            '<?xml version="1.0"  encoding="UTF-8"?>',
            '<?xml version="1.0"\nencoding="UTF-8"?>',
            '<?xml version="1.0" encoding="UTF-8" ?>',
        ))),
        *_each("a processing instruction is no part", f" {XML_PROLOG}<T>5</T>", f"{XML_PROLOG * 2}<T>5</T>"),
    )),
    # 8.3.1 and X.680 14.2, 12.2, 12.3: the element is named by the type.
    Row("8.3.1", _INT, 5, "<T>5</T>", (), (
        ("<U>5</U>", "the document element is <U>, and not <T>"),
        ("<t>5</t>", "the document element is <t>, and not <T>"),
        ("<INTEGER>5</INTEGER>", "the document element is <INTEGER>, and not <T>"),
        *_each(_NO_NAME, *(f"<{name}>5</{name}>" for name in ("T.x", "T--x", "T-", "5", "1XML", "T_x", "_T", "\u00c9", ""))),
    )),
    # X.680 12.1.4 and 16.2: white-space after the name in a tag and none before it, where `&` stands.
    Row("8.3.4", _INT, 5, "<T>5</T>", ("<T >5</T>", "<T>5</T\r\n\t >", "<T\n>\t5\r</T >"), (
        *_each(_NO_NAME, "< T>5</T>", "<T>5</ T>", "<T>5< /T>", "<T\u00a0>5</T>", "<T\x0b>5</T>", "<T\x0c>5</T>"),
        *_each(_NO_TAG, "<T>5</T", "<T>5</T/>", "</T/>"),
        ("<T>5</T>>", _ONE),
    )),
    # X.680 16.5: an empty-element tag, or two with nothing between them.
    Row("X.680 16.5", "T ::= NULL", NULL, "<T/>", ("<T />", "<T\n\n/>", "<T></T>", "<T> </T >"), (
        *_each(_NO_TAG, "<T/ >", "<T//>", "<T/"),
    )),
)  # fmt: skip

_SCALARS = (
    # 8.1.4: four characters, where a module has more of them (X.680 12.1.6); and 8.1.5's escapes are EXTENDED-XER's.
    Row("8.1.4", _INT, 5, "5", ("\t5", "5\n", "\r5", " 5  "), _each(
        _NO_NUMBER,
        *(f"5{character}" for character in "\u00a0\u0085\u2028\u3000\ufeff\u200b\x0b\x0c"),
        "5&#32;",
        "&#10;5",
    )),
    Row("X.680 24.3", "T ::= NULL", NULL, "", (" ", "\r\n\t "), (
        *_each("a NULL has nothing in it", "\u00a0", "0", "NULL"),
        ("<NULL/>", _TEXT_ALONE),
    )),
    # 8.3.5: an empty element alone.
    Row("8.3.5", "T ::= BOOLEAN", True, "<true/>", ("<true />", "\n <true/>\n"), (
        *_each(_ALONE, "true", "1", "<true/>."),
        *_each(_ONE_ELEMENT, "", "<true/><true/>"),
        ("<true></true>", _PAIR),
        ("<True/>", "a value is <true/> or <false/>, not 'True' (8.3.5)"),
        ("<yes/>", "a value is <true/> or <false/>, not 'yes' (8.3.5)"),
    )),
    Row("8.3.5", "T ::= BOOLEAN (TRUE)", False, "<false/>"),  # a rule asks no constraint (LangRef 17)
    # 8.3.6 with X.680 12.8, 19.9 and 19.13: a number, with no needless zero and no sign of a zero.
    Row("8.3.6", "T ::= INTEGER { seven(7) }", 7, "7", (" 7",), (
        *_each(_NO_NUMBER, "", "07", "+7", "7.0", "7 7", "seven", "&#55;", "\u0667", "\uff17", "0x7", "7_0"),
        ("<seven/>", _TEXT_ALONE),
    )),
    Row("8.3.6", _INT, -(10**30), "-1" + "0" * 30, (), _each(_NO_NUMBER, "- 1", "--1", "-01")),
    Row("X.680 19.13", _INT, 0, "0", (), _each(_NO_NUMBER, "-0", "00")),
    # 8.3.7: the identifier, and never the number.
    Row("8.3.7", "T ::= ENUMERATED { dark-red(3), blue(0) }", 3, "<dark-red/>", ("\n<dark-red\t/>",), (
        *_each(_ALONE, "dark-red", "3"),
        ("<dark-red></dark-red>", _PAIR),
        *_each("is not an enumeration identifier", "<darkred/>", "<Dark-red/>", "<green/>"),
        *_each(_ONE_ELEMENT, "", "<blue/><dark-red/>"),
    )),
    # 8.6.4: one of a later version (`VERSIONS`) is an identifier too.
    Row("8.6.4", "T ::= ENUMERATED { red, ... }", 0, "<red/>", (), _each(
        "is not an enumeration identifier", "<Blue/>", "<_XMLblue/>", "<SET_OF/>",
    )),
    # 9.2 with X.680 12.9: which texts are a number, of which CXER has one. No digit 0 leads another digit, nor a
    # zero with a fraction or an exponent, and an exponent may have both a sign and zeros.
    Row("9.2.1", "T ::= REAL", 0.0, "0", ("0.", " 0 "), _each(
        _NO_REAL, "0.0", "0E5", "0.E5", "00", "+0", ".0", "0,0", "",
    )),
    Row("9.2.1", "T ::= REAL", -0.0, "-0", ("-0.",), _each(_NO_REAL, "-0.0", "- 0")),
    Row("9.2.3", "T ::= REAL", Decimal("1.5"), "1.5E0", (
        "1.5", "1.50", "1.5e0", "1.5E+0", "1.5E-0", "1.5E00", "15E-1", "150.0E-002", "0.15e+01", "0.015E2", " 1.5E0\n",
    ), (
        *_each(_NO_REAL, "01.5", "+1.5", "1,5", ".15E1", "1.5E", "1.5 E0", "1.5E0.0", "0x1.8p0", "\u0661.5", "one"),
        ("<one/>", "'one' is not an XMLSpecialRealValue"),
        ("1.5<nul/>", _ALONE),
    )),
    Row("9.2.3", "T ::= REAL", Decimal(-100), "-1.0E2", ("-100", "-1.E2", "-100.", "-1E2", "-1.0E2 ")),
    Row("9.2.4", "T ::= REAL", Decimal("0.05"), "5.0E-2", ("0.05", "5E-2", "5.0e-02")),
    Row("9.2.3", "T ::= REAL (WITH COMPONENTS {..., base (2)})", 0.1, "1.0E-1", ("0.1",)),  # X.680 21.8
    # 8.3.8: the values that are no number.
    Row("8.3.8", "T ::= REAL", float("-inf"), "<MINUS-INFINITY/>", (" <MINUS-INFINITY /> ",), (
        ("<MINUS-INFINITY></MINUS-INFINITY>", _PAIR),
        *_each(_NO_REAL, "-INF", "MINUS-INFINITY"),
        *_each("is not an XMLSpecialRealValue", "<minus-infinity/>", "<nul/>"),
        ("-<PLUS-INFINITY/>", _ALONE),
        ("<MINUS-INFINITY/><MINUS-INFINITY/>", _ONE_ELEMENT),
    )),
    Row("8.3.8", "T ::= REAL", float("nan"), "<NOT-A-NUMBER/>", (), (
        *_each(_NO_REAL, "NaN", "NOT-A-NUMBER"),
        ("<NaN/>", "is not an XMLSpecialRealValue"),
    )),
    Row("8.3.8", "T ::= REAL", float("inf"), "<PLUS-INFINITY/>"),
    # 9.3.1, 9.4 with X.680 12.11, 12.13 and 8.3.4: white-space anywhere in the digits, and digits of either case.
    Row("9.3.1", "T ::= BIT STRING", BitString(b"\x50", 4), "0101", ("01 01", "\n0\t1\r01 "), (
        *_each("is not an xmlbstring", "0102", "01&#32;01", "01\u00a001", "'0101'B"),
        ("01<nul/>01", _TEXT_ALONE),
    )),
    Row("9.3.1", "T ::= BIT STRING", BitString(b"", 0), "", ("  ",)),
    Row("9.3.1", "T ::= BIT STRING", BitString(b"\x40", 4), "0100", ("01 00",)),  # zeros at the end say something here
    # 8.3.9, 9.3.2 with X.680 22.7: no names of bits, and where a type has such, no zeros at the end.
    Row("9.3.2", "T ::= BIT STRING { a(0), d(3) }", BitString(b"\x80", 7), "1", ("10", "1000 0000 0"), (
        ("<a/>", _TEXT_ALONE),
        ("a", "is not an xmlbstring"),
    )),
    Row("9.3.2", "T ::= BIT STRING { a(0), d(3) }", BitString(b"", 0), "", ("0", "0000")),
    Row("9.3.2", "T ::= BIT STRING { a(0), d(3) } (SIZE (4))", BitString(b"\x80", 4), "1", ("1000", "10")),
    Row("9.4", "T ::= OCTET STRING", b"\x0a\xff", "0AFF", ("0aff", "0A FF", " 0\nA\tF f "), (
        *_each("is not an xmlhstring of whole octets", "0AF", "0AFG", "0A&#x20;FF", "\uff10AFF", "0x0AFF", "0A\u00a0FF"),
        ("0A<nul/>FF", _TEXT_ALONE),
    )),
    Row("9.4", "T ::= OCTET STRING", b"", "", ("\n",)),
)  # fmt: skip

_STRINGS = (
    # X.680 41.9: every character between the tags is the string's, white-space at both ends among them.
    Row("X.680 41.9", _TEXT, " a b\n", " a b\n", ("&#32;a&#x20;b&#10;", "&#x20;a&#032;b&#x000A;")),
    Row("X.680 41.9", _TEXT, "", ""),
    Row("X.680 41.9", _TEXT, " ", " ", ("&#32;",)),
    # X.680 12.15.2, 12.15.4: three characters that are markup, by a name or by their number.
    Row("X.680 12.15.4", _TEXT, "a<b>&c", "a&lt;b&gt;&amp;c", (
        "a&#60;b&#62;&#38;c",
        "a&#x3c;b&#x3E;&#x26;c",
        "&#97;&lt;b&#x3e;&amp;c",
    ), (
        *_each("12.15.2", "a>b", "]]>"),
        ("a<b", _NO_TAG),
        *_each(_NO_ESCAPE, "a&b", "a&b;", "&quot;", "&apos;", "&nbsp;", "&AMP;", "&amp", "& amp;", "&amp ;", "&"),
    )),
    # X.680 12.15.8: a number, or after a small x a hexadecimal one, of a character that may stand there as itself.
    Row("X.680 12.15.8", _TEXT, "\u00e9\U0001f600", "\u00e9\U0001f600", (
        "&#233;&#128512;",
        "&#xE9;&#x1F600;",
        "&#x00e9;&#0000128512;",
    ), (
        *_each(_NO_ESCAPE, "&#XE9;", "&#x;", "&#;", "&# 233;", "&#2 33;", "&#-233;", "&#+233;", "&#2_33;", "&#xx41;"),
        *_each(_NO_ESCAPE, "&#0x41;", "&#\u0662;", "&#233", "&#99999999999;", "&#E9;"),
        *_each(_NO_ESCAPE, "&#4294967361;", "&#x100000041;"),  # 65 in the 32 bits that a reader in C may have
        *_each(_NO_CHARACTER, "&#x110000;", "&#1114112;", "&#0;", "&#1;", "&#x1F;", "&#xD800;", "&#xDFFF;", "&#xFFFE;"),
        *_each(_NO_CHARACTER, "&#65535;"),
    )),
    # X.680 12.15.5: an element for a control character, in one spelling, and never its number (12.15.8).
    Row("X.680 12.15.5", _TEXT, "a\x00b\x1f", "a<nul/>b<is1/>", ("&#97;<nul/>&#98;<is1/>",), (
        *_each("is no character of a string", "<nul />", "<nul></nul>", "<NUL/>", "<tab/>", "<lf/>", "<is5/>", "<b>a</b>"),
        *_each("X.680 12.15.5", "a\x00", "\x1f"),
        *_each("X.680 12.15.1", "\ufffe", "a\uffff"),
    )),
    *(Row("X.680 12.15.5", _TEXT, chr(code), f"<{name}/>") for code, name in CONTROLS.items()),
    Row("X.680 12.15.5", _TEXT, "\t\n\r\x7f\x80", "\t\n\r\x7f\x80", ("&#9;&#10;&#13;&#127;&#128;",)),
    # 8.3.3: hyphens, solidi and asterisks begin no comment.
    Row("8.3.3", _TEXT, "a--b/*c*/--", "a--b/*c*/--", ("a&#45;-b/*c*/--",)),
    # 8.1.3: the ends of what UTF-8 has of ISO/IEC 10646.
    Row("8.1.3", _TEXT, "\u00fc\ud7ff\ue000\ufffd\U0010ffff", "\u00fc\ud7ff\ue000\ufffd\U0010ffff"),
    # X.680 41: the characters of the type, whatever escape one has.
    Row("X.680 41", "T ::= NumericString", "1 2", "1 2", ("&#49; 2",), _each("NumericString", "1-2", "&#65;")),
    Row("X.680 41", "T ::= PrintableString", "a'(b)", "a'(b)", (), _each("PrintableString", "a*", "a&amp;")),
    Row("X.680 41", "T ::= VisibleString", "a~", "a~", (), _each("VisibleString", "a\n", "\u00e9", "a<nul/>")),
    Row("X.680 41", "T ::= IA5String", "a\x01\n", "a<soh/>\n", (), _each("IA5String", "\u00e9")),
    Row("X.680 41", "T ::= BMPString", "\uffee", "\uffee", ("&#xFFEE;",), _each("BMPString", "\U0001f600", "&#x1F600;")),
    Row("X.680 41", "T ::= UniversalString", "\U0001f600", "\U0001f600", ("&#x1f600;",)),
    Row("X.680 41", "T ::= TeletexString", "\u00e9z", "\u00e9z", ("&#xE9;z",), _each("TeletexString", "\u0105")),
    Row("X.680 41", "T ::= VideotexString", "v", "v"),
    Row("X.680 41", "T ::= GraphicString", "a b", "a b"),
    Row("X.680 41", "T ::= GeneralString", "a\x07", "a<bel/>"),
    Row("X.680 48.5", "T ::= ObjectDescriptor", " <x> ", " &lt;x&gt; ", ("&#32;&lt;x&#62; ",)),
)  # fmt: skip

_NAMES = (
    # 9.8 with X.680 32.3 to 32.10: a number, a name with its number, which says no more, or alone a name that X.660
    # gives the arc.
    Row("9.8", "T ::= OBJECT IDENTIFIER", Oid((1, 0, 8601, 1)), "1.0.8601.1", (
        "iso.standard.8601.calendar-date(1)",
        "iso(1).standard(0).8601.anything-at-all(1)",
        "iso.0.8601.1",
        " 1.0.8601.1\n",
        "other(1).name(0).x(8601).y(1)",
    ), (
        *_each(
            "is no component of an XMLObjectIdentifierValue",
            "iso.standard.8601.calendar-date", "iso.member.8601.1", "1.0.8601.x (1)", "1. 0.8601.1", "1.0.8601.X(1)",
            "1.0.8601.01", "1.0.8601.", "1..8601.1", "1 0 8601 1", "1.0.8601.x(01)", "1.0.8601.\u0661", "", "1,0,8601,1",
        ),
        ("1.0.8601.<x/>", _TEXT_ALONE),
        *_each("OBJECT IDENTIFIER", "1", "3.1", "1.40"),
    )),
    # And the arcs that always have their number: two of X.660 A.3.2, and those beneath a later name of the root's (A.6.2).
    Row("9.8", "T ::= OBJECT IDENTIFIER", Oid((0, 0, 24, 660)), "0.0.24.660", (
        "itu-t.recommendation.x.660",
        "ccitt(0).recommendation.x(24).660",
        "itu-r(0).recommendation(0).x(24).660",
    ), (
        ("itu-r.recommendation.x.660", "is no component of an XMLObjectIdentifierValue"),
        ("itu-r(0).recommendation.24.660", "recommendation(0), beneath 'itu-r'"),
        ("itu-t.r-recommendation.24.660", "written with its number, r-recommendation(5) (X.660 A.3.2)"),
        ("itu-t.data.24.660", "written with its number, data(9) (X.660 A.3.2)"),
        ("joint-iso-itu-t.country.840", "written with its number, country(16) (X.660 A.5.5)"),
    )),
    Row("9.9", "T ::= RELATIVE-OID", RelativeOid((8601, 3, 2)), "8601.3.2", ("8601.pci(3).2", " 8601.3.2"), _each(
        "is no component of an XMLRelativeOIDValue", "iso.3.2", "8601.03.2", "8601. 3.2", "",
    )),
    # X.680 34.3 and 35.3: solidi and labels, which are items apart and may have white-space between them (12.1.4).
    Row("X.680 34.3", "T ::= OID-IRI", "/ISO/Reg-Auth", "/ISO/Reg-Auth", (
        " /ISO/Reg-Auth",
        "/ISO / Reg-Auth",
        "/ ISO/\nReg-Auth\t",
    ), _each(
        "OID-IRI", "ISO/Reg-Auth", "/ISO//Reg-Auth", "/ISO/Reg Auth", "/ISO/", "&#47;ISO", "", "/ISO/-x", "/ISO/40", "/3/1",
    )),
    Row("X.680 35.3", "T ::= RELATIVE-OID-IRI", "a/7", "a/7", ("a / 7", " a/7 "), _each(
        "RELATIVE-OID-IRI", "/a/7", "a/07", "a/", "a b",
    )),
)  # fmt: skip

_TIMES = (
    # 9.10, 9.11 with X.680 46.3, 47.3: UTC with its seconds, no zero at the end of a fraction and a full stop before
    # it. Both are strings (46.5, 47.5): no white-space is round one, and any character of it may be its number.
    Row("9.10", "T ::= SEQUENCE { t GeneralizedTime }", {"t": "20260917123400.5Z"}, "<t>20260917123400.5Z</t>", (
        "<t>20260917123400.50Z</t>",
        "<t>20260917123400,5Z</t>",
        "<t>20260917143400.5+0200</t>",
        "<t>20260917143400.5+02</t>",
        "<t>2026091712340&#48;.5&#x5A;</t>",
    ), _each(
        "46.3", "<t> 20260917123400Z</t>", "<t>20260917123400Z\n</t>", "<t>20261317123400Z</t>", "<t>2026-09-17T12:34:00Z</t>",
        "<t>20260917240000Z</t>", "<t/>",
    )),
    Row("9.10", "T ::= GeneralizedTime", "20260917123400Z", "20260917123400Z", ("202609171234Z", "202609171234.0Z")),
    Row("9.11", "T ::= UTCTime", "260917123400Z", "260917123400Z", ("2609171234Z", "2609171434+0200"), _each(
        "47.3", "260917123400", "20260917123400Z", "260917240000Z", " 260917123400Z", "2609171434+02",
    )),
    # 9.13 with X.680 38.4: one notation each, and no escape in it, but white-space round it (16.2).
    Row("9.13", "T ::= DATE", "2026-09-17", "2026-09-17", (" 2026-09-17\n",), _each(
        "DATE", "20260917", "2026-9-17", "2026-02-29", "2026&#45;09-17", "2026-09 -17", "",
    )),
    Row("9.13", "T ::= TIME-OF-DAY", "12:34:56", "12:34:56", (" 12:34:56",), _each("TIME-OF-DAY", "12:34", "25:00:00")),
    Row("9.13", "T ::= DATE-TIME", "2026-09-17T12:34:56", "2026-09-17T12:34:56", (), _each(
        "DATE-TIME", "2026-09-17 12:34:56", "2026-09-17", "2026-09-17T12:34:56Z",
    )),
    # 9.13 a) and d): a full stop, and of the zeros none but the last component.
    Row("9.13", "T ::= DURATION", "P1Y3DT0.50H", "P1Y3DT0.50H", ("P1Y0M3DT0.50H", "P1Y3DT0,50H", " P1Y3DT0.50H "), _each(
        "DURATION", "1Y3D", "P", "P1D3Y", "P1Y 3D",
    )),
    Row("9.13", "T ::= DURATION", "PT0S", "PT0S", ("P0DT0S",)),
)  # fmt: skip

_J = "j BOOLEAN DEFAULT TRUE"
_FIVE = "T ::= SEQUENCE { a INTEGER DEFAULT 5, b BOOLEAN DEFAULT TRUE }"
_ADDED = "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, c INTEGER DEFAULT 5, ..., z NULL }"
_SORTED = "T ::= SET { a [5] INTEGER, b [2] BOOLEAN, ..., [[ e [3] INTEGER, f [6] INTEGER ]], d [7] INTEGER DEFAULT 4 }"

_COMPONENTS = (
    # X.680 25.18 to 25.20: an element for each component, by its name and in the order of the type.
    Row("X.680 25.20", "T ::= SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, c NULL }", {"a": 1, "c": NULL}, "<a>1</a><c/>", (
        "<a>1</a><c></c>",
        "\n  <a> 1 </a>\n  <c />\n",
        "<a >1</a ><c\n></c\n>",
    ), (
        ("<c/><a>1</a>", "<a> is out of the order of the type"),
        ("<a>1</a>", "mandatory component 'c' is missing"),
        ("", "mandatory component 'a' is missing"),
        ("<a>1</a><a>1</a><c/>", "<a> is there twice"),
        ("<a>1</a><d/><c/>", "<d> is none of its parts, and it has no extension marker"),
        ("<a>1</a><INTEGER>1</INTEGER><c/>", "<INTEGER> is none of its parts"),
        ("<A>1</A><c/>", "<A> is none of its parts"),
        *_each(_ALONE, "<a>1</a>,<c/>", "1<c/>", "<a>1</a><c/>\u00a0"),
        ("<a>1</a><b/><c/>", _ONE_ELEMENT),  # there is no word for an absent component
    )),
    Row("X.680 25.19", "T ::= SEQUENCE { a INTEGER OPTIONAL }", {}, "", ("\n",)),
    Row("X.680 25.19", "T ::= SEQUENCE {}", {}, "", (), (("<a/>", "<a> is none of its parts"), ("-", _ALONE))),
    # 9.5, 9.6.3: at its DEFAULT a component is always there under CXER, and BASIC-XER leaves it to the sender.
    Row("9.5", _FIVE, {"a": 5, "b": False}, "<a>5</a><b><false/></b>", ("<b><false/></b>",)),
    Row("9.5", _FIVE, {"a": 5, "b": True}, "<a>5</a><b><true/></b>", (
        "",
        "<a>5</a>",
        "<b><true/></b>",
    )),
    Row("9.5", "T ::= SEQUENCE { a SEQUENCE { b INTEGER DEFAULT 5 } DEFAULT {} }", {"a": {"b": 5}}, "<a><b>5</b></a>", (
        "",
        "<a/>",
        "<a></a>",
    )),
    Row("9.5", "T ::= SEQUENCE { l SEQUENCE OF INTEGER DEFAULT {} }", {"l": []}, "<l/>", ("", "<l></l>")),
    Row("9.6.3", 'T ::= SET { a [1] INTEGER, d [0] UTF8String DEFAULT "x" }', {"a": 1, "d": "x"}, "<d>x</d><a>1</a>", (
        "<a>1</a>",
        "<a>1</a><d>x</d>",
        "<a>1</a><d>&#120;</d>",
    )),
    # 9.6.1 with X.680 8.6: the root by its tags, an untagged CHOICE by its smallest; X.680 27.9 has any order.
    Row("9.6.1", "T ::= SET { a [5] INTEGER, b [2] BOOLEAN, c [APPLICATION 9] NULL }", {"a": 1, "b": True, "c": NULL},
        "<c/><b><true/></b><a>1</a>", ("<a>1</a><b><true/></b><c/>", "<b><true/></b><a>1</a><c/>"), (
        ("<c/><b><true/></b>", "mandatory component 'a' is missing"),
        ("<c/><b><true/></b><a>1</a><c/>", "<c> is there twice"),
        ("<c/><b><true/></b><a>1</a><d/>", "<d> is none of its parts"),
    )),
    Row("9.6.1", "T ::= SET { a [5] INTEGER, b CHOICE { p [7] INTEGER, q CHOICE { r [3] INTEGER, s [9] NULL } } }",
        {"a": 1, "b": ("p", 2)}, "<b><p>2</p></b><a>1</a>", ("<a>1</a><b><p>2</p></b>",)),
    # 9.6.2: the additions after the root in the order of the type, whatever their tags are, and unknown ones last.
    Row("9.6.2", _SORTED, {"a": 1, "b": True, "e": 5, "f": 6, "d": 4},
        "<b><true/></b><a>1</a><e>5</e><f>6</f><d>4</d>", (
        "<d>4</d><f>6</f><e>5</e><a>1</a><b><true/></b>",
    ), (("<b><true/></b><a>1</a><e>5</e>", "25.13"),)),
    # X.680 25.13 to 25.15: an addition says that the mandatory ones before it are there. What only a later version has
    # comes where the additions end, and is named by an identifier once.
    Row("X.680 25.15", _ADDED, {"a": 1, "b": 2, "c": 6, "z": NULL}, "<a>1</a><b>2</b><c>6</c><z/>", (), (
        ("<a>1</a><c>6</c><z/>", "25.15"),
        ("<a>1</a><n/><z/>", "a later version is present without 'b'"),
        ("<a>1</a><b>2</b><z/><n/>", "<n> is out of the order of the type"),
        ("<a>1</a><b>2</b><n/><c>5</c><z/>", "<c> is out of the order of the type"),
        ("<n/><a>1</a><b>2</b><z/>", "<a> is out of the order of the type"),
        ("<a>1</a><b>2</b><n/><n/><z/>", "<n> is there twice"),
        ("<a>1</a><b>2</b><N/><z/>", "<N> is no identifier"),
    )),
    # 9.5 with 25.13, 25.15: the value of an earlier version has none of its additions, a DEFAULT's neither. In a SET each
    # addition is there or not for itself.
    Row("9.5", _ADDED, {"a": 1, "z": NULL}, "<a>1</a><z/>"),
    Row("9.5", "T ::= SEQUENCE { a INTEGER, ..., [[ b INTEGER, c INTEGER DEFAULT 5 ]] }", {"a": 1}, "<a>1</a>"),
    Row("9.6.3", "T ::= SET { a [1] NULL, ..., b [2] NULL, c [3] INTEGER DEFAULT 5, d [4] NULL }", {"a": NULL, "c": 5, "d": NULL},
        "<a/><c>5</c><d/>", ("<a/><d/>", "<d/><c>5</c><a/>")),
    # 8.6: nobody knows the type of such an element, and it is the encoding of a value of some type.
    Row("8.6.2", "T ::= SEQUENCE { a INTEGER, ... }", {"a": 1}, "<a>1</a>", (), (
        *_each("a text beside an element is part of no value", "<a>1</a><n>x<y/></n>", "<a>1</a><n><y/>x</n>"),
        ("<a>1</a><n><y></z></n>", "</z> ends no element that is open here"),
        ("<a>1</a><n><y>&no;</y></n>", _NO_ESCAPE),
        ("<a>1</a><n>></n>", "12.15.2"),
        ("<a>1</a><n>\x02</n>", "12.15.5"),
        ('<a>1</a><n k="v"/>', "the ATTRIBUTE instruction of EXTENDED-XER"),
        ("<a>1</a>n", _ALONE),
    )),
    # 9.5 with 8.6: a sender that has an addition has the ones before it, and CXER has each of those.
    Row("9.5", f"T ::= SEQUENCE {{ a INTEGER, ..., i INTEGER DEFAULT 3, {_J} }}", {"a": 1, "i": 3, "j": False},
        "<a>1</a><i>3</i><j><false/></j>", ("<a>1</a><j><false/></j>",)),
    # X.680 29.11: the element of the alternative, and nothing beside it.
    Row("X.680 29.11", "T ::= CHOICE { a INTEGER, b NULL }", ("b", NULL), "<b/>", ("<b></b>", " <b /> "), (
        *_each(_ONE_ELEMENT, "<a>1</a><b/>", ""),
        ("<c/>", "<c> is none of its parts"),
        ("b", _ALONE),
        ("<b>1</b>", "a NULL has nothing in it"),
    )),
    Row("X.680 29.11", "T ::= CHOICE { a CHOICE { b SEQUENCE { c INTEGER } } }", ("a", ("b", {"c": 1})),
        "<a><b><c>1</c></b></a>"),
    # A type in its own definition.
    Row("X.680 25.18", "T ::= SEQUENCE { n INTEGER, r T OPTIONAL }", {"n": 1, "r": {"n": 2}}, "<n>1</n><r><n>2</n></r>", (), (
        ("<n>1</n><r><T><n>2</n></T></r>", "<T> is none of its parts"),
    )),
    # X.680 30.1 and 31.2.7: no notation of its own for a selection, a tag or a constraint.
    Row("X.680 30.1", "T ::= SEQUENCE { s a < C, t [7] C, u C (WITH COMPONENTS {a}) }\nC ::= CHOICE { a INTEGER, b NULL }",
        {"s": 1, "t": ("b", NULL), "u": ("a", 2)}, "<s>1</s><t><b/></t><u><a>2</a></u>"),
)  # fmt: skip

_LISTS = (
    # X.680 26.4 to 26.10 and Table 5: an item whose value is an element stands alone, and any other in the tags of its
    # type's name, or of the identifier that stands before the type.
    Row("X.680 26.10", "T ::= SEQUENCE OF INTEGER", [3, 1], "<INTEGER>3</INTEGER><INTEGER>1</INTEGER>", (
        "\n<INTEGER>3</INTEGER> <INTEGER> 1</INTEGER >",
    ), (
        *_each(_ALONE, "<INTEGER>3</INTEGER>,<INTEGER>1</INTEGER>", "3 1"),
        ("<item>3</item>", "each item is a <INTEGER>, and this is <item>"),
        ("<INTEGER/>", _NO_NUMBER),
    )),
    Row("X.680 26.3", "T ::= SEQUENCE OF INTEGER", [], "", (" ",)),
    Row("X.680 26.9", "T ::= SEQUENCE OF item Item\nItem ::= INTEGER", [3], "<item>3</item>", (), (
        ("<Item>3</Item>", "each item is a <item>, and this is <Item>"),
        ("<INTEGER>3</INTEGER>", "each item is a <item>, and this is <INTEGER>"),
    )),
    # X.680 14.2: a name that begins with XML has a LOW LINE before it.
    Row("X.680 14.2", "T ::= SEQUENCE OF XMLNumber\nXMLNumber ::= INTEGER", [3], "<_XMLNumber>3</_XMLNumber>", (), (
        ("<XMLNumber>3</XMLNumber>", "each item is a <_XMLNumber>, and this is <XMLNumber>"),
        ("<_XmlNumber>3</_XmlNumber>", _NO_NAME),
    )),
    Row("X.680 14.2", "T ::= SEQUENCE OF XmlNumber\nXmlNumber ::= INTEGER", [3], "<XmlNumber>3</XmlNumber>"),
    Row("X.680 26.10", "T ::= SEQUENCE { n INTEGER, l SEQUENCE OF T }", {"n": 1, "l": [{"n": 2, "l": []}]},
        "<n>1</n><l><T><n>2</n><l/></T></l>"),
    # X.681 C.9 with X.680 12.36: an INSTANCE OF has no name of its own.
    Row("X.681 C.9", "T ::= SEQUENCE OF INSTANCE OF HOLDS ({S})\nHOLDS ::= TYPE-IDENTIFIER\nS HOLDS ::= { {Two IDENTIFIED BY {1 2}} }"
        "\nTwo ::= NULL", [{"type-id": Oid((1, 2)), "value": Contained(NULL)}],
        "<SEQUENCE><type-id>1.2</type-id><value><Two/></value></SEQUENCE>"),
    *(
        Row("X.680 12.36", f"T ::= SEQUENCE OF {of}", [value], f"<{name}>{text}</{name}>")
        for of, value, name, text in (
            ("BIT STRING", BitString(b"\x80", 7), "BIT_STRING", "1"),
            ("OCTET STRING", b"\x01", "OCTET_STRING", "01"),
            ("OBJECT IDENTIFIER", Oid((1, 2)), "OBJECT_IDENTIFIER", "1.2"),
            ("RELATIVE-OID", RelativeOid((1,)), "RELATIVE_OID", "1"),
            ("OID-IRI", "/ISO", "OID_IRI", "/ISO"),
            ("RELATIVE-OID-IRI", "a", "RELATIVE_OID_IRI", "a"),
            ("REAL", Decimal(1), "REAL", "1.0E0"),
            ("DATE", "2026-09-17", "DATE", "2026-09-17"),
            ("TIME-OF-DAY", "12:34:56", "TIME_OF_DAY", "12:34:56"),
            ("DATE-TIME", "2026-09-17T12:34:56", "DATE_TIME", "2026-09-17T12:34:56"),
            ("DURATION", "P1D", "DURATION", "P1D"),
            ("UTCTime", "260917123400Z", "UTCTime", "260917123400Z"),
            ("GeneralizedTime", "20260917123400Z", "GeneralizedTime", "20260917123400Z"),
            ("ObjectDescriptor", "d", "ObjectDescriptor", "d"),
            *((name, "7", name, "7") for name in (
                "UTF8String", "NumericString", "PrintableString", "TeletexString", "T61String", "VideotexString", "IA5String",
                "GraphicString", "VisibleString", "ISO646String", "GeneralString", "UniversalString", "BMPString",
            )),
            ("SEQUENCE { a INTEGER }", {"a": 1}, "SEQUENCE", "<a>1</a>"),
            ("SET { a INTEGER }", {"a": 1}, "SET", "<a>1</a>"),
            ("SEQUENCE OF BOOLEAN", [True], "SEQUENCE_OF", "<true/>"),
            ("SET OF INTEGER", [1], "SET_OF", "<INTEGER>1</INTEGER>"),
            ("SEQUENCE OF n INTEGER", [1], "SEQUENCE_OF", "<n>1</n>"),
        )
    ),
    # X.680 Table 5: of a BOOLEAN, an ENUMERATED and a CHOICE the value alone, whatever name the type has or is given
    # there; and of a NULL its type's name, as an empty-element tag (26.4).
    Row("8.3.5", "T ::= SEQUENCE OF b BOOLEAN", [True, False], "<true/><false/>", ("<true/> <false />",), (
        *_each(_PAIR, "<b><true/></b>", "<BOOLEAN><true/></BOOLEAN>", "<true></true>"),
        *_each("a value is <true/> or <false/>", "<b/>", "<BOOLEAN/>"),
        ("true", _ALONE),
    )),
    Row("8.3.7", "T ::= SET OF E\nE ::= ENUMERATED { red, blue }", [1, 0], "<blue/><red/>", ("<red/><blue/>",), (
        *_each(_PAIR, "<E><red/></E>", "<red></red>"),
        ("<E/>", "'E' is not an enumeration identifier"),
        ("red", _ALONE),
    )),
    Row("X.680 26.5", "T ::= SEQUENCE OF c C\nC ::= CHOICE { a INTEGER, b NULL }", [("a", 1), ("b", NULL)],
        "<a>1</a><b/>", (" <a>1</a> <b></b> ",), (("<c><a>1</a></c>", "<c> is none of its parts"),)),
    *(
        Row("X.680 26.4", f"T ::= SEQUENCE OF {of}\nN ::= NULL\nC ::= CHOICE {{ n [5] N }}", [NULL, NULL], f"<{name}/><{name}/>",
            (f" <{name} /><{name}/> ",), (
            (f"<{name}></{name}>", _PAIR),
            ("<none/>", f"each item is a <{name}>, and this is <none>"),
            (f"<{other}/>", f"each item is a <{name}>, and this is <{other}>"),
        ))
        for of, name, other in (("N", "N", "NULL"), ("none N", "N", "NULL"), ("n < C", "NULL", "N"))
    ),
    # 9.7: by the numbers of the characters of the texts, one before each that goes on after it.
    Row("9.7", "T ::= SET OF INTEGER", [10, 2, 9], "<INTEGER>10</INTEGER><INTEGER>2</INTEGER><INTEGER>9</INTEGER>", (
        "<INTEGER>9</INTEGER><INTEGER>10</INTEGER><INTEGER>2</INTEGER>",
    )),
    Row("9.7.2", "T ::= SET OF u UTF8String", ["", "a", "a\uffee", "a\U0001f600"],
        "<u/><u>a</u><u>a\uffee</u><u>a\U0001f600</u>",
        ("<u>a</u><u/><u>a\U0001f600</u><u>a\uffee</u>",)),  # in UTF-16, or in DER, the last two are the other way round
    Row("9.7.3", "T ::= SET OF CHOICE { ab NULL, a NULL, a-b NULL, abc NULL }", [(name, NULL) for name in ("a-b", "a", "ab", "abc")],
        "<a-b/><a/><ab/><abc/>", ("<a/><a-b/><ab/><abc/>",)),
)  # fmt: skip

_OPEN = """CL ::= CLASS { &id INTEGER UNIQUE, &V } WITH SYNTAX { ID &id IS &V }
S CL ::= { {ID 1 IS INTEGER} | {ID 2 IS Two} | {ID 3 IS BOOLEAN} }
Two ::= SEQUENCE { a INTEGER, b BOOLEAN DEFAULT TRUE }"""
_TOLD = f"T ::= SEQUENCE {{ i CL.&id ({{S}}), v CL.&V ({{S}}{{@i}}) }}\n{_OPEN}"
_HELD = 'T ::= {} (CONTAINING In)\nIn ::= SEQUENCE {{ a INTEGER, t UTF8String DEFAULT "x" }}'

_WITHIN = (
    # 8.5, 9.12 with X.681 14.6: a value in the tags of its type, of the type that a component beside it tells, wherever
    # that comes; or, under BASIC-XER, the digits of its octets by whatever rule (`NO_SPELLING`).
    Row("8.5", _TOLD, {"i": 1, "v": Contained(5)}, "<i>1</i><v><INTEGER>5</INTEGER></v>", (
        "<i>1</i> <v> <INTEGER> 5</INTEGER> </v>",
    ), (
        ("<i>1</i><v><Two><a>5</a></Two></v>", "a value of the type here is in <INTEGER>, and this is <Two>"),
        ("<i>1</i><v><INTEGER>x</INTEGER></v>", _NO_NUMBER),
        ("<i>1</i><v><INTEGER>5</INTEGER><INTEGER>5</INTEGER></v>", _ONE_ELEMENT),
        ("<i>1</i><v/>", "no octets are the encoding of no value"),
        ("<i>1</i><v>5</v>", "is not an xmlhstring of whole octets"),
        ("<i>4</i><v><INTEGER>5</INTEGER></v>", "nothing here tells which type <INTEGER> has a value of"),
        ("<v><INTEGER>5</INTEGER></v>", "mandatory component 'i' is missing"),
    )),
    Row("8.5", _TOLD, {"i": 2, "v": Contained({"a": 5, "b": True})},
        "<i>2</i><v><Two><a>5</a><b><true/></b></Two></v>", ("<i>2</i><v><Two><a>5</a></Two></v>",)),
    Row("8.5", _TOLD, {"i": 3, "v": Contained(False)}, "<i>3</i><v><BOOLEAN><false/></BOOLEAN></v>", (), (
        ("<i>3</i><v><false/></v>", "is in <BOOLEAN>, and this is <false>"),  # Table 5 is for lists alone
    )),
    Row("X.681 14.11", f"T ::= SEQUENCE {{ i CL.&id ({{S}}), l SEQUENCE OF CL.&V ({{S}}{{@i}}) }}\n{_OPEN}",
        {"i": 1, "l": [Contained(5)]}, "<i>1</i><l><OPEN_TYPE><INTEGER>5</INTEGER></OPEN_TYPE></l>"),
    # X.680 51.6: the type that a constraint on it names, by the reference that it is there, its tags aside (X.681 14.12).
    Row("X.681 14.12", f"T ::= SEQUENCE {{ v CL.&V (Two), l SEQUENCE OF CL.&V ([7] Two), n CL.&V (INTEGER) OPTIONAL }}\n{_OPEN}",
        {"v": Contained({"a": 5, "b": True}), "l": [Contained({"a": 6, "b": False})], "n": Contained(7)},
        "<v><Two><a>5</a><b><true/></b></Two></v><l><OPEN_TYPE><Two><a>6</a><b><false/></b></Two></OPEN_TYPE></l>"
        "<n><INTEGER>7</INTEGER></n>", (
        "<v> <Two><a>5</a></Two></v><l><OPEN_TYPE><Two><a>6</a><b><false/></b></Two>\n</OPEN_TYPE></l><n><INTEGER>7</INTEGER></n>",
    ), (
        ("<v><SEQUENCE><a>5</a></SEQUENCE></v><l/>", "a value of the type here is in <Two>, and this is <SEQUENCE>"),
        ("<v><a>5</a></v><l/>", "a value of the type here is in <Two>, and this is <a>"),
        ("<v><Two><b><true/></b></Two></v><l/>", "mandatory component 'a' is missing"),
        ("<v/><l/>", "no octets are the encoding of no value"),
    )),
    # X.681 Annex C: the SEQUENCE of an INSTANCE OF.
    Row("X.681 C.7", "T ::= INSTANCE OF CL ({S})\nCL ::= TYPE-IDENTIFIER\nS CL ::= { {INTEGER IDENTIFIED BY {1 2 3}} }",
        {"type-id": Oid((1, 2, 3)), "value": Contained(5)},
        "<type-id>1.2.3</type-id><value><INTEGER>5</INTEGER></value>", (
        "<type-id>iso.2.3</type-id><value><INTEGER>5</INTEGER></value>",
    ), (
        ("<type-id>1.2.4</type-id><value><INTEGER>5</INTEGER></value>", "nothing here tells which type"),
        ("<value><INTEGER>5</INTEGER></value><type-id>1.2.3</type-id>", "out of the order"),
    )),
    # 9.3.1, 9.4 with X.680 22.11, 23.4: what a string contains, in the tags of its type, and under BASIC-XER the digits
    # of the octets of its BASIC-XER too (X.682 11.4), which are a document of their own.
    Row("9.4", _HELD.format("OCTET STRING"), Contained({"a": 5, "t": "x"}), "<In><a>5</a><t>x</t></In>", (
        "<In><a>5</a></In>",
        b"<In><a>5</a></In>".hex(),
        f" {(XML_PROLOG + '<In><a>5</a><t>&#120;</t></In>').encode().hex(' ').upper()}\n",
    ), (
        ("<In><a>5</a></In><In><a>5</a></In>", _ONE_ELEMENT),
        ("<a>5</a>", "a value of the type here is in <In>, and this is <a>"),
        ("3003800105", "OCTET STRING: in its octets, the text of what it contains"),  # and not DER's
        ("", _ONE),
        (b"<INTEGER>5</INTEGER>".hex(), "the document element is <INTEGER>, and not <In>"),
        ("<In><a>5</a></In>x", _ALONE),
    )),
    Row("9.3.1", _HELD.format("BIT STRING"), Contained({"a": 5, "t": "x"}), "<In><a>5</a><t>x</t></In>", (
        "<In><a>5</a></In>",
        "".join(f"{octet:08b}" for octet in b"<In><a>5</a></In>"),
    ), (
        ("0101", "a complete encoding is whole octets"),
        (b"<In><a>5</a></In>".hex(), "is not an xmlbstring"),
    )),
    # X.682 11.5: where the rule of the octets is named the string has no value to show, and has its octets.
    Row("X.680 23.4", "T ::= OCTET STRING (CONTAINING INTEGER ENCODED BY {2 1 2 1})", b"\x02\x01\x05", "020105", ("02 01 05",), (
        ("<INTEGER>5</INTEGER>", _TEXT_ALONE),
    )),
)  # fmt: skip

#: Types whose values are INTEGERs, ways to write each where a value has no identifier, and what XML calls it there: the type
#: reference that it is, its tags aside, or the name of the built-in type (X.680 14.2, 26.10, X.693 17.7.4). A reference
#: under a constraint has the latter, and so has a type that is taken from another definition.
NUMBERS = """Foo ::= INTEGER
Fob ::= Foo
XMLFoo ::= INTEGER
Small ::= Upto {5}
Upto {INTEGER:n} ::= INTEGER (0..n)
Of {Item} ::= SEQUENCE OF Item
OfIts {ITS} ::= SEQUENCE OF ITS.&fix
Ch ::= CHOICE { one Foo, two [1] INTEGER, three [5] Fob, four [2] one < More }
More ::= CHOICE { one Foo (0..9) }
CL ::= CLASS { &id INTEGER, &fix Foo, &n [3] INTEGER OPTIONAL, &Some [4] Fob OPTIONAL, &V DEFAULT Fob }
  WITH SYNTAX { ID &id FIX &fix [N &n] [SOME &Some] [IS &V] }
o1 CL ::= { ID 1 FIX 5 IS Foo }
o2 CL ::= { ID 2 FIX 5 IS [7] Fob }
o3 CL ::= { ID 3 FIX 5 IS INTEGER }
o4 CL ::= { ID 4 FIX 5 IS o2.&V }
o5 CL ::= { ID 5 FIX 5 IS three < Ch }
o6 CL ::= { ID 6 FIX 5 }
S CL ::= { o1 | o2 }"""
WRITTEN = (
    ("X.680 26.10", "INTEGER", "INTEGER"),
    ("X.680 26.10", "Foo", "Foo"),
    ("X.680 26.10", "Fob", "Fob"),
    ("X.680 14.2", "XMLFoo", "_XMLFoo"),
    ("X.680 14.1", "Small", "Small"),
    ("X.680 14.1", "Upto {5}", "INTEGER"),  # which is no reference to a type of the name Upto
    ("X.680 26.10.1", "[5] [6] Fob", "Fob"),
    ("X.680 26.10.1", '[JER: NAME AS "x"] Fob', "Fob"),  # a PrefixedType too (31.1.5)
    ("X.680 26.10.1", "[6] [XER: LIST] [JER: NAME AS UPPERCASED] Foo", "Foo"),
    ("X.680 26.10.2", "[JER: NAME AS UPPERCASED] Foo (1..5)", "INTEGER"),
    ("X.680 26.10.2", "Foo (1..5)", "INTEGER"),
    ("X.680 26.10.2", "[5] Small (1..5)", "INTEGER"),
    ("X.680 26.10.2", "[5] INTEGER (1..5)", "INTEGER"),
    ("X.680 26.10.3", "one < Ch", "INTEGER"),
    ("X.680 26.10.3", "two < Ch", "INTEGER"),
    ("X.680 26.10.3", "[8] three < Ch", "INTEGER"),
    ("X.680 26.10.3", "four < Ch", "INTEGER"),
    ("X.681 14.10", "CL.&fix", "INTEGER"),
    ("X.681 14.10", "CL.&n", "INTEGER"),
    ("X.681 14.10", "[9] CL.&Some (5)", "INTEGER"),
    ("X.681 15.6", "o1.&V", "INTEGER"),
    ("X.681 15.6", "o2.&V", "INTEGER"),
    ("X.681 15.6", "o3.&V", "INTEGER"),
    ("X.681 15.6", "o4.&V", "INTEGER"),
    ("X.681 15.6", "o5.&V", "INTEGER"),
    ("X.681 15.6", "o6.&V", "INTEGER"),
    ("X.681 15.6", "S.&fix", "INTEGER"),
)  # fmt: skip


def written() -> list[str]:
    """The assignments of a module that has a type written in each of these ways in a list and in a string, which are T, and in
    an object, which U is told."""
    ways = [way for _, way, _ in WRITTEN]
    items = (
        f"l{at} SEQUENCE OF {way}, s{at} OCTET STRING (CONTAINING {way})"
        for at, way in enumerate(ways)
    )
    objects = (f"{{ID {at} FIX 5 IS {way}}}" for at, way in enumerate(ways))
    return [
        *NUMBERS.replace("\n  ", " ").split("\n"),
        f"T ::= CHOICE {{ {', '.join(items)} }}",
        "U ::= SEQUENCE { i CL.&id ({W}), v CL.&V ({W}{@i}) }",
        f"W CL ::= {{ {' | '.join(objects)} }}",
    ]


#: Two modules with types in each other: what each of T's in M is called is written in the one or in the other (8.3.2).
APART = {
    "N": """N DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Foo ::= INTEGER
Fob ::= Foo
Ch ::= CHOICE { one Foo, two [1] M.Bar }
CL ::= CLASS { &id INTEGER, &fix Fob OPTIONAL, &V } WITH SYNTAX { ID &id [FIX &fix] IS &V }
o CL ::= { ID 2 IS M.Bar }
CLD ::= CLASS { &id INTEGER, &V DEFAULT two < Ch }
Of {Item} ::= SEQUENCE OF Item
Str {Item} ::= OCTET STRING (CONTAINING Item)
Beside {CL:S} ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) }
END""",
    "M": """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Foo ::= UTF8String
Bar ::= INTEGER
Pick ::= CHOICE { x Bar, y Foo }
S N.CL ::= { {ID 1 IS N.Foo} | {ID 3 IS Foo} | {ID 4 IS N.o.&V} | {ID 5 IS x < Pick} | {ID 6 IS [3] Bar} }
D N.CLD ::= { {&id 1} }
T ::= CHOICE {
  a SEQUENCE OF N.Foo, b SEQUENCE OF one < N.Ch, c SEQUENCE OF two < N.Ch, d SEQUENCE OF N.CL.&fix, e SEQUENCE OF N.o.&V,
  f N.Of {N.Foo}, g N.Of {y < Pick}, h N.Str {x < Pick}, i N.Of {N.CL.&fix}, j N.Beside {{S}}, k N.Str {N.Fob},
  l SEQUENCE { i N.CLD.&id ({D}), v N.CLD.&V ({D}{@.i}) } }
END""",
}

_BESIDE = "T ::= SEQUENCE {{ i CL.&id ({{W}}), v CL.&V ({{W}}{{@i}}) }}\nW CL ::= {{ {{ID 1 FIX 5 IS {}}} }}"

CALLED = (
    # X.680 26.9 to 26.10.3, 22.11, 23.4, X.681 14.12: a value with no identifier, in a list, in a list of a dummy's (X.683 9.7),
    # in a string and in the place of an open type.
    *(
        Row(clause, f"{body.format(of)}\n{NUMBERS}", held(5), text.format(f"<{name}>5</{name}>"), (), (
            (text.format("<Other>5</Other>"), f"<{name}>, and this is <Other>"),
            (text.format(f"<{other}>5</{other}>"), f"<{name}>, and this is <{other}>"),
        ))
        for body, held, text in (
            ("T ::= SEQUENCE OF {}", lambda value: [value], "{}"),
            ("T ::= Of {{{}}}", lambda value: [value], "{}"),
            ("T ::= OCTET STRING (CONTAINING {})", Contained, "{}"),
            (_BESIDE, lambda value: {"i": 1, "v": Contained(value)}, "<i>1</i><v>{}</v>"),
        )
        for clause, of, name in WRITTEN
        for other in ("Foo" if name == "INTEGER" else "INTEGER",)
    ),
    # X.683 9.7: what is in an instance has the names that are written in the template, and for a dummy those of the actual.
    *(
        Row("X.683 9.7", f"{body}\n{NUMBERS}", [5], f"<{name}>5</{name}>")
        for body, name in (
            ("T ::= OfIts {CL}", "INTEGER"),
            ("T ::= Its {o2}\nIts {CL:o} ::= SEQUENCE OF o.&V", "INTEGER"),
            ("T ::= One {Ch}\nOne {Choices} ::= SEQUENCE OF one < Choices", "INTEGER"),
            ("T ::= On {Fob}\nOn {Item} ::= SEQUENCE OF n < Either {Item}\nEither {Item} ::= CHOICE { n Item, m BOOLEAN }", "INTEGER"),
            ("T ::= SEQUENCE OF ITS.&f\nITS ::= HOLDS {Fob}\nHOLDS {Item} ::= CLASS { &f Item }", "INTEGER"),
            ("T ::= Of {[7] Fob}", "Fob"),
            ("T ::= On {Fob}\nOn {Item} ::= Of {[5] Item}", "Fob"),
            ("T ::= On {Fob (1..9)}\nOn {Item} ::= Of {[5] Item}", "INTEGER"),
            ("T ::= On {Fob}\nOn {Item} ::= Of {Item (1..9)}", "INTEGER"),
        )
    ),
    *(
        Row("X.683 9.7", f"T ::= SEQUENCE {{ i CL.&id ({{{sets}}}), v CL.&V ({{{sets}}}{{@i}}) }}\n{body}\n{NUMBERS}",
            {"i": 1, "v": Contained(5)}, "<i>1</i><v><Fob>5</Fob></v>")
        for sets, body in (
            ("Some {Fob}", "Some {Item} CL ::= { {ID 1 FIX 5 IS Item} }"),
            ("Some", "Some CL ::= { has {Fob} }\nhas {Item} CL ::= {ID 1 FIX 5 IS Item}"),
        )
    ),
    # An object of an object: the type is written in the inner one.
    Row("X.681 14.12", "T ::= SEQUENCE { i OUT.&id ({S}), v OUT.&in.&V ({S}{@i}) }\nOUT ::= CLASS { &id INTEGER, &in IN }"
        "\nIN ::= CLASS { &V }\nS OUT ::= { {&id 1, &in {&V [3] Foo}} | {&id 2, &in {&V INTEGER}} }\nFoo ::= INTEGER",
        {"i": 1, "v": Contained(5)}, "<i>1</i><v><Foo>5</Foo></v>", (), (
        ("<i>1</i><v><INTEGER>5</INTEGER></v>", "<Foo>, and this is <INTEGER>"),
        ("<i>2</i><v><Foo>5</Foo></v>", "<INTEGER>, and this is <Foo>"),
    )),
    # Two objects that a value selects and that agree on the type and not on its name: BASIC-XER may have either, and CXER the
    # name in the object that is first in the set.
    *(
        Row("X.681 14.12", "T ::= SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) }\nCL ::= CLASS { &id INTEGER, &V }"
            f"\nS CL ::= {{ {{&id 1, &V {first}}} | {{&id 1, &V {last}}} }}\nFoo ::= INTEGER\nFob ::= Foo",
            {"i": 1, "v": Contained(5)}, f"<i>1</i><v><{first}>5</{first}></v>", (f"<i>1</i><v><{last}>5</{last}></v>",), (
            ("<i>1</i><v><INTEGER>5</INTEGER></v>", f"<{first}>, and this is <INTEGER>"),
        ))
        for first, last in (("Foo", "Fob"), ("Fob", "Foo"))
    ),
)  # fmt: skip

_EXTERNAL = {
    "direct-reference": Oid((2, 1, 1)),
    "indirect-reference": 3,
    "data-value-descriptor": "a b",
    "encoding": ("octet-aligned", b"\x01\x02"),
}

_PDV = (
    # 8.4 with X.691 29.1 to 29.11: another type than the one of X.680 37.5.
    Row("8.4.1", "T ::= EXTERNAL", _EXTERNAL,
        "<direct-reference>2.1.1</direct-reference><indirect-reference>3</indirect-reference><data-value-descriptor>a b"
        "</data-value-descriptor><encoding><octet-aligned>0102</octet-aligned></encoding>", (
        "<direct-reference>joint-iso-itu-t.asn1(1).1</direct-reference><indirect-reference> 3</indirect-reference>"
        "<data-value-descriptor>a&#32;b</data-value-descriptor><encoding><octet-aligned>01 02</octet-aligned></encoding>",
    ), (
        ("<identification><syntax>2.1.1</syntax></identification><data-value>0102</data-value>", "<identification> is none"),
        ("<direct-reference>2.1.1</direct-reference>", "mandatory component 'encoding' is missing"),
        ("<encoding><octet-aligned/></encoding>", "a direct-reference, an indirect-reference or both"),
        ("<indirect-reference>3</indirect-reference><encoding><single-ASN1-type><INTEGER>5</INTEGER></single-ASN1-type>"
         "</encoding>", "nothing here tells which type <INTEGER> has a value of"),
        ("<indirect-reference>3</indirect-reference><encoding><single-ASN1-type>020105</single-ASN1-type></encoding>", _ALONE),
    )),
    Row("8.4.2", "T ::= EXTERNAL", {"indirect-reference": 3, "encoding": ("arbitrary", BitString(b"\xa0", 5))},
        "<indirect-reference>3</indirect-reference><encoding><arbitrary>101</arbitrary></encoding>", (), _each(
        "X.691 29.7",
        "<indirect-reference>3</indirect-reference><encoding><arbitrary>10100000</arbitrary></encoding>",
        "<indirect-reference>3</indirect-reference><encoding><arbitrary/></encoding>",
    )),
    # X.680 36.8, 44.7 with 12.36: the associated types, whose descriptor is in no value.
    *(
        Row(clause, f"T ::= {kind}", {"identification": value, data: b"\x0a"},
            f"<identification>{text}</identification><{data}>0A</{data}>", (
            f"<identification> {text}</identification><{data}>0a</{data}>",
        ), (
            (f"<identification>{text}</identification><data-value-descriptor>ab</data-value-descriptor><{data}>0A</{data}>",
             "<data-value-descriptor> is none of its parts"),
            (f"<{data}>0A</{data}><identification>{text}</identification>", "out of the order"),
            (f"<identification>{text}</identification>", f"mandatory component {data!r} is missing"),
            (f"<identification>{text}{text}</identification><{data}>0A</{data}>", _ONE_ELEMENT),
        ))
        for clause, kind, data in (
            ("X.680 36.8", "EMBEDDED PDV", "data-value"),
            ("X.680 44.7", "CHARACTER STRING", "string-value"),
        )
        for value, text in (
            (("syntaxes", {"abstract": Oid((1, 2, 3)), "transfer": Oid((2, 1, 5, 1))}),
             "<syntaxes><abstract>1.2.3</abstract><transfer>2.1.5.1</transfer></syntaxes>"),
            (("syntax", Oid((1, 2, 3))), "<syntax>1.2.3</syntax>"),
            (("presentation-context-id", -5), "<presentation-context-id>-5</presentation-context-id>"),
            (("context-negotiation", {"presentation-context-id": 1, "transfer-syntax": Oid((2, 1, 5, 1))}),
             "<context-negotiation><presentation-context-id>1</presentation-context-id><transfer-syntax>2.1.5.1"
             "</transfer-syntax></context-negotiation>"),
            (("transfer-syntax", Oid((2, 1, 5, 1))), "<transfer-syntax>2.1.5.1</transfer-syntax>"),
            (("fixed", NULL), "<fixed/>"),
        )
    ),
    *(
        Row("X.680 12.36", f"T ::= SEQUENCE OF {kind}", [value], f"<SEQUENCE>{text}</SEQUENCE>")
        for kind, value, text in (
            ("EXTERNAL", {"indirect-reference": 3, "encoding": ("octet-aligned", b"")},
             "<indirect-reference>3</indirect-reference><encoding><octet-aligned/></encoding>"),
            ("EMBEDDED PDV", {"identification": ("fixed", NULL), "data-value": b""},
             "<identification><fixed/></identification><data-value/>"),
            ("CHARACTER STRING", {"identification": ("fixed", NULL), "string-value": b""},
             "<identification><fixed/></identification><string-value/>"),
        )
    ),
)  # fmt: skip

ROWS = (*_SCALARS, *_STRINGS, *_NAMES, *_TIMES, *_COMPONENTS, *_LISTS, *_WITHIN, *CALLED, *_PDV)


def _added(name: str) -> Later:
    return Later("CANONICAL-XER", name)


VERSIONS = (
    # 8.6.1, 8.6.2: an element that no component names, where the additions end, which says no more here than that it is
    # the encoding of some value.
    Version("8.6.2", "T ::= SEQUENCE { a INTEGER, ... }",
            "T ::= SEQUENCE { a INTEGER, ..., b BOOLEAN, c SEQUENCE { d SET OF INTEGER, s UTF8String }, e NULL }",
            {"a": 1, "b": True, "c": {"d": [1, 2], "s": " <\x01\n"}, "e": NULL},
            "<a>1</a><b><true/></b><c><d><INTEGER>1</INTEGER><INTEGER>2</INTEGER></d><s> &lt;<soh/>\n</s></c><e/>",
            {"a": 1}),
    Version("8.6.2", "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, ..., z NULL }",
            "T ::= SEQUENCE { a INTEGER, ..., b INTEGER, [[ c NULL, d REAL OPTIONAL ]], ..., z NULL }",
            {"a": 1, "b": 2, "c": NULL, "d": Decimal("1.5"), "z": NULL}, "<a>1</a><b>2</b><c/><d>1.5E0</d><z/>",
            {"a": 1, "b": 2, "z": NULL}),
    # 9.6.2: a SET's root is sorted, its additions are not, and an unknown one has the last place.
    Version("9.6.2", "T ::= SET { a [5] INTEGER, b [2] INTEGER, ..., c [3] INTEGER }",
            "T ::= SET { a [5] INTEGER, b [2] INTEGER, ..., c [3] INTEGER, d [4] INTEGER }",
            {"a": 1, "b": 2, "c": 3, "d": 4}, "<b>2</b><a>1</a><c>3</c><d>4</d>", {"a": 1, "b": 2, "c": 3}),
    Version("9.6.2", "T ::= SET { a [5] INTEGER, ..., c [3] INTEGER, ..., z [1] NULL }",
            "T ::= SET { a [5] INTEGER, ..., c [3] INTEGER, d [4] INTEGER, ..., z [1] NULL }",
            {"a": 1, "c": 3, "d": 4, "z": NULL}, "<z/><a>1</a><c>3</c><d>4</d>", {"a": 1, "c": 3, "z": NULL}),
    # 9.5 with 25.13 and 25.15: this version's sender writes an addition at its DEFAULT, a later one's too, and an
    # earlier one's cannot. Its absence is right where nothing follows that says that the sender knew it.
    Version("9.5", f"T ::= SEQUENCE {{ a INTEGER, ..., {_J} }}", f"T ::= SEQUENCE {{ a INTEGER, ..., {_J}, k NULL }}",
            {"a": 1, "j": True, "k": NULL}, "<a>1</a><j><true/></j><k/>", {"a": 1, "j": True}),
    Version("9.5", f"T ::= SEQUENCE {{ a INTEGER, ..., {_J} }}", "T ::= SEQUENCE { a INTEGER, ... }",
            {"a": 1}, "<a>1</a>", {"a": 1, "j": True}),
    Version("9.5", f"T ::= SEQUENCE {{ a INTEGER, ..., i INTEGER DEFAULT 3, {_J} }}",
            "T ::= SEQUENCE { a INTEGER, ..., i INTEGER DEFAULT 3 }", {"a": 1, "i": 3}, "<a>1</a><i>3</i>",
            {"a": 1, "i": 3, "j": True}),
    Version("9.6.3", f"T ::= SET {{ a [1] INTEGER, ..., {_J.replace(' ', ' [0] ', 1)} }}", "T ::= SET { a [1] INTEGER, ... }",
            {"a": 1}, "<a>1</a>", {"a": 1, "j": True}),
    # 8.6.3: one element in the place of an alternative's, in a list too, where the value is an element alone. It is
    # sent on as it came (X.680 6).
    Version("8.6.3", "T ::= CHOICE { a INTEGER, ... }", "T ::= CHOICE { a INTEGER, ..., b SEQUENCE { c UTF8String } }",
            ("b", {"c": "x&"}), "<b><c>x&amp;</c></b>", (_added("b"), b"<b><c>x&amp;</c></b>")),
    Version("8.6.3", "T ::= SEQUENCE OF CHOICE { a INTEGER, ... }", "T ::= SEQUENCE OF CHOICE { a INTEGER, ..., b NULL }",
            [("a", 1), ("b", NULL)], "<a>1</a><b/>", [("a", 1), (_added("b"), b"<b/>")]),
    # 8.6.4: an item of no number here.
    Version("8.6.4", "T ::= ENUMERATED { red, ... }", "T ::= ENUMERATED { red, ..., blue }", 1, "<blue/>", _added("blue")),
    Version("8.6.4", "T ::= SEQUENCE OF ENUMERATED { red, ... }", "T ::= SEQUENCE OF ENUMERATED { red, ..., blue }",
            [1, 0], "<blue/><red/>", [_added("blue"), 0]),
    # 8.6.5: a value outside of the constraint of this version.
    Version("8.6.5", "T ::= INTEGER (1..5, ...)", "T ::= INTEGER (1..5, ..., 9)", 9, "9", 9),
    Version("8.6.5", "T ::= UTF8String (SIZE (1), ...)", "T ::= UTF8String (SIZE (1), ..., SIZE (3))", "abc", "abc", "abc"),
    # An open type of a value that a later version extends, and a string that contains one.
    Version("8.6.1", f"{_TOLD.replace('b BOOLEAN DEFAULT TRUE', '...')}",
            f"{_TOLD.replace('b BOOLEAN DEFAULT TRUE', '..., n UTF8String')}",
            {"i": 2, "v": Contained({"a": 5, "n": "x"})}, "<i>2</i><v><Two><a>5</a><n>x</n></Two></v>",
            {"i": 2, "v": Contained({"a": 5})}),
    Version("8.6.1", "T ::= OCTET STRING (CONTAINING In)\nIn ::= SEQUENCE { a INTEGER, ... }",
            "T ::= OCTET STRING (CONTAINING In)\nIn ::= SEQUENCE { a INTEGER, ..., n UTF8String }",
            Contained({"a": 5, "n": "x"}), "<In><a>5</a><n>x</n></In>", Contained({"a": 5})),
    *(
        Version("8.6.3", f"T ::= {string} STRING (CONTAINING CHOICE {{ a INTEGER, ... }})",
                f"T ::= {string} STRING (CONTAINING CHOICE {{ a INTEGER, ..., b SET OF ENUMERATED {{ c, d }} }})",
                Contained(("b", [1, 0])), "<CHOICE><b><c/><d/></b></CHOICE>", Contained((_added("b"), b"<b><c/><d/></b>")))
        for string in ("OCTET", "BIT")
    ),
    Version("8.6.4", _TOLD.replace("b BOOLEAN DEFAULT TRUE", "e ENUMERATED { off, ... }"),
            _TOLD.replace("b BOOLEAN DEFAULT TRUE", "e ENUMERATED { off, ..., up }"),
            {"i": 2, "v": Contained({"a": 5, "e": 1})}, "<i>2</i><v><Two><a>5</a><e><up/></e></Two></v>",
            {"i": 2, "v": Contained({"a": 5, "e": _added("up")})}),
)  # fmt: skip

_ON = "T ::= ENUMERATED { off, on }"
_GROUPED = "T ::= SEQUENCE { a INTEGER, ..., [[ b INTEGER, c INTEGER OPTIONAL ]], d INTEGER }"

NO_VALUE = (
    NoValue("8.3.5", "T ::= BOOLEAN", 1, "expected bool, got int"),
    NoValue("8.3.6", _INT, True, "expected int, got bool"),
    NoValue("8.3.6", _INT, 1.0, "expected int, got float"),
    # 8.3.7: an item is its identifier or its number, and nothing that a number compares equal to.
    NoValue("8.3.7", _ON, True, "expected int or str, got bool"),
    NoValue("8.3.7", _ON, 1.0, "expected int or str, got float"),
    NoValue("8.3.7", _ON, 2, "names no enumeration item"),
    NoValue("8.3.7", _ON, "up", "'up' is not an enumeration identifier"),
    # 8.6.3, 8.6.4: what a later version added is a `Later`, and is not given by its name.
    NoValue("8.6.4", "T ::= ENUMERATED { off, on, ... }", "up", "'up' is not an enumeration identifier"),
    NoValue("8.6.3", "T ::= CHOICE { a INTEGER, ... }", ("b", "<b/>"), "'b' is not an alternative"),
    NoValue("X.680 24.3", "T ::= NULL", 0, "NULL"),
    # X.680 12.15.1, 41.10: characters that no document has, by a number or as themselves.
    *(NoValue("X.680 41.10", _TEXT, f"a{character}", "is not an xmlcstring character") for character in "\ufffe\uffff"),
    NoValue("X.680 41", "T ::= NumericString", "1a", "NumericString"),
    NoValue("X.680 41", _TEXT, "\ud800", "surrogates not allowed"),
    NoValue("9.3.1", "T ::= BIT STRING", BitString(b"\x41", 6), "a padding bit is set"),
    NoValue("9.4", "T ::= OCTET STRING", "0A", "expected bytes, got str"),
    NoValue("9.8", "T ::= OBJECT IDENTIFIER", (3, 1), "OBJECT IDENTIFIER"),
    NoValue("X.680 34.3", "T ::= OID-IRI", "/ISO / Reg", "OID-IRI"),  # the value has no white-space
    # X.680 38.1: the values of TIME are those of property settings, which no rail of BCIR has.
    NoValue("9.13", "T ::= TIME", "2026-09-17T12:34:56", "built from X.680 38 property settings"),
    NoValue("9.13", "T ::= DATE", " 2026-09-17", "DATE"),
    NoValue("X.680 25.20", "T ::= SEQUENCE { a INTEGER }", {}, "component 'a' is mandatory"),
    NoValue("X.680 25.20", "T ::= SEQUENCE { a INTEGER, ... }", {"a": 1, "b": 2}, "unknown component(s) ['b']"),
    NoValue("X.680 25.13", _GROUPED, {"a": 1, "c": 3, "d": 4}, "25.13"),
    NoValue("X.680 25.15", _GROUPED, {"a": 1, "d": 4}, "25.15"),
    NoValue("X.680 29.11", "T ::= CHOICE { a INTEGER }", {"a": 1}, "value must be an (alternative, value) pair"),
    NoValue("X.680 26.3", "T ::= SEQUENCE OF INTEGER", 5, "SEQUENCE OF"),
    # 8.4: X.691 29.2 to 29.7 say which values an EXTERNAL has, and 8.4.5 that its value is no digits.
    NoValue("8.4.2", "T ::= EXTERNAL", {"encoding": ("octet-aligned", b"")}, "an indirect-reference or both"),
    NoValue("8.4.2", "T ::= EXTERNAL", {"indirect-reference": 1, "encoding": ("arbitrary", BitString(b"\x01", 0))},
            "is in octet-aligned, and arbitrary has 8 bits (X.691 29.7)"),
    NoValue("8.4.5", "T ::= EXTERNAL", {"indirect-reference": 1, "encoding": ("single-ASN1-type", b"\x02\x01\x07")},
            "is a value in the tags of its own type (8.4.5), and nothing here tells which type that is"),
    NoValue("X.680 36.8", "T ::= EMBEDDED PDV",
            {"identification": ("fixed", NULL), "data-value": b"", "data-value-descriptor": "a"},
            "unknown component(s) ['data-value-descriptor']"),
    # 9.12: the octets of a value whose type nothing here tells, or that are of another type than the one that is told
    # (X.681 14.6), and a value for which nothing tells one, which has no octets either.
    NoValue("9.12", _TOLD, {"i": 4, "v": b"\x02\x01\x05"}, "nothing here tells which type that is", "<i>4</i><v>020105</v>"),
    NoValue("9.12", _TOLD, {"i": 1, "v": b"\x01\x01\xff"}, "expected INTEGER", "<i>1</i><v>0101FF</v>"),
    NoValue("9.12", f"T ::= SEQUENCE {{ v CL.&V (Two) }}\n{_OPEN}", {"v": b"\x01\x01\xff"}, "expected SEQUENCE", "<v>0101FF</v>"),
    NoValue("8.5", _TOLD, {"i": 1, "v": b""}, "octets"),
    NoValue("8.5", _TOLD, {"i": 4, "v": Contained(5)}, "10.19"),
)  # fmt: skip

_LOCAL = "202609171234"  # it does not say how far it is from UTC, and 9.10.1 has UTC alone
_FAR = "9999123123-01"  # in UTC in the year 10000

NO_SPELLING = (
    NoSpelling("9.10.1", "T ::= GeneralizedTime", _LOCAL, _LOCAL, "11.7.1"),
    NoSpelling("9.10.1", "T ::= SEQUENCE { a INTEGER, t GeneralizedTime }", f"<a>1</a><t>{_LOCAL}</t>",
               {"a": 1, "t": _LOCAL}, "11.7.1"),
    NoSpelling("9.10.1", "T ::= SET OF GeneralizedTime",
               f"<GeneralizedTime>{_LOCAL}</GeneralizedTime><GeneralizedTime>20260917123456Z</GeneralizedTime>",
               [_LOCAL, "20260917123456Z"], "11.7.1"),
    NoSpelling("9.10.1", "T ::= GeneralizedTime", _FAR, _FAR, "11.7.1"),
    # A component that has such a time for its DEFAULT is always there under CXER (9.5).
    NoSpelling("9.5", f'T ::= SEQUENCE {{ a INTEGER, t GeneralizedTime DEFAULT "{_LOCAL}" }}', "<a>1</a>",
               {"a": 1, "t": _LOCAL}, "11.7.1"),
    NoSpelling("9.10.1", f'T ::= SEQUENCE {{ a INTEGER, t GeneralizedTime DEFAULT "{_LOCAL}" }}', f"<a>1</a><t>{_LOCAL}</t>",
               {"a": 1, "t": _LOCAL}, "11.7.1"),
    # 9.12: digits are no encoding of an open type under CXER, whether a component tells its type or none does.
    NoSpelling("9.12", _TOLD, "<i>4</i><v>02 01 05</v>", {"i": 4, "v": b"\x02\x01\x05"}, "nothing here tells which type that is"),
    NoSpelling("9.12", _TOLD, "<i>4</i><v>010101</v>", {"i": 4, "v": b"\x01\x01\x01"}, "nothing here tells which type that is"),
    NoSpelling("9.12", f"T ::= SEQUENCE {{ v CL.&V }}\n{_OPEN}", "<v>020105</v>", {"v": b"\x02\x01\x05"},
               "nothing here tells which type that is"),
)  # fmt: skip

#: What X.693 lets a document of its own have, and BCIR refuses in what an open type or a string holds.
HELD = (
    Held("9.10.1", "T ::= GeneralizedTime", _LOCAL, "<T>", "11.7.1"),
    Held("9.10.1", "T ::= GeneralizedTime", _FAR, "<T>", "11.7.1"),
    Held("9.10.1", "T ::= SEQUENCE { a INTEGER, t GeneralizedTime }", f"<a>1</a><t>{_LOCAL}</t>", "<t>", "11.7.1"),
    # Beside what a later version added too, of which there is no DER either.
    Held("9.10.1", "T ::= SEQUENCE { c CHOICE { a NULL, ... }, t GeneralizedTime }", f"<c><b/></c><t>{_LOCAL}</t>", "<t>",
         "11.7.1"),
    # DER leaves out a component at its DEFAULT, and has no octets of it at another time that is no canonical one.
    Held("9.10.1", f'T ::= SEQUENCE {{ a INTEGER, t GeneralizedTime DEFAULT "{_LOCAL}" }}', f"<a>1</a><t>{_LOCAL}56</t>", "<t>",
         "11.7.1"),
    # The digits of an open type's octets are of any rule. Those of BER's TRUE are not DER's, and FF is no encoding by it.
    Held("8.5", _TOLD, "<i>3</i><v>010101</v>", "<v>", "are the contained value's DER, and these are not"),
    Held("8.5", _TOLD, "<i>4</i><v>FF</v>", "<v>", "kept as its DER here"),
)  # fmt: skip

__all__ = [
    "APART",
    "CALLED",
    "CONTROLS",
    "DOCUMENTS",
    "HELD",
    "NO_SPELLING",
    "NO_VALUE",
    "NUMBERS",
    "ROWS",
    "VERSIONS",
    "WRITTEN",
    "document",
    "types",
    "written",
]
