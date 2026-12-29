"""The canonical text rails read one spelling of a value, the one they write.

BCIR digests what it emits, so a decoder of CXER or CANONICAL-JER that read a second spelling would
let a peer choose the octets of a value. The encoder is the definition: what it would not write is
refused, and a document from another version of the type is held to it in the part this version
knows. BASIC-XER and BASIC-JER read every alternative their standards leave a sender.
"""

from __future__ import annotations

import random
import re
from decimal import Decimal

from bcir.asn1.admit import same_value
from bcir.asn1.codec import NULL, Oid
from bcir.asn1.generate import random_value
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.schema import Later
from bcir.asn1.tags import Asn1Error
from bcir.asn1.values import BitString
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.frontends.asn1 import compile_module

SAME, REFUSED = object(), object()  # what BASIC makes of a second spelling, or the value it reads
#: What CXER and CANONICAL-JER say of one, before their own text and the document's from where they differ.
AGAIN = "writes this value with"

#: A type and a value; the canonical text of the value in XER, inside `<T>`, and in JER; and other
#: texts, each with what BASIC makes of it and why the canonical rule refuses it.
_XER = (
    ("INTEGER", 5, "<T>5</T>", (
        ("<T> 5 </T>", SAME, AGAIN),
        ("\n<T>5</T>", SAME, AGAIN),
        ("<T>5</T>\n", SAME, AGAIN),
        ("<T >5</T>", SAME, AGAIN),
        ('<?xml version="1.0" encoding="UTF-8"?><T>5</T>', SAME, AGAIN),
        ("\ufeff<T>5</T>", SAME, AGAIN),
        ("<T>05</T>", REFUSED, "XMLSignedNumber"),
        ("<T>+5</T>", REFUSED, "XMLSignedNumber"),
        ("<!--c--><T>5</T>", REFUSED, "8.1.2"),
    )),
    ("INTEGER", 0, "<T>0</T>", (("<T>-0</T>", REFUSED, "19.13"),)),
    ("BOOLEAN", True, "<T><true/></T>", (
        ("<T> <true/></T>", SAME, AGAIN),
        ("<T>true</T>", REFUSED, "elements alone"),
    )),
    ("NULL", NULL, "<T/>", (("<T></T>", SAME, AGAIN), ("<T> </T>", SAME, AGAIN))),
    ("REAL", Decimal("1.5"), "<T>1.5E0</T>", (
        ("<T>1.5</T>", SAME, AGAIN),
        ("<T>15E-1</T>", SAME, AGAIN),
        ("<T>1.50E0</T>", SAME, AGAIN),
        ("<T>1.5e0</T>", SAME, AGAIN),
        ("<T>1.5E00</T>", SAME, AGAIN),
        ("<T>1.5E+0</T>", SAME, AGAIN),
        ("<T>01.5</T>", REFUSED, "12.9"),
    )),
    ("REAL", 0.0, "<T>0</T>", (
        ("<T>0.</T>", SAME, AGAIN), ("<T>0.0</T>", REFUSED, "12.9"), ("<T>0E5</T>", REFUSED, "12.9"),
    )),
    ("OCTET STRING", b"\x0a\xff", "<T>0AFF</T>", (
        ("<T>0aff</T>", SAME, AGAIN),
        ("<T>0A FF</T>", SAME, AGAIN),
        ("<T>0AF</T>", REFUSED, "12.13"),
    )),
    ("BIT STRING", BitString(b"\x50", 4), "<T>0101</T>", (
        ("<T>01 01</T>", SAME, AGAIN),
        ("<T>0101\n</T>", SAME, AGAIN),
    )),
    ("BIT STRING { a(0), d(3) }", BitString(b"\x80", 7), "<T>1</T>", (
        ("<T>10</T>", SAME, AGAIN),
        ("<T>10000000</T>", SAME, AGAIN),
    )),
    ("GeneralizedTime", "20241231235959.5Z", "<T>20241231235959.5Z</T>", (
        ("<T>20241231235959.50Z</T>", "20241231235959.50Z", AGAIN),
        ("<T>20241231235959,5Z</T>", "20241231235959,5Z", AGAIN),
        ("<T>20250101005959.5+0100</T>", "20250101005959.5+0100", AGAIN),
    )),
    ("UTCTime", "920521123400Z", "<T>920521123400Z</T>", (
        ("<T>9205211234Z</T>", "9205211234Z", AGAIN),
    )),
    ("DURATION", "P1Y3D", "<T>P1Y3D</T>", (("<T>P1Y0M3D</T>", SAME, AGAIN),)),
    ("UTF8String", "A<", "<T>A&lt;</T>", (
        ("<T>&#65;&lt;</T>", SAME, AGAIN),
        ("<T>A&#x3C;</T>", SAME, AGAIN),
        ("<T>A&lt; </T>", "A< ", None),
    )),
    ("OBJECT IDENTIFIER", Oid((1, 2, 3)), "<T>1.2.3</T>", (
        ("<T> 1.2.3</T>", SAME, AGAIN),
        ("<T>iso.member-body(2).3</T>", SAME, AGAIN),
        ("<T>1.2.03</T>", REFUSED, "XMLObjectIdentifierValue"),
    )),
    ("SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL }", {"a": 1}, "<T><a>1</a></T>", (
        ("<T><a>1</a> </T>", SAME, AGAIN),
        ("<T>\n<a>1</a></T>", SAME, AGAIN),
    )),
    ("SEQUENCE { a INTEGER DEFAULT 5 }", {"a": 5}, "<T><a>5</a></T>", (
        ("<T/>", SAME, AGAIN),
        ("<T></T>", SAME, AGAIN),
    )),
    # An earlier version may not have an addition; every version has the root.
    ("SEQUENCE { a INTEGER DEFAULT 5, ... }", {"a": 5}, "<T><a>5</a></T>", (("<T/>", SAME, AGAIN),)),
    ("SEQUENCE { a INTEGER OPTIONAL }", {}, "<T/>", (("<T></T>", SAME, AGAIN),)),
    ("SET { a [5] INTEGER, b [2] BOOLEAN }", {"a": 1, "b": True}, "<T><b><true/></b><a>1</a></T>", (
        ("<T><a>1</a><b><true/></b></T>", SAME, AGAIN),
    )),
    ("SET OF INTEGER", [1, 2], "<T><INTEGER>1</INTEGER><INTEGER>2</INTEGER></T>", (
        ("<T><INTEGER>2</INTEGER><INTEGER>1</INTEGER></T>", SAME, AGAIN),
    )),
    ("SEQUENCE OF BOOLEAN", [True, False], "<T><true/><false/></T>", (
        ("<T><true/> <false/></T>", SAME, AGAIN),
    )),
    ("ENUMERATED { a, b }", 1, "<T><b/></T>", (
        ("<T> <b/></T>", SAME, AGAIN),
        ("<T>b</T>", REFUSED, "elements alone"),
        ("<T>1</T>", REFUSED, "elements alone"),
    )),
    ("CHOICE { a INTEGER, b NULL }", ("b", NULL), "<T><b/></T>", (("<T><b></b></T>", SAME, AGAIN),)),
)  # fmt: skip
_JER = (
    ("INTEGER", 5, "5", (
        (" 5", SAME, AGAIN),
        ("5\n", SAME, AGAIN),
        ("5.0", REFUSED, "no fractional part"),
        ("5e0", REFUSED, "no exponent"),
        ('"5"', REFUSED, "a JSON number"),
        ("05", REFUSED, "ECMA-404"),
    )),
    ("INTEGER", 0, "0", (("-0", SAME, AGAIN),)),
    ("BOOLEAN", True, "true", (("1", REFUSED, "true or false"),)),
    ("REAL", 1.5, "1.5", (
        ("1.50", SAME, AGAIN),
        ("15e-1", SAME, AGAIN),
        ("1.5E0", SAME, AGAIN),
    )),
    ("REAL", Decimal("1.5"), '{"base10Value":1.5}', (
        ('{"base10Value":1.50}', SAME, AGAIN),
        ('{"base10Value":15E-1}', SAME, AGAIN),
    )),
    ("OCTET STRING", b"\x0a\xff", '"0AFF"', (
        ('"0aff"', SAME, AGAIN),
        ('"\\u0030AFF"', SAME, AGAIN),
        ('"0A FF"', REFUSED, "even number"),
    )),
    ("BIT STRING", BitString(b"\x50", 4), '{"value":"50","length":4}', (
        ('{"length":4,"value":"50"}', SAME, AGAIN),
        ('{"value":"5F","length":4}', REFUSED, "a padding bit is set"),
    )),
    ("BIT STRING { a(0), d(3) }", BitString(b"\x80", 7), '{"value":"80","length":1}', (
        ('{"value":"80","length":2}', SAME, AGAIN),
        ('{"value":"80","length":8}', SAME, AGAIN),
    )),
    ("GeneralizedTime", "20241231235959.5Z", '"20241231235959.5Z"', (
        ('"20241231235959.50Z"', "20241231235959.50Z", AGAIN),
        ('"20250101005959.5+01"', "20250101005959.5+01", AGAIN),
    )),
    ("UTCTime", "920521123400Z", '"920521123400Z"', (("\"9205211234Z\"", "9205211234Z", AGAIN),)),
    ("DURATION", "P1Y3D", '"P1Y3D"', (('"P1Y0M3D"', SAME, AGAIN),)),
    ("UTF8String", "A<\n", '"A<\\n"', (
        ('"\\u0041<\\n"', SAME, AGAIN),
        ('"A\\u003c\\n"', SAME, AGAIN),
        ('"A<\\u000a"', SAME, AGAIN),
    )),
    ("OBJECT IDENTIFIER", Oid((1, 2, 3)), '"1.2.3"', (
        ('"1.2.03"', REFUSED, "XMLObjectIdentifierValue"),
        ('"iso.member-body(2).3"', SAME, AGAIN),
    )),
    ("SEQUENCE { a INTEGER, b BOOLEAN }", {"a": 1, "b": True}, '{"a":1,"b":true}', (
        ('{"b":true,"a":1}', SAME, AGAIN),
        ('{"a": 1,"b":true}', SAME, AGAIN),
        ('{"a":1,"b":true,"a":1}', REFUSED, "more than once"),
    )),
    ("SEQUENCE { a INTEGER DEFAULT 5 }", {"a": 5}, "{}", (
        ('{"a":5}', SAME, AGAIN),
    )),
    ("SET OF INTEGER", [1, 2], "[1,2]", (("[2,1]", SAME, AGAIN),)),
    ("ENUMERATED { a, b }", 1, '"b"', (
        ('"\\u0062"', SAME, AGAIN),
        ("1", REFUSED, "a JSON string"),
    )),
    ("CHOICE { a INTEGER, b NULL }", ("b", NULL), '{"b":null}', (('{"b": null}', SAME, AGAIN),)),
)  # fmt: skip


def _refused(call, *args, **options) -> str:
    try:
        got = call(*args, **options)
    except Asn1Error as exc:
        return str(exc)
    raise AssertionError((args, options, got))


def _types(body: str) -> dict:
    return compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND", "x").module.types


def _xer(kind, value, rules=XerRules.CANONICAL) -> str:
    return encode_xer(kind, value, name="T", rules=rules).decode()


def _unxer(text: str, kind, rules=XerRules.CANONICAL):
    return decode_xer(text.encode("utf-8", "surrogatepass"), kind, name="T", rules=rules)


def _jer(kind, value, rules=JerRules.CANONICAL) -> str:
    return encode_jer(kind, value, rules=rules).decode()


def _unjer(text: str, kind, rules=JerRules.CANONICAL):
    return decode_jer(text.encode("utf-8", "surrogatepass"), kind, rules=rules)


def test_a_second_spelling_is_read_by_the_basic_rule_alone():
    for encode, decode, rules, table in (
        (_xer, _unxer, XerRules, _XER),
        (_jer, _unjer, JerRules, _JER),
    ):
        for notation, value, text, others in table:
            kind = _types(f"T ::= {notation}")["T"]
            assert encode(kind, value) == text, (notation, encode(kind, value))
            for each in rules:
                assert same_value(kind, decode(text, kind, each), value), (notation, each)
            for other, basic, why in others:
                if basic is REFUSED:
                    assert why in _refused(decode, other, kind, rules.BASIC), (notation, other)
                else:
                    read = decode(other, kind, rules.BASIC)
                    assert same_value(kind, read, value if basic is SAME else basic), (other, read)
                if why is None:  # another value's one spelling
                    assert encode(kind, decode(other, kind)) == other
                else:
                    said = _refused(decode, other, kind)
                    assert why in said, (notation, other, said)


#: `@` is the end of a type's components, where its extensible twin has a marker.
_MODULE = """
A ::= SEQUENCE { b BOOLEAN, i INTEGER, r REAL, o OCTET STRING, bs BIT STRING,
  nb BIT STRING { x(0), y(5) }, oid OBJECT IDENTIFIER, ro RELATIVE-OID@ }
B ::= SEQUENCE { iri OID-IRI, riri RELATIVE-OID-IRI, d DATE, t TIME-OF-DAY, dt DATE-TIME,
  du DURATION, ut UTCTime, gt GeneralizedTime@ }
C ::= SEQUENCE { u UTF8String, v VisibleString, n NumericString, p PrintableString,
  bmp BMPString, ia IA5String, od ObjectDescriptor, nul NULL, on OCTET STRING (CONTAINING D)@ }
D ::= SEQUENCE { e ENUMERATED { red, green, blue }, c CHOICE { a INTEGER, b REAL, z BOOLEAN },
  l SEQUENCE OF INTEGER, so SET OF INTEGER, o OCTET STRING OPTIONAL, df INTEGER DEFAULT 5,
  dr REAL DEFAULT 0@ }
E ::= SET { q [5] INTEGER, w [2] REAL, z SET { a [3] BOOLEAN, b [1] NULL },
  s [0] SET OF SET OF BOOLEAN@ }
"""
_TOKENS = ("0", " ", "\n", "+", "-", ".", "E", "e", "0.", "00", "E0", "Z", ",", "&#65;", "&amp;", "a",
           "F", "f", "<nul/>", "\\u0041", "\\/", "T", "P", "1", "+0100", ":", "/", '"', "\u0663", "\u00a0",
           "_")  # fmt: skip
_EMPTY = re.compile(r"<(\w+)></\1>|<(\w+)/>")


def _mutant(rng: random.Random, text: str) -> str:
    how, i, j = rng.randrange(7), *sorted((rng.randrange(len(text)), rng.randrange(len(text))))
    if how == 0:
        return text[:i] + rng.choice(_TOKENS) + text[i:]
    if how == 1:
        return text[:i] + text[i + 1 :]
    if how == 2:
        return text[:i] + text[i].swapcase() + text[i + 1 :]
    if how == 3:
        return text[:i] + text[j:]
    if how == 4:
        return text[:j] + text[i:j] + text[j:]
    if how == 5:
        return text[:i] + rng.choice(_TOKENS) + text[i + 1 :]
    empties = list(_EMPTY.finditer(text))
    if not empties:
        return text + " "
    one = rng.choice(empties)
    name = one[1] or one[2]
    return (
        text[: one.start()] + (f"<{name}/>" if one[1] else f"<{name}></{name}>") + text[one.end() :]
    )


def _with_unknown(text: str) -> str:
    """The document with one more component at its end, which no version here names."""
    if text.endswith("</T>"):
        return text[:-4] + "<later><SET_OF>+2</SET_OF></later></T>"
    return text[:-1] + ("," if len(text) > 2 else "") + '"later":{"k":[2,1]}}'


def test_a_mutated_document_is_refused_or_is_what_its_value_is_written_as():
    """And one more component, of a version this one does not know, is passed over and changes
    nothing about that: the rest of the document is held to its spelling as before."""
    closed, open_ = _types(_MODULE.replace("@", "")), _types(_MODULE.replace("@", ", ..."))
    rng = random.Random(20261224)
    seen = {"refused": 0, "another value": 0, "with unknown": 0}

    def read(decode, text, kind):
        try:
            return decode(text, kind)
        except Asn1Error:
            return None

    for turn in range(150):
        name = "ABCDE"[turn % 5]
        value = random_value(closed[name], rng)
        for encode, decode, end in ((_xer, _unxer, "</T>"), (_jer, _unjer, "}")):
            text = encode(closed[name], value)
            assert encode(closed[name], decode(text, closed[name])) == text
            for _ in range(10):
                other = _mutant(rng, text)
                got = read(decode, other, closed[name])
                if got is None:
                    seen["refused"] += 1
                else:
                    assert encode(closed[name], got) == other, (other, encode(closed[name], got))
                    seen["another value"] += other != text
                if other.endswith(end):
                    wide = read(decode, other, open_[name])
                    longer = read(decode, _with_unknown(other), open_[name])
                    assert repr(wide) == repr(longer), (other, wide, longer)
                    seen["with unknown"] += wide is not None
    assert seen["refused"] > 1500 and min(seen.values()) > 100, seen


_OLD = """
T ::= SEQUENCE { a OCTET STRING, s SET OF INTEGER, n In, l SEQUENCE OF In, c Ch, so SET OF In,
  ss SET OF SET OF Ch, ..., x INTEGER OPTIONAL }
In ::= SEQUENCE { i INTEGER OPTIONAL, ... }
Ch ::= CHOICE { p INTEGER, q In, ... }
Cn ::= CHOICE { p INTEGER, ... }
Se ::= SET { a [3] INTEGER, b [1] BOOLEAN, ... }
"""
_NEW = """
T ::= SEQUENCE { a OCTET STRING, s SET OF INTEGER, n In, l SEQUENCE OF In, c Ch, so SET OF In,
  ss SET OF SET OF Ch, ..., x INTEGER OPTIONAL, y INTEGER DEFAULT 5, z REAL DEFAULT 1.5, w In OPTIONAL }
In ::= SEQUENCE { i INTEGER OPTIONAL, ..., j BOOLEAN DEFAULT TRUE, k SEQUENCE OF INTEGER OPTIONAL }
Ch ::= CHOICE { p INTEGER, q In, ... }
Cn ::= CHOICE { p INTEGER, ..., r NULL }
Se ::= SET { a [3] INTEGER, b [1] BOOLEAN, ..., d [0] INTEGER DEFAULT 7, e [2] NULL OPTIONAL }
"""


def test_a_document_of_another_version_is_held_to_the_part_this_one_knows():
    old, new = _types(_OLD), _types(_NEW)
    rng = random.Random(8693)
    versions = {"older read by newer": (old, new), "newer read by older": (new, old)}
    for way, (sender, reader) in versions.items():
        read = 0
        for turn in range(300):
            name = ("T", "In", "Se")[turn % 3]
            value = random_value(sender[name], rng)
            for encode, decode in ((_xer, _unxer), (_jer, _unjer)):
                text = encode(sender[name], value)
                known = decode(text, reader[name])
                assert decode(encode(reader[name], known), sender[name]) is not None
                # What the reader kept is what BASIC keeps, read from the sender's BASIC text.
                rules = XerRules.BASIC if encode is _xer else JerRules.BASIC
                basic = decode(encode(sender[name], value, rules), reader[name], rules)
                assert same_value(reader[name], known, basic), (way, text)
                read += 1
        assert read == 600
    t, inner, both = old["T"], old["In"], new["Se"]
    head = "<T><a>FF</a><s><INTEGER>1</INTEGER><INTEGER>2</INTEGER></s><n/><l/><c><p>1</p></c><so/><ss/>"
    good = head + "<x>3</x><y>4</y></T>"
    assert _unxer(good, t)["x"] == 3
    for of_y in ("<y/>", "<y><z>4</z><z/></y>"):
        assert _unxer(good.replace("<y>4</y>", of_y), t)["x"] == 3
    for spelled, why in (
        # What this version cannot name comes where its additions end, not before (X.680 25.1).
        (good.replace("<n/>", "<zz>1</zz><n/>"), "<n> is out of the order of the type"),
        (good.replace("<n/>", "<INTEGER>1</INTEGER><n/>"), "<INTEGER> is no identifier"),
        (
            good.replace("<x>3</x><y>4</y>", "<y>4</y><x>3</x>"),
            "<x> is out of the order of the type",
        ),
        (good.replace("<INTEGER>1<", "<INTEGER>3<"), "<INTEGER>2</"),
        (good.replace("FF", "ff"), "<a>FF</a>"),
        (good.replace("<n/>", "<n></n>"), "<n/>"),
        (good.replace("<y>", " <y>"), "<x>3</x><y>"),
        (good.replace("<x>3<", "<x>+3<"), "XMLSignedNumber"),
        (good.replace("<y>4<", "<y>&#52;<"), "<y>4</y>"),
        (good.replace("<y>4<", "<y><"), "<y/>"),
        (good.replace("<y>4<", "<y><z>4</z> <"), "<z>4</z></y>"),
    ):
        said = _refused(_unxer, spelled, t)
        assert why in said.split("where the document")[0], (spelled, said)
    # An addition's DEFAULT the sender does not know is supplied, in an element that has nothing
    # else among others, and what is out of its order is refused all the same.
    assert _unxer("<T/>", new["In"]) == {"j": True}
    assert _unxer("<T><q/></T>", new["Ch"]) == ("q", {"j": True})
    assert _unxer("<T><j><true/></j><k><INTEGER>1</INTEGER></k></T>", new["In"]) == {
        "j": True,
        "k": [1],
    }
    # The sender of `k` has the version that `j` is in, and CXER writes it at its DEFAULT too (X.693 9.5).
    assert AGAIN in _refused(_unxer, "<T><k><INTEGER>1</INTEGER></k></T>", new["In"])
    # So has the sender of what is still later, which this one does not name (8.6.2).
    assert AGAIN in _refused(_unxer, "<T><zz/></T>", new["In"])
    assert _unxer("<T><j><true/></j><zz/></T>", new["In"]) == {"j": True}
    assert _unxer("<T><b><true/></b><a>1</a></T>", both) == {"a": 1, "b": True, "d": 7}
    assert AGAIN in _refused(_unxer, "<T><a>1</a><b><true/></b></T>", both)
    assert _unxer("<T><j><true/></j></T>", inner) == {} and _unxer("<T/>", inner) == {}
    assert AGAIN in _refused(_unxer, "<T></T>", inner)
    text = (
        '{"a":"FF","s":[1,2],"n":{},"l":[],"c":{"p":1},"so":[],"ss":[],"x":3,"y":4,"w":{"k":[2,1]}}'
    )
    assert _unjer(text, t)["x"] == 3
    for spelled, why in (
        (text.replace('"s":[1,2]', '"s":[2,1]'), "[1,2]"),
        (text.replace("FF", "ff"), "FF"),
        (text.replace('"y":4', '"y": 4'), '"y":4'),
        (text.replace('"x":3', '"\\u0078":3'), '"x":3'),
        (text.replace('"x":3,"y":4', '"y":4,"x":3'), '"x":3,"y":4'),
    ):
        said = _refused(_unjer, spelled, t)
        assert AGAIN in said and why in said.split("where the document")[0], (spelled, said)
    # A SET OF is in the order of what the sender wrote, not of what this version keeps of it.
    sets = {
        name: _types(f"S ::= SET OF In{body}")["S"] for name, body in (("old", _OLD), ("new", _NEW))
    }
    for encode, decode, text, other in (
        (
            _xer,
            _unxer,
            "<T><In><i>1</i></In><In><j><true/></j><k/></In></T>",
            "<T><In><j><true/></j><k/></In><In><i>1</i></In></T>",
        ),
        # (without its `k`, the first of these comes after the second)
        (_jer, _unjer, '[{"i":1,"k":[]},{"i":12},{"k":[]}]', '[{"i":12},{"i":1,"k":[]},{"k":[]}]'),
    ):
        kept = decode(text, sets["old"])
        assert kept == [
            {key: v for key, v in one.items() if key == "i"} for one in decode(text, sets["new"])
        ]
        said = _refused(decode, other, sets["old"])
        assert AGAIN in said, said
    # An alternative the reader cannot name has its name and the text that came.
    assert _unxer("<T><r/></T>", old["Cn"]) == (Later("CANONICAL-XER", "r"), b"<r/>")
    assert _unjer('{"r":null}', old["Cn"]) == (Later("CANONICAL-JER", "r"), b"null")


def _main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
