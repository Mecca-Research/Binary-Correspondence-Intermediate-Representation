"""OID-IRI and RELATIVE-OID-IRI in the generated C: the text of an IRI, and what a text has to be to be one.

Every rule here sends the text of the value notation in UTF-8 (X.690 8.21 and 8.22, X.691 26 and 27, X.696 23 and 24),
and a caller has it in a `P_octets`. The arcs in it are apart by solidi (X.680 34.3, 35.3), each a number (12.26) or a
Unicode label (12.27), and X.660 7.5 and 7.6 say what a label is and which numbers there are at the root. The rows
below say of each text whether it is one. The oracle and the C are held to them, writing and reading, by every rule.
"""

from __future__ import annotations

import os
import random

from bcir.asn1 import tool
from bcir.asn1.generate import random_value
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import by_hand, held, in_octets, sanitized
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_RULES = ("der", "coer", "uper", "aper")
#: The rules that a reader has, and which of the four its octets are of: BASIC-PER leaves a sender no other text.
_READS = {rule: rule for rule in _RULES} | {"buper": "uper", "baper": "aper"}

_TYPES = compile_module(
    """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
    Iri ::= OID-IRI                          Rel ::= RELATIVE-OID-IRI
    Own ::= [7] OID-IRI                      Set ::= SET OF RELATIVE-OID-IRI
    In ::= SEQUENCE { a BOOLEAN, i OID-IRI, r RELATIVE-OID-IRI OPTIONAL, z BOOLEAN }
    Left ::= SEQUENCE { i OID-IRI DEFAULT "/ISO/x", z BOOLEAN, ..., r RELATIVE-OID-IRI DEFAULT "x/7" }
    Pick ::= CHOICE { i OID-IRI, r RELATIVE-OID-IRI, ..., l SEQUENCE OF OID-IRI }
    END""",
    "t",
).module.types


def _how() -> dict:
    return sanitized() if _THOROUGH and _CC else {"level": "-O0"}


def _sent(root: str, octets: bytes) -> dict:
    """The contents octets of an `Iri` or a `Rel`, fewer than 128, by each rule: behind their number, and in X.690
    behind a tag of UNIVERSAL 35 or 36, which takes two octets."""
    whole = bytes([len(octets)]) + octets
    tag = {"Iri": b"\x1f\x23", "Rel": b"\x1f\x24"}[root]
    return dict.fromkeys(_RULES[1:], whole) | {"der": tag + whole}


# --- how it is sent -------------------------------------------------------------------------------


def test_an_iri_is_its_text_behind_a_length():
    """In a type of its own and among other components, where UNALIGNED PER has its octets across those of the
    message, and one at its DEFAULT nowhere."""
    text = "/2/\u00e9".encode()
    bits = " ".join(f"{octet:08b}" for octet in text)
    rows = [
        ("Iri", "/2/x-y", _sent("Iri", b"/2/x-y")),
        ("Rel", "x-y/2", _sent("Rel", b"x-y/2")),
        ("Own", "/2", {"der": b"\x87\x02/2", "coer": b"\x02/2", "uper": b"\x02/2"}),
        ("Set", ["b", "7", "ab"], {"der": b"\x31\x0d\x1f\x24\x017\x1f\x24\x01b\x1f\x24\x02ab", "coer": b"\x01\x03\x017\x01b\x02ab"}),
        ("Pick", ("l", ["/2"]), {"der": b"\xa2\x05\x1f\x23\x02/2", "coer": b"\x82\x05\x01\x01\x02/2", "aper": b"\x80\x04\x01\x02/2"}),
        ("Left", {"i": "/ISO/x", "r": "x/7", "z": True}, {"der": b"\x30\x03\x81\x01\xff", "coer": b"\0\xff", "uper": b"\x20"}),
    ]  # fmt: skip
    whole = {"a": True, "i": "/2/\u00e9", "r": "7", "z": True}
    each = {
        rule: in_octets(f"1 1 | 00000101 {bits} | 00000001 00110111 1", rule == "aper")
        for rule in ("uper", "aper")
    }
    each |= {
        "coer": b"\x80\xff\x05" + text + b"\x017\xff",
        "der": b"\x30\x10\x80\x01\xff\x81\x05" + text + b"\x82\x017\x83\x01\xff",
    }
    by_hand(_TYPES, [*rows, ("In", whole, each)], **_how())


def test_an_iri_of_any_length_is_read_and_written():
    """Past 127 octets a length takes more, and past 16K PER sends the text in fragments (X.691 11.9.3.8)."""
    rng, long = random.Random(35), "/2/" + "x" * 40_000
    values = {
        "Iri": ["/2/" + "x" * n for n in (100, 125, 200)] + [long],
        "In": [{"a": False, "i": long, "r": "\u00e9" * 9_000, "z": True}],
    }
    for root in ("Iri", "Rel", "Set", "In", "Left", "Pick"):
        many = [random_value(_TYPES[root], rng) for _ in range(40 if _THOROUGH else 8)]
        values.setdefault(root, []).extend(many)
    seen = held(_TYPES, _RULES, values, copies=30 if _THOROUGH else 6, **_how())
    assert all(seen[rule, "wrote"] > 40 for rule in _RULES), seen
    assert all(seen[rule, "ERR"] > 60 and seen[rule, "OK"] > 40 for rule in _READS), seen


# --- what is one ------------------------------------------------------------------------------------

#: Texts with the arcs of an OID-IRI from the root on, and others that have none.
_FROM_THE_ROOT = """
/0 /1 /2 /2/0 /2/10 /2/123456789012345678901234567890 /ISO /ITU-T /x /x/40 /x/y/7
/0/39 /1/0 /ISO/39 /ITU-T/9 /ISO/x/40 /ISO/4x /iso/40 /itu-t/40 /ITU/40 /2/40 /Joint-ISO-ITU-T/40
/a-b /a-b-c /ab-c-d /a--b /abc--d /1x /1.2 /~ /_ /. /\u00e9 /\u00e9--x /\u00e9\u00e9-x /\U00010000/\U000efffd
""".split()  # fmt: skip
_NONE_FROM_THE_ROOT = [
    # no arc, an empty one, no solidus in front
    *("", "/", "//", "/2/", "//2", "/2//x", "2", "x/2", "ISO"),
    # a number with a zero in front; at the root none past 2; beneath 0 and 1, by number or by name, none past 39
    *("/00", "/02", "/2/00", "/2/01", "/3", "/10", "/20", "/0/40", "/1/40", "/ISO/40", "/ITU-T/40", "/0/100", "/ISO/399"),
    # a hyphen at either end of a label, or two as its third and fourth characters, not octets
    *("/-", "/-a", "/a-", "/2/-1", "/2/1-", "/--", "/ab--c", "/ab--", "/\u00e9\u00e9--x", "/\u00e9-", "/2/a-/b"),
    # no character of a label
    *(" /2", "/2 ", "/a b", "/2\n", "/a%20", "/a:b", "/a\0", "/a,b", '"/2"', "/a\\b", "/\ue000", "/\ufffd"),
]  # fmt: skip
#: The same beneath an arc that the text does not say.
_RELATIVE = "0 1 3 10 2/0 40 0/40 ISO/40 ITU-T/40 x x/2 a-b a--b \u00e9--x 1x 1.2/~ 99999999999999999999".split()
_NOT_RELATIVE = [
    "",
    "/",
    "/2",
    "x/",
    "x//y",
    "00",
    "01/2",
    "2/01",
    "-",
    "-a",
    "a-",
    "x/-a",
    "ab--c",
    "\u00e9\u00e9--",
    "a b",
    "2\n",
]


def test_a_text_is_an_iri_by_its_arcs():
    """X.680 34.3, 35.3, 12.26, 12.27; X.660 7.5.4 and 7.6."""
    rows, refused = [], []
    for root, good, bad in (
        ("Iri", _FROM_THE_ROOT, _NONE_FROM_THE_ROOT),
        ("Rel", _RELATIVE, _NOT_RELATIVE),
    ):
        rows += [(root, text, _sent(root, text.encode())) for text in good]
        rows += [(root, text, dict.fromkeys(_RULES)) for text in bad]
        refused += _refused(root, (text.encode() for text in bad))
    by_hand(_TYPES, rows, refused=refused, **_how())


def _refused(root: str, contents) -> list:
    """Contents octets that are no value of `root`, for the reader of every rule."""
    sent = [_sent(root, octets) for octets in contents]
    return [(root, reads, each[rule]) for each in sent for reads, rule in _READS.items()]


#: RFC 3987 2.2, `ucschar`: the first and the last of each range that an IRI's path may have as themselves.
_UCSCHAR = [(0xA0, 0xD7FF), (0xF900, 0xFDCF), (0xFDF0, 0xFFEF), (0xE1000, 0xEFFFD)]
_UCSCHAR += [(plane << 16, plane << 16 | 0xFFFD) for plane in range(1, 14)]


def test_a_label_has_the_characters_of_an_iri():
    """X.660 7.5.2: letters, digits, `-`, `.`, `_`, `~` and `ucschar`. Asked of every ASCII character, and of those on
    both sides of either end of each range beyond."""
    good = {c for c in range(128) if chr(c).isalnum() or chr(c) in "-._~/"}
    good |= {c for ends in _UCSCHAR for c in ends}
    asked = set(range(128)) | {c + d for ends in _UCSCHAR for c in ends for d in (-1, 0, 1)}
    asked = {c for c in asked if not 0xD800 <= c < 0xE000} | {0xE000, 0x10FFFF}
    inside = {c + d for low, high in _UCSCHAR for c, d in ((low, 1), (high, -1))}
    rows, refused = [], []
    for code in sorted(asked):
        text = f"a{chr(code)}b"
        if code in good | inside:
            rows.append(("Rel", text, _sent("Rel", text.encode())))
        else:
            rows.append(("Rel", text, dict.fromkeys(_RULES)))
            refused += _refused("Rel", [text.encode()])
    assert len(rows) - len(refused) // len(_READS) > 120 and len(refused) > 80 * len(_READS)
    by_hand(_TYPES, rows, refused=refused, **_how())


def test_octets_that_are_no_utf8_are_no_iri():
    """An overlong form, half a character, a surrogate, one past U+10FFFF: at the end, and with an arc behind it."""
    broken = "80 bf c0af c1bf c3 e0809f e282 eda080 edbfbf f0808080 f09f98 f4908080 f8888080 fe ff c32f e2822f".split()
    contents = [b"x" + bytes.fromhex(each) + tail for each in broken for tail in (b"", b"/x")]
    by_hand(_TYPES, [], refused=_refused("Rel", contents), **_how())
    by_hand(_TYPES, [], refused=_refused("Iri", (b"/" + octets for octets in contents)), **_how())
