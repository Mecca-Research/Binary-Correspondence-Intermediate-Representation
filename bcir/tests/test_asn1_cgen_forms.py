"""The forms of X.691, X.696 and X.690 that are few in a module and each of which the generated C has: values that
take no bits, indexes past one octet, a REAL that no IEEE 754 format holds, a DEFAULT that the components beside
it tell the type of.

Each has encodings written out by hand from the clauses, which hold the oracle, and is asked of the generated C
and of the oracle alike, with damaged copies (`bcir.tests.asn1_c_codecs.held`), under every rule; the thorough
tier has more of them, under ASan and UBSan. What this compiler does not build is refused by name when the C is
generated, never left to a status or to wrong octets.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import random
from decimal import Decimal

from bcir.asn1 import cgen, schema, tool
from bcir.asn1.codec import NULL
from bcir.asn1.generate import random_value
from bcir.asn1.schema import Contained, as_octets
from bcir.asn1.tags import Asn1Error
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import (
    Codecs,
    by_hand,
    compilers,
    has_later,
    held,
    no_warning,
    sanitized,
)
from bcir.tests.test_asn1_x682_codecs import bits_of
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_RULES = (cgen.COER, cgen.UPER, cgen.APER, "der")
_PER = (cgen.UPER, cgen.APER)
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_COPIES = 40 if _THOROUGH else 8


@functools.cache
def _types(body: str) -> dict:
    text = f"Forms DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND"
    return compile_module(text, "forms.asn1").module.types


def _spelled(types, rows) -> None:
    """Each of `rows`, (type, value, {rule: hex}), is by the oracle what is written there, and that value."""
    for root, value, each in rows:
        for rule, want in each.items():
            octets = tool.encode(types[root], value, rule)
            assert octets.hex() == want.replace(" ", ""), (root, value, rule, octets.hex())
            back = tool.decode(types[root], octets, rule)
            assert tool.encode(types[root], back, rule) == octets, (root, value, rule, back)


def _held(types, rules, values, **how):
    """`held`, in the thorough tier of C under the sanitizers."""
    return held(types, rules, values, **how, **(sanitized() if _THOROUGH and _CC else {}))


def _refused(body: str, rules, says: str, **how) -> None:
    try:
        cgen.generate(_types(body), ["R"], prefix="t_", rules=list(rules), **how)
    except Asn1Error as refusal:
        assert says in str(refusal), (body[:200], str(refusal))
    else:
        raise AssertionError(f"generated: {body[:200]}")


# --- values that take no bits -------------------------------------------------------------------

_NULLS = """
N ::= NULL
Tagged ::= [5] NULL
Left ::= SEQUENCE { a NULL DEFAULT NULL, b BOOLEAN }
Later ::= SEQUENCE { b BOOLEAN, ..., a NULL DEFAULT NULL, [[ c NULL OPTIONAL, d NULL DEFAULT NULL ]] }
Pick ::= CHOICE { a NULL, b N, ..., c NULL }
"""


def test_a_null_is_a_root_and_a_default():
    """X.691 24, 11.1.3: nothing, and as a whole message one octet of zeros; X.696 14; X.690 8.8. A NULL's DEFAULT is
    its one value, so a component with one is never there."""
    types = _types(_NULLS)
    _spelled(
        types,
        (
            ("N", NULL, {"uper": "00", "aper": "00", "coer": "", "der": "0500"}),
            ("Tagged", NULL, {"uper": "00", "aper": "00", "coer": "", "der": "8500"}),
            ("Left", {"b": True}, {"uper": "40", "aper": "40", "coer": "00 ff", "der": "3003 8101ff"}),
        ),
    )  # fmt: skip
    values = {
        "N": [NULL],
        "Tagged": [NULL],
        "Left": [{"b": True}, {"b": False, "a": NULL}],
        "Later": [{"b": True}, {"b": True, "a": NULL}, {"b": True, "c": NULL}, {"b": False, "a": NULL, "c": NULL, "d": NULL}],
        "Pick": [("a", NULL), ("b", NULL), ("c", NULL)],
    }  # fmt: skip
    there = (("Left", "uper", "c0"), ("Left", "aper", "c0"), ("Left", "coer", "80ff"))
    there += (("Left", "der", "3005 8000 8101ff"),)
    extra = [(root, rule, bytes.fromhex(octets)) for root, rule, octets in there]
    seen = _held(types, _RULES, values, copies=_COPIES, extra=extra)
    assert seen["buper", "OK"] > seen["uper", "OK"] and seen["der", "OK"] > seen["der!", "OK"]


_LISTS = """
Free ::= SEQUENCE OF NULL
Fixed ::= SEQUENCE (SIZE (3)) OF INTEGER (7)
Some ::= SET (SIZE (0..5)) OF NULL
Grows ::= SEQUENCE (SIZE (1..2, ...)) OF NULL
Of ::= SEQUENCE OF SEQUENCE { a NULL, b SEQUENCE (SIZE (2)) OF NULL }
Two ::= SEQUENCE { a SEQUENCE OF NULL, b SEQUENCE OF NULL OPTIONAL, c BOOLEAN }
Strings ::= SEQUENCE OF OCTET STRING (SIZE (0))
Sets ::= SET OF SET OF INTEGER (5)
In ::= SEQUENCE { o OCTET STRING (CONTAINING Free), ..., l Free }
C ::= CLASS { &id INTEGER UNIQUE, &Type }
Table C ::= { {&id 1, &Type Free} | {&id 2, &Type BOOLEAN} }
Open ::= SEQUENCE { id C.&id ({Table}), v C.&Type ({Table}{@id}), l Free }
Long ::= SEQUENCE (SIZE (70000)) OF NULL
Longs ::= SEQUENCE OF Long
Upto ::= SEQUENCE (SIZE (0..20000, ...)) OF NULL
Sevens ::= SEQUENCE OF INTEGER (7)
"""


def test_a_list_of_elements_that_take_no_bits_is_its_count():
    """X.691 20 has no bit for an element that has none, so that a count is all there is of such a list, in
    fragments from 16K on (11.9.3.8)."""
    types = _types(_LISTS)
    five = [NULL] * 5
    _spelled(
        types,
        (
            ("Free", five, {"uper": "05", "aper": "05", "coer": "01 05", "der": "300a" + "0500" * 5}),
            ("Fixed", [7] * 3, {"uper": "00", "aper": "00", "coer": "01 03 07 07 07"}),
            ("Some", five, {"uper": "a0", "aper": "a0", "coer": "01 05"}),
            ("Grows", five, {"uper": "82 80", "aper": "80 05", "coer": "01 05"}),
            ("Long", [NULL] * 70000, {"uper": "c4 91 70", "aper": "c4 91 70", "coer": "03 011170"}),
        ),
    )  # fmt: skip
    values = {
        "Free": [[], five, [NULL] * 200],
        "Fixed": [[7] * 3],
        "Some": [[], five],
        "Grows": [[NULL], [NULL] * 2, five, [NULL] * 200],
        "Of": [[], [{"a": NULL, "b": [NULL] * 2}] * 3],
        "Two": [{"a": five, "b": five, "c": True}, {"a": [NULL] * 300, "c": False}],
        "Strings": [[], [b""] * 3],
        "Sets": [[], [[]], [[], [5], [5, 5, 5]], [[5] * 200] * 3],
        "In": [{"o": b"\x05"}, {"o": b"\x00", "l": five}],
    }
    seen = _held(types, (*_PER, cgen.COER), values, copies=_COPIES)
    assert min(seen[rule, "OK"] for rule in ("uper", "aper", "coer")) > 20
    del values["In"]  # whose string has contents of the rule's own
    assert _held(types, ("der",), values, copies=_COPIES)["der", "OK"] > 20
    values = {
        "Free": [[NULL] * 16384],
        "Of": [[{"a": NULL, "b": [NULL] * 2}] * 16385],
        "Long": [[NULL] * 70000],
    }
    values |= {"Upto": [[NULL] * 16384, [NULL] * 20001], "Sevens": [[7] * 70000]}
    # In fragments a count has its SIZE all the same: 65,537 and 70,001 for 70,000, and behind the extension bit no
    # count of the root (20.4), 16,384 of 0..20,000.
    extra = [("Long", rule, octets) for rule in _PER for octets in ("c401", "c49171", "c49170")]
    extra += [("Upto", "uper", "e08000"), ("Upto", "aper", "80c100")]
    seen = _held(
        types,
        _PER,
        values,
        extra=[(root, rule, bytes.fromhex(octets)) for root, rule, octets in extra],
    )
    assert all((seen[rule, "OK"], seen[rule, "ERR"]) == (7, 3) for rule in ("uper", "aper")), seen
    seen = _held(types, (cgen.COER,), values)
    assert seen["coer", "OK"] >= 5, seen


@contextlib.contextmanager
def _counting_to(most: int):
    """The oracle, and the C that is generated meanwhile, with another bound than `MAX_EMPTY_ELEMENTS`."""
    before, schema.MAX_EMPTY_ELEMENTS = schema.MAX_EMPTY_ELEMENTS, most
    try:
        yield
    finally:
        schema.MAX_EMPTY_ELEMENTS = before


def test_what_takes_no_bits_is_counted_to_one_bound_in_the_whole_message():
    """Two octets stand for 16K elements, so all that a message says without a bit for it is bounded: the C counts
    what the oracle does, the elements of every list in it, in its open types and in its strings alike, and an
    element more is a limit, whichever list has it."""
    types = _types(_LISTS)
    # 40,000 as two fragments of 16K and 7,232, or as twice 20,000: a fragment of 16K, and 3,616 (11.9.3.8).
    all_, more, half, over = "c2 9c40", "c2 9c41", "c1 8e20", "c1 8e21"
    extra = [
        *((root, rule, octets) for root in ("Free", "Sevens") for rule in _PER for octets in (all_, more, "c3 00", "c2 c1 00")),
        *(("Free", "coer", octets) for octets in ("02 9c40", "02 9c41", "04 ffffffff", "08 ffffffffffffffff")),
        ("Two", "aper", f"80 {half} {half} 80"), ("Two", "aper", f"80 {half} {over} 80"),
        ("Two", "aper", f"80 {over} {half} 80"), ("Two", "coer", "80 02 4e20 02 4e20 ff"),
        ("Two", "coer", "80 02 4e20 02 4e21 ff"), ("Two", "coer", "80 02 4e21 02 4e20 ff"),
        ("In", "coer", "80 02 01 05 02 07 80 03 02 9c40"), ("In", "coer", "80 02 01 05 02 07 80 03 02 9c41"),
    ]  # fmt: skip
    # An open type is read once all beside it is: what it has then is what the rest leaves of the bound, and one
    # with more stays the octets that it came in.
    opened = ["0101 03 029c40 0100", "0101 03 029c3f 0101", "0101 03 029c40 0101", "0101 03 024e20 024e20", "0101 03 024e21 024e20"]  # fmt: skip
    opened = [bytes.fromhex(octets) for octets in opened]
    with _counting_to(40000):
        extra = [(root, rule, bytes.fromhex(octets)) for root, rule, octets in extra]
        seen = _held(
            types, (*_PER, cgen.COER), {"Free": [], "Sevens": [], "Two": [], "In": []}, extra=extra
        )
        read = [tool.decode(types["Open"], octets, "coer") for octets in opened]
        if _CC is not None:
            codecs = Codecs(types, ["Open"], [cgen.COER], probes={"Open": "v->v_sel"})
            into = Codecs(types, ["Sevens"], _PER, sinks={"Sevens": "uint8_t"})
    with _counting_to(
        140000
    ):  # each list of 70,000 has a length of its own, and takes no element's place
        two = [
            ("Longs", rule, bytes.fromhex(octets))
            for rule in _PER
            for octets in ("02 c49170 c49170", "02 c49170 c49171")
        ]
        assert _held(types, _PER, {"Longs": []}, extra=two)["aper", "OK"] == 1
    want = [int("v.resolved" in value) for value in read]
    assert want == [1, 1, 0, 1, 0], want
    assert (seen["uper", "OK"], seen["uper", "ERR"]) == (2, 6), seen
    assert (seen["aper", "OK"], seen["aper", "ERR"]) == (3, 8), seen
    assert (seen["coer", "OK"], seen["coer", "ERR"]) == (3, 6), seen
    if _CC is None:
        return
    said = codecs.ask([("dec", "coer", "Open", octets) for octets in opened])
    assert said == [f"OK {octets.hex()} {sel}" for octets, sel in zip(opened, want)], said
    said = into.ask(
        [
            ("into", rule, "Sevens", bytes.fromhex(octets))
            for rule in _PER
            for octets in (all_, more, "c3 00")
        ]
    )
    assert said == ["OK 40000 280000", "ERR 5", "ERR 5"] * 2, said
    assert schema.MAX_EMPTY_ELEMENTS == 1 << 20
    codecs = Codecs(types, ["Free"], [cgen.UPER, cgen.COER])
    most = "c4" * 16  # 16 fragments of 64K
    asked = (
        ("uper", most + "00"),
        ("uper", most + "01"),
        ("coer", "03100000"),
        ("coer", "03100001"),
    )
    got = codecs.ask([("dec", rule, "Free", bytes.fromhex(octets)) for rule, octets in asked])
    assert got == [f"OK {most}00", "ERR 5", "OK 03100000", "ERR 5"]


_ALIKE = """
Free ::= IA5String (FROM ("a"))
Some ::= IA5String (SIZE (0..3)) (FROM ("a"))
Fixed ::= NumericString (SIZE (4)) (FROM ("7"))
Grows ::= VisibleString (FROM ("x")) (SIZE (1..2, ...))
Big ::= BMPString (FROM ("a"))
First ::= IA5String (FROM ({0, 1}))
List ::= SEQUENCE OF IA5String (SIZE (0..15000)) (FROM ("a"))
Ones ::= SEQUENCE OF IA5String (SIZE (1)) (FROM ("a"))
"""


def test_a_character_of_an_alphabet_of_one_takes_no_bits_in_uper_and_one_in_aper():
    """X.691 30.5.2: for one character B is 0, so in UNALIGNED PER a string is its length alone, and its characters
    count to the bound that list elements without bits count to: a few octets would stand for any number of them.
    In ALIGNED PER each has B2 bits, the least power of two that is no less, which is 1: a 0, or for U+0001 its
    own value (30.5.4), and a message has no more of them than bits."""
    types = _types(_ALIKE)
    _spelled(
        types,
        (
            ("Free", "aaa", {"uper": "03", "aper": "03 00", "coer": "03 616161", "der": "1603 616161"}),
            ("Some", "aa", {"uper": "80", "aper": "80"}),
            ("Fixed", "7777", {"uper": "00", "aper": "00"}),
            ("Grows", "xxx", {"uper": "81 80", "aper": "80 03 00"}),
            ("Big", "a" * 9, {"uper": "09", "aper": "09 0000", "coer": "12" + "0061" * 9}),
            ("First", "\1\1\1", {"uper": "03", "aper": "03 e0", "coer": "03 010101"}),
            ("Ones", ["a"] * 9, {"uper": "09", "aper": "09 0000"}),
        ),
    )  # fmt: skip
    values = {
        "Free": ["", "a", "a" * 200],
        "Some": ["", "a", "aaa"],
        "Fixed": ["7777"],
        "Grows": ["x", "xx", "x" * 9, "x" * 300],
        "Big": ["", "a" * 5],
        "First": ["", "\1" * 5],
        "List": [[], ["", "aa"]],
        "Ones": [[], ["a"] * 17],
    }
    seen = _held(types, _RULES, values, copies=_COPIES)
    assert min(seen[rule, "OK"] for rule in _RULES) > 15
    # A bit that is another code, a bit too few, and none.
    damaged = "Free 0320, Fixed 10, First 03c0, First 0300, Big 0900, Free 03".split(", ")
    damaged = [(root, "aper", bytes.fromhex(octets)) for root, octets in map(str.split, damaged)]
    seen = _held(types, ("aper",), {root: [] for root, _rule, _octets in damaged}, extra=damaged)
    assert (seen["aper", "OK"], seen["aper", "ERR"]) == (0, 6), seen
    seen = _held(types, _PER, {"Free": ["a" * 16384, "a" * 70001], "List": [["a" * 15000] * 2]}, copies=1)  # fmt: skip
    assert min(seen[rule, "OK"] for rule in _PER) >= 3
    counted = (
        (40000, {"Free": ["a" * n for n in (40000, 40001, 49152)], "List": [["a" * 15000] * 2 + ["a" * n] for n in (10000, 10001)]}, (2, 3)),
        # An element that is one such character has no bits either, and counts with that.
        (1000, {"Ones": [["a"] * n for n in (500, 501, 1001)]}, (1, 2)),
    )  # fmt: skip
    for most, each, (within, past) in counted:
        extra = [
            (root, rule, tool.encode(types[root], value, rule))
            for rule in _PER
            for root in each
            for value in each[root]
        ]
        with _counting_to(most):
            seen = _held(types, _PER, {root: [] for root in each}, extra=extra)
            codecs = None if _CC is None else Codecs(types, list(each), _PER)
        assert (seen["uper", "OK"], seen["uper", "ERR"]) == (within, past), seen
        assert (seen["aper", "OK"], seen["aper", "ERR"]) == (within + past, 0), seen
        if codecs is not None:
            said = codecs.ask([("dec", rule, root, octets) for root, rule, octets in extra])
            assert [s for s in said if not s.startswith("OK")] == ["ERR 5"] * past, said


# --- an index of more than one octet ------------------------------------------------------------


def _held_by(i: int, count: int) -> str:
    return "BOOLEAN" if i in (0, count - 1) else "NULL"


def _numbered(count: int, word: str, step: int = 1, first: int = 0) -> str:
    return ", ".join(f"{word}{i}({first + i * step})" for i in range(count))


def _many(count: int) -> str:
    alternatives = ", ".join(f"a{i} {_held_by(i, count)}" for i in range(count))
    return f"""
C ::= SEQUENCE {{ b BOOLEAN, c CHOICE {{ {alternatives} }} }}
X ::= SEQUENCE {{ b BOOLEAN, c CHOICE {{ {alternatives}, ..., z BOOLEAN }} }}
E ::= SEQUENCE {{ b BOOLEAN, e ENUMERATED {{ {_numbered(count, "e")} }} }}
G ::= SEQUENCE {{ b BOOLEAN, e ENUMERATED {{ {_numbered(count, "g", 3, -700)} }} }}
F ::= SEQUENCE {{ b BOOLEAN, e ENUMERATED {{ {_numbered(count, "f", 5)}, ..., z(90000) }} }}
H ::= ENUMERATED {{ {_numbered(count, "h")}, ... }}
"""


def test_an_index_past_255_is_a_field_of_octets_in_the_aligned_variant():
    """X.691 11.5.7.1 to 11.5.7.3: 255 alternatives or items have an index of 8 bits, 256 of one octet and more of
    two, each on an octet's boundary, behind the extension bit where there is one; the UNALIGNED variant has as many
    bits as the greatest index takes (11.5.6). An index past the last is none."""
    rows = {
        255: {"C": "ff 40", "E": "ff 00", "X": "bf a0", "F": "bf 80", "H": "7f 00"},
        256: {"C": "80 ff 80", "E": "80 ff", "X": "80 ff 80", "F": "80 ff", "H": "00 ff"},
        257: {"C": "80 0100 80", "E": "80 0100", "X": "80 0100 80", "F": "80 0100", "H": "00 0100"},
    }
    for count in (255, 256, 257, 300):
        types = _types(_many(count))
        last = count - 1
        picks = (0, 1, 127, 128, last)
        pick = [(f"a{i}", NULL if _held_by(i, count) == "NULL" else True) for i in picks]
        values = {
            "C": [{"b": True, "c": c} for c in pick],
            "X": [{"b": True, "c": c} for c in (*pick, ("z", False))],
            "E": [{"b": False, "e": i} for i in (*picks, -1, count)],
            "G": [{"b": False, "e": i * 3 - 700} for i in (*picks, -1, count)],
            "F": [{"b": False, "e": i} for i in (*(5 * i for i in picks), 90000, -5, 3, 89999)],
            "H": list(picks),
        }
        for root, want in rows.get(count, {}).items():
            value = {"b": True, "e": last * (5 if root == "F" else 1), "c": pick[-1]}
            value = {k: v for k, v in value.items() if k in ("b", "e" if root in "EF" else "c")}
            value = last if root == "H" else value
            _spelled(types, [(root, value, {"aper": want})])
        if count != 257:  # a CHOICE of so many is much C
            values = {root: values[root] for root in ("E", "F", "H")}
        beyond = [(root, "aper", bytes.fromhex("00" if root == "H" else "80") + n.to_bytes(2, "big") + (b"\0" if root in "CX" else b"")) for root in values for n in (count - 1, count, 65535)]  # fmt: skip
        extra = beyond if count > 256 else ()
        seen = _held(types, _RULES, values, copies=_COPIES, extra=extra, level="-O0")
        assert min(seen[rule, "OK"] for rule in _RULES) >= 2 * len(picks), seen
        none = 2 if len(values) == 3 else 4  # numbers of no enumerator
        # Of an extensible enumeration X.696 and X.690 write such a number, and X.691 has no index for it.
        assert all(seen[r, "refused"] == none + 3 * (r in _PER) for r in _RULES), seen
        assert count <= 256 or seen["aper", "ERR"] >= 2 * len(values), seen


def test_the_c_type_of_an_enumerated_has_room_for_every_addition():
    """X.680 20.1: an addition may have a number that none of the root has room beside, below 0 or past 32 bits, which
    X.696 11.4 and X.690 8.4 send, and X.691 14.3 by the addition's index. Up to 32 bits it is `uint32_t`."""
    types = _types("""
    Low ::= ENUMERATED { a, ..., b(-1), c(4294967296), d(9223372036854775807) }
    Least ::= ENUMERATED { a, ..., b(-9223372036854775808), c }
    Most ::= ENUMERATED { a, ..., b(4294967295) }
    """)
    past = (1 << 63) - 1
    rows = [
        ("Low", -1, {"uper": "80", "aper": "80", "coer": "81 ff", "der": "0a 01 ff"}),
        ("Low", 1 << 32, {"uper": "81", "aper": "81", "coer": "85 01 00000000", "der": "0a 05 01 00000000"}),
        ("Low", past, {"uper": "82", "aper": "82", "coer": "88 7fffffffffffffff", "der": "0a 08 7fffffffffffffff"}),
        ("Least", -(1 << 63), {"uper": "80", "aper": "80", "coer": "88 8000000000000000", "der": "0a 08 8000000000000000"}),
        ("Least", 1, {"uper": "81", "aper": "81", "coer": "01", "der": "0a 01 01"}),
        ("Most", (1 << 32) - 1, {"uper": "80", "aper": "80", "coer": "85 00ffffffff", "der": "0a 05 00ffffffff"}),
    ]  # fmt: skip
    by_hand(
        types, [(root, n, {r: bytes.fromhex(o) for r, o in each.items()}) for root, n, each in rows]
    )
    header = cgen.generate(types, list(types), prefix="t_", rules=list(_RULES)).header
    for root, ctype in (("Low", "int64_t"), ("Least", "int64_t"), ("Most", "uint32_t")):
        assert f"struct t_{root} {{\n  {ctype} value;\n" in header, header
    probes = {root: "(uint64_t)v->value" for root in types}
    if _CC is not None:
        codecs = Codecs(types, list(types), _RULES, probes=probes)
        said = codecs.ask(
            [
                ("dec", rule, root, bytes.fromhex(each[rule]))
                for root, _n, each in rows
                for rule in _RULES
            ]
        )
        assert [int(one.split()[-1]) for one in said] == [
            n % (1 << 64) for _root, n, _each in rows for _rule in _RULES
        ]


# --- no octets ----------------------------------------------------------------------------------


def test_a_string_and_a_default_of_no_octets_are_c_without_a_warning():
    """What C has for nothing at all: no room is asked for, no array is empty, no NULL is compared with. Each host
    compiler has a warning of its own for one of them, and every warning is an error here."""
    types = _types("""
    O ::= OCTET STRING (SIZE (0))
    B ::= BIT STRING { a(0) } (SIZE (0))
    S ::= BMPString (SIZE (0))
    L ::= SET (SIZE (0)) OF OCTET STRING (SIZE (0))
    All ::= SEQUENCE { o O, o2 O, b B OPTIONAL, s S, l L, e SEQUENCE {} }
    Left ::= SEQUENCE { o OCTET STRING DEFAULT ''H, b BIT STRING DEFAULT ''B, s UTF8String DEFAULT "",
      l SEQUENCE OF INTEGER DEFAULT {}, z O DEFAULT ''H, ..., x IA5String DEFAULT "" }
    """)
    _spelled(
        types,
        (
            ("O", b"", {"uper": "00", "aper": "00", "coer": "", "der": "0400"}),
            ("S", "", {"uper": "00", "aper": "00", "coer": "", "der": "1e00"}),
            ("L", [], {"uper": "00", "aper": "00", "coer": "01 00", "der": "3100"}),
            ("Left", {}, {"uper": "00", "aper": "00", "coer": "00", "der": "3000"}),
        ),
    )  # fmt: skip
    none = {"o": b"", "o2": b"", "s": "", "l": [], "e": {}}
    values = {
        "O": [b""], "B": [BitString()], "S": [""], "L": [[]], "All": [none, {**none, "b": BitString()}],
        "Left": [{}, {"o": b"", "z": b"", "x": ""}, {"o": b"a", "b": BitString(b"\x80", 7), "s": "s", "l": [5], "x": "x"}],
    }  # fmt: skip
    for cc in compilers() or [None]:
        for level in ("-O0", "-O2") if _THOROUGH else ("-O1",):
            with no_warning():
                seen = held(types, _RULES, values, copies=_COPIES, cc=cc, level=level)
            assert all(seen[rule, "wrote"] == 9 <= seen[rule, "OK"] for rule in _RULES), seen


def test_no_compiler_warns_of_what_takes_no_bits():
    """The codec of a NULL alone, and the caller's array of elements that no bit says anything of, have parameters and
    a cursor that nothing uses."""
    nulls, lists = _types(_NULLS), _types(_LISTS)
    for cc in compilers():
        with no_warning():
            Codecs(nulls, list(nulls), _RULES, basic=True, cc=cc)
            Codecs(lists, ["Sevens"], _PER, sinks={"Sevens": "uint8_t"}, cc=cc)


# --- a SIZE with an extension marker, in X.690 --------------------------------------------------


def test_der_has_no_form_for_an_extensible_size_and_reads_every_count():
    """X.690 8.10 and 8.12 write the elements and nothing of a SIZE, so what is outside the root of one with an
    extension marker is a value like any other; without a marker it is none."""
    types = _types("""
    Grows ::= SEQUENCE (SIZE (1..2, ...)) OF INTEGER (0..9)
    Set ::= SET (SIZE (2, ..., 4)) OF BOOLEAN
    Fixed ::= SEQUENCE (SIZE (1..2)) OF INTEGER (0..9)
    """)
    row = ("Grows", [1, 2, 3], {"der": "3009 020101 020102 020103", "uper": "81 89 18"})
    _spelled(types, [row])
    values = {
        "Grows": [[1], [1, 2], [1, 2, 3], [], [5] * 200],
        "Set": [[True], [False, True], [], [True] * 9],
        "Fixed": [[1], [1, 2]],
    }
    extra = [("Fixed", "der", bytes.fromhex(o)) for o in ("3000", "3009020101020102020103")]
    seen = _held(types, _RULES, values, copies=_COPIES, extra=extra)
    assert seen["der", "wrote"] == 11 <= min(seen[r, "OK"] for r in ("der", "der!")), seen


# --- a REAL without the bounds of an IEEE 754 format --------------------------------------------

_REALS = """
Any ::= REAL
Ten ::= REAL (WITH COMPONENTS { mantissa (-1000..1000), base (10), exponent (-5..5) })
From ::= REAL (WITH COMPONENTS { mantissa (3..123456), base (10) })
Two ::= REAL (WITH COMPONENTS { base (2) })
Wide ::= REAL (WITH COMPONENTS { mantissa (-5..99999999999999999999999), base (2), exponent (-3..MAX) })
Below ::= REAL (PLUS-INFINITY | NOT-A-NUMBER | -0 | WITH COMPONENTS { mantissa (MIN..-7), exponent (MIN..100) })
Hundred ::= REAL (WITH COMPONENTS { mantissa (100..100), base (10) })
Year ::= REAL (WITH COMPONENTS { mantissa (1001..2099), base (10), exponent (0) })
Past ::= REAL (WITH COMPONENTS { mantissa (36893488147419103233..36893488147419103240), base (2) })
Far ::= REAL (WITH COMPONENTS { exponent (99999999999999999999..MAX) })
In ::= SEQUENCE { a REAL OPTIONAL, c REAL DEFAULT 1.5, d SEQUENCE OF REAL }
Set ::= SET OF REAL
"""
#: Zeros, infinities and numbers of base 2, and of base 10.
_BINARY = (0.0, -0.0, math.inf, -math.inf, math.nan, 1.0, -1.0, 0.5, 1.5, 6.0, 7.0, -7.0, -8.0, -28.0, 64.0, 1e300,
           5e-324, 1.7976931348623157e308, -(2.0**-1074), 2.0**1023, 2.0**65, 2.0**65 + 2.0**13)  # fmt: skip
_DECIMAL = tuple(map(Decimal, """1 1.5 -15 1E17 1E100000000000000000 -1E-100000000000000000
    123456789012345678901234567890.5 1000 -1000 100000 1001 1E-5 1E-6 999E5 1E6 1E8 3 2 0.3 123456 123457 12345.6
    1234560 1E99999 7E-7 -7 -6.9 -1E50 10 2000 2099 2100 20""".split()))  # fmt: skip
#: Contents octets, as X.690 8.5 and 11.3 have them, and close to that: ISO 6093's three forms with spaces, signs,
#: zeros and commas, bases 2, 8 and 16, scale factors, exponents in one octet to four, and specials.
_CONTENTS = [
    text.encode()
    for text in """\1 12|\1 +12|\1-012|\2 1.50|\2,5|\0021,|\2.|\3 1.5E+3|\00315e3|\0031.5e-03
\3000.000E9|\3-0.0E99999999999999999999|\0031.E99999999999999999999|\0031.E0000000000000000000000000001
\0031.E100000000000000000|\00310.E100000000000000000|\00310.E99999999999999999|\3.1E-100000000000000000
\3.1E-99999999999999999|\00315.E-1|\00315.E+0|\00315.E0|\00315.E+1|\00315.E1|\00315.E01|\00350.E1|\00305.E1
\3+5.E1|\0035.E|\0035.E-|\0035.E-0|\0035E1|\0035.0E1|\3|\0|\4|\3-|\3 5.E1|\0035.E1 |\0035.E1x|\1|\00112.|\0021
\00211E1|\3-15.E-1|\0033.E99999999999999999999""".replace("\n", "|").split("|")
]
_CONTENTS += [bytes.fromhex(octets) for octets in """800001 800002 80000001 80ff01 81ffff01 81ff7f01 8100ff01 8100
810001 8300 830100ff 8301ff01 8302ff7f01 820000ff01 8201000001 840001 900001 a0ff05 ac0105 b00001 8000 80 800000
c00000 80001fffffffffffff 800020000000000001 8000ffffffffffffff 800001000000000000000001 8103ff01 81040001 81fbce01
81fbcd01 8103cb1fffffffffffff 8103cc1fffffffffffff 40 41 42 43 44 7f 4000 4300 03b22e4531""".split()] + [b""]  # fmt: skip


def test_a_real_that_no_ieee_format_holds_is_its_contents_octets():
    """X.696 12.4, X.691 15 and X.690 11.3: a number of base 2 as an odd mantissa and its exponent in the fewest
    octets, one of base 10 as the characters of 11.3.2. C has them as they are, in the one spelling and held to the
    constraint, as `values` reads them: a binary64's numbers of base 2, and of base 10 any digits. BER's reader takes
    every spelling of 8.5 and gives that one."""
    types = _types(_REALS)
    _spelled(
        types,
        (
            ("Any", 1.0, {"uper": "03 80 00 01", "coer": "03 80 00 01", "der": "0903 80 00 01"}),
            ("Any", 0.0, {"uper": "00", "aper": "00", "coer": "00", "der": "0900"}),
            ("Any", -math.inf, {"uper": "01 41", "coer": "01 41", "der": "0901 41"}),
            ("Any", Decimal("-1.5"), {"coer": "08 03 2d 31 35 2e 45 2d 31", "der": "0908 032d31352e452d31"}),
            ("Any", Decimal(12), {"uper": "07 03 31 32 2e 45 2b 30"}),
        ),
    )  # fmt: skip
    in_ten = [n for n in _DECIMAL if tool.encode(types["Any"], n, "coer")]
    values = {root: [*_BINARY, *in_ten] for root in types if root not in ("In", "Set")}
    values["In"] = [{"d": []}, {"a": 2.5, "c": Decimal("1.5"), "d": [1.0, Decimal(3), 0.0]}, {"c": 1.5, "d": [Decimal("1E5")]}, {"c": 2.0, "d": []}]  # fmt: skip
    values["Set"] = [[1.0, 0.0, Decimal(1), -1.0, math.nan], [Decimal(2)] * 3]
    extra = []
    for contents in _CONTENTS:
        for root in ("Any", "Ten", "Two", "Below"):
            extra += [(root, rule, bytes([len(contents)]) + contents) for rule in _RULES[:3]]
            extra.append((root, "der", bytes([9, len(contents)]) + contents))
    seen = _held(types, _RULES, values, copies=_COPIES // 4, extra=extra)
    assert min(seen[rule, "OK"] for rule in _RULES) > 150 and seen["uper", "ERR"] > 400, seen
    assert seen["der", "OK"] > seen["der!", "OK"] + 40, seen


def test_a_float_has_the_least_mantissa_that_its_type_has():
    """What a REAL's constraint says of its mantissa is of some spelling M x 2^E of a number and not of the one with
    an odd M: 64 is 1 x 2^6, and of a type whose mantissa is 64 or whose exponent is 0 to 10 all the same."""
    types = _types("""
    One ::= REAL (WITH COMPONENTS { mantissa (64), base (2), exponent (0..10) })
    Some ::= REAL (WITH COMPONENTS { mantissa (48..100), base (2), exponent (-3..4) })
    Below ::= REAL (WITH COMPONENTS { mantissa (-100..-48), base (2), exponent (-3..4) })
    """)
    header = cgen.generate(types, list(types), prefix="t_", rules=[cgen.COER]).header
    assert header.count("  float value;") == 3, header
    values = {
        "One": [64.0, 128.0, 65536.0, 32.0, 1.0, 131072.0, -64.0, 96.0, 0.0],
        "Some": [6.0, 5.5, 5.875, 6.25, 12.5, 12.625, 48.0, 1600.0, 1616.0, 3.0, 1.0, -6.0],
        "Below": [-6.0, -5.5, -5.875, -12.5, -12.625, -1600.0, -1616.0, -3.0, 6.0],
    }
    for root, value, ok in (("One", 64.0, True), ("One", 32.0, False), ("Some", 3.0, False)):
        try:
            assert tool.encode(types[root], value, "uper") and ok, (root, value)
        except Asn1Error:
            assert not ok, (root, value)
    seen = _held(types, _RULES, values, copies=_COPIES)
    assert all((seen[rule, "wrote"], seen[rule, "refused"]) == (11, 19) for rule in _RULES), seen
    assert min(seen[rule, "OK"] for rule in _RULES) >= 11 < seen["uper", "ERR"], seen


# --- a DEFAULT that components beside it tell the type of ---------------------------------------

_TABLE = """
C ::= CLASS { &id INTEGER UNIQUE, &Type }
Rows C ::= { {&id 1, &Type INTEGER} | {&id 2, &Type BOOLEAN} | {&id 3, &Type NULL} | {&id 4, &Type T}
  | {&id 6, &Type INTEGER (0..100)} | {&id 0, &Type INTEGER} }
T ::= SEQUENCE { x INTEGER, y BOOLEAN, ... }
PAIR ::= CLASS { &a INTEGER, &b INTEGER, &Type }
Pairs PAIR ::= { {&a 1, &b 1, &Type INTEGER} | {&a 1, &b 2, &Type BOOLEAN} | {&a 2, &b 1, &Type INTEGER (0..7)} }
"""
_TOLD = f"""{_TABLE}
First ::= SEQUENCE {{ v C.&Type ({{Rows}}{{@id}}) DEFAULT INTEGER : 5, id C.&id ({{Rows}}), z BOOLEAN }}
List ::= SEQUENCE {{ id C.&id ({{Rows}}), v SEQUENCE OF C.&Type ({{Rows}}{{@id}}) DEFAULT {{INTEGER : 5, INTEGER : 7}}, z BOOLEAN }}
Maybe ::= SEQUENCE {{ id C.&id ({{Rows}}) OPTIONAL, v C.&Type ({{Rows}}{{@id}}) DEFAULT INTEGER : 5, z BOOLEAN }}
Nil ::= SEQUENCE {{ id C.&id ({{Rows}}) OPTIONAL, v C.&Type ({{Rows}}{{@id}}) DEFAULT NULL : NULL, z BOOLEAN }}
Struct ::= SEQUENCE {{ id C.&id ({{Rows}}), v C.&Type ({{Rows}}{{@id}}) DEFAULT T : {{x 300, y TRUE}}, z BOOLEAN }}
Added ::= SEQUENCE {{ id C.&id ({{Rows}}), z BOOLEAN, ..., v C.&Type ({{Rows}}{{@id}}) DEFAULT BOOLEAN : TRUE,
  [[ w C.&Type ({{Rows}}{{@id}}) DEFAULT INTEGER : 9, k INTEGER DEFAULT 4 ]] }}
Outer ::= SEQUENCE {{ r Maybe DEFAULT {{id 1, z TRUE}}, z BOOLEAN }}
Set ::= SET {{ v C.&Type ({{Rows}}{{@id}}) DEFAULT INTEGER : 5, id C.&id ({{Rows}}), z BOOLEAN }}
Pair ::= SEQUENCE {{ a PAIR.&a ({{Pairs}}), b PAIR.&b ({{Pairs}}) OPTIONAL, v PAIR.&Type ({{Pairs}}{{@a, @b}}) DEFAULT INTEGER : 5 }}
Deep ::= SEQUENCE {{ id C.&id ({{Rows}}), g CHOICE {{ p SEQUENCE {{ q C.&Type ({{Rows}}{{@id}}) }}, s INTEGER }} DEFAULT p : {{q INTEGER : 5}} }}
"""


def _beside(keys, contents, name: str = "v", **more) -> list:
    return [
        {**({} if key is None else {"id": key}), **({} if given is None else {name: given}), "z": True, **more}
        for key in keys for given in contents
    ]  # fmt: skip


_TOLD_VALUES = {
    "First": _beside((1, 2, 3, 4, 6, 9), (None,)) + _beside((1, 6), (Contained(5), Contained(6)))
    + _beside((2,), (Contained(True),)) + _beside((3,), (Contained(NULL),)) + _beside((4,), (Contained({"x": 5, "y": True}),)),
    "List": _beside((1, 2, 6, 9), (None, [])) + _beside((1, 6), ([Contained(5), Contained(7)], [Contained(5)], [Contained(7), Contained(5)])),
    "Maybe": _beside((None, 1, 2, 6, 9), (None,)) + _beside((1, 6), (Contained(5), Contained(6))),
    "Nil": _beside((None, 1, 2, 3), (None,)) + _beside((1,), (Contained(5),)) + _beside((3,), (Contained(NULL),)),
    "Struct": _beside((1, 2, 4), (None,)) + _beside((4,), (Contained({"x": 300, "y": True}), Contained({"x": 300, "y": False}))),
    "Added": _beside((1, 2, 4), (None,)) + _beside((2,), (Contained(True), Contained(False)))
    + _beside((1, 6), (Contained(9), Contained(8)), "w") + _beside((1, 2), (None,), "w", k=4)
    + _beside((1,), (Contained(9),), "w", k=5) + _beside((1,), (Contained(9),), "w", k=4),
    "Outer": [{"z": True}, {"z": False, "r": {"z": True}}, {"z": False, "r": {"id": 2, "z": True}}]
    + [{"z": False, "r": {"id": 1, "z": True, **v}} for v in ({}, {"v": Contained(5)}, {"v": Contained(6)})],
    "Set": _beside((1, 2, 6), (None,)) + _beside((1, 6), (Contained(5), Contained(6))),
    "Pair": [
        {k: v for k, v in (("a", a), ("b", b), ("v", v)) if v is not None}
        for a, b, v in ((1, 1, None), (1, 1, Contained(5)), (1, 1, Contained(6)), (1, 2, None), (1, 2, Contained(True)),
                        (2, 1, None), (2, 1, Contained(5)), (2, 1, Contained(6)), (1, None, None), (2, 2, None))
    ],
    "Deep": [{"id": 1}, {"id": 2}, {"id": 6}, {"id": 1, "g": ("s", 5)}]
    + [{"id": i, "g": ("p", {"q": Contained(n)})} for i in (1, 6) for n in (5, 6)],
}  # fmt: skip


def test_a_default_whose_type_is_told_beside_it_is_another_value_by_each_key():
    """X.682 10.19 of a DEFAULT: INTEGER 5 is `01 05` where the component beside it says INTEGER and one octet, or
    seven bits, where it says INTEGER (0..100), and it is no value where that says BOOLEAN: what is left out then is
    left out, `has_` 0 in C, as the oracle leaves it out. DER's codec has the module's octets by every key."""
    types = _types(_TOLD)
    _spelled(
        types,
        (
            ("First", {"id": 1, "z": True}, {"coer": "00 0101 ff", "der": "3006 810101 8201ff"}),
            ("First", {"id": 1, "z": True, "v": Contained(5)}, {"coer": "00 0101 ff", "der": "3006 810101 8201ff"}),
            ("First", {"id": 1, "z": True, "v": Contained(6)}, {"coer": "80 02 0106 0101 ff"}),
            ("First", {"id": 6, "z": True, "v": Contained(5)}, {"coer": "00 0106 ff"}),
            ("First", {"id": 6, "z": True, "v": Contained(6)}, {"coer": "80 01 06 0106 ff"}),
            ("First", {"id": 2, "z": True}, {"coer": "00 0102 ff"}),
        ),
    )  # fmt: skip
    for rule in _RULES:
        given = {
            root: [as_octets(types[root], value, tool.carrier(rule)) for value in values]
            for root, values in _TOLD_VALUES.items()
        }
        if rule != "der":  # and as values, where C has the types: in the root, and in no list
            for root in ("First", "Maybe", "Nil", "Struct", "Outer", "Set", "Pair"):
                given[root] = given[root] + _TOLD_VALUES[root]
        # The octets of INTEGER 5 and nothing beside them that tells the type, or 0, which is a key as good as another.
        five = as_octets(
            types["Maybe"], {"id": 1, "v": Contained(5), "z": True}, tool.carrier(rule)
        )["v"]
        given["Maybe"] = given["Maybe"] + [
            {"v": five, "z": True},
            {"id": 0, "v": five, "z": True},
            {"id": 0, "z": True},
        ]
        sent = {"coer": "80 02 0105 0101 ff", "der": "300b a003020105 810101 8201ff"}.get(rule)
        extra = [("First", rule, bytes.fromhex(sent))] if sent else []
        seen = _held(types, (rule,), given, copies=_COPIES, extra=extra, holds=False)
        assert seen[rule, "OK"] > 100, seen


def test_a_decoder_says_whether_a_default_told_beside_it_is_a_value():
    if _CC is None:
        return
    types = _types(_TOLD)
    probe = "v->has_v ? (v->v_sel << 16) + (v->v.n << 8) + v->v.p[v->v.n - 1u] : 0u"
    codecs = Codecs(types, ["First"], [cgen.COER, "der"], probes={"First": probe})
    asked = [("dec", "coer", "First", bytes.fromhex(f"0001{key}ff")) for key in ("01", "02", "06", "09")]  # fmt: skip
    asked += [
        ("dec", "der", "First", bytes.fromhex(f"30068101{key}8201ff")) for key in ("01", "02")
    ]
    got = [int(answer.split()[2]) for answer in codecs.ask(asked)]
    # Of the table's five types the first in two octets, and the fifth in one; and DER's three.
    assert got == [0x10205, 0, 0x50105, 0, 0x305, 0x305], [hex(n) for n in got]


_BRACKET = f"""{_TABLE}
E ::= SEQUENCE {{ id C.&id ({{Rows}}), v C.&Type ({{Rows}}{{@id}}) OPTIONAL }}
In ::= SEQUENCE {{ z BOOLEAN, ..., [[ e E DEFAULT {{id 1, v INTEGER : 5}}, k INTEGER OPTIONAL ]] }}
Out ::= SEQUENCE {{ z BOOLEAN, ..., e E DEFAULT {{id 1, v INTEGER : 5}} }}
Root ::= SEQUENCE {{ z BOOLEAN, e E DEFAULT {{id 1, v INTEGER : 5}} }}
"""


def test_a_default_in_a_version_bracket_has_the_octets_of_its_rule():
    """X.680 25.10: a component of a version bracket is one of the type, so its DEFAULT's open type has the octets
    of the rule that is written, as it has outside the bracket: `01 05` in X.691 and X.696, `02 01 05` in X.690."""
    types = _types(_BRACKET)
    at_default = {"z": True, "e": {"id": 1, "v": Contained(5)}}
    none = {"coer": "00 ff", "uper": "40"}
    _spelled(
        types,
        (
            # In UPER `11`, one addition as `0000000`, its presence `1`, three octets: `01`, `01 07` and padding.
            ("In", {**at_default, "k": 7}, {"coer": "80 ff 02 07 80 03 40 0107", "uper": "c0 40 d0 10 70 00"}),
            ("In", at_default, none), ("Out", at_default, none), ("Root", at_default, none),
        ),
    )  # fmt: skip
    for rule in _RULES:
        values = [
            {"z": True},
            at_default,
            {"z": True, "e": {"id": 1, "v": Contained(6)}},
            {"z": True, "e": {"id": 2}},
        ]
        given = {
            root: [as_octets(types[root], value, tool.carrier(rule)) for value in values]
            for root in ("In", "Out", "Root")
        }
        given["In"] = given["In"] + [{**value, "k": 7} for value in given["In"]]
        seen = _held(types, (rule,), given, copies=_COPIES, holds=False)
        assert seen[rule, "wrote"] == 16 <= seen[rule, "OK"], seen


# --- what a BIT STRING contains -----------------------------------------------------------------

#: Each `T` is contained in a BIT STRING of its own, wherever that is; `Alone` in none that has it in UNALIGNED PER.
_CONTAINED = """
T0 ::= INTEGER (0..7)
T1 ::= NULL
T2 ::= SEQUENCE { a BOOLEAN, b INTEGER (0..1000), l SEQUENCE (SIZE (0..4)) OF BOOLEAN DEFAULT {TRUE} }
T3 ::= IA5String (SIZE (0..20))
T4 ::= SET OF OCTET STRING
T5 ::= CHOICE { a NULL, b OCTET STRING, ..., c BOOLEAN }
T6 ::= BIT STRING { x(0), y(5) }
T7 ::= SEQUENCE OF BOOLEAN
T8 ::= SEQUENCE { a INTEGER (0..7) OPTIONAL }
T9 ::= SEQUENCE { a INTEGER (0..15) }
T10 ::= SEQUENCE { a INTEGER (0..31) }
Alone ::= INTEGER (0..7)
B0 ::= BIT STRING (CONTAINING T0)
S ::= SEQUENCE { a OCTET STRING (CONTAINING Alone), b BIT STRING (CONTAINING Alone ENCODED BY {2 1 1}),
  c SEQUENCE OF BIT STRING (CONTAINING T1), d CHOICE { n NULL, b BIT STRING (CONTAINING T2) },
  e OCTET STRING (CONTAINING SET { b BIT STRING (CONTAINING T3) }), ..., [[ f BIT STRING (CONTAINING T4) ]],
  g BIT STRING (CONTAINING SEQUENCE { b BIT STRING (CONTAINING T5) }),
  h BIT STRING (CONTAINING T6 ENCODED BY {2 1 3 0 1}), i BIT STRING (CONTAINING T7 ENCODED BY {2 1 3 1 1}) }
KIND ::= CLASS { &id INTEGER UNIQUE, &Type }
Set KIND ::= { {&id 1, &Type SEQUENCE OF BIT STRING (CONTAINING T8)} | {&id 2, &Type OCTET STRING (CONTAINING Alone)} }
Told ::= SEQUENCE { id KIND.&id ({Set}), v KIND.&Type ({Set}{@id}), w KIND.&Type (BIT STRING (CONTAINING T9)) }
Within ::= SEQUENCE { a CHOICE { l SEQUENCE OF BIT STRING, n NULL }, b OCTET STRING } (WITH COMPONENTS {
  a (WITH COMPONENTS { l (WITH COMPONENT (CONTAINING T10)) }), b (CONTAINING Alone) })
"""


def _said(bits: BitString) -> str:
    return f"OK {bits.octets.hex()} {bits.bit_length}"


def test_what_a_bit_string_contains_is_made_and_read_as_bits():
    """X.691 11.1.3.2: in a BIT STRING an encoding of UNALIGNED PER has no padding, and is one 0 bit for a value of
    none. `encode` gives octets, so a root that a BIT STRING contains has `encode_bits`, which gives the number of bits
    too, and `decode_bits` and `decode_basic_bits`, which hold the encoding to end with the last of them. The string may
    be in what a table or a type constraint has for an open type, and contain the root by an inner type constraint."""
    types = _types(_CONTAINED)
    contained = [f"T{i}" for i in range(11)]
    roots = [*contained, "Alone", "S"]
    source = cgen.generate(types, roots, prefix="t_", rules=list(_RULES), basic=True)
    assert [name for name in source.entry_points if "bits" in name] == [
        f"t_uper_{entry}_bits_{root}" for root in contained for entry in ("encode", "decode", "decode_basic")
    ]  # fmt: skip
    aligned = cgen.generate(types, ["T0"], prefix="t_", rules=[cgen.APER], basic=True)
    assert "code_bits" in source.header and "code_bits" not in aligned.header
    values = [("T0", 5), ("T1", NULL), ("T2", {"a": True, "b": 700}), ("T3", ""), ("T4", [b"\x05\x06", b"\x07"]),
              ("T5", ("a", NULL)), ("T6", BitString(b"\x80", 0)), ("T7", []), ("T7", [True] * 40_000)]  # fmt: skip
    more = 40 if _THOROUGH else 12
    values += [(root, random_value(types[root], seed)) for root in contained for seed in range(more)]  # fmt: skip
    own, asks, wants = tool.carrier("uper"), [], []

    def read(root, bits) -> None:
        for rule in ("uper", "buper"):
            asks.append(("dec bits", rule, root, bits))
            try:
                value = tool.carrier(rule).decode_bits(types[root], bits)
            except Asn1Error:
                wants.append("ERR")
                continue
            if has_later(value):  # which goes on as it came, and which C has no value for
                sent = tool.carrier(rule).encode_bits(types[root], value)
                assert sent == bits, (root, rule, value)
                wants.append("ERR 5")
                continue
            wants.append(_said(own.encode_bits(types[root], value)))

    rng = random.Random(11)
    for i, (root, value) in enumerate(values):
        bits = own.encode_bits(types[root], value)
        # which is what a field behind it leaves of them
        ended = [
            tool.encode(schema.Sequence([schema.Component("v", types[root]), schema.Component("end", types["T0"])]),
                        {"v": value, "end": end}, "uper")
            for end in (0, 7)
        ]  # fmt: skip
        differs = int.from_bytes(ended[0], "big") ^ int.from_bytes(ended[1], "big")
        fields = 8 * len(ended[0]) - differs.bit_length()
        assert bits.bit_length == (fields or 1), (root, value)
        assert bits.octets == tool.encode(types[root], value, "uper"), (root, value)
        asks.append(("enc bits", "uper", i))
        wants.append(_said(bits))
        read(root, bits)
        text = "".join(str(bits[at]) for at in range(min(bits.bit_length, 4000)))
        # a bit more, one less or one changed, and whole octets of that
        for _ in range(_COPIES if len(text) < 4000 else 1):
            at = rng.randrange(len(text))
            changed = text[:at] + "10"[int(text[at])] + text[at + 1 :]
            other = rng.choice((text + "0", text + "1", text[:-1], changed))
            read(root, bits_of(other.ljust(rng.choice((0, -(-len(other) // 8) * 8)), "0")))
    # what a sender of BASIC-PER may choose: a list sent at its DEFAULT, and the elements of a SET OF in any order
    chosen = {"T2": "1" "1" "1010111100" "001" "1", "T4": "00000010" "00000010" "0000010100000110" "00000001" "00000111"}  # fmt: skip
    for root, text in chosen.items():
        read(root, bits_of(text))
        assert wants[-2] == "ERR" and wants[-1].startswith("OK "), (root, wants[-2:])
    # an alternative that a later version added to T5, behind c: its place, a length of one octet and that
    read("T5", bits_of("1" "0" "000001" "00000001" "10000000"))  # fmt: skip
    assert wants[-2:] == ["ERR 5"] * 2, wants[-2:]
    refused = wants.count("ERR")
    assert min(refused, len(wants) - refused) > len(wants) // 10, (refused, len(wants))
    if _CC is None:
        return
    how = sanitized() if _THOROUGH else {}
    codecs = Codecs(types, contained, [cgen.UPER], values, basic=True, **how)
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        same = got == want or want == "ERR" and got.startswith("ERR ")
        assert same, (ask[:3], str(ask[-1])[:200], want[:200], got[:200])


# --- what is refused by name --------------------------------------------------------------------


def test_what_this_compiler_does_not_build_is_refused_by_name():
    """Each would be wrong octets, a status for every value or room that no message needs, or a DEFAULT that no
    constants say."""
    many = ", ".join(f"a{i} NULL OPTIONAL" for i in range(1 << 16))
    _refused(f"R ::= SEQUENCE {{ {many} }}", _PER[:1], "65536 OPTIONAL and DEFAULT components, whose presence bits PER sends in fragments (X.691 19.3)")  # fmt: skip
    few = ", ".join(f"a{i} NULL OPTIONAL" for i in range(1 << 14))
    _refused(f"R ::= SEQUENCE {{ ..., {few} }}", _PER[1:], "16384 extension additions, whose presence bits PER sends in fragments (X.691 19.8)")  # fmt: skip
    for size, rules in (("16777217..MAX", _RULES), ("1 | 16777217..16777300", (cgen.COER,))):
        _refused(f"R ::= BIT STRING {{ x(0) }} (SIZE ({size}))", rules, "a SIZE of 16777217 bits and more")  # fmt: skip
    for size, names in (("16777216..MAX", "{ x(0) }"), ("16777217..MAX", "")):
        cgen.generate(_types(f"R ::= BIT STRING {names} (SIZE ({size}))"), ["R"], prefix="t_", rules=[cgen.COER])  # fmt: skip
    for items, name, n in (
        ("a, b(9223372036854775808)", "b", 1 << 63),
        ("a(-9223372036854775809), b", "a", -(1 << 63) - 1),
        ("a, ..., b(9223372036854775808)", "b", 1 << 63),
    ):
        _refused(f"R ::= ENUMERATED {{ {items} }}", _RULES, f"R has an item '{name}' with the number {n}, past 64 bits")  # fmt: skip
    keyed = """
    O ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &n INTEGER, &Type }
    Named O ::= { {&id {1 2 3}, &n 1, &Type INTEGER} | {&id {1 2 4}, &n 2, &Type BOOLEAN} }
    """
    no_key = "is told by a component that this compiler reads no key from"
    for body, says in (
        ("id O.&id ({Named}), v O.&Type ({Named}{@id}) DEFAULT INTEGER : 5", no_key),
        ("n O.&n ({Named}) DEFAULT 1, v O.&Type ({Named}{@n}) DEFAULT INTEGER : 5", no_key),
        ("n O.&n ({Named}), s SEQUENCE { v O.&Type ({Named}{@n}) DEFAULT INTEGER : 5 }", no_key),
        ("s SEQUENCE { n O.&n ({Named}) }, v O.&Type ({Named}{@s.n}) DEFAULT INTEGER : 5", no_key),
        ("n O.&n ({Named}), m O.&n ({Named}), s SEQUENCE { v O.&Type ({Named}{@n}), w O.&Type ({Named}{@m}) }"
         " DEFAULT { v INTEGER : 5, w INTEGER : 6 }", "told by different components"),
        ("n O.&n ({Named}), s SEQUENCE { v O.&Type ({Named}{@n}), ... } DEFAULT { v INTEGER : 5 }",
         "a type that a later version may add to"),
    ):  # fmt: skip
        _refused(f"{keyed} R ::= SEQUENCE {{ {body} }}", (cgen.COER,), says)
