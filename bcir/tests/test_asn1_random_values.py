"""IF-3 — schema-driven random values, held to the checker and to every rule on every rail.

The gate (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-3): every value `random_value` generates is
admitted by the constraint checker (`bcir.asn1.admit`), and every rule round-trips it on every
rail. The values are drawn from the whole compiled IF-1 corpus -- PKIX, CMS, PKCS, OCSP, CMP,
CRMF, SCVP -- not from a hand-picked fixture, which is how they found what they found:

* the typed BER/DER rail refused every UTCTime and GeneralizedTime value, and accepted a time
  with a trailing newline as DER;
* the front end dropped an object set written with an external reference or as an object field
  of an object (`Module.Set`, `obj.&field`), and an imported class's DefinedSyntax set,
  lowering each as empty and inextensible, and left an open type behind CONTAINING unbound;
* PER, XER and JER decoded an OBJECT IDENTIFIER as a plain tuple the DER encoder refused;
* the DER, PER and OER encoders refused the `.resolved` enrichment their decoders add, and
  compared a DEFAULT with it present, writing non-canonical DER;
* JER wrote a TeletexString's octets in UTF-8 and read them back as bytes;
* the plan rail wrote every negative power of two one octet too long, and a CONTAINING octet
  string's JER as hex.

**The census.** What a rule or rail refuses is pinned, by construct, in `ORACLE_CENSUS` and
`PLAN_CENSUS` below: an unclassified refusal fails, and so does a census entry no value reaches any
more -- moving the census is a deliberate edit, the way IF-1's census moved for IF-2. The census is
IF-4's and IF-5's list; the compiled backend refuses no type of the corpus. A refusal is the only
excuse: a value a rule decodes differently from the value it encoded, a decoder that refuses its own
encoder's output, and a crash fail wherever they occur.

Tiers: the oracle and plan-rail differentials are pure Python and run in every tier; the C rails
(the plan emitter's twin and the codecs cgen compiles) need a C compiler, so they return in the
quick tier, which hides it, and run in `c-runtime` and `thorough`. Thorough draws more seeds.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal

from bcir.asn1 import constraints as C
from bcir.asn1 import jer, oer, per, xer
from bcir.asn1.admit import canonical, same_value, violations
from bcir.asn1.codec import NULL, Oid, RelativeOid, Strictness
from bcir.asn1.der import require_der
from bcir.asn1.generate import Budget, GenerationRefused, der_seeds, random_value
from bcir.asn1.schema import (
    Choice,
    Component,
    Contained,
    ObjectSetTable,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    as_octets,
)
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.tool import carrier
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.corpus import compiled_vendored

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
#: Whose octets a value has in its open types unless it is said: DER's (`schema.Carrier`).
_DER = carrier("der")
#: Seeds per corpus type. Every census entry is reached at two.
_SEEDS = 4 if _THOROUGH else 2
#: what `check_tests.py --require` asks of this module: a fault run with no C compiler exits 2
#: instead of passing over the C-rail tests that returned early (tools/testing/faults/if3.json)
_CC = __import__("bcir.toolchain", fromlist=["host_c_compiler"]).host_c_compiler()


@functools.lru_cache(maxsize=1)
def _modules() -> dict:
    """The compiled vendored IF-1 corpus, compiled once for the module."""
    return compiled_vendored()


@functools.lru_cache(maxsize=1)
def _corpus() -> tuple:
    """(module key, type name, type) for every type of every compiled vendored IF-1 module."""
    return tuple(
        (key, name, lowered.module.types[name])
        for key, lowered in sorted(_modules().items())
        for name in sorted(lowered.module.types)
    )


@functools.lru_cache(maxsize=1)
def _values() -> tuple:
    """(module key, type name, type, seed, value) for `_SEEDS` seeds of every corpus type. What an open
    type or a string has in it is there as a value (`Contained`): each rule writes it by itself (X.691
    11.2, X.696 30, X.697 41, X.682 11.4)."""
    return tuple(
        (key, name, kind, seed, random_value(kind, seed, octets=None))
        for key, name, kind in _corpus()
        for seed in range(_SEEDS)
    )


# --- the generator, held to the checker -------------------------------------------------------


def test_every_corpus_type_generates_values_the_checker_admits():
    """The first half of the gate: every value of every compiled IF-1 type is a value of its type
    in this version. Nothing is skipped: a type the generator could not produce a value of would
    be a `GenerationRefused` here, and there is none in the corpus."""
    corpus = _corpus()
    assert len(corpus) > 500, "the compiled corpus is the whole vendored IF-1 corpus"
    problems = [
        (key, name, seed, found[:2])
        for key, name, kind, seed, value in _values()
        for given in (
            value,
            as_octets(kind, value, _DER),
        )  # DER's octets, as a value has them unless told
        if (found := violations(kind, given))
    ]
    assert not problems, problems[:5]


def test_generation_is_deterministic_and_independent_of_hash_randomization():
    """The same seed gives the same value in this process and in another one hashing strings
    differently: no choice reaches a frozenset's iteration order."""
    digest = _digest_of_values(_SAMPLE_TYPES)
    assert digest == _digest_of_values(_SAMPLE_TYPES)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for hash_seed in ("0", "4242"):
        done = subprocess.run(
            [sys.executable, "-c", _DIGEST_PROGRAM],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=root,
            env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": root},
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip() == digest, f"PYTHONHASHSEED={hash_seed} moved the values"


_SAMPLE_TYPES = 120

_DIGEST_PROGRAM = f"""
from bcir.tests.test_asn1_random_values import _digest_of_values
print(_digest_of_values({_SAMPLE_TYPES}))
"""


def _digest_of_values(count: int) -> str:
    out = hashlib.sha256()
    for key, name, kind in _corpus()[:count]:
        for seed in range(3):
            out.update(repr((key, name, seed, canonical(kind, random_value(kind, seed)))).encode())
    return out.hexdigest()


def _type(text: str, name: str = "T"):
    module = compile_module(
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n" + text + "\nEND", "if3.asn1"
    ).module
    return module.types[name]


def test_a_generator_that_ignores_a_size_is_caught_by_the_checker():
    """The gate's RED: a value outside its SIZE -- what a generator ignoring the constraint makes
    -- is refused by the checker, for every kind of thing a SIZE measures (octets, characters,
    bits, elements), and so is one that skips the alphabet or the range. The fault table
    (tools/testing/faults/if3.json) breaks the generator itself and watches the corpus test
    fail."""
    cases = [
        ("T ::= OCTET STRING (SIZE (2..3))", b"\x00", "outside the constraint"),
        ("T ::= IA5String (SIZE (1..2))", "abc", "outside the constraint"),
        ("T ::= BIT STRING (SIZE (4))", BitString(b"\x80", 7), "outside the constraint"),
        ("T ::= SEQUENCE (SIZE (1..2)) OF INTEGER", [1, 2, 3], "element(s) is outside"),
        ("T ::= SEQUENCE (SIZE (1..2)) OF INTEGER", [], "element(s) is outside"),
        ('T ::= PrintableString (FROM ("a".."c"))', "abd", "outside the constraint"),
        ("T ::= INTEGER (0..7)", 8, "outside the constraint"),
        ("T ::= INTEGER (1 | 3 | 7)", 2, "outside the constraint"),
    ]
    for text, value, needle in cases:
        found = violations(_type(text), value)
        assert found and needle in found[0], (text, value, found)


def test_a_size_is_aimed_at_wherever_it_lies():
    """However far the sizes of a type are from those that a value without a SIZE is given, each value has one of them,
    the least among them: what a constraint leaves is made, and not waited for."""
    for written in (
        "OCTET STRING {}",
        "BIT STRING {}",
        "IA5String {}",
        "SEQUENCE {} OF NULL",
        "SET {} OF NULL",
    ):
        kind = _type("T ::= " + written.format("(SIZE (200..300))"))
        sizes = {C.size_of(random_value(kind, seed)) for seed in range(40)}
        assert min(sizes) == 200 and max(sizes) <= 300 and len(sizes) > 1, (written, sizes)


def test_what_except_leaves_is_made_and_not_waited_for():
    """X.680 50.5: a value of what stands before EXCEPT, in each place where the generator reads a constraint."""
    many = "WITH COMPONENTS { a (%d) }"
    for text, of, wanted in (
        ("OCTET STRING (SIZE ((3 | 400) EXCEPT 7))", len, {3, 400}),
        ("BIT STRING ((SIZE (3 | 400)) EXCEPT SIZE (7))", lambda bits: bits.bit_length, {3, 400}),
        ("SEQUENCE ((SIZE (300 | 400)) EXCEPT SIZE (3)) OF NULL", len, {300, 400}),
        ('IA5String ((FROM ("x".."z")) EXCEPT "y")', set, {"x", "y", "z"}),
        ('IA5String (FROM (("x".."z") EXCEPT "y"))', set, {"x", "z"}),
        ("INTEGER ((-70000 | 99999) EXCEPT 5)", None, {-70000, 99999}),
        ("REAL ((0.3 | 1.7) EXCEPT 5)", None, {Decimal("0.3"), Decimal("1.7")}),
        (
            f"SEQUENCE {{ a INTEGER }} (({many % 12345} | {many % 54321}) EXCEPT {many % 3})",
            lambda value: value["a"],
            {12345, 54321},
        ),
    ):
        kind, seen = _type("T ::= " + text), set()
        for seed in range(40):
            value = random_value(kind, seed)
            assert not violations(kind, value), (text, value)
            one = value if of is None else of(value)
            seen |= one if isinstance(one, set) else {one}
        assert seen == wanted, (text, seen)


def test_the_checker_names_what_it_does_not_evaluate_on_either_side_of_except():
    for text, value, named in (
        ('IA5String ("ab" EXCEPT PATTERN "a+")', "ab", 'PATTERN "a+"'),
        ('IA5String ((PATTERN "b+") EXCEPT "ab")', "b", 'PATTERN "b+"'),
        ('IA5String ((PATTERN "b+") EXCEPT PATTERN "a+")', "b", 'PATTERN "b+"'),
        ('IA5String (ALL EXCEPT PATTERN "a+")', "b", 'PATTERN "a+"'),
    ):
        (told,) = violations(_type("T ::= " + text), value)
        assert told.endswith(f" turns on {named}, which this checker does not evaluate"), told
    assert not violations(_type('T ::= IA5String (ALL EXCEPT ("ab" ^ PATTERN "a+"))'), "b")


def test_the_checker_refuses_each_way_a_value_leaves_its_type():
    """Every way out, one witness each, so a checker that stopped looking at one of them fails
    here rather than admitting the values a broken generator makes."""
    text = """
    T ::= SEQUENCE {
        a INTEGER (0..255), b BOOLEAN, c PrintableString, d OCTET STRING OPTIONAL,
        e ENUMERATED { x(0), y(5) }, f OBJECT IDENTIFIER, g GeneralizedTime, h NULL,
        i CHOICE { p INTEGER, q UTF8String }, j BIT STRING
    }"""
    kind = _type(text)
    good = {
        "a": 1, "b": True, "c": "AB", "e": 5, "f": Oid((1, 2, 840)), "g": "20240229120000Z",
        "h": NULL, "i": ("q", "z"), "j": BitString(b"\x80", 7),
    }  # fmt: skip
    assert violations(kind, good) == []
    bad = [
        ({"a": True}, "is an int"),
        ({"b": 1}, "is a bool"),
        ({"c": "a*b"}, "PrintableString repertoire"),
        ({"e": 3}, "neither its"),
        ({"f": (1, 2)}, "is an Oid"),
        ({"f": Oid((3, 1))}, "the first object identifier component is 0, 1 or 2"),
        ({"f": Oid((1, 40))}, "under arc 1 the second component is 0..39"),
        ({"g": "20230229120000Z"}, "no instant of the calendar"),
        ({"g": "2024022912000Z\n"}, "is not X.680 46.3"),
        ({"h": None}, "codec.NULL"),
        ({"i": ("r", 1)}, "no alternative is named"),
        ({"i": 5}, "(alternative, value)"),
        ({"j": BitString(b"\x81", 7)}, "padding bit is set"),
        ({"z": 1}, "unknown component"),
    ]
    for change, needle in bad:
        value = {**good, **change}
        found = violations(kind, value)
        assert any(needle in item for item in found), (change, found)
    missing = dict(good)
    del missing["a"]
    assert any("mandatory component 'a'" in item for item in violations(kind, missing))


def test_the_checker_admits_this_versions_value_set_and_no_more():
    """An extensible constraint admits its root and its additions (`Extensible.known`), never a
    value of a later version -- the checker's question, which is not the relay's: every encoder
    accepts the later value (`Extensible.permits`)."""
    kind = _type("T ::= INTEGER (0..7, ..., 9 | 11)")
    assert isinstance(kind.constraint, C.Extensible)
    for value in (0, 7, 9, 11):
        assert violations(kind, value) == [], value
    for value in (8, 10, 12, -1):
        assert violations(kind, value), value
        assert kind.constraint.permits(value)  # the relay posture admits it
    enumerated = _type("T ::= ENUMERATED { a(0), b(1), ..., c(7) }")
    assert violations(enumerated, 7) == []
    assert violations(enumerated, 8)


#: Values of a type: those of one group are one value in several forms, and those of two groups are two.
_APART = (
    ("BOOLEAN", ((False,), (True,))),
    ("INTEGER", ((0,), (1,), (-1,), (1 << 70,))),
    ("ENUMERATED { a, b }", ((0,), (1,))),
    ("OBJECT IDENTIFIER", ((Oid((1, 2, 3)),), (Oid((1, 2, 4)),), (Oid((1, 2)),))),
    ("RELATIVE-OID", ((RelativeOid((1, 2)),), (RelativeOid((2, 1)),), (RelativeOid((1,)),))),
    ("REAL", ((1.5,), (Decimal("1.5"), Decimal("1.50")), (0.0,), (-0.0,), (math.nan, -math.nan),
              (math.inf,), (-math.inf,), (Decimal("1.5000000000000000000000000000000000000000001"),))),
    ("BIT STRING", ((BitString(b"\x80", 4),), (BitString(b"\x80", 0),), (BitString(b"\xa0", 4),),
                    (BitString(b"", 0),), (BitString(b"\x00\x80", 4),))),
    ("BIT STRING { a(0), b(1) }", ((BitString(b"\x80", 7), BitString(b"\x80", 0), BitString(b"\x80\0", 3)),
                                   (BitString(b"", 0), BitString(b"\0", 2)), (BitString(b"\xc0", 6),))),
    ("OCTET STRING", ((b"\x01", bytearray(b"\x01")), (b"\x01\x00",), (b"",))),
    ("UTF8String", (("a",), ("b",), ("",))),
    ("DATE", (("2020-01-01",), ("2020-01-02",))),
    ("DURATION", (("P1Y0M3D", "P1Y3D"), ("P1Y4D",), ("P1Y",))),
    ("SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, c INTEGER DEFAULT 5 }", (
        ({"a": 1}, {"a": 1, "c": 5}, {"c": 5, "a": 1}), ({"a": 1, "c": 6},), ({"a": 2},),
        ({"a": 1, "b": False}, {"b": False, "a": 1, "c": 5}), ({"a": 1, "b": True},))),
    ("SET { a INTEGER, b BOOLEAN OPTIONAL, c SET OF INTEGER DEFAULT {1, 2} }", (
        ({"a": 1}, {"a": 1, "c": [2, 1]}), ({"a": 1, "c": [1]},), ({"a": 1, "b": True},))),
    ("SEQUENCE OF INTEGER", (([1, 2],), ([2, 1],), ([1],), ([1, 2, 2],), ([],))),
    ("SET OF INTEGER", (([1, 2], [2, 1]), ([1],), ([1, 2, 2], [2, 1, 2]), ([1, 1, 2],), ([],))),
    ("SET OF SET OF INTEGER", (([[1, 2], [3]], [[3], [2, 1]]), ([[1], [2, 3]],), ([[1, 2, 3]],))),
    ("CHOICE { a INTEGER, b INTEGER, c SET OF INTEGER }", (
        (("a", 1),), (("a", 2),), (("b", 1),), (("c", [1, 2]), ("c", [2, 1])), (("c", [1]),))),
    ("SEQUENCE { n INTEGER, t N OPTIONAL }", (
        ({"n": 1},), ({"n": 1, "t": {"n": 1}},), ({"n": 1, "t": {"n": 1, "t": {"n": 1}}},),
        ({"n": 1, "t": {"n": 1, "t": {"n": 2}}},))),
    ("OCTET STRING (CONTAINING SET OF INTEGER)", (
        (Contained([1, 2]), Contained([2, 1]), bytes.fromhex("3106020101020102")),
        (Contained([1]), bytearray.fromhex("3103020101")), (Contained([]), b"\x31\x00"))),
    ("BIT STRING (CONTAINING INTEGER)", (
        (Contained(5), BitString(b"\x02\x01\x05", 0)), (Contained(6),))),
)  # fmt: skip


def test_the_comparison_of_two_values_sees_every_difference_and_no_other():
    """`canonical` and `same_value` are what every differential here asks, so a comparison that is blind to
    a type would pass each codec of it. Two forms of one value are one (X.680 22.7, 25.12 and 28, X.690
    11.9.1), and two values are two, alone and within another value."""
    for notation, groups in _APART:
        for name in ("N", "SEQUENCE OF CHOICE { x N }"):
            kind = _type(f"N ::= {notation}  T ::= {name}")
            within = (lambda value: value) if name == "N" else (lambda value: [("x", value)])
            forms = [(at, within(value)) for at, group in enumerate(groups) for value in group]
            for at, one in forms:
                assert violations(kind, one) == [], (notation, one)
                for other, two in forms:
                    same = (
                        canonical(kind, one) == canonical(kind, two),
                        same_value(kind, one, two),
                    )
                    assert same == (at == other, at == other), (notation, one, two, same)


def test_an_open_type_holds_the_type_its_row_selects():
    """X.682 §10: the generator gives the governing component a row's value and the open type a
    value of that row's type; the checker refuses octets of another type, and octets under an
    inextensible table's unknown row."""
    inner = Sequence((Component("n", Primitive(Universal.INTEGER, "INTEGER")),), "Inner")
    table = ObjectSetTable(
        "C",
        ({"&id": 1, "&Type": inner}, {"&id": 2, "&Type": Primitive(Universal.BOOLEAN, "BOOLEAN")}),
    )
    opened = OpenType(
        "OPEN", table=table, field="&Type", governing=(("id",),), governing_fields=("&id",)
    )
    ident = Primitive(Universal.INTEGER, "INTEGER", table_values=(1, 2))
    kind = Sequence((Component("id", ident), Component("body", opened)), "Outer")
    for seed in range(20):
        value = random_value(kind, seed)
        assert violations(kind, value) == []
        row = table.select({"&id": value["id"]})[0]
        row["&Type"].decode(decode_one(value["body"]), strictness=Strictness.DER)
    wrong = {"id": 1, "body": encode_tlv(Primitive(Universal.BOOLEAN).encode(True))}
    assert any("type its row selects" in v for v in violations(kind, wrong))
    assert any("no row of its table" in v for v in violations(kind, {"id": 3, "body": b"\x05\x00"}))


def test_a_type_with_no_reachable_value_is_refused_not_answered():
    """An empty value set, and a recursion with no exit, are `GenerationRefused` naming why --
    never a value outside the type."""
    empty = Primitive(
        Universal.INTEGER,
        "INTEGER",
        constraint=C.Intersection((C.ValueRange(0, 1), C.ValueRange(5, 6))),
    )
    _expect_refusal(lambda: random_value(empty, 0), "no value within")
    registry: dict = {}
    node = Sequence((Component("next", Reference("Loop", registry, "Loop", ("Loop",))),), "Loop")
    registry["Loop"] = node
    _expect_refusal(lambda: random_value(node, 0), "no exit")


def _expect_refusal(action, needle: str) -> None:
    try:
        action()
    except GenerationRefused as exc:
        assert needle in str(exc), exc
        return
    raise AssertionError(f"expected a refusal mentioning {needle!r}")


def test_a_budget_bounds_every_unbounded_size():
    """`Budget` caps what the schema leaves open, and never shortens what it requires."""
    kind = _type(
        "T ::= SEQUENCE { s OCTET STRING, l SEQUENCE OF INTEGER, f OCTET STRING (SIZE (5)) }"
    )
    budget = Budget(items=1, length=2)
    for seed in range(40):
        value = random_value(kind, seed, budget=budget)
        assert len(value["s"]) <= 2 and len(value["l"]) <= 1 and len(value["f"]) == 5, value


# --- every rule, on the oracle --------------------------------------------------------------------


def _der_encode(kind, value) -> bytes:
    return encode_tlv(kind.encode(value))


def _der_decode(kind, data: bytes):
    tlv = decode_one(data)
    require_der(tlv, schema=True)  # the schema tells a SET (10.3) from a SET OF (11.6)
    return kind.decode(tlv, strictness=Strictness.DER)


#: Every rule the oracle carries: an encoder and the decoder its octets must read back.
RULES = {
    "DER": (_der_encode, _der_decode),
    "UPER": (lambda k, v: per.encode_per(k, v), lambda k, b: per.decode_per(b, k)),
    "APER": (
        lambda k, v: per.encode_per(k, v, variant=per.PerVariant.ALIGNED),
        lambda k, b: per.decode_per(b, k, variant=per.PerVariant.ALIGNED),
    ),
    "COER": (lambda k, v: oer.encode_oer(k, v), lambda k, b: oer.decode_oer(k, b)),
    "BOER": (
        lambda k, v: oer.encode_oer(k, v, rules=oer.OerRules.BASIC),
        lambda k, b: oer.decode_oer(k, b, rules=oer.OerRules.BASIC),
    ),
    "CXER": (lambda k, v: xer.encode_xer(k, v), lambda k, b: xer.decode_xer(b, k)),
    "XER": (
        lambda k, v: xer.encode_xer(k, v, rules=xer.XerRules.BASIC),
        lambda k, b: xer.decode_xer(b, k, rules=xer.XerRules.BASIC),
    ),
    "CJER": (lambda k, v: jer.encode_jer(k, v), lambda k, b: jer.decode_jer(b, k)),
    "JER": (
        lambda k, v: jer.encode_jer(k, v, rules=jer.JerRules.BASIC),
        lambda k, b: jer.decode_jer(b, k, rules=jer.JerRules.BASIC),
    ),
}

#: A refusal's construct, read from the oracle's own message: (label, pattern).
_CONSTRUCTS = (
    ("BIT STRING", r"(universal type 3\b|BIT STRING: universal tag 3 has no OER)"),
    ("REAL", r"(universal type 9\b|REAL: universal tag 9 has no OER)"),
    ("RELATIVE-OID", r"universal type 13\b"),
    ("UTCTime", r"(universal type 23\b|UTCTime: universal tag 23 has no OER)"),
    ("GeneralizedTime", r"(universal type 24\b|GeneralizedTime: universal tag 24 has no OER)"),
    ("unresolved open type", r"(could not be resolved|is a value in the tags of its own type)"),
)

#: What each rule refuses over the corpus, by construct: IF-4's and IF-5's list for the oracle.
#: A refusal outside its rule's row fails; so does a row entry no value reaches any more.
ORACLE_CENSUS = {
    "DER": frozenset(),
    "UPER": frozenset(),  # IF-4a: BIT STRING (X.691 16), UTCTime and GeneralizedTime (as VisibleString)
    "APER": frozenset(),
    "COER": frozenset(),  # IF-4a: BIT STRING (X.696 13), the times; an untagged CHOICE (20.1 NOTE 3)
    "BOER": frozenset(),
    "CXER": frozenset({"unresolved open type"}),
    "XER": frozenset(),  # a value of a type that nothing tells is the digits of its octets (8.5)
    "CJER": frozenset({"unresolved open type"}),
    "JER": frozenset({"unresolved open type"}),
}


def _construct(message: str) -> str | None:
    return next((label for label, pattern in _CONSTRUCTS if re.search(pattern, message)), None)


def _round_trips(rules: tuple[str, ...]) -> None:
    """Every value under each of `rules`: encoded, decoded, the same value again, and the same octets
    from the value a decoder gives, which has the rule's own octets in an open type. A refusal's
    construct is in the rule's census row, and each construct of that row is refused somewhere: no
    entry outlives what it records."""
    failures, refused, done = [], {rule: set() for rule in rules}, 0
    for key, name, kind, seed, value in _values():
        mine, read = canonical(kind, value), None
        holds = "Contained(" in repr(value)
        for rule in rules:
            encode, decode = RULES[rule]
            octets = carrier(rule.lower())
            where = (rule, key, name, seed)
            try:
                data = encode(kind, value)
            except Asn1Error as exc:
                label = _construct(str(exc))
                refused[rule].add(label or f"unclassified: {str(exc)[:160]}")
                continue
            try:
                back = decode(kind, data)
                wrong = violations(kind, back, octets) if _THOROUGH or not seed else []
                if (
                    wrong
                ):  # what a decoder gives, with the DEFAULTs in it, is a value of the type too
                    failures.append((where, f"no value of its type: {wrong[0]}"[:200]))
                same = mine == canonical(kind, back, octets)
                if not same and rule in ("XER", "CXER"):
                    read = read or canonical(kind, _in_notation(value))
                    same = read == canonical(kind, _in_notation(back), octets)
                if holds and (_THOROUGH or not seed):
                    again = encode(kind, as_octets(kind, value, octets))
                    if rule in ("XER", "JER"):  # as digits, or a SET OF in the order DER has it in
                        same = same and mine == canonical(kind, decode(kind, again), octets)
                    else:
                        same = same and again == data
            except Asn1Error as exc:
                failures.append((where, f"refuses its own: {exc}"[:200]))
                continue
            except Exception as exc:  # noqa: BLE001 -- a crash is a finding, never a lost row
                failures.append((where, f"{type(exc).__name__}: {exc}"[:200]))
                continue
            done += 1
            if not same:
                failures.append((where, "another value"))
    assert not failures, failures[:6]
    for rule in rules:
        assert refused[rule] == ORACLE_CENSUS[rule], (
            f"{rule} refuses {sorted(refused[rule] - ORACLE_CENSUS[rule])} outside its census, and no "
            f"longer {sorted(ORACLE_CENSUS[rule] - refused[rule])}: move the census"
        )
    assert done > len(rules) * len(_values()) * 0.7, "most values round-trip"


def _in_notation(value):
    """A value with each REAL the base-10 one of its XML notation, which does not say a REAL's
    base (X.680 21.5, 21.7): XER reads a base-2 value back as that one, and differs from the
    other rules in nothing else."""
    if isinstance(value, float) and value and math.isfinite(value):
        return Decimal(repr(value))
    if isinstance(value, Contained):
        return Contained(_in_notation(value.value))
    if isinstance(value, dict):
        return {name: _in_notation(item) for name, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_in_notation(item) for item in value)
    return value


def test_der_and_oer_round_trip_every_value_on_the_oracle():
    """The second half of the gate, on the Python rails: each value encodes and decodes back to itself
    under DER and canonical and basic OER, or the rule refuses a construct its census row names."""
    _round_trips(("DER", "COER", "BOER"))


def test_per_round_trips_every_value_on_the_oracle():
    """As under DER and OER, under CANONICAL-PER, unaligned and aligned."""
    _round_trips(("UPER", "APER"))


def test_the_text_rules_round_trip_every_value_on_the_oracle():
    """As under DER and OER, under canonical and basic XER and JER."""
    _round_trips(("CXER", "XER", "CJER", "JER"))


def test_every_rule_is_among_those_that_round_trip():
    """No rule of `RULES` is left out of the three tests above."""
    held = [r for name in ("der_and_oer", "per", "the_text_rules") for r in _rules_of(name)]
    assert sorted(held) == sorted(RULES) and set(RULES) == set(ORACLE_CENSUS)


def _rules_of(name: str) -> tuple[str, ...]:
    """The rules that a test above hands `_round_trips`."""
    test = next(f for n, f in globals().items() if n.startswith(f"test_{name}_round_trip"))
    return next(c for c in test.__code__.co_consts if isinstance(c, tuple))


# --- the plan rail --------------------------------------------------------------------------------

#: What the plan compiler refuses over the corpus, by construct (its own refusal names it).
PLAN_CENSUS = frozenset(
    {"SetOf", "OpenType", "Set", "BIT STRING", "UTCTime", "GeneralizedTime", "TeletexString",
     "BMPString", "UniversalString", "GeneralString", "RELATIVE-OID", "recursion"}
)  # fmt: skip


def _plan_construct(message: str) -> str | None:
    found = re.search(r"does not compile (\w+)", message)
    if found:
        return found.group(1)
    found = re.search(r"no leaf rule for universal tag \d+ \(([^)]+)\)", message)
    if found:
        return found.group(1)
    if "recurs" in message or "depth" in message:
        return "recursion"
    return None


@functools.lru_cache(maxsize=1)
def _plans() -> tuple:
    """(key, name, kind, plan) for every corpus type the plan compiler compiles, and the
    constructs it refused the others for."""
    from bcir.asn1.encode_plan import compile_encode_plan

    plans, refused = [], set()
    for key, name, kind in _corpus():
        try:
            plans.append((key, name, kind, compile_encode_plan(kind, module=key, type_name=name)))
        except Asn1Error as exc:
            refused.add(_plan_construct(str(exc)) or f"unclassified: {str(exc)[:160]}")
    return tuple(plans), frozenset(refused)


def test_the_plan_rail_writes_the_oracles_octets():
    """E1's plan-driven emitters, which the C twin is held to, against the oracle on the
    generated values: DER, COER and the four PER rows byte for byte, BER by the value it decodes
    to (the plan's BER uses indefinite lengths, a spelling the DER oracle never writes), JER byte
    for byte or a refusal naming X.697 §25.4's contents constraint."""
    from bcir.asn1.emit import EmitRules, emit, flatten

    plans, refused = _plans()
    assert refused <= PLAN_CENSUS, sorted(refused - PLAN_CENSUS)
    assert len(plans) > 150
    oracle = {
        EmitRules.DER: RULES["DER"][0],
        EmitRules.COER: RULES["COER"][0],
        EmitRules.JER: RULES["CJER"][0],
        EmitRules.CANONICAL_PER_ALIGNED: RULES["APER"][0],
        EmitRules.CANONICAL_PER_UNALIGNED: RULES["UPER"][0],
        EmitRules.BASIC_PER_ALIGNED: lambda k, v: per.encode_per(
            k, v, variant=per.PerVariant.ALIGNED, rules=per.PerRules.BASIC
        ),
        EmitRules.BASIC_PER_UNALIGNED: lambda k, v: per.encode_per(k, v, rules=per.PerRules.BASIC),
    }
    failures = []
    for key, name, kind, plan in plans:
        for seed in range(_SEEDS):
            value = random_value(kind, seed)
            stream = flatten(plan, value)
            for rule in EmitRules:
                where = (key, name, seed, rule.name)
                try:
                    got = emit(plan, stream, rules=rule)
                except Asn1Error as exc:
                    if not (rule is EmitRules.JER and "§25.4" in str(exc)):
                        failures.append((where, f"refused: {exc}"[:200]))
                    continue
                if rule is EmitRules.BER:
                    back = kind.decode(decode_one(got), strictness=Strictness.BER)
                    if not same_value(kind, value, back):
                        failures.append((where, "BER decodes to another value"))
                    continue
                try:
                    want = oracle[rule](kind, value)
                except Asn1Error as exc:
                    failures.append(
                        (where, f"the plan emitted what the oracle refuses: {exc}"[:200])
                    )
                    continue
                if got != want:
                    failures.append((where, f"{got[:24].hex()} != {want[:24].hex()}"))
    assert not failures, failures[:6]


def test_a_negative_power_of_two_is_minimal_on_the_plan_rail():
    """X.690 §8.3.2: -128 is one octet, `80`. The plan's value stream wrote `ff 80`, and every
    negative power of two past it one octet long -- non-minimal DER, and a COER integer of
    another width (the generator reaches 2^k edges; the plan rail's corpus held none)."""
    from bcir.asn1.emit import EmitRules, emit, flatten
    from bcir.asn1.encode_plan import compile_encode_plan

    kind = Sequence((Component("v", Primitive(Universal.INTEGER, "INTEGER")),), "X")
    plan = compile_encode_plan(kind, module="M", type_name="X")
    for n in (-128, -129, -32768, -32769, -(1 << 55), -(1 << 63), -(1 << 64), 127, 128):
        assert emit(plan, flatten(plan, {"v": n}), rules=EmitRules.DER) == _der_encode(
            kind, {"v": n}
        ), n


# --- the C rails ----------------------------------------------------------------------------------


def test_the_plan_emitters_c_twin_writes_the_same_octets():
    """`bcir_emit.c` reads the same descriptor and value stream as `emit` and must write the same
    octets for every generated value of every plan it reads. It reads plan version 5; a version 6
    (a type's own tags) or 7 (a contents constraint) plan is refused by its version line, which
    §5.1 requires of an unknown descriptor feature."""
    if _CC is None:
        return
    from bcir.asn1.emit import EmitRules, emit, flatten
    from bcir.asn1.encode_plan import PLAN_VERSION
    from bcir.tests.test_c_emit import _RULES as C_RULES
    from bcir.tests.test_c_emit import _build, _drive

    plans, _ = _plans()
    lines, expect = [], []
    for key, name, kind, plan in plans:
        if plan.plan_version != PLAN_VERSION:
            continue
        lines.append("plan " + plan.serialize().hex())
        expect.append(("plan", key, name, None, None))
        for seed in range(_SEEDS):
            value = random_value(kind, seed)
            stream = flatten(plan, value)
            for rules, label in C_RULES:
                try:
                    want = emit(plan, stream, rules=rules)
                except Asn1Error:
                    continue
                lines.append(f"emit {label} {stream.hex() or '-'}")
                expect.append((label, key, name, want, _c_twin_limit(label, value)))
    assert len(expect) > 500
    with tempfile.TemporaryDirectory() as tmp:
        replies = _drive(_build(tmp), lines)
    assert len(replies) == len(expect), (len(replies), len(expect))
    bad, limited = [], 0
    for (label, key, name, want, limit), reply in zip(expect, replies):
        if label == "plan":
            if reply != "ok":
                bad.append(((key, name), reply[:80]))
        elif reply.startswith("err 9 ") and limit:
            limited += 1  # C_TWIN_CENSUS: a width the twin refuses, not a wrong octet
        elif reply != "ok " + want.hex():
            bad.append(((label, key, name), reply[:80]))
    assert not bad, bad[:5]
    assert limited < len(expect) // 10, "the census excuses few values, not most"
    assert EmitRules  # the rows above are C_RULES, the E2 harness's own list


#: What the plan emitter's C twin refuses that the Python rail writes, both widths it has no
#: bignum for (`bcir_emit.c`): an OBJECT IDENTIFIER subidentifier past 32 bits on every X.690,
#: OER and PER row (JER carries the dotted text), and a constrained PER integer whose distance
#: from its bound passes 64 bits. Read off the VALUE, so a refusal anywhere else fails.
C_TWIN_CENSUS = ("OBJECT IDENTIFIER subidentifier past 32 bits", "PER integer past 64 bits")


def _c_twin_limit(label: str, value) -> bool:
    wide_oid = big_int = False
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, Oid):
            subs = [40 * v[0] + v[1], *v[2:]]
            wide_oid = wide_oid or max(subs) > 0xFFFFFFFF
        elif isinstance(v, bool):
            continue
        elif isinstance(v, int):
            big_int = big_int or abs(v) >= (1 << 64) - (1 << 16)
        elif isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
        elif isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
            stack.append(v[1])
    return (wide_oid and label != "jer") or (big_int and "per" in label)


def _fits(model, root: str, value) -> bool:
    """Whether `value` is representable in cgen's C model of `root`: an INTEGER past its C
    scalar (an unconstrained INTEGER is `int64_t`; a certificate serial number may be 160 bits)
    has no C value to write -- a census row of its own, not a codec failure."""
    from bcir.asn1.cgen import CMember

    bounds = {
        "int8_t": (-(1 << 7), (1 << 7) - 1), "int16_t": (-(1 << 15), (1 << 15) - 1),
        "int32_t": (-(1 << 31), (1 << 31) - 1), "int64_t": (-(1 << 63), (1 << 63) - 1),
        "uint8_t": (0, (1 << 8) - 1), "uint16_t": (0, (1 << 16) - 1),
        "uint32_t": (0, (1 << 32) - 1), "uint64_t": (0, (1 << 64) - 1),
    }  # fmt: skip

    def walk(member, v) -> bool:
        k = member.kind
        if k.kind == "seq":
            return all(walk(m, v[m.name]) for m in k.members if m.name in v)
        if k.kind == "choice":
            alt = next(m for m in k.members if m.name == v[0])
            return walk(alt, v[1])
        if k.kind == "seqof":
            return all(walk(k.element, item) for item in v)
        if k.kind == "int":
            low, high = bounds.get(k.ctype, (None, None))
            return low is not None and low <= v <= high
        return True

    c = model.ctype_of(model.types[root], root)
    return walk(CMember("root", c), value)


def _ber_respell(data: bytes, seed: int) -> bytes:
    """A BER spelling of the DER `data` that X.690 clause 8 permits and clauses 10 and 11 forbid,
    chosen node by node from `seed`: indefinite and over-long lengths (8.1.3), strings sent as
    constructed segments (8.7.3, 8.6.4, 8.23.6), a BOOLEAN's TRUE as 01 (8.2.2), a BIT STRING's
    padding set (8.6.2.3), a universal SET's components in another order (8.11, 8.12). Read by
    tags alone, so a string under an IMPLICIT tag keeps its spelling."""
    import random

    from bcir.asn1.length import encode_length
    from bcir.asn1.tags import Tag, encode_tag

    rng = random.Random(seed)
    strings = {4, 7, 12, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30}

    def length(body: bytes) -> bytes:
        n = len(body)
        if rng.random() < 0.3:  # one octet more than the fewest (10.1)
            k = (n.bit_length() + 7) // 8 + 1
            return bytes([0x80 | k]) + n.to_bytes(k, "big")
        return encode_length(n)

    def wrap(tag: bytes, body: bytes) -> bytes:
        if tag[0] & 0x20 and rng.random() < 0.4:
            return tag + b"\x80" + body + b"\x00\x00"
        return tag + length(body) + body

    def spell(t) -> bytes:
        tag = encode_tag(t.tag)
        if t.constructed:
            kids = [spell(c) for c in t.children]
            if t.tag.is_universal and t.tag.number == 17 and rng.random() < 0.5:
                kids.reverse()
            return wrap(tag, b"".join(kids))
        content, number = t.content, t.tag.number if t.tag.is_universal else -1
        if number == 1 and content == b"\xff" and rng.random() < 0.7:
            content = bytes([rng.randrange(1, 255)])
        if number == 3 and len(content) > 1 and content[0] and rng.random() < 0.5:
            content = content[:-1] + bytes([content[-1] | (1 << rng.randrange(content[0]))])
        if number in strings and len(content) >= 2 and rng.random() < 0.5:
            cut = rng.randrange(1, len(content))
            segments = (content[:cut], content[cut:])
            body = b"".join(b"\x04" + encode_length(len(p)) + p for p in segments)
            return wrap(encode_tag(Tag(t.tag.cls, t.tag.number, True)), body)
        if number == 3 and len(content) > 2 and rng.random() < 0.5:
            cut = rng.randrange(1, len(content) - 1)
            segments = (b"\x00" + content[1 : 1 + cut], content[:1] + content[1 + cut :])
            body = b"".join(b"\x03" + encode_length(len(p)) + p for p in segments)
            return wrap(encode_tag(Tag(t.tag.cls, t.tag.number, True)), body)
        return tag + length(content) + content

    return spell(decode_one(data))


#: The corpus modules one test compiles are every sixth: an optimising compiler needs half an hour
#: for all of them, and run_all's pool runs separate tests side by side.
_CODEC_GROUPS = 6


def _codecs_round_trip(group: int) -> None:
    """Every type cgen compiles of the corpus modules in `group`, under COER, UPER, APER and DER,
    held to the oracle on every generated value its C model can hold: the oracle's octets out, a
    decode that re-encodes to exactly them back. DER's decoder reads BER (`ber`) and DER alone
    (`der`): each value's DER respelled in BER (`_ber_respell`) is read by both as the oracle reads
    it under BER and under DER. There is no type of the corpus that cgen refuses to compile."""
    from bcir.asn1.cgen import APER, COER, UPER, CModel, ValueWriter, generate
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.schema import Module

    by_module: dict = {}
    refused = []
    chosen = sorted({key for key, _name, _kind in _corpus()})[group::_CODEC_GROUPS]
    for key, name, kind in _corpus():
        if key not in chosen:
            continue
        types = _modules()[key].module.types
        try:
            generate(types, [name], prefix="t_", rules=[COER, UPER, APER, DER])
        except Asn1Error as exc:
            refused.append((key, name, str(exc)))
            continue
        by_module.setdefault(key, []).append(name)
    assert not refused, refused[:6]
    assert sum(len(v) for v in by_module.values()) >= 10, by_module
    if _CC is None:
        return
    rules = [COER, UPER, APER, DER]
    # `der` reads DER alone, `ber` reads BER; both encode DER
    names = ["coer", "uper", "aper", "der", "ber"]
    oracle = {
        "coer": RULES["COER"][0],
        "uper": RULES["UPER"][0],
        "aper": RULES["APER"][0],
        "der": RULES["DER"][0],
        "ber": RULES["DER"][0],
    }
    calls = {r: (f"{r}_encode_", f"{r}_decode_") for r in ("coer", "uper", "aper")}
    calls["der"] = ("der_encode_", "der_decode_der_")
    calls["ber"] = ("der_encode_", "der_decode_")
    files, cases, decls, wrappers = {}, [], [], []
    links: set = set()  # the runtime/c units a codec names (the one UTF-8 rail)
    for index, (key, roots) in enumerate(sorted(by_module.items())):
        types = _modules()[key].module.types
        prefix = f"m{index}_"
        source = generate(types, roots, prefix=prefix, rules=rules)
        links.update(source.links)
        files[source.header_name] = source.header
        files[f"{prefix}codec.c"] = source.source
        model = CModel(types, roots, prefix)
        writer = ValueWriter(model)
        for root in roots:
            cname = model.root_type(root).cname
            for seed in range(_SEEDS):
                value = random_value(types[root], seed, octets=None)
                given = {rule: as_octets(types[root], value, carrier(rule)) for rule in rules}
                if not _fits(model, root, given[DER]):
                    continue
                case = len(cases)
                # One C value, or one for each rule where an open type is in it, or in a DEFAULT that
                # it leaves out: the octets there are the rule's own, which its decoder resolves.
                apart = model.open_defaults or "Contained(" in repr(value)
                for writer.rule in rules if apart else rules[:1]:
                    writer.define(f"v{case}_{writer.rule}", root, given[writer.rule])
                cases.append((key, root, seed, types[root], given))
                for rname, rule in zip(names, (*rules, DER)):
                    enc, dec = calls[rname]
                    c_value = f"v{case}_{rule if apart else rules[0]}"
                    wrappers.append(
                        f"static int e{case}_{rname}(uint8_t *o, size_t c, size_t *n) "
                        f"{{ return {prefix}{enc}{cname}(&{c_value}, o, c, n); }}\n"
                        f"static int d{case}_{rname}(const uint8_t *i, size_t l, uint8_t *o, "
                        f"size_t c, size_t *n) {{ {prefix}{cname} v; {prefix}arena a; int s; "
                        f"memset(&v, 0, sizeof v); a.base = arena_mem; a.cap = sizeof arena_mem; "
                        f"a.used = 0; s = {prefix}{dec}{cname}(i, l, &v, &a); "
                        f"return s ? s : {prefix}{enc}{cname}(&v, o, c, n); }}\n"
                    )
        decls.append(writer.decls)
    includes = "".join(f'#include "{h}"\n' for h in files if h.endswith(".h"))
    table = ",\n".join(
        "{" + ", ".join(f"e{i}_{r}, d{i}_{r}" for r in names) + "}" for i in range(len(cases))
    )
    driver = (
        "#include <stdio.h>\n#include <string.h>\n#include <stdint.h>\n" + includes
        + "static _Alignas(64) uint8_t arena_mem[1 << 20];\n"
        + "".join("".join(d) for d in decls) + "".join(wrappers)
        + "typedef int (*enc_f)(uint8_t *, size_t, size_t *);\n"
        + "typedef int (*dec_f)(const uint8_t *, size_t, uint8_t *, size_t, size_t *);\n"
        + f"static const struct {{ {' '.join(f'enc_f e_{r}; dec_f d_{r};' for r in names)} }} CASES[] = {{\n{table}\n}};\n"
        + _CGEN_MAIN.replace("@RULES@", "".join(
            f'      if (!strcmp(rule, "{r}")) {{ e = CASES[i].e_{r}; d = CASES[i].d_{r}; }}\n' for r in names
        )).replace("@N@", str(len(cases)))
    )  # fmt: skip
    lines = []
    for i in range(len(cases)):
        for r in names:
            lines.append(f"enc {r} {i}")
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in {**files, "main.c": driver}.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(body)
        binary = os.path.join(tmp, "codecs")
        sources = [os.path.join(tmp, n) for n in files if n.endswith(".c")] + [
            os.path.join(tmp, "main.c")
        ]
        runtime = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c")
        sources += [os.path.join(runtime, n) for n in sorted(links)]
        built = subprocess.run(
            [_CC, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
             "-I", tmp, "-I", runtime, *sources, "-o", binary],
            capture_output=True, text=True, timeout=900,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-3000:]
        replies = _run(binary, lines)
        failures, decode_lines, decode_expect = [], [], []
        for reply, line in zip(replies, lines):
            _, r, i = line.split()
            key, root, seed, kind, given = cases[int(i)]
            try:
                want = oracle[r](kind, given["der" if r == "ber" else r])
            except Asn1Error as exc:
                failures.append(
                    ((key, root, seed, r), f"the oracle refuses what cgen compiled: {exc}"[:200])
                )
                continue
            if reply != "OK " + want.hex():
                failures.append(((key, root, seed, r), f"{reply[:60]} != OK {want[:24].hex()}"))
                continue
            decode_lines.append(f"dec {r} {i} {want.hex() or '-'}")
            decode_expect.append(((key, root, seed, r), "OK " + want.hex()))
        # BER in: each value's DER respelled, read as the oracle reads it -- under BER to the
        # DER of what it reads, under DER (`der`) only when the oracle's strict decode reads it.
        for line, (where, _want) in list(zip(decode_lines, decode_expect)):
            _, r, i, octets = line.split()
            if r != "der":
                continue
            key, root, seed, kind, _given = cases[int(i)]
            respelled = _ber_respell(bytes.fromhex(octets), seed * 7919 + int(i))
            if respelled.hex() == octets:
                continue
            module = Module("m", (), _modules()[key].module.types)
            for rule, strictness in (("ber", Strictness.BER), ("der", Strictness.DER)):
                try:
                    read = module.decode(root, respelled, strictness=strictness)
                    want = "OK " + oracle["der"](kind, read).hex()
                except Asn1Error:
                    want = "ERR"
                decode_lines.append(f"dec {rule} {i} {respelled.hex()}")
                decode_expect.append(((key, root, seed, rule + "-respelled"), want))
        for (where, want), reply in zip(decode_expect, _run(binary, decode_lines)):
            if reply != want and not (want == "ERR" and reply.startswith("ERR")):
                failures.append((where, f"decode-reencode {reply[:60]} != {want[:60]}"))
        compared = _generated_against_interpreted(cases, dict(zip(lines, replies)), failures)
    assert not failures, failures[:6]
    assert len(cases) >= 30, len(cases)
    assert compared >= 25 * _SEEDS, compared


def test_the_codecs_cgen_compiles_round_trip_generated_values_g0():
    """The generated codecs of corpus modules 0, 6, 12, ... (`_codecs_round_trip`)."""
    _codecs_round_trip(0)


def test_the_codecs_cgen_compiles_round_trip_generated_values_g1():
    """The generated codecs of corpus modules 1, 7, 13, ... (`_codecs_round_trip`)."""
    _codecs_round_trip(1)


def test_the_codecs_cgen_compiles_round_trip_generated_values_g2():
    """The generated codecs of corpus modules 2, 8, 14, ... (`_codecs_round_trip`)."""
    _codecs_round_trip(2)


def test_the_codecs_cgen_compiles_round_trip_generated_values_g3():
    """The generated codecs of corpus modules 3, 9, 15, ... (`_codecs_round_trip`)."""
    _codecs_round_trip(3)


def test_the_codecs_cgen_compiles_round_trip_generated_values_g4():
    """The generated codecs of corpus modules 4, 10, 16, ... (`_codecs_round_trip`)."""
    _codecs_round_trip(4)


def test_the_codecs_cgen_compiles_round_trip_generated_values_g5():
    """The generated codecs of corpus modules 5, 11, 17, ... (`_codecs_round_trip`)."""
    _codecs_round_trip(5)


#: The plan emitter's C twin's rows (`bcir_emit.c`, test_c_emit's driver) for each cgen rule.
_TWIN_ROWS = {"coer": "coer", "uper": "cper-u", "aper": "cper-a", "der": "der"}


def _generated_against_interpreted(cases, generated: dict, failures: list) -> int:
    """IF-6's gate: the generated codecs and the plan interpreter, compared directly -- the
    octets `bcir_emit.c` writes from each type's compiled descriptor against the octets the
    generated codec wrote for the same value, under COER, both CANONICAL-PER variants and DER,
    for every case whose plan the C twin reads (version 5) and no census width excuses. Returns
    how many pairs were compared."""
    from bcir.asn1.emit import flatten
    from bcir.asn1.encode_plan import PLAN_VERSION
    from bcir.tests.test_c_emit import _build, _drive

    plans = {(key, name): plan for key, name, _kind, plan in _plans()[0]}
    lines, expect = [], []
    for i, (key, root, seed, _kind, given) in enumerate(cases):
        plan = plans.get((key, root))
        if plan is None or plan.plan_version != PLAN_VERSION:
            continue
        value = given["der"]  # which no rule has other octets of: such a plan has no open type
        stream = flatten(plan, value)
        lines.append("plan " + plan.serialize().hex())
        expect.append(None)
        for rule, row in _TWIN_ROWS.items():
            reply = generated.get(f"enc {rule} {i}", "")
            if not reply.startswith("OK ") or _c_twin_limit(row, value):
                continue
            lines.append(f"emit {row} {stream.hex() or '-'}")
            expect.append(((key, root, seed, rule), reply[3:]))
    with tempfile.TemporaryDirectory() as tmp:
        replies = _drive(_build(tmp), lines)
    compared = 0
    for want, reply in zip(expect, replies):
        if want is None:
            if reply != "ok":
                failures.append(("plan", reply[:80]))
            continue
        where, octets = want
        compared += 1
        if reply != "ok " + octets:
            failures.append((where, f"interpreted {reply[:60]} != generated {octets[:60]}"))
    return compared


_CGEN_MAIN = r"""
static int nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}
int main(void) {
  static char line[1 << 17], arg[1 << 16];
  static uint8_t in[1 << 15], out[1 << 16];
  while (fgets(line, sizeof line, stdin)) {
    char op[8], rule[16];
    long i = -1;
    size_t n = 0, len = 0, k;
    int st;
    enc_f e = 0;
    dec_f d = 0;
    arg[0] = 0;
    if (sscanf(line, "%7s %15s %ld %65535s", op, rule, &i, arg) < 3 || i < 0 || i >= @N@) { puts("ERR usage"); continue; }
@RULES@    if (!e) { puts("ERR rule"); continue; }
    if (!strcmp(op, "enc")) {
      st = e(out, sizeof out, &len);
    } else {
      if (!strcmp(arg, "-")) arg[0] = 0;
      for (k = 0; arg[k] && arg[k + 1]; k += 2) in[n++] = (uint8_t)(nibble(arg[k]) << 4 | nibble(arg[k + 1]));
      st = d(in, n, out, sizeof out, &len);
    }
    if (st) { printf("ERR %d\n", st); continue; }
    printf("OK ");
    for (k = 0; k < len; k++) printf("%02x", out[k]);
    puts("");
  }
  return 0;
}
"""


def _run(binary: str, lines: list[str]) -> list[str]:
    done = subprocess.run(
        [binary], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=900
    )
    assert done.returncode == 0, done.stderr[-2000:]
    replies = done.stdout.splitlines()
    assert len(replies) == len(lines), (len(replies), len(lines))
    return replies


# --- the fuzz seeds -------------------------------------------------------------------------------


def test_the_fuzz_seeds_are_deterministic_and_well_formed():
    """`tools/asn1/seeds.py` seeds the X.690 libFuzzer target from `der_seeds`: the same seeds
    on every run, each one complete DER encoding of an admitted value."""
    modules = _modules()
    first, tally = der_seeds(modules, per_type=1, limit=200)
    second, _ = der_seeds(modules, per_type=1, limit=200)
    assert first == second and len(first) == 200, tally
    for octets in first:
        require_der(decode_one(octets), schema=True)


def test_a_relative_oid_and_a_real_generate_too():
    """Constructs the corpus does not hold are generated and admitted as well (the census reads
    the corpus; the generator covers the model)."""
    kind = _type(
        "T ::= SEQUENCE { r RELATIVE-OID, f REAL, u UTCTime, d DATE, c CHOICE { a NULL, b BMPString } }"
    )
    for seed in range(30):
        value = random_value(kind, seed)
        assert violations(kind, value) == [], value
        assert isinstance(value["r"], RelativeOid) and isinstance(value["f"], (float, Decimal))
        assert same_value(kind, value, _der_decode(kind, _der_encode(kind, value)))
    assert isinstance(Choice, type)  # the CHOICE value is (alternative, value)
    assert SequenceOf


# --- what IF-3 found, each pinned on its own -------------------------------------------------------
# The differentials above found these; each is held here by a witness that does not depend on a
# seed reaching it, so a regression fails by name (tools/testing/faults/if3.json breaks each).


_SETS = """
Lib DEFINITIONS AUTOMATIC TAGS ::= BEGIN
ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Params OPTIONAL } WITH SYNTAX { IDENTIFIER &id [PARAMS &Params] }
alg-a ALG ::= { IDENTIFIER { 1 2 3 } PARAMS INTEGER }
LibSet ALG ::= { alg-a, ... }
END
"""

_USER = """
User DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS ALG, LibSet FROM Lib;
ViaExternal ALG ::= { Lib.LibSet, ... }
Inline ALG ::= { { IDENTIFIER { 1 2 9 } PARAMS BOOLEAN } | alg-local }
alg-local ALG ::= { IDENTIFIER { 1 2 8 } }
CAP ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { CAP-ID &id [TYPE &Type] }
HOLDER ::= CLASS { &id INTEGER, &cap CAP OPTIONAL } WITH SYNTAX { NUM &id [CAP &cap] }
holder HOLDER ::= { NUM 1 CAP { CAP-ID { 1 2 7 } TYPE INTEGER } }
FromObject CAP ::= { holder.&cap, ... }
A ::= SEQUENCE { id ALG.&id({ViaExternal}), p ALG.&Params({ViaExternal}{@id}) OPTIONAL }
B ::= SEQUENCE { id ALG.&id({Inline}), p ALG.&Params({Inline}{@id}) OPTIONAL }
C ::= SEQUENCE { id CAP.&id({FromObject}), t CAP.&Type({FromObject}{@id}) OPTIONAL }
D ::= SEQUENCE { id ALG.&id({ViaExternal}), v OCTET STRING (CONTAINING ALG.&Params({ViaExternal}{@id})) }
END
"""


@functools.lru_cache(maxsize=1)
def _object_sets() -> dict:
    from bcir.frontends.asn1.lower import lower_modules
    from bcir.frontends.asn1.parser import parse_module

    lib = lower_modules({"Lib": parse_module(_SETS, "lib.asn1")})["Lib"]
    return lower_modules({"User": parse_module(_USER, "user.asn1")}, {"Lib": lib})[
        "User"
    ].module.types


def _open(kind, component: str):
    for comp in kind.components:
        if comp.name == component:
            inner = comp.type.resolved() if isinstance(comp.type, Reference) else comp.type
            return inner.contains if getattr(inner, "contains", None) is not None else inner
    raise AssertionError(component)


def test_an_external_object_set_reference_keeps_its_rows_and_its_marker():
    """X.680 §14.6: `{ Lib.LibSet, ... }` splices the referenced set in (X.681 §12.5). The parser
    failed on the dot and the fallback recorded the set with no element and no marker: RFC
    5911's `DigestAlgorithmSet` lowered as an empty, INEXTENSIBLE set."""
    opened = _open(_object_sets()["A"], "p")
    assert opened.table.extensible
    assert [row["&id"] for row in opened.table.rows] == [(1, 2, 3)]


def test_a_set_of_an_imported_class_is_read_in_that_classs_syntax():
    """A set written in an imported class's DefinedSyntax is re-read where the class is visible,
    as one object already was; RFC 5912's `HashAlgorithms` lowered as an empty set."""
    opened = _open(_object_sets()["B"], "p")
    assert sorted(row["&id"] for row in opened.table.rows) == [(1, 2, 8), (1, 2, 9)]


def test_an_object_field_of_an_object_is_an_element_of_a_set():
    """X.681 §15: `holder.&cap` contributes the object the field holds -- RFC 5911's every
    `SMimeCaps` set; the module was compiled only while the set was silently empty."""
    opened = _open(_object_sets()["C"], "t")
    assert [row["&id"] for row in opened.table.rows] == [(1, 2, 7)] and opened.table.extensible


def test_an_open_type_behind_containing_is_bound_to_its_sibling():
    """X.682 §11 over §10: `OCTET STRING (CONTAINING ALG.&Params({Set}{@id}))` names the
    sibling's column; unbound, every row matched at once and nothing resolved (the X.509
    extension's `extnValue`). JER then encodes the contents AS the contained value, which
    needs the siblings to reach the CONTAINING path."""
    kind = _object_sets()["D"]
    assert _open(kind, "v").governing_fields == ("&id",)
    value = {"id": Oid((1, 2, 3)), "v": encode_tlv(Primitive(Universal.INTEGER).encode(5))}
    assert violations(kind, value) == []
    assert jer.encode_jer(kind, value) == b'{"id":"1.2.3","v":{"containing":5}}'
    assert jer.decode_jer(b'{"id":"1.2.3","v":{"containing":5}}', kind)["v"] == value["v"]


def test_time_types_round_trip_and_a_second_spelling_is_refused():
    """The typed BER/DER rail carries UTCTime, GeneralizedTime and X.680 §38's fixed-settings
    types, which it refused outright; DER's time check matched with `$`, which also matches
    before a trailing newline, so `991231235959Z\\n` was accepted as DER."""
    kind = _type(
        "T ::= SEQUENCE { u UTCTime, g GeneralizedTime, d DATE, t TIME-OF-DAY, dt DATE-TIME }"
    )
    value = {
        "u": "991231235959Z",
        "g": "20240229120000.5Z",
        "d": "2024-02-29",
        "t": "23:59:59",
        "dt": "2024-02-29T23:59:59",
    }
    assert _der_decode(kind, _der_encode(kind, value)) == value
    utc = Primitive(Universal.UTC_TIME, "UTCTime")
    for bad in (b"\x17\x0e991231235959Z\n", b"\x17\x0d\xd9\xa1" + b"91231235959Z"[:11]):
        try:
            _der_decode(utc, bad)
        except Asn1Error:
            continue
        raise AssertionError(f"{bad!r} was accepted as DER")
    for universal, text in (
        (Universal.UTC_TIME, "991231235959Z"),
        (Universal.GENERALIZED_TIME, "20240229120000.5Z"),
        (Universal.DATE, "2024-02-29"),
        (Universal.TIME_OF_DAY, "23:59:59"),
        (Universal.DATE_TIME, "2024-02-29T23:59:59"),
        (Universal.DURATION, "P1Y2M"),
    ):
        kind = Primitive(universal, "T")
        assert _der_decode(kind, _der_encode(kind, text)) == text
        for bad in (text + "\n", text + " ", text + "Z", " " + text):
            try:
                kind.encode(bad)
            except Asn1Error:
                continue
            raise AssertionError(f"{bad!r} was encoded as a {universal!r}")
    try:
        utc.encode("١" * 12 + "Z")
    except Asn1Error:
        pass
    else:
        raise AssertionError("Arabic-Indic digits were encoded as a UTCTime")


def test_every_decoder_gives_back_an_oid_and_every_encoder_takes_back_its_decoders_value():
    """An OBJECT IDENTIFIER is an `Oid` on every rule (PER, XER and JER gave a plain tuple, which
    the DER encoder reads as a SEQUENCE), and a decoder's `.resolved` enrichment is taken back by
    every encoder: DER, PER and OER refused it, and compared a DEFAULT with it present."""
    kind = _object_sets()["A"]
    value = {"id": Oid((1, 2, 3)), "p": encode_tlv(Primitive(Universal.INTEGER).encode(7))}
    for rule, (encode, decode) in RULES.items():
        back = decode(kind, encode(kind, value))
        assert type(back["id"]) is Oid, rule
        assert back.get("p.resolved") == 7 or rule in ("UPER", "APER", "COER", "BOER"), rule
        for other, (encode_again, _) in RULES.items():
            assert encode_again(kind, back) == encode_again(kind, value), (rule, other)


def test_a_default_is_omitted_whatever_a_decoder_enriched_it_with():
    """X.690 §11.5: a component equal to its DEFAULT is omitted, also when the value came from a
    decoder that put `.resolved` beside an open type inside it (`holds_default`)."""
    from bcir.asn1.schema import holds_default

    algo = Sequence(
        (
            Component("id", Primitive(Universal.INTEGER)),
            Component("p", OpenType("OPEN"), optional=True),
        ),
        "Algo",
    )
    comp = Component("a", algo, default={"id": 1, "p": b"\x05\x00"})
    assert holds_default(comp, {"id": 1, "p": b"\x05\x00", "p.resolved": NULL})
    assert not holds_default(comp, {"id": 2, "p": b"\x05\x00", "p.resolved": NULL})
    assert not holds_default(comp, {"id": 1, "p": b"\x05\x00", "q.resolved": NULL})
    flag = Component("f", Primitive(Universal.BOOLEAN), default=True)
    assert not holds_default(flag, 1)  # a BOOLEAN default is never an INTEGER's


def test_jer_carries_the_der_octets_of_a_teletex_string_as_text():
    """X.697 §38.2: the hex of X.690 §8.23.5's octets -- DER's Latin-1 for a TeletexString, not
    UTF-8 -- decoded back to the str every other rule gives."""
    kind = Primitive(Universal.TELETEX_STRING, "TeletexString")
    assert jer.encode_jer(kind, "été") == b'"E974E9"'
    assert jer.decode_jer(b'"E974E9"', kind) == "été"


def test_cgen_names_a_primitive_roots_codec_for_its_struct():
    """A primitive root had no C type to name its entry points after, and a fixed-size OCTET
    STRING root called a helper nothing wrote: both generated C that does not compile, and the
    generator reported success. A primitive root's codec takes its one-member struct, and a NULL's
    one with a member that says nothing (`CModel.root_type`)."""
    from bcir.asn1.cgen import COER, generate

    for text in ("T ::= INTEGER (0..7)", "T ::= OCTET STRING (SIZE (16))", "T ::= NULL"):
        out = generate({"T": _type(text)}, ["T"], prefix="t_", rules=[COER])
        assert "int t_coer_encode_T(const t_T *v," in out.header, text
        assert "struct t_T {" in out.header + out.source, text


def test_the_c_twin_refuses_what_it_cannot_hold_and_writes_an_unsigned_top_bit():
    """`bcir_emit.c`: the first subidentifier `40 * first + second` wrapped at 32 bits
    (2.4294967295 came out as `06 01 4f`); a first arc past 2 and a second past 39 under 0 or 1
    were packed into another identifier; and COER's unsigned form refused 128, 32768 and 2^55 in
    `INTEGER (0..MAX)` as negative."""
    if _CC is None:
        return
    import struct

    from bcir.asn1.emit import EmitRules, emit, flatten
    from bcir.asn1.encode_plan import compile_encode_plan
    from bcir.tests.test_c_emit import _build, _drive

    oid = Sequence((Component("o", Primitive(Universal.OBJECT_IDENTIFIER)),), "O")
    oid_plan = compile_encode_plan(oid, module="m", type_name="O")
    unsigned = Sequence(
        (Component("v", Primitive(Universal.INTEGER, constraint=C.ValueRange(0, None))),), "U"
    )
    unsigned_plan = compile_encode_plan(unsigned, module="m", type_name="U")

    def dotted(arcs) -> str:
        text = ".".join(map(str, arcs)).encode()
        return (struct.pack(">I", len(text)) + text).hex()

    refused = [(2, 4294967295), (2, 4294967216), (3, 1), (0, 50), (1, 40)]
    held = [(2, 4294967215), (1, 39, 4294967295)]
    numbers = [0, 127, 128, 255, 256, 32768, 1 << 55, (1 << 64) - 1]
    lines = ["plan " + oid_plan.serialize().hex()]
    lines += [f"emit der {dotted(arcs)}" for arcs in refused + held]
    lines += ["plan " + unsigned_plan.serialize().hex()]
    lines += [f"emit coer {flatten(unsigned_plan, {'v': n}).hex()}" for n in numbers]
    with tempfile.TemporaryDirectory() as tmp:
        replies = _drive(_build(tmp), lines)
    replies = [r for r in replies if r != "ok"]
    for arcs, reply in zip(refused, replies):
        assert reply.startswith("err 9"), (arcs, reply)
    for arcs, reply in zip(held, replies[len(refused) :]):
        assert (
            reply == "ok " + emit(oid_plan, bytes.fromhex(dotted(arcs)), rules=EmitRules.DER).hex()
        ), arcs
    for n, reply in zip(numbers, replies[len(refused) + len(held) :]):
        assert (
            reply
            == "ok "
            + emit(unsigned_plan, flatten(unsigned_plan, {"v": n}), rules=EmitRules.COER).hex()
        ), n
