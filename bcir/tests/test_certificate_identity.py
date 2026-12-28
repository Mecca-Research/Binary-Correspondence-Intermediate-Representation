"""A certificate must name the schema and the value, not the run that produced it.

Two defects in `select_certified`, found by asking what `sha256(repr(x))` actually hashes.
Both are the same mistake: `repr` is a *debugging* rendering, and it was being used as a
content address. Neither is a decoding bug — every certificate involved was internally
consistent — and that is exactly why they survived a green suite.

  * **`schema_digest` depended on a heap address.** `Component.default`'s sentinel was a bare
    `object()`, so every component that declares no DEFAULT reprs as
    `<object object at 0x7f...>`. Every SEQUENCE and every CHOICE therefore carried an
    address into `repr(kind)`. The sentinel is a module-level singleton, so the digest was
    stable *within* a process — which is why nothing caught it — and different on every run.
    Three runs of the same program over the same schema produced three certificates.

  * **`value_digest` depended on dict insertion order.** A SEQUENCE value is a mapping from
    component name to value, and a Python dict's `repr` follows insertion order. So
    `{"a": 1, "b": 2}` and `{"b": 2, "a": 1}` — equal as Python values, and encoding to the
    byte-identical `3006800101810102` — produced two different digests, and two certificates
    for one value.

The value fix is not "sort the dict": it is to digest the **canonical octets**, which is what
BCIR digests everywhere else and is canonical by construction.

A third, found later by asking which types have one `repr`:

  * **`schema_digest` did not tell some schemas apart.** `repr` names the type that a reference
    leads to and does not show it, and says nothing of the names of numbers and bits, so a
    certificate for `n T` held for `n T (WITH COMPONENTS {..., n ABSENT})` too. It is that of the
    type's identity now (`bcir.asn1.identity`), which is one exactly where the types are.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import os
import pickle
import random
import re
import subprocess
import sys

from bcir.asn1 import identity
from bcir.asn1.certified import Objective, build_table, select_certified
from bcir.asn1.constraints import PermittedAlphabet, SingleValue, Size, ValueRange
from bcir.asn1.identity import schema_identity
from bcir.asn1.jer import JerInstructions
from bcir.asn1.realization import schema_digest
from bcir.asn1.schema import (
    Choice,
    Component,
    Primitive,
    Sequence,
    SequenceOf,
    SetOf,
    made_of,
    one_type,
    subtype,
    under_tags,
)
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tlv import encode_tlv
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import (
    Asn1SemanticError,
    Asn1SyntaxError,
    compile_module,
    lower_modules,
    parse_module,
)
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_order_gen as og
from bcir.tests import asn1_x680_rules, asn1_x681_rules, asn1_x682_rules, asn1_x683_rules
from bcir.tests import asn1_x697_notation as notation

_MANY = 8 if os.environ.get("BCIR_THOROUGH") == "1" else 1

_INT = Primitive(Universal.INTEGER, "INTEGER")
_ADDRESS = re.compile(r"0x[0-9a-f]{6,}")


def _certificate(kind, value):
    table = build_table(kind, value, target="host", cal_gen=1)
    return select_certified(kind, value, table, objective=Objective.WIRE_SIZE)


# --- schema identity -------------------------------------------------------------------


def test_no_schema_carries_a_heap_address_into_its_repr() -> None:
    """The property, over the shapes a real schema is built from.

    Asserted on `repr` rather than only on the digest because the digest is merely the
    first consumer; anything else that renders a schema for comparison, caching or a log
    inherits the same defect the moment it exists.
    """
    text = Primitive(Universal.UTF8_STRING, "UTF8String")
    shapes = {
        "Primitive": _INT,
        "SEQUENCE": Sequence((Component("a", _INT),), name="S"),
        "SEQUENCE with OPTIONAL": Sequence((Component("a", _INT, optional=True),), name="S"),
        "SEQUENCE with DEFAULT": Sequence((Component("a", _INT, default=1),), name="S"),
        "CHOICE": Choice((Component("a", _INT), Component("b", text, tag=1)), name="C"),
        "SEQUENCE OF": SequenceOf(_INT),
        "SET OF": SetOf(_INT),
        "nested": Sequence(
            (
                Component("inner", Sequence((Component("a", _INT),), name="I")),
                Component("b", text, tag=1, optional=True),
            ),
            name="N",
        ),
        "recursive": compile_module(
            "M DEFINITIONS ::= BEGIN Node ::= SEQUENCE { value INTEGER, next Node OPTIONAL } END"
        ).types["Node"],
    }
    for label, kind in shapes.items():
        found = _ADDRESS.findall(repr(kind))
        assert not found, f"{label}: repr carries {found}"


def test_the_schema_digest_is_reproducible_across_processes() -> None:
    """The failure as it would really be met: the same schema, two runs, two certificates.

    Run in subprocesses on purpose. Within one process the sentinel is a singleton, so its
    address never moves and an in-process test passes against the defect — which is exactly
    what happened.
    """
    script = (
        "from bcir.asn1.identity import schema_identity;"
        "from bcir.frontends.asn1 import compile_module;"
        "k = compile_module('M DEFINITIONS ::= BEGIN "
        "Node ::= SEQUENCE { value INTEGER, next Node OPTIONAL } END').types['Node'];"
        "print(schema_identity(k))"
    )
    digests = set()
    for _ in range(3):
        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stderr
        digests.add(done.stdout.strip())
    assert len(digests) == 1, f"three runs produced {len(digests)} distinct digests: {digests}"


def test_two_certificates_for_the_same_schema_agree() -> None:
    """Through the real entry point, with both schema objects alive at once."""
    src = "M DEFINITIONS ::= BEGIN S ::= SEQUENCE { a INTEGER, b UTF8String OPTIONAL } END"
    first = compile_module(src).types["S"]
    second = compile_module(src).types["S"]
    value = {"a": 1, "b": "x"}
    assert _certificate(first, value).schema_digest == _certificate(second, value).schema_digest


_K = "K ::= CLASS { &n INTEGER }\no K ::= {&n 5}\nS K ::= {{&n 1} | o}\n"

_OF_ROWS = (
    "K ::= CLASS { &n INTEGER, &A, &B }\n"
    "A ::= SEQUENCE { n K.&n ({S}), a K.&A ({S}{@n}) OPTIONAL, b K.&B ({S}{@n}) OPTIONAL }"
)

_LEADS_BACK = "B ::= SEQUENCE { b BOOLEAN, c BOOLEAN, r SEQUENCE OF a A }"

#: Definitions of a type A that are of two types, with a value of both.
_TWO = (
    ("A ::= INTEGER", "A ::= INTEGER { x(5) }", 5),
    ("A ::= BIT STRING { a(5) }", "A ::= BIT STRING { a(0), b(5) }", BitString(b"\4", 2)),
    (
        "A ::= SEQUENCE { i INTEGER, n A OPTIONAL }",
        "A ::= SEQUENCE { i INTEGER, n A (WITH COMPONENTS {..., n ABSENT}) OPTIONAL }",
        {"i": 1},
    ),
    (
        "A ::= [JER: ARRAY] SEQUENCE { i INTEGER, n A OPTIONAL }",
        "A ::= [JER: ARRAY] SEQUENCE { i INTEGER, n [JER: NOT ARRAY] A OPTIONAL }",
        {"i": 1},
    ),
    (
        "A ::= SEQUENCE { b BOOLEAN }",
        'A ::= SEQUENCE { b [JER: NAME AS "c"] BOOLEAN }',
        {"b": True},
    ),
    ("A ::= SEQUENCE OF B\nB ::= INTEGER", "A ::= SEQUENCE OF C\nC ::= INTEGER", [1]),
    ("A ::= SEQUENCE { i INTEGER }", "A ::= SEQUENCE { i INTEGER, ... }", {"i": 1}),
    ("A ::= SEQUENCE { i [0] INTEGER }", "A ::= SEQUENCE { i [1] INTEGER }", {"i": 1}),
    ("A ::= SEQUENCE { i INTEGER DEFAULT 5 }", "A ::= SEQUENCE { i INTEGER DEFAULT 6 }", {"i": 1}),
    (_K + "A ::= INTEGER (0..5)", _K + "A ::= INTEGER (S.&n)", 5),
    (
        "A ::= SEQUENCE { a [0] T, b [1] T OPTIONAL }\nT ::= INTEGER",
        "A ::= SEQUENCE { a [0] T, b [2] T OPTIONAL }\nT ::= INTEGER",
        {"a": 1},
    ),
    # a circle by way of the one cell of a row or of the other
    (
        "S K ::= {{&n 1, &A NULL, &B SET OF A}}\n" + _OF_ROWS,
        "S K ::= {{&n 1, &A SET OF A, &B NULL}}\n" + _OF_ROWS,
        {"n": 1},
    ),
    # circles of the same things, which the text comes to in the same order
    (
        "A ::= SEQUENCE { p SEQUENCE OF a A, q SEQUENCE OF a B }\n" + _LEADS_BACK,
        "A ::= SEQUENCE { p SEQUENCE OF a B, q SEQUENCE OF a A }\n" + _LEADS_BACK,
        {"p": [], "q": []},
    ),
)

#: Definitions of a type A that are of one.
_ONE = (
    ("A ::= INTEGER", "B ::= INTEGER\nA ::= B"),
    ("A ::= INTEGER (0..5)", "five INTEGER ::= 5\nB ::= INTEGER (0..five)\nA ::= B"),
    ("A ::= [5] EXPLICIT INTEGER", "A ::= [5] IMPLICIT B\nB ::= [6] EXPLICIT INTEGER"),
    ("A ::= SEQUENCE { a A OPTIONAL }", "A ::= SEQUENCE { a B OPTIONAL }\nB ::= A"),
    ("A ::= SEQUENCE OF a INTEGER", "A ::= SEQUENCE OF a B\nB ::= INTEGER"),
    (
        "A ::= SEQUENCE { a A OPTIONAL }",
        "A ::= SEQUENCE { a SEQUENCE { a SEQUENCE { a A OPTIONAL } OPTIONAL } OPTIONAL }",
    ),
    (
        "A ::= SEQUENCE { a A OPTIONAL, b B }\nB ::= SET OF A",
        "A ::= SEQUENCE { a C OPTIONAL, b SET OF A }\nC ::= SEQUENCE { a A OPTIONAL, b SET OF A }",
    ),
    ("A ::= SEQUENCE { b [JER: NOT NAME] BOOLEAN }", "A ::= SEQUENCE { b BOOLEAN }"),
    ('T ::= [JER: NAME AS "x"] INTEGER\nA ::= SEQUENCE { a T }', "A ::= SEQUENCE { a INTEGER }"),
    (
        'A ::= SEQUENCE { b [JER: NAME AS "c"] [JER: ARRAY] SEQUENCE { a INTEGER } }',
        'A ::= SEQUENCE { b [JER: ARRAY] [JER: NAME AS "c"] SEQUENCE { a INTEGER } }',
    ),
    (
        _K + "A ::= SEQUENCE { a INTEGER (S.&n), b A OPTIONAL }",
        _K + "R K ::= {{&n 1} | {&n 5}}\nA ::= SEQUENCE { a INTEGER (R.&n), b A OPTIONAL }",
    ),
)


def _a(body: str):
    text = asn1_x680_rules.module(body, "AUTOMATIC TAGS")
    return compile_module(text, "identity").types["A"]


def test_a_certificate_for_one_type_is_none_for_another() -> None:
    """The first four pairs have one `repr` each. The digest of a generated codec has the names of its roots too, which are
    names in the C."""
    for one, other, value in _TWO:
        first, second = _a(one), _a(other)
        assert _certificate(first, value).schema_digest == schema_identity(first), one
        assert _certificate(second, value).schema_digest != schema_identity(first), (one, other)
        types = {"A": first, "B": second, "C": first}
        assert len({schema_digest(types, [name]) for name in types}) == 3, one
        assert schema_digest(types, ["A"]) != schema_digest({"A": second}, ["A"]), one


def test_one_type_has_one_identity_however_it_is_written() -> None:
    """By another name, in the text of another module, as a copy, and with a circle entered at another place or gone round
    more than once before the text comes back to it."""
    for one, other in _ONE:
        assert schema_identity(_a(one)) == schema_identity(_a(other)), (one, other)
    for body in (*(one for one, _other in _ONE), *(one for one, _other, _value in _TWO)):
        kind = _a(body)
        before = schema_identity(kind)
        for made in (copy.copy(kind), copy.deepcopy(kind), pickle.loads(pickle.dumps(kind))):
            assert schema_identity(made) == before, body
    whole = _a("A ::= INTEGER")
    told = schema_identity(whole)
    assert schema_identity(subtype(whole, ValueRange(0, 5))) == schema_identity(_a(_ONE[1][0]))
    assert schema_identity(whole) == told


def test_no_order_of_a_modules_lines_changes_an_identity() -> None:
    """Nor the order in which modules are read that take types of one another."""
    from bcir.tests.test_asn1_order import CIRCLES

    bodies = [body.split("\n") for body, made in CIRCLES if isinstance(made, int)]
    bodies += [list(gen.lines.values()) for gen in og.link_modules(40 * _MANY, seed=836)]
    told = 0
    for at, body in enumerate(bodies):
        said = {}
        for lines in lf.orders(body, 6, random.Random(at)):
            try:
                types = compile_module(og.wrapped("\n".join(lines)), "order").types
            except Asn1SemanticError:
                break  # and in every order: `test_asn1_order`
            told += len(types)
            for name, kind in types.items():
                assert said.setdefault(name, schema_identity(kind)) == schema_identity(kind), (
                    lines,
                    name,
                )
    assert told > 400, told
    texts = {
        "L": "L DEFINITIONS ::= BEGIN\nIMPORTS A FROM M;\nB ::= SEQUENCE OF A\nEND",
        "M": "M DEFINITIONS ::= BEGIN\nIMPORTS B FROM L;\nA ::= CHOICE { b B, n NULL }\nEND",
    }
    said = set()
    for order in itertools.permutations(texts):
        made = lower_modules({name: parse_module(texts[name], name) for name in order})
        said.add((schema_identity(made["L"].types["B"]), schema_identity(made["M"].types["A"])))
    assert len(said) == 1


def _rule_types():
    """The types of the modules that the front end's rules are tested with, and of those with encoding instructions."""
    for rules in (asn1_x680_rules, asn1_x681_rules, asn1_x682_rules, asn1_x683_rules):
        for at, (_what, text) in enumerate(rules.modules()):
            if at % (8 // _MANY) == 0:
                try:
                    yield from compile_module(text, "rule").types.values()
                except (Asn1SyntaxError, Asn1SemanticError):
                    pass
    for row in (*notation.SAID, *notation.TOGETHER):
        made = lower_modules({name: parse_module(text, name) for name, text in row.texts})
        for module in made.values():
            yield from module.types.values()


def test_an_identity_is_one_exactly_where_the_types_are() -> None:
    """`one_type`, which tells it of two types, besides their encoding instructions, which `JerInstructions.same` tells."""
    instructions, alike = JerInstructions(), {}

    def same(one, other) -> bool:
        return one_type(one, other) and instructions.same(one, other)

    for kind in _rule_types():
        first = alike.setdefault(schema_identity(kind), kind)
        assert same(kind, first), (kind, first)
    apart: dict = {}
    for kind in alike.values():
        tags, body = under_tags(kind)
        apart.setdefault((type(body), tags, len(made_of(body)[1])), []).append(kind)
    asked = 0
    for kinds in apart.values():
        for one, other in itertools.combinations(kinds, 2):
            assert not same(one, other), (one, other)
            asked += 1
    assert asked > 1000, asked


def _by_rounds(own: dict, on: dict) -> dict:
    """The sorts that `identity._sorted` finds, by asking each thing again until no sort is split."""
    sort, many = dict(own), 0
    while len(set(sort.values())) > many:
        many = len(set(sort.values()))
        sort = {number: hash((sort[number], *(sort[part] for part in on[number]))) for number in on}
    return sort


def test_the_sorts_of_a_circle_are_those_that_no_round_splits() -> None:
    """Over random graphs, half of them with a copy of each thing that leads now to a thing and now to its copy. The work is
    in proportion to what there is: a circle of eight times as many things takes some eight times as long."""
    from bcir.tests.test_asn1_expansion import _work

    rng = random.Random(837)
    for _ in range(400 * _MANY):
        count, texts = rng.choice((1, 2, 5, 13, 40)), rng.randrange(1, 4)
        many = [rng.randrange(1, 4) for _ in range(texts)]
        text = [rng.randrange(texts) for _ in range(count)]
        on = {k: [rng.randrange(count) for _ in range(many[text[k]])] for k in range(count)}
        if rng.random() < 0.5:
            copies = {k + count: [p + count * (rng.random() < 0.7) for p in on[k]] for k in on}
            on, text = {**on, **copies}, text * 2
        own = {k: f"text {text[k]}" for k in on}
        found, wanted = identity._sorted(own, on), _by_rounds(own, on)
        pairs = {(found[k], wanted[k]) for k in on}
        assert len(pairs) == len(set(found.values())) == len(set(wanted.values())), (own, on)
    work = []
    for count in (200, 1600):
        own = {k: "a" if k else "the first" for k in range(count)}
        on = {k: [(k + 1) % count] for k in range(count)}
        work.append(_work(lambda own=own, on=on: identity._sorted(own, on)))
    assert work[1] < 12 * work[0], work


def test_an_identity_shows_no_host() -> None:
    """The text that is digested has no address in it and no character that a version of Python shows in a way of its own;
    and what it would not know how to show is refused."""
    text = Primitive(Universal.UTF8_STRING, "UTF8String")
    values = ("\u0378", "\U0001f6d8", "\ud800", "\u00e9", "'", "\n", "")
    kinds = [subtype(text, SingleValue(value)) for value in values]
    kinds += [subtype(text, PermittedAlphabet(SingleValue(value))) for value in values[:3]]
    kinds += [subtype(text, Size(ValueRange(0, 1 << 20000))), _a(_TWO[2][0]), _a(_TWO[8][0])]
    for kind in kinds:
        shown = "".join(identity._graph(kind)[0])
        assert shown.isascii() and not _ADDRESS.findall(shown.replace(hex(1 << 20000), "")), shown
    assert len({schema_identity(kind) for kind in kinds}) == len(kinds)
    try:
        schema_identity(Sequence((Component("a", _INT, default=object()),), name="S"))
    except Asn1Error as refusal:
        assert "no text to know it by" in str(refusal)
    else:
        raise AssertionError("an object of no known kind got a text")


# --- value identity --------------------------------------------------------------------


def test_the_value_digest_follows_the_octets_not_the_dict_order() -> None:
    """Equal values, byte-identical encodings, one digest.

    The encoding equality is asserted first because it is what makes the digest inequality
    a defect rather than a preference: there is no sense in which these are two values.
    """
    kind = Sequence((Component("a", _INT, tag=0), Component("b", _INT, tag=1)), name="S")
    forward, reverse = {"a": 1, "b": 2}, {"b": 2, "a": 1}
    assert forward == reverse
    assert encode_tlv(kind.encode(forward)) == encode_tlv(kind.encode(reverse))

    one, two = _certificate(kind, forward), _certificate(kind, reverse)
    assert one.value_digest == two.value_digest
    assert one.schema_digest == two.schema_digest

    # And it is the canonical octets, so an independent computation reproduces it.
    assert one.value_digest == hashlib.sha256(encode_tlv(kind.encode(forward))).hexdigest()


def test_distinct_values_keep_distinct_digests() -> None:
    """The direction that matters for a digest: no collisions across values or shapes."""
    kind = Sequence((Component("a", _INT, tag=0), Component("b", _INT, tag=1)), name="S")
    values = [{"a": 1, "b": 2}, {"a": 2, "b": 1}, {"a": 0, "b": 0}, {"a": 1, "b": 3}]
    digests = {_certificate(kind, v).value_digest for v in values}
    assert len(digests) == len(values), "two distinct values share a digest"

    # Across types too: the same Python object under two schemas is two abstract values.
    enumerated = Primitive(Universal.ENUMERATED, "ENUMERATED", enumeration=(("a", 0), ("b", 1)))
    assert _certificate(_INT, 1).value_digest != _certificate(enumerated, 1).value_digest


def test_a_value_nothing_can_encode_still_gets_a_certificate() -> None:
    """The no-winner certificate has to remain issuable, and its digest must not collide.

    A certificate recording "no candidate could carry this" is a real answer, so the digest
    has to be computable when there are no canonical octets to digest. It is domain-separated
    from the encodable case rather than falling back to `repr`.
    """
    table = build_table(_INT, 5, target="host", cal_gen=1)
    certificate = select_certified(_INT, object(), table, objective=Objective.WIRE_SIZE)
    assert certificate.selected is None
    assert certificate.value_digest
    assert certificate.value_digest != _certificate(_INT, 5).value_digest
