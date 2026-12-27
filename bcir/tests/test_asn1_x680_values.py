"""X.680 (02/2021) 51 of values: `asn1_x680_values` says what the clauses do of each, and the checker says it too, the
generator makes no other value, and every rule carries them.

No encoding shows what an inner type constraint, a type constraint or a single value of a type with parts says (X.691
10.3.18, 10.3.22; X.696 8.2), so that a type with one has the octets of the type without it. The checker and the
generator are where they count."""

from __future__ import annotations

import functools
import random
import re

from bcir.asn1 import admit
from bcir.asn1.admit import canonical, violations
from bcir.asn1.cgen import APER, COER, UPER, generate
from bcir.asn1.cgen_der import DER
from bcir.asn1.codec import NULL
from bcir.asn1.constraints import (
    PermittedAlphabet,
    SingleValue,
    Size,
    TypeReference,
    ValueRange,
    WithComponents,
    _marked,
)
from bcir.asn1.generate import DEFAULT_BUDGET, GenerationRefused, _Gen, random_value
from bcir.asn1.jer import Array, JerInstructions, encode_jer
from bcir.asn1.schema import (
    Asn1Type,
    Component,
    Contained,
    OpenType,
    Primitive,
    Sequence,
    SequenceOf,
    as_contained,
    resolve,
    subtype,
)
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tool import RULE_NAMES, carrier, decode, encode
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_x680_values as x680

#: Every rule that has an encoder (BER has none here: DER's octets are its own).
RULES = tuple(rule for rule in RULE_NAMES if rule != "ber")
_UNKNOWN = "this checker does not evaluate"


@functools.cache
def _type(text: str, name: str):
    return compile_module(text, "x680").module.types[name]


def _verdict(kind, value, rule=carrier("der")) -> bool | None:
    """What the checker says of `value`: None where all it says is that it cannot tell."""
    found = violations(kind, value, rule)
    return None if found and all(_UNKNOWN in said for said in found) else not found


def test_each_value_has_the_verdict_of_its_clause():
    count = {True: 0, False: 0, None: 0}
    for label, text, name, values in x680.verdicts():
        kind = _type(text, name)
        for value, verdict in values:
            assert _verdict(kind, value) is verdict, (label, value, violations(kind, value))
            count[verdict] += 1
    assert min(count.values()) > 4, count


def test_the_text_of_a_constraint_has_its_values_as_x680_writes_them():
    """A refusal quotes a constraint, and an inventory holds one, as notation: read again, it is that constraint."""
    read = 0
    for what, text, values in x680.written():
        types = compile_module(text, "written").module.types
        for at, value in enumerate(values):
            held = resolve(types[f"T{at}"]).constraint
            assert repr(held) == repr(SingleValue(value)), (what, value, held)
            read += 1
    assert read > 50, read


def test_a_value_has_one_verdict_by_whichever_way_its_type_is_named():
    """By a reference, under tags, as a component, an alternative or an element, as an actual parameter, and
    by a contained subtype, which has the values that the two types share (51.3)."""
    ways = "\n".join(
        (
            "W0 ::= {0}",
            "W1 ::= [5] EXPLICIT {0}",
            "W2 ::= SEQUENCE {{ w {0} }}",
            "W3 ::= CHOICE {{ w {0}, x NULL }}",
            "W4 ::= SEQUENCE OF W0",
            "P {{Dummy}} ::= SET {{ w Dummy }}",
            "W5 ::= P {{{0}}}",
            "W6 ::= {0} (CONSTRAINED BY {{}})",
            "W7 ::= {0} ({0})",
            "W8 ::= {0} ({0} ^ {0} | {0} EXCEPT {0}, ..., {0})",
        )
    )
    inside = (
        lambda v: v,
        lambda v: v,
        lambda v: {"w": v},
        lambda v: ("w", v),
        lambda v: [v],
        lambda v: {"w": v},
        lambda v: v,
        lambda v: v,
        lambda v: v,
    )
    for label, text, name, values in x680.verdicts():
        text = text.removesuffix("END") + ways.format(name) + "\nEND"
        # An open type takes a type as its constraint, which says what is in it and not what it is; and of
        # a type that is extensible a contained subtype has the values of the root (52.4).
        of = resolve(_type(text, name))
        apart = isinstance(of, OpenType) or _marked(of.constraint)
        for at, given in enumerate(inside[:7] if apart else inside):
            kind = _type(text, f"W{at}")
            for value, verdict in values:
                got = _verdict(kind, given(value))
                assert got is verdict, (label, at, value, violations(kind, given(value)))


def test_a_generated_value_is_one_the_checker_admits():
    """A value that turns on an element nobody evaluates is refused, and no value is given for one."""
    refused = set()
    for label, text, name, values in x680.verdicts():
        kind = _type(text, name)
        for seed in range(25):
            try:
                value = random_value(kind, seed)
            except GenerationRefused as why:
                assert all(verdict is not True for _, verdict in values), (label, str(why))
                refused.add((label, any(verdict is None for _, verdict in values)))
                continue
            assert not violations(kind, value), (label, seed, value, violations(kind, value))
    assert {unread for _, unread in refused} == {True, False}, refused
    assert all("51.9" in label for label, unread in refused if unread), refused


def test_a_type_that_no_notation_gives_is_told_what_is_wrong_with_it():
    """Types made by hand: with a constraint whose names nothing looked up, one for another type, a string with a SIZE
    beside what it contains, which X.682 11.3 refuses to write, and a type of a class that nothing knows."""
    number = Primitive(Universal.INTEGER, "N")
    unread = "no admission rule for the constraint TypeReference"
    holds = Primitive(Universal.OCTET_STRING, "O", Size(ValueRange(0, 3)), contains=number)
    for kind, value, said in (
        (subtype(number, TypeReference("A")), 5, [f"<root>: N: {unread}"]),
        (
            SequenceOf(number, "L", constraint=Size(TypeReference("A"))),
            [5],
            [f"<root>: L: {unread}"],
        ),
        (
            subtype(number, PermittedAlphabet(ValueRange())),
            5,
            ["<root>: N: 5 is outside the constraint (FROM (MIN..MAX))"],
        ),
        (holds, Contained(5), []),
        (
            holds,
            Contained(70000),
            ["<root>: O: b'\\x02\\x03\\x01\\x11p' is outside the constraint (SIZE (0..3))"],
        ),
    ):
        assert violations(kind, value) == said, (kind, violations(kind, value))

    class Unknown(Asn1Type):
        name = "U"

    try:
        random_value(Unknown(), 1)
    except GenerationRefused as why:
        assert str(why) == "Unknown: no generator for this type"
    else:
        raise AssertionError("a value of a type that nothing knows")
    parts = Sequence((Component("a", number, optional=True),), "S")
    assert "constraint" not in repr(parts).replace(repr(number), "")
    assert "constraint=WithComponents(" in repr(
        subtype(parts, WithComponents((("a", None, None),)))
    )


def test_the_generator_finds_every_way_that_a_constraint_leaves_open():
    """Each arm of a union, a component that may be there and may not, every single value, and each type that an open
    type takes: found among a few values, and not only by the luck of a value drawn at large."""
    head = "S ::= SEQUENCE { a INTEGER OPTIONAL, b IA5String OPTIONAL, c CHOICE { x INTEGER, y NULL } OPTIONAL }\n"
    head += "K ::= CLASS { &T }\n"
    for written, said, wanted in (
        (
            "S (WITH COMPONENTS {a (70001)} | WITH COMPONENTS {b (SIZE (9))} | {c y : NULL})",
            lambda v: tuple(v),
            {("a",), ("b",), ("c",)},
        ),
        (
            "S (WITH COMPONENTS {..., a (70001) PRESENT, c (WITH COMPONENTS {..., x ABSENT})})",
            lambda v: (v["a"], "b" in v, v.get("c")),
            {(70001, b, c) for b in (False, True) for c in (None, ("y", NULL))},
        ),
        ("S ({a 70001} | {a 70002, b \"z\"} | {})", lambda v: v.get("a"), {70001, 70002, None}),
        ("S ({a 70001}, ..., {a 70002} | {a 70003})", lambda v: v["a"], {70001, 70002, 70003}),
        ("SEQUENCE ({70001, 70002} | {}) OF INTEGER", tuple, {(70001, 70002), ()}),
        (
            "SEQUENCE (SIZE (2) ^ WITH COMPONENT (70001 | 70002)) OF INTEGER",
            tuple,
            {(a, b) for a in (70001, 70002) for b in (70001, 70002)},
        ),
        ("OCTET STRING ('0A0B0C0D0E'H | ''H)", bytes, {b"\x0a\x0b\x0c\x0d\x0e", b""}),
        (
            "SEQUENCE { v K.&T (INTEGER (70001) | BOOLEAN) }",
            lambda v: bytes(v["v"])[0],
            {0x01, 0x02},
        ),
        (
            "SEQUENCE { o OCTET STRING } (WITH COMPONENTS {o (CONTAINING INTEGER (70001 | 70002))})",
            lambda v: bytes(v["o"]).hex(),
            {"0203011171", "0203011172"},
        ),
        (
            "SEQUENCE { d DATE, u OBJECT IDENTIFIER } "
            '({d "2024-02-29", u {1 2 3}} | {d "1999-12-31", u {2 100 3}})',
            lambda v: (v["d"], *v["u"]),
            {("2024-02-29", 1, 2, 3), ("1999-12-31", 2, 100, 3)},
        ),
    ):  # fmt: skip
        kind = _type(x680.module(f"{head}A ::= {written}"), "A")
        seen = {said(random_value(kind, seed)) for seed in range(60)}
        assert seen == wanted, (written, seen)


def test_the_generator_finds_the_row_of_a_long_table_that_will_do():
    """Each row is tried once before any is tried again, and one that a component list further in rules out is not."""
    rows = " | ".join(f"{{&id {n}, &T {('INTEGER', 'NULL')[n % 2]}}}" for n in range(150))
    head = f"KL ::= CLASS {{ &id INTEGER UNIQUE, &T }}\nS KL ::= {{{rows}}}\n"
    for constraint, left, most in (
        ("(WITH COMPONENTS {..., id (77)})", {77}, 0),
        ("({id 77} | {id 78})", {77, 78}, 450),
    ):
        head_of = f"H ::= SEQUENCE {{ id KL.&id ({{S}}) }} {constraint}\n"
        kind = _type(
            x680.module(head + head_of + "A ::= SEQUENCE { h H, v KL.&T ({S}{@h.id}) }"), "A"
        )
        found = set()
        for seed in range(24):
            made = _Gen(random.Random(seed), DEFAULT_BUDGET)
            found.add(made.value(kind, None)["h"]["id"])
            assert made.vain <= most, (constraint, seed, made.vain)
        assert found == left, (constraint, found)


def test_a_refusal_says_what_is_wrong_and_where():
    text = x680.module(
        """
S ::= SEQUENCE { a INTEGER OPTIONAL, l SEQUENCE (WITH COMPONENT (1..9)) OF INTEGER, s IA5String }
T ::= SEQUENCE { s S (WITH COMPONENTS {..., a (1..5) PRESENT}), c CHOICE { x INTEGER, y NULL } ({x 1} | y : NULL)
""".replace("({x 1} | y : NULL)", "(x : 1 | y : NULL)")
        + """,
  p S (WITH COMPONENTS {..., s (PATTERN "a*" ^ SIZE (1..3))}), k K.&T (INTEGER (0..5) | BOOLEAN) }
K ::= CLASS { &T }"""
    )
    kind = _type(text, "T")
    inner = {"a": 5, "l": [1, 9], "s": "a"}
    given = {"s": inner, "c": ("x", 1), "p": inner, "k": bytes.fromhex("0101ff")}
    unknown = (
        '.p: S: the value is within (WITH COMPONENTS {..., s (PATTERN "a*" ^ SIZE (1..3))}) only if '
        f'PATTERN "a*" admits it, which {_UNKNOWN}'
    )
    assert violations(kind, given) == [unknown]
    for name, value, words in (
        ("s", {**inner, "a": 6}, ".s: S: the value is outside the constraint (WITH COMPONENTS {..., a "
         "(1..5) PRESENT})"),
        ("s", {"l": [], "s": "a"}, ".s: S: the value is outside the constraint (WITH COMPONENTS {..., a "
         "(1..5) PRESENT})"),
        ("s", {**inner, "l": [0]}, ".s.l: SEQUENCE OF INTEGER: the list is outside the constraint (WITH COMPONENT "
         "(1..9))"),
        ("c", ("x", 2), ".c: T.c: the value is outside the constraint (x : 1 | y : NULL)"),
        ("k", bytes.fromhex("020106"), ".k: K&T: the value is outside the constraint (INTEGER | "
         "BOOLEAN)"),
    ):  # fmt: skip
        found = violations(kind, {**given, name: value})
        assert found == sorted([words, unknown], key=lambda said: "scpk".index(said[1])), found
    # what is no value of the type at all is said, and not what a constraint would say of it
    assert violations(kind, {**given, "s": {**inner, "a": "x"}}) == [
        ".s.a: INTEGER: the value is an int, not str",
        unknown,
    ]


def test_the_octets_within_a_value_are_those_of_the_rule_that_it_was_read_by():
    """51.6 and X.682 11.4 are said of the value that the octets are an encoding of, which each rule has a way of its
    own to write. 15 is one that PER's octets can be of here, and it is no value of the type."""
    number = "INTEGER (0..9 | 20..70000)"
    text = f"""K ::= CLASS {{ &T }}
A ::= SEQUENCE {{ v K.&T ({number} | BOOLEAN), o OCTET STRING }} (WITH COMPONENTS {{..., o (CONTAINING {number})}})"""
    kind, spelled = _type(x680.module(text), "A"), {}
    number, flag = (part.type for part in kind.components[0].type.constraint.parts)
    for rule in RULES:
        by = carrier(rule)
        one, none, true = by.encode(number, 70000), by.encode(number, 15), by.encode(flag, True)
        for v, o, verdict in (
            (one, one, True),
            (true, one, True),
            (none, one, False),
            (one, none, False),
            (one, true, False),
            (b"", one, False),
        ):
            assert _verdict(kind, {"v": v, "o": o}, by) is verdict, (rule, v, o)
        spelled[rule] = one
    assert len(set(spelled.values())) == 4, spelled
    given = {"v": spelled["der"], "o": spelled["der"]}
    assert _verdict(kind, given, carrier("uper")) is False


class _Counting(admit._Walk):
    """The checker's walk, with how often it asks whether a value is one of a type."""

    read = 0

    def is_one(self, kind, value):
        self.read += 1
        return super().is_one(kind, value)


def test_a_string_within_strings_is_read_once_for_each_constraint_on_it():
    """Each string is one that its own constraint and that of the type around it say the contents of: two readings, of
    which each reads the next one twice too, unless what was found of one is kept."""
    depth = 18
    body = ["T0 ::= SEQUENCE { o OCTET STRING, n INTEGER (0..5) }"]
    body += [
        f"T{at} ::= SEQUENCE {{ o OCTET STRING, n INTEGER }} "
        f"(WITH COMPONENTS {{..., o (CONTAINING T{at - 1})}}) "
        f"(WITH COMPONENTS {{o (CONTAINING T{at - 1} (WITH COMPONENTS {{..., n (0..MAX)}})), n}})"
        for at in range(1, depth + 1)
    ]
    kinds = compile_module(x680.module("\n".join(body)), "x680").module.types
    for innermost, verdict in ((5, True), (6, False)):
        value = {"o": b"", "n": innermost}
        for at in range(depth):
            value = {"o": encode(kinds[f"T{at}"], value, "der"), "n": 9}
        walk = _Counting(carrier("der"))
        walk.check(kinds[f"T{depth}"], value, "", None)
        assert (not walk.out) is verdict and walk.read <= 4 * depth, (walk.out, walk.read)


def _carried(rules) -> None:
    """Every rule of `rules` carries the values of each type as it does those of the type without its constraint."""
    for label, text, name, values in x680.verdicts():
        kind = _type(text, name)
        plain = resolve(kind).unconstrained
        assert (plain is None) == (getattr(resolve(kind), "unconstrained", None) is None)
        told = not isinstance(resolve(kind), OpenType)
        for value in [value for value, verdict in values if verdict is not False]:
            for rule in rules:
                if not told and rule in ("cjer", "jer", "cxer"):
                    continue  # nothing tells these the type of an open type's value (X.697 41, X.693 8.5)
                by = carrier(rule)
                given = as_contained(kind, value, carrier("der"))
                octets = encode(kind, given, rule)
                back = decode(kind, octets, rule)
                assert canonical(kind, back, by) == canonical(kind, value), (label, rule, back)
                if plain is not None:
                    assert encode(plain, given, rule) == octets, (label, rule)


def test_every_octet_rule_carries_what_the_constraints_admit():
    _carried(rule for rule in RULES if rule not in ("cjer", "jer", "cxer", "xer"))


def test_every_text_rule_carries_what_the_constraints_admit():
    _carried(rule for rule in RULES if rule in ("cjer", "jer", "cxer", "xer"))


def test_a_type_has_one_c_type_and_one_json_form_under_each_constraint():
    """The generated C and an encoding instruction are of the type, and each constraint that no encoding shows is on the
    same one: a component of a type and one of its subtype are of one struct with one codec."""
    every = [COER, UPER, APER, DER]
    for label, text, name, _values in x680.verdicts():
        types = compile_module(text, "x680").module.types
        plain = {of: kind.unconstrained or kind for of, kind in types.items()}
        try:
            made = generate(types, [name], prefix="t_", rules=every)
        except Asn1Error as refusal:  # a NULL alone, a DATE, a REAL without the bounds of a C type
            assert str(refusal).startswith("cgen: "), (label, refusal)
            continue
        bare = generate(plain, [name], prefix="t_", rules=every)
        assert (made.header, made.source) == (bare.header, bare.source), label
    text = """S ::= SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL }
T ::= S (WITH COMPONENTS {..., b PRESENT})
R ::= SEQUENCE { n INTEGER, r R (WITH COMPONENTS {..., n (1)}) OPTIONAL }
A ::= SEQUENCE { p S (WITH COMPONENTS {..., a (1)}), q S, l SEQUENCE OF T, t T, r R }"""
    types = compile_module(x680.module(text), "x680").module.types
    made = generate(types, ["A", "S", "T", "R"], prefix="t_", rules=[COER])
    names = re.findall(r"^typedef struct (\w+) \1;$", made.header, re.M)
    assert sorted(names) == ["t_A", "t_A_l", "t_R", "t_S"], names
    asked = JerInstructions()
    asked.assign(types["S"], Array())
    asked.assign(types["R"], Array())
    one = {"a": 1, "b": True}
    value = {"p": one, "q": one, "l": [one], "t": one, "r": {"n": 1, "r": {"n": 1}}}
    text = encode_jer(types["A"], value, instructions=asked).decode()
    assert text == '{"p":[1,true],"q":[1,true],"l":[[1,true]],"t":[1,true],"r":[1,[1]]}', text
