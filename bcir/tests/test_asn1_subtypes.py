"""X.680 (02/2021) 50 and 51 of random modules (`asn1_subtype_gen`), which know what values each of their types has: the
front end reads their constraints to one meaning in every order of the assignments and lets one name no value that the
type before it lacks, the checker finds those values in a type and no others, and the generator makes no other."""

from __future__ import annotations

import collections
import itertools
import os
import random

from bcir.asn1.admit import violations
from bcir.asn1.constraints import Intersection, SingleValue
from bcir.asn1.generate import DEFAULT_BUDGET, GenerationRefused, _Gen, random_value
from bcir.asn1.schema import DER, as_octets, resolve
from bcir.asn1.tool import carrier
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_subtype_gen as sg
from bcir.tests import asn1_x680_rules as x680

_MANY = 8 if os.environ.get("BCIR_THOROUGH") == "1" else 1
_ITSELF = "is used as a contained subtype of itself (X.680 51.3)"


def _compiled(text: str):
    """The types of a module, or the words of its refusal."""
    try:
        return compile_module(text, "subtypes").module.types
    except (Asn1SemanticError, Asn1SyntaxError) as refusal:
        return str(refusal)


def _given(value, types: dict):
    """A value of the model's as a decoder of DER gives it."""
    if isinstance(value, sg.Holding):
        return carrier("der").encode(types[value.name], _given(value.value, types))
    if isinstance(value, dict):
        return {name: _given(held, types) for name, held in value.items()}
    if isinstance(value, list):
        return [_given(held, types) for held in value]
    if isinstance(value, tuple):
        return value[0], _given(value[1], types)
    return int(value) if isinstance(value, sg.Item) else value


def _has(gen: sg.SubtypeGen, use: sg.Use, value, root: bool = False) -> bool | None:
    """Whether the model has `value` in the type `use`; None for no value, and where the model does not know."""
    try:
        return None if value is None else gen.has(use, value, root)
    except sg.Unsure:
        return None


class _Counting(_Gen):
    """The generator, which gives up on its own before a test of it would take minutes."""

    asked = 0

    def value(self, *args, **kwargs):
        self.asked += 1
        assert self.asked < 30_000, "a search without an end"
        return super().value(*args, **kwargs)


def test_a_constraint_says_one_thing_in_every_order_of_the_assignments():
    """3.8.61, 51.8.9: a constraint may be on a type that leads back to it, name one of its values, or be on a part of
    one. What it says is read once all of these are there, whichever of them comes first; and a type that is a contained
    subtype of itself, which is no definition, is told as one in every order."""
    seen = collections.Counter()
    for at, gen in enumerate(sg.subtype_modules(300 * _MANY, seed=51)):
        lines, rng = len(gen.lines), random.Random(at)
        orders = list(itertools.permutations(range(lines))) if lines < 4 else []
        orders = orders or [
            range(lines),
            range(lines)[::-1],
            *(rng.sample(range(lines), lines) for _ in "ab"),
        ]
        read = [_compiled(gen.in_order(order)) for order in orders]
        said = [
            text
            if isinstance(text, str)
            else {name: lf.meaning(kind, 4) for name, kind in text.items()}
            for text in read
        ]
        if isinstance(said[0], str):
            assert all(isinstance(one, str) for one in said), (gen.text, said)
            assert any(_ITSELF in one for one in said) <= gen.circular(), (gen.text, said)
        else:
            assert not gen.circular() and all(one == said[0] for one in said), (gen.text, said)
        seen[isinstance(said[0], str), gen.circular()] += 1
        seen["orders"] += len(orders)
    assert seen[False, False] > 100 * _MANY and seen[True, True] > 15 * _MANY, seen


def test_a_value_is_read_once_the_constraints_on_its_type_are():
    """X.680 22.7 and 21.8: a BIT STRING's SIZE says how many bits a value of names has, and the constraint on a REAL
    which base one is of. A type whose own constraint had to wait for another is read when that one is there, and no
    later than a value of it is."""
    for body, meant in sg.READ_MEANWHILE:
        lines, rng, said = body.split("\n"), random.Random(body), []
        for _ in range(40):
            types = _compiled(x680.module("\n".join(rng.sample(lines, len(lines)))))
            assert not isinstance(types, str), (body, types)
            for name, value in meant.items():
                (given,) = (c.default for c in types[name[0]].components if c.name == name[2:])
                assert given == value and type(given) is type(value), (body, name, given)
            said.append({name: lf.meaning(kind) for name, kind in types.items()})
        assert all(one == said[0] for one in said), body


def test_a_refusal_is_of_the_definition_that_is_wrong():
    """What waits for a type is refused by its own name, whatever asks for it; and what a constraint says is not
    needed to tell the tags of the type that it is on, which are told where they are written."""
    ring = """A ::= N (WITH COMPONENTS {..., next (B)})
B ::= N (WITH COMPONENTS {..., n (0), next (A)})
N ::= SEQUENCE { n INTEGER, next N OPTIONAL }"""
    a, b, n = ring.split("\n")
    for tags, body, words in (
        (
            "AUTOMATIC TAGS",
            "A ::= L (WITH COMPONENT (A))\nL ::= SEQUENCE OF L",
            f"A element: A {_ITSELF}",
        ),
        ("AUTOMATIC TAGS", ring, f"B.next: A {_ITSELF}"),
        ("AUTOMATIC TAGS", f"{b}\n{a}\n{n}", f"A.next: B {_ITSELF}"),
        (
            "EXPLICIT TAGS",
            "U ::= SEQUENCE { x A OPTIONAL, y [1] INTEGER }\n"
            "A ::= [1] IMPLICIT B (WITH COMPONENTS {..., b (0..9)})\n"
            "B ::= [2] IMPLICIT T ({b 2} | {u {x {b 2}, y 1}, b 3})\n"
            "T ::= SEQUENCE { u U OPTIONAL, b INTEGER }",
            "U: 'x' and 'y' share the tag [CONTEXT 1] (X.680 25.6)",
        ),
    ):
        assert _compiled(x680.module(body, tags)) == words, body


def test_the_checker_finds_the_values_that_the_clauses_leave_a_type():
    seen = collections.Counter()
    for gen in sg.subtype_modules(500 * _MANY, seed=52):
        types = _compiled(gen.text)
        for name, use in {} if isinstance(types, str) else gen.types.items():
            for _ in range(6):
                value = gen.value(sg.Use(sg.Kind("", name=name)))
                has = _has(gen, use, value)
                if has is None:
                    seen["not asked"] += 1
                    continue
                found = violations(types[name], _given(value, types))
                assert (not found) is has, (gen.text, name, value, found)
                seen[has] += 1
    assert min(seen[True], seen[False]) > 2000 * _MANY and seen["not asked"] < seen[False], seen


def test_a_string_has_the_values_that_the_clauses_leave_it():
    """50.4 to 50.11 and 51.7 over sets in one another, each with its extension root and its additions. Where a FROM takes
    what two sets of longer strings share, or what one leaves of another, the checker may say that it cannot tell."""
    seen = collections.Counter()
    for gen in sg.string_modules(700 * _MANY, seed=55):
        types = _compiled(gen.text)
        if isinstance(types, str):
            continue
        for value in sg.STRINGS:
            found = violations(types["T"], value)
            told = not found or not all("does not evaluate" in said for said in found)
            assert not told or (not found) is (value in gen.has), (gen.text, value, found)
            seen[value in gen.has if told else "not told"] += 1
    assert min(seen[True], seen[False]) > 2000 * _MANY, seen
    assert seen["not told"] * 25 < sum(seen.values()), seen


def test_a_constraint_names_only_values_that_the_ones_before_it_leave():
    """50.8, 50.10, 50.11: one that names another value is refused for it, and none is that does not, whatever sets, sizes
    and contained types the constraints before it are made of. A set that has no value is refused, and one that shares
    none with its type (49.7, C.6.2); a string that is left no character is by a limit of this compiler's own."""
    seen = collections.Counter()
    drawn = [gen for gen in sg.subtype_modules(700 * _MANY, seed=56) if not gen.circular()]
    for gen in (*sg.string_modules(1000 * _MANY, seed=57), *drawn):
        said, strings = _compiled(gen.text), isinstance(gen, sg.StringGen)
        told = isinstance(said, str) and x680._NOT_IN_PARENT in said
        try:
            beyond = None if not strings and gen.strayed else gen.beyond()
        except sg.Unsure:
            beyond = None
        assert beyond or beyond is None or not told, (gen.text, said)
        if strings and isinstance(said, str) and not told:
            assert gen.bare(), (gen.text, said)
        seen[strings, beyond, told, isinstance(said, str)] += 1
    for strings in (True, False):
        assert seen[strings, True, True, True] > 100 * _MANY, seen  # refused for it
        assert seen[strings, False, False, False] > 200 * _MANY, seen
        # not told of: what a FROM leaves is not, or something else is wrong first
        assert seen[strings, True, False, False] * 15 < seen[strings, True, True, True], seen
    assert not seen[False, True, False, False], seen


def _within(value) -> list:
    """Every value that is in a value of parts, at any depth."""
    parts = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    parts = value[1:] if isinstance(value, tuple) and value and isinstance(value[0], str) else parts
    return [inner for part in parts for inner in (part, *_within(part))]


def test_a_value_of_any_shape_reads_back_from_the_text_of_a_constraint():
    """Whatever it is made of, but for an item of an enumeration in it, which the text has by its number."""
    read = 0
    for gen in sg.subtype_modules(150 * _MANY, seed=54):
        types = _compiled(gen.text)
        held = []
        for name, use in {} if isinstance(types, str) else gen.types.items():
            value = None if _holds_octets(gen, name) else gen.value(use)
            if any(isinstance(part, sg.Item) for part in _within(value)):
                continue
            if _has(gen, use, value, root=True):
                held.append((name, _given(value, types)))
        lines = [
            f"Again{at} ::= {name} {SingleValue(value)}" for at, (name, value) in enumerate(held)
        ]
        again = _compiled(x680.module("\n".join((gen.HEAD, *gen.lines, *lines)))) if held else {}
        assert not isinstance(again, str), (lines, again)
        for at, (name, value) in enumerate(held):
            constraint = resolve(again[f"Again{at}"]).constraint
            last = constraint.parts[-1] if isinstance(constraint, Intersection) else constraint
            assert last == SingleValue(value), (gen.text, lines[at], str(constraint))
            read += 1
    assert read > 200 * _MANY, read


def _holds_octets(gen: sg.SubtypeGen, name: str) -> bool:
    """Whether a value of the type can have the octets of another in it, which the model has as that value."""
    pending, met = [name], set()
    while pending:
        name = pending.pop()
        if name in met:
            continue
        met.add(name)
        uses = [gen.types[name]]
        while uses:
            use = uses.pop()
            kind = gen.meant(use.kind)
            pending += [use.kind.name] * bool(use.kind.name)
            pending += [to for con in use.applied for to in gen.contained(con, kind)]
            if kind.what == sg.OPEN or "'holding'" in repr(use.applied):
                return True
            uses += [part.use for part in use.kind.parts] + [use.kind.of] * bool(use.kind.of)
    return False


def test_the_generator_makes_only_values_that_the_clauses_leave_a_type():
    """And it makes one where there is one: of the types it finds none for, the model finds none for nearly all."""
    seen = collections.Counter()
    for gen in sg.subtype_modules(250 * _MANY, seed=53):
        types = _compiled(gen.text)
        for name, use in {} if isinstance(types, str) else gen.types.items():
            if _holds_octets(gen, name):
                continue
            for seed in range(4):
                try:
                    made = _Counting(random.Random(seed), DEFAULT_BUDGET).value(types[name], None)
                    value = as_octets(types[name], made, DER)
                except GenerationRefused:
                    drawn = [gen.value(sg.Use(sg.Kind("", name=name))) for _ in range(20)]
                    has = any(_has(gen, use, value) for value in drawn)
                    seen["missed" if has else "none"] += 1
                    continue
                assert _has(gen, use, value), (gen.text, name, seed, value)
                seen["made"] += 1
    assert seen["made"] > 2000 * _MANY and seen["missed"] * 200 < seen["made"], seen


def test_the_generator_makes_only_strings_that_the_clauses_leave_a_type():
    """It aims at the characters, sizes and strings that a constraint writes, and tries; so in sets like these it finds no
    string for a few that have one, and says so."""
    seen = collections.Counter()
    for gen in sg.string_modules(400 * _MANY, seed=58):
        types = _compiled(gen.text)
        for seed in range(0 if isinstance(types, str) else 4):
            try:
                value = random_value(types["T"], seed)
            except GenerationRefused:
                seen["missed" if gen.has else "none"] += 1
                continue
            assert value in gen.has or value not in sg.STRINGS, (gen.text, seed, value)
            seen["made"] += 1
    assert seen["made"] > 500 * _MANY and seen["missed"] * 8 < seen["made"], seen


def test_a_row_and_a_constraint_together_say_which_values_a_type_has():
    """A table relates the components of a type to one another (X.682 10.7), and inner type constraints limit them. The
    checker finds the values that both leave and no others, and the generator gives one of them wherever there is one. It
    misses a few, where one part of a constraint has no value and the search ends in it."""
    seen = collections.Counter()
    for gen in sg.related_modules(100 * _MANY, seed=67):
        kind, every = _compiled(gen.text)["A"], list(gen.values())
        has = [value for value in every if gen.has(value)]
        gen.rng.shuffle(has)
        for value in has[:30] + gen.rng.sample(every, min(len(every), 30)):
            found = violations(kind, value)
            assert gen.has(value) is not bool(found), (gen.text, value, found)
            seen["not" if found else "has"] += 1
        for seed in range(4):
            try:
                value = as_octets(kind, random_value(kind, seed), DER)
            except GenerationRefused:
                seen["missed" if has else "none"] += 1
                continue
            assert gen.has(value), (gen.text, seed, value)
            seen["made"] += 1
    assert min(seen["has"], seen["not"]) > 500 * _MANY and seen["none"] > 20 * _MANY, seen
    assert seen["missed"] * 100 < seen["made"], seen


def test_no_value_is_made_in_vain_where_a_constraint_says_what_each_part_is():
    """Whether a component is there, what values it may have, and what a row gives it are looked at before a value is made:
    a table may be long, and the search in it has an end."""
    related = "SEQUENCE { i KL.&id ({S}), k KL.&k ({S}{@i}), v KL.&T ({S}{@i}) }"
    spare = "SEQUENCE { i KL.&id ({S}) OPTIONAL, k KL.&k ({S}{@i}) OPTIONAL }"
    for written in (
        "SEQUENCE { a INTEGER OPTIONAL } (WITH COMPONENTS {..., a PRESENT})",
        "SEQUENCE { a INTEGER OPTIONAL } (WITH COMPONENTS {..., a ABSENT})",
        "SEQUENCE { a INTEGER DEFAULT 1 } (WITH COMPONENTS {a (2..5)})",
        "CHOICE { x INTEGER, y NULL } (WITH COMPONENTS {..., x ABSENT})",
        "CHOICE { x INTEGER, y NULL } (WITH COMPONENTS {..., x PRESENT})",
        f"{related} (WITH COMPONENTS {{..., i (2)}})",
        f"{related} (WITH COMPONENTS {{..., k (20..30)}})",
        f"{related} (WITH COMPONENTS {{..., v (BOOLEAN (TRUE))}})",
        f"{related} (WITH COMPONENTS {{..., k (10), v (INTEGER (70001))}})",
        *(
            f"{spare} (WITH COMPONENTS {{..., i {one}, k {two}}})"
            for one, two in (("ABSENT", "ABSENT"), ("PRESENT", "ABSENT"), ("PRESENT", "PRESENT"))
        ),
        f"SEQUENCE (SIZE (9)) OF {spare} (WITH COMPONENTS {{..., k (30) PRESENT}})",
        f"{spare} (WITH COMPONENTS {{..., i ABSENT}})",
        "SEQUENCE { v KL.&T ({S}) } (WITH COMPONENTS {v (BOOLEAN)})",
    ):
        kind = _compiled(x680.module(f"{sg.RelatedGen.HEAD}A ::= {written}"))["A"]
        for seed in range(30):
            gen = _Gen(random.Random(seed), DEFAULT_BUDGET)
            assert not violations(kind, gen.value(kind, None)) and not gen.vain, (written, seed)


def test_each_row_has_a_turn_until_one_goes_with_every_part():
    """What a union of constraints leaves a part further in, and what a value has there that the module writes out, is known
    only once that part is made. A row that does not go with it is dropped at once, and then another has its turn."""
    ones = " | ".join(f"{{j 1, z {n}}}" for n in range(60))
    two = "({j 1, k 10} | {j 2, k 20})"
    for written, wanted in (
        (
            "h SEQUENCE { j KL.&id ({S}) } (WITH COMPONENTS {j (1)} | WITH COMPONENTS {j (2)}), v KL.&T ({S}{@h.j})",
            {(1,), (2,)},
        ),
        (
            "i KL.&id ({S}), h SEQUENCE { k KL.&k ({S}{@i}) } (WITH COMPONENTS {k (10)} | WITH COMPONENTS {k (20)})",
            {(1, 10), (2, 20)},
        ),
        (
            f"h SEQUENCE {{ j KL.&id ({{S}}), z INTEGER }} ({ones} | {{j 2, z 0}}), v KL.&T ({{S}}{{@h.j}}) (BOOLEAN)",
            {(2, 0)},
        ),
        (
            f"i KL.&id ({{S}}), h SEQUENCE {{ j INTEGER, k KL.&k ({{S}}{{@i}}) }} {two}",
            {(1, 1, 10), (2, 2, 20)},
        ),
        (
            f"i KL.&id ({{S}}), h SEQUENCE {{ j INTEGER, k KL.&k ({{S}}{{@i}}) }} {two} OPTIONAL",
            {(1, 1, 10), (2, 2, 20), (1,), (2,), (3,)},
        ),
        (
            "i KL.&id ({S}), h SEQUENCE ({{k 10}, {k 10}} | {{k 20}}) OF SEQUENCE { k KL.&k ({S}{@i}) }",
            {(1, 10, 10), (2, 20)},
        ),
        (
            "i KL.&id ({S}), h CHOICE { j BOOLEAN, k KL.&k ({S}{@i}) } (k : 10 | k : 20 | j : TRUE)",
            {(1, "k", 10), (2, "k", 20), *((n, "j", True) for n in (1, 2, 3))},
        ),
    ):
        kind = _compiled(x680.module(f"{sg.RelatedGen.HEAD}A ::= SEQUENCE {{ {written} }}"))["A"]
        found = set()
        for seed in range(60):
            gen = _Gen(random.Random(seed), DEFAULT_BUDGET)
            value = gen.value(kind, None)
            assert not violations(kind, value) and gen.vain < 64, (written, seed, value, gen.vain)
            value.pop("v", None)
            found.add(tuple(_leaves(value)))
        assert found == wanted, (written, found)


def _leaves(value):
    """What there is in a value of components, lists and alternatives, in its order."""
    if isinstance(value, (dict, list, tuple)):
        for one in value.values() if isinstance(value, dict) else value:
            yield from _leaves(one)
    else:
        yield value


def test_a_search_for_a_value_has_an_end_at_any_depth():
    """Each attempt at a value makes attempts at its parts, and each of those at theirs: what is made in vain is counted
    for all of them together. What the search turns to then is the smallest value; if that is none, the type is refused."""
    each = [f"{{{a}, {b}, {c}}}" for a, b, c in itertools.product(("TRUE", "FALSE"), repeat=3)]
    for left in (1, 0):  # how many values of `b` the constraint leaves, which no proposal knows
        body = (
            "B ::= SEQUENCE (SIZE (3)) OF BOOLEAN\n"
            "T ::= SEQUENCE { t T OPTIONAL, u T OPTIONAL, b B } "
            f"(ALL EXCEPT WITH COMPONENTS {{..., b ({' | '.join(each[left:])})}})"
        )
        kind, most = _compiled(x680.module(body))["T"], 0
        for seed in range(6):
            gen, made = _Counting(random.Random(seed), DEFAULT_BUDGET), None
            try:
                made = gen.value(kind, None)
            except GenerationRefused as why:
                assert not left and "T: no value within" in str(why), (left, seed, str(why))
            assert (made is not None) is bool(left), (left, seed)
            assert made is None or made["b"] == [True] * 3 and not violations(kind, made), seed
            most = max(most, gen.vain)
        search = DEFAULT_BUDGET.search
        assert (search if left else search // 4) <= most <= 2 * search, (left, most)


def test_a_search_through_constraints_within_one_another_has_an_end():
    """Each part of a union is one way to a value, tried with every way to each component: 4 to the 12th power of them
    here, and none has one. What is given up counts, be it that no value was made or that none was to be."""
    ways = " | ".join(f"WITH COMPONENTS {{..., n ({at})}}" for at in range(4))
    levels = [f"T{n} ::= SEQUENCE {{ n INTEGER, t T{n - 1} }} ({ways})" for n in range(1, 13)]
    for none in (
        "ALL EXCEPT WITH COMPONENTS {..., b}",
        "WITH COMPONENTS {b PRESENT} ^ WITH COMPONENTS {b ABSENT}",
    ):
        body = "\n".join([f"T0 ::= SEQUENCE {{ b BOOLEAN OPTIONAL }} ({none})", *levels])
        kind, gen = _compiled(x680.module(body))["T12"], _Counting(random.Random(1), DEFAULT_BUDGET)
        try:
            made = gen.value(kind, None)
        except GenerationRefused:
            assert gen.vain >= 2 * DEFAULT_BUDGET.search, (none, gen.vain)
        else:
            raise AssertionError((none, made))


def test_what_is_given_up_for_want_of_a_part_counts_as_made_in_vain():
    """A list whose elements hold lists that have elements has one value, the empty one: each way to another is given up
    where the recursion has no exit, before there is a value that the checker could refuse."""
    body = "L ::= SET (WITH COMPONENT (WITH COMPONENTS {b})) OF CHOICE { a BOOLEAN, b L (SIZE (1..3)) }"
    kind = _compiled(x680.module(body))["L"]
    assert violations(kind, []) == [] and violations(kind, [("b", [("b", [])])])
    for seed in range(6):
        gen = _Counting(random.Random(seed), DEFAULT_BUDGET)
        assert gen.value(kind, None) == [], seed
        assert gen.vain <= 2 * DEFAULT_BUDGET.search + 64, (seed, gen.vain)
