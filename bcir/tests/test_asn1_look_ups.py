"""What is looked up is what going through everything one after another finds.

A long module asks the same thing many times: whether each of n values is one of the m that a constraint names, whether a
character is one of an alphabet's, which tags begin a type that n others contain, what can follow at each place of a
class's syntax, and where each of n elements goes in a SET OF. Each of these was gone through for every question, and took
the product of the two. Now what is asked is put in order once, or by its key, and looked up.

Here each is held to its plain reading, one after another, on random cases that are small enough for it. That a long
definition is read in proportion to its length is `test_asn1_expansion`'s to hold.
"""

from __future__ import annotations

import importlib
import itertools
import math
import os
import random
import re
import tracemalloc
import types
from dataclasses import replace
from decimal import Decimal

from bcir.asn1 import constraints as C
from bcir.asn1 import der, oer, per, schema
from bcir.asn1.codec import Strictness
from bcir.asn1.tags import Tag, TagClass, Universal
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.values import BitString, set_of_key, set_of_order_break
from bcir.frontends.asn1 import compile_module, defined_syntax

lower = importlib.import_module(
    "bcir.frontends.asn1.lower"
)  # the module: the package re-exports `lower`

_MANY = 8 if os.environ.get("BCIR_THOROUGH") == "1" else 1

# --- values (X.680 50 and 51) --------------------------------------------------------------------------------------------

_INTEGERS = (-(10**30), -7, -1, 0, 1, 2, 3, 5, 8, 9, 40, 10**30)
_REALS = (
    *(0.0, -0.0, 1.0, 0.5, 1e300, math.inf, -math.inf, math.nan),
    *(Decimal(1), Decimal("0.5"), Decimal("-3"), Decimal("1e400")),
)
#: Of every other kind, those that can be looked up and those that have parts and cannot.
_OTHERS = (
    *(True, False, None, "a", "ab", b"\x01", BitString(b"\x80", 7), (1, 2), ("a", 1)),
    *(("a", [1]), [1, 2], [], {"a": 1}, {}),
)


def _permits(constraint, value) -> bool:
    """`constraint.permits(value)`, with every union and every column of objects gone through."""
    if isinstance(constraint, C.Union):
        return any(_permits(part, value) for part in constraint.parts)
    if isinstance(constraint, C.Intersection):
        return all(_permits(part, value) for part in constraint.parts)
    if isinstance(constraint, C.Extensible):
        return True
    if isinstance(constraint, C.FromObjects):
        cells = [
            cell if isinstance(cell, C.Constraint) else C.SingleValue(cell)
            for cell in constraint.column
        ]
        return constraint.extensible or any(_permits(cell, value) for cell in cells)
    if isinstance(constraint, C.Except):
        if constraint.base is not None and not _permits(constraint.base, value):
            return False
        excluded = C.without_extension(constraint.excluded)
        return not C.is_modelled(excluded) or not _permits(excluded, value)
    return constraint.permits(value)


def _some_value(rng: random.Random):
    return rng.choice(rng.choice((_INTEGERS, _INTEGERS, _REALS, _REALS, _OTHERS)))


def _some_constraint(rng: random.Random, depth: int):
    pick = rng.random()
    if pick < 0.4:
        return C.SingleValue(_some_value(rng))
    if pick < 0.75:
        ends = [rng.choice((None, rng.choice(_INTEGERS), rng.choice(_REALS))) for _ in range(2)]
        return C.ValueRange(*ends, rng.random() < 0.3, rng.random() < 0.3)
    if pick < 0.8 or not depth:
        return rng.choice(
            (
                C.Size(C.ValueRange(0, 1)),
                C.PermittedAlphabet(C.SingleValue("ab")),
                C.Unmodelled("x"),
            )
        )
    parts = tuple(_some_constraint(rng, depth - 1) for _ in range(rng.randint(1, 4)))
    if pick < 0.85:
        return C.Extensible(parts[0], parts[-1])
    if pick < 0.9:
        return C.Except(rng.choice((None, parts[0])), parts[-1])
    if pick < 0.95:
        cells = tuple(_some_value(rng) for _ in range(3))
        return C.FromObjects("x", column=(*parts, *cells), extensible=rng.random() < 0.2)
    return rng.choice((C.Union, C.Intersection))(parts)


def test_a_union_permits_what_one_of_its_parts_does():
    """Values of every kind asked of unions of single values, ranges and the rest: a number of a REAL is told from an
    INTEGER, -0 from 0, and 1 in one base from 1 in the other, and a value with parts cannot be looked up."""
    rng = random.Random(678)
    held, asked = 0, (*_INTEGERS, *_REALS, *_OTHERS)
    for _ in range(600 * _MANY):
        parts = tuple(_some_constraint(rng, 2) for _ in range(rng.randint(0, 6)))
        for constraint in (C.Union(parts), C.FromObjects("x", column=parts)):
            for value in asked:
                found = constraint.permits(value)
                assert found == _permits(constraint, value), (constraint, value, found)
                held += found
    assert 0.2 < held / (1200 * _MANY * len(asked)) < 0.8


def _admitted(inner, ch: str):
    """`character_admitted` of what is no intersection and no exclusion, with every part gone through."""
    if isinstance(inner, C.Union):
        return C.any_of(_admitted(part, ch) for part in inner.parts)
    if isinstance(inner, C.Extensible):
        parts = (inner.root, inner.additions)
        return C.any_of(_admitted(part, ch) for part in parts if part is not None)
    if isinstance(inner, C.PermittedAlphabet):
        return _admitted(inner.inner, ch)
    if isinstance(inner, C.SingleValue):
        return isinstance(inner.value, str) and ch in inner.value
    if isinstance(inner, C.ValueRange):
        if inner == C.ValueRange():
            return True
        above = inner.lower < ch if inner.lower_open else inner.lower <= ch
        return above and (ch < inner.upper if inner.upper_open else ch <= inner.upper)
    return C.character_admitted(inner, ch)


def test_a_character_is_admitted_where_one_of_the_parts_has_it():
    rng, letters = random.Random(517), "abcdefgh"

    def some(depth: int):
        pick = rng.random()
        if pick < 0.4:
            return C.SingleValue("".join(rng.choices(letters, k=rng.randint(0, 3))))
        if pick < 0.75:
            return C.ValueRange(*rng.choices(letters, k=2), rng.random() < 0.3, rng.random() < 0.3)
        if pick < 0.8 or not depth:
            sizes = rng.choice((C.ValueRange(0, 0), C.ValueRange(0, 3)))
            return rng.choice((C.Size(sizes), C.Unmodelled("x"), C.SingleValue(5)))
        parts = tuple(some(depth - 1) for _ in range(rng.randint(1, 4)))
        if pick < 0.85:
            return C.Extensible(parts[0], rng.choice((None, parts[-1])))
        if pick < 0.9:
            return C.PermittedAlphabet(parts[0])
        if pick < 0.95:
            return C.Except(rng.choice((None, parts[0])), parts[-1])
        return rng.choice((C.Union, C.Union, C.Intersection))(parts)

    seen = {True: 0, False: 0, None: 0}
    for _ in range(3000 * _MANY):
        parts = tuple(some(2) for _ in range(rng.randint(1, 5)))
        inner = rng.choice((C.Union(parts), C.Extensible(parts[0], parts[-1])))
        for ch in letters:
            found = C.character_admitted(inner, ch)
            assert found is _admitted(inner, ch), (str(inner), ch, found)
            seen[found] += 1
    assert min(seen.values()) > 1000, seen


# --- integers, and the ends that MIN and MAX stand for (X.680 51.4) ------------------------------------------------------

_WINDOW = range(-6, 24)


def _some_integers(rng: random.Random, depth: int):
    """A constraint on an INTEGER, and the integers of `_WINDOW` that it is of, which are all that it names."""
    if not depth or rng.random() < 0.45:
        low, high = sorted(rng.choices(range(-4, 21), k=2))
        if rng.random() < 0.4:
            return C.SingleValue(low), {low}
        return C.ValueRange(low, high), set(range(low, high + 1))
    if rng.random() < 0.4:
        base, held = _some_integers(rng, depth - 1)
        excluded, left_out = _some_integers(rng, depth - 1)
        if held and rng.random() < 0.5:  # its least or its greatest among them
            end = rng.choice((min(held), max(held)))
            excluded, left_out = C.Union((excluded, C.SingleValue(end))), left_out | {end}
        return C.Except(base, excluded), held - left_out
    parts = [_some_integers(rng, depth - 1) for _ in range(rng.randint(1, 5))]
    each = [held for _part, held in parts]
    if rng.random() < 0.5:
        return C.Union(tuple(part for part, _ in parts)), set.union(*each)
    return C.Intersection(tuple(part for part, _ in parts)), set.intersection(*each)


def test_the_integers_of_an_intersection_are_those_in_all_of_its_parts():
    """However many they are, for they are put together by halves. Of no parts it has every integer."""
    assert C.Intersection(()).values() == C.EVERY
    rng = random.Random(497)
    for _ in range(500 * _MANY):
        parts = []
        for _ in range(rng.randint(1, 12)):
            some = [sorted(rng.choices(_WINDOW, k=2)) for _ in range(rng.randint(1, 6))]
            parts.append(C.Union(tuple(C.ValueRange(low, high) for low, high in some)))
        held = {n for n in _WINDOW if all(part.permits(n) for part in parts)}
        found = C.Intersection(tuple(parts)).values()
        assert {n for low, high in found for n in range(low, high + 1)} == held, parts
        assert all(a[1] + 1 < b[0] for a, b in itertools.pairwise(found)), found


def test_min_and_max_stand_for_the_least_and_the_greatest_value_of_the_parent():
    """`(MIN<..MAX)` leaves out the least value that the parent type has, and not the bound that an encoding of it counts
    from, which an EXCEPT does not move (X.680 51.4.4, X.691 10.3.21)."""
    rng, seen = random.Random(514), 0
    for _ in range(1500 * _MANY):
        parent, held = _some_integers(rng, 3)
        if not held:
            continue
        for low_open, high_open in ((True, False), (False, True), (True, True)):
            written = C.ValueRange(None, None, low_open, high_open)
            closed = C.closed_ends(written, parent, int(Universal.INTEGER), "T")
            left = {n for n in _WINDOW if closed.permits(n) and n in held}
            want = {n for n in held if not (low_open and n == min(held))}
            assert left == want - ({max(held)} if high_open else set()), (str(parent), str(closed))
        least, _greatest = parent.value_bounds()
        seen += least != min(held)
    assert seen > 50, seen


# --- a class's syntax (X.681 10) -----------------------------------------------------------------------------------------

_HERE = "where the group is"


def _written(items, at: list | None = None) -> list[list]:
    """Every way to write `items`, each group there or not; where the group `at` could be, `_HERE` in its place."""
    ways: list[list] = [[]]
    for item in items:
        if item is at:
            each = [[_HERE]]
        elif isinstance(item, list):
            inside = _written(item, at)
            # The group that is asked for is inside this one, which is there then.
            here = [way for way in inside if _HERE in way]
            each = here or [[], *(way for way in inside if way)]
        else:
            each = [[item]]
        ways = [way + more for way in ways for more in each]
    return ways


def _groups(items):
    """The groups of a syntax, each before those in it, in the order written."""
    for item in items:
        if isinstance(item, list):
            yield item
            yield from _groups(item)


def _next_after(syntax, group) -> set:
    """What can come next where `group` could have been."""
    ways = (way[way.index(_HERE) + 1 :] for way in _written(syntax, group))
    return {way[0] for way in ways if way}


def _one_for_the_other(one: str, other: str) -> bool:
    """Whether a setting of a field of the one kind can be read as one of the other: `NULL` is a type and a value, and
    braces hold a value, an object and a set; but a type is never written as an object or a set is."""
    return one == other or "type" not in (one, other) or "value" in (one, other)


def _numbered(items, places=None) -> list:
    """`items`, each with its place in the text."""
    places = places or itertools.count()
    return [
        _numbered(item, places) if isinstance(item, list) else (next(places), item)
        for item in items
    ]


def _breaks(fields: dict, syntax) -> dict[str, list[str]]:
    """What the first group of `syntax` that breaks X.681 10.12 can be said to break, each with the words and the fields
    that show it, of which those that come first in the text are named; nothing where none does."""
    syntax = _numbered(syntax)
    for group in _groups(syntax):
        if not any(isinstance(item, list) or item[1].startswith("&") for item in group):
            return {"10.12 a": [word for _place, word in group]}
        begins = [item for _place, item in sorted({way[0] for way in _written(group) if way})]
        follow = [item for _place, item in sorted(_next_after(syntax, group))]
        settings = [item for item in follow if item.startswith("&")]
        words = [item for item in begins if not item.startswith("&")]
        alike = [
            [one, other]
            for one in begins
            for other in settings
            if one not in words and _one_for_the_other(fields[one].kind, fields[other].kind)
        ]
        again = [[word] for word in words if word in follow]
        broken = {
            "10.12 b": alike,
            "10.12 c": [words[:1] + settings[:1]] if words and settings else again,
        }
        if any(broken.values()):
            return {rule: shown[0] for rule, shown in broken.items() if shown}
    return {}


def _some_syntax(rng: random.Random):
    """A class's fields and a syntax with each of them once, few words among them, so that some come twice; some begin with
    a field and a group in one group that another field follows."""
    kinds = ("type", "value", "value-set", "object", "object-set")
    names = [f"&f{k}" for k in range(rng.randint(1, 5))]
    fields = {name: types.SimpleNamespace(kind=rng.choice(kinds)) for name in names}
    left, words, spoken = list(names), "ABCDEF", rng.choice((0.4, 0.9))

    def items(depth: int) -> list:
        out: list = []
        for _ in range(rng.randint(1, 3)):
            pick = rng.random()
            if pick < 0.4 and depth < 3:
                out.append(items(depth + 1))
            elif pick < 0.75 and left:
                out += [rng.choice(words)] * (rng.random() < spoken)
                out.append(left.pop(0))
            else:
                out.append(rng.choice(words))
        return out

    around = [[left.pop(0)], left.pop(0)] if len(left) > 2 and rng.random() < 0.2 else []
    syntax = around + items(0)
    if around:
        around[0].append(items(2))
    for name in left:
        syntax.append([rng.choice(words), name])
    return fields, syntax


def test_a_syntax_breaks_what_x681_10_12_says_and_nothing_else():
    """Held to every way of writing it: what a group can begin with, what can follow it, and so which of 10.12 a) to c)
    the first group that breaks one breaks, and which words and fields the refusal names."""
    rng, seen = random.Random(1012), {}
    for _ in range(4000 * _MANY):
        fields, syntax = _some_syntax(rng)
        said, broken = defined_syntax.violation(fields, syntax), _breaks(fields, syntax)
        assert (said is None) == (not broken), (syntax, said, broken)
        rule = said and said.rpartition("(X.681 ")[2][:7]
        named = re.findall(r"&f\d+|\b[A-F]\b", said or "")
        assert rule is None or broken.get(rule) == named, (syntax, said, broken)
        seen[rule] = seen.get(rule, 0) + 1
    assert min(seen.get(rule, 0) for rule in (None, "10.12 a", "10.12 b", "10.12 c")) > 50, seen


def test_what_can_come_after_a_group_is_what_follows_in_some_way_of_writing_the_syntax():
    rng, seen = random.Random(1010), {True: 0, False: 0}

    def places(items, around):
        for index, item in enumerate(items):
            if isinstance(item, list):
                place = defined_syntax.After(items, index, around)
                yield item, place
                yield from places(item, place)

    for _ in range(1500 * _MANY):
        _fields, syntax = _some_syntax(rng)
        for group, place in places(syntax, None):
            follow = _next_after(syntax, group)
            for word in "ABCDEF":
                assert place.can_be(word) == (word in follow), (syntax, group, word)
                seen[word in follow] += 1
    assert min(seen.values()) > 1000, seen


# --- types ---------------------------------------------------------------------------------------------------------------


def test_members_are_told_apart_where_no_two_of_them_show_one_tag():
    rng, seen = random.Random(256), {True: 0, False: 0}
    tags = [Tag(TagClass.CONTEXT, number) for number in range(12)]
    for _ in range(4000 * _MANY):
        run = []
        for _ in range(rng.randint(1, 5)):
            shown = rng.sample(tags, rng.choice((0, 1, 1, 2, 4)))
            shown += [schema._UNNAMED] * (rng.random() < 0.05) + [schema._ANY] * (
                rng.random() < 0.05
            )
            run.append(schema._Shown(shown))
        apart = not any(set(one) & set(other) for one, other in itertools.combinations(run, 2))
        apart = apart and not any(schema._ANY in shown for shown in run)
        assert schema._are_distinct(run) == apart, run
        seen[apart] += 1
    assert min(seen.values()) > 500, seen


def test_a_type_is_told_of_its_parts_once_and_again_when_they_are_others():
    """What a type's parts say, its names, its numbers, the tags it begins with, is kept with the type and with each copy
    of it under another tag or constraint, and not with one that is made of other parts."""
    lowered = compile_module(
        "M DEFINITIONS ::= BEGIN E ::= ENUMERATED {a (5), b (3), ..., c (9)} C ::= CHOICE {a [0] NULL, b [1] NULL} END",
        "x",
    )
    kind, choice = lowered.types["E"], lowered.types["C"]
    asked = []

    def tell():
        asked.append(1)
        return "told"

    for one in (kind, choice):
        asked.clear()
        copy = schema.derived(one, tags=((TagClass.CONTEXT, 7, True),))
        assert [each.told("anything", tell) for each in (one, copy, one)] == ["told"] * 3
        assert len(asked) == 1, one
    # PER's index of each number is by the numbers' order, and a number that is none is refused (X.691 14.1, X.680 20).
    closed = schema.derived(kind, enum_extensible=False)
    assert kind.enum_indices() == {3: 0, 5: 1} == closed.enum_indices()
    assert schema.enumerator_violation(closed, 5) is None
    assert (
        schema.enumerator_violation(closed, 9)
        == "ENUMERATED: 9 names none of its enumerators (X.680 20)"
    )
    kind.enumeration = (("a", 1), ("b", 9))
    assert kind.enum_indices() == {1: 0, 9: 1} and kind.named()["b"] == 9
    kind.enum_extensible = False
    assert schema.enumerator_violation(kind, 9) is None
    assert (
        schema.enumerator_violation(kind, 5)
        == "ENUMERATED: 5 names none of its enumerators (X.680 20)"
    )
    choice.alternatives = choice.alternatives[1:]
    assert schema._shown_tags(schema.Component("x", choice)) == (Tag(TagClass.CONTEXT, 1),)


def test_the_uses_of_a_type_in_a_module_are_told_of_its_parts_together():
    """A definition may be used n times, each under a tag or a constraint of its own: what is looked up in it, its names
    among that, is put in order for the first of them."""
    for body, constraint in (
        ("INTEGER {a (1), b (2)}", "(a | b)"),
        ("BIT STRING {a (1), b (2)}", "(SIZE (4))"),
        ("ENUMERATED {a, b}", "(a)"),
        ("SEQUENCE OF NULL", "(SIZE (4))"),
        ("SET OF NULL", "(SIZE (4))"),
        ("SEQUENCE {a NULL OPTIONAL, b NULL}", "(WITH COMPONENTS {..., a PRESENT})"),
        ("SET {a NULL OPTIONAL, b NULL}", "(WITH COMPONENTS {..., a PRESENT})"),
        ("CHOICE {a NULL, b NULL}", "(WITH COMPONENTS {..., a ABSENT})"),
    ):
        lowered = compile_module(
            f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN T ::= {body} A ::= T {constraint} B ::= [5] T"
            f" C ::= [6] T {constraint} S ::= SEQUENCE {{ x T {constraint}, y [7] T, z A }} END",
            "x",
        )
        held = [lowered.types[name] for name in "TABC"]
        held += [component.type for component in lowered.types["S"].components]
        assert all(kind._made_of for kind in held if "OF" not in body), body
        told = [kind.told("where", object) for kind in held]
        assert len({id(each) for each in told}) == 1, (body, told)


# --- a SET OF's order (X.690 11.6) ---------------------------------------------------------------------------------------


class _Name(str):
    """The name of an item, which counts how often one is compared with another, or put where it can be looked up."""

    gone_through = 0

    def __eq__(self, other):
        _Name.gone_through += 1
        return str.__eq__(self, other)

    def __lt__(self, other):
        _Name.gone_through += 1
        return str.__lt__(self, other)

    def __hash__(self):
        _Name.gone_through += 1
        return str.__hash__(self)


class _Number(int):
    """The number of an item, which counts how often one is put where it can be looked up."""

    def __hash__(self):
        _Name.gone_through += 1
        return int.__hash__(self)


def test_the_items_of_an_enumeration_are_gone_through_once():
    """An enumeration has many uses: what a constraint names, what a value is, whether two enumerations are one. Each goes
    through its items the first time, and no other time, whichever copy of the enumeration is asked of."""
    many = 64
    plain = compile_module("M DEFINITIONS ::= BEGIN E ::= ENUMERATED {a} END", "x").types["E"]

    def items(first: int) -> tuple:
        return tuple((_Name(f"a{k}"), _Number(k)) for k in range(first, first + many))

    def enumeration(**changes):
        return replace(plain, enumeration=items(0), enum_extension=items(many), **changes)

    other = enumeration()
    for what, ask in {
        "its names": lambda kind: kind.named()["a5"],
        "a constraint's value": lambda kind: lower._held_constraint(C.SingleValue(5), kind, "x"),
        "whether a value is an addition": lambda kind: lower._additions(kind)(many + 5),
        "whether it is another enumeration": lambda kind: lower._item_apart(kind, other),
        "whether another enumeration is it": lambda kind: lower._item_apart(other, kind),
        "whether a number is an item's": lambda kind: schema.enumerator_violation(kind, 5),
        "PER's index of an item": lambda kind: kind.enum_indices()[5],
    }.items():
        kind, taken = enumeration(), []
        for each in (kind, kind, schema.derived(kind, tags=((TagClass.CONTEXT, 7, True),))):
            before = _Name.gone_through
            ask(each)
            taken.append(_Name.gone_through - before)
        assert taken[0] >= many and max(taken[1:]) <= 1, (what, taken)


def test_a_set_of_is_in_the_order_of_its_elements_padded_to_one_length():
    """X.690 11.6 compares the elements' encodings as octet strings, the shorter padded with zeros at the end."""
    rng, alike = random.Random(116), 0
    for _ in range(4000 * _MANY):
        octets = [bytes(rng.choices((0, 0, 1, 2), k=rng.randint(0, 5))) for _ in range(4)]
        padded = [each.ljust(5, b"\x00") for each in octets]
        for one, other in itertools.combinations(range(4), 2):
            keys = set_of_key(octets[one]), set_of_key(octets[other])
            assert (keys[0] < keys[1]) == (padded[one] < padded[other]), (
                octets[one],
                octets[other],
            )
            assert (keys[0] == keys[1]) == (padded[one] == padded[other]), (
                octets[one],
                octets[other],
            )
            alike += keys[0] == keys[1] and octets[one] != octets[other]
        falls = [at for at in range(1, 4) if padded[at] < padded[at - 1]]
        assert set_of_order_break(octets) == (falls[0] if falls else None), octets
    assert alike > 100, alike


def test_a_set_of_many_short_elements_beside_a_long_one_takes_memory_for_their_sum():
    """Each was padded to the longest: 2,000 empty strings beside one of 100,000 octets took 200 million of them, on every
    rail that writes the order or holds a value to it."""
    kind = compile_module("M DEFINITIONS ::= BEGIN T ::= SET OF OCTET STRING END", "x").types["T"]
    value = [b"\x01" * 100_000, *[b""] * 2_000]
    rails = {
        "DER": (
            lambda items: encode_tlv(kind.encode(items)),
            lambda data: kind.decode(decode_one(data), strictness=Strictness.DER),
        ),
        "canonical OER": (
            lambda items: oer.encode_oer(kind, items),
            lambda data: oer.decode_oer(kind, data, rules=oer.OerRules.CANONICAL),
        ),
        "canonical PER": (
            lambda items: per.encode_per(kind, items),
            lambda data: per.decode_per(data, kind),
        ),
    }
    for rail, (encode, decode) in rails.items():
        decode(encode([b"\x01", b""]))  # what is made once for a type is no part of it
        tracemalloc.start()
        try:
            data = encode(value)
            written = tracemalloc.get_traced_memory()[1]
            tracemalloc.reset_peak()
            read = decode(data)
            taken = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert max(written, taken) < 40_000_000, (rail, written, taken)
        assert sorted(read) == sorted(value), rail


def test_a_tree_is_put_in_order_in_memory_for_the_sum_of_its_elements_too():
    """`to_der`, which reads a tree of BER with no schema (X.690 11.6)."""
    kind = compile_module("M DEFINITIONS ::= BEGIN T ::= SET OF OCTET STRING END", "x").types["T"]
    ordered = kind.encode([b"\x01" * 100_000, *[b""] * 2_000])
    backwards = schema.Tlv(ordered.tag, children=ordered.children[::-1])
    tracemalloc.start()
    try:
        made = der.to_der(backwards)
        taken = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert taken < 40_000_000, taken
    assert encode_tlv(made) == encode_tlv(ordered) != encode_tlv(backwards)
