"""One verdict and one meaning in any order of the assignments.

A module's definitions say what they say wherever each is written. A front end that reads them in turn finds some of what
one needs not read yet, and what it does then must not show: that it goes on with what it knows, or gives up where a
circle was entered at another place, was seen as a module that compiled in one order of its lines and was refused in
another, or compiled to another type. The rows of each Recommendation's rules are asked in several orders beside them
(`test_asn1_x680` and the three after it); here are modules that no one wrote (`asn1_order_gen`), in one piece, cut in two,
and cut in three of which one is missing, small ones with each of their readings put off in its turn, and those by which a
defect was found.
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import os
import random
import sys

from bcir.asn1 import tool
from bcir.asn1.schema import Asn1Type, resolve
from bcir.frontends.asn1 import compile_module, corpus, lower_modules
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.frontends.asn1.parser import parse_module
from bcir.tests import asn1_expansion_fixtures as ef
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_order_gen as og
from bcir.tests import asn1_subtype_gen as sg
from bcir.tests import asn1_x680_rules, asn1_x681_rules, asn1_x682_rules, asn1_x683_rules
from bcir.tests.asn1_x693_rows import WRITTEN, written

_MANY = 8 if os.environ.get("BCIR_THOROUGH") == "1" else 1
_REFUSED = 0, None  # `_what` of modules that are none


def _called(kind, depth: int = 6) -> list:
    """What XML calls each value in one of `kind` that no identifier names, `depth` types deep: an item of a list, what a
    string contains and what an object tells of an open type (X.680 26.10, X.681 14.12)."""
    kind = resolve(kind)
    out = [getattr(kind, "reference", None)]
    if depth == 0:
        return out
    for of in (getattr(kind, "contains", None), getattr(kind, "element", None)):
        out += [] if of is None else [_called(of, depth - 1)]
    table = getattr(kind, "table", None)
    for row in () if table is None else table.rows:
        cells = (
            (f, row.names[f], _called(v, depth - 1))
            for f, v in row.items()
            if isinstance(v, Asn1Type)
        )
        out.append(sorted(cells))
    parts = getattr(kind, "components", None) or getattr(kind, "alternatives", None) or ()
    return out + [_called(comp.type, depth - 1) for comp in parts]


def _what(texts: list[tuple[str, str]]):
    """What modules that import from one another are: `_REFUSED`, or how much their definitions stand for together (which
    of them is counted something that two ask for is a matter of which asks first), and the meaning of each type by its
    name, with what its parts are called."""
    try:
        lowered = lower_modules({name: parse_module(text, name) for name, text in texts})
    except (Asn1SemanticError, Asn1SyntaxError):
        return _REFUSED
    types = {name: kind for one in lowered.values() for name, kind in one.module.types.items()}
    size = sum(one.size for one in lowered.values())
    return size, {
        name: (lf.meaning(types[name], 6), _called(types[name])) for name in sorted(types)
    }


def _some_of_each(asked: int, refused: int) -> None:
    assert asked / 4 < refused < asked * 3 / 4, (asked, refused)


def test_no_order_of_the_assignments_shows_in_what_a_module_is():
    asked = refused = 0
    for back in (0.05, 0.25):
        for at, gen in enumerate(og.link_modules(150 * _MANY, seed=77, back=back)):
            said = None
            for order in lf.orders(list(gen.lines), 6, random.Random(at)):
                text = gen.module(order)
                what = _what([("M", text)])
                said = what if said is None else said
                assert what == said, (back, at, text)
            asked, refused = asked + 1, refused + (said == _REFUSED)
    _some_of_each(asked, refused)


def test_a_module_cut_in_two_is_what_it_is_in_one_piece():
    """The modules import from each other, or name each other without that (X.680 13.17), so that neither can be read before
    the other is. Where they are none, one of them is told what is wrong with it, and not only that the other is refused.
    What they stand for together is as much in every order, whichever way they name each other, and is what it is in one
    piece, but for an actual that one hands to a template of the other: the two read that each for itself."""
    asked = refused = more = 0
    for at, gen in enumerate(og.link_modules(200 * _MANY, seed=122)):
        rng, names = random.Random(at), list(gen.lines)
        whole, said = _what([("M", gen.module())])
        first, sizes = {name for name in names if rng.random() < 0.5}, set()
        for turn, order in enumerate(lf.orders(names, 4, rng)[:4]):
            two = gen.cut(first, order, named=turn % 2 == 1)
            two = two[::-1] if turn % 2 else two
            size, what = _what(two)
            sizes.add(size)
            assert what == said, (at, turn, *(text for _, text in two))
            if turn < 2:
                rows = corpus.census([corpus.Module("s", *each) for each in two], ["s"])
                stages = {row.get("stage") for row in rows.values()}
                assert (stages == {None}) == bool(size), (at, turn, rows)
                assert stages == {None} or stages & {"parse", "lower"}, (at, turn, rows)
        assert len(sizes) == 1 and whole <= size <= 2 * whole, (at, whole, sizes)
        asked, refused, more = asked + 1, refused + (not size), more + (size > whole)
    _some_of_each(asked, refused)
    assert 0 < more < asked / 10, (more, asked)


def _a_share(share: float, seed: int):
    """For `_put_off`: `share` of them, by chance."""
    rng = random.Random(seed)
    return lambda number: rng.random() < share


@contextlib.contextmanager
def _put_off(waits):
    """While modules are read, what may have to wait for something waits once, for nothing, if `waits` says so of its number
    among all that was come to. (Not a type that an object has: it may turn out that it has none, X.681 15.13, so nobody
    asks for it early but who cannot do without.) What is put off is read inside the question that comes to it, some calls
    deeper than in its turn, so the 64 instances in one another that the front end allows are given twice the calls that
    this Python allows them as a rule. What was come to is what this gives."""
    lowering = importlib.import_module("bcir.frontends.asn1.lower")
    met, cls = {}, lowering.Lowerer
    tried, read_type = cls._tried, cls._type
    nothing = lowering._Unit("nothing", done=True)

    def wait_once(unit) -> None:
        if unit not in met:
            met[unit] = len(met)
            assert len(met) < 10_000, "a module of a few lines whose reading has no end"
            if waits(met[unit]):
                raise lowering._Wait(nothing, "")

    def first_put_off(self, unit, what) -> bool:
        def then() -> None:
            wait_once(unit)
            what()

        return tried(self, unit, then)

    def type_put_off(self, *given):
        if self._building and "&" not in self._building[-1].name:
            wait_once(self._building[-1])
        return read_type(self, *given)

    calls = sys.getrecursionlimit()
    cls._tried, cls._type = first_put_off, type_put_off
    sys.setrecursionlimit(2 * calls)
    try:
        yield met
    finally:
        cls._tried, cls._type = tried, read_type
        sys.setrecursionlimit(calls)


def _drawn_modules():
    """Modules of each kind that these tests draw, and the rules' own of more than one assignment, each as the names and the
    texts of a set."""
    for rules in (asn1_x680_rules, asn1_x681_rules, asn1_x682_rules, asn1_x683_rules):
        yield from ([module] for module in rules.modules() if module[1].count("::=") > 2)
    for rules in (asn1_x681_rules, asn1_x682_rules, asn1_x683_rules):
        yield from (list(modules) for _, modules in rules.SETS)
    many = 60 * _MANY
    yield from ([module] for module in lf.modules(many // 3, 77))
    yield from ([module] for module in lf.object_modules(many, 77))
    yield from ([(m.name, m.text) for m in modules] for modules, _ in lf.template_modules(many, 77))
    yield from ([("M", text)] for text, _ in lf.ring_modules(many, 77))
    for drawn in (sg.subtype_modules, sg.string_modules, sg.related_modules):
        yield from ([("M", gen.text)] for gen in drawn(many, 77))
    yield from ([("M", gen.module())] for gen in og.link_modules(5 * many, seed=78))


def test_what_waits_without_need_is_what_it_is_at_once():
    """What is still to be read when something else asks for it is a matter of the order, and of which definitions there
    are: a module in which it matters is hard to come by. Here it is drawn what that is, for modules that need no such
    thing, and nothing shows but in which of several mistakes is told."""
    asked = refused = 0
    for at, texts in enumerate(_drawn_modules()):
        said = _what(texts)
        for share in (0.4 if at % 2 else 1.0,) if _MANY == 1 else (0.2, 0.4, 0.7, 1.0):
            with _put_off(_a_share(share, at)):
                assert _what(texts) == said, (at, share, *(text for _, text in texts))
        asked, refused = asked + 1, refused + (said == _REFUSED)
    _some_of_each(asked, refused)


def test_a_type_is_called_what_it_is_written_as_in_every_order():
    """X.680 26.10, X.681 14.10, 14.12, 15.6: what XML calls an item of a list, what a string contains and what an object
    tells is said where it is written, whether what that names is read by then or not."""
    names = ["" if name == "INTEGER" else name.lstrip("_") for _, _, name in WRITTEN]
    for at, order in enumerate(lf.orders(written(), 40 * _MANY, random.Random(0))):
        with _put_off(_a_share((0.0, 0.4, 1.0)[at % 3], at)):
            types = compile_module(og.wrapped("\n".join(order)), "names").module.types
        parts = [resolve(alt.type).reference for alt in types["T"].alternatives]
        assert parts == [name for name in names for _ in "ls"], (at, order, parts)
        rows = types["U"].components[1].type.table.rows
        assert [row.names["&V"] for row in rows] == names, (at, order, rows)


def test_each_reading_may_have_to_wait():
    """The same of small modules that take from one another, with each of their readings the one that waits."""
    sets = [
        (what, [(name, ef.module(lines, name)) for name, (_, lines) in modules.items()])
        for what, modules in (*ef.TOGETHER.items(), *ef.TAKEN.items())
    ]
    for rules in (asn1_x681_rules, asn1_x682_rules, asn1_x683_rules):
        sets += [(what, list(modules)) for what, modules in rules.SETS]
    seen = 0
    for what, texts in sets:
        said = _what(texts)
        assert said != _REFUSED, what
        with _put_off(lambda number: False) as met:
            assert _what(texts) == said, what
        for one in range(len(met)):
            with _put_off(one.__eq__):
                assert _what(texts) == said, (what, one)
        seen += len(met)
    assert seen > 600, seen


def test_an_actual_that_leads_back_is_read_once():
    """A type that is written in place as an actual is read by the module that writes it, once the template asks for it, which
    another module may have. It may lead back to the type that has the instance, and is asked for again then, while it is
    read. The modules are what the one is that has all of it, in every order of the assignments and whatever is put off,
    and they stand for as much."""
    asked = refused = 0
    for at, gen in enumerate(og.actual_modules(120 * _MANY, seed=7)):
        rng, sizes = random.Random(at), set()
        _, said = _what([("M", gen.module())])
        for turn, order in enumerate(lf.orders(list(gen.lines), 3, rng)[:3]):
            two = gen.two(order, named=turn % 2 == 1)
            two = two[::-1] if turn % 2 else two
            size, what = _what(two)
            sizes.add(size)
            assert what == said, (at, turn, gen.module(), *(text for _, text in two))
            share = rng.choice((0.3, 0.6, 1.0))
            with _put_off(_a_share(share, at)):
                assert _what(two) == (size, what), (at, turn, share, *(text for _, text in two))
        assert len(sizes) == 1, (at, sizes, *(text for _, text in gen.two()))
        asked, refused = asked + 1, refused + (said is None)
    _some_of_each(asked, refused)


def test_what_two_modules_miss_of_a_third_is_no_matter_of_their_order():
    """Some of the definitions are in a module that is not at hand, which the two import from, or only name. They are read
    without it: a type or a value that needs what it has is refused, and an object, a set or a class that does is passed
    over, unless a type or a value needs that. So it is in every order, and what is left means the same in each."""
    seen = collections.Counter()
    for at, gen in enumerate(og.link_modules(250 * _MANY, seed=140, back=0.1)):
        rng, names = random.Random(at), list(gen.lines)
        gone = rng.sample(names, min(len(names), rng.randint(1, 3)))
        first, said = {name for name in names if rng.random() < 0.5}, None
        for turn, order in enumerate(lf.orders(names, 4, rng)[:4]):
            two = gen.cut(first, order, named=turn % 2 == 1, gone=gone)
            two = two[::-1] if turn % 2 else two
            given, lowered = [corpus.Module("s", *each) for each in two], {}
            rows = corpus.census(given, ["s"], lowered, absent=True)
            what = {name: rows[f"s/{name}"]["status"] for name in "MN"}, _what(two)
            said = what if said is None else said
            assert what == said, (at, turn, *(text for _, text in two))
            assert (said[1] == _REFUSED) == ("refused" in said[0].values()), (at, turn, said[0])
        seen[sum(status == "refused" for status in said[0].values())] += 1
    assert min(seen[refused] for refused in range(3)) > sum(seen.values()) / 10, seen


def test_a_default_is_read_by_the_type_that_it_is_of():
    """R's own component is of a list of R. Where the list was read first, R had to be built while the list was, and the
    DEFAULT of its component was read as if of a type that is not told yet: `{}` as a record of nothing, and no list."""
    lines = "L ::= SEQUENCE OF R", "R ::= SEQUENCE { n INTEGER, kids L DEFAULT {} }"
    octets = {"der": "3003800101", "coer": "000101", "uper": "008080", "cjer": b'{"n":1}'.hex()}
    for order in (lines, lines[::-1]):
        text = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n" + "\n".join(order) + "\nEND"
        kind = compile_module(text, "default").module.types["R"]
        for rule, wanted in octets.items():
            for value in ({"n": 1}, {"n": 1, "kids": []}):
                assert tool.encode(kind, value, rule).hex() == wanted, (rule, order)
            assert tool.decode(kind, bytes.fromhex(wanted), rule) == {"n": 1, "kids": []}, rule
        value = {"n": 1, "kids": [{"n": 2, "kids": []}]}
        for rule in octets:
            assert tool.decode(kind, tool.encode(kind, value, rule), rule) == value, (rule, order)


#: Definitions that lead back to themselves, with the number of types that they make, or where one of them needs itself
#: before it is anything, words of the refusal: which definition that is said of is the one that was asked for first.
_NO_END = "the DEFAULT is defined in terms of itself (X.680 3.8.61)"
_NEEDED = "needs what the field has for its own definition (X.681 11.2, 12.2)"
CIRCLES = (
    # a value of a type in a constraint on that type: it is read by what the type is, and held to the constraint later
    ("N ::= INTEGER (0..top)\ntop N ::= 5", 1),
    ("N ::= INTEGER (0..top)\ntop N ::= 5\nQ ::= SEQUENCE { n N DEFAULT top, q Q OPTIONAL }", 2),
    ("A ::= SEQUENCE { b B OPTIONAL } (v)\nB ::= SEQUENCE { a A OPTIONAL }\nv A ::= {b {}}", 2),
    ("A ::= SEQUENCE { b B OPTIONAL }\nB ::= SEQUENCE { a A OPTIONAL, n INTEGER } ({n 1} | {a {}, n 2})", 2),
    # a value of a type that has to be read for the type to be one
    ("E ::= ENUMERATED { a (n) }\nn INTEGER ::= m\nm INTEGER (0..n) ::= 1", 1),
    ("v INTEGER ::= w\nw INTEGER ::= v\nN ::= INTEGER (0..v)", "is defined in terms of itself (X.680 16.2)"),
    # a DEFAULT that has another of its kind in it, for ever or not
    ("Q ::= SEQUENCE { a R DEFAULT {} }\nR ::= SEQUENCE { b Q DEFAULT {} }", _NO_END),
    ("Q ::= SEQUENCE { a R DEFAULT {} }\nR ::= SEQUENCE { b Q OPTIONAL }", 2),
    ("L ::= SEQUENCE OF Q\nQ ::= SEQUENCE { a L DEFAULT {}, b L DEFAULT {{a {}}} }", _NO_END),
    # an object with something of the type that uses it, or an object set that is the table of one
    ("K ::= CLASS { &n INTEGER, &T }\nS K ::= {{&n 1, &T Q}}\nQ ::= SEQUENCE { n K.&n ({S}), t K.&T ({S}{@n}) OPTIONAL }", 1),
    ("K ::= CLASS { &n INTEGER, &v Q }\no K ::= {&n 5, &v {a 1}}\nQ ::= SEQUENCE { a INTEGER, b INTEGER DEFAULT o.&n }", 1),
    ("K ::= CLASS { &v Q }\no K ::= {&v {a 1}}\nQ ::= SEQUENCE { a INTEGER, b Q DEFAULT o.&v }", _NO_END),
    ("K ::= CLASS { &n INTEGER, &v Q }\nS K ::= {{&n 1, &v {n 1}}}\nQ ::= SEQUENCE { n K.&n ({S}) }", _NEEDED),
    # an instance for the type that has the instance in it, or for a value of that type
    ("P {X, INTEGER : d} ::= SEQUENCE { x X OPTIONAL, y INTEGER (0..d) }\nQ ::= SEQUENCE { p P {Q, 3} OPTIONAL }", 1),
    ("P {X, X : d} ::= SEQUENCE { x X DEFAULT d }\nQ ::= SEQUENCE { p P {Q, {}} OPTIONAL }", 1),
    ("P {X, X : d} ::= SEQUENCE { x X DEFAULT d }\nQ ::= SEQUENCE { p P {Q, {}} DEFAULT {} }", _NO_END),
    # an instance that is an object's type, for an object with something of the type that has the instance in it
    ("K ::= CLASS { &T, &u Q OPTIONAL }\no K ::= {&T BOOLEAN, &u {n 1}}\nP {K : x} ::= x.&T\n"
     "Q ::= SEQUENCE { n INTEGER, p [1] P {o} OPTIONAL }", "needs what the field has for its own definition (X.681 11.2, 12.2)"),
    ("K ::= CLASS { &T }\nL ::= CLASS { &n INTEGER, &u Q }\no K ::= {&T CHOICE { n NULL }}\nq L ::= {&n 5, &u {n 1}}\n"
     "P {K : x, INTEGER : v} ::= x.&T (CONSTRAINED BY {INTEGER : v})\nA ::= P {o, q.&n}\n"
     "Q ::= SEQUENCE { n INTEGER, a [1] A OPTIONAL }", 2),
    # what a value is held to by its type, where that is there only later: what it may be of, and which additions it has
    ("N ::= INTEGER (CONSTRAINED BY {ENUMERATED {a (5)} : top})\ntop N ::= 5",
     "'top' is a value of INTEGER, which is none of ENUMERATED (X.680 C.6.1)"),
    ("K ::= CLASS { &n INTEGER, &s Q }\no K ::= {&n 5, &s {a 1, b 5}}\n"
     "Q ::= SEQUENCE { a INTEGER, ..., m INTEGER, b INTEGER DEFAULT o.&n }", 1),
    ("K ::= CLASS { &n INTEGER, &s Q }\no K ::= {&n 5, &s {a 1, b 6}}\n"
     "Q ::= SEQUENCE { a INTEGER, ..., m INTEGER, b INTEGER DEFAULT o.&n }",
     "extension addition 'b' is present without 'm', a mandatory one before it (X.680 25.15)"),
    ("Q ::= SEQUENCE { a INTEGER, ..., m INTEGER, b SEQUENCE OF N DEFAULT {5} }\n"
     "N ::= INTEGER (CONSTRAINED BY {Q : {a 1, b {5}}})", 2),
    # an open type's value of a type that a DEFAULT of its own kind is part of
    ("K ::= CLASS { &id INTEGER, &T }\nS K ::= {{&id 1, &T BOOLEAN} | {&id 2, &T INTEGER}}\n"
     "Q ::= SEQUENCE { id K.&id ({S}), v SEQUENCE OF K.&T ({S}{@id}) DEFAULT {N : 5} }\n"
     "N ::= INTEGER (CONSTRAINED BY {K.&T : R : {a 1}})\nR ::= SEQUENCE { a INTEGER, q Q OPTIONAL }", 3),
    # an open type that is given its type twice, of which it is asked whether that is one while a DEFAULT is encoded
    ("K ::= CLASS { &T }\nQ ::= SEQUENCE { o K.&T DEFAULT R : {v BOOLEAN : TRUE}, q Q OPTIONAL }\n"
     "R ::= SEQUENCE { v K.&T (SEQUENCE OF Q) (SEQUENCE OF Q) }", 2),
    ("K ::= CLASS { &T }\nQ ::= SEQUENCE { o K.&T DEFAULT R : {v BOOLEAN : TRUE}, a A OPTIONAL }\nA ::= SEQUENCE { q Q }\n"
     "R ::= SEQUENCE { v K.&T (SEQUENCE OF Q) (SEQUENCE OF A) }", 3),
    ("K ::= CLASS { &k INTEGER, &T }\nS K ::= {{&k 5, &T SEQUENCE OF Q} | {&k 5, &T SEQUENCE OF A} | {&k 6, &T NULL}}\n"
     "Q ::= SEQUENCE { o K.&T DEFAULT R : {k 5, v BOOLEAN : TRUE}, a A OPTIONAL }\nA ::= SEQUENCE { q Q }\n"
     "R ::= SEQUENCE { k K.&k ({S}), v K.&T ({S}{@k}) }", 3),
)  # fmt: skip


def test_a_way_back_of_any_length_leads_where_a_short_one_does():
    """What leads back to itself along a chain of definitions (`LONG_WAYS`) is what a short chain leads back to, in any order:
    how many definitions there are on the way says nothing."""
    for what in og.LONG_WAYS:
        for many in (2, 70):
            lines, said = og.long_way(what, many), set()
            shuffled = random.Random(what).sample(lines, len(lines))
            for order in (lines, lines[::-1], lines[::2] + lines[1::2], shuffled):
                types = compile_module(og.wrapped("\n".join(order)), "way").module.types
                said.add(repr([lf.meaning(types[name], 5) for name in ("A0", "A1", "Z")]))
            assert len(said) == 1, (what, many)


def test_a_circle_is_told_as_one_wherever_it_is_entered():
    for body, wanted in CIRCLES:
        said = set()
        for lines in lf.orders(body.split("\n"), 120, random.Random(0)):
            text = og.wrapped("\n".join(lines))
            try:
                types = compile_module(text, "circle").module.types
            except Asn1SemanticError as refusal:
                assert isinstance(wanted, str) and wanted in str(refusal), (lines, str(refusal))
                continue
            assert len(types) == wanted, lines
            said.add(repr({name: lf.meaning(types[name], 6) for name in sorted(types)}))
        assert len(said) == isinstance(wanted, int), body
