"""X.681 (02/2021) as the front end reads it: information object classes, objects and object sets, and what a type is
given by them.

`asn1_x681_rules` states the rules by clause, each as a module and its verdict, and `test_cpp_asn1_front` and
`test_cpp_asn1_lower` hold the C++ twin to the same modules. A verdict says nothing of what a legal module means, so
the rest of this file does: which objects a set has, what an object that leaves a field out has there, what each form
of information from objects denotes, which rows a table constraint selects by, whatever order the definitions come in,
and what the checker and the generator make of the columns. The expected values are worked by hand from the clauses, and
the C++ twin is held to the oracle over the modules they are worked for as well (`worked`).
"""

from __future__ import annotations

import importlib
import itertools
import random
from decimal import Decimal

from bcir.asn1 import constraints as c
from bcir.asn1 import oer, per
from bcir.asn1.admit import violations
from bcir.asn1.codec import NULL, Oid, Strictness, decode_one
from bcir.asn1.generate import GenerationRefused, random_value
from bcir.asn1.schema import Contained, ObjectSetTable, OpenType, Primitive, resolve
from bcir.asn1.tlv import encode_tlv
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1 import corpus as front_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_x680_values as x680
from bcir.tests import asn1_x681_rules as x681

_LOWER = importlib.import_module("bcir.frontends.asn1.lower")
A, E = "AUTOMATIC TAGS", "EXPLICIT TAGS"
#: The text of every module `_types` compiled, in order.
_COMPILED: dict[str, None] = {}


def _types(body: str, tags: str = A) -> dict:
    text = x681.module(body, tags)
    _COMPILED[text] = None
    return compile_module(text, "x681").module.types


def worked() -> list[tuple[str, str]]:
    """The modules whose meaning the tests of this file work out, by name, for a parity test: all that `_types` compiles
    for them. The tables of `asn1_x681_rules` and the generated modules go to the parity tests themselves."""
    for name, test in list(globals().items()):
        if name.startswith("test_") and name not in _BY_TABLE:
            test()
    return [(f"X.681 worked ({k})", text) for k, text in enumerate(_COMPILED)]


#: The tests over the tables, which no other module is compiled for.
_BY_TABLE = (
    "test_each_rule_gives_its_verdict",
    "test_a_module_of_each_rule_prints_as_it_rereads",
    "test_no_order_of_the_assignments_makes_a_module_legal_or_not",
    "test_modules_say_one_thing_in_any_order",
    "test_modules_that_are_none_are_refused_in_any_order",
    "test_what_is_not_at_hand_is_missed_where_it_is_needed",
    "test_modules_without_a_third_are_read_as_far_as_they_need_none",
    "test_generated_modules_say_one_thing_in_any_order",
)


def _component(body: str, name: str = "x", tags: str = A):
    """The type of the component `name` of the module's type T."""
    return next(comp.type for comp in _types(body, tags)["T"].components if comp.name == name)


def _verdict(text: str) -> str | None:
    """The refusal of the module `text`, by a named error, or None where it compiles."""
    try:
        compile_module(text, "x681")
    except (Asn1SyntaxError, Asn1SemanticError) as refusal:
        return str(refusal)
    return None


def test_each_rule_gives_its_verdict():
    clauses = set()
    for clause, text, words in x681.rules():
        refusal = _verdict(text)
        assert (refusal is None) == (words is None), (clause, text, refusal)
        assert words is None or words in refusal, (clause, text, refusal)
        clauses.add(clause)
    assert len(clauses) >= 70, len(clauses)  # the tables, not an empty one


def test_a_module_of_each_rule_prints_as_it_rereads():
    read = 0
    for clause, text, _words in x681.rules():
        try:
            module = parse_module(text, "x681")
        except Asn1SyntaxError:
            continue
        read += 1
        printed = print_module(module)
        assert parse_module(printed, "x681") == module, (clause, printed)
    assert read >= 170, read


def test_no_order_of_the_assignments_makes_a_module_legal_or_not():
    asked = 0
    for clause, text, said, wanted in lf.in_other_orders(x681.rules(), seed=681):
        assert said == wanted, (clause, text)
        asked += 1
    assert asked >= 500, asked


#: What a set has, by its notation: the identifiers of its objects and whether a peer may use another. `a` to `d` have
#: the identifiers 1 to 4, R is {a, ...} and N is {...}.
_SETS = (
    ("a | b", (1, 2), False),
    ("b | a", (2, 1), False),
    ("a, ...", (1,), True),
    # 12.3: the additions are objects of the set
    ("a, ..., b | c", (1, 2, 3), True),
    ("...", (), True),
    ("..., a", (1,), True),
    # an object is one object however often, and in whatever words, it is written
    ("a | a | {&id 1}", (1,), False),
    # 12.5: a set that a set is defined with gives it its extensions, and that it is extensible
    ("R", (1,), True),
    ("(R)", (1,), True),
    ("R | b", (1, 2), True),
    ("N | a", (1,), True),
    # 12.4: X.680 50's arithmetic, `^` before `|` and EXCEPT before both, and extensible where any set in it is
    ("(a | b | c) ^ (b | c | d)", (2, 3), False),
    ("a UNION b INTERSECTION (b | c)", (1, 2), False),
    ("(a | b) EXCEPT a", (2,), False),
    ("a | b EXCEPT a", (1, 2), False),
    ("(a | b) EXCEPT R", (2,), True),
    ("a ^ R", (1,), True),
    ("R ^ b, ..., c", (3,), True),
)


def test_a_set_has_the_objects_its_notation_gives_it():
    base = (
        "KLS ::= CLASS { &id INTEGER UNIQUE }\na KLS ::= {&id 1}\nb KLS ::= {&id 2}\nc KLS ::= {&id 3}\n"
        "d KLS ::= {&id 4}\nR KLS ::= {a, ...}\nN KLS ::= {...}\n"
    )
    for text, ids, extensible in _SETS:
        named = _component(f"{base}S KLS ::= {{{text}}}\nT ::= SEQUENCE {{ x KLS.&id ({{S}}) }}")
        assert (named.table_values, named.table_extensible) == (ids, extensible), text
        # and a table constraint takes the notation where it takes the set's name (X.682 10.3)
        written = _component(f"{base}T ::= SEQUENCE {{ x KLS.&id ({{{text}}}) }}")
        assert (written.table_values, written.table_extensible) == (ids, extensible), text
    # 15.3: the objects of a set taken from objects may have others beside them where the set they are taken from may
    # have, or one of theirs may; and so along each link on the way there
    linked = (
        f"{base}HAS ::= CLASS {{ &H HAS OPTIONAL, &K KLS OPTIONAL }}\nin HAS ::= {{ &K {{b}} }}\n"
    )
    for objects, link, ids, extensible in (
        ("{&K {a}}", "", (1,), False),
        ("{&K {a}}, ...", "", (1,), True),
        ("{&K {a, ...}}", "", (1,), True),
        ("{&K {a}} | {&K {b, ...}}", "", (1, 2), True),
        ("{&H {in}}", "&H.", (2,), False),
        ("{&H {in}}, ...", "&H.", (2,), True),
        ("{&H {in, ...}}", "&H.", (2,), True),
        ("{&H {in | {&K {a, ...}}}}", "&H.", (2, 1), True),
    ):
        text = f"{linked}From HAS ::= {{{objects}}}\nT ::= SEQUENCE {{ x KLS.&id ({{From.{link}&K}}) }}"
        found = _component(text)
        assert (found.table_values, found.table_extensible) == (ids, extensible), (objects, link)
        values = _component(
            f"{linked}From HAS ::= {{{objects}}}\nT ::= SEQUENCE {{ x From.{link}&K.&id }}"
        )
        assert (values.table_values, values.table_extensible) == (ids, extensible), (objects, link)


#: A class with a DEFAULT of every kind of field, an object that gives it nothing and one that gives it everything.
_DEFAULTS = """SMALL ::= CLASS { &n INTEGER, &s INTEGER OPTIONAL }
KLS ::= CLASS { &id INTEGER UNIQUE, &T DEFAULT BOOLEAN, &f INTEGER DEFAULT 5, &v &T DEFAULT TRUE,
  &Fs INTEGER DEFAULT {1 | 2}, &Vs &T DEFAULT {FALSE}, &o SMALL DEFAULT {&n 7}, &O SMALL DEFAULT {{&n 8} | {&n 9}},
  &x INTEGER OPTIONAL }
a KLS ::= {&id 1}
b KLS ::= {&id 2, &T INTEGER, &f 6, &v 11, &Fs {3}, &Vs {12 | 13}, &o {&n 14, &s 17}, &O {{&n 15}}, &x 16}
S KLS ::= {a | b}
"""


def test_a_field_an_object_leaves_out_has_its_default_there():
    """9.5 to 9.12: the associated table has the DEFAULT in the row of the object that says nothing."""
    one, three = c.SingleValue(1), c.SingleValue(3)
    for field, cells in (
        ("&f", (5, 6)),
        ("&Fs", (c.Union((one, c.SingleValue(2))), three)),
        ("&o.&n", (7, 14)),
        ("&O.&n", (8, 9, 15)),
        ("&x", (16,)),  # OPTIONAL without one: the row has no cell there
        ("&o.&s", (17,)),  # nor where it is the linked object that has none
    ):
        body = f"T ::= SEQUENCE {{ id KLS.&id ({{S}}), x KLS.{field} ({{S}}{{@id}}) }}"
        kind = _component(_DEFAULTS + body)
        assert kind.table_values == kind.table_relation.table.column(field) == cells, field
    kind = _component(_DEFAULTS + "T ::= SEQUENCE { id KLS.&id ({S}), x KLS.&T ({S}{@id}) }")
    assert [row["&T"].name for row in kind.table.rows] == ["BOOLEAN", "INTEGER"]
    for field, cells in (
        ("&v", (True, 11)),
        ("&Vs", (c.SingleValue(False), c.Union((c.SingleValue(12), c.SingleValue(13))))),
    ):
        kind = _component(
            f"{_DEFAULTS}T ::= SEQUENCE {{ id KLS.&id ({{S}}), x KLS.{field} ({{S}}{{@id}}) }}"
        )
        # 14.4: the type of a variable-type field is an open type, whose row says the type and the value
        assert (kind.field, kind.value_field) == ("&T", field)
        assert [(row["&T"].name, row[field]) for row in kind.table.rows] == [
            ("BOOLEAN", cells[0]),
            ("INTEGER", cells[1]),
        ], field


def test_a_defined_syntax_sets_what_its_words_say():
    """10.5 to 10.12: the words of a class's syntax, an optional group there or not, and the settings in between."""
    body = (
        "KLS ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL, &n INTEGER OPTIONAL, &m INTEGER OPTIONAL }\n"
        "  WITH SYNTAX { &id [OF KIND &T] [, &n [AND &m]] }\n"
        "S KLS ::= { {1} | {2 OF KIND BOOLEAN} | {3, 4} | {5 OF KIND NULL, 6 AND 7} }\n"
        "T ::= SEQUENCE { id KLS.&id ({S}), x KLS.&T ({S}{@id}), n KLS.&n ({S}{@id}), m KLS.&m ({S}{@id}) }"
    )
    rows = _component(body).table.rows
    assert [{k: getattr(v, "name", v) for k, v in row.items()} for row in rows] == [
        {"&id": 1},
        {"&id": 2, "&T": "BOOLEAN"},
        {"&id": 3, "&n": 4},
        {"&id": 5, "&T": "NULL", "&n": 6, "&m": 7},
    ]


def _default(body: str, governor: str, value: str):
    return (
        _types(f"{body}\nT ::= SEQUENCE {{ x {governor} DEFAULT {value} }}")["T"]
        .components[0]
        .default
    )


def test_what_an_object_gives_is_the_value_the_type_or_the_object_it_has():
    """15, Table 1, over `asn1_x681_rules`' class with a field of every kind."""
    full = x681._ALL
    for governor, value, denoted in (
        ("INTEGER", "full.&f", 1),
        ("IA5String", "full.&v", "abc"),
        ("INTEGER", "full.&o.&n", 5),
    ):
        assert _default(full, governor, value) == denoted, value
    # an object it has, and the sets
    assert _default(full + "s SMALL ::= full.&o", "INTEGER", "s.&n") == 5
    for text, values in (
        ("full.&Fs", {1, 2}),
        ("full.&Os.&n", {6, 7}),
        ("full.&Os.&m", {8}),
        ("Full.&f", {1}),
        ("Full.&Fs", {1, 2}),
        ("Full.&o.&n", {5}),
        ("Full.&Os.&n", {6, 7}),
        ("Both.&Os.&n", {6, 7}),  # 15.10: the union of what each object has, one of them nothing
    ):
        for body in (
            f"V INTEGER ::= {{{text}}}",
            f"V ::= {text}",
        ):  # a value set, and a type (15.6)
            kind = _types(f"{full}{body}")["V"]
            taken = {n for n in range(10) if not violations(kind, n)}
            assert taken == values, (body, taken)
            assert isinstance(kind, Primitive) and kind.name == "INTEGER", body
    # 15.9: and of a set a peer may use another object of, any value
    assert not violations(_types(full + "V INTEGER ::= {Later.&f | 3}")["V"], 9)
    # the type an object has is that type, and no open one
    assert _types(full + "V ::= full.&T")["V"].name == "IA5String"


def test_a_value_set_from_objects_is_no_constraint_an_encoding_sees():
    """15.7, 15.8 make it a table constraint, and those are invisible to PER and OER (X.691 10.3.4, X.696 8.2.1)."""
    kind = _types(x681._ALL + "V INTEGER ::= {Full.&Fs}")["V"]
    assert per.encode_per(kind, 1).hex() == "0101"
    assert oer.encode_oer(kind, 1).hex() == "0101"
    same = _types(x681._ALL + "V INTEGER ::= {1 | 2}")["V"]
    assert per.encode_per(same, 2).hex() == "80" and oer.encode_oer(same, 2).hex() == "02"


_REACHED = """KLS ::= CLASS { &id INTEGER UNIQUE, &T }
S KLS ::= { a | b }
a KLS ::= { &id 1, &T T }
b KLS ::= { &id 2, &T INTEGER }
"""


def test_a_table_is_whole_whichever_type_is_read_first():
    """A set that is reached from the type of one of its own objects, as RFC 5652's content types are: every type that
    names it has every row, whatever order the module's assignments come in."""
    body = "SEQUENCE { id KLS.&id ({S}), x KLS.&T ({S}{@id}) }"
    lines = _REACHED.strip().split("\n") + [f"T ::= {body}", f"U ::= {body}"]
    orders = 0
    for order in itertools.permutations(lines[1:]):
        types = _types("\n".join((lines[0], *order)))
        orders += 1
        for name in ("T", "U"):
            ids, open_type = (comp.type for comp in types[name].components)
            assert set(ids.table_values) == {1, 2}, order
            assert [set(row) for row in open_type.table.rows] == [{"&id", "&T"}] * 2, order
            selected = open_type.resolve({("id",): 1})
            assert selected.resolved() is types["T"], order
    assert orders == 120
    # and what it holds is written and read through itself: T of T of 7
    kind = _types("\n".join(lines))["T"]
    value = {"id": 1, "x": Contained({"id": 2, "x": Contained(7)})}
    octets = encode_tlv(kind.encode(value))
    inner = "3008" + "800102" + "a103020107"
    assert octets.hex() == "300f" + "800101" + "a10a" + inner
    read = kind.decode(decode_one(octets), strictness=Strictness.DER)
    # what an open type holds is octets, and beside them the value they are of the type its row has
    assert read["x"].hex() == inner and read["x.resolved"]["x.resolved"] == 7
    assert violations(kind, read) == violations(kind, value) == []


def test_an_object_has_a_recursive_type_under_any_name():
    """The type an object sets may be a name for one that contains itself, still being built when the object is read:
    its row has that type, in every order."""
    lines = (
        "A ::= SEQUENCE { b B OPTIONAL }",
        "B ::= AA",
        "AA ::= A",
        "o KLS ::= { &id 1, &T B }",
        "T ::= SEQUENCE { id KLS.&id ({S}), x KLS.&T ({S}{@id}) }",
    )
    for order in itertools.permutations(lines):
        head = "KLS ::= CLASS { &id INTEGER UNIQUE, &T }\nS KLS ::= { o }\n"
        types = _types(head + "\n".join(order))
        selected = types["T"].components[1].type.resolve({("id",): 1})
        assert selected is not None and resolve(selected) is resolve(types["A"]), order


def test_modules_say_one_thing_in_any_order():
    """Names in capitals, classes handed on and namesakes, over every order of the modules they are in: one meaning,
    and the one the module says."""
    seen = {}
    for what, modules in x681.SETS:
        found = set()
        for order in itertools.permutations(modules):
            lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
            found.add("\n".join(front_corpus.type_inventory(lowered["Mine"])))
            seen[what] = lowered
        assert len(found) == 1, (what, found)
    assert len(seen) == len(x681.SETS) >= 15
    for what in (
        "a class handed on",
        "a class handed on under names that cross",
        "a class handed on twice",
    ):
        ids, open_type = (comp.type for comp in seen[what]["Mine"].module.types["T"].components)
        assert ids.table_values == (5,) and open_type.resolve({("i",): 5}).name == "NULL", what
    # the type of the class's field is their INTEGER (0..7); an object's type is of the module that writes the object
    ids, open_type = (comp.type for comp in seen["namesakes"]["Mine"].module.types["T"].components)
    assert ids.constraint == c.ValueRange(0, 7), ids.constraint
    assert open_type.resolve({("i",): 1}).name == "INTEGER"  # theirs
    assert open_type.resolve({("i",): 2}).name == "BOOLEAN"  # mine
    for name in "TU":
        kind = seen["a template given a class"]["Mine"].module.types[name].components[0].type
        assert (kind.name, kind.constraint) == ("INTEGER", c.ValueRange(0, 7)), name


def test_modules_that_are_none_are_refused_in_any_order():
    """X.681 9.2, 9.8 b and 11.7 between modules: what each of a set's modules is refused with, or that it is not,
    over every order they are read in."""
    for what, modules, words in x681.NO_SETS:
        for order in itertools.permutations(modules):
            _held_to(what, order, words, front_corpus.census(_given(order), ["s"]))
    assert len(x681.NO_SETS) >= 6


def _given(modules) -> list:
    return [front_corpus.Module("s", name, text) for name, text in modules]


def _held_to(what: str, modules, words: dict, found: dict) -> None:
    """The row of each of the `modules` in what a census `found`: compiled, or refused with its `words`."""
    for name, _ in modules:
        row = found[f"s/{name}"]
        assert (row["status"] == "compiled") == (name not in words), (what, name, row)
        assert words.get(name, "") in row.get("message", ""), (what, name, row)


def test_modules_without_a_third_are_read_as_far_as_they_need_none():
    """Modules that need each other, without one that they import from too, over every order: whose need it is, if that
    is one of a type, and none at all if it is one of a value or an object that no type needs."""
    for what, modules, words in x681.NOT_AT_HAND_SETS:
        for order in itertools.permutations(modules):
            _held_to(what, order, words, front_corpus.census(_given(order), ["s"], absent=True))
            nodes = {name: parse_module(text, name) for name, text in order}
            try:
                refused = _LOWER.lower_modules(nodes) is None
            except _LOWER.Asn1SemanticError:
                refused = True
            assert refused == bool(words), what


def test_what_is_not_at_hand_is_missed_where_it_is_needed():
    """X.680 13: a module may be read without one it imports from. A class, an object, a set or a value that needs that
    module is then left unread, unless a type of the module needs it; what is wrong without it is wrong still. So it is in
    every order of the assignments, and what refuses a name says which module has it."""
    kept = 0
    for text, words in x681.not_at_hand():
        module = parse_module(text, "x681")
        for order in lf.orders(module.assignments, 120, random.Random(0)):
            module.assignments = [*order]
            refusal = _verdict(print_module(module))
            assert (refusal is None) == (words is None), (text, refusal)
            assert words is None or words in refusal, (text, refusal)
        kept += words is None
    assert 10 <= kept < len(x681.not_at_hand()) - 4, kept


def test_two_sets_that_differ_in_a_marker_make_two_types():
    """X.683 9.7: a template's instance for a set of objects is not its instance for the set that may have others, by the
    set's name or its notation, of a template of the module and of another module's."""
    held = "Held { KLS : Set } ::= SEQUENCE { x KLS.&id ({Set}) }\n"
    kls = "KLS ::= CLASS { &id INTEGER UNIQUE }\n"
    uses = (
        "o KLS ::= {&id 1}\nS KLS ::= {o}\nR KLS ::= {o, ...}\n"
        "T ::= SEQUENCE { a Held {{o}}, b Held {{o, ...}}, c Held {{S}}, d Held {{R}}, e Held {{{&id 1}}} }"
    )
    one = _types(kls + held + uses)["T"]
    texts = {
        "Lib": x681._module("Lib", kls + held)[1],
        "Mine": x681._module("Mine", uses, "KLS, Held FROM Lib")[1],
    }
    other = _LOWER.lower_modules({name: parse_module(text, name) for name, text in texts.items()})
    for kind in (one, other["Mine"].module.types["T"]):
        columns = [comp.type.components[0].type for comp in kind.components]
        assert [column.table_extensible for column in columns] == [False, True, False, True, False]
        assert {column.table_values for column in columns} == {(1,)}


def test_a_dummy_handed_on_means_what_it_does_where_it_is_written():
    """X.683 9.6, 9.8: an actual parameter that is a dummy, of a template of a third module: what it stands for goes on
    as it is, `few` the 3 of the module that wrote it."""
    modules = dict(x681.SETS)["a dummy handed on"]
    lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in modules})
    types = {comp.name: comp.type for comp in lowered["Mine"].module.types["T"].components}
    assert types["a"].element.name == "BOOLEAN"
    of_each = {name: [v for v in range(100) if not violations(types[name], v)] for name in "bcdeg"}
    assert of_each == {"b": [0, 1, 2, 3], "c": [1, 3], "d": [1, 3], "e": [3, 80], "g": [3]}
    ids, open_type = (comp.type for comp in types["f"].components)
    assert ids.table_values == (3,) and open_type.resolve({("i",): 3}).name == "NULL"


def test_generated_modules_say_one_thing_in_any_order():
    """Random classes, objects, sets and uses of them (`ObjectGen`): the order of a module's assignments changes neither
    whether it is taken nor what its types are."""
    taken = 0
    for modules in zip(*(lf.object_modules(80, seed=21, order=order) for order in range(3))):
        said = set()
        for name, text in modules:
            refused = _verdict(text)
            if refused is None:
                said.add(tuple(sorted(front_corpus.type_inventory(compile_module(text, name)))))
            else:
                said.add("refused")
        assert len(said) == 1, (modules[0][1], said)
        taken += said != {"refused"}
    assert 30 <= taken <= 70, taken


def test_what_a_name_in_capitals_governs_is_of_the_type_it_names():
    """X.680 12.2: a type's name may be all capitals too, and it may be assigned after what it governs."""
    types = _types(
        "v SEQ ::= {a 1}\nT ::= SEQUENCE { s SEQ DEFAULT v, f Few, n KLS.&d ({S}) }\nSEQ ::= SEQUENCE { a INTEGER }\n"
        "Few COL ::= { red | green }\nCOL ::= ENUMERATED { red, green, blue }\n"
        "KLS ::= CLASS { &d COL DEFAULT blue }\nS KLS ::= { {} | {&d red} }"
    )
    s, f, n = types["T"].components
    assert s.default == {"a": 1}
    assert [value for value in range(3) if not violations(f.type, value)] == [0, 1]
    assert n.type.table_values == (2, 0)


#: A set with an object for each kind of cell, and types that take their values from its columns.
_COLUMNS = """KLS ::= CLASS { &id INTEGER UNIQUE, &T, &v &T OPTIONAL, &Few INTEGER OPTIONAL, &l L OPTIONAL }
L ::= SEQUENCE { m INTEGER }
S KLS ::= { {&id 1, &T INTEGER, &v 7, &Few {1..3}, &l {m 4}} | {&id 2, &T BOOLEAN, &v TRUE} }
Open KLS ::= { S, ... }
"""


def test_the_checker_holds_a_value_to_its_column():
    """X.682 10.6 b, c: a value of a value field is one of its column, one of a value set field in one of its sets."""
    kind = _types(
        _COLUMNS
        + "T ::= SEQUENCE { id KLS.&id ({S}), few KLS.&Few ({S}) OPTIONAL, l KLS.&l ({S}) OPTIONAL }"
    )["T"]
    for value, words in (
        ({"id": 1}, None),
        ({"id": 3}, ".id: INTEGER: 3 is in no row of its table"),
        ({"id": 1, "few": 3}, None),
        ({"id": 1, "few": 4}, ".few: INTEGER: 4 is in no row of its table"),
        ({"id": 1, "l": {"m": 4}}, None),
        ({"id": 1, "l": {"m": 5}}, ".l: L: {'m': 5} is in no row of its table"),
    ):
        found = violations(kind, value)
        assert (found == []) == (words is None), (value, found)
        assert words is None or any(words in line for line in found), (value, found)
    # 12.9: a peer may use an object that an extensible set does not show, so no value is outside its column
    for spec in ("Open", "S, ..."):
        body = f"T ::= SEQUENCE {{ id KLS.&id ({{{spec}}}), few KLS.&Few ({{{spec}}}) }}"
        assert violations(_types(_COLUMNS + body)["T"], {"id": 3, "few": 9}) == [], spec
    # and an open type of a value field holds the value of the row that is selected, not another of its type
    kind = _types(_COLUMNS + "T ::= SEQUENCE { id KLS.&id ({S}), x KLS.&v ({S}{@id}) }")["T"]
    assert violations(kind, {"id": 1, "x": Contained(7)}) == []
    assert violations(kind, {"id": 2, "x": Contained(True)}) == []
    assert "8 is in no row of its table" in violations(kind, {"id": 1, "x": Contained(8)})[0]
    assert violations(kind, {"id": 2, "x": Contained(7)})


def test_the_generator_draws_from_the_columns():
    """Every value it gives a type with a table is one the checker admits, and the objects are all met."""
    body = _COLUMNS + (
        "T ::= SEQUENCE { id KLS.&id ({S}), x KLS.&v ({S}{@id}), few KLS.&Few ({S}), l KLS.&l ({S}),"
        " w KLS.&id ({Open}) }"
    )
    kind = _types(body)["T"]
    rng, met = random.Random(681), set()
    for _ in range(80):
        value = random_value(kind, rng)
        assert violations(kind, value) == [], value
        met.add((value["id"], value["few"]))
        assert value["l"] == {"m": 4}
        assert value["x"].hex() == {1: "020107", 2: "0101ff"}[value["id"]]
    assert met == set(itertools.product((1, 2), (1, 2, 3)))
    # a set with no object, and none to come, has no value for its field
    empty = _types(x681._ALL + "T ::= SEQUENCE { x ALL-KINDS.&f ({None}) }")
    try:
        random_value(empty["T"], 1)
    except GenerationRefused as refusal:
        assert "no object of its table's set gives it a value" in str(refusal), refusal
    else:
        raise AssertionError("a value of a column without a cell")


def test_an_instance_of_a_class_is_the_sequence_the_standard_says():
    """Annex C.7: `[UNIVERSAL 8] IMPLICIT SEQUENCE {type-id C.&id, value [0] EXPLICIT C.&Type}`, by a simple table
    constraint too (X.682 Annex A)."""
    body = (
        "KLS ::= TYPE-IDENTIFIER\nS KLS ::= { {INTEGER IDENTIFIED BY {1 2 3}} | {BOOLEAN IDENTIFIED BY {1 2 4}} }\n"
        "T ::= INSTANCE OF KLS ({S})\nU ::= INSTANCE OF KLS\nv U ::= {type-id {1 2 4}, value BOOLEAN : TRUE}\n"
        "W ::= SEQUENCE { u U DEFAULT v }"
    )
    # C.7: the environment is one of explicit tags whatever the module's is, and the type has no marker
    for tags in (E, A, E + " EXTENSIBILITY IMPLIED"):
        types = _types(body, tags)
        value = {"type-id": Oid((1, 2, 3)), "value": Contained(5)}
        octets = bytes.fromhex("2809" + "06022a03" + "a003020105")
        assert encode_tlv(types["T"].encode(value)) == octets
        read = types["T"].decode(decode_one(octets), strictness=Strictness.DER)
        assert read["type-id"] == Oid((1, 2, 3)) and read["value.resolved"] == 5
        assert violations(types["T"], read) == violations(types["T"], value) == []
        assert violations(types["T"], {"type-id": Oid((1, 2, 5)), "value": Contained(5)})
        assert types["W"].extensible is ("IMPLIED" in tags) and not types["T"].extensible
        open_type = types["T"].components[1].type
        assert isinstance(open_type, OpenType) and open_type.governing == (("type-id",),)
        assert open_type.resolve({("type-id",): Oid((1, 2, 4))}).name == "BOOLEAN"
        default = types["W"].components[0].default
        assert default["type-id"] == Oid((1, 2, 4))
        assert encode_tlv(types["U"].encode(default)).hex() == "2809" + "06022a04" + "a0030101ff"


def test_an_included_component_governs_a_column_as_one_written_there():
    """X.680 25.5 with X.682 10.7: the component an `@i` names may be one that COMPONENTS OF brings, from a type of this
    module, of another or of an actual parameter, and beside the open type or with it."""
    written = "SEQUENCE { i EXT.&id ({Obs}), b BOOLEAN, v EXT.&T ({Obs}{@i}) }"
    modules = dict(x681.SETS)["what is included, and a column it governs"]
    theirs = modules[0][1].split("BEGIN", 1)[1].rsplit("END", 1)[0]
    same = _types(
        f"{theirs}\nT ::= SEQUENCE {{ COMPONENTS OF Head, v EXT.&T ({{Obs}}{{@i}}) }}\nU ::= SEQUENCE {{ b BOOLEAN, COMPONENTS OF Whole }}\n"
        f"V ::= Held {{SEQUENCE {{ i EXT.&id ({{Obs}}), b BOOLEAN }}}}\nW ::= Held {{Head}}\nWant ::= {written}\n"
        "Other ::= SEQUENCE { b BOOLEAN, i EXT.&id ({Obs}), v EXT.&T ({Obs}{@i}) }"
    )
    kinds = [same]
    for order in itertools.permutations(modules):
        lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
        kinds.append(lowered["Mine"].module.types)
    octets = encode_tlv(same["Want"].encode({"i": 2, "b": False, "v": Contained(True)}))
    for types in kinds:
        for name in "TUVW":
            assert lf.meaning(types[name]) == lf.meaning(
                same["Other" if name == "U" else "Want"]
            ), name
            open_type = types[name].components[2].type
            assert (open_type.governing, open_type.governing_fields) == ((("i",),), ("&id",)), name
        read = types["T"].decode(decode_one(octets), strictness=Strictness.DER)
        assert read["v.resolved"] is True and violations(types["T"], read) == []


def test_a_table_answers_for_a_value_set_as_for_its_values():
    """X.682 10.19 where the referenced column is a value set field's: the row whose set has the value, and none where
    two rows' sets do."""
    kind = _types(
        "KLS ::= CLASS { &Ids INTEGER, &T }\n"
        "S KLS ::= { {&Ids {1..4}, &T NULL} | {&Ids {5 | 7}, &T BOOLEAN} | {&Ids {4 | 8}, &T INTEGER} }\n"
        "T ::= SEQUENCE { i KLS.&Ids ({S}), x KLS.&T ({S}{@i}) }"
    )["T"]
    open_type = kind.components[1].type
    assert isinstance(open_type.table, ObjectSetTable)
    names = [getattr(open_type.resolve({("i",): n}), "name", None) for n in range(1, 10)]
    assert names == ["NULL"] * 3 + [None, "BOOLEAN", None, "BOOLEAN", "INTEGER", None]
    assert violations(kind, {"i": 2, "x": Contained(NULL)}) == []
    assert violations(kind, {"i": 6, "x": Contained(NULL)})


#: Objects linked to one another: `&one` holds an object, `&Some` a set.
_LINKS = """KLS ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL, &one KLS OPTIONAL, &Some KLS OPTIONAL }
p KLS ::= {&id 1, &T INTEGER}
q KLS ::= {&id 2, &T BOOLEAN}
a KLS ::= {&id 10, &one p}
b KLS ::= {&id 20, &one q, &Some {p | q}}
c KLS ::= {&id 30}
d KLS ::= {&id 40, &one b}
e KLS ::= {&id 50, &Some {p, ...}}
f KLS ::= {&id 60, &Some {...}}
"""


def test_a_table_has_a_row_for_each_object_its_links_lead_to():
    """13.4 b: the columns of linked objects that the constraint names. A link that is not set leaves the row, its cells
    empty; one that holds no object leaves none; and a set reached by a link makes the table extensible when it is."""
    for spec, fields, rows, extensible in (
        ("a | b | c", ("&one.&id", "&one.&T"), ((10, 1, "I"), (20, 2, "B"), (30,)), False),
        (
            "a | b | c",
            ("&Some.&id", "&Some.&T"),
            ((10,), (20, 1, "I"), (20, 2, "B"), (30,)),
            False,
        ),
        ("b | e", ("&Some.&id", "&Some.&T"), ((20, 1, "I"), (20, 2, "B"), (50, 1, "I")), True),
        ("a | f", ("&Some.&id", "&Some.&T"), ((10,),), True),
        ("a | f", ("&id", "&T"), ((10,), (60,)), False),  # a link nothing names has no effect
        ("d, ...", ("&one.&id", "&one.&T"), ((40, 20),), True),
        # one link beside another, and one beyond another
        (
            "b | c",
            ("&one.&id", "&Some.&id", "&Some.&T"),
            ((20, 2, 1, "I"), (20, 2, 2, "B"), (30,)),
            False,
        ),
        ("a | d", ("&one.&one.&id", "&one.&one.&T"), ((10,), (40, 2, "B")), False),
        ("a | d", ("&one.&id", "&one.&one.&id", "&one.&T"), ((10, 1, "I"), (40, 20, 2)), False),
        ("d", ("&one.&Some.&id", "&one.&Some.&T"), ((40, 1, "I"), (40, 2, "B")), False),
        ("d", ("&one.&id", "&one.&Some.&T"), ((40, 20, "I"), (40, 20, "B")), False),
        # a link is of the object that has it, not of one it is linked to that has one of that name
        ("d", ("&one.&id", "&Some.&T"), ((40, 20),), False),
        # the open type of a field of its own may be governed by one of a link's
        ("p | b", ("&one.&id", "&T"), ((1, "I"), (20, 2)), False),
    ):
        *given, last = fields
        body = "".join(f"c{k} KLS.{each} ({{{spec}}}), " for k, each in enumerate(given))
        ats = ", ".join(f"@c{k}" for k in range(len(given)))
        table = _component(
            f"{_LINKS}Set KLS ::= {{{spec}}}\nT ::= SEQUENCE {{ {body}x KLS.{last} ({{Set}}{{{ats}}}) }}"
        ).table
        said = [
            tuple(
                {"INTEGER": "I", "BOOLEAN": "B"}.get(getattr(resolve(cell), "name", None), cell)
                for cell in (row.get(name) for name in dict.fromkeys(("&id", *fields)))
                if cell is not None
            )
            for row in table.rows
        ]
        assert (tuple(said), table.extensible) == (rows, extensible), (spec, fields)
        named = {name for row in table.rows for name in row}
        assert {name for name in named if "." in name} <= set(fields), (spec, fields, named)
    # its columns stand in the class's order, though the types among them are read after the values
    first = _types(
        "KLS ::= CLASS { &A, &id INTEGER UNIQUE, &B OPTIONAL }\nS KLS ::= { {&B NULL, &id 1, &A INTEGER} }\n"
        "T ::= SEQUENCE { i KLS.&id ({S}), x KLS.&B ({S}{@i}), y KLS.&A ({S}{@i}) }"
    )["T"].components[1]
    assert [list(row) for row in first.type.table.rows] == [["&A", "&id", "&B"]]
    # a field taken from an object that has none is left out, or has its DEFAULT, whatever has its type (15.13)
    taken = _component(
        "HAS ::= CLASS { &f INTEGER OPTIONAL }\nnone HAS ::= {}\nNone HAS ::= {none}\n"
        "KLS ::= CLASS { &id INTEGER UNIQUE, &T DEFAULT INTEGER, &v &T DEFAULT 5, &Vs &T DEFAULT {6}, &w &T OPTIONAL }\n"
        "S KLS ::= { {&id 1, &v none.&f, &Vs {None.&f}, &w none.&f} | {&id 2, &v 7, &Vs {8}, &w 9} }\n"
        "T ::= SEQUENCE { i KLS.&id ({S}), x KLS.&v ({S}{@i}) }"
    )
    assert [(row["&v"], str(row["&Vs"]), row.get("&w")) for row in taken.table.rows] == [
        (5, "(6)", None),
        (7, "(8)", 9),
    ]
    # one table for all that use the same columns of the same set, whichever of them is read first
    types = _types(
        f"{_LINKS}S KLS ::= {{a | b}}\n"
        "T ::= SEQUENCE { i KLS.&one.&id ({S}), x KLS.&one.&T ({S}{@i}), y KLS.&one.&T ({S}{@i}) }\n"
        "U ::= SEQUENCE { i KLS.&one.&id ({S}), x KLS.&one.&T ({S}{@i}), z KLS.&T ({S}{@i}) }"
    )
    tables = [comp.type.table for name in "TU" for comp in types[name].components[1:]]
    assert tables[0] is tables[1] is tables[2], tables


def test_a_field_whose_type_is_a_column_takes_values_in_both():
    """X.682 10.6 over X.681 15.7: a class's field may itself be of a column, and an object's value there need not be
    one of its values, so a table constraint on it leaves what the two columns share."""
    base = """NUM ::= CLASS { &n INTEGER, &Fs INTEGER OPTIONAL }
One NUM ::= {{&n 1, &Fs {1..3}} | {&n 2, &Fs {7}} | {&n 3}}
Open NUM ::= {One, ...}
"""
    values, sets = "{&x 2} | {&x 5} | {&x 7}", "{&X {2 | 3}} | {&X {9}}"
    for given, objects, taken in (
        ("One.&n", values, {2}),
        ("One.&n", values + ", ...", {1, 2, 3}),
        ("One.&Fs", values, {2, 7}),
        ("One.&Fs", values + ", ...", {1, 2, 3, 7}),
        ("One.&n", sets, {2, 3}),
        ("One.&n", sets + ", ...", {1, 2, 3}),
        ("One.&Fs", sets, {2, 3}),
        ("One.&Fs", sets + ", ...", {1, 2, 3, 7}),
        ("Open.&n", values, {2, 5, 7}),
        ("Open.&n", values + ", ...", set(range(12))),
        ("Open.&Fs", sets, {2, 3, 9}),
        ("Open.&Fs", sets + ", ...", set(range(12))),
    ):
        name = "&X" if objects.startswith("{&X") else "&x"
        kind = _types(
            f"{base}KLS ::= CLASS {{ {name} {given} }}\nS KLS ::= {{{objects}}}\n"
            f"T ::= SEQUENCE {{ x KLS.{name} ({{S}}) }}"
        )["T"]
        held = {n for n in range(12) if violations(kind, {"x": n}) == []}
        assert held == taken, (given, objects, held)
    # a value that is in a value set by its size: of bits, and not of the octets that hold them. What the root of a set
    # leaves of another's is there, and so is what only an addition would exclude (X.680 50.5).
    for sizes, taken in (("SIZE (2)", ["10"]), ("ALL EXCEPT SIZE (1, ..., 3)", ["10", "000"])):
        kind = _types(
            f"""BITS ::= CLASS {{ &b BIT STRING, &B BIT STRING OPTIONAL }}
Two BITS ::= {{{{&b '1'B, &B {{{sizes}}}}}}}
KLS ::= CLASS {{ &x BITS.&B ({{Two}}) }}
S KLS ::= {{{{&x '10'B}} | {{&x '1'B}} | {{&x '000'B}}}}
T ::= SEQUENCE {{ x KLS.&x ({{S}}) }}"""
        )["T"]
        held = [b for b in ("10", "1", "000") if not violations(kind, {"x": x680.bits(b)})]
        assert held == taken, (sizes, held)


def test_a_value_set_has_the_values_it_takes_from_objects_beside_its_own():
    """X.681 15.8 within X.680 50.1: `{Two.&n | 1}` is a value set, whose elements are any; of a set that may gain
    objects it may have any value."""
    base = """NUM ::= CLASS { &n INTEGER, &s IA5String, &r REAL, &l SEQUENCE OF NULL }
One NUM ::= {{&n 1, &s "a", &r 0, &l {}} | {&n 2, &s "b", &r 1.5, &l {NULL}}}
Two NUM ::= {{&n 2, &s "b", &r 1.5, &l {NULL}} | {&n 3, &s "c", &r 2, &l {NULL, NULL}}%s}
"""
    for field, own, values, first in (
        ("&n", "1", (1, 2), 1),
        ("&s", '"a"', ("a", "b"), "a"),
        ("&r", "0", (0.0, Decimal("1.5")), 0.0),
        ("&l", "{}", ([], [NULL]), []),
    ):
        for more, given, taken in (
            ("", f"Two.{field}", values[1:]),
            ("", f"Two.{field} | {own}", values),
            ("", f"{own}", (first,)),
            ("", f"(Two.{field} | {own}) EXCEPT {own}", values[1:]),
            (", ...", f"Two.{field}", values),
        ):
            kind = _types(
                f"{base % more}KLS ::= CLASS {{ &X One.{field} }}\nS KLS ::= {{{{&X {{{given}}}}}}}\n"
                f"T ::= SEQUENCE {{ x KLS.&X ({{S}}) }}"
            )["T"]
            held = tuple(value for value in values if not violations(kind, {"x": value}))
            assert held == taken, (field, more, given, held)
