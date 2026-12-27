"""X.682 (02/2021) as the front end reads it: user-defined, table and contents constraints, and which component a
component relation constraint is with.

`asn1_x682_rules` states the rules by clause, each as a module and its verdict, and `test_cpp_asn1_front` and
`test_cpp_asn1_lower` hold the C++ twin to the same modules. What a legal module means is the rest of this file: the
component each at-notation names, worked by hand for the standard's own examples and, for generated structures, by
`asn1_lower_fixtures.RelationGen` from the two components' places in the whole; and what a constraint in words, on
contents or of an INSTANCE OF leaves in the type. `test_asn1_x682_codecs` holds the encoding rules to the same relations.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import itertools
import pickle
import re

from bcir.asn1.constraints import SingleValue, Size
from bcir.asn1.per import PerVariant, encode_per
from bcir.asn1.schema import Module, OpenType, Primitive, flat_components, resolve
from bcir.asn1.tags import Universal
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1 import corpus as front_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_x682_rules as x682

_LOWER = importlib.import_module("bcir.frontends.asn1.lower")
_KLT = (
    "KLT ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &Type }\n"
    "S KLT ::= {{&id 1, &n 10, &Type INTEGER} | {&id 2, &n 20, &Type BOOLEAN}}\n"
)
#: The text of every module `_types` compiled, in order.
_COMPILED: dict[str, None] = {}


def _types(body: str, tags: str = "AUTOMATIC TAGS") -> dict:
    text = x682.module(body, tags)
    _COMPILED[text] = None
    return compile_module(text, "x682").module.types


def worked() -> list[tuple[str, str]]:
    """The modules whose meaning the tests of this file work out, by name, for a parity test. The tables of
    `asn1_x682_rules` and the generated modules go to the parity tests themselves."""
    for name, test in list(globals().items()):
        if name.startswith("test_") and name not in _BY_TABLE:
            test()
    return [(f"X.682 worked ({k})", text) for k, text in enumerate(_COMPILED)]


#: The tests over the tables and the generated modules, which `_types` compiles nothing for.
_BY_TABLE = (
    "test_each_rule_gives_its_verdict",
    "test_a_module_of_each_rule_prints_as_it_rereads",
    "test_no_order_of_the_assignments_makes_a_module_legal_or_not",
    "test_modules_say_one_thing_in_any_order",
    "test_modules_that_are_none_are_refused_in_any_order",
    "test_a_relation_is_with_the_component_its_names_lead_to",
)


def _verdict(text: str) -> str | None:
    """The refusal of the module `text`, by a named error, or None where it compiles."""
    try:
        compile_module(text, "x682")
    except (Asn1SyntaxError, Asn1SemanticError) as refusal:
        return str(refusal)
    return None


def test_each_rule_gives_its_verdict():
    clauses = set()
    for clause, text, words in x682.rules():
        refusal = _verdict(text)
        assert (refusal is None) == (words is None), (clause, text, refusal)
        assert words is None or words in refusal, (clause, text, refusal)
        clauses.add(clause)
    assert len(clauses) >= 20, len(clauses)  # the tables, not an empty one


def test_a_module_of_each_rule_prints_as_it_rereads():
    read = 0
    for clause, text, _words in x682.rules():
        try:
            module = parse_module(text, "x682")
        except Asn1SyntaxError:
            continue
        read += 1
        printed = print_module(module)
        assert parse_module(printed, "x682") == module, (clause, printed)
    assert read >= 180, read


def test_no_order_of_the_assignments_makes_a_module_legal_or_not():
    asked = 0
    for clause, text, refused, wrong in lf.in_other_orders(x682.rules(), seed=682):
        assert refused == wrong, (clause, text)
        asked += 1
    assert asked >= 350, asked


def test_modules_say_one_thing_in_any_order():
    for what, modules in x682.SETS:
        found = set()
        for order in itertools.permutations(modules):
            lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
            found.add("\n".join(front_corpus.type_inventory(lowered[modules[-1][0]])))
        assert len(found) == 1, (what, found)
    assert len(x682.SETS) >= 6


def test_modules_that_are_none_are_refused_in_any_order():
    for what, modules, words in x682.NO_SETS:
        for order in itertools.permutations(modules):
            given = [front_corpus.Module("s", name, text) for name, text in order]
            found = front_corpus.census(given, ["s"])
            for name, _ in modules:
                row = found[f"s/{name}"]
                assert (row["status"] == "compiled") == (name not in words), (what, name, row)
                assert words.get(name, "") in row.get("message", ""), (what, name, row)
    assert len(x682.NO_SETS) >= 20


# --- 10.7 to 10.15: which component a relation is with ---------------------------------------------------------------


def _part(kind, way: str):
    """The type a dotted way of names leads to in `kind`, `*` being into a list or into what a string contains."""
    for name in way.split("."):
        kind = resolve(kind)
        if name == "*":
            kind = getattr(kind, "element", None) or kind.contains
        else:
            parts = getattr(kind, "alternatives", None) or flat_components(kind.components)
            kind = next(part.type for part in parts if part.name == name)
    return resolve(kind)


def _relation(kind) -> list[tuple[int, str, str]]:
    """Each component a related type or value is with: the SEQUENCEs and SETs up from its own, the names down from
    there, and the field of the class it is of."""
    of = kind if isinstance(kind, OpenType) else kind.table_relation
    levels = of.governing_levels or (0,) * len(of.governing)
    return [
        (up, ".".join(names), field)
        for up, names, field in zip(levels, of.governing, of.governing_fields, strict=True)
    ]


def test_the_standards_own_relations_are_with_what_it_says_they_are():
    """Clause 10's error report, 10.10's component past a list, and A.4's INSTANCE OF, under names of our own."""
    of_clause = {clause: body for clause, body, _ in x682.EXAMPLES}
    report = _types(of_clause["10"])["Report"]
    assert _relation(_part(report, "list.*.number")) == [(1, "group", "&group")]
    assert _relation(_part(report, "list.*.detail")) == [
        (1, "group", "&group"),
        (0, "number", "&number"),
    ]
    message = _types(of_clause["10.10"])["Message"]
    assert _relation(_part(message, "parts.*.data.*.value")) == [
        (2, "weight", "&weight"),
        (1, "id", "&id"),
    ]
    types = _types(of_clause["A.4"])
    assert _relation(_part(types["Part"], "value")) == [(0, "type-id", "&id")]
    assert lf.meaning(types["Part"]) == lf.meaning(types["Written"])


def test_each_dot_is_one_level_whatever_the_level_is():
    """10.10 b): a SET, a SET OF, a SEQUENCE, a SEQUENCE OF and a CHOICE are each a level; a tag, a constraint, a version
    bracket and what a string contains are none."""
    types = _types(
        _KLT + "A ::= SEQUENCE { id KLT.&id ({S}), a [7] SEQUENCE { b SET OF CHOICE { c SET {"
        " v KLT.&Type ({S}{@.....id}), w KLT.&Type ({S}{@id}) } }, ..., [[ u KLT.&Type ({S}{@..id}) ]] },"
        " o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}), n KLT.&n ({S}{@id}) }),"
        " p BIT STRING (CONTAINING KLT.&Type ({S}{@.id})), l SET OF [5] SEQUENCE { v KLT.&Type ({S}{@...id}) } }"
    )
    ways = {"a.b.*.c.v": 2, "a.b.*.c.w": 2, "a.u": 1, "o.*.v": 1, "o.*.n": 1, "p.*": 0, "l.*.v": 1}
    for way, up in ways.items():
        assert _relation(_part(types["A"], way)) == [(up, "id", "&id")], way


def test_a_name_is_the_one_of_the_structure_the_dots_lead_to():
    """Three components called `id`, the outermost and two nearer the related types: `@` is always the outermost's."""
    types = _types(
        _KLT
        + "A ::= SEQUENCE { id KLT.&id ({S}), a SEQUENCE { id KLT.&n ({S}), b SEQUENCE { id KLT.&id ({S}),"
        " x KLT.&Type ({S}{@id}), y KLT.&Type ({S}{@..id}), z KLT.&Type ({S}{@.id}), all KLT.&Type ({S}{@.id, @..id, @id}) } } }"
    )
    expected = {"x": (2, "id", "&id"), "y": (1, "id", "&n"), "z": (0, "id", "&id")}
    for name, relation in expected.items():
        assert _relation(_part(types["A"], f"a.b.{name}")) == [relation], name
    everything = _relation(_part(types["A"], "a.b.all"))
    assert everything == [expected["z"], expected["y"], expected["x"]]


def test_a_relation_is_with_the_component_its_names_lead_to():
    """Generated structures, down through SEQUENCEs, SETs, CHOICEs, lists and contents, each with one related type:
    legal exactly where 10.8 to 10.15 have a component for each of its at-notations, and then with that one."""
    seen, legal, levels = set(), 0, set()
    for gen in lf.relation_modules(600, seed=682):
        refusal = _verdict(gen.text)
        if gen.relation is None:
            clause = re.search(r"\(X\.682 ([0-9.]+)\)", refusal or "")
            assert clause, (gen.text, refusal)
            seen.add(clause[1])
            continue
        assert refusal is None, (gen.text, refusal)
        kind = compile_module(gen.text, "x682").module.types["A"]
        way = ".".join("*" if name == "of" else name for name in gen.place)
        found = _relation(_part(kind, way) if way else resolve(kind))
        assert found == [(up, ".".join(names), field) for names, up, field in gen.relation], gen.text  # fmt: skip
        legal += 1
        levels.update((up, len(names)) for names, up, _field in gen.relation)
    assert {"3.4.1", "10.8", "10.9", "10.10", "10.14", "10.15"} <= seen, seen
    assert legal >= 150 and {(0, 1), (1, 1), (2, 1), (0, 2), (1, 2)} <= levels, (legal, levels)


def test_a_type_in_the_rows_of_its_own_relation_is_a_type_like_others():
    """The rows a value's relation selects among may hold the type it is in: that is compared, copied, pickled, printed
    and encoded like any other."""
    body = (
        "KLR ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &link KLR OPTIONAL, &T }\nr KLR ::= {&id 1, &n 10, &T A}\n"
        "R KLR ::= {r | {&id 2, &n 20, &link r, &T BOOLEAN}}\n"
        "A ::= SEQUENCE { id KLR.&id ({R}), n KLR.&n ({R}{@id}), l SEQUENCE OF KLR.&link.&n ({R}{@id}) OPTIONAL }"
    )
    kind, again = _types(body)["A"], _types(body)["A"]
    assert _relation(_part(kind, "n")) == [(0, "id", "&id")]
    assert _relation(_part(kind, "l.*")) == [(0, "id", "&id")]
    value = {"id": 1, "n": 10}
    for other in (again, copy.deepcopy(kind), pickle.loads(pickle.dumps(kind))):
        assert lf.meaning(other) == lf.meaning(kind)
        assert other.encode(value) == kind.encode(value)
        assert (other == kind) in (True, False)  # and has an end
    assert "table_relation" in repr(kind)


# --- 8.1, 9 and 11: a constraint in words, and one on contents --------------------------------------------------------


def _uper(kind, value) -> str:
    return encode_per(kind, value, variant=PerVariant.UNALIGNED).hex()


def test_only_a_subtype_constraint_ends_the_extensibility_of_those_before_it():
    """X.680 50.11 is a rule of subtype constraints, and its NOTE says that a type a general constraint is applied
    to stays as extensible as it was. A subtype constraint that no encoding shows ends it all the same (X.691
    10.3.20). OTP 25's compiler and pycrate 0.8.1 write the octets of the general ones so too."""
    five = {"a": 5}
    for of, octets in (
        ("INTEGER (0..7)", "a0"),
        ("INTEGER (0..7, ...)", "50"),
        ("INTEGER (0..7) (CONSTRAINED BY {})", "a0"),
        ("INTEGER (0..7, ...) (CONSTRAINED BY {})", "50"),
        ("INTEGER (CONSTRAINED BY {}) (0..7, ...)", "50"),
        ("INTEGER (0..7, ...) (CONSTRAINED BY {}) (0..7)", "a0"),
        ("KLF.&id (0..7, ...) ({F})", "50"),
        ("KLF.&id ({F}) (0..7, ...)", "50"),
        ("KLF.&id ({F})", "0105"),
        # the values of an object set's field: a type under a table constraint (X.681 15.7)
        ("INTEGER (0..7, ...) (F.&id)", "a0"),
        ("INTEGER (0..7, ...) (5 | F.&id)", "a0"),
    ):
        kind = _types(
            "KLF ::= CLASS { &id INTEGER }\nF KLF ::= {{&id 5} | {&id 6}}\n"
            f"A ::= SEQUENCE {{ a {of} }}"
        )["A"]
        assert _uper(kind, five) == octets, of
    for of, value, octets in (
        # 0, 01, then 1100001 and 1100010; without the 0 where the type is extensible no more
        ("IA5String (SIZE (1..4, ...))", "ab", "387100"),
        ("IA5String (SIZE (1..4, ...)) (CONSTRAINED BY {})", "ab", "387100"),
        ('IA5String (SIZE (1..4, ...)) (PATTERN "[a-z]*")', "ab", "70e2"),
        ('IA5String (SIZE (1..4, ...)) (FROM ("a".."z"), ...)', "ab", "70e2"),
        # 0, 01, then 1 and 0; and 00, then 1
        ("SEQUENCE (SIZE (1..4, ...)) (CONSTRAINED BY {}) OF BOOLEAN", [True, False], "30"),
        ("SEQUENCE (SIZE (1..4, ...)) (WITH COMPONENT (TRUE | FALSE)) OF BOOLEAN", [True], "20"),
    ):
        kind = _types(f"A ::= SEQUENCE {{ a {of} }}")["A"]
        assert _uper(kind, {"a": value}) == octets, (of, _uper(kind, {"a": value}))


def test_a_string_of_a_module_that_has_no_notation_has_the_constraint_of_its_type():
    """11.3 of a type that is built by hand and not read: an import may be such a one."""
    octets = Primitive(Universal.OCTET_STRING, "OCTET STRING")
    lib = {"Free": octets, "Two": dataclasses.replace(octets, constraint=Size(SingleValue(2)))}
    for name, words in (("Free", None), ("Two", "has no other constraint")):
        text = x682.module(f"IMPORTS {name} FROM Lib;\nA ::= {name} (CONTAINING INTEGER)")
        try:
            kind = _LOWER.lower(parse_module(text, "x682"), {"Lib": Module("Lib", (), lib)})
        except Asn1SemanticError as refusal:
            assert words and words in str(refusal), (name, refusal)
        else:
            assert words is None and resolve(kind.module.types["A"]).contains is not None, name


def test_what_a_string_contains_and_the_rule_it_is_written_by_are_its_types():
    types = _types(
        "ber OBJECT IDENTIFIER ::= {joint-iso-itu-t asn1(1) basic-encoding(1)}\nN ::= INTEGER\n"
        "A ::= OCTET STRING (CONTAINING N)\nB ::= BIT STRING (CONTAINING N ENCODED BY ber)\n"
        "C ::= OCTET STRING (CONTAINING SEQUENCE { n N } ENCODED BY {2 1 2 1})\nD ::= OCTET STRING (ENCODED BY {ber 5})\n"
        "E ::= [3] C\nT {X, OBJECT IDENTIFIER : rule} ::= OCTET STRING (CONTAINING X ENCODED BY rule)\nF ::= T {N, ber}"
    )
    said = {}
    for name in "ABCDEF":
        kind = resolve(types[name])
        contained = kind.contains and type(resolve(kind.contains)).__name__
        said[name] = contained, kind.encoded_by and tuple(kind.encoded_by)
    assert said == {
        "A": ("Primitive", None), "B": ("Primitive", (2, 1, 1)), "C": ("Sequence", (2, 1, 2, 1)),
        "D": (None, (2, 1, 1, 5)), "E": ("Sequence", (2, 1, 2, 1)), "F": ("Primitive", (2, 1, 1)),
    }  # fmt: skip
