"""X.683 (02/2021) as the front end reads it: parameterized assignments, and what a reference with actual parameters
denotes.

`asn1_x683_rules` states the rules by clause, each as a module and its verdict, and `test_cpp_asn1_front` and
`test_cpp_asn1_lower` hold the C++ twin to the same modules. A verdict says nothing of what a legal module means, so
the rest of this file does. 9.7 defines a reference's meaning by substitution, so most of it is one question, asked of
modules written by hand and of generated ones: is the instance the type, the value, the object or the set that a
reader gets by writing the actuals for the dummies? Where substitution is not what the notation says -- 9.8's tags and
names of the module that wrote the actual, 8.4's names that a dummy hides, X.680 C.6.3's values that become the
governor's -- the expected answer is worked by hand from the clause.
"""

from __future__ import annotations

import importlib
import itertools
import random

from bcir.asn1 import constraints as c
from bcir.asn1.admit import violations
from bcir.asn1.codec import Oid
from bcir.asn1.per import encode_per
from bcir.asn1.schema import resolve
from bcir.asn1.tlv import encode_tlv
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1 import corpus as front_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_x683_rules as x683

_LOWER = importlib.import_module("bcir.frontends.asn1.lower")
A, E = "AUTOMATIC TAGS", "EXPLICIT TAGS"
#: The text of every module `_types` compiled, in order.
_COMPILED: dict[str, None] = {}


def _types(body: str, tags: str = A) -> dict:
    text = x683.module(body, tags)
    _COMPILED[text] = None
    return compile_module(text, "x683").module.types


def worked() -> list[tuple[str, str]]:
    """The modules whose meaning the tests of this file work out, by name, for a parity test: all that `_types` compiles
    for them. The tables of `asn1_x683_rules` and the generated modules go to the parity tests themselves."""
    for name, test in list(globals().items()):
        if name.startswith("test_") and name not in _BY_TABLE:
            test()
    return [(f"X.683 worked ({k})", text) for k, text in enumerate(_COMPILED)]


#: The tests over the tables, which no other module is compiled for.
_BY_TABLE = (
    "test_each_rule_gives_its_verdict",
    "test_a_module_of_each_rule_prints_as_it_rereads",
    "test_no_order_of_the_assignments_makes_a_module_legal_or_not",
    "test_modules_say_one_thing_in_any_order",
    "test_modules_that_are_none_are_refused_in_any_order",
    "test_what_is_written_in_an_actual_is_tagged_as_its_module_says",
    "test_what_has_no_end_is_refused_and_nothing_else",
    "test_a_template_is_held_to_its_rules_in_proportion_to_it",
    "test_a_generated_instance_is_the_type_written_out",
)


def _verdict(text: str) -> str | None:
    """The refusal of the module `text`, by a named error, or None where it compiles."""
    try:
        compile_module(text, "x683")
    except (Asn1SyntaxError, Asn1SemanticError) as refusal:
        return str(refusal)
    return None


def test_each_rule_gives_its_verdict():
    clauses = set()
    for clause, text, words in x683.rules():
        refusal = _verdict(text)
        assert (refusal is None) == (words is None), (clause, text, refusal)
        assert words is None or words in refusal, (clause, text, refusal)
        clauses.add(clause)
    assert len(clauses) >= 25, len(clauses)  # the tables, not an empty one


def test_a_module_of_each_rule_prints_as_it_rereads():
    read = 0
    for clause, text, _words in x683.rules():
        try:
            module = parse_module(text, "x683")
        except Asn1SyntaxError:
            continue
        read += 1
        printed = print_module(module)
        assert parse_module(printed, "x683") == module, (clause, printed)
    assert read >= 200, read


def test_no_order_of_the_assignments_makes_a_module_legal_or_not():
    asked = 0
    for clause, text, said, wanted in lf.in_other_orders(x683.rules(), seed=683):
        assert said == wanted, (clause, text)
        asked += 1
    assert asked >= 450, asked


# --- 9.7: an instance is what the actuals written for the dummies make of the template ------------------------------


_KLS = "KLS ::= CLASS { &id INTEGER UNIQUE, &T }\n"
_OB = _KLS + "ob KLS ::= {&id 1, &T INTEGER}\nObs KLS ::= {ob | {&id 2, &T BOOLEAN}, ...}\n"
#: A template and a use of it, what else the module has, and the type T is, written out.
_WRITTEN_OUT = (
    # a type, wherever one is written
    ("{X} ::= SEQUENCE { a [0] X, b [1] SEQUENCE OF X, c [2] SET OF el X, d [3] CHOICE { e X, f NULL } }", "{INTEGER (0..7)}", "",
     "SEQUENCE { a [0] INTEGER (0..7), b [1] SEQUENCE OF INTEGER (0..7), c [2] SET OF el INTEGER (0..7), d [3] CHOICE { e INTEGER (0..7), f NULL } }"),
    ("{X} ::= OCTET STRING (CONTAINING X)", "{SEQUENCE { a BOOLEAN }}", "", "OCTET STRING (CONTAINING SEQUENCE { a BOOLEAN })"),
    ("{X} ::= OCTET STRING (CONTAINING SEQUENCE OF X)", "{BOOLEAN}", "", "OCTET STRING (CONTAINING SEQUENCE OF BOOLEAN)"),
    ("{X} ::= SEQUENCE { a INTEGER (X), b INTEGER (X | 9), c OCTET STRING (SIZE (X)) }", "{INTEGER (1..5)}", "",
     "SEQUENCE { a INTEGER (1..5), b INTEGER (1..5 | 9), c OCTET STRING (SIZE (1..5)) }"),
    ("{X} ::= X (5..6)", "{INTEGER (0..7)}", "", "INTEGER (0..7) (5..6)"),
    ("{X} ::= SEQUENCE { COMPONENTS OF X, z [9] NULL }", "{SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL }}", "",
     "SEQUENCE { a INTEGER, b BOOLEAN OPTIONAL, z [9] NULL }"),
    ("{X} ::= CHOICE { a [0] a < X, b [1] b < X }", "{CHOICE { a INTEGER, b BOOLEAN }}", "", "CHOICE { a [0] INTEGER, b [1] BOOLEAN }"),
    ("{X} ::= SEQUENCE { a X DEFAULT 5, b [1] X (0..n) } n INTEGER ::= 6", "{INTEGER}", "", "SEQUENCE { a INTEGER DEFAULT 5, b [1] INTEGER (0..6) }"),
    ("{X} ::= SEQUENCE { a X DEFAULT a }", "{ENUMERATED { a, b, ..., c }}", "", "SEQUENCE { a ENUMERATED { a, b, ..., c } DEFAULT a }"),
    # a value, wherever one is written or named
    ("{INTEGER : n} ::= SEQUENCE { a INTEGER (0..n), b [n] NULL, c ENUMERATED { x(n), y }, d INTEGER { w(n) } DEFAULT w, e BIT STRING { v(n) } }",
     "{5}", "", "SEQUENCE { a INTEGER (0..5), b [5] NULL, c ENUMERATED { x(5), y }, d INTEGER { w(5) } DEFAULT w, e BIT STRING { v(5) } }"),
    ("{INTEGER : n} ::= SEQUENCE { a SEQUENCE (SIZE (n)) OF NULL, b OCTET STRING (SIZE (1..n, ...)), c SEQUENCE { d INTEGER } (WITH COMPONENTS { d (n) }) }",
     "{five}", "five INTEGER ::= 5", "SEQUENCE { a SEQUENCE (SIZE (5)) OF NULL, b OCTET STRING (SIZE (1..5, ...)), c SEQUENCE { d INTEGER } (WITH COMPONENTS { d (5) }) }"),
    ("{INTEGER : n} ::= SEQUENCE { a OBJECT IDENTIFIER DEFAULT {1 n k(n)}, b REAL DEFAULT {mantissa n, base 10, exponent n}, c SEQUENCE OF INTEGER DEFAULT {n, 1}, "
     "d CHOICE { x INTEGER } DEFAULT x : n, e SET { x INTEGER } DEFAULT {x n} }", "{5}", "",
     "SEQUENCE { a OBJECT IDENTIFIER DEFAULT {1 5 5}, b REAL DEFAULT {mantissa 5, base 10, exponent 5}, c SEQUENCE OF INTEGER DEFAULT {5, 1}, "
     "d CHOICE { x INTEGER } DEFAULT x : 5, e SET { x INTEGER } DEFAULT {x 5} }"),
    ("{IA5String : s} ::= SEQUENCE { a IA5String (FROM (s)), b IA5String (s | \"zz\"), c IA5String DEFAULT {s, \"!\"} }", '{"ab"}', "",
     'SEQUENCE { a IA5String (FROM ("ab")), b IA5String ("ab" | "zz"), c IA5String DEFAULT "ab!" }'),
    ("{REAL : r} ::= SEQUENCE { a REAL (0..r), b REAL DEFAULT r }", "{1.5}", "", "SEQUENCE { a REAL (0..1.5), b REAL DEFAULT 1.5 }"),
    ("{REAL : V} ::= SEQUENCE { a V, b REAL (9 | V) }", "{{0.5..1.5}}", "", "SEQUENCE { a REAL (0.5..1.5), b REAL (9 | 0.5..1.5) }"),
    ("{REAL : V} ::= SEQUENCE { a V, b REAL (9 | V) }", "{{WITH COMPONENTS {mantissa (1..5), base (10), exponent (0)}}}", "",
     "SEQUENCE { a REAL (WITH COMPONENTS {mantissa (1..5), base (10), exponent (0)}), "
     "b REAL (9 | WITH COMPONENTS {mantissa (1..5), base (10), exponent (0)}) }"),
    ("{NULL : v, BOOLEAN : b} ::= SEQUENCE { a NULL DEFAULT v, c BOOLEAN DEFAULT b, d [1] BOOLEAN (b) }", "{NULL, TRUE}", "",
     "SEQUENCE { a NULL DEFAULT NULL, c BOOLEAN DEFAULT TRUE, d [1] BOOLEAN (TRUE) }"),
    ("{X, X : v} ::= SEQUENCE { a X DEFAULT v, b [1] SEQUENCE OF X DEFAULT {v, v} }", "{SEQUENCE { i INTEGER }, {i 5}}", "",
     "SEQUENCE { a SEQUENCE { i INTEGER } DEFAULT {i 5}, b [1] SEQUENCE OF SEQUENCE { i INTEGER } DEFAULT {{i 5}, {i 5}} }"),
    # a value set: a type, or a constraint
    ("{INTEGER : V} ::= SEQUENCE { a V, b INTEGER (V), c INTEGER (V | 9), d SEQUENCE OF V, e OCTET STRING (SIZE (V)) }", "{{1 | 3..5}}", "",
     "SEQUENCE { a INTEGER (1 | 3..5), b INTEGER (1 | 3..5), c INTEGER ((1 | 3..5) | 9), d SEQUENCE OF INTEGER (1 | 3..5), e OCTET STRING (SIZE (1 | 3..5)) }"),
    # with its marker where it is a type, and without where it is in another's constraint (X.680 51.3.2, 52.4)
    ("{INTEGER : V} ::= SEQUENCE { a V, b INTEGER (V), c INTEGER (V, ...) }", "{{1..5, ..., 9}}", "",
     "SEQUENCE { a INTEGER (1..5, ..., 9), b INTEGER (1..5), c INTEGER (1..5, ...) }"),
    # handed on for a type, it is the governor's values that are in it
    ("{INTEGER : V} ::= SEQUENCE { u U {V} }", "{{1..five}}", "five INTEGER ::= 5\nU {X} ::= SEQUENCE { x X, y [1] X DEFAULT 3 }",
     "SEQUENCE { u SEQUENCE { x INTEGER (1..5), y [1] INTEGER (1..5) DEFAULT 3 } }"),
    # a governor after what it governs
    ("{X : v, X} ::= SEQUENCE { a X DEFAULT v }", "{5, INTEGER}", "", "SEQUENCE { a INTEGER DEFAULT 5 }"),
    # classes, objects and their sets
    ("{CLS, CLS : Set} ::= SEQUENCE { i CLS.&id ({Set}), t CLS.&T ({Set}{@i}) }", "{KLS, {Obs}}", _OB,
     "SEQUENCE { i KLS.&id ({Obs}), t KLS.&T ({Obs}{@i}) }"),
    ("{KLS : Set} ::= SEQUENCE { i KLS.&id ({Set | {&id 7, &T NULL}}), n INTEGER (Set.&id) }", "{{ob, ...}}", _OB + "One KLS ::= {ob, ...}\nBoth KLS ::= {One | {&id 7, &T NULL}}",
     "SEQUENCE { i KLS.&id ({Both}), n INTEGER (One.&id) }"),
    ("{KLS : o} ::= SEQUENCE { t [0] o.&T, n INTEGER DEFAULT o.&id, m [1] INTEGER (o.&id..9) }", "{ob}", _OB,
     "SEQUENCE { t [0] INTEGER, n INTEGER DEFAULT 1, m [1] INTEGER (1..9) }"),
    ("{KLS : o} ::= SEQUENCE { t o.&T, n INTEGER DEFAULT o.&id }", "{{&id 7, &T NULL}}", _OB, "SEQUENCE { t NULL, n INTEGER DEFAULT 7 }"),
    # what is written after a table constraint, and in an exception, says nothing of the values
    ("{INTEGER : n} ::= INTEGER (0..7, ... ! n)", "{5}", "", "INTEGER (0..7, ...)"),
)  # fmt: skip


def test_an_instance_is_the_type_written_out():
    """9.7, for a template of the module and for another module's, whose names mean the same there."""
    for template, actuals, rest, plain in _WRITTEN_OUT:
        want = lf.meaning(_types(f"{rest}\nT ::= {plain}", E)["T"])
        assert lf.meaning(_types(f"{rest}\nP {template}\nT ::= P {actuals}", E)["T"]) == want, (
            template
        )
        names = ", ".join(
            ["P {}", *(["KLS", "ob", "Obs"] if rest.startswith(_OB) else ["five"] if rest else [])]
        )
        there = x683._module("Lib", f"{rest}\nP {template}", tags=E)
        here = x683._module("Mine", f"T ::= P {actuals}", f"{names} FROM Lib", E)
        for order in ((there, here), (here, there)):
            lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
            assert lf.meaning(lowered["Mine"].module.types["T"]) == want, (
                template,
                "of another module",
            )
    assert len(_WRITTEN_OUT) >= 20


def test_instances_of_other_actuals_are_other_types():
    """9.7: two references to one template are one type where their actuals mean the same, and else are two: so they are if
    the numbers in the actuals are only known once the types that the instances are parts of are, as where those are what
    an object has beside the number."""
    given = (
        "KLA ::= CLASS { &x INTEGER }\nKLB ::= CLASS { &x BOOLEAN }\nL ::= SEQUENCE OF INTEGER\n"
        "R ::= SEQUENCE { n INTEGER }"
    )
    numbers = (
        "one INTEGER ::= 1\ntwo INTEGER ::= 2",
        "one INTEGER ::= o.&n\ntwo INTEGER ::= t.&n\nKLN ::= CLASS { &n INTEGER, &u U }\n"
        "o KLN ::= {&n 1, &u {}}\nt KLN ::= {&n 2, &u {}}\n"
        "U ::= SEQUENCE { a A OPTIONAL, b B OPTIONAL, c C OPTIONAL }",
    )
    for template, first, second, same in (
        ("{X} ::= SEQUENCE { a X }", "INTEGER (0..one)", "INTEGER (0..two)", "INTEGER (0..1)"),
        ("{INTEGER : n} ::= INTEGER (0..n)", "one", "two", "1"),
        ("{INTEGER : V} ::= INTEGER (V)", "{one | 5}", "{two | 5}", "{1 | 5}"),
        ("{L : V} ::= L (V)", "{SIZE (one)}", "{SIZE (two)}", "{SIZE (1)}"),
        ("{L : V} ::= SEQUENCE { a L (V) }", "{WITH COMPONENT (0..one)}", "{WITH COMPONENT (0..two)}", "{WITH COMPONENT (0..1)}"),
        ("{R : V} ::= SEQUENCE { a R (V) }", "{WITH COMPONENTS {n (one)}}", "{WITH COMPONENTS {n (two)}}", "{WITH COMPONENTS {n (1)}}"),
        ("{K} ::= SEQUENCE { a K.&x }", "KLA", "KLB", "KLA"),
        ("{KLA : o} ::= INTEGER (0..o.&x)", "a", "b", "{&x 1}"),
        ("{KLA : Set} ::= INTEGER (Set.&x)", "{a}", "{a | b}", "{{&x 1}}"),
    ):  # fmt: skip
        # two spellings of a type, or of what has a part that has one, are read as two, and those of anything else as one
        apart = "X" in template or "WITH" in first
        for lib, those in itertools.product(("", "Lib."), numbers):
            uses = f"A ::= {lib}T {{{first}}}\nB ::= {lib}T {{{second}}}\nC ::= {lib}T {{{same}}}"
            uses += f"\na KLA ::= {{&x one}}\nb KLA ::= {{&x two}}\n{those}"
            texts = []
            if lib:
                texts.append(x683._module("Lib", f"{given}\nT {template}"))
            else:
                uses += f"\n{given}\nT {template}"
            for lines in lf.orders(uses.split("\n"), 5, random.Random(97)):
                texts.append(
                    x683._module("Mine", "\n".join(lines), "T, KLA, KLB FROM Lib" if lib else "")
                )
                lowered = _LOWER.lower_modules(
                    {name: parse_module(text, name) for name, text in texts}
                )
                kinds = lowered["Mine"].module.types
                means = [lf.meaning(kinds[name]) for name in "ABC"]
                assert means[0] != means[1] and means[0] == means[2], (template, lib, lines, means)
                assert (resolve(kinds["A"]) is resolve(kinds["C"])) != apart, (template, lib, lines)
                texts.pop()


def test_a_generated_instance_is_the_type_written_out():
    """The same of drawn templates that are handed one another's dummies, by themselves and from another module, where
    each name but the class means something else."""
    apart = 0
    for modules, plain in lf.template_modules(120, 683):
        want = compile_module(plain, "plain").module.types
        uses = [name for name in want if name[0] == "T" and name[1:].isdigit()]
        for order in itertools.permutations(modules):
            lowered = _LOWER.lower_modules({m.name: parse_module(m.text, m.name) for m in order})
            types = lowered["Mine"].module.types
            for name in uses:
                assert lf.meaning(types[name]) == lf.meaning(want[name]), (modules, plain, name)
        apart += len(modules) == 2
    assert apart == 60


# --- where an instance is not its text -------------------------------------------------------------------------------


def test_a_dummy_hides_the_modules_names_and_no_identifier():
    """8.4 and its NOTE: what the text would say with the actual written in, or with the module's own `n`."""
    kinds = _types(
        "n INTEGER ::= 9\nN ::= BOOLEAN\nT {INTEGER : n, N} ::= SEQUENCE { a INTEGER (0..n), b N, c INTEGER { n(3) } DEFAULT n, "
        "d ENUMERATED { n, m } DEFAULT n, e BIT STRING { n(1) } DEFAULT {n}, f SEQUENCE { n INTEGER } DEFAULT {n n} }\n"
        "U ::= T {5, INTEGER (0..1)}\nV ::= INTEGER (0..n)"
    )
    parts = {comp.name: comp for comp in kinds["U"].components}
    assert parts["a"].type.constraint == c.ValueRange(0, 5)  # not the module's 9
    assert parts["b"].type.constraint == c.ValueRange(0, 1)  # not the module's BOOLEAN
    assert parts["c"].default == 3 and parts["d"].default == 0  # the item, not the dummy
    assert str(parts["e"].default) == str(
        _types("T ::= SEQUENCE { e BIT STRING DEFAULT '01'B }")["T"].components[0].default
    )
    assert parts["f"].default == {"n": 5}  # a component's name, and the dummy its value
    assert kinds["V"].constraint == c.ValueRange(0, 9)  # and outside the scope the module's
    # what a constraint names is the item, the number or the bit too, where its type has one of the name
    parts = {
        comp.name: comp.type
        for comp in _types(
            "E ::= ENUMERATED { a, b }\nT {INTEGER : b} ::= SEQUENCE { x E (b), y INTEGER (0..b), z INTEGER { b(3) } (b) }\nA ::= T {5}"
        )["A"].components
    }
    assert [n for n in (0, 1) if not violations(parts["x"], n)] == [1]
    assert parts["y"].constraint == c.ValueRange(0, 5)
    assert parts["z"].constraint == c.SingleValue(3)
    # and so is the name written for a dummy of that type, of the module's templates and of another's
    enum = "E ::= ENUMERATED { a, b }\nKLN ::= CLASS { &n INTEGER }\n"
    inner = "U {E : v} ::= SEQUENCE { e E DEFAULT v }\n"
    outer = (
        "T {E : a} ::= SEQUENCE { x U {a}, y U {b} }\nR {KLN : b} ::= SEQUENCE { x U {a}, y U {b}, n INTEGER (0..b.&n) }\n"
        "A ::= T {b}\nB ::= R {{&n 5}}\nC {E : c} ::= SEQUENCE { x U {c}, y U {b} }\nD ::= C {b}"
    )
    one = _types(enum + inner + outer)
    texts = {
        "Lib": x683._module("Lib", enum + inner)[1],
        "Mine": x683._module("Mine", outer, "E, KLN, U FROM Lib")[1],
    }
    lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in texts.items()})
    for kinds in (one, lowered["Mine"].module.types):
        given = [
            [resolve(comp.type).components[0].default for comp in kinds[name].components[:2]]
            for name in "ABD"
        ]
        assert given == [[0, 1], [0, 1], [1, 1]], (
            given
        )  # the items a and b, and in D what c stands for
    # and a type of the name is another: X holds an instance of T, and none holds X
    text = x683.module("X ::= SEQUENCE { t T {INTEGER} }\nT {X} ::= SEQUENCE { x X }", A)
    assert compile_module(text, "hidden").recursive == {}


def test_what_is_written_in_an_actual_is_tagged_as_its_module_says():
    """9.8 and its NOTE, over the three tag defaults a template and a use of it can be written under. The SET is tagged
    as Mine says and the SEQUENCE as Lib does; a tag over a dummy is EXPLICIT (X.680 31.2.7 c), whichever wrote it."""
    seen = set()
    for what, modules in x683.SETS:
        if not what.startswith("tags, "):
            continue
        here, there = what.removeprefix("tags, ").split(" by ")
        lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in modules})
        first, second = lowered["Mine"].module.types["A"].components
        tagged = there == "AUTOMATIC"
        assert (first.tag, second.tag) == ((0, 1) if tagged else (None, None)), what
        assert not tagged or (first.explicit, second.explicit) == (False, True), what
        kind = resolve(second.type)
        assert type(kind).__name__ == "Set", what  # Mine's T, not Lib's
        own = [(comp.tag, comp.tag is not None and comp.explicit) for comp in kind.components]
        assert own == ([(0, False), (1, False)] if here == "AUTOMATIC" else [(None, False)] * 2), (
            what
        )
        # a tag written in the actual, over a CHOICE: always EXPLICIT; and the SET it is in stays as written
        written = resolve(lowered["Mine"].module.types["B"].components[1].type).components
        assert (written[0].tag, written[1].tag, written[1].explicit) == (None, 5, True), what
        # and one over the whole of the actual, by the default of Mine
        given = lowered["Mine"].module.types["C"].components[1].type
        assert [under[1:] for under in given.tags] == [(7, here == "EXPLICIT")], what
        seen.add((here, there))
    assert len(seen) == 9


def test_a_name_in_an_actual_is_the_one_of_the_module_that_writes_it():
    """9.8 b where the set is of REALs, whose ends are values of a type: Lib's `half` is another. (The tag Lib writes
    over a dummy is EXPLICIT.) And where two modules write one text, in which a name is another number in each."""
    numbers = (
        "L ::= SEQUENCE OF INTEGER\nR ::= SEQUENCE { n INTEGER }\n"
        "T ::= SEQUENCE { a SEQUENCE { v L (WITH COMPONENT (0..1)) }, b SEQUENCE { v R (WITH COMPONENTS {n (1)}) }, "
        "c SEQUENCE { v L (WITH COMPONENT (0..7)) }, d SEQUENCE { v R (WITH COMPONENTS {n (7)}) } }"
    )
    reals = (
        "S ::= SEQUENCE { s REAL (0..0.5) }\nT ::= SEQUENCE { a SEQUENCE { v REAL (0..0.5) }, b SEQUENCE { w SEQUENCE { v REAL (0.125..0.5) } }, "
        "c SEQUENCE { v REAL (0.5) }, d SEQUENCE { v REAL (0 | 0.5) }, e SEQUENCE { v REAL (0..0.5) }, f SEQUENCE { t [0] EXPLICIT REAL (0..0.5) }, "
        "g SEQUENCE { v REAL (WITH COMPONENTS {mantissa (0..7), base (2), exponent (0)}) }, h SEQUENCE { v REAL (0..0.5) } }"
    )
    for what, plain in (
        ("sets of REAL values, by the names of the module that writes them", reals),
        ("sets written alike in two modules, a name of which is another number in each", numbers),
    ):
        want = _types(plain)["T"]
        for order in itertools.permutations(dict(x683.SETS)[what]):
            lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
            for mine, wanted in zip(lowered["Mine"].module.types["T"].components, want.components):
                assert lf.meaning(mine.type) == lf.meaning(wanted.type), (what, mine.name)


def test_a_value_becomes_the_governors():
    """X.680 C.6.3: an actual value is one that maps to a value of the governor, and it is that value which the dummy
    stands for."""
    kinds = _types(
        'FAR ::= [5] INTEGER { seven(7) }\nfar FAR ::= seven\nname PrintableString ::= "Ada"\n'
        "T {INTEGER : n, IA5String : s} ::= SEQUENCE { a INTEGER DEFAULT n, b INTEGER (0..n), c IA5String DEFAULT s, d VisibleString DEFAULT s }\n"
        "U ::= T {far, name}"
    )
    first, second, third, fourth = kinds["U"].components
    assert (first.default, third.default, fourth.default) == (7, "Ada", "Ada")
    assert second.type.constraint == c.ValueRange(0, 7)
    assert (first.type.universal, third.type.name) == (2, "IA5String")


def test_a_type_for_a_value_set_selects_the_governors_values():
    """X.680 C.6.4: of the governor `INTEGER (0..5)`, a type selects those of its values the two have in common, and
    the type a dummy is stays the governor's."""
    small = "T {INTEGER (0..5) : V} ::= SEQUENCE { a V, b INTEGER (V) }\n"
    for actual, values in (
        ("INTEGER (3..9)", {3, 4, 5}),
        ("INTEGER", {0, 1, 2, 3, 4, 5}),
        ("FAR", {2, 3}),
        ("{INTEGER (3..9) | 1}", {1, 3, 4, 5}),
        ("{FAR | FAR}", {2, 3}),
    ):
        kinds = _types(f"{small}FAR ::= [5] INTEGER (2..3)\nU ::= T {{{actual}}}")
        for comp in kinds["U"].components:
            assert {n for n in range(12) if not violations(comp.type, n)} == values, (
                actual,
                comp.name,
            )
            assert (comp.type.name, comp.type.tags) == ("INTEGER", ()), actual
    # and it is tagged as the governor is
    kinds = _types(
        "FAR ::= [5] INTEGER\nT {FAR : V} ::= SEQUENCE { a V }\nU ::= T {INTEGER (0..5)}", E
    )
    assert encode_tlv(kinds["U"].encode({"a": 5})).hex() == "3005a503020105"


def test_a_type_that_leads_back_to_itself_is_one_type():
    """8.7: an instance among its own parts is itself, by whatever way; from another module, after at most one more of
    each."""
    kinds = _types(
        "List {X} ::= SEQUENCE { head X, tail List {X} OPTIONAL }\nT ::= List {INTEGER (0..7)}\n"
        "Swap {X, Y} ::= SEQUENCE { x X, y Y, next Swap {Y, X} OPTIONAL }\nU ::= Swap {INTEGER, BOOLEAN}\n"
        "Count {INTEGER : n, INTEGER : V} ::= SEQUENCE { n INTEGER (0..n), v V, next Count {n, V} OPTIONAL }\nV ::= Count {3, {1..2}}"
    )
    assert resolve(kinds["T"].components[1].type) is resolve(kinds["T"])
    swapped = resolve(kinds["U"].components[2].type)
    assert [comp.type.name for comp in swapped.components[:2]] == ["BOOLEAN", "INTEGER"]
    assert resolve(swapped.components[2].type) is resolve(kinds["U"])
    assert resolve(kinds["V"].components[2].type) is resolve(kinds["V"])
    # and so is one that leads back by way of what it includes
    modules = dict(x683.SETS)["types that lead back by way of what is included"]
    plain = _types("T ::= SEQUENCE { t T OPTIONAL }\nU ::= SEQUENCE { a INTEGER, u U OPTIONAL }")
    for order in itertools.permutations(modules):
        lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
        for name, kind in plain.items():
            assert lf.meaning(lowered["Mine"].module.types[name]) == lf.meaning(kind), name
    value = {"head": 1, "tail": {"head": 2}}
    assert encode_per(kinds["T"], value).hex() == "92"  # 1 001, and in it 0 010
    modules = dict(x683.SETS)["a template that comes back"]
    lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in modules})
    kind, seen = lowered["Mine"].module.types["T"], []
    while id(resolve(kind)) not in seen:
        seen.append(id(resolve(kind)))
        kind = resolve(kind).components[1].type
    assert len(seen) <= 4


def test_what_has_no_end_is_refused_and_nothing_else():
    """8.8: a type leads back to itself through what may be left out, or through a choice that has another way; of modules
    drawn at random, with the types that do not found one by one (`ring_modules`)."""
    refused = 0
    drawn = lf.ring_modules(400, seed=88)
    for text, endless in drawn:
        said = _verdict(text)
        if endless:
            assert any(said.startswith(f"type {name} leads back to itself") for name in endless), (
                text,
                said,
            )
            refused += 1
        else:
            assert said is None, (text, said)
    assert 100 <= refused <= 300, refused


def _steps(body: str) -> int:
    """How much notation is gone through to hold the templates of a module to 8.4 to 8.11, a node at a time."""
    steps = 0

    def counted(function):
        def call(*given):
            nonlocal steps
            steps += 1
            return function(*given)

        return call

    kept = {
        name: getattr(_LOWER, name)
        for name in ("_substitute", "_needs", "_with_actuals", "_named_in")
    }
    try:
        for name, function in kept.items():
            setattr(_LOWER, name, counted(function))
        compile_module(x683.module(body, A), "steps")
    finally:
        for name, function in kept.items():
            setattr(_LOWER, name, function)
    return steps


def test_a_template_is_held_to_its_rules_in_proportion_to_it():
    """Whether each dummy is used, and as one thing, is found in one reading of the template and not in one for each dummy;
    whether a template has an end, for all of a module at once and not for each: what is four times as long takes about
    four times as much."""

    def governed(n: int) -> str:
        params = ", ".join(f"INTEGER : n{k}, X{k}" for k in range(n))
        return f"T {{{params}}} ::= SEQUENCE {{ {', '.join(f'a{k} X{k}, b{k} INTEGER (0..n{k})' for k in range(n))} }}"

    def chain(n: int) -> str:
        links = [f"T{k} {{X}} ::= SEQUENCE {{ x X, t T{k + 1} {{X}} }}" for k in range(n)]
        return "\n".join([*links, f"T{n} {{X}} ::= SEQUENCE {{ x X }}"])

    def ring(n: int) -> str:
        links = [f"T{k} {{X}} ::= SEQUENCE {{ x X, t T{k + 1} {{X}} }}" for k in range(n)]
        return "\n".join([*links, f"T{n} {{X}} ::= CHOICE {{ x X, t T0 {{X}} }}"])

    for form in (governed, chain, ring):
        few, many = _steps(form(40)), _steps(form(160))
        assert 160 < many < 5 * few, (form.__name__, few, many)


def test_a_tag_over_what_leads_back_is_as_explicit_as_over_any_type():
    """X.680 31.2.7 c, where the tag is over a type that is still being built, and what that is has to be read: through
    the names, the fields and the templates of this module and of another, whichever is read first."""
    forms = {True: 0, False: 0}
    for modules, explicit in x683.recursive():
        for order in itertools.permutations(modules):
            lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
            part = lowered["Mine"].module.types["A"].components[0]
            assert (part.tag, part.explicit) == (1, explicit), order
        forms[explicit] += 1
    assert forms == {True: 156, False: 312}


def test_a_dummy_that_another_type_includes_is_tagged_as_one():
    """X.680 25.10 NOTE 1 and 31.2.7 c: the tag that automatic tagging gives a component of a dummy's type is EXPLICIT, also
    where COMPONENTS OF takes the component over, of a template of the module or of another one."""
    modules = dict(x683.SETS)["a dummy's component that another type includes"]
    alone = ("Mine", x683.module(f"{x683._MAYBE}\n{x683._INCLUDES}", A).replace("M ", "Mine ", 1))
    for given in ((alone,), modules, modules[::-1]):
        lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in given})
        kind = lowered["Mine"].module.types["T"]
        octets = encode_tlv(kind.encode({"a": 1, "x": {"b": True}, "s": True})).hex()
        assert octets == "300d800101a105a5038001ff8201ff", len(given)


def test_an_instance_of_each_other_kind_is_what_its_assignment_makes():
    """9.2's other references: values, classes, objects and object sets, of the module's templates and of another's."""
    for what in (
        "templates of each kind",
        "each imported as what it is",
        "each by its module's name",
    ):
        modules = dict(x683.SETS)[what]
        lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in modules})
        parts = {comp.name: comp for comp in lowered["Mine"].module.types["T"].components}
        pair = resolve(parts["p"].type).components
        assert (pair[0].type.name, pair[1].default) == ("BOOLEAN", 6), what  # Mine's Num and few
        assert pair[1].type.constraint == c.ValueRange(0, 7), what  # Lib's Num
        assert pair[2].type.constraint == c.ValueRange(2, 6), what  # Lib's few, and Mine's
        assert [n for n in range(9) if not violations(parts["f"].type, n)] == [2, 6], what
        assert parts["r"].default == 24.0, what  # 6 * 2 ** 2
        assert parts["i"].type.constraint == c.ValueRange(0, 7) and parts[
            "i"
        ].type.table_values == (1,), what
        assert parts["v"].type.name == "BOOLEAN" and parts["v"].type.table_values == (True,), what
        assert parts["n"].type.table_values == (6,) and parts["o"].type.table_values == (6, 2), what


def test_a_template_of_another_hands_its_dummies_on():
    """9.2 where a class, a value or a set is one more template's: each instance has the values it was asked for."""
    kinds = _types(
        "KA {INTEGER : v} ::= CLASS { &n INTEGER DEFAULT v }\nKB {INTEGER : v} ::= KA {v}\nKC {INTEGER : v} ::= KB {v}\n"
        "THREE ::= KC {3}\nFOUR ::= KC {4}\no THREE ::= {}\np FOUR ::= {}\n"
        "L ::= SEQUENCE OF INTEGER\nv {INTEGER : n} L ::= {n, 1}\nw {INTEGER : n} L ::= v {n}\n"
        "V {INTEGER : W} INTEGER ::= {0 | W}\nX {INTEGER : W} INTEGER ::= {V {{1 | W}}}\n"
        "A ::= SEQUENCE { a INTEGER DEFAULT o.&n, b INTEGER DEFAULT p.&n, c L DEFAULT w {5}, d X {{2..3}} }"
    )
    parts = kinds["A"].components
    assert [comp.default for comp in parts[:3]] == [3, 4, [5, 1]]
    assert [n for n in range(6) if not violations(parts[3].type, n)] == [0, 1, 2, 3]


def test_a_dummy_that_governs_is_what_its_actual_is():
    """8.3 with 8.4: a name in capitals that governs may stand for a type or for a class, and what it governs is then a
    value or a value set, or an object or an object set, whatever the module calls by that name."""
    kinds = _types(
        x683._KLN
        + "NUM ::= CLASS { &m BOOLEAN }\nw INTEGER ::= 5\nv {NUM} NUM ::= w\nV {NUM} NUM ::= {w | 2}\n"
        "q KLN ::= {&n 7}\no {NUM} NUM ::= q\nS {NUM} NUM ::= {q | {&n 6}}\n"
        "A ::= SEQUENCE { a INTEGER DEFAULT v {INTEGER}, b V {INTEGER}, c INTEGER (o {KLN}.&n), d INTEGER (S {KLN}.&n) }"
    )
    first, *sets = kinds["A"].components
    assert first.default == 5
    taken = [[n for n in range(9) if not violations(comp.type, n)] for comp in sets]
    assert taken == [[2, 5], [7], [6, 7]]


def test_an_actual_may_be_what_another_object_has():
    """9.5: an Object is any of X.681 11.3's, and an ObjectSet any of 12.3's, so one another object has, or an instance."""
    kinds = _types(
        x683._HELD
        + "A ::= SEQUENCE { a T {o.&o}, b T {ob {11}}, c U {{o.&O}}, d U {{Ob {13}}}, e U {{o.&o | ob {1}}}, "
        "f U {o.&O}, g U {Ob {12}} }"
    )
    taken = [
        [n for n in range(-1, 16) if not violations(comp.type, n)] for comp in kinds["A"].components
    ]
    assert taken == [[*range(8)], [*range(12)], [8, 9], [2, 13], [1, 7], [8, 9], [2, 12]]


def test_the_worked_examples_mean_what_the_standard_says_of_them():
    """The structures of Annex A, by the types they make."""
    kinds = _types(x683._LIMITS + "A ::= Pdu {mine}", E)
    level, text, refs = (comp.type for comp in kinds["A"].components)
    assert level.constraint == c.ValueRange(0, 10)
    assert (
        str(text.constraint) == "(SIZE (0..2000))"
        and str(resolve(refs).element.constraint) == "(SIZE (0..100))"
    )
    kinds = _types(
        'greeting {IA5String : name} IA5String ::= {"Dear ", name, "!"}\nA ::= SEQUENCE { g IA5String DEFAULT greeting {"Ada"} }'
    )
    assert kinds["A"].components[0].default == "Dear Ada!"
    for more, actual in (("more", '"c"'), ("More", '{"c" | "d"}')):
        kinds = _types(
            f'Few {{IA5String : {more}}} IA5String ::= {{"a" | "b" | {more}}}\nA ::= Few {{{actual}}}'
        )
        taken = {text for text in "abcde" if not violations(kinds["A"], text)}
        assert taken == {"a", "b", *actual.replace('"', "").strip("{}").split(" | ")}, more
    kinds = _types(
        x683._FAULTS
        + 'Mine SPELLED ::= {{CODE "E001"} | {CODE "E002"}}\nA ::= SEQUENCE { c SPELLED.&code ({Mine}), d NUMBERED.&code, e NAMED.&code }'
    )
    spelled, numbered, named = (comp.type for comp in kinds["A"].components)
    assert spelled.table_values == ("E001", "E002")
    assert [n for n in range(6) if not violations(numbered, n)] == [1, 2, 3]
    assert [n for n in range(3) if not violations(named, n)] == [0, 1]
    kinds = _types(
        x683._KINDS
        + "A ::= INSTANCE OF TYPE-IDENTIFIER ({All {{{IA5String IDENTIFIED BY {1 2 3}}}}})"
    )
    ident, value = (comp.type for comp in resolve(kinds["A"]).components)
    assert ident.table_values == (Oid((1, 2, 1)), Oid((1, 2, 2)), Oid((1, 2, 3)))
    assert [row["&Type"].name for row in value.table.rows] == ["INTEGER", "BOOLEAN", "IA5String"]


def test_a_parameterized_abstract_syntax_has_a_type_once_it_has_its_actuals():
    """10: the parameters left in an abstract syntax's type are its parameters, and `&Type` of the object it is with
    them is that type."""
    kinds = _types(
        x683._KLN
        + "Pdu {KLN : Os, INTEGER : bound} ::= SEQUENCE { o KLN.&n ({Os}), n INTEGER (0..bound) }\nMine KLN ::= {{&n 1}}\n"
        "syntax {INTEGER : bound} ABSTRACT-SYNTAX ::= {Pdu {{Mine}, bound} IDENTIFIED BY {1 2 5}}\nT ::= syntax {7}.&Type"
    )
    first, second = (comp.type for comp in kinds["T"].components)
    assert first.table_values == (1,) and second.constraint == c.ValueRange(0, 7)


# --- modules ----------------------------------------------------------------------------------------------------------


def test_modules_say_one_thing_in_any_order():
    """Templates of one module used by another, over every order of the modules they are in: one meaning."""
    for what, modules in x683.SETS:
        found = {}
        for order in itertools.permutations(modules):
            lowered = _LOWER.lower_modules({name: parse_module(text, name) for name, text in order})
            said = "\n".join(front_corpus.type_inventory(lowered["Mine"]))
            found.setdefault(said, lowered)
        assert len(found) == 1, (what, list(found))
    assert len(x683.SETS) >= 15
    modules = dict(x683.SETS)["templates of three modules"]
    types = _LOWER.lower_modules({name: parse_module(text, name) for name, text in modules})[
        "Mine"
    ].module.types
    of_each = {}
    for name in "TUV":
        for part in types[name].components:
            for leaf in resolve(part.type).components[1:]:
                values = [n for n in range(12) if not violations(leaf.type, n)]
                of_each.setdefault(f"{part.name}.{leaf.name}", set()).add(tuple(values))
    # `few` is 1 in Low, 2 in Mid and 3 in Mine, and T, U and V hand on the same set
    assert of_each == {
        "a.v": {(3, 9)}, "a.w": {(1, 3, 9)}, "b.v": {(2, 3, 9)}, "b.w": {(1, 2, 3, 9)}, "c.v": {(2,)}, "c.w": {(1, 2)},
    }  # fmt: skip


def test_modules_that_are_none_are_refused_in_any_order():
    """What each of a set's modules is refused with, or that it is not, over every order they are read in: what is
    wrong with a template is the module's that writes it, and what is wrong with a use the one's that uses it."""
    for what, modules, words in x683.NO_SETS:
        for order in itertools.permutations(modules):
            given = [front_corpus.Module("s", name, text) for name, text in order]
            found = front_corpus.census(given, ["s"])
            for name, _ in modules:
                row = found[f"s/{name}"]
                assert (row["status"] == "compiled") == (name not in words), (what, name, row)
                assert words.get(name, "") in row.get("message", ""), (what, name, row)
    assert len(x683.NO_SETS) >= 10
