"""JER encoding instructions that a module has for its types (X.680 31.3, 54; X.697 (02/2021) 8 to 13).

`asn1_x697_notation` has the texts. A row is a module, a value and the JSON that the clauses give the value, worked by
hand, or what a refusal says. Nobody works out by hand what modules of everything at once give their types, so those
made at random are held to `Clauses`, which writes the final instructions of each type before it by the clauses alone:
the front end is to make the same types of both. `test_cpp_asn1_front` and `test_cpp_asn1_lower` hold the C++ twin to
the same texts.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import io
import os
import random
import tempfile

from bcir.asn1 import tool
from bcir.asn1.admit import same_value
from bcir.asn1.cgen import UPER, generate
from bcir.asn1.cgen_der import DER
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.jer import (
    Array,
    Base64,
    JerInstructions,
    Name,
    Not,
    as_written,
    decode_jer,
    encode_jer,
)
from bcir.asn1.jer_bounded import JerBoundedError
from bcir.asn1.jer_plan import compile_plan
from bcir.asn1.schema import Component, Primitive, Reference, Sequence, instructed
from bcir.asn1.tags import Asn1Error, Universal
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.__main__ import main as compiler
from bcir.frontends.asn1.corpus import Module, census, type_inventory
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError, lower_modules
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_x697_notation as notation
from bcir.tests.asn1_jer_peer import Peer
from bcir.tests.test_asn1_if7 import _cli

_ROWS = (*notation.SAID, *notation.TOGETHER)
#: How many sets of modules are made at random.
_DRAWN = 600 if os.environ.get("BCIR_THOROUGH") == "1" else 40


def _compiled(texts) -> dict[str, dict]:
    """The types of each of the modules `texts`, which are compiled together."""
    lowered = lower_modules({name: parse_module(text, name) for name, text in texts})
    return {name: made.module.types for name, made in lowered.items()}


def _type(row):
    """The type T of the first module of a row."""
    return _compiled(row.texts)[row.texts[0][0]]["T"]


@functools.cache
def _texts() -> tuple:
    """Each set of modules that is read: those of the rows, and those made at random."""
    drawn = (notation.drawn(random.Random(seed)) for seed in range(_DRAWN))
    return (*(row.texts for row in _ROWS), *drawn)


def _means(types: dict[str, dict], instructed: bool = True) -> dict:
    """What the types of modules are, or what they are to every rule but JER."""
    return {
        name: {of: lf.meaning(kind, 14, (), instructed) for of, kind in sorted(kinds.items())}
        for name, kinds in types.items()
    }


@functools.cache
def _spelled(texts) -> tuple:
    return notation.Clauses(texts).spelled_out()


def _refusal(asked, *args, **options) -> str | None:
    """What a refusal of `asked` says, or None where there is none."""
    try:
        asked(*args, **options)
    except (Asn1SyntaxError, Asn1SemanticError, Asn1Error) as error:
        return str(error)
    return None


# --- the clauses ----------------------------------------------------------------------------------------------------


def test_each_rule_gives_a_value_the_text_that_the_clause_says():
    for row in _ROWS:
        kind = _type(row)
        text = encode_jer(kind, row.value)
        assert text == row.json.encode(), (row.clause, row.texts, text)
        assert encode_jer(kind, decode_jer(text, kind)) == text, (row.clause, row.texts)


def test_what_no_module_may_write_is_refused_by_name():
    for clause, body, words in notation.REFUSED:
        said = _refusal(compile_module, notation.module(body), "x697")
        assert said is not None and words in said, (clause, body, said)


def test_a_type_that_the_clauses_forbid_is_told_where_json_is_asked_for():
    """Clauses 14 to 19 are JER's alone: every other rule has the type that such a module writes."""
    for clause, body, words in notation.HELD:
        kind = compile_module(notation.module(body), "x697").types["T"]
        value = random_value(kind, random.Random(0), budget=Budget())
        for said in (
            _refusal(encode_jer, kind, value),
            _refusal(decode_jer, b"0", kind),
            _refusal(compile_plan, kind, module="M", type_name="T"),
        ):
            assert said is not None and words in said, (clause, body, said)
        for rule in ("der", "coer", "uper", "cxer"):
            octets = tool.encode(kind, value, rule)
            assert same_value(kind, tool.decode(kind, octets, rule), value), (clause, body, rule)


def test_the_module_that_writes_a_name_is_told_that_it_is_none():
    """Of two that take from each other, whatever they are called."""
    for names in (("M", "Lib"), ("Z", "Lib"), ("M", "Zib"), ("Lib", "M")):
        for texts, one in notation.told(*names):
            rows = census([Module("s", name, text) for name, text in texts], ["s"])
            stages = {name: rows[f"s/{name}"]["stage"] for name in names}
            assert stages == {name: "lower" if name == one else "import" for name in names}, (
                texts,
                rows,
            )
            assert "a JER NAME: 'gone' is neither" in rows[f"s/{one}"]["message"], rows


# --- every type that a module writes -----------------------------------------------------------------------------


def test_a_type_ends_with_the_instructions_that_the_clauses_give_it():
    given = collections.Counter()
    for texts in _texts():
        mine = _means(_compiled(texts))
        assert _means(_compiled(_spelled(texts))) == mine, (texts, _spelled(texts))
        for types in mine.values():
            given.update(each.split("(")[0] for made in types.values() for each in made[2])
    assert all(given[word] > _DRAWN // 4 for word in ("Array", "Base64", "ObjectAs", "Text")), given
    assert given["Unwrapped"] > _DRAWN // 4 and not given["Name"], given


def test_a_value_has_one_text_whichever_way_its_type_has_its_instructions():
    """The type of a module and that of the one that is spelled out: one JSON, and one refusal where clauses 14 to 19
    forbid what they end with. But an identifier that a TEXT of a control section names need not be of every
    enumeration that the section gives it to; the one of a prefix is to be of its own (18.1.1)."""
    seen = collections.Counter()
    for texts in _texts()[len(_ROWS) :]:
        others = _compiled(_spelled(texts))
        for name, types in _compiled(texts).items():
            for of, kind in types.items():
                other = others[name][of]
                mine, its = _refusal(as_written, kind), _refusal(as_written, other)
                if mine or its:
                    only = "a TEXT instruction names " in (its or "")
                    assert mine == its or only, (texts, name, of, mine, its)
                    seen["refused"] += 1
                    continue
                try:
                    value = random_value(kind, random.Random(len(seen)), budget=Budget())
                except GenerationRefused:
                    continue
                text = encode_jer(kind, value)
                assert text == encode_jer(other, value), (texts, name, of, text)
                assert encode_jer(other, decode_jer(text, other)) == text, (texts, name, of, text)
                seen["written"] += 1
    assert seen["written"] > 2 * _DRAWN and seen["refused"] > 2 * _DRAWN, seen


def test_no_order_of_the_definitions_gives_a_type_another_instruction():
    rng = random.Random(13)
    for texts in _texts():
        mine = _means(_compiled(texts))
        for _ in range(2):
            modules = [parse_module(text, name) for name, text in texts]
            for module in modules:
                rng.shuffle(module.assignments)
            rng.shuffle(modules)
            lowered = lower_modules({module.name: module for module in modules})
            types = {name: made.module.types for name, made in lowered.items()}
            assert _means(types) == mine, [print_module(module) for module in modules]


def test_an_instruction_is_nothing_to_any_other_rule():
    """X.680 31.1.4: the module without a single one has the same types to all but JER, down to the tags."""
    for k, texts in enumerate(_texts()):
        without = tuple((name, notation.plain(text)) for name, text in texts)
        # but for what the rows have in a constraint, where it is nothing to JER either (X.697 13.3.3)
        assert k < len(_ROWS) or not any("JER" in text for _, text in without), without
        mine = _means(_compiled(texts), instructed=False)
        assert _means(_compiled(without), instructed=False) == mine, (texts, without)
    # and a list is called by the type of its elements (X.680 26.10), in C as elsewhere
    body = "T ::= SEQUENCE { a SEQUENCE OF [JER: NOT ARRAY] A, b A, c [JER: BASE64] B }\n"
    body += "A ::= [JER: ARRAY] SEQUENCE { x INTEGER (0..9) }\nB ::= OCTET STRING (SIZE (4))"
    texts = notation.module(body), notation.plain(notation.module(body))
    kinds = [compile_module(text, "x697").types for text in texts]
    assert [each["T"].components[0].type.name for each in kinds] == ["SEQUENCE OF A"] * 2
    made = [generate(each, ["T"], prefix="t_", rules=[UPER, DER]) for each in kinds]
    assert made[0].source == made[1].source and made[0].header == made[1].header


def test_a_module_with_instructions_prints_as_it_rereads():
    alone = [notation.module(body) for body, _ in notation.PASSED_OVER]
    for text in (*alone, *(text for texts in _texts() for _, text in texts)):
        module = parse_module(text, "x697")
        printed = print_module(module)
        assert parse_module(printed, "x697") == module, (text, printed)
        assert print_module(parse_module(printed, "x697")) == printed, (text, printed)


# --- what tells two types apart ------------------------------------------------------------------------------------

_LONG = ", ".join(f'i{k} AS "{"x" * 40}{k}"' for k in range(40))

#: Two types of one module that have the same values, and are the same but for an instruction.
_APART = (
    ("SEQUENCE { a INTEGER }", "[JER: ARRAY] SEQUENCE { a INTEGER }"),
    ("OCTET STRING", "[JER: BASE64] OCTET STRING"),
    ("SEQUENCE { a INTEGER }", 'SEQUENCE { a [JER: NAME AS "b"] INTEGER }'),
    ('SEQUENCE { a [JER: NAME AS "b"] INTEGER }', 'SEQUENCE { a [JER: NAME AS "c"] INTEGER }'),
    ('SEQUENCE { a [JER: NAME AS "CAPITALIZED"] INTEGER }', "SEQUENCE { a [JER: NAME AS CAPITALIZED] INTEGER }"),
    ("CHOICE { a NULL, b NULL }", 'CHOICE { a [JER: NAME AS "c"] NULL, b NULL }'),
    ("ENUMERATED { a, b }", '[JER: TEXT a AS "c"] ENUMERATED { a, b }'),
    ("ENUMERATED { a, b }", "[JER: TEXT ALL AS UPPERCASED] ENUMERATED { a, b }"),
    (
        f"[JER: TEXT {_LONG}] ENUMERATED {{ {', '.join(f'i{k}' for k in range(40))} }}",
        f"[JER: TEXT {_LONG[:-1]}y\"] ENUMERATED {{ {', '.join(f'i{k}' for k in range(40))} }}",
    ),
    ("SET OF SEQUENCE { k UTF8String, v NULL }", "[JER: OBJECT] SET OF SEQUENCE { k UTF8String, v NULL }"),
    ("CHOICE { a NULL, b INTEGER }", "[JER: UNWRAPPED] CHOICE { a NULL, b INTEGER }"),
    # where a type leads back to itself, which the inventory has by its name
    ("[JER: ARRAY] SEQUENCE { n T OPTIONAL }", "[JER: ARRAY] SEQUENCE { n [JER: NOT ARRAY] T OPTIONAL }"),
    ("SEQUENCE OF T", "SEQUENCE OF [JER: ARRAY] T"),
)  # fmt: skip


def test_types_that_an_instruction_tells_apart_have_two_inventories_and_two_plans():
    for one, other in _APART:
        made = [compile_module(notation.module(f"T ::= {body}"), "x697") for body in (one, other)]
        kinds = [each.types["T"] for each in made]
        assert type_inventory(made[0]) != type_inventory(made[1]), (one, other)
        assert repr(kinds[0]) != repr(kinds[1]) or " T" in one, (one, other)
        if "OF [JER: ARRAY] T" in other:
            continue  # of a type that has no plan
        plans = [compile_plan(kind, module="M", type_name="T") for kind in kinds]
        assert plans[0].serialize() != plans[1].serialize(), (one, other)


def test_types_with_the_same_instructions_are_the_same_wherever_these_are_written():
    """In whichever order, each being for itself (X.697 9.8), before the type or in a control section."""
    text = 'TEXT a AS "x"'
    for one, other in (
        ("T ::= [JER: ARRAY] [JER: BASE64] SEQUENCE {}", "T ::= [JER: BASE64] [JER: ARRAY] SEQUENCE {}"),
        (f"T ::= [JER: {text}] ENUMERATED {{ a }}", f"T ::= ENUMERATED {{ a }}\nENCODING-CONTROL JER [{text}] ALL"),
    ):  # fmt: skip
        made = [compile_module(notation.module(body), "x697") for body in (one, other)]
        kinds = [each.types["T"] for each in made]
        assert type_inventory(made[0]) == type_inventory(made[1]), (one, other)
        assert repr(kinds[0]) == repr(kinds[1]) and kinds[0].final_instructions(), (one, other)
        assert kinds[0].final_instructions() == kinds[1].final_instructions(), (one, other)


def test_the_plan_of_a_type_is_that_of_its_final_instructions():
    """However they came to it, where no part of it is told by a reference to the whole; and one who has the plan alone
    reads the rows' texts by them, and writes them."""
    read = same = 0
    for row in _ROWS:
        kind, other = _type(row), _compiled(_spelled(row.texts))[row.texts[0][0]]["T"]
        try:
            plan = compile_plan(kind, module="M", type_name="T")
        except (
            JerBoundedError
        ) as error:  # 41: a table has not what a value beside an open type tells
            assert "41 encodes an open type" in str(error), (row, error)
            continue
        peer = Peer(plan.serialize())
        recursive = any(node.kind == "ref" for node in peer.nodes.values())
        if not recursive and _refusal(as_written, other) is None:
            its = compile_plan(other, module="M", type_name="T")
            assert its.serialize() == plan.serialize(), row
            same += 1
        value = peer.read(row.json)
        assert peer.write(value) == row.json, (row, value)
        read += 1
    assert min(read, same) > 0.9 * len(_ROWS), (read, same)


def test_what_a_caller_gives_comes_after_what_the_module_gives():
    body = 'T ::= [JER: ARRAY] SEQUENCE { a [JER: NAME AS "b"] [JER: BASE64] OCTET STRING }'
    kind = compile_module(notation.module(body), "x697").types["T"]
    comp, value = kind.components[0], {"a": b"\x01"}
    given = lambda *each: JerInstructions().assign(kind, Not(Array)).assign(*each)  # noqa: E731
    for instructions, text in (
        (None, b'["AQ=="]'),
        (JerInstructions(), b'["AQ=="]'),
        (given(kind), b'{"b":"AQ=="}'),
        (given(comp, Name("c")), b'{"c":"AQ=="}'),
        (given(comp, Not(Name)), b'{"a":"AQ=="}'),
        (given(comp.type, Not(Base64)), b'{"b":"01"}'),
        (None, b'["AQ=="]'),  # and it is nothing to the type
    ):
        assert encode_jer(kind, value, instructions=instructions) == text, text
        assert decode_jer(text, kind, instructions=instructions) == value, text


def test_a_type_is_asked_for_its_instructions_until_all_that_it_names_are_there():
    """Types that name one another are built one after the other, and one may be encoded meanwhile, as far as its values
    reach. What the others are given counts as soon as they are there, and so does what is wrong with it, whoever gives
    the type its instructions."""
    number, octets = Primitive(Universal.INTEGER, "I"), Primitive(Universal.OCTET_STRING, "O")
    for own in (lambda: None, JerInstructions):
        for later in (octets, number):
            types: dict = {}
            named = Component("o", Reference("Later", types), 1, optional=True)
            box, instructions = Sequence((Component("n", number, 0), named), "Box"), own()
            assert encode_jer(box, {"n": 1}, instructions=instructions) == b'{"n":1}', own
            types["Later"] = instructed(later, {Base64: Base64()})
            if later is octets:
                text = encode_jer(box, {"n": 1, "o": b"\x01"}, instructions=instructions)
                assert text == b'{"n":1,"o":"AQ=="}', (own, text)
                continue
            try:
                text = encode_jer(box, {"n": 1}, instructions=instructions)
            except Asn1Error as refused:
                assert "15.2 restricts BASE64" in str(refused), (own, refused)
            else:
                raise AssertionError((own, text))


# --- the instructions of other encoding rules ------------------------------------------------------------------------


def test_what_is_passed_over_is_told():
    """No rule here has a use for XER's instructions (X.693 8, 9) or for those of an encoding reference that nobody
    knows (X.680 31.3.2): the module says which it has, and the command line does, of each at its first."""
    for body, passed in notation.PASSED_OVER:
        module = parse_module(notation.module(body), "x697")
        assert module.ignored == passed, (body, module.ignored)
        assert type_inventory(lower_modules({"M": module})["M"]), body
    text = notation.module(
        'U ::= [XER: NAME AS "y"] INTEGER\nT ::= SEQUENCE { a [XER: NAME AS "x"] INTEGER,\n  b [OWN: 1] NULL OPTIONAL }'
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.asn1")
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
        asked = ("transcode", "-m", path, "-t", "T", "--from", "der", "--to", "cjer")
        code, out, said = _cli(*asked, data=bytes.fromhex("3003800107"))
        assert (code, out.strip()) == (0, '{"a":7}'), (code, out, said)
        beginnings = [line.split(" encoding ")[0] for line in said.splitlines()]
        assert beginnings == [f"asn1: {path}:2: the XER", f"asn1: {path}:4: the OWN"], said
        for mode, told in (("--list", 2), ("--print", 2), ("--check", 0)):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                assert compiler([mode, path]) == 0, mode
            beginnings = [line.split(" encoding ")[0] for line in err.getvalue().splitlines()]
            assert beginnings == [f"{path}:2: the XER", f"{path}:4: the OWN"][:told], (
                mode,
                err.getvalue(),
            )
            assert bool(out.getvalue()) == (mode != "--check") and "XER" not in out.getvalue(), mode
