"""X.692 (02/2021), the Encoding Control Notation, rule by rule.

`asn1_x692_rules` has the rows. The notation is asked here: what each row of it is, that a module's canonical text reads
back as the same tree and is its own canonical text, for the rows and for trees made at random, and that a text one item
away from a module is a module or refused, and nothing else. Then what the names stand for: the verdict of each row, the
structures that types and renames clauses generate, and what sets hold.
"""

from __future__ import annotations

import functools
import random
from dataclasses import replace

from bcir.asn1 import ecn_notation as notation
from bcir.asn1.ecn_classes import BOUNDED, BUILTIN, SIZED
from bcir.asn1.ecn_defined import read
from bcir.asn1.ecn_generated import Implicit
from bcir.asn1.ecn_spec import LinkError, Reference, link
from bcir.asn1.ecn_structure import BUILT, shown
from bcir.asn1.ecn_transforms import Kind, Source, chain
from bcir.asn1.values import value_shown
from bcir.frontends.asn1 import compile_module, lower_modules, parse_module
from bcir.tests.asn1_x692_rules import (
    CHANGES,
    ELSEWHERE,
    HARBOUR,
    LINK,
    NO_TURNS,
    NOTATION,
    PIER,
    SETS,
    STRUCTURES,
    SYNTAX,
    TABLE_2,
    TRANSFORMS,
    edm,
    linked,
)
from bcir.tests.asn1_x693_rows import APART


def _read(text: str, **options):
    """The tree of a text, or what its refusal says."""
    try:
        return notation.parse(text, **options)
    except notation.EcnSyntaxError as refusal:
        return str(refusal)


def _is_itself(module) -> str:
    text = notation.write(module)
    again = notation.parse(text, extensions=set(module.extensions))
    assert again == module, (text, again)
    assert notation.write(again) == text
    return text


def test_each_rule_of_the_notation_gives_its_verdict():
    for row in NOTATION:
        got = _read(edm(row.text))
        if row.refused is None:
            assert not isinstance(got, str), (row, got)
            _is_itself(got)
        else:
            assert isinstance(got, str) and row.refused in got, (row, got)


def test_a_refusal_says_where_the_text_is_wrong():
    text = "Yard ENCODING-DEFINITIONS ::= BEGIN\n  #Crane ::= #INT\n  #Lift ::= #BOOL (0..1)\nEND"
    assert _read(text).startswith("3:19: #BOOL takes neither bounds nor a size"), _read(text)
    assert _read("Yard ENCODING-DEFINITIONS ::= BEGIN\n\n #Crane = #INT END").startswith("3:9: ")


def test_two_texts_of_one_module_have_one_digest():
    one = "Yard ENCODING-DEFINITIONS ::= BEGIN #A ::= #INT (5..5) a #A ::= { ENCODE WITH { b|C } } END"
    two = """Yard  -- the yard -- ENCODING-DEFINITIONS ::=
    BEGIN /* its only class */ #A::=#INT(5)
      a #A ::= {ENCODE WITH{ b UNION C }}
    END"""
    assert notation.digest(notation.parse(one)) == notation.digest(notation.parse(two))
    assert notation.digest(notation.parse(one)) != notation.digest(
        notation.parse(one.replace("#A", "#B"))
    )


def test_a_text_of_several_modules_gives_them_in_order():
    both = edm("#Crane ::= #INT") + " Dock LINK-DEFINITIONS ::= BEGIN ENCODE #Crane WITH DER END"
    yard, dock = notation.parse_modules(both)
    assert (yard.name, dock.name) == ("Yard", "Dock") and isinstance(dock, notation.Elm)
    assert "holds 2 modules" in _read(both)


# --- trees made at random -------------------------------------------------------------------------------------


class _Trees:
    """Modules made at random, as trees: every production of the notation that a tree can show."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def some(self, make, least=0, most=3) -> tuple:
        return tuple(make() for _ in range(self.r.randint(least, most)))

    def small(self) -> str:
        return self.r.choice(("arm", "b", "hook-1", "zero", "x9"))

    def word(self) -> str:
        return self.r.choice(("Arm", "Hooks", "NEXT", "SIZE-1", "Z"))

    def klass(self) -> str:
        return self.r.choice(("#Arm", "#Hook-1", "#Z"))

    def items(self, depth: int = 2) -> tuple:
        N, r = notation, self.r
        return tuple(
            N.Group(
                r.choice("{([") if depth else "(",
                self.items(depth - 1) if depth else (N.Atom("number", "1"),),
            )
            if r.random() < 0.3
            else r.choice(
                (
                    N.Atom("word", "ANY"),
                    N.Atom("name", "left"),
                    N.Atom("number", "17"),
                    N.Atom("realnumber", "1.5"),
                    N.Atom("bstring", r.choice(("", "0110"))),
                    N.Atom("hstring", "0AF"),
                    N.Atom("cstring", 'a "quote" é'),
                    N.Atom("class", "#OUTER"),
                    N.Atom("punct", "|"),
                )
            )
            for _ in range(r.randint(1, 4))
        )

    def ref(self, name: str) -> notation.Ref:
        actuals = self.some(self.items, 1) if self.r.random() < 0.2 else None
        return notation.Ref(name, self.r.choice((None, None, "Harbour")), actuals)

    def range(self, low: int = -9) -> notation.Range:
        a, b = sorted((self.r.randint(low, 9), self.r.randint(low, 9)))
        return notation.Range(
            *self.r.choice(((a, b), (a, None), (a, a)) + (((None, b),) if low < 0 else ()))
        )

    def structure(self, depth: int = 3):
        N, r = notation, self.r
        tagged = r.random() < 0.2
        if depth and r.random() < 0.6:
            size = None
            if r.random() < 0.4:
                ref = N.Ref(r.choice(("#REPETITION", "#SET-OF")))
                parts = (N.Part(r.choice((None, "item")), self.structure(depth - 1)),)
                size = r.choice((None, self.range(0)))
            else:
                ref = N.Ref(r.choice(("#SEQUENCE", "#CONCATENATION")))
                parts = tuple(
                    N.Part(
                        name,
                        self.structure(depth - 1),
                        r.choice((None, N.Ref("#OPTIONAL"), N.Ref("#Maybe"))),
                    )
                    for name in r.sample(("a", "b-2", "size", "with"), r.randint(0, 3))
                )
            element = N.Build(ref, parts, size)
        else:
            name = r.choice(sorted(BOUNDED) + sorted(SIZED) + ["#BOOL", "#Arm"])
            element = N.Field(
                N.Ref(name) if name in BUILTIN else self.ref(name),
                self.range() if name in BOUNDED and r.random() < 0.7 else None,
                self.range(0) if name in SIZED and r.random() < 0.7 else None,
            )
        if not tagged:
            return element
        return N.Tagged(N.Ref(r.choice(("#TAG", "#Mark"))), r.choice((None, 0, 77)), element)

    def set(self):
        if self.r.random() < 0.4:
            return self.r.choice(
                (notation.Ref("DER"), notation.Ref("PER-BASIC-ALIGNED"), self.ref(self.word()))
            )
        return notation.SetOf(
            self.some(lambda: self.ref(self.r.choice((self.small(), self.word()))), 1)
        )

    def combined(self) -> notation.Combined:
        return notation.Combined(self.set(), self.r.choice((None, self.set())))

    def mapping(self, depth: int):
        N, r = notation, self.r
        kind = r.choice(("fields", "ordered", "values", "transforms", "distribution", "bits"))
        data = ()
        if kind == "values":
            data = self.some(lambda: (self.items(), self.items()), 1)
        elif kind == "transforms":
            data = self.some(lambda: self.object(depth - 1), 1)
        elif kind == "distribution":
            data = tuple(
                ((n * 10, n * 10 + r.randint(0, 9)), self.small())
                for n in range(-2, r.randint(-1, 3))
            )
            data += r.choice(((), ((None, self.small()),)))
        elif kind == "bits":
            data = tuple(
                ((n * 4, n * 4 + w), ("0010", f"{2 + w:04b}"))
                for n, w in enumerate((0, 3, 1)[: r.randint(1, 3)])
            )
        by_set = r.random() < 0.4
        encoding = (
            r.choice((N.Ref("BER"), self.ref(self.word()))) if by_set else self.object(depth - 1)
        )
        return N.ByMapping(self.ref(self.klass()), kind, data, encoding, by_set)

    def or_use_set(self, depth: int):
        return notation.USE_SET if self.r.random() < 0.3 else self.object(depth - 1)

    def object(self, depth: int = 3):
        N, r = notation, self.r
        kind = r.randrange(9) if depth > 0 else r.randrange(3)
        if kind == 0:
            return self.ref(self.small())
        if kind == 1:
            return N.Syntax(self.items())
        if kind == 2:
            oid = r.choice((None, (2, 1, 9)))
            return N.NonEcn(oid, r.choice((" x < y; ", "\n { any } -- not a comment\n", " «é» ")))
        if kind == 3:
            return N.EncodeWith(self.combined())
        if kind == 4:
            return N.EncodeDecode(self.object(depth - 1), self.object(depth - 1))
        if kind == 5:
            return N.Options(self.some(lambda: self.object(depth - 1), 1), self.object(depth - 1))
        if kind == 6:
            return self.mapping(depth)
        parts = []
        for _ in range(r.randint(0, 3)):
            name = r.choice((None, self.small()))
            optional = None if name is None or r.random() < 0.5 else self.or_use_set(depth)
            tag = r.choice((None, None, self.or_use_set(depth)))
            parts.append(N.ComponentEncoding(name, tag, self.or_use_set(depth), optional))
        structured = r.choice(
            (None, (None, self.or_use_set(depth)), (self.or_use_set(depth), self.or_use_set(depth)))
        )
        return N.EncodeStructure(tuple(parts), structured, r.choice((None, self.combined())))

    def parameters(self):
        N, r = notation, self.r
        if r.random() < 0.6:
            return None
        return r.choice(
            (
                (N.Parameter("#X"),),
                (N.Parameter("ref", "REFERENCE"), N.Parameter("Rest", "ENCODINGS")),
                (N.Parameter("obj", self.ref("#Arm")), N.Parameter("Objs", N.Ref("#INT"))),
                (
                    N.Parameter("width", (N.Ref("#CONDITIONAL-INT"), "&size")),
                    N.Parameter("n", "INTEGER"),
                ),
            )
        )

    def assignment(self) -> notation.Assignment:
        N, r = notation, self.r
        kind = r.choice(("class", "object", "set"))
        if kind == "class":
            return N.Assignment(kind, self.klass(), self.structure(), None, self.parameters())
        if kind == "object":
            return N.Assignment(
                kind, self.small(), self.object(), self.ref(self.klass()), self.parameters()
            )
        return N.Assignment(
            kind, self.word().replace("SIZE-1", "Q"), self.combined(), None, self.parameters()
        )

    def source(self) -> notation.ModuleRef:
        return notation.ModuleRef(
            self.r.choice(("Harbour", "Pier")), self.r.choice((None, (1, 0, 8571)))
        )

    def symbol(self) -> notation.Symbol:
        name = self.r.choice((self.klass(), self.small(), "Hooks"))
        return notation.Symbol(
            name,
            "Pier" if name[0] == "#" and self.r.random() < 0.3 else None,
            self.r.random() < 0.2,
        )

    def imports(self) -> tuple:
        return self.some(
            lambda: notation.Import(
                self.some(self.symbol, 1), self.source(), self.r.choice((None, "SUCCESSORS"))
            )
        )

    def generation(self) -> notation.Generation:
        N, r = notation, self.r

        def region():
            return N.Region(
                N.Ref(self.klass(), r.choice((None, "Pier"))), self.some(self.small, 0, 2)
            )

        def change():
            return N.NameChange(
                N.Ref(r.choice(("#INTEGER", "#Arm"))),
                "#New",
                r.choice((None, self.some(region, 1))),
                self.some(region),
            )

        return N.Generation(self.some(change), self.source())

    def module(self):
        N, r = notation, self.r
        oid = r.choice((None, (2, 1, 5)))
        if r.random() < 0.3:
            application = self.some(
                lambda: N.Application(
                    self.some(lambda: N.Ref(self.klass(), r.choice((None, "Pier"))), 1),
                    self.combined(),
                ),
                1,
            )
            return N.Elm("Dock", oid, self.imports(), application)
        exports = r.choice((None, "ALL", (), self.some(self.symbol, 1)))
        return N.Edm(
            "Yard",
            oid,
            exports,
            self.some(self.generation),
            self.imports(),
            self.some(self.assignment, 0, 6),
        )


def test_a_module_printed_and_read_back_is_itself():
    for seed in range(1500):
        module = _Trees(seed).module()
        text = notation.write(module)
        got = _read(text)
        assert got == module, (seed, text, got)
        assert notation.write(got) == text, seed


def test_a_text_one_item_away_is_a_module_or_refused():
    """One item left out, written twice, or put in another's place: the reader answers, and what it takes is a module
    like any other."""
    taken = 0
    for seed in range(400):
        r = random.Random(seed)
        tree, _ = notation.items(notation.write(_Trees(seed).module()))
        flat = []
        stack = [list(tree)]
        while stack:  # the text's items one after the other, brackets among them
            top = stack[-1]
            if not top:
                stack.pop()
                if stack:
                    flat.append(stack[-1].pop(0))
                continue
            item = top[0]
            if isinstance(item, notation.Group):
                flat.append(item.open)
                top[0] = notation._CLOSING[item.open]
                stack.append(list(item.items))
            else:
                flat.append(
                    top.pop(0) if isinstance(item, str) else notation.write_items((top.pop(0),))
                )
        for _ in range(6):
            i, j = r.randrange(len(flat)), r.randrange(len(flat))
            near = r.choice(
                (
                    flat[:i] + flat[i + 1 :],
                    flat[:i] + flat[i : i + 1] + flat[i:],
                    [*flat[:i], flat[j], *flat[i + 1 :]],
                )
            )
            got = _read(" ".join(near))
            if not isinstance(got, str):
                taken += 1
                _is_itself(got)
    assert taken > 100, taken


# --- what the names stand for ---------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _ports() -> tuple:
    nodes = {node.name: node for node in map(parse_module, (HARBOUR, PIER))}
    return tuple(lower_modules(nodes).values())


def _implicit(types: str):
    module = compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")
    return Implicit([module]).of(module, "A")


def test_each_rule_of_the_names_gives_its_verdict():
    _hold(LINK)


def test_each_rule_of_defined_syntax_gives_its_verdict():
    _hold(SYNTAX)


def _hold(rows) -> None:
    for row in rows:
        try:
            link(linked(row.text), _ports())
            got = None
        except notation.EcnError as refusal:
            got = str(refusal)
        if row.refused is None:
            assert got is None, (row, got)
        else:
            assert got is not None and row.refused in got, (row, got)


def test_an_error_of_a_specification_says_which_assignment_has_it():
    text = linked("a #Load ::= b b #INT ::= { ENCODE WITH { c } }")
    try:
        link(text, _ports())
    except LinkError as refusal:
        assert str(refusal).startswith("Yard.b: c is neither defined"), refusal
    else:
        raise AssertionError("a name that nothing defines was taken")


def _refusal(what, *arguments) -> str:
    try:
        what(*arguments)
    except notation.EcnError as refusal:
        return str(refusal)
    raise AssertionError(f"{what} takes {value_shown(arguments, 400)}")


def test_modules_that_are_not_at_hand_are_named():
    harbour, pier = _ports()
    assert "two ASN.1 modules are called Harbour" in _refusal(Implicit, (harbour, replace(harbour)))
    lost = lower_modules({"Pier": pier.node}, {"Harbour": harbour.module})["Pier"]
    berth = Implicit([lost]).of(lost, "Berth").node()
    assert "assigns the type Load is not at hand" in _refusal(lambda: berth.parts)
    spec = link(linked("#Beam ::= #INT"), _ports())
    assert "there is no such module among Yard" in _refusal(spec.structure, "Shed", "#Beam")
    assert "Bay is neither defined nor imported" in _refusal(spec.set, "Yard", "Bay")


def test_a_class_and_a_set_are_asked_for_by_their_names():
    text = "#Beam ::= #INT beam #Beam ::= { ENCODE WITH DER } Bay #ENCODINGS ::= { beam }"
    spec = link(linked(text), _ports())
    assert [cls.name for cls in spec.set("Yard", "Bay").objects] == ["#Beam"]
    assert spec.structure("Yard", "#Beam").name == "#Beam"
    for name in ("Bay", "beam"):
        assert f"'{name}' is no name of an encoding class" in _refusal(spec.structure, "Yard", name)
    for name in ("#Beam", "beam"):
        assert f"{name} is no set of encoding objects" in _refusal(spec.set, "Yard", name)


def test_each_type_generates_the_class_of_table_2():
    for text, name, primitive in TABLE_2:
        node = _implicit(f"A ::= {text}").node()
        end = node
        while end.beneath() is not None:
            end = end.beneath()
        assert (node.cls.name, end.cls.name) == (name, primitive), text


def test_an_open_type_has_the_places_of_the_types_that_its_table_tells():
    texts = (
        "Shed DEFINITIONS AUTOMATIC TAGS ::= BEGIN Crate ::= INTEGER (0..3) END",
        "Yard DEFINITIONS AUTOMATIC TAGS ::= BEGIN CARGO ::= CLASS { &id INTEGER, &T DEFAULT Lid } WITH SYNTAX { ID &id [IS &T] } "
        "Lid ::= BOOLEAN END",
        "Quay DEFINITIONS AUTOMATIC TAGS ::= BEGIN IMPORTS Crate FROM Shed CARGO FROM Yard; Cargo CARGO ::= { { ID 1 IS Crate } | { ID 2 IS Crate } | { ID 3 IS [7] Crate } | "
        "{ ID 4 IS NULL } | { ID 5 IS [8] BOOLEAN } | { ID 6 IS [9] Crate (1..2) } | { ID 7 IS Row (SIZE (1)) } | boxed {Crate} | "
        "{ ID 9 IS CARGO.&id } | { ID 10 } } boxed {T} CARGO ::= { ID 8 IS [5] T (0) } Row ::= SEQUENCE OF Crate Load ::= SEQUENCE { i "
        "CARGO.&id ({Cargo}), v CARGO.&T ({Cargo}{@i}), w CARGO.&T ({Cargo}), x CARGO.&T } HOLD ::= CLASS { &id "
        "INTEGER, &cargo CARGO } Holds HOLD ::= { { &id 1, &cargo { ID 1 IS [6] Crate (3) } } } Deck ::= SEQUENCE { i HOLD.&id "
        "({Holds}), v HOLD.&cargo.&T ({Holds}{@i}) } Lid ::= NULL END",
    )
    lowered = lower_modules({node.name: node for node in map(parse_module, texts)})
    shed, quay = lowered["Shed"], lowered["Quay"]
    made = Implicit(tuple(lowered.values()))
    places = [part.node.types for part in made.of(quay, "Load").node().parts]
    told = [(notation[-1], shown(place)) for _, notation, place in places[1]]
    assert told == [
        ("Crate", "Shed.#Crate (0..3)"),
        ("Crate", "[#TAG(7)] Shed.#Crate (0..3)"),
        ("", "#NULL"),
        ("", "[#TAG(8)] #BOOLEAN"),
        ("Crate", "[#TAG(9)] Shed.#Crate (1..2)"),
        ("Row", "Quay.#Row (SIZE (1))"),
        ("Crate", "[#TAG(5)] Shed.#Crate (0)"),
        ("", "#INTEGER"),
        ("Lid", "Yard.#Lid"),
    ], told
    assert places[1][0][0] is shed.module.types["Crate"]
    ((_, linked_to, place),) = made.of(quay, "Deck").node().parts[1].node.types
    assert (linked_to[-1], shown(place)) == ("Crate", "[#TAG(6)] Shed.#Crate (3)")
    assert places[0] == places[2] == places[3] == (), "nothing around these tells a type"
    lost = lower_modules({"Quay": quay.node}, {**lowered, "Shed": shed.module})["Quay"]
    place = Implicit((lost,)).of(lost, "Load").node().parts[1].node
    assert "assigns the type Crate is not at hand" in _refusal(lambda: place.types)


def test_types_generate_the_structures_of_clause_11():
    for row in STRUCTURES:
        try:
            got = shown(_implicit(row.types).node())
        except notation.EcnError as refusal:
            assert row.text in str(refusal) and "#" not in row.text, (row, refusal)
        else:
            assert got == row.text, (row, got)


def test_a_type_that_another_module_writes_has_the_structure_generated_there():
    for order in (("N", "M"), ("M", "N")):
        lowered = lower_modules({name: parse_module(APART[name], name) for name in order})
        node = Implicit(lowered[name] for name in order).of(lowered["M"], "T").node()
        assert {part.name: shown(part.node) for part in node.parts} == ELSEWHERE, order


def test_the_structure_of_a_recursive_type_is_a_finite_graph():
    """An instance of a parameterized type is written in full (11.3.4.2 a), also one within itself."""
    for types in (
        "A ::= SEQUENCE { a P { INTEGER } } P {X} ::= SEQUENCE { x X, p P {X} OPTIONAL }",
        "A ::= CHOICE { a A, b SEQUENCE OF A, c OCTET STRING (CONTAINING A), d NULL }",
    ):
        seen, waiting = {}, [_implicit(types).node()]
        while waiting:
            node = waiting.pop()
            if node is None or id(node) in seen:
                continue
            seen[id(node)] = node
            assert len(seen) < 60, types
            waiting += [node.element, node.contents, node.beneath()]
            waiting += [part.node for part in node.parts or ()]


def test_a_renames_clause_generates_the_structures_of_clause_15():
    for row in CHANGES:
        spec = link(linked(row.text), _ports())
        got = shown(spec.structure("Yard", row.name).node())
        assert got == row.shown, (row, got)


def test_a_set_holds_one_object_of_each_class():
    for clause, text, holds in SETS:
        objects = link(linked(text), _ports()).set("Yard", "A").objects
        got = {cls.name: str(one) for cls, one in objects.items()}
        assert {name: got.get(name) for name in holds} == holds, (clause, text, got)
        if len(got) < 10:
            assert set(got) == set(holds), (clause, text, got)


def test_the_built_in_sets_share_the_objects_of_the_simple_classes():
    spec = link("Yard ENCODING-DEFINITIONS ::= BEGIN END")
    sets = [spec.set("Yard", name).objects for name in sorted(notation.BUILTIN_SETS)]
    assert len(sets) == 7
    classes = {cls.name: cls for cls in sets[0]}
    for name, cls in classes.items():
        same = len({id(one[cls]) for one in sets}) == 1
        simple = name in "#INT #BOOL #NUL #CHARS #OCTETS #BITS #CONCATENATION".split()
        assert same == simple, name


def test_actual_parameters_have_bounds():
    """A definition that has an end is refused where it goes deeper, or makes more of a value, than BCIR's bounds."""
    for deep, refused in ((60, None), (70, "a definition without an end")):
        named = "#Same {< #X >} ::= #X #Deep ::= " + "#Same {< " * deep + "#INT" + " >}" * deep
        _held_to(named, refused)
    for times, refused in ((10, None), (15, "a value of more than 10000 items")):
        size = "#CONDITIONAL-INT.&encoding-space-size"  # the governor of a value (C.1 a, 17.2.4)
        text = f"a{times} {{< {size}:n >}} #INT ::= {{ ENCODING {{ ENCODING-SPACE SIZE 8 }} }} "
        for i in range(times):
            text += (
                f"a{i} {{< {size}:n >}} #INT ::= {{ USE #INT MAPPING ORDERED VALUES WITH "
                f"a{i + 1} {{< {{ n, n }} >}} }} "
            )
        _held_to(text + "a #INT ::= a0 {< 1 >}", refused)


def _held_to(body: str, refused: str | None) -> None:
    try:
        link(linked(body), _ports())
    except LinkError as refusal:
        assert refused is not None and refused in str(refusal), refusal
    else:
        assert refused is None, refused


def test_a_reference_of_a_structure_within_itself_means_the_right_one():
    """An object that hands a component of its structure to itself beneath: each level names the one above it, and the
    objects are finitely many."""
    text = linked(
        "IMPORTS #Chain FROM Chains; "
        "link {< REFERENCE:above >} #Chain ::= { ENCODE STRUCTURE { "
        "next link {< here >} OPTIONAL-ENCODING there {< above >} } WITH DER } "
        "there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY field-to-be-used USING r } "
        "first {< REFERENCE:far >} #Chain ::= link {< far >}"
    )
    chains = compile_module(
        "Chains DEFINITIONS AUTOMATIC TAGS ::= BEGIN "
        "Chain ::= SEQUENCE { here BOOLEAN, next Chain OPTIONAL } END"
    )
    spec = link(text, [chains])
    yard, far = spec.modules["Yard"], Reference(dummy="far")
    one = yard.made(yard.assigned["first"], {"far": far}).base()
    objects, outer = [], None
    for _ in range(6):
        objects.append(one)
        body = one.body()
        _tag, beneath, optional = body.parts[1]
        above = optional.scope.env["r"]
        assert above.frame is outer and above.frame is not body.frame
        assert above.path == (() if outer is None else (0,))
        one, outer = beneath.base(), body.frame
    assert len({id(o) for o in objects}) == 3 and objects[1] is objects[3] is objects[5]


def _transforms(text: str) -> tuple:
    """The transforms of an ordered list, each as an object of a module says it."""
    spec = link("Yard ENCODING-DEFINITIONS ::= BEGIN END")
    yard, place = spec.modules["Yard"], spec.place(BUILT["#TRANSFORM"])
    c = notation.Cursor(notation.items(f"{{ {text} }}")[0])
    return tuple(read(yard.obj(one, yard.top, place)).transform for one in notation.object_list(c))


def test_each_transform_gives_its_result_and_takes_it_back():
    for row in TRANSFORMS:
        made = chain(_transforms(row.text), Source(Kind(row.source), **row.known), row.reversible)
        for value, result in row.pairs:
            got, what = made.apply(value), (row.clause, row.text, value_shown(value))
            assert got == result and type(got) is type(result), (what, value_shown(got))
            if row.reversible:
                back = made.back(result)
                assert back == value and type(back) is type(value), (what, value_shown(back))
        for value, reason in row.refused:
            assert reason in _refusal(made.apply, value), (row.clause, row.text, value_shown(value))
        for result in row.none:
            _refusal(made.back, result)


def test_a_list_of_transforms_begins_with_what_its_source_is():
    for clause, text, source, known, reason in NO_TURNS:
        known = dict(known)
        reversible = known.pop("reversible", True)
        got = _refusal(chain, _transforms(text), Source(Kind(source), **known), reversible)
        assert reason in got, (clause, text, got)
