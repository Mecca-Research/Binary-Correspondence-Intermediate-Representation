"""X.692 (02/2021), the Encoding Control Notation, rule by rule.

`asn1_x692_rules` has the rows. The notation is asked here: what each row of it is, that a module's canonical text reads
back as the same tree and is its own canonical text, for the rows and for trees made at random, and that a text one item
away from a module is a module or refused, and nothing else.
"""

from __future__ import annotations

import random

from bcir.asn1 import ecn_notation as notation
from bcir.asn1.ecn_classes import BOUNDED, BUILTIN, SIZED
from bcir.tests.asn1_x692_rules import NOTATION, edm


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
