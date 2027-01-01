"""Which module a name comes from: the ASN.1 front end's EXPORTS, IMPORTS and external references (X.680 13, 14).

A name IMPORTS lists from a module is that module's (13.19), whatever a third module in the same file calls by that
name. The lookup used to try every imported module in turn, and a namesake in an earlier one changed a type's bounds, a
value or an object's fields without a word. Which module a list takes from is its object identifier's to say where it
gives one (13.11, 13.16 f), and its name's where it gives none, or one no module at hand has: RFC 6268 prints a wrong
one. The forms and refusals are `asn1_lower_fixtures`', which the C++ twin is held to over the same sets
(`test_cpp_asn1_lower`)."""

from __future__ import annotations

import functools
import importlib
import itertools

from bcir.asn1 import per
from bcir.frontends.asn1 import ast, corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.parser import parse_module, parse_modules
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf

_lower = importlib.import_module("bcir.frontends.asn1.lower")  # the package re-exports `lower`
Asn1SemanticError, lower_modules = _lower.Asn1SemanticError, _lower.lower_modules

_UNIVERSAL = {"BOOLEAN": 1, "INTEGER": 2, "OCTET STRING": 4, "NULL": 5}  # tag numbers (X.680 8.6)


def _meaning(mods: list[corpus.Module], together: bool = True) -> list[str]:
    """What M's type T is: its line of M's type inventory, with all the modules lowered `together`, or M after those that
    it imports from, as the census has it."""
    if together:
        lowered = lower_modules({m.name: parse_module(m.text, m.name) for m in mods})["M"]
    else:
        after: dict = {}
        rows = corpus.census(mods, lowered_out=after)
        assert "s/M" in after, rows["s/M"]
        lowered = after["s/M"]
    return [line for line in corpus.type_inventory(lowered) if line.startswith("T = ")]


def test_an_imported_name_is_the_one_its_module_assigns():
    """Each body means the same however it reaches the module it names -- listed, listed with the modules in the
    other order, by an external reference, passed on by a third module, or its own -- as it does where that module
    is the only one in reach. Out of two modules that import from each other it is read when both of them are lowered."""
    for names, body in lf.IMPORT_BODIES:
        held = []
        for module in ("K", "N"):
            forms = lf.import_forms(names, body, module)
            want = _meaning(forms[0][1])
            assert len(want) == 1, (module, body, want)
            for label, mods in forms[1:]:
                got = _meaning(mods, together="cycle" not in label)
                assert got == want, (module, label, mods[-1].text, want, got)
            held.append(want)
        assert held[0] != held[1], (body, held)  # or either module's name would do above


def test_a_name_that_is_nothing_or_two_things_is_refused_by_name():
    for imports, body, words in lf.IMPORT_REFUSALS:
        try:
            got = _meaning(lf.refused_import(imports, body))
        except (Asn1SemanticError, Asn1SyntaxError) as refusal:
            assert words in str(refusal), (imports, body, str(refusal))
        else:
            raise AssertionError((imports, body, got))


def test_a_module_exports_what_it_assigns_or_imports_once():
    for body, words in lf.EXPORT_REFUSALS:
        try:
            got = _meaning(lf.refused_export(body))
        except (Asn1SemanticError, Asn1SyntaxError) as refusal:
            assert words in str(refusal), (body, str(refusal))
        else:
            raise AssertionError((body, got))
    for body in (
        "EXPORTS ALL;\nT ::= NULL",
        "EXPORTS ;\nT ::= NULL",
        "EXPORTS T, Ty;\nIMPORTS Ty FROM K;\nT ::= NULL",
    ):
        assert _meaning(lf.refused_export(body)) == ["T = Primitive[-]U5"], body
    two = "M DEFINITIONS ::= BEGIN T ::= NULL END\n"
    try:
        parse_modules(two + "N DEFINITIONS ::= BEGIN T ::= NULL END\n" + two, "one file")
    except Asn1SyntaxError as refusal:
        assert "module M is defined twice (X.680 13.7)" in str(refusal), str(refusal)
    else:
        raise AssertionError("two modules of one name in one file")


def test_an_object_identifier_says_which_module_is_meant():
    """13.11: the identifier is definitive. 13.16 f: WITH SUCCESSORS takes the module whose identifier differs by the
    greatest last arc, WITH DESCENDANTS the largest at or beneath the one given, arc by arc, the longer winning."""
    known = {
        "A": (1, 3, 5),
        "B": (1, 3, 5, 2),
        "C": (1, 3, 5, 10),
        "D": (1, 3, 5, 2, 7),
        "E": (1, 3, 6),
        "F": None,  # it has none
    }
    rows = (
        # what the list says: the module's name, its identifier, the selection; and the module that is
        ("A", None, None, "A"),
        ("F", None, None, "F"),
        ("Z", None, None, None),
        ("A", (1, 3, 5), None, "A"),
        ("F", (1, 3, 5), None, "A"),  # the identifier, not the name
        ("Z", (1, 3, 5, 2), None, "B"),
        ("A", (1, 3, 9), None, "A"),  # no module has it: the name decides
        ("Z", (1, 3, 9), None, None),
        ("Z", (1, 3, 5), "SUCCESSORS", "E"),
        ("Z", (1, 3, 5, 2), "SUCCESSORS", "C"),
        ("Z", (1, 3, 5, 3), "SUCCESSORS", "C"),  # which itself no module has
        ("Z", (1, 3, 5, 11), "SUCCESSORS", None),
        ("A", (1, 3, 9), "SUCCESSORS", None),  # A's own identifier is no successor of it
        ("F", (1, 3, 9), "SUCCESSORS", "F"),  # F has none to say otherwise
        ("Z", (1, 3, 5), "DESCENDANTS", "C"),
        ("Z", (1, 3, 5, 2), "DESCENDANTS", "D"),
        ("Z", (1, 3), "DESCENDANTS", "E"),
        ("Z", (1, 3, 6), "DESCENDANTS", "E"),
        ("E", (1, 3, 6, 1), "DESCENDANTS", None),
    )
    for name, arcs, selection, want in rows:
        for keys in (list(known), list(known)[::-1]):  # whatever order the modules are in
            at_hand = {key: known[key] for key in keys}
            got = _lower.denoted(arcs, selection, at_hand, name if name in known else None)
            assert got == want, (name, arcs, selection, got, want)
    named = parse_module(
        "M { joint-iso-itu-t(2) ds(5) module(1) 3 } DEFINITIONS ::= BEGIN IMPORTS A FROM X { iso standard 10646 }"
        " B FROM Y { iso member-body us(840) } C FROM Z { itu-t recommendation z 9 } D FROM W w E FROM V { itu-t rec z 9 }; T ::= NULL END",
        "M",
    )
    assert _lower.identifier(named.oid) == (2, 5, 1, 3)
    assert [_lower.identifier(item.oid) for item in named.imports] == [
        (1, 0, 10646),
        (1, 2, 840),  # X.660's names
        (0, 0, 26, 9),
        None,  # a value reference, and a name with no number that X.660 does not give
        None,
    ]


def test_a_module_in_imports_is_identified_by_one_value_of_its_own():
    """X.680 13.9, 13.11 and 13.16 e: what identifies a module there may be a value reference, which says which module is
    meant as its arcs do. It is of type OBJECT IDENTIFIER, comes from no module that another such identifies, and no two
    modules are identified by one, nor is one by the module's own. Where it can only be read when the module has been, the
    name has led to that module, or the text is refused."""
    types = {name: f"T = Primitive[-]U{number}" for name, number in _UNIVERSAL.items()}

    def without(mods: list[corpus.Module]) -> list[str]:
        """The census's, where a module that is not at hand is passed over."""
        lowered: dict = {}
        row = corpus.census(mods, None, lowered, absent=True)["s/M"]
        assert "s/M" in lowered, row["message"]
        return [x for x in corpus.type_inventory(lowered["s/M"]) if x.startswith("T = ")]

    cases = [
        (case, (_meaning, functools.partial(_meaning, together=False))) for case in lf.IDENTIFIED
    ]
    for case in lf.IDENTIFIED_BY_ABSENT:
        cases.append((case, (_meaning, without)))
        row = corpus.census(lf.identified(*case[:2]))["s/M"]
        assert row["message"] == "imports Gone, which no corpus source carries", (case, row)
    for (imports, body, want), read in cases:
        for mods in (lf.identified(imports, body), lf.identified(imports, body)[::-1]):
            for way in read:
                try:
                    got = way(mods)
                except (Asn1SemanticError, AssertionError) as refusal:
                    assert want not in types and want in str(refusal), (imports, body, str(refusal))
                else:
                    assert got == [types.get(want)], (imports, body, got, want)


def test_a_value_reference_identifies_what_its_arcs_do():
    """Random modules that import from one another by object identifier, and the same with value references in their
    place: a census finds the same modules in each, and says the same of them."""
    changed = 0
    for seed, (mods, order) in enumerate(
        [*((mods, None) for mods in lf.module_sets(60, seed=21)), *lf.source_sets(120, seed=22)]
    ):
        other = lf.referred(mods, seed)
        changed += other != mods
        rows, after = corpus.census(mods, order), corpus.census(other, order)
        assert rows == after, (seed, [m.text for m in other], rows, after)
    assert changed > 60, changed


def test_a_value_of_a_module_lowered_before_identifies_another():
    """`lower_modules` over what is lowered already: what those modules assign says which module is meant, as what the ones
    beside it do."""
    for imports, body, want in lf.IDENTIFIED:
        if " Ty FROM Old" in imports and want == "BOOLEAN":
            nodes = {
                mod.name: parse_module(mod.text, mod.key) for mod in lf.identified(imports, body)
            }
            before = lower_modules({name: node for name, node in nodes.items() if name != "M"})
            made = lower_modules({"M": nodes["M"]}, before)["M"]
            assert "T = Primitive[-]U1" in corpus.type_inventory(made), (imports, body)


def test_of_two_modules_with_one_identifier_the_nearer_is_meant():
    """Two documents may print one module (AlgorithmInformation-2009 is in RFC 5911 and in RFC 5912): it is the one of the
    name that IMPORTS gives, in the source where a name is sought first, whatever order the modules are in."""
    said = lf.twins()
    types = {name: f"Primitive[-]U{number}" for name, number in _UNIVERSAL.items()}
    for order in (said, said[::-1], said[3:] + said[:3], said[5:] + said[:5][::-1]):
        lowered: dict = {}
        corpus.census([mod for mod, _ in order], lf.TWINS_ORDER, lowered)
        for mod, want in said:
            (line,) = corpus.type_inventory(lowered[mod.key])
            assert line.split(" = ")[1] == types[want], (mod.key, line, want)


def test_the_names_of_a_types_numbers_go_where_the_type_goes():
    """13.18: the identifiers of a NamedNumberList, an Enumeration or a NamedBitList come with the type, also through a
    module that only uses it, whose own IMPORTS this module does not repeat."""
    home = (
        "Home DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nBits ::= BIT STRING { first(0), third(2) }\n"
        "Level ::= INTEGER { low(1), high(9) }\nHue ::= ENUMERATED { red(4), blue(6) }\nEND\n"
    )
    between = (
        "Between DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS Bits, Level, Hue FROM Home;\n"
        "Uses ::= SEQUENCE { bits Bits, level Level (0..200), hue Hue, more SEQUENCE OF Level }\nEND\n"
    )
    body = (
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS Uses FROM Between;\n"
        "T ::= SEQUENCE { a Uses DEFAULT { bits { first, third }, level high, hue blue, more { low, 5, high } } }\n"
        "END\n"
    )
    nodes = {
        name: parse_module(text, name)
        for name, text in (("M", body), ("Between", between), ("Home", home))
    }
    kind = lower_modules(nodes)["M"].module.types["T"]
    default = kind.components[0].default
    assert (default["level"], default["hue"], default["more"]) == (9, 6, [1, 5, 9]), default
    assert (default["bits"].octets, default["bits"].unused) == (b"\xa0", 5), default
    assert per.encode_per(kind, {}) == per.encode_per(kind, {"a": default}) == b"\x00"


def test_a_module_of_a_file_is_read_as_it_is_alone():
    """An object is read in its class's WITH SYNTAX, and the parser kept the classes of every module of a file: M's
    objects of the class it imports from N were read in the syntax of K's namesake, two fields swapped."""
    body = (
        "mine CLS ::= { ID 1 CODE 2 TYPE NULL }\n"
        "Mine CLS ::= { mine | { ID 3 CODE 4 TYPE BOOLEAN } }\n"
        "T ::= SEQUENCE { i CLS.&id ({Mine}), t CLS.&Type ({Mine}{@i}) }"
    )
    k, n, m = lf.offering("K"), lf.offering("N"), lf.importing("TyK FROM K CLS, TyN FROM N", body)
    apart = lower_modules({x.name: parse_module(x.text, x.name) for x in (k, n, m)})["M"]
    want = [row["&id"] for row in apart.types["T"].components[1].type.table.rows]
    assert want == [1, 3], want
    for order in ((k, n, m), (n, k, m), (m, k, n), (k, m, n)):
        nodes = parse_modules("".join(x.text for x in order), "one file")
        together = lower_modules({x.name: x for x in nodes})["M"]
        rows = [row["&id"] for row in together.types["T"].components[1].type.table.rows]
        assert rows == want, ([x.name for x in order], rows)
        assert nodes[order.index(m)].assignments == parse_module(m.text, "M").assignments


def test_nothing_that_a_module_says_goes_for_the_next_of_its_file():
    """What a parser keeps while it reads one module: the encoding reference of a bracket that names none, the
    instructions passed over, whether the extension additions have version numbers, and which names in capitals are
    classes, which types and which imported."""
    texts = (
        "A DEFINITIONS OWN INSTRUCTIONS AUTOMATIC TAGS ::= BEGIN\n"
        "T ::= SEQUENCE { a [as text] INTEGER }\nEND\n",
        "B DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "T ::= SEQUENCE { a INTEGER, ..., [[2: b INTEGER]] }\n"
        "NAME ::= CLASS { &n INTEGER }\nv NAME ::= { &n 5 }\nEND\n",
        "C DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "T ::= SEQUENCE { a [1] INTEGER, ..., [[ b [2] INTEGER ]] }\n"
        "v NAME ::= 5\nNAME ::= INTEGER\nEND\n",
        "D DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nNAME ::= INTEGER\nv NAME ::= 5\nEND\n",
        "E DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS NAME FROM B;\nv NAME ::= { &n 5 }\nEND\n",
    )
    alone = [parse_module(text, "alone") for text in texts]
    assert [len(node.ignored) for node in alone] == [1, 0, 0, 0, 0]
    for order in itertools.permutations(range(len(texts))):
        nodes = parse_modules("".join(texts[k] for k in order), "one file")
        assert nodes == [alone[k] for k in order], order
        assert [len(node.ignored) for node in nodes] == [int(k == 0) for k in order], order


def test_a_module_that_names_others_prints_and_reparses_to_itself():
    for names, body in lf.IMPORT_BODIES:
        for label, mods in lf.import_forms(names, body, "N"):
            node = parse_module(mods[-1].text, "M")
            text = print_module(node)
            again = parse_module(text, "M")
            assert print_module(again) == text, (label, text)
            assert (again.imports, again.assignments) == (node.imports, node.assignments), (
                label,
                text,
            )
