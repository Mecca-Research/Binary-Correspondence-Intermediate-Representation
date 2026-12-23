"""Which module a name comes from (X.680 13): the ASN.1 front end's IMPORTS and external references.

X.680's text is not in this repository's reach, so what is held here is what the notation cannot mean otherwise: a
name IMPORTS lists from a module is that module's, whatever a third module in the same file calls by that name. The
lookup used to try every imported module in turn, and a namesake in an earlier one changed a type's bounds, a value or
an object's fields without a word. The forms and refusals are `asn1_lower_fixtures`', which the C++ twin is held to
over the same sets (`test_cpp_asn1_lower`)."""

from __future__ import annotations

import importlib

from bcir.frontends.asn1 import corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.parser import parse_module, parse_modules
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf

_lower = importlib.import_module("bcir.frontends.asn1.lower")  # the package re-exports `lower`
Asn1SemanticError, lower_modules = _lower.Asn1SemanticError, _lower.lower_modules


def _meaning(mods: list[corpus.Module]) -> list[str]:
    """What M's type T is: its line of M's type inventory."""
    lowered = lower_modules({m.name: parse_module(m.text, m.name) for m in mods})["M"]
    return [line for line in corpus.type_inventory(lowered) if line.startswith("T = ")]


def test_an_imported_name_is_the_one_its_module_assigns():
    """Each body means the same however it reaches the module it names -- listed, listed with the modules in the
    other order, by an external reference, passed on by a third module, or its own -- as it does where that module
    is the only one in reach."""
    for names, body in lf.IMPORT_BODIES:
        held = []
        for module in ("K", "N"):
            forms = lf.import_forms(names, body, module)
            want = _meaning(forms[0][1])
            assert len(want) == 1, (module, body, want)
            for label, mods in forms[1:]:
                got = _meaning(mods)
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


def test_a_module_that_names_others_prints_and_reparses_to_itself():
    for names, body in lf.IMPORT_BODIES:
        for label, mods in lf.import_forms(names, body, "N"):
            node = parse_module(mods[-1].text, "M")
            text = print_module(node)
            again = parse_module(text, "M")
            assert print_module(again) == text, (label, text)
            assert again.assignments == node.assignments, (label, text)
