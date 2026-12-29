"""The names in the generated C: a module's own, which its author chose without a thought of C, and those that the
generator makes beside them, of functions for a part of a type, of `has_` and `_sel` members, of constants and of
its library.

X.680 12.2 and 12.3 let a name have letters, digits and single hyphens, and C has one name for each `-` and `_`. Every
type here is one whose name, or a component's, would be one that the generator makes. The C is compiled by gcc and by
Clang without a warning, which is what is in question, and then asked for the octets that the oracle has.
"""

from __future__ import annotations

import functools

from bcir.asn1 import cgen, tool
from bcir.asn1.codec import NULL
from bcir.asn1.schema import Contained
from bcir.asn1.tags import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, compilers, no_warning
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_RULES = (cgen.COER, cgen.UPER, cgen.APER, "der")
_PER = (cgen.UPER, cgen.APER)
#: Of an open type: what table tells its type by an INTEGER beside it.
_KIND = "KIND ::= CLASS { &id INTEGER UNIQUE, &Type }\n"


@functools.cache
def _types(body: str) -> dict:
    text = f"Names DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND"
    return compile_module(text, "names.asn1").module.types


def _named(body: str, values: dict, probes=None, rules=_RULES, sinks=None) -> None:
    """The C of the types of `body` that `values` has, {type: [value, ...]}, compiles with each compiler here,
    without a warning, and by every rule writes and reads what the oracle does. `probes` has for a type a C
    expression over what was read, `v`, and the number that each of its values has."""
    types, probes = _types(body), probes or {}
    given = [(root, value) for root, each in values.items() for value in each]
    asks, wants = [], []
    for rule in rules:
        for i, (root, value) in enumerate(given):
            octets = tool.encode(types[root], value, rule)
            said = f"OK {octets.hex()}"
            asks += [("enc", rule, i), ("dec", rule, root, octets)]
            number = probes.get(root, ("", {}))[1]
            wants += [said, said + (f" {number[values[root].index(value)]}" if number else "")]
    for root in sinks or {}:
        for rule in rules:
            octets = tool.encode(types[root], values[root][0], rule)
            asks.append(("into", rule, root, octets))
            wants.append(f"OK {len(values[root][0])} {sum(values[root][0])}")
    how = {"probes": {root: test for root, (test, _) in probes.items()}, "sinks": sinks}
    how["basic"] = any(rule in _PER for rule in rules)
    for cc in compilers():
        with no_warning():
            codecs = Codecs(types, list(values), rules, given, cc=cc, **how)
        got = codecs.ask(asks)
        assert got == wants, (cc, [row for row in zip(asks, got, wants) if row[1] != row[2]][:3])


def test_a_function_for_a_part_of_a_type_has_a_name_that_no_type_has():
    """An addition of a SEQUENCE and an alternative that was added to a CHOICE have functions of their own, by their
    number, and a list in fragments has constants: a component `x0` and a type `S-x0` are none of them."""
    some = {"b": True}
    _named(
        """
        S ::= SEQUENCE { z BOOLEAN, ..., x0 SEQUENCE OF BOOLEAN OPTIONAL, x1 SEQUENCE { b BOOLEAN } OPTIONAL }
        S-x1 ::= SEQUENCE { b BOOLEAN }
        C ::= CHOICE { z BOOLEAN, ..., a1 SEQUENCE OF BOOLEAN, a2 SEQUENCE { b BOOLEAN } }
        C-a1 ::= CHOICE { b BOOLEAN }
        L ::= SEQUENCE OF BOOLEAN
        L-of ::= SEQUENCE { of BOOLEAN }
        """,
        {
            "S": [{"z": True}, {"z": True, "x0": [True, False]}, {"z": False, "x0": [], "x1": some}],
            "S-x1": [some],
            "C": [("z", True), ("a1", [True] * 3), ("a2", some)],
            "C-a1": [("b", True)],
            "L": [[True] * 9],
            "L-of": [{"of": True}],
        },
    )  # fmt: skip


def test_the_decoder_into_an_array_has_a_name_that_no_root_has():
    """`T_into` is a name that a module may have as well: the array's decoder of `T` has a `_` behind its own then."""
    _named(
        """
        T ::= SEQUENCE OF INTEGER (0..255)
        T-into ::= SEQUENCE { b BOOLEAN }
        T-long ::= SEQUENCE (SIZE (0..9)) OF INTEGER (0..255)
        """,
        {"T": [[1, 2, 250]], "T-into": [{"b": True}], "T-long": [[7] * 9]},
        rules=(cgen.COER, *_PER),
    )
    body = "T ::= SEQUENCE OF INTEGER (0..255) T-long ::= SEQUENCE OF INTEGER (0..255)"
    both = {"T": "uint8_t", "T-long": "uint16_t"}
    _named(body, {"T": [[1, 2, 250]], "T-long": [[7] * 200]}, rules=_PER, sinks=both)
    body += " T-into ::= SEQUENCE { b BOOLEAN }"
    entry = cgen.generate(
        _types(body), ["T", "T-into"], prefix="t_", rules=["uper"], sinks={"T": "uint8_t"}
    ).entry_points
    assert {"t_uper_decode_T_into", "t_uper_decode_T_into_"} <= set(entry), entry


def test_a_member_of_a_struct_has_a_name_that_no_other_has():
    """`has_a` says whether an OPTIONAL `a` is there, so a component `has-a` beside it is `has_a_`, and one whose
    only neighbour of that name is never absent is `has_a`. What an open type `v` was read as is in `v_sel` and
    `v_val`, but where the struct has either name for something else; then `v` is its octets alone."""
    true = bytes.fromhex("0101ff")
    _named(
        _KIND
        + """
        Set KIND ::= { {&id 1, &Type BOOLEAN} | {&id 2, &Type Some} }
        Some ::= SEQUENCE { has-b BOOLEAN OPTIONAL, b NULL OPTIONAL }
        A ::= SEQUENCE { has-has-a BOOLEAN, has-a BOOLEAN OPTIONAL, a BOOLEAN OPTIONAL }
        B ::= SEQUENCE { a BOOLEAN, has-a BOOLEAN OPTIONAL, ..., has-c INTEGER (0..7), c BOOLEAN OPTIONAL }
        D ::= SEQUENCE { id KIND.&id ({Set}), has KIND.&Type ({Set}{@id}), sel BOOLEAN OPTIONAL }
        E ::= SEQUENCE { id KIND.&id ({Set}), v KIND.&Type ({Set}{@id}), v-sel BOOLEAN }
        """,
        {
            "Some": [{"b": NULL}, {"has-b": True}],
            "A": [{"has-has-a": True, "a": False}, {"has-has-a": False, "has-a": True}],
            "B": [{"a": True, "has-a": False}, {"a": True, "has-c": 5}, {"a": False, "has-c": 1, "c": True}],
            "D": [{"id": 1, "has": true}, {"id": 1, "has": true, "sel": False}],
            "E": [{"id": 1, "v": true, "v-sel": True}],
        },
        {
            "Some": ("v->has_b * 2 + v->has_has_b_", [2, 1]),
            "A": ("v->has_has_a * 100 + v->has_a * 10 + v->has_has_a_", [110, 1]),
            "B": ("v->has_has_a * 100 + v->has_has_c_ * 10 + v->has_c", [100, 10, 11]),
        },
    )  # fmt: skip


def test_a_component_may_have_the_name_of_a_variable():
    """A codec has variables of its own, among them the cursor `r` or `w`, which one whose components are all read and
    written by codecs of their own does not use. It has no warning of that where a component is called so."""
    part = {"b": True}
    names = ("r", "w", "v", "a", "st", "rs", "ws", "rin", "win", "depth")
    each = ", ".join(f"{name} SEQUENCE {{ b BOOLEAN }}" for name in names)
    _named(
        f"""
        R ::= SEQUENCE {{ r SEQUENCE {{ b BOOLEAN }} }}
        W ::= SEQUENCE {{ w SEQUENCE {{ b BOOLEAN }} }}
        X ::= SEQUENCE {{ b BOOLEAN, ..., r SEQUENCE OF BOOLEAN, w SEQUENCE {{ b BOOLEAN }} OPTIONAL }}
        C ::= CHOICE {{ r SEQUENCE {{ b BOOLEAN }}, ..., w SEQUENCE {{ b BOOLEAN }} }}
        All ::= SEQUENCE {{ {each} }}
        """,
        {
            "R": [{"r": part}],
            "W": [{"w": part}],
            "X": [{"b": True, "r": [True, False], "w": part}, {"b": False, "r": []}, {"b": True}],
            "C": [("r", part), ("w", part)],
            "All": [dict.fromkeys(names, part)],
        },
    )


def test_a_constant_has_a_name_that_no_other_has():
    """An alternative's number is a constant, and so is that of each type that an open type may be: `a-b` of the
    CHOICE `S-c` and `b` of the CHOICE `S-c-a` would have one name, and the second has a `_` behind it."""
    _named(
        _KIND
        + """
        Set KIND ::= { {&id 1, &Type A} | {&id 2, &Type B} }
        Tes KIND ::= { {&id 1, &Type B} | {&id 2, &Type A} }
        A ::= SEQUENCE { a BOOLEAN }
        B ::= SEQUENCE { b BOOLEAN }
        S ::= SEQUENCE { c CHOICE { z NULL, a-b BOOLEAN }, c-a CHOICE { b BOOLEAN, z NULL } }
        O ::= SEQUENCE { id KIND.&id ({Set}), v-w KIND.&Type ({Set}{@id}) }
        O-v ::= SEQUENCE { id KIND.&id ({Tes}), w KIND.&Type ({Tes}{@id}) }
        """,
        {
            "S": [{"c": ("a-b", True), "c-a": ("z", NULL)}, {"c": ("z", NULL), "c-a": ("b", False)}],
            "O": [{"id": 2, "v-w": Contained({"b": True})}],
            "O-v": [{"id": 1, "w": Contained({"b": True})}],
        },
        {
            "S": ("(v->c.tag == T_S_c_a_b) * 2 + (v->c_a.tag == T_S_c_a_b_)", [2, 1]),
            "O": ("(v->v_w_sel == T_O_v_w_B) * v->v_w_val.B->b", [1]),
            "O-v": ("(v->w_sel == T_O_v_w_B_) * v->w_val.B->b", [1]),
        },
        rules=(cgen.COER, *_PER),
    )  # fmt: skip


def test_a_name_of_the_module_is_none_of_the_library():
    """The parts of the library have a `P_` before their names until the file's prefix takes its place, and no name of
    the module does: not `iP-prefix`, in which there is one, nor a type `P-put`, by which what was read is called. Nor
    does that ask for a part: COER's file has no use for the library's `P_put`."""
    body = (
        _KIND
        + """
        Set KIND ::= { {&id 1, &Type P-put} | {&id 2, &Type P-OK} | {&id 3, &Type P-Row} | {&id 4, &Type BOOLEAN} }
        P-put ::= SEQUENCE { iP-bw BOOLEAN }
        P-OK ::= SEQUENCE { iP-brP-pr NULL }
        P-Row ::= CHOICE { iP-prefix BOOLEAN, mP-pw NULL }
        IP-prefix ::= SEQUENCE { iP-prefix SEQUENCE OF P-Row, iP-br OCTET STRING OPTIONAL }
        S ::= SEQUENCE { id KIND.&id ({Set}), v KIND.&Type ({Set}{@id}) }
        """
    )
    plain = {"IP-prefix": [{"iP-prefix": [("iP-prefix", True), ("mP-pw", NULL)], "iP-br": b"KL"}]}
    read = {
        "S": [
            {"id": 1, "v": Contained({"iP-bw": True})},
            {"id": 2, "v": Contained({"iP-brP-pr": NULL})},
            {"id": 3, "v": Contained(("iP-prefix", True))},
        ]
    }
    said = {"S": ("v->v_sel == 1u ? v->v_val.P_put->iP_bw : v->v_sel * 2u", [1, 4, 6])}
    _named(body, plain, rules=("der",))
    for rules in ((cgen.COER,), _PER):
        _named(body, plain | read, said, rules=rules)


def test_a_file_that_compares_values_of_which_a_type_has_one_has_no_warning():
    """`equality` gives each type a function over two values, which of `SEQUENCE {}` are never two."""
    types = _types(
        "S ::= SEQUENCE { } N ::= SEQUENCE { n NULL } C ::= CHOICE { a NULL } L ::= SET OF NULL"
    )
    same = {root: f"t_eq_{root}(v, v)" for root in types}
    for cc in compilers():
        with no_warning():
            codecs = Codecs(types, list(types), [cgen.UPER], probes=same, equality=True, cc=cc)
        said = codecs.ask([("dec", cgen.UPER, root, b"\0") for root in types])
        assert said == ["OK 00 1"] * 4, said


def test_a_prefix_is_a_name_and_no_type_is_a_constant_by_it():
    """The constants have the prefix in capitals. Where that is the prefix itself, a type may have the name of one:
    `T_S_c` is a CHOICE in `S` and the number of the alternative `c` of `S`."""
    types = _types("S ::= CHOICE { c SEQUENCE { b BOOLEAN } } OK ::= SEQUENCE { b BOOLEAN }")
    for prefix, roots, says in (
        ("T_", ["S"], "a type and a constant are both called T_S_c"),
        ("T_", ["OK"], "a type and a constant are both called T_OK"),
        ("1_", ["OK"], "is not a C identifier prefix"),
        ("a-", ["OK"], "is not a C identifier prefix"),
        ("é", ["OK"], "is not a C identifier prefix"),
        ("", ["OK"], "is not a C identifier prefix"),
    ):
        try:
            cgen.generate(types, roots, prefix=prefix, rules=[cgen.UPER])
        except Asn1Error as refusal:
            assert says in str(refusal), (prefix, str(refusal))
        else:
            raise AssertionError(f"generated with the prefix {prefix!r}")
    for prefix in ("t_", "_t", "aB"):
        assert cgen.generate(types, ["S"], prefix=prefix, rules=[cgen.UPER]).source, prefix


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
