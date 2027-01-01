"""JER encoding instructions as a module writes them (X.680 31.3, 54; X.697 (02/2021) 8 to 13): type prefixes and the
encoding control section, and which types have which instruction in the end.

`SAID` has a module, a value of its type T and the one text that CANONICAL-JER has for it, worked by hand from the
clauses; `TOGETHER` the same of modules that import from one another. `REFUSED` is what no module may write, `TOLD`
which of two modules is told where each needs the other, and `HELD` what clauses 14 to 19 forbid of a type with its
final instructions, which the codec says. `PASSED_OVER` has the instructions that no rule here has a use for.

`drawn` makes modules at random, and `Clauses` writes modules anew with every instruction that a type ends with in a
prefix of its own, by the clauses alone: what is inherited, imported or given by a section. `sets` is all of it.
"""

from __future__ import annotations

import functools
import random
import re
from dataclasses import fields, is_dataclass, replace
from typing import NamedTuple

from bcir.asn1.codec import NULL
from bcir.asn1.schema import Contained
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import ast
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module


def module(body: str, name: str = "M", header: str = "AUTOMATIC TAGS") -> str:
    """`body`, assignments and what may come after them, in a module; one that is a whole module already is that."""
    if " DEFINITIONS " in body:
        return body
    return f"{name} DEFINITIONS {header} ::= BEGIN\n{body}\nEND"


class Said(NamedTuple):
    clause: str
    texts: tuple[tuple[str, str], ...]  # the modules by name, that of T first
    value: object
    json: str


def _said(clause: str, body: str, value, json: str) -> Said:
    return Said(clause, (("M", module(body)),), value, json)


def _component(clause: str, prefix: str, name: str, more: str = "") -> Said:
    """What the member of a component `a-bC` under `prefix` is called."""
    text = name.replace("\\", "\\\\").replace('"', '\\"')
    return _said(
        clause,
        f"T ::= SEQUENCE {{ a-bC {prefix} INTEGER }}\n{more}",
        {"a-bC": 1},
        f'{{"{text}":1}}',
    )


def _enumerated(clause: str, prefix: str, *names: str) -> tuple[Said, ...]:
    """What the items `red`, `dark-red` and `aB` of an enumeration under `prefix` are written as."""
    body = f"T ::= {prefix} ENUMERATED {{ red, dark-red, aB }}"
    return tuple(_said(clause, body, number, f'"{name}"') for number, name in enumerate(names))


def _octets(clause: str, body: str, base64: bool) -> Said:
    """T of `body`, an octetstring type, and whether it ends with a BASE64."""
    return _said(clause, body, b"\x01\x02", '"AQI="' if base64 else '"0102"')


SAID = (
    # --- the notation: 8.2, 8.5, 9.1 ---
    _component("8.2", '[ JER : -- a component\'s -- NAME /* the new one */ AS\n"x" ]', "x"),
    _octets("8.1", "M DEFINITIONS JER INSTRUCTIONS ::= BEGIN T ::= [BASE64] OCTET STRING END", True),
    _octets("9.1", "T ::= [JER: BASE64] OCTET STRING", True),
    _octets("9.1", "T ::= [JER: NOT BASE64] OCTET STRING", False),
    _said("14.1", "T ::= [JER: ARRAY] SEQUENCE { a INTEGER, b BOOLEAN }", {"a": 1, "b": True}, "[1,true]"),
    _said("17.1", "T ::= [JER: OBJECT] SET OF SEQUENCE { k UTF8String, v INTEGER }", [{"k": "x", "v": 1}], '{"x":1}'),
    _said("19.1", "T ::= [JER: UNWRAPPED] CHOICE { a INTEGER, b BOOLEAN }", ("b", True), "true"),
    # --- the strings: 9.5, 16.1.1, X.680 41.8 ---
    _component("16.1.1", '[JER: NAME AS "x y"]', "x y"),
    _component("16.1.1", '[JER: NAME AS "say ""so"""]', 'say "so"'),
    _component("16.1.1", '[JER: NAME AS ""]', ""),
    _component("16.1.1", '[JER: NAME AS "NAME"]', "NAME"),
    _component("16.1.1", "[JER: NAME AS {4, 1}]", "A"),
    _component("16.1.1", "[JER: NAME AS {0, 0, 4, 16}]", "\u0410"),
    _component("16.1.1", '[JER: NAME AS {"x", {0, 0, 0, 65}, {4, 2}, n}]', "xABq", 'n BMPString ::= "q"'),
    _component("9.5", "[JER: NAME AS n]", "xyz", 'n UTF8String ::= "xyz"'),
    _component("9.5", "[JER: NAME AS n]", "xyz", 'n IA5String ::= {m, "z"}\nm IA5String ::= "xy"'),
    _component("9.5", "[JER: NAME AS o.&v]", "of o", 'C ::= CLASS { &v VisibleString }\no C ::= { &v "of o" }'),
    _component("9.5", '[JER: NAME AS n {"a"}]', "a!", 'n {UTF8String: s} UTF8String ::= {s, "!"}'),
    # one whose own type has the instruction, or is under it
    _component("9.5", "[JER: NAME AS n]", "xyz", 'n S ::= "xyz"\nS ::= [JER: NAME AS n] UTF8String'),
    _said(
        "9.5", 'T ::= SEQUENCE { a S }\nn S ::= "xyz"\nS ::= UTF8String\nENCODING-CONTROL JER [NAME AS n] ALL',
        {"a": "b"}, '{"a":"b"}',
    ),
    # --- the keywords: 16.1.5 ---
    *(
        _component(clause, f"[JER: NAME AS {keyword}]", name)
        for clause, keyword, name in (
            ("16.1.5.1", "CAPITALIZED", "A-bC"),
            ("16.1.5.2", "UPPERCASED", "A-BC"),
            ("16.1.5.3", "UPPERCAMELCASED", "ABC"),
            ("16.1.5.4", "LOWERCASED", "a-bc"),
            ("16.1.5.5", "LOWERCAMELCASED", "aBC"),
        )
    ),
    # --- TEXT: 18.1 ---
    *_enumerated("18.1.5", '[JER: TEXT dark-red AS "x"]', "red", "x", "aB"),
    *_enumerated("18.1.5", '[JER: TEXT ALL AS UPPERCASED, aB AS "x"]', "RED", "DARK-RED", "x"),
    *_enumerated("18.1.5", '[JER: TEXT aB AS LOWERCASED, red AS CAPITALIZED, ALL AS UPPERCAMELCASED]', "Red", "DarkRed", "ab"),
    # --- what a reference has: 9.9, 13.1.2 ---
    _said("9.9", "T ::= SEQUENCE { a A }\nA ::= [JER: BASE64] OCTET STRING", {"a": b"\1"}, '{"a":"AQ=="}'),
    _said("9.9", "T ::= SEQUENCE { a B }\nB ::= A\nA ::= [JER: BASE64] OCTET STRING", {"a": b"\1"}, '{"a":"AQ=="}'),
    _said("9.9", 'T ::= SEQUENCE { a A }\nA ::= [JER: NAME AS "x"] INTEGER', {"a": 1}, '{"a":1}'),
    _octets("9.9", "T ::= A (SIZE (2))\nA ::= [JER: BASE64] OCTET STRING", True),
    _octets("9.9", "T ::= [5] A\nA ::= [JER: BASE64] [6] OCTET STRING (SIZE (2))", True),
    _octets("9.9", "T ::= A\nA ::= [JER: BASE64] OCTET STRING ('0102'H, ...)", True),
    _octets("9.9", "T ::= a < C\nC ::= CHOICE { a [JER: BASE64] OCTET STRING }", True),
    _octets("13.2", "T ::= [JER: NOT BASE64] A\nA ::= [JER: BASE64] OCTET STRING", False),
    _octets("13.2", "T ::= [JER: NOT BASE64] A (SIZE (2))\nA ::= [JER: BASE64] OCTET STRING", False),
    _octets("13.2", "T ::= B\nB ::= [JER: BASE64] A\nA ::= [JER: NOT BASE64] OCTET STRING", True),
    # what a type has is nothing to what it is made of, or to another that is made of that
    _said(
        "13.1.2", "T ::= SEQUENCE { a A, b B, c [JER: BASE64] A }\nB ::= [JER: BASE64] A\nA ::= OCTET STRING",
        {"a": b"\1", "b": b"\1", "c": b"\1"}, '{"a":"01","b":"AQ==","c":"AQ=="}',
    ),
    *(
        _said("13.3.2", 'T ::= [JER: TEXT b AS "y"] A\nA ::= [JER: TEXT a AS "x"] ENUMERATED { a, b }', number, text)
        for number, text in enumerate(('"a"', '"y"'))
    ),
    # --- the order of prefixes: 13.1.4, 13.3.2 ---
    _octets("13.1.4", "T ::= [JER: BASE64] [JER: NOT BASE64] OCTET STRING", True),
    _octets("13.1.4", "T ::= [JER: NOT BASE64] [JER: BASE64] OCTET STRING", False),
    _octets("13.1.4", "T ::= [JER: NOT BASE64] [5] IMPLICIT [JER: BASE64] OCTET STRING", False),
    _component("13.1.4", '[JER: NAME AS "o"] [JER: NAME AS "i"]', "o"),
    _component("13.1.4", '[JER: NAME AS "o"] [5] [JER: NOT NAME] [JER: NAME AS "i"]', "o"),
    _component("13.1.4", '[JER: NOT NAME] [JER: NAME AS "i"]', "a-bC"),
    # instructions of other kinds are each for itself (9.8)
    _said("9.8", 'T ::= SEQUENCE { a [JER: NAME AS "x"] [JER: BASE64] [JER: NOT TEXT] OCTET STRING }', {"a": b"\1"}, '{"x":"AQ=="}'),
    # --- where a NAME stands: 16.1.3 ---
    _said("16.1.3", 'T ::= CHOICE { a [JER: NAME AS "x"] NULL }', ("a", NULL), '{"x":null}'),
    _said("16.1.3", 'T ::= SET { a [JER: NAME AS "x"] INTEGER }', {"a": 1}, '{"x":1}'),
    _said("16.1.3", 'T ::= SEQUENCE { a [JER: NAME AS "x"] INTEGER (0..5) }', {"a": 1}, '{"x":1}'),
    _said("16.1.3", 'T ::= SEQUENCE { a SEQUENCE OF [JER: NAME AS "x"] INTEGER }', {"a": [1]}, '{"a":[1]}'),
    _said("16.1.3", 'T ::= SEQUENCE { ..., a [JER: NAME AS "x"] INTEGER, [[ b [JER: NAME AS "y"] INTEGER ]] }', {"a": 1, "b": 2}, '{"x":1,"y":2}'),
    _said("16.1.3", 'T ::= SEQUENCE { b a < C }\nC ::= CHOICE { a [JER: NAME AS "x"] NULL }', {"b": NULL}, '{"b":null}'),
    # the components of another are the ones that it has (X.680 25.4)
    _said(
        "16.1.3", 'T ::= SEQUENCE { a INTEGER, COMPONENTS OF S }\nS ::= SEQUENCE { b [JER: NAME AS "x"] INTEGER, c [JER: BASE64] OCTET STRING }',
        {"a": 1, "b": 2, "c": b"\1"}, '{"a":1,"x":2,"c":"AQ=="}',
    ),
    # an actual stands where its dummy does (X.683 9.7)
    _said(
        "16.1.3", 'T ::= P {[JER: NAME AS "x"] INTEGER, A}\nP {X, Y} ::= SEQUENCE { a X, b Y, c [JER: NAME AS "z"] Y }\nA ::= [JER: NAME AS "y"] INTEGER',
        {"a": 1, "b": 2, "c": 3}, '{"x":1,"b":2,"z":3}',
    ),
    _said(
        "9.9", "T ::= P {[JER: BASE64] OCTET STRING, OCTET STRING}\nP {X, Y} ::= SEQUENCE { a X, b Y, c [JER: BASE64] Y, d [JER: NOT BASE64] X }",
        dict.fromkeys("abcd", b"\1"), '{"a":"AQ==","b":"01","c":"AQ==","d":"01"}',
    ),
    _said("9.9", "T ::= P {SEQUENCE { a INTEGER }}\nP {X} ::= [JER: ARRAY] [5] X", {"a": 1}, "[1]"),
    _octets("13.1.4", "T ::= P {[JER: BASE64] OCTET STRING}\nP {X} ::= [JER: NOT BASE64] [5] X", False),
    # --- a type in a constraint: 13.3.3 ---
    _said(
        "13.3.3", "T ::= OCTET STRING (CONTAINING [JER: ARRAY] SEQUENCE { a INTEGER })",
        Contained({"a": 1}), '{"containing":[1]}',
    ),
    _said(
        "13.3.3", "T ::= OCTET STRING (CONTAINING [JER: ARRAY] SEQUENCE { a INTEGER } ENCODED BY {2 1 7})",
        Contained({"a": 1}), '"5B315D"',
    ),
    _said(
        "13.3.3", "T ::= SEQUENCE { i C.&i ({S}), a C.&T ({S}{@i}) }\nC ::= CLASS { &i INTEGER UNIQUE, &T }\nS C ::= { {&i 1, &T [JER: BASE64] OCTET STRING} | {&i 2, &T OCTET STRING} }",
        {"i": 1, "a": bytes.fromhex("040101")}, '{"i":1,"a":"AQ=="}',
    ),
    # and of the type that a constraint on an open type names, which its values are of (41, X.680 51.6)
    _said(
        "13.3.3", "T ::= SEQUENCE { a C.&T ([JER: BASE64] OCTET STRING), b C.&T (B), c C.&T (OCTET STRING) }\nB ::= [JER: BASE64] OCTET STRING\nC ::= CLASS { &T }",
        {"a": bytes.fromhex("040101"), "b": bytes.fromhex("040102"), "c": bytes.fromhex("040103")}, '{"a":"AQ==","b":"Ag==","c":"03"}',
    ),
    _octets("13.3.3", "T ::= OCTET STRING (A)\nA ::= [JER: BASE64] OCTET STRING", False),
    _octets("13.3.3", "T ::= OCTET STRING ([JER: BASE64] OCTET STRING)", False),
    # --- a type that leads back to itself ---
    _said("9.9", "T ::= [JER: ARRAY] SEQUENCE { a INTEGER, n T OPTIONAL }", {"a": 1, "n": {"a": 2}}, "[1,[2]]"),
    _said("13.1.2", "T ::= SEQUENCE { a INTEGER, n B OPTIONAL }\nB ::= [JER: ARRAY] T", {"a": 1, "n": {"a": 2, "n": {"a": 3}}}, '{"a":1,"n":[2,[3]]}'),
    _said(
        "13.2", "T ::= [JER: ARRAY] SEQUENCE { a INTEGER, n [JER: NOT ARRAY] T OPTIONAL }",
        {"a": 1, "n": {"a": 2, "n": {"a": 3}}}, '[1,{"a":2,"n":{"a":3}}]',
    ),
    # nor does an instruction hide that it is a CHOICE, whose tag is not taken off (X.680 31.2.7 c)
    _said(
        "13.1.2", "M DEFINITIONS IMPLICIT TAGS ::= BEGIN T ::= [JER: NOT UNWRAPPED] CHOICE { a SEQUENCE { b [1] T OPTIONAL }, n INTEGER } END",
        ("a", {"b": ("n", 5)}), '{"a":{"b":{"n":5}}}',
    ),
    # --- a control section's targets: 12.2, every type that a type assignment has ---
    _said(
        "12.2.2", "T ::= SEQUENCE { a SEQUENCE { b INTEGER }, c A }\nA ::= [5] SEQUENCE { d INTEGER } (WITH COMPONENTS {d})\nENCODING-CONTROL JER [ARRAY] ALL",
        {"a": {"b": 1}, "c": {"d": 2}}, '[{"b":1},[2]]',
    ),
    # a reference that is assigned too, and none that a component has
    _said(
        "12.2.2", "T ::= SEQUENCE { a P {INTEGER}, b B }\nB ::= P {BOOLEAN}\nP {X} ::= SEQUENCE { x X }\nENCODING-CONTROL JER [ARRAY] ALL",
        {"a": {"x": 1}, "b": {"x": True}}, '[{"x":1},[true]]',
    ),
    # no value set, which is an assignment of another kind (X.680 16.6)
    _said(
        "12.2.2", "T ::= SEQUENCE { a A, b B }\nA OCTET STRING ::= {'01'H}\nB ::= OCTET STRING\nENCODING-CONTROL JER [BASE64] OCTET STRING [NOT BASE64] ALL",
        {"a": b"\1", "b": b"\1"}, '{"a":"AQ==","b":"01"}',
    ),
    _octets("12.2.2", "T A ::= {'0102'H | '03'H}\nA ::= [JER: NOT BASE64] OCTET STRING\nENCODING-CONTROL JER [BASE64] ALL", False),
    # --- 12.3, every place where a type of a kind stands ---
    _said(
        "12.3.2", "T ::= SEQUENCE { a SEQUENCE OF INTEGER, b SET { c INTEGER }, d SEQUENCE OF SEQUENCE { e INTEGER }, f CHOICE { g SEQUENCE {} } }\nENCODING-CONTROL JER [ARRAY] SEQUENCE",
        {"a": [1], "b": {"c": 2}, "d": [{"e": 3}], "f": ("g", {})}, '[[1],{"c":2},[[3]],{"g":[]}]',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a SET OF E, b SEQUENCE OF E }\nE ::= SEQUENCE { k IA5String, v NULL }\nENCODING-CONTROL JER [OBJECT] SET OF",
        {"a": [{"k": "x", "v": NULL}], "b": [{"k": "x", "v": NULL}]}, '{"a":{"x":null},"b":[{"k":"x","v":null}]}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a CHOICE { b INTEGER }, c C }\nC ::= [5] CHOICE { d NULL }\nENCODING-CONTROL JER [UNWRAPPED] CHOICE",
        {"a": ("b", 1), "c": ("d", NULL)}, '{"a":1,"c":null}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a ENUMERATED { x, y }, b E (z) }\nE ::= ENUMERATED { y, z }\nENCODING-CONTROL JER [TEXT ALL AS UPPERCASED] ENUMERATED",
        {"a": 1, "b": 1}, '{"a":"Y","b":"Z"}',
    ),
    # what a TEXT for all of them names is an item of some (18.1.5)
    _said(
        "12.3.2", 'T ::= SEQUENCE { a ENUMERATED { x, y }, b ENUMERATED { y, z } }\nENCODING-CONTROL JER [TEXT x AS "1", z AS "3"] ENUMERATED',
        {"a": 0, "b": 1}, '{"a":"1","b":"3"}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a [5] OCTET STRING (SIZE (1)), b SEQUENCE OF OCTET STRING, c BIT STRING (SIZE (8)), d OCTET STRING (CONTAINING OCTET STRING ENCODED BY {2 1 7}) }\nENCODING-CONTROL JER [BASE64] OCTET STRING",
        {"a": b"\1", "b": [b"\1"], "c": BitString(b"\1"), "d": b"1"}, '{"a":"AQ==","b":["AQ=="],"c":"01","d":"MQ=="}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a P {OCTET STRING}, b P {INTEGER} }\nP {X} ::= SEQUENCE { x X, y OCTET STRING }\nENCODING-CONTROL JER [BASE64] OCTET STRING",
        {"a": {"x": b"\1", "y": b"\1"}, "b": {"x": 1, "y": b"\1"}}, '{"a":{"x":"AQ==","y":"AQ=="},"b":{"x":1,"y":"AQ=="}}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { i C.&i ({S}), a C.&T ({S}{@i}) }\nC ::= CLASS { &i INTEGER UNIQUE, &T }\nS C ::= { {&i 1, &T OCTET STRING} }\nENCODING-CONTROL JER [BASE64] OCTET STRING",
        {"i": 1, "a": bytes.fromhex("040101")}, '{"i":1,"a":"AQ=="}',
    ),
    # the SEQUENCE that a version bracket or INSTANCE OF is said to be is written by no module (X.680 25.1, X.681 C.7)
    _said(
        "12.3.2", "T ::= SEQUENCE { ..., [[ a INTEGER, b SEQUENCE {} ]], ..., c INTEGER }\nENCODING-CONTROL JER [ARRAY] SEQUENCE [NOT ARRAY] ALL",
        {"a": 1, "b": {}, "c": 3}, '{"a":1,"b":[],"c":3}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a INSTANCE OF TYPE-IDENTIFIER ({S}) }\nS TYPE-IDENTIFIER ::= { {INTEGER IDENTIFIED BY {2 1}} }\nENCODING-CONTROL JER [ARRAY] SEQUENCE",
        {"a": {"type-id": (2, 1), "value": bytes.fromhex("020105")}}, '[{"type-id":"2.1","value":5}]',
    ),
    # a NAME for every component whose type is of a kind, or is no component's
    _said(
        "12.3.2", "T ::= SEQUENCE { a OCTET STRING, b [5] OCTET STRING (SIZE (1)), c A, d INTEGER }\nA ::= OCTET STRING\nENCODING-CONTROL JER [NAME AS CAPITALIZED] OCTET STRING, ALL",
        {"a": b"\1", "b": b"\1", "c": b"\1", "d": 1}, '{"A":"01","B":"01","c":"01","d":1}',
    ),
    _said(
        "12.3.2", "T ::= SEQUENCE { a P {OCTET STRING, B}, b [JER: NAME AS LOWERCASED] OCTET STRING }\nP {X, Y} ::= CHOICE { x X, y Y }\nB ::= OCTET STRING\nENCODING-CONTROL JER [NAME AS CAPITALIZED] OCTET STRING",
        {"a": ("x", b"\1"), "b": b"\1"}, '{"a":{"X":"01"},"b":"01"}',
    ),
    _octets("12.1.4", "T ::= OCTET STRING\nENCODING-CONTROL JER [BASE64] SEQUENCE, OCTET STRING, SET OF", True),
    # --- the order of a section, and prefixes after it: 13.1.3, 13.1.4 ---
    _octets("13.1.3", "T ::= OCTET STRING\nENCODING-CONTROL JER [BASE64] ALL [NOT BASE64] OCTET STRING", False),
    _octets("13.1.3", "T ::= OCTET STRING\nENCODING-CONTROL JER [NOT BASE64] OCTET STRING [BASE64] ALL", True),
    _octets("13.1.3", "T ::= A\nA ::= OCTET STRING\nENCODING-CONTROL JER [BASE64] ALL [NOT BASE64] OCTET STRING", True),
    _octets("13.1.3", "T ::= OCTET STRING (SIZE (2))\nENCODING-CONTROL JER [BASE64] ALL [NOT BASE64] OCTET STRING", False),
    _octets("13.1.4", "T ::= [JER: NOT BASE64] OCTET STRING\nENCODING-CONTROL JER [BASE64] ALL, OCTET STRING", False),
    _octets("13.1.4", "T ::= [5] [JER: BASE64] OCTET STRING (SIZE (2))\nENCODING-CONTROL JER [NOT BASE64] ALL, OCTET STRING", True),
    _component("13.1.4", '[JER: NAME AS "x"]', "x", "ENCODING-CONTROL JER [NAME AS CAPITALIZED] SEQUENCE, ALL"),
    _said(
        "13.1.4", "T ::= SEQUENCE { a [JER: NOT NAME] OCTET STRING, b OCTET STRING }\nENCODING-CONTROL JER [NAME AS CAPITALIZED] OCTET STRING",
        {"a": b"\1", "b": b"\1"}, '{"a":"01","B":"01"}',
    ),
    # a section that is another rule's, or a prefix, changes no JSON (X.680 9.5)
    _octets("9.5", "M DEFINITIONS XER INSTRUCTIONS ::= BEGIN T ::= [LIST] OCTET STRING ENCODING-CONTROL XER [BASE64] ALL END", False),
    _octets("9.5", "T ::= OCTET STRING\nENCODING-CONTROL XER [LIST] ALL\nENCODING-CONTROL JER [BASE64] ALL\nENCODING-CONTROL ABC x [y", True),
    _octets("9.5", "M DEFINITIONS XER INSTRUCTIONS ::= BEGIN T ::= [LIST] [JER: BASE64] OCTET STRING ENCODING-CONTROL XER [NOT BASE64] ALL END", True),
)  # fmt: skip


def _together(clause: str, value, json: str, *bodies: tuple[str, str]) -> Said:
    return Said(clause, tuple((name, module(body, name)) for name, body in bodies), value, json)


#: What a module makes of the types of others, and they of its own. T is the first one's.
TOGETHER = (
    _together(
        "9.5", {"a": 1, "b": 2}, '{"of Lib":1,"also":2}',
        ("M", "IMPORTS n, m FROM Lib;\nT ::= SEQUENCE { a [JER: NAME AS n] INTEGER, b [JER: NAME AS Lib.m] INTEGER }"),
        ("Lib", 'n UTF8String ::= "of Lib"\nm S ::= "also"\nS ::= [JER: NAME AS n] IA5String'),
    ),
    # 9.9: what a type has in its module goes where it goes, and what a section says of types goes nowhere
    _together(
        "9.9", {"a": b"\1", "b": b"\1"}, '{"a":"AQ==","b":"01"}',
        ("M", "IMPORTS A FROM Lib;\nT ::= SEQUENCE { a A, b OCTET STRING }"),
        ("Lib", "A ::= OCTET STRING\nENCODING-CONTROL JER [BASE64] ALL [NAME AS CAPITALIZED] OCTET STRING"),
    ),
    _together(
        "12.4.3", {"a": {"x": 1}, "b": {"c": {"x": 2}}, "c": {"x": 3}}, '{"a":[1],"b":[{"x":2}],"c":[3]}',
        ("M", "IMPORTS A, B FROM Lib;\nT ::= SEQUENCE { a A, b B, c Lib.A }\nENCODING-CONTROL JER [ARRAY] ALL IMPORTS FROM Lib"),
        ("Lib", "A ::= SEQUENCE { x INTEGER }\nB ::= SEQUENCE { c A }"),
    ),
    # not what this module takes from the other without listing it, which nothing but BCIR reads (X.680 13.16), whatever the
    # name of the other
    _together(
        "12.4.2", {"a": b"\1", "b": b"\1"}, '{"a":"AQ==","b":"01"}',
        ("M", "IMPORTS A FROM None;\nT ::= SEQUENCE { a A, b B }\nENCODING-CONTROL JER [BASE64] ALL IMPORTS FROM None"),
        ("None", "A ::= OCTET STRING\nB ::= OCTET STRING"),
    ),
    # nor what this module assigns by the name of one that it lists
    _together(
        "12.4.2", {"a": b"\1", "b": b"\1"}, '{"a":"01","b":"AQ=="}',
        ("M", "IMPORTS A FROM Lib;\nT ::= SEQUENCE { a A, b Lib.A }\nA ::= OCTET STRING\nENCODING-CONTROL JER [BASE64] ALL IMPORTS FROM Lib"),
        ("Lib", "A ::= OCTET STRING"),
    ),
    # a value set of another module's type is none of ALL either, and what is made of that type is one
    _together(
        "12.2.2", {"a": b"\1", "b": b"\1"}, '{"a":"01","b":"AQ=="}',
        ("M", "IMPORTS A, x FROM Lib;\nT ::= SEQUENCE { a V, b B }\nV A ::= {x}\nB ::= A\nENCODING-CONTROL JER [BASE64] ALL [NOT BASE64] SEQUENCE"),
        ("Lib", "A ::= OCTET STRING\nx A ::= '01'H"),
    ),
    # after what the exporting module gives them, and before what this one gives a use of them
    _together(
        "12.4.3", {"a": b"\1", "b": b"\1", "c": b"\1"}, '{"a":"01","b":"AQ==","c":"01"}',
        ("M", "IMPORTS A FROM Lib;\nT ::= SEQUENCE { a A, b [JER: BASE64] A, c B }\nB ::= A\nENCODING-CONTROL JER [NOT BASE64] ALL IMPORTS FROM Lib"),
        ("Lib", "A ::= [JER: BASE64] OCTET STRING"),
    ),
    _together(
        "13.1.3", b"\1", '"AQ=="',
        ("M", "IMPORTS A FROM Lib;\nT ::= A\nENCODING-CONTROL JER [BASE64] ALL [NOT BASE64] ALL IMPORTS FROM Lib"),
        ("Lib", "A ::= OCTET STRING"),
    ),
    # those of the one module, and no NAME, which no use has of its type
    _together(
        "12.4.3", {"a": b"\1", "b": b"\1"}, '{"a":"AQ==","b":"01"}',
        ("M", "IMPORTS A FROM Lib B FROM Two;\nT ::= SEQUENCE { a A, b B }\nENCODING-CONTROL JER [BASE64] ALL IMPORTS FROM Lib [NAME AS CAPITALIZED] ALL IMPORTS FROM Two"),
        ("Lib", "A ::= OCTET STRING"),
        ("Two", "B ::= OCTET STRING"),
    ),
    _together(
        "12.4.3", {"a": {"x": 1}}, '{"a":[1]}',
        ("M", "IMPORTS P {} FROM Lib;\nT ::= SEQUENCE { a P {INTEGER} }\nENCODING-CONTROL JER [ARRAY] ALL IMPORTS FROM Lib"),
        ("Lib", "P {X} ::= SEQUENCE { x X }"),
    ),
    # 12.4.4: a type that is exported again is what it was, and one made of it has what it is given here
    _together(
        "12.4.4", {"a": b"\1", "b": b"\1"}, '{"a":"01","b":"AQ=="}',
        ("N", "IMPORTS A, B FROM M;\nT ::= SEQUENCE { a A, b B }"),
        ("M", "EXPORTS A, B;\nIMPORTS A FROM Lib;\nB ::= A\nENCODING-CONTROL JER [BASE64] ALL IMPORTS FROM Lib"),
        ("Lib", "A ::= OCTET STRING"),
    ),
    # 12.3.2: a type stands in the module that writes it, wherever that is used
    _together(
        "12.3.2", {"a": b"\1", "b": b"\1", "c": 2}, '{"A":"01","b":"AQ==","of Lib":2}',
        ("M", 'IMPORTS S FROM Lib;\nT ::= SEQUENCE { a OCTET STRING, COMPONENTS OF S }\nn UTF8String ::= "of M"\nENCODING-CONTROL JER [NAME AS CAPITALIZED] OCTET STRING'),
        ("Lib", 'S ::= SEQUENCE { b OCTET STRING, c [JER: NAME AS n] INTEGER }\nn UTF8String ::= "of Lib"\nENCODING-CONTROL JER [BASE64] OCTET STRING'),
    ),
    _together(
        "12.3.2", {"a": b"\1", "b": b"\1"}, '{"a":"01","b":"AQ=="}',
        ("M", "IMPORTS P {} FROM Lib;\nT ::= P {OCTET STRING}"),
        ("Lib", "P {X} ::= SEQUENCE { a X, b OCTET STRING }\nENCODING-CONTROL JER [BASE64] OCTET STRING"),
    ),
    _together(
        "12.3.2", {"a": b"\1", "b": b"\1"}, '{"A":"AQ==","b":"01"}',
        ("M", "IMPORTS P {} FROM Lib;\nT ::= P {OCTET STRING}\nENCODING-CONTROL JER [BASE64] OCTET STRING [NAME AS UPPERCASED] OCTET STRING"),
        ("Lib", "P {X} ::= SEQUENCE { a X, b OCTET STRING }"),
    ),
    _together(
        "12.3.2", b"\1", '"AQ=="',
        ("M", "IMPORTS C FROM Lib;\nT ::= a < C\nENCODING-CONTROL JER [NOT BASE64] OCTET STRING"),
        ("Lib", "C ::= CHOICE { a OCTET STRING }\nENCODING-CONTROL JER [BASE64] OCTET STRING"),
    ),
    _together(
        "12.3.2", {"i": 1, "a": bytes.fromhex("040101")}, '{"i":1,"a":"AQ=="}',
        ("M", "IMPORTS C, S FROM Lib;\nT ::= SEQUENCE { i C.&i ({S}), a C.&T ({S}{@i}) }\nENCODING-CONTROL JER [NOT BASE64] OCTET STRING"),
        ("Lib", "C ::= CLASS { &i INTEGER UNIQUE, &T }\nS C ::= { {&i 1, &T OCTET STRING} }\nENCODING-CONTROL JER [BASE64] OCTET STRING"),
    ),
)  # fmt: skip


_NO_INSTRUCTION = "expected a JER encoding instruction (X.697 9.1), found "
_NO_NAME = "expected a keyword of X.697 16.1.1 or a character string, found "
_NO_REFERENCE = "is no encoding reference, which has no lower-case letter (X.680 12.25)"
_NO_END = "the XER encoding instruction that begins here has no end"
_NO_TARGET = "expected ALL or one of CHOICE, ENUMERATED, OCTET STRING, SEQUENCE and SET OF (X.697 12.1.4), found "
_LISTED = "a JER NAME: a character string value in braces lists strings, characters by their cells and value references"
_NEITHER = "is neither an enumeration item of UTF8String nor a value assigned in this module or one it imports"
_A_DUMMY = "a JER NAME names a dummy, and a value in an encoding instruction is one that its module defines or imports"


def _named_as(string: str, more: str = "") -> str:
    return f"T ::= SEQUENCE {{ a [JER: NAME AS {string}] INTEGER }}\n{more}"


#: What no module may write: a clause, the body of a module, and what its refusal says.
REFUSED = (
    ("9.1", "T ::= [JER: X] INTEGER", f"{_NO_INSTRUCTION}'X'"),
    ("9.1", "T ::= [JER:] INTEGER", f"{_NO_INSTRUCTION}']'"),
    ("9.1", "T ::= [JER: 5] INTEGER", f"{_NO_INSTRUCTION}'5'"),
    ("9.1", "T ::= [JER: Array] SEQUENCE {}", f"{_NO_INSTRUCTION}'Array'"),
    ("9.1", "T ::= [JER: NOT] INTEGER", f"{_NO_INSTRUCTION}']'"),
    ("9.1", "T ::= [JER: NOT NOT ARRAY] SEQUENCE {}", f"{_NO_INSTRUCTION}'NOT'"),
    ("9.1", "T ::= [JER: ARRAY BASE64] INTEGER", "expected ']', found 'BASE64'"),
    ("9.1", "T ::= [JER: ARRAY, BASE64] INTEGER", "expected ']', found ','"),
    ("9.1", "T ::= [JER: BASE64", "expected ']', found 'END'"),
    ("8.5", "T ::= [JER: IN] INTEGER", f"{_NO_INSTRUCTION}'IN'"),
    # an encoding reference that is not JER, or none where the module's is another (X.680 31.3)
    ("10", "T ::= [BASE64] OCTET STRING", "expected number, found 'BASE64'"),
    ("10", "T ::= [TAG: BASE64] OCTET STRING", "expected number, found 'BASE64'"),
    ("10", "M DEFINITIONS JER INSTRUCTIONS ::= BEGIN T ::= [5] INTEGER END", f"{_NO_INSTRUCTION}'5'"),
    ("X.680 12.25", "T ::= [Jer: ARRAY] SEQUENCE {}", f"Jer {_NO_REFERENCE}"),
    ("X.680 12.25", "T ::= INTEGER ENCODING-CONTROL Xer LIST", f"Xer {_NO_REFERENCE}"),
    ("X.680 12.25", "M DEFINITIONS Tag INSTRUCTIONS ::= BEGIN T ::= INTEGER END", f"Tag {_NO_REFERENCE}"),
    # what is passed over has an end, and no bracket before that (X.680 E.1)
    ("X.680 31.3", "T ::= [XER: LIST INTEGER", _NO_END),
    ("X.680 31.3", "T ::= [XER: LIST [5] INTEGER", _NO_END),
    ("X.680 31.3", "T ::= SEQUENCE { a INTEGER, ..., [[ b [XER: LIST ]], ... }", _NO_END),
    # NAME (16.1.1, 16.1.2)
    ("16.1.2", "T ::= SEQUENCE { a [JER: NAME] INTEGER }", "expected 'AS', found ']'"),
    ("16.1.2", 'T ::= SEQUENCE { a [JER: NOT NAME AS "x"] INTEGER }', "expected ']', found 'AS'"),
    ("16.1.1", 'T ::= SEQUENCE { a [JER: NAME "x"] INTEGER }', "expected 'AS', found 'x'"),
    ("16.1.1", _named_as("UNCAPITALIZED"), f"{_NO_NAME}'UNCAPITALIZED'"),
    ("16.1.1", _named_as("Capitalized"), f"{_NO_NAME}'Capitalized'"),
    ("16.1.1", _named_as("5"), f"{_NO_NAME}'5'"),
    ("16.1.1", _named_as("'41'H"), f"{_NO_NAME}'41'"),
    ("16.1.1", _named_as("{}"), _LISTED),
    ("16.1.1", _named_as('{"a", {"b"}}'), _LISTED),
    ("16.1.1", _named_as('{"a", {4, 1, n}}', 'n UTF8String ::= "b"'), _LISTED),
    ("16.1.1", _named_as("{8, 0}"), "a JER NAME: {8, 0} is no character of IA5String"),
    ("16.1.1", _named_as("{1, 2, 3}"), "a JER NAME: {1, 2, 3} is no character of UTF8String"),
    ("16.1.1", _named_as("{0, 0, 216, 0}"), "a JER NAME: {0, 0, 216, 0} is no character of UTF8String"),
    # what a value reference is one of (9.5)
    ("9.5", _named_as("n"), f"module M: a JER NAME: 'n' {_NEITHER}"),
    ("9.5", _named_as('{"x", n}'), f"a JER NAME: 'n' {_NEITHER}"),
    ("9.5", _named_as("n", "n INTEGER ::= 5"), "'n' is a value of INTEGER, which is none of UTF8String (X.680 C.6.1)"),
    ("9.5", _named_as("n", 'n T61String ::= "x"'), "'n' is a value of T61String, which is none of UTF8String (X.680 C.6.1)"),
    ("9.5", _named_as("n", "n UTF8String ::= m\nm UTF8String ::= n"), "is defined in terms of itself (X.680 16.2)"),
    ("9.5", f'T ::= P {{"x"}}\nP {{UTF8String: n}} ::= {_named_as("n")[6:]}', _A_DUMMY),
    ("9.5", f'T ::= P {{"x"}}\nP {{UTF8String: n}} ::= {_named_as("n")[6:]}n UTF8String ::= "y"', _A_DUMMY),
    ("9.5", 'P {UTF8String: n} ::= [JER: TEXT a AS {"y", n}] ENUMERATED { a }', _A_DUMMY.replace("NAME", "TEXT")),
    # of an instruction that no type has, too
    ("9.5", "T ::= INTEGER\nENCODING-CONTROL JER [NAME AS n] SEQUENCE", f"module M: a JER NAME: 'n' {_NEITHER}"),
    ("9.5", "T ::= INTEGER\nENCODING-CONTROL JER [NOT TEXT] ALL [TEXT a AS n] ENUMERATED", f"a JER TEXT: 'n' {_NEITHER}"),
    ("9.5", "T ::= P {NULL}\nP {X} ::= SEQUENCE { a [JER: NAME AS n] X }", f"a JER NAME: 'n' {_NEITHER}"),
    # TEXT (18.1.1, 18.1.2, 18.2.2)
    ("18.1.2", "T ::= [JER: TEXT] ENUMERATED { a }", "expected identifier, found ']'"),
    ("18.1.2", 'T ::= [JER: NOT TEXT a AS "x"] ENUMERATED { a }', "expected ']', found 'a'"),
    ("18.1.1", 'T ::= [JER: TEXT AS "x"] ENUMERATED { a }', "expected identifier, found 'AS'"),
    ("18.1.1", 'T ::= [JER: TEXT A AS "x"] ENUMERATED { a }', "expected identifier, found 'A'"),
    ("18.1.1", 'T ::= [JER: TEXT a AS "x", ] ENUMERATED { a }', "expected identifier, found ']'"),
    ("18.1.1", 'T ::= [JER: TEXT a AS "x" b AS "y"] ENUMERATED { a, b }', "expected ']', found 'b'"),
    ("18.2.2", 'T ::= [JER: TEXT a AS "x", a AS "y"] ENUMERATED { a }', "a TEXT changes a twice (X.697 18.2.2)"),
    ("18.2.2", "T ::= [JER: TEXT ALL AS UPPERCASED, ALL AS UPPERCASED] ENUMERATED { a }", "a TEXT changes ALL twice (X.697 18.2.2)"),
    ("18.2.2", 'T ::= [JER: TEXT ALL AS "x"] ENUMERATED { a }', "a TEXT changes ALL by a keyword (X.697 18.2.2)"),
    # a control section (11.1, 12.1.4, X.680 54)
    ("11.1", "T ::= INTEGER ENCODING-CONTROL JER", "expected '[', found 'END'"),
    ("11.1", "T ::= INTEGER ENCODING-CONTROL JER ARRAY ALL", "expected '[', found 'ARRAY'"),
    ("12.1.4", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY]", f"{_NO_TARGET}'END'"),
    ("12.1.4", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL,", f"{_NO_TARGET}'END'"),
    ("12.1.4", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL SEQUENCE", "expected 'END', found 'SEQUENCE'"),
    ("12.2.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] T", f"{_NO_TARGET}'T'"),
    ("12.3.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] INTEGER", f"{_NO_TARGET}'INTEGER'"),
    ("12.3.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] SET", f"{_NO_TARGET}'SET'"),
    ("12.3.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] SEQUENCE OF", "expected 'END', found 'OF'"),
    ("12.3.1", "T ::= INTEGER ENCODING-CONTROL JER [BASE64] OCTET", f"{_NO_TARGET}'OCTET'"),
    ("12.4.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL IMPORTS", "expected 'FROM', found 'END'"),
    ("12.4.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL IMPORTS FROM lib", "expected typereference, found 'lib'"),
    ("12.4.2", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL IMPORTS FROM Lib", "ALL IMPORTS FROM Lib, and the module takes nothing from Lib in its IMPORTS (X.697 12.4.2)"),
    ("54.3", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL ENCODING-CONTROL JER [ARRAY] ALL", "JER has one encoding control section (X.680 54.2, 54.3)"),
    ("54.3", "T ::= INTEGER ENCODING-CONTROL XER LIST ENCODING-CONTROL XER LIST", "XER has one encoding control section (X.680 54.2, 54.3)"),
    ("54.1", "T ::= INTEGER ENCODING-CONTROL JER [ARRAY] ALL U ::= INTEGER", "expected 'END', found 'U'"),
    ("54.1", "ENCODING-CONTROL JER [ARRAY] ALL T ::= INTEGER", "expected 'END', found 'T'"),
    ("54.3", "T ::= INTEGER ENCODING-CONTROL TAG [ARRAY] ALL", "TAG has no encoding control section (X.680 54.2, 54.3)"),
    # a prefix is nothing to what a type is, or may be under a tag (X.680 25.2, 31.2.7, 31.2.9)
    ("31.2.9", "T ::= [5] IMPLICIT [JER: UNWRAPPED] CHOICE { a NULL }", "IMPLICIT cannot tag a CHOICE or an open type"),
    ("X.683 8.8", "T ::= P {INTEGER}\nP {X} ::= SEQUENCE { a X, b [JER: ARRAY] P {X} }", "type P leads back to itself, and neither through what is OPTIONAL"),
    ("31.2.9", "T ::= P {NULL}\nP {X} ::= [5] IMPLICIT [JER: ARRAY] X", "IMPLICIT cannot tag a dummy reference"),
    ("29.3", "M DEFINITIONS ::= BEGIN T ::= CHOICE { a [JER: BASE64] OCTET STRING, b OCTET STRING } END", "'a' and 'b' share the tag OCTET_STRING (X.680 29.3)"),
)  # fmt: skip

#: What the clauses on the instructions forbid of a type that has them in the end, whichever way it came to them: a
#: clause, the body of a module, and what the codec says of its T.
HELD = (
    ("14.2", "T ::= [JER: ARRAY] INTEGER", "14.2 restricts ARRAY to a sequence type; got INTEGER"),
    ("14.2", "T ::= [JER: ARRAY] SET {}", "14.2 restricts ARRAY to a sequence type; got"),
    ("14.2", "T ::= [JER: ARRAY] SEQUENCE { a NULL OPTIONAL }", "14.2 forbids a component that produces the JSON token null"),
    ("15.2", "T ::= SEQUENCE { a [JER: BASE64] BIT STRING }", "15.2 restricts BASE64 to an octetstring type"),
    ("15.2", "T ::= INTEGER\nENCODING-CONTROL JER [BASE64] ALL", "15.2 restricts BASE64 to an octetstring type"),
    ("16.2", 'T ::= SEQUENCE { a [JER: NAME AS "b"] INTEGER, b INTEGER }', "16.2 has no two components of a type share one name; 'a' and 'b'"),
    ("16.2", "T ::= SET { a-b OCTET STRING, aB OCTET STRING }\nENCODING-CONTROL JER [NAME AS LOWERCAMELCASED] OCTET STRING", "16.2 has no two components"),
    ("17.2", "T ::= [JER: OBJECT] SEQUENCE OF SEQUENCE { a UTF8String, b NULL }", "17.2 restricts OBJECT to a set-of type"),
    ("17.2", "T ::= SEQUENCE { a SET OF INTEGER }\nENCODING-CONTROL JER [OBJECT] SET OF", "17.2 requires the component of an OBJECT set-of to be a sequence type"),
    ("18.2.1", 'T ::= [JER: TEXT a AS "x"] INTEGER { a(1) }', "18.2.1 restricts TEXT to an enumerated type"),
    ("18.2.3", 'T ::= [JER: TEXT a AS "b"] ENUMERATED { a, b }', "18.2.3 forbids two identical strings in the final set; ['b']"),
    ("18.2.3", "T ::= ENUMERATED { a-b, aB }\nENCODING-CONTROL JER [TEXT ALL AS UPPERCAMELCASED] ENUMERATED", "18.2.3 forbids two identical strings"),
    ("18.1.1", 'T ::= [JER: TEXT c AS "x"] ENUMERATED { a, b }', "a TEXT instruction names ['c'], which is not an enumeration identifier"),
    ("19.2.1", "T ::= [JER: UNWRAPPED] SEQUENCE {}", "19.2.1 restricts UNWRAPPED to a choice type"),
    ("19.2.2", "T ::= SEQUENCE { a CHOICE { b UTF8String, c DATE } }\nENCODING-CONTROL JER [UNWRAPPED] CHOICE", "19.2.2 admits at most one alternative"),
)  # fmt: skip

#: A string that the instructions of one of two modules lack, each of which takes from the other: the body of M, that of
#: Lib, and the module that is told. What a control section writes is that module's own, and what a template's body does
#: is read where an instance is asked for, as a bound in it is.
TOLD = (
    ("IMPORTS P FROM Lib;\nA ::= P{INTEGER}", "IMPORTS A FROM M;\nU ::= A\nP{X} ::= SEQUENCE { a X }\nENCODING-CONTROL JER [NAME AS gone] SEQUENCE", "Lib"),
    ("IMPORTS P FROM Lib;\nA ::= P{INTEGER}", "IMPORTS A FROM M;\nU ::= A\nB ::= P{BOOLEAN}\nP{X} ::= SEQUENCE { a X }\nENCODING-CONTROL JER [NAME AS gone] SEQUENCE", "Lib"),
    ("IMPORTS B FROM Lib;\nA ::= SEQUENCE { l B }", "IMPORTS A FROM M;\nU ::= A\nB ::= SEQUENCE { a [JER: NAME AS gone] INTEGER }", "Lib"),
    ("IMPORTS P FROM Lib;\nA ::= P{INTEGER}", "IMPORTS A FROM M;\nU ::= A\nP{X} ::= SEQUENCE { a [JER: NAME AS gone] X }", "M"),
    ("IMPORTS P FROM Lib;\nA ::= P{INTEGER}", "IMPORTS A FROM M;\nU ::= A\nB ::= P{BOOLEAN}\nP{X} ::= SEQUENCE { a [JER: NAME AS gone] X }", "M"),
    ("IMPORTS P FROM Lib;\nA ::= P{INTEGER}", "IMPORTS A FROM M;\nU ::= A\nB ::= P{INTEGER}\nP{X} ::= SEQUENCE { a [JER: NAME AS gone] X }", "M"),
)  # fmt: skip


def told(*names: str):
    """The rows of `TOLD` with M and Lib under `names`: their modules by name, and the name of the one that is told."""
    under = dict(zip(("M", "Lib"), names, strict=True))
    for *bodies, one in TOLD:
        bodies = [re.sub(r"\b(?:M|Lib)\b", lambda found: under[found[0]], body) for body in bodies]
        yield tuple(zip(names, map(module, bodies, names), strict=True)), under[one]


#: Modules with instructions that are passed over: the text, and the line and the encoding reference of each.
PASSED_OVER = (
    (
        'T ::= [XER: NAME AS "x"]\nSEQUENCE { a\n[XER: ATTRIBUTE] INTEGER }',
        ((2, "XER"), (4, "XER")),
    ),
    (
        "T ::= INTEGER\nENCODING-CONTROL\nXER GLOBAL-DEFAULTS MODIFIED-ENCODINGS [NOT NAME] ALL",
        ((3, "XER"),),
    ),
    (
        'T ::= [NEXT: one { (two) } "]"] INTEGER\nENCODING-CONTROL NEXT any thing [but] (its) end',
        ((2, "NEXT"), (3, "NEXT")),
    ),
    (
        "M DEFINITIONS XER INSTRUCTIONS ::= BEGIN\nT ::= [LIST]\n[TAG: 5] INTEGER\nEND",
        ((2, "XER"),),
    ),
    ("T ::= [JER: ARRAY] SEQUENCE {}\nENCODING-CONTROL JER [ARRAY] ALL", ()),
    # in text that is kept until it is known what it is read as
    (
        "C ::= CLASS { &n INTEGER, &T } WITH SYNTAX { &n &T }\no C ::= { 1\n[XER: LIST] SEQUENCE OF NULL }\nT ::= o.&T",
        ((4, "XER"),),
    ),
    (
        "M DEFINITIONS XER INSTRUCTIONS ::= BEGIN T ::= INTEGER (CONSTRAINED BY {\n[LIST] SEQUENCE OF NULL}) END",
        ((2, "XER"),),
    ),
)


# --- the same with every instruction in a prefix of its own ---------------------------------------------------------

#: The categories of 9.7 by their keywords.
KEYWORDS = ("ARRAY", "BASE64", "NAME", "OBJECT", "TEXT", "UNWRAPPED")
_UNDER = (ast.Prefixed, ast.Tagged, ast.Constrained)


def _read(what: str):
    """The assignment, the last one that the text `what` writes, as the parser has it."""
    return parse_module(f"X DEFINITIONS ::= BEGIN\n{what}\nEND", "X").assignments[-1]


def _written(made: ast.TypeAssignment) -> str:
    return (
        print_module(ast.ModuleNode("X", assignments=[made]))
        .partition("::= BEGIN")[2]
        .partition("::=")[2][:-5]
    )


class Clauses:
    """Modules, and the final instructions of every type in them where it stands, by X.697 9.9 and 12 to 13 as they are
    written: nothing of how the front end goes about it. A type stands in a module and, in the body of a template, among
    dummies, each `bound` to a type and where that stands, or to None where the body is read for itself."""

    def __init__(self, texts):
        # What a name in capitals calls may be a class to the parser: `A ::= B`, and `&v B` in a class.
        self.modules = {name: parse_module(text, name) for name, text in texts}
        for module in self.modules.values():
            for k, one in enumerate(module.assignments):
                if isinstance(getattr(one, "alias", None), str):
                    module.assignments[k] = ast.TypeAssignment(one.name, ast.type_called(one.alias))
        for module in self.modules.values():
            for k, one in enumerate(module.assignments):
                if isinstance(one, ast.ClassAssignment):
                    module.assignments[k] = replace(one, fields=tuple(self._fields(module, one)))
                of = getattr(one, "object_class", "TYPE-IDENTIFIER")
                if isinstance(one, ast.ObjectSetAssignment) and of != "TYPE-IDENTIFIER":
                    # a value set, as the parser has it where `of` is a type that the module assigned before
                    if isinstance(self.denoted(module, of)[1], ast.TypeAssignment):
                        text = f"{of} ::= NULL\n{one.name} {of} ::= {_written(one)}"
                        module.assignments[k] = _read(text)

    def _fields(self, module, one: ast.ClassAssignment):
        for field in one.fields:
            of, _, name = (field.governor or "").rpartition(".")
            if name and isinstance(self.denoted(module, name, of or None)[1], ast.TypeAssignment):
                named = ast.type_called(field.governor)
                field = replace(field, kind="value", type=named, governor=None)
            yield field

    def denoted(self, module: ast.ModuleNode, name: str, of: str | None = None):
        """The assignment that the reference `name`, or `of.name`, in `module` denotes, and the module that has it."""
        own = [one for one in module.assignments if one.name == name and of is None]
        if own:
            return module, own[0]
        listed = [one.module for one in module.imports if name in one.symbols]
        for one in module.imports:  # nor does BCIR ask that it is listed
            if any(made.name == name for made in self.modules[one.module].assignments):
                listed.append(one.module)
        return self.denoted(self.modules[of or listed[0]], name)

    def text(self, module, value, bound) -> str:
        """The character string `value` (X.680 41.8 to 41.11)."""
        if isinstance(value, ast.StrValue):
            return value.value
        if isinstance(value, ast.ParameterizedRef):
            home, made = self.denoted(module, value.name, value.module)
            actuals = ((module, one, bound) for one in value.actuals)
            return self.text(home, made.body.value, dict(zip(made.params, actuals, strict=True)))
        if isinstance(value, ast.FieldValue):
            home, made = self.denoted(module, value.object)
            _, _, written = made.object.raw[:-1].partition(f"{value.fields[0]} ")
            return self.text(home, _read(f"n UTF8String ::= {written}").value, {})
        if isinstance(value, ast.RefValue):
            of, _, name = value.name.rpartition(".")
            if not of and name in bound:
                return self.text(*bound[name])
            home, made = self.denoted(module, name, of or None)
            return self.text(home, made.value, {})
        if all(isinstance(one, ast.IntValue) for one in value.items):
            cells = [one.value for one in value.items]
            by = 16 if len(cells) == 2 else 256
            return chr(functools.reduce(lambda before, cell: before * by + cell, cells))
        return "".join(self.text(module, one, bound) for one in value.items)

    def _assign(self, found: dict, module, instruction: ast.JerInstruction) -> None:
        """13.2 and 13.3: one after the other, the later in the place of the earlier."""
        changes = tuple(
            (of, new if isinstance(new, str) else ast.StrValue(self.text(module, new, {})))
            for of, new in instruction.changes
        )
        found[instruction.keyword] = (
            None if instruction.negated else replace(instruction, changes=changes)
        )

    def final(self, module, node, bound, assigned: bool = False) -> tuple[dict, bool]:
        """The final instructions of the type `node` by their keywords, None for one that is taken off, and whether it
        has those of a dummy beside, which is bound to nothing. `assigned` is of the Type of a TypeAssignment."""
        prefixes = []
        while isinstance(node, _UNDER):
            prefixes += [node.instruction] if isinstance(node, ast.Prefixed) else []
            node = node.inner
        found, more = self.initial(module, node, bound)
        own = _TARGETS[type(node)] if type(node) in _TARGETS else getattr(node, "name", "")
        self._targeted(found, module, {own} | ({"ALL"} if assigned else set()))
        for instruction in reversed(prefixes):
            self._assign(found, module, instruction)
        return found, more

    def _targeted(self, found: dict, module, targets: set) -> None:
        """13.1.3: what the control section gives one of `targets`, in its order."""
        for one in module.instructions:
            if targets & set(one.targets):
                self._assign(found, module, one.instruction)

    def initial(self, module, node, bound) -> tuple[dict, bool]:
        """13.1.1 and 13.1.2: what the type begins with, the final instructions of the one that it is by another name,
        which gives it no NAME (9.9). An actual parameter stands where its dummy does (X.683 9.7)."""
        if isinstance(node, ast.TypeRef) and node.module is None and node.name in bound:
            return self.final(*bound[node.name]) if bound[node.name] else ({}, True)
        denoted = self.other_name(module, node, bound)
        if denoted is None:
            return {}, False
        found, more = self.final(*denoted)
        # 12.4.3: a type of an import list has what this module gives it after all that its own does
        if isinstance(node, (ast.TypeRef, ast.ParameterizedRef)) and denoted[0] is not module:
            for one in module.imports:
                if node.name in one.symbols and node.module in (None, one.module):
                    self._targeted(found, module, {f"ALL IMPORTS FROM {one.module}"})
        return {keyword: made for keyword, made in found.items() if keyword != "NAME"}, more

    def other_name(self, module, node, bound):
        """The type that `node` is by another name, where that stands: what is assigned to a reference, the type of an
        alternative (X.680 30.4), of a field of a class (X.681 14.3) or in an object (15.6)."""
        if isinstance(node, (ast.TypeRef, ast.ParameterizedRef)):
            home, made = self.denoted(module, node.name, node.module)
            if isinstance(made, ast.TypeAssignment):
                return home, made.type, {}, not made.value_set
            actuals = ((module, _actual(one), bound) for one in node.actuals)
            return home, made.body.type, dict(zip(made.params, actuals, strict=True)), False
        if isinstance(node, ast.SelectionType):
            home, choice, inner = self.choice(module, node.type, bound)
            return (
                home,
                next(one.type for one in _named(choice.alternatives) if one.name == node.name),
                inner,
            )
        if isinstance(node, ast.OpenTypeNode):
            home, made = self.denoted(module, node.object_class)
            held = next(one.type for one in made.fields if one.name == node.field)
            return None if held is None else (home, held, {})
        if isinstance(node, ast.ObjectFieldRef):
            home, made = self.denoted(module, node.object)
            return home, _read(f"T ::= {_type_in(made.object.raw)[1]}").type, {}
        return None

    def choice(self, module, node, bound):
        """The CHOICE that `node` is, where that stands."""
        while not isinstance(node, ast.ChoiceType):
            if isinstance(node, _UNDER):
                node = node.inner
            elif isinstance(node, ast.TypeRef) and node.module is None and node.name in bound:
                module, node, bound = bound[node.name]
            else:
                module, node, bound, *_ = self.other_name(module, node, bound)
        return module, node, bound

    # what follows writes the modules anew

    def spelled_out(self) -> tuple[tuple[str, str], ...]:
        """The modules with no control section, and with a prefix of each type for each category: the instruction that it
        ends with, or NOT where it has none, so that it does not matter what it begins with."""
        made = []
        for name, module in self.modules.items():
            assignments = [self._assignment(module, one) for one in module.assignments]
            made.append(
                (name, print_module(replace(module, instructions=(), assignments=assignments)))
            )
        return tuple(made)

    def _assignment(self, module, node, bound=None):
        if isinstance(node, ast.ParameterizedAssignment):
            return replace(
                node, body=self._assignment(module, node.body, dict.fromkeys(node.params))
            )
        # a type before the ::= and its values behind it
        if isinstance(node, ast.TypeAssignment) and node.value_set:
            made = replace(node.type, inner=self._type(module, node.type.inner, {}))
            return replace(node, type=made)
        if isinstance(node, ast.TypeAssignment):
            return replace(node, type=self._type(module, node.type, bound or {}, bound is None))
        if isinstance(node, ast.ClassAssignment):
            fields = (
                one if one.type is None else replace(one, type=self._type(module, one.type, {}))
                for one in node.fields
            )
            return replace(node, fields=tuple(fields))
        if isinstance(node, ast.ObjectAssignment):
            return replace(node, object=self._object(module, node.object))
        if isinstance(node, ast.ObjectSetAssignment):
            parts = tuple(
                self._object(module, one)
                for one in getattr(node.spec.root, "parts", (node.spec.root,))
            )
            root = replace(node.spec.root, parts=parts) if len(parts) > 1 else parts[0]
            return replace(node, spec=replace(node.spec, root=root))
        return node

    def _object(self, module, node):
        if not isinstance(node, ast.BracedActual) or "&T " not in node.raw:
            return node
        before, written = _type_in(node.raw)
        made = self._type(module, _read(f"T ::= {written}").type, {})
        return ast.BracedActual(f"{before}{_written(ast.TypeAssignment('T', made))} }}")

    def _type(self, module, node, bound, assigned: bool = False):
        found, more = self.final(module, node, bound, assigned)
        node = self._within(module, node, bound)
        for keyword in KEYWORDS:
            if keyword in found or not (more or keyword == "NAME"):
                node = ast.Prefixed(found.get(keyword) or ast.JerInstruction(keyword, True), node)
        return node

    def _within(self, module, node, bound):
        """`node` without its prefixes, and the types in it with all of theirs."""
        if isinstance(node, ast.Prefixed):
            return self._within(module, node.inner, bound)
        if isinstance(node, ast.Constrained):
            constraints = tuple(
                replace(one, contained=self._type(module, one.contained, bound))
                if isinstance(one, ast.ContentsConstraintNode) and one.contained is not None
                else one
                for one in node.constraints
            )
            return replace(
                node, inner=self._within(module, node.inner, bound), constraints=constraints
            )
        if isinstance(node, ast.Tagged):
            return replace(node, inner=self._within(module, node.inner, bound))
        if isinstance(node, (ast.SequenceType, ast.SetType)):
            return replace(node, components=self._components(module, node.components, bound))
        if isinstance(node, ast.ChoiceType):
            return replace(node, alternatives=self._components(module, node.alternatives, bound))
        if isinstance(node, (ast.SequenceOfType, ast.SetOfType)):
            return replace(node, element=self._type(module, node.element, bound))
        if isinstance(node, ast.ParameterizedRef):
            return replace(
                node, actuals=tuple(self._type(module, _actual(one), bound) for one in node.actuals)
            )
        if isinstance(node, (ast.SelectionType, ast.ComponentsOf)):
            return replace(node, type=self._within(module, node.type, bound))
        return node

    def _components(self, module, items, bound) -> tuple:
        made = []
        for one in items:
            if isinstance(one, ast.ExtensionGroup):
                one = replace(one, components=self._components(module, one.components, bound))
            elif isinstance(one, ast.ComponentsOf):
                one = self._within(module, one, bound)
            elif isinstance(one, ast.ComponentNode):
                one = replace(one, type=self._type(module, one.type, bound))
            made.append(one)
        return tuple(made)


#: The targets that name a type by what it is written with (12.3.1); of a built-in type its name is that.
_TARGETS = {
    ast.ChoiceType: "CHOICE",
    ast.SequenceType: "SEQUENCE",
    ast.SetOfType: "SET OF",
    ast.TypeRef: "",
    ast.ParameterizedRef: "",
}


def _named(items):
    """The components of a list, those in version brackets among them."""
    for one in items:
        if isinstance(one, ast.ExtensionGroup):
            yield from _named(one.components)
        elif isinstance(one, ast.ComponentNode):
            yield one


def _actual(node):
    """An actual parameter that is a type, which is a name alone to the parser where it may be a class's."""
    return ast.type_called(node) if isinstance(node, str) else node


def _type_in(raw: str) -> tuple[str, str]:
    """The text of an object up to the setting of its field &T, the last one, and that."""
    before, field, written = raw[:-1].partition("&T ")
    return before + field, written


def plain(text: str) -> str:
    """The module `text` with no encoding instruction."""

    def without(node):
        if isinstance(node, ast.Prefixed):
            return without(node.inner)
        if isinstance(node, tuple):
            return tuple(map(without, node))
        if isinstance(node, ast.BracedActual) and "&T " in node.raw:
            before, written = _type_in(node.raw)
            return ast.BracedActual(f"{before}{_written(without(_read(f'T ::= {written}')))} }}")
        if type(node).__module__ != ast.__name__ or not is_dataclass(node):
            return node
        return replace(node, **{one.name: without(getattr(node, one.name)) for one in fields(node)})

    module = parse_module(text, "plain")
    return print_module(
        replace(module, instructions=(), assignments=[*map(without, module.assignments)])
    )


# --- modules at random ----------------------------------------------------------------------------------------------

_SUITS = {
    "SEQUENCE": ("ARRAY",),
    "OCTET STRING": ("BASE64",),
    "CONTAINING": (
        "BASE64",
    ),  # an OCTET STRING with a contents constraint, which has no other beside it (X.682 11.3)
    "SET OF": ("OBJECT",),
    "ENUMERATED": ("TEXT",),
    "CHOICE": ("UNWRAPPED",),
}
_CASES = ("CAPITALIZED", "UPPERCASED", "UPPERCAMELCASED", "LOWERCASED", "LOWERCAMELCASED")
_ITEMS = ("red", "dark-red", "aB", "x-y-z", "w")
_STRINGS = ('"xy"', '"x y"', '"a""b"', '""', '"\u00e9"', "{0, 0, 4, 16}")


class _Offer(NamedTuple):
    """What a module has for others: the names it takes in the notation, the last of which is its own."""

    sort: str
    names: tuple[str, ...]
    kind: str  # what the type is, or the one that it has
    parts: object = ()  # the alternatives of a CHOICE, the items of an enumeration, how many dummies a template has
    opened: bool = False  # whether an open type may be in it, which none in a field of a class is (X.681 14.2 a)


class _Drawing:
    """The text of three modules, of which the later ones take from the earlier: every way to write a type under
    instructions, and what a control section gives which types. `wild` ones are of every kind on every type, and the
    others mostly such as suit it, or there would be next to no type with a JSON text (X.697 14 to 19)."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.wild = rng.random() < 0.3
        self.count = 0
        self.made: dict[str, list[_Offer]] = {}
        #: Whether what is being written has an open type in it, and whether it may not have one (`_Offer.opened`).
        self.opened = self.closed = False

    def chance(self, share: float) -> bool:
        return self.rng.random() < share

    def new(self, begins: str) -> str:
        self.count += 1
        return f"{begins}{self.count}"

    def module(self, name: str) -> tuple[str, str]:
        self.here: list[_Offer] = []
        self.listed: dict[str, str] = {}
        self.dummies: tuple[str, ...] = ()
        imports = []
        for other, offers in self.made.items():
            taken = [one for one in offers if one.names[-1] not in self.listed and self.chance(0.6)]
            symbols = {}
            for one in taken:
                symbols |= {of: "" for of in one.names if of not in self.listed}
                symbols |= {one.names[0]: " {}"} if one.sort == "template" else {}
            if symbols:
                imports.append(f"{', '.join(map(''.join, symbols.items()))} FROM {other}")
                self.listed |= dict.fromkeys(symbols, other)
                self.here += taken
        self.prefix = "" if self.chance(0.4) else "JER: "
        assignments = [self.assignment() for _ in range(self.rng.randint(4, 7))]
        self.rng.shuffle(assignments)
        header = f"{'' if self.prefix else 'JER INSTRUCTIONS '}AUTOMATIC TAGS"
        lines = [f"IMPORTS {' '.join(imports)};"] if imports else []
        self.made[name] = self.here
        return name, module("\n".join([*lines, *assignments, *self.section()]), name, header)

    def assignment(self) -> str:
        sort = self.rng.choice(("type",) * 5 + ("template",) * 2 + ("string", "values", "class"))
        self.opened = False
        if sort == "string":
            name = self.new("s")
            text = f"{name} {self.rng.choice(('UTF8String', 'BMPString'))} ::= {self.string()}"
            self.here.append(_Offer(sort, (name,), ""))
        elif sort == "values":  # X.680 16.6
            name = self.new("V")
            text = f"{name} {self.under('OCTET STRING', 'OCTET STRING')} ::= {{'01'H | '0203'H}}"
            self.here.append(_Offer("type", (name,), "OCTET STRING"))
        elif sort == "class":
            of, one, objects = self.new("C"), self.new("o"), self.new("S")
            self.closed = True
            field, kind, parts = self.type(1)
            self.closed = False
            types = [self.type(1) for _ in range(2)]
            written = [f"{{&i {k}, &T {made[0]}}}" for k, made in enumerate(types)]
            text = f"{of} ::= CLASS {{ &i INTEGER UNIQUE, &T, &v {field} OPTIONAL }}\n{one} {of} ::= {written[0]}\n"
            text += f"{objects} {of} ::= {{{one} | {written[1]}{self.rng.choice(('', ', ...'))}}}"
            self.here += [
                _Offer("field", (of,), kind, parts),
                _Offer("object", (one,), *types[0][1:], self.opened),
            ]
            self.here.append(_Offer("set", (of, objects), ""))
        else:
            name = self.new("A")
            self.dummies = tuple(
                self.new("X") for _ in range(self.rng.randint(1, 2) if sort == "template" else 0)
            )
            written, kind, parts = self.type(3, assigned=True)
            text = (
                f"{name} {{{', '.join(self.dummies)}}} ::= {written}"
                if self.dummies
                else f"{name} ::= {written}"
            )
            self.here.append(_Offer(sort, (name,), kind, len(self.dummies) or parts, self.opened))
            self.dummies = ()
        return text

    def section(self) -> list[str]:
        """An encoding control section, or none."""
        kinds = [kind for kind in _SUITS if kind != "CONTAINING"] * 2
        given = [
            "ALL",
            *kinds,
            *(f"ALL IMPORTS FROM {other}" for other in sorted({*self.listed.values()})),
        ]
        items = []
        for _ in range(self.rng.choice((0, 1, 2, 3, 4))):
            targets = [self.rng.choice(given), *(["ALL"] if self.chance(0.15) else [])]
            items.append(f"[{self.instruction(targets[0])}] {', '.join(targets)}")
        return [f"ENCODING-CONTROL JER {' '.join(items)}"] if items else []

    def instruction(self, kind: str, items=_ITEMS) -> str:
        word = self.rng.choice((*_SUITS.get(kind, ()) * 3, "NAME", "NAME"))
        if self.wild or self.chance(0.05):
            word = self.rng.choice(KEYWORDS)
        if self.chance(0.25):
            return f"NOT {self.rng.choice((word, word, *KEYWORDS))}"
        if word == "NAME":
            return f"NAME AS {self.new_name()}"
        if word == "TEXT":
            changes = [
                f"{of} AS {self.new_name()}"
                for of in self.rng.sample(items, self.rng.randint(1, len(items)))
            ]
            changes += [f"ALL AS {self.rng.choice(_CASES)}"] if self.chance(0.4) else []
            return f"TEXT {', '.join(self.rng.sample(changes, len(changes)))}"
        return word

    def new_name(self) -> str:
        if self.chance(0.4):
            return self.rng.choice(_CASES)
        return "{4, 1}" if self.chance(0.1) else self.string()  # of an IA5String (X.680 41.8)

    def string(self) -> str:
        at_hand = [self.name(one) for one in self.here if one.sort == "string"]
        parts = [
            self.rng.choice(at_hand if at_hand and self.chance(0.5) else _STRINGS) for _ in range(2)
        ]
        return f"{{{', '.join(parts)}}}" if self.chance(0.2) else parts[0]

    def name(self, one: _Offer) -> str:
        """The name of a thing at hand, with that of the module it is taken from before it or without (X.680 14)."""
        name = one.names[-1]
        return f"{self.listed[name]}.{name}" if name in self.listed and self.chance(0.3) else name

    def under(self, text: str, kind: str, tagged: bool = False, items=_ITEMS) -> str:
        """`text`, a type of `kind`, under instructions, and under tags where a tag may stand."""
        for _ in range(self.rng.choice((0, 0, 0, 1, 1, 2, 3))):
            if tagged and self.chance(0.3):
                text = f"[{'' if self.prefix else 'TAG: '}{self.rng.randint(0, 9)}] {text}"
            else:
                text = f"[{self.prefix}{self.instruction(kind, items)}] {text}"
        return text

    def type(
        self, depth: int, assigned: bool = False, tagged: bool = True
    ) -> tuple[str, str, object]:
        """A type with what is before it and behind it, its kind and its parts (`_Offer`): one that every dummy of a
        template is in where it is `assigned` to that."""
        written, kind, parts = self.plain(depth, assigned)
        if kind == "OCTET STRING" and self.chance(0.2):
            written += " (SIZE (0..2))"
        items = parts if kind == "ENUMERATED" else _ITEMS
        return self.under(written, kind, tagged, items or _ITEMS), kind, parts

    def plain(self, depth: int, assigned: bool) -> tuple[str, str, object]:
        named = self.by_name(depth) if not assigned and self.chance(0.45) else None
        if named:
            return named
        if depth and (assigned or self.chance(0.6)):
            return self.built(depth, self.dummies if assigned else ())
        if self.chance(0.35):
            items = self.rng.sample(_ITEMS, self.rng.randint(1, 4))
            more = ", ..." if self.chance(0.2) else ""
            return f"ENUMERATED {{ {', '.join(items)}{more} }}", "ENUMERATED", tuple(items)
        if self.chance(0.6):
            return "OCTET STRING", "OCTET STRING", ()
        return self.rng.choice(("INTEGER", "BOOLEAN", "UTF8String", "NULL")), "", ()

    def by_name(self, depth: int):
        """A type that something at hand names: a dummy, a reference, an instance, a selection, a field of a class or
        what an object has."""
        if self.dummies and self.chance(0.4):
            return self.rng.choice(self.dummies), "", ()
        named = [one for one in self.here if one.sort not in ("string", "set")]
        named = [one for one in named if not (self.closed and one.opened)]
        if not named:
            return None
        one = self.rng.choice(named)
        self.opened |= one.opened
        if one.sort == "template":
            actuals = ", ".join(self.type(max(depth - 1, 0))[0] for _ in range(one.parts))
            return f"{self.name(one)} {{{actuals}}}", one.kind, ()
        if one.sort in ("object", "field"):
            return f"{one.names[0]}.&{'T' if one.sort == 'object' else 'v'}", one.kind, one.parts
        if one.kind == "CHOICE" and self.chance(0.5):
            return f"{self.rng.choice(one.parts)} < {self.name(one)}", "", ()
        return self.name(one), one.kind, one.parts

    def built(self, depth: int, dummies) -> tuple[str, str, object]:
        """A type that is made of others, each of `dummies` among them."""
        r = self.rng
        kind = r.choice(
            ("SEQUENCE", "SEQUENCE", "SET", "CHOICE", "SET OF", "SEQUENCE OF", "CONTAINING")
        )
        if dummies and kind in ("SET OF", "SEQUENCE OF", "CONTAINING"):
            kind = "SEQUENCE"
        if kind == "SET OF" and self.chance(0.6):  # which an OBJECT suits (17.2)
            value = self.type(depth - 1, tagged=False)[0]
            return (
                f"SET OF SEQUENCE {{ {self.new('k')} UTF8String, {self.new('v')} {value} }}",
                kind,
                (),
            )
        if kind in ("SET OF", "SEQUENCE OF"):
            return f"{kind} {self.type(depth - 1)[0]}", kind, ()
        if kind == "CONTAINING":
            return f"OCTET STRING (CONTAINING {self.type(depth - 1)[0]})", kind, ()
        parts = [(self.new(r.choice("ab") + "-c"), self.under(dummy, "")) for dummy in dummies]
        parts += [
            (self.new("d"), self.type(depth - 1, tagged=False)[0]) for _ in range(r.randint(1, 3))
        ]
        r.shuffle(parts)
        items = []
        for name, written in parts:
            items.append(
                f"{name} {written}{' OPTIONAL' if kind != 'CHOICE' and self.chance(0.3) else ''}"
            )
        sets = [one.names for one in self.here if one.sort == "set"]
        # a component that a table tells the type of
        if kind != "CHOICE" and sets and not self.closed and self.chance(0.5):
            self.opened = True
            (of, objects), told = r.choice(sets), self.new("i")
            items.append(f"{told} {of}.&i ({{{objects}}})")
            items.append(
                f"{self.new('t')} {self.under(f'{of}.&T ({{{objects}}}{{@.{told}}})', '')}"
            )
            items = [*items[-2:], *items[:-2]] if self.chance(0.5) else items
        if self.chance(0.25) and not sets:
            at = r.randrange(kind == "CHOICE", len(items) + 1)  # which has a root (29.1)
            brackets = self.chance(0.5) and items[at:]
            items[at:] = ["...", *([f"[[ {', '.join(items[at:])} ]]"] if brackets else items[at:])]
        like = [one for one in self.here if one.sort == "type" and one.kind == kind]
        like = [one for one in like if not (self.closed and one.opened)]
        if kind != "CHOICE" and like and self.chance(0.3):
            like = r.choice(like)
            self.opened |= like.opened
            items.insert(0, f"COMPONENTS OF {self.name(like)}")
        return f"{kind} {{ {', '.join(items)} }}", kind, tuple(name for name, _ in parts)


def drawn(rng: random.Random) -> tuple[tuple[str, str], ...]:
    """Modules, the first of which takes from the others, and those from one another."""
    drawing = _Drawing(rng)
    return tuple(drawing.module(name) for name in ("Two", "Lib", "M"))[::-1]


def sets(count: int):
    """Every set of modules here, and `count` made at random: as they are, with every final instruction in a prefix and
    with none at all. Of each what it is, and its modules by name: what another front end is held to this one by."""
    for row in (*SAID, *TOGETHER):
        yield row.clause, row.texts
    for clause, body, _ in (*REFUSED, *HELD):
        yield clause, _alone(body)
    for body, _ in PASSED_OVER:
        yield "passed over", _alone(body)
    for names in (("M", "Lib"), ("M", "Alib")):
        for texts, _ in told(*names):
            yield "told", texts
    for seed in range(count):
        texts = drawn(random.Random(seed))
        yield f"drawn {seed}", texts
        yield f"drawn {seed}, spelled out", Clauses(texts).spelled_out()
        yield f"drawn {seed}, plain", tuple((name, plain(text)) for name, text in texts)


def _alone(body: str) -> tuple[tuple[str, str]]:
    text = module(body)
    return ((text.split()[0], text),)
