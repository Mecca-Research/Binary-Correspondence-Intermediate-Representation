"""X.680 (02/2021) as the front end reads it: what each rule permits and refuses, and what the legal forms mean.

`asn1_x680_rules` states the rules by clause, each as a module and its verdict; the C++ twin is held to the same
modules (`test_cpp_asn1_front`, `test_cpp_asn1_lower`). A verdict says nothing of what a legal module means, so the
rest of this file does: the octets the tags of a definition give, the values its value notation denotes, the names XER
writes for a list's items, and what a constraint keeps of the subtypes it names. The octets are worked by hand from
X.690, or are the standard's own examples.
"""

from __future__ import annotations

import itertools
from decimal import Decimal

from bcir.asn1 import per
from bcir.asn1.admit import admits
from bcir.asn1.codec import NULL
from bcir.asn1.tlv import encode_tlv
from bcir.asn1.xer import XerTypeNames, decode_xer, encode_xer
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_x680_rules as x680

A, I = "AUTOMATIC TAGS", "IMPLICIT TAGS"


def _module(body: str, tags: str = A):
    return compile_module(x680.module(body, tags), "x680").module


def _verdict(text: str) -> str | None:
    """The refusal of the module `text`, by a named error, or None where it compiles."""
    try:
        compile_module(text, "x680")
    except (Asn1SyntaxError, Asn1SemanticError) as refusal:
        return str(refusal)
    return None


def _refused(body: str, tags: str = A) -> str:
    refusal = _verdict(x680.module(body, tags))
    assert refusal is not None, f"compiled: {body}"
    return refusal


def _value(governor: str, value: str, beside: str = ""):
    """The value `value` denotes where a component of the type `governor` has it as its DEFAULT."""
    return (
        _module(f"{beside}\nT ::= SEQUENCE {{ x {governor} DEFAULT {value} }}")
        .types["T"]
        .components[0]
        .default
    )


def test_each_rule_of_the_notation_gives_its_verdict():
    clauses = set()
    for clause, text, words in x680.rules():
        refusal = _verdict(text)
        assert (refusal is None) == (words is None), (clause, text, refusal)
        assert words is None or words in refusal, (clause, text, refusal)
        clauses.add(clause)
    assert len(clauses) >= 90, len(clauses)  # the tables, not an empty one


def test_a_module_of_each_rule_prints_as_it_rereads():
    read = 0
    for clause, text, _words in x680.rules():
        try:
            module = parse_module(text, "x680")
        except Asn1SyntaxError:
            continue
        read += 1
        printed = print_module(module)
        assert parse_module(printed, "x680") == module, (clause, printed)
    assert read >= 130, read


#: X.680 12.38's names.
def test_no_order_of_the_assignments_makes_a_module_legal_or_not():
    asked = 0
    for clause, text, said, wanted in lf.in_other_orders(x680.rules(), seed=680):
        assert said == wanted, (clause, text)
        asked += 1
    assert asked >= 240, asked


def test_components_and_alternatives_are_those_of_any_type_that_has_them():
    """25.5, 27.2, 30.1: what is included or selected is what the type referred to writes, whichever kind of reference it
    is and whatever is read first."""
    for clause, body, plain in x680.WRITTEN:
        want = lf.meaning(_module(plain).types["T"])
        for lines in itertools.permutations(body.split("\n")):
            assert lf.meaning(_module("\n".join(lines)).types["T"]) == want, (clause, lines)
    assert len(x680.WRITTEN) >= 14


_RESERVED = """
ABSENT ENCODED INTERSECTION SEQUENCE ABSTRACT-SYNTAX ENCODING-CONTROL ISO646String SET ALL END MAX SETTINGS APPLICATION
ENUMERATED MIN SIZE AUTOMATIC EXCEPT MINUS-INFINITY STRING BEGIN EXPLICIT NOT-A-NUMBER SYNTAX BIT EXPORTS NULL T61String
BMPString EXTENSIBILITY NumericString TAGS BOOLEAN EXTERNAL OBJECT TeletexString BY FALSE ObjectDescriptor TIME CHARACTER
FROM OCTET TIME-OF-DAY CHOICE GeneralizedTime OF TRUE CLASS GeneralString OID-IRI TYPE-IDENTIFIER COMPONENT GraphicString
OPTIONAL UNION COMPONENTS IA5String PATTERN UNIQUE CONSTRAINED IDENTIFIER PDV UNIVERSAL CONTAINING IMPLICIT PLUS-INFINITY
UniversalString DATE IMPLIED PRESENT UTCTime DATE-TIME IMPORTS PrintableString UTF8String DEFAULT INCLUDES PRIVATE
VideotexString DEFINITIONS INSTANCE REAL VisibleString DURATION INSTRUCTIONS RELATIVE-OID WITH EMBEDDED INTEGER
RELATIVE-OID-IRI
""".split()


def test_a_reserved_word_names_nothing():
    """12.38: none of its words is a type reference, and none names a module."""
    assert len(_RESERVED) == 91, len(_RESERVED)
    for word in _RESERVED:
        assert _verdict(x680.module(f"{word} ::= INTEGER")) is not None, word
        assert _verdict(f"{word} DEFINITIONS ::= BEGIN T ::= INTEGER END") is not None, word


#: What the tags of a definition put on the wire: the module's tag default, its body, a value of T and its DER.
_OCTETS = (
    # 25.10: automatic tagging counts the root's components, the ones after the second marker too, then the additions
    (A, "T ::= SEQUENCE { a INTEGER, ..., k INTEGER, ..., b INTEGER }",
     {"a": 1, "k": 2, "b": 3}, "3009 800101 820102 810103"),
    (A, "T ::= SEQUENCE { a INTEGER, ..., [[ k INTEGER, m INTEGER ]], n INTEGER, ..., b INTEGER, c INTEGER }",
     {"a": 1, "k": 2, "m": 3, "n": 4, "b": 5, "c": 6}, "3012 800101 830102 840103 850104 810105 820106"),
    (A, "T ::= SEQUENCE { a INTEGER, ..., k INTEGER, n INTEGER }",
     {"a": 1, "k": 2, "n": 3}, "3009 800101 810102 820103"),
    # and DER writes a SET's components by tag (X.690 10.3), so b, the root's second, stands before the addition
    (A, "T ::= SET { a INTEGER, ..., k INTEGER, ..., b INTEGER }",
     {"a": 1, "k": 2, "b": 3}, "3109 800101 810103 820102"),
    # 25.9, 29.4: a root with a tag of its own is left as it is written, and so are the additions to it
    (A, "T ::= SEQUENCE { a [7] INTEGER, ..., [[ b BOOLEAN ]] }", {"a": 1, "b": True}, "3006 870101 0101ff"),
    (A, "T ::= CHOICE { a [7] INTEGER, ..., [[ b BOOLEAN ]] }", ("b", True), "0101ff"),
    # 25.4: the choice is made before COMPONENTS OF is replaced, and what it brings in takes a number only where the
    # list itself has no tag, in place of the tag it had
    (A, "U ::= SEQUENCE { a INTEGER, b BOOLEAN }\nT ::= SEQUENCE { x [5] INTEGER, COMPONENTS OF U }",
     {"x": 9, "a": 5, "b": True}, "3009 850109 020105 0101ff"),
    (A, "U ::= SEQUENCE { x [7] INTEGER, y [8] EXPLICIT BOOLEAN }\nT ::= SEQUENCE { a INTEGER, COMPONENTS OF U }",
     {"a": 5, "x": 6, "y": True}, "300b 800105 810106 a203 0101ff"),
    # 31.2.7 c: a tag on a dummy reference is explicit whatever the default, for the actual may have no tag to replace
    (I, "P {X} ::= SEQUENCE { a [0] X }\nT ::= P {INTEGER}", {"a": 5}, "3005 a003 020105"),
    (A, "P {X} ::= SEQUENCE { a X, b INTEGER }\nT ::= P {INTEGER}", {"a": 5, "b": 6}, "3008 a003 020105 810106"),
    (I, "P {X} ::= [5] X\nT ::= P {INTEGER}", 5, "a503 020105"),
    (I, "P {X} ::= SEQUENCE { a [0] SEQUENCE OF X, c CHOICE { t [1] X } }\nT ::= P {INTEGER}",
     {"a": [5], "c": ("t", 6)}, "300a a003 020105 a103 020106"),
    # 19.1, 22.1, 31.2.1: a number may be a value reference
    (I, "n INTEGER ::= 5\nT ::= SEQUENCE { a [n] INTEGER { one(n) } }", {"a": 5}, "3003 850105"),
)  # fmt: skip


def test_the_tags_of_a_definition():
    for tags, body, value, octets in _OCTETS:
        kind = _module(body, tags).types["T"]
        assert encode_tlv(kind.encode(value)).hex() == octets.replace(" ", ""), (body, octets)


def test_extensibility_implied_is_the_marker_written_out():
    """13.4: a marker at the end of every SEQUENCE, SET, CHOICE and ENUMERATED of the module's text that has none, at any
    depth -- and of none that is imported or that has one."""
    implied = x680.module(
        "M DEFINITIONS AUTOMATIC TAGS EXTENSIBILITY IMPLIED ::= BEGIN\n"
        "T ::= SEQUENCE { a SET { b CHOICE { c ENUMERATED { d } } }, e SEQUENCE OF SEQUENCE { f NULL } OPTIONAL }\n"
        "U ::= SEQUENCE { a INTEGER (0..7), ..., b NULL }\nEND"
    )
    written = x680.module(
        "T ::= SEQUENCE { a SET { b CHOICE { c ENUMERATED { d, ... }, ... }, ... }, "
        "e SEQUENCE OF SEQUENCE { f NULL, ... } OPTIONAL, ... }\nU ::= SEQUENCE { a INTEGER (0..7), ..., b NULL }"
    )
    one, other = (
        compile_module(implied, "i").module.types,
        compile_module(written, "w").module.types,
    )
    values = {"T": {"a": {"b": ("c", 0)}, "e": [{"f": NULL}]}, "U": {"a": 5}}
    for name, value in values.items():
        assert repr(one[name]) == repr(other[name]), name
        assert per.encode_per(one[name], value) == per.encode_per(other[name], value), name
    plain = _module(implied.replace(" EXTENSIBILITY IMPLIED", "")).types
    assert per.encode_per(plain["T"], values["T"]) != per.encode_per(
        one["T"], values["T"]
    )  # the marker is a bit


def test_an_enumeration_numbers_what_its_notation_leaves():
    """20.3 to 20.6, the examples given there and four beside them."""
    rows = (
        ("{ a, b, ..., c }", {"a": 0, "b": 1, "c": 2}),
        ("{ a, b, c(0), ..., d }", {"a": 1, "b": 2, "c": 0, "d": 3}),
        ("{ a, b, ..., c(3), d }", {"a": 0, "b": 1, "c": 3, "d": 4}),
        ("{ a, z(25), ..., d }", {"a": 0, "z": 25, "d": 1}),
        ("{ a(1), b, c }", {"a": 1, "b": 0, "c": 2}),
        ("{ a, b(3), c, ..., d, e(9), f }", {"a": 0, "b": 3, "c": 1, "d": 2, "e": 9, "f": 10}),
        (
            "{ a(5), b(1), c, d, ..., e, f(9), g }",
            {"a": 5, "b": 1, "c": 0, "d": 2, "e": 3, "f": 9, "g": 10},
        ),
        ("{ a, b(3), ..., c(1) }", {"a": 0, "b": 3, "c": 1}),
    )
    for body, numbers in rows:
        for name, number in numbers.items():
            assert _value(f"ENUMERATED {body}", name) == number, (body, name)


def test_an_object_identifier_value_is_its_arcs():
    """32.3 to 32.8 and 33.3: numbers, names, names with numbers, values among them; X.690 8.19.5 and 8.20.5's
    octets."""
    beside = (
        "n INTEGER ::= 5\nbase OBJECT IDENTIFIER ::= { 1 2 }\nrel RELATIVE-OID ::= { 5 6 }\n"
        "arc OBJECT IDENTIFIER ::= { base rel }"
    )
    rows = (
        ("OBJECT IDENTIFIER", "{ iso standard 8571 application-context (1) }", (1, 0, 8571, 1)),
        ("OBJECT IDENTIFIER", "{ joint-iso-itu-t 999 3 }", (2, 999, 3)),
        ("OBJECT IDENTIFIER", "{ itu-t recommendation q 1 }", (0, 0, 17, 1)),
        ("OBJECT IDENTIFIER", "{ iso member-body us(840) 113549 }", (1, 2, 840, 113549)),
        ("OBJECT IDENTIFIER", "{ base 3 n x(n) rel }", (1, 2, 3, 5, 5, 5, 6)),
        ("OBJECT IDENTIFIER", "{ arc 7 }", (1, 2, 5, 6, 7)),
        ("RELATIVE-OID", "{ firstgroup(4) room(3) n }", (4, 3, 5)),
        ("RELATIVE-OID", "{ rel 7 rel }", (5, 6, 7, 5, 6)),
    )
    for governor, text, arcs in rows:
        assert tuple(_value(governor, text, beside)) == arcs, text
    kinds = _module("O ::= OBJECT IDENTIFIER\nR ::= RELATIVE-OID").types
    oid, rel = _value("OBJECT IDENTIFIER", "{ 2 999 3 }"), _value("RELATIVE-OID", "{ 8571 3 2 }")
    assert encode_tlv(kinds["O"].encode(oid)).hex() == "0603883703"
    assert encode_tlv(kinds["R"].encode(rel)).hex() == "0d04c27b0302"
    for text, words in (
        ("{ iso nonsense 1 }", "'nonsense'"),
        ("{ base arc 7 }", "arc"),  # an OBJECT IDENTIFIER stands first or not at all (32.3)
        ("{ rel 7 }", "rel"),  # and a RELATIVE-OID never does
    ):
        assert words in _refused(f"{beside}\nv OBJECT IDENTIFIER ::= {text}"), text


#: 17.7: values no type of theirs has, whatever they look like.
_NO_VALUES = (
    ("DATE", '"2010-01-32"'),
    ("DATE", '"2023-02-29"'),
    ("TIME-OF-DAY", '"24:00:01"'),
    ("DATE-TIME", '"2020-12-32T00:00:00"'),
    ("DURATION", '"P1X"'),
    ("OID-IRI", '"ISO"'),
    ("RELATIVE-OID-IRI", '"/a"'),
    ("UTCTime", '"859906210627Z"'),
    ("GeneralizedTime", '"20261302030405Z"'),
    ("BOOLEAN", "5"),
    ("INTEGER", '"abc"'),
    ("INTEGER", "TRUE"),
    ("IA5String", '"\u00e9"'),
    ("IA5String", "5"),
    ("NumericString", '"a"'),
    ("NULL", "5"),
    ("ENUMERATED { a }", "5"),
    ("ENUMERATED { a }", "b"),
    ("OCTET STRING", "5"),
    ("SEQUENCE { a INTEGER }", "5"),
    ("CHOICE { a INTEGER }", "b : 5"),
    ("CHOICE { a INTEGER }", "a : TRUE"),
)


def test_a_value_belongs_to_the_type_that_governs_it():
    """A value assignment, a DEFAULT and a constraint's single value are each a value of a type, and each is held to it
    where it is written, used or not."""
    for governor, text in _NO_VALUES:
        for body in (
            f"v {_named(governor)} ::= {text}",
            f"T ::= SEQUENCE {{ x {governor} DEFAULT {text} }}",
            f"T ::= {governor} ({text})",
        ):
            if governor.startswith("CHOICE") and body.endswith(")"):
                continue  # an `identifier : value` in a constraint is outside the model, and kept as written
            _refused(_BESIDE_NAMED.get(governor, "") + body)
    rows = (
        ("REAL", "1.50", Decimal("1.5")),
        ("REAL", "{ mantissa 3, base 2, exponent -1 }", 1.5),
        ("REAL", "{ mantissa 15, base 10, exponent -1 }", Decimal("1.5")),
        ("DATE", '"2024-02-29"', "2024-02-29"),
        ("OCTET STRING", "'101'B", b"\xa0"),  # 23.6: filled out with zero bits
        ("OCTET STRING", "'ABC'H", b"\xab\xc0"),  # 23.8: with a zero digit
        ("IA5String", '{ "a", { 0, 13 }, "b" }', "a\rb"),
        ("UTF8String", "{ 0, 1, 246, 11 }", "\U0001f60b"),
        ("INTEGER { a(1) }", "a", 1),
    )
    for governor, text, value in rows:
        got = _value(governor, text)
        assert got == value and type(got) is type(value), (governor, text, got)


#: A governor of a value assignment is a type's name where the type is spelled with braces.
_BESIDE_NAMED = {g: f"Gov ::= {g}\n" for g, _ in _NO_VALUES if "{" in g}


def _named(governor: str) -> str:
    return "Gov" if governor in _BESIDE_NAMED else governor


def test_xer_names_a_lists_items_as_the_type_notation_does():
    """26.4 to 26.10 (and 28 for a SET OF): the identifier where the type gives one, else the type reference that the
    element's type is, whatever tags are before it, else the built-in type's name, which a reference under a constraint
    has too (26.10.2); and an element whose own value is an element -- a CHOICE, a BOOLEAN, an ENUMERATED, a NULL -- is
    written without an item around it."""
    rows = (
        ("T ::= SEQUENCE OF n INTEGER", [1, 2], "<n>1</n><n>2</n>"),
        ("T ::= SET OF n INTEGER", [1, 2], "<n>1</n><n>2</n>"),
        ("T ::= SEQUENCE OF INTEGER", [1], "<INTEGER>1</INTEGER>"),
        ("Foo ::= INTEGER\nT ::= SEQUENCE OF Foo", [1], "<Foo>1</Foo>"),
        ("Foo ::= INTEGER\nBar ::= Foo\nT ::= SEQUENCE OF Bar", [1], "<Bar>1</Bar>"),
        ("Foo ::= INTEGER\nT ::= SEQUENCE OF Foo (1..5)", [1], "<INTEGER>1</INTEGER>"),
        ("Foo ::= INTEGER\nT ::= SEQUENCE OF [0] Foo", [1], "<Foo>1</Foo>"),
        (
            "Foo ::= SEQUENCE { a INTEGER }\nBar ::= [5] Foo\nT ::= SEQUENCE OF Bar",
            [{"a": 1}],
            "<Bar><a>1</a></Bar>",
        ),
        (
            "T ::= SEQUENCE OF SEQUENCE OF INTEGER",
            [[1]],
            "<SEQUENCE_OF><INTEGER>1</INTEGER></SEQUENCE_OF>",
        ),
        ("T ::= SEQUENCE OF NULL", [NULL, NULL], "<NULL/><NULL/>"),
        ("Foo ::= NULL\nT ::= SEQUENCE OF n Foo", [NULL], "<Foo/>"),
        ("T ::= SEQUENCE OF n BOOLEAN", [True, False], "<true/><false/>"),
        ("T ::= SEQUENCE OF n ENUMERATED { a, b }", [0, 1], "<a/><b/>"),
        (
            "T ::= SEQUENCE OF n CHOICE { a INTEGER, b NULL }",
            [("a", 5), ("b", NULL)],
            "<a>5</a><b/>",
        ),
    )
    for body, value, items in rows:
        module = _module(body)
        text = encode_xer(module.types["T"], value, names=XerTypeNames(module), name="T")
        assert text.decode() == f"<T>{items}</T>", (body, text)
        assert decode_xer(text, module.types["T"], names=XerTypeNames(module), name="T") == value, (
            body
        )


def test_what_a_permitted_alphabet_and_a_contained_subtype_keep():
    """51.3 and 51.7.3: a contained subtype gives the values it shares with the parent, however wide it is, while a
    character a constraint itself writes is one the parent has."""
    hexes = 'Hex ::= IA5String (FROM ("0".."9" | "A".."F"))\n'
    wide = 'Utf ::= UTF8String ("\u00e9" | "a")\n'
    rows = (
        (hexes + "T ::= NumericString (FROM (Hex))", "019", "A"),
        (hexes + "T ::= NumericString (Hex)", "019", " "),
        (wide + "T ::= IA5String (Utf)", "a", "b"),
        (wide + "T ::= IA5String (FROM (Utf))", "aa", "b"),
        (wide + 'T ::= IA5String (INCLUDES Utf | "b")', "b", "c"),
        ('T ::= PrintableString (FROM ("0".."z"))', "aZ9", "a'"),
        ('T ::= NumericString (FROM (ALL EXCEPT "5"))', "14", "5"),
        ("T ::= IA5String (FROM (SIZE (2)))", "ab", None),
    )
    for body, inside, outside in rows:
        kind = _module(body).types["T"]
        assert admits(kind, inside), (body, inside)
        assert per.decode_per(per.encode_per(kind, inside), kind) == inside, (body, inside)
        assert outside is None or not admits(kind, outside), (body, outside)
    # what a FROM takes from a contained type is written as what one holds (51.7.3), and tells PER's width
    kind = _module('Ab ::= IA5String (FROM ("ab"))\nT ::= IA5String (FROM (Ab))').types["T"]
    assert str(kind.constraint) == '(FROM ("ab"))', kind.constraint
    assert per.encode_per(kind, "abababab").hex() == "0855", kind.constraint
    # and of the sizes that one gives, those from zero up (51.5.3): 0 to 2 here, in two bits
    kind = _module("N ::= INTEGER (-1..2)\nT ::= OCTET STRING (SIZE (N))").types["T"]
    assert per.encode_per(kind, b"\xab").hex() == "6ac0", kind.constraint


#: X.683's templates, one for each kind of dummy, and a class with an object of it.
_TEMPLATES = """Ch ::= CHOICE { a INTEGER, b BOOLEAN }
CLS ::= CLASS { &id INTEGER UNIQUE, &Type } WITH SYNTAX { ID &id TYPE &Type }
ob CLS ::= { ID 7 TYPE INTEGER }
v INTEGER ::= 9
PT {X} ::= SEQUENCE { x X }
PV {INTEGER : n} ::= SEQUENCE { x INTEGER DEFAULT n }
PC {Ch : n} ::= SEQUENCE { x Ch DEFAULT n }
PR {REAL : n} ::= SEQUENCE { x REAL DEFAULT n }
PO {OCTET STRING : n} ::= SEQUENCE { x OCTET STRING DEFAULT n }
"""

#: An instance, and its component's type (for PT) or DEFAULT, or the words of its refusal.
_INSTANCES = (
    ("PT { INTEGER }", "INTEGER"),
    # the type: a value of it is written so too, and this dummy takes no value
    ("PT { NULL }", "NULL"),
    ("PT { a < Ch }", "INTEGER"),
    ("PT { b < Ch }", "BOOLEAN"),
    ("PT { 5 }", ValueError("the actual for X must be a type")),
    ("PT { a : 5 }", ValueError("the actual for X must be a type")),
    ("PT { ob.&id }", ValueError("the actual for X must be a type")),
    ("PV { 5 }", 5),
    ("PV { v }", 9),
    ("PV { ob.&id }", 7),
    ("PV { INTEGER }", ValueError("the actual for n must be a value")),
    ("PV { a < Ch }", ValueError("the actual for n must be a value")),
    ("PV { NULL }", ValueError("NULL is not a value of INTEGER")),
    ("PV { a : 5 }", ValueError("is a CHOICE value, not a INTEGER")),
    ("PV { INTEGER : 5 }", ValueError("is a value of an open type, not of INTEGER")),
    ("PC { a : 5 }", ("a", 5)),
    ("PC { b : TRUE }", ("b", True)),
    ("PC { c : 5 }", ValueError("'c' is not an alternative of Ch")),
    ("PC { 5 }", ValueError("an INTEGER value is not a value of Ch")),
    ("PR { PLUS-INFINITY }", float("inf")),
    ("PR { MINUS-INFINITY }", float("-inf")),
    ("PR { 1.5 }", Decimal("1.5")),
    ("PR { { mantissa 1, base 2, exponent 3 } }", 8.0),
    ("PO { '00'H }", b"\0"),
    (
        "PO { { 1 } }",
        ValueError("a braced value needs a SEQUENCE OF / SET OF or OBJECT IDENTIFIER type"),
    ),
)


def test_an_actual_parameter_is_what_its_dummy_takes():
    """X.683 9.5 and 9.6: an actual is written before anything says whether a type or a value is wanted, so each form
    is read as what it is and settled by the dummy it meets."""
    for instance, want in _INSTANCES:
        body = f"{_TEMPLATES}T ::= {instance}"
        if isinstance(want, ValueError):
            assert str(want) in _refused(body), (instance, _refused(body))
            continue
        component = _module(body).types["T"].components[0]
        got = component.type.name if instance.startswith("PT") else component.default
        assert got == want, (instance, got)


def test_a_value_of_an_open_type_names_its_type():
    """X.681 14.6: `Type : Value`, the type a selection type or a braced one too."""
    text = """Ch ::= CHOICE { a INTEGER, b BOOLEAN }
CLS ::= CLASS { &Type }
T ::= SEQUENCE { x CLS.&Type }
v T ::= { x a < Ch : 5 }
w T ::= { x SEQUENCE { a INTEGER } : { a 5 } }
"""
    _module(text)
    assert "is not a value of BOOLEAN" in _refused(text + "y T ::= { x b < Ch : 5 }")
    assert "an INTEGER value is not a value of CLS&Type" in _refused(text + "y T ::= { x 5 }")
