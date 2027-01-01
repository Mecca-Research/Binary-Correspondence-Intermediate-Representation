"""IF-2: the front-end refusals IF-1's census found, closed (`docs/BCIR_INTERFACE_PHASE_ROADMAP.md`).

Each construct is held the way the roadmap asks: **its expansion equals the hand-expanded
module** -- the same type inventory and the same DER octets for the same value -- and each
refusal it keeps is a named one (*RED*). The constructs:

* X.681's useful classes `TYPE-IDENTIFIER` and `ABSTRACT-SYNTAX` (Annex A, B), class aliases
  (`CONTENT-TYPE ::= TYPE-IDENTIFIER`, of an imported class too) and `INSTANCE OF` (Annex C);
* every X.681 FieldSpec kind -- object and object set fields, value set fields -- and the
  DefinedSyntax optional groups (10.5) objects are written in, nested ones included;
* value notation: SEQUENCE and SET values, CHOICE values, open-type values `Type : value`,
  values from objects `obj.&field[.&field]`, BIT STRING named-bit values, an INTEGER's own
  named numbers in its constraint, an object identifier component that is a defined value;
* `COMPONENTS OF` (X.680 25.4, with the extension rules -- *RED:* an addition never comes
  along), selection types (X.680 30), `IMPORTS ... FROM M definedValue`,
  `WITH SUCCESSORS` / `WITH DESCENDANTS`, and a 1988 module's restatement of a universal type;
* modules that import one another (`lower_modules`), re-exported types, templates and object
  sets, and a dummy that governs another dummy (X.683 8.3).
"""

from __future__ import annotations

from bcir.asn1.codec import Oid
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import (
    Asn1SemanticError,
    Asn1SyntaxError,
    compile_module,
    parse_module,
    print_module,
)
from bcir.frontends.asn1.corpus import _shape, type_inventory
from bcir.frontends.asn1.lower import lower_modules
from bcir.frontends.asn1.parser import predefined_classes


def _module(body: str, tags: str = "EXPLICIT", name: str = "M"):
    return compile_module(f"{name} DEFINITIONS {tags} TAGS ::= BEGIN\n{body}\nEND\n", name)


def _same_shape(lowered, a: str, b: str) -> bool:
    return _shape(lowered.module.types[a]) == _shape(lowered.module.types[b]).replace(b, a)


def _refused(fn, *needles, kind=(Asn1SemanticError, Asn1SyntaxError)):
    try:
        fn()
    except kind as exc:
        for needle in needles:
            assert needle in str(exc), (needle, str(exc))
        return
    raise AssertionError("expected a refusal")


def _round_trips(text: str) -> None:
    node = parse_module(text, "M")
    assert parse_module(print_module(node), "M") == node


# --- X.681: the useful classes, aliases, INSTANCE OF ---------------------------------------------


def test_type_identifier_is_x681_annex_a_class_as_written():
    hand = parse_module(
        "X DEFINITIONS ::= BEGIN\n"
        "  HAND ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type }\n"
        "    WITH SYNTAX { &Type IDENTIFIED BY &id }\nEND\n",
        "X",
    ).assignments[0]
    useful = predefined_classes()
    assert useful["TYPE-IDENTIFIER"].fields == hand.fields
    assert useful["TYPE-IDENTIFIER"].with_syntax == hand.with_syntax
    assert [f.name for f in useful["ABSTRACT-SYNTAX"].fields] == ["&id", "&Type", "&property"]


_CMS = """
  id-data OBJECT IDENTIFIER ::= { 1 2 840 113549 1 7 1 }
  ct-Data CONTENT-TYPE ::= { OCTET STRING IDENTIFIED BY id-data }
  ContentSet CONTENT-TYPE ::= { ct-Data, ... }
  ContentInfo ::= SEQUENCE {
    contentType CONTENT-TYPE.&id({ContentSet}),
    content [0] EXPLICIT CONTENT-TYPE.&Type({ContentSet}{@contentType}) }
"""


def test_a_class_alias_of_type_identifier_is_the_class_written_out():
    aliased = _module("CONTENT-TYPE ::= TYPE-IDENTIFIER" + _CMS)
    written = _module(
        "CONTENT-TYPE ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type }"
        " WITH SYNTAX { &Type IDENTIFIED BY &id }" + _CMS
    )
    assert type_inventory(aliased) == type_inventory(written)
    value = {
        "contentType": Oid((1, 2, 840, 113549, 1, 7, 1)),
        "content": bytes.fromhex("0403010203"),
    }
    assert aliased.module.encode("ContentInfo", value) == written.module.encode(
        "ContentInfo", value
    )
    parsed = parse_module(
        "M DEFINITIONS ::= BEGIN\nCONTENT-TYPE ::= TYPE-IDENTIFIER" + _CMS + "END\n", "M"
    )
    alias = parsed.assignments[0]
    assert alias.alias == "TYPE-IDENTIFIER" and alias.fields == ()  # a name for the class, no copy
    data = next(a for a in parsed.assignments if getattr(a, "name", "") == "ct-Data")
    assert data.object.raw == "{ OCTET STRING IDENTIFIED BY id-data }"  # read where its class is
    table = aliased.module.types["ContentInfo"].components[1].type.table
    assert table.rows[0]["&Type"].name == "OCTET STRING" and table.extensible
    _round_trips("M DEFINITIONS ::= BEGIN\nCONTENT-TYPE ::= TYPE-IDENTIFIER" + _CMS + "END\n")


def test_an_alias_of_an_imported_class_is_resolved_where_it_is_lowered():
    lib = parse_module(
        "L DEFINITIONS ::= BEGIN ATTRIBUTE ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type }"
        " WITH SYNTAX { TYPE &Type ID &id } END",
        "L",
    )
    user = parse_module(
        "U DEFINITIONS ::= BEGIN IMPORTS ATTRIBUTE FROM L;\n"
        "  POLICY ::= ATTRIBUTE\n"
        "  p-a POLICY ::= { TYPE INTEGER ID { 1 2 } }\n"
        "  Ps POLICY ::= { p-a }\n"
        "  P ::= SEQUENCE { id POLICY.&id({Ps}), v POLICY.&Type({Ps}{@id}) } END",
        "U",
    )
    lowered = lower_modules({"L": lib, "U": user})
    table = lowered["U"].module.types["P"].components[1].type.table
    assert table.rows[0]["&id"] == (1, 2) and table.rows[0]["&Type"].name == "INTEGER"


def test_instance_of_is_its_annex_c_sequence():
    body = (
        "OTHER-NAME ::= TYPE-IDENTIFIER\n"
        "on-a OTHER-NAME ::= { UTF8String IDENTIFIED BY { 1 2 3 } }\n"
        "Names OTHER-NAME ::= { on-a, ... }\n"
        "Via ::= CHOICE { otherName [0] INSTANCE OF OTHER-NAME ({Names}), dns [2] IA5String }\n"
        "Hand ::= CHOICE { otherName [0] [UNIVERSAL 8] IMPLICIT SEQUENCE {"
        " type-id OTHER-NAME.&id ({Names}),"
        " value [0] EXPLICIT OTHER-NAME.&Type ({Names}{@.type-id}) }, dns [2] IA5String }\n"
    )
    lowered = _module(body, "IMPLICIT")
    assert _same_shape(lowered, "Via", "Hand")
    inner = bytes.fromhex("0c026869")  # UTF8String "hi"
    value = ("otherName", {"type-id": Oid((1, 2, 3)), "value": inner})
    assert lowered.module.encode("Via", value) == lowered.module.encode("Hand", value)
    _refused(
        lambda: _module("C ::= TYPE-IDENTIFIER\nS C ::= { ... }\nT ::= INSTANCE OF C ({S}{@x})"),
        "simple table constraint",
    )


# --- X.681: field kinds, DefinedSyntax groups -------------------------------------------------------

_ALGORITHMS = """
  ParamOptions ::= ENUMERATED { required, preferredPresent, preferredAbsent, absent, ... }
  DIGEST-ALGORITHM ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Params OPTIONAL,
     &paramPresence ParamOptions DEFAULT absent }
    WITH SYNTAX { IDENTIFIER &id [PARAMS [TYPE &Params] ARE &paramPresence] }
  SIGNATURE-ALGORITHM ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Params OPTIONAL,
     &HashSet DIGEST-ALGORITHM OPTIONAL, &smimeCaps DIGEST-ALGORITHM OPTIONAL,
     &Bits BIT STRING OPTIONAL }
    WITH SYNTAX { IDENTIFIER &id [PARAMS &Params] [HASHES &HashSet] [CAP &smimeCaps] [BITS &Bits]}
  mda-sha1 DIGEST-ALGORITHM ::= { IDENTIFIER { 1 3 14 3 2 26 } PARAMS TYPE NULL ARE preferredAbsent }
  mda-sha256 DIGEST-ALGORITHM ::= { IDENTIFIER { 2 16 840 1 101 3 4 2 1 } PARAMS ARE preferredAbsent }
  sa-x SIGNATURE-ALGORITHM ::= { IDENTIFIER { 1 2 3 } PARAMS NULL
     HASHES { mda-sha1 | { IDENTIFIER { 1 9 } } } CAP mda-sha256 }
  Sigs SIGNATURE-ALGORITHM ::= { sa-x, ... }
  Digs DIGEST-ALGORITHM ::= { mda-sha1 | mda-sha256 }
  AlgorithmIdentifier{ALGORITHM-TYPE, ALGORITHM-TYPE:AlgorithmSet} ::= SEQUENCE {
     algorithm ALGORITHM-TYPE.&id({AlgorithmSet}),
     parameters ALGORITHM-TYPE.&Params({AlgorithmSet}{@algorithm}) OPTIONAL }
  SigAlg ::= AlgorithmIdentifier{SIGNATURE-ALGORITHM, {Sigs}}
  HashAlgorithm ::= AlgorithmIdentifier{DIGEST-ALGORITHM, {Digs}}
"""


def test_every_fieldspec_kind_and_nested_optional_groups():
    node = parse_module(f"M DEFINITIONS ::= BEGIN{_ALGORITHMS}END", "M")
    sig = next(a for a in node.assignments if getattr(a, "name", "") == "SIGNATURE-ALGORITHM")
    kinds = {f.name: (f.kind, f.governor) for f in sig.fields}
    assert kinds == {
        "&id": ("value", None),
        "&Params": ("type", None),
        "&HashSet": ("object-set", "DIGEST-ALGORITHM"),
        "&smimeCaps": ("object", "DIGEST-ALGORITHM"),
        "&Bits": ("value-set", None),
    }
    lowered = _module(_ALGORITHMS)
    digests = lowered.module.types["HashAlgorithm"].components[1].type.table.rows
    assert [row["&id"] for row in digests] == [
        (1, 3, 14, 3, 2, 26),
        (2, 16, 840, 1, 101, 3, 4, 2, 1),
    ]
    assert (
        digests[0]["&Params"].name == "NULL" and "&Params" not in digests[1]
    )  # `[TYPE ...]` omitted
    assert [row["&paramPresence"] for row in digests] == [2, 2]
    sigs = lowered.module.types["SigAlg"].components[1].type.table.rows
    assert set(sigs[0]) == {"&id", "&Params"}  # the object (set) settings are no column (X.682 10)
    _round_trips(f"M DEFINITIONS ::= BEGIN{_ALGORITHMS}END")


def test_red_a_with_syntax_whose_groups_do_not_balance_is_refused():
    _refused(
        lambda: parse_module(
            "M DEFINITIONS ::= BEGIN C ::= CLASS { &id INTEGER } WITH SYNTAX { [ID &id }\nEND", "M"
        ),
        "do not balance",
    )
    two = parse_module(  # `]]` closes two groups at once, and is two tokens of the syntax
        "M DEFINITIONS ::= BEGIN C ::= CLASS { &id INTEGER, &a INTEGER OPTIONAL }"
        " WITH SYNTAX { ID &id [X [A &a]] }\n END",
        "M",
    ).assignments[0]
    assert two.with_syntax == ("ID", "&id", "[", "X", "[", "A", "&a", "]", "]")


# --- values -------------------------------------------------------------------------------------------


def test_sequence_choice_open_type_and_object_values():
    lowered = _module(
        _ALGORITHMS
        + """
  ESSCertIDv2 ::= SEQUENCE { hashAlgorithm HashAlgorithm DEFAULT { algorithm mda-sha256.&id },
                             certHash OCTET STRING }
  Hand ::= SEQUENCE { hashAlgorithm HashAlgorithm DEFAULT { algorithm { 2 16 840 1 101 3 4 2 1 } },
                      certHash OCTET STRING }
  Cap ::= SEQUENCE { capabilityID OBJECT IDENTIFIER, parameters ANY DEFINED BY capabilityID OPTIONAL }
  Ch ::= CHOICE { a INTEGER, b BOOLEAN }
  WithChoice ::= SEQUENCE { c Ch DEFAULT b : TRUE, n NULL }
"""
    )
    types = lowered.module.types
    assert types["ESSCertIDv2"].components[0].default == types["Hand"].components[0].default
    sha256 = {"algorithm": Oid((2, 16, 840, 1, 101, 3, 4, 2, 1))}
    # X.690 11.5: the component equal to its DEFAULT is absent, the DEFAULT read from an object.
    assert lowered.module.encode(
        "ESSCertIDv2", {"hashAlgorithm": sha256, "certHash": b"\x01"}
    ) == bytes.fromhex("3003040101")
    assert types["WithChoice"].components[0].default == ("b", True)
    from bcir.frontends.asn1.lower import Lowerer

    text = (
        "M DEFINITIONS ::= BEGIN"
        + _ALGORITHMS
        + " Cap ::= SEQUENCE { capabilityID OBJECT IDENTIFIER, parameters ANY DEFINED BY capabilityID OPTIONAL }\n"
        " cap Cap ::= { capabilityID sa-x.&smimeCaps.&id, parameters NULL : NULL }\nEND"
    )
    node = parse_module(text, "M")
    lowerer = Lowerer(node)
    lowerer.run()
    cap = next(a for a in node.assignments if getattr(a, "name", "") == "cap")
    assert lowerer._assigned_value(cap)[1] == {
        "capabilityID": (2, 16, 840, 1, 101, 3, 4, 2, 1),
        "parameters": b"\x05\x00",  # the open type holds NULL's complete encoding
    }
    _round_trips(text)


def test_red_a_sequence_value_out_of_order_missing_or_unknown_is_refused():
    head = (
        "S ::= SEQUENCE { a INTEGER, b BOOLEAN, c INTEGER OPTIONAL }\nT ::= SEQUENCE { s S DEFAULT "
    )
    _refused(lambda: _module(head + "{ b TRUE, a 1 } }"), "out of the SEQUENCE's order")
    _refused(lambda: _module(head + "{ a 1 } }"), "lacks b")
    _refused(lambda: _module(head + "{ a 1, b TRUE, z 2 } }"), "no component 'z'")
    _refused(lambda: _module(head + "{ a 1, a 2, b TRUE } }"), "given twice")
    _refused(
        lambda: _module("Ch ::= CHOICE { a INTEGER }\nT ::= SEQUENCE { c Ch DEFAULT z : 1 }"),
        "not an alternative",
    )
    ok = _module(head + "{ a 1, b TRUE } }").module.types["T"].components[0].default
    assert ok == {"a": 1, "b": True}


def test_named_bits_named_numbers_and_defined_object_identifier_components():
    lowered = _module(
        "ClassList ::= BIT STRING { unmarked(0), unclassified(1), secret(3) }\n"
        "Clearance ::= SEQUENCE { classList ClassList DEFAULT { unclassified }, n INTEGER }\n"
        "Empty ::= SEQUENCE { classList ClassList DEFAULT {}, n INTEGER }\n"
        "P ::= SEQUENCE { version INTEGER { v1-0(16) } (v1-0), n INTEGER }\n"
        "id-pkix OBJECT IDENTIFIER ::= { 1 3 6 1 5 5 7 }\n"
        "id-pe OBJECT IDENTIFIER ::= { id-pkix 1 }\n"
        "E ::= SEQUENCE { id OBJECT IDENTIFIER DEFAULT { id-pe 3 }, n INTEGER }"
    )
    types = lowered.module.types
    assert types["Clearance"].components[0].default == BitString(b"\x40", 6)  # bit 1, length 2
    assert types["Empty"].components[0].default == BitString(b"", 0)
    assert tuple(types["E"].components[0].default) == (1, 3, 6, 1, 5, 5, 7, 1, 3)
    _refused(
        lambda: _module("B ::= BIT STRING { a(0) }\nT ::= SEQUENCE { b B DEFAULT { z } }"),
        "'z' is no named bit of BIT STRING",
    )
    # X.680 32.5: a component may also name an INTEGER value, which is its number
    for v, words in (
        ("3", "first object identifier component is 0, 1 or 2"),
        ("-1", "v is no non-negative INTEGER value (X.680 32.4)"),
    ):
        _refused(
            lambda v=v: _module(
                f"v INTEGER ::= {v}\nT ::= SEQUENCE {{ o OBJECT IDENTIFIER DEFAULT {{ v 1 }} }}"
            ),
            words,
        )
    named = _module("v INTEGER ::= 2\nT ::= SEQUENCE { o OBJECT IDENTIFIER DEFAULT { v 1 } }")
    assert tuple(named.module.types["T"].components[0].default) == (2, 1)


# --- X.680: COMPONENTS OF, selection types, IMPORTS, 1988 restatements ------------------------------


def test_components_of_is_the_extension_root_of_the_type_it_names():
    implicit = _module(
        "LDAPResult ::= SEQUENCE { resultCode ENUMERATED { success(0), other(80), ... },"
        " matchedDN OCTET STRING, ..., later [9] INTEGER, ..., tail [8] BOOLEAN OPTIONAL }\n"
        "BindResponse ::= [APPLICATION 1] SEQUENCE { COMPONENTS OF LDAPResult,"
        " serverSaslCreds [7] OCTET STRING OPTIONAL }\n"
        "Hand ::= [APPLICATION 1] SEQUENCE { resultCode ENUMERATED { success(0), other(80), ... },"
        " matchedDN OCTET STRING, tail [8] BOOLEAN OPTIONAL, serverSaslCreds [7] OCTET STRING OPTIONAL }",
        "IMPLICIT",
    )
    assert _same_shape(implicit, "BindResponse", "Hand")
    names = [c.name for c in implicit.module.types["BindResponse"].components]
    # RED: the extension addition `later` never comes along; the root after the second `...` does.
    assert names == ["resultCode", "matchedDN", "tail", "serverSaslCreds"], names
    value = {"resultCode": 0, "matchedDN": b"", "serverSaslCreds": b"x"}
    assert implicit.module.encode("BindResponse", value) == implicit.module.encode("Hand", value)
    automatic = _module(  # X.680 25.3: decided on the list as written, numbered after inclusion
        "Base ::= SEQUENCE { x INTEGER, y BOOLEAN OPTIONAL, ..., z INTEGER }\n"
        "Ext ::= SEQUENCE { COMPONENTS OF Base, w OCTET STRING }\n"
        "Hand ::= SEQUENCE { x INTEGER, y BOOLEAN OPTIONAL, w OCTET STRING }",
        "AUTOMATIC",
    )
    assert _same_shape(automatic, "Ext", "Hand")
    _round_trips(
        "M DEFINITIONS ::= BEGIN A ::= SEQUENCE { a INTEGER } B ::= SEQUENCE { COMPONENTS OF A, b BOOLEAN } END"
    )


def test_red_components_of_refusals():
    _refused(
        lambda: _module("A ::= SET { a INTEGER }\nB ::= SEQUENCE { COMPONENTS OF A }"),
        "needs a SEQUENCE",
    )
    _refused(lambda: _module("A ::= SEQUENCE { COMPONENTS OF A }"), "includes itself")
    _refused(
        lambda: parse_module("M DEFINITIONS ::= BEGIN C ::= CHOICE { COMPONENTS OF A } END", "M"),
        "no place in a CHOICE",
    )
    _refused(
        lambda: _module(
            "B ::= SEQUENCE { b BOOLEAN, ..., [[ c NULL, COMPONENTS OF C ]] }\nC ::= SEQUENCE { ... }",
            "AUTOMATIC",
        ),
        "COMPONENTS OF C has no component to include (X.680 25.5)",
    )
    # A tag in what COMPONENTS OF brings leaves automatic tagging on, and stays under the automatic
    # one (X.680 25.4's NOTE, 25.10 e): `x` is `[1]` over `[7]`, as in the example of X.690 8.14
    kept = _module(
        "A ::= SEQUENCE { x [7] INTEGER, y [8] EXPLICIT BOOLEAN }\n"
        "B ::= SEQUENCE { a INTEGER, COMPONENTS OF A }",
        "AUTOMATIC",
    )
    octets = kept.module.encode("B", {"a": 5, "x": 6, "y": True}).hex()
    assert octets == "300b800105810106a2030101ff", octets


def test_components_of_a_type_another_module_wrote():
    lib = parse_module(
        "L DEFINITIONS IMPLICIT TAGS ::= BEGIN R ::= SEQUENCE { code [1] INTEGER, ..., extra BOOLEAN } END",
        "L",
    )
    user = parse_module(
        "U DEFINITIONS EXPLICIT TAGS ::= BEGIN IMPORTS R FROM L;"
        " B ::= SEQUENCE { COMPONENTS OF R, n INTEGER }"
        " Hand ::= SEQUENCE { code [1] IMPLICIT INTEGER, n INTEGER } END",
        "U",
    )
    lowered = lower_modules({"L": lib, "U": user})["U"]
    # the tag keeps L's IMPLICIT default, written in L, not U's EXPLICIT one
    assert lowered.module.encode("B", {"code": 5, "n": 1}) == lowered.module.encode(
        "Hand", {"code": 5, "n": 1}
    )


def test_selection_types_are_the_alternative_as_written():
    text = (
        "Ch ::= CHOICE { a [5] INTEGER, b SEQUENCE { x BOOLEAN }, ..., [[ c IA5String ]] }\n"
        "S1 ::= a < Ch\nS2 ::= b < Ch\nS3 ::= c < Ch\n"
        "H1 ::= [5] INTEGER\nH2 ::= SEQUENCE { x BOOLEAN }\nH3 ::= IA5String"
    )
    lowered = _module(text, "AUTOMATIC")
    for selected, hand in (("S1", "H1"), ("S2", "H2"), ("S3", "H3")):
        assert _same_shape(lowered, selected, hand), selected
    assert lowered.module.encode("S1", 7) == lowered.module.encode("H1", 7)
    _refused(lambda: _module("Ch ::= CHOICE { a INTEGER }\nS ::= z < Ch"), "no alternative 'z'")
    _refused(lambda: _module("Sq ::= SEQUENCE { a INTEGER }\nS ::= a < Sq"), "needs a CHOICE")
    _round_trips(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{text}\nEND\n")


def test_imports_with_a_defined_value_and_a_selection_option():
    node = parse_module(
        "M DEFINITIONS ::= BEGIN IMPORTS A FROM X b, c FROM Y y D FROM Z { 1 2 } WITH SUCCESSORS"
        " E FROM W w WITH DESCENDANTS F FROM V v; T ::= INTEGER END",
        "M",
    )
    shape = [(i.symbols, i.module, i.defined_value, i.selection) for i in node.imports]
    assert shape == [
        (("A",), "X", None, None),
        (("b", "c"), "Y", "y", None),  # `y` is followed by neither `,` nor FROM: a DefinedValue
        (("D",), "Z", None, "SUCCESSORS"),
        (("E",), "W", "w", "DESCENDANTS"),
        (("F",), "V", "v", None),
    ]
    assert parse_module(print_module(node), "M") == node  # every group, in one IMPORTS


def test_a_1988_restatement_of_a_universal_type_is_read_only_as_x680_states_it():
    text = (
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN IMPORTS BMPString, UTF8String, N FROM P;\n"
        "UniversalString ::= [UNIVERSAL 28] IMPLICIT OCTET STRING\n"
        "T ::= SEQUENCE { u UniversalString, b BMPString } END"
    )
    node = parse_module(text, "M")
    assert node.imports[0].symbols == ("BMPString", "UTF8String", "N")
    _round_trips(text)
    _refused(
        lambda: parse_module(
            "M DEFINITIONS ::= BEGIN BMPString ::= [UNIVERSAL 29] IMPLICIT OCTET STRING END", "M"
        ),
        "only as [UNIVERSAL 30] IMPLICIT OCTET STRING",
    )


# --- modules that import one another, re-exports -----------------------------------------------------


def test_mutual_imports_re_exports_and_cross_module_dummy_governors():
    a = parse_module(
        "A DEFINITIONS ::= BEGIN IMPORTS Y, ORAddr FROM B;\n"
        "  DIGEST-ALGORITHM ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Params OPTIONAL }"
        " WITH SYNTAX { IDENTIFIER &id [PARAMS &Params] }\n"
        "  AlgorithmIdentifier{ALGORITHM-TYPE, ALGORITHM-TYPE:AlgorithmSet} ::= SEQUENCE {"
        " algorithm ALGORITHM-TYPE.&id({AlgorithmSet}),"
        " parameters ALGORITHM-TYPE.&Params({AlgorithmSet}{@algorithm}) OPTIONAL }\n"
        "  X ::= SEQUENCE { y Y, o ORAddr } END",
        "A",
    )
    b = parse_module(
        "B DEFINITIONS ::= BEGIN IMPORTS X, DIGEST-ALGORITHM, AlgorithmIdentifier{} FROM A ORAddr FROM C;\n"
        "  Y ::= INTEGER\n"
        "  mda DIGEST-ALGORITHM ::= { IDENTIFIER { 1 2 } PARAMS NULL }\n"
        "  Digs DIGEST-ALGORITHM ::= { mda }\n"
        "  H ::= AlgorithmIdentifier{DIGEST-ALGORITHM, {Digs}}\n"
        "  Z ::= SEQUENCE OF X END",
        "B",
    )
    c = parse_module("C DEFINITIONS ::= BEGIN ORAddr ::= PrintableString END", "C")
    lowered_c = lower_modules({"C": c})["C"]
    both = lower_modules({"A": a, "B": b}, {"C": lowered_c})
    assert (
        both["A"].module.types["X"].components[1].type.name == "PrintableString"
    )  # via B's re-export
    rows = both["B"].module.types["H"].components[1].type.table.rows
    assert rows[0]["&id"] == (1, 2) and rows[0]["&Params"].name == "NULL"
    assert both["B"].module.types["Z"].element is both["A"].module.types["X"]
    # A re-export followed through a module that only passes the name on: D sees B, never C.
    e = parse_module("E DEFINITIONS ::= BEGIN IMPORTS ORAddr FROM C; Y ::= INTEGER END", "E")
    d = parse_module(
        "D DEFINITIONS ::= BEGIN IMPORTS ORAddr FROM E; T ::= SEQUENCE { o ORAddr } END", "D"
    )
    lowered_e = lower_modules({"E": e}, {"C": lowered_c})["E"]
    lowered_d = lower_modules({"D": d}, {"E": lowered_e})["D"]
    assert lowered_d.module.types["T"].components[0].type.name == "PrintableString"


def test_a_set_spec_of_size_and_from_parts_prints_and_reparses():
    # A part of a union, an intersection or an extensible spec loses exactly its own enclosing
    # parentheses when printed: `(SIZE (1..2))` is `SIZE (1..2)` inside `( ... | ... )`.
    for spec in (
        "OCTET STRING (SIZE (1..2) | SIZE (5))",
        'IA5String (FROM ("a".."z") | SIZE (1), ..., SIZE (2) ^ FROM ("("))',
        "INTEGER ((1..2) ^ (2..5), ...)",
    ):
        _round_trips(f"M DEFINITIONS ::= BEGIN\nS ::= {spec}\nEND\n")
    printed = print_module(
        parse_module("M DEFINITIONS ::= BEGIN S ::= OCTET STRING (SIZE (1..2) | SIZE (5)) END", "M")
    )
    assert "S ::= OCTET STRING (SIZE (1..2) | SIZE (5))" in printed


def test_the_lexer_takes_only_x680_digits_and_letters():
    # X.680 12.8: a number is 0-9. Another script's digits, a superscript, a letter outside ASCII
    # after `&` are no lexical item of the notation (the host's isdigit/isalpha would take them).
    for text in ("x INTEGER ::= ٣", "x INTEGER ::= 1²", "C ::= CLASS { &é }"):
        _refused(
            lambda text=text: parse_module(f"M DEFINITIONS ::= BEGIN {text} END", "M"),
            "unexpected character",
        )


def test_an_extensible_enumeration_prints_its_additions():
    text = "M DEFINITIONS ::= BEGIN\nT ::= ENUMERATED { a, ..., b, c(7) }\nEND\n"
    _round_trips(text)
    assert "T ::= ENUMERATED { a(0), ..., b(1), c(7) }" in print_module(parse_module(text, "M"))


def test_a_bit_or_hex_string_admits_only_x680_white_space():
    from bcir.frontends.asn1 import tokenize

    assert tokenize("v BIT STRING ::= '01 \t\n0'B", "m")[4].text == "010"
    assert tokenize("v BIT STRING ::= '01\xa00'B", "m")[4].text == "010"  # NO-BREAK SPACE is one
    for space in ("\x1c", "\u2003", "\u202f"):  # a separator and two Unicode spaces that are not
        _refused(
            lambda space=space: tokenize(f"v BIT STRING ::= '01{space}0'B", "m"), "only 0 and 1"
        )
        _refused(
            lambda space=space: tokenize(f"v OCTET STRING ::= 'A{space}B'H", "m"),
            "only 0 to 9 and A to F",
        )


def test_a_bstring_is_left_aligned_and_keeps_its_length():
    for written, printed, data in (
        ("'101'B", "'101'B", b"\xa0"),
        ("'1'B", "'1'B", b"\x80"),
        ("'0110'B", "'6'H", b"\x60"),
        ("'ABC'H", "'ABC'H", b"\xab\xc0"),
    ):
        text = f"M DEFINITIONS ::= BEGIN\nv BIT STRING ::= {written}\nEND\n"
        node = parse_module(text, "M")
        assert node.assignments[0].value.data == data, written
        assert f"v BIT STRING ::= {printed}" in print_module(node), written
        _round_trips(text)
    lowered = _module("T ::= SEQUENCE { b BIT STRING DEFAULT '101'B, n INTEGER }")
    assert lowered.module.types["T"].components[0].default == BitString(b"\xa0", 5)  # three bits


# --- the round-trip law where PORT-9's analysis found it failing ------------------------------------
# Each printed module below re-read as another module, or not at all. The C++ front end
# (`runtime/cpp/bcir_asn1_front.cpp`) prints as the oracle does, so each fix is on both rails.


def _printed(text: str) -> str:
    return print_module(parse_module(text, "M"))


def test_a_set_spec_part_keeps_the_parentheses_that_bind_it():
    # X.680 50.1: `^` binds tighter than `|`, so a union under an intersection keeps its
    # parentheses; and an extension marker belongs to a whole constraint, never to a part of one
    for written, printed in (
        ("((1 | 2) ^ 3)", "((1 | 2) ^ 3)"),
        ("(1 ^ 2 | 3)", "(1 ^ 2 | 3)"),
        ("((1 ^ 2) | (3 ^ 4), ..., (5 | 6))", "(1 ^ 2 | 3 ^ 4, ..., 5 | 6)"),
    ):
        text = f"M DEFINITIONS ::= BEGIN\nT ::= INTEGER {written}\nEND\n"
        assert f"T ::= INTEGER {printed}\n" in _printed(text), (written, _printed(text))
        _round_trips(text)
    for written in ("((1, ...) | 2)", "(3 ^ (1, ..., 2))", "((1, ...), ...)", "(1, ..., (2, ...))"):
        text = f"M DEFINITIONS ::= BEGIN\nT ::= INTEGER {written}\nEND\n"
        _refused(lambda t=text: parse_module(t, "M"), "expected ')', found ','")


def test_min_or_max_alone_is_refused():
    # X.680 51.4.4: MIN and MAX are range endpoints, never a single value. Alone they are a syntax
    # error in the module, which was read as no constraint at all, and `INTEGER (1 ^ MIN)` encoded
    # as an unconstrained INTEGER; `ALL` alone is the same (50.8)
    alone = "MIN, MAX or `Value <` is a subtype element only in a range (X.680 51.4)"
    ends = "MIN is a range's lower endpoint and MAX its upper one (X.680 51.4)"
    for written, needle in (
        ("(MIN)", alone),
        ("(MIN | 1)", alone),
        ("(1 ^ MIN)", alone),
        ("(MIN<)", alone),
        ("(5<)", alone),
        ("(MAX)", ends),
        ("(1 | MAX)", ends),
        ("(MAX..5)", ends),
        ("(5..MIN)", ends),
    ):
        text = f"M DEFINITIONS ::= BEGIN\nT ::= INTEGER {written}\nEND\n"
        _refused(lambda t=text: parse_module(t, "M"), needle)
    _refused(
        lambda: parse_module("M DEFINITIONS ::= BEGIN\nT ::= INTEGER (ALL)\nEND\n", "M"),
        "expected 'EXCEPT', found ')'",
    )


def test_a_set_spec_element_outside_the_model_ends_at_its_brace():
    # X.680 16.7: a value set's spec is braced; an element this model keeps unread (PATTERN, WITH
    # COMPONENTS) ends at the brace closing it, and braces inside the element nest
    text = (
        'M DEFINITIONS ::= BEGIN\nVU INTEGER ::= { ALL EXCEPT 1 }\nVP IA5String ::= { PATTERN "a*" }\n'
        "T ::= SEQUENCE { a INTEGER } (WITH COMPONENTS { a (1) } | WITH COMPONENTS { a (2) })\nEND\n"
    )
    printed = _printed(text)
    for line in (
        "VU INTEGER ::= { ALL EXCEPT 1 }\n",
        'VP IA5String ::= { PATTERN "a*" }\n',
        "T ::= SEQUENCE {\n",
    ):
        assert line in printed, (line, printed)
    assert _printed(printed) == printed


def test_a_value_of_an_open_type_may_name_a_tagged_type():
    # X.681 14.6: `Type : Value` takes any type, an instance-of one (Annex C) too
    for value in ("[0] INTEGER : 5", "[APPLICATION 2] IMPLICIT BOOLEAN : TRUE"):
        text = f"M DEFINITIONS ::= BEGIN\nv Values ::= {value}\nEND\n"
        assert f"v Values ::= {value}\n" in _printed(text), _printed(text)
        _round_trips(text)
    text = "M DEFINITIONS ::= BEGIN\nv Values ::= INSTANCE OF TYPE-IDENTIFIER : x : 1\nEND\n"
    assert "v Values ::= INSTANCE OF TYPE-IDENTIFIER : x : 1\n" in _printed(text), _printed(text)
    _round_trips(text)
    _refused(
        lambda: parse_module("M DEFINITIONS ::= BEGIN\nv Values ::= [0] 5\nEND\n", "M"),
        "expected a value, found '['",
    )


def test_a_user_defined_constraint_of_no_parameters_prints_as_it_rereads():
    for written in ("(CONSTRAINED BY {})", "(CONSTRAINED BY { -- in words -- })"):
        text = f"M DEFINITIONS ::= BEGIN\nT ::= INTEGER {written}\nEND\n"
        assert "T ::= INTEGER (CONSTRAINED BY { })\n" in _printed(text), (written, _printed(text))
        assert _printed(_printed(text)) == _printed(text)


def test_any_names_a_type_where_a_class_would_be_read():
    # X.208's open type: `x ANY ::= {...}` is a value, never an object of a class named ANY
    text = "M DEFINITIONS ::= BEGIN\nx ANY ::= { a 1 }\nX ANY ::= { 1 | 2 }\nEND\n"
    node = parse_module(text, "M")
    assert [type(a).__name__ for a in node.assignments] == ["ValueAssignment", "TypeAssignment"]
    _round_trips(text)


def test_red_a_with_syntax_list_is_braced():
    _refused(
        lambda: parse_module(
            "M DEFINITIONS ::= BEGIN C ::= CLASS { &id INTEGER } WITH SYNTAX SYNTAX { ID &id }\nEND",
            "M",
        ),
        "expected '{', found 'SYNTAX'",
    )


def test_a_variable_type_value_field_keeps_its_type_field():
    # X.681 9.8, 9.9: `&value &Type` -- printed `&value` alone, a FieldSpec X.681 has none of
    text = (
        "M DEFINITIONS ::= BEGIN\n"
        "C ::= CLASS { &Type, &value &Type, &Values &Type OPTIONAL } WITH SYNTAX { &Type &value }\n"
        "END\n"
    )
    assert "C ::= CLASS { &Type, &value &Type, &Values &Type OPTIONAL }" in _printed(text)
    fields = parse_module(text, "M").assignments[0].fields
    assert [f.type_field for f in fields] == [None, "&Type", "&Type"]
    _round_trips(text)


def test_the_printed_module_is_a_fixed_point_of_every_case():
    """The round-trip law over the cases PORT-9's parity runs on: whatever the oracle reads, it
    prints as text it reads back to the same text -- the corpus, the named constructs, generated
    modules, their token mutants and character-level texts (`asn1_front_fixtures`)."""
    import random

    from bcir.tests import asn1_front_fixtures as fx

    rng = random.Random(31)
    generated = fx.generated(800, seed=31)
    cases = fx.corpus() + list(fx.CONSTRUCTS) + generated + fx.lexical(3000, seed=32)
    cases += [
        m
        for source, text in list(fx.CONSTRUCTS) + generated[:100]
        for m in fx.mutants(source, text, rng, 8)
    ]
    read = 0
    for source, text in cases:
        try:
            printed = print_module(parse_module(text, source))
        except Asn1SyntaxError:
            continue
        read += 1
        assert _printed(printed) == printed, (source, printed[:2000])
    assert read >= len(generated) // 2 + len(fx.corpus()) // 2, (
        read,
        len(cases),
    )  # read, not only refused


def test_a_construct_is_read_to_its_end_unless_it_is_to_be_refused():
    """What a construct holds after the first thing the parser refuses tests nothing, on either rail: which ones are
    refused is written down (`asn1_front_fixtures.NO_SYNTAX`), so that none becomes one of them unnoticed."""
    from bcir.tests import asn1_front_fixtures as fx

    refused = set()
    for name, text in fx.CONSTRUCTS:
        try:
            parse_module(text, name)
        except Asn1SyntaxError:
            refused.add(name)
    assert refused == fx.NO_SYNTAX, (refused - fx.NO_SYNTAX, fx.NO_SYNTAX - refused)


# --- PORT-9's lowering slice: what holding a C++ lowering to the oracle found in the oracle -----------------------------


def _refusal(body: str, tags: str = "EXPLICIT") -> str:
    try:
        _module(body, tags)
    except Asn1SemanticError as exc:
        return str(exc)
    raise AssertionError(f"the module was lowered: {body}")


def test_components_of_a_type_inside_its_own_component_is_refused():
    """X.680 25.4 splices the referenced type's components in place: `S ::= SEQUENCE { c SEQUENCE { COMPONENTS
    OF S } }` puts S's components, `c` among them, inside `c`, at every level -- a type with no end. The oracle
    recursed until Python's stack ran out (a crash row); it is a named refusal. A type that includes another
    whose components name it BY NAME is a recursive type, held by a reference, and still lowers."""
    words = _refusal("S ::= SEQUENCE { a INTEGER, c SEQUENCE { COMPONENTS OF S, z BOOLEAN } }")
    assert "COMPONENTS OF S includes itself" in words, words
    lowered = _module(
        "C ::= SEQUENCE { COMPONENTS OF A }\nA ::= SEQUENCE { x INTEGER, y SEQUENCE OF B }\n"
        "B ::= SEQUENCE { COMPONENTS OF A }"
    )
    assert sorted(lowered.module.types) == ["A", "B", "C"]
    # two inline types are two types, whatever name a refusal gives them
    _module(
        "T ::= SEQUENCE { COMPONENTS OF SEQUENCE { a INTEGER }, x SEQUENCE { COMPONENTS OF SEQUENCE { b INTEGER } } }"
    )
    nested = _module(
        "T ::= SEQUENCE { COMPONENTS OF SEQUENCE { a SEQUENCE { COMPONENTS OF SEQUENCE { b INTEGER } } } }"
    )
    assert [comp.name for comp in nested.module.types["T"].components[0].type.components] == ["b"]


def test_a_reference_that_names_only_itself_is_refused_where_its_body_is_read():
    """`R ::= R` is no type; COMPONENTS OF R and a selection from it followed the reference forever."""
    words = _refusal("R ::= R\nS ::= SEQUENCE { COMPONENTS OF R }")
    assert (
        "R is defined only as a reference to itself, so it is not a SEQUENCE or SET type" in words
    ), words
    words = _refusal("A ::= B\nB ::= A\nS ::= x < A")
    assert "is defined only as a reference to itself, so it is not a CHOICE type" in words, words


def test_a_selection_type_that_selects_itself_is_refused():
    words = _refusal("C ::= CHOICE { a b < C, b a < C }")
    assert "selects itself (X.680 30)" in words, words
    assert (
        _module("C ::= CHOICE { a INTEGER, b BOOLEAN }\nS ::= a < C").module.types["S"].name
        == "INTEGER"
    )


def test_a_dummy_governed_by_itself_is_refused():
    """X.683 8.11: a DummyGovernor is another dummy; `{X : X}` governs X by X, which the oracle asked about itself
    until the stack ran out."""
    words = _refusal("P {X : X} ::= SEQUENCE { a INTEGER }\nQ ::= P {1}")
    assert "dummy X is governed by itself (X.683 8.11)" in words, words


def test_a_value_range_bounds_an_integer_type_or_a_permitted_alphabet():
    """X.680 51.4.2: a value range applies to integer and real types, and to a permitted alphabet's characters,
    and its ends are values of the type it is on. A string range outside FROM had no bounds to compute and
    raised TypeError (a crash row), and a BOOLEAN bound was read as 1."""
    words = _refusal('T ::= IA5String ("a".."z")')
    assert (
        "a value range constrains an INTEGER" in words and "not IA5String (X.680 51.4.2)" in words
    )
    for body, value in (
        ('T ::= INTEGER ("a".."z")', 'constraint ("a".."z"): a character string'),
        ("T ::= INTEGER (TRUE..5)", "constraint (TRUE..5): a BOOLEAN value"),
        ('T ::= IA5String (SIZE ("a".."b"))', 'constraint ("a".."b"): a character string'),
        ('T ::= INTEGER (1..5 | "a".."z")', 'constraint (1..5 | "a".."z"): a character string'),
    ):
        words = _refusal(body)
        assert f"{value} is not a value of INTEGER" in words, words
    _module(
        'T ::= IA5String (FROM ("a".."z"))\nU ::= INTEGER (1..5)\nV ::= IA5String (FROM ("a".."z") ^ SIZE (1..4))'
    )


def test_an_object_identifier_component_names_an_object_identifier_value():
    """X.680 32.3, 32.5, 32.6: a defined value in an OBJECT IDENTIFIER is an OBJECT IDENTIFIER value (first), a
    RELATIVE-OID value or an INTEGER one, its number. `int(a) for a in value` took a SEQUENCE OF INTEGER value,
    or a string of digits, as arcs."""
    for value, kind in (
        ("x SEQUENCE OF INTEGER ::= { 1, 2 }", "SEQUENCE OF or SET OF value"),
        ('x IA5String ::= "12"', "character string"),
    ):
        words = _refusal(f"{value}\nT ::= SEQUENCE {{ a OBJECT IDENTIFIER DEFAULT {{ x 3 }} }}")
        assert f"'x' is a {kind}, which has no place there (X.680 32.5, 32.6)" in words, words
    lowered = _module(
        "base OBJECT IDENTIFIER ::= { 1 2 }\nrel RELATIVE-OID ::= { 7 8 }\n"
        "T ::= SEQUENCE { a OBJECT IDENTIFIER DEFAULT { base rel 9 } }"
    )
    assert lowered.module.types["T"].components[0].default == Oid((1, 2, 7, 8, 9))


def test_a_schema_refusal_met_while_lowering_is_the_modules():
    """A CHOICE whose alternatives share a tag and a constraint no value meets are the module's refusals: the census
    reads them as lowering refusals, not as the front end raising instead of refusing (its crash rows), in the
    words the schema model gave them -- and a caller catching the schema's `Asn1Error` still catches them."""
    from bcir.asn1.tags import Asn1Error
    from bcir.frontends.asn1.corpus import Module, census

    for body, words in (
        ("C ::= CHOICE { a INTEGER, b INTEGER }", "'a' and 'b' share the tag INTEGER (X.680 29.3)"),
        ("T ::= INTEGER (10..1)", "permits no value at all"),
        ("T ::= NumericString (SIZE (1..2) ^ SIZE (3))", "permits no value at all"),
    ):
        row = census([Module("s", "M", f"M DEFINITIONS ::= BEGIN\n{body}\nEND\n")])["s/M"]
        assert row["stage"] == "lower" and words in row["message"], row
        try:
            _module(body)
            raise AssertionError(body)
        except Asn1Error as exc:
            assert isinstance(exc, Asn1SemanticError) and words in str(exc), exc


def test_a_value_set_actual_the_model_cannot_narrow_reads_alike_in_either_module():
    """X.683 9.8: a value set written as an actual of another module's template is lowered where it is written.
    `{ ALL EXCEPT 1 }` stood for MIN..MAX in the template's own module and for None across modules, a constraint
    of nothing, and the two inventories differed; it is one constraint in both now."""
    template = "T {INTEGER : VS} ::= SEQUENCE { x INTEGER (VS) }"
    same = _module(f"{template}\nU ::= T {{ {{ ALL EXCEPT 1 }} }}")
    nodes = {
        "A": parse_module(f"A DEFINITIONS ::= BEGIN\n{template}\nEND\n", "A"),
        "B": parse_module(
            "B DEFINITIONS ::= BEGIN\nIMPORTS T FROM A;\nU ::= T { { ALL EXCEPT 1 } }\nEND\n", "B"
        ),
    }
    across = lower_modules(nodes)["B"]
    assert [line.split("#")[0] for line in type_inventory(same) if line.startswith("U ")] == [
        line.split("#")[0] for line in type_inventory(across) if line.startswith("U ")
    ]
    assert str(across.module.types["U"].components[0].type.constraint) == "(ALL EXCEPT 1)"
