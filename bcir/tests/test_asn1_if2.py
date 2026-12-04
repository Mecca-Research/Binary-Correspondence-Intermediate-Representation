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
    assert (
        alias.alias == "TYPE-IDENTIFIER"
        and alias.fields == predefined_classes()["TYPE-IDENTIFIER"].fields
    )
    data = next(a for a in parsed.assignments if getattr(a, "name", "") == "ct-Data")
    assert [s.name for s in data.settings] == [
        "&Type",
        "&id",
    ]  # read in the alias's syntax at parse time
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
    parsed = {
        a.name: a
        for a in parse_module(
            f"M DEFINITIONS IMPLICIT TAGS ::= BEGIN\n{body}END\n", "M"
        ).assignments
    }
    assert parsed["Via"].type == parsed["Hand"].type  # the expansion IS the hand-written AST
    inner = bytes.fromhex("0c026869")  # UTF8String "hi"
    value = ("otherName", {"type-id": Oid((1, 2, 3)), "value": inner})
    assert lowered.module.encode("Via", value) == lowered.module.encode("Hand", value)
    _refused(
        lambda: _module("C ::= TYPE-IDENTIFIER\nS C ::= { }\nT ::= INSTANCE OF C ({S}{@x})"),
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
     HASHES { mda-sha1 | { IDENTIFIER { 9 9 } } } CAP mda-sha256 }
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
  WithChoice ::= SEQUENCE { c Ch DEFAULT b : TRUE, n INTEGER }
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
    assert lowerer._assigned_value(cap, "cap") == {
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
        "named bit 'z'",
    )
    _refused(
        lambda: _module("v INTEGER ::= 3\nT ::= SEQUENCE { o OBJECT IDENTIFIER DEFAULT { v 1 } }"),
        "not an object identifier",
    )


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
            "A ::= SEQUENCE { a [3] INTEGER }\nB ::= SEQUENCE { COMPONENTS OF A, b BOOLEAN }",
            "AUTOMATIC",
        ),
        "automatic tagging",
    )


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
        " E FROM W WITH DESCENDANTS F FROM V v; T ::= INTEGER END",
        "M",
    )
    shape = [(i.symbols, i.module, i.defined_value, i.selection) for i in node.imports]
    assert shape == [
        (("A",), "X", None, None),
        (("b", "c"), "Y", "y", None),  # `y` is followed by neither `,` nor FROM: a DefinedValue
        (("D",), "Z", None, "SUCCESSORS"),
        (("E",), "W", None, "DESCENDANTS"),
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
