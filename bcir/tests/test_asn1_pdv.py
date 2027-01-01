"""EXTERNAL, EMBEDDED PDV and CHARACTER STRING (`bcir.asn1.pdv`): the SEQUENCEs that encode them.

The octets below are worked by hand from X.690 8.17, 8.18 and 8.24, X.691 28, 29 and 31 and X.696 25, 26 and 28.
Erlang/OTP 25's asn1 application agrees on every DER and PER one it can write. Their JSON is `asn1_x697_rows`'s."""

from __future__ import annotations

import re
from dataclasses import replace

from bcir.asn1 import cgen, pdv, tool
from bcir.asn1.admit import violations
from bcir.asn1.cgen_der import DER
from bcir.asn1.codec import NULL, Oid, Strictness
from bcir.asn1.emit import EmitRules, emit, flatten
from bcir.asn1.encode_plan import compile_encode_plan
from bcir.asn1.generate import random_value
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.jer import decode_jer, encode_jer
from bcir.asn1.jer_plan import compile_plan
from bcir.asn1.layout import encoded_bits_fit, layout
from bcir.asn1.oer import OerRules, decode_oer, encode_oer
from bcir.asn1.per import PerVariant, decode_per, encode_per
from bcir.asn1.schema import Sequence
from bcir.asn1.tags import Asn1Error
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.values import BitString
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.lower import Asn1SemanticError
from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

_A, _B, _C = Oid((1, 2, 3)), Oid((2, 1, 1)), Oid((1, 2, 840))
_MODULE = """M DEFINITIONS IMPLICIT TAGS ::= BEGIN
E ::= EXTERNAL
P ::= EMBEDDED PDV
C ::= CHARACTER STRING
E1 ::= [1] EXTERNAL
E2 ::= [2] EXPLICIT EXTERNAL
E3 ::= [3] E1
P1 ::= [APPLICATION 1] P
C1 ::= [PRIVATE 1] CHARACTER STRING
S ::= SEQUENCE { e [0] EXTERNAL, p [1] EMBEDDED PDV, c [2] CHARACTER STRING, l SEQUENCE OF E1 }
END"""


def _identified(identification, **data) -> dict:
    (name, value) = next(iter(data.items()))
    return {"identification": identification, name.replace("_", "-"): value}


def _pdv(identification) -> dict:
    return _identified(identification, data_value=b"\x00\xff")


def _text(identification) -> dict:
    return _identified(identification, string_value=b"hi")


#: (type, value, DER, BASIC-PER unaligned, BASIC-PER aligned, COER)
_WORKED = [
    (
        "E",
        {"direct-reference": _A, "encoding": ("octet-aligned", b"\x01\x02")},
        "280806022a0381020102",
        "80454068100810",
        "80022a0340020102",
        "80022a0381020102",
    ),
    (
        "E",
        {"indirect-reference": 5, "encoding": ("arbitrary", BitString(b"\xa0", 5))},
        "2807020105820205a0",
        "4020b01d",
        "4001058003a0",
        "400105820205a0",
    ),
    (
        "E",
        {
            "direct-reference": _B,
            "indirect-reference": 300,
            "data-value-descriptor": "abc",
            "encoding": ("octet-aligned", b""),
        },
        "280f060251010202012c07036162638100",
        "e04a20204025806c2c4c6800",
        "e002510102012c036162634000",
        "e002510102012c036162638100",
    ),
    (
        "E",
        {"direct-reference": _B, "encoding": ("single-ASN1-type", b"\x02\x01\x07")},
        "280906025101a003020107",
        "804a202018100838",
        "800251010003020107",
        "800251018003020107",
    ),
    (
        "P",
        _pdv(("syntaxes", {"abstract": _A, "transfer": _B})),
        "2b10a00aa00880022a0381025101820200ff",
        "004540604a2020401fe0",
        "00022a030251010200ff",
        "80022a030251010200ff",
    ),
    (
        "P",
        _pdv(("syntax", _C)),
        "2b0ba00581032a8648820200ff",
        "206550c900401fe0",
        "20032a86480200ff",
        "81032a86480200ff",
    ),
    (
        "P",
        _pdv(("presentation-context-id", -129)),
        "2b0aa0048202ff7f820200ff",
        "405fefe0401fe0",
        "4002ff7f0200ff",
        "8202ff7f0200ff",
    ),
    (
        "P",
        _pdv(("context-negotiation", {"presentation-context-id": 3, "transfer-syntax": _B})),
        "2b0fa009a30780010381025101820200ff",
        "6020604a2020401fe0",
        "6001030251010200ff",
        "8301030251010200ff",
    ),
    (
        "P",
        _pdv(("transfer-syntax", _B)),
        "2b0aa00484025101820200ff",
        "804a2020401fe0",
        "800251010200ff",
        "840251010200ff",
    ),
    ("P", _pdv(("fixed", NULL)), "2b08a0028500820200ff", "a0401fe0", "a00200ff", "850200ff"),
    (
        "C",
        _text(("syntaxes", {"abstract": _A, "transfer": _B})),
        "3d10a00aa00880022a038102510182026869",
        "004540604a20204d0d20",
        "00022a03025101026869",
        "80022a03025101026869",
    ),
    ("C", _text(("fixed", NULL)), "3d08a002850082026869", "a04d0d20", "a0026869", "85026869"),
]


def _types() -> dict:
    return compile_module(_MODULE, "pdv").module.types


def _refused(call, *args, **named) -> str:
    try:
        got = call(*args, **named)
    except (Asn1Error, Asn1SemanticError) as refusal:
        return str(refusal)
    raise AssertionError(got)


def test_each_is_the_sequence_its_clause_gives():
    types = _types()
    for name, value, der, unaligned, aligned, coer in _WORKED:
        kind = types[name]
        assert violations(kind, value) == [], (name, value)
        assert encode_tlv(kind.encode(value)).hex() == der, (name, value)
        tlv = decode_one(bytes.fromhex(der))
        assert kind.decode(tlv, strictness=Strictness.DER) == value, (name, der)
        for variant, want in ((PerVariant.UNALIGNED, unaligned), (PerVariant.ALIGNED, aligned)):
            assert encode_per(kind, value, variant=variant).hex() == want, (name, value, variant)
            assert decode_per(bytes.fromhex(want), kind, variant=variant) == value, (name, want)
        for rules in OerRules:
            assert encode_oer(kind, value, rules=rules).hex() == coer, (name, value, rules)
            assert decode_oer(kind, bytes.fromhex(coer), rules=rules) == value, (name, coer)
        assert encoded_bits_fit(layout(kind, "coer"), bytes.fromhex(coer)), (name, value)


def test_the_text_rails_write_the_type_their_standard_names():
    """RFC 3641 3.15 to 3.17 and X.693 8.3.1 and 8.4.1 write CHARACTER STRING and EMBEDDED PDV as X.680's associated
    type and EXTERNAL as X.690 8.18.1's SEQUENCE, which are the types modelled. Both write a value in the open type of
    an EXTERNAL, and never the octets that are one (X.693 8.4.5), for which nothing there tells a type."""
    types = _types()
    for name, value, *_ in _WORKED:
        kind = types[name]
        single = value.get("encoding", ("", b""))[0] == "single-ASN1-type"
        for write, read, rules in (
            (encode_gser, decode_gser, ({},)),
            (encode_xer, decode_xer, tuple({"rules": of} for of in XerRules)),
        ):
            for of in rules:
                if single:
                    assert "&Type" in _refused(write, kind, value, **of), (name, of)
                else:
                    assert read(write(kind, value, **of), kind, **of) == value, (name, value, of)
    held = "<SEQUENCE><direct-reference>1.2.3</direct-reference><indirect-reference>5</indirect-reference><encoding>"
    held += "<arbitrary>101</arbitrary></encoding></SEQUENCE>"
    for name, value, text in (
        (
            "P",
            _pdv(("syntax", _C)),
            "<SEQUENCE><identification><syntax>1.2.840</syntax></identification><data-value>00FF</data-value></SEQUENCE>",
        ),
        (
            "E",
            {
                "direct-reference": _A,
                "indirect-reference": 5,
                "encoding": ("arbitrary", BitString(b"\xa0", 5)),
            },
            held,
        ),
    ):
        assert encode_xer(types[name], value).decode() == text, name
    value = held.replace(
        "arbitrary>101</arbitrary", "single-ASN1-type><INTEGER>7</INTEGER></single-ASN1-type"
    )
    assert "nothing here tells which type <INTEGER> has" in _refused(decode_xer, value, types["E"])
    digits = held.replace("arbitrary>101</arbitrary", "single-ASN1-type>020107</single-ASN1-type")
    for of in XerRules:
        assert "elements alone" in _refused(decode_xer, digits, types["E"], rules=of)


def test_a_value_is_the_same_one_through_json():
    """X.697 36, 37 and 39 write the types modelled too. An EXTERNAL's open type is one that nothing tells here,
    and JSON has no octets for it (41); and its data is in `arbitrary` only where it is no whole number of octets."""
    types = _types()
    for name, value, der, *_ in _WORKED:
        kind = types[name]
        if value.get("encoding", ("", b""))[0] == "single-ASN1-type":
            assert "41 encodes an open type AS" in _refused(encode_jer, kind, value), (name, value)
            continue
        text = tool.transcode(kind, bytes.fromhex(der), "der", "jer")
        assert text == encode_jer(kind, value) and decode_jer(text, kind) == value, (name, value)
        assert tool.transcode(kind, text, "jer", "der").hex() == der, (name, text)
    whole = bytes.fromhex("2807020105820200a0")  # 8 bits, which DER has in either alternative
    assert "X.691 29.7" in _refused(tool.transcode, types["E"], whole, "der", "jer")


def test_the_write_plan_has_the_two_that_hold_no_open_type():
    """Every candidate rule of a write plan writes the octets of its rail; C's emitter is held to these in
    `test_c_emit`, for one under a component's tag."""
    types = _types()
    for name, value, der, unaligned, aligned, coer in _WORKED:
        if name == "E":
            continue
        plan = compile_encode_plan(types[name], module="M", type_name=name)
        stream = flatten(plan, value)
        for rules, want in (
            (EmitRules.DER, der),
            (EmitRules.CANONICAL_PER_UNALIGNED, unaligned),
            (EmitRules.CANONICAL_PER_ALIGNED, aligned),
            (EmitRules.COER, coer),
            (EmitRules.JER, encode_jer(types[name], value).hex()),
        ):
            assert emit(plan, stream, rules=rules).hex() == want, (name, value, rules)


def test_the_name_is_the_types_under_any_tags():
    """`[1] IMPLICIT EXTERNAL` has no universal tag left, and was read as a SEQUENCE a module wrote: every rail below
    encoded it, and a constraint on an EMBEDDED PDV so tagged was dropped."""
    types = _types()
    names = {"E": "EXTERNAL", "P": "EMBEDDED PDV", "C": "CHARACTER STRING"}
    for name in ("E", "P", "C", "E1", "E2", "E3", "P1", "C1"):
        assert pdv.pdv_name(types[name]) == names[name[0]], name
    # not one of them: a SEQUENCE that reads like it, and INSTANCE OF, which has EXTERNAL's universal number
    other = compile_module(
        "M DEFINITIONS IMPLICIT TAGS ::= BEGIN T ::= [UNIVERSAL 11] SEQUENCE { identification [0] EXPLICIT CHOICE { "
        "syntaxes [0] SEQUENCE { abstract [0] OBJECT IDENTIFIER, transfer [1] OBJECT IDENTIFIER }, syntax [1] OBJECT "
        "IDENTIFIER, presentation-context-id [2] INTEGER, context-negotiation [3] SEQUENCE { presentation-context-id "
        "[0] INTEGER, transfer-syntax [1] OBJECT IDENTIFIER }, transfer-syntax [4] OBJECT IDENTIFIER, fixed [5] NULL }, "
        "data-value [2] OCTET STRING }\nI ::= INSTANCE OF TYPE-IDENTIFIER END",
        "like",
    ).module.types
    value = _pdv(("syntax", _C))
    assert encode_tlv(other["T"].encode(value)) == encode_tlv(types["P"].encode(value))
    assert pdv.pdv_name(other["T"]) is None and pdv.pdv_name(other["I"]) is None
    assert pdv.pdv_name(Sequence(tuple(list(pdv.EXTERNAL.components)), "Like")) is None


def test_a_plan_has_no_type_for_the_data_of_an_external():
    """Nor, to write, for its descriptor. A plan is data, and every rail that walks the type has each of the three."""
    types = _types()
    external = {"direct-reference": _A, "encoding": ("octet-aligned", b"")}
    values = {"E": external, "P": _pdv(("fixed", NULL)), "C": _text(("fixed", NULL))}
    values["S"] = {"e": external, "p": values["P"], "c": values["C"], "l": [external]}
    for name in ("E", "E1", "E2", "E3", "P", "P1", "C", "C1", "S"):
        kind, value = types[name], values[name[0]]
        said = pdv.pdv_name(kind) or "EXTERNAL"
        cgen.generate({name: kind}, [name], rules=[cgen.COER], prefix="t_")
        assert decode_oer(kind, encode_oer(kind, value)) == value, name
        assert decode_jer(encode_jer(kind, value), kind) == value, name
        assert decode_xer(encode_xer(kind, value), kind) == value, name
        if said != "EXTERNAL":
            compile_encode_plan(kind, module="M", type_name=name)
            compile_plan(kind, module="M", type_name=name)
            continue
        for compiled, why in (
            (compile_encode_plan, "the write plan has no leaf rule for universal tag 7"),
            (compile_plan, "41 encodes an open type AS its contained type"),
        ):
            refusal = _refused(compiled, kind, module="M", type_name=name)
            assert why in refusal, (name, refusal)


def _hold_externals(*rows) -> None:
    """Each of the `rows` has a value of EXTERNAL, the clause that refuses it, if one does, and the rules that take it
    all the same. A rule's writer and its reader say the same of a value, what a reader is given being the encoding
    of a SEQUENCE that a module writes alike, of which no clause asks it; and so does the C that is generated."""
    kind = _types()["E"]
    alike = replace(pdv.EXTERNAL, components=tuple(list(pdv.EXTERNAL.components)))
    compiled = [cgen.COER, cgen.UPER, cgen.APER, DER]
    run = _schema_codec(_MODULE, "E", compiled, [value for value, *_ in rows])
    for at, (value, clause, *taken) in enumerate(rows):
        octets = {}
        for rule in (*tool.RULE_NAMES, "gser"):
            way = "der" if rule == "ber" else rule
            write, read = tool.encode, tool.decode
            if rule == "gser":
                write = lambda of, given, _rule: encode_gser(of, given)  # noqa: E731
                read = lambda of, data, _rule: decode_gser(data, of)  # noqa: E731
            octets[rule] = data = write(alike, value, way)
            refused = bool(clause) and rule not in taken
            if refused:
                for said in (_refused(write, kind, value, way), _refused(read, kind, data, rule)):
                    assert clause in said, (rule, said)
            else:
                assert write(kind, value, way) == data and read(kind, data, rule) == value, rule
            if (
                rule != "gser"
            ):  # what a text rule read has the octets of DER in it, and the checker asks for DER
                own = tool.carrier(rule)
                found = violations(kind, value, own)
                assert bool(found) is (refused and ("8.18.4" in clause or not own.tlv)), (
                    rule,
                    found,
                )
        for rule in ("coer", "uper", "aper", "der", "der!") if run else ():  # there is a C compiler
            data = octets[rule.rstrip("!")].hex()
            wrote, back = run([f"enc {rule} {at}", f"dec {rule} {_ARENA} {data}"])
            if clause and rule.rstrip("!") not in taken:
                assert (wrote, back) == ("ERR 4", "ERR 3"), (rule, wrote, back)
            else:
                assert wrote == f"OK {data}" and back.endswith(f" {data}"), (rule, wrote, back)


def test_an_external_says_what_its_data_value_is():
    """X.690 8.18.4 and X.691 29.4: every identification gives a direct-reference, an indirect-reference or both. DER,
    PER and OER wrote and read an EXTERNAL with neither, which says nothing of its data."""
    types = _types()
    bare = {"encoding": ("octet-aligned", b"")}
    for name in ("E", "E1", "E2", "E3"):
        found = violations(types[name], bare)
        assert len(found) == 1 and "8.18.4" in str(found[0]), (name, found)
        assert violations(types[name], bare | {"indirect-reference": 1}) == []
    five = {"encoding": ("arbitrary", BitString(b"\xa0", 5))}
    _hold_externals(
        (bare, "X.690 8.18.4"),
        ({"data-value-descriptor": "x", **five}, "X.690 8.18.4"),
        ({"direct-reference": _A, "indirect-reference": 5, **five}, ""),
    )


def test_whole_octets_are_octet_aligned_but_where_a_sender_may_choose():
    """X.691 29.7, X.696 26.2 and X.697 37.2: data that is a whole number of octets, none among them, is not in
    `arbitrary`, where PER and OER wrote and read it. X.690 8.18.6 and 8.18.7 let the sender choose, and clause 11 does
    not take that from DER; RFC 3641 3.17 has X.690's type."""
    _hold_externals(
        *(
            (
                {"direct-reference": _A, "encoding": ("arbitrary", BitString(octets, 0))},
                "X.691 29.7",
            )
            + ("der", "ber", "gser")
            for octets in (b"\xa0", b"", b"\xa0\xb0")
        )
    )
    kind, held = _types()["E"], set()
    for seed in range(200):  # the generator gives what every rule writes
        value = random_value(kind, seed)
        assert pdv.external_violation(kind, value) is None, (seed, value)
        held.add(value["encoding"][0])
    assert held == {"single-ASN1-type", "octet-aligned", "arbitrary"}


def test_what_the_notation_can_say_of_them_that_is_not_modelled_is_refused():
    """X.691 10.3.15: an inner type constraint that fixes `identification` leaves PER only the data value. The parser
    dropped every constraint made of component lists, as no other type that takes one has a visible constraint."""
    fixed = "(WITH COMPONENTS {..., identification (WITH COMPONENTS {fixed PRESENT})})"
    words = "can fix its identification"
    for text, said in (
        (f"T ::= EMBEDDED PDV {fixed}", words),
        (f"T ::= [1] EMBEDDED PDV {fixed}", words),
        (f"T ::= CHARACTER STRING {fixed}", words),
        (f"T ::= SEQUENCE {{ a [0] P {fixed} }} P ::= [5] CHARACTER STRING", words),
        (f"T ::= SEQUENCE OF P {fixed} P ::= EMBEDDED PDV", words),
        (f"T EMBEDDED PDV ::= {{ {fixed[1:-1]} }}", words),
        (f"T ::= EMBEDDED PDV (ALL EXCEPT {fixed[1:-1]})", words),
        (f"Q {{X}} ::= SEQUENCE {{ x X {fixed} }} T ::= Q {{ EMBEDDED PDV }}", words),
        ("T ::= SEQUENCE { COMPONENTS OF EXTERNAL }", "a SEQUENCE or SET type is needed here"),
        ("T ::= SEQUENCE { COMPONENTS OF E } E ::= [1] EXTERNAL", "needs a SEQUENCE type"),
        (
            "T ::= SEQUENCE { a E DEFAULT {identification syntax : {1 2 3}, data-value '00'H} } "
            "E ::= [1] EXTERNAL",
            "EXTERNAL",
        ),
    ):
        module = f"M DEFINITIONS IMPLICIT TAGS ::= BEGIN {text} END"
        refusal = _refused(compile_module, module, "x")
        assert said in refusal, (text, refusal)
    # a comment on one, and any constraint on an EXTERNAL, whose encoding none changes
    for text, name in (
        ("T ::= EMBEDDED PDV (CONSTRAINED BY {})", "EMBEDDED PDV"),
        ("T ::= EXTERNAL (WITH COMPONENTS {..., data-value-descriptor ABSENT})", "EXTERNAL"),
    ):
        module = f"M DEFINITIONS IMPLICIT TAGS ::= BEGIN {text} END"
        assert pdv.pdv_name(compile_module(module, "x").module.types["T"]) == name, text


def test_a_component_list_on_any_other_type_says_nothing_about_its_encoding():
    """X.691 10.3.18 and 10.3.22: not even that an earlier constraint's extensibility is gone."""
    listed = "(WITH COMPONENTS {..., a (1..5)})"
    for text in (
        f"T ::= SEQUENCE {{ a INTEGER (0..9), ... }} {listed}",
        f"T ::= Ua {listed} Ua ::= SEQUENCE {{ a INTEGER (0..9), ... }}",
        f"T ::= Ua ({listed[1:-1]} | WITH COMPONENTS {{a (7)}}) Ua ::= SEQUENCE {{ a INTEGER (0..9), ... }}",
        f"T Ua ::= {{ {listed[1:-1]} }} Ua ::= SEQUENCE {{ a INTEGER (0..9), ... }}",
    ):
        kind = compile_module(f"M DEFINITIONS ::= BEGIN {text} END", "x").module.types["T"]
        assert encode_per(kind, {"a": 3}).hex() == "18", text
    # on a type still being built, which it is on once that is there
    kind = compile_module(
        f"M DEFINITIONS ::= BEGIN T ::= SEQUENCE {{ a INTEGER (0..9), t T {listed} OPTIONAL }} END",
        "x",
    ).module.types["T"]
    assert str(kind.components[1].type.resolved().constraint) == "(WITH COMPONENTS {..., a (1..5)})"
    assert encode_per(kind, {"a": 3, "t": {"a": 4}}).hex() == "9900"  # 1 0011, 0 0100
