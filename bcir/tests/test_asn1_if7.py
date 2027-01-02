"""IF-7: tooling (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-7).

IF-7a: `tools/asn1/cli.py` -- transcode, validate and layout over every rule BCIR builds
(`bcir.asn1.tool`) -- and the bit-layout report (`bcir.asn1.layout`), which a selection
certificate carries for the rule it selected. The gate: the CLI transcodes every built rule pair
over the corpus (every source rule's octets of every corpus type's value into every target rule,
canonical targets octet for octet, the BASIC ones to the same value as canonical DER says), and
every encoding of every corpus value lies inside its layout's bounds under UPER, APER and COER,
exactly where the type is fixed-size.

The transcode gate found an oracle defect: an open type a reader resolved (`Contained(NULL)`)
was not its DEFAULT's octets (`05 00`) to `holds_default`, so DER wrote an `RSAES-OAEP-params`
`hashFunc` equal to its DEFAULT (X.690 11.5) -- DER its own strict decoder refused.

`tools/testing/faults/if7.json` breaks each rule.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from bcir.asn1 import tool
from bcir.asn1.codec import NULL, Asn1Error, Oid
from bcir.asn1.layout import encoded_bits_fit, layout
from bcir.frontends.asn1 import compile_module

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CLI = os.path.join(_ROOT, "tools", "asn1", "cli.py")
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

_SRC = """R DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Request ::= SEQUENCE { requestId INTEGER (0..65535), channel INTEGER (0..255) }
Fixed ::= SEQUENCE { a INTEGER (0..7), b BOOLEAN, c OCTET STRING (SIZE (4)) }
Alike ::= IA5String (SIZE (5)) (FROM ("x"))
END
"""


def _reference(kind, value):
    """`value` as a decoder hands it over -- its open types the contained values a table
    resolves, its DEFAULTs filled in -- the form every rule writes the same abstract value from."""
    from bcir.asn1.schema import DER, as_contained

    return as_contained(kind, tool.decode(kind, tool.encode(kind, value, "der"), "der"), DER)


def test_the_cli_transcodes_every_built_rule_pair_over_the_corpus():
    """Every corpus type's generated value, written under each rule, transcoded into every other:
    a canonical target writes exactly the octets it writes for the value itself, a BASIC one the
    same value (as canonical DER, which has one spelling per value, says). On the quick tier one
    source rule per type, in rotation, so every rule is a source; on the thorough tier every pair."""
    from bcir.asn1.generate import random_value
    from bcir.tests.test_asn1_random_values import _corpus

    writers = [r for r in tool.RULE_NAMES if r != "ber"]
    pairs, bad, sources_seen = 0, [], set()
    for index, (key, name, kind) in enumerate(_corpus()):
        try:
            value = _reference(kind, random_value(kind, 0))
        except Asn1Error:
            continue
        octets = {}
        for rule in writers:
            try:
                octets[rule] = tool.encode(kind, value, rule)
            except Asn1Error:
                pass
        sources = list(octets) + (["ber"] if "der" in octets else [])
        if not _THOROUGH and sources:
            sources = [sources[index % len(sources)]]
        for source in sources:
            sources_seen.add(source)
            data = octets["der" if source == "ber" else source]
            for target, want in octets.items():
                pairs += 1
                got = tool.transcode(kind, data, source, target)
                if got == want:
                    continue
                canonical = tool._rule(target)[2]
                if canonical or tool.transcode(kind, got, target, "der") != octets["der"]:
                    bad.append((key, name, source, target))
    assert not bad, bad[:5]
    assert sources_seen == set(tool.RULE_NAMES), sources_seen
    assert pairs >= 5000, pairs


def test_every_corpus_encoding_lies_inside_its_layout():
    """The report's bounds are sound: every generated value of every corpus type, under UPER,
    APER and COER, encodes to a length inside its root row's [min, max] -- to exactly its length
    where the type is fixed-size."""
    from bcir.asn1.generate import random_value
    from bcir.tests.test_asn1_random_values import _corpus

    checked, exact, bad = 0, 0, []
    for key, name, kind in _corpus():
        for rule in ("uper", "aper", "coer"):
            report = layout(kind, rule, name)
            for seed in range(2):
                try:
                    octets = tool.encode(kind, random_value(kind, seed), rule)
                except Asn1Error:
                    continue
                checked += 1
                exact += report.min_bits == report.max_bits
                if not encoded_bits_fit(report, octets):
                    bad.append((key, name, rule, len(octets), report.min_bits, report.max_bits))
    assert not bad, bad[:5]
    assert checked >= 3000 and exact >= 50, (checked, exact)


def test_a_layout_names_each_fields_form_and_extent():
    """A fixed SEQUENCE laid out: UPER's 3 + 1 + 32 bits exactly, APER's the same plus at most an
    octet's alignment before the 4-octet string (X.691 17.6), COER's 1 + 1 + 4 octets."""
    types = compile_module(_SRC, "r.asn1").module.types
    uper = layout(types["Fixed"], "uper", "Fixed")
    assert (uper.min_bits, uper.max_bits) == (36, 36)
    assert [(r.path, r.min_bits, r.max_bits) for r in uper.rows] == [
        ("Fixed", 36, 36), ("Fixed.a", 3, 3), ("Fixed.b", 1, 1), ("Fixed.c", 32, 32)
    ]  # fmt: skip
    aper = layout(types["Fixed"], "aper", "Fixed")
    assert (aper.min_bits, aper.max_bits) == (36, 43)
    coer = layout(types["Fixed"], "coer", "Fixed")
    assert (coer.min_bits, coer.max_bits) == (48, 48)
    assert "13.2.6" in uper.rows[1].form and "X.696 9" in coer.rows[2].form
    alike = [layout(types["Alike"], rule, "Alike") for rule in ("uper", "aper")]
    assert [(r.min_bits, r.max_bits) for r in alike] == [(0, 0), (5, 5)], alike  # X.691 30.5.2
    assert "Fixed.c" in uper.text() or "c " in uper.text()
    try:
        layout(types["Fixed"], "der", "Fixed")
    except Asn1Error as exc:
        assert "self-describing" in str(exc), exc
    else:
        raise AssertionError("DER was laid out")


def test_the_certificate_carries_the_layout_of_the_rule_it_selected():
    """`{42, 7}` takes 3 octets under UPER and COER alike, so a wire-size certificate selects the
    first of the two its tie-break orders, and with `layout=True` carries that rule's report for
    the type; without it, the certificate is as before. A rule with no report (DER) carries none."""
    from bcir.asn1.certified import build_table, select_certified
    from bcir.asn1.layout import LAYOUT_RULES
    from bcir.asn1.layout import layout as layout_of
    from bcir.asn1.selection import Objective

    types = compile_module(_SRC, "r.asn1").module.types
    kind = types["Request"]
    value = {"requestId": 42, "channel": 7}
    table = build_table(kind, value, target="host", cal_gen=1)
    plain = select_certified(kind, value, table, objective=Objective.WIRE_SIZE)
    laid = select_certified(kind, value, table, objective=Objective.WIRE_SIZE, layout=True)
    rule = {name: key for key, name in LAYOUT_RULES.items()}[laid.selected]
    assert plain.selected == laid.selected, (plain.selected, laid.selected)
    assert plain.layout is None and "layout" not in json.loads(plain.serialize())
    assert laid.layout == layout_of(kind, rule).serialize()
    none = select_certified(kind, value, table, objective=Objective.NONE, layout=True)
    assert none.selected == "DER" and none.layout is None, none.selected
    assert json.loads(laid.layout)["rows"][0]["min_bits"] == 24


def test_validate_reports_a_refusal_and_a_value_outside_its_constraints():
    """A value DER decodes but whose `channel` is past `(0..255)` is invalid by the constraint
    checker, by name; octets no rule reads are invalid by the decoder's refusal; a second spelling
    is refused by a canonical rule's strict decoder and read by its BASIC sibling."""
    types = compile_module(_SRC, "r.asn1").module.types
    kind = types["Request"]
    good = bytes.fromhex("30068001" + "2a" + "810107")
    assert tool.validate(kind, good, "der").valid
    outside = bytes.fromhex("3007800" + "12a" + "81020100")  # channel 256
    verdict = tool.validate(kind, outside, "der")
    assert not verdict.valid and verdict.error is None and verdict.violations, verdict
    broken = tool.validate(kind, bytes.fromhex("3006800101"), "der")
    assert not broken.valid and broken.error, broken
    loose = bytes.fromhex("308006800" + "12a" + "8101070000")  # indefinite length: BER only
    assert not tool.validate(kind, loose.replace(b"\x06\x80", b"\x80"), "der").valid
    assert tool.validate(kind, bytes.fromhex("3080800" + "12a" + "8101070000"), "ber").valid


def test_a_document_of_xer_is_named_as_the_type_is_and_no_other_encoding_moves():
    """X.693 8.3.1: the element of a document has the name of the type, which nothing but the caller knows. Without it
    that is the name of the built-in type, and no other rule has a place for it."""
    kind = compile_module(_SRC, "r.asn1").module.types["Request"]
    value = {"requestId": 42, "channel": 7}
    inside = "<requestId>42</requestId><channel>7</channel>"
    named, bare = (f"<{name}>{inside}</{name}>".encode() for name in ("Request", "SEQUENCE"))
    der = tool.encode(kind, value, "der")
    for rule in tool.RULE_NAMES:
        if rule == "ber":
            continue
        text = tool.encode(kind, value, rule, "Request")
        plain = tool.encode(kind, value, rule)
        assert (text, plain) == ((named, bare) if rule in ("cxer", "xer") else (plain, plain)), rule
        assert tool.decode(kind, text, rule, "Request") == value, rule
        assert tool.transcode(kind, der, "der", rule, "Request") == text, rule
        assert tool.transcode(kind, text, rule, "der", "Request") == der, rule
        assert tool.transcode(kind, plain, rule, "der") == der, rule
        assert tool.validate(kind, text, rule, "Request").valid, rule
        if text != plain:
            for data, name, said in ((text, None, "<SEQUENCE>"), (plain, "Request", "<Request>")):
                verdict = tool.validate(kind, data, rule, name)
                assert not verdict.valid and f"and not {said}" in verdict.error, verdict


def _cli(*args, data: bytes = b"") -> tuple[int, str, str]:
    done = subprocess.run(
        [sys.executable, _CLI, *args], input=data, capture_output=True, timeout=300
    )
    return done.returncode, done.stdout.decode(), done.stderr.decode()


def test_the_cli_answers_each_request_with_a_verdict(tmp_path=None):
    """The command line: transcode (DER to COER to CJER), validate (0 valid, 1 not), layout, the
    rules; a module that does not compile, an unknown type or a decode-only target exit 2."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        module = os.path.join(tmp, "r.asn1")
        with open(module, "w") as f:
            f.write(_SRC)
        der = "300680012a810107"
        code, out, _err = _cli("transcode", "-m", module, "-t", "Request", "--from", "der",
                               "--to", "coer", "--hex", data=der.encode())  # fmt: skip
        assert (code, out.strip()) == (0, "002a07"), (code, out)
        code, out, _err = _cli("transcode", "-m", module, "-t", "Request", "--from", "coer",
                               "--to", "cjer", data=bytes.fromhex("002a07"))  # fmt: skip
        assert code == 0 and json.loads(out) == {"requestId": 42, "channel": 7}, (code, out)
        document = b"<Request><requestId>42</requestId><channel>7</channel></Request>"
        code, out, _err = _cli("transcode", "-m", module, "-t", "Request", "--from", "xer",
                               "--to", "cxer", data=b" " + document)  # fmt: skip
        assert (code, out.encode()) == (0, document), (code, out)
        code, out, _err = _cli("validate", "-m", module, "-t", "Request", "--rule", "cxer",
                               data=document)  # fmt: skip
        assert code == 0 and json.loads(out)["valid"], out
        code, out, _err = _cli("validate", "-m", module, "-t", "Request", "--rule", "der",
                               "--hex", data=der.encode())  # fmt: skip
        assert code == 0 and json.loads(out)["valid"], out
        code, out, _err = _cli("validate", "-m", module, "-t", "Request", "--rule", "der",
                               "--hex", data=b"3006800101")  # fmt: skip
        assert code == 1 and not json.loads(out)["valid"], out
        code, out, _err = _cli("layout", "-m", module, "-t", "Fixed", "--rule", "uper")
        assert code == 0 and "Fixed" in out and "36" in out, out
        code, out, _err = _cli("rules")
        assert code == 0 and out.split() == list(tool.RULE_NAMES), out
        assert _cli("layout", "-m", module, "-t", "Nope", "--rule", "uper")[0] == 2
        assert _cli("transcode", "-m", module, "-t", "Request", "--from", "der", "--to", "ber",
                    "--hex", data=der.encode())[0] == 2  # fmt: skip
        assert _cli("transcode", "-m", module, "-t", "Request", "--from", "der", "--to", "coer",
                    "--hex", data=b"zz")[0] == 2  # fmt: skip
        assert _cli("transcode", "-m", module, "-t", "Request", "--from", "der", "--to", "coer",
                    "--hex", data=b"3006800101")[0] == 1  # fmt: skip
        broken = os.path.join(tmp, "broken.asn1")
        with open(broken, "w") as f:
            f.write("R DEFINITIONS ::= BEGIN X ::= END")
        assert _cli("layout", "-m", broken, "-t", "X", "--rule", "uper")[0] == 2


_OAEP_SRC = """P DEFINITIONS IMPLICIT TAGS ::= BEGIN
ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }
Hashes ALG ::= { { ID { 1 3 14 3 2 26 } TYPE NULL } | { ID { 2 16 840 1 101 3 4 2 1 } TYPE NULL } }
AlgId ::= SEQUENCE { algorithm ALG.&id ({Hashes}), parameters ALG.&Type ({Hashes}{@algorithm}) OPTIONAL }
sha1 AlgId ::= { algorithm { 1 3 14 3 2 26 }, parameters NULL : NULL }
Params ::= SEQUENCE { hashFunc [0] AlgId DEFAULT sha1, label [1] OCTET STRING OPTIONAL }
END
"""


def test_a_default_is_left_out_whichever_spelling_its_open_type_takes():
    """`hashFunc` equal to its DEFAULT, its parameters spelled as a reader that resolved them
    hands them over (`Contained(NULL)`) or as the DEFAULT's octets: either way DER leaves it out
    (X.690 11.5), and the strict decoder reads the result."""
    from bcir.asn1.schema import Contained, Module

    module = Module("P", (), compile_module(_OAEP_SRC, "p.asn1").module.types)
    sha1 = Oid((1, 3, 14, 3, 2, 26))
    for parameters in (Contained(NULL), b"\x05\x00"):
        value = {"hashFunc": {"algorithm": sha1, "parameters": parameters}, "label": b"x"}
        octets = module.encode("Params", value)
        assert octets.hex() == "3003810178", (parameters, octets.hex())
        module.decode("Params", octets)


# --- IF-7b: the security-regression corpus ---------------------------------------------------------


def _regression():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "bcir_security_regression", os.path.join(_ROOT, "tools", "c", "security_regression.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass in it looks its own module up there
    spec.loader.exec_module(module)
    return module


def test_each_security_regression_case_holds_and_fails_on_its_pre_fix_code():
    """runtime/c/security-regression/: the four defects the August 2026 sweep fixed -- a mid-octet
    string reported at the octet holding it, 16.6's short string refused in ALIGNED PER, the
    length determinant blind to 64K, a write past `fields_hex` -- each built from its manifest
    unit's own closure under ASan and UBSan, passing on today's code and failing on its pre-fix
    code."""
    gate = _regression()
    if gate.compiler() is None:
        return  # no compiler links a sanitized program here; CI's runners do
    cases = gate.load_cases()
    assert {c["case"] for c in cases} == {
        "per-plan-mid-octet-offset",
        "per-plan-aligned-short-string",
        "per-plan-64k-length",
        "bench-fields-hex-overflow",
    }
    assert {c["class"] for c in cases} == {"silent corruption", "false rejection", "memory safety"}
    assert gate.check() == []


def test_the_regression_gate_refuses_a_case_that_tests_nothing():
    """A case its pre-fix code also passes records nothing, and one whose pre-fix edit no longer
    applies to the source has drifted from the defect: the gate reports both by name."""
    gate = _regression()
    if gate.compiler() is None:
        return
    real = next(c for c in gate.load_cases() if c["case"] == "per-plan-64k-length")
    vacuous = {
        **real,
        "case": "vacuous",
        "pre_fix": {**real["pre_fix"], "new": real["pre_fix"]["old"]},
    }
    drifted = {**real, "case": "drifted", "pre_fix": {**real["pre_fix"], "old": "no such text\n"}}
    saved = gate.load_cases
    gate.load_cases = lambda only=None: [vacuous, drifted]
    try:
        findings = gate.check()
    finally:
        gate.load_cases = saved
    assert len(findings) == 1 and findings[0].startswith("vacuous: its pre-fix code passes"), (
        findings
    )
    assert gate.run_case(drifted, pre_fix=True).detail.startswith(
        "the pre-fix edit no longer applies"
    )
