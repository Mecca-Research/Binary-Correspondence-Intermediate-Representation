"""IF-6: a generated codec in the artifact path (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-6).

K_BCIR's encoding selection chooses a RULE; a deployment may execute it with a codec cgen
generated for the schema. `bcir.asn1.realization` records such a codec -- its source digest, and
its object digest with the toolchain that built it -- and `certified.select_certified` names it
in the selection certificate, which a replay checks by regenerating (and, on that toolchain,
rebuilding) it. The certificate field is additive: one that names no codec digests as before.

The gate's other half -- generated and interpreted codecs agreeing byte for byte for every corpus
module and rule -- is in `test_asn1_random_values`'s cgen differential, which drives
`runtime/c/bcir_emit.c` over the same values and compares the two C rails directly.

`tools/testing/faults/if6.json` breaks each rule.
"""

from __future__ import annotations

import json

from bcir.asn1.certified import build_table, select_certified
from bcir.asn1.codec import Asn1Error
from bcir.asn1.realization import (
    GENERATED_RULES,
    Realization,
    from_dict,
    generated,
    replay,
)
from bcir.asn1.selection import Objective
from bcir.frontends.asn1 import compile_module

_SRC = """R DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Request ::= SEQUENCE { requestId INTEGER (0..65535), channel INTEGER (0..255) }
END
"""
_VALUE = {"requestId": 42, "channel": 7}


def _types(src: str = _SRC) -> dict:
    return compile_module(src, "r.asn1").module.types


#: what `check_tests.py --require` asks of this module: without a compiler the replay's object
#: half is not examined, and a fault run exits 2 rather than pass over it (if6.json)
_CC = __import__("bcir.toolchain", fromlist=["host_c_compiler"]).host_c_compiler()


def _cc():
    return _CC


def test_a_certificate_names_the_generated_codec_that_runs_the_chosen_rule():
    """The roadmap's worked example: `{42, 7}` is smallest under COER (3 octets), so a wire-size
    selection chooses COER, and with COER's generated codec filed under it the certificate names
    that codec -- the same decision as without one, now saying what executes it."""
    types = _types()
    kind = types["Request"]
    table = build_table(kind, _VALUE, target="host", cal_gen=1)
    plain = select_certified(kind, _VALUE, table, objective=Objective.WIRE_SIZE)
    codecs = {name: generated(types, ["Request"], name) for name in GENERATED_RULES}
    named = select_certified(
        kind, _VALUE, table, objective=Objective.WIRE_SIZE, realizations=codecs
    )
    assert plain.selected == named.selected and plain.selected in GENERATED_RULES, plain.selected
    assert plain.realization is None and named.realization is not None
    record = named.realized_by()
    assert record == codecs[named.selected] and record.rule == GENERATED_RULES[named.selected]
    assert json.loads(named.serialize())["realization"] == named.realization
    # what a realization records is checked, not trusted: one filed under another candidate
    wrong = {plain.selected: codecs["DER" if plain.selected != "DER" else "COER"]}
    try:
        select_certified(kind, _VALUE, table, objective=Objective.WIRE_SIZE, realizations=wrong)
    except Asn1Error as exc:
        assert "filed under" in str(exc), exc
    else:
        raise AssertionError("a realization of another candidate was certified")


def test_a_certificate_naming_no_codec_digests_as_it_always_did():
    """The field is additive: a certificate without a realization serializes without the key,
    so every certificate issued before IF-6 keeps its digest."""
    types = _types()
    kind = types["Request"]
    table = build_table(kind, _VALUE, target="host", cal_gen=1)
    plain = select_certified(kind, _VALUE, table, objective=Objective.WIRE_SIZE)
    assert "realization" not in json.loads(plain.serialize())
    assert plain.realized_by() is None


def test_a_certificate_naming_a_generated_codec_replays():
    """A replay regenerates the named codec and checks its schema and source digests, and -- on
    the toolchain that built it -- its object digest. A changed schema, a changed source digest
    or a changed object is caught; another toolchain answers 'not replayable here' (None), never
    a pass or a failure."""
    types = _types()
    cc = _cc()
    codec = generated(types, ["Request"], "COER", cc=cc)
    verdict = replay(codec, types, cc=cc)
    assert verdict.schema and verdict.source and verdict.holds, verdict
    if cc is not None:
        assert codec.object_digest and codec.toolchain and verdict.object is True, verdict
        other = Realization(**{**codec.as_dict(), "toolchain": "another compiler 1.0"})
        assert replay(other, types, cc=cc).object is None
        forged = Realization(**{**codec.as_dict(), "object_digest": "0" * 64})
        assert replay(forged, types, cc=cc).object is False
        assert not replay(forged, types, cc=cc).holds
    changed = _types(_SRC.replace("(0..255)", "(0..256)"))
    after = replay(codec, changed)
    assert not after.schema and not after.source and not after.holds, after
    tampered = Realization(**{**codec.as_dict(), "source_digest": "f" * 64})
    assert not replay(tampered, types).source
    assert not replay(codec, {}).holds  # the roots are gone


def test_a_realization_read_back_is_refused_when_its_version_or_kind_is_not_this_ones():
    codec = generated(_types(), ["Request"], "DER")
    assert from_dict(json.loads(json.dumps(codec.as_dict()))) == codec
    for change in ({"version": 2}, {"kind": "plan"}):
        try:
            from_dict({**codec.as_dict(), **change})
        except Asn1Error:
            continue
        raise AssertionError(f"a realization record with {change} was read")


def test_only_a_rule_cgen_builds_has_a_generated_realization():
    """JER and the BASIC rules have no generated codec; asking for one is refused by name."""
    for candidate in ("JER-BCIR-CANONICAL", "BER", "BASIC-OER"):
        try:
            generated(_types(), ["Request"], candidate)
        except Asn1Error as exc:
            assert "no generated codec" in str(exc), exc
            continue
        raise AssertionError(f"{candidate} was realized")
    assert set(GENERATED_RULES) == {
        "DER",
        "COER",
        "CANONICAL-PER-UNALIGNED",
        "CANONICAL-PER-ALIGNED",
    }


def test_the_source_digest_covers_the_runtime_units_a_codec_links():
    """A DER codec links runtime/c's X.690 walker (`bcir_asn1.c`); its source digest covers that
    unit too, so a changed walker is a changed codec."""
    codec = generated(_types(), ["Request"], "DER")
    assert codec.links == ("bcir_asn1.c",), codec.links
    import bcir.asn1.realization as realization

    saved = realization._read_runtime
    realization._read_runtime = lambda unit: saved(unit) + "/* changed */"
    try:
        assert not replay(codec, _types()).source
    finally:
        realization._read_runtime = saved
