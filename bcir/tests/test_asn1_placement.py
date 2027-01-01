"""Where each encoding rule fits (`bcir/asn1/placement.py`): the law of it, and each verdict.

What a boundary requires decides first, and the octets decide among the rules that are left. These tests hold the
law on every boundary, pin each verdict with the reason that it names, and hold the numbers to the oracle's own
encoders and to the layout report. `test_asn1_placement_record.py` holds the committed record and the generated C.
"""

from __future__ import annotations

import dataclasses
import json

from bcir.asn1 import placement, tool
from bcir.asn1.layout import LAYOUT_RULES, encoded_bits_fit, layout
from bcir.asn1.selection import SELECTABLE
from bcir.asn1.tags import Asn1Error

_UPER, _APER = "CANONICAL-PER-UNALIGNED", "CANONICAL-PER-ALIGNED"

#: Each boundary's rule, and how far the verdict reaches.
_VERDICTS = {
    "device-layout": (None, "no rule"),
    "ring-record": ("COER", "requirement"),
    "ipc-control": ("COER", "requirement"),
    "device-message": (_UPER, "tape"),
    "signed-artifact": ("DER", "no budget"),
    "authoring": ("JER-BCIR-CANONICAL", "requirement"),
    "token-hot": (None, "no rule"),
    "token-store": (_UPER, "every value"),
    "token-store-wide": (_UPER, "tape"),
    "example-record": (_UPER, "tape"),
    "telemetry-sample": ("COER", "requirement"),
}


def test_the_candidates_are_the_rules_that_may_be_selected():
    assert [row[0] for row in placement.RULES] == [c.name for c in SELECTABLE]
    assert {row[1] for row in placement.RULES} <= set(tool.RULE_NAMES)
    for name, _tool, report, generated in placement.RULES:
        assert report is None or LAYOUT_RULES[report] == name
        assert generated is None or generated in ("der", "uper", "aper", "coer")
    # a rule's encodings are `tool.py`'s under the name that the row has for it
    kind, value = placement.types()["Sample"], placement._values("Sample", 2)[1]
    for name, in_tool, _report, _generated in placement.RULES:
        assert placement.encodings("Sample", 2, name)[1] == tool.encode(kind, value, in_tool)


def test_a_rule_that_lacks_what_a_boundary_requires_is_never_placed():
    assert {b.name for b in placement.BOUNDARIES} == set(_VERDICTS)
    for one in placement.BOUNDARIES:
        placed = placement.place(one)
        for rule, *_ in placement.RULES:
            has = placement.properties(one.root, rule)
            assert set(has) == set(placement.PROPERTIES)
            assert (rule in placed.admissible) == all(has[p] for p in one.requires), (
                one.name,
                rule,
            )
        assert placed.rule is None or placed.rule in placed.admissible
        assert (placed.rule is None) == (not placed.admissible) == bool(one.otherwise)
        assert placed.decided in placement.DECIDED
    # the smallest rule is not placed where it lacks a property: APER has the fewest octets of a control record
    control = placement.boundary("ipc-control")
    totals = {
        r: sum(map(len, placement.encodings(control.root, control.count, r)))
        for r, *_ in placement.RULES
    }
    assert min(totals, key=totals.get) == _APER and placement.place(control).rule == "COER"
    assert not placement.properties(control.root, _APER)["octet-fields"]
    # a boundary that requires what no rule has is placed with none, and a property that is none is refused
    ring = placement.boundary("ring-record")
    nothing = dataclasses.replace(ring, requires=(*ring.requires, "host-words"))
    assert placement.place(nothing) == placement.Placement("ring-record", (), None, "no rule")
    try:
        placement.place(dataclasses.replace(ring, requires=("fast",)))
    except Asn1Error as exc:
        assert "requires 'fast', which is no property" in str(exc)
    else:
        raise AssertionError("a property that is none was required")
    try:
        placement.boundary("nowhere")
    except Asn1Error as exc:
        assert "no boundary is called 'nowhere'" in str(exc)
    else:
        raise AssertionError("a boundary that is none was found")


def test_each_boundary_has_the_rule_that_its_requirements_leave():
    for one in placement.BOUNDARIES:
        placed = placement.place(one)
        assert (placed.rule, placed.decided) == _VERDICTS[one.name], one.name
    # what is short of nothing keeps DER, also where another rule is left and is smaller or larger
    signed = placement.boundary("signed-artifact")
    assert placement.place(signed).admissible == ("DER", "JER-BCIR-CANONICAL")
    by_octets = dataclasses.replace(signed, objective="octets")
    assert placement.place(by_octets).rule == "DER" and placement.place(by_octets).decided == "tape"
    # the properties that the verdicts turn on
    has = placement.properties
    assert has("RingRecord", "COER")["fixed-size"] and has("RingRecord", _UPER)["fixed-size"]
    assert not has("RingRecord", _APER)["fixed-size"] and not has("RingRecord", "DER")["fixed-size"]
    assert has("Control", "COER")["bounded"] and not has("Control", "COER")["fixed-size"]
    assert not has("Manifest", "COER")["bounded"] and has("Manifest", "DER")["self-delimiting"]
    assert has("Shard12", "COER")["fixed-size"] and has("Shard12", _UPER)["fixed-size"]
    assert (
        not has("Sample", "JER-BCIR-CANONICAL")["generated-c"]
        and has("Sample", "DER")["generated-c"]
    )
    assert not any(has(b.root, r)[p] for b in placement.BOUNDARIES for r, *_ in placement.RULES
                   for p in ("given-layout", "host-words"))  # fmt: skip


def test_what_the_report_proves_is_told_apart_from_what_a_tape_shows():
    types = placement.types()
    # a shard of 12-bit tokens: UPER's longest encoding is shorter than any other rule's shortest
    kind = types["Shard12"]
    for tokens in ([0] * 4096, [4095] * 4096, list(range(4096))):
        sizes = {rule: len(tool.encode(kind, tokens, rule)) for rule in ("uper", "aper", "coer")}
        assert sizes == {"uper": 6144, "aper": 8192, "coer": 8195}
    # a shard of 17-bit tokens: APER is shorter where the tokens are small, so only the tape decides
    kind = types["Shard17"]
    small, large = [0] * 4096, [99999] * 4096
    assert len(tool.encode(kind, small, "aper")) < len(tool.encode(kind, small, "uper")) == 8704
    assert len(tool.encode(kind, large, "aper")) > len(tool.encode(kind, large, "uper")) == 8704
    # with equal octets the order of the candidates decides, and the verdict says that it took the tape
    example = placement.boundary("example-record")
    totals = {
        r: sum(map(len, placement.encodings(example.root, example.count, r)))
        for r in (_UPER, _APER)
    }
    assert totals[_UPER] == totals[_APER] and placement.place(example).decided == "tape"


def test_the_octets_are_the_oracles_and_lie_within_the_report():
    types = placement.types()
    for one in placement.BOUNDARIES:
        values = placement.tape(one)
        assert len(values) == one.count and placement.tape(one) is values
        for name, in_tool, report, _generated in placement.RULES:
            written = placement.encodings(one.root, one.count, name)
            assert written is not None and len(written) == one.count
            for i in (0, one.count // 2, one.count - 1):
                assert written[i] == tool.encode(types[one.root], values[i], in_tool)
                assert tool.decode(types[one.root], written[i], in_tool) is not None
            if report is not None:
                laid = layout(types[one.root], report, one.root)
                assert all(encoded_bits_fit(laid, octets) for octets in written), (one.name, name)


def test_no_fixed_rule_writes_a_layout_that_is_given():
    header = placement.boundary("device-layout")
    assert placement.matches(header) == {rule: 0 for rule, *_ in placement.RULES}
    assert placement.matches(placement.boundary("ring-record")) == {}
    # UPER comes nearest: without options its numbers are the header's own bits, and then it writes a length
    plain = 0
    for value, uper in zip(
        placement.tape(header), placement.encodings(header.root, header.count, _UPER)
    ):
        given = placement._given(value)
        assert len(given) == 20 + len(value["options"])
        assert int.from_bytes(given[10:12], "big") == value["checksum"]
        if not value["options"]:
            assert uper == given + b"\x00"
            plain += 1
        else:
            assert uper[:20] == given[:20] and uper[20:] != given[20:]
    assert 0 < plain < header.count


def test_the_record_says_what_the_report_has():
    exact = placement.report()
    assert exact == placement.report() and exact["version"] == placement.PLACEMENT_VERSION
    text = placement.render(exact)
    assert text == placement.render(exact, None) and text.endswith("\n")
    for number, b in enumerate(exact["boundaries"], 1):
        assert f"### 3.{number} `{b['name']}`: {b['says']}" in text
        assert f"**Decided:** {b['decided']}." in text
        for rule, row in b["rules"].items():
            assert f"{row['octets']['total']:,}" in text
    assert "Not measured in this copy" in text
    assert "has 6,144 octets, against 8,195 under COER" in text
    measured = {
        "host": {
            "machine": "m",
            "system": "s",
            "cpu": "a cpu",
            "compiler": "cc 1",
            "flags": "-O2",
            "rounds": 3,
        },
        "rows": {
            b["name"]: {"COER": {"read_ns": 2.5, "write_ns": 1.5, "passes": 9}}
            for b in exact["boundaries"]
        },
        "in_place": {"ring-record": {"rule": "COER", "read_ns": 1.5}},
    }
    timed = placement.render(exact, measured)
    assert "Host: a cpu, s m; cc 1, `-O2`; the shortest of 3 rounds." in timed
    assert "| `ring-record` | `RingRecord` |  |  |  | 2.5 / 1.5 | COER 1.5 |" in timed
    assert (
        "| `token-hot`, `token-store` | `Shard12` |" in timed
        and "| `signed-artifact`, `authoring` |" in timed
    )
    # what was stored comes back with its keys in another order, and the record is the same
    stored = json.loads(json.dumps(measured, sort_keys=True))
    assert (
        list(stored["rows"]) != list(measured["rows"]) and placement.render(exact, stored) == timed
    )
    assert timed.split("## 5.")[0] == text.split("## 5.")[0]
    # a boundary whose every encoding has the same places names the header that reads it in place
    views = {b["name"]: b["view"]["rule"] for b in exact["boundaries"] if "view" in b}
    assert views == {"ring-record": "coer", "telemetry-sample": "coer", "token-store": "uper",
                     "token-store-wide": "uper"}  # fmt: skip
