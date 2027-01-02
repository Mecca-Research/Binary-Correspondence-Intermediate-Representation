"""The frame header on X.692's codec: `bcir/asn1/BCIR-FrameHeader.ecn`, written and read by its encoding objects.

The header is a fixed format of the kind that predates every ASN.1 encoding rule: a length in units of four octets
that stands before the version, a flag whose TRUE is a zero bit, two reserved bits, and zeros up to the octet. Its
module is in X.692's notation, and `ecn_plan.frame_header_codec` is the codec that the notation gives it.

What is held here:

* Every value of the header gives the octets that the layout gives when it is worked out by hand, and comes back
  from them. {version 5, urgent TRUE, payloadOctets 40} is AA 00.
* A value that a field has no room for is refused, and so is a length that is no multiple of four (24.2.8).
* A decoder passes over the reserved bits and over what fills the last octet (23.12.4.2, 25.3.4): several octet
  strings are read as one value, by X.692's own words. It refuses an encoding that is too short, and an octet
  behind the header (25.3.5).
* Four forms that the header's text had for the rail before this codec are not X.692's notation: each is put into the
  module and refused. That rail wrote only and is retired; for every value it gave the octets of this layout.
* No rule of the standards writes the header: DER, CANONICAL-PER in both variants, COER and the canonical JSON each
  encode the value of the worked example, and none gives AA 00. This is the gate by which encodings of one's own
  definition were taken up: it is run, and it fails on the day on which one of those rules gives these octets.

Law R25's first positive fixture is this module; `test_asn1_ecn_law_parity`, which reads the law rail's files and so
runs in a checkout alone, holds the two together. Nothing here needs more than the package has.
"""

from __future__ import annotations

from bcir.asn1 import module_source
from bcir.asn1.codec import Asn1Error
from bcir.asn1.constraints import ValueRange
from bcir.asn1.ecn_plan import FRAME_HEADER, Planner, frame_header_codec
from bcir.asn1.ecn_spec import link
from bcir.asn1.jer import JerRules, encode_jer
from bcir.asn1.oer import OerRules, encode_oer
from bcir.asn1.per import PerRules, PerVariant, encode_per
from bcir.asn1.schema import Component, Module, Primitive, Sequence
from bcir.asn1.tags import Universal


def _by_hand(octets: int, version: int, urgent: bool) -> bytes:
    """The layout, without the notation: four bits of the length in units of four octets, three of the version, one
    that is 0 for an urgent frame, two reserved zeros, and six zeros that fill the second octet."""
    return (((octets // 4) << 12) | (version << 9) | ((0 if urgent else 1) << 8)).to_bytes(2, "big")


def _values():
    for units in range(16):
        for version in range(8):
            for urgent in (False, True):
                yield {"payloadOctets": 4 * units, "version": version, "urgent": urgent}


def _refusal(fn, *args) -> str:
    try:
        got = fn(*args)
    except Asn1Error as refusal:
        return str(refusal)
    raise AssertionError(f"{args} was taken: {got!r}")


def test_the_worked_value_is_aa_00():
    codec = frame_header_codec()
    value = {"payloadOctets": 40, "version": 5, "urgent": True}
    assert codec.encode(value) == bytes.fromhex("aa00")
    assert codec.decode(bytes.fromhex("aa00")) == value


def test_every_value_gives_the_octets_of_the_layout_and_comes_back():
    codec = frame_header_codec()
    seen = set()
    for value in _values():
        octets = codec.encode(value)
        assert octets == _by_hand(value["payloadOctets"], value["version"], value["urgent"]), value
        assert codec.decode(octets) == value, value
        seen.add(octets)
    assert len(seen) == 16 * 8 * 2


def test_a_value_that_a_field_has_no_room_for_is_refused():
    codec = frame_header_codec()
    good = {"payloadOctets": 40, "version": 5, "urgent": True}
    for change, refused in (
        ({"payloadOctets": 41}, "does not come back from its transform (X.692 24.2.8)"),
        ({"payloadOctets": 64}, "5 bits do not fit into its space of 4"),
        ({"payloadOctets": -4}, "is negative"),
        ({"version": 8}, "4 bits do not fit into its space of 3"),
        ({"version": -1}, "is negative"),
    ):
        assert refused in _refusal(codec.encode, {**good, **change}), change
    for less in ("payloadOctets", "version", "urgent"):
        _refusal(codec.encode, {name: value for name, value in good.items() if name != less})


def test_a_decoder_passes_over_the_bits_that_carry_nothing():
    """23.12.4.2 of the pad, 25.3.4 of what #OUTER adds: "shall silently ignore the added bits, no matter what their
    value". So all of the 256 second octets that keep the urgent bit are one value, and a writer gives one of them."""
    codec = frame_header_codec()
    value = {"payloadOctets": 40, "version": 5, "urgent": True}
    for low in range(256):
        assert codec.decode(bytes((0xAA, low))) == value, low
    assert codec.decode(bytes.fromhex("ab00")) == {**value, "urgent": False}
    assert codec.encode(value) == bytes.fromhex("aa00")


def test_an_encoding_that_is_short_or_long_is_refused():
    codec = frame_header_codec()
    for octets in (b"", b"\xaa"):
        assert "is longer than the encoding" in _refusal(codec.decode, octets), octets
    assert "8 bits stand behind the encoding (X.692 25.3.5)" in _refusal(
        codec.decode, bytes.fromhex("aa0000")
    )


def test_no_rule_of_the_standards_writes_the_header():
    """The proof that something was missing, run and not claimed. The type is what an application holds: a version, a
    flag and a number of octets. Each rule that stood to choose from encodes its value, and none gives the header's
    octets. CANONICAL-PER takes as many octets and gives other ones, so that what those rules lack is the layout and
    not the size. Were one of them to give these octets, X.692's own encodings would have no reason here."""

    def bounded(low: int, high: int) -> Primitive:
        return Primitive(Universal.INTEGER, "INTEGER", constraint=ValueRange(low, high))

    header = Sequence(
        (
            Component("version", bounded(0, 7)),
            Component("urgent", Primitive(Universal.BOOLEAN, "BOOLEAN")),
            Component("payloadOctets", bounded(0, 60)),
        ),
        name="FrameHeader",
    )
    value = {"version": 5, "urgent": True, "payloadOctets": 40}
    target = frame_header_codec().encode(value)
    assert target == bytes.fromhex("aa00")
    per = {
        variant: encode_per(header, value, variant=variant, rules=PerRules.CANONICAL)
        for variant in (PerVariant.ALIGNED, PerVariant.UNALIGNED)
    }
    written = {
        "DER": Module("<frame>", (), {"T": header}).encode("T", value),
        "CANONICAL-PER-ALIGNED": per[PerVariant.ALIGNED],
        "CANONICAL-PER-UNALIGNED": per[PerVariant.UNALIGNED],
        "COER": encode_oer(header, value, rules=OerRules.CANONICAL),
        "CJER": encode_jer(header, value, rules=JerRules.CANONICAL),
    }
    for rule, octets in written.items():
        assert octets and octets != target, (rule, octets.hex())
    for octets in per.values():
        assert len(octets) == len(target), octets.hex()


def _codec_of(text: str):
    _, module, structure, encodings = FRAME_HEADER
    spec = link(text)
    return Planner(spec).codec(spec.structure(module, structure), spec.set(module, encodings))


def _changed(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def test_the_text_is_x692s_notation_where_the_earlier_text_is_not():
    """Four forms that the text of the rail before the codec had, none of them X.692's: each is put into the module,
    and the module is refused."""
    text = module_source(FRAME_HEADER[0])
    assert _codec_of(text).encode(
        {"payloadOctets": 40, "version": 5, "urgent": True}
    ) == bytes.fromhex("aa00")
    for old, new, refused in (
        (
            "#Frame-header ::= #CONCATENATION {",
            "#Frame-header ::= #CONCATENATION FrameHeader-structure ::= #Frame-header {",
            "'::=' stands where #ENCODINGS is needed",
        ),
        (
            "{ ENCODING-SPACE CONCATENATION ORDER textual ALIGNMENT none }",
            "{ CONCATENATION ORDER textual ALIGNMENT none }",
            "'CONCATENATION' stands where ENCODING-SPACE is needed",
        ),
        (
            "{ PADDING MULTIPLE OF octet POST-PADDING zero }",
            "{ MULTIPLE OF octet POST-PADDING zero }",
            "'MULTIPLE' stands after the definition",
        ),
        (
            " PAD-PATTERN bits:'0'B",
            "",
            "a pad of a given size has a pattern with a bit in it (X.692 23.12.2.2)",
        ),
    ):
        assert refused in _refusal(_codec_of, _changed(text, old, new)), old


def test_a_set_without_an_object_that_the_header_needs_is_refused():
    text = module_source(FRAME_HEADER[0])
    for less in (
        "lengthField | ",
        "versionField | ",
        "urgentFlag | ",
        "reservedBits | ",
        "frameHeader | ",
    ):
        _refusal(_codec_of, _changed(text, less, ""))
    twice = _changed(text, "lengthField | versionField", "lengthField | versionField | plain")
    twice = _changed(
        twice,
        "  versionField #Version",
        "  plain #Version ::= { ENCODING plainVersion }\n  versionField #Version",
    )
    assert "two objects of the class" in _refusal(_codec_of, twice)
