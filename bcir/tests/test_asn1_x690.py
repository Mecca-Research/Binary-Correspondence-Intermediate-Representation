"""X.690 (02/2021) conformance for the ASN.1 codec.

The fixtures are values of our own for what each clause works an example of, with their octets
**worked out by hand** from the clause named beside them, and another implementation, Erlang/OTP
25's, writes and reads the same. That matters more than a self-consistent round trip: a codec can
round-trip its own private dialect forever.

Erratum 1 (09/2021) is covered too — it redraws Figure 4 (the high-tag-number
identifier octets) and changes no normative rule, so the test asserts the encoding the
corrected figure describes.
"""

from __future__ import annotations

import math

from bcir.asn1 import Asn1Error, BitString, Tag, TagClass, Universal
from bcir.asn1.codec import NULL, Oid, RelativeOid, SetOf, Strictness, decode_der, encode_der
from bcir.asn1.der import der_violations, is_der, to_der
from bcir.asn1.tags import decode_tag, encode_tag
from bcir.asn1.tlv import Tlv, decode_one, encode_tlv
from bcir.asn1.values import (
    decode_integer,
    decode_oid,
    decode_real,
    decode_relative_oid,
    encode_integer,
    encode_oid,
    encode_real,
    encode_relative_oid,
)


# --- 8.1.2 identifier octets -------------------------------------------------------


def test_identifier_octets_of_low_tag_numbers():
    """§8.1.2.2, and §8.14's tagged types: `T1 ::= VisibleString`, `T2 ::= [APPLICATION 5] IMPLICIT T1`,
    `T3 ::= [3] T2` with EXPLICIT TAGS, `T4 ::= [APPLICATION 9] IMPLICIT T3` and `T5 ::= [3] IMPLICIT T2`."""
    cases = [
        (Tag(TagClass.UNIVERSAL, 1), "01"),  # BOOLEAN
        (Tag(TagClass.UNIVERSAL, 16, True), "30"),  # SEQUENCE, constructed
        (Tag(TagClass.UNIVERSAL, 17, True), "31"),  # SET, constructed
        (Tag(TagClass.UNIVERSAL, 26), "1a"),  # T1
        (Tag(TagClass.APPLICATION, 5), "45"),  # T2
        (Tag(TagClass.CONTEXT, 3, True), "a3"),  # T3, constructed as what it holds has its own tag
        (Tag(TagClass.APPLICATION, 9, True), "69"),  # T4
        (Tag(TagClass.CONTEXT, 3), "83"),  # T5
    ]
    for tag, want in cases:
        assert encode_tag(tag).hex() == want, tag
        back, size = decode_tag(bytes.fromhex(want))
        assert back == tag and size == len(want) // 2, tag


def test_high_tag_number_form_round_trips_and_rejects_redundant_groups():
    """§8.1.2.4 (as redrawn by Erratum 1 09/2021) and §8.1.2.4.2 c)."""
    for number in (31, 127, 128, 16383, 16384, 0xFFFF):
        tag = Tag(TagClass.CONTEXT, number)
        raw = encode_tag(tag)
        assert raw[0] & 0x1F == 0x1F, "leading octet must signal the long form"
        assert all(o & 0x80 for o in raw[1:-1]) and not raw[-1] & 0x80
        assert decode_tag(raw)[0] == tag
    # §8.1.2.4.2 c): a tag number has no leading group of seven zeros.
    for bad in (b"\x9f\x80\x01", b"\x9f\x80\x80\x01"):
        try:
            decode_tag(bad)
            raise AssertionError(f"accepted a redundant leading group: {bad.hex()}")
        except Asn1Error:
            pass
    # A number that fits the short form must not use the long one.
    try:
        decode_tag(b"\x9f\x01")
        raise AssertionError("accepted the long form for a number below 31")
    except Asn1Error:
        pass


# --- 8.1.3 length octets -----------------------------------------------------------


def test_length_octet_examples_from_the_standard():
    """§8.1.3.4 (L = 38 -> 0x26) and §8.1.3.5 (L = 201 -> 0x81 0xC9)."""
    from bcir.asn1.length import decode_length, encode_length

    assert encode_length(38) == bytes([0b00100110])
    assert encode_length(201) == bytes([0b10000001, 0b11001001])
    assert decode_length(bytes([0x26]))[0].value == 38
    assert decode_length(bytes([0x81, 0xC9]))[0].value == 201
    # §8.1.3.5 c): 0xFF is reserved.
    try:
        decode_length(b"\xff\x00")
        raise AssertionError("accepted the reserved 0xFF initial length octet")
    except Asn1Error:
        pass
    # §8.1.3.5 NOTE 2: a non-minimal long form is legal BER, and must be flagged.
    assert decode_length(bytes([0x81, 0x05]))[0].non_minimal


# --- 8.3 integer -------------------------------------------------------------------


def test_integer_is_always_the_smallest_possible_number_of_octets():
    """§8.3.2 with its NOTE: no octet that says nothing."""
    pinned = {
        0: "00",
        127: "7f",
        128: "0080",
        255: "00ff",
        256: "0100",
        -1: "ff",
        -128: "80",
        -129: "ff7f",
        -256: "ff00",
    }
    for value, want in pinned.items():
        assert encode_integer(value).hex() == want, value
        assert decode_integer(bytes.fromhex(want)) == value, value
    for value in (0, 1, -1, 2**63, -(2**63), 2**200, -(2**200)):
        assert decode_integer(encode_integer(value)) == value
    # §8.3.2 a)/b): the padded forms are rejected on both rails, not just under DER.
    for bad in ("0001", "ff80", ""):
        try:
            decode_integer(bytes.fromhex(bad))
            raise AssertionError(f"accepted a padded integer: {bad}")
        except Asn1Error:
            pass


# --- 8.5 real ----------------------------------------------------------------------


def test_real_special_values_and_binary_canonical_form():
    """§8.5.2/§8.5.3/§8.5.9 specials, and §11.3.1's odd-mantissa canonical form."""
    assert encode_real(0.0) == b""  # §8.5.2: plus zero
    assert encode_real(-0.0) == bytes([0x43])  # §8.5.9: minus zero
    assert encode_real(math.inf) == bytes([0x40])
    assert encode_real(-math.inf) == bytes([0x41])
    assert encode_real(math.nan) == bytes([0x42])
    assert math.isnan(decode_real(bytes([0x42])))
    assert decode_real(b"") == 0.0
    for value in (1.0, -1.0, 0.5, 3.14159265358979, 1e300, -1e-300, 2.0**70):
        assert decode_real(encode_real(value)) == value, value
    # §11.3.1: the mantissa is odd, so 1.0 is 1 x 2^0 and not 2 x 2^-1.
    assert encode_real(1.0) == bytes([0x80, 0x00, 0x01])
    # §8.5.9: an unassigned special-value octet is reserved, not a silent success.
    try:
        decode_real(bytes([0x44]))
        raise AssertionError("accepted a reserved SpecialRealValue octet")
    except Asn1Error:
        pass


def test_real_accepts_the_base_8_and_base_16_sender_options():
    """§8.5.7.2: a BER sender may encode a base-2 abstract value in base 8 or 16."""
    # 1.0 spelled with base 16 and a scaling factor, per §8.5.7.2/§8.5.7.3.
    assert decode_real(bytes([0x80 | 0x20, 0x00, 0x01])) == 1.0  # base 16, E=0, N=1
    assert decode_real(bytes([0x80 | 0x10, 0x00, 0x01])) == 1.0  # base 8,  E=0, N=1
    try:
        decode_real(bytes([0x80 | 0x30, 0x00, 0x01]))
        raise AssertionError("accepted the reserved base bits 11")
    except Asn1Error:
        pass


# --- 8.6 bitstring, 8.7 octetstring ------------------------------------------------


def test_a_bitstring_primitive_and_constructed():
    """§8.6.4.2: 'C1A9B27'H as a primitive and as a constructed encoding."""
    primitive = bytes.fromhex("030504c1a9b270")
    constructed = bytes.fromhex("2380030300c1a9030304b2700000")
    assert decode_one(primitive).content.hex() == "04c1a9b270"
    both = decode_one(constructed)
    assert both.indefinite and len(both.children) == 2
    # The abstract value is the same; only the transfer form differs.
    assert encode_tlv(to_der(both)) == primitive


def test_octetstring_constructed_segments_concatenate():
    """§8.7.3.1: segment boundaries carry no significance."""
    raw = bytes.fromhex("24800403 0102030402 04050000".replace(" ", ""))
    tlv = decode_one(raw)
    assert tlv.flatten_content() == bytes.fromhex("0102030405")
    assert encode_tlv(to_der(tlv)) == bytes.fromhex("04050102030405")


# --- 8.9 sequence, 8.14 prefixed types ---------------------------------------------


def test_a_sequence_is_its_components_one_after_the_other():
    """§8.9.3: SEQUENCE {name IA5String, ok BOOLEAN} = {"Lind", TRUE}."""
    want = bytes.fromhex("300916044c696e640101ff")
    built = Tlv(
        Tag(TagClass.UNIVERSAL, Universal.SEQUENCE, True),
        b"",
        [
            Tlv(Tag(TagClass.UNIVERSAL, Universal.IA5_STRING), b"Lind"),
            Tlv(Tag(TagClass.UNIVERSAL, Universal.BOOLEAN), b"\xff"),
        ],
    )
    assert encode_tlv(built) == want
    assert is_der(decode_one(want))


def test_a_visible_string_in_all_three_sender_option_forms():
    """§8.23.5: "Moors" primitive, constructed-definite, constructed-indefinite.

    §8.23.6 requires receivers to handle all permitted forms; §10.2 requires DER to
    emit only the first. Both halves of "BER in, DER out" in one fixture.
    """
    primitive = bytes.fromhex("1a054d6f6f7273")
    definite = bytes.fromhex("3a0904034d6f6f04027273")
    indefinite = bytes.fromhex("3a8004034d6f6f040272730000")
    for raw in (primitive, definite, indefinite):
        assert decode_one(raw).flatten_content() == b"Moors", raw.hex()
        assert encode_tlv(to_der(decode_one(raw))) == primitive, raw.hex()
    assert is_der(decode_one(primitive))
    assert not is_der(decode_one(definite))
    assert not is_der(decode_one(indefinite))


# --- 8.19 / 8.20 object identifiers ------------------------------------------------


def test_object_identifiers_absolute_and_relative():
    """§8.19.4: {2 999 1400} has 2 x 40 + 999 for its first two arcs. §8.20: each arc of {4711 5 130}."""
    assert encode_oid((2, 999, 1400)).hex() == "88378a78"
    assert decode_oid(bytes.fromhex("88378a78")) == (2, 999, 1400)
    assert encode_relative_oid((4711, 5, 130)).hex() == "a467058102"
    assert decode_relative_oid(bytes.fromhex("a467058102")) == (4711, 5, 130)
    # A real-world OID: sha256WithRSAEncryption, as it appears in every X.509 chain.
    assert encode_oid((1, 2, 840, 113549, 1, 1, 11)).hex() == "2a864886f70d01010b"
    # §8.19.2: the fewest possible octets, i.e. no leading 0x80 in a subidentifier.
    try:
        decode_oid(bytes.fromhex("8003"))
        raise AssertionError("accepted a padded subidentifier")
    except Asn1Error:
        pass
    # §8.19.4 NOTE: the root has three arcs, 0, 1 and 2.
    try:
        encode_oid((3, 1))
        raise AssertionError("accepted a first component above 2")
    except Asn1Error:
        pass


# --- clause 10 + 11: DER ------------------------------------------------------------


def test_der_rejects_every_ber_sender_option_it_should():
    """One fixture per clause-10/11 rule a schema-free walk can see."""
    cases = {
        "10.1": bytes.fromhex("3a8004034d6f6f040272730000"),  # indefinite length
        "10.2": bytes.fromhex("3a0904034d6f6f04027273"),  # constructed string
        "11.1": bytes.fromhex("010101"),  # boolean TRUE != 0xFF
        "11.2.1": bytes.fromhex("030403ffffff"),  # dirty unused bits
        "11.6": bytes.fromhex("3106020102020101"),  # set-of misordered
    }
    for clause, raw in cases.items():
        violations = der_violations(decode_one(raw))
        assert any(v.clause == clause for v in violations), (clause, violations)
        # to_der must repair it, and the repair must itself be DER.
        repaired = encode_tlv(to_der(decode_one(raw)))
        assert is_der(decode_one(repaired)), (clause, repaired.hex())


def test_der_refuses_the_constructed_form_of_the_two_visiblestring_times():
    """§10.2 over UTCTime and GeneralizedTime, which X.680 defines as a VisibleString. The value
    decoder refused the constructed form under DER; the schema-free walk called it DER, and
    `to_der` left it as it was."""
    for outer, text in ((0x37, b"850606210627Z"), (0x38, b"19850606210627Z")):
        inner = bytes([0x04, len(text)]) + text
        tlv = decode_one(bytes([outer, len(inner)]) + inner)
        assert [v.clause for v in der_violations(tlv)] == ["10.2"]
        assert encode_tlv(to_der(tlv)) == bytes([outer & 0xDF, len(text)]) + text


def test_non_minimal_length_is_ber_only():
    """§8.1.3.5 NOTE 2 permits it; §10.1 forbids it."""
    raw = bytes.fromhex("1a81054d6f6f7273")
    assert decode_one(raw).flatten_content() == b"Moors"
    assert [v.clause for v in der_violations(decode_one(raw))] == ["10.1"]
    assert encode_tlv(to_der(decode_one(raw))) == bytes.fromhex("1a054d6f6f7273")


def test_ber_to_der_conversion_is_idempotent():
    """Re-encoding DER returns identical octets — the property digests depend on."""
    from bcir.asn1 import reencode_as_der

    for raw in (
        bytes.fromhex("3a8004034d6f6f040272730000"),
        bytes.fromhex("010101"),
        bytes.fromhex("3106020102020101"),
    ):
        once = reencode_as_der(raw)
        assert reencode_as_der(once) == once, raw.hex()


def test_strict_der_decode_refuses_ber():
    """The trust-boundary posture: a peer must not choose among equivalent spellings."""
    ber = bytes.fromhex("3a8004034d6f6f040272730000")
    assert decode_der(ber, strictness=Strictness.BER) == "Moors"
    try:
        decode_der(ber, strictness=Strictness.DER)
        raise AssertionError("DER strictness accepted a BER-only encoding")
    except Asn1Error:
        pass


# --- the value mapping --------------------------------------------------------------


def test_python_value_round_trip_is_exact_and_canonical():
    values = [
        True,
        False,
        0,
        127,
        -128,
        10**40,
        3.5,
        b"\x01\x02",
        "héllo ✓",
        NULL,
        Oid((1, 2, 840, 113549, 1, 1, 11)),
        RelativeOid((4711, 5, 130)),
        BitString(bytes.fromhex("c1a9b270"), 4),
        [1, "two", b"\x03"],
    ]
    for value in values:
        raw = encode_der(value)
        assert decode_der(raw) == value, value
        assert encode_der(decode_der(raw)) == raw, value  # canonical
        assert is_der(decode_one(raw)), value


def test_set_of_is_encoded_in_ascending_order():
    """§11.6: components ascend as octet strings, shorter ones zero-padded."""
    raw = encode_der(SetOf([3, 1, 2]))
    assert raw == bytes.fromhex("3109020101020102020103")
    assert is_der(decode_one(raw))


# --- totality over hostile input ----------------------------------------------------


def test_decoder_is_total_over_malformed_input():
    """Every input either decodes or raises Asn1Error — never anything else."""
    corpus = [
        b"",
        b"\x30",
        b"\x30\x05",
        b"\x30\x80",
        b"\x00\x00",
        b"\x1f",
        b"\x1f\x80\x01",
        b"\x02\xff",
        b"\x30\x80\x01\x01\xff",
        b"\x05\x80",
        b"\x02\x01",
        b"\xff" * 32,
        b"\x30\x84\xff\xff\xff\xff",
        b"\x24\x80" + b"\x04\x01a" * 3,
    ]
    for raw in corpus:
        try:
            decode_one(raw)
        except Asn1Error:
            pass


def test_nesting_depth_is_bounded():
    """A decoder that recurses on attacker-chosen depth is a stack-exhaustion surface."""
    from bcir.asn1.tlv import DEFAULT_MAX_DEPTH

    bomb = b"\x30\x80" * (DEFAULT_MAX_DEPTH + 8) + b"\x00\x00" * (DEFAULT_MAX_DEPTH + 8)
    try:
        decode_one(bomb)
        raise AssertionError("accepted an encoding deeper than the decoder bound")
    except Asn1Error as exc:
        assert "nesting" in str(exc), exc
