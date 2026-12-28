"""X.691 PER conformance.

The tests that matter most here are those of whole records. A round trip only proves that the
encoder and the decoder share an interpretation -- if both read a clause the same wrong way, it
still passes. The octets of `asn1_loan`'s records are what other implementations write for them,
which is the check that a round trip cannot make: one like it caught a bug in the front-end
(serial constraint application dropping a permitted alphabet) that every round-trip test in this
file was blind to.
"""

from __future__ import annotations

from bcir.asn1.codec import Asn1Error
from bcir.asn1.per import (
    BASIC_PER_ALIGNED_OID,
    BASIC_PER_UNALIGNED_OID,
    CANONICAL_PER_ALIGNED_OID,
    CANONICAL_PER_UNALIGNED_OID,
    PerRules,
    PerVariant,
    bits_for_range,
    decode_per,
    encode_per,
    rules_oid,
)
from bcir.asn1.schema import Component, Primitive, Sequence, SequenceOf
from bcir.asn1.tags import Universal
from bcir.frontends.asn1.lower import compile_module
from bcir.tests.asn1_loan import DESK, LENT, LENT_WORN, MODULE, OPEN, TIGHT, VISITS

# --- whole records ---------------------------------------------------------------------

#: What PER writes of each value of `asn1_loan`, ALIGNED and UNALIGNED: the octets of asn1tools 0.167, and for the
#: first two and for `Visit` Erlang/OTP 25's too. That one writes no `OPEN`, and it puts the four digits of `code` on
#: an octet boundary in the ALIGNED variant, where 30.5.6 has a string of a fixed 16 bits go on from where it is.
_RECORDS = (
    (
        MODULE,
        "Loan",
        LENT,
        "8003416461014b044c696e640153044d61707308323032363039313702426f0154044c696e6402034361690154044c"
        "696e64083138393830343134034469610142044d6f6f72083139363330393236",
        "81c1c984065824cd3bb200a9824dc3c39843260c9b3072c5b8142de035012669dd90080e1e1d2035012669dd90218b"
        "872e183462d00e269c20308126efdfc8218b96ccd83964d8",
    ),
    (
        TIGHT,
        "Loan",
        LENT,
        "884164614b184c696e640153044d6170732026091708426f54184c696e64021043616954184c696e64189804141044"
        "696142184d6f6f7219630926",
        "88075a2865c53ba02a609370f0e6404c122e10684c65c53ba04209a89319714ee8c4c020a08389a04665145632c612"
        "4c",
    ),
    (
        OPEN,
        "Loan",
        LENT_WORN,
        "41004164614b0c4c696e64000053044d617073002026091702426f540c4c696e640040436169540c4c696e64001898"
        "041482446961420c4d6f6f720019630926010140",
        "4100eb45065c53ba14c126e1e1cc404c122e041a130cb8a7740104d449865c53ba18980414820e26810cca28ac32c6"
        "124c020280",
    ),
    (DESK, "Visit", VISITS[0], "9f0001800103989bc0", "9f0003000207313780"),
    (DESK, "Visit", VISITS[1], "7e0107020068006903457665", "7e01070200680069038bdb28"),
    (DESK, "Visit", VISITS[2], "c10202017801007a0103555080", "c1020403e00200f40206aaa100"),
)


def _records():
    """Each record's type, its value, and its octets in each variant."""
    for module, name, value, *octets in _RECORDS:
        kind = compile_module(module, "<record>").module.types[name]
        for variant, each in zip((PerVariant.ALIGNED, PerVariant.UNALIGNED), octets, strict=True):
            yield kind, value, variant, bytes.fromhex(each)


def test_each_record_is_written_as_other_implementations_write_it():
    """Constraints and variants tell the length of one value: 79 and 71 octets where nothing is constrained, 59 and 48
    where a name has letters alone and a day eight digits, against DER's 120 of either.

    `OPEN` pins X.680 50.11: `middle Called (SIZE (1))` is constrained once more, so the marker in the size of `Called`
    does not count, and it is written with NO extension bit and NO length -- while `given`, of the same type as it is,
    has both. `DESK` has three rules at once: a version bracket of a SEQUENCE is one open type that holds a SEQUENCE of
    its members (19.9); one of a CHOICE has no effect, and its members are extension alternatives like others (23.8,
    NOTE); and `remark` and `clerk`, after the SECOND marker, are of the extension ROOT (19.9, NOTE 2)."""
    for kind, value, variant, octets in _records():
        got = encode_per(kind, value, variant=variant, rules=PerRules.CANONICAL)
        assert got == octets, (kind.name, variant, got.hex(), octets.hex())


def test_each_record_comes_back():
    for kind, value, variant, octets in _records():
        assert decode_per(octets, kind, variant=variant) == value, (kind.name, variant)


def test_serial_constraint_application_keeps_the_inner_permitted_alphabet():
    """X.680 §50.11 / X.691 §10.3.20, the bug that whole records caught.

    `middle Called (SIZE (1))` constrains an already-constrained type. The outer SIZE narrows
    the length; the 52 letters of `Called` must survive, because they are what fixes each
    character at six bits instead of VisibleString's seven. Overwriting the inner constraint is
    invisible to DER and OER and silently changes every PER width.
    """
    lowered = compile_module(TIGHT, "<record>")
    name = lowered.module.types["Person"]
    middle = next(c for c in name.components if c.name == "middle")
    from bcir.asn1.constraints import effective_size_constraint

    low, high = effective_size_constraint(middle.type.constraint)
    assert (low, high) == (1, 1), "the outer SIZE(1) must win for the length"
    alphabet = middle.type.constraint.alphabet()
    assert alphabet is not None and len(set(alphabet)) == 52, (
        "the permitted alphabet of `Called` must survive serial application"
    )


# --- clause 11: the whole-number and length machinery ------------------------------------


def test_bits_for_range_matches_the_aligned_table_in_11_5_7_1():
    """§11.5.6 and the §11.5.7.1 table have to agree; this pins both."""
    table = {
        2: 1,
        3: 2,
        4: 2,
        5: 3,
        8: 3,
        9: 4,
        16: 4,
        17: 5,
        32: 5,
        33: 6,
        64: 6,
        65: 7,
        128: 7,
        129: 8,
        255: 8,
    }
    for range_, expected in table.items():
        assert bits_for_range(range_) == expected, f"range {range_}"
    assert bits_for_range(1) == 0, "§11.5.4: a range of 1 is an empty bit-field"
    assert bits_for_range(256) == 8


def test_constrained_integer_widths_follow_the_variant():
    """§11.5.6 against §11.5.7: the same type costs different bits in each variant."""
    kind = Sequence((Component("v", _int_range(0, 255)),), name="S")
    assert len(encode_per(kind, {"v": 200}, variant=PerVariant.UNALIGNED)) == 1
    # range 256 is §11.5.7.2's one-octet case; the value still lands in a single octet.
    assert len(encode_per(kind, {"v": 200}, variant=PerVariant.ALIGNED)) == 1
    wide = Sequence((Component("v", _int_range(0, (1 << 64) - 1)),), name="S")
    # UNALIGNED spends the full 64-bit range width; ALIGNED takes §11.5.7.4's
    # length-prefixed minimum-octet form and is SMALLER for a small value.
    assert len(encode_per(wide, {"v": 1}, variant=PerVariant.UNALIGNED)) == 8
    assert len(encode_per(wide, {"v": 1}, variant=PerVariant.ALIGNED)) < 8


def test_single_value_constraint_encodes_nothing():
    """§13.2.1: a value set of one carries no information, so it occupies no field."""
    kind = Sequence((Component("v", _int_range(7, 7)),), name="S")
    data = encode_per(kind, {"v": 7})
    assert data == b"\x00", "§11.1.3.1: an empty encoding becomes one zero octet"
    assert decode_per(data, kind) == {"v": 7}


def test_unconstrained_length_uses_the_one_and_two_octet_forms():
    """§11.9.3.6 (n <= 127, bit 8 zero) and §11.9.3.7 (n < 16K, bits 8-7 = 10)."""
    octets = Primitive(Universal.OCTET_STRING, "OCTET STRING")
    kind = Sequence((Component("v", octets),), name="S")
    short = encode_per(kind, {"v": b"\x01" * 100}, variant=PerVariant.ALIGNED)
    assert short[0] == 100 and len(short) == 101
    long_ = encode_per(kind, {"v": b"\x01" * 200}, variant=PerVariant.ALIGNED)
    assert long_[0] == 0x80 and long_[1] == 200 and len(long_) == 202


def test_length_fragmentation_round_trips_past_16k():
    """§11.9.3.8: past 16K the material is emitted in 16K blocks, each re-length-prefixed.

    The trailing short form matters as much as the blocks: §11.9.3.8.3's NOTE requires a
    final zero length when the last block exactly fills, and a decoder that stops at the
    last full block silently truncates.
    """
    octets = Primitive(Universal.OCTET_STRING, "OCTET STRING")
    kind = Sequence((Component("v", octets),), name="S")
    for size in (16 * 1024, 16 * 1024 + 1, 40 * 1024, 64 * 1024):
        payload = bytes((i * 7 + 1) & 0xFF for i in range(size))
        for variant in (PerVariant.ALIGNED, PerVariant.UNALIGNED):
            data = encode_per(kind, {"v": payload}, variant=variant)
            assert decode_per(data, kind, variant=variant) == {"v": payload}, size


# --- clause 14: enumerated ---------------------------------------------------------------


def test_enumerated_encodes_the_index_not_the_value():
    """§14.1/§14.2: the enumeration INDEX, over a range of the enumeration count.

    This is the one place PER needs strictly more schema than DER/OER, both of which encode
    the value itself (X.690 §8.4, X.696 §11).
    """
    kind = Primitive(
        Universal.ENUMERATED, "E", enumeration=(("red", 4), ("green", 9), ("blue", 25))
    )
    wrapper = Sequence((Component("v", kind),), name="S")
    # three enumerations -> indices 0..2 -> a 2-bit field, sorted ascending by value.
    assert encode_per(wrapper, {"v": 4}, variant=PerVariant.UNALIGNED) == b"\x00"
    assert encode_per(wrapper, {"v": 9}, variant=PerVariant.UNALIGNED) == b"\x40"
    assert encode_per(wrapper, {"v": 25}, variant=PerVariant.UNALIGNED) == b"\x80"
    for value in (4, 9, 25):
        data = encode_per(wrapper, {"v": value})
        assert decode_per(data, wrapper) == {"v": value}


def test_enumerated_without_an_enumeration_is_refused_rather_than_guessed():
    """A bare ENUMERATED is encodable under DER/OER and not under PER; say so."""
    kind = Sequence((Component("v", Primitive(Universal.ENUMERATED, "E")),), name="S")
    try:
        encode_per(kind, {"v": 1})
        raise AssertionError("a bare ENUMERATED must not be given an invented index")
    except Asn1Error as exc:
        assert "enumeration index" in str(exc)


def test_enumerated_rejects_a_value_outside_the_enumeration():
    kind = Sequence(
        (Component("v", Primitive(Universal.ENUMERATED, "E", enumeration=(("a", 0), ("b", 1)))),),
        name="S",
    )
    try:
        encode_per(kind, {"v": 7})
        raise AssertionError("7 is not an enumeration value of this type")
    except Asn1Error:
        pass


# --- clause 19: sequence extensibility ---------------------------------------------------


def _extensible_pair():
    base = Sequence(
        (
            Component("a", _int_range(0, 255)),
            Component("b", _int_range(0, 255), optional=True),
        ),
        name="S",
        extensible=True,
    )
    extended = Sequence(
        (
            Component("a", _int_range(0, 255)),
            Component("b", _int_range(0, 255), optional=True),
            Component("c", _int_range(0, 255), optional=True, extension=True),
        ),
        name="S",
        extensible=True,
    )
    return base, extended


def test_extension_bit_is_zero_when_no_addition_is_present():
    """§19.1: the extension bit says whether any addition is encoded, nothing more."""
    base, extended = _extensible_pair()
    without = encode_per(extended, {"a": 1, "b": 2})
    assert encode_per(base, {"a": 1, "b": 2}) == without, (
        "a type with additions, none present, must encode as the base type does"
    )


def test_an_older_reader_skips_an_unknown_extension_addition():
    """§19.7-§19.9: the addition bitmap plus open-type wrapper is version tolerance.

    This is the property PER extension markers exist for: a peer built against the older
    type must recover every root component from a newer peer's encoding, and skip the rest
    rather than misparse it.
    """
    base, extended = _extensible_pair()
    newer = encode_per(extended, {"a": 1, "b": 2, "c": 3})
    assert decode_per(newer, base) == {"a": 1, "b": 2}
    assert decode_per(newer, extended) == {"a": 1, "b": 2, "c": 3}


def test_extension_additions_round_trip_in_both_variants():
    _, extended = _extensible_pair()
    for variant in (PerVariant.ALIGNED, PerVariant.UNALIGNED):
        for value in ({"a": 1}, {"a": 1, "b": 2}, {"a": 1, "c": 9}, {"a": 1, "b": 2, "c": 3}):
            data = encode_per(extended, value, variant=variant)
            assert decode_per(data, extended, variant=variant) == value, (variant, value)


def _uper_bits(bits: str) -> bytes:
    """A UNALIGNED encoding written out bit by bit, zero-padded to an octet (§11.1)."""
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def test_canonical_per_refuses_a_present_addition_its_encoder_omits():
    """§19.5 and §19.9 under CANONICAL-PER: the encoder leaves out an addition equal to its
    DEFAULT and a version bracket whose members are all absent or at their defaults
    (`_supplied`), so either, sent anyway, spells the value without it a second way. The
    root's presence bits were held to that (§19.5's check in `_decode_sequence`); the
    additions' bitmap was not. BASIC-PER lets a sender keep a composite type's DEFAULT (BCIR's
    BASIC encoder does), so it reads both spellings as the one value."""
    kind = compile_module(
        """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
      V ::= SEQUENCE { a INTEGER (0..255), ..., b SEQUENCE OF INTEGER (0..255) DEFAULT {5},
                       [[ c BOOLEAN OPTIONAL, d INTEGER (0..255) DEFAULT 3 ]],
                       f CHOICE { g INTEGER (0..255) } DEFAULT g : 9 }
    END""",
        "t.asn1",
    ).module.types["V"]
    full = {"a": 1, "b": [5], "d": 3, "f": ("g", 9)}

    def refused(octets: bytes) -> str:
        try:
            decode_per(octets, kind)
        except Asn1Error as error:
            return str(error)
        raise AssertionError(f"{octets.hex()} decoded under CANONICAL-PER")

    canonical = encode_per(kind, {"a": 1})
    assert decode_per(canonical, kind) == full
    for value in ({"a": 1, "b": [5]}, {"a": 1, "f": ("g", 9)}):
        basic = encode_per(kind, value, rules=PerRules.BASIC)  # the DEFAULT kept, as sent
        assert basic != canonical
        assert decode_per(basic, kind, rules=PerRules.BASIC) == full
        assert "19.5" in refused(basic)
    # The bracket that carries nothing, written beside the encoder's own spelling of the
    # bracket carrying c: the extension bit, a = 1, the bitmap's normally small length (three
    # additions), the bitmap naming the bracket, a one-octet open type -- then the bracket's
    # SEQUENCE, its preamble (c, d) and c's value.
    with_c = _uper_bits("10000000100000100100000000110100000")
    assert with_c == encode_per(kind, {"a": 1, "c": True})
    assert decode_per(with_c, kind) == dict(full, c=True)
    empty = _uper_bits("10000000100000100100000000100000000")
    assert decode_per(empty, kind, rules=PerRules.BASIC) == full
    assert "version bracket" in refused(empty)


# --- trust boundary ----------------------------------------------------------------------


def test_trailing_octets_are_refused():
    """§7.2: a PER encoding is not self-delimiting, so slack is a fault, not a spelling."""
    kind = Sequence((Component("v", _int_range(0, 255)),), name="S")
    data = encode_per(kind, {"v": 9})
    try:
        decode_per(data + b"\x00", kind)
        raise AssertionError("an appended octet must not be ignored")
    except Asn1Error as exc:
        assert "trailing" in str(exc)


def test_non_zero_padding_is_refused():
    """§11.1.4 pads with ZERO bits; a one bit there is a second spelling of one value."""
    octets = Primitive(Universal.OCTET_STRING, "OCTET STRING")
    kind = Sequence(
        (Component("f", Primitive(Universal.BOOLEAN, "BOOLEAN")), Component("v", octets)), name="S"
    )
    data = bytearray(encode_per(kind, {"f": True, "v": b"\xaa"}, variant=PerVariant.ALIGNED))
    data[0] |= 0x40  # a pad bit after the boolean
    try:
        decode_per(bytes(data), kind, variant=PerVariant.ALIGNED)
        raise AssertionError("a non-zero pad bit must be refused")
    except Asn1Error:
        pass


def test_truncated_input_is_refused():
    octets = Primitive(Universal.OCTET_STRING, "OCTET STRING")
    kind = Sequence((Component("v", octets),), name="S")
    data = encode_per(kind, {"v": b"\x01" * 40})
    try:
        decode_per(data[:5], kind)
        raise AssertionError("a truncated encoding must be refused")
    except Asn1Error:
        pass


def test_rule_object_identifiers_are_the_four_of_clause_33_2():
    assert BASIC_PER_ALIGNED_OID == (2, 1, 3, 0, 0)
    assert BASIC_PER_UNALIGNED_OID == (2, 1, 3, 0, 1)
    assert CANONICAL_PER_ALIGNED_OID == (2, 1, 3, 1, 0)
    assert CANONICAL_PER_UNALIGNED_OID == (2, 1, 3, 1, 1)
    assert rules_oid(PerRules.CANONICAL, PerVariant.UNALIGNED) == (2, 1, 3, 1, 1)


# --- the BCAB projection -----------------------------------------------------------------


def test_artifact_bundle_per_projection_is_byte_identical_and_smaller_than_der():
    """The A1-A4 laws restated for PER, plus the roadmap's size law."""
    from bcir.abi.artifact_bundle import encode_bundle
    from bcir.asn1.artifact_bundle import (
        decode_bundle_per,
        native_to_der,
        native_to_per,
        per_to_native,
    )
    from bcir.tests.test_asn1_artifact_bundle import _three_bundle

    bundle = _three_bundle()
    native = encode_bundle(bundle)
    der = native_to_der(native)
    for aligned in (False, True):
        per = native_to_per(native, aligned=aligned)
        assert per_to_native(per, aligned=aligned) == native, (
            f"native -> PER -> native must be byte-identical (aligned={aligned})"
        )
        assert decode_bundle_per(per, aligned=aligned) == bundle
        assert len(per) <= len(der), f"PER must not be larger than DER: {len(per)} vs {len(der)}"


def test_the_two_per_variants_do_not_interwork():
    """§7.8. Decoding one variant's octets as the other must not quietly half-succeed."""
    from bcir.abi.artifact_bundle import encode_bundle
    from bcir.asn1.artifact_bundle import native_to_per, per_to_native
    from bcir.tests.test_asn1_artifact_bundle import _three_bundle

    native = encode_bundle(_three_bundle())
    unaligned = native_to_per(native, aligned=False)
    try:
        crossed = per_to_native(unaligned, aligned=True)
    except Exception:
        return  # refused, which is the good outcome
    assert crossed != native, "the variants must not silently interwork"


def _int_range(low: int, high: int) -> Primitive:
    from bcir.asn1.constraints import ValueRange

    return Primitive(Universal.INTEGER, "INTEGER", ValueRange(low, high))


def test_serial_application_erases_the_parent_extension_marker():
    """X.680 50.11, apart from the record of `OPEN` whose octets show it."""
    from bcir.asn1.constraints import root_size_bounds

    lowered = compile_module(OPEN, "<record>")
    name = lowered.module.types["Person"]
    given = next(c for c in name.components if c.name == "given")
    middle = next(c for c in name.components if c.name == "middle")
    assert root_size_bounds(given.type.constraint) == ((1, 30), True), (
        "the plain reference keeps the extensible SIZE (1..30, ...) of `Called`"
    )
    assert root_size_bounds(middle.type.constraint) == ((1, 1), False), (
        "the serially constrained one is fixed at 1 and NOT extensible"
    )


def test_extensible_integer_outside_the_root_switches_to_unconstrained():
    """13.1: one bit says which side of the extension root the value fell on."""
    module = "M DEFINITIONS ::= BEGIN T ::= SEQUENCE { v INTEGER (0..9999, ...) } END"
    kind = compile_module(module, "<p>").module.types["T"]
    for variant in (PerVariant.ALIGNED, PerVariant.UNALIGNED):
        inside = encode_per(kind, {"v": 51}, variant=variant)
        outside = encode_per(kind, {"v": 100000}, variant=variant)
        assert inside[0] & 0x80 == 0, "a root value sets the extension bit to zero"
        assert outside[0] & 0x80 != 0, "a value past the root sets it to one"
        for data, value in ((inside, 51), (outside, 100000)):
            assert decode_per(data, kind, variant=variant) == {"v": value}


def test_extensible_size_outside_the_root_drops_the_size_constraint():
    """17.3/30.4: outside the root the length is encoded as if unconstrained."""
    module = "M DEFINITIONS ::= BEGIN T ::= SEQUENCE { v OCTET STRING (SIZE(2, ...)) } END"
    kind = compile_module(module, "<p>").module.types["T"]
    for variant in (PerVariant.ALIGNED, PerVariant.UNALIGNED):
        for payload in (b"ab", b"", b"abcdefgh"):
            data = encode_per(kind, {"v": payload}, variant=variant)
            assert decode_per(data, kind, variant=variant) == {"v": payload}


def test_half_open_integer_range_encodes_semi_constrained():
    """13.2.3. This branch was unreachable while a scalar bound was compared against the
    UNBOUNDED sentinel TUPLE, which sent `INTEGER (0..MAX)` into int(None)."""
    from bcir.asn1.constraints import ValueRange

    kind = Sequence(
        (Component("v", Primitive(Universal.INTEGER, "INTEGER", ValueRange(0, None))),), name="S"
    )
    for variant in (PerVariant.ALIGNED, PerVariant.UNALIGNED):
        for value in (0, 5, 300, 70000):
            data = encode_per(kind, {"v": value}, variant=variant)
            assert decode_per(data, kind, variant=variant) == {"v": value}
