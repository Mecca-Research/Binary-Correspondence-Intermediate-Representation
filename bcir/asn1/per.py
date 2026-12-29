"""X.691 (2021) Packed Encoding Rules — ALIGNED and UNALIGNED, BASIC and CANONICAL.

PER is the suite's first *compact* encoding, and it differs from BER/DER/OER in three
structural ways that shape this whole module:

1. **No tags.** What a type is called and how it is tagged changes nothing in its encoding
   (X.691 §10.4.1, §10.6.3), except for the canonical ordering of §10.2.
   So a `Component(tag=N)` in our schema contributes nothing to a PER encoding, and a PER
   encoding is not self-delimiting without the type (§7.2).
2. **Bits, not octets.** The unit of composition is a *field-list* of bit-fields (§10.5).
   Only the outermost value is padded out to an octet boundary (§11.1.3/§11.1.4), and in the
   UNALIGNED variant not even that where a BIT STRING contains it (§11.1.3.2).
3. **Constraints choose the encoding.** A PER-visible constraint (§10.3) is not a
   validation rule here, it is the *width*. `INTEGER (0..255)` occupies exactly eight bits
   with no length determinant; the same type with no constraint costs a length determinant
   plus a minimum-octets 2's-complement field.

The ALIGNED/UNALIGNED split is a genuine cost trade rather than a configuration: ALIGNED
inserts padding so that multi-octet fields start on octet boundaries (cheaper to read,
larger on the wire), UNALIGNED never pads (smaller, more bit-shifting). Both are emitted.

The canonical/basic split follows the same "DER out, BER in" discipline the rest of the
rail uses: BCIR emits CANONICAL-PER and accepts BASIC-PER. Per §7.5, CANONICAL-PER is a
restriction of BASIC-PER's implementation-dependent choices, so every canonical encoding is
already a legal basic one. A rule holds for both unless its clause says otherwise (§7.10), and
few do. What a decoder of BASIC-PER reads, clause by clause:

* **What BASIC-PER leaves to its sender**, who may take either spelling of the one value. A DEFAULT
  component of a composite type (§3.7.5), sent at its default or left out (§19.5), the additions and
  the members of a version bracket like the root's. The order of a SET OF's elements (§22.1, §22.2).
  Both hold in an open type too, whose octets are a complete encoding (§11.2.1). Two more change no
  spelling here: the escape sequences of the ISO 2022 strings (§30.6.1), which BCIR has none of, and
  the transfer syntax of what an EMBEDDED PDV, an EXTERNAL or a CHARACTER STRING holds (§7.6), whose
  octets are its value. The clauses of those three types (§28, §29, §31) leave a sender no choice.
* **What is fixed for both, and read under BASIC-PER though a sender did not keep to it**, since it
  says one value and no other: 0 bits at the end of a named bit string that §16.2 and §16.3 take
  away, a DEFAULT of a simple type sent at its default (§19.5), the extension bit set over a bitmap
  that names no addition (§19.1, §19.8 NOTE), a version bracket sent with no value in it (§19.9), and
  a time that X.680 admits and X.690 §11.7 or §11.8 does not (§10.6.5 holds both rule sets to these).
  No encoder here writes one of them, whichever the rules.
* **What is fixed for both and refused by both.** The minimum octets of a whole number (§11.5.7.4,
  §11.7.4, §11.8.2), the one-octet length below 128 (§11.9.3.6), the largest fragments first
  (§11.9.3.8), the short forms of a normally small number up to 63 (§11.6.1) and of a normally small
  length up to 64 (§11.9.3.4), the extension bit of a value that is in the root (§13.1, §16.6, §17.3,
  §20.4, §30.4), REAL's one spelling (§15.2, X.690 §11.3), padding of 0 bits (§11.1, §11.2) and none
  for what a BIT STRING contains under UNALIGNED (§11.1.3.2). Here a longer spelling is a second
  spelling of one value under BASIC-PER as well, so every PER decoder refuses it: this one, the C twin
  (`runtime/c/bcir_per.c`) and the generated codecs (`cgen.py`).
"""

from __future__ import annotations

from bisect import bisect_left
from enum import Enum

from .codec import NULL, Asn1Error, require_null
from .constraints import (
    UNBOUNDED,
    real_spelling_held,
    real_violation_of,
    root_size_bounds,
    root_value_bounds,
    size_ranges,
)
from .pdv import external_violation
from .per_time import PER_TIMES
from .schema import (
    Asn1Type,
    Carrier,
    Choice,
    Component,
    Contained,
    Later,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    addition_defaults,
    additions_violation,
    choice_parts,
    comparable,
    empty_element,
    finished,
    flat_components,
    hold_later,
    holds_default,
    in_message,
    later_octets,
    one_message,
    open_octets,
    opened,
    require_components,
    require_items,
    resolve,
    settled_bits,
    split_root,
    string_octets,
    through,
    unknown_components,
)
from .tags import Tag, Universal
from .values import (
    CONTENTS_CODECS,
    BitString,
    char_admitted,
    contents_octets,
    contents_value,
    padding_set,
    set_of_key,
    set_of_order_break,
    time_violation,
    trimmed_bits,
    value_shown,
)

# X.691 §33.2. joint-iso-itu-t(2) asn1(1) packed-encoding(3), then basic(0)/canonical(1)
# and aligned(0)/unaligned(1). Same shape as the OER pair in `oer.py`.
BASIC_PER_ALIGNED_OID: tuple[int, ...] = (2, 1, 3, 0, 0)
BASIC_PER_UNALIGNED_OID: tuple[int, ...] = (2, 1, 3, 0, 1)
CANONICAL_PER_ALIGNED_OID: tuple[int, ...] = (2, 1, 3, 1, 0)
CANONICAL_PER_UNALIGNED_OID: tuple[int, ...] = (2, 1, 3, 1, 1)

#: §11.9.3.8: fragmentation kicks in at 16K units and moves in multiples of 16K.
_FRAG_UNIT = 16 * 1024
#: §11.9.3.6/§11.9.3.7 thresholds for the one- and two-octet unconstrained length forms.
_LEN_1_OCTET_MAX = 127
_LEN_2_OCTET_MAX = 16 * 1024
#: §11.9.1/§20.2: 64K is the point past which an upper bound stops being usable as a
#: constrained length determinant and the unconstrained form is used instead.
_64K = 64 * 1024


class PerVariant(Enum):
    """§7.7: the two variants. They do not interwork (§7.8)."""

    ALIGNED = "aligned"
    UNALIGNED = "unaligned"


class PerRules(Enum):
    """§7.4/§7.5: BASIC-PER accepted on input, CANONICAL-PER emitted."""

    BASIC = "basic"
    CANONICAL = "canonical"


def rules_oid(rules: PerRules, variant: PerVariant) -> tuple[int, ...]:
    """The §33.2 object identifier naming one of the four algorithms."""
    return {
        (PerRules.BASIC, PerVariant.ALIGNED): BASIC_PER_ALIGNED_OID,
        (PerRules.BASIC, PerVariant.UNALIGNED): BASIC_PER_UNALIGNED_OID,
        (PerRules.CANONICAL, PerVariant.ALIGNED): CANONICAL_PER_ALIGNED_OID,
        (PerRules.CANONICAL, PerVariant.UNALIGNED): CANONICAL_PER_UNALIGNED_OID,
    }[(rules, variant)]


def bits_for_range(range_: int) -> int:
    """§11.5.6: the minimum number of bits that can represent `range` distinct values.

    The clause states it as an inequality -- m + 1 bits, where 2^m < range <= 2^(m+1) --
    which is ceil(log2(range)). §11.5.4 makes a range of 1 encode to an
    empty bit-field, i.e. zero bits. The intact ALIGNED table in §11.5.7.1 is the same
    function (range 2 -> 1 bit, 3..4 -> 2, 5..8 -> 3, ... 129..255 -> 8), which is what
    pins the reading: the two clauses have to agree on the bit-field case.
    """
    if range_ <= 1:
        return 0
    return (range_ - 1).bit_length()


#: The eight bits of each octet, first to last.
_OCTET_BITS = tuple(tuple(octet >> shift & 1 for shift in range(7, -1, -1)) for octet in range(256))
#: The digits that `int` reads in base 2, by a bit.
_DIGITS = bytes.maketrans(b"\x00\x01", b"01")


class BitWriter:
    """A field-list under construction (§10.5): bits, plus the ALIGNED padding rule.

    `put_bits` appends an unaligned bit-field. `align()` implements §11.1.4 -- in the
    ALIGNED variant, zero bits are inserted so that an octet-aligned bit-field starts on an
    octet boundary; in the UNALIGNED variant it is a no-op: each field begins where the one
    before it ends (§11.1.3).
    """

    __slots__ = ("bits", "marks", "variant")

    def __init__(self, variant: PerVariant) -> None:
        self.bits: list[int] = []
        #: Where the zero bits before each octet-aligned field begin and end, in the ALIGNED variant.
        self.marks: list[tuple[int, int]] = []
        self.variant = variant

    def __len__(self) -> int:
        return len(self.bits)

    def put_bit(self, bit: int) -> None:
        self.bits.append(1 if bit else 0)

    def put_bits(self, value: int, width: int) -> None:
        """§11.3: non-negative-binary-integer into a bit-field of `width` bits."""
        if width < 0:
            raise Asn1Error("PER: negative bit-field width")
        if width and (value < 0 or value >> width):
            raise Asn1Error(f"PER: value {value_shown(value)} does not fit in {width} bits")
        self.bits += [value >> shift & 1 for shift in range(width - 1, -1, -1)]

    def put_octets(self, data: bytes) -> None:
        for octet in data:
            self.bits += _OCTET_BITS[octet]

    def align(self) -> None:
        if self.variant is PerVariant.ALIGNED:
            before = len(self.bits)
            self.bits += (0,) * (-before % 8)
            self.marks.append((before, len(self.bits)))

    def put_fields(self, other: BitWriter) -> None:
        """The fields that `other` has, written on their own, as if they had been written here: their
        bits, with an octet-aligned one aligned anew."""
        written = 0
        for before, after in other.marks:
            self.bits += other.bits[written:before]
            self.align()
            written = after
        self.bits += other.bits[written:]

    def to_bytes(self) -> bytes:
        """§11.1.3.1/§11.1.4: pad the complete encoding out to a whole number of octets.

        An empty encoding becomes a single zero octet -- an outermost value always occupies
        at least one octet, even when the type carries no information (a NULL, or an INTEGER
        constrained to a single value).
        """
        bits = self.bits
        if not bits:
            return b"\x00"
        packed = bytes(bits).translate(_DIGITS) + b"0" * (-len(bits) % 8)
        return int(packed, 2).to_bytes(len(packed) // 8, "big")

    def to_bit_string(self) -> BitString:
        """§11.1.3.2: the complete encoding in an ASN.1 bit string, in the UNALIGNED variant: the bits
        of the fields with no padding, and a single 0 bit where there are none."""
        return BitString(self.to_bytes(), -max(1, len(self.bits)) % 8)


class BitReader:
    """The decoding counterpart of `BitWriter`, over a fixed octet string, or the first `size` bits of one."""

    __slots__ = ("_limit", "data", "marks", "pos", "variant")

    def __init__(self, data: bytes, variant: PerVariant, size: int | None = None) -> None:
        self.data = data
        self.pos = 0
        #: As in a `BitWriter`.
        self.marks: list[tuple[int, int]] = []
        self.variant = variant
        self._limit = len(data) * 8 if size is None else size

    def get_bit(self) -> int:
        if self.pos >= self._limit:
            raise Asn1Error("PER: truncated encoding (ran out of bits)")
        byte = self.data[self.pos >> 3]
        bit = (byte >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return bit

    def get_bits(self, width: int) -> int:
        if width < 0:
            raise Asn1Error("PER: negative bit-field width")
        if self.pos + width > self._limit:
            raise Asn1Error("PER: truncated encoding (bit-field runs past the end)")
        value = self._between(self.pos, self.pos + width)
        self.pos += width
        return value

    def _between(self, start: int, end: int) -> int:
        octets = int.from_bytes(self.data[start >> 3 : (end + 7) >> 3], "big")
        return octets >> (-end % 8) & ((1 << (end - start)) - 1)

    def get_octets(self, count: int) -> bytes:
        if count < 0:
            raise Asn1Error("PER: negative octet count")
        return self.get_bits(8 * count).to_bytes(count, "big")

    def align(self) -> None:
        if self.variant is PerVariant.ALIGNED:
            before = self.pos
            while self.pos % 8:
                # §11.1.4 pads with ZERO bits. A non-zero pad bit is a malformed encoding,
                # not a spelling choice -- refusing it keeps the decoder from silently
                # accepting two distinct octet strings as the same abstract value.
                if self.get_bit():
                    raise Asn1Error("PER: non-zero pad bit before an octet-aligned field")
            self.marks.append((before, self.pos))

    def octets_since(self, start: int) -> bytes:
        """The fields read from the bit `start` on, as a complete encoding of their own (§11.1): what
        `BitWriter.to_bytes` gives of them, whatever bit of an octet they began at here."""
        fields, width, written = [], 0, start
        ends = self.marks[bisect_left(self.marks, (start, start)) :]
        for before, after in (*ends, (self.pos, self.pos)):
            if before > written:
                fields.append(f"{self._between(written, before):0{before - written}b}")
                width += before - written
            fields.append("0" * (-width % 8))
            width += -width % 8
            written = after
        return int("".join(fields), 2).to_bytes(width // 8, "big") if width else b"\x00"


# --------------------------------------------------------------------------------------
# §11.5-§11.8: the whole-number encodings.
# --------------------------------------------------------------------------------------


def _minimal_unsigned(data: bytes, clause: str) -> int:
    """A non-negative-binary-integer in "the minimum number of octets" (§11.3.6).

    A leading zero octet before another octet is a longer spelling of the same value, and
    BASIC-PER grants no choice here: `a0 00 00 00 00 00 05` for INTEGER (0..2^40) is five in
    six octets, where the encoder writes `00 05`. One predicate for the three sites (§11.5.7.4,
    §11.7.4 and §11.6.2's semi-constrained number), the C twin's `minimal_unsigned`.
    """
    if len(data) > 1 and data[0] == 0:
        raise Asn1Error(
            f"PER {clause}: {value_shown(data)} spells {value_shown(int.from_bytes(data, 'big'))} "
            f"in more than the minimum number of octets (a leading zero octet)"
        )
    return int.from_bytes(data, "big")


def _minimal_signed(data: bytes) -> int:
    """§11.8.2: a 2's-complement-binary-integer in "the minimum number of octets".

    A first octet of all zeros before a clear sign bit, or of all ones before a set one, only
    repeats the sign: `02 00 05` is five, whose spelling is `01 05`.
    """
    if len(data) > 1 and (
        (data[0] == 0x00 and data[1] < 0x80) or (data[0] == 0xFF and data[1] >= 0x80)
    ):
        number = int.from_bytes(data, "big", signed=True)
        raise Asn1Error(
            f"PER 11.8.2: {value_shown(data)} spells {value_shown(number)} in more than the minimum "
            f"number of octets (a first octet that only repeats the sign)"
        )
    return int.from_bytes(data, "big", signed=True)


def _two_octet_length(first: int, reader: BitReader) -> int:
    """§11.9.3.7: the two-octet length, which §11.9.3.6 leaves to counts of 128 and more.

    `80 05` is five in the form a count below 128 never takes; its spelling is `05`.
    """
    count = ((first & 0x3F) << 8) | reader.get_bits(8)
    if count <= _LEN_1_OCTET_MAX:
        raise Asn1Error(
            f"PER 11.9.3.6: a length of {count} takes the one-octet form, not the two-octet "
            f"form of 11.9.3.7"
        )
    return count


def _encode_constrained(writer: BitWriter, value: int, lower: int, upper: int) -> None:
    """§11.5: a constrained whole number, in whichever of the five cases applies."""
    if value < lower or value > upper:
        raise Asn1Error(f"PER: {value_shown(value)} outside the constrained range {lower}..{upper}")
    range_ = upper - lower + 1  # §11.5.3
    if range_ == 1:  # §11.5.4: empty bit-field
        return
    offset = value - lower
    if writer.variant is PerVariant.UNALIGNED:  # §11.5.6
        writer.put_bits(offset, bits_for_range(range_))
        return
    if range_ <= 255:  # §11.5.7.1 the bit-field case
        writer.put_bits(offset, bits_for_range(range_))
    elif range_ == 256:  # §11.5.7.2 the one-octet case
        writer.align()
        writer.put_bits(offset, 8)
    elif range_ <= _64K:  # §11.5.7.3 the two-octet case
        writer.align()
        writer.put_bits(offset, 16)
    else:  # §11.5.7.4 the indefinite length case
        octets = max(1, (offset.bit_length() + 7) // 8)
        length_upper = max(1, ((range_ - 1).bit_length() + 7) // 8)
        # §13.2.6 a): the length is itself a constrained whole number, lb=1 and ub=the
        # octet count needed to hold the range.
        _encode_constrained(writer, octets, 1, length_upper)
        writer.align()
        writer.put_octets(offset.to_bytes(octets, "big"))


def _decode_constrained(reader: BitReader, lower: int, upper: int) -> int:
    range_ = upper - lower + 1
    if range_ == 1:
        return lower
    if reader.variant is PerVariant.UNALIGNED:
        offset = reader.get_bits(bits_for_range(range_))
    elif range_ <= 255:
        offset = reader.get_bits(bits_for_range(range_))
    elif range_ == 256:
        reader.align()
        offset = reader.get_bits(8)
    elif range_ <= _64K:
        reader.align()
        offset = reader.get_bits(16)
    else:
        length_upper = max(1, ((range_ - 1).bit_length() + 7) // 8)
        octets = _decode_constrained(reader, 1, length_upper)
        reader.align()
        offset = _minimal_unsigned(reader.get_octets(octets), "11.5.7.4")
    # §11.5.3: the offset names a value in [0, range). A range that is not a power of two
    # leaves the widest bit patterns UNUSED, and a conforming encoder never writes one -- so
    # reading one back is a malformed encoding, not a value. Rejecting here is what keeps the
    # decoder inside the schema's value set: without it UNALIGNED `c0` for INTEGER (0..2)
    # decoded to 3, a number the type does not contain, at a trust boundary.
    if offset >= range_:
        raise Asn1Error(
            f"PER 11.5.3: constrained value offset {value_shown(offset)} is outside the range's "
            f"{range_} values (a bit pattern no conforming encoder produces)"
        )
    return lower + offset


def _encode_normally_small(writer: BitWriter, value: int) -> None:
    """§11.6: a small non-negative whole number whose size is potentially unlimited."""
    if value < 0:
        raise Asn1Error("PER: a normally small whole number cannot be negative")
    if value <= 63:  # §11.6.1
        writer.put_bit(0)
        writer.put_bits(value, 6)
        return
    writer.put_bit(1)  # §11.6.2 -> semi-constrained, lb=0
    _encode_semi_constrained(writer, value, 0)


def _decode_normally_small(reader: BitReader) -> int:
    if reader.get_bit() == 0:
        return reader.get_bits(6)
    value = _decode_semi_constrained(reader, 0)
    if value <= 63:
        raise Asn1Error(
            f"PER 11.6.1: the normally small number {value} takes the 6-bit form, not "
            f"11.6.2's semi-constrained one"
        )
    return value


def _encode_semi_constrained(writer: BitWriter, value: int, lower: int) -> None:
    """§11.7: offset from `lower` in the minimum octets, with a length determinant."""
    if value < lower:
        raise Asn1Error(f"PER: {value_shown(value)} is below the lower bound {lower}")
    offset = value - lower
    _encode_number_octets(writer, offset.to_bytes(max(1, (offset.bit_length() + 7) // 8), "big"))


def _encode_number_octets(writer: BitWriter, octets: bytes) -> None:
    """§13.2.6 b): a whole number's octets by §11.9 after an unconstrained length, which from 16K
    octets fragments like any other -- the case §13's note calls "not of any practical interest, but
    specified for completeness". This rail refused it until IF-4h, whose C carries it."""

    def emit(start: int, stop: int) -> None:
        writer.align()
        writer.put_octets(octets[start:stop])

    _encode_length_and_payload(writer, len(octets), 0, None, emit)


def _decode_number_octets(reader: BitReader) -> bytes:
    chunks: list[bytes] = []

    def consume(count: int) -> None:
        reader.align()
        chunks.append(reader.get_octets(count))

    _decode_length_and_payload(reader, 0, None, consume)
    return b"".join(chunks)


def _decode_semi_constrained(reader: BitReader, lower: int) -> int:
    octets = _decode_number_octets(reader)
    if not octets:
        # §11.7.4 encodes the offset into "the minimum number of octets", and the minimum for
        # an offset of zero is one octet holding zero -- never none. See _decode_unconstrained.
        raise Asn1Error(
            "PER 11.7.4: a semi-constrained whole number needs at least one "
            "contents octet; a zero length determinant is malformed"
        )
    return lower + _minimal_unsigned(octets, "11.7.4")


def _encode_unconstrained(writer: BitWriter, value: int) -> None:
    """§11.8: 2's-complement into the minimum octets, with a length determinant.

    The octet count is the two's-complement minimum, which is NOT `bit_length() + 8 // 8` for
    a negative value: `bit_length` reports the MAGNITUDE's width, so it over-counts at exactly
    the signed boundaries where the magnitude needs the extra bit but the two's-complement
    value does not. -128 came out as two octets (`ff80`) where one (`80`) is the minimum, and
    -32768 as three. Since `encode_per` defaults to CANONICAL-PER and §11.8 asks for the
    minimum form, that was a non-canonical encoding from the canonical encoder. Biasing a
    negative by one before measuring is what makes the boundary land on the right side.
    """
    octets = (value + (1 if value < 0 else 0)).bit_length() // 8 + 1
    _encode_number_octets(writer, value.to_bytes(octets, "big", signed=True))


def _decode_unconstrained(reader: BitReader) -> int:
    octets = _decode_number_octets(reader)
    if not octets:
        # §11.8.2: the value occupies "the minimum number of octets", and there is no
        # two's-complement spelling of any integer in zero octets. Python would have read
        # int.from_bytes(b"", signed=True) as 0, so b"\x00" decoded as a valid zero whose real
        # encoding is b"\x01\x00" -- a second spelling admitted at the trust boundary.
        raise Asn1Error(
            "PER 11.8.2: an unconstrained whole number needs at least one "
            "contents octet; a zero length determinant is malformed"
        )
    return _minimal_signed(octets)


# --------------------------------------------------------------------------------------
# §11.9: length determinants.
# --------------------------------------------------------------------------------------


def _encode_unconstrained_length(writer: BitWriter, count: int) -> None:
    """§11.9.3.6/§11.9.3.7: the one- and two-octet unconstrained length forms.

    The fragmented form (§11.9.3.8) is `_encode_length_and_payload`'s, which has the payload
    to split; it calls this for the length below 16K that ends one, and so does a normally
    small length (`_encode_additions_present` splits one at or past 16K).
    """
    writer.align()
    if count <= _LEN_1_OCTET_MAX:
        writer.put_bits(count, 8)
    elif count < _LEN_2_OCTET_MAX:
        writer.put_bit(1)
        writer.put_bit(0)
        writer.put_bits(count, 14)
    else:
        raise Asn1Error(
            f"PER: length {count} needs the §11.9.3.8 fragmented form, which this call "
            f"site cannot produce"
        )


def _decode_unconstrained_length(reader: BitReader) -> int:
    reader.align()
    first = reader.get_bits(8)
    if not first & 0x80:
        return first
    if not first & 0x40:
        return _two_octet_length(first, reader)
    raise Asn1Error("PER: fragmented length determinant in a context that cannot be fragmented")


def _length_bounds(size) -> tuple[int, int | None]:
    """Turn an effective size constraint into the (lb, ub) pair §11.9 wants."""
    if size is None:
        return 0, None
    low, high = size
    lower = 0 if low is UNBOUNDED or low is None else int(low)
    upper = None if high is UNBOUNDED or high is None else int(high)
    if upper is not None and upper >= _64K:
        # §20.2/§11.9.1: an upper bound at or past 64K is not usable as a constrained
        # length determinant, so the type behaves as though it were unbounded.
        upper = None
    return lower, upper


def _encode_length_and_payload(
    writer: BitWriter,
    count: int,
    lower: int,
    upper: int | None,
    emit,
) -> None:
    """§11.9.3.3/§11.9.3.5-§11.9.3.8: a length determinant, then the material.

    `emit(start, stop)` appends the half-open unit range to the writer. Passing a range
    rather than pre-built bytes is what lets the fragmentation path in §11.9.3.8 hand out
    16K-unit slices for octets, characters *and* SEQUENCE OF components with one code path.
    """
    if upper is not None:
        # §11.9.3.3: constrained, ub < 64K -- the length is a constrained whole number and
        # there is never fragmentation. `_encode_constrained` refuses a count outside
        # [lower, upper], so the bound is enforced on this path already.
        _encode_constrained(writer, count, lower, upper)
        if count:
            emit(0, count)
        return
    # The unconstrained forms carry no bound, so nothing below would notice a count under
    # `lower` -- and `_length_bounds` reaches here for SIZE(5..MAX) and for any ub at or past
    # 64K, where the LOWER endpoint is still part of the type. Checking it is what stops
    # `OCTET STRING (SIZE(5..MAX))` from emitting a one-octet value.
    if count < lower:
        raise Asn1Error(
            f"PER 11.9: {count} unit(s) is below the size constraint's lower bound {lower}"
        )
    start = 0
    while True:
        remaining = count - start
        if remaining >= _FRAG_UNIT:
            blocks = min(4, remaining // _FRAG_UNIT)  # §11.9.3.8.1
            chunk = blocks * _FRAG_UNIT
            writer.align()
            writer.put_bits(0xC0 | blocks, 8)  # §11.9.3.8
            emit(start, start + chunk)
            start += chunk
            # §11.9.3.8.3 NOTE: a final fragment that exactly fills the last block is still
            # followed by a zero length, so the loop always emits a terminating short form.
            continue
        _encode_unconstrained_length(writer, remaining)
        if remaining:
            emit(start, count)
        return


def _decode_length_and_payload(
    reader: BitReader,
    lower: int,
    upper: int | None,
    consume,
) -> int:
    """The decoding counterpart. `consume(n)` reads `n` units; returns the total count."""
    if upper is not None:
        count = _decode_constrained(reader, lower, upper)
        if count:
            consume(count)
        return count
    total = _decode_unconstrained_count(reader, consume)
    # The mirror of the encoder's check: the unconstrained forms carry no bound, so a peer
    # can spell a count below the type's declared lower endpoint and nothing above would
    # notice. Admitting it would put a value outside the ASN.1 type into the caller's hands.
    if total < lower:
        raise Asn1Error(
            f"PER 11.9: decoded {total} unit(s), below the size constraint's lower bound {lower}"
        )
    return total


def _decode_unconstrained_count(reader: BitReader, consume) -> int:
    """§11.9.3.6-§11.9.3.8's unconstrained determinant, looping over any fragments."""
    total = 0
    small = False  # the last fragment was fewer than four blocks
    while True:
        reader.align()
        first = reader.get_bits(8)
        if not first & 0x80:
            if first:
                consume(first)
            return total + first
        if not first & 0x40:
            count = _two_octet_length(first, reader)
            consume(count)
            return total + count
        blocks = first & 0x3F
        if not 1 <= blocks <= 4:  # §11.9.3.8 restricts m to 1..4
            raise Asn1Error(f"PER: fragment block count {blocks} outside 1..4")
        if small:
            # §11.9.3.8.1 takes as many blocks as the units left allow, up to four: a fragment
            # of fewer leaves fewer than 16K units, so only the final length may follow it.
            # Another fragment here is a second spelling of the same count, which this decoder
            # read and cgen's generated C refuses.
            raise Asn1Error(
                "PER 11.9.3.8.1: a fragment follows one of fewer than four blocks; the count "
                "takes the largest fragments first"
            )
        small = blocks < 4
        chunk = blocks * _FRAG_UNIT
        consume(chunk)
        total += chunk


# --------------------------------------------------------------------------------------
# Type dispatch.
# --------------------------------------------------------------------------------------

#: §30.1: the known-multiplier types. Only these have PER-visible size and permitted
#: alphabet constraints; everything else falls to §30.6 (base encoding + octet length).
_KNOWN_MULTIPLIER: dict[int, tuple[int, int]] = {
    Universal.NUMERIC_STRING: (32, 57),
    Universal.PRINTABLE_STRING: (32, 122),
    Universal.VISIBLE_STRING: (32, 126),
    Universal.IA5_STRING: (0, 127),
    Universal.BMP_STRING: (0, (1 << 16) - 1),
    Universal.UNIVERSAL_STRING: (0, (1 << 32) - 1),
}

#: X.680 §43 canonical order for the two types whose full range is not contiguous.
_NUMERIC_ALPHABET = " 0123456789"
_PRINTABLE_ALPHABET = " '()+,-./0123456789:=?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _alphabet_of(kind: Primitive) -> str | None:
    """The effective permitted alphabet (§10.3.12) as an ordered string, or None: the characters
    of the type its constraint keeps (`constraints.type_alphabet`)."""
    from .constraints import Constraint, type_alphabet

    constraint = kind.constraint
    if isinstance(constraint, Constraint):
        alphabet = type_alphabet(kind.universal, constraint)
        if alphabet is not None:
            if not alphabet:
                raise Asn1Error(
                    f"PER: {kind.name}'s permitted alphabet holds no character of the type "
                    f"(X.680 51.7)"
                )
            return "".join(sorted(alphabet))
    return default_alphabet(kind.universal)


def _bits_a_character(count: int, variant: PerVariant) -> int:
    """§30.5.2: the bits that each character of an alphabet of `count` takes. In the UNALIGNED variant the
    fewest that tell them apart, which for one character is none; in the ALIGNED one the least power of two
    that is no less, which for one character is 1."""
    fewest = bits_for_range(count)
    return 1 << max(0, fewest - 1).bit_length() if variant is PerVariant.ALIGNED else fewest


def char_bits_for(
    universal: int, alphabet: str | None, variant: PerVariant
) -> tuple[int, dict[str, int], dict[int, str]]:
    """§30.5.2-§30.5.4: bits per character, and the value map in force.

    §30.5.4 a) keeps the natural code value when it fits in `b` bits; otherwise b) renumbers
    the permitted characters 0..N-1 in canonical order. Doing the fit test explicitly is
    what makes IA5String cost 7 bits unaligned while a `FROM("0".."9")` alphabet costs 4.

    Takes the effective alphabet rather than a type, so the oracle (which reads a live
    `Primitive`) and E1's plan-driven emitter (which reads a descriptor) share ONE
    definition of the §30.5 arithmetic. The schema-reading half — deciding *what* the
    effective alphabet is — is where the two legitimately differ.
    """
    low, high = _KNOWN_MULTIPLIER[universal]
    if alphabet is None:
        count = high - low + 1
        bits = _bits_a_character(count, variant)
        if high <= (1 << bits) - 1:
            return bits, {}, {}
        forward = {chr(low + i): i for i in range(count)}
        return bits, forward, {v: k for k, v in forward.items()}
    count = len(alphabet)
    bits = _bits_a_character(count, variant)
    if max(ord(ch) for ch in alphabet) <= (1 << bits) - 1:
        return bits, {}, {}
    forward = {ch: index for index, ch in enumerate(alphabet)}
    return bits, forward, {v: k for k, v in forward.items()}


def char_code(universal: int, alphabet: str | None, forward: dict, ch: str, what: str) -> int:
    """§30.5.4: one character's code -- its index in the effective alphabet when renumbered, its
    natural value otherwise -- or a refusal for a character the alphabet does not hold. The one
    check every PER string writer makes (this rail and E1's plan emitter). A renumbered alphabet
    looked the character up unguarded, so a NumericString carrying `a` raised KeyError; and the
    natural path held a character only to the type's code RANGE, so PrintableString, whose 74
    characters are spelled in their 7-bit natural codes, carried `!` and `*` (IF-4e)."""
    if forward:
        code = forward.get(ch)
        if code is None:
            raise Asn1Error(
                f"{what}: character {ch!r} is outside the effective permitted alphabet "
                f"(X.691 30.5.4)"
            )
        return code
    code = ord(ch)
    low, high = _KNOWN_MULTIPLIER[universal]
    if not low <= code <= high:
        raise Asn1Error(
            f"{what}: character {ch!r} (code {code}) is outside the type's repertoire {low}..{high}"
        )
    if not char_admitted(universal, code):
        raise Asn1Error(f"{what}: character {ch!r} (code {code}) is outside the type's repertoire")
    if alphabet is not None and ch not in alphabet:
        raise Asn1Error(
            f"{what}: character {ch!r} is outside the effective permitted alphabet (X.691 30.5.4)"
        )
    return code


def char_of(universal: int, alphabet: str | None, back: dict, raw: int, what: str) -> str:
    """The decoding half of `char_code`: a code read off the wire as its character, or a
    refusal. A renumbered alphabet's unused codes (NumericString's 11..15 in four bits) raised
    KeyError on a peer's input, and natural codes inside the type's range but outside its
    alphabet (`!` to a PrintableString) were read as characters the type does not hold."""
    if back:
        ch = back.get(raw)
        if ch is None:
            raise Asn1Error(
                f"{what}: character code {raw} names no character of the effective permitted "
                f"alphabet (X.691 30.5.4)"
            )
        return ch
    low, high = _KNOWN_MULTIPLIER[universal]
    if not low <= raw <= high:
        raise Asn1Error(
            f"{what}: character code {raw} is outside the type's repertoire {low}..{high}"
        )
    if not char_admitted(universal, raw):
        raise Asn1Error(f"{what}: character code {raw} is outside the type's repertoire")
    ch = chr(raw)
    if alphabet is not None and ch not in alphabet:
        raise Asn1Error(
            f"{what}: character code {raw} is outside the effective permitted alphabet "
            f"(X.691 30.5.4)"
        )
    return ch


def default_alphabet(universal: int) -> str | None:
    """The repertoire X.680 §43 fixes for a type whose constraint restricts nothing.

    Only NumericString and PrintableString have one: their full ranges are not contiguous,
    so §30.5.4 b)'s renumbering needs the canonical order written out. Every other
    known-multiplier type's range is contiguous and `char_bits_for` derives it.
    """
    if universal == Universal.NUMERIC_STRING:
        return _NUMERIC_ALPHABET
    if universal == Universal.PRINTABLE_STRING:
        return _PRINTABLE_ALPHABET
    return None


def _char_bits(kind: Primitive, variant: PerVariant) -> tuple[int, dict[str, int], dict[int, str]]:
    return char_bits_for(kind.universal, _alphabet_of(kind), variant)


def _value_bounds(kind: Primitive) -> tuple[tuple[object, object], bool]:
    """The extension ROOT's value bounds plus the §13.1 extensibility flag."""
    from .constraints import Constraint

    if isinstance(kind.constraint, Constraint):
        return root_value_bounds(kind.constraint)
    return UNBOUNDED, False


def _size_bounds(kind) -> tuple[int, int | None, bool]:
    """Length bounds in §11.9's (lb, ub) shape, plus the extensibility flag.

    A type whose SIZE carries an extension marker is extensible for PER (§10.3.9 read with
    §17.3/§20.4/§30.4), and the bounds returned here are the ROOT's -- the width used when
    the extension bit says the value is inside it.
    """
    from .constraints import Constraint

    constraint = getattr(kind, "constraint", None)
    if isinstance(constraint, Constraint):
        bounds, extensible = root_size_bounds(constraint)
        lower, upper = _length_bounds(bounds)
        return lower, upper, extensible
    return 0, None, False


def _size_root(kind) -> tuple[int, int | None]:
    """The SIZE extension root's own bounds, `ub` None where there is none. §11.9's pair from
    `_size_bounds` forgets an upper bound at or past 64K, as a length's range has to: an
    inside-the-root test read from it called 80000 octets inside `SIZE (0..70000, ...)`, and a
    decoder held to it read 80000 octets as a `SIZE (0..70000)` value."""
    from .constraints import Constraint

    constraint = getattr(kind, "constraint", None)
    if not isinstance(constraint, Constraint):
        return 0, None
    (low, high), _ = root_size_bounds(constraint)
    return (0 if low is None else int(low)), (None if high is None else int(high))


def _size_inside(kind, count: int) -> bool:
    low, high = _size_root(kind)
    return count >= low and (high is None or count <= high)


def _size_verdict(kind, count: int, extended: bool, unit: str) -> None:
    """The one check every PER size decode ends with (§16.6, §17.3, §20.4, §30.4). A count read
    after the extension bit is OUTSIDE the root, since one inside takes the root form (accepting
    the bit there gave every root value a second spelling); a count read without it is inside,
    which §11.9's length range checks only below 64K. cgen's C holds INTEGER the same way."""
    inside = _size_inside(kind, count)
    if extended and inside:
        raise Asn1Error(
            f"PER: {count} {unit} is inside {kind.name}'s SIZE root, yet the extension bit is "
            f"set; a value inside the root takes the root form"
        )
    if not extended and not inside:
        raise Asn1Error(f"PER 11.9: {count} {unit} is outside {kind.name}'s SIZE root")


def _size_extension_bit(writer: BitWriter, kind, count: int, extensible: bool) -> bool:
    """§16.6, §17.3, §20.4, §30.4: the extension bit an extensible SIZE takes, zero inside the
    root and one outside it, and whether the count is outside; a non-extensible SIZE refuses a
    count outside it here, which §11.9's length range checks only below 64K."""
    inside = _size_inside(kind, count)
    if extensible:
        writer.put_bit(0 if inside else 1)
        return not inside
    if not inside:
        raise Asn1Error(f"PER 11.9: {count} unit(s) is outside {kind.name}'s SIZE")
    return False


def _enum_additions(kind) -> list[int]:
    """§14.1: an extensible ENUMERATED's additions, by enumeration index -- the order they are
    defined in, which X.680 20.3 makes ascending -- or none."""
    if not kind.enum_extensible:
        return []
    return [number for _name, number in kind.enum_extension or ()]


def _encode_integer_root(writer: BitWriter, value: int, low, high) -> None:
    """§13.2: the three non-extensible cases, chosen by what the constraint pins down."""
    if low is not None and high is not None:
        if low == high:
            if value != low:  # §13.2.1: single value, no field
                raise Asn1Error(
                    f"PER: {value_shown(value)} is not the single permitted value {low}"
                )
            return
        _encode_constrained(writer, value, int(low), int(high))
    elif low is not None:
        _encode_semi_constrained(writer, value, int(low))  # §13.2.3
    else:
        _encode_unconstrained(writer, value)  # §13.2.4


def _decode_integer_root(reader: BitReader, low, high) -> int:
    if low is not None and high is not None:
        if low == high:
            return int(low)
        return _decode_constrained(reader, int(low), int(high))
    if low is not None:
        return _decode_semi_constrained(reader, int(low))
    return _decode_unconstrained(reader)


def _encode_integer(writer: BitWriter, kind: Primitive, value: int) -> None:
    """§13, including §13.1's extension bit.

    A half-open bound is `None`, not the UNBOUNDED sentinel -- the two were conflated here
    before, which made the §13.2.3 semi-constrained branch unreachable and sent
    `INTEGER (0..MAX)` into `int(None)`.
    """
    (low, high), extensible = _value_bounds(kind)
    if extensible:
        # §13.1: one bit, set when the value falls OUTSIDE the extension root. Outside, the
        # value is encoded unconstrained, because a future version may widen the root and a
        # root-sized field could not carry what it then admits.
        inside = (low is None or value >= low) and (high is None or value <= high)
        writer.put_bit(0 if inside else 1)
        if not inside:
            _encode_unconstrained(writer, value)
            return
    _encode_integer_root(writer, value, low, high)


def _decode_integer(reader: BitReader, kind: Primitive) -> int:
    (low, high), extensible = _value_bounds(kind)
    if extensible and reader.get_bit():
        value = _decode_unconstrained(reader)
        # §13.1: the bit is one only outside the root; inside, a value takes the root form, and
        # reading it here too gave every root value a second spelling (cgen's C refused it).
        if (low is None or value >= low) and (high is None or value <= high):
            raise Asn1Error(
                f"PER 13.1: {value_shown(value)} is inside {kind.name}'s root, yet the extension bit is set; "
                f"a value inside the root takes the root form"
            )
        return value
    value = _decode_integer_root(reader, low, high)
    # A greatest without a least gives the field no width (13.2.4), so a value past it fits there too; the bit in
    # front says that it is outside the root. A type without that bit leaves such a value to the checker.
    if extensible and high is not None and value > high:
        raise Asn1Error(
            f"PER 13.1: {value_shown(value)} is outside {kind.name}'s root, yet the extension bit is not set"
        )
    return value


def _encode_octets(writer: BitWriter, kind, data: bytes) -> None:
    """§17: octet strings. Fixed short lengths stay unaligned; the rest take a length."""
    lower, upper, extensible = _size_bounds(kind)
    count = len(data)
    # §17.3: one bit, set when the LENGTH is outside the extension root. Outside, the length
    # becomes a semi-constrained whole number and the size constraint is ignored.
    if _size_extension_bit(writer, kind, count, extensible):
        lower, upper = 0, None
    if upper is not None and lower == upper:
        if count != upper:
            raise Asn1Error(f"PER: octet string is {count} octets, fixed size is {upper}")
        if upper == 0:  # §17.5
            return
        if upper <= 2:  # §17.6: not octet-aligned
            writer.put_octets(data)
            return
        if upper < _64K:  # §17.7
            writer.align()
            writer.put_octets(data)
            return

    def emit(start: int, stop: int) -> None:
        writer.align()
        writer.put_octets(data[start:stop])

    _encode_length_and_payload(writer, count, lower, upper, emit)  # §17.8


def _decode_octets(reader: BitReader, kind) -> bytes:
    lower, upper, extensible = _size_bounds(kind)
    extended = bool(extensible and reader.get_bit())
    if extended:
        lower, upper = 0, None
    if upper is not None and lower == upper:
        if upper == 0:
            return b""
        if upper <= 2:
            return reader.get_octets(upper)
        if upper < _64K:
            reader.align()
            return reader.get_octets(upper)
    chunks: list[bytes] = []

    def consume(count: int) -> None:
        reader.align()
        chunks.append(reader.get_octets(count))

    _decode_length_and_payload(reader, lower, upper, consume)
    data = b"".join(chunks)
    _size_verdict(kind, len(data), extended, "octet(s)")
    return data


def characters_aligned(lower: int, upper: int | None, bits: int) -> bool:
    """Whether the ALIGNED variant octet-aligns a known-multiplier string's characters.

    `aub` times `b` against 16, and the two subclauses part at exactly 16: a string of one fixed
    length under 64K is aligned when the product is GREATER (X.691 30.5.6), one written after a
    length when it is greater OR EQUAL (30.5.7, and the NOTE under it says so outright). Every
    rail compared with `>` in both, so `IA5String (SIZE (0..2))` -- 2 x 8 bits -- was written
    unaligned, and no conforming peer could read it, nor BCIR a peer's."""
    if upper is None:
        return True
    if lower == upper and upper < _64K:
        return upper * bits > 16
    return upper * bits >= 16


def _encode_known_multiplier(writer: BitWriter, kind: Primitive, text: str) -> None:
    """§30.5: one of the six known-multiplier types."""
    bits, forward, _ = _char_bits(kind, writer.variant)
    alphabet = _alphabet_of(kind)
    lower, upper, extensible = _size_bounds(kind)
    count = len(text)
    # §30.4: zero when the value is within the extension root, one otherwise. Outside, the
    # length is written as that of a string without a SIZE -- the permitted
    # ALPHABET still applies, since an extensible alphabet is not PER-visible at all (§10.3.11)
    # and a non-extensible one is unaffected by the size marker.
    if _size_extension_bit(writer, kind, count, extensible):
        lower, upper = 0, None

    def emit(start: int, stop: int) -> None:
        if characters_aligned(lower, upper, bits):
            writer.align()
        for ch in text[start:stop]:
            # §30.5.4: renumbered or natural, the character is held to the effective alphabet
            # (the natural path checked only the code range, so an unconstrained VisibleString
            # carried the control characters below space, and PrintableString `!`).
            writer.put_bits(char_code(kind.universal, alphabet, forward, ch, kind.name), bits)

    if upper is not None and lower == upper and upper < _64K:
        if count != upper:
            raise Asn1Error(f"PER: string is {count} characters, fixed size is {upper}")
        if count:
            emit(0, count)  # §30.5.6
        return
    _encode_length_and_payload(writer, count, lower, upper, emit)  # §30.5.7


def _decode_known_multiplier(reader: BitReader, kind: Primitive) -> str:
    bits, _, back = _char_bits(kind, reader.variant)
    alphabet = _alphabet_of(kind)
    lower, upper, extensible = _size_bounds(kind)
    extended = bool(extensible and reader.get_bit())
    if extended:
        lower, upper = 0, None
    out: list[str] = []

    def consume(count: int) -> None:
        if not bits:  # an alphabet of one in UNALIGNED PER: the count is all there is of them
            empty_element("PER", kind, count)
        if characters_aligned(lower, upper, bits):
            reader.align()
        for _ in range(count):
            # Checked here rather than after the fact, so the reader stops at the offending
            # character: an unused code, or one outside the effective alphabet.
            raw = reader.get_bits(bits)
            out.append(char_of(kind.universal, alphabet, back, raw, kind.name))

    if upper is not None and lower == upper and upper < _64K:
        if upper:
            consume(upper)
        return "".join(out)
    _decode_length_and_payload(reader, lower, upper, consume)
    _size_verdict(kind, len(out), extended, "character(s)")
    return "".join(out)


def _put_bit_range(writer: BitWriter, value, start: int, stop: int) -> None:
    """Bits [start, stop) of a `BitString`, and never one of its padding bits."""
    width = stop - start
    if width:
        whole = int.from_bytes(value.octets, "big") >> (len(value.octets) * 8 - stop)
        writer.put_bits(whole & ((1 << width) - 1), width)


def _bits_value(raw: int, count: int):
    """`count` bits read as one number, as the `BitString` the rest of the oracle carries:
    the bits in the leading octets, the padding of the last one zero."""
    if not count:
        return BitString(b"", 0)
    pad = (-count) % 8
    return BitString((raw << pad).to_bytes((count + 7) // 8, "big"), pad)


def _encode_bits(writer: BitWriter, kind: Primitive, value) -> None:
    """§16: a bitstring, its bits and never its padding. An extensible SIZE takes one bit, set
    when the length is outside the root, and then encodes as if unconstrained (§16.6, as §17.3
    for octets); a fixed size of zero is no bits at all, one of up to 16 bits is not
    octet-aligned (§16.9) and one below 64K is octet-aligned in the ALIGNED variant (§16.10);
    any other is a length determinant counting BITS, the bits octet-aligned in the ALIGNED
    variant and fragmented in 16K-bit blocks (§16.11, §11.9). A type with a NamedBitList sends
    the fewest trailing 0 bits its SIZE allows, and none when it has none (§16.2, §16.3)."""
    if not isinstance(value, BitString):
        raise Asn1Error(f"{kind.name}: expected BitString, got {type(value).__name__}")
    if padding_set(value):  # one predicate: every encoder refuses it, none clears it
        raise Asn1Error(f"{kind.name}: a padding bit is set (X.691 16, X.690 11.2.1)")
    value = settled_bits(kind, value)
    count = value.bit_length
    lower, upper, extensible = _size_bounds(kind)
    if _size_extension_bit(writer, kind, count, extensible):
        lower, upper = 0, None
    if upper is not None and lower == upper:
        if count != upper:
            raise Asn1Error(f"PER: bitstring is {count} bits, fixed size is {upper}")
        if upper > 16:  # §16.10
            writer.align()
        _put_bit_range(writer, value, 0, count)  # §16.8, §16.9 (nothing when the size is 0)
        return

    def emit(start: int, stop: int) -> None:
        writer.align()
        _put_bit_range(writer, value, start, stop)

    _encode_length_and_payload(writer, count, lower, upper, emit)  # §16.11


def _decode_bits(reader: BitReader, kind: Primitive, rules: PerRules):
    """A BIT STRING. With a NamedBitList a sender by CANONICAL-PER has the fewest 0 bits at the end that the SIZE
    allows (16.2, 16.3), and with BASIC-PER as many as it likes: the value at the type's own fewest. Where the
    SIZE has a marker, the sender's version of the type may have other additions than ours (X.680 7.1, 7.3), and
    what some version sends is read, by either rule set, as the bits that came."""
    value = _read_bits(reader, kind)
    settled = settled_bits(kind, value)
    if settled == value or _of_a_version(kind, value):
        return value
    if rules is PerRules.CANONICAL:
        raise Asn1Error(
            f"{kind.name}: {value.bit_length} bits, and CANONICAL-PER (X.691 16.2, 16.3) carries a BIT STRING "
            f"with a NamedBitList in the {settled.bit_length} that hold its value within its SIZE"
        )
    return settled


def _of_a_version(kind: Primitive, value) -> bool:
    """Whether some version of `kind`, whose SIZE has a marker, sends `value` in the bits that it has: unless a
    smaller size holds it that each version with values of so many bits has. That is a size of the root; and
    where so many bits are no size that we know, any of ours, since the sender's version is a later one and has
    them all. A size that is an addition of ours says nothing about the others."""
    if not _size_bounds(kind)[2]:
        return False
    sent, needed = value.bit_length, trimmed_bits(value).bit_length
    runs = size_ranges(kind.constraint)
    if any(low <= sent and (high is None or sent <= high) for low, high in runs):
        runs = size_ranges(kind.constraint, additions=False)
    return not any(max(low, needed) < sent for low, high in runs if high is None or needed <= high)


def _read_bits(reader: BitReader, kind: Primitive):
    lower, upper, extensible = _size_bounds(kind)
    extended = bool(extensible and reader.get_bit())
    if extended:
        lower, upper = 0, None
    if upper is not None and lower == upper:
        if upper > 16:
            reader.align()
        return _bits_value(reader.get_bits(upper), upper)
    read = [0, 0]  # the bits so far as one number, and how many

    def consume(count: int) -> None:
        reader.align()
        read[0] = (read[0] << count) | reader.get_bits(count)
        read[1] += count

    _decode_length_and_payload(reader, lower, upper, consume)
    _size_verdict(kind, read[1], extended, "bit(s)")
    return _bits_value(read[0], read[1])


#: X.680 §46.1 and §47.1 define the two useful time types as `[UNIVERSAL n] IMPLICIT
#: VisibleString`: PER encodes the VisibleString (§30's known-multiplier form, no PER-visible
#: constraint), and holds its spelling to DER's (X.690 §11.7, §11.8), the one spelling a value
#: has, under both rule sets (§10.6.5).
_TIME_STRINGS = frozenset({Universal.UTC_TIME, Universal.GENERALIZED_TIME})


def _time_octets(kind: Primitive, value) -> bytes:
    """A time value's octets in DER's spelling, whichever the rules (§10.6.5)."""
    from .values import encode_generalizedtime, encode_utctime

    if not isinstance(value, str):
        raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
    write = encode_utctime if kind.universal == Universal.UTC_TIME else encode_generalizedtime
    return write(value)


def _visible(kind: Primitive) -> Primitive:
    return Primitive(Universal.VISIBLE_STRING, kind.name)


def _encode_primitive(
    writer: BitWriter, kind: Primitive, value, rules: PerRules = PerRules.CANONICAL
) -> None:
    universal = kind.universal
    if universal == Universal.BOOLEAN:  # §12
        if not isinstance(value, bool):
            raise Asn1Error(f"{kind.name}: expected bool")
        writer.put_bit(1 if value else 0)
        return
    if universal == Universal.NULL:  # §18: no encoding at all -- of the one NULL value
        require_null(value, kind.name)
        return
    if universal == Universal.INTEGER:
        if isinstance(value, bool) or not isinstance(value, int):
            raise Asn1Error(f"{kind.name}: expected int")
        _encode_integer(writer, kind, value)
        return
    if universal == Universal.ENUMERATED:  # §14
        indices = kind.enum_indices()
        if isinstance(value, Later):  # §14.3, of an item that this version has no number for
            ours = range(len(_enum_additions(kind)))
            hold_later(kind, value, carrier(writer.variant, rules).name, int, ours)
            writer.put_bit(1)
            _encode_normally_small(writer, value.key)
            return
        # `int(value)` accepted anything Python could coerce -- "1", 1.9 and True all landed
        # on an enumerator and were encoded as it, silently changing the abstract value on the
        # wire. The same guard INTEGER above and X.696's ENUMERATED encoder already use.
        if isinstance(value, bool) or not isinstance(value, int):
            raise Asn1Error(f"{kind.name}: expected int, got {type(value).__name__}")
        if value not in indices:
            # §14.3 gives an item declared after the `...` its own encoding: the extension bit
            # is ONE and the value is a normally small number (§11.6), its index among the
            # additions in the order they are defined (§14.1, which X.680 makes ascending), not
            # a §14.2 index into the root. The lowering once put both halves in one list, so `b`
            # in `ENUMERATED { a(0), ..., b(1) }` was encoded with a zero extension bit and the
            # root index 1 -- octets whose abstract meaning is a different enumerator.
            additions = _enum_additions(kind)
            if value in additions:
                writer.put_bit(1)
                _encode_normally_small(writer, additions.index(value))
                return
            raise Asn1Error(
                f"{kind.name}: {value_shown(value)} is not an enumeration value of this type"
            )
        index = indices[value]
        if kind.enum_extensible:  # §14.3
            writer.put_bit(0)
        _encode_constrained(writer, index, 0, len(indices) - 1)  # §14.2
        return
    if isinstance(value, Contained):  # a string's contents (X.682 11.4)
        value = string_octets(kind, value, carrier(writer.variant, rules))
    if universal == Universal.OCTET_STRING:
        if not isinstance(value, (bytes, bytearray)):
            raise Asn1Error(f"{kind.name}: expected bytes")
        _encode_octets(writer, kind, bytes(value))
        return
    if universal in CONTENTS_CODECS:  # §24 to §27
        octets = contents_octets(universal, value, kind.name)
        _encode_length_and_payload(
            writer,
            len(octets),
            0,
            None,
            lambda start, stop: (writer.align(), writer.put_octets(octets[start:stop])),
        )
        return
    if universal in PER_TIMES.types:  # §32
        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str, got {type(value).__name__}")
        _encode(writer, PER_TIMES.types[universal], PER_TIMES.components(universal, value), rules)
        return
    if universal == Universal.BIT_STRING:  # §16
        _encode_bits(writer, kind, value)
        return
    if universal == Universal.REAL:  # §15: CER's contents octets (X.690 §11.3) and their count
        from .values import encode_real, real_violation

        problem = real_violation(value) or real_violation_of(kind.constraint, value)
        if problem:
            raise Asn1Error(f"{kind.name}: {problem}")
        octets = encode_real(value)
        _encode_length_and_payload(
            writer,
            len(octets),
            0,
            None,
            lambda start, stop: (writer.align(), writer.put_octets(octets[start:stop])),
        )
        return
    if universal in _TIME_STRINGS:
        _encode_known_multiplier(writer, _visible(kind), _time_octets(kind, value).decode())
        return
    if universal in _KNOWN_MULTIPLIER:
        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str")
        _encode_known_multiplier(writer, kind, value)
        return
    if universal in _OTHER_STRINGS:  # §30.6
        if not isinstance(value, str):
            raise Asn1Error(f"{kind.name}: expected str")
        from .values import encode_string

        octets = encode_string(universal, value)
        _encode_length_and_payload(
            writer,
            len(octets),
            0,
            None,
            lambda start, stop: (writer.align(), writer.put_octets(octets[start:stop])),
        )
        return
    if universal == Universal.TIME:  # §32.1.1: the rows its property settings choose
        raise Asn1Error(time_violation(universal, value))
    raise Asn1Error(f"PER: no encoding for universal type {universal}")


def _decode_octet_run(reader: BitReader) -> bytes:
    """An unconstrained length determinant and the octets it counts (§11.9), fragments joined."""
    chunks: list[bytes] = []

    def consume(count: int) -> None:
        reader.align()
        chunks.append(reader.get_octets(count))

    _decode_length_and_payload(reader, 0, None, consume)
    return b"".join(chunks)


def _decode_primitive(reader: BitReader, kind: Primitive, rules: PerRules = PerRules.CANONICAL):
    universal = kind.universal
    if universal == Universal.BOOLEAN:
        return bool(reader.get_bit())
    if universal == Universal.NULL:
        # The projection's abstract-value mapping uses `codec.NULL` for ASN.1 NULL and
        # reserves Python `None` for ABSENCE, which is what DER and OER both return. Returning
        # `None` here collapsed the two, so a PER-decoded NULL could not be handed to another
        # rail's encoder and a present NULL component read the same as a missing one.
        return NULL
    if universal == Universal.INTEGER:
        return _decode_integer(reader, kind)
    if universal == Universal.ENUMERATED:
        indices = kind.enum_indices()
        if kind.enum_extensible and reader.get_bit():  # §14.3: an addition, by its index
            index = _decode_normally_small(reader)
            additions = _enum_additions(kind)
            if index >= len(additions):  # one that a later version added
                return Later(carrier(reader.variant, rules).name, index)
            return additions[index]
        index = _decode_constrained(reader, 0, len(indices) - 1)
        for number, position in indices.items():
            if position == index:
                return number
        raise Asn1Error(f"{kind.name}: enumeration index {index} is out of range")
    if universal == Universal.OCTET_STRING:
        return _decode_octets(reader, kind)
    if universal in CONTENTS_CODECS:  # §24 to §27
        return contents_value(universal, _decode_octet_run(reader))
    if universal in PER_TIMES.types:  # §32
        return PER_TIMES.text(universal, _decode(reader, PER_TIMES.types[universal], rules))
    if universal == Universal.BIT_STRING:
        return _decode_bits(reader, kind, rules)
    if universal == Universal.REAL:
        from .values import decode_real

        # §15 sends CER's contents octets on every PER, BASIC included: §11.3's one spelling
        content = _decode_octet_run(reader)
        if not real_spelling_held(kind.constraint, content):
            raise Asn1Error(
                f"{kind.name}: a base-2 value is spelt in the binary form only (X.690 11.3.1)"
            )
        value = decode_real(content, der=True)
        problem = real_violation_of(kind.constraint, value)
        if problem:
            raise Asn1Error(f"{kind.name}: {problem}")
        return value
    if universal in _TIME_STRINGS:
        from .values import decode_generalizedtime, decode_utctime

        text = _decode_known_multiplier(reader, _visible(kind))
        read = decode_utctime if universal == Universal.UTC_TIME else decode_generalizedtime
        return read(text.encode("ascii"), der=rules is PerRules.CANONICAL)
    if universal in _KNOWN_MULTIPLIER:
        return _decode_known_multiplier(reader, kind)
    if universal in _OTHER_STRINGS:
        from .tags import TagClass
        from .tlv import Tlv
        from .values import decode_string

        chunks = []

        def consume(count: int) -> None:
            reader.align()
            chunks.append(reader.get_octets(count))

        _decode_length_and_payload(reader, 0, None, consume)
        # §30.6.1: the "base encoding" is X.690 §8.23.5's octet string, so the repertoire
        # check belongs to the X.690 rail. Rewrapping as a TLV reuses it rather than
        # decoding the octets here and losing the check.
        tlv = Tlv(Tag(TagClass.UNIVERSAL, universal, False), b"".join(chunks))
        return decode_string(tlv, der=True)
    if universal == Universal.TIME:
        raise Asn1Error(time_violation(universal, ""))
    raise Asn1Error(f"PER: no decoding for universal type {universal}")


#: The restricted character strings that are NOT known-multiplier (§30.6). UTF8String is
#: the one that matters for the BCIR modules: its constraints are never PER-visible, so it
#: always costs an unconstrained octet length plus the X.690 §8.23.5 base encoding.
_OTHER_STRINGS = frozenset(
    {
        Universal.UTF8_STRING,
        Universal.TELETEX_STRING,
        Universal.VIDEOTEX_STRING,
        Universal.GRAPHIC_STRING,
        Universal.GENERAL_STRING,
        Universal.OBJECT_DESCRIPTOR,
    }
)


def _supplied(comp: Component, value: dict, rules: PerRules) -> bool:
    """Whether a component's encoding is present, of a `comparable` value, applying the §19.5 DEFAULT rule."""
    if comp.group is not None:
        # §19.9: a version bracket none of whose members is there is itself an addition that is
        # not there.
        return any(_supplied(member, value, rules) for member in comp.group)
    if comp.name not in value:
        return False
    if comp.has_default and (rules is PerRules.CANONICAL or not _is_composite(comp.type)):
        # §19.5: a DEFAULT component whose value IS the default must be absent, so the bitmap
        # bit is zero and no field is emitted: under CANONICAL-PER whatever its type, and under
        # BASIC-PER where the type is simple. Of a composite type BASIC-PER leaves it to the
        # sender, which is exactly the implementation freedom §7.5 removes.
        return not holds_default(comp, value[comp.name])
    return True


def _is_composite(kind: Asn1Type) -> bool:
    """§3.7.5: a set, sequence, set-of, sequence-of or choice, and the three types whose values
    are sequences, which are SEQUENCEs here (`pdv`). Every other type is a simple one (§3.7.25)."""
    return isinstance(resolve(kind), (Sequence, Set, SequenceOf, SetOf, Choice))


def _encode_presence(writer: BitWriter, flags: list[bool]) -> None:
    """§19.2, §19.3: a bit for each OPTIONAL or DEFAULT component of the root. 64K of them and
    more go under a length, whose value the type already fixes: it is there to fragment them."""

    def emit(start: int, stop: int) -> None:
        for flag in flags[start:stop]:
            writer.put_bit(1 if flag else 0)

    if len(flags) < _64K:
        emit(0, len(flags))
    else:
        _encode_length_and_payload(writer, len(flags), 0, None, emit)


def _decode_presence(reader: BitReader, count: int, name: str) -> list[bool]:
    flags: list[bool] = []

    def consume(n: int) -> None:
        flags.extend(bool(reader.get_bit()) for _ in range(n))

    if count < _64K:
        consume(count)
    elif _decode_unconstrained_count(reader, consume) != count:
        raise Asn1Error(
            f"{name}: {len(flags)} presence bits for {count} OPTIONAL and DEFAULT components "
            f"(X.691 19.3)"
        )
    return flags


def _encode_additions_present(writer: BitWriter, flags: list[bool]) -> None:
    """§19.7, §19.8: a bit for each extension addition of the type, after their number as a
    normally small length, which from 16K of them fragments the bits (§11.9.3.4)."""

    def emit(start: int, stop: int) -> None:
        for flag in flags[start:stop]:
            writer.put_bit(1 if flag else 0)

    if len(flags) < _FRAG_UNIT:
        _encode_normally_small_length(writer, len(flags))
        emit(0, len(flags))
    else:
        writer.put_bit(1)
        _encode_length_and_payload(writer, len(flags), 0, None, emit)


def _decode_additions_present(reader: BitReader) -> list[bool]:
    flags: list[bool] = []

    def consume(n: int) -> None:
        flags.extend(bool(reader.get_bit()) for _ in range(n))

    if reader.get_bit() == 0:
        consume(reader.get_bits(6) + 1)
    else:
        _require_long_form(_decode_unconstrained_count(reader, consume))
    return flags


def _encode_normally_small_length(writer: BitWriter, count: int) -> None:
    """§11.9.3.4: a normally small LENGTH -- note the n-1 bias, unlike §11.6's plain n."""
    if count <= 64:
        writer.put_bit(0)
        writer.put_bits(count - 1, 6)
        return
    writer.put_bit(1)
    _encode_unconstrained_length(writer, count)


def _decode_normally_small_length(reader: BitReader) -> int:
    if reader.get_bit() == 0:
        return reader.get_bits(6) + 1
    count = _decode_unconstrained_length(reader)
    _require_long_form(count)
    return count


def _require_long_form(count: int) -> None:
    if count <= 64:
        raise Asn1Error(
            f"PER 11.9.3.4: the normally small length {count} takes the 6-bit form, not the "
            f"unconstrained one"
        )


def _encode_sequence(writer: BitWriter, kind, value: dict, rules: PerRules) -> None:
    """§19: an optional extension bit, the root presence bitmap, then the components."""
    root, additions = split_root(kind)
    unknown = unknown_components(flat_components(root + additions), require_components(kind, value))
    if unknown:
        raise Asn1Error(f"{kind.name}: unknown components {value_shown(unknown)}")
    rule = carrier(writer.variant, rules)
    value, left_out = comparable(kind, value, rule), set()
    violation = additions_violation(kind, value, left_out=left_out)
    violation = violation or external_violation(kind, value, rule)
    if violation:
        raise Asn1Error(violation)
    # What is at its DEFAULT behind a mandatory addition that is absent is absent, on BASIC-PER too, which leaves
    # a DEFAULT of a composite type to the sender (§19.5): there with it, it would be of no version (X.680 25.15).
    value = {name: held for name, held in value.items() if name not in left_out}

    flags = [_supplied(comp, value, rules) for comp in additions]
    present_additions = [comp for comp, here in zip(additions, flags) if here]
    if kind.extensible:  # §19.1
        writer.put_bit(1 if present_additions else 0)
    elif present_additions:  # pragma: no cover - guarded
        raise Asn1Error(f"{kind.name}: extension additions on a non-extensible type")

    present: dict[str, bool] = {}
    for comp in root:
        if comp.optional or comp.has_default:
            present[comp.name] = _supplied(comp, value, rules)
        elif comp.name not in value:
            raise Asn1Error(f"{kind.name}: missing component {comp.name!r}")
    _encode_presence(writer, list(present.values()))

    for comp in root:  # §19.4
        if (comp.optional or comp.has_default) and not present[comp.name]:
            continue
        _encode(writer, comp.type, value[comp.name], rules)

    if not present_additions:
        return  # §19.6
    # §19.7 sizes the bitmap by the number of additions in the type, not the number present --
    # a decoder built against an older version relies on that width.
    _encode_additions_present(writer, flags)
    for comp in present_additions:  # §19.9: each as an open type
        inner = BitWriter(writer.variant)
        if comp.group is not None:
            # A version bracket is encoded as a SEQUENCE of its members (§19.2-§19.6), then
            # wrapped as one open type. Its members live FLAT in the parent value, so the
            # subset is projected here rather than expecting a nested mapping.
            subset = {m.name: value[m.name] for m in comp.group if m.name in value}
            _encode(inner, comp.type, subset, rules)
        else:
            _encode(inner, comp.type, value[comp.name], rules)
        octets = inner.to_bytes()
        _encode_length_and_payload(
            writer,
            len(octets),
            0,
            None,
            lambda start, stop, _o=octets: (writer.align(), writer.put_octets(_o[start:stop])),
        )


def _decode_sequence(reader: BitReader, kind, rules: PerRules) -> dict:
    rule = carrier(reader.variant, rules)
    there: dict[str, bytes] | None = {} if rules is PerRules.CANONICAL else None
    out, later = _decode_components(reader, kind, rules, there)
    violation = additions_violation(kind, out, later, rule)
    violation = violation or external_violation(kind, out, rule)
    if violation:
        raise Asn1Error(violation)
    # §19.5's canonical rule: a DEFAULT component whose value IS the default shall be omitted, so its
    # presence bit is zero. The encoder already omits it (`_supplied`), and a decoder that accepted
    # the long spelling anyway left CANONICAL-PER with two encodings of one abstract value -- which is
    # the property the digest rests on. BASIC-PER permits either spelling of a composite type's, and
    # its decoder reads either of any type's, so this is for the one rule set alone.
    return opened(kind, out, rule, there)


def _decode_components(
    reader: BitReader, kind, rules: PerRules, there: dict[str, bytes] | None
) -> tuple[dict, bool]:
    """The components of a SEQUENCE or SET, or the members of a version bracket, which is a SEQUENCE of
    them (§19.9): the octets of an open type as they are, for the components around it say what they are.
    Whether a later version's addition was there comes second. `there`, under CANONICAL-PER, is given
    the encoding of each component with a DEFAULT that was."""
    root, additions = split_root(kind)
    has_additions = bool(reader.get_bit()) if kind.extensible else False
    asked = [comp.name for comp in root if comp.optional or comp.has_default]
    present = dict(zip(asked, _decode_presence(reader, len(asked), kind.name)))
    out: dict = {}
    for comp in root:
        if (comp.optional or comp.has_default) and not present[comp.name]:
            if comp.has_default:
                out[comp.name] = comp.default
            continue
        start = reader.pos
        out[comp.name] = _decode(reader, comp.type, rules)
        if there is not None and comp.has_default:
            there[comp.name] = reader.octets_since(start)
    later = _decode_additions(reader, additions, rules, there, out) if has_additions else False
    # An addition the encoding leaves out -- the extension bit clear, its bitmap bit clear, or
    # a member of a bracket left out whole -- has its DEFAULT, as on every other rule.
    for name, default in addition_defaults(additions):
        out.setdefault(name, default)
    return out, later


def _encode_complete(kind, value, variant: PerVariant, rules: PerRules) -> bytes:
    """The complete PER encoding of a value of `kind` (X.691 11.1)."""
    writer = BitWriter(variant)
    _encode(writer, kind, value, rules)
    return writer.to_bytes()


def _decode_complete(octets: bytes, kind, variant: PerVariant, rules: PerRules):
    """`octets` as one complete PER encoding of `kind` (X.691 11.1), as an open type holds it."""
    reader = BitReader(octets, variant)
    value = _decode(reader, kind, rules)
    _check_complete(reader, octets, "PER 11.2")
    return value


def _decode_bit_string(bits: BitString, kind, variant: PerVariant, rules: PerRules):
    """`bits` as the complete encoding of `kind` that an ASN.1 bit string contains, in the UNALIGNED
    variant (§11.1.3.2): that of the fields and no bit more, whichever the rules, or one 0 bit."""
    size = bits.bit_length
    reader = BitReader(bits.octets, variant, size)
    value = _decode(reader, kind, rules)
    used = reader.pos
    if size != (used or 1) or (used == 0 and reader.get_bit()):
        raise Asn1Error(
            f"PER 11.1.3.2: the encoding that a bit string contains has no padding, and is one 0 bit "
            f"where it has no fields: here it is {used} of {size} bits"
        )
    return value


def _decode_additions(
    reader: BitReader, additions, rules: PerRules, there: dict[str, bytes] | None, out: dict
) -> bool:
    """§19.7-19.9: the extension-addition bitmap, then each present addition's open-type
    wrapper, decoded into `out` (a bracket's members flat). Whether a later version's addition was
    there, passed over."""
    flags = _decode_additions_present(reader)
    if rules is PerRules.CANONICAL and not any(flags):
        # §19.6 sets the extension bit only when an addition is present: a set bit over a
        # bitmap naming none is the second spelling of "no additions" -- what CANONICAL-OER
        # already refused (X.696 16.2.2), and what cgen's generated decoders refuse.
        raise Asn1Error(
            "CANONICAL-PER: the extension bit is set but the addition bitmap names no "
            "addition (X.691 19.6)"
        )
    for index, flag in enumerate(flags):
        if not flag:
            continue
        chunks: list[bytes] = []

        # Bind `chunks` as a default rather than closing over the loop variable: the
        # closure would otherwise resolve it at CALL time, so a later iteration's list
        # would be the one appended to if the callback ever outlived its iteration.
        def consume(n: int, _into: list = chunks) -> None:
            reader.align()
            _into.append(reader.get_octets(n))

        _decode_length_and_payload(reader, 0, None, consume)
        if index >= len(additions):
            # A peer built against a NEWER version sent an addition this type does not
            # know. §19.7's bitmap plus the open-type wrapper is precisely what makes that
            # recoverable: the octets are skipped, not misparsed.
            continue
        comp = additions[index]
        wrapper = b"".join(chunks)
        inner = BitReader(wrapper, reader.variant)
        if comp.group is not None:
            members, _later = _decode_components(inner, comp.type, rules, there)
        else:
            members = {comp.name: _decode(inner, comp.type, rules)}
        # §19.9 wraps the addition as a COMPLETE encoding, so §11.1 governs its contents too.
        _check_complete(inner, wrapper, f"PER 19.9 ({comp.name})")
        if there is None:
            pass
        elif comp.group is None:
            if comp.has_default:
                there[comp.name] = wrapper
        elif not any(
            member.name in there or (member.name in members and not member.has_default)
            for member in comp.group
        ):
            # The encoder leaves out a version bracket whose members are all absent or at their
            # DEFAULTs (`_supplied`), so one sent with none of them spells the value without it a
            # second way. A member sent at its DEFAULT is refused with the root's (`opened`).
            raise Asn1Error(
                f"[[{', '.join(m.name for m in comp.group)}]]: CANONICAL-PER omits a version bracket "
                f"with nothing but absent or default members (X.691 19.5, 19.9), but it was present "
                f"in the encoding"
            )
        out.update(members)  # a bracket's are flat
    return any(flags[len(additions) :])


def _canonical_set_of(items: list, kind, variant: PerVariant, rules: PerRules) -> list[BitWriter]:
    """A SET OF's components, each written on its own, in the order a canonical encoding places them.

    SET OF is UNORDERED as an abstract value, so a canonical encoding has to fix an order or
    two peers holding the same set produce different octets -- and the byte-identity and
    digest properties this projection rests on evaporate. The PER encoder preserved the
    caller's list order, exactly as it does for the ORDERED SEQUENCE OF, so `[1, 2]` and
    `[2, 1]` produced different supposedly-CANONICAL bytes for the same value.

    The comparison is the one both sibling canonical rails already use -- X.690 §11.6 for DER
    (`_sorted_set_of`) and X.696 §31.8 for OER: ascending as octet strings, the shorter padded
    at its trailing end with zero bits. Each element is encoded on its own to get the string
    to compare, which is also what makes the order independent of where in the field-list the
    SET OF happens to sit; and written from there (`BitWriter.put_fields`), for encoding it again
    would take 2^n times for n SET OFs, one in another.
    """
    encoded = []
    for item in items:
        one = BitWriter(variant)
        _encode(one, kind.element, item, rules)
        encoded.append((one.to_bytes(), one))
    # `key=` rather than a plain sort: two elements with equal encodings have no order.
    encoded.sort(key=lambda entry: set_of_key(entry[0]))
    return [one for _raw, one in encoded]


def _encode_sequence_of(writer: BitWriter, kind, value, rules: PerRules) -> None:
    """§20: a count (unless fixed), then the components' field-lists concatenated."""
    items = list(require_items(kind, value))
    ordered = isinstance(kind, SetOf) and rules is PerRules.CANONICAL
    if ordered:
        items = _canonical_set_of(items, kind, writer.variant, rules)
    lower, upper, extensible = _size_bounds(kind)
    # §20.4: one bit, set when the COUNT is outside the extension root; outside, the length
    # determinant becomes a semi-constrained whole number.
    if _size_extension_bit(writer, kind, len(items), extensible):
        lower, upper = 0, None

    def emit(start: int, stop: int) -> None:
        for item in items[start:stop]:
            if ordered:
                writer.put_fields(item)
            else:
                _encode(writer, kind.element, item, rules)

    if upper is not None and lower == upper and upper < _64K:
        if len(items) != upper:  # §20.5: no length determinant
            raise Asn1Error(f"{kind.name}: expected exactly {upper} components")
        emit(0, upper)
        return
    _encode_length_and_payload(writer, len(items), lower, upper, emit)  # §20.6


def _decode_sequence_of(reader: BitReader, kind, rules: PerRules) -> list:
    lower, upper, extensible = _size_bounds(kind)
    extended = bool(extensible and reader.get_bit())
    if extended:
        lower, upper = 0, None
    ordered = isinstance(kind, SetOf) and rules is PerRules.CANONICAL
    out: list = []
    encodings: list[bytes] = []

    def consume(count: int) -> None:
        for _ in range(count):
            before = reader.pos
            out.append(_decode(reader, kind.element, rules))
            if reader.pos == before:
                empty_element("PER", kind)
            if ordered:
                encodings.append(reader.octets_since(before))

    if upper is not None and lower == upper and upper < _64K:
        consume(upper)
    else:
        _decode_length_and_payload(reader, lower, upper, consume)
        _size_verdict(kind, len(out), extended, "component(s)")
    # CANONICAL-PER's SET OF is in the order `_canonical_set_of` writes, each element's own complete
    # encoding ascending; any other is a second spelling of one SET OF value, which the decoder read as
    # a different list (X.696 §31.8's rule, held on OER already). The encodings are those that arrived,
    # with what a later version has added to an element, which this one passes over.
    index = set_of_order_break(encodings)
    if index is not None:
        raise Asn1Error(
            f"{kind.name}: CANONICAL-PER orders a SET OF's elements by their own encodings; "
            f"element {index} sorts below the one before it"
        )
    return out


def _encode_choice(writer: BitWriter, kind, value, rules: PerRules) -> None:
    """§23: an index over the alternatives, then the chosen alternative's fields."""
    name, inner = choice_parts(kind, value)
    root, additions = split_root(kind)
    if isinstance(name, Later):  # §23.8, of an alternative that this version has no type for
        ours = range(len(additions))
        hold_later(kind, name, carrier(writer.variant, rules).name, int, ours)
        _encode_added(writer, name.key, _held_open(kind, later_octets(kind, inner)))
        return
    for index, comp in enumerate(root):
        if comp.name == name:
            if kind.extensible:  # §23.5
                writer.put_bit(0)
            if len(root) > 1:  # §23.4: one alternative, no index
                _encode_constrained(writer, index, 0, len(root) - 1)  # §23.6/§23.7
            _encode(writer, comp.type, inner, rules)
            return
    for index, comp in enumerate(additions):
        if comp.name != name:
            continue
        if not kind.extensible:  # pragma: no cover - guarded
            raise Asn1Error(f"{kind.name}: extension alternative on a non-extensible CHOICE")
        payload = BitWriter(writer.variant)
        _encode(payload, comp.type, inner, rules)
        _encode_added(writer, index, payload.to_bytes())
        return
    raise Asn1Error(f"{kind.name}: {value_shown(name)} is not an alternative of this CHOICE")


def _encode_added(writer: BitWriter, index: int, octets: bytes) -> None:
    """§23.8: an extension alternative, by its `index` among the additions and with the complete encoding `octets`."""
    writer.put_bit(1)  # §23.5
    # The index is a normally small non-negative whole number with lb=0, and the
    # alternative itself is wrapped as an open type so a reader that does not know it
    # can still skip exactly the right number of octets.
    _encode_normally_small(writer, index)
    _encode_length_and_payload(
        writer,
        len(octets),
        0,
        None,
        lambda start, stop: (writer.align(), writer.put_octets(octets[start:stop])),
    )


def _held_open(kind, octets: bytes) -> bytes:
    """The `octets` that an open type has for an alternative of `kind` which a later version added. No version has
    one of none: a complete encoding of no fields is one octet (§11.1.4)."""
    if not octets:
        raise Asn1Error(
            f"{kind.name}: the open type of an extension alternative is empty (PER 11.1.4)"
        )
    return octets


def _decode_choice(reader: BitReader, kind, rules: PerRules) -> tuple:
    root, additions = split_root(kind)
    if kind.extensible and reader.get_bit():  # §23.8
        index = _decode_normally_small(reader)
        chunks: list[bytes] = []

        def consume(n: int) -> None:
            reader.align()
            chunks.append(reader.get_octets(n))

        _decode_length_and_payload(reader, 0, None, consume)
        wrapper = b"".join(chunks)
        if index >= len(additions):  # one that a later version added
            return Later(carrier(reader.variant, rules).name, index), _held_open(kind, wrapper)
        comp = additions[index]
        inner = BitReader(wrapper, reader.variant)
        chosen = _decode(inner, comp.type, rules)
        # §23.8 wraps the alternative as a COMPLETE encoding, same as §19.9 does for a
        # SEQUENCE addition, so §11.1 governs its contents here too.
        _check_complete(inner, wrapper, f"PER 23.8 ({comp.name})")
        return (comp.name, chosen)
    index = 0
    if len(root) > 1:
        index = _decode_constrained(reader, 0, len(root) - 1)
    if not 0 <= index < len(root):
        raise Asn1Error(f"{kind.name}: CHOICE index {index} is out of range")
    comp = root[index]
    return (comp.name, _decode(reader, comp.type, rules))


def _encode(writer: BitWriter, kind: Asn1Type, value, rules: PerRules) -> None:
    if isinstance(kind, Primitive):
        _encode_primitive(writer, kind, value, rules)
    elif isinstance(kind, (Sequence, Set)):
        _encode_sequence(writer, kind, value, rules)
    elif isinstance(kind, (SequenceOf, SetOf)):
        _encode_sequence_of(writer, kind, value, rules)
    elif isinstance(kind, Choice):
        _encode_choice(writer, kind, value, rules)
    elif isinstance(kind, OpenType):
        # §11.2: an open type is a complete encoding of the inner value, carried as an
        # unconstrained octet count. The inner encoding is padded to an octet boundary in
        # its own right, which is why it cannot simply be inlined into the field-list.
        octets = open_octets(kind, value, carrier(writer.variant, rules))
        _encode_length_and_payload(
            writer,
            len(octets),
            0,
            None,
            lambda start, stop: (writer.align(), writer.put_octets(octets[start:stop])),
        )
    else:
        if isinstance(kind, Reference):  # a recursive definition: the shared resolve, bound
            return through("PER", kind, _encode, writer, kind.resolved(), value, rules)
        raise Asn1Error(f"PER: no encoding for schema type {type(kind).__name__}")


def _decode(reader: BitReader, kind: Asn1Type, rules: PerRules):
    if isinstance(kind, Primitive):
        return _decode_primitive(reader, kind, rules)
    if isinstance(kind, (Sequence, Set)):
        return _decode_sequence(reader, kind, rules)
    if isinstance(kind, (SequenceOf, SetOf)):
        return _decode_sequence_of(reader, kind, rules)
    if isinstance(kind, Choice):
        return _decode_choice(reader, kind, rules)
    if isinstance(kind, OpenType):
        chunks: list[bytes] = []

        def consume(count: int) -> None:
            reader.align()
            chunks.append(reader.get_octets(count))

        _decode_length_and_payload(reader, 0, None, consume)
        return b"".join(chunks)
    if isinstance(kind, Reference):  # a recursive definition: the shared resolve and bound
        return through("PER", kind, _decode, reader, kind.resolved(), rules)
    raise Asn1Error(f"PER: no decoding for schema type {type(kind).__name__}")


@one_message
def encode_per(
    kind: Asn1Type,
    value,
    *,
    variant: PerVariant = PerVariant.UNALIGNED,
    rules: PerRules = PerRules.CANONICAL,
) -> bytes:
    """Encode `value` as a complete PER encoding of `kind` (§11.1)."""
    return _encode_complete(kind, value, variant, rules)


@one_message
def decode_per(
    data: bytes,
    kind: Asn1Type,
    *,
    variant: PerVariant = PerVariant.UNALIGNED,
    rules: PerRules = PerRules.CANONICAL,
) -> object:
    """Decode a complete PER encoding of `kind`.

    §7.2: a PER encoding is not self-delimiting without the type, so the trailing padding
    of §11.1 is the only slack permitted -- anything more is a malformed encoding rather
    than a longer spelling, and the bound below is what stops a decoder from silently
    ignoring appended bytes.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise Asn1Error("PER: expected bytes")
    reader = BitReader(bytes(data), variant)
    value = _decode(reader, kind, rules)
    _check_complete(reader, bytes(data), "PER")
    return finished(kind, value, carrier(variant, rules))


def _as_carrier(variant: PerVariant, rules: PerRules) -> Carrier:
    def encode(kind, value) -> bytes:
        return _encode_complete(kind, value, variant, rules)

    def decode(kind, octets: bytes):
        return in_message(_decode_complete, octets, kind, variant, rules)

    def encode_bits(kind, value) -> BitString:
        writer = BitWriter(variant)
        _encode(writer, kind, value, rules)
        return writer.to_bit_string()

    def decode_bits(kind, bits: BitString):
        return in_message(_decode_bit_string, bits, kind, variant, rules)

    omits = "CANONICAL-PER omits it (X.691 19.5)" if rules is PerRules.CANONICAL else ""
    made = Carrier(f"{rules.name}-PER, {variant.name}", encode, decode, omits=omits)
    if variant is PerVariant.ALIGNED:  # §11.1.4 pads wherever the encoding is
        return made
    return made._replace(encode_bits=encode_bits, decode_bits=decode_bits)


_CARRIERS = {(v, r): _as_carrier(v, r) for v in PerVariant for r in PerRules}
#: The four by their object identifiers, as ENCODED BY names one (X.682 11.6).
CARRIERS = {rules_oid(r, v): one for (v, r), one in _CARRIERS.items()}


def carrier(variant: PerVariant, rules: PerRules) -> Carrier:
    """How this rule has one value inside another's encoding: an open type's (§11.2), and what a
    string contains (§11.1.1)."""
    return _CARRIERS[variant, rules]


def _check_complete(reader: BitReader, data: bytes, where: str) -> None:
    """§11.1: `data` is exactly the complete encoding `reader` has just consumed.

    Used for the outermost value AND for the contents of every open-type wrapper, because
    §19.9 and §23.8 wrap an extension addition as "a complete encoding" -- the same clause,
    so the same rule. Applying it only at the outermost level left the extension wrapper as a
    place where a peer could append octets or set the pad bits and still hand the caller the
    same component value, which is a second spelling admitted at a trust boundary.
    """
    if reader.pos == 0:
        # §11.1.3.1/§11.1.4: an EMPTY field-list is not zero octets, it is one octet of
        # zero bits -- so a type that encodes to nothing (a NULL, an INTEGER
        # pinned to one value) consumes no bits while still occupying one octet. Saying only
        # "at least one octet" let BOTH b"" and an arbitrary b"\xff" through, which is two
        # more spellings of a value whose complete encoding the clause fixes exactly.
        if len(data) != 1 or data[0] != 0:
            raise Asn1Error(
                f"{where} 11.1.4: the complete encoding of an empty field-list is exactly "
                f"one zero octet; got {value_shown(data)}"
            )
        return
    consumed_octets = (reader.pos + 7) // 8
    if consumed_octets < len(data):
        raise Asn1Error(
            f"{where}: {len(data) - consumed_octets} trailing octet(s) after the encoding"
        )
    # The pad bits of §11.1 must be zero, exactly as `BitReader.align` requires.
    while reader.pos % 8:
        if reader.get_bit():
            raise Asn1Error(f"{where}: non-zero trailing pad bit")


__all__ = [
    "BASIC_PER_ALIGNED_OID",
    "BASIC_PER_UNALIGNED_OID",
    "CANONICAL_PER_ALIGNED_OID",
    "CANONICAL_PER_UNALIGNED_OID",
    "BitReader",
    "BitWriter",
    "PerRules",
    "PerVariant",
    "bits_for_range",
    "decode_per",
    "encode_per",
    "rules_oid",
]
