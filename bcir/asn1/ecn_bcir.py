"""IF-7: BCIR's ECN extensions -- constructs X.692 does not define, in a namespace of their own,
outside the conformance claim, and refused unless enabled.

**Why a namespace and a switch.** ECN (X.692) is a conformance target: "BCIR implements X.692"
is a claim every module this rail accepts has to keep true. A construct the Recommendation does
not define, folded into the same grammar, would make that claim untestable -- a module that
parses might be X.692 or might not. So an extension's classes are spelled `#BCIR-...`, a module
reaches them only when the caller enables them by name (`ecn_syntax.parse_module(...,
extensions={"checksum"})`), a module that uses one says so in its canonical form (and therefore
in its digest), and without the switch the checker refuses it by name, citing this paragraph's
reason (`docs/BCIR_ASN1_COMPILER_COMPARISON.md` §5.5, item 7).

**The checksum** (`#BCIR-CHECKSUM`): asn1scc's ACN `post-encoding-function` with
`save-position`, the construct real protocols need and X.692 lacks -- a field whose value covers
the octets around it. A field of the structure whose class is `#BCIR-CHECKSUM` takes no value
from the abstract type: its bits are reserved where the structure places it (as an auxiliary
field's are, §22.1.2.6) and set once the whole encoding exists, to the checksum of the complete
encoding with those bits zero. Three algorithms, the three such fields most protocols carry:

- `internet-checksum`, RFC 1071's 16-bit one's complement of the one's complement sum of the
  16-bit words (IPv4, ICMP, UDP and TCP headers; IF-24's packet codecs);
- `crc-32`, the ISO-HDLC CRC-32 (zlib's, `runtime/c/bcir_crc32.h`'s), 32 bits;
- `octets-sum-to-zero`, the octet that makes all octets of what it covers sum to zero modulo 256
  (the tables of ACPI and SMBIOS; `docs/kernel/BCIR_ACPI_AML_ROADMAP.md` 2.2).

The rail that writes only (`ecn_user`) encodes and does not decode, so the decoder's half there
-- ACN's `post-decoding-validator` -- is `checksum_holds`: the field's octets against the checksum
of the encoding with them zeroed. X.692's codec (`ecn_codec.py`, and `runtime/c/bcir_ecn_codec.c`
from its tables) reads the field itself and refuses a sum that does not hold.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from enum import Enum

from .tags import Asn1Error

#: The extensions this rail builds, by the name a caller enables them with.
CHECKSUM = "checksum"
EXTENSIONS = frozenset({CHECKSUM})
#: The namespace: every extension class is spelled with this prefix, no X.692 class is.
PREFIX = "#BCIR-"
#: Each extension class, the extension that enables it, and the builtin key the grammar uses.
CLASSES = {"#BCIR-CHECKSUM": (CHECKSUM, "bcir-checksum")}


class ChecksumAlgorithm(Enum):
    INTERNET = "internet-checksum"
    CRC32 = "crc-32"
    ZERO_SUM = "octets-sum-to-zero"

    @property
    def width(self) -> int:
        """The bits of its field."""
        return _WIDTHS[self]


_WIDTHS = {
    ChecksumAlgorithm.INTERNET: 16,
    ChecksumAlgorithm.CRC32: 32,
    ChecksumAlgorithm.ZERO_SUM: 8,
}


class Beginnings:
    """`algorithm` over longer and longer beginnings of some octets, each octet taken once: RFC 1071's sum (an odd
    octet padded with a zero, RFC 1071 §4.1's reference code), the ISO-HDLC CRC-32, or the octet that is missing to a
    sum of zero."""

    def __init__(self, algorithm: ChecksumAlgorithm):
        self.algorithm, self.at, self.total = algorithm, 0, 0

    def of(self, data: bytes, end: int) -> int:
        """The checksum of `data[:end]`, `end` being no less than the time before."""
        more, odd, self.at = data[self.at : end], self.at % 2, end
        if self.algorithm is ChecksumAlgorithm.CRC32:
            self.total = zlib.crc32(more, self.total)
            return self.total
        if self.algorithm is ChecksumAlgorithm.ZERO_SUM:
            self.total += sum(more)
            return -self.total & 0xFF
        self.total += (sum(more[odd::2]) << 8) + sum(more[1 - odd :: 2])
        while self.total >> 16:
            self.total = (self.total & 0xFFFF) + (self.total >> 16)
        return ~self.total & 0xFFFF


def checksum(algorithm: ChecksumAlgorithm, data: bytes) -> int:
    """`algorithm` over `data`."""
    return Beginnings(algorithm).of(data, len(data))


def checksum_holds(
    algorithm: ChecksumAlgorithm, octets: bytes, field_bit_offset: int, covers=None
) -> bool:
    """The post-decoding validator: the field at `field_bit_offset` (octet-aligned) holds the
    checksum of what it covers -- `octets` with that field's bits zero, or the octets before it."""
    covers = Coverage.WHOLE if covers is None else covers
    width = algorithm.width // 8
    if field_bit_offset % 8 or field_bit_offset // 8 + width > len(octets):
        return False
    at = field_bit_offset // 8
    stated = int.from_bytes(octets[at : at + width], "big")
    if covers is Coverage.PRECEDING:
        return checksum(algorithm, octets[:at]) == stated
    zeroed = octets[:at] + bytes(width) + octets[at + width :]
    return checksum(algorithm, zeroed) == stated


class Coverage(Enum):
    """What a checksum covers: the complete encoding with its own field's bits zero (IPv4's
    header checksum, RFC 791 §3.1; the header of an ACPI table), or the octets that precede its
    field (a frame check sequence, as Ethernet's CRC-32 trails the frame it covers)."""

    WHOLE = "whole"
    PRECEDING = "preceding"


@dataclass(frozen=True)
class ChecksumSpec:
    """A `#BCIR-CHECKSUM` encoding object: the algorithm whose result a field carries, and what
    it covers."""

    algorithm: ChecksumAlgorithm
    covers: Coverage = Coverage.WHOLE
    #: What `ecn_user`'s concatenation reads to treat a field as one a post-encoding procedure
    #: fills: reserved where it sits, finished once the whole encoding is written.
    post_encoding: bool = True

    @property
    def width(self) -> int:
        return self.algorithm.width

    def reserve(self, name: str, out) -> None:
        from .ecn_props import IntForm

        if out.bit_length % 8:
            raise Asn1Error(
                f"ECN (BCIR extension): the checksum field {name!r} starts at bit "
                f"{out.bit_length}; a checksum field is octet-aligned, so a validator can find "
                f"it as octets"
            )
        out.mark_start(name)
        out.reserve(name, self.width, IntForm.POSITIVE_INT)

    def finish(self, name: str, out) -> None:
        """Set the reserved field to the checksum of what it covers: the complete encoding, its
        own bits zero (they are: a reserved field is zeros until patched), or the octets before
        it."""
        if out.bit_length % 8:
            raise Asn1Error(
                f"ECN (BCIR extension): a checksum covers whole octets, and the encoding before "
                f"#OUTER's padding is {out.bit_length} bits"
            )
        octets = out.octets()
        if self.covers is Coverage.PRECEDING:
            octets = octets[: out.start_of(name) // 8]
        out.patch(name, checksum(self.algorithm, octets))

    def describe(self) -> str:
        return f"bcir-checksum {self.algorithm.value} covers {self.covers.value}"


def builtin(class_name: str, enabled) -> str:
    """The grammar's builtin key for extension class `class_name`, refused unless its extension
    is among `enabled`."""
    found = CLASSES.get(class_name)
    if found is None:
        raise Asn1Error(
            f"ECN: {class_name} is in BCIR's extension namespace ({PREFIX}...), and no extension "
            f"defines it; the extensions are {', '.join(sorted(CLASSES))}"
        )
    extension, key = found
    if extension not in set(enabled):
        raise Asn1Error(
            f"ECN: {class_name} is a BCIR extension, not X.692 -- outside the conformance "
            f"claim, so this checker refuses it unless the caller enables "
            f"extensions={{{extension!r}}}"
        )
    return key


def parse_checksum_body(cursor, name: str) -> ChecksumSpec:
    """`{ ALGORITHM internet-checksum | crc-32 | octets-sum-to-zero [COVERS whole | preceding] }`."""
    cursor.expect("ALGORITHM")
    token = cursor.next()
    try:
        algorithm = ChecksumAlgorithm(token.text)
    except ValueError:
        raise Asn1Error(
            f"ECN (BCIR extension): {name}'s ALGORITHM is {token.text!r}; the algorithms are "
            f"{', '.join(a.value for a in ChecksumAlgorithm)}"
        ) from None
    covers = Coverage.WHOLE
    if cursor.accept("COVERS"):
        token = cursor.next()
        try:
            covers = Coverage(token.text)
        except ValueError:
            raise Asn1Error(
                f"ECN (BCIR extension): {name} COVERS {token.text!r}; it covers "
                f"{' or '.join(c.value for c in Coverage)}"
            ) from None
    if not cursor.eof():
        raise Asn1Error(
            f"ECN (BCIR extension): {name} has more than an ALGORITHM and what it COVERS"
        )
    return ChecksumSpec(algorithm, covers)


__all__ = [
    "CHECKSUM",
    "CLASSES",
    "EXTENSIONS",
    "PREFIX",
    "Beginnings",
    "ChecksumAlgorithm",
    "ChecksumSpec",
    "Coverage",
    "builtin",
    "checksum",
    "checksum_holds",
    "parse_checksum_body",
]
