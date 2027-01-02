"""IF-7: BCIR's ECN extensions -- constructs X.692 does not define, in a namespace of their own,
outside the conformance claim, and refused unless enabled.

**Why a namespace and a switch.** ECN (X.692) is a conformance target: "BCIR implements X.692"
is a claim every module this rail accepts has to keep true. A construct the Recommendation does
not define, folded into the same grammar, would make that claim untestable -- a module that
parses might be X.692 or might not. So an extension's classes are spelled `#BCIR-...`, a module
reaches them only when the caller enables them by name (`ecn_notation.parse_modules(...,
extensions={"checksum"})`), a module that uses one says so where it is read (`Edm.extensions`)
and in a line of its text where it is written again, and without the switch the reader refuses
it by name, citing this paragraph's reason (`docs/BCIR_ASN1_COMPILER_COMPARISON.md` §5.5, item 7).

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

X.692's codec (`ecn_codec.py`, and `runtime/c/bcir_ecn_codec.c` from its tables) sets the field
when it writes, and when it reads it refuses a sum that does not hold. `checksum_holds` is ACN's
`post-decoding-validator` for a caller that has octets and no codec: the field's octets against
the checksum of what the field covers.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from enum import Enum

#: The extensions this rail builds, by the name a caller enables them with.
CHECKSUM = "checksum"
EXTENSIONS = frozenset({CHECKSUM})
#: Each extension class and the extension that enables it. Every one is spelled `#BCIR-...`, as no class
#: of X.692 is (`ecn_notation.EXTENSION`).
CLASSES = {"#BCIR-CHECKSUM": CHECKSUM}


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

    @property
    def width(self) -> int:
        return self.algorithm.width


__all__ = [
    "CHECKSUM",
    "CLASSES",
    "EXTENSIONS",
    "Beginnings",
    "ChecksumAlgorithm",
    "ChecksumSpec",
    "Coverage",
    "checksum",
    "checksum_holds",
]
