"""IF-23: TLS 1.3's record layer (RFC 9846 §5), sans I/O.

`RecordReader` takes octets as they arrive and yields whole records; a declared length past the
bound is refused before any octet of the body is buffered (L3). `Protection` is one direction's
AEAD state: the per-record nonce (§5.3), the additional data (§5.2), the content type inside the
plaintext and its zero padding (§5.4). Every refusal is the alert §5 names.
"""

from __future__ import annotations

import dataclasses

from bcir.crypto.policy import CryptoError
from bcir.tls.schedule import IV_SIZE, Suite
from bcir.tls.wire import (
    APPLICATION_DATA,
    CHANGE_CIPHER_SPEC,
    CONTENT_TYPES,
    TlsError,
    u16,
)

MAX_PLAINTEXT = 1 << 14
#: §5.2: a TLSCiphertext's fragment is at most 2^14 + 256 octets.
MAX_CIPHERTEXT = MAX_PLAINTEXT + 256
TAG_SIZE = 16
SEQUENCE_LIMIT = 1 << 64


@dataclasses.dataclass(frozen=True)
class Record:
    content_type: int
    version: int
    fragment: bytes

    def encode(self) -> bytes:
        return (
            bytes([self.content_type]) + u16(self.version) + u16(len(self.fragment)) + self.fragment
        )


class RecordReader:
    """Whole records out of a stream of octets."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def feed(self, data: bytes) -> None:
        self.buffer += data
        if len(self.buffer) >= 5:
            self._header()

    def _header(self) -> tuple[int, int, int]:
        kind = self.buffer[0]
        version = int.from_bytes(self.buffer[1:3], "big")
        length = int.from_bytes(self.buffer[3:5], "big")
        if kind not in CONTENT_TYPES:
            raise TlsError("unexpected_message", f"a record of content type {kind}")
        if length > MAX_CIPHERTEXT:
            raise TlsError("record_overflow", f"a record of {length} octets")
        return kind, version, length

    def next(self) -> Record | None:
        if len(self.buffer) < 5:
            return None
        kind, version, length = self._header()
        if len(self.buffer) < 5 + length:
            return None
        fragment = bytes(self.buffer[5 : 5 + length])
        del self.buffer[: 5 + length]
        return Record(kind, version, fragment)


class Protection:
    """One direction's AEAD state (§5.2, §5.3)."""

    def __init__(self, provider, suite: Suite, key: bytes, iv: bytes) -> None:
        if len(iv) != IV_SIZE:
            raise TlsError("internal_error", "a TLS 1.3 IV is 12 octets")
        self.p = provider
        self.suite = suite
        self.key = key
        self.iv = iv
        self.sequence = 0
        #: the longest TLSInnerPlaintext accepted: 2^14 + 1, or the record_size_limit this side
        #: announced (RFC 8449 §4)
        self.limit = MAX_PLAINTEXT + 1
        #: the longest TLSInnerPlaintext that came
        self.largest = 0

    @property
    def left(self) -> int:
        """How many records this key may still protect (§5.5). What it opens is not held to that (§5.5: a receiver
        SHOULD NOT), but to the sequence numbers alone."""
        return self.suite.records - self.sequence

    def _nonce(self) -> bytes:
        if self.sequence >= SEQUENCE_LIMIT - 1:
            # §5.3: the sequence number never wraps; the connection rekeys or ends first
            raise TlsError("internal_error", "the record sequence number is exhausted")
        seq = self.sequence.to_bytes(IV_SIZE, "big")
        self.sequence += 1
        return bytes(a ^ b for a, b in zip(self.iv, seq, strict=True))

    def seal(self, content_type: int, data: bytes, padding: int = 0) -> bytes:
        inner = bytes(data) + bytes([content_type]) + bytes(padding)
        if len(inner) > MAX_PLAINTEXT + 1:
            raise TlsError("internal_error", "a TLSInnerPlaintext past 2^14 + 1 octets")
        if self.left < 1:
            raise TlsError(
                "internal_error", "a key that has protected all the records it may (§5.5)"
            )
        length = len(inner) + TAG_SIZE
        header = bytes([APPLICATION_DATA]) + u16(0x0303) + u16(length)
        return header + self.p.seal(self.suite.aead, self.key, self._nonce(), header, inner)

    def open(self, record: Record) -> tuple[int, bytes]:
        """(content type, content) of a protected record, or bad_record_mac."""
        if record.content_type != APPLICATION_DATA:
            raise TlsError("unexpected_message", "an unprotected record after keys are in use")
        if len(record.fragment) < TAG_SIZE + 1:
            raise TlsError("bad_record_mac", "a protected record shorter than its tag")
        header = bytes([APPLICATION_DATA]) + u16(record.version) + u16(len(record.fragment))
        nonce = self._nonce()
        try:
            inner = self.p.open(self.suite.aead, self.key, nonce, header, record.fragment)
        except CryptoError:
            raise TlsError("bad_record_mac", "the record does not authenticate") from None
        self.largest = max(self.largest, len(inner))
        if len(inner) > self.limit:
            raise TlsError("record_overflow", f"a TLSInnerPlaintext past {self.limit} octets")
        end = len(inner)
        while end and inner[end - 1] == 0:
            end -= 1
        if not end:
            # §5.4: all padding, no content type
            raise TlsError("unexpected_message", "a protected record with no content type")
        kind = inner[end - 1]
        if kind not in CONTENT_TYPES or kind == CHANGE_CIPHER_SPEC:
            raise TlsError("unexpected_message", f"a protected record of content type {kind}")
        return kind, inner[: end - 1]

    def trial_open(self, record: Record) -> tuple[int, bytes] | None:
        """For skipping rejected 0-RTT data (§4.3.10): a record that does not authenticate under
        this key is None, and the sequence number is not consumed by it."""
        saved = self.sequence
        try:
            return self.open(record)
        except TlsError as exc:
            if exc.alert != "bad_record_mac":
                raise
            self.sequence = saved
            return None
