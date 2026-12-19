"""IF-23: TLS 1.3's cipher suites, transcript and key schedule (RFC 8446 §4.4.1, §7).

Every secret is derived through the provider contract's HKDF-Extract and HKDF-Expand (IF-19), so
the schedule names the provider that computed it like every other result; nothing here is a
primitive of its own. A `log` callback receives each secret as it is derived, under the names
RFC 8448's traces give them, so a trace can be compared value for value.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from bcir.crypto.policy import DIGEST_SIZE
from bcir.tls.wire import TlsError, opaque, u16


@dataclasses.dataclass(frozen=True)
class Suite:
    code: int
    name: str
    aead: str
    hash: str
    key_size: int

    @property
    def hash_size(self) -> int:
        return DIGEST_SIZE[self.hash]


#: §B.4's suites this engine runs; CCM's two are refused as unsupported (not offered, not chosen).
SUITES = {
    0x1301: Suite(0x1301, "TLS_AES_128_GCM_SHA256", "aes-128-gcm", "sha256", 16),
    0x1302: Suite(0x1302, "TLS_AES_256_GCM_SHA384", "aes-256-gcm", "sha384", 32),
    0x1303: Suite(0x1303, "TLS_CHACHA20_POLY1305_SHA256", "chacha20-poly1305", "sha256", 32),
}
IV_SIZE = 12


class Transcript:
    """The handshake messages so far (§4.4.1), hashed on demand; a HelloRetryRequest replaces the
    first ClientHello by a synthetic ``message_hash`` message."""

    def __init__(self) -> None:
        self.messages: list[bytes] = []

    def add(self, message: bytes) -> None:
        self.messages.append(bytes(message))

    def data(self) -> bytes:
        return b"".join(self.messages)

    def hash(self, provider, digest: str, extra: bytes = b"") -> bytes:
        return provider.digest(digest, self.data() + extra)

    def restart_for_retry(self, provider, digest: str) -> None:
        """§4.4.1: ClientHello1 becomes ``message_hash || 00 00 Hash.length || Hash(CH1)``."""
        first = self.messages[0]
        h = provider.digest(digest, first)
        self.messages = [bytes([254, 0, 0, len(h)]) + h] + self.messages[1:]


def expand_label(provider, digest: str, secret: bytes, label: bytes, context: bytes, length: int):
    """HKDF-Expand-Label (§7.1)."""
    full = b"tls13 " + label
    if not 7 <= len(full) <= 255 or len(context) > 255:
        raise TlsError("internal_error", "an HKDF label or context outside its bounds")
    info = u16(length) + opaque(full, 7, 255) + opaque(context, 0, 255)
    return provider.hkdf_expand("hkdf-" + digest, secret, info, length)


class KeySchedule:
    """§7.1 for one connection and one suite. Secrets are kept by RFC 8448's names."""

    def __init__(
        self,
        provider,
        suite: Suite,
        psk: bytes | None = None,
        log: Callable[[str, bytes], None] | None = None,
    ) -> None:
        self.p = provider
        self.suite = suite
        self.h = suite.hash
        self.size = suite.hash_size
        self.log = log or (lambda name, value: None)
        self.secrets: dict[str, bytes] = {}
        self.empty_hash = provider.digest(self.h, b"")
        self.early = self._extract("early", bytes(self.size), psk or bytes(self.size))
        self.handshake_secret: bytes | None = None
        self.master: bytes | None = None

    def _extract(self, name: str, salt: bytes, ikm: bytes) -> bytes:
        out = self.p.hkdf_extract("hkdf-" + self.h, salt, ikm)
        self.secrets[name] = out
        self.log(name, out)
        return out

    def expand(self, secret: bytes, label: bytes, context: bytes, length: int) -> bytes:
        return expand_label(self.p, self.h, secret, label, context, length)

    def derive(self, name: str, secret: bytes, label: bytes, transcript_hash: bytes) -> bytes:
        """Derive-Secret (§7.1), kept and logged under `name`."""
        out = self.expand(secret, label, transcript_hash, self.size)
        self.secrets[name] = out
        self.log(name, out)
        return out

    # the early secret's branches
    def binder_key(self, external: bool) -> bytes:
        label = b"ext binder" if external else b"res binder"
        return self.derive("binder", self.early, label, self.empty_hash)

    def client_early_traffic(self, transcript_hash: bytes) -> bytes:
        return self.derive("c e traffic", self.early, b"c e traffic", transcript_hash)

    def early_exporter(self, transcript_hash: bytes) -> bytes:
        return self.derive("e exp master", self.early, b"e exp master", transcript_hash)

    # the handshake secret
    def handshake(self, shared: bytes, transcript_hash: bytes) -> tuple[bytes, bytes]:
        derived = self.derive("derived for handshake", self.early, b"derived", self.empty_hash)
        self.handshake_secret = self._extract("handshake", derived, shared)
        client = self.derive(
            "c hs traffic", self.handshake_secret, b"c hs traffic", transcript_hash
        )
        server = self.derive(
            "s hs traffic", self.handshake_secret, b"s hs traffic", transcript_hash
        )
        return client, server

    # the master secret
    def application(self, transcript_hash: bytes) -> tuple[bytes, bytes]:
        derived = self.derive(
            "derived for master", self.handshake_secret, b"derived", self.empty_hash
        )
        self.master = self._extract("master", derived, bytes(self.size))
        client = self.derive("c ap traffic", self.master, b"c ap traffic", transcript_hash)
        server = self.derive("s ap traffic", self.master, b"s ap traffic", transcript_hash)
        self.derive("exp master", self.master, b"exp master", transcript_hash)
        return client, server

    def resumption_master(self, transcript_hash: bytes) -> bytes:
        return self.derive("res master", self.master, b"res master", transcript_hash)

    # what each secret yields
    def finished_key(self, base: bytes) -> bytes:
        return self.expand(base, b"finished", b"", self.size)

    def finished(self, base: bytes, transcript_hash: bytes) -> bytes:
        """verify_data (§4.4.4)."""
        return self.p.mac("hmac-" + self.h, self.finished_key(base), transcript_hash)

    def traffic_keys(self, secret: bytes) -> tuple[bytes, bytes]:
        """(key, iv) for a traffic secret (§7.3)."""
        return (
            self.expand(secret, b"key", b"", self.suite.key_size),
            self.expand(secret, b"iv", b"", IV_SIZE),
        )

    def next_traffic(self, secret: bytes) -> bytes:
        """application_traffic_secret_N+1 (§7.2)."""
        return self.expand(secret, b"traffic upd", b"", self.size)

    def ticket_psk(self, resumption_master: bytes, nonce: bytes) -> bytes:
        """The PSK a NewSessionTicket carries (§4.6.1)."""
        return self.expand(resumption_master, b"resumption", nonce, self.size)

    def exporter(self, label: bytes, context: bytes, length: int) -> bytes:
        """TLS-Exporter (§7.5) over the exporter master secret."""
        secret = self.expand(self.secrets["exp master"], label, self.empty_hash, self.size)
        return self.expand(secret, b"exporter", self.p.digest(self.h, context), length)


def suite(code: int) -> Suite:
    found = SUITES.get(code)
    if found is None:
        raise TlsError("illegal_parameter", f"cipher suite {code:#06x}")
    return found
