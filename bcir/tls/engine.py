"""IF-23: TLS 1.3 (RFC 8446) as a sans-I/O engine: the client and server state machines.

A `Connection` owns no socket and no clock of its own. The caller feeds it the octets the peer
sent (`receive`), takes the octets it must send (`data_to_send`), and reads `Event`s; randomness
and time come from the configuration, so a run is reproducible to the octet (RFC 8448's traces
are replayed that way by `tools/tls/interop.py`).

Every refusal is a `TlsError` naming RFC 8446's alert. The connection sends that alert (under
the current write key, if there is one), closes, and raises the error to the caller; any other
failure inside the engine is `internal_error`, never a half-open state (L1).

**Research-grade.** This engine is held to RFC 8448's traces, OpenSSL in both roles and its own
refusals, but it has had no external review; until it has, a production path uses the hosted
provider's TLS (the roadmap's IF-23 row).

**Implemented:** the full handshake, HelloRetryRequest (with or without a cookie), PSK
resumption with (EC)DHE (``psk_dhe_ke``), 0-RTT data both ways (accepted, or rejected and
skipped), client authentication, middlebox compatibility mode, KeyUpdate, ALPN, SNI,
record_size_limit (RFC 8449), the exporter (§7.5). **Not implemented, refused or never offered:**
``psk_ke`` without (EC)DHE, external PSKs, post-handshake client authentication, the FFDHE groups,
X448 and Ed448, RSASSA-PKCS1-v1_5 in CertificateVerify (refused, §4.2.3), the CCM suites.
"""

from __future__ import annotations

import dataclasses
import hmac as _hmac
import os
import time
from collections.abc import Callable

from bcir.crypto.policy import CURVES, CryptoError
from bcir.tls import wire
from bcir.tls.record import MAX_PLAINTEXT, Protection, Record, RecordReader
from bcir.tls.schedule import SUITES, KeySchedule, Suite, Transcript
from bcir.tls.wire import (
    ALERT,
    ALERT_NAMES,
    ALERTS,
    APPLICATION_DATA,
    CHANGE_CIPHER_SPEC,
    HANDSHAKE,
    TlsError,
)

GROUPS = {wire.X25519: "x25519", wire.SECP256R1: "secp256r1", wire.SECP384R1: "secp384r1"}
_ECDH = {wire.SECP256R1: "ecdh-p256", wire.SECP384R1: "ecdh-p384"}

#: CertificateVerify's schemes (§4.2.3): the provider's algorithm, the key kind, the key's
#: curve or SPKI, and the PSS salt length (the digest's length, §4.2.3).
SCHEMES = {
    wire.ECDSA_SECP256R1_SHA256: ("ecdsa-p256-sha256", "ec", "P-256", None),
    wire.ECDSA_SECP384R1_SHA384: ("ecdsa-p384-sha384", "ec", "P-384", None),
    wire.RSA_PSS_RSAE_SHA256: ("rsa-pss-sha256", "rsa", None, 32),
    wire.RSA_PSS_RSAE_SHA384: ("rsa-pss-sha384", "rsa", None, 48),
    wire.RSA_PSS_RSAE_SHA512: ("rsa-pss-sha512", "rsa", None, 64),
    wire.RSA_PSS_PSS_SHA256: ("rsa-pss-sha256", "rsa", "rsa-pss", 32),
    wire.RSA_PSS_PSS_SHA384: ("rsa-pss-sha384", "rsa", "rsa-pss", 48),
    wire.RSA_PSS_PSS_SHA512: ("rsa-pss-sha512", "rsa", "rsa-pss", 64),
    wire.ED25519: ("ed25519", "ed25519", None, None),
}
DEFAULT_SCHEMES = (
    wire.ECDSA_SECP256R1_SHA256,
    wire.ECDSA_SECP384R1_SHA384,
    wire.ED25519,
    wire.RSA_PSS_RSAE_SHA256,
    wire.RSA_PSS_RSAE_SHA384,
    wire.RSA_PSS_RSAE_SHA512,
    wire.RSA_PSS_PSS_SHA256,
    wire.RSA_PSS_PSS_SHA384,
    wire.RSA_PSS_PSS_SHA512,
)
_CONTEXT = {
    "server": b"\x20" * 64 + b"TLS 1.3, server CertificateVerify\x00",
    "client": b"\x20" * 64 + b"TLS 1.3, client CertificateVerify\x00",
}

DEFAULT_CLIENT_ORDER = (
    wire.SERVER_NAME,
    wire.SUPPORTED_GROUPS,
    wire.KEY_SHARE,
    wire.EARLY_DATA,
    wire.SUPPORTED_VERSIONS,
    wire.SIGNATURE_ALGORITHMS,
    wire.ALPN,
    wire.COOKIE,
    wire.PSK_KEY_EXCHANGE_MODES,
    wire.RECORD_SIZE_LIMIT,
    wire.PADDING,
    wire.PRE_SHARED_KEY,
)
DEFAULT_SERVER_HELLO_ORDER = (wire.PRE_SHARED_KEY, wire.KEY_SHARE, wire.SUPPORTED_VERSIONS)
DEFAULT_RETRY_ORDER = (wire.KEY_SHARE, wire.COOKIE, wire.SUPPORTED_VERSIONS)
DEFAULT_EE_ORDER = (
    wire.SUPPORTED_GROUPS,
    wire.RECORD_SIZE_LIMIT,
    wire.SERVER_NAME,
    wire.ALPN,
    wire.EARLY_DATA,
)
#: §4.6.1: a ticket lives at most seven days; §8.3's window for a ticket's age on 0-RTT.
MAX_TICKET_LIFETIME = 604800
AGE_WINDOW_MS = 10000
MAX_HANDSHAKE = 1 << 17
MAX_DUMMY_CCS = 32


def _now_ms() -> int:
    return int(time.time() * 1000)


# --- credentials and the peer's key ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PeerKey:
    """The key a peer's certificate carries, as the provider contract takes it."""

    kind: str  # 'rsa', 'ec', 'ed25519'
    key: object
    curve: str | None = None
    rsa_pss: bool = False


def peer_key(leaf_der: bytes) -> PeerKey:
    """The leaf certificate's key, read by IF-20 (`bcir.pkix.x509`)."""
    from bcir.pkix import x509

    try:
        cert = x509.read_certificate(leaf_der)
    except x509.PkixError as exc:
        raise TlsError("bad_certificate", f"the certificate does not read: {exc}") from None
    key = cert.key
    if key is None or key.kind not in ("rsa", "ec", "ed25519"):
        raise TlsError("unsupported_certificate", "a certificate key TLS 1.3 cannot verify with")
    return PeerKey(key.kind, key.key, key.curve, key.name == "rsa-pss")


@dataclasses.dataclass
class Credential:
    """A certificate chain (leaf first, DER) and its private key as the provider contract takes
    it. `signer`, when given, makes the signature in the provider's place (RFC 8448's replay)."""

    chain: tuple[bytes, ...]
    private: object
    signer: Callable[[int, bytes], bytes] | None = None

    def __post_init__(self) -> None:
        self.chain = tuple(self.chain)
        self.key = peer_key(self.chain[0])

    def schemes(self) -> list[int]:
        return [s for s in SCHEMES if _fits(s, self.key)]


def _fits(scheme: int, key: PeerKey) -> bool:
    if scheme not in SCHEMES:
        return False
    _, kind, detail, _ = SCHEMES[scheme]
    if kind != key.kind:
        return False
    if kind == "ec":
        return detail == key.curve
    if kind == "rsa":
        return (detail == "rsa-pss") == key.rsa_pss
    return True


# --- verifying the peer's chain -------------------------------------------------------------


class PkixVerifier:
    """The peer's chain through IF-20's path validation (`bcir.pkix.path.verify`), to `anchors`,
    for the server or client role, with the server's name checked as RFC 6125 asks."""

    def __init__(self, anchors, providers, *, when=None, purpose: str = "server") -> None:
        from bcir.pkix import x509

        self.anchors = [x509.read_certificate(a) for a in anchors]
        self.providers = list(providers)
        self.when = when
        self.purpose = purpose

    def __call__(self, chain: list[bytes], server_name: str | None) -> PeerKey:
        import datetime

        from bcir.pkix import path, x509

        try:
            certs = [x509.read_certificate(c) for c in chain]
        except x509.PkixError as exc:
            raise TlsError("bad_certificate", f"a certificate does not read: {exc}") from None
        when = self.when or datetime.datetime.now(datetime.UTC)
        role = path.Role(
            purpose=path.SERVER_AUTH if self.purpose == "server" else path.CLIENT_AUTH,
            peer_name=path.peer_name("DNS", server_name) if server_name else None,
        )
        result = path.verify(
            certs[0], certs[1:], self.anchors, path.Inputs(time=when), self.providers, role
        )
        if not result.valid:
            alert = {
                "no-path": "unknown_ca",
                "time": "certificate_expired",
                "revoked": "certificate_revoked",
            }.get(result.code, "bad_certificate")
            raise TlsError(
                alert, f"the peer's path does not validate: {result.code} {result.detail}"
            )
        return peer_key(chain[0])


class PinnedVerifier:
    """Accepts exactly one chain: for a peer whose certificate is known beforehand (RFC 8448's
    traces carry their own self-signed ones); every other chain is bad_certificate."""

    def __init__(self, chain) -> None:
        self.chain = [bytes(c) for c in chain]

    def __call__(self, chain: list[bytes], server_name: str | None) -> PeerKey:
        if [bytes(c) for c in chain] != self.chain:
            raise TlsError("bad_certificate", "not the pinned certificate chain")
        return peer_key(chain[0])


# --- configuration --------------------------------------------------------------------------


@dataclasses.dataclass
class Ticket:
    """What a client keeps from a NewSessionTicket (§4.6.1) to resume with."""

    ticket: bytes
    psk: bytes
    suite: int
    lifetime: int
    age_add: int
    received_ms: int
    max_early_data: int
    alpn: bytes | None
    server_name: str | None


@dataclasses.dataclass
class _Issued:
    """What a server keeps for a ticket it issued."""

    psk: bytes
    suite: int
    issued_ms: int
    lifetime: int
    age_add: int
    max_early_data: int
    alpn: bytes | None
    server_name: str | None
    early_used: bool = False


@dataclasses.dataclass
class ClientConfig:
    provider: object
    verifier: Callable[[list[bytes], str | None], PeerKey]
    server_name: str | None = None
    cipher_suites: tuple = (0x1301, 0x1302, 0x1303)
    groups: tuple = (wire.X25519, wire.SECP256R1, wire.SECP384R1)
    key_share_groups: tuple = (wire.X25519,)
    signature_algorithms: tuple = DEFAULT_SCHEMES
    alpn: tuple = ()
    record_size_limit: int | None = None
    compatibility_mode: bool = False
    credential: Credential | None = None
    ticket: Ticket | None = None
    extension_order: tuple = DEFAULT_CLIENT_ORDER
    #: octets sent as they are, at their place in `extension_order` (an extension this engine
    #: neither writes nor reads, such as RFC 5746's renegotiation_info in RFC 8448's traces)
    extra_extensions: tuple = ()
    #: the padding extension's length (RFC 7685) for a ClientHello of `length` octets without
    #: it (binders included); None for no padding
    padding: Callable[[int], int | None] | None = None
    random: Callable[[int], bytes] = os.urandom
    clock: Callable[[], int] = _now_ms
    max_handshake: int = MAX_HANDSHAKE


@dataclasses.dataclass
class ServerConfig:
    provider: object
    credentials: tuple = ()
    cipher_suites: tuple = (0x1301, 0x1302, 0x1303)
    groups: tuple = (wire.X25519, wire.SECP256R1, wire.SECP384R1)
    #: send a HelloRetryRequest for the first of `groups` the client supports, even when the
    #: client sent a share for a later one (RFC 8448 §5's server prefers P-256 this way)
    retry_for_preferred_group: bool = False
    signature_algorithms: tuple = DEFAULT_SCHEMES
    alpn: tuple = ()
    record_size_limit: int | None = None
    #: the server's supported_groups in EncryptedExtensions (§4.2.7 allows it), if any
    advertise_groups: tuple | None = None
    acknowledge_server_name: bool = True
    request_client_certificate: bool = False
    require_client_certificate: bool = False
    client_verifier: Callable[[list[bytes], str | None], PeerKey] | None = None
    cookie: Callable[[bytes], bytes] | None = None
    tickets: int = 1
    ticket_lifetime: int = 7200
    ticket_size: int = 32
    max_early_data: int = 0
    #: the tickets this server issued, shared between its connections (single use for 0-RTT)
    ticket_store: dict = dataclasses.field(default_factory=dict)
    server_hello_order: tuple = DEFAULT_SERVER_HELLO_ORDER
    retry_order: tuple = DEFAULT_RETRY_ORDER
    encrypted_extensions_order: tuple = DEFAULT_EE_ORDER
    random: Callable[[int], bytes] = os.urandom
    clock: Callable[[], int] = _now_ms
    max_handshake: int = MAX_HANDSHAKE


# --- events ---------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HandshakeComplete:
    suite: str
    group: str | None
    resumed: bool
    early_data_accepted: bool
    retried: bool
    alpn: bytes | None
    server_name: str | None
    peer_chain: tuple


@dataclasses.dataclass(frozen=True)
class ApplicationData:
    data: bytes
    early: bool = False


@dataclasses.dataclass(frozen=True)
class TicketReceived:
    ticket: Ticket


@dataclasses.dataclass(frozen=True)
class KeyUpdated:
    requested: bool


@dataclasses.dataclass(frozen=True)
class AlertReceived:
    alert: str


@dataclasses.dataclass(frozen=True)
class Closed:
    """The peer's close_notify."""


# --- the connection -------------------------------------------------------------------------


class Connection:
    """One TLS 1.3 connection, client or server, driven by its caller."""

    def __init__(self, config, role: str) -> None:
        self.config = config
        self.role = role
        self.p = config.provider
        self.state = "start"
        self.reader = RecordReader()
        self.out = bytearray()
        self.events: list = []
        self.hs_buffer = bytearray()
        self.transcript = Transcript()
        self.read: Protection | None = None
        self.write: Protection | None = None
        self.read_epoch = "plaintext"
        self.write_epoch = "plaintext"
        self.schedule: KeySchedule | None = None
        self.suite: Suite | None = None
        self.group: int | None = None
        self.secrets: dict[str, bytes] = {}
        self.error: TlsError | None = None
        self.peer_closed = False
        self.closed = False
        self.ccs_seen = 0
        self.ccs_sent = False
        self.first_hello_seen = False
        self.handshake_done = False
        self.retried = False
        self.resumed = False
        self.early_accepted = False
        self.alpn: bytes | None = None
        self.server_name: str | None = None
        self.peer_chain: tuple = ()
        self.peer_record_limit = MAX_PLAINTEXT
        self.read_limit = MAX_PLAINTEXT + 1
        self.skip_early = 0  # octets of rejected 0-RTT data still allowed to be skipped
        self.c_ap = self.s_ap = b""

    # the caller's side ------------------------------------------------------------------------

    def data_to_send(self) -> bytes:
        out = bytes(self.out)
        self.out.clear()
        return out

    def receive(self, data: bytes) -> list:
        """Feed octets from the peer; the events they complete. A refusal queues its alert,
        closes the connection and is raised."""
        if self.closed or self.peer_closed:
            return []  # §6.1: data after a closure alert is ignored
        try:
            self.reader.feed(data)
            while not (self.closed or self.peer_closed):
                record = self.reader.next()
                if record is None:
                    break
                self._record(record)
        except TlsError as exc:
            self._fail(exc)
            raise
        except Exception as exc:  # fail closed: any other failure is internal_error (L1)
            err = TlsError("internal_error", f"{type(exc).__name__}: {exc}")
            self._fail(err)
            raise err from exc
        events, self.events = self.events, []
        return events

    def send(self, data: bytes) -> None:
        """Application data, once the handshake is complete (or 0-RTT, see `start`)."""
        if self.closed or not self.handshake_done:
            raise TlsError("internal_error", "application data before the handshake completes")
        self._send_data(bytes(data))

    def close(self) -> None:
        """close_notify (§6.1)."""
        if not self.closed:
            self._send_alert("close_notify")
            self.closed = True

    def key_update(self, request_peer: bool = True) -> None:
        """Send a KeyUpdate (§4.6.3) and move this side's write key forward."""
        if not self.handshake_done or self.closed:
            raise TlsError("internal_error", "KeyUpdate before the handshake completes")
        self._flight([wire.key_update(request_peer)])
        self._update_write()

    def exporter(self, label: bytes, context: bytes, length: int) -> bytes:
        if not self.handshake_done:
            raise TlsError("internal_error", "the exporter before the handshake completes")
        return self.schedule.exporter(label, context, length)

    # records ----------------------------------------------------------------------------------

    def _fail(self, exc: TlsError) -> None:
        if self.closed:
            return
        self.error = exc
        try:
            self._send_alert(exc.alert)
        except Exception:  # noqa: BLE001 -- the alert is best effort; the refusal stands
            pass
        self.closed = True

    def _send_alert(self, name: str) -> None:
        body = bytes([1 if name in ("close_notify", "user_canceled") else 2, ALERTS[name]])
        self._emit(ALERT, body)

    def _emit(self, content_type: int, data: bytes, version: int = 0x0303) -> None:
        if self.write is None:
            self.out += Record(content_type, version, data).encode()
        else:
            self.out += self.write.seal(content_type, data)

    def _send_data(self, data: bytes) -> None:
        limit = self.peer_record_limit
        if not data:
            self._emit(APPLICATION_DATA, b"")
        for i in range(0, len(data), limit):
            self._emit(APPLICATION_DATA, data[i : i + limit])

    def _flight(self, messages: list[bytes], version: int = 0x0303) -> None:
        """Handshake messages in as few records as the fragment limit allows (§5.1)."""
        data = b"".join(messages)
        limit = self.peer_record_limit
        for i in range(0, len(data), limit):
            self._emit(HANDSHAKE, data[i : i + limit], version)

    def _send_ccs(self) -> None:
        """Middlebox compatibility mode's one dummy change_cipher_spec (§D.4)."""
        if not self.ccs_sent:
            self.out += Record(CHANGE_CIPHER_SPEC, 0x0303, b"\x01").encode()
            self.ccs_sent = True

    def _protection(self, secret: bytes) -> Protection:
        key, iv = self.schedule.traffic_keys(secret)
        prot = Protection(self.p, self.suite, key, iv)
        return prot

    def _set_read(self, secret: bytes, epoch: str) -> None:
        if self.hs_buffer:
            # §5.1: handshake messages never span a key change
            raise TlsError("unexpected_message", "a handshake message spans a key change")
        self.read = self._protection(secret)
        self.read.limit = self.read_limit
        self.read_epoch = epoch
        self.read_secret = secret

    def _set_write(self, secret: bytes, epoch: str) -> None:
        self.write = self._protection(secret)
        self.write_epoch = epoch
        self.write_secret = secret

    def _update_write(self) -> None:
        self._set_write(self.schedule.next_traffic(self.write_secret), "application")

    def _record(self, record: Record) -> None:
        kind = record.content_type
        if kind == CHANGE_CIPHER_SPEC:
            # §5: one octet 0x01, unprotected, between the first ClientHello and the peer's
            # Finished; dropped. Anything else is unexpected_message.
            if (
                record.fragment != b"\x01"
                or not self.first_hello_seen
                or self.handshake_done
                or self.ccs_seen >= MAX_DUMMY_CCS
            ):
                raise TlsError("unexpected_message", "a change_cipher_spec record")
            self.ccs_seen += 1
            return
        if self.read is None or (kind == ALERT and not self.handshake_done):
            if kind == APPLICATION_DATA:
                if self.skip_early > 0 or self.state == "wait_ch2":
                    self._skip(record)
                    return
                raise TlsError("unexpected_message", "application data before any key")
            if len(record.fragment) > MAX_PLAINTEXT:
                raise TlsError("record_overflow", "a plaintext record past 2^14 octets")
            content = record.fragment
        else:
            if self.skip_early > 0:
                opened = self.read.trial_open(record)
                if opened is None:
                    self._skip(record)
                    return
                self.skip_early = 0
                kind, content = opened
            else:
                kind, content = self.read.open(record)
        if self.hs_buffer and kind != HANDSHAKE:
            raise TlsError("unexpected_message", "a record between a handshake message's fragments")
        if kind == HANDSHAKE:
            if not content:
                raise TlsError("unexpected_message", "a zero-length handshake fragment")
            self._handshake_octets(content)
        elif kind == ALERT:
            self._alert(content)
        else:
            self._application(content)

    def _skip(self, record: Record) -> None:
        """Rejected 0-RTT data (§4.2.10): skipped up to the limit, then refused."""
        size = len(record.fragment)
        if size > self.skip_early:
            raise TlsError("unexpected_message", "more rejected early data than is allowed")
        self.skip_early -= size

    def _alert(self, content: bytes) -> None:
        if len(content) != 2:
            raise TlsError("decode_error", "an alert is two octets")
        name = ALERT_NAMES.get(content[1], f"alert {content[1]}")
        if name == "close_notify":
            self.peer_closed = True
            self.events.append(Closed())
        elif name == "user_canceled":
            self.events.append(AlertReceived(name))
        else:  # §6.2: every other alert is fatal
            self.events.append(AlertReceived(name))
            self.closed = True

    def _application(self, data: bytes) -> None:
        if self.role == "server" and self.read_epoch == "early":
            self.events.append(ApplicationData(data, early=True))
            return
        if self.read_epoch != "application":
            raise TlsError("unexpected_message", "application data under a handshake key")
        self.events.append(ApplicationData(data))

    def _handshake_octets(self, content: bytes) -> None:
        self.hs_buffer += content
        while len(self.hs_buffer) >= 4:
            length = int.from_bytes(self.hs_buffer[1:4], "big")
            if length > self.config.max_handshake:
                raise TlsError("decode_error", f"a handshake message of {length} octets")
            if len(self.hs_buffer) < 4 + length:
                return
            raw = bytes(self.hs_buffer[: 4 + length])
            del self.hs_buffer[: 4 + length]
            self._message(raw[0], raw[4:], raw)

    def _message(self, kind: int, body: bytes, raw: bytes) -> None:
        handler = self._handlers().get((self.state, kind))
        if handler is None:
            if self.state == "connected":
                handler = self._post_handshake(kind)
            if handler is None:
                name = wire.HANDSHAKE_NAMES.get(kind, f"handshake type {kind}")
                raise TlsError("unexpected_message", f"a {name} in state {self.state}")
        handler(body, raw)

    def _post_handshake(self, kind: int):
        if kind == wire.KEY_UPDATE:
            return self._key_update
        if kind == wire.NEW_SESSION_TICKET and self.role == "client":
            return self._new_session_ticket
        return None

    def _key_update(self, body: bytes, raw: bytes) -> None:
        requested = wire.read_key_update(body)
        self._set_read(self.schedule.next_traffic(self.read_secret), "application")
        if requested and not self.closed:
            self._flight([wire.key_update(False)])
            self._update_write()
        self.events.append(KeyUpdated(requested))

    # shared pieces -----------------------------------------------------------------------------

    def _keypair(self, group: int) -> tuple[bytes, bytes]:
        rand = self.config.random
        if group == wire.X25519:
            private = rand(32)
            return private, self.p.x25519_public(private)
        if group in _ECDH:
            size, order = CURVES[{"ecdh-p256": "P-256", "ecdh-p384": "P-384"}[_ECDH[group]]]
            for _ in range(64):
                private = rand(size)
                if 0 < int.from_bytes(private, "big") < order:
                    return private, self.p.ecdh_public(_ECDH[group], private)
            raise TlsError("internal_error", "no private scalar in 64 draws")
        raise TlsError("internal_error", f"group {group:#06x} is not implemented")

    def _shared(self, group: int, private: bytes, peer: bytes) -> bytes:
        """§4.2.8.1-2: the peer's share is checked; a bad one is illegal_parameter."""
        try:
            if group == wire.X25519:
                if len(peer) != 32:
                    raise TlsError("illegal_parameter", "an X25519 share is 32 octets")
                return self.p.x25519(private, peer)
            if group in _ECDH:
                return self.p.ecdh(_ECDH[group], private, peer)
        except CryptoError as exc:
            if exc.code in ("invalid-key", "invalid-input"):
                raise TlsError("illegal_parameter", f"the peer's key share: {exc.detail}") from None
            raise
        raise TlsError("illegal_parameter", f"group {group:#06x}")

    def _sign(self, credential: Credential, scheme: int, side: str) -> bytes:
        content = _CONTEXT[side] + self.transcript.hash(self.p, self.suite.hash)
        if credential.signer is not None:
            return credential.signer(scheme, content)
        name, _, _, salt = SCHEMES[scheme]
        return self.p.sign(name, credential.private, content, salt_length=salt)

    def _verify(self, key: PeerKey, scheme: int, signature: bytes, side: str, offered) -> None:
        if scheme not in offered or scheme not in SCHEMES:
            raise TlsError("illegal_parameter", f"signature scheme {scheme:#06x} was not offered")
        if not _fits(scheme, key):
            raise TlsError("illegal_parameter", f"scheme {scheme:#06x} does not fit the key")
        content = _CONTEXT[side] + self.transcript.hash(self.p, self.suite.hash)
        name, _, _, salt = SCHEMES[scheme]
        try:
            self.p.verify(name, key.key, content, signature, salt_length=salt)
        except CryptoError as exc:
            if exc.code == "policy":
                raise TlsError("insufficient_security", f"the key policy: {exc.detail}") from None
            raise TlsError("decrypt_error", f"the CertificateVerify: {exc.code}") from None

    def _finished(self, base: bytes) -> bytes:
        return self.schedule.finished(base, self.transcript.hash(self.p, self.suite.hash))

    def _check_finished(self, base: bytes, body: bytes) -> None:
        expected = self._finished(base)
        if len(body) != len(expected) or not _hmac.compare_digest(expected, body):
            raise TlsError("decrypt_error", "the Finished does not verify")

    def _complete(self) -> None:
        self.handshake_done = True
        self.state = "connected"
        self.events.append(
            HandshakeComplete(
                self.suite.name,
                GROUPS.get(self.group),
                self.resumed,
                self.early_accepted,
                self.retried,
                self.alpn,
                self.server_name,
                self.peer_chain,
            )
        )

    def _log(self, name: str, value: bytes) -> None:
        self.secrets[name] = value


def _ordered(exts: dict, order) -> list[tuple[int, bytes]]:
    first = [(k, exts[k]) for k in order if k in exts]
    return first + [(k, v) for k, v in exts.items() if k not in order]


def _u16s(data: bytes, lo: int, hi: int, what: str) -> list[int]:
    r = wire.Reader(data, what)
    out = r.uints(2, lo, hi, what)
    r.done()
    return out


# --- the client -----------------------------------------------------------------------------


class Client(Connection):
    def __init__(self, config: ClientConfig) -> None:
        super().__init__(config, "client")
        self.offered: set[int] = set()
        self.shares: dict[int, tuple[bytes, bytes]] = {}
        self.cookie: bytes | None = None
        self.early_data: bytes | None = None
        self.ticket: Ticket | None = None
        self.psk_offered = False
        self.server_name = config.server_name
        self.certificate_request: tuple | None = None
        self.peer: PeerKey | None = None
        self.retry_suite: int | None = None
        self.res_master = b""

    def _handlers(self):
        return {
            ("wait_sh", wire.SERVER_HELLO): self._server_hello,
            ("wait_ee", wire.ENCRYPTED_EXTENSIONS): self._encrypted_extensions,
            ("wait_cert_cr", wire.CERTIFICATE_REQUEST): self._certificate_request,
            ("wait_cert_cr", wire.CERTIFICATE): self._certificate,
            ("wait_cert", wire.CERTIFICATE): self._certificate,
            ("wait_cv", wire.CERTIFICATE_VERIFY): self._certificate_verify,
            ("wait_finished", wire.FINISHED): self._server_finished,
        }

    def start(self, early_data: bytes | None = None) -> None:
        """Send the ClientHello; with `early_data` and a ticket that allows it, 0-RTT data too."""
        if self.state != "start":
            raise TlsError("internal_error", "the handshake has started")
        cfg = self.config
        try:
            for group in cfg.key_share_groups:
                if group not in cfg.groups:
                    raise TlsError("internal_error", "a key share for a group not offered")
                self.shares[group] = self._keypair(group)
            self.random = cfg.random(32)
            self.session_id = cfg.random(32) if cfg.compatibility_mode else b""
            ticket = cfg.ticket
            if ticket is not None and (
                ticket.suite not in cfg.cipher_suites
                or cfg.clock() - ticket.received_ms > ticket.lifetime * 1000
            ):
                ticket = None
            self.ticket = ticket
            if early_data is not None:
                if ticket is None or len(early_data) > ticket.max_early_data:
                    raise TlsError("internal_error", "no ticket allows this much early data")
                self.early_data = bytes(early_data)
            hello = self._client_hello(retry=False)
            self.first_hello_seen = True
            self.transcript.add(hello)
            self._flight([hello], version=0x0301)
            if self.early_data is not None:
                if cfg.compatibility_mode:
                    self._send_ccs()
                self.suite = SUITES[ticket.suite]
                self.schedule = KeySchedule(self.p, self.suite, ticket.psk, self._log)
                hello_hash = self.transcript.hash(self.p, self.suite.hash)
                c_e = self.schedule.client_early_traffic(hello_hash)
                self.schedule.early_exporter(hello_hash)
                self._set_write(c_e, "early")
                self._send_data(self.early_data)
            self.state = "wait_sh"
        except TlsError as exc:
            self._fail(exc)
            raise

    def _client_hello(self, retry: bool) -> bytes:
        cfg = self.config
        exts: dict[int, bytes] = {}
        if cfg.server_name:
            exts[wire.SERVER_NAME] = wire.write_server_name(cfg.server_name)
        exts[wire.SUPPORTED_GROUPS] = wire.uints(cfg.groups, 2, 2, (1 << 16) - 1)
        exts[wire.KEY_SHARE] = wire.opaque(
            b"".join(wire.write_key_share_entry(g, pub) for g, (_, pub) in self.shares.items()),
            0,
            (1 << 16) - 1,
        )
        if self.early_data is not None and not retry:
            exts[wire.EARLY_DATA] = b""
        exts[wire.SUPPORTED_VERSIONS] = wire.uints([wire.TLS13], 2, 2, 254)
        exts[wire.SIGNATURE_ALGORITHMS] = wire.uints(cfg.signature_algorithms, 2, 2, (1 << 16) - 2)
        if cfg.alpn:
            exts[wire.ALPN] = wire.write_alpn(cfg.alpn)
        if self.cookie is not None:
            exts[wire.COOKIE] = wire.opaque(self.cookie, 1, (1 << 16) - 1)
        exts[wire.PSK_KEY_EXCHANGE_MODES] = wire.opaque(bytes([wire.PSK_DHE_KE]), 1, 255)
        if cfg.record_size_limit is not None:
            exts[wire.RECORD_SIZE_LIMIT] = wire.u16(cfg.record_size_limit)
        for code, data in cfg.extra_extensions:
            exts[code] = bytes(data)
        ordered = _ordered(exts, cfg.extension_order)
        psk_ext, binders_size = None, 0
        if self.ticket is not None:
            t = self.ticket
            age = (cfg.clock() - t.received_ms + t.age_add) % (1 << 32)
            size = SUITES[t.suite].hash_size
            psk_ext = wire.write_offered_psks([(t.ticket, age)], [bytes(size)])
            binders_size = 2 + 1 + size
        if cfg.padding is not None:
            trial = self._hello_bytes(ordered, psk_ext)
            pad = cfg.padding(len(trial))
            if pad is not None:
                ordered = self._place(ordered, wire.PADDING, bytes(pad))
        hello = self._hello_bytes(ordered, psk_ext)
        if psk_ext is not None:
            truncated = hello[:-binders_size]
            binder = self._binder(self.transcript.data() + truncated)
            psk_ext = psk_ext[: len(psk_ext) - len(binder)] + binder
            hello = self._hello_bytes(ordered, psk_ext)
        self.psk_offered = psk_ext is not None
        self.offered = {k for k, _ in ordered} | ({wire.PRE_SHARED_KEY} if psk_ext else set())
        return hello

    def _place(self, ordered, code: int, data: bytes):
        order = list(self.config.extension_order)
        if code not in order:
            return ordered + [(code, data)]
        rank = {k: i for i, k in enumerate(order)}
        out = list(ordered)
        at = next(
            (i for i, (k, _) in enumerate(out) if rank.get(k, len(order)) > rank[code]), len(out)
        )
        out.insert(at, (code, data))
        return out

    def _hello_bytes(self, ordered, psk_ext) -> bytes:
        exts = list(ordered) + ([(wire.PRE_SHARED_KEY, psk_ext)] if psk_ext is not None else [])
        return wire.ClientHello(
            wire.TLS12,
            self.random,
            self.session_id,
            list(self.config.cipher_suites),
            b"\x00",
            exts,
        ).encode()

    def _binder(self, transcript: bytes) -> bytes:
        """§4.2.11.2: the binder over the transcript up to the binders."""
        suite = SUITES[self.ticket.suite]
        schedule = KeySchedule(self.p, suite, self.ticket.psk, self._log)
        key = schedule.binder_key(external=False)
        return schedule.finished(key, self.p.digest(suite.hash, transcript))

    def _server_hello(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        sh = wire.read_server_hello(body)
        if sh.legacy_version != wire.TLS12:
            raise TlsError(
                "illegal_parameter", f"a ServerHello legacy_version {sh.legacy_version:#06x}"
            )
        version = wire.single_u16(sh.ext(wire.SUPPORTED_VERSIONS), "supported_versions")
        if version != wire.TLS13:
            raise TlsError("illegal_parameter", f"version {version:#06x} was not offered")
        if sh.session_id != self.session_id:
            raise TlsError("illegal_parameter", "the legacy_session_id is not echoed")
        if sh.compression != 0:
            raise TlsError("illegal_parameter", "a compression method")
        if sh.cipher_suite not in cfg.cipher_suites or sh.cipher_suite not in SUITES:
            raise TlsError(
                "illegal_parameter", f"cipher suite {sh.cipher_suite:#06x} was not offered"
            )
        for kind, _ in sh.extensions:
            if kind not in self.offered and not (sh.retry and kind == wire.COOKIE):
                raise TlsError("unsupported_extension", f"extension {kind} was not offered")
        if sh.retry:
            self._retry(sh, raw)
            return
        if self.retried and sh.cipher_suite != self.retry_suite:
            raise TlsError("illegal_parameter", "the ServerHello's suite is not the retry's")
        suite = SUITES[sh.cipher_suite]
        psk = None
        selected = sh.ext(wire.PRE_SHARED_KEY)
        if selected is not None:
            if wire.single_u16(selected, "pre_shared_key") != 0 or not self.psk_offered:
                raise TlsError("illegal_parameter", "a PSK identity that was not offered")
            if SUITES[self.ticket.suite].hash != suite.hash:
                raise TlsError("illegal_parameter", "a suite whose hash is not the PSK's")
            psk = self.ticket.psk
            self.resumed = True
        share = sh.ext(wire.KEY_SHARE)
        if share is None:
            raise TlsError("missing_extension", "no key_share (only psk_dhe_ke was offered)")
        group, peer = wire.key_share_entry(share)
        if group not in self.shares:
            raise TlsError("illegal_parameter", f"a share for group {group:#06x} not offered")
        shared = self._shared(group, self.shares[group][0], peer)
        self.group, self.suite = group, suite
        self.transcript.add(raw)
        self.schedule = KeySchedule(self.p, suite, psk, self._log)
        self.c_hs, self.s_hs = self.schedule.handshake(
            shared, self.transcript.hash(self.p, suite.hash)
        )
        self._set_read(self.s_hs, "handshake")
        self.state = "wait_ee"

    def _retry(self, sh, raw: bytes) -> None:
        cfg = self.config
        if self.retried:
            raise TlsError("unexpected_message", "a second HelloRetryRequest")
        share, cookie = sh.ext(wire.KEY_SHARE), sh.ext(wire.COOKIE)
        if share is None and cookie is None:
            raise TlsError("illegal_parameter", "a HelloRetryRequest that changes nothing")
        group = None
        if share is not None:
            group = wire.single_u16(share, "key_share")
            if group not in cfg.groups or group in self.shares:
                raise TlsError("illegal_parameter", f"a retry for group {group:#06x}")
        if cookie is not None:
            r = wire.Reader(cookie, "cookie")
            self.cookie = r.opaque(1, (1 << 16) - 1, "cookie")
            r.done()
        self.retried = True
        self.retry_suite = sh.cipher_suite
        self.suite = SUITES[sh.cipher_suite]
        self.transcript.restart_for_retry(self.p, self.suite.hash)
        self.transcript.add(raw)
        if group is not None:
            self.shares = {group: self._keypair(group)}
        if self.early_data is not None:  # §4.2.10: no early data after a retry
            self.early_data = None
            self.write, self.write_epoch = None, "plaintext"
        if self.ticket is not None and SUITES[self.ticket.suite].hash != self.suite.hash:
            self.ticket = None
        hello = self._client_hello(retry=True)
        if cfg.compatibility_mode:
            self._send_ccs()
        self.transcript.add(hello)
        self._flight([hello])

    def _encrypted_extensions(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        for kind, data in wire.read_encrypted_extensions(body):
            if kind not in self.offered:
                raise TlsError("unsupported_extension", f"extension {kind} was not offered")
            if kind == wire.SERVER_NAME:
                wire.empty(data, "server_name")
            elif kind == wire.EARLY_DATA:  # offered only with early data (and not after a retry)
                wire.empty(data, "early_data")
                self.early_accepted = True
            elif kind == wire.ALPN:
                names = wire.alpn_list(data)
                if len(names) != 1 or names[0] not in cfg.alpn:
                    raise TlsError("illegal_parameter", "an application protocol not offered")
                self.alpn = names[0]
            elif kind == wire.RECORD_SIZE_LIMIT:
                self.peer_record_limit = min(MAX_PLAINTEXT, wire.record_size_limit(data) - 1)
            elif kind == wire.SUPPORTED_GROUPS:
                _u16s(data, 2, (1 << 16) - 1, "supported_groups")
        self.transcript.add(raw)
        self.state = "wait_finished" if self.resumed else "wait_cert_cr"

    def _certificate_request(self, body: bytes, raw: bytes) -> None:
        request = wire.read_certificate_request(body)
        if request.context:
            raise TlsError("illegal_parameter", "a handshake CertificateRequest with a context")
        algs = request.ext(wire.SIGNATURE_ALGORITHMS)
        if algs is None:
            raise TlsError("missing_extension", "a CertificateRequest without signature_algorithms")
        self.certificate_request = (request.context, _u16s(algs, 2, (1 << 16) - 2, "schemes"))
        self.transcript.add(raw)
        self.state = "wait_cert"

    def _certificate(self, body: bytes, raw: bytes) -> None:
        cert = wire.read_certificate(body)
        if cert.context:
            raise TlsError("illegal_parameter", "a server Certificate with a context")
        if not cert.entries:
            raise TlsError("decode_error", "an empty server certificate_list (§4.4.2.4)")
        for _, exts in cert.entries:
            if exts:
                raise TlsError("unsupported_extension", "a certificate extension not requested")
        self.peer = self.config.verifier(cert.chain, self.config.server_name)
        self.peer_chain = tuple(cert.chain)
        self.transcript.add(raw)
        self.state = "wait_cv"

    def _certificate_verify(self, body: bytes, raw: bytes) -> None:
        scheme, signature = wire.read_certificate_verify(body)
        self._verify(self.peer, scheme, signature, "server", self.config.signature_algorithms)
        self.transcript.add(raw)
        self.state = "wait_finished"

    def _server_finished(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        self._check_finished(self.s_hs, body)
        self.transcript.add(raw)
        self.c_ap, self.s_ap = self.schedule.application(
            self.transcript.hash(self.p, self.suite.hash)
        )
        self._set_read(self.s_ap, "application")
        if self.early_accepted:
            eoed = wire.handshake(wire.END_OF_EARLY_DATA, b"")
            self._flight([eoed])
            self.transcript.add(eoed)
        if cfg.compatibility_mode:
            self._send_ccs()
        self._set_write(self.c_hs, "handshake")
        messages = []
        if self.certificate_request is not None:
            context, algs = self.certificate_request
            cred = cfg.credential
            scheme = None
            if cred is not None:
                scheme = next(
                    (s for s in cfg.signature_algorithms if s in algs and _fits(s, cred.key)), None
                )
            chain = list(cred.chain) if scheme is not None else []
            message = wire.Certificate(context, [(c, []) for c in chain]).encode()
            self.transcript.add(message)
            messages.append(message)
            if scheme is not None:
                message = wire.certificate_verify(scheme, self._sign(cred, scheme, "client"))
                self.transcript.add(message)
                messages.append(message)
        finished = wire.handshake(wire.FINISHED, self._finished(self.c_hs))
        self.transcript.add(finished)
        messages.append(finished)
        self._flight(messages)
        self._set_write(self.c_ap, "application")
        self.res_master = self.schedule.resumption_master(
            self.transcript.hash(self.p, self.suite.hash)
        )
        self._complete()

    def _new_session_ticket(self, body: bytes, raw: bytes) -> None:
        nst = wire.read_new_session_ticket(body)
        max_early = 0
        for kind, data in nst.extensions:
            if kind == wire.EARLY_DATA:
                r = wire.Reader(data, "early_data")
                max_early = r.u32()
                r.done()
        if nst.lifetime == 0:
            return  # §4.6.1: discard at once
        psk = self.schedule.ticket_psk(self.res_master, nst.nonce)
        ticket = Ticket(
            nst.ticket,
            psk,
            self.suite.code,
            nst.lifetime,
            nst.age_add,
            self.config.clock(),
            max_early,
            self.alpn,
            self.config.server_name,
        )
        self.events.append(TicketReceived(ticket))


# --- the server -----------------------------------------------------------------------------


class Server(Connection):
    def __init__(self, config: ServerConfig) -> None:
        super().__init__(config, "server")
        self.state = "wait_ch"
        self.ticket_nonce = 0
        self.first: wire.ClientHello | None = None
        self.hrr_cookie: bytes | None = None
        self.hrr_group: int | None = None
        self.client_key: PeerKey | None = None
        self.modes: bytes = b""
        self.requested = False

    def _handlers(self):
        return {
            ("wait_ch", wire.CLIENT_HELLO): self._client_hello,
            ("wait_ch2", wire.CLIENT_HELLO): self._client_hello,
            ("wait_eoed", wire.END_OF_EARLY_DATA): self._end_of_early_data,
            ("wait_client_cert", wire.CERTIFICATE): self._client_certificate,
            ("wait_client_cv", wire.CERTIFICATE_VERIFY): self._client_certificate_verify,
            ("wait_finished", wire.FINISHED): self._client_finished,
        }

    def _client_hello(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        ch = wire.read_client_hello(body)
        second = self.state == "wait_ch2"
        self.first_hello_seen = True
        versions = ch.ext(wire.SUPPORTED_VERSIONS)
        if versions is None:
            raise TlsError("protocol_version", "a ClientHello without supported_versions")
        r = wire.Reader(versions, "supported_versions")
        offered_versions = r.uints(2, 2, 254, "versions")
        r.done()
        if wire.TLS13 not in offered_versions:
            raise TlsError("protocol_version", "a ClientHello without TLS 1.3")
        if ch.compression != b"\x00":
            raise TlsError("illegal_parameter", "legacy_compression_methods other than null")
        kinds = [k for k, _ in ch.extensions]
        if wire.PRE_SHARED_KEY in kinds and kinds[-1] != wire.PRE_SHARED_KEY:
            raise TlsError("illegal_parameter", "pre_shared_key is not the last extension")
        cookie = ch.ext(wire.COOKIE)
        if second:
            first = self.first
            if (ch.random, ch.session_id, ch.cipher_suites) != (
                first.random,
                first.session_id,
                first.cipher_suites,
            ):
                raise TlsError("illegal_parameter", "the second ClientHello is not the first's")
            if ch.ext(wire.EARLY_DATA) is not None:
                raise TlsError("illegal_parameter", "early_data after a HelloRetryRequest")
            echoed = None
            if cookie is not None:
                rc = wire.Reader(cookie, "cookie")
                echoed = rc.opaque(1, (1 << 16) - 1, "cookie")
                rc.done()
            if echoed != self.hrr_cookie:
                raise TlsError("illegal_parameter", "the cookie is not the one sent")
        elif cookie is not None:
            raise TlsError("illegal_parameter", "a cookie no HelloRetryRequest asked for")
        groups_raw, shares_raw = ch.ext(wire.SUPPORTED_GROUPS), ch.ext(wire.KEY_SHARE)
        if (groups_raw is None) != (shares_raw is None):
            raise TlsError("missing_extension", "supported_groups and key_share come together")
        client_groups = (
            _u16s(groups_raw, 2, (1 << 16) - 1, "supported_groups") if groups_raw else []
        )
        shares = wire.key_shares(shares_raw) if shares_raw is not None else []
        for group, _ in shares:
            if group not in client_groups:
                raise TlsError(
                    "illegal_parameter", "a key share for a group not in supported_groups"
                )
        host = None
        sni = ch.ext(wire.SERVER_NAME)
        if sni is not None:
            host = wire.server_name_list(sni)
        modes_raw = ch.ext(wire.PSK_KEY_EXCHANGE_MODES)
        if modes_raw is not None:
            rm = wire.Reader(modes_raw, "psk_key_exchange_modes")
            self.modes = rm.opaque(1, 255, "ke_modes")
            rm.done()
        limit_raw = ch.ext(wire.RECORD_SIZE_LIMIT)
        if limit_raw is not None:
            self.peer_record_limit = min(MAX_PLAINTEXT, wire.record_size_limit(limit_raw) - 1)
        suites = [c for c in cfg.cipher_suites if c in ch.cipher_suites and c in SUITES]
        if second:
            suites = [c for c in suites if c == self.suite.code]
        if not suites:
            raise TlsError("handshake_failure", "no cipher suite in common")
        # a PSK this server issued, its binder verified (§4.2.11)
        chosen = None
        psk_raw = ch.ext(wire.PRE_SHARED_KEY)
        if psk_raw is not None:
            if modes_raw is None:
                raise TlsError("missing_extension", "pre_shared_key without psk_key_exchange_modes")
            chosen = self._choose_psk(wire.offered_psks(psk_raw), raw, suites)
        suite_code = chosen[2] if chosen else suites[0]
        # the group: a share the client sent, or a retry for one it supports
        common = [g for g in cfg.groups if g in client_groups and g in GROUPS]
        if not common:
            raise TlsError("handshake_failure", "no group in common")
        by_group = dict(shares)
        if second:
            target = self.hrr_group
            if [g for g, _ in shares] != [target]:
                raise TlsError(
                    "illegal_parameter", "the second ClientHello's share is not the one asked for"
                )
        elif cfg.retry_for_preferred_group:
            target = common[0]
        else:
            target = next((g for g in common if g in by_group), common[0])
        if target not in by_group:
            self._retry(ch, raw, suite_code, target)
            return
        scheme, cred = None, None
        if chosen is None:
            algs_raw = ch.ext(wire.SIGNATURE_ALGORITHMS)
            if algs_raw is None:
                raise TlsError(
                    "missing_extension", "no signature_algorithms for certificate authentication"
                )
            client_schemes = _u16s(algs_raw, 2, (1 << 16) - 2, "signature_algorithms")
            for s in cfg.signature_algorithms:
                if s in client_schemes:
                    cred = next((c for c in cfg.credentials if _fits(s, c.key)), None)
                    if cred is not None:
                        scheme = s
                        break
            if scheme is None:
                raise TlsError("handshake_failure", "no certificate for the client's schemes")
        alpn = None
        alpn_raw = ch.ext(wire.ALPN)
        if alpn_raw is not None and cfg.alpn:
            names = wire.alpn_list(alpn_raw)
            alpn = next((n for n in cfg.alpn if n in names), None)
            if alpn is None:
                raise TlsError("no_application_protocol", "no application protocol in common")
        early_offered = ch.ext(wire.EARLY_DATA) is not None
        if early_offered:
            wire.empty(ch.ext(wire.EARLY_DATA), "early_data")
        accept = False
        if early_offered and chosen is not None and not second:
            index, issued, _, age_ok = chosen
            accept = (
                index == 0
                and age_ok
                and cfg.max_early_data > 0
                and issued.max_early_data > 0
                and not issued.early_used
                and issued.suite == suite_code
                and issued.alpn == alpn
            )
            if accept:
                issued.early_used = True  # single use: §8.1's anti-replay
        self._respond(
            ch,
            raw,
            suite_code,
            target,
            by_group[target],
            chosen,
            scheme,
            cred,
            alpn,
            host,
            accept,
            early_offered,
        )

    def _choose_psk(self, offered, raw: bytes, suites):
        cfg = self.config
        truncated = raw[: len(raw) - offered.binders_size]
        for index, (identity, obfuscated) in enumerate(offered.identities):
            issued = cfg.ticket_store.get(identity)
            if issued is None:
                continue
            age = cfg.clock() - issued.issued_ms
            if age > issued.lifetime * 1000:
                continue
            want = SUITES[issued.suite].hash
            code = next((c for c in suites if SUITES[c].hash == want), None)
            if code is None:
                continue
            suite = SUITES[issued.suite]
            schedule = KeySchedule(self.p, suite, issued.psk, self._log)
            expected = schedule.finished(
                schedule.binder_key(external=False),
                self.p.digest(suite.hash, self.transcript.data() + truncated),
            )
            binder = offered.binders[index]
            if len(binder) != len(expected) or not _hmac.compare_digest(binder, expected):
                raise TlsError("decrypt_error", "the PSK binder does not verify")
            claimed = (obfuscated - issued.age_add) % (1 << 32)
            return index, issued, code, abs(claimed - age) <= AGE_WINDOW_MS
        return None

    def _retry(self, ch, raw: bytes, suite_code: int, group: int) -> None:
        cfg = self.config
        self.suite = SUITES[suite_code]
        exts = {wire.KEY_SHARE: wire.u16(group), wire.SUPPORTED_VERSIONS: wire.u16(wire.TLS13)}
        if cfg.cookie is not None:
            self.hrr_cookie = cfg.cookie(self.p.digest(self.suite.hash, raw))
            exts[wire.COOKIE] = wire.opaque(self.hrr_cookie, 1, (1 << 16) - 1)
        hrr = wire.ServerHello(
            wire.TLS12,
            wire.HRR_RANDOM,
            ch.session_id,
            suite_code,
            0,
            _ordered(exts, cfg.retry_order),
        ).encode()
        self.transcript.add(raw)
        self.transcript.restart_for_retry(self.p, self.suite.hash)
        self.transcript.add(hrr)
        self._flight([hrr])
        if ch.session_id:
            self._send_ccs()
        self.retried = True
        self.first, self.hrr_group = ch, group
        if ch.ext(wire.EARLY_DATA) is not None:
            self.skip_early = self._early_budget()
        self.state = "wait_ch2"

    def _early_budget(self) -> int:
        return max(self.config.max_early_data, 1 << 14) + 256

    def _respond(
        self,
        ch,
        raw,
        suite_code,
        group,
        peer_share,
        chosen,
        scheme,
        cred,
        alpn,
        host,
        accept,
        early_offered,
    ):
        cfg = self.config
        self.suite, self.group = SUITES[suite_code], group
        self.transcript.add(raw)
        psk = chosen[1].psk if chosen else None
        self.schedule = KeySchedule(self.p, self.suite, psk, self._log)
        c_e = None
        if accept:
            hello_hash = self.transcript.hash(self.p, self.suite.hash)
            c_e = self.schedule.client_early_traffic(hello_hash)
            self.schedule.early_exporter(hello_hash)
        private, public = self._keypair(group)
        server_random = cfg.random(32)
        shared = self._shared(group, private, peer_share)
        exts = {}
        if chosen is not None:
            exts[wire.PRE_SHARED_KEY] = wire.u16(chosen[0])
        exts[wire.KEY_SHARE] = wire.write_key_share_entry(group, public)
        exts[wire.SUPPORTED_VERSIONS] = wire.u16(wire.TLS13)
        hello = wire.ServerHello(
            wire.TLS12,
            server_random,
            ch.session_id,
            suite_code,
            0,
            _ordered(exts, cfg.server_hello_order),
        ).encode()
        self.transcript.add(hello)
        self._flight([hello])
        if ch.session_id and not self.retried:
            self._send_ccs()
        c_hs, s_hs = self.schedule.handshake(shared, self.transcript.hash(self.p, self.suite.hash))
        self._set_write(s_hs, "handshake")
        ee = {}
        if cfg.advertise_groups:
            ee[wire.SUPPORTED_GROUPS] = wire.uints(cfg.advertise_groups, 2, 2, (1 << 16) - 1)
        if ch.ext(wire.RECORD_SIZE_LIMIT) is not None and cfg.record_size_limit is not None:
            ee[wire.RECORD_SIZE_LIMIT] = wire.u16(cfg.record_size_limit)
            self.read_limit = cfg.record_size_limit
        if host is not None and cfg.acknowledge_server_name:
            ee[wire.SERVER_NAME] = b""
        if alpn is not None:
            ee[wire.ALPN] = wire.write_alpn([alpn])
        if accept:
            ee[wire.EARLY_DATA] = b""
        messages = [wire.encrypted_extensions(_ordered(ee, cfg.encrypted_extensions_order))]
        self.transcript.add(messages[-1])
        self.requested = chosen is None and cfg.request_client_certificate
        if chosen is None:
            if self.requested:
                request = wire.CertificateRequest(
                    b"",
                    [
                        (
                            wire.SIGNATURE_ALGORITHMS,
                            wire.uints(cfg.signature_algorithms, 2, 2, (1 << 16) - 2),
                        )
                    ],
                ).encode()
                self.transcript.add(request)
                messages.append(request)
            certificate = wire.Certificate(b"", [(c, []) for c in cred.chain]).encode()
            self.transcript.add(certificate)
            messages.append(certificate)
            verify = wire.certificate_verify(scheme, self._sign(cred, scheme, "server"))
            self.transcript.add(verify)
            messages.append(verify)
        finished = wire.handshake(wire.FINISHED, self._finished(s_hs))
        self.transcript.add(finished)
        messages.append(finished)
        self._flight(messages)
        self.c_ap, self.s_ap = self.schedule.application(
            self.transcript.hash(self.p, self.suite.hash)
        )
        self._set_write(self.s_ap, "application")
        self.c_hs = c_hs
        self.resumed, self.early_accepted = chosen is not None, accept
        self.alpn, self.server_name = alpn, host
        if accept:
            self._set_read(c_e, "early")
            self.state = "wait_eoed"
        else:
            self._set_read(c_hs, "handshake")
            if early_offered:
                self.skip_early = self._early_budget()
            self.state = "wait_client_cert" if self.requested else "wait_finished"

    def _end_of_early_data(self, body: bytes, raw: bytes) -> None:
        wire.empty(body, "EndOfEarlyData")
        self.transcript.add(raw)
        self._set_read(self.c_hs, "handshake")
        self.state = "wait_client_cert" if self.requested else "wait_finished"

    def _client_certificate(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        cert = wire.read_certificate(body)
        if cert.context:
            raise TlsError("illegal_parameter", "a context the CertificateRequest did not carry")
        for _, exts in cert.entries:
            if exts:
                raise TlsError("unsupported_extension", "a certificate extension not requested")
        self.transcript.add(raw)
        if not cert.entries:
            if cfg.require_client_certificate:
                raise TlsError("certificate_required", "the client sent no certificate")
            self.state = "wait_finished"
            return
        if cfg.client_verifier is None:
            raise TlsError("certificate_unknown", "no verifier for client certificates")
        self.client_key = cfg.client_verifier(cert.chain, None)
        self.peer_chain = tuple(cert.chain)
        self.state = "wait_client_cv"

    def _client_certificate_verify(self, body: bytes, raw: bytes) -> None:
        scheme, signature = wire.read_certificate_verify(body)
        self._verify(self.client_key, scheme, signature, "client", self.config.signature_algorithms)
        self.transcript.add(raw)
        self.state = "wait_finished"

    def _client_finished(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        self._check_finished(self.c_hs, body)
        self.transcript.add(raw)
        self._set_read(self.c_ap, "application")
        res = self.schedule.resumption_master(self.transcript.hash(self.p, self.suite.hash))
        if wire.PSK_DHE_KE in self.modes:
            lifetime = min(cfg.ticket_lifetime, MAX_TICKET_LIFETIME)
            for _ in range(cfg.tickets):
                age_add = int.from_bytes(cfg.random(4), "big")
                nonce = wire.u16(self.ticket_nonce)
                self.ticket_nonce += 1
                ticket = cfg.random(cfg.ticket_size)
                exts = (
                    [(wire.EARLY_DATA, wire.u32(cfg.max_early_data))] if cfg.max_early_data else []
                )
                message = wire.NewSessionTicket(lifetime, age_add, nonce, ticket, exts).encode()
                cfg.ticket_store[ticket] = _Issued(
                    self.schedule.ticket_psk(res, nonce),
                    self.suite.code,
                    cfg.clock(),
                    lifetime,
                    age_add,
                    cfg.max_early_data,
                    self.alpn,
                    self.server_name,
                )
                self._flight([message])
        self._complete()
