"""IF-23: TLS 1.3 (RFC 9846) as a sans-I/O engine: the client and server state machines.

RFC 9846 (July 2026) replaces RFC 8446; what goes over the wire is the same protocol, version 0x0304.

A `Connection` owns no socket and no clock of its own. The caller feeds it the octets the peer
sent (`receive`), takes the octets it must send (`data_to_send`), and reads `Event`s; randomness
and time come from the configuration, so a run is reproducible to the octet (RFC 8448's traces
are replayed that way by `tools/tls/interop.py`).

Every refusal is a `TlsError` naming RFC 9846's alert. The connection sends that alert (under
the current write key, if there is one), forgets its secrets, and raises the error to the caller;
any other failure inside the engine is `internal_error`, never a half-open state (L1).

**Research-grade.** This engine is held to RFC 8448's traces, OpenSSL in both roles and its own
refusals, and has been read against RFC 9846 by five independent readers whose findings are
repaired (the development history, 2027-01-01). Every sentence of its sections 4 to 9 and appendices
C to E that has a word of BCP 14 is traced to the line that holds it and to the test that would miss
the line (`docs/security/TLS13_REVIEW_PACKET.md`, written for a reviewer from outside). It has had
no external review, and until it has, a production path uses the hosted provider's TLS (the
roadmap's IF-23 row).

**Implemented:** the full handshake, HelloRetryRequest (with or without a cookie), PSK
resumption with (EC)DHE (``psk_dhe_ke``), 0-RTT data both ways (accepted, or rejected and
skipped), client authentication, the choice of a certificate by what the peer says of names,
signatures, authorities and extensions (§4.5.1.2), middlebox compatibility mode, KeyUpdate (asked
for, and by itself before a key has protected all it may, §5.5), closing one direction at a time,
ALPN, SNI, record_size_limit (RFC 8449), the exporter (§7.5). **Not implemented, refused or never
offered:** ``psk_ke`` without (EC)DHE, external PSKs, post-handshake client authentication, the
FFDHE groups, X448 and Ed448, RSASSA-PKCS1-v1_5 in CertificateVerify (refused, §4.3.3), the CCM suites.
"""

from __future__ import annotations

import dataclasses
import hmac as _hmac
import os
import time
from collections import deque
from collections.abc import Callable

from bcir.crypto.policy import CryptoError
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

#: CertificateVerify's schemes (§4.3.3): the provider's algorithm, the key kind, the key's
#: curve or SPKI, and the PSS salt length (the digest's length, §4.3.3).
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
#: what a certificate may be signed by besides (§4.3.3), and a handshake never is
CERTIFICATE_SCHEMES = {
    wire.RSA_PKCS1_SHA256: "rsa-pkcs1-sha256",
    wire.RSA_PKCS1_SHA384: "rsa-pkcs1-sha384",
    wire.RSA_PKCS1_SHA512: "rsa-pkcs1-sha512",
}
_ALGORITHM = {**{s: row[0] for s, row in SCHEMES.items()}, **CERTIFICATE_SCHEMES}
#: the schemes that name a signature over SHA-1, by the signature algorithm of a certificate
_SHA1_SCHEMES = {
    "1.2.840.113549.1.1.5": wire.RSA_PKCS1_SHA1,
    "1.2.840.10045.4.1": wire.ECDSA_SHA1,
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
    wire.SIGNATURE_ALGORITHMS_CERT,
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
#: §4.7.1: a ticket lives at most seven days, and so, by BCIR's choice, does what the handshake that a
#: certificate authenticated gave, over however many tickets; §8.3's window for a ticket's age on 0-RTT.
MAX_TICKET_LIFETIME = 604800
AGE_WINDOW_MS = 10000
MAX_HANDSHAKE = 1 << 17
#: BCIR's bound on the change_cipher_spec records of middlebox compatibility mode that are dropped
MAX_DUMMY_CCS = 32
#: how many of the tickets that a server gave are taken back when its connection fails: the newest
MAX_TICKETS_KNOWN = 32
#: what the protection adds to a record's content without padding: the content type and the tag (§5.2)
_OVERHEAD = 17
#: §4.7.3: the key updates of one direction
MAX_KEY_UPDATES = (1 << 48) - 1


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
    #: an RSASSA-PSS key's own parameters, if it has any: the digest and the salt length
    pss: tuple[str, int] | None = None


def _read_chain(chain, *, extraneous: bool = False) -> tuple:
    """The certificates of a chain, read by IF-20 (`bcir.pkix.x509`). With `extraneous`, one behind the first that is a
    certificate and not one of RFC 5280's profile, or of a kind that is not read here, is left out: a peer's list may hold
    what no path needs (§4.5.1: "SHOULD be prepared to handle potentially extraneous certificates and arbitrary
    orderings")."""
    from bcir.pkix import x509

    out = []
    for place, der in enumerate(chain):
        try:
            out.append(x509.read_certificate(bytes(der)))
        except x509.PkixError as exc:
            if not (extraneous and place and exc.code in ("profile", "unsupported")):
                raise TlsError("bad_certificate", f"a certificate does not read: {exc}") from None
    return tuple(out)


def _key_of(cert) -> PeerKey:
    """An end-entity certificate's key, if the certificate lets it sign in TLS (§4.5.1.2): X.509v3, with digitalSignature
    where it says what the key is for, and a key that a scheme of this engine takes."""
    if cert.version != 2:
        raise TlsError("unsupported_certificate", "an end-entity certificate other than X.509v3")
    if cert.key_usage is not None and "digitalSignature" not in cert.key_usage:
        raise TlsError(
            "unsupported_certificate", "an end-entity key usage without digitalSignature"
        )
    key = cert.key
    if key is None or key.kind not in ("rsa", "ec", "ed25519"):
        raise TlsError("unsupported_certificate", "a certificate key TLS 1.3 cannot verify with")
    return PeerKey(key.kind, key.key, key.curve, key.name == "rsa-pss", key.pss)


def peer_key(leaf_der: bytes) -> PeerKey:
    """The key by which an end-entity certificate signs in TLS."""
    return _key_of(_read_chain([leaf_der])[0])


def _fits(scheme: int, key: PeerKey) -> bool:
    if scheme not in SCHEMES:
        return False
    name, kind, detail, salt = SCHEMES[scheme]
    if kind != key.kind:
        return False
    if kind == "ec":
        return detail == key.curve
    if kind == "rsa":
        # §4.3.3: an RSASSA-PSS key's own parameters, where it has them, are the signature's
        alike = key.pss is None or key.pss == (name.rpartition("-")[2], salt)
        return alike and (detail == "rsa-pss") == key.rsa_pss
    return True


def _self_signed(cert) -> bool:
    return cert.self_issued and cert.authority_key_id in (None, cert.subject_key_id)


def _signed_by(cert, certificates) -> frozenset[int]:
    """The schemes of §4.3.3 that a certificate's signature may be, as far as `certificates` tell its issuer's key; none
    for a signature that no scheme names."""
    from bcir.pkix import x509

    alg = cert.signature_algorithm
    if alg.oid in _SHA1_SCHEMES:
        return frozenset({_SHA1_SCHEMES[alg.oid]})
    try:
        sig = x509.signature_algorithm(alg)
    except x509.PkixError:
        return frozenset()
    if sig.family == "rsa-pkcs1":
        name = f"rsa-pkcs1-{sig.digest}"
        return frozenset(s for s, known in CERTIFICATE_SCHEMES.items() if known == name)
    kind = {"ecdsa": "ec", "rsa-pss": "rsa"}.get(sig.family, sig.family)
    issuer = next((c.key for c in certificates if c.subject.matches(cert.issuer)), None)
    key = None
    if issuer is not None:
        key = PeerKey(issuer.kind, issuer.key, issuer.curve, issuer.name == "rsa-pss", issuer.pss)
    return frozenset(
        scheme
        for scheme, (name, of, _, salt) in SCHEMES.items()
        if of == kind
        and salt == sig.salt_length
        and (sig.digest is None or name.endswith(f"-{sig.digest}"))
        and (key is None or _fits(scheme, key))
    )


@dataclasses.dataclass
class Credential:
    """A certificate chain (leaf first, DER) and its private key as the provider contract takes
    it. `signer`, when given, makes the signature in the provider's place (RFC 8448's replay). A
    chain whose leaf cannot sign in TLS is refused here (§4.5.1.2)."""

    chain: tuple[bytes, ...]
    private: object
    signer: Callable[[int, bytes], bytes] | None = None

    def __post_init__(self) -> None:
        from bcir.pkix import x509

        self.chain = tuple(bytes(c) for c in self.chain)
        if not self.chain:
            raise TlsError("internal_error", "a credential without a certificate")
        self.certificates = _read_chain(self.chain)
        self.key = _key_of(self.certificates[0])
        #: of each certificate that a peer validates (one signed by itself it does not, §4.5.1.2): the schemes its
        #: signature may be, and whether it is over MD5 or SHA-1
        self.signatures = [
            (
                _signed_by(c, self.certificates),
                x509.deprecated_digest(c.signature_algorithm) is not None,
            )
            for c in self.certificates
            if not _self_signed(c)
        ]

    def schemes(self) -> list[int]:
        return [s for s in SCHEMES if _fits(s, self.key)]

    def names(self, host: str | None) -> bool:
        from bcir.pkix import path

        return host is None or path.names(self.certificates[0], path.peer_name("DNS", host))

    def issued_by(self, authorities) -> bool:
        return not authorities or any(
            c.issuer.matches(name) for c in self.certificates for name in authorities
        )

    def matches(self, filters: dict) -> bool:
        """Whether the leaf has what oid_filters asks for (§4.3.5), see `_filters`."""
        leaf = self.certificates[0]
        return all(
            getattr(leaf, name) is not None and asked <= getattr(leaf, name)
            for name, asked in filters.items()
        )


def _select(credentials, order, offered, accepted, host=None, authorities=(), filters=None):
    """The credential to authenticate with, and the scheme to sign by, as `(credential, scheme)`, or None (§4.5.1.2).

    The scheme is one of `order`, this side's, that the peer offered and the key fits; oid_filters has to be satisfied. Of
    those, the first by: a leaf for the name asked for; a chain signed only by schemes that the peer takes in certificates
    (`accepted`); one issued by an authority it lists; this side's order of the schemes; its order of the credentials. A
    chain with a signature over MD5 or SHA-1 is no choice at all unless the peer says that it takes such, and is the
    choice then only where no other chain can be sent (§4.3.3: "MUST NOT offer a SHA-1 signed certificate unless no valid
    certificate chain can be produced without it")."""
    best = None
    for place, cred in enumerate(credentials):
        scheme = next((s for s in order if s in offered and _fits(s, cred.key)), None)
        if scheme is None or not cred.matches(filters or {}):
            continue
        strange = [weak for schemes, weak in cred.signatures if schemes.isdisjoint(accepted)]
        if any(strange):
            continue
        rank = (
            not cred.names(host),
            any(weak for _, weak in cred.signatures),
            bool(strange),
            not cred.issued_by(authorities),
            order.index(scheme),
            place,
        )
        if best is None or rank < best[0]:
            best = rank, cred, scheme
    return best and best[1:]


def _authorities(data: bytes | None) -> tuple:
    """The names of certificate_authorities (§4.3.4). They only guide a choice: one that does not read is passed over."""
    from bcir.pkix import x509

    out = []
    for der in wire.certificate_authorities(data) if data is not None else ():
        try:
            out.append(x509.distinguished_name(der))
        except x509.PkixError:
            continue
    return tuple(out)


def _filters(data: bytes | None) -> dict[str, frozenset[str]]:
    """What oid_filters asks of a client's certificate (§4.3.5): the key usages and the purposes that it has to have. The
    RFC defines how these two match; any other extension is passed over, as it asks."""
    from bcir.pkix import path, x509

    known = {
        b"\x06\x03\x55\x1d\x0f": ("key_usage", x509.key_usages),
        b"\x06\x03\x55\x1d\x25": ("ext_key_usage", x509.key_purposes),
    }
    out = {}
    for kind, values in wire.oid_filters(data) if data is not None else ():
        if kind in known:
            name, read = known[kind]
            try:
                out[name] = read(values) if values else frozenset()
            except x509.PkixError as exc:
                raise TlsError("illegal_parameter", f"oid_filters: {exc.detail}") from None
    if path.ANY_EKU in out.get("ext_key_usage", ()):
        raise TlsError("illegal_parameter", "oid_filters asks for anyExtendedKeyUsage")
    return out


# --- verifying the peer's chain -------------------------------------------------------------

#: §6.2, by what the path validation says; anything else is bad_certificate
_PATH_ALERTS = {
    "no-path": "unknown_ca",
    "time": "certificate_expired",
    "revoked": "certificate_revoked",
    "revocation-unknown": "certificate_unknown",
    "extended-key-usage": "unsupported_certificate",
    "unsupported": "unsupported_certificate",
}


class PkixVerifier:
    """The peer's chain through IF-20's path validation (`bcir.pkix.path.verify`), to `anchors`,
    for the server or client role, with the server's name or address checked as RFC 9525 asks. A
    server whose name is not told is refused, unless `any_name` says that any will do. `crls`, in
    DER, are asked about each certificate that they cover; with `revocation` "required", each
    certificate has to be covered."""

    def __init__(
        self,
        anchors,
        providers,
        *,
        when=None,
        purpose: str = "server",
        any_name: bool = False,
        crls=(),
        revocation: str = "available",
    ) -> None:
        from bcir.pkix import path

        self.anchors = list(_read_chain(anchors))
        self.providers = list(providers)
        self.when = when
        self.purpose = purpose
        self.revocation = {"crls": tuple(map(path.read_crl, crls)), "revocation": revocation}
        #: whether a connection without a name is refused
        self.needs_name = purpose == "server" and not any_name
        #: what a certificate may be signed by, for signature_algorithms_cert (§4.3.3)
        self.certificate_schemes = tuple(
            s
            for s in (*DEFAULT_SCHEMES, *CERTIFICATE_SCHEMES)
            if any(p.supports(_ALGORITHM[s]) for p in self.providers)
        )

    def __call__(self, chain: list[bytes], server_name: str | None) -> PeerKey:
        import datetime

        from bcir.pkix import path, x509

        if not server_name and self.needs_name:
            raise TlsError("bad_certificate", "no name to hold the server's certificate to")
        certs = _read_chain(chain, extraneous=True)
        when = self.when or datetime.datetime.now(datetime.UTC)
        name = None
        if server_name:
            kind = "IP" if wire.is_address(server_name) else "DNS"
            try:
                name = path.peer_name(kind, server_name)
            except path.PathError as exc:  # the caller's name, and no fault of the peer
                raise TlsError(
                    "internal_error", f"no name to hold a certificate to: {exc.detail}"
                ) from None
        role = path.Role(
            purpose=path.SERVER_AUTH if self.purpose == "server" else path.CLIENT_AUTH,
            peer_name=name,
        )
        result = path.verify(
            certs[0],
            certs[1:],
            self.anchors,
            path.Inputs(when, **self.revocation),
            self.providers,
            role,
        )
        if not result.valid:
            alert = _PATH_ALERTS.get(result.code, "bad_certificate")
            if result.code == "unsupported" and any(
                x509.deprecated_digest(c.signature_algorithm) for c in certs if not _self_signed(c)
            ):
                alert = "bad_certificate"  # §4.5.1.3: a signature over MD5 or SHA-1
            raise TlsError(
                alert, f"the peer's path does not validate: {result.code} {result.detail}"
            )
        return _key_of(certs[0])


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
    """What a client keeps from a NewSessionTicket (§4.7.1) to resume with. It is offered to the server of the same name
    alone, while it lives, and while the verifier still accepts the certificates that server showed (`peer_chain`). To offer
    one ticket on two connections lets who watches connect them, and its early data come twice (§C.4, §8): the engine
    keeps no store of a client's tickets, so to use each once is for the caller."""

    ticket: bytes
    psk: bytes
    suite: int
    lifetime: int
    age_add: int
    received_ms: int
    max_early_data: int
    alpn: bytes | None
    server_name: str | None
    peer_chain: tuple = ()
    #: when a certificate last authenticated the server; None for when the ticket came
    established_ms: int | None = None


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
    #: the client's certificates, if it showed any, and when the handshake was that they stood in
    peer_chain: tuple = ()
    established_ms: int = 0
    early_used: bool = False


@dataclasses.dataclass
class ClientConfig:
    provider: object
    verifier: Callable[[list[bytes], str | None], PeerKey]
    #: the server's name, or its address, which server_name does not carry (RFC 6066 §3)
    server_name: str | None = None
    #: None, here and in the next two: all that the engine and the provider run (§9.3)
    cipher_suites: tuple | None = None
    groups: tuple | None = None
    #: the groups to send a share for; None for the first of `groups`
    key_share_groups: tuple | None = None
    signature_algorithms: tuple | None = None
    #: signature_algorithms_cert (§4.3.3); None for what the verifier says that it checks
    certificate_algorithms: tuple | None = None
    alpn: tuple = ()
    #: RFC 8449: the longest record that this side takes; None for the protocol's own bound, which is said as such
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
    #: offer what the lists above name although the engine or the provider does not run it: for the
    #: replay of a trace, never for a connection (§9.3)
    advertise_unsupported: bool = False
    #: keep every secret in `Connection.secrets`, by RFC 8448's names, to compare with a trace
    trace: bool = False
    random: Callable[[int], bytes] = os.urandom
    clock: Callable[[], int] = _now_ms
    max_handshake: int = MAX_HANDSHAKE


@dataclasses.dataclass
class ServerConfig:
    provider: object
    credentials: tuple = ()
    #: None, here and in the next two: all that the engine and the provider run (§9.3)
    cipher_suites: tuple | None = None
    groups: tuple | None = None
    #: send a HelloRetryRequest for the first of `groups` the client supports, even when the
    #: client sent a share for a later one (RFC 8448 §5's server prefers P-256 this way)
    retry_for_preferred_group: bool = False
    signature_algorithms: tuple | None = None
    #: signature_algorithms_cert (§4.3.3); None for what `client_verifier` says that it checks
    certificate_algorithms: tuple | None = None
    alpn: tuple = ()
    #: RFC 8449: the longest record that this side takes; None for the protocol's own bound, which is said as such
    record_size_limit: int | None = None
    #: the server's supported_groups in EncryptedExtensions (§4.3.7); None for all of its groups
    #: when it prefers another than the client's share is of, and () for none ever
    advertise_groups: tuple | None = None
    acknowledge_server_name: bool = True
    request_client_certificate: bool = False
    #: ask for a client certificate, and go on with none that has not one
    require_client_certificate: bool = False
    client_verifier: Callable[[list[bytes], str | None], PeerKey] | None = None
    cookie: Callable[[bytes], bytes] | None = None
    tickets: int = 1
    ticket_lifetime: int = 7200
    ticket_size: int = 32
    max_early_data: int = 0
    #: the tickets this server issued, shared between its connections (single use for 0-RTT), of
    #: which one at a time may run, and how many it holds before the oldest go
    ticket_store: dict = dataclasses.field(default_factory=dict)
    max_tickets: int = 1 << 16
    server_hello_order: tuple = DEFAULT_SERVER_HELLO_ORDER
    retry_order: tuple = DEFAULT_RETRY_ORDER
    encrypted_extensions_order: tuple = DEFAULT_EE_ORDER
    #: as a client's
    advertise_unsupported: bool = False
    trace: bool = False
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
    #: the certificates that authenticate the peer: on a resumption, those of the first handshake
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
    """The peer's close_notify: no more data comes. This side may still send, and then `close`."""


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
        self.suites: tuple = ()
        self.groups: tuple = ()
        self.schemes: tuple = ()
        self.suite: Suite | None = None
        self.group: int | None = None
        #: with `trace`, every secret by its name
        self.secrets: dict[str, bytes] = {}
        self.error: TlsError | None = None
        self.peer_closed = False  # the peer's close_notify came
        self.sent_close = False  # this side's went
        self.closed = False  # nothing goes either way any more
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
        self.established_ms = 0
        #: the groups that the server says it supports (§4.3.7), for the shares of a next connection: there once the
        #: handshake is complete, and not before ("MUST NOT act upon any information ... prior to")
        self.peer_groups: tuple = ()
        self._groups_told: tuple = ()
        self.peer_record_limit = MAX_PLAINTEXT
        self.read_limit = MAX_PLAINTEXT + 1
        #: octets of rejected 0-RTT data that may still be skipped; None where none can come
        self.skip_early: int | None = None
        self.early_left = 0  # octets of accepted 0-RTT data still allowed to come
        self.updates = 0  # this side's key updates
        self.update_asked = False  # it asked for one, and none has come since
        self.update_owed = False  # the peer asked for one
        self.read_secret = self.write_secret = b""
        self.c_hs = self.s_hs = self.c_ap = b""  # the traffic secrets to come

    # the caller's side ------------------------------------------------------------------------

    def data_to_send(self) -> bytes:
        out = bytes(self.out)
        self.out.clear()
        return out

    def receive(self, data: bytes) -> list:
        """Feed octets from the peer; the events they complete. A refusal queues its alert, closes the connection and is
        raised; what the same octets completed before it is returned by the next call, whatever it is given."""
        if self.closed or self.peer_closed:
            events, self.events = self.events, []
            return events  # §6.1: data after a closure alert is ignored
        self._run(self._receive, data)
        events, self.events = self.events, []
        return events

    def send(self, data: bytes) -> None:
        """Application data, once the handshake is complete (0-RTT data goes with `start`)."""
        self._may_write("application data")
        self._run(self._send_data, bytes(data))

    def close(self) -> None:
        """close_notify (§6.1): this side sends no more. What the peer still sends is read until its own close_notify; a
        caller that does not want it stops reading."""
        if self.closed or self.sent_close:
            return
        if self.state != "start":
            if not self.handshake_done:
                self._rekey_for_alert()
            self._send_alert("close_notify")
        self.sent_close = True
        if self.peer_closed or not self.handshake_done:
            self._end(failed=not self.handshake_done)

    def key_update(self, request_peer: bool = True) -> None:
        """Send a KeyUpdate (§4.7.3) and move this side's write key forward; with `request_peer`, ask the peer for the same,
        unless it has been asked and has not answered yet."""
        self._may_write("a KeyUpdate")
        if self.updates + 1 + (self.update_owed and request_peer) > MAX_KEY_UPDATES:
            raise TlsError("internal_error", "no more key updates on this connection (§4.7.3)")
        self._run(self._ask_update, request_peer)

    def exporter(self, label: bytes, context: bytes, length: int) -> bytes:
        if not self.handshake_done or self.schedule is None:
            raise TlsError("internal_error", "the exporter without a completed handshake")
        return self.schedule.exporter(label, context, length)

    # its end ----------------------------------------------------------------------------------

    def _run(self, action, *args) -> None:
        """What the caller or the peer asked for; a refusal of it closes the connection."""
        try:
            action(*args)
        except TlsError as exc:
            self._fail(exc)
            raise
        except Exception as exc:  # fail closed: any other failure is internal_error (L1)
            err = TlsError("internal_error", f"{type(exc).__name__}: {exc}")
            self._fail(err)
            raise err from exc

    def _may_write(self, what: str) -> None:
        if not self.handshake_done:
            raise TlsError("internal_error", f"{what} before the handshake completes")
        if self.closed or self.sent_close:
            raise TlsError("internal_error", f"{what} after the connection is closed")

    def _fail(self, exc: TlsError) -> None:
        if self.closed:
            return
        # without its traceback: the frames that it was raised in hold keys, which a failed connection forgets (§6)
        self.error = TlsError(exc.alert, exc.detail)
        if self.state == "start":
            self.out.clear()  # nothing has gone out yet, and nothing does
        elif not self.sent_close:  # §6.1: nothing goes after a close_notify
            try:
                self._rekey_for_alert()
                self._send_alert(exc.alert)
            except Exception:  # noqa: BLE001 -- the alert is best effort; the refusal stands
                pass
        self._end(failed=True)

    def _rekey_for_alert(self) -> None:
        """Appendix A.1: a client that refuses what followed the ServerHello "SHOULD first rekey to the handshake keys if
        possible". It is not possible where the server reads early data, which it does until their end."""

    def _spent(self) -> None:
        """What a role keeps for a connection that lives, at its end (§7.1: a secret is erased when nothing more is derived
        from it)."""

    def _end(self, failed: bool) -> None:
        """Nothing goes either way any more: the keys are dropped, and with a failed connection every secret (§6)."""
        self.closed = True
        self.read = self.write = None
        self.read_secret = self.write_secret = b""
        self._spent()
        if failed:
            self.schedule = None
            self.c_hs = self.s_hs = self.c_ap = b""
            self.secrets.clear()
            self._forget()

    def _forget(self) -> None:
        """What a role keeps besides, of a connection that failed."""

    # what this side runs ----------------------------------------------------------------------

    def _resolve(self) -> None:
        cfg = self.config
        suites = {c: (s.aead, f"hkdf-{s.hash}") for c, s in SUITES.items()}
        groups = {g: (_ECDH.get(g, name),) for g, name in GROUPS.items()}
        schemes = {s: (name,) for s, name in _ALGORITHM.items()}
        self.suites = self._listed("cipher_suites", suites, tuple(SUITES))
        self.groups = self._listed("groups", groups, tuple(GROUPS))
        self.schemes = self._listed("signature_algorithms", schemes, DEFAULT_SCHEMES)
        limit = cfg.record_size_limit
        if limit is not None and not 64 <= limit <= MAX_PLAINTEXT + 1:
            raise TlsError(
                "internal_error", "a record_size_limit outside 64 to 2^14 + 1 (RFC 8449)"
            )
        verifier = cfg.verifier if self.role == "client" else cfg.client_verifier
        #: signature_algorithms_cert, or None where signature_algorithms says it all
        self.certificate_schemes = self._certificate_schemes(verifier)

    def _own_limit(self) -> int:
        """record_size_limit as this side says it (RFC 8449 §4): its own, or the protocol's."""
        limit = self.config.record_size_limit
        return MAX_PLAINTEXT + 1 if limit is None else limit

    def _listed(self, what: str, needs: dict, default: tuple) -> tuple:
        """The list `what` of the configuration, or all of `default` that runs. What is offered has to be run (§9.3), and
        each once (§4.3.7)."""

        def runs(code: int) -> bool:
            return code in needs and all(map(self.p.supports, needs[code]))

        named = getattr(self.config, what)
        if named is None:
            named = tuple(filter(runs, default))
        elif not self.config.advertise_unsupported and not all(map(runs, named)):
            raise TlsError("internal_error", f"{what} has what is not run here (§9.3)")
        if not named or len(set(named)) != len(named):
            raise TlsError("internal_error", f"{what} has nothing, or one thing twice")
        return tuple(named)

    def _certificate_schemes(self, verifier) -> tuple | None:
        """signature_algorithms_cert (§4.3.3), or None where signature_algorithms says it all. A list of the configuration
        is held as signature_algorithms is: schemes of a certificate's signature that the verifier takes, each once (§9.3);
        those over SHA-1 go last, whatever their place was ("MUST list them as the lowest priority")."""
        listed = self.config.certificate_algorithms
        taken = getattr(verifier, "certificate_schemes", None)
        if listed is None:
            listed = taken
        elif not self.config.advertise_unsupported:
            known = (
                set(taken)
                if taken is not None
                else {*SCHEMES, *CERTIFICATE_SCHEMES, *_SHA1_SCHEMES.values()}
            )
            if not listed or len(set(listed)) != len(listed) or not set(listed) <= known:
                raise TlsError(
                    "internal_error",
                    "certificate_algorithms has nothing, one thing twice, or what is not verified here (§9.3)",
                )
        if listed:
            listed = sorted(listed, key=lambda scheme: scheme in _SHA1_SCHEMES.values())
        return tuple(listed) if listed and set(listed) != set(self.schemes) else None

    # records ----------------------------------------------------------------------------------

    def _receive(self, data: bytes) -> None:
        self.reader.feed(data)
        while not (self.closed or self.peer_closed):
            record = self.reader.next()
            if record is None:
                break
            self._record(record)

    def _send_alert(self, name: str) -> None:
        body = bytes([1 if name in ("close_notify", "user_canceled") else 2, ALERTS[name]])
        self._emit(ALERT, body)

    def _emit(self, content_type: int, data: bytes, version: int = 0x0303) -> None:
        if self.write is None:
            self.out += Record(content_type, version, data).encode()
        else:
            self.out += self.write.seal(content_type, data)

    def _room(self, records: int) -> None:
        """Before `records` more go out: the write key has to have one left after them (§5.5), for the KeyUpdate that ends
        it or for an alert. If it has not, that KeyUpdate goes out now."""
        if self.write is None or self.write.left > records:
            return
        if self.write_epoch != "application" or self.updates >= MAX_KEY_UPDATES:
            raise TlsError(
                "internal_error", "a key that has protected all the records it may (§5.5)"
            )
        self._step(False)

    def _send_data(self, data: bytes) -> None:
        if self.update_owed and self.updates < MAX_KEY_UPDATES:
            # §4.7.3: before the next application data, one answer however many asked
            self._step(False)
        limit = self.peer_record_limit
        for i in range(0, len(data) or 1, limit):
            self._room(1)
            self._emit(APPLICATION_DATA, data[i : i + limit])

    def _flight(self, messages: list[bytes], version: int = 0x0303) -> None:
        """Handshake messages in as few records as the fragment limit allows (§5.1); the peer's limit is one of protected
        records (RFC 8449 §4)."""
        data = b"".join(messages)
        limit = MAX_PLAINTEXT if self.write is None else self.peer_record_limit
        self._room(-(-len(data) // limit))
        for i in range(0, len(data), limit):
            self._emit(HANDSHAKE, data[i : i + limit], version)

    def _send_ccs(self) -> None:
        """Middlebox compatibility mode's one dummy change_cipher_spec (§E.4)."""
        if not self.ccs_sent:
            self.out += Record(CHANGE_CIPHER_SPEC, 0x0303, b"\x01").encode()
            self.ccs_sent = True

    def _protection(self, secret: bytes) -> Protection:
        key, iv = self.schedule.traffic_keys(secret)
        return Protection(self.p, self.suite, key, iv)

    def _set_read(self, secret: bytes, epoch: str) -> None:
        if self.hs_buffer:
            # §5.1: handshake messages never span a key change
            raise TlsError("unexpected_message", "a handshake message spans a key change")
        self.read = self._protection(secret)
        # 0-RTT data were sent before the client could know this side's record_size_limit
        self.read.limit = MAX_PLAINTEXT + 1 if epoch == "early" else self.read_limit
        self.read_epoch = epoch
        self.read_secret = secret

    def _set_write(self, secret: bytes, epoch: str) -> None:
        self.write = self._protection(secret)
        self.write_epoch = epoch
        self.write_secret = secret

    def _alert_in_the_clear(self, kind: int) -> bool:
        """Whether an alert that came without protection is read although a read key is in use.

        A client that fails on what follows the ServerHello may have no key yet to send its alert under (RFC 9846
        A.1: "in the clear or with the early data keys"). So a server that reads under the client's handshake key,
        and has opened nothing under it, takes an alert in the clear. Nobody else does. A client has its server's
        handshake key once it reads under one, and a client whose early data a server reads has the early key: an
        unprotected record there is as unexpected as any other (§5, §5.2), or whoever is on the path could end
        accepted early data with a close_notify that is reported as the peer's own (§6.1).
        """
        return (
            kind == ALERT
            and self.role == "server"
            and self.read_epoch == "handshake"
            and self.read.sequence == 0
        )

    def _record(self, record: Record) -> None:
        kind = record.content_type
        if kind == CHANGE_CIPHER_SPEC:
            # §5: one octet 0x01, unprotected, at any time between the first ClientHello and the
            # peer's Finished, so also between the fragments of a message: dropped, up to a bound.
            # Anything else is unexpected_message.
            if (
                record.fragment != b"\x01"
                or not self.first_hello_seen
                or self.handshake_done
                or self.ccs_seen >= MAX_DUMMY_CCS
            ):
                raise TlsError("unexpected_message", "a change_cipher_spec record")
            self.ccs_seen += 1
            return
        if self.read is None or self._alert_in_the_clear(kind):
            if kind == APPLICATION_DATA:
                if self.skip_early is not None:
                    self._skip(record)
                    return
                raise TlsError("unexpected_message", "application data before any key")
            if len(record.fragment) > MAX_PLAINTEXT:
                raise TlsError("record_overflow", "a plaintext record past 2^14 octets")
            content = record.fragment
        else:
            if self.skip_early is not None:
                opened = self.read.trial_open(record)
                if opened is None:
                    self._skip(record)
                    return
                self.skip_early = None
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
        """Rejected 0-RTT data (§4.3.10): skipped up to the limit, then refused. Only the data count (§4.7.1), so each
        record less its tag and content type; its padding cannot be told from them."""
        size = max(1, len(record.fragment) - _OVERHEAD)
        if size > self.skip_early:
            raise TlsError("unexpected_message", "more rejected early data than is allowed")
        self.skip_early -= size

    def _alert(self, content: bytes) -> None:
        if not content:
            raise TlsError("unexpected_message", "a record of the type alert without one (§5.4)")
        if len(content) != 2:
            raise TlsError("decode_error", "an alert is two octets")
        name = ALERT_NAMES.get(content[1], f"alert {content[1]}")
        if name == "close_notify":
            self.peer_closed = True
            self.events.append(Closed())
            if self.sent_close:
                self._end(failed=False)
            elif not self.handshake_done:
                # the peer has ended before there was a connection: this side ends too, in words (§6.1), and nothing
                # is left of what it held (§6)
                self.close()
            return
        self.events.append(AlertReceived(name))
        if name != "user_canceled":  # §6: every other one is an error, an unknown one too
            self._end(failed=True)

    def _application(self, data: bytes) -> None:
        if self.role == "server" and self.read_epoch == "early":
            self.early_left -= len(data)
            if self.early_left < 0:
                raise TlsError("unexpected_message", "more early data than the ticket allows")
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

    # key updates (§4.7.3) -----------------------------------------------------------------------

    def _post_handshake(self, kind: int):
        if kind == wire.KEY_UPDATE:
            return self._key_update
        if kind == wire.NEW_SESSION_TICKET and self.role == "client":
            return self._new_session_ticket
        return None

    def _key_update(self, body: bytes, raw: bytes) -> None:
        requested = wire.read_key_update(body)
        self._set_read(self.schedule.next_traffic(self.read_secret), "application")
        self.update_asked = False
        self.update_owed = self.update_owed or requested
        self.events.append(KeyUpdated(requested))

    def _ask_update(self, request_peer: bool) -> None:
        if self.update_owed and request_peer:
            self._step(False)  # what the peer asked for is answered by one that asks nothing
        self._step(request_peer and not self.update_asked)

    def _step(self, request: bool) -> None:
        """A KeyUpdate, under the key that it ends, and the next key."""
        self._emit(HANDSHAKE, wire.key_update(request))
        self.updates += 1
        self._set_write(self.schedule.next_traffic(self.write_secret), "application")
        if request:
            self.update_asked = True
        else:
            self.update_owed = False

    # shared pieces -----------------------------------------------------------------------------

    def _keypair(self, group: int) -> tuple[bytes, bytes]:
        name = _ECDH.get(group, GROUPS.get(group))
        if name is None:
            raise TlsError("internal_error", f"group {group:#06x} is not implemented")
        try:
            return self.p.ephemeral(name, random=self.config.random)
        except CryptoError as exc:
            raise TlsError("internal_error", f"a key share for {name}: {exc.detail}") from None

    def _shared(self, group: int, private: bytes, peer: bytes) -> bytes:
        """§4.3.8.1-2: the peer's share is checked; a bad one is illegal_parameter."""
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

    def _verify(self, key: PeerKey, scheme: int, signature: bytes, side: str) -> None:
        if scheme not in self.schemes or scheme not in SCHEMES:
            raise TlsError("illegal_parameter", f"signature scheme {scheme:#06x} was not offered")
        if not _fits(scheme, key):
            raise TlsError("illegal_parameter", f"scheme {scheme:#06x} does not fit the key")
        content = _CONTEXT[side] + self.transcript.hash(self.p, self.suite.hash)
        name, _, _, salt = SCHEMES[scheme]
        try:
            self.p.verify(name, key.key, content, signature, salt_length=salt)
        except CryptoError as exc:
            if exc.code == "policy":
                # the certificate's key is one that is not taken: as a CA's is told in the path (§4.5.1.2:
                # "an appropriate certificate-related alert (by default, "unsupported_certificate")")
                raise TlsError("unsupported_certificate", f"the key policy: {exc.detail}") from None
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
        # §4.3.7: the server that said them is the one that was meant
        self.peer_groups = self._groups_told
        self.c_hs = self.s_hs = b""  # §7.1: nothing is derived from them any more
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
        if self.config.trace:
            self.secrets[name] = value


def _ordered(exts: dict, order) -> list[tuple[int, bytes]]:
    first = [(k, exts[k]) for k in order if k in exts]
    return first + [(k, v) for k, v in exts.items() if k not in order]


def _u16s(data: bytes, lo: int, hi: int, what: str) -> list[int]:
    r = wire.Reader(data, what)
    out = r.uints(2, lo, hi, what)
    r.done()
    return out


def _schemes(data: bytes, what: str = "signature_algorithms") -> list[int]:
    return _u16s(data, 2, (1 << 16) - 2, what)


def _write_schemes(schemes) -> bytes:
    return wire.uints(schemes, 2, 2, (1 << 16) - 2)


def _expired(now: int, begun: int, seconds: int) -> bool:
    """Whether a life of so many seconds is over."""
    return now - begun >= seconds * 1000


# --- the client -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Asked:
    """What a CertificateRequest (§4.4.2) says of the certificate that it asks for."""

    schemes: list
    accepted: list
    authorities: tuple
    filters: dict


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
        self.certificate_request: _Asked | None = None
        self.peer: PeerKey | None = None
        self.retry_suite: int | None = None
        self.resumption = b""
        self.given: deque[Ticket] = deque(maxlen=MAX_TICKETS_KNOWN)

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

    def _forget(self) -> None:
        self.shares, self.early_data, self.ticket, self.resumption = {}, None, None, b""
        for ticket in self.given:  # §6: those of a failed connection are not to be used
            ticket.lifetime, ticket.psk = 0, b""

    def _spent(self) -> None:
        self.resumption = b""  # no ticket comes any more

    def _rekey_for_alert(self) -> None:
        if not self.c_hs or self.write_epoch not in ("plaintext", "early"):
            return
        # With early data out, the server reads under their key for as long as it takes them: it says that it does in
        # EncryptedExtensions, and that it does not there or by a ServerHello that takes no PSK. Until it has said
        # either, one that took the PSK is taken to read them.
        waits = self.resumed and self.state == "wait_ee"
        if self.write_epoch == "early" and (self.early_accepted or waits):
            return
        self._set_write(self.c_hs, "handshake")

    def start(self, early_data: bytes | None = None) -> None:
        """Send the ClientHello; with `early_data` and a ticket that allows it, 0-RTT data too."""
        if self.state != "start" or self.closed:
            raise TlsError("internal_error", "the handshake has started")
        self._run(self._start, early_data)

    def _start(self, early_data: bytes | None) -> None:
        cfg = self.config
        self._resolve()
        shares = self.groups[:1] if cfg.key_share_groups is None else tuple(cfg.key_share_groups)
        if not set(shares) <= set(self.groups) or len(set(shares)) != len(shares):
            raise TlsError("internal_error", "a key share for a group not offered, or a second one")
        if getattr(cfg.verifier, "needs_name", False) and not cfg.server_name:
            raise TlsError("internal_error", "no name to hold the server's certificate to")
        for group in self.groups:  # §4.3.8: the shares are in the order of supported_groups
            if group in shares:
                self.shares[group] = self._keypair(group)
        self.random = cfg.random(32)
        self.session_id = cfg.random(32) if cfg.compatibility_mode else b""
        if cfg.ticket is not None and self._usable(cfg.ticket):
            self.ticket = cfg.ticket
        ticket = self.ticket
        if early_data is not None:
            # §4.3.10: under the suite and the application protocol of the ticket's connection
            if (
                ticket is None
                or ticket.max_early_data < max(1, len(early_data))
                or (ticket.alpn is not None and ticket.alpn not in cfg.alpn)
            ):
                raise TlsError("internal_error", "no ticket allows this early data")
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

    def _usable(self, ticket: Ticket) -> bool:
        """Whether a ticket may be offered (§4.7.1): its suite is, it lives, and the certificates that authenticated the
        server then do so now, for the name asked for now."""
        cfg = self.config
        if (
            ticket.suite not in self.suites
            or ticket.suite not in SUITES
            or ticket.server_name != cfg.server_name
            or not self._alive(ticket)
            or not ticket.peer_chain
        ):
            return False
        try:
            cfg.verifier(list(ticket.peer_chain), cfg.server_name)
        except TlsError:
            return False
        return True

    def _alive(self, ticket: Ticket) -> bool:
        """§4.3.11.1: a ticket is not used past its lifetime, nor past seven days from the handshake it goes back to."""
        now = self.config.clock()
        begun = ticket.received_ms if ticket.established_ms is None else ticket.established_ms
        return not (
            _expired(now, ticket.received_ms, ticket.lifetime)
            or _expired(now, begun, MAX_TICKET_LIFETIME)
        )

    def _client_hello(self, retry: bool) -> bytes:
        cfg = self.config
        exts: dict[int, bytes] = {}
        if cfg.server_name and not wire.is_address(cfg.server_name):
            exts[wire.SERVER_NAME] = wire.write_server_name(cfg.server_name.removesuffix("."))
        exts[wire.SUPPORTED_GROUPS] = wire.uints(self.groups, 2, 2, (1 << 16) - 1)
        exts[wire.KEY_SHARE] = wire.opaque(
            b"".join(wire.write_key_share_entry(g, pub) for g, (_, pub) in self.shares.items()),
            0,
            (1 << 16) - 1,
        )
        if self.early_data is not None and not retry:
            exts[wire.EARLY_DATA] = b""
        exts[wire.SUPPORTED_VERSIONS] = wire.uints([wire.TLS13], 2, 2, 254)
        exts[wire.SIGNATURE_ALGORITHMS] = _write_schemes(self.schemes)
        accepted = self.certificate_schemes
        if accepted is not None:
            exts[wire.SIGNATURE_ALGORITHMS_CERT] = _write_schemes(accepted)
        if cfg.alpn:
            exts[wire.ALPN] = wire.write_alpn(cfg.alpn)
        if self.cookie is not None:
            exts[wire.COOKIE] = wire.opaque(self.cookie, 1, (1 << 16) - 1)
        exts[wire.PSK_KEY_EXCHANGE_MODES] = wire.opaque(bytes([wire.PSK_DHE_KE]), 1, 255)
        # RFC 8449 §4: said "even if they have no need to limit the size of records", so that a peer can say its own
        exts[wire.RECORD_SIZE_LIMIT] = wire.u16(self._own_limit())
        for code, data in cfg.extra_extensions:
            exts[code] = bytes(data)
        ordered = _ordered(exts, cfg.extension_order)
        room = (1 << 16) - 1 - sum(4 + len(data) for _, data in ordered)
        psk_ext, binders_size = None, 0
        if self.ticket is not None:
            t = self.ticket
            size = SUITES[t.suite].hash_size
            binders_size = 2 + 1 + size
            if 4 + 2 + (2 + len(t.ticket) + 4) + binders_size > room:
                # a ticket that the hello has no room for is not offered: the handshake is a full one
                if self.early_data is not None:
                    raise TlsError("internal_error", "no ticket allows this early data")
                binders_size, self.ticket = 0, None
            else:
                age = (cfg.clock() - t.received_ms + t.age_add) % (1 << 32)
                psk_ext = wire.write_offered_psks([(t.ticket, age)], [bytes(size)])
        if room < 0:
            # what a peer's cookie leaves no room for is the peer's; what the configuration does not, this side's
            alert = "illegal_parameter" if retry and self.cookie is not None else "internal_error"
            raise TlsError(alert, "a ClientHello whose extensions are past 2^16-1 octets")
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
            list(self.suites),
            b"\x00",
            exts,
        ).encode()

    def _binder(self, transcript: bytes) -> bytes:
        """§4.3.11.2: the binder over the transcript up to the binders."""
        suite = SUITES[self.ticket.suite]
        schedule = KeySchedule(self.p, suite, self.ticket.psk, self._log)
        key = schedule.binder_key(external=False)
        return schedule.finished(key, self.p.digest(suite.hash, transcript))

    def _server_hello(self, body: bytes, raw: bytes) -> None:
        # §4.2.4: whatever it says, so before it is read
        if self.retried and body[2:34] == wire.HRR_RANDOM:
            raise TlsError("unexpected_message", "a second HelloRetryRequest")
        sh = wire.read_server_hello(body)
        version = wire.single_u16(sh.ext(wire.SUPPORTED_VERSIONS), "supported_versions")
        if version != wire.TLS13:
            raise TlsError("illegal_parameter", f"version {version:#06x} was not offered")
        if sh.legacy_version != wire.TLS12:
            raise TlsError(
                "protocol_version", f"a ServerHello legacy_version {sh.legacy_version:#06x}"
            )
        if sh.session_id != self.session_id:
            raise TlsError("illegal_parameter", "the legacy_session_id is not echoed")
        if sh.compression != 0:
            raise TlsError("illegal_parameter", "a compression method")
        if sh.cipher_suite not in self.suites or sh.cipher_suite not in SUITES:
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
            self.peer_chain = tuple(self.ticket.peer_chain)
        share = sh.ext(wire.KEY_SHARE)
        if share is None:  # §4.3.11: with a PSK, a value that was not offered (psk_ke); else §9.2
            raise TlsError(
                "illegal_parameter" if self.resumed else "missing_extension",
                "no key_share (only psk_dhe_ke was offered)",
            )
        group, peer = wire.key_share_entry(share)
        if group not in self.shares:
            raise TlsError("illegal_parameter", f"a share for group {group:#06x} not offered")
        shared = self._shared(group, self.shares[group][0], peer)
        self.shares = {}  # §7.1, §C.1: used once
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
        share, cookie = sh.ext(wire.KEY_SHARE), sh.ext(wire.COOKIE)
        if share is None and cookie is None:
            raise TlsError("illegal_parameter", "a HelloRetryRequest that changes nothing")
        group = None
        if share is not None:
            group = wire.single_u16(share, "key_share")
            if group not in self.groups or group in self.shares:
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
        if self.early_data is not None:  # §4.3.10: no early data after a retry
            self.early_data = None
            self.write, self.write_epoch = None, "plaintext"
        if self.ticket is not None and (
            SUITES[self.ticket.suite].hash != self.suite.hash or not self._alive(self.ticket)
        ):
            # §4.3.11.1: nor one that has outlived itself while the server took its time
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
                # RFC 8449 §4: the server knows this side's limit, so its records keep to it, this one too
                self.read_limit = self.read.limit = self._own_limit()
                if self.read.largest > self.read_limit:
                    raise TlsError("record_overflow", f"a record past {self.read_limit} octets")
            elif kind == wire.SUPPORTED_GROUPS:
                self._groups_told = tuple(wire.named_groups(data))
        if self.early_accepted and not (
            self.resumed and (self.suite.code, self.alpn) == (self.ticket.suite, self.ticket.alpn)
        ):
            raise TlsError(
                "illegal_parameter", "early_data without its PSK, suite and protocol (§4.3.10)"
            )
        self.transcript.add(raw)
        self.state = "wait_finished" if self.resumed else "wait_cert_cr"

    def _certificate_request(self, body: bytes, raw: bytes) -> None:
        request = wire.read_certificate_request(body)
        if request.context:
            raise TlsError("illegal_parameter", "a handshake CertificateRequest with a context")
        algs = request.ext(wire.SIGNATURE_ALGORITHMS)
        if algs is None:
            raise TlsError("missing_extension", "a CertificateRequest without signature_algorithms")
        accepted = request.ext(wire.SIGNATURE_ALGORITHMS_CERT)
        self.certificate_request = _Asked(
            _schemes(algs),
            _schemes(algs if accepted is None else accepted, "signature_algorithms_cert"),
            _authorities(request.ext(wire.CERTIFICATE_AUTHORITIES)),
            _filters(request.ext(wire.OID_FILTERS)),
        )
        self.transcript.add(raw)
        self.state = "wait_cert"

    def _certificate(self, body: bytes, raw: bytes) -> None:
        cert = wire.read_certificate(body)
        if cert.context:
            raise TlsError("illegal_parameter", "a server Certificate with a context")
        if not cert.entries:
            raise TlsError("decode_error", "an empty server certificate_list (§4.5.1.3)")
        for kind in {kind for _, exts in cert.entries for kind, _ in exts}:
            if kind not in self.offered:
                raise TlsError("unsupported_extension", f"certificate extension {kind} not offered")
        self.peer = self.config.verifier(cert.chain, self.config.server_name)
        self.peer_chain = tuple(cert.chain)
        self.transcript.add(raw)
        self.state = "wait_cv"

    def _certificate_verify(self, body: bytes, raw: bytes) -> None:
        scheme, signature = wire.read_certificate_verify(body)
        self._verify(self.peer, scheme, signature, "server")
        self.transcript.add(raw)
        self.state = "wait_finished"

    def _server_finished(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        self._check_finished(self.s_hs, body)
        self.transcript.add(raw)
        c_ap, s_ap = self.schedule.application(self.transcript.hash(self.p, self.suite.hash))
        self._set_read(s_ap, "application")
        if self.early_accepted:
            eoed = wire.handshake(wire.END_OF_EARLY_DATA, b"")
            self._flight([eoed])
            self.transcript.add(eoed)
        if cfg.compatibility_mode:
            self._send_ccs()
        self._set_write(self.c_hs, "handshake")
        messages = []
        asked = self.certificate_request
        if asked is not None:
            chosen = _select(
                () if cfg.credential is None else (cfg.credential,),
                self.schemes,
                asked.schemes,
                asked.accepted,
                authorities=asked.authorities,
                filters=asked.filters,
            )
            chain = chosen[0].chain if chosen else ()
            message = wire.Certificate(b"", [(c, []) for c in chain]).encode()
            self.transcript.add(message)
            messages.append(message)
            if chosen:
                cred, scheme = chosen
                message = wire.certificate_verify(scheme, self._sign(cred, scheme, "client"))
                self.transcript.add(message)
                messages.append(message)
        finished = wire.handshake(wire.FINISHED, self._finished(self.c_hs))
        self.transcript.add(finished)
        messages.append(finished)
        self._flight(messages)
        self._set_write(c_ap, "application")
        self.resumption = self.schedule.resumption_secret(
            self.transcript.hash(self.p, self.suite.hash)
        )
        self.established_ms = cfg.clock()
        if self.resumed:
            t = self.ticket
            self.established_ms = t.received_ms if t.established_ms is None else t.established_ms
        self.ticket = self.early_data = None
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
            return  # §4.7.1: discard at once
        ticket = Ticket(
            nst.ticket,
            self.schedule.ticket_psk(self.resumption, nst.nonce),
            self.suite.code,
            nst.lifetime,
            nst.age_add,
            self.config.clock(),
            max_early,
            self.alpn,
            self.config.server_name,
            self.peer_chain,
            self.established_ms,
        )
        self.given.append(ticket)
        self.events.append(TicketReceived(ticket))


# --- the server -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Chosen:
    """The PSK that a server takes: its place among those offered, what was kept of it, the suite, and whether its age is
    what the server's own clock says (§8.3)."""

    index: int
    issued: _Issued
    suite: int
    age_ok: bool


class Server(Connection):
    def __init__(self, config: ServerConfig) -> None:
        super().__init__(config, "server")
        self._resolve()
        self.state = "wait_ch"
        self.ticket_nonce = 0
        self.first: wire.ClientHello | None = None
        self.hrr_cookie: bytes | None = None
        self.hrr_group: int | None = None
        self.client_key: PeerKey | None = None
        self.modes: bytes = b""
        self.requested = False
        self.issued: list[bytes] = []

    def _handlers(self):
        return {
            ("wait_ch", wire.CLIENT_HELLO): self._client_hello,
            ("wait_ch2", wire.CLIENT_HELLO): self._client_hello,
            ("wait_eoed", wire.END_OF_EARLY_DATA): self._end_of_early_data,
            ("wait_client_cert", wire.CERTIFICATE): self._client_certificate,
            ("wait_client_cv", wire.CERTIFICATE_VERIFY): self._client_certificate_verify,
            ("wait_finished", wire.FINISHED): self._client_finished,
        }

    def _forget(self) -> None:
        for ticket in self.issued:  # §6: those of a failed connection are not to be used
            self.config.ticket_store.pop(ticket, None)

    def _client_hello(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        ch = wire.read_client_hello(body)
        second = self.state == "wait_ch2"
        self.skip_early = None  # what the first one announced came before the second
        self.first_hello_seen = True
        r = wire.Reader(ch.ext(wire.SUPPORTED_VERSIONS), "supported_versions")
        offered_versions = r.uints(2, 2, 254, "versions")
        r.done()
        if wire.TLS13 not in offered_versions:
            raise TlsError("protocol_version", "a ClientHello without TLS 1.3")
        if ch.legacy_version != wire.TLS12:
            raise TlsError(
                "protocol_version", f"a ClientHello legacy_version {ch.legacy_version:#06x}"
            )
        if ch.compression != b"\x00":
            raise TlsError("illegal_parameter", "legacy_compression_methods other than null")
        kinds = [k for k, _ in ch.extensions]
        if wire.PRE_SHARED_KEY in kinds and kinds[-1] != wire.PRE_SHARED_KEY:
            raise TlsError("illegal_parameter", "pre_shared_key is not the last extension")
        # §9.2: what has to be there, before anything is answered
        algs_raw = ch.ext(wire.SIGNATURE_ALGORITHMS)
        groups_raw, shares_raw = ch.ext(wire.SUPPORTED_GROUPS), ch.ext(wire.KEY_SHARE)
        if wire.PRE_SHARED_KEY not in kinds and (algs_raw is None or groups_raw is None):
            raise TlsError(
                "missing_extension",
                "without a pre_shared_key, signature_algorithms and supported_groups are needed",
            )
        if (groups_raw is None) != (shares_raw is None):
            raise TlsError("missing_extension", "supported_groups and key_share come together")
        self._hold_retry(ch, second)
        client_groups = wire.named_groups(groups_raw) if groups_raw is not None else []
        shares = wire.key_shares(shares_raw) if shares_raw is not None else []
        first: dict[int, int] = {}
        for place, group in enumerate(client_groups):
            first.setdefault(
                group, place
            )  # one look-up a share: a hello of many groups costs its length
        if any(group not in first for group, _ in shares):
            raise TlsError("illegal_parameter", "a key share for a group not in supported_groups")
        places = [first[group] for group, _ in shares]
        if places != sorted(places):
            raise TlsError("illegal_parameter", "key shares in another order than supported_groups")
        sni = ch.ext(wire.SERVER_NAME)
        host = wire.server_name_list(sni) if sni is not None else None
        modes_raw = ch.ext(wire.PSK_KEY_EXCHANGE_MODES)
        if modes_raw is not None:
            rm = wire.Reader(modes_raw, "psk_key_exchange_modes")
            self.modes = rm.opaque(1, 255, "ke_modes")
            rm.done()
        limit_raw = ch.ext(wire.RECORD_SIZE_LIMIT)
        if limit_raw is not None:
            self.peer_record_limit = min(MAX_PLAINTEXT, wire.record_size_limit(limit_raw) - 1)
        suites = [c for c in self.suites if c in ch.cipher_suites and c in SUITES]
        if second:
            suites = [c for c in suites if c == self.suite.code]
        if not suites:
            raise TlsError("handshake_failure", "no cipher suite in common")
        # a PSK this server issued, its binder verified (§4.3.11), and only by a mode the client lists (§4.3.9)
        chosen = None
        psk_raw = ch.ext(wire.PRE_SHARED_KEY)
        if psk_raw is not None:
            if modes_raw is None:
                raise TlsError("missing_extension", "pre_shared_key without psk_key_exchange_modes")
            offered = wire.offered_psks(psk_raw)
            if wire.PSK_DHE_KE in self.modes:
                chosen = self._choose_psk(offered, raw, suites)
        suite_code = chosen.suite if chosen else suites[0]
        # the group: a share the client sent, or a retry for one it supports
        common = [g for g in self.groups if g in client_groups and g in GROUPS]
        if not common:
            raise TlsError("handshake_failure", "no group in common")
        by_group = dict(shares)
        if second:
            target = self.hrr_group
            if list(by_group) != [target]:
                raise TlsError(
                    "illegal_parameter", "the second ClientHello's share is not the one asked for"
                )
        elif cfg.retry_for_preferred_group:
            target = common[0]
        else:
            target = next((g for g in common if g in by_group), common[0])
        # who this server is, and for which protocol: a client that it cannot answer is not asked to try again
        credential = None
        if chosen is None:
            if algs_raw is None:
                raise TlsError(
                    "missing_extension", "no signature_algorithms for certificate authentication"
                )
            accepted = ch.ext(wire.SIGNATURE_ALGORITHMS_CERT)
            credential = _select(
                cfg.credentials,
                self.schemes,
                _schemes(algs_raw),
                _schemes(algs_raw if accepted is None else accepted, "signature_algorithms_cert"),
                host,
                _authorities(ch.ext(wire.CERTIFICATE_AUTHORITIES)),
            )
            if credential is None:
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
        if target not in by_group:
            self._retry(ch, raw, suite_code, target)
            return
        accept = False
        # A second ClientHello offers none: `_hold_retry` has refused one that does (§4.2.2).
        if early_offered and chosen is not None:
            issued = chosen.issued
            accept = (
                chosen.index == 0
                and chosen.age_ok
                and cfg.max_early_data > 0
                and issued.max_early_data > 0
                and not issued.early_used
                and issued.suite == suite_code
                and issued.alpn == alpn
            )
            if accept:
                issued.early_used = True  # single use: §8.1's anti-replay
                self.early_left = issued.max_early_data
        self._respond(
            ch,
            raw,
            suite_code,
            target,
            by_group[target],
            chosen,
            credential,
            alpn,
            host,
            accept,
            early_offered,
        )

    def _hold_retry(self, ch, second: bool) -> None:
        """A second ClientHello held to the first and to the HelloRetryRequest (§4.2.2, §4.2.4)."""
        cookie = ch.ext(wire.COOKIE)
        if not second:
            if cookie is not None:
                raise TlsError("illegal_parameter", "a cookie no HelloRetryRequest asked for")
            return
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

    def _choose_psk(self, offered, raw: bytes, suites) -> _Chosen | None:
        cfg = self.config
        now = cfg.clock()
        truncated = raw[: len(raw) - offered.binders_size]
        for index, (identity, obfuscated) in enumerate(offered.identities):
            issued = cfg.ticket_store.get(identity)
            if (
                issued is None
                or _expired(now, issued.issued_ms, issued.lifetime)
                or _expired(now, issued.established_ms, MAX_TICKET_LIFETIME)
            ):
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
            if not self._still_known(issued):
                # §4.3.11: one PSK is selected and its binder alone validated. The client's certificates are asked
                # about for that one, behind its binder: a hello of many identities costs one validation
                return None
            claimed = (obfuscated - issued.age_add) % (1 << 32)
            age_ok = abs(claimed - (now - issued.issued_ms)) <= AGE_WINDOW_MS
            return _Chosen(index, issued, code, age_ok)
        return None

    def _still_known(self, issued: _Issued) -> bool:
        """Whether a session authenticates its client as this server asks for it now: one that a client's certificate stood
        in only while the verifier accepts it, and one that none stood in only where none is required."""
        cfg = self.config
        if not issued.peer_chain:
            return not cfg.require_client_certificate
        if cfg.client_verifier is None:
            return False
        try:
            cfg.client_verifier(list(issued.peer_chain), None)
        except TlsError:
            return False
        return True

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
        """How much rejected 0-RTT data is skipped (§4.3.10): what a ticket of this server allows, and one record at least."""
        return max(self.config.max_early_data, 1 << 14)

    def _respond(
        self,
        ch,
        raw,
        suite_code,
        group,
        peer_share,
        chosen,
        credential,
        alpn,
        host,
        accept,
        early_offered,
    ):
        cfg = self.config
        self.suite, self.group = SUITES[suite_code], group
        self.transcript.add(raw)
        psk = chosen.issued.psk if chosen else None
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
            exts[wire.PRE_SHARED_KEY] = wire.u16(chosen.index)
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
        self.c_hs, s_hs = self.schedule.handshake(
            shared, self.transcript.hash(self.p, self.suite.hash)
        )
        self._set_write(s_hs, "handshake")
        ee = {}
        advertised = cfg.advertise_groups
        # §4.3.7: a client without a share for the first of them is told of all
        if advertised is None:
            advertised = self.groups if self.groups[0] != group else ()
        if advertised:
            ee[wire.SUPPORTED_GROUPS] = wire.uints(advertised, 2, 2, (1 << 16) - 1)
        if ch.ext(wire.RECORD_SIZE_LIMIT) is not None:
            # RFC 8449 §4: answered though this side has no limit of its own, so "clients ... know that their limit will be
            # respected"
            ee[wire.RECORD_SIZE_LIMIT] = wire.u16(self._own_limit())
            self.read_limit = self._own_limit()
        if host is not None and cfg.acknowledge_server_name:
            ee[wire.SERVER_NAME] = b""
        if alpn is not None:
            ee[wire.ALPN] = wire.write_alpn([alpn])
        if accept:
            ee[wire.EARLY_DATA] = b""
        messages = [wire.encrypted_extensions(_ordered(ee, cfg.encrypted_extensions_order))]
        self.transcript.add(messages[-1])
        if chosen is None:
            self.requested = cfg.request_client_certificate or cfg.require_client_certificate
            if self.requested:
                request = self._certificate_request()
                self.transcript.add(request)
                messages.append(request)
            cred, scheme = credential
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
        self.c_ap, s_ap = self.schedule.application(self.transcript.hash(self.p, self.suite.hash))
        self._set_write(s_ap, "application")
        self.resumed, self.early_accepted = chosen is not None, accept
        self.alpn, self.server_name = alpn, host
        self.established_ms = cfg.clock()
        if chosen is not None:
            self.peer_chain = tuple(chosen.issued.peer_chain)
            self.established_ms = chosen.issued.established_ms
        if accept:
            self._set_read(c_e, "early")
            self.state = "wait_eoed"
        else:
            self._set_read(self.c_hs, "handshake")
            if early_offered:
                self.skip_early = self._early_budget()
            self.state = "wait_client_cert" if self.requested else "wait_finished"

    def _certificate_request(self) -> bytes:
        exts = [(wire.SIGNATURE_ALGORITHMS, _write_schemes(self.schemes))]
        accepted = self.certificate_schemes
        if accepted is not None:
            exts.append((wire.SIGNATURE_ALGORITHMS_CERT, _write_schemes(accepted)))
        return wire.CertificateRequest(b"", exts).encode()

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
            if exts:  # the CertificateRequest asks for none (§4.5.1)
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
        self._verify(self.client_key, scheme, signature, "client")
        self.transcript.add(raw)
        self.state = "wait_finished"

    def _client_finished(self, body: bytes, raw: bytes) -> None:
        cfg = self.config
        self._check_finished(self.c_hs, body)
        self.transcript.add(raw)
        self._set_read(self.c_ap, "application")
        self.c_ap = b""
        resumption = self.schedule.resumption_secret(self.transcript.hash(self.p, self.suite.hash))
        # §4.7.1: a ticket lives no longer than what is left to the handshake that a certificate stood in
        left = MAX_TICKET_LIFETIME - -(-(cfg.clock() - self.established_ms) // 1000)
        lifetime = min(cfg.ticket_lifetime, left)
        if wire.PSK_DHE_KE in self.modes and lifetime > 0:
            for _ in range(cfg.tickets):
                self._issue(resumption, lifetime)
        self._complete()

    def _issue(self, resumption: bytes, lifetime: int) -> None:
        cfg = self.config
        age_add = int.from_bytes(cfg.random(4), "big")
        nonce = wire.u16(self.ticket_nonce)
        self.ticket_nonce += 1
        ticket = cfg.random(cfg.ticket_size)
        exts = [(wire.EARLY_DATA, wire.u32(cfg.max_early_data))] if cfg.max_early_data else []
        message = wire.NewSessionTicket(lifetime, age_add, nonce, ticket, exts).encode()
        now, store = cfg.clock(), cfg.ticket_store
        # in the order of their issue: what is past its time goes, and at the bound the oldest
        while store:
            oldest = next(iter(store))
            kept = store[oldest]
            if len(store) < cfg.max_tickets and not _expired(now, kept.issued_ms, kept.lifetime):
                break
            del store[oldest]
        store[ticket] = _Issued(
            self.schedule.ticket_psk(resumption, nonce),
            self.suite.code,
            now,
            lifetime,
            age_add,
            cfg.max_early_data,
            self.alpn,
            self.server_name,
            self.peer_chain,
            self.established_ms,
        )
        self.issued.append(ticket)
        self._flight([message])
