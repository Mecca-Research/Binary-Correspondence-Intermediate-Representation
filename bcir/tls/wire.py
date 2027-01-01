"""IF-23: TLS 1.3's wire formats (RFC 9846 §3, §4, §5, §6), read and written.

One reader holds every vector to the bounds RFC 9846's presentation language gives it
(`opaque x<lo..hi>`: the length prefix is as wide as `hi` needs, a length outside the bounds
or past the enclosing structure is `decode_error`), so every message is read through the same
predicate (L14). A structure with octets after its last field is `decode_error` too.

Every refusal is a `TlsError` naming the alert RFC 9846 §6 assigns it; the engine sends that
alert and closes. The alert names and codes are §6.2's.
"""

from __future__ import annotations

import dataclasses
import ipaddress

from bcir.refusals import Refusal, held

#: RFC 9846 §6 (and RFC 8449's record_size_limit, which uses illegal_parameter).
ALERTS = {
    "close_notify": 0,
    "unexpected_message": 10,
    "bad_record_mac": 20,
    "record_overflow": 22,
    "handshake_failure": 40,
    "bad_certificate": 42,
    "unsupported_certificate": 43,
    "certificate_revoked": 44,
    "certificate_expired": 45,
    "certificate_unknown": 46,
    "illegal_parameter": 47,
    "unknown_ca": 48,
    "access_denied": 49,
    "decode_error": 50,
    "decrypt_error": 51,
    "protocol_version": 70,
    "insufficient_security": 71,
    "internal_error": 80,
    "inappropriate_fallback": 86,
    "user_canceled": 90,
    "missing_extension": 109,
    "unsupported_extension": 110,
    "unrecognized_name": 112,
    "bad_certificate_status_response": 113,
    "unknown_psk_identity": 115,
    "certificate_required": 116,
    "general_error": 117,
    "no_application_protocol": 120,
}
ALERT_NAMES = {code: name for name, code in ALERTS.items()}


class TlsError(Refusal):
    """A refusal: `alert` is the RFC 9846 §6 alert it is answered with."""

    def __init__(self, alert: str, detail: str = "") -> None:
        if alert not in ALERTS:
            raise ValueError(f"unknown alert {alert!r}")
        super().__init__(f"{alert}: {detail}" if detail else alert)
        self.alert = alert
        self.detail = held(detail)


# --- the presentation language --------------------------------------------------------------


def _width(hi: int) -> int:
    return 1 if hi < 1 << 8 else 2 if hi < 1 << 16 else 3 if hi < 1 << 24 else 4


class Reader:
    """Octets read front to back; every read is bounded by what is left (decode_error)."""

    def __init__(self, data: bytes, what: str) -> None:
        self.data = bytes(data)
        self.at = 0
        self.what = what

    def left(self) -> int:
        return len(self.data) - self.at

    def take(self, n: int) -> bytes:
        if n > self.left():
            raise TlsError("decode_error", f"{self.what} ends inside a field")
        out = self.data[self.at : self.at + n]
        self.at += n
        return out

    def uint(self, size: int) -> int:
        return int.from_bytes(self.take(size), "big")

    def u8(self) -> int:
        return self.uint(1)

    def u16(self) -> int:
        return self.uint(2)

    def u24(self) -> int:
        return self.uint(3)

    def u32(self) -> int:
        return self.uint(4)

    def opaque(self, lo: int, hi: int, what: str) -> bytes:
        """``opaque what<lo..hi>``."""
        size = self.uint(_width(hi))
        if not lo <= size <= hi:
            raise TlsError("decode_error", f"{what} is {size} octets, outside {lo}..{hi}")
        return self.take(size)

    def vector(self, lo: int, hi: int, what: str) -> Reader:
        return Reader(self.opaque(lo, hi, what), what)

    def uints(self, size: int, lo: int, hi: int, what: str) -> list[int]:
        """A vector of `size`-octet integers, its length a multiple of `size`."""
        raw = self.opaque(lo, hi, what)
        if len(raw) % size:
            raise TlsError("decode_error", f"{what} is not a whole number of entries")
        return [int.from_bytes(raw[i : i + size], "big") for i in range(0, len(raw), size)]

    def done(self) -> None:
        if self.left():
            raise TlsError("decode_error", f"{self.left()} octets after the end of {self.what}")


def opaque(data: bytes, lo: int, hi: int, what: str = "a vector") -> bytes:
    """``opaque<lo..hi>`` written; the bounds hold on what this implementation sends too."""
    data = bytes(data)
    if not lo <= len(data) <= hi:
        raise TlsError("internal_error", f"{what} of {len(data)} octets is outside {lo}..{hi}")
    return len(data).to_bytes(_width(hi), "big") + data


def uints(values, size: int, lo: int, hi: int, what: str = "a vector") -> bytes:
    return opaque(b"".join(v.to_bytes(size, "big") for v in values), lo, hi, what)


def u8(v: int) -> bytes:
    return v.to_bytes(1, "big")


def u16(v: int) -> bytes:
    return v.to_bytes(2, "big")


def u24(v: int) -> bytes:
    return v.to_bytes(3, "big")


def u32(v: int) -> bytes:
    return v.to_bytes(4, "big")


# --- registries -----------------------------------------------------------------------------

TLS13 = 0x0304
TLS12 = 0x0303

# content types (§5.1)
CHANGE_CIPHER_SPEC, ALERT, HANDSHAKE, APPLICATION_DATA = 20, 21, 22, 23
CONTENT_TYPES = {CHANGE_CIPHER_SPEC, ALERT, HANDSHAKE, APPLICATION_DATA}

# handshake types (§4)
CLIENT_HELLO, SERVER_HELLO, NEW_SESSION_TICKET, END_OF_EARLY_DATA = 1, 2, 4, 5
ENCRYPTED_EXTENSIONS, CERTIFICATE, CERTIFICATE_REQUEST = 8, 11, 13
CERTIFICATE_VERIFY, FINISHED, KEY_UPDATE, MESSAGE_HASH = 15, 20, 24, 254
HANDSHAKE_NAMES = {
    CLIENT_HELLO: "ClientHello",
    SERVER_HELLO: "ServerHello",
    NEW_SESSION_TICKET: "NewSessionTicket",
    END_OF_EARLY_DATA: "EndOfEarlyData",
    ENCRYPTED_EXTENSIONS: "EncryptedExtensions",
    CERTIFICATE: "Certificate",
    CERTIFICATE_REQUEST: "CertificateRequest",
    CERTIFICATE_VERIFY: "CertificateVerify",
    FINISHED: "Finished",
    KEY_UPDATE: "KeyUpdate",
}

# extensions (§4.3 and the RFCs its table names)
SERVER_NAME, MAX_FRAGMENT_LENGTH, STATUS_REQUEST, SUPPORTED_GROUPS = 0, 1, 5, 10
SIGNATURE_ALGORITHMS, USE_SRTP, HEARTBEAT, ALPN = 13, 14, 15, 16
SIGNED_CERTIFICATE_TIMESTAMP, CLIENT_CERTIFICATE_TYPE, SERVER_CERTIFICATE_TYPE = 18, 19, 20
PADDING, RECORD_SIZE_LIMIT, PRE_SHARED_KEY, EARLY_DATA = 21, 28, 41, 42
SUPPORTED_VERSIONS, COOKIE, PSK_KEY_EXCHANGE_MODES = 43, 44, 45
CERTIFICATE_AUTHORITIES, OID_FILTERS, POST_HANDSHAKE_AUTH = 47, 48, 49
SIGNATURE_ALGORITHMS_CERT, KEY_SHARE = 50, 51

CH, SH, HRR, EE, CR, CT, NST = "CH", "SH", "HRR", "EE", "CR", "CT", "NST"
#: §4.3's table: the messages each recognized extension may appear in. An extension recognized
#: here in any other message is illegal_parameter. (max_fragment_length and
#: signed_certificate_timestamp are no longer in the table, but still in IANA's registry.)
WHERE = {
    SERVER_NAME: {CH, EE, CR},
    MAX_FRAGMENT_LENGTH: {CH, EE},
    STATUS_REQUEST: {CH, CR, CT},
    SUPPORTED_GROUPS: {CH, EE},
    SIGNATURE_ALGORITHMS: {CH, CR},
    USE_SRTP: {CH, EE},
    HEARTBEAT: {CH, EE},
    ALPN: {CH, EE},
    SIGNED_CERTIFICATE_TIMESTAMP: {CH, CR, CT},
    CLIENT_CERTIFICATE_TYPE: {CH, EE},
    SERVER_CERTIFICATE_TYPE: {CH, EE},
    PADDING: {CH},
    RECORD_SIZE_LIMIT: {CH, EE},
    PRE_SHARED_KEY: {CH, SH},
    EARLY_DATA: {CH, EE, NST},
    SUPPORTED_VERSIONS: {CH, SH, HRR},
    COOKIE: {CH, HRR},
    PSK_KEY_EXCHANGE_MODES: {CH},
    CERTIFICATE_AUTHORITIES: {CH, CR},
    OID_FILTERS: {CR},
    POST_HANDSHAKE_AUTH: {CH},
    SIGNATURE_ALGORITHMS_CERT: {CH, CR},
    KEY_SHARE: {CH, SH, HRR},
}

# named groups (§4.3.7)
SECP256R1, SECP384R1, SECP521R1, X25519, X448 = 0x0017, 0x0018, 0x0019, 0x001D, 0x001E
FFDHE2048, FFDHE3072, FFDHE4096, FFDHE6144, FFDHE8192 = 0x0100, 0x0101, 0x0102, 0x0103, 0x0104

# signature schemes (§4.3.3)
RSA_PKCS1_SHA256, RSA_PKCS1_SHA384, RSA_PKCS1_SHA512 = 0x0401, 0x0501, 0x0601
ECDSA_SECP256R1_SHA256, ECDSA_SECP384R1_SHA384, ECDSA_SECP521R1_SHA512 = 0x0403, 0x0503, 0x0603
RSA_PSS_RSAE_SHA256, RSA_PSS_RSAE_SHA384, RSA_PSS_RSAE_SHA512 = 0x0804, 0x0805, 0x0806
ED25519, ED448 = 0x0807, 0x0808
RSA_PSS_PSS_SHA256, RSA_PSS_PSS_SHA384, RSA_PSS_PSS_SHA512 = 0x0809, 0x080A, 0x080B
RSA_PKCS1_SHA1, ECDSA_SHA1 = 0x0201, 0x0203

# PSK key exchange modes (§4.3.9)
PSK_KE, PSK_DHE_KE = 0, 1

#: §4.2.3: the ServerHello.random of a HelloRetryRequest, and the downgrade sentinels.
HRR_RANDOM = bytes.fromhex("cf21ad74e59a6111be1d8c021e65b891c2a211167abb8c5e079e09e2c8a8339c")
DOWNGRADE_TLS12 = bytes.fromhex("444f574e47524401")
DOWNGRADE_TLS11 = bytes.fromhex("444f574e47524400")


# --- extensions -----------------------------------------------------------------------------


def read_extensions(r: Reader, lo: int, hi: int, message: str) -> list[tuple[int, bytes]]:
    """``Extension extensions<lo..hi>``: each type once (§4.3), each recognized type only in the
    messages §4.3's table allows."""
    block = r.vector(lo, hi, f"the {message} extensions")
    out: list[tuple[int, bytes]] = []
    seen: set[int] = set()
    while block.left():
        kind = block.u16()
        data = block.opaque(0, (1 << 16) - 1, f"extension {kind}")
        if kind in seen:
            raise TlsError("illegal_parameter", f"extension {kind} twice in the {message}")
        seen.add(kind)
        if kind in WHERE and message not in WHERE[kind]:
            raise TlsError("illegal_parameter", f"extension {kind} is not allowed in a {message}")
        out.append((kind, data))
    return out


def write_extensions(exts, lo: int, hi: int) -> bytes:
    return opaque(b"".join(u16(k) + opaque(v, 0, (1 << 16) - 1) for k, v in exts), lo, hi)


def is_address(name: str) -> bool:
    """Whether a name is an IPv4 or IPv6 literal."""
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def host_name_ok(host: str) -> bool:
    """RFC 6066 §3's HostName: a DNS host name in ASCII, without a dot at its end, and no address. The rule is the one
    that a certificate's dNSName is read by."""
    from bcir.pkix.x509 import dns_name_ok

    return dns_name_ok(host, wildcard=False)


def server_name_list(data: bytes) -> str | None:
    """RFC 6066 §3: the host_name of a list with one name of a type at most. A name of a later type is read over, which is what
    its length is there for."""
    r = Reader(data, "server_name")
    names = r.vector(1, (1 << 16) - 1, "ServerNameList")
    r.done()
    host, seen = None, set()
    while names.left():
        kind = names.u8()
        value = names.opaque(0 if kind else 1, (1 << 16) - 1, "ServerName")
        if kind in seen:
            raise TlsError("illegal_parameter", f"two names of type {kind} in server_name")
        seen.add(kind)
        if kind != 0:
            continue
        try:
            host = value.decode("ascii")
        except UnicodeDecodeError:
            raise TlsError("illegal_parameter", "a host name outside ASCII") from None
        if not host_name_ok(host):
            raise TlsError("illegal_parameter", "a host name that is not a DNS host name")
    return host


def write_server_name(host: str) -> bytes:
    if not host_name_ok(host):
        raise TlsError("internal_error", "a host name that is not a DNS host name in ASCII")
    return opaque(u8(0) + opaque(host.encode("ascii"), 1, (1 << 16) - 1), 1, (1 << 16) - 1)


def named_groups(data: bytes) -> list[int]:
    """§4.3.7: ``NamedGroup named_group_list<2..2^16-1>``, each group once."""
    r = Reader(data, "supported_groups")
    groups = r.uints(2, 2, (1 << 16) - 1, "named_group_list")
    r.done()
    if len(set(groups)) != len(groups):
        raise TlsError("illegal_parameter", "a group twice in supported_groups")
    return groups


def key_shares(data: bytes) -> list[tuple[int, bytes]]:
    r = Reader(data, "key_share")
    shares = r.vector(0, (1 << 16) - 1, "client_shares")
    r.done()
    out = []
    while shares.left():
        group = shares.u16()
        out.append((group, shares.opaque(1, (1 << 16) - 1, "key_exchange")))
    if len({g for g, _ in out}) != len(out):
        raise TlsError("illegal_parameter", "two key shares for one group")
    return out


def key_share_entry(data: bytes) -> tuple[int, bytes]:
    r = Reader(data, "key_share")
    group = r.u16()
    key = r.opaque(1, (1 << 16) - 1, "key_exchange")
    r.done()
    return group, key


def write_key_share_entry(group: int, key: bytes) -> bytes:
    return u16(group) + opaque(key, 1, (1 << 16) - 1)


def single_u16(data: bytes, what: str) -> int:
    r = Reader(data, what)
    value = r.u16()
    r.done()
    return value


def empty(data: bytes, what: str) -> None:
    if data:
        raise TlsError("decode_error", f"{what} carries data where it must be empty")


@dataclasses.dataclass
class OfferedPsks:
    identities: list[tuple[bytes, int]]
    binders: list[bytes]
    #: the octets of the binders vector, length prefix included (§4.3.11.2's truncation)
    binders_size: int


def offered_psks(data: bytes) -> OfferedPsks:
    r = Reader(data, "pre_shared_key")
    ids = r.vector(7, (1 << 16) - 1, "identities")
    start = r.at
    binders = r.vector(33, (1 << 16) - 1, "binders")
    size = r.at - start
    r.done()
    identities = []
    while ids.left():
        identity = ids.opaque(1, (1 << 16) - 1, "identity")
        identities.append((identity, ids.u32()))
    out = []
    while binders.left():
        out.append(binders.opaque(32, 255, "PskBinderEntry"))
    if len(out) != len(identities):
        raise TlsError("illegal_parameter", "the PSK binders do not match the identities")
    return OfferedPsks(identities, out, size)


def write_offered_psks(identities, binders) -> bytes:
    ids = b"".join(opaque(i, 1, (1 << 16) - 1) + u32(age) for i, age in identities)
    return opaque(ids, 7, (1 << 16) - 1) + opaque(
        b"".join(opaque(b, 32, 255) for b in binders), 33, (1 << 16) - 1
    )


def alpn_list(data: bytes) -> list[bytes]:
    r = Reader(data, "application_layer_protocol_negotiation")
    names = r.vector(2, (1 << 16) - 1, "ProtocolNameList")
    r.done()
    out = []
    while names.left():
        out.append(names.opaque(1, 255, "ProtocolName"))
    return out


def write_alpn(names) -> bytes:
    return opaque(b"".join(opaque(n, 1, 255) for n in names), 2, (1 << 16) - 1)


def certificate_authorities(data: bytes) -> list[bytes]:
    """§4.3.4: ``DistinguishedName authorities<3..2^16-1>``, each name in DER."""
    r = Reader(data, "certificate_authorities")
    names = r.vector(3, (1 << 16) - 1, "authorities")
    r.done()
    out = []
    while names.left():
        out.append(names.opaque(1, (1 << 16) - 1, "DistinguishedName"))
    return out


def oid_filters(data: bytes) -> list[tuple[bytes, bytes]]:
    """§4.3.5: ``OIDFilter filters<0..2^16-1>``, an extension's OID in DER, each once, and its values."""
    r = Reader(data, "oid_filters")
    filters = r.vector(0, (1 << 16) - 1, "filters")
    r.done()
    out = []
    while filters.left():
        kind = filters.opaque(1, 255, "certificate_extension_oid")
        out.append((kind, filters.opaque(0, (1 << 16) - 1, "certificate_extension_values")))
    if len({kind for kind, _ in out}) != len(out):
        raise TlsError("illegal_parameter", "an extension's OID twice in oid_filters")
    return out


def record_size_limit(data: bytes) -> int:
    value = single_u16(data, "record_size_limit")
    if value < 64:
        raise TlsError("illegal_parameter", f"a record_size_limit of {value} (RFC 8449 §4)")
    return value


# --- handshake messages ---------------------------------------------------------------------


def handshake(kind: int, body: bytes) -> bytes:
    if len(body) >= 1 << 24:
        raise TlsError("internal_error", "a handshake message past 2^24 octets")
    return u8(kind) + u24(len(body)) + body


@dataclasses.dataclass
class ClientHello:
    legacy_version: int
    random: bytes
    session_id: bytes
    cipher_suites: list[int]
    compression: bytes
    extensions: list[tuple[int, bytes]]

    def ext(self, kind: int) -> bytes | None:
        return next((v for k, v in self.extensions if k == kind), None)

    def encode(self) -> bytes:
        body = (
            u16(self.legacy_version)
            + self.random
            + opaque(self.session_id, 0, 32)
            + uints(self.cipher_suites, 2, 2, (1 << 16) - 2)
            + opaque(self.compression, 1, 255)
            + write_extensions(self.extensions, 7, (1 << 16) - 1)
        )
        return handshake(CLIENT_HELLO, body)


def read_client_hello(body: bytes) -> ClientHello:
    r = Reader(body, "the ClientHello")
    version = r.u16()
    random = r.take(32)
    session_id = r.opaque(0, 32, "legacy_session_id")
    suites = r.uints(2, 2, (1 << 16) - 2, "cipher_suites")
    compression = r.opaque(1, 255, "legacy_compression_methods")
    if not r.left():
        # §4.2.2: a ClientHello without extensions is from an earlier TLS
        raise TlsError("protocol_version", "a ClientHello without extensions")
    # §4.2.2, §E.2: the version is decided first. A hello of an earlier version has extensions of any number and kind,
    # so the bounds and the table of a TLS 1.3 hello are applied to one that offers it
    block = Reader(r.opaque(0, (1 << 16) - 1, "the ClientHello extensions"), "extensions")
    r.done()
    raw = []
    while block.left():
        kind = block.u16()
        raw.append((kind, block.opaque(0, (1 << 16) - 1, f"extension {kind}")))
    if all(kind != SUPPORTED_VERSIONS for kind, _ in raw):
        raise TlsError("protocol_version", "a ClientHello without supported_versions")
    exts = read_extensions(
        Reader(write_extensions(raw, 0, (1 << 16) - 1), "x"), 7, (1 << 16) - 1, CH
    )
    return ClientHello(version, random, session_id, suites, compression, exts)


@dataclasses.dataclass
class ServerHello:
    legacy_version: int
    random: bytes
    session_id: bytes
    cipher_suite: int
    compression: int
    extensions: list[tuple[int, bytes]]

    @property
    def retry(self) -> bool:
        return self.random == HRR_RANDOM

    def ext(self, kind: int) -> bytes | None:
        return next((v for k, v in self.extensions if k == kind), None)

    def encode(self) -> bytes:
        body = (
            u16(self.legacy_version)
            + self.random
            + opaque(self.session_id, 0, 32)
            + u16(self.cipher_suite)
            + u8(self.compression)
            + write_extensions(self.extensions, 6, (1 << 16) - 1)
        )
        return handshake(SERVER_HELLO, body)


def _earlier(random: bytes, detail: str) -> TlsError:
    """The refusal of a ServerHello of TLS 1.2 or below: by its version, but by the downgrade sentinel (§4.2.3) where a
    server that runs TLS 1.3 put one into its random."""
    if random[-8:] in (DOWNGRADE_TLS12, DOWNGRADE_TLS11):
        return TlsError("illegal_parameter", "a downgrade sentinel in the ServerHello random")
    return TlsError("protocol_version", detail)


def read_server_hello(body: bytes) -> ServerHello:
    r = Reader(body, "the ServerHello")
    version = r.u16()
    random = r.take(32)
    session_id = r.opaque(0, 32, "legacy_session_id_echo")
    suite = r.u16()
    compression = r.u8()
    if not r.left():
        raise _earlier(random, "a ServerHello without extensions (TLS 1.2 or below)")
    which = HRR if random == HRR_RANDOM else SH
    # a ServerHello from an earlier version may carry extensions this table does not allow in a
    # TLS 1.3 ServerHello; the version is decided before the table is applied
    block = Reader(r.opaque(0, (1 << 16) - 1, "the ServerHello extensions"), "extensions")
    r.done()
    raw = []
    while block.left():
        kind = block.u16()
        raw.append((kind, block.opaque(0, (1 << 16) - 1, f"extension {kind}")))
    versions = [v for k, v in raw if k == SUPPORTED_VERSIONS]
    if not versions:
        raise _earlier(random, "a ServerHello without supported_versions")
    exts = read_extensions(
        Reader(write_extensions(raw, 0, (1 << 16) - 1), "x"), 6, (1 << 16) - 1, which
    )
    return ServerHello(version, random, session_id, suite, compression, exts)


def read_encrypted_extensions(body: bytes) -> list[tuple[int, bytes]]:
    r = Reader(body, "the EncryptedExtensions")
    exts = read_extensions(r, 0, (1 << 16) - 1, EE)
    r.done()
    return exts


def encrypted_extensions(exts) -> bytes:
    return handshake(ENCRYPTED_EXTENSIONS, write_extensions(exts, 0, (1 << 16) - 1))


@dataclasses.dataclass
class CertificateRequest:
    context: bytes
    extensions: list[tuple[int, bytes]]

    def ext(self, kind: int) -> bytes | None:
        return next((v for k, v in self.extensions if k == kind), None)

    def encode(self) -> bytes:
        body = opaque(self.context, 0, 255) + write_extensions(self.extensions, 0, (1 << 16) - 1)
        return handshake(CERTIFICATE_REQUEST, body)


def read_certificate_request(body: bytes) -> CertificateRequest:
    r = Reader(body, "the CertificateRequest")
    context = r.opaque(0, 255, "certificate_request_context")
    exts = read_extensions(r, 0, (1 << 16) - 1, CR)
    r.done()
    return CertificateRequest(context, exts)


@dataclasses.dataclass
class Certificate:
    context: bytes
    entries: list[tuple[bytes, list[tuple[int, bytes]]]]

    @property
    def chain(self) -> list[bytes]:
        return [cert for cert, _ in self.entries]

    def encode(self) -> bytes:
        entries = b"".join(
            opaque(cert, 1, (1 << 24) - 1) + write_extensions(exts, 0, (1 << 16) - 1)
            for cert, exts in self.entries
        )
        body = opaque(self.context, 0, 255) + opaque(entries, 0, (1 << 24) - 1)
        return handshake(CERTIFICATE, body)


def read_certificate(body: bytes) -> Certificate:
    r = Reader(body, "the Certificate")
    context = r.opaque(0, 255, "certificate_request_context")
    entries = r.vector(0, (1 << 24) - 1, "certificate_list")
    r.done()
    out = []
    while entries.left():
        cert = entries.opaque(1, (1 << 24) - 1, "cert_data")
        exts = read_extensions(entries, 0, (1 << 16) - 1, CT)
        out.append((cert, exts))
    return Certificate(context, out)


def certificate_verify(scheme: int, signature: bytes) -> bytes:
    return handshake(CERTIFICATE_VERIFY, u16(scheme) + opaque(signature, 0, (1 << 16) - 1))


def read_certificate_verify(body: bytes) -> tuple[int, bytes]:
    r = Reader(body, "the CertificateVerify")
    scheme = r.u16()
    signature = r.opaque(0, (1 << 16) - 1, "signature")
    r.done()
    return scheme, signature


@dataclasses.dataclass
class NewSessionTicket:
    lifetime: int
    age_add: int
    nonce: bytes
    ticket: bytes
    extensions: list[tuple[int, bytes]]

    def ext(self, kind: int) -> bytes | None:
        return next((v for k, v in self.extensions if k == kind), None)

    def encode(self) -> bytes:
        body = (
            u32(self.lifetime)
            + u32(self.age_add)
            + opaque(self.nonce, 0, 255)
            + opaque(self.ticket, 1, (1 << 16) - 1)
            + write_extensions(self.extensions, 0, (1 << 16) - 1)
        )
        return handshake(NEW_SESSION_TICKET, body)


def read_new_session_ticket(body: bytes) -> NewSessionTicket:
    r = Reader(body, "the NewSessionTicket")
    lifetime = r.u32()
    age_add = r.u32()
    nonce = r.opaque(0, 255, "ticket_nonce")
    ticket = r.opaque(1, (1 << 16) - 1, "ticket")
    exts = read_extensions(r, 0, (1 << 16) - 1, NST)
    r.done()
    if lifetime > 604800:
        raise TlsError("illegal_parameter", "a ticket lifetime past seven days (§4.7.1)")
    return NewSessionTicket(lifetime, age_add, nonce, ticket, exts)


def read_key_update(body: bytes) -> bool:
    r = Reader(body, "the KeyUpdate")
    request = r.u8()
    r.done()
    if request not in (0, 1):
        raise TlsError("illegal_parameter", f"a KeyUpdateRequest of {request}")
    return request == 1


def key_update(request: bool) -> bytes:
    return handshake(KEY_UPDATE, u8(1 if request else 0))
