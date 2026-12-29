"""IF-23's gate: TLS 1.3 against RFC 8448's traces, OpenSSL in both roles, and its refusals.

    python3 tools/tls/interop.py --fetch DIR
    python3 tools/tls/interop.py --run DIR [--require-openssl] [--json-out FILE]

**RFC 8448** (fetched by pin from rfc-editor.org and held to its SHA-256, read as data, never
vendored) prints five TLS 1.3 handshakes with every random value, private key, secret and record.
Each is replayed **in both roles**: this implementation's client is given the trace's randomness
and fed the trace's server records, and every record it sends must be the trace's, octet for
octet; then the same for the server. Every secret the trace derives must be one the engine
derived. The signatures in §6 and the RSA-PSS ones elsewhere are randomized, so the replay signs
through a signer that first verifies the trace's signature over the content the engine computed,
then sends it: a replay passes only if the engine signs what the RFC's implementation signed.

The traces use the RFC's own 1024-bit RSA key, which IF-19's production policy refuses; the
replay runs under `TRACE_POLICY`, which differs from the default only in the RSA floor. The
RFC's ClientHellos carry NSS's padding and its extension order, which the client reproduces
through its configuration (`NSS_ORDER`, `nss_padding`), and name suites, groups and schemes that no
engine here runs, which only a replay may offer (`advertise_unsupported`).

**OpenSSL** (`openssl s_server` and `s_client` over loopback): every suite with every key kind
(ECDSA P-256 and P-384, RSA, Ed25519), a key for RSASSA-PSS alone with its parameters, a
HelloRetryRequest, a P-384 share, resumption and 0-RTT in both roles, client authentication in both
roles (and a missing certificate refused), KeyUpdate in both roles, and a TLS 1.2-only peer refused
in both roles.

**Refusals**: records and messages made from the traces, each refused with the alert RFC 9846
names: a ServerHello of TLS 1.2 with and without the downgrade sentinel, a version not offered,
a suite or group not offered, a second HelloRetryRequest, a record past the limit, an unknown
content type, a flipped bit in a protected record, a Finished and a CertificateVerify that do
not verify, a ClientHello without supported_versions, an extension twice, pre_shared_key not
last, a PSK binder that does not verify, a zero-length handshake fragment, a malformed
change_cipher_spec and alert, and application data before any key.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.crypto.policy import KeyPolicy  # noqa: E402
from bcir.crypto.provider import RsaPrivateKey  # noqa: E402
from bcir.tls import engine, wire  # noqa: E402
from bcir.tls.record import Protection, RecordReader  # noqa: E402
from bcir.tls.wire import TlsError  # noqa: E402

RFC8448 = (
    "https://www.rfc-editor.org/rfc/rfc8448.txt",
    159343,
    "6564d1376d1ec744fc7a9993da15ebc1b9be361908b166091f47ef605c537fba",
)
#: IF-19's production policy with the RSA floor at the traces' 1024 bits; nothing else differs.
TRACE_POLICY = KeyPolicy(rsa_min_bits=1024)
SECTIONS = (3, 4, 5, 6, 7)
FLOORS = {
    "trace-roles": 10,
    "trace-records": 41,
    "trace-secrets": 124,
    "refused": 29,
    "openssl-client": 20,
    "openssl-server": 20,
}
TIMEOUT = 30

#: NSS's extension order in RFC 8448's ClientHellos (renegotiation_info and session_ticket are
#: TLS 1.2 extensions it still sends; the engine writes them as given)
NSS_ORDER = (
    wire.SERVER_NAME,
    0xFF01,
    wire.SUPPORTED_GROUPS,
    0x23,
    wire.KEY_SHARE,
    wire.EARLY_DATA,
    wire.SUPPORTED_VERSIONS,
    wire.SIGNATURE_ALGORITHMS,
    wire.COOKIE,
    wire.PSK_KEY_EXCHANGE_MODES,
    wire.RECORD_SIZE_LIMIT,
    wire.PADDING,
    wire.PRE_SHARED_KEY,
)


def nss_padding(length: int) -> int | None:
    """RFC 7685 as NSS applies it in the traces: a ClientHello of 256 to 511 octets is padded to
    512 (the F5 workaround)."""
    return 508 - length if 256 <= length < 512 else None


# --- the RFC ---------------------------------------------------------------------------------


def fetch(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    url, size, digest = RFC8448
    target = os.path.join(d, "rfc8448.txt")
    if os.path.isfile(target):
        with open(target, "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() == digest:
                print(f"rfc8448: {digest} (already fetched)")
                return 0
    try:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - pinned https
            data = response.read(size + 1)
    except OSError as exc:
        print(f"FAIL: {url}: {exc}", file=sys.stderr)
        return 1
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        print(f"FAIL: rfc8448 is not the pinned {digest}", file=sys.stderr)
        return 1
    with open(target, "wb") as fh:
        fh.write(data)
    print(f"rfc8448: {size} octets, {digest}")
    return 0


def _hex(text: str) -> bytes:
    return b"" if text.strip() == "(empty)" else bytes.fromhex(re.sub(r"\s", "", text))


def parse(text: str) -> list[dict]:
    """The trace's steps: ``{section, actor, action, fields: [(label, octets)]}``, with the page
    breaks taken out and the hex values joined across lines; §8 onward is not a trace."""
    lines = [
        line
        for line in text.splitlines()
        if not re.match(r"^(Thomson|RFC 8448)\s", line) and "\f" not in line
    ]
    steps: list[dict] = []
    section, step, value = 0, None, None
    for line in lines:
        m = re.match(r"^(\d+)\.  \S", line)
        if m:
            section, step, value = int(m.group(1)), None, None
            if section >= 8:
                break
            continue
        m = re.match(r"^   \{(client|server)\}  (.*?):?$", line)
        if m:
            step = {"section": section, "actor": m.group(1), "action": m.group(2), "fields": []}
            steps.append(step)
            value = None
            continue
        if step is None:
            continue
        m = re.match(r"^      ([^ ].*?) \((\d+) octets\):\s*(.*)$", line)
        if m:
            value = [m.group(1), int(m.group(2)), m.group(3)]
            step["fields"].append(value)
            continue
        m = re.match(r"^         (\S.*)$", line)
        if m and value is not None:
            value[2] += " " + m.group(1)
    for step in steps:
        fields = []
        for label, size, raw in step["fields"]:
            octets = _hex(raw)
            if len(octets) != size:
                raise ValueError(
                    f"§{step['section']} {step['action']}: {label} is not {size} octets"
                )
            fields.append((label, octets))
        step["fields"] = fields
    return steps


def rsa_key(text: str) -> RsaPrivateKey:
    """§2's RSA key."""
    start = text.index("\n2.  Private Keys\n")
    section = text[start : text.index("\n3.  Simple 1-RTT Handshake\n")]
    section = re.sub(r"\n[^\n]*(Thomson|RFC 8448)[^\n]*\n", "\n", section)

    def num(label: str) -> int:
        at = section.index(label + ":") + len(label) + 1
        m = re.match(r"\s+((?:[0-9a-f]{2}\s+)+)", section[at:])
        return int(re.sub(r"\s", "", m.group(1)), 16)

    return RsaPrivateKey(
        num("modulus (public)"),
        num("public exponent"),
        num("private exponent"),
        num("prime1"),
        num("prime2"),
    )


class Script:
    """Randomness that is the trace's, in the order the engine asks for it."""

    def __init__(self, values) -> None:
        self.values = [bytes(v) for v in values]

    def __call__(self, n: int) -> bytes:
        if not self.values:
            raise AssertionError("the engine asked for more randomness than the trace has")
        value = self.values.pop(0)
        if len(value) != n:
            raise AssertionError(
                f"the engine asked for {n} octets where the trace has {len(value)}"
            )
        return value


class Trace:
    def __init__(self, text: str, provider) -> None:
        self.steps = parse(text)
        self.rsa = rsa_key(text)
        self.p = provider

    def find(self, section: int, actor: str, action: str) -> list[dict]:
        return [
            s
            for s in self.steps
            if s["section"] == section and s["actor"] == actor and s["action"].startswith(action)
        ]

    @staticmethod
    def field(step: dict, label: str) -> bytes:
        for name, value in step["fields"]:
            if name == label:
                return value
        raise KeyError(label)

    def message(self, section: int, actor: str, name: str) -> list[bytes]:
        article = "an" if name[0] in "AEIOU" else "a"
        want = f"construct {article} {name} handshake message"
        return [self.field(s, name) for s in self.find(section, actor, want)]

    def records(self, section: int) -> list[tuple[str, str, bytes, bytes]]:
        return [
            (s["actor"], s["action"], self.field(s, "payload"), self.field(s, "complete record"))
            for s in self.steps
            if s["section"] == section and s["action"].startswith("send")
        ]

    def hellos(self, section: int) -> list[bytes]:
        return [r[2] for r in self.records(section) if r[0] == "client" and r[2][:1] == b"\x01"]

    def privates(self, section: int, actor: str) -> list[bytes]:
        return [
            self.field(s, "private key") for s in self.find(section, actor, "create an ephemeral")
        ]

    def secrets(self, section: int) -> list[tuple[str, bytes]]:
        """Every secret the trace extracts or derives, with what it is called."""
        out = []
        for s in self.steps:
            if s["section"] != section:
                continue
            for label in ("secret", "expanded"):
                if s["action"].startswith(("extract secret", "derive secret")):
                    try:
                        out.append((s["action"], self.field(s, label)))
                    except KeyError:
                        pass
        return out

    def signer(self, chain, recorded: bytes):
        key = engine.peer_key(chain[0])

        def sign(scheme: int, content: bytes) -> bytes:
            name, _, _, salt = engine.SCHEMES[scheme]
            self.p.verify(name, key.key, content, recorded, salt_length=salt)
            return recorded

        return sign

    # configurations ---------------------------------------------------------------------------

    def client_config(self, section: int, *, ticket=None, clock=0, credential=None):
        ch = wire.read_client_hello(self.hellos(section)[0][4:])
        privates = self.privates(section, "client")
        values = [privates[0], ch.random] + ([ch.session_id] if ch.session_id else [])
        values += privates[1:]
        # a resumption has no Certificate: the server's are those of the handshake that gave the ticket
        cert = self.message(3 if section == 4 else section, "server", "Certificate")
        chain = wire.read_certificate(cert[0][4:]).chain
        extras = [(0xFF01, ch.ext(0xFF01))]
        if ch.ext(0x23) is not None:
            extras.append((0x23, ch.ext(0x23)))
        return engine.ClientConfig(
            self.p,
            engine.PinnedVerifier(chain),
            server_name=wire.server_name_list(ch.ext(wire.SERVER_NAME)),
            cipher_suites=tuple(ch.cipher_suites),
            groups=tuple(_u16s(ch.ext(wire.SUPPORTED_GROUPS))),
            key_share_groups=tuple(g for g, _ in wire.key_shares(ch.ext(wire.KEY_SHARE))),
            signature_algorithms=tuple(_u16s(ch.ext(wire.SIGNATURE_ALGORITHMS))),
            record_size_limit=wire.record_size_limit(ch.ext(wire.RECORD_SIZE_LIMIT)),
            compatibility_mode=bool(ch.session_id),
            credential=credential,
            ticket=ticket,
            extension_order=NSS_ORDER,
            extra_extensions=tuple(extras),
            padding=nss_padding,
            advertise_unsupported=True,
            trace=True,
            random=Script(values),
            clock=lambda: clock,
        )

    def server_config(self, section: int, store: dict, *, clock=0, private=None, **overrides):
        hellos = [
            wire.read_server_hello(m[4:]) for m in self.message(section, "server", "ServerHello")
        ]
        sh = next(h for h in hellos if not h.retry)
        values = self.privates(section, "server") + [sh.random]
        tickets = [
            wire.read_new_session_ticket(m[4:])
            for m in self.message(section, "server", "NewSessionTicket")
        ]
        for t in tickets:
            values += [t.age_add.to_bytes(4, "big"), t.ticket]
        creds = ()
        cert = self.message(section, "server", "Certificate")
        if cert:
            chain = wire.read_certificate(cert[0][4:]).chain
            _, sig = wire.read_certificate_verify(
                self.message(section, "server", "CertificateVerify")[0][4:]
            )
            key = private if private is not None else self.rsa
            creds = (engine.Credential(chain, key, signer=self.signer(chain, sig)),)
        ee = dict(
            wire.read_encrypted_extensions(
                self.message(section, "server", "EncryptedExtensions")[0][4:]
            )
        )
        args = dict(
            credentials=creds,
            advertise_groups=tuple(_u16s(ee[wire.SUPPORTED_GROUPS]))
            if wire.SUPPORTED_GROUPS in ee
            else (),
            record_size_limit=wire.record_size_limit(ee[wire.RECORD_SIZE_LIMIT]),
            tickets=len(tickets),
            ticket_store=store,
            advertise_unsupported=True,
            trace=True,
            random=Script(values),
            clock=lambda: clock,
        )
        if tickets:
            early = tickets[0].ext(wire.EARLY_DATA)
            args.update(
                ticket_lifetime=tickets[0].lifetime,
                ticket_size=len(tickets[0].ticket),
                max_early_data=int.from_bytes(early, "big") if early else 0,
            )
        args.update(overrides)
        return engine.ServerConfig(self.p, **args)

    # the replay --------------------------------------------------------------------------------

    def replay(self, section: int, role: str, conn, start=None) -> tuple[int, list, str | None]:
        """Feed the other role's records in the trace's order; every record `role` sends must
        be the trace's. Returns (records matched, events, the first mismatch or None)."""
        pending = bytearray()
        matched, events = 0, []
        if start is not None:
            start()
        for actor, action, payload, record in self.records(section):
            if actor == role:
                if "application_data" in action and conn.handshake_done:
                    conn.send(payload)
                if "alert" in action:
                    if payload != b"\x01\x00":
                        return matched, events, f"{action}: an alert other than close_notify"
                    conn.close()
                pending += conn.data_to_send()
                got = bytes(pending[: len(record)])
                if got != record:
                    return (
                        matched,
                        events,
                        (
                            f"{action} #{matched + 1}: sent {got[:16].hex()}..., the trace "
                            f"{record[:16].hex()}..."
                        ),
                    )
                del pending[: len(record)]
                matched += 1
            else:
                events += conn.receive(record)
        pending += conn.data_to_send()
        if pending:
            return matched, events, f"{len(pending)} octets sent past the trace's last record"
        return matched, events, None


def _u16s(data: bytes) -> list[int]:
    r = wire.Reader(data, "a list")
    out = r.uints(2, 2, (1 << 16) - 1, "a list")
    r.done()
    return out


def _read(d: str) -> str:
    with open(os.path.join(d, "rfc8448.txt"), "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != RFC8448[2]:
        raise ValueError(f"rfc8448.txt is not the pinned {RFC8448[2]}")
    return data.decode("ascii")


class Gate:
    def __init__(self, d: str, tmp: str, openssl: str | None) -> None:
        from bcir.hosted.crypto.openssl import OpenSSL

        self.tmp, self.openssl = tmp, openssl
        self.trace = Trace(_read(d), OpenSSL(policy=TRACE_POLICY))
        self.p = OpenSSL()  # the production policy, for everything but the traces
        self.findings: list[str] = []
        self.skipped: list[str] = []
        self.counts = dict.fromkeys(FLOORS, 0)

    def refuse(self, what: str, alert: str, action) -> None:
        try:
            action()
        except TlsError as exc:
            if exc.alert == alert:
                self.counts["refused"] += 1
            else:
                self.findings.append(f"refusal {what}: {exc.alert} ({exc.detail}), not {alert}")
            return
        self.findings.append(f"refusal {what}: accepted, not refused with {alert}")


# --- RFC 8448 ---------------------------------------------------------------------------------


def _replays(g: Gate) -> None:
    t = g.trace
    early = {}
    for role in ("client", "server"):
        store: dict = {}
        ticket = None
        for section in SECTIONS:
            start = None
            if role == "client":
                kw = {}
                if section == 4:
                    psk = wire.offered_psks(
                        wire.read_client_hello(t.hellos(4)[0][4:]).ext(wire.PRE_SHARED_KEY)
                    )
                    age = (psk.identities[0][1] - ticket.age_add) % (1 << 32)
                    kw.update(ticket=ticket, clock=age)
                    early["age"] = age
                if section == 6:
                    chain = wire.read_certificate(
                        t.message(6, "client", "Certificate")[0][4:]
                    ).chain
                    _, sig = wire.read_certificate_verify(
                        t.message(6, "client", "CertificateVerify")[0][4:]
                    )
                    kw["credential"] = engine.Credential(chain, None, signer=t.signer(chain, sig))
                conn = engine.Client(t.client_config(section, **kw))
                if section == 4:
                    data = t.field(
                        t.find(4, "client", "send application_data record")[0], "payload"
                    )
                    start = lambda c=conn, data=data: c.start(early_data=data)  # noqa: E731
                else:
                    start = conn.start
            else:
                kw = {}
                if section == 4:
                    kw.update(clock=early["age"], max_early_data=early["max"])
                if section == 5:
                    hrr = wire.read_server_hello(t.message(5, "server", "ServerHello")[0][4:])
                    r = wire.Reader(hrr.ext(wire.COOKIE), "cookie")
                    cookie = r.opaque(1, (1 << 16) - 1, "cookie")
                    kw.update(
                        groups=(wire.SECP256R1, wire.X25519, wire.SECP384R1),
                        retry_for_preferred_group=True,
                        cookie=lambda _h, c=cookie: c,
                    )
                if section == 6:
                    chain = wire.read_certificate(
                        t.message(6, "client", "Certificate")[0][4:]
                    ).chain
                    request = wire.read_certificate_request(
                        t.message(6, "server", "CertificateRequest")[0][4:]
                    )
                    kw.update(
                        private=None,
                        request_client_certificate=True,
                        client_verifier=engine.PinnedVerifier(chain),
                        signature_algorithms=tuple(_u16s(request.ext(wire.SIGNATURE_ALGORITHMS))),
                    )
                conn = engine.Server(t.server_config(section, store, **kw))
            try:
                matched, events, miss = t.replay(section, role, conn, start)
            except TlsError as exc:
                matched, events, miss = 0, [], f"refused: {exc}"
            g.counts["trace-records"] += matched
            if miss:
                g.findings.append(f"RFC 8448 §{section} as the {role}: {miss}")
                continue
            g.counts["trace-roles"] += 1
            got = set(conn.secrets.values())
            for name, value in t.secrets(section):
                if value in got:
                    g.counts["trace-secrets"] += 1
                else:
                    g.findings.append(f"RFC 8448 §{section} as the {role}: {name} not derived")
            if role == "client" and section == 3:
                ticket = next(e.ticket for e in events if isinstance(e, engine.TicketReceived))
                early["max"] = ticket.max_early_data


def _one(octets: bytes):
    reader = RecordReader()
    reader.feed(octets)
    return reader.next()


def _record(kind: int, body: bytes, version: int = 0x0303) -> bytes:
    return bytes([kind]) + version.to_bytes(2, "big") + len(body).to_bytes(2, "big") + body


def _refusals(g: Gate) -> None:
    t = g.trace
    server_records = [r[3] for r in t.records(3) if r[0] == "server"]
    sh = wire.read_server_hello(t.message(3, "server", "ServerHello")[0][4:])

    def client(section: int = 3):
        conn = engine.Client(t.client_config(section))
        conn.start()
        return conn

    def hello(**change) -> bytes:
        fields = dict(
            legacy_version=sh.legacy_version,
            random=sh.random,
            session_id=sh.session_id,
            cipher_suite=sh.cipher_suite,
            compression=sh.compression,
            extensions=sh.extensions,
        )
        fields.update(change)
        return _record(wire.HANDSHAKE, wire.ServerHello(**fields).encode())

    no_versions = [(k, v) for k, v in sh.extensions if k != wire.SUPPORTED_VERSIONS]
    cases = [
        ("a TLS 1.2 ServerHello", "protocol_version", hello(extensions=no_versions)),
        (
            "a TLS 1.2 ServerHello with the downgrade sentinel",
            "illegal_parameter",
            hello(extensions=no_versions, random=sh.random[:24] + wire.DOWNGRADE_TLS12),
        ),
        (
            "supported_versions naming TLS 1.2",
            "illegal_parameter",
            hello(extensions=[*no_versions, (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS12))]),
        ),
        ("a suite not offered", "illegal_parameter", hello(cipher_suite=0x1304)),
        ("a compression method", "illegal_parameter", hello(compression=1)),
        ("a session id not echoed", "illegal_parameter", hello(session_id=b"\x01" * 32)),
        (
            "a share for a group with no share offered",
            "illegal_parameter",
            hello(
                extensions=[
                    (
                        wire.KEY_SHARE,
                        wire.write_key_share_entry(wire.SECP256R1, b"\x04" + bytes(64)),
                    ),
                    (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS13)),
                ]
            ),
        ),
        (
            "an extension recognized but not allowed in a ServerHello",
            "illegal_parameter",
            hello(extensions=[*sh.extensions, (wire.ALPN, wire.write_alpn([b"h2"]))]),
        ),
        (
            "a pre_shared_key the client did not offer",
            "unsupported_extension",
            hello(extensions=[(wire.PRE_SHARED_KEY, wire.u16(0)), *sh.extensions]),
        ),
        ("a record past 2^14 + 256 octets", "record_overflow", b"\x16\x03\x03\x41\x01"),
        ("an unknown content type", "unexpected_message", _record(25, b"\x00")),
        ("a zero-length handshake fragment", "unexpected_message", _record(wire.HANDSHAKE, b"")),
        (
            "a change_cipher_spec of 0x02",
            "unexpected_message",
            server_records[0] + _record(20, b"\x02"),
        ),
        ("an alert of three octets", "decode_error", _record(wire.ALERT, b"\x02\x28\x00")),
        ("application data before any key", "unexpected_message", _record(23, bytes(32))),
    ]
    for what, alert, data in cases:
        g.refuse(what, alert, lambda data=data: client().receive(data))
    flight = bytearray(server_records[1])
    flight[40] ^= 0x01
    g.refuse(
        "a flipped bit in a protected record",
        "bad_record_mac",
        lambda: client().receive(server_records[0] + bytes(flight)),
    )

    def resealed(change) -> None:
        conn = client()
        conn.receive(server_records[0])
        key, iv = conn.schedule.traffic_keys(conn.secrets["s hs traffic"])
        opener = Protection(conn.p, conn.suite, key, iv)
        kind, content = opener.open(_one(server_records[1]))
        sealer = Protection(conn.p, conn.suite, key, iv)
        conn.receive(sealer.seal(kind, change(bytearray(content))))

    def finished(content: bytearray) -> bytes:
        content[-1] ^= 0x01
        return bytes(content)

    def verify(content: bytearray) -> bytes:
        at = content.find(b"\x0f\x00\x00")
        content[at + 10] ^= 0x01
        return bytes(content)

    g.refuse("a Finished that does not verify", "decrypt_error", lambda: resealed(finished))
    g.refuse("a CertificateVerify that does not verify", "decrypt_error", lambda: resealed(verify))
    # §5's HelloRetryRequest, twice; and one that would change nothing
    hrr = t.message(5, "server", "ServerHello")[0]

    def twice() -> None:
        conn = client(5)
        conn.receive(_record(wire.HANDSHAKE, hrr) + _record(wire.HANDSHAKE, hrr))

    g.refuse("a second HelloRetryRequest", "unexpected_message", twice)
    retry = wire.read_server_hello(hrr[4:])
    empty_retry = wire.ServerHello(
        retry.legacy_version,
        retry.random,
        retry.session_id,
        retry.cipher_suite,
        0,
        [(wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS13))],
    ).encode()
    g.refuse(
        "a HelloRetryRequest that changes nothing",
        "illegal_parameter",
        lambda: client(5).receive(_record(wire.HANDSHAKE, empty_retry)),
    )
    # the server's side: ClientHellos made from §3's and §4's
    ch = wire.read_client_hello(t.hellos(3)[0][4:])

    def server_hello_with(exts=None, **change):
        fields = dict(
            legacy_version=ch.legacy_version,
            random=ch.random,
            session_id=ch.session_id,
            cipher_suites=ch.cipher_suites,
            compression=ch.compression,
            extensions=ch.extensions if exts is None else exts,
        )
        fields.update(change)
        return _record(wire.HANDSHAKE, wire.ClientHello(**fields).encode())

    def server(section: int = 3, store=None):
        return engine.Server(t.server_config(section, {} if store is None else store))

    without = [(k, v) for k, v in ch.extensions if k != wire.SUPPORTED_VERSIONS]
    server_cases = [
        (
            "a ClientHello without supported_versions",
            "protocol_version",
            server_hello_with(without),
        ),
        (
            "an extension twice",
            "illegal_parameter",
            server_hello_with([*ch.extensions, ch.extensions[0]]),
        ),
        ("a compression method", "illegal_parameter", server_hello_with(compression=b"\x01\x00")),
        ("no suite in common", "handshake_failure", server_hello_with(cipher_suites=[0x1304])),
        (
            "a share for a group not in supported_groups",
            "illegal_parameter",
            server_hello_with(
                [
                    (k, v)
                    if k != wire.SUPPORTED_GROUPS
                    else (k, wire.uints([wire.SECP256R1], 2, 2, (1 << 16) - 1))
                    for k, v in ch.extensions
                ]
            ),
        ),
        (
            "a cookie no HelloRetryRequest asked for",
            "illegal_parameter",
            server_hello_with([*ch.extensions, (wire.COOKIE, wire.opaque(b"c", 1, 65535))]),
        ),
    ]
    for what, alert, data in server_cases:
        g.refuse(f"server: {what}", alert, lambda data=data: server().receive(data))
    # §4's resumption: the PSK binder and pre_shared_key's place
    ch4 = t.hellos(4)[0]

    def resumed(change) -> None:
        store: dict = {}
        first = engine.Server(t.server_config(3, store))
        t.replay(3, "server", first)
        conn = engine.Server(t.server_config(4, store, max_early_data=1024))
        conn.receive(_record(wire.HANDSHAKE, change(ch4)))

    def binder(message: bytes) -> bytes:
        return message[:-1] + bytes([message[-1] ^ 0x01])

    def psk_first(message: bytes) -> bytes:
        hello = wire.read_client_hello(message[4:])
        psk = [(k, v) for k, v in hello.extensions if k == wire.PRE_SHARED_KEY]
        rest = [(k, v) for k, v in hello.extensions if k != wire.PRE_SHARED_KEY]
        hello.extensions = psk + rest
        return hello.encode()

    g.refuse("server: a PSK binder that does not verify", "decrypt_error", lambda: resumed(binder))
    g.refuse("server: pre_shared_key not last", "illegal_parameter", lambda: resumed(psk_first))

    def client_finished() -> None:
        conn = server()
        conn.receive(_record(wire.HANDSHAKE, t.hellos(3)[0]))
        key, iv = conn.schedule.traffic_keys(conn.secrets["c hs traffic"])
        sealer = Protection(conn.p, conn.suite, key, iv)
        fin = wire.handshake(wire.FINISHED, bytes(conn.suite.hash_size))
        conn.receive(sealer.seal(wire.HANDSHAKE, fin))

    g.refuse("server: a client Finished that does not verify", "decrypt_error", client_finished)


# --- OpenSSL ----------------------------------------------------------------------------------


class Pki:
    """A CA and an end-entity certificate of each key kind, made with pyca/cryptography."""

    KINDS = ("ecdsa-p256", "ecdsa-p384", "rsa-pss", "ed25519")

    def __init__(self, tmp: str) -> None:
        from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

        self.tmp = tmp
        self.ca_key = ec.generate_private_key(ec.SECP256R1())
        self.ca = self.cert("BCIR TLS test CA", self.ca_key, self.ca_key, ca=True)
        self.ca_path = self.pem("ca.pem", self.ca)
        made = {
            "ecdsa-p256": ec.generate_private_key(ec.SECP256R1()),
            "ecdsa-p384": ec.generate_private_key(ec.SECP384R1()),
            "rsa-pss": rsa.generate_private_key(public_exponent=65537, key_size=2048),
            "ed25519": ed25519.Ed25519PrivateKey.generate(),
        }
        self.creds, self.files = {}, {}
        for kind, key in made.items():
            der = self.cert("server.example", key, self.ca_key, san="server.example")
            self.creds[kind] = engine.Credential((der,), self.private(key))
            self.files[kind] = (self.pem(f"{kind}.pem", der), self.key_pem(f"{kind}.key", key))
        client_key = ec.generate_private_key(ec.SECP256R1())
        client = self.cert("client.example", client_key, self.ca_key)
        self.client = engine.Credential((client,), self.private(client_key))
        self.client_files = (self.pem("client.pem", client), self.key_pem("client.key", client_key))

    def pss_alone(self, openssl: str) -> None:
        """A key for RSASSA-PSS alone, over SHA-384 with a salt of 48 octets (RFC 4055 §3.1), and its certificate, both made by
        OpenSSL: pyca/cryptography writes no such key."""
        from cryptography.hazmat.primitives import serialization

        at = lambda name: os.path.join(self.tmp, name)  # noqa: E731
        with open(at("pss.cnf"), "w", encoding="ascii", newline="\n") as fh:
            fh.write(
                "[req]\ndistinguished_name = dn\nx509_extensions = leaf\nprompt = no\n"
                "[dn]\nCN = server.example\n"
                "[leaf]\nbasicConstraints = critical, CA:false\n"
                "keyUsage = critical, digitalSignature\nextendedKeyUsage = serverAuth\n"
                "subjectKeyIdentifier = hash\nauthorityKeyIdentifier = keyid\n"
                "subjectAltName = DNS:server.example\n"
            )
        key, cert = at("rsa-pss-alone.key"), at("rsa-pss-alone.pem")
        options = ("rsa_keygen_bits:2048", "rsa_pss_keygen_md:sha384")
        options += ("rsa_pss_keygen_mgf1_md:sha384", "rsa_pss_keygen_saltlen:48")
        make = ["genpkey", "-algorithm", "RSA-PSS", "-out", key]
        issue = ["req", "-new", "-x509", "-config", at("pss.cnf"), "-key", key, "-out", cert]
        issue += ["-CA", self.ca_path, "-CAkey", self.key_pem("ca.key", self.ca_key), "-days", "7"]
        for args in ([*make, *(x for o in options for x in ("-pkeyopt", o))], issue):
            subprocess.run([openssl, *args], check=True, capture_output=True, timeout=TIMEOUT)
        with open(key, "rb") as fh:
            private = serialization.load_pem_private_key(fh.read(), None)
        with open(cert, encoding="ascii") as fh:
            body = "".join(line for line in fh if not line.startswith("-----"))
        self.creds["rsa-pss-alone"] = engine.Credential(
            (base64.b64decode(body),), self.private(private)
        )
        self.files["rsa-pss-alone"] = (cert, key)

    def cert(self, subject: str, key, issuer_key, *, ca=False, san=None) -> bytes:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

        now = datetime.datetime.now(datetime.UTC)
        name = lambda cn: x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])  # noqa: E731
        builder = (
            x509.CertificateBuilder()
            .subject_name(name(subject))
            .issuer_name(name("BCIR TLS test CA"))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=7))
            .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()),
                critical=False,
            )
        )
        if ca:
            usage = x509.KeyUsage(False, False, False, False, False, True, True, False, False)
        else:
            usage = x509.KeyUsage(True, False, False, False, False, False, False, False, False)
            builder = builder.add_extension(
                x509.ExtendedKeyUsage(
                    [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]
                ),
                critical=False,
            )
        builder = builder.add_extension(usage, critical=True)
        if san:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.DNSName(san)]), critical=False
            )
        digest = None if isinstance(issuer_key, ed25519.Ed25519PrivateKey) else hashes.SHA256()
        return builder.sign(issuer_key, digest).public_bytes(serialization.Encoding.DER)

    @staticmethod
    def private(key):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec, rsa

        if isinstance(key, rsa.RSAPrivateKey):
            n = key.private_numbers()
            return RsaPrivateKey(n.public_numbers.n, n.public_numbers.e, n.d, n.p, n.q)
        if isinstance(key, ec.EllipticCurvePrivateKey):
            return key.private_numbers().private_value.to_bytes(key.curve.key_size // 8, "big")
        return key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )

    def pem(self, name: str, der: bytes) -> str:
        path = os.path.join(self.tmp, name)
        body = base64.encodebytes(der).decode("ascii")
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(f"-----BEGIN CERTIFICATE-----\n{body}-----END CERTIFICATE-----\n")
        return path

    def key_pem(self, name: str, key) -> str:
        from cryptography.hazmat.primitives import serialization

        path = os.path.join(self.tmp, name)
        with open(path, "wb") as fh:
            fh.write(
                key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
            )
        return path


SUITE_NAMES = {
    0x1301: "TLS_AES_128_GCM_SHA256",
    0x1302: "TLS_AES_256_GCM_SHA384",
    0x1303: "TLS_CHACHA20_POLY1305_SHA256",
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _s_server(
    g: Gate, pki: Pki, kind: str, *args, www=True, stdin=subprocess.DEVNULL, version="-tls1_3"
):
    port = _free_port()
    cert, key = pki.files[kind]
    mode = ["-www"] if www else []
    proc = subprocess.Popen(
        [
            g.openssl,
            "s_server",
            "-accept",
            str(port),
            "-cert",
            cert,
            "-key",
            key,
            version,
            *mode,
            *args,
        ],
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    lines = []
    while True:
        line = proc.stdout.readline()
        lines.append(line)
        if not line or line.startswith(b"ACCEPT"):
            break
    if not line:
        raise RuntimeError("s_server did not start: " + b"".join(lines).decode(errors="replace"))
    return proc, port


def _drive(conn, sock, *, request=None, early=None, update=False, linger=None):
    """Run a client over a socket: start (with 0-RTT data if given), send `request` once the
    handshake is done (unless the early data was accepted), and read until the server closes,
    or, with `linger`, until it has been quiet that long; then close_notify."""
    events, body, sent = [], b"", False
    conn.start(early_data=early) if early is not None else conn.start()
    sock.sendall(conn.data_to_send())
    while True:
        try:
            data = sock.recv(65536)
        except TimeoutError:
            break
        if not data:
            break
        new = conn.receive(data)
        events += new
        body += b"".join(e.data for e in new if isinstance(e, engine.ApplicationData))
        if conn.handshake_done and not sent:
            if update:
                conn.key_update(True)
            if request is not None and not (early is not None and conn.early_accepted):
                conn.send(request)
            sent = True
            if linger is not None:
                sock.settimeout(linger)
        out = conn.data_to_send()
        if out:
            sock.sendall(out)
        if conn.closed or conn.peer_closed:
            break
    if not conn.closed:
        conn.close()
        try:
            sock.sendall(conn.data_to_send())
        except OSError:
            pass
    return events, body


def _our_client(g: Gate, pki: Pki) -> None:
    def client(**kw):
        return engine.Client(
            engine.ClientConfig(
                g.p, engine.PkixVerifier([pki.ca], [g.p]), server_name="server.example", **kw
            )
        )

    def www(kind, conn, *args, **drive):
        proc, port = _s_server(g, pki, kind, "-naccept", "1", *args)
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT) as sock:
                events, body = _drive(conn, sock, request=b"GET / HTTP/1.0\r\n\r\n", **drive)
        finally:
            try:
                proc.wait(TIMEOUT)
            except subprocess.TimeoutExpired:
                proc.kill()
        return events, body.decode("ascii", "replace")

    def case(what: str, ok: bool, detail: str = "") -> None:
        if ok:
            g.counts["openssl-client"] += 1
        else:
            g.findings.append(f"our client against s_server: {what} {detail}".rstrip())

    for kind in Pki.KINDS:
        for code, name in SUITE_NAMES.items():
            events, page = www(kind, client(cipher_suites=(code,)))
            case(f"{kind} {name}", f"New, TLSv1.3, Cipher is {name}" in page)
    events, page = www("rsa-pss-alone", client())
    case("a key for RSASSA-PSS alone", "New, TLSv1.3" in page)
    events, page = www("ecdsa-p256", client(), "-groups", "P-256")
    done = [e for e in events if isinstance(e, engine.HandshakeComplete)]
    case(
        "a HelloRetryRequest", bool(done) and done[0].retried and "Shared groups: secp256r1" in page
    )
    events, page = www("ecdsa-p256", client(key_share_groups=(wire.SECP384R1,)), "-groups", "P-384")
    case("a P-384 share", "Shared groups: secp384r1" in page)
    events, page = www("rsa-pss", client(), update=True)
    case(
        "KeyUpdate, answered",
        any(isinstance(e, engine.KeyUpdated) for e in events) and "New, TLSv1.3" in page,
    )
    events, page = www(
        "ecdsa-p256", client(credential=pki.client), "-Verify", "1", "-CAfile", pki.ca_path
    )
    case("client authentication", "New, TLSv1.3" in page and "BEGIN CERTIFICATE" in page)
    # resumption and 0-RTT: s_server refuses -early_data with -www, so its interactive mode
    proc, port = _s_server(
        g, pki, "ecdsa-p256", "-early_data", "-naccept", "2", www=False, stdin=subprocess.PIPE
    )
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT) as sock:
            events, _ = _drive(client(), sock, request=b"first connection\n", linger=1.0)
        tickets = [e.ticket for e in events if isinstance(e, engine.TicketReceived)]
        case("tickets", bool(tickets) and tickets[-1].max_early_data > 0)
        if tickets:
            with socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT) as sock:
                events, _ = _drive(
                    client(ticket=tickets[-1]),
                    sock,
                    request=b"after the handshake\n",
                    early=b"zero round trip\n",
                    linger=1.0,
                )
            done = [e for e in events if isinstance(e, engine.HandshakeComplete)]
            out, _ = proc.communicate(timeout=TIMEOUT)
            case(
                "resumption with 0-RTT",
                bool(done)
                and done[0].resumed
                and done[0].early_data_accepted
                and b"Early data received:" in out
                and b"zero round trip" in out
                and b"Reused session-id" in out,
            )
    finally:
        if proc.poll() is None:
            proc.kill()
    # a TLS 1.2-only server: there is no version in common, and OpenSSL says so
    proc, port = _s_server(g, pki, "ecdsa-p256", "-naccept", "1", version="-tls1_2")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT) as sock:
            events, _ = _drive(client(), sock, request=b"GET / HTTP/1.0\r\n\r\n")
        alerts = [e.alert for e in events if isinstance(e, engine.AlertReceived)]
        case("a TLS 1.2-only server", alerts == ["protocol_version"], str(alerts))
    finally:
        try:
            proc.wait(TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()


def _serve(config, listener, results: list, update: bool) -> None:
    try:
        sock, _ = listener.accept()
    except OSError as exc:
        results.append(("error", repr(exc)))
        return
    sock.settimeout(TIMEOUT)
    conn = engine.Server(config)
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            try:
                new = conn.receive(data)
            except TlsError as exc:
                sock.sendall(conn.data_to_send())
                results.append(("refused", exc.alert))
                break
            results.extend(new)
            for e in new:
                if isinstance(e, engine.ApplicationData) and not e.early:
                    if update:
                        conn.key_update(True)
                    conn.send(b"echo: " + e.data)
                    conn.close()
                elif isinstance(e, engine.Closed):
                    conn.close()
            out = conn.data_to_send()
            if out:
                sock.sendall(out)
            if conn.closed:
                break
    except Exception as exc:  # a traceback in the thread is a lost finding (L1)
        results.append(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        sock.close()


def _our_server(g: Gate, pki: Pki) -> None:
    def one(config, *args, data=b"hello\n", update=False):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(TIMEOUT)
        port = listener.getsockname()[1]
        results: list = []
        thread = threading.Thread(target=_serve, args=(config, listener, results, update))
        thread.start()
        try:
            done = subprocess.run(
                [
                    g.openssl,
                    "s_client",
                    "-connect",
                    f"127.0.0.1:{port}",
                    "-servername",
                    "server.example",
                    "-CAfile",
                    pki.ca_path,
                    "-verify_return_error",
                    "-ign_eof",
                    *args,
                ],
                input=data,
                capture_output=True,
                timeout=TIMEOUT,
            )
            out = (done.stdout + done.stderr).decode("ascii", "replace")
        finally:
            thread.join(TIMEOUT)
            listener.close()
        return results, out

    def config(kind="ecdsa-p256", **kw):
        return engine.ServerConfig(g.p, credentials=(pki.creds[kind],), **kw)

    def case(what: str, ok: bool, detail: str = "") -> None:
        if ok:
            g.counts["openssl-server"] += 1
        else:
            g.findings.append(f"our server against s_client: {what} {detail}".rstrip())

    for kind in Pki.KINDS:
        for name in SUITE_NAMES.values():
            events, out = one(config(kind), "-tls1_3", "-ciphersuites", name)
            case(
                f"{kind} {name}",
                f"New, TLSv1.3, Cipher is {name}" in out
                and "Verify return code: 0 (ok)" in out
                and "echo: hello" in out,
            )
    events, out = one(config("rsa-pss-alone"), "-tls1_3")
    case(
        "a key for RSASSA-PSS alone",
        "Verify return code: 0 (ok)" in out
        and "echo: hello" in out
        and "Peer signing digest: SHA384" in out,
        out[-300:],
    )
    events, out = one(config(groups=(wire.SECP256R1,)), "-tls1_3", "-groups", "X25519:P-256")
    done = [e for e in events if isinstance(e, engine.HandshakeComplete)]
    case("a HelloRetryRequest", bool(done) and done[0].retried and "echo: hello" in out)
    store: dict = {}
    session = os.path.join(g.tmp, "session.pem")
    events, out = one(
        config(ticket_store=store, max_early_data=1 << 14), "-tls1_3", "-sess_out", session
    )
    case("a ticket issued", bool(store) and os.path.isfile(session))
    early = os.path.join(g.tmp, "early.txt")
    with open(early, "wb") as fh:
        fh.write(b"zero round trip\n")
    events, out = one(
        config(ticket_store=store, max_early_data=1 << 14),
        "-tls1_3",
        "-sess_in",
        session,
        "-early_data",
        early,
    )
    data = [e.data for e in events if isinstance(e, engine.ApplicationData) and e.early]
    case(
        "resumption with 0-RTT",
        "Reused, TLSv1.3" in out
        and "Early data was accepted" in out
        and data == [b"zero round trip\n"],
    )
    auth = config(
        request_client_certificate=True,
        require_client_certificate=True,
        client_verifier=engine.PkixVerifier([pki.ca], [g.p], purpose="client"),
    )
    events, out = one(auth, "-tls1_3", "-cert", pki.client_files[0], "-key", pki.client_files[1])
    done = [e for e in events if isinstance(e, engine.HandshakeComplete)]
    case("client authentication", bool(done) and bool(done[0].peer_chain) and "echo: hello" in out)
    events, out = one(auth, "-tls1_3")
    case("a missing client certificate refused", ("refused", "certificate_required") in events)
    events, out = one(config(), "-tls1_3", update=True)
    case("KeyUpdate, then data under the new key", "echo: hello" in out)
    events, out = one(config(), "-tls1_2")
    case(
        "a TLS 1.2-only client refused", ("refused", "protocol_version") in events, str(events[-1:])
    )


def run(d: str, require_openssl: bool, json_out: str | None) -> int:
    try:
        import cryptography  # noqa: F401
    except ImportError:
        print("UNAVAILABLE-SKIPPED: pyca/cryptography (the hosted provider) is not installed")
        return 1 if require_openssl else 0
    openssl = shutil.which("openssl")
    with tempfile.TemporaryDirectory(prefix="bcir-tls-") as tmp:
        try:
            g = Gate(d, tmp, openssl)
        except (OSError, ValueError) as exc:
            print(f"FAIL: RFC 8448 is not fetched or not the pinned one: {exc}")
            return 1
        parts = [_replays, _refusals]
        if openssl is None:
            if require_openssl:
                g.findings.append("UNAVAILABLE: openssl is required here and not installed")
            else:
                g.skipped.append(
                    "openssl is not installed: the interoperability checks did not run"
                )
                for key in ("openssl-client", "openssl-server"):
                    FLOORS[key] = 0
        else:
            pki = Pki(tmp)
            pki.pss_alone(openssl)
            parts += [lambda g: _our_client(g, pki), lambda g: _our_server(g, pki)]
        for part in parts:
            try:
                part(g)
            except Exception as exc:  # a traceback is a lost finding (L1)
                g.findings.append(
                    f"{getattr(part, '__name__', 'openssl')}: {type(exc).__name__}: {exc}"
                )
    for key, least in FLOORS.items():
        if g.counts[key] < least:
            g.findings.append(f"INVALID-VACUOUS: {key} {g.counts[key]} is under the floor {least}")
    print("counts: " + ", ".join(f"{k} {v}" for k, v in g.counts.items()))
    for line in g.skipped:
        print(f"SKIPPED: {line}")
    if json_out:
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "counts": g.counts,
                    "findings": g.findings,
                    "skipped": g.skipped,
                    "verdict": "FAIL" if g.findings else "PASS",
                },
                fh,
                indent=1,
                sort_keys=True,
            )
            fh.write("\n")
    for line in g.findings:
        print(f"FAIL: {line}")
    print("PASS" if not g.findings else "FAIL")
    return 0 if not g.findings else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", metavar="DIR")
    group.add_argument("--run", metavar="DIR")
    ap.add_argument("--require-openssl", action="store_true")
    ap.add_argument("--json-out", metavar="FILE")
    a = ap.parse_args(argv)
    return fetch(a.fetch) if a.fetch else run(a.run, a.require_openssl, a.json_out)


if __name__ == "__main__":
    sys.exit(main())
