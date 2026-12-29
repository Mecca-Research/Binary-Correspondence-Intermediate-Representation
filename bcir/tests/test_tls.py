"""IF-23: TLS 1.3 (RFC 8446) as a sans-I/O engine.

The engine runs everywhere against a labeled test double (`_Double`): SHA-2 and HMAC from the
standard library, BCIR's own Ed25519, an RFC 7748 ladder held to the RFC's known answers, and a
keystream-and-HMAC stand-in for the AEAD. The double is for the state machine, the transcript,
the key schedule and the record framing, which are all real; where pyca/cryptography is
installed, the same handshakes also run over OpenSSL (`bcir.hosted.crypto.openssl`). RFC 8448's
traces, replayed octet for octet, and OpenSSL in both roles are `tools/tls/interop.py`'s.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import importlib.util
import os

from bcir.crypto.intree import InTreePython
from bcir.crypto.policy import CryptoError
from bcir.crypto.provider import ProviderIdentity
from bcir.tls import engine, schedule, wire
from bcir.tls.record import MAX_CIPHERTEXT, Protection, Record, RecordReader
from bcir.tls.wire import TlsError

_PYCA = importlib.util.find_spec("cryptography") is not None
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_GATE = os.path.join(_ROOT, "tools", "tls", "interop.py")


# --- the test double ----------------------------------------------------------------------------


def _ladder(k: bytes, u: bytes) -> bytes:
    """RFC 7748 §5's X25519, as the RFC writes it (a test double, not a provider)."""
    p, a24 = (1 << 255) - 19, 121665
    scalar = bytearray(k)
    scalar[0] &= 248
    scalar[31] &= 127
    scalar[31] |= 64
    n = int.from_bytes(scalar, "little")
    x1 = int.from_bytes(u, "little") & ((1 << 255) - 1)
    x2, z2, x3, z3, swap = 1, 0, x1, 1, 0
    for t in reversed(range(255)):
        bit = (n >> t) & 1
        swap ^= bit
        if swap:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = bit
        a, b = x2 + z2, x2 - z2
        aa, bb = a * a % p, b * b % p
        e = aa - bb
        c, d = x3 + z3, x3 - z3
        da, cb = d * a % p, c * b % p
        x3, z3 = (da + cb) ** 2 % p, x1 * (da - cb) ** 2 % p
        x2, z2 = aa * bb % p, e * (aa + a24 * e) % p
    if swap:
        x2, z2 = x3, z3
    return (x2 * pow(z2, p - 2, p) % p).to_bytes(32, "little")


def _stream(key: bytes, nonce: bytes, n: int) -> bytes:
    out, i = b"", 0
    while len(out) < n:
        out += hashlib.sha256(key + nonce + i.to_bytes(4, "big")).digest()
        i += 1
    return out[:n]


class _Double(InTreePython):
    """SHA-2 and HMAC from the standard library, BCIR's Ed25519, RFC 7748's ladder, and an AEAD
    stand-in (a SHA-256 keystream with an HMAC-SHA256 tag): for the engine, not for use."""

    def __init__(self) -> None:
        super().__init__()
        self.identity = ProviderIdentity("tls-test-double", "test", "0", "0" * 64, False)

    def algorithms(self):
        return frozenset(
            {
                "sha256",
                "sha384",
                "hmac-sha256",
                "hmac-sha384",
                "hkdf-sha256",
                "hkdf-sha384",
                "aes-128-gcm",
                "aes-256-gcm",
                "chacha20-poly1305",
                "x25519",
                "ed25519",
            }
        )

    def _digest(self, alg, data):
        return hashlib.new(alg.name, data).digest()

    def _mac(self, alg, key, data):
        return hmac.new(key, data, alg.digest).digest()

    def _seal(self, alg, key, nonce, aad, plaintext):
        sealed = bytes(a ^ b for a, b in zip(plaintext, _stream(key, nonce, len(plaintext))))
        return sealed + hmac.new(key, nonce + aad + sealed, "sha256").digest()[:16]

    def _open(self, alg, key, nonce, aad, sealed, tag_size):
        body, tag = sealed[:-16], sealed[-16:]
        if not hmac.compare_digest(tag, hmac.new(key, nonce + aad + body, "sha256").digest()[:16]):
            raise CryptoError("auth-failed", "the tag does not verify")
        return bytes(a ^ b for a, b in zip(body, _stream(key, nonce, len(body))))

    def _x25519(self, alg, private, public):
        return _ladder(private, public)

    def _x25519_public(self, alg, private):
        return _ladder(private, (9).to_bytes(32, "little"))


def _openssl():
    if not _PYCA:
        return None
    try:
        from bcir.hosted.crypto.openssl import OpenSSL
    except ImportError:
        return None
    return OpenSSL()


def _providers() -> list:
    found = [_Double()]
    o = _openssl()
    return found + ([o] if o is not None else [])


# --- a server certificate (Ed25519, from IF-20's dependency-free factory) ------------------------

_PKI: dict = {}


def _pki():
    if not _PKI:
        from bcir.tests.test_pkix import NOW, _key, _san, make

        _PKI["now"] = NOW
        _PKI["root"] = make("root", "root", "root", "root", ca=True)
        _PKI["leaf"] = make(
            "server.example",
            "root",
            "leaf",
            "root",
            extensions=[_san(("dNSName", "server.example"))],
        )
        _PKI["key"] = _key("leaf")[0]
        _PKI["client"] = make("client.example", "root", "client", "root")
        _PKI["client_key"] = _key("client")[0]
    return _PKI


def _credential():
    pki = _pki()
    return engine.Credential((pki["leaf"],), pki["key"])


def _client(p, **kw):
    pki = _pki()
    kw.setdefault("verifier", engine.PkixVerifier([pki["root"]], [p], when=pki["now"]))
    kw.setdefault("key_share_groups", (wire.X25519,))
    kw.setdefault("groups", (wire.X25519,))
    return engine.Client(engine.ClientConfig(p, server_name="server.example", **kw))


def _server_config(p, **kw):
    kw.setdefault("credentials", (_credential(),))
    kw.setdefault("groups", (wire.X25519,))
    return engine.ServerConfig(p, **kw)


def _pump(a, b, rounds: int = 64):
    ea, eb = [], []
    for _ in range(rounds):
        x, y = a.data_to_send(), b.data_to_send()
        if not x and not y:
            break
        if x:
            eb += b.receive(x)
        if y:
            ea += a.receive(y)
    return ea, eb


def _records(octets: bytes) -> list[Record]:
    reader = RecordReader()
    reader.feed(octets)
    out = []
    while (r := reader.next()) is not None:
        out.append(r)
    return out


def test_a_key_share_is_drawn_from_the_configurations_own_source():
    """What a connection draws is of its configuration's source: the same octets make the same ClientHello. A source without
    a private scalar of the curve ends the handshake with an alert."""
    p = _openssl()
    groups = (wire.X25519,) if p is None else (wire.X25519, wire.SECP256R1, wire.SECP384R1)
    for group in groups:

        def hello(octet: int, group=group) -> bytes:
            drawn = lambda size: bytes((octet,)) * size  # noqa: E731
            client = _client(
                p or _Double(), random=drawn, groups=(group,), key_share_groups=(group,)
            )
            client.start()
            return client.data_to_send()

        assert hello(7) == hello(7) != hello(8), group
        told = "accepted" if group == wire.X25519 else "internal_error"
        assert _alert(lambda: hello(0)) == _alert(lambda: hello(255)) == told, group


def _alert(action) -> str:
    try:
        action()
    except TlsError as exc:
        return exc.alert
    return "accepted"


def _done(events):
    return next(e for e in events if isinstance(e, engine.HandshakeComplete))


def _messages(plaintext: bytes) -> list[bytes]:
    out, at = [], 0
    while at < len(plaintext):
        size = int.from_bytes(plaintext[at + 1 : at + 4], "big")
        out.append(plaintext[at : at + 4 + size])
        at += 4 + size
    return out


# --- the wire -----------------------------------------------------------------------------------


def test_every_vector_is_held_to_its_bounds_and_every_message_reads_back():
    # the length prefix is as wide as the upper bound needs (§3.4)
    assert wire.Reader(b"\x03abc", "v").opaque(1, 3, "v") == b"abc"
    assert wire.Reader(b"\x00\x03abc", "v").opaque(1, 300, "v") == b"abc"
    assert _alert(lambda: wire.Reader(b"\x04abc", "v").opaque(1, 4, "v")) == "decode_error"
    assert _alert(lambda: wire.Reader(b"\x00", "v").opaque(1, 4, "v")) == "decode_error"
    assert _alert(lambda: wire.Reader(b"\x05abcde", "v").opaque(1, 4, "v")) == "decode_error"
    assert _alert(lambda: wire.Reader(b"\x03abc", "v").uints(2, 2, 254, "v")) == "decode_error"
    trailing = wire.Reader(b"\x01x!", "v")
    trailing.opaque(0, 255, "v")
    assert _alert(trailing.done) == "decode_error"
    assert _alert(lambda: wire.opaque(bytes(33), 0, 32)) == "internal_error"
    hello = wire.ClientHello(
        wire.TLS12,
        bytes(range(32)),
        b"",
        [0x1301],
        b"\x00",
        [(wire.SUPPORTED_VERSIONS, wire.uints([wire.TLS13], 2, 2, 254)), (0xAAAA, b"grease")],
    )
    again = wire.read_client_hello(hello.encode()[4:])
    assert again.encode() == hello.encode() and again.ext(0xAAAA) == b"grease"
    without = hello.encode()[4 : -2 - len(wire.write_extensions(hello.extensions, 8, 65535)) + 2]
    assert _alert(lambda: wire.read_client_hello(without)) == "protocol_version"
    nst = wire.NewSessionTicket(60, 7, b"\x00\x01", b"ticket", [(wire.EARLY_DATA, wire.u32(9))])
    assert wire.read_new_session_ticket(nst.encode()[4:]) == nst
    week = wire.NewSessionTicket(604801, 0, b"", b"t", []).encode()[4:]
    assert _alert(lambda: wire.read_new_session_ticket(week)) == "illegal_parameter"
    assert wire.read_key_update(b"\x01") is True and wire.read_key_update(b"\x00") is False
    assert _alert(lambda: wire.read_key_update(b"\x02")) == "illegal_parameter"
    assert _alert(lambda: wire.record_size_limit(wire.u16(63))) == "illegal_parameter"
    assert wire.record_size_limit(wire.u16(64)) == 64
    assert wire.server_name_list(wire.write_server_name("a.example")) == "a.example"
    assert _alert(lambda: wire.server_name_list(wire.write_server_name("a.example."))) == (
        "illegal_parameter"
    )
    bad = wire.opaque(b"\x00" + wire.opaque("é.example".encode(), 1, 65535), 1, 65535)
    assert _alert(lambda: wire.server_name_list(bad)) == "illegal_parameter"
    cert = wire.Certificate(b"", [(b"\x30\x00", [])])
    assert wire.read_certificate(cert.encode()[4:]) == cert
    assert wire.read_certificate_verify(wire.certificate_verify(0x0807, b"s" * 64)[4:]) == (
        0x0807,
        b"s" * 64,
    )
    psk = wire.write_offered_psks([(b"id", 5)], [bytes(32)])
    offered = wire.offered_psks(psk)
    assert offered.identities == [(b"id", 5)] and offered.binders_size == 35
    two_binders = wire.write_offered_psks([(b"id", 5)], [bytes(32), bytes(32)])
    assert _alert(lambda: wire.offered_psks(two_binders)) == "illegal_parameter"


def test_extensions_are_held_to_the_messages_rfc_8446_allows():
    twice = wire.write_extensions([(wire.SERVER_NAME, b""), (wire.SERVER_NAME, b"")], 0, 65535)
    assert _alert(lambda: wire.read_extensions(wire.Reader(twice, "x"), 0, 65535, wire.EE)) == (
        "illegal_parameter"
    )
    misplaced = wire.write_extensions([(wire.KEY_SHARE, b"\x00\x1d")], 0, 65535)
    assert _alert(lambda: wire.read_extensions(wire.Reader(misplaced, "x"), 0, 65535, wire.EE)) == (
        "illegal_parameter"
    )
    unknown = wire.write_extensions([(0xFFAA, b"?")], 0, 65535)
    assert wire.read_extensions(wire.Reader(unknown, "x"), 0, 65535, wire.EE) == [(0xFFAA, b"?")]

    def server_hello(random, exts):
        return wire.ServerHello(wire.TLS12, random, b"", 0x1301, 0, exts).encode()[4:]

    share = (wire.KEY_SHARE, wire.write_key_share_entry(wire.X25519, bytes(32)))
    assert _alert(lambda: wire.read_server_hello(server_hello(bytes(32), [share]))) == (
        "protocol_version"
    )
    sentinel = bytes(24) + wire.DOWNGRADE_TLS12
    assert _alert(lambda: wire.read_server_hello(server_hello(sentinel, [share]))) == (
        "illegal_parameter"
    )
    sentinel11 = bytes(24) + wire.DOWNGRADE_TLS11
    assert _alert(lambda: wire.read_server_hello(server_hello(sentinel11, [share]))) == (
        "illegal_parameter"
    )
    versions = (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS13))
    assert wire.read_server_hello(server_hello(bytes(32), [share, versions])).ext(wire.KEY_SHARE)
    cookie = (wire.COOKIE, wire.opaque(b"c", 1, 65535))
    hrr = wire.read_server_hello(server_hello(wire.HRR_RANDOM, [versions, cookie]))
    assert hrr.retry
    assert _alert(lambda: wire.read_server_hello(server_hello(bytes(32), [versions, cookie]))) == (
        "illegal_parameter"
    )


# --- the key schedule and the records -----------------------------------------------------------

# RFC 8448 §3's secrets: the early secret, "derived", the (EC)DHE input, the handshake secret, the
# transcript hash through the ServerHello, both handshake traffic secrets, "derived" for master
_RFC8448 = {
    "early": "33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a",
    "derived for handshake": "6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba",
    "shared": "8bd4054fb55b9d63fdfbacf9f04b9f0d35e6d63f537563efd46272900f89492d",
    "handshake": "1dc826e93606aa6fdc0aadc12f741b01046aa6b99f691ed221a9f0ca043fbeac",
    "hash": "860c06edc07858ee8e78f0e7428c58edd6b43f2ca3e6e95f02ed063cf0e1cad8",
    "c hs traffic": "b3eddb126e067f35a780b3abf45e2d8f3b1a950738f52e9600746a0e27a55a21",
    "s hs traffic": "b67b7d690cc16c4e75e54213cb2d37b4e9c912bcded9105d42befd59d391ad38",
    "derived for master": "43de77e0c77713859a944db9db2590b53190a65b3ee2e4f12dd7a0bb7ce254b4",
    # the server's handshake write key and IV, and its Finished key
    "s hs key": "3fce516009c21727d0f2e4e86ee403bc",
    "s hs iv": "5d313eb2671276ee13000b30",
    "s finished key": "008d3b66f816ea559f96b537e885c31fc068bf492c652f01f288a1d8cdc19fc8",
}


def test_the_key_schedule_derives_rfc_8448s_secrets():
    for p in _providers():
        log: dict = {}
        ks = schedule.KeySchedule(p, schedule.SUITES[0x1301], None, log.__setitem__)
        ks.handshake(bytes.fromhex(_RFC8448["shared"]), bytes.fromhex(_RFC8448["hash"]))
        ks.application(bytes(32))
        for name in ("early", "derived for handshake", "handshake", "c hs traffic", "s hs traffic"):
            assert log[name].hex() == _RFC8448[name], (p.identity.name, name)
        assert log["derived for master"].hex() == _RFC8448["derived for master"]
        key, iv = ks.traffic_keys(log["s hs traffic"])
        assert (key.hex(), iv.hex()) == (_RFC8448["s hs key"], _RFC8448["s hs iv"])
        assert ks.finished_key(log["s hs traffic"]).hex() == _RFC8448["s finished key"]
        th = hashlib.sha256(b"a transcript").digest()
        want = hmac.new(bytes.fromhex(_RFC8448["s finished key"]), th, "sha256").digest()
        assert ks.finished(log["s hs traffic"], th) == want
        # HKDF-Expand-Label's info is RFC 8446 §7.1's: length, "tls13 " + label, context
        info = []
        p_expand = p.hkdf_expand
        p.hkdf_expand = lambda n, s, i, size, seen=info, e=p_expand: (
            seen.append(i) or e(n, s, i, size)
        )
        try:
            schedule.expand_label(p, "sha256", bytes(32), b"key", b"", 16)
        finally:
            del p.hkdf_expand
        assert info == [b"\x00\x10\x09tls13 key\x00"]
    transcript = schedule.Transcript()
    transcript.add(b"\x01\x00\x00\x00")
    transcript.add(b"\x02\x00\x00\x00")
    p = _Double()
    transcript.restart_for_retry(p, "sha256")
    first = hashlib.sha256(b"\x01\x00\x00\x00").digest()
    assert transcript.messages[0] == b"\xfe\x00\x00\x20" + first
    assert transcript.messages[1:] == [b"\x02\x00\x00\x00"]


def test_the_record_layer_refuses_before_it_buffers_and_strips_padding():
    p = _Double()
    suite = schedule.SUITES[0x1301]
    key, iv = bytes(range(16)), bytes(range(12))
    sealer, opener = Protection(p, suite, key, iv), Protection(p, suite, key, iv)
    first = sealer.seal(wire.HANDSHAKE, b"hello", padding=7)
    assert first[:3] == b"\x17\x03\x03" and len(first) == 5 + 5 + 1 + 7 + 16
    assert opener.open(_records(first)[0]) == (wire.HANDSHAKE, b"hello")
    second = sealer.seal(wire.APPLICATION_DATA, b"")
    assert opener.open(_records(second)[0]) == (wire.APPLICATION_DATA, b"")
    # each record's nonce is the IV XOR its sequence number: a replayed record does not open
    assert _alert(lambda: opener.open(_records(first)[0])) == "bad_record_mac"
    # a flipped header octet is in the additional data
    fresh = Protection(p, suite, key, iv)
    head = bytearray(Protection(p, suite, key, iv).seal(wire.HANDSHAKE, b"x"))
    head[2] ^= 0x01
    assert _alert(lambda: fresh.open(_records(bytes(head))[0])) == "bad_record_mac"
    padding_only = Protection(p, suite, key, iv)
    raw = p.seal(suite.aead, key, iv, b"\x17\x03\x03\x00\x14", bytes(4))
    assert _alert(lambda: padding_only.open(Record(23, 0x0303, raw))) == "unexpected_message"
    for kind in (wire.CHANGE_CIPHER_SPEC, 99):
        body = p.seal(suite.aead, key, iv, b"\x17\x03\x03\x00\x12", b"\x01" + bytes([kind]))
        assert (
            _alert(lambda body=body: Protection(p, suite, key, iv).open(Record(23, 0x0303, body)))
            == "unexpected_message"
        )
    limited = Protection(p, suite, key, iv)
    limited.limit = 64
    big = Protection(p, suite, key, iv).seal(wire.APPLICATION_DATA, bytes(64))
    assert _alert(lambda: limited.open(_records(big)[0])) == "record_overflow"
    assert _alert(lambda: Protection(p, suite, key, iv).seal(23, bytes(1 << 14), padding=1)) == (
        "internal_error"
    )
    plain = Protection(p, suite, key, iv)
    assert _alert(lambda: plain.open(Record(wire.HANDSHAKE, 0x0303, bytes(40)))) == (
        "unexpected_message"
    )
    reader = RecordReader()
    assert _alert(
        lambda: reader.feed(b"\x16\x03\x03" + (MAX_CIPHERTEXT + 1).to_bytes(2, "big"))
    ) == ("record_overflow")
    assert _alert(lambda: RecordReader().feed(b"\x19\x03\x03\x00\x01")) == "unexpected_message"
    partial = RecordReader()
    partial.feed(b"\x16\x03\x03\x00\x03ab")
    assert partial.next() is None
    partial.feed(b"c")
    assert partial.next() == Record(22, 0x0303, b"abc")
    trial = Protection(p, suite, key, iv)
    assert trial.trial_open(Record(23, 0x0303, bytes(32))) is None and trial.sequence == 0


# --- handshakes ---------------------------------------------------------------------------------


def test_a_full_handshake_carries_data_both_ways_on_every_suite():
    for p in _providers():
        for code in (0x1301, 0x1302, 0x1303):
            c = _client(p, cipher_suites=(code,), alpn=(b"h2", b"http/1.1"), record_size_limit=512)
            s = engine.Server(_server_config(p, alpn=(b"http/1.1",), record_size_limit=1024))
            c.start()
            ce, se = _pump(c, s)
            done, served = _done(ce), _done(se)
            assert done.suite == schedule.SUITES[code].name == served.suite, p.identity.name
            assert (
                done.alpn == served.alpn == b"http/1.1" and served.server_name == "server.example"
            )
            assert not done.resumed and not done.retried and done.group == "x25519"
            assert any(isinstance(e, engine.TicketReceived) for e in ce)
            # record_size_limit (RFC 8449): each side writes what the other announced
            s.send(bytes(3000))
            records = _records(s.data_to_send())
            assert all(len(r.fragment) <= 511 + 1 + 16 for r in records) and len(records) == 6
            got = []
            for r in records:
                got += c.receive(r.encode())
            assert b"".join(e.data for e in got) == bytes(3000)
            c.send(b"ping")
            assert [e.data for e in s.receive(c.data_to_send())] == [b"ping"]
            assert c.exporter(b"label", b"ctx", 32) == s.exporter(b"label", b"ctx", 32)
            c.close()
            assert [type(e) for e in s.receive(c.data_to_send())] == [engine.Closed]
            assert s.receive(b"\x17\x03\x03\x00\x20" + bytes(32)) == []  # nothing after close
    o = _openssl()
    if o is None:
        return
    from cryptography.hazmat.primitives.asymmetric import ec

    for group, curve in ((wire.SECP256R1, ec.SECP256R1()), (wire.SECP384R1, ec.SECP384R1())):
        c = _client(o, groups=(group,), key_share_groups=(group,))
        s = engine.Server(_server_config(o, groups=(wire.X25519, group)))
        c.start()
        ce, se = _pump(c, s)
        assert _done(ce).group == engine.GROUPS[group]


def test_a_retry_then_resumption_with_early_data_accepted_rejected_and_used_once():
    for p in _providers():
        store: dict = {}
        cookie = []
        server = _server_config(
            p,
            ticket_store=store,
            max_early_data=64,
            cookie=lambda h, seen=cookie: seen.append(h) or b"c00k1e",
        )
        # no key share: the server asks for one (HelloRetryRequest, with a cookie)
        c = _client(p, key_share_groups=())
        s = engine.Server(server)
        c.start()
        ce, se = _pump(c, s)
        assert _done(ce).retried and _done(se).retried and cookie
        tickets = [e.ticket for e in ce if isinstance(e, engine.TicketReceived)]
        assert len(tickets) == 1 and tickets[0].max_early_data == 64 and len(store) == 1
        # resumption with 0-RTT: accepted, and the server reads the data as early
        c = _client(p, ticket=tickets[0])
        s = engine.Server(server)
        c.start(early_data=b"zero round trip")
        ce, se = _pump(c, s)
        assert _done(ce).resumed and _done(ce).early_data_accepted, p.identity.name
        early = [e for e in se if isinstance(e, engine.ApplicationData)]
        assert [(e.data, e.early) for e in early] == [(b"zero round trip", True)]
        assert not c.peer_chain  # no certificate on a resumption
        # the same ticket again: 0-RTT is single use, so it is rejected and skipped
        c = _client(p, ticket=tickets[0])
        s = engine.Server(server)
        c.start(early_data=b"replayed")
        ce, se = _pump(c, s)
        assert _done(ce).resumed and not _done(ce).early_data_accepted
        assert not any(isinstance(e, engine.ApplicationData) for e in se)
        # a server that allows no early data skips it, up to its bound
        c = _client(p, ticket=tickets[0])
        s = engine.Server(_server_config(p, ticket_store=store))
        c.start(early_data=b"x" * 64)
        ce, se = _pump(c, s)
        assert _done(se).resumed and not _done(ce).early_data_accepted
        assert _alert(c.start) == "internal_error"
        # rejected early data is skipped only up to a bound (§4.2.10)
        c = _client(p, ticket=tickets[0])
        s = engine.Server(_server_config(p, ticket_store=store))
        c.start(early_data=b"x")
        s.receive(c.data_to_send())
        junk = b"\x17\x03\x03\x40\x00" + bytes(1 << 14)
        assert _alert(lambda s=s, j=junk: [s.receive(j) for _ in range(3)]) == "unexpected_message"
        # a ticket whose claimed age is far from its real one: no 0-RTT (§8.3)
        c = _client(p)
        s = engine.Server(server)
        c.start()
        ce, _ = _pump(c, s)
        fresh = next(e.ticket for e in ce if isinstance(e, engine.TicketReceived))
        c = _client(p, ticket=fresh, clock=lambda t=fresh: t.received_ms + 60_000)
        s = engine.Server(server)
        c.start(early_data=b"stale")
        ce, se = _pump(c, s)
        assert _done(ce).resumed and not _done(ce).early_data_accepted
        # more early data than the ticket allows is the caller's error, refused before sending
        late = _client(p, ticket=tickets[0])
        assert _alert(lambda late=late: late.start(early_data=bytes(65))) == "internal_error"
        # a ticket the server never issued: a full handshake
        stranger = engine.Ticket(b"stranger", bytes(32), 0x1301, 60, 0, 0, 0, None, None)
        c = _client(p, ticket=stranger)
        s = engine.Server(server)
        c.start()
        ce, se = _pump(c, s)
        assert not _done(ce).resumed and c.peer_chain


def test_client_authentication_key_update_and_compatibility_mode():
    pki = _pki()
    for p in _providers():
        client_cred = engine.Credential((pki["client"],), pki["client_key"])
        verifier = engine.PkixVerifier([pki["root"]], [p], when=pki["now"], purpose="client")
        server = _server_config(
            p,
            request_client_certificate=True,
            require_client_certificate=True,
            client_verifier=verifier,
        )
        c = _client(p, credential=client_cred, compatibility_mode=True)
        s = engine.Server(server)
        c.start()
        first = c.data_to_send()
        assert wire.read_client_hello(first[9:]).session_id  # compatibility mode's session id
        ce, se = _pump_from(c, s, first)
        assert _done(se).peer_chain == (pki["client"],)
        assert c.ccs_sent and s.ccs_sent
        # without a certificate, a server that requires one refuses
        c = _client(p)
        s = engine.Server(server)
        c.start()
        assert _alert(lambda c=c, s=s: _pump(c, s)) == "certificate_required"
        # KeyUpdate, requested: both directions move to the next secret and data still flows
        c = _client(p)
        s = engine.Server(_server_config(p))
        c.start()
        _pump(c, s)
        before = (c.write_secret, s.write_secret)
        c.key_update(request_peer=True)
        ce, se = _pump(c, s)
        assert [e.requested for e in se if isinstance(e, engine.KeyUpdated)] == [True]
        assert [e.requested for e in ce if isinstance(e, engine.KeyUpdated)] == [False]
        assert c.write_secret != before[0] and s.write_secret != before[1]
        s.send(b"after")
        assert [e.data for e in c.receive(s.data_to_send())] == [b"after"]


def _pump_from(c, s, first: bytes):
    se = s.receive(first)
    ce, more = _pump(c, s)
    return ce, se + more


# --- refusals -----------------------------------------------------------------------------------


def _flight(p, **server_kw):
    """A client that has sent its ClientHello, and the server's answer as records."""
    c = _client(p)
    s = engine.Server(_server_config(p, **server_kw))
    c.start()
    hello = c.data_to_send()
    s.receive(hello)
    return c, s, hello, _records(s.data_to_send())


def _reseal(c, flight: Record, change) -> bytes:
    """The server's encrypted flight, opened with its handshake key, changed, sealed again."""
    key, iv = c.schedule.traffic_keys(c.secrets["s hs traffic"])
    kind, content = Protection(c.p, c.suite, key, iv).open(flight)
    messages = [change(m) for m in _messages(content)]
    return Protection(c.p, c.suite, key, iv).seal(kind, b"".join(m for m in messages if m))


def test_every_client_refusal_names_its_alert():
    p = _Double()
    c, s, hello, records = _flight(p)
    sh = wire.read_server_hello(records[0].fragment[4:])

    def answer(**change):
        fields = dict(
            legacy_version=sh.legacy_version,
            random=sh.random,
            session_id=sh.session_id,
            cipher_suite=sh.cipher_suite,
            compression=sh.compression,
            extensions=sh.extensions,
        )
        fields.update(change)
        return Record(22, 0x0303, wire.ServerHello(**fields).encode()).encode()

    def to_client(data: bytes, **kw):
        kw.setdefault("cipher_suites", (0x1301, 0x1303))
        fresh = _client(p, **kw)
        fresh.start()
        return _alert(lambda: fresh.receive(data))

    versions = (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS13))
    share = next(x for x in sh.extensions if x[0] == wire.KEY_SHARE)
    cases = {
        "a version not offered": (
            answer(extensions=[share, (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS12))]),
            "illegal_parameter",
        ),
        "a legacy_version other than 1.2": (answer(legacy_version=0x0304), "illegal_parameter"),
        "a suite not offered": (answer(cipher_suite=0x1304), "illegal_parameter"),
        "a suite this engine runs but the client did not offer": (
            answer(cipher_suite=0x1302),
            "illegal_parameter",
        ),
        "a compression method": (answer(compression=1), "illegal_parameter"),
        "a session id not echoed": (answer(session_id=b"\x01"), "illegal_parameter"),
        "no key share": (answer(extensions=[versions]), "missing_extension"),
        "a share for a group not shared": (
            answer(
                extensions=[
                    (
                        wire.KEY_SHARE,
                        wire.write_key_share_entry(wire.SECP256R1, b"\x04" + bytes(64)),
                    ),
                    versions,
                ]
            ),
            "illegal_parameter",
        ),
        "a low-order X25519 share": (
            answer(
                extensions=[
                    (wire.KEY_SHARE, wire.write_key_share_entry(wire.X25519, bytes(32))),
                    versions,
                ]
            ),
            "illegal_parameter",
        ),
        "a pre_shared_key not offered": (
            answer(extensions=[(wire.PRE_SHARED_KEY, wire.u16(0)), *sh.extensions]),
            "unsupported_extension",
        ),
        "a change_cipher_spec of 0x02": (
            records[0].encode() + b"\x14\x03\x03\x00\x01\x02",
            "unexpected_message",
        ),
        "two change_cipher_specs of 0x01 too many": (
            records[0].encode() + b"\x14\x03\x03\x00\x01\x01" * (engine.MAX_DUMMY_CCS + 1),
            "unexpected_message",
        ),
        "a plaintext record past 2^14": (
            b"\x16\x03\x03\x40\x01" + bytes(0x4001),
            "record_overflow",
        ),
        "an alert of three octets": (b"\x15\x03\x03\x00\x03\x02\x28\x00", "decode_error"),
        "a zero-length handshake fragment": (b"\x16\x03\x03\x00\x00", "unexpected_message"),
        "application data before any key": (
            b"\x17\x03\x03\x00\x20" + bytes(32),
            "unexpected_message",
        ),
        "a handshake message past the bound": (
            b"\x16\x03\x03\x00\x04\x02\x02\x00\x01",
            "decode_error",
        ),
        "a Finished first": (
            b"\x16\x03\x03\x00\x24\x14\x00\x00\x20" + bytes(32),
            "unexpected_message",
        ),
        "an alert between a message's fragments": (
            Record(22, 0x0303, records[0].fragment[:10]).encode() + b"\x15\x03\x03\x00\x02\x01\x00",
            "unexpected_message",
        ),
        "a message spanning the key change": (
            Record(22, 0x0303, records[0].fragment + b"\x08\x00").encode(),
            "unexpected_message",
        ),
    }
    for what, (data, alert) in cases.items():
        assert to_client(data) == alert, what

    def flight_case(change, alert, what, after=None, **kw):
        fresh = _client(p, **kw)
        fresh.start()
        server = engine.Server(_server_config(p))
        server.receive(fresh.data_to_send())
        rs = _records(server.data_to_send())
        fresh.receive(rs[0].encode())
        if after is not None:
            after(fresh)
        assert _alert(lambda: fresh.receive(_reseal(fresh, rs[1], change))) == alert, what

    def finished(m):
        return m[:-1] + bytes([m[-1] ^ 1]) if m[0] == wire.FINISHED else m

    def verify(m):
        return m[:-1] + bytes([m[-1] ^ 1]) if m[0] == wire.CERTIFICATE_VERIFY else m

    def empty_list(m):
        return wire.Certificate(b"", []).encode() if m[0] == wire.CERTIFICATE else m

    def with_context(m):
        if m[0] != wire.CERTIFICATE:
            return m
        cert = wire.read_certificate(m[4:])
        return wire.Certificate(b"\x01", cert.entries).encode()

    def unoffered(m):
        return (
            wire.encrypted_extensions([(wire.ALPN, wire.write_alpn([b"h2"]))]) if m[0] == 8 else m
        )

    def scheme(m):
        if m[0] != wire.CERTIFICATE_VERIFY:
            return m
        return wire.certificate_verify(wire.ECDSA_SECP256R1_SHA256, m[8:])

    def pkcs1(m):
        if m[0] != wire.CERTIFICATE_VERIFY:
            return m
        return wire.certificate_verify(wire.RSA_PKCS1_SHA256, m[8:])

    def early(m):
        return wire.encrypted_extensions([(wire.EARLY_DATA, b"")]) if m[0] == 8 else m

    def app_data(m):
        return m

    def narrowed(fresh):
        fresh.config.signature_algorithms = (wire.ECDSA_SECP256R1_SHA256,)

    flight_case(lambda m: m, "illegal_parameter", "a scheme not offered", after=narrowed)
    flight_case(finished, "decrypt_error", "a Finished that does not verify")
    flight_case(verify, "decrypt_error", "a CertificateVerify that does not verify")
    flight_case(empty_list, "decode_error", "an empty server certificate_list")
    flight_case(with_context, "illegal_parameter", "a server certificate with a context")
    flight_case(unoffered, "unsupported_extension", "an extension not offered, in EE")
    flight_case(early, "unsupported_extension", "early_data accepted, never offered")
    flight_case(scheme, "illegal_parameter", "a scheme that does not fit the key")
    flight_case(pkcs1, "illegal_parameter", "RSASSA-PKCS1-v1_5 in a CertificateVerify")
    # application data under a handshake key
    fresh = _client(p)
    fresh.start()
    server = engine.Server(_server_config(p))
    server.receive(fresh.data_to_send())
    rs = _records(server.data_to_send())
    fresh.receive(rs[0].encode())
    key, iv = fresh.schedule.traffic_keys(fresh.secrets["s hs traffic"])
    sneak = Protection(p, fresh.suite, key, iv).seal(wire.APPLICATION_DATA, b"early!")
    assert _alert(lambda: fresh.receive(sneak)) == "unexpected_message"
    # retries: twice, one that changes nothing, one for a group already shared
    c = _client(p, key_share_groups=())
    s = engine.Server(_server_config(p))
    c.start()
    s.receive(c.data_to_send())
    hrr = _records(s.data_to_send())[0]
    twice = _client(p, key_share_groups=())
    twice.start()
    assert _alert(lambda: twice.receive(hrr.encode() + hrr.encode())) == "unexpected_message"
    retry = wire.read_server_hello(hrr.fragment[4:])
    nothing = wire.ServerHello(
        retry.legacy_version, retry.random, retry.session_id, retry.cipher_suite, 0, [versions]
    )
    assert (
        to_client(Record(22, 0x0303, nothing.encode()).encode(), key_share_groups=())
        == "illegal_parameter"
    )
    shared = wire.ServerHello(
        retry.legacy_version,
        retry.random,
        retry.session_id,
        retry.cipher_suite,
        0,
        [(wire.KEY_SHARE, wire.u16(wire.X25519)), versions],
    )
    assert to_client(Record(22, 0x0303, shared.encode()).encode()) == "illegal_parameter"
    # a refused connection sends its alert and closes
    fresh = _client(p)
    fresh.start()
    fresh.data_to_send()
    assert _alert(lambda: fresh.receive(answer(cipher_suite=0x1304))) == "illegal_parameter"
    assert fresh.closed and fresh.data_to_send() == b"\x15\x03\x03\x00\x02\x02\x2f"
    # a closed connection reads nothing, not even octets that would be refused (§6.1)
    assert fresh.receive(b"\x19\x03\x03\x00\x01x") == []
    # a signature that does not verify over a transcript both sides agree on
    pki = _pki()
    liar = engine.Credential((pki["leaf"],), pki["key"], signer=lambda scheme, content: bytes(64))
    c = _client(p)
    s = engine.Server(_server_config(p, credentials=(liar,)))
    c.start()
    assert _alert(lambda: _pump(c, s)) == "decrypt_error" and not c.handshake_done


def test_every_server_refusal_names_its_alert():
    p = _Double()
    c = _client(p)
    c.start()
    hello = c.data_to_send()
    ch = wire.read_client_hello(hello[9:])

    def with_(exts=None, **change):
        fields = dict(
            legacy_version=ch.legacy_version,
            random=ch.random,
            session_id=ch.session_id,
            cipher_suites=ch.cipher_suites,
            compression=ch.compression,
            extensions=ch.extensions if exts is None else exts,
        )
        fields.update(change)
        return Record(22, 0x0303, wire.ClientHello(**fields).encode()).encode()

    def to_server(data: bytes, **kw):
        return _alert(lambda: engine.Server(_server_config(p, **kw)).receive(data))

    def drop(kind):
        return [(k, v) for k, v in ch.extensions if k != kind]

    def replace(kind, value):
        return [(k, value if k == kind else v) for k, v in ch.extensions]

    cases = {
        "no supported_versions": (with_(drop(wire.SUPPORTED_VERSIONS)), "protocol_version"),
        "supported_versions without 1.3": (
            with_(replace(wire.SUPPORTED_VERSIONS, wire.uints([wire.TLS12], 2, 2, 254))),
            "protocol_version",
        ),
        "an extension twice": (with_([*ch.extensions, ch.extensions[0]]), "illegal_parameter"),
        "a compression method": (with_(compression=b"\x01\x00"), "illegal_parameter"),
        "no suite in common": (with_(cipher_suites=[0x1304]), "handshake_failure"),
        "a share for a group not in supported_groups": (
            with_(replace(wire.SUPPORTED_GROUPS, wire.uints([wire.SECP256R1], 2, 2, 65535))),
            "illegal_parameter",
        ),
        "key_share without supported_groups": (
            with_(drop(wire.SUPPORTED_GROUPS)),
            "missing_extension",
        ),
        "no signature_algorithms": (with_(drop(wire.SIGNATURE_ALGORITHMS)), "missing_extension"),
        "a cookie nothing asked for": (
            with_([*ch.extensions, (wire.COOKIE, wire.opaque(b"c", 1, 65535))]),
            "illegal_parameter",
        ),
        "pre_shared_key not last": (
            with_(
                [
                    (wire.PRE_SHARED_KEY, wire.write_offered_psks([(b"t", 0)], [bytes(32)])),
                    *ch.extensions,
                ]
            ),
            "illegal_parameter",
        ),
        "pre_shared_key without its modes": (
            with_(
                drop(wire.PSK_KEY_EXCHANGE_MODES)
                + [(wire.PRE_SHARED_KEY, wire.write_offered_psks([(b"t", 0)], [bytes(32)]))]
            ),
            "missing_extension",
        ),
        "a change_cipher_spec before any ClientHello": (
            b"\x14\x03\x03\x00\x01\x01",
            "unexpected_message",
        ),
        "a Finished first": (
            b"\x16\x03\x03\x00\x24\x14\x00\x00\x20" + bytes(32),
            "unexpected_message",
        ),
        "a TLS 1.2 ClientHello without extensions": (
            Record(
                22,
                0x0301,
                b"\x01\x00\x00\x29\x03\x03" + bytes(32) + b"\x00\x00\x02\x13\x01\x01\x00",
            ).encode(),
            "protocol_version",
        ),
    }
    for what, (data, alert) in cases.items():
        assert to_server(data) == alert, what
    # a second ClientHello that is not the first, and a cookie that is not the one sent
    for kw, change, what in (
        ({}, lambda h: h.__setattr__("random", bytes(32)), "a different random"),
        (
            {"cookie": lambda h: b"mine"},
            lambda h: h.extensions.__setitem__(
                next(i for i, (k, _) in enumerate(h.extensions) if k == wire.COOKIE),
                (wire.COOKIE, wire.opaque(b"theirs", 1, 65535)),
            ),
            "a cookie not the one sent",
        ),
        ({}, lambda h: h.extensions.append((wire.EARLY_DATA, b"")), "early_data after a retry"),
    ):
        fresh = _client(p, key_share_groups=())
        fresh.start()
        server = engine.Server(_server_config(p, **kw))
        server.receive(fresh.data_to_send())
        fresh.receive(server.data_to_send())
        second = _records(fresh.data_to_send())[-1]
        hello2 = wire.read_client_hello(second.fragment[4:])
        change(hello2)
        data = Record(22, 0x0303, hello2.encode()).encode()
        assert (
            _alert(lambda server=server, data=data: server.receive(data)) == "illegal_parameter"
        ), what
    # no application protocol in common
    c = _client(p, alpn=(b"http/1.1",))
    c.start()
    offer = c.data_to_send()
    assert to_server(offer, alpn=(b"h2",)) == "no_application_protocol"
    # a PSK binder that does not verify
    store: dict = {}
    c = _client(p)
    s = engine.Server(_server_config(p, ticket_store=store))
    c.start()
    ce, _ = _pump(c, s)
    ticket = next(e.ticket for e in ce if isinstance(e, engine.TicketReceived))
    c = _client(p, ticket=ticket)
    c.start()
    resumed = c.data_to_send()
    flipped = resumed[:-1] + bytes([resumed[-1] ^ 1])
    assert to_server(flipped, ticket_store=store) == "decrypt_error"
    # a client Finished that does not verify
    c = _client(p)
    s = engine.Server(_server_config(p))
    c.start()
    s.receive(c.data_to_send())
    key, iv = s.schedule.traffic_keys(s.secrets["c hs traffic"])
    wrong = wire.handshake(wire.FINISHED, bytes(32))
    assert (
        _alert(lambda: s.receive(Protection(p, s.suite, key, iv).seal(22, wrong)))
        == "decrypt_error"
    )
    # a NewSessionTicket sent to a server
    c = _client(p)
    s = engine.Server(_server_config(p))
    c.start()
    _pump(c, s)
    nst = wire.NewSessionTicket(60, 0, b"", b"t", []).encode()
    sneak = c.write.seal(wire.HANDSHAKE, nst)
    assert _alert(lambda: s.receive(sneak)) == "unexpected_message"


# --- the gate and CI ----------------------------------------------------------------------------


def test_the_gate_reads_a_trace_and_pads_as_nss_does():
    if not os.path.isfile(_GATE):
        return  # the gate is the repository's, not the package's
    spec = importlib.util.spec_from_file_location("bcir_tls_gate", _GATE)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    text = (
        "3.  Simple 1-RTT Handshake\n\n"
        "   {client}  create an ephemeral x25519 key pair:\n\n"
        "      private key (4 octets):  01 02\n"
        "         03 04\n\n"
        "   {server}  send handshake record:\n\n"
        "      payload (2 octets):  0a 0b\n\n"
        "      complete record (0 octets):  (empty)\n\n"
        "8.  Security Considerations\n\n   {client}  not a step:\n"
    )
    steps = gate.parse(text)
    assert [(s["section"], s["actor"], s["action"]) for s in steps] == [
        (3, "client", "create an ephemeral x25519 key pair"),
        (3, "server", "send handshake record"),
    ]
    assert steps[0]["fields"] == [("private key", b"\x01\x02\x03\x04")]
    assert steps[1]["fields"] == [("payload", b"\x0a\x0b"), ("complete record", b"")]
    try:
        gate.parse(text.replace("(4 octets)", "(5 octets)"))
    except ValueError:
        pass
    else:
        raise AssertionError("a value of the wrong length was read")
    assert gate.nss_padding(255) is None and gate.nss_padding(512) is None
    assert gate.nss_padding(333) == 175 and gate.nss_padding(421) == 87
    script = gate.Script([b"ab", b"c"])
    assert script(2) == b"ab"
    try:
        script(2)
    except AssertionError:
        pass
    else:
        raise AssertionError("randomness of the wrong length was handed out")
    assert gate.TRACE_POLICY.rsa_min_bits == 1024
    from bcir.crypto.policy import DEFAULT_POLICY

    import dataclasses

    assert dataclasses.replace(gate.TRACE_POLICY, rsa_min_bits=2048) == DEFAULT_POLICY


def test_ci_runs_the_interop_gate():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci):
        return
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    job = text[text.index("  tls-interop:") :]
    end = job.find("\n  mlir-rail-validate:")
    job = job if end < 0 else job[:end]
    assert "tools/tls/interop.py --fetch build/tls-sources" in job
    assert "tools/tls/interop.py --run build/tls-sources" in job
    assert "--require-openssl" in job and "cryptography==50.0.1" in job
