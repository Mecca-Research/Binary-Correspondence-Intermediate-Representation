"""IF-23: TLS 1.3 (RFC 9846) as a sans-I/O engine.

The engine runs everywhere against a labeled test double (`_Double`): SHA-2 and HMAC from the
standard library, BCIR's own Ed25519, an RFC 7748 ladder held to the RFC's known answers, and a
keystream-and-HMAC stand-in for the AEAD. The double is for the state machine, the transcript,
the key schedule and the record framing, which are all real; where pyca/cryptography is
installed, the same handshakes also run over OpenSSL (`bcir.hosted.crypto.openssl`). RFC 8448's
traces, replayed octet for octet, and OpenSSL in both roles are `tools/tls/interop.py`'s.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import hmac
import importlib.util
import itertools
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
    """SHA-2 and HMAC from the standard library, BCIR's Ed25519, RFC 7748's ladder, and stand-ins
    for the AEADs (a SHA-256 keystream with an HMAC-SHA256 tag) and for P-256: for the engine, not
    for use."""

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
                "ecdh-p256",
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

    # a second group: the ladder again, in the form of P-256's points
    def _ecdh(self, alg, private, public):
        return _ladder(private, public[1:33])

    def _ecdh_public(self, alg, private):
        x = _ladder(private, (9).to_bytes(32, "little"))
        return b"\x04" + x + hashlib.sha256(x).digest()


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
    kw.setdefault("server_name", "server.example")
    kw.setdefault("trace", True)
    return engine.Client(engine.ClientConfig(p, **kw))


def _server_config(p, **kw):
    kw.setdefault("credentials", (_credential(),))
    kw.setdefault("groups", (wire.X25519,))
    kw.setdefault("trace", True)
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
        for octet in (0, 255):
            try:
                hello(octet)
            except TlsError as exc:  # it says what could not be drawn
                assert (exc.alert, exc.detail[:16]) == ("internal_error", "a key share for "), group
            else:
                assert group == wire.X25519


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


def test_extensions_are_held_to_the_messages_the_standard_allows():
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


#: RFC 9846 §4.3's table, by the code points of IANA's registry
_TABLE = """0 CH EE CR; 1 CH EE; 5 CH CR CT; 10 CH EE; 13 CH CR; 14 CH EE; 15 CH EE; 16 CH EE; 18 CH CR CT;
    19 CH EE; 20 CH EE; 21 CH; 28 CH EE; 41 CH SH; 42 CH EE NST; 43 CH SH HRR; 44 CH HRR; 45 CH;
    47 CH CR; 48 CR; 49 CH; 50 CH CR; 51 CH SH HRR"""


def test_each_message_takes_its_extensions_in_their_bounds():
    """§4.2.2 to §4.2.4, §4.4 to §4.7.1: which extensions a message may carry, and how few and how many octets of them."""

    def client_hello(exts: bytes) -> str:
        head = b"\x03\x03" + bytes(32) + b"\x00" + b"\x00\x02\x13\x01" + b"\x01\x00"
        return _alert(lambda: wire.read_client_hello(head + exts))

    def server_hello(exts: bytes, random: bytes = bytes(32)) -> str:
        head = b"\x03\x03" + random + b"\x00" + b"\x13\x01" + b"\x00"
        return _alert(lambda: wire.read_server_hello(head + exts))

    readers = {
        "CH": client_hello,
        "SH": server_hello,
        "HRR": lambda exts: server_hello(exts, wire.HRR_RANDOM),
        "EE": lambda exts: _alert(lambda: wire.read_encrypted_extensions(exts)),
        "CR": lambda exts: _alert(lambda: wire.read_certificate_request(b"\x00" + exts)),
        "CT": lambda exts: _alert(
            lambda: wire.read_certificate(
                b"\x00" + wire.u24(len(exts) + 4) + b"\x00\x00\x01c" + exts
            )
        ),
        "NST": lambda exts: _alert(
            lambda: wire.read_new_session_ticket(bytes(8) + b"\x00" + b"\x00\x01t" + exts)
        ),
    }
    table = {int(row.split()[0]): set(row.split()[1:]) for row in _TABLE.split(";")}
    assert table == wire.WHERE
    versions = (wire.SUPPORTED_VERSIONS, b"\x03\x04")  # without it a ServerHello is TLS 1.2's
    for message, read in readers.items():
        hello = {"CH": [(0xFFAA, b"pad")], "SH": [versions], "HRR": [versions]}.get(message, [])
        for kind in (*range(60), 0xFF01):
            data = {wire.SUPPORTED_VERSIONS: versions[1]}.get(kind, b"")
            exts = [*(e for e in hello if e[0] != kind), (kind, data)]
            told = "accepted" if message in table.get(kind, {message}) else "illegal_parameter"
            assert read(wire.write_extensions(exts, 0, 65535)) == told, (message, kind)
            twice = wire.write_extensions([*exts, (kind, data)], 0, 65535)
            assert read(twice) == "illegal_parameter", (message, kind)
    # the fewest octets: none; 7 of a ClientHello; 6 of a ServerHello, whose legacy version says the rest
    unknown = lambda size: wire.write_extensions([(0xFFAA, bytes(size))], 0, 65535)  # noqa: E731
    for message in ("EE", "CR", "CT", "NST"):
        assert readers[message](b"\x00\x00") == readers[message](unknown(0)) == "accepted", message
        assert readers[message](b"") == readers[message](b"\x00\x01") == "decode_error", message
    assert [client_hello(unknown(n)) for n in (3, 2, 0)] == ["accepted", *["decode_error"] * 2]
    assert client_hello(b"\x00\x00") == "decode_error"
    assert server_hello(b"\x00\x05\x00\x2b\x00\x01\x03") == "decode_error"
    # the most: 2^16 - 1 of each
    for message in ("CH", "EE", "CR", "CT", "NST"):
        assert readers[message](unknown(65535 - 4)) == "accepted", message
    full = wire.write_extensions([versions, (0xFFAA, bytes(65535 - 6 - 4))], 0, 65535)
    assert server_hello(full) == "accepted"
    assert server_hello(b"\x00\x00") == "protocol_version"  # TLS 1.2's, see below
    assert server_hello(wire.write_extensions([versions], 0, 65535)) == "accepted"
    # one of TLS 1.2: by its version, unless its random tells that both sides know better (§4.2.3)
    for random, told in (
        (bytes(32), "protocol_version"),
        (bytes(24) + wire.DOWNGRADE_TLS12, "illegal_parameter"),
        (bytes(24) + wire.DOWNGRADE_TLS11, "illegal_parameter"),
        (wire.DOWNGRADE_TLS12 + bytes(24), "protocol_version"),
    ):
        for exts in (b"", b"\x00\x00", unknown(2)):
            assert server_hello(exts, random) == told, (random, exts)
    assert _alert(lambda: wire.named_groups(b"\x00\x04\x00\x1d\x00\x1d")) == "illegal_parameter"
    assert _alert(lambda: wire.named_groups(b"\x00\x00")) == "decode_error"
    assert wire.named_groups(b"\x00\x04\x00\x1d\x00\x17") == [wire.X25519, wire.SECP256R1]
    assert wire.ALERTS["general_error"] == 117 and len(set(wire.ALERTS.values())) == len(
        wire.ALERTS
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
        # HKDF-Expand-Label's info is RFC 9846 §7.1's: length, "tls13 " + label, context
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
        # no certificate came, and the server is still whom the first handshake's certificate names
        assert _done(ce).peer_chain == c.peer_chain == (_pki()["leaf"],)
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
        # rejected early data is skipped only up to a bound (§4.3.10)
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
        stranger = dataclasses.replace(fresh, ticket=b"stranger", psk=bytes(32))
        c = _client(p, ticket=stranger)
        s = engine.Server(server)
        c.start()
        assert c.psk_offered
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
        assert [e.requested for e in se if isinstance(e, engine.KeyUpdated)] == [True] and not ce
        assert c.write_secret != before[0] and s.write_secret == before[1]
        s.send(b"after")
        assert c.receive(s.data_to_send()) == [
            engine.KeyUpdated(False),
            engine.ApplicationData(b"after"),
        ]
        assert s.write_secret != before[1]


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


def _reseal(c, flight: Record, change, label: str = "s hs traffic") -> bytes:
    """A flight to `c`, opened with its writer's handshake key, changed, sealed again."""
    key, iv = c.schedule.traffic_keys(c.secrets[label])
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
        "a legacy_version other than 1.2": (answer(legacy_version=0x0304), "protocol_version"),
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
        fresh.schemes = (wire.ECDSA_SECP256R1_SHA256,)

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
        "a legacy_version of TLS 1.3": (with_(legacy_version=wire.TLS13), "protocol_version"),
        "a legacy_version of TLS 1.1": (with_(legacy_version=0x0302), "protocol_version"),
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


# --- a connection over its life (RFC 9846) --------------------------------------------------------


def _joined(p=None, client=None, server=None):
    """A client and a server after their handshake, and the events of each."""
    p = p or _Double()
    c, s = _client(p, **(client or {})), engine.Server(_server_config(p, **(server or {})))
    c.start()
    ce, se = _pump(c, s)
    return c, s, ce, se


def _tickets(events) -> list:
    return [e.ticket for e in events if isinstance(e, engine.TicketReceived)]


def _data(events) -> list:
    return [e.data for e in events if isinstance(e, engine.ApplicationData)]


def test_a_key_protects_the_records_that_its_cipher_allows_and_no_more():
    """§5.5: one AES-GCM key protects 2^24.5 records. Before a sender goes past that it updates the key, by the last of
    them; what comes is held to the sequence numbers alone."""
    allowed = {suite.aead: suite.records for suite in schedule.SUITES.values()}
    assert allowed == {
        "aes-128-gcm": int(2**24.5),
        "aes-256-gcm": int(2**24.5),
        "chacha20-poly1305": 2**64 - 1,
    }
    p = _Double()
    for code, suite in schedule.SUITES.items():
        c, s, _, _ = _joined(p, {"cipher_suites": (code,)})
        key = c.write
        key.sequence = s.read.sequence = suite.records - 3
        sent, came = [], []
        for n in range(4):
            c.send(bytes([n]))
            octets = c.data_to_send()
            sent.append(len(_records(octets)))
            came += s.receive(octets)
        assert sent == [1, 1, 2, 1] and key.left == 0 and c.write.sequence == 2, suite.name
        assert _data(came) == [b"\0", b"\1", b"\2", b"\3"]
        assert came[2] == engine.KeyUpdated(False)
        assert _alert(lambda key=key: key.seal(wire.APPLICATION_DATA, b"")) == "internal_error"
    # one write that takes more records than a key has left; and an alert always has one
    c, s, _, _ = _joined(p)
    c.write.sequence = s.read.sequence = c.write.suite.records - 2
    c.send(bytes(range(256)) * 160)
    octets = c.data_to_send()
    assert [len(r.fragment) for r in _records(octets)] == [16401, 22, 16401, 8209]
    assert b"".join(_data(s.receive(octets))) == bytes(range(256)) * 160
    c.write.sequence = s.read.sequence = c.write.suite.records - 1
    c.close()
    assert s.receive(c.data_to_send()) == [engine.Closed()]
    # a flight that does not fit, where no key can be updated yet, and where no more updates may come
    for epoch, updates in (("handshake", 0), ("early", 0), ("application", engine.MAX_KEY_UPDATES)):
        c, s, _, _ = _joined(p)
        c.write_epoch, c.updates = epoch, updates
        c.write.sequence = c.write.suite.records - 1
        assert _alert(lambda c=c: c.send(b"x")) == "internal_error" and c.closed, epoch
        assert len(_records(c.data_to_send())) == 1, epoch  # the alert
    # a receiver does not hold a sender to the limit (§5.5), only to the sequence numbers (§5.3)
    suite = schedule.SUITES[0x1301]
    longer = dataclasses.replace(suite, records=1 << 65)
    for sequence, told in (
        (suite.records, "accepted"),
        (2**64 - 2, "accepted"),
        (2**64 - 1, "internal_error"),
    ):
        sealer, opener = (Protection(p, x, bytes(16), bytes(12)) for x in (longer, suite))
        opener.sequence = sequence
        sealer.sequence = min(sequence, 2**64 - 2)
        record = _records(sealer.seal(wire.APPLICATION_DATA, b"late"))[0]
        assert _alert(lambda o=opener, r=record: o.open(r)) == told, sequence
    sealer.sequence = 2**64 - 1
    assert _alert(lambda: sealer.seal(wire.APPLICATION_DATA, b"")) == "internal_error"


def test_a_key_update_is_asked_for_once_and_answered_once():
    """§4.7.3: no second request before the peer's next KeyUpdate; one answer, which asks nothing, before the next
    application data, however many requests came; and never more than 2^48 - 1 updates."""
    c, s, _, _ = _joined()
    for _ in range(3):
        c.key_update()
    assert s.receive(c.data_to_send()) == [
        engine.KeyUpdated(True),
        engine.KeyUpdated(False),
        engine.KeyUpdated(False),
    ]
    assert s.data_to_send() == b""  # nothing before there are data
    s.send(b"one")
    assert c.receive(s.data_to_send()) == [
        engine.KeyUpdated(False),
        engine.ApplicationData(b"one"),
    ]
    c.key_update()
    assert s.receive(c.data_to_send()) == [engine.KeyUpdated(True)]
    # a request of its own is not the answer that it owes
    s.key_update()
    assert c.receive(s.data_to_send()) == [engine.KeyUpdated(False), engine.KeyUpdated(True)]
    # requests that cross are each answered
    c, s, _, _ = _joined()
    c.key_update()
    s.key_update()
    ours, theirs = c.data_to_send(), s.data_to_send()
    assert c.receive(theirs) == s.receive(ours) == [engine.KeyUpdated(True)]
    c.send(b"c")
    s.send(b"s")
    assert s.receive(c.data_to_send()) == [engine.KeyUpdated(False), engine.ApplicationData(b"c")]
    assert c.receive(s.data_to_send()) == [engine.KeyUpdated(False), engine.ApplicationData(b"s")]
    # an update that asks nothing is not answered
    c.key_update(False)
    assert s.receive(c.data_to_send()) == [engine.KeyUpdated(False)] and not s.update_owed
    # five requests from a peer that does not keep to the rule: one answer
    c, s, _, _ = _joined()
    for _ in range(5):
        c._step(True)
    s.receive(c.data_to_send())
    s.send(b"once")
    assert c.receive(s.data_to_send()) == [
        engine.KeyUpdated(False),
        engine.ApplicationData(b"once"),
    ]
    # at the last update: a request that comes is left, one asked for here is refused, and data still go
    for left in (0, 1):
        c, s, _, _ = _joined()
        c.key_update()
        s.receive(c.data_to_send())
        s.updates = engine.MAX_KEY_UPDATES - left
        assert _alert(s.key_update) == "internal_error" and not s.closed
        s.send(b"on")
        answer = [engine.KeyUpdated(False)] if left else []
        assert c.receive(s.data_to_send()) == [*answer, engine.ApplicationData(b"on")]
    assert engine.MAX_KEY_UPDATES == 2**48 - 1
    # before the handshake is done there is none to send, and one that comes is refused
    c = _client(_Double())
    assert _alert(c.key_update) == "internal_error" and not c.closed
    c, s, _, _ = _flight(_Double())
    c.start = None
    key, iv = s.schedule.traffic_keys(s.secrets["c hs traffic"])
    sneak = Protection(s.p, s.suite, key, iv).seal(wire.HANDSHAKE, wire.key_update(False))
    assert _alert(lambda: s.receive(sneak)) == "unexpected_message"


def test_each_direction_closes_by_itself():
    """§6.1: after close_notify a side sends nothing more, and reads on until the other's; an alert that is no closure
    ends both directions."""
    c, s, _, _ = _joined()
    c.close()
    c.close()  # once is enough
    assert s.receive(c.data_to_send()) == [engine.Closed()] and not s.closed
    s.send(b"still talking")
    assert _data(c.receive(s.data_to_send())) == [b"still talking"]
    for more in (lambda: c.send(b"x"), c.key_update):
        assert _alert(more) == "internal_error" and not c.closed and c.data_to_send() == b""
    s.close()
    assert c.receive(s.data_to_send()) == [engine.Closed()] and c.closed and s.closed
    assert c.read is c.write is s.read is s.write is None
    assert c.exporter(b"label", b"", 32) == s.exporter(b"label", b"", 32)
    # what is refused after a close_notify is refused in silence
    c, s, _, _ = _joined()
    c.close()
    c.data_to_send()
    assert _alert(lambda: c.receive(b"\x17\x03\x03\x00\x20" + bytes(32))) == "bad_record_mac"
    assert c.closed and c.data_to_send() == b""
    # a close within the handshake gives it up; one before it says nothing
    c = _client(_Double())
    c.start()
    c.data_to_send()
    c.close()
    assert c.closed and c.data_to_send() == b"\x15\x03\x03\x00\x02\x01\x00" and not c.shares
    c = _client(_Double())
    c.close()
    assert c.closed and c.data_to_send() == b"" and _alert(c.start) == "internal_error"
    # user_canceled is no end; every other alert is, whatever its level (§6), and one of no octets is refused (§5.4)
    for body, name in ((b"\x01\x5a", "user_canceled"), (b"\x01\x28", "handshake_failure"),
                       (b"\x02\xff", "alert 255"), (b"\x02\x75", "general_error")):  # fmt: skip
        c, s, _, _ = _joined()
        assert s.receive(c.write.seal(wire.ALERT, body)) == [engine.AlertReceived(name)]
        assert s.closed == (name != "user_canceled") == (not s.secrets), name
        assert s.data_to_send() == b""
    for body, told in ((b"", "unexpected_message"), (b"\x01", "decode_error")):
        c, s, _, _ = _joined()
        assert _alert(lambda c=c, s=s, b=body: s.receive(c.write.seal(wire.ALERT, b))) == told
        plain = _client(_Double())
        plain.start()
        data = Record(wire.ALERT, 0x0303, body).encode()
        assert _alert(lambda plain=plain, data=data: plain.receive(data)) == told


def test_a_failed_connection_keeps_no_secret_and_no_ticket():
    """§6: the secrets and keys of a connection that failed are forgotten, and its tickets are void on both sides."""

    def kept(conn) -> list:
        names = ("read", "write", "schedule", "read_secret", "write_secret", "c_hs", "s_hs", "c_ap",
                 "secrets", "shares", "resumption", "ticket", "early_data")  # fmt: skip
        return [name for name in names if getattr(conn, name, None)]

    junk = b"\x17\x03\x03\x00\x20" + bytes(32)
    store: dict = {}
    c, s, ce, _ = _joined(server={"ticket_store": store, "tickets": 2})
    held = _tickets(ce)
    # nothing that is done with stays, even while the connection stands (§7.1)
    assert kept(c) == ["read", "write", "schedule", "read_secret", "write_secret", "secrets", "resumption"]  # fmt: skip
    assert kept(s) == ["read", "write", "schedule", "read_secret", "write_secret", "secrets"]
    assert c.schedule.main is c.schedule.early is c.schedule.handshake_secret is None
    assert s.schedule.main is s.schedule.early is s.schedule.handshake_secret is None
    assert len(store) == len(held) == 2 and all(t.lifetime for t in held)
    assert _alert(lambda: s.receive(junk)) == "bad_record_mac" and not kept(s) and not store
    assert c.receive(s.data_to_send()) == [engine.AlertReceived("bad_record_mac")] and not kept(c)
    assert [t.lifetime for t in held] == [0, 0]
    assert _alert(lambda: c.exporter(b"label", b"", 32)) == "internal_error"
    again = _client(_Double(), ticket=held[0])
    again.start()
    assert not again.psk_offered
    # one that closes keeps its tickets; one that fails within the handshake keeps nothing either
    c, s, ce, _ = _joined(server={"ticket_store": store})
    c.close()
    s.receive(c.data_to_send())
    s.close()
    c.receive(s.data_to_send())
    assert c.closed and s.closed and len(store) == 1 and _tickets(ce)[0].lifetime
    c = _client(_Double(), ticket=_tickets(ce)[0])
    c.start()
    assert kept(c) == ["secrets", "shares", "ticket"]
    assert _alert(lambda: c.receive(b"\x16\x03\x03\x00\x00")) == "unexpected_message" and not kept(
        c
    )
    # with the server's flight out, the secrets of the keys to come are there, and go
    c, s = _client(_Double()), engine.Server(_server_config(_Double()))
    c.start()
    s.receive(c.data_to_send())
    c.receive(_records(s.data_to_send())[0].encode())
    assert {"c_hs", "c_ap"} <= set(kept(s)) and {"c_hs", "s_hs"} <= set(kept(c))
    for conn in (c, s):
        assert _alert(lambda conn=conn: conn.receive(junk)) == "bad_record_mac" and not kept(conn)

    # a start that fails behind its ClientHello sends nothing of it
    class NoSeal(_Double):
        def _seal(self, alg, key, nonce, aad, plaintext):
            raise CryptoError("unavailable", "no more")

    _, _, ce, _ = _joined(server={"max_early_data": 100})
    c = _client(NoSeal(), ticket=_tickets(ce)[0])
    assert _alert(lambda: c.start(b"early")) == "internal_error"
    assert c.closed and c.data_to_send() == b"" and not kept(c)
    # a client remembers the newest of a server's tickets alone
    c, _, ce, _ = _joined(server={"tickets": engine.MAX_TICKETS_KNOWN + 3})
    assert len(_tickets(ce)) == len(c.given) + 3 == engine.MAX_TICKETS_KNOWN + 3
    # a trace is kept only where it is asked for
    c, s, _, _ = _joined(client={"trace": False}, server={"trace": False})
    assert c.secrets == s.secrets == {}


def test_the_exporter_gives_what_hkdf_can():
    """RFC 5869 §2.3 through §7.5: 1 to 255 digests, and only after the handshake."""
    for code, size in ((0x1301, 32), (0x1302, 48)):
        c, s, _, _ = _joined(client={"cipher_suites": (code,)})
        for length in (1, 255 * size):
            made = c.exporter(b"label", b"context", length)
            assert len(made) == length and made == s.exporter(b"label", b"context", length)
        for length in (0, -1, 255 * size + 1):
            assert _alert(lambda c=c, n=length: c.exporter(b"label", b"", n)) == "internal_error"
            assert not c.closed
    c = _client(_Double())
    assert _alert(lambda: c.exporter(b"label", b"", 32)) == "internal_error"


# --- resumption -----------------------------------------------------------------------------------

_WEEK_MS = 604_800_000


def test_a_ticket_is_offered_where_it_was_given_and_while_it_lives():
    """§4.7.1: to the server of that name, under its suite, within its lifetime and seven days of the handshake that a
    certificate authenticated, and only while the client would still accept that certificate."""
    p, pki = _Double(), _pki()
    ticket = _tickets(_joined(p)[2])[0]
    came = ticket.received_ms
    assert (ticket.server_name, ticket.peer_chain) == ("server.example", (pki["leaf"],))
    assert ticket.established_ms <= came

    def offered(what=ticket, at=came, **kw) -> bool:
        c = _client(p, ticket=what, clock=lambda: at, **kw)
        c.start()
        sent = wire.read_client_hello(c.data_to_send()[9:]).ext(wire.PRE_SHARED_KEY) is not None
        assert sent == c.psk_offered
        return sent

    assert offered()
    later = engine.PkixVerifier([pki["root"]], [p], when=pki["now"] + datetime.timedelta(days=60))
    assert not offered(server_name="other.example") and not offered(server_name="server.example.")
    assert not offered(cipher_suites=(0x1302, 0x1303)) and not offered(verifier=later)
    for change in ({"peer_chain": ()}, {"lifetime": 0}, {"peer_chain": (pki["client"],)}):
        assert not offered(dataclasses.replace(ticket, **change)), change
    assert offered(at=came + 7_199_999) and not offered(at=came + 7_200_000)
    # seven days: of the ticket at most, and from the handshake that the certificate stood in
    long = dataclasses.replace(ticket, lifetime=604_800, established_ms=None)
    assert offered(long, came + _WEEK_MS - 1) and not offered(long, came + _WEEK_MS)
    for ago, told in ((_WEEK_MS - 1, True), (_WEEK_MS, False)):
        assert offered(dataclasses.replace(ticket, established_ms=came - ago)) == told
    # early data that no ticket carries are refused before anything goes out
    c = _client(
        p, ticket=dataclasses.replace(ticket, max_early_data=9), server_name="other.example"
    )
    assert _alert(lambda: c.start(early_data=b"x")) == "internal_error"
    assert c.closed and c.data_to_send() == b""
    # a ticket of lifetime 0 is dropped as it comes, and one without early data says so
    c, s, _, _ = _joined(p)
    for lifetime, seen in ((0, 0), (5, 1)):
        nst = wire.NewSessionTicket(lifetime, 1, b"\x07", b"t", []).encode()
        got = _tickets(c.receive(s.write.seal(wire.HANDSHAKE, nst)))
        assert len(got) == seen and all(t.max_early_data == 0 for t in got)


def test_the_chain_of_resumptions_ends_seven_days_after_a_certificate():
    """§4.7.1's bound on what one certificate vouches for: a ticket given on a resumption lives no longer than what is left
    of the first handshake's seven days, on both sides."""
    p, store = _Double(), {}
    begun = 1_900_000_000_000
    at = [begun]
    timed = {"clock": lambda: at[0]}
    server = {"ticket_store": store, "ticket_lifetime": 604_800, **timed}
    ticket = _tickets(_joined(p, timed, server)[2])[0]
    assert (ticket.lifetime, ticket.established_ms) == (604_800, begun)
    at[0] = begun + _WEEK_MS - 100_500  # in the seventh day
    _, _, ce, se = _joined(p, {"ticket": ticket, **timed}, server)
    second = _tickets(ce)[0]
    assert _done(ce).resumed and _done(se).resumed
    assert (second.lifetime, second.established_ms, second.received_ms) == (100, begun, at[0])
    # its last second: resumed, and given no other
    at[0] = begun + _WEEK_MS - 1_000
    c, _, ce, _ = _joined(p, {"ticket": second, **timed}, server)
    assert _done(ce).resumed and [t.lifetime for t in _tickets(ce)] == [1]
    at[0] = begun + _WEEK_MS - 600
    third = dataclasses.replace(second, lifetime=200)
    store[second.ticket].lifetime = 200
    known = set(store)
    _, _, ce, _ = _joined(p, {"ticket": third, **timed}, server)
    assert _done(ce).resumed and not _tickets(ce) and set(store) == known
    # a client that offers one after that is not believed
    at[0] = begun + _WEEK_MS
    _, _, ce, se = _joined(p, {"ticket": dataclasses.replace(third, established_ms=at[0]), **timed}, server)  # fmt: skip
    assert not _done(ce).resumed and not _done(se).resumed
    # nor one past the lifetime that the server gave
    at[0] = begun
    given = _tickets(_joined(p, timed, {**server, "ticket_lifetime": 10})[2])[0]
    at[0] = begun + 10_000
    _, _, ce, _ = _joined(p, {"ticket": dataclasses.replace(given, lifetime=99), **timed}, server)
    assert not _done(ce).resumed


def test_a_session_is_resumed_as_the_server_would_authenticate_its_client_now():
    """A resumption says whose the client is by the certificate of the first handshake: where the server requires one, a
    session without is not resumed, and one with is while the verifier accepts it."""
    p, pki, store = _Double(), _pki(), {}

    def verifier(days: int = 0):
        when = pki["now"] + datetime.timedelta(days=days)
        return engine.PkixVerifier([pki["root"]], [p], when=when, purpose="client")

    cred = engine.Credential((pki["client"],), pki["client_key"])
    asks = {
        "ticket_store": store,
        "require_client_certificate": True,
        "client_verifier": verifier(),
    }
    anonymous = _tickets(_joined(p, {"credential": cred}, {"ticket_store": store})[2])[0]
    _, _, ce, se = _joined(p, {"credential": cred, "ticket": anonymous}, asks)
    assert not _done(ce).resumed and _done(se).peer_chain == (pki["client"],)
    known = _tickets(ce)[0]
    s = engine.Server(_server_config(p, **asks))
    c = _client(p, ticket=anonymous)
    c.start()
    assert _alert(lambda: _pump(c, s)) == "certificate_required"
    for change, resumed in (
        ({}, True),
        ({"require_client_certificate": False}, True),
        ({"client_verifier": verifier(60)}, False),
        ({"client_verifier": None, "require_client_certificate": False}, False),
    ):
        config = {**asks, **change}
        c = _client(p, credential=cred, ticket=known)
        s = engine.Server(_server_config(p, **config))
        c.start()
        if config["require_client_certificate"] and not resumed:
            assert _alert(lambda c=c, s=s: _pump(c, s)) == "certificate_expired", change
            continue
        ce, se = _pump(c, s)
        assert _done(ce).resumed == _done(se).resumed == resumed, change
        assert _done(se).peer_chain == ((pki["client"],) if resumed else ()), change


def test_a_store_of_tickets_is_bounded_and_drops_what_is_over():
    p, store, at = _Double(), {}, [1_900_000_000_000]
    server = {"ticket_store": store, "tickets": 2, "max_tickets": 5, "clock": lambda: at[0]}
    timed = {"clock": lambda: at[0]}
    given = []
    for _ in range(4):
        given += _tickets(_joined(p, timed, server)[2])
    assert [t.ticket for t in given[-5:]] == list(store) and len(given) == 8
    at[0] += 7_200_000 - 1
    _joined(p, timed, {**server, "tickets": 1, "max_tickets": 100})
    assert len(store) == 6
    at[0] += 1
    _joined(p, timed, {**server, "tickets": 1, "max_tickets": 100})
    assert len(store) == 2  # the five of two hours ago went


# --- what is offered, and what is answered ---------------------------------------------------------


def _put(hello: wire.ClientHello, kind: int, value: bytes | None) -> None:
    """An extension of a ClientHello given another value, added before the others, or (None) taken out."""
    kinds = [k for k, _ in hello.extensions]
    if kind not in kinds:
        hello.extensions.insert(0, (kind, value))
    elif value is None:
        del hello.extensions[kinds.index(kind)]
    else:
        hello.extensions[kinds.index(kind)] = (kind, value)


def _rewritten(octets: bytes, change, ticket=None) -> bytes:
    """The ClientHello of a record after `change`, its last binder made good again for `ticket`."""
    hello = wire.read_client_hello(octets[9:])
    change(hello)
    raw = hello.encode()
    if ticket is not None:
        p, suite = _Double(), schedule.SUITES[ticket.suite]
        keys = schedule.KeySchedule(p, suite, ticket.psk)
        size, key = suite.hash_size, keys.binder_key(external=False)
        binders = wire.offered_psks(hello.ext(wire.PRE_SHARED_KEY)).binders_size
        raw = raw[:-size] + keys.finished(key, p.digest(suite.hash, raw[:-binders]))
    return Record(wire.HANDSHAKE, 0x0301, raw).encode()


def _hello(**kw) -> wire.ClientHello:
    c = _client(kw.pop("p", None) or _Double(), **kw)
    c.start()
    return wire.read_client_hello(c.data_to_send()[9:])


def _codes(data: bytes) -> list:
    return wire.Reader(data, "codes").uints(2, 2, 65535, "codes")


def test_only_what_the_engine_and_its_provider_run_is_offered():
    """§9.3: a side offers, and a server asks for, what it can go on with; each thing once (§4.3.7)."""
    p = _Double()
    hello = _hello(groups=None, key_share_groups=None)
    assert hello.cipher_suites == [0x1301, 0x1302, 0x1303]
    assert _codes(hello.ext(wire.SUPPORTED_GROUPS)) == [wire.X25519, wire.SECP256R1]
    assert _codes(hello.ext(wire.SIGNATURE_ALGORITHMS)) == [wire.ED25519]
    assert [g for g, _ in wire.key_shares(hello.ext(wire.KEY_SHARE))] == [wire.X25519]

    class Few(_Double):
        def algorithms(self):
            return super().algorithms() - {"aes-128-gcm", "hkdf-sha384", "x25519"}

    few = _hello(p=Few(), groups=None, key_share_groups=None)
    assert few.cipher_suites == [0x1303]
    assert _codes(few.ext(wire.SUPPORTED_GROUPS)) == [wire.SECP256R1]

    class NoCurve(_Double):
        def algorithms(self):
            return super().algorithms() - {"x25519", "ecdh-p256"}

    x, p256 = wire.X25519, wire.SECP256R1
    wrong = [
        (p, {"cipher_suites": (0x1301, 0x1304)}),
        (Few(), {"cipher_suites": (0x1301, 0x1303)}),
        (p, {"cipher_suites": ()}),
        (p, {"cipher_suites": (0x1301, 0x1301)}),
        (p, {"groups": (x, wire.SECP384R1)}),
        (p, {"groups": ()}),
        (p, {"groups": (x, x)}),
        (NoCurve(), {"groups": None}),
        (p, {"signature_algorithms": (wire.ED25519, wire.ECDSA_SECP256R1_SHA256)}),
        (p, {"signature_algorithms": ()}),
        (p, {"signature_algorithms": (wire.ED25519, wire.ED25519)}),
        (p, {"record_size_limit": 63}),
        (p, {"record_size_limit": (1 << 14) + 2}),
    ]
    for provider, given in wrong:
        c = _client(provider, **{"key_share_groups": None, **given})
        assert _alert(c.start) == "internal_error" and c.data_to_send() == b"", given
        config = _server_config(provider, **given)
        assert _alert(lambda config=config: engine.Server(config)) == "internal_error", given
    for given in ({"key_share_groups": (p256,)}, {"key_share_groups": (x, x)}):
        c = _client(p, **given)
        assert _alert(c.start) == "internal_error" and c.data_to_send() == b"", given
    # what a trace offers and nobody here runs is sent as it stands, where that is asked for
    traced = {"cipher_suites": (0x1304, 0x1301), "groups": (0x001E, x), "advertise_unsupported": True,
              "signature_algorithms": (0x0808, wire.ED25519)}  # fmt: skip
    hello = _hello(**traced)
    assert hello.cipher_suites == [0x1304, 0x1301]
    assert _codes(hello.ext(wire.SUPPORTED_GROUPS)) == [0x001E, x]
    assert _codes(hello.ext(wire.SIGNATURE_ALGORITHMS)) == [0x0808, wire.ED25519]
    c, s, ce, _ = _joined(p, traced, traced)
    assert (_done(ce).suite, _done(ce).group) == ("TLS_AES_128_GCM_SHA256", "x25519")
    # the bounds of record_size_limit themselves are fine
    for limit in (64, (1 << 14) + 1):
        assert wire.record_size_limit(_hello(record_size_limit=limit).ext(wire.RECORD_SIZE_LIMIT))


def test_a_client_hello_has_what_it_needs_before_it_is_answered():
    """§9.2, §4.3.7, §4.3.8: what is missing or twice there is refused, and never by way of a HelloRetryRequest."""
    p, store = _Double(), {}
    x, p256 = wire.X25519, wire.SECP256R1
    both = {"groups": (x, p256)}
    names = {"supported_groups": wire.SUPPORTED_GROUPS, "key_share": wire.KEY_SHARE,
             "signature_algorithms": wire.SIGNATURE_ALGORITHMS}  # fmt: skip

    def without(*kinds):
        return lambda h: [_put(h, names[kind], None) for kind in kinds]

    def put(kind, value):
        return lambda h: _put(h, names[kind], value)

    def shares(*groups):
        points = {x: bytes([9]) + bytes(31), p256: b"\x04" + bytes(64)}
        entries = b"".join(wire.write_key_share_entry(g, points[g]) for g in groups)
        return wire.opaque(entries, 0, 65535)

    def answered(change, ticket=None, server=None, **kw):
        c = _client(p, **{**both, "key_share_groups": (), "ticket": ticket, **kw})
        c.start()
        octets = _rewritten(c.data_to_send(), change, ticket)
        s = engine.Server(_server_config(p, **{**both, "ticket_store": store, **(server or {})}))
        told = _alert(lambda: s.receive(octets))
        first = _records(s.data_to_send())[0]
        if told != "accepted":
            assert first == Record(wire.ALERT, 0x0303, bytes([2, wire.ALERTS[told]])), told
        return told

    ticket = _tickets(_joined(p, both, {**both, "ticket_store": store})[2])[0]
    assert answered(lambda h: None) == "accepted"
    for change, told in (
        (without("signature_algorithms"), "missing_extension"),
        # before what the two sides have in common
        (
            lambda h: (without("signature_algorithms")(h), setattr(h, "cipher_suites", [0x1304])),
            "missing_extension",
        ),
        (lambda h: setattr(h, "cipher_suites", [0x1304]), "handshake_failure"),
        (without("supported_groups", "key_share"), "missing_extension"),
        (without("supported_groups"), "missing_extension"),
        (without("key_share"), "missing_extension"),
        (put("supported_groups", wire.uints([x, p256, x], 2, 2, 65535)), "illegal_parameter"),
        (put("key_share", shares(x, p256)), "accepted"),
        (put("key_share", shares(p256)), "accepted"),
        (put("key_share", shares(p256, x)), "illegal_parameter"),
        (put("key_share", shares(x, x)), "illegal_parameter"),
        # what no other ClientHello would mend
        (put("signature_algorithms", wire.uints([0x0403], 2, 2, 65534)), "handshake_failure"),
        (put("supported_groups", wire.uints([0x001E], 2, 2, 65535)), "handshake_failure"),
    ):
        assert answered(change) == told, change
    assert answered(lambda h: None, server={"alpn": (b"h2",)}, alpn=(b"imap",)) == (
        "no_application_protocol"
    )
    # with a PSK that is taken there is no need of signature_algorithms; with one that is not, there is
    assert answered(without("signature_algorithms"), ticket) == "accepted"
    assert answered(without("supported_groups"), ticket) == "missing_extension"
    assert answered(without("supported_groups", "key_share"), ticket) == "handshake_failure"
    fresh = {"ticket_store": {}}
    assert answered(without("signature_algorithms"), ticket, fresh) == "missing_extension"
    # a second ClientHello has the one share that was asked for (§4.2.2)
    for groups, told in (((x,), "accepted"), ((x, p256), "illegal_parameter"), ((p256,), "illegal_parameter"), ((), "illegal_parameter")):  # fmt: skip
        c = _client(p, **both, key_share_groups=())
        s = engine.Server(_server_config(p, **both))
        c.start()
        s.receive(c.data_to_send())
        c.receive(s.data_to_send())
        second = _rewritten(c.data_to_send(), put("key_share", shares(*groups)))
        assert _alert(lambda s=s, o=second: s.receive(o)) == told, groups
    # a client writes its shares in the order of its groups, in whatever order it was told them
    hello = _hello(**both, key_share_groups=(p256, x))
    assert [g for g, _ in wire.key_shares(hello.ext(wire.KEY_SHARE))] == [x, p256]


def test_a_server_tells_its_groups_where_it_prefers_another():
    """§4.3.7: a client that sent a share for a later group of the server's learns of them all."""
    p, x, p256 = _Double(), wire.X25519, wire.SECP256R1
    client = {"groups": (x, p256)}
    for server, told in (
        ({"groups": (x, p256)}, ()),
        ({"groups": (p256, x)}, (p256, x)),
        ({"groups": (p256, x), "advertise_groups": ()}, ()),
        ({"groups": (x, p256), "advertise_groups": (p256,)}, (p256,)),
        ({"groups": (p256, x), "retry_for_preferred_group": True}, ()),
    ):
        c, s, ce, _ = _joined(p, client, server)
        assert c.peer_groups == told, server
        asked = "retry_for_preferred_group" in server
        assert _done(ce).retried == asked and _done(ce).group == (
            "secp256r1" if asked else "x25519"
        )


def test_a_second_retry_is_refused_whatever_it_says():
    """§4.2.4: before anything else of it is judged."""
    p = _Double()
    c, s = _client(p, key_share_groups=()), engine.Server(_server_config(p))
    c.start()
    s.receive(c.data_to_send())
    first = _records(s.data_to_send())[0]
    sh = wire.read_server_hello(first.fragment[4:])
    versions = (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS13))
    for change in (
        {},
        {"cipher_suite": 0x1304},
        {"legacy_version": 0x0304},
        {"session_id": b"\x01"},
        {"compression": 1},
        {"extensions": [versions]},
        {"extensions": [(wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS12))]},
    ):
        c = _client(p, key_share_groups=())
        c.start()
        c.receive(first.encode())
        second = dataclasses.replace(sh, **change).encode()
        again = Record(wire.HANDSHAKE, 0x0303, second).encode()
        assert _alert(lambda c=c, a=again: c.receive(a)) == "unexpected_message", change


def test_a_psk_is_taken_in_the_mode_that_the_client_lists():
    """§4.3.9: psk_ke alone is no leave for psk_dhe_ke. §4.3.11: with a PSK the server's share is still needed."""
    p, store = _Double(), {}
    ticket = _tickets(_joined(p, server={"ticket_store": store})[2])[0]
    for modes, taken in ((b"\x01", True), (b"\x00\x01", True), (b"\x00", False), (b"\x07", False)):
        c = _client(p, ticket=ticket)
        c.start()
        value = wire.opaque(modes, 1, 255)
        octets = _rewritten(
            c.data_to_send(), lambda h, v=value: _put(h, wire.PSK_KEY_EXCHANGE_MODES, v), ticket
        )
        s = engine.Server(_server_config(p, ticket_store=store))
        s.receive(octets)
        sh = wire.read_server_hello(_records(s.data_to_send())[0].fragment[4:])
        assert (sh.ext(wire.PRE_SHARED_KEY) is not None) == s.resumed == taken, modes
    # a client that lists no mode in which this server resumes gets no ticket
    for listed, given in ((b"\x01\x01", 1), (b"\x01\x00", 0)):
        client = {"extra_extensions": ((wire.PSK_KEY_EXCHANGE_MODES, listed),)}
        assert len(_tickets(_joined(p, client)[2])) == given, listed
    c = _client(p, ticket=ticket)
    c.start()
    psk = (wire.PRE_SHARED_KEY, wire.u16(0))
    versions = (wire.SUPPORTED_VERSIONS, wire.u16(wire.TLS13))
    alone = wire.ServerHello(wire.TLS12, bytes(range(32)), b"", 0x1301, 0, [psk, versions])
    data = Record(wire.HANDSHAKE, 0x0303, alone.encode()).encode()
    assert _alert(lambda: c.receive(data)) == "illegal_parameter"


def test_the_suite_of_a_retry_stays_and_a_psk_goes_with_its_hash():
    """§4.2.4: a ServerHello, and a server, keep to the suite of the HelloRetryRequest. §4.3.11: a client takes the PSK that it
    offered, under a suite of its hash, and offers none of another hash than the suite of a retry has."""
    p, store = _Double(), {}
    sha256, chacha, sha384 = 0x1301, 0x1303, 0x1302
    all_three = {"cipher_suites": (sha256, chacha, sha384)}
    of_256, of_384 = (
        _tickets(_joined(p, all_three, {"ticket_store": store, "cipher_suites": (suite,)})[2])[0]
        for suite in (sha256, sha384)
    )
    assert (of_256.suite, of_384.suite) == (sha256, sha384)

    def answer(client, server, retry=False):
        c, s = _client(p, **all_three, **client), engine.Server(_server_config(p, **server))
        c.start()
        s.receive(c.data_to_send())
        if retry:
            c.receive(s.data_to_send())
            s.receive(c.data_to_send())
        return c, _records(s.data_to_send())[0]

    def told(change, *args, **kw):
        c, record = answer(*args, **kw)
        sh = wire.read_server_hello(record.fragment[4:])
        changed = dataclasses.replace(sh, extensions=list(sh.extensions))
        change(changed)
        data = Record(wire.HANDSHAKE, 0x0303, changed.encode()).encode()
        return _alert(lambda: c.receive(data))

    def suite(code):
        return lambda h: setattr(h, "cipher_suite", code)

    for code, alert in ((sha256, "accepted"), (chacha, "illegal_parameter")):
        once = {"key_share_groups": ()}
        assert told(suite(code), once, {"cipher_suites": (sha256,)}, retry=True) == alert, code
        assert told(suite(code), {}, {"cipher_suites": (sha256,)}) == "accepted", code
    server = {"ticket_store": store}
    for change, alert in (
        (lambda h: None, "accepted"),
        (suite(chacha), "accepted"),
        (suite(sha384), "illegal_parameter"),
        (lambda h: _put(h, wire.PRE_SHARED_KEY, wire.u16(1)), "illegal_parameter"),
    ):
        assert told(change, {"ticket": of_256}, server) == alert
    # a client behind a retry
    for code, kept in ((sha384, True), (sha256, False), (chacha, False)):
        c = _client(p, **all_three, ticket=of_384, key_share_groups=())
        s = engine.Server(_server_config(p, cipher_suites=(code,)))
        c.start()
        first = c.data_to_send()
        assert wire.read_client_hello(first[9:]).ext(wire.PRE_SHARED_KEY) is not None
        s.receive(first)
        c.receive(s.data_to_send())
        again = wire.read_client_hello(c.data_to_send()[9:])
        assert (again.ext(wire.PRE_SHARED_KEY) is not None) == kept, code

    # a server behind one: it learns of the ticket in between, and its client offers it still
    class Keeps(engine.Client):
        def _client_hello(self, retry):
            self.ticket = of_384
            return super()._client_hello(retry)

    late: dict = {}
    c = Keeps(_client(p, **all_three, ticket=of_384, key_share_groups=()).config)
    s = engine.Server(_server_config(p, ticket_store=late, cipher_suites=(sha256, sha384)))
    c.start()
    s.receive(c.data_to_send())
    late.update(store)
    ce, _ = _pump(c, s)
    assert not _done(ce).resumed and (c.suite.code, s.suite.code) == (sha256, sha256)


def test_early_data_go_by_the_ticket_they_came_under():
    """§4.3.10, §4.7.1: a client believes early_data only with its own PSK, suite and protocol; a server takes no more of
    them than the ticket says, and skips no more than that of what it does not take, padding and tags not counted."""
    p, store = _Double(), {}
    protocols = (b"h2", b"imap")
    server = {"ticket_store": store, "max_early_data": 64, "alpn": protocols}

    def ticket(**change):
        got = _tickets(_joined(p, {"alpn": protocols}, server)[2])[0]
        assert (got.alpn, got.suite, got.max_early_data) == (b"h2", 0x1301, 64)
        return dataclasses.replace(got, **change)

    def accepting(m):
        if m[0] != wire.ENCRYPTED_EXTENSIONS:
            return m
        exts = wire.read_encrypted_extensions(m[4:])
        return wire.encrypted_extensions([*exts, (wire.EARLY_DATA, b"")])

    for change, resumed in (
        ({"ticket_store": {}}, False),  # the PSK is not taken
        ({"cipher_suites": (0x1303,)}, True),  # another suite, of the same hash
        ({"alpn": (b"imap",)}, True),  # another protocol
        ({"alpn": ()}, True),  # none
    ):
        c = _client(p, alpn=protocols, ticket=ticket())
        s = engine.Server(_server_config(p, **{**server, **change}))
        c.start(early_data=b"hello")
        s.receive(c.data_to_send())
        records = _records(s.data_to_send())
        c.receive(records[0].encode())
        assert c.resumed == resumed and not s.early_accepted, change
        lying = _reseal(c, records[1], accepting)
        assert _alert(lambda c=c, x=lying: c.receive(x)) == "illegal_parameter", change
    # a rejection does not use the ticket up
    kept = ticket()
    for change, accepted in (
        ({"alpn": (b"imap",)}, False),
        ({"max_early_data": 0}, False),  # a server that takes none any more
        ({}, True),
        ({}, False),
    ):
        c = _client(p, alpn=protocols, ticket=kept)
        s = engine.Server(_server_config(p, **{**server, **change}))
        c.start(early_data=b"hello")
        ce, se = _pump(c, s)
        assert _done(ce).early_data_accepted == accepted, change
        assert _data(se) == ([b"hello"] if accepted else []), change
    # a protocol or a size that the ticket is not for
    for kw, size in (({"alpn": (b"imap",)}, 1), ({"alpn": ()}, 1), ({"alpn": protocols}, 65)):
        c = _client(p, ticket=kept, **kw)
        assert _alert(lambda c=c, n=size: c.start(early_data=bytes(n))) == "internal_error"
    # none under a ticket that allows none, be they empty, and none taken from a client that sends some
    none = _tickets(_joined(p, {"alpn": protocols}, {**server, "max_early_data": 0})[2])[0]
    assert none.max_early_data == 0
    for allowed, told in ((0, "internal_error"), (1, "accepted")):
        c = _client(p, alpn=protocols, ticket=dataclasses.replace(none, max_early_data=allowed))
        assert _alert(lambda c=c: c.start(early_data=b"")) == told, allowed
    c = _client(p, alpn=protocols, ticket=dataclasses.replace(none, max_early_data=64))
    s = engine.Server(_server_config(p, **server))
    c.start(early_data=b"hello")
    ce, se = _pump(c, s)
    assert _done(ce).resumed and not _done(ce).early_data_accepted and not _data(se)
    # and only under the first PSK of the list
    for before, accepted in ((0, True), (1, False)):
        kept = ticket()
        c = _client(p, alpn=protocols, ticket=kept)
        s = engine.Server(_server_config(p, **server))
        c.start(early_data=b"hello")

        def among(h, before=before):
            offered = wire.offered_psks(h.ext(wire.PRE_SHARED_KEY))
            ids, binders = [(b"another's", 0)] * before, [bytes(32)] * before
            psks = wire.write_offered_psks([*ids, *offered.identities], [*binders, *offered.binders])  # fmt: skip
            _put(h, wire.PRE_SHARED_KEY, psks)

        first = _records(c.data_to_send())[0].encode()
        s.receive(_rewritten(first, among, kept))
        assert s.resumed and s.early_accepted == accepted, before
    # 64 octets in all are taken, and not one more, whatever a new ticket would allow
    cases = ((4, "accepted"), (5, "unexpected_message"))
    for own, (more, told) in itertools.product((64, 1, 1 << 20), cases):
        c = _client(p, alpn=protocols, ticket=ticket(max_early_data=1 << 20))
        s = engine.Server(_server_config(p, **{**server, "max_early_data": own}))
        c.start(early_data=bytes(60))
        c._send_data(bytes(more))
        assert _alert(lambda c=c, s=s: _pump(c, s)) == told, (own, more)
        assert (s.early_left == 0) if told == "accepted" else s.closed
    # of what is not taken: one full record, or as much as this server's tickets allow
    for allowed, retry in ((0, False), (0, True), (40_000, False), (40_000, True)):
        most = max(allowed, 1 << 14)
        for size, told in ((most, "accepted"), (most + 1, "unexpected_message")):
            shared = {} if not retry else {"key_share_groups": ()}
            c = _client(p, alpn=protocols, ticket=ticket(max_early_data=1 << 20), **shared)
            change = {"max_early_data": allowed, "alpn": (b"imap",)}
            s = engine.Server(_server_config(p, **{**server, **change}))
            c.start(early_data=bytes(size))
            assert _alert(lambda c=c, s=s: _pump(c, s)) == told, (allowed, retry, size)
    # a record without data counts as one octet, or there would be no end to them
    c = _client(p, alpn=protocols, ticket=ticket())
    s = engine.Server(_server_config(p, **{**server, "alpn": (b"imap",)}))
    c.start(early_data=b"")
    s.receive(c.data_to_send())
    s.skip_early = 2
    empty = [c.write.seal(wire.APPLICATION_DATA, b"") for _ in range(3)]
    assert [_alert(lambda r=r: s.receive(r)) for r in empty] == ["accepted", "accepted", "unexpected_message"]  # fmt: skip
    # after the first record that is none of them, or a second ClientHello, nothing is skipped any more
    noise = Record(wire.APPLICATION_DATA, 0x0303, bytes(40)).encode()
    for shared, before in (({}, "accepted"), ({"key_share_groups": ()}, "bad_record_mac")):
        c = _client(p, alpn=protocols, ticket=ticket(), **shared)
        s = engine.Server(_server_config(p, **{**server, "alpn": (b"imap",)}))
        c.start(early_data=b"hello")
        s.receive(c.data_to_send())
        if shared:
            c.receive(s.data_to_send())
            s.receive(c.data_to_send())
        assert s.state == "wait_finished"
        assert _alert(lambda s=s: s.receive(noise)) == before
        if before == "accepted":
            _pump(c, s)
            assert s.handshake_done
            assert _alert(lambda s=s: s.receive(noise)) == "bad_record_mac"
    # and where none were announced nothing is
    s = engine.Server(_server_config(p, **server))
    assert _alert(lambda: s.receive(noise)) == "unexpected_message"
    c = _client(p, key_share_groups=())
    c.start()
    s = engine.Server(_server_config(p, **server))
    s.receive(c.data_to_send())
    assert s.state == "wait_ch2" and _alert(lambda: s.receive(noise)) == "unexpected_message"


def test_a_peer_is_held_to_the_record_size_that_it_was_told():
    """RFC 8449 §4: once the server has answered with the extension, each side refuses a longer record of the other's, the
    one that brought the answer too; early data were sent before the client could know."""
    p = _Double()
    limits = {"record_size_limit": 512}  # 511 octets and the content type
    for size, told in ((511, "accepted"), (512, "record_overflow")):
        for ours in (True, False):
            c, s, _, _ = _joined(p, limits, limits)
            assert c.peer_record_limit == s.peer_record_limit == 511
            writer, reader = (c, s) if ours else (s, c)
            writer.peer_record_limit = 1 << 14  # one that does not keep to it
            writer.send(bytes(size))
            data = writer.data_to_send()
            assert len(_records(data)) == 1
            assert _alert(lambda r=reader, d=data: r.receive(d)) == told, (size, ours)

    # a flight of one long record that says it has read the limit: the answer is within that very record. Where the
    # server does not know the extension nothing holds it to a limit
    class Deaf(engine.Server):
        peer_record_limit = property(lambda self: 1 << 14, lambda self, value: None)

    for answers, told in ((limits, "record_overflow"), ({}, "accepted")):
        c, s = _client(p, record_size_limit=64), Deaf(_server_config(p, **answers))
        c.start()
        s.receive(c.data_to_send())
        octets = s.data_to_send()
        assert len(_records(octets)) == 2
        assert _alert(lambda c=c, o=octets: c.receive(o)) == told
    # so are the records that come after it
    for size, told in ((63, "accepted"), (64, "record_overflow")):
        c, s = _client(p, record_size_limit=64), engine.Server(_server_config(p, **limits))
        c.start()
        s.receive(c.data_to_send())
        first, *flight = _records(s.data_to_send())
        c.receive(first.encode())
        key, iv = c.schedule.traffic_keys(c.secrets["s hs traffic"])
        reader, writer = Protection(p, c.suite, key, iv), Protection(p, c.suite, key, iv)
        answer, *rest = _messages(b"".join(reader.open(r)[1] for r in flight))
        c.receive(writer.seal(wire.HANDSHAKE, answer))
        assert c.read_limit == 64
        longer = writer.seal(wire.HANDSHAKE, b"".join(rest)[:size])
        assert _alert(lambda c=c, r=longer: c.receive(r)) == told, size
    # early data under a server's limit of 64: longer records than that, and taken
    store: dict = {}
    small = {"ticket_store": store, "max_early_data": 500, "record_size_limit": 64}
    ticket = _tickets(_joined(p, limits, small)[2])[0]
    c = _client(p, ticket=ticket, **limits)
    s = engine.Server(_server_config(p, **small))
    c.start(early_data=bytes(500))
    ce, se = _pump(c, s)
    assert _done(ce).early_data_accepted and _data(se) == [bytes(500)]
    c.send(bytes(100))
    assert [len(d) for d in _data(s.receive(c.data_to_send()))] == [63, 37]


# --- certificates ----------------------------------------------------------------------------------

#: what a certificate may say of its signature where nothing here made it: a verifier never comes to such a signature
_SIGNED = {
    "md5": ("1.2.840.113549.1.1.4", b"\x05\x00"),
    "sha1": ("1.2.840.113549.1.1.5", b"\x05\x00"),
    "ecdsa-sha1": ("1.2.840.10045.4.1", None),
    "pkcs1": ("1.2.840.113549.1.1.11", b"\x05\x00"),
    "ecdsa": ("1.2.840.10045.4.3.2", None),
    "unknown": ("1.2.3.4", None),
}


def _cert(*names, issuer="root", by="root", key="leaf", signed=None, purposes=(), **kw) -> bytes:
    """A certificate for those names or addresses (server.example, if none is given), by `issuer` with the key `by`."""
    import ipaddress

    from bcir.tests.test_pkix import _ext, _oid, _san, algorithm_id, make

    sans = [
        ("iPAddress", ipaddress.ip_address(name).packed)
        if wire.is_address(name)
        else ("dNSName", name)
        for name in names or ("server.example",)
    ]
    exts = [_san(*sans)]
    if purposes:
        exts.append(_ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid(p) for p in purposes]))
    if signed is not None:
        kw["signed"] = (algorithm_id(*_SIGNED.get(signed, signed)), lambda tbs: bytes(256))
    return make("leaf", issuer, key, by, extensions=exts, **kw)


def _cred(*names, private=None, **kw) -> "engine.Credential":
    """A credential for the leaf's key, over a certificate as `_cert` makes it."""
    return engine.Credential((_cert(*names, **kw),), private or _pki()["key"])


def test_a_server_is_named_and_held_to_its_name():
    """RFC 6066 §3: a HostName is ASCII, without a dot at its end, and never an address; §4.5.1.2 with RFC 9525: the
    certificate has to be for the name or the address that was asked for."""
    p, pki = _Double(), _pki()
    assert [wire.is_address(n) for n in ("192.0.2.1", "2001:db8::1", "::ffff:192.0.2.1", "a.example",
                                         "192.0.2", "1.2.3.4.5", "")] == [True] * 3 + [False] * 4  # fmt: skip
    ours = {"credentials": (_cred("server.example", "192.0.2.7", "2001:db8::7"),)}
    for name, sent in (
        ("server.example", b"server.example"),
        ("Server.Example", b"Server.Example"),
        ("server.example.", b"server.example"),
        ("192.0.2.7", None),
        ("2001:db8::7", None),
        ("2001:DB8:0::0:7", None),
    ):
        hello = _hello(server_name=name).ext(wire.SERVER_NAME)
        assert hello == (sent and wire.write_server_name(sent.decode())), name
        c, s, _, _ = _joined(p, {"server_name": name}, ours)
        assert s.server_name == (sent and sent.decode()), name
    for name in ("other.example", "server.example.example", "192.0.2.8", "2001:db8::8"):
        c = _client(p, server_name=name)
        s = engine.Server(_server_config(p, **ours))
        c.start()
        s.receive(c.data_to_send())
        flight = s.data_to_send()
        assert _alert(lambda c=c, f=flight: c.receive(f)) == "bad_certificate", name
    # what is no name, or none at all, is refused before anything goes out
    long = ".".join(["a" * 60] * 4)
    assert wire.host_name_ok(long + ".example12") and wire.host_name_ok("a" * 63 + ".example")
    for name in (None, "", ".", "bücher.example", "a..example", "a.example/", "-a.example", "a-.example",
                 "a" * 64 + ".example", long + ".example123"):  # fmt: skip
        c = _client(p, server_name=name)
        assert _alert(c.start) == "internal_error" and c.data_to_send() == b"" and c.closed, name
        assert _alert(lambda n=name: wire.write_server_name(n or "")) == "internal_error"
    # a caller that asks for no name says so
    root = {"anchors": [pki["root"]], "providers": [p], "when": pki["now"]}
    verifier = engine.PkixVerifier(**root)
    assert _alert(lambda: verifier([pki["leaf"]], None)) == "bad_certificate"
    c, _, _, _ = _joined(p, {"server_name": None, "verifier": engine.PkixVerifier(**root, any_name=True)})  # fmt: skip
    assert c.peer_chain == (pki["leaf"],)
    assert engine.PkixVerifier(**root, purpose="client")([pki["client"]], None).kind == "ed25519"
    # a server refuses what is no HostName, and a list with two of one type (§3's ServerNameList)
    entry = lambda host, kind=b"\x00": kind + wire.opaque(host, 1, 65535)  # noqa: E731
    for entries, told in (
        (entry(b"a.example"), "accepted"),
        (entry(b"192.0.2.1"), "illegal_parameter"),
        (entry(b"a.example."), "illegal_parameter"),
        (entry("é.example".encode()), "illegal_parameter"),
        (entry(b"a.example\x00"), "illegal_parameter"),
        (entry(b"a.example") + entry(b"b.example"), "illegal_parameter"),
        (entry(b"\xff", b"\x01") + entry(b"\xfe", b"\x01"), "illegal_parameter"),
        (b"\x00\x00\x00", "decode_error"),
        (b"", "decode_error"),
    ):
        data = wire.opaque(entries, 0, 65535)
        assert _alert(lambda d=data: wire.server_name_list(d)) == told, entries
    # a name of a later type is read over
    later = (entry(b"\xff", b"\x01"), b"\x02\x00\x00")
    for entries, host in (((*later, entry(b"a.example")), "a.example"), (later, None)):
        assert wire.server_name_list(wire.opaque(b"".join(entries), 0, 65535)) == host


def test_a_certificate_has_to_be_one_that_signs_in_tls():
    """§4.5.1.2: X.509v3, digitalSignature where the key usage is told, and a key that a scheme takes, with the digest and
    the salt that an RSASSA-PSS key names; a server's credential is held to it when it is made."""
    from bcir.pkix import x509
    from bcir.asn1.values import BitString
    from bcir.tests.test_pkix import algorithm_id, pss_params, spki

    def other(oid: str, size: int) -> dict:
        return {"algorithm": algorithm_id(oid), "subjectPublicKey": BitString(bytes(size), 0)}

    ml_dsa = "2.16.840.1.101.3.4.3.17"
    assert x509.read_certificate(_cert(spki=other(ml_dsa, 1312))).key.kind == "ml-dsa"
    pss = [wire.RSA_PSS_PSS_SHA256, wire.RSA_PSS_PSS_SHA384, wire.RSA_PSS_PSS_SHA512]
    rsae = [wire.RSA_PSS_RSAE_SHA256, wire.RSA_PSS_RSAE_SHA384, wire.RSA_PSS_RSAE_SHA512]
    for change, told in (
        ({}, [wire.ED25519]),
        ({"ku": ""}, [wire.ED25519]),  # no key usage: every one
        ({"ku": "11"}, [wire.ED25519]),
        ({"ku": "01"}, "unsupported_certificate"),  # nonRepudiation alone
        ({"version": 0}, "unsupported_certificate"),
        ({"spki": spki("P-256")}, [wire.ECDSA_SECP256R1_SHA256]),
        ({"spki": spki("P-384")}, [wire.ECDSA_SECP384R1_SHA384]),
        ({"spki": spki("rsa")}, rsae),
        ({"spki": spki("rsa-pss")}, pss),
        ({"spki": spki("rsa-pss", pss_params())}, pss[:1]),
        ({"spki": spki("rsa-pss", pss_params("sha384", 48))}, pss[1:2]),
        ({"spki": spki("rsa-pss", pss_params("sha512", 64))}, pss[2:]),
        (
            {"spki": spki("rsa-pss", pss_params(salt=20))},
            [],
        ),  # §4.3.3: the salt is the digest's length
        ({"spki": spki("rsa-pss", pss_params("sha1", 20))}, "unsupported_certificate"),
        ({"spki": spki("rsa"), "ku": "001"}, "unsupported_certificate"),  # keyEncipherment
        ({"spki": spki("P-256"), "ku": "00001"}, "unsupported_certificate"),  # keyAgreement
        ({"spki": other(x509.X25519, 32), "ku": ""}, "unsupported_certificate"),
        ({"spki": other(ml_dsa, 1312)}, "unsupported_certificate"),
    ):
        der = _cert(**change)
        if isinstance(told, str):
            assert _alert(lambda d=der: engine.peer_key(d)) == told, change
            assert _alert(lambda d=der: engine.Credential((d,), b"")) == told, change
        else:
            assert engine.Credential((der,), b"").schemes() == told, change
            key = engine.peer_key(der)
            assert [s for s in engine.SCHEMES if engine._fits(s, key)] == told, change
    assert _alert(lambda: engine.Credential((), b"")) == "internal_error"
    assert _alert(lambda: engine.Credential((b"\x30\x00",), b"")) == "bad_certificate"
    key = x509.read_certificate(_cert(spki=spki("rsa-pss", pss_params("sha384", 48)))).key
    assert (key.name, key.pss) == ("rsa-pss", ("sha384", 48))

    # what a peer signs by has to fit its key, whatever was offered
    class Known(_Double):
        def algorithms(self):
            return super().algorithms() | {"rsa-pss-sha256", "rsa-pss-sha384", "ecdsa-p256-sha256"}

    c = _client(Known(), groups=None)
    c._resolve()
    for key, scheme, told in (
        (spki("rsa"), wire.RSA_PSS_PSS_SHA256, "illegal_parameter"),
        (spki("rsa-pss"), wire.RSA_PSS_RSAE_SHA256, "illegal_parameter"),
        (spki("rsa-pss", pss_params("sha384", 48)), wire.RSA_PSS_PSS_SHA256, "illegal_parameter"),
        (spki("P-384"), wire.ECDSA_SECP256R1_SHA256, "illegal_parameter"),
        (spki("rsa"), wire.RSA_PSS_RSAE_SHA512, "illegal_parameter"),  # not offered
    ):
        peer = engine.peer_key(_cert(spki=key))
        assert _alert(lambda k=peer, s=scheme: c._verify(k, s, b"", "server")) == told, scheme


def test_a_chain_that_does_not_validate_is_answered_by_its_reason():
    """§6.2's alerts for a certificate, §4.5.1.3's for one over MD5 or SHA-1."""
    from bcir.tests.test_pkix import _crl, make, pss_params, spki

    p, pki = _Double(), _pki()
    root, now = pki["root"], pki["now"]
    server, client = "1.3.6.1.5.5.7.3.1", "1.3.6.1.5.5.7.3.2"
    ca = make("ca", "root", "ca", "root", ca=True)
    no_ca = make("ca", "root", "ca", "root", ku="1")
    by_ca = _cert(issuer="ca", by="ca")
    rsa = make("rsa", "rsa", "rsa", "rsa", ca=True, spki=spki("rsa"))
    later = {"when": now + datetime.timedelta(days=60)}

    def crl(serial: int) -> bytes:
        return _crl("root", "root", (serial,)).der

    for what, chain, change, told in (
        ("a good one", [pki["leaf"]], {}, "accepted"),
        ("with a certificate that is not of its path", [pki["leaf"], pki["client"]], {}, "accepted"),
        ("with the root", [pki["leaf"], root], {}, "accepted"),
        ("through a CA", [by_ca, ca], {}, "accepted"),
        ("its CA is not there", [by_ca], {}, "unknown_ca"),
        ("another root", [pki["leaf"]], {"anchors": [ca]}, "unknown_ca"),
        ("no more valid", [pki["leaf"]], later, "certificate_expired"),
        ("revoked", [pki["leaf"]], {"crls": [crl(7)]}, "certificate_revoked"),
        ("another is revoked", [pki["leaf"]], {"crls": [crl(8)]}, "accepted"),
        ("no word of it", [pki["leaf"]], {"revocation": "required"}, "certificate_unknown"),
        ("not for servers", [_cert(purposes=(client,))], {}, "unsupported_certificate"),
        ("for servers", [_cert(purposes=(server, client))], {}, "accepted"),
        ("a signature by another key", [_cert(by="other", aki=False)], {}, "bad_certificate"),
        ("by one that is no CA", [by_ca, no_ca], {}, "bad_certificate"),
        ("one that does not read", [b"\x30\x03\x02\x01\x01"], {}, "bad_certificate"),
        ("a second that does not read", [pki["leaf"], b""], {}, "bad_certificate"),
        ("over MD5", [_cert(signed="md5")], {}, "bad_certificate"),
        ("over SHA-1", [_cert(signed="sha1")], {}, "bad_certificate"),
        ("by ECDSA over SHA-1", [_cert(signed="ecdsa-sha1")], {}, "bad_certificate"),
        ("by RSASSA-PSS over SHA-1", [_cert(signed=("1.2.840.113549.1.1.10", pss_params("sha1", 20)))],
         {}, "bad_certificate"),
        ("by what nothing here verifies", [_cert(issuer="rsa", by="rsa", signed="pkcs1")], {"anchors": [rsa]},
         "unsupported_certificate"),
        ("by what is not its issuer's key's", [_cert(signed="pkcs1")], {}, "bad_certificate"),
        ("by an unknown algorithm", [_cert(signed="unknown")], {}, "unsupported_certificate"),
    ):  # fmt: skip
        verifier = engine.PkixVerifier(
            **{"anchors": [root], "providers": [p], "when": now, **change}
        )
        assert _alert(lambda v=verifier, c=chain: v(c, "server.example")) == told, what


def test_the_certificate_sent_is_the_one_that_the_peer_asks_for():
    """§4.5.1.2, §4.3.3 to §4.3.5: by the name, by what the peer takes in certificates, by its authorities, and last by this
    side's order; never one over MD5 or SHA-1 that the peer does not name, or one that oid_filters leaves out."""
    from bcir.asn1.values import BitString
    from bcir.pkix import x509
    from bcir.tests.test_pkix import _name, _oid, _tlv, make, pss_params, spki

    IMPLICIT = x509.IMPLICIT
    ed, p256, p384 = wire.ED25519, wire.ECDSA_SECP256R1_SHA256, wire.ECDSA_SECP384R1_SHA384
    order = (p256, ed, p384)
    ec = {"spki": spki("P-256")}
    root = x509.read_certificate(_pki()["root"]).subject
    other = x509.read_certificate(_cert(issuer="other", by="other"))

    def pick(creds, offered=order, accepted=order, **kw):
        got = engine._select(creds, order, offered, accepted, **kw)
        return got and (creds.index(got[0]), got[1])

    a, b = _cred("a.example"), _cred("b.example", "*.c.example")
    assert pick([a, b]) == (0, ed) and pick([b, a]) == (0, ed)
    # the name goes before all; where none is for it, any is better than none
    for host, place in (("a.example", 0), ("b.example", 1), ("x.c.example", 1), ("d.example", 0)):
        assert pick([a, b], host=host) == (place, ed), host
    assert pick([a, _cred("b.example", **ec)], host="a.example") == (0, ed)
    # then the schemes, in this side's order, of those that the peer offers
    both = [a, _cred("a.example", **ec)]
    assert pick(both) == (1, p256) and pick(both, offered=(ed, p384)) == (0, ed)
    assert pick(both, offered=(p384,)) is None and pick([]) is None
    # a chain signed by what the peer does not take is the second choice; over MD5 or SHA-1 it is none
    pkcs1 = _cred("a.example", signed="pkcs1", **ec)
    assert pick([pkcs1, a]) == (1, ed) and pick([pkcs1]) == (0, p256)
    assert pick([pkcs1, a], accepted=(wire.RSA_PKCS1_SHA256, ed)) == (0, p256)
    assert pick([pkcs1, _cred("b.example")], host="a.example") == (0, p256)
    for signed, scheme in (
        ("sha1", wire.RSA_PKCS1_SHA1),
        ("ecdsa-sha1", wire.ECDSA_SHA1),
        ("md5", 0),
    ):
        old = _cred("a.example", signed=signed, **ec)
        assert pick([old]) is None and pick([old, a]) == (1, ed), signed
        assert pick([old, a], accepted=(scheme, ed)) == ((0, p256) if scheme else (1, ed)), signed
    # one signed by itself nobody validates (§4.5.1.2), nor a root that comes with its chain
    itself = _cred("a.example", issuer="leaf", by="leaf", signed="sha1", ski=False, aki=False)
    assert itself.signatures == [] and pick([itself]) == (0, ed)
    # what an issuer's key tells of an ECDSA or RSASSA-PSS signature narrows it
    signed_by = lambda chain: engine.Credential(chain, b"").signatures[0][0]  # noqa: E731
    curve = make("ca", "root", "ca", "root", ca=True, spki=spki("P-256"))
    ecdsa = _cert(issuer="ca", by="ca", signed="ecdsa")
    assert signed_by((ecdsa, curve)) == signed_by((ecdsa,)) == {p256}
    pss = _cert(issuer="ca", by="ca", signed=("1.2.840.113549.1.1.10", pss_params()))
    assert signed_by((pss,)) == {wire.RSA_PSS_RSAE_SHA256, wire.RSA_PSS_PSS_SHA256}
    for kind, scheme in (("rsa", wire.RSA_PSS_RSAE_SHA256), ("rsa-pss", wire.RSA_PSS_PSS_SHA256)):
        issuer = make("ca", "root", "ca", "root", ca=True, spki=spki(kind))
        assert signed_by((pss, issuer)) == {scheme}, kind
    short = _cert(signed=("1.2.840.113549.1.1.10", pss_params(salt=20)))
    assert signed_by((short,)) == signed_by((_cert(signed="unknown"),)) == frozenset()
    # an authority that the peer lists, anywhere in the chain, goes before the order of the schemes
    foreign = _cred("a.example", issuer="other", by="other", **ec)
    assert pick([foreign, a]) == (0, p256)
    assert pick([foreign, a], authorities=(root,)) == (1, ed)
    assert pick([foreign, a], authorities=(other.issuer, root)) == (0, p256)
    assert pick([foreign, a], authorities=(other.subject,)) == (0, p256)  # neither is: as before
    # oid_filters has to hold (§4.3.5)
    usage, purpose = b"\x06\x03\x55\x1d\x0f", b"\x06\x03\x55\x1d\x25"
    tls, mail = "1.3.6.1.5.5.7.3.2", "1.3.6.1.5.5.7.3.4"

    def asked(*filters) -> bytes:
        body = b"".join(wire.opaque(k, 1, 255) + wire.opaque(v, 0, 65535) for k, v in filters)
        return wire.opaque(body, 0, 65535)

    def purposes(*names) -> tuple:
        return purpose, _tlv(IMPLICIT, "ExtKeyUsageSyntax", [_oid(n) for n in names])

    def usages(octet: int, unused: int) -> tuple:
        return usage, _tlv(IMPLICIT, "KeyUsage", BitString(bytes([octet]), unused))

    plain, tls_only = _cred(), _cred(purposes=(tls,))
    all_of = _cred(purposes=(tls, mail), ku="11")
    creds = [plain, tls_only, all_of]
    for filters, holds in (
        ((), (True, True, True)),
        ((purposes(tls),), (False, True, True)),
        ((purposes(mail, tls),), (False, False, True)),
        ((usages(0x80, 7),), (True, True, True)),
        ((usages(0xC0, 6), purposes(tls)), (False, False, True)),
        ((usages(0x20, 5),), (False, False, False)),
        (((usage, b""),), (True, True, True)),
        (((purpose, b""),), (False, True, True)),
        (((b"\x06\x02\x2a\x03", b"any"), purposes(tls)), (False, True, True)),  # unknown: ignored
    ):
        read = engine._filters(asked(*filters))
        assert tuple(c.matches(read) for c in creds) == holds, filters
        first = holds.index(True) if any(holds) else None
        assert pick(creds, filters=read) == (None if first is None else (first, ed)), filters
    for filters in (
        (purposes(tls), purposes(mail)),
        (purposes("2.5.29.37.0"),),
        (purposes(tls, "2.5.29.37.0"),),
        ((purpose, b"\x30"),),
        ((usage, b"\x05\x00"),),
    ):
        assert _alert(lambda f=filters: engine._filters(asked(*f))) == "illegal_parameter", filters
    assert engine._filters(None) == {} and engine._authorities(None) == ()
    # a name among the authorities that does not read is passed over, a list that is none is not
    listed = (b"\x30", _tlv(x509.EXPLICIT, "Name", _name("root")))
    names = wire.opaque(b"".join(wire.opaque(n, 1, 65535) for n in listed), 3, 65535)
    assert [n.key for n in engine._authorities(names)] == [root.key]
    for data in (b"\x00\x00", b"\x00\x03\x00\x01", b"\x00\x02\x00\x00", b"\x00\x03\x00\x01a\x00"):
        assert _alert(lambda d=data: wire.certificate_authorities(d)) == "decode_error", data


def test_a_server_and_a_client_choose_by_what_was_said():
    """The same over the wire: the server by server_name, signature_algorithms_cert and certificate_authorities, the client
    by the CertificateRequest's, and an empty Certificate where it has none that fits (§4.5.1)."""
    from bcir.pkix import x509
    from bcir.tests.test_pkix import _name, _tlv

    p, pki = _Double(), _pki()
    tls, server = "1.3.6.1.5.5.7.3.2", "1.3.6.1.5.5.7.3.1"
    a, b = _cred("a.example"), _cred("b.example")
    for name, chain in (("a.example", a.chain), ("b.example", b.chain)):
        c, _, _, _ = _joined(p, {"server_name": name}, {"credentials": (a, b)})
        assert c.peer_chain == chain

    def authorities(*ders) -> tuple:
        body = b"".join(wire.opaque(der, 1, 65535) for der in ders)
        return wire.CERTIFICATE_AUTHORITIES, wire.opaque(body, 3, 65535)

    ca = _cert("server.example", issuer="other", by="other")
    root = _tlv(x509.EXPLICIT, "Name", _name("root"))
    foreign = engine.Credential((ca,), pki["key"])
    for extra, chain in (((), (ca,)), ((authorities(root),), (pki["leaf"],))):
        c = _client(p, extra_extensions=extra)
        s = engine.Server(_server_config(p, credentials=(foreign, _credential())))
        c.start()
        s.receive(c.data_to_send())
        records, sent = _records(s.data_to_send()), []
        c.receive(records[0].encode())
        _reseal(c, records[1], lambda m, sent=sent: sent.append(m) or m)
        got = next(wire.read_certificate(m[4:]).chain for m in sent if m[0] == wire.CERTIFICATE)
        assert tuple(got) == chain, extra
    # over SHA-1 only for one that says so; a client that takes PKCS #1 in certificates says it (§4.3.3)
    old = _cred(signed="sha1")
    pinned = engine.PinnedVerifier(old.chain)
    for algorithms, told in (
        (None, "handshake_failure"),
        ((wire.RSA_PKCS1_SHA1, wire.ED25519), "accepted"),
    ):
        c = _client(p, verifier=pinned, certificate_algorithms=algorithms)
        s = engine.Server(_server_config(p, credentials=(old,)))
        c.start()
        assert _alert(lambda c=c, s=s: _pump(c, s)) == told, algorithms

    class Rsa(_Double):
        def algorithms(self):
            return super().algorithms() | {"rsa-pkcs1-sha256"}

    hello = _hello(p=Rsa())
    assert _codes(hello.ext(wire.SIGNATURE_ALGORITHMS)) == [wire.ED25519]
    assert _codes(hello.ext(wire.SIGNATURE_ALGORITHMS_CERT)) == [
        wire.ED25519,
        wire.RSA_PKCS1_SHA256,
    ]
    assert _hello().ext(wire.SIGNATURE_ALGORITHMS_CERT) is None  # it would say the same
    assert _hello(verifier=pinned).ext(wire.SIGNATURE_ALGORITHMS_CERT) is None
    # the client's
    mine = engine.Credential((_cert("client.example", purposes=(tls,)),), pki["key"])
    unfit = engine.Credential((_cert("client.example", purposes=(server,)),), pki["key"])
    theirs = {
        "request_client_certificate": True,
        "client_verifier": engine.PkixVerifier(
            [pki["root"]], [Rsa()], when=pki["now"], purpose="client"
        ),
    }

    def request(change=None, **kw):
        """What a client with `kw` answers to the server's request, after `change` of it."""
        c, s = _client(p, **kw), engine.Server(_server_config(p, **theirs))
        c.start()
        s.receive(c.data_to_send())
        records, seen = _records(s.data_to_send()), []
        c.receive(records[0].encode())

        def edit(m):
            if m[0] == wire.CERTIFICATE_REQUEST:
                r = wire.read_certificate_request(m[4:])
                seen.append(r)
                if change:
                    change(r)
                return r.encode()
            return m

        real, c._flight = c._flight, lambda ms, version=0x0303: (seen.append(ms), real(ms, version))
        # the transcript is another one than the server signed
        c._verify = c._check_finished = lambda *args: None
        c.receive(_reseal(c, records[1], edit))
        return seen

    asked, answer = request(credential=mine)
    assert _codes(asked.ext(wire.SIGNATURE_ALGORITHMS)) == [wire.ED25519]
    assert _codes(asked.ext(wire.SIGNATURE_ALGORITHMS_CERT)) == [
        wire.ED25519,
        wire.RSA_PKCS1_SHA256,
    ]
    kinds = [m[0] for m in answer]
    assert kinds == [wire.CERTIFICATE, wire.CERTIFICATE_VERIFY, wire.FINISHED]
    assert wire.read_certificate(answer[0][4:]).chain == list(mine.chain)

    def put(kind, value):
        return lambda r: r.extensions.append((kind, value))

    purposes = bytes.fromhex("0603551d25"), bytes.fromhex("300a06082b06010505070302")
    filters = wire.opaque(
        wire.opaque(purposes[0], 1, 255) + wire.opaque(purposes[1], 0, 65535), 0, 65535
    )
    named = (wire.SERVER_NAME, wire.write_server_name("a.example"))
    for kw, change, sent in (
        ({}, None, False),  # it has none
        ({"credential": mine}, put(wire.OID_FILTERS, filters), True),
        ({"credential": unfit}, put(wire.OID_FILTERS, filters), False),
        ({"credential": unfit}, None, True),
        ({"credential": mine}, put(*named), True),  # §4.3's table, and nothing to do with it
        (
            {"credential": mine},
            lambda r: _put(r, wire.SIGNATURE_ALGORITHMS, wire.uints([0x0403], 2, 2, 65534)),
            False,
        ),  # fmt: skip
        ({"credential": old}, None, False),
        (
            {"credential": old},
            lambda r: _put(r, wire.SIGNATURE_ALGORITHMS_CERT, wire.uints([0x0201], 2, 2, 65534)),
            True,
        ),  # fmt: skip
    ):
        answer = request(change, **kw)[1]
        chain = wire.read_certificate(answer[0][4:]).chain
        assert (len(answer), bool(chain)) == ((3, True) if sent else (2, False)), (kw, change)
    # a certificate's extension is an answer to one that was offered (§4.5.1), and to nothing else
    for extra, told in (((), "unsupported_extension"), (((wire.STATUS_REQUEST, b"\x01\0\0\0\0"),), "decrypt_error")):  # fmt: skip
        c, s = _client(p, extra_extensions=extra), engine.Server(_server_config(p))
        c.start()
        s.receive(c.data_to_send())
        records = _records(s.data_to_send())
        c.receive(records[0].encode())

        def stapled(m):
            if m[0] != wire.CERTIFICATE:
                return m
            chain = wire.read_certificate(m[4:]).chain
            return wire.Certificate(b"", [(d, [(wire.STATUS_REQUEST, b"\x01")]) for d in chain]).encode()  # fmt: skip

        lying = _reseal(c, records[1], stapled)
        assert _alert(lambda c=c, x=lying: c.receive(x)) == told, extra
    # a client's has none, since a CertificateRequest of this server's asks for none
    for change, told in ((lambda m: m, "accepted"), (stapled, "unsupported_extension")):
        c = _client(p, credential=mine)
        s = engine.Server(_server_config(p, **theirs))
        c.start()
        s.receive(c.data_to_send())
        c.receive(s.data_to_send())
        lying = _reseal(s, _records(c.data_to_send())[0], change, "c hs traffic")
        assert _alert(lambda s=s, x=lying: s.receive(x)) == told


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
