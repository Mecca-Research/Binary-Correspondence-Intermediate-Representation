"""IF-19: the provider contract, the policy, and BCIR's own units held to the references.

Each test states the property it holds. The full Wycheproof and ACVP runs are
`tools/crypto/vectors.py`'s (the CI job `crypto-providers` fetches the pinned vectors); here the
contract's refusals, the vector verdict table, the standards' known answers on every provider
this host can construct, and the in-tree units' agreement with the references. The C rail needs
a compiler (the quick tier hides one: those tests return early); the OpenSSL provider needs
pyca/cryptography (absent: those tests return early, and the CI job requires it).
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

from bcir.crypto import vectors
from bcir.crypto.hacl import HaclCPython
from bcir.crypto.intree import InTreePython, Unavailable
from bcir.crypto.policy import (
    ALGORITHMS,
    CODES,
    CURVES,
    DEFAULT_POLICY,
    KINDS,
    CryptoError,
    KeyPolicy,
    algorithm,
)
from bcir.crypto.provider import (
    Provider,
    ProviderIdentity,
    RsaPublicKey,
    Verified,
    ecdsa_der_decode,
    ecdsa_der_encode,
    ecdsa_signature,
)

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
#: Capabilities the tests below return early without (the fault table requires them).
_CC = bool(
    os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
)
_PYCA = importlib.util.find_spec("cryptography") is not None
_VALGRIND = shutil.which("valgrind") is not None
P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551


def _code(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except CryptoError as exc:
        return exc.code
    return "ok"


def _intree_c():
    from bcir.crypto.intree import InTreeC

    try:
        return InTreeC()
    except Unavailable:
        return None


def _openssl():
    try:
        from bcir.hosted.crypto.openssl import OpenSSL
    except ImportError:
        return None
    return OpenSSL()


def _providers() -> list[Provider]:
    found = [InTreePython(), HaclCPython()]
    for make in (_intree_c, _openssl):
        p = make()
        if p is not None:
            found.append(p)
    return found


# --- the registry and the policy -------------------------------------------------------------


def test_the_registry_names_each_algorithm_once_with_its_kind_oid_and_standard():
    oids: dict[str, list[str]] = {}
    for name, alg in ALGORITHMS.items():
        assert alg.name == name and alg.kind in KINDS and alg.standard
        assert alg.oid and all(part.isdigit() for part in alg.oid.split("."))
        oids.setdefault(alg.oid, []).append(name)
    shared = {oid: names for oid, names in oids.items() if len(names) > 1}
    # RSASSA-PSS and RSAES-OAEP have one OID each; the digest is a parameter (RFC 4055, RFC
    # 8017). Nothing else shares one.
    assert shared == {
        "1.2.840.113549.1.1.10": ["rsa-pss-sha256", "rsa-pss-sha384", "rsa-pss-sha512"],
        "1.2.840.113549.1.1.7": ["rsa-oaep-sha256", "rsa-oaep-sha384", "rsa-oaep-sha512"],
    }
    for name, alg in ALGORITHMS.items():
        if alg.kind in ("mac", "kdf", "signature") and (alg.curve or alg.padding):
            assert ALGORITHMS[alg.digest].kind == "digest", name
        if alg.kind in ("mac", "kdf"):
            assert ALGORITHMS[alg.digest].kind == "digest", name
    # ECDH is named by its curve, carries no digest, and its secret is the field's length
    ecdh = {n: a for n, a in ALGORITHMS.items() if a.kind == "kex" and a.curve}
    assert sorted(ecdh) == ["ecdh-p256", "ecdh-p384"]
    assert all(a.digest is None and a.size == CURVES[a.curve][0] for a in ecdh.values())
    assert _code(algorithm, "md5") == "unknown-algorithm"
    try:
        CryptoError("bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("a refusal code outside CODES was accepted")
    assert set(CODES) >= {"policy", "unsupported", "verify-failed", "auth-failed", "provider-error"}


def test_the_policy_refuses_what_it_declares_and_its_digest_covers_every_field():
    p = DEFAULT_POLICY
    n2048 = (1 << 2047) | 1
    assert _code(p.admit_rsa, n2048, 65537) == "ok"
    assert _code(p.admit_rsa, (1 << 1023) | 1, 65537) == "policy"
    assert _code(p.admit_rsa, (1 << 2051) | 1, 65537) == "policy"  # 2052 bits: not whole octets
    assert _code(p.admit_rsa, (1 << 9000) | 1, 65537) == "policy"
    assert _code(p.admit_rsa, n2048, 3) == "policy"
    assert _code(p.admit_rsa, n2048, 65536) == "policy"
    assert _code(p.admit_rsa, n2048, 1 << 300 | 1) == "policy"
    assert _code(p.admit_rsa, 1 << 2047, 65537) == "invalid-key"
    gcm, pss = algorithm("aes-128-gcm"), algorithm("rsa-pss-sha256")
    assert _code(p.admit_aead, gcm, bytes(16), bytes(12)) == "ok"
    assert _code(p.admit_aead, gcm, bytes(16), bytes(8)) == "policy"
    assert _code(p.admit_aead, gcm, bytes(32), bytes(12)) == "invalid-input"
    assert _code(p.admit_pss, pss, 32, "sha256") == "ok"
    assert _code(p.admit_pss, pss, 0, "sha256") == "ok"
    assert _code(p.admit_pss, pss, 33, "sha256") == "policy"
    assert _code(p.admit_pss, pss, 32, "sha1") == "policy"
    assert _code(KeyPolicy(allowed=frozenset({"sha256"})).admit, "sha512") == "policy"
    assert _code(p.bound, bytes(10), "text") == "invalid-input"
    assert _code(KeyPolicy(max_input=4).bound, bytes(5)) == "policy"
    digests = {p.digest()}
    for field in dataclasses.fields(KeyPolicy):
        value = getattr(p, field.name)
        if isinstance(value, frozenset):
            changed = frozenset(list(value)[1:]) if len(value) > 1 else frozenset({16})
        else:
            changed = value + 1
        digests.add(dataclasses.replace(p, **{field.name: changed}).digest())
    assert len(digests) == len(dataclasses.fields(KeyPolicy)) + 1


# --- the contract ----------------------------------------------------------------------------


class _Fake(Provider):
    """A backend whose answers the test chooses, to hold the envelope to its refusals."""

    identity = ProviderIdentity("fake", "test", "0", "0" * 64, False)

    def __init__(self, **answers) -> None:
        super().__init__()
        self.answers = answers

    def algorithms(self):
        return frozenset(
            {
                "sha256",
                "ed25519",
                "x25519",
                "ecdh-p256",
                "aes-128-gcm",
                "hmac-sha256",
                "hkdf-sha256",
            }
        )

    def _answer(self, key, *args):
        value = self.answers[key]
        if isinstance(value, BaseException):
            raise value
        return value

    def _digest(self, alg, data):
        return self._answer("digest")

    def _mac(self, alg, key, data):
        return hashlib.new("sha256", key + data).digest()

    def _verify(self, alg, public, message, signature, params):
        return self._answer("verify")

    def _x25519(self, alg, private, public):
        return self._answer("x25519")

    def _ecdh(self, alg, private, public):
        return self._answer("ecdh")

    def _open(self, alg, key, nonce, aad, sealed):
        return self._answer("open")


class _StdlibHmac(_Fake):
    """The contract's default HKDF composition over the standard library's HMAC."""

    identity = ProviderIdentity("stdlib-hmac", "test", "0", "0" * 64, False)

    def _mac(self, alg, key, data):
        import hmac as _stdlib_hmac

        return _stdlib_hmac.new(key, data, alg.digest).digest()


def test_the_contract_fails_closed_around_any_backend():
    assert _code(_Fake(digest=RuntimeError("boom")).digest, "sha256", b"") == "provider-error"
    assert _code(_Fake(digest=b"short").digest, "sha256", b"") == "provider-error"
    assert _code(_Fake(digest=bytes(32)).digest, "sha256", b"") == "ok"
    for answer in (False, None, 1, "yes"):
        assert (
            _code(_Fake(verify=answer).verify, "ed25519", bytes(32), b"m", bytes(64))
            == "verify-failed"
        )
    assert (
        _code(_Fake(verify=KeyError("k")).verify, "ed25519", bytes(32), b"m", bytes(64))
        == "provider-error"
    )
    assert isinstance(_Fake(verify=True).verify("ed25519", bytes(32), b"m", bytes(64)), Verified)
    assert _code(_Fake(verify=True).verify, "ed25519", bytes(31), b"m", bytes(64)) == "invalid-key"
    assert (
        _code(_Fake(verify=True).verify, "ed25519", bytes(32), b"m", bytes(63)) == "verify-failed"
    )
    assert _code(_Fake().digest, "hmac-sha256", b"") == "invalid-input"
    assert _code(_Fake().digest, "sha384", b"") == "unsupported"
    assert _code(_Fake().digest, "nonesuch", b"") == "unknown-algorithm"
    assert _code(_Fake(x25519=bytes(32)).x25519, bytes(32), bytes(32)) == "invalid-key"
    assert _code(_Fake(x25519=b"\1" * 32).x25519, bytes(32), bytes(31)) == "invalid-input"
    assert (
        _code(_Fake(open=b"").open, "aes-128-gcm", bytes(16), bytes(12), b"", bytes(15))
        == "auth-failed"
    )
    assert (
        _code(_Fake(open=b"xx").open, "aes-128-gcm", bytes(16), bytes(12), b"", bytes(16))
        == "provider-error"
    )
    assert _code(_Fake().hkdf, "hkdf-sha256", b"k", b"", b"", 255 * 32 + 1) == "invalid-input"
    assert _code(_Fake().hkdf, "hkdf-sha256", b"k", b"", b"", 0) == "invalid-input"
    assert len(_Fake().hkdf("hkdf-sha256", b"k", b"", b"", 100)) == 100
    assert _code(_Fake().sign, "ed25519", bytes(31), b"m") == "invalid-key"
    tag = _Fake().mac("hmac-sha256", b"k", b"d")
    assert _code(_Fake().mac_verify, "hmac-sha256", b"k", b"d", tag) == "ok"
    assert _code(_Fake().mac_verify, "hmac-sha256", b"k", b"d", tag[:16]) == "auth-failed"
    assert (
        _code(_Fake().mac_verify, "hmac-sha256", b"k", b"d", tag[:-1] + bytes([tag[-1] ^ 1]))
        == "auth-failed"
    )


def test_ecdsa_signatures_are_read_in_der_only():
    r, s = 0x1234, P256_ORDER - 1
    der = ecdsa_der_encode(r, s)
    assert ecdsa_der_decode(der) == (r, s)
    assert ecdsa_der_encode(0x80, 1) == bytes.fromhex("300702020080020101")
    second_spellings = (
        b"\x30\x81" + der[1:2] + der[2:],  # a long-form length for a short length
        bytes.fromhex("3007020300123402") + b"\x01",  # truncated
        bytes.fromhex("30080203000012020101"),  # a non-minimal INTEGER
        bytes.fromhex("3006020180020101"),  # a negative INTEGER
        der + b"\x00",  # trailing octets
        bytes.fromhex(
            "300702011202010100"
        ),  # an octet inside the SEQUENCE after the second INTEGER
        bytes.fromhex("3106020112020101"),  # a SET
        bytes.fromhex("30050201120201"),  # a missing second INTEGER body
        bytes.fromhex("30060400020101"),  # an OCTET STRING where an INTEGER is
        bytes.fromhex("30800201120201010000"),  # an indefinite length
    )
    for sig in second_spellings:
        assert _code(ecdsa_der_decode, sig) == "verify-failed", sig.hex()
    p256 = algorithm("ecdsa-p256-sha256")
    assert _code(ecdsa_signature, p256, ecdsa_der_encode(0, 5), "der") == "verify-failed"
    assert _code(ecdsa_signature, p256, ecdsa_der_encode(5, P256_ORDER), "der") == "verify-failed"
    assert _code(ecdsa_signature, p256, bytes(63), "p1363") == "verify-failed"
    assert ecdsa_signature(p256, (5).to_bytes(32, "big") + (7).to_bytes(32, "big"), "p1363") == (
        5,
        7,
    )
    assert _code(ecdsa_signature, p256, der, "ber") == "invalid-input"


# --- the standards' known answers on every provider ------------------------------------------

_JEFE = (b"Jefe", b"what do ya want for nothing?")
_SUNSCREEN = (
    b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, "
    b"sunscreen would be it."
)
_KNOWN = (
    (
        "digest",
        "sha256",
        (b"abc",),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    ),
    (
        "digest",
        "sha384",
        (b"abc",),
        "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed"
        "8086072ba1e7cc2358baeca134c825a7",
    ),
    (
        "digest",
        "sha512",
        (b"abc",),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
        "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
    ),
    (
        "digest",
        "sha3-256",
        (b"abc",),
        "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
    ),
    (
        "digest",
        "sha3-384",
        (b"abc",),
        "ec01498288516fc926459f58e2c6ad8df9b473cb0fc08c2596da7cf0e49be4b2"
        "98d88cea927ac7f539f1edf228376d25",
    ),
    (
        "digest",
        "sha3-512",
        (b"abc",),
        "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e"
        "10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0",
    ),
    (
        "mac",
        "hmac-sha256",
        _JEFE,
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
    ),
    (
        "mac",
        "hmac-sha384",
        _JEFE,
        "af45d2e376484031617f78d2b58a6b1b9c7ef464f5a01b47e42ec3736322445e"
        "8e2240ca5e69e2c78b3239ecfab21649",
    ),
    (
        "mac",
        "hmac-sha512",
        _JEFE,
        "164b7a7bfcf819e2e395fbe73b56e0a387bd64222e831fd610270cd7ea250554"
        "9758bf75c05a994a6d034f65f8f0e6fdcaeab1a34d4a6b4b636e070a38bce737",
    ),
    (
        "hkdf",
        "hkdf-sha256",
        (b"\x0b" * 22, bytes(range(13)), bytes(range(0xF0, 0xFA)), 42),
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865",
    ),
    (
        "hkdf",
        "hkdf-sha256",
        (b"\x0b" * 22, b"", b"", 42),
        "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8",
    ),
    (
        "seal",
        "chacha20-poly1305",
        (
            bytes(range(0x80, 0xA0)),
            bytes.fromhex("070000004041424344454647"),
            bytes.fromhex("50515253c0c1c2c3c4c5c6c7"),
            _SUNSCREEN,
        ),
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b"
        "1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
        "3ff4def08e4b7a9de576d26586cec64b6116"
        "1ae10b594f09e26a7e902ecbd0600691",
    ),
    ("seal", "aes-128-gcm", (bytes(16), bytes(12), b"", b""), "58e2fccefa7e3061367f1d57a4e7455a"),
    (
        "seal",
        "aes-128-gcm",
        (bytes(16), bytes(12), b"", bytes(16)),
        "0388dace60b6a392f328c2b971b2fe78ab6e47d42cec13bdf53a67b21257bddf",
    ),
    (
        "x25519",
        "x25519",
        (
            bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
            bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"),
        ),
        "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552",
    ),
    (
        "x25519",
        "x25519",
        (
            bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"),
            bytes.fromhex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"),
        ),
        "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742",
    ),
    (
        "public",
        "ed25519",
        (bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),),
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
    ),
    (
        "sign",
        "ed25519",
        (bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"), b""),
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46b"
        "d25bf5f0595bbe24655141438e7a100b",
    ),
)


def _known(p: Provider, op: str, name: str, args: tuple) -> bytes:
    if op == "digest":
        return p.digest(name, *args)
    if op == "mac":
        return p.mac(name, *args)
    if op == "hkdf":
        return p.hkdf(name, *args)
    if op == "seal":
        return p.seal(name, *args)
    if op == "x25519":
        return p.x25519(*args)
    if op == "public":
        return p.public_key(name, *args)
    return p.sign(name, *args)


def test_every_available_provider_gives_the_standards_known_answers():
    """FIPS 180-4 and FIPS 202 ("abc"), RFC 4231 test case 2, RFC 5869 A.1 and A.3, RFC 8439
    section 2.8.2, McGrew-Viega GCM test cases 1 and 2, RFC 7748 sections 5.2 and 6.1, and RFC
    8032 TEST 1, on every provider that implements the algorithm; and each AEAD opens what it
    sealed, refusing a flipped tag."""
    ran: dict[str, int] = {}
    for p in _providers():
        for op, name, args, want in _KNOWN:
            if not p.supports(name):
                continue
            assert _known(p, op, name, args).hex() == want, (p.identity.name, name)
            ran[p.identity.name] = ran.get(p.identity.name, 0) + 1
            if op == "seal":
                key, nonce, aad, pt = args
                sealed = bytes.fromhex(want)
                assert p.open(name, key, nonce, aad, sealed) == pt
                flipped = sealed[:-1] + bytes([sealed[-1] ^ 1])
                assert _code(p.open, name, key, nonce, aad, flipped) == "auth-failed"
    # The oracle's Ed25519 runs on every host (both its answers); HACL*'s digests wherever this
    # CPython carries HACL* (3.12 and later), and the C rail and OpenSSL wherever they exist.
    assert ran.get("bcir-intree-python") == 2, ran
    if HaclCPython().supports("sha256"):
        assert ran.get("hacl-star", 0) >= 6, ran


def test_a_verification_names_the_provider_and_the_policy():
    p = InTreePython()
    sk = hashlib.sha256(b"verified").digest()
    pk, sig = p.public_key("ed25519", sk), p.sign("ed25519", sk, b"message")
    record = p.verify("ed25519", pk, b"message", sig)
    assert record.provider == p.identity and record.policy == DEFAULT_POLICY.digest()
    assert record.key == hashlib.sha256(pk).hexdigest()
    assert record.message == hashlib.sha256(b"message").hexdigest()
    assert record.signature == hashlib.sha256(sig).hexdigest()
    assert len(p.identity.digest()) == 64 and p.identity.name in p.identity.text()
    assert _code(p.verify, "ed25519", pk, b"messagE", sig) == "verify-failed"
    s_plus_l = (
        int.from_bytes(sig[32:], "little") + (2**252 + 27742317777372353535851937790883648493)
    ).to_bytes(32, "little")
    assert _code(p.verify, "ed25519", pk, b"message", sig[:32] + s_plus_l) == "verify-failed"


def test_the_hosted_provider_signs_and_verifies_every_family_it_declares():
    p = _openssl()
    if p is None:
        return
    from cryptography.hazmat.primitives.asymmetric import rsa

    from bcir.crypto.provider import RsaPrivateKey

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nums = key.private_numbers()
    private = RsaPrivateKey(nums.public_numbers.n, nums.public_numbers.e, nums.d, nums.p, nums.q)
    for name in ("rsa-pss-sha256", "rsa-pss-sha512", "rsa-pkcs1-sha256", "rsa-pkcs1-sha384"):
        sig = p.sign(name, private, b"m")
        assert isinstance(p.verify(name, private.public(), b"m", sig), Verified)
        assert _code(p.verify, name, private.public(), b"M", sig) == "verify-failed"
    assert (
        _code(
            p.verify,
            "rsa-pss-sha256",
            private.public(),
            b"m",
            p.sign("rsa-pss-sha256", private, b"m", salt_length=0),
            salt_length=32,
        )
        == "verify-failed"
    )
    weak = RsaPublicKey(private.n, 3)
    assert _code(p.verify, "rsa-pkcs1-sha256", weak, b"m", bytes(256)) == "policy"
    for name, field in (("ecdsa-p256-sha256", 32), ("ecdsa-p384-sha384", 48)):
        sk = (7).to_bytes(field, "big")
        point = p.public_key(name, sk)
        for encoding in ("der", "p1363"):
            sig = p.sign(name, sk, b"m", encoding=encoding)
            assert isinstance(p.verify(name, point, b"m", sig, encoding=encoding), Verified)
        off_curve = point[:-1] + bytes([point[-1] ^ 1])
        assert _code(p.verify, name, off_curve, b"m", p.sign(name, sk, b"m")) == "invalid-key"
    for name in ("aes-128-cbc", "aes-256-cbc"):
        key = bytes(range(int(name[4:7]) // 8))
        for message in (b"", b"x" * 15, b"x" * 16, b"y" * 33):
            sealed = p.encrypt(name, key, bytes(16), message)
            assert len(sealed) % 16 == 0 and p.decrypt(name, key, bytes(16), sealed) == message
        assert _code(p.encrypt, name, key, bytes(15), b"m") == "invalid-input"
        assert _code(p.encrypt, name, key, bytes(16), b"m", padded=False) == "invalid-input"
        assert (
            _code(p.decrypt, name, key, bytes(16), sealed[:-1] + bytes([sealed[-1] ^ 1]))
            == "auth-failed"
        )
    wrapped = p.wrap("aes-256-kw", bytes(32), bytes(range(32)))
    assert p.unwrap("aes-256-kw", bytes(32), wrapped) == bytes(range(32))
    assert (
        _code(p.unwrap, "aes-256-kw", bytes(32), wrapped[:-1] + bytes([wrapped[-1] ^ 1]))
        == "auth-failed"
    )
    assert _code(p.wrap, "aes-256-kw", bytes(32), bytes(12)) == "invalid-input"
    sealed = p.rsa_encrypt("rsa-oaep-sha256", private.public(), b"content key", label=b"L")
    assert p.rsa_decrypt("rsa-oaep-sha256", private, sealed, label=b"L") == b"content key"
    assert (
        _code(p.rsa_decrypt, "rsa-oaep-sha256", private, sealed) == "auth-failed"
    )  # another label
    assert _code(p.rsa_encrypt, "rsa-oaep-sha256", private.public(), bytes(191)) == "invalid-input"
    for name in sorted(n for n in p.algorithms() if n.startswith("ml-kem")):
        ek, seed = p.kem_keygen(name, bytes(range(64)))
        ct, ss = p.kem_encaps(name, ek)
        assert p.kem_decaps(name, seed, ct) == ss
        assert _code(p.kem_encaps, name, ek[:-1]) == "invalid-key"
    for name in sorted(n for n in p.algorithms() if n.startswith("ml-dsa")):
        seed = bytes(32)
        pk = p.public_key(name, seed)
        sig = p.sign(name, seed, b"m", context=b"ctx")
        assert isinstance(p.verify(name, pk, b"m", sig, context=b"ctx"), Verified)
        assert _code(p.verify, name, pk, b"m", sig, context=b"other") == "verify-failed"
        assert _code(p.sign, name, seed, b"m", context=bytes(256)) == "invalid-input"


# --- the vector verdicts ---------------------------------------------------------------------


def test_the_vector_verdicts_fail_closed():
    p = _Fake()

    def case(expect, check, alg="sha256", scope=None):
        return vectors.Case("synthetic", "f", 1, "t", alg, expect, check, scope)

    def refuse(code):
        def check(_p):
            raise CryptoError(code, "x")

        return check

    table = (
        ("valid", lambda _p: True, "pass"),
        ("valid", lambda _p: False, "fail"),
        ("valid", refuse("policy"), "policy"),
        ("valid", refuse("verify-failed"), "fail"),
        ("valid", refuse("provider-error"), "fail"),
        ("invalid", lambda _p: True, "fail"),
        ("invalid", lambda _p: False, "pass"),
        ("invalid", refuse("verify-failed"), "pass"),
        ("acceptable", lambda _p: True, "pass"),
        ("acceptable", refuse("invalid-key"), "pass"),
        ("acceptable", lambda _p: False, "fail"),
    )
    for expect, check, verdict in table:
        assert vectors.outcome(case(expect, check), p).verdict == verdict, (expect, verdict)
    assert vectors.outcome(case("invalid", lambda _p: True), p).detail == "accepted-invalid"
    assert vectors.outcome(case("valid", lambda _p: True, alg="sha384"), p).verdict == "unsupported"
    assert (
        vectors.outcome(case("invalid", lambda _p: True, scope="bits"), p).verdict
        == "out-of-contract"
    )
    assert vectors.outcome(case("valid", None, alg=None), p).verdict == "out-of-contract"


def _write(tmp: str, name: str, doc: dict) -> str:
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh)
    return path


def test_wycheproof_and_acvp_documents_read_into_cases_that_run():
    """A document of each shape the runner reads, built from the known answers: every valid case
    passes on the providers that implement it, and the same case with its claim falsified (a
    tag, a signature) passes as invalid only because it is refused."""
    sk = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk, sig = InTreePython().public_key("ed25519", sk), InTreePython().sign("ed25519", sk, b"")
    bad_sig = sig[:-1] + bytes([sig[-1] ^ 0x40])
    mac = hashlib.new("sha256")
    del mac
    import hmac as _hmac

    tag = _hmac.new(*_JEFE, "sha256").digest()

    def mct(name: str, seed: bytes) -> list:
        md, results = seed, []
        for _ in range(2):
            a = b = c = md
            for _ in range(1000):
                a, b, c = b, c, hashlib.new(name, a + b + c).digest()
            md = c
            results.append({"md": md.hex()})
        return results

    seed, seed384 = hashlib.sha256(b"mct").digest(), hashlib.sha384(b"mct").digest()
    results, results384 = mct("sha256", seed), mct("sha384", seed384)
    with tempfile.TemporaryDirectory() as tmp:
        wy = _write(
            tmp,
            "w.json",
            {
                "algorithm": "EDDSA",
                "testGroups": [
                    {
                        "type": "EddsaVerify",
                        "publicKey": {"curve": "edwards25519", "pk": pk.hex()},
                        "tests": [
                            {
                                "tcId": 1,
                                "msg": "",
                                "sig": sig.hex(),
                                "result": "valid",
                                "flags": [],
                            },
                            {
                                "tcId": 2,
                                "msg": "",
                                "sig": bad_sig.hex(),
                                "result": "invalid",
                                "flags": [],
                            },
                            {
                                "tcId": 3,
                                "msg": "",
                                "sig": sig.hex(),
                                "result": "invalid",
                                "flags": [],
                            },
                        ],
                    }
                ],
            },
        )
        mac_doc = _write(
            tmp,
            "m.json",
            {
                "algorithm": "HMACSHA256",
                "testGroups": [
                    {
                        "type": "MacTest",
                        "keySize": 32,
                        "tagSize": 128,
                        "tests": [
                            {
                                "tcId": 1,
                                "key": _JEFE[0].hex(),
                                "msg": _JEFE[1].hex(),
                                "tag": tag[:16].hex(),
                                "result": "valid",
                            },
                            {
                                "tcId": 2,
                                "key": _JEFE[0].hex(),
                                "msg": _JEFE[1].hex(),
                                "tag": tag[1:17].hex(),
                                "result": "invalid",
                            },
                        ],
                    }
                ],
            },
        )
        acvp = _write(
            tmp,
            "a.json",
            {
                "algorithm": "SHA2-256",
                "revision": "1.0",
                "testGroups": [
                    {
                        "testType": "MCT",
                        "mctVersion": "standard",
                        "tests": [
                            {"tcId": 7, "msg": seed.hex(), "len": 256, "resultsArray": results}
                        ],
                    },
                    {
                        "testType": "AFT",
                        "tests": [
                            {"tcId": 8, "msg": "616263", "len": 24, "md": _KNOWN[0][3]},
                            {"tcId": 9, "msg": "6162", "len": 13, "md": "00"},
                        ],
                    },
                    {
                        "testType": "LDT",
                        "tests": [{"tcId": 10, "len": 0, "md": "00", "largeMsg": {}}],
                    },
                ],
            },
        )
        acvp384 = _write(
            tmp,
            "b.json",
            {
                "algorithm": "SHA2-384",
                "revision": "1.0",
                "testGroups": [
                    {
                        "testType": "MCT",
                        "mctVersion": "standard",
                        "tests": [
                            {
                                "tcId": 1,
                                "msg": seed384.hex(),
                                "len": 384,
                                "resultsArray": results384,
                            }
                        ],
                    }
                ],
            },
        )
        ed = vectors.run(vectors.read_wycheproof(wy), InTreePython())
        assert [o.verdict for o in ed] == [
            "pass",
            "pass",
            "fail",
        ]  # tc 3 states a valid signature invalid
        assert ed[2].detail == "accepted-invalid"
        hacl = HaclCPython()
        macs = vectors.run(vectors.read_wycheproof(mac_doc), hacl)
        if hacl.supports("hmac-sha256"):
            assert [o.verdict for o in macs] == ["pass", "pass"]
        shas = vectors.run(vectors.read_acvp(acvp), hacl)
        # CPython carries HACL*'s SHA-2 from 3.12; before it the provider declares none.
        ran = "pass" if hacl.supports("sha256") else "unsupported"
        assert [o.verdict for o in shas] == [ran, ran, "out-of-contract", "out-of-contract"]
        assert [o.verdict for o in vectors.run(vectors.read_acvp(acvp384), hacl)] == [ran]


# RFC 5869 A.1 and A.3 (salt, IKM, PRK, info, OKM), and RFC 5903 §8.1's P-256 exchange
_RFC5869 = (
    (
        bytes(range(13)),
        b"\x0b" * 22,
        "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5",
        bytes(range(0xF0, 0xFA)),
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865",
    ),
    (
        b"",
        b"\x0b" * 22,
        "19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04",
        b"",
        "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8",
    ),
)
_RFC5903_I = "c88f01f510d9ac3f70a292daa2316de544e9aab8afe84049c62a9c57862d1433"
_RFC5903_GI = (
    "04dad0b65394221cf9b051e1feca5787d098dfe637fc90b9ef945d0c3772581180"
    "5271a0461cdb8252d61f1c456fa3e59ab1f45b33accf5f58389e0577b8990bb3"
)
_RFC5903_R = "c6ef9c5d78ae012a011164acb397ce2088685d8f06bf9be0b283ab46476bee53"
_RFC5903_GR = (
    "04d12dfb5289c8d4f81208b70270398c342296970a0bccb74c736fc7554494bf63"
    "56fbf3ca366cc23e8157854c13c58d6aac23f046ada30f8353e74f33039872ab"
)
_RFC5903_SHARED = "d6840f6b42f6edafd13116e0e12565202fef8e9ece7dce03812464d04b9442de"


def test_hkdf_runs_in_two_steps_and_ecdh_checks_the_peer_point():
    """TLS 1.3's key schedule runs HKDF-Extract and HKDF-Expand apart (RFC 8446 §7.1), and its
    secp256r1 and secp384r1 shares need ECDH with the peer's point checked (§4.2.8.2)."""
    ran = 0
    for p in [_StdlibHmac(), *_providers()]:
        if not p.supports("hkdf-sha256"):
            continue
        for salt, ikm, prk, info, okm in _RFC5869:
            assert p.hkdf_extract("hkdf-sha256", salt, ikm).hex() == prk, p.identity.name
            assert p.hkdf_expand("hkdf-sha256", bytes.fromhex(prk), info, 42).hex() == okm
        ran += 1
        assert _code(p.hkdf_expand, "hkdf-sha256", bytes(31), b"", 32) == "invalid-input"
        assert _code(p.hkdf_expand, "hkdf-sha256", bytes(32), b"", 0) == "invalid-input"
        assert _code(p.hkdf_expand, "hkdf-sha256", bytes(32), b"", 255 * 32 + 1) == "invalid-input"
    assert ran >= 1  # the contract's own composition over the standard library's HMAC
    # the contract around any backend
    n = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
    point = bytes.fromhex(_RFC5903_GR)
    good = bytes.fromhex(_RFC5903_I)
    fake = _Fake(ecdh=bytes(32))
    assert _code(fake.ecdh, "ecdh-p256", good, point) == "ok"
    assert _code(fake.ecdh, "ecdh-p256", good, b"\x02" + point[1:33]) == "invalid-key"
    assert _code(fake.ecdh, "ecdh-p256", good, b"\x00") == "invalid-key"
    assert _code(fake.ecdh, "ecdh-p256", good, b"\x03" + point[1:]) == "invalid-key"
    for scalar in (bytes(32), n.to_bytes(32, "big"), good[1:]):
        assert _code(fake.ecdh, "ecdh-p256", scalar, point) == "invalid-key", scalar.hex()
    assert _code(_Fake(ecdh=bytes(31)).ecdh, "ecdh-p256", good, point) == "provider-error"
    assert _code(_Fake(ecdh=bytes(32)).ecdh, "ecdh-p384", good, point) == "unsupported"
    o = _openssl()
    if o is None:
        return
    assert o.ecdh_public("ecdh-p256", good).hex() == _RFC5903_GI
    assert o.ecdh_public("ecdh-p256", bytes.fromhex(_RFC5903_R)).hex() == _RFC5903_GR
    assert o.ecdh("ecdh-p256", good, point).hex() == _RFC5903_SHARED
    assert o.ecdh("ecdh-p256", bytes.fromhex(_RFC5903_R), bytes.fromhex(_RFC5903_GI)).hex() == (
        _RFC5903_SHARED
    )
    off_curve = point[:-1] + bytes([point[-1] ^ 1])
    assert _code(o.ecdh, "ecdh-p256", good, off_curve) == "invalid-key"
    a, b = bytes(47) + b"\x05", bytes(47) + b"\x07"
    assert o.ecdh("ecdh-p384", a, o.ecdh_public("ecdh-p384", b)) == o.ecdh(
        "ecdh-p384", b, o.ecdh_public("ecdh-p384", a)
    )
    # the two shapes the vector runner reads for these families
    with tempfile.TemporaryDirectory() as tmp:
        salt, ikm, _, info, okm = _RFC5869[0]
        hk = _write(
            tmp,
            "h.json",
            {
                "algorithm": "HKDF-SHA-256",
                "testGroups": [
                    {
                        "type": "HkdfTest",
                        "keySize": 176,
                        "tests": [
                            {
                                "tcId": 1,
                                "ikm": ikm.hex(),
                                "salt": salt.hex(),
                                "info": info.hex(),
                                "size": 42,
                                "okm": okm,
                                "result": "valid",
                            }
                        ],
                    }
                ],
            },
        )
        cases = vectors.read_wycheproof(hk)
        assert sorted(c.family for c in cases) == ["HkdfExtractExpand", "HkdfTest"]
        assert [o.verdict for o in vectors.run(cases, o)] == ["pass", "pass"]
        ec = _write(
            tmp,
            "e.json",
            {
                "algorithm": "ECDH",
                "testGroups": [
                    {
                        "type": "EcdhEcpointTest",
                        "curve": "secp256r1",
                        "encoding": "ecpoint",
                        "tests": [
                            {
                                "tcId": 1,
                                "public": _RFC5903_GR,
                                "private": "00" + _RFC5903_I,
                                "shared": _RFC5903_SHARED,
                                "result": "valid",
                                "flags": [],
                            },
                            {
                                "tcId": 2,
                                "public": off_curve.hex(),
                                "private": _RFC5903_I,
                                "shared": _RFC5903_SHARED,
                                "result": "invalid",
                                "flags": ["InvalidCurveAttack"],
                            },
                        ],
                    }
                ],
            },
        )
        out = vectors.run(vectors.read_wycheproof(ec), o)
        assert [x.verdict for x in out] == ["pass", "pass"], [x.detail for x in out]
        assert out[1].detail == "refused: invalid-key"


# --- BCIR's own units, the C rail, the constant-time harness ---------------------------------


def test_bcir_own_units_equal_every_reference_provider():
    c = _intree_c()
    if c is None or not os.path.isfile(os.path.join(_ROOT, "tools", "crypto", "vectors.py")):
        return
    sys.path.insert(0, os.path.join(_ROOT, "tools", "crypto"))
    try:
        import vectors as tool  # tools/crypto/vectors.py
    finally:
        sys.path.pop(0)
    # The C rail refuses the second spelling of a signature (S + L, RFC 8032 section 5.1.7).
    sk = hashlib.sha256(b"malleable").digest()
    pk, sig = c.public_key("ed25519", sk), c.sign("ed25519", sk, b"m")
    s_plus_l = int.from_bytes(sig[32:], "little") + (
        2**252 + 27742317777372353535851937790883648493
    )
    assert (
        _code(c.verify, "ed25519", pk, b"m", sig[:32] + s_plus_l.to_bytes(32, "little"))
        == "verify-failed"
    )
    assert isinstance(c.verify("ed25519", pk, b"m", sig), Verified)
    found = {"intree-c": c, "intree-python": InTreePython(), "hacl": HaclCPython()}
    p = _openssl()
    if p is not None:
        found["openssl"] = p
    assert tool.differential(found) == []


def test_the_constant_time_harness_runs_every_path_and_knows_its_answers():
    if not os.path.isfile(os.path.join(_ROOT, "tools", "crypto", "constant_time.py")):
        return  # an installed package carries no tools/ (the harness is the checkout's)
    sys.path.insert(0, os.path.join(_ROOT, "tools", "crypto"))
    try:
        import constant_time as ct
    finally:
        sys.path.pop(0)
    with tempfile.TemporaryDirectory() as tmp:
        exe, _ = ct.build(tmp)
        if exe is None:
            return
        listed = subprocess.run([exe, "list"], capture_output=True, text=True).stdout.split()
        assert listed == [
            "sha256",
            "sha512",
            "hmac-sha256",
            "hmac-sha256-long-key",
            "ed25519-public",
            "ed25519-sign",
            "equal",
        ]
        out = subprocess.run([exe, "taint"], capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout.startswith("taint=ok paths=7"), out.stdout
        if _VALGRIND:
            verdict, detail = ct.taint(exe, True)
            assert verdict == "PASS", detail
        t, detail = ct.dudect(exe, "sha256", 1000)
        assert t is not None and t >= 0.0, detail
        assert (
            subprocess.run([exe, "dudect", "nonesuch", "1000"], capture_output=True).returncode == 2
        )


def test_the_core_imports_nothing_hosted():
    code = (
        "import sys; import bcir.crypto.policy, bcir.crypto.provider, bcir.crypto.intree, "
        "bcir.crypto.hacl, bcir.crypto.vectors; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('cryptography', 'bcir.hosted')))"
    )
    env = dict(os.environ, PYTHONPATH=_ROOT)
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=_ROOT
    )
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stdout + out.stderr


def test_ci_runs_the_vector_and_constant_time_gates_with_every_provider_required():
    path = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(path):
        return  # an installed package carries no workflow
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert "\n  crypto-providers:\n" in text
    job = text.split("\n  crypto-providers:\n", 1)[1].split("\n  # ", 1)[0]
    assert "tools/crypto/vectors.py --fetch" in job
    assert "--require openssl,hacl,intree-c,intree-python" in job
    assert "tools/crypto/constant_time.py --require-valgrind" in job
    assert "valgrind" in job and "cryptography==" in job
    assert 'python-version: "3.15"' in job  # HACL*'s HMAC is CPython 3.14's and later
