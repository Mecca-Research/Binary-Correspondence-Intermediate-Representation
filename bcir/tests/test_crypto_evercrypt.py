"""IF-19: the binding of HACL*'s full build (`bcir.hosted.crypto.evercrypt`).

The library takes a build that no test makes. So what the binding itself answers for is tested against a stand-in
(`_Stand`) that has every function of `FUNCTIONS` and holds each call to what the function's header says it reads and
writes; no library is needed. What needs one, the prototypes against its headers and the standards' known answers,
runs where `BCIR_HACL_LIBRARY` names one, returns early and says so elsewhere, and is required in the CI job
`crypto-providers`. The Wycheproof and ACVP vectors are `tools/crypto/vectors.py`'s.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
import io
import os
import re
import tempfile

from bcir.crypto.intree import Unavailable
from bcir.crypto.policy import ALGORITHMS, CURVES, DEFAULT_POLICY, CryptoError, KeyPolicy
from bcir.crypto.provider import RsaPrivateKey, Verified, ecdsa_der_encode
from bcir.hosted.crypto import evercrypt
from bcir.hosted.crypto.evercrypt import FUNCTIONS, LIBRARY, MOST, RSA_MOST_BITS, EverCrypt
from bcir.tests import test_crypto as base

_ROOT = base._ROOT
_code = base._code
#: The built library, which the tests of known answers need.
_LIBRARY = os.environ.get(LIBRARY)
_ORDER = CURVES["P-256"][1]
_N = (1 << 2047) | 1
_KEY = RsaPrivateKey(_N, 65537, 5, 0, 0)

#: What each parameter points to, as the headers say: a number of octets, or "@i" for as many as parameter i counts,
#: "bits@i" for as many as the bits that parameter i counts need, "key" for the key of the AEAD; None is a number.
_READS = {
    "EverCrypt_AEAD_encrypt_expand": (
        *(None, "key", "@3", None, "@5", None, "@7", None, "@7", 16),
    ),
    "EverCrypt_AEAD_decrypt_expand": (
        *(None, "key", "@3", None, "@5", None, "@7", None, 16, "@7"),
    ),
    "EverCrypt_Curve25519_secret_to_public": (32, 32),
    "EverCrypt_Curve25519_ecdh": (32, 32, 32),
    "EverCrypt_Ed25519_secret_to_public": (32, 32),
    "EverCrypt_Ed25519_sign": (64, 32, None, "@2"),
    "EverCrypt_Ed25519_verify": (32, None, "@1", 64),
    "Hacl_P256_validate_private_key": (32,),
    "Hacl_P256_validate_public_key": (64,),
    "Hacl_P256_dh_initiator": (64, 32),
    "Hacl_P256_dh_responder": (64, 64, 32),
    "Hacl_P256_ecdsa_sign_p256_sha2": (64, None, "@1", 32, 32),
    "Hacl_P256_ecdsa_verif_p256_sha2": (None, "@0", 64, 32, 32),
    "Hacl_RSAPSS_rsapss_skey_sign": (
        *(None, None, None, None, "bits@1", "bits@2", "bits@3", None, "@7", None, "@9", "bits@1"),
    ),
    "Hacl_RSAPSS_rsapss_pkey_verify": (
        *(None, None, None, "bits@1", "bits@2", None, None, "@6", None, "@8"),
    ),
    **{
        f"Hacl_Hash_{name}_{bits}": (bits // 8, "@2", None)
        for name in ("SHA2_hash", "SHA3_sha3")
        for bits in (256, 384, 512)
    },
    **{
        f"Hacl_HMAC_compute_{name}_{bits}": (bits // 8, "@2", None, "@4", None)
        for name in ("sha2", "sha3")
        for bits in (256, 384, 512)
    },
}


class _Function:
    """One function of the stand-in: it takes what its prototype takes, and its arrays are as long as it reads them."""

    def __init__(self, stand: _Stand, name: str) -> None:
        self.stand, self.name = stand, name
        self.restype, self.argtypes = "undeclared", None

    def __call__(self, *args):
        assert (self.restype, *self.argtypes) == FUNCTIONS[self.name], self.name
        assert len(args) == len(self.argtypes), self.name
        arrays = []
        for i, (arg, kind) in enumerate(zip(args, self.argtypes, strict=True)):
            if kind in (ctypes.c_uint8, ctypes.c_uint32):
                assert type(arg) is int and kind(arg).value == arg, (self.name, i, arg)
                continue
            reads = _READS[self.name][i]
            if reads == "key":
                reads = {0: 16, 1: 32, 2: 32}[args[0]]
            elif isinstance(reads, str):
                unit, _, at = reads.partition("@")
                reads = (args[int(at)] + 7) // 8 if unit == "bits" else args[int(at)]
            assert arg._type_ is ctypes.c_uint8 and len(arg) == reads, (self.name, i, len(arg))
            arrays.append(arg)
        assert len(set(map(id, arrays))) == len(arrays), f"{self.name}: two parameters overlap"
        self.stand.calls.append((self.name, args))
        answer = self.stand.answers.get(self.name, {ctypes.c_bool: True, ctypes.c_uint8: 0})
        if isinstance(answer, dict):
            return answer.get(self.restype)
        return answer(*args) if callable(answer) else answer


class _Stand:
    """A stand-in for the library: `answers` has what a function answers, `calls` what was asked."""

    def __init__(self, **answers) -> None:
        self.answers, self.calls, self.without = answers, [], ()

    def __getattr__(self, name: str) -> _Function:
        if name not in FUNCTIONS or name in self.without:
            raise AttributeError(name)
        function = _Function(self, name)
        setattr(self, name, function)
        return function

    def asked(self, name: str) -> list:
        return [args for asked, args in self.calls if asked == name]


@contextlib.contextmanager
def _patched(where, **names):
    kept = {name: getattr(where, name) for name in names}
    for name, value in names.items():
        setattr(where, name, value)
    try:
        yield
    finally:
        for name, value in kept.items():
            setattr(where, name, value)


@contextlib.contextmanager
def _named(path: str | None):
    """The environment variable, set to `path` or not set."""
    kept = os.environ.pop(LIBRARY, None)
    if path is not None:
        os.environ[LIBRARY] = path
    try:
        yield
    finally:
        os.environ.pop(LIBRARY, None)
        if kept is not None:
            os.environ[LIBRARY] = kept


def _binding(policy: KeyPolicy = DEFAULT_POLICY, **answers) -> tuple[EverCrypt, _Stand]:
    """A provider over a stand-in, asked for nothing yet."""
    stand = _Stand(**answers)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "libevercrypt.so")
        with open(path, "wb") as fh:
            fh.write(b"a library")
        with _patched(evercrypt.ctypes, CDLL=lambda _: stand):
            p = EverCrypt(path, policy=policy)
    assert stand.calls[0][0] == "EverCrypt_AutoConfig2_init"
    stand.calls.clear()
    return p, stand


def _unavailable(*args) -> str:
    try:
        EverCrypt(*args)
    except Unavailable as exc:
        return str(exc)
    raise AssertionError(f"a provider without its library: {args}")


def _provider() -> EverCrypt | None:
    if not _LIBRARY:
        print(f"skipped: {LIBRARY} names no built libevercrypt.so, so HACL* itself is not run")
        return None
    return EverCrypt(_LIBRARY)


# --- the library -----------------------------------------------------------------------------


def test_without_its_library_the_provider_is_unavailable():
    with _named(None):
        assert LIBRARY in _unavailable()
    with tempfile.TemporaryDirectory() as tmp:
        other = os.path.join(tmp, "libevercrypt.so")
        with _named(os.path.join(tmp, "nowhere.so")):
            assert "nowhere.so is not a file" in _unavailable()
        with open(other, "wb") as fh:
            fh.write(b"no library")
        assert "does not load" in _unavailable(other)
        with _named(other):  # the variable is asked where the caller names none
            assert "does not load" in _unavailable()
        # a name that the system could find elsewhere is not looked for
        asked = []
        with _patched(evercrypt.ctypes, CDLL=lambda path: asked.append(path) or _Stand()):
            assert "is not a file" in _unavailable("libc.so.6") and asked == []
            EverCrypt(other)
            assert asked == [os.path.abspath(other)]
            for name in FUNCTIONS:
                stand = _Stand()
                stand.without = (name,)
                with _patched(evercrypt.ctypes, CDLL=lambda _, stand=stand: stand):
                    assert f"has no {name}" in _unavailable(other)


def test_the_identity_is_the_librarys_file_and_is_not_cpythons():
    p, _ = _binding()
    assert p.identity.build == hashlib.sha256(b"a library").hexdigest() and p.identity.verified
    # the differential of `tools/crypto/vectors.py` files its answers by this name
    assert p.identity.name == "evercrypt" != base.HaclCPython().identity.name


def test_aes_gcm_is_declared_only_where_the_library_answers_for_it():
    gcm = {"aes-128-gcm", "aes-256-gcm"}
    p, _ = _binding()
    assert gcm <= p.algorithms() and p.absent.keys() == {"aes-192-gcm"}
    assert p.algorithms() <= ALGORITHMS.keys() and "aes-192-gcm" not in p.algorithms()
    for status in (1, 2):
        p, _ = _binding(
            EverCrypt_AEAD_encrypt_expand=lambda a, *_, status=status: 0 if a == 2 else status,
            EverCrypt_AutoConfig2_has_movbe=False,
            EverCrypt_AutoConfig2_has_avx=False,
        )
        assert not gcm & p.algorithms() and gcm <= p.absent.keys()
        assert "chacha20-poly1305" in p.algorithms()
        why = p.absent["aes-256-gcm"]
        assert why.endswith("without: avx, movbe") if status == 1 else why.endswith("error 2")
        assert _code(p.seal, "aes-256-gcm", bytes(32), bytes(12), b"", b"") == "unsupported"
    # each of the two sizes is asked for
    p, _ = _binding(EverCrypt_AEAD_encrypt_expand=lambda a, *_: int(a == 1))
    assert "aes-128-gcm" in p.algorithms() and "aes-256-gcm" not in p.algorithms()


# --- what is checked before a call -----------------------------------------------------------


class _Long(bytes):
    """Octets that say of themselves that they are more than 32 bits count."""

    def __len__(self) -> int:
        return MOST + 1


def test_every_call_is_as_its_header_has_it():
    """The stand-in holds each array to the length that the function reads; here every family runs through it, empty
    inputs too, and the numbers of the algorithms are the headers'."""
    p, stand = _binding()
    for message in (b"", b"m" * 200):
        for name in ("sha256", "sha384", "sha512", "sha3-256", "sha3-384", "sha3-512"):
            assert len(p.digest(name, message)) == ALGORITHMS[name].size
            assert len(p.mac(f"hmac-{name}", message, message)) == ALGORITHMS[name].size
            assert name[-3:] in stand.calls[-2][0] and name[-3:] in stand.calls[-1][0]
            assert ("3_" in stand.calls[-1][0].split("sha")[1]) == name.startswith("sha3-")
        for name, number, size in (
            ("aes-128-gcm", 0, 16),
            ("aes-256-gcm", 1, 32),
            ("chacha20-poly1305", 2, 32),
        ):
            sealed = p.seal(name, bytes(size), bytes(12), message, message)
            assert stand.calls[-1][1][0] == number and len(sealed) == len(message) + 16
            assert p.open(name, bytes(size), bytes(12), message, sealed) == bytes(len(message))
            assert stand.calls[-1][1][0] == number
        assert len(p.sign("ed25519", bytes(32), message)) == 64
        assert isinstance(p.verify("ed25519", bytes(32), message, bytes(64)), Verified)
        for digest, number in (("sha256", 1), ("sha384", 2), ("sha512", 3)):
            for salt in (0, 32):
                name = f"rsa-pss-{digest}"
                made = p.sign(name, _KEY, message, salt_length=salt)
                assert len(made) == 256 and stand.calls[-1][1][0] == number
                assert p.verify(name, _KEY.public(), message, made, salt_length=salt)
                args = stand.calls[-1][1]
                assert args[0] == number and args[1:3] == (2048, 17) and args[5] == salt
                assert bytes(args[4]) == b"\x01\x00\x01"
    one = (1).to_bytes(32, "big")
    point = p.public_key("ecdsa-p256-sha256", one)
    assert point[:1] == b"\4" and len(point) == 65 and p.ecdh_public("ecdh-p256", one) == point
    assert p.verify("ecdsa-p256-sha256", point, b"m", ecdsa_der_encode(3, 4))
    r, s = stand.calls[-1][1][3:]
    assert (bytes(r)[-1], bytes(s)[-1]) == (3, 4)  # each where it belongs
    assert p.public_key("rsa-pss-sha256", _KEY) == _KEY.public()
    with _patched(p, _random=lambda size: one[-size:]):
        assert len(p._sign(ALGORITHMS["ecdsa-p256-sha256"], one, b"m", "p1363", None, b"")) == 64
    p.public_key("ed25519", bytes(32))
    p.x25519_public(bytes(32))
    p.ephemeral("x25519")
    never = {name for name in FUNCTIONS if "AutoConfig2" in name}
    _code(p.x25519, bytes(32), bytes(32))  # refused by the contract: the stand-in's secret is zero
    _code(p.ecdh, "ecdh-p256", one, point)
    assert {name for name, _ in stand.calls} == FUNCTIONS.keys() - never


def test_a_length_that_the_function_does_not_read_stops_before_the_call():
    p, stand = _binding()
    of, ok, one = ALGORITHMS, bytes(32), (1).to_bytes(32, "big")
    gcm, chacha, ed, ec = (
        of[n] for n in ("aes-128-gcm", "chacha20-poly1305", "ed25519", "ecdsa-p256-sha256")
    )
    pss, x, dh = of["rsa-pss-sha256"], of["x25519"], of["ecdh-p256"]
    public, long = _KEY.public(), _Long(b"long")
    wrong = [
        (p._digest, of["sha256"], long),
        (p._mac, of["hmac-sha256"], long, b""),
        (p._mac, of["hmac-sha256"], b"", long),
        (p._seal, gcm, bytes(17), bytes(12), b"", b""),
        (p._seal, chacha, bytes(31), bytes(12), b"", b""),
        (p._seal, gcm, bytes(16), b"", b"", b""),
        (p._seal, gcm, bytes(16), bytes(12), long, b""),
        (p._open, gcm, bytes(15), bytes(12), b"", bytes(16), 16),
        (p._open, gcm, bytes(16), b"", b"", bytes(16), 16),
        (p._open, gcm, bytes(16), bytes(12), b"", bytes(15), 16),
        (p._open, gcm, bytes(16), bytes(12), long, bytes(16), 16),
        # the library itself does not look at this one
        *((p._seal, chacha, ok, bytes(n), b"", b"") for n in (8, 11, 13, 24)),
        *((p._open, chacha, ok, bytes(n), b"", bytes(16), 16) for n in (8, 11, 13, 24)),
        *((p._x25519, x, bytes(a), bytes(b)) for a, b in ((31, 32), (32, 31), (33, 32), (32, 33))),
        (p._x25519_public, x, bytes(31)),
        (p._ecdh, dh, bytes(31), bytes(65)),
        (p._ecdh, dh, one, bytes(64)),
        (p._ecdh_public, dh, bytes(33)),
        (p._public_key, ed, bytes(31)),
        (p._sign, ed, bytes(33), b"", "der", None, b""),
        (p._sign, ed, ok, long, "der", None, b""),
        (p._verify, ed, bytes(31), b"", bytes(64), None),
        (p._verify, ed, ok, b"", bytes(63), None),
        (p._verify, ed, ok, long, bytes(64), None),
        (p._verify, ec, bytes(64), b"", b"", (1, 1)),
        (p._sign_p256, bytes(31), b"", one),
        (p._sign_p256, one, b"", bytes(31)),
        (p._sign_p256, one, long, one),
        (p._verify, pss, public, b"", bytes(255), 32),
        (p._verify, pss, public, long, bytes(256), 32),
        (p._sign_pss, pss, _KEY, long, b""),
    ]
    for function, *args in wrong:
        found = _code(function, *args)
        assert found == "invalid-input", (function.__name__, args[0].name, found)
        assert stand.calls == [], function.__name__


def test_an_rsa_key_that_the_library_has_no_room_for_stops_before_the_call():
    p, stand = _binding()
    pss, n = ALGORITHMS["rsa-pss-sha256"], _N
    for d in (0, n, n + 1, -1):
        key = RsaPrivateKey(n, 65537, d, 0, 0)
        assert _code(p.sign, "rsa-pss-sha256", key, b"m") == "invalid-key", d
    huge = (1 << RSA_MOST_BITS) | 1
    for key in (RsaPrivateKey(huge, 65537, 5, 0, 0), RsaPrivateKey(0, 65537, 5, 0, 0)):
        size = (key.n.bit_length() + 7) // 8
        assert _code(p._verify, pss, key.public(), b"", bytes(size), 32) == "invalid-key"
        assert _code(p._sign_pss, pss, key, b"", b"") == "invalid-key"
    assert stand.calls == []
    # one bit fewer is taken; and how long the private exponent is stays with its owner
    most = RsaPrivateKey(huge >> 1 | 1, 65537, 5, 0, 0)
    assert len(p._sign_pss(pss, most, b"", b"")) == RSA_MOST_BITS // 8
    bits, _, of_d = stand.calls[-1][1][1:4]
    assert bits == of_d == RSA_MOST_BITS


# --- what the library answers ----------------------------------------------------------------


def test_what_the_library_refuses_is_refused():
    point, one = b"\4" + bytes(64), (1).to_bytes(32, "big")
    der = ecdsa_der_encode(1, 1)
    false = {name: False for name, (result, *_) in FUNCTIONS.items() if result is ctypes.c_bool}
    p, stand = _binding(**false)
    public = _KEY.public()
    assert _code(p.verify, "ed25519", bytes(32), b"m", bytes(64)) == "verify-failed"
    assert _code(p.verify, "rsa-pss-sha256", public, b"m", bytes(256)) == "verify-failed"
    assert _code(p.verify, "ecdsa-p256-sha256", point, b"m", der) == "invalid-key"
    assert stand.asked("Hacl_P256_ecdsa_verif_p256_sha2") == []
    assert _code(p.x25519, one, one) == "invalid-key"
    assert _code(p.ecdh, "ecdh-p256", one, point) == "invalid-key"
    assert _code(p.ecdh_public, "ecdh-p256", one) == "invalid-key"
    assert _code(p.sign, "rsa-pss-sha256", _KEY, b"m") == "invalid-key"
    p, _ = _binding(**{**false, "Hacl_P256_validate_public_key": True})
    assert _code(p.verify, "ecdsa-p256-sha256", point, b"m", der) == "verify-failed"
    p, _ = _binding(Hacl_P256_ecdsa_sign_p256_sha2=False)
    assert _code(p.sign, "ecdsa-p256-sha256", one, b"m") == "provider-error"
    for status, code in ((1, "provider-error"), (3, "auth-failed"), (4, "provider-error")):
        p, _ = _binding(EverCrypt_AEAD_decrypt_expand=status)
        args = ("chacha20-poly1305", bytes(32), bytes(12), b"", bytes(20))
        assert _code(p.open, *args) == code
        p.seal(*args)
        p._lib.answers["EverCrypt_AEAD_encrypt_expand"] = status
        assert _code(p.seal, *args) == code


def test_ecdsas_secret_number_is_drawn_until_it_is_one_and_never_twice():
    drawn = [
        bytes(32),
        _ORDER.to_bytes(32, "big"),
        (7).to_bytes(32, "big"),
        (9).to_bytes(32, "big"),
    ]
    valid = lambda k: 0 < int.from_bytes(bytes(k), "big") < _ORDER  # noqa: E731
    p, stand = _binding(Hacl_P256_validate_private_key=valid)
    draws = iter(drawn)
    with _patched(p, _random=lambda size: next(draws)):
        for _ in range(2):
            p.sign("ecdsa-p256-sha256", (1).to_bytes(32, "big"), b"m")
    used = [bytes(args[4]) for args in stand.asked("Hacl_P256_ecdsa_sign_p256_sha2")]
    assert used == drawn[2:]
    with _patched(p, _random=bytes):  # a source of zeros is broken
        assert _code(p.sign, "ecdsa-p256-sha256", b"\0" * 31 + b"\1", b"m") == "provider-error"
    assert EverCrypt._random is os.urandom
    # and so is the salt of RSASSA-PSS
    with _patched(p, _random=lambda size: b"S" * size):
        p.sign("rsa-pss-sha384", _KEY, b"m")
    assert bytes(stand.calls[-1][1][8]) == b"S" * 48


def _toy(a, key, nonce, nonce_len, aad, aad_len, text, size, out, tag):
    """A cipher with a key stream, and a tag over all that AES-GCM's is over."""
    stream = hashlib.shake_256(bytes(key) + bytes(nonce)).digest(size)
    out[:] = bytes(x ^ y for x, y in zip(bytes(text), stream, strict=True))
    tag[:] = hashlib.sha256(bytes(key) + bytes(nonce) + bytes(aad) + bytes(out)).digest()[:16]
    return 0


def _short_tags(p: EverCrypt) -> None:
    name, key, nonce = "aes-128-gcm", bytes(range(16)), bytes(12)
    for text in (b"", b"t", b"a text longer than one block of the cipher"):
        sealed = p.seal(name, key, nonce, b"aad", text)
        for size in (12, 13, 15):
            cut = sealed[: len(text) + size]
            assert p.open(name, key, nonce, b"aad", cut, tag_size=size) == text
            for at in (0, len(text), len(cut) - 1):
                bad = cut[:at] + bytes([cut[at] ^ 1]) + cut[at + 1 :]
                assert _code(p.open, name, key, nonce, b"aad", bad, tag_size=size) == "auth-failed"
            assert _code(p.open, name, key, nonce, b"AAD", cut, tag_size=size) == "auth-failed"


def test_a_tag_cut_short_is_held_to_the_first_octets_of_the_whole_one():
    """EverCrypt compares whole tags alone; the binding opens a shorter one by sealing twice."""
    p, stand = _binding(EverCrypt_AEAD_encrypt_expand=_toy)
    _short_tags(p)
    assert stand.asked("EverCrypt_AEAD_decrypt_expand") == []
    # no tag at all is none
    gcm = ALGORITHMS["aes-128-gcm"]
    assert _code(p._open, gcm, bytes(16), bytes(12), b"", b"text", 0) == "auth-failed"


# --- HACL* itself, where it is built ---------------------------------------------------------


def _prototype(text: str) -> tuple:
    """(result, parameters) of a C declaration, in `ctypes`."""
    kinds = {
        "void": None,
        "bool": ctypes.c_bool,
        "uint8_t": ctypes.c_uint8,
        "uint32_t": ctypes.c_uint32,
        "EverCrypt_Error_error_code": ctypes.c_uint8,
        "Spec_Agile_AEAD_alg": ctypes.c_uint8,
        "Spec_Hash_Definitions_hash_alg": ctypes.c_uint8,
    }
    result, parameters = re.fullmatch(r"(\w+)\s+\w+\(([^)]*)\)", text.strip()).groups()
    found = [kinds[result]]
    for parameter in parameters.split(",") if parameters != "void" else ():
        kind, star, _ = re.fullmatch(r"\s*(\w+)\s+(\*?)(\w+)\s*", parameter).groups()
        found.append(ctypes.POINTER(kinds[kind]) if star else kinds[kind])
    return tuple(found)


def test_the_prototypes_are_the_headers():
    assert _prototype("void\nf(uint8_t *a,\n  uint32_t b\n)") == (
        None,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
    )
    if _provider() is None:
        return
    at, declared = os.path.dirname(_LIBRARY), {}
    for name in sorted(os.listdir(at)):
        if name.endswith(".h"):
            with open(os.path.join(at, name), encoding="utf-8") as fh:
                for text, function in re.findall(r"^(\w+\s+(\w+)\([^)]*\));", fh.read(), re.M):
                    declared[function] = text
    for name, prototype in FUNCTIONS.items():
        assert _prototype(declared[name]) == prototype, name


#: RFC 6979 §A.2.5: P-256 with SHA-256 over "sample" (the private key, its point, k, r and s)
_RFC6979 = tuple(
    map(
        bytes.fromhex,
        (
            "c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721",
            "0460fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6"
            "7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299",
            "a6e3c57dd01abe90086538398355dd4c3b17aa873382b0f24d6129493d8aad60",
            "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716"
            "f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8",
        ),
    )
)


def test_hacl_gives_the_standards_known_answers():
    p = _provider()
    if p is None:
        return
    ran = 0
    for op, name, args, want in base._KNOWN:
        if p.supports(name):
            assert base._known(p, op, name, args).hex() == want, name
            ran += 1
            if op == "seal":
                key, nonce, aad, text = args
                sealed = bytes.fromhex(want)
                assert p.open(name, key, nonce, aad, sealed) == text
                bad = sealed[:-1] + bytes([sealed[-1] ^ 1])
                assert _code(p.open, name, key, nonce, aad, bad) == "auth-failed"
    assert ran == len(base._KNOWN) - (0 if p.supports("aes-128-gcm") else 2)
    private, point, k, pair = _RFC6979
    assert p.public_key("ecdsa-p256-sha256", private) == point
    assert p._sign_p256(private, b"sample", k) == pair
    i, r = bytes.fromhex(base._RFC5903_I), bytes.fromhex(base._RFC5903_R)
    gi, gr = bytes.fromhex(base._RFC5903_GI), bytes.fromhex(base._RFC5903_GR)
    assert p.ecdh_public("ecdh-p256", i) == gi and p.ecdh_public("ecdh-p256", r) == gr
    assert (
        p.ecdh("ecdh-p256", i, gr).hex() == base._RFC5903_SHARED == p.ecdh("ecdh-p256", r, gi).hex()
    )
    off = gr[:-1] + bytes([gr[-1] ^ 1])
    assert _code(p.ecdh, "ecdh-p256", i, off) == "invalid-key"
    assert _code(p.verify, "ecdsa-p256-sha256", off, b"", ecdsa_der_encode(1, 1)) == "invalid-key"
    assert _code(p.x25519, i, bytes(32)) == "invalid-key"
    if p.supports("aes-128-gcm"):
        _short_tags(p)


def _prime(seed: bytes) -> int:
    """A prime of 1024 bits, the same for a seed, whose product with another has 2048."""
    at = int.from_bytes(hashlib.shake_256(seed).digest(128), "big") | 3 << 1022 | 1
    while any(at % small == 0 for small in (3, 5, 7, 11, 13, 17, 19)) or pow(2, at - 1, at) != 1:
        at += 2
    return at


def test_hacl_signs_and_verifies_every_family():
    p = _provider()
    if p is None:
        return
    a, b, e = _prime(b"a"), _prime(b"b"), 65537
    rsa = RsaPrivateKey(a * b, e, pow(e, -1, (a - 1) * (b - 1)), a, b)
    keys = {
        "ed25519": bytes(range(32)),
        "ecdsa-p256-sha256": (7).to_bytes(32, "big"),
        **{f"rsa-pss-{digest}": rsa for digest in ("sha256", "sha384", "sha512")},
    }
    assert keys.keys() == {n for n in p.algorithms() if ALGORITHMS[n].kind == "signature"}
    others = [q for q in (base._openssl(), base._intree_c()) if q is not None]
    for name, private in keys.items():
        public = p.public_key(name, private)
        for message in (b"", b"m" * 1000):
            made = p.sign(name, private, message)
            for q in (p, *others):
                if q.supports(name):
                    assert isinstance(q.verify(name, public, message, made), Verified), name
                    assert _code(q.verify, name, public, message + b".", made) == "verify-failed"
    name = "rsa-pss-sha256"
    made = p.sign(name, rsa, b"m", salt_length=0)
    assert p.verify(name, rsa.public(), b"m", made, salt_length=0)
    assert _code(p.verify, name, rsa.public(), b"m", made) == "verify-failed"
    # a private exponent of another key signs nothing that its public key verifies
    assert _code(p.sign, name, RsaPrivateKey(rsa.n, e, rsa.d - 2, a, b), b"m") == "invalid-key"


# --- the gate and its CI job -----------------------------------------------------------------


def _tool():
    path = os.path.join(_ROOT, "tools", "crypto", "vectors.py")
    if not os.path.isfile(path):
        return None  # an installed package carries no tools/
    spec = importlib.util.spec_from_file_location("bcir_crypto_vectors_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_gate_has_the_provider_and_a_missing_library_is_no_pass():
    tool = _tool()
    if tool is None:
        return
    assert "evercrypt" in tool.PROVIDERS and tool.FLOORS.keys() == set(tool.PROVIDERS)
    with _named(None):
        assert LIBRARY in tool.available("evercrypt")
        said = io.StringIO()
        none = lambda *_: []  # noqa: E731
        with (
            _patched(tool, _digest=lambda _: tool.DIGEST, cases=none, differential=none),
            _patched(tool, PROVIDERS=("evercrypt",)),
            contextlib.redirect_stdout(said),
        ):
            assert tool.run("", set()) == 0 and tool.run("", {"evercrypt"}) == 1
        assert "FAIL: evercrypt: UNAVAILABLE" in said.getvalue()


def test_hacls_sources_are_refused_unless_they_are_the_pinned_ones():
    tool = _tool()
    if tool is None:
        return
    files = {"dist/gcc-compatible/configure": b"#!", "dist/karamel/k.h": b"k", "LICENSE": b"L"}

    def write(root: str, name: str, body: bytes) -> None:
        path = os.path.join(root, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(body)

    def fetch(where: str, **names) -> int:
        quiet = io.StringIO()
        with _patched(tool, **names), contextlib.redirect_stdout(quiet):
            with contextlib.redirect_stderr(quiet):
                return tool.fetch_hacl(where)

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src")
        for name, body in files.items():
            write(src, name, body)
        os.chmod(os.path.join(src, "dist", "gcc-compatible", "configure"), 0o755)
        pin = tool._hacl_digest(src)
        asked = []

        def checkout(d, name, repo, commit, patterns):
            asked.append((repo, commit, patterns))
            return src

        given = {"_checkout": checkout, "HACL_DIGEST": pin}
        out = os.path.join(tmp, "a")
        assert fetch(out, **given) == 0 and fetch(out, **given) == 0
        # asked for once, at the pinned commit, and what is fetched can be configured
        assert asked == [(tool.HACL_REPO, tool.HACL, tool.HACL_TREES + tool.HACL_FILES)]
        assert os.access(os.path.join(out, "hacl-star/dist/gcc-compatible/configure"), os.X_OK)
        for name, body in (("dist/karamel/k.h", b"K"), ("dist/karamel/more.h", b"")):
            other = os.path.join(tmp, name.replace("/", "-"))
            assert fetch(other, **given) == 0
            write(os.path.join(other, "hacl-star"), name, body)
            assert fetch(other, **given) == 1, name  # and what is there is left there
            assert os.path.isfile(os.path.join(other, "hacl-star", "LICENSE"))
        assert fetch(os.path.join(tmp, "b"), **{**given, "HACL_DIGEST": "0" * 64}) == 1
        assert fetch(os.path.join(tmp, "c"), **{**given, "_checkout": lambda *_: None}) == 1
        if hasattr(os, "symlink") and os.name == "posix":
            os.symlink("k.h", os.path.join(src, "dist", "karamel", "link.h"))
            assert fetch(os.path.join(tmp, "d"), **given) == 1
            try:
                tool._hacl_digest(src)
            except OSError as exc:  # a build might follow it to what no digest covers
                assert "link.h is a link" in str(exc)
            else:
                raise AssertionError("a link among the sources")


def test_ci_builds_the_pinned_hacl_and_requires_it():
    tool = _tool()
    path = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if tool is None or not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        job = (
            fh.read().split("\n  crypto-providers:\n", 1)[1].split("\n  pkix-conformance:\n", 1)[0]
        )
    assert f"key: crypto-hacl-{tool.HACL}-" in job
    steps = [
        "tools/crypto/vectors.py --fetch-hacl build/crypto-hacl",
        "cp -a build/crypto-hacl/hacl-star build/crypto-hacl-build",
        "./configure",
        "make -j 2 libevercrypt.so",
        "--require bcir.tests.test_crypto_evercrypt:_LIBRARY",
        "tools/crypto/vectors.py --run build/crypto-vectors",
    ]
    found = [job.index(step) for step in steps]
    assert found == sorted(found)
    for name in ("prototypes_are_the_headers", "known_answers", "verifies_every_family"):
        assert name in job  # what returns early without the library runs here
    required = re.search(r"--require (\S+) --json-out build/crypto-vectors-report", job)
    assert required and set(required.group(1).split(",")) == set(tool.PROVIDERS)
    library = "build/crypto-hacl-build/dist/gcc-compatible/libevercrypt.so"
    assert job.count(f"{LIBRARY}: {library}") == 2
