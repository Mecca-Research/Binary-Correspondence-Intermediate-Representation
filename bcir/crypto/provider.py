"""IF-19: the provider contract.

A provider is one implementation of the registered algorithms (`bcir.crypto.policy`). The
contract is this module's `Provider`: its public methods admit the algorithm through the key
policy, check every length and range the algorithm defines, bound every input where it enters,
and only then call the backend's private method. Whatever the backend raises that the adapter
did not translate becomes `provider-error`: an operation that fails is refused, never accepted
(fail closed, L1). So every provider refuses the same inputs for the same reason, and a vector
run compares providers on what is left: the arithmetic.

Every successful verification returns a `Verified` record that names the provider's identity
and the policy's digest; a certificate that relies on a signature carries that record, so it
says which implementation checked it and under which policy.

Key encodings are fixed by the contract, one per family:

* Ed25519, X25519: the raw 32-octet keys of RFC 8032 and RFC 7748;
* ECDSA and ECDH: an uncompressed SEC1 point (``04 || X || Y``) and a big-endian private scalar
  of the field's length; signatures in DER (``ECDSA-Sig-Value``, read strictly here) or IEEE
  P1363; an ECDH shared secret is the x-coordinate of the shared point;
* RSA: `RsaPublicKey` / `RsaPrivateKey` integers;
* ML-KEM: the encapsulation key, and the 64-octet seed ``d || z`` as the private key;
* ML-DSA: the public key, and the 32-octet seed as the private key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac as _hmac
import json
import os

from bcir.crypto.policy import (
    CURVES,
    DEFAULT_POLICY,
    DIGEST_SIZE,
    MLDSA_SIZES,
    MLKEM_SIZES,
    Algorithm,
    CryptoError,
    KeyPolicy,
)


@dataclasses.dataclass(frozen=True)
class ProviderIdentity:
    """Who computed a result: recorded in every certificate that uses a provider.

    `build` identifies the exact binary or source (a SHA-256 over the library file, or over
    the sources and the compiler's version); `verified` says whether the implementation is
    formally verified.
    """

    name: str
    implementation: str
    version: str
    build: str
    verified: bool

    def canonical(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    def text(self) -> str:
        return f"{self.name} ({self.implementation}; {self.version}; build {self.build[:16]})"


@dataclasses.dataclass(frozen=True)
class Verified:
    """A signature that verified: what, by which provider, under which policy, over what."""

    algorithm: str
    provider: ProviderIdentity
    policy: str
    key: str
    message: str
    signature: str


@dataclasses.dataclass(frozen=True)
class RsaPublicKey:
    n: int
    e: int


@dataclasses.dataclass(frozen=True)
class RsaPrivateKey:
    n: int
    e: int
    d: int
    p: int
    q: int

    def public(self) -> RsaPublicKey:
        return RsaPublicKey(self.n, self.e)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def _key_bytes(key) -> bytes:
    if isinstance(key, RsaPublicKey):
        width = (key.n.bit_length() + 7) // 8
        return key.n.to_bytes(width, "big") + key.e.to_bytes((key.e.bit_length() + 7) // 8, "big")
    return bytes(key)


# --- ECDSA signature encodings ---------------------------------------------------------------


def _der_length(sig: bytes, at: int) -> tuple[int, int]:
    if at >= len(sig):
        raise CryptoError("verify-failed", "a DER length is missing")
    first = sig[at]
    if first < 0x80:
        return first, at + 1
    count = first & 0x7F
    if count == 0 or count > 2 or at + 1 + count > len(sig):
        raise CryptoError("verify-failed", "a DER length is indefinite or too long")
    value = int.from_bytes(sig[at + 1 : at + 1 + count], "big")
    if value < 0x80 or (count == 2 and value < 0x100):
        raise CryptoError("verify-failed", "a DER length is not minimal")
    return value, at + 1 + count


def _der_integer(sig: bytes, at: int) -> tuple[int, int]:
    if at >= len(sig) or sig[at] != 0x02:
        raise CryptoError("verify-failed", "an INTEGER is expected")
    length, at = _der_length(sig, at + 1)
    body = sig[at : at + length]
    if length == 0 or len(body) != length:
        raise CryptoError("verify-failed", "an INTEGER is empty or truncated")
    if body[0] & 0x80:
        raise CryptoError("verify-failed", "an INTEGER is negative")
    if length > 1 and body[0] == 0 and not body[1] & 0x80:
        raise CryptoError("verify-failed", "an INTEGER is not minimal")
    return int.from_bytes(body, "big"), at + length


def ecdsa_der_decode(sig: bytes) -> tuple[int, int]:
    """(r, s) from a DER ``ECDSA-Sig-Value`` (RFC 5480 / RFC 3279), refusing every other
    spelling: BER lengths, non-minimal or negative integers, and trailing octets."""
    sig = bytes(sig)
    if not sig or sig[0] != 0x30:
        raise CryptoError("verify-failed", "an ECDSA-Sig-Value is a SEQUENCE")
    length, at = _der_length(sig, 1)
    if at + length != len(sig):
        raise CryptoError("verify-failed", "the SEQUENCE's length is not the signature's")
    r, at = _der_integer(sig, at)
    s, at = _der_integer(sig, at)
    if at != len(sig):
        raise CryptoError("verify-failed", "octets follow the second INTEGER")
    return r, s


def _der_int(value: int) -> bytes:
    body = value.to_bytes(value.bit_length() // 8 + 1, "big")
    return b"\x02" + _der_len(len(body)) + body


def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    body = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(body)]) + body


def ecdsa_der_encode(r: int, s: int) -> bytes:
    body = _der_int(r) + _der_int(s)
    return b"\x30" + _der_len(len(body)) + body


def ecdsa_signature(alg: Algorithm, signature: bytes, encoding: str) -> tuple[int, int]:
    """(r, s) from a signature in `encoding` ('der' or 'p1363'), each in [1, n-1]."""
    field, order = CURVES[alg.curve]
    if encoding == "der":
        r, s = ecdsa_der_decode(signature)
    elif encoding == "p1363":
        if len(signature) != 2 * field:
            raise CryptoError(
                "verify-failed", f"a P1363 signature on {alg.curve} has {2 * field} octets"
            )
        r, s = int.from_bytes(signature[:field], "big"), int.from_bytes(signature[field:], "big")
    else:
        raise CryptoError("invalid-input", f"unknown ECDSA signature encoding {encoding!r}")
    if not (0 < r < order and 0 < s < order):
        raise CryptoError("verify-failed", "r or s is outside [1, n-1]")
    return r, s


def ecdsa_point(alg: Algorithm, point: bytes) -> bytes:
    field = CURVES[alg.curve][0]
    point = bytes(point)
    if len(point) != 1 + 2 * field or point[0] != 0x04:
        raise CryptoError("invalid-key", f"an EC key on {alg.curve} is an uncompressed point")
    return point


# --- the contract ----------------------------------------------------------------------------


class Provider:
    """The provider contract. Subclasses set `identity`, implement `algorithms()` and the
    private methods of the families they implement; the public methods are the contract."""

    identity: ProviderIdentity

    def __init__(self, policy: KeyPolicy = DEFAULT_POLICY) -> None:
        self.policy = policy

    # what the backend implements
    def algorithms(self) -> frozenset[str]:
        raise NotImplementedError

    def supports(self, name: str) -> bool:
        return name in self.algorithms() and name in self.policy.allowed

    # the envelope
    def _enter(self, name: str, kind: str, *inputs: bytes) -> Algorithm:
        alg = self.policy.admit(name)
        if alg.kind != kind:
            raise CryptoError("invalid-input", f"{name} is a {alg.kind}, not a {kind}")
        if name not in self.algorithms():
            raise CryptoError("unsupported", f"{self.identity.name} does not implement {name}")
        self.policy.bound(*inputs)
        return alg

    def _call(self, method, *args):
        try:
            return method(*args)
        except CryptoError:
            raise
        except Exception as exc:  # fail closed: an untranslated backend failure is a refusal
            raise CryptoError("provider-error", f"{type(exc).__name__}: {exc}") from None

    def _sized(self, out, size: int | None, what: str) -> bytes:
        out = bytes(out)
        if size is not None and len(out) != size:
            raise CryptoError("provider-error", f"{what} returned {len(out)} octets, not {size}")
        return out

    # digests and MACs
    def digest(self, name: str, data: bytes) -> bytes:
        alg = self._enter(name, "digest", data)
        return self._sized(self._call(self._digest, alg, bytes(data)), alg.size, name)

    def mac(self, name: str, key: bytes, data: bytes) -> bytes:
        alg = self._enter(name, "mac", key, data)
        return self._sized(self._call(self._mac, alg, bytes(key), bytes(data)), alg.size, name)

    def mac_verify(self, name: str, key: bytes, data: bytes, tag: bytes) -> None:
        """A MAC tag of the full length, compared in constant time."""
        expected = self.mac(name, key, data)
        if len(tag) != len(expected) or not _hmac.compare_digest(expected, bytes(tag)):
            raise CryptoError("auth-failed", "the MAC does not verify")

    def _kdf(self, name: str, family: str, *inputs: bytes) -> Algorithm:
        """The key derivation function `name`, of the family that a caller asks for."""
        alg = self._enter(name, "kdf", *inputs)
        if not name.startswith(family):
            raise CryptoError("invalid-input", f"{name} is no {family}")
        return alg

    def hkdf(self, name: str, ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
        alg = self._kdf(name, "hkdf", ikm, salt, info)
        size = DIGEST_SIZE[alg.digest]
        if not 0 < length <= 255 * size:
            raise CryptoError(
                "invalid-input", f"HKDF-{alg.digest} derives 1..{255 * size} octets, not {length}"
            )
        return self._sized(
            self._call(self._hkdf, alg, bytes(ikm), bytes(salt), bytes(info), length), length, name
        )

    def hkdf_extract(self, name: str, salt: bytes, ikm: bytes) -> bytes:
        """RFC 5869 §2.2: PRK = HMAC-Hash(salt, IKM), an empty salt read as HashLen zeros."""
        alg = self._kdf(name, "hkdf", salt, ikm)
        size = DIGEST_SIZE[alg.digest]
        return self._sized(self._call(self._hkdf_extract, alg, bytes(salt), bytes(ikm)), size, name)

    def hkdf_expand(self, name: str, prk: bytes, info: bytes, length: int) -> bytes:
        """RFC 5869 §2.3: OKM of `length` octets from a PRK of at least HashLen octets."""
        alg = self._kdf(name, "hkdf", prk, info)
        size = DIGEST_SIZE[alg.digest]
        if len(prk) < size:
            raise CryptoError(
                "invalid-input",
                f"an HKDF-{alg.digest} PRK is at least {size} octets, not {len(prk)}",
            )
        if not 0 < length <= 255 * size:
            raise CryptoError(
                "invalid-input", f"HKDF-{alg.digest} derives 1..{255 * size} octets, not {length}"
            )
        return self._sized(
            self._call(self._hkdf_expand, alg, bytes(prk), bytes(info), length), length, name
        )

    def x963_kdf(self, name: str, secret: bytes, info: bytes, length: int) -> bytes:
        """`length` octets from a shared secret by ANSI X9.63's function (SEC 1 §3.6.1): the leftmost of the hashes
        of the secret, a 32-bit counter from 1 and `info`."""
        alg = self._kdf(name, "x963-kdf", secret, info)
        size = DIGEST_SIZE[alg.digest]
        if not 0 < length <= 255 * size:  # its own bound is 2^32 - 1 hashes: no key is so long
            raise CryptoError(
                "invalid-input", f"{name} derives 1..{255 * size} octets, not {length}"
            )
        return self._sized(
            self._call(self._x963_kdf, alg, bytes(secret), bytes(info), length), length, name
        )

    # AEAD
    def seal(self, name: str, key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> bytes:
        alg = self._enter(name, "aead", key, nonce, aad, plaintext)
        self.policy.admit_aead(alg, key, nonce, self.policy.aead_tag_size)
        out = self._call(self._seal, alg, bytes(key), bytes(nonce), bytes(aad), bytes(plaintext))
        return self._sized(out, len(plaintext) + self.policy.aead_tag_size, name)

    def open(
        self,
        name: str,
        key: bytes,
        nonce: bytes,
        aad: bytes,
        sealed: bytes,
        *,
        tag_size: int | None = None,
    ) -> bytes:
        """The text of `sealed`, whose last `tag_size` octets are its tag: a full one, or as much of one as a format
        has that cuts it short (RFC 5084's `aes-ICVlen`), where the policy allows that."""
        alg = self._enter(name, "aead", key, nonce, aad, sealed)
        tag_size = self.policy.aead_tag_size if tag_size is None else tag_size
        self.policy.admit_aead(alg, key, nonce, tag_size)
        if len(sealed) < tag_size:
            raise CryptoError("auth-failed", "the sealed text is shorter than its tag")
        out = self._call(
            self._open, alg, bytes(key), bytes(nonce), bytes(aad), bytes(sealed), tag_size
        )
        return self._sized(out, len(sealed) - tag_size, name)

    # block cipher (CBC, with PKCS #7 padding unless `padded` is False) and key wrap
    def encrypt(
        self, name: str, key: bytes, iv: bytes, data: bytes, *, padded: bool = True
    ) -> bytes:
        alg = self._enter(name, "cipher", key, iv, data)
        self._cipher_inputs(alg, key, iv, data, padded)
        out = self._call(self._encrypt, alg, bytes(key), bytes(iv), bytes(data), padded)
        size = (len(data) // 16 + 1) * 16 if padded else len(data)
        return self._sized(out, size, name)

    def decrypt(
        self, name: str, key: bytes, iv: bytes, data: bytes, *, padded: bool = True
    ) -> bytes:
        alg = self._enter(name, "cipher", key, iv, data)
        self._cipher_inputs(alg, key, iv, data, False)
        if padded and not data:
            raise CryptoError("auth-failed", "a padded ciphertext has at least one block")
        out = bytes(self._call(self._decrypt, alg, bytes(key), bytes(iv), bytes(data), padded))
        if (
            padded
            and not len(data) - 16 <= len(out) < len(data)
            or not padded
            and len(out) != len(data)
        ):
            raise CryptoError(
                "provider-error", "the plaintext's length does not fit the ciphertext's"
            )
        return out

    def _cipher_inputs(
        self, alg: Algorithm, key: bytes, iv: bytes, data: bytes, padded: bool
    ) -> None:
        if len(key) != alg.size:
            raise CryptoError("invalid-input", f"{alg.name} takes a {alg.size}-octet key")
        if len(iv) != 16:
            raise CryptoError("invalid-input", "a CBC initialization vector is 16 octets")
        if not padded and len(data) % 16:
            raise CryptoError("invalid-input", "unpadded CBC data is a whole number of blocks")

    def wrap(self, name: str, kek: bytes, key: bytes) -> bytes:
        """RFC 3394's key wrap of `key` (a whole number of 64-bit blocks, at least two)."""
        alg = self._enter(name, "keywrap", kek, key)
        if len(kek) != alg.size:
            raise CryptoError(
                "invalid-input", f"{alg.name} takes a {alg.size}-octet key-encryption key"
            )
        if len(key) < 16 or len(key) % 8:
            raise CryptoError(
                "invalid-input", "a wrapped key is at least 16 octets, in 8-octet blocks"
            )
        return self._sized(self._call(self._wrap, alg, bytes(kek), bytes(key)), len(key) + 8, name)

    def unwrap(self, name: str, kek: bytes, wrapped: bytes) -> bytes:
        alg = self._enter(name, "keywrap", kek, wrapped)
        if len(kek) != alg.size:
            raise CryptoError(
                "invalid-input", f"{alg.name} takes a {alg.size}-octet key-encryption key"
            )
        if len(wrapped) < 24 or len(wrapped) % 8:
            raise CryptoError(
                "auth-failed", "a wrapped key is at least 24 octets, in 8-octet blocks"
            )
        return self._sized(
            self._call(self._unwrap, alg, bytes(kek), bytes(wrapped)), len(wrapped) - 8, name
        )

    # RSA encryption: RSAES-OAEP (MGF1 over the same digest), and RSAES-PKCS1-v1_5 where a policy names it
    def rsa_encrypt(
        self, name: str, public: RsaPublicKey, message: bytes, *, label: bytes = b""
    ) -> bytes:
        alg = self._enter(name, "encryption", message, label)
        if not isinstance(public, RsaPublicKey):
            raise CryptoError("invalid-key", "an RSA key is an RsaPublicKey")
        self.policy.admit_rsa(public.n, public.e)
        k = (public.n.bit_length() + 7) // 8
        most = k - 11 if alg.padding == "pkcs1" else k - 2 * DIGEST_SIZE[alg.digest] - 2
        if len(message) > most:
            raise CryptoError("invalid-input", f"a message past {most} octets")
        if label and alg.padding == "pkcs1":
            raise CryptoError("invalid-input", "RSAES-PKCS1-v1_5 has no label")
        return self._sized(
            self._call(self._rsa_encrypt, alg, public, bytes(message), bytes(label)), k, name
        )

    def rsa_decrypt(
        self, name: str, private: RsaPrivateKey, ciphertext: bytes, *, label: bytes = b""
    ) -> bytes:
        alg = self._enter(name, "encryption", ciphertext, label)
        if alg.padding == "pkcs1":  # whether it fails is the attack's oracle (RFC 3218 §2.2)
            raise CryptoError("invalid-input", f"{name} opens a key alone, by `rsa_unwrap`")
        self._check_private(alg, private)
        if len(ciphertext) != (private.n.bit_length() + 7) // 8:
            raise CryptoError("auth-failed", "an RSAES-OAEP ciphertext is as long as the modulus")
        return bytes(self._call(self._rsa_decrypt, alg, private, bytes(ciphertext), bytes(label)))

    def rsa_unwrap(
        self, name: str, private: RsaPrivateKey, ciphertext: bytes, size: int, *, random=os.urandom
    ) -> bytes:
        """The key of `size` octets that an RSAES-PKCS1-v1_5 ciphertext holds, and where it holds none, a random one
        (RFC 3218 §2.3.2): what is then opened with it fails as it does for any wrong key, and nothing says
        that this did."""
        alg = self._enter(name, "encryption", ciphertext)
        if alg.padding != "pkcs1":
            raise CryptoError(
                "invalid-input", f"{name} says of itself that it fails: `rsa_decrypt`"
            )
        self._check_private(alg, private)
        k = (private.n.bit_length() + 7) // 8
        if not 0 < size <= k - 11:
            raise CryptoError("invalid-input", f"a key of {size} octets under a modulus of {k}")
        other = self._sized(random(size), size, "the random source")
        if len(ciphertext) != k:
            return other
        try:
            found = bytes(self._call(self._rsa_decrypt, alg, private, bytes(ciphertext), b""))
        except CryptoError as exc:
            if exc.code != "auth-failed":
                raise
            return other
        return found if len(found) == size else other

    # key exchange
    def x25519(self, private: bytes, public: bytes) -> bytes:
        alg = self._enter("x25519", "kex", private, public)
        if len(private) != 32 or len(public) != 32:
            raise CryptoError("invalid-input", "X25519 keys are 32 octets")
        shared = self._sized(
            self._call(self._x25519, alg, bytes(private), bytes(public)), 32, "x25519"
        )
        if not any(shared):
            # RFC 7748 section 6.1, required by RFC 8446 section 7.4.2: a low-order peer key.
            raise CryptoError("invalid-key", "the shared secret is all zero (a low-order point)")
        return shared

    def x25519_public(self, private: bytes) -> bytes:
        alg = self._enter("x25519", "kex", private)
        if len(private) != 32:
            raise CryptoError("invalid-input", "an X25519 private key is 32 octets")
        return self._sized(self._call(self._x25519_public, alg, bytes(private)), 32, "x25519")

    def ecdh(self, name: str, private: bytes, public: bytes) -> bytes:
        """The x-coordinate of `private` times the peer's point, which the backend checks is on
        the curve (SP 800-56A §5.6.2.3.4, required by RFC 8446 §4.2.8.2)."""
        alg = self._enter(name, "kex", private, public)
        self._check_private(alg, private)
        point = ecdsa_point(alg, public)
        return self._sized(self._call(self._ecdh, alg, bytes(private), point), alg.size, name)

    def ecdh_public(self, name: str, private: bytes) -> bytes:
        alg = self._enter(name, "kex", private)
        self._check_private(alg, private)
        out = self._sized(
            self._call(self._ecdh_public, alg, bytes(private)), 1 + 2 * alg.size, name
        )
        return ecdsa_point(alg, out)

    def ephemeral(self, name: str, *, random=os.urandom) -> tuple[bytes, bytes]:
        """(the private key, its public key) of a key pair for one use: X25519's private key is any 32 octets
        (RFC 7748 §5), a curve's a scalar from 1 to its order less one, drawn until one is (FIPS 186-5 §A.2.2)."""
        alg = self._enter(name, "kex")
        if name == "x25519":
            private = random(32)
            return private, self.x25519_public(private)
        size, order = CURVES[alg.curve]
        for _ in range(64):
            private = random(size)
            if 0 < int.from_bytes(private, "big") < order:
                return private, self.ecdh_public(name, private)
        raise CryptoError("provider-error", "no private scalar in 64 draws")

    # signatures
    def public_key(self, name: str, private):
        alg = self._enter(name, "signature")
        self._check_private(alg, private)
        return self._call(self._public_key, alg, private)

    def sign(
        self,
        name: str,
        private,
        message: bytes,
        *,
        encoding: str = "der",
        salt_length: int | None = None,
        context: bytes = b"",
    ) -> bytes:
        alg = self._enter(name, "signature", message, context)
        self._check_private(alg, private)
        if alg.padding == "pss":
            salt_length = DIGEST_SIZE[alg.digest] if salt_length is None else salt_length
            self.policy.admit_pss(alg, salt_length, alg.digest)
        if alg.curve is not None and encoding not in ("der", "p1363"):
            raise CryptoError("invalid-input", f"unknown ECDSA signature encoding {encoding!r}")
        if alg.name.startswith("ml-dsa") and len(context) > 255:
            raise CryptoError("invalid-input", "an ML-DSA context is at most 255 octets")
        return bytes(
            self._call(
                self._sign, alg, private, bytes(message), encoding, salt_length, bytes(context)
            )
        )

    def verify(
        self,
        name: str,
        public,
        message: bytes,
        signature: bytes,
        *,
        encoding: str = "der",
        salt_length: int | None = None,
        mgf_digest: str | None = None,
        context: bytes = b"",
    ) -> Verified:
        """A `Verified` record, or `CryptoError` ('verify-failed' for a bad signature)."""
        alg = self._enter(name, "signature", message, signature, context)
        params: object = None
        if alg.curve is not None:
            public = ecdsa_point(alg, public)
            params = ecdsa_signature(alg, signature, encoding)
        elif alg.padding is not None:
            if not isinstance(public, RsaPublicKey):
                raise CryptoError("invalid-key", "an RSA key is an RsaPublicKey")
            self.policy.admit_rsa(public.n, public.e)
            if len(signature) != (public.n.bit_length() + 7) // 8:
                raise CryptoError("verify-failed", "an RSA signature is as long as the modulus")
            if alg.padding == "pss":
                salt_length = DIGEST_SIZE[alg.digest] if salt_length is None else salt_length
                self.policy.admit_pss(alg, salt_length, mgf_digest or alg.digest)
                params = salt_length
        elif alg.name == "ed25519":
            if len(public) != 32:
                raise CryptoError("invalid-key", "an Ed25519 public key is 32 octets")
            if len(signature) != 64:
                raise CryptoError("verify-failed", "an Ed25519 signature is 64 octets")
        else:  # ML-DSA
            pk_size, sig_size = MLDSA_SIZES[alg.name]
            if len(public) != pk_size:
                raise CryptoError("invalid-key", f"an {alg.name} public key is {pk_size} octets")
            if len(signature) != sig_size:
                raise CryptoError("verify-failed", f"an {alg.name} signature is {sig_size} octets")
            if len(context) > 255:
                raise CryptoError("invalid-input", "an ML-DSA context is at most 255 octets")
            params = bytes(context)
        ok = self._call(self._verify, alg, public, bytes(message), bytes(signature), params)
        if ok is not True:
            raise CryptoError("verify-failed", f"{name} signature does not verify")
        return Verified(
            name,
            self.identity,
            self.policy.digest(),
            _sha256(_key_bytes(public)),
            _sha256(message),
            _sha256(signature),
        )

    def _check_private(self, alg: Algorithm, private) -> None:
        if alg.curve is not None:
            field, order = CURVES[alg.curve]
            if len(private) != field or not 0 < int.from_bytes(private, "big") < order:
                raise CryptoError(
                    "invalid-key", f"an EC private key on {alg.curve} is a scalar in [1, n-1]"
                )
        elif alg.padding is not None:
            if not isinstance(private, RsaPrivateKey):
                raise CryptoError("invalid-key", "an RSA private key is an RsaPrivateKey")
            self.policy.admit_rsa(private.n, private.e)
        elif len(private) != 32:
            raise CryptoError("invalid-key", f"an {alg.name} private key is a 32-octet seed")

    # KEM
    def kem_keygen(self, name: str, seed: bytes) -> tuple[bytes, bytes]:
        """(encapsulation key, private seed) from the 64-octet seed ``d || z``."""
        alg = self._enter(name, "kem", seed)
        if len(seed) != 64:
            raise CryptoError("invalid-input", "an ML-KEM seed is 64 octets (d || z)")
        ek = self._call(self._kem_keygen, alg, bytes(seed))
        return self._sized(ek, MLKEM_SIZES[name][0], name), bytes(seed)

    def kem_encaps(self, name: str, ek: bytes) -> tuple[bytes, bytes]:
        alg = self._enter(name, "kem", ek)
        if len(ek) != MLKEM_SIZES[name][0]:
            raise CryptoError(
                "invalid-key", f"an {name} encapsulation key is {MLKEM_SIZES[name][0]} octets"
            )
        ct, ss = self._call(self._kem_encaps, alg, bytes(ek))
        return self._sized(ct, MLKEM_SIZES[name][2], name), self._sized(ss, 32, name)

    def kem_decaps(self, name: str, seed: bytes, ct: bytes) -> bytes:
        alg = self._enter(name, "kem", seed, ct)
        if len(seed) != 64:
            raise CryptoError("invalid-key", "an ML-KEM private key is the 64-octet seed")
        if len(ct) != MLKEM_SIZES[name][2]:
            raise CryptoError(
                "invalid-input", f"an {name} ciphertext is {MLKEM_SIZES[name][2]} octets"
            )
        return self._sized(self._call(self._kem_decaps, alg, bytes(seed), bytes(ct)), 32, name)

    # the backend's half; HKDF defaults to RFC 5869's construction over the provider's HMAC
    def _hkdf_mac(self, alg: Algorithm) -> Algorithm:
        mac = self.policy.admit("hmac-" + alg.digest)
        if mac.name not in self.algorithms():
            raise CryptoError(
                "unsupported", f"{self.identity.name} has no {mac.name} to build HKDF on"
            )
        return mac

    def _hkdf_extract(self, alg: Algorithm, salt: bytes, ikm: bytes) -> bytes:
        return self._mac(self._hkdf_mac(alg), salt or bytes(DIGEST_SIZE[alg.digest]), ikm)

    def _hkdf_expand(self, alg: Algorithm, prk: bytes, info: bytes, length: int) -> bytes:
        mac = self._hkdf_mac(alg)
        out, block, counter = b"", b"", 1
        while len(out) < length:
            block = self._mac(mac, prk, block + info + bytes([counter]))
            out += block
            counter += 1
        return out[:length]

    def _hkdf(self, alg: Algorithm, ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
        return self._hkdf_expand(alg, self._hkdf_extract(alg, salt, ikm), info, length)

    def _x963_kdf(self, alg: Algorithm, secret: bytes, info: bytes, length: int) -> bytes:
        digest = self.policy.admit(alg.digest)
        out, counter = b"", 1
        while len(out) < length:
            out += self._digest(digest, secret + counter.to_bytes(4, "big") + info)
            counter += 1
        return out[:length]

    def _unsupported(self, *_args):
        raise CryptoError("unsupported", f"{self.identity.name} implements no such family")

    _digest = _mac = _seal = _open = _x25519 = _x25519_public = _unsupported
    _ecdh = _ecdh_public = _unsupported
    _encrypt = _decrypt = _wrap = _unwrap = _rsa_encrypt = _rsa_decrypt = _unsupported
    _public_key = _sign = _verify = _kem_keygen = _kem_encaps = _kem_decaps = _unsupported
