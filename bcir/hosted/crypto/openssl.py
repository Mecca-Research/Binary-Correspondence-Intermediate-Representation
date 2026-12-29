"""IF-19: OpenSSL, the hosted reference provider, through pyca/cryptography.

pyca/cryptography (Apache-2.0 / BSD) links OpenSSL and reaches it for every primitive here:
digests, HMAC, AES-GCM, ChaCha20-Poly1305, X25519, Ed25519, ECDSA, RSA, ML-KEM and ML-DSA.
The provider's identity records both the package's version and the OpenSSL it links, with a
digest of the extension module that carries it. The contract (`bcir.crypto.provider`) has
already checked every length, range and policy before a call reaches this module; this module
translates OpenSSL's refusals into the contract's codes, and anything it does not translate is
refused as `provider-error`.
"""

from __future__ import annotations

import hashlib

import cryptography
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.backends.openssl import backend as _backend
from cryptography.hazmat.bindings import _rust
from cryptography.hazmat.primitives import hashes, hmac, keywrap
from cryptography.hazmat.primitives import padding as block_padding
from cryptography.hazmat.primitives.asymmetric import (
    ec,
    ed25519,
    padding,
    rsa,
    utils,
    x25519,
)

# ML-KEM and ML-DSA came to pyca/cryptography after the rest; an older release (a distribution's,
# say) serves every other family, and the provider then declares neither (`algorithms`).
try:
    from cryptography.hazmat.primitives.asymmetric import mlkem
except ImportError:
    mlkem = None
try:
    from cryptography.hazmat.primitives.asymmetric import mldsa
except ImportError:
    mldsa = None
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from bcir.crypto.policy import CURVES, Algorithm, CryptoError
from bcir.crypto.provider import Provider, ProviderIdentity, RsaPrivateKey, ecdsa_der_encode

_HASHES = {
    "sha256": hashes.SHA256,
    "sha384": hashes.SHA384,
    "sha512": hashes.SHA512,
    "sha3-256": hashes.SHA3_256,
    "sha3-384": hashes.SHA3_384,
    "sha3-512": hashes.SHA3_512,
}
_CURVES = {"P-256": ec.SECP256R1, "P-384": ec.SECP384R1}
_MLKEM = {
    name: getattr(mlkem, cls, None)
    for name, cls in (
        ("ml-kem-512", "MLKEM512PrivateKey"),
        ("ml-kem-768", "MLKEM768PrivateKey"),
        ("ml-kem-1024", "MLKEM1024PrivateKey"),
    )
}
_MLKEM_PUBLIC = {
    name: getattr(mlkem, cls, None)
    for name, cls in (
        ("ml-kem-512", "MLKEM512PublicKey"),
        ("ml-kem-768", "MLKEM768PublicKey"),
        ("ml-kem-1024", "MLKEM1024PublicKey"),
    )
}
_MLDSA = {
    name: (getattr(mldsa, f"MLDSA{n}PrivateKey", None), getattr(mldsa, f"MLDSA{n}PublicKey", None))
    for name, n in (("ml-dsa-44", 44), ("ml-dsa-65", 65), ("ml-dsa-87", 87))
}


def _build() -> str:
    with open(_rust.__file__, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class OpenSSL(Provider):
    """OpenSSL through pyca/cryptography."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.identity = ProviderIdentity(
            "openssl",
            f"pyca/cryptography {cryptography.__version__}",
            _backend.openssl_version_text(),
            _build(),
            False,
        )

    def algorithms(self) -> frozenset[str]:
        names = {
            "sha256",
            "sha384",
            "sha512",
            "sha3-256",
            "sha3-384",
            "sha3-512",
            "hmac-sha256",
            "hmac-sha384",
            "hmac-sha512",
            "hmac-sha3-256",
            "hmac-sha3-384",
            "hmac-sha3-512",
            "hkdf-sha256",
            "hkdf-sha384",
            "hkdf-sha512",
            "x963-kdf-sha256",
            "x963-kdf-sha384",
            "x963-kdf-sha512",
            "aes-128-gcm",
            "aes-192-gcm",
            "aes-256-gcm",
            "chacha20-poly1305",
            "x25519",
            "ecdh-p256",
            "ecdh-p384",
            "ed25519",
            "ecdsa-p256-sha256",
            "ecdsa-p384-sha384",
            "rsa-pss-sha256",
            "rsa-pss-sha384",
            "rsa-pss-sha512",
            "rsa-pkcs1-sha256",
            "rsa-pkcs1-sha384",
            "rsa-pkcs1-sha512",
            "aes-128-cbc",
            "aes-192-cbc",
            "aes-256-cbc",
            "aes-128-kw",
            "aes-192-kw",
            "aes-256-kw",
            "rsa-oaep-sha256",
            "rsa-oaep-sha384",
            "rsa-oaep-sha512",
            "rsaes-pkcs1",
        }
        names |= {name for name, cls in _MLKEM.items() if cls is not None}
        names |= {name for name, (cls, _) in _MLDSA.items() if cls is not None}
        return frozenset(names)

    # digests, MACs
    def _digest(self, alg: Algorithm, data: bytes) -> bytes:
        h = hashes.Hash(_HASHES[alg.name]())
        h.update(data)
        return h.finalize()

    def _mac(self, alg: Algorithm, key: bytes, data: bytes) -> bytes:
        h = hmac.HMAC(key, _HASHES[alg.digest]())
        h.update(data)
        return h.finalize()

    # AEAD
    def _cipher(self, alg: Algorithm, key: bytes):
        return ChaCha20Poly1305(key) if alg.name == "chacha20-poly1305" else AESGCM(key)

    def _seal(self, alg, key, nonce, aad, plaintext) -> bytes:
        return self._cipher(alg, key).encrypt(nonce, plaintext, aad)

    def _open(self, alg, key, nonce, aad, sealed, tag_size) -> bytes:
        try:
            if tag_size == 16:
                return self._cipher(alg, key).decrypt(nonce, sealed, aad)
            gcm = modes.GCM(nonce, sealed[-tag_size:], min_tag_length=tag_size)
            dec = Cipher(algorithms.AES(key), gcm).decryptor()
            dec.authenticate_additional_data(aad)
            out = dec.update(sealed[:-tag_size])
            return out + dec.finalize()  # and no octet of it is given where the tag fails
        except InvalidTag:
            raise CryptoError("auth-failed", "the AEAD tag does not verify") from None

    # X25519
    # CBC and key wrap
    def _encrypt(self, alg, key, iv, data, padded) -> bytes:
        if padded:
            padder = block_padding.PKCS7(128).padder()
            data = padder.update(data) + padder.finalize()
        enc = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
        return enc.update(data) + enc.finalize()

    def _decrypt(self, alg, key, iv, data, padded) -> bytes:
        dec = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()
        out = dec.update(data) + dec.finalize()
        if not padded:
            return out
        try:
            unpadder = block_padding.PKCS7(128).unpadder()
            return unpadder.update(out) + unpadder.finalize()
        except ValueError:
            raise CryptoError("auth-failed", "the padding does not verify") from None

    def _wrap(self, alg, kek, key) -> bytes:
        return keywrap.aes_key_wrap(kek, key)

    def _unwrap(self, alg, kek, wrapped) -> bytes:
        try:
            return keywrap.aes_key_unwrap(kek, wrapped)
        except keywrap.InvalidUnwrap:
            raise CryptoError("auth-failed", "the key wrap's integrity check fails") from None

    def _encryption_padding(self, alg, label):
        if alg.padding == "pkcs1":
            return padding.PKCS1v15()
        return padding.OAEP(
            mgf=padding.MGF1(_HASHES[alg.digest]()),
            algorithm=_HASHES[alg.digest](),
            label=label or None,
        )

    def _rsa_encrypt(self, alg, public, message, label) -> bytes:
        key = rsa.RSAPublicNumbers(public.e, public.n).public_key()
        return key.encrypt(message, self._encryption_padding(alg, label))

    def _rsa_decrypt(self, alg, private, ciphertext, label) -> bytes:
        try:
            return self._rsa_private(private).decrypt(
                ciphertext, self._encryption_padding(alg, label)
            )
        except ValueError:
            raise CryptoError("auth-failed", "the RSA decryption fails") from None

    def _x25519(self, alg, private, public) -> bytes:
        key = x25519.X25519PrivateKey.from_private_bytes(private)
        try:
            return key.exchange(x25519.X25519PublicKey.from_public_bytes(public))
        except ValueError:  # OpenSSL refuses an all-zero result itself
            raise CryptoError(
                "invalid-key", "the shared secret is all zero (a low-order point)"
            ) from None

    def _x25519_public(self, alg, private) -> bytes:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        key = x25519.X25519PrivateKey.from_private_bytes(private).public_key()
        return key.public_bytes(Encoding.Raw, PublicFormat.Raw)

    def _ecdh(self, alg, private, public) -> bytes:
        curve = _CURVES[alg.curve]()
        try:
            peer = ec.EllipticCurvePublicKey.from_encoded_point(curve, public)
        except ValueError:
            raise CryptoError("invalid-key", f"the peer's point is not on {alg.curve}") from None
        key = ec.derive_private_key(int.from_bytes(private, "big"), curve)
        return key.exchange(ec.ECDH(), peer)

    def _ecdh_public(self, alg, private) -> bytes:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        key = ec.derive_private_key(int.from_bytes(private, "big"), _CURVES[alg.curve]())
        return key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)

    # signatures
    def _rsa_private(self, key: RsaPrivateKey):
        numbers = rsa.RSAPrivateNumbers(
            key.p,
            key.q,
            key.d,
            key.d % (key.p - 1),
            key.d % (key.q - 1),
            pow(key.q, -1, key.p),
            rsa.RSAPublicNumbers(key.e, key.n),
        )
        return numbers.private_key()

    def _padding(self, alg: Algorithm, salt_length):
        if alg.padding == "pss":
            return padding.PSS(mgf=padding.MGF1(_HASHES[alg.digest]()), salt_length=salt_length)
        return padding.PKCS1v15()

    def _public_key(self, alg, private):
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        if alg.name == "ed25519":
            return (
                ed25519.Ed25519PrivateKey.from_private_bytes(private)
                .public_key()
                .public_bytes(Encoding.Raw, PublicFormat.Raw)
            )
        if alg.curve is not None:
            key = ec.derive_private_key(int.from_bytes(private, "big"), _CURVES[alg.curve]())
            return key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        if alg.padding is not None:
            return private.public()
        cls = _MLDSA[alg.name][0]
        return cls.from_seed_bytes(private).public_key().public_bytes_raw()

    def _sign(self, alg, private, message, encoding, salt_length, context) -> bytes:
        if alg.name == "ed25519":
            return ed25519.Ed25519PrivateKey.from_private_bytes(private).sign(message)
        if alg.curve is not None:
            key = ec.derive_private_key(int.from_bytes(private, "big"), _CURVES[alg.curve]())
            der = key.sign(message, ec.ECDSA(_HASHES[alg.digest]()))
            if encoding == "der":
                return der
            r, s = utils.decode_dss_signature(der)
            field = CURVES[alg.curve][0]
            return r.to_bytes(field, "big") + s.to_bytes(field, "big")
        if alg.padding is not None:
            return self._rsa_private(private).sign(
                message, self._padding(alg, salt_length), _HASHES[alg.digest]()
            )
        cls = _MLDSA[alg.name][0]
        return cls.from_seed_bytes(private).sign(message, context or None)

    def _verify(self, alg, public, message, signature, params) -> bool:
        try:
            if alg.name == "ed25519":
                key = ed25519.Ed25519PublicKey.from_public_bytes(bytes(public))
                key.verify(signature, message)
            elif alg.curve is not None:
                key = ec.EllipticCurvePublicKey.from_encoded_point(_CURVES[alg.curve](), public)
                r, s = params
                key.verify(ecdsa_der_encode(r, s), message, ec.ECDSA(_HASHES[alg.digest]()))
            elif alg.padding is not None:
                key = rsa.RSAPublicNumbers(public.e, public.n).public_key()
                key.verify(signature, message, self._padding(alg, params), _HASHES[alg.digest]())
            else:
                key = _MLDSA[alg.name][1].from_public_bytes(bytes(public))
                key.verify(signature, message, params or None)
        except InvalidSignature:
            return False
        except ValueError as exc:
            raise CryptoError("invalid-key", f"OpenSSL refuses the key: {exc}") from None
        return True

    # ML-KEM: the private key is the 64-octet seed
    def _kem_keygen(self, alg, seed) -> bytes:
        return _MLKEM[alg.name].from_seed_bytes(seed).public_key().public_bytes_raw()

    def _kem_encaps(self, alg, ek):
        try:
            key = _MLKEM_PUBLIC[alg.name].from_public_bytes(ek)
        except ValueError as exc:
            raise CryptoError(
                "invalid-key", f"OpenSSL refuses the encapsulation key: {exc}"
            ) from None
        shared, ct = key.encapsulate()
        return ct, shared

    def _kem_decaps(self, alg, seed, ct) -> bytes:
        return _MLKEM[alg.name].from_seed_bytes(seed).decapsulate(ct)
