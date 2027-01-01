"""IF-19: HACL* from a full build of its pinned C distribution, through `ctypes`.

`bcir.crypto.hacl` reaches what CPython builds in (digests and HMAC). The rest of HACL* (Apache-2.0;
https://github.com/hacl-star/hacl-star) needs `libevercrypt.so`, built from `dist/gcc-compatible` with
``./configure && make libevercrypt.so``. This provider loads that library and gives the contract its
ChaCha20-Poly1305, AES-GCM, X25519, Ed25519, ECDSA and ECDH over P-256, RSA-PSS, HMAC, SHA-2 and SHA-3.

**The library** is the caller's: a path given to `EverCrypt`, or the one that the environment variable
`BCIR_HACL_LIBRARY` names. There is no default and no search: without a path, or where the file does not load,
the provider is `Unavailable`. The identity's `build` is the SHA-256 of the file. The library says of itself
neither its version nor its commit, so the identity does not either.

**What is served.** EverCrypt chooses its code by the CPU's features at run time, and its AES-GCM has no portable
code: `algorithms()` declares AES-GCM only where the library answers for it here, and `absent` says why where it
does not. HACL* has no AES-192-GCM, P-384, RSA encryption, PKCS #1 v1.5 or CBC that this contract could use, so those are
refused `unsupported`.

**What is checked before a call.** C takes a pointer and trusts the length. Every function has its exact prototype
here, every length is checked against the function's own before the call, and every input is a copy, so no output
can overlap an input. Three things that the headers leave to the caller, or do not say:

* lengths are 32-bit, and `ctypes` would cut a longer one without a word;
* `EverCrypt_AEAD_encrypt_expand` ignores the nonce's length for ChaCha20-Poly1305 and reads 12 octets;
* `Hacl_HKDF_expand_*` puts the whole of `info` on the stack, so a long one ends the process. HKDF is therefore
  the contract's own construction (RFC 5869) over HACL*'s HMAC, as it is for `bcir.crypto.hacl`.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import os

from bcir.crypto.intree import Unavailable
from bcir.crypto.policy import Algorithm, CryptoError
from bcir.crypto.provider import Provider, ProviderIdentity, ecdsa_der_encode

#: The environment variable that names the library where the caller does not.
LIBRARY = "BCIR_HACL_LIBRARY"

_U8, _U32, _BOOL = ctypes.c_uint8, ctypes.c_uint32, ctypes.c_bool
_PTR = ctypes.POINTER(_U8)

#: (a, k, iv, iv_len, ad, ad_len, plain or cipher, its length, cipher and tag, or tag and dst)
_AEAD_CALL = (_U8, _U8, _PTR, _PTR, _U32, _PTR, _U32, _PTR, _U32, _PTR, _PTR)
#: (a, modBits, eBits, dBits, nb, eb, db, saltLen, salt, msgLen, msg, sgnt)
_PSS_SIGN = (_BOOL, _U8, _U32, _U32, _U32, _PTR, _PTR, _PTR, _U32, _PTR, _U32, _PTR, _PTR)
#: (a, modBits, eBits, nb, eb, saltLen, sgntLen, sgnt, msgLen, msg)
_PSS_VERIFY = (_BOOL, _U8, _U32, _U32, _PTR, _PTR, _U32, _U32, _PTR, _U32, _PTR)

#: Every function that is called: its result, then its parameters, as its header declares them.
FUNCTIONS: dict[str, tuple] = {
    "EverCrypt_AutoConfig2_init": (None,),
    **{
        f"EverCrypt_AutoConfig2_has_{feature}": (_BOOL,)
        for feature in ("aesni", "pclmulqdq", "avx", "sse", "movbe")
    },
    **{
        f"Hacl_Hash_{name}": (None, _PTR, _PTR, _U32)
        for name in (
            "SHA2_hash_256",
            "SHA2_hash_384",
            "SHA2_hash_512",
            "SHA3_sha3_256",
            "SHA3_sha3_384",
            "SHA3_sha3_512",
        )
    },
    **{
        f"Hacl_HMAC_compute_{name}": (None, _PTR, _PTR, _U32, _PTR, _U32)
        for name in ("sha2_256", "sha2_384", "sha2_512", "sha3_256", "sha3_384", "sha3_512")
    },
    "EverCrypt_AEAD_encrypt_expand": _AEAD_CALL,
    "EverCrypt_AEAD_decrypt_expand": _AEAD_CALL,
    "EverCrypt_Curve25519_secret_to_public": (None, _PTR, _PTR),
    "EverCrypt_Curve25519_ecdh": (_BOOL, _PTR, _PTR, _PTR),
    "EverCrypt_Ed25519_secret_to_public": (None, _PTR, _PTR),
    "EverCrypt_Ed25519_sign": (None, _PTR, _PTR, _U32, _PTR),
    "EverCrypt_Ed25519_verify": (_BOOL, _PTR, _U32, _PTR, _PTR),
    "Hacl_P256_validate_private_key": (_BOOL, _PTR),
    "Hacl_P256_validate_public_key": (_BOOL, _PTR),
    "Hacl_P256_dh_initiator": (_BOOL, _PTR, _PTR),
    "Hacl_P256_dh_responder": (_BOOL, _PTR, _PTR, _PTR),
    "Hacl_P256_ecdsa_sign_p256_sha2": (_BOOL, _PTR, _U32, _PTR, _PTR, _PTR),
    "Hacl_P256_ecdsa_verif_p256_sha2": (_BOOL, _U32, _PTR, _PTR, _PTR, _PTR),
    "Hacl_RSAPSS_rsapss_skey_sign": _PSS_SIGN,
    "Hacl_RSAPSS_rsapss_pkey_verify": _PSS_VERIFY,
}

_DIGEST = {
    "sha256": "Hacl_Hash_SHA2_hash_256",
    "sha384": "Hacl_Hash_SHA2_hash_384",
    "sha512": "Hacl_Hash_SHA2_hash_512",
    "sha3-256": "Hacl_Hash_SHA3_sha3_256",
    "sha3-384": "Hacl_Hash_SHA3_sha3_384",
    "sha3-512": "Hacl_Hash_SHA3_sha3_512",
}
_MAC = {
    "hmac-sha256": "Hacl_HMAC_compute_sha2_256",
    "hmac-sha384": "Hacl_HMAC_compute_sha2_384",
    "hmac-sha512": "Hacl_HMAC_compute_sha2_512",
    "hmac-sha3-256": "Hacl_HMAC_compute_sha3_256",
    "hmac-sha3-384": "Hacl_HMAC_compute_sha3_384",
    "hmac-sha3-512": "Hacl_HMAC_compute_sha3_512",
}
#: `Spec_Agile_AEAD_alg` (Hacl_Spec.h) and `Spec_Hash_Definitions_hash_alg` (Hacl_Streaming_Types.h). The library
#: ends the process at a hash that it does not know, so no other number is ever given to it.
_AEAD = {"aes-128-gcm": 0, "aes-256-gcm": 1, "chacha20-poly1305": 2}
_HASH = {"sha256": 1, "sha384": 2, "sha512": 3}
#: `EverCrypt_Error.h`
_SUCCESS, _UNSUPPORTED, _AUTH_FAILURE = 0, 1, 3

#: The longest input: what a function adds to a length (a block, a tag, a header) still fits in 32 bits.
MOST = (1 << 32) - 1 - 256
#: The longest RSA modulus: the library keeps its numbers on the stack.
RSA_MOST_BITS = 16384

_TAG = 16
_ALWAYS = frozenset(
    {
        *_DIGEST,
        *_MAC,
        *("hkdf-sha256", "hkdf-sha384", "hkdf-sha512"),
        *("x963-kdf-sha256", "x963-kdf-sha384", "x963-kdf-sha512"),
        *("chacha20-poly1305", "x25519", "ed25519", "ecdh-p256", "ecdsa-p256-sha256"),
        *("rsa-pss-sha256", "rsa-pss-sha384", "rsa-pss-sha512"),
    }
)


def _load(path: str):
    """(the library with its prototypes, the SHA-256 of its file)"""
    if not os.path.isfile(path):  # a bare name would have the system search for one
        raise Unavailable(f"{path} is not a file")
    path = os.path.abspath(path)
    try:
        with open(path, "rb") as fh:
            build = hashlib.sha256(fh.read()).hexdigest()
        lib = ctypes.CDLL(path)
    except OSError as exc:
        raise Unavailable(f"{path} does not load: {exc}") from None
    for name, (result, *parameters) in FUNCTIONS.items():
        try:
            function = getattr(lib, name)
        except AttributeError:
            raise Unavailable(f"{path} has no {name}") from None
        function.restype, function.argtypes = result, parameters
    return lib, build


def _octets(data: bytes, size: int | None = None):
    """A copy of `data` for a parameter of `size` octets, or of any length that the library can count."""
    if size is None and len(data) > MOST:
        raise CryptoError("invalid-input", f"{len(data)} octets; HACL* counts to {MOST}")
    if size is not None and len(data) != size:
        raise CryptoError("invalid-input", f"{len(data)} octets for a parameter of {size}")
    return (_U8 * len(data)).from_buffer_copy(data)


class EverCrypt(Provider):
    """HACL* and EverCrypt from a built `libevercrypt.so`."""

    _random = staticmethod(os.urandom)

    def __init__(self, library: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        library = library or os.environ.get(LIBRARY)
        if not library:
            raise Unavailable(f"no library is given, and {LIBRARY} names none")
        self._lib, build = _load(library)
        self._lib.EverCrypt_AutoConfig2_init()  # before it, the library takes the CPU for a bare one
        self.identity = ProviderIdentity(
            "evercrypt", "libevercrypt through ctypes", "HACL*, a full build", build, True
        )
        #: the AES-GCM that the library does not serve on this host, and why
        self.absent = {
            "aes-192-gcm": "EverCrypt has AES-GCM with keys of 128 and of 256 bits alone"
        }
        for name, size in (("aes-128-gcm", 16), ("aes-256-gcm", 32)):
            status, _ = self._encrypt_expand(name, bytes(size), bytes(12), b"", b"")
            if status != _SUCCESS:
                self.absent[name] = self._why(status)

    def _why(self, status: int) -> str:
        if status != _UNSUPPORTED:
            return f"EverCrypt answers it with error {status}"
        features = ("aesni", "pclmulqdq", "avx", "sse", "movbe")
        lacking = [
            f for f in features if not getattr(self._lib, f"EverCrypt_AutoConfig2_has_{f}")()
        ]
        return "EverCrypt has it for x86-64 CPUs with each of its features; here without: " + (
            ", ".join(lacking) or "none that it names"
        )

    def algorithms(self) -> frozenset[str]:
        return _ALWAYS | ({"aes-128-gcm", "aes-256-gcm"} - self.absent.keys())

    # digests and MACs
    def _digest(self, alg: Algorithm, data: bytes) -> bytes:
        out = (_U8 * alg.size)()
        getattr(self._lib, _DIGEST[alg.name])(out, _octets(data), len(data))
        return bytes(out)

    def _mac(self, alg: Algorithm, key: bytes, data: bytes) -> bytes:
        out = (_U8 * alg.size)()
        function = getattr(self._lib, _MAC[alg.name])
        function(out, _octets(key), len(key), _octets(data), len(data))
        return bytes(out)

    # AEAD
    def _nonce(self, name: str, nonce: bytes):
        if not nonce:
            raise CryptoError("invalid-input", "an AEAD nonce is not empty")
        return _octets(nonce, 12 if name == "chacha20-poly1305" else None)

    def _encrypt_expand(self, name, key, nonce, aad, plaintext) -> tuple[int, bytes]:
        """(the library's status, the ciphertext and its tag)"""
        out, tag = (_U8 * len(plaintext))(), (_U8 * _TAG)()
        status = self._lib.EverCrypt_AEAD_encrypt_expand(
            _AEAD[name],
            _octets(key, 16 if name == "aes-128-gcm" else 32),
            self._nonce(name, nonce),
            len(nonce),
            _octets(aad),
            len(aad),
            _octets(plaintext),
            len(plaintext),
            out,
            tag,
        )
        return status, bytes(out) + bytes(tag)

    def _status(self, name: str, status: int) -> None:
        if status == _AUTH_FAILURE:
            raise CryptoError("auth-failed", "the AEAD tag does not verify")
        if status != _SUCCESS:
            raise CryptoError("provider-error", f"EverCrypt answers {name} with error {status}")

    def _seal(self, alg, key, nonce, aad, plaintext) -> bytes:
        status, sealed = self._encrypt_expand(alg.name, key, nonce, aad, plaintext)
        self._status(alg.name, status)
        return sealed

    def _open(self, alg, key, nonce, aad, sealed, tag_size) -> bytes:
        text, tag = sealed[: len(sealed) - tag_size], sealed[len(sealed) - tag_size :]
        if tag_size != _TAG:
            return self._open_short(alg, key, nonce, aad, text, tag)
        out = (_U8 * len(text))()
        status = self._lib.EverCrypt_AEAD_decrypt_expand(
            _AEAD[alg.name],
            _octets(key, 16 if alg.name == "aes-128-gcm" else 32),
            self._nonce(alg.name, nonce),
            len(nonce),
            _octets(aad),
            len(aad),
            _octets(text),
            len(text),
            _octets(tag, _TAG),
            out,
        )
        self._status(alg.name, status)
        return bytes(out)

    def _open_short(self, alg, key, nonce, aad, text, tag) -> bytes:
        """EverCrypt compares whole tags alone. The cipher is a key stream, so sealing the ciphertext gives the plaintext,
        and sealing that gives the whole tag, of which a short one is the first octets (SP 800-38D §7.2)."""
        plaintext = self._seal(alg, key, nonce, aad, text)[:-_TAG]
        whole = self._seal(alg, key, nonce, aad, plaintext)[-_TAG:]
        if not tag or not hmac.compare_digest(whole[: len(tag)], tag):
            raise CryptoError("auth-failed", "the AEAD tag does not verify")
        return plaintext

    # key exchange
    def _x25519(self, alg, private, public) -> bytes:
        out = (_U8 * 32)()
        if not self._lib.EverCrypt_Curve25519_ecdh(out, _octets(private, 32), _octets(public, 32)):
            raise CryptoError("invalid-key", "the shared secret is all zero (a low-order point)")
        return bytes(out)

    def _x25519_public(self, alg, private) -> bytes:
        out = (_U8 * 32)()
        self._lib.EverCrypt_Curve25519_secret_to_public(out, _octets(private, 32))
        return bytes(out)

    def _ecdh(self, alg, private, public) -> bytes:
        out = (_U8 * 64)()  # the shared point, of which the secret is the x-coordinate
        raw = _octets(public[1:], 64)
        if not self._lib.Hacl_P256_dh_responder(out, raw, _octets(private, 32)):
            raise CryptoError("invalid-key", "the peer's point is not on P-256")
        return bytes(out)[:32]

    def _ecdh_public(self, alg, private) -> bytes:
        out = (_U8 * 64)()
        if not self._lib.Hacl_P256_dh_initiator(out, _octets(private, 32)):
            raise CryptoError("invalid-key", "HACL* refuses the private scalar")
        return b"\x04" + bytes(out)

    # signatures
    def _public_key(self, alg, private):
        if alg.padding is not None:
            return private.public()
        if alg.curve is not None:
            return self._ecdh_public(alg, bytes(private))
        out = (_U8 * 32)()
        self._lib.EverCrypt_Ed25519_secret_to_public(out, _octets(bytes(private), 32))
        return bytes(out)

    def _sign(self, alg, private, message, encoding, salt_length, context) -> bytes:
        if alg.padding is not None:
            return self._sign_pss(alg, private, message, self._random(salt_length))
        if alg.curve is not None:
            pair = self._sign_p256(bytes(private), message, self._scalar())
            if encoding == "p1363":
                return pair
            return ecdsa_der_encode(
                int.from_bytes(pair[:32], "big"), int.from_bytes(pair[32:], "big")
            )
        out = (_U8 * 64)()
        secret = _octets(bytes(private), 32)
        self._lib.EverCrypt_Ed25519_sign(out, secret, len(message), _octets(message))
        return bytes(out)

    def _scalar(self) -> bytes:
        """ECDSA's secret number of one use, which HACL* leaves to its caller: drawn until it is from 1 to the order less
        one (FIPS 186-5 §A.3.2), which the library says without telling how it knows."""
        for _ in range(64):
            drawn = self._random(32)
            if self._lib.Hacl_P256_validate_private_key(_octets(drawn, 32)):
                return drawn
        raise CryptoError("provider-error", "no scalar in 64 draws")

    def _sign_p256(self, private: bytes, message: bytes, nonce: bytes) -> bytes:
        out = (_U8 * 64)()
        if not self._lib.Hacl_P256_ecdsa_sign_p256_sha2(
            out, len(message), _octets(message), _octets(private, 32), _octets(nonce, 32)
        ):
            raise CryptoError("provider-error", "HACL* gives no signature")
        return bytes(out)

    def _rsa_number(self, number: int, bits: int):
        """`number` in as many octets as `bits` need, the most significant first. Of an exponent the header asks for as many
        as the modulus has; the code reads these."""
        if not 0 < bits <= RSA_MOST_BITS or not 0 < number < 1 << bits:
            raise CryptoError("invalid-key", f"an RSA number outside 1..2^{RSA_MOST_BITS}")
        size = (bits + 7) // 8
        return _octets(number.to_bytes(size, "big"), size)

    def _sign_pss(self, alg, private, message: bytes, salt: bytes) -> bytes:
        bits, e_bits = private.n.bit_length(), private.e.bit_length()
        n, e = self._rsa_number(private.n, bits), self._rsa_number(private.e, e_bits)
        if not 0 < private.d < private.n:
            raise CryptoError("invalid-key", "an RSA private exponent is from 1 to the modulus")
        d = self._rsa_number(private.d, bits)
        out = (_U8 * ((bits + 7) // 8))()
        if not self._lib.Hacl_RSAPSS_rsapss_skey_sign(
            _HASH[alg.digest],
            bits,
            e_bits,
            bits,  # of the private exponent, whose own are a secret
            n,
            e,
            d,
            len(salt),
            _octets(salt),
            len(message),
            _octets(message),
            out,
        ):  # it checks what it signed under the public exponent
            raise CryptoError("invalid-key", "the RSA private key is not its public key's")
        return bytes(out)

    def _verify(self, alg, public, message, signature, params) -> bool:
        text, size = _octets(message), len(message)
        if alg.padding is not None:
            bits, e_bits = public.n.bit_length(), public.e.bit_length()
            n, e = self._rsa_number(public.n, bits), self._rsa_number(public.e, e_bits)
            sig = _octets(signature, (bits + 7) // 8)
            return self._lib.Hacl_RSAPSS_rsapss_pkey_verify(
                _HASH[alg.digest], bits, e_bits, n, e, params, len(signature), sig, size, text
            )
        if alg.curve is not None:
            raw = _octets(public[1:], 64)
            if not self._lib.Hacl_P256_validate_public_key(raw):
                raise CryptoError("invalid-key", "the point is not on P-256")
            r, s = (_octets(number.to_bytes(32, "big"), 32) for number in params)
            return self._lib.Hacl_P256_ecdsa_verif_p256_sha2(size, text, raw, r, s)
        return self._lib.EverCrypt_Ed25519_verify(
            _octets(bytes(public), 32), size, text, _octets(signature, 64)
        )
