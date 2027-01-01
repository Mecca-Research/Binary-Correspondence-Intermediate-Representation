"""IF-19: the algorithm registry and the key policy.

Every algorithm a BCIR provider may run is named here once, with its kind, its object
identifier and the standard that defines it. A provider runs only what the registry names and
the policy admits: the policy is checked by the provider contract (`bcir.crypto.provider`)
before any backend sees a key, so every provider refuses the same keys for the same reason.

A refusal is a `CryptoError` with one of `CODES`. The codes are stable: a certificate, a test
or a vector run compares codes, never messages.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

from bcir.refusals import Refusal, held

#: Every refusal a provider may give, and what it means.
CODES = {
    "unknown-algorithm": "the registry names no such algorithm",
    "unsupported": "the provider does not implement the algorithm",
    "policy": "the key policy refuses the algorithm, the key or a parameter",
    "invalid-key": "the key is malformed, or is no key of the algorithm",
    "invalid-input": "an input is outside the algorithm's domain (a length, a range)",
    "verify-failed": "the signature does not verify",
    "auth-failed": "the authentication tag does not verify",
    "provider-error": "the provider failed; the operation is refused (fail closed)",
}

KINDS = (
    "digest",
    "mac",
    "kdf",
    "aead",
    "cipher",
    "keywrap",
    "encryption",
    "kex",
    "signature",
    "kem",
)


class CryptoError(Refusal):
    """A refusal: `code` is one of `CODES`, `detail` says what was refused."""

    def __init__(self, code: str, detail: str = "") -> None:
        if code not in CODES:
            raise ValueError(f"unknown refusal code {code!r}")
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = held(detail)


@dataclasses.dataclass(frozen=True)
class Algorithm:
    """One registered algorithm.

    `oid` is None where only the schemes that use an algorithm have an identifier. `digest` names
    the hash a MAC, KDF or signature is built over; `size` is the output length
    of a digest or MAC, the key length of an AEAD, the field length of an ECDSA curve, or the
    shared-secret length of a KEM.
    """

    name: str
    kind: str
    oid: str | None
    standard: str
    digest: str | None = None
    size: int | None = None
    curve: str | None = None
    padding: str | None = None


def _alg(*args, **kwargs) -> Algorithm:
    return Algorithm(*args, **kwargs)


_NIST_HASH = "2.16.840.1.101.3.4.2."
_PKCS1 = "1.2.840.113549.1.1."
_SMIME_ALG = "1.2.840.113549.1.9.16.3."

#: The registry. OIDs: RFC 5754 / NIST CSOR (hashes), RFC 4231 / RFC 8702 (HMAC), RFC 8619
#: (HKDF), RFC 5084 / RFC 8103 (AEAD), RFC 3565 (AES-CBC, AES key wrap), RFC 8017 (OAEP), RFC 8410 (X25519, Ed25519), RFC 5758 (ECDSA), RFC 8017 /
#: RFC 4055 (RSA), RFC 9881 / RFC 9935 and NIST CSOR (ML-DSA, ML-KEM).
ALGORITHMS: dict[str, Algorithm] = {
    a.name: a
    for a in (
        _alg("sha256", "digest", _NIST_HASH + "1", "FIPS 180-4", size=32),
        _alg("sha384", "digest", _NIST_HASH + "2", "FIPS 180-4", size=48),
        _alg("sha512", "digest", _NIST_HASH + "3", "FIPS 180-4", size=64),
        _alg("sha3-256", "digest", _NIST_HASH + "8", "FIPS 202", size=32),
        _alg("sha3-384", "digest", _NIST_HASH + "9", "FIPS 202", size=48),
        _alg("sha3-512", "digest", _NIST_HASH + "10", "FIPS 202", size=64),
        _alg("hmac-sha256", "mac", "1.2.840.113549.2.9", "RFC 2104", digest="sha256", size=32),
        _alg("hmac-sha384", "mac", "1.2.840.113549.2.10", "RFC 2104", digest="sha384", size=48),
        _alg("hmac-sha512", "mac", "1.2.840.113549.2.11", "RFC 2104", digest="sha512", size=64),
        _alg("hmac-sha3-256", "mac", _NIST_HASH + "14", "RFC 2104", digest="sha3-256", size=32),
        _alg("hmac-sha3-384", "mac", _NIST_HASH + "15", "RFC 2104", digest="sha3-384", size=48),
        _alg("hmac-sha3-512", "mac", _NIST_HASH + "16", "RFC 2104", digest="sha3-512", size=64),
        _alg("hkdf-sha256", "kdf", _SMIME_ALG + "28", "RFC 5869", digest="sha256"),
        _alg("hkdf-sha384", "kdf", _SMIME_ALG + "29", "RFC 5869", digest="sha384"),
        _alg("hkdf-sha512", "kdf", _SMIME_ALG + "30", "RFC 5869", digest="sha512"),
        # the key derivation function of ANSI X9.63 (SEC 1 §3.6.1), which RFC 5753's key agreement
        # uses: an algorithm of its own has no identifier there, the scheme names it with its hash
        _alg("x963-kdf-sha256", "kdf", None, "ANSI X9.63", digest="sha256"),
        _alg("x963-kdf-sha384", "kdf", None, "ANSI X9.63", digest="sha384"),
        _alg("x963-kdf-sha512", "kdf", None, "ANSI X9.63", digest="sha512"),
        _alg("aes-128-gcm", "aead", "2.16.840.1.101.3.4.1.6", "NIST SP 800-38D", size=16),
        _alg("aes-192-gcm", "aead", "2.16.840.1.101.3.4.1.26", "NIST SP 800-38D", size=24),
        _alg("aes-256-gcm", "aead", "2.16.840.1.101.3.4.1.46", "NIST SP 800-38D", size=32),
        _alg("chacha20-poly1305", "aead", _SMIME_ALG + "18", "RFC 8439", size=32),
        _alg("aes-128-cbc", "cipher", "2.16.840.1.101.3.4.1.2", "NIST SP 800-38A", size=16),
        _alg("aes-192-cbc", "cipher", "2.16.840.1.101.3.4.1.22", "NIST SP 800-38A", size=24),
        _alg("aes-256-cbc", "cipher", "2.16.840.1.101.3.4.1.42", "NIST SP 800-38A", size=32),
        _alg("aes-128-kw", "keywrap", "2.16.840.1.101.3.4.1.5", "RFC 3394", size=16),
        _alg("aes-192-kw", "keywrap", "2.16.840.1.101.3.4.1.25", "RFC 3394", size=24),
        _alg("aes-256-kw", "keywrap", "2.16.840.1.101.3.4.1.45", "RFC 3394", size=32),
        _alg(
            "rsa-oaep-sha256",
            "encryption",
            _PKCS1 + "7",
            "RFC 8017",
            digest="sha256",
            padding="oaep",
        ),
        _alg(
            "rsa-oaep-sha384",
            "encryption",
            _PKCS1 + "7",
            "RFC 8017",
            digest="sha384",
            padding="oaep",
        ),
        _alg(
            "rsa-oaep-sha512",
            "encryption",
            _PKCS1 + "7",
            "RFC 8017",
            digest="sha512",
            padding="oaep",
        ),
        # RSAES-PKCS1-v1_5, for messages of others that are not to be had otherwise (`LEGACY`)
        _alg("rsaes-pkcs1", "encryption", _PKCS1 + "1", "RFC 8017", padding="pkcs1"),
        _alg("x25519", "kex", "1.3.101.110", "RFC 7748", size=32),
        # ECDH over the NIST curves (TLS 1.3's secp256r1 and secp384r1), named by the curve's
        # OID; `size` is the shared secret's length, the x-coordinate (SEC 1 §3.3.1)
        _alg("ecdh-p256", "kex", "1.2.840.10045.3.1.7", "NIST SP 800-56A", size=32, curve="P-256"),
        _alg("ecdh-p384", "kex", "1.3.132.0.34", "NIST SP 800-56A", size=48, curve="P-384"),
        _alg("ed25519", "signature", "1.3.101.112", "RFC 8032", size=32),
        _alg(
            "ecdsa-p256-sha256",
            "signature",
            "1.2.840.10045.4.3.2",
            "FIPS 186-5",
            digest="sha256",
            size=32,
            curve="P-256",
        ),
        _alg(
            "ecdsa-p384-sha384",
            "signature",
            "1.2.840.10045.4.3.3",
            "FIPS 186-5",
            digest="sha384",
            size=48,
            curve="P-384",
        ),
        _alg(
            "rsa-pss-sha256", "signature", _PKCS1 + "10", "RFC 8017", digest="sha256", padding="pss"
        ),
        _alg(
            "rsa-pss-sha384", "signature", _PKCS1 + "10", "RFC 8017", digest="sha384", padding="pss"
        ),
        _alg(
            "rsa-pss-sha512", "signature", _PKCS1 + "10", "RFC 8017", digest="sha512", padding="pss"
        ),
        _alg(
            "rsa-pkcs1-sha256",
            "signature",
            _PKCS1 + "11",
            "RFC 8017",
            digest="sha256",
            padding="pkcs1",
        ),
        _alg(
            "rsa-pkcs1-sha384",
            "signature",
            _PKCS1 + "12",
            "RFC 8017",
            digest="sha384",
            padding="pkcs1",
        ),
        _alg(
            "rsa-pkcs1-sha512",
            "signature",
            _PKCS1 + "13",
            "RFC 8017",
            digest="sha512",
            padding="pkcs1",
        ),
        _alg("ml-dsa-44", "signature", "2.16.840.1.101.3.4.3.17", "FIPS 204"),
        _alg("ml-dsa-65", "signature", "2.16.840.1.101.3.4.3.18", "FIPS 204"),
        _alg("ml-dsa-87", "signature", "2.16.840.1.101.3.4.3.19", "FIPS 204"),
        _alg("ml-kem-512", "kem", "2.16.840.1.101.3.4.4.1", "FIPS 203", size=32),
        _alg("ml-kem-768", "kem", "2.16.840.1.101.3.4.4.2", "FIPS 203", size=32),
        _alg("ml-kem-1024", "kem", "2.16.840.1.101.3.4.4.3", "FIPS 203", size=32),
    )
}

#: Registered, and in no policy that does not name them: RSAES-PKCS1-v1_5 (RFC 8551 §2.3 has it as
#: "MUST-", RFC 8017 §7.2 for old applications alone) is open to the million message attack where
#: a caller tells how a decryption failed, which `Provider.rsa_unwrap` does not.
LEGACY = frozenset({"rsaes-pkcs1"})

#: Output lengths of the registered digests.
DIGEST_SIZE = {a.name: a.size for a in ALGORITHMS.values() if a.kind == "digest"}

#: ML-KEM's encoding sizes (FIPS 203 table 3): (ek, dk, ciphertext).
MLKEM_SIZES = {
    "ml-kem-512": (800, 1632, 768),
    "ml-kem-768": (1184, 2400, 1088),
    "ml-kem-1024": (1568, 3168, 1568),
}

#: ML-DSA's encoding sizes (FIPS 204 table 2): (pk, signature).
MLDSA_SIZES = {"ml-dsa-44": (1312, 2420), "ml-dsa-65": (1952, 3309), "ml-dsa-87": (2592, 4627)}

#: The ECDSA curves: field length in octets and the group order.
CURVES = {
    "P-256": (32, 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551),
    "P-384": (
        48,
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973,
    ),
}


def algorithm(name: str) -> Algorithm:
    """The registered algorithm `name`, or `CryptoError("unknown-algorithm")`."""
    found = ALGORITHMS.get(name)
    if found is None:
        raise CryptoError("unknown-algorithm", repr(name))
    return found


@dataclasses.dataclass(frozen=True)
class KeyPolicy:
    """What a provider may be asked to do. Checked before any backend sees a key.

    The defaults are BCIR's production policy: RSA moduli of 2048 to 8192 bits, a whole number of
    octets, with a FIPS 186-5 public exponent (odd, above 2^16, below 2^256); 96-bit AEAD nonces; a full
    128-bit tag on all that is sealed, and on what is opened no tag under 96 bits, the least that SP 800-38D
    §5.2.1.2 allows whatever the use (a caller whose format allows a short one says its size); PSS salts no
    longer than the digest, with MGF1 over the message digest; none of the `LEGACY` algorithms; and every
    input bounded at entry by `max_input`.
    """

    allowed: frozenset[str] = frozenset(ALGORITHMS) - LEGACY
    rsa_min_bits: int = 2048
    rsa_max_bits: int = 8192
    rsa_min_exponent: int = 65537
    rsa_max_exponent_bits: int = 256
    aead_nonce_sizes: frozenset[int] = frozenset({12})
    aead_tag_size: int = 16
    aead_min_tag_size: int = 12
    max_input: int = 1 << 28

    def admit(self, name: str) -> Algorithm:
        """The algorithm `name` if the registry names it and this policy allows it."""
        found = algorithm(name)
        if name not in self.allowed:
            raise CryptoError("policy", f"{name} is not allowed by the key policy")
        return found

    def bound(self, *inputs: bytes) -> None:
        """Every input within `max_input` octets, checked where the data enters (L3)."""
        for item in inputs:
            if not isinstance(item, (bytes, bytearray, memoryview)):
                raise CryptoError("invalid-input", f"expected octets, got {type(item).__name__}")
            if len(item) > self.max_input:
                raise CryptoError(
                    "policy", f"an input of {len(item)} octets exceeds the bound {self.max_input}"
                )

    def admit_rsa(self, n: int, e: int) -> None:
        bits = n.bit_length()
        if n <= 0 or n % 2 == 0:
            raise CryptoError("invalid-key", "an RSA modulus is odd and positive")
        if not self.rsa_min_bits <= bits <= self.rsa_max_bits or bits % 8:
            raise CryptoError(
                "policy",
                f"an RSA modulus of {bits} bits is outside {self.rsa_min_bits}..{self.rsa_max_bits}",
            )
        if e % 2 == 0 or e < self.rsa_min_exponent or e.bit_length() > self.rsa_max_exponent_bits:
            raise CryptoError("policy", "the RSA public exponent is outside FIPS 186-5's range")
        if e >= n:
            raise CryptoError("invalid-key", "the RSA public exponent is not below the modulus")

    def admit_aead(self, alg: Algorithm, key: bytes, nonce: bytes, tag_size: int) -> None:
        if len(key) != alg.size:
            raise CryptoError(
                "invalid-input", f"{alg.name} takes a {alg.size}-octet key, not {len(key)}"
            )
        if len(nonce) not in self.aead_nonce_sizes:
            raise CryptoError(
                "policy", f"a {len(nonce)}-octet nonce is not allowed by the key policy"
            )
        # only GCM defines what a tag cut short is (SP 800-38D §7.2); RFC 8439's is 16 octets
        least = self.aead_min_tag_size if alg.name.endswith("-gcm") else self.aead_tag_size
        if not least <= tag_size <= self.aead_tag_size:
            raise CryptoError(
                "policy", f"a {tag_size}-octet {alg.name} tag is not allowed by the key policy"
            )

    def admit_pss(self, alg: Algorithm, salt_length: int, mgf_digest: str) -> None:
        if mgf_digest != alg.digest:
            raise CryptoError(
                "policy", f"MGF1 over {mgf_digest} with a {alg.digest} message digest"
            )
        if not 0 <= salt_length <= DIGEST_SIZE[alg.digest]:
            raise CryptoError(
                "policy", f"a PSS salt of {salt_length} octets is longer than the digest"
            )

    def canonical(self) -> str:
        record = dataclasses.asdict(self)
        record["allowed"] = sorted(self.allowed)
        record["aead_nonce_sizes"] = sorted(self.aead_nonce_sizes)
        return json.dumps(record, sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        """The policy's identity: SHA-256 over its canonical record (recorded in certificates)."""
        return hashlib.sha256(self.canonical().encode("ascii")).hexdigest()


#: BCIR's production policy.
DEFAULT_POLICY = KeyPolicy()
