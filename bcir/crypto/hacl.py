"""IF-19: HACL*, the formally verified provider, as CPython builds it in.

HACL* (Apache-2.0; https://github.com/hacl-star/hacl-star) is verified in F* for memory
safety, functional correctness against its specification, and secret independence. CPython
vendors it and builds it into the interpreter: SHA-2 since 3.12 (`_sha2`), SHA-3 since 3.12
(`_sha3`, whose ``implementation`` names HACL), and HMAC since 3.14 (`_hmac`). This provider
reaches exactly those modules, so it needs no build and no package: what it can run depends on
the interpreter, and `algorithms()` says what that is. HKDF is RFC 5869's construction over
HACL*'s HMAC (the contract's default).

The families CPython does not carry (AEAD, X25519, Ed25519, ECDSA, RSA, ML-KEM, ML-DSA) are
outside this provider: a request for them is refused `unsupported`, never answered by another
implementation.
"""

from __future__ import annotations

import hashlib
import importlib
import sys

from bcir.crypto.policy import Algorithm, CryptoError
from bcir.crypto.provider import Provider, ProviderIdentity

_SHA2 = {"sha256": "sha256", "sha384": "sha384", "sha512": "sha512"}
_SHA3 = {"sha3-256": "sha3_256", "sha3-384": "sha3_384", "sha3-512": "sha3_512"}
_HMAC = {
    "hmac-sha256": "compute_sha256",
    "hmac-sha384": "compute_sha384",
    "hmac-sha512": "compute_sha512",
    "hmac-sha3-256": "compute_sha3_256",
    "hmac-sha3-384": "compute_sha3_384",
    "hmac-sha3-512": "compute_sha3_512",
}


def _module(name: str):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _module_build(*modules) -> str:
    h = hashlib.sha256(sys.version.encode())
    for mod in modules:
        if mod is None:
            continue
        path = getattr(mod, "__file__", None)
        if path:
            with open(path, "rb") as fh:
                h.update(fh.read())
        else:
            h.update(b"builtin:" + mod.__name__.encode())
    return h.hexdigest()


class HaclCPython(Provider):
    """HACL* through CPython's built-in modules."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._sha2 = _module("_sha2")
        sha3 = _module("_sha3")
        self._sha3 = (
            sha3 if sha3 is not None and getattr(sha3, "implementation", "") == "HACL" else None
        )
        self._hmac = _module("_hmac")
        version = sys.version.split()[0]
        self.identity = ProviderIdentity(
            "hacl-star",
            f"CPython {version} built-in modules",
            "HACL* as vendored by CPython",
            _module_build(self._sha2, self._sha3, self._hmac),
            True,
        )

    def algorithms(self) -> frozenset[str]:
        found = set()
        if self._sha2 is not None:
            found |= set(_SHA2)
            found |= {"x963-kdf-" + name for name in _SHA2}
        if self._sha3 is not None:
            found |= set(_SHA3)
        if self._hmac is not None:
            found |= set(_HMAC)
            found |= {"hkdf-sha256", "hkdf-sha384", "hkdf-sha512"}
        return frozenset(found)

    def _digest(self, alg: Algorithm, data: bytes) -> bytes:
        if alg.name in _SHA2:
            return getattr(self._sha2, _SHA2[alg.name])(data).digest()
        if alg.name in _SHA3:
            return getattr(self._sha3, _SHA3[alg.name])(data).digest()
        raise CryptoError("unsupported", alg.name)

    def _mac(self, alg: Algorithm, key: bytes, data: bytes) -> bytes:
        return getattr(self._hmac, _HMAC[alg.name])(key, data)
