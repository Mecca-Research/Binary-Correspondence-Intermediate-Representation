"""IF-19: BCIR's own primitives as providers, held to the reference providers.

BCIR keeps three primitives of its own: SHA-256 and HMAC-SHA256 (`runtime/c/bcir_sha256.c`)
and Ed25519 with its SHA-512 (`runtime/c/bcir_ed25519.c`, and the oracle's
`bcir.abi.ed25519`). They stay, and are held to both reference providers on the same vectors
(`tools/crypto/vectors.py`). Two rails:

* ``InTreeC``: the C units, compiled into a shared library on demand (a C compiler and the
  checkout's `runtime/c/` are needed; without them the provider is unavailable);
* ``InTreePython``: the oracle's Ed25519. It is the reference, not a production path: Python's
  integers are not constant-time, so the constant-time checks cover the C units only.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

from bcir.abi import ed25519 as _ed25519
from bcir.crypto.policy import Algorithm, CryptoError
from bcir.crypto.provider import Provider, ProviderIdentity

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RUNTIME_C = os.path.join(_ROOT, "runtime", "c")

#: The C units the in-tree provider is built from (the manifest's `bcir_base` carries them).
C_UNITS = ("bcir_sha256.c", "bcir_ed25519.c")


class Unavailable(RuntimeError):
    """The provider cannot be built or loaded here (no compiler, no checkout)."""


def _compiler() -> str | None:
    return (
        os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    )


def build_library(out_dir: str, cc: str | None = None) -> str:
    """Compile the C units into ``out_dir/libbcir_intree_crypto.so``; its path."""
    cc = cc or _compiler()
    if cc is None:
        raise Unavailable("no C compiler")
    sources = [os.path.join(RUNTIME_C, unit) for unit in C_UNITS]
    if not all(os.path.isfile(s) for s in sources):
        raise Unavailable("runtime/c/ is not in this installation")
    out = os.path.join(out_dir, "libbcir_intree_crypto.so")
    cmd = [
        cc,
        "-std=c11",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        RUNTIME_C,
        *sources,
        "-o",
        out,
    ]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unavailable(f"the compiler did not run: {exc}") from None
    if done.returncode != 0:
        # Not an absence: the tree's own units did not build, which no caller may read as a skip.
        from bcir.toolchain import BuildFailed

        raise BuildFailed(f"the in-tree crypto units did not build: {done.stderr.strip()[:400]}")
    return out


def _build_digest(cc: str) -> str:
    h = hashlib.sha256()
    for unit in C_UNITS + ("bcir_sha256.h", "bcir_ed25519.h", "bcir_bytes.h"):
        with open(os.path.join(RUNTIME_C, unit), "rb") as fh:
            h.update(unit.encode() + b"\0" + fh.read() + b"\0")
    try:
        version = subprocess.run(
            [cc, "--version"], capture_output=True, text=True
        ).stdout.splitlines()[0]
    except (OSError, IndexError):
        version = cc
    h.update(version.encode())
    return h.hexdigest()


class InTreeC(Provider):
    """The C units through ctypes: sha256, sha512, hmac-sha256, hkdf-sha256 (RFC 5869 over the
    unit's HMAC) and ed25519."""

    def __init__(self, library: str | None = None, *, cc: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        cc = cc or _compiler()
        self._tmp = None
        if library is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="bcir-intree-")
            library = build_library(self._tmp.name, cc)
        lib = ctypes.CDLL(library)
        u8p, size = ctypes.c_char_p, ctypes.c_size_t
        lib.bcir_sha256_digest.argtypes = [u8p, size, ctypes.c_void_p]
        lib.bcir_sha512_digest.argtypes = [u8p, size, ctypes.c_void_p]
        lib.bcir_hmac_sha256.argtypes = [u8p, size, u8p, size, ctypes.c_void_p]
        lib.bcir_ed25519_public_key.argtypes = [u8p, ctypes.c_void_p]
        lib.bcir_ed25519_sign.argtypes = [u8p, u8p, size, ctypes.c_void_p]
        lib.bcir_ed25519_verify.argtypes = [u8p, u8p, size, u8p]
        lib.bcir_ed25519_verify.restype = ctypes.c_int
        for fn in (
            "bcir_sha256_digest",
            "bcir_sha512_digest",
            "bcir_hmac_sha256",
            "bcir_ed25519_public_key",
            "bcir_ed25519_sign",
        ):
            getattr(lib, fn).restype = None
        self._lib = lib
        self.identity = ProviderIdentity(
            "bcir-intree-c",
            "runtime/c (" + ", ".join(C_UNITS) + ")",
            "BCIR in-tree units",
            _build_digest(cc) if cc else "unknown",
            False,
        )

    def algorithms(self) -> frozenset[str]:
        return frozenset(
            {
                "sha256",
                "sha512",
                "hmac-sha256",
                "hkdf-sha256",
                "x963-kdf-sha256",
                "x963-kdf-sha512",
                "ed25519",
            }
        )

    def _digest(self, alg: Algorithm, data: bytes) -> bytes:
        out = ctypes.create_string_buffer(alg.size)
        fn = self._lib.bcir_sha256_digest if alg.name == "sha256" else self._lib.bcir_sha512_digest
        if alg.name not in ("sha256", "sha512"):
            raise CryptoError("unsupported", alg.name)
        fn(data, len(data), out)
        return out.raw

    def _mac(self, alg: Algorithm, key: bytes, data: bytes) -> bytes:
        out = ctypes.create_string_buffer(32)
        self._lib.bcir_hmac_sha256(key, len(key), data, len(data), out)
        return out.raw

    def _public_key(self, alg: Algorithm, private: bytes) -> bytes:
        out = ctypes.create_string_buffer(32)
        self._lib.bcir_ed25519_public_key(bytes(private), out)
        return out.raw

    def _sign(self, alg, private, message, encoding, salt_length, context) -> bytes:
        out = ctypes.create_string_buffer(64)
        self._lib.bcir_ed25519_sign(bytes(private), message, len(message), out)
        return out.raw

    def _verify(self, alg, public, message, signature, params) -> bool:
        return self._lib.bcir_ed25519_verify(bytes(public), message, len(message), signature) == 1


class InTreePython(Provider):
    """The oracle's Ed25519 (`bcir.abi.ed25519`)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        with open(_ed25519.__file__, "rb") as fh:
            build = hashlib.sha256(fh.read()).hexdigest()
        self.identity = ProviderIdentity(
            "bcir-intree-python", "bcir.abi.ed25519", "BCIR oracle", build, False
        )

    def algorithms(self) -> frozenset[str]:
        return frozenset({"ed25519"})

    def _public_key(self, alg, private) -> bytes:
        return _ed25519.public_key(bytes(private))

    def _sign(self, alg, private, message, encoding, salt_length, context) -> bytes:
        return _ed25519.sign(bytes(private), message)

    def _verify(self, alg, public, message, signature, params) -> bool:
        return _ed25519.verify(bytes(public), message, signature) is True
