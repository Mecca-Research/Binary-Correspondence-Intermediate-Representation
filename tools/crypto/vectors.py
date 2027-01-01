"""IF-19's vector gate: Wycheproof and NIST ACVP vectors on every provider.

    python3 tools/crypto/vectors.py --fetch DIR            # both suites, at their pinned commits
    python3 tools/crypto/vectors.py --fetch-hacl DIR       # HACL*'s C distribution, likewise, to build
    python3 tools/crypto/vectors.py --run DIR [--require openssl,hacl,evercrypt,intree-c,intree-python]
                                    [--json-out FILE]      # exit 0 only on PASS

**The vectors.** Wycheproof (C2SP, Apache-2.0) and the sample vectors NIST's ACVP-Server
publishes for CAVP (NIST-developed software, redistributable with its notice) are fetched by
commit (`WYCHEPROOF`, `ACVP`), sparsely, and held to one digest of the files read (`DIGEST`):
what `--run` reads is what was reviewed. Neither is vendored.

**The providers**: OpenSSL through pyca/cryptography (`openssl`, hosted), HACL* as CPython
builds it in (`hacl`), HACL* from a full build (`evercrypt`, hosted: `BCIR_HACL_LIBRARY` names the
`libevercrypt.so`), and BCIR's own units, the C rail (`intree-c`) and the oracle's Ed25519
(`intree-python`). A provider that cannot be constructed here is UNAVAILABLE; `--require` names
the ones whose absence is a failure (the CI job that installs them passes them all, L2).

**HACL*'s distribution** (`--fetch-hacl`) is held as the vectors are: its commit (`HACL`) and one
digest over every file of it (`HACL_DIGEST`). What it fetches is `DIR/hacl-star`, never vendored; the
build goes into a copy, since a file more than the pinned ones is refused:
`cd COPY/dist/gcc-compatible && ./configure && make libevercrypt.so`.

**The verdict** (`bcir.crypto.vectors.outcome`) fails closed: no provider accepts an invalid
case; no valid case is refused but by a declared policy reason; every accepted output equals
the vector's. Every algorithm a provider declares runs at least `MIN_PER_ALGORITHM` vectors, so
a provider cannot pass by declaring what it never exercises, and each provider runs at least
its floor (`FLOORS`). Then the differential: on seeded inputs of every length class BCIR's own
units give what every reference provider gives (digests, MACs, HKDF, Ed25519 public keys and
signatures, and the same verdict on mutated signatures).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.crypto import vectors  # noqa: E402
from bcir.crypto.policy import ALGORITHMS, CryptoError, KeyPolicy  # noqa: E402

WYCHEPROOF_REPO = "https://github.com/C2SP/wycheproof"
WYCHEPROOF = "cb2308fa39a7451e03405ef4796d62dc9924d82d"
ACVP_REPO = "https://github.com/usnistgov/ACVP-Server"
ACVP = "c719d09ba78c58c8a2083f0967c23fafb2e088bc"

WYCHEPROOF_FILES = tuple(
    "testvectors_v1/" + f
    for f in (
        "aes_gcm_test.json",
        "aes_cbc_pkcs5_test.json",
        "aes_wrap_test.json",
        "rsa_oaep_2048_sha256_mgf1sha256_test.json",
        "rsa_oaep_2048_sha384_mgf1sha384_test.json",
        "rsa_oaep_2048_sha512_mgf1sha512_test.json",
        "rsa_oaep_3072_sha256_mgf1sha256_test.json",
        "rsa_pkcs1_2048_test.json",
        "rsa_pkcs1_3072_test.json",
        "rsa_pkcs1_4096_test.json",
        "chacha20_poly1305_test.json",
        "hmac_sha256_test.json",
        "hmac_sha384_test.json",
        "hmac_sha512_test.json",
        "hmac_sha3_256_test.json",
        "hmac_sha3_384_test.json",
        "hmac_sha3_512_test.json",
        "hkdf_sha256_test.json",
        "hkdf_sha384_test.json",
        "hkdf_sha512_test.json",
        "x25519_test.json",
        "ecdh_secp256r1_ecpoint_test.json",
        "ecdh_secp384r1_ecpoint_test.json",
        "ed25519_test.json",
        "ecdsa_secp256r1_sha256_test.json",
        "ecdsa_secp256r1_sha256_p1363_test.json",
        "ecdsa_secp384r1_sha384_test.json",
        "ecdsa_secp384r1_sha384_p1363_test.json",
        "rsa_signature_2048_sha256_test.json",
        "rsa_signature_2048_sha384_test.json",
        "rsa_signature_2048_sha512_test.json",
        "rsa_signature_3072_sha256_test.json",
        "rsa_signature_4096_sha384_test.json",
        "rsa_pss_2048_sha256_mgf1_0_test.json",
        "rsa_pss_2048_sha256_mgf1_32_test.json",
        "rsa_pss_2048_sha384_mgf1_48_test.json",
        "rsa_pss_3072_sha256_mgf1_32_test.json",
        "rsa_pss_4096_sha384_mgf1_48_test.json",
        "rsa_pss_4096_sha512_mgf1_32_test.json",
        "rsa_pss_4096_sha512_mgf1_64_test.json",
        "mlkem_512_test.json",
        "mlkem_768_test.json",
        "mlkem_1024_test.json",
        "mlkem_512_encaps_test.json",
        "mlkem_768_encaps_test.json",
        "mlkem_1024_encaps_test.json",
        "mlkem_512_keygen_seed_test.json",
        "mlkem_768_keygen_seed_test.json",
        "mlkem_1024_keygen_seed_test.json",
        "mldsa_44_verify_test.json",
        "mldsa_65_verify_test.json",
        "mldsa_87_verify_test.json",
        "mldsa_44_sign_seed_test.json",
        "mldsa_65_sign_seed_test.json",
        "mldsa_87_sign_seed_test.json",
    )
) + ("LICENSE",)

ACVP_FILES = tuple(
    f"gen-val/json-files/{d}/internalProjection.json"
    for d in (
        "SHA2-256-1.0",
        "SHA2-384-1.0",
        "SHA2-512-1.0",
        "SHA3-256-2.0",
        "SHA3-384-2.0",
        "SHA3-512-2.0",
        "HMAC-SHA2-256-2.0",
        "HMAC-SHA2-384-2.0",
        "HMAC-SHA3-256-2.0",
        "ACVP-AES-GCM-1.0",
        "ACVP-AES-CBC-1.0",
        "ACVP-AES-KW-1.0",
        "kdf-components-ansix9.63-1.0",
        "ECDSA-SigVer-FIPS186-5",
        "EDDSA-SigVer-1.0",
        "RSA-SigVer-FIPS186-5",
        "ML-KEM-keyGen-FIPS203",
        "ML-KEM-encapDecap-FIPS203",
        "ML-DSA-keyGen-FIPS204",
        "ML-DSA-sigVer-FIPS204",
    )
) + ("README.md",)

#: SHA-256 over the fetched files (`_digest`).
DIGEST = "7af80ff80139befd4cbfb177f00653497e413d0d1938a72985824521a14b9967"
PROVIDERS = ("openssl", "hacl", "evercrypt", "intree-c", "intree-python")

#: HACL*: the C distribution for gcc and clang, and the headers that it includes.
HACL_REPO = "https://github.com/hacl-star/hacl-star"
HACL = "f557259007db9933442dde10aa995c1b00bd3446"
HACL_TREES = ("dist/gcc-compatible", "dist/karamel")
HACL_FILES = ("LICENSE",)
#: SHA-256 over every file of them (`_hacl_digest`).
HACL_DIGEST = "c26761da3525e223743b279e9de2b548752cfbf66f7c3efeeedc65c1ddc44127"

#: Executed vectors (pass + policy) each provider must reach when it runs.
FLOORS = {
    "openssl": 8000,
    "hacl": 1500,
    "evercrypt": 7400,  # within its reach on a CPU without AES-GCM
    "intree-c": 1500,
    "intree-python": 200,
}
MIN_PER_ALGORITHM = 5
#: The production policy, but that it names every registered algorithm.
EVERY = KeyPolicy(allowed=frozenset(ALGORITHMS))
MAX_FILE = 32 << 20


def _digest(d: str) -> str:
    h = hashlib.sha256()
    for sub, files in (("wycheproof", WYCHEPROOF_FILES), ("acvp", ACVP_FILES)):
        for rel in files:
            path = os.path.join(d, sub, rel)
            h.update(f"{sub}/{rel}".encode() + b"\0")
            with open(path, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def _walk(root: str) -> list[str]:
    """Every file under `root`, by its path there; a link is an `OSError`."""
    found = []
    for at, dirs, files in os.walk(root):
        for name in dirs + files:
            path = os.path.join(at, name)
            if os.path.islink(path):
                raise OSError(f"{path} is a link")
        found += [
            os.path.relpath(os.path.join(at, name), root).replace(os.sep, "/") for name in files
        ]
    return sorted(found)


def _hacl_digest(root: str) -> str:
    """Of what is there, so that a file more or less is another digest."""
    h = hashlib.sha256()
    for rel in _walk(root):
        with open(os.path.join(root, rel), "rb") as fh:
            h.update(rel.encode() + b"\0" + hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def _checkout(d: str, name: str, repo: str, pin: str, files: tuple[str, ...]) -> str | None:
    """The checkout of `files` at `pin`, or None where git fails."""
    src = os.path.join(d, "src-" + name)
    os.makedirs(src, exist_ok=True)

    def git(*args) -> int:
        try:
            return subprocess.run(
                ["git", "-C", src, *args], capture_output=True, timeout=900
            ).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"FAIL: git {args[0]}: {exc}", file=sys.stderr)
            return 1

    if not os.path.isdir(os.path.join(src, ".git")):
        for step in (("init", "-q"), ("config", "gc.auto", "0"), ("remote", "add", "origin", repo)):
            if git(*step):
                return None
    steps = (
        ("sparse-checkout", "set", "--no-cone", *("/" + f for f in files)),
        ("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", pin),
        ("checkout", "-q", pin),
    )
    for step in steps:
        if git(*step):
            print(f"FAIL: git {' '.join(step[:2])} ({name})", file=sys.stderr)
            return None
    return src


def _copy(d: str, name: str, src: str, files) -> bool:
    out = os.path.join(d, name)
    for rel in files:
        path = os.path.join(src, rel)
        if not os.path.isfile(path) or os.path.islink(path) or os.path.getsize(path) > MAX_FILE:
            print(
                f"FAIL: {name}: {rel} is missing, a link, or past {MAX_FILE} octets",
                file=sys.stderr,
            )
            return False
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        shutil.copy(path, os.path.join(out, rel))  # with its mode: `configure` is run
    return True


def _fetch_one(d: str, name: str, repo: str, pin: str, files: tuple[str, ...]) -> bool:
    src = _checkout(d, name, repo, pin, files)
    return src is not None and _copy(d, name, src, files)


def fetch(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    try:
        if _digest(d) == DIGEST:
            print(f"vectors digest {DIGEST} (already fetched)")
            return 0
    except OSError:
        pass
    if not (
        _fetch_one(d, "wycheproof", WYCHEPROOF_REPO, WYCHEPROOF, WYCHEPROOF_FILES)
        and _fetch_one(d, "acvp", ACVP_REPO, ACVP, ACVP_FILES)
    ):
        return 1
    got = _digest(d)
    print(f"vectors digest {got}")
    if got != DIGEST:
        print(f"FAIL: the vectors' digest is not the pinned {DIGEST}", file=sys.stderr)
        return 1
    return 0


def fetch_hacl(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "hacl-star")
    try:
        if _hacl_digest(out) == HACL_DIGEST:
            print(f"HACL* digest {HACL_DIGEST} (already fetched)")
            return 0
        if os.path.exists(out):  # it may be somebody's: it is not removed here
            print(f"FAIL: {out} is not the pinned HACL*; remove it", file=sys.stderr)
            return 1
        src = _checkout(d, "hacl-star", HACL_REPO, HACL, HACL_TREES + HACL_FILES)
        if src is None:
            return 1
        files = [f"{tree}/{rel}" for tree in HACL_TREES for rel in _walk(os.path.join(src, tree))]
        if not _copy(d, "hacl-star", src, (*files, *HACL_FILES)):
            return 1
        got = _hacl_digest(out)
    except OSError as exc:
        print(f"FAIL: HACL*: {exc}", file=sys.stderr)
        return 1
    print(f"HACL* digest {got}")
    if got != HACL_DIGEST:
        print(f"FAIL: HACL*'s digest is not the pinned {HACL_DIGEST}", file=sys.stderr)
        return 1
    return 0


def cases(d: str) -> list:
    found = []
    for rel in WYCHEPROOF_FILES:
        if rel.endswith(".json"):
            found += vectors.read_wycheproof(os.path.join(d, "wycheproof", rel))
    for rel in ACVP_FILES:
        if rel.endswith(".json"):
            found += vectors.read_acvp(os.path.join(d, "acvp", rel))
    return found


def provider(name: str):
    """The provider `name`, or the reason it is unavailable here."""
    try:
        if name == "openssl":
            from bcir.hosted.crypto.openssl import OpenSSL

            return OpenSSL(policy=EVERY)  # the legacy algorithms too, which no other backend has
        if name == "hacl":
            from bcir.crypto.hacl import HaclCPython

            return HaclCPython()
        if name == "evercrypt":
            from bcir.hosted.crypto.evercrypt import EverCrypt

            return EverCrypt()
        if name == "intree-c":
            from bcir.crypto.intree import InTreeC

            return InTreeC()
        if name == "intree-python":
            from bcir.crypto.intree import InTreePython

            return InTreePython()
    except Exception as exc:  # an unavailable provider is a structured verdict (L1)
        return f"{type(exc).__name__}: {exc}"
    return f"no provider {name!r}"


def available(name: str):
    """`provider(name)`, or why it is unavailable: a provider that declares no algorithm here
    (HACL* on a CPython before 3.12) has nothing to run, and that is an absence, not a pass."""
    p = provider(name)
    if not isinstance(p, str) and not p.algorithms():
        return f"{p.identity.text()} declares no algorithm on this interpreter"
    return p


def _inputs(count: int = 96):
    for i in range(count):
        seed = hashlib.sha256(b"if-19 differential %d" % i).digest()
        length = (0, 1, 31, 32, 55, 56, 63, 64, 65, 111, 112, 127, 128, 129, 1000)[i % 15] + i // 15
        yield seed, (hashlib.sha512(seed).digest() * (length // 64 + 1))[:length]


def differential(found: dict) -> list[str]:
    """BCIR's units against every other provider on seeded inputs; the disagreements."""
    problems: list[str] = []
    own = [p for n, p in found.items() if n.startswith("intree")]
    refs = [p for n, p in found.items() if not n.startswith("intree")]
    compared = collections.Counter()

    def answer(p, op):
        try:
            return op(p)
        except CryptoError as exc:
            return f"refused: {exc.code}"

    ops = []
    for seed, msg in _inputs():
        ops += [
            ("sha256", lambda p, m=msg: p.digest("sha256", m)),
            ("sha512", lambda p, m=msg: p.digest("sha512", m)),
            ("hmac-sha256", lambda p, k=seed, m=msg: p.mac("hmac-sha256", k + m[:40], m)),
            (
                "hkdf-sha256",
                lambda p, k=seed, m=msg: p.hkdf("hkdf-sha256", m, k, m[:20], 32 + len(m) % 200),
            ),
            ("ed25519", lambda p, k=seed: p.public_key("ed25519", k)),
            ("ed25519", lambda p, k=seed, m=msg: p.sign("ed25519", k, m)),
        ]
    for name, op in ops:
        mine = [p for p in own if p.supports(name)]
        theirs = [p for p in refs if p.supports(name)]
        everyone = mine + theirs
        if not mine or len(everyone) < 2:
            continue
        answers = {p.identity.name: answer(p, op) for p in everyone}
        if len(set(map(repr, answers.values()))) != 1:
            problems.append(f"{name}: {sorted(answers)} disagree")
        compared[name] += 1
    # verdicts on mutated Ed25519 signatures
    signer = next((p for p in own + refs if p.supports("ed25519")), None)
    verifiers = [p for p in own + refs if p.supports("ed25519")]
    if signer is not None and len(verifiers) > 1:
        for seed, msg in _inputs(32):
            pk, sig = signer.public_key("ed25519", seed), signer.sign("ed25519", seed, msg)
            for bit in (0, 100, 255, 256, 300, 511):
                bad = bytearray(sig)
                bad[bit // 8] ^= 1 << (bit % 8)
                for candidate in (sig, bytes(bad)):
                    got = {
                        p.identity.name: answer(
                            p,
                            lambda p, c=candidate, k=pk, m=msg: (
                                p.verify("ed25519", k, m, c) is not None
                            ),
                        )
                        for p in verifiers
                    }
                    if len(set(map(repr, got.values()))) != 1:
                        problems.append(f"ed25519 verify: {got}")
                    compared["ed25519 verify"] += 1
    if not compared:
        problems.append("the differential compared nothing (no in-tree unit beside a reference)")
    print("differential: " + ", ".join(f"{k} {v}" for k, v in sorted(compared.items())))
    return problems


def run(d: str, require: set[str], json_out: str | None = None) -> int:
    report: dict = {"vectors": {"wycheproof": WYCHEPROOF, "acvp": ACVP}, "providers": {}}
    try:
        got = _digest(d)
    except OSError as exc:
        print(f"FAIL: the vectors are not fetched: {exc}")
        return 1
    if got != DIGEST:
        print(f"FAIL: the vectors' digest {got} is not the pinned {DIGEST}")
        return 1
    try:
        found_cases = cases(d)
    except (OSError, ValueError, KeyError) as exc:
        print(f"FAIL: the vectors do not read: {type(exc).__name__}: {exc}")
        return 1
    print(f"{len(found_cases)} vectors from {WYCHEPROOF[:12]} (Wycheproof) and {ACVP[:12]} (ACVP)")
    failures: list[str] = []
    found = {}
    for name in PROVIDERS:
        p = available(name)
        if isinstance(p, str):
            line = f"{name}: UNAVAILABLE ({p})"
            print(line)
            report["providers"][name] = {"verdict": "UNAVAILABLE", "reason": p}
            if name in require:
                failures.append(line)
            continue
        found[name] = p
        outcomes = vectors.run(found_cases, p)
        counts = vectors.tally(outcomes)
        executed = collections.Counter(
            o.case.algorithm for o in outcomes if o.verdict in ("pass", "policy")
        )
        print(f"{name}: {p.identity.text()}")
        print("  " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        absent = dict(getattr(p, "absent", {}))  # what it has not on this host, and why
        for algorithm, why in sorted(absent.items()):
            print(f"  without {algorithm}: {why}")
        bad = [o for o in outcomes if o.verdict == "fail"]
        for o in bad[:20]:
            print(
                f"  FAIL {o.case.source}/{o.case.file} tc {o.case.tc} ({o.case.expect}): {o.detail}"
            )
        if bad:
            failures.append(f"{name}: {len(bad)} vector(s) failed")
        thin = sorted(
            a for a in p.algorithms() if p.supports(a) and executed[a] < MIN_PER_ALGORITHM
        )
        if thin:
            failures.append(
                f"{name}: INVALID-VACUOUS: declared but under {MIN_PER_ALGORITHM} vectors: {thin}"
            )
        total = counts["pass"] + counts["policy"]
        if total < FLOORS[name]:
            failures.append(
                f"{name}: INVALID-VACUOUS: {total} vectors executed, under the floor {FLOORS[name]}"
            )
        report["providers"][name] = {
            "identity": json.loads(p.identity.canonical()),
            "counts": counts,
            "absent": absent,
            "per_algorithm": dict(sorted(executed.items())),
            "failures": [f"{o.case.source}/{o.case.file}#{o.case.tc}: {o.detail}" for o in bad],
        }
    failures += differential(found)
    report["verdict"] = "FAIL" if failures else "PASS"
    report["problems"] = failures
    if json_out:
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
    for line in failures:
        print(f"FAIL: {line}")
    print("PASS" if not failures else "FAIL")
    return 0 if not failures else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fetch", metavar="DIR")
    g.add_argument("--fetch-hacl", metavar="DIR")
    g.add_argument("--run", metavar="DIR")
    ap.add_argument("--require", default="", help="comma-separated providers whose absence fails")
    ap.add_argument("--json-out", metavar="FILE")
    a = ap.parse_args(argv)
    if a.fetch:
        return fetch(a.fetch)
    if a.fetch_hacl:
        return fetch_hacl(a.fetch_hacl)
    require = {x for x in a.require.split(",") if x}
    unknown = require - set(PROVIDERS)
    if unknown:
        print(f"FAIL: --require names no provider: {sorted(unknown)}")
        return 2
    return run(a.run, require, a.json_out)


if __name__ == "__main__":
    sys.exit(main())
