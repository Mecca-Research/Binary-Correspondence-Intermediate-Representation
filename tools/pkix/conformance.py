"""IF-20's gate: x509-limbo and NIST PKITS over `bcir.pkix`.

    python3 tools/pkix/conformance.py --fetch DIR        # every suite, at its pin
    python3 tools/pkix/conformance.py --run DIR [--require-openssl] [--json-out FILE]

**The suites**, fetched by pin and held to one digest of what is read (`DIGEST`), never vendored:

* x509-limbo (C2SP, Apache-2.0) at `LIMBO`: `limbo.json`, its testcases with expectations;
* NIST's PKITS certificates and CRLs, from the `cryptography-vectors` distribution on PyPI
  (pyca, Apache-2.0 or BSD; the PKITS data is NIST's), pinned by version and SHA-256 (`VECTORS`);
* certvalidator's table of PKITS's expected results (MIT) at `CERTVALIDATOR`:
  `tests/fixtures/nist_pkits/pkits.json`, each test's path, its initial policy inputs and,
  for an invalid path, the error.

**The verdict** (`bcir.pkix.suites.judge`): every case of the declared subset gets the suite's
answer, so every expected rejection is a rejection and no valid path is refused; each declared
divergence still diverges (the list is exact); a PKITS path outside the subset is refused only
as unsupported, and never accepted when invalid. Floors keep a truncated suite from passing.
Signatures go to OpenSSL through pyca/cryptography (IF-19's hosted provider) and to the
oracle's Ed25519; `--require-openssl` makes its absence a failure (the CI job that installs it).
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
import zipfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.pkix import suites  # noqa: E402

LIMBO_REPO = "https://github.com/C2SP/x509-limbo"
LIMBO = "5a527272010712a5f27ba70eaacb3cc3e72f30cd"
CERTVALIDATOR_REPO = "https://github.com/MatthiasValvekens/certvalidator"
CERTVALIDATOR = "9892c0d6b6e32d3ac089715c163ae4e752ed02dc"
VECTORS = (
    "cryptography-vectors",
    "50.0.1",
    "d3cee4b954c6de4c187f0ceb9e92c2da4dda24aa67b17aa84d7bd2e52c813531",
)
PKITS_PREFIX = "cryptography_vectors/x509/PKITS_data/"
#: SHA-256 over every file --run reads (`_digest`).
DIGEST = "73996be9e17222b8011b8b44c06512e466d27973f64d88a3cc617be23a3aa2cc"
FLOORS = {"limbo-agree": 9700, "limbo-refused": 8800, "pkits-agree": 225, "pkits-refused": 120}
MAX_MEMBER = 1 << 20


def _digest(d: str) -> str:
    h = hashlib.sha256()
    files = [
        "limbo/limbo.json",
        "limbo/LICENSE",
        "certvalidator/pkits.json",
        "certvalidator/LICENSE",
    ]
    for sub in ("certs", "crls"):
        files += [f"pkits/{sub}/{n}" for n in sorted(os.listdir(os.path.join(d, "pkits", sub)))]
    for rel in files:
        h.update(rel.encode() + b"\0")
        with open(os.path.join(d, rel), "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def _git_files(d: str, name: str, repo: str, pin: str, files: dict) -> bool:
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
                return False
    for step in (
        ("sparse-checkout", "set", "--no-cone", *("/" + f for f in files)),
        ("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", pin),
        ("checkout", "-q", pin),
    ):
        if git(*step):
            print(f"FAIL: git {' '.join(step[:2])} ({name})", file=sys.stderr)
            return False
    os.makedirs(os.path.join(d, name), exist_ok=True)
    for rel, dest in files.items():
        path = os.path.join(src, rel)
        if not os.path.isfile(path) or os.path.islink(path):
            print(f"FAIL: {name}: {rel} is missing or a link", file=sys.stderr)
            return False
        shutil.copyfile(path, os.path.join(d, name, dest))
    return True


def _vectors(d: str) -> bool:
    """The pinned cryptography-vectors wheel, its PKITS certificates and CRLs extracted."""
    package, version, sha256 = VECTORS
    wheels = os.path.join(d, "wheel")
    os.makedirs(wheels, exist_ok=True)
    req = os.path.join(wheels, "requirements.txt")
    with open(req, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{package}=={version} --hash=sha256:{sha256}\n")
    try:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--only-binary",
                ":all:",
                "--require-hashes",
                "-r",
                req,
                "-d",
                wheels,
                "--disable-pip-version-check",
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL: pip download: {exc}", file=sys.stderr)
        return False
    if done.returncode != 0:
        print(f"FAIL: pip download: {done.stderr.strip()[-400:]}", file=sys.stderr)
        return False
    wheel = os.path.join(wheels, f"{package.replace('-', '_')}-{version}-py3-none-any.whl")
    with open(wheel, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != sha256:
            print("FAIL: the wheel is not the pinned one", file=sys.stderr)
            return False
    out = os.path.join(d, "pkits")
    if os.path.isdir(out):
        shutil.rmtree(out)
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            name = info.filename
            if not name.startswith(PKITS_PREFIX):
                continue
            rest = name[len(PKITS_PREFIX) :].split("/")
            if (
                len(rest) != 2
                or rest[0] not in ("certs", "crls")
                or not rest[1].endswith((".crt", ".crl"))
            ):
                continue
            if rest[1] in ("", ".", "..") or "\\" in rest[1] or info.file_size > MAX_MEMBER:
                print(f"FAIL: refusing the member {name!r}", file=sys.stderr)
                return False
            os.makedirs(os.path.join(out, rest[0]), exist_ok=True)
            with open(os.path.join(out, rest[0], rest[1]), "wb") as fh:
                fh.write(z.read(info))
    return True


def fetch(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    try:
        if _digest(d) == DIGEST:
            print(f"suites digest {DIGEST} (already fetched)")
            return 0
    except OSError:
        pass
    ok = (
        _git_files(
            d, "limbo", LIMBO_REPO, LIMBO, {"limbo.json": "limbo.json", "LICENSE": "LICENSE"}
        )
        and _git_files(
            d,
            "certvalidator",
            CERTVALIDATOR_REPO,
            CERTVALIDATOR,
            {"tests/fixtures/nist_pkits/pkits.json": "pkits.json", "LICENSE": "LICENSE"},
        )
        and _vectors(d)
    )
    if not ok:
        return 1
    got = _digest(d)
    print(f"suites digest {got}")
    if got != DIGEST:
        print(f"FAIL: the suites' digest is not the pinned {DIGEST}", file=sys.stderr)
        return 1
    return 0


def _providers(require_openssl: bool):
    from bcir.crypto.intree import InTreePython

    found = [InTreePython()]
    try:
        from bcir.hosted.crypto.openssl import OpenSSL

        found.append(OpenSSL())
    except ImportError as exc:
        if require_openssl:
            return None, f"the OpenSSL provider is required: {exc}"
        return found, f"OpenSSL is UNAVAILABLE ({exc}): RSA and ECDSA chains cannot validate"
    return found, None


def run(d: str, require_openssl: bool, json_out: str | None) -> int:
    try:
        got = _digest(d)
    except OSError as exc:
        print(f"FAIL: the suites are not fetched: {exc}")
        return 1
    if got != DIGEST:
        print(f"FAIL: the suites' digest {got} is not the pinned {DIGEST}")
        return 1
    providers, note = _providers(require_openssl)
    if providers is None:
        print(f"FAIL: {note}")
        return 1
    if note:
        print(note)
    print("providers: " + ", ".join(p.identity.text() for p in providers))
    verdicts = suites.limbo(suites.load_json(os.path.join(d, "limbo", "limbo.json")), providers)
    verdicts += suites.pkits(
        suites.load_json(os.path.join(d, "certvalidator", "pkits.json")),
        os.path.join(d, "pkits"),
        providers,
    )
    findings = suites.judge(verdicts)
    counts = collections.Counter()
    for v in verdicts:
        subset = v.scope is None and not (v.suite == "limbo" and v.case in suites.DIVERGENCES)
        if not subset:
            counts[f"{v.suite}-outside"] += 1
            continue
        counts[f"{v.suite}-cases"] += 1
        if v.agrees:
            counts[f"{v.suite}-agree"] += 1
            if not v.expected:
                counts[f"{v.suite}-refused"] += 1
    for suite in ("limbo", "pkits"):
        print(
            f"{suite}: {counts[suite + '-cases']} in the subset, {counts[suite + '-agree']} agree "
            f"({counts[suite + '-refused']} expected rejections rejected), {counts[suite + '-outside']} outside it"
        )
    print(
        f"limbo divergences declared: {len(suites.DIVERGENCES)}; PKITS tests refused as unsupported: "
        f"{len(suites.PKITS_UNSUPPORTED)}"
    )
    for floor, least in FLOORS.items():
        if counts[floor] < least:
            findings.append(f"INVALID-VACUOUS: {floor} {counts[floor]} is under the floor {least}")
    by_code = collections.Counter((v.suite, v.code) for v in verdicts)
    if json_out:
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "pins": {
                        "limbo": LIMBO,
                        "certvalidator": CERTVALIDATOR,
                        "vectors": list(VECTORS),
                    },
                    "counts": dict(counts),
                    "codes": {f"{s}:{c}": n for (s, c), n in sorted(by_code.items())},
                    "findings": findings,
                    "verdict": "FAIL" if findings else "PASS",
                },
                fh,
                indent=1,
                sort_keys=True,
            )
            fh.write("\n")
    for line in findings[:60]:
        print(f"FAIL: {line}")
    print("PASS" if not findings else f"FAIL ({len(findings)} finding(s))")
    return 0 if not findings else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fetch", metavar="DIR")
    g.add_argument("--run", metavar="DIR")
    ap.add_argument("--require-openssl", action="store_true")
    ap.add_argument("--json-out", metavar="FILE")
    a = ap.parse_args(argv)
    return fetch(a.fetch) if a.fetch else run(a.run, a.require_openssl, a.json_out)


if __name__ == "__main__":
    sys.exit(main())
