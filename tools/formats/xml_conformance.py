"""IF-17's gate: the W3C XML Conformance Test Suite over `bcir.formats.xml10`.

    python3 tools/formats/xml_conformance.py --fetch DIR   # the suite, at the pinned commit
    python3 tools/formats/xml_conformance.py --run DIR     # exit 0 only on PASS

**The suite.** www.w3.org is not reachable from every host this repository is built on, so the
suite is read from the copy Qt's qtbase carries for its own XML reader's tests
(`tests/auto/corelib/serialization/qxmlstream/XML-Test-Suite`), fetched by commit (`PIN`) and
held to a digest of its files (`DIGEST`). It is the W3C's suite under the W3C Software License,
which permits redistribution with its notice; it is fetched, never vendored. Qt keeps James
Clark's tests zipped; `--fetch` extracts them, refusing any member that would land outside the
directory or pass a size bound.

**The declared subset**: the tests that need no external entity (`ENTITIES="none"`), of XML 1.0
and Namespaces in XML 1.0 -- XML 1.1 and Namespaces 1.1 are outside this profile. Two rules of
the suite's own revisions apply:

* the IBM tests of Appendix B (`SECTIONS="B."`, productions 85 to 89) test the Fourth Edition's
  character classes, which the Fifth Edition replaced with §2.3's ranges; the W3C's later
  revision of the suite marks them for editions 1 to 4. Under the Fifth Edition their documents
  are well-formed, and they are counted apart, not required to be refused;
* where `xmltest_updates` holds a corrected expected output for one of James Clark's tests, the
  correction is the expectation (the four with notations: the second canonical form).

**The verdict** fails closed (docs/security/laws.md L1, L2): no not-well-formed document is
accepted; no valid or invalid document is refused as not well-formed, namespace-invalid or past
a bound; every refusal as outside the profile names a declared reason (`PROFILE_CODES`: entity
expansion beyond the five predefined, external entities, parameter entities, encodings); every
accepted document with an expected output gives it, octet for octet; nothing but the module's own
error escapes; and the run meets its floors (tests run, not-well-formed documents refused,
outputs compared), so an empty or truncated suite cannot pass.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile

REPO = "https://github.com/qt/qtbase"
PIN = "4dcd32c560b846cc07e4a837450a1d97681742be"
SUBDIR = "tests/auto/corelib/serialization/qxmlstream/XML-Test-Suite/xmlconf"
LICENSE = "tests/auto/corelib/serialization/qxmlstream/LICENSE.XML-Test-Suite.txt"
#: SHA-256 over the extracted suite (`_tree_digest`): what --run reads is what was reviewed.
DIGEST = "2697e98e6dacf699c78aabfa61f25c1621f409e824674420892b30ed281f8c5e"
MAX_MEMBER = 1 << 20
MAX_TOTAL = 64 << 20
FLOORS = {"run": 1200, "refused": 800, "outputs": 200}
_ATTR = re.compile(r"""(\w+)\s*=\s*(["'])(.*?)\2""", re.S)


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _tree_digest(root: str) -> str:
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "CVS")
        for f in sorted(files):
            p = os.path.join(d, f)
            h.update(os.path.relpath(p, root).replace(os.sep, "/").encode() + b"\0")
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def fetch(d: str) -> int:
    suite = os.path.join(d, "xmlconf")
    if os.path.isfile(os.path.join(suite, "xmlconf.xml")) and _tree_digest(suite) == DIGEST:
        print(f"suite digest {DIGEST} (already fetched)")
        return 0
    src = os.path.join(d, "qtbase")
    os.makedirs(src, exist_ok=True)

    def git(*args) -> int:
        try:
            return subprocess.run(
                ["git", "-C", src, *args], capture_output=True, timeout=600
            ).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"FAIL: git {args[0]}: {exc}", file=sys.stderr)
            return 1

    if not os.path.isdir(os.path.join(src, ".git")):
        for step in (("init", "-q"), ("remote", "add", "origin", REPO)):
            if git(*step):
                return 1
    steps = (
        ("sparse-checkout", "set", "--no-cone", SUBDIR, LICENSE),
        ("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", PIN),
        ("checkout", "-q", PIN),
    )
    for step in steps:
        if git(*step):
            print(f"FAIL: git {' '.join(step[:2])}", file=sys.stderr)
            return 1
    suite = os.path.join(d, "xmlconf")
    if os.path.isdir(suite):
        shutil.rmtree(suite)
    shutil.copytree(os.path.join(src, SUBDIR), suite, ignore=shutil.ignore_patterns("CVS"))
    shutil.copy(os.path.join(src, LICENSE), os.path.join(d, "LICENSE.XML-Test-Suite.txt"))
    try:
        _extract(os.path.join(suite, "xmltest.zip"), suite)
    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        print(f"FAIL: xmltest.zip: {exc}", file=sys.stderr)
        return 1
    got = _tree_digest(suite)
    print(f"suite digest {got}")
    if got != DIGEST:
        print(f"FAIL: the suite's digest is not the pinned {DIGEST}", file=sys.stderr)
        return 1
    return 0


def _extract(zpath: str, into: str) -> None:
    """James Clark's tests, refusing a member that would land outside `into` or pass a bound."""
    root = os.path.realpath(into)
    total = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            target = os.path.realpath(os.path.join(root, info.filename))
            if not target.startswith(root + os.sep) or os.path.isabs(info.filename):
                raise ValueError(f"member {info.filename!r} lands outside the suite")
            if info.file_size > MAX_MEMBER or (total := total + info.file_size) > MAX_TOTAL:
                raise ValueError(f"member {info.filename!r} passes the size bound")
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                data = src.read(MAX_MEMBER + 1)
                if len(data) > MAX_MEMBER:
                    raise ValueError(f"member {info.filename!r} passes the size bound")
                dst.write(data)


def tests(root: str) -> list:
    """Every test of the catalog: the parts xmlconf.xml names, and James Clark's tests from
    finalCatalog.xml (Qt's copy keeps them zipped, without their own catalog file)."""
    with open(os.path.join(root, "xmlconf.xml"), encoding="utf-8") as fh:
        cat = fh.read()
    out = []
    for _, rel in re.findall(r'<!ENTITY\s+(\S+)\s+SYSTEM\s+"([^"]+)"', cat):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                out += _cases(fh.read(), os.path.dirname(p))
    with open(os.path.join(root, "finalCatalog.xml"), encoding="utf-8") as fh:
        fc = fh.read()
    m = re.search(r'xml:base="xmltest/">(.*?)</TESTCASES>\s*</TESTCASES>', fc, re.S)
    if m:
        out += _cases(m.group(1), os.path.join(root, "xmltest"))
    return out


def _cases(text: str, base: str) -> list:
    out = []
    for m in re.finditer(r"<TEST\s([^>]*)>", text):
        a = {k: v for k, _, v in _ATTR.findall(m.group(1))}
        a["_base"] = base
        out.append(a)
    return out


def in_subset(a: dict) -> bool:
    return (
        a.get("ENTITIES", "none") == "none"
        and a.get("VERSION", "1.0") == "1.0"
        and a.get("RECOMMENDATION", "") not in ("XML1.1", "NS1.1")
    )


def run(d: str) -> int:
    sys.path.insert(0, _repo_root())
    from bcir.formats import xml10 as X

    root = os.path.join(d, "xmlconf")
    if not os.path.isfile(os.path.join(root, "xmlconf.xml")):
        print(f"FAIL: no suite under {d} (run --fetch first)", file=sys.stderr)
        return 1
    if _tree_digest(root) != DIGEST:
        print(f"FAIL: the suite under {d} is not the pinned one", file=sys.stderr)
        return 1
    updates = os.path.join(root, "xmltest_updates")
    stats: collections.Counter = collections.Counter()
    problems = []
    for a in tests(root):
        if not in_subset(a):
            stats["outside the subset"] += 1
            continue
        path = os.path.join(a["_base"], a["URI"])
        with open(path, "rb") as fh:
            data = fh.read()
        prof = X.Profile(namespaces=a.get("NAMESPACE", "yes") != "no")
        try:
            doc = X.read(data, prof)
            verdict, err = "accepted", None
        except X.XmlError as exc:
            verdict, err = exc.kind, exc
        except Exception as exc:  # noqa: BLE001 - L1: anything else is a defect of the reader
            problems.append(f"{a['ID']}: {type(exc).__name__} escaped: {exc}")
            continue
        t = a["TYPE"]
        stats["run"] += 1
        appendix_b = a.get("SECTIONS") == "B."
        if appendix_b:
            stats[f"Appendix B (Fourth Edition classes), {verdict}"] += 1
            continue
        stats[f"{t}: {verdict}"] += 1
        if t == "not-wf":
            if verdict == "accepted":
                problems.append(f"{a['ID']}: a not-well-formed document accepted ({path})")
            elif verdict in ("not-wf", "ns"):
                stats["refused"] += 1
        if t in ("valid", "invalid") and verdict in ("not-wf", "ns", "limit"):
            problems.append(f"{a['ID']}: a {t} document refused: {err}")
        if verdict == "profile" and err.code not in X.PROFILE_CODES:
            problems.append(f"{a['ID']}: refused outside the profile for no declared reason: {err}")
        if verdict == "profile":
            stats[f"outside the profile ({err.code})"] += 1
        if verdict == "accepted" and "OUTPUT" in a:
            out = os.path.join(a["_base"], a["OUTPUT"])
            fixed = os.path.join(updates, os.path.basename(out))
            if a["_base"].endswith("xmltest") and os.path.isfile(fixed):
                out = fixed
            with open(out, "rb") as fh:
                want = fh.read()
            if X.canonical(doc).encode("utf-8") != want:
                problems.append(
                    f"{a['ID']}: the canonical form differs from {os.path.relpath(out, root)}"
                )
            else:
                stats["outputs"] += 1
    for k in sorted(stats):
        print(f"{stats[k]:6d}  {k}")
    for k, floor in FLOORS.items():
        if stats[k] < floor:
            problems.append(f"only {stats[k]} {k}: the floor is {floor}")
    for p in problems[:60]:
        print("FAIL:", p)
    print("PASS" if not problems else f"FAIL ({len(problems)})")
    return 0 if not problems else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fetch", metavar="DIR")
    g.add_argument("--run", metavar="DIR")
    a = ap.parse_args(argv)
    return fetch(a.fetch) if a.fetch else run(a.run)


if __name__ == "__main__":
    sys.exit(main())
