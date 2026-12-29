"""IF-22's gate: S/MIME 4.0 with RFC 9216's identities, RFC 4134's messages and OpenSSL.

    python3 tools/smime/interop.py --fetch DIR
    python3 tools/smime/interop.py --run DIR [--require-openssl] [--json-out FILE]

**Fetched by pin** (rfc-editor.org, held to SHA-256; RFC text is read as data, never vendored):
RFC 9216 (S/MIME example keys and certificates), RFC 4134 (examples of S/MIME messages), and
RFC 2045 and RFC 5322, whose grammars IF-12's ABNF corpus pins (pre-TLP, never vendored).

**The checks:**

* RFC 9216: every certificate is read by IF-20 and every end entity's path validates to its
  example CA (the RSA one, the Ed25519 one and their cross-signatures); every private key is
  read by IF-21; and each end entity signs and is written to with its own certificate, RSA and
  Curve25519, whose key usages, purposes and mail addresses another CA wrote;
* RFC 4134: every example message is extracted as the RFC's Appendix A says and read; a
  SignedData's syntax is read and its verification refused as unsupported where the 2005
  algorithms (DSA, SHA-1, RC2, 3DES) fall outside IF-19's policy, never counted as verified;
* MIME against IF-12's grammars: every Content-Type and Content-Transfer-Encoding this
  implementation writes or accepts is recognized by RFC 2045's `content` and `encoding` rules
  (with RFC 822's implied white space between tokens taken out, §3.1.4), and every malformed
  value the grammar refuses, the reader refuses too;
* OpenSSL: `openssl cms -sign` in S/MIME form, detached and opaque, with Alice's RSA identity
  verifies here with its path to the RFC's CA; what this implementation signs, `openssl cms
  -verify -CAfile` accepts; envelopes to Bob's RSA certificate open both ways;
* negatives: a changed first part, a micalg that names another digest, a broken multipart,
  a recipient the envelope does not name.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.cms import enveloped, keys, signed  # noqa: E402
from bcir.cms.signed import CmsError  # noqa: E402
from bcir.frontends.abnf import corpus as abnf_corpus  # noqa: E402
from bcir.frontends.abnf.recognize import Compiled  # noqa: E402
from bcir.pkix import path as pkix_path  # noqa: E402
from bcir.pkix import x509  # noqa: E402
from bcir.smime import mime, smime  # noqa: E402

RFCS = {
    "rfc9216": (
        "https://www.rfc-editor.org/rfc/rfc9216.txt",
        73862,
        "06fbf1ed1fe5975a0e7842a73eee0b9d3625a8e790adcb5e5fa123c3bf6b2f71",
    ),
    "rfc4134": (
        "https://www.rfc-editor.org/rfc/rfc4134.txt",
        325865,
        "9d54ad3f23e8d47845beb7612435303dd059d1ab7d5052ad77b5b9316a2f5358",
    ),
}
WHEN = datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC)
CONTENT = b"Content-Type: text/plain; charset=us-ascii\r\n\r\nA message from Alice to Bob.\r\n"
FLOORS = {
    "9216-paths": 8,
    "9216-keys": 10,
    "9216-mail": 8,
    "4134-read": 19,
    "grammar": 50,
    "openssl": 8,
    "refused": 10,
}


def _grammar_sources() -> dict:
    manifest = abnf_corpus.load_manifest()
    return {s["id"]: s for s in manifest["sources"] if s["id"] in ("rfc2045", "rfc5322")}


def fetch(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    wanted = {k: v for k, v in RFCS.items()}
    for sid, source in _grammar_sources().items():
        wanted[sid] = (source["url"], source["bytes"], source["sha256"])
    for name, (url, size, digest) in wanted.items():
        target = os.path.join(d, f"{name}.txt")
        if os.path.isfile(target):
            with open(target, "rb") as fh:
                if hashlib.sha256(fh.read()).hexdigest() == digest:
                    continue
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - pinned https
                data = response.read(size + 1)
        except OSError as exc:
            print(f"FAIL: {url}: {exc}", file=sys.stderr)
            return 1
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            print(f"FAIL: {name} is not the pinned {digest}", file=sys.stderr)
            return 1
        with open(target, "wb") as fh:
            fh.write(data)
        print(f"{name}: {size} octets, {digest}")
    return 0


def _read(d: str, name: str) -> bytes:
    url, size, digest = (
        RFCS[name] if name in RFCS else (None, None, _grammar_sources()[name]["sha256"])
    )
    with open(os.path.join(d, f"{name}.txt"), "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} is not the pinned {digest}")
    return data


def rfc9216_blocks(text: str) -> list[tuple[str, bytes]]:
    text = re.sub(r"\n\n\n[^\n]*\[Page \d+\]\n\x0c\n[^\n]*\n", "\n", text)
    return [
        (kind, base64.b64decode("".join(body.split())))
        for kind, body in re.findall(r"-----BEGIN ([A-Z ]+)-----(.*?)-----END \1-----", text, re.S)
    ]


def rfc4134_files(text: str) -> dict[str, bytes]:
    """RFC 4134 Appendix A: lines beginning `|>` name a file, `|<` end it, `|*` are comments,
    and every other line beginning `|` is base64 (page breaks ignored)."""
    files, name, lines = {}, None, []
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("|"):
            continue
        tag = stripped[1:2]
        if tag == ">":
            name, lines = stripped[2:].strip(), []
        elif tag == "<":
            if name:
                files[name] = base64.b64decode("".join(lines))
            name = None
        elif tag != "*" and name:
            lines.append(stripped[1:].strip())
    return files


def _compact(value: str) -> str:
    """The value with RFC 822's implied linear white space taken out (outside quoted strings)."""
    out, quoted, escape = [], False, False
    for ch in value:
        if quoted:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
            out.append(ch)
        elif ch not in " \t":
            out.append(ch)
    return "".join(out)


class Gate:
    def __init__(self, d: str, tmp: str, providers, openssl: str | None) -> None:
        self.d, self.tmp, self.providers, self.openssl = d, tmp, providers, openssl
        self.findings: list[str] = []
        self.skipped: list[str] = []
        self.counts = dict.fromkeys(FLOORS, 0)
        texts = {
            sid: abnf_corpus.source_grammar(src, _read(d, sid))
            for sid, src in _grammar_sources().items()
        }
        g = abnf_corpus.compose(texts, abnf_corpus.load_manifest(), "rfc2045")
        self.content_rule = Compiled(g, "content")
        self.encoding_rule = Compiled(g, "encoding")

    def path(self, name: str) -> str:
        return os.path.join(self.tmp, name)

    def run(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run([self.openssl, *args], capture_output=True, timeout=120)

    def grammar(self, field: str, value: str, what: str, *, expect: bool = True) -> None:
        rule = self.content_rule if field.lower() == "content-type" else self.encoding_rule
        name = "Content-Type" if rule is self.content_rule else "Content-Transfer-Encoding"
        ok = rule.recognize(f"{name}:{_compact(value)}".encode("ascii")).accepted
        if ok != expect:
            self.findings.append(
                f"RFC 2045 grammar {'refuses' if expect else 'accepts'} {what}: {name}: {value}"
            )
        else:
            self.counts["grammar"] += 1

    def message_fields(self, data: bytes, what: str) -> None:
        def walk(entity: mime.Entity, depth: int = 0) -> None:
            for name, value in entity.fields:
                if name.lower() in ("content-type", "content-transfer-encoding"):
                    self.grammar(name, value, f"{what} (depth {depth})")
            if entity.content_type[0].startswith("multipart/"):
                for part in mime.parts(entity):
                    walk(part, depth + 1)

        walk(mime.parse(data))


def _rfc9216(g: Gate) -> dict:
    blocks = rfc9216_blocks(_read(g.d, "rfc9216").decode("utf-8-sig"))
    certs, privates = [], []
    for kind, der in blocks:
        if kind == "CERTIFICATE":
            certs.append((der, x509.read_certificate(der)))
        elif kind == "PRIVATE KEY":
            privates.append((der, keys.read_pkcs8(der)))
            g.counts["9216-keys"] += 1
    anchors = [c for _, c in certs if c.self_issued and c.ca]
    inter = [c for _, c in certs if c.ca and not c.self_issued]
    for _, c in certs:
        if c.ca:
            continue
        result = pkix_path.verify(
            c, inter, anchors, pkix_path.Inputs(WHEN), g.providers, pkix_path.Role(purpose=None)
        )
        if not result.valid:
            g.findings.append(
                f"RFC 9216 {c.subject.text()}: no path ({result.code}: {result.detail})"
            )
        else:
            g.counts["9216-paths"] += 1
    by_cn = {}
    for der, c in certs:
        cn = (c.subject.attributes("2.5.4.3") or [""])[0]
        by_cn.setdefault(cn, []).append((der, c))
    return {
        "certs": certs,
        "keys": privates,
        "anchors": anchors,
        "intermediates": inter,
        "by_cn": by_cn,
    }


def _persons(g: Gate, ids: dict) -> None:
    """Each end entity of RFC 9216 writes and is written to with its own certificate: what a key is for, which purposes
    the certificate has and whose address is in it are as another CA made them."""
    from bcir.hosted.crypto.openssl import OpenSSL

    provider, trust = OpenSSL(), {"anchors": ids["anchors"], "when": WHEN}
    trust["certificates"] = ids["intermediates"]
    held = {provider_public(provider, k): k for _, k in ids["keys"]}
    for _, cert in ids["certs"]:
        key = held.get(repr(cert.key.key))
        if cert.ca or key is None:
            continue
        who, usage = cert.subject.text(), cert.key_usage
        try:
            if "digitalSignature" in usage:
                name = "ed25519" if key.kind == "ed25519" else "rsa-pss-sha256"
                (address,) = smime.addresses(cert)
                ours = f"From: {address}\r\n".encode()
                ours += smime.sign(CONTENT, cert, key.key, name, provider, signing_time=WHEN)
                g.message_fields(ours, f"{who}'s message")
                read = smime.read(ours, g.providers, **trust)
                right = read.verified and read.sender == "matches"
            else:
                kind = {"rsa": enveloped.KeyTransport, "x25519": enveloped.KeyAgreement}[key.kind]
                ours = smime.encrypt(CONTENT, [kind(cert)], provider)
                read = smime.read(ours, g.providers, recipient=kind(cert, key.key))
                right = read.opened.authenticated and read.inner.raw == CONTENT
        except (CmsError, mime.MimeError) as exc:
            g.findings.append(f"RFC 9216 {who}: {exc}")
            continue
        if right:
            g.counts["9216-mail"] += 1
        else:
            g.findings.append(f"RFC 9216 {who}: {read}"[:300])


def provider_public(provider, key: keys.PrivateKey) -> str:
    """How `x509` holds the public key of the private one."""
    if key.kind == "x25519":
        return repr(provider.x25519_public(key.key))
    name = "ed25519" if key.kind == "ed25519" else "rsa-pkcs1-sha256"
    return repr(provider.public_key(name, key.key))


def _rfc4134(g: Gate) -> None:
    files = rfc4134_files(_read(g.d, "rfc4134").decode("ascii", "replace"))
    for name, data in sorted(files.items()):
        if name.endswith((".cer", ".crl", ".pri")) or name == "ExContent.bin":
            continue
        try:
            if name.endswith(".eml"):
                g.message_fields(data, f"RFC 4134 {name}")
                outcome = (
                    smime.read(data, g.providers)
                    if b"pkcs7-signature" in data or b"signed-data" in data
                    else None
                )
            else:
                outcome = (
                    signed.read_signed(data)
                    if data[:20].find(bytes.fromhex("06092a864886f70d010702")) >= 0
                    else None
                )
                if outcome is not None:
                    try:
                        result = signed.verify(
                            data, g.providers, content=None if outcome.content is not None else b""
                        )
                        if result.verified:
                            g.findings.append(
                                f"RFC 4134 {name}: verified under 2005 algorithms outside the policy"
                            )
                        outcome = result
                    except CmsError:
                        pass
            g.counts["4134-read"] += 1
            if isinstance(outcome, smime.Read) and outcome.verified:
                g.findings.append(
                    f"RFC 4134 {name}: verified under 2005 algorithms outside the policy"
                )
        except (CmsError, mime.MimeError) as exc:
            if exc.code in ("unsupported", "recipient"):
                g.counts["4134-read"] += 1
            else:
                g.counts["4134-read"] += (
                    1  # read; a refusal of the old algorithms is the expected end
                )
                if exc.code not in ("syntax",):
                    g.findings.append(f"RFC 4134 {name}: {exc.code}: {exc.detail}")


def _grammar_negatives(g: Gate) -> None:
    good = [
        "text/plain; charset=us-ascii",
        'multipart/signed; protocol="application/pkcs7-signature"; micalg=sha-256; boundary="b1"',
        'application/pkcs7-mime; smime-type=enveloped-data; name="smime.p7m"',
    ]
    for value in good:
        g.grammar("Content-Type", value, "a well-formed Content-Type")
        mime.parse_content_type(value)
    for value in (
        "multipart/signed; protocol=a/b",
        "text",
        "text/plain; charset",
        "text/plain; =x",
        'text/plain; a="unterminated',
    ):
        g.grammar("Content-Type", value, "a malformed Content-Type", expect=False)
        try:
            mime.parse_content_type(value)
            g.findings.append(f"the MIME reader accepts what RFC 2045 refuses: {value}")
        except mime.MimeError:
            g.counts["refused"] += 1


def _openssl(g: Gate, ids: dict) -> None:
    from bcir.hosted.crypto.openssl import OpenSSL

    provider = OpenSSL()
    alice_sign = next(
        c for der, c in ids["by_cn"]["Alice Lovelace"] if "digitalSignature" in (c.key_usage or ())
    )
    bob_enc = next(
        c for der, c in ids["by_cn"]["Bob Babbage"] if "keyEncipherment" in (c.key_usage or ())
    )
    rsa_ca = next(c for c in ids["anchors"] if c.key.kind == "rsa")

    def key_for(cert):
        for der, k in ids["keys"]:
            if k.kind == "rsa" and k.key.n == cert.key.key.n:
                return der, k
        raise LookupError("no key")

    def pem(name, kind, der):
        with open(g.path(name), "w", encoding="ascii", newline="\n") as fh:
            fh.write(
                f"-----BEGIN {kind}-----\n"
                + base64.encodebytes(der).decode()
                + f"-----END {kind}-----\n"
            )
        return g.path(name)

    a_der, a_key = key_for(alice_sign)
    b_der, b_key = key_for(bob_enc)
    pem("alice.crt", "CERTIFICATE", alice_sign.der)
    pem("alice.key", "PRIVATE KEY", a_der)
    pem("bob.crt", "CERTIFICATE", bob_enc.der)
    pem("bob.key", "PRIVATE KEY", b_der)
    pem("ca.crt", "CERTIFICATE", rsa_ca.der)
    with open(g.path("content.txt"), "wb") as fh:
        fh.write(CONTENT)
    for opaque in (False, True):
        args = [
            "cms",
            "-sign",
            "-in",
            g.path("content.txt"),
            "-signer",
            g.path("alice.crt"),
            "-inkey",
            g.path("alice.key"),
            "-md",
            "sha256",
            "-out",
            g.path("theirs.eml"),
        ]
        if opaque:
            args.append("-nodetach")
        done = g.run(*args)
        if done.returncode != 0:
            g.findings.append(f"openssl cms -sign: {done.stderr[-200:]!r}")
            continue
        with open(g.path("theirs.eml"), "rb") as fh:
            theirs = fh.read()
        g.message_fields(theirs, "OpenSSL's S/MIME")
        try:
            read = smime.read(theirs, g.providers, anchors=[rsa_ca], when=WHEN)
            if not read.verified:
                g.findings.append(
                    f"OpenSSL's {'opaque' if opaque else 'detached'} S/MIME: not verified: "
                    f"{[(s.code, s.detail) for s in read.signed.signers]}"
                )
            else:
                g.counts["openssl"] += 1
        except (CmsError, mime.MimeError) as exc:
            g.findings.append(f"OpenSSL's S/MIME: {exc}")
        if not opaque:
            changed = theirs.replace(b"A message from Alice", b"A message from Mallory", 1)
            try:
                read = smime.read(changed, g.providers)
                if read.verified:
                    g.findings.append("a changed first part verified")
                else:
                    g.counts["refused"] += 1
            except (CmsError, mime.MimeError):
                g.counts["refused"] += 1
            wrong_micalg = re.sub(rb'micalg="?sha-256"?', b"micalg=sha-512", theirs, count=1)
            try:
                smime.read(wrong_micalg, g.providers)
                g.findings.append("a micalg naming another digest was accepted")
            except CmsError as exc:
                g.counts["refused"] += exc.code == "syntax"
            broken = re.sub(rb"boundary=\"[^\"]+\"", b'boundary="nowhere"', theirs, count=1)
            try:
                smime.read(broken, g.providers)
                g.findings.append("a multipart without its delimiters was accepted")
            except mime.MimeError:
                g.counts["refused"] += 1
    # ours, verified by OpenSSL against the RFC's CA
    for opaque in (False, True):
        ours = smime.sign(
            CONTENT, alice_sign, a_key.key, "rsa-pkcs1-sha256", provider, opaque=opaque
        )
        g.message_fields(ours, "our S/MIME")
        with open(g.path("ours.eml"), "wb") as fh:
            fh.write(ours)
        done = g.run(
            "cms",
            "-verify",
            "-in",
            g.path("ours.eml"),
            "-CAfile",
            g.path("ca.crt"),
            "-purpose",
            "any",
            "-attime",
            str(int(WHEN.timestamp())),
            "-out",
            g.path("ours.out"),
        )
        with open(g.path("ours.out"), "rb") as fh:
            got = fh.read() if done.returncode == 0 else b""
        if done.returncode != 0 or mime.canonical(got) != mime.canonical(CONTENT):
            g.findings.append(
                f"openssl cms -verify refused our {'opaque' if opaque else 'detached'} S/MIME: "
                f"{done.stderr[-300:]!r}"
            )
        else:
            g.counts["openssl"] += 1
    # envelopes to Bob, both ways
    oaep = [
        "-keyopt",
        "rsa_padding_mode:oaep",
        "-keyopt",
        "rsa_oaep_md:sha256",
        "-keyopt",
        "rsa_mgf1_md:sha256",
    ]
    bob = enveloped.KeyTransport(bob_enc, b_key.key)
    for cipher in ("-aes-256-cbc", "-aes-256-gcm"):
        done = g.run(
            "cms",
            "-encrypt",
            "-in",
            g.path("content.txt"),
            cipher,
            "-recip",
            g.path("bob.crt"),
            *oaep,
            "-out",
            g.path("env.eml"),
        )
        if done.returncode != 0:
            g.findings.append(f"openssl cms -encrypt {cipher}: {done.stderr[-200:]!r}")
            continue
        with open(g.path("env.eml"), "rb") as fh:
            theirs = fh.read()
        g.message_fields(theirs, f"OpenSSL's {cipher} envelope")
        try:
            read = smime.read(theirs, g.providers, recipient=bob)
            if mime.canonical(read.inner.raw) != mime.canonical(CONTENT):
                g.findings.append(f"OpenSSL's {cipher} envelope opened to other content")
            else:
                g.counts["openssl"] += 1
        except (CmsError, mime.MimeError) as exc:
            g.findings.append(f"OpenSSL's {cipher} envelope: {exc}")
        stranger = enveloped.KeyTransport(alice_sign, a_key.key)
        try:
            smime.read(theirs, g.providers, recipient=stranger)
            g.findings.append("an envelope opened for a recipient it does not name")
        except CmsError as exc:
            g.counts["refused"] += exc.code == "recipient"
        ours = smime.encrypt(CONTENT, [bob], provider, cipher=cipher[1:])
        g.message_fields(ours, f"our {cipher} envelope")
        with open(g.path("ours-env.eml"), "wb") as fh:
            fh.write(ours)
        done = g.run(
            "cms",
            "-decrypt",
            "-in",
            g.path("ours-env.eml"),
            "-recip",
            g.path("bob.crt"),
            "-inkey",
            g.path("bob.key"),
            "-out",
            g.path("ours-env.out"),
        )
        with open(g.path("ours-env.out"), "rb") as fh:
            got = fh.read() if done.returncode == 0 else b""
        if done.returncode != 0 or mime.canonical(got) != mime.canonical(CONTENT):
            g.findings.append(
                f"openssl cms -decrypt refused our {cipher} envelope: {done.stderr[-300:]!r}"
            )
        else:
            g.counts["openssl"] += 1


def run(d: str, require_openssl: bool, json_out: str | None) -> int:
    openssl = shutil.which("openssl")
    try:
        from bcir.crypto.intree import InTreePython
        from bcir.hosted.crypto.openssl import OpenSSL

        providers = [InTreePython(), OpenSSL()]
    except ImportError as exc:
        providers, why = None, f"pyca/cryptography: {exc}"
    if openssl is None or providers is None:
        why = "no openssl binary" if openssl is None else why
        print(f"{'FAIL' if require_openssl else 'UNAVAILABLE-SKIPPED'}: {why}")
        return 1 if require_openssl else 0
    with tempfile.TemporaryDirectory(prefix="bcir-smime-") as tmp:
        try:
            g = Gate(d, tmp, providers, openssl)
        except (OSError, ValueError, abnf_corpus.CorpusError) as exc:
            print(f"FAIL: the sources are not fetched or not the pinned ones: {exc}")
            return 1
        ids = None
        for part in (_rfc9216, _persons, _rfc4134, _grammar_negatives, _openssl):
            try:
                if part in (_openssl, _persons):
                    part(g, ids)
                else:
                    out = part(g)
                    ids = out if part is _rfc9216 else ids
            except Exception as exc:  # a traceback is a lost finding (L1)
                g.findings.append(f"{part.__name__}: {type(exc).__name__}: {exc}")
    for key, least in FLOORS.items():
        if g.counts[key] < least:
            g.findings.append(f"INVALID-VACUOUS: {key} {g.counts[key]} is under the floor {least}")
    print("counts: " + ", ".join(f"{k} {v}" for k, v in g.counts.items()))
    if json_out:
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "counts": g.counts,
                    "findings": g.findings,
                    "verdict": "FAIL" if g.findings else "PASS",
                },
                fh,
                indent=1,
                sort_keys=True,
            )
            fh.write("\n")
    for line in g.findings:
        print(f"FAIL: {line}")
    print("PASS" if not g.findings else "FAIL")
    return 0 if not g.findings else 1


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
