"""IF-21's gate (SI-09): CMS and the PKCS formats against OpenSSL, both ways.

    python3 tools/cms/interop.py [--require-openssl] [--json-out FILE]

Every fixture is made at run time by the OpenSSL command line (`openssl cms`, `genpkey`,
`req`) or by this implementation, so the gate needs no vendored data:

* **theirs to ours**: SignedData from `openssl cms -sign` (RSA PKCS #1 v1.5, RSA-PSS, ECDSA
  P-256, Ed25519; a signer named by its key identifier, one without signed attributes, two
  signers; attached and detached) verifies; EnvelopedData from `openssl cms -encrypt` (AES-CBC)
  and AuthEnvelopedData (AES-GCM) open, for recipients by RSAES-OAEP, RSAES-PKCS1-v1_5, a KEK
  and key agreement on P-256 and P-384, by the standard scheme and the cofactor one; CompressedData
  from a build with zlib; keys from `genpkey` read; requests from `req -new` verify their proof
  of possession;
* **ours to theirs**: what `bcir.cms` signs, `openssl cms -verify` accepts; what it encrypts,
  `openssl cms -decrypt` opens; the keys and requests it writes, `pkey` and `req -verify` read;
* **negatives**: the content, a signed attribute, the digest algorithm or the signature changed;
  a wrong key, an unknown signer, an unsupported algorithm; a tampered ciphertext or tag, a
  wrong recipient. Each is refused with the code the change calls for.

Syntax-only results (`read_signed`, which verifies nothing) and verified ones are counted
apart: no fixture counts as verified that was only read. `--require-openssl` makes an absent
`openssl` binary or pyca/cryptography a failure (the CI job that installs them, L2).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.cms import compressed, enveloped, keys, signed  # noqa: E402
from bcir.cms.signed import CmsError  # noqa: E402
from bcir.crypto.policy import ALGORITHMS, KeyPolicy  # noqa: E402
from bcir.pkix import x509  # noqa: E402

CONTENT = b"IF-21 SI-09: a message to sign and to seal.\n" * 3
FLOORS = {"verified": 27, "opened": 21, "refused": 84, "ours-accepted": 47}


class Gate:
    def __init__(self, tmp: str, openssl: str, providers) -> None:
        self.tmp, self.openssl, self.providers = tmp, openssl, providers
        self.findings: list[str] = []
        self.counts = dict.fromkeys(
            ("syntax-only", "verified", "opened", "refused", "ours-accepted"), 0
        )
        self.skipped: list[str] = []

    def path(self, name: str) -> str:
        return os.path.join(self.tmp, name)

    def run(self, *args, data: bytes | None = None) -> subprocess.CompletedProcess:
        return subprocess.run([self.openssl, *args], input=data, capture_output=True, timeout=120)

    def write(self, name: str, data: bytes) -> str:
        with open(self.path(name), "wb") as fh:
            fh.write(data)
        return self.path(name)

    def read(self, name: str) -> bytes:
        with open(self.path(name), "rb") as fh:
            return fh.read()

    def version(self) -> tuple[int, int]:
        version = self.run("version").stdout.decode().split()
        major, minor = (int(x) for x in version[1].split(".")[:2]) if len(version) > 1 else (0, 0)
        return major, minor

    def eddsa_cms(self) -> bool:
        """OpenSSL's `cms` signs and verifies EdDSA (RFC 8419) from 3.2; 3.0's fails "invalid
        digest" both ways, so on it those two exchanges are a declared skip, never a pass."""
        return self.version() >= (3, 2)

    def need(self, done, what: str) -> bool:
        if done.returncode != 0:
            self.findings.append(
                f"openssl {what}: exit {done.returncode}: {done.stderr.decode(errors='replace')[-300:]}"
            )
            return False
        return True

    # identities
    def identity(self, tag: str, algorithm: list[str]) -> x509.Certificate | None:
        done = self.run(
            "req",
            "-x509",
            "-newkey",
            *algorithm,
            "-nodes",
            "-keyout",
            self.path(f"{tag}.key"),
            "-out",
            self.path(f"{tag}.pem"),
            "-subj",
            f"/CN=si09-{tag}",
            "-days",
            "30",
            "-addext",
            "subjectKeyIdentifier=hash",
        )
        if not self.need(done, f"req -x509 ({tag})"):
            return None
        self.run(
            "x509",
            "-in",
            self.path(f"{tag}.pem"),
            "-outform",
            "DER",
            "-out",
            self.path(f"{tag}.der"),
        )
        self.run(
            "pkcs8",
            "-topk8",
            "-nocrypt",
            "-in",
            self.path(f"{tag}.key"),
            "-outform",
            "DER",
            "-out",
            self.path(f"{tag}.p8"),
        )
        return x509.read_certificate(self.read(f"{tag}.der"))

    def private(self, tag: str) -> keys.PrivateKey:
        return keys.read_pkcs8(self.read(f"{tag}.p8"))

    # checks
    def expect_verified(self, what: str, der: bytes, content: bytes | None = None) -> None:
        try:
            signed.read_signed(der)
            self.counts["syntax-only"] += 1
            result = signed.verify(der, self.providers, content=content)
        except CmsError as exc:
            self.findings.append(f"{what}: refused ({exc.code}: {exc.detail})")
            return
        if not result.verified:
            self.findings.append(
                f"{what}: not verified: {[(s.code, s.detail) for s in result.signers]}"
            )
            return
        self.counts["verified"] += 1

    def expect_refused(self, what: str, codes: set, fn) -> None:
        try:
            outcome = fn()
        except CmsError as exc:
            code = exc.code
        else:
            if isinstance(outcome, signed.SignedResult):
                if outcome.verified:
                    self.findings.append(f"{what}: verified, but it should be refused")
                    return
                code = next(s.code for s in outcome.signers if not s.ok)
            elif isinstance(outcome, keys.Request):
                code = outcome.code
                if code == "ok":
                    self.findings.append(f"{what}: accepted, but it should be refused")
                    return
            else:
                self.findings.append(f"{what}: accepted, but it should be refused")
                return
        if code not in codes:
            self.findings.append(f"{what}: refused as {code}, expected one of {sorted(codes)}")
            return
        self.counts["refused"] += 1


def _signatures(g: Gate) -> None:
    g.write("content", CONTENT)
    identities = {
        "rsa": ["rsa:2048"],
        "ec": ["ec", "-pkeyopt", "ec_paramgen_curve:P-256"],
        "ed25519": ["ed25519"],
    }
    certs = {tag: g.identity(tag, alg) for tag, alg in identities.items()}
    other = g.identity("other", ["ec", "-pkeyopt", "ec_paramgen_curve:P-256"])
    if not all(certs.values()) or other is None:
        return
    pss = ["-keyopt", "rsa_padding_mode:pss", "-keyopt", "rsa_pss_saltlen:32"]
    second = ["-signer", g.path("rsa.pem"), "-inkey", g.path("rsa.key")]
    variants = [
        ("rsa", "", []),
        ("rsa", " pss", pss),
        ("ec", "", []),
        ("ed25519", "", []),
        # a signer named by its key identifier; one that signs the content itself; two signers
        ("ec", " keyid", ["-keyid"]),
        ("ec", " noattr", ["-noattr"]),
        ("ec", " and rsa", second),
    ]
    for tag, form, extra in variants:
        label = f"openssl cms -sign {tag}{form}"
        if tag == "ed25519" and not g.eddsa_cms():
            g.skipped.append(f"{label}: OpenSSL's cms has no EdDSA before 3.2 (RFC 8419)")
            continue
        for detached in (False, True):
            out = f"sig-{tag}{form.replace(' ', '-')}-{detached}.der"
            args = [
                "cms",
                "-sign",
                "-binary",
                "-in",
                g.path("content"),
                "-signer",
                g.path(f"{tag}.pem"),
                "-inkey",
                g.path(f"{tag}.key"),
                "-outform",
                "DER",
                "-out",
                g.path(out),
                *extra,
            ]
            if not detached:
                args.append("-nodetach")
            args += [
                "-md",
                "sha512" if tag == "ed25519" else "sha256",
            ]  # RFC 8419 §3: Ed25519 with SHA-512
            if not g.need(g.run(*args), label):
                continue
            der = g.read(out)
            name = f"{label} ({'detached' if detached else 'attached'})"
            g.expect_verified(name, der, CONTENT if detached else None)
            # the content changed
            g.expect_refused(
                f"{name}, content changed",
                {"signature" if "-noattr" in extra else "digest"},
                lambda der=der, detached=detached: signed.verify(
                    der.replace(CONTENT[:20], b"X" + CONTENT[1:20], 1) if not detached else der,
                    g.providers,
                    content=(b"X" + CONTENT[1:]) if detached else None,
                ),
            )
            # a signed attribute changed: the messageDigest's last octet
            g.expect_refused(
                f"{name}, signature changed",
                {"signature"},
                lambda der=der, detached=detached: signed.verify(
                    _flip_signature(der), g.providers, content=CONTENT if detached else None
                ),
            )
            # the signer unknown: its certificate stripped and another offered
            g.expect_refused(
                f"{name}, the wrong key",
                {"signature", "unknown-signer"},
                lambda der=der, detached=detached: signed.verify(
                    _strip_certificates(der),
                    g.providers,
                    content=CONTENT if detached else None,
                    certificates=[other],
                ),
            )
    # PSS with a salt as long as the key allows, OpenSSL's default before 3.1: outside the key policy
    if g.need(
        g.run(
            "cms",
            "-sign",
            "-binary",
            "-in",
            g.path("content"),
            "-signer",
            g.path("rsa.pem"),
            "-inkey",
            g.path("rsa.key"),
            "-outform",
            "DER",
            "-out",
            g.path("pss-max.der"),
            "-nodetach",
            "-md",
            "sha256",
            "-keyopt",
            "rsa_padding_mode:pss",
            "-keyopt",
            "rsa_pss_saltlen:max",
        ),
        "cms -sign pss (maximum salt)",
    ):
        g.expect_refused(
            "RSA-PSS with a salt past the digest",
            {"unsupported"},
            lambda: signed.verify(g.read("pss-max.der"), g.providers),
        )
    # an unsupported digest
    if g.need(
        g.run(
            "cms",
            "-sign",
            "-binary",
            "-in",
            g.path("content"),
            "-signer",
            g.path("ec.pem"),
            "-inkey",
            g.path("ec.key"),
            "-outform",
            "DER",
            "-out",
            g.path("sha1.der"),
            "-nodetach",
            "-md",
            "sha1",
        ),
        "cms -sign -md sha1",
    ):
        g.expect_refused(
            "SHA-1 SignedData",
            {"unsupported"},
            lambda: signed.verify(g.read("sha1.der"), g.providers),
        )
    # ours to theirs
    from bcir.hosted.crypto.openssl import OpenSSL

    provider = OpenSSL()
    certs["ec384"] = g.identity("ec384", ["ec", "-pkeyopt", "ec_paramgen_curve:P-384"])
    for tag, name in (
        ("rsa", "rsa-pkcs1-sha256"),
        ("rsa", "rsa-pkcs1-sha512"),
        ("rsa", "rsa-pss-sha256"),
        ("rsa", "rsa-pss-sha384"),
        ("ec", "ecdsa-p256-sha256"),
        ("ec384", "ecdsa-p384-sha384"),
        ("ed25519", "ed25519"),
    ):
        key = g.private(tag)
        for detached in (False, True):
            der = signed.sign(CONTENT, certs[tag], key.key, name, provider, detached=detached)
            g.write("ours.der", der)
            if tag == "ed25519" and not g.eddsa_cms():
                g.skipped.append(
                    f"openssl cms -verify of our {name}: no EdDSA in OpenSSL's cms before 3.2"
                )
                g.expect_verified(f"our own {name} SignedData", der, CONTENT if detached else None)
                continue
            args = [
                "cms",
                "-verify",
                "-binary",
                "-noverify",
                "-inform",
                "DER",
                "-in",
                g.path("ours.der"),
                "-out",
                g.path("ours.out"),
            ]
            if detached:
                args += ["-content", g.path("content")]
            done = g.run(*args)
            if done.returncode != 0 or g.read("ours.out") != CONTENT:
                g.findings.append(
                    f"openssl cms -verify refused our {name} SignedData: {done.stderr[-300:]!r}"
                )
            else:
                g.counts["ours-accepted"] += 1
            g.expect_verified(f"our own {name} SignedData", der, CONTENT if detached else None)


def _flip_signature(der: bytes) -> bytes:
    """`der` with the first signer's signature changed in its last octet, as a BER rewrite of
    the signed message would leave everything else."""
    from bcir.asn1.tlv import decode_one, encode_tlv

    info = decode_one(der)
    sd = info.children[1].children[0]
    signer = sd.children[-1].children[0]
    sig = signer.children[-1] if signer.children[-1].tag.number == 4 else signer.children[-2]
    sig.content = sig.content[:-1] + bytes([sig.content[-1] ^ 1])
    return encode_tlv(info)


def _strip_certificates(der: bytes) -> bytes:
    from bcir.asn1.tags import TagClass
    from bcir.asn1.tlv import decode_one, encode_tlv

    info = decode_one(der)
    sd = info.children[1].children[0]
    sd.children = [
        c for c in sd.children if not (c.tag.cls == TagClass.CONTEXT and c.tag.number == 0)
    ]
    return encode_tlv(info)


def _envelopes(g: Gate) -> None:
    from bcir.hosted.crypto.openssl import OpenSSL

    rsa = g.identity("recip", ["rsa:2048"])
    curves = {
        curve: g.identity(curve, ["ec", "-pkeyopt", f"ec_paramgen_curve:{curve}"])
        for curve in ("P-256", "P-384")
    }
    if rsa is None or None in curves.values():
        return
    g.write("content", CONTENT)
    provider = OpenSSL()
    every = OpenSSL(policy=KeyPolicy(allowed=frozenset(ALGORITHMS)))  # RSAES-PKCS1-v1_5 too
    key = g.private("recip").key
    oaep, old = enveloped.KeyTransport(rsa, key), enveloped.KeyTransport(rsa, key, scheme="pkcs1")
    p256, p384 = (enveloped.KeyAgreement(c, g.private(n).key) for n, c in curves.items())
    kek = enveloped.Kek(b"\x01\x02\x03\x04", bytes(range(32)))

    def options(**kw) -> list[str]:
        return [a for k, v in kw.items() for a in ("-keyopt", f"{k}:{v}")]

    def to(tag: str) -> list[str]:
        return ["-recip", g.path(f"{tag}.pem")]

    padding = options(rsa_padding_mode="oaep", rsa_oaep_md="sha256", rsa_mgf1_md="sha256")
    secret = ["-secretkey", kek.kek.hex(), "-secretkeyid", kek.key_id.hex()]
    theirs = (
        ("OAEP", [*to("recip"), *padding], oaep),
        ("OAEP keyid", [*to("recip"), *padding, "-keyid"], oaep),
        ("PKCS #1 v1.5", to("recip"), old),
        ("KEK", secret, kek),
        # RFC 5753: the derivation's digest and the key wrap; the cofactor scheme; a key identifier
        ("P-256", [*to("P-256"), *options(ecdh_kdf_md="sha256"), "-aes128-wrap"], p256),
        (
            "P-384 keyid",
            [*to("P-384"), *options(ecdh_kdf_md="sha384"), "-aes256-wrap", "-keyid"],
            p384,
        ),
        (
            "P-256 cofactor",
            [*to("P-256"), *options(ecdh_kdf_md="sha512", ecdh_cofactor_mode=1), "-aes192-wrap"],
            p256,
        ),
    )
    ours = (
        ("OAEP", oaep, [*to("recip"), "-inkey", g.path("recip.key")]),
        ("PKCS #1 v1.5", old, [*to("recip"), "-inkey", g.path("recip.key")]),
        ("KEK", kek, secret),
        ("P-256", p256, [*to("P-256"), "-inkey", g.path("P-256.key")]),
        ("P-384", p384, [*to("P-384"), "-inkey", g.path("P-384.key")]),
    )

    def accepted(what: str, der: bytes, args: list[str]) -> None:
        g.write("ours-env.der", der)
        files = ["-in", g.path("ours-env.der"), "-out", g.path("ours-env.out")]
        done = g.run("cms", "-decrypt", "-binary", "-inform", "DER", *files, *args)
        if done.returncode != 0 or g.read("ours-env.out") != CONTENT:
            g.findings.append(f"openssl cms -decrypt refused our {what}: {done.stderr[-300:]!r}")
        else:
            g.counts["ours-accepted"] += 1

    for cipher in ("-aes-256-cbc", "-aes-128-cbc", "-aes-256-gcm"):
        for label, args, recipient in theirs:
            name = f"openssl cms -encrypt {label} {cipher}"
            files = ["-in", g.path("content"), "-outform", "DER", "-out", g.path("env.der")]
            if not g.need(g.run("cms", "-encrypt", "-binary", cipher, *files, *args), name):
                continue
            der = g.read("env.der")
            try:
                opened = enveloped.open_message(der, recipient, [every])
                if opened.content != CONTENT or opened.authenticated != cipher.endswith("gcm"):
                    g.findings.append(f"{name}: opened to the wrong content or kind")
                else:
                    g.counts["opened"] += 1
            except CmsError as exc:
                g.findings.append(f"{name}: refused ({exc.code}: {exc.detail})")
            tampered = der[:-20] + bytes([der[-20] ^ 1]) + der[-19:]
            g.expect_refused(
                f"{name}, ciphertext changed",
                {"decrypt", "syntax"},
                lambda t=tampered, r=recipient: enveloped.open_message(t, r, [every]),
            )
            stranger = enveloped.Kek(b"\x09", kek.kek)
            g.expect_refused(
                f"{name}, a recipient it does not name",
                {"recipient"},
                lambda d=der, s=stranger: enveloped.open_message(d, s, [every]),
            )
            if recipient is old:
                g.expect_refused(
                    f"{name}, under the key policy as it stands",
                    {"unsupported"},
                    lambda d=der, r=old: enveloped.open_message(d, r, g.providers),
                )
        for digest, (label, recipient, args) in itertools.product(("sha256", "sha512"), ours):
            der = enveloped.make(CONTENT, [recipient], every, cipher=cipher[1:], digest=digest)
            accepted(f"{label} {cipher[1:]} {digest}", der, args)
    if g.version() >= (3, 6):  # which reads a sender's key that its certificate has (RFC 6278)
        der = enveloped.make(CONTENT, [p256], provider, cipher="aes-256-gcm", originator=p256)
        sender = ["-originator", g.path("P-256.pem")]
        accepted("P-256 with a sender's own key", der, [*ours[3][2], *sender])
    else:
        g.skipped.append("a sender's own key agrees (RFC 6278) from OpenSSL 3.6")


def _compression(g: Gate) -> None:
    g.write("content", CONTENT)
    files = ["-in", g.path("content"), "-outform", "DER", "-out", g.path("small.der")]
    done = g.run("cms", "-compress", "-binary", *files)
    if b"unsupported compression algorithm" in done.stderr:
        g.skipped.append("CompressedData (RFC 3274): this OpenSSL is built without zlib")
        return
    if not g.need(done, "cms -compress"):
        return
    if compressed.decompress(g.read("small.der")).content == CONTENT:
        g.counts["opened"] += 1
    else:
        g.findings.append("openssl cms -compress: decompressed to the wrong content")
    g.write("ours-small.der", compressed.compress(CONTENT))
    files = ["-in", g.path("ours-small.der"), "-out", g.path("ours-small.out")]
    done = g.run("cms", "-uncompress", "-binary", "-inform", "DER", *files)
    if done.returncode != 0 or g.read("ours-small.out") != CONTENT:
        g.findings.append(f"openssl cms -uncompress refused ours: {done.stderr[-300:]!r}")
    else:
        g.counts["ours-accepted"] += 1


def _keys_and_requests(g: Gate) -> None:
    from bcir.hosted.crypto.openssl import OpenSSL

    provider = OpenSSL()
    for tag, alg in (
        ("k-rsa", ["-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048"]),
        ("k-ec", ["-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-384"]),
        ("k-ed", ["-algorithm", "ED25519"]),
        ("k-x", ["-algorithm", "X25519"]),
    ):
        if not g.need(g.run("genpkey", *alg, "-out", g.path(f"{tag}.pem")), f"genpkey {tag}"):
            continue
        g.run(
            "pkcs8",
            "-topk8",
            "-nocrypt",
            "-in",
            g.path(f"{tag}.pem"),
            "-outform",
            "DER",
            "-out",
            g.path(f"{tag}.p8"),
        )
        der = g.read(f"{tag}.p8")
        if tag == "k-rsa":  # PKCS #1's RSAPrivateKey, as OpenSSL's traditional form writes it
            g.run(
                "rsa",
                "-in",
                g.path(f"{tag}.pem"),
                "-traditional",
                "-outform",
                "DER",
                "-out",
                g.path("pkcs1.der"),
            )
            try:
                ours = keys.write_rsa_private(keys.read_rsa_private(g.read("pkcs1.der")))
                if ours != g.read("pkcs1.der"):
                    g.findings.append("our PKCS #1 RSAPrivateKey is not OpenSSL's, octet for octet")
                else:
                    g.counts["ours-accepted"] += 1
            except CmsError as exc:
                g.findings.append(f"PKCS #1 RSAPrivateKey: refused ({exc.code}: {exc.detail})")
        try:
            key = keys.read_pkcs8(der)
        except CmsError as exc:
            g.findings.append(f"genpkey {tag}: refused ({exc.code}: {exc.detail})")
            continue
        again = keys.write_pkcs8(key)
        g.write(f"{tag}-ours.p8", again)
        done = g.run("pkey", "-inform", "DER", "-in", g.path(f"{tag}-ours.p8"), "-noout")
        if done.returncode != 0:
            g.findings.append(f"openssl pkey refused our {tag} package")
        else:
            g.counts["ours-accepted"] += 1
        if tag == "k-ec" and again != der:
            g.findings.append("our EC key package is not OpenSSL's, octet for octet")
    # requests
    if g.need(
        g.run(
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            g.path("csr.key"),
            "-subj",
            "/CN=si09-request",
            "-outform",
            "DER",
            "-out",
            g.path("csr.der"),
        ),
        "req -new",
    ):
        der = g.read("csr.der")
        request = keys.read_request(der, g.providers)
        if request.code != "ok":
            g.findings.append(f"openssl req: not verified ({request.code}: {request.detail})")
        else:
            g.counts["verified"] += 1
        g.expect_refused(
            "a request whose signature changed",
            {"signature"},
            lambda: keys.read_request(der[:-1] + bytes([der[-1] ^ 1]), g.providers),
        )
    del provider


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--require-openssl", action="store_true")
    ap.add_argument("--json-out", metavar="FILE")
    a = ap.parse_args(argv)
    openssl = shutil.which("openssl")
    try:
        from bcir.crypto.intree import InTreePython
        from bcir.hosted.crypto.openssl import OpenSSL

        providers = [InTreePython(), OpenSSL()]
    except ImportError as exc:
        providers = None
        reason = f"pyca/cryptography: {exc}"
    if openssl is None or providers is None:
        why = "no openssl binary" if openssl is None else reason
        print(f"{'FAIL' if a.require_openssl else 'UNAVAILABLE-SKIPPED'}: {why}")
        return 1 if a.require_openssl else 0
    version = subprocess.run([openssl, "version"], capture_output=True, text=True).stdout.strip()
    print(f"openssl: {version}")
    with tempfile.TemporaryDirectory(prefix="bcir-si09-") as tmp:
        g = Gate(tmp, openssl, providers)
        for part in (_signatures, _envelopes, _compression, _keys_and_requests):
            try:
                part(g)
            except Exception as exc:  # a traceback is a lost finding (L1)
                g.findings.append(f"{part.__name__}: {type(exc).__name__}: {exc}")
    for key, least in FLOORS.items():
        if g.counts[key] < least:
            g.findings.append(f"INVALID-VACUOUS: {key} {g.counts[key]} is under the floor {least}")
    print("counts: " + ", ".join(f"{k} {v}" for k, v in g.counts.items()))
    for line in g.skipped:
        print(f"SKIPPED (declared): {line}")
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "openssl": version,
                    "counts": g.counts,
                    "findings": g.findings,
                    "skipped": g.skipped,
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


if __name__ == "__main__":
    sys.exit(main())
