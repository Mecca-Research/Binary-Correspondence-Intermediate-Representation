"""IF-20: X.509 read DER-strictly by the compiled backend, and RFC 5280's path validation.

Each test states the property it holds. The certificates here are built in the test from the
compiled RFC 5912 types and signed with the oracle's Ed25519 (`bcir.abi.ed25519`), so the tests
need no package and no compiler. x509-limbo and NIST PKITS run whole in
`tools/pkix/conformance.py` (the CI job `pkix-conformance`).
"""

from __future__ import annotations

import base64
import collections
import dataclasses
import datetime
import glob
import hashlib
import ipaddress
import os
import random
import re

from bcir.abi import ed25519
from bcir.asn1.codec import Oid
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.values import BitString
from bcir.crypto.intree import InTreePython
from bcir.pkix import modules, path, pem, suites, x509
from bcir.pkix.x509 import PkixError

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EXPLICIT, IMPLICIT = x509.EXPLICIT, x509.IMPLICIT
ED25519 = Oid((1, 3, 101, 112))
X25519 = Oid((1, 3, 101, 110))
NOW = datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC)
PROVIDERS = [InTreePython()]


def _oid(text: str) -> Oid:
    return Oid(int(a) for a in text.split("."))


def _tlv(module: str, type_name: str, value) -> bytes:
    return encode_tlv(modules.type_(module, type_name).encode(value))


def _utf8(text: str) -> bytes:
    """A UTF8String of fewer than 128 octets, in DER."""
    return b"\x0c" + bytes([len(text.encode())]) + text.encode()


def _name(cn: str, *extra) -> tuple:
    rdns = [[{"type": Oid((2, 5, 4, 3)), "value": _utf8(cn)}]]
    for attr_oid, text in extra:
        rdns.append(
            [{"type": _oid(attr_oid), "value": b"\x16" + bytes([len(text)]) + text.encode()}]
        )
    return ("rdnSequence", rdns)


def _key(seed: str) -> tuple[bytes, bytes]:
    sk = hashlib.sha256(seed.encode()).digest()
    return sk, ed25519.public_key(sk)


def _ext(
    oid_text: str, critical: bool, type_name: str | None, value, raw: bytes | None = None
) -> dict:
    data = raw if raw is not None else _tlv(IMPLICIT, type_name, value)
    item = {"extnID": _oid(oid_text), "extnValue": data}
    if critical:
        item["critical"] = True
    return item


def _utc(when: datetime.datetime) -> tuple:
    return ("utcTime", when.strftime("%y%m%d%H%M%SZ"))


def make(
    subject: str,
    issuer: str,
    seed: str,
    issuer_seed: str,
    *,
    ca: bool = False,
    serial: int = 7,
    extensions: list | None = None,
    not_before=NOW - datetime.timedelta(days=30),
    not_after=NOW + datetime.timedelta(days=30),
    path_length: int | None = None,
    ski: bool = True,
    aki: bool = True,
    ku: str | None = None,
    subject_extra=(),
    key_oid=None,
    version: int = 2,
    spki: dict | None = None,
    signed=None,
) -> bytes:
    """A certificate as DER: Ed25519, v3, with basicConstraints, key identifiers and a key usage
    as `ca` implies unless overridden, plus `extensions`. Another `version` has no extensions,
    `spki` is another subject's key, and `signed` another signature: its AlgorithmIdentifier and
    the function that signs."""
    sk, pk = _key(seed)
    isk, ipk = _key(issuer_seed)
    exts = []
    if ca:
        bc = {"cA": True}
        if path_length is not None:
            bc["pathLenConstraint"] = path_length
        exts.append(_ext("2.5.29.19", True, "BasicConstraints", bc))
    bits = ku if ku is not None else ("000001100" if ca else "100000000")
    if bits:
        octets = int(bits.ljust(16, "0")[:16], 2).to_bytes(2, "big")
        used = len(bits.rstrip("0"))
        nbytes = max(1, (used + 7) // 8)
        exts.append(
            _ext("2.5.29.15", True, "KeyUsage", BitString(octets[:nbytes], 8 * nbytes - used))
        )
    if ski:
        exts.append(_ext("2.5.29.14", False, "KeyIdentifier", hashlib.sha1(pk).digest()))
    if aki:
        exts.append(
            _ext(
                "2.5.29.35",
                False,
                "AuthorityKeyIdentifier",
                {"keyIdentifier": hashlib.sha1(ipk).digest()},
            )
        )
    exts.extend(extensions or [])
    algorithm, sign = signed or ({"algorithm": ED25519}, lambda tbs: ed25519.sign(isk, tbs))
    tbs = {
        "version": version,
        "serialNumber": serial,
        "signature": algorithm,
        "issuer": _name(issuer),
        "validity": {"notBefore": _utc(not_before), "notAfter": _utc(not_after)},
        "subject": _name(subject, *subject_extra),
        "subjectPublicKeyInfo": spki
        or {
            "algorithm": {"algorithm": key_oid if key_oid is not None else ED25519},
            "subjectPublicKey": BitString(pk, 0),
        },
        "extensions": exts,
    }
    if version != 2:
        del tbs["extensions"]
    cert = {
        "toBeSigned": tbs,
        "algorithmIdentifier": algorithm,
        "signature": BitString(sign(_tlv(EXPLICIT, "TBSCertificate", tbs)), 0),
    }
    return _tlv(EXPLICIT, "Certificate", cert)


def algorithm_id(name: str, parameters: bytes | None = None) -> dict:
    given = {"algorithm": _oid(name)}
    return given if parameters is None else {**given, "parameters": parameters}


def pss_params(digest: str = "sha256", salt: int = 32) -> bytes:
    """RSASSA-PSS-params (RFC 4055 §3.1), with MGF1 over the same digest."""
    named = {name: oid for oid, name in x509._HASH_OIDS.items()} | {"sha1": "1.3.14.3.2.26"}
    hashed = algorithm_id(named[digest])
    mask = _tlv(x509.PSS_MODULE, "HashAlgorithm", hashed)
    params = {
        "hashAlgorithm": hashed,
        "maskGenAlgorithm": algorithm_id(x509.MGF1, mask),
        "saltLength": salt,
    }
    return _tlv(x509.PSS_MODULE, "RSASSA-PSS-params", params)


def spki(kind: str, parameters: bytes | None = None, modulus: int = (1 << 2047) + 1) -> dict:
    """The subjectPublicKeyInfo of a key 'rsa', 'rsa-pss' or on a curve; one that nothing signs with, unless its modulus is
    given."""
    if kind.startswith("P-"):
        octets = b"\x04" + bytes(2 * {"P-256": 32, "P-384": 48}[kind])
        algorithm = algorithm_id(x509.EC_PUBLIC_KEY, x509.named_curve(kind))
    else:
        octets = _tlv(x509.ALGS, "RSAPublicKey", {"modulus": modulus, "publicExponent": 65537})
        algorithm = (
            algorithm_id(x509.RSA_ENCRYPTION, x509.NULL)
            if kind == "rsa"
            else algorithm_id(x509.RSASSA_PSS, parameters)
        )
    return {"algorithm": algorithm, "subjectPublicKey": BitString(octets, 0)}


def chain(*, leaf_ext=(), ica_ext=(), root_ext=(), **leaf_kw):
    root = x509.read_certificate(
        make("root", "root", "root", "root", ca=True, extensions=list(root_ext))
    )
    ica = x509.read_certificate(
        make("ica", "root", "ica", "root", ca=True, extensions=list(ica_ext))
    )
    leaf = x509.read_certificate(
        make("leaf", "ica", "leaf", "ica", extensions=list(leaf_ext), **leaf_kw)
    )
    return root, ica, leaf


def _san(*names) -> dict:
    return _ext("2.5.29.17", False, "GeneralNames", list(names))


def _verify(leaf, inters, anchors, role=None, **inputs):
    return path.verify(
        leaf,
        inters,
        anchors,
        path.Inputs(NOW, **inputs),
        PROVIDERS,
        role or path.Role(purpose=None),
    )


def _code(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except PkixError as exc:
        return exc.code
    return "ok"


# --- reading --------------------------------------------------------------------------------


def test_the_compiled_backend_reads_every_certificate_the_host_trusts():
    """RFC 5912's modules, compiled by the ASN.1 frontend under the corpus's pins, read the
    host's whole trust store DER-strictly (each re-encodes to its own octets); the rules that
    bind a CA and that RFC 5280 asks users to tolerate are recorded as notes, not refusals."""
    paths = sorted(p for p in glob.glob("/etc/ssl/certs/*.pem") if os.path.isfile(p))
    if not paths:
        return  # no host trust store
    read = 0
    for p in paths:
        for label, der in pem.blocks(open(p, encoding="utf-8", errors="replace").read()):
            if label != "CERTIFICATE":
                continue
            cert = x509.read_certificate(der)
            assert cert.tbs == encode_tlv(decode_one(cert.der).children[0])
            read += 1
    assert read > 0


def test_a_ber_only_spelling_is_refused_in_a_certificate():
    good = make("leaf", "root", "leaf", "root")
    assert x509.read_certificate(good).subject.attributes("2.5.4.3") == ["leaf"]
    # the outer length in long form (X.690 §10.1: the definite form, minimal)
    body = good[4:] if good[1] == 0x82 else good[2:]
    longer = b"\x30\x83" + len(body).to_bytes(3, "big") + body
    assert _code(x509.read_certificate, longer) == "der"
    # an indefinite length
    assert _code(x509.read_certificate, b"\x30\x80" + body + b"\x00\x00") == "der"
    # a DEFAULT written out: critical FALSE on the subjectKeyIdentifier
    written = _with_default_written(good)
    assert written != good and _code(x509.read_certificate, written) == "der"
    # trailing octets after the certificate
    assert _code(x509.read_certificate, good + b"\x00") == "der"
    # a BOOLEAN TRUE spelled 0x01 rather than DER's 0xFF
    bad_true = good.replace(b"\x01\x01\xff", b"\x01\x01\x01", 1)
    assert bad_true != good and _code(x509.read_certificate, bad_true) == "der"


def _with_default_written(der: bytes) -> bytes:
    """`der` with the subjectKeyIdentifier's `critical` DEFAULT FALSE written out, as BER may
    and DER may not (X.690 §11.5); the lengths are re-derived, the octets otherwise kept."""
    from bcir.asn1.tags import Tag, TagClass
    from bcir.asn1.tlv import Tlv

    root = decode_one(der)
    holder = next(
        c for c in root.children[0].children if c.tag.cls == TagClass.CONTEXT and c.tag.number == 3
    )
    for ext in holder.children[0].children:
        if ext.children[0].content == b"\x55\x1d\x0e":
            ext.children.insert(1, Tlv(Tag(TagClass.UNIVERSAL, 1), content=b"\x00"))
            return encode_tlv(root)
    raise AssertionError("no subjectKeyIdentifier to re-spell")


def test_the_profile_refuses_what_rfc_5280_forbids_with_its_reason():
    def ext_cert(*exts, **kw):
        return make("leaf", "root", "leaf", "root", extensions=list(exts), **kw)

    cases = {
        "a duplicate extension": ext_cert(
            _ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid("1.3.6.1.5.5.7.3.1")]),
            _ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid("1.3.6.1.5.5.7.3.2")]),
        ),
        "a critical AKI": make(
            "leaf",
            "root",
            "leaf",
            "root",
            aki=False,
            extensions=[
                _ext("2.5.29.35", True, "AuthorityKeyIdentifier", {"keyIdentifier": b"\x01"})
            ],
        ),
        "an AKI without its key identifier": make(
            "leaf",
            "root",
            "leaf",
            "root",
            aki=False,
            extensions=[
                _ext(
                    "2.5.29.35",
                    False,
                    "AuthorityKeyIdentifier",
                    {
                        "authorityCertSerialNumber": 5,
                        "authorityCertIssuer": [("dNSName", "x.example")],
                    },
                )
            ],
        ),
        "a non-critical nameConstraints": make(
            "ca",
            "root",
            "ca",
            "root",
            ca=True,
            extensions=[
                _ext(
                    "2.5.29.30",
                    False,
                    "NameConstraints",
                    {"permittedSubtrees": [{"base": ("dNSName", "example.com")}]},
                )
            ],
        ),
        "an empty subjectAltName": ext_cert(_ext("2.5.29.17", False, None, None, raw=b"\x30\x00")),
        "an underscore in a dNSName": ext_cert(_san(("dNSName", "a_b.example.com"))),
        "an IP literal as a dNSName": ext_cert(_san(("dNSName", "10.0.0.1"))),
        "a wildcard below the leftmost label": ext_cert(_san(("dNSName", "a.*.example.com"))),
        "a wildcard nameConstraint": make(
            "ca",
            "root",
            "ca",
            "root",
            ca=True,
            extensions=[
                _ext(
                    "2.5.29.30",
                    True,
                    "NameConstraints",
                    {"permittedSubtrees": [{"base": ("dNSName", "*.example.com")}]},
                )
            ],
        ),
        "a non-contiguous IP mask": make(
            "ca",
            "root",
            "ca",
            "root",
            ca=True,
            extensions=[
                _ext(
                    "2.5.29.30",
                    True,
                    "NameConstraints",
                    {
                        "permittedSubtrees": [
                            {"base": ("iPAddress", bytes([10, 0, 0, 0, 255, 0, 255, 0]))}
                        ]
                    },
                )
            ],
        ),
        "keyCertSign without cA": make("leaf", "root", "leaf", "root", ku="000001000"),
        "an Ed25519 key with keyEncipherment": make("leaf", "root", "leaf", "root", ku="101000000"),
        "an empty extKeyUsage": ext_cert(_ext("2.5.29.37", False, None, None, raw=b"\x30\x00")),
        "an X25519 key with digitalSignature": make("leaf", "root", "leaf", "root", key_oid=X25519),
        "an X25519 key with keyAgreement and keyEncipherment": make(
            "leaf", "root", "leaf", "root", key_oid=X25519, ku="001010000"
        ),
    }
    for what, der in cases.items():
        assert _code(x509.read_certificate, der) == "profile", what
    # RFC 8410 §5: an X25519 key agrees, alone or with encipherOnly or decipherOnly
    for bits in ("000010000", "000010010", "000010001"):
        cert = x509.read_certificate(make("leaf", "root", "leaf", "root", key_oid=X25519, ku=bits))
        assert cert.key.kind == "x25519" and "keyAgreement" in cert.key_usage, bits
    # an empty issuer, and two signature algorithm identifiers that differ
    good = make("leaf", "root", "leaf", "root")
    mismatch = good.replace(b"\x30\x05\x06\x03\x2b\x65\x70", b"\x30\x05\x06\x03\x2b\x65\x71", 1)
    assert _code(x509.read_certificate, mismatch) in ("profile", "unsupported")


def test_names_compare_as_rfc_5280_section_7_1_asks():
    """§7.1: the string preparation of RFC 4518 with the case folding of RFC 3454's table B.2, whatever the string type."""

    def name(*rdns):
        return x509._name(
            ("rdnSequence", [[{"type": t, "value": v} for t, v in rdn] for rdn in rdns])
        )

    def bmp(text):
        return b"\x1e" + bytes([2 * len(text)]) + text.encode("utf-16-be")

    cn = _oid("2.5.4.3")
    printable = name([(cn, b"\x13\x0aExample CA")])
    # case, white space and string type fold away
    assert printable.matches(name([(cn, _utf8("example   ca"))]))
    assert not printable.matches(name([(cn, _utf8("Example C"))]))
    for one, other in (
        ("\u00c9vry", "\u00e9vry"),  # a case beyond ASCII
        ("Stra\u00dfe", "STRASSE"),  # a letter that folds to two
        ("\ufb01n", "FIN"),  # a compatibility form
        ("\u212bngstr\u00f6m", "\u00e5ngstro\u0308m"),  # composed and not
        ("soft\u00adhyphen", "softhyphen"),  # mapped to nothing
        ("zero\u200bwidth", "zerowidth"),
        (
            "no\u00a0break\tspace ",
            "no break space",
        ),  # every space is a space, and a run of them one
        ("\u212a", "k"),  # the Kelvin sign
    ):
        assert name([(cn, _utf8(one))]).matches(name([(cn, _utf8(other))])), (one, other)
        assert name([(cn, _utf8(one))]).matches(name([(cn, bmp(other))])), (one, other)
    for one, other in (
        ("a b", "ab"),
        ("a \u0301b", "a\u0301b"),  # a space that a combining mark follows is none of §2.6.1
        (" \u0301a", "\u0301a"),  # and is not taken from an end
        ("x\ue000", "X\ue000"),  # a prohibited code point: the value matches its own text alone
    ):
        assert not name([(cn, _utf8(one))]).matches(name([(cn, _utf8(other))])), (one, other)
    assert name([(cn, _utf8("x\ue000"))]).matches(name([(cn, bmp("x\ue000"))]))
    assert x509.prepared("x\ue000") is None and x509.prepared("\ufffd") is None
    assert printable.within(name()) and not name().within(printable)
    try:
        name([(cn, b"\x13\x05a@b.c")])
    except PkixError as exc:
        assert exc.code == "der"
    else:
        raise AssertionError("a PrintableString with '@' was read")
    # and so in a path: an issuer named in another case chains, and an excluded subtree holds a subject in another case
    root = x509.read_certificate(make("Cr\u00e9dit", "Cr\u00e9dit", "root", "root", ca=True))
    excluded = {"excludedSubtrees": [{"base": ("directoryName", _name("\u00e9vry"))}]}
    for extensions, told in (
        ([], "ok"),
        ([_ext("2.5.29.30", True, "NameConstraints", excluded)], "name-constraints"),
    ):
        ica = make("ica", "CR\u00c9DIT", "ica", "root", ca=True, extensions=extensions)
        leaf = x509.read_certificate(make("\u00c9VRY", "ica", "leaf", "ica"))
        assert _verify(leaf, [x509.read_certificate(ica)], [root]).code == told


# --- validation -----------------------------------------------------------------------------


def test_a_valid_path_verifies_every_signature_and_names_its_provider():
    root, ica, leaf = chain()
    result = _verify(leaf, [ica], [root])
    assert result.valid and result.code == "ok", (result.code, result.detail)
    assert [c.subject.attributes("2.5.4.3")[0] for c in result.path] == ["ica", "leaf"]
    assert len(result.verified) == 2
    assert all(
        v.provider.name == "bcir-intree-python" and v.algorithm == "ed25519"
        for v in result.verified
    )


def test_a_key_for_rsassa_pss_verifies_nothing_else():
    """RFC 4055 §1.2, §3.3: a key under id-RSASSA-PSS is for that algorithm alone; where it has parameters, for their digest
    and a salt no shorter than theirs. A key usage of its certificate has to be one of signatures."""

    class Rsa(InTreePython):
        """Takes every RSA signature that it is asked about."""

        def algorithms(self):
            return super().algorithms() | {"rsa-pkcs1-sha256", "rsa-pss-sha256", "rsa-pss-sha384"}

        def _verify(self, alg, public, message, signature, params) -> bool:
            return alg.name.startswith("rsa") or super()._verify(
                alg, public, message, signature, params
            )

    pkcs1 = algorithm_id("1.2.840.113549.1.1.11", x509.NULL)
    pss = lambda *how: algorithm_id(x509.RSASSA_PSS, pss_params(*how))  # noqa: E731
    any_salt = [(pss("sha256", 32), "ok"), (pss("sha256", 0), "ok"), (pss("sha384", 48), "ok")]
    for key, signatures in (
        (spki("rsa"), [(pkcs1, "ok"), *any_salt]),
        (spki("rsa-pss"), [(pkcs1, "profile"), *any_salt]),
        (
            spki("rsa-pss", pss_params("sha256", 20)),
            [
                (pkcs1, "profile"),
                (pss("sha256", 20), "ok"),
                (pss("sha256", 32), "ok"),
                (pss("sha256", 19), "profile"),
                (pss("sha384", 48), "profile"),
            ],
        ),
    ):
        ca = x509.read_certificate(make("ca", "ca", "ca", "ca", ca=True, spki=key))
        for algorithm, code in signatures:
            leaf = make("leaf", "ca", "leaf", "ca", signed=(algorithm, lambda tbs: bytes(256)))
            leaf = x509.read_certificate(leaf)
            role = path.Role(purpose=None)
            got = path.verify(leaf, [], [ca], path.Inputs(NOW), [Rsa()], role)
            assert got.code == code, (key["algorithm"], algorithm)
    # one RSA key under both algorithms: the verdict on a signature by the one is not the other's
    keys = [
        x509.read_certificate(make("ca", "ca", "ca", "ca", spki=key)).key
        for key in (spki("rsa"), spki("rsa-pss"), spki("rsa-pss", pss_params("sha384", 48)))
    ]
    assert len({repr(key.key) for key in keys}) == 1
    for order in ((0, 1, 2), (2, 1, 0)):
        verifier = path.Verifier([Rsa()])
        for algorithm, codes in (
            (pkcs1, ("ok", "profile", "profile")),
            (pss("sha256", 32), ("ok", "ok", "profile")),
        ):
            alg = x509.AlgorithmId.read(algorithm)
            for i in order:
                assert verifier.check(keys[i], alg, b"message", bytes(256))[0] == codes[i], order
    for usage, ca, code in (
        ("100000000", False, "ok"),  # digitalSignature
        ("011000000", False, "ok"),  # nonRepudiation, keyEncipherment
        ("001000000", False, "profile"),  # keyEncipherment
        ("000010000", False, "profile"),  # keyAgreement
        ("000000100", False, "profile"),  # cRLSign, which is for a CA's
        ("000001000", True, "ok"),  # keyCertSign
        ("000000100", True, "ok"),  # cRLSign
        ("001000000", True, "profile"),
        ("", False, "ok"),
    ):
        der = make("leaf", "ca", "leaf", "ca", ca=ca, ku=usage, spki=spki("rsa-pss"))
        assert _code(x509.read_certificate, der) == code, (usage, ca)
        if code != "ok" and not ca and usage != "000010000":
            plain = make("leaf", "ca", "leaf", "ca", ca=ca, ku=usage, spki=spki("rsa"))
            assert _code(x509.read_certificate, plain) == "ok", usage


def test_each_rule_of_section_6_1_refuses_with_its_code():
    root, ica, leaf = chain()
    good = make("leaf", "ica", "leaf", "ica")
    tampered = x509.read_certificate(good[:-1] + bytes([good[-1] ^ 1]))
    assert _verify(tampered, [ica], [root]).code == "signature"
    old = x509.read_certificate(
        make("leaf", "ica", "leaf", "ica", not_after=NOW - datetime.timedelta(seconds=1))
    )
    assert _verify(old, [ica], [root]).code == "time"
    exact = x509.read_certificate(make("leaf", "ica", "leaf", "ica", not_after=NOW))
    assert _verify(exact, [ica], [root]).valid  # notAfter is inclusive
    later = path.verify(
        exact,
        [ica],
        [root],
        path.Inputs(NOW + datetime.timedelta(milliseconds=500)),
        PROVIDERS,
        path.Role(purpose=None),
    )
    assert later.valid, later.detail  # a fraction of a second is floored away (§4.1.2.5)
    renamed = x509.read_certificate(make("leaf", "elsewhere", "leaf", "ica"))
    chained = path.validate((ica, renamed), root, path.Inputs(NOW), path.Verifier(PROVIDERS))
    assert chained.code == "name-chaining", chained.code
    old_root = x509.read_certificate(
        make("root", "root", "root", "root", ca=True, not_after=NOW - datetime.timedelta(days=1))
    )
    assert _verify(leaf, [ica], [old_root]).code == "time"
    not_ca = x509.read_certificate(make("ica", "root", "ica", "root", ku="100000000"))
    assert _verify(leaf, [not_ca], [root]).code == "basic-constraints"
    # a CA whose key usage has no keyCertSign: of Ed25519 it is no certificate (RFC 9295 §3), of RSA it issues nothing
    without = dict(ca=True, ku="000000100")
    assert _code(x509.read_certificate, make("ica", "root", "ica", "root", **without)) == "profile"
    no_sign = x509.read_certificate(make("ica", "root", "ica", "root", spki=spki("rsa"), **without))
    assert _verify(leaf, [no_sign], [root]).code == "key-usage"
    short = x509.read_certificate(make("root", "root", "root", "root", ca=True, path_length=0))
    assert _verify(leaf, [ica], [short]).code == "path-length"
    unknown = x509.read_certificate(
        make(
            "leaf",
            "ica",
            "leaf",
            "ica",
            extensions=[_ext("1.2.3.4.5", True, None, None, raw=b"\x05\x00")],
        )
    )
    assert _verify(unknown, [ica], [root]).code == "critical-extension"
    no_aki = x509.read_certificate(make("leaf", "ica", "leaf", "ica", aki=False))
    assert _verify(no_aki, [ica], [root]).code == "profile"
    assert _verify(leaf, [], [root]).code == "no-path"


def test_name_constraints_hold_every_form_and_refuse_what_they_cannot_compare():
    def nc(permitted=(), excluded=()):
        v = {}
        if permitted:
            v["permittedSubtrees"] = [{"base": b} for b in permitted]
        if excluded:
            v["excludedSubtrees"] = [{"base": b} for b in excluded]
        return _ext("2.5.29.30", True, "NameConstraints", v)

    def run(constraint, *names):
        root, ica, leaf = chain(ica_ext=[constraint], leaf_ext=[_san(*names)])
        return _verify(leaf, [ica], [root]).code

    ip = ipaddress.ip_address
    assert run(nc(permitted=[("dNSName", "example.com")]), ("dNSName", "a.example.com")) == "ok"
    assert (
        run(nc(permitted=[("dNSName", "example.com")]), ("dNSName", "a.example.org"))
        == "name-constraints"
    )
    assert (
        run(nc(permitted=[("dNSName", "example.com")]), ("dNSName", "notexample.com"))
        == "name-constraints"
    )
    assert (
        run(nc(excluded=[("dNSName", "bad.example.com")]), ("dNSName", "x.bad.example.com"))
        == "name-constraints"
    )
    assert (
        run(nc(excluded=[("dNSName", "bad.example.com")]), ("dNSName", "*.example.com"))
        == "name-constraints"
    )
    assert (
        run(
            nc(permitted=[("iPAddress", ip("10.0.0.0").packed + ip("255.0.0.0").packed)]),
            ("iPAddress", ip("10.1.2.3").packed),
        )
        == "ok"
    )
    assert (
        run(
            nc(permitted=[("iPAddress", ip("10.0.0.0").packed + ip("255.0.0.0").packed)]),
            ("iPAddress", ip("11.1.2.3").packed),
        )
        == "name-constraints"
    )
    assert (
        run(nc(permitted=[("rfc822Name", "example.com")]), ("rfc822Name", "a@example.com")) == "ok"
    )
    assert (
        run(nc(permitted=[("rfc822Name", "example.com")]), ("rfc822Name", "a@sub.example.com"))
        == "name-constraints"
    )
    assert (
        run(nc(permitted=[("rfc822Name", ".example.com")]), ("rfc822Name", "a@example.com"))
        == "name-constraints"
    )
    assert (
        run(
            nc(permitted=[("uniformResourceIdentifier", ".example.com")]),
            ("uniformResourceIdentifier", "https://h.example.com/p"),
        )
        == "ok"
    )
    assert (
        run(
            nc(permitted=[("uniformResourceIdentifier", "example.com")]),
            ("uniformResourceIdentifier", "https://h.example.com/p"),
        )
        == "name-constraints"
    )
    # a form the implementation cannot compare, constrained and present: refused, not skipped
    rid = ("registeredID", _oid("1.2.3"))
    assert run(nc(excluded=[rid]), rid) == "name-constraints"
    assert run(nc(excluded=[rid]), ("dNSName", "a.example")) == "ok"
    # the constraint applies to the subject name too (directoryName), and beside a SAN
    root, ica, leaf = chain(
        ica_ext=[nc(permitted=[("directoryName", _name("other"))])],
        leaf_ext=[_san(("dNSName", "x.example"))],
    )
    assert _verify(leaf, [ica], [root]).code == "name-constraints"
    # a quadratic pile of names against constraints is refused past OpenSSL's bound
    many = [("dNSName", f"n{k}.example.com") for k in range(1100)]
    constraint = nc(permitted=[("dNSName", f"p{k}.example.com") for k in range(1000)])
    root, ica, leaf = chain(ica_ext=[constraint], leaf_ext=[_san(*many)])
    assert _verify(leaf, [ica], [root]).code == "budget"


def test_the_valid_policy_tree_and_its_inhibitors():
    pol_a, pol_b = "1.2.3.1", "1.2.3.2"

    def policies(*oids):
        return _ext(
            "2.5.29.32", False, "CertificatePolicies", [{"policyIdentifier": _oid(o)} for o in oids]
        )

    root, ica, leaf = chain(ica_ext=[policies(pol_a)], leaf_ext=[policies(pol_a)])
    ok = _verify(leaf, [ica], [root], initial_explicit_policy=True)
    assert ok.valid and ok.policies == frozenset({pol_a})
    assert (
        _verify(
            leaf,
            [ica],
            [root],
            initial_explicit_policy=True,
            user_initial_policy_set=frozenset({pol_b}),
        ).code
        == "policy"
    )
    root, ica, leaf = chain(ica_ext=[policies(pol_a)], leaf_ext=[policies(pol_b)])
    assert _verify(leaf, [ica], [root], initial_explicit_policy=True).code == "policy"
    assert _verify(
        leaf, [ica], [root]
    ).valid  # without an explicit policy, an empty tree is allowed
    # a mapping from a to b carries the leaf's b back to the intermediate's a
    mapping = _ext(
        "2.5.29.33",
        True,
        "PolicyMappings",
        [{"issuerDomainPolicy": _oid(pol_a), "subjectDomainPolicy": _oid(pol_b)}],
    )
    root, ica, leaf = chain(ica_ext=[policies(pol_a), mapping], leaf_ext=[policies(pol_b)])
    mapped = _verify(leaf, [ica], [root], initial_explicit_policy=True)
    assert mapped.valid and mapped.policies == {pol_a}  # as the trust anchor's domain names it
    for asked, code in ((pol_a, "ok"), (pol_b, "policy")):
        user = {"user_initial_policy_set": frozenset({asked})}
        assert _verify(leaf, [ica], [root], initial_explicit_policy=True, **user).code == code
    assert (
        _verify(
            leaf, [ica], [root], initial_explicit_policy=True, initial_policy_mapping_inhibit=True
        ).code
        == "policy"
    )
    any_map = _ext(
        "2.5.29.33",
        True,
        "PolicyMappings",
        [{"issuerDomainPolicy": _oid(x509.ANY_POLICY), "subjectDomainPolicy": _oid(pol_b)}],
    )
    root, ica, leaf = chain(ica_ext=[policies(pol_a), any_map], leaf_ext=[policies(pol_b)])
    assert _verify(leaf, [ica], [root]).code == "policy"
    # requireExplicitPolicy 0 in the intermediate makes the leaf's missing policy fatal
    require = _ext("2.5.29.36", True, "PolicyConstraints", {"requireExplicitPolicy": 0})
    root, ica, leaf = chain(ica_ext=[policies(pol_a), require])
    assert _verify(leaf, [ica], [root]).code == "policy"


class _Tree:
    """RFC 5280's valid-policy tree by the letter of §6.1.3 (d), §6.1.4 (b) and §6.1.5 (g), before RFC 9618 replaced it: a node
    is [policy, the policies that are expected, children]. It answers as `path._Graph` does."""

    def __init__(self) -> None:
        self.root, self.depth = [x509.ANY_POLICY, {x509.ANY_POLICY}, []], 0

    def at(self, depth: int) -> list:
        nodes = [self.root]
        for _ in range(depth):
            nodes = [child for node in nodes for child in node[2]]
        return nodes

    def pruned(self) -> bool:
        def stays(node, depth):
            node[2] = [child for child in node[2] if stays(child, depth + 1)]
            return depth == self.depth or bool(node[2])

        return stays(self.root, 0)

    def certificate(self, policies, any_policy: bool) -> bool:
        parents, said = self.at(self.depth), {policy for policy, _ in policies}
        self.depth += 1
        for policy in sorted(said - {x509.ANY_POLICY}):
            matched = [node for node in parents if policy in node[1]]
            for node in matched or [node for node in parents if node[0] == x509.ANY_POLICY]:
                node[2].append([policy, {policy}, []])
        if any_policy and x509.ANY_POLICY in said:
            for node in parents:
                for policy in sorted(node[1] - {child[0] for child in node[2]}):
                    node[2].append([policy, {policy}, []])
        return self.pruned()

    def mapped(self, mappings, allowed: bool) -> bool:
        above = self.at(self.depth - 1)
        for policy in sorted({issuer for issuer, _ in mappings}):
            to = {subject for issuer, subject in mappings if issuer == policy}
            here = [node for node in self.at(self.depth) if node[0] == policy]
            for parent in above:
                if not allowed:
                    parent[2] = [child for child in parent[2] if child[0] != policy]
                elif not here and any(child[0] == x509.ANY_POLICY for child in parent[2]):
                    parent[2].append([policy, to, []])
            for node in here:
                node[1] = to
        return self.pruned()

    def valid(self, user) -> set:
        tops = [n for d in range(self.depth) for n in self.at(d) if n[0] == x509.ANY_POLICY]
        named = {child[0] for node in tops for child in node[2]}
        leaf = any(node[0] == x509.ANY_POLICY for node in self.at(self.depth))
        if x509.ANY_POLICY in user:
            return named - {x509.ANY_POLICY} | ({x509.ANY_POLICY} if leaf else set())
        for node in tops:
            last = node in self.at(self.depth - 1)
            if last and any(child[0] == x509.ANY_POLICY for child in node[2]):
                node[2] += [[policy, {policy}, []] for policy in sorted(user - named)]
            node[2] = [c for c in node[2] if c[0] in user or c[0] == x509.ANY_POLICY and not last]
        self.pruned()
        return {c[0] for n in tops for c in n[2] if c[0] != x509.ANY_POLICY and self._stands(c)}

    def _stands(self, node) -> bool:
        return any(node is other for d in range(self.depth + 1) for other in self.at(d))


def test_the_policies_of_a_path_are_those_of_rfc_5280s_tree():
    """RFC 9618 §4: the graph "computes the same policies". Random paths of up to five certificates, each with some of three
    policies and anyPolicy, mappings among them, and the inhibitions: after every step the graph and the tree say alike whether
    a policy is valid still, and at the end which of them the user's set leaves."""
    rng = random.Random(9618)
    policies = ["1.2.3.1", "1.2.3.2", "1.2.3.3"]
    seen = collections.Counter()
    for _ in range(1500):
        graph, tree = path._Graph(), _Tree()
        for depth in range(rng.randint(1, 5)):
            if depth:
                mappings = tuple(
                    (rng.choice(policies), rng.choice(policies)) for _ in range(rng.randint(0, 4))
                )
                allowed = rng.random() < 0.85
                valid = graph.mapped(mappings, allowed) if mappings else True
                assert valid is (tree.mapped(mappings, allowed) if mappings else True), mappings
                if not valid:
                    break
            said = [p for p in policies if rng.random() < 0.6]
            said += [x509.ANY_POLICY] * (rng.random() < 0.4)
            held = tuple((policy, ()) for policy in said), rng.random() < 0.7
            valid = graph.certificate(*held)
            assert valid is tree.certificate(*held), held
            if not valid:
                break
        seen[valid] += 1
        if valid:
            user = frozenset(p for p in policies if rng.random() < 0.6) or {x509.ANY_POLICY}
            left = graph.valid(frozenset(user))
            assert left == tree.valid(set(user)), (left, user)
            seen["left" if left else "none left"] += 1
    assert min(seen[True], seen[False], seen["left"], seen["none left"]) > 50, seen


def test_a_policy_is_one_node_whatever_it_stands_under():
    """RFC 9618 §3.2's path, where every certificate maps each of two policies to both: RFC 5280's tree doubles with each
    certificate. The graph has two nodes for each, and each is gone through once."""
    both = ("1.2.3.1", "1.2.3.2")
    graph, walked = path._Graph(), [0]

    class Counted(list):
        def __iter__(self):
            walked[0] += 1
            return super().__iter__()

    for depth in range(12):
        assert not depth or graph.mapped(tuple((a, b) for a in both for b in both), True)
        assert graph.certificate(tuple((policy, ()) for policy in both), True)
    nodes = [node for depth in graph.depths for node in depth.values()]
    assert len(nodes) == 1 + 2 * 12
    for node in nodes:
        node.parents = Counted(node.parents)
    assert graph.valid(frozenset({x509.ANY_POLICY})) == set(both)
    assert walked[0] == len(nodes), walked


def test_a_search_looks_at_the_certificates_that_may_have_issued_what_it_has():
    """A pool of certificates is filed by their subjects once, and one of 300 others costs the search nothing."""
    root, ica, leaf = chain()
    other = dataclasses.replace(ica, subject=x509._name(_name("another")))
    pool = path.Pool([other] * 300 + [ica])
    asked, matches = [], path._aki_matches
    path._aki_matches = lambda cert, issuer: asked.append(issuer) or matches(cert, issuer)
    try:
        for intermediates in (pool, [other] * 300 + [ica]):
            asked.clear()
            assert _verify(leaf, intermediates, [root]).valid
            assert len(asked) == 2 and other not in asked, len(asked)
    finally:
        path._aki_matches = matches


def _crl(
    issuer_seed: str,
    issuer: str,
    revoked=(),
    *,
    number: int | None = 1,
    this=NOW - datetime.timedelta(days=1),
    next_=NOW + datetime.timedelta(days=1),
    extra=(),
    version: int | None = 1,
    entries=None,
    read: bool = True,
):
    """A CRL of `issuer`, read; with `entries`, its list as given, even an empty one; without `read`, its DER."""
    isk, _ = _key(issuer_seed)
    exts = list(extra)
    if number is not None:
        exts.insert(
            0, {"extnID": _oid("2.5.29.20"), "extnValue": _tlv(IMPLICIT, "CRLNumber", number)}
        )
    tbs = {
        "signature": {"algorithm": ED25519},
        "issuer": _name(issuer),
        "thisUpdate": _utc(this),
        "nextUpdate": _utc(next_),
    }
    if version is not None:
        tbs["version"] = version
    if revoked:
        tbs["revokedCertificates"] = [
            {"userCertificate": s, "revocationDate": _utc(this)} for s in revoked
        ]
    if entries is not None:
        tbs["revokedCertificates"] = entries
    if exts:
        tbs["crlExtensions"] = exts
    tbs_der = _tlv(EXPLICIT, "TBSCertList", tbs)
    crl = {
        "toBeSigned": tbs,
        "algorithmIdentifier": {"algorithm": ED25519},
        "signature": BitString(ed25519.sign(isk, tbs_der), 0),
    }
    der = _tlv(EXPLICIT, "CertificateList", crl)
    return path.read_crl(der) if read else der


def test_revocation_reads_complete_crls_and_fails_closed_on_what_it_cannot_decide():
    root, ica, leaf = chain()
    clean = (_crl("root", "root"), _crl("ica", "ica"))
    assert _verify(leaf, [ica], [root], revocation="required", crls=clean).valid
    revoked = (_crl("root", "root"), _crl("ica", "ica", revoked=[7]))
    assert _verify(leaf, [ica], [root], revocation="required", crls=revoked).code == "revoked"
    assert (
        _verify(leaf, [ica], [root], revocation="required", crls=clean[:1]).code
        == "revocation-unknown"
    )
    assert _verify(leaf, [ica], [root], revocation="available", crls=clean[:1]).valid
    stale = (_crl("root", "root"), _crl("ica", "ica", next_=NOW - datetime.timedelta(seconds=1)))
    assert (
        _verify(leaf, [ica], [root], revocation="available", crls=stale).code
        == "revocation-unknown"
    )
    forged = (_crl("root", "root"), _crl("other", "ica", revoked=[7]))
    assert (
        _verify(leaf, [ica], [root], revocation="required", crls=forged).code
        == "revocation-unknown"
    )
    no_number = (_crl("root", "root"), _crl("ica", "ica", number=None))
    assert (
        _verify(leaf, [ica], [root], revocation="required", crls=no_number).code
        == "revocation-unknown"
    )
    delta = {
        "extnID": _oid("2.5.29.27"),
        "critical": True,
        "extnValue": _tlv(IMPLICIT, "CRLNumber", 1),
    }
    deltas = (_crl("root", "root"), _crl("ica", "ica"), _crl("ica", "ica", extra=[delta]))
    assert (
        _verify(leaf, [ica], [root], revocation="required", crls=deltas).code
        == "revocation-unknown"
    )


def test_the_end_entity_role_and_the_search_budget():
    root, ica, leaf = chain(
        leaf_ext=[
            _san(("dNSName", "*.example.com"), ("iPAddress", bytes([10, 0, 0, 1]))),
            _ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid(path.SERVER_AUTH)]),
        ]
    )
    server = path.Role(purpose=path.SERVER_AUTH, peer_name=path.peer_name("DNS", "a.example.com"))
    assert _verify(leaf, [ica], [root], server).valid
    for name in ("example.com", "a.b.example.com", "a.example.org"):
        role = path.Role(purpose=path.SERVER_AUTH, peer_name=path.peer_name("DNS", name))
        assert _verify(leaf, [ica], [root], role).code == "peer-name", name
    assert _verify(
        leaf,
        [ica],
        [root],
        path.Role(purpose=path.SERVER_AUTH, peer_name=path.peer_name("IP", "10.0.0.1")),
    ).valid
    assert (
        _verify(leaf, [ica], [root], path.Role(purpose=path.CLIENT_AUTH)).code
        == "extended-key-usage"
    )
    email_only = _ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid("1.3.6.1.5.5.7.3.4")])
    root, ica, leaf = chain(ica_ext=[email_only], leaf_ext=[_san(("dNSName", "a.example.com"))])
    assert _verify(leaf, [ica], [root], server).code == "extended-key-usage"  # EKU nesting
    # a hundred intermediates that all chain to one another end in a refusal, not a search
    pool = [
        x509.read_certificate(make("same", "same", "k", "k", ca=True, serial=k + 1))
        for k in range(100)
    ]
    lone = x509.read_certificate(make("leaf", "same", "leaf", "k"))
    assert _verify(lone, pool, [root]).code == "budget"


# --- the suites' adapters and the gate's wiring ---------------------------------------------


def test_the_suite_verdicts_and_their_declared_subset():
    root_der, ica_der, leaf_der = (
        make("root", "root", "root", "root", ca=True),
        make("ica", "root", "ica", "root", ca=True),
        make("leaf", "ica", "leaf", "ica", extensions=[_san(("dNSName", "a.example"))]),
    )

    def pem(der):
        return (
            "-----BEGIN CERTIFICATE-----\n"
            + base64.b64encode(der).decode()
            + "\n-----END CERTIFICATE-----\n"
        )

    def case(cid, expected, **kw):
        base = {
            "id": cid,
            "expected_result": expected,
            "features": [],
            "validation_kind": "SERVER",
            "trusted_certs": [pem(root_der)],
            "untrusted_intermediates": [pem(ica_der)],
            "peer_certificate": pem(leaf_der),
            "validation_time": NOW.isoformat(),
            "expected_peer_name": {"kind": "DNS", "value": "a.example"},
            "extended_key_usage": [],
            "key_usage": [],
            "max_chain_depth": None,
            "crls": [],
        }
        base.update(kw)
        return base

    doc = {
        "testcases": [
            case("synthetic::valid", "SUCCESS"),
            case(
                "synthetic::wrong-name",
                "FAILURE",
                expected_peer_name={"kind": "DNS", "value": "b.example"},
            ),
            case("synthetic::says-invalid", "FAILURE"),
            case("synthetic::pedantic", "FAILURE", features=["pedantic-serial-number"]),
            case("rfc5280::pc::ica-noncritical-pc", "FAILURE"),
        ]
    }
    verdicts = suites.limbo(doc, PROVIDERS)
    assert [v.got for v in verdicts] == [True, False, True, True, True]
    findings = suites.judge(verdicts)
    assert (
        len(findings) == 1
        and "synthetic::says-invalid" in findings[0]
        and "accepted though invalid" in findings[0]
    )
    assert verdicts[3].scope is not None  # excluded by feature, with its reason
    # a declared divergence that agrees is itself a finding
    agreeing = suites.Verdict("limbo", "rfc5280::pc::ica-noncritical-pc", False, False, "x", "")
    assert suites.judge([agreeing]) and "now agrees" in suites.judge([agreeing])[0]
    # a PKITS test outside the subset may be refused only as unsupported, never accepted invalid
    assert suites.judge([suites.Verdict("pkits", "40104 dsa", True, False, "signature", "", "DSA")])
    assert suites.judge([suites.Verdict("pkits", "40104 dsa", False, True, "ok", "", "DSA")])
    assert not suites.judge(
        [suites.Verdict("pkits", "40104 dsa", True, False, "unsupported", "", "DSA")]
    )


#: Texts and the blocks that RFC 7468 has in them.
_PEM = [
    ("", []),
    ("-----BEGIN A-----\nAAEC\n-----END A-----\n", [("A", b"\0\1\2")]),
    ("-----BEGIN A-----\r\nAAEC\r\n-----END A-----\r\n", [("A", b"\0\1\2")]),
    ("-----BEGIN A-----\rAAEC\r-----END A-----", [("A", b"\0\1\2")]),
    # white space of every kind between the boundaries, and blanks at their ends
    ("-----BEGIN A----- \t\n\n A\tA\v\f=\n \n=\n-----END A-----\t \n", [("A", b"\0")]),
    # a label of several words, one with hyphens, and none
    ("-----BEGIN X.509 A-B, C-----\n-----END X.509 A-B, C-----", [("X.509 A-B, C", b"")]),
    ("-----BEGIN -----\nAA==\n-----END -----", [("", b"\0")]),
    # what stands around the blocks and between them says nothing
    (
        "Subject: a\n-----BEGIN A-----\nAAEC\n-----END A-----\nand\n"
        "-----BEGIN B-----\nAw==\n-----END B-----\n--\nend",
        [("A", b"\0\1\2"), ("B", b"\3")],
    ),
    # a boundary is a line of its own, with five hyphens at each end and a label as §3 has one
    ("see -----BEGIN A-----\n", []),
    ("-----BEGIN A----- x\n", []),
    ("------BEGIN A------\n", []),
    ("-----BEGIN  A-----\n-----BEGIN A--B-----\n-----BEGIN A -----\n-----BEGIN -A-----\n", []),
]
_NO_PEM = [
    ("-----BEGIN A-----\nAAEC\n", "PEM block 1 does not end"),
    (
        "-----BEGIN A-----\nAAEC\n-----BEGIN A-----\nAAEC\n-----END A-----\n",
        "PEM block 1 does not end before another begins",
    ),
    ("-----BEGIN A-----\n-----END A-----\n-----END A-----", "PEM block 2 ends and does not begin"),
    ("-----BEGIN A-----\nAAEC\n-----END B-----", "PEM block 1 begins as A and ends as B"),
    ("-----BEGIN A-----\nAAE\n-----END A-----", "PEM block 1 holds something that is not base64"),
    ("-----BEGIN A-----\nAA_C\n-----END A-----", "holds something that is not base64"),
    ("-----BEGIN A-----\nAA==AA==\n-----END A-----", "holds something that is not base64"),
    ("-----BEGIN A-----\nAAEC\xa0\n-----END A-----", "holds something that is not base64"),
    ("-----BEGIN A-----\nV: 4\n\nAAEC\n-----END A-----", "holds something that is not base64"),
    ("-----BEGIN A-----\nAAEC-----END A-----\n-----END A-----", "something that is not base64"),
]


def test_a_pem_text_is_read_by_rfc_7468():
    for text, blocks in _PEM:
        assert pem.blocks(text) == blocks, (text, pem.blocks(text))
    for text, words in _NO_PEM:
        try:
            read = pem.blocks(text)
        except pem.PemError as exc:
            assert words in str(exc), (text, str(exc))
        else:
            raise AssertionError((text, read))


def test_ci_runs_the_suites_with_openssl_required():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    tool = os.path.join(_ROOT, "tools", "pkix", "conformance.py")
    if not (os.path.isfile(ci) and os.path.isfile(tool)):
        return  # an installed package carries neither
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    assert "\n  pkix-conformance:\n" in text
    job = text.split("\n  pkix-conformance:\n", 1)[1].split("\n  # ", 1)[0]
    assert "tools/pkix/conformance.py --fetch" in job
    assert "--require-openssl" in job and "cryptography==" in job
    with open(tool, encoding="utf-8") as fh:
        source = fh.read()
    for pin in re.findall(r'^(?:LIMBO|CERTVALIDATOR) = "([0-9a-f]{40})"', source, re.M):
        assert pin in job, pin  # the cache key names every pin


# --- the RFCs that update RFC 5280 ---------------------------------------------------------------


def _constraints(permitted=(), excluded=()) -> dict:
    value = {}
    if permitted:
        value["permittedSubtrees"] = [{"base": b} for b in permitted]
    if excluded:
        value["excludedSubtrees"] = [{"base": b} for b in excluded]
    return _ext("2.5.29.30", True, "NameConstraints", value)


def _under(constraint, *names) -> str:
    """How a leaf with these names fares under a CA with the constraint."""
    root, ica, leaf = chain(ica_ext=[constraint], leaf_ext=[_san(*names)])
    return _verify(leaf, [ica], [root]).code


def _beyond(address: str, tag: int = 0x0C) -> tuple:
    """An SmtpUTF8Mailbox (RFC 9598 §3) as a subjectAltName."""
    value = bytes([tag]) + _utf8(address)[1:]
    return ("otherName", {"type-id": _oid(x509.SMTP_UTF8_MAILBOX), "value": value})


def test_a_mail_address_of_either_form_is_held_to_the_constraints_on_mail():
    """RFC 9598 §6 with RFC 9549 §2.2: a constraint on rfc822Name is a host or a domain, and holds an address by its domain
    whether it is an rfc822Name or an SmtpUTF8Mailbox. One that names a mailbox, which RFC 9549 has removed, is of
    rfc822Name alone."""
    host, domain = ("rfc822Name", "example.com"), ("rfc822Name", ".example.com")
    mailbox = ("rfc822Name", "root@example.com")
    student = "\u5b66\u751f"
    for permitted, excluded, name, told in (
        ([host], [], _beyond(f"{student}@example.com"), "ok"),
        ([host], [], _beyond(f"{student}@other.example"), "name-constraints"),
        ([host], [], _beyond(f"{student}@sub.example.com"), "name-constraints"),
        ([domain], [], _beyond(f"{student}@sub.example.com"), "ok"),
        ([domain], [], _beyond(f"{student}@example.com"), "name-constraints"),
        ([], [host], _beyond(f"{student}@example.com"), "name-constraints"),
        ([], [domain], _beyond(f"{student}@sub.example.com"), "name-constraints"),
        ([], [host], _beyond(f"{student}@other.example"), "ok"),
        ([mailbox], [], mailbox, "ok"),
        ([mailbox], [], _beyond(f"{student}@example.com"), "name-constraints"),
        ([], [mailbox], _beyond(f"{student}@example.com"), "ok"),
        ([("dNSName", "example.org")], [], _beyond(f"{student}@example.com"), "ok"),
    ):
        assert _under(_constraints(permitted, excluded), name) == told, (permitted, excluded, name)
    # the form itself: UTF-8 without a byte order mark, a local part beyond ASCII, a domain of LDH labels in lower case
    for address in (
        "student@example.com",
        f"{student}@Example.com",
        f"\ufeff{student}@example.com",
        f"{student}example.com",
        f"{student}@{student}.example",
        f"{student} x@example.com",
        "",
    ):
        der = make("leaf", "ica", "leaf", "ica", extensions=[_san(_beyond(address))])
        assert _code(x509.read_certificate, der) == "profile", address
    as_ia5 = make(
        "leaf", "ica", "leaf", "ica", extensions=[_san(_beyond(f"{student}@example.com", 0x16))]
    )
    assert _code(x509.read_certificate, as_ia5) == "profile"


def test_a_uri_is_one_of_rfc_3986_and_is_held_to_constraints_by_its_host():
    """§4.2.1.6: a URI has a scheme and something after it, is no relative reference, and has a host where it has an
    authority; one without an authority is as good. §4.2.1.10: under a constraint on URIs, permitted or excluded, a URI
    is rejected unless its host is a domain name."""

    def uri(value):
        return ("uniformResourceIdentifier", value)

    def read(value):
        return _code(
            x509.read_certificate, make("leaf", "ica", "leaf", "ica", extensions=[_san(uri(value))])
        )

    for value in (
        "https://host.example/x?y#z",
        "urn:uuid:f81d4fae-7dec-11d0-a765-00a0c91e6bf6",
        "sip:alice@example.com",
        "mailto:a@example.com",
        "https://192.0.2.1/",
        "https://[2001:db8::1]:443/",
        "ldap://dir.example/cn=x?certificateRevocationList",
        "https://user:pw@host.example:8443/p%20q",
        "foo:?bar",
        "HTTP://EXAMPLE.COM",
    ):
        assert read(value) == "ok", value
    for value in (
        "",
        "host.example/x",
        "//host.example/x",
        "http:",
        "http://",
        "file:///etc/x",
        "foo:#frag",
        "http://host.example:80a/",
        "http://exa_mple.com/",
        "http://a b/",
        "http://host.example/%zz",
        "http://[v7.x]/",
        "http://[::1/",
        "http://[::1]x/",
        "http://[192.0.2.1]/",
        "1http://host.example/",
    ):
        assert read(value) == "profile", value
    domain, host = uri(".example.com"), uri("example.com")
    urn = uri("urn:uuid:f81d4fae-7dec-11d0-a765-00a0c91e6bf6")
    for permitted, excluded, name, told in (
        ([domain], [], uri("https://a.example.com/x"), "ok"),
        ([domain], [], uri("https://example.com/x"), "name-constraints"),
        ([host], [], uri("https://example.com:8443/x"), "ok"),
        ([], [domain], uri("https://a.example.com/"), "name-constraints"),
        ([], [domain], uri("https://a.example.org/"), "ok"),
        ([], [domain], uri("https://192.0.2.1/"), "name-constraints"),
        ([], [domain], uri("https://[2001:db8::1]/"), "name-constraints"),
        ([], [domain], urn, "name-constraints"),
        ([domain], [], uri("mailto:a@example.com"), "name-constraints"),
        ([], [("dNSName", "example.com")], uri("https://192.0.2.1/"), "ok"),
        ([], [("dNSName", "example.com")], urn, "ok"),
    ):
        assert _under(_constraints(permitted, excluded), name) == told, (permitted, excluded, name)
    for base in ("https://example.com", "exa mple.com", "*.example.com"):
        constraint = _constraints(permitted=[uri(base)])
        der = make("ica", "root", "ica", "root", ca=True, extensions=[constraint])
        assert _code(x509.read_certificate, der) == "profile", base


def _raw(oid_text: str, critical: bool, octets: str) -> dict:
    return _ext(oid_text, critical, None, None, raw=bytes.fromhex(octets))


def _points(*points) -> bytes:
    return _tlv(IMPLICIT, "CRLDistributionPoints", list(points))


def _at(location: str) -> tuple:
    return ("fullName", [("uniformResourceIdentifier", location)])


def test_each_extension_that_is_processed_is_read_and_held_to_its_rules():
    """What `PROCESSED` names is read, not passed over: §4.2.1.4 (a critical certificatePolicies is interpreted with its
    qualifiers), §4.2.1.7, §4.2.1.9, §4.2.1.13, §4.2.1.15, §4.2.2.2, RFC 9608 §2 and §3, RFC 9295 §3."""

    def policies(critical, kind, qualifier):
        info = [{"policyQualifierId": _oid(kind), "qualifier": bytes.fromhex(qualifier)}]
        value = [{"policyIdentifier": _oid("1.2.3"), "policyQualifiers": info}]
        return _ext("2.5.29.32", critical, "CertificatePolicies", value)

    def access(kind, method, location="http://ca.example/x"):
        value = [
            {
                "accessMethod": _oid(method),
                "accessLocation": ("uniformResourceIdentifier", location),
            }
        ]
        name = {
            "1.3.6.1.5.5.7.1.1": "AuthorityInfoAccessSyntax",
            "1.3.6.1.5.5.7.1.11": "SubjectInfoAccessSyntax",
        }
        return _ext(kind, False, name[kind], value)

    cps, notice, ocsp, issuers = (
        "1.3.6.1.5.5.7.2.1",
        "1.3.6.1.5.5.7.2.2",
        "1.3.6.1.5.5.7.48.1",
        "1.3.6.1.5.5.7.48.2",
    )
    aia, sia, none = "1.3.6.1.5.5.7.1.1", "1.3.6.1.5.5.7.1.11", "2.5.29.56"
    here = _points({"distributionPoint": _at("http://crl.example/a")})
    alone = _points({"reasons": BitString(b"\x40", 6)})
    two = [("directoryName", _name("a")), ("directoryName", _name("b"))]
    relative = ("nameRelativeToCRLIssuer", [{"type": _oid("2.5.4.3"), "value": _utf8("x")}])
    no_revocation = _raw(none, False, "0500")
    for what, told, kw in (
        ("a qualifier that is not known, critical", "unsupported", {"extensions": [policies(True, "1.2.3.4", "0500")]}),
        ("a qualifier that is not known", "ok", {"extensions": [policies(False, "1.2.3.4", "0500")]}),
        ("a CPS pointer, critical", "ok", {"extensions": [policies(True, cps, "16026161")]}),
        ("a CPS pointer that is none, critical", "der", {"extensions": [policies(True, cps, "0500")]}),
        ("a user notice, critical", "ok", {"extensions": [policies(True, notice, "3000")]}),
        ("a user notice that is none, critical", "der", {"extensions": [policies(True, notice, "0500")]}),
        ("issuerAltName", "ok", {"extensions": [_ext("2.5.29.18", False, "GeneralNames", [("dNSName", "ca.example")])]}),
        ("issuerAltName that is none", "der", {"extensions": [_raw("2.5.29.18", True, "0500")]}),
        ("issuerAltName without a name", "profile", {"extensions": [_raw("2.5.29.18", False, "3000")]}),
        ("issuerAltName of no DNS name", "profile", {"extensions": [_ext("2.5.29.18", False, "GeneralNames", [("dNSName", "a b")])]}),
        ("a subjectAltName of an empty name", "profile", {"extensions": [_san(("directoryName", ("rdnSequence", [])))]}),
        ("subjectInfoAccess", "ok", {"extensions": [access(sia, "1.3.6.1.5.5.7.48.5")]}),
        ("subjectInfoAccess that is none", "der", {"extensions": [_raw(sia, False, "0500")]}),
        ("subjectInfoAccess, critical", "profile", {"extensions": [access(sia, "1.3.6.1.5.5.7.48.5") | {"critical": True}]}),
        ("subjectInfoAccess at no URI", "profile", {"extensions": [access(sia, "1.3.6.1.5.5.7.48.5", "ca.example/x")]}),
        ("freshestCRL", "ok", {"extensions": [_ext("2.5.29.46", False, None, None, raw=here)]}),
        ("freshestCRL, critical", "profile", {"extensions": [_ext("2.5.29.46", True, None, None, raw=here)]}),
        ("freshestCRL of reasons alone", "profile", {"extensions": [_ext("2.5.29.46", False, None, None, raw=alone)]}),
        ("a distribution point of reasons alone", "profile", {"extensions": [_ext("2.5.29.31", False, None, None, raw=alone)]}),
        (
            "a name relative to two CRL issuers",
            "profile",
            {"extensions": [_ext("2.5.29.31", False, None, None, raw=_points({"distributionPoint": relative, "cRLIssuer": two}))]},
        ),
        (
            "a name relative to one CRL issuer",
            "ok",
            {"extensions": [_ext("2.5.29.31", False, None, None, raw=_points({"distributionPoint": relative, "cRLIssuer": two[:1]}))]},
        ),
        ("a path length without keyCertSign", "profile", {"ca": True, "path_length": 0, "ku": "000000100", "spki": spki("rsa")}),
        ("a path length with keyCertSign", "ok", {"ca": True, "path_length": 0, "ku": "000001100", "spki": spki("rsa")}),
        ("an Ed25519 CA without keyCertSign", "profile", {"ca": True, "ku": "000000100"}),
        ("noRevAvail", "ok", {"extensions": [no_revocation]}),
        ("noRevAvail, critical", "profile", {"extensions": [_raw(none, True, "0500")]}),
        ("noRevAvail that is no NULL", "der", {"extensions": [_raw(none, False, "0101ff")]}),
        ("noRevAvail of a CA", "profile", {"ca": True, "extensions": [no_revocation]}),
        ("noRevAvail with a distribution point", "profile", {"extensions": [no_revocation, _ext("2.5.29.31", False, None, None, raw=here)]}),
        ("noRevAvail with a freshestCRL", "profile", {"extensions": [no_revocation, _ext("2.5.29.46", False, None, None, raw=here)]}),
        ("noRevAvail with a responder", "profile", {"extensions": [no_revocation, access(aia, ocsp)]}),
        ("noRevAvail with its issuer's certificate", "ok", {"extensions": [no_revocation, access(aia, issuers)]}),
        ("ocsp-nocheck", "ok", {"extensions": [_raw("1.3.6.1.5.5.7.48.1.5", False, "0500")]}),
        ("ocsp-nocheck that is no NULL", "der", {"extensions": [_raw("1.3.6.1.5.5.7.48.1.5", False, "0101ff")]}),
    ):  # fmt: skip
        assert _code(x509.read_certificate, make("leaf", "ica", "leaf", "ica", **kw)) == told, what
    read = x509.read_certificate(make("leaf", "ica", "leaf", "ica", extensions=[no_revocation]))
    assert (
        read.no_revocation
        and not x509.read_certificate(make("leaf", "ica", "leaf", "ica")).no_revocation
    )
    named = _ext("2.5.29.18", False, "GeneralNames", [("dNSName", "ca.example")])
    read = x509.read_certificate(make("leaf", "ica", "leaf", "ica", extensions=[named]))
    assert [n.value for n in read.issuer_alt_names] == ["ca.example"]


def _entry(serial: int, *extensions) -> dict:
    entry = {"userCertificate": serial, "revocationDate": _utc(NOW - datetime.timedelta(days=1))}
    if extensions:
        entry["crlEntryExtensions"] = list(extensions)
    return entry


def _idp(**fields) -> dict:
    value = _tlv(IMPLICIT, "IssuingDistributionPoint", fields)
    return {"extnID": _oid("2.5.29.28"), "critical": True, "extnValue": value}


def test_a_crl_is_held_to_its_profile_and_decides_nothing_where_it_says_what_is_not_processed():
    """§5.1.2.1 (a version that is there is v2, and extensions need it), §5.1.2.6 (no empty list), §5.2.5, §5.3 (a CRL
    with a critical entry extension that is not processed decides the status of no certificate), §5.3.2."""
    root, ica, leaf = chain()
    reason = {"extnID": _oid("2.5.29.21"), "extnValue": bytes.fromhex("0a0101")}
    date = {"extnID": _oid("2.5.29.24"), "extnValue": b"\x18\x0f20260101000000Z"}
    unknown = {"extnID": _oid("1.2.3.4"), "extnValue": b"\x05\x00"}
    hold = {"extnID": _oid("2.5.29.23"), "extnValue": bytes.fromhex("06072a8648ce380201")}
    for what, told, kw in (
        ("as it should be", "ok", {"entries": [_entry(99, reason, date)]}),
        ("a version that is not v2", "profile", {"version": 0, "number": None}),
        ("no version and extensions", "profile", {"version": None}),
        ("no version and extensions of an entry", "profile", {"version": None, "number": None, "entries": [_entry(99, reason)]}),
        ("no version and no extension", "ok", {"version": None, "number": None, "entries": [_entry(99)]}),
        ("an empty list", "profile", {"entries": []}),
        ("a number twice", "profile", {"entries": [_entry(99), _entry(99)]}),
        ("a number twice in an indirect CRL", "ok", {"entries": [_entry(99), _entry(99)], "extra": [_idp(indirectCRL=True)]}),
        ("a distribution point that says nothing", "profile", {"extra": [{"extnID": _oid("2.5.29.28"), "critical": True, "extnValue": b"\x30\x00"}]}),
        ("a distribution point of two kinds", "profile", {"extra": [_idp(onlyContainsUserCerts=True, onlyContainsCACerts=True)]}),
        ("a date of invalidity that is none", "der", {"entries": [_entry(99, date | {"extnValue": b"\x05\x00"})]}),
        ("a date of invalidity without seconds", "der", {"entries": [_entry(99, date | {"extnValue": b"\x18\x0d202601010000Z"})]}),
    ):  # fmt: skip
        assert _code(_crl, "ica", "ica", **kw) == told, what
    both = [_crl("root", "root")]

    def status(*entries, serial=7):
        ours = _crl("ica", "ica", entries=list(entries)) if entries else _crl("ica", "ica")
        target = x509.read_certificate(make("leaf", "ica", "leaf", "ica", serial=serial))
        return _verify(target, [ica], [root], revocation="required", crls=[*both, ours]).code

    assert status() == "ok" and status(_entry(7)) == "revoked" and status(_entry(8)) == "ok"
    assert status(_entry(8, unknown)) == "ok"  # what is not critical may be passed over
    # a critical extension of another certificate's entry: the CRL says nothing of this one either
    for extension in (unknown, hold):
        assert status(_entry(8, extension | {"critical": True})) == "revocation-unknown"
        assert status(_entry(7, extension | {"critical": True})) == "revocation-unknown"
    assert (
        status(_entry(8, date | {"critical": True})) == "ok"
    )  # processed: it says nothing of the status


def test_a_crl_is_signed_by_a_key_whose_certificate_says_so():
    """RFC 10007 §4, which amends §6.3.3 (f): the certificate of a CRL issuer, if it is of version 3, has a key usage with
    cRLSign. RFC 5280 asked for the bit only in a key usage that was there."""
    root = x509.read_certificate(make("root", "root", "root", "root", ca=True))
    leaf = x509.read_certificate(make("leaf", "ica", "leaf", "ica"))
    crls = [_crl("root", "root"), _crl("ica", "ica")]
    for usage, told in (
        ("000001100", "ok"),
        ("", "revocation-unknown"),
        ("000001000", "revocation-unknown"),
    ):
        ica = x509.read_certificate(
            make("ica", "root", "ica", "root", ca=True, ku=usage, spki=None)
        )
        result = _verify(leaf, [ica], [root], revocation="required", crls=crls)
        assert result.code == told, (usage, result.detail)
        assert told == "ok" or "RFC 10007" in result.detail, result.detail
    # and the same of another key of the CA that signs its CRLs
    ica = x509.read_certificate(make("ica", "root", "ica", "root", ca=True, ku="000001000"))
    other = _crl("crl", "ica")
    for usage, told in (("000000100", "ok"), ("", "revocation-unknown")):
        signer = x509.read_certificate(make("ica", "root", "crl", "root", ku=usage))
        result = _verify(
            leaf, [ica], [root], revocation="required", crls=[crls[0], other], crl_signers=[signer]
        )
        assert result.code == told, (usage, result.detail)


def test_the_reasons_that_crls_are_of_decide_a_status_between_them():
    """§6.3.3 (d) and its last paragraph: a CRL decides for the reasons of its issuingDistributionPoint and of the point
    of the certificate that it is of; the status is known when the CRLs are of every reason between them, or one of them
    lists the certificate. A CRL of the issuer that no point of the certificate names is of the point that the issuer's
    name is."""
    root, ica, _ = chain()
    both = [_crl("root", "root")]
    some, rest, one = BitString(b"\x60", 5), BitString(b"\x1f\x80", 7), BitString(b"\x40", 6)
    key, other = _at("http://crl.example/key"), _at("http://crl.example/other")

    def leaf(*points, serial=7):
        extensions = [_ext("2.5.29.31", False, None, None, raw=_points(*points))] if points else []
        return x509.read_certificate(
            make("leaf", "ica", "leaf", "ica", serial=serial, extensions=extensions)
        )

    def status(target, *crls):
        return _verify(target, [ica], [root], revocation="required", crls=[*both, *crls]).code

    plain, split = (
        leaf(),
        leaf(
            {"distributionPoint": key, "reasons": some},
            {"distributionPoint": other, "reasons": rest},
        ),
    )
    at_key, at_other = (
        _crl("ica", "ica", extra=[_idp(distributionPoint=key)]),
        _crl("ica", "ica", extra=[_idp(distributionPoint=other)]),
    )
    whole = _crl("ica", "ica")
    # a CRL that names no point is of every reason, whatever the certificate's points say
    assert status(plain, whole) == "ok" and status(split, whole) == "ok"
    # one that names a point is of that point's reasons
    assert (
        status(split, at_key) == "revocation-unknown"
        and status(split, at_other) == "revocation-unknown"
    )
    assert status(split, at_key, at_other) == "ok"
    # of the reasons that both the point and the CRL are of
    narrow = _crl("ica", "ica", extra=[_idp(distributionPoint=key, onlySomeReasons=one)])
    assert status(split, narrow, at_other) == "revocation-unknown"
    assert status(split, _crl("ica", "ica", [7], extra=[_idp(distributionPoint=key)])) == "revoked"
    assert (
        status(leaf({"distributionPoint": key}), at_key) == "ok"
    )  # a point without reasons is of all
    assert (
        status(leaf({"distributionPoint": key}), at_other) == "revocation-unknown"
    )  # another point's
    # one of some reasons alone, by its own word
    of_one, of_most = (
        _crl("ica", "ica", extra=[_idp(onlySomeReasons=bits)])
        for bits in (one, BitString(b"\x3f\x80", 7))
    )
    assert (
        status(plain, of_one) == "revocation-unknown"
        and status(plain, of_most) == "revocation-unknown"
    )
    assert status(plain, of_one, of_most) == "ok"
    assert status(plain, _crl("ica", "ica", [7], extra=[_idp(onlySomeReasons=one)])) == "revoked"
    # the point that the issuer's name is, for a CRL which no point of the certificate names
    by_name = _crl(
        "ica",
        "ica",
        extra=[_idp(distributionPoint=("fullName", [("directoryName", _name("ica"))]))],
    )
    assert (
        status(leaf({"distributionPoint": key}), by_name) == "ok" and status(plain, by_name) == "ok"
    )
    elsewhere = _crl(
        "ica", "ica", extra=[_idp(distributionPoint=("fullName", [("directoryName", _name("x"))]))]
    )
    assert status(plain, elsewhere) == "revocation-unknown"


def test_a_certificate_without_revocation_is_not_looked_up():
    """RFC 9608 §4: the step is skipped for a certificate with noRevAvail, and for one with ocsp-nocheck."""
    root, ica, _ = chain()
    crls = [_crl("root", "root")]  # of the CA above, and none of the leaf's issuer
    for extensions, told in (
        ([], "revocation-unknown"),
        ([_raw("2.5.29.56", False, "0500")], "ok"),
        ([_raw("1.3.6.1.5.5.7.48.1.5", False, "0500")], "ok"),
    ):
        leaf = x509.read_certificate(make("leaf", "ica", "leaf", "ica", extensions=extensions))
        assert _verify(leaf, [ica], [root], revocation="required", crls=crls).code == told
    # and though a CRL lists it: the CA has said that none will
    leaf = x509.read_certificate(
        make("leaf", "ica", "leaf", "ica", extensions=[_raw("2.5.29.56", False, "0500")])
    )
    assert _verify(
        leaf, [ica], [root], revocation="required", crls=[*crls, _crl("ica", "ica", [7])]
    ).valid


def test_a_key_usage_and_a_purpose_are_consistent_with_each_other():
    """§4.2.1.12: a certificate with a key usage and an extended key usage is used for a purpose that is consistent with
    both."""
    root, ica, _ = chain()
    mail = "1.3.6.1.5.5.7.3.4"

    def told(usage, purposes, purpose):
        extensions = (
            [_ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid(p) for p in purposes])]
            if purposes
            else []
        )
        leaf = x509.read_certificate(
            make("leaf", "ica", "leaf", "ica", ku=usage, extensions=extensions)
        )
        return _verify(leaf, [ica], [root], role=path.Role(purpose=purpose)).code

    assert told("100000000", [path.SERVER_AUTH], path.SERVER_AUTH) == "ok"
    assert (
        told("010000000", [path.SERVER_AUTH], path.SERVER_AUTH) == "key-usage"
    )  # nonRepudiation alone
    assert told("010000000", [path.SERVER_AUTH, mail], mail) == "ok"
    assert told("010000000", [path.CLIENT_AUTH], path.CLIENT_AUTH) == "key-usage"
    assert told("010000000", [], path.SERVER_AUTH) == "ok"  # the rule is of a certificate with both
    assert told("", [path.SERVER_AUTH], path.SERVER_AUTH) == "ok"
    assert told("010000000", [path.SERVER_AUTH], None) == "ok"


def test_a_reference_name_is_one_and_a_path_has_a_certificate_once():
    """RFC 9525 §6.3: a reference DNS name is in ASCII, by its A-labels, and has no wildcard. §6.1: a certificate is in a
    path once. RFC 9925: a certificate that says it is not signed is none that a path has."""
    for kind, value in (
        ("DNS", "*.example.com"),
        ("DNS", "b\u00fccher.example"),
        ("DNS", ""),
        ("DNS", "a..b"),
        ("DNS", "192.0.2.1"),
        ("IP", "example.com"),
        ("IP", "1.2.3"),
        ("RFC822", "nobody"),
        ("RFC822", "a@b@c"),
    ):
        try:
            path.peer_name(kind, value)
        except path.PathError as exc:
            assert exc.code == "peer-name", (kind, value)
        else:
            raise AssertionError(f"{kind} {value!r} taken for a reference name")
    assert path.peer_name("DNS", "xn--bcher-kva.example.").value == "xn--bcher-kva.example."
    assert path.peer_name("IP", "192.0.2.1").value == bytes([192, 0, 2, 1])
    assert path.peer_name("RFC822", "a@example.com").value == "a@example.com"
    root, ica, leaf = chain()
    inputs, verifier = path.Inputs(NOW), path.Verifier(PROVIDERS)
    assert path.validate((ica, leaf), root, inputs, verifier).valid
    twice = path.validate((ica, ica, leaf), root, inputs, verifier)
    assert twice.code == "no-path" and "twice" in twice.detail
    unsigned = ({"algorithm": _oid("1.3.6.1.5.5.7.6.36")}, lambda tbs: b"")
    target = x509.read_certificate(make("leaf", "ica", "leaf", "ica", signed=unsigned))
    assert _verify(target, [ica], [root]).code == "unsupported"


def _long(tag: int, body: bytes) -> bytes:
    """A TLV in DER, its length in the long form where it has to be."""
    n = len(body)
    size = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([tag]) + (bytes([n]) if n < 128 else bytes([0x80 | len(size)]) + size) + body


def test_a_number_of_any_size_is_kept_as_octets_and_compared_as_a_number():
    """Nothing of a certificate is kept, or compared, as the decimal text of a number: CPython refuses the text of one of
    more than 4300 digits, and a refusal of that kind is nobody's verdict on a certificate."""
    # a name of a form that nothing here reads (an x400Address), with an attribute type of 15,207 bits
    attribute = _long(0x30, _long(0x80, b"\x7f" + b"\xff" * 1900) + _long(0xA1, b"\x05\x00"))
    x400 = _long(0xA3, _long(0x30, b"") + _long(0x31, attribute))
    names = _long(0x30, _long(0x82, b"server.example") + x400)
    san = _ext("2.5.29.17", False, None, None, raw=names)
    cert = x509.read_certificate(make("any", "body", "x", "y", extensions=[san]))
    assert [(n.kind, n.value) for n in cert.subject_alt_names] == [
        ("dNSName", "server.example"),
        ("x400Address", x400),
    ]
    # a key of 16,384 bits, in a certificate that takes an anchor's name: compared with the anchor's as a number
    big = spki("rsa", modulus=(1 << 16383) + 1)
    root = x509.read_certificate(make("root", "root", "root", "root", ca=True))
    taken = x509.read_certificate(make("root", "root", "evil", "evil", aki=False, spki=big))
    assert path._self_signed(taken, taken.key) and not path._self_signed(taken, root.key)
    refused = _verify(taken, [], [root])
    assert refused.code == "profile" and "authorityKeyIdentifier" in refused.detail
    # and it is what a verdict is remembered by
    verifier = path.Verifier(PROVIDERS)
    alg = x509.AlgorithmId("1.2.840.113549.1.1.11", x509.NULL)
    first = verifier.check(taken.key, alg, b"message", bytes(2048))
    assert verifier.check(taken.key, alg, b"message", bytes(2048)) == first and verifier.calls == 1
    other = dataclasses.replace(
        taken.key, key=dataclasses.replace(taken.key.key, n=taken.key.key.n + 2)
    )
    verifier.check(other, alg, b"message", bytes(2048))
    assert verifier.calls == 2


def test_rsassa_pss_parameters_and_absent_ones_are_read_as_rfc_4055_asks():
    """RFC 4055 §3.1: a trailerField of 1 is recognized where it is written, though DER leaves it out; §5: the parameters
    of a PKCS #1 v1.5 signature are NULL or absent. Nothing else that is not DER is taken for them."""
    plain = pss_params()
    body = plain[2:]
    assert plain[0] == 0x30 and plain[1] == len(body) < 100

    def with_(trailer: str) -> bytes:
        more = bytes.fromhex(trailer)
        return b"\x30" + bytes([len(body) + len(more)]) + body + more

    assert x509._pss(with_("a303020101")) == x509._pss(plain) == ("sha256", 32)
    key = x509.AlgorithmId(x509.RSASSA_PSS, with_("a303020101"))
    assert x509.signature_algorithm(key) == x509.signature_algorithm(
        x509.AlgorithmId(x509.RSASSA_PSS, plain)
    )
    for trailer in ("a303020102", "a30402020001", "a303020101a303020101", "a303020101" + "0500"):
        assert _code(x509._pss, with_(trailer)) in ("der", "unsupported"), trailer
    # the default salt written, which DER leaves out as well, and which nothing says to take
    sha1 = pss_params("sha1", 20)
    assert (
        _code(x509._pss, sha1[:1] + bytes([sha1[1] + 5]) + sha1[2:] + bytes.fromhex("a203020114"))
        == "der"
    )
    # parameters that are none name no digest, and a question about them is no refusal
    for junk in (b"\x02\x01\x01", b"\x30\x03\x05\x00\x00", b""):
        assert x509.deprecated_digest(x509.AlgorithmId(x509.RSASSA_PSS, junk)) is None
        assert _code(x509.signature_algorithm, x509.AlgorithmId(x509.RSASSA_PSS, junk)) != "ok"
    assert x509.deprecated_digest(x509.AlgorithmId(x509.RSASSA_PSS, sha1)) == "sha1"
    assert x509.deprecated_digest(x509.AlgorithmId(x509.RSASSA_PSS, with_("a303020101"))) is None
    for oid_text in ("1.2.840.113549.1.1.11", "1.2.840.113549.1.1.12", "1.2.840.113549.1.1.13"):
        absent = x509.signature_algorithm(x509.AlgorithmId(oid_text, None))
        assert absent == x509.signature_algorithm(x509.AlgorithmId(oid_text, x509.NULL))
        assert (
            _code(x509.signature_algorithm, x509.AlgorithmId(oid_text, b"\x02\x01\x00"))
            == "profile"
        )


def test_what_a_certificate_says_of_other_crls_refuses_nothing_while_none_is_at_hand():
    """§6.3.3: freshestCRL, and a distribution point's cRLIssuer, say where a delta CRL or an indirect one may be found.
    Such a CRL is not combined here, so one that is at hand leaves the status unknown; that a certificate names one
    does not."""
    fresh = _raw(
        "2.5.29.46", False, _points({"distributionPoint": _at("http://c.example/d")}).hex()
    )
    point = {
        "distributionPoint": _at("http://c.example/i"),
        "cRLIssuer": [("directoryName", _name("other"))],
    }
    indirect = _raw("2.5.29.31", False, _points(point).hex())
    clean = (_crl("root", "root"), _crl("ica", "ica"))
    delta = {
        "extnID": _oid("2.5.29.27"),
        "critical": True,
        "extnValue": _tlv(IMPLICIT, "CRLNumber", 1),
    }
    for ext, beside in (
        (fresh, _crl("ica", "ica", extra=[delta])),
        (indirect, _crl("other", "other")),
    ):
        root, ica, leaf = chain(leaf_ext=[ext])
        assert _verify(leaf, [ica], [root], revocation="available").valid
        assert _verify(leaf, [ica], [root], revocation="required").code == "revocation-unknown"
        for mode in ("available", "required"):
            assert _verify(leaf, [ica], [root], revocation=mode, crls=clean).valid, mode
            got = _verify(leaf, [ica], [root], revocation=mode, crls=(*clean, beside))
            assert got.code == "revocation-unknown", mode
        revoked = (clean[0], _crl("ica", "ica", revoked=[7]))
        assert _verify(leaf, [ica], [root], revocation="available", crls=revoked).code == "revoked"
    # the point that names another issuer is none that a CRL of the certificate's issuer may be of
    root, ica, leaf = chain(leaf_ext=[indirect])
    at_point = _crl("ica", "ica", extra=[_idp(distributionPoint=_at("http://c.example/i"))])
    got = _verify(leaf, [ica], [root], revocation="required", crls=(clean[0], at_point))
    assert got.code == "revocation-unknown"
    # a CRL of another issuer that no point of the certificate names is nothing to it
    root, ica, leaf = chain(leaf_ext=[fresh])
    assert _verify(
        leaf, [ica], [root], revocation="required", crls=(*clean, _crl("other", "other"))
    ).valid


def test_what_does_not_read_is_refused_when_a_certificate_is_read_and_a_path_gives_a_verdict():
    """A name that a distribution point gives relative to the CRL's issuer is read with the certificate, as its other
    names are; and whatever a validation meets, its answer is a verdict with a code."""
    at = [{"type": Oid((2, 5, 4, 3)), "value": b"\x13\x03a@b"}]  # a PrintableString with an '@'
    point = {"distributionPoint": ("nameRelativeToCRLIssuer", at)}
    ext = _raw("2.5.29.31", False, _points(point).hex())
    assert (
        _code(x509.read_certificate, make("leaf", "root", "leaf", "root", extensions=[ext]))
        == "der"
    )
    good = [{"type": Oid((2, 5, 4, 3)), "value": _utf8("crl 1")}]
    ext = _raw(
        "2.5.29.31", False, _points({"distributionPoint": ("nameRelativeToCRLIssuer", good)}).hex()
    )
    root, ica, leaf = chain(leaf_ext=[ext])
    assert _verify(leaf, [ica], [root], revocation="available").valid
    meets = path._validate
    try:
        for code, told in (
            ("der", "profile"),
            ("unsupported", "unsupported"),
            ("profile", "profile"),
        ):

            def refuses(*_, code=code):
                raise PkixError(code, "met on the way")

            path._validate = refuses
            got = path.validate([ica, leaf], root, path.Inputs(NOW), path.Verifier(PROVIDERS))
            assert (got.valid, got.code, got.detail) == (False, told, "met on the way"), code
    finally:
        path._validate = meets
