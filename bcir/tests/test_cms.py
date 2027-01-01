"""IF-21: CMS SignedData, EnvelopedData and AuthEnvelopedData; PKCS #8, PKCS #1 and PKCS #10.

Each test states the property it holds. SignedData runs dependency-free (the oracle's Ed25519,
certificates built by `test_pkix.make`); the envelopes and the RSA and EC formats need
pyca/cryptography (absent, those tests return early). OpenSSL's own `cms`, `genpkey` and `req`
run both ways in `tools/cms/interop.py` (the CI job `cms-interop`).
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.util
import itertools
import os
import random
import tracemalloc
import types

from bcir.asn1.codec import Strictness
from bcir.asn1.schema import Later
from bcir.asn1.tags import Tag, TagClass
from bcir.asn1.tlv import Tlv, decode_one, encode_tlv
from bcir.cms import compressed, enveloped, keys, modules, signed
from bcir.cms.signed import CmsError
from bcir.crypto.intree import InTreePython
from bcir.crypto.policy import ALGORITHMS
from bcir.crypto.provider import Provider
from bcir.pkix import x509
from bcir.tests import cms_vectors as vectors
from bcir.tests.test_pkix import NOW, _crl, _ext, _oid, chain, make

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_PYCA = importlib.util.find_spec("cryptography") is not None
PROVIDERS = [InTreePython()]
CONTENT = b"a message signed by its author\n"


def _tlv(tag: int, *parts: bytes) -> bytes:
    """A TLV of less than 256 octets of contents."""
    body = b"".join(parts)
    return bytes((tag, len(body)) if len(body) < 128 else (tag, 0x81, len(body))) + body


def _signer(seed: str = "signer"):
    cert = x509.read_certificate(make(seed, seed, seed, seed, ku="110000000"))
    return cert, hashlib.sha256(seed.encode()).digest()


def _code(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except CmsError as exc:
        return exc.code
    return "ok"


def _signer_node(der: bytes):
    info = decode_one(der)
    sd = info.children[1].children[0]
    return info, sd, sd.children[-1].children[0]


def _verdict(der: bytes, **kw) -> str:
    result = signed.verify(der, PROVIDERS, **kw)
    return "ok" if result.verified else result.signers[0].code


def test_a_signed_message_verifies_attached_and_detached_and_names_its_provider():
    cert, sk = _signer()
    for detached in (False, True):
        der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), detached=detached)
        result = signed.verify(der, PROVIDERS, content=CONTENT if detached else None)
        assert result.verified, [(s.code, s.detail) for s in result.signers]
        record = result.signers[0].verified
        assert record.provider.name == "bcir-intree-python" and record.algorithm == "ed25519"
        assert result.message.content == (None if detached else CONTENT)
    assert _code(signed.verify, der, PROVIDERS) == "syntax"  # detached, and no content given


def test_syntax_only_and_verified_results_are_reported_apart():
    """`read_signed` reads a message whose signature is forged and verifies nothing; `verify`
    reports the forgery. A read never counts as a verification."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    info, sd, signer = _signer_node(der)
    sig = signer.children[-1]
    sig.content = sig.content[:-1] + bytes([sig.content[-1] ^ 1])
    forged = encode_tlv(info)
    message = signed.read_signed(forged)
    assert message.content == CONTENT and len(message.signers) == 1
    assert _verdict(forged) == "signature"


def test_every_change_to_content_attributes_or_parameters_is_detected():
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    detached = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), detached=True)
    assert _verdict(der.replace(CONTENT, b"A" + CONTENT[1:])) == "digest"
    assert _verdict(detached, content=CONTENT + b"!") == "digest"
    # a signed attribute changed (the messageDigest's first octet): the digest no longer matches
    info, sd, signer = _signer_node(der)
    attrs = next(c for c in signer.children if c.tag.cls == TagClass.CONTEXT and c.tag.number == 0)
    for attr in attrs.children:
        if attr.children[0].content == bytes.fromhex("2a864886f70d010904"):
            value = attr.children[1].children[0]
            value.content = bytes([value.content[0] ^ 1]) + value.content[1:]
    assert _verdict(encode_tlv(info)) == "digest"
    # an attribute twice (contentType), kept in DER order: refused
    import copy

    info, sd, signer = _signer_node(der)
    attrs = next(c for c in signer.children if c.tag.cls == TagClass.CONTEXT and c.tag.number == 0)
    first = next(
        i
        for i, a in enumerate(attrs.children)
        if a.children[0].content == bytes.fromhex("2a864886f70d010903")
    )
    attrs.children.insert(first, copy.deepcopy(attrs.children[first]))
    assert _verdict(encode_tlv(info)) == "attributes"
    # the signed attributes out of DER order: refused, whatever the signature says
    info, sd, signer = _signer_node(der)
    attrs = next(c for c in signer.children if c.tag.cls == TagClass.CONTEXT and c.tag.number == 0)
    attrs.children.reverse()
    assert _verdict(encode_tlv(info)) == "attributes"
    # the signer's digest algorithm changed to one digestAlgorithms does not list
    info, sd, signer = _signer_node(der)
    digest_oid = signer.children[2].children[0]
    digest_oid.content = digest_oid.content[:-1] + b"\x02"  # sha512 -> sha384
    assert _verdict(encode_tlv(info)) == "syntax"
    # the signer unknown, then signed by another key
    info, sd, signer = _signer_node(der)
    sd.children = [
        c for c in sd.children if not (c.tag.cls == TagClass.CONTEXT and c.tag.number == 0)
    ]
    stripped = encode_tlv(info)
    assert _verdict(stripped) == "unknown-signer"
    impostor = x509.read_certificate(make("signer", "signer", "other", "other", ku="110000000"))
    assert _verdict(stripped, certificates=[impostor]) == "signature"
    assert _verdict(stripped, certificates=[cert]) == "ok"
    unrelated = x509.read_certificate(
        make("someone", "elsewhere", "other", "other", ku="110000000")
    )
    assert _verdict(stripped, certificates=[unrelated]) == "unknown-signer"
    # the eContentType changed: the contentType attribute no longer names it
    info, sd, signer = _signer_node(der)
    ctype = sd.children[2].children[0]
    ctype.content = ctype.content[:-1] + b"\x02"  # id-data -> id-signedData
    assert _verdict(encode_tlv(info)) == "attributes"
    # a SignerInfo whose version is not its identifier's
    info, sd, signer = _signer_node(der)
    signer.children[0].content = b"\x03"
    assert _verdict(encode_tlv(info)) == "syntax"
    # content offered for a message that carries its own
    assert _code(signed.verify, der, PROVIDERS, content=CONTENT) == "syntax"


def _changed(der: bytes, change) -> bytes:
    """The message with its SignedData as `change` leaves the value: what a signer signs is its own attributes alone."""
    info = modules.type_(modules.CMS, "ContentInfo").decode(
        decode_one(der), strictness=Strictness.DER
    )
    data = modules.type_(modules.CMS, "SignedData").decode(
        decode_one(bytes(info["content"])), strictness=Strictness.DER
    )
    change(data)
    body = signed.encode(modules.CMS, "SignedData", data)
    return signed.encode(modules.CMS, "ContentInfo", {**info, "content": body})


def test_a_signer_is_found_by_either_identifier_among_many_certificates():
    """§5.3: a signer names its certificate by the issuer and the serial number, or by the subject's key identifier (and is
    then of version 3). Certificates with the same serial number, or the same issuer, are not the signer's."""
    cert, sk = _signer()
    others = [
        _signer("another")[0],
        x509.read_certificate(make("x", "signer", "x", "signer", serial=8)),
    ]
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), extra_certificates=others)

    def by(identifier, version=3):
        def change(data):
            data["version"] = 3
            sid = ("subjectKeyIdentifier", identifier)
            data["signerInfos"][0] |= {"version": version, "sid": sid}
            data["certificates"].reverse()

        return _changed(der, change)

    for message in (der, _changed(der, lambda data: data["certificates"].reverse())):
        result = signed.verify(message, PROVIDERS)
        assert result.verified and result.signers[0].certificate == cert
    result = signed.verify(by(cert.subject_key_id), PROVIDERS)
    assert result.verified and result.signers[0].certificate == cert
    assert _verdict(by(others[0].subject_key_id)) == "signature"  # another's key
    assert _verdict(by(b"nobody's")) == "unknown-signer"
    assert _verdict(by(cert.subject_key_id, 1)) == "syntax"

    def named(issuer, serial):
        sid = {"issuer": signed.issuer_and_serial(issuer)[1]["issuer"], "serialNumber": serial}
        return _changed(der, lambda data: data["signerInfos"][0]["sid"][1].update(sid))

    assert _verdict(named(others[0], 7)) == "signature"  # another issuer's certificate
    assert _verdict(named(others[1], 8)) == "signature"  # the one that the signer has issued
    assert _verdict(named(cert, 9)) == "unknown-signer"


def test_a_content_is_digested_once_and_a_message_has_a_bound_of_signers():
    """A signer's work is its own attributes: the content's digest is one for all of a digest algorithm, and each signer's
    certificate is looked up, not looked for. A message of more than 256 signers is refused before any is verified."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())

    def of(count):
        return _changed(der, lambda data: data.update(signerInfos=data["signerInfos"] * count))

    digested, new = [], hashlib.new
    signed.hashlib = types.SimpleNamespace(
        new=lambda name, data: digested.append(name) or new(name, data)
    )
    try:
        result = signed.verify(of(3), PROVIDERS)
    finally:
        signed.hashlib = hashlib
    assert result.verified and len(result.signers) == 3 and digested == ["sha512"]
    assert len(signed.read_signed(of(signed.MAX_SIGNERS)).signers) == signed.MAX_SIGNERS == 256
    try:
        signed.read_signed(of(257))
    except CmsError as exc:
        assert exc.code == "syntax" and "257 signers is past the bound 256" in str(exc)
    else:
        raise AssertionError("257 signers read")


def _resigned(
    der: bytes,
    sk,
    change,
    name="ed25519",
    provider=PROVIDERS[0],
    digest=None,
    algorithm=None,
    protect=True,
) -> bytes:
    """The message with its one signer's attributes as `change` leaves the list, signed again with the key; with `digest`,
    the signer's digest algorithm is that one, and with `algorithm` its signature algorithm. The attribute that names the
    two (RFC 6211) names them as they then are, as a signer who uses them writes it, unless `protect` is off."""

    def signer(data):
        info = data["signerInfos"][0]
        attributes = list(info["signedAttrs"])
        change(attributes)
        if digest is not None:
            info["digestAlgorithm"] = {"algorithm": signed.oid_of(signed.DIGEST_OIDS[digest])}
            data["digestAlgorithms"] = [info["digestAlgorithm"]]
        if algorithm is not None:
            info["signatureAlgorithm"] = algorithm
        for attribute in attributes if protect else ():
            if signed.oid(attribute["attrType"]) == signed.ALGORITHM_PROTECTION:
                both = info["digestAlgorithm"], info["signatureAlgorithm"]
                attribute["attrValues"] = [signed._protection(*both)]
        body = signed.encode(modules.CMS, "SignedAttributes", attributes)
        info["signedAttrs"] = modules.type_(modules.CMS, "SignedAttributes").decode(
            decode_one(body), strictness=Strictness.DER
        )
        info["signature"] = provider.sign(name, sk, body)

    return _changed(der, signer)


def _attribute(kind: str, *values: bytes) -> dict:
    return {"attrType": signed.oid_of(kind), "attrValues": list(values)}


def test_every_certificate_that_a_signer_may_mean_is_tried():
    """RFC 8551 §2.6: key identifiers need not be unique, so the signature is refused only when none of the certificates
    under the signer's verifies it; of those that share one, 16 are tried."""
    _, sk = _signer()
    shared = {"ski": False, "extensions": [_ext("2.5.29.14", False, "KeyIdentifier", b"shared")]}
    under = lambda seed, **kw: x509.read_certificate(  # noqa: E731
        make(seed, seed, seed, seed, ku="110000000", **shared, **kw)
    )
    cert, others = under("signer"), [under(f"other {i}") for i in range(16)]
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())

    def by_key(data):
        data.pop("certificates")
        sid = ("subjectKeyIdentifier", b"shared")
        data["signerInfos"][0] |= {"version": 3, "sid": sid}

    message, verified = _changed(der, by_key), []
    provider = InTreePython()
    plain = provider.verify
    provider.verify = lambda *args, **kw: verified.append(args[1]) or plain(*args, **kw)
    for count, told in ((0, "ok"), (3, "ok"), (15, "ok"), (16, "signature")):
        verified.clear()
        result = signed.verify(message, [provider], certificates=[*others[:count], cert])
        assert result.signers[0].code == told and len(verified) == min(count + 1, 16), count
        assert (result.signers[0].certificate == cert) is (told == "ok")
    # each certificate once, however often it is given; and the first that verifies is the last that is asked
    verified.clear()
    assert signed.verify(message, [provider], certificates=[*others[:2] * 9, cert]).verified
    assert len(verified) == 3
    verified.clear()
    assert signed.verify(message, [provider], certificates=[cert, *others]).verified
    assert len(verified) == 1
    # of several that fail, the one that came farthest says why
    other_use = x509.read_certificate(make("use", "use", "use", "use", ku="000000100", **shared))
    for order in ([other_use, others[0]], [others[0], other_use]):
        assert _verdict(message, certificates=order) == "signature"
    assert _verdict(message, certificates=[other_use]) == "usage"


def test_a_signing_certificate_attribute_says_which_certificate_it_is():
    """RFC 5035 §5.4, RFC 2634: the first entry has the hash of the signer's certificate, in SHA-1 or the one that it names,
    SHA-256 unless it does. A certificate with the same names, number and key is still another one."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    twin = x509.read_certificate(make("signer", "signer", "signer", "signer", ku="100000000"))
    assert twin.serial == cert.serial and twin.key == cert.key and twin.der != cert.der

    def one(digest: str, of=cert, named: str | None = None) -> dict:
        entry = {"certHash": hashlib.new(digest, of.der).digest()}
        if named is not None:
            entry["hashAlgorithm"] = {"algorithm": signed.oid_of(named)}
        return entry

    def with_(*entries, kind=signed.SIGNING_CERTIFICATE_V2, name="SigningCertificateV2") -> bytes:
        value = signed.encode(modules.ESS, name, {"certs": list(entries)})
        return _resigned(der, sk, lambda attributes: attributes.append(_attribute(kind, value)))

    v1 = {"kind": signed.SIGNING_CERTIFICATE, "name": "SigningCertificate"}
    sha512, md5 = signed.DIGEST_OIDS["sha512"], "1.2.840.113549.2.5"
    for told, message in (
        ("ok", with_(one("sha256"))),
        ("ok", with_(one("sha512", named=sha512))),
        ("ok", with_(one("sha256"), one("sha256", of=twin))),  # the first is the signer's
        ("ok", with_(one("sha1"), **v1)),
        ("signature", with_(one("sha256", of=twin))),
        ("signature", with_(one("sha256", of=twin), one("sha256"))),
        ("signature", with_(one("sha512"))),  # which is said to be SHA-256
        ("signature", with_(one("sha256"), **v1)),
        ("signature", with_(one("sha1", of=twin), **v1)),
        ("unsupported", with_(one("md5", named=md5))),
        ("attributes", with_()),
        ("attributes", with_(**v1)),
    ):
        assert _verdict(message) == told
    # where both are there, each is held to
    entries = {signed.SIGNING_CERTIFICATE: "sha1", signed.SIGNING_CERTIFICATE_V2: "sha256"}
    names = {signed.SIGNING_CERTIFICATE: "SigningCertificate"}
    for first, second in itertools.product((cert, twin), repeat=2):
        both = [
            _attribute(
                kind,
                signed.encode(
                    modules.ESS,
                    names.get(kind, "SigningCertificateV2"),
                    {"certs": [one(entries[kind], of=of)]},
                ),
            )
            for kind, of in zip(entries, (first, second), strict=True)
        ]
        message = _resigned(der, sk, lambda attributes, both=both: attributes.extend(both))
        assert _verdict(message) == ("ok" if first == second == cert else "signature")
    # of two certificates that fit the signer's identifier, and its signature, it says which one is meant
    for of in (cert, twin):
        for order in ([cert, twin], [twin, cert]):
            result = signed.verify(with_(one("sha256", of=of)), PROVIDERS, certificates=order)
            assert result.verified and result.signers[0].certificate == of


def test_a_certificate_signs_where_its_key_is_for_signatures():
    """RFC 8550 §4.4.2, §4.4.4: digitalSignature or nonRepudiation where there is a key usage, and the purpose asked for, or
    any, where there is an extended one."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    bare = _changed(der, lambda data: data.pop("certificates"))
    email, server = "1.3.6.1.5.5.7.3.4", "1.3.6.1.5.5.7.3.1"

    def told(purpose=None, extended=(), **kw) -> str:
        extensions = []
        if extended:
            kinds = [_oid(kind) for kind in extended]
            extensions = [_ext("2.5.29.37", False, "ExtKeyUsageSyntax", kinds)]
        other = make("signer", "signer", "signer", "signer", extensions=extensions, **kw)
        return _verdict(bare, certificates=[x509.read_certificate(other)], purpose=purpose)

    for usage, verdict in (
        ("100000000", "ok"),  # digitalSignature
        ("010000000", "ok"),  # nonRepudiation
        ("", "ok"),  # no key usage: for both
        ("000000100", "usage"),  # cRLSign
    ):
        assert told(ku=usage) == verdict, usage
    assert told(ca=True) == "usage"  # keyCertSign and cRLSign
    for extended, verdict in (
        ((), "ok"),
        ((email,), "ok"),
        ((server, email), "ok"),
        (("2.5.29.37.0",), "ok"),  # any
        ((server,), "usage"),
    ):
        assert told(email, extended) == verdict, extended
        assert told(None, extended) == "ok", extended
    issuer = x509.read_certificate(make("signer", "signer", "signer", "signer", ca=True))
    assert _code(signed.sign, CONTENT, issuer, sk, "ed25519", InTreePython()) == "usage"


def test_a_key_for_rsassa_pss_signs_and_is_held_to_nothing_else():
    """RFC 4055 §1.2, §3.3: under a certificate for RSASSA-PSS, nothing by RSASSA-PKCS1-v1_5 is written or taken, by whichever
    of its two names; under one with parameters, no other digest; nor is a key transported to such a key."""
    if not _PYCA:
        return
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from bcir.cms import enveloped
    from bcir.hosted.crypto.openssl import OpenSSL
    from bcir.tests.test_pkix import _name, algorithm_id, pss_params, spki

    pair, p = rsa.generate_private_key(public_exponent=65537, key_size=2048), OpenSSL()
    form = (serialization.Encoding.DER, serialization.PrivateFormat.PKCS8)
    private = keys.read_pkcs8(pair.private_bytes(*form, serialization.NoEncryption())).key
    n = pair.public_key().public_numbers().n
    kinds = {
        "any": spki("rsa", None, n),
        "pss": spki("rsa-pss", None, n),
        "pss-sha256": spki("rsa-pss", pss_params("sha256", 32), n),
        "pss-sha384": spki("rsa-pss", pss_params("sha384", 48), n),
        "pss-longer-salt": spki("rsa-pss", pss_params("sha256", 33), n),  # than a digest is
    }
    certs = {
        kind: x509.read_certificate(make("signer", "signer", "signer", "signer", spki=key))
        for kind, key in kinds.items()
    }
    bare = lambda data: data.pop("certificates")  # noqa: E731
    encryption = {"algorithm": signed.oid_of(x509.RSA_ENCRYPTION), "parameters": x509.NULL}
    fits = {
        "rsa-pkcs1-sha256": {"any"},
        "rsa-pss-sha256": {"any", "pss", "pss-sha256"},
        "rsa-pss-sha384": {"any", "pss", "pss-sha384"},
    }
    for name, able in fits.items():
        der = signed.sign(CONTENT, certs["any"], private, name, p)
        messages = [_changed(der, bare)]
        if name == "rsa-pkcs1-sha256":  # the same signature by its other name (RFC 3370 §3.2)
            as_they_are = lambda attributes: None  # noqa: E731
            messages.append(
                _resigned(messages[0], private, as_they_are, name, p, algorithm=encryption)
            )
        for kind, cert in certs.items():
            told = "ok" if kind in able else "usage"
            assert _code(signed.sign, CONTENT, cert, private, name, p) == told, (name, kind)
            for message in messages:
                result = signed.verify(message, [p], certificates=[cert])
                told = "ok" if kind in able else "syntax"
                assert result.signers[0].code == told, (name, kind, result.signers[0])
            algorithm = signed._algorithm_id(name)
            request = keys.make_request(_name("x"), kinds[kind], private, name, p, algorithm)
            assert keys.read_request(request, [p]).code == told, (name, kind)
    for kind, key in kinds.items():  # and where its key usage has keyEncipherment too
        cert = make("signer", "signer", "signer", "signer", spki=key, ku="101")
        to = [enveloped.KeyTransport(x509.read_certificate(cert))]
        told = "ok" if kind == "any" else "recipient"
        assert _code(enveloped.make, CONTENT, to, p, cipher="aes-128-gcm") == told, kind


def test_a_signing_time_is_written_in_its_century():
    """§11.3: a UTCTime, whose year has two digits, from 1950 to 2049, and a GeneralizedTime before and after."""
    cert, sk = _signer()
    for year, kind in ((1949, 0x18), (1950, 0x17), (1999, 0x17), (2049, 0x17), (2050, 0x18)):
        zone = datetime.timezone(datetime.timedelta(hours=2))
        for when in (
            datetime.datetime(year, 2, 3, 4, 5, 6, tzinfo=datetime.UTC),
            datetime.datetime(year, 2, 3, 6, 5, 6, tzinfo=zone),
        ):
            der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), signing_time=when)
            signer = signed.verify(der, PROVIDERS).message.signers[0]
            assert signer.signing_time == when, year
            value = signer.attributes[signed.SIGNING_TIME][0]
            text = f"{year if kind == 0x18 else year % 100:02}0203040506Z".encode()
            assert value == bytes((kind, len(text))) + text, value
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    assert signed.read_signed(der).signers[0].signing_time is None
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), signing_time=NOW)
    for tag, text in (
        (0x17, b"2602030405Z"),
        (0x17, b"260203040506"),
        (0x17, b"260203040506+0200"),
        (0x17, b"260230040506Z"),
        (0x18, b"20260203040506.5Z"),
        (0x18, b"202602030405Z"),
        (0x04, b"260203040506Z"),
    ):
        info, _, signer = _signer_node(der)
        for attribute in signer.children[3].children:
            if attribute.children[0].content == bytes.fromhex("2a864886f70d010905"):
                attribute.children[1].children = [decode_one(bytes((tag, len(text))) + text)]
        told = "syntax" if tag == 0x04 else "attributes"  # an OCTET STRING is no Time at all
        assert _verdict(encode_tlv(info)) == told, text


def test_the_attributes_that_have_one_value_are_signed_and_have_one():
    """§11.1 to §11.4, RFC 8551 §2.5: of contentType, messageDigest, signingTime and the like there is one value, and none
    outside the signature; a countersignature is never signed; what anybody else defines may have any number."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    time, null = bytes.fromhex("170d3236303130313030303030305a"), b"\x05\x00"
    one_value = {**signed._SIGNED_ALONE, signed.SIGNING_TIME: "signingTime"}
    for kind in one_value:
        if kind in (signed.CONTENT_TYPE, signed.MESSAGE_DIGEST):
            more = lambda attributes, kind=kind: next(  # noqa: E731
                a for a in attributes if signed.oid(a["attrType"]) == kind
            )["attrValues"].append(null)
        else:
            more = lambda attributes, kind=kind: attributes.append(  # noqa: E731
                _attribute(kind, time, null)
            )
        assert _verdict(_resigned(der, sk, more)) == "attributes", one_value[kind]
        outside = lambda data, kind=kind: data["signerInfos"][0].update(  # noqa: E731
            unsignedAttrs=[_attribute(kind, time)]
        )
        assert _verdict(_changed(der, outside)) == "attributes", one_value[kind]
    counter = _attribute(signed.COUNTERSIGNATURE, null)
    assert _verdict(_resigned(der, sk, lambda a: a.append(counter))) == "attributes"
    free = _attribute("1.2.3.4", null, time)
    assert _verdict(_resigned(der, sk, lambda a: a.append(free))) == "ok"
    message = _changed(
        der, lambda d: d["signerInfos"][0].update(unsignedAttrs=[counter, free, free])
    )
    result = signed.verify(message, PROVIDERS)
    assert result.verified and result.message.signers[0].unsigned["1.2.3.4"] == [null, time] * 2
    missing = lambda attributes: attributes.pop()  # noqa: E731
    assert _verdict(_resigned(der, sk, missing)) == "attributes"  # contentType or messageDigest
    bare = lambda data: data["signerInfos"][0].pop("signedAttrs")  # noqa: E731
    assert (
        _verdict(_changed(der, bare)) == "signature"
    )  # over the content itself, which was not signed


def test_a_message_brings_the_revocation_lists_of_its_signers():
    """RFC 8550 §2.1, §4.1: a CRL of the message counts as one given; one that was in force when the message was made, and
    is not now, says nothing; one that cannot be read, or of another kind, harms nobody."""
    root, ica, leaf = chain(ku="110000000")
    der = signed.sign(
        CONTENT,
        leaf,
        hashlib.sha256(b"leaf").digest(),
        "ed25519",
        InTreePython(),
        extra_certificates=[ica],
    )

    def told(*crls, raw=(), **kw) -> str:
        def change(data):
            body = [signed._pkix_value("CertificateList", crl.der) for crl in crls]
            data["crls"] = [("crl", crl) for crl in body]

        message = _changed(der, change) if crls else der
        if raw:
            info, sd, _ = _signer_node(message)
            held = next(
                c for c in sd.children if (c.tag.cls, c.tag.number) == (TagClass.CONTEXT, 1)
            )
            held.children += [decode_one(bytes.fromhex(r)) for r in raw]
            message = encode_tlv(info)
        kw = {"anchors": [root], "when": NOW, **kw}
        result = signed.verify(message, PROVIDERS, **kw).signers[0]
        return result.path.code if result.code == "path" else result.code

    clean = (_crl("root", "root"), _crl("ica", "ica"))
    revoked = _crl("ica", "ica", revoked=[7])
    day = datetime.timedelta(days=1)
    old = _crl("ica", "ica", revoked=[7], this=NOW - 3 * day, next_=NOW - 2 * day)
    coming = _crl("ica", "ica", revoked=[7], this=NOW + day, next_=NOW + 2 * day)
    assert told() == told(*clean) == told(*clean, revocation="required") == "ok"
    assert told(revocation="required") == "revocation-unknown"
    assert told(revoked) == told(clean[0], revoked, revocation="required") == "revoked"
    assert told(crls=(revoked,)) == "revoked"
    assert told(revoked, revocation="none") == "ok"
    for useless in (old, coming):
        assert told(useless) == "ok", useless.this_update
        assert told(clean[0], useless, revocation="required") == "revocation-unknown"
    # no CRL at all, one of another kind ([1]), and one of a version yet to come
    assert told(*clean, raw=("3000", "a1020500", "300530030201 09".replace(" ", ""))) == "ok"


def test_a_message_may_hold_certificates_and_lists_alone():
    """§5.2, RFC 8551 §3.8: such a SignedData has no signer and no content, and verifies nothing."""
    root, ica, leaf = chain()
    crl = _crl("ica", "ica", revoked=[9])
    der = signed.certificates_only([leaf, ica, root], crls=[crl])
    result = signed.verify(der, PROVIDERS)
    assert not result.verified and result.signers == [] and result.message.content is None
    assert {c.der for c in result.message.certificates} == {root.der, ica.der, leaf.der}
    assert result.message.crls == [crl.der] and result.message.certificate_problems == []
    assert signed.read_signed(signed.certificates_only([], crls=[crl])).crls == [crl.der]
    assert signed.read_signed(signed.certificates_only([leaf])).crls == []
    assert _code(signed.certificates_only, []) == "syntax"
    content = lambda data: data["encapContentInfo"].update(eContent=b"signed by nobody")  # noqa: E731
    assert _code(signed.read_signed, _changed(der, content)) == "syntax"
    kind = lambda data: data["encapContentInfo"].update(eContentType=signed.oid_of("1.2.3"))  # noqa: E731
    assert _code(signed.read_signed, _changed(der, kind)) == "syntax"


def test_what_a_message_has_beside_its_signers_certificate_harms_nobody():
    """§10.2.2, RFC 8550 §2.2.1: certificates of PKCS #6, attribute certificates and those of another kind are passed over;
    an X.509 certificate that cannot be read is reported and passed over."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())

    def beside(*others: str):
        info, sd, _ = _signer_node(der)
        held = next(c for c in sd.children if (c.tag.cls, c.tag.number) == (TagClass.CONTEXT, 0))
        held.children = [decode_one(bytes.fromhex(o)) for o in others] + held.children
        return signed.verify(encode_tlv(info), PROVIDERS)

    result = beside("a0020500", "a1020500", "a2023000", "a30406022a03", "a7020500")
    assert result.verified and result.message.certificate_problems == []
    result = beside("3000", "3003020101")
    assert result.verified and len(result.message.certificate_problems) == 2
    assert [c.der for c in result.message.certificates] == [cert.der]


def test_the_versions_of_the_syntax_are_held():
    """§5.1, §5.3: a SignedData of version 1, 3, 4 or 5; a SignerInfo in a version yet to come is that signer's alone, and
    one that has no version is none."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    for version in range(7):
        told = "ok" if version in (1, 3, 4, 5) else "unsupported"
        message = _changed(der, lambda data, v=version: data.update(version=v))
        assert _code(signed.verify, message, PROVIDERS) == told, version
    info, sd, _ = _signer_node(der)
    ours = sd.children[-1].children
    for other, told in (("3003020104", "unsupported"), ("300602010204012a", "unsupported")):
        sd.children[-1].children = [decode_one(bytes.fromhex(other)), *ours]
        result = signed.verify(encode_tlv(info), PROVIDERS)
        assert [s.code for s in result.signers] == [told, "ok"] and not result.verified
    for broken in ("3000", "3003020101", "30020500"):
        sd.children[-1].children = [decode_one(bytes.fromhex(broken)), *ours]
        assert _code(signed.read_signed, encode_tlv(info)) == "syntax", broken


def test_only_cms_errors_leave_the_readers():
    """Whatever octets a message has, what is wrong with it is told in a `CmsError`: not in the certificate reader's words,
    nor in those of ASN.1 for what stands inside an open type."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), signing_time=NOW)
    info, sd, signer = _signer_node(der)
    signer.children[1].children[0].children[0].children = []  # an issuer with an empty RDN
    assert _code(signed.read_signed, encode_tlv(info)) == "syntax"
    # a value of an attribute in BER: an INTEGER with a length of two octets
    info, sd, signer = _signer_node(der)
    attributes = signer.children[3].children
    attributes.append(decode_one(bytes.fromhex("300b06032a03043104300202 00".replace(" ", ""))))
    assert _verdict(encode_tlv(info)) == "attributes"
    # signed attributes without one of the two that are always there (§5.3)
    for missing in (signed.CONTENT_TYPE, signed.MESSAGE_DIGEST):

        def without(attributes, missing=missing):
            attributes[:] = [a for a in attributes if signed.oid(a["attrType"]) != missing]

        assert _verdict(_resigned(der, sk, without)) == "attributes", missing
    draw = random.Random(24)
    messages = [der, signed.certificates_only([cert]), compressed.compress(CONTENT)]
    messages += [vectors.octets(row[-1]) for row in vectors.ENVELOPES]
    whom = enveloped.Kek(*vectors.KEK)
    readers = (
        lambda m: signed.verify(m, PROVIDERS, anchors=[cert], when=NOW),
        lambda m: enveloped.open_message(m, whom, PROVIDERS),
        compressed.decompress,
    )
    told = set()
    for _ in range(300):
        message = bytearray(draw.choice(messages))
        for _ in range(draw.choice((1, 1, 2, 3))):
            at = draw.randrange(len(message))
            message[at : at + draw.randrange(2)] = draw.randbytes(draw.randrange(1, 3))
        for reader in readers:
            told.add(_code(reader, bytes(message)))
    assert {"syntax", "ok", "unsupported"} <= told, told


def test_compressed_content_is_one_stream_within_the_bound():
    """RFC 3274: zlib without parameters, in version 0; the stream is whole, and what comes out of it is bounded."""
    assert compressed.decompress(vectors.octets(vectors.COMPRESSED)).content == b"hello from bc"
    for content in (b"", CONTENT, bytes(1 << 20)):
        read = compressed.decompress(compressed.compress(content, "1.2.3"))
        assert (read.content, read.content_type) == (content, "1.2.3")

    def told(change) -> str:
        info = signed.decode(
            modules.CMS, "ContentInfo", compressed.compress(CONTENT), "", strict=True
        )
        data = signed.decode(
            modules.COMPRESSED, "CompressedData", info[1]["content"], "", strict=True
        )[1]
        change(data)
        body = signed.encode(modules.COMPRESSED, "CompressedData", data)
        return _code(
            compressed.decompress,
            signed.encode(modules.CMS, "ContentInfo", {**info[1], "content": body}),
        )

    algorithm = lambda **kw: lambda data: data["compressionAlgorithm"].update(**kw)  # noqa: E731
    stream = lambda change: (
        lambda data: data["encapContentInfo"].update(  # noqa: E731
            eContent=change(bytes(data["encapContentInfo"]["eContent"]))
        )
    )
    for verdict, change in (
        ("ok", lambda data: None),
        ("ok", algorithm(parameters=x509.NULL)),
        ("syntax", algorithm(parameters=b"\x02\x01\x01")),
        ("unsupported", algorithm(algorithm=signed.oid_of("1.2.3"))),
        ("unsupported", lambda data: data.update(version=2)),
        ("unsupported", lambda data: data["encapContentInfo"].pop("eContent")),
        ("syntax", stream(lambda octets: octets[:-1])),
        ("syntax", stream(lambda octets: octets[:-1] + bytes((octets[-1] ^ 1,)))),
        ("syntax", stream(lambda octets: octets + b"\0")),
        ("syntax", stream(lambda octets: b"")),
        ("syntax", stream(lambda octets: CONTENT)),
    ):
        assert told(change) == verdict
    assert _code(compressed.decompress, signed.certificates_only([_signer()[0]])) == "syntax"
    info = signed.decode(modules.CMS, "ContentInfo", compressed.compress(CONTENT), "", strict=True)
    other = {**info[1], "contentType": signed.oid_of("1.2.3")}
    other = signed.encode(modules.CMS, "ContentInfo", other)
    assert _code(compressed.decompress, other) == "syntax"  # what is in it goes by the type
    whole, compressed.MAX_MESSAGE = compressed.MAX_MESSAGE, 1000
    try:
        assert _code(compressed.decompress, compressed.compress(bytes(1000))) == "ok"
        assert _code(compressed.decompress, compressed.compress(bytes(1001))) == "syntax"
        bomb = compressed.compress(bytes(1 << 24))
        tracemalloc.start()
        assert _code(compressed.decompress, bomb) == "syntax"
        assert tracemalloc.get_traced_memory()[1] < 1 << 22  # it is never there in full
    finally:
        tracemalloc.stop()
        compressed.MAX_MESSAGE = whole


def test_the_path_of_a_signer_is_for_the_purpose_and_looked_for_once():
    """RFC 8550 §4.4.4 goes for a chain: an issuer that is for other purposes alone issues none for mail. Signers of one
    certificate have one path."""
    email, server = "1.3.6.1.5.5.7.3.4", "1.3.6.1.5.5.7.3.1"

    class Counted(InTreePython):
        asked = 0

        def verify(self, *args, **kw):
            type(self).asked += 1
            return super().verify(*args, **kw)

    for kinds, told in (((email,), "ok"), ((server, email), "ok"), ((server,), "path"), ((), "ok")):
        given = [_ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid(k) for k in kinds])]
        root, ica, leaf = chain(ica_ext=given if kinds else [])
        sk = hashlib.sha256(b"leaf").digest()
        der = signed.sign(CONTENT, leaf, sk, "ed25519", InTreePython())
        path = {"anchors": [root], "intermediates": [ica], "when": NOW}
        assert _verdict(der, **path) == "ok", kinds
        assert _verdict(der, purpose=email, **path) == told, kinds
    three = _changed(der, lambda data: data.update(signerInfos=data["signerInfos"] * 3))
    result = signed.verify(three, [Counted()], **path)
    assert result.verified and len(result.signers) == 3
    assert Counted.asked == 3 + 2  # each signer's, and the leaf's and its issuer's


def test_a_signers_path_is_checked_and_an_algorithm_not_supported_refused():
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    result = signed.verify(der, PROVIDERS, anchors=[])
    assert result.signers[0].code == "path" and not result.verified  # no anchor: no path
    other_root = x509.read_certificate(make("root", "root", "root", "root", ca=True))
    assert signed.verify(der, PROVIDERS, anchors=[other_root]).signers[0].code == "path"
    # and so is a signer whose key is of a kind that is not implemented here
    ed448 = make(
        "signer", "signer", "signer", "signer", ku="110000000", key_oid=_oid("1.3.101.113")
    )
    bare = _changed(der, lambda data: data.pop("certificates"))
    assert _verdict(bare, certificates=[x509.read_certificate(ed448)]) == "unsupported"
    # an unsupported signature algorithm is refused by name
    ed448 = {"algorithm": _oid("1.3.101.113")}
    assert _verdict(_resigned(der, sk, lambda attributes: None, algorithm=ed448)) == "unsupported"


class _Names(Provider):
    """A provider that names every algorithm and has none: for what is refused before the first of them runs."""

    def algorithms(self) -> frozenset:
        return frozenset(ALGORITHMS)


def test_content_of_another_type_than_data_has_its_type_signed():
    """§5.3: signed attributes are there unless the content is of the type id-data, whose octets may be signed as they are;
    §5.1: the version tells the two apart."""
    cert, sk = _signer()

    def plainly(data):
        data["signerInfos"][0].pop("signedAttrs")
        data["signerInfos"][0]["signature"] = InTreePython().sign("ed25519", sk, CONTENT)

    for kind, version, told in ((signed.ID_DATA, 1, "ok"), ("1.2.3", 3, "attributes")):
        der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython(), content_type=kind)
        assert signed.read_signed(der).version == version and _verdict(der) == "ok"
        assert _verdict(_changed(der, plainly)) == told, kind


def test_who_is_named_in_the_way_of_a_later_version_is_nobody_whom_this_one_knows():
    """RFC 5911 leaves room for more alternatives where a signer, a recipient and a certificate stand, and a decoder
    signals no error at one (X.680 6). It is not taken for a key identifier, though a certificate has its octets for
    one: who is named so is not found, and the message's other signers are judged as ever. A certificate of another
    format is passed over."""
    unknown = Tag(TagClass.CONTEXT, 5)
    octets = b"\x85\x03who"
    ski = _ext("2.5.29.14", False, "KeyIdentifier", octets)
    names = ("signer",) * 4
    cert = x509.read_certificate(make(*names, ku="110000000", ski=False, extensions=[ski]))
    sk = _signer()[1]
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    for version, sid, verdict in (
        (3, Tlv(Tag(TagClass.CONTEXT, 0), octets), "ok"),  # the key identifier itself
        (3, Tlv(unknown, b"who"), "unknown-signer"),
        (4, Tlv(unknown, b"who"), "unsupported"),  # of a version that this one does not implement
    ):
        info, sd, signer = _signer_node(der)
        signer.children[0].content, signer.children[1] = bytes([version]), sid
        assert _verdict(encode_tlv(info)) == verdict, (version, sid)
    info, sd, signer = _signer_node(der)
    first = decode_one(encode_tlv(signer))
    first.children[1] = Tlv(unknown, b"who")
    sd.children[-1].children = sorted((first, signer), key=encode_tlv)
    certificates = next(c for c in sd.children if c.tag.cls == TagClass.CONTEXT)
    certificates.children.append(Tlv(Tag(TagClass.CONTEXT, 9), b"a format"))
    result = signed.verify(encode_tlv(info), PROVIDERS)
    assert not result.verified
    assert sorted(s.code for s in result.signers) == ["ok", "unknown-signer"]
    assert len(result.message.certificates) == 1

    wrapped = {"algorithm": _oid("1.2.3")}  # by an algorithm that nobody has: found, and not opened
    transport = {"version": 2, "keyEncryptionAlgorithm": wrapped, "encryptedKey": b"key"}
    aes = {"algorithm": _oid("2.16.840.1.101.3.4.1.42"), "parameters": b"\x04\x10" + bytes(16)}
    content = {"contentType": _oid(signed.ID_DATA), "contentEncryptionAlgorithm": aes}
    content["encryptedContent"] = b"none"
    for recipient, code in (
        (("ktri", {**transport, "rid": ("subjectKeyIdentifier", octets)}), "unsupported"),
        (("ktri", {**transport, "rid": (Later("DER", unknown), octets)}), "recipient"),
        ((Later("DER", unknown), octets), "recipient"),
    ):  # fmt: skip
        env = {"version": 2, "recipientInfos": [recipient], "encryptedContentInfo": content}
        body = signed.encode(modules.CMS, "EnvelopedData", env)
        info = {"contentType": _oid(enveloped.ID_ENVELOPED_DATA), "content": body}
        message = signed.encode(modules.CMS, "ContentInfo", info)
        opened = _code(
            enveloped.open_message, message, enveloped.KeyTransport(cert, b"none"), [_Names()]
        )
        assert opened == code, (recipient, opened)


def test_envelopes_open_for_each_recipient_and_fail_uniformly():
    if not _PYCA:
        return
    from cryptography.hazmat.primitives.asymmetric import rsa

    from bcir.crypto.provider import RsaPrivateKey
    from bcir.hosted.crypto.openssl import OpenSSL

    provider = OpenSSL()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    n = key.private_numbers()
    private = RsaPrivateKey(n.public_numbers.n, n.public_numbers.e, n.d, n.p, n.q)
    der_cert = _rsa_cert(key)
    cert = x509.read_certificate(der_cert)
    transport, kek = (
        enveloped.KeyTransport(cert, private),
        enveloped.Kek(b"kek-1", bytes(range(32))),
    )
    for cipher in ("aes-128-cbc", "aes-256-cbc", "aes-256-gcm"):
        der = enveloped.make(CONTENT, [transport, kek], provider, cipher=cipher)
        for index, recipient in enumerate((transport, kek)):
            opened = enveloped.open_message(der, recipient, [provider])
            assert (opened.content, opened.recipient, opened.authenticated) == (
                CONTENT,
                index,
                cipher.endswith("gcm"),
            )
        # A GCM message ends in its tag, where any flip is refused. CBC carries no such check: what a
        # reader can refuse is the padding, and a flip in the last block makes that block random,
        # whose padding is legal once in 256 messages. The same flip one block earlier turns over
        # one bit of the padding's length octet, which no longer names a length of 1 to 16.
        at, bit = (-8, 1) if cipher.endswith("gcm") else (-17, 0x80)
        tampered = der[:at] + bytes([der[at] ^ bit]) + der[at + 1 :]
        assert _code(enveloped.open_message, tampered, kek, [provider]) == "decrypt"
        wrong = enveloped.Kek(b"kek-1", bytes(32))
        assert (
            _code(enveloped.open_message, der, wrong, [provider]) == "decrypt"
        )  # one refusal for every failure
        assert (
            _code(enveloped.open_message, der, enveloped.Kek(b"kek-2", bytes(32)), [provider])
            == "recipient"
        )
        stranger_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        stranger = enveloped.KeyTransport(
            x509.read_certificate(_rsa_cert(stranger_key, serial=6)), private
        )
        assert _code(enveloped.open_message, der, stranger, [provider]) == "recipient"


def test_a_signer_of_each_family_is_named_with_its_parameters():
    """RFC 8551 §2.2 with RFC 4056, RFC 5754 and RFC 8419: what this writes it reads, and the parameters of RSASSA-PSS are
    the octets that RFC 4055 §3.1 gives: the digest, MGF1 over the same digest, and a salt as long as it."""
    if not _PYCA:
        return
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from bcir.hosted.crypto.openssl import OpenSSL

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    p8 = (serialization.Encoding.DER, serialization.PrivateFormat.PKCS8)
    private = keys.read_pkcs8(key.private_bytes(*p8, serialization.NoEncryption())).key
    cert, written = x509.read_certificate(_rsa_cert(key)), {}
    for digest in ("sha256", "sha384", "sha512"):
        for family in ("rsa-pkcs1", "rsa-pss"):
            der = signed.sign(CONTENT, cert, private, f"{family}-{digest}", OpenSSL())
            result = signed.verify(der, [OpenSSL()])
            assert result.verified and result.message.signers[0].digest == digest
            written[family, digest] = result.message.signers[0].signature_algorithm
    assert {a.parameters for (f, _), a in written.items() if f == "rsa-pkcs1"} == {x509.NULL}

    def over(digest: str):
        """The attributes of a signer with that digest of the content."""

        def change(attributes):
            kept = [a for a in attributes if signed.oid(a["attrType"]) != signed.MESSAGE_DIGEST]
            value = signed.encode(
                modules.CMS, "MessageDigest", hashlib.new(digest, CONTENT).digest()
            )
            attributes[:] = [*kept, _attribute(signed.MESSAGE_DIGEST, value)]

        return change

    # the digest of the content and the one within the signature are the same (RFC 5754 §3), and Ed25519's is SHA-512
    for name in ("rsa-pkcs1-sha256", "rsa-pss-sha256"):
        der = signed.sign(CONTENT, cert, private, name, OpenSSL())
        for digest, told in (("sha256", "ok"), ("sha384", "syntax")):
            made = _resigned(der, private, over(digest), name, OpenSSL(), digest)
            result = signed.verify(made, [OpenSSL()])
            assert result.signers[0].code == told, (name, digest)
    # rsaEncryption is a signature with the signer's digest, and its parameters are NULL or not there (RFC 3370 §3.2)
    der = signed.sign(CONTENT, cert, private, "rsa-pkcs1-sha256", OpenSSL())
    for given, told in (
        ({"parameters": x509.NULL}, "ok"),
        ({}, "ok"),
        ({"parameters": b"\4\0"}, "syntax"),
    ):
        plain = {"algorithm": signed.oid_of(x509.RSA_ENCRYPTION), **given}
        made = _resigned(
            der, private, lambda attributes: None, "rsa-pkcs1-sha256", OpenSSL(), algorithm=plain
        )
        assert signed.verify(made, [OpenSSL()]).signers[0].code == told, given
    author, sk = _signer()
    der = signed.sign(CONTENT, author, sk, "ed25519", InTreePython())
    assert _verdict(_resigned(der, sk, over("sha512"), digest="sha512")) == "ok"
    assert _verdict(_resigned(der, sk, over("sha256"), digest="sha256")) == "syntax"
    for digest, last, size in (
        ("sha256", "01", "20"),
        ("sha384", "02", "30"),
        ("sha512", "03", "40"),
    ):
        hashed = "300b06096086480165030402" + last
        mask = "301806092a864886f70d010108" + hashed
        params = bytes.fromhex(f"3030a00d{hashed}a11a{mask}a2030201{size}")
        assert written["rsa-pss", digest] == x509.AlgorithmId("1.2.840.113549.1.1.10", params)


def _rsa_cert(key, serial: int = 5) -> bytes:
    import datetime

    from cryptography import x509 as cx
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import NameOID

    name = cx.Name([cx.NameAttribute(NameOID.COMMON_NAME, "recipient")])
    now = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    cert = (
        cx.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(serial)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.DER)


def test_key_packages_round_trip_octet_for_octet_and_refuse_what_they_cannot_hold():
    if not _PYCA:
        return
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa, x25519

    der_of = lambda k: k.private_bytes(
        serialization.Encoding.DER,
        serialization.PrivateFormat.PKCS8,  # noqa: E731
        serialization.NoEncryption(),
    )
    made = [
        rsa.generate_private_key(public_exponent=65537, key_size=2048),
        ec.generate_private_key(ec.SECP256R1()),
        ec.generate_private_key(ec.SECP384R1()),
        ed25519.Ed25519PrivateKey.generate(),
        x25519.X25519PrivateKey.generate(),
    ]
    # ML-DSA and ML-KEM wherever this pyca/cryptography has them (an older one lacks both)
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
    except ImportError:
        pass
    else:
        made += [mldsa.MLDSA44PrivateKey.generate(), mlkem.MLKEM768PrivateKey.generate()]
    for k in made:
        der = der_of(k)
        assert keys.write_pkcs8(keys.read_pkcs8(der)) == der, type(k).__name__
    rsa_key = keys.read_pkcs8(der_of(made[0])).key
    pkcs1 = made[0].private_bytes(
        serialization.Encoding.DER,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    assert keys.read_rsa_private(pkcs1) == rsa_key and keys.write_rsa_private(rsa_key) == pkcs1
    assert keys.read_rsa_public(keys.write_rsa_public(rsa_key.public())) == rsa_key.public()
    # a CRT value that is not the primes', and a key package that is not DER
    bad = keys.write_rsa_private(rsa_key).replace(
        rsa_key.p.to_bytes((rsa_key.p.bit_length() + 7) // 8, "big")[-4:], b"\x00\x00\x00\x01", 1
    )
    assert _code(keys.read_rsa_private, bad) == "syntax"
    # the curve is the algorithm's, which the key may say again (RFC 5915 §3)
    ident, version = _tlv(6, bytes.fromhex("2a8648ce3d0201")), b"\2\1\0"
    p256, p384 = map(x509.named_curve, ("P-256", "P-384"))
    for said, told in ((b"", "ok"), (_tlv(0xA0, p256), "ok"), (_tlv(0xA0, p384), "syntax")):
        key = _tlv(0x30, b"\2\1\1", _tlv(4, bytes(31) + b"\1"), said)
        der = _tlv(0x30, version, _tlv(0x30, ident, p256), _tlv(4, key))
        assert _code(keys.read_pkcs8, der) == told, said
    der = der_of(made[3])
    assert _code(keys.read_pkcs8, der + b"\x00") == "syntax"
    assert _code(keys.read_pkcs8, b"\x30\x81" + der[1:]) == "syntax"


def test_a_request_proves_possession_of_its_key():
    if not _PYCA:
        return
    from cryptography import x509 as cx
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    from bcir.hosted.crypto.openssl import OpenSSL

    key = ec.generate_private_key(ec.SECP256R1())
    csr = (
        cx.CertificateSigningRequestBuilder()
        .subject_name(cx.Name([cx.NameAttribute(NameOID.COMMON_NAME, "r")]))
        .sign(key, hashes.SHA256())
        .public_bytes(serialization.Encoding.DER)
    )
    request = keys.read_request(csr, [OpenSSL()])
    assert request.code == "ok" and request.verified.algorithm == "ecdsa-p256-sha256"
    assert request.subject.attributes("2.5.4.3") == ["r"]
    assert keys.read_request(csr[:-1] + bytes([csr[-1] ^ 1]), [OpenSSL()]).code == "signature"


def test_ci_runs_the_interop_gate_with_openssl_required():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci):
        return
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    assert "\n  cms-interop:\n" in text
    job = text.split("\n  cms-interop:\n", 1)[1].split("\n  # ", 1)[0]
    assert "tools/cms/interop.py --require-openssl" in job and "cryptography==" in job


def test_a_signer_names_its_algorithms_and_is_held_to_them():
    """RFC 6211, which RFC 8933 §4.1 has a signer write: the digest algorithm and the signature algorithm are among what
    is signed, and a SignerInfo that names others, whoever has changed it, fails (§3.1). The attribute has one value and
    is a signed one (§2). Two identifiers are compared as values: parameters that are a NULL and none are one (§3)."""
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    [value] = signed.read_signed(der).signers[0].attributes[signed.ALGORITHM_PROTECTION]
    # SEQUENCE { SEQUENCE { id-sha512 }, [1] { id-Ed25519 } }
    assert value.hex() == "3014300b0609608648016503040203a10506032b6570"
    assert _verdict(der) == "ok"
    sha256 = {"algorithm": signed.oid_of(signed.DIGEST_OIDS["sha256"])}
    sha512 = {"algorithm": signed.oid_of(signed.DIGEST_OIDS["sha512"])}

    def signer(**fields):
        return lambda data: data["signerInfos"][0].update(fields)

    def with_value(*values):
        def change(attributes):
            kept = [
                a for a in attributes if signed.oid(a["attrType"]) != signed.ALGORITHM_PROTECTION
            ]
            attributes[:] = (
                [*kept, _attribute(signed.ALGORITHM_PROTECTION, *values)] if values else kept
            )

        return change

    def digested(attributes):
        kept = [a for a in attributes if signed.oid(a["attrType"]) != signed.MESSAGE_DIGEST]
        digest = signed.encode(modules.CMS, "MessageDigest", hashlib.sha256(CONTENT).digest())
        attributes[:] = [*kept, _attribute(signed.MESSAGE_DIGEST, digest)]

    # a signature algorithm that the signer did not name: as it was signed, and signed again without a word of it
    ed448 = {"algorithm": _oid("1.3.101.113")}
    assert _verdict(_changed(der, signer(signatureAlgorithm=ed448))) == "attributes"
    assert (
        _verdict(_resigned(der, sk, lambda a: None, algorithm=ed448, protect=False)) == "attributes"
    )
    # and a digest algorithm
    assert _verdict(_resigned(der, sk, digested, digest="sha256", protect=False)) == "attributes"
    # a NULL for no parameters is the same algorithm
    null = sha512 | {"parameters": x509.NULL}
    relabelled = _changed(
        der, lambda data: (signer(digestAlgorithm=null)(data), data.update(digestAlgorithms=[null]))
    )
    assert _verdict(relabelled) == "ok"
    # the attribute is one value among what is signed, and is the signer's two algorithms
    first, second = "300b0609608648016503040203", "06032b6570"
    for values, told in (
        ((value, value), "attributes"),
        ((bytes.fromhex("0500"),), "attributes"),
        ((bytes.fromhex("300d" + first),), "attributes"),  # a digest algorithm alone
        (
            (bytes.fromhex("3014" + first + "a205" + second),),
            "attributes",
        ),  # a MAC's, which a signer has none of
        ((bytes.fromhex("301b" + first + "a105" + second + "a205" + second),), "attributes"),
        (
            (bytes.fromhex("3014" + "300b0609608648016503040201" + "a105" + second),),
            "attributes",
        ),  # SHA-256
        ((), "ok"),  # a signer that writes none is held to none
    ):
        assert _verdict(_resigned(der, sk, with_value(*values), protect=False)) == told, values
    unsigned = [_attribute(signed.ALGORITHM_PROTECTION, value)]
    assert _verdict(_changed(der, signer(unsignedAttrs=unsigned))) == "attributes"
    assert sha256 != sha512
