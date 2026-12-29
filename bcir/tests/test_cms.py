"""IF-21: CMS SignedData, EnvelopedData and AuthEnvelopedData; PKCS #8, PKCS #1 and PKCS #10.

Each test states the property it holds. SignedData runs dependency-free (the oracle's Ed25519,
certificates built by `test_pkix.make`); the envelopes and the RSA and EC formats need
pyca/cryptography (absent, those tests return early). OpenSSL's own `cms`, `genpkey` and `req`
run both ways in `tools/cms/interop.py` (the CI job `cms-interop`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import types

from bcir.asn1.codec import Strictness
from bcir.asn1.schema import Later
from bcir.asn1.tags import Tag, TagClass
from bcir.asn1.tlv import Tlv, decode_one, encode_tlv
from bcir.cms import enveloped, keys, modules, signed
from bcir.cms.signed import CmsError
from bcir.crypto.intree import InTreePython
from bcir.pkix import x509
from bcir.tests.test_pkix import _ext, _oid, make

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_PYCA = importlib.util.find_spec("cryptography") is not None
PROVIDERS = [InTreePython()]
CONTENT = b"a message signed by its author\n"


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
        sid = {"issuer": signed._name_value(issuer), "serialNumber": serial}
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


def test_a_signers_path_is_checked_and_an_algorithm_not_supported_refused():
    cert, sk = _signer()
    der = signed.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    result = signed.verify(der, PROVIDERS, anchors=[])
    assert result.signers[0].code == "path" and not result.verified  # no anchor: no path
    other_root = x509.read_certificate(make("root", "root", "root", "root", ca=True))
    assert signed.verify(der, PROVIDERS, anchors=[other_root]).signers[0].code == "path"
    # an unsupported signature algorithm is refused by name
    info, sd, signer = _signer_node(der)
    alg = signer.children[-2].children[0]
    alg.content = bytes.fromhex("2b6571")  # Ed448
    assert _verdict(encode_tlv(info)) == "unsupported"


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
        (4, Tlv(unknown, b"who"), "unknown-signer"),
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
    aes = {"algorithm": _oid("2.16.840.1.101.3.4.1.42")}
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
        opened = _code(enveloped.open_message, message, enveloped.KeyTransport(cert, None), [])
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
