"""IF-21: who a CMS message is enveloped for (RFC 5652 §6.2): RSA key transport, key agreement on P-256, P-384 and X25519
(RFC 5753, RFC 8418, RFC 6278) and keys given out before, and what AuthEnvelopedData authenticates (RFC 5083, 5084, 8103).

Each test states the property it holds. The known answers are other implementations' (`cms_vectors`). All of it needs
pyca/cryptography behind the hosted provider (absent, the tests return early); OpenSSL's own `cms` runs both ways in
`tools/cms/interop.py`.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.util
import itertools

from bcir.asn1.tags import TagClass
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.values import BitString
from bcir.cms import enveloped, keys, modules, signed
from bcir.cms.signed import CmsError, oid_of
from bcir.crypto.policy import ALGORITHMS, KeyPolicy
from bcir.pkix import x509
from bcir.tests import cms_vectors as vectors
from bcir.tests.test_cms import CONTENT, _rsa_cert

_PYCA = importlib.util.find_spec("cryptography") is not None
_TO = ("p256", "p384", "x25519", "rsa", "rsa-1.5", "kek")
_CIPHERS = (
    *("aes-128-cbc", "aes-192-cbc", "aes-256-cbc"),
    *("aes-128-gcm", "aes-192-gcm", "aes-256-gcm", "chacha20-poly1305"),
)


@functools.cache
def _every():
    """The hosted provider under a policy that names every algorithm, RSAES-PKCS1-v1_5 too."""
    from bcir.hosted.crypto.openssl import OpenSSL

    return OpenSSL(policy=KeyPolicy(allowed=frozenset(ALGORITHMS)))


@functools.cache
def _rsa(serial: int = 5) -> tuple:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    der = key.private_bytes(
        serialization.Encoding.DER,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return x509.read_certificate(_rsa_cert(key, serial)), keys.read_pkcs8(der).key


def _to(name: str):
    """The recipient of the name in `_TO`."""
    if name == "kek":
        return enveloped.Kek(*vectors.KEK)
    if name.startswith("rsa"):
        return enveloped.KeyTransport(*_rsa(), scheme="pkcs1" if name == "rsa-1.5" else "oaep")
    certificate, key = vectors.KEYS[name]
    return enveloped.KeyAgreement(
        x509.read_certificate(vectors.octets(certificate)), bytes.fromhex(key)
    )


def _holder(curve: str, usage: str | None = "key_agreement", name: str = "sender"):
    """Another holder of a key on the curve, or of an RSA key, whose certificate says that the key is for `usage`."""
    import datetime

    from cryptography import x509 as cx
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    from cryptography.x509.oid import NameOID

    if curve == "RSA":
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    else:
        key = ec.generate_private_key({"P-256": ec.SECP256R1(), "P-384": ec.SECP384R1()}[curve])
    named = cx.Name([cx.NameAttribute(NameOID.COMMON_NAME, name)])
    day = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    build = cx.CertificateBuilder().subject_name(named).issuer_name(named).serial_number(9)
    build = build.public_key(key.public_key()).not_valid_before(day)
    build = build.not_valid_after(day + datetime.timedelta(days=900))
    build = build.add_extension(cx.SubjectKeyIdentifier(name.encode()), False)
    if usage is not None:
        kinds = ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment")
        kinds += ("key_agreement", "key_cert_sign", "crl_sign", "encipher_only", "decipher_only")
        build = build.add_extension(cx.KeyUsage(**{k: k == usage for k in kinds}), True)
    der = build.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.DER)
    if curve == "RSA":
        return enveloped.KeyTransport(x509.read_certificate(der))
    scalar = key.private_numbers().private_value.to_bytes(key.key_size // 8, "big")
    return enveloped.KeyAgreement(x509.read_certificate(der), scalar)


def _made(to: str, cipher: str = "aes-128-gcm", **kw) -> bytes:
    return enveloped.make(CONTENT, [_to(to)], _every(), cipher=cipher, **kw)


def _open(message: bytes, recipient, provider=None):
    return enveloped.open_message(message, recipient, [provider or _every()])


def _refusal(message: bytes, recipient, provider=None) -> str:
    try:
        _open(message, recipient, provider)
    except CmsError as exc:
        return exc.code
    return "ok"


def _refused(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except CmsError as exc:
        return exc.code
    return "ok"


def _changed(der: bytes, change) -> bytes:
    """The message with its EnvelopedData or AuthEnvelopedData as `change` leaves the value."""
    info = signed.decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=True)[1]
    sealed = signed.oid(info["contentType"]) == signed.ID_AUTH_ENVELOPED_DATA
    module = modules.AUTH_ENVELOPED if sealed else modules.CMS
    name = "AuthEnvelopedData" if sealed else "EnvelopedData"
    data = signed.decode(module, name, info["content"], name, strict=True)[1]
    change(data)
    body = signed.encode(module, name, data)
    return signed.encode(modules.CMS, "ContentInfo", {**info, "content": body})


def test_messages_that_others_made_open():
    """Bouncy Castle and OpenSSL each made these with a derivation, a key wrap and a content encryption of their own."""
    if not _PYCA:
        return
    for who, what, to, content, message in vectors.ENVELOPES:
        assert _open(vectors.octets(message), _to(to)).content == content, (who, what)


def test_each_recipient_opens_each_content_encryption():
    """In a message to several, each finds the RecipientInfo that is its own."""
    if not _PYCA:
        return
    digests = itertools.cycle(("sha256", "sha384", "sha512"))
    for to, cipher in itertools.product(_TO, _CIPHERS):
        opened = _open(_made(to, cipher, digest=next(digests)), _to(to))
        told = (opened.content, opened.content_type, opened.recipient, opened.authenticated)
        assert told == (CONTENT, signed.ID_DATA, 0, not cipher.endswith("cbc")), (to, cipher)
    several = [_to(to) for to in _TO if to != "rsa-1.5"]
    message = enveloped.make(CONTENT, several, _every(), cipher="aes-256-gcm")
    assert sorted(_open(message, r).recipient for r in several) == [0, 1, 2, 3, 4]


def test_every_failure_to_open_is_one_refusal():
    """The wrong key says the same, code and words, whichever step it fails in, RSAES-PKCS1-v1_5's too, whose padding a
    refusal of its own would tell (RFC 3218)."""
    if not _PYCA:
        return
    others = {"p256": bytes(31) + b"\1", "p384": bytes(47) + b"\1", "x25519": bytes(range(32))}
    said = set()
    for to in _TO:
        right = _to(to)
        if to == "kek":
            wrong = dataclasses.replace(right, kek=bytes(32))
        else:
            wrong = dataclasses.replace(right, private_key=others.get(to) or _rsa(6)[1])
        try:
            _open(_made(to), wrong)
        except CmsError as exc:
            said.add((exc.code, str(exc)))
        else:
            raise AssertionError(f"{to} opens with another key")
        if to != "kek":
            assert _refusal(_made(to), dataclasses.replace(right, private_key=None)) == "recipient"
    assert len(said) == 1 and said.pop()[0] == "decrypt"
    stranger = enveloped.KeyTransport(*_rsa(6))
    assert _refusal(_made("rsa"), stranger) == "recipient"  # of another serial number
    assert _refusal(_made("p256"), _to("p384")) == "recipient"
    assert _refusal(_made("kek"), enveloped.Kek(b"another", bytes(range(32)))) == "recipient"


def test_key_transport_by_pkcs1_is_behind_the_key_policy():
    """A provider's own policy has no RSAES-PKCS1-v1_5, and passes a RecipientInfo in it over: another may name the same
    recipient in an algorithm that the policy has."""
    if not _PYCA:
        return
    from bcir.hosted.crypto.openssl import OpenSSL

    old, new = _to("rsa-1.5"), _to("rsa")
    assert _refusal(_made("rsa-1.5"), old, OpenSSL()) == "unsupported"
    for order in ([old, new], [new, old]):
        message = enveloped.make(CONTENT, order, _every(), cipher="aes-128-gcm")
        assert _open(message, new, OpenSSL()).content == CONTENT


def test_a_key_in_pkcs1_that_does_not_open_is_used_like_any_other():
    """RFC 3218 §2.3.2: the content is deciphered all the same, with a random key in its place, and what a provider is asked
    for does not tell either."""
    if not _PYCA:
        return
    from bcir.hosted.crypto.openssl import OpenSSL

    keys_used = []

    class Asked(OpenSSL):
        def open(self, name, key, *args, **kw):
            keys_used.append(key)
            return super().open(name, key, *args, **kw)

    nothing = {"encryptedKey": bytes(255) + b"\1"}
    message = _changed(_made("rsa-1.5"), lambda data: data["recipientInfos"][0][1].update(nothing))
    provider = Asked(policy=_every().policy)
    for _ in range(2):
        assert _refusal(message, _to("rsa-1.5"), provider) == "decrypt"
    assert [len(key) for key in keys_used] == [16, 16] and keys_used[0] != keys_used[1]


def test_the_parameters_of_rsa_key_transport_are_held():
    """RSAES-OAEP with a label, a mask over another digest or the SHA-1 of its defaults is `unsupported`; rsaEncryption has
    NULL for its parameters, or none (RFC 3370 §4.2.1). One that breaks this ends the reading, whoever else is named."""
    if not _PYCA:
        return
    sha = {name: {"algorithm": oid_of(ALGORITHMS[name].oid)} for name in ("sha256", "sha384")}

    def mask(name: str) -> dict:
        inner = signed.encode(modules.PSS_OAEP, "HashAlgorithm", sha[name])
        return {"algorithm": oid_of(x509.MGF1), "parameters": inner}

    def told(to: str, parameters: bytes | None, message: bytes | None = None) -> str:
        def change(data):
            alg = data["recipientInfos"][0][1]["keyEncryptionAlgorithm"]
            alg.pop("parameters", None)
            if parameters is not None:
                alg["parameters"] = parameters

        return _refusal(_changed(message or _made(to), change), _to(to))

    def oaep(**given) -> str:
        params = {"hashFunc": sha["sha256"], "maskGenFunc": mask("sha256")} | given
        return told("rsa", signed.encode(modules.PSS_OAEP, "RSAES-OAEP-params", params))

    label = {"algorithm": oid_of("1.2.840.113549.1.1.9"), "parameters": b"\4\1x"}
    assert oaep() == "ok"
    empty = {**label, "parameters": b"\4\0"}
    assert oaep(pSourceFunc=empty) == "ok"
    another = {**empty, "algorithm": oid_of("1.2.840.113549.1.1.99")}
    assert oaep(pSourceFunc=label) == oaep(pSourceFunc=another) == "unsupported"
    assert oaep(maskGenFunc=mask("sha384")) == "unsupported"
    assert oaep(maskGenFunc={**mask("sha256"), "algorithm": oid_of("1.2.3")}) == "unsupported"
    assert oaep(hashFunc=sha["sha384"]) == "unsupported"
    assert told("rsa", None) == told("rsa", b"\x30\0") == "unsupported"
    assert told("rsa", x509.NULL) == "syntax"
    seen = {}
    _changed(_made("rsa-1.5"), seen.update)
    written = seen["recipientInfos"][0][1]["keyEncryptionAlgorithm"]
    assert written["parameters"] == x509.NULL  # which this writes, and others may leave out
    assert told("rsa-1.5", x509.NULL) == told("rsa-1.5", None) == "ok"
    assert told("rsa-1.5", b"\4\0") == "syntax"
    twice = enveloped.make(CONTENT, [_to("rsa-1.5")] * 2, _every(), cipher="aes-128-gcm")
    assert _refusal(twice, _to("rsa-1.5")) == "ok"
    assert (
        told("rsa-1.5", b"\4\0", twice) == "syntax"
    )  # which stands before the other in the SET OF


def test_a_sender_may_be_named_by_its_certificate():
    """RFC 6278: the sender's own key agrees with the recipient's. Whose key it was is told, by the certificate that the
    message has or that the recipient has already; the derivation is worked out again here with the primitives alone."""
    if not _PYCA:
        return
    from cryptography.hazmat.primitives import keywrap
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    sender, recipient = _holder("P-256"), _to("p256")
    message = _made("p256", originator=sender)
    opened = _open(message, recipient)
    assert opened.content == CONTENT and opened.originator == sender.certificate
    assert _open(_made("p256"), recipient).originator is None

    seen = {}
    _changed(message, seen.update)
    ri = seen["recipientInfos"][0][1]
    curve = ec.SECP256R1()
    ours = ec.derive_private_key(int.from_bytes(sender.private_key, "big"), curve)
    theirs = ec.EllipticCurvePublicKey.from_encoded_point(curve, recipient.certificate.key.key)
    tlv = lambda tag, *parts: bytes((tag, len(b"".join(parts)))) + b"".join(parts)  # noqa: E731
    wrap = bytes.fromhex("0609608648016503040105")  # id-aes128-wrap, whose key has 128 bits
    size = tlv(0xA2, tlv(4, (128).to_bytes(4, "big")))
    shared = tlv(0x30, tlv(0x30, wrap), tlv(0xA0, tlv(4, bytes(ri["ukm"]))), size)
    secret = ours.exchange(ec.ECDH(), theirs)
    kek = hashlib.sha256(secret + (1).to_bytes(4, "big") + shared).digest()[:16]
    wrapped = bytes(ri["recipientEncryptedKeys"][0]["encryptedKey"])
    content = seen["authEncryptedContentInfo"]
    nonce = bytes(content["contentEncryptionAlgorithm"]["parameters"])[4:16]
    cipher = AESGCM(keywrap.aes_key_unwrap(kek, wrapped))
    sealed = bytes(content["encryptedContent"]) + bytes(seen["mac"])
    assert cipher.decrypt(nonce, sealed, b"") == CONTENT

    # without its certificate in the message, the sender is one whom the recipient knows, or nobody
    bare = _changed(message, lambda data: data.pop("originatorInfo"))
    assert _refusal(bare, recipient) == "originator"
    others = (_holder("P-256", name="another").certificate, sender.certificate)
    assert _open(bare, dataclasses.replace(recipient, originators=others)).content == CONTENT

    def by_key_identifier(data):
        ident = ("subjectKeyIdentifier", sender.certificate.subject_key_id)
        data["recipientInfos"][0][1]["originator"] = ident

    # which others may share: each that fits is tried
    named = _changed(message, by_key_identifier)
    twin = _holder("P-256").certificate
    assert _open(named, dataclasses.replace(recipient, originators=(twin,))).content == CONTENT
    named = _changed(bare, by_key_identifier)
    assert _refusal(named, dataclasses.replace(recipient, originators=(twin,))) == "decrypt"
    twins = dataclasses.replace(recipient, originators=(twin, sender.certificate))
    assert _open(named, twins).originator == sender.certificate
    crowd = [_holder("P-256").certificate for _ in range(signed.MAX_CANDIDATES)]
    for count, verdict in ((len(crowd) - 1, "ok"), (len(crowd), "decrypt")):  # up to the bound
        among = dataclasses.replace(recipient, originators=(*crowd[:count], sender.certificate))
        assert _refusal(named, among) == verdict, count

    # a certificate of a key for signatures, or on another curve, or an X25519 recipient, is none for this
    for wrong in (_holder("P-256", "digital_signature"), _holder("P-384")):
        assert _refused(_made, "p256", originator=wrong) == "originator"
        knows = dataclasses.replace(recipient, originators=(wrong.certificate,))
        assert _refusal(bare, knows) == "originator"
    assert _refused(_made, "x25519", originator=sender) == "originator"
    by_certificate = {"originator": signed.issuer_and_serial(sender.certificate)}
    assert _refused(_made, "x25519", originator=_to("x25519")) == "originator"
    named = _changed(
        _made("x25519"), lambda data: data["recipientInfos"][0][1].update(by_certificate)
    )
    assert _refusal(named, _to("x25519")) == "syntax"  # RFC 8418 §3.2: a key of the message alone
    assert _refused(_made, "kek", originator=sender) == "originator"
    unsaid = _holder("P-256", None)
    assert _open(_made("p256", originator=unsaid), recipient).originator == unsaid.certificate
    keyless = dataclasses.replace(sender, private_key=None)
    assert _refused(_made, "p256", originator=keyless) == "originator"


def test_a_key_of_the_message_is_read_in_both_spellings():
    """RFC 5753 §3.1.1 and RFC 8418 §3.2 have the point's OCTET STRING in the BIT STRING, and everybody writes the point as
    it is. What is neither, or on another curve, is refused."""
    if not _PYCA:
        return
    for to in ("p256", "p384", "x25519"):
        message, curve = _made(to), _to(to).certificate.key.curve

        def told(octets=None, unused=0, message=message, to=to, **alg):
            """The verdict on the message with the sender's key as `octets` makes it of the point."""

            def change(data):
                key = data["recipientInfos"][0][1]["originator"][1]
                point = bytes(key["publicKey"].octets)
                key["publicKey"] = BitString(octets(point) if octets else point, unused)
                key["algorithm"] |= alg

            return _refusal(_changed(message, change), _to(to))

        assert told() == told(lambda point: bytes((4, len(point))) + point) == "ok", to
        assert told(lambda point: point[:-1]) == told(lambda point: point + b"\0") == "syntax", to
        assert told(lambda point: bytes((4, len(point) + 1)) + point) == "syntax", to
        assert told(lambda point: point[:-1] + bytes((point[-1] & 0xFE,)), 1) == "syntax", to
        assert told(algorithm=oid_of(x509.RSA_ENCRYPTION)) == "syntax", to
        if curve is None:
            assert told(parameters=x509.NULL) == "syntax"
            assert told(lambda point: bytes(32)) == "decrypt"  # agrees on nothing with any key
            continue
        assert told(parameters=x509.NULL) == told(parameters=x509.named_curve(curve)) == "ok"
        other = {"P-256": "P-384", "P-384": "P-256"}[curve]
        assert told(parameters=x509.named_curve(other)) == "syntax"
        compressed = lambda point: b"\2" + point[1 : 1 + len(point) // 2]  # noqa: E731
        assert told(compressed) == "unsupported"
        assert told(lambda p, c=compressed: bytes((4, len(c(p)))) + c(p)) == "unsupported"
        assert (
            told(lambda point: point[:-1] + bytes((point[-1] ^ 1,))) == "decrypt"
        )  # off the curve


def test_a_key_agreement_is_one_of_those_that_are_implemented():
    """The schemes of RFC 5753 with SHA-2, and RFC 8418's with HKDF for X25519 alone; what names the recipient in another
    is `unsupported`, and says which it is."""
    if not _PYCA:
        return
    wrap = signed.encode(
        modules.CMS_ALGORITHMS,
        "KeyWrapAlgorithm",
        {"algorithm": oid_of(ALGORITHMS["aes-128-kw"].oid)},
    )

    def told(to, scheme, parameters=wrap):
        def change(data):
            alg = {"algorithm": oid_of(scheme)}
            if parameters is not None:
                alg["parameters"] = parameters
            data["recipientInfos"][0][1]["keyEncryptionAlgorithm"] = alg

        return _refusal(_changed(_made(to), change), _to(to))

    x963_sha256, cofactor_sha256 = "1.3.132.1.11.1", "1.3.132.1.14.1"
    hkdf_sha256, x963_sha1 = "1.2.840.113549.1.9.16.3.19", "1.3.133.16.840.63.0.2"
    assert told("p256", x963_sha256) == told("p256", cofactor_sha256) == "ok"  # the cofactor is 1
    assert told("x25519", hkdf_sha256) == "ok"
    assert told("x25519", x963_sha256) == "decrypt"  # another derivation, so another key
    for to, scheme in (("p256", hkdf_sha256), ("x25519", cofactor_sha256), ("p256", x963_sha1)):
        assert told(to, scheme) == "unsupported", (to, scheme)
    assert told("p256", x963_sha256, None) == "unsupported"
    null = {"algorithm": oid_of(ALGORITHMS["aes-128-kw"].oid), "parameters": x509.NULL}
    null = signed.encode(modules.CMS_ALGORITHMS, "KeyWrapAlgorithm", null)
    assert told("p256", x963_sha256, null) == "unsupported"  # RFC 3565 §2.3.2: none


def test_one_sender_key_serves_several_recipients():
    """§6.2.2: a KeyAgreeRecipientInfo has a key for each of its recipients, who are named in one of two ways."""
    if not _PYCA:
        return
    recipient, message = _to("p384"), _made("p384")
    stranger = signed.issuer_and_serial(_to("x25519").certificate)
    ident = {"subjectKeyIdentifier": recipient.certificate.subject_key_id}

    def change(data, ident=ident):
        all_keys = data["recipientInfos"][0][1]["recipientEncryptedKeys"]
        mine = {"rid": ("rKeyId", ident), "encryptedKey": all_keys[0]["encryptedKey"]}
        all_keys[:] = [{"rid": stranger, "encryptedKey": b"another's"}, mine]

    assert _open(_changed(message, change), recipient).content == CONTENT
    dated = {**ident, "date": "20260101000000Z"}
    assert _open(_changed(message, lambda data: change(data, dated)), recipient).content == CONTENT
    nobody = {"subjectKeyIdentifier": b"nobody"}
    assert _refusal(_changed(message, lambda data: change(data, nobody)), recipient) == "recipient"


def test_recipients_of_other_kinds_and_versions_are_passed_over():
    """§6.2: a password's RecipientInfo, one of a kind registered elsewhere or in a version yet to come says nothing to this
    recipient, whatever is in it; one of a version that is implemented here has to be of its syntax."""
    if not _PYCA:
        return
    recipient, message = _to("kek"), _made("kek", "aes-256-cbc")

    def among(*others: str, ours: bool = True) -> str:
        info = decode_one(message)
        infos = next(
            c
            for c in info.children[1].children[0].children
            if (c.tag.cls, c.tag.number) == (TagClass.UNIVERSAL, 17)
        )
        infos.children = [decode_one(bytes.fromhex(o)) for o in others] + infos.children * ours
        return _refusal(encode_tlv(info), recipient)

    # a password's, two others' kinds, and a transport, an agreement and a KEK of versions to come
    later = ("a303020100", "a4020500", "8901ff", "3003020107", "a103020109", "a203020105")
    assert among(*later) == "ok"
    assert among(*later, ours=False) == "recipient"
    assert among(ours=False) == "syntax"  # for nobody
    for broken in ("3003020100", "a103020103", "a203020104", "3000", "a20304014b"):
        assert among(broken) == "syntax", broken


def test_the_versions_of_the_syntax_are_held():
    if not _PYCA:
        return
    for to, cipher, versions in (
        ("kek", "aes-128-cbc", (0, 2, 3, 4)),
        ("kek", "aes-128-gcm", (0,)),
    ):
        for version in range(6):
            message = _changed(_made(to, cipher), lambda d, v=version: d.update(version=v))
            told = "ok" if version in versions else "unsupported"
            assert _refusal(message, _to(to)) == told, (cipher, version)
    made = {}
    for to in ("rsa", "kek", "p256"):  # §6.1: version 0 where every RecipientInfo is of version 0
        _changed(_made(to, "aes-128-cbc"), made.update)
        assert made["version"] == (0 if to == "rsa" else 2), to

    def renumbered(data):
        data["recipientInfos"][0][1]["version"] = 2

    message = _changed(_made("rsa"), renumbered)
    assert _refusal(message, _to("rsa")) == "syntax"  # §6.2.1: 2 is with a key identifier
    for to, version in (("rsa", 1), ("p256", 4), ("kek", 5)):  # and one of these is for nobody
        later = {"version": version}
        message = _changed(_made(to), lambda d, v=later: d["recipientInfos"][0][1].update(v))
        assert _refusal(message, _to(to)) == "recipient", to


def test_an_envelope_has_its_content_and_what_deciphers_it():
    """A vector or a nonce is never the same twice; a content that is somewhere else (§6.1), and an algorithm without the
    parameters that it has, are refused."""
    if not _PYCA:
        return
    for cipher in _CIPHERS:
        started = set()
        key = "encryptedContentInfo" if cipher.endswith("cbc") else "authEncryptedContentInfo"
        algorithm = lambda data, key=key: data[key]["contentEncryptionAlgorithm"]  # noqa: E731
        for _ in range(3):
            _changed(
                _made("kek", cipher),
                lambda data, a=algorithm, seen=started: seen.add(a(data)["parameters"]),
            )
        assert len(started) == 3, cipher
        for change in (
            lambda data, key=key: data[key].pop("encryptedContent"),
            lambda data, algorithm=algorithm: algorithm(data).pop("parameters"),
        ):
            message = _changed(_made("kek", cipher), change)
            assert _refusal(message, _to("kek")) == "unsupported", cipher


def test_a_key_is_for_what_its_certificate_says():
    """RFC 8550 §4.4.2: keyEncipherment for a transport; where a certificate does not say, for either."""
    if not _PYCA:
        return
    for usage, verdict in (
        ("key_encipherment", "ok"),
        (None, "ok"),
        ("digital_signature", "recipient"),
        ("data_encipherment", "recipient"),
    ):
        holder = _holder("RSA", usage)
        assert _refused(enveloped.make, CONTENT, [holder], _every()) == verdict, usage
    # a key that is certified for RSASSA-PSS alone transports no key (RFC 4055 §1.2): what is not made for it is not
    # opened with it either
    from bcir.tests.test_pkix import make, pss_params, spki

    certificate, key = _rsa()
    modulus = certificate.key.key.n
    plain = x509.read_certificate(
        make("r", "r", "r", "r", spki=spki("rsa", None, modulus), ku="101")
    )
    alone = make("r", "r", "r", "r", spki=spki("rsa-pss", pss_params(), modulus), ku="101")
    alone = x509.read_certificate(alone)
    message = enveloped.make(CONTENT, [enveloped.KeyTransport(plain)], _every())
    assert _open(message, enveloped.KeyTransport(plain, key)).content == CONTENT
    assert (
        _refused(enveloped.make, CONTENT, [enveloped.KeyTransport(alone)], _every()) == "recipient"
    )
    assert _refusal(message, enveloped.KeyTransport(alone, key)) == "recipient"


def test_a_tag_is_as_long_as_the_parameters_say():
    """RFC 5084 §3.2: a tag of AES-GCM has 12 to 16 octets, 12 where the parameters do not say; RFC 8103's has 16."""
    if not _PYCA:
        return
    recipient, message = _to("kek"), _made("kek")

    def told(octets: int, said: int | None, nonce: int = 12) -> str:
        def change(data):
            alg = data["authEncryptedContentInfo"]["contentEncryptionAlgorithm"]
            given = signed.decode(
                enveloped.GCM_MODULE, "GCMParameters", alg["parameters"], "", strict=True
            )[1]
            params = {"aes-nonce": bytes(given["aes-nonce"]).ljust(nonce, b"\0")}
            if said is not None:
                params["aes-ICVlen"] = said
            alg["parameters"] = signed.encode(enveloped.GCM_MODULE, "GCMParameters", params)
            data["mac"] = bytes(data["mac"])[:octets].ljust(octets, b"\0")

        return _refusal(_changed(message, change), recipient)

    assert [told(n, n) for n in range(10, 19)] == ["syntax"] * 2 + ["ok"] * 5 + ["syntax"] * 2
    assert told(12, None) == "ok"
    assert told(12, 16) == told(16, 12) == told(16, None) == "syntax"
    assert told(16, 16, nonce=13) == "unsupported"
    flipped = lambda mac: mac[:-1] + bytes((mac[-1] ^ 1,))  # noqa: E731
    altered = _changed(message, lambda data: data.update(mac=flipped(bytes(data["mac"]))))
    assert _refusal(altered, recipient) == "decrypt"
    short = lambda data: data.update(mac=bytes(data["mac"])[:12])  # noqa: E731
    assert _refusal(_changed(_made("kek", "chacha20-poly1305"), short), recipient) == "syntax"


def test_the_type_of_the_content_is_authenticated():
    """RFC 5083 §2.1, §2.2: what is no id-data has its type among the attributes, whose DER the tag covers."""
    if not _PYCA:
        return
    recipient, other = _to("kek"), signed.ID_SIGNED_DATA
    said = lambda o: signed.encode(modules.CMS, "ContentType", oid_of(o))  # noqa: E731
    for cipher in ("aes-256-gcm", "chacha20-poly1305"):
        message = _made("kek", cipher, content_type=other)
        opened = _open(message, recipient)
        assert (opened.content_type, opened.content) == (other, CONTENT)
        assert opened.attributes == {signed.CONTENT_TYPE: [said(other)]}

        def told(*changes, message=message):
            def change(data):
                for one in changes:
                    one(data)

            return _refusal(_changed(message, change), recipient)

        named = lambda o: lambda d: d["authAttrs"][0].update(attrValues=[said(o)])  # noqa: E731
        typed = lambda o: lambda d: d["authEncryptedContentInfo"].update(contentType=oid_of(o))  # noqa: E731
        assert told() == "ok"
        assert told(lambda data: data.pop("authAttrs")) == "attributes"
        assert told(typed(signed.ID_DATA)) == told(named(signed.ID_DATA)) == "attributes"
        assert told(typed(signed.ID_DATA), named(signed.ID_DATA)) == "decrypt"
        assert told(typed(signed.ID_DATA), lambda data: data.pop("authAttrs")) == "decrypt"
        two = [said(other), said(signed.ID_DATA)]
        both = lambda data, two=two: data["authAttrs"][0].update(attrValues=two)  # noqa: E731
        assert told(both) == "attributes"
        assert told(lambda data: data["authAttrs"].extend(data["authAttrs"])) == "attributes"
    # nobody vouches for an attribute outside the tag, and those that are signed never stand there
    signing_time = bytes.fromhex("170d3236303130313030303030305a")
    for cipher, field in (("aes-256-gcm", "unauthAttrs"), ("aes-256-cbc", "unprotectedAttrs")):
        for kind, told in ((signed.SIGNING_TIME, "attributes"), ("1.2.3.4", "ok")):
            attribute = {"attrType": oid_of(kind), "attrValues": [signing_time]}
            message = _changed(
                _made("kek", cipher), lambda d, f=field, a=attribute: d.update({f: [a]})
            )
            assert _refusal(message, recipient) == told, (field, kind)


def test_every_secret_of_a_message_is_drawn_anew():
    """The content's key, its nonce, the sender's key and the user keying material all come from `random`, and no two
    messages, nor two recipients of one, share any."""
    if not _PYCA:
        return

    def stream():
        blocks = (hashlib.sha512(bytes((i,))).digest() for i in itertools.count())
        return lambda size: next(blocks)[:size]

    for to in ("p256", "p384", "x25519", "kek"):
        for cipher in ("aes-256-cbc", "aes-256-gcm", "chacha20-poly1305"):
            assert _made(to, cipher, random=stream()) == _made(to, cipher, random=stream()), to
            assert _made(to, cipher) != _made(to, cipher), to
    drawn = []
    counted = stream()
    enveloped.make(
        CONTENT,
        [_to("p256"), _to("x25519"), _to("p256")],
        _every(),
        cipher="aes-256-gcm",
        random=lambda size: drawn.append(size) or counted(size),
    )
    # the content's key; for each recipient the sender's key and the user keying material; the nonce
    assert drawn == [32, 32, 32, 32, 32, 32, 32, 12]
    data = {}
    pair = [_to("p256"), dataclasses.replace(_to("p256"))]
    _changed(enveloped.make(CONTENT, pair, _every()), data.update)
    one, two = (value for _, value in data["recipientInfos"])
    assert bytes(one["ukm"]) != bytes(two["ukm"])
    assert one["originator"][1]["publicKey"] != two["originator"][1]["publicKey"]


def test_what_cannot_be_enveloped_is_refused_before_anything_is_sent():
    if not _PYCA:
        return
    make = functools.partial(_refused, enveloped.make, CONTENT)
    kek, rsa, p256 = _to("kek"), _to("rsa"), _to("p256")
    assert make([], _every()) == "recipient"
    assert make([kek], _every(), cipher="aes-128-kw") == "unsupported"
    assert make([kek], _every(), cipher="rot13") == "unsupported"
    assert make([kek], _every(), digest="sha1") == "unsupported"
    assert make([dataclasses.replace(rsa, scheme="raw")], _every()) == "unsupported"
    assert make([enveloped.KeyTransport(p256.certificate)], _every()) == "unsupported"
    assert make([enveloped.KeyAgreement(rsa.certificate)], _every()) == "unsupported"
    assert make([enveloped.Kek(b"k", bytes(20))], _every()) == "unsupported"
    assert make(["somebody"], _every()) == "unsupported"
    signs = _holder("P-256", "digital_signature")
    assert make([signs], _every()) == "recipient"  # §6.2.2: a key that is said to be for signatures
    assert _refused(_open, _made("kek"), "somebody") == "unsupported"
