"""IF-21: who a CMS message is enveloped for (RFC 5652 §6.2), and how its content's key reaches each of them.

- `KeyTransport`, the holder of an RSA key: RSAES-OAEP (RFC 3560; SHA-2 with MGF1 over the same digest, no label), and
  RSAES-PKCS1-v1_5 (RFC 3370 §4.2.1) through a provider whose key policy names `rsaes-pkcs1`. What does not open there
  is answered with a random key (RFC 3218 §2.3.2), which the content then refuses as it does any wrong one.
- `KeyAgreement`, the holder of a key on P-256 or P-384 (RFC 5753 §3.1) or of an X25519 key (RFC 8418). The sender's key
  is a fresh one in the message, or on P-256 and P-384 that of a certificate which the message names (RFC 6278). ANSI
  X9.63's function, or HKDF for X25519, derives from the secret both have and from the user keying material the key that
  AES key wrap opens.
- `Kek`, the holder of a key distributed before (RFC 3394, RFC 3565).

A RecipientInfo of another kind (a password's, §6.2.4, or one of §6.2.5) or in a version that its kind has not is passed
over, as §6.2 asks; so is one that names the recipient in an algorithm that is not implemented here, since another may
name the same recipient in one that is. The first of those decides.

Two readings, where the text leaves the octets open. The BIT STRING of an ephemeral key holds the point as it is, the
way it is written everywhere; RFC 5753 §3.1.1 has the DER of an ECPoint there and RFC 8418 §3.2 an OCTET STRING, two more
octets in front, and that is read too: the lengths tell them apart. And P-256 and P-384 have the cofactor 1, so that the
cofactor Diffie-Hellman of RFC 5753 is the standard one.
"""

from __future__ import annotations

import dataclasses

from bcir.asn1.tags import TagClass
from bcir.asn1.tlv import Tlv
from bcir.asn1.values import BitString
from bcir.cms import modules
from bcir.cms.signed import (
    MAX_CANDIDATES,
    CmsError,
    decode,
    encode,
    identified,
    issuer_and_serial,
    name_of,
    oid,
    oid_of,
    value_of,
    version_of,
)
from bcir.crypto.policy import ALGORITHMS, CURVES, CryptoError
from bcir.crypto.provider import RsaPrivateKey
from bcir.pkix import x509

RSAES_OAEP = ALGORITHMS["rsa-oaep-sha256"].oid
_HASH = {ALGORITHMS[name].oid: name for name in ("sha256", "sha384", "sha512")}
_KW = {ALGORITHMS[name].oid: name for name in ("aes-128-kw", "aes-192-kw", "aes-256-kw")}
_LABEL = "1.2.840.113549.1.1.9"  # id-pSpecified (RFC 8017 §A.2.1)

#: Key agreement on a curve (RFC 5753 §7.1.4: the standard and the cofactor schemes with ANSI X9.63's function) ...
_ON_A_CURVE = {
    f"1.3.132.1.{scheme}.{n}": f"x963-kdf-sha{bits}"
    for scheme in (11, 14)
    for n, bits in ((1, 256), (2, 384), (3, 512))
}
#: ... and with X25519 (RFC 8418 §2.1, §2.2): the standard schemes of these, and HKDF's.
_WITH_X25519 = {o: kdf for o, kdf in _ON_A_CURVE.items() if o.startswith("1.3.132.1.11.")} | {
    f"1.2.840.113549.1.9.16.3.{n}": f"hkdf-sha{bits}"
    for n, bits in ((19, 256), (20, 384), (21, 512))
}
_SCHEME_OF = {kdf: o for o, kdf in _WITH_X25519.items()}


@dataclasses.dataclass(frozen=True)
class KeyTransport:
    """A recipient that holds a certificate's RSA private key. `scheme` is what a message to it is made with: `oaep`,
    or `pkcs1` (RSAES-PKCS1-v1_5) for one that knows no other."""

    certificate: x509.Certificate
    private_key: RsaPrivateKey | None = None
    scheme: str = "oaep"


@dataclasses.dataclass(frozen=True)
class KeyAgreement:
    """A recipient that holds the private key of a certificate for key agreement: a scalar's octets on P-256 or P-384, the
    32 octets of an X25519 key (`keys.PrivateKey.key`). `originators` are certificates among which a sender is looked
    for whom the message names by certificate, beside those that the message has itself."""

    certificate: x509.Certificate
    private_key: bytes | None = None
    originators: tuple = ()


@dataclasses.dataclass(frozen=True)
class Kek:
    """A recipient that holds a previously distributed key-encryption key."""

    key_id: bytes
    kek: bytes


def uniform() -> CmsError:
    return CmsError("decrypt", "the message does not open with this recipient's key")


def provider_of(providers, name: str):
    found = next((p for p in providers if p.supports(name)), None)
    if found is None:
        raise CmsError(
            "unsupported", f"no provider implements {name} under a policy that allows it"
        )
    return found


# --- which RecipientInfo is the recipient's -----------------------------------------------------

_KINDS = {KeyTransport: "ktri", KeyAgreement: "kari", Kek: "kekri"}
_VERSIONS = {"ktri": (0, 2), "kari": (3,), "kekri": (4,)}
_KIND_OF_TAG = {
    (TagClass.UNIVERSAL, 16): "ktri",
    (TagClass.CONTEXT, 1): "kari",
    (TagClass.CONTEXT, 2): "kekri",
}


def read_infos(node: Tlv) -> list:
    """The RecipientInfos, (kind, value) each. One that cannot be read is an error where its kind and version are known here,
    and of no kind where they are not: a later version may have another syntax (RFC 5652 §6.2)."""
    out = []
    for child in node.children:
        kind = _KIND_OF_TAG.get((child.tag.cls, child.tag.number))
        try:
            out.append(value_of(modules.CMS, "RecipientInfo", child, "RecipientInfo"))
        except CmsError:
            if kind is not None and version_of(child) in (None, *_VERSIONS[kind]):
                raise
            out.append((None, {}))
    return out


def _names(rid: tuple, cert: x509.Certificate) -> bool:
    """Whether a recipient's identifier (§6.2.1, §6.2.2) is that of the certificate."""
    kind, value = rid
    if kind == "issuerAndSerialNumber":
        issuer = name_of(value["issuer"])
        return issuer.matches(cert.issuer) and int(value["serialNumber"]) == cert.serial
    if kind == "rKeyId":
        kind, value = "subjectKeyIdentifier", value["subjectKeyIdentifier"]
    # and nobody is named in the way of a later version (`schema.Later`)
    return kind == "subjectKeyIdentifier" and bytes(value) == cert.subject_key_id


def _addressed(kind, ri: dict, recipient) -> bytes | None:
    """The encrypted key of a RecipientInfo that is the recipient's, None of any other."""
    if kind != _KINDS.get(type(recipient)) or int(ri["version"]) not in _VERSIONS[kind]:
        return None
    if kind == "kekri":
        named = bytes(ri["kekid"]["keyIdentifier"]) == recipient.key_id
        return bytes(ri["encryptedKey"]) if named else None
    cert = recipient.certificate
    if kind == "kari":
        keys = ri["recipientEncryptedKeys"]
        return next((bytes(k["encryptedKey"]) for k in keys if _names(k["rid"], cert)), None)
    if not _names(ri["rid"], cert):
        return None
    if int(ri["version"]) != (0 if ri["rid"][0] == "issuerAndSerialNumber" else 2):
        raise CmsError(
            "syntax",
            f"a KeyTransRecipientInfo with a {ri['rid'][0]} of version {int(ri['version'])} (RFC 5652 §6.2.1)",
        )
    return bytes(ri["encryptedKey"])


def content_key(infos, recipient, senders, providers, size: int) -> tuple:
    """(index, the content's key, the sender's certificate where its key is one) by the first RecipientInfo that names
    `recipient` in an algorithm that is at hand; `size` is what the content's algorithm takes, and `senders` are the
    certificates that the message has of its sender."""
    if type(recipient) not in _KINDS:
        raise CmsError("unsupported", f"a recipient of the kind {type(recipient).__name__}")
    missed = None
    for index, (kind, ri) in enumerate(infos):
        wrapped = _addressed(kind, ri, recipient)
        if wrapped is None:
            continue
        if kind != "kekri" and recipient.private_key is None:
            raise CmsError("recipient", "the recipient is given without its private key")
        try:
            alg = x509.AlgorithmId.read(ri["keyEncryptionAlgorithm"])
            if kind == "ktri":
                return index, _transported(alg, wrapped, recipient, providers, size), None
            if kind == "kari":
                key, sender = _agreed(alg, wrapped, ri, recipient, senders, providers)
                return index, key, sender
            name = _wrap(alg)
            provider = provider_of(providers, name)
        except CmsError as exc:
            if exc.code not in ("unsupported", "originator"):
                raise
            missed = missed or exc
            continue
        try:
            return index, provider.unwrap(name, recipient.kek, wrapped), None
        except CryptoError:
            raise uniform() from None
    raise missed or CmsError("recipient", "no RecipientInfo names this recipient")


def _wrap(alg: x509.AlgorithmId) -> str:
    """The provider's name for a key wrap; AES's has no parameters (RFC 3565 §2.3.2)."""
    name = _KW.get(alg.oid)
    if name is None or alg.parameters is not None:
        raise CmsError(
            "unsupported", f"the key wrap {alg.oid} (AES key wrap without parameters only)"
        )
    return name


# --- key transport ------------------------------------------------------------------------------


def _oaep_digest(params: bytes | None) -> str:
    """The digest of RSAES-OAEP and of its mask, which are one here; what the parameters leave out is SHA-1's."""
    if params is None:
        raise CmsError("unsupported", "RSAES-OAEP without its parameters")
    kind = "RSAES-OAEP-params"
    value = decode(modules.PSS_OAEP, kind, params, kind, strict=True)[1]
    mask, label = value["maskGenFunc"], value["pSourceFunc"]
    if oid(label["algorithm"]) != _LABEL or label.get("parameters") != b"\x04\x00":
        raise CmsError("unsupported", "RSAES-OAEP with a label")
    digest, masked = _HASH.get(oid(value["hashFunc"]["algorithm"])), None
    if oid(mask["algorithm"]) == x509.MGF1 and mask.get("parameters") is not None:
        inner, what = bytes(mask["parameters"]), "MGF1's HashAlgorithm"
        inner = decode(modules.PSS_OAEP, "HashAlgorithm", inner, what, strict=True)[1]
        masked = _HASH.get(oid(inner["algorithm"]))
    if digest is None or masked != digest:
        raise CmsError("unsupported", "RSAES-OAEP other than SHA-2 with MGF1 over the same digest")
    return digest


def _transported(alg, wrapped: bytes, recipient, providers, size: int) -> bytes:
    key = recipient.certificate.key
    if key is not None and key.name == "rsa-pss":
        # what is not made is not opened: the key is certified for signatures alone
        raise CmsError("recipient", "key transport to a key for RSASSA-PSS alone (RFC 4055 §1.2)")
    if alg.oid == x509.RSA_ENCRYPTION:
        if alg.parameters not in (None, x509.NULL):
            raise CmsError("syntax", "rsaEncryption's parameters are NULL (RFC 3370 §4.2.1)")
        name = "rsaes-pkcs1"
    elif alg.oid == RSAES_OAEP:
        name = f"rsa-oaep-{_oaep_digest(alg.parameters)}"
    else:
        raise CmsError(
            "unsupported", f"the key transport {alg.oid} (RSAES-OAEP and RSAES-PKCS1-v1_5)"
        )
    provider = provider_of(providers, name)
    try:
        if name == "rsaes-pkcs1":
            return provider.rsa_unwrap(name, recipient.private_key, wrapped, size)
        return provider.rsa_decrypt(name, recipient.private_key, wrapped)
    except CryptoError:
        raise uniform() from None


# --- key agreement ------------------------------------------------------------------------------


def _kex(cert: x509.Certificate, whose: str) -> str:
    """The provider's name for the key agreement of a certificate's key."""
    key = cert.key
    if key is not None and key.kind == "x25519":
        return "x25519"
    if key is not None and key.kind == "ec":
        return {"P-256": "ecdh-p256", "P-384": "ecdh-p384"}[key.curve]
    raise CmsError(
        "unsupported",
        f"key agreement with {whose} key, which is on neither P-256 nor P-384 nor X25519's",
    )


def _secret(provider, name: str, private: bytes, public: bytes) -> bytes:
    if name == "x25519":
        return provider.x25519(private, public)
    return provider.ecdh(name, private, public)


def _kek(provider, kdf: str, wrap: str, secret: bytes, ukm: bytes | None) -> bytes:
    """The key-encryption key (RFC 5753 §7.2 and §3.1.3, RFC 8418 §2): its own length and algorithm, and the user keying
    material, go into it; HKDF has the latter as its salt too."""
    size = ALGORITHMS[wrap].size
    shared = {
        "keyInfo": {"algorithm": oid_of(ALGORITHMS[wrap].oid)},
        "suppPubInfo": (8 * size).to_bytes(4, "big"),
    }
    if ukm is not None:
        shared["entityUInfo"] = ukm
    info = encode(modules.KEY_FORMATS, "ECC-CMS-SharedInfo", shared)
    if kdf.startswith("hkdf-"):
        return provider.hkdf(kdf, secret, ukm or b"", info, size)
    return provider.x963_kdf(kdf, secret, info, size)


def _agreed(alg, wrapped: bytes, ri: dict, recipient, senders, providers) -> tuple:
    """(the content's key, the certificate of a sender that is named by one)."""
    name = _kex(recipient.certificate, "the recipient's")
    kdf = (_WITH_X25519 if name == "x25519" else _ON_A_CURVE).get(alg.oid)
    if kdf is None or alg.parameters is None:
        raise CmsError("unsupported", f"the key agreement {alg.oid} with {name}")
    inner = decode(
        modules.CMS_ALGORITHMS, "KeyWrapAlgorithm", alg.parameters, "KeyWrapAlgorithm", strict=False
    )[1]
    wrap = _wrap(x509.AlgorithmId.read(inner))
    kex, derive, opener = (provider_of(providers, n) for n in (name, kdf, wrap))
    ukm = bytes(ri["ukm"]) if "ukm" in ri else None
    for public, sender in _sender_keys(ri["originator"], name, [*senders, *recipient.originators]):
        try:
            secret = _secret(kex, name, recipient.private_key, public)
            return opener.unwrap(wrap, _kek(derive, kdf, wrap, secret, ukm), wrapped), sender
        except CryptoError:
            continue
    raise uniform()


def _sender_keys(originator: tuple, name: str, certificates) -> list:
    """The keys that may be the sender's, each with its certificate: one, unless certificates share an identifier."""
    kind, value = originator
    if kind == "originatorKey":
        return [(_ephemeral(value, name), None)]
    if name == "x25519":
        raise CmsError(
            "syntax",
            "with X25519 the sender's key is an ephemeral one in the message (RFC 8418 §3.2)",
        )
    if kind == "issuerAndSerialNumber":
        key = (kind, name_of(value["issuer"]).key, int(value["serialNumber"]))
    else:  # by key identifier, or in the way of a later version, by which nobody is found
        key = (kind, bytes(value))
    found = [
        (cert.key.key, cert)
        for cert in identified(certificates).get(key, ())
        if cert.key is not None and cert.key.curve == ALGORITHMS[name].curve
        if cert.key_usage is None or "keyAgreement" in cert.key_usage
    ]
    if not found:
        raise CmsError(
            "originator", f"no certificate at hand is the sender's with a key for {name}"
        )
    return found[:MAX_CANDIDATES]


def _ephemeral(value: dict, name: str) -> bytes:
    """The octets of an OriginatorPublicKey (RFC 5753 §3.1.1, RFC 8418 §3.2)."""
    alg, bits = x509.AlgorithmId.read(value["algorithm"]), value["publicKey"]
    octets = bytes(bits.octets)
    if bits.unused:
        raise CmsError("syntax", "the sender's public key is a whole number of octets")
    if name == "x25519":
        size, fits = 32, alg.oid == x509.X25519 and alg.parameters is None
    else:
        curve = ALGORITHMS[name].curve
        size = 1 + 2 * CURVES[curve][0]
        # absent, NULL as older messages have it, or the curve, which is the recipient's
        curves = (None, x509.NULL, x509.named_curve(curve))
        fits = alg.oid == x509.EC_PUBLIC_KEY and alg.parameters in curves
    if not fits:
        raise CmsError(
            "syntax", f"the sender's key is of {alg.oid}, not one that agrees with a key for {name}"
        )
    if len(octets) == size + 2 and octets.startswith(bytes((4, size))):
        octets = octets[2:]  # the DER of an OCTET STRING
    if name != "x25519" and len(octets) in (1 + size // 2, 3 + size // 2):
        raise CmsError(
            "unsupported", "a compressed point (RFC 5753 §3.1.1 asks for the uncompressed form)"
        )
    if len(octets) != size or (name != "x25519" and octets[0] != 4):
        raise CmsError("syntax", f"the sender's key is {size} octets for {name}, not {len(octets)}")
    return octets


# --- for a message that is made -----------------------------------------------------------------


def _asserts(cert: x509.Certificate, usage: str, whose: str) -> None:
    """§6.2.1, §6.2.2: the certificate of the 'recipient' or 'originator' says that its key is for this, if it says what for."""
    if cert.key_usage is not None and usage not in cert.key_usage:
        raise CmsError(whose, f"the {whose}'s certificate does not assert {usage}")


def _wrap_for(size: int) -> str:
    name = f"aes-{8 * size}-kw"
    if name not in ALGORITHMS:
        raise CmsError("unsupported", f"a key wrap with a key of {size} octets")
    return name


def recipient_info(recipient, cek: bytes, provider, digest: str, originator, random) -> tuple:
    """The RecipientInfo that gives `recipient` the content's key."""
    if isinstance(recipient, KeyTransport):
        return "ktri", _transport_info(recipient, cek, provider, digest)
    if isinstance(recipient, KeyAgreement):
        return "kari", _agreement_info(recipient, cek, provider, digest, originator, random)
    if isinstance(recipient, Kek):
        name = _wrap_for(len(recipient.kek))
        return "kekri", {
            "version": 4,
            "kekid": {"keyIdentifier": recipient.key_id},
            "keyEncryptionAlgorithm": {"algorithm": oid_of(ALGORITHMS[name].oid)},
            "encryptedKey": provider.wrap(name, recipient.kek, cek),
        }
    raise CmsError("unsupported", f"a recipient of the kind {type(recipient).__name__}")


def _transport_info(recipient: KeyTransport, cek: bytes, provider, digest: str) -> dict:
    cert = recipient.certificate
    if cert.key is None or cert.key.kind != "rsa":
        raise CmsError("unsupported", "key transport to a key other than RSA")
    if cert.key.name == "rsa-pss":
        raise CmsError("recipient", "key transport to a key for RSASSA-PSS alone (RFC 4055 §1.2)")
    _asserts(cert, "keyEncipherment", "recipient")
    if recipient.scheme == "pkcs1":
        name, alg = (
            "rsaes-pkcs1",
            {"algorithm": oid_of(x509.RSA_ENCRYPTION), "parameters": x509.NULL},
        )
    elif recipient.scheme == "oaep":
        name = f"rsa-oaep-{digest}"
        hash_id = {"algorithm": oid_of(ALGORITHMS[digest].oid)}
        mgf = {
            "algorithm": oid_of(x509.MGF1),
            "parameters": encode(modules.PSS_OAEP, "HashAlgorithm", hash_id),
        }
        params = encode(
            modules.PSS_OAEP, "RSAES-OAEP-params", {"hashFunc": hash_id, "maskGenFunc": mgf}
        )
        alg = {"algorithm": oid_of(RSAES_OAEP), "parameters": params}
    else:
        raise CmsError("unsupported", f"the key transport {recipient.scheme!r:.80}")
    return {
        "version": 0,
        "rid": issuer_and_serial(cert),
        "keyEncryptionAlgorithm": alg,
        "encryptedKey": provider.rsa_encrypt(name, cert.key.key, cek),
    }


def _agreement_info(
    recipient: KeyAgreement, cek: bytes, provider, digest: str, originator, random
) -> dict:
    cert = recipient.certificate
    name = _kex(cert, "the recipient's")
    _asserts(cert, "keyAgreement", "recipient")
    if originator is None:  # a key of this message alone (RFC 8418 §2), kept nowhere
        private, public = provider.ephemeral(name, random=random)
        kind = x509.X25519 if name == "x25519" else x509.EC_PUBLIC_KEY
        sender = (
            "originatorKey",
            {"algorithm": {"algorithm": oid_of(kind)}, "publicKey": BitString(public, 0)},
        )
    else:
        if name == "x25519" or _kex(originator.certificate, "the sender's") != name:
            raise CmsError(
                "originator",
                f"a sender's own key agrees with one on its curve, P-256 or P-384 (RFC 6278 §2.2), not {name}",
            )
        _asserts(originator.certificate, "keyAgreement", "originator")
        if originator.private_key is None:
            raise CmsError("originator", "the sender is given without its private key")
        private, sender = originator.private_key, issuer_and_serial(originator.certificate)
    wrap = _wrap_for(len(cek))  # of the content's own key size (RFC 8551 §2.3)
    kdf = f"{'hkdf' if name == 'x25519' else 'x963-kdf'}-{digest}"
    # no longer than the key that it goes into (RFC 8418 §2), and new for each recipient
    ukm = random(ALGORITHMS[wrap].size)
    secret = _secret(provider, name, private, cert.key.key)
    key_wrap = encode(
        modules.CMS_ALGORITHMS, "KeyWrapAlgorithm", {"algorithm": oid_of(ALGORITHMS[wrap].oid)}
    )
    return {
        "version": 3,
        "originator": sender,
        "ukm": ukm,
        "keyEncryptionAlgorithm": {"algorithm": oid_of(_SCHEME_OF[kdf]), "parameters": key_wrap},
        "recipientEncryptedKeys": [
            {
                "rid": issuer_and_serial(cert),
                "encryptedKey": provider.wrap(wrap, _kek(provider, kdf, wrap, secret, ukm), cek),
            }
        ],
    }
