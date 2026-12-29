"""IF-21: CMS EnvelopedData (RFC 5652 §6) and AuthEnvelopedData (RFC 5083), opened and made.

Recipients: key transport with RSAES-OAEP (RFC 3560; SHA-2 with MGF1 over the same digest, the
empty label) and previously distributed keys wrapped with AES key wrap (RFC 3394, RFC 3565).
Content: AES-CBC with PKCS #7 padding in EnvelopedData (RFC 3565), AES-GCM with a 16-octet tag
in AuthEnvelopedData (RFC 5084), whose authenticated attributes are its additional data in DER
with the SET OF tag (RFC 5083 §2.2), the same rule as SignedData's.

Every failure to open is one refusal (`decrypt`), whatever failed (the key transport, the key
unwrap, the padding, the tag): a recipient learns nothing from how a message failed, and no
padding or key-transport oracle is offered. A recipient the message does not name is `recipient`.
"""

from __future__ import annotations

import dataclasses
import os

from bcir.asn1.codec import Oid
from bcir.asn1.tags import Tag, TagClass
from bcir.asn1.tlv import Tlv, encode_tlv
from bcir.cms import modules
from bcir.cms.signed import (
    ID_AUTH_ENVELOPED_DATA,
    ID_DATA,
    ID_ENVELOPED_DATA,
    CmsError,
    _cert_value,
    decode,
    encode,
    oid,
)
from bcir.crypto.policy import CryptoError
from bcir.crypto.provider import RsaPrivateKey
from bcir.pkix import x509

GCM_MODULE = "rfc5911/CMS-AES-CCM-and-AES-GCM-2009"
OAEP_MODULE = "rfc5912/PKIX1-PSS-OAEP-Algorithms-2009"
RSAES_OAEP = "1.2.840.113549.1.1.7"
_CBC = {
    "2.16.840.1.101.3.4.1.2": "aes-128-cbc",
    "2.16.840.1.101.3.4.1.22": "aes-192-cbc",
    "2.16.840.1.101.3.4.1.42": "aes-256-cbc",
}
_GCM = {
    "2.16.840.1.101.3.4.1.6": "aes-128-gcm",
    "2.16.840.1.101.3.4.1.26": "aes-192-gcm",
    "2.16.840.1.101.3.4.1.46": "aes-256-gcm",
}
_KW = {
    "2.16.840.1.101.3.4.1.5": "aes-128-kw",
    "2.16.840.1.101.3.4.1.25": "aes-192-kw",
    "2.16.840.1.101.3.4.1.45": "aes-256-kw",
}
_HASH = {
    "2.16.840.1.101.3.4.2.1": "sha256",
    "2.16.840.1.101.3.4.2.2": "sha384",
    "2.16.840.1.101.3.4.2.3": "sha512",
}
_MGF1 = "1.2.840.113549.1.1.8"
_KEY_SIZE = {"aes-128": 16, "aes-192": 24, "aes-256": 32}


def _oid_of(text: str) -> Oid:
    return Oid(int(a) for a in text.split("."))


@dataclasses.dataclass(frozen=True)
class KeyTransport:
    """A recipient that holds a certificate's RSA private key."""

    certificate: x509.Certificate
    private_key: RsaPrivateKey | None = None


@dataclasses.dataclass(frozen=True)
class Kek:
    """A recipient that holds a previously distributed key-encryption key."""

    key_id: bytes
    kek: bytes


@dataclasses.dataclass
class Opened:
    content_type: str
    content: bytes
    authenticated: bool
    recipient: int
    attributes: dict


def _uniform() -> CmsError:
    return CmsError("decrypt", "the message does not open with this recipient's key")


def _oaep_digest(params: bytes | None) -> str:
    if params is None:
        raise CmsError("unsupported", "RSAES-OAEP with its SHA-1 defaults")
    value = decode(OAEP_MODULE, "RSAES-OAEP-params", params, "RSAES-OAEP-params", strict=True)[1]
    digest = _HASH.get(oid(value.get("hashFunc", {}).get("algorithm", (1, 3, 14, 3, 2, 26))))
    mgf = value.get("maskGenFunc", {})
    mgf_hash = None
    if mgf and oid(mgf["algorithm"]) == _MGF1 and mgf.get("parameters") is not None:
        mgf_hash = _HASH.get(".".join(map(str, x509._mgf_hash_oid(bytes(mgf["parameters"])))))
    source = value.get("pSourceFunc")
    if source is not None and bytes(source.get("parameters", b"\x04\x00")) not in (
        b"\x04\x00",
        b"",
    ):
        raise CmsError("unsupported", "RSAES-OAEP with a label")
    if digest is None or mgf_hash != digest:
        raise CmsError("unsupported", "RSAES-OAEP other than SHA-2 with MGF1 over the same digest")
    return digest


def _content_key(info: dict, recipient, providers) -> tuple[int, bytes]:
    """(index, content-encryption key) from the RecipientInfo that names `recipient`."""
    for index, (kind, ri) in enumerate(info["recipientInfos"]):
        if kind == "ktri" and isinstance(recipient, KeyTransport):
            rkind, rid = ri["rid"]
            cert = recipient.certificate
            if rkind == "issuerAndSerialNumber":
                named = (
                    x509._name(rid["issuer"]).matches(cert.issuer)
                    and int(rid["serialNumber"]) == cert.serial
                )
            else:  # and none is named in the way of a later version (`schema.Later`)
                named = rkind == "subjectKeyIdentifier" and bytes(rid) == cert.subject_key_id
            if not named:
                continue
            alg = x509.AlgorithmId.read(ri["keyEncryptionAlgorithm"])
            if alg.oid != RSAES_OAEP:
                raise CmsError("unsupported", f"the key transport {alg.oid} (RSAES-OAEP only)")
            name = f"rsa-oaep-{_oaep_digest(alg.parameters)}"
            provider = _provider(providers, name)
            try:
                return index, provider.rsa_decrypt(
                    name, recipient.private_key, bytes(ri["encryptedKey"])
                )
            except CryptoError:
                raise _uniform() from None
        if kind == "kekri" and isinstance(recipient, Kek):
            if bytes(ri["kekid"]["keyIdentifier"]) != recipient.key_id:
                continue
            alg = x509.AlgorithmId.read(ri["keyEncryptionAlgorithm"])
            name = _KW.get(alg.oid)
            if name is None or alg.parameters is not None:
                raise CmsError(
                    "unsupported", f"the key-encryption algorithm {alg.oid} (AES key wrap only)"
                )
            try:
                return index, _provider(providers, name).unwrap(
                    name, recipient.kek, bytes(ri["encryptedKey"])
                )
            except CryptoError:
                raise _uniform() from None
    raise CmsError("recipient", "no RecipientInfo names this recipient")


def _provider(providers, name: str):
    found = next((p for p in providers if p.supports(name)), None)
    if found is None:
        raise CmsError("unsupported", f"no provider implements {name}")
    return found


def _auth_attributes(node: Tlv | None) -> tuple[bytes, dict]:
    """The authenticated attributes as AES-GCM's additional data: their DER with the SET OF tag."""
    if node is None:
        return b"", {}
    der = encode_tlv(Tlv(Tag(TagClass.UNIVERSAL, 17, True), children=node.children))
    values = decode(modules.CMS, "SignedAttributes", der, "AuthAttributes", strict=False)[1]
    if encode(modules.CMS, "SignedAttributes", values) != der:
        raise CmsError("attributes", "the authenticated attributes are not DER (RFC 5083 §2.2)")
    return der, {oid(a["attrType"]): [bytes(v) for v in a["attrValues"]] for a in values}


def open_message(der: bytes, recipient, providers) -> Opened:
    """The content of an EnvelopedData or AuthEnvelopedData, for `recipient`."""
    _, info = decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=False)
    kind = oid(info["contentType"])
    body = bytes(info["content"])
    if kind == ID_ENVELOPED_DATA:
        node, env = decode(modules.CMS, "EnvelopedData", body, "EnvelopedData", strict=False)
        authenticated = False
    elif kind == ID_AUTH_ENVELOPED_DATA:
        node, env = decode(
            modules.AUTH_ENVELOPED, "AuthEnvelopedData", body, "AuthEnvelopedData", strict=False
        )
        authenticated = True
    else:
        raise CmsError(
            "syntax", f"the content type {kind} is neither EnvelopedData nor AuthEnvelopedData"
        )
    eci = env["authEncryptedContentInfo"] if authenticated else env["encryptedContentInfo"]
    if "encryptedContent" not in eci:
        raise CmsError("unsupported", "detached encrypted content")
    alg = x509.AlgorithmId.read(eci["contentEncryptionAlgorithm"])
    ciphertext = bytes(eci["encryptedContent"])
    index, cek = _content_key(env, recipient, providers)
    if authenticated:
        name = _GCM.get(alg.oid)
        if name is None or alg.parameters is None:
            raise CmsError(
                "unsupported",
                f"the content encryption {alg.oid} in AuthEnvelopedData (AES-GCM only)",
            )
        params = decode(GCM_MODULE, "GCMParameters", alg.parameters, "GCMParameters", strict=True)[
            1
        ]
        if int(params.get("aes-ICVlen", 12)) != 16 or len(bytes(params["aes-nonce"])) != 12:
            raise CmsError("unsupported", "AES-GCM other than a 12-octet nonce and a 16-octet tag")
        attr_node = next(
            (c for c in node.children if c.tag.cls == TagClass.CONTEXT and c.tag.number == 1), None
        )
        aad, attributes = _auth_attributes(attr_node)
        try:
            content = _provider(providers, name).open(
                name, cek, bytes(params["aes-nonce"]), aad, ciphertext + bytes(env["mac"])
            )
        except CryptoError:
            raise _uniform() from None
    else:
        name = _CBC.get(alg.oid)
        if name is None or alg.parameters is None:
            raise CmsError("unsupported", f"the content encryption {alg.oid} (AES-CBC only)")
        iv = decode(modules.CMS_ALGORITHMS, "IV", alg.parameters, "IV", strict=True)[1]
        try:
            content = _provider(providers, name).decrypt(name, cek, bytes(iv), ciphertext)
        except CryptoError:
            raise _uniform() from None
        attributes = {}
    return Opened(oid(eci["contentType"]), content, authenticated, index, attributes)


def _recipient_info(recipient, cek: bytes, provider, digest: str) -> tuple:
    if isinstance(recipient, KeyTransport):
        cert = recipient.certificate
        if cert.key is None or cert.key.kind != "rsa":
            raise CmsError("unsupported", "key transport to a key other than RSA")
        name = f"rsa-oaep-{digest}"
        hash_id = {"algorithm": _oid_of({v: k for k, v in _HASH.items()}[digest])}
        params = encode(
            OAEP_MODULE,
            "RSAES-OAEP-params",
            {
                "hashFunc": hash_id,
                "maskGenFunc": {
                    "algorithm": _oid_of(_MGF1),
                    "parameters": encode(OAEP_MODULE, "HashAlgorithm", hash_id),
                },
            },
        )
        issuer = _cert_value(cert)["toBeSigned"]["issuer"]
        return (
            "ktri",
            {
                "version": 0,
                "rid": ("issuerAndSerialNumber", {"issuer": issuer, "serialNumber": cert.serial}),
                "keyEncryptionAlgorithm": {"algorithm": _oid_of(RSAES_OAEP), "parameters": params},
                "encryptedKey": provider.rsa_encrypt(name, cert.key.key, cek),
            },
        )
    if isinstance(recipient, Kek):
        size = len(recipient.kek)
        name = {16: "aes-128-kw", 24: "aes-192-kw", 32: "aes-256-kw"}[size]
        kw_oid = {v: k for k, v in _KW.items()}[name]
        return (
            "kekri",
            {
                "version": 4,
                "kekid": {"keyIdentifier": recipient.key_id},
                "keyEncryptionAlgorithm": {"algorithm": _oid_of(kw_oid)},
                "encryptedKey": provider.wrap(name, recipient.kek, cek),
            },
        )
    raise CmsError("unsupported", f"a recipient of the kind {type(recipient).__name__}")


def make(
    content: bytes,
    recipients,
    provider,
    *,
    cipher: str = "aes-256-cbc",
    digest: str = "sha256",
    content_type: str = ID_DATA,
    random=os.urandom,
) -> bytes:
    """A DER ContentInfo holding an EnvelopedData (AES-CBC) or AuthEnvelopedData (AES-GCM)."""
    cek = random(_KEY_SIZE[cipher[:7]])
    infos = [_recipient_info(r, cek, provider, digest) for r in recipients]
    version = 2 if any(kind != "ktri" for kind, _ in infos) else 0
    ctype = _oid_of(content_type)
    if cipher.endswith("-cbc"):
        iv = random(16)
        alg = {
            "algorithm": _oid_of({v: k for k, v in _CBC.items()}[cipher]),
            "parameters": encode(modules.CMS_ALGORITHMS, "IV", iv),
        }
        env = {
            "version": version,
            "recipientInfos": infos,
            "encryptedContentInfo": {
                "contentType": ctype,
                "contentEncryptionAlgorithm": alg,
                "encryptedContent": provider.encrypt(cipher, cek, iv, content),
            },
        }
        body = encode(modules.CMS, "EnvelopedData", env)
        outer = ID_ENVELOPED_DATA
    elif cipher.endswith("-gcm"):
        nonce = random(12)
        alg = {
            "algorithm": _oid_of({v: k for k, v in _GCM.items()}[cipher]),
            "parameters": encode(
                GCM_MODULE, "GCMParameters", {"aes-nonce": nonce, "aes-ICVlen": 16}
            ),
        }
        sealed = provider.seal(cipher, cek, nonce, b"", content)
        env = {
            "version": 0,
            "recipientInfos": infos,
            "authEncryptedContentInfo": {
                "contentType": ctype,
                "contentEncryptionAlgorithm": alg,
                "encryptedContent": sealed[:-16],
            },
            "mac": sealed[-16:],
        }
        body = encode(modules.AUTH_ENVELOPED, "AuthEnvelopedData", env)
        outer = ID_AUTH_ENVELOPED_DATA
    else:
        raise CmsError("unsupported", f"the content encryption {cipher}")
    return encode(modules.CMS, "ContentInfo", {"contentType": _oid_of(outer), "content": body})
