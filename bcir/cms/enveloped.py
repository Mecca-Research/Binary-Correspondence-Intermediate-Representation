"""IF-21: CMS EnvelopedData (RFC 5652 §6) and AuthEnvelopedData (RFC 5083).

Content encryption is AES-CBC in EnvelopedData, and AES-GCM (RFC 5084) or ChaCha20-Poly1305 (RFC 8103) in
AuthEnvelopedData, where the authenticated attributes' DER with the SET OF tag is the additional authenticated data
(RFC 5083 §2.2). Who a message is for, and how its key reaches each of them, is `bcir.cms.recipients`. Every refusal of a
cryptographic step is the same (`decrypt`), so an error never says which step failed: AES-CBC is unauthenticated, and a
padding oracle needs exactly that difference. One difference is left with it: a wrong key that RSAES-PKCS1-v1_5 hides gives
content that ends in a padding by chance, once in some 256 messages, and is garbage then; AuthEnvelopedData has no such case.

What both ends hold to, beyond their syntax: the authenticated attributes are there where the content is not id-data
(RFC 5083 §2.1), a contentType attribute is the type of the content, and the tag has the length that the algorithm's
parameters say, of 96 bits at the least. AES-GCM is written with a tag of 128 bits and read with any of RFC 5084's.
"""

from __future__ import annotations

import dataclasses
import os

from bcir.asn1.tags import TagClass
from bcir.cms import modules
from bcir.cms.recipients import (
    Kek,
    KeyAgreement,
    KeyTransport,
    content_key,
    provider_of,
    read_infos,
    recipient_info,
    uniform,
)
from bcir.cms.signed import (
    CONTENT_TYPE,
    ID_AUTH_ENVELOPED_DATA,
    ID_DATA,
    ID_ENVELOPED_DATA,
    CmsError,
    as_choice,
    attributes_of,
    certificates_of,
    decode,
    encode,
    field,
    oid,
    oid_of,
    tree,
    unprotected_of,
    without,
)
from bcir.crypto.policy import ALGORITHMS, CryptoError
from bcir.pkix import x509

GCM_MODULE = "rfc5911/CMS-AES-CCM-and-AES-GCM-2009"

_CBC = {ALGORITHMS[n].oid: n for n in ("aes-128-cbc", "aes-192-cbc", "aes-256-cbc")}
_AEAD = {
    ALGORITHMS[n].oid: n for n in ("aes-128-gcm", "aes-192-gcm", "aes-256-gcm", "chacha20-poly1305")
}


@dataclasses.dataclass
class Opened:
    content_type: str
    content: bytes
    authenticated: bool
    recipient: int  # which RecipientInfo gave the key
    attributes: dict  # the authenticated attributes, attribute OID -> list of DER values
    #: The certificate whose key the sender agreed with, where the message names one (RFC 6278). Only the holder of that key,
    #: or the recipient itself, can have made the message's key; whether the certificate has a path is the caller's to ask.
    originator: x509.Certificate | None = None


def open_message(der: bytes, recipient, providers) -> Opened:
    """The content of an EnvelopedData or AuthEnvelopedData, for `recipient`."""
    _, info = decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=False)
    kind = oid(info["contentType"])
    if kind not in (ID_ENVELOPED_DATA, ID_AUTH_ENVELOPED_DATA):
        raise CmsError(
            "syntax", f"the content type {kind} is neither EnvelopedData nor AuthEnvelopedData"
        )
    authenticated = kind == ID_AUTH_ENVELOPED_DATA
    name = "AuthEnvelopedData" if authenticated else "EnvelopedData"
    node = tree(info["content"], name)
    infos = next(
        (c for c in node.children if c.tag.cls == TagClass.UNIVERSAL and c.tag.number == 17), None
    )
    sender = field(node, 0)
    module = modules.AUTH_ENVELOPED if authenticated else modules.CMS
    env = without(module, name, node, (infos, sender))
    if int(env["version"]) not in ((0,) if authenticated else (0, 2, 3, 4)):
        raise CmsError("unsupported", f"an {name} of version {int(env['version'])}")
    if infos is None or not infos.children:
        raise CmsError("syntax", f"an {name} for no recipient (RFC 5652 §6.1)")
    eci = env["authEncryptedContentInfo" if authenticated else "encryptedContentInfo"]
    if "encryptedContent" not in eci:
        raise CmsError("unsupported", "detached encrypted content")
    unprotected_of(
        env.get("unauthAttrs" if authenticated else "unprotectedAttrs", ()), "unprotected"
    )
    content_type = oid(eci["contentType"])
    alg = x509.AlgorithmId.read(eci["contentEncryptionAlgorithm"])
    ciphertext = bytes(eci["encryptedContent"])
    aad, attributes = b"", {}
    if authenticated:
        cipher, start, tag_size = _authenticated(alg)
        mac = bytes(env["mac"])
        if len(mac) != tag_size:
            raise CmsError(
                "syntax", f"a mac of {len(mac)} octets where the algorithm has {tag_size}"
            )
        if field(node, 1) is not None:
            aad, attributes = attributes_of(field(node, 1), "authenticated")
        elif content_type != ID_DATA:
            raise CmsError(
                "attributes",
                "content other than id-data without authenticated attributes (RFC 5083 §2.1)",
            )
        _of_this_type(attributes, content_type)
    else:
        cipher = _CBC.get(alg.oid)
        if cipher is None or alg.parameters is None:
            raise CmsError(
                "unsupported", f"the content encryption {alg.oid} in EnvelopedData (AES-CBC only)"
            )
        start = bytes(decode(modules.CMS_ALGORITHMS, "IV", alg.parameters, "IV", strict=True)[1])
    provider = provider_of(providers, cipher)
    index, key, originator = content_key(
        read_infos(infos),
        recipient,
        certificates_of(field(sender, 0))[0],
        providers,
        ALGORITHMS[cipher].size,
    )
    try:
        if authenticated:
            content = provider.open(cipher, key, start, aad, ciphertext + mac, tag_size=tag_size)
        else:
            content = provider.decrypt(cipher, key, start, ciphertext)
    except CryptoError:
        raise uniform() from None
    return Opened(content_type, content, authenticated, index, attributes, originator)


def _authenticated(alg: x509.AlgorithmId) -> tuple[str, bytes, int]:
    """(the provider's name, the nonce, the tag's octets) of a content-authenticated-encryption algorithm."""
    name = _AEAD.get(alg.oid)
    if name is None or alg.parameters is None:
        raise CmsError(
            "unsupported",
            f"the content encryption {alg.oid} in AuthEnvelopedData (AES-GCM and ChaCha20-Poly1305)",
        )
    if name == "chacha20-poly1305":
        kind = "AEADChaCha20Poly1305Nonce"
        nonce = bytes(decode(modules.KEY_FORMATS, kind, alg.parameters, kind, strict=True)[1])
        size = 16
    else:
        kind = "GCMParameters"
        params = decode(GCM_MODULE, kind, alg.parameters, kind, strict=True)[1]
        nonce, size = bytes(params["aes-nonce"]), int(params["aes-ICVlen"])
        if not 12 <= size <= 16:
            raise CmsError(
                "syntax", f"an AES-GCM tag of {size} octets (RFC 5084 §3.2 has 12 to 16)"
            )
    if len(nonce) != 12:
        raise CmsError("unsupported", f"{name} with a nonce of {len(nonce)} octets, not 12")
    return name, nonce, size


def _of_this_type(attributes: dict, content_type: str) -> None:
    """RFC 5652 §11.1: a contentType attribute has the type of the content that it stands beside."""
    if CONTENT_TYPE in attributes:
        value = attributes[CONTENT_TYPE][0]
        said = oid(decode(modules.CMS, "ContentType", value, "contentType", strict=True)[1])
        if said != content_type:
            raise CmsError("attributes", f"the contentType attribute is {said}, not {content_type}")


def make(
    content: bytes,
    recipients,
    provider,
    *,
    cipher: str = "aes-256-cbc",
    digest: str = "sha256",
    content_type: str = ID_DATA,
    originator: KeyAgreement | None = None,
    random=os.urandom,
) -> bytes:
    """A DER ContentInfo holding an EnvelopedData (AES-CBC) or AuthEnvelopedData (AES-GCM, ChaCha20-Poly1305). `digest` is
    that of RSAES-OAEP and of the key derivation. With `originator`, the sender's own key agrees with those of the
    recipients (RFC 6278), in place of a fresh one for each."""
    alg = ALGORITHMS.get(cipher)
    if alg is None or alg.oid not in _CBC | _AEAD:
        raise CmsError("unsupported", f"the content encryption {cipher!r:.80}")
    if digest not in ("sha256", "sha384", "sha512"):
        raise CmsError("unsupported", f"key management with the digest {digest!r:.80}")
    recipients = list(recipients)
    if not recipients:
        raise CmsError("recipient", "an envelope is for one recipient at least (RFC 5652 §6.1)")
    if originator is not None and not any(isinstance(r, KeyAgreement) for r in recipients):
        raise CmsError("originator", "a sender's key, and no recipient whose key agrees with it")
    key = random(alg.size)
    env: dict = {
        "recipientInfos": [
            recipient_info(r, key, provider, digest, originator, random) for r in recipients
        ]
    }
    if originator is not None:
        env["originatorInfo"] = {"certs": [as_choice(originator.certificate)]}
    eci = {"contentType": oid_of(content_type)}
    if alg.oid in _CBC:
        start = random(16)
        parameters = encode(modules.CMS_ALGORITHMS, "IV", start)
        eci["encryptedContent"] = provider.encrypt(cipher, key, start, content)
        plain = originator is None and all(kind == "ktri" for kind, _ in env["recipientInfos"])
        env |= {"version": 0 if plain else 2, "encryptedContentInfo": eci}  # §6.1
        module, name, outer = modules.CMS, "EnvelopedData", ID_ENVELOPED_DATA
    else:
        start, aad = random(12), b""
        if cipher == "chacha20-poly1305":
            parameters = encode(modules.KEY_FORMATS, "AEADChaCha20Poly1305Nonce", start)
        else:
            parameters = encode(GCM_MODULE, "GCMParameters", {"aes-nonce": start, "aes-ICVlen": 16})
        if content_type != ID_DATA:  # RFC 5083 §2.1
            said = encode(modules.CMS, "ContentType", oid_of(content_type))
            env["authAttrs"] = [{"attrType": oid_of(CONTENT_TYPE), "attrValues": [said]}]
            aad = encode(modules.CMS, "AuthAttributes", env["authAttrs"])
        sealed = provider.seal(cipher, key, start, aad, content)
        eci["encryptedContent"] = sealed[:-16]
        env |= {"version": 0, "authEncryptedContentInfo": eci, "mac": sealed[-16:]}
        module, name, outer = modules.AUTH_ENVELOPED, "AuthEnvelopedData", ID_AUTH_ENVELOPED_DATA
    eci["contentEncryptionAlgorithm"] = {"algorithm": oid_of(alg.oid), "parameters": parameters}
    body = encode(module, name, env)
    return encode(modules.CMS, "ContentInfo", {"contentType": oid_of(outer), "content": body})


__all__ = ["CmsError", "Kek", "KeyAgreement", "KeyTransport", "Opened", "make", "open_message"]
