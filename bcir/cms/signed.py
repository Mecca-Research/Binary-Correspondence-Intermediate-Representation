"""IF-21: CMS SignedData (RFC 5652 §5), verified and signed.

A message is read in two passes, reported apart: its syntax (`read_signed`, which needs no key
and verifies nothing), and its signatures (`verify`, which reports per signer whether the digest
and the signature verify, through IF-19's providers, and, given trust anchors, whether the
signer's certificate has a path). A syntax-only result is never a verified one.

The outer structure may be BER, as CMS allows a sender; the signed attributes may not: §5.4
signs their DER encoding with the SET OF tag, so a signer whose attributes are not DER is refused
(the signed-attributes DER rule), and the attributes the verifier hashes are re-derived from the
DER, never taken from the sender's octets. With signed attributes, contentType and messageDigest
are each present exactly once with one value, contentType equals eContentType, and
messageDigest equals the digest of the content. Without them, the content type is id-data.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib

from bcir.asn1.codec import Oid, Strictness
from bcir.asn1.tags import Tag, TagClass
from bcir.asn1.tlv import Tlv, decode_one, encode_tlv
from bcir.asn1.values import BitString
from bcir.cms import modules
from bcir.crypto.policy import ALGORITHMS, CryptoError
from bcir.pkix import path as pkix_path
from bcir.pkix import x509
from bcir.refusals import Refusal, held

ID_DATA, ID_SIGNED_DATA = "1.2.840.113549.1.7.1", "1.2.840.113549.1.7.2"
ID_ENVELOPED_DATA, ID_AUTH_ENVELOPED_DATA = "1.2.840.113549.1.7.3", "1.2.840.113549.1.9.16.1.23"
CONTENT_TYPE, MESSAGE_DIGEST, SIGNING_TIME = (
    "1.2.840.113549.1.9.3",
    "1.2.840.113549.1.9.4",
    "1.2.840.113549.1.9.5",
)
MAX_MESSAGE = 64 << 20
#: The most signers of one message: each may ask for a digest of the whole content (one without signed attributes) and for a
#: path of its own.
MAX_SIGNERS = 256

DIGESTS = {
    "2.16.840.1.101.3.4.2.1": "sha256",
    "2.16.840.1.101.3.4.2.2": "sha384",
    "2.16.840.1.101.3.4.2.3": "sha512",
    "2.16.840.1.101.3.4.2.8": "sha3-256",
    "2.16.840.1.101.3.4.2.9": "sha3-384",
    "2.16.840.1.101.3.4.2.10": "sha3-512",
}
DIGEST_OIDS = {v: k for k, v in DIGESTS.items()}
_RSA_SIGN = {
    "sha256": "1.2.840.113549.1.1.11",
    "sha384": "1.2.840.113549.1.1.12",
    "sha512": "1.2.840.113549.1.1.13",
}
_ECDSA_SIGN = {
    "sha256": "1.2.840.10045.4.3.2",
    "sha384": "1.2.840.10045.4.3.3",
    "sha512": "1.2.840.10045.4.3.4",
}

#: Every refusal, by the part of the message it concerns.
CODES = {
    "syntax": "the message is not a SignedData of this profile",
    "attributes": "the signed attributes break §5.3 or §5.4 (DER, contentType, messageDigest)",
    "digest": "the content's digest is not the messageDigest",
    "signature": "the signature does not verify",
    "unknown-signer": "no certificate in the message or given identifies the signer",
    "unsupported": "an algorithm or form this implementation does not support",
    "path": "the signer's certificate has no valid path to a trust anchor",
}


class CmsError(Refusal):
    def __init__(self, code: str, detail: str = "") -> None:
        if code not in CODES and code not in ("decrypt", "recipient"):
            raise ValueError(f"unknown CMS code {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = held(detail)


def oid(value) -> str:
    return ".".join(str(int(a)) for a in value)


def decode(module: str, name: str, der: bytes, what: str, *, strict: bool):
    """(TLV, value) of `der`; with `strict`, DER only (re-encoding reproduces the octets)."""
    der = bytes(der)
    if len(der) > MAX_MESSAGE:
        raise CmsError("syntax", f"{what}: {len(der)} octets is past the bound {MAX_MESSAGE}")
    try:
        node = decode_one(der)
        type_ = modules.type_(module, name)
        value = type_.decode(node, strictness=Strictness.DER if strict else Strictness.BER)
        if strict and encode_tlv(type_.encode(value)) != der:
            raise CmsError("syntax", f"{what}: not the DER encoding of its value")
    except CmsError:
        raise
    except Exception as exc:  # the decoder's refusal, structured (L1)
        raise CmsError("syntax", f"{what}: {type(exc).__name__}: {exc}") from None
    return node, value


def encode(module: str, name: str, value) -> bytes:
    return encode_tlv(modules.type_(module, name).encode(value))


@dataclasses.dataclass
class Signer:
    index: int
    version: int
    #: ('issuerAndSerialNumber', (Name, serial)), ('subjectKeyIdentifier', bytes), or what a later
    #: version has there, a `schema.Later` and its octets: that names nobody whom this one can find.
    sid: tuple
    digest: str | None
    signature_algorithm: x509.AlgorithmId
    signed_attributes: bytes | None  # their DER as a SET (what is signed), or None
    attributes: dict  # attribute OID -> list of DER values
    signature: bytes
    problem: str | None = None  # a syntax refusal of this signer alone


@dataclasses.dataclass
class SignedMessage:
    """The syntax of a SignedData: what was read, nothing verified."""

    version: int
    content_type: str
    content: bytes | None
    digest_algorithms: tuple
    certificates: list
    certificate_problems: list
    signers: list


@dataclasses.dataclass
class SignerResult:
    index: int
    syntax: str  # 'ok' or a refusal of this signer's syntax
    code: str  # 'ok' or a code of `CODES`
    detail: str = ""
    verified: object = None  # the provider's `Verified` record
    certificate: x509.Certificate | None = None
    path: object = None  # a bcir.pkix.path.Result, when anchors were given

    @property
    def ok(self) -> bool:
        return self.code == "ok"


@dataclasses.dataclass
class SignedResult:
    message: SignedMessage
    signers: list

    @property
    def verified(self) -> bool:
        """Every signer verified (and, where anchors were given, has a path): never True for a
        message whose signatures were not checked."""
        return bool(self.signers) and all(s.ok for s in self.signers)


def _attributes(node: Tlv) -> tuple[bytes, dict]:
    """The signed attributes' DER as a SET (§5.4), each attribute once, each type's values."""
    as_set = Tlv(Tag(TagClass.UNIVERSAL, 17, True), children=node.children)
    der = encode_tlv(as_set)
    _, values = decode(modules.CMS, "SignedAttributes", der, "SignedAttributes", strict=False)
    canonical = encode(modules.CMS, "SignedAttributes", values)
    if canonical != der:
        raise CmsError(
            "attributes",
            "the signed attributes are not DER (§5.3: the SET OF is sorted, no DEFAULT written)",
        )
    out: dict = {}
    for attr in values:
        key = oid(attr["attrType"])
        if key in out:
            raise CmsError("attributes", f"the attribute {key} appears twice")
        out[key] = [bytes(v) for v in attr["attrValues"]]
    return der, out


def read_signed(der: bytes) -> SignedMessage:
    """The syntax of a ContentInfo holding a SignedData. Verifies nothing."""
    _, info = decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=False)
    if oid(info["contentType"]) != ID_SIGNED_DATA:
        raise CmsError("syntax", f"the content type {oid(info['contentType'])} is not SignedData")
    node, sd = decode(modules.CMS, "SignedData", bytes(info["content"]), "SignedData", strict=False)
    encap = sd["encapContentInfo"]
    content = bytes(encap["eContent"]) if "eContent" in encap else None
    certificates, problems = [], []
    holder = next(
        (c for c in node.children if c.tag.cls == TagClass.CONTEXT and c.tag.number == 0), None
    )
    for child in holder.children if holder is not None else ():
        if child.tag.cls != TagClass.UNIVERSAL or child.tag.number != 16:
            continue  # an attribute or other certificate format: not a public-key certificate
        try:
            certificates.append(x509.read_certificate(encode_tlv(child)))
        except x509.PkixError as exc:
            problems.append(f"{exc.code}: {exc.detail}")
    signer_nodes = node.children[-1].children
    if len(signer_nodes) > MAX_SIGNERS:
        raise CmsError("syntax", f"{len(signer_nodes)} signers is past the bound {MAX_SIGNERS}")
    signers = []
    for i, (si, si_node) in enumerate(zip(sd["signerInfos"], signer_nodes)):
        problem, signed, attrs = None, None, {}
        kind, sid_value = si["sid"]
        if kind == "issuerAndSerialNumber":
            sid = (kind, (x509._name(sid_value["issuer"]), int(sid_value["serialNumber"])))
            expected_version = 1
        else:
            sid = (kind, bytes(sid_value))
            expected_version = 3 if kind == "subjectKeyIdentifier" else int(si["version"])
        if int(si["version"]) != expected_version:
            problem = f"a SignerInfo with a {kind} is version {expected_version} (§5.3)"
        if "signedAttrs" in si:
            try:  # the fourth of a SignerInfo: a subjectKeyIdentifier, the second, has the tag [0] too
                signed, attrs = _attributes(si_node.children[3])
            except CmsError as exc:
                problem = problem or exc.detail
        digest = DIGESTS.get(oid(si["digestAlgorithm"]["algorithm"]))
        signers.append(
            Signer(
                i,
                int(si["version"]),
                sid,
                digest,
                x509.AlgorithmId.read(si["signatureAlgorithm"]),
                signed,
                attrs,
                bytes(si["signature"]),
                problem,
            )
        )
    return SignedMessage(
        int(sd["version"]),
        oid(encap["eContentType"]),
        content,
        tuple(oid(a["algorithm"]) for a in sd["digestAlgorithms"]),
        certificates,
        problems,
        signers,
    )


def _identified(certs) -> dict:
    """The certificates by the two ways a signer names one (§5.3); of two alike the first."""
    found: dict = {}
    for cert in certs:
        found.setdefault(("issuerAndSerialNumber", cert.issuer.key, cert.serial), cert)
        if cert.subject_key_id is not None:
            found.setdefault(("subjectKeyIdentifier", cert.subject_key_id), cert)
    return found


def _identifier(signer: Signer) -> tuple:
    """The signer's sid as a key of `_identified`."""
    kind, value = signer.sid
    # what a later version names a signer by is no key of the table, and so nobody's
    return (kind, value[0].key, value[1]) if kind == "issuerAndSerialNumber" else (kind, value)


def _algorithm(signer: Signer, key: x509.PublicKey) -> tuple[str, int | None]:
    """The provider's name for the signer's signature, and a PSS salt length."""
    alg = signer.signature_algorithm
    if key.kind == "rsa" and alg.oid == x509.RSA_ENCRYPTION:
        if alg.parameters not in (None, x509.NULL):
            raise CmsError(
                "syntax", "rsaEncryption's parameters are NULL or absent (RFC 3370 §3.2)"
            )
        return f"rsa-pkcs1-{signer.digest}", None
    try:
        sig = x509.signature_algorithm(alg)
        name = x509.provider_algorithm(sig, key)
    except x509.PkixError as exc:
        raise CmsError(
            "unsupported" if exc.code == "unsupported" else "syntax", exc.detail
        ) from None
    if sig.digest is not None and sig.digest != signer.digest:
        raise CmsError(
            "syntax", f"the signature's digest {sig.digest} is not the signer's {signer.digest}"
        )
    if sig.family == "ed25519" and signer.digest != "sha512":
        raise CmsError("syntax", "an Ed25519 signer's digest algorithm is SHA-512 (RFC 8419 §3)")
    return name, sig.salt_length


def verify(
    der: bytes,
    providers,
    *,
    content: bytes | None = None,
    certificates=(),
    anchors=None,
    when: datetime.datetime | None = None,
    intermediates=(),
) -> SignedResult:
    """Every signer of a SignedData, verified; `content` for a detached signature."""
    message = read_signed(der)
    if message.content is not None and content is not None:
        raise CmsError("syntax", "content given for a message that carries its own")
    data = message.content if message.content is not None else content
    if data is None:
        raise CmsError("syntax", "a detached signature without its content")
    pool = list(message.certificates) + list(certificates)
    known = _identified(pool)
    chains = pkix_path.Pool([*intermediates, *pool])
    digest = functools.cache(lambda name: hashlib.new(name.replace("-", "_"), data).digest())
    results = [
        _verify_signer(signer, message, data, digest, known, providers, anchors, when, chains)
        for signer in message.signers
    ]
    return SignedResult(message, results)


def _verify_signer(
    signer, message, data, digest, known, providers, anchors, when, chains
) -> SignerResult:
    if signer.problem:
        return SignerResult(
            signer.index,
            signer.problem,
            "attributes" if "attribute" in signer.problem else "syntax",
            signer.problem,
        )
    if signer.digest is None:
        return SignerResult(signer.index, "ok", "unsupported", "the signer's digest algorithm")
    if DIGEST_OIDS[signer.digest] not in message.digest_algorithms:
        return SignerResult(
            signer.index,
            "ok",
            "syntax",
            "the signer's digest algorithm is not among digestAlgorithms",
        )
    if signer.signed_attributes is not None:
        ct, md = signer.attributes.get(CONTENT_TYPE), signer.attributes.get(MESSAGE_DIGEST)
        if not ct or not md or len(ct) != 1 or len(md) != 1:
            return SignerResult(
                signer.index,
                "ok",
                "attributes",
                "contentType and messageDigest, each with one value",
            )
        if oid(_value("ContentType", ct[0])) != message.content_type:
            return SignerResult(
                signer.index, "ok", "attributes", "the contentType attribute is not eContentType"
            )
        if bytes(_value("MessageDigest", md[0])) != digest(signer.digest):
            return SignerResult(
                signer.index, "ok", "digest", "the messageDigest is not the content's digest"
            )
        signed = signer.signed_attributes
    else:
        if message.content_type != ID_DATA:
            return SignerResult(
                signer.index,
                "ok",
                "attributes",
                "content other than id-data needs signed attributes",
            )
        signed = data
    cert = known.get(_identifier(signer))
    if cert is None:
        return SignerResult(
            signer.index, "ok", "unknown-signer", "no certificate identifies the signer"
        )
    if cert.key is None:
        return SignerResult(
            signer.index,
            "ok",
            "unsupported",
            f"the signer's key: {cert.key_error}",
            certificate=cert,
        )
    try:
        name, salt = _algorithm(signer, cert.key)
    except CmsError as exc:
        return SignerResult(signer.index, "ok", exc.code, exc.detail, certificate=cert)
    provider = next((p for p in providers if p.supports(name)), None)
    if provider is None:
        return SignerResult(
            signer.index, "ok", "unsupported", f"no provider implements {name}", certificate=cert
        )
    try:
        record = provider.verify(name, cert.key.key, signed, signer.signature, salt_length=salt)
    except CryptoError as exc:
        code = "unsupported" if exc.code in ("unsupported", "policy") else "signature"
        return SignerResult(signer.index, "ok", code, f"{name}: {exc.code}", certificate=cert)
    result = SignerResult(signer.index, "ok", "ok", "", record, cert)
    if anchors is not None:
        when = when or datetime.datetime.now(datetime.UTC)
        chain = pkix_path.verify(
            cert,
            chains,
            anchors,
            pkix_path.Inputs(when),
            providers,
            pkix_path.Role(purpose=None),
        )
        result.path = chain
        if not chain.valid:
            result.code, result.detail = "path", f"{chain.code}: {chain.detail}"
    return result


def _value(type_name: str, der: bytes):
    return decode(modules.CMS, type_name, der, type_name, strict=True)[1]


# --- signing -----------------------------------------------------------------------------------


def _algorithm_id(name: str, salt: int | None) -> dict:
    alg = ALGORITHMS[name]
    if alg.padding == "pkcs1":
        return {
            "algorithm": Oid(map(int, _RSA_SIGN[alg.digest].split("."))),
            "parameters": x509.NULL,
        }
    if alg.curve is not None:
        return {"algorithm": Oid(map(int, _ECDSA_SIGN[alg.digest].split(".")))}
    if name == "ed25519":
        return {"algorithm": Oid((1, 3, 101, 112))}
    if name.startswith("ml-dsa"):
        return {"algorithm": Oid(map(int, alg.oid.split(".")))}
    raise CmsError("unsupported", f"signing with {name} in CMS")


def sign(
    content: bytes,
    certificate: x509.Certificate,
    private_key,
    name: str,
    provider,
    *,
    detached: bool = False,
    signing_time: datetime.datetime | None = None,
    content_type: str = ID_DATA,
    extra_certificates=(),
) -> bytes:
    """A DER ContentInfo holding a SignedData of `content` by one signer, with signed
    attributes (contentType, messageDigest and, when given, signingTime)."""
    alg = ALGORITHMS.get(name)
    if alg is None or alg.kind != "signature":
        raise CmsError("unsupported", f"{name} is no registered signature algorithm")
    digest = "sha512" if name in ("ed25519",) or name.startswith("ml-dsa") else alg.digest
    digest_id = {"algorithm": Oid(map(int, DIGEST_OIDS[digest].split(".")))}
    md = hashlib.new(digest.replace("-", "_"), content).digest()
    attrs = [
        {
            "attrType": Oid(map(int, CONTENT_TYPE.split("."))),
            "attrValues": [
                encode(modules.CMS, "ContentType", Oid(map(int, content_type.split("."))))
            ],
        },
        {
            "attrType": Oid(map(int, MESSAGE_DIGEST.split("."))),
            "attrValues": [encode(modules.CMS, "MessageDigest", md)],
        },
    ]
    if signing_time is not None:
        when = signing_time.astimezone(datetime.UTC)
        attrs.append(
            {
                "attrType": Oid(map(int, SIGNING_TIME.split("."))),
                "attrValues": [
                    encode(modules.CMS, "SigningTime", ("utcTime", when.strftime("%y%m%d%H%M%SZ")))
                ],
            }
        )
    signed = encode(modules.CMS, "SignedAttributes", attrs)
    attrs = modules.type_(modules.CMS, "SignedAttributes").decode(
        decode_one(signed), strictness=Strictness.DER
    )
    signature = provider.sign(name, private_key, signed)
    signer = {
        "version": 1,
        "sid": (
            "issuerAndSerialNumber",
            {"issuer": _name_value(certificate), "serialNumber": certificate.serial},
        ),
        "digestAlgorithm": digest_id,
        "signedAttrs": attrs,
        "signatureAlgorithm": _algorithm_id(name, None),
        "signature": signature,
    }
    encap = {"eContentType": Oid(map(int, content_type.split(".")))}
    if not detached:
        encap["eContent"] = content
    certs = [certificate, *extra_certificates]
    sd = {
        "version": 1 if content_type == ID_DATA else 3,
        "digestAlgorithms": [digest_id],
        "encapContentInfo": encap,
        "certificates": [("certificate", _cert_value(c)) for c in certs],
        "signerInfos": [signer],
    }
    body = encode(modules.CMS, "SignedData", sd)
    return encode(
        modules.CMS,
        "ContentInfo",
        {"contentType": Oid(map(int, ID_SIGNED_DATA.split("."))), "content": body},
    )


def _cert_value(cert: x509.Certificate):
    return modules.type_(modules.PKIX, "Certificate").decode(
        decode_one(cert.der), strictness=Strictness.DER
    )


def _name_value(cert: x509.Certificate):
    return _cert_value(cert)["toBeSigned"]["issuer"]


__all__ = [
    "BitString",
    "CmsError",
    "SignedMessage",
    "SignedResult",
    "read_signed",
    "sign",
    "verify",
]
