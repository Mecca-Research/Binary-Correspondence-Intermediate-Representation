"""IF-21: CMS SignedData (RFC 5652 §5), verified and signed.

A message is read in two passes, reported apart: its syntax (`read_signed`, which needs no key and verifies nothing), and
its signatures (`verify`, which reports per signer whether the digest and the signature verify, through IF-19's providers,
and, given trust anchors, whether the signer's certificate has a path). A syntax-only result is never a verified one.

The outer structure may be BER, as CMS allows a sender; the signed attributes may not: §5.4 signs their DER encoding with
the SET OF tag, so a signer whose attributes are not DER is refused (the signed-attributes DER rule), and the attributes
the verifier hashes are re-derived from the DER, never taken from the sender's octets. With signed attributes, contentType
and messageDigest are each present exactly once with one value, contentType equals eContentType, and messageDigest equals
the digest of the content. Without them, the content type is id-data. The attributes that §11, RFC 8551 §2.5 and RFC 5035
want signed stand once, with one value, and among the unsigned ones not at all. The signing time is the signer's claim,
which nothing here relies on.

Certificates, CRLs and SignerInfos are read one by one, so that one of a form or in a version that is not implemented
harms itself alone (§5.1, RFC 8550 §2.2.1). Every certificate that a signer's identifier fits is tried before the signature
is refused (RFC 8551 §2.6), up to `MAX_CANDIDATES`: key identifiers need not be unique. A signing certificate attribute says
which of them it is (RFC 5035 §5.4); its further entries, which limit the certificates of the path, are not looked at.
A certificate that says what its key is for says that it signs (RFC 8550 §4.4.2).
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib

from bcir.asn1.codec import Asn1Error, Oid, Strictness
from bcir.asn1.tags import Tag, TagClass
from bcir.asn1.tlv import Tlv, decode_one, encode_tlv
from bcir.cms import modules
from bcir.crypto.policy import ALGORITHMS, DIGEST_SIZE, CryptoError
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
COUNTERSIGNATURE = "1.2.840.113549.1.9.6"
#: id-aa-CMSAlgorithmProtection (RFC 6211 §2): the signer's two algorithms, signed beside the content's digest, so that
#: nobody gives a signature another algorithm to be verified with (RFC 8933 §4.1 has a signer write it).
ALGORITHM_PROTECTION = "1.2.840.113549.1.9.52"
SIGNING_CERTIFICATE, SIGNING_CERTIFICATE_V2 = (
    "1.2.840.113549.1.9.16.2.12",
    "1.2.840.113549.1.9.16.2.47",
)
#: The attributes that are signed, or authenticated, and nothing else, each with one value (RFC 5652 §11.1 to §11.3, RFC 8551
#: §2.5.2 and §2.5.3, RFC 5035 §3 and §4, RFC 6211 §2).
_SIGNED_ALONE = {
    CONTENT_TYPE: "contentType",
    MESSAGE_DIGEST: "messageDigest",
    SIGNING_TIME: "signingTime",
    "1.2.840.113549.1.9.15": "SMIMECapabilities",
    "1.2.840.113549.1.9.16.2.11": "SMIMEEncryptionKeyPreference",
    SIGNING_CERTIFICATE: "SigningCertificate",
    SIGNING_CERTIFICATE_V2: "SigningCertificateV2",
    ALGORITHM_PROTECTION: "CMSAlgorithmProtection",
}
MAX_MESSAGE = 64 << 20
#: The most signers of one message: each may ask for a digest of the whole content (one without signed attributes) and for a
#: path of its own.
MAX_SIGNERS = 256
#: The most certificates of one identifier that are tried, each with a public-key operation.
MAX_CANDIDATES = 16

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
    "syntax": "the message is not of this profile's syntax",
    "attributes": "the attributes break §5.3, §5.4 or §11 (DER, contentType, messageDigest, one value)",
    "digest": "the content's digest is not the messageDigest",
    "signature": "the signature does not verify",
    "unknown-signer": "no certificate in the message or given identifies the signer",
    "usage": "the signer's certificate is not for signatures, or not for this purpose",
    "unsupported": "an algorithm or form this implementation does not support",
    "path": "the signer's certificate has no valid path to a trust anchor",
    "decrypt": "the message does not open with the recipient's key",
    "recipient": "the recipient is not named, or its key is not for this",
    "originator": "the sender's certificate is not at hand, or its key is not for this",
}


class CmsError(Refusal):
    def __init__(self, code: str, detail: str = "") -> None:
        if code not in CODES:
            raise ValueError(f"unknown CMS code {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = held(detail)


def oid(value) -> str:
    return ".".join(str(int(a)) for a in value)


def oid_of(text: str) -> Oid:
    return Oid(int(a) for a in text.split("."))


def tree(der: bytes, what: str) -> Tlv:
    der = bytes(der)
    if len(der) > MAX_MESSAGE:
        raise CmsError("syntax", f"{what}: {len(der)} octets is past the bound {MAX_MESSAGE}")
    try:
        return decode_one(der)
    except Exception as exc:  # the decoder's refusal, structured (L1)
        raise CmsError("syntax", f"{what}: {type(exc).__name__}: {exc}") from None


def value_of(module: str, name: str, node: Tlv, what: str, strictness=Strictness.BER):
    try:
        return modules.type_(module, name).decode(node, strictness=strictness)
    except Exception as exc:
        raise CmsError("syntax", f"{what}: {type(exc).__name__}: {exc}") from None


def decode(module: str, name: str, der: bytes, what: str, *, strict: bool):
    """(TLV, value) of `der`; with `strict`, DER only (re-encoding reproduces the octets)."""
    node = tree(der, what)
    value = value_of(module, name, node, what, Strictness.DER if strict else Strictness.BER)
    if strict and not _is_der(module, name, value, der):
        raise CmsError("syntax", f"{what}: not the DER encoding of its value")
    return node, value


def _is_der(module: str, name: str, value, der: bytes) -> bool:
    """Whether `der`, which `value` was read from, is its DER encoding, what stands in its open types included."""
    try:
        return encode(module, name, value) == bytes(der)
    except Asn1Error:
        return False


def encode(module: str, name: str, value) -> bytes:
    return encode_tlv(modules.type_(module, name).encode(value))


def field(node: Tlv | None, number: int) -> Tlv | None:
    """The field of a SEQUENCE that has the context-specific tag `number`."""
    children = node.children if node is not None else ()
    return next(
        (c for c in children if c.tag.cls == TagClass.CONTEXT and c.tag.number == number), None
    )


def without(module: str, name: str, node: Tlv, apart) -> dict:
    """The value of a message whose fields `apart`, sets of things in many forms and versions, are read element by element
    beside it: here they are empty."""
    found = {id(f) for f in apart if f is not None}
    children = [dataclasses.replace(c, children=[]) if id(c) in found else c for c in node.children]
    return value_of(module, name, dataclasses.replace(node, children=children), name)


def name_of(value) -> x509.Name:
    """The issuer in the identifier of a certificate."""
    try:
        return x509._name(value)
    except x509.PkixError as exc:
        raise CmsError("syntax", f"an issuer's name: {exc.detail}") from None


def version_of(node: Tlv) -> int | None:
    """The version that an element of such a set begins with, whatever else it holds."""
    first = node.children[0] if node.children else None
    if first is None or first.tag != Tag(TagClass.UNIVERSAL, 2, False):
        return None
    return int.from_bytes(first.content[:8], "big", signed=True)


@dataclasses.dataclass
class Signer:
    index: int
    version: int | None
    #: ('issuerAndSerialNumber', (Name, serial)), ('subjectKeyIdentifier', bytes), or what a later
    #: version has there, a `schema.Later` and its octets: that names nobody whom this one can find.
    sid: tuple | None = None
    digest: str | None = None
    signature_algorithm: x509.AlgorithmId | None = None
    signed_attributes: bytes | None = None  # their DER as a SET (what is signed), or None
    attributes: dict = dataclasses.field(
        default_factory=dict
    )  # attribute OID -> list of DER values
    signature: bytes = b""
    problem: CmsError | None = None  # a refusal of this signer alone
    signing_time: datetime.datetime | None = None  # what the signer says it was
    unsigned: dict = dataclasses.field(
        default_factory=dict
    )  # as `attributes`, vouched for by nobody
    digest_algorithm: x509.AlgorithmId | None = None  # as it stands in the SignerInfo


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
    crls: list = dataclasses.field(default_factory=list)  # their octets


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


# --- reading -----------------------------------------------------------------------------------


def attributes_of(node: Tlv, whose: str) -> tuple[bytes, dict]:
    """The DER of signed or authenticated attributes as a SET (§5.4, RFC 5083 §2.2), and each type's values: a type stands
    once, and those of `_SIGNED_ALONE` have one value."""
    der = encode_tlv(Tlv(Tag(TagClass.UNIVERSAL, 17, True), children=node.children))
    values = decode(modules.CMS, "SignedAttributes", der, f"the {whose} attributes", strict=False)[
        1
    ]
    if not _is_der(modules.CMS, "SignedAttributes", values, der):
        raise CmsError(
            "attributes",
            f"the {whose} attributes are not DER (§5.3: the SET OF is sorted, no DEFAULT written)",
        )
    out: dict = {}
    for attr in values:
        key = oid(attr["attrType"])
        if key in out:
            raise CmsError("attributes", f"the attribute {key} appears twice")
        out[key] = [bytes(v) for v in attr["attrValues"]]
    for key, name in _SIGNED_ALONE.items():
        if len(out.get(key, (None,))) != 1:
            raise CmsError("attributes", f"{name} with {len(out[key])} values, not one (§11)")
    if COUNTERSIGNATURE in out:
        raise CmsError("attributes", f"a countersignature among the {whose} attributes (§11.4)")
    return der, out


def unprotected_of(values, whose: str) -> dict:
    """Attributes that nobody vouches for, each type's values: those of `_SIGNED_ALONE` are never among them (§11)."""
    out: dict = {}
    for attr in values:
        out.setdefault(oid(attr["attrType"]), []).extend(bytes(v) for v in attr["attrValues"])
    for key, name in _SIGNED_ALONE.items():
        if key in out:
            raise CmsError("attributes", f"{name} as an {whose} attribute (§11)")
    return out


def _signing_time(attributes: dict) -> datetime.datetime | None:
    if SIGNING_TIME not in attributes:
        return None
    try:
        return x509.time(_value("SigningTime", attributes[SIGNING_TIME][0]), "signingTime")
    except x509.PkixError as exc:
        raise CmsError("attributes", f"{exc.detail} (§11.3)") from None


def certificates_of(node: Tlv | None) -> tuple[list, list]:
    """(the public-key certificates of a CertificateSet, why others that say they are such are none): a certificate of
    another form, of PKCS #6 or of attributes, is passed over."""
    found, problems = [], []
    for child in _sequences(node):
        try:
            found.append(x509.read_certificate(encode_tlv(child)))
        except x509.PkixError as exc:
            problems.append(f"{exc.code}: {exc.detail}")
    return found, problems


def _sequences(node: Tlv | None) -> list:
    """The elements of a CertificateSet that are X.509 certificates, of RevocationInfoChoices that are CRLs."""
    plain = Tag(TagClass.UNIVERSAL, 16, True)
    return [c for c in node.children if c.tag == plain] if node is not None else []


def _read_signer(index: int, node: Tlv) -> Signer:
    version = version_of(node)
    if version not in (None, 1, 3):
        problem = CmsError("unsupported", f"a SignerInfo of version {version}, not 1 or 3 (§5.3)")
        return Signer(index, version, problem=problem)
    si = value_of(modules.CMS, "SignerInfo", node, "SignerInfo")
    kind, value = si["sid"]
    known = {"issuerAndSerialNumber": 1, "subjectKeyIdentifier": 3}
    signer = Signer(
        index,
        version,
        (kind, bytes(value))
        if kind != "issuerAndSerialNumber"
        else (kind, (name_of(value["issuer"]), int(value["serialNumber"]))),
        DIGESTS.get(oid(si["digestAlgorithm"]["algorithm"])),
        x509.AlgorithmId.read(si["signatureAlgorithm"]),
        signature=bytes(si["signature"]),
        digest_algorithm=x509.AlgorithmId.read(si["digestAlgorithm"]),
    )
    try:
        if known.get(kind, version) != version:
            raise CmsError("syntax", f"a SignerInfo with a {kind} is version {known[kind]} (§5.3)")
        if "signedAttrs" in si:
            # the fourth of a SignerInfo: a subjectKeyIdentifier, the second, has the tag [0] too
            signer.signed_attributes, signer.attributes = attributes_of(node.children[3], "signed")
            signer.signing_time = _signing_time(signer.attributes)
        signer.unsigned = unprotected_of(si.get("unsignedAttrs", ()), "unsigned")
    except CmsError as exc:
        signer.problem = exc
    return signer


def read_signed(der: bytes) -> SignedMessage:
    """The syntax of a ContentInfo holding a SignedData. Verifies nothing."""
    _, info = decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=False)
    if oid(info["contentType"]) != ID_SIGNED_DATA:
        raise CmsError("syntax", f"the content type {oid(info['contentType'])} is not SignedData")
    node = tree(info["content"], "SignedData")
    held_certificates, crls = field(node, 0), field(node, 1)
    infos = node.children[-1] if node.children else None
    sd = without(modules.CMS, "SignedData", node, (held_certificates, crls, infos))
    if int(sd["version"]) not in (1, 3, 4, 5):
        raise CmsError("unsupported", f"a SignedData of version {int(sd['version'])} (§5.1)")
    encap = sd["encapContentInfo"]
    content = bytes(encap["eContent"]) if "eContent" in encap else None
    content_type = oid(encap["eContentType"])
    if len(infos.children) > MAX_SIGNERS:
        raise CmsError("syntax", f"{len(infos.children)} signers is past the bound {MAX_SIGNERS}")
    if not infos.children and (content is not None or content_type != ID_DATA):
        raise CmsError("syntax", "a SignedData without a signer has id-data and no content (§5.2)")
    certificates, problems = certificates_of(held_certificates)
    return SignedMessage(
        int(sd["version"]),
        content_type,
        content,
        tuple(oid(a["algorithm"]) for a in sd["digestAlgorithms"]),
        certificates,
        problems,
        [_read_signer(i, child) for i, child in enumerate(infos.children)],
        [encode_tlv(c) for c in _sequences(crls)],
    )


# --- verification ------------------------------------------------------------------------------


def identified(certs) -> dict:
    """The certificates by the two ways a signer, a sender or a recipient is named by one (§5.3, §6.2.2): each once, those
    that share an identifier in the order given."""
    found: dict = {}
    for cert in {c.der: c for c in certs}.values():
        found.setdefault(("issuerAndSerialNumber", cert.issuer.key, cert.serial), []).append(cert)
        if cert.subject_key_id is not None:
            found.setdefault(("subjectKeyIdentifier", cert.subject_key_id), []).append(cert)
    return found


def _identifier(signer: Signer) -> tuple:
    """The signer's sid as a key of `identified`."""
    kind, value = signer.sid
    # what a later version names a signer by is no key of the table, and so nobody's
    return (kind, value[0].key, value[1]) if kind == "issuerAndSerialNumber" else (kind, value)


def _algorithm(signer: Signer, key: x509.PublicKey) -> tuple[str, int | None]:
    """The provider's name for the signer's signature, and a PSS salt length."""
    alg = signer.signature_algorithm
    try:
        if key.kind == "rsa" and alg.oid == x509.RSA_ENCRYPTION:
            if alg.parameters not in (None, x509.NULL):
                raise CmsError(
                    "syntax", "rsaEncryption's parameters are NULL or absent (RFC 3370 §3.2)"
                )
            sig = x509.Signature("rsa-pkcs1", signer.digest)
        else:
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


def _signing_certificate(attributes: dict) -> list:
    """What the signing certificate attributes say of the signer's certificate: (hash, its value) each (RFC 5035 §3, §4)."""
    out = []
    for key, name in (
        (SIGNING_CERTIFICATE, "SigningCertificate"),
        (SIGNING_CERTIFICATE_V2, "SigningCertificateV2"),
    ):
        if key not in attributes:
            continue
        value = decode(modules.ESS, name, attributes[key][0], name, strict=True)[1]
        if not value["certs"]:
            raise CmsError("attributes", f"a {name} that names no certificate (RFC 5035 §3)")
        first, digest = value["certs"][0], "sha1"
        if key == SIGNING_CERTIFICATE_V2:
            digest = DIGESTS.get(oid(first["hashAlgorithm"]["algorithm"]))
            if digest is None:
                raise CmsError("unsupported", "the hash of a SigningCertificateV2")
        out.append((digest.replace("-", "_"), bytes(first["certHash"])))
    return out


#: How far a certificate came that a signer may be: of several that fail, the one that came farthest says why.
_FARTHEST = ("unknown-signer", "syntax", "unsupported", "usage", "signature", "path", "ok")


class _Verification:
    """What the signers of a message share: the content's digests, the certificates that may be theirs, and the paths of
    those."""

    def __init__(self, message, data, certificates, providers, purpose, path_of) -> None:
        self.message = message
        self.data = data
        self.known = identified(certificates)
        self.providers = providers
        self.purpose = purpose
        self.path_of = path_of  # None without trust anchors
        self.digest = functools.cache(
            lambda name: hashlib.new(name.replace("-", "_"), data).digest()
        )

    def result(self, signer: Signer) -> SignerResult:
        if signer.problem is not None:
            why = signer.problem
            return SignerResult(signer.index, why.detail, why.code, why.detail)
        try:
            signed = self.what_is_signed(signer)
            candidates = self.candidates(signer)
        except CmsError as exc:
            return SignerResult(signer.index, "ok", exc.code, exc.detail)
        best = SignerResult(
            signer.index, "ok", "unknown-signer", "no certificate identifies the signer"
        )
        for cert in candidates[:MAX_CANDIDATES]:
            result = self.by(signer, cert, signed)
            if _FARTHEST.index(result.code) > _FARTHEST.index(best.code):
                best = result
            if best.ok:
                break
        return best

    def what_is_signed(self, signer: Signer) -> bytes:
        """§5.4: the content, or the attributes that hold its type and its digest."""
        if signer.digest is None:
            raise CmsError("unsupported", "the signer's digest algorithm")
        if DIGEST_OIDS[signer.digest] not in self.message.digest_algorithms:
            raise CmsError("syntax", "the signer's digest algorithm is not among digestAlgorithms")
        if signer.signed_attributes is None:
            if self.message.content_type != ID_DATA:
                raise CmsError("attributes", "content other than id-data needs signed attributes")
            return self.data
        kind, digest = (signer.attributes.get(a) for a in (CONTENT_TYPE, MESSAGE_DIGEST))
        if kind is None or digest is None:
            raise CmsError("attributes", "contentType and messageDigest are there (§5.3)")
        if oid(_value("ContentType", kind[0])) != self.message.content_type:
            raise CmsError("attributes", "the contentType attribute is not eContentType")
        if bytes(_value("MessageDigest", digest[0])) != self.digest(signer.digest):
            raise CmsError("digest", "the messageDigest is not the content's digest")
        if ALGORITHM_PROTECTION in signer.attributes:
            _hold_protection(signer.attributes[ALGORITHM_PROTECTION][0], signer)
        return signer.signed_attributes

    def candidates(self, signer: Signer) -> list:
        found = self.known.get(_identifier(signer), [])
        named = _signing_certificate(signer.attributes)
        those = [
            c for c in found if all(hashlib.new(h, c.der).digest() == value for h, value in named)
        ]
        if found and not those:
            raise CmsError(
                "signature",
                "the signing certificate attribute names another certificate (RFC 5035)",
            )
        return those

    def by(self, signer: Signer, cert: x509.Certificate, signed: bytes) -> SignerResult:
        """The signature, taken for one that was made with the key of `cert`."""
        result = functools.partial(SignerResult, signer.index, "ok", certificate=cert)
        if cert.key is None:
            return result("unsupported", f"the signer's key: {cert.key_error}")
        why = _not_for(cert, self.purpose)
        if why is not None:
            return result("usage", why)
        try:
            name, salt = _algorithm(signer, cert.key)
        except CmsError as exc:
            return result(exc.code, exc.detail)
        provider = next((p for p in self.providers if p.supports(name)), None)
        if provider is None:
            return result(
                "unsupported", f"no provider implements {name} under a policy that allows it"
            )
        try:
            record = provider.verify(name, cert.key.key, signed, signer.signature, salt_length=salt)
        except CryptoError as exc:
            code = "unsupported" if exc.code in ("unsupported", "policy") else "signature"
            return result(code, f"{name}: {exc.code}")
        if self.path_of is None:
            return result("ok", verified=record)
        chain = self.path_of(cert)
        if not chain.valid:
            return result("path", f"{chain.code}: {chain.detail}", verified=record, path=chain)
        return result("ok", verified=record, path=chain)


_SEQUENCE, _SECOND = Tag(TagClass.UNIVERSAL, 16, True), Tag(TagClass.CONTEXT, 1, True)


def _protection(digest: dict, signature: dict) -> bytes:
    """A CMSAlgorithmProtection of a signer (RFC 6211 §2): its digest algorithm, and `[1] IMPLICIT` its signature's."""
    first = decode_one(encode(modules.CMS, "DigestAlgorithmIdentifier", digest))
    second = decode_one(encode(modules.CMS, "SignatureAlgorithmIdentifier", signature))
    return encode_tlv(Tlv(_SEQUENCE, children=[first, Tlv(_SECOND, children=second.children)]))


def _hold_protection(der: bytes, signer: Signer) -> None:
    """RFC 6211 §3.1: the attribute names the SignerInfo's digest algorithm and its signature algorithm, or the signature
    fails."""
    try:
        node = tree(der, "CMSAlgorithmProtection")
        first, second = node.children
        if node.tag != _SEQUENCE or second.tag != _SECOND:
            raise ValueError("not the two algorithms of a signer")
        named = [
            x509.AlgorithmId.read(value_of(modules.CMS, name, part, name, Strictness.DER))
            for name, part in (
                ("DigestAlgorithmIdentifier", first),
                ("SignatureAlgorithmIdentifier", Tlv(_SEQUENCE, children=second.children)),
            )
        ]
    except (CmsError, ValueError, TypeError):
        raise CmsError(
            "attributes", "a CMSAlgorithmProtection of a signer is its two algorithms (RFC 6211 §2)"
        ) from None
    for said, used, what in zip(
        named, (signer.digest_algorithm, signer.signature_algorithm), ("digest", "signature")
    ):
        if not _one_algorithm(said, used):
            raise CmsError(
                "attributes",
                f"the CMSAlgorithmProtection names another {what} algorithm than the SignerInfo (RFC 6211 §3.1)",
            )


def _one_algorithm(a: x509.AlgorithmId, b: x509.AlgorithmId | None) -> bool:
    """RFC 6211 §3: the same algorithm with parameters that say the same. None and a NULL are one, the choice that §3
    leaves open; those of RSASSA-PSS are compared as values, a default written or not."""
    if b is None or a.oid != b.oid:
        return False
    if a.oid == x509.RSASSA_PSS and None not in (a.parameters, b.parameters):
        try:
            return x509._pss(a.parameters) == x509._pss(b.parameters)
        except x509.PkixError:
            return a.parameters == b.parameters
    absent = (None, x509.NULL)
    return a.parameters == b.parameters or (a.parameters in absent and b.parameters in absent)


def _not_for(cert: x509.Certificate, purpose: str | None) -> str | None:
    """Why the certificate is not one for a signature (RFC 8550 §4.4.2), or not one for `purpose` (§4.4.4)."""
    if cert.key_usage is not None and not cert.key_usage & {"digitalSignature", "nonRepudiation"}:
        return f"the signer's certificate is for {', '.join(sorted(cert.key_usage))} alone"
    extended = cert.ext_key_usage
    if purpose is not None and extended is not None and not extended & {purpose, pkix_path.ANY_EKU}:
        return f"the signer's certificate has an extended key usage without {purpose}"
    return None


def verify(
    der: bytes,
    providers,
    *,
    content: bytes | None = None,
    certificates=(),
    anchors=None,
    when: datetime.datetime | None = None,
    intermediates=(),
    crls=(),
    revocation: str = "available",
    purpose: str | None = None,
) -> SignedResult:
    """Every signer of a SignedData, verified; `content` for a detached signature. With `anchors`, each signer's certificate
    has a path to one of them that is valid at `when`, and by `revocation` ("available", "required" or "none") is held to
    the CRLs given (`pkix_path.Crl`) and to those of the message that are valid then."""
    message = read_signed(der)
    if message.content is not None and content is not None:
        raise CmsError("syntax", "content given for a message that carries its own")
    data = message.content if message.content is not None else content
    if data is None and message.signers:
        raise CmsError("syntax", "a detached signature without its content")
    pool = [*certificates, *message.certificates]
    path_of = None
    if anchors is not None:
        when = when or datetime.datetime.now(datetime.UTC)
        inputs = pkix_path.Inputs(
            when, revocation=revocation, crls=(*crls, *_current(message.crls, when))
        )
        chains = pkix_path.Pool([*intermediates, *pool])
        role, paths = pkix_path.Role(purpose=purpose), {}

        def path_of(cert: x509.Certificate):
            if cert.der not in paths:
                paths[cert.der] = pkix_path.verify(cert, chains, anchors, inputs, providers, role)
            return paths[cert.der]

    check = _Verification(message, data, pool, providers, purpose, path_of)
    return SignedResult(message, [check.result(signer) for signer in message.signers])


def _current(crls, when: datetime.datetime) -> list:
    """The CRLs of a message that can be read and are in force: one that was so when the message was made, and is not any
    more, tells nothing either way (RFC 8550 §4.1)."""
    out = []
    for der in crls:
        try:
            crl = pkix_path.read_crl(der)
        except x509.PkixError:
            continue
        if crl.this_update <= when and (crl.next_update is None or when <= crl.next_update):
            out.append(crl)
    return out


def _value(type_name: str, der: bytes):
    return decode(modules.CMS, type_name, der, type_name, strict=True)[1]


# --- signing -----------------------------------------------------------------------------------


def _algorithm_id(name: str) -> dict:
    alg = ALGORITHMS[name]
    if alg.padding == "pkcs1":
        return {"algorithm": oid_of(_RSA_SIGN[alg.digest]), "parameters": x509.NULL}
    if alg.padding == "pss":
        # RFC 4056 §3, RFC 4055 §3.1: MGF1 over the same digest, and a salt as long as it
        hashed = {"algorithm": oid_of(DIGEST_OIDS[alg.digest])}
        mask = encode(modules.PSS_OAEP, "HashAlgorithm", hashed)
        params = {
            "hashAlgorithm": hashed,
            "maskGenAlgorithm": {"algorithm": oid_of(x509.MGF1), "parameters": mask},
            "saltLength": DIGEST_SIZE[alg.digest],
        }
        params = encode(modules.PSS_OAEP, "RSASSA-PSS-params", params)
        return {"algorithm": oid_of(alg.oid), "parameters": params}
    if alg.curve is not None:
        return {"algorithm": oid_of(_ECDSA_SIGN[alg.digest])}
    if name == "ed25519":
        return {"algorithm": oid_of(x509.ED25519)}
    if name.startswith("ml-dsa"):
        return {"algorithm": oid_of(alg.oid)}
    raise CmsError("unsupported", f"signing with {name} in CMS")


def _time(when: datetime.datetime) -> tuple[str, str]:
    """A Time (§11.3): a UTCTime from 1950 to 2049, a GeneralizedTime before and after."""
    when = when.astimezone(datetime.UTC)
    rest = when.strftime("%m%d%H%M%SZ")
    if 1950 <= when.year <= 2049:
        return "utcTime", f"{when.year % 100:02}{rest}"
    return "generalTime", f"{when.year:04}{rest}"


def _attribute(kind: str, type_name: str, value) -> dict:
    return {"attrType": oid_of(kind), "attrValues": [encode(modules.CMS, type_name, value)]}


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
    attributes: contentType, messageDigest, the algorithms that it is signed with (RFC 6211) and, when given,
    signingTime."""
    alg = ALGORITHMS.get(name)
    if alg is None or alg.kind != "signature":
        raise CmsError("unsupported", f"{name} is no registered signature algorithm")
    why = _not_for(certificate, None)
    if why is not None:
        raise CmsError("usage", why)
    if certificate.key is not None and alg.padding is not None:
        # what the reader would refuse of the certificate's key is not written
        salt = DIGEST_SIZE[alg.digest] if alg.padding == "pss" else None
        try:
            x509.provider_algorithm(
                x509.Signature(f"rsa-{alg.padding}", alg.digest, salt), certificate.key
            )
        except x509.PkixError as exc:
            raise CmsError("usage", exc.detail) from None
    digest = "sha512" if name in ("ed25519",) or name.startswith("ml-dsa") else alg.digest
    digest_id = {"algorithm": oid_of(DIGEST_OIDS[digest])}
    md = hashlib.new(digest.replace("-", "_"), content).digest()
    attrs = [
        _attribute(CONTENT_TYPE, "ContentType", oid_of(content_type)),
        _attribute(MESSAGE_DIGEST, "MessageDigest", md),
    ]
    if signing_time is not None:
        attrs.append(_attribute(SIGNING_TIME, "SigningTime", _time(signing_time)))
    protection = _protection(digest_id, _algorithm_id(name))
    attrs.append({"attrType": oid_of(ALGORITHM_PROTECTION), "attrValues": [protection]})
    signed = encode(modules.CMS, "SignedAttributes", attrs)
    attrs = value_of(
        modules.CMS, "SignedAttributes", decode_one(signed), "SignedAttributes", Strictness.DER
    )
    signature = provider.sign(name, private_key, signed)
    signer = {
        "version": 1,
        "sid": issuer_and_serial(certificate),
        "digestAlgorithm": digest_id,
        "signedAttrs": attrs,
        "signatureAlgorithm": _algorithm_id(name),
        "signature": signature,
    }
    encap = {"eContentType": oid_of(content_type)}
    if not detached:
        encap["eContent"] = content
    return _content_info(
        {
            "version": 1 if content_type == ID_DATA else 3,
            "digestAlgorithms": [digest_id],
            "encapContentInfo": encap,
            "certificates": [as_choice(c) for c in (certificate, *extra_certificates)],
            "signerInfos": [signer],
        }
    )


def certificates_only(certificates, crls=()) -> bytes:
    """A DER ContentInfo holding certificates and CRLs (`pkix_path.Crl`), and no signer (§5.2, RFC 8551 §3.8)."""
    if not certificates and not crls:
        raise CmsError("syntax", "a message of certificates and CRLs has one at least")
    sd = {
        "version": 1,
        "digestAlgorithms": [],
        "encapContentInfo": {"eContentType": oid_of(ID_DATA)},
        "signerInfos": [],
    }
    if certificates:
        sd["certificates"] = [as_choice(c) for c in certificates]
    if crls:
        sd["crls"] = [("crl", _pkix_value("CertificateList", c.der)) for c in crls]
    return _content_info(sd)


def _content_info(sd: dict) -> bytes:
    body = encode(modules.CMS, "SignedData", sd)
    info = {"contentType": oid_of(ID_SIGNED_DATA), "content": body}
    return encode(modules.CMS, "ContentInfo", info)


def _pkix_value(type_name: str, der: bytes):
    return value_of(modules.PKIX, type_name, decode_one(der), type_name, Strictness.DER)


def as_choice(cert: x509.Certificate) -> tuple:
    """A certificate as a CertificateSet holds it."""
    return "certificate", _pkix_value("Certificate", cert.der)


def issuer_and_serial(cert: x509.Certificate) -> tuple:
    """The identifier by which a signer, a sender or a recipient is named by its certificate."""
    issuer = _pkix_value("Certificate", cert.der)["toBeSigned"]["issuer"]
    return "issuerAndSerialNumber", {"issuer": issuer, "serialNumber": cert.serial}


__all__ = [
    "CmsError",
    "SignedMessage",
    "SignedResult",
    "certificates_only",
    "read_signed",
    "sign",
    "verify",
]
