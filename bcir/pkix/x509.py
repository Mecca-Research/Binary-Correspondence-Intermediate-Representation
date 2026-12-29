"""IF-20: X.509 certificates and CRLs (RFC 5280), read DER-strictly by the compiled backend.

A certificate or CRL is decoded with RFC 5912's modules (`bcir.pkix.modules`) under X.690's DER
rules, and then re-encoded: what is read must be the one DER spelling of its value, so a BER-only
spelling (an indefinite or non-minimal length, a constructed string, a DEFAULT value written out,
an unsorted SET OF) is refused, whatever the decoder tolerated. The certificate profile of RFC
5280 §4 is checked on top, with a stable reason code for each refusal (`PkixError.code`).

Names are compared as RFC 5280 §7.1 asks, ASCII-first (the interface roadmap's §2): attribute
values of the directory string types are compared as text whatever type spelled them, ASCII
letters without case and runs of white space as one space; a value with any non-ASCII character
is compared exactly, character for character; a value of any other type is compared by its DER.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import re

from bcir.asn1.codec import Strictness
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.crypto.policy import CURVES, MLDSA_SIZES
from bcir.crypto.provider import RsaPublicKey
from bcir.pkix import modules
from bcir.refusals import Refusal, held, value_shown

#: Every refusal of this module, and what it means.
CODES = {
    "der": "the octets are not the DER encoding of a value of the type",
    "bound": "the input is larger than its bound",
    "profile": "the value breaks a rule of RFC 5280's profile",
    "unsupported": "the value uses an algorithm or form this implementation does not support",
}

MAX_CERTIFICATE = 1 << 20
MAX_CRL = 64 << 20

EXPLICIT, IMPLICIT, ALGS = "PKIX1Explicit-2009", "PKIX1Implicit-2009", "PKIXAlgs-2009"
PSS_MODULE = "PKIX1-PSS-OAEP-Algorithms-2009"


class PkixError(Refusal):
    def __init__(self, code: str, detail: str = "") -> None:
        if code not in CODES:
            raise ValueError(f"unknown refusal code {code!r}")
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = held(detail)


def oid(value) -> str:
    return ".".join(str(int(arc)) for arc in value)


def _der(type_name: tuple[str, str], der: bytes, what: str, bound: int = MAX_CERTIFICATE):
    """(TLV, value) of `der` as the type, refusing every spelling but DER's."""
    der = bytes(der)
    if len(der) > bound:
        raise PkixError("bound", f"{what}: {len(der)} octets is past the bound {bound}")
    try:
        node = decode_one(der)
    except Exception as exc:  # the TLV layer's refusal, structured (L1)
        raise PkixError("der", f"{what}: {exc}") from None
    type_ = modules.type_(*type_name)
    try:
        value = type_.decode(node, strictness=Strictness.DER)
        again = encode_tlv(type_.encode(value))
    except Exception as exc:
        raise PkixError("der", f"{what}: {type(exc).__name__}: {exc}") from None
    if again != der:
        raise PkixError("der", f"{what}: the octets are not the DER encoding of their value")
    return node, value


def _ext_value(type_name: str, der: bytes, what: str, module: str = IMPLICIT):
    return _der((module, type_name), der, what)[1]


# --- names ----------------------------------------------------------------------------------

_DIRECTORY_TAGS = {
    0x0C: "utf8",
    0x13: "printable",
    0x14: "teletex",
    0x1E: "bmp",
    0x1C: "universal",
    0x16: "ia5",
    0x12: "numeric",
    0x1A: "visible",
}
_PRINTABLE = re.compile(r"[A-Za-z0-9 '()+,\-./:=?]*\Z")
_WS = re.compile(r"\s+")


def _attribute_text(raw: bytes) -> str | None:
    """The text of a directory string, or None for a value of any other type."""
    if not raw:
        return None
    kind = _DIRECTORY_TAGS.get(raw[0])
    if kind is None:
        return None
    try:
        content = decode_one(raw).content
        if kind == "bmp":
            text = content.decode("utf-16-be")
        elif kind == "universal":
            text = content.decode("utf-32-be")
        elif kind == "utf8":
            text = content.decode("utf-8")
        elif kind == "teletex":
            text = content.decode("latin-1")
        else:
            text = content.decode("ascii")
    except Exception:  # a value that is not text of its type, structured (L1)
        raise PkixError("der", "an attribute value is not text of its string type") from None
    if kind == "printable" and not _PRINTABLE.match(text):
        raise PkixError("der", f"a PrintableString holds a character outside its set: {text!r}")
    return text


def _normal(text: str) -> str:
    text = _WS.sub(" ", text).strip(" ")
    return text.lower() if text.isascii() else text


@dataclasses.dataclass(frozen=True)
class Name:
    """A distinguished name: RDNs of (attribute type, raw DER value, text or None)."""

    rdns: tuple[tuple[tuple[str, bytes, str | None], ...], ...]

    @functools.cached_property
    def key(self) -> tuple:
        return tuple(
            frozenset(
                (t, ("text", _normal(text)) if text is not None else ("der", raw))
                for t, raw, text in rdn
            )
            for rdn in self.rdns
        )

    def matches(self, other: Name) -> bool:
        return self.key == other.key

    def within(self, base: Name) -> bool:
        """X.509 §11.7.1 / RFC 5280 §4.2.1.10: `base` is a prefix of this name."""
        return self.key[: len(base.rdns)] == base.key

    @property
    def empty(self) -> bool:
        return not self.rdns

    def attributes(self, attribute: str) -> list[str]:
        return [
            text for rdn in self.rdns for t, _, text in rdn if t == attribute and text is not None
        ]

    def text(self) -> str:
        return ",".join(
            "+".join(f"{t}={text if text is not None else raw.hex()}" for t, raw, text in rdn)
            for rdn in reversed(self.rdns)
        )


def _name(value) -> Name:
    kind, rdns = value
    if kind != "rdnSequence":
        raise PkixError("unsupported", f"a Name of the form {kind}")
    out = []
    for rdn in rdns:
        if not rdn:
            raise PkixError("profile", "an empty relative distinguished name")
        out.append(
            tuple(
                sorted(
                    (oid(a["type"]), bytes(a["value"]), _attribute_text(bytes(a["value"])))
                    for a in rdn
                )
            )
        )
    return Name(tuple(out))


EMAIL_ADDRESS = "1.2.840.113549.1.9.1"
COMMON_NAME = "2.5.4.3"


# --- general names --------------------------------------------------------------------------

_LDH_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z", re.ASCII)


def dns_name_ok(name: str, *, wildcard: bool) -> bool:
    """RFC 5280 §4.2.1.6's preferred name syntax (RFC 1034 §3.5, as RFC 1123 relaxes it), ASCII;
    with `wildcard`, a `*` as the whole leftmost label of a name of at least two more labels."""
    if not name or len(name) > 253 or not name.isascii():
        return False
    labels = name.split(".")
    if wildcard and labels[0] == "*":
        labels = labels[1:]
        if len(labels) < 2:
            return False
    if all(label.isdigit() for label in labels):
        return False  # an IP address literal is no DNS name
    return all(_LDH_LABEL.match(label) for label in labels)


_MAILBOX_LOCAL = re.compile(r"[!-~]+\Z", re.ASCII)


def mailbox_ok(value: str) -> bool:
    if not value.isascii() or value.count("@") != 1:
        return False
    local, host = value.split("@")
    return (
        bool(local)
        and bool(_MAILBOX_LOCAL.match(local))
        and " " not in local
        and dns_name_ok(host, wildcard=False)
    )


@dataclasses.dataclass(frozen=True)
class GeneralName:
    kind: str
    value: object  # of an otherName its type and the DER of its value

    def text(self) -> str:
        if isinstance(self.value, Name):
            return f"{self.kind}:{self.value.text()}"
        if isinstance(self.value, bytes):
            return f"{self.kind}:{self.value.hex()}"
        if self.kind == "otherName":
            return f"{self.kind}:{self.value[0]}={self.value[1].hex()}"
        return f"{self.kind}:{self.value}"


def _general_name(value) -> GeneralName:
    kind, inner = value
    if kind == "directoryName":
        return GeneralName(kind, _name(inner))
    if kind in ("dNSName", "rfc822Name", "uniformResourceIdentifier"):
        if not isinstance(inner, str) or not inner.isascii():
            raise PkixError("der", f"a {kind} is not an IA5String")
        return GeneralName(kind, inner)
    if kind == "iPAddress":
        return GeneralName(kind, bytes(inner))
    if kind == "registeredID":
        return GeneralName(kind, oid(inner))
    if kind == "otherName":
        return GeneralName(kind, (oid(inner["type-id"]), bytes(inner["value"])))
    return GeneralName(kind, repr(inner))


def _general_names(values, what: str) -> tuple[GeneralName, ...]:
    if not values:
        raise PkixError("profile", f"{what} is an empty sequence of names")
    return tuple(_general_name(v) for v in values)


def san_ok(name: GeneralName) -> bool:
    """A subjectAltName entry in the syntax RFC 5280 §4.2.1.6 requires of its form."""
    if name.kind == "dNSName":
        return dns_name_ok(name.value, wildcard=True)
    if name.kind == "iPAddress":
        return len(name.value) in (4, 16)
    if name.kind == "rfc822Name":
        return mailbox_ok(name.value)
    if name.kind == "uniformResourceIdentifier":
        return uri_host(name.value) is not None
    return True


def uri_host(uri: str) -> str | None:
    """The host of an absolute URI with an authority (RFC 3986), or None."""
    m = re.match(r"[A-Za-z][A-Za-z0-9+.\-]*://(?:[^@/?#]*@)?(\[[^\]]*\]|[^:/?#]*)", uri)
    if not m or not m.group(1):
        return None
    return m.group(1)


# --- times ----------------------------------------------------------------------------------

_UTC = re.compile(r"(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})Z\Z", re.ASCII)
_GENERALIZED = re.compile(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})Z\Z", re.ASCII)


def time(value, what: str, notes: list | None = None) -> datetime.datetime:
    """A Time (§4.1.2.5): UTCTime for 1950 to 2049, GeneralizedTime after; seconds, Z, no fraction.
    A GeneralizedTime before 2050 binds the CA, not the reader ("MUST be able to process" either):
    it is read, and recorded in `notes` when given."""
    kind, text = value
    if kind == "utcTime":
        m = _UTC.match(text)
        if not m:
            raise PkixError("profile", f"{what}: UTCTime {text!r} is not YYMMDDHHMMSSZ")
        year = int(m.group(1))
        year += 1900 if year >= 50 else 2000
    elif kind == "generalTime":
        m = _GENERALIZED.match(text)
        if not m:
            raise PkixError("profile", f"{what}: GeneralizedTime {text!r} is not YYYYMMDDHHMMSSZ")
        year = int(m.group(1))
        if year < 2050 and notes is not None:
            notes.append(f"{what}: a date before 2050 is a UTCTime (§4.1.2.5)")
    else:
        raise PkixError("der", f"{what}: a Time of the form {kind}")
    try:
        return datetime.datetime(year, *(int(m.group(i)) for i in range(2, 7)), tzinfo=datetime.UTC)
    except ValueError:
        raise PkixError("profile", f"{what}: {text!r} is no date") from None


def generalized_time(text: str, what: str) -> datetime.datetime:
    m = _GENERALIZED.match(text)
    if not m:
        raise PkixError("profile", f"{what}: GeneralizedTime {text!r} is not YYYYMMDDHHMMSSZ")
    try:
        return datetime.datetime(*(int(m.group(i)) for i in range(1, 7)), tzinfo=datetime.UTC)
    except ValueError:
        raise PkixError("profile", f"{what}: {text!r} is no date") from None


# --- algorithms and keys --------------------------------------------------------------------

NULL = b"\x05\x00"
_RSA_PKCS1 = {
    "1.2.840.113549.1.1.11": "sha256",
    "1.2.840.113549.1.1.12": "sha384",
    "1.2.840.113549.1.1.13": "sha512",
}
_ECDSA = {
    "1.2.840.10045.4.3.2": "sha256",
    "1.2.840.10045.4.3.3": "sha384",
    "1.2.840.10045.4.3.4": "sha512",
}
_HASH_OIDS = {
    "2.16.840.1.101.3.4.2.1": "sha256",
    "2.16.840.1.101.3.4.2.2": "sha384",
    "2.16.840.1.101.3.4.2.3": "sha512",
}
_ML_DSA = {
    "2.16.840.1.101.3.4.3.17": "ml-dsa-44",
    "2.16.840.1.101.3.4.3.18": "ml-dsa-65",
    "2.16.840.1.101.3.4.3.19": "ml-dsa-87",
}
ED25519 = "1.3.101.112"
X25519 = "1.3.101.110"
RSA_ENCRYPTION = "1.2.840.113549.1.1.1"
RSASSA_PSS = "1.2.840.113549.1.1.10"
EC_PUBLIC_KEY = "1.2.840.10045.2.1"
MGF1 = "1.2.840.113549.1.1.8"
#: the digest of RSASSA-PSS-params that name none, and MD5
_SHA1, _MD5 = (1, 3, 14, 3, 2, 26), "1.2.840.113549.2.5"
#: the signature algorithms over MD5 and SHA-1, which nothing here makes or verifies
_DEPRECATED = {
    "1.2.840.113549.1.1.4": "md5",
    "1.2.840.113549.1.1.5": "sha1",
    "1.3.14.3.2.29": "sha1",
    "1.2.840.10040.4.3": "sha1",
    "1.2.840.10045.4.1": "sha1",
}
CURVE_OIDS = {"P-256": "1.2.840.10045.3.1.7", "P-384": "1.3.132.0.34"}


def named_curve(curve: str) -> bytes:
    """The parameters of an EC key on `curve`: its OBJECT IDENTIFIER in DER (RFC 5480 §2.1.1.1)."""
    from bcir.asn1.values import encode_oid

    contents = encode_oid(tuple(map(int, CURVE_OIDS[curve].split("."))))
    return b"\x06" + bytes([len(contents)]) + contents


def curve_of(parameters: bytes | None) -> str | None:
    """The curve that an EC key's parameters name in DER, None for anything else."""
    return next((curve for curve in CURVE_OIDS if parameters == named_curve(curve)), None)


@dataclasses.dataclass(frozen=True)
class AlgorithmId:
    oid: str
    parameters: bytes | None

    @classmethod
    def read(cls, value) -> AlgorithmId:
        params = value.get("parameters")
        return cls(oid(value["algorithm"]), bytes(params) if params is not None else None)


@dataclasses.dataclass(frozen=True)
class Signature:
    """A signature algorithm as the provider contract names it, with its parameters."""

    family: str  # 'rsa-pkcs1', 'rsa-pss', 'ecdsa', 'ed25519', 'ml-dsa'
    digest: str | None
    salt_length: int | None = None
    name: str | None = None


def _pss(parameters: bytes) -> tuple[str, int]:
    """The digest and the salt length of RSASSA-PSS-params (RFC 4055 §3.1), a signature's or a key's."""
    params = _der((PSS_MODULE, "RSASSA-PSS-params"), parameters, "RSASSA-PSS-params")[1]
    digest = _HASH_OIDS.get(oid(params.get("hashAlgorithm", {}).get("algorithm", _SHA1)))
    mgf = params.get("maskGenAlgorithm")
    mgf_hash = None
    if mgf is not None and oid(mgf["algorithm"]) == MGF1 and mgf.get("parameters") is not None:
        inner, what = bytes(mgf["parameters"]), "MGF1's HashAlgorithm"
        mgf_hash = _HASH_OIDS.get(
            oid(_der((PSS_MODULE, "HashAlgorithm"), inner, what)[1]["algorithm"])
        )
    if digest is None or mgf_hash != digest or params.get("trailerField", 1) != 1:
        raise PkixError("unsupported", "RSASSA-PSS other than SHA-2 with MGF1 over the same digest")
    return digest, int(params.get("saltLength", 20))


def deprecated_digest(alg: AlgorithmId) -> str | None:
    """MD5 or SHA-1 where a signature algorithm hashes with it (RFC 9846 §4.5.1.3), None for any other."""
    if alg.oid != RSASSA_PSS:
        return _DEPRECATED.get(alg.oid)
    if alg.parameters is None:
        return None
    params = _der((PSS_MODULE, "RSASSA-PSS-params"), alg.parameters, "RSASSA-PSS-params")[1]
    named = oid(params.get("hashAlgorithm", {}).get("algorithm", _SHA1))
    return {".".join(map(str, _SHA1)): "sha1", _MD5: "md5"}.get(named)


def signature_algorithm(alg: AlgorithmId) -> Signature:
    if alg.oid in _RSA_PKCS1:
        if alg.parameters != NULL:
            raise PkixError(
                "profile", "an RSA PKCS #1 v1.5 signature's parameters are NULL (RFC 4055 §5)"
            )
        return Signature("rsa-pkcs1", _RSA_PKCS1[alg.oid])
    if alg.oid in _ECDSA:
        if alg.parameters is not None:
            raise PkixError(
                "profile", "an ECDSA signature algorithm has no parameters (RFC 5758 §3.2)"
            )
        return Signature("ecdsa", _ECDSA[alg.oid])
    if alg.oid == ED25519:
        if alg.parameters is not None:
            raise PkixError("profile", "Ed25519 has no parameters (RFC 8410 §3)")
        return Signature("ed25519", None, name="ed25519")
    if alg.oid in _ML_DSA:
        if alg.parameters is not None:
            raise PkixError("profile", "ML-DSA has no parameters (RFC 9881)")
        return Signature("ml-dsa", None, name=_ML_DSA[alg.oid])
    if alg.oid == RSASSA_PSS:
        if alg.parameters is None:
            raise PkixError(
                "profile", "an RSASSA-PSS signature carries its parameters (RFC 4055 §3.1)"
            )
        digest, salt = _pss(alg.parameters)
        return Signature("rsa-pss", digest, salt)
    raise PkixError("unsupported", f"the signature algorithm {alg.oid}")


@dataclasses.dataclass(frozen=True)
class PublicKey:
    """A subject public key: its algorithm, and the key as the provider contract takes it."""

    kind: str  # 'rsa', 'ec', 'ed25519', 'ml-dsa'
    key: object
    curve: str | None = None
    #: what the key is limited to, where its algorithm says so: "rsa-pss" (RFC 4055 §1.2), or the name of a kind of one use
    name: str | None = None
    bits: int = 0
    #: an RSASSA-PSS key's own parameters, if it has any: the digest, and the shortest salt (RFC 4055 §3.3)
    pss: tuple[str, int] | None = None


def public_key(spki: dict) -> PublicKey:
    alg = AlgorithmId.read(spki["algorithm"])
    bits = spki["subjectPublicKey"]
    octets, unused = bytes(bits.octets), getattr(bits, "unused", 0)
    if unused:
        raise PkixError("der", "a subject public key is a whole number of octets")
    if alg.oid in (RSA_ENCRYPTION, RSASSA_PSS):
        if alg.oid == RSA_ENCRYPTION and alg.parameters != NULL:
            raise PkixError("profile", "rsaEncryption's parameters are NULL (RFC 3279 §2.3.1)")
        value = _der((ALGS, "RSAPublicKey"), octets, "RSAPublicKey")[1]
        n, e = int(value["modulus"]), int(value["publicExponent"])
        if n <= 0 or e <= 0:
            raise PkixError("der", "an RSA modulus and exponent are positive")
        # RFC 4055 §1.2: such a key signs by RSASSA-PSS alone, and by its own parameters where it has them
        limited = alg.oid == RSASSA_PSS
        pss = _pss(alg.parameters) if limited and alg.parameters is not None else None
        key = RsaPublicKey(n, e)
        return PublicKey("rsa", key, None, "rsa-pss" if limited else None, n.bit_length(), pss)
    if alg.oid == EC_PUBLIC_KEY:
        curve = curve_of(alg.parameters)
        if curve is None:
            raise PkixError(
                "unsupported",
                "an EC key on a curve other than P-256 or P-384, or that names none (RFC 5480 §2.1.1)",
            )
        field = CURVES[curve][0]
        if len(octets) != 1 + 2 * field or octets[0] != 0x04:
            raise PkixError("unsupported", "an EC public key other than an uncompressed point")
        return PublicKey("ec", octets, curve=curve, bits=8 * field)
    if alg.oid == ED25519:
        if alg.parameters is not None or len(octets) != 32:
            raise PkixError("profile", "an Ed25519 key is 32 octets with no parameters")
        return PublicKey("ed25519", octets, name="ed25519", bits=256)
    if alg.oid == X25519:
        if alg.parameters is not None or len(octets) != 32:
            raise PkixError(
                "profile", "an X25519 key is 32 octets with no parameters (RFC 8410 §3)"
            )
        return PublicKey("x25519", octets, name="x25519", bits=256)
    if alg.oid in _ML_DSA:
        name = _ML_DSA[alg.oid]
        if alg.parameters is not None or len(octets) != MLDSA_SIZES[name][0]:
            raise PkixError(
                "profile", f"an {name} key is {MLDSA_SIZES[name][0]} octets with no parameters"
            )
        return PublicKey("ml-dsa", octets, name=name)
    raise PkixError("unsupported", f"the public key algorithm {alg.oid}")


def provider_algorithm(sig: Signature, key: PublicKey) -> str:
    """The provider contract's name for a signature by `key` under `sig`, or 'unsupported'."""
    if sig.family in ("rsa-pkcs1", "rsa-pss") and key.kind == "rsa":
        if key.name == "rsa-pss" and sig.family != "rsa-pss":
            raise PkixError(
                "profile", f"a {sig.family} signature by a key for RSASSA-PSS alone (RFC 4055 §1.2)"
            )
        if key.pss is not None and (sig.digest != key.pss[0] or sig.salt_length < key.pss[1]):
            raise PkixError(
                "profile",
                "an RSASSA-PSS signature by other parameters than its key's (RFC 4055 §3.3)",
            )
        return f"{sig.family}-{sig.digest}"
    if sig.family == "ecdsa" and key.kind == "ec":
        return f"ecdsa-{key.curve.lower().replace('-', '')}-{sig.digest}"
    if sig.family in ("ed25519", "ml-dsa") and key.kind == sig.family and key.name == sig.name:
        return sig.name
    raise PkixError("profile", f"a {sig.family} signature by a {key.kind} key")


# --- extensions -----------------------------------------------------------------------------

BASIC_CONSTRAINTS, KEY_USAGE, EXT_KEY_USAGE = "2.5.29.19", "2.5.29.15", "2.5.29.37"
SUBJECT_ALT_NAME, ISSUER_ALT_NAME, NAME_CONSTRAINTS = "2.5.29.17", "2.5.29.18", "2.5.29.30"
CERTIFICATE_POLICIES, POLICY_MAPPINGS, POLICY_CONSTRAINTS = "2.5.29.32", "2.5.29.33", "2.5.29.36"
INHIBIT_ANY_POLICY, AUTHORITY_KEY_ID, SUBJECT_KEY_ID = "2.5.29.54", "2.5.29.35", "2.5.29.14"
CRL_DISTRIBUTION_POINTS, FRESHEST_CRL, AUTHORITY_INFO_ACCESS = (
    "2.5.29.31",
    "2.5.29.46",
    "1.3.6.1.5.5.7.1.1",
)
SUBJECT_INFO_ACCESS, SUBJECT_DIRECTORY_ATTRIBUTES = "1.3.6.1.5.5.7.1.11", "2.5.29.9"
ANY_POLICY = "2.5.29.32.0"
KEY_USAGE_BITS = (
    "digitalSignature",
    "nonRepudiation",
    "keyEncipherment",
    "dataEncipherment",
    "keyAgreement",
    "keyCertSign",
    "cRLSign",
    "encipherOnly",
    "decipherOnly",
)

#: The certificate extensions this implementation processes; any other critical one is refused.
PROCESSED = frozenset(
    {
        BASIC_CONSTRAINTS,
        KEY_USAGE,
        EXT_KEY_USAGE,
        SUBJECT_ALT_NAME,
        ISSUER_ALT_NAME,
        NAME_CONSTRAINTS,
        CERTIFICATE_POLICIES,
        POLICY_MAPPINGS,
        POLICY_CONSTRAINTS,
        INHIBIT_ANY_POLICY,
        AUTHORITY_KEY_ID,
        SUBJECT_KEY_ID,
        CRL_DISTRIBUTION_POINTS,
        FRESHEST_CRL,
        AUTHORITY_INFO_ACCESS,
        SUBJECT_INFO_ACCESS,
    }
)


@dataclasses.dataclass(frozen=True)
class Extension:
    oid: str
    critical: bool
    value: bytes


@dataclasses.dataclass(frozen=True)
class Subtree:
    base: GeneralName


def _bits(value) -> frozenset[str]:
    octets, unused = bytes(value.octets), getattr(value, "unused", 0)
    total = 8 * len(octets) - unused
    return frozenset(
        KEY_USAGE_BITS[i]
        for i in range(min(total, len(KEY_USAGE_BITS)))
        if octets[i // 8] >> (7 - i % 8) & 1
    )


def key_usages(der: bytes) -> frozenset[str]:
    """The bits of a KeyUsage in DER, by name."""
    return _bits(_ext_value("KeyUsage", der, "a KeyUsage"))


def key_purposes(der: bytes) -> frozenset[str]:
    """The purposes of an ExtKeyUsageSyntax in DER."""
    return frozenset(oid(x) for x in _ext_value("ExtKeyUsageSyntax", der, "an ExtKeyUsageSyntax"))


def distinguished_name(der: bytes) -> Name:
    """A Name in DER."""
    return _name(_der((EXPLICIT, "Name"), der, "a Name")[1])


def _subtrees(values, what: str) -> tuple[Subtree, ...]:
    out = []
    for item in values or ():
        if int(item.get("minimum", 0)) != 0 or item.get("maximum") is not None:
            raise PkixError(
                "profile", f"{what}: a subtree's minimum is 0 and its maximum absent (§4.2.1.10)"
            )
        base = _general_name(item["base"])
        if base.kind == "dNSName" and not (
            base.value == "" or dns_name_ok(base.value, wildcard=False)
        ):
            raise PkixError(
                "profile", f"{what}: the dNSName constraint {base.value!r} is no DNS name"
            )
        if base.kind == "iPAddress":
            if len(base.value) not in (8, 32):
                raise PkixError(
                    "profile", f"{what}: an iPAddress constraint is an address and a mask"
                )
            half = len(base.value) // 2
            mask = format(int.from_bytes(base.value[half:], "big"), f"0{8 * half}b")
            if "01" in mask:
                raise PkixError(
                    "profile", f"{what}: an iPAddress constraint's mask is not contiguous"
                )
        if base.kind == "rfc822Name" and not _email_constraint_ok(base.value):
            raise PkixError(
                "profile", f"{what}: the rfc822Name constraint {base.value!r} is malformed"
            )
        out.append(Subtree(base))
    return tuple(out)


def _email_constraint_ok(value: str) -> bool:
    if "@" in value:
        return mailbox_ok(value)
    return dns_name_ok(value[1:] if value.startswith(".") else value, wildcard=False)


@dataclasses.dataclass(frozen=True)
class Certificate:
    der: bytes
    tbs: bytes
    version: int
    serial: int
    signature_algorithm: AlgorithmId
    issuer: Name
    subject: Name
    not_before: datetime.datetime
    not_after: datetime.datetime
    key: PublicKey | None
    key_error: str | None
    signature: bytes
    extensions: dict
    # the standard extensions, parsed
    ca: bool | None = None
    path_length: int | None = None
    key_usage: frozenset | None = None
    ext_key_usage: frozenset | None = None
    subject_alt_names: tuple | None = None
    permitted: tuple | None = None
    excluded: tuple | None = None
    policies: tuple | None = None
    policy_mappings: tuple | None = None
    require_explicit_policy: int | None = None
    inhibit_policy_mapping: int | None = None
    inhibit_any_policy: int | None = None
    authority_key_id: bytes | None = None
    subject_key_id: bytes | None = None
    crl_distribution_points: tuple | None = None
    #: Rules of §4 that bind the issuing CA and that RFC 5280 asks certificate users to tolerate:
    #: a serial number that is not positive or is past 20 octets (§4.1.2.2: "gracefully handle"),
    #: a GeneralizedTime before 2050 (§4.1.2.5: "MUST be able to process" either encoding).
    #: Recorded, never a refusal; NIST's PKITS holds such certificates valid (4.2.4, 4.4.14).
    notes: tuple = ()

    @property
    def self_issued(self) -> bool:
        return self.issuer.matches(self.subject)

    @property
    def unprocessed_critical(self) -> tuple[str, ...]:
        return tuple(
            sorted(o for o, e in self.extensions.items() if e.critical and o not in PROCESSED)
        )

    @property
    def is_ca(self) -> bool:
        return self.ca is True


def read_certificate(der: bytes) -> Certificate:
    """A certificate from its DER, every profile rule of RFC 5280 §4 that a certificate alone can
    break checked; a refusal is a `PkixError`."""
    node, value = _der((EXPLICIT, "Certificate"), der, "Certificate")
    tbs_node = node.children[0]
    tbs_der = encode_tlv(tbs_node)
    tbs = value["toBeSigned"]
    outer = AlgorithmId.read(value["algorithmIdentifier"])
    inner = AlgorithmId.read(tbs["signature"])
    if outer != inner:
        raise PkixError(
            "profile", "the certificate's two signature algorithm identifiers differ (§4.1.1.2)"
        )
    version = int(tbs.get("version", 0))
    if version not in (0, 1, 2):
        raise PkixError("profile", f"version {value_shown(version + 1)} is not v1, v2 or v3")
    notes: list[str] = []
    serial = int(tbs["serialNumber"])
    if serial <= 0 or (serial.bit_length() + 8) // 8 > 20:
        notes.append("a serial number is a positive integer of at most 20 octets (§4.1.2.2)")
    issuer, subject = _name(tbs["issuer"]), _name(tbs["subject"])
    if issuer.empty:
        raise PkixError("profile", "the issuer is an empty name (§4.1.2.4)")
    validity = tbs["validity"]
    not_before = time(validity["notBefore"], "notBefore", notes)
    not_after = time(validity["notAfter"], "notAfter", notes)
    if ("issuerUniqueID" in tbs or "subjectUniqueID" in tbs) and version == 0:
        raise PkixError("profile", "unique identifiers need v2 or v3 (§4.1.2.8)")
    raw_exts = tbs.get("extensions") or []
    if raw_exts and version != 2:
        raise PkixError("profile", "extensions need v3 (§4.1.2.9)")
    if "extensions" in tbs and not raw_exts:
        raise PkixError("profile", "an empty Extensions sequence (§4.1.2.9: one or more)")
    extensions: dict[str, Extension] = {}
    for item in raw_exts:
        ext = Extension(
            oid(item["extnID"]), bool(item.get("critical", False)), bytes(item["extnValue"])
        )
        if ext.oid in extensions:
            raise PkixError("profile", f"the extension {ext.oid} appears twice (§4.2)")
        extensions[ext.oid] = ext
    try:
        key, key_error = public_key(tbs["subjectPublicKeyInfo"]), None
    except PkixError as exc:
        if exc.code != "unsupported":
            raise
        key, key_error = None, exc.detail
    sig_bits = value["signature"]
    if getattr(sig_bits, "unused", 0):
        raise PkixError("der", "a signature is a whole number of octets")
    fields = _extensions(extensions, subject)
    cert = Certificate(
        bytes(der),
        tbs_der,
        version,
        serial,
        inner,
        issuer,
        subject,
        not_before,
        not_after,
        key,
        key_error,
        bytes(sig_bits.octets),
        extensions,
        **fields,
        notes=tuple(notes),
    )
    _profile(cert)
    return cert


def _extensions(exts: dict, subject: Name) -> dict:
    fields: dict = {}

    def get(oid_: str):
        return exts.get(oid_)

    bc = get(BASIC_CONSTRAINTS)
    if bc:
        v = _ext_value("BasicConstraints", bc.value, "basicConstraints")
        fields["ca"] = bool(v.get("cA", False))
        if "pathLenConstraint" in v:
            if not fields["ca"]:
                raise PkixError("profile", "pathLenConstraint without cA (§4.2.1.9)")
            fields["path_length"] = int(v["pathLenConstraint"])
            if fields["path_length"] < 0:
                raise PkixError("profile", "a negative pathLenConstraint")
    ku = get(KEY_USAGE)
    if ku:
        bits = _bits(_ext_value("KeyUsage", ku.value, "keyUsage"))
        if not bits:
            raise PkixError("profile", "a keyUsage with no bit asserted (§4.2.1.3)")
        fields["key_usage"] = bits
    eku = get(EXT_KEY_USAGE)
    if eku:
        v = _ext_value("ExtKeyUsageSyntax", eku.value, "extKeyUsage")
        if not v:
            raise PkixError("profile", "an empty extKeyUsage (§4.2.1.12)")
        fields["ext_key_usage"] = frozenset(oid(x) for x in v)
    san = get(SUBJECT_ALT_NAME)
    if san:
        names = _general_names(
            _ext_value("GeneralNames", san.value, "subjectAltName"), "subjectAltName"
        )
        for name in names:
            if not san_ok(name):
                raise PkixError(
                    "profile", f"the subjectAltName {name.text()!r} is malformed (§4.2.1.6)"
                )
        fields["subject_alt_names"] = names
    nc = get(NAME_CONSTRAINTS)
    if nc:
        v = _ext_value("NameConstraints", nc.value, "nameConstraints")
        if not v.get("permittedSubtrees") and not v.get("excludedSubtrees"):
            raise PkixError("profile", "a nameConstraints with neither subtree (§4.2.1.10)")
        for part in ("permittedSubtrees", "excludedSubtrees"):
            if part in v and not v[part]:
                raise PkixError("profile", f"an empty {part} (§4.2.1.10: SIZE (1..MAX))")
        fields["permitted"] = (
            _subtrees(v.get("permittedSubtrees"), "permittedSubtrees")
            if "permittedSubtrees" in v
            else None
        )
        fields["excluded"] = _subtrees(v.get("excludedSubtrees"), "excludedSubtrees")
    cp = get(CERTIFICATE_POLICIES)
    if cp:
        v = _ext_value("CertificatePolicies", cp.value, "certificatePolicies")
        if not v:
            raise PkixError("profile", "an empty certificatePolicies")
        seen = [oid(p["policyIdentifier"]) for p in v]
        if len(set(seen)) != len(seen):
            raise PkixError("profile", "a policy appears twice in certificatePolicies (§4.2.1.4)")
        fields["policies"] = tuple(
            (
                oid(p["policyIdentifier"]),
                tuple(
                    (oid(q["policyQualifierId"]), bytes(q.get("qualifier", b"")))
                    for q in p.get("policyQualifiers", ())
                ),
            )
            for p in v
        )
    pm = get(POLICY_MAPPINGS)
    if pm:
        v = _ext_value("PolicyMappings", pm.value, "policyMappings")
        if not v:
            raise PkixError("profile", "an empty policyMappings")
        fields["policy_mappings"] = tuple(
            (oid(m["issuerDomainPolicy"]), oid(m["subjectDomainPolicy"])) for m in v
        )
    pc = get(POLICY_CONSTRAINTS)
    if pc:
        v = _ext_value("PolicyConstraints", pc.value, "policyConstraints")
        if "requireExplicitPolicy" not in v and "inhibitPolicyMapping" not in v:
            raise PkixError("profile", "an empty policyConstraints (§4.2.1.11)")
        fields["require_explicit_policy"] = v.get("requireExplicitPolicy")
        fields["inhibit_policy_mapping"] = v.get("inhibitPolicyMapping")
    iap = get(INHIBIT_ANY_POLICY)
    if iap:
        fields["inhibit_any_policy"] = int(_ext_value("SkipCerts", iap.value, "inhibitAnyPolicy"))
    aki = get(AUTHORITY_KEY_ID)
    if aki:
        v = _ext_value("AuthorityKeyIdentifier", aki.value, "authorityKeyIdentifier")
        if ("authorityCertIssuer" in v) != ("authorityCertSerialNumber" in v):
            raise PkixError(
                "profile",
                "authorityCertIssuer and authorityCertSerialNumber come together (§4.2.1.1)",
            )
        if "keyIdentifier" not in v:
            raise PkixError(
                "profile", "an authorityKeyIdentifier without its keyIdentifier (§4.2.1.1)"
            )
        fields["authority_key_id"] = bytes(v["keyIdentifier"])
    ski = get(SUBJECT_KEY_ID)
    if ski:
        fields["subject_key_id"] = bytes(
            _ext_value("KeyIdentifier", ski.value, "subjectKeyIdentifier")
        )
    cdp = get(CRL_DISTRIBUTION_POINTS)
    if cdp:
        v = _ext_value("CRLDistributionPoints", cdp.value, "cRLDistributionPoints")
        if not v:
            raise PkixError("profile", "an empty cRLDistributionPoints")
        fields["crl_distribution_points"] = tuple(v)
    aia = get(AUTHORITY_INFO_ACCESS)
    if aia:
        v = _ext_value("AuthorityInfoAccessSyntax", aia.value, "authorityInfoAccess")
        if not v:
            raise PkixError("profile", "an empty authorityInfoAccess")
        for item in v:
            name = _general_name(item["accessLocation"])
            if name.kind == "uniformResourceIdentifier" and uri_host(name.value) is None:
                raise PkixError(
                    "profile", f"an authorityInfoAccess location {name.value!r} is no URI"
                )
    return fields


_SIGNING_ONLY = frozenset({"digitalSignature", "nonRepudiation", "keyCertSign", "cRLSign"})


def _profile(cert: Certificate) -> None:
    exts = cert.extensions
    for oid_, label in (
        (AUTHORITY_KEY_ID, "authorityKeyIdentifier"),
        (SUBJECT_KEY_ID, "subjectKeyIdentifier"),
        (AUTHORITY_INFO_ACCESS, "authorityInfoAccess"),
        (SUBJECT_INFO_ACCESS, "subjectInfoAccess"),
        (SUBJECT_DIRECTORY_ATTRIBUTES, "subjectDirectoryAttributes"),
    ):
        if oid_ in exts and exts[oid_].critical:
            raise PkixError("profile", f"{label} is marked critical (§4.2)")
    # nameConstraints MUST be critical (§4.2.1.10). policyConstraints and inhibitAnyPolicy carry
    # the same rule for conforming CAs, but §6.1.4 processes them whatever their criticality and
    # NIST's PKITS holds paths through non-critical ones valid (4.8, 4.10, 4.12): they are read.
    if NAME_CONSTRAINTS in exts and not exts[NAME_CONSTRAINTS].critical:
        raise PkixError("profile", "nameConstraints is not marked critical (§4.2.1.10)")
    if cert.subject.empty:
        san = exts.get(SUBJECT_ALT_NAME)
        if san is None or not san.critical:
            raise PkixError(
                "profile", "an empty subject needs a critical subjectAltName (§4.1.2.6)"
            )
    if cert.key_usage is not None:
        if "keyCertSign" in cert.key_usage and cert.ca is not True:
            raise PkixError("profile", "keyCertSign without cA (§4.2.1.3)")
        if (
            cert.key is not None
            and cert.key.kind in ("ed25519", "ml-dsa")
            and not cert.key_usage <= _SIGNING_ONLY
        ):
            raise PkixError(
                "profile",
                f"a {cert.key.kind} key asserts a key usage it cannot have (RFC 8410 §5, RFC 9881)",
            )
        if (
            cert.key is not None
            and cert.key.kind == "x25519"
            and (
                "keyAgreement" not in cert.key_usage
                or not cert.key_usage <= {"keyAgreement", "encipherOnly", "decipherOnly"}
            )
        ):
            raise PkixError(
                "profile",
                "an X25519 key asserts keyAgreement and nothing beside it but "
                "encipherOnly or decipherOnly (RFC 8410 §5)",
            )
        if (
            cert.key is not None
            and cert.key.kind == "ec"
            and cert.key_usage & {"keyEncipherment", "dataEncipherment"}
        ):
            raise PkixError("profile", "an EC key asserts encipherment (RFC 5480 §3)")
        if cert.key is not None and cert.key.name == "rsa-pss":
            signs = _SIGNING_ONLY if cert.ca else {"digitalSignature", "nonRepudiation"}
            if not cert.key_usage & signs:
                raise PkixError(
                    "profile",
                    "a key for RSASSA-PSS alone asserts no key usage of a signature (RFC 4055 §1.2)",
                )
    if cert.ca is True and cert.subject.empty:
        raise PkixError("profile", "a CA certificate's subject is not empty (§4.1.2.6)")
