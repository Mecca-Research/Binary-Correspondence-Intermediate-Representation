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
import ipaddress
import re
import stringprep
import unicodedata

from bcir.asn1.codec import Strictness
from bcir.asn1.tlv import Tlv, decode_one, encode_tlv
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


def _points(*ranges: tuple[int, int]) -> frozenset[int]:
    return frozenset(cp for first, last in ranges for cp in range(first, last + 1))


#: RFC 4518 §2.2: the code points that are mapped to nothing (the variation selectors as its verified erratum 860 has
#: them, U+FE00 to U+FE0F), and those that are mapped to a space.
_TO_NOTHING = _points(
    (0x00AD, 0x00AD), (0x1806, 0x1806), (0x034F, 0x034F), (0x180B, 0x180D), (0xFE00, 0xFE0F), (0xFFFC, 0xFFFC),
    (0x0000, 0x0008), (0x000E, 0x001F), (0x007F, 0x0084), (0x0086, 0x009F), (0x06DD, 0x06DD), (0x070F, 0x070F),
    (0x180E, 0x180E), (0x200C, 0x200F), (0x202A, 0x202E), (0x2060, 0x2063), (0x206A, 0x206F), (0xFEFF, 0xFEFF),
    (0xFFF9, 0xFFFB), (0x1D173, 0x1D17A), (0xE0001, 0xE0001), (0xE0020, 0xE007F), (0x200B, 0x200B),
)  # fmt: skip
_TO_SPACE = _points(
    (0x0009, 0x000D), (0x0085, 0x0085), (0x0020, 0x0020), (0x00A0, 0x00A0), (0x1680, 0x1680), (0x2000, 0x200A),
    (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000),
)  # fmt: skip
_ASCII_PREPARED = {
    cp: None if cp in _TO_NOTHING else " " for cp in range(128) if cp in _TO_NOTHING | _TO_SPACE
}
_PROHIBITED = (
    stringprep.in_table_a1,
    stringprep.in_table_c8,
    stringprep.in_table_c3,
    stringprep.in_table_c4,
    stringprep.in_table_c5,
)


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


def prepared(text: str) -> str | None:
    """A directory string as RFC 5280 §7.1 compares it: the six steps of RFC 4518 for caseIgnoreMatch on a stored value, with
    the case folding of RFC 3454's table B.2 and the normalization of Unicode 3.2, which is RFC 3454's. None where the fourth
    step refuses a code point (one not assigned then, of private use, a non-character, U+FFFD and the like): such a value
    matches its own text alone."""
    if text.isascii():
        return " ".join(part for part in text.translate(_ASCII_PREPARED).lower().split(" ") if part)
    mapped = []
    for ch in text:
        if ord(ch) not in _TO_NOTHING:
            mapped.append(" " if ord(ch) in _TO_SPACE else stringprep.map_table_b2(ch))
    text = unicodedata.ucd_3_2_0.normalize("NFKC", "".join(mapped))
    if any(ch == "\ufffd" or any(table(ch) for table in _PROHIBITED) for ch in text):
        return None
    # §2.6.1: a space is a SPACE that no combining mark follows. Those at the ends go, and a run of them is one.
    out, gap = [], False
    for i, ch in enumerate(text):
        marked = i + 1 < len(text) and unicodedata.ucd_3_2_0.category(text[i + 1])[0] == "M"
        if ch == " " and not marked:
            gap = bool(out)
            continue
        if gap:
            out.append(" ")
            gap = False
        out.append(ch)
    return "".join(out)


def _matched(raw: bytes, text: str | None) -> tuple:
    """What two attribute values have alike when they match."""
    if text is None:
        return "der", raw
    again = prepared(text)
    return ("unprepared", text) if again is None else ("text", again)


@dataclasses.dataclass(frozen=True)
class Name:
    """A distinguished name: RDNs of (attribute type, raw DER value, text or None)."""

    rdns: tuple[tuple[tuple[str, bytes, str | None], ...], ...]

    @functools.cached_property
    def key(self) -> tuple:
        return tuple(
            frozenset((t, _matched(raw, text)) for t, raw, text in rdn) for rdn in self.rdns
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
    # a form that nothing here reads (an x400Address, an ediPartyName): its octets, and no text of its numbers
    return GeneralName(kind, encode_tlv(modules.type_(IMPLICIT, "GeneralName").encode(value)))


def _general_names(values, what: str) -> tuple[GeneralName, ...]:
    if not values:
        raise PkixError("profile", f"{what} is an empty sequence of names")
    return tuple(_general_name(v) for v in values)


#: id-on-SmtpUTF8Mailbox, the otherName of a mail address whose local part is beyond ASCII (RFC 9598 §3).
SMTP_UTF8_MAILBOX = "1.3.6.1.5.5.7.8.9"


def smtp_utf8_mailbox(der: bytes) -> str | None:
    """The address in the value of an SmtpUTF8Mailbox, or None where it is not one as RFC 9598 §3 has it: a UTF8String
    without a byte order mark, whose local part has a character beyond ASCII (an address without one is an rfc822Name), and
    whose domain is LDH labels in lower case, A-labels where the name is an internationalized one."""
    if not der or der[0] != 0x0C:
        return None
    try:
        text = decode_one(der).content.decode("utf-8")
    except Exception:  # no TLV, or no UTF-8: not a mailbox
        return None
    local, at, domain = text.rpartition("@")
    if (
        not at
        or "\ufeff" in text
        or local.isascii()
        or any(ch <= " " or ch == "\x7f" for ch in local)
    ):
        return None
    if not dns_name_ok(domain, wildcard=False) or domain != domain.lower():
        return None
    return text


def san_ok(name: GeneralName) -> bool:
    """A subjectAltName entry in the syntax RFC 5280 §4.2.1.6 requires of its form: none is empty, a URI is an absolute
    one by RFC 3986 whose authority, where it has one, has a host; an SmtpUTF8Mailbox is RFC 9598's."""
    if name.kind == "dNSName":
        return dns_name_ok(name.value, wildcard=True)
    if name.kind == "iPAddress":
        return len(name.value) in (4, 16)
    if name.kind == "rfc822Name":
        return mailbox_ok(name.value)
    if name.kind == "uniformResourceIdentifier":
        return uri_ok(name.value)
    if name.kind == "directoryName":
        return not name.value.empty
    if name.kind == "otherName" and name.value[0] == SMTP_UTF8_MAILBOX:
        return smtp_utf8_mailbox(name.value[1]) is not None
    return True


_URI_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:", re.ASCII)
_PCHAR = r"[A-Za-z0-9\-._~!$&'()*+,;=:@]|%[0-9A-Fa-f]{2}"
_URI_PATH = re.compile(rf"(?:{_PCHAR}|/)*\Z", re.ASCII)
_URI_QUERY = re.compile(rf"(?:{_PCHAR}|[/?])*\Z", re.ASCII)
_URI_USER = re.compile(r"(?:[A-Za-z0-9\-._~!$&'()*+,;=:]|%[0-9A-Fa-f]{2})*\Z", re.ASCII)
_URI_NAME = re.compile(r"(?:[A-Za-z0-9\-._~!$&'()*+,;=]|%[0-9A-Fa-f]{2})*\Z", re.ASCII)


def uri_parts(uri: str) -> tuple[str, str | None] | None:
    """(scheme, host) of a URI by RFC 3986 §3, the host None where the URI has no authority and empty where the authority
    names none; None for what is no URI with a scheme and something after it (RFC 5280 §4.2.1.6: no relative reference)."""
    m = _URI_SCHEME.match(uri)
    if not m or not uri.isascii():
        return None
    rest, _, fragment = uri[m.end() :].partition("#")
    hier, _, query = rest.partition("?")
    if not rest or not _URI_QUERY.match(query) or not _URI_QUERY.match(fragment):
        return None
    if not hier.startswith("//"):
        return (m.group()[:-1], None) if _URI_PATH.match(hier) else None
    authority, slash, path = hier[2:].partition("/")
    user, _, host = authority.rpartition("@")
    if host.startswith("["):
        host, bracket, port = host.partition("]")
        if not bracket or (port and not port.startswith(":")):
            return None
        host, port = host + "]", port[1:]
    else:
        host, _, port = host.partition(":")
        if not _URI_NAME.match(host):
            return None
    if (
        not (port == "" or port.isdigit())
        or not _URI_USER.match(user)
        or not _URI_PATH.match(slash + path)
    ):
        return None
    return m.group()[:-1], host


def _address(host: str) -> bool:
    try:
        ipaddress.ip_address(host[1:-1] if host.startswith("[") else host)
    except ValueError:
        return False
    return host.startswith("[") == (":" in host)


def uri_ok(uri: str) -> bool:
    """RFC 5280 §4.2.1.6: a URI with a scheme and what follows it, whose authority, where it has one, has a fully qualified
    domain name or an IP address as its host."""
    parts = uri_parts(uri)
    if parts is None:
        return False
    host = parts[1]
    return host is None or _address(host) or dns_name_ok(host, wildcard=False)


def uri_host(uri: str) -> str | None:
    """The host of a URI where that is a domain name; None where the URI has no authority, or an address or nothing as
    its host: the URIs that §4.2.1.10 has rejected under a constraint on URIs."""
    parts = uri_parts(uri)
    if parts is None or not parts[1]:
        return None
    return parts[1] if dns_name_ok(parts[1], wildcard=False) else None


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


#: `trailerField [3] 1`, which DER leaves out and RFC 4055 §3.1 has a validator recognize where it is written.
_TRAILER_WRITTEN = bytes.fromhex("a303020101")


def _pss_params(parameters: bytes):
    """RSASSA-PSS-params in DER, and with their trailerField of 1 written: "Implementations that perform signature
    validation MUST recognize both a present trailerField field with value 1 and an absent trailerField field" (RFC 4055
    §3.1)."""
    what = "RSASSA-PSS-params"
    try:
        return _der((PSS_MODULE, what), parameters, what)[1]
    except PkixError as refusal:
        try:
            node = decode_one(bytes(parameters))
            written = bool(node.children) and encode_tlv(node.children[-1]) == _TRAILER_WRITTEN
        except Exception:  # no TLV at all: the refusal above says so (L1)
            written = False
        if not written:
            raise refusal from None
        without = encode_tlv(Tlv(node.tag, children=node.children[:-1]))
        return _der((PSS_MODULE, what), without, what)[1]


def _pss(parameters: bytes) -> tuple[str, int]:
    """The digest and the salt length of RSASSA-PSS-params (RFC 4055 §3.1), a signature's or a key's."""
    params = _pss_params(parameters)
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
    try:
        params = _pss_params(alg.parameters)
    except PkixError:  # parameters that are none name no digest
        return None
    named = oid(params.get("hashAlgorithm", {}).get("algorithm", _SHA1))
    return {".".join(map(str, _SHA1)): "sha1", _MD5: "md5"}.get(named)


def signature_algorithm(alg: AlgorithmId) -> Signature:
    if alg.oid in _RSA_PKCS1:
        if alg.parameters not in (None, NULL):
            # RFC 4055 §5: "MUST accept the parameters being absent as well as present"
            raise PkixError(
                "profile",
                "an RSA PKCS #1 v1.5 signature's parameters are NULL or absent (RFC 4055 §5)",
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
#: The two policy qualifiers that RFC 5280 §4.2.1.4 defines: a pointer to a practice statement, and a user notice.
QT_CPS, QT_UNOTICE = "1.3.6.1.5.5.7.2.1", "1.3.6.1.5.5.7.2.2"
#: No revocation information is published for the certificate (RFC 9608), or none is asked of a responder's (RFC 6960
#: §4.2.2.2.1): a NULL each.
NO_REV_AVAIL, OCSP_NOCHECK = "2.5.29.56", "1.3.6.1.5.5.7.48.1.5"
AD_OCSP = "1.3.6.1.5.5.7.48.1"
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
        NO_REV_AVAIL,
        OCSP_NOCHECK,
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
        if base.kind == "uniformResourceIdentifier" and not dns_name_ok(
            base.value[1:] if base.value.startswith(".") else base.value, wildcard=False
        ):
            raise PkixError(
                "profile",
                f"{what}: the URI constraint {base.value!r} is no host and no domain (§4.2.1.10)",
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
    issuer_alt_names: tuple | None = None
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
    #: RFC 9608 §4: the certificate says that its revocation is not to be looked up (noRevAvail, or ocsp-nocheck).
    no_revocation: bool = False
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
    """A certificate from its DER, held to the rules of RFC 5280 §4 that it can break alone and that this reader
    knows: the fields, each extension of `PROCESSED` in its syntax and its criticality, and what one extension asks of
    another. A refusal is a `PkixError`. Rules that bind the CA and that §4 asks a user to tolerate are `notes`."""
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
    ian = get(ISSUER_ALT_NAME)
    if ian:
        # §4.2.1.7: encoded as subjectAltName is
        names = _general_names(
            _ext_value("GeneralNames", ian.value, "issuerAltName"), "issuerAltName"
        )
        for name in names:
            if not san_ok(name):
                raise PkixError(
                    "profile", f"the issuerAltName {name.text()!r} is malformed (§4.2.1.7)"
                )
        fields["issuer_alt_names"] = names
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
        if cp.critical:
            # §4.2.1.4: a critical one is interpreted with its qualifiers, or the certificate is rejected
            for policy in v:
                for q in policy.get("policyQualifiers", ()):
                    kind, value = oid(q["policyQualifierId"]), bytes(q.get("qualifier", b""))
                    if kind == QT_CPS:
                        _ext_value("CPSuri", value, "a policy's CPS pointer")
                    elif kind == QT_UNOTICE:
                        _ext_value("UserNotice", value, "a policy's user notice")
                    else:
                        raise PkixError(
                            "unsupported",
                            f"a critical certificatePolicies with the qualifier {kind}, which is not "
                            "interpreted (§4.2.1.4)",
                        )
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
        fields["crl_distribution_points"] = _distribution_points(cdp.value, "cRLDistributionPoints")
    fresh = get(FRESHEST_CRL)
    if fresh:
        _distribution_points(fresh.value, "freshestCRL")  # §4.2.1.15: the same syntax
    methods = set()
    for ext, type_name, what in (
        (get(AUTHORITY_INFO_ACCESS), "AuthorityInfoAccessSyntax", "authorityInfoAccess"),
        (get(SUBJECT_INFO_ACCESS), "SubjectInfoAccessSyntax", "subjectInfoAccess"),
    ):
        if not ext:
            continue
        v = _ext_value(type_name, ext.value, what)
        if not v:
            raise PkixError("profile", f"an empty {what}")
        for item in v:
            name = _general_name(item["accessLocation"])
            if name.kind == "uniformResourceIdentifier" and uri_parts(name.value) is None:
                raise PkixError("profile", f"an {what} location {name.value!r} is no URI")
            if ext.oid == AUTHORITY_INFO_ACCESS:
                methods.add(oid(item["accessMethod"]))
    for marker, what in ((NO_REV_AVAIL, "noRevAvail"), (OCSP_NOCHECK, "ocsp-nocheck")):
        ext = get(marker)
        if ext and ext.value != b"\x05\x00":
            raise PkixError("der", f"{what} is a NULL")
        fields["no_revocation"] = fields.get("no_revocation", False) or bool(ext)
    if get(NO_REV_AVAIL):
        # RFC 9608 §3: "the relying party MUST consider the certificate invalid"
        for broken, what in (
            (fields.get("ca") is True, "is a CA's"),
            (bool(cdp), "has cRLDistributionPoints"),
            (bool(fresh), "has a freshestCRL"),
            (AD_OCSP in methods, "names an OCSP responder"),
        ):
            if broken:
                raise PkixError("profile", f"a certificate with noRevAvail {what} (RFC 9608 §3)")
    return fields


def _distribution_points(der: bytes, what: str) -> tuple:
    """§4.2.1.13: one point or more, each with a name or a cRLIssuer; a name relative to the CRL issuer where at most
    one such issuer is named."""
    points = _ext_value("CRLDistributionPoints", der, what)
    if not points:
        raise PkixError("profile", f"an empty {what}")
    for point in points:
        if "distributionPoint" not in point and "cRLIssuer" not in point:
            raise PkixError(
                "profile",
                f"{what}: a distribution point without a name and a cRLIssuer (§4.2.1.13)",
            )
        issuers = _general_names(point["cRLIssuer"], "cRLIssuer") if "cRLIssuer" in point else ()
        if "distributionPoint" in point:
            kind, inner = point["distributionPoint"]
            if kind == "fullName":
                _general_names(inner, "a distribution point's fullName")
            elif kind == "nameRelativeToCRLIssuer":
                _name(("rdnSequence", [inner]))  # read here, not while a path is validated
            if kind != "fullName" and len(issuers) > 1:
                raise PkixError(
                    "profile",
                    f"{what}: a name relative to the CRL issuer beside more than one cRLIssuer (§4.2.1.13)",
                )
    return tuple(points)


_SIGNING_ONLY = frozenset({"digitalSignature", "nonRepudiation", "keyCertSign", "cRLSign"})


def _profile(cert: Certificate) -> None:
    exts = cert.extensions
    for oid_, label in (
        (AUTHORITY_KEY_ID, "authorityKeyIdentifier"),
        (SUBJECT_KEY_ID, "subjectKeyIdentifier"),
        (AUTHORITY_INFO_ACCESS, "authorityInfoAccess"),
        (SUBJECT_INFO_ACCESS, "subjectInfoAccess"),
        (SUBJECT_DIRECTORY_ATTRIBUTES, "subjectDirectoryAttributes"),
        (FRESHEST_CRL, "freshestCRL"),
        (NO_REV_AVAIL, "noRevAvail"),
    ):
        if oid_ in exts and exts[oid_].critical:
            raise PkixError("profile", f"{label} is marked critical (§4.2, RFC 9608 §2)")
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
        if cert.path_length is not None and "keyCertSign" not in cert.key_usage:
            raise PkixError("profile", "pathLenConstraint without keyCertSign (§4.2.1.9)")
        if (
            cert.key is not None
            and cert.key.kind == "ed25519"
            and cert.ca is True
            and "keyCertSign" not in cert.key_usage
        ):
            raise PkixError("profile", "an Ed25519 CA's key usage lacks keyCertSign (RFC 9295 §3)")
        if (
            cert.key is not None
            and cert.key.kind in ("ed25519", "ml-dsa")
            and not cert.key_usage <= _SIGNING_ONLY
        ):
            raise PkixError(
                "profile",
                f"a {cert.key.kind} key asserts a key usage it cannot have (RFC 9295 §3, RFC 9881)",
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
                "encipherOnly or decipherOnly (RFC 9295 §3)",
            )
        if (
            cert.key is not None
            and cert.key.kind == "ec"
            and cert.key_usage & {"keyEncipherment", "dataEncipherment"}
        ):
            raise PkixError("profile", "an EC key asserts encipherment (RFC 8813 §3)")
        if cert.key is not None and cert.key.name == "rsa-pss":
            signs = _SIGNING_ONLY if cert.ca else {"digitalSignature", "nonRepudiation"}
            if not cert.key_usage & signs:
                raise PkixError(
                    "profile",
                    "a key for RSASSA-PSS alone asserts no key usage of a signature (RFC 4055 §1.2)",
                )
    if cert.ca is True and cert.subject.empty:
        raise PkixError("profile", "a CA certificate's subject is not empty (§4.1.2.6)")
