"""IF-21: private key packages (PKCS #8 / RFC 5958), PKCS #1 RSA keys, and PKCS #10 requests.

Every reader is DER-strict (re-encoding reproduces the octets) and refuses by name what it does
not support. A private key is read into the form IF-19's provider contract takes: an
`RsaPrivateKey` (its CRT values checked against its primes), an EC scalar of the field's length,
the 32-octet Ed25519 or X25519 key, the ML-DSA seed, the ML-KEM seed. A certification request
is read, and its proof of possession (the request signed by the key it carries, RFC 2986 §3)
verified through a provider; a request whose signature does not verify is a refusal.
"""

from __future__ import annotations

import dataclasses

from bcir.asn1.codec import Oid, Strictness
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.values import BitString
from bcir.cms import modules
from bcir.cms.signed import CmsError, decode, encode, oid
from bcir.crypto.policy import CURVES, MLDSA_SIZES, CryptoError
from bcir.crypto.provider import RsaPrivateKey, RsaPublicKey
from bcir.pkix import x509

_CURVE_OIDS = {"P-256": "1.2.840.10045.3.1.7", "P-384": "1.3.132.0.34"}
_ML_DSA = {
    "2.16.840.1.101.3.4.3.17": "ml-dsa-44",
    "2.16.840.1.101.3.4.3.18": "ml-dsa-65",
    "2.16.840.1.101.3.4.3.19": "ml-dsa-87",
}
_ML_KEM = {
    "2.16.840.1.101.3.4.4.1": "ml-kem-512",
    "2.16.840.1.101.3.4.4.2": "ml-kem-768",
    "2.16.840.1.101.3.4.4.3": "ml-kem-1024",
}
X25519 = "1.3.101.110"


def _oid_of(text: str) -> Oid:
    return Oid(int(a) for a in text.split("."))


@dataclasses.dataclass(frozen=True)
class PrivateKey:
    kind: str  # 'rsa', 'ec', 'ed25519', 'x25519', 'ml-dsa', 'ml-kem'
    key: object
    curve: str | None = None
    name: str | None = None
    public: bytes | None = None  # RFC 5958's publicKey, when the package carries it


# --- PKCS #1 -----------------------------------------------------------------------------------


def read_rsa_private(der: bytes) -> RsaPrivateKey:
    v = decode(modules.KEY_FORMATS, "RSAPrivateKey", der, "RSAPrivateKey", strict=True)[1]
    if int(v["version"]) != 0 or "otherPrimeInfos" in v:
        raise CmsError(
            "unsupported", "an RSA private key of more than two primes (RFC 8017 A.1.2 version 1)"
        )
    n, e, d, p, q = (
        int(v[k]) for k in ("modulus", "publicExponent", "privateExponent", "prime1", "prime2")
    )
    if (
        p * q != n
        or int(v["exponent1"]) != d % (p - 1)
        or int(v["exponent2"]) != d % (q - 1)
        or int(v["coefficient"]) != pow(q, -1, p)
    ):
        raise CmsError("syntax", "an RSA private key whose CRT values are not its primes'")
    return RsaPrivateKey(n, e, d, p, q)


def write_rsa_private(key: RsaPrivateKey) -> bytes:
    return encode(
        modules.KEY_FORMATS,
        "RSAPrivateKey",
        {
            "version": 0,
            "modulus": key.n,
            "publicExponent": key.e,
            "privateExponent": key.d,
            "prime1": key.p,
            "prime2": key.q,
            "exponent1": key.d % (key.p - 1),
            "exponent2": key.d % (key.q - 1),
            "coefficient": pow(key.q, -1, key.p),
        },
    )


def read_rsa_public(der: bytes) -> RsaPublicKey:
    v = decode("rfc5912/PKIXAlgs-2009", "RSAPublicKey", der, "RSAPublicKey", strict=True)[1]
    return RsaPublicKey(int(v["modulus"]), int(v["publicExponent"]))


def write_rsa_public(key: RsaPublicKey) -> bytes:
    return encode(
        "rfc5912/PKIXAlgs-2009", "RSAPublicKey", {"modulus": key.n, "publicExponent": key.e}
    )


# --- PKCS #8 / RFC 5958 ------------------------------------------------------------------------


def read_pkcs8(der: bytes) -> PrivateKey:
    """A private key from a OneAsymmetricKey (v1, PKCS #8's PrivateKeyInfo, or v2 with its
    publicKey)."""
    v = decode(modules.KEY_PACKAGE, "OneAsymmetricKey", der, "OneAsymmetricKey", strict=True)[1]
    version = int(v["version"])
    if version not in (0, 1):
        raise CmsError("syntax", f"OneAsymmetricKey version {version} (RFC 5958 §2: v1 or v2)")
    if version == 0 and "publicKey" in v:
        raise CmsError("syntax", "a v1 key package with a publicKey (RFC 5958 §2: v2)")
    public = bytes(v["publicKey"].octets) if "publicKey" in v else None
    alg = x509.AlgorithmId.read(v["privateKeyAlgorithm"])
    inner = bytes(v["privateKey"])
    if alg.oid == x509.RSA_ENCRYPTION:
        if alg.parameters != x509.NULL:
            raise CmsError("syntax", "rsaEncryption's parameters are NULL")
        return PrivateKey("rsa", read_rsa_private(inner), public=public)
    if alg.oid == x509.EC_PUBLIC_KEY:
        if alg.parameters is None or not alg.parameters.startswith(b"\x06"):
            raise CmsError("unsupported", "an EC key without a named curve")
        from bcir.asn1.values import decode_oid

        named = ".".join(map(str, decode_oid(decode_one(alg.parameters).content)))
        curve = next((c for c, o in _CURVE_OIDS.items() if o == named), None)
        if curve is None:
            raise CmsError("unsupported", f"an EC key on the curve {named}")
        ec = decode(modules.KEY_FORMATS, "ECPrivateKey", inner, "ECPrivateKey", strict=True)[1]
        scalar = bytes(ec["privateKey"])
        field, order = CURVES[curve]
        if (
            int(ec["version"]) != 1
            or len(scalar) != field
            or not 0 < int.from_bytes(scalar, "big") < order
        ):
            raise CmsError(
                "syntax", f"an ECPrivateKey on {curve} is version 1 with a scalar in [1, n-1]"
            )
        if "parameters" in ec and ".".join(map(str, ec["parameters"])) != named:
            raise CmsError("syntax", "the ECPrivateKey's curve is not the algorithm's")
        if public is not None:
            raise CmsError(
                "syntax", "an EC key package carries its point inside ECPrivateKey (RFC 5915 §3)"
            )
        point = bytes(ec["publicKey"].octets) if "publicKey" in ec else None
        return PrivateKey("ec", scalar, curve=curve, public=point)
    if alg.oid in (x509.ED25519, X25519):
        if alg.parameters is not None:
            raise CmsError("syntax", "RFC 8410 §7: no parameters")
        key = bytes(
            decode(modules.KEY_FORMATS, "CurvePrivateKey", inner, "CurvePrivateKey", strict=True)[1]
        )
        if len(key) != 32:
            raise CmsError("syntax", "an RFC 8410 private key is 32 octets")
        kind = "ed25519" if alg.oid == x509.ED25519 else "x25519"
        return PrivateKey(kind, key, name=kind, public=public)
    for table, kind, seed_size, type_name in (
        (_ML_DSA, "ml-dsa", 32, "ML-DSA-PrivateKey"),
        (_ML_KEM, "ml-kem", 64, "ML-KEM-PrivateKey"),
    ):
        if alg.oid in table:
            if alg.parameters is not None:
                raise CmsError("syntax", f"{table[alg.oid]} has no parameters")
            form, value = decode(modules.KEY_FORMATS, type_name, inner, type_name, strict=True)[1]
            seed = (
                bytes(value["seed"]) if form == "both" else bytes(value) if form == "seed" else None
            )
            if seed is None:
                raise CmsError(
                    "unsupported",
                    f"an {table[alg.oid]} key without its seed (the expanded form alone)",
                )
            if len(seed) != seed_size:
                raise CmsError("syntax", f"an {table[alg.oid]} seed is {seed_size} octets")
            return PrivateKey(kind, seed, name=table[alg.oid], public=public)
    raise CmsError("unsupported", f"the private key algorithm {alg.oid}")


def write_pkcs8(key: PrivateKey) -> bytes:
    """A v1 OneAsymmetricKey (PKCS #8's PrivateKeyInfo) in DER; v2 when it carries a publicKey."""
    if key.kind == "rsa":
        alg, inner = (
            {"algorithm": _oid_of(x509.RSA_ENCRYPTION), "parameters": x509.NULL},
            write_rsa_private(key.key),
        )
    elif key.kind == "ec":
        alg = {
            "algorithm": _oid_of(x509.EC_PUBLIC_KEY),
            "parameters": encode_tlv(
                decode_one(
                    b"\x06"
                    + bytes([len(_oid_bytes(_CURVE_OIDS[key.curve]))])
                    + _oid_bytes(_CURVE_OIDS[key.curve])
                )
            ),
        }
        ec = {"version": 1, "privateKey": key.key}
        if key.public is not None:
            ec["publicKey"] = BitString(key.public, 0)  # RFC 5915 keeps the point inside
        inner = encode(modules.KEY_FORMATS, "ECPrivateKey", ec)
    elif key.kind in ("ed25519", "x25519"):
        alg = {"algorithm": _oid_of(x509.ED25519 if key.kind == "ed25519" else X25519)}
        inner = encode(modules.KEY_FORMATS, "CurvePrivateKey", key.key)
    elif key.kind in ("ml-dsa", "ml-kem"):
        table = _ML_DSA if key.kind == "ml-dsa" else _ML_KEM
        alg = {"algorithm": _oid_of(next(o for o, n in table.items() if n == key.name))}
        inner = encode(
            modules.KEY_FORMATS,
            "ML-DSA-PrivateKey" if key.kind == "ml-dsa" else "ML-KEM-PrivateKey",
            ("seed", key.key),
        )
    else:
        raise CmsError("unsupported", f"writing a {key.kind} key")
    outer_public = key.public if key.kind != "ec" else None
    value = {
        "version": 1 if outer_public is not None else 0,
        "privateKeyAlgorithm": alg,
        "privateKey": inner,
    }
    if outer_public is not None:
        value["publicKey"] = BitString(key.public, 0)
    return encode(modules.KEY_PACKAGE, "OneAsymmetricKey", value)


def _oid_bytes(text: str) -> bytes:
    from bcir.asn1.values import encode_oid

    return encode_oid(tuple(int(a) for a in text.split(".")))


# --- PKCS #10 ----------------------------------------------------------------------------------


@dataclasses.dataclass
class Request:
    subject: x509.Name
    key: x509.PublicKey | None
    key_error: str | None
    attributes: dict
    code: str  # 'ok' (proof of possession verified) or a refusal
    detail: str = ""
    verified: object = None


def read_request(der: bytes, providers) -> Request:
    """A CertificationRequest (RFC 2986), its signature verified by the key it carries."""
    node, v = decode(
        modules.PKCS10, "CertificationRequest", der, "CertificationRequest", strict=True
    )
    info = v["certificationRequestInfo"]
    if int(info["version"]) != 0:
        raise CmsError("syntax", "a CertificationRequestInfo is version 0 (RFC 2986 §4.1)")
    subject = x509._name(info["subject"])
    try:
        key, key_error = x509.public_key(info["subjectPKInfo"]), None
    except x509.PkixError as exc:
        key, key_error = None, exc.detail
    attributes = {oid(a["type"]): list(a.get("values", ())) for a in info.get("attributes", ())}
    if key is None:
        return Request(subject, None, key_error, attributes, "unsupported", key_error)
    signed = encode_tlv(node.children[0])
    alg = x509.AlgorithmId.read(v["signatureAlgorithm"])
    try:
        sig = x509.signature_algorithm(alg)
        name = x509.provider_algorithm(sig, key)
    except x509.PkixError as exc:
        return Request(
            subject,
            key,
            None,
            attributes,
            "unsupported" if exc.code == "unsupported" else "syntax",
            exc.detail,
        )
    provider = next((p for p in providers if p.supports(name)), None)
    if provider is None:
        return Request(
            subject, key, None, attributes, "unsupported", f"no provider implements {name}"
        )
    try:
        record = provider.verify(
            name, key.key, signed, bytes(v["signature"].octets), salt_length=sig.salt_length
        )
    except CryptoError as exc:
        return Request(subject, key, None, attributes, "signature", f"{name}: {exc.code}")
    return Request(subject, key, None, attributes, "ok", "", record)


def make_request(
    subject_value, spki_value: dict, private, name: str, provider, signature_algorithm: dict
) -> bytes:
    """A DER CertificationRequest of `subject_value` (a Name value) and `spki_value`, signed."""
    info = {"version": 0, "subject": subject_value, "subjectPKInfo": spki_value, "attributes": []}
    info_der = encode(modules.PKCS10, "CertificationRequestInfo", info)
    signature = provider.sign(name, private, info_der)
    info = modules.type_(modules.PKCS10, "CertificationRequestInfo").decode(
        decode_one(info_der), strictness=Strictness.DER
    )
    return encode(
        modules.PKCS10,
        "CertificationRequest",
        {
            "certificationRequestInfo": info,
            "signatureAlgorithm": signature_algorithm,
            "signature": BitString(signature, 0),
        },
    )


__all__ = [
    "MLDSA_SIZES",
    "PrivateKey",
    "Request",
    "make_request",
    "read_pkcs8",
    "read_request",
    "read_rsa_private",
    "read_rsa_public",
    "write_pkcs8",
    "write_rsa_private",
    "write_rsa_public",
]
