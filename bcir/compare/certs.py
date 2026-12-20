"""IF-9's certificate workload: Mozilla's root store, each certificate parsed and verified.

**The corpus.** The certificates are the CA roots Mozilla's NSS ships (`certdata.txt`) as certifi
bundles them (`cacert.pem`, MPL-2.0): a public, real-world corpus of every key and signature kind
the Web PKI trusts -- RSA and ECDSA, SHA-1 to SHA-512, twenty-octet serial numbers, a negative one
among them, every directory string type. The sdist is fetched by its SHA-256 (`CORPUS`) and never
vendored; the tape is its certificates, framed, in the bundle's order.

**The work** (§4.2: certificates per second, parse and validate, with identical verdicts). Each
certificate is parsed whole -- version, serial number, both signature algorithms, issuer and subject
name by name attribute, validity, the subject's key, every extension -- and validated as far as a
root is: its signature verified under its issuer's key, which for a root is its own, after its two
signature algorithms are held equal (RFC 5280 4.1.1.2), and its validity judged at one instant
(`AT`). A path longer than a root is IF-20's oracle's work, not this workload's: the verdicts here
are the signature's and the validity's.

The two sides:
* `bcir-der`: the generated DER decoder of RFC 5912's `Certificate` (`cgen` with `wide`, so a serial
  number of any length is carried), its signature verified by one function over libcrypto
  (`tools/compare/cert_check.h`) that rebuilds the key from the subject's key info the codec
  re-encodes, and checks the octets the signature covers as received;
* `openssl-x509`: OpenSSL's own parser (`d2i_X509`) and verifier (`X509_verify`), the fold read from
  its accessors.

**The fold** is per certificate, in `reference`'s order: everything the parse reaches, then the two
verdicts. Both drivers' folds must equal `fold`, computed here from the oracle's decode and
pyca/cryptography's verification -- a third reading, so that neither driver is held to the other.
"""

from __future__ import annotations

import base64
import binascii
import re
import struct
import warnings

from .schema import FOLD_INIT, _fold_bytes, _mix

#: certifi's sdist at one release, by its SHA-256, and the member holding the bundle.
CORPUS = {
    "url": (
        "https://files.pythonhosted.org/packages/51/33/4cd27639502f010084bcef7a2036391dd637439901341ce1a530f36f6e51/"
        "certifi-2026.11.20.tar.gz"
    ),
    "sha256": "af1cb240a8133f105aa52684a3a3258339d7f2fd0bd4e2812698ff5cf5588c4e",
    "member": "certifi-2026.11.20/certifi/cacert.pem",
    "license": "MPL-2.0 (Mozilla's certdata.txt, as certifi bundles it)",
}
#: The instant validity is judged at, as YYYYMMDDHHMMSS (UTC).
AT = 20261220000000
#: The codecs, by harness name.
CODECS = ("bcir-der", "openssl-x509")
_PEM = re.compile(r"-----BEGIN CERTIFICATE-----\r?\n(.*?)-----END CERTIFICATE-----", re.S)


class CertError(Exception):
    """A bundle that holds no certificate, a block that is no base64, or no provider to verify
    the reference's signatures with."""


def certificates(pem: bytes) -> list[bytes]:
    """The DER certificates of a PEM bundle, in its order; a block that is no strict base64 is
    refused, and so is a bundle with none."""
    text = pem.decode("ascii")
    out = []
    for block in _PEM.findall(text):
        try:
            out.append(base64.b64decode("".join(block.split()), validate=True))
        except binascii.Error as exc:
            raise CertError(f"certificate {len(out)}: no base64: {exc}") from None
    if not out:
        raise CertError("the bundle holds no certificate")
    return out


def tape(ders: list[bytes]) -> bytes:
    """The certificates framed: a u32 count, then each as a u32 length and its octets."""
    return struct.pack("<I", len(ders)) + b"".join(struct.pack("<I", len(d)) + d for d in ders)


def available() -> bool:
    """Whether pyca/cryptography is here to verify the reference's signatures."""
    try:
        import cryptography.x509  # noqa: F401
    except ImportError:
        return False
    return True


def _time(choice) -> int:
    """A Time as YYYYMMDDHHMMSS: UTCTime's two-digit year in 1950..2049 (RFC 5280 4.1.2.5.1)."""
    form, text = choice
    digits = text.rstrip("Z")
    if form == "utcTime":
        year = int(digits[:2])
        digits = str(1900 + year if year >= 50 else 2000 + year) + digits[2:]
    return int(digits)


def _contents(tlv: bytes) -> tuple[int, bytes]:
    """A TLV's tag number (low form) and contents octets."""
    first = tlv[1]
    if first < 0x80:
        return tlv[0] & 0x1F, tlv[2 : 2 + first]
    k = first & 0x7F
    n = int.from_bytes(tlv[2 : 2 + k], "big")
    return tlv[0] & 0x1F, tlv[2 + k : 2 + k + n]


def _signed(n: int) -> bytes:
    return n.to_bytes(max(1, (n + (n < 0)).bit_length() // 8 + 1), "big", signed=True)


def _name(h: int, name) -> int:
    _form, rdns = name
    h = _mix(h, sum(len(rdn) for rdn in rdns))
    for i, rdn in enumerate(rdns):
        for ava in rdn:
            tag, contents = _contents(ava["value"])
            h = _mix(h, i)
            h = _fold_bytes(h, _oid(ava["type"]))
            h = _mix(h, tag)
            h = _fold_bytes(h, contents)
    return h


def _oid(arcs) -> bytes:
    from bcir.asn1.values import encode_oid

    return encode_oid(tuple(arcs))


def _verdict(der: bytes, same: bool) -> int:
    """The signature's verdict as the drivers fold it: 2 verified, 1 not, 0 not checkable."""
    from cryptography import x509 as cx
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

    if not same:
        return 1  # two signature algorithms: no signature verifies (RFC 5280 4.1.1.2)
    with warnings.catch_warnings():  # one root's serial is negative: read, and noted by pyca
        warnings.simplefilter("ignore")
        cert = cx.load_der_x509_certificate(der)
    key = cert.public_key()
    try:
        if isinstance(key, rsa.RSAPublicKey):
            key.verify(cert.signature, cert.tbs_certificate_bytes, padding.PKCS1v15(),
                       cert.signature_hash_algorithm)  # fmt: skip
        elif isinstance(key, ec.EllipticCurvePublicKey):
            key.verify(
                cert.signature, cert.tbs_certificate_bytes, ec.ECDSA(cert.signature_hash_algorithm)
            )
        else:
            return 0
    except InvalidSignature:
        return 1
    except Exception:  # an algorithm or key the provider will not use: not checkable
        return 0
    return 2


def reference(h: int, der: bytes) -> int:
    """One certificate folded into `h` as both drivers fold it, read by the oracle's DER decoder
    (IF-20's `x509._der`, RFC 5912's modules) and verified by pyca/cryptography."""
    from bcir.pkix import x509

    _node, cert = x509._der((x509.EXPLICIT, "Certificate"), der, "certificate")
    t = cert["toBeSigned"]
    inner, outer = t["signature"], cert["algorithmIdentifier"]
    h = _mix(h, t.get("version", 0))
    h = _fold_bytes(h, _signed(t["serialNumber"]))
    h = _fold_bytes(h, _oid(inner["algorithm"]))
    h = _fold_bytes(h, _oid(outer["algorithm"]))
    h = _name(h, t["issuer"])
    before, after = _time(t["validity"]["notBefore"]), _time(t["validity"]["notAfter"])
    h = _mix(_mix(h, before), after)
    h = _name(h, t["subject"])
    spki = t["subjectPublicKeyInfo"]
    h = _fold_bytes(h, _oid(spki["algorithm"]["algorithm"]))
    h = _mix(h, (spki["subjectPublicKey"].bit_length + 7) // 8)
    extensions = t.get("extensions", [])
    h = _mix(h, len(extensions))
    for ext in extensions:
        h = _fold_bytes(h, _oid(ext["extnID"]))
        h = _mix(h, 1 if ext.get("critical", False) else 0)
        h = _fold_bytes(h, ext["extnValue"])
    h = _mix(h, (cert["signature"].bit_length + 7) // 8)
    same = inner["algorithm"] == outer["algorithm"] and inner.get("parameters") == outer.get(
        "parameters"
    )
    h = _mix(h, _verdict(der, same))
    return _mix(h, 1 if before <= AT <= after else 0)


def verdicts(der: bytes) -> tuple[int, int]:
    """A certificate's two verdicts as the fold carries them: its signature's (2 verified, 1 not,
    0 not checkable) and its validity's at `AT` (1 or 0)."""
    from bcir.pkix import x509

    _node, cert = x509._der((x509.EXPLICIT, "Certificate"), der, "certificate")
    t, outer = cert["toBeSigned"], cert["algorithmIdentifier"]
    inner = t["signature"]
    same = inner["algorithm"] == outer["algorithm"] and inner.get("parameters") == outer.get(
        "parameters"
    )
    before, after = _time(t["validity"]["notBefore"]), _time(t["validity"]["notAfter"])
    return _verdict(der, same), 1 if before <= AT <= after else 0


def fold(ders: list[bytes]) -> str:
    """The fold both drivers must reach over the certificates: 16 hex digits."""
    if not available():
        raise CertError("pyca/cryptography is needed to verify the reference's signatures")
    h = FOLD_INIT
    for der in ders:
        h = reference(h, der)
    return f"{h:016x}"


def build(pem: bytes) -> tuple[bytes, str]:
    """The bundle's tape, and the fold its drivers must reach."""
    ders = certificates(pem)
    return tape(ders), fold(ders)


# --- the drivers -------------------------------------------------------------------------------------

#: The fold of one name, each side reading its own structures into the same values.
_BCIR = r"""
static uint64_t xc_name(uint64_t h, const xc_Name *nm) {
  size_t i, j, total = 0;
  for (i = 0; i < nm->u.rdnSequence.n; i++) total += nm->u.rdnSequence.v[i].n;
  h = dr_fold(h, (uint64_t)total);
  for (i = 0; i < nm->u.rdnSequence.n; i++)
    for (j = 0; j < nm->u.rdnSequence.v[i].n; j++) {
      const xc_Name_rdnSequence_item_item *a = &nm->u.rdnSequence.v[i].v[j];
      unsigned tag = 0;
      const uint8_t *c = NULL;
      size_t cn = 0;
      cert_tlv(a->value.p, a->value.n, &tag, &c, &cn);
      h = dr_fold(h, (uint64_t)i);
      h = dr_fold_bytes(h, a->type.p, a->type.n);
      h = dr_fold(h, (uint64_t)tag);
      h = dr_fold_bytes(h, c, cn);
    }
  return h;
}
static uint64_t xc_time(const xc_Time *t) {
  uint64_t v = 0;
  if (t->tag == XC_Time_utcTime) cert_time(t->u.utcTime.p, t->u.utcTime.n, 1, &v);
  else cert_time(t->u.generalTime.p, t->u.generalTime.n, 0, &v);
  return v;
}
static uint8_t SPKI_[1 << 16];
static uint64_t s1_consume(void) {
  uint64_t h = DR_FOLD_INIT;
  size_t i, e;
  for (i = 0; i < N_; i++) {
    const xc_Certificate *c = &M_[i];
    const xc_TBSCertificate *t = &c->toBeSigned;
    const uint8_t *tbs = NULL;
    size_t tbs_n = 0, spki_n = 0;
    uint64_t before, after;
    int v = -1, same;
    h = dr_fold(h, (uint64_t)cert_small(t->version.p, t->version.n));
    h = dr_fold_bytes(h, t->serialNumber.p, t->serialNumber.n);
    h = dr_fold_bytes(h, t->signature.algorithm.p, t->signature.algorithm.n);
    h = dr_fold_bytes(h, c->algorithmIdentifier.algorithm.p, c->algorithmIdentifier.algorithm.n);
    h = xc_name(h, &t->issuer);
    before = xc_time(&t->validity.notBefore);
    after = xc_time(&t->validity.notAfter);
    h = dr_fold(dr_fold(h, before), after);
    h = xc_name(h, &t->subject);
    h = dr_fold_bytes(h, t->subjectPublicKeyInfo.algorithm.algorithm.p, t->subjectPublicKeyInfo.algorithm.algorithm.n);
    h = dr_fold(h, (uint64_t)((t->subjectPublicKeyInfo.subjectPublicKey.n + 7u) / 8u));
    h = dr_fold(h, (uint64_t)(t->has_extensions ? t->extensions.n : 0u));
    for (e = 0; t->has_extensions && e < t->extensions.n; e++) {
      const xc_TBSCertificate_extensions_item *x = &t->extensions.v[e];
      h = dr_fold_bytes(h, x->extnID.p, x->extnID.n);
      h = dr_fold(h, (uint64_t)(x->critical ? 1u : 0u));
      h = dr_fold_bytes(h, x->extnValue.p, x->extnValue.n);
    }
    h = dr_fold(h, (uint64_t)((c->signature.n + 7u) / 8u));
    same = cert_same(t->signature.algorithm.p, t->signature.algorithm.n, t->signature.has_parameters,
                     t->signature.parameters.p, t->signature.parameters.n,
                     c->algorithmIdentifier.algorithm.p, c->algorithmIdentifier.algorithm.n,
                     c->algorithmIdentifier.has_parameters, c->algorithmIdentifier.parameters.p,
                     c->algorithmIdentifier.parameters.n);
    if (!same) v = 0;
    else if (cert_tbs(F_[i], L_[i], &tbs, &tbs_n) == 0 &&
             xc_der_encode_SubjectPublicKeyInfo(&t->subjectPublicKeyInfo, SPKI_, sizeof SPKI_, &spki_n) == 0)
      /* under the algorithm the signed part names: the two are held equal just above */
      v = cert_verify(SPKI_, spki_n, t->signature.algorithm.p, t->signature.algorithm.n,
                      tbs, tbs_n, c->signature.p, (c->signature.n + 7u) / 8u);
    h = dr_fold(h, (uint64_t)(v + 1));
    h = dr_fold(h, (uint64_t)(before <= CERT_AT && CERT_AT <= after));
  }
  return h;
}
"""

_OPENSSL = r"""
#include <openssl/asn1.h>
#include <openssl/objects.h>
#include <openssl/x509.h>
static X509 **M_;
static void s1_grow(size_t n) { M_ = (X509 **)dr_alloc(n ? n : 1, sizeof *M_); }
static int s1_encode_one(size_t i, uint8_t *out, size_t cap, size_t *len) {
  int n = i2d_X509(M_[i], NULL);
  unsigned char *q = out;
  if (n <= 0) return 4;
  if ((size_t)n > cap) return 1;
  if (i2d_X509(M_[i], &q) != n) return 4;
  *len = (size_t)n;
  return 0;
}
static int s1_decode(const uint8_t *in, size_t n);
@COMMON@
static int s1_decode(const uint8_t *in, size_t n) {
  size_t i;
  int st = s1_frames(in, n);
  if (st) return st;
  for (i = 0; i < N_; i++) {
    const unsigned char *p = F_[i];
    X509_free(M_[i]);
    M_[i] = d2i_X509(NULL, &p, (long)L_[i]);
    if (!M_[i] || p != F_[i] + L_[i]) return 3;
  }
  return 0;
}
static uint64_t ox_obj(uint64_t h, const ASN1_OBJECT *o) {
  return dr_fold_bytes(h, OBJ_get0_data(o), OBJ_length(o));
}
static uint64_t ox_name(uint64_t h, const X509_NAME *nm) {
  int i, n = X509_NAME_entry_count(nm);
  h = dr_fold(h, (uint64_t)n);
  for (i = 0; i < n; i++) {
    const X509_NAME_ENTRY *ne = X509_NAME_get_entry(nm, i);
    const ASN1_STRING *d = X509_NAME_ENTRY_get_data(ne);
    h = dr_fold(h, (uint64_t)X509_NAME_ENTRY_set(ne));
    h = ox_obj(h, X509_NAME_ENTRY_get_object(ne));
    h = dr_fold(h, (uint64_t)ASN1_STRING_type(d));
    h = dr_fold_bytes(h, ASN1_STRING_get0_data(d), (size_t)ASN1_STRING_length(d));
  }
  return h;
}
static uint64_t ox_time(const ASN1_TIME *t) {
  struct tm tm;
  if (!ASN1_TIME_to_tm(t, &tm)) return 0;
  return (uint64_t)(tm.tm_year + 1900) * 10000000000ULL + (uint64_t)(tm.tm_mon + 1) * 100000000ULL +
         (uint64_t)tm.tm_mday * 1000000ULL + (uint64_t)tm.tm_hour * 10000ULL + (uint64_t)tm.tm_min * 100ULL +
         (uint64_t)tm.tm_sec;
}
static uint8_t SERIAL_[1 << 10];
static uint64_t s1_consume(void) {
  uint64_t h = DR_FOLD_INIT;
  size_t i;
  for (i = 0; i < N_; i++) {
    X509 *x = M_[i];
    const ASN1_BIT_STRING *sig = NULL;
    const X509_ALGOR *outer = NULL, *inner = X509_get0_tbs_sigalg(x);
    const ASN1_OBJECT *o = NULL;
    const unsigned char *pk = NULL;
    int pklen = 0, k, n, r;
    unsigned char *q = SERIAL_;
    X509_PUBKEY *pub = X509_get_X509_PUBKEY(x);
    uint64_t before, after;
    h = dr_fold(h, (uint64_t)X509_get_version(x));
    n = i2d_ASN1_INTEGER(X509_get0_serialNumber(x), &q);
    { /* the INTEGER's contents octets: past its tag and length */
      size_t at = 2u;
      if (n > 1 && (SERIAL_[1] & 0x80u)) at += SERIAL_[1] & 0x7Fu;
      h = dr_fold_bytes(h, SERIAL_ + at, n > 0 ? (size_t)n - at : 0u);
    }
    X509_get0_signature(&sig, &outer, x);
    X509_ALGOR_get0(&o, NULL, NULL, inner);
    h = ox_obj(h, o);
    X509_ALGOR_get0(&o, NULL, NULL, outer);
    h = ox_obj(h, o);
    h = ox_name(h, X509_get_issuer_name(x));
    before = ox_time(X509_get0_notBefore(x));
    after = ox_time(X509_get0_notAfter(x));
    h = dr_fold(dr_fold(h, before), after);
    h = ox_name(h, X509_get_subject_name(x));
    X509_PUBKEY_get0_param((ASN1_OBJECT **)&o, &pk, &pklen, NULL, pub);
    h = ox_obj(h, o);
    h = dr_fold(h, (uint64_t)pklen);
    n = X509_get_ext_count(x);
    h = dr_fold(h, (uint64_t)n);
    for (k = 0; k < n; k++) {
      X509_EXTENSION *e = X509_get_ext(x, k);
      const ASN1_OCTET_STRING *d = X509_EXTENSION_get_data(e);
      h = ox_obj(h, X509_EXTENSION_get_object(e));
      h = dr_fold(h, (uint64_t)(X509_EXTENSION_get_critical(e) ? 1 : 0));
      h = dr_fold_bytes(h, ASN1_STRING_get0_data(d), (size_t)ASN1_STRING_length(d));
    }
    h = dr_fold(h, (uint64_t)ASN1_STRING_length(sig));
    r = X509_verify(x, X509_get0_pubkey(x));
    h = dr_fold(h, (uint64_t)((r < 0 ? -1 : r) + 1));
    h = dr_fold(h, (uint64_t)(before <= CERT_AT && CERT_AT <= after));
  }
  return h;
}
"""


def driver_source(codec: str) -> tuple[str, dict]:
    """`codec`'s driver over the tape's certificates, and its files (`links` among them)."""
    from .telecom import _DRIVER_COMMON

    head = f"/* IF-9: {codec} on the certificate workload -- emitted by bcir.compare.certs. */\n"
    head += f'#include "driver.h"\n#include "cert_check.h"\n#define CERT_AT {AT}ULL\n'
    if codec == "openssl-x509":
        body = _OPENSSL.replace("@COMMON@", _DRIVER_COMMON)
        main = (
            "int main(int argc, char **argv) {\n"
            '  dr_codec c = {"openssl-x509", s1_build, s1_encode, s1_decode, s1_consume, s1_tape, NULL};\n'
            "  return dr_main(argc, argv, &c);\n}\n"
        )
        return head + body + main, {"links": ()}
    if codec != "bcir-der":
        raise CertError(f"no certificate codec {codec!r}")
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.cgen import generate
    from bcir.pkix import modules

    types = modules.compiled()["PKIX1Explicit-2009"].types
    out = generate(
        types, ["Certificate", "SubjectPublicKeyInfo"], prefix="xc_", rules=[DER], wide=True
    )
    driver = (
        head
        + f'#include "{out.header_name}"\n'
        + "static xc_Certificate *M_;\nstatic xc_arena A_;\n"
        + "static void s1_grow(size_t n) { M_ = (xc_Certificate *)dr_alloc(n ? n : 1, sizeof *M_); }\n"
        + "static int s1_encode_one(size_t i, uint8_t *out, size_t cap, size_t *len) {\n"
        + "  return xc_der_encode_Certificate(&M_[i], out, cap, len);\n}\n"
        + "static int s1_decode(const uint8_t *in, size_t n);\n"
        + _DRIVER_COMMON
        + "static int s1_decode(const uint8_t *in, size_t n) {\n"
        "  size_t i;\n  int st = s1_frames(in, n);\n  if (st) return st;\n"
        "  if (!A_.base) { A_.cap = 64u * n + (1u << 20); A_.base = (uint8_t *)dr_alloc(A_.cap, 1); }\n"
        "  A_.used = 0;\n"
        "  for (i = 0; i < N_; i++)\n"
        "    if ((st = xc_der_decode_der_Certificate(F_[i], L_[i], &M_[i], &A_)) != 0) return st;\n"
        "  return 0;\n}\n" + _BCIR + "int main(int argc, char **argv) {\n"
        '  dr_codec c = {"bcir-der", s1_build, s1_encode, s1_decode, s1_consume, s1_tape, NULL};\n'
        "  return dr_main(argc, argv, &c);\n}\n"
    )
    return driver, {"links": out.links, out.header_name: out.header, "xc_codec.c": out.source}
