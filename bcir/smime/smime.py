"""IF-22: S/MIME 4.0 (RFC 8551) over `bcir.smime.mime` and IF-21's CMS.

Three message forms, each read and made:

* multipart/signed (§3.5.3): the first part signed exactly as it stands between the
  delimiters, in its canonical CRLF form, by a detached SignedData in the second part
  (`application/pkcs7-signature`); `micalg` names the signer's digest (sha-256, sha-384,
  sha-512), and one that does not is refused;
* `application/pkcs7-mime; smime-type=signed-data` (§3.5.2), the opaque form;
* `application/pkcs7-mime; smime-type=enveloped-data` (§3.3) and `authEnveloped-data` (§3.4).

Reading reports what IF-21 reports: a syntax-only read apart from a verification, a signature's
provider and policy, one refusal for every failure to open.
"""

from __future__ import annotations

import dataclasses
import os

from bcir.cms import enveloped, signed
from bcir.cms.signed import CmsError
from bcir.smime import mime

_MICALG = {"sha256": "sha-256", "sha384": "sha-384", "sha512": "sha-512"}


@dataclasses.dataclass
class Read:
    form: str  # 'multipart-signed', 'signed-data', 'enveloped-data', 'authEnveloped-data'
    inner: mime.Entity | None
    signed: signed.SignedResult | None = None
    opened: object = None

    @property
    def verified(self) -> bool:
        return self.signed is not None and self.signed.verified


def read(data: bytes, providers, *, recipient=None, anchors=None, when=None) -> Read:
    """An S/MIME message: its signature verified, or its envelope opened for `recipient`."""
    top = mime.parse(data)
    media, params = top.content_type
    if media == "multipart/signed":
        protocol = params.get("protocol", "").lower()
        if protocol not in ("application/pkcs7-signature", "application/x-pkcs7-signature"):
            raise CmsError("syntax", f"a multipart/signed of the protocol {protocol!r}")
        body = mime.parts(top)
        if len(body) != 2:
            raise CmsError("syntax", "a multipart/signed has exactly two parts (RFC 1847 §2.1)")
        content, sig_part = body
        sig_media, _ = sig_part.content_type
        if sig_media not in ("application/pkcs7-signature", "application/x-pkcs7-signature"):
            raise CmsError("syntax", f"the signature part is {sig_media}")
        result = signed.verify(
            sig_part.decoded(), providers, content=content.raw, anchors=anchors, when=when
        )
        micalg = params.get("micalg", "").lower()
        wanted = {_MICALG.get(s.digest or "", "") for s in result.message.signers}
        if micalg not in wanted:
            raise CmsError(
                "syntax", f"micalg {micalg!r} does not name the signer's digest ({sorted(wanted)})"
            )
        return Read("multipart-signed", content, result)
    if media in ("application/pkcs7-mime", "application/x-pkcs7-mime"):
        kind = params.get("smime-type", "").lower()
        payload = top.decoded()
        found = _cms_kind(payload)
        if not kind:
            kind = (
                found  # the parameter is optional (RFC 8551 §3.2.2): the CMS content type decides
            )
        elif kind != found:
            raise CmsError(
                "syntax", f"smime-type {kind} names other content than the CMS holds ({found})"
            )
        if kind == "signed-data":
            result = signed.verify(payload, providers, anchors=anchors, when=when)
            inner = (
                mime.parse(result.message.content) if result.message.content is not None else None
            )
            return Read("signed-data", inner, result)
        if kind in ("enveloped-data", "authenveloped-data"):
            if recipient is None:
                raise CmsError("recipient", "an envelope read without a recipient")
            opened = enveloped.open_message(payload, recipient, providers)
            return Read(
                "authEnveloped-data" if opened.authenticated else "enveloped-data",
                mime.parse(opened.content),
                opened=opened,
            )
        raise CmsError("unsupported", f"smime-type {kind!r}")
    raise CmsError("syntax", f"{media} is not an S/MIME message")


def _cms_kind(payload: bytes) -> str:
    from bcir.cms import modules

    _, info = signed.decode(modules.CMS, "ContentInfo", payload, "ContentInfo", strict=False)
    return {
        signed.ID_SIGNED_DATA: "signed-data",
        signed.ID_ENVELOPED_DATA: "enveloped-data",
        signed.ID_AUTH_ENVELOPED_DATA: "authenveloped-data",
    }.get(signed.oid(info["contentType"]), "unknown")


def _boundary(random) -> str:
    return "----=_bcir_" + random(12).hex()


def sign(
    content: bytes,
    certificate,
    private_key,
    name: str,
    provider,
    *,
    opaque: bool = False,
    random=os.urandom,
) -> bytes:
    """`content` (a MIME entity's octets) signed: multipart/signed, or the opaque form."""
    canonical = mime.canonical(content)
    if opaque:
        der = signed.sign(canonical, certificate, private_key, name, provider)
        return mime.entity(
            [
                ("MIME-Version", "1.0"),
                (
                    "Content-Type",
                    'application/pkcs7-mime; smime-type=signed-data; name="smime.p7m"',
                ),
                ("Content-Transfer-Encoding", "base64"),
                ("Content-Disposition", 'attachment; filename="smime.p7m"'),
            ],
            mime.encode_base64(der),
        )
    der = signed.sign(canonical, certificate, private_key, name, provider, detached=True)
    digest = "sha512" if name == "ed25519" or name.startswith("ml-dsa") else name.rsplit("-", 1)[-1]
    boundary = _boundary(random)
    signature = mime.entity(
        [
            ("Content-Type", 'application/pkcs7-signature; name="smime.p7s"'),
            ("Content-Transfer-Encoding", "base64"),
            ("Content-Disposition", 'attachment; filename="smime.p7s"'),
        ],
        mime.encode_base64(der),
    )
    body = (
        b"This is a cryptographically signed message in MIME format.\r\n\r\n"
        + b"--"
        + boundary.encode()
        + b"\r\n"
        + canonical
        + b"\r\n--"
        + boundary.encode()
        + b"\r\n"
        + signature
        + b"\r\n--"
        + boundary.encode()
        + b"--\r\n"
    )
    return mime.entity(
        [
            ("MIME-Version", "1.0"),
            (
                "Content-Type",
                f'multipart/signed; protocol="application/pkcs7-signature"; '
                f'micalg={_MICALG[digest]}; boundary="{boundary}"',
            ),
        ],
        body,
    )


def encrypt(content: bytes, recipients, provider, *, cipher: str = "aes-256-cbc") -> bytes:
    """`content` (a MIME entity's octets) in an S/MIME envelope: enveloped-data for AES-CBC,
    authEnveloped-data for AES-GCM."""
    der = enveloped.make(mime.canonical(content), recipients, provider, cipher=cipher)
    kind = "authEnveloped-data" if cipher.endswith("gcm") else "enveloped-data"
    return mime.entity(
        [
            ("MIME-Version", "1.0"),
            ("Content-Type", f'application/pkcs7-mime; smime-type={kind}; name="smime.p7m"'),
            ("Content-Transfer-Encoding", "base64"),
            ("Content-Disposition", 'attachment; filename="smime.p7m"'),
        ],
        mime.encode_base64(der),
    )
