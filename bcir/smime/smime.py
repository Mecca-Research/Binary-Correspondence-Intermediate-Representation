"""IF-22: S/MIME 4.0 (RFC 8551, with the certificate handling of RFC 8550) over `bcir.smime.mime` and IF-21's CMS.

The forms of a message, each read and made:

* multipart/signed (§3.5.3): the first part signed exactly as it stands between the delimiters, in
  its canonical form, by a detached SignedData in the second part (`application/pkcs7-signature`).
  `micalg` names the digests of the signers; one that is wrong is refused, and a name that is not
  known here is passed over (§3.5.3.2);
* `application/pkcs7-mime` with the smime-type of §3.2.2: `signed-data`, the opaque form, `enveloped-data`,
  `authEnveloped-data`, `compressed-data` (§3.6) and `certs-only` (§3.8). The CMS says which it is: the
  parameter may be missing, or a name of a later registration, but not another of these.

`read` takes one layer of a message and `layers` all of them, each in the one before (§3.7).

A signature counts for the sender alone who is named in the certificate: an address of the From or
Sender field is one of the certificate's, where it has any (RFC 8550 §3), and a certificate that says
what it is for is one for signatures and for mail (§4.4.2, §4.4.4). An envelope reports one refusal for
every failure to open, and so does one of AES-CBC whose content is no MIME entity: nothing authenticates
it. The media type alone tells an S/MIME message, never the suffix of a file name, as §3.2.1 has it.

Not here: the header protection of RFC 9788, which updates RFC 8551. An `hp` parameter is passed over wherever it stands,
no header field of a protected entity takes the place of the message's own, and the sender is judged by the From and
Sender of the message as it came.
"""

from __future__ import annotations

import dataclasses
import os

from bcir.cms import compressed, enveloped, modules, signed
from bcir.cms.recipients import uniform
from bcir.cms.signed import CmsError
from bcir.crypto.policy import ALGORITHMS
from bcir.pkix import x509
from bcir.pkix.x509 import EMAIL_ADDRESS
from bcir.refusals import value_shown
from bcir.smime import mime

#: id-kp-emailProtection (RFC 5280 §4.2.1.12) and id-on-SmtpUTF8Mailbox (RFC 9598 §3).
EMAIL_PROTECTION = "1.3.6.1.5.5.7.3.4"
SMTP_UTF8_MAILBOX = x509.SMTP_UTF8_MAILBOX
MAX_LAYERS = 16

_SIGNATURE = ("application/pkcs7-signature", "application/x-pkcs7-signature")
_PKCS7 = ("application/pkcs7-mime", "application/x-pkcs7-mime")
_MICALG = {"sha256": "sha-256", "sha384": "sha-384", "sha512": "sha-512"}
_NAMES_OF_DIGESTS = {"md5", "sha-1", "sha-224", *_MICALG.values()}
#: The forms of application/pkcs7-mime, by the suffix of the file that holds one (§3.2.1), and what CMS calls four of them.
_FORMS = {
    "signed-data": "p7m",
    "enveloped-data": "p7m",
    "authEnveloped-data": "p7m",
    "compressed-data": "p7z",
    "certs-only": "p7c",
}
_CONTENT = {
    signed.ID_SIGNED_DATA: "signed-data",
    signed.ID_ENVELOPED_DATA: "enveloped-data",
    signed.ID_AUTH_ENVELOPED_DATA: "authEnveloped-data",
    compressed.ID_COMPRESSED_DATA: "compressed-data",
}


@dataclasses.dataclass
class Read:
    """One layer of a message."""

    form: str  # 'multipart-signed' or one of application/pkcs7-mime's
    inner: (
        mime.Entity | None
    )  # what is in it, None where that is no MIME entity (another type than id-data)
    signed: signed.SignedResult | None = None  # of a signed message, and of one of certificates
    opened: enveloped.Opened | None = None
    decompressed: compressed.Decompressed | None = None
    #: How the message's From and Sender are to the signers' certificates: 'matches', 'differs', 'no-address' where those
    #: have none, 'unreadable' where a field is not RFC 5322's, and None where there is no field, or no signer known.
    sender: str | None = None

    @property
    def verified(self) -> bool:
        """Every signature verifies, and the message does not say that somebody else has sent it."""
        ours = self.sender not in ("differs", "unreadable")
        return self.signed is not None and self.signed.verified and ours


@dataclasses.dataclass
class _Reader:
    message: mime.Entity  # the outermost entity, which has the message's From and Sender
    providers: object
    recipients: tuple
    trust: dict

    def layer(self, entity: mime.Entity) -> Read:
        media, params = entity.content_type
        if media == "multipart/signed":
            return self.multipart(entity, params)
        if media not in _PKCS7:
            raise CmsError("syntax", f"{media:.80} is not an S/MIME message")
        payload = entity.decoded()
        _, info = signed.decode(modules.CMS, "ContentInfo", payload, "ContentInfo", strict=False)
        form = _CONTENT.get(signed.oid(info["contentType"]))
        if form is None:
            raise CmsError("unsupported", f"the content type {signed.oid(info['contentType'])}")
        if form == "signed-data":
            result = self.verify(payload)
            form = form if result.message.signers else "certs-only"
            self.is_said(form, params)
            content = result.message.content
            inner = mime.parse(content) if _is_mime(result.message) and content else None
            return Read(form, inner, signed=result, sender=self.sender(result))
        self.is_said(form, params)
        if form == "compressed-data":
            data = compressed.decompress(payload)
            return Read(
                form, mime.parse(data.content) if _is_mime(data) else None, decompressed=data
            )
        opened = self.open(payload)
        try:
            inner = mime.parse(opened.content) if _is_mime(opened) else None
        except mime.MimeError:
            if opened.authenticated:
                raise
            raise uniform() from None
        return Read(form, inner, opened=opened)

    def is_said(self, form: str, params: dict) -> None:
        """§3.2.2: the smime-type is a hint, and says nothing where it is not one of `_FORMS`."""
        said = params.get("smime-type", "").lower()
        if said != form.lower() and said in map(str.lower, _FORMS):
            raise CmsError("syntax", f"smime-type {said}, and the CMS holds {form}")

    def multipart(self, entity: mime.Entity, params: dict) -> Read:
        protocol = params.get("protocol", "").lower()
        if protocol not in _SIGNATURE:
            raise CmsError("syntax", f"a multipart/signed of the protocol {value_shown(protocol)}")
        body = mime.parts(entity)
        if len(body) != 2:
            raise CmsError("syntax", "a multipart/signed has exactly two parts (RFC 1847 §2.1)")
        content, signature = body
        media, _ = signature.content_type
        if media not in _SIGNATURE:
            raise CmsError("syntax", f"the signature part is {media:.80}")
        result = self.verify(signature.decoded(), content=content.raw)
        _hold_micalg(params.get("micalg", ""), result.message.signers)
        return Read("multipart-signed", content, signed=result, sender=self.sender(result))

    def verify(self, payload: bytes, content: bytes | None = None) -> signed.SignedResult:
        return signed.verify(
            payload, self.providers, content=content, purpose=EMAIL_PROTECTION, **self.trust
        )

    def open(self, payload: bytes) -> enveloped.Opened:
        """With the first of the recipients whom the message is for."""
        refusal = CmsError("recipient", "an envelope read without a recipient")
        for recipient in self.recipients:
            try:
                return enveloped.open_message(payload, recipient, self.providers)
            except CmsError as exc:
                if exc.code != "recipient":
                    raise
                refusal = exc
        raise refusal

    def sender(self, result: signed.SignedResult) -> str | None:
        """RFC 8550 §3: whether an address of the From or Sender field is one in a signer's certificate."""
        certificates = [s.certificate for s in result.signers if s.certificate is not None]
        try:
            fields = [self.message.get(name) for name in ("From", "Sender")]
            said = [mime.mailboxes(f) for f in fields if f is not None]
        except mime.MimeError:
            return "unreadable"
        if fields[1] is not None and len(said[-1]) > 1:
            return "unreadable"  # RFC 6854 §2.1: the Sender is one address, a group of it has one mailbox at most
        if not said or not certificates:
            return None
        said = {address for field in said for address in field}
        if not all(address.isascii() for address in said):
            return "unreadable"  # an address beyond ASCII (RFC 6532) is none that this reader holds to a certificate
        known = set().union(*map(addresses, certificates))
        if not known:
            return "no-address"
        # RFC 8550 §3: without case, in ASCII. An SmtpUTF8Mailbox is no address in ASCII, and matches none (RFC 9598 §5).
        known = {address.lower() for address in known if address.isascii()}
        return "matches" if {address.lower() for address in said} & known else "differs"


def _is_mime(content) -> bool:
    """§3.1: the content that is a MIME entity is of the type id-data."""
    return content.content_type == signed.ID_DATA


def addresses(certificate) -> set[str]:
    """The mail addresses in a certificate (RFC 8550 §3): those of its subjectAltName, and of its subject's name. One beyond
    ASCII (an SmtpUTF8Mailbox, RFC 9598) is the address of no field that this reader takes, whose fields are in ASCII."""
    found = set(certificate.subject.attributes(EMAIL_ADDRESS))
    for name in certificate.subject_alt_names or ():
        if name.kind == "rfc822Name":
            found.add(name.value)
        elif name.kind == "otherName" and name.value[0] == SMTP_UTF8_MAILBOX:
            mailbox = x509.smtp_utf8_mailbox(name.value[1])
            if mailbox is not None:
                found.add(mailbox)
    return found


def _hold_micalg(value: str, signers) -> None:
    names = {name.strip() for name in value.lower().split(",")} - {""}
    if not names:
        raise CmsError("syntax", "a multipart/signed without its micalg (RFC 1847 §2.1)")
    used = {_MICALG[s.digest] for s in signers if s.digest in _MICALG}
    if names <= _NAMES_OF_DIGESTS and not used <= names:
        raise CmsError(
            "syntax",
            f"micalg {value_shown(value)} does not name the signer's digest ({sorted(used)})",
        )


def read(
    data: bytes,
    providers,
    *,
    recipient=None,
    anchors=None,
    when=None,
    certificates=(),
    crls=(),
    revocation: str = "available",
) -> Read:
    """An S/MIME message, one layer of it: its signature verified, its envelope opened for `recipient`, its content
    decompressed. What the last four say is as in `signed.verify`."""
    trust = {"anchors": anchors, "when": when, "certificates": certificates}
    trust |= {"crls": crls, "revocation": revocation}
    message = mime.parse(data)
    recipients = () if recipient is None else (recipient,)
    return _Reader(message, providers, recipients, trust).layer(message)


def layers(
    data: bytes,
    providers,
    *,
    recipients=(),
    anchors=None,
    when=None,
    certificates=(),
    crls=(),
    revocation: str = "available",
) -> list[Read]:
    """An S/MIME message and all that is nested in it (§3.7), the outermost layer first, up to `MAX_LAYERS`. Each envelope
    is opened with the first of the `recipients` whom it is for. The From and Sender are those of the message for each."""
    trust = {"anchors": anchors, "when": when, "certificates": certificates}
    trust |= {"crls": crls, "revocation": revocation}
    entity = mime.parse(data)
    reader = _Reader(entity, providers, tuple(recipients), trust)
    out = [reader.layer(entity)]
    while is_smime(out[-1].inner):
        if len(out) == MAX_LAYERS:
            raise mime.MimeError("bound", f"a message of more than {MAX_LAYERS} layers")
        out.append(reader.layer(out[-1].inner))
    return out


def is_smime(entity: mime.Entity | None) -> bool:
    """Whether the media type is one of an S/MIME message (§3.10)."""
    if entity is None:
        return False
    try:
        media, params = entity.content_type
    except mime.MimeError:
        return False
    protocol = params.get("protocol", "").lower()
    return media in _PKCS7 or (media == "multipart/signed" and protocol in _SIGNATURE)


# --- making ------------------------------------------------------------------------------------


def _pkcs7(form: str, der: bytes) -> bytes:
    name = f"smime.{_FORMS[form]}"
    fields = [
        ("MIME-Version", "1.0"),
        ("Content-Type", f'application/pkcs7-mime; smime-type={form}; name="{name}"'),
        ("Content-Transfer-Encoding", "base64"),
        ("Content-Disposition", f'attachment; filename="{name}"'),
    ]
    return mime.entity(fields, mime.encode_base64(der))


def sign(
    content: bytes,
    certificate,
    private_key,
    name: str,
    provider,
    *,
    opaque: bool = False,
    signing_time=None,
    random=os.urandom,
) -> bytes:
    """`content` (a MIME entity's octets) signed: multipart/signed, or the opaque form. A message has its signing time
    where it is given, as it should (§2.5)."""
    entity = mime.parse(content)
    der = signed.sign(
        entity.raw,
        certificate,
        private_key,
        name,
        provider,
        detached=not opaque,
        signing_time=signing_time,
    )
    if opaque:
        return _pkcs7("signed-data", der)
    digest = "sha512" if name == "ed25519" or name.startswith("ml-dsa") else name.rsplit("-", 1)[-1]
    boundary = "----=_bcir_" + random(12).hex()
    signature = mime.entity(
        [
            ("Content-Type", 'application/pkcs7-signature; name="smime.p7s"'),
            ("Content-Transfer-Encoding", "base64"),
            ("Content-Disposition", 'attachment; filename="smime.p7s"'),
        ],
        mime.encode_base64(der),
    )
    delimiter = b"--" + boundary.encode()
    body = b"\r\n".join(
        (
            b"This is a cryptographically signed message in MIME format.\r\n",
            delimiter,
            entity.raw,
            delimiter,
            signature,
            delimiter + b"--\r\n",
        )
    )
    fields = [
        ("MIME-Version", "1.0"),
        (
            "Content-Type",
            f'multipart/signed; protocol="application/pkcs7-signature"; '
            f'micalg={_MICALG[digest]}; boundary="{boundary}"',
        ),
    ]
    width = mime.WIDTHS[max(entity.width, 0 if entity.raw.isascii() else 1)]
    if width != "7bit":  # a multipart says what is in its parts (RFC 2045 §6.4)
        fields.append(("Content-Transfer-Encoding", width))
    return mime.entity(fields, body)


def encrypt(
    content: bytes,
    recipients,
    provider,
    *,
    cipher: str = "aes-256-gcm",
    digest: str = "sha256",
    originator=None,
    random=os.urandom,
) -> bytes:
    """`content` (a MIME entity's octets) in an envelope: enveloped-data in AES-CBC, else authEnveloped-data. Without a word
    of what the recipients can read, a message is in AES-256-GCM (§2.7.1.2)."""
    entity = mime.canonical(content)
    der = enveloped.make(
        entity,
        recipients,
        provider,
        cipher=cipher,
        digest=digest,
        originator=originator,
        random=random,
    )
    plain = ALGORITHMS[cipher].kind == "cipher"
    return _pkcs7("enveloped-data" if plain else "authEnveloped-data", der)


def compress(content: bytes) -> bytes:
    """`content` (a MIME entity's octets) compressed (§3.6)."""
    return _pkcs7("compressed-data", compressed.compress(mime.canonical(content)))


def certificates_only(certificates, crls=()) -> bytes:
    """A message of certificates and CRLs (§3.8)."""
    return _pkcs7("certs-only", signed.certificates_only(certificates, crls))
