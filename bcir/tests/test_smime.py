"""IF-22: S/MIME 4.0 (RFC 8551) and the MIME it rests on.

Each test states the property it holds. MIME and signed S/MIME run dependency-free (the
oracle's Ed25519, certificates from `test_pkix.make`); envelopes need pyca/cryptography (absent,
those tests return early). RFC 9216's identities, RFC 4134's messages, RFC 2045's grammar and
OpenSSL run in `tools/smime/interop.py` (the CI job `smime-interop`).
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.util
import os
import re

from bcir.cms import compressed, modules, signed
from bcir.cms.signed import CmsError
from bcir.crypto.intree import InTreePython
from bcir.pkix import x509
from bcir.smime import mime, smime
from bcir.tests.test_cms import _changed
from bcir.tests.test_pkix import NOW, _crl, _ext, _oid, _san, chain, make

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_PYCA = importlib.util.find_spec("cryptography") is not None
PROVIDERS = [InTreePython()]
CONTENT = b"Content-Type: text/plain; charset=us-ascii\r\n\r\nHello from the test.\r\n"


def _code(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except (mime.MimeError, CmsError) as exc:
        return exc.code
    return "ok"


def test_header_fields_unfold_and_refuse_what_rfc_5322_forbids():
    e = mime.parse(b"Subject: one\r\n two\r\nX-A:  b \r\n\r\nbody")
    assert e.get("subject") == "one two" and e.get("X-A") == "b" and e.body == b"body"
    lf = mime.parse(b"Subject: s\n\nline one\nline two\n")
    assert lf.body == b"line one\r\nline two\r\n" and lf.raw.count(b"\r\n") == 4  # canonical CRLF
    assert _code(mime.parse, b"Bad Name: x\r\n\r\n") == "syntax"
    assert _code(mime.parse, b" folded first\r\n\r\n") == "syntax"
    assert _code(mime.parse, "Subject: caf\u00e9\r\n\r\n".encode()) == "syntax"
    assert _code(mime.parse, b"Subject: " + b"x" * 1000 + b"\r\n\r\n") == "bound"
    assert _code(mime.parse, b"Subject: no end of header") == "syntax"
    two = mime.parse(b"Content-Type: text/plain\r\nContent-Type: text/html\r\n\r\n")
    assert _code(lambda: two.content_type) == "syntax"


def test_a_field_is_written_on_its_own_lines_and_no_other_field_with_it():
    for name in ("X: y\r\nZ", "X Y", "X:", "", "caf\u00e9", b"X", None, 5):
        assert _code(mime.header, name, "v") == "syntax", name
    for value in (
        "a\r\nBcc: b",
        "a\n",
        "\r",
        "\0",
        "caf\u00e9",
        "x" * 80 + "\r\nBcc: b",
        b"v",
        None,
        5,
    ):
        assert _code(mime.header, "X", value) == "syntax", value
    assert _code(mime.header, "X", "a" * 995) == "ok" and mime.header("X-A", "") == b"X-A: \r\n"
    assert _code(mime.header, "X", "a" * 996) == "bound"  # RFC 5322 §2.1.1: a line of 998
    assert _code(mime.header, "X", "; ".join(["a" * 60] * 40)) == "ok"  # which are folded
    assert _code(mime.entity, [("X", "a\r\n\r\nb")], b"") == "syntax"


def test_content_type_parameters_are_tokens_or_quoted_strings():
    media, params = mime.parse_content_type(
        'Multipart/Signed; Protocol="application/pkcs7-signature"; micalg=sha-256; '
        'boundary="a \\"b\\" c"'
    )
    assert media == "multipart/signed" and params == {
        "protocol": "application/pkcs7-signature",
        "micalg": "sha-256",
        "boundary": 'a "b" c',
    }
    for bad in (
        "text",
        "text/plain; a=b/c",
        "text/plain; a",
        'text/plain; a="open',
        "text/plain; a=1; A=2",
    ):
        assert _code(mime.parse_content_type, bad) == "syntax", bad
    # RFC 2231: a value in sections is one value (§3), and one in percent escapes names its character set (§4)
    for value, told in (
        ('multipart/signed; boundary*0="ab"; boundary*1=cd; micalg=sha-256', {"micalg": "sha-256", "boundary": "abcd"}),
        ("application/x; name*=utf-8''%E2%82%AC%20rates", {"name": "\u20ac rates"}),
        ("application/x; name*0*=iso-8859-1'en'%E9t; name*1=e.txt; name*2*=%21", {"name": "\u00e9te.txt!"}),
        ("application/x; name*=''plain", {"name": "plain"}),
        ("application/x; NAME*1=b; name*0=a", {"name": "ab"}),
    ):  # fmt: skip
        assert mime.parse_content_type(value)[1] == told, value
    for value, told in (
        ("application/x; name*1=a", "syntax"),
        ("application/x; name*0=a; name*2=b", "syntax"),
        ("application/x; name=a; name*0=b", "syntax"),
        ("application/x; name*0=a; name*=''b", "syntax"),
        ("application/x; name*=utf-8'%E2", "syntax"),
        ("application/x; name*=utf-8''%zz", "syntax"),
        ("application/x; name*=utf-8''%FF", "syntax"),
        ("application/x; name*=''%E9", "syntax"),
        ("application/x; name*x=a", "syntax"),
        ("application/x; name*01=a", "syntax"),
        ("application/x; *0=a", "syntax"),
        ("application/x; name*=koi8-r''%E9", "unsupported"),
        ("application/x; name*123456=a", "bound"),
    ):
        assert _code(mime.parse_content_type, value) == told, value


def test_a_multipart_splits_at_its_delimiters_and_the_crlf_before_one_is_its_own():
    body = (
        b"preamble\r\n--b1\r\nContent-Type: text/plain\r\n\r\nfirst\r\n--b1\r\n\r\nsecond\r\n\r\n--b1--\r\n"
        b"epilogue\r\n"
    )
    e = mime.parse(b'Content-Type: multipart/mixed; boundary="b1"\r\n\r\n' + body)
    first, second = mime.parts(e)
    assert first.body == b"first" and second.body == b"second\r\n"
    assert first.raw == b"Content-Type: text/plain\r\n\r\nfirst"
    unclosed = mime.parse(
        b'Content-Type: multipart/mixed; boundary="b1"\r\n\r\n--b1\r\n\r\nx\r\n--b1\r\n\r\ny'
    )
    try:
        mime.parts(unclosed)
    except mime.MimeError as exc:
        assert "close delimiter" in exc.detail, exc.detail
    else:
        raise AssertionError("a multipart without its close delimiter was read")
    b71 = b"b" * 71
    long = mime.parse(
        b"Content-Type: multipart/mixed; boundary="
        + b71
        + b"\r\n\r\n--"
        + b71
        + b"\r\n\r\nx\r\n--"
        + b71
        + b"--\r\n"
    )
    assert _code(mime.parts, long) == "syntax"
    # a line that begins with a delimiter is one (RFC 2046 §5.1.1), and has nothing but blanks behind it
    head = b"Content-Type: multipart/mixed; boundary=b\r\n"
    for line, told in (
        (b"--b", "ok"),
        (b"--b \t", "ok"),
        (b"--b1", "syntax"),
        (b"--b -", "syntax"),
    ):
        body = head + b"\r\n" + line + b"\r\n\r\nx\r\n--b--\r\n"
        assert _code(lambda data: mime.parts(mime.parse(data)), body) == told, line
    # a multipart in base64 is none that can be divided (RFC 2045 §6.4), and stays the lines that it is
    inner = b"--b\nContent-Transfer-Encoding: binary\n\none\ntwo\n--b--\n"
    entity = mime.parse(head + b"Content-Transfer-Encoding: base64\r\n\r\n" + inner)
    assert entity.body == inner.replace(b"\n", b"\r\n") and _code(mime.parts, entity) == "syntax"


def test_transfer_encodings_are_held_to_their_alphabets():
    assert mime.decode_base64(b"aGVs\r\nbG8=\r\n") == b"hello"
    for bad in (b"aGVsbG8", b"aGV*bG8=", b"aGVsbG8==="):
        assert _code(mime.decode_base64, bad) == "syntax", bad
    assert mime.decode_qp(b"caf=C3=A9 soft=\r\nbreak\r\nnext") == b"caf\xc3\xa9 softbreak\r\nnext"
    assert _code(mime.decode_qp, b"bad=c3") == "syntax"  # RFC 2045 §6.7: upper-case hex
    encoded = mime.encode_base64(bytes(range(256)))
    assert all(len(line) <= 76 for line in encoded.split(b"\r\n")) and mime.decode_base64(
        encoded
    ) == bytes(range(256))


def _alice():
    cert = x509.read_certificate(make("alice", "alice", "alice", "alice", ku="110000000"))
    return cert, hashlib.sha256(b"alice").digest()


def test_signed_messages_verify_in_both_forms_and_refuse_every_change():
    cert, sk = _alice()
    for opaque in (False, True):
        message = smime.sign(CONTENT, cert, sk, "ed25519", InTreePython(), opaque=opaque)
        read = smime.read(message, PROVIDERS)
        assert read.verified and read.form == ("signed-data" if opaque else "multipart-signed")
        assert read.inner.raw == CONTENT and read.signed.signers[0].ok
        # lines that end in LF alone are signed as they will be sent (RFC 8551 §3.1.1)
        content, when = CONTENT.replace(b"\r\n", b"\n"), NOW
        read = smime.read(
            smime.sign(
                content, cert, sk, "ed25519", InTreePython(), opaque=opaque, signing_time=when
            ),
            PROVIDERS,
        )
        assert read.verified and read.inner.raw == CONTENT
        assert read.signed.message.signers[0].signing_time == when
        assert read.signed.message.content == (CONTENT if opaque else None)
    detached = smime.sign(CONTENT, cert, sk, "ed25519", InTreePython())
    changed = detached.replace(b"Hello from the test", b"Hello from Mallory!", 1)
    assert not smime.read(changed, PROVIDERS).verified
    assert (
        _code(
            smime.read, re.sub(rb"micalg=sha-512", b"micalg=sha-256", detached, count=1), PROVIDERS
        )
        == "syntax"
    )
    assert (
        _code(
            smime.read,
            detached.replace(b'protocol="application/pkcs7-signature"', b'protocol="x/y"', 1),
            PROVIDERS,
        )
        == "syntax"
    )
    assert _code(smime.read, b"Content-Type: text/plain\r\n\r\nplain", PROVIDERS) == "syntax"
    # a message saved with bare LF line ends verifies as it was signed (RFC 8551 §3.1.1)
    assert smime.read(detached.replace(b"\r\n", b"\n"), PROVIDERS).verified


def test_envelopes_name_their_kind_and_open_for_their_recipient():
    if not _PYCA:
        return
    from cryptography.hazmat.primitives.asymmetric import rsa

    from bcir.cms import enveloped
    from bcir.crypto.provider import RsaPrivateKey
    from bcir.hosted.crypto.openssl import OpenSSL
    from bcir.tests.test_cms import _rsa_cert

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    n = key.private_numbers()
    bob = enveloped.KeyTransport(
        x509.read_certificate(_rsa_cert(key)),
        RsaPrivateKey(n.public_numbers.n, n.public_numbers.e, n.d, n.p, n.q),
    )
    for cipher, kind in (("aes-256-cbc", "enveloped-data"), ("aes-128-gcm", "authEnveloped-data")):
        message = smime.encrypt(CONTENT.replace(b"\r\n", b"\n"), [bob], OpenSSL(), cipher=cipher)
        read = smime.read(message, [OpenSSL()], recipient=bob)
        assert read.form == kind and read.inner.raw == read.opened.content == CONTENT
        unnamed = message.replace(f"smime-type={kind}; ".encode(), b"", 1)
        assert (
            smime.read(unnamed, [OpenSSL()], recipient=bob).form == kind
        )  # optional: the CMS decides
        other = "authEnveloped-data" if kind == "enveloped-data" else "enveloped-data"
        lying = message.replace(f"smime-type={kind}".encode(), f"smime-type={other}".encode(), 1)
        assert _code(smime.read, lying, [OpenSSL()], recipient=bob) == "syntax"
        assert _code(smime.read, message, [OpenSSL()]) == "recipient"


def test_a_body_in_binary_has_no_lines_and_stays_as_it_is():
    """RFC 8551 §3.1.1, §3.1.2: what is signed ends its lines in CRLF, but for an entity whose transfer encoding is binary,
    in which no octet is a line's end. Each part of a multipart, and a message in a message, goes by its own header."""
    raw = b"\0a\nb\rc\r\nd\n\r\xff\n"
    head = b"Content-Type: image/x\r\nContent-Transfer-Encoding: "
    binary, lines = head + b"Binary\r\n\r\n" + raw, b"\0a\r\nb\r\nc\r\nd\r\n\r\n\xff\r\n"
    entity = mime.parse(binary)
    assert (entity.body, entity.raw, entity.encoding, entity.width) == (raw, binary, "binary", 2)
    for encoding, width in ((b"8bit", 1), (b"7bit", 0), (b"quoted-printable", 0)):
        entity = mime.parse(head + encoding + b"\r\n\r\n" + raw)
        assert (entity.body, entity.width) == (lines, width), encoding
    assert mime.parse(b"\r\n" + raw).body == lines  # no header at all: text, in 7bit
    assert mime.parse(head[:-1].replace(b"\r\n", b"\n") + b"binary\n\n" + raw).raw == (
        head[:-1] + b"binary\r\n\r\n" + raw
    )

    def multipart(*parts: bytes, end=b"\n") -> bytes:
        between = end + b"--b" + end
        return (
            b"Content-Type: multipart/mixed; boundary=b"
            + end * 2
            + (b"--b" + end + between.join(parts) + end + b"--b--" + end)
        )

    text = b"Content-Type: text/plain\n\none\ntwo\n"
    entity = mime.parse(multipart(binary, text, binary))
    crlf = text.replace(b"\n", b"\r\n")
    assert entity.raw == multipart(binary, crlf, binary, end=b"\r\n") and entity.width == 2
    assert [p.raw for p in mime.parts(entity)] == [binary, crlf, binary]
    inner = b"Subject: s\n" + multipart(text, binary)
    entity = mime.parse(b"Content-Type: message/rfc822\n\n" + inner)
    assert entity.body == mime.parse(inner).raw and entity.body.endswith(raw + b"\r\n--b--\r\n")
    assert entity.width == 2 and mime.parse(entity.raw).raw == entity.raw
    # what a part calls binary is a part's alone: around it the multipart has lines
    odd = b"Content-Type: multipart/mixed; boundary=b\r\nContent-Transfer-Encoding: binary\r\n\r\n"
    entity = mime.parse(odd + b"before\n--b\n\none\ntwo\n--b--\nafter\n")
    assert entity.body == b"before\r\n--b\r\n\r\none\r\ntwo\r\n--b--\r\nafter\r\n"


def test_an_entity_is_nested_and_divided_within_bounds():
    def nested(depth: int, kind: str = "multipart") -> bytes:
        out = b"\r\nend\r\n"
        for i in range(depth):
            if kind == "message":
                out = b"Content-Type: message/rfc822\r\n\r\n" + out
            else:
                b = f"b{i}".encode()
                head = b"Content-Type: multipart/mixed; boundary=" + b + b"\r\n\r\n--" + b
                out = head + b"\r\n" + out + b"\r\n--" + b + b"--\r\n"
        return out

    for kind in ("multipart", "message"):
        assert mime.parse(nested(mime.MAX_DEPTH, kind)).raw == nested(mime.MAX_DEPTH, kind)
        assert _code(mime.parse, nested(mime.MAX_DEPTH + 1, kind)) == "bound", kind
    head, part = b"Content-Type: multipart/mixed; boundary=b\r\n\r\n", b"--b\r\n\r\n\r\n"
    most = mime.MAX_PARTS
    assert len(mime.parts(mime.parse(head + part * most + b"--b--"))) == most
    assert _code(mime.parse, head + part * (most + 1) + b"--b--") == "bound"
    whole, mime.MAX_MESSAGE = mime.MAX_MESSAGE, 100
    try:
        assert _code(mime.parse, b"\r\n" + b"x" * 98) == "ok"
        assert _code(mime.parse, b"\r\n" + b"x" * 99) == "bound"
    finally:
        mime.MAX_MESSAGE = whole
    # RFC 2045 §6.4: a multipart is in 7bit, 8bit or binary, never in an encoding of its own
    for encoding, told in ((b"8bit", "ok"), (b"base64", "syntax"), (b"quoted-printable", "syntax")):
        entity = mime.parse(
            b"Content-Transfer-Encoding: " + encoding + b"\r\n" + head + part + b"--b--"
        )
        assert _code(mime.parts, entity) == told, encoding


def test_the_addresses_of_a_field_are_read_by_their_grammar():
    """RFC 5322 §3.4 with the forms of §4.4 that a reader still takes: an address is not in a name nor in a comment. A
    group's mailboxes are among them (RFC 6854 §2 has groups in From and Sender), and a group may have none."""
    for value, told in (
        ("a@b.c", ["a@b.c"]),
        ("John Q. Public <john.q@x.org>", ["john.q@x.org"]),
        ('"Doe, John" <jd@x.org>, b@y', ["jd@x.org", "b@y"]),
        ('"evil@x.org" <good@x.org>', ["good@x.org"]),
        ('"evil@x.org" (evil@y.org) <good@x.org> (evil@z.org)', ["good@x.org"]),
        ("(a (nested \\) comment)) a@b.c", ["a@b.c"]),
        ('"with space"@x', ['"with space"@x']),
        ('"plain"@x', ["plain@x"]),
        ('"quo\\"te\\\\"@x', ['"quo\\"te\\\\"@x']),
        ('"a"."b"@x', ["a.b@x"]),
        ('"a..b"@x', ['"a..b"@x']),
        ("a . b @ c . d", ["a.b@c.d"]),
        ("a@[192.0.2.1]", ["a@[192.0.2.1]"]),
        (", a@b, ,c@d ,", ["a@b", "c@d"]),
        ("<a@b>", ["a@b"]),
        ("friends: a@b, c@d;", ["a@b", "c@d"]),
        ("Undisclosed recipients:;", []),
        ('"A. Team" (the first) : Ann <a@b> ;, x@y', ["a@b", "x@y"]),
        ("g: a@b; , h.i: ,c@d,;", ["a@b", "c@d"]),
        ("g:;,h:;", []),
    ):
        assert mime.mailboxes(value) == told, value
    for value in (
        *(
            "",
            " ",
            ",",
            "a",
            "a@",
            "@b",
            "a@b@c",
            "a b@c",
            "a@b c",
            ".a@b",
            "a.@b",
            "a..b@c",
            "a@b.",
        ),
        *(
            "<a@b",
            "<a@b c",
            "a@b>",
            "<<a@b>>",
            "a@b <c@d>",
            "<a@b> c",
            "<>",
            '"a@b',
            "(a@b",
            "a@(b",
            "a@b (c",
            'a@"b"',
            "a@[b",
            "a@[[b]",
        ),
        *("<@route,@r:a@b>", "a@b\0", "a\\@b", "a@[b].c"),
        *(
            "g: a@b",
            "g:",
            "a@b;",
            ": a@b;",
            "g: h: a@b;;",
            "g: h: a@b;",
            "g: a@b; c@d",
            "<a@b>: c@d;",
        ),
        *("g: a@b;;", "a@b: c@d;", "g: a@b; <c@d>", ";"),
    ):
        assert _code(mime.mailboxes, value) == "syntax", value
    most = mime.MAX_ADDRESSES
    assert len(mime.mailboxes("a@b," * (most // 4))) == most // 4
    assert _code(mime.mailboxes, "a@b," * (most // 4) + "c") == "bound"


def _with(name: str, *, email=(), extensions=()):
    """A signer of the subject `name` whose certificate has these extensions and addresses in its subject."""
    extra = tuple((x509.EMAIL_ADDRESS, address) for address in email)
    der = make(name, name, name, name, ku="110000000", extensions=extensions, subject_extra=extra)
    return x509.read_certificate(der), hashlib.sha256(name.encode()).digest()


def test_the_sender_of_a_message_is_one_whom_the_certificate_names():
    """RFC 8550 §3: an address of the From or Sender field is one of the signer's certificate, where that has any, in its
    subjectAltName or its subject's name; neither side of it goes by case."""
    utf8 = "j\u00f6rg@example.com".encode()
    international = {
        "type-id": _oid(smime.SMTP_UTF8_MAILBOX),
        "value": bytes((12, len(utf8))) + utf8,
    }
    san = lambda *names: {"extensions": [_san(*names)]}  # noqa: E731
    alice, bob = ("rfc822Name", "alice@example.com"), ("rfc822Name", "bob@example.com")
    nobody, by_san = _with("nobody"), _with("san", **san(alice))
    both = _with("both", **san(bob, ("dNSName", "example.com"), alice))
    by_name = _with("name", email=["alice@example.com"])
    beyond = _with("beyond", **san(("otherName", international)))
    host = _with("host", **san(("dNSName", "example.com")))
    upper = _with("upper", **san(("rfc822Name", "Alice@EXAMPLE.com")))
    # a name of another type that looks like an address, of either form, is none
    other = "\u00e5lice@example.com".encode()
    account = {"type-id": _oid("1.3.6.1.4.1.311.20.2.3"), "value": bytes((12, len(other))) + other}
    account = _with("account", **san(("otherName", account)))
    assert smime.addresses(both[0]) == {"alice@example.com", "bob@example.com"}
    assert smime.addresses(beyond[0]) == {utf8.decode()} and smime.addresses(host[0]) == set()

    def told(signer, *fields: str, content=CONTENT) -> str | None:
        der = smime.sign(content, *signer, "ed25519", InTreePython())
        message = "".join(f + "\r\n" for f in fields).encode("latin-1") + der
        read = smime.read(message, PROVIDERS)
        assert read.signed.verified
        assert read.verified is (read.sender not in ("differs", "unreadable"))
        return read.sender

    ours = "From: Alice <ALICE@Example.com>"
    for signer in (by_san, both, by_name, upper):
        assert told(signer, ours) == "matches"
        assert told(signer, "From: alice@example.com, mallory@example.com") == "matches"
        assert (
            told(signer, "From: Mallory <m@example.com>", "Sender: alice@example.com") == "matches"
        )
        assert told(signer, "Sender: alice@example.com") == "matches"
        assert told(signer, "From: Mallory <m@example.com>") == "differs"
        assert told(signer, 'From: "alice@example.com" <m@example.com>') == "differs"
        assert told(signer, "From: m@example.com (alice@example.com)") == "differs"
        assert told(signer, "From: alice@example.com.example.org") == "differs"
        assert told(signer) is None  # no field that says who has sent it
        assert told(signer, "To: bob@example.com") is None
    for signer in (nobody, host, account):
        assert told(signer, ours) == "no-address"
    assert told(beyond, ours) == "differs"
    # an address beyond ASCII is itself alone: no case is folded that ASCII does not have (RFC 9598 §5), so a certificate
    # with the Kelvin sign for a name is not the one of k@example.com
    sign = "\u212a@example.com".encode()
    kelvin = {"type-id": _oid(smime.SMTP_UTF8_MAILBOX), "value": bytes((12, len(sign))) + sign}
    kelvin = _with("kelvin", **san(("otherName", kelvin)))
    assert smime.addresses(kelvin[0]) == {"\u212a@example.com"}
    assert told(kelvin, "From: k@example.com") == "differs"
    assert told(kelvin, "From: K@example.com") == "differs"
    # the mailboxes of a group are the field's (RFC 6854 §2.1); a Sender is one address
    assert told(by_san, "From: Team: m@example.com, Alice <alice@example.com>;") == "matches"
    assert told(by_san, "From: Team: m@example.com;") == "differs"
    assert told(by_san, "From: Undisclosed:;") == "differs"
    assert told(by_san, "From: m@example.com", "Sender: Desk: alice@example.com;") == "matches"
    assert (
        told(by_san, "From: m@example.com", "Sender: Desk: alice@example.com, m@example.com;")
        == "unreadable"
    )
    assert (
        told(by_san, "From: m@example.com", "Sender: alice@example.com, m@example.com")
        == "unreadable"
    )
    assert told(nobody, "From: Undisclosed:;") == "no-address"
    # a field that cannot be read, or stands twice, says nobody
    assert told(by_san, "From: alice@example.com <") == "unreadable"
    assert told(by_san, "From: alice@example.com", "From: m@example.com") == "unreadable"
    assert told(by_san, "From: alice@example.com", "Sender: nobody") == "unreadable"
    # the message says who has sent it, not what is in it
    inner = b"From: alice@example.com\r\n" + CONTENT
    assert told(by_san, "From: m@example.com", content=inner) == "differs"
    # of a signer whose certificate nobody has, nothing is known
    message = smime.sign(CONTENT, *by_san, "ed25519", InTreePython(), opaque=True)
    der = mime.parse(message).decoded()
    cms = signed.encode(modules.CMS, "ContentInfo", _without_certificates(der))
    lone = ours.encode() + b"\r\n" + smime._pkcs7("signed-data", cms)
    read = smime.read(lone, PROVIDERS)
    assert not read.verified and read.sender is None
    read = smime.read(lone, PROVIDERS, certificates=[by_san[0]])
    assert read.verified and read.sender == "matches"


def _without_certificates(der: bytes) -> dict:
    info = signed.decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=False)[1]
    data = signed.decode(modules.CMS, "SignedData", info["content"], "SignedData", strict=False)[1]
    data.pop("certificates")
    return {**info, "content": signed.encode(modules.CMS, "SignedData", data)}


def test_a_signer_of_mail_has_a_certificate_for_mail():
    """RFC 8550 §4.4.4: where a certificate says what its key is for, emailProtection is among it."""
    kinds = {"mail": [smime.EMAIL_PROTECTION], "any": ["2.5.29.37.0"], "tls": ["1.3.6.1.5.5.7.3.1"]}
    for name, kind in kinds.items():
        extension = _ext("2.5.29.37", False, "ExtKeyUsageSyntax", [_oid(k) for k in kind])
        signer = _with(name, extensions=[extension])
        for opaque in (False, True):
            message = smime.sign(CONTENT, *signer, "ed25519", InTreePython(), opaque=opaque)
            read = smime.read(message, PROVIDERS)
            told = "usage" if name == "tls" else "ok"
            assert read.signed.signers[0].code == told and read.verified is (told == "ok"), name


def test_micalg_names_the_digests_of_the_signers():
    """RFC 8551 §3.5.3.2: a name that is not known here is passed over; a known one that is another digest's is wrong."""
    message = smime.sign(CONTENT, *_alice(), "ed25519", InTreePython())

    def told(value: str | None, message: bytes = message) -> str:
        said = b"" if value is None else b"micalg=" + value.encode() + b";"
        assert message.count(b"micalg=sha-512;") == 1
        return _code(smime.read, message.replace(b"micalg=sha-512;", said), PROVIDERS)

    for value, verdict in (
        ("sha-512", "ok"),
        ("SHA-512", "ok"),
        ('"sha-256,sha-512"', "ok"),
        ('"sha-512, sha-1"', "ok"),
        ("sha-512-256", "ok"),  # of a later registration, perhaps
        ('"sha-256,unknown"', "ok"),
        ("sha-256", "syntax"),
        ("md5", "syntax"),
        ('"sha-256,sha-384"', "syntax"),
        ('""', "syntax"),
        ('","', "syntax"),
        (None, "syntax"),
    ):
        assert told(value) == verdict, value

    def signed_by(change) -> bytes:
        der = mime.parts(mime.parse(message))[1].decoded()
        assert message.count(mime.encode_base64(der)) == 1
        return message.replace(mime.encode_base64(der), mime.encode_base64(_changed(der, change)))

    def another(data):
        sha256 = {"algorithm": signed.oid_of(signed.DIGEST_OIDS["sha256"])}
        data["signerInfos"] = [*data["signerInfos"], {**data["signerInfos"][0]}]
        data["signerInfos"][1]["digestAlgorithm"] = sha256
        data["digestAlgorithms"] = [*data["digestAlgorithms"], sha256]

    two = signed_by(another)
    for value, verdict in (
        ('"sha-256,sha-512"', "ok"),
        ("sha-512", "syntax"),
        ("sha-256", "syntax"),
    ):
        assert told(value, two) == verdict, value
    none = signed_by(lambda data: data.update(signerInfos=[]))
    assert told("sha-512", none) == "ok" and not smime.read(none, PROVIDERS).verified
    assert told(None, none) == told('""', none) == "syntax"  # it is always there


def test_a_multipart_signed_is_two_parts_and_the_second_is_the_signature():
    """RFC 1847 §2.1, RFC 8551 §3.5.3.3."""
    message = smime.sign(CONTENT, *_alice(), "ed25519", InTreePython())
    boundary = re.search(rb'boundary="([^"]+)"', message).group(1)
    part = b"--" + boundary + b"\r\n\r\nmore\r\n"
    last = b"--" + boundary + b"--"
    assert _code(smime.read, message.replace(last, part + last), PROVIDERS) == "syntax"
    first = message.index(b"\r\n--" + boundary + b"\r\n")
    second = message.index(b"\r\n--" + boundary + b"\r\n", first + 2)
    assert _code(smime.read, message[:first] + message[second:], PROVIDERS) == "syntax"
    signature = b"Content-Type: application/pkcs7-signature;"
    assert message.count(signature) == 1
    for media, told in (
        (b"application/x-pkcs7-signature", "ok"),
        (b"APPLICATION/PKCS7-Signature", "ok"),
        (b"application/octet-stream", "syntax"),
        (b"application/pkcs7-mime", "syntax"),
    ):
        changed = message.replace(signature, b"Content-Type: " + media + b";")
        assert _code(smime.read, changed, PROVIDERS) == told, media
    old = message.replace(b'"application/pkcs7-signature"', b'"application/x-pkcs7-signature"')
    assert smime.read(old, PROVIDERS).verified  # as agents before S/MIME 3 name it


def test_the_smime_type_is_a_hint_that_must_not_be_wrong():
    """RFC 8551 §3.2.2: it may be missing, or one of a later registration; the CMS says what the message is."""
    cert, sk = _alice()
    made = {
        "signed-data": smime.sign(CONTENT, cert, sk, "ed25519", InTreePython(), opaque=True),
        "certs-only": smime.certificates_only([cert]),
        "compressed-data": smime.compress(CONTENT),
    }
    for form, message in made.items():
        hint = b" smime-type=" + form.encode() + b";"
        assert message.count(hint) == 1 and smime.read(message, PROVIDERS).form == form
        for said in (*smime._FORMS, form.upper(), "signed-receipt", '""', None):
            new = b"" if said is None else b" smime-type=" + said.encode() + b";"
            told = "syntax" if said in smime._FORMS and said != form else "ok"
            assert _code(smime.read, message.replace(hint, new), PROVIDERS) == told, (form, said)
        old = message.replace(b"application/pkcs7-mime", b"Application/X-PKCS7-Mime")
        assert smime.read(old, PROVIDERS).form == form
        # §3.2.1: nothing depends on the suffix of a file name
        plain = message.replace(b"application/pkcs7-mime", b"application/octet-stream")
        assert _code(smime.read, plain, PROVIDERS) == "syntax"
    digested = signed.oid_of("1.2.840.113549.1.7.5")
    info = {"contentType": digested, "content": bytes.fromhex("3000")}
    other = signed.encode(modules.CMS, "ContentInfo", info)
    assert _code(smime.read, smime._pkcs7("signed-data", other), PROVIDERS) == "unsupported"


def test_certificates_alone_and_compressed_content_go_both_ways():
    """RFC 8551 §3.8, §3.6."""
    cert, _ = _alice()
    crl = _crl("alice", "alice", revoked=[3])
    message = smime.certificates_only([cert], crls=[crl])
    read = smime.read(message, PROVIDERS)
    assert (read.form, read.inner, read.sender, read.verified) == ("certs-only", None, None, False)
    assert [c.der for c in read.signed.message.certificates] == [cert.der]
    assert read.signed.message.crls == [crl.der] and b"smime.p7c" in message
    read = smime.read(smime.compress(CONTENT.replace(b"\r\n", b"\n")), PROVIDERS)
    assert read.form == "compressed-data" and read.inner.raw == CONTENT and not read.verified
    assert b"smime.p7z" in smime.compress(CONTENT)
    assert _code(smime.compress, b"no entity") == "syntax"
    # content of another type is no MIME entity, and is there as it is
    der = compressed.compress(b"\0\1", "1.2.3")
    read = smime.read(smime._pkcs7("compressed-data", der), PROVIDERS)
    assert read.inner is None and read.decompressed.content == b"\0\1"
    der = signed.sign(b"\0\1", *_alice(), "ed25519", InTreePython(), content_type="1.2.3")
    read = smime.read(smime._pkcs7("signed-data", der), PROVIDERS)
    assert read.inner is None and read.verified and read.signed.message.content == b"\0\1"


def test_a_signed_message_says_what_its_parts_need_of_a_transport():
    """RFC 2045 §6.4: a multipart around a part in 8bit or binary is itself said to be so, or a gateway changes it."""
    head = b"Content-Type: text/plain; charset=utf-8\r\nContent-Transfer-Encoding: "
    for encoding, body in (
        ("7bit", b"plain\r\n"),
        ("8bit", "caf\u00e9\r\n".encode()),
        ("binary", b"\0\n\xff\r"),
    ):
        content = head + encoding.encode() + b"\r\n\r\n" + body
        message = smime.sign(content, *_alice(), "ed25519", InTreePython())
        said = mime.parse(message).get("Content-Transfer-Encoding")
        assert said == (None if encoding == "7bit" else encoding)
        read = smime.read(message, PROVIDERS)
        assert read.verified and read.inner.raw == content and read.inner.decoded() == body
    # text that does not say that it is beyond ASCII is in 8bit all the same
    message = smime.sign("\r\ncaf\u00e9\r\n".encode(), *_alice(), "ed25519", InTreePython())
    assert mime.parse(message).get("Content-Transfer-Encoding") == "8bit"
    assert smime.read(message, PROVIDERS).verified


def test_what_the_caller_trusts_reaches_every_signature():
    """The anchors, the time, the certificates and the lists given to either reader are those that a signature is held to."""
    root, ica, leaf = chain()
    sk = hashlib.sha256(b"leaf").digest()
    message = smime.sign(CONTENT, leaf, sk, "ed25519", InTreePython())
    revoked, clean = _crl("ica", "ica", revoked=[leaf.serial]), _crl("ica", "ica")
    whole = {"anchors": [root], "when": NOW, "certificates": [ica]}
    lists = {"crls": [clean, _crl("root", "root")], "revocation": "required"}

    def one(message, **kw):
        return smime.read(message, PROVIDERS, **kw)

    def innermost(message, **kw):
        return smime.layers(smime.compress(message), PROVIDERS, **kw)[-1]

    for reader in (one, innermost):
        for change, told in (
            ({}, "ok"),
            (lists, "ok"),
            ({"crls": [revoked]}, "path"),
            ({"crls": [revoked], "revocation": "none"}, "ok"),
            ({"revocation": "required"}, "path"),
            ({"anchors": [ica]}, "ok"),
            ({"anchors": []}, "path"),
            ({"certificates": []}, "path"),
            ({"when": NOW + datetime.timedelta(days=9000)}, "path"),
        ):
            read = reader(message, **{**whole, **change})
            assert read.signed.signers[0].code == told, (reader.__name__, change)
            assert read.verified is (told == "ok")


def test_the_layers_of_a_message_are_read_one_in_the_other():
    """RFC 8551 §3.7: signing, compressing and enveloping nest in any order; how deep is bounded."""
    signer = _alice()
    sign = lambda content, **kw: smime.sign(  # noqa: E731
        content, *signer, "ed25519", InTreePython(), **kw
    )
    message = sign(smime.compress(sign(CONTENT)), opaque=True)
    told = smime.layers(message, PROVIDERS)
    forms = ["signed-data", "compressed-data", "multipart-signed"]
    assert [r.form for r in told] == forms and told[-1].inner.raw == CONTENT
    assert [r.verified for r in told] == [True, False, True]
    assert len(smime.layers(sign(CONTENT), PROVIDERS)) == 1  # what is in it is no S/MIME message
    assert len(smime.layers(smime.certificates_only([signer[0]]), PROVIDERS)) == 1
    deep = CONTENT
    for _ in range(smime.MAX_LAYERS):
        deep = smime.compress(deep)
    assert len(smime.layers(deep, PROVIDERS)) == smime.MAX_LAYERS
    assert _code(smime.layers, smime.compress(deep), PROVIDERS) == "bound"
    broken = b"Content-Type: application/pkcs7-mime\r\n\r\nno CMS\r\n"
    assert _code(smime.layers, sign(broken), PROVIDERS) == "syntax"
    # a part that something else signs is no layer of S/MIME
    pgp = b'multipart/signed; protocol="application/pgp-signature"; micalg=pgp-sha256; boundary=b'
    pgp = b"Content-Type: " + pgp + b"\r\n\r\n--b\r\n\r\nx\r\n--b\r\n\r\ny\r\n--b--\r\n"
    assert len(smime.layers(sign(pgp), PROVIDERS)) == 1
    if not _PYCA:
        return
    from bcir.cms.enveloped import Kek
    from bcir.hosted.crypto.openssl import OpenSSL

    ours, other, third = (Kek(bytes((i,)), bytes((i,)) * 32) for i in range(3))
    # signed, enveloped for two, signed again: the From field is the message's for each signature
    seal = lambda content, *to, **kw: smime.encrypt(content, to, OpenSSL(), **kw)  # noqa: E731
    message = b"From: m@example.com\r\n" + sign(seal(sign(CONTENT), other, ours))
    every = [InTreePython(), OpenSSL()]
    for whom in ([ours], [third, ours], [other]):
        told = smime.layers(message, every, recipients=whom)
        assert [r.form for r in told] == [
            "multipart-signed",
            "authEnveloped-data",
            "multipart-signed",
        ]
        assert told[-1].inner.raw == CONTENT and [r.sender for r in told] == [
            "no-address",
            None,
            "no-address",
        ]
    assert _code(smime.layers, message, every, recipients=[third]) == "recipient"
    assert _code(smime.layers, message, every) == "recipient"
    wrong = Kek(ours.key_id, bytes(range(32)))
    assert _code(smime.layers, message, every, recipients=[wrong, other]) == "decrypt"


def test_garbage_out_of_an_envelope_that_nothing_authenticates_says_nothing():
    """AES-CBC with a changed block decrypts to garbage: that this is no MIME entity is told as any other failure to open,
    in its code and its words, or the reader is an oracle for the plaintext."""
    if not _PYCA:
        return
    from bcir.cms import enveloped
    from bcir.hosted.crypto.openssl import OpenSSL

    whom, provider = enveloped.Kek(b"k", bytes(32)), OpenSSL()

    def told(content: bytes, cipher: str, recipient=whom) -> tuple:
        der = enveloped.make(content, [whom], provider, cipher=cipher)
        form = "enveloped-data" if cipher.endswith("cbc") else "authEnveloped-data"
        try:
            smime.read(smime._pkcs7(form, der), [provider], recipient=recipient)
        except (CmsError, mime.MimeError) as exc:
            return type(exc), exc.code, str(exc)
        return ()

    wrong = told(CONTENT, "aes-256-cbc", enveloped.Kek(b"k", bytes(31) + b"\1"))
    assert wrong[:2] == (CmsError, "decrypt") and told(CONTENT, "aes-256-cbc") == ()
    assert told(b"\xffgarbage", "aes-256-cbc") == wrong
    assert told(b"\xffgarbage", "aes-256-gcm")[:2] == (mime.MimeError, "syntax")


def test_ci_runs_the_interop_gate():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci):
        return
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    assert "\n  smime-interop:\n" in text
    job = text.split("\n  smime-interop:\n", 1)[1].split("\n  # ", 1)[0]
    assert (
        "tools/smime/interop.py --fetch" in job
        and "--require-openssl" in job
        and "cryptography==" in job
    )
