"""IF-22: S/MIME 4.0 (RFC 8551) and the MIME it rests on.

Each test states the property it holds. MIME and signed S/MIME run dependency-free (the
oracle's Ed25519, certificates from `test_pkix.make`); envelopes need pyca/cryptography (absent,
those tests return early). RFC 9216's identities, RFC 4134's messages, RFC 2045's grammar and
OpenSSL run in `tools/smime/interop.py` (the CI job `smime-interop`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re

from bcir.cms.signed import CmsError
from bcir.crypto.intree import InTreePython
from bcir.pkix import x509
from bcir.smime import mime, smime
from bcir.tests.test_pkix import make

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
        assert mime.canonical(read.inner.raw) == CONTENT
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
        message = smime.encrypt(CONTENT, [bob], OpenSSL(), cipher=cipher)
        read = smime.read(message, [OpenSSL()], recipient=bob)
        assert read.form == kind and mime.canonical(read.inner.raw) == CONTENT
        unnamed = message.replace(f"smime-type={kind}; ".encode(), b"", 1)
        assert (
            smime.read(unnamed, [OpenSSL()], recipient=bob).form == kind
        )  # optional: the CMS decides
        other = "authEnveloped-data" if kind == "enveloped-data" else "enveloped-data"
        lying = message.replace(f"smime-type={kind}".encode(), f"smime-type={other}".encode(), 1)
        assert _code(smime.read, lying, [OpenSSL()], recipient=bob) == "syntax"
        assert _code(smime.read, message, [OpenSSL()]) == "recipient"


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
