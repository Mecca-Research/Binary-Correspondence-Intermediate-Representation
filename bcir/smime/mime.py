"""IF-22: the MIME that S/MIME needs (RFC 2045, RFC 2046, RFC 5322), bounded.

A MIME entity is header fields and a body. The reader takes RFC 5322's field syntax (a name of
printable US-ASCII but the colon, folded lines unfolded), RFC 2045's Content-Type with its
parameters (a token or a quoted string each, names without case) and Content-Transfer-Encoding
(7bit, 8bit, binary, base64 and quoted-printable, base64 held to its alphabet and padding), and
RFC 2046's multipart bodies: the delimiter is CRLF, two hyphens and the boundary, so the CRLF
before a delimiter belongs to it and not to the part.

What is signed is the canonical form (RFC 8551 §3.1.1): lines end in CRLF. A reader that is
given bare LF line ends canonicalizes them, so a message saved by a Unix tool verifies as it was
signed. Every size is bounded where the data enters: the message, a header line, the number of
header fields and the nesting of multiparts.

The field values this reader and the writer produce are held to RFC 2045's and RFC 5322's own
grammars by IF-12's recognizer in `tools/smime/interop.py` (those RFCs predate the IETF Trust's
terms, so their grammars are fetched by pin, never shipped).
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import re

from bcir.refusals import Refusal, held, value_shown

MAX_MESSAGE = 64 << 20
MAX_LINE = 998  # RFC 5322 §2.1.1
MAX_FIELDS = 256
MAX_DEPTH = 8

_FIELD_NAME = re.compile(rb"[!-9;-~]+\Z")
_FIELD_BODY = re.compile(r"[\t -~]*\Z")  # RFC 5322 §2.2: a line end in it would begin another field
_TOKEN = re.compile(r"[!#$%&'*+\-.0-9A-Z^_`a-z{|}~]+", re.ASCII)
_MEDIA = re.compile(rf"({_TOKEN.pattern})/({_TOKEN.pattern})\s*", re.ASCII)
_PARAMETER = re.compile(rf";\s*({_TOKEN.pattern})\s*=\s*", re.ASCII)
_B64 = re.compile(rb"[A-Za-z0-9+/]*={0,2}\Z")


class MimeError(Refusal):
    """A refusal of the MIME layer; `code` is 'syntax' or 'bound'."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = held(detail)


@dataclasses.dataclass
class Entity:
    """A MIME entity: header fields in order (name as written, value unfolded) and the body
    octets as transmitted (still transfer-encoded)."""

    fields: list
    body: bytes
    raw: bytes = b""  # the entity's canonical octets as read (what multipart/signed signs)

    def get(self, name: str) -> str | None:
        found = [v for n, v in self.fields if n.lower() == name.lower()]
        if len(found) > 1:
            raise MimeError("syntax", f"the field {name} appears twice")
        return found[0] if found else None

    @property
    def content_type(self) -> tuple[str, dict]:
        value = self.get("Content-Type")
        return (
            parse_content_type(value)
            if value is not None
            else ("text/plain", {"charset": "us-ascii"})
        )

    def decoded(self) -> bytes:
        """The body with its Content-Transfer-Encoding removed."""
        cte = (self.get("Content-Transfer-Encoding") or "7bit").strip().lower()
        if cte in ("7bit", "8bit", "binary"):
            return self.body
        if cte == "base64":
            return decode_base64(self.body)
        if cte == "quoted-printable":
            return decode_qp(self.body)
        raise MimeError("syntax", f"the transfer encoding {cte!r} (RFC 2045 §6.1)")


def canonical(data: bytes) -> bytes:
    """Lines ending in CRLF (RFC 8551 §3.1.1): a bare LF or CR becomes CRLF."""
    return re.sub(rb"\r\n|\r|\n", b"\r\n", data)


def parse(data: bytes, *, depth: int = 0) -> Entity:
    """A MIME entity from its octets, canonicalized to CRLF line ends."""
    if len(data) > MAX_MESSAGE:
        raise MimeError("bound", f"{len(data)} octets is past the bound {MAX_MESSAGE}")
    if depth > MAX_DEPTH:
        raise MimeError("bound", f"multiparts nested past {MAX_DEPTH}")
    data = canonical(bytes(data))
    end = data.find(b"\r\n\r\n")
    if data.startswith(b"\r\n"):
        head, body = b"", data[2:]
    elif end < 0:
        raise MimeError("syntax", "no empty line ends the header (RFC 5322 §2.1)")
    else:
        head, body = data[:end], data[end + 4 :]
    fields: list = []
    for line in head.split(b"\r\n") if head else ():
        if len(line) > MAX_LINE:
            raise MimeError("bound", f"a header line of {len(line)} octets (RFC 5322 §2.1.1: 998)")
        if line[:1] in (b" ", b"\t"):
            if not fields:
                raise MimeError("syntax", "a folded line before any field")
            fields[-1][1].append(line.strip(b" \t"))
            continue
        name, colon, value = line.partition(b":")
        if not colon or not _FIELD_NAME.match(name):
            raise MimeError("syntax", f"a header line that is no field: {line[:60]!r}")
        fields.append((name, [value.strip(b" \t")]))
        if len(fields) > MAX_FIELDS:
            raise MimeError("bound", f"more than {MAX_FIELDS} header fields")
    try:
        decoded = [(n.decode("ascii"), b" ".join(lines).decode("ascii")) for n, lines in fields]
    except UnicodeDecodeError:
        raise MimeError("syntax", "a header field that is not US-ASCII (RFC 5322 §2.2)") from None
    return Entity(decoded, body, data)


def parse_content_type(value: str) -> tuple[str, dict]:
    """(type/subtype in lower case, parameters by lower-case name) of a Content-Type value, read once from its
    start to its end: a value of many parameters is as long as its message lets it be."""
    text = value.strip()
    m = _MEDIA.match(text)
    if not m:
        raise MimeError("syntax", f"a Content-Type is type/subtype: {value!r:.80}")
    media = f"{m.group(1)}/{m.group(2)}".lower()
    params: dict = {}
    at, end = m.end(), len(text)
    while at < end:
        m = _PARAMETER.match(text, at)
        if not m:
            if text[at:].strip() in ("", ";"):
                break
            raise MimeError("syntax", f"a malformed Content-Type parameter: {text[at : at + 40]!r}")
        name, at = m.group(1).lower(), m.end()
        if text.startswith('"', at):
            out = []
            at += 1
            while at < end and text[at] != '"':
                if text[at] == "\\" and at + 1 < end:
                    at += 1
                out.append(text[at])
                at += 1
            if at >= end:
                raise MimeError("syntax", "an unterminated quoted parameter value")
            value_text = "".join(out)
            at += 1
        else:
            t = _TOKEN.match(text, at)
            if not t:
                shown = text[at : at + 40]
                raise MimeError(
                    "syntax", f"a parameter value is a token or a quoted string: {shown!r}"
                )
            value_text, at = t.group(0), t.end()
        if name in params:
            raise MimeError("syntax", f"the parameter {name:.80} appears twice")
        params[name] = value_text
        while at < end and text[at] in " \t":
            at += 1
    return media, params


def parts(entity: Entity) -> list[Entity]:
    """The body parts of a multipart entity (RFC 2046 §5.1.1)."""
    media, params = entity.content_type
    if not media.startswith("multipart/"):
        raise MimeError("syntax", f"{media} is not a multipart")
    boundary = params.get("boundary")
    if not boundary or len(boundary) > 70 or boundary.endswith(" "):
        raise MimeError(
            "syntax", "a multipart's boundary is 1 to 70 characters, not ending in a space"
        )
    delimiter = b"\r\n--" + boundary.encode("ascii")
    body = b"\r\n" + entity.body
    out = []
    at = body.find(delimiter)
    if at < 0:
        raise MimeError("syntax", "a multipart without its first delimiter")
    while True:
        line_end = body.find(b"\r\n", at + len(delimiter))
        tail = body[at + len(delimiter) : line_end if line_end >= 0 else len(body)]
        if tail.startswith(b"--"):
            return out  # the close delimiter; what follows is the epilogue
        if tail.strip(b" \t"):
            raise MimeError("syntax", "text after a delimiter on its line")
        if line_end < 0:
            raise MimeError("syntax", "a multipart without its close delimiter")
        start = line_end + 2
        nxt = body.find(delimiter, start)
        if nxt < 0:
            raise MimeError("syntax", "a multipart without its close delimiter")
        out.append(parse(body[start:nxt], depth=1))
        at = nxt


def decode_base64(data: bytes) -> bytes:
    compact = re.sub(rb"[\r\n \t]", b"", data)
    if len(compact) % 4 or not _B64.match(compact):
        raise MimeError("syntax", "base64 outside its alphabet or its padding (RFC 2045 §6.8)")
    try:
        return base64.b64decode(compact, validate=True)
    except binascii.Error as exc:
        raise MimeError("syntax", f"base64: {exc}") from None


def encode_base64(data: bytes) -> bytes:
    text = base64.b64encode(data)
    return b"\r\n".join(text[i : i + 76] for i in range(0, len(text), 76)) + b"\r\n"


def decode_qp(data: bytes) -> bytes:
    out = bytearray()
    lines = data.split(b"\r\n")
    for k, line in enumerate(lines):
        line = line.rstrip(b" \t")
        soft = line.endswith(b"=")
        if soft:
            line = line[:-1]
        i = 0
        while i < len(line):
            if line[i : i + 1] == b"=":
                pair = line[i + 1 : i + 3]
                if len(pair) != 2 or not re.fullmatch(rb"[0-9A-F]{2}", pair):
                    raise MimeError(
                        "syntax", "a quoted-printable escape is = and two upper-case hex digits"
                    )
                out.append(int(pair, 16))
                i += 3
            else:
                out.append(line[i])
                i += 1
        if not soft and k < len(lines) - 1:
            out += b"\r\n"
    return bytes(out)


def header(name: str, value: str) -> bytes:
    """One field, folded at parameter boundaries to stay within 78 characters where it can."""
    if not (isinstance(name, str) and name.isascii() and _FIELD_NAME.match(name.encode("ascii"))):
        raise MimeError("syntax", f"a field's name is printable ASCII, not {value_shown(name)}")
    if not (isinstance(value, str) and _FIELD_BODY.match(value)):
        raise MimeError("syntax", f"a field holds one line of ASCII, not {value_shown(value)}")
    line = f"{name}: {value}"
    if len(line) <= 78:
        return line.encode("ascii") + b"\r\n"
    pieces = value.split("; ")
    out, current = [], f"{name}: {pieces[0]}"
    for piece in pieces[1:]:
        if len(current) + 2 + len(piece) > 76:
            out.append(current + ";")
            current = "\t" + piece
        else:
            current += "; " + piece
    out.append(current)
    if max(map(len, out)) > MAX_LINE:
        raise MimeError(
            "bound", f"a field with a line past {MAX_LINE} characters (RFC 5322 §2.1.1)"
        )
    return "\r\n".join(out).encode("ascii") + b"\r\n"


def entity(fields: list[tuple[str, str]], body: bytes) -> bytes:
    """An entity's canonical octets: its fields, the empty line, its body."""
    return b"".join(header(n, v) for n, v in fields) + b"\r\n" + body
