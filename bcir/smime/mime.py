"""IF-22: the MIME that S/MIME needs (RFC 2045, RFC 2046, RFC 5322), bounded.

A MIME entity is header fields and a body. The reader takes RFC 5322's field syntax (a name of
printable US-ASCII but the colon, folded lines unfolded), RFC 2045's Content-Type with its
parameters (a token or a quoted string each, names without case) and Content-Transfer-Encoding
(7bit, 8bit, binary, base64 and quoted-printable, base64 held to its alphabet and padding), and
RFC 2046's multipart bodies: the delimiter is CRLF, two hyphens and the boundary, so the CRLF
before a delimiter belongs to it and not to the part. The addresses of a From or Sender field are
read by RFC 5322 §3.4.

What is signed is the canonical form (RFC 8551 §3.1.1): lines end in CRLF. A reader that is
given bare LF line ends canonicalizes them, so a message saved by a Unix tool verifies as it was
signed. A body whose transfer encoding is binary has no lines, and stays as it is (§3.1.2): each
part of a multipart, and the message in a message/rfc822, has the form that its own header asks
for. Every size is bounded where the data enters: the message, a header line, the number of
header fields and of parts, the nesting of entities and the length of a field of addresses.

The field values this reader and the writer produce are held to RFC 2045's and RFC 5322's own
grammars by IF-12's recognizer in `tools/smime/interop.py` (those RFCs predate the IETF Trust's
terms, so their grammars are fetched by pin, never shipped).
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import re
import urllib.parse

from bcir.refusals import Refusal, held, value_shown

MAX_MESSAGE = 64 << 20
MAX_LINE = 998  # RFC 5322 §2.1.1
MAX_FIELDS = 256
MAX_DEPTH = 8
MAX_PARTS = 1 << 14
MAX_ADDRESSES = 1 << 16  # the characters of a From or Sender field

_LINE_END = re.compile(rb"\r\n|\r|\n")
#: The end of a header: its last line's, and an empty line. The groups are atomic, or a CR LF would do for both.
_HEADER_END = re.compile(rb"(?>\r\n|\r|\n)(?>\r\n|\r|\n)")

_FIELD_NAME = re.compile(rb"[!-9;-~]+\Z")
_FIELD_BODY = re.compile(r"[\t -~]*\Z")  # RFC 5322 §2.2: a line end in it would begin another field
_TOKEN = re.compile(r"[!#$%&'*+\-.0-9A-Z^_`a-z{|}~]+", re.ASCII)
_MEDIA = re.compile(rf"({_TOKEN.pattern})/({_TOKEN.pattern})\s*", re.ASCII)
_PARAMETER = re.compile(rf";\s*({_TOKEN.pattern})\s*=\s*", re.ASCII)
_B64 = re.compile(rb"[A-Za-z0-9+/]*={0,2}\Z")


class MimeError(Refusal):
    """A refusal of the MIME layer; `code` is 'syntax', 'bound' or, of a character set that is not read, 'unsupported'."""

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
    #: What a transport has to let through for the entity, and for all that is in it: a place in `WIDTHS`.
    width: int = 0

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

    @property
    def encoding(self) -> str:
        """The Content-Transfer-Encoding (RFC 2045 §6.1), in lower case."""
        return (self.get("Content-Transfer-Encoding") or "7bit").strip().lower()

    def decoded(self) -> bytes:
        """The body with its Content-Transfer-Encoding removed."""
        cte = self.encoding
        if cte in WIDTHS:
            return self.body
        if cte == "base64":
            return decode_base64(self.body)
        if cte == "quoted-printable":
            return decode_qp(self.body)
        raise MimeError("syntax", f"the transfer encoding {cte!r} (RFC 2045 §6.1)")


#: The transfer encodings that leave the octets as they are, each wider than the one before (RFC 2045 §6.2).
WIDTHS = ("7bit", "8bit", "binary")


def _in_lines(data: bytes) -> bytes:
    """Lines ending in CRLF: a bare LF or CR becomes CRLF."""
    return _LINE_END.sub(b"\r\n", data)


def canonical(data: bytes) -> bytes:
    """The canonical form of a MIME entity (RFC 8551 §3.1.1)."""
    return parse(data).raw


def parse(data: bytes, *, depth: int = 0) -> Entity:
    """A MIME entity from its octets, in its canonical form."""
    data = bytes(data)
    if len(data) > MAX_MESSAGE:
        raise MimeError("bound", f"{len(data)} octets is past the bound {MAX_MESSAGE}")
    if depth > MAX_DEPTH:
        raise MimeError("bound", f"entities nested past {MAX_DEPTH}")
    first, end = _LINE_END.match(data), _HEADER_END.search(data)
    if first is not None:
        head, body = b"", data[first.end() :]
    elif end is None:
        raise MimeError("syntax", "no empty line ends the header (RFC 5322 §2.1)")
    else:
        head, body = _in_lines(data[: end.start()]), data[end.end() :]
    entity = Entity(_fields(head), body)
    try:
        entity.body, entity.width = _canonical_body(entity, depth)
    except MimeError as exc:
        if exc.code == "bound":
            raise
        entity.body = _in_lines(body)  # what is wrong in it is told where it is asked for
    entity.raw = head + (b"\r\n" if head else b"") + b"\r\n" + entity.body
    return entity


def _canonical_body(entity: Entity, depth: int) -> tuple[bytes, int]:
    """The body of an entity in its canonical form, and its width."""
    media, params = entity.content_type
    width = WIDTHS.index(entity.encoding) if entity.encoding in WIDTHS else 0
    if entity.encoding in WIDTHS and media.startswith("multipart/"):
        out, at = [], 0
        for start, end in _divide(entity.body, params.get("boundary")):
            part = parse(entity.body[start:end], depth=depth + 1)
            out += (_in_lines(entity.body[at:start]), part.raw)
            at, width = end, max(width, part.width)
        out.append(_in_lines(entity.body[at:]))
        return b"".join(out), width
    if entity.encoding in WIDTHS and media == "message/rfc822":
        inner = parse(entity.body, depth=depth + 1)
        return inner.raw, max(width, inner.width)
    return entity.body if entity.encoding == "binary" else _in_lines(entity.body), width


def _fields(head: bytes) -> list:
    """The fields of a header, (name, unfolded value) each."""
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
        return [(n.decode("ascii"), b" ".join(lines).decode("ascii")) for n, lines in fields]
    except UnicodeDecodeError:
        raise MimeError("syntax", "a header field that is not US-ASCII (RFC 5322 §2.2)") from None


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
    return media, _whole(params)


_SECTION = re.compile(r"(?:(0|[1-9][0-9]*)(\*)?)?\Z", re.ASCII)
_ESCAPED = re.compile(r"(?:[!#$&+\-.0-9A-Z^_`a-z{|}~]|%[0-9A-Fa-f]{2})*\Z", re.ASCII)
#: The character sets of a parameter value in escapes that are read (RFC 2231 §4); one of no name is in ASCII.
_CHARSETS = {"": "ascii", "us-ascii": "ascii", "utf-8": "utf-8", "iso-8859-1": "latin-1"}


def _whole(params: dict) -> dict:
    """RFC 2231: a value in the sections `name*0`, `name*1` and on is the one value of `name` (§3); a section, or a whole
    value, whose name ends in `*` is in percent escapes, and the first such begins with its character set and its
    language between apostrophes (§4)."""
    out, sections = {}, {}
    for name, value in params.items():
        base, star, rest = name.partition("*")
        m = _SECTION.match(rest)
        if not star:
            out[name] = value
        elif not base or not m:
            raise MimeError(
                "syntax", f"the parameter {name:.80} is no section of a value (RFC 2231 §3)"
            )
        elif m.group(1) is not None and len(m.group(1)) > 5:
            raise MimeError("bound", f"the parameter {base:.80} in more than 99999 sections")
        else:
            index = None if m.group(1) is None else int(m.group(1))
            sections.setdefault(base, {})[index] = (value, name.endswith("*"))
    for base, parts in sections.items():
        order = sorted(parts, key=lambda index: -1 if index is None else index)
        if base in out or order not in ([None], list(range(len(order)))):
            raise MimeError(
                "syntax",
                f"the sections of the parameter {base:.80} are not one value (RFC 2231 §3)",
            )
        charset, octets = "", b""
        for at, index in enumerate(order):
            value, escaped = parts[index]
            if escaped and at == 0:
                charset, first, value = value.partition("'")
                _, second, value = value.partition("'")
                if not first or not second:
                    raise MimeError(
                        "syntax",
                        f"the parameter {base:.80} begins with its character set and language (RFC 2231 §4)",
                    )
            if escaped and not _ESCAPED.match(value):
                raise MimeError(
                    "syntax", f"the parameter {base:.80} is in percent escapes (RFC 2231 §4)"
                )
            octets += (
                urllib.parse.unquote_to_bytes(value)
                if escaped
                else value.encode("latin-1", "replace")
            )
        if charset.lower() not in _CHARSETS:
            raise MimeError("unsupported", f"a parameter in the character set {charset:.40}")
        try:
            out[base] = octets.decode(_CHARSETS[charset.lower()])
        except UnicodeDecodeError:
            raise MimeError(
                "syntax", f"the parameter {base:.80} is not in its character set"
            ) from None
    return out


def parts(entity: Entity) -> list[Entity]:
    """The body parts of a multipart entity (RFC 2046 §5.1.1)."""
    media, params = entity.content_type
    if not media.startswith("multipart/"):
        raise MimeError("syntax", f"{media} is not a multipart")
    if entity.encoding not in WIDTHS:
        raise MimeError("syntax", f"a multipart in {entity.encoding} (RFC 2045 §6.4)")
    spans = _divide(entity.body, params.get("boundary"))
    return [parse(entity.body[start:end], depth=1) for start, end in spans]


def _divide(body: bytes, boundary: str | None) -> list[tuple[int, int]]:
    """Where each part of a multipart's body starts and ends: the line end before a delimiter is the delimiter's."""
    if not boundary or len(boundary) > 70 or boundary.endswith(" "):
        raise MimeError(
            "syntax", "a multipart's boundary is 1 to 70 characters, not ending in a space"
        )
    delimiter = re.compile(rb"(?:\A|\r\n|\r|\n)--" + re.escape(boundary.encode("ascii")))
    found = delimiter.search(body)
    if found is None:
        raise MimeError("syntax", "a multipart without its first delimiter")
    spans: list = []
    while not body.startswith(b"--", found.end()):  # the close delimiter; the epilogue follows it
        line = _LINE_END.search(body, found.end())
        if body[found.end() : line.start() if line else len(body)].strip(b" \t"):
            raise MimeError("syntax", "text after a delimiter on its line")
        found = delimiter.search(body, line.end()) if line else None
        if found is None:
            raise MimeError("syntax", "a multipart without its close delimiter")
        if len(spans) == MAX_PARTS:
            raise MimeError("bound", f"a multipart of more than {MAX_PARTS} parts")
        spans.append((line.end(), found.start()))
    return spans


# --- addresses ---------------------------------------------------------------------------------

_ADDRESS_ATOM = re.compile(r"[A-Za-z0-9!#$%&'*+\-/=?^_`{|}~]+")
_ADDRESS_QUOTED = re.compile(r'"((?:[^"\\]++|\\.)*+)"')
_ADDRESS_LITERAL = re.compile(r"\[[^][\\]*+\]")
_ADDRESS_COMMENT = re.compile(r"\\.|[()]")


def mailboxes(value: str) -> list[str]:
    """The addresses of a From or Sender field, `local@domain` each (RFC 5322 §3.4), without the names and the comments
    beside them, those of a group among them (RFC 6854 §2 has groups in both fields; one may be empty). Of the obsolete
    forms, which a reader still takes (§4.4), all but a route."""
    if len(value) > MAX_ADDRESSES:
        raise MimeError("bound", f"a field of addresses of {len(value)} characters")
    out, run, groups, state = (
        [],
        [],
        0,
        "apart",
    )  # of a group: apart from one, 'within' it, 'behind' it
    for token in (*_address_tokens(value), (",", "")):
        kind = token[0]
        if state == "behind" and kind != ",":
            raise MimeError("syntax", "a group ends with its semicolon (RFC 5322 §3.4)")
        if kind == ":":
            if state != "apart" or not run or not {k for k, _ in run} <= {"atom", "quoted", "."}:
                raise MimeError(
                    "syntax", "a group is a name, a colon, its mailboxes and a semicolon"
                )
            run, groups, state = [], groups + 1, "within"
        elif kind in ",;":
            if kind == ";" and state != "within":
                raise MimeError("syntax", "a semicolon ends a group (RFC 5322 §3.4)")
            if run:
                out.append(_mailbox(run))
                run = []
            state = {";": "behind", ",": "within" if state == "within" else "apart"}[kind]
        else:
            run.append(token)
    if state == "within":
        raise MimeError("syntax", "a group without its semicolon (RFC 5322 §3.4)")
    if not out and not groups:
        raise MimeError("syntax", "a field of addresses without one")
    return out


def _address_tokens(text: str) -> list[tuple[str, str]]:
    """(kind, text) of each token, white space and comments left out: a special is its own kind."""
    out, at = [], 0
    while at < len(text):
        if text[at] in " \t":
            at += 1
        elif text[at] == "(":
            at = _comment_end(text, at)
        elif text[at] in "<>@,.:;":
            out.append((text[at], text[at]))
            at += 1
        else:
            for kind, pattern in (
                ("atom", _ADDRESS_ATOM),
                ("quoted", _ADDRESS_QUOTED),
                ("literal", _ADDRESS_LITERAL),
            ):
                if m := pattern.match(text, at):
                    out.append((kind, m.group(m.lastindex or 0)))
                    at = m.end()
                    break
            else:
                shown = value_shown(text[at : at + 40])
                raise MimeError("syntax", f"a field of addresses at {shown} (RFC 5322 §3.4)")
    return out


def _comment_end(text: str, at: int) -> int:
    open_ = 0
    for m in _ADDRESS_COMMENT.finditer(text, at):
        open_ += {"(": 1, ")": -1}.get(m.group(), 0)
        if open_ == 0:
            return m.end()
    raise MimeError("syntax", "a comment without its end (RFC 5322 §3.2.2)")


def _mailbox(tokens: list) -> str:
    kinds = [kind for kind, _ in tokens]
    if "<" in kinds:
        at = kinds.index("<")
        if kinds[-1] != ">" or not set(kinds[:at]) <= {"atom", "quoted", "."}:
            raise MimeError("syntax", "an address in angle brackets stands after a name alone")
        tokens, kinds = tokens[at + 1 : -1], kinds[at + 1 : -1]
    at = kinds.index("@") if "@" in kinds else 0
    local, domain = kinds[:at], kinds[at + 1 :]
    if not (
        _dotted(local, ("atom", "quoted")) and (domain == ["literal"] or _dotted(domain, ("atom",)))
    ):
        raise MimeError("syntax", "an address is local@domain (RFC 5322 §3.4.1)")
    name = "".join(re.sub(r"\\(.)", r"\1", t) if k == "quoted" else t for k, t in tokens[:at])
    if not re.fullmatch(rf"{_ADDRESS_ATOM.pattern}(?:\.{_ADDRESS_ATOM.pattern})*", name):
        name = '"' + re.sub(r'(["\\])', r"\\\1", name) + '"'
    return name + "@" + "".join(t for _, t in tokens[at + 1 :])


def _dotted(kinds: list, words: tuple) -> bool:
    return bool(kinds) and all(
        k in words if i % 2 == 0 else k == "." for i, k in enumerate(kinds + ["."])
    )


# --- transfer encodings ------------------------------------------------------------------------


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
