"""IF-25: HTTP/1.1 messages (RFC 9112) read and written, sans I/O, on IF-12's grammar.

**The grammar.** The status line, every field line, every chunk's size and extensions are
recognized by RFC 9112's and RFC 9110's own ABNF (vendored in IF-12's corpus) before a value is
believed, through the automata that IF-12 makes of these rules (ABNF-8): RFC 9110's `field-value`
derives each value in very many ways, and the recognizer that charts them all spends the cube of
the value's length on it. The request target is checked here against RFC 9112
§3.2's four forms over RFC 3986's character sets (RFC 3986 predates the IETF Trust's BSD terms,
so its grammar is not vendored; `tools/net/transports.py` fetches it by pin and holds this check
to its `request-target`).

**The framing** is RFC 9112 §6.3's: a response to HEAD, a 1xx, 204 or 304 has no body; a
message with Transfer-Encoding is chunked (a request whose last coding is not chunked is
refused; the only coding read is chunked itself); Transfer-Encoding with Content-Length is
refused (§6.1, the request-smuggling case); a Content-Length is one decimal number (§6.3 item 5:
several, or one that is not a number, is refused); a request without either has no body, a
response without either is read until the connection closes.

**The bounds**, each checked where the octets arrive (L3): a line, the header block, the number
of fields, a chunk size line and a body. A refusal is an `HttpError` naming the status a server
answers it with (400, 413, 431, 501, 505).

**Strict where RFC 9112 allows a choice:** CRLF only (a bare LF or CR is refused, §2.2), no
obsolete line folding (§5.2), no whitespace before a field's colon (§5.1), exactly one Host in
a request (§3.2).
"""

from __future__ import annotations

import dataclasses
import functools
import re

from bcir.refusals import Refusal, held, value_shown

CRLF = b"\r\n"
MAX_LEADING_CRLF = 4
STATUS = {
    400: "Bad Request",
    413: "Content Too Large",
    414: "URI Too Long",
    431: "Request Header Fields Too Large",
    501: "Not Implemented",
    505: "HTTP Version Not Supported",
}


class HttpError(Refusal):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status} {STATUS.get(status, '')}: {detail}")
        self.status, self.detail = status, held(detail)


@dataclasses.dataclass(frozen=True)
class Limits:
    line: int = 8192
    header_block: int = 64 << 10
    fields: int = 100
    body: int = 16 << 20
    chunk_line: int = 1024
    #: interim responses (1xx) before a request's final one
    interim: int = 32


@functools.cache
def _rules():
    from bcir.frontends.abnf import corpus, native

    g = corpus.compose(corpus.load_vendored(), corpus.load_manifest(), "rfc9112")
    return {
        name: native.Plan(g, name)
        for name in (
            "status-line",
            "field-line",
            "chunk-size",
            "chunk-ext",
            "HTTP-version",
            "method",
        )
    }


def _holds(rule: str, octets: bytes) -> bool:
    from bcir.frontends.abnf import native

    return native.recognize_reference(_rules()[rule], octets)[0] == native.Status.COMPLETE


# RFC 3986's ABNF (§2, §3, Appendix A), transcribed rule for rule into ASCII-only expressions
_UNRESERVED, _SUB = r"A-Za-z0-9\-._~", r"!$&'()*+,;="
_PCT = r"%[0-9A-Fa-f]{2}"
_PCHAR = rf"(?:[{_UNRESERVED}{_SUB}:@]|{_PCT})"
_SEGMENT, _SEGMENT_NZ = rf"{_PCHAR}*", rf"{_PCHAR}+"
_QUERY = rf"(?:{_PCHAR}|[/?])*"
_H16 = r"[0-9A-Fa-f]{1,4}"
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9][0-9]|[0-9])"
_IPV4 = rf"{_OCTET}\.{_OCTET}\.{_OCTET}\.{_OCTET}"
_LS32 = rf"(?:{_H16}:{_H16}|{_IPV4})"


def _before(n: int) -> str:
    """``[ *n( h16 ":" ) h16 ]``"""
    return rf"(?:(?:{_H16}:){{0,{n}}}{_H16})?"


_IPV6 = (
    "(?:"
    + "|".join(
        [
            rf"(?:{_H16}:){{6}}{_LS32}",
            rf"::(?:{_H16}:){{5}}{_LS32}",
            rf"{_before(0)}::(?:{_H16}:){{4}}{_LS32}",
            rf"{_before(1)}::(?:{_H16}:){{3}}{_LS32}",
            rf"{_before(2)}::(?:{_H16}:){{2}}{_LS32}",
            rf"{_before(3)}::{_H16}:{_LS32}",
            rf"{_before(4)}::{_LS32}",
            rf"{_before(5)}::{_H16}",
            rf"{_before(6)}::",
        ]
    )
    + ")"
)
_IP_LITERAL = rf"\[(?:{_IPV6}|v[0-9A-Fa-f]+\.[{_UNRESERVED}{_SUB}:]+)\]"
_HOST = rf"(?:{_IP_LITERAL}|(?:[{_UNRESERVED}{_SUB}]|{_PCT})*)"
_AUTHORITY = rf"(?:(?:[{_UNRESERVED}{_SUB}:]|{_PCT})*@)?{_HOST}(?::[0-9]*)?"
_HIER = (
    rf"(?://{_AUTHORITY}(?:/{_SEGMENT})*"  # "//" authority path-abempty
    rf"|/(?:{_SEGMENT_NZ}(?:/{_SEGMENT})*)?"  # path-absolute
    rf"|{_SEGMENT_NZ}(?:/{_SEGMENT})*"  # path-rootless
    r"|)"  # path-empty
)
#: A Host field's value (RFC 9110 §7.2): a host and, after a colon, a port; or nothing, of a target without an authority.
_HOST_FIELD = re.compile(rf"(?:{_HOST}(?::[0-9]*)?)?")
_FORMS = {
    "origin": re.compile(rf"(?:/{_SEGMENT})+(?:\?{_QUERY})?"),
    "absolute": re.compile(rf"[A-Za-z][A-Za-z0-9+\-.]*:{_HIER}(?:\?{_QUERY})?"),
    "authority": re.compile(rf"{_HOST}:[0-9]*"),
    "asterisk": re.compile(r"\*"),
}


def request_target_syntax(target: bytes) -> frozenset[str]:
    """The forms of RFC 9112 §3.2 whose grammar `target` matches (over RFC 3986's rules)."""
    try:
        text = target.decode("ascii")
    except UnicodeDecodeError:
        return frozenset()
    return frozenset(name for name, rule in _FORMS.items() if rule.fullmatch(text))


def request_target_form(method: str, target: bytes) -> str | None:
    """The form `method` may use for `target` (RFC 9112 §3.2.1-3.2.4), or None: CONNECT takes
    only the authority form, with a host and a port that is one (RFC 9110 §9.3.6, RFC 9931 §3: a server rejects an empty
    or invalid port, and none is 0 or past 65535); OPTIONS alone may take the asterisk."""
    forms = request_target_syntax(target)
    if method == "CONNECT":
        if "authority" in forms:
            host, _, port = target.decode("ascii").rpartition(":")
            port = port.lstrip("0") if port else "none"
            return (
                "authority"
                if host and port.isdigit() and len(port) <= 5 and int(port) <= 65535
                else None
            )
        return None
    for name in ("origin", "absolute"):
        if name in forms:
            return name
    if "asterisk" in forms and method == "OPTIONS":
        return "asterisk"
    return None


@dataclasses.dataclass
class Message:
    """A request (method and target set) or a response (status set)."""

    version: tuple[int, int]
    headers: list[tuple[str, bytes]]
    body: bytes = b""
    method: str | None = None
    target: bytes | None = None
    status: int | None = None
    reason: bytes = b""
    trailers: list[tuple[str, bytes]] = dataclasses.field(default_factory=list)

    def fields(self, name: str) -> list[bytes]:
        name = name.lower()
        return [v for n, v in self.headers if n == name]

    def field(self, name: str) -> bytes | None:
        values = self.fields(name)
        return b", ".join(values) if values else None

    @property
    def authority(self) -> bytes | None:
        """The host, and the port where one is given, that a request is for: of a target in the absolute form its
        authority, whatever the Host field says (RFC 9112 §3.2.2: an origin server ignores that field then); of a
        CONNECT its target; else the Host field's value. None where the request names none."""
        if self.target is None:
            return None
        if self.method == "CONNECT":
            return self.target
        m = re.match(rb"[A-Za-z][A-Za-z0-9+\-.]*://(?:[^@/?#]*@)?([^/?#]*)", self.target)
        return m.group(1) if m else self.field("host")

    @property
    def interim(self) -> bool:
        """A response that is not its request's answer yet (RFC 9110 §15.2): a 1xx, but a 101, which ends HTTP/1.1 on
        the connection."""
        return self.status is not None and 100 <= self.status < 200 and self.status != 101

    @property
    def keep_alive(self) -> bool:
        tokens = {t.strip().lower() for v in self.fields("connection") for t in v.split(b",")}
        if self.version >= (1, 1):
            return b"close" not in tokens
        return b"keep-alive" in tokens


# --- reading ----------------------------------------------------------------------------------


class Reader:
    """One direction of a connection: messages out of octets as they arrive. A response reader
    is told each request's method (`expect`), since a response to HEAD has no body."""

    def __init__(self, kind: str, limits: Limits = Limits()) -> None:
        if kind not in ("request", "response"):
            raise ValueError(kind)
        self.kind, self.limits = kind, limits
        self.buffer = bytearray()
        self.state = "start"
        self.message: Message | None = None
        self.header_octets = 0
        self.remaining = 0
        self.chunks: list[bytes] = []
        self.body_size = 0
        self.methods: list[str] = []
        self.closed = False
        #: A response has made the connection a tunnel (a 2xx to CONNECT), or another protocol's (a 101): what follows it
        #: is in `buffer`, and is no message.
        self.tunnel = False
        #: what ended the reading: every call after it raises it
        self.refusal: HttpError | None = None
        self.interims = 0

    def expect(self, method: str) -> None:
        self.methods.append(method)

    def feed(self, data: bytes) -> list[Message]:
        """The messages that `data` completes. What is refused ends the reading; the messages that were complete before
        it are returned first, and the refusal is raised by the next call (it is `refusal` meanwhile): a server answers
        its requests in the order they came (RFC 9112 §9.3.2), so the ones before a bad one have their answers."""
        if self.refusal is not None:
            raise self.refusal
        self.buffer += data
        out = []
        try:
            while True:
                message = self._step()
                if message is None:
                    break
                out.append(message)
        except HttpError as exc:
            self.refusal = exc
            if not out:
                raise
        return out

    def close(self) -> list[Message]:
        """The peer closed: a response read until close is complete; anything else that was
        begun is not."""
        if self.refusal is not None:
            raise self.refusal
        self.closed = True
        if self.state == "until-close":
            message = self.message
            message.body = bytes(self.buffer)
            self.buffer.clear()
            self._reset()
            return [message]
        if self.state != "start" or (self.buffer and not self.tunnel):
            raise HttpError(400, "the connection closed inside a message")
        return []

    def _reset(self) -> None:
        self.state, self.message, self.header_octets = "start", None, 0
        self.chunks, self.body_size = [], 0

    def _line(self, limit: int) -> bytes | None:
        at = self.buffer.find(b"\n")
        if at > limit or (at < 0 and len(self.buffer) > limit):
            status = 431 if self.state == "fields" else 400
            if self.state == "start" and self.kind == "request":
                # RFC 9112 §3: 414 for a target that is too long, 501 for a method
                status = 414 if b" " in self.buffer[:limit] else 501
            raise HttpError(status, f"a line past {limit} octets")
        if at < 0:
            return None
        if at == 0 or self.buffer[at - 1] != 0x0D:
            raise HttpError(400, "a line ended by a bare LF (RFC 9112 §2.2)")
        line = bytes(self.buffer[: at - 1])
        del self.buffer[: at + 1]
        return line  # a bare CR inside is refused by every line's grammar

    def _step(self) -> Message | None:
        if self.tunnel and self.state == "start":
            return None
        if self.state == "start":
            for _ in range(MAX_LEADING_CRLF + 1):
                line = self._line(self.limits.line)
                if line is None:
                    return None
                if line:
                    break
                if self.kind == "response":
                    raise HttpError(400, "an empty status line")
            else:  # §2.2 asks a server to ignore at least one empty line before a request
                raise HttpError(400, f"more than {MAX_LEADING_CRLF} empty lines before a request")
            self.message = self._start_line(line)
            self.state = "fields"
            self.header_octets = len(line) + 2
        if self.state == "fields":
            while True:
                line = self._line(self.limits.line)
                if line is None:
                    return None
                self.header_octets += len(line) + 2
                if self.header_octets > self.limits.header_block:
                    raise HttpError(431, f"a header block past {self.limits.header_block} octets")
                if not line:
                    break
                self._field(self.message.headers, line)
            self._frame()
        if self.state == "length":
            if len(self.buffer) < self.remaining:
                return None
            self.message.body = bytes(self.buffer[: self.remaining])
            del self.buffer[: self.remaining]
            return self._done()
        if self.state in ("chunk-size", "chunk-data", "chunk-end", "trailers"):
            return self._chunked()
        if self.state == "until-close":
            if len(self.buffer) > self.limits.body:
                raise HttpError(413, f"a body past {self.limits.body} octets")
            return None
        if self.state == "done":
            return self._done()
        return None

    def _start_line(self, line: bytes) -> Message:
        if self.kind == "response":
            if not _holds("status-line", line):
                raise HttpError(400, "a status line outside RFC 9112 §4's grammar")
            version, status, reason = (
                line.split(b" ", 2) if line.count(b" ") >= 2 else (*line.split(b" ", 1), b"")
            )
            return Message(_version(version), [], status=int(status), reason=reason)
        parts = line.split(b" ")
        if len(parts) != 3:
            raise HttpError(400, "a request line of other than three parts (RFC 9112 §3)")
        method, target, version = parts
        if not _holds("method", method):
            raise HttpError(400, "a method that is not a token")
        name = method.decode("ascii")
        if not _holds("HTTP-version", version):
            raise HttpError(400, "an HTTP-version outside RFC 9112 §2.3's grammar")
        if request_target_form(name, target) is None:
            raise HttpError(400, "a request target of no RFC 9112 §3.2 form")
        return Message(_version(version), [], method=name, target=target)

    def _field(self, into: list, line: bytes) -> None:
        if line[:1] in (b" ", b"\t"):
            # §5.2: a server rejects a fold or reads it as a space, and this one rejects it; a user agent reads a
            # space for it. §2.2: a line that begins so before the first field is rejected
            if self.kind == "request" or not into or not _holds("field-line", b"x:" + line):
                raise HttpError(400, "obsolete line folding (RFC 9112 §5.2)")
            name, value = into[-1]
            into[-1] = (name, (value + b" " + line.strip(b" \t")).strip(b" "))
            return
        if len(into) >= self.limits.fields:
            raise HttpError(431, f"more than {self.limits.fields} fields")
        if not _holds("field-line", line):
            raise HttpError(400, "a field line outside RFC 9112 §5's grammar")
        name, _, value = line.partition(b":")
        into.append((name.decode("ascii").lower(), value.strip(b" \t")))

    def _frame(self) -> None:
        m = self.message
        if self.kind == "request":
            hosts = m.fields("host")
            if m.version >= (1, 1) and len(hosts) != 1:
                raise HttpError(400, "a request without exactly one Host (RFC 9112 §3.2)")
            if not all(_HOST_FIELD.fullmatch(host.decode("latin-1")) for host in hosts):
                raise HttpError(400, "a Host that is no host and port (RFC 9112 §3.2)")
        coding = m.fields("transfer-encoding")
        if coding and m.version < (1, 1):
            # §6.1: the framing of such a message is faulty, whatever else it says of its length
            raise HttpError(400, "a Transfer-Encoding in an HTTP/1.0 message (RFC 9112 §6.1)")
        if self.kind == "response":
            if m.interim:
                # RFC 9110 §15.2: any number of them come before the final response, which alone is the request's
                self.interims += 1
                if self.interims > self.limits.interim:
                    raise HttpError(400, f"more than {self.limits.interim} interim responses")
                self.state = "done"
                return
            self.interims = 0
            method = self.methods.pop(0) if self.methods else None
            if (method == "CONNECT" and 200 <= m.status < 300) or m.status == 101:
                # §6.3: the connection is a tunnel after it; its length fields are ignored, and nothing more is read.
                # After a 101 it is another protocol's (RFC 9110 §15.2.2)
                self.state, self.tunnel = "done", True
                return
            if method == "HEAD" or m.status in (204, 304):
                self.state = "done"
                return
        length = m.fields("content-length")
        if coding:
            if length:
                raise HttpError(
                    400, "Transfer-Encoding and Content-Length together (RFC 9112 §6.1)"
                )
            codings = [t.strip().lower() for v in coding for t in v.split(b",") if t.strip()]
            if codings != [b"chunked"]:
                if self.kind == "request" and (not codings or codings[-1] != b"chunked"):
                    raise HttpError(400, "a request whose last transfer coding is not chunked")
                raise HttpError(501, f"transfer codings {b', '.join(codings).decode()}")
            self.state = "chunk-size"
            return
        if length:
            if len(length) != 1 or not re.fullmatch(rb"[0-9]{1,15}", length[0]):
                raise HttpError(400, "a Content-Length that is not one decimal number")
            size = int(length[0])
            if size > self.limits.body:
                raise HttpError(413, f"a body of {size} octets past {self.limits.body}")
            self.state, self.remaining = "length", size
            return
        self.state = "done" if self.kind == "request" else "until-close"

    def _chunked(self) -> Message | None:
        while True:
            if self.state == "chunk-size":
                line = self._line(self.limits.chunk_line)
                if line is None:
                    return None
                size_part, _, ext = line.partition(b";")
                if not _holds("chunk-size", size_part) or (
                    ext and not _holds("chunk-ext", b";" + ext)
                ):
                    raise HttpError(400, "a chunk size line outside RFC 9112 §7.1's grammar")
                self.remaining = int(size_part, 16)
                if self.body_size + self.remaining > self.limits.body:
                    raise HttpError(413, f"a chunked body past {self.limits.body} octets")
                self.state = "chunk-data" if self.remaining else "trailers"
            elif self.state == "chunk-data":
                if len(self.buffer) < self.remaining:
                    return None
                self.chunks.append(bytes(self.buffer[: self.remaining]))
                self.body_size += self.remaining
                del self.buffer[: self.remaining]
                self.state = "chunk-end"
            elif self.state == "chunk-end":
                if len(self.buffer) < 2:
                    return None
                if self.buffer[:2] != CRLF:
                    raise HttpError(400, "chunk data not followed by CRLF")
                del self.buffer[:2]
                self.state = "chunk-size"
            elif self.state == "trailers":
                line = self._line(self.limits.line)
                if line is None:
                    return None
                self.header_octets += len(line) + 2
                if self.header_octets > self.limits.header_block:
                    raise HttpError(431, f"trailers past {self.limits.header_block} octets")
                if not line:
                    self.message.body = b"".join(self.chunks)
                    return self._done()
                self._field(self.message.trailers, line)

    def _done(self) -> Message:
        message = self.message
        self._reset()
        return message


def _version(text: bytes) -> tuple[int, int]:
    major, minor = int(text[5:6]), int(text[7:8])
    if major != 1:
        raise HttpError(505, f"HTTP/{major}.{minor}")
    return major, minor


# --- writing ----------------------------------------------------------------------------------


def _given(headers, length: int | None, chunked: bool) -> list:
    """The fields that a caller gives, their names in lower case. How a body is framed is this side's to say
    (RFC 9112 §6): a length is given at most once, and only the body's own, `length`; none stands beside a
    transfer coding (§6.2), and a coding is asked for by `chunked`. Two readers that go by two framings part
    the stream in two ways. `length` is None where the body is not sent and is not given."""
    out = []
    for given in headers:
        name, value = (
            given if isinstance(given, (tuple, list)) and len(given) == 2 else (None, None)
        )
        if (
            not isinstance(name, str)
            or not name.isascii()
            or not isinstance(value, (bytes, bytearray))
        ):
            raise HttpError(400, f"a field is a name in ASCII and octets, not {value_shown(given)}")
        out.append((name.lower(), bytes(value)))
    if any(name == "transfer-encoding" for name, _ in out):
        raise HttpError(400, "a transfer coding this side writes is asked for by `chunked`")
    lengths = [value for name, value in out if name == "content-length"]
    if lengths and (
        chunked
        or len(lengths) > 1
        or (lengths[0] != b"%d" % length if length is not None else not lengths[0].isdigit())
    ):
        raise HttpError(400, "a length this side would write is not its body's, or not alone")
    return out


def _fields(headers) -> bytes:
    out = b""
    for name, value in headers:
        line = name.encode("ascii") + b": " + value
        if not _holds("field-line", line):
            raise HttpError(400, f"a field {name!r} this side would write outside the grammar")
        out += line + CRLF
    return out


def request(
    method: str, target: bytes, headers, body: bytes = b"", *, chunked: bool = False
) -> bytes:
    if (
        not method.isascii()
        or request_target_form(method, target) is None
        or not _holds("method", method.encode("ascii"))
    ):
        raise HttpError(400, "a request this side would write is not one")
    headers = _given(headers, len(body), chunked)
    names = {n for n, _ in headers}
    if chunked:
        headers.append(("transfer-encoding", b"chunked"))
    elif "content-length" not in names and (body or method in ("POST", "PUT")):
        headers.append(("content-length", str(len(body)).encode()))
    head = method.encode("ascii") + b" " + target + b" HTTP/1.1" + CRLF + _fields(headers) + CRLF
    return head + (chunk(body) + chunk(b"") if chunked else body)


def response(
    status: int,
    reason: bytes,
    headers,
    body: bytes = b"",
    *,
    chunked: bool = False,
    head: bool = False,
) -> bytes:
    no_body = status < 200 or status in (204, 304)
    unsent = (head or status == 304) and not body  # the length is what a GET would send
    headers = _given(headers, None if unsent else len(body), chunked)
    measured = any(name == "content-length" for name, _ in headers)
    if measured and (status < 200 or status == 204):
        raise HttpError(400, f"a response of status {status} has no length (RFC 9110 §8.6)")
    if chunked and not no_body:
        headers.append(("transfer-encoding", b"chunked"))
    elif not no_body and not measured:
        headers.append(("content-length", str(len(body)).encode()))
    line = b"HTTP/1.1 %d " % status + reason
    if not _holds("status-line", line):
        raise HttpError(400, "a status line this side would write is not one")
    out = line + CRLF + _fields(headers) + CRLF
    if head or no_body:
        return out
    return out + (chunk(body) + chunk(b"") if chunked else body)


def chunk(data: bytes) -> bytes:
    """One chunk (the last, for empty data, with no trailers)."""
    if not data:
        return b"0" + CRLF + CRLF
    return b"%x" % len(data) + CRLF + data + CRLF
