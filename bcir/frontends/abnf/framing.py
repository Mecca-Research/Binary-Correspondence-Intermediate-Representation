"""ABNF-9: HTTP/1.1 message framing (RFC 9112 §6) over the grammar's match, and its refusals.

A grammar match is V_grammar and nothing more. Where an HTTP/1.1 message ends is not grammar: it is
RFC 9112 §6.3's decision, made from the header fields, and the place request smuggling lives
(RFC 9112 §11.2). Two parsers that frame one message differently disagree about where the next
request starts. So framing is its own check, after the grammar and before anything reads the
body, and it is strict: every case RFC 9112 calls an error, or allows a recipient to treat as one,
is refused here, by name.

`frame(data, role=...)` reads one message from the start of `data`:

1. the head (`start-line CRLF *( field-line CRLF ) CRLF`) is recognized by RFC 9112's own grammar
   (ABNF-3, through `head_grammar`), with one derivation, and its field lines are read from the
   match;
2. an `obs-fold` is refused (§5.2 lets a server refuse it, and a smuggling vector is a fold the
   two parsers read differently);
3. the body length is §6.3's: no body for a response to HEAD, a 1xx, 204 or 304 status;
   `Transfer-Encoding` with `Content-Length` refused (§6.1, §6.3 item 3: "ought to be handled as
   an error"); a request whose transfer coding does not end in `chunked` refused (item 4);
   `chunked` read by its own framing; a `Content-Length` that is not one decimal value refused
   (item 5: a list is refused even when its members agree, the strict choice item 5 permits); a
   request with neither has no body (item 6); a response with neither runs to the end (item 8);
4. a chunked body is read chunk by chunk: `chunk-size` in hex, at most 16 digits, each chunk's
   data exactly that many octets followed by CRLF, the last chunk, the trailer section, the final
   CRLF.

The verdict is `Frame`: `complete` with the head's length, the body's span, the content (dechunked)
and the octets the message took; `incomplete` when more input could finish it (NEED_INPUT); or
`refused` with the RFC clause. `consumed` is the octets the message took: what follows is the
next message, which a server reads only after this one is complete.
"""

from __future__ import annotations

from dataclasses import dataclass

from bcir.gen.lexer import Status

from . import grammar as G
from . import native
from . import recognize as RC

MAX_HEAD = 1 << 16
MAX_FIELDS = 256
MAX_CHUNK_DIGITS = 16

#: The head of a message, over RFC 9112's rules (its collected ABNF names no such rule).
#:
#: * RFC 9110's `field-value = *field-content` is ambiguous -- field-contents concatenate with
#:   nothing between them, so `example.org` has many derivations -- and framing reads one, so the
#:   head states `field-value` as the same language written unambiguously (empty, or a
#:   field-vchar and then runs of optional white space each ending in a field-vchar;
#:   `bcir/tests/test_abnf_qualify.py` holds the two to one language), and `field-line` over it
#:   as RFC 9112 §5 writes it.
#: * RFC 9112's `request-target` is ambiguous too: `e.org:443` is an authority-form and, `e.org`
#:   being a valid scheme, an absolute-form. RFC 9112 §3.2 settles it by the method -- the
#:   authority-form is CONNECT's alone, the asterisk-form OPTIONS's -- so the request head states
#:   `request-line` over the form the method admits.
HEAD_COMMON = """\
field-line   = field-name ":" OWS field-value OWS
field-value  = [ field-vchar *( *( SP / HTAB ) field-vchar ) ]
"""
_HEADS = {
    "response": "message-head = status-line CRLF *( field-line CRLF ) CRLF\n",
    "connect": "message-head = request-line CRLF *( field-line CRLF ) CRLF\n"
    "request-line = method SP authority-form SP HTTP-version\n",
    "options": "message-head = request-line CRLF *( field-line CRLF ) CRLF\n"
    "request-line = method SP ( origin-form / absolute-form / asterisk-form ) SP HTTP-version\n",
    "other": "message-head = request-line CRLF *( field-line CRLF ) CRLF\n"
    "request-line = method SP ( origin-form / absolute-form ) SP HTTP-version\n",
}


@dataclass(frozen=True)
class Frame:
    verdict: str  # "complete", "incomplete" or "refused"
    reason: str = ""
    head: int = 0  # octets of the head, its final CRLF included
    fields: tuple = ()  # (name lower-cased, value) in order
    body: tuple = (0, 0)  # the body's octets in the message: [begin, end)
    content: bytes = b""  # the content, dechunked
    consumed: int = 0
    start: tuple = ()  # the start line's parts: (method, target, version) or (version, code, reason)

    @property
    def complete(self) -> bool:
        return self.verdict == "complete"


def head_grammar(http: G.Grammar, kind: str) -> G.Grammar:
    """RFC 9112's grammar with the message head of `kind` (response, connect, options, other)
    as a rule of its own."""
    return G.resolve(_HEADS[kind] + HEAD_COMMON, imports=(http,))


class Framer:
    """RFC 9112's framing over a composed RFC 9112 grammar, compiled once."""

    def __init__(self, http: G.Grammar):
        self.heads = {k: RC.Compiled(head_grammar(http, k), "message-head") for k in _HEADS}
        # no tree is asked of these two, so ABNF-8's automata read them: RFC 9110's own
        # `field-value` costs a chart of its derivations the cube of its length
        self.chunk_ext = native.Plan(http, "chunk-ext")
        self.field_line = native.Plan(http, "field-line")

    def frame(self, data: bytes, *, role: str = "request", request_method: str = "") -> Frame:
        if role not in ("request", "response"):
            raise ValueError("role is request or response")
        first = data.find(b"\r\n")
        if first >= 0 and data[first + 2 : first + 3] in (b" ", b"\t"):
            return Frame("refused", "white space before the first field line (RFC 9112 §2.2)")
        end = data.find(b"\r\n\r\n", 0, MAX_HEAD + 4)
        if end < 0:
            if len(data) > MAX_HEAD:
                return Frame("refused", f"a head past {MAX_HEAD} octets")
            bare = data.find(b"\n\n")
            if bare >= 0 or (b"\n" in data and b"\r\n" not in data):
                return Frame("refused", "a line ends in a bare LF (RFC 9112 §2.2: CRLF)")
            return Frame("incomplete", "the head has not ended")
        head_len = end + 4
        if b"\r\n " in data[:head_len] or b"\r\n\t" in data[:head_len]:
            return Frame(
                "refused", "an obs-fold (RFC 9112 §5.2: a server may refuse it; it is refused here)"
            )
        if role == "response":
            kind = "response"
        else:
            method = data[: data.find(b" ")]
            kind = {b"CONNECT": "connect", b"OPTIONS": "options"}.get(method, "other")
        r = self.heads[kind].recognize(data[:head_len], tree=True)
        if r.status == Status.AMBIGUOUS:
            return Frame("refused", f"the head has {r.derivations} derivations")
        if r.status != Status.COMPLETE:
            return Frame("refused", f"the head is not RFC 9112's message head (octet {r.offset})")
        fields, start = _read_head(r.tree, data)
        if len(fields) > MAX_FIELDS:
            return Frame("refused", f"more than {MAX_FIELDS} field lines")
        te = [v for n, v in fields if n == "transfer-encoding"]
        cl = [v for n, v in fields if n == "content-length"]
        status = int(start[1]) if role == "response" else 0
        if role == "response" and (
            request_method.upper() == "HEAD" or 100 <= status < 200 or status in (204, 304)
        ):
            return Frame(
                "complete", "", head_len, tuple(fields), (head_len, head_len), b"", head_len, start
            )
        if te and cl:
            return Frame(
                "refused",
                "Transfer-Encoding and Content-Length together (RFC 9112 §6.1, §6.3 item 3: a "
                "request-smuggling signature, handled as an error)",
            )
        if te:
            codings = [c.strip().lower() for v in te for c in v.split(",") if c.strip()]
            if not codings:
                return Frame("refused", "an empty Transfer-Encoding")
            if codings[-1] != "chunked":
                if role == "request":
                    return Frame(
                        "refused",
                        "a request whose transfer coding does not end in chunked (RFC 9112 §6.3 item 4)",
                    )
                return Frame(
                    "complete",
                    "",
                    head_len,
                    tuple(fields),
                    (head_len, len(data)),
                    data[head_len:],
                    len(data),
                    start,
                )
            if codings.count("chunked") > 1:
                return Frame("refused", "chunked applied twice (RFC 9112 §7: once only)")
            return _chunked(data, head_len, tuple(fields), start, self)
        if cl:
            if len(cl) > 1 or "," in cl[0]:
                return Frame(
                    "refused",
                    "a Content-Length that is not one value (RFC 9112 §6.3 item 5; a list is refused "
                    "even when its members agree)",
                )
            text = cl[0].strip()
            if not text or not text.isascii() or not text.isdigit() or len(text) > 18:
                return Frame(
                    "refused", f"Content-Length {text!r:.80} is not 1*DIGIT (RFC 9110 §8.6)"
                )
            n = int(text)
            if len(data) < head_len + n:
                return Frame("incomplete", "the body has not all arrived")
            return Frame(
                "complete",
                "",
                head_len,
                tuple(fields),
                (head_len, head_len + n),
                data[head_len : head_len + n],
                head_len + n,
                start,
            )
        if role == "request":
            return Frame(
                "complete", "", head_len, tuple(fields), (head_len, head_len), b"", head_len, start
            )
        return Frame(
            "complete",
            "",
            head_len,
            tuple(fields),
            (head_len, len(data)),
            data[head_len:],
            len(data),
            start,
        )


def _walk(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def _read_head(tree: RC.Node, data: bytes):
    fields = []
    start = ()
    for n in _walk(tree):
        rule = n.rule.lower()
        if rule == "field-line":
            name = value = None
            for c in n.children:
                cr = c.rule.lower()
                if cr == "field-name":
                    name = data[c.begin : c.end].decode("latin-1").lower()
                elif cr == "field-value":
                    value = data[c.begin : c.end].decode("latin-1")
            fields.append((name, value or ""))
        elif rule == "request-line":
            parts = [
                data[c.begin : c.end].decode("latin-1")
                for c in n.children
                if c.rule.lower()
                in (
                    "method",
                    "origin-form",
                    "absolute-form",
                    "authority-form",
                    "asterisk-form",
                    "http-version",
                )
            ]
            start = tuple(parts)
        elif rule == "status-line":
            parts = [
                data[c.begin : c.end].decode("latin-1")
                for c in n.children
                if c.rule.lower() in ("http-version", "status-code", "reason-phrase")
            ]
            start = tuple(parts)
    return fields, start


_HEX = b"0123456789abcdefABCDEF"


def _in(rule: native.Plan, octets: bytes) -> bool:
    return native.recognize_reference(rule, octets)[0] == Status.COMPLETE


def _chunked(data: bytes, at: int, fields: tuple, start: tuple, framer) -> Frame:
    """RFC 9112 §7.1: chunks, the last chunk, the trailer section and the final CRLF -- each
    chunk-ext and each trailer field line recognized by RFC 9112's own rule."""
    content = bytearray()
    i = at
    while True:
        j = i
        while j < len(data) and data[j] in _HEX:
            j += 1
        if j == i:
            if j >= len(data):
                return Frame("incomplete", "a chunk size has not arrived")
            return Frame("refused", f"a chunk does not begin with a hex chunk-size (octet {i})")
        if j - i > MAX_CHUNK_DIGITS:
            return Frame("refused", f"a chunk-size of more than {MAX_CHUNK_DIGITS} hex digits")
        size = int(data[i:j], 16)
        line = data.find(b"\r\n", j)
        if line < 0:
            if b"\n" in data[j:]:
                return Frame("refused", "a chunk line ends in a bare LF (RFC 9112 §7.1: CRLF)")
            return Frame("incomplete", "a chunk line has not ended")
        if b"\n" in data[j:line] or b"\r" in data[j:line]:
            return Frame("refused", "a chunk line ends in a bare LF or CR (RFC 9112 §7.1: CRLF)")
        if not _in(framer.chunk_ext, data[j:line]):
            return Frame(
                "refused", f"octets after the chunk-size that are not a chunk-ext (octet {j})"
            )
        i = line + 2
        if size == 0:
            break
        if len(data) < i + size + 2:
            return Frame("incomplete", "a chunk's data has not all arrived")
        content += data[i : i + size]
        if data[i + size : i + size + 2] != b"\r\n":
            return Frame(
                "refused",
                f"a chunk's data is not chunk-size ({size}) octets followed by CRLF (RFC 9112 §7.1)",
            )
        i = i + size + 2
    while True:  # the trailer section, then CRLF
        line = data.find(b"\r\n", i)
        if line < 0:
            return Frame("incomplete", "the trailer section has not ended")
        if line == i:
            i += 2
            break
        if not _in(framer.field_line, data[i:line]):
            return Frame("refused", f"a trailer line that is not a field-line (octet {i})")
        i = line + 2
    return Frame("complete", "", at, fields, (at, i), bytes(content), i, start)


__all__ = ["Frame", "Framer", "HEAD_COMMON", "head_grammar"]
