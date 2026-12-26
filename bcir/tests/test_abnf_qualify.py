"""IF-12, ABNF-9: HTTP/1.1, URI, IMF and MIME qualification (docs/BCIR_INTERFACE_PHASE_ROADMAP.md
§3.1; `bcir/frontends/abnf/framing.py`, `tools/abnf/qualify.py`).

* **Framing** -- RFC 9112 §6's body-length decision over RFC 9112's own grammar, strict: every
  request-smuggling case of the corpus below (CL.TE, TE.CL, TE.TE obfuscations, duplicate and
  list Content-Lengths, bare LFs, folds, chunk-size overflows, chunk data off its size, a
  space before the colon) is refused or held incomplete, by name. A pipelined pair is split
  where RFC 9112 says.
* **Independent agreement** -- on every message the framer accepts, Python's `http.client`
  (an implementation that shares nothing with this one) reads the same header fields and,
  for a response, the same dechunked content.
* **The pinned grammars** -- URI (RFC 3986), IMF (RFC 5322) and MIME (RFC 2045) are fetched,
  never vendored; `tools/abnf/qualify.py --sources DIR` qualifies them against `urllib.parse`
  and `email`, and the committed record (`testdata/corpus/QUALIFICATION.json`) is held here to
  its own counts. Offline, the request target's URI rules are a stand-in (`URI_STANDIN`, a
  subset written for framing), so framing runs in CI; with `--sources` the real RFC 3986 rules.
* **Calibration** -- the realizations (ABNF-3's chart and ABNF-8's generated C) are measured
  over the same messages; the record is INDICATIVE (wall time), never a gate.

`tools/testing/faults/abnf-qualify.json` breaks each of these.
"""

from __future__ import annotations

import functools
import http.client
import io
import json
import os

from bcir.frontends.abnf import corpus as C
from bcir.frontends.abnf import framing as F
from bcir.frontends.abnf import grammar as G
from bcir.frontends.abnf import recognize as RC
from bcir.gen.lexer import Status
from bcir.tests import abnf_oracles as O

#: A subset of URI syntax written for the request target of an offline test: not RFC 3986's
#: text (that RFC is fetched by pin, never vendored), and not a URI qualification -- that is
#: `tools/abnf/qualify.py --sources DIR` over the real grammar.
URI_STANDIN = """\
URI-reference = absolute-URI / relative-part [ "?" query ]
absolute-URI  = scheme ":" relative-part [ "?" query ]
scheme        = ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )
relative-part = "//" authority path-abempty / path-absolute / path-empty
path-absolute = "/" [ segment-nz *( "/" segment ) ]
path-empty    = 0pchar
segment-nz    = 1*pchar
authority     = host [ ":" port ]
host          = 1*( unreserved / pct-encoded / sub-delims )
port          = *DIGIT
path-abempty  = *( "/" segment )
segment       = *pchar
query         = *( pchar / "/" / "?" )
pchar         = unreserved / pct-encoded / sub-delims / ":" / "@"
unreserved    = ALPHA / DIGIT / "-" / "." / "_" / "~"
pct-encoded   = "%" HEXDIG HEXDIG
sub-delims    = "!" / "$" / "&" / "'" / "(" / ")" / "*" / "+" / "," / ";" / "="
"""

#: The request-smuggling corpus: (name, role, message, verdict, a fragment of the reason).
#: Each is a published class (RFC 9112 §11.2 and the HTTP request smuggling literature);
#: the octets are written here.
SMUGGLING = (
    (
        "CL.TE",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 13\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\nSMUGGLED",
        "refused",
        "Transfer-Encoding and Content-Length together",
    ),
    (
        "TE.CL",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n8\r\nSMUGGLED\r\n0\r\n\r\n",
        "refused",
        "Transfer-Encoding and Content-Length together",
    ),
    (
        "TE.TE xchunked",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: xchunked\r\n\r\n0\r\n\r\n",
        "refused",
        "does not end in chunked",
    ),
    (
        "TE.TE chunked then identity",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked, identity\r\n\r\n0\r\n\r\n",
        "refused",
        "does not end in chunked",
    ),
    (
        "TE.TE chunked twice",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        "refused",
        "chunked applied twice",
    ),
    (
        "space before the colon",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding : chunked\r\n\r\n0\r\n\r\n",
        "refused",
        "not RFC 9112's message head",
    ),
    (
        "obs-fold continuing Transfer-Encoding",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding:\r\n chunked\r\n\r\n0\r\n\r\n",
        "refused",
        "obs-fold",
    ),
    (
        "bare LF line ends",
        "request",
        b"POST / HTTP/1.1\nHost: a\nContent-Length: 0\n\n",
        "refused",
        "bare LF",
    ),
    (
        "vertical tab in Transfer-Encoding",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: \x0bchunked\r\n\r\n0\r\n\r\n",
        "refused",
        "not RFC 9112's message head",
    ),
    (
        "two Content-Lengths that differ",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd",
        "refused",
        "not one value",
    ),
    (
        "two Content-Lengths that agree",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc",
        "refused",
        "not one value",
    ),
    (
        "a Content-Length list",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 3, 3\r\n\r\nabc",
        "refused",
        "not one value",
    ),
    (
        "a signed Content-Length",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: +3\r\n\r\nabc",
        "refused",
        "is not 1*DIGIT",
    ),
    (
        "a negative Content-Length",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: -1\r\n\r\n",
        "refused",
        "is not 1*DIGIT",
    ),
    (
        "a chunk-size that overflows 64 bits",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n10000000000000000\r\nx\r\n0\r\n\r\n",
        "refused",
        "more than 16 hex digits",
    ),
    (
        "a 0x chunk-size",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0x5\r\nhello\r\n0\r\n\r\n",
        "refused",
        "not a chunk-ext",
    ),
    (
        "chunk data longer than its size",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nhello\r\n0\r\n\r\n",
        "refused",
        "not chunk-size (3) octets",
    ),
    (
        "a chunk line ending in a bare LF",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\nhello\r\n0\r\n\r\n",
        "refused",
        "bare LF",
    ),
    (
        "a chunked body missing its final CRLF",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n",
        "incomplete",
        "trailer section has not ended",
    ),
    (
        "a body shorter than its Content-Length",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 10\r\n\r\nabc",
        "incomplete",
        "has not all arrived",
    ),
    (
        "a request whose transfer coding is gzip alone",
        "request",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip\r\n\r\nxxxx",
        "refused",
        "does not end in chunked",
    ),
)

#: Messages the framer accepts: (name, role, method, message, content, consumed).
ACCEPTED = (
    (
        "a GET with no body",
        "request",
        "",
        b"GET /a/b?c=d HTTP/1.1\r\nHost: example.org\r\nAccept: */*\r\n\r\n",
        b"",
        None,
    ),
    (
        "a POST with a Content-Length",
        "request",
        "",
        b"POST /submit HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\n\r\nhello",
        b"hello",
        None,
    ),
    (
        "a chunked POST with an extension and a trailer",
        "request",
        "",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip, chunked\r\n\r\n"
        b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Sum: 1\r\n\r\n",
        b"hello world",
        None,
    ),
    (
        "a response with a Content-Length",
        "response",
        "GET",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\nhi",
        b"hi",
        None,
    ),
    (
        "a chunked response",
        "response",
        "GET",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
        b"abc",
        None,
    ),
    (
        "a 204 response has no body",
        "response",
        "GET",
        b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n",
        b"",
        None,
    ),
    (
        "a response to HEAD has no body",
        "response",
        "HEAD",
        b"HTTP/1.1 200 OK\r\nContent-Length: 1234\r\n\r\n",
        b"",
        None,
    ),
    (
        "a response with neither runs to the end",
        "response",
        "GET",
        b"HTTP/1.1 200 OK\r\nServer: x\r\n\r\nall of this",
        b"all of this",
        None,
    ),
    (
        "a pipelined request is split at its end",
        "request",
        "",
        b"GET /1 HTTP/1.1\r\nHost: a\r\n\r\nGET /2 HTTP/1.1\r\nHost: a\r\n\r\n",
        b"",
        28,
    ),
    (
        "OWS around a field value",
        "request",
        "",
        b"GET / HTTP/1.1\r\nHost:\t a \r\nContent-Length:  0\r\n\r\n",
        b"",
        None,
    ),
)


@functools.lru_cache(maxsize=1)
def _framer() -> F.Framer:
    texts = dict(C.load_vendored())
    texts["rfc3986"] = URI_STANDIN  # offline: the stand-in, never RFC 3986's text
    return F.Framer(C.compose(texts, C.load_manifest(), "rfc9112"))


def test_every_smuggling_case_is_refused_or_incomplete_by_name():
    framer = _framer()
    for name, role, message, verdict, fragment in SMUGGLING:
        f = framer.frame(message, role=role)
        assert f.verdict == verdict and fragment in f.reason, (name, f.verdict, f.reason)


def test_accepted_messages_are_framed_where_rfc_9112_says():
    framer = _framer()
    for name, role, method, message, content, consumed in ACCEPTED:
        f = framer.frame(message, role=role, request_method=method)
        assert f.complete, (name, f.reason)
        assert f.content == content, (name, f.content)
        assert f.consumed == (consumed if consumed is not None else len(message)), (
            name,
            f.consumed,
        )
    pair = ACCEPTED[8][3]
    first = framer.frame(pair)
    second = framer.frame(pair[first.consumed :])
    assert second.complete and second.start[1] == "/2"


def _http_client_headers(head: bytes) -> list:
    line_end = head.index(b"\r\n") + 2
    parsed = http.client.parse_headers(io.BytesIO(head[line_end:]))
    return [(k.lower(), v.strip(" \t")) for k, v in parsed.items()]


class _Sock:
    def __init__(self, data: bytes):
        self.data = data

    def makefile(self, *_a, **_k):
        return io.BytesIO(self.data)


def test_http_client_reads_the_same_fields_and_content_on_every_accepted_message():
    framer = _framer()
    for name, role, method, message, content, consumed in ACCEPTED:
        f = framer.frame(message, role=role, request_method=method)
        mine = [(n, v.strip(" \t")) for n, v in f.fields]
        assert mine == _http_client_headers(message[: f.head]), name
        if role == "response":
            r = http.client.HTTPResponse(_Sock(message[: f.consumed]), method=method or "GET")
            r.begin()
            body = r.read()
            assert body == f.content, (name, body, f.content)


def test_the_qualification_record_holds_its_counts():
    path = os.path.join(C.CORPUS_DIR, "QUALIFICATION.json")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["schema"] == "bcir.abnf.qualification/1"
    rows = doc["rows"]
    assert {r["grammar"] for r in rows} >= {"rfc3986", "rfc5322", "rfc2045", "rfc9112"}
    for r in rows:
        assert r["checked"] >= 50 and r["agreed"] == r["checked"], r
        assert r["comparator"] and r["root"]
    cal = doc["calibration"]
    assert cal["class"] == "wall" and cal["status"] == "INDICATIVE"
    assert all(row["octets"] > 0 for row in cal["rows"])


def test_the_restated_field_value_is_rfc_9110s_language_with_one_derivation():
    http = C.compose(C.load_vendored(), C.load_manifest(), "rfc9110")
    theirs = RC.Compiled(http, "field-value")
    mine = RC.Compiled(G.resolve(F.HEAD_COMMON, imports=(http,)), "field-value")
    ambiguous = 0
    for s in O.strings(b"a \t\x80", 5):
        r1, r2 = theirs.recognize(s), mine.recognize(s)
        assert r1.accepted == r2.accepted, s  # one language
        if r2.accepted:
            assert r2.status == Status.COMPLETE, s  # one derivation
            ambiguous += r1.status == Status.AMBIGUOUS
    assert ambiguous > 100  # RFC 9110's own spelling is ambiguous: the restatement is needed


def test_the_request_target_form_follows_the_method():
    framer = _framer()
    head = b"%s %s HTTP/1.1\r\nHost: e.org\r\n\r\n"
    for method, target, ok in (
        (b"CONNECT", b"e.org:443", True),
        (b"GET", b"e.org:443", False),
        (b"OPTIONS", b"*", True),
        (b"GET", b"*", False),
        (b"GET", b"http://e.org/p?q", True),
        (b"CONNECT", b"/p", False),
    ):
        f = framer.frame(head % (method, target))
        assert f.complete == ok, (method, target, f.reason)
        if ok:
            assert f.start == (method.decode(), target.decode(), "HTTP/1.1")


def test_any_tree_gives_one_derivation_of_an_ambiguous_input():
    c = RC.compile_grammar('s = *"a" *"a"\n', "s")
    r = c.recognize(b"aa", tree="any")
    assert r.status == Status.AMBIGUOUS and r.derivations == 3 and r.tree is not None
    assert (r.tree.begin, r.tree.end) == (0, 2)
    assert c.recognize(b"aa", tree=True).tree is None  # only on request
