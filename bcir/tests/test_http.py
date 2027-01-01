"""IF-25: HTTP/1.1 (RFC 9112), sans I/O, on IF-12's grammar. curl, OpenSSL and Python's
http.server are `tools/net/transports.py`'s; these witnesses need nothing outside the tree."""

from __future__ import annotations

import functools
import random

from bcir.frontends.abnf import corpus, native, recognize, sample
from bcir.net import http
from bcir.net.http import HttpError, Limits, Reader


def _status(kind: str, data: bytes, limits: Limits = Limits(), *, expect=None) -> int | str:
    reader = Reader(kind, limits)
    if expect:
        reader.expect(expect)
    try:
        reader.feed(data)
    except HttpError as exc:
        return exc.status
    # a refusal behind messages that were whole is raised by the next call
    return "accepted" if reader.refusal is None else reader.refusal.status


def _request(*lines: bytes, body: bytes = b"") -> bytes:
    return b"\r\n".join(lines) + b"\r\n\r\n" + body


def test_requests_are_framed_as_rfc_9112_section_6_says():
    reader = Reader("request")
    stream = (
        b"\r\n"  # §2.2: an empty line before a request is ignored
        + _request(b"GET /a?b=1 HTTP/1.1", b"Host: x", b"Accept: */*")
        + _request(b"POST /p HTTP/1.1", b"Host: x", b"Content-Length: 5", body=b"hello")
        + _request(b"PUT /c HTTP/1.1", b"Host: x", b"Transfer-Encoding: chunked")
        + b"5;name=value\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: done\r\n\r\n"
        + _request(b"GET / HTTP/1.0")
    )
    messages = []
    for i in range(len(stream)):  # one octet at a time: the reader is incremental
        messages += reader.feed(stream[i : i + 1])
    assert [(m.method, m.target, m.body) for m in messages] == [
        ("GET", b"/a?b=1", b""),
        ("POST", b"/p", b"hello"),
        ("PUT", b"/c", b"hello world"),
        ("GET", b"/", b""),
    ]
    assert messages[0].field("accept") == b"*/*" and messages[2].trailers == [
        ("x-trailer", b"done")
    ]
    assert messages[0].keep_alive and not messages[3].keep_alive  # HTTP/1.0 closes by default
    assert reader.close() == []
    assert Reader("request").feed(_request(b"OPTIONS * HTTP/1.1", b"Host: x"))[0].target == b"*"
    assert (
        Reader("request")
        .feed(_request(b"CONNECT a.example:443 HTTP/1.1", b"Host: a.example:443"))[0]
        .method
        == "CONNECT"
    )
    half = Reader("request")
    half.feed(b"GET / HTTP/1.1\r\nHost")
    try:
        half.close()
    except HttpError as exc:
        assert exc.status == 400
    else:
        raise AssertionError("a request cut by the connection's close was read")


def test_responses_are_framed_by_their_request_and_status():
    reader = Reader("response")
    for method in ("GET", "HEAD", "GET", "GET"):
        reader.expect(method)
    stream = (
        http.response(200, b"OK", [], b"body")
        + http.response(200, b"OK", [], b"ignored", head=True)
        + http.response(204, b"No Content", [], b"")
        + b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n"
    )
    got = reader.feed(stream)
    assert [(m.status, m.body) for m in got] == [
        (200, b"body"),
        (200, b""),
        (204, b""),
        (200, b"abc"),
    ]
    assert got[1].field("content-length") == b"7"  # HEAD: the length of what GET would send
    until = Reader("response")
    until.expect("GET")
    assert until.feed(b"HTTP/1.0 200 OK\r\n\r\npart one, ") == []
    assert until.feed(b"part two") == []
    assert [m.body for m in until.close()] == [b"part one, part two"]
    informational = Reader("response")
    informational.expect("GET")
    assert informational.feed(b"HTTP/1.1 100 Continue\r\n\r\n")[0].status == 100
    # what this side writes, it reads
    request = http.request("POST", b"/x", [("Host", b"a")], b"data")
    assert request == b"POST /x HTTP/1.1\r\nhost: a\r\ncontent-length: 4\r\n\r\ndata"
    chunked = http.request("POST", b"/x", [("Host", b"a")], b"data", chunked=True)
    assert Reader("request").feed(chunked)[0].body == b"data"
    assert http.chunk(b"") == b"0\r\n\r\n" and http.chunk(b"abc") == b"3\r\nabc\r\n"
    for bad in (
        lambda: http.request("GET", b"no target", []),
        lambda: http.response(200, b"OK", [("bad name", b"v")]),
    ):
        try:
            bad()
        except HttpError:
            pass
        else:
            raise AssertionError("this side wrote what it would refuse to read")


def test_how_a_body_is_framed_is_not_the_callers_to_say():
    """RFC 9112 §6.2, §6.3: a length beside a transfer coding, two lengths, or another body's, and two
    readers part the stream in two ways."""

    def answer(status=200, given=(), body=b"", **how) -> bytes:
        return http.response(status, b"R", list(given), body, **how)

    def ask(given=(), body=b"", method="POST", **how) -> bytes:
        return http.request(method, b"/", list(given), body, **how)

    three, four = ("Content-Length", b"3"), ("content-length", b"4")
    coded = ("Transfer-Encoding", b"chunked")
    for write in (answer, ask):
        for more in (
            dict(given=[four], body=b"abc"),
            dict(given=[three, three], body=b"abc"),
            dict(given=[("Content-Length", b"+3")], body=b"abc"),
            dict(given=[three], body=b"abc", chunked=True),
            dict(given=[coded], body=b"abc"),
            dict(given=[coded], body=b"abc", chunked=True),
            *(
                dict(given=[field])
                for field in (
                    ("é", b"v"),
                    ("n", "v"),
                    (b"n", b"v"),
                    ("n",),
                    ("n", b"v", b"w"),
                    5,
                    None,
                    "nv",
                )
            ),
            dict(given=[("n", b"v\r\nm: w")]),
        ):
            assert _raised(lambda w=write, m=more: w(**m)) == 400, more
        one = write([three], b"abc") if write is ask else write(200, [three], b"abc")
        assert one.count(b"content-length: 3\r\n") == one.lower().count(b"content-length") == 1
    assert _raised(lambda: ask(method="G\u00c9T")) == 400
    # what a GET would send is the caller's to know where the body is not given
    for status, how in ((200, {"head": True}), (304, {})):
        assert answer(status, [four], **how).count(b"content-length: 4\r\n") == 1
        for wrong in ([four, four], [("content-length", b"x")]):
            assert _raised(lambda s=status, w=wrong, h=how: answer(s, w, **h)) == 400
    assert _raised(lambda: answer(200, [four], b"abc", head=True)) == 400
    for status in (100, 204):  # RFC 9110 §8.6
        assert _raised(lambda s=status: answer(s, [("content-length", b"0")])) == 400
        assert b"content-length" not in answer(status)


def _raised(write) -> int | None:
    try:
        write()
    except HttpError as exc:
        return exc.status
    return None


def test_every_refusal_names_the_status_a_server_answers_with():
    limits = Limits(line=128, header_block=512, fields=4, body=100, chunk_line=32)
    host = b"Host: x"
    cases = {
        "a bare LF": (b"GET / HTTP/1.1\r\nHost: xy\n\r\n", 400),
        "a bare CR inside a line": (b"GET / HTTP/1.1\r\nHost: x\ry\r\n\r\n", 400),
        "whitespace before a field's colon": (_request(b"GET / HTTP/1.1", b"Host : x"), 400),
        "obsolete line folding": (_request(b"GET / HTTP/1.1", host, b"X: a", b" b"), 400),
        "a field line outside the grammar": (_request(b"GET / HTTP/1.1", host, b"X\x01: a"), 400),
        "no Host": (_request(b"GET / HTTP/1.1"), 400),
        "two Hosts": (_request(b"GET / HTTP/1.1", host, host), 400),
        "a Host that is no host": (_request(b"GET / HTTP/1.1", b"Host: a b"), 400),
        "a Host with a path": (_request(b"GET / HTTP/1.1", b"Host: a/b"), 400),
        "a Host with a user": (_request(b"GET / HTTP/1.1", b"Host: u@x"), 400),
        "a Host whose port is no number": (_request(b"GET / HTTP/1.1", b"Host: x:y"), 400),
        "a transfer coding in HTTP/1.0": (_request(b"POST / HTTP/1.0", b"Transfer-Encoding: chunked") + b"0\r\n\r\n", 400),
        "a request line of two parts": (_request(b"GET /", host), 400),
        "a method that is not a token": (_request(b"G(T / HTTP/1.1", host), 400),
        "an HTTP-version outside the grammar": (_request(b"GET / HTTP/1.10", host), 400),
        "HTTP/2.0": (_request(b"GET / HTTP/2.0", host), 505),
        "a request target of no form": (_request(b"GET a|b HTTP/1.1", host), 400),
        "an asterisk not for OPTIONS": (_request(b"GET * HTTP/1.1", host), 400),
        "an authority form not for CONNECT": (_request(b"CONNECT /x HTTP/1.1", host), 400),
        "Transfer-Encoding with Content-Length": (_request(b"POST / HTTP/1.1", host, b"Content-Length: 1", b"Transfer-Encoding: chunked"), 400),
        "two Content-Lengths": (_request(b"POST / HTTP/1.1", host, b"Content-Length: 1", b"Content-Length: 1"), 400),
        "a Content-Length that is a list": (_request(b"POST / HTTP/1.1", host, b"Content-Length: 1, 1"), 400),
        "a Content-Length that is not a number": (_request(b"POST / HTTP/1.1", host, b"Content-Length: +1"), 400),
        "a request coding other than chunked last": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked, gzip"), 400),
        "a coding this side does not read": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: gzip, chunked"), 501),
        "a chunk size outside the grammar": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked") + b"x\r\n", 400),
        "chunk data not followed by CRLF": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked") + b"1\r\naXY", 400),
        "a target past the bound": (b"GET /" + b"a" * 200 + b" HTTP/1.1\r\n", 414),
        "a method past the bound": (b"G" * 200 + b" / HTTP/1.1\r\n", 501),
        "a field line past the bound": (b"GET / HTTP/1.1\r\nX: " + b"a" * 200, 431),
        "a header block past the bound": (b"GET / HTTP/1.1\r\n" + b"X: " + b"a" * 100 + b"\r\n" + b"Y: " + b"a" * 100 + b"\r\n" + b"Z: " + b"a" * 100 + b"\r\n" + b"W: " + b"a" * 100 + b"\r\n" + b"V: " + b"a" * 100 + b"\r\n", 431),
        "more fields than the bound": (_request(b"GET / HTTP/1.1", host, b"A: 1", b"B: 1", b"C: 1", b"D: 1"), 431),
        "a body past the bound": (_request(b"POST / HTTP/1.1", host, b"Content-Length: 101"), 413),
        "a chunked body past the bound": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked") + b"65\r\n", 413),
        "a chunk size of 16 digits": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked") + b"1" + b"0" * 15 + b"\r\n", 413),
        "trailers past the bound": (_request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked") + b"0\r\n" + (b"T: " + b"t" * 100 + b"\r\n") * 5, 431),
        "more empty lines than the bound before a request": (b"\r\n" * 6 + b"GET / HTTP/1.1\r\n", 400),
    }  # fmt: skip
    for what, (data, status) in cases.items():
        assert _status("request", data, limits) == status, what
    # the block's and the trailers' bounds, with room for the fields
    roomy = Limits(line=128, header_block=300, fields=100)
    fields = b"".join(b"X-%d: " % i + b"v" * 110 + b"\r\n" for i in range(3))
    assert _status("request", b"GET / HTTP/1.1\r\nHost: x\r\n" + fields + b"\r\n", roomy) == 431
    chunked = _request(b"POST / HTTP/1.1", host, b"Transfer-Encoding: chunked") + b"0\r\n"
    assert _status("request", chunked + fields + b"\r\n", roomy) == 431
    try:
        Reader("request").feed(_request(b"GET / HTTP/1.1", host, b"X: a", b"\tb"))
    except HttpError as exc:
        assert "folding" in exc.detail, exc.detail  # named as what it is (RFC 9112 §5.2)
    responses = {
        "a status line outside the grammar": (b"HTTP/1.1 20 OK\r\n\r\n", 400),
        "an empty status line": (b"\r\n", 400),
        "a response body past the bound until close": (
            b"HTTP/1.1 200 OK\r\n\r\n" + b"a" * 101,
            413,
        ),
    }
    for what, (data, status) in responses.items():
        assert _status("response", data, limits, expect="GET") == status, what


def test_a_line_is_held_to_the_rfcs_rule_by_an_automaton_as_by_its_chart():
    """RFC 9110's `field-value` derives one value in very many ways, and a chart of them grows with the cube of it: the
    lines are held to the RFC's own rules by the automata that ABNF-8 makes of them, which say what the chart says."""
    g = corpus.compose(corpus.load_vendored(), corpus.load_manifest(), "rfc9112")
    rng = random.Random(9112)
    assert set(http._rules()) == set(
        "status-line field-line chunk-size chunk-ext HTTP-version method".split()
    )
    for name in http._rules():
        chart, verdicts = recognize.Compiled(g, name), []
        for _ in range(150):
            line = sample.sample(g, name, rng, longest=48)
            if line is None:
                continue
            for octets in (
                line,
                sample.mutate(line, rng, line + b'\r\n\t \0\x7f\x80\xff:;,"\\=a1'),
            ):
                verdicts.append(chart.recognize(octets).accepted)
                assert http._holds(name, octets) is verdicts[-1], (name, octets)
        assert verdicts.count(True) > 100 and verdicts.count(False) > 50, name
    assert http._holds("field-line", b"a: " + b"y z" * 3000)
    assert not http._holds("field-line", b"a: " + b"y z" * 3000 + b"\0")
    assert native.recognize_reference(http._rules()["method"], b"")[0] != native.Status.COMPLETE


def test_the_request_target_is_rfc_3986s():
    syntax = http.request_target_syntax
    assert syntax(b"/a/b?c=%41&d") == {"origin"}
    assert syntax(b"http://[::1]:80/x?y") == {"absolute"}
    assert syntax(b"https://u:p@h.example:8443") == {"absolute"}
    assert syntax(b"http://[v1.fe]/") == {"absolute"}
    assert syntax(b"*") == {"asterisk"}
    assert syntax(b"[::1]:443") == {"authority"}
    assert syntax(b"example.com:443") == {"absolute", "authority"}
    for refused in (b"", b"a b", b"/%4", b"/%zz", b"http://a:b:c/", b"http://a:1:2/", b"http://[1:2:3:4:5:6:7:8:9]/",
                    b"http://[::ffff:256.0.0.1]/", b"1http:x", b"/\xc3\xa9", b"/a#frag", b"[::1]"):  # fmt: skip
        assert not syntax(refused), refused
    form = http.request_target_form
    assert (
        form("GET", b"/") == "origin"
        and form("GET", b"*") is None
        and form("OPTIONS", b"*") == "asterisk"
    )
    assert form("CONNECT", b"a.example:443") == "authority" and form("CONNECT", b"/") is None
    assert form("CONNECT", b":443") is None and form("CONNECT", b"a.example:") is None
    # RFC 9110 §9.3.6 with RFC 9931 §3: a port that is none, or no port of TCP, is rejected
    for port, told in (
        (b"1", "authority"),
        (b"65535", "authority"),
        (b"080", "authority"),
        (b"0", None),
        (b"000", None),
        (b"65536", None),
        (b"99999", None),
        (b"9" * 5000, None),
    ):
        assert form("CONNECT", b"a.example:" + port) == told, port[:8]


def test_a_recipient_keeps_to_what_rfc_9112_asks_beyond_the_grammar():
    """§3.2: a Host is a host and a port, or empty. §3.2.2: the authority of a target in the absolute form goes before the
    Host field. §5.2: a user agent reads a fold in a response as a space, and a server rejects one; §2.2: a line that
    begins with white space before the first field is rejected. §6.3: a 2xx response to CONNECT has no length, whatever
    its fields say, and what follows it is no message."""

    def request(*lines):
        [message] = Reader("request").feed(_request(*lines))
        return message

    for host in (
        b"Host: a.example",
        b"Host: a.example:8080",
        b"Host: [::1]:443",
        b"Host:",
        b"Host: a.example:",
    ):
        assert request(b"GET / HTTP/1.1", host).field("host") == host[5:].strip()
    for lines, told in (
        ((b"GET /x HTTP/1.1", b"Host: a.example"), b"a.example"),
        ((b"GET http://b.example:81/x HTTP/1.1", b"Host: a.example"), b"b.example:81"),
        ((b"GET http://u@b.example/x?y HTTP/1.1", b"Host: a.example"), b"b.example"),
        ((b"CONNECT c.example:443 HTTP/1.1", b"Host: a.example"), b"c.example:443"),
        ((b"OPTIONS * HTTP/1.1", b"Host: a.example"), b"a.example"),
        ((b"GET / HTTP/1.0",), None),
    ):
        assert request(*lines).authority == told, lines

    def response(octets, method="GET"):
        reader = Reader("response")
        reader.expect(method)
        return reader, reader.feed(octets)

    _, [message] = response(b"HTTP/1.1 200 OK\r\nX: a\r\n\t b \r\n  c\r\nContent-Length: 0\r\n\r\n")
    assert message.field("x") == b"a b c" and message.fields("content-length") == [b"0"]
    for folded in (
        b"HTTP/1.1 200 OK\r\n X: a\r\nContent-Length: 0\r\n\r\n",  # before the first field
        b"HTTP/1.1 200 OK\r\nX: a\r\n \x01\r\nContent-Length: 0\r\n\r\n",  # no field content
    ):
        try:
            response(folded)
        except HttpError as exc:
            assert exc.status == 400
        else:
            raise AssertionError(folded)
    tunnelled = (
        b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n\x16\x03\x01"
    )
    reader, [message] = response(tunnelled, "CONNECT")
    assert message.status == 200 and message.body == b"" and reader.tunnel
    assert (
        reader.feed(b"more\r\n\r\n") == [] and bytes(reader.buffer) == b"\x16\x03\x01more\r\n\r\n"
    )
    assert reader.close() == []
    reader, [message] = response(b"HTTP/1.1 403 No\r\nContent-Length: 2\r\n\r\nno", "CONNECT")
    assert message.body == b"no" and not reader.tunnel


def test_what_was_whole_before_a_refusal_is_given_first():
    """RFC 9112 §9.3.2: a server answers its requests in the order they came. The messages that were complete before one
    that is refused are returned; the refusal is raised by the next call, and by every call after it."""
    good = _request(b"GET /first HTTP/1.1", b"Host: h")
    bad = _request(b"POST /second HTTP/1.1", b"Host: h", b"Transfer-Encoding: gzip, chunked")

    def refused(action) -> int:
        try:
            action()
        except HttpError as exc:
            return exc.status
        raise AssertionError("taken")

    for cut in range(len(good) + 1, len(good) + len(bad)):
        reader = Reader("request")
        got = reader.feed((good + bad)[:cut])
        assert [m.target for m in got] == [b"/first"] and reader.refusal is None, cut
        assert refused(functools.partial(reader.feed, (good + bad)[cut:] + good)) == 501, cut
        for again in (
            functools.partial(reader.feed, b""),
            functools.partial(reader.feed, good),
            reader.close,
        ):
            assert refused(again) == 501, cut
    reader = Reader("request")
    got = reader.feed(good + good + bad + good)
    assert [m.target for m in got] == [b"/first"] * 2 and refused(lambda: reader.feed(b"")) == 501
    # with nothing before it, it is raised at once, and kept
    reader = Reader("request")
    assert refused(lambda: reader.feed(bad)) == 501 and refused(reader.close) == 501
    assert reader.refusal.status == 501 and Reader("request").refusal is None


def test_an_interim_response_is_not_its_requests_answer():
    """RFC 9110 §15.2: "A client MUST be able to parse one or more 1xx responses received prior to a final response, even
    if the client does not expect one." The final response is the request's, so it is the one that is read by the
    request's method; a 101 is the end of HTTP/1.1 on the connection (§15.2.2)."""
    hints = b"HTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n"
    go_on = b"HTTP/1.1 100 Continue\r\n\r\n"
    head = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n"
    reader = Reader("response")
    reader.expect("HEAD")
    reader.expect("GET")
    got = reader.feed(hints + go_on + head + hints + head + b"hello")
    assert [(m.status, m.interim, m.body) for m in got] == [
        (103, True, b""),
        (100, True, b""),
        (200, False, b""),
        (103, True, b""),
        (200, False, b"hello"),
    ]
    assert got[0].field("link") == b"</a>"
    # an interim response has no body, whatever it says of one
    reader = Reader("response")
    reader.expect("GET")
    got = reader.feed(b"HTTP/1.1 102 Processing\r\nContent-Length: 5\r\n\r\n" + head + b"hello")
    assert [(m.status, m.body) for m in got] == [(102, b""), (200, b"hello")]
    # their number before one final response is bounded, and the next request has its own
    reader = Reader("response", Limits(interim=2))
    got = reader.feed(hints * 2 + head + b"hello" + hints * 2)
    assert [m.status for m in got] == [103, 103, 200, 103, 103]
    assert _status("response", hints * 3, Limits(interim=2)) == 400
    assert _status("response", hints * 32 + head + b"hello") == "accepted"
    assert _status("response", hints * 33 + head + b"hello") == 400
    # a 101: what follows it is another protocol's
    switch = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: x\r\nConnection: upgrade\r\n\r\n"
    reader = Reader("response")
    reader.expect("GET")
    [message] = reader.feed(switch + b"\x00\x01frames")
    assert message.status == 101 and not message.interim and reader.tunnel and not reader.methods
    assert reader.feed(b"more") == [] and bytes(reader.buffer) == b"\x00\x01framesmore"
    assert reader.close() == []
    # a request is none of this
    [message] = Reader("request").feed(_request(b"GET / HTTP/1.1", b"Host: h"))
    assert not message.interim
