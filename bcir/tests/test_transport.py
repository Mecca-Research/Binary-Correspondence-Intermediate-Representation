"""IF-25: the hosted transports over loopback: HTTP/1.1 served and asked for, over TCP and over
IF-23's TLS 1.3 (on `test_tls`'s labeled test double, so nothing outside the tree is needed),
split I/O, deadlines, resets, UDP and io_uring."""

from __future__ import annotations

import functools
import os
import socket
import struct
import threading
import time

from bcir.hosted.net import transport, uring
from bcir.net import http
from bcir.tls import engine

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _listener():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(2)
    sock.settimeout(10)
    return sock, sock.getsockname()[1]


def _serve(handler, *, tls=None, timeout=5.0, limits=http.Limits()):
    sock, port = _listener()
    record: list = []

    def run() -> None:
        try:
            conn, _ = sock.accept()
            stream = transport.Stream(conn, timeout)
            if tls is not None:
                stream = transport.TlsStream.server(stream, tls)
            record.append(transport.serve_http(stream, handler, limits=limits))
        except Exception as exc:  # noqa: BLE001 -- the test reads it from the record
            record.append({"error": repr(exc)})
        finally:
            sock.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return port, thread, record


def _echo(message):
    return 200, b"OK", [], message.method.encode() + b" " + message.target + b" " + message.body


def test_http_is_served_and_asked_for_over_tcp_and_tls():
    port, thread, record = _serve(_echo)
    stream = transport.Stream.connect("127.0.0.1", port, 5)
    got = transport.exchange(
        stream,
        [
            ("GET", b"/a", [("host", b"h")], b""),
            ("POST", b"/b", [("host", b"h")], b"body"),
            ("HEAD", b"/c", [("host", b"h"), ("connection", b"close")], b""),
        ],
    )
    stream.close()
    thread.join(10)
    assert [(m.status, m.body) for m in got] == [
        (200, b"GET /a "),
        (200, b"POST /b body"),
        (200, b""),
    ]
    assert record == [{"served": 3, "ended": "close asked"}]
    # a response to HEAD carries the length GET's would have, and no body
    port, thread, record = _serve(_echo)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        c.send(b"HEAD /h HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n")
        reply = b""
        while data := c.recv(4096):
            reply += data
    thread.join(10)
    assert reply.endswith(b"content-length: 8\r\n\r\n") and b"connection: close" in reply, reply
    # over IF-23's TLS 1.3
    from bcir.tests import test_tls

    p = test_tls._Double()
    port, thread, record = _serve(_echo, tls=test_tls._server_config(p))
    stream = transport.Stream.connect("127.0.0.1", port, 5)
    secured = transport.TlsStream.client(stream, test_tls._client(p).config)
    got = transport.exchange(secured, [("GET", b"/secure", [("host", b"server.example")], b"")])
    secured.close()
    thread.join(10)
    assert got[0].body == b"GET /secure " and record[0]["served"] == 1, record
    assert isinstance(secured.conn, engine.Client) and secured.conn.handshake_done


def test_split_io_deadlines_and_resets_are_each_a_structured_ending():
    # a request written one octet at a time
    port, thread, record = _serve(_echo)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        for octet in b"GET /slow HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n":
            c.send(bytes([octet]))
        reply = b""
        while data := c.recv(4096):
            reply += data
    thread.join(10)
    assert reply.endswith(b"GET /slow ") and record == [{"served": 1, "ended": "close asked"}]
    # a client that stalls: the server's deadline
    port, thread, record = _serve(_echo, timeout=0.3)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        c.send(b"GET / HTTP/1.1\r\nHo")
        thread.join(10)
    assert record == [{"served": 0, "ended": "timeout"}]
    # a client that resets
    port, thread, record = _serve(_echo)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        c.send(b"GET / HTTP/1.1\r\nHo")
        c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        time.sleep(0.05)
    thread.join(10)
    assert record == [{"served": 0, "ended": "reset"}]
    # a request the reader refuses is answered with its status, and the connection closed
    port, thread, record = _serve(_echo)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        c.send(b"GET / HTTP/1.1\r\n\r\n")
        reply = c.recv(4096)
    thread.join(10)
    assert reply.startswith(b"HTTP/1.1 400 Bad Request\r\n") and record == [
        {"served": 0, "ended": "refused 400"}
    ]
    # the client's side: a server that closes without answering is an error, not an answer
    sock, port = _listener()

    def hang_up() -> None:
        conn, _ = sock.accept()
        conn.recv(4096)
        conn.close()

    closer = threading.Thread(target=hang_up, daemon=True)
    closer.start()
    stream = transport.Stream.connect("127.0.0.1", port, 5)
    try:
        transport.exchange(stream, [("GET", b"/", [("host", b"h")], b"")])
    except (transport.TransportError, http.HttpError):
        pass
    else:
        raise AssertionError("a server that answered nothing was read as an answer")
    stream.close()
    closer.join(10)
    sock.close()
    # a server that never answers is a Timeout, a closed port an error
    sock, port = _listener()
    stream = transport.Stream.connect("127.0.0.1", port, 0.3)
    try:
        transport.exchange(stream, [("GET", b"/", [("host", b"h")], b"")])
    except transport.Timeout:
        pass
    else:
        raise AssertionError("a server that never answered was answered")
    stream.close()
    conn, _ = sock.accept()
    conn.close()
    sock.close()
    try:
        transport.Stream.connect("127.0.0.1", port, 1)
    except transport.TransportError:
        pass
    else:
        raise AssertionError("a connection to a closed port was made")


def _raised(kind, action):
    try:
        action()
    except kind as exc:
        return exc
    raise AssertionError(f"no {kind.__name__}")


def _pair(talk):
    """What a TLS client's stream does with a server that runs `talk(its stream)` after the handshake."""
    from bcir.tests import test_tls

    double = test_tls._Double()
    # not in the thread, since the two sides share the certificates that the tests make once
    config = test_tls._server_config(double)
    sock, port = _listener()

    def run() -> None:
        conn, _ = sock.accept()
        try:
            talk(transport.TlsStream.server(transport.Stream(conn, 5), config))
        finally:
            conn.close()
            sock.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    stream = transport.Stream.connect("127.0.0.1", port, 5)
    return transport.TlsStream.client(stream, test_tls._client(double).config), thread


class _Gone:
    """A transport that has some octets still to read, and takes none."""

    def __init__(self, octets: bytes) -> None:
        self.octets = octets

    def read(self) -> bytes:
        out, self.octets = self.octets, b""
        return out

    def write(self, data: bytes) -> None:
        if data:
            raise transport.PeerReset("gone")


def test_a_tls_connection_ends_as_its_peer_says():
    """RFC 9846 §6.1, RFC 9112 §9.8: only a close_notify is the end of the data. A transport that ends without one is
    `Truncated` and an error alert `PeerAlert`, each after what came before it."""
    body = b"HTTP/1.1 200 OK\r\n\r\npart"  # its length is where the connection ends

    def told(stream) -> None:
        stream.write(body)
        stream.close()

    def cut(stream) -> None:
        stream.write(body)
        stream.stream.close()

    def alert(stream) -> None:
        stream.write(body)
        stream.conn._send_alert("internal_error")
        stream.stream.write(stream.conn.data_to_send())
        stream.stream.close()

    ask = [("GET", b"/", [("host", b"h")], b"")]
    for talk, kind in ((told, None), (cut, transport.Truncated), (alert, transport.PeerAlert)):

        def answer(stream, talk=talk) -> None:
            stream.read()  # a socket that is closed with a request unread resets the connection
            talk(stream)

        c, thread = _pair(answer)
        if kind is None:
            assert [m.body for m in transport.exchange(c, ask)] == [b"part"]
        else:
            assert isinstance(
                _raised(kind, lambda c=c: transport.exchange(c, ask)), transport.Ended
            )
        thread.join(10)
        c.close()
        c, thread = _pair(talk)
        thread.join(10)
        came = b""
        while len(came) < len(body):
            came += c.read(7)
        assert came == body
        for _ in range(2):  # and the same each time it is asked
            assert c.read() == b"" if kind is None else _raised(kind, c.read)
        if kind is transport.PeerAlert:
            assert "internal_error" in str(_raised(kind, lambda c=c: c.write(b"x")))
        c.close()

    # a peer that ends its own direction, with a close_notify or without one, still reads
    for said in (True, False):
        heard: list = []

        def half(stream, said=said, heard=heard) -> None:
            if said:
                stream.conn.close()
                stream.stream.write(stream.conn.data_to_send())
            stream.stream.sock.shutdown(socket.SHUT_WR)
            heard.append(stream.read())

        c, thread = _pair(half)
        assert c.read() == b"" if said else _raised(transport.Truncated, c.read)
        c.write(b"still here")
        thread.join(10)
        assert heard == [b"still here"]
        c.close()

    # a refusal is told as itself, though the transport takes its alert no more
    from bcir.tests import test_tls

    double = test_tls._Double()
    gone = _Gone(b"\x16\x03\x01\xff\xff")
    stream = transport.TlsStream(gone, engine.Server(test_tls._server_config(double)))
    assert _raised(engine.TlsError, stream.read).alert == "record_overflow"

    # the server's record of a client that has gone
    get = b"GET / HTTP/1.1\r\nHost: h\r\n\r\n"

    def bad(client) -> None:
        client.stream.write(b"\x17\x03\x03\x00\x20" + bytes(32))

    def last_word(client) -> None:
        client.conn._send_alert("internal_error")
        client.stream.write(client.conn.data_to_send())

    for end, ended in (
        (lambda client: client.conn.close(), "closed"),
        (lambda client: None, "truncated"),
        (last_word, "alert"),
        (bad, "refused bad_record_mac"),
    ):
        port, thread, record = _serve(_echo, tls=test_tls._server_config(double))
        stream = transport.Stream.connect("127.0.0.1", port, 5)
        client = transport.TlsStream.client(stream, test_tls._client(double).config)
        client.write(get)
        assert client.read().startswith(b"HTTP/1.1 200 OK\r\n")
        end(client)
        client.stream.write(client.conn.data_to_send())
        client.stream.sock.shutdown(socket.SHUT_WR)
        thread.join(10)
        client.stream.close()
        assert record == [{"served": 1, "ended": ended}]
    # one that goes within the handshake
    for tls_octets, said in (
        (b"\x16\x03\x01\x00", "Truncated"),
        (b"\x16\x03\x01\xff\xff", "record_overflow"),
    ):
        port, thread, record = _serve(_echo, tls=test_tls._server_config(double))
        with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
            raw.send(tls_octets)
            raw.shutdown(socket.SHUT_WR)
            thread.join(10)
        assert len(record) == 1 and said in record[0]["error"], record


def test_a_tls_stream_keeps_no_data_that_it_has_handed_on():
    """What is read is gone from the stream, and of what else happens the newest events are kept."""
    size = 1 << 20

    def talk(stream) -> None:
        for _ in range(stream.EVENTS + 6):
            stream.conn.key_update(False)
        stream.write(bytes(size))
        stream.close()

    c, thread = _pair(talk)
    got = 0
    while data := c.read(1 << 16):
        got += len(data)
    thread.join(10)
    c.close()
    assert got == size and not c.plain
    kinds = {type(event).__name__ for event in c.events}
    assert len(c.events) == c.EVENTS and kinds == {"KeyUpdated", "Closed"}


class _Script:
    """A transport that gives what it was given, a piece a read (an error is raised), and keeps what is written. One
    that is `eager` answers while it is written to: each write with a reader hands it the next piece."""

    def __init__(self, *pieces, eager: bool = False) -> None:
        self.pieces, self.written, self.eager = list(pieces), bytearray(), eager

    def read(self) -> bytes:
        piece = self.pieces.pop(0) if self.pieces else b""
        if isinstance(piece, Exception):
            raise piece
        return piece

    def write(self, data: bytes, reading=None) -> None:
        self.written += data
        if self.eager and reading is not None and self.pieces:
            self.written += reading(self.read()) or b""

    def close(self) -> None:
        pass


def _get(target: bytes, *more: bytes) -> bytes:
    return b"\r\n".join((b"GET " + target + b" HTTP/1.1", b"Host: h", *more)) + b"\r\n\r\n"


_OK = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
_ASK = ("GET", b"/", [("host", b"h")], b"")


def test_the_requests_before_a_refused_one_have_their_answers():
    """RFC 9112 §9.3.2: "A server ... MUST send the corresponding responses in the same order that the requests were
    received". A request that is refused ends the connection behind the answers to those before it, however the
    transport cut them; and the record says what ended it."""
    bad = b"POST /second HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: gzip, chunked\r\n\r\n"
    for pieces in (
        (_get(b"/first") + bad,),
        (_get(b"/first"), bad),
        (_get(b"/first") + bad[:9], bad[9:]),
    ):
        stream = _Script(*pieces)
        assert transport.serve_http(stream, _echo) == {"served": 1, "ended": "refused 501"}
        reader = http.Reader("response")
        answers = reader.feed(bytes(stream.written))
        assert [(m.status, m.body) for m in answers] == [(200, b"GET /first "), (501, b"")], pieces
        assert answers[0].keep_alive and not answers[1].keep_alive
    # every status that the reader refuses with has its words: a target and a method past the bound of a line
    few = http.Limits(line=64)
    for request, status in (
        (b"GET /" + b"a" * 100 + b" HTTP/1.1\r\nHost: h\r\n\r\n", 414),
        (b"G" * 100 + b" / HTTP/1.1\r\nHost: h\r\n\r\n", 501),
        (b"GET / HTTP/1.1\r\nHost: h\r\n" + b"X: " + b"x" * 100 + b"\r\n\r\n", 431),
        (b"GET / HTTP/3.0\r\nHost: h\r\n\r\n", 505),
    ):
        stream = _Script(request)
        told = transport.serve_http(stream, _echo, limits=few)
        assert told == {"served": 0, "ended": f"refused {status}"}, request[:20]
        line = b"HTTP/1.1 %d %s\r\n" % (status, http.STATUS[status].encode())
        assert bytes(stream.written).startswith(line), bytes(stream.written)[:40]
    # the bound on the requests of a connection is an end of its own
    three = _get(b"/1") + _get(b"/2") + _get(b"/3")
    assert transport.serve_http(_Script(three), _echo, max_requests=2) == {
        "served": 2,
        "ended": "bound",
    }
    assert transport.serve_http(_Script(three), _echo, max_requests=0) == {
        "served": 0,
        "ended": "bound",
    }
    asked = _get(b"/1") + _get(b"/2", b"Connection: close") + _get(b"/3")
    for bound in (2, 5):
        told = transport.serve_http(_Script(asked), _echo, max_requests=bound)
        assert told == {"served": 2, "ended": "close asked"}, bound
    stream = _Script(three)
    assert transport.serve_http(stream, _echo) == {"served": 3, "ended": "closed"}
    assert bytes(stream.written).count(b"connection: close") == 0


def test_an_exchange_takes_the_final_responses_and_keeps_what_was_whole():
    """RFC 9110 §15.2: "A client MUST be able to parse one or more 1xx responses received prior to a final response, even
    if the client does not expect one"; RFC 9112 §9.8: the requests that were answered in full are answered, though the
    connection ends before the rest are."""
    hints = b"HTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n"
    go_on = b"HTTP/1.1 100 Continue\r\n\r\n"
    got = transport.exchange(_Script(hints + go_on + _OK), [_ASK])
    assert [(m.status, m.body) for m in got] == [(200, b"hello")]
    head = ("HEAD", b"/", [("host", b"h")], b"")
    got = transport.exchange(_Script(hints + _OK[:-5] + hints, hints + _OK), [head, _ASK])
    assert [(m.status, m.body) for m in got] == [(200, b""), (200, b"hello")]
    # the end of the connection before the last answer
    ends = (
        (b"", transport.TransportError),
        (transport.Truncated("cut"), transport.Truncated),
        (transport.Timeout("late"), transport.Timeout),
        (engine.TlsError("bad_record_mac"), engine.TlsError),
        (b"HTTP/1.1 200 OK\r\nContent-Length: x\r\n\r\n", http.HttpError),
    )
    for end, kind in ends:
        error = _raised(kind, lambda end=end: transport.exchange(_Script(_OK, end), [_ASK, _ASK]))
        assert [(m.status, m.body) for m in error.responses] == [(200, b"hello")], kind
    assert transport.TransportError("x").responses == ()
    # a server that answers while it is written to is read meanwhile, and one that has gone is written to no more
    stream = _Script(_OK, _OK, eager=True)
    assert [m.body for m in transport.exchange(stream, [_ASK, _ASK])] == [b"hello"] * 2
    stream = _Script(_OK, b"", eager=True)
    error = _raised(transport.TransportError, lambda: transport.exchange(stream, [_ASK] * 3))
    assert len(error.responses) == 1 and bytes(stream.written).count(b"GET / ") == 2


def _written(stream, data: bytes, reading, times: int) -> None:
    for _ in range(times):
        stream.write(data, reading)


def _buffers(sock, size: int = 1 << 16) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, size)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, size)


def test_a_write_has_its_deadline_step_by_step_and_reads_meanwhile():
    """ "A peer that stalls past it is `Timeout`": one that takes octets all the time does not stall, however long the
    whole takes; and two sides that each write more than the transport holds do not wait for each other."""
    a, b = socket.socketpair()
    _buffers(a), _buffers(b)
    size, taken = 4 << 20, [0]

    def steady() -> (
        None
    ):  # 32 KiB every 10 ms: over a second for all of it, never half a second without any
        b.settimeout(5)
        while data := b.recv(1 << 15):
            taken[0] += len(data)
            time.sleep(0.01)

    thread = threading.Thread(target=steady, daemon=True)
    thread.start()
    stream = transport.Stream(a, 0.5)
    began = time.monotonic()
    stream.write(bytes(size))
    a.shutdown(socket.SHUT_WR)
    thread.join(10)
    stream.close(), b.close()
    assert taken[0] == size and time.monotonic() - began > 0.5
    # a peer that takes nothing is one that stalls, with a reader as without. A transport may take a first write
    # whole, however large it is and whatever its buffer (Windows' does): then it is the next one that waits
    for reading in (None, lambda data: None):
        a, b = socket.socketpair()
        _buffers(a), _buffers(b)
        stream = transport.Stream(a, 0.2)
        stalled = _raised(
            transport.Timeout, functools.partial(_written, stream, bytes(size), reading, 4)
        )
        assert "took" in str(stalled)
        stream.close(), b.close()
    # each side writes a megabyte before it reads any
    a, b = socket.socketpair()
    _buffers(a), _buffers(b)
    size, ends = 1 << 20, []

    def side(sock) -> None:
        stream, mine = transport.Stream(sock, 2), bytearray()
        try:
            stream.write(bytes(size), mine.extend)
            while len(mine) < size and (data := stream.read()):
                mine += data
            ends.append(len(mine))
        except transport.TransportError as exc:
            ends.append(type(exc).__name__)

    threads = [threading.Thread(target=side, args=(sock,), daemon=True) for sock in (a, b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    a.close(), b.close()
    assert ends == [size, size]
    # what the reader returns is written behind the data, and the peer's end is told to it once
    a, b = socket.socketpair()
    b.sendall(b"ping")
    b.shutdown(socket.SHUT_WR)
    stream, seen = transport.Stream(a, 2), []
    stream.write(b"data", lambda data: seen.append(data) or (b"pong" if data else b""))
    a.shutdown(socket.SHUT_WR)
    got = b""
    while data := b.recv(64):
        got += data
    stream.close(), b.close()
    assert (got, seen) == (b"datapong", [b"ping", b""]) and stream.ended


def test_bodies_larger_than_the_transport_holds_go_both_ways():
    """`exchange` is pipelined: the server answers the first request while the second is being written, and is read
    meanwhile."""
    size = 8 << 20
    port, thread, record = _serve(_echo, timeout=3)
    stream = transport.Stream.connect("127.0.0.1", port, 3)
    post = ("POST", b"/", [("host", b"h")], bytes(size))
    got = transport.exchange(stream, [post, post])
    stream.close()
    thread.join(20)
    assert [len(m.body) for m in got] == [size + len(b"POST / ")] * 2
    assert record == [{"served": 2, "ended": "closed"}]


def test_a_tls_stream_gives_what_came_before_its_end_and_ends_in_words():
    """`TlsStream.read`: "any other end is raised, once what came before it is read", however the transport cut it; a
    write that was given up ends the writing, since half a record is none; and a handshake that is given up says so
    (RFC 9846 §6.1: "Each party MUST send a "close_notify" alert before closing its write side")."""
    from bcir.tests import test_tls

    junk = b"\x17\x03\x03\x00\x20" + bytes(32)
    for pieces in (1, 2):
        c, s, _, _ = test_tls._joined()
        c.send(b"the whole answer")
        good = c.data_to_send()
        script = _Script(*((good + junk,) if pieces == 1 else (good, junk)))
        stream = transport.TlsStream(script, s)
        assert stream.read() == b"the whole answer"
        assert _raised(engine.TlsError, stream.read).alert == "bad_record_mac"
        assert c.receive(bytes(script.written)) == [engine.AlertReceived("bad_record_mac")]
        assert _raised(engine.TlsError, functools.partial(stream.write, b"more")) is stream.broken
    # a request that came whole is handled, though its connection is one that was refused before it could be answered
    c, s, _, _ = test_tls._joined()
    c.send(_get(b"/x"))
    handled: list = []

    def handler(message):
        handled.append(message.target)
        return _echo(message)

    told = transport.serve_http(transport.TlsStream(_Script(c.data_to_send() + junk), s), handler)
    assert (told, handled) == ({"served": 0, "ended": "refused bad_record_mac"}, [b"/x"])

    # a write that the transport gave up: nothing is written after it, and nothing read
    class Stalls(_Script):
        def write(self, data: bytes, reading=None) -> None:
            if data:
                raise transport.Timeout("the peer took no octets")

    c, s, _, _ = test_tls._joined()
    stream = transport.TlsStream(Stalls(), c)
    first = _raised(transport.Timeout, lambda: stream.write(b"one"))
    assert stream.cut is first
    assert _raised(transport.Timeout, lambda: stream.write(b"two")) is first
    assert _raised(transport.Timeout, stream.read) is first
    stream.close()
    # the data that arrive while a request is written are the reader's, and the engine's answers go behind it
    c, s, _, _ = test_tls._joined()
    s.send(_OK)
    answer = s.data_to_send()
    s.close()
    script = _Script(answer, s.data_to_send(), eager=True)
    stream = transport.TlsStream(script, c)
    error = _raised(transport.TransportError, lambda: transport.exchange(stream, [_ASK] * 3))
    assert [m.body for m in error.responses] == [b"hello"] and stream.eof and stream.broken is None
    assert len(test_tls._data(s.receive(bytes(script.written)))) == 2
    c, s, _, _ = test_tls._joined()
    s.send(_OK)
    script = _Script(s.data_to_send() + junk, eager=True)
    stream = transport.TlsStream(script, c)
    error = _raised(engine.TlsError, lambda: transport.exchange(stream, [_ASK, _ASK]))
    assert error.alert == "bad_record_mac" and [m.body for m in error.responses] == [b"hello"]
    events = s.receive(bytes(script.written))
    assert events[-1] == engine.AlertReceived("bad_record_mac") and len(test_tls._data(events)) == 1
    # a transport that ends while a request is written: nothing more is written to it
    c, s, _, _ = test_tls._joined()
    s.send(_OK)
    script = _Script(s.data_to_send(), b"", eager=True)
    stream = transport.TlsStream(script, c)
    error = _raised(transport.Truncated, lambda: transport.exchange(stream, [_ASK] * 3))
    assert [m.body for m in error.responses] == [b"hello"] and stream.cut is error
    assert len(test_tls._data(s.receive(bytes(script.written)))) == 2
    # a reader that gives up in the middle of a write leaves half a record behind: the writing is at its end
    c, s, _, _ = test_tls._joined()
    s.send(b"HTTP/1.1 200 OK\r\nContent-Length: x\r\n\r\n")
    stream = transport.TlsStream(_Script(s.data_to_send(), eager=True), c)
    error = _raised(http.HttpError, lambda: transport.exchange(stream, [_ASK]))
    assert error.status == 400 and isinstance(stream.cut, transport.TransportError)
    assert _raised(transport.TransportError, functools.partial(stream.write, b"more")) is stream.cut
    # a handshake that is given up
    double = test_tls._Double()
    c = test_tls._client(double)
    c.start()
    late = transport.Timeout("no octets in 0.4 seconds")
    script = _Script(c.data_to_send(), late)
    config = test_tls._server_config(double)
    assert _raised(transport.Timeout, lambda: transport.TlsStream.server(script, config)) is late
    events = c.receive(bytes(script.written))
    assert events[-1] == engine.Closed() and c.handshake_done
    script = _Script(late)
    config = test_tls._client(double).config
    assert _raised(transport.Timeout, lambda: transport.TlsStream.client(script, config)) is late
    assert bytes(script.written).endswith(b"\x15\x03\x03\x00\x02\x01\x00")


def test_udp_and_io_uring_carry_datagrams():
    a, b = transport.Datagrams(timeout=2), transport.Datagrams(timeout=0.2)
    a.send(b"ping", b.address)
    data, source = b.receive()
    assert data == b"ping" and source == a.address
    try:
        b.receive()
    except transport.Timeout:
        pass
    else:
        raise AssertionError("a datagram came from nowhere")
    a.close()
    b.close()
    for bad in (0, 3, 8192):
        try:
            uring.Ring(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"a ring of {bad} entries was set up")
    host = uring.HOST
    uring.HOST = "win32"
    try:
        uring.Ring(8)
    except uring.Unavailable as exc:
        assert "win32" in str(exc)
    else:
        raise AssertionError("a ring was looked for on a host that is not Linux")
    finally:
        uring.HOST = host
    try:
        ring = uring.Ring(8)
    except uring.Unavailable:
        return  # a kernel or policy without io_uring: the gate requires it where CI has it
    x, y = (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM),
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM),
    )
    try:
        x.bind(("127.0.0.1", 0))
        y.bind(("127.0.0.1", 0))
        x.connect(y.getsockname())
        y.connect(x.getsockname())
        y.settimeout(5)
        batch = [b"one", b"two", b"three", b"four"]
        results = dict(ring.submit([(uring.OP_SEND, x.fileno(), m) for m in batch]))
        assert results == {i: len(m) for i, m in enumerate(batch)} and ring.enters == 1
        assert [y.recv(16) for _ in batch] == batch
        for m in batch:
            y.send(m)
        ring.submit([(uring.OP_RECV, x.fileno(), 16) for _ in batch])
        assert sorted(ring.received.values()) == sorted(batch)
        ring.submit([(uring.OP_NOP, -1, b"")])
        try:
            ring.submit([(uring.OP_NOP, -1, b"")] * 9)
        except ValueError:
            pass
        else:
            raise AssertionError("a batch past the ring's entries was submitted")
    finally:
        ring.close()
        x.close()
        y.close()


def test_ci_runs_the_transport_gate():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci):
        return
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    job = text[text.index("  net-transports:") :]
    end = job.find("\n  mlir-rail-validate:")
    job = job if end < 0 else job[:end]
    assert "tools/net/transports.py --fetch build/transport-sources" in job
    assert "tools/net/transports.py --run build/transport-sources" in job
    assert "--require-peers" in job and "curl" in job and "cryptography==50.0.1" in job
