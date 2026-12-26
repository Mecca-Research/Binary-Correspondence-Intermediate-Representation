"""IF-25: the hosted transports over loopback: HTTP/1.1 served and asked for, over TCP and over
IF-23's TLS 1.3 (on `test_tls`'s labeled test double, so nothing outside the tree is needed),
split I/O, deadlines, resets, UDP and io_uring."""

from __future__ import annotations

import os
import socket
import struct
import threading
import time

from bcir.hosted.net import transport, uring
from bcir.net import http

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
    from bcir.tls import engine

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
