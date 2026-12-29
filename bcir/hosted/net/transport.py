"""IF-25: hosted transports: POSIX sockets for TCP and UDP, HTTP/1.1 over them, TLS 1.3 by
IF-23's engine.

Every operation has a deadline, and a peer that stalls past it is `Timeout`; a peer that resets
the connection is `PeerReset`; neither is ever an unexplained exception (L1). Under TLS, a
transport that ends without the peer's close_notify is `Truncated`, never the end of the data,
and an error alert is `PeerAlert`. What arrives is handed to the sans-I/O readers
(`bcir.net.http`, `bcir.tls.engine`) as it arrives, however it is split, and their bounds are the
bounds at entry: nothing is buffered beyond what one of them has asked for.
"""

from __future__ import annotations

import errno
import socket
import time
from collections import deque

from bcir.net import http
from bcir.tls import engine
from bcir.tls.wire import TlsError

READ = 64 << 10


class TransportError(Exception):
    pass


class Ended(TransportError):
    """An end that the peer, or its silence, gave the connection; `ended` is `serve_http`'s word for it."""

    ended = "ended"


class Timeout(Ended):
    ended = "timeout"


class PeerReset(Ended):
    ended = "reset"


class Truncated(Ended):
    """The transport ended without the peer's close_notify: what came may not be all (RFC 9846 §6.1)."""

    ended = "truncated"


class PeerAlert(Ended):
    """The peer ended the connection with an error alert (RFC 9846 §6.2)."""

    ended = "alert"


def _reset(exc: OSError) -> bool:
    return exc.errno in (errno.ECONNRESET, errno.EPIPE, errno.ECONNABORTED)


class Stream:
    """A connected TCP socket with a deadline on each operation."""

    def __init__(self, sock: socket.socket, timeout: float = 10.0) -> None:
        self.sock, self.timeout = sock, timeout
        sock.settimeout(timeout)

    @classmethod
    def connect(cls, host: str, port: int, timeout: float = 10.0) -> Stream:
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
        except TimeoutError:
            raise Timeout(f"connecting to {host}:{port}") from None
        except OSError as exc:
            raise TransportError(f"connecting to {host}:{port}: {exc}") from None
        return cls(sock, timeout)

    def read(self, size: int = READ) -> bytes:
        try:
            return self.sock.recv(size)
        except TimeoutError:
            raise Timeout(f"no octets in {self.timeout} seconds") from None
        except OSError as exc:
            if _reset(exc):
                raise PeerReset(str(exc)) from None
            raise TransportError(str(exc)) from None

    def write(self, data: bytes) -> None:
        if not data:
            return
        try:
            self.sock.sendall(data)
        except TimeoutError:
            raise Timeout(f"the peer took no octets in {self.timeout} seconds") from None
        except OSError as exc:
            if _reset(exc):
                raise PeerReset(str(exc)) from None
            raise TransportError(str(exc)) from None

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class TlsStream:
    """A Stream carrying TLS 1.3 through IF-23's sans-I/O engine (`bcir.tls.engine`)."""

    #: how many events but data `events` keeps, the newest
    EVENTS = 64

    def __init__(self, stream: Stream, conn) -> None:
        self.stream, self.conn = stream, conn
        self.plain = bytearray()
        #: nothing more comes: by the peer's close_notify, or as `broken` says
        self.eof = False
        self.broken: Ended | None = None
        self.events: deque = deque(maxlen=self.EVENTS)

    @classmethod
    def client(cls, stream: Stream, config: engine.ClientConfig) -> TlsStream:
        out = cls(stream, engine.Client(config))
        out.conn.start()
        out._handshake()
        return out

    @classmethod
    def server(cls, stream: Stream, config: engine.ServerConfig) -> TlsStream:
        out = cls(stream, engine.Server(config))
        out._handshake()
        return out

    def _pump(self) -> None:
        self.stream.write(self.conn.data_to_send())
        data = self.stream.read()
        if not data:
            self.eof = True
            self.broken = Truncated("the transport ended without a close_notify")
            return
        try:
            new = self.conn.receive(data)
        except TlsError:
            try:
                self.stream.write(self.conn.data_to_send())  # the alert
            except TransportError:
                pass  # the refusal is what went wrong
            raise
        for event in new:
            if isinstance(event, engine.ApplicationData):
                self.plain += event.data
                continue
            self.events.append(event)
            if isinstance(event, engine.Closed):
                self.eof = True
            elif isinstance(event, engine.AlertReceived) and self.conn.closed:
                self.eof = True
                self.broken = PeerAlert(f"the peer's alert: {event.alert}")
        self.stream.write(self.conn.data_to_send())

    def _handshake(self) -> None:
        while not self.conn.handshake_done:
            if self.eof:
                raise self.broken or TransportError("the peer closed during the TLS handshake")
            self._pump()

    def read(self, size: int = READ) -> bytes:
        """The next octets, or none after the peer's close_notify; any other end is raised, once what came before it is
        read."""
        while not self.plain and not self.eof:
            self._pump()
        if not self.plain and self.broken is not None:
            raise self.broken
        out = bytes(self.plain[:size])
        del self.plain[:size]
        return out

    def write(self, data: bytes) -> None:
        if self.conn.closed and self.broken is not None:
            raise self.broken
        if data:
            self.conn.send(data)
            self.stream.write(self.conn.data_to_send())

    def close(self) -> None:
        try:
            self.conn.close()
            self.stream.write(self.conn.data_to_send())
        except (TransportError, TlsError):
            pass
        self.stream.close()


# --- HTTP/1.1 ------------------------------------------------------------------------------------


def serve_http(
    stream, handler, *, limits: http.Limits = http.Limits(), max_requests: int = 100
) -> dict:
    """Serve one connection: each request read by `bcir.net.http`, answered by
    `handler(message) -> (status, reason, headers, body)`, until the client closes, asks to
    close, or `max_requests` is reached. A request the reader refuses is answered with its status
    and the connection closed. Returns what happened, for the caller's record."""
    reader = http.Reader("request", limits)
    served = 0
    try:
        while served < max_requests:
            data = stream.read()
            if not data:
                try:
                    reader.close()
                except http.HttpError:
                    return {"served": served, "ended": "closed inside a request"}
                return {"served": served, "ended": "closed"}
            try:
                messages = reader.feed(data)
            except http.HttpError as exc:
                stream.write(
                    http.response(
                        exc.status, http.STATUS[exc.status].encode(), [("connection", b"close")]
                    )
                )
                return {"served": served, "ended": f"refused {exc.status}"}
            for message in messages:
                status, reason, headers, body = handler(message)
                last = not message.keep_alive or served + 1 >= max_requests
                if last:
                    headers = [*headers, ("connection", b"close")]
                stream.write(
                    http.response(status, reason, headers, body, head=message.method == "HEAD")
                )
                served += 1
                if last:
                    return {"served": served, "ended": "close asked"}
        return {"served": served, "ended": "bound"}
    except Ended as exc:  # RFC 9112 §9.8: a client may end without a closure alert
        return {"served": served, "ended": exc.ended}
    except TlsError as exc:
        return {"served": served, "ended": f"refused {exc.alert}"}
    finally:
        stream.close()


def exchange(stream, requests, *, limits: http.Limits = http.Limits()) -> list:
    """Send each (method, target, headers, body) and read its response, in order (pipelined)."""
    reader = http.Reader("response", limits)
    for method, target, headers, body in requests:
        reader.expect(method)
        stream.write(http.request(method, target, headers, body))
    out: list = []
    while len(out) < len(requests):
        data = stream.read()
        if not data:
            out += reader.close()
            break
        out += reader.feed(data)
    if len(out) < len(requests):
        raise TransportError(f"{len(out)} of {len(requests)} responses before the peer closed")
    return out


# --- UDP ------------------------------------------------------------------------------------------


class Datagrams:
    """A UDP socket with a deadline on each receive."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, timeout: float = 5.0) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(timeout)
        self.timeout = timeout

    @property
    def address(self):
        return self.sock.getsockname()

    def send(self, data: bytes, to) -> None:
        self.sock.sendto(data, to)

    def receive(self, size: int = 65535):
        try:
            return self.sock.recvfrom(size)
        except TimeoutError:
            raise Timeout(f"no datagram in {self.timeout} seconds") from None

    def close(self) -> None:
        self.sock.close()


def deadline(seconds: float) -> float:
    return time.monotonic() + seconds
