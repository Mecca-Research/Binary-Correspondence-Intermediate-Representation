"""IF-25: hosted transports: POSIX sockets for TCP and UDP, HTTP/1.1 over them, TLS 1.3 by
IF-23's engine.

Every operation has a deadline, and a peer that stalls past it is `Timeout`: one that takes or
sends octets, however slowly, does not stall. A peer that resets
the connection is `PeerReset`; neither is ever an unexplained exception (L1). Under TLS, a
transport that ends without the peer's close_notify is `Truncated`, never the end of the data,
and an error alert is `PeerAlert`. What arrives is handed to the sans-I/O readers
(`bcir.net.http`, `bcir.tls.engine`) as it arrives, however it is split, and their bounds are the
bounds at entry: nothing is buffered beyond what one of them has asked for.
"""

from __future__ import annotations

import errno
import selectors
import socket
import time
from collections import deque

from bcir.net import http
from bcir.tls import engine
from bcir.tls.wire import TlsError

READ = 64 << 10


class TransportError(Exception):
    #: of `exchange`: the responses that were complete when the connection ended (RFC 9112 §9.8)
    responses: tuple | list = ()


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
        #: the peer has ended its side: nothing more comes
        self.ended = False
        self._selector = None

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
            data = self.sock.recv(size)
        except TimeoutError:
            raise Timeout(f"no octets in {self.timeout} seconds") from None
        except OSError as exc:
            if _reset(exc):
                raise PeerReset(str(exc)) from None
            raise TransportError(str(exc)) from None
        if not data:
            self.ended = True
        return data

    def write(self, data: bytes, reading=None) -> None:
        """All of `data`. The deadline is each step's, not the whole's: a peer that takes octets, however slowly, is not
        one that stalls.

        With `reading`, what the peer sends meanwhile is read and handed to it (no octets at the peer's end): a peer
        that answers before it has read everything is not kept waiting, and keeps this side waiting no more. What
        `reading` returns is written behind `data`."""
        rest, more = memoryview(data), bytearray()
        while rest or more:
            if not rest:
                rest, more = memoryview(bytes(more)), bytearray()
            if reading is not None and not self.ended:
                readable, writable = self._ready()
                if readable:
                    more += reading(self.read()) or b""
                if not writable:
                    continue
            rest = rest[self._send(rest) :]

    def _send(self, view) -> int:
        """As many octets as the peer takes now, at least one, within the deadline."""
        try:
            return self.sock.send(view)
        except TimeoutError:
            raise Timeout(f"the peer took no octets in {self.timeout} seconds") from None
        except OSError as exc:
            if _reset(exc):
                raise PeerReset(str(exc)) from None
            raise TransportError(str(exc)) from None

    def _ready(self) -> tuple[bool, bool]:
        """Wait, within the deadline, until the peer has sent octets or takes some: which of the two it is."""
        try:
            if self._selector is None:
                self._selector = selectors.DefaultSelector()
                self._selector.register(self.sock, selectors.EVENT_READ | selectors.EVENT_WRITE)
            events = self._selector.select(self.timeout)
        except (OSError, ValueError) as exc:
            raise TransportError(str(exc)) from None
        if not events:
            raise Timeout(f"the peer neither took nor sent octets in {self.timeout} seconds")
        mask = events[0][1]
        return bool(mask & selectors.EVENT_READ), bool(mask & selectors.EVENT_WRITE)

    def close(self) -> None:
        try:
            if self._selector is not None:
                self._selector.close()
        except OSError:
            pass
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
        #: how the stream ended, where not by the peer's close_notify: the transport's end, the peer's alert, or this
        #: side's refusal of what the peer sent. It is raised once what came before it is read
        self.broken: Ended | TlsError | None = None
        #: a write was given up: what went out may end within a record, and what was to follow it is gone, so nothing
        #: more is written
        self.cut: TransportError | None = None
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

    def _flush(self, reading=None) -> None:
        """What the engine has to send, whole; or nothing ever again (`cut`)."""
        if self.cut is not None:
            raise self.cut
        data = self.conn.data_to_send()
        try:
            self.stream.write(data) if reading is None else self.stream.write(data, reading)
        except TransportError as exc:
            self.cut = exc
            raise
        except BaseException as exc:  # of `reading`, in the middle of what was being written
            self.cut = TransportError(f"a write was given up: {type(exc).__name__}")
            raise

    def _pump(self) -> None:
        self._flush()
        self._take(self.stream.read())
        try:
            self._flush()  # what the engine answers, or its alert
        except TransportError:
            if not isinstance(self.broken, TlsError):
                raise  # else the refusal is what went wrong

    def _take(self, data: bytes) -> None:
        """What the transport brought: data into `plain`, the other events into `events`, and the end, where it is one.
        What the engine refuses ends the stream as `broken`; what the same octets brought before it is kept, so that
        what arrives does not depend on how the transport cut it."""
        if not data:
            if not self.eof:
                self.eof = True
                self.broken = Truncated("the transport ended without a close_notify")
            return
        try:
            new = self.conn.receive(data)
        except TlsError as exc:
            new = self.conn.receive(b"")  # what came before the refusal
            self.eof, self.broken = True, exc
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

    def _handshake(self) -> None:
        try:
            while not self.conn.handshake_done:
                if self.eof:
                    raise self.broken or TransportError("the peer closed during the TLS handshake")
                self._pump()
        except (TransportError, TlsError):
            # RFC 9846 §6.1: a closure alert goes before this side ends, "unless it has already sent some error alert"
            try:
                self.conn.close()
                self._flush()
            except (TransportError, TlsError):
                pass  # what ended the handshake is what went wrong
            raise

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

    def write(self, data: bytes, reading=None) -> None:
        """As `Stream.write`: with `reading`, the data that the peer sends meanwhile are handed to it."""
        if self.conn.closed and self.broken is not None:
            raise self.broken
        if not data:
            return
        self.conn.send(data)
        if reading is None:
            self._flush()
            return

        def arrived(octets: bytes) -> bytes:
            ended = self.eof
            self._take(octets)
            if self.plain:
                got, self.plain = bytes(self.plain), bytearray()
                reading(got)
            if self.eof and not ended:
                if isinstance(self.broken, Ended):
                    raise self.broken  # the peer is gone: nothing more is written
                if self.broken is None:
                    reading(b"")  # its close_notify: it sends no more
            # what the engine answers, or its alert, goes behind what is being written
            return self.conn.data_to_send()

        self._flush(arrived)

    def close(self) -> None:
        try:
            self.conn.close()
            self._flush()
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
    and the connection closed, behind the answers to the requests that came before it (RFC 9112
    §9.3.2). Returns what happened, for the caller's record."""
    reader = http.Reader("request", limits)
    served = 0

    def refused(exc: http.HttpError) -> dict:
        stream.write(
            http.response(exc.status, http.STATUS[exc.status].encode(), [("connection", b"close")])
        )
        return {"served": served, "ended": f"refused {exc.status}"}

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
                return refused(exc)
            for message in messages:
                status, reason, headers, body = handler(message)
                asked = not message.keep_alive
                last = asked or served + 1 >= max_requests
                if last:
                    headers = [*headers, ("connection", b"close")]
                stream.write(
                    http.response(status, reason, headers, body, head=message.method == "HEAD")
                )
                served += 1
                if last:
                    return {"served": served, "ended": "close asked" if asked else "bound"}
            if reader.refusal is not None:
                return refused(reader.refusal)
        return {"served": served, "ended": "bound"}
    except Ended as exc:  # RFC 9112 §9.8: a client may end without a closure alert
        return {"served": served, "ended": exc.ended}
    except TlsError as exc:
        return {"served": served, "ended": f"refused {exc.alert}"}
    finally:
        stream.close()


def exchange(stream, requests, *, limits: http.Limits = http.Limits()) -> list:
    """Send each (method, target, headers, body) and read its response, in order (pipelined): what the server answers
    while requests are still being written is read meanwhile. An interim response (1xx) is read and passed over: the
    final one is the request's (RFC 9110 §15.2). Where the connection ends before every request is answered, the error
    that says so has the responses that were complete as its `responses` (RFC 9112 §9.8)."""
    reader = http.Reader("response", limits)
    out: list = []
    ended = False

    def arrived(data: bytes) -> None:
        nonlocal ended
        ended = not data
        out.extend(m for m in (reader.feed(data) if data else reader.close()) if not m.interim)

    try:
        for method, target, headers, body in requests:
            if ended:
                break
            reader.expect(method)
            stream.write(http.request(method, target, headers, body), arrived)
        while len(out) < len(requests) and not ended:
            arrived(stream.read())
        if len(out) < len(requests):
            raise TransportError(f"{len(out)} of {len(requests)} responses before the peer closed")
    except (TransportError, TlsError, http.HttpError) as exc:
        exc.responses = out
        raise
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
