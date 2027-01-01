"""IF-25's gate: the hosted transports and HTTP/1.1 against curl, OpenSSL and Python's server.

    python3 tools/net/transports.py --fetch DIR
    python3 tools/net/transports.py --run DIR [--require-peers] [--json-out FILE]

**The grammar.** RFC 3986 (fetched by its pin in IF-12's corpus manifest, never vendored) is
composed with RFC 9110's and RFC 9112's vendored grammars, and `bcir.net.http`'s request-target
check is held to RFC 9112's `request-target` over every target of a seeded corpus: the check
accepts exactly what the grammar does.

**The peers**, over loopback:

* curl against this implementation's server, plain and over IF-23's TLS 1.3: keep-alive, POST,
  a chunked upload, HEAD, HTTP/1.0, PUT, and a header block past the bound answered with 431;
* this implementation's client against Python's `http.server` (pipelined GET and HEAD, a 404)
  and, over IF-23's TLS 1.3, against OpenSSL's `s_server -WWW` (an HTTP/1.0 body read until the
  connection closes);
* split writes and reads (one octet at a time both ways), a peer that stalls (a timeout on
  each side), a peer that resets (on each side), and the bounds at entry: a request line, a
  header block, the number of fields, a body and a chunk size past their limits, a bare LF,
  obsolete folding, Transfer-Encoding with Content-Length;
* io_uring: a batch of datagrams sent and received in one system call each, equal to the POSIX
  path's; and UDP through the POSIX adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.frontends.abnf import corpus as abnf_corpus  # noqa: E402
from bcir.net import http  # noqa: E402

FLOORS = {
    "grammar": 3000,
    "curl": 10,
    "client": 4,
    "split": 2,
    "timeouts": 2,
    "resets": 2,
    "bounds": 10,
    "io_uring": 2,
    "udp": 1,
}
TIMEOUT = 20


def _rfc3986() -> dict:
    return next(s for s in abnf_corpus.load_manifest()["sources"] if s["id"] == "rfc3986")


def fetch(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    source = _rfc3986()
    target = os.path.join(d, "rfc3986.txt")
    if os.path.isfile(target):
        with open(target, "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() == source["sha256"]:
                print(f"rfc3986: {source['sha256']} (already fetched)")
                return 0
    try:
        with urllib.request.urlopen(source["url"], timeout=120) as response:  # noqa: S310 - pinned
            data = response.read(source["bytes"] + 1)
    except OSError as exc:
        print(f"FAIL: {source['url']}: {exc}", file=sys.stderr)
        return 1
    if len(data) != source["bytes"] or hashlib.sha256(data).hexdigest() != source["sha256"]:
        print(f"FAIL: rfc3986 is not the pinned {source['sha256']}", file=sys.stderr)
        return 1
    with open(target, "wb") as fh:
        fh.write(data)
    print(f"rfc3986: {len(data)} octets, {source['sha256']}")
    return 0


class Gate:
    def __init__(self, tmp: str) -> None:
        self.tmp = tmp
        self.findings: list[str] = []
        self.skipped: list[str] = []
        self.counts = dict.fromkeys(FLOORS, 0)

    def check(self, key: str, what: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.counts[key] += 1
        else:
            self.findings.append(f"{key}: {what} {detail}".rstrip())


# --- the grammar ----------------------------------------------------------------------------------


def _targets(seed: int = 25, count: int = 3000) -> list[bytes]:
    rng = random.Random(seed)
    fixed = [
        b"/", b"/a/b?c=d&e", b"/%41%2f", b"/%4", b"/%zz", b"//", b"/a b", b"*", b"**",
        b"http://example.com", b"http://example.com/", b"https://u:p@example.com:8443/x?y#z",
        b"http://[::1]/", b"http://[::1]:80", b"http://[fe80::1%25eth0]/", b"http://[v1.a]/",
        b"http://[v1.]/", b"http://[1:2:3:4:5:6:7:8]/", b"http://[1:2:3:4:5:6:7:8:9]/",
        b"http://[::ffff:192.0.2.1]/", b"http://[::ffff:256.0.2.1]/", b"http://a:b:c/",
        b"example.com:443", b"example.com:", b":443", b"[::1]:443", b"[::1]", b"a@b:1",
        b"mailto:a@example.com", b"urn:isbn:0", b"1http://x/", b"h+t-t.p:x", b"", b"?", b"/?/?",
        b"http://\xc3\xa9.example/", b"/\x7f", b"/a%20b",
    ]  # fmt: skip
    pieces = ["/", "a", "Z", "9", ":", "@", "?", "#", "%", "%41", "%g", "[", "]", "::", "1", "v1.",
              "-", ".", "_", "~", "!", "$", "&", "'", "(", ")", "*", "+", ",", ";", "=", " ",
              "http", "://", "ffff", "192.0.2.1", "256", "[::1]", "[v7.x]"]  # fmt: skip
    out = list(fixed)
    while len(out) < count:
        out.append("".join(rng.choice(pieces) for _ in range(rng.randint(1, 8))).encode("ascii"))
    return out


def _grammar(g: Gate, d: str) -> None:
    from bcir.frontends.abnf.recognize import Compiled

    source = _rfc3986()
    with open(os.path.join(d, "rfc3986.txt"), "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("rfc3986.txt is not the pinned one")
    texts = dict(abnf_corpus.load_vendored())
    texts["rfc3986"] = abnf_corpus.source_grammar(source, data)
    grammar = abnf_corpus.compose(texts, abnf_corpus.load_manifest(), "rfc9112")
    rule = Compiled(grammar, "request-target")
    for target in _targets():
        theirs = rule.recognize(target).accepted
        ours = bool(http.request_target_syntax(target))
        g.check(
            "grammar",
            f"request-target {target!r}:",
            ours == theirs,
            f"ours {ours}, RFC 9112's {theirs}",
        )


# --- the peers ------------------------------------------------------------------------------------


class _Server:
    """This implementation's server on a loopback port, one connection per `accepts`."""

    def __init__(
        self, handler, accepts: int = 1, tls=None, timeout: float = 5.0, limits=http.Limits()
    ) -> None:
        from bcir.hosted.net import transport

        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.listener.settimeout(TIMEOUT)
        self.port = self.listener.getsockname()[1]
        self.records: list = []

        def run() -> None:
            for _ in range(accepts):
                try:
                    sock, _ = self.listener.accept()
                    stream = transport.Stream(sock, timeout)
                    if tls is not None:
                        stream = transport.TlsStream.server(stream, tls)
                    self.records.append(transport.serve_http(stream, handler, limits=limits))
                except Exception as exc:  # a traceback in the thread is a lost finding (L1)
                    self.records.append({"error": f"{type(exc).__name__}: {exc}"})
            self.listener.close()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def join(self) -> list:
        self.thread.join(TIMEOUT)
        return self.records


def _echo(message) -> tuple:
    body = b"%s %s %d\n" % (message.method.encode(), message.target, len(message.body))
    return 200, b"OK", [("content-type", b"text/plain")], body


def _curl(g: Gate, pki, provider) -> None:
    from bcir.tls import engine

    tls = engine.ServerConfig(provider, credentials=(pki.creds["ecdsa-p256"],))
    for scheme in ("http", "https"):

        def run(args, accepts=1, data=None, limits=http.Limits(), scheme=scheme):
            server = _Server(_echo, accepts, tls if scheme == "https" else None, limits=limits)
            base = f"{scheme}://server.example:{server.port}"
            cmd = ["curl", "--noproxy", "*", "-sS", "--max-time", "15",
                   "--resolve", f"server.example:{server.port}:127.0.0.1", "--cacert", pki.ca_path]  # fmt: skip
            if scheme == "https":
                cmd.append("--tlsv1.3")
            done = subprocess.run(
                cmd + [a.replace("BASE", base) for a in args],
                input=data,
                capture_output=True,
                timeout=TIMEOUT,
            )
            return done, server.join()

        done, records = run(["BASE/a", "BASE/b?x=1"])
        g.check(
            "curl",
            f"{scheme}: two GETs on one connection",
            done.stdout == b"GET /a 0\nGET /b?x=1 0\n" and records[0].get("served") == 2,
            f"{done.stdout!r} {records}",
        )
        done, records = run(["-d", "posted data", "BASE/p"])
        g.check("curl", f"{scheme}: POST", done.stdout == b"POST /p 11\n", repr(done.stdout))
        done, records = run(
            ["-H", "Transfer-Encoding: chunked", "--data-binary", "@-", "BASE/up"], data=b"x" * 5000
        )
        g.check(
            "curl",
            f"{scheme}: a chunked upload",
            done.stdout == b"POST /up 5000\n",
            repr(done.stdout),
        )
        if scheme == "http":
            done, records = run(["-I", "BASE/h"])
            g.check(
                "curl",
                "HEAD",
                done.stdout.startswith(b"HTTP/1.1 200 OK\r\n")
                and b"content-length: 10" in done.stdout.lower(),
                repr(done.stdout[:80]),
            )
            done, records = run(["--http1.0", "BASE/old"])
            g.check(
                "curl",
                "HTTP/1.0",
                done.stdout == b"GET /old 0\n" and records[0].get("ended") == "close asked",
                f"{records}",
            )
            done, records = run(["-X", "PUT", "--data-binary", "abc", "BASE/put"])
            g.check("curl", "PUT", done.stdout == b"PUT /put 3\n", repr(done.stdout))
            done, records = run(
                ["-H", "X-Big: " + "a" * 70000, "-o", "/dev/null", "-w", "%{http_code}", "BASE/"]
            )
            g.check(
                "curl",
                "a header block past the bound, answered 431",
                done.stdout == b"431" and records[0].get("ended") == "refused 431",
                f"{done.stdout!r} {records}",
            )


def _client(g: Gate, pki, provider) -> None:
    from bcir.hosted.net import transport
    from bcir.tls import engine

    docs = os.path.join(g.tmp, "www")
    os.makedirs(docs, exist_ok=True)
    body = b"served from disk\n" * 100
    with open(os.path.join(docs, "index.txt"), "wb") as fh:
        fh.write(body)
    port = _free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "http.server",
            str(port),
            "--bind",
            "127.0.0.1",
            "--protocol",
            "HTTP/1.1",
            "--directory",
            docs,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_port(port)
        stream = transport.Stream.connect("127.0.0.1", port, 5)
        host = [("host", b"127.0.0.1")]
        got = transport.exchange(
            stream,
            [
                ("GET", b"/index.txt", host, b""),
                ("HEAD", b"/index.txt", host, b""),
                ("GET", b"/missing", host, b""),
            ],
        )
        stream.close()
        g.check(
            "client", "http.server: pipelined GET", got[0].status == 200 and got[0].body == body
        )
        g.check(
            "client",
            "http.server: HEAD has no body",
            got[1].status == 200
            and got[1].body == b""
            and got[1].field("content-length") == str(len(body)).encode(),
        )
        g.check("client", "http.server: a 404", got[2].status == 404)
    finally:
        server.kill()
        server.wait(TIMEOUT)
    port = _free_port()
    cert, key = pki.files["ecdsa-p256"]
    ssl = subprocess.Popen(
        ["openssl", "s_server", "-accept", str(port), "-cert", cert, "-key", key, "-tls1_3", "-WWW", "-naccept", "1"],
        cwd=docs, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip
    try:
        _wait_accept(ssl)
        stream = transport.Stream.connect("127.0.0.1", port, 5)
        tls = transport.TlsStream.client(
            stream,
            engine.ClientConfig(
                provider, engine.PkixVerifier([pki.ca], [provider]), server_name="server.example"
            ),
        )
        got = transport.exchange(tls, [("GET", b"/index.txt", [("host", b"server.example")], b"")])
        tls.close()
        g.check(
            "client",
            "s_server -WWW over TLS 1.3: a body read until close",
            got[0].status == 200 and got[0].version == (1, 0) and got[0].body == body,
        )
    finally:
        try:
            ssl.wait(TIMEOUT)
        except subprocess.TimeoutExpired:
            ssl.kill()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_port(port: int) -> None:
    for _ in range(100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise RuntimeError(f"nothing listens on {port}")


def _wait_accept(proc) -> None:
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("s_server did not start")
        if line.startswith(b"ACCEPT"):
            return


def _raw(
    port: int, payload: bytes, *, slow: bool = False, reset: bool = False, read: bool = True
) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT) as c:
        if slow:
            for octet in payload:
                c.send(bytes([octet]))
                time.sleep(0.0005)
        else:
            c.send(payload)
        if reset:
            c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            time.sleep(0.1)
            return b""
        out = b""
        while read:
            data = c.recv(65536)
            if not data:
                break
            out += data
        return out


def _edges(g: Gate) -> None:
    from bcir.hosted.net import transport

    # split writes: a request one octet at a time
    server = _Server(lambda m: (200, b"OK", [], m.body))
    out = _raw(
        server.port,
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
        slow=True,
    )
    g.check(
        "split",
        "a request written one octet at a time",
        out.endswith(b"\r\n\r\nhello") and server.join()[0].get("served") == 1,
    )
    # split reads: a response written one octet at a time, read by the client
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(TIMEOUT)
    port = listener.getsockname()[1]
    reply = http.response(200, b"OK", [], b"a body, slowly", chunked=True)

    def slow_server() -> None:
        sock, _ = listener.accept()
        with sock:
            sock.recv(65536)
            for octet in reply:
                sock.send(bytes([octet]))
        listener.close()

    thread = threading.Thread(target=slow_server, daemon=True)
    thread.start()
    stream = transport.Stream.connect("127.0.0.1", port, 5)
    got = transport.exchange(stream, [("GET", b"/", [("host", b"h")], b"")])
    stream.close()
    thread.join(TIMEOUT)
    g.check(
        "split", "a chunked response read one octet at a time", got[0].body == b"a body, slowly"
    )
    # timeouts: a client that stalls; a server that never answers
    server = _Server(lambda m: (200, b"OK", [], b""), timeout=0.5)
    _raw(server.port, b"GET / HTTP/1.1\r\nHo", read=True)
    g.check(
        "timeouts",
        "the server, from a client that stalls",
        server.join()[0].get("ended") == "timeout",
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    stream = transport.Stream.connect("127.0.0.1", port, 0.5)
    try:
        transport.exchange(stream, [("GET", b"/", [("host", b"h")], b"")])
        stalled = "answered"
    except transport.Timeout:
        stalled = "timeout"
    stream.close()
    listener.close()
    g.check(
        "timeouts", "the client, from a server that never answers", stalled == "timeout", stalled
    )
    # resets: a client that resets mid-request; a server that resets mid-response
    server = _Server(lambda m: (200, b"OK", [], b""))
    _raw(server.port, b"GET / HTTP/1.1\r\nHo", reset=True)
    g.check(
        "resets", "the server, from a client that resets", server.join()[0].get("ended") == "reset"
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(TIMEOUT)
    port = listener.getsockname()[1]

    def resetting() -> None:
        sock, _ = listener.accept()
        sock.recv(65536)
        sock.send(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npart")
        time.sleep(0.1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()
        listener.close()

    thread = threading.Thread(target=resetting, daemon=True)
    thread.start()
    stream = transport.Stream.connect("127.0.0.1", port, 5)
    try:
        transport.exchange(stream, [("GET", b"/", [("host", b"h")], b"")])
        ended = "answered"
    except transport.PeerReset:
        ended = "reset"
    except (transport.TransportError, http.HttpError) as exc:
        ended = f"{type(exc).__name__}: {exc}"
    stream.close()
    thread.join(TIMEOUT)
    g.check("resets", "the client, from a server that resets", ended == "reset", ended)
    # bounds at entry, each answered with its status
    limits = http.Limits(line=256, header_block=1024, fields=8, body=1000, chunk_line=64)
    cases = [
        ("a target past the bound", b"GET /" + b"a" * 300 + b" HTTP/1.1\r\nHost: h\r\n\r\n", 414),
        ("a method past the bound", b"G" * 300 + b" / HTTP/1.1\r\nHost: h\r\n\r\n", 501),
        ("a header block past the bound", b"GET / HTTP/1.1\r\nHost: h\r\n" + b"X-A: " + b"b" * 200 + b"\r\n" * 1 + b"X-B: " + b"b" * 200 + b"\r\nX-C: " + b"c" * 200 + b"\r\nX-D: " + b"d" * 200 + b"\r\nX-E: " + b"e" * 200 + b"\r\n\r\n", 431),
        ("more fields than the bound", b"GET / HTTP/1.1\r\nHost: h\r\n" + b"".join(b"X-%d: v\r\n" % i for i in range(9)) + b"\r\n", 431),
        ("a body past the bound", b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1001\r\n\r\n", 413),
        ("a chunk size past the bound", b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n" + b"f" * 20 + b"\r\n", 413),
        ("a bare LF", b"GET / HTTP/1.1\nHost: h\r\n\r\n", 400),
        ("obsolete line folding", b"GET / HTTP/1.1\r\nHost: h\r\nX: a\r\n b\r\n\r\n", 400),
        ("Transfer-Encoding with Content-Length", b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n", 400),
        ("a request without Host", b"GET / HTTP/1.1\r\n\r\n", 400),
    ]  # fmt: skip
    for what, payload, status in cases:
        server = _Server(lambda m: (200, b"OK", [], b""), limits=limits)
        out = _raw(server.port, payload)
        records = server.join()
        g.check(
            "bounds",
            what,
            out.startswith(b"HTTP/1.1 %d " % status)
            and records[0].get("ended") == f"refused {status}",
            f"{out[:40]!r} {records}",
        )


def _datagrams(g: Gate, require: bool = False) -> None:
    from bcir.hosted.net import transport, uring

    a, b = transport.Datagrams(), transport.Datagrams()
    a.send(b"ping", b.address)
    data, source = b.receive()
    b.send(data[::-1], source)
    g.check("udp", "a datagram there and back through the POSIX adapter", a.receive()[0] == b"gnip")
    a.close()
    b.close()
    try:
        ring = uring.Ring(64)
    except uring.Unavailable as exc:
        if require:
            g.findings.append(f"UNAVAILABLE: io_uring is required here: {exc}")
        else:
            g.skipped.append(f"io_uring: {exc}")
            FLOORS["io_uring"] = 0
        return
    x = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    y = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        x.bind(("127.0.0.1", 0))
        y.bind(("127.0.0.1", 0))
        x.connect(y.getsockname())
        y.connect(x.getsockname())
        y.settimeout(5)
        batch = [b"datagram %03d" % i for i in range(64)]
        results = ring.submit([(uring.OP_SEND, x.fileno(), m) for m in batch])
        sent = all(res == len(batch[i]) for i, res in results)
        received = [y.recv(100) for _ in batch]
        g.check(
            "io_uring",
            "64 sends in one system call, received by POSIX",
            sent and ring.enters == 1 and received == batch,
            f"{ring.enters} enters",
        )
        for m in batch:
            y.send(m)
        ring.submit([(uring.OP_RECV, x.fileno(), 100) for _ in batch])
        got = sorted(ring.received.values())
        g.check(
            "io_uring",
            "64 receives in one batch, sent by POSIX",
            got == sorted(batch),
            f"{len(got)} received",
        )
    finally:
        ring.close()
        x.close()
        y.close()


# --- the run --------------------------------------------------------------------------------------


def run(d: str, require: bool, json_out: str | None) -> int:
    missing = [tool for tool in ("curl", "openssl") if shutil.which(tool) is None]
    try:
        from bcir.hosted.crypto.openssl import OpenSSL
    except ImportError:
        missing.append("pyca/cryptography")
    with tempfile.TemporaryDirectory(prefix="bcir-transports-") as tmp:
        g = Gate(tmp)
        parts = [lambda g: _grammar(g, d), _edges, lambda g: _datagrams(g, require)]
        if missing:
            if require:
                g.findings.append(
                    f"UNAVAILABLE: required here and not installed: {', '.join(missing)}"
                )
            else:
                g.skipped.append(f"the peers did not run: {', '.join(missing)} not installed")
                FLOORS["curl"] = FLOORS["client"] = 0
        else:
            spec_path = os.path.join(_ROOT, "tools", "tls", "interop.py")
            import importlib.util

            spec = importlib.util.spec_from_file_location("bcir_tls_gate", spec_path)
            tls_gate = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tls_gate)
            pki, provider = tls_gate.Pki(tmp), OpenSSL()
            parts += [lambda g: _curl(g, pki, provider), lambda g: _client(g, pki, provider)]
        for part in parts:
            try:
                part(g)
            except Exception as exc:  # a traceback is a lost finding (L1)
                g.findings.append(
                    f"{getattr(part, '__name__', 'peers')}: {type(exc).__name__}: {exc}"
                )
    for key, least in FLOORS.items():
        if g.counts[key] < least:
            g.findings.append(f"INVALID-VACUOUS: {key} {g.counts[key]} is under the floor {least}")
    print("counts: " + ", ".join(f"{k} {v}" for k, v in g.counts.items()))
    for line in g.skipped:
        print(f"SKIPPED: {line}")
    if json_out:
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "counts": g.counts,
                    "findings": g.findings,
                    "skipped": g.skipped,
                    "verdict": "FAIL" if g.findings else "PASS",
                },
                fh,
                indent=1,
                sort_keys=True,
            )
            fh.write("\n")
    for line in g.findings[:50]:
        print(f"FAIL: {line}")
    print("PASS" if not g.findings else f"FAIL ({len(g.findings)} findings)")
    return 0 if not g.findings else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", metavar="DIR")
    group.add_argument("--run", metavar="DIR")
    ap.add_argument("--require-peers", action="store_true")
    ap.add_argument("--json-out", metavar="FILE")
    a = ap.parse_args(argv)
    return fetch(a.fetch) if a.fetch else run(a.run, a.require_peers, a.json_out)


if __name__ == "__main__":
    sys.exit(main())
