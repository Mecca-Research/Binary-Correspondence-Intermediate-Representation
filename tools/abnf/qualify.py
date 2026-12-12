#!/usr/bin/env python3
"""ABNF-9's qualification: the pinned grammars against independent parsers, and calibration.

    python3 tools/abnf/qualify.py --sources DIR --check     # re-run and compare with the record
    python3 tools/abnf/qualify.py --sources DIR --update    # rewrite QUALIFICATION.json

URI (RFC 3986), IMF (RFC 5322) and MIME (RFC 2045) are fetched by pin, never vendored, so their
qualification runs where the sources are (`tools/abnf/corpus.py --sources DIR --fetch` brings
them). Each row samples words of a root from the RFC's own grammar (`bcir.frontends.abnf.sample`)
and asks an implementation that shares nothing with this one -- Python's `urllib.parse` and `email`
-- what it reads. The two must agree on every word:

* `rfc3986 URI-reference` -- scheme, authority, path, query and fragment, against `urlsplit`;
* `rfc5322 addr-spec` (dot-atom forms) -- `email.utils.parseaddr` returns the address unchanged;
* `rfc2045 content` -- type, subtype and parameters, against `email`'s Content-Type reading;
* `rfc9112 HTTP-message` -- the framing corpus of `bcir/tests/test_abnf_qualify.py` with RFC
  3986's real rules for the request target, not the offline stand-in.

`calibration` measures ABNF-3's chart and ABNF-8's generated C over the same messages. It is wall
time on this host, so it is INDICATIVE and gates nothing (the measurement discipline: wall rows
are recorded, never gated).

Exit status: 0 when every row agrees (and, with --check, matches the record's counts), 1
otherwise, 2 on a usage or corpus error.
"""

from __future__ import annotations

import argparse
import email
import email.utils
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.frontends.abnf import corpus as C  # noqa: E402
from bcir.frontends.abnf import framing as F  # noqa: E402
from bcir.frontends.abnf import native as N  # noqa: E402
from bcir.frontends.abnf import recognize as RC  # noqa: E402
from bcir.frontends.abnf import sample as S  # noqa: E402

RECORD = os.path.join(C.CORPUS_DIR, "QUALIFICATION.json")
SCHEMA = "bcir.abnf.qualification/1"
SAMPLES = 200


def _texts(directory: str) -> dict:
    manifest = C.load_manifest()
    out = {}
    for source in manifest["sources"]:
        path = os.path.join(directory, f"{source['id']}.txt")
        with open(path, "rb") as fh:
            out[source["id"]] = C.source_grammar(source, fh.read(int(source["bytes"]) + 1))
    return out


def _nodes(tree, names):
    out = {}
    stack = [tree]
    while stack:
        n = stack.pop()
        rule = n.rule.lower()
        if rule in names and rule not in out:
            out[rule] = n
        stack.extend(reversed(n.children))
    return out


def _words(g, root, n, rng, keep=None):
    words = []
    tries = 0
    while len(words) < n and tries < n * 50:
        tries += 1
        w = S.sample(g, root, rng, longest=200)
        if w is not None and (keep is None or keep(w)):
            words.append(w)
    return words


def uri_row(texts, manifest, rng) -> dict:
    g = C.compose(texts, manifest, "rfc3986")
    c = RC.Compiled(g, "URI-reference")
    paths = ("path-abempty", "path-absolute", "path-rootless", "path-empty", "path-noscheme")
    agreed = 0
    words = _words(g, "URI-reference", SAMPLES, rng)
    for w in words:
        r = c.recognize(w, tree="any")  # every derivation spans the components alike
        assert r.accepted, w
        text = w.decode("ascii")
        nodes = _nodes(r.tree, {"scheme", "authority", "query", "fragment", *paths})
        mine = (
            text[nodes["scheme"].begin : nodes["scheme"].end].lower() if "scheme" in nodes else "",
            text[nodes["authority"].begin : nodes["authority"].end] if "authority" in nodes else "",
            next((text[nodes[p].begin : nodes[p].end] for p in paths if p in nodes), ""),
            text[nodes["query"].begin : nodes["query"].end] if "query" in nodes else "",
            text[nodes["fragment"].begin : nodes["fragment"].end] if "fragment" in nodes else "",
        )
        parts = urllib.parse.urlsplit(text)
        theirs = (parts.scheme, parts.netloc, parts.path, parts.query, parts.fragment)
        if mine != theirs:
            raise AssertionError(f"URI {text!r}: grammar {mine} != urlsplit {theirs}")
        agreed += 1
    return {
        "grammar": "rfc3986",
        "root": "URI-reference",
        "comparator": "urllib.parse.urlsplit",
        "checked": agreed,
        "agreed": agreed,
        "sampled": len(words),
    }


def addr_row(texts, manifest, rng) -> dict:
    """Dot-atom addr-specs: two words of `dot-atom-text` joined by "@", each address recognized by
    `addr-spec` before `email.utils.parseaddr` is asked (RFC 5322's obsolete forms make a free
    draw of `addr-spec` ambiguous and full of comments, which `parseaddr` reads differently by
    design, so the row qualifies the form a sender writes)."""
    g = C.compose(texts, manifest, "rfc5322")
    c = RC.Compiled(g, "addr-spec")
    locals_ = _words(g, "dot-atom-text", SAMPLES, rng)
    domains = _words(g, "dot-atom-text", SAMPLES, rng)
    agreed = 0
    for local, domain in zip(locals_, domains):
        w = local + b"@" + domain
        if not c.recognize(w).accepted:
            raise AssertionError(f"addr-spec {w!r} built from dot-atom-text is not an addr-spec")
        text = w.decode("ascii")
        if email.utils.parseaddr(text) != ("", text):
            raise AssertionError(
                f"addr-spec {text!r}: parseaddr gives {email.utils.parseaddr(text)}"
            )
        agreed += 1
    return {
        "grammar": "rfc5322",
        "root": "addr-spec (dot-atom-text @ dot-atom-text)",
        "comparator": "email.utils.parseaddr",
        "checked": agreed,
        "agreed": agreed,
        "sampled": len(locals_),
    }


def mime_row(texts, manifest, rng) -> dict:
    g = C.compose(texts, manifest, "rfc2045")
    c = RC.Compiled(g, "content")
    agreed = 0
    words = _words(g, "content", SAMPLES, rng)
    for w in words:
        r = c.recognize(w, tree="any")  # `text` is a discrete-type and a token: spans agree
        assert r.accepted, w
        text = w.decode("ascii")
        nodes = _nodes(r.tree, {"type", "subtype"})
        mine = (
            text[nodes["type"].begin : nodes["type"].end].lower()
            + "/"
            + text[nodes["subtype"].begin : nodes["subtype"].end].lower()
        )
        msg = email.message_from_string(text + "\r\n\r\n")
        theirs = msg.get_content_type()
        if mine != theirs:
            raise AssertionError(f"Content-Type {text!r}: grammar {mine} != email {theirs}")
        agreed += 1
    return {
        "grammar": "rfc2045",
        "root": "content",
        "comparator": "email.message.Message.get_content_type",
        "checked": agreed,
        "agreed": agreed,
        "sampled": len(words),
    }


def http_row(texts, manifest) -> dict:
    from bcir.tests import test_abnf_qualify as Q

    framer = F.Framer(C.compose(texts, manifest, "rfc9112"))
    agreed = 0
    for name, role, message, verdict, fragment in Q.SMUGGLING:
        f = framer.frame(message, role=role)
        if not (f.verdict == verdict and fragment in f.reason):
            raise AssertionError(f"{name}: {f.verdict} {f.reason}")
        agreed += 1
    for name, role, method, message, content, consumed in Q.ACCEPTED:
        f = framer.frame(message, role=role, request_method=method)
        if not (f.complete and f.content == content):
            raise AssertionError(f"{name}: {f.verdict} {f.reason}")
        agreed += 1
    for k in range(50):  # the stand-in's offline verdicts hold with RFC 3986's own rules
        target = ["/", "/a/b", "/a?b=c", "*", "http://e.org/p?q", "e.org:443"][k % 6]
        method = (
            "OPTIONS"
            if target == "*"
            else ("CONNECT" if ":" in target and "/" not in target else "GET")
        )
        msg = f"{method} {target} HTTP/1.1\r\nHost: e.org\r\n\r\n".encode()
        if not framer.frame(msg).complete:
            raise AssertionError(f"request target {target!r} refused")
        agreed += 1
    return {
        "grammar": "rfc9112",
        "root": "HTTP-message (framing, RFC 3986's rules)",
        "comparator": "the framing corpus (bcir/tests/test_abnf_qualify.py)",
        "checked": agreed,
        "agreed": agreed,
        "sampled": agreed,
    }


def calibration(vendored, manifest) -> dict:
    """Octets per second of ABNF-3's chart and ABNF-8's generated C over chunked bodies:
    INDICATIVE (wall time, this host)."""
    from bcir.toolchain import host_c_compiler

    http = C.compose(vendored, manifest, "rfc9112")
    rng = random.Random(9112)
    bodies = []
    for _ in range(40):
        chunks = b"".join(
            f"{n:x}\r\n".encode() + bytes(rng.randrange(33, 127) for _ in range(n)) + b"\r\n"
            for n in (rng.randint(1, 64) for _ in range(rng.randint(1, 6)))
        )
        bodies.append(chunks + b"0\r\n\r\n")
    total = sum(len(b) for b in bodies)
    rows = []
    chart = RC.Compiled(http, "chunked-body")
    t0 = time.perf_counter()
    for b in bodies:
        assert chart.recognize(b).accepted
    dt = time.perf_counter() - t0
    rows.append(
        {
            "realization": "ABNF-3 chart (Python)",
            "root": "chunked-body",
            "octets": total,
            "seconds": round(dt, 6),
            "octets_per_second": int(total / dt),
        }
    )
    cc = host_c_compiler()
    if cc:
        plan = N.Plan(http, "chunked-body")
        with tempfile.TemporaryDirectory() as d:
            for name, text in N.emit(plan, "cal").items():
                with open(os.path.join(d, name), "w", newline="\n") as fh:
                    fh.write(text)
            main = os.path.join(d, "main.c")
            with open(main, "w", newline="\n") as fh:
                fh.write(_CAL_MAIN)
            exe = os.path.join(d, "cal")
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O2",
                    "-I",
                    d,
                    "-I",
                    os.path.join(ROOT, "runtime", "c"),
                    os.path.join(d, "cal.c"),
                    os.path.join(d, "cal_abnf.c"),
                    main,
                    "-o",
                    exe,
                ],
                check=True,
                capture_output=True,
            )
            blob = b"".join(len(b).to_bytes(4, "little") + b for b in bodies)
            out = subprocess.run(
                [exe, "200"], input=blob, capture_output=True, check=True
            ).stdout.split()
            accepted, ns = int(out[0]), int(out[1])
            assert accepted == len(bodies) * 200
            rows.append(
                {
                    "realization": "ABNF-8 generated C",
                    "root": "chunked-body",
                    "octets": total * 200,
                    "seconds": round(ns / 1e9, 6),
                    "octets_per_second": int(total * 200 / (ns / 1e9)),
                }
            )
    return {
        "class": "wall",
        "status": "INDICATIVE",
        "host": f"{platform.machine()} {platform.system()}",
        "rows": rows,
    }


_CAL_MAIN = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
int cal_abnf_recognize(const uint8_t *, size_t, const size_t *, size_t, uint64_t *, int *);
int main(int argc, char **argv) {
    static uint8_t buf[1 << 20];
    size_t n = fread(buf, 1, sizeof buf, stdin), at, len;
    long reps = argc > 1 ? atol(argv[1]) : 1, r, ok = 0;
    struct timespec t0, t1;
    uint64_t off;
    int tr;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (r = 0; r < reps; r++)
        for (at = 0; at + 4 <= n; at += 4 + len) {
            len = buf[at] | buf[at + 1] << 8 | (size_t)buf[at + 2] << 16 | (size_t)buf[at + 3] << 24;
            ok += cal_abnf_recognize(buf + at + 4, len, NULL, 0, &off, &tr) == 2;
        }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("%ld %lld\n", ok, (long long)((t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec)));
    return 0;
}
"""


def run(directory: str) -> dict:
    manifest = C.load_manifest()
    texts = _texts(directory)
    rng = random.Random(3986)
    rows = [
        uri_row(texts, manifest, rng),
        addr_row(texts, manifest, rng),
        mime_row(texts, manifest, rng),
        http_row(texts, manifest),
    ]
    return {
        "schema": SCHEMA,
        "about": "ABNF-9's qualification: words of each pinned grammar's root, sampled from the RFC's "
        "own grammar, read by an independent implementation (python3 tools/abnf/qualify.py "
        "--sources DIR --update). The calibration is wall time, INDICATIVE, never a gate.",
        "rows": rows,
        "calibration": calibration(C.load_vendored(), manifest),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", metavar="DIR", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    args = ap.parse_args(argv)
    try:
        doc = run(args.sources)
    except AssertionError as exc:
        print(f"disagreement: {exc}", file=sys.stderr)
        return 1
    except (C.CorpusError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.update:
        with open(RECORD, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
        print(f"wrote {RECORD}")
        return 0
    with open(RECORD, encoding="utf-8") as fh:
        committed = json.load(fh)
    counts = lambda d: [(r["grammar"], r["checked"], r["agreed"]) for r in d["rows"]]  # noqa: E731
    if counts(doc) != counts(committed):
        print(f"qualification moved: {counts(doc)} != {counts(committed)}", file=sys.stderr)
        return 1
    print("qualification holds: " + ", ".join(f"{g} {a}/{c}" for g, c, a in counts(doc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
