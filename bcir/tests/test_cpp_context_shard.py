"""PORT-8: the hosted C++ library's context-shard manifests and quiescent activation (`kbcir.context_shard`), at parity.

N9 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX6):
`runtime/cpp/bcir_context_shard.cpp` behind `bcir_context_shard.h` reads a context-shard manifest, a catalog and an
activation as the oracle's `from_json` reads them, writes their canonical JSON and digests, resolves a selector,
certifies an activation at a quiescent generation boundary with its rollback token, and verifies a payload.

What holds it here:

- **Parity on the documents.** Generated manifests of every kind, catalogs of shared and distinct selectors, and
  activations, each written with its keys in any order, any JSON whitespace and every escape form (short, `\\u` in
  either case, surrogate pairs, `\\/`), read back to the oracle's canonical octets and digest; and each with one or
  more faults (a field missing, unknown or renamed, a value of the wrong type, a boolean or float where an integer
  belongs, an integer one past its bound, a digest in upper case or one digit short, a name with a control
  character, past 4096 octets or holding lone surrogates, a kind whose format or classification disagrees, an entry
  that is no object or names a field it has not), refused for the reason the oracle gives first, word for word.
- **Parity on the JSON layer.** Documents mutated octet by octet, keys repeated (escaped and not), NaN and the
  infinities, integers at Python's 4300-digit conversion limit, nesting within and far past the bound, invalid UTF-8,
  a byte-order mark, the 16 MiB size bound on both sides: refused as the oracle refuses them, the JSON layer's kinds
  (its messages carry Python's own positions) by kind.
- **Parity on `resolve` and `certify_context_activation`.** Selectors that hit, miss or are no digest; activations
  whose generation trails, meets or passes the catalog's, manifests bound to another model or authored later,
  selections that do not match, first activations and rollbacks, quiescent or not: the oracle's activation, octet for
  octet, or its refusal.
- **Parity on `verify_context_payload`.** Payloads around the 1 MiB block, one octet short, long or different, a
  missing file and a directory.
- **Shared nothing.** Every canonical text the C++ writes is its own fixed point under `json.loads` and `json.dumps`
  and its digest is `hashlib`'s SHA-256 of it -- code that shares nothing with the oracle's `_canonical`.
- **The facade's contracts** run in `test_context_shard` itself: the oracle's octets and digests pinned, every
  refusal's words, the NULLs and short buffers, determinism and every allocation refused in turn.

Skips cleanly where no C++23 or C compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

from bcir._artifact_json import read_bounded_text
from bcir.kbcir.context_shard import (
    ContextShardActivation,
    ContextShardCatalog,
    ContextShardEntry,
    ContextShardManifest,
    certify_context_activation,
    verify_context_payload,
)
from bcir.tests.handoff_fixtures import compiler, cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: test_context_shard's closure in runtime/manifest.json (bcir_solver, and the
# runtime's one SHA-256 from bcir_base)
_SOURCES = ("test_context_shard.cpp", "bcir_context_shard.cpp")
_C_SOURCES = ("bcir_sha256.c",)
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers
_CC = compiler()

_MAX_JSON = 16 * 1024 * 1024
_MAX_DEPTH = 512  # BCIR_CS_MAX_DEPTH: deeper is refused as `json`
_INT_DIGITS = 4300  # Python's `int` conversion limit, which the C++ holds fixed
_STATUS = {
    "SIZE": 1,
    "TEXT": 2,
    "JSON": 3,
    "FIELDS": 4,
    "INVALID": 5,
    "ENTRY": 6,
    "LOOKUP": 7,
    "PAYLOAD": 8,
}
_LABEL = {
    "M": "context-shard manifest",
    "C": "context-shard catalog",
    "A": "context-shard activation",
}
_TYPE = {"M": ContextShardManifest, "C": ContextShardCatalog, "A": ContextShardActivation}
_KIND_FORMAT = {
    "bcirq8": "bcirq8-v1",
    "q8-table": "bcir-q8-table",
    "lora": "safetensors",
    "weight-delta": "safetensors",
    "execution-plan": "bcir-streampack",
}
_CLASSES = ("exact", "quantized", "approximate")
_I64 = (1 << 63) - 1


def _build(tmp: str) -> str | None:
    """`test_context_shard` built as the gate builds it, or None without the compilers or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or _CC is None or not _is_source_checkout():
        return None
    objects = []
    for source in _C_SOURCES:
        obj = os.path.join(tmp, source + ".o")
        argv = [_CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", _C, "-c"]
        argv += [os.path.join(_C, source), "-o", obj]
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        assert built.returncode == 0, f"{source} did not build:\n{built.stderr[-3000:]}"
        objects.append(obj)
    exe = os.path.join(tmp, "test_context_shard" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + objects + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_context_shard did not build: {exc}") from exc
    assert built.returncode == 0, f"test_context_shard did not build:\n{built.stderr[-3000:]}"
    return exe


# --- the driver's words ---------------------------------------------------------------------------------------------


def _hex(octets: bytes) -> str:
    return octets.hex() if octets else "-"


def _text(value: str) -> str:
    return _hex(value.encode("utf-8", "surrogatepass"))


def _err(status: str, diag: str) -> str:
    return f"ERR {_STATUS[status]} {_text(diag)}"


def _refusal(exc: Exception):
    """The driver's answer to the oracle's refusal: exact, or (for `ContextShardEntry(**row)`'s TypeError, whose
    words are Python's own) the status and the oracle's prefix."""
    if isinstance(exc, LookupError):
        return _err("LOOKUP", str(exc))
    message = str(exc)
    if message.endswith(f" exceeds {_MAX_JSON} bytes"):
        return _err("SIZE", message)
    if message.endswith(" is not UTF-8"):
        return _err("TEXT", message)
    if message.startswith("duplicate JSON key "):
        return _err("JSON", "duplicate")
    if message.startswith("non-finite JSON constant "):
        return _err("JSON", "nonfinite")
    if message.startswith("Exceeds the limit (") and "integer string conversion" in message:
        return _err("JSON", "digits")
    if message.startswith("invalid context-shard ") and " JSON: " in message:
        return _err("JSON", "json")
    if message.endswith(
        (" has missing or unknown fields", " has missing, unknown, or unbounded fields")
    ):
        return _err("FIELDS", message)
    if isinstance(exc.__cause__, TypeError):
        return ("prefix", f"ERR {_STATUS['ENTRY']} " + _text(message[: message.index(": ") + 2]))
    return _err("INVALID", message)


def _answer(oracle):
    try:
        return oracle()
    except (ValueError, LookupError) as exc:
        return _refusal(exc)


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="ascii") as fh:
        fh.writelines(words + "\n" for words, _ in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    got = run.stdout.splitlines()
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(
        _INT_DIGITS
    )  # the limit the C++ holds, whatever this process was started with
    try:
        want = [_answer(oracle) for _, oracle in cases]
    finally:
        sys.set_int_max_str_digits(limit)
    for k, (g, w) in enumerate(zip(got, want)):
        if isinstance(w, tuple):
            assert g.startswith(w[1]), (k, cases[k][0][:300], g[:300], w[1][:300])
        else:
            assert g == w, (k, cases[k][0][:300], g[:300], w[:300])
    assert len(got) == len(want), (len(got), len(want))
    return got


# --- writing JSON every way the grammar allows ----------------------------------------------------------------------

_WS = (" ", "\t", "\n", "\r")
_SHORT = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _space(rng: random.Random) -> str:
    return "".join(rng.choice(_WS) for _ in range(rng.choice((0, 0, 0, 1, 2))))


def _u(rng: random.Random, unit: int) -> str:
    spelled = f"{unit:04x}"
    return "\\u" + (spelled.upper() if rng.random() < 0.3 else spelled)


def _string(value: str, rng: random.Random) -> str:
    out = ['"']
    for ch in value:
        point = ord(ch)
        if ch in _SHORT and (point >= 0x20 or rng.random() < 0.6) and ch not in '"\\':
            out.append(_SHORT[ch])
        elif ch in '"\\':
            out.append(_SHORT[ch] if rng.random() < 0.8 else _u(rng, point))
        elif point < 0x20 or 0xD800 <= point <= 0xDFFF:
            out.append(_u(rng, point))
        elif ch == "/" and rng.random() < 0.5:
            out.append("\\/")
        elif rng.random() < 0.15:
            if point > 0xFFFF:
                point -= 0x10000
                out.append(_u(rng, 0xD800 + (point >> 10)) + _u(rng, 0xDC00 + (point & 0x3FF)))
            else:
                out.append(_u(rng, point))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _write(value, rng: random.Random) -> str:
    """`value` as JSON text: keys in any order, any whitespace, every escape form."""
    if value is None:
        return "null"
    if value is True or value is False:
        return "true" if value else "false"
    if isinstance(value, int):
        return "-0" if value == 0 and rng.random() < 0.1 else str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return _string(value, rng)
    if isinstance(value, dict):
        items = list(value.items())
        rng.shuffle(items)
        inner = ",".join(
            _space(rng)
            + _string(k, rng)
            + _space(rng)
            + ":"
            + _space(rng)
            + _write(v, rng)
            + _space(rng)
            for k, v in items
        )
        return "{" + (inner or _space(rng)) + "}"
    if isinstance(value, (list, tuple)):
        inner = ",".join(_space(rng) + _write(v, rng) + _space(rng) for v in value)
        return "[" + (inner or _space(rng)) + "]"
    if isinstance(value, _Raw):
        return value.text
    raise TypeError(value)


class _Raw:
    """A value written as given (NaN, an integer past Python's conversion limit, ...)."""

    def __init__(self, text: str) -> None:
        self.text = text


def _doc(value, rng: random.Random) -> bytes:
    return (_space(rng) + _write(value, rng) + _space(rng)).encode("utf-8")


# --- generated documents --------------------------------------------------------------------------------------------

# Code points from every class: printable ASCII, the quote, the backslash and the solidus, DEL, Latin-1, the two- and
# three-octet edges, the BMP's last and past it to U+10FFFF.
_POINTS = (
    0x20,
    0x22,
    0x2F,
    0x41,
    0x5C,
    0x7A,
    0x7E,
    0x7F,
    0x80,
    0xE9,
    0x7FF,
    0x800,
    0xFFFD,
    0xFFFF,
    0xE000,
    0x10000,
    0x1F600,
    0x10FFFF,
)


def _sha(rng: random.Random) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(64))


def _name(rng: random.Random) -> str:
    n = rng.choice((1, 1, 2, 5, 12, 40))
    return "".join(
        chr(rng.choice(_POINTS)) if rng.random() < 0.5 else rng.choice("abcxyz0129-_. ")
        for _ in range(n)
    )


def _long_name(rng: random.Random, octets: int) -> str:
    """A name of exactly `octets` UTF-8 octets, of characters of every width."""
    out, size = [], 0
    while size < octets:
        room = octets - size
        width = rng.choice([w for w in (1, 2, 3, 4) if w <= room])
        ch = {1: "r", 2: "é", 3: "€", 4: "\U0001f600"}[width]
        out.append(ch)
        size += width
    return "".join(out)


def _manifest(rng: random.Random) -> dict:
    kind = rng.choice(list(_KIND_FORMAT))
    cls = {"bcirq8": "quantized", "q8-table": "exact", "execution-plan": "exact"}.get(
        kind
    ) or rng.choice(_CLASSES)
    if kind == "lora":
        rank = rng.choice((1, 1 << 20, rng.randint(1, 1 << 20), rng.randint(1, 64)))
    else:
        rank = 0
    r = rng.random()
    revision = _long_name(rng, rng.choice((4096, 4095, 4093))) if r < 0.03 else _name(rng)
    return {
        "schema": "bcir.context_shard.v1",
        "shard_kind": kind,
        "tensor_format": _KIND_FORMAT[kind],
        "classification": cls,
        "payload_sha256": _sha(rng),
        "payload_bytes": rng.choice((1, 1 << 50, rng.randint(1, 1 << 50), rng.randint(1, 1 << 20))),
        "base_model_sha256": _sha(rng),
        "target_hardware_sha256": _sha(rng),
        "selector_sha256": _sha(rng),
        "provenance_sha256": _sha(rng),
        "certificate_sha256": _sha(rng),
        "source_revision": revision,
        "generation": rng.choice((1, _I64, rng.randint(1, _I64), rng.randint(1, 100))),
        "lora_rank": rank,
    }


def _bad_digest(rng: random.Random):
    good = _sha(rng)
    return rng.choice(
        (
            good.upper(),
            good[:63],
            good + "0",
            good[:63] + "g",
            "",
            None,
            7,
            True,
            [good],
            good[:63] + "é",  # 64 code points, not hex
        )
    )


def _bad_name(rng: random.Random):
    return rng.choice(
        (
            "",
            None,
            3,
            False,
            ["x"],
            "a\x00b",
            "\x1f",
            "tab\there",
            "x\ny",
            _long_name(rng, 4097),
            _long_name(rng, 4098),
            "ab\ud800c",
            "\udfff",
            "\ude00\ud83d\x01",  # a run of two, then a control character: the codec speaks first
            "ok\ud83dx\udc00",  # two lone surrogates apart
            "\ud800\ud800",  # two high surrogates: no pair
            "x" * 4096 + "\ud800",
        )
    )


def _bad_integer(rng: random.Random, low: int, high: int):
    return rng.choice(
        (low - 1, high + 1, -1, 2**64, -(2**63) - 1, True, False, 1.0, float(low), "1", None, [1])
    )


def _fault_manifest(doc: dict, rng: random.Random) -> dict:
    doc = dict(doc)
    for _ in range(rng.choice((1, 1, 1, 2, 3))):
        field = rng.choice(list(doc) + ["*"])
        r = rng.random()
        if field == "*":
            choice = rng.randrange(4)
            if choice == 0 and doc:
                del doc[rng.choice(list(doc))]
            elif choice == 1:
                doc["extra"] = 1
            elif choice == 2 and doc:
                key = rng.choice(list(doc))
                doc[key.upper()] = doc.pop(key)
            else:
                doc["schema"] = rng.choice(
                    ("bcir.context_shard.v2", "", None, "bcir.context_shard_catalog.v1")
                )
        elif field in ("shard_kind", "tensor_format", "classification"):
            pool = {
                "shard_kind": list(_KIND_FORMAT),
                "tensor_format": list(_KIND_FORMAT.values()),
                "classification": list(_CLASSES),
            }[field]
            doc[field] = (
                rng.choice(pool)
                if r < 0.6
                else (rng.choice(pool).upper() if r < 0.8 else _bad_name(rng))
            )
        elif field.endswith("_sha256"):
            doc[field] = _bad_digest(rng)
        elif field == "payload_bytes":
            doc[field] = _bad_integer(rng, 1, 1 << 50)
        elif field == "source_revision":
            doc[field] = _bad_name(rng)
        elif field == "generation":
            doc[field] = _bad_integer(rng, 1, _I64)
        elif field == "lora_rank":
            doc[field] = (
                rng.choice((0, 1, 7, 1 << 20)) if r < 0.6 else _bad_integer(rng, 0, 1 << 20)
            )
        elif field == "schema":
            doc[field] = rng.choice(("bcir.context_shard.v0", 1, None))
    return doc


def _entry(rng: random.Random, selectors: list) -> dict:
    row = {
        "selector_sha256": rng.choice(selectors),
        "shard_sha256": _sha(rng),
        "priority": rng.choice((0, 255, rng.randint(0, 255), 1)),
    }
    if rng.random() < 0.1:
        del row["priority"]  # its default
    return row


def _canonical_entries(rows: list) -> list:
    seen, out = set(), []
    for row in sorted(
        rows, key=lambda r: (r["selector_sha256"], -r.get("priority", 0), r["shard_sha256"])
    ):
        pair = (row["selector_sha256"], row["shard_sha256"])
        if pair not in seen:
            seen.add(pair)
            out.append(row)
    return out


def _catalog(rng: random.Random, *, base=None, hardware=None, generation=None, extra=()) -> dict:
    selectors = [_sha(rng) for _ in range(rng.choice((1, 2, 4)))]
    rows = [_entry(rng, selectors) for _ in range(rng.choice((1, 2, 3, 6, 12)))] + list(extra)
    return {
        "schema": "bcir.context_shard_catalog.v1",
        "base_model_sha256": base or _sha(rng),
        "target_hardware_sha256": hardware or _sha(rng),
        "generation": generation
        if generation is not None
        else rng.choice((1, rng.randint(1, 50), _I64)),
        "entries": _canonical_entries(rows),
    }


def _fault_catalog(doc: dict, rng: random.Random) -> dict:
    doc = dict(doc, entries=[dict(row) for row in doc["entries"]])
    for _ in range(rng.choice((1, 1, 2))):
        r = rng.random()
        rows = doc.get("entries") if isinstance(doc.get("entries"), list) else []
        if r < 0.12 and len(rows) > 1:
            k = rng.randrange(len(rows) - 1)
            rows[k], rows[k + 1] = (
                rows[k + 1],
                rows[k],
            )  # out of order (or the same key: still canonical)
        elif r < 0.22 and rows:
            twin = dict(rng.choice(rows))
            if rng.random() < 0.5:
                twin["priority"] = rng.randint(0, 255)
            rows.insert(rng.randrange(len(rows) + 1), twin)  # a selector/shard pair twice
        elif r < 0.45 and rows:
            row = rng.choice(rows)
            which = rng.randrange(7)
            if which == 0:
                row["priority"] = _bad_integer(rng, 0, 255)
            elif which == 1:
                row["selector_sha256"] = _bad_digest(rng)
            elif which == 2:
                row["shard_sha256"] = _bad_digest(rng)
            elif which == 3:
                row["x"] = 0  # a field the entry has not: TypeError
            elif which == 4:
                del row[
                    rng.choice(("selector_sha256", "shard_sha256"))
                ]  # a field it lacks: TypeError
            elif which == 5:
                rows[rows.index(row)] = rng.choice(
                    ([], "row", 3, None, [row])
                )  # no object: TypeError
            else:
                row["schema"] = "x"
        elif r < 0.55:
            doc["entries"] = rng.choice(([], {}, None, "entries", rows[0] if rows else 0))
        elif r < 0.65:
            doc["schema"] = rng.choice(
                ("bcir.context_shard_catalog.v0", "bcir.context_shard.v1", None)
            )
        elif r < 0.75:
            doc[rng.choice(("base_model_sha256", "target_hardware_sha256"))] = _bad_digest(rng)
        elif r < 0.85:
            doc["generation"] = _bad_integer(rng, 1, _I64)
        elif r < 0.92:
            del doc[rng.choice(list(doc))]
        else:
            doc["extra"] = []
    return doc


def _activation(rng: random.Random) -> dict:
    return {
        "schema": "bcir.context_shard_activation.v1",
        "catalog_sha256": _sha(rng),
        "selector_sha256": _sha(rng),
        "shard_sha256": _sha(rng),
        "previous_shard_sha256": "" if rng.random() < 0.3 else _sha(rng),
        "activation_generation": rng.choice((1, _I64, rng.randint(1, _I64), rng.randint(1, 100))),
        "rollback_token_sha256": _sha(rng),
    }


def _fault_activation(doc: dict, rng: random.Random) -> dict:
    doc = dict(doc)
    for _ in range(rng.choice((1, 1, 2))):
        field = rng.choice(list(doc) + ["*"])
        if field == "*":
            if rng.random() < 0.5 and doc:
                del doc[rng.choice(list(doc))]
            else:
                doc["x"] = None
        elif field == "schema":
            doc[field] = rng.choice(("bcir.context_shard_activation.v2", None))
        elif field == "activation_generation":
            doc[field] = _bad_integer(rng, 1, _I64)
        else:
            doc[field] = _bad_digest(rng)
    return doc


def _read(op: str, octets: bytes, tmp: str):
    """The oracle's own reading of a document (`read_context_shard_*`'s path: bounded, UTF-8, then `from_json`)."""
    path = os.path.join(tmp, "oracle.json")
    with open(path, "wb") as fh:
        fh.write(octets)
    return _TYPE[op].from_json(read_bounded_text(path, _LABEL[op], max_bytes=_MAX_JSON))


def _shown(op: str, value) -> str:
    if op == "C":
        return f"OK {_text(value.to_json())} {value.digest} {len(value.entries)}"
    return f"OK {_text(value.to_json())} {value.digest}"


def _doc_case(op: str, octets: bytes, tmp: str):
    return (f"{op} {_hex(octets)}", lambda: _shown(op, _read(op, octets, tmp)))


def _document_cases(rng: random.Random, tmp: str) -> list:
    cases = []
    for _ in range(500):
        doc = _manifest(rng)
        cases.append(_doc_case("M", _doc(doc, rng), tmp))
        cases.append(_doc_case("M", _doc(_fault_manifest(doc, rng), rng), tmp))
    for _ in range(300):
        doc = _catalog(rng)
        cases.append(_doc_case("C", _doc(doc, rng), tmp))
        cases.append(_doc_case("C", _doc(_fault_catalog(doc, rng), rng), tmp))
    for _ in range(200):
        doc = _activation(rng)
        cases.append(_doc_case("A", _doc(doc, rng), tmp))
        cases.append(_doc_case("A", _doc(_fault_activation(doc, rng), rng), tmp))
    # every kind under every classification, with and without a rank: the laws joining the three fields
    for kind in _KIND_FORMAT:
        for cls in _CLASSES:
            for rank in (0, 1):
                doc = dict(_manifest(rng), shard_kind=kind, tensor_format=_KIND_FORMAT[kind])
                cases.append(
                    _doc_case("M", _doc(dict(doc, classification=cls, lora_rank=rank), rng), tmp)
                )
    for root in ([], "x", 1, None, True, [_manifest(rng)]):  # a root that is no object
        for op in "MCA":
            cases.append(_doc_case(op, _doc(root, rng), tmp))
    # a catalog's inventory at its bound, and one entry past it
    for n in (65536, 65537):
        rows = [
            {"selector_sha256": f"{k:064x}", "shard_sha256": "5" * 64, "priority": 0}
            for k in range(n)
        ]
        doc = dict(_catalog(rng), entries=rows)
        cases.append(_doc_case("C", json.dumps(doc, separators=(",", ":")).encode(), tmp))
    return cases


# --- the JSON layer -------------------------------------------------------------------------------------------------

_INSERT = b'{}[]",:0123456789-+.eE \t\n\\/ntfalsrueu\x80\xc0\xff\x00\x1f'
# octets no UTF-8 decoder takes: a surrogate, overlong forms (both two-octet leads that are never valid, U+07FF in
# three octets, U+FFFF in four), past U+10FFFF, a continuation missing or cut off
_BAD_UTF8 = (
    b"\xed\xa0\x80",
    b"\xc0\xaf",
    b"\xc1\xbf",
    b"\xf4\x90\x80\x80",
    b"\xe0\x80",
    b"\xe0\x9f\xbf",
    b"\xf0\x8f\xbf\xbf",
    b"\xc3(",
    b"\xe2\x82(",
    b"\xf0\x9f\x98",
)


def _mutate(octets: bytes, rng: random.Random) -> bytes:
    data = bytearray(octets)
    for _ in range(rng.choice((1, 1, 2, 3))):
        r = rng.random()
        at = rng.randrange(len(data) + 1)
        if r < 0.35 and data:
            del data[min(at, len(data) - 1)]
        elif r < 0.7:
            data[at:at] = bytes((rng.choice(_INSERT),))
        elif data:
            data[min(at, len(data) - 1)] = rng.choice(_INSERT)
    return bytes(data)


def _json_cases(rng: random.Random, tmp: str) -> list:
    cases = []
    for _ in range(700):
        op = rng.choice("MCA")
        doc = {"M": _manifest, "C": _catalog, "A": _activation}[op](rng)
        cases.append(_doc_case(op, _mutate(_doc(doc, rng), rng), tmp))
    for _ in range(250):
        op = rng.choice("MCA")
        doc = {"M": _manifest, "C": _catalog, "A": _activation}[op](rng)
        key = rng.choice(list(doc))
        r = rng.random()
        if r < 0.3:  # a key twice: as written, or escaped
            text = _write(doc, rng)
            twin = (
                _string(key, rng)
                if rng.random() < 0.5
                else '"' + "".join(_u(rng, ord(c)) for c in key) + '"'
            )
            octets = (text[:-1] + "," + twin + ":" + _write(doc[key], rng) + "}").encode("utf-8")
        elif r < 0.5:
            doc[key] = _Raw(rng.choice(("NaN", "Infinity", "-Infinity", "[NaN]", '{"a":Infinity}')))
            octets = _doc(doc, rng)
        elif r < 0.65:
            digits = rng.choice((_INT_DIGITS, _INT_DIGITS + 1, _INT_DIGITS + 100))
            number = rng.choice("123456789") + "".join(
                rng.choice("0123456789") for _ in range(digits - 1)
            )
            doc[key] = _Raw(rng.choice(("", "-")) + number + rng.choice(("", "", ".5", "e3")))
            octets = _doc(doc, rng)
        elif r < 0.8:  # nesting within the bound, and far past it (the oracle's `max_depth` law)
            depth = rng.choice((1, 50, _MAX_DEPTH - 1, 100_000))
            doc[key] = _Raw("[" * depth + "]" * depth)
            octets = _doc(doc, rng)
        elif r < 0.85:
            octets = b"\xef\xbb\xbf" + _doc(doc, rng)  # a byte-order mark is no JSON whitespace
        elif r < 0.9:
            octets = _doc(doc, rng) + rng.choice((b" x", b"{}", b"\x0c", b"\x00"))
        else:
            octets = _doc(doc, rng)
            at = rng.randrange(len(octets) + 1)
            octets = octets[:at] + rng.choice(_BAD_UTF8) + octets[at:]
        cases.append(_doc_case(op, octets, tmp))
    # the nesting bound on both sides of it, the same on every host: a value 511 and 512 arrays deep in the manifest's
    # object (512 and 513 containers), and far past it -- Python 3.14's recursion bound follows the C stack, so before
    # the oracle's own law a deep document's verdict was the host's
    for depth in (511, 512, 2000, 100_000):
        doc = dict(_manifest(rng), source_revision=_Raw("[" * depth + "]" * depth))
        cases.append(_doc_case("M", _doc(doc, rng), tmp))
    # each malformed form once at least, inside a string and between tokens
    for bad in _BAD_UTF8:
        text = json.dumps(dict(_manifest(rng), source_revision="r"), separators=(",", ":")).encode()
        assert text.count(b'"r"') == 1, text
        cases.append(_doc_case("M", text.replace(b'"r"', b'"r' + bad + b'"', 1), tmp))
        cases.append(_doc_case("M", text.replace(b"{", b"{" + bad, 1), tmp))
    return cases


# --- resolve and certify --------------------------------------------------------------------------------------------


def _resolve_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(300):
        catalog = ContextShardCatalog.from_json(json.dumps(_catalog(rng)))
        r = rng.random()
        if r < 0.5:
            selector = rng.choice(catalog.entries).selector_sha256
        elif r < 0.75:
            selector = _sha(rng)
        elif r < 0.95:
            selector = rng.choice(
                ("", "0" * 63, catalog.entries[0].selector_sha256.upper(), "x" * 64, "é" * 64)
            )
        else:
            selector = None

        def oracle(catalog=catalog, selector=selector):
            row = catalog.resolve(selector)
            return f"OK {catalog.entries.index(row)}"

        words = "~" if selector is None else _text(selector)
        cases.append((f"R {_text(catalog.to_json())} {words}", oracle))
    return cases


def _certify_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(600):
        m = _manifest(rng)
        generation = rng.randint(1, 40)
        m["generation"] = rng.choice((generation, rng.randint(1, generation), generation + 1, 1))
        if rng.random() < 0.1:
            m["base_model_sha256" if rng.random() < 0.5 else "target_hardware_sha256"] = _sha(rng)
            bound = False
        else:
            bound = True
        manifest = ContextShardManifest.from_json(json.dumps(m))
        rows = []
        other = None
        if (
            rng.random() < 0.1
        ):  # the manifest's digest under another selector, and that selector asked for
            other = _sha(rng)
            rows.append(
                {"selector_sha256": other, "shard_sha256": manifest.digest, "priority": 255}
            )
        r = rng.random()
        if r < 0.75:
            rows.append(
                {
                    "selector_sha256": m["selector_sha256"],
                    "shard_sha256": manifest.digest,
                    "priority": rng.randint(0, 255),
                }
            )
        elif r < 0.85:
            rows.append(
                {
                    "selector_sha256": m["selector_sha256"],
                    "shard_sha256": _sha(rng),
                    "priority": 255,
                }
            )
        doc = _catalog(rng, generation=generation, extra=rows)
        if bound:
            doc["base_model_sha256"] = m["base_model_sha256"]
            doc["target_hardware_sha256"] = m["target_hardware_sha256"]
        else:
            doc["base_model_sha256"] = m["base_model_sha256"] if rng.random() < 0.5 else _sha(rng)
        catalog = ContextShardCatalog.from_json(json.dumps(doc))
        r = rng.random()
        if other is not None:
            selector = other
        elif r < 0.8:
            selector = m["selector_sha256"]
        elif r < 0.9:
            selector = rng.choice(catalog.entries).selector_sha256
        elif r < 0.95:
            selector = _sha(rng)
        else:
            selector = rng.choice(("", m["selector_sha256"].upper(), None))
        r = rng.random()
        current = (
            "~"
            if r < 0.2
            else ("" if r < 0.35 else (_sha(rng) if r < 0.9 else rng.choice(("x", "A" * 64))))
        )
        r = rng.random()
        if r < 0.75:
            act = generation + rng.choice((1, 1, 2, 1000))
        elif r < 0.85:
            act = rng.choice((generation, generation - 1, 1))
        elif r < 0.95:
            act = _I64
        else:
            act = rng.choice((0, -1, -(2**63)))
        quiescent = 1 if rng.random() < 0.9 else rng.choice((0, 2))

        def oracle(
            catalog=catalog,
            manifest=manifest,
            selector=selector,
            current=current,
            act=act,
            q=quiescent,
        ):
            kwargs = {} if current == "~" else {"current_shard_sha256": current}
            a = certify_context_activation(
                catalog,
                manifest,
                selector,
                activation_generation=act,
                quiescent={1: True, 0: False}.get(q, q),
                **kwargs,
            )
            return f"OK {_text(a.to_json())} {a.digest}"

        sel = "~" if selector is None else _text(selector)
        cur = "~" if current == "~" else _text(current)
        cases.append(
            (
                f"X {_text(catalog.to_json())} {_text(manifest.to_json())} {sel} {cur} {act} {quiescent}",
                oracle,
            )
        )
    return cases


# --- the payload ----------------------------------------------------------------------------------------------------


def _payload(oracle):
    """`verify_context_payload`'s refusals are the facade's PAYLOAD (the oracle raises a plain ValueError)."""

    def answer():
        try:
            return oracle()
        except ValueError as exc:
            return _err("PAYLOAD", str(exc))

    return answer


def _payload_cases(rng: random.Random, tmp: str) -> list:
    cases = []
    block = 1 << 20
    for size in (0, 1, 4096, block - 1, block, block + 1, 3 * block + 7):
        payload = bytes(rng.getrandbits(8) for _ in range(min(size, 64))) * (size // 64 + 1)
        payload = payload[:size]
        path = os.path.join(tmp, f"payload-{size}.bin")
        with open(path, "wb") as fh:
            fh.write(payload)
        digest = hashlib.sha256(payload).hexdigest()
        for declared, named in (
            (max(size, 1), digest),
            (max(size - 1, 1), digest),
            (size + 1, digest),
            (max(size, 1), _sha(rng)),
        ):
            m = _manifest(rng)
            m["payload_bytes"], m["payload_sha256"] = declared, named
            manifest = ContextShardManifest.from_json(json.dumps(m))

            def oracle(manifest=manifest, path=path):
                verify_context_payload(manifest, path)
                return "OK"

            cases.append((f"P {_text(manifest.to_json())} {_text(path)}", _payload(oracle)))
    manifest = ContextShardManifest.from_json(json.dumps(_manifest(rng)))
    missing = os.path.join(tmp, "no-such-payload.bin")

    def missing_oracle():
        verify_context_payload(manifest, missing)
        return "OK"

    cases.append((f"P {_text(manifest.to_json())} {_text(missing)}", _payload(missing_oracle)))
    if (
        os.name != "nt"
    ):  # a directory: Python's `open` refuses it by name; Windows words it as a permission error
        directory = os.path.join(tmp, "a-directory")
        os.makedirs(directory, exist_ok=True)

        def directory_oracle():
            verify_context_payload(manifest, directory)
            return "OK"

        cases.append(
            (f"P {_text(manifest.to_json())} {_text(directory)}", _payload(directory_oracle))
        )
    return cases


# --- the tests ------------------------------------------------------------------------------------------------------


def _fixed_point(got: list, cases: list) -> int:
    """Every canonical text the C++ wrote is its own fixed point under `json`, its digest `hashlib`'s."""
    n = 0
    for (words, _), line in zip(cases, got):
        if words[0] in "MCAX" and line.startswith("OK "):
            parts = line.split()
            text = bytes.fromhex(parts[1]).decode("utf-8")
            assert json.dumps(json.loads(text), sort_keys=True, separators=(",", ":")) == text
            assert hashlib.sha256(text.encode("utf-8")).hexdigest() == parts[2]
            n += 1
    return n


def test_the_cpp_reads_and_writes_the_documents_as_the_oracle():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _document_cases(random.Random(31), tmp)
        got = _parity(exe, tmp, cases)
        assert _fixed_point(got, cases) > 900
        statuses = {line.split()[1] for line in got if line.startswith("ERR ")}
        assert {"4", "5", "6"} <= statuses, statuses
        assert (
            got[-2].startswith("OK ")
            and got[-2].endswith(" 65536")
            and got[-1].startswith("ERR 4 ")
        )
        messages = {
            bytes.fromhex(line.split()[2]).decode() for line in got if line.startswith("ERR 5 ")
        }
        for words in (
            "surrogates not allowed",
            "must be one of",
            "requires tensor_format",
            "canonical selector",
            "duplicate selector/shard",
            "must be an integer in",
            "bounded, control-free",
        ):
            assert any(words in m for m in messages), words


def test_the_oracle_bounds_nesting_alike_on_every_host():
    """The oracle's JSON layer refuses a container past 512 deep as `json`, as the C++ does, whatever the host's stack
    (Python 3.14 and later bound recursion by the C stack, which differs between hosts); and a violation earlier in
    parse order -- a constant, an over-long integer, a closed object's duplicate key -- is still the one refused."""
    from bcir.kbcir.context_shard import ContextShardManifest

    def refusal(text: str) -> str:
        try:
            ContextShardManifest.from_json(text)
        except ValueError as exc:
            return str(exc)
        return ""

    def deep(n: int, before: str = "") -> str:
        return '{"schema":"x",' + before + '"lora_rank":' + "[" * n + "]" * n + "}"

    assert "nested deeper than 512" not in refusal(deep(511))
    for n in (512, 4096, 1_000_000):
        assert refusal(deep(n)).endswith("JSON: nested deeper than 512 containers"), n
    assert refusal(deep(600, '"a":NaN,')).startswith("non-finite JSON constant")
    assert refusal(deep(600, '"a":' + "9" * 4301 + ",")).startswith("Exceeds the limit (")
    assert refusal(deep(600, '"a":{"k":1,"k":2},')).startswith("duplicate JSON key")
    # a bracket inside a string opens nothing
    assert "nested" not in refusal('{"schema":"' + "[" * 600 + '"}')


def test_the_cpp_json_layer_refuses_as_the_oracle():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(37)
        cases = _json_cases(rng, tmp)
        # the size bound on both sides of it: 16 MiB of a valid manifest padded with whitespace, and one octet more
        body = json.dumps(_manifest(rng)).encode()
        cases.append(_doc_case("M", body + b" " * (_MAX_JSON - len(body)), tmp))
        cases.append(_doc_case("M", body + b" " * (_MAX_JSON - len(body) + 1), tmp))
        got = _parity(exe, tmp, cases)
        diags = {
            bytes.fromhex(line.split()[2]).decode() for line in got if line.startswith("ERR 3 ")
        }
        assert diags == {"json", "duplicate", "nonfinite", "digits"}, diags
        statuses = {line.split()[1] for line in got if line.startswith("ERR ")}
        assert {"1", "2", "3", "4", "5"} <= statuses, statuses
        assert sum(line.startswith("OK ") for line in got) > 20


def test_the_cpp_resolves_and_certifies_as_the_oracle():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(41)
        cases = _resolve_cases(rng) + _certify_cases(rng)
        got = _parity(exe, tmp, cases)
        resolved = [line for (words, _), line in zip(cases, got) if words[0] == "R"]
        certified = [line for (words, _), line in zip(cases, got) if words[0] == "X"]
        assert sum(line.startswith("OK ") for line in resolved) > 100
        assert any(line.startswith("ERR 7 ") for line in resolved)
        assert sum(line.startswith("OK ") for line in certified) > 120
        messages = {
            bytes.fromhex(line.split()[2]).decode()
            for line in certified
            if line.startswith("ERR 5 ")
        }
        for words in (
            "quiescent",
            "advance beyond",
            "model/hardware",
            "authored after",
            "does not match",
            "current context shard",
            "activation generation must be an integer",
        ):
            assert any(words in m for m in messages), words
        assert _fixed_point(got, cases) > 100  # every activation certified


def test_the_cpp_verifies_the_payload_as_the_oracle():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _payload_cases(random.Random(43), tmp)
        got = _parity(exe, tmp, cases)
        # every size but the empty one, declared and named right -- and one octet short of size 1, which is size 1
        assert sum(line == "OK" for line in got) == 7
        assert any(line.startswith("ERR 8 ") for line in got)


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_context_shard: OK", run.stdout


def test_the_oracle_pins_the_contracts_octets():
    """The digests `test_context_shard` pins are the oracle's (the C++ pins them; this holds the pin to the oracle)."""
    h = lambda c: c * 64  # noqa: E731
    m = ContextShardManifest(
        "lora",
        "safetensors",
        "approximate",
        h("1"),
        4096,
        h("2"),
        h("3"),
        h("4"),
        h("5"),
        h("6"),
        'rev é\x7f\U0001f600 "q\\',
        2,
        lora_rank=8,
    )
    assert m.digest == "beabeb3240e88506110903c358e427f52518e6ebb85d2191421603d02f24ecf2"
    c = ContextShardCatalog(
        h("2"),
        h("3"),
        5,
        (
            ContextShardEntry(h("4"), m.digest, 9),
            ContextShardEntry(h("4"), h("8"), 3),
            ContextShardEntry(h("a"), h("9")),
        ),
    )
    assert c.digest == "3e7ee1ffb4e5be27739934c3ea067a2cc8632d0a5395875f96de4f1b20820477"
    a = certify_context_activation(
        c, m, h("4"), current_shard_sha256=h("7"), activation_generation=6, quiescent=True
    )
    assert a.digest == "076ef1a7aa2c6977d15d3ef8ae180cae03f30ad63f26ec2fff38e585b470cc01"
    first = certify_context_activation(c, m, h("4"), activation_generation=9, quiescent=True)
    assert (
        first.rollback_token_sha256
        == "d4e6feea140e502cfefc7fc1001ab67f7a13207b6a73d6d904a50d587b2115f9"
    )
    assert first.digest == "bbb8808047ab3d2b1a88f63a95c33a3ba0b72a3bde6193af81c2fe93b5c68776"
    assert hashlib.sha256(b"p" * 4096).hexdigest() == (
        "4a12b1810a1372005540c84ba00e0fbb8c3199892b475fb89594a6cceb8ec422"
    )
