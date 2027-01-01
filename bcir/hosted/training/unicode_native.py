"""Explicit native Unicode backend. Keep the default training path dependency-free.

Pass an absolute path to a trusted locally built library and the independently
pinned SHA-256 of its immutable table image. Loading code is never automatic.
"""

from __future__ import annotations

import ctypes as c
import hashlib
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path

from ...asn1 import unicode_record
from ...model import Module, Resource
from ...registry_tool import RegistryInspector
from . import unicode_breaks, unicode_profiles, unicode_tables
from .unicode_normalize import normalization_id

U, L, P = c.c_uint32, c.c_size_t, c.c_void_p
MAX = 1 << 24
OPS = (
    "NFC",
    "NFD",
    "NFKC",
    "NFKD",
    "fold",
    "NFKC_CF",
    "NFC+LF",
    "clean",
    "lexical",
    "key",
    "shifted",
    "internal",
    "skeleton",
    "identifier",
    "punycode",
    "unpunycode",
    "ToUnicode",
    "ToASCII",
    "UTF8",
    "quick",
)


class View(c.Structure):
    _fields_ = [(n, P) for n in ("header", "rows", "pool", "pairs", "pages")] + [
        ("count", U),
        ("shift", U),
    ]


@dataclass(frozen=True)
class TextBatch:
    """A completed NFC+LF operation. Cuts are (scalar, UTF-8 byte) offsets."""

    source: tuple[bytes, ...]
    normalized: str
    tokens: tuple[int, ...]
    source_graphemes: tuple[tuple[int, int], ...]
    source_words: tuple[tuple[int, int], ...]
    graphemes: tuple[tuple[int, int], ...]
    words: tuple[tuple[int, int], ...]


class _Buffers(c.Structure):
    _fields_ = [(name, P) for name in ("tokens", "normalized", "source_g", "source_w", "g", "w")]


class _Counts(c.Structure):
    _fields_ = [(name, L) for name, _ in _Buffers._fields_]


class Ranks(c.Structure):
    _fields_ = [("rules", P), ("table", P), ("count", U), ("mask", U)]


class Span(c.Structure):
    _fields_ = [(key, U) for key in ("first", "last", "offset", "length")]


class Record(c.Structure):
    _fields_ = [("point", U), ("offset", U), ("length", U)]


def library(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("native library path must be absolute")
    lib = c.CDLL(str(path))
    for name, args in {
        "open": [P, P, L, P],
        "source": [P, P, L, P, P, L, P],
        "alias": [P, P, L, P, L, P, P],
        "canonical": [P, P, L, c.c_int, P, L, P],
        "lookup": [P, U],
        "apply": [P, U, U, P, L, P, P, L, P, P],
        "bytes": [P, L, P, L, P],
        "begin": [P, P, U],
        "feed": [P, P, L, U, P, L, P],
        "records": [P, P, L, P, L, P],
        "field": [P, L, P, L, U, U, P, P],
        "rank": [P, P, L, P, L],
        "encode": [P, P, L, U, P, P, P],
        "text_begin": [P, P, P, P, P, L, U],
        "text_feed": [P, P, L, U, P],
        "decode": [P, P, L, P, P, L, P],
        "fit": [P, L, P, L, U, U, c.c_uint64, P, P, L, P],
        "pages": [P, L, U, U, P, P, L, P],
    }.items():
        f = getattr(lib, "bcir_uc_" + name)
        f.argtypes = args
        f.restype = c.POINTER(U) if name == "lookup" else c.c_int
    lib.bcir_uc_text_size.argtypes = []
    lib.bcir_uc_text_size.restype = L
    return lib


def _check(status):
    if status:
        raise ValueError(f"native Unicode refusal {status}")


def _integers(items):
    data = array("I", items)
    return (U * len(data)).from_buffer(data)


def _scalar(cp):
    if type(cp) is not int or not 0 <= cp < 0x110000 or 0xD800 <= cp <= 0xDFFF:
        raise ValueError("expected a Unicode scalar")


class NativeUnicode:
    """One profile per instance. The C view borrows its own immutable copy."""

    def __init__(
        self,
        lib,
        image,
        digest,
        records=None,
        *,
        rid=1,
        generation=unicode_tables.GENERATION_SHA256,
    ):
        if (
            sys.byteorder != "little"
            or type(image) is not bytes
            or len(image) % 4
            or len(image) > 4 * MAX
        ):
            raise ValueError("invalid Unicode image")
        if (
            type(digest) is not str
            or len(digest) != 64
            or digest != hashlib.sha256(image).hexdigest()
        ):
            raise ValueError("native image digest mismatch")
        spec = unicode_profiles.catalog_pin(generation)
        if (
            image[32:64].hex() != spec.generation
            or image[96:128].hex() != spec.records
            or image[64:96].hex() != unicode_breaks.PINS_SHA256
        ):
            raise ValueError("stale native Unicode generation")
        if type(rid) is not int or not 1 <= rid < 2**32 - 1:
            raise ValueError("invalid Unicode RID")
        self.generation = generation
        self.lib = lib
        self._image = (U * (len(image) // 4)).from_buffer_copy(image)
        self.view = View()
        _check(
            lib.bcir_uc_open(
                c.byref(self.view), self._image, len(self._image), bytes.fromhex(digest)
            )
        )
        module = Module(name="unicode17")
        self.digest = digest
        self._records = records
        self._record_limit = (
            unicode_record.MAX_SHARDED_BYTES
            if spec == unicode_profiles.HANGUL_STORAGE
            else unicode_record.MAX_BYTES
        )
        self._count = L()
        self._index = (Record * spec.count)()
        self._bindings = []
        for i, (name, payload) in enumerate((("uc_tables", image), ("uc_records", records))):
            if payload is None:
                continue
            if i:
                if type(payload) is not bytes:
                    raise ValueError("expected canonical DER bytes")
                _check(
                    lib.bcir_uc_records(
                        c.byref(self.view),
                        payload,
                        len(payload),
                        self._index,
                        len(self._index),
                        c.byref(self._count),
                    )
                )
                if self._count.value != spec.count:
                    raise ValueError("incomplete native Unicode index")
            # Full digests govern admission. R11 generations invalidate an
            # existing view after a resource is replaced or its layout changes.
            binding = module.add_resource(
                Resource(
                    rid=rid + i,
                    name=name,
                    elem_bytes=1,
                    shape=(len(payload),),
                    align=1,
                    map_gen=self.view.shift if not i else 0,
                    data_gen=int.from_bytes(hashlib.sha256(payload).digest()[:4], "little"),
                )
            )
            self._bindings.append(binding)
        self.registry = RegistryInspector(module)

    def _live(self):
        if any(self.registry.module.resource(r.rid) != r for r in self._bindings):
            raise ValueError("stale Unicode registry binding")
        return c.byref(self.view)

    def lookup(self, point):
        _scalar(point)
        return tuple(self.lib.bcir_uc_lookup(self._live(), point)[:25])

    def source(self, raw, sha256):
        """Return source ranges over immutable pinned UnicodeData bytes, including Cs."""
        if type(raw) is not bytes or type(sha256) is not str or len(sha256) != 64:
            raise ValueError("expected UnicodeData bytes and SHA-256 pin")
        pin = bytes.fromhex(sha256)
        if len(pin) != 32:
            raise ValueError("invalid source pin")
        out = (Span * 65536)()
        n = L()
        _check(self.lib.bcir_uc_source(self._live(), raw, len(raw), pin, out, len(out), c.byref(n)))
        return (out[i] for i in range(n.value))

    def alias(self, scope, name):
        """p for property, its short name for a value, n for a typed name alias."""
        key = scope.encode("ascii")
        value = name.encode("utf-8")
        data = c.POINTER(U)()
        n = L()
        rc = self.lib.bcir_uc_alias(
            self._live(), key, len(key), value, len(value), c.byref(data), c.byref(n)
        )
        if rc == 4:
            return None
        _check(rc)
        return "".join(map(chr, data[: n.value]))

    def canonical_records(self, raw, *, allow_ber=False):
        if type(raw) is not bytes or len(raw) > self._record_limit or type(allow_ber) is not bool:
            raise ValueError("invalid record envelope")
        result = c.create_string_buffer(len(raw) + 4)
        size = L()
        _check(
            self.lib.bcir_uc_canonical(
                self._live(), raw, len(raw), allow_ber, result, len(result), c.byref(size)
            )
        )
        return result[: size.value]

    def field(self, point, tag):
        self._live()
        _scalar(point)
        if self._records is None or type(tag) is not int or tag not in range(19) or tag == 13:
            raise ValueError("no record stream or bad Unicode field")
        data = P()
        n = L()
        status = self.lib.bcir_uc_field(
            self._records,
            len(self._records),
            self._index,
            self._count,
            point,
            tag,
            c.byref(data),
            c.byref(n),
        )
        if status == 4:
            return None
        _check(status)
        return c.string_at(data, n.value)

    def _apply(self, operation, text, flags=0):
        if type(flags) is not int or not 0 <= flags <= 32:
            raise ValueError("invalid kernel flags")
        raw = text.encode("utf-8") if isinstance(text, str) else text
        if type(raw) is not bytes or len(raw) > MAX:
            raise ValueError("expected bounded UTF-8 input")
        op = OPS.index(operation)
        cap = max(64, len(raw))
        while True:
            work = (U * (4 * cap))()
            result = (U * cap)()
            n, diag = L(), U()
            status = self.lib.bcir_uc_apply(
                self._live(), op, flags, raw, len(raw), work, result, cap, c.byref(n), c.byref(diag)
            )
            if status != 2 or cap == MAX:
                _check(status)
                return result, n.value, bool(diag.value)
            cap = min(cap * 2, MAX)

    def run(self, operation, text, flags=0):
        result, n, diagnostic = self._apply(operation, text, flags)
        if operation in ("key", "shifted", "identifier", "quick"):
            return tuple(result[:n])
        value = _utf8(self.lib, result, n).decode()
        if operation in ("ToUnicode", "ToASCII", "clean"):
            return value, diagnostic
        return value

    def clean(self, text):
        return self.run("clean", text)

    def normalized_bytes(self, text):
        if not isinstance(text, str):
            raise ValueError("expected text")
        # In ASCII only CR and CRLF can change under the NFC+LF policy.
        # The registry must still be live before taking the no-work path.
        if text.isascii() and "\r" not in text:
            self._live()
            if len(text) > MAX:
                raise ValueError("native text budget exceeded")
            return text.encode("ascii")
        result, n, _ = self._apply("NFC+LF", text)
        return _utf8(self.lib, result, n)

    def boundaries(self, chunks, *, kind="grapheme"):
        word = ("grapheme", "word").index(kind)
        state = (c.c_uint64 * 32)()
        _check(self.lib.bcir_uc_begin(state, self._live(), word))

        def feed(data, final):
            self._live()
            if type(data) is not bytes or len(data) > MAX:
                raise ValueError("expected bounded UTF-8 chunks")
            out = (c.c_uint64 * (2 * (len(data) + 3)))()
            n = L()
            _check(
                self.lib.bcir_uc_feed(state, data, len(data), final, out, len(data) + 3, c.byref(n))
            )
            for i in range(n.value):
                yield out[2 * i], out[2 * i + 1]

        for chunk in chunks:
            yield from feed(chunk, 0)
        yield from feed(b"", 1)

    def fit(self, texts, *, vocab_size, min_frequency=2, work=1 << 32):
        from .bpe import BytePairTokenizer

        if (
            not isinstance(texts, (list, tuple))
            or not texts
            or type(vocab_size) is not int
            or not 260 <= vocab_size <= 65535
            or type(min_frequency) is not int
            or not 1 <= min_frequency < 2**32
            or type(work) is not int
            or not 0 < work < 2**64
        ):
            raise ValueError("invalid BPE training parameters")
        data = bytearray()
        ends = []
        for text in texts:
            if not text:
                raise ValueError("empty BPE document")
            data.extend(self.normalized_bytes(text))
            if len(data) > MAX:
                raise ValueError("native BPE document budget exceeded")
            ends.append(len(data))
        out = (U * (3 * (vocab_size - 260)))()
        n = L()
        _check(
            self.lib.bcir_uc_fit(
                bytes(data),
                len(data),
                _integers(ends),
                len(ends),
                vocab_size,
                min_frequency,
                work,
                None,
                out,
                len(out),
                c.byref(n),
            )
        )
        return BytePairTokenizer(tuple(tuple(out[i : i + 3]) for i in range(0, n.value, 3)))

    def tokenizer(self, tokenizer, *, strategy="auto"):
        return NativeTokenizer(self, tokenizer, strategy)


def _utf8(lib, result, n):
    raw = c.create_string_buffer(4 * n + 1)
    size = L()
    _check(lib.bcir_uc_bytes(result, n, raw, len(raw), c.byref(size)))
    return raw[: size.value]


class NativeTokenizer:
    def __init__(self, engine, tokenizer, strategy):
        from .bpe import BytePairTokenizer

        if (
            not isinstance(tokenizer, BytePairTokenizer)
            or tokenizer.normalization != normalization_id()
        ):
            raise ValueError("expected generation-bound byte_bpe.v2")
        engine._live()
        self.engine = engine
        if strategy not in ("auto", "heap", "passes"):
            raise ValueError("expected auto, heap or passes")
        self.strategy = strategy
        self.vocab_size = tokenizer.vocab_size
        count = len(tokenizer.merges)
        if count > 65535 - 260:
            raise ValueError("native rank budget exceeded")
        self._rules = _integers(x for triple in tokenizer.merges for x in triple)
        self._table = (U * (1 << max(1, (2 * count - 1).bit_length())))()
        self._plan = Ranks()
        _check(
            engine.lib.bcir_uc_rank(
                c.byref(self._plan), self._rules, count, self._table, len(self._table)
            )
        )

    def pipeline(self, chunks) -> TextBatch:
        """Feed immutable chunks without joining them. Retain source bytes for citation."""
        source = []
        size = 0
        for chunk in chunks:
            if type(chunk) is not bytes or len(chunk) > MAX - size or len(source) >= 65536:
                raise ValueError("expected bounded UTF-8 chunks")
            source.append(chunk)
            size += len(chunk)
        return self._text(tuple(source), size, details=True)

    def encode(self, text, *, add_bos=False, add_eos=False):
        if not isinstance(text, str):
            raise ValueError("expected text")
        data = text.encode("utf-8")
        if len(data) > MAX:
            raise ValueError("native token budget exceeded")
        ids = self._text((data,), len(data), details=False)
        return ([1] if add_bos else []) + ids + ([2] if add_eos else [])

    def _text(self, source, size, *, details):
        lib = self.engine.lib
        state = (c.c_uint64 * ((lib.bcir_uc_text_size() + 7) // 8))()
        passes = self.strategy == "passes"
        if self.strategy == "auto" and size >= 4096:
            passes = self._plan.count <= (256 if all(b.isascii() for b in source) else 32)
        cap = min(MAX, max(64, size + 1))
        while True:
            work = (U * (5 * cap))()
            tokens = (U * cap)()
            scalars = (U * cap)() if details else None
            cuts = [(c.c_uint64 * (2 * cap))() if details else None for _ in range(4)]
            buffers = _Buffers(
                *(c.addressof(a) if a is not None else None for a in (tokens, scalars, *cuts))
            )
            counts = _Counts()
            _check(
                lib.bcir_uc_text_begin(
                    state,
                    self.engine._live(),
                    c.byref(self._plan),
                    c.byref(buffers),
                    work,
                    cap,
                    int(passes),
                )
            )
            for i, chunk in enumerate(source or (b"",)):
                final = i + 1 >= len(source)
                status = lib.bcir_uc_text_feed(
                    state, chunk, len(chunk), int(final), c.byref(counts)
                )
                if status:
                    break
            # Canonical exclusions may expand the scalar and byte counts.
            # Replay the immutable chunks only on a capacity refusal.
            if status == 2 and cap < MAX:
                cap = min(MAX, 2 * cap)
                continue
            _check(status)
            self.engine._live()
            if not details:
                return tokens[: counts.tokens]

            def boundaries(data, n):
                return tuple((data[2 * i], data[2 * i + 1]) for i in range(n))

            return TextBatch(
                source,
                "".join(map(chr, scalars[: counts.normalized])),
                tuple(tokens[: counts.tokens]),
                *(
                    boundaries(a, n)
                    for a, n in zip(
                        cuts, (counts.source_g, counts.source_w, counts.g, counts.w), strict=True
                    )
                ),
            )

    def decode(self, ids):
        self.engine._live()
        if (
            not isinstance(ids, (tuple, list))
            or len(ids) > MAX
            or any(type(x) is not int or not 0 <= x < self.vocab_size for x in ids)
        ):
            raise ValueError("expected in-vocabulary IDs")
        raw = _integers(ids)
        stack = (U * (self._plan.count + 1))()
        cap = max(64, len(ids))
        while True:
            out = c.create_string_buffer(cap)
            n = L()
            status = self.engine.lib.bcir_uc_decode(
                c.byref(self._plan), raw, len(ids), stack, out, cap, c.byref(n)
            )
            if status != 2 or cap == MAX:
                _check(status)
                return out[: n.value].decode()
            cap = min(2 * cap, MAX)
