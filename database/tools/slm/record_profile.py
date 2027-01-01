"""Pinned record profiles for the matched SLM-1 and transfer experiments. No host Unicode tables."""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unicode"))
import generation  # noqa: E402
import wire  # noqa: E402
from bcir.asn1 import unicode_record as der  # noqa: E402
from bcir.hosted.training.contracts import canonical_json  # noqa: E402
from bcir.hosted.training.bpe import BytePairTokenizer, _merge_sequence  # noqa: E402
from bcir.hosted.training.unicode_normalize import nfc_lf, packaged  # noqa: E402
from bcir.kbcir.byte_latent import decode_raw_bytes, encode_raw_sequence  # noqa: E402
from bcir.kbcir.sequence_interfaces import canonical_substring_candidate  # noqa: E402

from bcir.hosted.training.unicode_profiles import (
    LATIN,
    GREEK,
    CYRILLIC,
    ARMENIAN,
    GEORGIAN,
    HEBREW,
    ARABIC,
    SYRIAC,
    THAANA,
    NKO,
    DEVANAGARI,
    BENGALI,
    GURMUKHI,
    GUJARATI,
    ODIA,
    TAMIL,
    TELUGU,
    KANNADA,
    MALAYALAM,
    SINHALA,
    THAI,
    LAO,
    TIBETAN,
    HANGUL,
    REPERTOIRES,
    pinned,
)  # noqa: E402

GENERATION = LATIN.generation
RECORDS = LATIN.records
ID = "g-" + GENERATION[:16]
# The local policy orders mapped and ignored between deviation and refusal.
SEVERITY = ("valid", "deviation", "mapped", "ignored", "disallowed")
NORMALIZATION = "NFC+LF@17.0.0:" + GENERATION


def records(root, digest=GENERATION):
    spec = pinned(digest)
    key = "g-" + digest[:16]
    snap = generation.open_generation(root, key, expected_digest=digest)
    if snap.profile != spec.profile or snap.records_sha256 != spec.records:
        raise ValueError("stale Unicode generation")
    data = der.load_records(
        root / key / "data/records.der",
        records_sha256=spec.records,
        paged=der.MAX_RECORDS < spec.count <= 2 * der.MAX_RECORDS,
        sharded=spec.count > 2 * der.MAX_RECORDS,
    )
    rows = {v["codePoint"]: wire.row_of(v) for v in data}
    if len(rows) != spec.count:
        raise ValueError("incomplete record set")
    return rows


def binding(rows):
    """Do not let the shape of an alphabet authorize substituted features."""
    sha = hashlib.sha256()
    for cp in sorted(rows):
        row = rows[cp]
        if row["code_point"] != cp:
            raise ValueError("wrong scalar key")
        sha.update((wire.canonical_json(row) + "\n").encode())
    for spec in REPERTOIRES:
        if sha.hexdigest() == spec.rows:
            return spec
    raise ValueError("unrecognized character rows")


def raw_alignment(text):
    """Attach raw byte contributors to each NFC scalar, even after mark reordering.

    Canonical decomposition preserves the order among equal scalars. Queue their
    origins by code point, then consume the canonical decompositions of NFC output.
    Return the actual ranges, not a bounding box around unrelated intervening marks.
    """
    raw = encode_raw_sequence(text)
    nfd = packaged().engine
    origins = defaultdict(deque)
    i = 0
    while i < len(text):
        cp = text[i]
        end = i + 1
        if cp == "\r":
            if text[end : end + 1] == "\n":
                end += 1
            cp = "\n"
        span = (raw.references[i].byte_start, raw.references[end - 1].byte_end)
        for part in nfd.normalize("NFD", cp):
            origins[part].append(span)
        i = end
    for cp in nfc_lf(text):
        yield tuple(sorted({origins[part].popleft() for part in nfd.normalize("NFD", cp)}))
    if any(origins.values()):
        raise ValueError("unconsumed normalization input")


def alphabet(rows):
    """Atomic UTF-8 spellings fixed by the admitted repertoire, independent of text.

    Prefixes are internal nodes of the byte-merge graph. An exposed token must
    always represent complete scalars, including for characters absent from fit.
    """
    table = {b + 4: bytes([b]) for b in range(256)}
    by_bytes = {v: k for k, v in table.items()}
    merges = []
    for cp in sorted(rows):
        raw = chr(cp).encode()
        for end in range(2, len(raw) + 1):
            if raw[:end] not in by_bytes:
                tok = len(merges) + 260
                merges.append((by_bytes[raw[: end - 1]], 4 + raw[end - 1], tok))
                table[tok] = raw[:end]
                by_bytes[raw[:end]] = tok
    return merges, table, {chr(cp): by_bytes[chr(cp).encode()] for cp in rows}


def learn(texts, rows, vocab):
    """Weighted, train-only BPE on word, digit, punctuation and spacing runs."""
    merges, table, atomic = alphabet(rows)
    runs = Counter()
    for text in texts:
        runs.update(
            re.findall(
                r"[A-Za-z\u0080-\U0010ffff]+|[0-9]+|[ \t]+|\n|[^A-Za-z0-9\u0080-\U0010ffff \t\n]+",
                text,
            )
        )
    words = {s: [atomic[c] for c in s] for s in runs if len(s) > 1}
    index = defaultdict(set)
    counts = Counter()
    heap = []

    def adjust(s, sign):
        ids = words[s]
        for pair, count in Counter(zip(ids, ids[1:])).items():
            if sign > 0:
                index[pair].add(s)
            else:
                index[pair].remove(s)
            counts[pair] += count * sign * runs[s]
            if counts[pair] > 0:
                heapq.heappush(heap, (-counts[pair], pair))

    for s in words:
        adjust(s, 1)
    while 260 + len(merges) < vocab:
        if not heap:
            raise ValueError("too few training pairs")
        neg, pair = heapq.heappop(heap)
        if -neg != counts[pair]:
            continue
        candidate = table[pair[0]] + table[pair[1]]
        if len(candidate) > 64 or canonical_substring_candidate(candidate) != candidate:
            continue
        tok = 260 + len(merges)
        table[tok] = candidate
        merges.append((*pair, tok))
        for s in sorted(index[pair]):
            adjust(s, -1)
            words[s] = _merge_sequence(words[s], pair, tok)
            adjust(s, 1)
    if len(merges) + 260 != vocab:
        raise ValueError("vocabulary too small for scalar inventory")
    return BytePairTokenizer(tuple(merges))


def reduce_token(text, rows):
    group = [rows[ord(ch)] for ch in text]
    first = group[0]
    scripts = {x["script"] for x in group}
    return dict(
        gc=first["general_category"],
        script=first["script"] if len(scripts) == 1 else "MIXED",
        block=first["block"],
        ccc=max(x["ccc"] for x in group),
        uca=first["uca_primary"],
        confusable=first["confusable_class"],
        idna=max((x["idna_status"] for x in group), key=SEVERITY.index),
        identifier=first["identifier_status"],
        han=None,
        scalars=len(text),
    )


class UnicodeRecordInterface:
    """Experimental v2 record profile. Control-token inventory is intentionally empty."""

    def __init__(self, bpe, rows):
        if bpe.unversioned:
            raise ValueError("alignment requires v2")
        prefix, _, atomic = alphabet(rows)
        if tuple(bpe.merges[: len(prefix)]) != tuple(prefix):
            raise ValueError("invalid scalar alignment inventory")
        # In a prefix-only vocabulary every merge extends a UTF-8 lead
        # with a continuation byte. None can cross a scalar boundary.
        # Even one additional learned merge requires the ranked encoder.
        self._atomic = atomic if len(bpe.merges) == len(prefix) else None
        self.spec = binding(rows)
        self.bpe = bpe
        self.rows = rows
        # Enforce the size and special-ID boundary before materializing the
        # next node, including when loading externally supplied merge graphs.
        self.payload = {b + 4: bytes([b]) for b in range(256)}
        for left, right, tok in bpe.merges:
            if left not in self.payload or right not in self.payload:
                raise ValueError("special token used in merge")
            raw = self.payload[left] + self.payload[right]
            if len(raw) > 64:
                raise ValueError("oversized token")
            self.payload[tok] = raw
        self.features = {}
        for token, raw in self.payload.items():
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                if token >= 260 + len(prefix):
                    raise ValueError("alignment splits a scalar") from None
                continue
            if token >= 260 + len(prefix):
                left, right, _ = bpe.merges[token - 260]
                if (
                    left not in self.features
                    or right not in self.features
                    or canonical_substring_candidate(raw) != raw
                ):
                    raise ValueError("alignment is not canonical")
            self.features[token] = reduce_token(text, rows)

    def to_json(self):
        obj = self.bpe.to_dict() | dict(
            normalization="NFC+LF@17.0.0:" + self.spec.generation,
            alignment="scalar",
            records=self.spec.records,
            control_tokens=[],
        )
        return json.dumps(obj, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw, rows):
        obj = json.loads(raw)
        if (
            not isinstance(obj, dict)
            or obj.pop("alignment", None) != "scalar"
            or obj.get("schema") != "bcir.byte_bpe.v2"
        ):
            raise ValueError("missing v2 scalar alignment")
        spec = binding(rows)
        if (
            obj.pop("records", None) != spec.records
            or obj.get("normalization") != "NFC+LF@17.0.0:" + spec.generation
        ):
            raise ValueError("record or generation digest mismatch")
        if obj.pop("control_tokens", None) != []:
            raise ValueError("unexpected control inventory")
        obj["normalization"] = packaged().normalization
        profile = cls(BytePairTokenizer.from_json(canonical_json(obj)), rows)
        if profile.to_json() != raw:
            raise ValueError("noncanonical record profile")
        return profile

    @property
    def digest(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def encode(self, raw):
        if self._atomic is None:
            return self.encode_reference(raw)
        normalized = nfc_lf(decode_raw_bytes(raw, errors="strict"))
        self._admit(normalized)
        ids = [self._atomic[ch] for ch in normalized]
        self._validate(normalized, ids)
        return ids

    def encode_reference(self, raw):
        """Independent byte-merge path, also used for learned vocabularies."""
        text = decode_raw_bytes(raw, errors="strict")
        normalized = nfc_lf(text)
        self._admit(normalized)
        ids = self.bpe.encode(text)
        self._validate(normalized, ids)
        return ids

    def _admit(self, normalized):
        if any(ord(ch) not in self.rows for ch in normalized):
            raise ValueError("outside pinned record inventory")

    def _validate(self, normalized, ids):
        if (
            any(tok not in self.features for tok in ids)
            or b"".join(self.payload[tok] for tok in ids) != normalized.encode()
        ):
            raise ValueError("incomplete scalar alignment")

    def native_pipeline(self, engine):
        """Bind the scalar inventory once. The native engine checks its live registry per call."""
        if engine.generation != self.spec.generation:
            raise ValueError("mismatched record generation")
        tokenizer = engine.tokenizer(self.bpe)

        def execute(chunks):
            batch = tokenizer.pipeline(chunks)
            self._admit(batch.normalized)
            self._validate(batch.normalized, batch.tokens)
            return batch

        return execute

    def aligned(self, raw):
        ids = self.encode(raw)
        spans = iter(raw_alignment(raw.decode("utf-8")))
        offset = 0
        for tok in ids:
            end = offset + len(self.payload[tok])
            row = self.features[tok]
            ranges = tuple(sorted({seg for _ in range(row["scalars"]) for seg in next(spans)}))
            yield tok, (offset, end), ranges, row
            offset = end
        if next(spans, None) is not None:
            raise ValueError("lost normalization span")
