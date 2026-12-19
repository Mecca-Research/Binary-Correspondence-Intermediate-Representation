"""Build the Unicode 17 IDNA tables and read the seven-column IdnaTestV2 grammar."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple

import casing
import fetch
import normalize
import properties
import ucd
from bcir.hosted.training.unicode_idna import IDNA, Entry, Result

TABLE = "IdnaMappingTable.txt"
TESTS = "IdnaTestV2.txt"
JOINING = "DerivedJoiningType.txt"
ROWS = {TABLE: 9262, TESTS: 6391, JOINING: 542}
TOTALS = {"valid": 152965, "ignored": 294, "mapped": 6377, "deviation": 4, "disallowed": 954472}
_COLUMNS = "source toUnicode toUnicodeStatus toAsciiN toAsciiNStatus toAsciiT toAsciiTStatus"
_CODES = frozenset("P4 V1 V2 V3 V4 V5 V6 V7 U1 A3 A4_1 A4_2 B1 B2 B3 B4 B5 B6 C1 C2 X4_2".split())
_ESCAPE = re.compile(r"\\(?:u([0-9A-Fa-f]{4})|x\{([0-9A-Fa-f]{1,6})\})")


class Vector(NamedTuple):
    line: int
    source: str
    unicode: Result
    ascii: Result


def _table(data: bytes):
    starts, entries = [], []
    counts = Counter()
    next_point = 0
    for line, key, field, offset in properties.rows(TABLE, data):
        at = f"{TABLE}:{line}"
        status, *extra = (s.strip(b" ") for s in field.split(b";"))
        kind = status.decode("ascii")
        first, last = ucd.property_range(key, at)
        if first != next_point:
            raise ValueError(f"{at}: byte 0: gap or overlap in IDNA mapping")
        next_point = last + 1
        mapping = ""
        if kind in ("mapped", "deviation"):
            tokens = extra[0].split(b" ") if extra and extra[0] else []
            if (
                len(extra) != 1
                or len(tokens) > 18
                or not all(casing.SCALAR.fullmatch(t) for t in tokens)
                or (not tokens and (kind, first, last) != ("deviation", 0x200C, 0x200D))
            ):
                raise ValueError(f"{at}: byte {offset}: invalid mapping sequence")
            mapping = "".join(chr(int(t, 16)) for t in tokens)
        elif kind not in TOTALS or (
            extra and not (kind == "valid" and extra in ([b"", b"NV8"], [b"", b"XV8"]))
        ):
            raise ValueError(f"{at}: byte {offset}: invalid status or extra field")
        starts.append(first)
        entries.append(Entry(kind, mapping))
        counts[kind] += last - first + 1
    if next_point != 0x110000 or len(starts) != ROWS[TABLE] or counts != TOTALS:
        raise ValueError(f"{TABLE}: incomplete mapping inventory")
    return tuple(starts), tuple(entries)


def _joining(data: bytes):
    spans = []
    for line, key, value, offset in properties.rows(
        JOINING, data, b"# @missing: 0000..10FFFF; Non_Joining"
    ):
        at = f"{JOINING}:{line}"
        first, last = ucd.property_range(key, at)
        if value not in (b"L", b"D", b"R", b"T", b"C") or (first <= 0xDFFF and last >= 0xD800):
            raise ValueError(f"{at}: byte {offset}: invalid joining type or range")
        spans.append((first, last, value.decode(), line))
    totals = {"C": 7, "D": 615, "L": 5, "R": 153, "T": 2224}
    # One overlap domain, including ranges of distinct joining types.
    tuple(properties.runs(JOINING, {"jt": spans}, totals, ROWS[JOINING]))
    return MappingProxyType({p: k for a, b, k, _ in spans for p in range(a, b + 1)})


def _text(field: str, at: str) -> str:
    if field == '""':
        return ""
    result = []
    i = 0
    while i < len(field):
        if field[i] == "\\":
            match = _ESCAPE.match(field, i)
            if not match or (point := int(match[1] or match[2], 16)) > 0x10FFFF:
                raise ValueError(f"{at}: invalid escape")
            # Keep the two explicitly ill-formed vectors for negative tests.
            result.append(chr(point))
            i = match.end()
        else:
            result.append(field[i])
            i += 1
    return "".join(result)


def _errors(field: str, at: str, fallback: bool = False) -> bool:
    if not field:
        return fallback
    if field == "[]":
        return False
    codes = field[1:-1].split(", ")
    if not (
        field.startswith("[")
        and field.endswith("]")
        and set(codes) <= _CODES
        and len(codes) == len(set(codes))
    ):
        raise ValueError(f"{at}: invalid error list")
    return True


def _vectors(data: bytes):
    columns = []
    count = 0
    for line, raw in enumerate(data.decode().split("\n"), 1):
        at = f"{TESTS}:{line}"
        if raw.startswith("# Column "):
            columns.append(raw.partition(" -")[0])
        if not raw or raw.startswith("#"):
            continue
        fields = [s.strip(" \t") for s in raw.partition("#")[0].split(";")]
        if len(fields) != 7 or not fields[0]:
            raise ValueError(f"{at}: byte 0: expected a source and seven fields")
        source, u, us, a, ac, t, tc = fields
        source = _text(source, at)
        u = _text(u, at) if u else source
        a = _text(a, at) if a else u
        uf = _errors(us, at)
        af = _errors(ac, at, uf)
        # Columns 6/7 are present and syntax-checked, not a second processing mode.
        _text(t, at)
        _errors(tc, at, af)
        count += 1
        yield Vector(line, source, Result(u, uf), Result(a, af))
    if (
        columns != [f"# Column {i}: {c}" for i, c in enumerate(_COLUMNS.split(), 1)]
        or count != ROWS[TESTS]
    ):
        raise ValueError(f"{TESTS}: wrong columns or vector count")


def parse(files: dict[str, bytes]):
    return _parse(files[TABLE], files[JOINING], files[TESTS])


@lru_cache(maxsize=1)
def _parse(table: bytes, joining: bytes, tests: bytes):
    for name, data in ((TABLE, table), (TESTS, tests)):
        if data.split(b"\n", 8)[7:8] != [b"# Version: 17.0.0"]:
            raise ValueError(f"{name}:8: byte 0: wrong Unicode version")
    return (*_table(table), _joining(joining), tuple(_vectors(tests)))


def from_sources(files, normalizer, characters) -> IDNA:
    starts, entries, joining, _ = parse(files)
    marks = set()
    bidi = {}
    for rec in ucd.expanded_rows(characters):
        fields = rec.source.properties
        if fields[0].startswith(b"M"):
            marks.add(rec.point)
        if fields[0] not in (b"Co", b"Cs"):
            bidi[rec.point] = fields[2].decode()
    for first, end, entry in zip(starts, (*starts[1:], 0x110000), entries, strict=True):
        if entry.status in ("valid", "deviation") and any(p not in bidi for p in range(first, end)):
            raise ValueError(f"{TABLE}: missing bidi data at range U+{first:04X}")
    return IDNA(normalizer, starts, entries, frozenset(marks), joining, MappingProxyType(bidi))


def build() -> IDNA:
    profile, characters, case = normalize.inputs()
    files = fetch.verified(profile="idna")[1]
    if files["LICENSE"] != characters["LICENSE"]:
        raise ValueError("inconsistent IDNA notice")
    return from_sources(files, normalize.from_sources(profile, characters, case), characters)
