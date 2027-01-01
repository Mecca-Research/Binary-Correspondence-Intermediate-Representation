"""Unicode 17 case data. Preserve the rules; do not apply them to strings."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import NamedTuple

import ucd

FOLDING = "CaseFolding.txt"
SPECIAL = "SpecialCasing.txt"
SCALAR = re.compile(rb"(?!D[89A-F][0-9A-F]{2}\Z)" + ucd.POINT)
CONDITIONS = {
    b"Final_Sigma",
    b"lt",
    b"lt After_Soft_Dotted",
    b"lt More_Above",
    b"tr",
    b"tr After_I",
    b"tr Not_Before_Dot",
    b"az",
    b"az After_I",
    b"az Not_Before_Dot",
}


class Fold(NamedTuple):
    status: str
    mapping: tuple[int, ...]


class SpecialCase(NamedTuple):
    lower: tuple[int, ...]
    title: tuple[int, ...]
    upper: tuple[int, ...]
    conditions: tuple[str, ...]


class CaseInfo(NamedTuple):
    folds: tuple[Fold, ...]
    special: tuple[SpecialCase, ...]


EMPTY = CaseInfo((), ())


class CaseIndex(NamedTuple):
    by_point: Mapping[int, CaseInfo]

    def lookup(self, point: int) -> CaseInfo:
        """Return source rows in order, distinguishing absent rules from empty mappings."""
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected a Unicode code point")
        return self.by_point.get(point, EMPTY)


class _Row(NamedTuple):
    at: str
    fields: list[bytes]

    def error(self, field: int, reason: str, within: int = 0) -> ValueError:
        offset = sum(len(f) + 2 for f in self.fields[:field]) + within
        return ValueError(f"{self.at}: byte {offset}: {reason}")

    def sequence(self, field: int, low: int, high: int) -> list[bytes]:
        raw = self.fields[field]
        tokens = raw.split(b" ") if raw else []
        if not low <= len(tokens) <= high:
            raise self.error(field, "wrong mapping length")
        offset = 0
        for token in tokens:
            if not SCALAR.fullmatch(token):
                bad = next((i for i, b in enumerate(token) if b not in b"0123456789ABCDEF"), 0)
                raise self.error(field, "invalid scalar", offset + bad)
            offset += len(token) + 1
        return tokens


def _rows(source: str, data: bytes, widths: tuple[int, ...]) -> Iterator[_Row]:
    for number, raw in enumerate(data.split(b"\n"), 1):
        at = f"{source}:{number}"
        if raw.startswith(b"#") and raw[1:].lstrip().startswith(b"@missing"):
            raise ValueError(f"{at}: byte 0: unexpected default")
        body = raw.partition(b"#")[0].rstrip(b" ")
        if not body:
            continue
        if not body.endswith(b";"):
            raise ValueError(f"{at}: byte {len(body)}: missing final semicolon")
        fields = body[:-1].split(b"; ")
        if len(fields) not in widths:
            raise ValueError(f"{at}: byte {len(body) - 1}: invalid field count")
        row = _Row(at, fields)
        row.sequence(0, 1, 1)
        yield row


def _points(tokens: list[bytes]) -> tuple[int, ...]:
    return tuple(int(token, 16) for token in tokens)


def _folds(data: bytes) -> dict[int, list[Fold]]:
    groups = defaultdict(list)
    previous = -1
    for row in _rows(FOLDING, data, (3,)):
        key, status, _ = row.fields
        if status not in (b"C", b"F", b"S", b"T"):
            raise row.error(1, "invalid folding status")
        tokens = row.sequence(2, 2, 3) if status == b"F" else row.sequence(2, 1, 1)
        point = int(key, 16)
        if point < previous:
            raise row.error(0, "unordered folding key")
        previous = point
        entries = groups[point]
        code = status.decode("ascii")
        statuses = "".join(entry.status for entry in entries) + code
        if statuses not in ("C", "F", "FS", "CT", "FT"):
            raise row.error(1, "duplicate or incompatible folding status")
        if code == "T" and (point, statuses) not in ((0x0049, "CT"), (0x0130, "FT")):
            raise row.error(1, "unexpected Turkic override")
        entries.append(Fold(code, _points(tokens)))
    counts = Counter(entry.status for entries in groups.values() for entry in entries)
    if len(groups) != 1585 or counts != {"C": 1481, "F": 104, "S": 31, "T": 2}:
        raise ValueError(f"{FOLDING}: incomplete 17.0.0 folding inventory")
    return groups


def _special(data: bytes) -> dict[int, list[SpecialCase]]:
    # SpecialCasing is grouped by rule, not sorted by key. A conditional
    # row can be far from its unconditional mapping or another locale.
    groups = defaultdict(list)
    conditional = unconditional = 0
    for row in _rows(SPECIAL, data, (4, 5)):
        condition = row.fields[4] if len(row.fields) == 5 else None
        if condition is not None and condition not in CONDITIONS:
            raise row.error(4, "invalid condition list")
        conditions = tuple(condition.decode("ascii").split()) if condition else ()
        lower, title, upper = (row.sequence(i, 0, 3) for i in (1, 2, 3))
        point = int(row.fields[0], 16)
        # U+0307 is deleted in specific directions only. An empty field
        # elsewhere is not an identity mapping or a missing record.
        delete_lower = point == 0x0307 and condition in (b"tr After_I", b"az After_I")
        delete_upper = point == 0x0307 and condition == b"lt After_Soft_Dotted"
        for i, (seq, delete) in enumerate(
            ((lower, delete_lower), (title, delete_upper), (upper, delete_upper)), 1
        ):
            if (not seq) != delete:
                raise row.error(i, "unexpected or missing deletion")
        entries = groups[point]
        if any(entry.conditions == conditions for entry in entries):
            raise row.error(4 if conditions else 0, "repeated special casing rule")
        entries.append(SpecialCase(_points(lower), _points(title), _points(upper), conditions))
        if conditions:
            conditional += 1
        else:
            unconditional += 1
    if (len(groups), unconditional, conditional) != (112, 103, 16):
        raise ValueError(f"{SPECIAL}: incomplete 17.0.0 special casing inventory")
    return groups


def parse(files: dict[str, bytes], characters: dict[str, bytes]) -> CaseIndex:
    folds = _folds(files[FOLDING])
    special = _special(files[SPECIAL])
    records = {
        point: CaseInfo(tuple(folds.get(point, ())), tuple(special.get(point, ())))
        for point in sorted(folds.keys() | special.keys())
    }
    # Only retain referenced points. The base stream also includes Cs and Co.
    needed = set(records)
    for info in records.values():
        for fold in info.folds:
            needed.update(fold.mapping)
        for rule in info.special:
            needed.update(rule.lower, rule.title, rule.upper)
    for base in ucd.expanded_rows(characters):
        if base.source.properties[0] not in (b"Cn", b"Cs", b"Co"):
            needed.discard(base.point)
    if needed:
        raise ValueError(f"case data: U+{min(needed):04X} is not an encoded character")
    return CaseIndex(MappingProxyType(records))
