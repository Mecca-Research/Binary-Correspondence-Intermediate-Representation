"""Blocks, UnicodeData and DerivedAge grammars and source expansion, independent of host tables."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

# Keep the UCD's actual wire grammar: ASCII digits, unpadded upper-case
# hexadecimal above the BMP, and no numeric conversion until after validation.
POINT = rb"(?:[0-9A-F]{4}|[1-9A-F][0-9A-F]{4}|10[0-9A-F]{4})"
TAG = rb"(?:font|noBreak|initial|medial|final|isolated|circle|super|sub|vertical|wide|narrow|small|square|fraction|compat)"
FIELDS = tuple(
    re.compile(pattern)
    for pattern in (
        POINT,
        rb"(?:[A-Z0-9][A-Z0-9 -]*|<control>|<[A-Za-z0-9]+(?: [A-Za-z0-9]+)*, (?:First|Last)>)",
        rb"(?:L[ultmo]|M[nce]|N[dlo]|P[cdseifo]|S[mcko]|Z[slp]|C[cfso])",
        rb"0|[1-9][0-9]{0,2}",
        rb"(?:L|R|AL|EN|ES|ET|AN|CS|NSM|BN|B|S|WS|ON|LRE|LRO|RLE|RLO|PDF|LRI|RLI|FSI|PDI)",
        rb"(?:(?:<" + TAG + rb"> )?" + POINT + rb"(?: " + POINT + rb"){0,17})?",
        rb"[0-9]?",
        rb"[0-9]?",
        rb"(?:-?[0-9]+(?:/[1-9][0-9]*)?)?",
        rb"[YN]",
        rb"[A-Z0-9 ()-]*",
        rb"",  # ISO_Comment is empty.
        *((POINT + rb"?",) * 3),  # simple uppercase, lowercase and titlecase
    )
)
AGE = re.compile(rb"(" + POINT + rb")(?:\.\.(" + POINT + rb"))? *; ([0-9]{1,2}\.[0-9])")
VERSIONS = frozenset(
    b"1.1 2.0 2.1 3.0 3.1 3.2 4.0 4.1 5.0 5.1 5.2 6.0 6.1 6.2 6.3 7.0 8.0 9.0 "
    b"10.0 11.0 12.0 12.1 13.0 14.0 15.0 15.1 16.0 17.0".split()
)
MISSING = b"# @missing: 0000..10FFFF; Unassigned"


BLOCK_RANGE = re.compile(
    rb"([0-9A-F]{4,6})\.\.([0-9A-F]{4,6}); ([A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*)"
)
BLOCK_MISSING = b"# @missing: 0000..10FFFF; No_Block"


def block_ranges(data: bytes) -> list[tuple[int, int, str]]:
    """Blocks-17.0.0 only. These ranges partition neither characters nor scripts."""
    rows = []
    names = set()
    previous = -1
    default = False
    for number, line in enumerate(data.split(b"\n"), 1):
        at = f"Blocks.txt:{number}"
        if line.startswith(b"# @missing:"):
            if default or line != BLOCK_MISSING:
                raise ValueError(f"{at}: invalid or duplicate default")
            default = True
        if not line or line.startswith(b"#"):
            continue
        match = BLOCK_RANGE.fullmatch(line)
        if not match:
            raise ValueError(f"{at}: expected FIRST..LAST; Block Name")
        first, last = (int(field, 16) for field in match.group(1, 2))
        name = match[3].decode("ascii")
        if (
            not previous < first <= last <= 0x10FFFF
            or first % 16
            or last % 16 != 15
            or first >> 16 != last >> 16
            or name in names
        ):
            raise ValueError(f"{at}: invalid range, order or duplicate name")
        previous = last
        names.add(name)
        rows.append((first, last, name))
    if not rows or not default:
        raise ValueError("Blocks.txt: no ranges or missing No_Block default")
    return rows


def property_range(key: bytes, at: str) -> tuple[int, int]:
    """Parse a singleton or a closed range after validating its property fields."""
    bounds = key.rstrip(b" ").split(b"..", 1)
    offset = 0
    for token in bounds:
        if not re.fullmatch(POINT, token):
            first_bad = next((i for i, c in enumerate(token) if c not in b"0123456789ABCDEF"), 0)
            raise ValueError(f"{at}: byte {offset + first_bad}: invalid code point")
        offset += len(token) + 2
    lo = int(bounds[0], 16)
    hi = int(bounds[1], 16) if len(bounds) == 2 else lo
    if len(bounds) == 2 and hi <= lo:
        raise ValueError(f"{at}: byte {len(bounds[0]) + 2}: expected an increasing range")
    return lo, hi


def unicode_rows(data: bytes) -> Iterator[tuple[int, list[bytes]]]:
    """Yield unexpanded, validated source fields in strictly increasing key order."""
    previous = -1
    for number, line in enumerate(data.removesuffix(b"\n").split(b"\n"), 1):
        at = f"UnicodeData.txt:{number}"
        fields = line.split(b";")
        if len(fields) != len(FIELDS):
            raise ValueError(f"{at}: expected 15 fields, got {len(fields)}")
        offset = 0
        for index, (pattern, field) in enumerate(zip(FIELDS, fields, strict=True)):
            if pattern.fullmatch(field) is None:
                raise ValueError(f"{at}: invalid field {index} at byte {offset}")
            offset += len(field) + 1

        point = int(fields[0], 16)
        if point <= previous:
            raise ValueError(f"{at}: duplicate or unordered code point")
        previous = point
        if int(fields[3]) > 255:
            raise ValueError(f"{at}: combining class out of bounds")
        decimal, digit, numeric = fields[6:9]
        if (
            (fields[2] == b"Nd") != bool(decimal)
            or (decimal and decimal != digit)
            or (digit and digit != numeric)
        ):
            raise ValueError(f"{at}: inconsistent numeric fields")
        for target in fields[5].split() + fields[12:]:
            if target and not target.startswith(b"<") and 0xD800 <= int(target, 16) <= 0xDFFF:
                raise ValueError(f"{at}: surrogate in a mapping")
        yield point, fields


def age_ranges(data: bytes) -> list[tuple[int, int, bytes]]:
    """Release groups restart at lower points. Detect overlap across groups too."""
    ranges = []
    default = False
    for number, line in enumerate(data.split(b"\n"), 1):
        at = f"DerivedAge.txt:{number}"
        if line.startswith(b"# @missing:"):
            if default or line != MISSING:
                raise ValueError(f"{at}: duplicate or invalid default")
            default = True
        if not line or line.startswith(b"#"):
            continue
        match = AGE.fullmatch(line.partition(b"#")[0].rstrip(b" "))
        if match is None or match[3] not in VERSIONS:
            raise ValueError(f"{at}: invalid age or interval")
        first, last = int(match[1], 16), int(match[2] or match[1], 16)
        if first > last:
            raise ValueError(f"{at}: reversed age interval")
        ranges.append((first, last, match[3], number))
    if not default or not ranges:
        raise ValueError("DerivedAge.txt: missing Unassigned default or empty ranges")
    ranges.sort()
    for left, right in zip(ranges, ranges[1:]):
        if right[0] <= left[1]:
            raise ValueError(f"DerivedAge.txt:{right[3]}: overlap with line {left[3]}")
    return [(first, last, age) for first, last, age, _ in ranges]


class SourceRange(NamedTuple):
    """One literal row or one matched pair. A range label is not a character name."""

    line: int
    first: int
    last: int
    name: bytes | None
    stem: bytes | None
    properties: tuple[bytes, ...]  # Unmodified UnicodeData fields 2 through 14.


class BasePoint(NamedTuple):
    point: int
    source: SourceRange
    age: bytes


def _spans(data: bytes) -> Iterator[SourceRange]:
    # unicode_rows enforces strict order across every endpoint and singleton.
    rows = enumerate(unicode_rows(data), 1)
    for line, (first, fields) in rows:
        name = fields[1]
        properties = tuple(fields[2:])
        if name.endswith(b", Last>"):
            raise ValueError(f"UnicodeData.txt:{line}: Last without First")
        if not name.endswith(b", First>"):
            yield SourceRange(line, first, first, name, None, properties)
            continue

        stem = name[1 : -len(b", First>")]
        closing = next(rows, None)
        if closing is None:
            raise ValueError(f"UnicodeData.txt:{line}: First without Last")
        end_line, (last, end) = closing
        if end[1] != b"<" + stem + b", Last>":
            raise ValueError(f"UnicodeData.txt:{end_line}: expected matching Last for line {line}")
        if end[2:] != fields[2:]:
            raise ValueError(f"UnicodeData.txt:{end_line}: properties differ from line {line}")
        yield SourceRange(line, first, last, None, stem, properties)


def _segments(
    data: bytes, ages: list[tuple[int, int, bytes]]
) -> Iterator[tuple[SourceRange, range, bytes]]:
    """Intersect two ordered, disjoint streams; age can change inside a pair."""
    slot = 0
    for source in _spans(data):
        point = source.first
        while point <= source.last:
            while slot < len(ages) and ages[slot][1] < point:
                slot += 1
            if slot == len(ages) or ages[slot][0] > point:
                raise ValueError(
                    f"UnicodeData.txt:{source.line}: U+{point:04X} has no explicit age"
                )
            _, end, age = ages[slot]
            stop = min(source.last, end) + 1
            yield source, range(point, stop), age
            point = stop


def expanded_rows(files: dict[str, bytes]) -> Iterator[BasePoint]:
    """Stream the verified characters profile in key order, including Cs and Co."""
    for source, points, age in _segments(
        files["UnicodeData.txt"], age_ranges(files["DerivedAge.txt"])
    ):
        for point in points:
            yield BasePoint(point, source, age)


def validate(files: dict[str, bytes]) -> None:
    """Verify the entire release before admission without materializing expanded rows."""
    ages = age_ranges(files["DerivedAge.txt"])
    if (
        len(ages) != 1815
        or {age for _, _, age in ages} != VERSIONS
        or sum(last - first + 1 for first, last, _ in ages) != 299448
    ):
        raise ValueError("DerivedAge.txt: incomplete 17.0.0 age inventory")
    rows = pairs = points = 0
    for source, segment, _ in _segments(files["UnicodeData.txt"], ages):
        points += len(segment)
        if segment.start == source.first:
            rows += 1 if source.stem is None else 2
            pairs += source.stem is not None
    if (rows, pairs, points) != (40575, 20, 299382):
        raise ValueError("UnicodeData.txt: incomplete 17.0.0 source inventory")
