"""UC-1b input grammar. No character expansion, normalization or host Unicode tables."""

from __future__ import annotations

import re
from collections.abc import Iterator

# Keep the UCD's actual wire grammar: ASCII digits, unpadded upper-case
# hexadecimal above the BMP, and no numeric conversion until after validation.
POINT = rb"(?:[0-9A-F]{4}|[1-9A-F][0-9A-F]{4}|10[0-9A-F]{4})"
TAG = rb"(?:font|noBreak|initial|medial|final|isolated|circle|super|sub|vertical|wide|narrow|small|square|fraction|compat)"
FIELDS = tuple(
    re.compile(pattern)
    for pattern in (
        POINT,
        rb"(?:[A-Z0-9][A-Z0-9 -]*|<control>|<[A-Za-z0-9 ]+, (?:First|Last)>)",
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


def validate(files: dict[str, bytes]) -> None:
    """Check the release census and age coverage of every explicit source key."""
    ages = age_ranges(files["DerivedAge.txt"])
    if (
        len(ages) != 1815
        or {age for _, _, age in ages} != VERSIONS
        or sum(last - first + 1 for first, last, _ in ages) != 299448
    ):
        raise ValueError("DerivedAge.txt: incomplete 17.0.0 age inventory")
    slot = count = 0
    for count, (point, _) in enumerate(unicode_rows(files["UnicodeData.txt"]), 1):
        while slot < len(ages) and ages[slot][1] < point:
            slot += 1
        if slot == len(ages) or ages[slot][0] > point:
            raise ValueError(f"UnicodeData.txt:{count}: U+{point:04X} has no explicit age")
    if count != 40575:
        raise ValueError("UnicodeData.txt: incomplete 17.0.0 source inventory")
