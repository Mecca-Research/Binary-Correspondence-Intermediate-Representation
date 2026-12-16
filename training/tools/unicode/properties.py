"""Shared binary vocabulary, row framing and interval sweep for UCD properties."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator

import aliases


def binary_names(
    source: str, vocabulary: aliases.AliasIndex, totals: dict[str, int]
) -> dict[bytes, str]:
    """Wire names must be preferred long forms, even when a loose alias exists."""
    names = {}
    for short in totals:
        prop = vocabulary.property(short)
        if prop is None or prop.short != short or vocabulary.property(prop.long) != prop:
            raise ValueError(f"{source}: missing property alias for {short}")
        for code in ("Y", "N"):
            value = vocabulary.value(short, code)
            if value is None or value.short != code:
                raise ValueError(f"{source}: missing binary vocabulary for {short}={code}")
        names[prop.long.encode("ascii")] = short
    return names


def rows(
    source: str, data: bytes, missing: bytes | None = None
) -> Iterator[tuple[int, bytes, bytes, int]]:
    """Keep the key as bytes until the file-specific property fields are legal."""
    default = False
    for line, raw in enumerate(data.split(b"\n"), 1):
        at = f"{source}:{line}"
        if raw.startswith(b"#") and raw[1:].lstrip().startswith(b"@missing"):
            if default or raw != missing:
                raise ValueError(f"{at}: byte 0: duplicate or invalid default")
            default = True
        if not raw or raw.startswith(b"#"):
            continue
        body = raw.partition(b"#")[0].rstrip(b" ")
        key, sep, tail = body.partition(b";")
        if not sep:
            raise ValueError(f"{at}: byte {len(key)}: expected semicolon")
        fields = tail.lstrip(b" ")
        yield line, key, fields, len(body) - len(fields)
    if missing is not None and not default:
        raise ValueError(f"{source}: missing default")


def runs(
    source: str,
    groups: dict[str, list[tuple[int, int, str, int]]],
    totals: dict[str, int],
    row_count: int,
) -> Iterator[tuple[int, dict[str, str]]]:
    """Sweep closed ranges grouped by property, returning one snapshot per change.

    A binary flag counts under its own short name. An enumerated property
    counts under its value, but its values share one overlap domain.
    """
    events = defaultdict(list)
    counts = Counter()
    for prop, spans in groups.items():
        previous = -1
        previous_line = 0
        for first, last, value, line in sorted(spans):
            if first <= previous:
                raise ValueError(f"{source}:{line}: byte 0: {prop} overlaps line {previous_line}")
            previous, previous_line = last, line
            counts[value] += last - first + 1
            events[first].append((prop, value))
            events[last + 1].append((prop, None))
    if counts != totals or sum(map(len, groups.values())) != row_count:
        raise ValueError(f"{source}: incomplete 17.0.0 property inventory")

    # Within one property, an end precedes any start at that same boundary.
    # Preserve reserved positions. Assignment is a separate question.
    active = {}
    for point in sorted({0, *events}):
        if point == 0x110000:
            break
        for prop, value in events[point]:
            if value is None:
                del active[prop]
            else:
                active[prop] = value
        yield point, active.copy()
