"""UC-8b. Read Unicode 17 boundary data and construct the default UAX #29 engine."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

import aliases
import core
import fetch
import properties
import ucd
from bcir.hosted.training.unicode_segment import Properties, Segmenter

GCB = "GraphemeBreakProperty.txt"
WB = "WordBreakProperty.txt"
EMOJI = "emoji-data.txt"
GT = "GraphemeBreakTest.txt"
WT = "WordBreakTest.txt"
ROWS = {GCB: 1429, GT: 766, WB: 1432, WT: 1944, EMOJI: 1226}
MISSING = b"# @missing: 0000..10FFFF; Other"
TOTALS = {
    GCB: {
        "Prepend": 27,
        "CR": 1,
        "LF": 1,
        "Control": 3893,
        "Extend": 2237,
        "Regional_Indicator": 26,
        "SpacingMark": 381,
        "L": 125,
        "V": 100,
        "T": 137,
        "LV": 399,
        "LVT": 10773,
        "ZWJ": 1,
    },
    WB: {
        "Double_Quote": 1,
        "Single_Quote": 1,
        "Hebrew_Letter": 75,
        "CR": 1,
        "LF": 1,
        "Newline": 5,
        "Extend": 2647,
        "Regional_Indicator": 26,
        "Format": 58,
        "Katakana": 331,
        "ALetter": 33973,
        "MidLetter": 9,
        "MidNum": 13,
        "MidNumLet": 7,
        "Numeric": 784,
        "ExtendNumLet": 11,
        "ZWJ": 1,
        "WSegSpace": 14,
    },
    EMOJI: {
        "Emoji": 1438,
        "Emoji_Presentation": 1219,
        "Emoji_Modifier": 5,
        "Emoji_Modifier_Base": 134,
        "Emoji_Component": 146,
        "Extended_Pictographic": 2848,
    },
}
_BREAK, _JOIN = "÷".encode(), "×".encode()


class Vector(NamedTuple):
    line: int
    text: str
    breaks: tuple[int, ...]


class Profile(NamedTuple):
    grapheme: tuple[tuple[int, str], ...]
    word: tuple[tuple[int, str], ...]
    emoji: tuple[tuple[int, str], ...]
    grapheme_tests: tuple[Vector, ...]
    word_tests: tuple[Vector, ...]


def _intervals(name, raw):
    allowed = {v.encode("ascii"): v for v in TOTALS[name]}
    groups = defaultdict(list)
    emoji = name == EMOJI
    if emoji and raw.split(b"\n", 8)[7:8] != [b"# Version: 17.0"]:
        raise ValueError(f"{name}:8: byte 0: wrong emoji version")
    for line, key, field, offset in properties.rows(name, raw, None if emoji else MISSING):
        at = f"{name}:{line}"
        if field not in allowed:
            raise ValueError(f"{at}: byte {offset}: unknown break property")
        first, last = ucd.property_range(key, at)
        label = allowed[field]
        # Emoji flags can coexist. GCB and WB each have one overlap domain.
        groups[label if emoji else name].append((first, last, label, line))
    key = "Extended_Pictographic" if emoji else name
    for point, active in properties.runs(name, groups, TOTALS[name], ROWS[name]):
        yield point, active.get(key, "Other")


def _vectors(name, raw):
    count = 0
    for line, data in enumerate(raw.split(b"\n"), 1):
        if not data or data.startswith(b"#"):
            continue
        at = f"{name}:{line}"
        body = data.partition(b"#")[0].removesuffix(b"\t")
        tokens = body.split(b" ")
        points, breaks = [], []
        offset = 0
        for i, token in enumerate(tokens):
            if i % 2 == 0:
                if token == _BREAK:
                    breaks.append(len(points))
                elif token != _JOIN or i == 0 or i == len(tokens) - 1:
                    raise ValueError(f"{at}: byte {offset}: invalid boundary marker")
            else:
                if not re.fullmatch(ucd.POINT, token):
                    raise ValueError(f"{at}: byte {offset}: invalid code point")
                point = int(token, 16)
                if 0xD800 <= point <= 0xDFFF:
                    raise ValueError(f"{at}: byte {offset}: non-scalar test")
                points.append(chr(point))
            offset += len(token) + 1
        if not points or len(tokens) % 2 == 0:
            raise ValueError(f"{at}: byte {len(body)}: incomplete boundary vector")
        count += 1
        yield Vector(line, "".join(points), tuple(breaks))
    if count != ROWS[name]:
        raise ValueError(f"{name}: incomplete 17.0.0 test inventory")


def parse(files: dict[str, bytes]) -> Profile:
    return _parse(files[GCB], files[WB], files[EMOJI], files[GT], files[WT])


@lru_cache(maxsize=1)
def _parse(gcb, wb, emoji, gt, wt):
    return Profile(
        tuple(_intervals(GCB, gcb)),
        tuple(_intervals(WB, wb)),
        tuple(_intervals(EMOJI, emoji)),
        tuple(_vectors(GT, gt)),
        tuple(_vectors(WT, wt)),
    )


def from_sources(profile: Profile, core) -> Segmenter:
    """Merge the four change-point streams once. Lookup then takes one binary search."""
    g, w, e = map(dict, (profile.grapheme, profile.word, profile.emoji))
    starts, props = [], []
    grapheme = word = pict = "Other"
    for p in sorted(g.keys() | w.keys() | e.keys() | set(core.starts)):
        grapheme = g.get(p, grapheme)
        word = w.get(p, word)
        pict = e.get(p, pict)
        row = Properties(grapheme, word, pict == "Extended_Pictographic", core.lookup(p).incb)
        if not props or props[-1] != row:
            starts.append(p)
            props.append(row)
    return Segmenter(tuple(starts), tuple(props))


def inputs() -> tuple[Segmenter, str]:
    """Bind InCB, its vocabulary and the break rules to a single verified read."""
    profiles = [fetch._profile(None, name) for name in ("aliases", "core", "segment")]
    if len({files["LICENSE"] for _, files in profiles}) != 1:
        raise ValueError("inconsistent segmentation notice")
    vocabulary = aliases.parse(profiles[0][1])
    index = core.parse(profiles[1][1], vocabulary)
    digest = hashlib.sha256(b"".join(raw for raw, _ in profiles)).hexdigest()
    return from_sources(parse(profiles[2][1]), index), digest


def build() -> Segmenter:
    return inputs()[0]


def render() -> dict[str, bytes]:
    engine, pins = inputs()
    rows = [
        json.dumps([p, *fields], separators=(",", ":"))
        for p, fields in zip(engine.starts, engine.properties, strict=True)
    ]
    data = (
        f'{{"version":"{fetch.VERSION}","pins":"{pins}","ranges":[\n' + ",\n".join(rows) + "\n]}\n"
    ).encode("ascii")
    module = (
        '"""Generated by training/tools/unicode/package_tables.py. See LICENSE-UNICODE.txt."""\n\n'
        f'PINS_SHA256 = "{pins}"\n'
        f'TABLES_SHA256 = "{hashlib.sha256(data).hexdigest()}"\n'
    )
    return {"unicode_breaks.json": data, "unicode_breaks.py": module.encode("ascii")}
