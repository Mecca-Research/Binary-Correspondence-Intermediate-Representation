"""Unicode 17 default collation: UTS #10 rev. 53, DUCET, no locale tailoring."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple

import casing
import fetch
import normalize
import proplist
import ucd

ALLKEYS = "allkeys.txt"
SUITES = dict(zip(fetch.SHORT, (208070, 229860), strict=True))
# Table 16: supplements share the offset of their parent block.
_RANGES = (
    (0x17000, 0x187FF, 0xFB00, 0x17000),
    (0x18800, 0x18AFF, 0xFB01, 0x18800),
    (0x18D00, 0x18D7F, 0xFB00, 0x17000),
    (0x18D80, 0x18DFF, 0xFB01, 0x18800),
    (0x1B170, 0x1B2FF, 0xFB02, 0x1B170),
    (0x18B00, 0x18CFF, 0xFB03, 0x18B00),
)
_DIRECTIVES = (
    b"@version 17.0.0",
    *(f"@implicitweights {lo:X}..{hi:X}; {base:X}".encode() for lo, hi, base, _ in _RANGES),
)
_HEX = b"0123456789ABCDEF"
_WEIGHT = (_HEX,) * 4
_ELEMENT = (b"[", b".*", *_WEIGHT, b".", *_WEIGHT, b".", *_WEIGHT, b"]")
_VECTOR = re.compile(ucd.POINT + rb"(?: " + ucd.POINT + rb"){1,4}")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


class Element(NamedTuple):
    primary: int
    secondary: int
    tertiary: int
    variable: bool = False


class Weights(NamedTuple):
    primary: int
    secondary: int
    tertiary: int
    variable: bool


class Table(NamedTuple):
    entries: Mapping[str, tuple[Element, ...]]
    prefixes: frozenset[str]


def _bad_token(token: bytes) -> int:
    return next((i for i, ch in enumerate(token) if ch not in _HEX), 0)


def _entry(body: bytes, at: str) -> tuple[str, tuple[Element, ...]]:
    left, sep, right = body.partition(b"; ")
    tokens = left.rstrip(b" ").split(b" ")
    offset = 0
    for token in tokens:
        if not casing.SCALAR.fullmatch(token):
            raise ValueError(f"{at}: byte {offset + _bad_token(token)}: invalid scalar")
        offset += len(token) + 1
    if not sep or not left.endswith(b" ") or len(tokens) > 3:
        raise ValueError(f"{at}: byte {len(left)}: invalid DUCET key or separator")

    width = len(_ELEMENT)
    for i, byte in enumerate(right):
        if i >= 18 * width or byte not in _ELEMENT[i % width]:
            raise ValueError(f"{at}: byte {len(left) + 2 + i}: invalid collation element")
    if not right or len(right) % width:
        raise ValueError(f"{at}: byte {len(body)}: incomplete collation element")
    key = "".join(chr(int(t, 16)) for t in tokens)
    elements = tuple(
        Element(int(e[2:6], 16), int(e[7:11], 16), int(e[12:16], 16), e[1] == ord("*"))
        for e in (right[i : i + width] for i in range(0, len(right), width))
    )
    return key, elements


@lru_cache(maxsize=1)
def parse(data: bytes) -> Table:
    entries = {}
    prefixes = set()
    count = 0
    for line, raw in enumerate(data.split(b"\n"), 1):
        body = raw.partition(b"#")[0].rstrip(b" ")
        if not body:
            continue
        at = f"{ALLKEYS}:{line}"
        if count < len(_DIRECTIVES):
            if body != _DIRECTIVES[count]:
                raise ValueError(f"{at}: byte 0: wrong version or implicit weights")
            count += 1
            continue
        key, elements = _entry(body, at)
        if key in entries:
            raise ValueError(f"{at}: byte 0: duplicate DUCET key")
        entries[key] = elements
        prefixes.update(key[:i] for i in range(1, len(key)))
    if (
        not data.endswith(b"# EOF\n")
        or len(entries) != 39749
        or sum(len(k) > 1 for k in entries) != 964
        or sum(len(v) for v in entries.values()) != 45860
        or sum(len(v) > 1 for v in entries.values()) != 4873
        or sum(e.variable for v in entries.values() for e in v) != 8756
    ):
        raise ValueError(f"{ALLKEYS}: incomplete Unicode 17 DUCET")
    return Table(MappingProxyType(entries), frozenset(prefixes))


def vectors(name: str, data: bytes) -> Iterator[tuple[int, str]]:
    rows = data.removesuffix(b"\n").split(b"\n")
    if (
        len(rows) != SUITES[name] + 9
        or rows[5:7] != [b"# UCA Version: 17.0.0", b"# UCD Version: 17.0.0"]
        or not all(row.startswith(b"#") for row in rows[:8])
        or rows[8]
    ):
        raise ValueError(f"{name}: wrong test headers or line count")
    for line, row in enumerate(rows[9:], 10):
        if not _VECTOR.fullmatch(row):
            offset = 0
            for token in row.split(b" "):
                if not re.fullmatch(ucd.POINT, token):
                    offset += _bad_token(token)
                    break
                offset += len(token) + 1
            raise ValueError(f"{name}:{line}: byte {min(offset, len(row))}: invalid test vector")
        yield line, "".join(chr(int(t, 16)) for t in row.split(b" "))


@lru_cache(maxsize=2)
def _validate_suite(name: str, data: bytes) -> None:
    for _ in vectors(name, data):
        pass


def validate(files: dict[str, bytes]) -> Table:
    table = parse(files[ALLKEYS])
    for name in SUITES:
        _validate_suite(name, files[name])
    return table


@dataclass(frozen=True)
class Collator:
    table: Table
    normalizer: normalize.Normalizer
    flags: proplist.PropListIndex
    assigned: frozenset[int]

    def implicit(self, point: int) -> tuple[Element, Element]:
        """UTS #10 Table 16, including unassigned holes inside script blocks."""
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected Unicode code point")
        for lo, hi, base, origin in _RANGES:
            if lo <= point <= hi and point in self.assigned:
                first, second = base, point - origin
                break
        else:
            if "UIdeo" in self.flags.lookup(point):
                core = 0x4E00 <= point <= 0x9FFF or 0xF900 <= point <= 0xFAFF
                base = 0xFB40 if core else 0xFB80
            else:
                base = 0xFBC0
            first, second = base + (point >> 15), point & 0x7FFF
        return Element(first, 0x20, 2), Element(second | 0x8000, 0, 0)

    def elements(self, text: str) -> tuple[Element, ...]:
        """NFD, then longest contiguous and unblocked discontiguous matches (S2)."""
        text = self.normalizer.normalize("NFD", text)
        entries, prefixes = self.table
        classes = self.normalizer.combining
        out = []
        i = 0
        while i < len(text):
            key = text[i]
            probe = key
            while probe in prefixes and i + len(probe) < len(text):
                probe += text[i + len(probe)]
                if probe in entries:
                    key = probe
            i += len(key)

            # Consume only matched marks. Skipped marks remain in the input,
            # and block later marks of the same class but not higher classes.
            if key in prefixes:
                j = i
                previous = 0
                while j < len(text) and key in prefixes:
                    cc = classes.get(ord(text[j]), 0)
                    if not cc:
                        break
                    if previous < cc and key + text[j] in entries:
                        key += text[j]
                        text = text[:j] + text[j + 1 :]
                    else:
                        previous = cc
                        j += 1
            out.extend(entries.get(key) or self.implicit(ord(key)))
        return tuple(out)

    def sort_key(self, text: str, *, shifted: bool = False) -> tuple[int, ...]:
        """Concatenate nonzero weights level by level; zero separates levels."""
        return _key(self.elements(text), shifted)

    def weights(self, point: int) -> Weights:
        """Project a scalar onto the four catalog columns, not a full string key."""
        text = chr(point)
        explicit = self.table.entries.get(text)
        elements = explicit or self.elements(text)
        first = elements[0]
        if explicit is None and text == self.normalizer.normalize("NFD", text):
            primary = (first.primary << 16) | elements[1].primary
        else:
            primary = next((e.primary for e in elements if e.primary), 0)
        return Weights(primary, first.secondary, first.tertiary, any(e.variable for e in elements))


def _key(elements: tuple[Element, ...], shifted: bool) -> tuple[int, ...]:
    primary, secondary, tertiary, fourth = [], [], [], []
    after_variable = False
    for p, s, t, variable in elements:
        if shifted:
            if variable:
                fourth.append(p)
                after_variable = True
                continue
            if not p and after_variable:
                continue
            after_variable = False
            if p or s or t:
                fourth.append(0xFFFF)
        if p:
            primary.append(p)
        if s:
            secondary.append(s)
        if t:
            tertiary.append(t)
    result = primary + [0] + secondary + [0] + tertiary
    if shifted:
        result += [0] + fourth
    return tuple(result)


def from_sources(
    files: dict[str, bytes],
    normalizer: normalize.Normalizer,
    flags: proplist.PropListIndex,
    characters: dict[str, bytes],
) -> Collator:
    assigned = frozenset(
        p
        for a, b, _ in ucd.age_ranges(characters["DerivedAge.txt"])
        for lo, hi, _, _ in _RANGES
        for p in range(max(lo, a), min(hi, b) + 1)
    )
    return Collator(validate(files), normalizer, flags, assigned)


def build() -> Collator:
    """Construct from the same single admission as the character catalog."""
    return fetch.latin_input().collator


def check_suite(engine: Collator, name: str, data: bytes) -> None:
    shifted = name == fetch.SHORT[1]
    previous = None
    pairs = strict = surrogates = 0
    for line, text in vectors(name, data):
        if _SURROGATE.search(text):
            # The SHORT files contain non-scalar test code units. UTS #10
            # §10.1.1 allows deterministic error weights. Keep the public
            # scalar-only text contract and exercise every such test row.
            if not _SURROGATE.fullmatch(text[0]):
                raise ValueError(f"{name}:{line}: misplaced test code unit")
            elements = engine.implicit(ord(text[0])) + engine.elements(text[1:])
            key = _key(elements, shifted)
            surrogates += 1
        else:
            key = engine.sort_key(text, shifted=shifted)
        if previous is not None:
            if key < previous:
                raise ValueError(f"{name}:{line}: inversion at {text!a}: {previous} > {key}")
            pairs += 1
            strict += previous < key
        previous = key
    if pairs != SUITES[name] - 1 or surrogates != 30 or strict != (201044 if shifted else 182632):
        raise ValueError(f"{name}: incomplete comparison coverage")
    print(f"{name}: {pairs + 1} rows, {pairs} pairs, {strict} strict, {pairs - strict} ties")
