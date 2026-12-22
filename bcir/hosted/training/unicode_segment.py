"""Unicode 17 default extended grapheme and word boundaries (UAX #29 rev. 47).

The producer supplies a verified interval table. The iterators preserve the
original text and use constant context even across arbitrarily long runs of
ignored characters. Both offsets refer to the original, unnormalized input.
"""

from __future__ import annotations

import codecs
import hashlib
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

from ..._artifact_json import read_bounded_text, strict_json_loads


class Boundary(NamedTuple):
    scalar: int
    byte: int


class Properties(NamedTuple):
    grapheme: str
    word: str
    pictographic: bool
    incb: str


_CONTROL = frozenset(("CR", "LF", "Control"))
_NEWLINE = frozenset(("CR", "LF", "Newline"))
_IGNORE = frozenset(("Extend", "Format", "ZWJ"))
_AH = frozenset(("ALetter", "Hebrew_Letter"))
_LETTER_MID = frozenset(("MidLetter", "MidNumLet", "Single_Quote"))
_NUMBER_MID = frozenset(("MidNum", "MidNumLet", "Single_Quote"))
_EXTEND_LEFT = _AH | {"Numeric", "Katakana", "ExtendNumLet"}
_RI = "Regional_Indicator"


def _graphemes(units):
    previous = None
    ri = 0
    # 0 = no starter, 1 = consonant, 2 = consonant followed by a linker.
    conjunct = 0
    pict_run = pict_zwj = False
    for start, prop in units:
        g = prop.grapheme
        if previous is None:
            boundary = True
        elif previous == "CR" and g == "LF":  # GB3
            boundary = False
        elif previous in _CONTROL or g in _CONTROL:  # GB4, GB5
            boundary = True
        else:
            boundary = not (
                (previous == "L" and g in ("L", "V", "LV", "LVT"))  # GB6
                or (previous in ("LV", "V") and g in ("V", "T"))  # GB7
                or (previous in ("LVT", "T") and g == "T")  # GB8
                or g in ("Extend", "ZWJ")  # GB9
                or g == "SpacingMark"  # GB9a
                or previous == "Prepend"  # GB9b
                or (conjunct == 2 and prop.incb == "Consonant")  # GB9c
                or (pict_zwj and prop.pictographic)  # GB11
                or (ri % 2 == 1 and g == _RI)  # GB12, GB13
            )
        if boundary:
            yield start
        if prop.incb == "Consonant":
            conjunct = 1
        elif prop.incb == "Linker" and conjunct:
            conjunct = 2
        elif prop.incb != "Extend":
            conjunct = 0
        pict_zwj = pict_run and g == "ZWJ"
        pict_run = prop.pictographic or (pict_run and g == "Extend")
        ri = ri + 1 if g == _RI else 0
        previous = g


class _WordUnit(NamedTuple):
    start: Boundary
    kind: str
    last: str
    pictographic: bool


def _significant(units):
    """WB4. Keep the last raw class for WB3c/d, which run before ignoring."""
    pending = None
    for start, prop in units:
        w = prop.word
        if pending is not None:
            if w in _IGNORE and pending.kind not in _NEWLINE:
                pending = pending._replace(last=w)
                continue
            yield pending
        # An initial or post-newline ignored scalar starts its own unit.
        pending = _WordUnit(start, w, w, prop.pictographic)
    if pending is not None:
        yield pending


def _word_break(before, previous, current, after, ri):
    a, b = previous.kind, current.kind
    if a == "CR" and b == "LF":  # WB3
        return False
    if a in _NEWLINE or b in _NEWLINE:  # WB3a/b
        return True
    if previous.last == "ZWJ" and current.pictographic:  # WB3c
        return False
    if previous.last == "WSegSpace" and b == "WSegSpace":  # WB3d
        return False
    if a in _AH and b in _AH:  # WB5
        return False
    if a in _AH and b in _LETTER_MID and after in _AH:  # WB6
        return False
    if before in _AH and a in _LETTER_MID and b in _AH:  # WB7
        return False
    if a == "Hebrew_Letter" and b == "Single_Quote":  # WB7a
        return False
    if a == "Hebrew_Letter" and b == "Double_Quote" and after == "Hebrew_Letter":  # WB7b
        return False
    if before == "Hebrew_Letter" and a == "Double_Quote" and b == "Hebrew_Letter":  # WB7c
        return False
    if (a == "Numeric" and (b == "Numeric" or b in _AH)) or (a in _AH and b == "Numeric"):  # WB8-10
        return False
    if before == "Numeric" and a in _NUMBER_MID and b == "Numeric":  # WB11
        return False
    if a == "Numeric" and b in _NUMBER_MID and after == "Numeric":  # WB12
        return False
    if a == b == "Katakana":  # WB13
        return False
    if (a in _EXTEND_LEFT and b == "ExtendNumLet") or (a == "ExtendNumLet" and b in _EXTEND_LEFT):
        return False  # WB13a/b
    return not (ri % 2 == 1 and b == _RI)  # WB15, WB16, WB999


def _words(units):
    stream = _significant(units)
    before = previous = None
    current = next(stream, None)
    ri = 0
    while current is not None:
        following = next(stream, None)
        after = following.kind if following else None
        if previous is None or _word_break(before, previous, current, after, ri):
            yield current.start
        ri = ri + 1 if current.kind == _RI else 0
        before = previous.kind if previous else None
        previous, current = current, following


def _decode(chunks: Iterable[bytes]) -> Iterator[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("expected UTF-8 byte chunks")
        yield decoder.decode(chunk)
    yield decoder.decode(b"", final=True)


@dataclass(frozen=True)
class Segmenter:
    starts: tuple[int, ...]
    properties: tuple[Properties, ...]

    def __post_init__(self):
        if (
            not self.starts
            or self.starts[0] != 0
            or len(self.starts) != len(self.properties)
            or any(type(p) is not int or not 0 <= p <= 0x10FFFF for p in self.starts)
            or any(a >= b for a, b in zip(self.starts, self.starts[1:]))
        ):
            raise ValueError("invalid segmentation intervals")

    def lookup(self, point: int) -> Properties:
        if type(point) is not int or not 0 <= point <= 0x10FFFF or 0xD800 <= point <= 0xDFFF:
            raise ValueError("expected a Unicode scalar")
        return self.properties[bisect_right(self.starts, point) - 1]

    def boundaries(self, chunks: Iterable[str], *, kind: str) -> Iterator[Boundary]:
        """Yield starts and the final end, or no offsets for empty text."""
        if kind not in ("grapheme", "word"):
            raise ValueError("expected grapheme or word")
        scalar = byte = 0

        def units():
            nonlocal scalar, byte
            for chunk in chunks:
                if not isinstance(chunk, str):
                    raise TypeError("expected text chunks")
                for char in chunk:
                    yield Boundary(scalar, byte), self.lookup(ord(char))
                    scalar += 1
                    byte += len(char.encode("utf-8"))

        split = _graphemes if kind == "grapheme" else _words
        yield from split(units())
        if scalar:
            yield Boundary(scalar, byte)

    def utf8_boundaries(self, chunks: Iterable[bytes], *, kind: str) -> Iterator[Boundary]:
        """Decode incrementally. A malformed or unfinished scalar is an error."""
        yield from self.boundaries(_decode(chunks), kind=kind)


@cache
def packaged() -> Segmenter:
    """Open verified release data lazily, including in an installed wheel."""
    from . import unicode_breaks as pins
    from .unicode_tables import VERSION

    raw = read_bounded_text(
        Path(__file__).with_name("unicode_breaks.json"), "Unicode breaks", max_bytes=256 * 1024
    )
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != pins.TABLES_SHA256:
        raise ValueError("Unicode segmentation table digest mismatch")
    data = strict_json_loads(raw, "Unicode breaks", max_depth=3)
    if data["version"] != VERSION or data["pins"] != pins.PINS_SHA256:
        raise ValueError("wrong Unicode segmentation version or source pins")
    return Segmenter(
        tuple(row[0] for row in data["ranges"]),
        tuple(Properties(*row[1:]) for row in data["ranges"]),
    )
