"""Unicode 17 Script and Script_Extensions, resolved through the pinned sc vocabulary."""

from __future__ import annotations

import re
from bisect import bisect_right
from operator import attrgetter
from typing import NamedTuple

import aliases
import ucd

SCRIPTS = "Scripts.txt"
EXTENSIONS = "ScriptExtensions.txt"
DEFAULTS = {
    SCRIPTS: b"# @missing: 0000..10FFFF; Unknown",
    EXTENSIONS: b"# @missing: 0000..10FFFF; <script>",
}
POINT = re.compile(ucd.POINT)
SYMBOL = re.compile(rb"[A-Za-z]+(?:_[A-Za-z]+)*")
IMPLICIT = frozenset({"Zyyy", "Zinh", "Zzzz"})
_FIRST = attrgetter("first")


class Span(NamedTuple):
    first: int
    last: int
    codes: tuple[str, ...]
    line: int


class ScriptInfo(NamedTuple):
    script: str
    extensions: tuple[str, ...]


def _find(spans: tuple[Span, ...], point: int) -> tuple[str, ...] | None:
    i = bisect_right(spans, point, key=_FIRST) - 1
    if i >= 0 and point <= spans[i].last:
        return spans[i].codes
    return None


class ScriptIndex(NamedTuple):
    scripts: tuple[Span, ...]
    extensions: tuple[Span, ...]

    def lookup(self, point: int) -> ScriptInfo:
        """Return sc and the complete, sorted scx set for a Unicode code point."""
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected a Unicode code point")
        primary = _find(self.scripts, point) or ("Zzzz",)
        override = _find(self.extensions, point)
        return ScriptInfo(primary[0], override or primary)


def _codes(
    raw: bytes, offset: int, at: str, extension: bool, vocabulary: aliases.AliasIndex
) -> tuple[str, ...]:
    codes = set()
    for token in raw.split(b" "):
        if not SYMBOL.fullmatch(token):
            match = SYMBOL.match(token)
            bad = offset + (match.end() if match else 0)
            raise ValueError(f"{at}: byte {bad}: malformed script")
        label = token.decode("ascii")
        value = vocabulary.value("sc", label)
        # The query API is loose, but the two wire formats require the
        # preferred long and short spellings respectively.
        if value is None or label != (value.short if extension else value.long):
            raise ValueError(f"{at}: byte {offset}: unknown or noncanonical script {label!r}")
        code = value.short
        # Hrkt is a reserved alias, not an assigned script in this profile.
        if code in {"Hrkt", "Zzzz"} or (extension and code in IMPLICIT):
            raise ValueError(f"{at}: byte {offset}: illegal explicit script {code}")
        if code in codes:
            raise ValueError(f"{at}: byte {offset}: duplicate script {code}")
        if codes and not extension:
            raise ValueError(f"{at}: byte {offset}: expected one Script value")
        codes.add(code)
        offset += len(token) + 1
    return tuple(sorted(codes))


def _ranges(name: str, data: bytes, vocabulary: aliases.AliasIndex) -> tuple[Span, ...]:
    spans = []
    default = False
    for line, raw in enumerate(data.split(b"\n"), 1):
        at = f"{name}:{line}"
        if raw.startswith(b"#") and raw[1:].lstrip().startswith(b"@missing"):
            if default or raw != DEFAULTS[name]:
                raise ValueError(f"{at}: byte 0: duplicate or invalid default")
            default = True
        if not raw or raw.startswith(b"#"):
            continue
        body = raw.partition(b"#")[0].rstrip(b" ")
        key, sep, field = body.partition(b";")
        if not sep:
            raise ValueError(f"{at}: byte {len(key)}: expected semicolon")
        bounds = key.rstrip(b" ").split(b"..", 1)
        offset = 0
        for token in bounds:
            if not POINT.fullmatch(token):
                first_bad = next(
                    (i for i, c in enumerate(token) if c not in b"0123456789ABCDEF"), 0
                )
                raise ValueError(f"{at}: byte {offset + first_bad}: invalid code point")
            offset += len(token) + 2
        values = field.lstrip(b" ")
        codes = _codes(values, len(body) - len(values), at, name == EXTENSIONS, vocabulary)
        lo = int(bounds[0], 16)
        hi = int(bounds[1], 16) if len(bounds) == 2 else lo
        if len(bounds) == 2 and hi <= lo:
            raise ValueError(f"{at}: byte {len(bounds[0]) + 2}: expected an increasing range")
        spans.append(Span(lo, hi, codes, line))
    if not default or not spans:
        raise ValueError(f"{name}: missing default or empty script inventory")
    # Scripts.txt groups by script. Check across groups, not just nearby lines.
    spans.sort(key=_FIRST)
    for left, right in zip(spans, spans[1:]):
        if right.first <= left.last:
            raise ValueError(f"{name}:{right.line}: byte 0: overlap with line {left.line}")
    return tuple(spans)


def parse(files: dict[str, bytes], vocabulary: aliases.AliasIndex) -> ScriptIndex:
    """Validate both source files together before exposing either lookup."""
    scripts = _ranges(SCRIPTS, files[SCRIPTS], vocabulary)
    extensions = _ranges(EXTENSIONS, files[EXTENSIONS], vocabulary)
    # An extension interval can cross a Script boundary (U+1133B..U+1133C).
    # UAX #24: a specific primary script must remain in the extension set.
    for span in extensions:
        for point in range(span.first, span.last + 1):
            primary = _find(scripts, point)
            if primary is None or (primary[0] not in IMPLICIT and primary[0] not in span.codes):
                raise ValueError(
                    f"{EXTENSIONS}:{span.line}: byte 0: inconsistent Script at U+{point:04X}"
                )

    for name, spans, expected in (
        (SCRIPTS, scripts, (2287, 159866, 174)),
        (EXTENSIONS, extensions, (206, 669, 118)),
    ):
        coverage = sum(span.last - span.first + 1 for span in spans)
        census = len(spans), coverage, len({span.codes for span in spans})
        if census != expected:
            raise ValueError(f"{name}: unexpected 17.0.0 script inventory: {census}")
    return ScriptIndex(scripts, extensions)
