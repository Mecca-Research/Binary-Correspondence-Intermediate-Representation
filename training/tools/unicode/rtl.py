"""Pinned Unicode 17 display permutations, logical byte origins and Arabic/Syriac joining forms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import bidi
import records
import ucd
from bcir.asn1.unicode_record import BIDI

DEFAULTS = {
    "Left_To_Right": "L",
    "Right_To_Left": "R",
    "Arabic_Letter": "AL",
    "European_Terminator": "ET",
}
ROWS = {
    "DerivedBidiClass.txt": 2323,
    "BidiBrackets.txt": 128,
    "BidiMirroring.txt": 428,
    "ArabicShaping.txt": 834,
}


def _rows(files, name, width):
    count = 0
    for line, raw in enumerate(files[name].decode().splitlines(), 1):
        text = raw.partition("#")[0].strip()
        if not text:
            continue
        fields = [f.strip() for f in text.split(";")]
        if len(fields) != width or not all(fields):
            raise ValueError(f"{name}:{line}: malformed properties")
        yield f"{name}:{line}", fields
        count += 1
    if count != ROWS[name]:
        raise ValueError(f"{name}: incomplete properties")


def _classes(files):
    name = "DerivedBidiClass.txt"
    data = bytearray([255]) * 0x110000
    defaults = 0
    for line in files[name].splitlines():
        if line.startswith(b"# @missing: "):
            key, kind = line[12:].split(b"; ")
            a, b = ucd.property_range(key, name)
            if kind.decode() not in DEFAULTS:
                raise ValueError("invalid Bidi_Class default")
            data[a : b + 1] = bytes([BIDI.index(DEFAULTS[kind.decode()])]) * (b - a + 1)
            defaults += 1
    if defaults != 24 or 255 in data:
        raise ValueError("incomplete Bidi_Class defaults")
    seen = bytearray(len(data))
    for at, (key, kind) in _rows(files, name, 2):
        a, b = ucd.property_range(key.encode(), at)
        if any(seen[a : b + 1]) or kind not in BIDI:
            raise ValueError(f"{at}: duplicate or invalid Bidi_Class")
        seen[a : b + 1] = b"\1" * (b - a + 1)
        data[a : b + 1] = bytes([BIDI.index(kind)]) * (b - a + 1)
    return bytes(data)


def _point(key, at):
    a, b = ucd.property_range(key.encode(), at)
    if a != b or 0xD800 <= a <= 0xDFFF:
        raise ValueError(f"{at}: expected a scalar")
    return a


def parse(files, joining, characters):
    classes = _classes(files)
    brackets, mirrors, groups = {}, {}, {}
    for at, (key, partner, kind) in _rows(files, "BidiBrackets.txt", 3):
        cp = _point(key, at)
        if cp in brackets or kind not in ("o", "c") or BIDI[classes[cp]] != "ON":
            raise ValueError(f"{at}: invalid bracket")
        brackets[cp] = (_point(partner, at), kind == "o")
    for at, (key, other) in _rows(files, "BidiMirroring.txt", 2):
        cp = _point(key, at)
        if cp in mirrors:
            raise ValueError(f"{at}: repeated mirror")
        mirrors[cp] = _point(other, at)
    for cp, (partner, opening) in brackets.items():
        if brackets.get(partner) != (cp, not opening) or mirrors.get(cp) != partner:
            raise ValueError("asymmetric bracket or mirror")
    for at, (key, _, kind, group) in _rows(files, "ArabicShaping.txt", 4):
        cp = _point(key, at)
        if cp in groups or joining.get(cp, "U") != kind:
            raise ValueError(f"{at}: repeated or inconsistent joining type")
        groups[cp] = group
    assigned = bytearray(len(classes))
    marks = set()
    for row in ucd.expanded_rows(characters):
        cp, fields = row.point, row.source.properties
        if not records.eligible(fields[0]):
            continue
        assigned[cp] = 1
        if fields[0] in (b"Mn", b"Me"):
            marks.add(cp)
        if BIDI[classes[cp]] != fields[2].decode() or (cp in mirrors and fields[7] != b"Y"):
            raise ValueError(f"U+{cp:04X}: direction or mirror disagrees with UnicodeData")
    return Display(
        classes,
        MappingProxyType(brackets),
        MappingProxyType(mirrors),
        joining,
        MappingProxyType(groups),
        bytes(assigned),
        frozenset(marks),
    )


class Line(NamedTuple):
    order: bidi.Order  # L2, before combining-mark placement
    visual: str
    logical: tuple[int, ...]  # visual slot -> logical scalar
    spans: tuple[tuple[int, int], ...]  # visual slot -> logical half-open byte span


@dataclass(frozen=True)
class Display:
    classes: bytes
    brackets: Mapping[int, tuple[int, bool]]
    mirrors: Mapping[int, int]
    joining: Mapping[int, str]
    groups: Mapping[int, str]
    assigned: bytes
    marks: frozenset[int]

    def order(self, points, base=None):
        return bidi.resolve(
            [BIDI[self.classes[cp]] for cp in points], base, points=points, brackets=self.brackets
        )

    def line(self, text, base=None):
        """Apply L3/L4 to one assigned line. Never replace the stored logical text."""
        if not isinstance(text, str) or len(text) > bidi.LIMIT:
            raise ValueError("expected a bounded line")
        points = tuple(map(ord, text))
        if any(not self.assigned[cp] for cp in points):
            raise ValueError("unassigned display character")
        order = self.order(points, base)
        visual = list(order.indices)
        # L3. Restore a reversed nonspacing sequence with its base, in logical order.
        i = 0
        while i < len(visual):
            start = i
            while (
                i < len(visual) and points[visual[i]] in self.marks and order.levels[visual[i]] & 1
            ):
                i += 1
            if i > start:
                if i < len(visual) and order.levels[visual[i]] == order.levels[visual[start]]:
                    i += 1
                visual[start:i] = visual[start:i][::-1]
            else:
                i += 1
        offsets = [0]
        for c in text:
            offsets.append(offsets[-1] + len(c.encode()))
        shown = "".join(
            chr(self.mirrors.get(points[j], points[j])) if order.levels[j] & 1 else text[j]
            for j in visual
        )
        return Line(
            order, shown, tuple(visual), tuple((offsets[j], offsets[j + 1]) for j in visual)
        )

    def forms(self, text):
        """Default joining context by logical scalar. No glyph substitution or font metrics."""
        if (
            not isinstance(text, str)
            or len(text) > bidi.LIMIT
            or any(not self.assigned[ord(c)] for c in text)
        ):
            raise ValueError("expected a bounded assigned string")
        kinds = [self.joining.get(ord(c), "U") for c in text]
        forms = [None] * len(text)

        # Unicode 17 §9.3, S1–S3. Work in logical order, skipping transparent
        # scalars on both sides. Only a word-final Alaph gets a special form.
        def finish(left, pos, right):
            joins = left is not None and kinds[left] in ("D", "L", "C")
            if (
                self.groups.get(ord(text[pos])) == "ALAPH"
                and right == "U"
                and left is not None
                and kinds[left] != "U"
            ):
                if joins:
                    return "final-joining"
                if self.groups.get(ord(text[left])) == "DALATH RISH":
                    return "final-dalath-rish"
                return "final-nonjoining"
            if kinds[pos] not in ("R", "D", "L"):
                return None
            before = joins and kinds[pos] in ("D", "R")
            after = kinds[pos] in ("D", "L") and right in ("D", "R", "C")
            return ("isolated", "initial", "final", "medial")[2 * before + after]

        penultimate = None
        previous = None
        for i, kind in enumerate(kinds):
            if kind == "T":
                continue
            if previous is not None:
                forms[previous] = finish(penultimate, previous, kind)
            penultimate, previous = previous, i
        if previous is not None:
            forms[previous] = finish(penultimate, previous, "U")
        return tuple(forms)
