"""Unicode 17 UTS #39: security data, logical-order comparison keys and identifiers."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from rtl import Display

import casing
import core
import fetch
import normalize
import properties
import scripts
import ucd
import records
from schema_unicode import status_of, valid_types

MAPPINGS = "confusables.txt"
SUMMARY = "confusablesSummary.txt"
INTENTIONAL = "intentional.txt"
STATUS = "IdentifierStatus.txt"
TYPES = "IdentifierType.txt"
ROWS = {MAPPINGS: 6565, SUMMARY: 10992, INTENTIONAL: 77, STATUS: 1649, TYPES: 5104}
# UAX #31 rev. 43, Table 5, minus Common and Inherited (wildcards).
_RECOMMENDED = frozenset(
    "Arab Armn Beng Cyrl Deva Ethi Geor Grek Gujr Guru Hang Hani Hebr Hira Kana Knda Khmr "
    "Laoo Latn Mlym Mymr Orya Sinh Taml Telu Thaa Thai Tibt".split()
)
_CJK = frozenset(("Hanb", "Jpan", "Kore"))
_AUGMENT = {
    "Hani": _CJK,
    "Hira": ("Jpan",),
    "Kana": ("Jpan",),
    "Hang": ("Kore",),
    "Bopo": ("Hanb",),
}
LEVELS = (
    "ASCII-Only",
    "Single Script",
    "Highly Restrictive",
    "Moderately Restrictive",
    "Minimally Restrictive",
    "Unrestricted",
)


class Fields(NamedTuple):
    confusable_class: int
    identifier_status: str
    identifier_type: tuple[str, ...]


class Profile(NamedTuple):
    mapping: Mapping[str, str]
    intentional: tuple[tuple[str, str], ...]
    starts: tuple[int, ...]
    types: tuple[tuple[str, ...], ...]

    def identifier_type(self, point: int) -> tuple[str, ...]:
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected Unicode code point")
        return self.types[bisect_right(self.starts, point) - 1]

    def identifier_status(self, point: int) -> str:
        return status_of(self.identifier_type(point))


def _tokens(field: bytes, at: str, offset: int, limit: int) -> list[bytes]:
    tokens = field.split(b" ")
    for i, token in enumerate(tokens):
        if i >= limit or not casing.SCALAR.fullmatch(token):
            bad = next((j for j, c in enumerate(token) if c not in b"0123456789ABCDEF"), 0)
            raise ValueError(f"{at}: byte {offset + bad}: invalid scalar sequence")
        offset += len(token) + 1
    return tokens


def _text(tokens: list[bytes]) -> str:
    return "".join(chr(int(t, 16)) for t in tokens)


def _rows(name: str, data: bytes):
    for line, raw in enumerate(data.split(b"\n"), 1):
        if raw and not raw.startswith(b"#"):
            yield f"{name}:{line}", raw


def _pairs(name: str, data: bytes):
    seen = set()
    for at, raw in _rows(name, data):
        left, sep, rest = raw.partition(b" ;\t")
        src = _tokens(left, at, 0, 1)
        offset = len(left) + len(sep)
        trailer = b" ;\tMA\t#" if name == MAPPINGS else b"\t#"
        right, end, _ = rest.partition(trailer)
        if not sep or not end:
            stop = len(right.split(b";", 1)[0].rstrip(b" ")) if sep else 0
            raise ValueError(f"{at}: byte {offset + stop}: invalid separator or mapping type")
        dest = _tokens(right, at, offset, 18 if name == MAPPINGS else 1)
        a, b = _text(src), _text(dest)
        key = a if name == MAPPINGS else frozenset((a, b))
        if a == b or key in seen:
            raise ValueError(f"{at}: byte 0: duplicate or reflexive mapping")
        seen.add(key)
        yield a, b
    if len(seen) != ROWS[name]:
        raise ValueError(f"{name}: incomplete mapping inventory")


def _summary(
    data: bytes, mapping: Mapping[str, str], intentional: tuple[tuple[str, str], ...]
) -> dict[str, str]:
    """Regenerate raw classes; compare the summary on exactly the mapping endpoints."""
    classes = {}
    root = None
    count = 0
    for at, raw in _rows(SUMMARY, data):
        marker, _, field = raw.partition(b"\t")
        # U+1F16D's prototype contains a literal TAB; U+2028 and U+2029
        # are data as well. Only LF and the closing display marker delimit.
        display, end, rest = field.partition(" \u200e)\t".encode())
        start = "(\u200e ".encode()
        if marker not in (b"", "←".encode()) or not end or not display.startswith(start):
            raise ValueError(f"{at}: byte 0: invalid summary framing")
        codes, _, names = rest.partition(b"\t")
        offset = len(raw) - len(rest)
        member = _text(_tokens(codes, at, offset, 18))
        if not names or display[len(start) :] != member.encode() or member in classes:
            raise ValueError(f"{at}: byte {offset}: invalid or duplicate summary member")
        if not marker:
            root = member
            count += 1
        elif root is None:
            raise ValueError(f"{at}: byte 0: orphan member")
        classes[member] = root
    if len(classes) != ROWS[SUMMARY] or count != 3417:
        raise ValueError(f"{SUMMARY}: incomplete class inventory")
    prototypes = set(mapping.values())
    if (
        len(prototypes) != 3416
        or prototypes.intersection(mapping)
        or not prototypes.issubset(classes)
        or len({classes[t] for t in prototypes}) != len(prototypes)
        or any(classes.get(a) != classes[b] for a, b in mapping.items())
        or any(classes.get(a) is None or classes[a] != classes.get(b) for a, b in intentional)
    ):
        raise ValueError(f"{SUMMARY}: classes disagree with source pairs")
    return classes


def _ranges(name: str, data: bytes):
    default = b"Restricted" if name == STATUS else b"Not_Character"
    rows = []
    for line, key, field, offset in properties.rows(
        name, data, b"# @missing: 0000..10FFFF; " + default
    ):
        at = f"{name}:{line}"
        tokens = field.decode().split(" ")
        value = tuple(sorted(tokens))
        if name == STATUS:
            valid = value == ("Allowed",)
        else:
            valid = valid_types(value) and value != ("Not_Character",)
        if not valid:
            raise ValueError(f"{at}: byte {offset}: invalid identifier value")
        first, last = ucd.property_range(key, at)
        if first <= 0xDFFF and last >= 0xD800:
            raise ValueError(f"{at}: byte 0: surrogate in range")
        rows.append((first, last, value, line))
    end = -1
    for first, last, value, line in sorted(rows):
        if first <= end:
            raise ValueError(f"{name}:{line}: byte 0: overlapping range")
        end = last
        yield first, last, value
    expected = 33791 if name == STATUS else 159807
    if len(rows) != ROWS[name] or sum(b - a + 1 for a, b, *_ in rows) != expected:
        raise ValueError(f"{name}: incomplete identifier inventory")


def parse(files: dict[str, bytes]) -> Profile:
    return _parse(files[MAPPINGS], files[SUMMARY], files[INTENTIONAL], files[STATUS], files[TYPES])


@lru_cache(maxsize=1)
def _parse(
    mappings: bytes, summary: bytes, intentional: bytes, status: bytes, types: bytes
) -> Profile:
    for name, data in (
        (MAPPINGS, mappings),
        (SUMMARY, summary),
        (INTENTIONAL, intentional),
        (STATUS, status),
        (TYPES, types),
    ):
        if data.split(b"\n", 8)[7:8] != [b"# Version: 17.0.0"]:
            raise ValueError(f"{name}:8: byte 0: expected version 17.0.0")
    mapping = dict(_pairs(MAPPINGS, mappings))
    pairs = tuple(_pairs(INTENTIONAL, intentional))
    _summary(summary, mapping, pairs)
    # The independent status file must be exactly the union of the two
    # allowed types. Keep one total interval index, including all gaps.
    allowed = {p for a, b, _ in _ranges(STATUS, status) for p in range(a, b + 1)}
    derived = set()
    missing = ("Not_Character",)
    changes = {0: missing}
    for a, b, value in _ranges(TYPES, types):
        changes[a] = value
        changes[b + 1] = missing
        if status_of(value) == "Allowed":
            derived.update(range(a, b + 1))
    if allowed != derived:
        raise ValueError("IdentifierStatus and IdentifierType disagree")
    starts = tuple(sorted(changes))
    return Profile(MappingProxyType(mapping), pairs, starts, tuple(changes[k] for k in starts))


def _skeleton(
    profile: Profile, normalizer: normalize.Normalizer, flags: core.CoreIndex, text: str
) -> str:
    decomposed = normalizer.normalize("NFD", text)
    mapped = "".join(
        profile.mapping.get(c, c) for c in decomposed if "DI" not in flags.lookup(ord(c)).flags
    )
    return normalizer.normalize("NFD", mapped)


def _representatives(profile, normalizer, flags):
    # Outside these three sets a singleton is its own key. For each
    # changed key only its unchanged singleton (if any) can lower the minimum.
    candidates = set(normalizer.qc["NFD"]) | set(map(ord, profile.mapping))
    for i, info in enumerate(flags.records):
        if "DI" in info.flags:
            candidates.update(
                range(
                    flags.starts[i], flags.starts[i + 1] if i + 1 < len(flags.starts) else 0x110000
                )
            )
    minima = {}
    for point in sorted(candidates):
        key = _skeleton(profile, normalizer, flags, chr(point))
        if len(key) == 1 and ord(key) not in candidates:
            point = min(point, ord(key))
        minima.setdefault(key, point)
    return MappingProxyType(minima)


def _script_sets(index: scripts.ScriptIndex, text: str) -> set[frozenset[str]]:
    result = set()
    for c in text:
        extensions = index.lookup(ord(c)).extensions
        if "Zyyy" in extensions or "Zinh" in extensions:
            continue
        augmented = set(extensions)
        for code in extensions:
            augmented.update(_AUGMENT.get(code, ()))
        result.add(frozenset(augmented))
    return result


@dataclass(frozen=True)
class Security:
    profile: Profile
    normalizer: normalize.Normalizer
    flags: core.CoreIndex
    scripts: scripts.ScriptIndex
    representatives: Mapping[str, int]
    zero: Mapping[int, int]
    ltr: bytes
    display: Display | None = None

    def internal_skeleton(self, text: str) -> str:
        """UTS #39 §4 internalSkeleton, logical order (no display reordering)."""
        return _skeleton(self.profile, self.normalizer, self.flags, text)

    def bidi_skeleton(self, text: str, base: int | None = 0) -> str:
        """UTS #39 §4. Reorder before prototype substitution, defaulting to LTR."""
        if self.display is None:
            raise ValueError("generation has no bidi data")
        return self.internal_skeleton(self.display.line(text, base).visual)

    def skeleton(self, text: str) -> str:
        """Use the generation's display engine or the bounded UC-6a LTR fast path."""
        if self.display is not None:
            return self.bidi_skeleton(text)
        self.normalizer.quick_check("NFC", text)
        if not all(self.ltr[ord(c)] for c in text):
            raise ValueError("outside assigned LTR repertoire; bidi skeleton unavailable")
        return self.internal_skeleton(text)

    def confusable(self, a: str, b: str) -> bool:
        return self.skeleton(a) == self.skeleton(b)

    def confusable_class(self, point: int) -> int:
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected Unicode scalar")
        return self.representatives.get(self.internal_skeleton(chr(point)), point)

    def fields(self, point: int) -> Fields:
        types = self.profile.identifier_type(point)
        return Fields(self.confusable_class(point), status_of(types), types)

    def mixed_script(self, text: str) -> bool:
        self.normalizer.quick_check("NFC", text)
        sets = _script_sets(self.scripts, text)
        return bool(sets) and not frozenset.intersection(*sets)

    def mixed_numbers(self, text: str) -> bool:
        self.normalizer.quick_check("NFC", text)
        return len({self.zero[p] for p in map(ord, text) if p in self.zero}) > 1

    def _allowed(self, c: str) -> bool:
        # Either an allowed composite or its canonical components can
        # admit the character (UTS #39 §3.1); never use compatibility folding.
        if self.profile.identifier_status(ord(c)) == "Allowed":
            return True
        return all(
            self.profile.identifier_status(ord(d)) == "Allowed"
            for d in self.normalizer.normalize("NFD", c)
        )

    def restriction_level(self, text: str) -> str:
        """Classify well-formed XID names. Outside the profile is level 6."""
        text = self.normalizer.normalize("NFC", text)
        if not text:
            raise ValueError("empty identifier")
        for i, c in enumerate(text):
            prop = "XIDC" if i else "XIDS"
            if prop not in self.flags.lookup(ord(c)).flags:
                raise ValueError(f"identifier: expected {prop} at scalar {i}")
        if not all(map(self._allowed, text)):
            return LEVELS[5]
        if text.isascii():
            return LEVELS[0]
        sets = _script_sets(self.scripts, text)
        if not sets or frozenset.intersection(*sets):
            return LEVELS[1]
        other = frozenset.intersection(*(s for s in sets if "Latn" not in s))
        if other & _CJK:
            return LEVELS[2]
        if other & (_RECOMMENDED - {"Cyrl", "Grek"}):
            return LEVELS[3]
        return LEVELS[4]

    def check_identifier(self, text: str) -> str:
        """BCIR identifier policy: at most Highly Restrictive, one decimal system."""
        level = self.restriction_level(text)
        if level not in LEVELS[:3]:
            raise ValueError(f"identifier refused: {level}")
        if self.mixed_numbers(text):
            raise ValueError("identifier refused: mixed decimal systems")
        return level


def from_sources(files, normalizer, flags, script_index, characters) -> Security:
    profile = parse(files)
    zeros = {}
    ltr = bytearray(0x110000)
    # Exclude explicit directional formatting as well as strong RTL. Do
    # not infer a direction for unassigned points from the host UCD.
    excluded = {b"R", b"AL", b"RLE", b"RLO", b"LRE", b"LRO", b"PDF", b"RLI", b"LRI", b"FSI", b"PDI"}
    for rec in ucd.expanded_rows(characters):
        fields = rec.source.properties
        if records.eligible(fields[0]) and fields[2] not in excluded:
            ltr[rec.point] = 1
        if fields[4]:
            zeros[rec.point] = rec.point - int(fields[4])
    if len(zeros) != 770 or any(
        zeros.get(z + i) != z for z in set(zeros.values()) for i in range(10)
    ):
        raise ValueError("incomplete decimal systems")
    return Security(
        profile,
        normalizer,
        flags,
        script_index,
        _representatives(profile, normalizer, flags),
        MappingProxyType(zeros),
        bytes(ltr),
    )


def build() -> Security:
    return fetch.latin_input().security
