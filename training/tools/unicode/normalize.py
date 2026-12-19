"""Read pinned Unicode 17 normalization data; qualify the shared UAX #15 engine."""

from __future__ import annotations

from collections import Counter
from types import MappingProxyType
from typing import NamedTuple

import casing
import fetch
import ucd
from bcir.hosted.training.unicode_normalize import FORMS, Normalizer

EXCLUSIONS = "CompositionExclusions.txt"
PROPERTIES = "DerivedNormalizationProps.txt"
TESTS = "NormalizationTest.txt"
PART_COUNTS = (45, 17086, 1936, 194, 735, 38)
# Expanded cardinalities: check even the deprecated properties we don't consume.
_COUNTS = {
    "FC_NFKC": 664,
    "Full_Composition_Exclusion": 1120,
    "NFD_QC": 13253,
    "NFC_QC": 1120 + 132,
    "NFKD_QC": 17086,
    "NFKC_QC": 4965 + 132,
    "Expands_On_NFD": 12236,
    "Expands_On_NFC": 85,
    "Expands_On_NFKD": 13410,
    "Expands_On_NFKC": 1237,
    "NFKC_CF": 10583,
    "NFKC_SCF": 10545,
    "Changes_When_NFKC_Casefolded": 10583,
}
_DEFAULTS = {
    *(f"# @missing: 0000..10FFFF; {form}_QC; Yes" for form in FORMS),
    "# @missing: 0000..10FFFF; NFKC_CF; <code point>",
    "# @missing: 0000..10FFFF; NFKC_SCF; <code point>",
}


class Vector(NamedTuple):
    part: int
    line: int
    columns: tuple[str, ...]


class Profile(NamedTuple):
    exclusions: set[int]
    props: dict[str, dict[int, str]]
    vectors: list[Vector]


def _rows(name: str, data: bytes):
    if not data.endswith(b"# EOF\n"):
        raise ValueError(f"{name}: missing terminator")
    for line, raw in enumerate(data.split(b"\n"), 1):
        body = raw.partition(b"#")[0].rstrip(b" ")
        if body:
            yield line, body


def _sequence(raw: bytes, at: str) -> str:
    tokens = raw.split(b" ")
    if len(tokens) > 18 or not all(casing.SCALAR.fullmatch(t) for t in tokens):
        raise ValueError(f"{at}: invalid scalar sequence")
    return "".join(chr(int(token, 16)) for token in tokens)


def _properties(data: bytes) -> dict[str, dict[int, str]]:
    defaults = [line for line in data.decode().splitlines() if "@missing:" in line]
    if len(defaults) != len(_DEFAULTS) or set(defaults) != _DEFAULTS:
        raise ValueError(f"{PROPERTIES}: invalid defaults")
    props = {name: {} for name in _COUNTS}
    previous = {}
    for line, body in _rows(PROPERTIES, data):
        at = f"{PROPERTIES}:{line}"
        fields = [f.strip(b" ") for f in body.split(b";")]
        if len(fields) not in (2, 3) or fields[1].decode() not in props:
            raise ValueError(f"{at}: unknown property or field count")
        lo, hi = ucd.property_range(fields[0], at)
        name = fields[1].decode()
        values = props[name]
        if lo <= 0xDFFF and hi >= 0xD800 or hi - lo + 1 > _COUNTS[name] - len(values):
            raise ValueError(f"{at}: invalid property range")
        group = name
        if name.endswith("_QC"):
            allowed = (b"N", b"M") if name.endswith("C_QC") else (b"N",)
            if len(fields) != 3 or fields[2] not in allowed:
                raise ValueError(f"{at}: invalid quick check")
            value = fields[2].decode()
            group += value
        elif name in ("FC_NFKC", "NFKC_CF", "NFKC_SCF"):
            if len(fields) != 3 or (name == "FC_NFKC" and not fields[2]):
                raise ValueError(f"{at}: missing mapping")
            value = _sequence(fields[2], at) if fields[2] else ""
        else:
            if len(fields) != 2:
                raise ValueError(f"{at}: unexpected binary property value")
            value = "Y"
        if lo <= previous.get(group, -1):
            raise ValueError(f"{at}: duplicate or unordered range")
        previous[group] = hi
        for point in range(lo, hi + 1):
            if point in values:
                raise ValueError(f"{at}: overlapping property values")
            values[point] = value
    if {k: len(v) for k, v in props.items()} != _COUNTS:
        raise ValueError(f"{PROPERTIES}: incomplete property inventory")
    if props["NFKC_CF"].keys() != props["Changes_When_NFKC_Casefolded"].keys():
        raise ValueError(f"{PROPERTIES}: inconsistent folding coverage")
    return props


def _vectors(data: bytes) -> list[Vector]:
    part = previous = -1
    rows = []
    counts = [0] * len(PART_COUNTS)
    for line, body in _rows(TESTS, data):
        at = f"{TESTS}:{line}"
        if body.startswith(b"@"):
            part += 1
            if part >= len(counts) or body != f"@Part{part}".encode():
                raise ValueError(f"{at}: invalid part")
            continue
        fields = body.split(b";")
        if part < 0 or len(fields) != 6 or fields[-1]:
            raise ValueError(f"{at}: expected five terminated columns")
        columns = tuple(_sequence(field, at) for field in fields[:-1])
        if part == 1:
            if len(columns[0]) != 1 or ord(columns[0]) <= previous:
                raise ValueError(f"{at}: expected strictly ordered singletons")
            previous = ord(columns[0])
        rows.append(Vector(part, line, columns))
        counts[part] += 1
    if tuple(counts) != PART_COUNTS:
        raise ValueError(f"{TESTS}: incomplete test suite: {counts}")
    return rows


def parse(files: dict[str, bytes]) -> Profile:
    excluded = set()
    for line, key in _rows(EXCLUSIONS, files[EXCLUSIONS]):
        if not casing.SCALAR.fullmatch(key) or int(key, 16) in excluded:
            raise ValueError(f"{EXCLUSIONS}:{line}: invalid or duplicate scalar")
        excluded.add(int(key, 16))
    if len(excluded) != 81:
        raise ValueError(f"{EXCLUSIONS}: incomplete exclusions")
    return Profile(excluded, _properties(files[PROPERTIES]), _vectors(files[TESTS]))


def from_sources(
    source: Profile, characters: dict[str, bytes], case: casing.CaseIndex
) -> Normalizer:
    combining = {}
    decomposition = {}
    compat = set()
    encoded = set()
    for row in ucd.expanded_rows(characters):
        point = row.point
        fields = row.source.properties
        if fields[0] not in (b"Cs", b"Co"):
            encoded.add(point)
        if fields[1] != b"0":
            combining[point] = int(fields[1])
        if fields[3]:
            parts = fields[3].split()
            if parts[0].startswith(b"<"):
                compat.add(point)
                parts = parts[1:]
            decomposition[point] = tuple(int(p, 16) for p in parts)

    # Bound expansion even for a malformed, freshly re-pinned graph.
    lengths = {}

    def length(point: int, depth: int) -> int:
        if point not in encoded or depth > 18:
            raise ValueError(f"unassigned or cyclic decomposition at U+{point:04X}")
        if point not in decomposition:
            return 1
        if point not in lengths:
            n = sum(length(p, depth + 1) for p in decomposition[point])
            if n > 18:
                raise ValueError(f"excessive decomposition at U+{point:04X}")
            lengths[point] = n
        return lengths[point]

    excluded = source.exclusions.copy()
    composition = {}
    for point, parts in decomposition.items():
        length(point, 0)
        if point in compat:
            continue
        if len(parts) == 1 or parts[0] in combining or point in combining:
            excluded.add(point)
        elif len(parts) != 2:
            raise ValueError(f"invalid canonical pair at U+{point:04X}")
        elif point not in excluded:
            if parts in composition:
                raise ValueError(f"duplicate composition at U+{point:04X}")
            composition[parts] = point
    if excluded != source.props["Full_Composition_Exclusion"].keys():
        raise ValueError("composition exclusions disagree with derived property")

    folding = {
        point: "".join(map(chr, fold.mapping))
        for point, rules in case.by_point.items()
        for fold in rules.folds
        if fold.status in ("C", "F")
    }
    checks = {form: MappingProxyType(source.props[form + "_QC"]) for form in FORMS}
    return Normalizer(
        fetch.VERSION,
        MappingProxyType(combining),
        MappingProxyType(decomposition),
        frozenset(compat),
        MappingProxyType(composition),
        MappingProxyType(checks),
        MappingProxyType(folding),
        MappingProxyType(source.props["NFKC_CF"]),
    )


def _inputs():
    files = fetch._profile(None, "normalization")[1]
    characters = fetch.verified(profile="characters")[1]
    case = fetch._profile(None, "case")[1]
    if not files["LICENSE"] == characters["LICENSE"] == case["LICENSE"]:
        raise ValueError("inconsistent normalization notices")
    return parse(files), characters, casing.parse(case, characters)


def build() -> Normalizer:
    """Construct read-only tables from the three verified profiles, entirely offline."""
    return from_sources(*_inputs())


# Zero-based expected column for each input column, per the suite header.
_IDENTITIES = {
    "NFC": (1, 1, 1, 3, 3),
    "NFD": (2, 2, 2, 4, 4),
    "NFKC": (3, 3, 3, 3, 3),
    "NFKD": (4, 4, 4, 4, 4),
}


def _check_folds(engine: Normalizer, case: casing.CaseIndex) -> None:
    for point, rules in case.by_point.items():
        expected = next((f.mapping for f in rules.folds if f.status in ("F", "C")), (point,))
        text = engine.casefold(chr(point))
        if tuple(map(ord, text)) != expected or engine.casefold(text) != text:
            raise ValueError(f"full fold at U+{point:04X}")
    if engine.casefold("Straße İI ς ﬀ") != "strasse i\u0307i σ ff":
        raise ValueError("full default fold selected a simple or Turkic rule")
    if engine.nfkc_casefold("Ａ\u00ad\u030aＦß") != "åfss":
        raise ValueError("NFKC_CF deletion or cross-boundary composition")

    # Independent derivation from default folding, NFKC and the core DI ranges.
    core = fetch.core_index()
    ignored = {
        point
        for first, stop, record in zip(
            core.starts, (*core.starts[1:], 0x110000), core.records, strict=True
        )
        if "DI" in record.flags
        for point in range(first, stop)
    }
    candidates = (
        engine.decomposition.keys() | engine.folding.keys() | ignored | engine.nfkc_cf.keys()
    )
    for point in candidates:
        original = text = chr(point)
        for _ in range(4):
            folded = engine.casefold(text)
            updated = engine.normalize("NFKC", "".join(c for c in folded if ord(c) not in ignored))
            if text == updated:
                break
            text = updated
        else:
            raise ValueError(f"unstable folding at U+{point:04X}")
        if (
            engine.nfkc_cf.get(point, original) != text
            or engine.nfkc_casefold(original) != text
            or engine.nfkc_casefold(text) != text
        ):
            raise ValueError(f"NFKC_CF at U+{point:04X}")
    if (len(engine.folding), len(engine.nfkc_cf), len(ignored)) != (1585, 10583, 4174):
        raise ValueError("incomplete folding coverage")


def check() -> Normalizer:
    """Exercise both paths, then compare with the host strictly as an oracle."""
    import unicodedata

    source, characters, case = _inputs()
    engine = from_sources(source, characters, case)
    # Same common repertoire on every supported interpreter. UAX #15 stability
    # gives an empty exception list: any differing result is a failure.
    overlap = {
        point
        for lo, hi, age in ucd.age_ranges(characters["DerivedAge.txt"])
        if tuple(map(int, age.split(b"."))) <= (14, 0)
        for point in range(lo, hi + 1)
        if not 0xD800 <= point <= 0xDFFF
    }
    comparisons = 0

    def compare(form: str, text: str, pinned: str) -> None:
        nonlocal comparisons
        host = unicodedata.normalize(form, text)
        if host != pinned:
            raise ValueError(
                f"host UCD {unicodedata.unidata_version} {form}({text!a}): {host!a} != {pinned!a}"
            )
        comparisons += 1

    part_one = set()
    identities = 0
    for part, line, columns in source.vectors:
        if part == 1:
            part_one.add(ord(columns[0]))
        for i, text in enumerate(columns):
            shared = all(ord(ch) in overlap for ch in text)
            for form, indices in _IDENTITIES.items():
                expected = columns[indices[i]]
                full = engine.normalize(form, text, quick=False)
                if (
                    full != expected
                    or engine.normalize(form, text) != expected
                    or engine.is_normalized(form, text) != (expected == text)
                ):
                    raise ValueError(
                        f"{TESTS}:{line} Part {part}, {form}(c{i + 1}={text!a}): full {full!a}, expected {expected!a}"
                    )
                if shared:
                    compare(form, text, full)
                identities += 1

    _check_folds(engine, case)
    if part_one != engine.qc["NFKD"].keys() or identities != 400680:
        raise ValueError("missing Part 1 singletons or identities")
    if len(engine.composition) != 961 or len(engine.combining) != 968:
        raise ValueError("incomplete composition or combining classes")
    for form, counts in engine.qc.items():
        maybe = 132 if form.endswith("C") else 0
        if Counter(counts.values())["M"] != maybe:
            raise ValueError(f"incomplete {form} quick checks")

    # The file asks for assigned characters. Strengthen that to all scalars,
    # including reserved values, private use, noncharacters and U+10FFFF.
    invariant = 0
    for point in range(0x110000):
        if 0xD800 <= point <= 0xDFFF:
            continue
        text = chr(point)
        for form in FORMS:
            if point not in part_one:
                if (
                    engine.normalize(form, text, quick=False) != text
                    or engine.normalize(form, text) != text
                ):
                    raise ValueError(f"Part 1 invariant: {form} U+{point:04X}")
                invariant += 1
            if point in overlap:
                compare(form, text, engine.normalize(form, text) if point in part_one else text)
    if invariant != 4379912 or len(overlap) != 282296 or comparisons != 1524756:
        raise ValueError(
            f"coverage drift: {invariant} invariant, {len(overlap)} overlap, {comparisons} comparisons"
        )
    print(
        f"Unicode {engine.version}: {len(source.vectors)} rows, {identities} identities, "
        f"{invariant} other singleton identities, {len(engine.folding)} full folds, "
        f"{len(engine.nfkc_cf)} NFKC_CF; host UCD {unicodedata.unidata_version}: "
        f"{comparisons} comparisons on <=14.0, 0 differences"
    )
    return engine
