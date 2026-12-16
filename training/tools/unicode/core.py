"""Unicode 17 derived core properties: binary flags and Indic_Conjunct_Break."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from typing import NamedTuple

import aliases
import ucd

NAME = "DerivedCoreProperties.txt"
MISSING = b"# @missing: 0000..10FFFF; InCB; None"

# Release totals are per property, not a partition of Unicode. The same
# point can satisfy several flags and also carry one explicit InCB value.
BINARY = {
    "Math": 2322,
    "Alpha": 147421,
    "Lower": 2595,
    "Upper": 2006,
    "Cased": 4632,
    "CI": 2794,
    "CWL": 1488,
    "CWU": 1580,
    "CWT": 1507,
    "CWCF": 1561,
    "CWCM": 3037,
    "IDS": 145916,
    "IDC": 149240,
    "XIDS": 145893,
    "XIDC": 149221,
    "DI": 4174,
    "Gr_Ext": 2232,
    "Gr_Base": 157494,
    "Gr_Link": 69,
}
INCB = {"Linker": 20, "Consonant": 911, "Extend": 2217}


class CoreInfo(NamedTuple):
    flags: tuple[str, ...]
    incb: str


class CoreIndex(NamedTuple):
    starts: tuple[int, ...]
    records: tuple[CoreInfo, ...]

    def lookup(self, point: int) -> CoreInfo:
        """Return the complete sorted flag set and the InCB value, including defaults."""
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected a Unicode code point")
        return self.records[bisect_right(self.starts, point) - 1]


def _vocabulary(vocabulary: aliases.AliasIndex) -> tuple[dict[bytes, str], set[bytes]]:
    # Accept only the release's preferred wire forms. Loose query aliases
    # do not make a new property or a third field legal in the source.
    names = {}
    for short in BINARY:
        prop = vocabulary.property(short)
        if (
            prop is None
            or prop.short != short
            or not vocabulary.value(short, "Y")
            or not vocabulary.value(short, "N")
        ):
            raise ValueError(f"{NAME}: missing binary vocabulary for {short}")
        names[prop.long.encode("ascii")] = short
    incb = vocabulary.property("Indic_Conjunct_Break")
    if incb is None or incb.short != "InCB":
        raise ValueError(f"{NAME}: missing InCB property")
    for label in (*INCB, "None"):
        value = vocabulary.value(incb.short, label)
        if value is None or value.short != label:
            raise ValueError(f"{NAME}: missing InCB value {label}")
    return names, {value.encode("ascii") for value in INCB}


def _ranges(data: bytes, vocabulary: aliases.AliasIndex):
    names, allowed = _vocabulary(vocabulary)
    groups = defaultdict(list)
    default = False
    for line, raw in enumerate(data.split(b"\n"), 1):
        at = f"{NAME}:{line}"
        if raw.startswith(b"#") and raw[1:].lstrip().startswith(b"@missing"):
            if default or raw != MISSING:
                raise ValueError(f"{at}: byte 0: duplicate or invalid InCB default")
            default = True
        if not raw or raw.startswith(b"#"):
            continue
        body = raw.partition(b"#")[0].rstrip(b" ")
        key, sep, tail = body.partition(b";")
        if not sep:
            raise ValueError(f"{at}: byte {len(key)}: expected semicolon")
        fields = tail.lstrip(b" ")
        offset = len(body) - len(fields)
        name, third, value = fields.partition(b";")
        if name == b"InCB":
            label = value.lstrip(b" ")
            if not third or label not in allowed:
                raise ValueError(f"{at}: byte {len(body) - len(label)}: invalid InCB value")
            prop, assignment = "InCB", label.decode("ascii")
        else:
            if name not in names:
                raise ValueError(f"{at}: byte {offset}: unknown core property")
            if third:
                raise ValueError(f"{at}: byte {offset + len(name)}: unexpected binary value")
            prop, assignment = names[name], "Y"
        first, last = ucd.property_range(key, at)
        groups[prop].append((first, last, assignment, line))
    if not default:
        raise ValueError(f"{NAME}: missing InCB default")
    return groups


def parse(files: dict[str, bytes], vocabulary: aliases.AliasIndex) -> CoreIndex:
    """Sweep property boundaries once, so each query needs just one binary search."""
    groups = _ranges(files[NAME], vocabulary)
    events = defaultdict(list)
    counts = Counter()
    for prop, spans in groups.items():
        # InCB restarts at a lower key for each value. Compare all three
        # groups together, but never prohibit overlap with a binary property.
        previous = -1
        previous_line = 0
        for first, last, value, line in sorted(spans):
            if first <= previous:
                raise ValueError(f"{NAME}:{line}: byte 0: {prop} overlaps line {previous_line}")
            previous, previous_line = last, line
            counts[value if prop == "InCB" else prop] += last - first + 1
            events[first].append((prop, value))
            events[last + 1].append((prop, None))
    if counts != BINARY | INCB or sum(map(len, groups.values())) != 13345:
        raise ValueError(f"{NAME}: incomplete 17.0.0 property inventory")

    # End events precede starts at adjacent ranges of the same property.
    # Preserve flags on reserved positions; assignment is a separate question.
    active = {}
    starts = []
    records = []
    for point in sorted({0, *events}):
        if point == 0x110000:
            break
        for prop, value in events[point]:
            if value is None:
                del active[prop]
            else:
                active[prop] = value
        flags = tuple(sorted(active.keys() - {"InCB"}))
        row = CoreInfo(flags, active.get("InCB", "None"))
        if not records or row != records[-1]:
            starts.append(point)
            records.append(row)
    return CoreIndex(tuple(starts), tuple(records))
