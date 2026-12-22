"""Unicode 17 derived core properties: binary flags and Indic_Conjunct_Break."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from typing import NamedTuple

import aliases
import properties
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
    names = properties.binary_names(NAME, vocabulary, BINARY)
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
    for line, key, fields, offset in properties.rows(NAME, data, MISSING):
        at = f"{NAME}:{line}"
        name, third, value = fields.partition(b";")
        if name == b"InCB":
            label = value.lstrip(b" ")
            if not third or label not in allowed:
                pos = offset + len(fields) - len(label)
                raise ValueError(f"{at}: byte {pos}: invalid InCB value")
            prop, assignment = "InCB", label.decode("ascii")
        else:
            if name not in names:
                raise ValueError(f"{at}: byte {offset}: unknown core property")
            if third:
                raise ValueError(f"{at}: byte {offset + len(name)}: unexpected binary value")
            prop = assignment = names[name]
        first, last = ucd.property_range(key, at)
        groups[prop].append((first, last, assignment, line))
    return groups


def parse(files: dict[str, bytes], vocabulary: aliases.AliasIndex) -> CoreIndex:
    """Sweep property boundaries once, so each query needs just one binary search."""
    groups = _ranges(files[NAME], vocabulary)
    starts = []
    records = []
    for point, active in properties.runs(NAME, groups, BINARY | INCB, 13345):
        flags = tuple(sorted(active.keys() - {"InCB"}))
        row = CoreInfo(flags, active.get("InCB", "None"))
        if not records or row != records[-1]:
            starts.append(point)
            records.append(row)
    return CoreIndex(tuple(starts), tuple(records))
