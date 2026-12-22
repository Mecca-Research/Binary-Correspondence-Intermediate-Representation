"""Unicode 17 PropList binary flags, separate from derived core properties."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from typing import NamedTuple

import aliases
import properties
import ucd

NAME = "PropList.txt"

# Release totals in file order. These count memberships, not distinct keys.
BINARY = {
    "WSpace": 25,
    "Bidi_C": 12,
    "Join_C": 2,
    "Dash": 31,
    "Hyphen": 11,
    "QMark": 30,
    "Term": 291,
    "OMath": 1362,
    "Hex": 44,
    "AHex": 22,
    "OAlpha": 1510,
    "Ideo": 110943,
    "Dia": 1247,
    "Ext": 62,
    "OLower": 312,
    "OUpper": 120,
    "NChar": 66,
    "OGr_Ext": 160,
    "IDSB": 13,
    "IDST": 2,
    "IDSU": 2,
    "Radical": 329,
    "UIdeo": 101996,
    "ODI": 3776,
    "Dep": 15,
    "SD": 50,
    "LOE": 19,
    "OIDS": 6,
    "OIDC": 16,
    "ID_Compat_Math_Continue": 43,
    "ID_Compat_Math_Start": 13,
    "STerm": 170,
    "VS": 260,
    "Pat_WS": 11,
    "Pat_Syn": 2760,
    "PCM": 13,
    "RI": 26,
    "MCM": 14,
}


class PropListIndex(NamedTuple):
    starts: tuple[int, ...]
    records: tuple[tuple[str, ...], ...]

    def lookup(self, point: int) -> tuple[str, ...]:
        """Return sorted short names of true flags; every omitted flag is false."""
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected a Unicode code point")
        return self.records[bisect_right(self.starts, point) - 1]


def parse(files: dict[str, bytes], vocabulary: aliases.AliasIndex) -> PropListIndex:
    names = properties.binary_names(NAME, vocabulary, BINARY)
    groups = defaultdict(list)
    for line, key, fields, offset in properties.rows(NAME, files[NAME]):
        at = f"{NAME}:{line}"
        name, third, _ = fields.partition(b";")
        if name not in names:
            raise ValueError(f"{at}: byte {offset}: unknown PropList property")
        if third:
            raise ValueError(f"{at}: byte {offset + len(name)}: unexpected binary value")
        first, last = ucd.property_range(key, at)
        prop = names[name]
        groups[prop].append((first, last, prop, line))

    starts = []
    records = []
    for point, active in properties.runs(NAME, groups, BINARY, 1744):
        flags = tuple(sorted(active))
        if not records or flags != records[-1]:
            starts.append(point)
            records.append(flags)
    return PropListIndex(tuple(starts), tuple(records))
