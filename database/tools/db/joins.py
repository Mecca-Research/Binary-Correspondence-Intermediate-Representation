"""AIS-4 equi-joins on authenticated, generation-bound catalog snapshots.

Feed only trusted catalog snapshots here. Protected source records instead
enter through the live admission checks in unicode.join_lookup.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from itertools import groupby, islice
from operator import itemgetter

from . import engine, relational

MAX_PAIRS = 1 << 20


@dataclass(frozen=True)
class Side:
    snapshot: object
    column: str
    terms: tuple[str, ...] = ()

    def __post_init__(self):
        catalog = self.snapshot.catalog
        if not isinstance(catalog, engine.catalog().Catalog):
            raise ValueError("expected an authenticated catalog")
        pin = self.snapshot.digest
        if type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin):
            raise ValueError("invalid catalog generation")
        if type(self.terms) is not tuple or not all(type(t) is str for t in self.terms):
            raise ValueError("expected a tuple of predicates")
        if type(self.column) is not str or self.column not in catalog.table.by_name:
            raise ValueError("unknown join key")
        if self.field.role not in ("numeric", "indexed", "path", "key") or self.field.type not in (
            "string",
            "integer",
        ):
            raise ValueError("join requires a scalar index")

    @property
    def field(self):
        return self.snapshot.catalog.table.by_name[self.column]

    def _selected(self):
        rows = relational.resolve_selection(self.snapshot.catalog, self.terms).rows
        return None if rows is None else frozenset(rows)

    def _measurements(self):
        catalog, name = self.snapshot.catalog, self.column
        selected = self._selected()
        values = catalog.numeric[name]
        # The suffix is unmeasured even when the packed value there is zero.
        for row in islice(catalog.order[name], catalog.measured(name)):
            if selected is None or row in selected:
                yield values[row], row

    def _postings(self):
        catalog, name = self.snapshot.catalog, self.column
        if self.field.role == "key":
            return ((key, (i,)) for i, key in enumerate(catalog.ids))
        if self.field.role == "path":
            return catalog.postings["paths"].items()
        return catalog.postings["columns"][name].items()

    def _literal_rows(self, ids):
        # The historic string index spells a missing cell as NUL + "null".
        # Only this bucket can also name a literal string in a custom table.
        if self.field.type != "string":
            return ()
        values = self.snapshot.catalog.fetch(ids)
        return tuple(i for i in ids if values[i].get(self.column) is not None)

    def _value(self, key):
        if self.field.type == "integer":
            if str(int(key)) != key:
                raise ValueError("noncanonical integer posting")
            return int(key)
        return key

    def groups(self):
        """Yield one ordered list of row IDs per surviving non-null value."""
        if self.field.role == "numeric":
            for key, hits in groupby(self._measurements(), itemgetter(0)):
                yield key, tuple(row for _, row in hits)
            return
        selected = self._selected()
        null = engine.catalog().NULL_KEY
        for key, hits in self._postings():
            if self.field.role == "indexed" and key == null:
                hits = self._literal_rows(hits)
            rows = tuple(hits) if selected is None else tuple(i for i in hits if i in selected)
            if rows:
                yield self._value(key), rows

    def counts(self):
        """Use catalog marginals where exact, otherwise count inside each selection."""
        if self.field.role == "indexed" and not self.terms:
            counts = self.snapshot.catalog.distinct(self.column)
            null = engine.catalog().NULL_KEY
            tally = {self._value(k): n for k, n in counts.items() if k != null}
            if null in counts:
                bucket = self.snapshot.catalog.postings["columns"][self.column][null]
                present = self._literal_rows(bucket)
                if present:
                    tally[null] = len(present)
            return tally
        if self.field.role == "numeric":
            return Counter(key for key, _ in self._measurements())
        return {key: len(ids) for key, ids in self.groups()}


def cardinality(left: Side, right: Side) -> int:
    if left.snapshot.digest != right.snapshot.digest:
        raise ValueError("cross-generation join")
    if left.field.type != right.field.type:
        raise ValueError("different key types")
    a, b = left.counts(), right.counts()
    return sum(a[key] * b[key] for key in a.keys() & b.keys())


def _merge(left, right):
    a, b = left.groups(), right.groups()
    x, y = next(a, None), next(b, None)
    while x and y:
        if x[0] < y[0]:
            x = next(a, None)
        elif x[0] > y[0]:
            y = next(b, None)
        else:
            yield x[1], y[1]
            x, y = next(a, None), next(b, None)


def _probe(left, right):
    by_value = dict(right.groups())
    for key, ids in left.groups():
        if key in by_value:
            yield ids, by_value[key]


def execute(left: Side, right: Side, *, limit=MAX_PAIRS):
    """Independent training oracle. Emit canonical pairs, never partially filled pages."""
    if type(limit) is not int or not 0 <= limit <= MAX_PAIRS:
        raise ValueError("invalid join limit")
    total = cardinality(left, right)
    if total > limit:
        raise ValueError("join exceeds result budget")
    visit = _merge if left.field.role == right.field.role == "numeric" else _probe
    out = []
    for a, b in visit(left, right):
        if len(out) + len(a) * len(b) > total:
            raise ValueError("join exceeds catalog cardinality")
        out.extend((i, j) for i in a for j in b)
    if len(out) != total:
        raise ValueError("incomplete join")
    out.sort()
    return tuple(out)
