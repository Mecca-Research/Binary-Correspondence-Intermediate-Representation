"""AIS-2. Data-only inputs and the independent K_BCIR lookup frontier.

The host supplies immutable columns, calibrated unit prices and an already
authenticated admission. No callback into the planner being checked.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import product

from .cost import DIMS, CostVector, Theta

BACKENDS = ("reference", "native", "q8", "both")
AXIS = {"EXACTNESS": "accuracy", "LATENCY": "compute", "FOOTPRINT": "memory", "STARTUP": "compile"}
MAX_K = 1024


@dataclass(frozen=True)
class Predicate:
    op: str
    values: tuple[str, ...]
    postings: tuple[tuple[str | None, tuple[int, ...]], ...] = ()
    ordered: tuple[tuple[int, int], ...] = ()

    def resolve(self):
        """Union equal keys within one term. A complement is relative to the universe."""
        if self.op in ("lt", "le", "gt", "ge"):
            if len(self.values) != 1 or self.postings:
                raise ValueError("invalid range")
            return None
        if self.op not in ("eq", "ne", "in", "prefix", "isnull", "notnull") or self.ordered:
            raise ValueError("invalid posting predicate")
        if self.op in ("isnull", "notnull"):
            if self.values:
                raise ValueError("unexpected presence operand")
            keys = {None}
        else:
            if not self.values or (self.op != "in" and len(self.values) != 1):
                raise ValueError("invalid posting operands")
            keys = set(self.values)
        rows = set()
        for key, hits in self.postings:
            if self.op == "prefix":
                match = key is not None and key.startswith(self.values[0])
            else:
                match = key in keys
            if match:
                rows.update(hits)
        return self.op in ("ne", "notnull"), tuple(sorted(rows))

    def seek(self):
        x = int(self.values[0])
        cut = bisect_left if self.op in ("ge", "lt") else bisect_right
        mid = cut(self.ordered, x, key=lambda item: item[0])
        return self.ordered[:mid] if self.op in ("lt", "le") else self.ordered[mid:]


@dataclass(frozen=True)
class Selection:
    count: int
    admission: tuple[int, ...] | None = None
    predicates: tuple[Predicate, ...] = ()

    def resolve(self):
        allowed = set(range(self.count)) if self.admission is None else set(self.admission)
        if self.admission is not None and tuple(sorted(allowed)) != self.admission:
            raise ValueError("noncanonical admission")
        postings, ranges = [], []
        for term in self.predicates:
            entry = term.resolve()
            if entry is None:
                if not all(a[0] <= b[0] for a, b in zip(term.ordered, term.ordered[1:])):
                    raise ValueError("unsorted index")
                keys = [row for _, row in term.ordered]
                if len(keys) != len(set(keys)) or any(not 0 <= i < self.count for i in keys):
                    raise ValueError("invalid sorted row")
                ranges.append(term)
            else:
                if any(not 0 <= i < self.count for i in entry[1]):
                    raise ValueError("invalid posting")
                postings.append(entry)
        return allowed, postings, ranges

    @staticmethod
    def intersect(allowed, postings):
        for negative, rows in postings:
            if negative:
                allowed.difference_update(rows)
            else:
                allowed.intersection_update(rows)

    @staticmethod
    def seek(allowed, ranges):
        for term in ranges:
            allowed.intersection_update(row for _, row in term.seek())

    def rows(self):
        if self.admission is None and not self.predicates:
            return None
        allowed, postings, ranges = self.resolve()
        self.intersect(allowed, postings)
        self.seek(allowed, ranges)
        return tuple(sorted(allowed))


@dataclass(frozen=True)
class Space:
    provider: tuple[str, str, int]
    expected: tuple[str, str, int]
    ids: tuple[str, ...]
    corpus: str
    generation: str
    packed: bytes = field(repr=False)
    vector: tuple[int, ...]
    shard: int
    projection: str | None = None
    query_projection: str | None = None
    projection_generation: str | None = None

    @property
    def dim(self):
        return self.provider[2]


@dataclass(frozen=True)
class Query:
    selection: Selection
    ids: tuple[str, ...]
    corpus: str
    generations: tuple[str, ...]
    spaces: tuple[Space, ...]
    k: int
    fusion: str | None = None
    breadth: int = 1
    text: bool = False
    protected: bool = False
    missing: tuple[str, ...] = ()
    # The ordinary catalog planner also considers full-table materialization.
    # A packed request instead has one materialization and no derived column.
    packed: bool = True

    def __post_init__(self):
        if (len(self.spaces), self.fusion) not in ((1, None), (2, "sum"), (2, "cascade")):
            raise ValueError("invalid query arity")
        if (
            type(self.k) is not int
            or type(self.breadth) is not int
            or self.breadth < 1
            or (self.fusion != "cascade" and self.breadth != 1)
        ):
            raise ValueError("invalid breadth or k")
        if self.protected and self.selection.admission is None:
            raise ValueError("missing admission")
        if not self.packed and (self.protected or self.fusion):
            raise ValueError("catalog plans require a single public space")

    def scans(self, rows, shortlist=None):
        n = self.selection.count
        for stage, space in enumerate(self.spaces):
            if stage and shortlist is not None:
                rows = shortlist
            if not 1 <= space.shard <= 65536:
                raise ValueError("invalid shard size")
            for start in range(0, n, space.shard):
                end = min(start + space.shard, n)
                admitted = (
                    end - start
                    if rows is None
                    else bisect_left(rows, end) - bisect_left(rows, start)
                )
                second = stage == 1 and self.fusion == "cascade"
                if second:
                    admitted = min(admitted, self.k * self.breadth)
                limit = MAX_K if self.fusion == "sum" else self.k * (1 if second else self.breadth)
                yield Scan(
                    end - start,
                    admitted,
                    space.dim,
                    min(admitted, limit),
                    second or rows is not None,
                )


@dataclass(frozen=True)
class Scan:
    rows: int
    admitted: int
    dim: int
    k: int
    masked: bool


@dataclass(frozen=True)
class Host:
    available: frozenset[str]
    cached: bool
    derived: bool = False
    files: int = 0
    theta: Theta = field(default_factory=Theta.cool)


@dataclass(frozen=True)
class Candidate:
    backend: str
    materialize: str
    refusals: tuple[str, ...]
    cost: CostVector


@dataclass(frozen=True)
class Decision:
    rows: tuple[int, ...] | None
    candidates: tuple[Candidate, ...]
    winner: Candidate | None


def _refusals(q, backend, host, objective, rows, scans):
    n = q.selection.count
    if objective == "EXACTNESS" and backend == "q8":
        yield "exactness"
    if backend not in host.available:
        yield "availability"
    if rows is not None and any(type(i) is not int or not 0 <= i < n for i in rows):
        yield "coverage"
    if len(q.ids) != n or any(s.ids != q.ids or s.corpus != q.corpus for s in q.spaces):
        yield "binding"
    if any(s.expected != s.provider for s in q.spaces):
        yield "space"
    pins = (
        *q.generations,
        *(s.generation for s in q.spaces),
        *(s.projection_generation for s in q.spaces if s.projection_generation is not None),
    )
    if (
        not q.generations
        or any(type(p) is not str or p != pins[0] for p in pins)
        or not re.fullmatch("[0-9a-f]{64}", pins[0])
        or any(
            s.projection != s.query_projection
            or (s.projection is None) != (s.projection_generation is None)
            for s in q.spaces
        )
    ):
        yield "generation"
    if (
        q.k < 1
        or not n
        or any(
            type(s.dim) is not int
            or not 1 <= s.dim <= 4096
            or len(s.vector) != s.dim
            or len(s.packed) != 2 * len(s.ids) * s.dim
            or any(type(v) is not int or not -32767 <= v <= 32767 for v in s.vector)
            or (backend == "q8" and n * s.dim > 1 << 26)
            for s in q.spaces
        )
        or any(s.admitted and not 1 <= s.k <= min(MAX_K, s.rows) for s in scans)
    ):
        yield "bounds"
    if (
        q.fusion == "sum"
        and backend in ("native", "both")
        and (n if rows is None else len(rows)) > MAX_K
    ) or (q.fusion == "cascade" and q.breadth * q.k > MAX_K):
        yield "fanout"
    if q.missing or (backend == "q8" and (q.protected or q.fusion)):
        yield "engine"


def price(q, host, units, backend, materialize, scans, admitted):
    """Recompute each axis from physical work. Round each shard before summing."""
    n = q.selection.count
    q8 = backend == "q8"
    scans = tuple(s for s in scans if not q.packed or s.admitted or q8)
    elements = [(s.rows if q8 else s.admitted) * s.dim for s in scans]
    rate = (
        units["ns_per_kmac_reference"] + units["ns_per_kmac_native"]
        if backend == "both"
        else units["ns_per_kmac_" + backend]
    )
    compute = rate * sum((x + 1023) // 1024 for x in elements)
    memory = 2 * sum(elements) + sum(s.rows for s in scans if s.masked and not (q.packed and q8))
    if q8:
        compute += units["ns_per_row_q8_quantize"] * sum(s.rows for s in scans)
    if not q.packed and backend in ("reference", "both"):
        compute += n * units["ns_per_row_derived_stored" if host.derived else "ns_per_row_derived"]
    if materialize == "seek":
        files = min(q.k, admitted) if q.packed else host.files
        compute += units["ns_per_row_seek"] * q.k + units["ns_per_file_open"] * files
        memory += q.k * 1024
    elif materialize == "full":
        compute += n * units["ns_per_row_full_scan"]
        memory += n * 1024
    cost = CostVector.of(
        compute=compute,
        memory=memory * units["memory_units_per_byte"],
        compile=units["ns_load_cached_kernel" if host.cached else "ns_compile_kernel"]
        if scans and backend != "reference"
        else 0,
        accuracy=q.k * units["accuracy_penalty_per_result"] if q8 else 0,
        verification=sum(s.admitted for s in scans) * units["verification_units_per_row"]
        if backend == "both"
        else 0,
    )
    if not q.packed:
        return cost
    t = host.theta
    pressures = {
        "compute": 128 * t.thermal + 64 * t.power,
        "memory": 128 * t.mem_pressure + 64 * t.contention,
    }
    return cost.couple(tuple(256 + pressures.get(axis, 0) // 100 for axis in DIMS))


def plan(q: Query, host: Host, objective: str, units: dict[str, int]) -> Decision:
    if any(type(value) is not int or not 0 <= value <= 100 for value in vars(host.theta).values()):
        raise ValueError("invalid query pressures")
    weights = tuple(1024 if axis == AXIS[objective] else 1 for axis in DIMS)
    rows = q.selection.rows()
    scans = tuple(q.scans(rows))
    admitted = q.selection.count if rows is None else len(rows)
    modes = ("seek",) if q.packed else ("seek", "full")
    # Finish the structural census before reading a single calibrated price.
    census = {b: tuple(_refusals(q, b, host, objective, rows, scans)) for b in BACKENDS}
    candidates = []
    for backend, mode in product(BACKENDS, modes if q.text else ("none",)):
        reasons = census[backend]
        # The older public catalog exposes counterfactual prices even on refusals.
        cost = (
            CostVector.zero()
            if reasons and q.packed
            else price(q, host, units, backend, mode, scans, admitted)
        )
        candidates.append(Candidate(backend, mode, reasons, cost))
    legal = (p for p in candidates if not p.refusals)
    return Decision(
        rows, tuple(candidates), min(legal, key=lambda p: p.cost.dot(weights), default=None)
    )
