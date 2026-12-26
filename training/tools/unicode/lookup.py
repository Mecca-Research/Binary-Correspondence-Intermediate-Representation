"""SLM-2 and SLM-3. Plan and execute a lookup against a trusted, immutable catalog and packed sets.

Only LookupRequest comes from the caller. The service owns the index, the
identity, purpose, clock and available backends. A plan is an explanation,
never authority to run a previously selected mask.
"""

from __future__ import annotations

import hashlib
import heapq
import re
import sys
from array import array
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from db import engine, retrieval, sources

plan = engine.planner()
native = engine.load("bcir_native")
embed = engine.load("embed_chunks")
Objective = plan.Objective
Theta = plan.Theta
PlanError = plan.PlanError

ENGINE_COLUMNS = frozenset(
    (
        "uca_primary",
        "uca_secondary",
        "uca_tertiary",
        "uca_variable",
        "confusable_class",
        "identifier_status",
        "identifier_type",
        "idna_status",
        "idna_mapping",
    )
)


@dataclass(frozen=True)
class Vector:
    provider: tuple[str, str, int]
    codes: tuple[int, ...]
    projection_generation: str | None = None
    projection_digest: str | None = None

    @classmethod
    def encode(cls, provider, text):
        rows = provider.encode([text])
        if len(rows) != 1:
            raise PlanError("provider did not produce one query")
        return cls(
            (provider.name, provider.revision, provider.dim), tuple(embed.quantize_q15(rows))
        )


@dataclass(frozen=True)
class Space:
    """Ingest-side manifest and immutable, native-endian int16 buffer.

    The corpus pin here is the catalog fingerprint. The embedding set's
    source digest is independently reconciled at ingest.
    """

    name: str
    provider: tuple[str, str, int]
    ids: tuple[str, ...]
    corpus: str
    generation: str
    packed: bytes = field(repr=False)
    shard_size: int = plan.MAX_PATTERNS
    projection_digest: str | None = None
    codes_digest: bytes = field(init=False, repr=False)

    def __post_init__(self):
        model, revision, dim = self.provider
        if (
            type(self.provider) is not tuple
            or not isinstance(model, str)
            or not model.strip()
            or not isinstance(revision, str)
            or not revision.strip()
            or type(dim) is not int
            or type(self.shard_size) is not int
            or self.shard_size < 1
        ):
            raise PlanError("invalid embedding manifest")
        if self.projection_digest is not None and (
            type(self.projection_digest) is not str
            or not re.fullmatch("[0-9a-f]{64}", self.projection_digest)
        ):
            raise PlanError("generation: expected a full projection digest")
        if type(self.packed) is not bytes or type(self.ids) is not tuple:
            raise PlanError("expected immutable space")
        if len(self.packed) != 2 * len(self.ids) * dim or -32768 in self.codes:
            raise PlanError("invalid Q15 set shape or code")
        # Bind once at ingest. Replaying a protected request must never rescan denied rows.
        raw = self.packed
        if sys.byteorder != "little":
            swapped = array("h", self.packed)
            swapped.byteswap()
            raw = swapped.tobytes()
        object.__setattr__(self, "codes_digest", hashlib.sha256(raw).digest())

    @property
    def codes(self):
        return memoryview(self.packed).cast("h")

    @classmethod
    def from_set(cls, name, loaded, snapshot):
        """Bind an artifact-verified search_chunks.EmbeddingSet at trusted ingest."""
        catalog = snapshot.catalog
        manifest = loaded.manifest
        chunks = retrieval.records(catalog, range(catalog.rows_total))
        if manifest["built_from"]["corpus_digest"] != embed.corpus_digest(chunks.values()):
            raise PlanError("binding: embedding source digest differs")
        return cls(
            name,
            (manifest["model"], manifest["revision"], manifest["dim"]),
            tuple(row["chunk_id"] for row in loaded.rows),
            catalog.manifest["fingerprint"],
            snapshot.digest,
            loaded.codes.tobytes(),
        )


@dataclass(frozen=True)
class Authority:
    registry: sources.Registry
    org: str
    user: str
    purpose: str
    clock: Callable[[], int]


class Snapshot(Protocol):
    catalog: Any
    digest: str


@dataclass(frozen=True)
class Index:
    snapshot: Snapshot
    spaces: tuple[Space, ...]
    engine_generation: str
    authority: Authority | None = None

    @classmethod
    def protected(cls, catalog, spaces, authority):
        """A source catalog has its own manifest digest, distinct from the registry head."""
        if not isinstance(authority, Authority):
            raise PlanError("missing source authority")
        snapshot = SourceSnapshot(catalog)
        return cls(snapshot, spaces, snapshot.digest, authority)


@dataclass(frozen=True)
class SourceSnapshot:
    catalog: Any

    @property
    def digest(self):
        return sources._sha(sources._encode(self.catalog.manifest))


@dataclass(frozen=True)
class LookupRequest:
    generation: str
    q: tuple[tuple[str, Vector], ...]
    k: int
    terms: tuple[str, ...] = ()
    fusion: str | None = None
    breadth: int = 1
    theta: Theta = field(default_factory=Theta.cool)
    admission: sources.Admission | None = None
    want_text: bool = False

    @classmethod
    def cascade(cls, generation, q, k, **options):
        """The pinned Track 1 recipe. Explicit breadths still use the ordinary constructor."""
        return cls(generation, q, k, fusion="cascade", breadth=plan.CASCADE_FANOUT_B, **options)

    def __post_init__(self):
        if type(self.k) is not int or type(self.breadth) is not int or self.breadth < 1:
            raise PlanError("expected integer k and positive cascade breadth")
        if (
            type(self.terms) is not tuple
            or type(self.q) is not tuple
            or type(self.want_text) is not bool
            or any(type(t) is not str for t in self.terms)
            or any(
                type(item) is not tuple or len(item) != 2 or type(item[0]) is not str
                for item in self.q
            )
        ):
            raise PlanError("expected frozen terms, queries and boolean text flag")
        if (
            (len(self.q), self.fusion) not in ((1, None), (2, "sum"), (2, "cascade"))
            or (self.fusion != "cascade" and self.breadth != 1)
            or len({name for name, _ in self.q}) != len(self.q)
        ):
            raise PlanError("fanout: supply one space or two distinct spaces with sum or cascade")
        for item in self.q:
            if (
                not isinstance(item[1], Vector)
                or type(item[1].provider) is not tuple
                or len(item[1].provider) != 3
                or type(item[1].provider[2]) is not int
                or type(item[1].codes) is not tuple
            ):
                raise PlanError("expected immutable Q15 query")


@dataclass(frozen=True)
class Host:
    available: frozenset[str] = frozenset(("reference",))
    kernel_cached: bool = False
    model: plan.CostModel = plan.DEFAULT_MODEL

    @classmethod
    def loaded(cls):
        """Probe once at service startup. A successful load leaves the kernel cached."""
        try:
            native.load_kernels()
        except native.BackendUnavailable:
            return cls()
        return cls(frozenset(plan.BACKENDS), True)


@dataclass(frozen=True)
class Result:
    chosen: plan.Plan
    matches: tuple[tuple[int, int | float], ...]
    records: dict[int, dict]
    admission: sources.Admission | None
    scans: tuple[plan.Scan, ...]
    realized_cost: plan.CostVector


def _current(index, request, since=0):
    auth, receipt = index.authority, request.admission
    if auth is None:
        if receipt is not None or isinstance(index.snapshot, SourceSnapshot):
            raise PlanError("missing source authority")
        return None
    if not isinstance(receipt, sources.Admission) or any(
        type(row) is not int for row in receipt.rows
    ):
        raise PlanError("missing source admission")
    sources._number(receipt.at)
    now = sources._number(auth.clock(), max(since, receipt.at))
    fresh = auth.registry.admit(
        index.snapshot.catalog,
        request.terms,
        org=auth.org,
        user=auth.user,
        purpose=auth.purpose,
        at=now,
    )
    if replace(receipt, at=now) != fresh or auth.registry.current() != fresh.generation:
        raise PlanError("stale or mismatched source admission")
    return fresh


def _resolve(index, request):
    spaces = {space.name: space for space in index.spaces}
    if len(spaces) != len(index.spaces) or any(name not in spaces for name, _ in request.q):
        raise PlanError("space: missing or ambiguous embedding set")
    return tuple((spaces[name], v) for name, v in request.q)


def _shards(space, rows):
    """Visit the same contiguous ranges at pricing and execution."""
    n = len(space.ids)
    for start in range(0, n, space.shard_size):
        end = min(start + space.shard_size, n)
        if rows is None:
            yield start, end, range(start, end)
        else:
            yield start, end, rows[bisect_left(rows, start) : bisect_left(rows, end)]


def _limit(request, stage, admitted):
    if request.fusion == "sum":
        # A larger sum is a reference reduction only (no native top-k call).
        return min(admitted, plan.MAX_TOP_K)
    if request.fusion == "cascade" and stage == 0:
        # Report an excessive first pass once, under fanout.
        return min(admitted, request.breadth * request.k, plan.MAX_TOP_K)
    return min(admitted, request.k)


def _facts(index, request, pairs, selection, missing):
    cat = index.snapshot.catalog
    pins = [index.snapshot.digest, index.engine_generation, request.generation]
    scans = []
    codes_ok = True
    for stage, (space, vector) in enumerate(pairs):
        dim = space.provider[2]
        pins.append(space.generation)
        if vector.projection_generation is not None:
            pins.append(vector.projection_generation)
        codes_ok &= (
            len(vector.codes) == dim
            and 1 <= dim <= plan.MAX_DIMENSION
            and all(type(v) is int and -32767 <= v <= 32767 for v in vector.codes)
        )
        second = stage == 1 and request.fusion == "cascade"
        for start, end, local in _shards(space, selection.rows):
            # Before ranking A, each B shard can contain at most this many
            # winners. For one shard the bound is exact.
            count = min(len(local), request.breadth * request.k) if second else len(local)
            scans.append(
                plan.Scan(
                    end - start,
                    count,
                    dim,
                    _limit(request, stage, count),
                    second or selection.rows is not None,
                )
            )
    return plan.LookupFacts(
        tuple(cat.ids),
        cat.manifest["fingerprint"],
        tuple((s.ids, s.corpus) for s, _ in pairs),
        tuple((v.provider, s.provider) for s, v in pairs),
        tuple(pins),
        tuple(scans),
        request.k,
        codes_ok,
        request.fusion,
        request.breadth,
        missing,
        index.authority is not None,
        all(
            s.projection_digest == v.projection_digest
            and (s.projection_digest is None) == (v.projection_generation is None)
            for s, v in pairs
        ),
    )


def _price(backend, request, host, selection, size, scans):
    return plan.price(
        backend,
        selection,
        top_k=request.k,
        dim=scans[0].dim if scans else 0,
        rows_total=size,
        materialize="seek" if request.want_text else "none",
        kernel_cached=host.kernel_cached,
        files_touched=min(request.k, selection.admitted) if request.want_text else 0,
        scans=scans,
        model=host.model,
    ).couple(plan.theta_factor(request.theta))


def _plans(index, request, objective, host, current):
    if not isinstance(objective, Objective):
        raise PlanError("invalid lookup objective")
    catalog = index.snapshot.catalog
    pairs = _resolve(index, request)
    predicates = tuple(map(plan.parse_predicate, request.terms))
    missing = tuple(
        sorted(
            {
                p.column
                for p in predicates
                if p.column in ENGINE_COLUMNS and p.column not in catalog.table.by_name
            }
        )
    )
    if current is not None:
        selection = plan.Selection(current.rows, len(current.rows), True, predicates)
    elif missing:
        selection = plan.Selection((), 0, True, predicates)
    else:
        selection = plan.select(catalog, predicates)
    facts = _facts(index, request, pairs, selection, missing)
    materialize = "seek" if request.want_text else "none"
    plans = []
    for backend in plan.BACKENDS:
        refused = plan.legality(
            backend,
            selection,
            require_exact=objective is Objective.EXACTNESS,
            available_backends=host.available,
            rows_total=catalog.rows_total,
            materialize=materialize,
            want_text=request.want_text,
            lookup=facts,
        )
        cost = plan.CostVector.zero()
        if not refused:
            scans = tuple(s for s in facts.scans if s.admitted or backend == "q8")
            if backend == "q8":
                scans = tuple(replace(s, masked=False) for s in scans)
            cost = _price(backend, request, host, selection, catalog.rows_total, scans)
        plans.append(
            plan.Plan(
                backend,
                selection,
                request.k,
                materialize,
                host.kernel_cached,
                not refused,
                refused,
                cost,
            )
        )
    return plans


def candidates_for(index, request, objective=Objective.EXACTNESS, host=Host()):
    current = _current(index, request)
    plans = _plans(index, request, objective, host, current)
    if current is not None:
        _current(index, request, current.at)
    return plans


def choose(index, request, objective=Objective.EXACTNESS, host=Host()):
    return plan.choose(candidates_for(index, request, objective, host), objective)


def explain(index, request, objective=Objective.EXACTNESS, host=Host()):
    plans = candidates_for(index, request, objective, host)
    winner = plan.choose(plans, objective) if any(p.legal for p in plans) else None
    report = plan.explain(plans, winner, objective, selection=plans[0].selection)
    if request.fusion == "cascade" and len(index.spaces) > 1:
        report += "\n  cascade second pass uses an upper bound per shard"
    return "\n".join([report] + [f"{p.label()} {p.cost.as_dict()}" for p in plans])


def _distances(pair, rows):
    """Unsharded integer definition. Never derive row numbers from native shard offsets."""
    space, vector = pair
    dim = space.provider[2]
    codes = space.codes
    for row in range(len(space.ids)) if rows is None else rows:
        offset = row * dim
        yield row, sum((q - codes[offset + j]) ** 2 for j, q in enumerate(vector.codes))


def _reference(pairs, rows, k):
    # Sum each pair of distances before top-k, even for a full-repertoire sum.
    distances = _distances(pairs[0], rows)
    if len(pairs) == 2:
        distances = (
            (i, a + b) for (i, a), (_, b) in zip(distances, _distances(pairs[1], rows), strict=True)
        )
    return heapq.nsmallest(k, distances, key=lambda hit: (hit[1], hit[0]))


def _native_prefix(pair, start, end, local, take, masked):
    """Translate exactly once in each direction across the C boundary."""
    space, vector = pair
    dim = space.provider[2]
    mask = tuple(i - start for i in local) if masked else None
    result = native.q15_topk(
        array("h", vector.codes),
        array("h", space.codes[start * dim : end * dim]),
        rows=end - start,
        dim=dim,
        top_k=take,
        eligible=mask,
    )
    if len(result) != take:
        raise PlanError("short or oversized native shard result")
    previous = None
    seen = set()
    for index, distance in result:
        if type(index) is not int or not 0 <= index < end - start:
            raise PlanError("native result outside shard")
        row = start + index
        pos = bisect_left(local, row)
        if pos == len(local) or local[pos] != row or row in seen:
            raise PlanError("native result outside admitted shard or duplicated")
        if (
            type(distance) is not int
            or not 0 <= distance <= dim * 65534**2
            or previous is not None
            and (distance, row) <= previous
        ):
            raise PlanError("invalid native distance or order")
        previous = distance, row
        seen.add(row)
        yield row, distance


def _prefixes(pair, rows, k, backend, check, scans):
    space, query = pair
    dim = space.provider[2]
    for start, end, local in _shards(space, rows):
        if not local and backend != "q8":
            continue
        check()
        take = min(k, len(local))
        scans.append(
            plan.Scan(end - start, len(local), dim, take, rows is not None and backend != "q8")
        )
        if backend == "q8":
            tensor = native.quantize_q8([x / 32767 for x in space.codes[start * dim : end * dim]])
            scores = native.q8_rows_dot([x / 32767 for x in query.codes], tensor, rows=end - start)
            for row in local:
                yield row, scores[row - start]
        else:
            yield from _native_prefix(pair, start, end, local, take, rows is not None)


def _reference_scans(pair, rows, k, scans):
    # Account in the same logical storage slices, independently of how the
    # exhaustive reference computes its answer.
    space, _ = pair
    for start, end, local in _shards(space, rows):
        if local:
            scans.append(
                plan.Scan(
                    end - start, len(local), space.provider[2], min(k, len(local)), rows is not None
                )
            )


def _rank(pair, rows, k, backend, check, scans):
    if backend == "reference":
        _reference_scans(pair, rows, k, scans)
        check()
        return _reference((pair,), rows, k)
    # A global top-k row must be in its own shard's top k. Consume each
    # local prefix once, keeping only k global candidates across all shards.
    ranked = heapq.nsmallest(
        max(1, k),  # The public Q8 view still scans an empty selection.
        _prefixes(pair, rows, k, backend, check, scans),
        key=lambda p: (-p[1] if backend == "q8" else p[1], p[0]),
    )
    if backend == "both":
        check()
        if ranked != _reference((pair,), rows, k):
            raise PlanError("native merge differs from unsharded Q15")
    return ranked


def _sum(pairs, rows, k, chosen, check, scans):
    n = chosen.selection.admitted
    if chosen.backend == "reference":
        for pair in pairs:
            _reference_scans(pair, rows, min(n, plan.MAX_TOP_K), scans)
        check()
        return _reference(pairs, rows, k)
    # Legality caps this join at MAX_TOP_K eligible rows, even across shards.
    # Never zip ranked lists here. Their orders can be entirely different.
    a, b = (dict(_rank(pair, rows, n, chosen.backend, check, scans)) for pair in pairs)
    if len(a) != n or a.keys() != b.keys():
        raise PlanError("incomplete sum coverage")
    return sorted(((i, d + b[i]) for i, d in a.items()), key=lambda p: (p[1], p[0]))[:k]


def run(index, request, objective=Objective.EXACTNESS, host=Host()):
    """Replan internally. Never execute a saved explanation or accept a caller's mask."""
    current = _current(index, request)
    chosen = plan.choose(_plans(index, request, objective, host, current), objective)

    def check():
        nonlocal current
        if current is not None:
            current = _current(index, request, current.at)

    pairs = _resolve(index, request)
    rows = chosen.selection.rows
    scans = []
    k = min(request.k, chosen.selection.admitted)
    if not k and chosen.backend != "q8":
        ranked = []
    elif request.fusion == "sum":
        ranked = _sum(pairs, rows, k, chosen, check, scans)
    elif request.fusion == "cascade":
        first = _rank(pairs[0], rows, request.breadth * k, chosen.backend, check, scans)
        ranked = _rank(
            pairs[1], tuple(sorted(i for i, _ in first)), k, chosen.backend, check, scans
        )
    else:
        ranked = _rank(pairs[0], rows, k, chosen.backend, check, scans)
    keys = tuple(i for i, _ in ranked)
    if len(keys) != k or len(set(keys)) != k or (rows is not None and not set(keys).issubset(rows)):
        raise PlanError("invalid ranking coverage")
    records = {}
    if request.want_text and keys:
        check()
        catalog = index.snapshot.catalog
        if current is not None:
            records = index.authority.registry.fetch(catalog, current, keys, at=current.at)
        else:
            records = retrieval.records(catalog, keys)
    # The cascade estimate cannot know which shards A will select. Record the
    # actual per-call charges once the second mask exists.
    realized = _price(
        chosen.backend,
        request,
        host,
        chosen.selection,
        index.snapshot.catalog.rows_total,
        tuple(scans),
    )
    check()
    return Result(chosen, tuple(ranked), records, current, tuple(scans), realized)
