"""Independent exhaustive SLM-3 ranking checks against the real C top-k kernel."""

from __future__ import annotations

import itertools
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from unicode import lookup as l
from unicode.lookup_checks import refuse, require
from unicode.lookup_examples import protected

NATIVE = l.Host(frozenset({"native"}), True)
BOTH = l.Host(frozenset({"both"}), True)
REFERENCE = l.Host()


def fixture(vectors, queries, shards):
    n = len(vectors[0])
    ids = tuple(map(str, range(n)))
    catalog = SimpleNamespace(
        ids=ids,
        rows_total=n,
        manifest={"fingerprint": "3" * 64},
        indexed_columns=lambda: (),
        table=SimpleNamespace(by_name={}),
    )
    snap = SimpleNamespace(catalog=catalog, digest="9" * 64)
    spaces, query = [], []
    for name, rows, q, shard in zip(("A", "B"), vectors, queries, shards, strict=True):
        stamp = (name, "fixture", len(q))
        raw = array("h", itertools.chain.from_iterable(rows)).tobytes()
        spaces.append(
            l.Space(name, stamp, ids, catalog.manifest["fingerprint"], snap.digest, raw, shard)
        )
        query.append((name, l.Vector(stamp, q)))
    index = l.Index(snap, tuple(spaces), snap.digest)
    return index, l.LookupRequest.cascade(snap.digest, tuple(query), 1)


def oracle(vectors, request, eligible):
    """No planner, packed buffer, heap, shard or production ranking helper."""

    def distance(stage, i):
        name, q = request.q[stage]
        values = vectors[0 if name == "A" else 1][i]
        return sum((x - y) * (x - y) for x, y in zip(values, q.codes, strict=True))

    scores = [(distance(0, i), i) for i in eligible]
    if request.fusion == "cascade":
        first = sorted(scores)[: request.breadth * request.k]
        scores = [(distance(1, i), i) for _, i in first]
    elif request.fusion == "sum":
        scores = [(d + distance(1, i), i) for d, i in scores]
    return tuple((i, d) for d, i in sorted(scores)[: request.k])


def compare(index, request, vectors, rows=None):
    cat = index.snapshot.catalog
    if rows is None:
        eligible = range(cat.rows_total)
    else:
        eligible = tuple(rows)
        cat.count_in_range = lambda *_: len(eligible)
        cat.seek_range = lambda *_: (eligible, None)
        request = replace(request, terms=("included>=1",))
    expected = oracle(vectors, request, eligible)
    reference_only = request.fusion == "sum" and len(eligible) > 1024
    for host in (REFERENCE, NATIVE, BOTH):
        if reference_only and host != REFERENCE:
            candidates = l.candidates_for(index, request, host=host)
            candidate = next(p for p in candidates if p.backend in host.available)
            require(
                len(candidate.refusals) == 1 and candidate.refusals[0].startswith("fanout:"),
                "native sum must refuse the entire request before scoring",
            )
            with patch.object(l.native, "q15_topk", side_effect=AssertionError("over-limit sum")):
                refuse(l.run, index, request, host=host)
            continue
        result = l.run(index, request, host=host)
        require(
            result.chosen.backend in host.available and result.matches == expected,
            f"parity {cat.rows_total} {request.fusion} {request.k} {host.available}",
        )
        require(all(type(d) is int for _, d in result.matches), "noninteger Q15 output")
        require(
            all(0 < s.rows <= 65536 and 0 < s.k <= min(1024, s.admitted) for s in result.scans),
            "invalid local call",
        )
        require(
            sum(s.admitted for s in result.scans)
            == len(eligible)
            + (
                min(request.breadth * request.k, len(eligible))
                if request.fusion == "cascade"
                else len(eligible)
                if request.fusion == "sum"
                else 0
            ),
            "wrong number of scored rows",
        )
        if not eligible:
            require(not result.scans, "empty mask became a call")
    return expected


def small():
    # Sum's best row can be outside either top-1. Equal distances cross
    # a shard boundary and B has a different dimension and partition.
    a = [(0,), (5,), (10,), (5,), (-7,), (20,)]
    b = [(10, 0), (5, 0), (0, 0), (5, 0), (0, 8), (1, 0)]
    vectors = (a, b)
    idx, cascade = fixture(vectors, ((0,), (0, 0)), (3, 2))
    require(cascade.breadth == 8, "unregistered Track 1 breadth")
    single = replace(cascade, q=cascade.q[:1], fusion=None, breadth=1)
    summed = replace(cascade, fusion="sum", breadth=1)
    variants = (
        single,
        summed,
        cascade,
        replace(cascade, breadth=1),
        replace(cascade, breadth=2),
        replace(cascade, q=cascade.q[::-1], breadth=2),
    )
    count = 0
    for bits in range(1 << 6):
        rows = [i for i in range(6) if bits & (1 << i)]
        for k, req in itertools.product(range(1, 8), variants):
            compare(idx, replace(req, k=k), vectors, rows)
            count += 1
    require(compare(idx, summed, vectors) == ((1, 50),), "sum truncated before join")
    require(compare(idx, cascade, vectors) == ((2, 0),), "cascade ranked A twice")
    # Maximum legal dimension and symmetric endpoints force wide integer accumulation.
    x, y = (32767,) * 4096, (-32767,) * 4096
    vectors = ([x, y], [x, y])
    idx, req = fixture(vectors, (y, y), (1, 1))
    hits = compare(idx, replace(req, k=2, fusion="sum", breadth=1), vectors)
    require(hits == ((1, 0), (0, 2 * 4096 * 65534**2)), "integer overflow")
    return count


def boundaries():
    count = 0
    for n in (65535, 65536, 65537, 131073):
        a = [((17 * i) % 53 + 1,) for i in range(n)]
        b = [((7 * i) % 47 + 1, (3 * i) % 29) for i in range(n)]
        # Global zero is an ineligible perfect match in the masked tests.
        # At 65,537 and 131,073 the tie spans a native shard boundary.
        a[0] = a[-2] = a[-1] = (0,)
        b[0] = b[-2] = b[-1] = (0, 0)
        vectors = (a, b)
        idx, req = fixture(vectors, ((0,), (0, 0)), (65536, 65536))
        single = replace(req, q=req.q[:1], fusion=None, breadth=1)
        summed = replace(req, fusion="sum", breadth=1)
        for k in (1, 17, 1024):
            compare(idx, replace(single, k=k), vectors)
            count += 1
        for k in (1, 128):
            compare(idx, replace(req, k=k), vectors)
            count += 1
        for variant in (single, req, summed):
            tied = compare(idx, replace(variant, k=5), vectors, [n - 2, n - 1])
            require(tied == ((n - 2, 0), (n - 1, 0)), "global tie or mask lost")
            compare(idx, variant, vectors, ())
            count += 2
        for rows in (range(n - 1024, n), range(n - 1025, n), None):
            compare(idx, replace(summed, k=1024), vectors, rows)
            count += 1
        # Different shard grids with an empty middle and global fanout across the tail.
        idx = replace(
            idx,
            spaces=(
                replace(idx.spaces[0], shard_size=16384),
                replace(idx.spaces[1], shard_size=32767),
            ),
        )
        for variant in (single, req, summed):
            compare(idx, replace(variant, k=3), vectors, [7, 100, 32768, 32769, n - 2, n - 1])
            count += 1
        refuse(l.run, idx, replace(req, k=129), host=NATIVE)
    return count


def native_contract():
    # Observe submitted masks even when every denied result would have lost.
    vectors = ([(0,), (1,), (3,), (4,), (9,), (6,)], [(6,), (4,), (2,), (1,), (5,), (0,)])
    idx, q = fixture(vectors, ((0,), (0,)), (3, 2))
    q = replace(q, breadth=2, terms=("included>=1",))
    cat = idx.snapshot.catalog
    cat.count_in_range = lambda *_: 4
    cat.seek_range = lambda *_: ((1, 2, 3, 5), None)
    calls = []
    kernel = l.native.q15_topk

    def observe(*args, **kwargs):
        calls.append((kwargs["rows"], kwargs["eligible"], kwargs["top_k"]))
        return kernel(*args, **kwargs)

    with patch.object(l.native, "q15_topk", side_effect=observe):
        result = l.run(idx, q, host=NATIVE)
    require(
        calls == [(3, (1, 2), 2), (3, (0, 2), 2), (2, (1,), 1), (2, (0,), 1)],
        "mask, local k or base",
    )
    require(result.matches == ((2, 4),), "incorrect second pass")
    require(
        result.realized_cost.as_dict()["memory"] == 2 * (4 + 2) + 3 + 3 + 2 + 2, "actual mask cost"
    )

    # A plausible, sorted but incorrect distance must not survive the differential.
    def corrupt(*args, **kwargs):
        return [(i, d + 1) for i, d in kernel(*args, **kwargs)]

    with patch.object(l.native, "q15_topk", side_effect=corrupt):
        refuse(l.run, idx, q, host=BOTH)
    for bad in (
        [(1, 1), (1, 1)],
        [(1, 2), (2, 1)],
        [(2, 1), (1, 1)],
        [(1, -1), (2, 1)],
        [(1, 1)],
        [(None, 0), (1, 1)],
        [(-1, 0), (1, 1)],
        [(1, 1), (3, 1)],
        [(1, 1), (2, 65534**2 + 1)],
    ):
        with patch.object(l.native, "q15_topk", return_value=bad):
            refuse(l.run, idx, q, host=NATIVE)


def access(root):
    """First demonstrate genuine access. Then revoke between passes of each fusion."""
    import source_checks as src

    for fusion in ("cascade", "sum"):
        idx, req, head = protected(root / fusion)
        reg = idx.authority.registry
        a = idx.spaces[0]
        b = replace(a, name="B", packed=array("h", [5, 0]).tobytes())
        idx = replace(idx, spaces=(a, b))
        req = replace(req, q=(*req.q, ("B", req.q[0][1])), fusion=fusion, want_text=True)
        before = l.run(idx, req, host=BOTH)
        require(
            before.matches == ((0, 25 if fusion == "cascade" else 106),)
            and set(before.records) == {0},
            "no readable row before revocation",
        )
        kernel = l.native.q15_topk

        def revoke(*args, kernel=kernel, reg=reg, head=head, **kwargs):
            require(kwargs["eligible"] == (0,), "denied row scored")
            result = kernel(*args, **kwargs)
            reg.apply([dict(src.SAVE, op="revoke", at=10)], base=head)
            return result

        with patch.object(l.native, "q15_topk", side_effect=revoke) as calls:
            refuse(l.run, idx, req, host=NATIVE)
            require(calls.call_count == 1, "second pass ran after revocation")
        new = reg.admit(idx.snapshot.catalog, **src.READER)
        require(new.generation != head and new.rows == (), "new grant survived revocation")
        with patch.object(l.native, "q15_topk", side_effect=AssertionError("revoked scan")):
            denied = l.run(idx, replace(req, admission=new), host=NATIVE)
            require(denied.matches == () and not denied.records, "post-revocation leak")


def fusion(directory):
    require(l.Host.loaded().available.issuperset({"native", "both"}), "native Q15 required")
    native_contract()
    cases = small()
    edges = boundaries()
    access(directory)
    print(
        f"SLM-3 fusion passed {cases} exhaustive mask/k/ordering cases and {edges} boundary cases plus live revocation"
    )
