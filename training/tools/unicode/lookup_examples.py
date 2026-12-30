"""Deterministic SLM-2 decisions for the database plan baseline (no kernel build)."""

from __future__ import annotations

import tempfile
from array import array
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from db import sources
from unicode import lookup as l

ALL = frozenset(l.plan.BACKENDS)


def example(n=8, dim=512, shard=65536, fusion=None):
    ids = tuple(str(i) for i in range(n))
    cat = SimpleNamespace(
        ids=ids, rows_total=n, manifest={"fingerprint": "c" * 64}, table=SimpleNamespace(by_name={})
    )
    snap = SimpleNamespace(catalog=cat, digest="a" * 64)
    spaces = []
    queries = []
    for name in ("A", "B") if fusion else ("A",):
        stamp = (name, "v1", dim)
        codes = array("h", [0]) * (n * dim)
        for i in range(n):
            codes[i * dim] = i % 100 if name == "A" else (n - 1 - i) % 100
        spaces.append(
            l.Space(
                name, stamp, ids, cat.manifest["fingerprint"], snap.digest, codes.tobytes(), shard
            )
        )
        queries.append((name, l.Vector(stamp, (0,) * dim)))
    return l.Index(snap, tuple(spaces), snap.digest), l.LookupRequest(
        snap.digest, tuple(queries), 1, fusion=fusion, breadth=3 if fusion == "cascade" else 1
    )


def protected(root):
    import source_checks as src

    reg = sources.Registry(root)
    cat = src.fixture()
    cat.manifest["fingerprint"] = "f" * 64
    head, _ = src.publish(reg, cat, ["A"])
    auth = l.Authority(reg, "team", "sam", "retrieve", lambda: 10)
    pin = l.SourceSnapshot(cat).digest
    stamp = ("test", "1", 1)
    # The excluded row is an exact hit. Post-filtering top-1 would lose the allowed row.
    space = l.Space(
        "A", stamp, tuple(cat.ids), cat.manifest["fingerprint"], pin, array("h", [9, 0]).tobytes()
    )
    index = l.Index.protected(cat, (space,), auth)
    request = l.LookupRequest(
        pin, (("A", l.Vector(stamp, (0,))),), 1, admission=reg.admit(cat, **src.READER)
    )
    return index, request, head


def fixtures(root):
    """Live requests shared by the baseline writer and independent execution gate."""
    index, req, _ = protected(Path(root))
    empty = replace(index, authority=replace(index.authority, user="outside"))
    denied = replace(req, admission=replace(req.admission, user="outside", rows=()))
    fused = replace(index, spaces=(*index.spaces, replace(index.spaces[0], name="B")))
    pair = (*req.q, ("B", req.q[0][1]))
    many, both = example(17, 65, 4, "cascade")
    return {
        "sharded-cascade": (many, l.LookupRequest.cascade(both.generation, both.q, 2)),
        "sum-limit": example(1024, 2, 511, "sum"),
        "sum-over-limit": example(1025, 2, 511, "sum"),
        "protected-cascade": (
            fused,
            l.LookupRequest.cascade(req.generation, pair, 1, admission=req.admission),
        ),
        "protected-sum": (fused, replace(req, q=pair, fusion="sum")),
        "cold-kernel": example(),
        "q8-crossover": example(32, 3000),
        "shards": example(11, 127, 4),
        "cascade": example(9, 65, fusion="cascade"),
        "sum": example(9, 65, 5, "sum"),
        "protected": (index, req),
        "empty": (empty, denied),
    }


def decisions(availability, model=l.plan.DEFAULT_MODEL):
    """Both temperatures, every objective and every database host profile."""
    result = {}
    with tempfile.TemporaryDirectory() as root:
        cases = fixtures(root)
        for name, (idx, query) in cases.items():
            result[name] = {}
            for label, backends in availability:
                host = l.Host(frozenset(backends), name != "cold-kernel", model)
                result[name][label] = {}
                for objective in l.Objective:
                    picked = []
                    for temp in (l.Theta.cool(), l.Theta.hot()):
                        winner = l.choose(idx, replace(query, theta=temp), objective, host)
                        picked.append(winner.backend)
                    result[name][label][objective.name] = "/".join(picked)
    return result
