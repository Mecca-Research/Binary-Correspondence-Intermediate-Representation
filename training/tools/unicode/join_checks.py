"""AIS-4 independent nested-loop comparisons on persisted indexes and live grants."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256

from bcir.gem import equijoin
from bcir.kbcir import equijoin as ir
from bcir.kbcir.knowledge import Publication
from db import engine, joins, sources
from slm import record_profile as rp
from unicode import (
    epoch_checks,
    epoch_lookup,
    generation,
    join_lookup,
    offline_rag as rag,
    rag_checks,
)
from unicode.lookup_checks import refuse, require


def compare(a, b, left, right):
    """Two raw tables keyed by their original ordinal, after independent predicates."""
    expected = tuple(
        (i, j)
        for i, x in left.items()
        for j, y in right.items()
        if x[a.column] is not None and x[a.column] == y[b.column]
    )
    ka, kb = join_lookup.lower(a), join_lookup.lower(b)
    amount = len(expected)
    require(joins.cardinality(a, b) == ir.plan(ka, kb).count == amount, "join estimate")
    require(
        joins.execute(a, b, limit=amount) == equijoin.execute(ka, kb, limit=amount) == expected,
        "row bag or ordering",
    )
    if amount:
        refuse(joins.execute, a, b, limit=amount - 1)
        refuse(equijoin.execute, ka, kb, limit=amount - 1)
    return amount


@dataclass(frozen=True)
class Table:
    catalog: object
    digest: str


def _tables(directory):
    module = engine.catalog()
    schema = module.schema_module
    c = schema.Column
    catalogs = []
    records = []
    for label, field, numbers in (
        ("words", "subject", (2, -1, 2, None, 0, 1)),
        ("edges", "head", (None, 2, 2, 1, 0, 2, 8)),
    ):
        table = schema.Table(
            (
                c("schema", "string", "structural", domain=(label,)),
                c("id", "string", "key"),
                c("page", "string", "path"),
                c(field, "integer", "numeric", nullable=True),
                c("lemma", "string", "indexed", nullable=True),
                c("tag", "string", "indexed"),
                c("note", "string", "text"),
            )
        )
        rows = {
            i: dict(
                schema=label,
                id=f"r{i}",
                page=f"{i % 2}.txt",
                lemma=None if n is None else ("\0null" if n == 0 else ("ໜ" if n == 2 else "ຫນ")),
                tag="noun" if i % 2 else "verb",
                note="",
                **{field: n},
            )
            for i, n in enumerate(numbers)
        }
        records.append(rows)
        chunk = directory / label
        chunk.mkdir()
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()).encode()
        (chunk / "test.chunks.jsonl").write_bytes(data)
        root = directory / (label + "-catalog")
        module.write(module.build(chunk, table), root)
        catalogs.append(module.Catalog.load(root, chunk, table=table))
    # The two different tables belong to one publication, with different fingerprints.
    pin = sha256(json.dumps([c.manifest for c in catalogs], sort_keys=True).encode()).hexdigest()
    x, y = (Table(c, pin) for c in catalogs)
    left, right = records
    a, b = joins.Side(x, "subject"), joins.Side(y, "head")
    require(compare(a, b, left, right) == 8, "zero, duplicate and null measurements")
    compare(
        replace(a, terms=("tag=noun",)),
        replace(b, terms=("head>=1",)),
        {i: r for i, r in left.items() if i % 2},
        {i: r for i, r in right.items() if (r["head"] or 0) >= 1},
    )
    for name in ("lemma", "tag", "page", "id"):
        compare(joins.Side(x, name), joins.Side(y, name), left, right)
    for invalid in (joins.Side(y, "lemma"), replace(b, snapshot=replace(y, digest="55" * 32))):
        refuse(joins.execute, a, invalid)
        refuse(equijoin.execute, join_lookup.lower(a), join_lookup.lower(invalid))
    for name in ("note", "missing"):
        refuse(joins.Side, x, name)
    for bad in (-1, True, 0.5, joins.MAX_PAIRS + 1):
        refuse(joins.execute, a, b, limit=bad)


def _protected(directory):
    reg = sources.Registry(directory)
    captures = (
        rag.Capture(
            "file",
            "fixture",
            (
                "ເມືອງ\tກຸ່ມ\treversed\nກຸ່ມ\tແຂວງ\twrong\nກຸ່ມ\tເມືອງ\tລາວ\nໜ\tເມືອງ\tone\nໜ\tເມືອງ\ttwo\n"
            ).encode(),
        ),
    )
    pub = rag_checks.ingest(reg, captures, 1, rp.LAO.generation)
    now = [1]

    def service(user):
        reader = rag_checks.reader(reg, pub, lambda: now[0], user)
        binding = epoch_checks._binding(reader.index)
        return epoch_lookup.Execution(Publication(binding.epoch), binding), reader

    run, reader = service("sam")
    query = ("ກຸ່ມ", "ເມືອງ")
    queries = [query, ("ຫນ", "ເມືອງ"), ("ໜ", "ເມືອງ"), query]

    def first(pair, ids):
        return ids[0]

    def ask(chooser, actor=(run, reader)):
        return join_lookup.ground(*actor, queries, chooser, mode="lexical", k=5)

    ok, miss, conflict, repeat = ask(first)
    require(
        ok == repeat
        and ok.answer.value == "ລາວ"
        and len(ok.eligible) == 1
        and len(ok.ranked) == 5
        and not miss.eligible
        and miss.answer.status == "abstain"
        and conflict.answer.status == "conflict"
        and conflict.answer.citation is None,
        "joined support",
    )
    require(
        all(not r.eligible and r.answer.citation is None for r in ask(first, service("other"))),
        "denied join",
    )
    refuse(ask, lambda pair, ids: next(i for i in ok.ranked if i not in ids))
    refuse(ask, lambda pair, ids: True)
    refuse(join_lookup.ground, run, reader, [query] * 65, first)

    def expire(pair, ids):
        now[0] = 32
        return ids[0]

    refuse(ask, expire)
    now[0] = 2

    def revoke(pair, ids):
        reg.apply([dict(op="revoke", org="team", source="file", at=2)], base=reg.current())
        return ids[0]

    refuse(ask, revoke)
    refuse(ask, first)


def _ranked_masks():
    @dataclass(frozen=True)
    class Row:
        pair: tuple[str, str]

    pin = "ab" * 32
    # 16,448 edges, but either hot slot would expand to 1,052,672 pairs.
    width = 257
    ranked = tuple(tuple(reversed(range(i * width, (i + 1) * width))) for i in range(64))
    for hot in (0, 1):
        pairs = tuple(("hot", str(i)) if hot == 0 else (str(i), "hot") for i in range(64))
        facts = tuple(Row(pair) for pair in pairs for _ in range(width))
        require(len(facts) * len(pairs) > ir.MAX_PAIRS, "unrestricted join must exceed budget")
        require(join_lookup.masks(pin, pairs, facts, ranked) == ranked, "sparse ranked join")
    pair = ("s", "r")
    facts = tuple(Row(p) for p in (pair, ("s", "x"), pair, ("x", "r"), pair))
    rows = ((4, 1, 0, 3), (3, 2, 1), ())
    require(
        join_lookup.masks(pin, (pair,) * 3, facts, rows) == ((4, 0), (2,), ()),
        "rank and member isolation",
    )
    refuse(join_lookup.masks, pin, (pair,), facts, ((1, True),))


def check(directory):
    _ranked_masks()
    _tables(directory)
    _protected(directory / "live")
    snap = generation.publish(directory / "catalog", profile=rp.LAO.profile)
    db = snap.catalog
    rows = db.fetch(range(db.rows_total))
    lao = {i: r for i, r in rows.items() if r["script"] == "Laoo"}
    thai = {i: r for i, r in rows.items() if r["script"] == "Thai"}
    count = 0
    keys = (*db.indexed_columns(), *db.numeric_columns(), db.table.path, db.table.key)
    valid = invalid = 0
    for name in keys:
        left = joins.Side(snap, name, ("script=Laoo",))
        for other in keys:
            right = joins.Side(snap, other, ("script=Thai",))
            if left.field.type != right.field.type:
                refuse(joins.cardinality, left, right)
                invalid += 1
                continue
            count += compare(left, right, lao, thai)
            valid += 1
        # Include empty intersections, even on keys without nulls.
        compare(left, joins.Side(snap, name, ("script=Laoo", "script=Thai")), lao, {})
    full = joins.Side(snap, "script")
    require(joins.cardinality(full, full) > joins.MAX_PAIRS, "large count only")
    refuse(joins.execute, full, full)
    print(
        f"AIS-4: {len(keys)} catalog keys, {valid} joins, {invalid} type refusals, {count} pairs, two-table and live admission checks passed"
    )
