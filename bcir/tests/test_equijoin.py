"""AIS-4. Row pairs, exact costs before materialization and closed failure."""

from dataclasses import replace
from itertools import product

from bcir.gem import equijoin
from bcir.kbcir.equijoin import Key, plan
from bcir.tests.test_knowledge_epoch import reject

PIN = "d2" * 32


def _column(values, layout):
    runs = tuple(
        (v, tuple(i for i, x in enumerate(values) if x == v))
        for v in sorted(set(values) - {None}, reverse=layout == "postings")
    )
    return Key(PIN, len(values), "integer", layout, runs)


def test_equijoin_duplicate_bags_nulls_and_order():
    samples = [(), (None,), (2, -1, 2, None, -1)] + list(product([None, -1, 2], repeat=3))
    for a, b in product(samples, repeat=2):
        expected = tuple(
            (i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x is not None and x == y
        )
        for left, right in product(("order", "postings"), repeat=2):
            x, y = _column(a, left), _column(b, right)
            p = plan(x, y)
            assert p.count == len(expected)
            assert p.method == ("merge" if left == right == "order" else "postings")
            assert equijoin.execute(x, y, limit=p.count) == expected
            ranked = tuple(tuple(range(len(b) - 1, -1, -1 - i % 2)) for i in range(len(a)))
            assert equijoin.restrict(x, y, ranked) == tuple(
                tuple(j for j in rows if (i, j) in expected) for i, rows in enumerate(ranked)
            )


def test_equijoin_preflight_and_lexical_equality():
    many = Key(PIN, 100_000, "string", "postings", (("ລາວ", tuple(range(100_000))),))
    assert plan(many, many).count == 10_000_000_000
    reject(lambda: equijoin.execute(many, many))
    reject(lambda: equijoin.restrict(many, many, ((0,) * 11,) * many.rows))
    one = Key(PIN, 2, "string", "postings", (("ໜ", (0,)), ("ຫນ", (1,))))
    assert equijoin.execute(one, one, limit=2) == ((0, 0), (1, 1))
    for value in (0, 1, -1, True, 2.0, 10**10):
        reject(lambda value=value: equijoin.execute(one, one, limit=value))


def test_equijoin_rejects_mixed_or_invalid_indexes():
    key = _column((0, 0, 1), "order")
    reject(lambda: plan(key, replace(key, generation="ef" * 32)))
    reject(lambda: equijoin.restrict(key, replace(key, generation="ef" * 32), ((), (), ())))
    reject(lambda: equijoin.restrict(key, key, ((), ())))
    for row in (-1, 3, True, 1.0):
        reject(lambda row=row: equijoin.restrict(key, key, ((1, row), (), ())))
    reject(lambda: plan(key, Key(PIN, 0, "string", "postings", ())))
    for invalid in (
        dict(generation=""),
        dict(generation="G" * 64),
        dict(rows=True),
        dict(rows=-1),
        dict(kind="float"),
        dict(layout="hash"),
        dict(runs=tuple(reversed(key.runs))),
        dict(runs=((2, (0,)), (2, (1,)))),
        dict(runs=((2, (1,)), (3, (1,)))),
        dict(runs=((1, (1, 0)),)),
        dict(runs=((1, (-1,)),)),
        dict(runs=((1, (3,)),)),
        dict(runs=((1, (False,)),)),
        dict(runs=((True, (1,)),)),
        dict(runs=((1, ()),)),
        dict(runs=((1, [1]),)),
        dict(runs=((None, (1,)),)),
        dict(runs=[(1, (1,))]),
    ):
        reject(lambda invalid=invalid: plan(key, replace(key, **invalid)))
