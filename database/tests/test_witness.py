"""Observable contracts, compared with independent occurrence enumeration."""

import itertools
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

from bcir.kbcir.equijoin import MAX_PAIRS, Key
from database.tools.db.witness import Support, candidates, choose, connective, project
from database.tools.slm.evidence_batch import Query, _verify


def key(rows, generation="0"):
    groups = {}
    for i, k in enumerate(rows):
        groups.setdefault(k, []).append(i)
    runs = tuple((k, tuple(v)) for k, v in groups.items())
    return Key(generation * 64, len(rows), "integer", "postings", runs)


class WitnessTests(unittest.TestCase):
    def test_truth_recovery_and_bag_exceptions(self):
        for a, b in itertools.product(range(5), repeat=2):
            self.assertEqual(connective("and", a, b), a * b)
            self.assertEqual(connective("not", a), int(not a))
            self.assertEqual(connective("or", a, b), int(bool(a or b)))
            self.assertEqual(connective("implies", a, b), int(not a or bool(b)))
        self.assertEqual(connective("not", connective("not", 6)), 1)
        for bad in (-1, 1.0, True, None):
            with self.assertRaises(ValueError):
                connective("and", 0, bad)

    def test_bounded_bags(self):
        bags = [rows for n in range(5) for rows in itertools.product(range(2), repeat=n)]
        for a, b in itertools.product(bags, repeat=2):
            count = sum(x == y for x in a for y in b)
            left, right = key(a), key(b)
            self.assertEqual(project(left, right, "count"), count)
            for plan in ("loop", "semi", "factor", "auto"):
                self.assertEqual(project(left, right, "exists", plan=plan), int(count > 0))

    def test_limits_and_costs(self):
        left = key([1] * 1025)
        n = project(left, left, "count")
        self.assertGreater(n, MAX_PAIRS)
        self.assertEqual(n, 1025**2)
        self.assertEqual(project(left, left, "exists"), 1)
        with self.assertRaises(ValueError):
            project(left, key([1], "1"), "exists")
        with self.assertRaises(ValueError):
            project(left, left, "count", plan="semi")
        with self.assertRaises(ValueError):
            project(left, left, "rank")
        plans = candidates(key(range(10)), key(range(20)), "exists")
        self.assertEqual(choose(plans), "semi")
        self.assertEqual(choose(plans, memory_weight=50), "loop")

    def test_anti_join_visits_beyond_rank_limit(self):
        for n in (1, 3, 257):
            rows = [(1, "A")] * n + [(2, "B")]
            self.assertTrue(Support(rows).unique(1, "A"))
            bad = Support([*rows, (1, "X"), (1, "A")])
            self.assertFalse(bad.unique(1, "A"))
            self.assertFalse(bad.unique(1, "X"))
            self.assertFalse(bad.unique(3, "Y"))
            self.assertTrue(bad.unique(2, "B"))


class VerificationTests(unittest.TestCase):
    def test_recheck_is_shared_only_within_exact_pair(self):
        raw = "É\thome\tÉ at X\n".encode()
        pin = SimpleNamespace(
            sha256=sha256(raw).hexdigest(), begin=raw.index("É at".encode()), end=len(raw) - 1
        )
        obs = SimpleNamespace(status="supported", value="É at X", citation=pin)
        qs = [
            Query("É", "home", "X"),
            Query("E\u0301", "home", "Y"),
            Query("É", "home", "X", True),
            Query("é", "home", "X"),
            None,
        ]
        parse = lambda text, *fields: ("É", "home", "X")
        reader = Mock()
        answers = {q.pair: obs for q in qs if q}
        proofs = dict.fromkeys(answers, reader)
        for mode in ("scalar", "grouped", "replay", "indexed"):
            reader.reset_mock()
            reader.ask.return_value = obs
            result = list(_verify(qs, answers, proofs, raw, parse, mode))
            self.assertEqual(result, [1, 0, 0, 2, 2])
            self.assertEqual(reader.ask.call_count, 3 if mode == "scalar" else 1)
            reader.ask.return_value = SimpleNamespace(status="conflict")
            for data in (raw, raw + b"!"):
                self.assertEqual(list(_verify(qs, answers, proofs, data, parse, mode)), [2] * 5)
        with self.assertRaises(ValueError):
            Query("X", "home", "Y", 1)
