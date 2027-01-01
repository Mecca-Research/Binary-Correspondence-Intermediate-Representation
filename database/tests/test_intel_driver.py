"""Differential tests independent of warehouse data and physical CPU topology."""

import random
import shutil
import sys
import tempfile
import unittest
from array import array
from unittest.mock import patch

from database.tools.intel_driver import placement, reader, scan


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.host = placement.Host(
            "GenuineIntel/6/207/2", ("avx2",), (3, 7, 11), ("3,7", "3,7", "11"), "200000 100000"
        )
        self.current = {3, 7, 11}

    def change(self, _, cpus):
        self.current = set(cpus)

    def test_pairing_and_restore(self):
        seen = []

        def trial(i):
            seen.append(min(self.current - {3}))
            return (100 if 7 in self.current else 50), bytes([i])

        driver = placement.Scheduler()
        with (
            patch.object(placement, "probe", return_value=self.host) as probe,
            patch.object(
                placement.os, "sched_getaffinity", side_effect=lambda _: self.current, create=True
            ),
            patch.object(placement.os, "sched_setaffinity", side_effect=self.change, create=True),
        ):
            selection = driver.select("train", trial)
            self.assertEqual(seen, [7, 11, 11, 7, 7, 11, 11, 7])
            self.assertEqual(selection.pair, (3, 11))
            self.assertIs(driver.select("train", trial), selection)
            with self.assertRaisesRegex(RuntimeError, "during"):
                with selection.activate():
                    self.assertEqual(self.current, {3, 11})
                    raise RuntimeError("during")
            self.assertEqual(self.current, {3, 7, 11})
            with self.assertRaisesRegex(ValueError, "output"):
                driver.select("different", lambda i: (10, bytes(sorted(self.current))))
            self.assertEqual(self.current, {3, 7, 11})
            self.assertFalse(driver.select("different", lambda i: (10, b"x")).pair)
            probe.return_value = None
            with selection.activate() as cpus:
                self.assertFalse(cpus)
            self.assertFalse(driver.select("train", trial).pair)
            self.assertEqual(len(seen), 8)

    def test_timing_noise(self):
        self.assertFalse(placement.stable_gain([(105, 100)] * 2))
        self.assertFalse(placement.stable_gain([(101, 100)] * 4))
        self.assertFalse(placement.stable_gain([(210, 100), (300, 100), (45, 100), (41, 100)]))
        self.assertTrue(placement.stable_gain([(200, 100)] * 3 + [(1, 100)]))

    def test_already_separate(self):
        host = placement.Host("intel", (), (2, 3, 8), ("2", "3,8", "3,8"), "max 100000")
        self.assertEqual(host.candidates(), ())

    def test_table_boundaries(self):
        table = reader.EvidenceTable.compile(
            ["hash"], lambda xs: [[(i, 0.9)] for i, _ in enumerate(xs)]
        )
        self.assertEqual(table.predict(["hash"], reader.STATES), list(table.results))
        for row in (
            (2, 0, 0, 0, 0, 0, 1, 0, 1),
            (2, 0, 0, 0, 1, 1, 0, 0, 0),
            (1,),
            reader.STATES[0][:-1] + (False,),
        ):
            with self.assertRaises(ValueError):
                table.predict(["hash"], [row])
        with self.assertRaises(ValueError):
            table.predict(["updated"], reader.STATES)


def make(n, fill=0):
    return array("h", [fill] * (128 * n)).tobytes()


class InputTests(unittest.TestCase):
    def test_shape(self):
        for dense, ids, q in [
            (b"a", (0,), (0,) * 256),
            (make(2), (-1,), (0,) * 256),
            (make(2), (0,), (0,) * 255),
            (make(2), (0,), (32768,) * 256),
        ]:
            with self.assertRaises(ValueError):
                scan.Batch(dense, make(2), ids, (1,), (1,), [q], [1])
        with self.assertRaises(ValueError):
            scan.Batch(make(2), make(2), (0,), (1,), (1,), [(1,) * 256] * 9, [1] * 9)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "optional Linux compiler")
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tempfile.TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        cls.lib = scan.Library(scan.build(root.name))
        cls.portable = scan.Library(scan.build(root.name, scalar=True))

    def test_fallback_and_invalid(self):
        self.assertEqual(set(self.portable.entries), {"scalar"})
        for ids in [(1, 0), (0, 0), (0, 2)]:
            job = scan.Batch(make(2), make(2), ids, (1, 2), (1, 2), [(0,) * 256], [1])
            for name, size in (("scalar", 16), ("vnni", 16), ("scalar", 31)):
                with self.assertRaises(ValueError):
                    job.run(self.portable, name, size)

    def test_ties_and_full_conflict(self):
        for n in (0, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 65):
            rows = tuple(range(n))
            job = scan.Batch(
                make(n, 32767),
                make(n, 32767),
                rows,
                [1] * n,
                [1 if i < 3 else 2 for i in rows],
                [(-32767,) * 256, (-1,) * 256],
                [1, 3],
            )
            for name in self.lib.entries:
                for tile in scan.TILES:
                    a, b = job.run(self.lib, name, tile)
                    self.assertEqual(a.matches, tuple((i, 256 * 65534**2) for i in rows[:3]))
                    self.assertEqual(b.matches, tuple((i, 256 * 32768**2) for i in rows[:3]))
                    self.assertEqual(a.conflict, n > 3)
                    self.assertEqual(a.selected, 0 if n else None)
                    self.assertIsNone(b.selected)

    def test_sparse_oracle(self):
        rng = random.Random(719)

        def vector():
            return tuple(
                rng.choice([-32767, 32767, 0, 1, -1, rng.randrange(-32767, 32768)])
                for _ in range(256)
            )

        for n in (7, 37, 73):
            both = [vector() for _ in range(n)]
            ids = tuple(i for i in range(n) if i % 4 != 1)
            a, b = (
                array("h", (v for x in both for v in x[start : start + 128])).tobytes()
                for start in (0, 128)
            )
            q = [vector() for _ in range(7)] + [both[0]]
            expected = []
            for x in q:
                scores = sorted(
                    (sum((u - v) ** 2 for u, v in zip(x, both[i], strict=True)), i) for i in ids
                )
                hits = tuple((i, d) for d, i in scores[:3])
                chosen = next((i for i, _ in hits if i % 5 == 0), None)
                expected.append(
                    scan.Ranking(hits, chosen, len({i % 2 for i in ids if i % 5 == 0}) > 1)
                )
            job = scan.Batch(
                a, b, ids, [1 + i % 5 for i in ids], [1 + i % 2 for i in ids], q, [1] * 8
            )
            for name in self.lib.entries:
                for size in scan.TILES:
                    self.assertEqual(job.run(self.lib, name, size), tuple(expected))

    def test_calibration_requires_oracle_and_rejects_wrong_scores(self):
        item = scan.Batch(make(1), make(1), [0], [1], [2], [(0,) * 256], [1])
        expected = (scan.Ranking(((0, 0),), 0, False),)
        selection, times = scan.calibrate(self.lib, [(item, expected)], repeats=1)
        self.assertIn(selection, times)
        self.assertEqual(len(times), 2 * len(self.lib.entries))
        with self.assertRaisesRegex(ValueError, "parity"):
            scan.calibrate(self.lib, [(item, (scan.Ranking(((0, 1),), 0, False),))])
        with self.assertRaises(ValueError):
            scan.calibrate(self.lib, [])
