"""Exact arithmetic, bounded buffers and conservative local dispatch."""

from array import array
import ctypes as ct
from dataclasses import replace
import random
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from database.tools.intel_driver import placement
from database.tools.intel_driver.phase2 import tuning as t
from database.tools.intel_driver.phase2 import history


class Dispatch(unittest.TestCase):
    def setUp(self):
        host = placement.Host(
            "GenuineIntel/6/63/2", ("avx2", "fma"), (0, 1), ("0", "1"), "max 100000"
        )
        self.scope = t.Scope(host, "gcc", ("x",), "qkv", (2048, 256, 128), 2, 32768, 262144)

    def test_history(self):
        sources = {item.pr for item in history.STUDIES}
        self.assertTrue(
            {845, 849, 860, 863, 872, 877, 883, 886, 848, 857, 861, 868, 880} <= sources
        )
        self.assertEqual(len(sources), len(history.STUDIES))
        for item in history.STUDIES:
            self.assertRegex(item.merge, r"^[0-9a-f]{40}$")
            self.assertGreater(len(item.sources), 1)
        self.assertIn(877, [item.pr for item in history.references("streampack")])

    def test_live_scope(self):
        with (
            patch.object(placement, "probe", return_value=self.scope.host),
            patch.object(t, "_geometry", return_value=(32768, 262144, 16777216)),
            patch.object(t.subprocess, "check_output", return_value="gcc\n"),
        ):
            current = t.Scope.current("qkv", self.scope.shape, [__file__], 2)
            self.assertEqual(current, replace(self.scope, binaries=current.binaries))
            self.assertEqual(len(current.binaries[0]), 64)
        with (
            patch.object(placement, "probe", return_value=self.scope.host),
            patch.object(t, "_geometry", side_effect=[(1, 2, 3), (1, 2, 4)]),
        ):
            self.assertIsNone(t.Scope.current("qkv", self.scope.shape, [__file__], 2))

    def test_shape(self):
        self.assertEqual(self.scope.family, "Haswell-EP")
        self.assertEqual(self.scope.candidates((0, 1, 2, 3)), (0, 1))
        for other in (
            replace(self.scope, shape=(1, 256, 256)),
            replace(self.scope, l1=4096),
            replace(self.scope, l2=8192),
        ):
            self.assertEqual(other.candidates((0, 1)), (0,))
        with patch.object(placement, "probe", return_value=None):
            self.assertIsNone(t.Scope.current("qkv", (), []))

    def test_measured_choice_and_invalidation(self):
        tick = [0]

        def make(cost):
            def run():
                tick[0] += cost

            return run, lambda: b"exact"

        with patch.object(t, "perf_counter_ns", lambda: tick[0]):
            calls = {0: make(100), 1: make(95)}
            choice, _ = t.race(self.scope, calls, b"exact", 0)
            self.assertEqual(choice.resolve(self.scope), 1)
            for key, value in (
                ("compiler", "clang"),
                ("shape", (4, 2, 1)),
                ("binaries", ("y",)),
                ("operation", "ffn"),
                ("workers", 1),
                ("l1", 65536),
            ):
                self.assertEqual(choice.resolve(replace(self.scope, **{key: value})), 0)
            self.assertEqual(choice.resolve(None), 0)
            calls[1] = make(98)
            self.assertEqual(t.race(self.scope, calls, b"exact", 0)[0].winner, 0)
            with self.assertRaises(ValueError):
                t.race(self.scope, calls, b"bad", 0)
            seq = iter((b"exact", b"drift"))
            with self.assertRaises(ValueError):
                t.race(self.scope, {0: (lambda: None, lambda: next(seq))}, b"exact", 0)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "optional Linux compiler")
class Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.host = t.Projection(t.build(d.name, "projection"))
        cls.scalar = t.Projection(t.build(d.name, "projection", scalar=True))

    def test_exact_tails_and_strips(self):
        rng = random.Random(719)
        self.assertEqual(self.scalar.tiers, (0,))
        for m, k, n in (
            (1, 1, 1),
            (7, 19, 16),
            (13, 63, 33),
            (15, 17, 48),
            (17, 448, 65),
            (25, 256, 688),
        ):
            x = array("f", (rng.uniform(-1, 1) for _ in range(m * k)))
            packed = array("f", (rng.uniform(-1, 1) for _ in range(((n + 15) // 16) * k * 16)))
            oracle = array("f", [0]) * (m * n)
            self.scalar.bind(0, (m, k, n), x, packed, oracle)()
            for tier in self.host.tiers:
                output = array("f", [float("nan")]) * (m * n + 2)
                self.host.bind(tier, (m, k, n), x, packed, memoryview(output)[1:-1])()
                self.assertEqual(oracle.tobytes(), output[1:-1].tobytes())
                self.assertNotEqual(output[0], output[0])
                self.assertNotEqual(output[-1], output[-1])

    def test_known_product_and_refusals(self):
        x = array("f", [1, 2, 3, 4])
        p = array("f", [1, 2] + [0] * 14 + [3, 4] + [0] * 14)
        out = array("f", [0]) * 4
        self.host.bind(0, (2, 2, 2), x, p, out)()
        self.assertEqual(list(out), [7, 10, 15, 22])
        for bad in (x, array("d", [1]) * 4, out[1:]):
            with self.assertRaises(ValueError):
                self.host.bind(0, (2, 2, 2), x, p, bad)
        for shape in ((0, 1, 1), (1, 449, 1), (-1, 2, 2), (2.0, 2, 2)):
            with self.assertRaises(ValueError):
                self.host.bind(0, shape, x, p, out)
        cell = ct.c_float(17)
        a = ct.byref(cell)
        for tier, m, k, n, nx, nw, no in (
            (4, 1, 1, 1, 1, 16, 1),
            (0, 1, 1, 1, 1, 15, 1),
            (0, 1, 1, 1, 0, 16, 1),
            (0, 1, 1, 1, 1, 16, 0),
            (0, 1, 1, -1, 1, 16, 1),
            (0, -1, 2, 1, 1, 16, 1),
        ):
            self.assertEqual(self.host.project(tier, m, k, n, a, nx, a, nw, a, no), -1)
            self.assertEqual(cell.value, 17)
