"""Intel Phase 4 tests for G26 arena objectives and guarded HAM prices."""

import ctypes
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from bcir.hosted.models.native_pack import Placement
from database.tools.intel_driver.phase4.stream import Cost, plan


def workload(*rows):
    return SimpleNamespace(
        placements=tuple(
            Placement(i, "scratch", 0, size, start, end)
            for i, (size, start, end) in enumerate(rows, start=1)
        )
        + (Placement(len(rows) + 1, "weights", 0, 80, 0, 99),)
    )


class ArenaTests(unittest.TestCase):
    def test_objective_does_not_claim_byte_optimality(self):
        tp = workload((68, 5, 8), (68, 0, 8), (64, 0, 2), (64, 1, 4))
        with patch("bcir.kbcir.static_memory.exact_layout", side_effect=AssertionError):
            lines = plan(tp)
        self.assertEqual((lines.bound, lines.charged, lines.gap), (196, 256, 0))
        self.assertEqual((lines.expansions, lines.transient), (0, (64, 0)))
        start = plan(tp, objective="byte", budget=0)
        self.assertEqual((start.extent, start.gap), (256, 60))
        best = plan(tp, objective="byte")
        self.assertEqual(best.extent, 196)
        self.assertEqual(best.transient, (49, 0))

    def test_limit_and_remaining_gap(self):
        tp = workload((68, 6, 7), (8, 0, 5), (128, 2, 2), (64, 5, 7))
        self.assertEqual(plan(tp, budget=0).gap, 64)
        self.assertEqual(plan(tp, budget=2).expansions, 2)
        self.assertEqual(plan(tp, per_line=3).expansions, 3)
        self.assertEqual(plan(tp).gap, 0)
        hidden = workload((68, 6, 7), (8, 0, 5), (128, 2, 2), (64, 5, 7), (512, 8, 10))
        self.assertEqual(plan(hidden).expansions, 0)
        for args in (dict(objective="kilobyte"), dict(budget=True), dict(per_line=0)):
            with self.assertRaises(ValueError):
                plan(tp, **args)

    def test_lifetime_check_and_rebinding(self):
        tp = workload((4, 0, 2), (4, 2, 5), (4, 6, 7))
        arena = plan(tp)
        self.assertEqual((arena.extent, arena.charged), (68, 128))
        self.assertEqual(arena.placements[-1], tp.placements[-1])
        first, second, third, weight = arena.placements
        self.assertEqual(first.offset, third.offset)
        for rows in (
            (first, replace(second, offset=first.offset), third, weight),
            (replace(first, last=1), second, third, weight),
            (first, second, third, replace(weight, offset=64)),
        ):
            with self.assertRaises(ValueError):
                replace(arena, placements=rows).verify()
        for fields in (dict(bound=0), dict(extent=128)):
            with self.assertRaises(ValueError):
                replace(arena, **fields).verify()

        raw = ctypes.create_string_buffer(256)
        pad = -ctypes.addressof(raw) % 64
        trainer = SimpleNamespace(transient=arena.transient, buffers={})
        with patch("bcir.kbcir.static_memory.incumbent_layout", side_effect=AssertionError):
            for _ in range(2):
                trainer.buffers["activations"] = (ctypes.c_float * 32).from_buffer(raw, pad)
                self.assertIs(arena.bind(tp, trainer), arena)
        with self.assertRaises(ValueError):
            arena.bind(workload((8, 0, 2)), trainer)
        trainer.buffers["activations"] = (ctypes.c_float * 32).from_buffer(raw, pad + 4)
        with self.assertRaises(ValueError):
            arena.bind(tp, trainer)
        trainer.transient = (1, 0)
        with self.assertRaises(ValueError):
            arena.bind(tp, trainer)


class WindowCostTests(unittest.TestCase):
    def test_shape_build_and_horizon_are_local(self):
        scope = ("wide", "ABI6")
        pool = ((20, 10),) * 3
        price = Cost(scope, 16, (pool, pool))
        self.assertTrue(price.use(scope, 16))
        self.assertFalse(price.use(scope, 32))
        self.assertFalse(price.use(("wide", "ABI5"), 16))
        self.assertFalse(price.use(("tiny", "ABI6"), 16))

    def test_require_stability_including_rotated_pools(self):
        a = ((20, 10),) * 3
        slow = ((10, 20),) * 3
        self.assertFalse(Cost(("model",), 1, (a, a, a, slow)).resident)
        self.assertFalse(Cost(("model",), 1, (((101, 100),) * 3,) * 2).resident)
        for bad in ((a,), (a, a[:2]), (a, ((True, 10),) * 3), (a, ((10, 0),) * 3)):
            with self.assertRaises(ValueError):
                Cost(("model",), 1, bad)
