"""Phase 4 scheduling and whole-update measurement checks."""

from dataclasses import replace
import unittest

from database.tools.intel_driver.phase3 import layout
from database.tools.intel_driver.phase4 import tiles

L1 = layout.Cache(1, 49152, 64, 12, 64, "0")
L2 = layout.Cache(2, 2097152, 64, 16, 2048, "0")
CORES = tuple(
    layout.Core(i, 0, i, str(i), (replace(L1, shared=str(i)), replace(L2, shared=str(i))))
    for i in range(2)
)
IDENTITY = layout.Identity(
    "training",
    (8, 256, 256, 688, 4096),
    3,
    "old",
    "gcc version",
    "GenuineIntel/6/207/2",
    (0, 1),
    "two",
    CORES,
    "KERN_20/v3",
    "fp32",
)


class Schedule(unittest.TestCase):
    def test_panel_extents(self):
        for tier in (1, 2, 3):
            for v in tiles.candidates("gcc", tier):
                for k in range(1, 449):
                    d = v.transpose(tier, k, L1)
                    self.assertLessEqual(k, d["pitch"])
                    self.assertLessEqual(d["pitch"] * 4 * d["rows"], d["bytes_reserved"])
                    self.assertEqual(k * d["rows"] * 4, d["bytes_written"])
                    if v.panel:
                        self.assertEqual(64, d["row_start_sets"])
                    else:
                        self.assertEqual(k, d["pitch"])
        self.assertEqual(16, tiles.Variant("icx", 1, 0).transpose(3, 448, L1)["row_start_sets"])

    def test_register_envelope(self):
        for compiler in ("icx", "gcc"):
            self.assertEqual([1, 1], [v.unroll for v in tiles.candidates(compiler, 1)])
            self.assertEqual(6, len(tiles.candidates(compiler, 2)))
            self.assertEqual(4, len(tiles.candidates(compiler, 3)))
            v = tiles.Variant(compiler, 4, 1)
            self.assertLess(v.pressure(3), 0)
            self.assertEqual(v.options, ("-DBCIR_TILE_UNROLL=4", "-DBCIR_TILE_PANEL=1"))
            for k in (True, 0, 449):
                with self.assertRaises(ValueError):
                    v.transpose(3, k, L1)
        for args in [("cc", 1, 0), ("gcc", True, 0), ("icx", 1, True), ("gcc", 3, 0)]:
            with self.assertRaises(ValueError):
                tiles.Variant(*args)

    def test_no_cross_compiler_or_placement_promotion(self):
        ref = tiles.Observation(tiles.Variant("gcc", 4, 0), IDENTITY, (100,) * 9, True, (3,) * 6)
        win = tiles.Observation(
            tiles.Variant("gcc", 2, 1), replace(IDENTITY, binary="new"), (92,) * 9, True, (3,) * 6
        )
        self.assertEqual(tiles.select(ref, [win]), win)
        reroute = replace(ref, ns=win.ns, route=(2,) * 6)
        self.assertEqual(tiles.select(ref, [reroute]), reroute)
        for route in ((1,), (2.0,) * 6, (True,) * 6, (4,) * 6):
            with self.assertRaises(ValueError):
                replace(ref, route=route)
        for bad in (
            replace(reroute, route=(1,) * 6),
            replace(win, context=replace(win.context, tier=2), route=(2,) * 6),
            replace(win, context=IDENTITY),
            replace(win, context=replace(win.context, workers=(1, 0))),
            replace(win, variant=tiles.Variant("icx", 1, 1)),
            replace(win, context=replace(win.context, compiler="gcc new version")),
            replace(win, variant=tiles.Variant("gcc", 4, 0)),
            replace(win, ns=(85,) * 6 + (110,) * 3),
            replace(win, ns=(98,) * 9),
            replace(win, exact=False),
        ):
            self.assertEqual(tiles.select(ref, [bad]), ref)
        with self.assertRaises(ValueError):
            tiles.select(replace(ref, exact=False), [win])
