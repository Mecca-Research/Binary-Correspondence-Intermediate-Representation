"""Portable driver admission and numerical checks for the optional Intel unit."""

import ctypes as ct
from dataclasses import replace
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from database.tools.intel_driver.phase3 import layout

C = layout.Cache(2, 2097152, 64, 16, 2048, "0-1")
CORES = (
    layout.Core(0, 0, 0, "0,1", (C,)),
    layout.Core(1, 0, 0, "0,1", (C,)),
    layout.Core(2, 0, 1, "2", (replace(C, shared="2"),)),
)


class Admission(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(layout.place(CORES), (0, 2))
        self.assertEqual(layout.place(CORES[:2]), ())
        self.assertEqual(layout.place(()), ())
        self.assertEqual(layout.place((CORES[0], replace(CORES[2], caches=(C,)))), ())
        self.assertEqual(layout.footprint(3, 448, 4096, C)["row_start_sets"], 8)
        self.assertIsNone(layout.footprint(1, 1, 13, C)["row_start_sets"])
        with self.assertRaises(ValueError):
            layout.footprint(1, 449, 4096, C)

    def test_admission(self):
        i = layout.Identity(
            "dx",
            (512, 256, 256),
            3,
            "sha",
            "compiler",
            "GenuineIntel/6/207/2",
            (0, 2),
            "two",
            CORES,
            "v3",
            "fp32",
        )

        def admit(new, a=None, ok=True):
            return layout.choose(i, new, [100] * 12, a or [80] * 12, identical=ok)

        self.assertEqual(admit(i), 3)
        for k, v in (
            ("operation", "dw"),
            ("packing", "v4"),
            ("shape", (256,)),
            ("compiler", "other"),
            ("signature", "AMD"),
            ("quota", "one"),
            ("precision", "bf16"),
            ("binary", "stale"),
            ("cores", ()),
            ("workers", (0, 1)),
            ("tier", 1),
        ):
            self.assertEqual(admit(replace(i, **{k: v})), 0)
        for sample in ([80] * 11, [98] * 12, [0] * 12, [70] * 8 + [101] * 4):
            self.assertEqual(admit(i, sample), 0)
        for invalid in (False, "false", 1):
            self.assertEqual(admit(i, ok=invalid), 0)
        self.assertEqual(admit(replace(i, tier=3.0)), 0)
        for tier in (True, 1.0):
            invalid_plan = replace(i, tier=tier)
            self.assertEqual(
                layout.choose(invalid_plan, invalid_plan, [100] * 9, [80] * 9, identical=True),
                0,
            )


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "optional native unit")
class Training(unittest.TestCase):
    options: tuple[str, ...] = ()

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(__file__).resolve().parents[2] / "runtime/c"
        path = Path(tmp.name) / "test.so"
        subprocess.run(
            [
                "cc",
                "-shared",
                "-fPIC",
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                *cls.options,
                root / "bcir_intel_projection.c",
                root / "bcir_intel_tiles.c",
                "-lm",
                "-o",
                path,
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
        cls.mask = lib.bcir_tile_tiers()
        cls.tile = lib.bcir_tile_update
        cls.tile.argtypes = [ct.c_uint] * 2 + [ct.c_size_t] * 4 + [ct.c_void_p, ct.c_size_t] * 4
        cls.tie = lib.bcir_tied_wedge
        cls.tie.argtypes = [ct.c_size_t] * 3 + [ct.c_void_p, ct.c_size_t] * 4

    def test_tied_only_and_suffix_untouched(self):
        ids = (ct.c_uint32 * 6)(1, 1, 2, 3, 4, 4)
        z = (ct.c_float * 12)(1, 2, 1, 2, 1, 3, 4, 5, 4, 5, 4, 5)
        dp = (ct.c_float * 6)(*range(1, 7))
        dc = (ct.c_float * 12)(*range(1, 13))
        self.assertEqual(self.tie(2, 3, 2, ids, 6, z, 12, dp, 6, dc, 12), 0)
        self.assertEqual(list(dp), [1, 0, 3, 4, 5, 6])
        self.assertEqual(list(dc), [1, 2, 0, 0, 5, 6, 7, 8, 9, 10, 11, 12])

    def test_atomic_failures(self):
        ids = (ct.c_uint32 * 4)(1, 1, 2, 2)
        z = (ct.c_float * 8)(1, 2, 1, 2, 3, 4, 3, 5)
        dp = (ct.c_float * 4)(1, 2, 3, 4)
        dc = (ct.c_float * 8)(*range(8))
        for b, t, r, n in ((2, 2, 2, 4), (1, 2, 2, 1), (1, 2, 65, 4), (-1, 2, 2, 4), (1, 0, 2, 4)):
            self.assertEqual(self.tie(b, t, r, ids, 4, z, 8, dp, n, dc, 8), -1)
            self.assertEqual(list(dp), [1, 2, 3, 4])
            self.assertEqual(list(dc), list(range(8)))

    def test_transpose_tail_and_in_place(self):
        rng = random.Random(301)

        def vector(n):
            return (ct.c_float * n)(*(rng.uniform(-1, 1) for _ in range(n)))

        for k, n in ((1, 16), (449, 48), (687, 32), (896, 64), (897, 19), (2048, 16)):
            m = 13
            x = vector(m * k)
            a = (ct.c_float * ((m + 3) * k))()
            for i in range(m):
                for j in range(k):
                    a[j * (m + 3) + i] = x[i * k + j]
            w = vector(k * ((n + 15) // 16) * 16)
            base = vector(m * n)
            expected = vector(m * n)
            for add in (False, True):
                self.assertEqual(
                    self.tile(
                        0,
                        0,
                        m,
                        k,
                        n,
                        k,
                        x,
                        len(x),
                        w,
                        len(w),
                        base if add else None,
                        len(base),
                        expected,
                        len(base),
                    ),
                    0,
                )
                for t in range(4):
                    if self.mask & (1 << t):
                        for ta, u, ld in ((1, a, m + 3), (0, x, k)):
                            out = (ct.c_float * (len(base) + 1))(*base, 17)
                            self.assertEqual(
                                self.tile(
                                    t,
                                    ta,
                                    m,
                                    k,
                                    n,
                                    ld,
                                    u,
                                    len(u),
                                    w,
                                    len(w),
                                    out if add else None,
                                    len(base),
                                    out,
                                    len(base),
                                ),
                                0,
                            )
                            self.assertEqual(bytes(expected), bytes(out)[:-4])
                            self.assertEqual(out[-1], 17)

    def test_known_split_and_capacity(self):
        x = (ct.c_float * 449)(*([1] * 449))
        w = (ct.c_float * (449 * 16))()
        # 449 splits 224+225. Only the uninterrupted sum retains this last 1.
        w[0] = 2**26
        w[224 * 16] = -(2**26)
        w[448 * 16] = 1
        out = (ct.c_float * 16)(*([7] * 16))
        for bad in ((0, 2, 449, 449), (0, 0, 448, 449), (0, 0, 449, 448), (99, 0, 449, 449)):
            t, ta, ld, nx = bad
            self.assertEqual(
                self.tile(t, ta, 1, 449, 16, ld, x, nx, w, len(w), None, 0, out, 16), -1
            )
            self.assertEqual(list(out), [7] * 16)
        self.assertEqual(self.tile(0, 0, 1, 449, 16, 449, x, 449, w, len(w), None, 0, out, 16), 0)
        self.assertEqual(out[0], 0)

    def test_transposed_short_capacities_preserve_output(self):
        # M=2, K=3, N=17. With pitch five, the last element is at offset 11.
        a = (ct.c_float * 12)()
        b = (ct.c_float * 96)()
        base = (ct.c_float * 34)()
        out = (ct.c_float * 34)(*range(34))
        args = [0, 1, 2, 3, 17, 5, a, 12, b, 96, base, 34, out, 34]
        for index in (7, 9, 11, 13):
            short = args.copy()
            short[index] -= 1
            self.assertEqual(self.tile(*short), -1)
            self.assertEqual(list(out), list(range(34)))
        self.assertEqual(self.tile(*args), 0)
        self.assertEqual(list(out), [0] * 34)


class AlignedTranspose(Training):
    """Apply the identical scalar, tail, alias and bounds checks to the opt-in panel."""

    options = ("-DBCIR_TILE_PANEL=1", "-DBCIR_TILE_UNROLL=2")
