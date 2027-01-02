"""Differential tests for local reconstruction budgets."""

from fractions import Fraction as F
import itertools
import unittest

from bcir.kbcir.precision_contracts import PrecisionContractError
from database.tools.intel_driver.phase4.precision import Image, projection_plan

W = (
    Image("fp32", 64, F(1), F(0), "full"),
    Image("half", 32, F(1), F(1, 1024), "round"),
    Image("s8", 17, F(1), F(1, 64), "scaled"),
)


class Contracts(unittest.TestCase):
    def test_pareto_against_all_images(self):
        for kind in ("attention", "swiglu"):
            for den in (1, 16, 32, 56, 64, 128, 512, 1024, 4096):
                p, b = projection_plan(kind, W, W, width=256, gamma=F(1, 2), relative=F(1, den))
                scale = 8 if kind == "attention" else 1
                self.assertEqual(b.amount, F(scale * 128 * 128, den))
                legal = [
                    x.nbytes + y.nbytes
                    for x, y in itertools.product(W, repeat=2)
                    if (1 if kind == "attention" else 2) * x.delta + y.delta <= F(1, den)
                ]
                self.assertEqual(p.total_cost, min(legal))
                self.assertLessEqual(p.output_bounds[kind].amount, b.amount)

    def test_exact_and_one_sided(self):
        p, _ = projection_plan("projection", W, width=16, gamma=2, relative=0)
        self.assertEqual(p.total_cost, 64)
        p, _ = projection_plan("swiglu", W, W, width=16, gamma=2, relative=F(1, 1024))
        self.assertEqual(p.selected["left"].name, "fp32")
        self.assertEqual(p.selected["right"].name, "half")

    def test_malformed_or_infeasible(self):
        for kwargs in (dict(width=True), dict(head=12), dict(gamma=1.0), dict(relative=-1)):
            with self.assertRaises(ValueError):
                projection_plan("attention", W, W, **(dict(width=16, gamma=1, relative=0) | kwargs))
        with self.assertRaises(ValueError):
            projection_plan("projection", W, W, width=16, gamma=1, relative=0)
        with self.assertRaises(PrecisionContractError):
            projection_plan("projection", W[1:], width=16, gamma=1, relative=0)
