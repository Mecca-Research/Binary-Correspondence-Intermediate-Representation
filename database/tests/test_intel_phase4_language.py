"""Checks for refusal-only calibration and the optional temporal slot binder."""

import unittest

from database.tools.intel_driver.phase4.language import Residence, features, fit


class RefusalTests(unittest.TestCase):
    def test_calibration_and_ties(self):
        def row(n):
            return (n,) * 6

        train = [(row(10), row(0)), (row(7), row(1))]
        dev = [row(n) for n in range(10)]
        gate = fit(train, dev)
        self.assertEqual(sum(gate.apply(1, point) for point in dev), 1)
        self.assertEqual(gate.apply(0, row(10)), 0)
        self.assertEqual(gate.apply(4, row(9)), 4)
        self.assertEqual(gate.apply(2, row(8)), 0)
        self.assertEqual(gate, fit(reversed(train), reversed(dev)))
        gate = fit(train, [row(7)] * 10)
        self.assertEqual(gate.apply(1, row(7)), 0)

    def test_no_context_or_noninformative_data(self):
        hit = features("abcde", ["abcde", "01234"], "abcde")
        self.assertEqual(hit, (10000, 0, 0, 10000, 0, 0))
        empty = features("abcde", ["01234"], "")
        self.assertEqual(empty, (0,) * 6)
        gate = fit([(empty, hit)], [hit])
        self.assertEqual(gate.apply(4, empty), 0)
        for training, dev in (([], [hit]), ([(hit, hit)], [empty]), ([(hit, empty)], [])):
            with self.assertRaises(ValueError):
                fit(training, dev)
        with self.assertRaises(ValueError):
            fit([(hit, empty)], [empty], budget_percent=100)
        with self.assertRaises(ValueError):
            fit([(hit, (1,))], [hit])

    def test_literal_frames_unknown_dates_and_conflicts(self):
        frame = "«P» (home) «A»?"
        date = "{body} [{year}]"
        binder = Residence([frame], [date])
        question = "«한» (home) «A\u0301»? [2010]"
        self.assertEqual(binder.bind(question), ("Á", "home@2010", "한"))
        self.assertIsNone(binder.bind(question + "!"))
        self.assertIsNone(binder.bind(question.replace("2010", "2000s")))
        self.assertIsNone(binder.bind(question.replace("2010", "２０１０")))
        ambiguous = Residence([frame, "«A» (home) «P»?"], [date])
        self.assertIsNone(ambiguous.bind(question))
        with self.assertRaises(ValueError):
            Residence(["«P»?"], [date])
        with self.assertRaises(ValueError):
            Residence([frame], ["{body}"])
