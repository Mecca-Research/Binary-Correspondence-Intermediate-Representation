"""No corpus, external model or network is required for scoring."""

import importlib.util
import unittest

from database.tools.slm.language_eval import course_gate, paired_interval, score


class LanguageMetrics(unittest.TestCase):
    def test_distinguish_wrong_answers_missing_evidence_and_refusals(self):
        metrics = score([0, 1, 2, 2, 1], [0, 2, 0, 2, 0], [1, 0.5, 0.8, 1, 0.6], classes=3)
        self.assertEqual(metrics["correct"], 2)
        self.assertEqual(metrics["wrong_definite"], 2)
        self.assertEqual(metrics["abstained"], 2)
        self.assertEqual(metrics["unsupported_rate"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)
        self.assertAlmostEqual(metrics["ece"], 1.9 / 5)

    def test_binary_abstention_is_an_error(self):
        metrics = score([0, 1], [0, 2], [0.8, 0.4], classes=2)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertIsNone(metrics["unsupported_rate"])
        self.assertEqual(metrics["wrong_definite"], 0)

    def test_invalid_evaluation_is_refused(self):
        for pred, conf in (
            ([0], [1]),
            ([False, 1], [1, 1]),
            ([0, 3], [1, 1]),
            ([0, 1], [1, float("nan")]),
        ):
            with self.assertRaises(ValueError):
                score([0, 1], pred, conf, classes=2)
        with self.assertRaises(ValueError):
            score([1, 1], [1, 2], [1, 1], classes=2)

    def test_paired_resampling_keeps_families_intact(self):
        result = paired_interval(["x", "x", "y", "y"], [-1, 1, 1, -1])
        self.assertEqual(result, {"families": 2, "delta": 0, "low": 0, "high": 0})
        with self.assertRaises(ValueError):
            paired_interval(["x"] * 4, [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            paired_interval(["x", "y"], [0])

    def test_course_thresholds(self):
        m = dict(n=240, accuracy=0.85, unsupported_rate=0.049)
        self.assertTrue(course_gate(m, families=200, prior_loss=0.02))
        self.assertFalse(course_gate(m, families=199, prior_loss=0))
        self.assertFalse(course_gate(m, families=200, prior_loss=0.021))
        self.assertFalse(course_gate(m | {"unsupported_rate": 0.05}, families=200, prior_loss=0))
        self.assertFalse(course_gate(m | {"accuracy": 0.849}, families=200, prior_loss=0))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch laboratory")
class InputTests(unittest.TestCase):
    def test_next_byte_never_sees_incomplete_scalar(self):
        from database.tools.slm.lesson_reader import RECORD, Encoding

        enc = Encoding(
            {
                233: {"script": "Latn", "general_category": "Ll"},
                10: {"script": "Zyyy", "general_category": "Cc"},
            }
        )
        states = list(enc.causal("é", "é"))
        self.assertEqual(states[:2], [(256, RECORD, 195), (195, RECORD, 169)])
        self.assertNotEqual(states[2][1], RECORD)
        self.assertEqual(bytes(x[2] for x in states), "é\né".encode())

    def test_byte_control_padding_and_head_switches(self):
        import torch
        from database.tools.slm.lesson_reader import BYTE, RECORD, Encoding, Reader

        enc = Encoding()
        pair = enc.pair("", "a b")
        self.assertEqual(pair[:, BYTE : BYTE + RECORD].count_nonzero(), 0)
        model = Reader().eval()
        short = pair[None]
        padded = torch.cat((short, torch.ones_like(short)), dim=1)
        mask = torch.tensor([[True, True]])
        for head in (None, 0, 1):
            result = model(short, mask, head)
            torch.testing.assert_close(result, model(padded, torch.cat([mask, ~mask], 1), head))
            self.assertTrue(torch.isfinite(result).all())
        with self.assertRaises(ValueError):
            model(short, mask, 2)
        enc.clear()
