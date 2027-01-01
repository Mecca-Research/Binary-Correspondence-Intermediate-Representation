"""Offline boundary, null, qualification and optional trainable-head probes."""

import importlib.util
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

from database.tools.slm.grounding import check_fact, qualifies, release
from database.tools.slm.language_eval import score


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.raw = "É\thome\tÉ at 한\nB\thome\tB at X\n".encode()
        begin = self.raw.index("É at".encode())
        self.pin = SimpleNamespace(
            sha256=sha256(self.raw).hexdigest(), begin=begin, end=self.raw.index(b"\n")
        )
        self.answer = SimpleNamespace(status="supported", value="É at 한", citation=self.pin)
        self.reader = Mock()
        self.reader.ask.return_value = self.answer

    def check(self, subject="E\u0301", target="한", negative=False, raw=None):
        return check_fact(
            self.reader,
            self.answer,
            raw or self.raw,
            lambda text: (text.split()[0], "home", text.split()[-1]),
            subject=subject,
            relation="home",
            target=target,
            negative=negative,
        )

    def test_unicode_and_single_home_negation(self):
        self.assertEqual(self.check(), 1)
        self.assertEqual(self.check(negative=True), 0)
        self.assertEqual(self.check(target="X"), 0)
        self.assertEqual(self.check(target="X", negative=True), 1)
        self.reader.ask.assert_called_with("E\u0301", "home", mode="hybrid", k=3)

    def test_never_correct_a_proposal(self):
        for p in range(3):
            for a in range(3):
                self.assertEqual(release(p, a), p if p == a else 2)
        with self.assertRaises(ValueError):
            release(True, 1)

    def test_tamper_wrong_subject_truncation_and_shift(self):
        self.assertEqual(self.check(raw=self.raw + b"x"), 2)
        self.assertEqual(self.check(subject="B"), 2)
        self.pin.end -= len(" 한".encode())
        self.answer.value = "É at"
        self.assertEqual(self.check(), 2)
        self.pin.begin -= 1
        self.assertEqual(self.check(), 2)
        self.reader.ask.assert_not_called()

    def test_conflict_and_authority_change_before_release(self):
        self.reader.ask.return_value = SimpleNamespace(status="conflict")
        self.assertEqual(self.check(), 2)
        self.reader.ask.return_value = SimpleNamespace(status="supported", citation=None)
        self.assertEqual(self.check(), 2)
        self.answer.status = "abstain"
        self.assertEqual(self.check(negative=True), 2)

    def test_require_both_polarities_and_nulls(self):
        def passes(y, p, exact=True, loss=0):
            metrics = score(y, p, [1] * 300, classes=3 if 2 in y else 2)
            return qualifies(metrics, families=200, prior_loss=loss, exact=exact)

        y = [0, 1, 2] * 100
        self.assertTrue(passes(y, y))
        self.assertFalse(passes(y, y, loss=0.021))
        self.assertFalse(passes(y, y, exact=False))
        self.assertFalse(passes(y, [2] * 300))
        self.assertFalse(passes(y, [2, 1, 2] * 16 + y[48:]))
        self.assertFalse(passes(y, [0, 1, 1] * 5 + y[15:]))
        self.assertFalse(passes([0, 1] * 150, [0, 1] * 150))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch laboratory")
class SemanticHeads(unittest.TestCase):
    def test_gradients_ablation_and_candidate_permutation(self):
        import torch
        from database.tools.slm.semantic_reader import SemanticReader

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(121)
            model = SemanticReader(8)
        x = torch.tensor(
            [
                [0, 1, 2, 0, 0, 0, 0, 0, 0],
                [1, 3, 4, 5, 0, 0, 1, 0, 0],
                [2, 0, 0, 0, 0, 1, 0, 1, 1],
                [2, 0, 0, 0, 0, 0, 0, 1, 0],
            ]
        )
        loss = model.loss(x, torch.tensor([1, 1, 0, 2]), torch.tensor([0, 0, 1, 2]))
        loss.backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        probs, role, source = model(x)
        torch.testing.assert_close(probs.sum(1), torch.ones(4))
        flipped = x[1:, [0, 1, 3, 2, 5, 4, 7, 6, 8]]
        torch.testing.assert_close(model(flipped)[0], probs[1:])
        torch.testing.assert_close(model(x, disable="role")[1], torch.full_like(role, 0.5))
        torch.testing.assert_close(model(x, disable="evidence")[2], torch.full_like(source, 1 / 3))
        neutral = model(x, disable="contradiction")[0]
        torch.testing.assert_close(neutral[:, 0], neutral[:, 1])
        with self.assertRaises(ValueError):
            model(x, disable="any")
