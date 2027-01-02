"""Phase 3 execution against the original scoped reader, without warehouse files."""

from dataclasses import replace
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from database.tests import test_intel_evidence as fixture


class TransactionTests(unittest.TestCase):
    setUp = fixture.EvidenceTests.setUp
    revoke = fixture.EvidenceTests.revoke

    @classmethod
    def setUpClass(cls):
        root = str(Path(__file__).resolve().parents[1] / "tools")
        sys.path.insert(0, root)
        cls.addClassCleanup(sys.path.remove, root)

    def run_batch(self, *, predict=fixture.propose, raw=None):
        from intel_driver.phase3.evidence import evaluate

        return evaluate(
            self.reader, self.raw if raw is None else raw, self.qs, fixture.parse, predict
        )

    def test_private_der_and_calls(self):
        from intel_driver.phase2 import evidence as before
        from unicode import lookup, envelope

        expected = before.evaluate(self.reader, self.raw, self.qs, fixture.parse, fixture.propose)
        with (
            patch.object(lookup, "_current", wraps=lookup._current) as live,
            patch.object(lookup, "_plans", wraps=lookup._plans) as plan,
            patch.object(self.registry, "fetch", wraps=self.registry.fetch) as fetch,
            patch.object(envelope.wire, "encode_lookup", wraps=envelope.wire.encode_lookup) as wire,
        ):
            self.assertEqual(self.run_batch(), expected)
            self.assertEqual(
                (live.call_count, plan.call_count, fetch.call_count, wire.call_count), (9, 2, 2, 1)
            )
        self.assertEqual([r.allowed for r in expected], [2, 1, 2, 2, 0, 2])
        self.assertTrue(all(d.allowed == 2 for d in self.run_batch(raw=self.raw + b"!")))

    def test_sign_lanes_repeats_and_non_bmp(self):
        from intel_driver.phase3.evidence import _dense
        from unicode import offline_rag as rag

        rng = random.Random(719)
        grams = {}
        for text in ("a" * 512, "ß" * 512, "亜ꦲ☀", "한글🙂", "مَرْحَبًا", "e\u0301", "ཀཁ", "श्री"):
            pair = (rag.key(text), rag.key("Home"))
            self.assertEqual(_dense(pair, grams), rag.encode("dense", pair))
        for _ in range(48):
            pair = ("".join(rng.choices("abΩÉàőכख🙂", k=rng.randint(1, 95))), "home")
            self.assertEqual(_dense(pair, grams), rag.encode("dense", pair))
        with self.assertRaises(ValueError):
            _dense(("a" * 65535, "b"), grams)

    def test_receipt_times_and_integer_boundaries(self):
        from intel_driver.phase2 import evidence as before
        from intel_driver.phase3 import evidence as after
        from unicode import offline_rag as rag, envelope

        def timed(plan):
            auth = replace(self.reader.index.authority, clock=iter(range(1, 40)).__next__)
            service = rag.Reader((self.reader.catalog, self.reader.index.spaces), auth)
            return plan.evaluate(service, self.raw, self.qs, fixture.parse, fixture.propose)

        self.assertEqual(timed(before), timed(after))
        req = self.reader._request(("a", "home"), rag.MODES["hybrid"], 3)
        _, raw = envelope.record(self.reader.index, req)
        value = envelope.wire.decode_lookup(raw)
        frame = after._Records(value, {}, req)
        for ids in ((), (0,), (127, 128, 32768), (255, 256, 2**32 - 1)):
            hits = tuple((i, 2**40 + i) for i in ids)
            value["matches"] = [dict(row=i, score=d.to_bytes(8, "big")) for i, d in hits]
            self.assertEqual(frame.record(req, hits), envelope.wire.encode_lookup(value))

    def test_late_changed_unselected_row(self):
        def mutate(values):
            cat = self.reader.catalog
            cat.facts = cat.facts[:4] + (replace(cat.facts[4], value="A at X"),) + cat.facts[5:]
            return fixture.propose(values)

        with self.assertRaisesRegex(ValueError, "reader changed"):
            self.run_batch(predict=mutate)

    def test_nonfirst_rank_drift(self):
        from intel_driver.phase3.evidence import _Transaction

        old = _Transaction.rank
        calls = []

        def changed(tx, rows):
            rankings = old(tx, rows)
            if calls:
                (i, d), *tail = rankings[1].matches
                rankings[1] = replace(rankings[1], matches=((i, d + 1), *tail))
            calls.append(1)
            return rankings

        with (
            patch.object(_Transaction, "rank", changed),
            self.assertRaisesRegex(ValueError, "evidence changed"),
        ):
            self.run_batch()

    def test_no_stale_journal(self):
        self.earlier("test_damaged_journal_under_unchanged_head")

    def test_empty_and_denied(self):
        self.earlier("test_denied_and_empty")

    def test_expiration(self):
        self.earlier("test_expiry_during_prediction")

    def test_final_publication_guard(self):
        self.earlier("test_revocation_during_parse")

    def earlier(self, name):
        from intel_driver.phase2 import evidence as before
        from intel_driver.phase3 import evidence as after

        with patch.object(before, "evaluate", after.evaluate):
            getattr(fixture.EvidenceTests, name)(self)
