"""Data-free differential checks for the scoped registry and X.690 writer."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from bcir.hosted.training.unicode_profiles import LATIN


def parse(text, *_):
    subject, target = text.split(" at ")
    return subject, "home", target


def propose(values):
    return [(0, 1, 2) for _ in values]


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the database as its CLI and the assembled lab do.
        root = str(Path(__file__).resolve().parents[1] / "tools")
        sys.path.insert(0, root)
        cls.addClassCleanup(sys.path.remove, root)

    def setUp(self):
        from db.sources import Registry
        from slm.evidence_batch import Query
        from unicode import lookup, offline_rag as rag

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        reg = self.registry = Registry(Path(directory.name))
        self.item = dict(org="team", source="file", object="test")
        self.raw = ("A\thome\tA at X\n" * 4 + "A\thome\tA at Y\nÉ\thome\tÉ at Z\n").encode()
        src = dict(org="team", source="file", at=1)
        base = reg.apply(
            [
                dict(op="policy", org="team", purposes=["retrieve"], at=1),
                dict(
                    src, op="register", kind="file", locator="test", refresh_after=40, retain_for=60
                ),
                dict(src, op="save"),
                dict(src, op="grant", user="sam", purposes=["retrieve"]),
                dict(
                    self.item,
                    op="capture",
                    at=1,
                    payload="p",
                    provenance="fixture",
                    license="fixture",
                ),
            ],
            base=None,
            payloads={"p": self.raw},
        )
        rev = reg.describe(**self.item)["revision"]
        reg.apply([dict(self.item, op="validate", at=1, revision=rev)], base=base)
        pub = rag.publish(reg, "team", [rag.Capture("file", "test", self.raw)], 1, LATIN.generation)
        self.now = 1
        self.reader = rag.Reader(
            pub, lookup.Authority(reg, "team", "sam", "retrieve", lambda: self.now)
        )
        self.qs = [
            Query("A", "home", "X"),
            Query("E\u0301", "home", "Z"),
            Query("é", "home", "Z"),
            Query("missing", "home", "X"),
            Query("É", "home", "Z", True),
            None,
        ]

    def test_ordinary_reader_and_fused_plan_agree(self):
        from intel_driver import evidence as old
        from intel_driver.phase2 import evidence as new
        from unicode import lookup, envelope

        args = (self.reader, self.raw, self.qs, parse, propose)
        expected = old.evaluate(*args)
        with (
            patch.object(lookup, "_plans", wraps=lookup._plans) as plan,
            patch.object(
                envelope.wire, "encode_lookup", wraps=envelope.wire.encode_lookup
            ) as encode,
            patch.object(self.registry, "fetch", wraps=self.registry.fetch) as fetch,
        ):
            measured = new.evaluate(*args)
            self.assertEqual((plan.call_count, encode.call_count, fetch.call_count), (2, 2, 2))
        self.assertEqual(measured, expected)
        self.assertEqual([d.allowed for d in measured], [2, 1, 2, 2, 0, 2])
        self.assertEqual(measured[0].observed.status, "conflict")
        for q, row in zip(self.qs, measured, strict=True):
            if q:
                self.assertEqual(row.observed, self.reader.ask(*q.pair))
        altered = new.evaluate(self.reader, self.raw + b"!", self.qs, parse, propose)
        self.assertTrue(all(d.allowed == 2 for d in altered))

    def test_variable_receipts_and_row_id_lengths(self):
        from intel_driver import evidence as old
        from intel_driver.phase2 import evidence as new
        from unicode import envelope, offline_rag as rag

        def timed(plan):
            auth = replace(self.reader.index.authority, clock=iter(range(1, 40)).__next__)
            reader = rag.Reader((self.reader.catalog, self.reader.index.spaces), auth)
            return plan.evaluate(reader, self.raw, self.qs, parse, propose)

        self.assertEqual(timed(old), timed(new))
        request = self.reader._request(("a", "home"), rag.MODES["hybrid"], 3)
        _, raw = envelope.record(self.reader.index, request)
        value = envelope.wire.decode_lookup(raw)
        frame = new.Frame(value)
        for ids in ((), (0,), (127, 128, 32768), (2**32 - 1,)):
            hits = [(i, 2**40 + i) for i in ids]
            value["matches"] = [dict(row=i, score=d.to_bytes(8, "big")) for i, d in hits]
            self.assertEqual(
                frame.encode(value["inputs"]["receipt"], request.q, hits),
                envelope.wire.encode_lookup(value),
            )

    def test_denied_and_empty(self):
        from intel_driver.phase2.evidence import evaluate
        from unicode import offline_rag as rag

        auth = replace(self.reader.index.authority, user="other")
        denied = rag.Reader((self.reader.catalog, self.reader.index.spaces), auth)
        rows = evaluate(denied, self.raw, self.qs, parse, propose)
        self.assertTrue(all(d.allowed == 2 for d in rows))
        self.assertTrue(all(d.observed is None or d.observed.status == "abstain" for d in rows))
        self.assertEqual(evaluate(denied, self.raw, (), parse, propose), ())

    def revoke(self):
        self.now = 2
        self.registry.apply(
            [dict(op="revoke", org="team", source="file", at=2)], base=self.registry.current()
        )

    def test_revocation_during_parse(self):
        from intel_driver.phase2.evidence import evaluate

        def late(*args):
            self.revoke()
            return parse(*args)

        with self.assertRaises(ValueError):
            evaluate(self.reader, self.raw, self.qs, late, propose)

    def test_expiry_during_prediction(self):
        from intel_driver.phase2.evidence import evaluate

        def late(values):
            self.now = 41
            return propose(values)

        with self.assertRaises(ValueError):
            evaluate(self.reader, self.raw, self.qs, parse, late)

    def test_damaged_journal_under_unchanged_head(self):
        from intel_driver.phase2.evidence import evaluate

        def damaged(values):
            journal = self.registry.root / self.registry.current() / "events.json"
            journal.write_bytes(journal.read_bytes() + b" ")
            return propose(values)

        with self.assertRaisesRegex(ValueError, "damaged snapshot"):
            evaluate(self.reader, self.raw, self.qs, parse, damaged)

    def test_only_valid_vectors_may_share_the_plan(self):
        from intel_driver.phase2.evidence import evaluate
        from unicode import offline_rag as rag

        encode = rag.encode

        def bad(name, pair):
            if pair == ("missing", "home"):
                return (-32768,) * rag.WIDTH
            return encode(name, pair)

        with patch.object(rag, "encode", bad), self.assertRaisesRegex(ValueError, "query codes"):
            evaluate(self.reader, self.raw, self.qs, parse, propose)

    def test_recheck_fetched_records(self):
        from intel_driver.phase2.evidence import evaluate

        def changed(values):
            catalog = self.reader.catalog
            catalog.facts = catalog.facts[:-1] + (replace(catalog.facts[-1], value="É at Y"),)
            return propose(values)

        with self.assertRaisesRegex(ValueError, "catalog row changed"):
            evaluate(self.reader, self.raw, self.qs, parse, changed)
