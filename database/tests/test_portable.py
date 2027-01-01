"""Corpus-free regressions for portable Unicode token and admission paths."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from db import sources  # noqa: E402
from slm import record_profile as rp  # noqa: E402
from unicode import offline_rag as rag  # noqa: E402


class ScalarEncoding(unittest.TestCase):
    @staticmethod
    def profile(*, learned=False):
        # Isolate the encoder with a small inventory. The warehouse also
        # constructs the 24 real profiles with their full binding checks.
        row = dict(
            general_category="Lo",
            script="test",
            block="test",
            ccc=0,
            uca_primary="",
            confusable_class="",
            idna_status="valid",
            identifier_status="Allowed",
        )
        rows = dict.fromkeys([*range(128), *map(ord, "é가각ཀกअ🙂")], row)
        prefix, _, atomic = rp.alphabet(rows)
        if learned:
            prefix.append((atomic["é"], atomic["a"], len(prefix) + 260))
        tok = rp.BytePairTokenizer(tuple(prefix))
        with mock.patch.object(rp, "binding", return_value=rp.LATIN):
            return rp.UnicodeRecordInterface(tok, rows)

    def test_atomic_ids_match_ranked_bytes_and_preserve_spans(self):
        p = self.profile()
        for text in ("", "a\r\nb\rc", "e\u0301aé", "각", "🙂ཀกअ가", "가" * 129):
            raw = text.encode()
            with self.subTest(text=text):
                expected = p.encode_reference(raw)
                with mock.patch.object(rp.BytePairTokenizer, "encode", side_effect=AssertionError):
                    self.assertEqual(p.encode(raw), expected)
                    positions = list(p.aligned(raw))
                self.assertEqual([x[0] for x in positions], expected)
                spans = sorted({r for _, _, origins, _ in positions for r in origins})
                self.assertEqual(b"".join(raw[a:b] for a, b in spans), raw)

    def test_learned_merge_still_runs(self):
        p = self.profile(learned=True)
        raw = "e\u0301a".encode()
        self.assertEqual(p.encode(raw), [p.bpe.vocab_size - 1])
        self.assertEqual(p.encode(raw), p.encode_reference(raw))

    def test_invalid_input_and_inventory(self):
        p = self.profile()
        for encode in (p.encode_reference, p.encode):
            for raw in (b"\xc0\x80", b"\x80", b"\xf0\x90", b"\xed\xa0\x80", "字".encode()):
                with self.assertRaises(ValueError):
                    encode(raw)
        p.payload[ord("a") + 4] = b"x"
        with self.assertRaisesRegex(ValueError, "incomplete scalar alignment"):
            p.encode(b"a")


class SnapshotReuse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reg = sources.Registry(self.root)
        src = dict(org="team", source="file", at=1)
        cap = rag.Capture("file", "doc", b"a\trole\tb\n")
        head = self.reg.apply(
            [
                dict(op="policy", org="team", purposes=["retrieve"], at=1),
                dict(src, op="register", kind="file", locator="x", refresh_after=3, retain_for=5),
                dict(src, op="save"),
                dict(src, op="grant", user="u", purposes=["retrieve"]),
                dict(
                    src,
                    op="capture",
                    object="doc",
                    payload="doc",
                    provenance="test",
                    license="test",
                ),
            ],
            base=None,
            payloads={"doc": cap.raw},
        )
        self.item = dict(org="team", source="file", object="doc")
        rev = self.reg.describe(**self.item)["revision"]
        self.reg.apply([dict(src, op="validate", object="doc", revision=rev)], base=head)
        self.pub = rag.publish(self.reg, "team", [cap], 1, rp.LATIN.generation)
        self.catalog = self.pub[0]
        self.head = self.reg.current()

    def admit(self, registry, user="u", at=1):
        return registry.admit(self.catalog, org="team", user=user, purpose="retrieve", at=at)

    def test_hit_still_checks_grant_time_and_current_bytes(self):
        with mock.patch.object(self.reg, "_decode", wraps=self.reg._decode) as decode:
            self.assertEqual(self.admit(self.reg).rows, (0,))
            self.assertEqual(self.admit(self.reg, "other").rows, ())
            self.assertEqual(self.admit(self.reg, at=4).rows, ())
            self.assertEqual(self.admit(self.reg, at=6).rows, ())
            self.assertEqual(decode.call_count, 1)
            path = self.reg.root / self.head / "events.json"
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b"team", b"TEAM"))
            with self.assertRaisesRegex(ValueError, "damaged snapshot"):
                self.admit(self.reg)

    def test_snapshot_read_checks_size_even_on_a_hit(self):
        self.admit(self.reg)
        size = (self.reg.root / self.head / "events.json").stat().st_size
        with mock.patch.object(sources, "MAX_LOG_BYTES", size):
            self.assertEqual(self.admit(self.reg).rows, (0,))
        with mock.patch.object(sources, "MAX_LOG_BYTES", size - 1):
            with self.assertRaisesRegex(ValueError, "exceeds registry limit"):
                self.admit(self.reg)
        # Also exercise both directions of a concurrent file size change.
        for reported in (size - 1, size + 1):
            with mock.patch.object(sources.os, "fstat", return_value=mock.Mock(st_size=reported)):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.admit(self.reg)

    def test_independent_writer_and_no_returned_aliases(self):
        saved = self.admit(self.reg)
        self.reg.describe(**self.item)["rows"].clear()
        self.assertEqual(self.admit(self.reg), saved)
        other = sources.Registry(self.root)
        other.apply([dict(op="revoke", org="team", source="file", at=2)], base=self.head)
        self.assertEqual(self.admit(self.reg, at=2).rows, ())
        with self.assertRaisesRegex(ValueError, "stale admission"):
            self.reg.fetch(self.catalog, saved, [0], at=2)

    def test_reference_and_large_journal_do_not_reuse_state(self):
        for reg, budget in (
            (sources.Registry(self.root, reuse_snapshot=False), 1 << 20),
            (self.reg, 1),
        ):
            with (
                mock.patch.object(sources, "MAX_REUSED_LOG_BYTES", budget),
                mock.patch.object(reg, "_decode", wraps=reg._decode) as decode,
            ):
                self.assertEqual(self.admit(reg), self.admit(reg))
                self.assertEqual(decode.call_count, 2)

    def test_failed_publication_keeps_previous_state(self):
        old = self.admit(self.reg)
        revoke = dict(op="revoke", org="team", source="file", at=2)
        with self.assertRaises(ValueError):
            self.reg.apply([revoke, revoke], base=self.head)
        self.assertEqual(self.admit(self.reg), old)
        self.assertEqual(self.reg.current(), self.head)

    def test_revocation_between_proposal_and_delivery(self):
        now = [1]
        auth = rag.lookup.Authority(self.reg, "team", "u", "retrieve", lambda: now[0])

        def revoke(pair, choices):
            self.reg.apply([dict(op="revoke", org="team", source="file", at=2)], base=self.head)
            now[0] = 2
            return next(iter(choices))

        reader = rag.Reader(self.pub, auth, propose=revoke)
        with self.assertRaisesRegex(ValueError, "stale|mismatched"):
            reader.ask("a", "role")
