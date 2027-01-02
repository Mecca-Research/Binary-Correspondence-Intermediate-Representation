"""Intel Phase 3, pure workload and source-identity checks for BCIR #860 and #877."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from bcir.hosted.models.native import NativeAdamW
from database.tools.intel_driver.phase3 import stream

EPOCH = stream.Epoch(1, 7, 3, 4)
OPT = NativeAdamW()


def price(scope):
    return stream.Price(scope, ((140, 100, 200),) * 5)


class PlanTests(unittest.TestCase):
    def test_amortization_is_strict_and_workload_local(self):
        p = price(("L0",))
        self.assertEqual(p.minimum, 6)
        self.assertFalse(p.use(("L0",), 5))
        self.assertTrue(p.use(("L0",), 6))
        self.assertFalse(p.use(("L1",), 6))
        self.assertIsNone(stream.Price(("a",), ((120, 100, 1),) * 3 + ((100, 120, 1),) * 2).minimum)
        self.assertIsNone(stream.Price(("a",), ((104, 100, 20),) * 7).minimum)
        with self.assertRaises(ValueError):
            stream.Price(("b",), ((1, 2, 3),) * 2)
        with self.assertRaises(ValueError):
            stream.Price(("b",), ((1, True, 3),) * 5)
        with self.assertRaises(ValueError):
            stream.Epoch(0, 1, 1, 1)
        with self.assertRaises(ValueError):
            stream.Epoch(2, 1, -1, 1)

    def test_per_resource_generation_below_header_maxima(self):
        original = replace(EPOCH, resources=((0, 7, 8), (1, 1, 2)))
        changed = replace(EPOCH, resources=((0, 7, 8), (1, 1, 3)))
        self.assertFalse(price((original,)).use((changed,), 10))
        with self.assertRaises(ValueError):
            replace(EPOCH, resources=((1, 1, 2), (1, 2, 3)))

    def test_changed_affinity_discards_layout(self):
        source = bytes(range(64))
        cache = stream.HeadCache(stream.KV(8, 2, 4), 32, "reader")
        with patch.object(stream.os, "sched_getaffinity", create=True, return_value={1}) as mask:
            p = price(cache.scope(EPOCH, 0))
            self.assertEqual(cache.view(source, 0, EPOCH, 10, p).stride, 4)
            mask.return_value = {2}
            self.assertIs(cache.view(source, 0, EPOCH, 10, p).data, source)

    def test_byte_exact_head_and_invalidation(self):
        layout = stream.KV(tokens=13, heads=3, chunk=5)
        source = bytes(range(layout.stride * layout.tokens))
        cache = stream.HeadCache(layout, layout.head_size, "reader-v1")
        for head in range(layout.heads):
            p = price(cache.scope(EPOCH, head))
            cold = cache.view(source, head, EPOCH, 5, p)
            self.assertIs(cold.data, source)
            self.assertEqual(cold.offset, 5 * head)
            self.assertEqual(cold.stride, layout.stride)
            converted = cache.view(source, head, EPOCH, 6, p)
            expected = b"".join(
                source[i : i + 5] for i in range(5 * head, len(source), layout.stride)
            )
            self.assertEqual(converted, stream.View(expected, 0, 5))
            self.assertIs(cache.view(source, head, EPOCH, 1), converted)
            for field in ("schema", "generation", "placement", "weights"):
                other = replace(EPOCH, **{field: 99})
                self.assertIs(cache.view(source, head, other, 7, p).data, source)
                cache.view(source, head, EPOCH, 6, p)
            copied = bytes(bytearray(source))
            self.assertIs(cache.view(copied, head, EPOCH, 1).data, copied)
            small = stream.HeadCache(layout, layout.head_size - 1, "reader-v1")
            self.assertIs(small.view(source, head, EPOCH, 100, p).data, source)
        with self.assertRaises(ValueError):
            cache.view(bytearray(source), 0, EPOCH, 12)
        with self.assertRaises(ValueError):
            cache.view(source, 3, EPOCH, 12)
        with self.assertRaises(ValueError):
            layout.extract(source[:-1], 1)


class Trainer:
    """Mimic an exclusive owner advancing AdamW in its own native run."""

    def __init__(self):
        self.spec = "fixture"
        self.batch_size = self.threads = 1
        self.context_length = 64
        self.contract = "v1"
        self.transient = (128, 0)
        self.buffers = {"weights": bytearray(b"weights")}
        self.state = SimpleNamespace(step=0, pool=100)
        self._groups = bytearray(b"group")
        self.calls = []
        self.fail_at = None

    def program_decisions(self, steps):
        return dict(steps=steps, threads=self.threads)

    def run(self, x, y, *, resident, optimizer):
        self.calls.append(resident)
        if self.state.step == self.fail_at:
            raise RuntimeError("stopped")
        self.state.step += 1
        self.buffers["weights"][0] += 1
        return ({"step": self.state.step},)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.profile = SimpleNamespace(topology="fixture")
        self.probe = self.enterContext(patch.object(stream.ham, "probe", return_value="fixture"))

        def prepare(trainer, profile, budget):
            return SimpleNamespace(
                trainer=trainer, run=trainer.run, artifact=SimpleNamespace(workload_digest="plan")
            )

        self.enterContext(patch.object(stream.ham, "prepare", side_effect=prepare))

    def make(self):
        self.trainer = Trainer()
        return stream.Window(self.trainer, self.profile, 4096, EPOCH, OPT)

    def test_internal_updates_and_window_length(self):
        window = self.make()
        p = price(window.scope)
        batches = (([1], [2]),)
        window.train(batches, EPOCH, OPT, p)
        window.train(batches * 6, EPOCH, OPT, p)
        self.assertEqual(self.trainer.calls, [False] + [True] * 6)
        self.assertEqual(self.trainer.state.step, 7)
        self.assertTrue(window.valid)

    def test_each_mutation_discards_before_execution(self):
        for field in (
            "schema",
            "generation",
            "placement",
            "weights",
            "optimizer",
            "step",
            "weight_bytes",
            "groups",
            "group_count",
            "workers",
            "pool",
            "shape",
            "host",
        ):
            with self.subTest(field=field):
                window = self.make()
                trainer = self.trainer
                epoch, opt = EPOCH, OPT
                if field == "step":
                    trainer.state.step += 1
                elif field == "weight_bytes":
                    trainer.buffers["weights"][1] += 1
                elif field == "groups":
                    trainer._groups[1] += 1
                elif field == "group_count":
                    trainer.state.group_count = 3
                elif field == "workers":
                    trainer.threads = 2
                elif field == "pool":
                    trainer.state.pool = None
                elif field == "shape":
                    trainer.context_length += 1
                elif field == "host":
                    self.probe.return_value = None
                elif field == "optimizer":
                    opt = replace(OPT, weight_decay=0.2)
                else:
                    epoch = replace(EPOCH, **{field: 42})
                with self.assertRaises(stream.StaleProgram):
                    window.train(((1, 2),), epoch, opt)
                self.assertFalse(window.valid)
                self.assertEqual(trainer.calls, [])
                with self.assertRaises(stream.StaleProgram):
                    window.verify(EPOCH, OPT)

    def test_partial_failure_is_never_retried(self):
        window = self.make()
        self.trainer.fail_at = 1
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            window.train(((1, 2),) * 6, EPOCH, OPT, price(window.scope))
        self.assertEqual(self.trainer.state.step, 1)
        self.assertFalse(window.valid)
