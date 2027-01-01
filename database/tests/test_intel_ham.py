"""Intel HAM driver gates independent of CPU and corpus. BCIR #860 and #877."""

import unittest
from array import array
from dataclasses import replace
from unittest.mock import Mock, patch

from database.tools.intel_driver import placement
from database.tools.intel_driver.phase2 import ham


def fixture():
    host = placement.Host(
        "GenuineIntel/6/207/2", ("avx2", "fma"), (0, 1), ("0", "1"), "200000 100000"
    )
    return ham.Topology(host, (48 << 10, 2 << 20, 64 << 20), 64)


def observations():
    return tuple(
        ham.Sample(pattern, size, "scalar", (cost * scale,) * 5)
        for pattern, cost in (
            ("read", 10),
            ("write", 14),
            ("chase", 900),
            ("gather", 70),
            ("token64", 22),
            ("head", 14),
        )
        for size, scale in zip(ham.POINTS, (1, 2, 4, 8), strict=True)
    )


class HAMTests(unittest.TestCase):
    def setUp(self):
        self.topology = fixture()
        self.data = observations()
        self.profile = ham.Profile(self.topology, self.data)

    def test_topology_drift_and_unsupported_hosts(self):
        with patch.object(placement, "probe", return_value=None):
            self.assertIsNone(ham.probe())
        with (
            patch.object(placement, "probe", return_value=self.topology.host),
            patch.object(ham, "_geometry", return_value=self.topology.cache_bytes) as shape,
        ):
            self.assertEqual(ham.probe(), self.topology)
            shape.side_effect = [self.topology.cache_bytes, (1, 2, 3)]
            self.assertIsNone(ham.probe())
            shape.side_effect = OSError
            self.assertIsNone(ham.probe())

    def test_q8_and_resident_artifacts(self):
        with patch.object(ham, "probe", return_value=self.topology):
            target = self.profile.target()
            self.assertEqual(target.gather_penalty, 7)
            self.assertEqual(target.mem.by_name("L3").lat_factor, 128)
            self.assertEqual(target.mem.by_name("L1").bw_factor, 32)
            self.assertEqual(target.mem.by_name("L2").capacity, 2 << 20)
            self.assertEqual(target.affinity_domains, 2)
        hw = self.profile.hardware(1 << 20)
        self.assertEqual(len(hw.banks), 1)
        self.assertEqual(hw.banks[0].read_bandwidth_bps, 50_000_000_000)
        good = ham.residency(hw, b"pack", b"plan", b"words")
        changed = ham.residency(hw, b"pack", b"plan", b"WORDS")
        self.assertNotEqual(good.workload_digest, changed.workload_digest)
        self.assertEqual(good.wire_transfer_bytes, 0)
        with self.assertRaises(ValueError):
            ham.residency(self.profile.hardware(8), b"pack", b"plan", b"words")

    def test_tier_shape_and_layout_guards(self):
        params = dict(footprint=ham.POINTS[-1], heads=8, head_bytes=64)
        with patch.object(ham, "probe", return_value=self.topology):
            self.assertEqual(self.profile.head_layout(**params), "head-major")
            for change in ({"footprint": 4 << 20}, {"head_bytes": 128}, {"heads": 4}):
                self.assertIsNone(self.profile.head_layout(**(params | change)))
        with patch.object(ham, "probe", return_value=None):
            self.assertIsNone(self.profile.head_layout(**params))
            with self.assertRaisesRegex(ValueError, "host changed"):
                self.profile.target()
        with self.assertRaisesRegex(ValueError, "unique"):
            ham.Profile(self.topology, self.data * 2)
        with self.assertRaisesRegex(ValueError, "missing"):
            ham.Profile(self.topology, self.data[1:])
        with self.assertRaisesRegex(ValueError, "another host"):
            ham.Profile(self.topology, self.data + (replace(self.data[0], kernel="avx512z"),))
        with self.assertRaisesRegex(ValueError, "invalid"):
            replace(self.data[0], ps=(1, 0, 3, 4, 5))

    def test_dispatch_includes_shape_and_witness(self):
        row = {r: (100 if r == ham.Route(2, True) else 125, b"same") for r in ham.ROUTES}
        with patch.object(ham, "probe", return_value=self.topology):
            choice = ham.choose("A", self.topology, [row] * 6)
            self.assertEqual(choice.resolve("A"), ham.Route(2, True))
            self.assertEqual(choice.resolve("B"), ham.Route())
            self.assertEqual(ham.choose("A", self.topology, [row] * 3).route, ham.Route())
            row[ham.Route(2)] = 100, b"changed"
            with self.assertRaisesRegex(ValueError, "output"):
                ham.choose("A", self.topology, [row] * 5)
            del row[ham.Route(2)]
            with self.assertRaisesRegex(ValueError, "missing"):
                ham.choose("A", self.topology, [row] * 5)
        with patch.object(ham, "probe", return_value=None):
            self.assertEqual(choice.resolve("A"), ham.Route())

    def test_program_matches_the_placed_words(self):
        from bcir.frontends.models.decode import DecoderSpec
        from bcir.hosted.models import native_pack as pack

        spec = DecoderSpec(
            vocab_size=32,
            d_model=16,
            n_heads=2,
            n_layers=1,
            d_ff=24,
            rope_base=10000.0,
            activation="silu_gate",
        )
        trainer = Mock(spec=["program_decisions", "lower_pack", "run_program", "run_pack"])
        trainer.spec, trainer.batch_size, trainer.context_length = spec, 1, 8
        trainer.program_decisions.return_value = {"contract": 0}
        tp = pack.training_pack(spec, 1, 8, contract=0)
        placed = pack.place_by_lifetime(tp)
        words = array("Q", pack.placed_words(tp, placed.placements))
        trainer.lower_pack.return_value = words
        with patch.object(ham, "probe", return_value=self.topology):
            program = ham.prepare(trainer, self.profile, 1 << 20)
            program.run([1], [2], resident=True, optimizer=None)
            trainer.run_program.assert_called_once_with(words, [1], [2], steps=1, optimizer=None)
            program.run([1], [2], resident=False, optimizer=None)
            trainer.run_pack.assert_called_once_with(
                program.pack, program.plan, [1], [2], steps=1, optimizer=None
            )
            trainer.lower_pack.return_value = words[:-1]
            with self.assertRaisesRegex(ValueError, "disagrees"):
                ham.prepare(trainer, self.profile, 1 << 20)

    def test_private_256k_requires_its_own_measurement(self):
        host = replace(self.topology.host, signature="GenuineIntel/6/63/2")
        with (
            patch.object(placement, "probe", return_value=host),
            patch.object(ham, "_geometry", return_value=(32 << 10, 256 << 10, 30 << 20)),
        ):
            topology = ham.probe()
            self.assertEqual(topology.points[1], 128 << 10)
            self.assertEqual(self.topology.points, ham.POINTS)
            with self.assertRaisesRegex(ValueError, "missing"):
                ham.Profile(topology, self.data)
            cells = tuple(
                replace(s, footprint=128 << 10) if s.footprint == 1 << 20 else s for s in self.data
            )
            target = ham.Profile(topology, cells).target()
            self.assertEqual(target.mem.by_name("L2").capacity, 256 << 10)
            self.assertEqual(target.vector_width, 8)
