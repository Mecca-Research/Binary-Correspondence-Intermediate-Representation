"""Opt-in Intel host pricing and resident native training programs.

Public contracts: BCIR #860 (tools/silicon/ham_isa_bench), #877 (ABI 6,
experiment branch), docs/kernel/BCIR_HAM_MEMORY_FABRIC.md and
docs/kernel/BCIR_STREAMPACK_ABI.md. Linux cache attributes are documented in
Documentation/ABI/testing/sysfs-devices-system-cpu and CPU quota in
docs.kernel.org/admin-guide/cgroup-v2.html. Only process-local measurements
enter here. A cache is an estimate of locality, never an allocatable bank.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from statistics import median

from .. import placement

# Working sets from the #860 design. These sample different access costs
# without assuming exclusive access to any level or counting shared bytes twice.
POINTS = (32 << 10, 1 << 20, 16 << 20, 512 << 20)


@dataclass(frozen=True)
class Topology:
    host: placement.Host
    cache_bytes: tuple[int, int, int]
    line: int

    @property
    def points(self):
        """Use a 128 KiB interior sample for a reported 256 KiB L2."""
        if self.cache_bytes[1] == 256 << 10:
            return POINTS[0], 128 << 10, POINTS[2], POINTS[3]
        return POINTS


def _geometry(cpu):
    cache = {}
    lines = set()
    for index in Path(f"/sys/devices/system/cpu/cpu{cpu}/cache").glob("index*"):
        if (index / "type").read_text().strip() not in ("Data", "Unified"):
            continue
        level = int((index / "level").read_text())
        size = (index / "size").read_text().strip()
        cache[level] = int(size[:-1]) * {"K": 1024, "M": 1 << 20}[size[-1]]
        lines.add(int((index / "coherency_line_size").read_text()))
    if lines != {64}:
        raise ValueError("unsupported cache line geometry")
    return cache[1], cache[2], cache[3]


def probe():
    """Return no profile on partial topology or an unsupported probe shape."""
    host = placement.probe()
    if (
        host is None
        or len(host.allowed) < 2
        or not all(host.l2)
        or not {"avx2", "fma"}.issubset(host.flags)
    ):
        return None
    try:
        (shape,) = {_geometry(cpu) for cpu in host.allowed}
        topology = Topology(host, shape, 64)
        if not all(
            lo <= size < hi for lo, size, hi in zip(topology.points, shape, topology.points[1:])
        ):
            return None
        return topology
    except (OSError, KeyError, ValueError, IndexError):
        return None


@dataclass(frozen=True)
class Sample:
    """Median picoseconds per FP32 element or dependent load, per round.

    The two KV layouts compare a single head of eight at 64 bytes per
    token per head. The footprint here covers all eight heads.
    """

    pattern: str
    footprint: int
    kernel: str
    ps: tuple[int, ...]

    def __post_init__(self):
        if (
            self.pattern not in {"read", "write", "chase", "gather", "head", "token64", "token1024"}
            or self.kernel not in {"scalar", "avx2", "avx512y", "avx512z"}
            or type(self.footprint) is not int
            or self.footprint <= 0
            or not isinstance(self.ps, tuple)
            or len(self.ps) < 5
            or any(type(n) is not int or n < 1 for n in self.ps)
        ):
            raise ValueError("invalid HAM measurement")

    @property
    def time(self):
        return round(median(self.ps))


@dataclass(frozen=True)
class Profile:
    topology: Topology
    samples: tuple[Sample, ...]

    def __post_init__(self):
        seen = set()
        for row in self.samples:
            key = (row.pattern, row.footprint, row.kernel)
            if key in seen or len(row.ps) != len(self.samples[0].ps):
                raise ValueError("HAM samples must have unique keys and paired rounds")
            if row.kernel.startswith("avx512") and "avx512f" not in self.topology.host.flags:
                raise ValueError("HAM measurements belong to another host")
            seen.add(key)
        for size in self.topology.points:
            self.pick("read", size)
            self.pick("chase", size)
        self.pick("write", POINTS[-1])
        self.pick("gather", POINTS[-1])

    def pick(self, pattern, footprint):
        """Use the portable measurement on a tie. Gives no ISA permission."""
        cells = [s for s in self.samples if (s.pattern, s.footprint) == (pattern, footprint)]
        try:
            base = next(s for s in cells if s.kernel == "scalar")
        except StopIteration:
            raise ValueError("missing portable HAM sample") from None
        eligible = [
            s for s in cells if placement.stable_gain(list(zip(base.ps, s.ps, strict=True)))
        ]
        return min([base, *eligible], key=lambda s: (s.time, s != base, s.kernel))

    def head_layout(self, *, footprint, heads, head_bytes):
        """Advice for a new, read-mostly single-head KV stream, never a conversion."""
        if (heads, head_bytes) != (8, 64) or self.topology != probe():
            return None
        try:
            token = self.pick("token64", footprint)
            head = self.pick("head", footprint)
        except ValueError:
            return None
        if placement.stable_gain(list(zip(token.ps, head.ps, strict=True))):
            return "head-major"
        return None

    def target(self):
        """Apply Q8 costs to K_BCIR. Retain its seeded absolute cycle estimates."""
        from bcir.kbcir.cost import MemoryHierarchy, TargetProfile

        if self.topology != probe():
            raise ValueError("Intel HAM host changed, recalibrate or use the original planner")
        flags = self.topology.host.flags
        target = TargetProfile.x86_avx512() if "avx512f" in flags else TargetProfile.x86_avx2()
        base = self.pick("read", POINTS[-1]).time
        latency = self.pick("chase", POINTS[-1]).time
        gather = self.pick("gather", POINTS[-1]).time
        tiers = []
        for name, size, capacity in zip(
            ("L1", "L2", "L3"), self.topology.points, self.topology.cache_bytes
        ):
            tiers.append(
                replace(
                    target.mem.by_name(name),
                    bw_factor=max(1, round(256 * self.pick("read", size).time / base)),
                    lat_factor=max(1, round(256 * self.pick("chase", size).time / latency)),
                    capacity=capacity,
                )
            )
        tiers.extend(t for t in target.mem.tiers if t.name not in {"L1", "L2", "L3"})
        return replace(
            target,
            mem=MemoryHierarchy(tuple(tiers)),
            affinity_domains=2,
            gather_penalty=max(1, round(gather / base)),
        )

    def hardware(self, program_budget):
        """Caller lends a bounded RAM budget for the code artifacts only."""
        from bcir.frontends.models.assessment import BankEnvelope, HardwareEnvelope

        def bps(pattern):
            return round(4_000_000_000_000 / self.pick(pattern, POINTS[-1]).time)

        bank = BankEnvelope(
            "ram",
            "RAM",
            "host",
            program_budget,
            program_budget,
            bps("read"),
            bps("write"),
            self.topology.line,
        )
        return HardwareEnvelope(self.topology.host.signature, "x86_64", (bank,))


def residency(hardware, pack, plan, program):
    """Verify the HAM metadata for one lowering and a second program use."""
    from bcir.kbcir.ham import (
        HAMAccess,
        HAMResource,
        HAMWorkload,
        lower_ham_workload,
        verify_ham_plan,
    )

    resources = tuple(
        HAMResource(i, name, "program", len(data), "ram", sha256(data).hexdigest(), deps)
        for i, (name, data, deps) in enumerate(
            (("pack", pack, ()), ("plan", plan, (1,)), ("words", program, (1, 2))), 1
        )
    )
    accesses = tuple(
        HAMAccess(i, rid, "ram", "read", "gem.lower" if rid != 3 else "gem.run")
        for i, rid in enumerate((1, 2, 3, 3), 1)
    )
    workload = HAMWorkload(hardware.digest, resources, accesses, prefetch_distance=0)
    result = lower_ham_workload(workload, hardware)
    errors = verify_ham_plan(result.artifact, workload, hardware)
    if errors:
        raise ValueError(f"HAM program verification failed {errors}")
    return result.artifact


@dataclass(frozen=True)
class Route:
    workers: int = 1
    resident: bool = False

    def __post_init__(self):
        if (
            type(self.workers) is not int
            or self.workers not in (1, 2)
            or type(self.resident) is not bool
        ):
            raise ValueError("invalid trainer route")


ROUTES = (Route(), Route(1, True), Route(2), Route(2, True))


@dataclass(frozen=True)
class Choice:
    operation: str
    topology: Topology
    route: Route

    def resolve(self, operation):
        """Resolve immediately before pool construction, outside the step loop."""
        if self.operation == operation and self.topology == probe():
            return self.route
        return Route()


def choose(operation, topology, rounds):
    """Paired training-only measurements, each route -> (elapsed ns, state bytes).

    Include binary, architecture, shape, contract and optimizer in operation.
    Compare every row to the control before a route can be admitted.
    """
    if type(operation) is not str or not operation or topology != probe() or topology is None:
        raise ValueError("stale or unidentified training samples")
    return Choice(operation, topology, rank(rounds))


def rank(rounds):
    """Pure audit of paired measurements, independent of the current machine."""
    observations = {route: [] for route in ROUTES}
    for row in rounds:
        if set(row) != set(ROUTES):
            raise ValueError("missing training arm")
        for route, (elapsed, digest) in row.items():
            if type(elapsed) is not int or elapsed <= 0 or type(digest) is not bytes or not digest:
                raise ValueError("invalid training observation")
            if digest != row[Route()][1]:
                raise ValueError("native program changed output")
            observations[route].append(elapsed)
    valid = [
        r
        for r, t in observations.items()
        if placement.stable_gain(list(zip(observations[Route()], t, strict=True)))
    ]
    return min([Route(), *valid], key=lambda r: median(observations[r])) if valid else Route()


@dataclass(frozen=True)
class Prepared:
    """One trainer owns its lowered program. The C checks each invocation."""

    trainer: object
    pack: bytes
    plan: bytes
    _program: object
    artifact: object

    def run(self, tokens, targets, *, resident, optimizer):
        if resident:
            return self.trainer.run_program(
                self._program, tokens, targets, steps=1, optimizer=optimizer
            )
        return self.trainer.run_pack(
            self.pack, self.plan, tokens, targets, steps=1, optimizer=optimizer
        )


def prepare(trainer, profile, program_budget, *, arena=None):
    """Lower the trainer's own placed program once, verifying every output word.

    A trainer on ABI 6 explicitly supplies its hybrid description. A dense
    trainer on main has no such attribute. Never translate between ABIs.
    """
    from bcir.hosted.models import native_pack as pack

    target = profile.target()
    hardware = profile.hardware(program_budget)
    decisions = trainer.program_decisions(steps=1)
    if getattr(trainer, "hybrid", None) is not None:
        decisions["hybrid"] = trainer.hybrid
    tp = pack.training_pack(trainer.spec, trainer.batch_size, trainer.context_length, **decisions)
    placed = pack.place_by_lifetime(tp) if arena is None else arena.bind(tp, trainer)
    data, plan, _, pl = pack.pack_artifacts(tp, placements=placed.placements, target=target)
    words = trainer.lower_pack(data, plan)
    expected = pack.placed_words(tp, placed.placements, pack.plan_dispatch(pl))
    if tuple(words) != tuple(expected):
        raise ValueError("native lowering disagrees with the placed program")
    artifact = residency(hardware, data, plan, words.tobytes())
    return Prepared(trainer, data, plan, words, artifact)
