"""Conservative Intel tile selection from measured, placement-specific evidence."""

from dataclasses import dataclass
from pathlib import Path
from statistics import median
import math
import os
import platform


@dataclass(frozen=True)
class Cache:
    level: int
    capacity: int
    line: int
    ways: int
    sets: int
    shared: str


@dataclass(frozen=True)
class Core:
    cpu: int
    socket: int
    core: int
    siblings: str
    caches: tuple[Cache, ...]


def topology():
    """Read the guest's actual data-cache geometry. Incomplete data disables tuning."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return ()
    try:
        chips = []
        allowed = sorted(os.sched_getaffinity(0))
        for cpu in allowed:
            root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
            caches = []
            for entry in sorted((root / "cache").glob("index*")):
                if (entry / "type").read_text().strip() not in ("Data", "Unified"):
                    continue
                size = (entry / "size").read_text().strip()
                if size[-1:] not in ("K", "M"):
                    return ()
                cache = Cache(
                    int((entry / "level").read_text()),
                    int(size[:-1]) * (1024 if size[-1] == "K" else 1048576),
                    int((entry / "coherency_line_size").read_text()),
                    int((entry / "ways_of_associativity").read_text()),
                    int((entry / "number_of_sets").read_text()),
                    (entry / "shared_cpu_list").read_text().strip(),
                )
                if min(cache.capacity, cache.line, cache.ways, cache.sets) < 1 or not cache.shared:
                    return ()
                caches.append(cache)
            if not {1, 2}.issubset({c.level for c in caches}):
                return ()
            p = root / "topology"
            chips.append(
                Core(
                    cpu,
                    int((p / "physical_package_id").read_text()),
                    int((p / "core_id").read_text()),
                    (p / "thread_siblings_list").read_text().strip(),
                    tuple(caches),
                )
            )
        if sorted(os.sched_getaffinity(0)) != allowed:
            return ()
        return tuple(chips)
    except (ValueError, OSError, AttributeError):
        return ()


def place(cores):
    """Propose a separate physical core and L2 group on the same socket."""
    if not cores:
        return ()
    first = cores[0]

    def group(core):
        return next((c.shared for c in core.caches if c.level == 2), None)

    for c in cores[1:]:
        if (
            first.socket == c.socket
            and first.core != c.core
            and first.siblings
            and c.siblings
            and first.siblings != c.siblings
            and group(c)
            and group(first)
            and group(c) != group(first)
        ):
            return (first.cpu, c.cpu)
    return ()


def footprint(tier, k, ldx, cache):
    """Upper bound for one input panel, two B strips and the output tile.

    Stride coverage models simple cache-set indexing only for whole lines.
    It is a layout diagnostic, never a substitute for timings or an LLC map.
    """
    if (
        type(tier) is not int
        or tier not in (1, 2, 3)
        or any(type(d) is not int or d <= 0 for d in (k, ldx))
        or not 1 <= k <= 448
        or min(cache.sets, cache.line, cache.capacity, cache.ways) < 1
    ):
        raise ValueError("tile geometry")
    m, n = ((6, 16), (8, 32), (12, 32))[tier - 1]
    panel = 4 * ((m + n) * k + m * n)
    stride = ldx * 4
    sets = (
        cache.sets // math.gcd(cache.sets, stride // cache.line)
        if stride % cache.line == 0
        else None
    )
    return dict(
        rows=m,
        columns=n,
        bytes=panel,
        capacity_fraction=panel / cache.capacity,
        row_start_sets=sets,
        vector_accumulators=2 * m,
    )


@dataclass(frozen=True)
class Identity:
    """A measurement is usable only within this complete execution context."""

    operation: str
    shape: tuple[int, ...]
    tier: int
    binary: str
    compiler: str
    signature: str
    workers: tuple[int, ...]
    quota: str
    cores: tuple[Core, ...]
    packing: str
    precision: str


def choose(identity, current, reference, trial, *, identical):
    """Fail closed. Retain the existing path when uncertain or numerically changed."""
    if (
        not isinstance(identity, Identity)
        or identity != current
        or not isinstance(current, Identity)
        or identical is not True
        or type(identity.tier) is not int
        or type(current.tier) is not int
        or not all(
            (
                identity.operation,
                identity.shape,
                identity.compiler,
                identity.binary,
                identity.signature,
                identity.quota,
                identity.packing,
            )
        )
        or identity.precision != "fp32"
        or identity.tier not in (1, 2, 3)
        or not identity.signature.startswith("GenuineIntel/")
        or any(type(x) is not int or x <= 0 for x in identity.shape)
        or not identity.workers
        or identity.workers != place(identity.cores)
        or len(reference) < 9
        or len(reference) != len(trial)
        or any(type(v) is not int or v <= 0 for series in (reference, trial) for v in series)
    ):
        return 0
    wins = sum(a > b for a, b in zip(reference, trial, strict=True))
    return (
        identity.tier
        if wins * 4 >= 3 * len(trial) and median(trial) < 0.97 * median(reference)
        else 0
    )
