"""Measure an opt-in two-worker placement before creating a native pool.

The calling thread owns calibration and the lifetime of each short-lived
pool. Other threads and existing pools are never rebound. No privileged
settings are changed. An empty choice means to keep the original mask.
"""

import os
import platform
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Host:
    signature: str
    flags: tuple[str, ...]
    allowed: tuple[int, ...]
    l2: tuple[str, ...]
    quota: str

    def candidates(self):
        if len(self.allowed) < 3 or len(self.allowed) != len(self.l2) or not all(self.l2):
            return ()
        if self.l2[0] != self.l2[1]:
            return ()
        for cpu, cache in zip(self.allowed[2:], self.l2[2:], strict=True):
            if cache != self.l2[0]:
                return self.allowed[:2], (self.allowed[0], cpu)
        return ()


def _l2(cpu):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
    for item in root.glob("index*"):
        if (item / "level").read_text().strip() == "2" and (item / "type").read_text().strip() in (
            "Data",
            "Unified",
        ):
            return (item / "shared_cpu_list").read_text().strip()
    return ""


def probe():
    """Return None on an unsupported host or incomplete container topology."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return None
    try:
        allowed = tuple(sorted(os.sched_getaffinity(0)))
        cpu = dict(
            (k.strip(), v.strip())
            for k, v in (
                line.split(":", 1)
                for line in Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0].splitlines()
                if ":" in line
            )
        )
        if cpu["vendor_id"] != "GenuineIntel":
            return None
        quota = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        limit, period = quota.split()
        if limit != "max" and int(limit) < 2 * int(period):
            return None
        return Host(
            "/".join(cpu[k] for k in ("vendor_id", "cpu family", "model", "stepping")),
            tuple(
                sorted(
                    set(cpu["flags"].split())
                    & {"avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_vnni"}
                )
            ),
            allowed,
            tuple(map(_l2, allowed)),
            quota,
        )
    except (AttributeError, OSError, KeyError, ValueError):
        return None


@contextmanager
def _mask(pair):
    before = os.sched_getaffinity(0)
    if not set(pair).issubset(before):
        raise ValueError("placement outside current affinity")
    try:
        os.sched_setaffinity(0, pair)
        if os.sched_getaffinity(0) != set(pair):
            raise OSError("affinity request was only partially applied")
        yield
    finally:
        os.sched_setaffinity(0, before)


@dataclass(frozen=True)
class Decision:
    operation: str
    host: Host | None
    pair: tuple[int, ...] = ()
    times: tuple[tuple[int, int], ...] = ()

    @contextmanager
    def activate(self):
        """Create and fully dispose of the pool inside this scope."""
        if (
            self.pair
            and self.host is not None
            and self.host == probe()
            and self.pair in self.host.candidates()
        ):
            with _mask(self.pair):
                yield self.pair
        else:
            yield ()


def stable_gain(times):
    # A timing outlier or a near tie cannot enable a different placement.
    return (
        len(times) >= 4
        and 4 * sum(a > b for a, b in times) >= 3 * len(times)
        and median(a / b for a, b in times) >= 1.05
    )


class Scheduler:
    """One process-local cache. Include shape and worker binary in operation."""

    def __init__(self):
        self._cache = {}

    def select(self, operation, trial):
        """trial(i) returns (positive elapsed ns, deterministic result bytes).

        It must build a fresh pool after entry and close it before returning.
        A parity failure is a hard error. It never populates the cache.
        """
        if type(operation) is not str or not operation:
            raise ValueError("missing workload identity")
        host = probe()
        pairs = host.candidates() if host else ()
        if not pairs:
            return Decision(operation, host)
        key = (host, operation)
        if key not in self._cache:
            times = []
            for i in range(4):
                results = {}
                for pair in pairs[:: 1 if i % 2 == 0 else -1]:
                    with _mask(pair):
                        ns, signature = trial(i)
                    if (
                        type(ns) is not int
                        or ns <= 0
                        or type(signature) is not bytes
                        or not signature
                    ):
                        raise ValueError("invalid calibration sample")
                    results[pair] = (ns, signature)
                (a, left), (b, right) = (results[p] for p in pairs)
                if left != right:
                    raise ValueError("placement changed output")
                times.append((a, b))
            winner = pairs[1] if stable_gain(times) else ()
            self._cache[key] = Decision(operation, host, winner, tuple(times))
        return self._cache[key]
