"""Local experiments on public inputs only. See README.md for the source register."""

import ctypes as ct
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

from .. import placement
from .ham import _geometry

RUNTIME = Path(__file__).resolve().parents[4] / "runtime"
BLOCKS = ((1, 1), (6, 16), (8, 32), (12, 32))


def build(directory, operation, *, compiler="cc", unroll=0, scalar=False):
    """Compile a trusted runtime unit. Keep architecture flags local to C functions."""
    from bcir.toolchain import unit_options

    if sys.platform != "linux":
        raise OSError("optional Linux build")
    if type(unroll) is not int or unroll not in (0, 1, 2, 4, 8):
        raise ValueError("invalid unroll factor")
    define = {"projection": "BCIR_PROJECT_UNROLL", "q15": "BCIR_Q15_UNROLL"}[operation]
    unit = "bcir_intel_" + operation
    manifest = json.loads((RUNTIME / "manifest.json").read_bytes())
    info = manifest["libraries"][unit]
    names = info["sources"]
    if info["class"] != "hosted_tool" or info.get("libraries") or names != [unit + ".c"]:
        raise ValueError("expected a standalone hosted unit")
    flags = unit_options(names, compiler, manifest)
    if unroll:
        flags.append(f"-D{define}={unroll}")
    if scalar:
        flags.append("-DINTEL_SCALAR_ONLY")
    target = Path(directory) / f"{operation}-{unroll}-{'scalar' if scalar else 'host'}.so"
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-fPIC",
            "-shared",
            *flags,
            RUNTIME / "c" / names[0],
            *("-l" + item for item in info.get("link", ())),
            "-o",
            target,
        ],
        check=True,
    )
    return target


class Projection:
    """Explicit library and caller-owned float buffers. The last strip is padded."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        lib = self.library = ct.CDLL(str(self.path))
        lib.bcir_projection_tiers.argtypes = ()
        bits = lib.bcir_projection_tiers()
        self.tiers = tuple(i for i in range(len(BLOCKS)) if bits & (1 << i))
        fn = self.project = lib.bcir_project
        fn.restype = ct.c_int
        fn.argtypes = (ct.c_uint, *(ct.c_size_t,) * 3, *(ct.c_void_p, ct.c_size_t) * 3)

    def bind(self, tier, shape, x, packed, out):
        m, k, n = shape
        if (
            type(tier) is not int
            or tier not in self.tiers
            or any(type(d) is not int or not 0 < d <= sys.maxsize for d in shape)
            or k > 448
        ):
            raise ValueError("unsupported projection")
        args = []
        ranges = []
        for data, count in zip(
            (x, packed, out), (m * k, ((n + 15) // 16) * k * 16, m * n), strict=True
        ):
            buf = memoryview(data)
            if (
                not buf.c_contiguous
                or buf.readonly
                or buf.itemsize != 4
                or buf.format not in ("f", "=f", "@f")
                or buf.nbytes != 4 * count
            ):
                raise ValueError("expected a contiguous native float32 workspace")
            view = (ct.c_float * count).from_buffer(buf)
            addr = ct.addressof(view)
            if addr % ct.alignment(ct.c_float) or any(
                addr < end and addr + buf.nbytes > start for start, end in ranges
            ):
                raise ValueError("misaligned or overlapping workspace")
            ranges.append((addr, addr + buf.nbytes))
            args.extend((view, count))

        def run():
            if self.project(tier, m, k, n, *args):
                raise ValueError("projection refused")

        return run


@dataclass(frozen=True)
class Scope:
    host: placement.Host
    compiler: str
    binaries: tuple
    operation: str
    shape: tuple
    workers: int
    l1: int
    l2: int

    @classmethod
    def current(cls, operation, shape, paths, workers=1, compiler="cc"):
        host = placement.probe()
        if host is None or workers not in (1, 2) or workers > len(host.allowed):
            return None
        try:
            ((l1, l2, _),) = {_geometry(cpu) for cpu in host.allowed}
            ident = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
            builds = tuple(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths)
            return cls(host, ident, builds, operation, tuple(shape), workers, l1, l2)
        except (OSError, ValueError, IndexError, KeyError, subprocess.CalledProcessError):
            return None

    @property
    def family(self):
        return {"63": "Haswell-EP", "207": "Emerald Rapids"}.get(
            self.host.signature.split("/")[2] if self.host.signature.count("/") == 3 else "",
            "unclassified Intel",
        )

    def candidates(self, tiers):
        """Screen register tiles using a soft working-set budget. No residency claim."""
        m, k, n = self.shape
        options = [0]
        if not {"avx2", "fma"}.issubset(self.host.flags):
            return tuple(options)
        for tier in tiers:
            if tier in (2, 3) and "avx512f" not in self.host.flags:
                continue
            mr, nr = BLOCKS[tier]
            if not tier or m // self.workers < mr or n < nr:
                continue
            strip = (mr + nr) * k * 4
            # Stream through L1 within a bounded L2 slice per worker.
            if (
                strip <= self.l2 // (2 * self.workers)
                and (mr + nr) * min(64, k) * 4 <= self.l1 // 2
            ):
                options.append(tier)
        return tuple(options)


@dataclass(frozen=True)
class Choice:
    scope: Scope
    winner: object
    fallback: object

    def resolve(self, scope):
        return self.winner if scope is not None and self.scope == scope else self.fallback


def race(scope, callbacks, reference, fallback, *, rounds=9, repeats=1):
    """Callback pairs (run, readback). Require exact parity before and after timing."""
    if not scope or fallback not in callbacks or rounds < 5 or repeats < 1:
        raise ValueError("incomplete calibration")
    for run, read in callbacks.values():
        run()
        if read() != reference:
            raise ValueError("preflight parity")
    times = {key: [] for key in callbacks}
    rng = random.Random(719)
    for _ in range(rounds):
        keys = list(callbacks)
        rng.shuffle(keys)
        for key in keys:
            run, read = callbacks[key]
            start = perf_counter_ns()
            for _ in range(repeats):
                run()
            times[key].append(perf_counter_ns() - start)
            if read() != reference:
                raise ValueError("calibration drift")
    fastest = min(times, key=lambda key: statistics.median(times[key]))
    wins = sum(a < b for a, b in zip(times[fastest], times[fallback], strict=True))
    if wins < math.ceil(0.75 * rounds) or statistics.median(
        times[fastest]
    ) >= 0.97 * statistics.median(times[fallback]):
        fastest = fallback
    return Choice(scope, fastest, fallback), times
