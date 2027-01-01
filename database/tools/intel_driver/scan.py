"""Bounded adapter for a trusted, explicitly loaded CPU kernel.

The service owns the library and constructs the batch from live admission.
Calls borrow the immutable native-endian code buffers, never a persisted
address. Only row IDs and transient equality classes are packed here.
"""

import ctypes as ct
import json
import os
import subprocess
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path

TIERS = {"scalar": 1, "avx2": 2, "vl": 4, "zmm": 8, "vnni": 16}
TILES = (16, 32)
WIDTH = 128
NONE = 2**32 - 1


class _Hit(ct.Structure):
    _fields_ = [
        ("cost", ct.c_uint64 * 3),
        ("row", ct.c_uint32 * 3),
        ("selected", ct.c_uint32),
        ("conflict", ct.c_uint32),
    ]


_P = ct.POINTER(ct.c_uint32)
_Entry = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_char_p,
    ct.c_char_p,
    ct.c_size_t,
    _P,
    _P,
    _P,
    ct.c_size_t,
    ct.c_char_p,
    _P,
    ct.c_size_t,
    ct.c_size_t,
    ct.POINTER(_Hit),
)


def runtime_unit():
    """Read the same standalone hosted library as the canonical CMake build."""
    runtime = Path(__file__).resolve().parents[3] / "runtime"
    manifest = json.loads((runtime / "manifest.json").read_text(encoding="utf-8"))
    unit = manifest["libraries"]["bcir_intel_q15"]
    if unit["class"] != "hosted_tool" or unit.get("libraries") or unit.get("link"):
        raise ValueError("expected a standalone hosted Q15 library")
    return [runtime / "c" / name for name in unit["sources"]], manifest


def build(directory, *, compiler="cc", scalar=False):
    """For development or packaging only. Use a private output directory."""
    if sys.platform != "linux":
        raise OSError("the optional native build currently targets Linux")
    output = Path(directory) / ("scalar.so" if scalar else "q15.so")
    from bcir.toolchain import unit_options

    sources, manifest = runtime_unit()
    flags = unit_options([p.name for p in sources], compiler, manifest)
    if scalar:
        flags.append("-DINTEL_SCALAR_ONLY")
    subprocess.run(
        [
            compiler,
            "-std=c11",
            *flags,
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            *sources,
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


@dataclass(frozen=True)
class Ranking:
    matches: tuple[tuple[int, int], ...]
    selected: int | None
    conflict: bool


class Library:
    """Resolve available variants once. Never load an untrusted library."""

    def __init__(self, path):
        self._library = ct.CDLL(os.fspath(Path(path).resolve()))
        resolve = self._library.bcir_intel_resolve
        resolve.argtypes = (ct.c_uint,)
        resolve.restype = ct.c_void_p
        self.entries = {name: _Entry(ptr) for name, n in TIERS.items() if (ptr := resolve(n))}
        if "scalar" not in self.entries or array("h").itemsize != 2:
            raise OSError("unsupported host")


def _ids(seq):
    if any(type(i) is not int or not 0 <= i < NONE for i in seq):
        raise ValueError("expected bounded integer IDs")
    return (ct.c_uint32 * max(1, len(seq)))(*seq)


class Batch:
    """Private service batch of up to eight hybrid queries, fixed top three."""

    def __init__(self, dense, structured, rows, keys, values, queries, targets):
        if (
            type(dense) is not bytes
            or type(structured) is not bytes
            or len(dense) != len(structured)
            or len(dense) % (2 * WIDTH)
        ):
            raise ValueError("invalid immutable spaces")
        n = len(dense) // (2 * WIDTH)
        if n > NONE or len(rows) > n or len(rows) != len(keys) or len(rows) != len(values):
            raise ValueError("invalid row shape")
        if not 1 <= len(queries) <= 8 or len(targets) != len(queries):
            raise ValueError("invalid query count")
        if any(
            type(v) is not tuple
            or len(v) != 2 * WIDTH
            or any(type(j) is not int or not -32767 <= j <= 32767 for j in v)
            for v in queries
        ):
            raise ValueError("invalid Q15 vector")
        packed = array("h", (x for v in queries for x in v)).tobytes()
        self._args = (
            dense,
            structured,
            n,
            _ids(rows),
            _ids(keys),
            _ids(values),
            len(rows),
            packed,
            _ids(targets),
            len(targets),
        )
        self.count = len(targets)
        self.k = min(3, len(rows))

    def bind(self, lib, tier, tile):
        if type(tile) is not int or tile not in TILES or tier not in lib.entries:
            raise ValueError("unavailable kernel or tile")
        kernel = lib.entries[tier]
        out = (_Hit * self.count)()
        args = (*self._args, tile, out)

        def execute():
            if kernel(*args):
                raise ValueError("invalid admitted rows or equality classes")
            return out

        return execute

    def run(self, lib, tier, tile):
        return tuple(
            Ranking(
                tuple((h.row[i], h.cost[i]) for i in range(self.k)),
                None if h.selected == NONE else h.selected,
                bool(h.conflict),
            )
            for h in self.bind(lib, tier, tile)()
        )


def calibrate(library, samples, *, repeats=16):
    """Select once per immutable library/workload, using independent references.

    samples contains (Batch, oracle rankings) pairs made by the service from
    open inputs. Charge only the loop over prepacked batches. Never silently
    drop disagreement on a supported variant.
    """
    from statistics import median
    from time import perf_counter_ns

    samples = tuple(samples)
    if not samples or type(repeats) is not int or repeats < 1:
        raise ValueError("empty calibration")
    variants = [(tier, tile) for tier in library.entries for tile in TILES]
    tasks = {}
    times = {v: [] for v in variants}
    for v in variants:
        for job, reference in samples:
            if job.run(library, *v) != reference:
                raise ValueError("native parity failure")
        tasks[v] = [job.bind(library, *v) for job, _ in samples]
    for i in range(7):
        for v in variants[i:] + variants[:i]:
            start = perf_counter_ns()
            for _ in range(repeats):
                for execute in tasks[v]:
                    execute()
            times[v].append(perf_counter_ns() - start)
    winner = min(variants, key=lambda v: median(times[v]))
    return winner, times
