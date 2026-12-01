"""PORT-6: the hosted C++ solver library's data-movement bounds (`kbcir.io_bounds`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3): `runtime/cpp/bcir_io_bounds.cpp`
behind `bcir_io_bounds.h` is G25's red-blue pebble bound (`pebble_bound`), the exact optimum it is held to
(`optimal_io`) and the hierarchical roofline (`roofline_bound`), over the arena and the error convention PORT-5 laid
down (`bcir_solver.hpp`).

What holds it here:

- **Parity on real orders.** The native decoder's training step (`native_program`, every program of its plan corpus)
  at capacities from its largest working set to all of its bytes, and one short of the working set, bounded and
  rooflined over two and three levels: the oracle and `test_io_bounds FILE` print one text.
- **Parity on the oracle tests' own orders.** Every instance `test_io_bounds.py` generates, bounded, solved exactly
  and rooflined, with the hand-derived sweep and pipeline.
- **Parity on what the oracle refuses.** Each order perturbed: a negative capacity, a size of 0, a resource with no
  size in a step or in the live-out set, a step over the capacity before or after one naming an unsized resource, the
  optimum over eleven resources, a zero peak or bandwidth, a hierarchy that shrinks below zero -- each the oracle's
  refusal, in its order; and the shapes it reads alike, a resource named twice in a step, negative rationals.
- **The facade's contracts** run in `test_io_bounds` itself: every refusal, the bound below the optimum, determinism,
  and every allocation of each entry point refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from fractions import Fraction

from bcir.kbcir.io_bounds import IoError, optimal_io, pebble_bound, roofline_bound
from bcir.tests.handoff_fixtures import cxx_compiler
from bcir.tests.test_io_bounds import SWEEP, generated

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_io_bounds's closure in runtime/manifest.json
_SOURCES = ("test_io_bounds.cpp", "bcir_io_bounds.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers


def _build(tmp: str) -> str | None:
    """`test_io_bounds` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_io_bounds" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_io_bounds did not build: {exc}") from exc
    assert built.returncode == 0, f"test_io_bounds did not build:\n{built.stderr[-3000:]}"
    return exe


# A case: (query, steps, sizes, live_out, args) -- `pebble` and `optimal` take (capacity,), `roofline` takes
# (work, peak, levels), each level (capacity, bandwidth); a resource is an integer.


def case_text(query, steps, sizes, live, args) -> str:
    out = ["case"]
    out += [f"size {rid} {size}" for rid, size in sizes.items()]
    for reads, writes in steps:
        out.append(
            " ".join(
                ["step", str(len(reads)), *map(str, reads), str(len(writes)), *map(str, writes)]
            )
        )
    if live:
        out.append(" ".join(["live", *map(str, live)]))
    if query == "roofline":
        work, peak, levels = args
        peak = Fraction(peak)
        out.append(f"roofline {work} {peak.numerator} {peak.denominator}")
        for capacity, bandwidth in levels:
            bandwidth = Fraction(bandwidth)
            out.append(f"level {capacity} {bandwidth.numerator} {bandwidth.denominator}")
    else:
        out.append(f"{query} {args[0]}")
    out.append("end")
    return "\n".join(out) + "\n"


def oracle_text(query, steps, sizes, live, args) -> str:
    """The oracle's answer, or its refusal, in the driver's words."""
    try:
        if query == "pebble":
            b = pebble_bound(steps, sizes, args[0], live)
            return f"bound {b.compulsory_loads} {b.compulsory_stores} {b.capacity_excess} {b.at_step} {b.total}\n"
        if query == "optimal":
            return f"optimal {optimal_io(steps, sizes, args[0], live)}\n"
        work, peak, levels = args
        bound, terms = roofline_bound(steps, sizes, work, peak, levels, live)
        parts = [bound, *(t for _name, t in terms)]
        return "roofline " + " ".join(f"{t.numerator}/{t.denominator}" for t in parts) + "\n"
    except IoError as exc:
        if "cannot run" in str(exc):
            return "error cannot-run\n"
        if "enumerates at most" in str(exc):
            return "error limit\n"
        return "error invalid\n"
    except ZeroDivisionError:  # a zero peak or bandwidth
        return "error invalid\n"


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(case_text(*c) for c in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    want = [oracle_text(*c) for c in cases]
    got = run.stdout.splitlines(keepends=True)
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, cases[k][0], g, w)
    assert len(got) == len(want), (len(got), len(want))
    return want


def _need(steps, sizes) -> int:
    return max((sum(sizes[r] for r in set(a) | set(b)) for a, b in steps), default=0)


def _real_cases() -> list:
    """The native decoder's training step, every program of the plan corpus: the order the C trainer runs."""
    from bcir.hosted.models.native_program import training_step_program
    from bcir.tests import native_decoder_fixtures as nf

    cases = []
    for spec, batch, time in nf.PLAN_CORPUS:
        program = training_step_program(spec, batch, time)
        steps, sizes, live = program.order(), program.sizes(), tuple(program.live_out)
        need, total = _need(steps, sizes), sum(sizes.values())
        for capacity in sorted(
            {need - 1, need, need + need // 3, 2 * need, 64 * 1024, total // 2, total}
        ):
            cases.append(("pebble", steps, sizes, live, (capacity,)))
        cases.append(("optimal", steps, sizes, live, (need,)))  # past the exact reference's limit
        work = program.work()
        for levels in (
            [(need, 10**6)],
            [(need, Fraction(10**7, 3)), (total, 10**6)],
            [(need + 1, 3 * 10**6), (need, Fraction(10**6, 7)), (total, Fraction(1, 2))],
        ):
            cases.append(("roofline", steps, sizes, live, (work, Fraction(10**9), levels)))
        cases.append(("roofline", steps, sizes, live, (work, Fraction(10**9, 3), [])))
    return cases


def _dense(seed: int, count: int) -> list:
    """Longer orders than the oracle test's, re-reading a few resources under the tightest capacity, so excesses (and
    the optimum's evictions) are the rule: up to seven resources, sixteen steps."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        nres = rng.randint(3, 7)
        sizes = {k: rng.randint(1, 6) for k in range(nres)}
        steps = []
        for _ in range(rng.randint(6, 16)):
            picked = rng.sample(range(nres), rng.randint(1, 2))
            reads = tuple(x for x in picked if rng.random() < 0.85)
            writes = tuple(x for x in picked if x not in reads or rng.random() < 0.2)
            steps.append((reads, writes))
        live = tuple(x for x in range(nres) if rng.random() < 0.3)
        out.append((steps, sizes, _need(steps, sizes) + rng.randint(0, 2), live))
    return out


def _instance_cases() -> list:
    """The oracle tests' generated instances and hand-derived ones, each bounded, solved and rooflined."""
    sweep_steps = [(tuple("abcd".index(r) for r in reads), ()) for reads, _ in SWEEP[0]]
    sweep = (sweep_steps, {k: 1 for k in range(4)}, SWEEP[2], ())
    pipe = ([((), (0,)), ((0,), (1,))], {0: 8, 1: 8}, 16, (1,))
    cases = []
    for steps, sizes, capacity, live in [*generated(), *_dense(7, 200), sweep, pipe]:
        # at the oracle test's capacity, and at the tightest one every step runs in
        for room in sorted({capacity, _need(steps, sizes)}):
            cases.append(("pebble", steps, sizes, live, (room,)))
            cases.append(("optimal", steps, sizes, live, (room,)))
    rng = random.Random(25)
    for steps, sizes, capacity, live in [*generated(60), *_dense(8, 60)]:
        levels = [(_need(steps, sizes), Fraction(rng.randint(1, 40), rng.randint(1, 9)))]
        for _ in range(rng.randint(0, 3)):
            levels.append((rng.randint(0, 20), Fraction(rng.randint(1, 50), rng.randint(1, 7))))
        peak = Fraction(rng.randint(1, 10**3), rng.randint(1, 10))
        cases.append(("roofline", steps, sizes, live, (rng.randint(0, 400), peak, levels)))
    return cases


def _refused_cases(seed: int, count: int) -> list:
    """Each generated order perturbed one way: what the oracle refuses, in its order, and what it reads alike."""
    rng = random.Random(seed)
    base = generated(count)
    cases = []
    for k, (steps, sizes, capacity, live) in enumerate(base):
        steps, sizes = [tuple(map(tuple, s)) for s in steps], dict(sizes)
        kind = k % 13
        query = ("pebble", "optimal")[k % 2]
        if kind == 0:
            capacity = -rng.randint(1, 5)
        elif kind == 1:
            sizes[rng.choice(sorted(sizes))] = -rng.randint(0, 3)
        elif kind == 2:  # a step naming a resource with no size
            i = rng.randrange(len(steps))
            reads, writes = steps[i]
            steps[i] = ((*reads, 99), writes) if rng.random() < 0.5 else (reads, (*writes, 99))
        elif kind == 3:
            live = (*live, 77)
        elif kind == 4:  # one short of the largest working set: some step cannot run
            capacity = _need(steps, sizes) - 1
        elif (
            kind == 5
        ):  # a step over the capacity, and one naming an unsized resource: another, or itself
            need = _need(steps, sizes)
            capacity = need - 1
            if rng.random() < 0.5:
                steps.insert(rng.randrange(len(steps) + 1), ((98,), ()))
            else:  # the first step over the capacity names one too: its resources are checked first
                i = next(
                    i for i, (a, b) in enumerate(steps) if sum(sizes[r] for r in {*a, *b}) == need
                )
                reads, writes = steps[i]
                steps[i] = ((*reads, 98), writes)
        elif kind == 6:  # the exact reference past its limit, which the bound has not
            for extra in range(11):
                sizes[20 + extra] = 1
                steps.append(((20 + extra,), ()))
        elif kind == 7:  # a resource named twice in a step's reads and in its writes
            i = rng.randrange(len(steps))
            reads, writes = steps[i]
            steps[i] = ((*reads, *reads), (*writes, *writes))
        elif kind == 8:  # large sizes, the sums still within the facade's range
            sizes = {r: s << rng.randint(40, 54) for r, s in sizes.items()}
            capacity = _need(steps, sizes) + rng.randint(0, 3) * min(sizes.values())
        elif kind == 9:  # no step at all
            steps = []
        query_args = (capacity,)
        if kind >= 10:  # the roofline's own refusals and signs
            query = "roofline"
            need = _need(steps, sizes)
            peak = Fraction(rng.choice((0, -3, 5, 7)), rng.choice((1, -2, 3)))
            levels = [
                (
                    need + rng.randint(0, 4),
                    Fraction(rng.choice((0, 2, -5, 9)), rng.choice((1, 4, -3))),
                )
            ]
            if kind == 11:
                levels.append(
                    (-need - rng.randint(5, 9), Fraction(1))
                )  # the hierarchy shrinks below zero
            if (
                kind == 12
            ):  # a level its order cannot run in, its bandwidth now and then zero: the bound refuses first
                levels = [(need - 1, Fraction(rng.choice((0, 1))))] + levels
            query_args = (rng.randint(-(10**6), 10**6), peak, levels)
        cases.append((query, steps, sizes, live, query_args))
    return cases


def test_the_cpp_bounds_are_the_oracles_on_the_native_training_step():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _real_cases()
        answers = _parity(exe, tmp, cases)
        assert len(cases) >= 70
        # not vacuous: real excesses, a step that cannot run, the reference's limit, and a roofline the traffic sets
        bounds = [a.split() for a in answers if a.startswith("bound ")]
        assert sum(int(b[3]) > 0 for b in bounds) >= 6 and "error cannot-run\n" in answers
        assert "error limit\n" in answers
        rooflines = [a.split() for a in answers if a.startswith("roofline ")]
        assert (
            sum(r[1] != r[2] for r in rooflines) >= 6
        )  # the bound is a boundary's, not the compute's


def test_the_cpp_bounds_are_the_oracles_on_the_oracle_tests_instances():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _instance_cases()
        answers = _parity(exe, tmp, cases)
        assert len(cases) >= 2 * 502 + 120
        # not vacuous: capacity excesses, and rooflines a boundary's traffic sets
        assert sum(a.startswith("bound ") and a.split()[3] != "0" for a in answers) >= 200
        rooflines = [a.split() for a in answers if a.startswith("roofline ")]
        assert sum(r[1] != r[2] for r in rooflines) >= 60


def test_the_cpp_bounds_refuse_what_the_oracle_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _refused_cases(seed=2026, count=1300)
        answers = _parity(exe, tmp, cases)
        for word in ("invalid", "cannot-run", "limit"):
            assert answers.count(f"error {word}\n") >= 40, word
        assert sum(a.startswith(("bound ", "optimal ", "roofline ")) for a in answers) >= 300


def test_the_cpp_contracts_hold():
    """test_io_bounds's own contracts: refusals, the bound below the optimum, determinism, every allocation refused."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0 and run.stdout.strip() == "test_io_bounds: OK", (
            run.stdout + run.stderr
        )
