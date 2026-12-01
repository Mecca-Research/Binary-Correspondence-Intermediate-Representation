"""PORT-6: the hosted C++ solver library's plan and certificate diff (`gem.diff`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3): `runtime/cpp/bcir_diff.cpp`
behind `bcir_diff.h` is `plan_diff`'s structured comparison of two plans under one scope -- each claim's move, its
re-selection and re-pricing, each resource's re-layout, the claims one plan alone places, and the makespans and lower
bounds -- over the arena and the error convention PORT-5 laid down (`bcir_solver.hpp`).

What holds it here:

- **Parity on real plans.** Pairs the planner makes -- the serial optimum against the scheduled sweep's
  (`optimize`, `optimize_scheduled`), as `ExecutionPlan`s and as `GemSchedule`s, each with the static-memory plan
  planned against it and the certificates of two budgets -- go to the oracle and to `test_diff FILE`, and the two
  print one text.
- **Parity on the shapes the planner does not make.** Random pairs: a claim placed twice in one plan, claims only one
  plan places, a plan beside a schedule, a resource laid out twice, rows on one side only, strings that differ, and
  values out to 2^62.
- **The facade's contracts** run in `test_diff` itself: every refusal, the bounds' sufficiency, determinism, and
  every allocation of a diff refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from types import SimpleNamespace

from bcir.gem.diff import plan_diff
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_diff's closure in runtime/manifest.json
_SOURCES = ("test_diff.cpp", "bcir_diff.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers
_EDGE = (1 << 62) - 1  # the facade's largest magnitude


def _build(tmp: str) -> str | None:
    """`test_diff` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_diff" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_diff did not build: {exc}") from exc
    assert built.returncode == 0, f"test_diff did not build:\n{built.stderr[-3000:]}"
    return exe


def _plan_text(plan) -> list[str]:
    """`plan` in `test_diff FILE`'s text: a plan's steps or a schedule's slots, as `plan_diff` reads either."""
    steps = getattr(plan, "steps", None)
    if steps is not None:
        lines = [f"plan {plan.makespan}"]
        lines += [
            f"step {s.claim_id} {s.stream} {s.start} {s.duration} {s.candidate} {s.width} {s.cost}"
            for s in steps
        ]
        return lines
    lines = [f"schedule {plan.makespan}"]
    lines += [
        f"step {s.claim_id} {s.domain} {s.start} {s.finish - s.start} - 0 0" for s in plan.slots
    ]
    return lines


def case_text(before, after, memory=None, certificates=None) -> str:
    """One case of `test_diff FILE`."""
    lines = ["case", *_plan_text(before), *_plan_text(after)]
    if memory is not None:
        for m in memory:
            lines.append("memory")
            if m is not None:
                lines += [f"row {r.rid} {r.bank} {r.offset} {r.size_bytes}" for r in m.allocations]
    if certificates is not None:
        lines.append(f"bounds {certificates[0].lower_bound} {certificates[1].lower_bound}")
    lines.append("end")
    return "\n".join(lines) + "\n"


def diff_text(diff) -> str:
    """The oracle's `PlanDiff` in the text `test_diff` prints."""
    lines = [
        f"moved {m.claim_id} {' '.join(map(str, m.before))} {' '.join(map(str, m.after))}"
        for m in diff.moved
    ]
    lines += [
        f"reselected {r.claim_id} {r.before[0]} {r.before[1]} {r.after[0]} {r.after[1]}"
        for r in diff.reselected
    ]
    lines += [f"repriced {r.claim_id} {r.before} {r.after}" for r in diff.repriced]
    lines += [
        f"relaid {r.rid} {' '.join(map(str, r.before))} {' '.join(map(str, r.after))}"
        for r in diff.relaid
    ]
    lines.append(" ".join(["added", *map(str, diff.added)]))
    lines.append(" ".join(["removed", *map(str, diff.removed)]))
    lines.append(f"makespan {diff.makespan[0]} {diff.makespan[1]} regret {diff.regret}")
    if diff.lower_bound is None:
        lines.append("bound none")
    else:
        lines.append(
            f"bound {diff.lower_bound[0]} {diff.lower_bound[1]} tightened {diff.bound_tightened}"
        )
    lines.append(f"empty {int(diff.empty)}")
    return "\n".join(lines) + "\n"


def _real_cases() -> list:
    """(before, after, memory, certificates) pairs the planner makes: the serial optimum against the scheduled sweep's,
    on random modules and the example programs, over two targets."""
    from dataclasses import replace

    from bcir.examples import PROGRAMS
    from bcir.gem.exact import certify_schedule
    from bcir.gem.execution_plan import plan_from_realization
    from bcir.gem.overlap import optimize_scheduled
    from bcir.gem.schedule import schedule_plan
    from bcir.kbcir import TARGETS, optimize
    from bcir.kbcir.cost import Theta
    from bcir.kbcir.static_memory import plan_static_memory
    from bcir.kbcir.weights import ENERGY, PERF
    from bcir.performance_audit import _AuditHardware
    from bcir.tests.sweep_fixtures import adoption_fixture, random_module

    modules = [adoption_fixture()] + [random_module(seed) for seed in range(10)]
    modules += [PROGRAMS[name]() for name in sorted(PROGRAMS)[:6]]
    cases = []
    for module in modules:
        for target, weights in (
            (replace(TARGETS["x86_avx2"], affinity_domains=2), ENERGY),
            (TARGETS["x86_avx512"], PERF),
        ):
            base = optimize(module, target, Theta.cool(), weights)
            swept, _price = optimize_scheduled(module, target, Theta.cool(), weights)
            plans = [plan_from_realization(module, r, target, "eft") for r in (base, swept)]
            schedules = [schedule_plan(module, r, target) for r in (base, swept)]
            banks = {rid: "ram" if rid % 3 else "scratch" for rid in module.resources}
            try:
                memory = [
                    plan_static_memory(module, banks, _AuditHardware(), schedule=p) for p in plans
                ]
            except ValueError:  # a module that touches no resource has no memory plan
                memory = None
            certs = [
                certify_schedule(module, base, target, Theta.cool(), weights, budget=b)
                for b in (1, 2000)
            ]
            cases.append((plans[0], plans[1], memory, certs))
            cases.append((schedules[0], schedules[1], None, None))
            cases.append((plans[0], schedules[1], None, certs))
            cases.append((plans[1], plans[1], memory and [memory[1], memory[1]], None))
    return cases


def _random_cases(seed: int, count: int) -> list:
    """Pairs of every shape `plan_diff` reads, the planner's or not."""
    rng = random.Random(seed)
    names = ("scalar", "vec8", "tile", "vec4")

    def value():
        return rng.choice(
            [0, 1, 7, rng.randint(-50, 50), _EDGE, -_EDGE, rng.randint(-_EDGE, _EDGE)]
        )

    def plan(claims):
        if rng.random() < 0.3:
            slots = []
            for c in claims:
                start = rng.randint(0, 40)
                slots.append(
                    SimpleNamespace(
                        claim_id=c,
                        domain=rng.randint(0, 3),
                        start=start,
                        finish=start + rng.randint(0, 9),
                    )
                )
            return SimpleNamespace(slots=slots, makespan=value())
        steps = [
            SimpleNamespace(
                claim_id=c,
                stream=rng.randint(0, 3),
                start=rng.randint(0, 40),
                duration=rng.randint(0, 9),
                candidate=rng.choice(names),
                width=rng.choice([1, 4, 8, 16]),
                cost=value(),
            )
            for c in claims
        ]
        return SimpleNamespace(steps=steps, makespan=value())

    def memory(rids):
        return SimpleNamespace(
            allocations=[
                SimpleNamespace(
                    rid=r,
                    bank=rng.choice(("ram", "L1", "L2")),
                    offset=rng.randint(0, 64),
                    size_bytes=rng.randint(1, 64),
                )
                for r in rids
            ]
        )

    cases = []
    for _ in range(count):
        pool = rng.sample(range(-5, 30), rng.randint(0, 12))
        first = [rng.choice(pool) for _ in range(rng.randint(0, 10))] if pool else []
        second = [rng.choice(pool) for _ in range(rng.randint(0, 10))] if pool else []
        before, after = plan(first), plan(second)
        if (
            rng.random() < 0.3
        ):  # the second plan the first with a few of its steps changed, one field each
            after = SimpleNamespace(**vars(before))
            if hasattr(before, "steps"):
                after.steps = [SimpleNamespace(**vars(s)) for s in before.steps]
                for s in after.steps:
                    if rng.random() < 0.3:
                        field = rng.choice(
                            ("start", "stream", "duration", "width", "candidate", "cost")
                        )
                        if field == "candidate":
                            s.candidate = rng.choice(names)
                        elif field == "width":
                            s.width = rng.choice([1, 4, 8, 16])
                        elif field == "cost":
                            s.cost = value()
                        else:
                            setattr(s, field, getattr(s, field) + 1)
            else:
                after.slots = [SimpleNamespace(**vars(s)) for s in before.slots]
                for s in after.slots:
                    if rng.random() < 0.3:
                        field = rng.choice(("start", "domain", "finish"))
                        setattr(s, field, getattr(s, field) + 1)
        mem = None
        if rng.random() < 0.6:
            rids = rng.sample(range(0, 20), rng.randint(0, 8))
            m0 = memory([rng.choice(rids) for _ in range(rng.randint(0, 8))] if rids else [])
            m1 = memory([rng.choice(rids) for _ in range(rng.randint(0, 8))] if rids else [])
            if (
                rng.random() < 0.5
            ):  # the second layout the first with a few rows changed, one field each
                m1 = SimpleNamespace(
                    allocations=[SimpleNamespace(**vars(a)) for a in m0.allocations]
                )
                for a in m1.allocations:
                    if rng.random() < 0.4:
                        field = rng.choice(("bank", "offset", "size_bytes"))
                        if field == "bank":
                            a.bank = rng.choice(("ram", "L1", "L2"))
                        else:
                            setattr(a, field, getattr(a, field) + 1)
            mem = [m0 if rng.random() < 0.9 else None, m1 if rng.random() < 0.9 else None]
        certs = None
        if rng.random() < 0.5:
            certs = [SimpleNamespace(lower_bound=value()), SimpleNamespace(lower_bound=value())]
        cases.append((before, after, mem, certs))
    return cases


def _parity(exe: str, tmp: str, cases: list) -> int:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(case_text(*c) for c in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    want = "".join(diff_text(plan_diff(b, a, memory=m, certificates=c)) for b, a, m, c in cases)
    got, want_lines = run.stdout.splitlines(), want.splitlines()
    for k, (g, w) in enumerate(zip(got, want_lines)):
        assert g == w, (k, g, w)
    assert len(got) == len(want_lines), (len(got), len(want_lines))
    return len(cases)


def test_the_cpp_diff_is_the_oracles_on_the_planners_plans():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _real_cases()
        assert _parity(exe, tmp, cases) == len(cases) >= 60
        diffs = [plan_diff(b, a, memory=m, certificates=c) for b, a, m, c in cases]
        # the corpus is not vacuous: real moves, re-selections, re-pricings and re-layouts, and identical pairs
        assert sum(len(d.moved) for d in diffs) and sum(len(d.reselected) for d in diffs)
        assert sum(len(d.repriced) for d in diffs) and sum(1 for d in diffs if d.empty)


def test_the_cpp_diff_is_the_oracles_on_every_shape_it_reads():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _random_cases(seed=2026, count=1500)
        assert _parity(exe, tmp, cases) == 1500
        diffs = [plan_diff(b, a, memory=m, certificates=c) for b, a, m, c in cases]
        for field in ("moved", "reselected", "repriced", "relaid", "added", "removed"):
            assert sum(len(getattr(d, field)) for d in diffs) > 50, field


def test_the_cpp_contracts_hold():
    """test_diff's own contracts: refusals, the bounds, determinism, every allocation refused in turn."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0 and run.stdout.strip() == "test_diff: OK", (
            run.stdout + run.stderr
        )
