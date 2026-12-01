"""PORT-6: the hosted C++ solver library's joint schedule x memory optimum (`kbcir.joint`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3): `runtime/cpp/bcir_joint.cpp`
behind `bcir_joint.h` is G28's region -- the instance's laws, the parent's pipeline (`sequential_plan`: the list
schedule, then the exact layout over its lifetimes) and the region as one finite-domain model (`joint_model`) solved
from that seed (`joint_optimum`) -- composed from the library's own solvers: `bcir_sm_exact` (`kbcir.static_memory`)
and `bcir_csp_solve` (`kbcir.csp`).

What holds it here:

- **Parity on a module's region.** The oracle tests' one-phase module made a region (`joint_instance`): its claims the
  tasks, their hazards the edges, its resources the values at their byte sizes -- every plan the oracle's.
- **Parity on the oracle tests' regions.** The region where scheduling first loses and its time-heavy twin, and 200
  generated regions (`joint_fixtures.random_region`): the sequential plan and the optimum at the default budget and
  at budgets that stop the search -- every start, every offset, the bound and the nodes.
- **Parity on what the oracle refuses.** A duration, a size or the domains below 1, a weight below 0, a task touching a
  value with no size, a task waiting for itself, for no task, or for a later one.
- **The facade's contracts** run in `test_joint` itself: the hand-derived region, every refusal, every plan checked
  against the plan's definition, the joint never worse than the parent, the budget's stops, determinism, and every
  allocation refused in turn, the composed solvers' included.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

from bcir.kbcir.joint import JointError, JointInstance, joint_optimum, sequential_plan
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_joint's closure in runtime/manifest.json
_SOURCES = ("test_joint.cpp", "bcir_joint.cpp", "bcir_static_memory.cpp", "bcir_csp.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers


def _build(tmp: str) -> str | None:
    """`test_joint` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_joint" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_joint did not build: {exc}") from exc
    assert built.returncode == 0, f"test_joint did not build:\n{built.stderr[-3000:]}"
    return exe


# A case: (durations, touches, preds, sizes, domains, weights, query); a query is `sequential` or `optimum B`. The
# region is given as the oracle's JointInstance takes it, so a malformed one is the oracle's refusal.


def case_text(durations, touches, preds, sizes, domains, weights, query) -> str:
    out = ["case"]
    for t, d in durations.items():
        tv, pv = touches.get(t, ()), preds.get(t, ())
        out.append(
            " ".join(
                ["task", str(t), str(d), str(len(tv)), *map(str, tv), str(len(pv)), *map(str, pv)]
            )
        )
    out += [f"value {v} {s}" for v, s in sizes.items()]
    out += [f"region {domains} {weights[0]} {weights[1]}", query, "end"]
    return "\n".join(out) + "\n"


def _plan_text(p) -> str:
    head = f"plan {p.makespan} {p.extent} {p.objective} {p.lower_bound} {p.stop_reason} {p.nodes} |"
    starts = "".join(f" {t}:{s}" for t, s in sorted(p.starts.items()))
    offsets = "".join(f" {v}:{o}" for v, o in sorted(p.offsets.items()))
    return head + starts + " |" + offsets + "\n"


def oracle_text(durations, touches, preds, sizes, domains, weights, query) -> str:
    """The oracle's plan, or its refusal, in the driver's words."""
    try:
        inst = JointInstance(durations, touches, preds, sizes, domains, weights)
        if query == "sequential":
            return _plan_text(sequential_plan(inst))
        return _plan_text(joint_optimum(inst, int(query.split()[1])))
    except (JointError, KeyError):  # a task waiting for a later one: the list schedule's KeyError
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
        assert g == w, (k, cases[k], g, w)
    assert len(got) == len(want), (len(got), len(want))
    return got


QUERIES = ("sequential", "optimum 200000", "optimum 0", "optimum 3", "optimum 40")


def _cases_of(inst: JointInstance) -> list:
    region = (inst.durations, inst.touches, inst.preds, inst.sizes, inst.domains, inst.weights)
    return [(*region, q) for q in QUERIES]


def _module_region() -> JointInstance:
    """The oracle tests' one-phase module, made a region (`test_csp.test_a_one_phase_module_is_a_joint_instance`)."""
    from bcir.kbcir.joint import joint_instance
    from bcir.model import Claim, Domain, Lane, Module, Opcode, Phase, Resource, StrideClass

    m = Module(name="joint")
    for rid in (1, 2, 3, 4):
        m.add_resource(Resource(rid=rid, domain=Domain.RAM, shape=(16,)))

    def claim(cid, rd, wr):
        return Claim(cid, Opcode.ADD, Lane.U, StrideClass.UNIT, 16, rd=rd, wr=wr, op="vector.add")

    m.add_phase(
        Phase(0, claims=[claim(1, (1, 1), (2,)), claim(2, (3, 3), (4,)), claim(3, (2, 4), (1,))])
    )
    return joint_instance(m, {1: 2, 2: 2, 3: 1}, domains=2)


def _region_cases() -> list:
    from bcir.tests.joint_fixtures import random_region

    cases = _cases_of(_module_region())
    for wt in (1, 9):  # the region where scheduling first loses, and its time-heavy twin
        loses = JointInstance({1: 1, 2: 1}, {1: (10,), 2: (11,)}, {}, {10: 4, 11: 4}, 2, (wt, 1))
        cases += _cases_of(loses)
    for seed in range(200):
        cases += _cases_of(random_region(seed))
    # a free window whose end is a full instant: two tasks wait for a long one and start together, and the list
    # schedule places a third in the gap before them
    gap = JointInstance(
        {1: 4, 2: 1, 3: 1, 4: 1, 5: 3},
        {t: (10 + t,) for t in range(1, 6)},
        {3: (1,), 4: (1,)},
        {10 + t: 1 for t in range(1, 6)},
        2,
        (1, 1),
    )
    cases += _cases_of(gap)
    # a value no task touches, its id below the touched ones: every offset under its own value's id
    cases += _cases_of(
        JointInstance(
            {1: 2, 2: 1}, {1: (10,), 2: (12,)}, {}, {9: 2, 10: 3, 11: 4, 12: 5}, 1, (2, 1)
        )
    )
    return cases


def _refused_cases() -> list:
    good = ({1: 1, 2: 1}, {1: (10,), 2: (11,)}, {}, {10: 4, 11: 4}, 2, (1, 1))
    bad = [
        ({1: 0, 2: 1}, *good[1:]),
        (good[0], good[1], good[2], {10: 0, 11: 4}, *good[4:]),
        (good[0], {1: (99,), 2: (11,)}, *good[2:]),
        (good[0], good[1], {1: (1,)}, *good[3:]),
        (good[0], good[1], {1: (7,)}, *good[3:]),
        (good[0], good[1], {1: (2,)}, *good[3:]),  # a task waiting for a later one
        (*good[:4], 0, good[5]),
        (*good[:5], (1, -1)),
        (*good[:5], (-2, 1)),
        # the oracle tests' own malformed regions
        ({1: 0}, {}, {}, {}, 1, (1, 1)),
        ({1: 1}, {1: (5,)}, {}, {}, 1, (1, 1)),
        ({1: 1}, {}, {1: (1,)}, {}, 1, (1, 1)),
        ({1: 1}, {}, {}, {}, 0, (1, 1)),
    ]
    cases = [(*region, q) for region in bad for q in ("sequential", "optimum 100")]
    # what the oracle takes: no value touched, a value no task touches, no task at all
    for region in (
        ({1: 2}, {}, {}, {}, 1, (1, 1)),
        ({1: 2, 2: 1}, {1: (10,)}, {}, {10: 3, 11: 5}, 1, (2, 1)),
        ({}, {}, {}, {}, 1, (1, 1)),
    ):
        cases += [(*region, q) for q in QUERIES]
    return cases


def test_the_cpp_joint_is_the_oracles_on_the_oracle_tests_regions():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _region_cases())
        assert sum(" optimal " in line for line in got) > 200
        assert sum(" budget " in line for line in got) > 200
        # the joint optimum strictly better than the parent's pipeline on some regions
        better = 0
        for k in range(0, len(got), len(QUERIES)):
            parent, joint = got[k].split()[3], got[k + 1].split()[3]
            better += int(joint) < int(parent)
        assert better >= 10, better


def test_the_cpp_joint_refuses_what_the_oracle_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _refused_cases())
        assert got.count("error invalid\n") == 26


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_joint: OK", run.stdout
