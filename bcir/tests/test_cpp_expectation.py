"""PORT-6: the hosted C++ solver library's expected cost from branch probabilities (`kbcir.expectation`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3):
`runtime/cpp/bcir_expectation.cpp` behind `bcir_expectation.h` is G22's absorbing-chain expectation -- a
`MarkovProgram`'s laws, the states it can be trapped in, each transient state's expected visits by Gauss-Jordan
elimination over exact rationals, the mean they give -- and `loop_trips`, over the arena and the error convention
PORT-5 laid down (`bcir_solver.hpp`).

What holds it here:

- **Parity on the oracle tests' programs.** Every hand-derived program of the corpus, the generated acyclic programs the
  oracle holds to its semiring path sum, and the generated region trees unrolled into their control-flow graphs
  (`region_cfg`): the oracle and `test_expectation FILE` print one text, the mean and every state's visits.
- **Parity on loops and on what the oracle refuses.** Random programs with loops, nested loops and several exits;
  each perturbed one way -- a probability outside [0, 1] (on a state no one reaches too), mass that does not sum to 1,
  a negative cost, an edge out of the exit, a cycle with no way out, a way out taken with probability 0, an exit no
  one reaches -- each the oracle's refusal, the trapped states named in its order; and `loop_trips`, bounded and not.
- **The facade's contracts** run in `test_expectation` itself: the corpus's means, every refusal, capacity,
  determinism and every allocation refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from fractions import Fraction as F

from bcir.kbcir.expectation import (
    MarkovProgram,
    NonTerminating,
    ProbabilityError,
    expected_cost,
    expected_visits,
    loop_trips,
)
from bcir.tests import expectation_fixtures as fx
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_expectation's closure in runtime/manifest.json
_SOURCES = ("test_expectation.cpp", "bcir_expectation.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers


def _build(tmp: str) -> str | None:
    """`test_expectation` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_expectation" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_expectation did not build: {exc}") from exc
    assert built.returncode == 0, f"test_expectation did not build:\n{built.stderr[-3000:]}"
    return exe


# A case: ("expected", edges, entry, exit) -- edges {(src, dst): (probability, cost)} -- or ("trips", p, max_trips),
# max_trips None for none.


def case_text(case) -> str:
    out = ["case"]
    if case[0] == "trips":
        _q, p, bound = case
        p = F(p)
        out.append(f"trips {p.numerator} {p.denominator} {0 if bound is None else bound}")
    else:
        _q, edges, entry, exit_ = case
        for (src, dst), (p, cost) in edges.items():
            p = F(p)
            out.append(f"edge {src} {dst} {p.numerator} {p.denominator} {cost}")
        out += [f"entry {entry}", f"exit {exit_}", "expected"]
    out.append("end")
    return "\n".join(out) + "\n"


_INT64 = (1 << 63) - 1


def _fits(*values) -> bool:
    """Whether every rational's reduced parts are 64-bit integers: the facade refuses the rest (BCIR_EX_ERR_RANGE)."""
    return all(abs(v.numerator) <= _INT64 and v.denominator <= _INT64 for v in values)


def oracle_text(case) -> str:
    """The oracle's answer, or its refusal, in the driver's words -- and `error range` where that answer's parts leave
    64 bits, as do q^N's for a bounded loop (the facade computes the power first)."""
    try:
        if case[0] == "trips":
            t = loop_trips(case[1], case[2])
            q, bound = F(case[1]), case[2]
            power_fits = bound is None or q in (0, 1) or q.denominator**bound <= _INT64
            if not (_fits(t) and power_fits):
                return "error range\n"
            return f"trips {t.numerator}/{t.denominator}\n"
        _q, edges, entry, exit_ = case
        program = MarkovProgram(edges, entry, exit_)
        mean = expected_cost(program)
        visits = expected_visits(program)
    except NonTerminating as exc:
        return " ".join(["error nonterminating", *exc.trapped]) + "\n"
    except ProbabilityError:
        return "error probability\n"
    if not _fits(mean, *visits.values()):
        return "error range\n"
    parts = [f"mean {mean.numerator}/{mean.denominator}"]
    parts += [f"{s}:{v.numerator}/{v.denominator}" for s, v in visits.items()]
    return " ".join(parts) + "\n"


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(case_text(c) for c in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    want = [oracle_text(c) for c in cases]
    got = run.stdout.splitlines(keepends=True)
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, g, w)
    assert len(got) == len(want), (len(got), len(want))
    return want


def _dag(rng: random.Random) -> tuple:
    """An acyclic program as the oracle's semiring test draws one: each state's mass split over later states."""
    n = rng.randint(2, 9)
    edges = {}
    for u in range(n - 1):
        targets = sorted(rng.sample(range(u + 1, n), rng.randint(1, min(3, n - 1 - u))))
        cuts = sorted(rng.randint(0, 12) for _ in range(len(targets) - 1))
        weights = [b - a for a, b in zip([0] + cuts, cuts + [12])]
        for v, w in zip(targets, weights):
            edges[(str(u), str(v))] = (F(w, 12), rng.randint(0, 50))
    return ("expected", edges, "0", str(n - 1))


def _looping(rng: random.Random) -> tuple:
    """A program with loops: states 0..n-1 and the exit, each state's mass split over up to three successors (itself,
    an earlier state or the exit among them), so every state reaches the exit along its forward edge."""
    n = rng.randint(1, 7)
    names = [f"s{k}" for k in range(n)]
    edges = {}
    for k, name in enumerate(names):
        forward = names[k + 1] if k + 1 < n else "x"
        others = sorted({forward, *(rng.choice([*names, "x"]) for _ in range(rng.randint(0, 2)))})
        weights = {dst: rng.randint(1 if dst == forward else 0, 6) for dst in others}
        total = sum(weights.values())
        for dst in others:
            edges[(name, dst)] = (F(weights[dst], total), rng.randint(0, 40))
    return ("expected", edges, names[0], "x")


def _instance_cases() -> list:
    cases = [("expected", dict(p.edges), p.entry, p.exit) for _n, p, _m, _w in fx.corpus()]
    rng = random.Random(22)
    cases += [_dag(random.Random(s)) for s in range(200)]
    leaves, resources, target, theta = fx.planning_context()
    for seed in range(120):
        region = fx.random_region(random.Random(seed), leaves)
        program = fx.region_cfg(region, lambda leaf: 10 + 7 * leaves.index(leaf))
        cases.append(("expected", dict(program.edges), program.entry, program.exit))
    cases += [_looping(random.Random(1000 + s)) for s in range(300)]
    rng.shuffle(cases)
    return cases


def _refused_cases(seed: int, count: int) -> list:
    rng = random.Random(seed)
    cases = []
    for k in range(count):
        _q, edges, entry, exit_ = _looping(random.Random(seed + k))
        edges = dict(edges)
        keys = sorted(edges)
        key = rng.choice(keys)
        p, c = edges[key]
        kind = k % 11
        if kind == 0:  # a probability outside [0, 1]
            edges[key] = (rng.choice((F(3, 2), F(-1, 4), F(5))), c)
        elif kind == 1:  # mass that does not sum to 1
            edges[key] = (p + F(1, rng.choice((7, 9, 11))), c)
        elif kind == 2:  # a negative cost
            edges[key] = (p, -rng.randint(1, 5))
        elif kind == 3:  # an edge out of the exit
            edges[(exit_, key[0])] = (F(1), 0)
        elif kind == 4:  # a cycle with no way out: a state that only loops back
            edges = {k2: v for k2, v in edges.items() if k2[0] != key[0]}
            edges[(key[0], entry)] = (F(1), 1)
        elif kind == 5:  # a trap off the path: two states that hold each other
            edges = {k2: (v[0] / 2, v[1]) if k2[0] == key[0] else v for k2, v in edges.items()}
            edges[(key[0], "t1")] = (F(1, 2), 3)
            edges[("t1", "t2")] = (F(1), 1)
            edges[("t2", "t1")] = (F(1), 1)
        elif kind == 6:  # the entry is the exit
            exit_ = entry
            edges = {k2: v for k2, v in edges.items() if k2[0] != entry}
        elif kind == 7:
            # large costs and fine probabilities: the oracle's exact answer, or one past 64 bits
            edges = {k2: (v[0], v[1] * 10**9) for k2, v in edges.items()}
        elif kind == 9:
            # a probability outside [0, 1] on a state no one reaches: only the edges' law sees it
            edges[("u", key[1])] = (F(3, 2) if (k // 11) % 2 else F(-1, 4), 0)
        elif kind == 10:  # a trap whose one way out is taken with probability 0
            edges = {k2: v for k2, v in edges.items() if k2[0] != key[0]}
            edges[(key[0], key[0])] = (F(1), 1)
            edges[(key[0], exit_)] = (F(0), 2)
        cases.append(("expected", edges, entry, exit_))
    for _ in range(300):
        fine = F(rng.randint(0, 20), 20)
        p = rng.choice((F(0), F(1), F(1, 2), F(2, 3), F(999, 1000), fine, F(3, 2), F(-1, 3)))
        cases.append(("trips", p, rng.choice((None, 1, 2, 3, 7, 30, -1))))
    return cases


def test_the_cpp_expectation_is_the_oracles_on_the_oracle_tests_programs():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _instance_cases()
        answers = _parity(exe, tmp, cases)
        assert len(cases) == len(fx.CORPUS) + 200 + 120 + 300
        assert all(a.startswith("mean ") for a in answers)
        # means that are not integers
        assert sum(int(a.split()[1].split("/")[1]) > 1 for a in answers) >= 200


def test_the_cpp_expectation_refuses_what_the_oracle_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _refused_cases(seed=2026, count=900)
        answers = _parity(exe, tmp, cases)
        assert answers.count("error probability\n") >= 200
        assert sum(a.startswith("error nonterminating") for a in answers) >= 100
        assert sum(a.startswith(("mean ", "trips ")) for a in answers) >= 300


def test_the_cpp_contracts_hold():
    """test_expectation's own contracts: the corpus, refusals, capacity, determinism, every allocation refused."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0 and run.stdout.strip() == "test_expectation: OK", (
            run.stdout + run.stderr
        )
