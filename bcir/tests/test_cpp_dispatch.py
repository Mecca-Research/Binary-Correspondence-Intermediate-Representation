"""PORT-6: the hosted C++ solver library's dispatch law (`gem.dispatch`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3): `runtime/cpp/bcir_dispatch.cpp`
behind `bcir_dispatch.h` is G12's dispatch law (`dispatch`), G27's value of optimization (`priced_budget`,
`dispatch_by_value`, `_priced_out`) and the census law a learned ranker is held to (`ranked`), with the reasons the
oracle writes, character for character.

What holds it here:

- **Parity on the planner's own requests.** Every instance of the memory corpus the exact layout is proved on, priced
  from its first-fit layout's extent and bound, and every schedule of the six-job corpus, priced from the exact
  search's root (budget zero), at the values the oracle's value-law tests price them at and more, every class asked
  for: the oracle and `test_dispatch FILE` print one decision, its reason included. Over them the native law, like the
  oracle's, never grants a search more work than its gap repays.
- **Parity on the whole table.** Every region kind (and one outside the table), every class (and two outside it), the
  sizes at and around each kind's bounded size and the 64-bit edges, budgets, workloads and evidence counts, each
  well-formed or refused; random values and incumbents to the 64-bit edges, where the oracle's arithmetic passes 64
  bits; and `priced_budget` alone.
- **Parity on the census law.** The policy portfolio's census ranked, reordered, cut, grown, a member swapped or
  duplicated: the order, or the oracle's `CensusError` with the members it names.
- **The facade's contracts** run in `test_dispatch` itself: every cell and branch, the arithmetic against a reference of
  its own, the longest reason, a short buffer, every refusal, determinism, every allocation refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from fractions import Fraction

from bcir.gem.dispatch import (
    BOUNDED_SIZE,
    CensusError,
    DispatchRequest,
    OptimizationValue,
    _priced_out,
    dispatch,
    dispatch_by_value,
    priced_budget,
    ranked,
)
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_dispatch's closure in runtime/manifest.json
_SOURCES = ("test_dispatch.cpp", "bcir_dispatch.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers

I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)
KINDS = ("path", "schedule", "memory", "selection", "joint")
CLASSES = ("TMSAO-1", "TMSAO-2", "TMSAO-3", "TMSAO-4")


def _build(tmp: str) -> str | None:
    """`test_dispatch` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_dispatch" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_dispatch did not build: {exc}") from exc
    assert built.returncode == 0, f"test_dispatch did not build:\n{built.stderr[-3000:]}"
    return exe


# A case is a tuple: ("dispatch", request), ("value", request, incumbent, lower, executions, price),
# ("priced", requested, incumbent, lower, executions, price) or ("ranked", census, order or None); a request is
# (kind, size, class, budget, workload, evidence), each as the oracle takes it.


def _workload(w) -> str:
    return "-" if w is None else ("=" if w == "" else w)


def _request_text(r) -> str:
    kind, size, cls, budget, workload, evidence = r
    return f"{kind} {size} {cls} {budget} {_workload(workload)} {evidence}"


def _price_text(price) -> str:
    p = Fraction(price)
    return f"{p.numerator} {p.denominator}"


def case_text(case) -> str:
    op = case[0]
    if op == "dispatch":
        return f"dispatch {_request_text(case[1])}\n"
    if op == "value":
        _, r, incumbent, lower, executions, price = case
        return f"value {_request_text(r)} {incumbent} {lower} {executions} {_price_text(price)}\n"
    if op == "priced":
        _, requested, incumbent, lower, executions, price = case
        return f"priced {requested} {incumbent} {lower} {executions} {_price_text(price)}\n"
    _, census, order = case
    tail = "-" if order is None else " ".join([str(len(order)), *order])
    return " ".join(["ranked", str(len(census)), *census, tail]) + "\n"


def _decision_text(d) -> str:
    stop, granted = _priced_out(d)
    fields = (
        d.kind,
        d.size,
        d.requested,
        d.budget,
        d.rail,
        d.solver,
        d.units,
        d.expected,
        stop,
        granted,
        d.reason,
    )
    return "|".join(["decision", *map(str, fields)]) + "\n"


def _value(executions, price) -> OptimizationValue:
    # the driver's price is a rational's two parts: an integral one is the oracle's int, any other its Fraction
    p = Fraction(price)
    return OptimizationValue(executions, p.numerator if p.denominator == 1 else p)


def oracle_text(case) -> str:
    """The oracle's answer, or its refusal, in the driver's words."""
    op = case[0]
    try:
        if op == "dispatch":
            return _decision_text(dispatch(DispatchRequest(*case[1])))
        if op == "value":
            _, r, incumbent, lower, executions, price = case
            request, value = DispatchRequest(*r), _value(executions, price)
            return _decision_text(dispatch_by_value(request, incumbent, lower, value))
        if op == "priced":
            _, requested, incumbent, lower, executions, price = case
            return (
                f"budget {priced_budget(requested, incumbent, lower, _value(executions, price))}\n"
            )
        _, census, order = case
        got = ranked(census) if order is None else ranked(census, lambda _members: list(order))
        return " ".join(["ranked", *got]) + "\n"
    except CensusError as exc:
        _, census, order = case
        removed = [m for m in census if m not in order]
        added = [m for m in order if m not in census]
        assert str(exc) == f"the ranker changed the census: removed {removed!r}, added {added!r}", (
            str(exc)
        )
        return " ".join(["census", "removed", *removed, "added", *added]) + "\n"
    except ValueError as exc:
        return "error unsound\n" if "unsound" in str(exc) else "error invalid\n"


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(case_text(c) for c in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    want = [oracle_text(c) for c in cases]
    got = run.stdout.splitlines(keepends=True)
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, cases[k], g, w)
    assert len(got) == len(want), (len(got), len(want))
    return got


# The values the oracle's value-law tests price at (ONCE, 40 executions, a dear unit), and wider ones.
VALUES = (
    (1, 1),
    (40, 1),
    (1, 1000),
    (10**6, 1),
    (3, Fraction(7, 2)),
    (0, 1),
    (10**9, Fraction(1, 3)),
)


def _planner_cases() -> tuple[list, list]:
    """The memory corpus priced by its first-fit layouts, the six-job corpus by its roots: (cases, gaps)."""
    from bcir.gem.exact import exact_schedule
    from bcir.kbcir.static_memory import first_fit_layout
    from bcir.tests.exact_fixtures import six_job_corpus, six_job_module, six_job_target
    from bcir.tests.memory_fixtures import CORPUS_SIZE, fixture, items_of

    cases, gaps = [], []
    for seed in range(CORPUS_SIZE):
        items = items_of(fixture(seed))
        fast = first_fit_layout(items)
        for cls in CLASSES:
            for executions, price in VALUES:
                request = ("memory", len(items), cls, 200_000, None, 0)
                cases.append(("value", request, fast.extent, fast.lower_bound, executions, price))
                gaps.append(fast.extent - fast.lower_bound)
    module, target = six_job_module(), six_job_target(2)
    for durs in six_job_corpus():
        root = exact_schedule(module, {i + 1: d for i, d in enumerate(durs)}, target, budget=0)
        for executions, price in VALUES:
            request = ("schedule", 6, "TMSAO-1", 200_000, None, 0)
            cases.append(("value", request, root.heuristic, root.lower_bound, executions, price))
            gaps.append(root.heuristic - root.lower_bound)
    return cases, gaps


def _table_cases() -> list:
    """Every cell of the table and around it, well-formed and refused."""
    cases = []
    for kind in (*KINDS, "streams"):
        bounded = BOUNDED_SIZE.get(kind, 4)
        for size in sorted({0, 1, bounded - 1, bounded, bounded + 1, 1 << 62, I64_MAX, -1}):
            for cls in (*CLASSES, "TMSAO-0", "TMSAO-5"):
                for budget in (0, 1, 200_000, I64_MAX, -5):
                    for workload, evidence in (
                        (None, 0),
                        ("w0", 0),
                        ("w0", 3),
                        ("", 2),
                        ("w1", -1),
                        (None, 9),
                    ):
                        cases.append(("dispatch", (kind, size, cls, budget, workload, evidence)))
    return cases


def _edge(rng: random.Random) -> int:
    return rng.choice(
        (
            0,
            1,
            2,
            3,
            7,
            1000,
            I64_MAX // 3,
            I64_MAX - 1,
            I64_MAX,
            -1,
            -1000,
            I64_MIN // 2,
            I64_MIN + 1,
            I64_MIN,
        )
    )


def _wide(rng: random.Random, positive: bool = False) -> int:
    x = (
        _edge(rng)
        if rng.random() < 0.5
        else rng.getrandbits(rng.randrange(1, 64)) * rng.choice((1, -1))
    )
    x = max(I64_MIN, min(I64_MAX, x))
    if positive and x < 1:
        x = I64_MAX if x == I64_MIN else (1 if x == 0 else -x)
    return x


def _random_cases(rng: random.Random) -> list:
    """The value law at random and to the 64-bit edges, where the oracle's products pass 64 bits."""
    cases = []
    for _ in range(3000):
        kind = rng.choice(KINDS)
        request = (
            kind,
            rng.choice((rng.randrange(0, 600), BOUNDED_SIZE[kind], _wide(rng, True))),
            rng.choice(CLASSES),
            rng.choice((200_000, rng.randrange(0, 5000), _wide(rng, True), 0)),
            rng.choice((None, "w0")),
            rng.randrange(0, 3),
        )
        price = rng.choice(
            (
                1,
                rng.randrange(1, 9),
                Fraction(rng.randrange(1, 50), rng.randrange(1, 50)),
                Fraction(_wide(rng, True), _wide(rng, True)),
            )
        )
        executions = rng.choice((0, 1, rng.randrange(0, 10**6), _wide(rng, True)))
        if rng.random() < 0.6:
            lower = rng.randrange(0, 1000)
            incumbent = lower + rng.choice((0, 0, 1, rng.randrange(0, 100)))
        else:
            incumbent, lower = _wide(rng), _wide(rng)
        cases.append(("value", request, incumbent, lower, executions, price))
        requested = rng.choice((rng.randrange(-5, 5000), _wide(rng)))
        cases.append(("priced", requested, incumbent, lower, executions, price))
    # products of two 63-bit words whose middle word carries, priced back below the request: the product's every
    # word reaches the budget (a dropped carry moves each by 2 to 5 units)
    for executions, gap, price in (
        (I64_MAX, I64_MAX >> 1, I64_MAX),
        (I64_MAX, (1 << 62) + 12345, I64_MAX - 2),
        (I64_MAX - 2, I64_MAX - 4, I64_MAX - 6),
    ):
        cases.append(("priced", I64_MAX, gap, 0, executions, price))
        for cls in CLASSES:
            cases.append(("value", ("memory", 7, cls, I64_MAX, None, 0), gap, 0, executions, price))
    # the value's refusals, whatever the rail: a negative execution count, a price that is not positive
    for executions, price in ((-1, 1), (3, 0), (3, -2), (3, Fraction(-1, 2))):
        for cls in CLASSES:
            cases.append(("value", ("memory", 7, cls, 1000, None, 0), 64, 60, executions, price))
        cases.append(("priced", 10, 5, 4, executions, price))
    return cases


def _census_cases(rng: random.Random) -> list:
    from bcir.kbcir.portfolio import PolicyPortfolio

    census = [entry.policy.name for entry in PolicyPortfolio.default().entries.values()]
    cases = [("ranked", census, None), ("ranked", [], None), ("ranked", [], [])]
    pool = [*census, "power", "thermal", "balanced"]
    for _ in range(400):
        base = rng.choice((census, rng.sample(pool, rng.randrange(0, len(pool))), ["a", "a", "b"]))
        order = list(base)
        rng.shuffle(order)
        move = rng.randrange(6)
        if move == 1 and order:
            order.pop(rng.randrange(len(order)))
        elif move == 2:
            order.insert(rng.randrange(len(order) + 1), rng.choice(pool))
        elif move == 3 and order:
            order[rng.randrange(len(order))] = rng.choice(pool)
        elif move == 4 and order:
            order[rng.randrange(len(order))] = rng.choice(order)  # a duplicate in place of a member
        cases.append(("ranked", list(base), order))
    return cases


def test_the_cpp_law_is_the_oracles_on_the_planners_requests():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases, gaps = _planner_cases()
        got = _parity(exe, tmp, cases)
        # the native law never grants a proof-rail search more work than its gap repays over every execution
        over = priced = 0
        for case, gap, line in zip(cases, gaps, got):
            fields = line.rstrip("\n").split("|")
            if fields[0] != "decision" or fields[5] != "proof":
                continue
            budget, executions, price = int(fields[4]), case[4], Fraction(case[5])
            over += budget * price > executions * gap
            priced += 1
        assert over == 0 and priced > 1000, (over, priced)


def test_the_cpp_table_is_the_oracles_whole():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(829)
        got = _parity(exe, tmp, _table_cases() + _random_cases(rng))
        words = {
            line.split("|")[0].split()[0] + (line.split()[1] if line.startswith("error") else "")
            for line in got
        }
        assert {"decision", "budget", "errorinvalid", "errorunsound"} <= words, words
        rails = {line.split("|")[5] for line in got if line.startswith("decision")}
        assert rails == {"fast", "proof", "measured"}, rails


def test_the_cpp_census_law_is_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _census_cases(random.Random(17)))
        assert sum(line.startswith("census") for line in got) > 100
        assert sum(line.startswith("ranked") for line in got) > 100


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_dispatch: OK", run.stdout
