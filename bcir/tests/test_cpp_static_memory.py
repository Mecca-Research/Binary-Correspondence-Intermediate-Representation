"""PORT-6: the hosted C++ solver library's static tensor-address layouts (`kbcir.static_memory`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3):
`runtime/cpp/bcir_static_memory.cpp` behind `bcir_static_memory.h` is the layout half of G5 and G26 -- the
alignment-aware concurrent-live bound (`layout_lower_bound`), the first-fit fast path (`first_fit_layout`), the
portfolio's best fits (`best_fit_layout`, `incumbent_layout`) and the bounded exact branch and bound with its resumable
state (`exact_layout`) -- over the arena and the error convention PORT-5 laid down (`bcir_solver.hpp`).

What holds it here:

- **Parity on real banks.** The 512- and 2,048-resource audit fixtures as the real planner lays them out, and the
  report's worst case at 64-byte alignment: every layout, the bound, and the exact search stopped on its budget and
  resumed -- offset for offset, the search state frame for frame.
- **Parity on the oracle tests' banks.** The memory corpus's 500 fixtures, the brute-force and the mixed-alignment
  instances of `test_static_memory.py`, its one-alignment sweep's 600 (negative ticks among them) and the joint
  solver's regions, each through every entry point.
- **Parity on what the oracle refuses.** An alignment that is not a power of two, a negative size, an address past
  2^63 - 1, a budget of 0 or past 2^63 - 1: each the oracle's refusal; and a bound past 2^63 - 1, which the oracle's
  unbounded sum returns and the facade refuses (no layout of that bank fits the range).
- **The facade's contracts** run in `test_static_memory` itself: the hand-derived banks, the budget stop and its
  resume, every refusal, soundness and the bound, determinism, every allocation refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from dataclasses import replace

from bcir.kbcir.static_memory import (
    LayoutItem,
    best_fit_layout,
    exact_layout,
    first_fit_layout,
    incumbent_layout,
    layout_lower_bound,
)
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_static_memory's closure in runtime/manifest.json
_SOURCES = ("test_static_memory.cpp", "bcir_static_memory.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers

I64_MAX = (1 << 63) - 1
QUERIES = ("lower", "first", "best 0", "best 1", "best 2", "incumbent")


def _build(tmp: str) -> str | None:
    """`test_static_memory` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_static_memory" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_static_memory did not build: {exc}") from exc
    assert built.returncode == 0, f"test_static_memory did not build:\n{built.stderr[-3000:]}"
    return exe


# A case: (items, query); a query is `lower`, `first`, `best K`, `incumbent`, `exact B` or `exact B R` (the search
# stopped at B, then resumed with R).


def case_text(items, query) -> str:
    out = ["case"]
    out += [f"item {i.rid} {i.size} {i.alignment} {i.first_tick} {i.last_tick}" for i in items]
    out += [query, "end"]
    return "\n".join(out) + "\n"


def _layout_text(r) -> str:
    parts = [f"layout {r.extent} {r.lower_bound} {r.stop_reason} {r.expansions}"]
    parts += [f"{rid}:{off}" for rid, off in sorted(r.offsets.items())]
    return " ".join(parts) + "\n"


def _state_text(s) -> str:
    head = f"state {int(s.closed)} {s.best_extent} {s.lower_bound} {s.expansions} |"
    placed = "".join(f" {p}" for p in s.placed)
    frames = "".join(f" {a},{b},{c}" for a, b, c in s.stack)
    return head + placed + " |" + frames + "\n"


def oracle_text(items, query) -> str:
    """The oracle's answer, or its refusal, in the driver's words."""
    try:
        word, *args = query.split()
        if word == "lower":
            # a bound past 2^63 - 1, which the oracle's unbounded sum returns, the facade refuses: no layout fits it
            bound = layout_lower_bound(items)
            return f"bound {bound}\n" if bound <= I64_MAX else "error range\n"
        if word == "first":
            return _layout_text(first_fit_layout(items))
        if word == "best":
            from bcir.kbcir.static_memory import _PORTFOLIO_ORDERS

            return _layout_text(best_fit_layout(items, _PORTFOLIO_ORDERS[int(args[0])]))
        if word == "incumbent":
            return _layout_text(incumbent_layout(items))
        first = exact_layout(items, int(args[0]))
        out = _layout_text(first)
        if first.state is not None:
            out += _state_text(first.state)
            if len(args) > 1:
                state = first.state
                if len(args) > 2:  # marked closed: the oracle never searches it again
                    state = replace(state, closed=True)
                rest = exact_layout(items, int(args[1]), resume=state)
                out += _layout_text(rest) + _state_text(rest.state)
        return out
    except ValueError as exc:
        text = str(exc)
        if "exceeds signed 64-bit range" in text or "exhausted the address space" in text:
            return "error range\n"
        return "error invalid\n"


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(case_text(*c) for c in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    want = "".join(oracle_text(*c) for c in cases).splitlines(keepends=True)
    got = run.stdout.splitlines(keepends=True)
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, g[:300], w[:300])
    assert len(got) == len(want), (len(got), len(want))
    return got


def _every_query(items, budgets=(200_000,)) -> list:
    cases = [(items, q) for q in QUERIES]
    for budget in budgets:
        cases.append((items, f"exact {budget}"))
    whole = exact_layout(items).expansions if items else 0
    if whole > 2:  # stopped halfway, then resumed with the rest of the default budget
        half = whole // 2
        cases.append((items, f"exact {half} {200_000 - half}"))
        cases.append((items, f"exact 1 {max(1, whole // 3)}"))
        cases.append((items, f"exact {half} {200_000 - half} closed"))
    return cases


def _audit_items(scale: int) -> list:
    from bcir.kbcir.static_memory import plan_static_memory
    from bcir.performance_audit import _AuditHardware, static_memory_module

    module = static_memory_module(scale)
    plan = plan_static_memory(module, {rid: "ram" for rid in module.resources}, _AuditHardware())
    return [
        LayoutItem(r.rid, r.size_bytes, r.alignment, r.first_tick, r.last_tick)
        for r in plan.allocations
    ]


def _real_cases() -> list:
    """The audit fixtures as the real planner lays them out, and the report's worst case at 64-byte alignment."""
    from bcir.tests.memory_fixtures import WORST_FIXTURE, items_of

    cases = []
    for scale in (1, 4):
        items = _audit_items(scale)
        cases += [(items, q) for q in QUERIES]
        cases += [
            (items, "exact 1"),
            (items, "exact 300 700"),
        ]  # the full search is the oracle's ~11 s at 512
    for unit, alignment in ((1, 1), (64, 64)):
        cases += _every_query(items_of(WORST_FIXTURE, unit, alignment))
    return cases


def _oracle_test_cases() -> list:
    """The oracle tests' banks: the memory corpus, the brute-force and mixed-alignment instances, the one-alignment
    sweep's (negative ticks among them), and the joint solver's regions' lifetimes."""
    from bcir.tests.memory_fixtures import CORPUS_SIZE, fixture, items_of

    cases = []
    for seed in range(CORPUS_SIZE):
        cases += _every_query(items_of(fixture(seed)))
    rng = random.Random(5)
    for _ in range(60):
        items = [
            LayoutItem(rid, rng.randint(1, 5), rng.choice((1, 2)), lo, lo + rng.randint(1, 3))
            for rid, lo in ((r, rng.randint(0, 4)) for r in range(1, rng.randint(2, 6) + 1))
        ]
        cases += _every_query(items)
    for seed in range(400):
        r = random.Random(seed)
        items = []
        for k in range(r.randint(2, 6)):
            first = r.randint(0, 6)
            items.append(
                LayoutItem(
                    k, r.randint(1, 100), r.choice((8, 16, 32, 64)), first, first + r.randint(1, 4)
                )
            )
        cases += _every_query(items)
    for seed in range(600):
        r = random.Random(seed)
        alignment = r.choice((1, 8, 64, 4096))
        items = []
        for k in range(r.randint(1, 12)):
            first = r.randint(-3, 6)
            items.append(
                LayoutItem(k, r.randint(1, 300), alignment, first, first + r.randint(1, 4))
            )
        cases += [(items, "lower"), (items, "first"), (items, "incumbent"), (items, "exact 5000")]
    cases += _joint_cases()
    # the bank whose old sweep's bound followed the order its caller gave the items (95 one way, 97 the other):
    # every rotation, both directions, and shuffles -- one bound for all
    from bcir.tests.test_static_memory import ORDER_BANK

    bank = [LayoutItem(*row) for row in ORDER_BANK]
    orders = [bank[k:] + bank[:k] for k in range(len(bank))]
    orders += [list(reversed(o)) for o in orders]
    rng = random.Random(97)
    for _ in range(40):
        shuffled = list(bank)
        rng.shuffle(shuffled)
        orders.append(shuffled)
    cases += [(o, q) for o in orders for q in ("lower", "first")]
    return cases


def _joint_cases() -> list:
    """The joint solver's layouts: each region's lifetimes under its sequential schedule, sizes at alignment 1."""
    from bcir.kbcir.joint import lifetimes, sequential_plan
    from bcir.tests.joint_fixtures import JOINT_REGIONS, random_region

    cases = []
    for seed in range(JOINT_REGIONS):
        inst = random_region(seed)
        life = lifetimes(inst, sequential_plan(inst).starts)
        items = [LayoutItem(v, inst.sizes[v], 1, a, b) for v, (a, b) in life.items() if b > a]
        cases += _every_query(items, budgets=(1_000_000,))
    return cases


def _refused_cases(rng: random.Random) -> list:
    """What the oracle refuses: an alignment that is not a power of two, a negative size, an address past 2^63 - 1,
    a budget of 0 or past 2^63 - 1; and an empty bank, which no budget refuses."""
    cases = []
    for k in range(300):
        items = [
            LayoutItem(
                rid, rng.randint(1, 50), rng.choice((1, 2, 4, 8)), lo, lo + rng.randint(1, 4)
            )
            for rid, lo in ((r, rng.randint(0, 6)) for r in range(1, rng.randint(2, 7) + 1))
        ]
        at = rng.randrange(len(items))
        x = items[at]
        kind = k % 5
        if kind == 0:
            items[at] = LayoutItem(
                x.rid, x.size, rng.choice((3, 6, 12, 0, -4)), x.first_tick, x.last_tick
            )
        elif kind == 1:
            items[at] = LayoutItem(
                x.rid, -rng.randint(1, 9), x.alignment, x.first_tick, x.last_tick
            )
        elif kind == 2:  # two items live together past the range
            items[at] = LayoutItem(x.rid, I64_MAX - rng.randint(0, 40), x.alignment, 0, 9)
            items.append(LayoutItem(99, rng.randint(1, 64), rng.choice((1, 8, 64)), 0, 9))
        elif kind == 3:
            items[at] = LayoutItem(
                x.rid, I64_MAX - x.alignment * rng.randint(1, 3), x.alignment, 20, 21
            )
        queries = ["first", "best 0", "best 1", "best 2", "incumbent", "exact 200000"]
        if kind not in (0, 1):
            queries.append("lower")  # the oracle's bound reads only what the layouts accept
        if kind == 4:
            queries += ["exact 0", f"exact {1 << 63}"]
        cases += [(items, q) for q in queries]
    cases += [([], "exact 0"), ([], "exact 1"), ([], "lower"), ([], "first"), ([], "incumbent")]
    # three live items whose padded sum needs a second word: the bound past 2^63 - 1, refused
    huge = [LayoutItem(rid, I64_MAX - rid, 1, 0, 3) for rid in (1, 2, 3)]
    cases += [(huge, q) for q in ("lower", "first", "incumbent", "exact 10")]
    # an address past 2^63 - 1 whose bound fits: a 2^62-aligned item placed above a one-byte one
    tall = [LayoutItem(1, 1, 1, 0, 2), LayoutItem(2, (1 << 62) + 1, 1 << 62, 0, 2)]
    cases += [
        (tall, q) for q in ("lower", "first", "best 0", "best 1", "best 2", "incumbent", "exact 10")
    ]
    return cases


def test_the_cpp_layouts_are_the_oracles_on_real_banks():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _real_cases())
        # budget stops, then their resumes
        assert sum(line.startswith("state 0") for line in got) >= 4
        assert any(" budget " in line for line in got)


def test_the_cpp_layouts_are_the_oracles_on_the_oracle_tests_banks():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _oracle_test_cases())
        exact = [line for line in got if line.startswith("layout") and " first-fit " not in line]
        assert sum(" optimal " in line for line in exact) > 1000
        assert sum(line.startswith("state 0") for line in got) > 100


def test_the_cpp_layouts_refuse_what_the_oracle_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _refused_cases(random.Random(1188)))
        assert got.count("error invalid\n") >= 300 and got.count("error range\n") >= 300
        assert sum(line.startswith("layout") for line in got) >= 300


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_static_memory: OK", run.stdout
