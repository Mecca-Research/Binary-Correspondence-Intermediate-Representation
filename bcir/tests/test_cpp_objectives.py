"""PORT-6: the hosted C++ solver library's typed objective registry (`kbcir.objectives`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3):
`runtime/cpp/bcir_objectives.cpp` behind `bcir_objectives.h` is G6 and G22's registry -- the seven entries' operations
under both overflow policies, the Pareto frontier, the expectation semiring over exact rationals, the laws
`verify_objective` checks, and the two relaxations over a layered DAG (`dag_best_path`, `dag_path_sum`).

What holds it here:

- **Parity on the operations.** Every scalar and tuple entry's `combine`, `select` and `better` at random, at the 64-bit
  edges and at the infinities, under both policies; the frontier, `dominates` and the Pareto operations; the
  expectation semiring's two operations, a refusal past 64 bits predicted from the oracle's exact intermediates.
- **Parity on the laws.** `verify_objective` over the oracle's own `_samples` for every entry and policy, over random
  samples of each carrier, and over samples that break a law: infinities whose sum is no integer, frontiers that are
  not their own frontier, rationals below zero, all-zero pairs, one sample, none -- every failure named as the oracle
  names it.
- **Parity on the relaxations.** `dag_best_path` over the oracle test's 200 random DAGs under `min_plus` and `max_plus`
  and as many under every other scalar entry, infinite weights and overflows among them; `dag_path_sum` over random
  probability DAGs, an edge back from a reached node among them.
- **The facade's contracts** run in `test_objectives` itself: the oracle tests' worked cases, the overflow policy, every
  entry admitted, the law checker refusing the oracle tests' broken entries for the laws they break, every refusal,
  determinism and every allocation refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from dataclasses import replace
from fractions import Fraction

from bcir.kbcir.objectives import (
    I64_MAX,
    I64_MIN,
    INF,
    ObjectiveError,
    _samples,
    dag_best_path,
    dag_path_sum,
    dominates,
    frontier,
    objective,
    verify_objective,
)
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_objectives's closure in runtime/manifest.json
_SOURCES = ("test_objectives.cpp", "bcir_objectives.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers

SCALARS = ("min_plus", "max_plus", "min_max", "boolean")
NAMES = (*SCALARS, "lexicographic", "pareto", "expectation")
POLICIES = ("checked", "saturate")
# `verify_objective`'s failures, in the order the driver names them (its bits)
LAWS = (
    ("no samples", "no_samples"),
    ("closure:", "closure"),
    ("combine/select raised", "raised"),
    ("combine identity fails", "combine_identity"),
    ("select identity fails", "select_identity"),
    ("combine is not associative", "combine_associative"),
    ("select is not associative", "select_associative"),
    ("combine does not distribute over select", "distributive"),
    ("law evaluation raised", "evaluation"),
    ("select is not commutative", "select_commutative"),
    ("combine is not commutative", "combine_commutative"),
    ("select is not idempotent", "select_idempotent"),
    ("better is not irreflexive", "irreflexive"),
    ("better is not antisymmetric", "antisymmetric"),
    ("select does not realize better", "realize"),
    ("better is not transitive", "transitive"),
    ("a select objective needs the order", "order_needed"),
    ("a sum objective has no order", "sum_ordered"),
    ("an identity is outside the carrier", "identity_outside"),
    ("zero does not annihilate", "annihilate"),
    ("a sum objective is a semiring", "sum_distributive"),
    ("select is idempotent:", "sum_idempotent"),
)


def _build(tmp: str) -> str | None:
    """`test_objectives` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_objectives" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_objectives did not build: {exc}") from exc
    assert built.returncode == 0, f"test_objectives did not build:\n{built.stderr[-3000:]}"
    return exe


# --- the driver's words ---------------------------------------------------------------------------------------------


def _s(x) -> str:
    """A scalar, as the driver writes it: an integer (a boolean as 0 or 1) or an infinity."""
    if x == INF:
        return "inf"
    if x == -INF:
        return "-inf"
    return str(int(x))


def _tuple(t) -> str:
    return "(" + ",".join(_s(x) for x in t) + ")"


def _frontier(f) -> str:
    return "{" + ";".join(",".join(str(x) for x in p) for p in sorted(f)) + "}"


def _ratio(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}"


def _pair(v) -> str:
    return f"{_ratio(Fraction(v[0]))}:{_ratio(Fraction(v[1]))}"


def _pair_in(v) -> str:
    p, r = Fraction(v[0]), Fraction(v[1])
    return f"{p.numerator} {p.denominator} {r.numerator} {r.denominator}"


class _Range(Exception):
    """A rational the native rail cannot hold: a part of magnitude 2^63 or more."""


def _fits(q: Fraction) -> Fraction:
    if abs(q.numerator) > I64_MAX or q.denominator > I64_MAX:
        raise _Range
    return q


def _checked_expectation():
    """The expectation entry with every intermediate the native rail forms held to 64 bits, in its order."""
    entry = objective("expectation")

    def combine(a, b):
        pp = _fits(Fraction(a[0]) * b[0])
        x, y = _fits(Fraction(a[0]) * b[1]), _fits(Fraction(b[0]) * a[1])
        return (pp, _fits(x + y))

    def select(a, b):
        return (_fits(Fraction(a[0]) + b[0]), _fits(Fraction(a[1]) + b[1]))

    return replace(entry, combine=combine, select=select)


def _error(exc: Exception) -> str:
    if isinstance(exc, _Range):
        return "error range\n"
    if "overflows" in str(exc):
        return "error overflow\n"
    if "higher node ids" in str(exc):
        return "error order\n"
    return "error invalid\n"


def _laws(problems: list[str]) -> str:
    names = []
    for prefix, name in LAWS:
        if any(p.startswith(prefix) for p in problems):
            names.append(name)
    unknown = [p for p in problems if not any(p.startswith(prefix) for prefix, _ in LAWS)]
    assert not unknown, unknown
    return "problems " + (" ".join(names) if names else "-") + "\n"


def _value(name: str, x):
    return bool(x) if name == "boolean" else x


# A case is (words for the driver, a thunk giving the oracle's answer in the driver's words).


def _case(words: str, oracle) -> tuple[str, object]:
    return (words, oracle)


def _answer(oracle) -> str:
    try:
        return oracle()
    except (ObjectiveError, _Range) as exc:
        return _error(exc)


def _op_case(op: str, name: str, policy: str, a, b) -> tuple[str, object]:
    arity = len(a) if name == "lexicographic" else 1
    seq_a, seq_b = (a, b) if name == "lexicographic" else ((a,), (b,))
    words = f"{op} {name} " + (f"{policy} " if op == "combine" else "") + f"{arity} "
    words += " ".join(_s(x) for x in (*seq_a, *seq_b))

    def oracle():
        entry = objective(name, policy)
        x, y = (
            (tuple(a), tuple(b)) if name == "lexicographic" else (_value(name, a), _value(name, b))
        )
        if op == "better":
            return f"better {int(bool(entry.better(x, y)))}\n"
        out = entry.combine(x, y) if op == "combine" else entry.select(x, y)
        return "value " + (_tuple(out) if name == "lexicographic" else _s(out)) + "\n"

    return _case(words, oracle)


def _scalar(rng: random.Random, name: str, wide: bool = True):
    if name == "boolean":
        return rng.randrange(2)
    roll = rng.random()
    if roll < 0.08:
        return INF
    if roll < 0.14:
        return -INF
    if wide and roll < 0.3:
        return rng.choice((I64_MAX, I64_MIN, I64_MAX - 1, I64_MIN + 1, I64_MAX // 2, 0, -1, 1))
    return rng.randrange(-1000, 1000)


def _operation_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(1500):
        name = rng.choice((*SCALARS, "lexicographic"))
        policy = rng.choice(POLICIES)
        if name == "lexicographic":
            arity = rng.randrange(0, 4)
            a = tuple(_scalar(rng, name) for _ in range(arity))
            b = tuple(_scalar(rng, name) for _ in range(arity))
        else:
            a, b = _scalar(rng, name), _scalar(rng, name)
        for op in ("combine", "select", "better"):
            cases.append(_op_case(op, name, policy, a, b))
    # the overflow policy's own cases (`test_overflow_is_a_policy_not_an_accident`)
    for policy in POLICIES:
        cases.append(_op_case("combine", "min_plus", policy, I64_MAX, 1))
        cases.append(_op_case("combine", "max_plus", policy, I64_MIN, -1))
        cases.append(_op_case("combine", "min_plus", policy, 5, INF))
        cases.append(_op_case("combine", "lexicographic", policy, (INF, I64_MAX), (-INF, 1)))
        cases.append(_op_case("combine", "lexicographic", policy, (I64_MAX, INF), (1, -INF)))
    return cases


def _points(rng: random.Random, arity: int, n: int, span: int = 12) -> list[tuple]:
    return [tuple(rng.randrange(-span, span) for _ in range(arity)) for _ in range(n)]


def _flat(points) -> str:
    return " ".join(str(x) for p in points for x in p)


def _frontier_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(600):
        arity = rng.choice((1, 2, 2, 3))
        a, b = _points(rng, arity, rng.randrange(0, 7)), _points(rng, arity, rng.randrange(0, 7))
        if (
            rng.random() < 0.1
        ):  # sums past 64 bits: refused under `checked`, clamped under `saturate`
            a = [
                tuple(rng.choice((I64_MAX, I64_MAX - 3, I64_MIN)) for _ in range(arity)) for _ in a
            ]
        policy = rng.choice(POLICIES)
        cases.append(
            _case(
                f"frontier {arity} {len(a)} {_flat(a)}",
                lambda a=a: "frontier " + _frontier(frontier(a)) + "\n",
            )
        )
        words = f"{arity} {len(a)} {_flat(a)} {len(b)} {_flat(b)}"
        entry = lambda policy=policy: objective("pareto", policy)  # noqa: E731
        cases.append(
            _case(
                f"pcombine {policy} {words}",
                lambda a=a, b=b, e=entry: (
                    "frontier " + _frontier(e().combine(frozenset(a), frozenset(b))) + "\n"
                ),
            )
        )
        cases.append(
            _case(
                f"pselect {words}",
                lambda a=a, b=b: (
                    "frontier "
                    + _frontier(objective("pareto").select(frozenset(a), frozenset(b)))
                    + "\n"
                ),
            )
        )
        fa, fb = frontier(a), frontier(b)
        fwords = f"{arity} {len(fa)} {_flat(fa)} {len(fb)} {_flat(fb)}"
        cases.append(
            _case(
                f"pbetter {fwords}",
                lambda fa=fa, fb=fb: f"better {int(objective('pareto').better(fa, fb))}\n",
            )
        )
        p, q = _points(rng, arity, 2, span=3)
        cases.append(
            _case(
                f"dominates {arity} {_flat([p, q])}",
                lambda p=p, q=q: f"dominates {int(dominates(p, q))}\n",
            )
        )
    return cases


def _rational(rng: random.Random, negative: bool = False) -> Fraction:
    lo = -20 if negative else 0
    return Fraction(rng.randrange(lo, 20), rng.randrange(1, 9))


def _expectation_cases(rng: random.Random) -> list:
    cases = []
    checked = _checked_expectation()
    for _ in range(800):
        a = (_rational(rng, rng.random() < 0.2), _rational(rng, rng.random() < 0.2))
        b = (_rational(rng), _rational(rng))
        if rng.random() < 0.1:  # past 64 bits
            a = (
                Fraction(I64_MAX - rng.randrange(3)),
                Fraction(rng.randrange(1, I64_MAX), rng.randrange(1, 9)),
            )
        for op in ("ecombine", "eselect"):
            fn = checked.combine if op == "ecombine" else checked.select
            cases.append(
                _case(
                    f"{op} {_pair_in(a)} {_pair_in(b)}",
                    lambda a=a, b=b, fn=fn: "pair " + _pair(fn(a, b)) + "\n",
                )
            )
    return cases


def _samples_words(name: str, xs: list) -> str:
    if name == "pareto":
        arity = len(next(iter(next((x for x in xs if x), {()})))) if any(xs) else 0
        body = " ".join(f"{len(x)} {_flat(sorted(x))}".rstrip() for x in xs)
        return f"{arity} {len(xs)} {body}".rstrip()
    if name == "expectation":
        return f"1 {len(xs)} " + " ".join(_pair_in(x) for x in xs)
    if name == "lexicographic":
        arity = len(xs[0]) if xs else 0
        return f"{arity} {len(xs)} " + " ".join(_s(c) for x in xs for c in x)
    return f"1 {len(xs)} " + " ".join(_s(x) for x in xs)


def _verify_case(name: str, policy: str, xs: list) -> tuple[str, object]:
    def oracle():
        entry = objective(name, policy)
        if name == "expectation":
            entry = replace(_checked_expectation(), overflow=policy)
        values = [_value(name, x) for x in xs] if name in SCALARS else list(xs)
        return _laws(verify_objective(entry, values))

    return _case(f"verify {name} {policy} {_samples_words(name, xs)}".rstrip(), oracle)


def _verify_cases(rng: random.Random) -> list:
    cases = []
    for name in NAMES:
        for policy in POLICIES:
            entry = objective(name, policy)
            cases.append(_verify_case(name, policy, _samples(entry)))  # the oracle's own samples
            cases.append(_case(f"admit {name} {policy}", lambda: "problems -\n"))
            cases.append(_verify_case(name, policy, []))  # no samples
    for _ in range(40):
        for name in NAMES:
            policy = rng.choice(POLICIES)
            n = rng.randrange(1, 12)
            if name in SCALARS:
                xs = [_scalar(rng, name, wide=rng.random() < 0.3) for _ in range(n)]
            elif name == "lexicographic":
                arity = rng.randrange(0, 4)
                xs = [tuple(_scalar(rng, name, wide=False) for _ in range(arity)) for _ in range(n)]
            elif name == "pareto":
                arity = rng.choice((1, 2, 3))
                xs = [_points(rng, arity, rng.randrange(0, 5), span=6) for _ in range(n)]
                # a frontier as often as not: the rest break the select identity
                xs = [frozenset(frontier(x) if rng.random() < 0.5 else x) for x in xs]
            else:
                xs = [
                    (_rational(rng, rng.random() < 0.1), _rational(rng, rng.random() < 0.1))
                    for _ in range(n)
                ]
                if rng.random() < 0.1:
                    xs = [(Fraction(0), Fraction(0))] * n  # a select in disguise
            cases.append(_verify_case(name, policy, xs))
    return cases


def _dag(rng: random.Random, weight) -> tuple[int, list]:
    """The oracle test's random DAG (`test_min_plus_is_the_planners_path_and_max_plus_the_critical_path`)."""
    n = rng.randint(2, 30)
    adj: list[list[tuple[int, object]]] = [[] for _ in range(n)]
    for u in range(n - 1):
        for v in range(u + 1, min(n, u + 1 + rng.randint(1, 4))):
            if rng.random() < 0.7:
                adj[u].append((v, weight()))
    return n, adj


def _best_case(
    name: str, policy: str, n: int, adj: list, source: int, arity: int
) -> tuple[str, object]:
    # the flat list interleaves the nodes at random, each node's edges in their own order
    rng = random.Random(sum(len(a) for a in adj) * 7 + n)
    queues = [[(u, v, w) for v, w in adj[u]] for u in range(n)]
    edges = []
    while any(queues):
        q = rng.choice([q for q in queues if q])
        edges.append(q.pop(0))
    body = " ".join(
        f"{u} {v} " + " ".join(_s(c) for c in (w if name == "lexicographic" else (w,)))
        for u, v, w in edges
    )
    words = f"best {name} {policy} {arity} {n} {source} {len(edges)} {body}".rstrip()

    def oracle():
        best, pred = dag_best_path(n, adj, objective(name, policy), source)
        fmt = _tuple if name == "lexicographic" else _s
        return (
            "best "
            + " ".join(fmt(b) for b in best)
            + " | pred "
            + " ".join(str(p) for p in pred)
            + "\n"
        )

    return _case(words, oracle)


def _best_cases() -> list:
    cases = []
    rng = random.Random(3)  # the oracle test's own stream: its 200 DAGs under min_plus and max_plus
    for _ in range(200):
        n, adj = _dag(rng, lambda: rng.randrange(0, 100))
        cases += [_best_case(name, "checked", n, adj, 0, 1) for name in ("min_plus", "max_plus")]
    rng = random.Random(829)
    for _ in range(200):
        name = rng.choice((*SCALARS, "lexicographic"))
        policy = rng.choice(POLICIES)
        arity = rng.randrange(1, 4) if name == "lexicographic" else 1

        def weight(name=name, arity=arity):
            if name == "lexicographic":
                return tuple(rng.randrange(0, 50) for _ in range(arity))
            if name == "boolean":
                return rng.random() < 0.7
            roll = rng.random()
            if roll < 0.04:
                return INF
            if roll < 0.06:
                return -INF
            if roll < 0.1:
                return rng.choice((I64_MAX, I64_MAX // 2, I64_MIN))
            return rng.randrange(-20, 100)

        n, adj = _dag(rng, weight)
        source = rng.randrange(0, n) if rng.random() < 0.2 else 0
        cases.append(_best_case(name, policy, n, adj, source, arity))
    # no edge at all: the scalar identities, the empty tuple
    for name in (*SCALARS, "lexicographic"):
        cases.append(
            _best_case(name, "checked", 3, [[], [], []], 1, 2 if name == "lexicographic" else 1)
        )
    return cases


def _pathsum_cases() -> list:
    cases = []
    rng = random.Random(22)
    checked = _checked_expectation()
    for _ in range(200):
        n = rng.randint(2, 14)
        adj: list[list[tuple[int, object]]] = [[] for _ in range(n)]
        for u in range(n - 1):
            for v in range(u + 1, min(n, u + 1 + rng.randint(1, 3))):
                if rng.random() < 0.7:
                    q, c = Fraction(rng.randrange(0, 5), 4), rng.randrange(0, 9)
                    adj[u].append((v, (q, q * c)))
        if rng.random() < 0.1:  # an edge back from a node the source may reach
            u = rng.randrange(1, n)
            adj[u].append((rng.randrange(0, u + 1), (Fraction(1, 2), Fraction(1))))
        if rng.random() < 0.05:  # a weight past 64 bits
            adj[0].append((n - 1, (Fraction(I64_MAX), Fraction(I64_MAX - 1))))
            adj[0].append((n - 1, (Fraction(I64_MAX), Fraction(5))))
        edges = [(u, v, w) for u in range(n) for v, w in adj[u]]
        body = " ".join(f"{u} {v} {_pair_in(w)}" for u, v, w in edges)
        source = rng.randrange(0, n) if rng.random() < 0.2 else 0

        def oracle(n=n, adj=adj, source=source):
            return "sum " + " ".join(_pair(x) for x in dag_path_sum(n, adj, checked, source)) + "\n"

        cases.append(_case(f"pathsum {n} {source} {len(edges)} {body}".rstrip(), oracle))
    return cases


def _lookup_cases() -> list:
    def oracle(name):
        try:
            objective(name)
        except ObjectiveError:
            return "error invalid\n"
        return f"kind {name}\n"

    return [
        _case(f"lookup {name}", lambda name=name: oracle(name))
        for name in (*NAMES, "plus_times", "tropical")
    ]


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(words + "\n" for words, _ in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    got = run.stdout.splitlines(keepends=True)
    want = [_answer(oracle) for _, oracle in cases]
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, cases[k][0][:300], g, w)
    assert len(got) == len(want), (len(got), len(want))
    return got


def test_the_cpp_operations_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(6)
        cases = (
            _operation_cases(rng) + _frontier_cases(rng) + _expectation_cases(rng) + _lookup_cases()
        )
        got = _parity(exe, tmp, cases)
        for word in ("error overflow", "error invalid", "error range", "value inf", "frontier {}"):
            assert any(line.startswith(word) for line in got), word


def test_the_cpp_laws_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _verify_cases(random.Random(14)))
        named = {word for line in got for word in line.split()[1:]}
        for law in (
            "no_samples",
            "closure",
            "raised",
            "select_identity",
            "evaluation",
            "sum_idempotent",
        ):
            assert law in named, (law, sorted(named))
        assert sum(line == "problems -\n" for line in got) > 100


def test_the_cpp_relaxations_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        got = _parity(exe, tmp, _best_cases() + _pathsum_cases())
        assert sum(line.startswith("best ") for line in got) > 500
        assert sum(line.startswith("sum ") for line in got) > 150
        for word in ("error order", "error range", "error overflow"):
            assert any(line.startswith(word) for line in got), word


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_objectives: OK", run.stdout
