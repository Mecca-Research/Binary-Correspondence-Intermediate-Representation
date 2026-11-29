"""PORT-6: the hosted C++ solver library's SDF and timed-event regions (`kbcir.dataflow`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3): `runtime/cpp/bcir_dataflow.cpp`
behind `bcir_dataflow.h` is G23's `sdf_model` -- the balance equations' smallest repetition vector, one live round-robin
iteration and its FIFO bounds -- and G24's `timed_model` -- the max-plus cycle time by Karp's theorem and its critical
cycle -- over the arena and the error convention PORT-5 laid down (`bcir_solver.hpp`).

What holds it here:

- **Parity on the oracle tests' regions.** Every region of the hand-derived corpus (`dataflow_fixtures.CORPUS`), the
  generated consistent SDF graphs (`random_sdf`) and the generated strongly connected timed graphs (`random_timed`),
  each modelled as SDF and as timed: the oracle and `test_dataflow FILE` print one text -- the repetition vector, the
  firings, every channel's bound, the whole schedule, the cycle time and the critical cycle node for node.
- **Parity on what the oracle refuses.** Each generated region perturbed one way -- a port dropped from what the actor
  reads or writes, a port twice, an empty or negative rate, phases that disagree, initial tokens misplaced, a consumer
  removed, a rate changed, tokens taken away, rates past the budget, actors reordered -- each the oracle's refusal by
  name, in its order, or its model of the region that results.
- **The facade's contracts** run in `test_dataflow` itself: the corpus's regions, every refusal, capacity, determinism
  and every allocation of each entry point refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile

from bcir.kbcir.dataflow import DataflowError, sdf_model, timed_model
from bcir.tests import dataflow_fixtures as fx
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_dataflow's closure in runtime/manifest.json
_SOURCES = ("test_dataflow.cpp", "bcir_dataflow.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers


def _build(tmp: str) -> str | None:
    """`test_dataflow` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_dataflow" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_dataflow did not build: {exc}") from exc
    assert built.returncode == 0, f"test_dataflow did not build:\n{built.stderr[-3000:]}"
    return exe


# A case: (query, claims) -- `sdf` or `timed`, and the region's actors as the fixtures make them.


def _latency(claim) -> int:
    return claim.timing.latency_cycles if claim.timing is not None else 0


def case_text(query, claims) -> str:
    out = ["case"]
    for c in claims:
        out.append(f"actor {c.id} {_latency(c)}")
        if c.rd:
            out.append(" ".join(["reads", *map(str, c.rd)]))
        if c.wr:
            out.append(" ".join(["writes", *map(str, c.wr)]))
        for side, ports in (("consume", c.stream.consume), ("produce", c.stream.produce)):
            for rid, rates in ports:
                out.append(" ".join([side, str(rid), str(len(rates)), *map(str, rates)]))
        for rid, tokens in c.stream.initial:
            out.append(f"initial {rid} {tokens}")
    out += [query, "end"]
    return "\n".join(out) + "\n"


def oracle_text(query, claims) -> str:
    """The oracle's model, or its refusal by name, in the driver's words."""
    try:
        model = sdf_model(claims)
        if query == "timed":
            t = timed_model(model, {c.id: _latency(c) for c in claims})
            names = " ".join(t.critical)
            return (
                f"timed {t.cycle_time.numerator}/{t.cycle_time.denominator}"
                + (f" {names}" if names else "")
                + "\n"
            )
    except DataflowError as exc:
        return f"error {exc.refusal}\n"
    lines = ["sdf"]
    for label, pairs in (
        ("phases", model.phases),
        ("repetition", model.repetition),
        ("firings", model.firings),
    ):
        lines.append(" ".join([label, *(f"{a}:{v}" for a, v in pairs)]))
    buffers = dict(model.buffers)
    for ch in model.channels:
        lines.append(f"channel {ch.rid} {ch.producer} {ch.consumer} {ch.initial} {buffers[ch.rid]}")
    lines.append(" ".join(["schedule", *map(str, model.schedule)]))
    return "\n".join(lines) + "\n"


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(case_text(*c) for c in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    want = [oracle_text(*c) for c in cases]
    got = run.stdout
    for k, w in enumerate(want):
        assert got.startswith(w), (k, cases[k][0], got[: len(w) + 200], w)
        got = got[len(w) :]
    assert not got, got[:400]
    return want


def _regions(seed: int):
    """The oracle tests' regions: the hand-derived corpus, then generated SDF and timed graphs."""
    rng = random.Random(seed)
    out = [build() for _name, build, _want, _why in fx.CORPUS]
    out += [fx.random_sdf(random.Random(s)) for s in range(120)]
    out += [fx.random_timed(random.Random(s))[0] for s in range(120)]
    rng.shuffle(out)
    return out


def _actor_like(c, **change):
    """`c` rebuilt through the fixtures' `actor` with some of its fields changed."""
    fields = {
        "rd": c.rd,
        "wr": c.wr,
        "consume": c.stream.consume,
        "produce": c.stream.produce,
        "initial": c.stream.initial,
        "latency": _latency(c),
    }
    fields.update(change)
    return fx.actor(c.id, **fields)


def _perturbed(seed: int, count: int) -> list:
    """Each generated region perturbed one way, the oracle's verdict on it what the C++ must print."""
    rng = random.Random(seed)
    out = []
    for k in range(count):
        claims = (
            fx.random_sdf(random.Random(seed + k))
            if k % 2
            else fx.random_timed(random.Random(seed + k))[0]
        )
        claims = list(claims)
        i = rng.randrange(len(claims))
        c = claims[i]
        kind = k % 16
        if kind == 0 and c.rd:  # a FIFO consumed but not read
            claims[i] = _actor_like(c, rd=c.rd[1:])
        elif kind == 1 and c.wr:
            claims[i] = _actor_like(c, wr=c.wr[1:])
        elif kind == 2 and c.stream.consume:  # a port twice
            claims[i] = _actor_like(c, consume=(*c.stream.consume, c.stream.consume[0]))
        elif (
            kind == 3 and c.stream.produce
        ):  # an empty or negative rate list, on a FIFO in the region or open
            rid, _rates = c.stream.produce[0]
            rates = rng.choice(((), (-1,), (0,)))
            if rng.random() < 0.5:
                claims[i] = _actor_like(c, produce=((rid, rates), *c.stream.produce[1:]))
            else:
                claims.append(fx.actor(950, wr=(9500,), produce=((9500, rates),)))
        elif (
            kind == 4
        ):  # every port of one actor given a second phase: a cyclo-static actor, or phases that disagree
            whole = rng.random() < 0.5
            consume = tuple((r, (*x, rng.randint(0, 3))) for r, x in c.stream.consume)
            produce = tuple((r, (*x, rng.randint(0, 3))) for r, x in c.stream.produce)
            if not whole and produce:
                produce = c.stream.produce
            claims[i] = _actor_like(c, consume=consume, produce=produce)
        elif (
            kind == 5 and c.stream.produce
        ):  # initial tokens on a FIFO it does not produce, or below zero
            rid = c.stream.produce[0][0]
            claims[i] = _actor_like(
                c, initial=((rid + 1000 if rng.random() < 0.5 else rid, rng.choice((-2, 3))),)
            )
        elif kind == 6 and len(claims) > 1:
            # FIFOs with one end in the region: an actor removed, or an actor fed by none
            if rng.random() < 0.5:
                claims.pop(i)
            else:
                claims.append(fx.actor(951, rd=(9510,), consume=((9510, (1,)),)))
        elif kind == 7 and c.stream.produce:  # a rate changed: the balance may no longer hold
            rid, rates = c.stream.produce[0]
            claims[i] = _actor_like(
                c,
                produce=((rid, tuple(r + rng.randint(1, 3) for r in rates)), *c.stream.produce[1:]),
            )
        elif kind == 8:  # every initial token taken away: a cycle may deadlock
            claims = [_actor_like(x, initial=()) for x in claims]
        elif kind == 9:  # a second component, consistent, its repetition vector past the budget
            m = rng.choice((1 << 10, 1 << 11, 3000))
            claims += [
                fx.actor(900, wr=(9000,), produce=((9000, (m,)),)),
                fx.actor(
                    901, rd=(9000,), wr=(9001,), consume=((9000, (1,)),), produce=((9001, (m,)),)
                ),
                fx.actor(902, rd=(9001,), consume=((9001, (1,)),)),
            ]
        elif kind == 10:  # the actors in another order: another round-robin schedule
            rng.shuffle(claims)
        elif kind == 11 and c.stream.produce:  # two producers of one FIFO
            j = (i + 1) % len(claims)
            rid, rates = c.stream.produce[0]
            other = claims[j]
            claims[j] = _actor_like(
                other, wr=(*other.wr, rid), produce=(*other.stream.produce, (rid, rates))
            )
        elif kind == 12:  # an actor with no port
            claims[i] = _actor_like(c, consume=(), produce=(), initial=())
        elif kind == 13:  # more initial tokens: relays in the timed graph
            claims[i] = _actor_like(
                c, initial=tuple((rid, n + rng.randint(0, 4)) for rid, n in c.stream.initial)
            )
        elif kind == 14:  # latencies changed: another critical cycle
            claims = [_actor_like(x, latency=rng.randint(0, 9)) for x in claims]
        # kind 15: the region as generated
        out.append((rng.choice(("sdf", "timed")), claims))
    return out


def test_the_cpp_models_are_the_oracles_on_the_oracle_tests_regions():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        regions = _regions(23)
        cases = [(q, claims) for claims in regions for q in ("sdf", "timed")]
        answers = _parity(exe, tmp, cases)
        # not vacuous: models of both kinds, cyclo-static ones, critical cycles through relays, and refusals
        assert sum(a.startswith("sdf") for a in answers) >= 200
        assert sum(a.startswith("timed") for a in answers) >= 100
        assert any(" r" in a for a in answers if a.startswith("timed"))
        assert sum(a.startswith("error ") for a in answers) >= 100


def test_the_cpp_models_refuse_what_the_oracle_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _perturbed(seed=2026, count=1600)
        answers = _parity(exe, tmp, cases)
        for word in ("rate", "open-stream", "inconsistent-rates", "deadlock", "iteration-budget"):
            assert answers.count(f"error {word}\n") >= 20, word
        assert sum(a.startswith(("sdf", "timed")) for a in answers) >= 300


def test_the_cpp_contracts_hold():
    """test_dataflow's own contracts: the corpus, refusals, capacity, determinism, every allocation refused in turn."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0 and run.stdout.strip() == "test_dataflow: OK", (
            run.stdout + run.stderr
        )
