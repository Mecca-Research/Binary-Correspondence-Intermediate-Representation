"""PORT-6: the hosted C++ solver library's `ExecutionScopeV1` (`kbcir.scope`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3):
`runtime/cpp/bcir_scope.cpp` behind `bcir_scope.h` is G0's scope -- the canonical octets a certificate's identity is
digested from, the scope's digest and its components', `diff`, `undeclared`, the TMSAO class ladder and the gap.

What holds it here:

- **Parity on the written form.** Generated values of every kind -- strings over every escape class, the BMP's edges
  and past it, integers to `MAX_DIGITS` digits, byte strings, mappings, sequences and sets of every hashable member
  -- written to the oracle's octets, its digests and its component digests, under every component and version; and
  each with one or more faults (a float, an object with no written form, a key that is not a string, a tag as a key,
  a lone surrogate, an integer one digit too long, a nesting one container too deep), refused for the reason the
  oracle names first. Every accepted text is also its own fixed point under `json.loads` and `json.dumps`, code that
  shares nothing with `_canonical`.
- **Parity on the planner's scopes.** The scopes `certify_schedule` and `certify_selection` bind their certificates
  to, over the example programs, random modules and two targets, digested to each certificate's own `scope`.
- **Parity on `diff`, `undeclared`, the class ladder and the gap.** Scope pairs differing in chosen components or the
  version; evidence of every truthy and falsy spelling against every pattern of undeclared components, reasons
  word for word; the gap at the 64-bit edges, on every side of the floor, bit for bit.
- **The facade's contracts** run in `test_scope` itself: the oracle's octets pinned, the written order, every refusal
  and which a value with two faults meets first, the forest the ABI takes, the ladder, the correctly rounded division,
  determinism and every allocation refused in turn.

Skips cleanly where no C++23 or C compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import tempfile

from bcir.kbcir.scope import (
    COMPONENTS,
    MAX_DEPTH,
    MAX_DIGITS,
    SCOPE_VERSION,
    UNDECLARED,
    ExecutionScope,
    certificate_class_allowed,
    gap,
    scope_for,
)
from bcir.tests.handoff_fixtures import compiler, cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_scope's closure in runtime/manifest.json (bcir_solver, and the
# runtime's one SHA-256 from bcir_base)
_SOURCES = ("test_scope.cpp", "bcir_scope.cpp")
_C_SOURCES = ("bcir_sha256.c",)
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers
_CC = compiler()

_NAMES = tuple(name for name, _ in COMPONENTS)
_KIND = {
    "null": 0,
    "false": 1,
    "true": 2,
    "integer": 3,
    "string": 4,
    "bytes": 5,
    "list": 6,
    "map": 7,
    "set": 8,
}
_NO_FORM = 99  # a kind the scope has no written form for


def _build(tmp: str) -> str | None:
    """`test_scope` built as the gate builds it, or None without the compilers or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or _CC is None or not _is_source_checkout():
        return None
    objects = []
    for source in _C_SOURCES:
        obj = os.path.join(tmp, source + ".o")
        argv = [_CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", _C, "-c"]
        argv += [os.path.join(_C, source), "-o", obj]
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        assert built.returncode == 0, f"{source} did not build:\n{built.stderr[-3000:]}"
        objects.append(obj)
    exe = os.path.join(tmp, "test_scope" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + objects + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_scope did not build: {exc}") from exc
    assert built.returncode == 0, f"test_scope did not build:\n{built.stderr[-3000:]}"
    return exe


# --- the driver's words ---------------------------------------------------------------------------------------------


def _hex(octets: bytes) -> str:
    return octets.hex() if octets else "-"


def _integer_text(value: int) -> str:
    """An integer's numeral, whatever its length (the process's conversion limit lifted for this alone)."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        return str(value)
    finally:
        sys.set_int_max_str_digits(limit)


def _node(value) -> tuple[int, bytes, list]:
    """A value's kind, octets and children (a mapping's as key, value, ...), as the ABI lays it out."""
    if value is None:
        return _KIND["null"], b"", []
    if value is True or value is False:
        return _KIND["true" if value else "false"], b"", []
    if isinstance(value, int):
        return _KIND["integer"], _integer_text(value).encode("ascii"), []
    if isinstance(value, str):
        return _KIND["string"], value.encode("utf-8", "surrogatepass"), []
    if isinstance(value, (bytes, bytearray)):
        return _KIND["bytes"], bytes(value), []
    if isinstance(value, dict):
        kids = []
        for key, item in value.items():
            kids += [key, item]
        return _KIND["map"], b"", kids
    if isinstance(value, (list, tuple)):
        return _KIND["list"], b"", list(value)
    if isinstance(value, (set, frozenset)):
        return _KIND["set"], b"", list(value)  # the oracle's own iteration order
    return _NO_FORM, b"", []


def _wire(scope: ExecutionScope) -> str:
    """A scope in the driver's words: the version, the node count, the ten roots, then the nodes breadth first."""
    nodes: list = []
    queue = []
    for name in _NAMES:
        queue.append((scope.component(name), len(nodes)))
        nodes.append(None)
    roots = list(range(len(_NAMES)))
    head = 0
    while head < len(queue):
        value, at = queue[head]
        head += 1
        kind, octets, kids = _node(value)
        first = len(nodes)
        for kid in kids:
            queue.append((kid, len(nodes)))
            nodes.append(None)
        count = len(kids) // 2 if kind == _KIND["map"] else len(kids)
        nodes[at] = f"{kind},{octets.hex()},{first},{count}"
    version = scope.version.encode("utf-8", "surrogatepass")
    return " ".join([_hex(version), str(len(nodes)), *map(str, roots), *nodes])


def _status(exc: Exception) -> str:
    """The driver's word for the oracle's refusal."""
    if isinstance(exc, TypeError):
        return "INVALID"
    words = str(exc)
    for needle, name in (
        ("Unicode scalar value", "TEXT"),
        ("decimal digits", "TEXT"),
        ("the encoding writes", "KEY"),
        ("containers deep", "DEPTH"),
        ("write the same octets", "DUPLICATE"),
        ("positive finite", "INVALID"),
        ("exceeds incumbent", "ORDER"),
    ):
        if needle in words:
            return name
    raise AssertionError(f"an oracle refusal the driver has no word for: {exc!r}")


def _answer(oracle) -> str:
    try:
        return f"ok {oracle()}\n"
    except (TypeError, ValueError) as exc:
        return f"err {_status(exc)}\n"


def _mask(names) -> int:
    return sum(1 << _NAMES.index(name) for name in names)


def _scope_cases(scope: ExecutionScope, rng: random.Random) -> list:
    wire = _wire(scope)
    name = rng.choice(_NAMES)
    return [
        (f"canonical {wire}", scope.to_canonical_json),
        (f"digest {wire}", scope.digest),
        (f"component {_NAMES.index(name)} {wire}", lambda: scope.component_digest(name)),
        (f"undeclared {wire}", lambda: str(_mask(scope.undeclared()))),
    ]


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="ascii") as fh:
        fh.writelines(words + "\n" for words, _ in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    got = run.stdout.splitlines(keepends=True)
    want = [_answer(oracle) for _, oracle in cases]
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, cases[k][0][:300], g[:300], w[:300])
    assert len(got) == len(want), (len(got), len(want))
    return got


# --- generated values -----------------------------------------------------------------------------------------------

# Code points from every escape class `json.dumps` has: the short escapes, the other controls, the quote and the
# backslash, printable ASCII, DEL, Latin-1, the two- and three-octet edges, the BMP's last and past it to U+10FFFF.
_POINTS = (
    0x0,
    0x1,
    0x7,
    0x8,
    0x9,
    0xA,
    0xC,
    0xD,
    0x1F,
    0x20,
    0x22,
    0x27,
    0x2F,
    0x5C,
    0x7E,
    0x7F,
    0x80,
    0xA0,
    0xE9,
    0x7FF,
    0x800,
    0x2028,
    0xD7FF,
    0xE000,
    0xFFFD,
    0xFFFF,
    0x10000,
    0x1F600,
    0x10FFFF,
)


def _string(rng: random.Random, fault: float) -> str:
    out = []
    for _ in range(rng.randrange(0, 7)):
        r = rng.random()
        if r < fault:
            out.append(chr(rng.choice((0xD800, 0xDBFF, 0xDC00, 0xDFFF))))  # a lone surrogate
        elif r < 0.5:
            out.append(chr(rng.choice(_POINTS)))
        else:
            out.append(chr(rng.randrange(0x20, 0x7F)))
    return "".join(out)


def _integer(rng: random.Random, fault: float) -> int:
    r = rng.random()
    if r < fault:
        return rng.choice((1, -1)) * 10**MAX_DIGITS  # one digit too many
    if r < 0.05:
        return rng.choice((1, -1)) * (10**MAX_DIGITS - rng.randrange(1, 10))
    if r < 0.15:
        return rng.choice((1, -1)) * rng.getrandbits(rng.choice((63, 64, 65, 200)))
    return rng.randint(-1000, 1000)


def _scalar(rng: random.Random, fault: float):
    r = rng.random()
    if r < fault / 2:
        return rng.choice((0.5, float("nan"), object(), 1j))  # no written form
    pick = rng.randrange(6)
    if pick == 0:
        return rng.choice((None, True, False))
    if pick == 1:
        return _integer(rng, fault)
    if pick == 2:
        return bytes(rng.randrange(256) for _ in range(rng.randrange(0, 5)))
    return _string(rng, fault)


def _hashable(rng: random.Random, depth: int, fault: float):
    if depth < 3 and rng.random() < 0.25:
        members = [_hashable(rng, depth + 1, fault) for _ in range(rng.randrange(0, 3))]
        return tuple(members) if rng.random() < 0.5 else frozenset(members)
    while True:
        value = _scalar(rng, fault)
        if (
            not isinstance(value, float) or value == value
        ):  # NaN would make a set of one member twice
            return value


def _key(rng: random.Random, fault: float):
    r = rng.random()
    if r < fault:
        return rng.choice((1, 0.25, True, None, ("a", 1), frozenset({"a"}), b"k"))  # not a string
    if r < fault * 2:
        return rng.choice(("__set__", "__bytes__"))
    return _string(rng, fault)


def _value(rng: random.Random, depth: int, fault: float):
    if depth >= 4 or rng.random() < 0.4:
        return _scalar(rng, fault)
    kind = rng.randrange(4)
    n = rng.randrange(0, 4)
    if kind == 0:
        return [_value(rng, depth + 1, fault) for _ in range(n)]
    if kind == 1:
        return tuple(_value(rng, depth + 1, fault) for _ in range(n))
    if kind == 2:
        return {_key(rng, fault): _value(rng, depth + 1, fault) for _ in range(n)}
    members = {_hashable(rng, depth + 1, fault) for _ in range(n)}
    return members if rng.random() < 0.5 else frozenset(members)


def _nested(depth: int, kind: int):
    value: object = 0
    for _ in range(depth):
        value = ([value], {"k": value}, (value,))[kind]
    return value


def _generated_scope(rng: random.Random, fault: float) -> ExecutionScope:
    values = {
        name: (UNDECLARED if rng.random() < 0.4 else _value(rng, 0, fault)) for name in _NAMES
    }
    version = SCOPE_VERSION
    if rng.random() < 0.1:
        version = rng.choice(("", "ExecutionScopeV2", "Vé", "\U0001f600"))
    if rng.random() < fault / 4:
        version = "\udc80"
    return ExecutionScope(**values, version=version)


def _value_cases(rng: random.Random) -> list:
    cases = []
    for k in range(1500):
        cases += _scope_cases(_generated_scope(rng, 0.0 if k % 3 else 0.06), rng)
    # the nesting bound under each container, 64 deep and 65
    for kind in range(3):
        for depth in (MAX_DEPTH - 1, MAX_DEPTH, MAX_DEPTH + 1):
            cases += _scope_cases(ExecutionScope(W=_nested(depth, kind)), rng)
    cases += _scope_cases(ExecutionScope(A=frozenset({_nested(MAX_DEPTH - 1, 2)})), rng)
    cases += _scope_cases(ExecutionScope(A=frozenset({_nested(MAX_DEPTH, 2)})), rng)
    # the integer bound
    for value in (10**MAX_DIGITS - 1, -(10**MAX_DIGITS - 1), 10**MAX_DIGITS, -(10**MAX_DIGITS)):
        cases += _scope_cases(ExecutionScope(W=[value]), rng)
    # sets whose written order is not their members' `repr` order
    for value in ({(1, 2), 5}, {"b'x", "a"}, {9, 10}, {None, b"a", True, "x", 3, (), frozenset()}):
        cases += _scope_cases(ExecutionScope(A=value), rng)
    return cases


# --- the planner's scopes -------------------------------------------------------------------------------------------


def _planner_scopes() -> list:
    """(scope, the certificate's own digest of it): what `certify_schedule` and `certify_selection` bind to."""
    from dataclasses import replace

    from bcir.examples import PROGRAMS
    from bcir.gem.exact import certify_schedule, certify_selection
    from bcir.kbcir import TARGETS, optimize
    from bcir.kbcir.cost import Theta
    from bcir.kbcir.weights import ENERGY, PERF
    from bcir.kbcir.workload import Workload
    from bcir.tests.sweep_fixtures import random_module

    modules = [random_module(seed) for seed in range(6)]
    modules += [PROGRAMS[name]() for name in sorted(PROGRAMS)[:6]]
    out = []
    for module in modules:
        for target, weights in (
            (replace(TARGETS["x86_avx2"], affinity_domains=2), ENERGY),
            (TARGETS["x86_avx512"], PERF),
        ):
            theta = Theta.cool()
            base = optimize(module, target, theta, weights)
            for budget, workload in (
                (1, None),
                (2000, Workload(batch=4, concurrency=2, horizon=100)),
            ):
                cert = certify_schedule(
                    module, base, target, theta, weights, budget=budget, workload=workload
                )
                scope = scope_for(
                    module,
                    target,
                    theta,
                    weights,
                    workload=workload,
                    budget={"exact_search_expansions": budget},
                    objective={"name": "makespan", "artifact": "schedule_plan(mode=eft)"},
                )
                out.append((scope, cert.scope))
            cert = certify_selection(module, base, target, theta, weights)
            scope = scope_for(
                module,
                target,
                theta,
                weights,
                objective={"name": "min_plus", "artifact": "realize.optimize"},
                budget={"path_relaxations": cert.dispatch.spent},
            )
            out.append((scope, cert.scope))
    return out


# --- diff, the ladder, the gap --------------------------------------------------------------------------------------


def _diff_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(600):
        a = _generated_scope(rng, 0.0 if rng.random() < 0.85 else 0.06)
        moved = {name: _value(rng, 0, 0.0) for name in _NAMES if rng.random() < 0.2}
        b = ExecutionScope(
            **{name: moved.get(name, a.component(name)) for name in _NAMES}, version=a.version
        )
        if rng.random() < 0.1:
            b = ExecutionScope(
                **{name: b.component(name) for name in _NAMES}, version="ExecutionScopeV2"
            )
        if rng.random() < 0.15:
            b = ExecutionScope(**{name: a.component(name) for name in _NAMES}, version=a.version)
        cases.append((f"diff {_wire(a)} {_wire(b)}", lambda a=a, b=b: str(_mask_diff(a.diff(b)))))
    return cases


def _mask_diff(names) -> int:
    return 1 << 10 if names == ("version",) else _mask(names)


_TRUTHY = (True, 1, 80, "x", (95, 105), 0.5)
_FALSY = (False, 0, None, "", (), 0.0)
_FLAGS_KEYS = (
    "incumbent",
    "lower_bound",
    "proof",
    "candidate_census",
    "census_complete",
    "prediction_interval",
)


def _class_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(4000):
        evidence, flags = {}, []
        for key in _FLAGS_KEYS:
            r = rng.random()
            if r < 0.25:
                flags.append(0)
            elif r < 0.45:
                flags.append(0)
                evidence[key] = rng.choice(_FALSY)
            else:
                flags.append(1)
                evidence[key] = rng.choice(_TRUTHY)
        r = rng.random()
        if r < 0.3:
            coverage = -1
        elif r < 0.4:
            coverage, evidence["search_coverage"] = -1, None
        elif r < 0.6:
            coverage, evidence["search_coverage"] = 0, rng.choice((0.0, 0))
        else:
            coverage, evidence["search_coverage"] = 1, rng.choice((0.5, 1.0, 1))
        r = rng.random()
        stale = 0
        if r < 0.2:
            evidence["stale"] = rng.choice((None, 0))
        elif r < 0.6:
            stale = rng.choice((rng.randint(-5, 10**6), -(2**63), 2**63 - 1))
            evidence["stale"] = stale
        tenancy = "-"
        if rng.random() < 0.5:
            words = rng.choice(("shared", "dedicated", "", "été", "a b"))
            evidence["tenancy"] = words
            tenancy = "t" + words.encode("utf-8").hex()
        # the roots alone are read: a declared component may hold a value with no written form
        values = {}
        for name in _NAMES:
            r = rng.random()
            values[name] = UNDECLARED if r < 0.3 else ({"k": 1} if r < 0.9 else [0.5])
        scope = ExecutionScope(**values)
        words = " ".join(map(str, flags)) + f" {coverage} {stale} {tenancy}"

        def oracle(scope=scope, evidence=evidence):
            klass, why = certificate_class_allowed(scope, evidence)
            return f"{klass[-1]} {why.encode('utf-8').hex()}"

        cases.append((f"class {words} {_wire(scope)}", oracle))
    return cases


_I64 = (-(2**63), -(2**63) + 1, -(2**53) - 1, -1, 0, 1, 2**53 + 1, 2**63 - 2, 2**63 - 1)


def _bits(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"


def _gap_cases(rng: random.Random) -> list:
    cases = []
    for _ in range(6000):
        inc = rng.choice(_I64) if rng.random() < 0.2 else rng.randint(-(2**63), 2**63 - 1)
        if rng.random() < 0.3:
            inc = rng.randint(-(2**20), 2**20)
        r = rng.random()
        if r < 0.05:
            lb = min(2**63 - 1, inc + rng.randint(1, 10))  # above: a contradiction
        elif r < 0.15:
            lb = inc
        else:
            lb = rng.randint(-(2**63), inc)
        r = rng.random()
        if r < 0.4:
            eps = 1e-9
        elif r < 0.55:
            eps = float(abs(inc)) if inc else 1.0  # on |U|, or the float nearest it
        elif r < 0.6:
            eps = float(abs(inc)) + 0.5
        elif r < 0.7:
            eps = rng.choice((5e-324, 1e300, 2.0**63, 2.0**64, 2.0**53 + 2))
        elif r < 0.75:
            eps = rng.choice((0.0, -0.0, -1e-9, float("nan"), float("inf"), float("-inf")))
        else:
            eps = 10.0 ** rng.uniform(-300, 300)

        def oracle(inc=inc, lb=lb, eps=eps):
            g = gap(inc, lb, epsilon=eps)
            return f"{g['absolute']} {_bits(g['relative'])}"

        cases.append((f"gap {inc} {lb} {_bits(eps)}", oracle))
    return cases


# --- the tests ------------------------------------------------------------------------------------------------------


def test_the_cpp_written_form_is_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        cases = _value_cases(random.Random(17))
        got = _parity(exe, tmp, cases)
        texts = [
            line[3:-1]
            for (words, _), line in zip(cases, got)
            if words.startswith("canonical") and line[:3] == "ok "
        ]
        assert len(texts) > 800, len(texts)
        for text in texts:  # its own fixed point, by code that shares nothing with `_canonical`
            assert json.dumps(json.loads(text), sort_keys=True, separators=(",", ":")) == text
        for word in ("err INVALID", "err TEXT", "err KEY", "err DEPTH"):
            assert any(line.startswith(word) for line in got), word
        assert sum(line.startswith("ok ") for line in got) > 3 * len(got) // 4


def test_the_cpp_digests_the_planners_scopes():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(23)
        pairs = _planner_scopes()
        assert len(pairs) >= 60, len(pairs)
        cases = []
        for scope, bound in pairs:
            assert scope.digest() == bound, (
                "the scope rebuilt here is the one the certificate binds"
            )
            cases += _scope_cases(scope, rng)
        got = _parity(exe, tmp, cases)
        digests = {line[3:-1] for (words, _), line in zip(cases, got) if words.startswith("digest")}
        assert digests == {bound for _, bound in pairs}


def test_the_cpp_diff_and_ladder_and_gap_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(29)
        cases = _diff_cases(rng) + _class_cases(rng) + _gap_cases(rng)
        got = _parity(exe, tmp, cases)
        by_op: dict[str, list[str]] = {}
        for (words, _), line in zip(cases, got):
            by_op.setdefault(words.split()[0], []).append(line)
        assert {line.split()[1] for line in by_op["class"]} == {"1", "2", "3", "4"}
        assert {"ok 1024\n", "ok 0\n"} <= set(by_op["diff"])
        assert any(line not in ("ok 1024\n", "ok 0\n") for line in by_op["diff"])
        for word in ("err ORDER", "err INVALID", "ok 0 0000000000000000"):
            assert any(line.startswith(word) for line in by_op["gap"]), word


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_scope: OK", run.stdout
