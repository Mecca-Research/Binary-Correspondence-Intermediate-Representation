"""PORT-9, first slice: the ASN.1 front end's lexer, parser and printer in the hosted C++ library, at parity.

N7 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX5): `runtime/cpp/
bcir_asn1_front.cpp` behind `bcir_asn1_front.h` is `bcir/frontends/asn1/`'s lexer, parser and printer, and
`bcir_asn1_print_module` is `print_module(parse_module(text, source))`. The printed module is the round-trip law's
form of the tree, so equal text is an equal parse.

What holds it here:

- **Parity on text.** Every module the oracle reads, printed octet for octet as the oracle prints it, and every module
  it refuses, refused in the oracle's words at the oracle's position: IF-1's vendored corpus (and, given
  `BCIR_ASN1_SOURCES`, a directory of the fetched sources as `tools/asn1/corpus.py --sources` reads, the
  fetched corpus too), the repository's own modules, a list of constructs each named below, modules generated from
  the notation's grammar, token-level mutants of all of them (a module cut short, a token dropped, doubled or
  replaced by another of the same module) and character-level texts aimed at the lexer. A character outside ASCII is
  quoted by its escape on both rails (`ascii`, never `repr`, whose choice is the interpreter's Unicode database's), so
  the words are one text on every host.
- **The depth bound.** Each nesting form at BCIR_AF_MAX_DEPTH levels read by both; one past it refused by the ABI
  alone (the oracle still reads it); far past it refused by the ABI and by the oracle's RecursionError.
- **The facade's contracts** run in `test_asn1_front` itself: a worked module and its refusals pinned, every refusal
  of the ABI's own (ARG, SIZE, TEXT, DEPTH, CAPACITY), determinism and every allocation refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import random
import shutil
import subprocess
import tempfile

from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_front_fixtures as fx
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_subtype_gen as sg
from bcir.tests import (
    asn1_x680_rules,
    asn1_x680_values,
    asn1_x681_rules,
    asn1_x682_rules,
    asn1_x683_rules,
    asn1_x697_notation,
    test_asn1_x681,
    test_asn1_x682,
    test_asn1_x683,
)
from bcir.tests.handoff_fixtures import cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library unit it links: seam_tests/test_asn1_front's closure in runtime/manifest.json
_SOURCES = ("test_asn1_front.cpp", "bcir_asn1_front.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers
_MAX_DEPTH = 160  # BCIR_AF_MAX_DEPTH

_OK, _SYNTAX, _DEPTH = 0, 1, 4


# One build per process for the same sources: the tests share it, and a source changed between them -- a fault the red
# sweep injects, in a process of its own -- is built afresh, since the key is the sources' octets.
_BUILT: dict[str, str] = {}
_INPUTS = (
    os.path.join(_CPP, "bcir_asn1_front.h"),
    os.path.join(_CPP, "bcir_asn1_parse.hpp"),
    os.path.join(_CPP, "bcir_asn1_print.hpp"),
    os.path.join(_CPP, "bcir_solver.hpp"),
    os.path.join(_C, "bcir_host_alloc.h"),
)


def _build() -> str | None:
    """`test_asn1_front` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    key = hashlib.sha256(" ".join((_CXX, *_FLAGS)).encode())
    for path in (*_INPUTS, *(os.path.join(_CPP, s) for s in _SOURCES)):
        with open(path, "rb") as fh:
            key.update(fh.read())
    cached = _BUILT.get(key.hexdigest())
    if cached and os.path.isfile(cached):
        return cached
    home = tempfile.mkdtemp(prefix="bcir-asn1-front-")
    atexit.register(shutil.rmtree, home, True)
    exe = os.path.join(home, "test_asn1_front" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_asn1_front did not build: {exc}") from exc
    assert built.returncode == 0, f"test_asn1_front did not build:\n{built.stderr[-3000:]}"
    _BUILT[key.hexdigest()] = exe
    return exe


# --- the oracle, and the comparison -----------------------------------------------------------------------------


def _oracle(text: str, source: str) -> tuple[int, str]:
    try:
        return _OK, print_module(parse_module(text, source))
    except Asn1SyntaxError as exc:
        return _SYNTAX, str(exc)
    except RecursionError:
        return _DEPTH, ""


def _answers(exe: str, tmp: str, cases: list[tuple[str, str]]) -> list[tuple[int, str]]:
    path = os.path.join(tmp, "cases.txt")
    # LF on every host: the driver reads octets, and a text-mode write on Windows ends each line CRLF
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for source, text in cases:
            fh.write(
                source.encode("utf-8").hex() + " " + (text.encode("utf-8").hex() or "-") + "\n"
            )
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stderr[-2000:]
    lines = run.stdout.splitlines()
    assert len(lines) == len(cases), (len(lines), len(cases))
    out = []
    for line in lines:
        status, length, octets = line.split(" ")
        text = bytes.fromhex(octets).decode("utf-8") if octets != "-" else ""
        assert int(length) == len(text.encode("utf-8")), line[:200]
        out.append((int(status), text))
    return out


def _parity(exe: str, tmp: str, cases: list[tuple[str, str]]) -> dict[int, int]:
    """Every case's answer is the oracle's; returns how many of each status the oracle gave (so a caller can hold
    a corpus to reading as well as refusing)."""
    got = _answers(exe, tmp, cases)
    seen: dict[int, int] = {}
    for (source, text), (status, words) in zip(cases, got):
        want = _oracle(text, source)
        seen[want[0]] = seen.get(want[0], 0) + 1
        if (status, words) == want:
            continue
        raise AssertionError(
            f"{source}: the C++ front end answered {status} {words[:400]!r}, the oracle {want[0]} {want[1][:400]!r}"
            f"\n--- text ---\n{text[:1500]}"
        )
    return seen


# --- the tests ------------------------------------------------------------------------------------------------------


def test_the_cpp_front_end_prints_the_corpus_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        cases = fx.corpus()
        seen = _parity(exe, tmp, cases)
        # the corpus is read, not only refused: IF-2 left most of it compiling, and all of the repository's own
        assert seen.get(_OK, 0) >= len(cases) * 3 // 4, seen


def test_the_cpp_front_end_reads_each_construct_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        cases = list(fx.CONSTRUCTS) + asn1_x680_rules.modules() + asn1_x681_rules.modules()
        cases += test_asn1_x681.worked()
        cases += [module for _, modules in asn1_x681_rules.SETS for module in modules]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 500 and seen.get(_SYNTAX, 0) >= 190, seen


def test_the_cpp_front_end_reads_subtype_constraints_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        cases = asn1_x680_values.modules()
        cases += [("s", gen.text) for gen in sg.subtype_modules(500, seed=33)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 570, seen
        rng = random.Random(34)
        cases = [m for source, text in cases for m in fx.mutants(source, text, rng, 6)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_SYNTAX, 0) >= len(cases) // 2 and seen.get(_OK, 0) >= 120, seen


def test_the_cpp_front_end_reads_table_and_contents_constraints_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        sets = [*asn1_x682_rules.SETS, *asn1_x682_rules.NO_SETS]
        cases = asn1_x682_rules.modules() + test_asn1_x682.worked()
        cases += [module for _, modules, *_ in sets for module in modules]
        cases += [("r", gen.text) for gen in lf.relation_modules(500, 28)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 400 and seen.get(_SYNTAX, 0) >= 200, seen
        rng = random.Random(29)
        cases = [m for source, text in cases for m in fx.mutants(source, text, rng, 6)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_SYNTAX, 0) >= len(cases) // 2 and seen.get(_OK, 0) >= 200, seen


def test_the_cpp_front_end_reads_parameterized_assignments_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        sets = [*asn1_x683_rules.SETS, *asn1_x683_rules.NO_SETS]
        cases = asn1_x683_rules.modules() + test_asn1_x683.worked()
        cases += [module for _, modules, *_ in sets for module in modules]
        cases += [(m.name, m.text) for mods, _ in lf.template_modules(150, 24) for m in mods]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 650 and seen.get(_SYNTAX, 0) >= 12, seen
        rng = random.Random(25)
        cases = [m for source, text in cases for m in fx.mutants(source, text, rng, 6)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_SYNTAX, 0) >= len(cases) // 2 and seen.get(_OK, 0) >= 200, seen


def test_the_cpp_front_end_reads_encoding_instructions_as_the_oracle_does():
    """X.680 31.3 and 54, X.697 8 to 13: each module of the rows, those made at random, and mutants of both."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        cases = [module for _, modules in asn1_x697_notation.sets(60) for module in modules]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 600 and seen.get(_SYNTAX, 0) >= 40, seen
        rng = random.Random(35)
        cases = [m for source, text in cases for m in fx.mutants(source, text, rng, 6)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_SYNTAX, 0) >= len(cases) // 2 and seen.get(_OK, 0) >= 200, seen


def test_the_cpp_front_end_reads_generated_modules_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        cases = fx.generated(600, seed=9)
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 550, seen  # legal modules: what is refused is the mutants'


def test_the_cpp_front_end_refuses_mutants_where_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        rng = random.Random(11)
        bases = fx.corpus() + list(fx.CONSTRUCTS) + fx.generated(150, seed=10)
        cases = [m for source, text in bases for m in fx.mutants(source, text, rng, 16)]
        seen = _parity(exe, tmp, cases)
        assert seen.get(_SYNTAX, 0) >= len(cases) // 3 and seen.get(_OK, 0) >= len(cases) // 12, (
            seen
        )


def test_the_cpp_lexer_is_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        cases = fx.lexical(4000, seed=12)
        seen = _parity(exe, tmp, cases)
        assert seen.get(_OK, 0) >= 100, seen


_NODE = "KLS ::= CLASS { &n INTEGER OPTIONAL, &o KLS OPTIONAL }"


def _nested(form: str, depth: int) -> str:
    if form == "object":
        return f"{fx.H}{_NODE}\no KLS ::= {'{ &o ' * depth}{{ }}{' }' * depth}\nEND\n"
    if form == "object set":
        return f"{fx.H}{_NODE}\nS KLS ::= {{ {'(' * depth}o{')' * depth} }}\nEND\n"
    if form == "syntax":
        return f"{fx.H}{_NODE} WITH SYNTAX {{ {'[' * depth}N &n{']' * depth} }}\nEND\n"
    if form == "sequence":
        return fx.H + "T ::= " + "SEQUENCE { a " * depth + "INTEGER" + " }" * depth + "\nEND\n"
    if form == "value":
        return fx.H + "v Values ::= " + "{ " * depth + "1" + " }" * depth + "\nEND\n"
    if form == "constraint":
        return fx.H + "T ::= INTEGER " + "(" * depth + "1" + ")" * depth + "\nEND\n"
    return fx.H + "T ::= " + "".join(f"[{k}] " for k in range(depth)) + "NULL\nEND\n"


# The readings a form takes beside its levels: the leaf (INTEGER, 1, NULL, an object in braces, a set's elements), and
# for a constraint the constrained type and the constraint around its parentheses.
_BESIDE = {
    "sequence": 1,
    "value": 1,
    "constraint": 2,
    "tag": 1,
    "object": 1,
    "object set": 1,
    "syntax": 0,
}
# What the oracle's parser reads without nesting: an object's text, and the groups of a syntax. Its lowering goes into
# them, as this ABI's does, whose bound is asked where they are first read.
_READ_FLAT = {"object", "syntax"}


def test_the_depth_bound_is_declared_where_it_falls():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        last = {
            form: _MAX_DEPTH - beside for form, beside in _BESIDE.items()
        }  # the deepest the ABI reads
        within = [(f"{form}@{d}", _nested(form, d)) for form, d in last.items()]
        past = [(f"{form}@{d + 1}", _nested(form, d + 1)) for form, d in last.items()]
        far = [(f"{form}@2000", _nested(form, 2000)) for form in _BESIDE]
        _parity(exe, tmp, within)  # both read it, alike
        for (source, text), (status, words) in zip(past + far, _answers(exe, tmp, past + far)):
            assert (status, words) == (_DEPTH, ""), (source, status, words[:200])
        # the ABI's own bound: one past it the oracle still reads; far past it, the oracle's stack is spent too
        assert [_oracle(text, source)[0] for source, text in past] == [_OK] * len(past)
        spent = [_OK if form in _READ_FLAT else _DEPTH for form in _BESIDE]
        assert [_oracle(text, source)[0] for source, text in far] == spent


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build()
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_asn1_front: OK", run.stdout
