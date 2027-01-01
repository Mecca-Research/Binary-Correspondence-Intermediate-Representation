"""PORT-9, second slice: the ASN.1 front end's lowering and IF-1's census in the hosted C++ library, at parity.

N7 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX5): `runtime/cpp/
bcir_asn1_lower.cpp` behind `bcir_asn1_lower.h` is `bcir/frontends/asn1/lower.py` with `corpus.py`'s `census`,
`type_inventory` and `inventory_digest`, and `bcir_asn1_census` is `census(modules, order)`. A compiled row carries
the module's type-inventory digest -- every type's class, tags, constraint, members, DEFAULT values and tables -- so
an equal digest is an equal lowering; a refused row carries the stage and the oracle's words.

What holds it here:

- **Parity on the census.** Every row the oracle's, and every compiled module's inventory line for line: IF-1's
  corpus censused whole (and, given `BCIR_ASN1_SOURCES`, the fetched corpus with it), the repository's own modules,
  the named constructs, modules generated from the lowering's own decisions (`asn1_lower_fixtures`: tags, automatic
  tagging, constraints with named bounds, DEFAULT values of every kind, COMPONENTS OF, selection types, recursion,
  X.683 templates, X.681 objects and tables, open type values) and sets of modules that import one another, around
  cycles and through re-exports, and token mutants of all of them -- a corpus module's mutant censused with the
  modules it imports.
- **The tree.** `bcir_asn1_ast_key` is `lower._key(parse_module(...))` over the same texts: the parse tree the
  lowering reads, field for field.
- **The depth bound.** Chains of definitions, types, classes, objects and object sets each needing the next, within
  what the oracle lowers (Python's stack ends one of components past 160), lowered alike; far past it, the call refused
  with BCIR_AF_ERR_DEPTH where the oracle's census writes a crash row of RecursionError's -- and any case of the others
  the oracle crashes on so is held to the same refusal.
- **The facade's contracts** run in `test_asn1_lower` itself: a worked census pinned, every refusal of the ABI's own
  (ARG, SIZE, TEXT, DEPTH, CAPACITY), determinism, every allocation of a run refused in turn and no allocation
  outside the caller's.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import atexit
import collections
import functools
import hashlib
import importlib
import itertools
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile

from bcir.frontends.asn1 import corpus as asn1_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.parser import USER_DEFINED_BESIDE, parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import (
    asn1_definition_gen,
    asn1_x680_rules,
    asn1_x680_values,
    asn1_x681_rules,
    asn1_x682_rules,
    asn1_x683_rules,
    asn1_x693_rows,
    asn1_x697_notation,
    test_asn1_definitions,
    test_asn1_order,
    test_asn1_time_types,
    test_asn1_x681,
    test_asn1_x682,
    test_asn1_x682_values,
    test_asn1_x683,
)
from bcir.tests import asn1_earlier_rows
from bcir.tests import asn1_expansion_fixtures as ef
from bcir.tests import asn1_front_fixtures as fx
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests import asn1_order_gen as og
from bcir.tests import asn1_subtype_gen as sg
from bcir.tests.handoff_fixtures import compiler, cxx_compiler

asn1_lower = importlib.import_module(
    "bcir.frontends.asn1.lower"
)  # the module: the package re-exports `lower`

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library units it links: seam_tests/test_asn1_lower's closure in runtime/manifest.json
# (bcir_solver, and the runtime's one SHA-256 from bcir_base)
_SOURCES = ("test_asn1_lower.cpp", "bcir_asn1_lower.cpp")
_C_SOURCES = ("bcir_sha256.c",)
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers
_CC = compiler()
_INPUTS = tuple(
    os.path.join(_CPP, h)
    for h in (
        "bcir_asn1_lower.h",
        "bcir_asn1_front.h",
        "bcir_asn1_parse.hpp",
        "bcir_asn1_print.hpp",
        "bcir_asn1_model.hpp",
        "bcir_asn1_values.hpp",
        "bcir_solver.hpp",
    )
) + (os.path.join(_C, "bcir_host_alloc.h"), os.path.join(_C, "bcir_sha256.h"))

_OK, _SYNTAX, _DEPTH = 0, 1, 4

_BUILT: dict[str, str] = {}


#: How many functions the C++ front end calls to read the modules of each FILE..., which stand there with a form feed
#: between them, and how much it says they stand for together. The compiler has each function report that it is entered;
#: this one's own do not.
_COUNTER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bcir_asn1_lower.h"
#define QUIET __attribute__((no_instrument_function))
static unsigned long long calls;
static char text[1 << 20], out[1 << 24];
static bcir_asn1_module set[512];
QUIET void __cyg_profile_func_enter(void *function, void *from) { (void)function, (void)from, ++calls; }
QUIET void __cyg_profile_func_exit(void *function, void *from) { (void)function, (void)from; }
int main(int count, char **files) {
  for (int k = 1; k < count; ++k) {
    FILE *file = fopen(files[k], "rb");
    size_t len = 0, octets = file ? fread(text, 1, sizeof text, file) : 0;
    if (!file || fclose(file)) return 1;
    size_t many = 0, read = 0;
    for (char *at = text, *next; at < text + octets; at = next + 1) {
      next = memchr(at, '\f', octets - (size_t)(at - text));
      if (!next) next = text + octets;
      if (many == sizeof set / sizeof *set) return 1;
      set[many++] = (bcir_asn1_module){"s", 1, at, strcspn(at, " "), at, (size_t)(next - at)};
    }
    calls = 0;
    bcir_af_status s = bcir_asn1_census(set, many, NULL, 0, BCIR_AL_INVENTORY | BCIR_AL_ABSENT, NULL, out, sizeof out - 1, &len);
    unsigned long long made = calls;
    out[s == BCIR_AF_OK ? len : 0] = 0;
    long long size = 0;
    for (const char *each = out; (each = strstr(each, "\nN ")); ++read) size += strtoll(each += 3, NULL, 10);
    printf("%llu %lld\n", made, read == many ? size : -1);
  }
  return 0;
}
"""


def _reports_calls() -> tuple[str, ...]:
    """The options with which a build has each function report that it is entered; `BCIR_AL_LONG_PART`, past which the
    inventory gives a part by its digest, is low, so that this begins with a module of a few parts already."""
    said = subprocess.run([_CXX, "--version"], capture_output=True, text=True, timeout=60).stdout
    each = "-finstrument-functions-after-inlining" if "clang" in said else "-finstrument-functions"
    return "-std=c++23", "-O0", each, "-DBCIR_AL_LONG_PART=64"


def _compile(argv: list[str], what: str) -> None:
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"{what} did not build: {exc}") from exc
    assert built.returncode == 0, f"{what} did not build:\n{built.stderr[-3000:]}"


def _build(counting: bool = False) -> str | None:
    """`test_asn1_lower` built as the gate builds it or, `counting`, the front end under `_COUNTER`; None without the
    compilers or a source checkout. One build per process for the same sources (the key is their octets, so a fault the
    red sweep injects is built afresh)."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or _CC is None or not _is_source_checkout():
        return None
    flags = _reports_calls() if counting else _FLAGS
    key = hashlib.sha256(" ".join((_CXX, _CC, *flags)).encode())
    for path in (
        *_INPUTS,
        *(os.path.join(_CPP, s) for s in _SOURCES),
        *(os.path.join(_C, s) for s in _C_SOURCES),
    ):
        with open(path, "rb") as fh:
            key.update(fh.read())
    cached = _BUILT.get(key.hexdigest())
    if cached and os.path.isfile(cached):
        return cached
    home = tempfile.mkdtemp(prefix="bcir-asn1-lower-")
    atexit.register(shutil.rmtree, home, True)
    sources = [os.path.join(_C, source) for source in _C_SOURCES]
    if counting:
        sources.append(os.path.join(home, "counter.c"))
        with open(sources[-1], "w", encoding="ascii", newline="\n") as fh:
            fh.write(_COUNTER)
    objects = []
    for source in sources:
        objects.append(os.path.join(home, os.path.basename(source) + ".o"))
        argv = [_CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", _C, "-I", _CPP, "-c"]
        _compile([*argv, source, "-o", objects[-1]], source)
    name = "counter" if counting else "test_asn1_lower"
    exe = os.path.join(home, name + (".exe" if os.name == "nt" else ""))
    units = [os.path.join(_CPP, s) for s in (_SOURCES[1:] if counting else _SOURCES)]
    _compile([_CXX, *flags, "-I", _C, "-I", _CPP, *units, *objects, "-o", exe], name)
    _BUILT[key.hexdigest()] = exe
    return exe


# --- the driver --------------------------------------------------------------------------------------------------


def _hex(text: str) -> str:
    return text.encode("utf-8").hex() or "-"


def _with_at_most(octets: int, of: str):
    """What a process does before it is another program, so that this one has no more `of` a "STACK", or of memory all in
    all ("AS"); None where the host does not say how much one has."""
    try:
        import resource
    except ImportError:
        return None
    limit = getattr(resource, f"RLIMIT_{of}")
    _soft, hard = resource.getrlimit(limit)
    if hard != resource.RLIM_INFINITY and hard < octets:
        return None
    return functools.partial(resource.setrlimit, limit, (octets, hard))


def _run(exe: str, lines: list[str], before=None) -> list[tuple[int, str]]:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cases.txt")
        with open(
            path, "w", encoding="ascii", newline="\n"
        ) as fh:  # LF on every host: the driver reads octets
            for line in lines:
                fh.write(line + "\n")
        run = subprocess.run(
            [exe, path], capture_output=True, text=True, timeout=3600, preexec_fn=before
        )
    assert run.returncode == 0, (run.returncode, run.stderr[-2000:])
    out = []
    for line in run.stdout.splitlines():
        status, length, octets = line.split(" ")
        text = bytes.fromhex(octets).decode("utf-8") if octets != "-" else ""
        assert int(length) == len(text.encode("utf-8")) or int(status) not in (_OK, _SYNTAX), line[
            :200
        ]
        out.append((int(status), text))
    assert len(out) == len(lines), (len(out), len(lines))
    return out


#: What the C++ front end calls each form of an earlier edition (`parser.EARLIER`): BCIR_AL_READ_*.
_READS = {USER_DEFINED_BESIDE: 1}


def _census_line(modules: list, order: list[str] | None, absent: bool = False) -> str:
    """A census for the driver: `bcir_asn1_census`, or `bcir_asn1_census_read` where a module names a form of an
    earlier edition, which then says of each module how it is read."""
    flags = 3 if absent else 1  # BCIR_AL_INVENTORY, and BCIR_AL_ABSENT
    earlier = any(m.earlier for m in modules)
    mode = "census-read" if earlier else "census"
    parts = [mode, str(flags), _hex("\n".join(order or [])), str(len(modules))]
    for m in modules:
        parts += [_hex(m.source), _hex(m.name), _hex(m.text)]
        if earlier:
            parts.append(str(sum(_READS[name] for name in m.earlier)))
    return " ".join(parts)


def _parse(text: str) -> tuple[dict, dict[str, list[str]]]:
    """Each module's row, and the lines under it."""
    rows: dict = {}
    under: dict[str, list[str]] = {}
    for line in text.split("\n")[:-1]:
        if line.startswith("M "):
            key, row = line[2:].split(" ", 1)
            key = json.loads(key)
            rows[key], under[key] = json.loads(row), []
        else:
            under[key].append(line)
    return rows, under


def _oracle(
    modules: list, order: list[str] | None, absent: bool = False
) -> tuple[dict, dict[str, list[str]]]:
    """`census(modules, order)`, and what stands under a compiled module's row and no other: how much its definitions
    stand for, and its `type_inventory`."""
    lowered: dict = {}
    rows = asn1_corpus.census(modules, order, lowered, absent)
    return rows, {
        key: [f"N {made.size}", *(f"I {line}" for line in asn1_corpus.type_inventory(made))]
        for key, made in lowered.items()
    }


def _spent(rows: dict) -> bool:
    """The oracle's census met its interpreter's stack: a crash row of RecursionError's (L1 keeps it a row)."""
    return any(
        r["status"] == "refused" and r["message"].startswith("RecursionError")
        for r in rows.values()
    )


def _parity(
    exe: str, cases: list[tuple[list, list[str] | None]], absent: bool = False
) -> dict[str, int]:
    """Every row of every case the oracle's; returns how many rows of each status the oracle gave."""
    got = _run(exe, [_census_line(mods, order, absent) for mods, order in cases])
    seen: dict[str, int] = {}
    for (mods, order), (status, text) in zip(cases, got):
        want, below = _oracle(mods, order, absent)
        if status == _DEPTH and _spent(
            want
        ):  # past Python's stack: the ABI's own bound refuses the call whole
            continue
        assert status == _OK, (status, [m.key for m in mods])
        rows, under = _parse(text)
        assert list(rows) == list(want), (
            list(rows),
            list(want),
        )  # one row per module, in input order
        for key, row in want.items():
            seen[row["status"]] = seen.get(row["status"], 0) + 1
            mine = rows[key]
            if mine == row and under[key] == below.get(key, []):
                continue
            lines = itertools.zip_longest(under[key], below.get(key, []), fillvalue="nothing")
            apart = next(
                (f"\n  C++    {a[:600]}\n  oracle {b[:600]}" for a, b in lines if a != b), ""
            )
            raise AssertionError(
                f"{key}: the C++ census wrote {json.dumps(mine)[:600]}, the oracle {json.dumps(row)[:600]}{apart}"
                + "".join(f"\n--- {m.key} ---\n{m.text[:1500]}" for m in mods if m.key == key)
            )
    return seen


def _single(name: str, text: str) -> tuple[list, None]:
    return [asn1_corpus.Module("s", name, text)], None


def _corpus() -> tuple[list, list[str]]:
    modules = [
        asn1_corpus.Module(k.split("/", 1)[0], k.split("/", 1)[1], t)
        for k, t in fx.corpus()
        if not k.startswith("bcir/")
    ]
    return modules, [s["id"] for s in asn1_corpus.load_manifest()["sources"]]


def _closure(modules: list, key: str) -> list:
    """The module `key` and every corpus module it imports, directly or through others, by name."""
    by_name: dict = {}
    for m in modules:
        by_name.setdefault(m.name, []).append(m)
    out, pending = {}, [m for m in modules if m.key == key]
    while pending:
        m = pending.pop()
        if m.key in out:
            continue
        out[m.key] = m
        try:
            node = parse_module(m.text, m.key)
        except Asn1SyntaxError:
            continue
        for item in node.imports:
            pending.extend(by_name.get(item.module, []))
    return [m for m in modules if m.key in out]


# --- the tests ------------------------------------------------------------------------------------------------------


def test_the_cpp_census_is_the_oracles_over_the_corpus():
    exe = _build()
    if exe is None:
        return
    modules, order = _corpus()
    repository = [_single(k.split("/")[-1], t) for k, t in fx.corpus() if k.startswith("bcir/")]
    seen = _parity(exe, [(modules, order)] + repository)
    # the corpus is compiled, not only refused: IF-2 left most of it compiling, and all of the repository's own
    assert seen.get("compiled", 0) >= (len(modules) + len(repository)) // 2, seen


def test_the_cpp_census_is_the_oracles_over_each_construct():
    exe = _build()
    if exe is None:
        return
    constructs = list(fx.CONSTRUCTS) + asn1_x680_rules.modules() + asn1_x681_rules.modules()
    seen = _parity(exe, [_single(f"c{k}", text) for k, (_, text) in enumerate(constructs)])
    assert seen.get("compiled", 0) >= 220 and seen.get("refused", 0) >= 430, seen
    worked = (
        test_asn1_x681.worked()
    )  # whose tables and values are known, not only that they compile
    seen = _parity(exe, [_single(f"w{k}", text) for k, (_, text) in enumerate(worked)])
    assert set(seen) == {"compiled"} and seen["compiled"] >= 300, seen


def test_the_cpp_census_is_the_oracles_over_objects_whatever_the_order():
    """X.681: the modules that use one another's classes, objects and sets, in every order they can be read in, and
    generated ones, their assignments in two orders."""
    exe = _build()
    if exe is None:
        return
    for table, statuses in (
        (asn1_x681_rules.SETS, {"compiled"}),
        (asn1_x681_rules.NO_SETS, {"compiled", "refused"}),
    ):
        cases = _in_each_order(modules for _, modules, *_ in table)
        seen = _parity(exe, cases)
        assert set(seen) == statuses and sum(seen.values()) >= 2 * len(cases) >= 30, seen
    for order in (0, 1):
        seen = _parity(
            exe, [_single(*case) for case in lf.object_modules(300, seed=15, order=order)]
        )
        assert seen.get("compiled", 0) >= 120 and seen.get("refused", 0) >= 80, seen


def _in_each_order(sets) -> list[tuple[list, None]]:
    """The modules of each of `sets` in every order they can be read in."""
    return [
        ([asn1_corpus.Module("s", name, text) for name, text in order], None)
        for modules in sets
        for order in itertools.permutations(modules)
    ]


def test_the_cpp_census_is_the_oracles_over_subtypes():
    """X.680 51: the modules whose types' values are known, each constraint with what it holds; generated ones, whose
    types lead back to one another through their constraints, in three orders of the assignments; and mutants. And sets
    of strings within one another, whose characters and sizes say which values a constraint after them may name."""
    exe = _build()
    if exe is None:
        return
    values = asn1_x680_values.modules()
    seen = _parity(exe, [_single(f"v{k}", text) for k, (_, text) in enumerate(values)])
    assert set(seen) == {"compiled"} and seen["compiled"] >= 80, seen
    drawn, rng = sg.subtype_modules(500, seed=31), random.Random(32)
    texts = [
        gen.in_order(order)
        for gen in drawn
        for lines in (range(len(gen.lines)),)
        for order in (lines, lines[::-1], rng.sample(lines, len(lines)))
    ]
    seen = _parity(exe, [_single("s", text) for text in texts])
    assert seen.get("compiled", 0) >= 600 and seen.get("refused", 0) >= 500, seen
    bodies = [body for body, _ in sg.READ_MEANWHILE] + list(sg.RINGS)
    lines = [body.split("\n") for body in bodies for _ in range(12)]
    texts = [asn1_x680_rules.module("\n".join(rng.sample(one, len(one)))) for one in lines]
    seen = _parity(exe, [_single("s", text) for text in texts])
    assert set(seen) == {"compiled"}, seen
    seen = _parity(exe, [_single("s", gen.text) for gen in sg.string_modules(1500, seed=34)])
    assert seen.get("compiled", 0) >= 800 and seen.get("refused", 0) >= 400, seen
    cases = [
        _single("m", mutant)
        for text in [text for _, text in values] + texts[:450:3]
        for _, mutant in fx.mutants("m", text, rng, 6)
    ]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 25 and seen.get("refused", 0) >= len(cases) // 2, seen


def test_the_cpp_census_is_the_oracles_over_two_definitions_of_a_type():
    """X.680 Annex C: random pairs of definitions (`asn1_definition_gen`): a value of the one named where the other is
    asked for, and each a contained subtype of the other."""
    exe = _build()
    if exe is None:
        return
    uses = "T ::= SEQUENCE { x B DEFAULT one }", "U ::= B (A)", "V ::= A (B)"
    pairs = asn1_definition_gen.definition_pairs(600, seed=82)
    seen = _parity(exe, [_single("d", pair.module(use)) for pair in pairs for use in uses])
    assert seen.get("compiled", 0) >= 900 and seen.get("refused", 0) >= 400, seen
    two = [
        asn1_corpus.Module("s", name, text) for name, text, _ in test_asn1_definitions.BOTH_WRONG
    ]
    assert _parity(exe, [(two, None), (two[::-1], None)]) == {"refused": 4}


def test_the_cpp_census_is_the_oracles_over_table_and_contents_constraints():
    """X.682: each rule's module, those whose meaning `test_asn1_x682` and `test_asn1_x682_values` work out, the modules that
    use one another's sets in every order they can be read in, and components related to others in generated structures;
    with mutants."""
    exe = _build()
    if exe is None:
        return
    rules = asn1_x682_rules.modules()
    seen = _parity(exe, [_single(f"t{k}", text) for k, (_, text) in enumerate(rules)])
    assert seen.get("compiled", 0) >= 120 and seen.get("refused", 0) >= 150, seen
    worked = [text for _, text in test_asn1_x682.worked()]
    worked += [text for text, _, _ in test_asn1_x682_values.columns()]
    seen = _parity(exe, [_single(f"w{k}", text) for k, text in enumerate(worked)])
    assert set(seen) == {"compiled"} and seen["compiled"] >= 24, seen
    seen = _parity(exe, _in_each_order(modules for _, modules in asn1_x682_rules.SETS))
    assert set(seen) == {"compiled"} and seen["compiled"] >= 24, seen
    seen = _parity(exe, _in_each_order(modules for _, modules, _ in asn1_x682_rules.NO_SETS))
    assert seen.get("compiled", 0) >= 5 and seen.get("refused", 0) >= 10, seen
    drawn = [gen.text for gen in lf.relation_modules(900, seed=26)]
    seen = _parity(exe, [_single("r", text) for text in drawn])
    assert seen.get("compiled", 0) >= 250 and seen.get("refused", 0) >= 400, seen
    rng = random.Random(27)
    cases = [
        _single("m", mutant)
        for text in [text for _, text in rules] + drawn[:150]
        for _, mutant in fx.mutants("m", text, rng, 6)
    ]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 25 and seen.get("refused", 0) >= len(cases) // 2, seen


def test_the_cpp_census_is_the_oracles_over_parameterized_assignments():
    """X.683: each rule's module, and those whose meaning `test_asn1_x683` works out."""
    exe = _build()
    if exe is None:
        return
    rules = asn1_x683_rules.modules()
    seen = _parity(exe, [_single(f"p{k}", text) for k, (_, text) in enumerate(rules)])
    assert seen.get("compiled", 0) >= 120 and seen.get("refused", 0) >= 160, seen
    worked = test_asn1_x683.worked()
    seen = _parity(exe, [_single(f"w{k}", text) for k, (_, text) in enumerate(worked)])
    assert set(seen) == {"compiled"} and seen["compiled"] >= 70, seen


def test_the_cpp_census_is_the_oracles_over_templates_whatever_the_order():
    """X.683 9.8: templates one module writes and another uses, in every order the two are read in; the types that lead
    back to themselves by way of one; and generated templates handed one another's dummies."""
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, _in_each_order(modules for _, modules in asn1_x683_rules.SETS))
    assert set(seen) == {"compiled"} and seen["compiled"] >= 100, seen
    seen = _parity(exe, _in_each_order(modules for _, modules, _ in asn1_x683_rules.NO_SETS))
    assert seen.get("compiled", 0) >= 40 and seen.get("refused", 0) >= 80, seen
    seen = _parity(exe, _in_each_order(modules for modules, _ in asn1_x683_rules.recursive()))
    assert set(seen) == {"compiled"} and seen["compiled"] >= 600, seen
    drawn = [modules for modules, _ in lf.template_modules(200, seed=21)]
    seen = _parity(exe, [(order, None) for mods in drawn for order in (mods, mods[::-1])])
    assert set(seen) == {"compiled"} and seen["compiled"] >= 600, seen
    seen = _parity(exe, [_single("r", text) for text, _ in lf.ring_modules(300, seed=21)])
    assert seen["compiled"] >= 60 and seen["refused"] >= 60, seen


def test_the_cpp_census_is_the_oracles_over_encoding_instructions():
    """X.697 8 to 13: what each type of a module ends with, which the inventory has: the rows, the modules made at
    random, those spelled out and those without a single instruction, in two orders each."""
    exe = _build()
    if exe is None:
        return
    cases, rng = [], random.Random(36)
    for _, modules in asn1_x697_notation.sets(80):
        taken = [asn1_corpus.Module("s", name, text) for name, text in modules]
        cases += [(taken, None), (rng.sample(taken, len(taken)), None)]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 1500 and seen.get("refused", 0) >= 150, seen


def test_the_cpp_census_is_the_oracles_over_mutants_of_encoding_instructions():
    exe = _build()
    if exe is None:
        return
    cases, rng = [], random.Random(37)
    for _, modules in asn1_x697_notation.sets(25):
        for k, (name, text) in enumerate(modules):
            for _, mutant in fx.mutants(name, text, rng, 5):
                changed = [*modules[:k], (name, mutant), *modules[k + 1 :]]
                cases.append(([asn1_corpus.Module("s", *one) for one in changed], None))
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 100 and seen.get("refused", 0) >= len(cases) // 2, seen


def test_the_cpp_census_is_the_oracles_whatever_the_order_of_the_assignments():
    """The modules of the rules of X.680 to X.683, their assignments the other way round and shuffled: the oracle's
    verdict is the same (its own tests ask), and the twin's words are the oracle's for each order."""
    exe = _build()
    if exe is None:
        return
    for rules in (asn1_x680_rules, asn1_x681_rules, asn1_x682_rules, asn1_x683_rules):
        drawn = lf.in_other_orders(rules.rules(), seed=16)
        seen = _parity(exe, [_single(f"o{k}", text) for k, (_, text, *_) in enumerate(drawn)])
        assert seen.get("compiled", 0) >= 100 and seen.get("refused", 0) >= 90, seen


def test_the_cpp_census_calls_a_type_what_the_oracle_does():
    """X.680 26.10, X.681 14.10, 14.12, 15.6: a type that is written in each way there is, in a list, a string and an object, the
    assignments in several orders, and one of another module in both orders of the two. An inventory has the names."""
    exe = _build()
    if exe is None:
        return
    orders = lf.orders(asn1_x693_rows.written(), 16, random.Random(33))
    cases = [_single("M", og.wrapped("\n".join(order))) for order in orders]
    cases += _in_each_order([list(asn1_x693_rows.APART.items())])
    seen = _parity(exe, cases)
    assert seen == {"compiled": len(orders) + 4}, seen


def test_the_cpp_census_is_the_oracles_over_each_text_of_a_time():
    """In an open type's value, which is its DER, and beside a DEFAULT, which is a time and no text (X.690 11.7 to 11.9)."""
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, [_single("t", text) for text in test_asn1_time_types.modules(800, seed=4)])
    assert seen.get("compiled", 0) >= 600 and seen.get("refused", 0) >= 200, seen


def test_the_cpp_census_is_the_oracles_over_definitions_that_need_one_another():
    """Modules whose assignments lead to one another (`asn1_order_gen`), in three orders each, definitions that lead back to
    themselves (`test_asn1_order`) in every one, and those that do so along a chain, a long one too."""
    exe = _build()
    if exe is None:
        return
    cases = []
    for k, gen in enumerate(og.link_modules(300, seed=44, strays=0.01, back=0.15)):
        names, rng = list(gen.lines), random.Random(k)
        orders = names, names[::-1], rng.sample(names, len(names))
        cases += [_single(f"l{k}", gen.module(order)) for order in orders]
    for body, _ in test_asn1_order.CIRCLES:
        orders = lf.orders(body.split("\n"), 120, random.Random(1))
        cases += [_single("c", og.wrapped("\n".join(order))) for order in orders]
    for what, many in itertools.product(og.LONG_WAYS, (2, 70)):
        lines = og.long_way(what, many)
        orders = lines, lines[::-1], lines[::2] + lines[1::2]
        cases += [_single("w", og.wrapped("\n".join(order))) for order in orders]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 300 and seen.get("refused", 0) >= 300, seen


def test_the_cpp_census_is_the_oracles_over_modules_that_need_one_another():
    """Such a module cut in two that import from each other, or name each other without that, each of the two first."""
    exe = _build()
    if exe is None:
        return
    cases = []
    for k, gen in enumerate(og.link_modules(300, seed=45, strays=0.01, back=0.15)):
        names, rng = list(gen.lines), random.Random(k)
        first = set(rng.sample(names, len(names) // 2))
        two = gen.cut(first, rng.sample(names, len(names)), named=k % 2 == 1)
        given = [asn1_corpus.Module("s", name, text) for name, text in two]
        cases += [(given, None), (given[::-1], None)]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 300 and seen.get("refused", 0) >= 300, seen


def test_the_cpp_census_is_the_oracles_over_actuals_that_lead_back():
    """Types with instances of templates whose actuals lead back to them (`ActualGen`), in one module, and in two of which
    each is the first."""
    exe = _build()
    if exe is None:
        return
    cases = []
    for k, gen in enumerate(og.actual_modules(300, seed=47)):
        order = random.Random(k).sample(list(gen.lines), len(gen.lines))
        given = [asn1_corpus.Module("s", *each) for each in gen.two(order, named=k % 2 == 1)]
        cases += [_single("M", gen.module(order)), (given, None), (given[::-1], None)]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 300 and seen.get("refused", 0) >= 300, seen


def test_the_cpp_census_misses_what_is_not_at_hand_where_the_oracle_does():
    """What needs a module that is not at hand (`asn1_x681_rules.NOT_AT_HAND`), its assignments in every order, and
    sets of modules without one that the others import from or only name: read without it, and refused for it."""
    exe = _build()
    if exe is None:
        return
    alone = []
    for text, _ in asn1_x681_rules.not_at_hand():
        module = parse_module(text, "x681")
        for order in lf.orders(module.assignments, 120, random.Random(2)):
            module.assignments = [*order]
            alone.append(_single("n", print_module(module)))
    without = [
        ([module for module in given if module is not gone], None)
        for given in lf.module_sets(60, seed=6)
        for gone in given
    ]
    without += _in_each_order(modules for _, modules, _ in asn1_x681_rules.NOT_AT_HAND_SETS)
    cut = []
    for k, gen in enumerate(og.link_modules(150, seed=46, strays=0.01, back=0.1)):
        names, rng = list(gen.lines), random.Random(k)
        gone = rng.sample(names, min(len(names), rng.randint(1, 3)))
        first = {name for name in names if rng.random() < 0.5}
        two = gen.cut(first, rng.sample(names, len(names)), named=k % 2 == 1, gone=gone)
        cut += _in_each_order([two])
    for cases, least in ((alone, 100), (without, 60), (cut, 60)):
        seen = _parity(exe, cases, absent=True)
        assert seen.get("compiled", 0) >= least and seen.get("refused", 0) >= least, seen
        fewer = _parity(
            exe, cases
        )  # and a module is refused for it where nothing is said of reading it without
        assert fewer.get("compiled", 0) < seen["compiled"] - least // 2, (fewer, seen)


def test_the_cpp_census_is_the_oracles_over_generated_modules():
    exe = _build()
    if exe is None:
        return
    cases = [_single(name, text) for name, text in lf.modules(400, seed=5)]
    cases += [_single(f"g{k}", text) for k, (_, text) in enumerate(fx.generated(200, seed=9))]
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 150 and seen.get("refused", 0) >= 150, seen  # both, often


def test_the_cpp_census_is_the_oracles_over_modules_that_import_one_another():
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, [(mods, None) for mods in lf.module_sets(150, seed=6)])
    assert seen.get("compiled", 0) >= 80 and seen.get("refused", 0) >= 80, seen


def test_the_cpp_census_finds_an_imported_name_where_the_oracle_does():
    """Every way a module can name what another assigns, with a namesake in reach, and every name that is nothing or
    more than one thing (`test_asn1_imports` holds the oracle to what each means)."""
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, [(mods, None) for mods in lf.import_sets()])
    assert seen.get("compiled", 0) >= 1000 and seen.get("refused", 0) >= 24, seen


def test_the_cpp_census_identifies_a_module_as_the_oracle_does():
    """What IMPORTS identifies a module by (X.680 13.9, 13.11, 13.16 e): arcs, or a value that the module assigns or takes
    from another, and of two modules with one identifier which is meant."""
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, lf.identified_sets())
    assert seen.get("compiled", 0) >= 500 and seen.get("refused", 0) >= 30, seen
    absent = [(lf.identified(*case[:2]), None) for case in lf.IDENTIFIED_BY_ABSENT]
    assert _parity(exe, absent, absent=True).get("refused", 0) == 2


def test_the_cpp_census_reads_a_class_field_type_where_the_class_is_written():
    """S1AP's shape: an object set of a class whose value fields' types only the class's own module imports, censused
    whole and with that type renamed away, so both the compiled rows and the refusals are the oracle's: the class's
    own module's, which holds its class to X.681 whether it is used or not, and that of the module that imports it."""
    exe = _build()
    if exe is None:
        return
    whole = [asn1_corpus.Module("s", n, t) for n, t in lf.CLASS_HOME_MODULES]
    renamed = [
        asn1_corpus.Module("s", n, t.replace("Crit ::= ENUMERATED", "Crit2 ::= ENUMERATED"))
        for n, t in lf.CLASS_HOME_MODULES
    ]
    # and a class field's CHOICE read before it is built, across two modules that import each other
    cycle = [asn1_corpus.Module("s", n, t) for n, t in lf.CLASS_HOME_CYCLE]
    seen = _parity(exe, [(whole, None), (renamed, None), (cycle, None)])
    assert seen == {"compiled": 6, "refused": 2}, seen


def test_the_cpp_census_resolves_imports_across_sources_as_the_oracle_does():
    """An import resolves to its own source's module first, then to the latest source in `order` that has one, or by
    module identifier (the first module of one keeps it, and an import of another name is noted); a key that holds a
    control character, a quote or a character past ASCII is written as `json.dumps` writes it."""
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, lf.source_sets(300, seed=8))
    assert seen.get("compiled", 0) >= 300 and seen.get("refused", 0) >= 100, seen


def test_the_cpp_census_is_the_oracles_over_mutants():
    exe = _build()
    if exe is None:
        return
    rng = random.Random(11)
    cases = []
    for name, text in lf.modules(80, seed=12) + list(fx.CONSTRUCTS):
        cases += [_single("m", mutant) for _, mutant in fx.mutants(name, text, rng, 6)]
    modules, order = _corpus()
    for module in modules:  # a corpus module's mutant, censused with the modules it imports
        context = _closure(modules, module.key)
        for _, mutant in fx.mutants(module.key, module.text, rng, 2):
            changed = asn1_corpus.Module(module.source, module.name, mutant)
            cases.append(([changed if m.key == module.key else m for m in context], order))
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 100 and seen.get("refused", 0) >= len(cases) // 3, seen


def test_the_cpp_census_is_the_oracles_over_mutants_of_templates():
    exe = _build()
    if exe is None:
        return
    rng = random.Random(17)
    cases = [
        _single("m", mutant)
        for what, text in asn1_x683_rules.modules()
        for _, mutant in fx.mutants(what, text, rng, 6)
    ]
    for modules, _ in lf.template_modules(60, seed=23):
        for k, module in enumerate(modules):
            for _, mutant in fx.mutants(module.name, module.text, rng, 6):
                changed = asn1_corpus.Module(module.source, module.name, mutant)
                cases.append(([*modules[:k], changed, *modules[k + 1 :]], None))
    seen = _parity(exe, cases)
    assert seen.get("compiled", 0) >= 100 and seen.get("refused", 0) >= len(cases) // 2, seen


def test_the_cpp_tree_is_the_oracles():
    exe = _build()
    if exe is None:
        return
    rng = random.Random(13)
    bases = fx.corpus() + list(fx.CONSTRUCTS) + lf.modules(150, seed=14)
    bases += asn1_x682_rules.modules() + asn1_x683_rules.modules()
    cases = bases + [m for source, text in bases[:60] for m in fx.mutants(source, text, rng, 6)]
    got = _run(exe, [f"key {_hex(source)} {_hex(text)}" for source, text in cases])
    read = 0
    for (source, text), (status, words) in zip(cases, got):
        try:
            want = (_OK, asn1_lower._key(parse_module(text, source)))
        except Asn1SyntaxError as exc:
            want = (_SYNTAX, str(exc))
        read += want[0] == _OK
        if (status, words) == want:
            continue
        raise AssertionError(
            f"{source}: the C++ tree is {status} {words[:400]!r}, the oracle's {want[0]} {want[1][:400]!r}"
        )
    assert read >= len(bases) // 2, read


# IF-3's object set elements -- X.680 14.6's `Module.Name` (a set and an object of another module),
# X.681 15's `obj.&field` (an object field, an object set field, one through another, one left unset) and a set in an
# imported class's syntax -- and its open types bound behind CONTAINING and SEQUENCE OF, each refusal included. The
# corpus reaches them only through RFC 5911/5912's modules, so each gets its own case here; the inventory carries the
# contents constraint, so a CONTAINING open type bound differently on the two rails differs in it.
_IF3_LIB = """Lib DEFINITIONS AUTOMATIC TAGS ::= BEGIN
ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Params OPTIONAL } WITH SYNTAX { IDENTIFIER &id [PARAMS &Params] }
alg-a ALG ::= { IDENTIFIER { 1 2 3 } PARAMS INTEGER }
alg-b ALG ::= { IDENTIFIER { 1 2 4 } }
LibSet ALG ::= { alg-a, ... }
END
"""
_IF3_HEAD = """User DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS ALG, LibSet, alg-b FROM Lib;
CAP ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { CAP-ID &id [TYPE &Type] }
HOLDER ::= CLASS { &id INTEGER, &cap CAP OPTIONAL } WITH SYNTAX { NUM &id [CAP &cap] }
holder HOLDER ::= { NUM 1 CAP { CAP-ID { 1 2 7 } TYPE INTEGER } }
HOLDER2 ::= CLASS { &id INTEGER, &Caps CAP OPTIONAL, &other CAP OPTIONAL, &h HOLDER OPTIONAL, &Hs HOLDER OPTIONAL }
cap-x CAP ::= { CAP-ID { 1 2 11 } TYPE BOOLEAN }
holder2 HOLDER2 ::= { &id 2, &Caps { { CAP-ID { 1 2 10 } } | cap-x, ... }, &h holder, &Hs { holder | { NUM 3 } } }
Holders HOLDER2 ::= { holder2 }
alg-local ALG ::= { IDENTIFIER { 1 2 8 } }
"""
_IF3_USER = (
    _IF3_HEAD
    + """ViaExternal ALG ::= { Lib.LibSet, ... }
Inline ALG ::= { { IDENTIFIER { 1 2 9 } PARAMS BOOLEAN } | alg-local }
ViaExternalOnly ALG ::= { Lib.LibSet }
ViaObject ALG ::= { Lib.alg-b }
ViaOwn ALG ::= { alg-local | Inline }
FromObject CAP ::= { holder.&cap, ... }
FromSetField CAP ::= { holder2.&Caps }
FromNested CAP ::= { holder2.&h.&cap }
FromUnset CAP ::= { Holders.&other, ... }
FromEach CAP ::= { holder2.&Hs.&cap }
A ::= SEQUENCE { id ALG.&id({ViaExternal}), p ALG.&Params({ViaExternal}{@id}) OPTIONAL }
B ::= SEQUENCE { id ALG.&id({Inline}), p ALG.&Params({Inline}{@id}) OPTIONAL }
C ::= SEQUENCE { id CAP.&id({FromObject}), t CAP.&Type({FromObject}{@id}) OPTIONAL }
D ::= SEQUENCE { id ALG.&id({ViaExternal}), v OCTET STRING (CONTAINING ALG.&Params({ViaExternal}{@id})) }
E ::= SEQUENCE { id ALG.&id({ViaObject}), p ALG.&Params({ViaObject}{@id}) OPTIONAL }
F ::= SEQUENCE { id ALG.&id({ViaOwn}), p ALG.&Params({ViaOwn}{@id}) OPTIONAL }
G ::= SEQUENCE { id CAP.&id({FromSetField}), t CAP.&Type({FromSetField}{@id}) OPTIONAL }
H ::= SEQUENCE { id CAP.&id({FromNested}), t CAP.&Type({FromNested}{@id}) OPTIONAL }
I ::= SEQUENCE { id CAP.&id({FromUnset}), t CAP.&Type({FromUnset}{@id}) OPTIONAL }
J ::= SEQUENCE { id ALG.&id({ViaExternal}), ps SEQUENCE OF ALG.&Params({ViaExternal}{@id}) }
K ::= OCTET STRING (CONTAINING INTEGER ENCODED BY { 2 1 2 1 })
L ::= SEQUENCE { id ALG.&id({ViaExternalOnly}), p ALG.&Params({ViaExternalOnly}{@id}) OPTIONAL }
M ::= SEQUENCE { id CAP.&id({FromEach}), t CAP.&Type({FromEach}{@id}) OPTIONAL }
END
"""
)
# What each type's open type resolves to on the oracle: its rows' &id, its extension marker, its governing column.
_IF3_TABLES = {
    "A": ([(1, 2, 3)], True),  # `{ Lib.LibSet, ... }`
    "B": ([(1, 2, 9), (1, 2, 8)], False),  # a set in an imported class's syntax, re-read
    "C": ([(1, 2, 7)], True),  # `holder.&cap`
    "D": ([(1, 2, 3)], True),  # behind CONTAINING
    "E": ([(1, 2, 4)], False),  # `Lib.alg-b`, an object of another module
    # `alg-local | Inline`: this module's own, once, though Inline has it too (X.681 12.1)
    "F": ([(1, 2, 8), (1, 2, 9)], False),
    "G": ([(1, 2, 10), (1, 2, 11)], True),  # `holder2.&Caps`, an object set field and its marker
    "H": ([(1, 2, 7)], False),  # `holder2.&h.&cap`, one object field through another
    "I": ([], True),  # `Holders.&other`, an OPTIONAL field each object leaves unset (15.12)
    "J": ([(1, 2, 3)], True),  # the element of a SEQUENCE OF
    "L": ([(1, 2, 3)], True),  # `{ Lib.LibSet }`: the marker is the referenced set's alone
    "M": (
        [(1, 2, 7)],
        False,
    ),  # `holder2.&Hs.&cap`, an object field of each object of a set, where it is set
}
_IF3_REFUSED = (  # (the set, the class it is used through, what its refusal says)
    (
        "S ALG ::= { Other.Set }",
        "ALG",
        "Other.Set refers to what IMPORTS does not list from Other (X.680 13.16 c, 14.7)",
    ),
    (
        "S ALG ::= { User.alg-local }",
        "ALG",
        "User.alg-local names this module, and an external reference names another (X.680 14.6)",
    ),
    (
        "S ALG ::= { Lib.NoSuch, ... }",
        "ALG",
        "S: 'Lib.NoSuch' is of Lib, which does not offer it",
    ),
    (
        "S CAP ::= { holder.&id }",
        "CAP",
        "S: holder.&id is a value, and an object or an object set is needed here (X.681 15.5)",
    ),
    (
        "S CAP ::= { holder2.&Caps.&cap }",
        "CAP",
        "S: holder2.&Caps.&cap: CAP has no field '&cap'",
    ),
    (
        "S CAP ::= { holder2.&other, ... }",
        "CAP",
        "S: holder2.&other: no object has a &other there (X.681 15.13)",
    ),
    ("S CAP ::= { nosuch.&cap }", "CAP", "'nosuch' is not an information object (X.681 15)"),
)


def test_if3s_set_elements_lower_on_the_oracle_as_x681_says():
    """The oracle's tables for each case, pinned: the parity below holds the C++ to the oracle, and this holds the
    oracle to X.680 14.6 and X.681 12.5 and 15 (each case's own line says which)."""
    from bcir.asn1.schema import OpenType
    from bcir.frontends.asn1.lower import lower_modules

    lib = lower_modules({"Lib": parse_module(_IF3_LIB, "lib")})["Lib"]
    types = lower_modules({"User": parse_module(_IF3_USER, "user")}, {"Lib": lib})[
        "User"
    ].module.types
    got = {}
    for name in _IF3_TABLES:
        kind = types[name].components[1].type
        kind = getattr(kind, "contains", None) or getattr(kind, "element", None) or kind
        assert isinstance(kind, OpenType) and kind.governing_fields == ("&id",), (name, kind)
        got[name] = ([tuple(row["&id"]) for row in kind.table.rows], kind.table.extensible)
    assert got == _IF3_TABLES, got


def test_the_cpp_census_is_the_oracles_over_if3s_set_elements():
    lib = asn1_corpus.Module("s", "Lib", _IF3_LIB)
    cases = [([lib, asn1_corpus.Module("s", "User", _IF3_USER)], None)]
    head = _IF3_HEAD.replace(" FROM Lib", ", NoSuch FROM Lib")  # listed, for the lowering to meet
    for line, cls, why in _IF3_REFUSED:
        field = "&Params" if cls == "ALG" else "&Type"
        text = f"{head}{line}\nT ::= SEQUENCE {{ id {cls}.&id({{S}}), p {cls}.{field}({{S}}{{@id}}) OPTIONAL }}\nEND\n"
        cases.append(([lib, asn1_corpus.Module("s", "User", text)], None))
        row = asn1_corpus.census(*cases[-1])["s/User"]  # the oracle's verdict, pinned on every tier
        assert row["status"] == "refused" and why in row["message"], (line, row)
    row = asn1_corpus.census(*cases[0])["s/User"]
    assert row["status"] == "compiled" and row["types"] == 13, row
    exe = _build()
    if exe is None:
        return
    seen = _parity(exe, cases)
    assert seen == {"compiled": 9, "refused": 7}, seen


def test_the_cpp_census_reads_an_earlier_form_as_the_oracle_does():
    """Every row of `asn1_earlier_rows`, as X.680 (02/2021) has it and under the form's name: alone, with a
    module that imports it, and beside a module that writes the same and is not named. The oracle's verdicts
    are pinned on every tier; the twin's rows and inventories are the oracle's."""
    user = "N DEFINITIONS ::= BEGIN IMPORTS T FROM M; U ::= T END\n"
    named = (USER_DEFINED_BESIDE,)
    cases, want = [], {"compiled": 0, "refused": 0}
    for row in asn1_earlier_rows.ROWS:
        other = row.text.replace("M DEFINITIONS", "P DEFINITIONS", 1)
        assert other != row.text
        for earlier in ((), named):
            alone = asn1_corpus.Module("s", "M", row.text, earlier)
            cases.append(([alone], None))
            cases.append(([alone, asn1_corpus.Module("s", "N", user)], None))
            read = bool(earlier) and row.read
            want["compiled" if read else "refused"] += 3
        for first, second in ((named, ()), ((), named)):
            pair = [asn1_corpus.Module("s", "M", row.text, first)]
            pair.append(asn1_corpus.Module("s", "P", other, second))
            cases.append((pair, None))
            want["compiled" if row.read else "refused"] += 1
            want["refused"] += 1
            verdicts = asn1_corpus.census(pair)
            told = [verdicts[key]["status"] == "compiled" for key in ("s/M", "s/P")]
            assert told == [bool(first) and row.read, bool(second) and row.read], (
                row.what,
                verdicts,
            )
    oracle = collections.Counter(
        r["status"] for mods, order in cases for r in asn1_corpus.census(mods, order).values()
    )
    assert dict(oracle) == want and want["compiled"] >= 35, (oracle, want)
    exe = _build()
    if exe is None:
        return
    assert _parity(exe, cases) == want


_NODE = "KLS ::= CLASS { &n INTEGER OPTIONAL, &o KLS OPTIONAL, &O KLS OPTIONAL, &T OPTIONAL }\n"

# Definitions each of which needs the next, by form: the one numbered `k`, which needs the one numbered `n`, and the
# last; and a number of them that both rails follow (Python's stack ends the shortest, values from objects, at 98).
_CHAINS = {
    "components": ("A{k} ::= SEQUENCE {{ x A{n} }}", "A{k} ::= INTEGER", 150),
    "names of a type": ("A{k} ::= A{n}", "A{k} ::= INTEGER", 150),
    "names of a class": ("A{k} ::= A{n}", "A{k} ::= CLASS {{ &n INTEGER }}", 150),
    "classes in fields": ("A{k} ::= CLASS {{ &o A{n} }}", "A{k} ::= CLASS {{ &n INTEGER }}", 150),
    "names of an object": ("a{k} KLS ::= a{n}", "a{k} KLS ::= {{ &n 1 }}", 150),
    "objects in fields": ("a{k} KLS ::= {{ &o a{n} }}", "a{k} KLS ::= {{ &n 1 }}", 80),
    "sets in sets": ("A{k} KLS ::= {{ A{n} }}", "A{k} KLS ::= {{ {{ &n 1 }} }}", 80),
    "sets in fields": (
        "A{k} KLS ::= {{ {{ &O {{ A{n} }} }} }}",
        "A{k} KLS ::= {{ {{ &n 1 }} }}",
        60,
    ),
    "types from objects": (
        "a{k} KLS ::= {{ &T T{k} }}\nT{k} ::= a{n}.&T",
        "a{k} KLS ::= {{ &T INTEGER }}",
        80,
    ),
    "values from objects": ("a{k} KLS ::= {{ &n a{n}.&n }}", "a{k} KLS ::= {{ &n 1 }}", 60),
}


def _chain(form: str, depth: int) -> str:
    step, last, _within = _CHAINS[form]
    body = [step.format(k=k, n=k + 1) for k in range(depth)] + [last.format(k=depth)]
    return f"M DEFINITIONS ::= BEGIN\n{_NODE}" + "\n".join(body) + "\nEND\n"


def _written_within(form: str, depth: int) -> str:
    """A definition with `depth` parts written each inside the one before."""
    body = {
        "objects": f"o KLS ::= {'{ &o ' * depth}{{ }}{' }' * depth}",
        "sets": f"S KLS ::= {{ {'{ &O { ' * depth}{{ }}{' } }' * depth} }}",
        "groups": f"NUM ::= CLASS {{ &n INTEGER OPTIONAL }} WITH SYNTAX {{ {'[' * depth}N &n{']' * depth} }}",
    }[form]
    return f"M DEFINITIONS ::= BEGIN\n{_NODE}{body}\nEND\n"


def test_the_depth_bound_is_declared_where_it_falls():
    exe = _build()
    if exe is None:
        return
    within = [_single("M", _chain(form, _CHAINS[form][2])) for form in _CHAINS]
    within += [_single("M", _written_within(form, 70)) for form in ("objects", "sets", "groups")]
    seen = _parity(exe, within)  # both lower it, alike
    assert seen == {"compiled": len(within)}, seen
    far = {form: _single("M", _chain(form, 3000)) for form in _CHAINS}
    for form, depth in (("objects", 500), ("sets", 300), ("groups", 2000)):
        far[form] = _single("M", _written_within(form, depth))
    lines, stack = [_census_line(*each) for each in far.values()], None
    if platform.machine().lower() in ("x86_64", "amd64"):
        stack = _with_at_most(2 << 20, "STACK")  # as bcir_asn1_lower.h declares
    for form, (status, _) in zip(far, _run(exe, lines, stack)):
        assert status == _DEPTH, form
    for (
        form,
        each,
    ) in far.items():  # the oracle's census: a crash row, its interpreter's stack spent
        assert _spent(asn1_corpus.census(*each)), form


def test_the_cpp_census_counts_what_definitions_stand_for_as_the_oracle_does():
    """`asn1_expansion_fixtures`: each thing that is counted, what is written in two places or in two ways in some orders,
    what has to wait in every order, what doubles, and what is long; and the number under a module's row is the oracle's
    for each."""
    exe = _build()
    if exe is None:
        return
    lines = [body.split("\n") for _, _, body in ef.SIZES]
    texts = [ef.module(each[::turn]) for each in lines for turn in (1, -1)]
    for doubled in (*ef.DOUBLED.values(), *ef.NAMED_TWICE.values()):
        texts += [ef.module(doubled(depth)[::turn]) for depth in (1, 4, 7) for turn in (1, -1)]
    seen = _parity(exe, [_single("M", text) for text in texts])
    assert seen == {"compiled": len(texts)}, seen
    forms = [
        text(12) for text in ef.wide().values()
    ]  # one of them imports from a module that is not there
    seen = _parity(exe, [_single("M", text) for text in forms], absent=True)
    assert seen == {"compiled": len(forms)}, seen
    sets = [modules for what in ef.ORDERS for modules in ef.in_orders(what, 6)]
    sets += [modules for orders in ef.waiting().values() for modules in orders]
    for modules in (*ef.TOGETHER.values(), *ef.TAKEN.values()):
        texts = [(name, ef.module(lines, name)) for name, (_, lines) in modules.items()]
        sets += [texts, texts[::-1]]
    sets += [[("M", text)] for text in ef.with_a_part_near(asn1_corpus._LONG_PART)]
    sets += [
        [(text.split()[0], text) for text in form(3)]
        for form in (*ef.LIBRARIES.values(), *ef.SETS.values())
    ]
    cases = [([asn1_corpus.Module("s", *each) for each in modules], None) for modules in sets]
    seen = _parity(exe, cases)
    assert seen == {"compiled": sum(map(len, sets))}, seen


def test_the_cpp_census_refuses_what_stands_for_more_than_the_bound():
    """At the bound itself, and at one more; and two dozen definitions that have the next one twice, each form of them in
    two orders, and what is only looked at of so many, all in the oracle's words, which `test_asn1_expansion` has it say of
    each at a lower bound. None of it takes the memory that what they stand for would."""
    exe = _build()
    if exe is None:
        return
    at, past = (_single("M", ef.standing_for(2**19 + more)) for more in (0, 1))
    assert _parity(exe, [at, past]) == {"compiled": 1, "refused": 1}
    cases = [
        _single("M", ef.module(lines(24)[::turn]))
        for lines in ef.DOUBLED.values()
        for turn in (1, -1)
    ]
    cases.append(_single("M", ef.module(ef.looked_at(24))))
    want, _ = _oracle(*past)
    memory = _with_at_most(2 << 30, "AS")
    for (status, text), (modules, _) in zip(
        _run(exe, [_census_line(*each) for each in cases], memory), cases
    ):
        assert status == _OK and _parse(text)[0] == want, modules[0].text[:600]


def test_the_cpp_census_reads_a_name_of_at_most_1024_characters():
    exe = _build()
    if exe is None:
        return
    named = [each for length in (1024, 1025) for each in ef.with_a_name_of(length)]
    seen = _parity(exe, [_single(name, text) for _what, name, text, _where in named])
    assert seen == {"compiled": len(named) // 2, "refused": len(named) // 2}, seen


def test_the_cpp_census_reads_a_number_of_at_most_4096_characters():
    exe = _build()
    if exe is None:
        return
    numbered = [each for length in (4096, 4097) for each in ef.with_a_number_of(length)]
    seen = _parity(exe, [_single("M", text) for _what, text, _where in numbered])
    assert seen == {"compiled": len(numbered) // 2, "refused": len(numbered) // 2}, seen


def test_the_cpp_census_reads_long_definitions_in_proportion():
    """Each form of `asn1_expansion_fixtures.wide` with 32, 64 and 128 parts, and as many modules that take a definition
    each from a library or pass a name on: from the second to the third it takes twice as many more calls as from the
    first to the second, but for what is counted as more. Of what is not counted as more no form comes to 2.4 times, and
    those that ask a constraint of each value of a long one take some 3,500 calls for each question that is counted, most
    of them of the arithmetic on numbers of any length."""
    exe = _build(counting=True)
    if exe is None:
        return
    libraries = ef.LIBRARIES | {"that are not at hand": ef.not_at_hand}
    sets = {name: (lambda n, form=form: "\f".join(form(n))) for name, form in libraries.items()}
    forms = ef.wide() | {f"modules: {name}": text for name, text in sets.items()}
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for text in forms.values():
            for many in (32, 64, 128):
                files.append(os.path.join(tmp, str(len(files))))
                with open(files[-1], "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(text(many))
        run = subprocess.run([exe, *files], capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, (run.returncode, run.stderr[-2000:])
    said = [tuple(map(int, line.split())) for line in run.stdout.splitlines()]
    assert len(said) == 3 * len(forms)
    for at, name in enumerate(forms):
        (calls, sizes) = zip(*said[3 * at : 3 * at + 3])
        assert min(sizes) > 0, (name, sizes)
        first, second = calls[1] - calls[0], calls[2] - calls[1]
        counted = sizes[2] - sizes[1] - 2 * (sizes[1] - sizes[0])
        assert second < 2.45 * first + 5000 * counted, (name, second / first, calls, sizes)


def test_the_cpp_contracts_hold():
    exe = _build()
    if exe is None:
        return
    run = subprocess.run([exe], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert run.stdout.strip() == "test_asn1_lower: OK", run.stdout
