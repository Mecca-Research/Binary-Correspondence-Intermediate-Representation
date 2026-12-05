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
  modules it imports. The one declared boundary is `bcir_asn1_front.h`'s: words and inventory lines that quote
  non-ASCII are the oracle's with Python's escapes of non-ASCII undone.
- **The tree.** `bcir_asn1_ast_key` is `lower._key(parse_module(...))` over the same texts: the parse tree the
  lowering reads, field for field.
- **The depth bound.** A chain of named types within what the oracle lowers (Python's stack ends it at 197),
  lowered alike; far past it, the call refused with BCIR_AF_ERR_DEPTH where the oracle's census writes a crash row of
  RecursionError's -- and any case of the others the oracle crashes on so is held to the same refusal.
- **The facade's contracts** run in `test_asn1_lower` itself: a worked census pinned, every refusal of the ABI's own
  (ARG, SIZE, TEXT, DEPTH, CAPACITY), determinism, every allocation of a run refused in turn and no allocation
  outside the caller's.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile

from bcir.frontends.asn1 import corpus as asn1_corpus
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.parser import parse_module
from bcir.tests import asn1_front_fixtures as fx
from bcir.tests import asn1_lower_fixtures as lf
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
        "bcir_asn1_model.hpp",
        "bcir_solver.hpp",
    )
) + (os.path.join(_C, "bcir_host_alloc.h"), os.path.join(_C, "bcir_sha256.h"))

_OK, _SYNTAX, _DEPTH = 0, 1, 4

_BUILT: dict[str, str] = {}


def _build() -> str | None:
    """`test_asn1_lower` built as the gate builds it, or None without the compilers or a source checkout. One build per
    process for the same sources (the key is their octets, so a fault the red sweep injects is built afresh)."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or _CC is None or not _is_source_checkout():
        return None
    key = hashlib.sha256(" ".join((_CXX, _CC, *_FLAGS)).encode())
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
    objects = []
    for source in _C_SOURCES:
        obj = os.path.join(home, source + ".o")
        argv = [_CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", _C, "-c"]
        argv += [os.path.join(_C, source), "-o", obj]
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        assert built.returncode == 0, f"{source} did not build:\n{built.stderr[-3000:]}"
        objects.append(obj)
    exe = os.path.join(home, "test_asn1_lower" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + objects + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_asn1_lower did not build: {exc}") from exc
    assert built.returncode == 0, f"test_asn1_lower did not build:\n{built.stderr[-3000:]}"
    _BUILT[key.hexdigest()] = exe
    return exe


# --- the driver --------------------------------------------------------------------------------------------------


def _hex(text: str) -> str:
    return text.encode("utf-8").hex() or "-"


def _run(exe: str, lines: list[str]) -> list[tuple[int, str]]:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cases.txt")
        with open(
            path, "w", encoding="ascii", newline="\n"
        ) as fh:  # LF on every host: the driver reads octets
            for line in lines:
                fh.write(line + "\n")
        run = subprocess.run([exe, path], capture_output=True, text=True, timeout=3600)
    assert run.returncode == 0, run.stderr[-2000:]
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


def _census_line(modules: list, order: list[str] | None) -> str:
    parts = ["census", "1", _hex("\n".join(order or [])), str(len(modules))]
    for m in modules:
        parts += [_hex(m.source), _hex(m.name), _hex(m.text)]
    return " ".join(parts)


def _parse(text: str) -> tuple[dict, dict]:
    rows: dict = {}
    inventories: dict = {}
    key = None
    for line in text.split("\n"):
        if line.startswith("M "):
            key, row = line[2:].split(" ", 1)
            key = json.loads(key)
            rows[key] = json.loads(row)
            inventories[key] = []
        elif line.startswith("I "):
            inventories[key].append(line[2:])
    return rows, inventories


_ESCAPE = re.compile(r"\\x([0-9a-f]{2})|\\u([0-9a-f]{4})|\\U([0-9a-f]{8})")


def _unescaped(words: str) -> str:
    """The oracle's words with each escape Python's `repr` writes for a NON-ASCII code point undone (the declared
    boundary: whether `repr` escapes one is the interpreter's Unicode database's call)."""

    def back(match: re.Match) -> str:
        code = int(match.group(1) or match.group(2) or match.group(3), 16)
        return chr(code) if code >= 0x80 else match.group(0)

    return _ESCAPE.sub(back, words)


def _oracle(modules: list, order: list[str] | None) -> tuple[dict, list]:
    """`census(modules, order)`, and every compiled module's `type_inventory`."""
    inventories: list = []
    digest = asn1_corpus.inventory_digest

    def hook(lowered):
        inventories.append([_unescaped(line) for line in asn1_corpus.type_inventory(lowered)])
        return digest(lowered)

    asn1_corpus.inventory_digest = hook
    try:
        return asn1_corpus.census(modules, order), inventories
    finally:
        asn1_corpus.inventory_digest = digest


def _spent(rows: dict) -> bool:
    """The oracle's census met its interpreter's stack: a crash row of RecursionError's (L1 keeps it a row)."""
    return any(
        r["status"] == "refused" and r["message"].startswith("RecursionError")
        for r in rows.values()
    )


def _parity(exe: str, cases: list[tuple[list, list[str] | None]]) -> dict[str, int]:
    """Every row of every case the oracle's; returns how many rows of each status the oracle gave."""
    got = _run(exe, [_census_line(mods, order) for mods, order in cases])
    seen: dict[str, int] = {}
    for (mods, order), (status, text) in zip(cases, got):
        want, inventories = _oracle(mods, order)
        if status == _DEPTH and _spent(
            want
        ):  # past Python's stack: the ABI's own bound refuses the call whole
            continue
        assert status == _OK, (status, [m.key for m in mods])
        rows, cxx_inventories = _parse(text)
        assert list(rows) == list(want), (
            list(rows),
            list(want),
        )  # one row per module, in input order
        for key, row in want.items():
            seen[row["status"]] = seen.get(row["status"], 0) + 1
            mine = rows[key]
            # an inventory is written under a compiled row and no other: a module refused after it lowered (its
            # sibling's refusal) carries none
            assert bool(cxx_inventories[key]) == (
                mine["status"] == "compiled" and mine["types"] > 0
            ), key
            if mine == row:
                continue
            if (
                row["status"] == mine["status"] == "refused"
                and row["stage"] == mine["stage"] != "crash"
            ):
                if _unescaped(row["message"]) == mine["message"] and row.get(
                    "resolved_by_oid"
                ) == mine.get("resolved_by_oid"):
                    continue
            if row["status"] == mine["status"] == "compiled" and row["types"] == mine["types"]:
                if (
                    cxx_inventories[key] in inventories
                ):  # equal but for the declared boundary's escapes
                    continue
            raise AssertionError(
                f"{key}: the C++ census wrote {json.dumps(mine)[:600]}, the oracle {json.dumps(row)[:600]}"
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
    seen = _parity(exe, [_single(f"c{k}", text) for k, (_, text) in enumerate(fx.CONSTRUCTS)])
    assert seen.get("compiled", 0) >= 20 and seen.get("refused", 0) >= 15, seen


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


def test_the_cpp_tree_is_the_oracles():
    exe = _build()
    if exe is None:
        return
    rng = random.Random(13)
    bases = fx.corpus() + list(fx.CONSTRUCTS) + lf.modules(150, seed=14)
    cases = bases + [m for source, text in bases[:60] for m in fx.mutants(source, text, rng, 6)]
    got = _run(exe, [f"key {_hex(source)} {_hex(text)}" for source, text in cases])
    read = 0
    for (source, text), (status, words) in zip(cases, got):
        try:
            want = (_OK, asn1_lower._key(parse_module(text, source)))
        except Asn1SyntaxError as exc:
            want = (_SYNTAX, str(exc))
        read += want[0] == _OK
        if (status, words) == want or (
            status == want[0] == _SYNTAX and words == _unescaped(want[1])
        ):
            continue
        raise AssertionError(
            f"{source}: the C++ tree is {status} {words[:400]!r}, the oracle's {want[0]} {want[1][:400]!r}"
        )
    assert read >= len(bases) // 2, read


def _chain(depth: int) -> str:
    body = "".join(f"A{k} ::= SEQUENCE {{ x A{k + 1} }}\n" for k in range(depth))
    return f"M DEFINITIONS ::= BEGIN\n{body}A{depth} ::= INTEGER\nEND\n"


def test_the_depth_bound_is_declared_where_it_falls():
    exe = _build()
    if exe is None:
        return
    within = [_single("M", _chain(150))]
    seen = _parity(exe, within)  # both lower it, alike
    assert seen == {"compiled": 1}, seen
    far = _single("M", _chain(3000))
    assert _run(exe, [_census_line(*far)])[0][0] == _DEPTH
    assert _spent(
        asn1_corpus.census(*far)
    )  # the oracle's census: a crash row, its interpreter's stack spent


def test_the_cpp_contracts_hold():
    exe = _build()
    if exe is None:
        return
    run = subprocess.run([exe], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert run.stdout.strip() == "test_asn1_lower: OK", run.stdout
