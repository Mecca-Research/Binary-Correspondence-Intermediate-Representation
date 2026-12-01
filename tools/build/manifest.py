#!/usr/bin/env python3
"""The build manifest checker: runtime/manifest.json is held to the tree and the tree to it.

The manifest is the one list of what the C and C++ rails are made of (CMake reads it directly;
docs/BCIR_BUILD_ROADMAP.md). This checker is the reconciliation the roadmap's BUILD-1 slice
promised: every rule below is a question a gate, a harness or the memory-class inventory used
to answer on its own, and `bcir/tests/test_build_manifest.py` injects a violation of each one
and asserts that it fires (docs/security/laws.md L2, L11).

    python tools/build/manifest.py --check            # exit 0 clean, 1 with findings, 2 unusable
    python tools/build/manifest.py --closure bcir-cc  # the sources, libraries and options a unit links
    python tools/build/manifest.py --deps-index build/cmake/bcir-deps.json   # the configure's index

The rules, each with the code its findings carry:

  M1  schema       the schema tag, the six unit kinds and a non-empty freestanding_checks list
  M2  shape        sources/libraries/link/options are lists of strings; class only on libraries,
                   max_len only on fuzzers and a positive integer; cxx_standard only on seam units, 17
                   or 23, and a seam unit linking a C++23 seam library is C++23; no unknown keys
  M3  files        every source exists under runtime/c (seam kinds: runtime/cpp) with its extension
  M4  roles        every bcir_*.c is in exactly one library or is one tool's main; every test_*.c
                   one harness; every fuzz_*.c one fuzzer; every runtime/cpp/*.cpp one seam unit;
                   fixtures (cfront_*.c) are never units
  M5  references   `libraries` name known libraries, never the unit itself, with no cycle
  M6  link/options link names are m or pthread; options are flags, optionally x86_64: and then
                   gcc:/clang: scoped, in that order (bcir.toolchain.OPTION_GRAMMAR: BCIR Make and
                   the Python builds read the scopes through it, CMake through its twin, held to
                   it by test)
  M7  classes      a library's class is one of runtime/c/MEMORY_CLASSIFICATION.txt's and every unit
                   of it carries that class there; every tool main is a hosted_tool
  M8  freestanding every freestanding check is a freestanding_core library unit, listed once, and
                   the set covers every unit the shell gates compile -ffreestanding
  M9  gates        every runtime source a shell gate or a section script names is a manifest unit;
                   wherever a gate's compile line or array names a main, the units beside it lie in
                   that unit's closure; fuzz targets match tools/c/fuzz_streampack.sh's sources and
                   -max_len
  M10 harnesses    the same for every Python module under bcir/ and tools/ that names a source,
                   per list, tuple or set literal that names it
  M11 seam         the C++ seam's units equal handoff_fixtures/check_handoff.sh's (the #719 pair)
  M12 presets      CMakePresets.json builds and tests with two workers (AGENTS.md's cap)
  M13 sections     every `sections` entry names a script under tools/c/sections/ that exists and
                   manifest harnesses, variants, tools or kernels in argument order; every script in that directory
                   is one section; tools/c/check_runtime.sh builds through BCIR Make with every
                   section a task (tools/build/bcirfile.py --sections, python3 -m bcir.make), shows
                   each section's recorded verdict exactly once, and only this run's (the laws
                   passed, nothing but a section failed or was skipped, the section is planned),
                   and runs no section script itself (the gate's task and the CTest entry run one
                   text); a section's binaries share
                   one sanitizer or none (a host without the runtime skips a whole section, never
                   half of one); a section names no binary only when it is `compiler_only` and its
                   script runs ${CC}
  M14 variants     every `variants` entry rebuilds a manifest harness (`of`) with any of: flag
                   `options`, one `mutation` (file, find, replace), another C `standard` (the
                   harness's own is C23) or a `sanitizer`; a mutation's file is in the harness's
                   closure and its anchor occurs exactly once there (the fault still applies, and
                   unambiguously); BCIR Make writes every mutant with tools/build/mutate.py and
                   plans a sanitizer variant only where tools/build/sanitizer.py finds the runtime
                   working, and the gate asks the same predicate before it shows a sanitizer
                   variant's section; every variant is run by a section; no variant shadows a
                   unit name
  M15 kernels      every `kernels` entry is a program the Python oracle emits: `emit` names a
                   function of bcir/lower/c_kernel.py, `args` are its integer and string arguments,
                   `main` is the driver under runtime/c/kernels/ appended to the emitted text, `link`
                   names m or pthread; every driver in that directory is one kernel's; BCIR Make
                   writes every kernel with tools/build/emit_kernel.py (which asks the same
                   predicate, `kernel_problems`), every kernel is run by a section, and no kernel
                   shadows a unit or variant name
  M16 delegated    every `delegated` entry is a gate tools/c/check_runtime.sh calls -- one of the
                   gates M9 reads, under a CTest name `c-*` or `cpp-*` with `c`/`cpp` labels --
                   and the gate calls its script exactly once, in the guarded form: skipped, with
                   a SKIP line naming the entry, when BCIR_SKIP_DELEGATED_GATES=1; every other
                   script the gate calls is a section, a delegated gate or the cfront sanitizer
                   under its own switch; cmake/BCIRTests.cmake registers the entries from the
                   manifest and hands the CTest c-runtime entry the switch, so `ctest` runs each
                   delegated gate once
  M17 contraction  the decode and train kernels (bcir_decode.c, bcir_train.c) and the one-chain loops
                   their bitwise witness holds them to (test_decode.c) compile without floating-point
                   contraction in every build the repository writes: the manifest unit that owns one
                   names -ffp-contract=off in its own options, unscoped (CMake and BCIR Make apply a
                   unit's options to its own sources); no unit or variant passes an option that turns
                   contraction back on; and a Python function under bcir/ or tools/ that names one
                   names the option too -- in its own body or at its module's top level, or anywhere
                   in the module for a name at the top level -- as does a gate script M9 reads; and
                   each source states the contract in its own text too, `#pragma STDC FP_CONTRACT
                   OFF` on a line of its own, which Clang and the verified compiler read (GCC, which
                   does not implement the pragma, reads the flag; CSUB-6b)
  M18 branches     on x86-64 the decoder's units (bcir_models: the matvec and head kernels, the
                   decode loop) build with the JCC-erratum mitigation wherever the repository times
                   them: the unit names x86_64:clang:-mbranches-within-32B-boundaries and
                   x86_64:gcc:-Wa,-mbranches-within-32B-boundaries in its own options, and no other
                   unit or variant and no other spelling names the mitigation (an x86-only option,
                   each compiler's own spelling); the Python builds that time those units -- the
                   native AI library, the model microbenchmark and the qualification's
                   bcir-qualify -- name one of its sources and take their flags through
                   bcir.toolchain.unit_options; and no other Python module under bcir/ or tools/
                   (the tests aside) and no gate script spells the mitigation itself. A correctness
                   build (a test, a gate, a fuzzer) is outside it: layout moves no value
  D1  deps index   bcir-deps.json (written at configure) is JSON of schema bcir-deps.v1 with the
                   compilers named and one {name, found: true|false, detail} row per dependency,
                   names unique, PYTHON3 / THREADS / MLIR and every optional library among them,
                   each optional library's row with its link flags (non-empty exactly when found);
                   the predicate is bcir.toolchain's, the one a harness reading the index asks

Scope: the checker reads the gates and the Python modules as text (string literals and compile
lines); a source list assembled at run time is outside it, and a gate that links a unit the
manifest lacks is a finding, never a skip. M17 reads the option beside the source, in the same
function, module or script: a build that assembles its flags elsewhere is a finding until it names
the option where it names the source. Nothing here runs a compiler. The tree is read once
(`Tree`) so a test can hold many manifests to the same facts.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "runtime" / "manifest.json"
PRESETS = ROOT / "CMakePresets.json"
SCHEMA = "bcir-build-manifest.v1"
C_KINDS = ("libraries", "tools", "harnesses", "fuzzers")
CPP_KINDS = ("seam_libraries", "seam_tests")
KINDS = C_KINDS + CPP_KINDS
LIBRARY_KINDS = ("libraries", "seam_libraries")
UNIT_KEYS = ("sources", "libraries", "link", "options", "class", "max_len", "cxx_standard")
# The C++ standards a seam unit may name (`cxx_standard`; absent is the seam's 17): the hosted solver
# library is C++23 (the native port audit's rule 6), and a unit linking a C++23 library is C++23 too.
CXX_STANDARDS = (17, 23)
TOP_KEYS = (
    "schema",
    "comment",
    "freestanding_checks",
    "sections",
    "variants",
    "kernels",
    "delegated",
    *KINDS,
)
VARIANT_KEYS = ("of", "options", "mutation", "standard", "sanitizer")
MUTATION_KEYS = ("file", "find", "replace")
# The C standards a variant may rebuild its harness in (C23, the harness's own, would change
# nothing) and the sanitizers it may build with: tools/build/sanitizer.py's NAMES, the probe that
# decides whether one runs on a host (a test holds the two lists equal).
STANDARDS = (11, 17)
SANITIZERS = ("thread",)
SANITIZER_PROBE = "tools/build/sanitizer.py"
SECTIONS_DIR = "tools/c/sections"
# The programs the Python oracle emits (BUILD-2h): their drivers, the module whose functions emit them,
# and the one writer the gate and the CMake build both run.
KERNELS_DIR = "runtime/c/kernels"
KERNEL_KEYS = ("emit", "args", "main", "link")
KERNEL_EMITTERS = "bcir/lower/c_kernel.py"
KERNEL_WRITER = "tools/build/emit_kernel.py"
EMITTER_NAME = re.compile(r"emit_[a-z0-9_]+")
DRIVER_NAME = re.compile(r"[a-z0-9_]+\.c")
RUNTIME_GATE = "tools/c/check_runtime.sh"
# The gates the runtime gate delegates to (BUILD-2j): each runs as a CTest entry of its own, and the
# gate skips them under one switch when CTest's c-runtime entry, which sets it, runs the gate. The
# cfront sanitizer keeps the switch it had before (BUILD-1), which CI's c-runtime job sets.
DELEGATED_KEYS = ("script", "labels")
DELEGATED_NAME = re.compile(r"(?:c|cpp)-[a-z0-9]+(?:-[a-z0-9]+)*")
DELEGATED_LABELS = ("c", "cpp")
DELEGATED_SWITCH = "BCIR_SKIP_DELEGATED_GATES"
SANITIZER_GATE = "tools/c/sanitize_cfront.sh"
SANITIZER_SWITCH = "BCIR_SKIP_CFRONT_SANITIZE"
TESTS_CMAKE = "cmake/BCIRTests.cmake"
GATE_CALL = re.compile(r'bash "\$\{ROOT\}/(tools/[A-Za-z0-9_/.-]+\.sh)"')
# BUILD-8: the runtime gate builds through BCIR Make with every section a task, and shows each
# section's recorded verdict with this one call.
SHOW_SECTION = re.compile(r"^\s*show_section ([A-Za-z0-9_]+) \|\| exit 1$", re.M)
GATE_MAKE = ('tools/build/bcirfile.py" --cc "${CC}" --sections', "python3 -m bcir.make -f")
# ... and shows no verdict but this run's, though an earlier run's lies on disk: nothing ran unless
# the laws passed; a target that failed or was skipped fails the gate unless it is a section, whose
# verdict is then shown; a section the run's BCIRfile does not plan has no verdict to show.
GATE_GUARDS = (
    "grep -cx 'laws: PASS (MK0-MK5)'",
    "grep -E '^(failed|skipped) '",
    'grep -Fxq "target section.$1"',
)
LINK_NAMES = ("m", "pthread")
CLASSES = ("freestanding_core", "hosted_tool", "driver_adapter")
WORKERS = 2
GATES = (
    "tools/c/check_runtime.sh",
    "tools/c/fuzz_streampack.sh",
    "tools/c/check_memory_discipline.sh",
    "tools/c/check_streampack_semantic.sh",
    "tools/c/sanitize_cfront.sh",
    "tools/c/check_target_abi.sh",
    "tools/cpp/check_handoff.sh",
    "tools/cpp/check_jer_index.sh",
    "tools/cpp/check_jer_simd.sh",
    "tools/cpp/check_sycl.sh",
    "tools/cpp/check_solver.sh",
)
FUZZ_GATE = "tools/c/fuzz_streampack.sh"
SEAM_PAIRS = (
    ("tools/cpp/check_handoff.sh", r"seam_cpp=\(([^)]*)\)", r"seam_c=\(([^)]*)\)"),
    (
        "bcir/tests/handoff_fixtures.py",
        r"CPP_UNITS\s*=\s*\(([^)]*)\)",
        r"C_UNITS\s*=\s*\(([^)]*)\)",
    ),
)
PYTHON_TREES = ("bcir", "tools")
SOURCE_TOKEN = re.compile(r"\b((?:bcir|test|fuzz)_\w+\.(?:cpp|c))\b")
SOURCE_LITERAL = re.compile(r"(?:bcir|test|fuzz)_\w+\.(?:cpp|c)")
# M17: the sources every build compiles without floating-point contraction (the decode and train
# kernels, and the one-chain loops test_decode.c's `order` mode holds them to byte for byte), the
# option, and the spellings that turn contraction back on (the last option wins, so one after the
# manifest's would undo it).
CONTRACTION_FREE = ("bcir_decode.c", "bcir_train.c", "test_decode.c")
CONTRACTION_OFF = "-ffp-contract=off"
CONTRACTION_ON = re.compile(r"^(?:x86_64:)?(?:(?:gcc|clang):)?-ffp-contract=(?!off$)\S*$")
CONTRACTION_IN_GATE = re.compile(r"(?<![\w-])-ffp-contract=off(?![\w=-])")
# ... and the pragma each of them states the contract in, a line of its own (C11 7.12.2)
CONTRACTION_PRAGMA = re.compile(
    r"^[ \t]*#[ \t]*pragma[ \t]+STDC[ \t]+FP_CONTRACT[ \t]+OFF[ \t]*$", re.M
)
# M18: the decoder's units take the JCC-erratum mitigation on x86-64 in every build that times them
# (KERNEL-ALIGN: on the Cascade Lake core it measured, their vector kernels read up to x1.35 slower
# at some placements without it): the unit, its two options, the word every spelling holds, the
# Python builds that time the units, and the module besides the tests that may spell it (this
# checker).
JCC_UNIT = ("libraries", "bcir_models")
JCC_OPTIONS = (
    "x86_64:clang:-mbranches-within-32B-boundaries",
    "x86_64:gcc:-Wa,-mbranches-within-32B-boundaries",
)
JCC_WORD = "branches-within-32B-boundaries"
SPEED_BUILDS = (
    "bcir/kbcir/native_ai.py",
    "bcir/frontends/models/model_microbench.py",
    "tools/models/run_qualification.py",
)
JCC_SPELLERS = ("tools/build/manifest.py",)


class ManifestError(Exception):
    """The manifest cannot be read at all (exit 2: unusable, distinct from findings)."""


def load(path: Path = MANIFEST) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"{path}: {exc}") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ManifestError(f"{path}: not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: the manifest is not a JSON object")
    return data


# --- the manifest's shape helpers ---------------------------------------------------------------


def _units(manifest: dict, kind: str) -> dict:
    units = manifest.get(kind)
    return units if isinstance(units, dict) else {}


def _sources(unit: object) -> list[str]:
    if isinstance(unit, dict) and isinstance(unit.get("sources"), list):
        return [s for s in unit["sources"] if isinstance(s, str)]
    return []


def _list(unit: object, key: str) -> list[str]:
    if isinstance(unit, dict) and isinstance(unit.get(key), list):
        return [s for s in unit[key] if isinstance(s, str)]
    return []


def _library(manifest: dict, name: str) -> dict | None:
    for kind in LIBRARY_KINDS:
        if name in _units(manifest, kind):
            unit = _units(manifest, kind)[name]
            return unit if isinstance(unit, dict) else None
    return None


def closure(manifest: dict, kind: str, name: str) -> dict[str, list[str]]:
    """Everything a unit links: its sources, then each library's (dependents first), each once."""
    unit = _units(manifest, kind).get(name)
    if unit is None:
        raise KeyError(f"{kind}/{name}")
    sources = list(_sources(unit))
    link = list(_list(unit, "link"))
    options = list(_list(unit, "options"))
    libraries: list[str] = []
    todo = list(_list(unit, "libraries"))
    seen: set[str] = set()
    while todo:
        lib = todo.pop(0)
        if lib in seen:
            continue
        seen.add(lib)
        found = _library(manifest, lib)
        if found is None:
            continue
        libraries.append(lib)
        sources.extend(s for s in _sources(found) if s not in sources)
        link.extend(s for s in _list(found, "link") if s not in link)
        options.extend(s for s in _list(found, "options") if s not in options)
        todo.extend(_list(found, "libraries"))
    return {"sources": sources, "libraries": libraries, "link": link, "options": options}


def _find_unit(manifest: dict, source: str) -> tuple[str, str] | None:
    """The (kind, name) whose own sources carry `source`, or None."""
    for kind in KINDS:
        for name, unit in _units(manifest, kind).items():
            if source in _sources(unit):
                return kind, name
    return None


# --- the tree's facts, read once -----------------------------------------------------------------


def read_classification(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return entries
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        parts = line.split()
        if len(parts) == 2 and parts[0] in CLASSES:
            entries[parts[1]] = parts[0]
    return entries


def gate_groups(text: str) -> list[tuple[str, str]]:
    """A gate's link groups: every `name=( ... )` array and every line that names a runtime source
    by its directory variable, continuation lines joined, comments dropped."""
    text = re.sub(r"\\\n\s*", " ", text)
    groups: list[tuple[str, str]] = []
    for match in re.finditer(r"(\w+)=\(([^()]*)\)", text):
        groups.append((f"array {match.group(1)}", match.group(2)))
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        if re.search(r"\$\{?C(?:PP)?\}?/", line):
            groups.append((f"line {number}", line))
    return groups


def fuzz_targets(text: str) -> list[tuple[str, str | None, list[str]]]:
    """tools/c/fuzz_streampack.sh's add_target rows: (key, -max_len or None, sources)."""
    text = re.sub(r"\\\n\s*", " ", text)
    rows: list[tuple[str, str | None, list[str]]] = []
    for match in re.finditer(r'^add_target\s+(\w+)\s+"[^"]*"\s+"([^"]*)"\s+(.*)$', text, re.M):
        key, flags, rest = match.groups()
        length = re.search(r"-max_len=(\d+)", flags)
        rows.append((key, length.group(1) if length else None, SOURCE_TOKEN.findall(rest)))
    return rows


def python_groups(text: str) -> list[list[str]]:
    """The runtime sources a Python module names, grouped by the list, tuple or set literal that
    names them (a harness's argv or source tuple); a literal outside any such container is a
    group of its own. A module that does not parse yields its literals as one group."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return [[m.group(0) for m in SOURCE_LITERAL.finditer(text)]]
    groups: list[list[str]] = []

    def visit(node: ast.AST, group: list[str] | None) -> None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and SOURCE_LITERAL.fullmatch(node.value):
                if group is None:
                    groups.append([node.value])
                else:
                    group.append(node.value)
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            own: list[str] = []
            for child in ast.iter_child_nodes(node):
                visit(child, own)
            if own:
                groups.append(own)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, group)

    visit(tree, None)
    return groups


def _names_contraction_off(value: str) -> bool:
    """A string literal that passes the option: the option itself, or a flags string beginning with
    a dash that holds it as one word (never prose: a docstring that mentions it is not a build)."""
    return value == CONTRACTION_OFF or (value.startswith("-") and CONTRACTION_OFF in value.split())


def _is_option(option: object) -> bool:
    """M6: a flag, optionally x86_64: and then gcc:/clang: scoped -- bcir.toolchain's grammar, the
    one every build reads the scopes by."""
    try:
        _toolchain().option_scopes(option)
    except ValueError:
        return False
    return True


def _spells_jcc(value: str) -> bool:
    """A string literal that passes the JCC-erratum mitigation: a flags string beginning with a dash
    or a scope that holds it in one of its words (never prose: a docstring that mentions it is not
    a build)."""
    return bool(re.match(r"(?:(?:x86_64|gcc|clang):)*-", value)) and any(
        JCC_WORD in word for word in value.split()
    )


def jcc_facts(text: str) -> tuple[set[str], bool, bool]:
    """M18's reading of a Python module: the source basenames its string literals name, whether it
    calls unit_options (by that name, as a function or an attribute), and whether a literal of its
    spells the mitigation. A module that does not parse is read whole."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set(SOURCE_LITERAL.findall(text)), "unit_options(" in text, JCC_WORD in text
    named: set[str] = set()
    calls = spells = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.update(SOURCE_LITERAL.findall(node.value))
            spells = spells or _spells_jcc(node.value)
        elif isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            calls = calls or name == "unit_options"
    return named, calls, spells


def gate_spells_jcc(text: str) -> bool:
    """Whether a gate script's lines name the JCC-erratum mitigation (a comment line is not a
    build)."""
    return any(JCC_WORD in line for line in text.splitlines() if not line.lstrip().startswith("#"))


def gate_contraction(text: str) -> tuple[list[str], bool]:
    """M17's reading of a gate script: the contraction-free sources its lines name and whether its
    lines name the option (a comment line is not a build)."""
    plain = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    free = sorted(set(SOURCE_TOKEN.findall(plain)) & set(CONTRACTION_FREE))
    return free, CONTRACTION_IN_GATE.search(plain) is not None


def contraction_scopes(text: str) -> list[tuple[str, list[str], bool]]:
    """M17's reading of a Python module: (scope, the contraction-free sources it names, whether the
    option is named where they are) for each function -- or the module, for names outside every
    function -- that names one. A function's option may be in its own body (a nested function is a
    scope of its own) or at its module's top level, where shared flags live; a name at the top level
    may be built by any function, so the option anywhere in the module answers for it. A module that
    does not parse is one scope, its text read whole."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        found = sorted({m.group(0) for m in SOURCE_LITERAL.finditer(text)} & set(CONTRACTION_FREE))
        return [("<module>", found, CONTRACTION_OFF in text)] if found else []

    def own(scope: ast.AST) -> tuple[set[str], bool, list[ast.AST]]:
        """The scope's own literals, not its nested functions': the sources and the option it names,
        and the functions it defines."""
        sources: set[str] = set()
        option = False
        nested: list[ast.AST] = []
        todo = list(ast.iter_child_nodes(scope))
        while todo:
            node = todo.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested.append(node)
                continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in CONTRACTION_FREE:
                    sources.add(node.value)
                option = option or _names_contraction_off(node.value)
            todo.extend(ast.iter_child_nodes(node))
        return sources, option, nested

    top_sources, top_option, functions = own(tree)
    anywhere = any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _names_contraction_off(node.value)
        for node in ast.walk(tree)
    )
    scopes: list[tuple[str, list[str], bool]] = []
    if top_sources:
        scopes.append(("<module>", sorted(top_sources), anywhere))
    while functions:
        function = functions.pop(0)
        sources, option, nested = own(function)
        functions.extend(nested)
        if sources:
            where = f"{function.name} (line {function.lineno})"
            scopes.append((where, sorted(sources), option or top_option))
    return scopes


class KernelFacts:
    """What a kernel entry is judged against (M15): the drivers under runtime/c/kernels/ and the
    functions bcir/lower/c_kernel.py defines at module level, read as text -- nothing is imported.
    tools/build/emit_kernel.py reads only these; the checker's `Tree` carries them too."""

    def __init__(self, root: Path = ROOT) -> None:
        self.kernel_mains = sorted(p.name for p in (root / KERNELS_DIR).glob("*.c"))
        try:
            module = ast.parse((root / KERNEL_EMITTERS).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            module = ast.Module(body=[], type_ignores=[])
        self.kernel_emitters = {
            node.name for node in module.body if isinstance(node, ast.FunctionDef)
        }


class Tree(KernelFacts):
    """What the checker reads from the repository: the source directories, the memory classes,
    the gates' link groups, the Python modules' source literals, the seam's two lists and the
    presets. Read once; `check()` holds any manifest to it."""

    def __init__(self, root: Path = ROOT, presets: Path | None = PRESETS) -> None:
        super().__init__(root)
        self.root = root
        self.c_dir = root / "runtime" / "c"
        self.cpp_dir = root / "runtime" / "cpp"
        self.c_files = sorted(p.name for p in self.c_dir.glob("*.c"))
        self.cpp_files = sorted(p.name for p in self.cpp_dir.glob("*.cpp"))
        self.classification = read_classification(self.c_dir / "MEMORY_CLASSIFICATION.txt")
        self.gates: dict[str, list[tuple[str, list[str]]]] = {}
        self.gate_tokens: dict[str, list[str]] = {}
        self.missing_gates: list[str] = []
        self.freestanding: set[str] = set()
        self.section_scripts = sorted(p.name for p in (root / SECTIONS_DIR).glob("*.sh"))
        # M17: every gate script and Python scope that names a contraction-free source, with
        # whether it names the option beside it
        self.contraction: list[tuple[str, list[str], bool]] = []
        # ... and whether each contraction-free source states the pragma in its own text (None: missing)
        self.contraction_pragma: dict[str, bool | None] = {}
        for source in CONTRACTION_FREE:
            text = self._read(self.c_dir / source)
            self.contraction_pragma[source] = (
                None if text is None else CONTRACTION_PRAGMA.search(text) is not None
            )
        # M18: each Python build that times the decoder's units -- the sources it names and whether
        # it takes the manifest's options (None: the module is missing) -- and every module or gate
        # script that spells the mitigation itself
        self.speed_builds: dict[str, tuple[set[str], bool] | None] = {}
        self.jcc_spellings: list[str] = []
        scanned = [(rel, self._read(root / rel)) for rel in GATES]
        # A section script is gate text moved out of tools/c/check_runtime.sh (BUILD-2): what it
        # compiles is held to the manifest as the gate's own lines were.
        self.section_texts = {
            name: self._read(root / SECTIONS_DIR / name) or "" for name in self.section_scripts
        }
        scanned += [
            (f"{SECTIONS_DIR}/{name}", self._read(root / SECTIONS_DIR / name))
            for name in self.section_scripts
        ]
        for rel, text in scanned:
            if text is None:
                self.missing_gates.append(rel)
                continue
            self.gates[rel] = [
                (tag, self.existing(SOURCE_TOKEN.findall(body))) for tag, body in gate_groups(text)
            ]
            self.gate_tokens[rel] = self.existing(SOURCE_TOKEN.findall(text))
            free, option = gate_contraction(text)
            if free:
                self.contraction.append((rel, free, option))
            if gate_spells_jcc(text):
                self.jcc_spellings.append(rel)
            for line in re.sub(r"\\\n\s*", " ", text).splitlines():
                if "-ffreestanding" in line and not line.lstrip().startswith("#"):
                    self.freestanding.update(
                        t
                        for t in SOURCE_TOKEN.findall(line)
                        if t.startswith("bcir_") and t.endswith(".c")
                    )
        fuzz_text = self._read(root / FUZZ_GATE)
        self.fuzz: list[tuple[str, str | None, list[str]]] | None = (
            None
            if fuzz_text is None
            else [(k, n, self.existing(s)) for k, n, s in fuzz_targets(fuzz_text)]
        )
        self.python: list[tuple[str, list[str]]] = []
        for tree in PYTHON_TREES:
            for path in sorted((root / tree).rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                text = self._read(path)
                if text is None:
                    continue
                rel_path = path.relative_to(root).as_posix()
                for number, group in enumerate(python_groups(text), 1):
                    tokens = self.existing(group)
                    if tokens:
                        self.python.append((f"{rel_path} (literal group {number})", tokens))
                if any(source in text for source in CONTRACTION_FREE):
                    for scope, sources, option in contraction_scopes(text):
                        self.contraction.append((f"{rel_path} {scope}", sources, option))
                if rel_path in SPEED_BUILDS or JCC_WORD in text:
                    named, calls, spells = jcc_facts(text)
                    if rel_path in SPEED_BUILDS:
                        self.speed_builds[rel_path] = (named, calls)
                    if (
                        spells
                        and rel_path not in JCC_SPELLERS
                        and not rel_path.startswith("bcir/tests/")
                    ):
                        self.jcc_spellings.append(rel_path)
        for rel in SPEED_BUILDS:
            self.speed_builds.setdefault(rel, None)
        self.seam: dict[str, tuple[set[str], set[str]] | None] = {}
        for rel, cpp_pattern, c_pattern in SEAM_PAIRS:
            text = self._read(root / rel)
            cpp_match = re.search(cpp_pattern, text, re.S) if text else None
            c_match = re.search(c_pattern, text, re.S) if text else None
            if cpp_match is None or c_match is None:
                self.seam[rel] = None
            else:
                self.seam[rel] = (
                    set(re.findall(r"(\w+\.cpp)", cpp_match.group(1))),
                    set(re.findall(r"(\w+\.c)\b", c_match.group(1))),
                )
        self.runtime_gate_text = self._read(root / RUNTIME_GATE) or ""
        self.tests_cmake_text = self._read(root / TESTS_CMAKE) or ""
        self.presets: dict | str | None = None
        if presets is not None:
            try:
                self.presets = json.loads(presets.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self.presets = f"{presets.name}: {exc}"

    @staticmethod
    def _read(path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    def source_text(self, source: str) -> str | None:
        """A runtime/c source's text (cached), or None when it cannot be read."""
        cache = self.__dict__.setdefault("_source_text", {})
        if source not in cache:
            cache[source] = self._read(self.c_dir / source) if self.exists(source) else None
        return cache[source]

    def exists(self, source: str) -> bool:
        return source in (self.cpp_files if source.endswith(".cpp") else self.c_files)

    def existing(self, tokens: list[str]) -> list[str]:
        seen: list[str] = []
        for token in tokens:
            if token not in seen and self.exists(token):
                seen.append(token)
        return seen


# --- the rules ------------------------------------------------------------------------------------


def check_schema(manifest: dict, errors: list[str]) -> None:
    if manifest.get("schema") != SCHEMA:
        errors.append(f"M1: schema is {manifest.get('schema')!r}, not {SCHEMA!r}")
    for key in manifest:
        if key not in TOP_KEYS:
            errors.append(f"M2: unknown top-level key {key!r}")
    for kind in KINDS:
        if not isinstance(manifest.get(kind), dict):
            errors.append(f"M1: no {kind!r} object")
    free = manifest.get("freestanding_checks")
    if not isinstance(free, list) or not free or any(not isinstance(f, str) for f in free):
        errors.append(
            "M1: freestanding_checks is missing or empty (the freestanding core is unproven)"
        )
    for kind in KINDS:
        for name, unit in _units(manifest, kind).items():
            where = f"{kind}/{name}"
            if not isinstance(unit, dict):
                errors.append(f"M2: {where} is not an object")
                continue
            for key in unit:
                if key not in UNIT_KEYS:
                    errors.append(f"M2: {where} has unknown key {key!r}")
            if not _sources(unit) or len(_sources(unit)) != len(unit.get("sources", [])):
                errors.append(f"M2: {where} needs a non-empty list of source strings")
            for key in ("libraries", "link", "options"):
                value = unit.get(key)
                if value is not None and (
                    not isinstance(value, list) or any(not isinstance(v, str) for v in value)
                ):
                    errors.append(f"M2: {where}.{key} is not a list of strings")
            if kind == "libraries":
                if unit.get("class") not in CLASSES:
                    errors.append(f"M2: {where} needs a class from {CLASSES}")
            elif "class" in unit:
                errors.append(f"M2: {where} carries a class; only libraries have one")
            if "cxx_standard" in unit:
                value = unit["cxx_standard"]
                if kind not in CPP_KINDS:
                    errors.append(f"M2: {where} carries cxx_standard; only seam units have one")
                elif isinstance(value, bool) or value not in CXX_STANDARDS:
                    errors.append(
                        f"M2: {where}.cxx_standard {value!r} is not one of {CXX_STANDARDS}"
                    )
            if kind in CPP_KINDS:
                own = unit.get("cxx_standard", 17)
                libs = unit.get("libraries")
                for lib in libs if isinstance(libs, list) else []:
                    dep = _units(manifest, "seam_libraries").get(lib)
                    if isinstance(dep, dict) and dep.get("cxx_standard", 17) == 23 and own != 23:
                        errors.append(f"M2: {where} is C++{own} but links {lib}, a C++23 library")
            if "max_len" in unit:
                value = unit["max_len"]
                if kind != "fuzzers":
                    errors.append(f"M2: {where} carries max_len; only fuzzers have one")
                elif not (isinstance(value, str) and value.isdigit() and int(value) > 0):
                    errors.append(f"M2: {where}.max_len must be a positive integer string")


def check_files_and_roles(manifest: dict, tree: Tree, errors: list[str]) -> None:
    role_of: dict[str, list[str]] = {}
    for kind in KINDS:
        ext = ".cpp" if kind in CPP_KINDS else ".c"
        for name, unit in _units(manifest, kind).items():
            for source in _sources(unit):
                if not source.endswith(ext) or "/" in source:
                    errors.append(f"M3: {kind}/{name} source {source!r} is not a {ext} basename")
                elif not tree.exists(source):
                    errors.append(
                        f"M3: {kind}/{name} source {source!r} is not in runtime/{'cpp' if ext == '.cpp' else 'c'}"
                    )
                role_of.setdefault(source, []).append(f"{kind}/{name}")
    for source, roles in sorted(role_of.items()):
        if len(roles) > 1:
            errors.append(f"M4: {source} is listed by {', '.join(roles)}; a source has one unit")
        if source.startswith("cfront_"):
            errors.append(f"M4: {source} is a fixture, never a unit")
    expected = {"bcir_": ("libraries", "tools"), "test_": ("harnesses",), "fuzz_": ("fuzzers",)}
    for source in tree.c_files:
        for prefix, kinds in expected.items():
            if source.startswith(prefix):
                roles = role_of.get(source, [])
                if not roles:
                    errors.append(f"M4: {source} is in runtime/c but no manifest unit lists it")
                elif roles[0].split("/")[0] not in kinds:
                    errors.append(f"M4: {source} belongs to {'/'.join(kinds)}, not {roles[0]}")
    for source in tree.cpp_files:
        roles = role_of.get(source, [])
        if not roles:
            errors.append(f"M4: {source} is in runtime/cpp but no manifest unit lists it")
        elif roles[0].split("/")[0] not in CPP_KINDS:
            errors.append(f"M4: {source} belongs to a seam unit, not {roles[0]}")


def check_references(manifest: dict, errors: list[str]) -> None:
    known = {kind: set(_units(manifest, kind)) for kind in LIBRARY_KINDS}
    for kind in KINDS:
        visible = known["libraries"] | (known["seam_libraries"] if kind in CPP_KINDS else set())
        for name, unit in _units(manifest, kind).items():
            for lib in _list(unit, "libraries"):
                if lib == name and kind in LIBRARY_KINDS:
                    errors.append(f"M5: {kind}/{name} links itself")
                elif lib not in visible:
                    errors.append(f"M5: {kind}/{name} links unknown library {lib!r}")
            for sys_lib in _list(unit, "link"):
                if sys_lib not in LINK_NAMES:
                    errors.append(f"M6: {kind}/{name} link {sys_lib!r} is not one of {LINK_NAMES}")
            for option in _list(unit, "options"):
                if not _is_option(option):
                    errors.append(f"M6: {kind}/{name} option {option!r} is not a flag")
    for kind in LIBRARY_KINDS:
        for name, unit in _units(manifest, kind).items():
            todo = list(_list(unit, "libraries"))
            seen: set[str] = set()
            while todo:
                lib = todo.pop()
                if lib == name:
                    errors.append(f"M5: {kind}/{name} is in a dependency cycle")
                    break
                if lib in seen:
                    continue
                seen.add(lib)
                found = _library(manifest, lib)
                if found is not None:
                    todo.extend(_list(found, "libraries"))


def check_classes(manifest: dict, tree: Tree, errors: list[str]) -> None:
    if not tree.classification:
        errors.append("M7: runtime/c/MEMORY_CLASSIFICATION.txt is missing or empty")
        return
    for name, unit in _units(manifest, "libraries").items():
        declared = unit.get("class") if isinstance(unit, dict) else None
        for source in _sources(unit):
            actual = tree.classification.get(source)
            if actual is None:
                errors.append(f"M7: libraries/{name} unit {source} is not classified")
            elif actual != declared:
                errors.append(f"M7: libraries/{name} is {declared} but {source} is {actual}")
    for name, unit in _units(manifest, "tools").items():
        for source in _sources(unit):
            if tree.classification.get(source) != "hosted_tool":
                errors.append(f"M7: tools/{name} main {source} is not a hosted_tool")


def check_freestanding(manifest: dict, tree: Tree, errors: list[str]) -> None:
    free = [f for f in manifest.get("freestanding_checks", []) if isinstance(f, str)]
    for source in free:
        if free.count(source) > 1:
            errors.append(f"M8: freestanding check {source} is listed twice")
        unit = _find_unit(manifest, source)
        if unit is None or unit[0] != "libraries":
            errors.append(f"M8: freestanding check {source} is not a library unit")
        elif tree.classification.get(source) != "freestanding_core":
            errors.append(
                f"M8: freestanding check {source} is classified {tree.classification.get(source)}"
            )
    for source in sorted(tree.freestanding - set(free)):
        errors.append(
            f"M8: the gates compile {source} -ffreestanding but freestanding_checks omits it"
        )


def _check_group(
    manifest: dict, errors: list[str], code: str, where: str, tokens: list[str]
) -> None:
    """The rule M9 and M10 share: named units exist in the manifest; the units co-named with a
    main lie in the closure of one of the mains named beside them."""
    mains: list[tuple[str, str, str]] = []
    others: list[str] = []
    for token in tokens:
        if token.startswith("cfront_"):
            continue
        unit = _find_unit(manifest, token)
        if unit is None:
            errors.append(f"{code}: {where} names {token}, which no manifest unit lists")
        elif unit[0] in LIBRARY_KINDS:
            others.append(token)
        else:
            mains.append((token, *unit))
    if not mains or not others:
        return
    covered: set[str] = set()
    for _token, kind, name in mains:
        covered.update(closure(manifest, kind, name)["sources"])
    for token in others:
        if token not in covered:
            names = ", ".join(f"{k}/{n}" for _t, k, n in mains)
            errors.append(
                f"{code}: {where} links {token} with {names}, outside the manifest closure"
            )


def check_gates(manifest: dict, tree: Tree, errors: list[str]) -> None:
    for rel in tree.missing_gates:
        errors.append(f"M9: {rel} is missing")
    for rel, groups in tree.gates.items():
        for tag, tokens in groups:
            _check_group(manifest, errors, "M9", f"{rel} {tag}", tokens)
        for token in tree.gate_tokens[rel]:
            if not token.startswith("cfront_") and _find_unit(manifest, token) is None:
                errors.append(f"M9: {rel} names {token}, which no manifest unit lists")
    if tree.fuzz is None:
        return
    fuzzers = _units(manifest, "fuzzers")
    seen_mains: set[str] = set()
    for key, gate_len, tokens in tree.fuzz:
        mains = [t for t in tokens if t.startswith("fuzz_")]
        if len(mains) != 1:
            errors.append(f"M9: fuzz target {key} names {len(mains)} fuzz_*.c mains")
            continue
        seen_mains.add(mains[0])
        unit = next((n for n, u in fuzzers.items() if mains[0] in _sources(u)), None)
        if unit is None:
            errors.append(f"M9: fuzz target {key} ({mains[0]}) has no manifest fuzzer")
            continue
        wanted = set(closure(manifest, "fuzzers", unit)["sources"])
        for token in tokens:
            if token not in wanted:
                errors.append(
                    f"M9: fuzz target {key} links {token}, outside fuzzers/{unit}'s closure"
                )
        ours = fuzzers[unit].get("max_len") if isinstance(fuzzers[unit], dict) else None
        if gate_len != ours:
            errors.append(
                f"M9: fuzz target {key} has -max_len {gate_len}, fuzzers/{unit} says {ours}"
            )
    for name, unit in fuzzers.items():
        for source in _sources(unit):
            if source not in seen_mains:
                errors.append(f"M9: fuzzers/{name} ({source}) is not a {FUZZ_GATE} target")


def check_python_harnesses(manifest: dict, tree: Tree, errors: list[str]) -> None:
    for where, tokens in tree.python:
        _check_group(manifest, errors, "M10", where, tokens)


def check_seam(manifest: dict, tree: Tree, errors: list[str]) -> None:
    seam = _units(manifest, "seam_libraries").get("bcir_seam")
    if not isinstance(seam, dict):
        errors.append("M11: seam_libraries/bcir_seam is missing")
        return
    cpp_units = set(_sources(seam))
    c_closure = set(closure(manifest, "seam_libraries", "bcir_seam")["sources"])
    for rel, lists in tree.seam.items():
        if lists is None:
            errors.append(f"M11: {rel} no longer spells the seam's unit lists")
            continue
        theirs_cpp, theirs_c = lists
        if theirs_cpp != cpp_units:
            errors.append(
                f"M11: {rel} C++ seam units {sorted(theirs_cpp)} != manifest {sorted(cpp_units)}"
            )
        for unit in sorted(theirs_c - c_closure):
            errors.append(f"M11: {rel} links {unit} into the seam, outside bcir_seam's closure")


def check_sections(manifest: dict, tree: Tree, errors: list[str]) -> None:
    sections = manifest.get("sections")
    if sections is None:
        sections = {}
    if not isinstance(sections, dict):
        errors.append("M13: sections is not an object")
        return
    variants = manifest.get("variants") if isinstance(manifest.get("variants"), dict) else {}
    kernels = manifest.get("kernels") if isinstance(manifest.get("kernels"), dict) else {}
    harnesses = (
        set(_units(manifest, "harnesses"))
        | set(variants)
        | set(_units(manifest, "tools"))
        | set(kernels)
    )
    registered: list[str] = []
    for name, section in sections.items():
        where = f"sections/{name}"
        if not isinstance(section, dict) or not {"script", "harnesses"} <= set(section) <= {
            "script",
            "harnesses",
            "varies",
            "compiler_only",
        }:
            errors.append(f"M13: {where} is not {{script, harnesses, varies?, compiler_only?}}")
            continue
        compiler_only = section.get("compiler_only", False)
        if "compiler_only" in section and compiler_only is not True:
            errors.append(f"M13: {where}.compiler_only is {compiler_only!r}; it is true or absent")
            compiler_only = False
        for pattern in (
            section.get("varies", []) if isinstance(section.get("varies", []), list) else [None]
        ):
            try:
                groups = re.compile(pattern).groups if isinstance(pattern, str) and pattern else -1
            except re.error:
                groups = -1
            if groups != 1:
                errors.append(
                    f"M13: {where}.varies entry {pattern!r} is not a regex with exactly one capture group"
                )
        script = section["script"]
        if (
            not isinstance(script, str)
            or not script.startswith(SECTIONS_DIR + "/")
            or not script.endswith(".sh")
        ):
            errors.append(f"M13: {where} script {script!r} is not a tools/c/sections/*.sh path")
        else:
            basename = script[len(SECTIONS_DIR) + 1 :]
            if basename not in tree.section_scripts:
                errors.append(f"M13: {where} script {script} does not exist")
            registered.append(basename)
        names = section["harnesses"]
        if compiler_only:
            # A section that takes no binary judges what the oracle emits under CC; one whose
            # script never runs a compiler would judge nothing the build or the compiler does (L2).
            if names != []:
                errors.append(
                    f"M13: {where} is compiler_only yet names binaries; a section takes binaries or none"
                )
            elif isinstance(script, str) and '"${CC}"' not in tree.section_texts.get(
                script[len(SECTIONS_DIR) + 1 :], ""
            ):
                errors.append(
                    f"M13: {where} is compiler_only but its script never runs ${{CC}}: it would judge nothing"
                )
            continue
        if not isinstance(names, list) or not names or any(not isinstance(h, str) for h in names):
            errors.append(f"M13: {where} needs a non-empty list of harness names")
            continue
        for harness in names:
            if harness not in harnesses:
                errors.append(
                    f"M13: {where} names {harness!r}, which is no manifest harness, variant, tool or kernel"
                )
        if len(set(names)) != len(names):
            errors.append(f"M13: {where} names a harness twice")
        sanitized = {
            repr(variants[h].get("sanitizer")) if isinstance(variants.get(h), dict) else "None"
            for h in names
        }
        if len(sanitized) > 1:
            errors.append(
                f"M13: {where} mixes sanitizer builds with others: a host without the runtime would run half of it"
            )
    for basename in tree.section_scripts:
        if basename not in registered:
            errors.append(f"M13: {SECTIONS_DIR}/{basename} is not a manifest section")
    for basename in sorted(set(registered)):
        if registered.count(basename) > 1:
            errors.append(f"M13: {SECTIONS_DIR}/{basename} is registered by two sections")
    # BUILD-8: BCIR Make runs every section as a task; the gate shows each recorded verdict once.
    gate = tree.runtime_gate_text
    if not all(token in gate for token in GATE_MAKE):
        errors.append(
            f"M13: {RUNTIME_GATE} does not build through BCIR Make with the sections planned "
            f"({'; '.join(GATE_MAKE)}): the verdicts it shows would come from no run"
        )
    missing = [token for token in GATE_GUARDS if token not in gate]
    if missing:
        errors.append(
            f"M13: {RUNTIME_GATE} could show an earlier run's verdict as this run's: it lacks "
            f"{'; '.join(missing)}"
        )
    shown = SHOW_SECTION.findall(gate)
    for name in sections:
        if shown.count(name) != 1:
            errors.append(
                f"M13: {RUNTIME_GATE} shows section {name} {shown.count(name)} time(s), not once"
            )
    for name in sorted(set(shown) - set(sections)):
        errors.append(f"M13: {RUNTIME_GATE} shows {name!r}, which is no manifest section")
    for script in sorted(set(GATE_CALL.findall(gate))):
        if script.startswith(SECTIONS_DIR + "/"):
            errors.append(
                f"M13: {RUNTIME_GATE} runs {script} itself; BCIR Make runs every section as a "
                "task, and the gate shows the verdict it recorded"
            )


def check_variants(manifest: dict, tree: Tree, errors: list[str]) -> None:
    variants = manifest.get("variants")
    if variants is None:
        return
    if not isinstance(variants, dict):
        errors.append("M14: variants is not an object")
        return
    harnesses = _units(manifest, "harnesses")
    unit_names = {name for kind in KINDS for name in _units(manifest, kind)}
    sections = manifest.get("sections") if isinstance(manifest.get("sections"), dict) else {}
    run = {
        h
        for s in sections.values()
        if isinstance(s, dict)
        for h in (s.get("harnesses") or [])
        if isinstance(h, str)
    }
    for name, variant in variants.items():
        where = f"variants/{name}"
        if not isinstance(variant, dict) or not set(variant) <= set(VARIANT_KEYS):
            errors.append(f"M14: {where} is not {{of, options?, mutation?, standard?, sanitizer?}}")
            continue
        if name in unit_names:
            errors.append(f"M14: {where} shadows a manifest unit of the same name")
        of = variant.get("of")
        if not isinstance(of, str) or of not in harnesses:
            errors.append(f"M14: {where} rebuilds {of!r}, which is not a manifest harness")
            continue
        options = variant.get("options")
        mutation = variant.get("mutation")
        standard = variant.get("standard")
        sanitizer = variant.get("sanitizer")
        if options is None and mutation is None and standard is None and sanitizer is None:
            errors.append(
                f"M14: {where} changes nothing (no options, mutation, standard or sanitizer)"
            )
        if standard is not None and (
            isinstance(standard, bool) or not isinstance(standard, int) or standard not in STANDARDS
        ):
            errors.append(
                f"M14: {where}.standard {standard!r} is not one of {', '.join(map(str, STANDARDS))} "
                f"(the harness's own is 23)"
            )
        if sanitizer is not None:
            if not isinstance(sanitizer, str) or sanitizer not in SANITIZERS:
                errors.append(
                    f"M14: {where}.sanitizer {sanitizer!r} is not one of {', '.join(SANITIZERS)}"
                )
            if SANITIZER_PROBE not in tree.runtime_gate_text:
                errors.append(
                    f"M14: {RUNTIME_GATE} shows {where}'s section without asking {SANITIZER_PROBE} whether the sanitizer runs here"
                )
        if options is not None and (
            not isinstance(options, list) or not options or any(not _is_option(o) for o in options)
        ):
            errors.append(f"M14: {where}.options is not a non-empty list of flags")
        if name not in run:
            errors.append(f"M14: {where} is run by no section (a binary nothing judges)")
        if mutation is None:
            continue
        if (
            not isinstance(mutation, dict)
            or set(mutation) != set(MUTATION_KEYS)
            or any(not isinstance(mutation[k], str) or not mutation[k] for k in MUTATION_KEYS)
        ):
            errors.append(
                f"M14: {where}.mutation is not {{file, find, replace}} of non-empty strings"
            )
            continue
        if mutation["find"] == mutation["replace"]:
            errors.append(f"M14: {where}.mutation changes nothing (replace == find)")
        if mutation["file"] not in closure(manifest, "harnesses", of)["sources"]:
            errors.append(
                f"M14: {where} mutates {mutation['file']}, which {of}'s closure does not compile"
            )
            continue
        text = tree.source_text(mutation["file"])
        count = text.count(mutation["find"]) if text is not None else 0
        if count != 1:
            errors.append(
                f"M14: {where}: the anchor occurs {count} time(s) in {mutation['file']}, not once"
            )


def kernel_problems(manifest: dict, name: str, facts: KernelFacts) -> list[str]:
    """What keeps the manifest kernel `name` from being written (empty when nothing does): its shape,
    its emitter, its arguments, its driver and its system libraries. The one predicate the checker
    (M15) and tools/build/emit_kernel.py ask, so the writer refuses exactly what the checker reports."""
    where = f"kernels/{name}"
    kernels = manifest.get("kernels")
    entry = kernels.get(name) if isinstance(kernels, dict) else None
    if entry is None:
        return [f"M15: no manifest kernel named {name!r}"]
    if not isinstance(entry, dict) or not {"emit", "args", "main"} <= set(entry) <= set(
        KERNEL_KEYS
    ):
        return [f"M15: {where} is not {{emit, args, main, link?}}"]
    problems: list[str] = []
    emit = entry["emit"]
    if not isinstance(emit, str) or not EMITTER_NAME.fullmatch(emit):
        problems.append(f"M15: {where}.emit {emit!r} is not an emit_* function name")
    elif emit not in facts.kernel_emitters:
        problems.append(f"M15: {where}.emit {emit} is no function of {KERNEL_EMITTERS}")
    args = entry["args"]
    if not isinstance(args, list) or any(
        isinstance(a, bool) or not isinstance(a, (int, str)) for a in args
    ):
        problems.append(f"M15: {where}.args is not a list of integers and strings")
    main = entry["main"]
    if not isinstance(main, str) or not DRIVER_NAME.fullmatch(main):
        problems.append(f"M15: {where}.main {main!r} is not a driver basename (name.c)")
    elif main not in facts.kernel_mains:
        problems.append(f"M15: {where}.main {main} does not exist under {KERNELS_DIR}/")
    if "link" in entry and (
        not isinstance(entry["link"], list)
        or not entry["link"]
        or any(lib not in LINK_NAMES for lib in entry["link"])
    ):
        problems.append(f"M15: {where}.link is not a non-empty list of {', '.join(LINK_NAMES)}")
    return problems


def check_kernels(manifest: dict, tree: Tree, errors: list[str]) -> None:
    kernels = manifest.get("kernels")
    if kernels is None:
        kernels = {}
    if not isinstance(kernels, dict):
        errors.append("M15: kernels is not an object")
        return
    variants = manifest.get("variants") if isinstance(manifest.get("variants"), dict) else {}
    taken = {name for kind in KINDS for name in _units(manifest, kind)} | set(variants)
    sections = manifest.get("sections") if isinstance(manifest.get("sections"), dict) else {}
    run = {
        h
        for s in sections.values()
        if isinstance(s, dict)
        for h in (s.get("harnesses") or [])
        if isinstance(h, str)
    }
    drivers: list[str] = []
    for name, entry in kernels.items():
        where = f"kernels/{name}"
        errors.extend(kernel_problems(manifest, name, tree))
        if isinstance(entry, dict) and isinstance(entry.get("main"), str):
            drivers.append(entry["main"])
        if name in taken:
            errors.append(f"M15: {where} shadows a manifest unit or variant of the same name")
        if name not in run:
            errors.append(f"M15: {where} is run by no section (a binary nothing judges)")
    for main in tree.kernel_mains:
        count = drivers.count(main)
        if count != 1:
            errors.append(f"M15: {KERNELS_DIR}/{main} is the driver of {count} kernels, not one")


def check_presets(presets: dict | str | None, errors: list[str], workers: int = WORKERS) -> None:
    if presets is None:
        return
    if not isinstance(presets, dict):
        errors.append(f"M12: {presets}")
        return
    configure = {p.get("name") for p in presets.get("configurePresets", [])}
    if not configure:
        errors.append("M12: no configure presets")
    for preset in presets.get("buildPresets", []):
        if preset.get("jobs") != workers:
            errors.append(
                f"M12: build preset {preset.get('name')!r} runs {preset.get('jobs')} jobs, not {workers}"
            )
        if preset.get("configurePreset") not in configure:
            errors.append(
                f"M12: build preset {preset.get('name')!r} names an unknown configure preset"
            )
    tests = presets.get("testPresets", [])
    if not tests:
        errors.append("M12: no test presets")
    for preset in tests:
        jobs = (
            preset.get("execution", {}).get("jobs")
            if isinstance(preset.get("execution"), dict)
            else None
        )
        if jobs != workers:
            errors.append(
                f"M12: test preset {preset.get('name')!r} runs {jobs} jobs, not {workers}"
            )
        if preset.get("configurePreset") not in configure:
            errors.append(
                f"M12: test preset {preset.get('name')!r} names an unknown configure preset"
            )


def check_delegated(manifest: dict, tree: Tree, errors: list[str]) -> None:
    delegated = manifest.get("delegated")
    if delegated is None:
        delegated = {}
    if not isinstance(delegated, dict):
        errors.append("M16: delegated is not an object")
        return
    gate = tree.runtime_gate_text
    scripts: dict[str, str] = {}
    for name, entry in delegated.items():
        where = f"delegated/{name}"
        if not DELEGATED_NAME.fullmatch(name):
            errors.append(f"M16: {where} is no CTest name `c-*` or `cpp-*` (lower case, hyphens)")
        if not isinstance(entry, dict) or set(entry) != set(DELEGATED_KEYS):
            errors.append(f"M16: {where} is not {{script, labels}}")
            continue
        labels = entry["labels"]
        if (
            not isinstance(labels, list)
            or not labels
            or any(label not in DELEGATED_LABELS for label in labels)
            or len(set(labels)) != len(labels)
        ):
            errors.append(f"M16: {where}.labels is not a non-empty list of {DELEGATED_LABELS}")
        script = entry["script"]
        if not isinstance(script, str) or script not in GATES:
            errors.append(
                f"M16: {where} script {script!r} is not one of the gates M9 reads ({', '.join(GATES)})"
            )
            continue
        if script in (RUNTIME_GATE, FUZZ_GATE, SANITIZER_GATE):
            errors.append(
                f"M16: {where} delegates to {script}, which the runtime gate does not delegate to"
            )
            continue
        if script in tree.missing_gates:
            errors.append(f"M16: {where} script {script} does not exist")
        if script in scripts.values():
            errors.append(f"M16: {where} delegates to {script}, as another entry does")
        scripts[name] = script
        calls = gate.count(f'"${{ROOT}}/{script}"')
        if calls != 1:
            errors.append(f"M16: {RUNTIME_GATE} calls {script} {calls} times, not once")
            continue
        guarded = re.compile(
            r'if \[ "\$\{'
            + DELEGATED_SWITCH
            + r':-0\}" = "1" \]; then\n  echo "  SKIP [^"\n]*\('
            + DELEGATED_SWITCH
            + r"=1; CTest runs it as "
            + re.escape(name)
            + r'\)"\nelif (?:CC="\$\{CC\}" )?bash "\$\{ROOT\}/'
            + re.escape(script)
            + '"'
        )
        if not guarded.search(gate):
            errors.append(
                f"M16: {RUNTIME_GATE} calls {script} outside the {DELEGATED_SWITCH} guard naming {name}: "
                "CTest would run it twice, or the gate's log would not say where it ran"
            )
    # The closed world: every script the gate calls is accounted for.
    for script in sorted(set(GATE_CALL.findall(gate))):
        if script.startswith(SECTIONS_DIR + "/") or script in scripts.values():
            continue
        if script == SANITIZER_GATE:
            if f'if [ "${{{SANITIZER_SWITCH}:-0}}" = "1" ]; then' not in gate:
                errors.append(
                    f"M16: {RUNTIME_GATE} calls {script} without its {SANITIZER_SWITCH} guard"
                )
            continue
        errors.append(
            f"M16: {RUNTIME_GATE} calls {script}, which is no section and no `delegated` entry: "
            "CTest would run it only inside c-runtime"
        )
    # CMake registers the entries from the manifest, and the c-runtime entry carries the switch.
    cmake = tree.tests_cmake_text
    if scripts and "IN LISTS BCIR_MANIFEST_delegated" not in cmake:
        errors.append(f"M16: {TESTS_CMAKE} does not register the manifest's delegated gates")
    runtime_entry = re.search(r"bcir_add_shell_gate\(c-runtime [^)]*\)", cmake)
    if scripts and (runtime_entry is None or f"{DELEGATED_SWITCH}=1" not in runtime_entry.group(0)):
        errors.append(
            f"M16: {TESTS_CMAKE}'s c-runtime entry does not set {DELEGATED_SWITCH}=1: ctest would run "
            "every delegated gate twice"
        )


def check_contraction(manifest: dict, tree: Tree, errors: list[str]) -> None:
    for kind in C_KINDS:
        for name, unit in _units(manifest, kind).items():
            free = sorted(set(_sources(unit)) & set(CONTRACTION_FREE))
            if free and CONTRACTION_OFF not in _list(unit, "options"):
                errors.append(
                    f"M17: {kind}/{name} compiles {', '.join(free)} without {CONTRACTION_OFF} "
                    "(unscoped: clang contracts by default where the target can fuse, GCC outside ISO mode)"
                )
            for option in _list(unit, "options"):
                if CONTRACTION_ON.match(option):
                    errors.append(
                        f"M17: {kind}/{name} passes {option}, turning contraction back on"
                    )
    for name, variant in _units(manifest, "variants").items():
        for option in _list(variant, "options"):
            if CONTRACTION_ON.match(option):
                errors.append(f"M17: variants/{name} passes {option}, turning contraction back on")
    for where, sources, option in tree.contraction:
        if not option:
            errors.append(
                f"M17: {where} compiles {', '.join(sources)} and names no {CONTRACTION_OFF} beside it"
            )
    for source, stated in sorted(tree.contraction_pragma.items()):
        if not stated:
            errors.append(
                f"M17: runtime/c/{source} does not state #pragma STDC FP_CONTRACT OFF in its own source"
                " (the flag alone holds it; CSUB-6b)"
                if stated is not None
                else f"M17: runtime/c/{source} is missing"
            )


def check_jcc(manifest: dict, tree: Tree, errors: list[str]) -> None:
    kind, name = JCC_UNIT
    unit = _units(manifest, kind).get(name)
    sources: set[str] = set()
    if unit is None:
        errors.append(f"M18: {kind}/{name}, the decoder's units, is not in the manifest")
    else:
        sources = set(_sources(unit))
        options = _list(unit, "options")
        for option in JCC_OPTIONS:
            if option not in options:
                errors.append(
                    f"M18: {kind}/{name} lacks {option} (on the Cascade Lake core KERNEL-ALIGN "
                    "measured, the decoder's vector kernels read up to x1.35 slower at some "
                    "placements without it)"
                )
    for k in (*KINDS, "variants"):
        for n, u in _units(manifest, k).items():
            for option in _list(u, "options"):
                if JCC_WORD in option and ((k, n) != JCC_UNIT or option not in JCC_OPTIONS):
                    errors.append(
                        f"M18: {k}/{n} passes {option}: the mitigation is {kind}/{name}'s alone, "
                        f"spelled {' and '.join(JCC_OPTIONS)}"
                    )
    for rel, facts in tree.speed_builds.items():
        if facts is None:
            errors.append(f"M18: {rel}, a build that times the decoder's units, is missing")
            continue
        named, calls = facts
        if not named & sources:
            errors.append(
                f"M18: {rel} names none of {kind}/{name}'s sources: a speed build that builds no "
                "decoder unit"
            )
        if not calls:
            errors.append(
                f"M18: {rel} builds the decoder's units without bcir.toolchain.unit_options: a "
                "build the repository times takes the manifest's options"
            )
    for where in tree.jcc_spellings:
        errors.append(
            f"M18: {where} spells the JCC-erratum mitigation itself; take it from the manifest "
            "(bcir.toolchain.unit_options)"
        )


def check(manifest: dict, tree: Tree | None = None) -> list[str]:
    """Every finding over `manifest` against the tree (empty when clean)."""
    if tree is None:
        tree = Tree()
    errors: list[str] = []
    check_schema(manifest, errors)
    if errors:
        return errors  # the shape is wrong; the rules below would only echo it
    check_files_and_roles(manifest, tree, errors)
    check_references(manifest, errors)
    check_classes(manifest, tree, errors)
    check_freestanding(manifest, tree, errors)
    check_gates(manifest, tree, errors)
    check_python_harnesses(manifest, tree, errors)
    check_seam(manifest, tree, errors)
    check_sections(manifest, tree, errors)
    check_variants(manifest, tree, errors)
    check_kernels(manifest, tree, errors)
    check_delegated(manifest, tree, errors)
    check_contraction(manifest, tree, errors)
    check_jcc(manifest, tree, errors)
    check_presets(tree.presets, errors)
    return errors


# --- D1: the dependency index -------------------------------------------------------------------
# The index's schema is the package's (bcir.toolchain.deps_index_problems): a harness that reads the
# index with BCIR_DEPS_INDEX set holds it to the same predicate this rule does (BUILD-4, laws.md L14).


def _toolchain():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import bcir.toolchain as toolchain

    return toolchain


def check_deps_index(path: Path) -> list[str]:
    """Findings over the configure's dependency index (empty when it is well-formed)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"D1: {path}: {exc}"]
    try:
        data = json.loads(text)
    except ValueError as exc:
        return [f"D1: {path} is not JSON ({exc})"]
    return [f"D1: {problem}" for problem in _toolchain().deps_index_problems(data)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--check", action="store_true", help="reconcile the manifest with the tree")
    parser.add_argument(
        "--closure", metavar="UNIT", help="print what a unit links (kind/name or name)"
    )
    parser.add_argument(
        "--deps-index", type=Path, metavar="JSON", help="validate a configure's bcir-deps.json"
    )
    args = parser.parse_args(argv)
    if args.deps_index is not None:
        errors = check_deps_index(args.deps_index)
        for error in errors:
            print(f"FAIL: {error}")
        if errors:
            print(f"deps-index: {len(errors)} finding(s) in {args.deps_index}")
            return 1
        print(f"deps-index: ok ({args.deps_index})")
        return 0
    try:
        manifest = load(args.manifest)
    except ManifestError as exc:
        print(f"manifest: unusable: {exc}")
        return 2
    if args.closure:
        kind, _, name = args.closure.rpartition("/")
        for k in [kind] if kind else list(KINDS):
            if name in _units(manifest, k):
                data = closure(manifest, k, name)
                print(f"{k}/{name}")
                for key in ("sources", "libraries", "link", "options"):
                    print(f"  {key}: {' '.join(data[key])}")
                return 0
        print(f"manifest: no unit named {args.closure!r}")
        return 2
    errors = check(manifest)
    counts = {kind: len(_units(manifest, kind)) for kind in KINDS}
    for error in errors:
        print(f"FAIL: {error}")
    summary = ", ".join(f"{n} {kind}" for kind, n in counts.items())
    sections = manifest.get("sections")
    summary += f", {len(sections) if isinstance(sections, dict) else 0} sections"
    variants = manifest.get("variants")
    summary += f", {len(variants) if isinstance(variants, dict) else 0} variants"
    kernels = manifest.get("kernels")
    summary += f", {len(kernels) if isinstance(kernels, dict) else 0} kernels"
    delegated = manifest.get("delegated")
    summary += f", {len(delegated) if isinstance(delegated, dict) else 0} delegated gates"
    free = (
        len(manifest.get("freestanding_checks", []))
        if isinstance(manifest.get("freestanding_checks"), list)
        else 0
    )
    if errors:
        print(f"manifest: {len(errors)} finding(s) over {summary}, {free} freestanding checks")
        return 1
    print(
        f"manifest: ok ({summary}, {free} freestanding checks; gates, harnesses, classes, presets reconciled)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
