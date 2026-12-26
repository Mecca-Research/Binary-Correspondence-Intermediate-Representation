"""The RED-sweep harness, driven into each way it could produce a false verdict.

`docs/security/laws.md` L25 says a fault injection must reach the code under test,
and lists four properties that make a sweep's verdict worth reading. A law with no
witness is a paragraph (L22), so each property is exercised here against a
synthetic gate rather than a real one -- the expensive rails stay out of the unit
tier (L19), and a synthetic subject lets the harness be driven into refusals that
a real gate would never produce on demand.

The load-bearing test is `test_a_same_length_fault_is_not_compiled_away`: it primes
the bytecode cache exactly the way a control run does, then injects a replacement
of identical length, and asserts the gate subprocess observes the *new* value. That
is the defect L25 was written for, and without the harness's bytecode discard it
fails.

**Every test here is a module-level function, and that is load-bearing rather than
stylistic.** `run_all` discovers tests with `dir(module)` and a `test_` prefix, so a
`unittest.TestCase` subclass contributes *nothing* to the suite -- the class name
does not start with `test_`, and its methods are never reached. This file was first
written with four TestCase classes: it was registered in `run_all._MODULES`,
`test_registry_complete` passed because the registration existed, the runner
reported its usual total, and all thirteen tests below ran zero times. Registration
is a claim about what *runs*, and `test_registry_complete` now checks that claim
directly.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.testing.red_sweep import (  # noqa: E402
    BUILD_FINDING,
    FINDING,
    Fault,
    Sweep,
    SweepError,
    load_table,
)

#: A subject with one constant, and a gate that reports the constant it actually
#: imported. The gate is red exactly when the constant is not the expected value,
#: and it names its check the way every gate in this tree does.
_SUBJECT = "THRESHOLD = 0.70\n"
_GATE = """import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import subject

if subject.THRESHOLD != 0.70:
    print("gate: FAILED")
    print(f"  - threshold: subject says {subject.THRESHOLD}, expected 0.70")
    raise SystemExit(1)
print("gate: PASSED")
"""


class _Bench:
    """A throwaway subject-and-gate pair, removed however the test leaves.

    A context manager rather than `addCleanup` because these are plain functions;
    the directory has to go even when an assertion raises, and a `finally` around
    every body would be the same thing written thirteen times.
    """

    def __enter__(self) -> tuple[Path, Path, list[str]]:
        self.directory = Path(tempfile.mkdtemp(prefix="bcir-red-sweep-"))
        subject = self.directory / "subject.py"
        subject.write_text(_SUBJECT, encoding="utf-8", newline="\n")
        (self.directory / "gate.py").write_text(_GATE, encoding="utf-8", newline="\n")
        return self.directory, subject, [sys.executable, str(self.directory / "gate.py")]

    def __exit__(self, *_exc) -> bool:
        shutil.rmtree(self.directory, ignore_errors=True)
        return False


def _sweep(directory: Path, command: list[str], faults: list[Fault]) -> Sweep:
    return Sweep(command=command, faults=faults, cwd=directory, timeout=120)


def _refused(call, *args) -> str:
    """Run `call` expecting a `SweepError`, and hand back its message.

    A refusal asserted by `try/except` alone passes when nothing is raised at all,
    which is the one outcome these tests exist to catch.
    """
    try:
        call(*args)
    except SweepError as exc:
        return str(exc)
    raise AssertionError(f"{call!r} returned instead of refusing")


# -- each way the harness could report something it cannot stand behind --------


def test_an_empty_fault_table_is_refused():
    with _Bench() as (directory, _, command):
        message = _refused(_sweep(directory, command, []).run)
        assert "injects nothing" in message, message


def test_an_anchor_that_matches_nothing_is_a_harness_error():
    """Otherwise a gate that passes because nothing changed reads as 'not caught'."""
    with _Bench() as (directory, subject, command):
        fault = Fault("absent anchor", "threshold", subject, "NOT_IN_THE_FILE = 1", "x = 2")
        message = _refused(_sweep(directory, command, [fault]).run)
        assert "occurs 0 time(s)" in message, message
        assert subject.read_text(encoding="utf-8") == _SUBJECT


def test_an_anchor_that_matches_twice_is_refused():
    """Two defects attributed to one check is not one experiment."""
    with _Bench() as (directory, subject, command):
        subject.write_text(_SUBJECT + _SUBJECT, encoding="utf-8", newline="\n")
        fault = Fault(
            "doubled anchor", "threshold", subject, "THRESHOLD = 0.70", "THRESHOLD = 0.55"
        )
        message = _refused(_sweep(directory, command, [fault]).run)
        assert "occurs 2 time(s)" in message, message


def test_a_replacement_identical_to_its_anchor_is_refused():
    """A fault that changes nothing would be reported as a defect nobody caught."""
    with _Bench() as (directory, subject, command):
        fault = Fault("no-op fault", "threshold", subject, "THRESHOLD = 0.70", "THRESHOLD = 0.70")
        message = _refused(_sweep(directory, command, [fault]).run)
        assert "did not change" in message, message


def test_a_control_run_that_is_already_red_invalidates_the_sweep():
    """Every row below a red control is meaningless, so there are no rows."""
    with _Bench() as (directory, subject, command):
        subject.write_text("THRESHOLD = 0.11\n", encoding="utf-8", newline="\n")
        fault = Fault("anything", "threshold", subject, "0.11", "0.22")
        message = _refused(_sweep(directory, command, [fault]).run)
        assert "already FAILING" in message, message


# -- the outcomes that look alike in a bad sweep -------------------------------


def test_a_caught_fault_is_red_and_the_tree_is_restored():
    with _Bench() as (directory, subject, command):
        before = subject.read_bytes()
        fault = Fault("threshold moves", "threshold", subject, "0.70", "0.55")
        sweep = _sweep(directory, command, [fault])
        assert sweep.run() == 0
        assert sweep.results[0].verdict == "RED"
        assert "threshold" in sweep.results[0].fired
        assert subject.read_bytes() == before, "the sweep left the tree modified"


def test_a_gate_that_passes_with_the_defect_in_is_not_caught():
    """The honest negative: the check exists, ran, and did not notice."""
    with _Bench() as (directory, subject, command):
        subject.write_text(_SUBJECT + "UNUSED = 1\n", encoding="utf-8", newline="\n")
        fault = Fault("an ignored constant", "threshold", subject, "UNUSED = 1", "UNUSED = 2")
        sweep = _sweep(directory, command, [fault])
        assert sweep.run() == 1
        assert sweep.results[0].verdict == "NOT CAUGHT"


def test_the_wrong_check_firing_is_not_a_catch():
    """A gate going red for an unrelated reason has not demonstrated this check."""
    with _Bench() as (directory, subject, command):
        fault = Fault("threshold moves", "some-other-check", subject, "0.70", "0.55")
        sweep = _sweep(directory, command, [fault])
        assert sweep.run() == 1
        assert sweep.results[0].verdict == "WRONG CHECK"


#: A gate that builds its subject before it checks it, as the C gates build their harnesses: a
#: subject that does not compile is the finding `build` and nothing is checked; one that compiles
#: is checked, and may also report a helper of its own that did not build (`BROKEN_HELPER`).
_BUILD_GATE = """import sys
from pathlib import Path
here = Path(__file__).resolve().parent
try:
    compile((here / "subject.py").read_text(encoding="utf-8"), "subject.py", "exec")
except SyntaxError as exc:
    print("gate: FAILED")
    print(f"  - build: subject.py does not compile: {exc.msg}")
    raise SystemExit(1)
sys.path.insert(0, str(here))
import subject
failed = False
if subject.THRESHOLD != 0.70:
    print(f"  - threshold: subject says {subject.THRESHOLD}, expected 0.70")
    failed = True
if getattr(subject, "BROKEN_HELPER", False):
    print("  - build: the helper this gate builds beside the subject did not build")
    failed = True
print("gate: FAILED" if failed else "gate: PASSED")
raise SystemExit(1 if failed else 0)
"""


def _build_gate(directory: Path) -> list[str]:
    gate = directory / "build_gate.py"
    gate.write_text(_BUILD_GATE, encoding="utf-8", newline="\n")
    return [sys.executable, str(gate)]


def test_a_fault_that_stops_the_build_is_not_a_catch():
    """RED-VACUITY: a run that went red because the mutant did not build never ran the check the
    fault names. The native trainer's C harness builds under -Werror, and committed entries whose
    mutants only left a name unused were scored RED that way (docs/security/laws.md L25); the
    sweep now calls such a run DOES NOT BUILD, a miss -- the gate's own `build` finding, never the
    check."""
    with _Bench() as (directory, subject, _):
        command = _build_gate(directory)
        before = subject.read_bytes()
        unbuilt = Fault("a threshold that does not compile", "threshold", subject, "0.70", "0.70 +")
        helper = Fault("a helper that does not build", "threshold", subject, "THRESHOLD = 0.70",
                       "THRESHOLD = 0.70\nBROKEN_HELPER = True")  # fmt: skip
        sweep = _sweep(directory, command, [unbuilt, helper])
        assert sweep.run() == 2
        for result in sweep.results:
            assert result.verdict == "DOES NOT BUILD", result
            assert result.fired == ("build",) and not result.caught, result
            assert "the defect stopped the build before 'threshold' could run" in result.detail
        assert "subject.py does not compile" in sweep.results[0].detail, sweep.results[0].detail
        assert "the helper this gate builds" in sweep.results[1].detail, sweep.results[1].detail
        assert "DOES NOT BUILD" in sweep.report()
        assert subject.read_bytes() == before, "the sweep left the tree modified"


def test_the_check_firing_beside_a_build_finding_is_still_red():
    """The other half: a check that examined the defect and fired is a catch, whatever else in
    the gate did not build -- and a fault that builds reaches its check, through the same gate."""
    with _Bench() as (directory, subject, _):
        command = _build_gate(directory)
        both = Fault("the threshold moves and a helper does not build", "threshold", subject,
                     "THRESHOLD = 0.70", "THRESHOLD = 0.55\nBROKEN_HELPER = True")  # fmt: skip
        builds = Fault("the threshold moves", "threshold", subject, "0.70", "0.55")
        sweep = _sweep(directory, command, [both, builds])
        assert sweep.run() == 0
        assert [r.verdict for r in sweep.results] == ["RED", "RED"], sweep.report()
        assert sweep.results[0].fired == ("build", "threshold"), sweep.results[0]
        assert sweep.results[1].fired == ("threshold",), sweep.results[1]


def test_every_gate_that_builds_a_harness_reports_the_finding_the_sweep_reads():
    """The C gates spell the build finding in their own sources; a gate that renamed it would turn
    every mutant it cannot build back into a WRONG CHECK the sweep cannot tell from a real one."""
    for gate in ("check_ring.py", "check_handoff.py", "check_planner.py", "check_hydrate.py"):
        source = (_REPO_ROOT / "tools" / "c" / gate).read_text(encoding="utf-8")
        assert f'print(f"  - {BUILD_FINDING}: {{exc}}")' in source, gate


def test_a_gate_that_cannot_be_launched_is_a_verdict_not_a_catch():
    """L1: a harness error is reported as one, never as evidence."""
    with _Bench() as (directory, subject, _):
        fault = Fault("threshold moves", "threshold", subject, "0.70", "0.55")
        sweep = _sweep(directory, [str(directory / "no-such-binary")], [fault])
        _refused(sweep.run)


# -- L25's own defect: the fault that never reached the interpreter ------------


def test_a_same_length_fault_is_not_compiled_away():
    """The regression test for the observed defect.

    The control run imports `subject` and leaves a `.pyc` behind. The fault below
    replaces four characters with four characters, so the cached module can still
    satisfy CPython's `(mtime, size)` check within the same second. Without the
    harness's bytecode discard the gate re-imports the *old* constant, passes, and
    the sweep reports a defect nobody caught.
    """
    with _Bench() as (directory, subject, command):
        fault = Fault("same-length threshold", "threshold", subject, "0.70", "0.55")
        assert len("0.70") == len("0.55"), "the premise of this test"

        sweep = _sweep(directory, command, [fault])
        assert sweep.run() == 0, "a same-length fault was compiled away"
        assert sweep.results[0].verdict == "RED"


def test_discarding_bytecode_removes_what_a_run_leaves_behind():
    with _Bench() as (directory, _, command):
        sweep = _sweep(directory, command, [])
        sweep.run_gate()
        cached = list(directory.rglob("*.pyc"))
        assert cached, "the gate did not leave bytecode; the premise is gone"
        assert sweep.discard_bytecode() >= len(cached)
        assert not list(directory.rglob("*.pyc"))


# -- the committed tables are loadable, anchored, and about real gates ---------


def test_every_committed_table_loads_and_anchors_exactly_once():
    tables = sorted((_REPO_ROOT / "tools" / "testing" / "faults").glob("*.json"))
    assert len(tables) >= 3, "the standing evidence has gone missing"
    for table in tables:
        command, faults = load_table(table)
        assert faults, f"{table.name} declares no faults"
        # The gate is a Python script; arguments may follow it (alias.json requires the LLVM
        # toolset, so a host without one fails the control instead of missing the LLVM faults).
        assert any(Path(part).name.endswith(".py") for part in command[1:]), command
        for fault in faults:
            text = fault.path.read_text(encoding="utf-8")
            assert fault.anchor_count(text) == 1, (
                f"{table.name}: {fault.label!r} anchors {fault.anchor_count(text)} time(s) "
                f"in {fault.path.name} -- the table has drifted from the code it injects into"
            )
            assert fault.old != fault.new, f"{table.name}: {fault.label!r} changes nothing"


def test_every_test_a_committed_table_runs_is_defined():
    """A table's gate names its tests, `MODULE:FUNCTION`. One that was renamed left its table's
    control run red, so nothing in that table could be judged (exit 2), and nobody learned of it
    until someone ran the table by hand. Read from the source, so no test module is imported."""
    defined: dict[str, set[str]] = {}
    named = 0
    for table in sorted((_REPO_ROOT / "tools" / "testing" / "faults").glob("*.json")):
        command, faults = load_table(table)
        runs = set()
        for at, part in enumerate(command):
            if not re.fullmatch(r"bcir(\.\w+)+:\w+(,\w+)*", part) or command[at - 1] == "--require":
                continue  # `--require` names a constant: a compiler the host must have
            module, names = part.split(":")
            if module not in defined:
                source = _REPO_ROOT.joinpath(*module.split(".")).with_suffix(".py")
                body = ast.parse(source.read_text(encoding="utf-8")).body
                defined[module] = {n.name for n in body if isinstance(n, ast.FunctionDef)}
            for name in names.split(","):
                assert name in defined[module], f"{table.name} runs {part}, which is not defined"
                runs.add(name)
                named += 1
        for fault in faults if runs else ():
            if fault.expects.startswith("test_"):
                assert any(name.startswith(fault.expects) for name in runs), (
                    f"{table.name}: {fault.label!r} expects {fault.expects}, which its gate never runs"
                )
    assert named > 1000, named


def test_a_malformed_table_is_refused_rather_than_partly_run():
    directory = Path(tempfile.mkdtemp(prefix="bcir-red-table-"))
    try:
        for name, payload in (
            ("not-an-object.json", "[]"),
            ("no-command.json", json.dumps({"faults": []})),
            ("empty-faults.json", json.dumps({"command": ["@python", "x.py"], "faults": []})),
            (
                "missing-field.json",
                json.dumps({"command": ["@python", "x.py"], "faults": [{"label": "a"}]}),
            ),
            ("unreadable.json", "{not json"),
        ):
            path = directory / name
            path.write_text(payload, encoding="utf-8", newline="\n")
            _refused(load_table, path)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


# -- the test gate: the check a fault table names when its law lives in test functions --

#: A module of named tests for `tools/testing/check_tests.py` to run: one that passes, one
#: that fails, one that tries to end the process, and a capability flag that is off.
_TESTS_SUBJECT = """import sys

READY = False


def passes():
    pass


def fails():
    assert 1 == 2, "one is not two"


def exits():
    sys.exit(0)


def unbuilt():
    from bcir.toolchain import BuildFailed

    raise BuildFailed("the subject's build", "In file included from s.c:1:\\n"
                      "s.h:3:9: error: unused variable 'x' [-Werror,-Wunused-variable]\\n1 error generated.\\n")
"""


def _check_tests(*args: str) -> tuple[int, str, set[str]]:
    """Run the test gate over `_TESTS_SUBJECT`; its exit code, its output and the findings
    `red_sweep` would read from that output."""
    directory = Path(tempfile.mkdtemp(prefix="bcir-check-tests-"))
    try:
        (directory / "gate_subject.py").write_text(_TESTS_SUBJECT, encoding="utf-8", newline="\n")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(directory), env.get("PYTHONPATH", "")) if p
        )
        run = subprocess.run(
            [sys.executable, str(_REPO_ROOT / "tools" / "testing" / "check_tests.py"), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    fired = {m.group(1) for line in run.stdout.splitlines() if (m := FINDING.match(line))}
    return run.returncode, run.stdout, fired


def test_the_test_gate_names_each_failing_test_as_a_finding():
    code, out, fired = _check_tests("gate_subject:passes", "gate_subject:fails")
    assert (code, fired) == (1, {"fails"}), (code, out)
    assert "  ok passes" in out, out
    code, out, fired = _check_tests("gate_subject:passes")
    assert (code, fired) == (0, set()), (code, out)


def test_a_test_whose_own_build_failed_is_the_build_finding():
    """RED-VACUITY on the test gate: a test stopped by its own build (`BuildFailed`) ran none of
    its assertions, so its finding is `build` -- naming the test, the build and the compiler's
    first error -- and never the test's own name, which the sweep would read as a catch."""
    code, out, fired = _check_tests("gate_subject:unbuilt", "gate_subject:passes")
    assert (code, fired) == (1, {BUILD_FINDING}), (code, out)
    assert (
        "  - build: unbuilt: the subject's build failed: "
        "s.h:3:9: error: unused variable 'x' [-Werror,-Wunused-variable]"
    ) in out, out
    assert "  - unbuilt:" not in out and "  ok passes" in out, out


def test_a_test_that_ends_the_process_is_a_finding_not_a_pass():
    # `sys.exit(0)` inside a test must not end the gate green with the rest unrun
    code, out, fired = _check_tests("gate_subject:exits", "gate_subject:passes")
    assert (code, fired) == (1, {"exits"}), (code, out)
    assert "  ok passes" in out, out


def test_the_test_gate_is_unavailable_rather_than_vacuous():
    # a capability the tests return early without, absent: exit 2 and no test run -- never a pass
    code, out, fired = _check_tests("--require", "gate_subject:READY", "gate_subject:passes")
    assert (code, fired) == (2, {"unavailable"}), (code, out)
    assert "ok passes" not in out, out
    # a name that is no test function is a gate that cannot run what it was asked to
    for spec in ("gate_subject:missing", "gate_subject:READY", "gate_subject", "no_module:x"):
        code, out, fired = _check_tests(spec)
        assert (code, fired) == (2, {"unresolved"}), (spec, code, out)
