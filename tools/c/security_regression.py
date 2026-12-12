#!/usr/bin/env python3
"""The security-regression corpus's gate (IF-7): every case under runtime/c/security-regression/
holds on today's code and FAILS on its pre-fix code.

    python3 tools/c/security_regression.py [--case NAME]

Each case is built from its manifest unit's own closure (`tools/build/manifest.py`), with ASan and
UBSan, and run on its `stdin`; then again with its `pre_fix` applied to a copy of the source. A case
passes the gate when today's run meets `expect` and the pre-fix run does not -- a case that cannot
tell the defect from the fix records nothing.

Every exit is a verdict (docs/security/laws.md L1):
    0  every case holds and fails on its pre-fix code
    1  at least one finding, printed as `- <case>: <detail>`
    2  the gate could not run: no C compiler with the sanitizers, or a case file it cannot read
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "runtime" / "c" / "security-regression"
RUNTIME_C = ROOT / "runtime" / "c"
_SANITIZE = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g", "-O1"]
_ENV = {
    "ASAN_OPTIONS": "exitcode=86:detect_leaks=0",
    "UBSAN_OPTIONS": "halt_on_error=1:exitcode=87",
}


class CannotRun(Exception):
    """The gate cannot answer: exit 2, never a pass."""


@dataclass(frozen=True)
class Outcome:
    met: bool
    detail: str


def load_cases(only: str | None = None) -> list[dict]:
    cases = []
    for path in sorted(CORPUS.glob("*/case.json")):
        try:
            case = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CannotRun(f"{path}: {exc}") from exc
        if only is None or case.get("case") == only:
            cases.append(case)
    if not cases:
        raise CannotRun(f"no case {only!r}" if only else "the corpus holds no case")
    return cases


def _closure(unit: str) -> dict:
    spec = importlib.util.spec_from_file_location(
        "bcir_sr_manifest", ROOT / "tools/build/manifest.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kind, name = unit.split("/", 1)
    return module.closure(module.load(), kind, name)


_PROBED: list = []


def compiler() -> str | None:
    """The first compiler here that links an ASan and UBSan program -- a clang without its
    compiler-rt fails at the link, and gcc may carry them -- or None."""
    if _PROBED:
        return _PROBED[0]
    found = None
    names = (os.environ.get("CC"), shutil.which("clang"), shutil.which("gcc"), shutil.which("cc"))
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "probe.c"
        probe.write_text("int main(void) { return 0; }\n", encoding="utf-8", newline="\n")
        for cc in dict.fromkeys(c for c in names if c):
            built = subprocess.run(
                [cc, *_SANITIZE, str(probe), "-o", str(Path(tmp) / "probe")],
                capture_output=True, text=True, timeout=120,
            )  # fmt: skip
            if built.returncode == 0:
                found = cc
                break
    _PROBED.append(found)
    return found


def run_case(case: dict, *, pre_fix: bool = False, cc: str | None = None) -> Outcome:
    """Build the case's unit (with its `pre_fix` applied when asked) and run it; whether the run
    met `expect`, and what it did instead."""
    cc = cc or compiler()
    if cc is None:
        raise CannotRun("no C compiler links an ASan and UBSan program here")
    closure = _closure(case["unit"])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for path in RUNTIME_C.iterdir():
            if path.suffix in (".c", ".h"):
                shutil.copy2(path, work / path.name)
        if pre_fix:
            edit = case["pre_fix"]
            target = work / Path(edit["path"]).name
            text = target.read_text(encoding="utf-8")
            if text.count(edit["old"]) != 1:
                return Outcome(False, f"the pre-fix edit no longer applies to {edit['path']}")
            target.write_text(
                text.replace(edit["old"], edit["new"]), encoding="utf-8", newline="\n"
            )
        binary = work / "case"
        built = subprocess.run(
            [cc, "-std=c11", *_SANITIZE, *closure["options"], "-I", str(work),
             *(str(work / s) for s in closure["sources"]), "-o", str(binary), *closure["link"], "-lm"],
            capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        if built.returncode != 0:
            if any(w in built.stderr for w in ("asan", "ubsan", "sanitize", "libclang_rt")):
                raise CannotRun(f"{cc} carries no sanitizer runtime")
            return Outcome(False, f"does not build: {built.stderr.strip().splitlines()[-1:]}")
        done = subprocess.run(
            [str(binary)], input="\n".join(case["stdin"]) + "\n", capture_output=True,
            text=True, timeout=600, env={**os.environ, **_ENV},
        )  # fmt: skip
    expect = case["expect"]
    out = done.stdout.splitlines()
    if "AddressSanitizer" in done.stderr or "runtime error:" in done.stderr:
        first = next(
            (ln for ln in done.stderr.splitlines() if "ERROR" in ln or "runtime error" in ln), ""
        )
        return Outcome(False, f"sanitizer: {first.strip()[:160]}")
    if done.returncode != expect.get("exit", 0):
        return Outcome(False, f"exit {done.returncode}: {out[-1:] if out else ''}")
    if "stdout" in expect and out != expect["stdout"]:
        return Outcome(False, f"stdout {out[:3]} != {expect['stdout']}")
    missing = [line for line in expect.get("stdout_has", ()) if line not in out]
    if missing:
        return Outcome(False, f"stdout lacks {missing}")
    return Outcome(True, "as expected")


def check(only: str | None = None) -> list[str]:
    """The gate's findings: a case today's code fails, or one its pre-fix code passes."""
    findings = []
    for case in load_cases(only):
        now = run_case(case)
        if not now.met:
            findings.append(f"{case['case']}: today's code fails it ({now.detail})")
            continue
        before = run_case(case, pre_fix=True)
        if before.met:
            findings.append(f"{case['case']}: its pre-fix code passes it too -- it tests nothing")
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case")
    args = parser.parse_args(argv)
    try:
        findings = check(args.case)
    except CannotRun as exc:
        print(f"security-regression: cannot run: {exc}")
        return 2
    for finding in findings:
        print(f"- {finding}")
    print(f"security-regression: {len(load_cases(args.case))} case(s), {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
