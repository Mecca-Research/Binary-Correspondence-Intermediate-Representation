"""IF-19's constant-time gate over BCIR's own secret-dependent C paths.

    python3 tools/crypto/constant_time.py [--require-valgrind] [--scale F] [--json-out FILE]

Builds `runtime/c/test_ct_secret.c` (the manifest's harness `test_ct_secret`) with the units it
tests and checks every path it names (`test_ct_secret list`) two ways:

* **secret taint** (the ctgrind method): the harness marks each secret undefined to memcheck;
  under `valgrind --error-exitcode` any branch on a secret, or any address computed from one,
  is an error. The run must also report that the client requests were compiled in
  (``valgrind_requests=1``): a harness built without `<valgrind/memcheck.h>` taints nothing, and
  that is INVALID-VACUOUS, not a pass. Where valgrind is absent the taint run is
  UNAVAILABLE-SKIPPED, a failure under `--require-valgrind` (the CI job that installs it, L2).
* **dudect** (Reparaz, Balasch, Verbauwhede, DATE 2017): Welch's t between a fixed and a random
  input class over `COUNTS[path] * scale` timed calls, over all measurements and five cropped
  percentiles. A path passes below `THRESHOLD`, dudect's own boundary for "probably not
  constant time". A path at or past it is measured once more (a shared runner's noise earns one
  confirming re-run, never two) and fails if the second run is past it too.

The Python oracle's Ed25519 is out of this gate's scope: Python integers are not constant-time,
and the oracle is the reference, never the production path.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNTIME_C = os.path.join(_ROOT, "runtime", "c")
UNITS = ("test_ct_secret.c", "bcir_sha256.c", "bcir_ed25519.c")
THRESHOLD = 10.0
COUNTS = {"ed25519-public": 3000, "ed25519-sign": 3000}
DEFAULT_COUNT = 40000
MIN_COUNT = 1000


def build(out_dir: str, cc: str | None = None) -> tuple[str | None, str]:
    cc = (
        cc
        or os.environ.get("CC")
        or shutil.which("cc")
        or shutil.which("clang")
        or shutil.which("gcc")
    )
    if cc is None:
        return None, "no C compiler"
    exe = os.path.join(out_dir, "test_ct_secret")
    cmd = [
        cc,
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        RUNTIME_C,
        *(os.path.join(RUNTIME_C, u) for u in UNITS),
        "-lm",
        "-o",
        exe,
    ]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"the harness did not build: {exc}"
    if done.returncode != 0:
        return None, f"the harness did not build: {done.stderr.strip()[:600]}"
    return exe, cc


def _run(cmd: list[str], timeout: int) -> tuple[int, str, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, "", f"timed out after {timeout}s"
    except OSError as exc:
        return -1, "", str(exc)
    return (
        done.returncode,
        done.stdout.decode("utf-8", "replace"),
        done.stderr.decode("utf-8", "replace"),
    )


def taint(exe: str, require_valgrind: bool) -> tuple[str, str]:
    code, out, err = _run([exe, "taint"], 120)
    if code != 0 or not out.startswith("taint=ok"):
        return "FAIL", f"the native taint run failed: {out.strip()} {err.strip()}"
    valgrind = shutil.which("valgrind")
    if valgrind is None:
        return ("FAIL" if require_valgrind else "UNAVAILABLE-SKIPPED"), "valgrind is not installed"
    code, out, err = _run(
        [valgrind, "-q", "--error-exitcode=99", "--track-origins=yes", exe, "taint"], 1800
    )
    if "valgrind_requests=1" not in out:
        return (
            "INVALID-VACUOUS",
            "the harness was built without <valgrind/memcheck.h>: nothing was tainted",
        )
    if code != 0 or not out.startswith("taint=ok"):
        tail = "\n".join(err.strip().splitlines()[:24])
        return "FAIL", f"memcheck found a secret-dependent branch or address (exit {code}):\n{tail}"
    return "PASS", out.strip()


def dudect(exe: str, path: str, count: int) -> tuple[float | None, str]:
    code, out, err = _run([exe, "dudect", path, str(count)], 1800)
    if code != 0 or not out.startswith("max_t="):
        return None, f"the dudect run failed: {out.strip()} {err.strip()}"
    try:
        return float(out.split()[0].split("=", 1)[1]), out.strip()
    except (IndexError, ValueError):
        return None, f"unreadable dudect output: {out.strip()}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--require-valgrind", action="store_true")
    ap.add_argument(
        "--scale", type=float, default=1.0, help="multiply every path's measurement count"
    )
    ap.add_argument("--json-out", metavar="FILE")
    ap.add_argument("--cc")
    a = ap.parse_args(argv)
    report: dict = {"threshold": THRESHOLD, "paths": {}}
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="bcir-ct-") as tmp:
        exe, cc = build(tmp, a.cc)
        if exe is None:
            print(f"FAIL: {cc}")
            return 1
        report["compiler"] = cc
        code, out, _ = _run([exe, "list"], 30)
        paths = out.split()
        if code != 0 or not paths:
            print("FAIL: the harness names no path (INVALID-VACUOUS)")
            return 1
        verdict, detail = taint(exe, a.require_valgrind)
        report["taint"] = {"verdict": verdict, "detail": detail}
        print(
            f"taint over {len(paths)} paths: {verdict}: {detail.splitlines()[0] if detail else ''}"
        )
        if verdict in ("FAIL", "INVALID-VACUOUS"):
            failures.append(f"taint: {detail}")
        for path in paths:
            count = max(MIN_COUNT, int(COUNTS.get(path, DEFAULT_COUNT) * a.scale))
            t, detail = dudect(exe, path, count)
            runs = [t]
            if t is not None and t >= THRESHOLD:
                t2, detail = dudect(exe, path, count)
                runs.append(t2)
                t = t2 if t2 is None else max(t, t2) if t2 >= THRESHOLD else t2
            ok = t is not None and t < THRESHOLD
            report["paths"][path] = {
                "count": count,
                "max_t": runs,
                "verdict": "PASS" if ok else "FAIL",
            }
            print(
                f"dudect {path}: max |t| {', '.join('-' if r is None else f'{r:.2f}' for r in runs)} over {count} calls: "
                f"{'PASS' if ok else 'FAIL'}"
            )
            if not ok:
                failures.append(f"dudect {path}: {detail}")
    report["verdict"] = "FAIL" if failures else "PASS"
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
    for line in failures:
        print(f"FAIL: {line}")
    print(report["verdict"])
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
