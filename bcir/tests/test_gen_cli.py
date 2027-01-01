"""`bcir-gen` (`python -m bcir.gen`): every exit is a verdict (docs/security/laws.md L1).

0 admitted and accepted, 1 refused or rejected (with the law and line, or the status and offset),
2 the command could not run. A traceback is none of these, so each command is driven down each
exit, and the emitted files are held to the in-process emitter byte for byte.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

from bcir.gen import cemit, compiler
from bcir.gen.__main__ import main


def _run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:  # argparse's own usage errors
            code = int(exc.code)
    return code, out.getvalue(), err.getvalue()


def _file(tmp: str, name: str, data: bytes) -> str:
    path = os.path.join(tmp, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


def test_check_reports_what_was_built():
    code, out, _ = _run("check", "builtin:arithmetic")
    assert code == 0
    report = json.loads(out)
    c = compiler.compile_text(compiler.builtin("arithmetic"))
    assert report == json.loads(json.dumps(compiler.report(c)))
    assert report["parser"]["strategy"] == "lalr1" and report["lexer"]["linear"] is True
    code, out, _ = _run("check", "builtin:arithmetic", "--strategy", "lr1")
    assert code == 0 and json.loads(out)["parser"]["strategy"] == "lr1"
    code, _, err = _run("check", "builtin:arithmetic", "--strategy", "ll1")
    assert code == 1 and "GL5" in err and "left-recursive" in err


def test_tokenize_and_parse_print_the_verdict():
    with tempfile.TemporaryDirectory() as tmp:
        good = _file(tmp, "good.txt", b"2+3*4")
        bad = _file(tmp, "bad.txt", b"2+*4")
        foreign = _file(tmp, "foreign.txt", b"2+\x80")
        code, out, _ = _run("tokenize", "builtin:arithmetic", good)
        assert code == 0 and out.splitlines() == [
            "NUMBER 0 1",
            "PLUS 1 1",
            "NUMBER 2 1",
            "MUL 3 1",
            "NUMBER 4 1",
            "status COMPLETE 0",
        ]
        code, out, _ = _run("parse", "builtin:arithmetic", good)
        assert code == 0 and out.splitlines() == [
            "status COMPLETE 0",
            "tree (Add (Integer @0+1) (Mul (Integer @2+1) (Integer @4+1)))",
        ]
        code, out, _ = _run("parse", "builtin:arithmetic", bad)
        assert code == 1 and out.splitlines() == ["status SYNTAX 2"]
        code, out, _ = _run("tokenize", "builtin:arithmetic", foreign)
        assert code == 1 and out.splitlines()[-1] == "status ENCODING 2"
        code, _, err = _run("parse", "builtin:asn1_lexical", good)
        assert code == 2 and "no parser section" in err


def test_refusals_and_unrunnable_commands_have_their_own_exits():
    with tempfile.TemporaryDirectory() as tmp:
        refused = _file(
            tmp,
            "refused.bgr",
            b'grammar R version 1;\nencoding ASCII;\nlexer { ID = [a-z]+; IF = "if"; }\n',
        )
        code, _, err = _run("check", refused)
        assert code == 1 and "GL3" in err and "line 3" in err
        not_ascii = _file(tmp, "latin.bgr", "grammar R version 1; // caf\u00e9\n".encode())
        assert _run("check", not_ascii)[0] == 2
        assert _run("check", os.path.join(tmp, "missing.bgr"))[0] == 2
        assert _run("check", "builtin:nope")[0] == 2
        assert _run("tokenize", "builtin:arithmetic", os.path.join(tmp, "missing.txt"))[0] == 2
        assert _run("frobnicate")[0] == 2
        assert _run("emit-c", "builtin:arithmetic", "--out", tmp, "--prefix", "Bad-Prefix")[0] == 2


def test_emit_c_writes_the_emitters_bytes_and_prints_their_address():
    c = compiler.compile_text(compiler.builtin("json"))
    with tempfile.TemporaryDirectory() as tmp:
        for layout in cemit.LAYOUTS:
            out_dir = os.path.join(tmp, layout)
            code, out, _ = _run(
                "emit-c",
                "builtin:json",
                "--out",
                out_dir,
                "--dispatch",
                layout,
                "--prefix",
                "jx",
                "--driver",
            )
            assert code == 0
            files = cemit.emit(c.grammar, c.lex, c.parse, prefix="jx", layout=layout)
            assert out.strip() == cemit.artifact_digest(files)
            assert sorted(os.listdir(out_dir)) == ["jx.c", "jx.h", "jx_driver.c"]
            for name, body in files.items():
                with open(os.path.join(out_dir, name), encoding="ascii", newline="") as f:
                    assert f.read() == body
        blocked = _file(tmp, "a-file", b"")
        assert _run("emit-c", "builtin:json", "--out", os.path.join(blocked, "sub"))[0] == 2


def test_the_module_entry_point_runs():
    proc = subprocess.run(
        [sys.executable, "-m", "bcir.gen", "check", "builtin:asn1_lexical"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout)["lexer"]["modes"] == ["INITIAL", "BLOCK"]
