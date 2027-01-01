"""The placement record as it is committed, and the generated C on its tapes.

`docs/research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md` and `docs/measurements/asn1_placement.json` are written
by `tools/asn1/placement.py`; here they are held to what the code computes. Where a compiler is at hand the
generated C of each rule reads every encoding of a tape and writes the oracle's octets again, under ASan and UBSan.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os

from bcir.asn1 import placement, views
from bcir.asn1.tags import Asn1Error

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _tool(name: str = "placement.py"):
    spec = importlib.util.spec_from_file_location(
        "_asn1_tool_" + name[:-3], os.path.join(_ROOT, "tools", "asn1", name)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_record_and_store_are_current():
    with open(os.path.join(_ROOT, placement.STORE), encoding="utf-8") as fh:
        stored = json.load(fh)
    exact = placement.report()
    assert stored["exact"] == json.loads(json.dumps(exact)), (
        "run: python3 tools/asn1/placement.py --write"
    )
    with open(os.path.join(_ROOT, placement.RECORD), encoding="utf-8") as fh:
        assert fh.read() == placement.render(exact, stored["indicative"])
    # what was measured is kept with the host that it is of, and a row for each boundary
    measured = stored["indicative"]
    if measured is not None:
        assert set(measured["rows"]) == {b.name for b in placement.BOUNDARIES}
        assert measured["host"]["compiler"] and measured["host"]["rounds"] >= 7
        assert set(measured["in_place"]) == {b["name"] for b in exact["boundaries"] if "view" in b}


def test_the_tool_holds_the_record_and_says_when_it_is_stale():
    tool, said = _tool(), io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert tool.main(["--check"]) == 0
        assert tool.main([]) == 2 and tool.main(["--measure", "--check"]) == 2
    kept = placement.STORE
    try:
        placement.STORE = "docs/measurements/no-such-placement.json"
        with contextlib.redirect_stderr(said):
            assert tool.main(["--check"]) == 1
    finally:
        placement.STORE = kept
    # a store that is not there is stale under its own name, not only through the record that names it
    assert (
        "docs/measurements/no-such-placement.json is not what the code computes" in said.getvalue()
    )


def test_the_command_line_writes_a_view_or_says_why_there_is_none():
    import tempfile

    cli, types = _tool("cli.py"), placement.types()

    def asked(*argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        module = os.path.join(tmp, "placement.asn1")
        with open(module, "w", encoding="utf-8") as fh:
            fh.write(placement.MODULE)
        code, out, _err = asked("view", "-m", module, "-t", "RingRecord")
        assert (code, out) == (0, views.view(types, "RingRecord", prefix="v_").header)
        code, out, _err = asked(
            "view", "-m", module, "-t", "Shard12", "--rule", "coer", "--prefix", "s_"
        )
        assert (code, out) == (
            0,
            views.array_view(types, "Shard12", prefix="s_", rule="coer").header,
        )
        code, out, _err = asked("view", "-m", module, "-t", "Shard12")
        assert code == 0 and "#define V_SHARD12_UPER_OCTETS 6144u" in out
        # a type without fixed places has no view, and the answer says which component it is
        code, out, err = asked("view", "-m", module, "-t", "Control")
        assert (code, out) == (1, "") and "Control.name is OPTIONAL or has a DEFAULT" in err
        assert asked("view", "-m", module, "-t", "RingRecord", "--rule", "uper")[0] == 1
        assert asked("view", "-m", module, "-t", "Nowhere")[0] == 2
        assert asked("view", "-m", module, "-t", "RingRecord", "--rule", "aper")[0] == 2


def _sanitized(root: str, count: int, rule: str):
    """The generated C over a tape under ASan and UBSan, by the first compiler that has them; None where none has."""
    import shutil

    from bcir.toolchain import host_c_compiler

    flags = ("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")
    for cc in dict.fromkeys(c for c in (host_c_compiler(), shutil.which("gcc")) if c):
        try:
            return placement.run_native(root, count, rule, cc=cc, flags=flags)
        except Asn1Error as exc:
            if "does not compile" not in str(exc):
                raise
            runtime = ("asan", "ubsan", "sanitize", "libclang_rt")
            assert any(word in str(exc) for word in runtime), str(exc)
    return None


def test_the_generated_c_reads_and_writes_each_tape_as_the_oracle_does():
    ran = 0
    for name, rule in (
        ("ring-record", "COER"),
        ("ipc-control", "COER"),
        ("device-message", "CANONICAL-PER-UNALIGNED"),
        ("signed-artifact", "DER"),
        ("token-store", "CANONICAL-PER-UNALIGNED"),
        ("example-record", "CANONICAL-PER-ALIGNED"),
        ("telemetry-sample", "COER"),
        ("device-layout", "COER"),
    ):
        one = placement.boundary(name)
        answer = _sanitized(one.root, one.count, rule)
        if answer is None:
            return  # no compiler here, or none with a sanitizer runtime
        assert answer["values"] == one.count
        assert answer["octets"] == sum(map(len, placement.encodings(one.root, one.count, rule)))
        ran += 1
    assert ran == 8
    # there is no generated C for the text rule, and the driver says so
    try:
        placement.run_native("Sample", 4, "JER-BCIR-CANONICAL", cc="cc")
    except Asn1Error as exc:
        assert "there is no generated C for Sample under JER-BCIR-CANONICAL" in str(exc)
    else:
        raise AssertionError("C was run for a rule that has none")
