"""IF-8: the comparator harness's oracle side (`bcir.compare`) and the BCIR driver it emits.

The comparators themselves are built and run by `tools/compare/compare.py` in CI (`compare-harness`);
what runs here is everything that decides whether a row is the same work and what a ratio says: the
value tape and its fold, the schemas each comparator is generated from, the paired-ratio arithmetic
and the claim rule, the harness's census and floors, and BCIR's own driver compiled and held to the
fold, the tape and the oracle's octets.
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

from bcir.compare import drivers, idl, schema, stats

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_COMPARE = os.path.join(_ROOT, "tools", "compare")
_CC = __import__("bcir.toolchain", fromlist=["host_c_compiler"]).host_c_compiler()


def _harness():
    """`tools/compare/compare.py` as a module, or None outside a source checkout."""
    if not os.path.isfile(os.path.join(_COMPARE, "compare.py")):
        return None
    if _COMPARE not in sys.path:
        sys.path.insert(0, _COMPARE)
    import compare

    return compare


def _value(t, rng: random.Random, depth: int = 0):
    """A random value of `t`: every list 0 to 3 long, every option either way, the integer ranges'
    ends now and then, f32 a binary32 value, strings with non-ASCII characters."""
    if isinstance(t, schema.Scalar):
        if t.name == "bool":
            return rng.random() < 0.5
        if t.name in ("f32", "f64"):
            if t.name == "f32":
                while True:
                    v = struct.unpack("<f", struct.pack("<I", rng.getrandbits(32)))[0]
                    if math.isfinite(v) and not (v == 0 and math.copysign(1, v) < 0):
                        return v
            while True:
                v = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
                if math.isfinite(v) and not (v == 0 and math.copysign(1, v) < 0):
                    return v
        low, high = schema.SCALARS[t.name][1]
        return rng.choice((low, high, 0 if low <= 0 else low, rng.randint(low, high)))
    if isinstance(t, schema.Text):
        return "".join(rng.choice("ab-Zé☃𝄞") for _ in range(rng.randrange(4)))
    if isinstance(t, schema.Octets):
        return bytes(rng.getrandbits(8) for _ in range(rng.randrange(5)))
    if isinstance(t, schema.List):
        return [_value(t.of, rng, depth + 1) for _ in range(rng.randrange(4))]
    if isinstance(t, schema.Opt):
        return _value(t.of, rng, depth + 1) if rng.random() < 0.5 else None
    if isinstance(t, schema.Array):
        return [_value(t.of, rng, depth + 1) for _ in range(t.n)]
    if isinstance(t, schema.Struct):
        return {name: _value(f, rng, depth + 1) for name, f in t.fields}
    if isinstance(t, schema.Enum):
        return rng.randrange(len(t.variants))
    raise TypeError(t)


def test_every_dataset_reads_and_writes_its_own_tapes():
    """The tape codec both ways over random values of every dataset: `read` returns what `write`
    wrote, and the fold of one value is one string."""
    for name, root in schema.DATASETS.items():
        rng = random.Random(name)
        for _ in range(40):
            value = _value(root, rng)
            tape = schema.write(root, value)
            assert schema.read(root, tape) == value, name
            assert schema.fold(root, value) == schema.fold(root, schema.read(root, tape))


def test_a_tape_that_is_no_value_of_its_schema_is_refused():
    """Cut short, run long, a bool or an option flag past 1, an enum past its variants, a string
    that is not UTF-8: each is `TapeError`. So are values `write` cannot spell."""
    root = schema.Struct(
        "T",
        (("b", schema.BOOL), ("o", schema.Opt(schema.U16)), ("e", schema.Enum("E", ("X", "Y"))),
         ("s", schema.STR), ("a", schema.Array(schema.U8, 2)), ("f", schema.F32)),
    )  # fmt: skip
    good = {"b": True, "o": 7, "e": 1, "s": "é", "a": [1, 2], "f": 0.5}
    tape = schema.write(root, good)
    assert schema.read(root, tape) == good
    bad = {
        "cut": tape[:-1],
        "long": tape + b"\x00",
        "bool": b"\x02" + tape[1:],
        "flag": tape[:1] + b"\x02" + tape[2:],
        "enum": tape[:4] + struct.pack("<I", 2) + tape[8:],
        "utf8": tape[:8] + struct.pack("<I", 1) + b"\xff" + tape[14:],
    }
    for what, raw in bad.items():
        try:
            schema.read(root, raw)
        except schema.TapeError:
            continue
        raise AssertionError(f"a tape with {what} was read")
    for field, value in (("o", 70000), ("f", 0.1), ("a", [1]), ("b", 1), ("e", 2)):
        try:
            schema.write(root, {**good, field: value})
        except schema.TapeError:
            continue
        raise AssertionError(f"{field}={value!r} was written")


def test_the_fold_is_the_one_driver_h_computes():
    """The fold of a small value, worked by hand from its definition (FNV-1a's prime over 64-bit
    words: a list's count and an option's flag first, a string's length then its octets eight at a
    time, a float's bits, a signed integer two's complement)."""
    root = schema.Struct(
        "T",
        (
            ("n", schema.I8),
            ("s", schema.STR),
            ("l", schema.List(schema.F32)),
            ("o", schema.Opt(schema.U8)),
        ),
    )
    value = {"n": -1, "s": "abcdefghi", "l": [1.0], "o": None}
    p, mask = 0x100000001B3, (1 << 64) - 1

    def mix(h, v):
        return ((h ^ (v & mask)) * p) & mask

    h = 0xCBF29CE484222325
    h = mix(h, -1)
    h = mix(h, 9)
    h = mix(h, int.from_bytes(b"abcdefgh", "little"))
    h = mix(h, int.from_bytes(b"i", "little"))
    h = mix(h, 1)
    h = mix(h, 0x3F800000)
    h = mix(h, 0)
    assert schema.fold(root, value) == f"{h:016x}"


def test_the_t_quantile_and_the_paired_ratio():
    """Student's t computed, not tabled -- equal to the table where the table has it -- and the
    paired ratio's geometric mean and interval; fewer than three rounds, or a time that is not
    positive and finite, is refused."""
    for df, want in ((1, 12.706), (2, 4.303), (4, 2.776), (9, 2.262), (30, 2.042), (120, 1.980)):
        assert round(stats.t_quantile(0.975, df), 3) == want, df
    r = stats.paired_ratio([2.0, 2.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0])
    assert r.mean == 2.0 and r.low == 2.0 and r.high == 2.0 and r.rounds == 4
    r = stats.paired_ratio([1.1, 1.0, 1.2], [1.0, 1.0, 1.0])
    assert r.low < r.mean < r.high and abs(r.mean - (1.1 * 1.2) ** (1 / 3)) < 1e-12
    logs = [math.log(1.1), 0.0, math.log(1.2)]
    mean = sum(logs) / 3
    sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / 2)
    assert (
        abs(math.log(r.high / r.mean) - 4.302652729911275 * sd / math.sqrt(3)) < 1e-9
    )  # t(0.975, 2)
    for args in (
        ([1.0, 1.0], [1.0, 1.0]),
        ([1.0, 0.0, 1.0], [1.0, 1.0, 1.0]),
        ([1.0, math.inf, 1.0], [1.0] * 3),
    ):
        try:
            stats.paired_ratio(*args)
        except ValueError:
            continue
        raise AssertionError(f"a paired ratio of {args}")


def test_a_rows_verdict_needs_its_control_inside_the_band():
    """A row resolves only with the A/A control's whole interval inside 1 +/- 5%, and then only when
    the comparator's interval excludes 1, which way saying who is faster."""
    tight = stats.Ratio(1.0, 0.99, 1.01, 5)
    loose = stats.Ratio(1.0, 0.94, 1.06, 5)
    biased = stats.Ratio(1.07, 1.06, 1.08, 5)
    slower = stats.Ratio(1.5, 1.4, 1.6, 5)
    assert stats.verdict(slower, tight) == "bcir-faster"
    assert stats.verdict(stats.Ratio(0.5, 0.4, 0.6, 5), tight) == "comparator-faster"
    assert stats.verdict(stats.Ratio(1.0, 0.9, 1.1, 5), tight) == "unresolved"
    assert stats.verdict(slower, loose) == stats.verdict(slower, biased) == "invalid-aa"
    assert (
        stats.size_verdict(10, 12) == "bcir-smaller"
        and stats.size_verdict(12, 10) == "comparator-smaller"
    )


def test_a_claim_needs_every_condition_of_section_4_3():
    """The same work, a whole process, both host classes resolved one way with the control inside
    its band: only then a scoped sentence; each missing condition names itself."""

    def row(host, verdict="bcir-faster", same=True, whole=True, metric="decode"):
        return stats.Row("log", "protobuf", metric, host, verdict, same, whole)

    both = [row("x86-64"), row("aarch64")]
    sentence, why = stats.claim(both, "log", "protobuf", "decode")
    assert sentence == "On the log workload, BCIR's ASN.1 is faster than protobuf by decode.", why
    cases = {
        "aarch64": [row("x86-64")],
        "other values": [row("x86-64"), row("aarch64", same=False)],
        "whole process": [row("x86-64", whole=False), row("aarch64")],
        "A/A": [row("x86-64"), row("aarch64", verdict="invalid-aa")],
        "disagree": [row("x86-64"), row("aarch64", verdict="unresolved")],
        "comparator-faster": [
            row("x86-64", "comparator-faster"),
            row("aarch64", "comparator-faster"),
        ],
    }
    for what, rows in cases.items():
        sentence, why = stats.claim(rows, "log", "protobuf", "decode")
        assert sentence is None and why, what
    sizes = [row("x86-64", "bcir-smaller", metric="size", whole=False)]
    assert stats.claim(sizes, "log", "protobuf", "size")[0].endswith(
        "smaller than protobuf by size."
    )


def test_every_comparators_schema_and_driver_is_emitted_for_every_dataset():
    """Each comparator's schema language and driver, written from the one schema for every dataset:
    the ASN.1 compiles through the front end and cgen on all four rules, and every other schema
    names every struct the dataset reaches."""
    from bcir.asn1.cgen import APER, COER, UPER, generate
    from bcir.asn1.cgen_der import DER
    from bcir.frontends.asn1 import compile_module

    for name, root in schema.DATASETS.items():
        types = compile_module(idl.asn1("RSB", root), f"{name}.asn1").module.types
        generate(types, [root.name], prefix="b_", rules=[COER, UPER, APER, DER])
        structs = [t.name for t in schema.structs(root)]
        for text in (
            idl.proto("rsb", root),
            idl.fbs("rsb", root),
            idl.capnp(7, "rsb", root),
            idl.xdr(root),
        ):
            assert all(s in text for s in structs), name
        for emit in (drivers.bcir_source, drivers.protobuf_source, drivers.flatbuffers_source,
                     drivers.capnp_source, drivers.msgpack_source, drivers.tinycbor_source,
                     drivers.xdr_source):  # fmt: skip
            text, _files = emit(name)
            assert "dr_main" in text and "fold_" in text, (emit.__name__, name)
        for reader in ("yyjson", "simdjson"):
            assert "jr_f_" in drivers.json_source(name, reader)[0]
        assert "asn_decode" in drivers.asn1c_source(name)[0]


def test_asn1cs_pointer_members_are_read_from_its_headers():
    """asn1c holds an OPTIONAL member, and a mandatory one it chose to reference, by pointer; the
    driver allocates exactly those, read from the headers asn1c wrote (`asn1c_pointers`)."""
    header = (
        "typedef struct Vehicle {\n\tVehicleE0Array_t\t e0;\n\tstruct Entity\t*e1;\n"
        "\tasn_struct_ctx_t _asn_ctx;\n} Vehicle_t;\n"
        "typedef struct Contact {\n\tlong\t damage;\n\tEntityType_t\t*entityType;\t/* OPTIONAL */\n"
        "} Contact_t;\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "x.h"), "w", newline="\n") as fh:
            fh.write(header)
        assert drivers.asn1c_pointers(tmp) == {("Vehicle", "e1"), ("Contact", "entityType")}
    text, _files = drivers.asn1c_source("minecraft_savedata", frozenset({("Vehicle", "e1")}))
    assert "x->e1 = dr_alloc(1, sizeof *x->e1);" in text


def _asn1_value(t, v):
    """A tape value as the oracle's value of the ASN.1 type `idl.asn1` writes for it."""
    if isinstance(t, schema.Struct):
        out = {}
        for name, f in t.fields:
            if isinstance(f, schema.Opt):
                if v[name] is not None:
                    out[idl.asn1_name(name)] = _asn1_value(f.of, v[name])
            else:
                out[idl.asn1_name(name)] = _asn1_value(f, v[name])
        return out
    if isinstance(t, (schema.List, schema.Array)):
        return [_asn1_value(t.of, x) for x in v]
    if isinstance(t, schema.Scalar) and t.name in ("f32", "f64"):
        return float(v)
    if isinstance(t, schema.Octets):
        return bytes(v)
    return v


def test_the_bcir_driver_reproduces_the_fold_the_tape_and_the_oracles_octets():
    """BCIR's driver, compiled on random values of three datasets under COER and UPER: the encoding
    it writes is the oracle's octet for octet, and decoding it reaches the value's fold and writes
    back its tape -- the two checks every comparator's row must pass in CI."""
    if _CC is None or not os.path.isfile(os.path.join(_COMPARE, "driver.h")):
        return
    from bcir.asn1 import per
    from bcir.asn1.oer import encode_oer
    from bcir.frontends.asn1 import compile_module

    runtime = os.path.join(_ROOT, "runtime", "c")
    for name in ("log", "minecraft_savedata", "mk48"):
        root = schema.DATASETS[name]
        kind = compile_module(idl.asn1("RSB", root), f"{name}.asn1").module.types[root.name]
        text, files = drivers.bcir_source(name)
        links = files.pop("links")
        with tempfile.TemporaryDirectory() as tmp:
            for fname, body in {"driver.c": text, **files}.items():
                with open(os.path.join(tmp, fname), "w", newline="\n") as fh:
                    fh.write(body)
            value = _value(root, random.Random(f"bcir-{name}"))
            tape = os.path.join(tmp, "v.tape")
            with open(tape, "wb") as fh:
                fh.write(schema.write(root, value))
            want = schema.fold(root, value)
            oracle = {
                0: encode_oer(kind, _asn1_value(root, value)),
                1: per.encode_per(kind, _asn1_value(root, value)),
            }
            for rule in (0, 1):
                exe = os.path.join(tmp, f"d{rule}")
                cmd = [_CC, "-O1", "-std=c11", f"-DBCIR_RULE={rule}", "-D_POSIX_C_SOURCE=200809L", "-I", _COMPARE,
                       "-I", tmp, "-I", runtime, os.path.join(tmp, "driver.c"), os.path.join(tmp, "b_codec.c"),
                       *[os.path.join(runtime, u) for u in links], "-o", exe]  # fmt: skip
                built = subprocess.run(cmd, capture_output=True, text=True)
                assert built.returncode == 0, built.stderr[-2000:]
                enc = os.path.join(tmp, f"e{rule}")

                def call(*args, exe=exe):
                    done = subprocess.run([exe, *args], capture_output=True, text=True, timeout=120)
                    assert done.returncode == 0, done.stdout + done.stderr
                    return json.loads(done.stdout.splitlines()[-1])

                assert call("encode", tape, enc, "3", "2")["size"] == len(oracle[rule])
                assert open(enc, "rb").read() == oracle[rule], (name, rule)
                assert call("verify", enc, os.path.join(tmp, "back"))["fold"] == want
                assert open(os.path.join(tmp, "back"), "rb").read() == open(tape, "rb").read()
                assert call("decode", enc, "3", "2")["fold"] == want
                assert call("process", enc, "2")["fold"] == want


def test_the_harness_holds_the_census_and_its_floors():
    """`compare.verdict` over made-up reports: a refusal outside the census, a census entry no codec
    refuses any more, a row that decoded other values, and a run short of its floors each fail or
    are vacuous; an absent comparator is a skip, and with `--require-comparators` a failure."""
    compare = _harness()
    if compare is None:
        return

    def good():
        rows = [{"dataset": d, "codec": c, "same_work": True, "timing": {"decode_process": {}}}
                for d in compare.TAPES for c in compare.CODECS if (d, c) not in compare.CENSUS]  # fmt: skip
        for row in rows:
            twin = "bcir-" + row["codec"][6:]
            if row["codec"].startswith("asn1c-") and (row["dataset"], twin) not in compare.CENSUS:
                row["octets_equal"] = True
        refused = [
            {"dataset": d, "codec": c, "reason": "encode status 5"} for d, c in compare.CENSUS
        ]
        return {"rows": rows, "refused": refused, "unavailable": []}

    assert compare.verdict(good(), True) == ("PASS", [])
    report = good()
    report["refused"].append({"dataset": "log", "codec": "protobuf", "reason": "x"})
    assert compare.verdict(report, True)[0] == "FAIL"
    report = good()
    report["refused"] = [
        r for r in report["refused"] if (r["dataset"], r["codec"]) != ("mesh", "bcir-aper")
    ]
    report["rows"].append({"dataset": "mesh", "codec": "bcir-aper", "same_work": True})
    assert compare.verdict(report, True)[0] == "FAIL"
    report = good()
    report["rows"][0]["same_work"] = False
    assert compare.verdict(report, True)[0] == "FAIL"
    report = good()
    report["rows"] = report["rows"][:10]
    assert compare.verdict(report, True)[0] == "INVALID-VACUOUS"
    report = good()
    next(r for r in report["rows"] if "octets_equal" in r)["octets_equal"] = False
    assert compare.verdict(report, True)[0] == "FAIL"  # asn1c's canonical octets are BCIR's
    assert any(
        line.startswith("row ") and "octets_equal=True" in line for line in compare.table(good())
    )
    report = good()
    report["unavailable"] = [{"dataset": "log", "codec": "capnp", "missing": ["capnproto"]}]
    assert compare.verdict(report, False)[0] == "UNAVAILABLE-SKIPPED"
    assert compare.verdict(report, True)[0] == "FAIL"


def test_the_harness_measures_only_the_tapes_it_pins():
    """A tape off its pinned size or digest is refused before anything is measured."""
    compare = _harness()
    if compare is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "log.tape"), "wb") as fh:
            fh.write(b"\x00\x00\x00\x00")
        problems = compare.check_tapes(tmp)
    assert len(problems) == len(compare.TAPES), problems
    assert any("log" in p and "pinned" in p for p in problems)


def test_ci_runs_the_comparator_harness():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci):
        return
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    job = text[text.index("  compare-harness:") :]
    end = job.find("\n  ", job.find("\n    steps:") + 1)
    job = job[: job.find("\n  mlir-rail-validate:")] if "\n  mlir-rail-validate:" in job else job
    assert "ubuntu-24.04-arm" in job and "ubuntu-24.04" in job
    steps = [step for step in job.split("\n      - name:") if "tools/compare/compare.py" in step]
    assert len(steps) == 2 and any("--run" in step for step in steps), steps
    for step in steps:  # every step that runs the harness requires its comparators (L2)
        assert "--require-comparators" in step, step
    assert "actions/upload-artifact" in job


def _claims():
    """`tools/compare/claims.py` as a module, or None outside a source checkout."""
    if not os.path.isfile(os.path.join(_COMPARE, "claims.py")):
        return None
    if _COMPARE not in sys.path:
        sys.path.insert(0, _COMPARE)
    import claims

    return claims


def _log(rows: list[tuple]) -> str:
    """A harness log's row lines: (dataset, codec, size, ref, decode verdict, aa) each."""
    out = ["2026-12-20T00:00:00Z compare: PASS datasets=1 codecs=4"]
    for ds, codec, size, ref, verdict, aa in rows:
        line = f"2026-12-20T00:00:00Z row {ds} {codec} size={size} same=True ref={ref}"
        if verdict:
            line += f" decode_process=1.2[1.1,1.3] aa=[{aa}] {verdict}"
            line += " encode=1.2[1.1,1.3] aa=[0.99,1.01] bcir-faster"
        out.append(line)
    out.append("2026-12-20T00:00:00Z refused d proto-x encode status 5")
    return "\n".join(out) + "\n"


def test_a_claim_is_scoped_and_made_only_where_both_host_classes_resolve():
    """IF-9's record (`claims.record`): a claim names the dataset, BCIR's generated codec of the rule
    the comparator was paired with, the comparator and the metric as it was measured; a decode is
    claimed only where both host classes resolve it the same way with their controls in band, an
    encode never (it is timed inside the driver), a size wherever it is smaller, BCIR's own rules
    are never comparators, and every loss is in the verdict table beside the wins."""
    claims = _claims()
    if claims is None:
        return
    x64 = _log(
        [
            ("d", "bcir-aper", 100, "bcir-aper", "", ""),
            ("d", "bcir-uper", 101, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "cbor", 150, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "capnp", 180, "bcir-aper", "comparator-faster", "0.99,1.01"),
            ("d", "msgpack", 120, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "asn1c-aper", 100, "bcir-aper", "bcir-faster", "0.99,1.01"),
        ]
    )
    arm = _log(
        [
            ("d", "bcir-aper", 100, "bcir-aper", "", ""),
            ("d", "bcir-uper", 101, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "cbor", 150, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "capnp", 180, "bcir-aper", "comparator-faster", "0.99,1.01"),
            ("d", "msgpack", 120, "bcir-aper", "invalid-aa", "0.80,1.30"),
            ("d", "asn1c-aper", 100, "bcir-aper", "unresolved", "0.99,1.01"),
        ]
    )
    hosts = {"x86-64": claims.parse(x64), "aarch64": claims.parse(arm)}
    text = claims.record(hosts, {"x86-64": "x.log", "aarch64": "a.log"})
    made = [
        ln[2:]
        for ln in text.split("## Claims")[1].split("## Verdicts")[0].splitlines()
        if ln.startswith("- ")
    ]
    assert made == [
        "On the d workload, BCIR's generated canonical aligned PER codec is smaller than capnp by "
        "encoded size, on x86-64 and on aarch64.",
        "On the d workload, BCIR's generated canonical aligned PER codec is faster than cbor by decode "
        "and full consumption, timed as a whole process, on x86-64 and on aarch64.",
        "On the d workload, BCIR's generated canonical aligned PER codec is smaller than cbor by "
        "encoded size, on x86-64 and on aarch64.",
        "On the d workload, BCIR's generated canonical aligned PER codec is smaller than msgpack by "
        "encoded size, on x86-64 and on aarch64.",
    ], made
    table = text.split("## Verdicts by host class")[1].split("## Rows")[0]
    assert (
        "| d | capnp | decode | comparator-faster | comparator-faster | the row is comparator-faster |"
        in table
    )
    assert (
        "| d | msgpack | decode | bcir-faster | invalid-aa | the A/A control left its band on some host |"
        in table
    )
    assert "| d | asn1c-aper | decode | bcir-faster | unresolved | the hosts disagree" in table
    assert "| d | asn1c-aper | size | equal | equal | the row is equal |" in table
    assert "| bcir-uper |" not in table  # a BCIR rule is a row of the record, never a comparator
    assert "| d | bcir-uper | 101 |" in text  # ... where it is a row
    assert "the workload was not timed as a whole process" in table  # every encode row
    assert "Refused: d / proto-x" in text


def test_a_record_with_nothing_measured_is_vacuous_and_a_claim_names_a_known_rule():
    claims = _claims()
    if claims is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        empty, full = os.path.join(tmp, "x.log"), os.path.join(tmp, "a.log")
        with open(empty, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("compare: PASS\n")
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_log([("d", "cbor", 150, "bcir-aper", "bcir-faster", "0.99,1.01")]))
        assert claims.main(["--logs", empty, full]) == 1
    try:
        claims.scoped("BCIR's ASN.1 is faster than x by decode.", "d", "x", "decode", "bcir-xyz")
        raise AssertionError("a claim named a rule the record does not know")
    except SystemExit as exc:
        assert "names no rule or metric" in str(exc)


def test_the_committed_record_claims_exactly_its_claiming_rows():
    """The IF-9 record in docs/research is `claims.py`'s output, never edited by hand: its Claims
    section holds one sentence per verdict row marked `claims`, each a sentence `claims.scoped`
    writes, and every row the table marks `claims` resolved the same way on both host classes."""
    path = os.path.join(_ROOT, "docs", "research", "BCIR_IF9_GENERAL_SERIALIZATION_2026-12-20.md")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    made = [
        ln
        for ln in text.split("## Claims")[1].split("## Verdicts")[0].splitlines()
        if ln.startswith("- ")
    ]
    rows = [ln.split(" | ") for ln in text.split("## Verdicts by host class")[1].split("## Rows")[0].splitlines()
            if ln.endswith("| claims |")]  # fmt: skip
    assert made and len(made) == len(rows), (len(made), len(rows))
    for row in rows:
        assert row[3] == row[4] and row[3] in ("bcir-faster", "bcir-smaller"), row
        assert row[2] in ("decode", "size"), row  # never an encode
    assert all(
        ln.endswith(", on x86-64 and on aarch64.") and "BCIR's generated" in ln for ln in made
    )
