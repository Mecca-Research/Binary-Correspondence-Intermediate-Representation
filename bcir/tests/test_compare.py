"""IF-8: the comparator harness's oracle side (`bcir.compare`) and the BCIR driver it emits.

The comparators themselves are built and run by `tools/compare/compare.py` in CI (`compare-harness`);
what runs here is everything that decides whether a row is the same work and what a ratio says: the
value tape and its fold, the schemas each comparator is generated from, the paired-ratio arithmetic
and the claim rule, the harness's census and floors, and BCIR's own driver compiled and held to the
fold, the tape and the oracle's octets.
"""

from __future__ import annotations

import base64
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


def _value(t, rng: random.Random, letters: str = "ab-Zé☃𝄞"):
    """A random value of `t`: every list 0 to 3 long, every option either way, the integer ranges'
    ends now and then, f32 a binary32 value, strings of `letters`, non-ASCII ones among them."""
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
        return "".join(rng.choice(letters) for _ in range(rng.randrange(4)))
    if isinstance(t, schema.Octets):
        return bytes(rng.getrandbits(8) for _ in range(rng.randrange(5)))
    if isinstance(t, schema.List):
        return [_value(t.of, rng, letters) for _ in range(rng.randrange(4))]
    if isinstance(t, schema.Opt):
        return _value(t.of, rng, letters) if rng.random() < 0.5 else None
    if isinstance(t, schema.Array):
        return [_value(t.of, rng, letters) for _ in range(t.n)]
    if isinstance(t, schema.Struct):
        return {name: _value(f, rng, letters) for name, f in t.fields}
    if isinstance(t, schema.Enum):
        return rng.randrange(len(t.variants))
    raise TypeError(t)


def _bcir_drivers(tmp: str, name: str, rules: tuple, bounds: dict | None = None) -> list[str]:
    """BCIR's driver for dataset `name` on each of `rules` (`drivers.BCIR_RULES`), built in `tmp`: one
    codec, compiled once, whose rule the driver picks; with `bounds`, over the bounded twin."""
    runtime = os.path.join(_ROOT, "runtime", "c")
    text, files = drivers.bcir_source(name, bounds=bounds)
    links = files.pop("links")
    for fname, body in {"driver.c": text, **files}.items():
        with open(os.path.join(tmp, fname), "w", newline="\n") as fh:
            fh.write(body)
    flags = [
        _CC,
        "-O1",
        "-std=c11",
        "-D_POSIX_C_SOURCE=200809L",
        "-I",
        _COMPARE,
        "-I",
        tmp,
        "-I",
        runtime,
    ]

    def build(*args) -> None:
        built = subprocess.run([*flags, *args], capture_output=True, text=True)
        assert built.returncode == 0, built.stderr[-2000:]

    codec = os.path.join(tmp, "b_codec.o")
    build("-c", os.path.join(tmp, "b_codec.c"), "-o", codec)
    out = []
    for rule in rules:
        out.append(os.path.join(tmp, rule))
        build(f"-DBCIR_RULE={drivers.BCIR_RULES.index(rule)}", os.path.join(tmp, "driver.c"), codec,
              *[os.path.join(runtime, u) for u in links], "-o", out[-1])  # fmt: skip
    return out


def _call(exe: str, *args, refused: bool = False) -> dict:
    """What a driver answers one command with, its last line; `refused`, a run it must fail."""
    done = subprocess.run([exe, *args], capture_output=True, text=True, timeout=120)
    assert (done.returncode != 0) == refused, done.stdout + done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def _every_root() -> dict:
    """Every dataset's root schema: the benchmark's four and the JSON corpora's under their
    contracts (`bcir.compare.jsondocs`), each reached through `schema.root` as the harness does."""
    from bcir.compare import jsondocs

    names = [*schema.DATASETS, *jsondocs.DATASETS]
    return {name: schema.root(name) for name in names}


def test_every_dataset_reads_and_writes_its_own_tapes():
    """The tape codec both ways over random values of every dataset: `read` returns what `write`
    wrote, and the fold of one value is one string."""
    for name, root in _every_root().items():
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
    sizes = [row(h, "bcir-smaller", metric="size", whole=False) for h in stats.HOST_CLASSES]
    assert stats.claim(sizes, "log", "protobuf", "size")[0].endswith(
        "smaller than protobuf by size."
    )
    # a size too: the sentence names both host classes, and a comparator built for one of them
    # (asn1scc) has shown nothing on the other
    assert stats.claim(sizes[:1], "log", "protobuf", "size") == (None, "no row on aarch64")


def test_every_comparators_schema_and_driver_is_emitted_for_every_dataset():
    """Each comparator's schema language and driver, written from the one schema for every dataset:
    the ASN.1 compiles through the front end and cgen on all four rules, and every other schema
    names every struct the dataset reaches."""
    from bcir.asn1.cgen import APER, COER, UPER, generate
    from bcir.asn1.cgen_der import DER
    from bcir.frontends.asn1 import compile_module

    for name, root in _every_root().items():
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
        assert "_Encode(&V, &bs, &err, TRUE)" in drivers.asn1scc_source(name)[0]


def test_the_bounded_twin_holds_every_list_and_text_to_what_the_dataset_holds():
    """asn1scc allocates every value statically, so it and BCIR compile one bounded module of a
    dataset (`idl.asn1_bounds`): each list and text no longer than the dataset's longest, text as
    IA5String. BCIR's driver over it writes the oracle's octets and reaches the dataset's fold and
    tape, and a value past a bound does not encode; text IA5String cannot hold has no twin."""
    from bcir.asn1 import per
    from bcir.frontends.asn1 import compile_module

    for name in ("log", "minecraft_savedata", "mesh"):
        root = schema.root(name)
        value = next(
            v
            for seed in range(100)
            for v in [_value(root, random.Random(f"twin-{name}-{seed}"), "ab-Z")]
            if all(v[f] for f, t in root.fields if isinstance(t, schema.List))
        )
        bounds = idl.asn1_bounds(root, value)
        module = idl.asn1("RSB", root, bounds=bounds)
        assert "UTF8String" not in module and "SEQUENCE OF" not in module, module
        assert all(f"(SIZE (0..{n}))" in module for n in bounds.values()), module
        for fname, ft in root.fields:  # the root's own lists: exactly as long as the value's
            if isinstance(ft, schema.List):
                stem = root.name + idl.asn1_name(fname)[:1].upper() + idl.asn1_name(fname)[1:]
                assert bounds[f"{stem}List"] == len(value[fname]), (name, bounds)
        plain = idl.asn1("RSB", root, bounds=bounds, plain_real=True)
        assert "F32 ::= REAL\n" in plain and "WITH COMPONENTS" not in plain
        kind = compile_module(module, f"{name}.asn1").module.types[root.name]
        want = per.encode_per(kind, idl.asn1_value(root, value))
        assert want == per.encode_per(
            compile_module(plain, "p.asn1").module.types[root.name], idl.asn1_value(root, value)
        ), name  # no PER encoding sees the constraint asn1scc's parser does not read
        if _CC is None or not os.path.isfile(os.path.join(_COMPARE, "driver.h")):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            (exe,) = _bcir_drivers(tmp, name, ("uper",), bounds)
            tape, enc, back = (os.path.join(tmp, n) for n in ("v.tape", "enc", "back"))
            with open(tape, "wb") as fh:
                fh.write(schema.write(root, value))
            assert _call(exe, "encode", tape, enc, "1", "1")["codec"] == "bcir-uper-bounded"
            assert open(enc, "rb").read() == want, name
            assert _call(exe, "verify", enc, back)["fold"] == schema.fold(root, value)
            assert open(back, "rb").read() == open(tape, "rb").read()
            longest = next(f for f, t in root.fields if isinstance(t, schema.List))
            with open(tape, "wb") as fh:
                fh.write(schema.write(root, dict(value, **{longest: value[longest] * 2})))
            assert "error" in _call(exe, "encode", tape, enc, "1", "1", refused=True), name
    root = schema.root("log")
    for text, fits in (("ab-Z\x7f", True), ("é", False), ("a\0b", False)):
        value = _value(root, random.Random(5), "a")
        value["logs"] = [
            dict(_value(schema.root("log").fields[0][1].of, random.Random(1), "a"), identity=text)
        ]
        assert idl.ascii_text(root, value) == fits, text
    try:
        idl.asn1("RSB", root, refine={("Log", "size"): (0, 1)}, bounds={})
    except ValueError:
        pass
    else:
        raise AssertionError("a module was both refined and bounded")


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


def _hold_driver(name: str) -> None:
    """BCIR's driver for `name`, compiled, on a random value under COER and UPER: the encoding it
    writes is the oracle's octet for octet, and decoding it reaches the value's fold and writes back
    its tape."""
    if _CC is None or not os.path.isfile(os.path.join(_COMPARE, "driver.h")):
        return
    from bcir.asn1 import per
    from bcir.asn1.oer import encode_oer
    from bcir.frontends.asn1 import compile_module

    root = schema.root(name)
    kind = compile_module(idl.asn1("RSB", root), f"{name}.asn1").module.types[root.name]
    value = _value(root, random.Random(f"bcir-{name}"))
    want = schema.fold(root, value)
    oracle = {
        "coer": encode_oer(kind, idl.asn1_value(root, value)),
        "uper": per.encode_per(kind, idl.asn1_value(root, value)),
    }
    with tempfile.TemporaryDirectory() as tmp:
        tape, enc, back = (os.path.join(tmp, n) for n in ("v.tape", "enc", "back"))
        with open(tape, "wb") as fh:
            fh.write(schema.write(root, value))
        for rule, exe in zip(oracle, _bcir_drivers(tmp, name, tuple(oracle))):
            assert _call(exe, "encode", tape, enc, "3", "2")["size"] == len(oracle[rule])
            assert open(enc, "rb").read() == oracle[rule], (name, rule)
            assert _call(exe, "verify", enc, back)["fold"] == want
            assert open(back, "rb").read() == open(tape, "rb").read()
            assert _call(exe, "decode", enc, "3", "2")["fold"] == want
            assert _call(exe, "process", enc, "2")["fold"] == want
            if name in schema.SELECT:  # IF-9's selected-field access: one field of each element
                got = _call(exe, "select", enc, "2")["fold"]
                assert got == schema.select_fold(name, value), name


def test_the_bcir_driver_reproduces_the_fold_the_tape_and_the_oracles_octets():
    """BCIR's driver on three of the benchmark's datasets (`_hold_driver`): the two checks every
    comparator's row must pass in CI, held here against the oracle's octets too."""
    for name in ("log", "minecraft_savedata", "mk48"):
        _hold_driver(name)


def test_the_bcir_driver_over_a_json_contract_reproduces_the_same():
    """... and on a JSON corpus's contract, the widest of the harness's schemas."""
    _hold_driver("twitter")


def test_a_selected_path_ends_at_a_scalar_and_every_selecting_codec_emits_its_walk():
    """IF-9's selected-field access (`schema.SELECT`): each benchmark dataset names a path from its
    root list to one scalar, resolved against the schema (a path to a struct, an option or no
    field is refused); its fold is the count, then each element's field; and BCIR, Protocol
    Buffers, FlatBuffers and Cap'n Proto each emit a `select` for exactly those datasets."""
    assert set(schema.SELECT) == set(schema.DATASETS)
    value = {"logs": [{"size": 7}, {"size": 2**64 - 1}]}
    h = schema._mix(schema._mix(schema._mix(schema.FOLD_INIT, 2), 7), 2**64 - 1)
    assert schema.select_fold("log", value) == f"{h:016x}"
    real = dict(schema.SELECT)
    try:
        for bad in (("logs", "address"), ("logs", "nothing"), ("address",)):
            schema.SELECT["log"] = bad
            try:
                schema.selected("log")
            except (TypeError, KeyError):
                continue
            raise AssertionError(f"a selected path {bad} was taken")
    finally:
        schema.SELECT.clear()
        schema.SELECT.update(real)
    for emit, fn in ((drivers.protobuf_source, "pb_select"), (drivers.flatbuffers_source, "fb_select"),
                     (drivers.capnp_source, "cp_select")):  # fmt: skip
        assert f"static uint64_t {fn}(void)" in emit("mk48")[0], fn
        assert f"static uint64_t {fn}(void)" not in emit("twitter")[0], fn
    assert "static uint64_t bcir_select(void)" in drivers.bcir_source("log")[0]
    assert "bcir_select" not in drivers.bcir_source("twitter")[0]


def test_the_harness_holds_the_census_and_its_floors():
    """`compare.verdict` over made-up reports: a refusal outside the census, a census entry no codec
    refuses any more, a row that decoded other values, and a run short of its floors each fail or
    are vacuous; an absent comparator is a skip, and with `--require-comparators` a failure. The
    floors are exactly what a complete run examines, on each host class."""
    compare = _harness()
    if compare is None:
        return

    x64, arm = ("x86_64", "Linux"), ("aarch64", "Linux")

    def good(host=x64):
        every = [
            (d, c) for d in compare.TAPES for c in compare.CODECS if c not in compare.WORKLOAD_ONLY
        ]
        every += [(d, c) for d, codecs in compare.WORKLOADS.items() for c in codecs]
        away = compare.excluded_here(host)
        report = {"rows": [], "refused": [], "unavailable": [], "excluded": []}
        references = {"s1ap": "bcir-aper", "certs": "bcir-der"}
        for d, c in every:
            if set(compare.CODECS[c]) & away:
                report["excluded"].append({"dataset": d, "codec": c, "host": sorted(away)})
                continue
            if (d, c) in compare.CENSUS:
                report["refused"].append({"dataset": d, "codec": c, "reason": "encode status 5"})
                continue
            row = {"dataset": d, "codec": c, "same_work": True, "timing": {}}
            if c != references.get(d, "bcir-coer") and c not in compare.BOUNDED:
                row["timing"]["decode_process"] = {}
                if d in schema.SELECT and c in compare.SELECTS:
                    row["select_same"] = True
                    row["timing"]["select_process"] = {"ratio": [1.0, 1.0, 1.0], "aa": [1.0, 1.0, 1.0],
                                                       "verdict": "unresolved"}  # fmt: skip
            if (
                c in compare.TWINS
                and (d, compare.TWINS[c]) in every
                and (d, compare.TWINS[c]) not in compare.CENSUS
            ):
                row["octets_equal"] = (d, c) not in compare.SPELLINGS
                if not row["octets_equal"]:
                    row.update(reads_ours=True, refuses_theirs=3)
            report["rows"].append(row)
        return report

    def fails(change, host=x64, want="FAIL"):
        report = good(host)
        change(report)
        got = compare.verdict(report, True, host)
        assert got[0] == want, got
        return got[1]

    def one(report, codec, dataset=None):
        return next(
            r for r in report["rows"] if r["codec"] == codec and dataset in (None, r["dataset"])
        )

    for host in (x64, arm):
        report = good(host)
        assert compare.verdict(report, True, host) == ("PASS", []), host
        floors = compare.floors(compare.excluded_here(host))
        assert {k: report["counts"][k] for k in floors} == floors, host
    assert compare.excluded_here(x64) == frozenset() and compare.excluded_here(arm) == {"asn1scc"}
    # an x86-64 run that left asn1scc out is short of a comparator that runs there, not excused
    report = good(arm)
    assert compare.verdict(report, True, x64)[0] == "FAIL"

    fails(lambda r: r["refused"].append({"dataset": "log", "codec": "protobuf", "reason": "x"}))

    def answered(report):  # a census entry whose codec refuses no more
        gone = report["refused"].pop()
        report["rows"].append(
            {"dataset": gone["dataset"], "codec": gone["codec"], "same_work": True}
        )

    fails(answered)
    fails(lambda r: r["rows"][0].update(same_work=False))
    # a selected field other than the schema's: no row
    fails(lambda r: next(x for x in r["rows"] if x.get("select_same")).update(select_same=False))
    # fewer selections than the floor: vacuous
    fails(
        lambda r: [x["timing"].pop("select_process", None) for x in r["rows"]],
        want="INVALID-VACUOUS",
    )
    fails(lambda r: r.update(rows=r["rows"][:10]), want="INVALID-VACUOUS")
    fails(lambda r: r["rows"].remove(one(r, "protobuf")), want="INVALID-VACUOUS")  # one row short

    # another ASN.1 compiler's canonical octets are BCIR's, but where the spellings census says how
    # they differ; there the comparator reads BCIR's octets, and BCIR refuses the second spelling
    fails(lambda r: one(r, "asn1c-coer").update(octets_equal=False))
    fails(lambda r: one(r, "asn1scc-uper", "log").update(octets_equal=False))
    fails(lambda r: one(r, "asn1scc-uper", "mesh").update(octets_equal=True))
    fails(lambda r: one(r, "asn1scc-uper", "mesh").update(reads_ours=False))
    fails(lambda r: one(r, "asn1scc-uper", "mesh").update(refuses_theirs=None))
    lines = compare.table(good(arm)) + compare.table(good())
    assert any(ln.startswith("row ") and "octets_equal=True" in ln for ln in lines)
    assert any("asn1scc-uper" in ln and "reads_ours=True refused_with=3" in ln for ln in lines)
    assert "excluded mesh asn1scc-uper host-only asn1scc" in lines
    report = good()
    report["unavailable"] = [{"dataset": "log", "codec": "capnp", "missing": ["capnproto"]}]
    assert compare.verdict(report, False, x64)[0] == "UNAVAILABLE-SKIPPED"
    assert compare.verdict(report, True, x64)[0] == "FAIL"


def test_the_harness_measures_only_the_tapes_it_pins():
    """A tape off its pinned size or digest is refused before anything is measured; so is a workload's
    tape off its pin, or one with no fold beside it."""
    compare = _harness()
    if compare is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "log.tape"), "wb") as fh:
            fh.write(b"\x00\x00\x00\x00")
        problems = compare.check_tapes(tmp)
        assert len(problems) == len(compare.TAPES), problems
        assert any("log" in p and "pinned" in p for p in problems)
        with open(os.path.join(tmp, "s1ap.tape"), "wb") as fh:
            fh.write(b"\x00\x00\x00\x00")
        workload = [p for p in compare.check_tapes(tmp, ["s1ap"]) if p.startswith("s1ap")]
        assert len(workload) == 1 and "No such file" in workload[0], workload  # no fold beside it
        with open(os.path.join(tmp, "s1ap.tape.fold"), "w", encoding="utf-8") as fh:
            fh.write("0123456789abcdef\n")
        workload = [p for p in compare.check_tapes(tmp, ["s1ap"]) if p.startswith("s1ap")]
        assert len(workload) == 1 and "pinned" in workload[0], workload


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
        # ... and runs where the ITS workload's signing provider is installed, pinned
        assert "build/compare-venv/bin/python tools/compare/compare.py" in step, step
    assert "pip install --disable-pip-version-check cryptography==50.0.1" in job
    assert "libssl-dev" in job  # the ITS drivers link libcrypto
    assert "actions/upload-artifact" in job


def _claims():
    """`tools/compare/claims.py` as a module, or None outside a source checkout."""
    if not os.path.isfile(os.path.join(_COMPARE, "claims.py")):
        return None
    if _COMPARE not in sys.path:
        sys.path.insert(0, _COMPARE)
    import claims

    return claims


def _log(rows: list[tuple], ratio: str = "1.2[1.1,1.3]") -> str:
    """A harness log's row lines: (dataset, codec, size, ref, decode verdict, aa) each, every
    decode at `ratio`."""
    out = ["2026-12-20T00:00:00Z compare: PASS datasets=1 codecs=4"]
    for ds, codec, size, ref, verdict, aa in rows:
        line = f"2026-12-20T00:00:00Z row {ds} {codec} size={size} same=True ref={ref}"
        if verdict:
            line += f" decode_process={ratio} aa=[{aa}] {verdict}"
            line += " encode=1.2[1.1,1.3] aa=[0.99,1.01] bcir-faster"
        out.append(line)
    out.append("2026-12-20T00:00:00Z refused d proto-x encode status 5")
    return "\n".join(out) + "\n"


def test_a_claim_is_scoped_and_made_only_where_both_host_classes_resolve():
    """IF-9's record (`claims.record`): a claim names the dataset, BCIR's generated codec of the rule
    the comparator was paired with, the comparator and the metric as it was measured; a decode is
    claimed only where both host classes resolve it the same way with their controls in band, an
    encode never (it is timed inside the driver), a size wherever it is smaller, BCIR's own rules
    are never comparators, and every loss is in the verdict table beside the wins. Each claim says
    how large its difference is, each host class's own ratio, and a time claim on ITS says the
    signature is in it."""
    claims = _claims()
    if claims is None:
        return
    x64 = _log(
        [
            ("its", "bcir-coer", 193, "bcir-coer", "", ""),
            ("its", "its-v111", 199, "bcir-coer", "bcir-faster", "0.99,1.01"),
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
            ("its", "bcir-coer", 193, "bcir-coer", "", ""),
            ("its", "its-v111", 199, "bcir-coer", "bcir-faster", "0.99,1.01"),
            ("d", "bcir-aper", 100, "bcir-aper", "", ""),
            ("d", "bcir-uper", 101, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "cbor", 150, "bcir-aper", "bcir-faster", "0.99,1.01"),
            ("d", "capnp", 180, "bcir-aper", "comparator-faster", "0.99,1.01"),
            ("d", "msgpack", 120, "bcir-aper", "invalid-aa", "0.80,1.30"),
            ("d", "asn1c-aper", 100, "bcir-aper", "unresolved", "0.99,1.01"),
        ],
        ratio="1.4[1.3,1.5]",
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
        "encoded size, on x86-64 and on aarch64: 100 octets against 180, 44.44% fewer.",
        "On the d workload, BCIR's generated canonical aligned PER codec is faster than cbor by decode "
        "and full consumption, timed as a whole process, on x86-64 and on aarch64: cbor takes "
        "1.200x BCIR's time on x86-64 (95% [1.100, 1.300]) and 1.400x on aarch64 (95% [1.300, 1.500]).",
        "On the d workload, BCIR's generated canonical aligned PER codec is smaller than cbor by "
        "encoded size, on x86-64 and on aarch64: 100 octets against 150, 33.33% fewer.",
        "On the d workload, BCIR's generated canonical aligned PER codec is smaller than msgpack by "
        "encoded size, on x86-64 and on aarch64: 100 octets against 120, 16.67% fewer.",
        "On the its workload, BCIR's generated canonical OER codec is faster than its-v111 by decode "
        "and full consumption, signature verification included, timed as a whole process, on x86-64 "
        "and on aarch64: its-v111 takes 1.200x BCIR's time on x86-64 (95% [1.100, 1.300]) and "
        "1.400x on aarch64 (95% [1.300, 1.500]).",
        "On the its workload, BCIR's generated canonical OER codec is smaller than its-v111 by "
        "encoded size, on x86-64 and on aarch64: 193 octets against 199, 3.02% fewer.",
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


def test_a_comparator_released_for_one_host_class_has_rows_and_carries_no_claim():
    """asn1scc's release runs on x86-64 only: its rows are in the record, paired with BCIR's codec
    over the same bounded module, saying how each side reads the other's octets where a REAL is
    spelled otherwise; aarch64's part says it did not run, and no claim names it, by size or time."""
    claims = _claims()
    if claims is None:
        return
    ours = ("d", "bcir-uper-bounded", 100, "bcir-uper-bounded", "", "")
    x64 = _log([ours]) + (
        "row d asn1scc-uper size=140 same=True octets_equal=False ref=bcir-uper-bounded"
        " reads_ours=True refused_with=3 decode_process=3.0[2.9,3.1] aa=[0.99,1.01] bcir-faster\n"
    )
    arm = _log([ours]) + "excluded d asn1scc-uper host-only asn1scc\n"
    hosts = {"x86-64": claims.parse(x64), "aarch64": claims.parse(arm)}
    assert hosts["aarch64"]["excluded"] == [{"dataset": "d", "codec": "asn1scc-uper"}]
    text = claims.record(hosts, {"x86-64": "x.log", "aarch64": "a.log"})
    assert "None: no row met every condition of §4.3." in text.split("## Claims")[1]
    for metric, verdict in (("size", "bcir-smaller"), ("decode", "bcir-faster")):
        assert f"| d | asn1scc-uper | {metric} | {verdict} | - | no row on aarch64 |" in text, text
    assert "yes, octets DIFFER: it reads BCIR's, and BCIR refuses its own (status 3)" in text
    assert text.count("Not run on this host class: d / asn1scc-uper") == 1
    assert claims.only(hosts["aarch64"], {"e"})["excluded"] == []


def test_selected_field_access_is_a_whole_process_metric_with_its_losses_in_the_table():
    """IF-9's selected-field access in the record (`claims.py`): a `select_process` row is read, a
    resolved win on both host classes is a claim scoped to the metric with its magnitude, and the
    expected loss -- a format that reads in place, faster -- stays a verdict row, never a claim."""
    claims = _claims()
    if claims is None:
        return

    def log(protobuf: str, flat: str) -> str:
        head = "2026-12-20T00:00:00Z "
        return (
            f"{head}compare: PASS datasets=1 codecs=3\n"
            f"{head}row d bcir-aper size=100 same=True ref=bcir-aper\n"
            f"{head}row d protobuf size=150 same=True ref=bcir-aper select_process={protobuf} aa=[0.99,1.01] bcir-faster\n"
            f"{head}row d flatbuffers size=180 same=True ref=bcir-aper select_process={flat} aa=[0.99,1.01] comparator-faster\n"
        )

    hosts = {
        "x86-64": claims.parse(log("1.5[1.4,1.6]", "0.3[0.2,0.4]")),
        "aarch64": claims.parse(log("1.7[1.6,1.8]", "0.2[0.1,0.3]")),
    }
    text = claims.record(hosts, {"x86-64": "x", "aarch64": "a"})
    made = [
        ln[2:]
        for ln in text.split("## Claims")[1].split("## Verdicts")[0].splitlines()
        if ln.startswith("- ")
    ]
    assert any(
        "faster than protobuf by selected-field access" in c and "1.500x BCIR's time on x86-64" in c
        for c in made
    ), made
    assert not any("flatbuffers" in c and "select" in c for c in made), made
    assert (
        "| d | flatbuffers | select | comparator-faster | comparator-faster | the row is comparator-faster |"
        in text
    )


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
        # one workload's record: another dataset's rows are no rows of it
        out = os.path.join(tmp, "r.md")
        assert claims.main(["--logs", full, full, "--datasets", "s1ap", "--out", out]) == 1
        assert claims.main(["--logs", full, full, "--datasets", "d", "--out", out]) == 0
    # A size claim is one pair of octet counts: tapes are pinned, so hosts that read different
    # sizes measured different work, and no claim states either.
    one = claims.parse(
        _log(
            [("d", "bcir-aper", 100, "bcir-aper", "", ""), ("d", "cbor", 150, "bcir-aper", "", "")]
        )
    )
    two = claims.parse(
        _log(
            [("d", "bcir-aper", 100, "bcir-aper", "", ""), ("d", "cbor", 151, "bcir-aper", "", "")]
        )
    )
    try:
        claims.record({"x86-64": one, "aarch64": two}, {"x86-64": "x", "aarch64": "a"})
        raise AssertionError("a size claim was made over two different sizes")
    except SystemExit as exc:
        assert "sizes differ" in str(exc), exc
    try:
        claims.scoped("BCIR's ASN.1 is faster than x by decode.", "d", "x", "decode", "bcir-xyz")
        raise AssertionError("a claim named a rule the record does not know")
    except SystemExit as exc:
        assert "names no rule or metric" in str(exc)


def test_the_committed_record_claims_exactly_its_claiming_rows():
    """Every IF-9 record in docs/research is `claims.py`'s output, never edited by hand: its Claims
    section holds one sentence per verdict row marked `claims`, each a sentence `claims.scoped`
    writes, and every row the table marks `claims` resolved the same way on both host classes.
    Each claim states how large its difference is in the record's own rows -- the comparator's time
    ratio and interval on each host class, or the two encodings' octets -- and a time claim on a
    workload whose decode holds more than the codec (ITS's signatures) says so."""
    import glob

    claims = _claims()

    paths = sorted(glob.glob(os.path.join(_ROOT, "docs", "research", "BCIR_IF9_*.md")))
    if not os.path.isdir(os.path.join(_ROOT, "docs", "research")):
        return
    assert paths, "no IF-9 record"
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        made = [
            ln
            for ln in text.split("## Claims")[1].split("## Verdicts")[0].splitlines()
            if ln.startswith("- ")
        ]
        rows = [ln.split(" | ") for ln in text.split("## Verdicts by host class")[1].split("## Rows")[0].splitlines()
                if ln.endswith("| claims |")]  # fmt: skip
        assert len(made) == len(rows), (path, len(made), len(rows))
        for row in rows:
            assert row[3] == row[4] and row[3] in ("bcir-faster", "bcir-smaller"), (path, row)
            assert row[2] in ("decode", "size", "select"), (path, row)  # never an encode
        assert all(", on x86-64 and on aarch64: " in ln and "BCIR's generated" in ln for ln in made)
        assert "Generated by `tools/compare/claims.py`" in text, path
        measured = {}  # host -> (dataset, codec) -> (octets, decode ratio, reference, select ratio)
        for part in text.split("\n### ")[1:]:
            host = part.split(" ", 1)[0]
            for ln in part.splitlines():
                cells = [c.strip() for c in ln.strip("|").split("|")]
                if len(cells) == 9 and cells[2].isdigit():
                    measured.setdefault(host, {})[cells[0], cells[1]] = (
                        int(cells[2]),
                        cells[5],
                        cells[4],
                        cells[8].split("], ")[0] + "]" if cells[8] != "-" else "-",
                    )
        assert set(measured) == {"x86-64", "aarch64"}, (path, set(measured))
        for claim, row in zip(made, rows):
            ds, comp, metric = row[0].lstrip("| "), row[1], row[2]
            if metric == "size":
                octets = {(m[ds, m[ds, comp][2]][0], m[ds, comp][0]) for m in measured.values()}
                assert len(octets) == 1, (path, ds, comp, octets)
                ours, theirs = octets.pop()
                assert f": {ours:,} octets against {theirs:,}, " in claim, (path, claim)
                continue
            for host, of in (("x86-64", " BCIR's time"), ("aarch64", "")):
                cell = measured[host][ds, comp][3 if metric == "select" else 1]
                ratio, interval = cell.split(" ", 1)
                assert f"{ratio}x{of} on {host} (95% {interval})" in claim, (path, host, claim)
            if claims is not None and ds in claims.INCLUDES:
                assert f", {claims.INCLUDES[ds]}, " in claim, (path, claim)


#: S1AP's shape in a few lines (`bcir.compare.telecom` reads TS 36.413's own module): a PDU CHOICE of
#: outcomes, each an elementary procedure's code, criticality and message as an open type its table
#: selects, a message a container of protocol IEs, each IE an id, a criticality and a value its own
#: table selects -- and one message without protocol IEs, as S1AP's PrivateMessage is.
_S1AP_SHAPE = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Criticality ::= ENUMERATED { reject, ignore, notify }
IES ::= CLASS { &id INTEGER (0..65535) UNIQUE, &criticality Criticality, &Value }
  WITH SYNTAX { ID &id CRITICALITY &criticality TYPE &Value }
Field { IES : Set } ::= SEQUENCE { id IES.&id ({Set}), criticality IES.&criticality ({Set}{@id}),
  value IES.&Value ({Set}{@id}) }
Container { IES : Set } ::= SEQUENCE (SIZE (0..16)) OF Field {{Set}}
SetupIEs IES ::= { { ID 1 CRITICALITY reject TYPE INTEGER (0..1000) } |
  { ID 2 CRITICALITY ignore TYPE OCTET STRING (SIZE (1..40, ...)) }, ... }
Setup ::= SEQUENCE { protocolIEs Container {{SetupIEs}}, ... }
Private ::= SEQUENCE { privateIEs SEQUENCE (SIZE (0..4)) OF INTEGER (0..9), ... }
PROC ::= CLASS { &Msg, &code INTEGER (0..255) UNIQUE, &criticality Criticality }
  WITH SYNTAX { MESSAGE &Msg CODE &code CRITICALITY &criticality }
Procs PROC ::= { { MESSAGE Setup CODE 1 CRITICALITY reject } | { MESSAGE Private CODE 2 CRITICALITY ignore }, ... }
InitiatingMessage ::= SEQUENCE { procedureCode PROC.&code ({Procs}),
  criticality PROC.&criticality ({Procs}{@procedureCode}), value PROC.&Msg ({Procs}{@procedureCode}) }
SuccessfulOutcome ::= SEQUENCE { procedureCode PROC.&code ({Procs}),
  criticality PROC.&criticality ({Procs}{@procedureCode}), value PROC.&Msg ({Procs}{@procedureCode}) }
UnsuccessfulOutcome ::= SEQUENCE { procedureCode PROC.&code ({Procs}),
  criticality PROC.&criticality ({Procs}{@procedureCode}), value PROC.&Msg ({Procs}{@procedureCode}) }
S1AP-PDU ::= CHOICE { initiatingMessage InitiatingMessage, successfulOutcome SuccessfulOutcome,
  unsuccessfulOutcome UnsuccessfulOutcome, ... }
END
"""


def test_the_s1ap_tape_is_framed_and_refused_whole_when_it_is_not():
    from bcir.compare import telecom

    msgs = [b"\x00\x01", b"", b"\xff" * 300]
    data = telecom.tape(msgs)
    assert telecom.frames(data) == msgs
    for bad in (b"", data[:-1], data + b"\x00", b"\x02\x00\x00\x00\x01\x00\x00\x00\x00"):
        try:
            telecom.frames(bad)
            raise AssertionError(f"framed {bad[:12].hex()}")
        except telecom.TelecomError:
            pass


def test_the_s1ap_driver_dispatches_every_message_and_folds_as_the_oracle_reads_it():
    """IF-9's telecom handler on S1AP's shape: BCIR's generated APER driver (`telecom.bcir_source`)
    decodes each message with its open types resolved, and its fold -- alternative, procedure code,
    criticality and resolution, then every IE's id, criticality and resolution -- is the one
    `telecom.fold` reads from the oracle's decode, on a procedure with IEs, one without, an IE no row
    names (left unresolved on both) and a procedure no row names; its written-back tape is the
    tape, octet for octet."""
    from bcir.asn1 import per
    from bcir.asn1.schema import Contained
    from bcir.compare import telecom
    from bcir.frontends.asn1 import compile_module

    types = compile_module(_S1AP_SHAPE, "T").types
    pdu = types["S1AP-PDU"]

    def ie(i, crit, v):
        return {"id": i, "criticality": crit, "value": v}

    setup = {
        "protocolIEs": [ie(1, 0, Contained(700)), ie(2, 1, Contained(b"abc")), ie(9, 2, b"\x01")]
    }
    values = [
        ("initiatingMessage", {"procedureCode": 1, "criticality": 0, "value": Contained(setup)}),
        ("successfulOutcome", {"procedureCode": 2, "criticality": 1,
                               "value": Contained({"privateIEs": [1, 2]})}),
        ("unsuccessfulOutcome", {"procedureCode": 1, "criticality": 0,
                                 "value": Contained({"protocolIEs": []})}),
        ("initiatingMessage", {"procedureCode": 77, "criticality": 2, "value": b"\x00\x00"}),
    ]  # fmt: skip
    msgs = [per.encode_per(pdu, v, variant=per.PerVariant.ALIGNED) for v in values]
    want = telecom.fold(types, msgs)
    tape = telecom.tape(msgs)
    if _CC is None:
        return
    text, files = telecom.bcir_source(types)
    links = files.pop("links")
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in {"driver.c": text, **files}.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(body)
        exe = os.path.join(tmp, "driver")
        runtime = [os.path.join(_ROOT, "runtime", "c", u) for u in links]
        done = subprocess.run(
            [_CC, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-D_POSIX_C_SOURCE=200809L",
             "-I", _COMPARE, "-I", tmp, "-I", os.path.join(_ROOT, "runtime", "c"),
             os.path.join(tmp, "driver.c"), os.path.join(tmp, "s1_codec.c"), *runtime, "-o", exe],
            capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr[-3000:]
        tape_path, back = os.path.join(tmp, "t"), os.path.join(tmp, "back")
        with open(tape_path, "wb") as fh:
            fh.write(tape)
        done = subprocess.run(
            [exe, "verify", tape_path, back], capture_output=True, text=True, timeout=60
        )
        assert done.returncode == 0, done.stdout + done.stderr
        assert json.loads(done.stdout.splitlines()[-1])["fold"] == want
        with open(back, "rb") as fh:
            assert fh.read() == tape


def test_asn1cs_s1ap_handler_reads_its_procedures_from_the_headers_asn1c_writes():
    """asn1c's side of the telecom handler (`telecom.asn1c_source`), over headers spelled as asn1c
    writes them: each outcome's procedures from its `__value_PR_` enumerators; a procedure's IE
    walk only where its struct holds `protocolIEs` (a PrivateMessage's `privateIEs` is no
    procedure's IEs); an IE counted resolved only when asn1c resolved it -- not `NOTHING`, and not
    the `asn1cUnknown` alternative asn1c adds to an extensible IE set for ids it does not name; and
    every header defining an IE struct included, since `-fno-include-deps` only declares them."""
    from bcir.compare import telecom

    headers = {
        "InitiatingMessage.h": "typedef enum InitiatingMessage__value_PR {\n"
        "  InitiatingMessage__value_PR_NOTHING,\n  InitiatingMessage__value_PR_Setup,\n"
        "  InitiatingMessage__value_PR_PrivateMessage\n} InitiatingMessage__value_PR;\n",
        "SuccessfulOutcome.h": "typedef enum SuccessfulOutcome__value_PR {\n"
        "  SuccessfulOutcome__value_PR_NOTHING,\n  SuccessfulOutcome__value_PR_SetupAck\n"
        "} SuccessfulOutcome__value_PR;\n",
        "UnsuccessfulOutcome.h": "typedef enum UnsuccessfulOutcome__value_PR {\n"
        "  UnsuccessfulOutcome__value_PR_NOTHING,\n  UnsuccessfulOutcome__value_PR_SetupFailure\n"
        "} UnsuccessfulOutcome__value_PR;\n",
        "Setup.h": "typedef struct Setup {\n\tProtocolIE_Container_1P0_t\t protocolIEs;\n} Setup_t;\n",
        "SetupAck.h": "typedef struct SetupAck {\n\tProtocolIE_Container_1P1_t\t protocolIEs;\n} SetupAck_t;\n",
        "SetupFailure.h": "typedef struct SetupFailure {\n\tProtocolIE_Container_1P2_t protocolIEs;\n} SetupFailure_t;\n",
        "PrivateMessage.h": "typedef struct PrivateMessage {\n\tPrivateIE_Container_2P0_t privateIEs;\n} PrivateMessage_t;\n",
        "ProtocolIE-Container.h": "typedef struct ProtocolIE_Container_1P0 {\n"
        "\tA_SEQUENCE_OF(struct SetupIEs) list;\n} ProtocolIE_Container_1P0_t;\n"
        "typedef struct ProtocolIE_Container_1P1 {\n\tA_SEQUENCE_OF(struct SetupAckIEs) list;\n"
        "} ProtocolIE_Container_1P1_t;\ntypedef struct ProtocolIE_Container_1P2 {\n"
        "\tA_SEQUENCE_OF(struct SetupFailureIEs) list;\n} ProtocolIE_Container_1P2_t;\n",
        "ProtocolIE-Field.h": "typedef enum SetupIEs__value_PR {\n  SetupIEs__value_PR_NOTHING,\n"
        "  SetupIEs__value_PR_Cause,\n  SetupIEs__value_PR_asn1cUnknown\n} SetupIEs__value_PR;\n"
        "typedef struct SetupIEs {\n\tlong id;\n} SetupIEs_t;\n"
        "typedef struct SetupAckIEs {\n\tlong id;\n} SetupAckIEs_t;\n"
        "typedef enum SetupFailureIEs__value_PR {\n  SetupFailureIEs__value_PR_NOTHING,\n"
        "  SetupFailureIEs__value_PR_asn1cUnknown2\n} SetupFailureIEs__value_PR;\n"
        "typedef struct SetupFailureIEs {\n\tlong id;\n} SetupFailureIEs_t;\n",
    }
    with tempfile.TemporaryDirectory() as gen:
        for name, text in headers.items():
            with open(os.path.join(gen, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        procs = telecom.asn1c_messages(gen)
        assert procs["InitiatingMessage"] == [
            ("Setup", "Setup.h", "SetupIEs__value_PR_asn1cUnknown"),
            ("PrivateMessage", None, None),
        ], procs
        assert procs["SuccessfulOutcome"] == [("SetupAck", "SetupAck.h", "0")], procs
        assert procs["UnsuccessfulOutcome"] == [
            ("SetupFailure", "SetupFailure.h", "SetupFailureIEs__value_PR_asn1cUnknown2")
        ]
        assert procs["_ies"] == ["ProtocolIE-Field.h"]
        source = telecom.asn1c_source(gen)
        assert "WALK(m->value.choice.Setup, SetupIEs__value_PR_asn1cUnknown)" in source
        assert "WALK(m->value.choice.SetupAck, 0)" in source
        assert "PrivateMessage" not in source  # no procedure's IEs to walk
        assert '#include "ProtocolIE-Field.h"' in source and "!= (int)(unknown)" in source
        with open(os.path.join(gen, "ProtocolIE-Container.h"), "w", encoding="utf-8") as fh:
            fh.write("/* asn1c wrote no container */\n")
        try:
            telecom.asn1c_messages(gen)
            raise AssertionError("a procedure whose IE struct asn1c did not write was walked")
        except telecom.TelecomError as exc:
            assert "holds no IE struct" in str(exc)


def test_a_cached_workload_tape_is_used_only_while_it_is_the_pinned_one():
    """CI caches the tapes keyed on the pins alone, so a tape the generator or the encoders have
    since moved is rebuilt from the module, never measured as found (`build_workloads`): here the
    rebuild is attempted, and refused, since the checkout holds no module to build it from."""
    compare = _harness()
    if compare is None:
        return
    from bcir.compare import telecom

    with tempfile.TemporaryDirectory() as work:
        os.makedirs(os.path.join(work, "src", "asn1c"))
        os.makedirs(os.path.join(work, "tapes"))
        with open(os.path.join(work, "tapes", "s1ap.tape"), "wb") as fh:
            fh.write(b"\x00\x00\x00\x00")
        with open(os.path.join(work, "tapes", "s1ap.tape.fold"), "w", encoding="utf-8") as fh:
            fh.write("0" * 16 + "\n")
        try:
            compare.build_workloads(work)
            raise AssertionError("a tape off its pin was kept")
        except telecom.TelecomError as exc:
            assert "s1ap-14.4.0.asn1" in str(exc), exc


def test_the_harness_runs_every_workload_by_default():
    """A run names no datasets in CI, so the default is every dataset and every workload: one left
    out of it would leave the telecom workload unmeasured, with nothing but the floors to notice."""
    compare = _harness()
    if compare is None:
        return
    with tempfile.TemporaryDirectory() as work:
        report = os.path.join(work, "r.json")
        compare.main(["--work", work, "--json-out", report])
        with open(report, encoding="utf-8") as fh:
            datasets = json.load(fh)["datasets"]
    assert datasets == [*compare.TAPES, *compare.WORKLOADS] and "s1ap" in datasets, datasets


def test_each_dataset_runs_its_own_codecs():
    """A workload runs its own codecs and no dataset runs a codec only a workload has: the ITS
    study's binary control has no neutral schema to be emitted from."""
    compare = _harness()
    if compare is None:
        return
    every = list(compare.CODECS)
    assert compare.codecs_for("its", every) == ["bcir-coer", "its-v111"]
    assert compare.codecs_for("s1ap", every) == ["bcir-aper", "asn1c-aper"]
    assert "its-v111" not in compare.codecs_for("log", every) and "bcir-coer" in compare.codecs_for(
        "log", every
    )


def _its():
    """`bcir.compare.its` where a provider can sign its tapes, else None (a documented skip: the
    compare-harness job installs the pinned provider and runs the workload with
    `--require-comparators`)."""
    from bcir.compare import its

    return its if its.available() else None


def test_the_its_tapes_are_signed_over_each_encoding_less_its_signature():
    """IF-9's ITS workload (`bcir.compare.its`): every message of each codec's tape ends in its
    signature, `SUFFIX` octets, and that signature verifies under the workload's key over the rest
    of the message's own octets -- each codec signs its own encoding -- and the tapes are the same
    octets every time they are built (RFC 6979), so they can be pinned."""
    its = _its()
    if its is None:
        return
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, utils

    from bcir.compare import telecom

    tapes, fold = its.build(2)
    assert its.build(2) == (tapes, fold)
    public = its.key().public_key()
    for codec, data in tapes.items():
        msgs = telecom.frames(data)
        assert len(msgs) == 2 * 4, codec
        for m in msgs:
            tail = m[-its.SUFFIX[codec] :]
            r, s = tail[-64:-32], tail[-32:]
            der = utils.encode_dss_signature(int.from_bytes(r, "big"), int.from_bytes(s, "big"))
            public.verify(der, m[: -its.SUFFIX[codec]], ec.ECDSA(hashes.SHA256()))
    assert tapes["bcir-coer"] != tapes["its-v111"]


def test_a_provider_without_deterministic_ecdsa_signs_no_its_tape():
    """A pyca/cryptography older than RFC 6979's `deterministic_signing` (an Ubuntu system package,
    say) is no provider for the ITS tapes: its signatures would be random and no pin could hold
    the tape. It is refused as absent, before any message is signed."""
    its = _its()
    if its is None:
        return
    from cryptography.hazmat.primitives.asymmetric import ec

    real = ec.ECDSA

    class Older(real):  # the constructor as releases before 44 spell it
        def __init__(self, algorithm):
            super().__init__(algorithm)

    ec.ECDSA = Older
    try:
        assert not its.available()
        try:
            its.build(1)
        except its.ItsError as exc:
            assert "deterministic" in str(exc), exc
        else:
            raise AssertionError("an ITS tape was signed without RFC 6979")
    finally:
        ec.ECDSA = real
    assert its.available()


def test_the_its_drivers_verify_every_signature_and_fold_as_the_reference():
    """Both ITS drivers decode every message, rebuild the signer's key from the certificate it
    carries (or the one key its digest names) and verify through `its_verify`: their folds are
    `its.fold`'s and their written-back tapes the tapes. A message with one octet of its signed
    part changed no longer verifies, so the fold moves -- the check is real, not assumed."""
    its = _its()
    if its is None or _CC is None:
        return
    tapes, want = its.build(1)
    with tempfile.TemporaryDirectory() as tmp:
        for codec, data in tapes.items():
            text, files = its.driver_source(codec)
            files.pop("links")
            d = os.path.join(tmp, codec)
            os.makedirs(d)
            for name, body in {"driver.c": text, **files}.items():
                with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(body)
            exe = os.path.join(d, "driver")
            units = [os.path.join(d, n) for n in files if n.endswith(".c")]
            done = subprocess.run(
                [_CC, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-D_POSIX_C_SOURCE=200809L",
                 "-I", _COMPARE, "-I", d, os.path.join(d, "driver.c"), *units, "-lcrypto", "-o", exe],
                capture_output=True, text=True, timeout=600,
            )  # fmt: skip
            if done.returncode and "openssl" in done.stderr.lower():
                return  # no OpenSSL development files here: CI's compare job installs them
            assert done.returncode == 0, done.stderr[-2000:]
            tape, back = os.path.join(d, "t"), os.path.join(d, "back")
            with open(tape, "wb") as fh:
                fh.write(data)
            out = subprocess.run(
                [exe, "verify", tape, back], capture_output=True, text=True, timeout=120
            )
            assert (
                out.returncode == 0 and json.loads(out.stdout.splitlines()[-1])["fold"] == want
            ), (codec, out.stdout)
            with open(back, "rb") as fh:
                assert fh.read() == data, codec
            bad = bytearray(data)
            bad[4 + 4 + 2] ^= 0x01  # the first message's securityProfile's neighbour: signed octets
            with open(tape, "wb") as fh:
                fh.write(bytes(bad))
            out = subprocess.run(
                [exe, "process", tape, "1"], capture_output=True, text=True, timeout=120
            )
            folds = [
                json.loads(ln).get("fold") for ln in out.stdout.splitlines() if ln.startswith("{")
            ]
            assert folds and folds[-1] != want, (codec, out.stdout)


def _certs():
    """`bcir.compare.certs` where pyca/cryptography is here to make and verify certificates."""
    from bcir.compare import certs

    return certs if certs.available() else None


def _test_certificates() -> list[bytes]:
    """Five self-issued certificates that reach every verdict: an RSA root with a twenty-octet
    serial number and a multi-valued RDN of UTF8 and printable strings, valid at `certs.AT` into
    the GeneralizedTime years; an ECDSA root expired before it; the first with one signature octet
    changed; the first with its outer signature algorithm made other than its inner one; and an
    ECDSA P-256 root, valid since 1999, a UTCTime of the last century."""
    import datetime

    from cryptography import x509 as cx
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    from cryptography.hazmat.primitives.serialization import Encoding
    from cryptography.x509.oid import NameOID

    def root(key, digest, serial, before, after, name):
        builder = (
            cx.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(serial)
            .not_valid_before(before)
            .not_valid_after(after)
            .add_extension(cx.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(
                cx.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
            )
        )
        return builder.sign(key, digest).public_bytes(Encoding.DER)

    utc = datetime.UTC
    name = cx.Name([
        cx.RelativeDistinguishedName([cx.NameAttribute(NameOID.COUNTRY_NAME, "GB"),
                                      cx.NameAttribute(NameOID.ORGANIZATION_NAME, "Éxample Ltd")]),
        cx.RelativeDistinguishedName([cx.NameAttribute(NameOID.COMMON_NAME, "IF-9 root")]),
    ])  # fmt: skip
    rsa_root = root(rsa.generate_private_key(public_exponent=65537, key_size=2048), hashes.SHA256(),
                    2**159 - 12345, datetime.datetime(2020, 1, 1, tzinfo=utc),
                    datetime.datetime(2060, 1, 1, tzinfo=utc), name)  # fmt: skip
    expired = root(ec.generate_private_key(ec.SECP384R1()), hashes.SHA384(), 1,
                   datetime.datetime(2001, 1, 1, tzinfo=utc), datetime.datetime(2020, 1, 1, tzinfo=utc),
                   cx.Name([cx.NameAttribute(NameOID.COMMON_NAME, "expired")]))  # fmt: skip
    p256 = root(ec.generate_private_key(ec.SECP256R1()), hashes.SHA256(), 2**63,
                datetime.datetime(1999, 1, 1, tzinfo=utc), datetime.datetime(2030, 1, 1, tzinfo=utc),
                cx.Name([cx.NameAttribute(NameOID.COMMON_NAME, "p256")]))  # fmt: skip
    flipped = bytearray(rsa_root)
    flipped[-1] ^= 0x01  # the signature's last octet
    other = bytearray(rsa_root)
    sha256_rsa = bytes.fromhex("06092a864886f70d01010b")  # the outer AlgorithmIdentifier's OID
    at = other.rfind(sha256_rsa)
    other[at + len(sha256_rsa) - 1] = 0x0C  # sha384WithRSAEncryption, outside the signed part
    return [rsa_root, expired, bytes(flipped), bytes(other), p256]


def test_the_certificate_bundle_reads_strictly_and_the_harness_pins_it():
    """`certs.certificates` reads a PEM bundle in its order and refuses a block that is no strict
    base64 or a bundle with none; the tape frames them; and the harness fetches the bundle at the
    sdist `certs.CORPUS` pins (`pins.json`, the CI cache's key) and runs the workload's own two
    codecs, OpenSSL's parser among the codecs only a workload runs."""
    from bcir.compare import certs, telecom

    ders = [b"\x30\x03\x02\x01\x01", b"\x30\x00"]
    pem = b"".join(
        b"-----BEGIN CERTIFICATE-----\n" + base64.encodebytes(d) + b"-----END CERTIFICATE-----\n"
        for d in ders
    )
    assert certs.certificates(b"# a comment\n" + pem) == ders
    assert telecom.frames(certs.tape(ders)) == ders
    for bad in (b"", b"-----BEGIN CERTIFICATE-----\nQUJD!\n-----END CERTIFICATE-----\n"):
        try:
            certs.certificates(bad)
        except certs.CertError:
            continue
        raise AssertionError(f"{bad!r} read as a bundle")
    compare = _harness()
    if compare is None:
        return
    for key in ("url", "sha256", "member"):
        assert compare.CERTS[key] == certs.CORPUS[key], key
    assert compare.WORKLOADS["certs"] == certs.CODECS
    assert "openssl-x509" in compare.WORKLOAD_ONLY
    assert compare.codecs_for("certs", list(compare.CODECS)) == list(certs.CODECS)
    assert "openssl-x509" not in compare.codecs_for("log", list(compare.CODECS))


def test_the_certificate_drivers_reach_the_references_fold_and_verdicts():
    """Both certificate drivers -- BCIR's generated DER decoder with `cert_check.h`, and OpenSSL's
    `d2i_X509` and `X509_verify` -- parse every certificate and fold what they read and the two
    verdicts exactly as `certs.fold` reads them with the oracle and pyca/cryptography, three
    readings held to one; each writes its tape back. The reference tells the five certificates
    apart: one verifies and is valid, one is expired, a changed signature octet and two different
    signature algorithms each fail to verify -- the verdicts are measured, not assumed."""
    certs = _certs()
    if certs is None:
        return
    ders = _test_certificates()
    assert [certs.verdicts(d) for d in ders] == [(2, 1), (2, 0), (1, 1), (1, 1), (2, 1)]
    want = certs.fold(ders)
    if _CC is None:
        return
    data = certs.tape(ders)
    with tempfile.TemporaryDirectory() as tmp:
        for codec in certs.CODECS:
            text, files = certs.driver_source(codec)
            links = files.pop("links")
            d = os.path.join(tmp, codec)
            os.makedirs(d)
            for name, body in {"driver.c": text, **files}.items():
                with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(body)
            exe = os.path.join(d, "driver")
            units = [os.path.join(d, n) for n in files if n.endswith(".c")]
            runtime = [os.path.join(_ROOT, "runtime", "c", u) for u in links]
            done = subprocess.run(
                [_CC, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-D_POSIX_C_SOURCE=200809L",
                 "-I", _COMPARE, "-I", d, "-I", os.path.join(_ROOT, "runtime", "c"),
                 os.path.join(d, "driver.c"), *units, *runtime, "-lcrypto", "-o", exe],
                capture_output=True, text=True, timeout=600,
            )  # fmt: skip
            if done.returncode and "openssl" in done.stderr.lower():
                return  # no OpenSSL development files here: CI's compare job installs them
            assert done.returncode == 0, done.stderr[-2000:]
            tape, back = os.path.join(d, "t"), os.path.join(d, "back")
            with open(tape, "wb") as fh:
                fh.write(data)
            out = subprocess.run(
                [exe, "verify", tape, back], capture_output=True, text=True, timeout=120
            )
            assert out.returncode == 0, (codec, out.stdout, out.stderr)
            assert json.loads(out.stdout.splitlines()[-1])["fold"] == want, (codec, out.stdout)
            with open(back, "rb") as fh:
                assert fh.read() == data, codec
