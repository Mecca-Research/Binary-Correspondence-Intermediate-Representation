"""N13 in C: the telemetry export's Prometheus text exposition, octet for octet the oracle's.

`runtime/c/bcir_prom.c` is the C twin of `bcir.telemetry_export.to_prometheus`: the body a native telemetry or ledger
service returns to `GET /metrics`. Held here, over generated snapshots -- names
with dots, digits first, non-ASCII and astral code points; descriptions with newlines and Python's whitespace at
both ends; label values with quotes, backslashes and newlines; counters and gauges; signals that read and signals
that do not, with a known definition and without; values across int64, negative and zero -- with and without the
sensitivity ranking and the integrity witness (frame counters zero and not):

- **The exposition** is `to_prometheus`'s text, octet for octet -- integer and float values (N13's float series), the
  T3 derived rows (FieldMetrics and mappings, figures absent, integer and float) among them.
- **The OTLP push payload** (`bcir_prom_otlp`) is `otlp_to_json`'s bytes for the same snapshot, derived rows,
  sensitivity and witness: counters as cumulative sums with their definitions' temporality, gauges, `asInt` and
  `asDouble` (NaN and the infinities as json.dumps spells them), every string in json.dumps's ASCII escapes.
- **The Redfish MetricReport** (`bcir_prom_redfish`) is `to_redfish_metric_report`'s, serialized compactly, under the
  oracle's defaults and the caller's report id and timestamp.
- **Floats** are `repr(float)`, octet for octet, over random bit patterns, every binade's edges, powers of ten,
  subnormals, halfway ties, the zeros, the infinities and NaN.
- **The T3 figures** are `derive_field_metrics`', over batches of every size to 4,096 values across int64 -- the
  half-up mean and the RMS through Python's correctly rounded division and square root.
- **The contracts** the oracle cannot state run in `test_prom` itself: a short output, names out of order or not
  UTF-8, a reading without its definition, every NULL, a known snapshot's text, counters past 2**63.
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import tempfile
from types import SimpleNamespace

from bcir.kbcir.cost import DIMS
from bcir.signal_registry import (
    MetricDefinition,
    MetricKind,
    Provenance,
    Reading,
    Temporality,
    Unit,
    default_registry,
)
from bcir.kbcir.telemetry_metrics import derive_field_metrics
from bcir.telemetry import TelemetryIntegrity
from bcir.telemetry_export import (
    REDFISH_LIMITS,
    _definition_only_labels,
    otlp_to_json,
    parse_redfish_metric_report,
    to_prometheus,
    to_redfish_metric_report,
)
from bcir.toolchain import host_c_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CC = host_c_compiler()  # None in the quick tier, which hides the host's compilers

_KNOWN = {p.definition.name: p.definition for p in default_registry().providers()}
_FRAME_FIELDS = (
    "frames_accepted",
    "frames_rejected",
    "frames_missing",
    "frames_reordered",
    "frames_duplicated",
)
_WORDS = ("thermal", "die", "x", "9lives", "a.b.c", "é", "日本", "\U0001f600", "q:r", "-dash", "_u")
_TEXTS = ("", "plain", "  padded\t", "line\none\n", '"quoted" \\back', "　wide ", "\x85nel\xa0")


def _name(r: random.Random) -> str:
    return ".".join(r.choice(_WORDS) for _ in range(r.randrange(1, 4)))


def _definition(r: random.Random, name: str) -> MetricDefinition:
    counter = r.random() < 0.4
    return MetricDefinition(
        name=name if r.random() < 0.9 else _name(r),
        unit=r.choice(sorted(Unit.ALL)),
        cost_dim=r.choice(list(DIMS) + [None]),
        provenance=r.choice(sorted(Provenance.ALL)),
        description=r.choice(_TEXTS),
        metric_kind=MetricKind.COUNTER if counter else MetricKind.GAUGE,
        temporality=Temporality.CUMULATIVE if counter else Temporality.UNSPECIFIED,
        monotonic=counter,
    )


def _value(r: random.Random):
    if r.random() < 0.3:  # a float reading (N13's float series)
        return r.choice(
            (
                0.0,
                -0.0,
                0.1,
                1e16,
                1e-5,
                2.5,
                1.7976931348623157e308,
                5e-324,
                float("inf"),
                float("nan"),
            )
            + (r.uniform(-1e6, 1e6), r.random() * 10 ** r.randrange(-30, 30))
        )
    return r.choice((0, 1, -1, 42, -(2**63), 2**63 - 1, r.randrange(-(10**12), 10**12)))


def _num(value) -> str:
    """A value in the driver's words: a decimal integer, or `f:` and a double's bits."""
    if isinstance(value, float):
        return "f:" + struct.pack("<d", value)[::-1].hex()
    return str(int(value))


def _hex(text: str) -> str:
    return text.encode().hex() if text else "-"


def _snapshot(r: random.Random) -> dict:
    snap: dict = {}
    for _ in range(r.randrange(0, 8)):
        roll = r.random()
        if roll < 0.15:
            snap[r.choice(sorted(_KNOWN))] = None  # absent, its definition known
        elif roll < 0.25:
            snap["zz." + _name(r)] = None  # absent, no definition
        else:
            name = _name(r)
            # now and then a definition named apart from its key: Prometheus names the series by the key, OTLP by
            # the definition
            dname = name if r.random() < 0.8 else name + ".def"
            snap[name] = Reading(_definition(r, dname), _value(r), r.choice(sorted(Provenance.ALL)))
    return {k: snap[k] for k in sorted(snap)}


def _line(snap: dict, channel: str, sens, witness, derived=None, otlp: bool = False) -> str:
    parts = [_hex(channel), str(len(snap))]
    for name, reading in snap.items():
        if reading is not None:
            d = reading.definition
            prov = reading.provenance
            fields = (1, 1, int(d.metric_kind == MetricKind.COUNTER), d.name, d.description)
        else:
            d = _KNOWN.get(name)
            prov = d.provenance if d is not None else ""
            fields = (0, int(d is not None), 0, d.name if d else "", d.description if d else "")
        cost = (d.cost_dim or "") if d is not None else ""
        unit = d.unit if d is not None else ""
        parts += [
            _hex(name),
            str(fields[0]),
            str(fields[1]),
            str(fields[2]),
            _hex(fields[3]),
            _hex(fields[4]),
        ]
        parts += [
            _hex(cost),
            _hex(prov),
            _hex(unit),
            _num(reading.value if reading is not None else 0),
        ]
        if otlp:
            parts += [
                _hex(str(d.temporality) if d is not None else ""),
                str(int(bool(d.monotonic) if d else 0)),
            ]
    parts.append(str(len(sens or ())))
    for row in sens or ():
        parts += [_hex(row.signal), _num(row.abs_delta)]
    if derived is not None or otlp:
        derived = derived or {}
        parts.append(str(len(derived)))
        for fld in sorted(derived):
            fm = derived[fld]
            stats = fm.as_dict() if hasattr(fm, "as_dict") else dict(fm)
            present = floats = 0
            values = []
            for i, stat in enumerate(("count", "min", "max", "avg", "rms")):
                v = stats.get(stat)
                if v is None:
                    values.append("-")
                    continue
                present |= 1 << i
                floats |= int(isinstance(v, float)) << i
                values.append(_num(v))
            parts += [_hex(fld), str(present), str(floats), *values]
    if witness is None:
        parts.append("-")
    else:
        parts += [
            str(getattr(witness, f))
            for f in (
                "accepted",
                "rejected",
                "dropped",
                "frames_accepted",
                "frames_rejected",
                "frames_missing",
                "frames_reordered",
                "frames_duplicated",
            )
        ]
    verb = "otlp " if otlp else "promt3 " if derived is not None else "prom "
    return verb + " ".join(parts)


def requests(seed: int = 53, count: int = 600):
    """(request lines, the oracle's texts as hex) over generated snapshots."""
    r = random.Random(seed)
    lines, want = [], []
    for _ in range(count):
        snap = _snapshot(r)
        channel = r.choice(("host", 'gpu"0', "a\\b", "line\nbreak", "é"))
        sens = None
        if r.random() < 0.4:
            sens = [
                SimpleNamespace(
                    signal=_name(r),
                    abs_delta=r.randrange(0, 10**9) if r.random() < 0.8 else r.random() * 100,
                )
                for _ in range(r.randrange(1, 4))
            ]
        derived = None
        if (
            r.random() < 0.5
        ):  # the T3 derived rows: FieldMetrics as derive_field_metrics makes them, and mappings
            derived = {}
            for _ in range(r.randrange(0, 4)):
                fld = _name(r)
                if r.random() < 0.6:
                    vals = [
                        r.randrange(0, 10 ** r.randrange(1, 12)) for _ in range(r.randrange(0, 6))
                    ]
                    rec = [SimpleNamespace(cycles=v) for v in vals]
                    derived[fld] = _derive(rec)
                else:
                    derived[fld] = {
                        s: r.choice((None, r.randrange(-50, 50), r.random() * 1e3, True))
                        for s in ("count", "min", "max", "avg", "rms")
                        if r.random() < 0.8
                    }
        witness = None
        if r.random() < 0.5:
            frames = {k: 0 for k in _FRAME_FIELDS}
            roll = r.random()
            if roll < 0.3:  # one frame counter alone: each is frame evidence by itself
                frames[r.choice(_FRAME_FIELDS)] = r.randrange(1, 4)
            elif roll < 0.6:
                frames = {k: r.randrange(0, 3) for k in _FRAME_FIELDS}
            witness = TelemetryIntegrity(
                accepted=r.choice((0, 3, 10**6)),
                rejected=r.randrange(0, 5),
                dropped=r.randrange(0, 5),
                **frames,
            )
        lines.append(_line(snap, channel, sens, witness, derived))
        text = to_prometheus(
            snap, channel=channel, derived=derived, sensitivity=sens, witness=witness
        )
        want.append("ok " + text.encode().hex())
        # the same snapshot as a Redfish MetricReport (N13), under the oracle's defaults or the caller's words
        rid, ts = r.choice(
            (("BCIRTelemetry", None), ("r\u00e9port/1", "2026-12-01T00:00:00Z"), ('q"\\', "t"))
        )
        lines.append(
            f"redfish {_hex(rid)} {_hex(ts or '1970-01-01T00:00:00Z')} "
            + _line(snap, channel, None, None)
        )
        report = to_redfish_metric_report(snap, report_id=rid, timestamp=ts)
        want.append("ok " + json.dumps(report, separators=(",", ":")).encode().hex())
        # the same snapshot pushed: N13's OTLP payload
        lines.append(_line(snap, channel, sens, witness, derived, otlp=True))
        body = otlp_to_json(
            snap, channel=channel, derived=derived, sensitivity=sens, witness=witness
        )
        want.append("ok " + body.hex())
    # derived fields whose names a label value escapes, and DEL, which JSON's ASCII escaping writes as \u007f (a
    # draw of its own, so the corpus above and below stays as it was)
    rr = random.Random(seed + 1)
    for fld, channel in (('f"x', "d\x7fl"), ("b\\s", "host"), ("n\nl", "\x7f"), ("d\x7fl", "a\\b")):
        snap = _snapshot(rr)
        derived = {
            fld: _derive([SimpleNamespace(cycles=v) for v in (1, 2, 30)]),
            "plain": {"count": 1},
        }
        lines.append(_line(snap, channel, None, None, derived))
        want.append("ok " + to_prometheus(snap, channel=channel, derived=derived).encode().hex())
        lines.append(_line(snap, channel, None, None, derived, otlp=True))
        want.append("ok " + otlp_to_json(snap, channel=channel, derived=derived).hex())
    # repr(float) over the double's families, and derive_field_metrics over batches
    for bits in _float_bits(r):
        lines.append(f"float {bits:016x}")
        want.append(repr(struct.unpack("<d", struct.pack("<Q", bits))[0]))
    # the RMS's halfway ties (sqrt 0.5, 1.5, 2.5: round half to even), then random batches across int64
    batches = [[1, 0, 0, 0], [3, 0, 0, 0], [5, 0, 0, 0], [2**63 - 1], [2**63 - 1] * 3]
    for _ in range(400):
        top = r.choice((1, 100, 10**6, 2**31, 2**62, 2**63 - 1))
        vals = [r.randrange(0, top + 1) for _ in range(r.choice((0, 1, 2, 3, 7, 64, 1000, 4096)))]
        if vals and r.random() < 0.2:
            vals = [top] * len(vals)
        batches.append(vals)
    for vals in batches:
        fm = _derive([SimpleNamespace(cycles=v) for v in vals])
        stats = fm.as_dict()
        present = sum(
            1 << i
            for i, s in enumerate(("count", "min", "max", "avg", "rms"))
            if stats[s] is not None
        )
        lines.append("derive " + " ".join(map(str, [len(vals), *vals])))
        if (
            stats["rms"] is not None and stats["rms"] > 2**63 - 1
        ):  # an RMS rounded up past int64: C refuses it
            want.append("derive ERR 5")
            continue
        want.append(
            f"derive {present} "
            + " ".join(
                "-" if stats[s] is None else str(stats[s])
                for s in ("count", "min", "max", "avg", "rms")
            )
        )
    return lines, want


def _derive(records):
    return derive_field_metrics(records, "cycles")


def _float_bits(r: random.Random) -> list:
    out = [r.getrandbits(64) for _ in range(20000)]
    for e in range(-1080, 1030, 3):
        for m in (1.0, 1.5, 0.1, 9.999999999999999, 1.25):
            try:
                out.append(struct.unpack("<Q", struct.pack("<d", m * 2.0**e))[0])
            except OverflowError:
                pass
    for k in range(-330, 310, 2):
        for d in ("1", "5", "17976931348623157", "25"):
            try:
                out.append(struct.unpack("<Q", struct.pack("<d", float(f"{d}e{k}")))[0])
            except OverflowError:
                pass
    out += list(range(0, 64)) + [
        1 << 63,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF8000000000001,
    ]
    out += [
        struct.unpack("<Q", struct.pack("<d", 1801514316094494.25))[0]
    ]  # a halfway tie: the even digit
    return out


def check_driver(exe: str) -> dict:
    """`test_prom FILE` == the oracle over every snapshot; what the corpus reached. The one comparison the test and
    the gate's `prom` section run."""
    lines, want = requests()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "requests")
        with open(path, "w", encoding="ascii") as f:
            f.write("".join(line + "\n" for line in lines))
        try:
            ran = subprocess.run([exe, path], capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AssertionError(f"test_prom did not run: {exc}") from exc
    assert ran.returncode == 0, ran.stdout[-2000:] + ran.stderr[-2000:]
    got = ran.stdout.splitlines()
    assert len(got) == len(want) == len(lines), (len(got), len(want), len(lines))
    for line, w, g in zip(lines, want, got):
        if g != w:
            if not line.startswith("prom"):
                raise AssertionError((line[:300], w, g))
            wt = bytes.fromhex(w[3:]).decode() if w.startswith("ok ") else w
            gt = bytes.fromhex(g[3:]).decode() if g.startswith("ok ") else g
            raise AssertionError((line[:300], wt[:2000], gt[:2000]))
    seen = {
        "snapshots": sum(line.startswith("prom") for line in lines),
        "series": 0,
        "absent": 0,
        "counters": 0,
        "witnesses": 0,
        "frames": 0,
        "octets": 0,
    }
    seen["floats"] = sum(line.startswith("float ") for line in lines)
    seen["otlp"] = sum(line.startswith("otlp ") for line in lines)
    seen["redfish"] = sum(line.startswith("redfish ") for line in lines)
    seen["derived_batches"] = sum(line.startswith("derive ") for line in lines)
    for w in (w for line, w in zip(lines, want) if line.startswith("prom")):
        text = bytes.fromhex(w[3:]).decode()
        seen["octets"] += len(text)
        seen["series"] += text.count("\nbcir_signal_up{")
        seen["absent"] += sum(
            1
            for row in text.splitlines()
            if row.startswith("bcir_signal_up{") and row.endswith(" 0")
        )
        seen["counters"] += sum(
            1 for row in text.splitlines() if row.startswith("# TYPE ") and row.endswith(" counter")
        )
        seen["witnesses"] += "bcir_telemetry_blind" in text
        seen["frames"] += "bcir_telemetry_frame_monotonic" in text
    return seen


# --- the out-of-band read: `parse_redfish_metric_report` over JSON octets ----------------------------------------

_PROVENANCES = ("measured", "modeled", "simulated")


def _redfish_tables() -> tuple[list[str], list[str], list[str]]:
    """The read's tables: the default registry's definitions by name, Unit.ALL but `none` (-1 is none), DIMS."""
    known = sorted(p.definition.name for p in default_registry().providers())
    units = sorted(Unit.ALL - {Unit.NONE})
    return known, units, list(DIMS)


def _redfish_numbers(rng: random.Random) -> str:
    """A MetricValue: a JSON number token or a string, of every shape the grammar admits and many it does not."""
    shapes = [
        lambda: str(rng.randint(-(1 << 70), 1 << 70)),
        lambda: str(rng.randint(-999, 999)),
        lambda: f"{rng.choice(['', '-'])}{rng.randint(0, 9999)}.{rng.randint(0, 999999):06d}",
        lambda: f"{rng.randint(1, 9)}.{rng.randint(0, 10**15)}e{rng.randint(-340, 320)}",
        lambda: f"{rng.randint(1, 99999)}e{rng.choice(['', '+', '-'])}{rng.randint(0, 400)}",
        lambda: repr(rng.uniform(-1e6, 1e6)),
        lambda: repr(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]),
        lambda: rng.choice(
            [
                "0",
                "-0",
                "-0.0",
                "0e0",
                "1e-400",
                "2.4703282292062328e-324",
                "4.9406564584124654e-324",
                "1.7976931348623157e308",
                "1.7976931348623159e308",
                "9007199254740993",
                "9007199254740993.0",
                "9223372036854775807",
                "9223372036854775808",
                "-9223372036854775808",
                "0.1",
                "1E2",
            ]
        ),
    ]
    text = rng.choice(shapes)()
    if rng.random() < 0.55:  # a string: sometimes padded, sometimes spelled no number at all
        if rng.random() < 0.3:
            text = rng.choice(
                [
                    "1_000",
                    "\u0663",
                    "+5",
                    "007",
                    "0x10",
                    "infinity",
                    "NaN",
                    "1.",
                    ".5",
                    "\u00a012",
                    "1e",
                    "",
                    "-",
                    " ",
                    "inf",
                    "12 34",
                    "1.0e+",
                    "--1",
                ]
            )
        pad = rng.choice(["", "", " ", "\t", "\n ", "\r"])
        return json.dumps(pad + text + pad[::-1])
    if (
        not text
        or not (text[0].isdigit() or text[0] == "-")
        or text in ("inf", "-inf", "nan")
        or "n" in text
    ):
        return "0"
    return text


def redfish_reports(seed: int = 61, count: int = 500) -> list[bytes]:
    """Reports to read: entries of every value, name and Oem shape, among documents the reader refuses."""
    rng = random.Random(seed)
    known, units, _ = _redfish_tables()

    def anything(depth=0):
        r = rng.random()
        if depth < 2 and r < 0.15:
            return "[" + ",".join(anything(depth + 1) for _ in range(rng.randint(0, 2))) + "]"
        if depth < 2 and r < 0.25:
            return (
                "{"
                + ",".join(f'"k{j}":{anything(depth + 1)}' for j in range(rng.randint(0, 2)))
                + "}"
            )
        return rng.choice(
            ["null", "true", "false", "0", "0.0", "1", '""', '"x"', "1e-400", "-0", "[]", "{}"]
        )

    def name():
        r = rng.random()
        if r < 0.3:
            return json.dumps(rng.choice(known))
        if r < 0.45:
            return json.dumps("n\u00e9\u263a" + str(rng.randint(0, 9)))  # non-ASCII, escaped
        if r < 0.5:
            return json.dumps("x" * rng.choice([1024, 1025, 1023]))
        if r < 0.55:
            return '"esc\\n\\"q\\u00e9"'
        if r < 0.7:
            return anything()
        return json.dumps(f"m.{rng.randint(0, 50)}")

    def entry():
        members = []
        if rng.random() < 0.95:
            members.append(
                f'"MetricValue":{_redfish_numbers(rng) if rng.random() < 0.85 else anything()}'
            )
        if rng.random() < 0.6:
            members.append(f'"MetricProperty":{name()}')
        if rng.random() < 0.8:
            members.append(f'"MetricId":{name()}')
        if rng.random() < 0.6:
            bcir = []
            provenances = [json.dumps(p) for p in _PROVENANCES] + ['"bogus"', "1", "null"]
            unit_texts = [json.dumps(u) for u in units] + ['"none"', '"furlongs"', "2"]
            dim_texts = [json.dumps(d) for d in DIMS] + ['"nope"', "[]"]
            if rng.random() < 0.7:
                bcir.append('"Provenance":' + rng.choice(provenances))
            if rng.random() < 0.7:
                bcir.append('"Unit":' + rng.choice(unit_texts))
            if rng.random() < 0.7:
                bcir.append('"CostDim":' + rng.choice(dim_texts))
            inner = "{" + ",".join(bcir) + "}" if rng.random() < 0.9 else anything()
            members.append(
                f'"Oem":{{"BCIR":{inner}}}' if rng.random() < 0.9 else f'"Oem":{anything()}'
            )
        if rng.random() < 0.2:
            members.append(f'"Extra":{anything()}')
        rng.shuffle(members)
        return "{" + ",".join(members) + "}" if rng.random() < 0.95 else anything()

    out = []
    for _ in range(count):
        entries = ",".join(entry() for _ in range(rng.randint(0, 6)))
        doc = f'{{"@odata.type":"#MetricReport.v1_4_2.MetricReport","Id":"r","MetricValues":[{entries}]}}'
        r = rng.random()
        if r < 0.04:
            doc = doc[:-1] + ',"MetricValues":[]}'  # a member twice
        elif r < 0.07:
            doc = doc.replace('"Id":"r"', '"Id":' + "[" * 17 + "]" * 17)  # past the reader's depth
        elif r < 0.09:
            doc = doc.replace('"Id":"r"', '"Id":"\\ud800"')  # an escaped lone surrogate
        elif r < 0.11:
            doc = doc.replace('"Id":"r"', '"Id":NaN')
        elif r < 0.13:
            doc = rng.choice(
                ['[{"MetricValues":[]}]', '"MetricValues"', "17", "null", '{"MetricValues":{}}']
            )
        elif r < 0.15:
            doc = doc.replace('"Id":"r"', '"Id":' + "1" * 41)  # past the reader's integer digits
        raw = doc.encode("utf-8")
        if r > 0.985:
            raw = raw.replace(b'"r"', b'"\xff"')  # not UTF-8
        out.append(raw)
    return out


def _redfish_want(raw: bytes) -> str:
    """The driver's answer for `raw`, from the oracle."""
    known, units, dims = _redfish_tables()
    try:
        readings = parse_redfish_metric_report(raw)
    except ValueError:
        return "redread ERR 6"
    parts = []
    for r in readings:
        if isinstance(r.value, float):
            value = "f" + struct.pack(">d", r.value).hex()
        else:
            value = f"i{r.value}"
        k = known.index(r.name) if _definition_only_labels(r.name) is not None else -1
        unit = units.index(r.definition.unit) if k < 0 and r.definition.unit != Unit.NONE else -1
        dim = (
            dims.index(r.definition.cost_dim) if k < 0 and r.definition.cost_dim is not None else -1
        )
        parts.append(
            f"{r.name.encode('utf-8').hex()},{value},{_PROVENANCES.index(r.provenance)},{k},{unit},{dim}"
        )
    return f"redread {len(readings)}" + "".join(" " + p for p in parts)


def check_redfish_read(exe: str, seed: int = 61, count: int = 500) -> dict:
    """`test_prom FILE`'s Redfish read == `parse_redfish_metric_report` over `redfish_reports`."""
    known, units, dims = _redfish_tables()
    tables = [f"redtable {tag}" + "".join(" " + t.encode().hex() for t in table) for tag, table in
              (("K", known), ("U", units), ("D", dims))]  # fmt: skip
    reports = redfish_reports(seed, count)
    lines = tables + [f"redread {raw.hex() or '-'}" for raw in reports]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "requests")
        with open(path, "w", encoding="ascii") as f:
            f.write("".join(line + "\n" for line in lines))
        ran = subprocess.run([exe, path], capture_output=True, text=True, timeout=600)
    assert ran.returncode == 0, ran.stdout[-2000:] + ran.stderr[-2000:]
    got = ran.stdout.splitlines()
    assert len(got) == len(reports), (len(got), len(reports))
    seen = {"reports": len(reports), "refused": 0, "readings": 0, "floats": 0, "known": 0}
    for raw, g in zip(reports, got):
        w = _redfish_want(raw)
        if g != w:
            # compare reading by reading where the known definition makes Oem's unit and dimension moot
            gw, ww = g.split(" "), w.split(" ")
            same = len(gw) == len(ww) and gw[:2] == ww[:2]
            for a, b in zip(gw[2:], ww[2:]):
                fa, fb = a.split(","), b.split(",")
                same = same and fa[:4] == fb[:4] and (fa[3] != "-1" or fa[4:] == fb[4:])
            assert same, (raw[:600], w[:600], g[:600])
        if w.startswith("redread ERR"):
            seen["refused"] += 1
            continue
        fields = w.split(" ")[2:]
        seen["readings"] += len(fields)
        seen["floats"] += sum(",f" in f for f in fields)
        seen["known"] += sum(f.split(",")[3] != "-1" for f in fields)
    return seen


def _build(tmp: str) -> str | None:
    from bcir.tests.run_all import _is_source_checkout

    if _CC is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_prom" + (".exe" if os.name == "nt" else ""))
    argv = [_CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", _C]
    sources = ("test_prom.c", "bcir_prom.c", "bcir_redfish.c", "bcir_jer.c", "bcir_runtime.c")
    argv += [os.path.join(_C, s) for s in sources] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_prom did not build: {exc}") from exc
    assert built.returncode == 0, built.stderr[-3000:]
    return exe


def test_the_c_twin_exposes_as_the_oracle_does():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        seen = check_driver(exe)
        # not vacuous: series that read and that did not, counters, the witness with and without frames
        assert seen["series"] > 1000 and seen["absent"] > 200 and seen["counters"] > 300, seen
        assert seen["witnesses"] > 100 and 50 < seen["frames"] < seen["witnesses"], seen


def test_the_c_twin_reads_a_redfish_report_as_the_oracle_does():
    """`bcir_prom_redfish_read` == `parse_redfish_metric_report`: the readings kept and skipped, each value an int
    or the same double bit for bit, the name, the provenance and the definition known or synthesized from Oem.BCIR,
    and every document refused alike -- through the one bounded reader both rails share."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        seen = check_redfish_read(exe)
        assert (
            seen["refused"] >= 40
            and seen["readings"] >= 500
            and seen["floats"] >= 150
            and seen["known"] >= 60
        ), seen


def test_the_c_twin_holds_its_contracts():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        ran = subprocess.run([exe], capture_output=True, text=True, timeout=300)
        assert ran.returncode == 0 and ran.stdout.strip() == "test_prom: OK", (
            ran.stdout + ran.stderr
        )
