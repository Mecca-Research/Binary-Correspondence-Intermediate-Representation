"""IF-10: the minimal compiled JSON format -- H1 and H4's machinery and their record.

`bcir/compare/jsonfmt.py` gives a JSON value one normal spelling, compiles it to the schemaless
`JsonValue` and its canonical OER, and serializes it as JCS (RFC 8785) for H4's comparison;
`tools/compare/jsonfmt.py` measures the corpora and writes the record. These tests hold:
- each normalization rule;
- ECMAScript's number spellings and JCS's strings and member order;
- the canonical form's round trip and its indifference to member order;
- H4's census on a small corpus;
- that every H1 form carries the same values, and where UPER's octets go against CBOR's;
- H1's and H4's verdict rules;
- that the committed record is the tool's own output.
"""

from __future__ import annotations

import os
import sys

from bcir.compare import jsonfmt as J

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TOOLS = os.path.join(_ROOT, "tools", "compare")
_RECORD = os.path.join(_ROOT, "docs", "research", "BCIR_IF10_COMPILED_JSON_2026-12-20.md")


def _tool():
    if not os.path.isfile(os.path.join(_TOOLS, "jsonfmt.py")):
        return None
    if _TOOLS not in sys.path:
        sys.path.insert(0, _TOOLS)
    import importlib

    return importlib.import_module("jsonfmt")


def _refused(text: str) -> bool:
    try:
        J.parse(text)
    except J.JsonFormatError:
        return True
    return False


def test_a_json_value_has_one_normal_spelling():
    """A number is a double: integral values within 2**53 are ints (`1.0`, `1e0`, `-0` included),
    others floats, and an integer past 2**53 the double nearest it. A duplicate key, a lone
    surrogate and a non-finite number have no single JSON value and are refused."""
    assert J.parse("[1, 1.0, 1e0, 10E-1, -0, 0.0, -0.0]") == [1, 1, 1, 1, 0, 0, 0]
    assert all(type(x) is int for x in J.parse("[1.0, -0, 2e3]"))
    assert J.parse("9007199254740993") == J.parse("9007199254740992") == 9007199254740992.0
    assert type(J.parse("9007199254740991")) is int and type(J.parse("9007199254740992")) is float
    assert J.parse('{"a": 1, "b": [true, null, "x"]}') == {"a": 1, "b": [True, None, "x"]}
    assert _refused('{"a": 1, "a": 2}')
    assert _refused('["\\ud800"]')
    assert _refused("[1e400]")


def test_jcs_numbers_are_ecmascripts():
    """RFC 8785 3.2.2.3: ECMAScript's Number serialization, at its plain/exponent boundaries."""
    table = {
        0.0: "0", 5e-324: "5e-324", -5e-324: "-5e-324",
        1.7976931348623157e308: "1.7976931348623157e+308", 9007199254740992.0: "9007199254740992",
        295147905179352825856.0: "295147905179352830000", 1e23: "1e+23", 1e21: "1e+21",
        1e20: "100000000000000000000", 0.000001: "0.000001", 1e-7: "1e-7", 4.5: "4.5",
        0.002: "0.002", 333333333.3333333: "333333333.3333333", -1.5e-9: "-1.5e-9", 100: "100",
    }  # fmt: skip
    got = {x: J.jcs_number(x) for x in table}
    assert got == table, {x: (got[x], w) for x, w in table.items() if got[x] != w}
    assert J.jcs_number(-0.0) == "0"  # 3.2.2.3: minus zero serializes as 0


def test_jcs_strings_and_member_order():
    """RFC 8785 3.2.2.2's escapes and no others, and members in their keys' UTF-16 order: U+1F600
    (a surrogate pair, D83D...) before U+E000, the reverse of their UTF-8 order."""
    value = {"\ue000": 1, "\U0001f600": 2, "b": '"\\\b\f\n\r\t\x01/\u2028', "a": []}
    assert (
        J.jcs(value)
        == '{"a":[],"b":"\\"\\\\\\b\\f\\n\\r\\t\\u0001/\u2028","\U0001f600":2,"\ue000":1}'
    )


def test_the_canonical_form_round_trips_and_ignores_member_order():
    """`canonical` is one octet string per value: shuffled members give the same octets, and the
    octets decode back to the value. Unequal values -- 1 and 1.0000000000000002, "e\u0301" and
    "\u00e9", [] and {} -- give different octets."""
    kinds = J.types()
    a = J.parse('{"x": [1, 2.5, "s", null, false], "y": {"k": -7}, "\ue000": 0}')
    b = J.parse('{"\\ue000": 0e3, "y": {"k": -7.0}, "x": [1.0, 25E-1, "\\u0073", null, false]}')
    assert J.canonical(a, kinds) == J.canonical(b, kinds)
    assert J.decode(J.canonical(a, kinds), kinds) == a
    pairs = [(1, 1.0000000000000002), ("e\u0301", "\u00e9"), ([], {}), (None, False), (0, "0")]
    for x, y in pairs:
        assert J.canonical(J.normalize(x), kinds) != J.canonical(J.normalize(y), kinds), (x, y)


def test_canonical_identity_holds_over_an_adversarial_corpus():
    """H4 on a small corpus: every value's respelled texts reach one digest, digests and JCS forms
    partition the values alike, and every canonical form decodes back."""
    census = J.identity_census(7, 300, 5)
    assert census["failures"] == [], census["failures"][:5]
    assert census["values"] == 300 and census["texts"] == 1500
    assert census["digests"] == census["jcs"] > 50, census


def test_every_h1_form_carries_the_same_values():
    """H1's sizes are the same work: each form's octets decode back to the one normalized value."""
    from bcir.asn1 import per
    from bcir.formats import cbor, msgpack

    kinds = J.types()
    value = J.parse(
        '{"n": [0, -1, 300, 4294967296, 0.5, -1e300], "s": "\u00e9\U0001f600", "o": {}}'
    )
    assert J.decode(J.canonical(value, kinds), kinds) == value
    assert (
        J.from_asn1(
            per.decode_per(per.encode_per(kinds["JsonValue"], J.to_asn1(value)), kinds["JsonValue"])
        )
        == value
    )
    assert J.normalize(J.plain(cbor.decode(cbor.encode(value, deterministic=True)))) == value
    assert J.normalize(J.plain(msgpack.unpack(msgpack.pack(value)))) == value
    # A map JSON's object cannot carry is refused, never folded into one.
    for item in (cbor.CborMap(((1, 2),)), msgpack.MsgMap((("a", 1), ("a", 2)))):
        try:
            J.plain(item)
        except J.JsonFormatError:
            continue
        raise AssertionError(f"{item!r} read back as a JSON object")
    # A form whose octets do not decode back to the value is no H1 row, and the sizes refuse it.
    real = cbor.encode
    cbor.encode = lambda item, deterministic=False: real(None, deterministic=deterministic)
    try:
        J.sizes(value, kinds)
    except J.JsonFormatError as exc:
        assert "cbor" in str(exc), exc
    else:
        raise AssertionError("a form that lost its value was measured")
    finally:
        cbor.encode = real
    sizes = J.sizes(value, kinds)
    assert set(sizes) == {"json", "cbor", "msgpack", "coer", "uper"} and all(
        v > 0 for v in sizes.values()
    )


def test_the_attribution_of_uper_against_cbor_is_exact():
    """`uper_over_cbor` accounts for every bit: over each kind's boundaries -- integers at their
    two's-complement octet edges, CBOR's head at 24, PER's length determinant at 128, 16K and its
    64K fragments, REALs of each width -- CBOR's octets plus the attribution, padded once, are
    UPER's. An attribution that does not sum is refused."""
    from bcir.formats import cbor

    kinds = J.types()
    values = [
        0, 23, 24, 127, 128, -128, -129, 255, 256, 65536, J.SAFE, -J.SAFE, None, True, False,
        0.5, -1e300, 5e-324, 1.5, "", "a" * 23, "a" * 24, "\u00e9" * 64, [], [0] * 23, [0] * 24,
        [None] * 128, [None] * 16384, [None] * 65536 + [None] * 3, "x" * 49152, {"k" * 200: {}},
        {"a": [1, 2.5, "s"], "b": {"c": None}},
    ]  # fmt: skip
    for x in values:
        value = J.normalize(x)
        sizes = J.sizes(value, kinds)
        bits = J.uper_over_cbor(value)
        assert (8 * sizes["cbor"] + sum(bits.values()) + 7) // 8 == sizes["uper"], repr(x)[:40]
        assert sizes["cbor"] == len(cbor.encode(value, deterministic=True))
        J.attribution(value, sizes)
        try:
            J.attribution(value, {**sizes, "uper": sizes["uper"] + 1})
        except J.JsonFormatError:
            continue
        raise AssertionError(f"an attribution off by an octet passed for {repr(x)[:40]}")


def test_h1s_rule_needs_two_of_three_corpora():
    tool = _tool()
    if tool is None:
        return
    row = {"cbor": 100, "msgpack": 100, "coer": 120, "uper": 99}
    lose = {"cbor": 100, "msgpack": 100, "coer": 120, "uper": 100}  # equal is not smaller
    assert tool.verdict1({"a": row, "b": lose, "c": lose}) == ("STOP", 1)
    assert tool.verdict1({"a": row, "b": row, "c": lose}) == ("GO", 2)


def test_h4s_rule_needs_values_no_failure_and_jcss_partition():
    tool = _tool()
    if tool is None:
        return
    good = {"values": 10, "failures": [], "digests": 6, "jcs": 6}
    assert tool.verdict4(good) == "GO"
    assert tool.verdict4({**good, "failures": [("x", "y")]}) == "STOP"
    assert tool.verdict4({**good, "jcs": 7}) == "STOP"  # digests that JCS would split or merge
    # A census of no values examined nothing, and H4 is no GO on it.
    census, verdict = tool.h4(0)
    assert census["values"] == 0 and verdict == "STOP"


def test_a_corpus_off_its_pin_is_refused_and_none_is_vacuous():
    import tempfile

    tool = _tool()
    if tool is None:
        return
    with tempfile.TemporaryDirectory() as work:
        assert tool.main(["--work", work]) == 1  # no corpus at all
        d = os.path.dirname(tool.corpus_path(work, "twitter"))
        os.makedirs(d)
        with open(tool.corpus_path(work, "twitter"), "w", encoding="utf-8") as fh:
            fh.write("[]")
        try:
            tool.read_corpus(work, "twitter")
            raise AssertionError("a corpus off its pin was read")
        except SystemExit as exc:
            assert "pinned" in str(exc)


def _h2_log(sizes: dict, verdict: str = "unresolved", same: bool = True) -> str:
    """A harness log's rows for the three corpora: every shown codec at `sizes`, Protocol Buffers'
    decode paired against BCIR's UPER with `verdict`."""
    tool = _tool()
    lines = []
    for ds in tool.CORPORA:
        for codec in tool.SHOWN:
            line = f"row {ds} {codec} size={sizes[codec]} same={same} ref=bcir-uper"
            if codec == "protobuf":
                line += f" decode_process=1.1[1.05,1.15] aa=[0.99,1.01] {verdict}"
            lines.append(line)
    return "\n".join(lines) + "\n"


def test_h2s_rule_and_its_rows():
    """H2 is a GO only where BCIR's best rule is smaller than Protocol Buffers, CBOR and JSON with
    zstd on two corpora and no row shows its decode slower than Protocol Buffers'; its rows are one
    size per encoding on both host classes, each of the same work, or there is no record."""
    tool = _tool()
    if tool is None:
        return
    import claims  # beside the tool, on the path `_tool` set

    sizes = dict.fromkeys(tool.SHOWN, 200) | {"bcir-uper": 90}
    texts = dict.fromkeys(tool.CORPORA, (1000, 100))
    hosts = {h: claims.parse(_h2_log(sizes)) for h in ("x86-64", "aarch64")}
    assert tool.verdict2(tool.h2(hosts, texts))[:2] == ("GO", 3)
    assert tool.verdict2(tool.h2(hosts, dict.fromkeys(tool.CORPORA, (1000, 90))))[:2] == ("STOP", 0)
    slow = {"x86-64": hosts["x86-64"], "aarch64": claims.parse(_h2_log(sizes, "comparator-faster"))}
    verdict, wins, where = tool.verdict2(tool.h2(slow, texts))
    assert (verdict, wins) == ("STOP", 3) and len(where) == 3 and all("aarch64" in w for w in where)
    noisy = {"x86-64": claims.parse(_h2_log(sizes, "invalid-aa")), "aarch64": hosts["aarch64"]}
    assert tool.verdict2(tool.h2(noisy, texts))[0] == "STOP"  # a control out of band shows nothing
    for bad in (
        {"x86-64": hosts["x86-64"], "aarch64": claims.parse(_h2_log(sizes | {"cbor": 201}))},
        {h: claims.parse(_h2_log(sizes, same=False)) for h in ("x86-64", "aarch64")},
        {"x86-64": hosts["x86-64"]},
    ):
        try:
            tool.h2(bad, texts)
        except SystemExit:
            continue
        raise AssertionError(
            "H2 measured rows that are not one size of the same work on both hosts"
        )


def test_the_committed_h2_record_is_the_tools_output():
    """The H2 record is `jsonfmt.py --h2-jobs`'s output: its tables read back give its text."""
    tool = _tool()
    path = _RECORD.replace("COMPILED_JSON", "SCHEMA_BOUND_JSON")
    if tool is None or not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    head = text.splitlines()[2]
    sources = {
        "x86-64": head.split("x86-64: ")[1].split(",")[0],
        "aarch64": head.split("aarch64: ")[1].split(";")[0],
    }
    version = text.split("its zstd is ")[1].split(" at level")[0]
    rows = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] not in tool.CORPORA:
            continue
        if len(cells) == len(tool.SHOWN) + 4:
            n = [int(c.replace(",", "")) for c in cells[1:-1]]
            rows[cells[0]] = {
                "sizes": dict(zip(tool.SHOWN, n)),
                "json": n[-2],
                "zstd": n[-1],
                "time": {},
            }
        elif len(cells) == 6:
            ratio, interval = cells[3].split(" ", 1)
            low, high = (float(x) for x in interval.strip("[]").split(", "))
            aa = tuple(float(x) for x in cells[4].strip("[]").split(", "))
            rows[cells[0]]["time"][cells[1]] = {
                "ratio": (float(ratio), low, high), "aa": aa, "verdict": cells[5], "reference": cells[2],
            }  # fmt: skip
    assert list(rows) == list(tool.CORPORA) and all(len(r["time"]) == 2 for r in rows.values())
    assert tool.record2(rows, sources, version) == text


def test_h3s_rule_needs_its_margin_on_two_corpora_and_no_lossy_case():
    tool = _tool()
    if tool is None:
        return
    h2 = {f"h2_{x}": 100 for x in tool.RULES3}

    def row(best3, lossy=0):
        return {**h2, **{f"h3_{x}": 120 for x in tool.RULES3}, "h3_uper": best3, "lossy": lossy}

    assert tool.H3_MARGIN == 0.10  # stated before the measurement; a change is a new hypothesis
    assert tool.verdict3({"a": row(90), "b": row(90), "c": row(100)}) == ("GO", 2)
    assert tool.verdict3({"a": row(90), "b": row(91), "c": row(100)}) == (
        "STOP",
        1,
    )  # 9% is not 10%
    assert tool.verdict3({"a": row(90), "b": row(90, lossy=1), "c": row(90)}) == ("STOP", 3)


def test_h3_infers_from_one_half_and_measures_the_other():
    """`measure3` on a small collection of two rings, nine points and twelve: the size inferred
    from the first half's ring is held to the second's, so one held-out size is outside it, and
    every held-out encoding decodes back."""
    tool = _tool()
    if tool is None:
        return

    def ring(n):
        return [[float(i), float(-i)] for i in range(n)]

    doc = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"name": "x"},
                      "geometry": {"type": "Polygon", "coordinates": [ring(9), ring(12)]}}],
    }  # fmt: skip
    row = tool.measure3("canada", doc)
    assert row["outside"] == 1 and row["lossy"] == 0, row
    assert all(row[f"{p}_{x}"] > 0 for p in ("h2", "h3") for x in tool.RULES3)
    # Every encoding is decoded back: a decoder that loses the value makes every one lossy.
    real = tool._codec

    def losing(rule):
        encode, _decode = real(rule)
        return encode, lambda kind, data: {}

    tool._codec = losing
    try:
        assert tool.measure3("canada", doc)["lossy"] == 2 * len(tool.RULES3)
    finally:
        tool._codec = real


def test_the_committed_h3_record_is_the_tools_output():
    """The H3 record is `jsonfmt.py --h3`'s output: its table read back gives the record's text."""
    tool = _tool()
    path = _RECORD.replace("COMPILED_JSON", "INFERRED_CONSTRAINTS")
    if tool is None or not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    keys = [f"{p}_{x}" for p in ("h2", "h3") for x in tool.RULES3]
    rows = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 11 and cells[0] in tool.CORPORA:
            sizes = [int(c.replace(",", "")) for c in cells[1:7]]
            rows[cells[0]] = {
                "constraints": int(cells[8]), "outside": int(cells[9]), "lossy": int(cells[10]),
                **dict(zip(keys, sizes)),
            }  # fmt: skip
    assert list(rows) == list(tool.CORPORA), rows
    assert all(r["lossy"] == 0 for r in rows.values())
    assert tool.record3(rows, *tool.verdict3(rows)) == text


def test_the_committed_record_is_the_tools_output():
    """The IF-10 record is `jsonfmt.py`'s output, never edited by hand: its H1 table read back and
    a fresh H4 census give the record's text exactly."""
    tool = _tool()
    if tool is None or not os.path.isfile(_RECORD):
        return
    with open(_RECORD, encoding="utf-8") as fh:
        text = fh.read()
    rows, where = {}, {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] not in tool.CORPORA:
            continue
        numbers = [int(c.split(" ")[0].replace(",", "")) for c in cells[1:]]
        if len(cells) == 7:
            rows[cells[0]] = dict(zip(tool.FORMS, numbers[:5]))
        elif len(cells) == len(J.KINDS) + 2:
            where[cells[0]] = dict(zip(J.KINDS, numbers[:-1]))
            # The attribution sums to UPER less CBOR, within the rounding of each kind's octets.
            assert abs(sum(numbers[:-1]) - numbers[-1]) <= len(J.KINDS), (cells[0], numbers)
    assert list(rows) == list(where) == list(tool.CORPORA), (rows, where)
    verdict, wins = tool.verdict1(rows)
    census, verdict4 = tool.h4()
    assert tool.record(rows, where, verdict, wins, census, verdict4) == text
