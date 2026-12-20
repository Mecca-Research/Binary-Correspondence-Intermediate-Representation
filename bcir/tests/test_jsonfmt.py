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
