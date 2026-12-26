"""IF-15: CDDL (RFC 8610), `bcir/formats/cddl.py` (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-15).

* **The parser's language is RFC 8610's** -- on texts sampled from Appendix B's own grammar (the
  vendored ABNF corpus's `rfc8610`) and their mutations, the parser accepts a text exactly when
  ABNF-3, running that grammar, derives it. Appendix B is ambiguous (a first-match reading of it
  rejects `H''.@5.40E09`, which it derives), so this is the gate a hand parser fails.
* **Validation** -- maps matched in any order with occurrences and cuts, arrays with backtracking,
  ranges, controls, generics, sockets, unwraps, enumerations, tags and the prelude, each with
  the instance it admits and the one it refuses.
* **Refusals** -- a malformed text at its site; at compile time a duplicate rule, an undefined
  name, an unsupported control, and the literals RFC 8610's syntax admits and its meaning does not
  (`h'zz'`, `0x1.5`, `#9`, an unknown escape).

`tools/testing/faults/cddl.json` breaks each of these.
"""

from __future__ import annotations

import functools
import os
import random

from bcir.formats import cbor as B
from bcir.formats import cddl as D
from bcir.frontends.abnf import corpus as AC
from bcir.frontends.abnf import recognize as RC
from bcir.frontends.abnf import sample as S

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"


@functools.lru_cache(maxsize=1)
def _abnf():
    g = AC.compose(AC.load_vendored(), AC.load_manifest(), "rfc8610")
    return g, RC.Compiled(g, "cddl", "utf-8")


def _mine(text: str) -> bool:
    try:
        D.parse(text)
        return True
    except D.CddlError:
        return False


def test_the_parser_accepts_exactly_what_rfc_8610s_grammar_derives():
    g, compiled = _abnf()
    rng = random.Random(8610)
    words = []
    while len(words) < (600 if _THOROUGH else 160):
        w = S.sample(g, "cddl", rng, longest=120, utf8=True)
        if w is not None:
            words.append(w)
    alphabet = bytes(
        sorted(set(b"".join(words)) | set(b" \n\t;=/()[]{}<>,:*?+^#~&.\"'0123456789abhxpe-"))
    )
    cases = list(words) + [S.mutate(w, rng, alphabet) for w in words for _ in range(2)]
    checked = accepted = 0
    for w in cases:
        try:
            text = w.decode("utf-8")
        except UnicodeDecodeError:
            continue
        r = compiled.recognize(w, limits=RC.Limits(steps=2_000_000))
        if r.status == RC.Status.LIMIT:
            continue
        assert r.accepted == _mine(text), (text, r.status)
        checked += 1
        accepted += r.accepted
    assert checked > len(words) and 0 < accepted < checked


def test_the_first_match_trap_is_derived_and_parsed():
    _, compiled = _abnf()
    for text in (
        "@ /= G@<H''.@5.40E09>\n",  # the control is .@5, then the number 40E09
        "a = [1 e5]\n",  # two entries, or one: either way the text is CDDL
        "a = 0X1F / 0B101 / 1E3\n",  # 0x, 0b and e are case-insensitive strings in the ABNF
        "a = { b: int c: tstr }\n",  # entries need no comma (optcom = S ["," S])
    ):
        assert compiled.recognize(text.encode()).accepted, text
        assert _mine(text), text
    for text in ("a = int\t\n", "a = 1 ; no line end", "a\t= int\n"):  # tab is no CDDL white space
        assert not compiled.recognize(text.encode()).accepted, text
        assert not _mine(text), text


CASES = (
    (
        "person = { name: tstr, age: uint }",
        None,
        [
            (B.CborMap.of({"name": "a", "age": 3}), True),
            (B.CborMap.of({"age": 3, "name": "a"}), True),
            (B.CborMap.of({"name": "a"}), False),
            (B.CborMap.of({"name": "a", "age": -1}), False),
            (B.CborMap.of({"name": "a", "age": 3, "x": 1}), False),
        ],
    ),
    ("a = [* int, tstr]", None, [([1, 2, "x"], True), (["x"], True), ([1, 2], False)]),
    ("a = [* int, int]", None, [([1, 2], True), ([1], True), ([], False)]),
    ("port = 1..65535", None, [(80, True), (0, False), (65536, False), (80.0, False)]),
    ("r = 0.0...1.0", None, [(0.5, True), (1.0, False), (0, False)]),
    (
        "msg = { ? opt: bool, * tstr => int }",
        None,
        [(B.CborMap.of({"opt": True, "a": 1, "b": 2}), True), (B.CborMap.of({"a": "x"}), False)],
    ),
    ("a = bstr .size 4", None, [(b"1234", True), (b"123", False)]),
    ("a = uint .size 1", None, [(255, True), (256, False)]),
    ('a = tstr .regexp "[a-z]+"', None, [("abc", True), ("ab1", False)]),
    ("a = uint .bits flags\nflags = &( r: 0, w: 1 )", None, [(3, True), (4, False)]),
    ("a = int .lt 5", None, [(4, True), (5, False)]),
    ("a = int .ne 5", None, [(4, True), (5, False)]),
    ("color = &colors\ncolors = ( red: 1, green: 2 )", None, [(1, True), (3, False)]),
    ("a = [ 2*3 uint ]", None, [([1, 2], True), ([1], False), ([1, 2, 3, 4], False)]),
    ("a = [ + int ]", None, [([1], True), ([], False)]),
    ("a = #6.32(tstr)", None, [(B.Tag(32, "http://x"), True), (B.Tag(33, "x"), False)]),
    ("a = #6(int)", None, [(B.Tag(99, 1), True), (B.Tag(99, "x"), False)]),
    ("t = tdate", None, [(B.Tag(0, "2013-03-21T20:04:00Z"), True), ("2013", False)]),
    (
        "a = [ hdr, body ]\nhdr = ( 1, 2 )\nbody = tstr",
        None,
        [([1, 2, "x"], True), ([1, "x"], False)],
    ),
    ("g<t> = [* t]\na = g<int>", "a", [([1, 2], True), (["x"], False)]),
    (
        "a = { int => tstr } / [ uint ]",
        None,
        [(B.CborMap.of({1: "x"}), True), ([3], True), ([-3], False)],
    ),
    ("a = [* $s]\n$s /= int\n$s /= tstr", None, [([1, "x"], True), ([b"x"], False)]),
    (
        "a = { $$ext }\n$$ext //= ( x: int )\n$$ext //= ( y: tstr )",
        None,
        [
            (B.CborMap.of({"x": 1}), True),
            (B.CborMap.of({"y": "s"}), True),
            (B.CborMap.of({"z": 1}), False),
        ],
    ),
    ("a = float16", None, [(1.5, True), (1.1, False)]),
    ("a = bytes .cbor int", None, [(B.encode(5), True), (B.encode("x"), False)]),
    (
        'a = { "k" ^ => int, * tstr => any }',
        None,
        [(B.CborMap.of({"k": 1, "z": 2}), True), (B.CborMap.of({"k": "x"}), False)],
    ),
    ("a = biguint", None, [(1 << 70, True), (5, False)]),
    (
        'a = { ? "k" ^ => int, * tstr => any }',
        None,
        [  # the cut: "k" may not fall to the second entry
            (B.CborMap.of({"k": 1}), True),
            (B.CborMap.of({"z": 1}), True),
            (B.CborMap.of({"k": "x"}), False),
        ],
    ),
    ('a = { ? "k" => int, * tstr => any }', None, [(B.CborMap.of({"k": "x"}), True)]),
    ("a = h'01 02'", None, [(b"\x01\x02", True), (b"\x01", False)]),
    ("a = [ 0x10, 0b11, 1.5, -2 ]", None, [([16, 3, 1.5, -2], True)]),
    ("a = { b: ~c }\nc = [ int ]", None, [(B.CborMap.of({"b": 1}), False)]),
    ("a = [ ~c, tstr ]\nc = [ int, int ]", None, [([1, 2, "x"], True), ([[1, 2], "x"], False)]),
    (
        "a = null / undefined / true",
        None,
        [(None, True), (B.UNDEFINED, True), (True, True), (False, False)],
    ),
    ("a = #7.23", None, [(B.UNDEFINED, True), (None, False)]),
    (
        "a = { * int => [* int] }",
        None,
        [(B.CborMap.of({1: [1], 2: []}), True), (B.CborMap.of({1: ["x"]}), False)],
    ),
)


def test_each_construct_admits_its_instance_and_refuses_the_other():
    total = 0
    for text, root, items in CASES:
        schema = D.compile_cddl(text)
        for item, want in items:
            assert schema.validate(item, root) == want, (text, item, want)
            total += 1
    assert total >= 75


def test_each_refusal_is_named():
    for text, fragment in (
        ("a = ", "not CDDL from here"),
        ("a = { x: }", "1:9"),
        ("= int", "1:1"),
        ("a = int .foo 3", "the control .foo is not supported"),
        ("a = b", "b is referenced and defined nowhere"),
        ("a = 1\na = 2", "rule a is defined twice"),
        ("a = h'zz'", "h'' holds pairs of hex digits"),
        ("a = 0x1.5", "a fraction or exponent after a hex or binary integer"),
        ("a = #9", "major types are 0 to 7"),
        ("a = 0x1p99999", "past binary64's range"),  # found by the thorough differential (L1)
        ('a = "\\q"', "the escape \\q means nothing"),
        ("a = ~b\nb = int", "unwraps neither"),
    ):
        try:
            schema = D.compile_cddl(text)
            if "unwraps" in fragment:
                schema.validate(1)
        except D.CddlError as exc:
            assert fragment in str(exc), (text, str(exc))
            continue
        raise AssertionError(text)
    g = D.compile_cddl("g<t> = [* t]\na = g<int>")
    try:
        g.validate([1])
    except D.CddlError as exc:
        assert "is generic" in str(exc)
    else:
        raise AssertionError("a generic root")


def test_the_prelude_is_rfc_8610_appendix_d():
    schema = D.compile_cddl("x = any")
    for name in (
        "uint",
        "nint",
        "int",
        "bstr",
        "tstr",
        "tdate",
        "time",
        "number",
        "biguint",
        "bignint",
        "bigint",
        "integer",
        "decfrac",
        "bigfloat",
        "encoded-cbor",
        "uri",
        "regexp",
        "float16",
        "float32",
        "float64",
        "float",
        "bool",
        "nil",
        "null",
        "undefined",
    ):
        assert name in schema.types, name
    s = D.compile_cddl("x = [ number, integer, bool, null, bigint ]")
    assert s.validate([1.5, 1 << 80, False, None, -(1 << 80)])
    assert not s.validate([1.5, 1 << 80, False, None, 5])
