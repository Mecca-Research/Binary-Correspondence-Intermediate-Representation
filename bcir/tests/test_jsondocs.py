"""IF-10 H2 and IF-9's JSON workload: the JSON corpora's contracts (`bcir.compare.jsondocs`).

A contract states what a corpus's documents are and compiles to the comparator harness's neutral
schema. These tests hold:
- that every contract compiles to shapes every comparator takes, with names each one accepts;
- that a document round-trips through its tape, over random documents of every contract;
- that a member absent and a member null stay apart;
- that a document the contract does not describe is refused, never dropped in part;
- that the harness pins the corpora and their tapes, and builds a tape only from a pinned corpus.
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile

from bcir.compare import jsondocs as D
from bcir.compare import schema as s

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_COMPARE = os.path.join(_ROOT, "tools", "compare")


def _harness():
    if not os.path.isfile(os.path.join(_COMPARE, "compare.py")):
        return None
    if _COMPARE not in sys.path:
        sys.path.insert(0, _COMPARE)
    import compare

    return compare


def _shapes(t, inside: str = "") -> list:
    """Where the neutral schema `t` holds a shape no comparator takes alike: a list in an option
    or in a list, an option in an option."""
    out = []
    if isinstance(t, s.List):
        if isinstance(t.of, (s.List, s.Opt)):
            out.append(f"{inside}: a list of {type(t.of).__name__}")
        out += _shapes(t.of, inside)
    elif isinstance(t, s.Opt):
        if isinstance(t.of, (s.List, s.Opt)):
            out.append(f"{inside}: an option of {type(t.of).__name__}")
        out += _shapes(t.of, inside)
    elif isinstance(t, s.Array):
        out += _shapes(t.of, inside)
    elif isinstance(t, s.Struct):
        for name, f in t.fields:
            out += _shapes(f, f"{t.name}.{name}")
    return out


def test_every_contract_compiles_to_shapes_every_comparator_takes():
    """A field is a snake-case identifier, an enumerant a camel-case one without an underscore
    (Cap'n Proto's rule), no list sits in an option or a list, and each struct name is one type."""
    for name, root in D.DATASETS.items():
        assert _shapes(root) == [], (name, _shapes(root))
        seen = {}
        for t in s.structs(root):
            assert seen.setdefault(t.name, t) is t, (name, t.name)
            if isinstance(t, s.Enum):
                assert all(v.isidentifier() and "_" not in v and v[0].isupper() for v in t.variants)
                continue
            for field, _f in t.fields:
                assert field.isidentifier() and field == field.lower() and field.isascii(), field
    assert D.snake("topicSubTopics") == "topic_sub_topics" and D.snake("id_str") == "id_str"
    assert D.variant("animated_gif") == "AnimatedGif" and D.variant("Point") == "Point"
    for bad in (
        lambda: D.member("x", s.STR, absent=True, null=True),
        lambda: D.neutral(D.Obj("A", (D.member("a", D.Obj("B", ())), D.member("b", D.Obj("B", (D.member("x", s.STR),)))))),
        lambda: D.neutral(D.Const("E", ("a_b", "aB"))),
        lambda: D.neutral(D.Obj("A", (D.member("aB", s.STR), D.member("a_b", s.STR)))),
    ):  # fmt: skip
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("a contract with two meanings for one name compiled")


_TEXT = ["", "a", "é", "\U0001f600", "日本語", "x" * 40, '"\\\n']


def _document(t, rng: random.Random, depth: int = 0):
    """A random document of contract type `t`: every member present, absent or null as the
    contract lets it be."""
    if isinstance(t, s.Scalar):
        if t.name == "bool":
            return rng.random() < 0.5
        if t.name in ("f32", "f64"):
            return rng.choice([0.0, -1.5, 1e300, 5e-324, rng.uniform(-180, 180)])
        low, high = s.SCALARS[t.name][1]
        return rng.choice([low, high, 0, rng.randint(low, high)])
    if isinstance(t, s.Text):
        return rng.choice(_TEXT)
    if isinstance(t, D.Const):
        return rng.choice(t.values)
    if isinstance(t, (s.List, D.Wrap)):
        of = t.of if isinstance(t, s.List) else t.of.of
        return [_document(of, rng, depth + 1) for _ in range(rng.randint(0, 3 if depth < 4 else 0))]
    if isinstance(t, D.Tuple):
        return [_document(p, rng, depth + 1) for _n, p in t.places]
    if isinstance(t, D.Map):
        keys = rng.sample(["1", "k", "é", "205705993", ""], rng.randint(0, 3))
        return {k: _document(t.of, rng, depth + 1) for k in keys}
    if isinstance(t, D.Obj):
        out = {}
        for m in t.members:
            roll = rng.random()
            if m.absent and roll < 0.3:
                continue
            out[m.key] = None if (m.null and roll < 0.3) else _document(m.type, rng, depth + 1)
        return out
    raise TypeError(t)


def test_a_document_round_trips_through_its_tape():
    """Over random documents of every contract: the value's tape reads back to the value, and the
    value is the document again -- every member, every absence and every null where it was."""
    for name, contract in D.CONTRACTS.items():
        root = D.DATASETS[name]
        rng = random.Random(name)
        for _ in range(60):
            doc = _document(contract, rng)
            text = json.dumps(doc, ensure_ascii=False).encode("utf-8")
            value = D.value(contract, D.parse(text))
            tape = s.write(root, value)
            assert s.read(root, tape) == value, name
            assert D.document(contract, s.read(root, tape)) == doc, name
            assert D.tape(name, text) == tape
    # A tape is held to carry its document back: an inverse that loses a member is refused.
    real = D.document

    def lossy(t, v):  # the collection's `type` lost on the way back
        out = real(t, v)
        return {k: x for k, x in out.items() if k != "type"} if t is D.CANADA else out

    D.document = lossy
    try:
        D.tape("canada", json.dumps(_document(D.CANADA, random.Random(1))).encode())
    except D.ContractError as exc:
        assert "carry" in str(exc), exc
    else:
        raise AssertionError("a tape that does not carry its document back was written")
    finally:
        D.document = real


def test_absent_and_null_stay_apart():
    """A member that may be absent comes back absent, one that may be null comes back null: one
    option each in the neutral schema, the contract says which it spells."""
    t = D.Obj("T", (D.member("gone", s.I32, absent=True), D.member("nil", s.STR, null=True)))
    root = D.neutral(t)
    v = D.value(t, {"nil": None})
    assert v == {"gone": None, "nil": None}
    assert D.document(t, s.read(root, s.write(root, v))) == {"nil": None}  # absent stays absent
    assert D.document(t, D.value(t, {"gone": 3, "nil": "x"})) == {"gone": 3, "nil": "x"}


def _refused(t, j) -> bool:
    try:
        D.value(t, j)
    except D.ContractError:
        return True
    return False


def test_a_document_the_contract_does_not_describe_is_refused():
    """A member the contract does not name, a missing one, a null or an absence where none is
    allowed, a value of another type, an integer past its width, a string outside a closed set, a
    fixed array of another length and a duplicate key are each refused, never dropped or bent."""
    t = D.Obj(
        "T",
        (D.member("n", s.I32), D.member("f", s.F64), D.member("s", s.STR),
         D.member("b", s.BOOL), D.member("c", D.Const("C", ("fit", "crop"))),
         D.member("p", D.Tuple("P", (("x", s.F64), ("y", s.F64)))),
         D.member("o", s.STR, absent=True), D.member("z", s.STR, null=True),
         D.member("m", D.Map("M", s.I64))),
    )  # fmt: skip
    good = {"n": 1, "f": 2, "s": "x", "b": True, "c": "fit", "p": [1, 2.5], "z": None, "m": {}}
    assert not _refused(t, good)
    assert D.value(t, good)["f"] == 2.0  # an integer spelling of a number is a binary64 value
    for change in (
        {"extra": 1}, {"n": "1"}, {"n": 1.0}, {"n": True}, {"n": 2**31}, {"f": "2"},
        {"f": 2**53 + 1}, {"s": 3}, {"b": 1}, {"c": "stretch"}, {"p": [1]}, {"p": [1, 2, 3]},
        {"z": 3}, {"m": []}, {"m": {"k": 1.5}}, {"n": None}, {"o": None},
    ):  # fmt: skip
        assert _refused(t, {**good, **change}), change
    for key in ("n", "z", "m"):  # required, and the nullable one is not absent-able
        assert _refused(t, {k: v for k, v in good.items() if k != key}), key
    try:
        D.parse(b'{"n": 1, "n": 2}')
        raise AssertionError("a duplicate key was read")
    except D.ContractError:
        pass


def test_the_harness_pins_the_corpora_and_their_tapes():
    """The harness fetches the corpora at the commit `jsondocs` pins (`pins.json`, the CI cache's
    key), pins each corpus's tape, and builds a tape only from a corpus on its pin."""
    compare = _harness()
    if compare is None:
        return
    assert compare.DOCS["repo"] == D.DATA["repo"] and compare.DOCS["commit"] == D.DATA["commit"]
    assert set(D.DATASETS) <= set(compare.TAPES) and compare.RSB_SETS == tuple(s.DATASETS)
    with tempfile.TemporaryDirectory() as work:
        corpora = os.path.join(work, "src", "simdjson-data", "jsonexamples")
        os.makedirs(corpora)
        meta = dict.fromkeys(
            ("max_id_str", "next_results", "query", "refresh_url", "since_id_str"), ""
        )
        doc = {"statuses": [], "search_metadata": {**meta, "completed_in": 0.5, "max_id": 1,
                                                   "count": 0, "since_id": 0}}  # fmt: skip
        D.tape("twitter", json.dumps(doc).encode())  # a document of the contract ...
        with open(os.path.join(corpora, "twitter.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh)  # ... but not the pinned octets
        compare.build_documents(work)
        assert os.listdir(os.path.join(work, "tapes")) == []
        problems = compare.check_tapes(os.path.join(work, "tapes"))
        assert any(p.startswith("twitter:") for p in problems), problems


def test_each_corpus_builds_its_pinned_tape():
    """Where the corpora are fetched (`BCIR_COMPARE_WORK`, else build/compare), each one's tape
    under its contract is the octets the harness pins: the contract carries the whole document,
    and a contract change that moves a tape is a deliberate re-pin."""
    compare = _harness()
    work = os.environ.get("BCIR_COMPARE_WORK", os.path.join(_ROOT, "build", "compare"))
    corpora = os.path.join(work, "src", "simdjson-data", "jsonexamples")
    if compare is None or not os.path.isdir(corpora):
        return
    for name in D.DATASETS:
        with open(os.path.join(corpora, f"{name}.json"), "rb") as fh:
            text = fh.read()
        if compare._off_pin(name, text, *D.CORPORA[name]) is not None:
            continue
        assert compare._off_pin(name, D.tape(name, text), *compare.TAPES[name]) is None, name


def _count(t, j) -> int:
    """How many array elements and keyed-object entries document `j` holds, at every depth."""
    if isinstance(t, (s.List, D.Wrap, D.Map)):
        of = t.of.of if isinstance(t, D.Wrap) else t.of
        items = list(j.values()) if isinstance(t, D.Map) else j
        return len(items) + sum(_count(of, x) for x in items)
    if isinstance(t, D.Obj):
        return sum(_count(m.type, j[m.key]) for m in t.members if j.get(m.key) is not None)
    return 0


def test_h3s_halves_part_every_element_and_stay_documents():
    """`halves` gives two documents of the contract, each array's and keyed object's elements
    alternating between them, and a single element split in turn, so no element is in both and
    none is lost (one element's own container counts once in each half)."""
    for name, contract in D.CONTRACTS.items():
        rng = random.Random(f"halves-{name}")
        for _ in range(30):
            doc = _document(contract, rng)
            one, two = D.halves(contract, doc)
            D.value(contract, one), D.value(contract, two)  # each a document of the contract
            assert _count(contract, one) + _count(contract, two) >= _count(contract, doc)
    t = D.Obj("T", (D.member("xs", s.List(s.I32)), D.member("w", D.Wrap("W", "p", s.List(s.I32)))))
    assert D.halves(t, {"xs": [1, 2, 3, 4, 5], "w": [7]}) == (
        {"xs": [1, 3, 5], "w": [7]},
        {"xs": [2, 4], "w": [7]},
    )


def test_h3s_inferred_ranges_go_behind_extension_markers():
    """`infer` proposes each integer field's range and each list's size from what it is shown;
    `outside` counts what falls beyond them; and `idl.asn1` puts each behind an extension marker,
    so a value outside still encodes and decodes back on every rule -- the encoder is the checker.
    Without a refinement the module is the comparators' own."""
    from bcir.asn1 import per
    from bcir.asn1.oer import decode_oer, encode_oer
    from bcir.compare import idl
    from bcir.frontends.asn1 import compile_module

    t = D.Obj(
        "R", (D.member("n", s.I64), D.member("xs", s.List(s.I32)), D.member("o", s.I32, null=True))
    )
    root = D.neutral(t)
    seen = D.value(t, {"n": 5, "xs": [10, 20], "o": None})
    refine = D.infer(root, seen)
    assert refine == {
        ("R", "n"): (5, 5),
        ("R", "xs", "size"): (2, 2),
        ("R", "xs", "item"): (10, 20),
    }
    held = D.value(t, {"n": 9, "xs": [15, 99, 1], "o": 3})
    assert D.outside(root, held, refine) == 4  # n, the size, 99 and 1; o was never seen
    text = idl.asn1("M", root, refine)
    assert (
        "INTEGER (5..5, ...)" in text
        and "SIZE (2..2, ...)" in text
        and "INTEGER (10..20, ...)" in text
    )
    assert idl.asn1("M", root, {}) == idl.asn1("M", root)
    kind = compile_module(text, "m.asn1").module.types["R"]
    want = idl.asn1_value(root, held)
    assert decode_oer(kind, encode_oer(kind, want)) == want
    for variant in per.PerVariant:
        assert (
            per.decode_per(per.encode_per(kind, want, variant=variant), kind, variant=variant)
            == want
        )
