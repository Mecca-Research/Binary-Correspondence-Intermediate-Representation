"""IF-15: CDDL (RFC 8610), `bcir/formats/cddl.py` (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-15).

* **The reader takes what RFC 9682's grammar has by first match.** `cddl_reference.FirstMatch` reads a text by the
  ABNF of the RFC itself (the vendored ABNF corpus's `rfc9682`) as a parsing expression grammar reads it, and the
  reader takes a text exactly when it does: over samples of that grammar and of RFC 8610's older one, and what two
  or three changed octets make of each. Whatever is taken, ABNF-3's recognizer derives too.
* **Validation** is held to RFC 8610 twice. `cddl_rules.RULES` has what the text says of data items, a
  clause to each row: maps in any order, cuts, occurrences and choices as a parsing expression grammar
  takes them, ranges, controls, generics, sockets, unwraps, enumerations, tags and the prelude, each with
  items that it admits and items that it refuses. And on random groups, whose entries overlap, the
  validator gives the verdicts of `cddl_reference`, which matches groups by plain recursion.
* **Refusals** -- a malformed text at its site; when it is compiled, a duplicate rule, an undefined name,
  an unsupported control, and the literals that CDDL's syntax admits and its meaning does not
  (`h'zz'`, `0x1.5`, `1e400`, `#9`); when an item is validated, what nests too deeply
  and what could be matched in too many ways.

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
from bcir.tests import cddl_reference as R
from bcir.tests.cddl_rules import REFUSED, RULES

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"


@functools.cache
def _grammar(which: str):
    return AC.compose(AC.load_vendored(), AC.load_manifest(), which)


def _read(text: str) -> bool:
    try:
        D.parse(text)
        return True
    except D.CddlError:
        return False


def _texts(which: str, count: int, rng):
    """Words of a grammar of CDDL, and what two or three changed octets make of each."""
    words = []
    while len(words) < count:
        w = S.sample(_grammar(which), "cddl", rng, longest=120, utf8=True)
        if w:
            words.append(w)
    alphabet = bytes(
        sorted(set(b"".join(words)) | set(b" \n\t;=/()[]{}<>,:*?+^#~&.\"'0123456789abhxpe-"))
    )
    for w in words + [S.mutate(w, rng, alphabet) for w in words for _ in range(2)]:
        try:
            yield w.decode("utf-8")
        except UnicodeDecodeError:
            pass


def test_the_reader_takes_what_rfc_9682s_grammar_has_by_first_match():
    first = R.FirstMatch(_grammar("rfc9682"), longest=("rule",))
    derives = RC.Compiled(_grammar("rfc9682"), "cddl", "utf-8")
    rng = random.Random(9682)
    said = {True: 0, False: 0}
    apart = 0  # what the grammar derives by dividing a name, a number or an occurrence
    for which in ("rfc9682", "rfc8610"):
        for text in _texts(which, 600 if _THOROUGH else 120, rng):
            took = _read(text)
            assert took == first.takes("cddl", text), text
            said[took] += 1
            r = derives.recognize(text.encode("utf-8"), limits=RC.Limits(steps=2_000_000))
            if r.status != RC.Status.LIMIT:
                assert r.accepted or not took, text
                apart += r.accepted and not took
    assert min(said.values()) >= 100 and apart, (said, apart)


def test_a_name_a_number_and_an_occurrence_are_whole():
    """RFC 8610 §3.1: white space separates "identifiers, range operators, or numbers that follow each other"."""
    for text, whole in (
        ("a = tstr.size 4", "a = tstr .size 4"),  # the name `tstr.size`
        ("a = b..c\nb = 1\nc = 2", "a = b .. c\nb = 1\nc = 2"),
        ("a = {1*2: int}", "a = {1* 2: int}"),  # one to two of nothing
        ("a = [2*3]", "a = [2* 3]"),
    ):
        assert D.compile_cddl(whole).root == "a"
        assert _refusal(D.compile_cddl, text), text
    for text, items, others in (
        ("a = [12]", ([12],), ([1, 2],)),
        ("a = [1 2]", ([1, 2],), ([12],)),
        ("a = [0x1g]\ng = 2", ([1, 2],), ()),  # no name begins with a digit, and no number has a g
        ("a = [h'00' h '00']\nh = 1", ([b"\0", 1, b"00"],), ()),
        ("a = [#6.9(int)]", ([B.Tag(9, 1)],), ([B.Tag(9, "x"), 1],)),
        ("a = [#6.9 (int)]", ([B.Tag(9, "x"), 1],), ([B.Tag(9, 1)],)),
        ("a = [2*3 int]", ([1, 1], [1, 1, 1]), ([1], [1] * 4)),
    ):
        schema = D.compile_cddl(text)
        assert all(schema.validate(item) for item in items), text
        assert not any(schema.validate(item) for item in others), text


def test_what_is_read_ends_where_the_text_does():
    for text in (
        "a = 0X1F / 0B101 / 1E3\n",  # 0x, 0b and e are case-insensitive strings in the ABNF
        "a = { b: int c: tstr }\n",  # entries need no comma (optcom = S ["," S])
        "a = b: int",  # a rule's right side is an entry of a group where that is longer than a type
        "a = b => int c = d",
        "",  # RFC 9682 §3.1
        " ; nothing\n",
    ):
        assert _read(text), text
    for text, words in (
        ("a = int\t\n", "1:8: the text is not CDDL from here"),  # a tab is no white space
        ("a = 1 ; no line end", "1:7: the text is not CDDL from here"),
        ("a\t= int\n", "1:2: "),
        ("a = ", "1:5: "),
        ("a = [1, 2\n", "2:1: "),
        ("a = 1\nb = tstr.size 4\n", "2:15: "),
        ('a = "x', "1:7: the text ends within a string"),
        ('a = "x\ny"', "1:7: '\\n' does not stand in a string as it is"),
        ('a = "\x85"', "1:6: '\\x85' does not stand in a string as it is"),
        ("a = '\x7f'", "1:6: '\\x7f' does not stand in a string as it is"),
        ("a = 1 ; \x85\n", "1:7: "),
        ("a = " + "[" * 65 + "]" * 65, "1:70: the text nests past 64 levels"),
        ("a = " + "b<" * 65 + "1" + ">" * 65, "the text nests past 64 levels"),
        ("a = " + "#6.<" * 65, "the text nests past 64 levels"),
    ):
        said = _refusal(D.parse, text)
        assert said.startswith(words) or words in said and words[0] == "t", (text, said)
    assert _read("a = " + "[" * 64 + "]" * 64)


def test_a_type_is_read_once_wherever_brackets_may_stand_around_it():
    """An entry looks for a key, then for a type, then for a group, and each of them begins at the same bracket."""
    asked: dict = {}

    class Counted(D._Reader):
        def operated(self, i):
            asked[i] = asked.get(i, 0) + 1
            return super().operated(i)

    for text in (
        "a = [" + "(" * 8 + "1, 2" + ")" * 8 + "]",
        "a = [" + "({" * 4 + "x: 1" + "}, b)" * 4 + "]",
    ):
        asked.clear()
        assert len(Counted(text).cddl()) == 1
        assert asked and set(asked.values()) == {1}, (text, asked)


def _turned(item):
    """An item with the pairs of its maps the other way round, which is the same item (§3.5.3)."""
    if isinstance(item, B.CborMap):
        return B.CborMap(tuple((k, _turned(v)) for k, v in reversed(item.pairs)))
    if type(item) is list:
        return [_turned(x) for x in item]
    return item


def test_each_construct_admits_its_instance_and_refuses_the_other():
    total = 0
    for clause, text, items in RULES:
        schema = D.compile_cddl(text)
        for item, want in items:
            assert schema.validate(item) is want, (clause, text, item, want)
            assert schema.validate(_turned(item)) is want, (clause, text, item, "turned", want)
            total += 1
    assert total >= 440


def test_a_group_is_matched_as_the_reference_matches_it():
    rng = random.Random(8610)
    said = {(of_map, verdict): 0 for of_map in (True, False) for verdict in (True, False)}
    for k in range(5000 if _THOROUGH else 400):
        of_map = k % 2 == 0
        text = R.schema(rng, of_map)
        schema, reference = D.compile_cddl(text), R.Reference(text)
        drawn = R.Drawn(reference, rng)
        for j in range(8):
            item = drawn.item() if j < 6 else R.items(rng, of_map)
            want = reference.validate(item)
            assert schema.validate(item) is want, (text, item, want)
            assert schema.validate(_turned(item)) is want, (text, item, "turned", want)
            said[of_map, want] += 1
    assert min(said.values()) >= 300, said


def _refusal(fn, *args) -> str:
    try:
        got = fn(*args)
    except D.CddlError as exc:
        return str(exc)
    raise AssertionError((args, got))


def test_each_refusal_is_named():
    for clause, text, words in REFUSED:
        said = _refusal(D.compile_cddl, text)
        assert words in said and len(said) < 300, (clause, text, said)
    assert "CDDL is text" in _refusal(D.compile_cddl, b"a = int")
    assert "at least one rule" in _refusal(D.compile_cddl, "; none\n")


def test_what_no_verdict_is_given_for_is_refused_by_name():
    g = D.compile_cddl("g<t> = [* t]\na = g<int>\nh = (1, 2)\ni = h")
    assert g.validate([1], "a") and not g.validate(["x"], "a")
    assert "is generic" in _refusal(g.validate, [1])
    for name in ("h", "i", "nowhere"):
        assert f"{name} names no type rule" in _refusal(g.validate, [1], name)
    # each level of a data item is one level of matching, and no level of a schema is
    deep = functools.reduce(lambda inside, _: [inside], range(D.MAX_DEPTH), 1)
    lists = D.compile_cddl("t = [t] / int")
    assert lists.validate(deep)
    assert f"matching nests past {D.MAX_DEPTH}" in _refusal(lists.validate, [deep])
    tags = D.compile_cddl("t = #6.9(t) / int")
    tag = functools.reduce(lambda inside, _: B.Tag(9, inside), range(D.MAX_DEPTH), 1)
    assert tags.validate(tag)
    assert f"matching nests past {D.MAX_DEPTH}" in _refusal(tags.validate, B.Tag(9, tag))
    chain = "\n".join(f"a{k} = a{k + 1}" for k in range(2000)) + "\na2000 = int"
    assert D.compile_cddl(chain).validate(1) and not D.compile_cddl(chain).validate("x")
    ever = D.compile_cddl("a = g<int>\ng<t> = [t] / g<[t]>")
    assert "is given ever new arguments" in _refusal(ever.validate, [["x"]])
    # ten entries, each of which could take any of twenty members, before one that takes none
    keys = ", ".join(f"? {k} => any" for k in range(20))
    many = D.compile_cddl(f't = {{{"int => any, " * 10}{keys}, "x" => 1}}')
    item = B.CborMap.of({k: 0 for k in range(20)})
    assert "can be matched in too many ways" in _refusal(many.validate, item)


def test_a_value_that_is_no_data_item_is_refused():
    schema = D.compile_cddl("a = any")
    assert schema.validate([1, B.CborMap.of({"x": [B.Tag(1000, None)]})])
    for value in (
        {"x": 1},
        (1, 2),
        bytearray(b"x"),
        [[(1,)]],
        B.CborMap.of({"x": {}}),
        B.Tag(1000, set()),
    ):
        assert "no data item of cbor.py's is a " in _refusal(schema.validate, value), value


def test_what_is_asked_twice_is_answered_once():
    """What is within an item is asked of each type once, or the ways to ask would double with each level."""
    twice = functools.reduce(lambda inside, _: [inside, inside], range(12), 1)
    array, asked = D._Match.array, 0

    def counted(*args):
        nonlocal asked
        asked += 1
        return array(*args)

    D._Match.array = counted
    try:
        for text in (
            "t = [t, t] / int",
            "t = [t, t, 1] / [t, t] / int",
            "t = [* t] / [t, t] / int",
        ):
            asked = 0
            assert D.compile_cddl(text).validate(twice) and asked < 100, (text, asked)
    finally:
        D._Match.array = array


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
