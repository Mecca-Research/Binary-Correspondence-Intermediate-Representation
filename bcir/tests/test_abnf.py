"""IF-12, ABNF-0 to ABNF-4: the RFC 5234/7405 reader, grammar resolution and validation, the
bounded all-alternatives recognizer, streaming, and the pinned RFC grammar corpus
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md §3.1).

* **ABNF-0** -- every corpus grammar is pinned (URL, length, SHA-256), vendored only under the
  TLP licence, and the census of what the reader, resolution and validation make of each one is
  the committed one.
* **ABNF-1** -- each construct reads, and each construct's refusal is named; the printer
  round-trips; the reader is total on mutated grammars and, read strictly, accepts a text exactly
  when the recognizer running ABNF's own grammar (RFC 5234 §4 with RFC 7405) derives it.
* **ABNF-2** -- core rules, `=/`, imports and prose bindings resolve; a dangling reference, a
  duplicate, an unbound prose value and a rule deriving itself are refused by name.
* **ABNF-3** -- the recognizer's verdicts and derivation counts equal two independent oracles
  (`bcir/tests/abnf_oracles.py`): a span recursion on every grammar and Brzozowski derivatives on
  the regular ones, over every string to a length; `AMBIGUOUS` is reported, never resolved.
* **ABNF-4** -- one verdict whatever the split of the input; `NEED_INPUT` for a viable prefix,
  `SYNTAX` at the first octet nothing can consume, `truncated` when the input ends inside a rule.

`tools/testing/faults/abnf.json` breaks each of these.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile

from bcir.frontends.abnf import corpus as C
from bcir.frontends.abnf import grammar as G
from bcir.frontends.abnf import reader as R
from bcir.frontends.abnf import recognize as RC
from bcir.gen.lexer import Status
from bcir.tests import abnf_oracles as O

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

_REQUEST = """\
request    = "READ" SP request-id SP channel CRLF
request-id = 1*5DIGIT
channel    = 1*3DIGIT
"""


def _refused(fn, *fragments, kind=None, error=(R.AbnfSyntaxError, G.AbnfGrammarError)):
    try:
        fn()
    except error as exc:
        text = str(exc)
        for f in fragments:
            assert f in text, (f, text)
        if kind is not None:
            assert exc.kind == kind, (exc.kind, text)
        return exc
    raise AssertionError(f"not refused: {fragments}")


# --- ABNF-1: the reader -------------------------------------------------------------------------


def test_every_construct_reads_to_its_model():
    rules = R.read_rules(
        "a = b / c d\n"
        'a =/ %s"Ab" / %i"x" / "q"\n'
        "b = *2c 3d 1*e *f 2*g [h] (i / j)\n"
        "c = %x30-39 / %d13.10 / %b101 / <prose text>\n"
        "  ; a comment line\n"
        "d = e\n"
        "    f ; continued\n"
    )
    names = [r.name for r in rules]
    assert names == ["a", "a", "b", "c", "d"] and rules[1].incremental
    a = rules[0].definition
    assert isinstance(a, R.Alt) and isinstance(a.items[1], R.Cat)
    strs = rules[1].definition.items
    assert strs[0] == R.Str("Ab", True) and strs[1] == R.Str("x", False, True)
    assert strs[2] == R.Str("q", False)
    reps = rules[2].definition.items
    assert [(r.min, r.max) for r in reps[:6]] == [
        (0, 2),
        (3, 3),
        (1, None),
        (0, None),
        (2, None),
        (0, 1),
    ]
    assert reps[5].option and isinstance(reps[6], R.Group)
    nums = rules[3].definition.items
    assert nums[0] == R.Range("x", 0x30, 0x39)
    assert nums[1] == R.Num("d", (13, 10)) and nums[2] == R.Num("b", (5,))
    assert nums[3] == R.Prose("prose text")
    assert rules[4].definition == R.Cat((R.Ref("e", "e"), R.Ref("f", "f")))


def test_rule_names_compare_case_insensitively_and_keep_their_spelling():
    rules = R.read_rules("Request-ID = DIGIT\nx = request-id\n")
    assert rules[0].name == "request-id" and rules[0].spelled == "Request-ID"
    assert rules[1].definition == R.Ref("request-id", "request-id")
    g = G.resolve('Foo = "a"\nfoo =/ "b"\n')
    assert g.rules["foo"] == R.Alt((R.Str("a"), R.Str("b")))


def test_line_ends_continuations_margins_and_comments():
    crlf = 'a = b\r\n    c\r\nb = "x"\r\nc = "y"\r\n'
    lf = crlf.replace("\r\n", "\n")
    assert R.read_rules(crlf) == R.read_rules(lf)
    indented = "".join("   " + line + "\n" for line in lf.splitlines())
    assert R.read_rules(indented) == R.read_rules(lf)
    # a continuation is a line with more leading white space than the margin; an empty line ends
    _refused(lambda: R.read_rules("a = b\n\n  c\n"), "continues nothing")
    _refused(lambda: R.read_rules("a = b\n; note\n  c\n"), "continues nothing")
    assert R.read_rules("a = b\n  ; note\n  c\n")[0].definition == R.Cat(
        (R.Ref("b", "b"), R.Ref("c", "c"))
    )
    # strict is RFC 5234 §4 to the letter: column 1, and every line ends
    _refused(lambda: R.read_rules("  a = b\n", strict=True), "column 3", "column 1")
    _refused(lambda: R.read_rules("a = b", strict=True), "without a line end")
    assert R.read_rules("a = b") == R.read_rules("a = b\n", strict=True)


#: Each construct's refusal, named: (source, a fragment of the message, kind).
REFUSALS = (
    ("", "at least one rule", "syntax"),
    ("1a = b\n", "cannot begin a rule name", "syntax"),
    ("a b\n", "not followed by '=' or '=/'", "syntax"),
    ("a = (b\n", "group opened here is not closed", "syntax"),
    ("a = [b\n", "option opened here is not closed", "syntax"),
    ('a = "b\n', "a quoted string holds", "syntax"),
    ("a = <b", "prose-val opened here is not closed", "syntax"),
    ("a = <b\n", "a prose-val holds", "syntax"),
    ("a = %q1\n", "is no num-val", "syntax"),
    ('a = "b', "quoted string opened here is not closed", "syntax"),
    ("a = %x\n", "followed by no x-digit", "syntax"),
    ("a = %x30-\n", "has no upper value", "syntax"),
    ("a = %x30.\n", "ends in '.'", "syntax"),
    ("a = %x39-30\n", "is empty", "meaning"),
    ("a = 3*2b\n", "bounds inverted", "meaning"),
    ("a = 99999999999b\n", "past this reader's bound", "meaning"),
    ("a = b ) c\n", "follows the elements of a", "syntax"),
    ("a = b\n  ; café\n", "outside what ABNF's own grammar admits", "syntax"),
    ("a = b ;\x01\n", "neither WSP nor VCHAR", "syntax"),
    ("a = b\rc\n", "CR that does not begin CRLF", "syntax"),
    ("a = !\n", "begins no element", "syntax"),
    ("a = " + "(" * 70 + "b" + ")" * 70 + "\n", "nest past", "limit"),
)


def test_each_constructs_refusal_is_named():
    for source, fragment, kind in REFUSALS:
        exc = _refused(lambda s=source: R.read_rules(s), fragment, kind=kind)
        assert exc.line >= 1 or source == "", source


def _model(rules):
    return [(r.name, r.incremental, r.definition) for r in rules]


def test_the_printer_round_trips_every_vendored_grammar_and_is_a_fixed_point():
    texts = list(C.load_vendored().values()) + [R.ABNF_OF_ABNF, G.CORE_SOURCE, _REQUEST]
    for text in texts:
        rules = R.read_rules(text)
        printed = R.print_rules(rules)
        again = R.read_rules(printed, strict=True)
        assert _model(again) == _model(rules)
        assert R.print_rules(again) == printed


def _mutations(text: str, rng: random.Random, n: int):
    alphabet = '=/;"%<>()[]*-.0123456789aAxXsSiI \n\r\t\x01'
    for _ in range(n):
        s = list(text)
        for _ in range(rng.randint(1, 4)):
            op = rng.random()
            k = rng.randrange(len(s) + 1)
            if op < 0.4 and s:
                s[min(k, len(s) - 1)] = rng.choice(alphabet)
            elif op < 0.7:
                s.insert(k, rng.choice(alphabet))
            elif s:
                del s[min(k, len(s) - 1)]
        yield "".join(s)


def test_the_reader_is_total_on_mutated_grammars():
    rng = random.Random(5234)
    n = 400 if _THOROUGH else 60
    read = refused = 0
    for text in list(C.load_vendored().values()) + [R.ABNF_OF_ABNF, _REQUEST]:
        for mutant in _mutations(text, rng, n):
            try:
                R.read_rules(mutant)
                read += 1
            except R.AbnfSyntaxError as exc:
                assert exc.kind in ("syntax", "meaning", "limit") and str(exc)
                refused += 1
            try:
                G.resolve(mutant)
            except (R.AbnfSyntaxError, G.AbnfGrammarError):
                pass
    assert read and refused  # both outcomes occur, so neither is vacuous


def _strict_agrees(abnf: RC.Compiled, text: str) -> None:
    normal = text.replace("\r\n", "\n")
    derived = abnf.recognize(normal.replace("\n", "\r\n").encode("latin-1")).accepted
    try:
        R.read_rules(normal, strict=True)
        verdict = "read"
    except R.AbnfSyntaxError as exc:
        verdict = exc.kind
    if verdict == "read":
        assert derived, ("read, but RFC 5234 §4 does not derive it", text)
    elif verdict == "syntax":
        assert not derived, ("refused as syntax, but RFC 5234 §4 derives it", text)
    else:  # meaning or limit: well-formed text the reader declines to give meaning to
        assert derived, ("refused as meaningless, but RFC 5234 §4 does not derive it", text)


def test_the_strict_reader_accepts_exactly_what_abnfs_own_grammar_derives():
    abnf = RC.compile_grammar(R.ABNF_OF_ABNF, "rulelist")
    rng = random.Random(7405)
    n = 120 if _THOROUGH else 25
    samples = [R.ABNF_OF_ABNF, _REQUEST, G.CORE_SOURCE] + [
        "".join(line[3:] + "\n" for line in t.splitlines()) for t in ()
    ]
    for text in list(C.load_vendored().values()) + samples:
        _strict_agrees(abnf, text)
        for mutant in _mutations(text[:600], rng, n):
            if "\x01" in mutant or "\r" in mutant.replace("\r\n", ""):
                continue  # a raw control: both refuse, the recognizer over latin-1 octets too
            _strict_agrees(abnf, mutant)
    for source, _, _ in REFUSALS:
        if all(ord(c) < 0x7F for c in source) and "\r" not in source.replace("\r\n", ""):
            _strict_agrees(abnf, source)


def test_rfc_5234s_own_grammar_is_ambiguous_and_reported_so():
    # ABNF's grammar of itself lets a trailing comment line end the rule or open a blank line
    abnf = RC.compile_grammar(R.ABNF_OF_ABNF, "rulelist")
    r = abnf.recognize(b"a = b\r\n ; note\r\n")
    assert r.status == Status.AMBIGUOUS and r.derivations >= 2
    assert abnf.recognize(b"a = b\r\n").status == Status.COMPLETE


# --- ABNF-2: resolution and validation ----------------------------------------------------------


def test_core_rules_resolve_and_a_grammar_may_redefine_one():
    g = G.resolve("x = DIGIT ALPHA CRLF\n")
    G.validate(g, ["x"])
    rep = G.report(g, ["x"])
    assert set(rep.core_used) >= {"digit", "alpha", "crlf", "cr", "lf"}
    own = G.resolve('DIGIT = "0"\nx = DIGIT\n')
    assert own.shadowed_core == ("digit",)
    c = RC.Compiled(own, "x")
    assert c.recognize(b"0").accepted and not c.recognize(b"7").accepted
    assert sorted(G.CORE.rules) == sorted(
        "alpha bit char cr crlf ctl digit dquote hexdig htab lf lwsp octet sp vchar wsp".split()
    )


def test_incremental_alternatives_and_duplicates():
    g = G.resolve('a = "x"\nb = "y"\na =/ b\n')
    assert g.rules["a"] == R.Alt((R.Str("x"), R.Ref("b", "b")))
    _refused(lambda: G.resolve('a =/ "x"\n'), "not defined before it", "§3.3")
    exc = _refused(lambda: G.resolve('a = "x"\nA = "y"\n'), "defined twice", "first at 1:1")
    assert exc.rules == ("a",)


def test_a_dangling_reference_is_refused_with_every_site():
    g = G.resolve("a = b c\nd = b\n")
    exc = _refused(
        lambda: G.require_defined(g), "undefined rule", "b (used by a at 1:5, d at 2:5)", "c"
    )
    assert exc.rules == ("b", "c")
    G.require_defined(G.resolve('a = "x"\nd = zz\n'), ["a"])  # unreachable from the root: fine
    _refused(lambda: G.validate(G.resolve('a = "x"\n'), ["nope"]), "undefined rule", "nope")


def test_an_unbound_prose_value_is_refused_by_name_and_a_binding_resolves_it():
    text = "a = b c\nb = <a word, see elsewhere>\nc = 1*<any vowel>\n"
    g = G.resolve(text)
    exc = _refused(
        lambda: G.validate(g, ["a"]), "explicit binding", "b holds <a word", "c holds <any vowel>"
    )
    assert exc.rules == ("b", "c")
    bound = G.bind(g, {"b": '"w"', "any vowel": '"a" / "e"'})
    c = RC.Compiled(bound, "a")
    assert c.recognize(b"wae").accepted and not c.recognize(b"wx").accepted
    _refused(lambda: G.bind(g, {"no such prose": '"x"'}), "names no prose value", "<no such prose>")
    _refused(lambda: RC.compile_grammar(text, "a"), "explicit binding")


def test_an_import_binding_scopes_to_the_import_and_case_collisions_stay_apart():
    # RFC 9110 has a rule Host; RFC 3986 a rule host: names are case-insensitive, so the
    # binding must name the import's rule, or uri-host would resolve to Host itself
    uri = G.resolve("host = 1*ALPHA\n")
    http = 'Host = uri-host [ ":" 1*DIGIT ]\nuri-host = <host, see [URI]>\n'
    naive = G.bind(G.resolve(http, imports=(uri,)), {"uri-host": "host"})
    _refused(lambda: G.validate(naive, ["Host"]), "derives itself without consuming input")
    scoped = G.bind(
        G.resolve(http, imports=(G.alias("uri-host", uri, "host"), uri)), {"uri-host": G.IMPORT}
    )
    c = RC.Compiled(scoped, "Host")
    assert c.recognize(b"example:80").accepted and not c.recognize(b"ex4mple").accepted
    assert G.report(scoped, ["Host"]).imported == ("uri-host", "host")  # the import's host
    _refused(lambda: G.bind(G.resolve(http), {"uri-host": G.IMPORT}), "no import defines it")


def test_a_rule_deriving_itself_without_consuming_input_is_refused():
    for text, rule in (
        ('a = a / "x"\n', "a"),
        ('a = [b] a\nb = "x"\n', "a"),
        ('a = b\nb = c / "x"\nc = a\n', "a"),
        ('a = *a "x" / "y"\n', None),  # consumes: legal
        ('a = 1*(a) / "x"\n', "a"),
        ('a = "x" a / "y"\n', None),
        ('a = a "x" / "y"\n', None),  # left recursion consumes: legal
        (
            'a = b c a / "x"\nb = ["y"]\nc = b\n',
            "a",
        ),  # c is empty where b is, which comes behind it
        ('a = b / "y"\nb = c / "z"\nc = b\n', "b"),
    ):
        g = G.resolve(text)
        if rule is None:
            G.validate(g, ["a"])
        else:
            _refused(lambda g=g: G.validate(g, ["a"]), f"rule {rule} derives itself")


def test_the_report_names_unreachable_prose_and_imported_rules():
    lib = G.resolve("word = 1*ALPHA\n")
    g = G.resolve('a = word SP b\nb = <x>\nlost = "z"\n', imports=(lib,))
    rep = G.report(g, ["a"])
    assert rep.unreachable == ("lost",) and rep.prose == ("b",)
    assert rep.imported == ("word",) and "sp" in rep.core_used


# --- ABNF-3: recognition ------------------------------------------------------------------------


def test_the_worked_request_example():
    c = RC.compile_grammar(_REQUEST, "request")
    r = c.recognize(b"READ 42 7\r\n", tree=True)
    assert r.status == Status.COMPLETE and r.derivations == 1 and r.consumed == 11
    spans = [(n.rule, n.begin, n.end) for n in r.tree.children]
    assert spans == [
        ("SP", 4, 5),
        ("request-id", 5, 7),
        ("SP", 7, 8),
        ("channel", 8, 9),
        ("CRLF", 9, 11),
    ]
    assert c.recognize(b"read 42 7\r\n").accepted  # a bare string is case-insensitive
    assert c.recognize(
        b"READ 99999 999\r\n"
    ).accepted  # the grammar admits it; ASN.1 refuses (ABNF-5)
    r = c.recognize(b"READ 123456 1\r\n")
    assert (r.status, r.offset, r.reason) == (Status.SYNTAX, 10, "invalid")
    r = c.recognize(b"READ 42 7")
    assert (r.status, r.offset, r.reason) == (Status.SYNTAX, 9, "truncated")


def test_every_alternative_is_explored_never_the_first_match():
    # PEG's ordered choice takes "x" and fails on "y"; ABNF's language holds "xy"
    c = RC.compile_grammar('a = ("x" / "x" "y") "z"\n', "a")
    assert c.recognize(b"xyz").status == Status.COMPLETE
    # a longer later alternative, and an earlier one that only a later octet rules out
    c = RC.compile_grammar('a = *("ab" / "a") "b"\n', "a")
    assert c.recognize(b"abab").status == Status.COMPLETE  # (ab)(a)b: one way only
    assert c.recognize(b"aab").accepted and not c.recognize(b"ba").accepted
    c = RC.compile_grammar('a = *("ab" / "a" / "b")\n', "a")
    r = c.recognize(b"abab")
    assert r.status == Status.AMBIGUOUS and r.derivations == 4  # (ab|a b)(ab|a b)


def test_ambiguity_is_counted_never_resolved():
    c = RC.compile_grammar('e = e "+" e / "x"\n', "e")
    catalan = [1, 1, 2, 5, 14, 42]
    for n, want in enumerate(catalan):
        r = c.recognize(b"+".join([b"x"] * (n + 1)))
        assert r.derivations == want
        assert r.status == (Status.COMPLETE if want == 1 else Status.AMBIGUOUS)
    c = RC.compile_grammar('s = *"a" *"a"\n', "s")
    assert [c.recognize(b"a" * n).derivations for n in range(5)] == [1, 2, 3, 4, 5]
    # an empty iteration past the minimum is not a derivation of its own
    c = RC.compile_grammar('s = *(*"a")\n', "s")
    assert [c.recognize(b"a" * n).derivations for n in range(5)] == [1, 1, 2, 4, 8]
    c = RC.compile_grammar('s = 2(["a"])\n', "s")
    assert [c.recognize(b"a" * n).derivations for n in range(4)] == [1, 2, 1, 0]


def test_case_rules_and_octet_terminals():
    c = RC.compile_grammar('a = %s"Ab" %i"cD" "eF" %x80-FF\n', "a")
    assert c.recognize(b"AbCdEf\x80").accepted and c.recognize(b"AbcDef\xff").accepted
    assert not c.recognize(b"abcdef\x80").accepted
    _refused(lambda: RC.compile_grammar("a = %x100\n", "a"), "is not an octet")
    _refused(lambda: RC.compile_grammar("a = %x41-10FFFF\n", "a"), "is not an octet")


def test_the_utf8_profile_matches_scalar_values_as_their_utf8_octets_only():
    text = "s = *( %x61 / %xE9 / %x100-7FF / %x20AC / %x10000-10FFFF / %xD7FF-E000 )\n"
    g = G.resolve(text)
    c = RC.Compiled(g, "s", "utf-8")
    pieces = [
        b"a",
        "\u00e9".encode(),
        "\u0100".encode(),
        "\u20ac".encode(),
        "\U0001d11e".encode(),
        "\ud7ff".encode(),
        "\ue000".encode(),
        b"\xc3",
        b"\xed\xa0\x80",
        b"\xc0\xa1",
        b"\xe9",
    ]
    for n in range(3):
        for combo in __import__("itertools").product(pieces, repeat=n):
            data = b"".join(combo)
            r = c.recognize(data)
            want = O.count_derivations(g, "s", data, encoding="utf-8")
            assert (r.derivations if r.accepted else 0) == want, data
    # in the octet profile %xE9 is the octet, not the letter
    assert RC.Compiled(G.resolve("s = %xE9\n"), "s").recognize(b"\xe9").accepted
    assert not RC.Compiled(G.resolve("s = %xE9\n"), "s", "utf-8").recognize(b"\xe9").accepted
    _refused(lambda: RC.Compiled(G.resolve("s = %xD800-DFFF\n"), "s", "utf-8"), "only surrogates")
    _refused(lambda: RC.Compiled(G.resolve("s = %x110000\n"), "s", "utf-8"), "past the last")
    _refused(lambda: RC.Compiled(G.resolve("s = %x41\n"), "s", "latin-1"), "no encoding profile")
    for lo, hi in ((0x5D, 0x10FFFF), (0x7F0, 0x812), (0xD000, 0xE100), (0xFFF0, 0x10010)):
        seqs = RC.utf8_sequences(lo, hi)
        for cp in list(range(lo - 3, lo + 300)) + list(range(hi - 300, hi + 3)) + [0xD800, 0xDFFF]:
            if not 0 <= cp <= 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
                continue
            b = chr(cp).encode("utf-8")
            hits = sum(
                len(s) == len(b) and all(x <= y <= z for (x, z), y in zip(s, b)) for s in seqs
            )
            assert hits == int(lo <= cp <= hi), hex(cp)


def _differential(grammars: int, longest_rec: int, longest_reg: int, seed: int):
    rng = random.Random(seed)
    checked = strings = ambiguous = 0
    for trial in range(grammars):
        recursive = trial % 2 == 0
        g = G.resolve(O.random_grammar(rng, rules=rng.randint(1, 4), recursive=recursive))
        try:
            c = RC.Compiled(g, "r0")
        except G.AbnfGrammarError:
            continue
        checked += 1
        for s in O.strings(b"abc", longest_rec if recursive else longest_reg):
            r = c.recognize(s)
            got = r.derivations if r.accepted else 0
            want = O.count_derivations(g, "r0", s)
            assert got == want, (O.random_grammar, s, got, want)
            if not recursive:
                assert O.derivative_accepts(g, "r0", s) == (want > 0), s
            strings += 1
            ambiguous += got > 1
    assert checked >= grammars // 2 and ambiguous and strings > checked
    return checked, strings, ambiguous


def test_the_recognizer_counts_what_two_independent_oracles_count():
    if _THOROUGH:
        _differential(300, 4, 5, 3986)
    else:
        _differential(40, 3, 4, 3986)


def test_budgets_end_in_limit_never_in_an_exception():
    c = RC.compile_grammar('e = e "+" e / "x"\n', "e")
    data = b"+".join([b"x"] * 30)
    r = c.recognize(data, limits=RC.Limits(steps=500))
    assert r.status == Status.LIMIT and r.reason == "steps"
    r = c.recognize(data, limits=RC.Limits(items=200))
    assert r.status == Status.LIMIT and r.reason == "items"
    r = c.recognize(b"x+x+x+x", limits=RC.Limits(input=4))
    assert (r.status, r.offset, r.reason) == (Status.LIMIT, 4, "input")
    deep = RC.compile_grammar('a = "(" a ")" / "x"\n', "a")
    r = deep.recognize(b"(" * 50 + b"x" + b")" * 50, limits=RC.Limits(depth=20), tree=True)
    assert r.status == Status.LIMIT and r.reason == "depth"
    assert deep.recognize(b"(" * 50 + b"x" + b")" * 50, tree=True).status == Status.COMPLETE


# --- ABNF-4: streaming ---------------------------------------------------------------------------


def _streamed(c: RC.Compiled, data: bytes, cuts) -> RC.Result:
    r = c.recognizer()
    prev = 0
    for cut in list(cuts) + [len(data)]:
        base = r.retain_from
        assert base == prev or r.status != Status.NEED_INPUT
        status = r.feed(data[base:cut], base, cut == len(data))
        prev = cut
        if status not in (Status.NEED_INPUT, Status.COMPLETE):
            break
    return r.result()


def test_one_verdict_whatever_the_split():
    c = RC.compile_grammar(_REQUEST, "request")
    for data in (b"READ 42 7\r\n", b"READ 4x 7\r\n", b"READ 42 7\r", b"READ 42 7\n", b""):
        whole = c.recognize(data)
        for a in range(len(data) + 1):
            for b in range(a, len(data) + 1):
                r = _streamed(c, data, sorted({a, b}))
                assert (r.status, r.offset, r.reason, r.derivations) == (
                    whole.status,
                    whole.offset,
                    whole.reason,
                    whole.derivations,
                ), (data, a, b)


def test_need_input_is_not_syntax_and_crlf_may_straddle_windows():
    c = RC.compile_grammar(_REQUEST, "request")
    r = c.recognizer()
    assert r.feed(b"READ 42 7\r", 0, False) == Status.NEED_INPUT
    assert r.retain_from == 10  # Earley keeps no octet behind the cursor
    assert r.feed(b"\n", 10, True) == Status.COMPLETE
    assert r.result().status == Status.COMPLETE
    r = c.recognizer()
    assert r.feed(b"READ 42 7\r", 0, False) == Status.NEED_INPUT
    assert r.feed(b"X", 10, False) == Status.SYNTAX and r.result().offset == 10
    assert r.feed(b"\n", 11, True) == Status.SYNTAX  # sticky
    r = c.recognizer()
    r.feed(b"READ", 0, False)
    assert r.feed(b" 4", 5, False) == Status.STALE  # dropped an octet it still needed


# --- ABNF-0: the corpus --------------------------------------------------------------------------


def test_every_corpus_source_is_pinned_and_licensed():
    manifest = C.load_manifest()
    vendored = C.load_vendored()
    assert len(manifest["sources"]) >= 13 and len(vendored) >= 5
    for s in manifest["sources"]:
        assert s["url"] == f"https://www.rfc-editor.org/rfc/{s['id']}.txt"
        assert s["bytes"] > 0 and len(s["sha256"]) == 64 and len(s["grammar"]["sha256"]) == 64
        if s["vendored"]:
            assert vendored[s["id"]].startswith(C.vendored_header(s))
            assert "4.e" in s["license"] and s["bsd"] in ("Simplified", "Revised")
        else:
            assert "never vendored" in s["license"] and s["id"] not in vendored
    ids = {s["id"] for s in manifest["sources"]}
    assert {
        "rfc3986",
        "rfc9112",
        "rfc5322",
        "rfc2045",
        "rfc4514",
        "rfc8259",
        "rfc7468",
        "rfc3641",
        "rfc3642",
    } <= ids


def test_the_vendored_census_is_the_committed_one():
    manifest = C.load_manifest()
    committed = C.load_census()
    vendored = C.load_vendored()
    ids = [s["id"] for s in manifest["sources"] if s["vendored"]]
    doc = C.census_document(vendored, manifest, {"vendored": (vendored, ids)})
    assert doc["vendored"] == committed["vendored"]
    assert set(committed["vendored"]) < set(committed["all"])
    # the gates the census carries: every root valid, or refused by name
    for section in ("vendored", "all"):
        for sid, row in committed[section].items():
            assert row["status"] in ("valid", "partial"), (sid, row)
            for root, verdict in row["roots"].items():
                assert verdict == "valid" or "explicit binding" in verdict or "undefined" in verdict
    assert committed["all"]["rfc9112"]["roots"]["HTTP-message"] == "valid"
    assert "explicit binding" in committed["vendored"]["rfc9112"]["roots"]["HTTP-message"]
    assert "language-range" in committed["all"]["rfc9110"]["roots"]["Accept-Language"]


def _corpus_copy():
    tmp = tempfile.mkdtemp()
    for name in os.listdir(C.CORPUS_DIR):
        shutil.copy(os.path.join(C.CORPUS_DIR, name), tmp)
    return tmp


def test_red_an_unpinned_file_a_changed_octet_and_a_missing_file_are_refused():
    tmp = _corpus_copy()
    try:
        with open(os.path.join(tmp, "extra.abnf"), "w") as fh:
            fh.write("a = b\n")
        _refused(lambda: C.load_vendored(tmp), "not pinned", error=C.CorpusError)
        os.remove(os.path.join(tmp, "extra.abnf"))
        path = os.path.join(tmp, "rfc8259.abnf")
        data = open(path, "rb").read()
        with open(path, "wb") as fh:
            fh.write(data.replace(b"%x5D-10FFFF", b"%x5D-10FFFE"))
        _refused(lambda: C.load_vendored(tmp), "not the pinned octets", error=C.CorpusError)
        os.remove(path)
        _refused(lambda: C.load_vendored(tmp), "pinned but missing", error=C.CorpusError)
    finally:
        shutil.rmtree(tmp)


def test_extraction_joins_pages_and_rewrites_rfc822_notation_as_stated():
    page = (
        "   a = b /\n"
        "       c\n"
        "\n"
        "\n"
        "Author                  Standards Track                    [Page 3]\n"
        "\f\n"
        "RFC 9999                    Title                     January 2099\n"
        "\n"
        "\n"
        "       / d\n"
        "\n"
        "   Prose follows here = not a rule because it is prose.\n"
    )
    text = C.extract_rfc_grammar(page, {})
    assert R.read_rules(text)[0].definition == R.Alt(
        (R.Ref("b", "b"), R.Ref("c", "c"), R.Ref("d", "d"))
    )
    old = "     token := 1*<any CHAR except\n                 SPACE>\n"
    assert (
        C.extract_rfc_grammar(old, {"notation": "rfc822"}) == "token = 1*<any CHAR except SPACE>\n"
    )


def test_the_corpus_grammars_recognize_their_own_examples():
    vendored = C.load_vendored()
    manifest = C.load_manifest()
    json_g = C.compose(vendored, manifest, "rfc8259")
    _refused(lambda: RC.Compiled(json_g, "JSON-text"), "0x10ffff is not an octet")
    c = RC.Compiled(json_g, "JSON-text", "utf-8")
    for doc in (
        b'{"a":[1, 2.5e3, true, null, "x\\u0041"]}',
        b"[]",
        b' "\xc3\xa9\xf0\x9d\x84\x9e" ',
    ):
        assert c.recognize(doc).status == Status.COMPLETE, doc
    # RFC 8259's grammar is ambiguous about white space: after ':' a space is name-separator's
    # trailing ws or begin-array's leading ws. Reported, not resolved.
    r = c.recognize(b'{"a": [1]}')
    assert r.status == Status.AMBIGUOUS and r.derivations == 2
    assert c.recognize(b"[ [ ] ]").derivations == 8  # three spaces, each between two ws
    for doc in (b"{'a': 1}", b"[1,]", b"01", b'"\xc3"', b'"\xed\xa0\x80"', b'"\xc0\xaf"'):
        assert c.recognize(doc).status == Status.SYNTAX, doc
    pem = C.compose(vendored, manifest, "rfc7468")
    strict = RC.Compiled(pem, "stricttextualmsg")
    msg = b"-----BEGIN X-----\r\nAAAA\r\n-----END X-----\r\n"
    assert strict.recognize(msg).accepted
    assert not strict.recognize(msg.replace(b"AAAA", b"AA=A")).accepted
    # a grammar match is V_grammar and nothing else: RFC 7468 asks the END label to equal the
    # BEGIN label in prose, and RFC 9112 asks chunk-data to be chunk-size octets long -- neither
    # is grammar, so both are accepted here and refused by the framing checks (ABNF-9)
    assert strict.recognize(msg.replace(b"END X", b"END Y")).accepted
    http = C.compose(vendored, manifest, "rfc9112")
    chunked = RC.Compiled(http, "chunked-body")
    assert chunked.recognize(b"5\r\nhello\r\n0\r\n\r\n").status == Status.COMPLETE
    assert chunked.recognize(b"5\r\nhell\r\n0\r\n\r\n").accepted
    assert chunked.recognize(b"5\r\nhello\r\n0\r\n").status == Status.SYNTAX
