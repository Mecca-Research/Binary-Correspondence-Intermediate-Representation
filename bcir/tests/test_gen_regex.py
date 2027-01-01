"""GEN-2: BCIR-GEN's regular expressions -- the parser, the normal form, and every refusal.

Each refusal is driven, not just the happy path: a pattern language whose parser accepted a
second spelling (a raw hyphen in a class, a stacked `a*+`) would let two grammars that look alike
mean different things. The bounds are driven too: a fragment chain that doubles at each step is a
2^n-node pattern behind a few hundred characters of source, and the parser must refuse it before
any recursive pass walks it.
"""

from __future__ import annotations

import random

from bcir.gen import regex
from bcir.gen.regex import ALPHABETS, RegexError
from bcir.tests import gen_oracles as oracle

BYTE = ALPHABETS["BYTE"]
ASCII = ALPHABETS["ASCII"]


def _refused(text: str, needle: str, alphabet: int = BYTE, fragments=None) -> None:
    try:
        regex.parse(text, alphabet=alphabet, fragments=fragments)
    except RegexError as exc:
        assert needle in exc.message, (text, exc.message)
        return
    raise AssertionError(f"accepted {text!r}")


def test_the_canonical_text_parses_back_to_the_same_normal_form():
    for text in (
        '"if"',
        '[0-9]+ ("." [0-9]+)?',
        '"/*" ([^*] | "*"+ [^*/])* "*"+ "/"',
        '("ab")+ "\\x00" [\\-\\]]{2,5}',
        '[a-c] | "d" | "else" | "if"',
        "(.)*",
        "[\\x00-\\xff]{3,}",
        '"a"? "b"{0,2} "c"{4}',
    ):
        node = regex.parse(text)
        assert regex.parse(regex.to_text(node)) == node, text


def test_equivalent_spellings_share_one_normal_form():
    same = [
        ('"a" | "b" | "c"', "[a-c]"),
        ('"b" | "a"', '"a" | "b"'),
        (
            '"if" | "else"',
            '"else" | "if"',
        ),  # arms that are not one symbol each keep no written order
        ('("x" "y"+) | "else" | [a-c]', '[a-c] | "else" | "x" "y"+'),
        ('("x")', '"x"'),
        ('"x"{1}', '"x"'),
        ('"x"{1,1}', '"x"'),
        ('("x"+)*', '"x"*'),
        ('("x"*)+', '"x"*'),
        ('("x"+)+', '"x"+'),
        ('"ab" "c"', '"abc"'),
        ("[0-9]|[5-9]", "[0-9]"),
    ]
    for a, b in same:
        assert regex.parse(a) == regex.parse(b), (a, b)


def test_any_change_of_language_changes_the_normal_form():
    differ = [
        ("[a-c]", "[a-d]"),
        ('"x"*', '"x"+'),
        ('"x"{2,3}', '"x"{2,4}'),
        ('"ab"', '"ba"'),
        (".", "[\\x00-\\xff]"),  # `.` excludes newline
    ]
    for a, b in differ:
        assert regex.parse(a) != regex.parse(b), (a, b)


def test_dot_is_every_profile_symbol_but_newline():
    assert regex.parse(".", alphabet=ASCII) == regex.Sym(ASCII & ~(1 << 10))
    assert regex.parse(".", alphabet=BYTE) == regex.Sym(BYTE & ~(1 << 10))


def test_every_refusal_names_its_reason():
    _refused("", "needs a pattern")
    _refused('"a" |', "empty alternative")
    _refused('| "a"', "empty alternative")
    _refused("()", "empty alternative")
    _refused('""', "empty literal")
    _refused("[]", "empty class")
    _refused("[a-]", "upper end")
    _refused("[z-a]", "reversed range")
    _refused("[a-z-]", "is written")
    _refused("[-a]", "is written")
    _refused("[a^]", "is written")
    _refused('[a"]', "is written")
    _refused('"a"*+', "do not stack")
    _refused('"a"{2}*', "do not stack")
    _refused('"a"{3,2}', "upper bound")
    _refused('"a"{0}', "upper bound")
    _refused('"a"{256}', "at most 255")
    _refused('"a"{01}', "leading zero")
    _refused('"a"{1', "closes with")
    _refused('"\\q"', "unknown escape")
    _refused('"\\x4"', "exactly two hexadecimal")
    _refused('"\\xg0"', "exactly two hexadecimal")
    _refused('"a', "not closed")
    _refused("[a", "not closed")
    _refused('("a"', "not closed")
    _refused('"a")', "unmatched")
    _refused('"\t"', "raw character")
    _refused("NAME", "not a fragment")
    _refused('"\\x80"', "outside the encoding profile", alphabet=ASCII)
    _refused("[\\x00-\\xff]", "outside the encoding profile", alphabet=ASCII)
    _refused("[^\\x00-\\x7f]", "matches no symbol", alphabet=ASCII)
    _refused("'a'", "unexpected")
    _refused('"a" /* open', "not closed")


def test_the_nesting_bound_is_a_refusal_not_a_recursion_error():
    deep = "(" * (regex.MAX_DEPTH + 2) + '"a"' + ")" * (regex.MAX_DEPTH + 2)
    _refused(deep, "nests at most")
    ok = "(" * (regex.MAX_DEPTH - 1) + '"a"' + ")" * (regex.MAX_DEPTH - 1)
    assert regex.parse(ok) == regex.parse('"a"')


def test_a_doubling_fragment_chain_is_refused_before_any_walk_of_it():
    """F1 = a, F(n+1) = F(n) F(n): 30 fragments of source denote 2^30 symbols. `measure` walks
    the DAG with a memo, so the refusal costs O(source), and nothing recursive ever sees it."""
    frags: dict[str, regex.Node] = {"F0": regex.parse('"a"')}
    for i in range(1, 17):  # past 16 a missing bound would cost 2^i before anything noticed
        try:
            frags[f"F{i}"] = regex.parse(f"F{i - 1} F{i - 1}", fragments=frags)
        except RegexError as exc:
            assert "inlined has at most" in exc.message
            assert i == 16, i  # 2^16 symbols plus the concatenation crosses MAX_EXPANDED
            return
    raise AssertionError("a 2^16-symbol pattern was admitted: the inlined-size bound did not fire")


def test_a_chain_of_nested_fragments_is_bounded_in_depth():
    frags: dict[str, regex.Node] = {"G0": regex.parse('"a"')}
    for i in range(1, 400):
        try:
            frags[f"G{i}"] = regex.parse(f'(G{i - 1} | "b")+', fragments=frags)
        except RegexError as exc:
            assert "nests at most" in exc.message
            return
    raise AssertionError("an unbounded nesting depth was admitted")


def test_nullable():
    for text, expect in (
        ('"a"', False),
        ('"a"*', True),
        ('"a"?', True),
        ('"a"{0,3}', True),
        ('"a" "b"*', False),
        ('"a"* | "b"', True),
    ):
        assert regex.nullable(regex.parse(text)) is expect, text


def test_the_derivative_oracle_agrees_with_itself_on_spellings():
    """A sanity witness for the oracle the automata tests lean on."""
    rnd = random.Random(5)
    pairs = [
        ('("ab")+', '"ab" ("ab")*'),
        ('"x"{2,4}', '"xx" "x"? "x"?'),
        ("[a-c]+", '("a" | "b" | "c")+'),
    ]
    for a, b in pairs:
        na, nb = regex.parse(a), regex.parse(b)
        for _ in range(200):
            s = bytes(rnd.choice(b"abcx") for _ in range(rnd.randint(0, 9)))
            assert oracle.matches(na, s) == oracle.matches(nb, s), (a, b, s)


def test_the_parser_is_total_on_random_text():
    """L1: every input ends in a node or a RegexError -- never another exception."""
    rnd = random.Random(1)
    atoms = [
        '"a"',
        '"\\x41"',
        "[a-z]",
        "[^\\n]",
        ".",
        "(",
        ")",
        "|",
        "*",
        "+",
        "?",
        "{2}",
        "{1,}",
        "{0,3}",
        '"',
        "[",
        "]",
        "\\",
        "-",
        "^",
        "F",
        " ",
        "/*",
        "*/",
        "//",
    ]
    frags = {"F": regex.parse('"f"')}
    for _ in range(3000):
        text = "".join(rnd.choice(atoms) for _ in range(rnd.randint(0, 12)))
        try:
            regex.parse(text, fragments=frags)
        except RegexError:
            pass
