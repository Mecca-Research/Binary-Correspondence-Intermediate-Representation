"""The regular expressions of XML Schema part 2, Appendix F, as CDDL's `.regexp` takes them
(`bcir/formats/xsd_regex.py`; RFC 8610 §3.8.3).

* **Each production** has expressions with strings that they hold and strings that they do not, worked
  out from Appendix F, and spellings that other notations read and Appendix F does not are refused.
* **On what it shares with Python's `re`** (letters, `.`, classes, counts, branches, groups) random
  expressions hold the same strings there.
* **A string costs its length times the expression's parts**, whatever the expression repeats.

`tools/testing/faults/xsd-regex.json` breaks each of these.
"""

from __future__ import annotations

import os
import random
import re

from bcir.formats import xsd_regex as X

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

#: (production, expression, strings that it holds, strings that it does not)
HELD = (
    ("1 regExp", "", ("",), ("a",)),
    ("1 regExp", "ab|c|", ("ab", "c", ""), ("a", "abc", "ab|c|")),
    ("2 branch", "abc", ("abc",), ("ab", "abcd", "xabc", "abc\n")),
    ("3 piece", "ab?", ("a", "ab"), ("abb", "b")),
    ("4 quantifier", "a*b+", ("b", "aab", "abbb"), ("a", "", "ba")),
    ("5 quantity", "a{2}", ("aa",), ("a", "aaa")),
    ("5 quantity", "a{2,}", ("aa", "aaaaa"), ("a",)),
    ("5 quantity", "a{0,2}b{0}", ("", "a", "aa"), ("aaa", "ab")),
    ("5 quantity", "(ab){1,2}c", ("abc", "ababc"), ("c", "abababc")),
    ("5 quantity", "a{002}", ("aa",), ("a",)),
    ("9 atom", "(a|b)*c", ("c", "abbac"), ("abd", "")),
    ("9 atom", "()a((b))", ("ab",), ("a",)),
    ("9 atom", "(a*)*", ("", "aaa"), ("b",)),
    ("10 char", "^a$", ("^a$",), ("a",)),
    ("10 char", "a-b,:/&#<", ("a-b,:/&#<",), ("a",)),
    ("10 char", "\u20ac\U0001f600+", ("\u20ac\U0001f600\U0001f600",), ("\u20ac",)),
    ("37a wildcard", "..", ("ab", "\u20ac\U0001f600", "\t\0"), ("a", "a\n", "\ra")),
    ("12 charClassExpr", "[abc]", ("a", "c"), ("d", "", "ab")),
    ("13 posCharGroup", "[a-cx-z0]+", ("abcxyz0",), ("d", "w", "1", "-")),
    ("13 posCharGroup", "[-a]+", ("-a-",), ("b",)),
    ("13 posCharGroup", "[a-]+", ("-a-",), ("b",)),
    ("13 posCharGroup", "[-]", ("-",), ("",)),
    ("13 posCharGroup", "[a-c-]+", ("abc-",), ("d",)),
    ("13 posCharGroup", "[a^]+", ("a^",), ("b",)),
    ("13 posCharGroup", "[.?*+(){}|$]+", (".?*+(){}|$",), ("a", "\\")),
    ("14 negCharGroup", "[^a-c]", ("d", "\n", "-", "^"), ("a", "b", "")),
    ("14 negCharGroup", "[^^]", ("a",), ("^",)),
    ("14 negCharGroup", "[^\\s\\d]+", ("ab\u00a0",), ("a b", "a1", "\u0663")),
    ("16 charClassSub", "[a-z-[aeiou]]+", ("bcd",), ("bad", "-", "[")),
    ("16 charClassSub", "[a-z-[b-y-[m]]]+", ("amz",), ("b", "n")),
    ("16 charClassSub", "[^a-c-[x]]", ("d", "y"), ("a", "x")),
    ("16 charClassSub", "[a--[a]]", ("-",), ("a",)),
    ("17 charRange", "[!-~]+", ("!\"#$%&'()*+,-./~",), (" ", "\x7f")),
    ("17 charRange", "[\\t-\\r]+", ("\t\n\x0b\x0c\r",), (" ",)),
    ("17 charRange", "[a-a]", ("a",), ("b",)),
    ("24 SingleCharEsc", "\\n\\r\\t\\\\\\|\\.\\?\\*\\+\\(\\)\\{\\}\\-\\[\\]\\^", ("\n\r\t\\|.?*+(){}-[]^",), ("",)),
    ("25 catEsc", "\\p{Lu}+", ("AB\u00c9",), ("Ab", "")),
    ("25 catEsc", "\\p{L}\\p{N}", ("a1", "\u00c9\u0663", "x\u00bd"), ("1a", "a_")),
    ("26 complEsc", "\\P{L}+", ("12 _",), ("a", "1a")),
    ("26 complEsc", "[\\P{L}b]+", ("1b",), ("a",)),
    ("37 MultiCharEsc", "\\s+", (" \t\n\r",), ("\x0b", "\u00a0", "a")),
    ("37 MultiCharEsc", "\\S+", ("a\u00a0",), ("a b",)),
    ("37 MultiCharEsc", "\\d+", ("09\u0663",), ("a", "\u00bd", "")),
    ("37 MultiCharEsc", "\\D", ("a", "\u00bd"), ("1",)),
    ("37 MultiCharEsc", "\\w+", ("aZ0\u00e9$+<\u0301",), ("-", "a b", "a,", "\u200b")),
    ("37 MultiCharEsc", "\\W+", ("- ,\u200b",), ("a", "$")),
    ("37 MultiCharEsc", "\\i\\c*", ("a:b-c.1", "_", ":x", "\u00e9\u00b7"), ("1a", "-a", ".", "a b", "\u00b7")),
    ("37 MultiCharEsc", "\\I\\C", ("1 ", "- "), ("a ", "1a")),
)  # fmt: skip

#: (expression, what of the refusal's words)
REFUSED = (
    ("a{2", "a count is {n}, {n,} or {n,m}"),
    ("a{,3}", "a count is {n}, {n,} or {n,m}"),
    ("a{ 2}", "a count is {n}, {n,} or {n,m}"),
    ("a{\u0662}", "a count is {n}, {n,} or {n,m}"),
    ("a{3,2}", "from the smaller number to the greater"),
    ("a**", "* stands for itself only as \\*"),
    ("a+?", "? stands for itself only as \\?"),
    ("?a", "? stands for itself only as \\?"),
    ("(*a)", "* stands for itself only as \\*"),
    ("(?:a)", "? stands for itself only as \\?"),
    ("{2}", "{ stands for itself only as \\{"),
    ("a}", "} stands for itself only as \\}"),
    ("a]", "] stands for itself only as \\]"),
    ("(a", "a ( is not closed"),
    ("a)", ") closes nothing"),
    ("a\\", "the escape \\ means nothing"),
    ("\\x41", "the escape \\x means nothing"),
    ("\\$", "the escape \\$ means nothing"),
    ("\\b", "the escape \\b means nothing"),
    ("\\u0041", "the escape \\u means nothing"),
    ("(a)\\1", "the escape \\1 means nothing"),
    ("\\pL", "the escape \\p means nothing"),
    ("\\p{lu}", "lu is no general category"),
    ("\\p{Cs}", "Cs is no general category"),
    ("\\p{IsGreek}", "the block IsGreek is not supported here"),
    ("[]", "a class has at least one character"),
    ("[^]", "a class has at least one character"),
    ("[a", "a [ is not closed"),
    ("[a[b]]", "[ stands for itself only as \\["),
    ("[[:alpha:]]", "[ stands for itself only as \\["),
    ("[a-b-c]", "a - stands for itself only at an end of a class"),
    ("[\\d-a]", "a - stands for itself only at an end of a class"),
    ("[c-a]", "a range runs from a character to one that is not before it"),
    ("[a-\\d]", "a range runs from a character to one that is not before it"),
    ("[+--]", "a range does not end with -"),
    ("[a-[b]c]", "a class ends behind what it leaves out"),
    ("(" * 65 + ")" * 65, "more than 64 groups or classes within one another"),
    ("[a-" * 65 + "[b]" + "]" * 65, "more than 64 groups or classes within one another"),
    ("a{65536}", "more than 65536 parts"),
    ("((a{99}){99}){99}", "more than 65536 parts"),
    ("a{" + "9" * 5000 + "}", "more than 65536 parts"),
)


def _refusal(text: str) -> str | None:
    try:
        X.regular(text)
    except X.RegexError as exc:
        return str(exc)
    return None


def test_each_production_holds_its_strings_and_no_others():
    for clause, text, held, not_held in HELD:
        expression = X.regular(text)
        for s in held:
            assert expression.matches(s), (clause, text, s)
        for s in not_held:
            assert not expression.matches(s), (clause, text, s)


def test_what_appendix_f_gives_no_meaning_is_refused():
    for text, words in REFUSED:
        said = _refusal(text)
        assert said is not None and words in said and len(said) < 250, (text[:60], words, said)


def _expression(r, depth: int = 0) -> str:
    """An expression that both notations read, and read alike, over the letters a to d."""
    kind = r.random()
    if depth < 3 and kind < 0.25:
        return "(" + "|".join(_expression(r, depth + 1) for _ in range(r.randint(1, 3))) + ")"
    if kind < 0.35:
        return "."
    if kind < 0.55:
        listed = "".join(r.sample("abcd", r.randint(1, 3)))
        return f"[{r.choice(('', '^'))}{r.choice((listed, 'a-c', 'b-d' + listed[:1]))}]"
    return r.choice("abcd")


def _some_expression(r) -> str:
    counts = ("", "", "", "*", "+", "?", "{2}", "{1,2}", "{0,1}", "{2,}")
    return "|".join(
        "".join(_expression(r) + r.choice(counts) for _ in range(r.randint(0, 4)))
        for _ in range(r.choice((1, 1, 2)))
    )


def test_it_holds_the_strings_that_pythons_expressions_hold():
    r = random.Random(4242)
    held = refused = 0
    for _ in range(4000 if _THOROUGH else 400):
        text = _some_expression(r)
        mine, other = X.regular(text), re.compile(text)
        for _ in range(20):
            s = "".join(r.choice("aabbcd") for _ in range(r.choice((0, 1, 1, 2, 2, 3, 3, 4, 5, 7))))
            want = other.fullmatch(s) is not None
            assert mine.matches(s) is want, (text, s, want)
            held, refused = held + want, refused + (not want)
    assert min(held, refused) > 1000, (held, refused)


def _counted(expression) -> list:
    """How many states the expression is in at each character that it reads from now on."""
    reached, counts = expression.reached, []

    def counting(states):
        now = reached(states)
        counts.append(len(now))
        return now

    expression.reached = counting
    return counts


def test_a_string_costs_its_length_times_the_parts():
    """Each of these makes a matcher that goes back try ways whose number doubles with a character."""
    for text in ("(a|a)*b", "(a*)*b", "(a?){30}a{30}b", "(a+a+)+b", "(.*a){12}b"):
        expression = X.Regular(text)
        counts = _counted(expression)
        assert not expression.matches("a" * 3000), text
        assert expression.matches("a" * 3000 + "b") or "{" in text, text
        assert max(counts) <= len(expression.to), (text, max(counts))
