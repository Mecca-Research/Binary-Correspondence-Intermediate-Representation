"""Migration rung M4: X.680's lexical items as a BCIR-GEN grammar, held to the hand-written lexer.

`bcir/gen/grammars/asn1_lexical.bgr` is generated-language source; `bcir/frontends/asn1/lexer.py`
is the hand-written X.680 clause 12 lexer the ASN.1 front end has always used. They are written
from the same clauses by different methods, so they are each other's differential: every module
of the IF-1 real-world corpus (bcir/frontends/asn1/testdata/corpus/, pinned by SHA-256), plus the
front end's own test modules, must tokenize to the same kinds at the same positions with the same
word text. The three rules that make X.680 unusual -- `--` comments that end at the next `--`,
nesting `/* */` comments, and hyphens that continue a word only before a letter or digit -- are
driven case by case as well, because a construct absent from the corpus is untested (#687-#689).
"""

from __future__ import annotations

import os
import random

from bcir.frontends.asn1 import corpus
from bcir.frontends.asn1 import lexer as hand
from bcir.gen import compiler, regex
from bcir.gen.lexer import Status, tokenize, tokenize_chunked

_PUNCT_NAMES = {
    "::=": "ASSIGN",
    "...": "ELLIPSIS",
    "[[": "LVERSION",
    "]]": "RVERSION",
    "..": "RANGE",
    "{": "LBRACE",
    "}": "RBRACE",
    "<": "LESS",
    ">": "GREATER",
    ",": "COMMA",
    ".": "DOT",
    "/": "SOLIDUS",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "-": "HYPHEN",
    ":": "COLON",
    "=": "EQUALS",
    ";": "SEMICOLON",
    "@": "AT",
    "|": "BAR",
    "!": "EXCLAMATION",
    "^": "CIRCUMFLEX",
}
_WORDS = {"typereference", "identifier", "number", "fieldreference", "reserved", "punct"}

_COMPILED = None


def _c():
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = compiler.compile_text(compiler.builtin("asn1_lexical"))
    return _COMPILED


def _reserved_name(word: str) -> str:
    return "R_" + word.upper().replace("-", "_")


def _hand(text: str):
    """The hand lexer's tokens as (name, line, column, text-or-None), or the string "error"."""
    try:
        toks = hand.tokenize(text)
    except hand.Asn1SyntaxError:
        return "error"
    out = []
    for t in toks:
        if t.kind == "end":
            continue
        if t.kind == "reserved":
            name = _reserved_name(t.text)
        elif t.kind == "punct":
            name = _PUNCT_NAMES[t.text]
        else:
            name = t.kind.upper()
        out.append((name, t.line, t.column, t.text if t.kind in _WORDS else None))
    return out


def _gen(text: str):
    """BCIR-GEN's tokens in the same shape, positions mapped from octets to (line, column)."""
    data = text.encode("utf-8")
    c = _c()
    toks, status, _ = tokenize(c.lex, data)
    if status != Status.COMPLETE:
        return "error"
    char_of = [0] * (len(data) + 1)
    k = 0
    for i, ch in enumerate(text):
        for _ in range(len(ch.encode("utf-8"))):
            char_of[k] = i
            k += 1
    char_of[k] = len(text)
    line_starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    out = []
    li = 0
    for t in toks:
        name = c.lex.names[t.kind]
        if name == "LEADING_ZERO":
            return "error"  # classified for the parser; the hand lexer refuses it here
        at = char_of[t.begin]
        while li + 1 < len(line_starts) and line_starts[li + 1] <= at:
            li += 1
        word = None
        if name not in ("CSTRING", "BSTRING", "HSTRING"):
            word = data[t.begin : t.begin + t.length].decode("utf-8")
        out.append((name, li + 1, at - line_starts[li] + 1, word))
    return out


def _corpus_texts():
    texts = [(m.key, m.text) for m in corpus.load_vendored()]
    testdata = os.path.join(os.path.dirname(hand.__file__), "testdata")
    for name in sorted(os.listdir(testdata)):
        if name.endswith(".asn1"):
            with open(os.path.join(testdata, name), encoding="utf-8") as f:
                texts.append((name, f.read()))
    return texts


def test_the_reserved_words_and_punctuation_are_the_hand_lexers():
    g = _c().grammar
    literal = {t.name: regex.to_text(t.pattern) for t in g.tokens}
    reserved = {t[1:-1] for name, t in literal.items() if name.startswith("R_")}
    assert reserved == set(hand.RESERVED)
    assert all(_reserved_name(w) in literal for w in hand.RESERVED)
    punct = {literal[n][1:-1]: n for n in _PUNCT_NAMES.values()}
    assert set(punct) == set(hand._PUNCTUATION) and punct == {k: v for k, v in _PUNCT_NAMES.items()}


def test_every_corpus_module_tokenizes_as_the_hand_lexer_does():
    texts = _corpus_texts()
    assert len(texts) >= 40, len(texts)
    total = 0
    for key, text in texts:
        want = _hand(text)
        assert want != "error", key
        got = _gen(text)
        assert got == want, (
            key,
            next((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b)
            if got != "error"
            else got,
        )
        total += len(want)
    assert total > 30000, total


def test_a_corpus_module_scans_alike_in_any_split():
    rnd = random.Random(6)
    c = _c()
    for key, text in _corpus_texts()[:6]:
        data = text.encode("utf-8")
        batch = tokenize(c.lex, data)
        assert batch[1] == Status.COMPLETE, key
        for sizes in ([1], [rnd.randint(1, 9) for _ in range(5)], [4096]):
            assert tokenize_chunked(c.lex, data, sizes) == batch, (key, sizes)


def test_the_three_unusual_rules_case_by_case():
    cases = [
        # 12.6.3: `--` ends at the next `--` or the end of the line
        "a -- c -- b",
        "a -- c - - b\nc",
        "a ---b\nc",
        "a ----b",
        "a -----b",
        "a --\nb",
        "a --",
        "a -- x -",
        "a -- x --- b",
        # 12.6.4: block comments nest
        "/* a /* b */ c */ X",
        "/**/X",
        "/* * / */Y",
        "/*/ x */Z",
        "A /* -- */ B",
        "A -- /* \nB */",
        # 12.2/12.3: a hyphen continues a word only before a letter or digit
        "a-b",
        "a--b",
        "a-",
        "a-1",
        "A-B-C",
        "A-",
        "A--B",
        "x-y-1",
        "SEQUENCE-X SEQUENCEX SEQUENCE",
        "MINUS-INFINITY MINUS-INFINITYX",
        "a_b A_B",
        # numbers, strings, field references
        "0 10 007",
        '"" "a""b" "\n"',
        "'0101'B '01 01'b 'AF'H ''H",
        "&Field &f & x",
        "::= ... .. . [[ ]] [ ] ",
    ]
    for text in cases:
        assert _gen(text) == _hand(text), (text, _gen(text), _hand(text))


def test_errors_are_errors_on_both():
    for text in ["/* open", "/* a /* b */", "*/", "'01'X", '"open', "a \x01 b", "#", "a ` b"]:
        assert _hand(text) == "error", text
        assert _gen(text) == "error", text


def test_nesting_depth_is_a_budget():
    c = _c()
    deep = b"/*" * 64 + b"*/" * 64
    assert tokenize(c.lex, deep)[1:] == (Status.COMPLETE, 0)
    too_deep = b"/*" * 65 + b"*/" * 65
    assert tokenize(c.lex, too_deep)[1:] == (Status.LIMIT, 128)
