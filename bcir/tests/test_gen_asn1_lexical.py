"""Migration rung M4: X.680's lexical items as a BCIR-GEN grammar, held to the hand-written lexer.

`bcir/gen/grammars/asn1_lexical.bgr` is generated-language source; `bcir/frontends/asn1/lexer.py`
is the hand-written X.680 clause 12 lexer the ASN.1 front end has always used. They are written
from the same clauses by different methods, so they are each other's differential: every module
of the IF-1 real-world corpus (bcir/frontends/asn1/testdata/corpus/, pinned by SHA-256), plus the
front end's own test modules, must tokenize to the same kinds at the same positions with the same
word text. The three rules that make X.680 unusual -- `--` comments that end at the next `--`,
nesting `/* */` comments, and hyphens that continue a word only before a letter or digit -- are
driven case by case as well, and so is what no corpus module has (the other newlines, the no-break
space and hyphen, a control character in a string, a realnumber), with random strings of all of it,
because a construct absent from the corpus is untested (#687-#689).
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
    """BCIR-GEN's tokens in the same shape, positions mapped from octets to (line, column). Two
    things the grammar leaves to its parser are done here as the parser would: a name's NON-BREAKING
    HYPHEN is a HYPHEN-MINUS (11.8), and a NUMBER with a DOT right after it is the realnumber `5.`."""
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
    number_ends = None  # the octet after the last token, when that is a NUMBER
    for t in toks:
        name = c.lex.names[t.kind]
        if name == "LEADING_ZERO":
            return "error"  # classified for the parser; the hand lexer refuses it here
        at = char_of[t.begin]
        while li + 1 < len(line_starts) and line_starts[li + 1] <= at:
            li += 1
        if name == "DOT" and number_ends == t.begin:
            out[-1] = ("REALNUMBER", *out[-1][1:3], None)
            number_ends = None
            continue
        word = None
        if name not in ("CSTRING", "BSTRING", "HSTRING", "REALNUMBER"):
            word = data[t.begin : t.begin + t.length].decode("utf-8").replace("\u2011", "-")
        out.append((name, li + 1, at - line_starts[li] + 1, word))
        number_ends = t.begin + t.length if name == "NUMBER" else None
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
    reserved = {name for name in literal if name.startswith("R_")}
    assert reserved == {_reserved_name(w) for w in hand.RESERVED}
    for word in hand.RESERVED:  # in either hyphen (11.8), and no longer word beside it
        want = [(_reserved_name(word), 1, 1, word)]
        assert _gen(word) == _gen(word.replace("-", "\u2011")) == _hand(word) == want, word
        assert [t[0] for t in _gen(word + "X")] == ["TYPEREFERENCE"], word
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
        "a-_b",
        "&a_b",
        # 11.8: the NON-BREAKING HYPHEN is a hyphen in a name, and starts no comment
        "a\u2011b A\u2011B a\u2011-b",
        "a\u2011",
        "\u2011\u2011 a",
        "a \u2011 b",
        "MINUS\u2011INFINITY NOT-A\u2011NUMBER",
        # 12.1.6: each of the newlines ends a comment, and the NO-BREAK SPACE is white space
        "a -- c\vb",
        "a -- c\fb",
        "a -- c\rb",
        "a\u00a0b -- c\u00a0d\n'01\u00a010'B",
        "a\u2003b",
        # numbers, strings, field references
        "0 10 007",
        '"" "a""b" "\n"',
        "'0101'B '01 01'B 'AF'H ''H",
        "'01'b",
        "'AF'h",
        "'af'H",
        "&Field &f & x",
        "::= ... .. . [[ ]] [ ] ",
        # 12.9: a realnumber, and the zeros that are spelled `0` alone
        "1.5 1.50 2E-3 2e3 1.E5 0.5 0.05E1 5. 0.",
        "0..5 1...5 5..7 1.5.3 1.x 1.5E 2E- 1.-5",
        "0.0",
        "0E5",
        "0.e5",
        "0.00E5",
        "00.5",
        "007E1",
        # 12.14.1: no control character in a cstring, C1 among them; anything else is a character
        '"\t\n\v\f\r \u00a0\u00ff\u0100\uffff\U0001f600"',
        '"\x07"',
        '"\x7f"',
        '"\u0080"',
        '"\u009f"',
    ]
    for text in cases:
        assert _gen(text) == _hand(text), (text, _gen(text), _hand(text))


def test_random_strings_of_the_unusual_characters_scan_alike():
    pieces = ["a", "B", "MINUS", "INFINITY", "1", "0", "50", ".", "..", "e", "E5", "-", "--", "_"]
    pieces += [
        "MINUS\u2011INFINITY",
        "\u2011",
        " ",
        "\u00a0",
        "\n",
        "\v",
        "\f",
        "\r",
        "/*",
        "*/",
        '"',
        '""',
        "'",
        "'B",
    ]
    pieces += ["'H", "F", "\x07", "\u0085", "\u0100", "\U0001f600", "&", "[", "]", ":", "="]
    rnd = random.Random(12)
    kinds = set()
    refused = 0
    for _ in range(4000):
        text = "".join(rnd.choice(pieces) for _ in range(rnd.randint(1, 9)))
        want = _hand(text)
        assert _gen(text) == want, (text, _gen(text), want)
        refused += want == "error"
        kinds |= set() if want == "error" else {t[0] for t in want}
    assert 1000 < refused < 3500, refused
    assert kinds >= {"REALNUMBER", "CSTRING", "BSTRING", "R_MINUS_INFINITY", "FIELDREFERENCE"}, (
        kinds
    )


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
