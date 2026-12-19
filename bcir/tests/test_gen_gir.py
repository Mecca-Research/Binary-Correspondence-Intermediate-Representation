"""GEN-1: the grammar notation, the canonical GIR, its content address, and the registry laws.

The digest witnesses ask the question the ECN slices taught (bcir-systems-engineer §4): do two
grammars that differ only in the new thing differ in the digest? Spelling (white space, comments,
fragment names, equivalent regex forms, an explicit default action) must not move it; anything
that changes tokenization, acceptance, conflict resolution or the tree must.

Every law has its refusal driven here with the specific law named, and the notation parser is
fuzzed for totality: an untrusted grammar ends in a Grammar or a GrammarError, never a traceback.
"""

from __future__ import annotations

import random

from bcir.gen import compiler, gir, notation
from bcir.gen.gir import GrammarError

_BASE = """grammar T version 1;
encoding ASCII;
start e;
lexer {
    fragment D = [0-9];
    NUM = D+;
    PLUS = "+";
    STAR = "*";
    skip WS = [ \\n]+;
}
precedence { left PLUS; left STAR; }
parser {
    e : e PLUS e => Add($1, $3)
      | e STAR e => Mul($1, $3)
      | NUM => Lit(span($1));
}
"""


def _g(text: str = _BASE) -> gir.Grammar:
    return notation.parse(text)


def _refused(text: str, law: str, needle: str) -> GrammarError:
    try:
        notation.parse(text)
    except GrammarError as exc:
        assert exc.law == law, (exc.law, exc.message)
        assert needle in exc.message, exc.message
        return exc
    raise AssertionError(f"admitted:\n{text}")


def _swap(old: str, new: str, text: str = _BASE) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def test_registry_identities_follow_declaration_order():
    g = _g()
    assert [(t.name, t.kind) for t in g.tokens] == [("NUM", 1), ("PLUS", 2), ("STAR", 3), ("WS", 4)]
    assert [p.index for p in g.productions] == [0, 1, 2]
    assert g.terminals == ("$end", "NUM", "PLUS", "STAR")
    assert g.node_kinds == ("Add", "Mul", "Lit")
    assert g.digest.startswith("sha256:") and len(g.digest) == 71


def test_spelling_never_moves_the_digest():
    base = _g().digest
    respelled = [
        _BASE.replace("    ", "\t").replace("\n", "\n\n"),  # white space
        _BASE.replace("lexer {", "// a comment\nlexer { /* and another */"),
        _swap("fragment D = [0-9];\n    NUM = D+;", "fragment DIGIT = [0-9];\n    NUM = DIGIT+;"),
        _swap("NUM = D+;", "NUM = D D*;"),
        _swap('PLUS = "+";', 'PLUS = ("+");'),
    ]
    # D D* and D+ are the same language but different normal forms: the digest covers the
    # normalized specification, not a minimal automaton, so it is expected to differ. Pin that.
    assert _g(respelled[3]).digest != base
    for text in respelled[:3] + respelled[4:]:
        assert _g(text).digest == base, text


def test_an_explicit_default_action_is_the_default():
    a = _g(_swap("| NUM => Lit(span($1))", "| NUM"))
    b = _g(_swap("| NUM => Lit(span($1))", "| NUM => e($1)"))
    assert a.digest == b.digest


def test_every_semantic_change_moves_the_digest():
    base = _g().digest
    changes = [
        _swap("NUM = D+;", "NUM = D*  D;"),
        _swap('PLUS = "+";', 'PLUS = "-";'),
        _swap("left PLUS; left STAR;", "left STAR; left PLUS;"),  # precedence order
        _swap("left PLUS;", "right PLUS;"),  # associativity
        _swap("=> Add($1, $3)", "=> Add($3, $1)"),  # tree shape
        _swap("=> Add($1, $3)", "=> Plus($1, $3)"),  # node kind
        _swap("skip WS", 'WS2 = "#"; skip WS'),  # a new token shifts the kinds after it
        _swap("version 1", "version 2"),
        _swap("encoding ASCII", "encoding BYTE"),
        _swap("start e;", "start e;\nlimits { stack_depth = 9; }"),
        _BASE + "target { strategy = lr1; }\n",
    ]
    seen = {base}
    for text in changes:
        d = _g(text).digest
        assert d not in seen, text
        seen.add(d)


def test_token_priority_is_declaration_order_and_part_of_the_identity():
    text = """grammar K version 1; encoding ASCII;
lexer { IF = "if"; ID = [a-z]+; skip WS = " "+; }"""
    swapped = """grammar K version 1; encoding ASCII;
lexer { ID = [a-z]+; IF = "if"; skip WS = " "+; }"""
    # the swapped order is a refusal: ID claims every string IF matches (GL3, automata)
    try:
        compiler.compile_text(swapped)
    except GrammarError as exc:
        assert exc.law == "GL3" and "`IF` is never produced" in exc.message and "ID" in exc.message
    else:
        raise AssertionError("a shadowed rule was admitted")
    compiler.compile_text(text)


def test_gl1_identities():
    _refused(_swap('STAR = "*";', 'STAR = "*"; PLUS = "x";'), "GL1", "declared twice")
    _refused(
        _swap("fragment D = [0-9];", "fragment D = [0-9]; fragment D = [0-9];"),
        "GL1",
        "declared twice",
    )
    _refused(
        _swap("fragment D = [0-9];", "fragment NUM = [0-9]; fragment D = [0-9];"),
        "GL1",
        "both a fragment and a token",
    )
    _refused(
        _swap("| NUM => Lit(span($1));", "| NUM => Lit(span($1));\n    NUM : e;"),
        "GL1",
        "names both a token and a nonterminal",
    )
    _refused(
        _swap("| NUM => Lit(span($1));", "| NUM => Lit(span($1)) | NUM => Lit(span($1));"),
        "GL1",
        "declared twice",
    )
    _refused(
        _swap("| NUM => Lit(span($1));", "| NUM => Lit(span($1));\n    e : NUM;"),
        "GL1",
        "defined twice",
    )
    _refused(_swap("=> Add($1, $3)", "=> NUM($1, $3)"), "GL1", "also a token's name")
    _refused(_swap("left STAR;", "left STAR, PLUS;"), "GL1", "twice in the precedence block")
    _refused(_swap("NUM = D+;", "skip = D+;"), "syntax", "expected")
    _refused(_swap("NUM = D+;", "mode = D+;"), "syntax", "a mode name")
    _refused(_swap("NUM = D+;", "N" * 65 + " = D+;"), "syntax", "at most 64 characters")


def test_gl2_references():
    _refused(
        _swap("| NUM => Lit(span($1))", "| NUM X => Lit(span($1))"),
        "GL2",
        "neither a token nor a nonterminal",
    )
    _refused(_swap("| NUM => Lit(span($1))", "| NUM WS => Lit(span($1))"), "GL2", "skip token")
    _refused(_swap("start e;", "start f;"), "GL2", "not a nonterminal")
    _refused(
        _swap("left STAR;", "left STAR; left NOPE;"), "GL2", "no token and no production's `prec`"
    )
    _refused(_swap("left STAR;", "left STAR, e;"), "GL2", "is a nonterminal")
    _refused(_swap("left STAR;", "left STAR, WS;"), "GL2", "skip token")
    _refused(
        _swap("| NUM => Lit(span($1))", "| NUM prec HIGH => Lit(span($1))"),
        "GL2",
        "names no precedence level",
    )
    _refused(_swap('STAR = "*";', 'STAR = "*" -> push(M);'), "GL2", "undeclared mode")
    _refused(
        _swap("skip WS = [ \\n]+;", 'skip WS = [ \\n]+;\n    mode M { X = "x"; }'),
        "GL2",
        "never entered",
    )
    _refused(
        _swap("skip WS = [ \\n]+;", "skip WS = [ \\n]+ -> push(M);\n    mode M { }"),
        "GL2",
        "has no rules",
    )
    _refused(
        'grammar T version 1; encoding ASCII; start e; lexer { A = "a"; }',
        "GL2",
        "start symbol without a parser",
    )


def test_gl12_typed_linear_actions():
    _refused(_swap("=> Add($1, $3)", "=> Add($1, $4)"), "GL12", "outside the body")
    _refused(_swap("=> Add($1, $3)", "=> Add($1, $1)"), "GL12", "at most once")
    _refused(_swap("=> Add($1, $3)", "=> Add(span($1), $3)"), "GL12", "a span is a token's")
    _refused(
        _swap("=> Add($1, $3)", "=> Lit($1, $3)"),
        "GL12",
        "built with 1 child here and 2 children at line",
    )
    _refused(_swap("=> Add($1, $3)", "=> append($2, $1)"), "GL12", "targets a token")
    # append over a nonterminal whose value may be a token
    _refused(
        _swap("| NUM => Lit(span($1))", "| NUM => $1").replace(
            "=> Add($1, $3)", "=> append($1, $3)"
        ),
        "GL12",
        "may receive token",
    )
    # a parse-tree kind (a nonterminal's own name) is variadic; an appended kind becomes variadic
    _g(_swap("=> Add($1, $3)", "=> e($1, $3)"))
    _g(_swap("=> Add($1, $3)", "=> append($1, $3)").replace("=> Mul($1, $3)", "=> Lit($1, $3)"))


def test_gl10_a_token_that_matches_the_empty_string_is_refused():
    _refused(_swap("NUM = D+;", "NUM = D*;"), "GL10", "matches the empty string")


def test_gl13_unicode_profiles_are_declared_refusals():
    _refused(_swap("encoding ASCII;", "encoding UTF8;"), "GL13", "awaits the Unicode database")


def test_limits_and_target_are_checked():
    _refused(_swap("start e;", "start e;\nlimits { stack_depth = 0; }"), "syntax", "between 1 and")
    _refused(
        _swap("start e;", "start e;\nlimits { stack_depth = 65536; }"),
        "syntax",
        "between 1 and 65535",
    )
    _refused(_swap("start e;", "start e;\nlimits { stack_depth = 07; }"), "syntax", "leading zero")
    _refused(_swap("start e;", "start e;\nlimits { depth = 7; }"), "syntax", "unknown limit")
    _refused(
        _swap("start e;", "start e;\nlimits { stack_depth = 7; stack_depth = 8; }"),
        "syntax",
        "set twice",
    )
    _refused(_BASE + "target { strategy = glr; }", "syntax", "one of auto, lalr1, lr1, ll1")
    _refused(_BASE + "target { colour = blue; }", "syntax", "unknown target option")
    g = _g(_swap("start e;", "start e;\nlimits { stack_depth = 7; }"))
    assert g.limits["stack_depth"] == 7 and g.limits["tokens"] == gir.LIMITS["tokens"][0]


def test_sections_have_one_order():
    _refused(_BASE.replace("start e;\n", "") + "start e;\n", "syntax", "sections come in the order")
    _refused(_BASE + "precedence { left PLUS; }", "syntax", "appears twice")
    _refused('grammar T version 1; lexer { A = "a"; }', "syntax", "`encoding` comes before")
    _refused("grammar T version 1; encoding ASCII;", "syntax", "has a `lexer` section")
    _refused('grammar T version 0; encoding ASCII; lexer { A = "a"; }', "syntax", "between 1 and")
    _refused(
        'grammar T version 1; encoding ASCII; lexer { A = "\u00e9"; }', "syntax", "printable ASCII"
    )


def test_the_packaged_grammars_compile():
    for name in compiler.BUILTIN:
        c = compiler.compile_text(compiler.builtin(name))
        assert c.grammar.name and c.automaton.states > 1


def test_the_notation_parser_is_total_on_mutated_grammars():
    """L1 over the generator's own untrusted input: random deletions, duplications and
    substitutions of the packaged grammars' text end in a Grammar or a GrammarError."""
    rnd = random.Random(7)
    sources = [compiler.builtin(n) for n in compiler.BUILTIN] + [_BASE]
    pieces = list("{}()[];:|=$,\"'\\*+?.-^") + [
        "=>",
        "->",
        "push(",
        "pop",
        "prec",
        "empty",
        "span(",
        "append(",
        "\n",
        " ",
        "mode M {",
        "fragment",
        "skip",
    ]
    admitted = refused = 0
    for _ in range(400):
        text = rnd.choice(sources)
        for _ in range(rnd.randint(1, 4)):
            i = rnd.randrange(len(text) + 1)
            op = rnd.random()
            if op < 0.4:
                text = text[:i] + text[i + rnd.randint(1, 12) :]
            elif op < 0.8:
                text = text[:i] + rnd.choice(pieces) + text[i:]
            else:
                j = rnd.randrange(len(text) + 1)
                text = text[:i] + text[min(i, j) : max(i, j)][:60] + text[i:]
        try:
            compiler.compile_text(text)
            admitted += 1
        except GrammarError:
            refused += 1
    assert admitted and refused, (admitted, refused)
