"""GEN-3: the lexer's automata -- partition, subset construction, minimization, backup, refusals.

The scanner under test is Thompson -> subset -> Moore -> longest match; the oracle it is held to
(`gen_oracles.reference_tokens`) builds no automaton at all (Brzozowski derivatives over the
regex AST), so the two share no step that could share a misreading. Minimality is checked by a
third algorithm (table filling), not by running the minimizer twice.
"""

from __future__ import annotations

import itertools
import random

from bcir.gen import automata, compiler, notation
from bcir.gen.gir import GrammarError
from bcir.gen.lexer import LexTables, tokenize
from bcir.tests import gen_oracles as oracle

TRICKY = """grammar Tricky version 1;
encoding ASCII;
lexer {
    A       = "a";
    ABCD    = "abcd";
    ABX     = ("ab")+ "x";
    IF      = "if";
    ID      = [a-z]+;
    COMMENT = "/*" ([^*] | "*"+ [^*/])* "*"+ "/";
    SLASH   = "/";
    STAR    = "*";
    NUM     = [0-9]+ ("." [0-9]+)?;
    DOT     = ".";
    skip WS = " "+;
}
"""

MODES = """grammar Modes version 1;
encoding ASCII;
limits { mode_depth = 3; }
lexer {
    OPEN    = "{" -> push(INNER);
    WORD    = [a-z]+;
    QUOTE   = "\\"" -> mode(STR);
    skip WS = " "+;
    mode INNER {
        CLOSE    = "}" -> pop;
        NUM      = [0-9]+;
        OPEN2    = "{" -> push(INNER);
        skip IWS = " "+;
    }
    mode STR {
        TEXT = [^\\"\\\\]+;
        ESC  = "\\\\" [nt\\"];
        ENDQ = "\\"" -> mode(INITIAL);
    }
}
"""


def _lexer(text: str) -> str:
    return f"grammar L version 1;\nencoding ASCII;\nlexer {{\n{text}\n}}\n"


def _compiled(text: str):
    return compiler.compile_text(text)


def _grammars():
    return {
        "arithmetic": compiler.builtin("arithmetic"),
        "json": compiler.builtin("json"),
        "tricky": TRICKY,
        "modes": MODES,
    }


def test_the_partition_is_the_coarsest_refinement_with_canonical_ids():
    rnd = random.Random(3)
    for _ in range(40):
        masks = []
        for _ in range(rnd.randint(1, 6)):
            lo = rnd.randrange(256)
            hi = rnd.randrange(lo, min(256, lo + rnd.choice((1, 3, 40, 200))))
            masks.append(((1 << (hi + 1)) - 1) & ~((1 << lo) - 1))
        p = automata.partition(masks)
        for a, b in itertools.combinations(range(256), 2):
            agree = all((m >> a & 1) == (m >> b & 1) for m in masks)
            assert (p.classes[a] == p.classes[b]) == agree, (a, b)
        lows = [(m & -m).bit_length() - 1 for m in p.members]
        assert lows == sorted(lows) and lows[0] == 0  # ids follow each class's lowest octet
        for cid, m in enumerate(p.members):
            assert p.representative(cid) == lows[cid]
            assert all(p.classes[o] == cid for o in range(256) if m >> o & 1)
        assert sum(bin(m).count("1") for m in p.members) == 256


def test_the_dfa_scan_is_the_reference_scan():
    """The scanner on the minimal DFA against the derivative oracle: same tokens, same verdict,
    same offset, on random inputs drawn from the octets each grammar's patterns mention."""
    rnd = random.Random(11)
    for name, text in _grammars().items():
        c = _compiled(text)
        alphabet = oracle.symbols_of(c.grammar)
        for _ in range(400):
            data = oracle.random_input(rnd, alphabet, rnd.randint(0, 32))
            toks, status, offset = tokenize(c.lex, data)
            got = ([(t.kind, t.begin, t.length) for t in toks], status.name, offset)
            assert got == oracle.reference_tokens(c.grammar, data), (name, data)


def test_the_dfa_scan_is_the_reference_scan_on_valid_text():
    """Random inputs are mostly errors; these are token sequences, so the long paths run too."""
    rnd = random.Random(12)
    samples = {
        "tricky": [
            b"a",
            b"abcd",
            b"abc",
            b"ababx",
            b"abab",
            b"if",
            b"iff",
            b"/* x */",
            b"/**/",
            b"/",
            b"*",
            b"1.5",
            b"1.",
            b".",
            b" ",
        ],
        "modes": [b"{", b"}", b"12", b"abc", b'"', b"xy", b"\\n", b" "],
        "arithmetic": [b"1", b"23", b"+", b"-", b"*", b"/", b"(", b")", b" ", b"\t\n"],
        "json": [
            b'"a"',
            b'"\\u00e9"',
            b'"\xc3\xa9"',
            b'"\xed\xa0\x80"',
            b"-0",
            b"1.5e+3",
            b"01",
            b"1.",
            b"true",
            b"nul",
            b"{",
            b"}",
            b"[",
            b"]",
            b":",
            b",",
            b" ",
        ],
    }
    for name, words in samples.items():
        c = _compiled(_grammars()[name])
        for _ in range(300):
            data = b"".join(rnd.choice(words) for _ in range(rnd.randint(1, 8)))
            toks, status, offset = tokenize(c.lex, data)
            got = ([(t.kind, t.begin, t.length) for t in toks], status.name, offset)
            assert got == oracle.reference_tokens(c.grammar, data), (name, data)


def _table_filling_distinguishes_every_pair(dfa: automata.ModeDfa) -> bool:
    n, k = dfa.size, len(dfa.trans[0])
    marked = {(p, q) for p in range(n) for q in range(p + 1, n) if dfa.accept[p] != dfa.accept[q]}
    changed = True
    while changed:
        changed = False
        for p in range(n):
            for q in range(p + 1, n):
                if (p, q) in marked:
                    continue
                for c in range(k):
                    a, b = sorted((dfa.trans[p][c], dfa.trans[q][c]))
                    if a != b and (a, b) in marked:
                        marked.add((p, q))
                        changed = True
                        break
    return len(marked) == n * (n - 1) // 2


def test_minimization_is_minimal_and_language_preserving():
    for name, text in _grammars().items():
        c = _compiled(text)
        g, a = c.grammar, c.automaton
        for m, mode in enumerate(g.modes):
            rules = [t for t in g.tokens if t.mode == mode]
            raw, _ = automata.determinize(automata.thompson(rules, 1 << 20), a.partition, 1 << 16)
            small = a.mode_dfa(m)
            assert automata.equivalent(raw, a.partition, small, a.partition), (name, mode)
            assert automata.minimize(raw) == small, (name, mode)
            assert automata.minimize(small) == small
            assert _table_filling_distinguishes_every_pair(small), (name, mode)
            assert small.size <= raw.size
            # every state is reachable (canonical numbering is a breadth-first walk from 1)
            seen, todo = {1}, [1]
            while todo:
                s = todo.pop()
                for t in small.trans[s]:
                    if t not in seen:
                        seen.add(t)
                        todo.append(t)
            assert seen | {0} == set(range(small.size)), (name, mode)


def test_the_joined_automaton_shares_one_dead_state():
    c = _compiled(MODES)
    a = c.automaton
    assert a.trans[automata.DEAD] == (automata.DEAD,) * a.partition.count and a.accept[0] == 0
    assert len(set(a.starts)) == len(a.modes) == 3
    assert a.states == 1 + sum(a.mode_dfa(m).size - 1 for m in range(3))


def test_equivalence_is_exact():
    def dfa(text):
        c = _compiled(_lexer(text))
        return c.automaton.mode_dfa(0), c.automaton.partition

    same = [
        ("X = [a-c]+;", 'X = ("a" | "b" | "c") [a-c]*;'),
        ('X = "ab" | "ac";', 'X = "a" [bc];'),
        ('X = "a"{2,3};', 'X = "aa" "a"?;'),
    ]
    for left, right in same:
        assert automata.equivalent(*dfa(left), *dfa(right)), (left, right)
    differ = [
        ("X = [a-c]+;", "X = [a-d]+;"),
        ("X = [a-c]+;", "X = [a-c]*  [a-c] [a-c];"),
        ('X = [a-c]+; Y = "d";', 'Y = "d"; X = [a-c]+;'),  # same language, other token kinds
    ]
    for left, right in differ:
        assert not automata.equivalent(*dfa(left), *dfa(right)), (left, right)


def test_spellings_of_one_language_compile_to_one_automaton():
    """Canonical numbering: grammars whose normal forms (and digests) differ but whose
    languages agree produce the identical automaton, state for state."""
    a = _compiled(_lexer('fragment D = [0-9];\nNUM = D+;\nskip WS = " ";'))
    b = _compiled(_lexer('fragment D = [0-9];\nNUM = D D*;\nskip WS = " ";'))
    assert a.grammar.digest != b.grammar.digest
    assert (a.automaton.trans, a.automaton.accept, a.automaton.partition) == (
        b.automaton.trans,
        b.automaton.accept,
        b.automaton.partition,
    )
    assert a.lex.trans == b.lex.trans


def _empirical_backup(
    dfa: automata.ModeDfa, part: automata.Partition, alphabet: list[int], length: int
) -> int:
    """The most octets any string up to ``length`` drives the DFA past its last accept."""
    best = 0
    for n in range(1, length + 1):
        for word in itertools.product(alphabet, repeat=n):
            s, last, alive = 1, None, 0
            for i, octet in enumerate(word):
                s = dfa.trans[s][part.classes[octet]]
                if s == automata.DEAD:
                    break
                alive = i + 1
                if dfa.accept[s]:
                    last = alive
            if last is not None:
                best = max(best, alive - last)
    return best


def test_backup_bound_is_exact_and_tight():
    cases = [
        ('A = "a"; B = "abcd";', 2),
        ('A = "a"; B = "ab";', 0),
        ('NUM = [0-9]+ ("." [0-9]+)?;', 1),
        ('A = "a"; B = "abcdef";', 4),
        ('X = "x"; XYZ = "x" ("yy")+ "z";', None),
    ]
    for text, bound in cases:
        c = _compiled(_lexer(text))
        dfa, part = c.automaton.mode_dfa(0), c.automaton.partition
        assert c.automaton.backup == (bound,), (text, c.automaton.backup)
        alphabet = sorted({part.representative(k) for k in range(part.count)})
        seen = _empirical_backup(dfa, part, alphabet, 7)
        if bound is None:
            assert seen >= 5, (text, seen)  # it grows with the input
        else:
            assert seen == bound, (text, seen)


def test_an_unbounded_backup_is_refused_when_the_target_asks():
    text = _lexer('SLASH = "/";\nCOMMENT = "/*" ([^*] | "*"+ [^*/])* "*"+ "/";')
    assert _compiled(text).automaton.backup == (None,)
    try:
        _compiled(text + "target { backup = bounded; }\n")
    except GrammarError as exc:
        assert exc.law == "GL10" and "without bound" in exc.message
    else:
        raise AssertionError("an unbounded backup was admitted under backup = bounded")
    assert _compiled(compiler.builtin("json")).automaton.max_backup == 2


def test_gl3_a_shadowed_rule_is_refused_with_its_shadow():
    cases = [
        ('ID = [a-z]+; IF = "if";', "`IF` is never produced", "ID"),
        ('A = "x"; B = "y"; AB = [xy];', "`AB` is never produced", "A, B"),
        ('A = "x"+; B = "xx";', "`B`", "A"),
    ]
    for text, needle, shadow in cases:
        try:
            _compiled(_lexer(text))
        except GrammarError as exc:
            assert exc.law == "GL3" and needle in exc.message and exc.message.endswith(shadow), (
                exc.message
            )
            assert exc.line, exc
        else:
            raise AssertionError(f"admitted {text}")
    # a rule that keeps one string of its own is produced: no refusal
    _compiled(_lexer('A = "x"; B = [xy];'))
    _compiled(_lexer('IF = "if"; ID = [a-z]+;'))
    # shadowing is per mode
    _compiled(_lexer('A = "x" -> push(M);\nmode M { B = "x" -> pop; }'))


def test_gl16_the_generators_own_budgets_refuse_cleanly():
    big = _lexer('X = [ab]* "a" [ab]{12};')
    try:
        notation.parse(big.replace("lexer {", "limits { dfa_states = 1000; }\nlexer {"))
        _compiled(big.replace("lexer {", "limits { dfa_states = 1000; }\nlexer {"))
    except GrammarError as exc:
        # refused from inside the subset construction, at state 1000: a budget checked only on the
        # finished automaton has already paid for all 2^13 states (the lexer-wide check after it
        # bounds the modes' sum, and says so)
        assert (
            exc.law == "GL16" and "the DFA needs more than limits.dfa_states = 1000" in exc.message
        ), exc
    else:
        raise AssertionError("a 2^13-state subset construction fit in 1000 states")
    try:
        _compiled(
            _lexer('X = "abcdefghij";').replace("lexer {", "limits { nfa_states = 8; }\nlexer {")
        )
    except GrammarError as exc:
        assert exc.law == "GL16" and "nfa_states" in exc.message
    else:
        raise AssertionError("the NFA budget was not enforced")
    # the joined automaton is held to the same budget across modes
    modes = _lexer("A = [a-z]{3,6} -> push(M);\nmode M { B = [a-z]{3,6} -> pop; }")
    one = _compiled(modes).automaton
    per_mode = max(one.mode_dfa(m).size for m in range(2))
    try:
        _compiled(modes.replace("lexer {", f"limits {{ dfa_states = {per_mode + 1}; }}\nlexer {{"))
    except GrammarError as exc:
        assert exc.law == "GL16"
    else:
        raise AssertionError("the joined automaton exceeded limits.dfa_states")


def test_the_report_is_deterministic_and_counts_what_was_built():
    for name in compiler.BUILTIN:
        text = compiler.builtin(name)
        r1 = compiler.report(compiler.compile_text(text))
        r2 = compiler.report(compiler.compile_text(text))
        assert r1 == r2
        lex = r1["lexer"]
        a = compiler.compile_text(text).automaton
        assert lex["dfa_states"] == a.states and lex["octet_classes"] == a.partition.count
        assert lex["subset_states"] >= lex["dfa_states"] - len(lex["modes"]) + 1
        assert lex["linear"] == (a.max_backup is not None)
