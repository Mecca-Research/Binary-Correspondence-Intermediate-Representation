"""GEN-4/5: the reference streaming scanner -- GL11 chunk invariance, retention, modes, budgets,
statuses.

GL11 is the streaming law: the token stream, the verdict and its offset are a function of the
input alone, never of how a caller split it into windows. It is held here over *every* split of
short inputs (2^(n-1) of them) and random splits of longer ones, on inputs that end in each status.
The budgets are held to the derivative oracle's reading of the LangRef sentence, which spells the
budget rule independently of the scanner's loop.
"""

from __future__ import annotations

import itertools
import random

from bcir.gen import compiler
from bcir.gen.lexer import Scanner, Status, tokenize, tokenize_chunked
from bcir.tests import gen_oracles as oracle
from bcir.tests.test_gen_automata import MODES, TRICKY


def _c(text: str):
    return compiler.compile_text(text)


def _lexer(body: str, limits: str = "") -> str:
    lim = f"limits {{ {limits} }}\n" if limits else ""
    return f"grammar L version 1;\nencoding ASCII;\n{lim}lexer {{\n{body}\n}}\n"


def _flat(result):
    toks, status, offset = result
    return [(t.kind, t.begin, t.length) for t in toks], status.name, offset


def _compositions(n: int):
    """Every way to cut n octets into consecutive non-empty chunks."""
    for cuts in itertools.product((False, True), repeat=max(0, n - 1)):
        sizes, run = [], 1
        for cut in cuts:
            if cut:
                sizes.append(run)
                run = 1
            else:
                run += 1
        sizes.append(run)
        yield sizes


def test_the_status_numbering_is_the_abi():
    assert [(s.name, s.value) for s in Status] == [
        ("OK", 0),
        ("NEED_INPUT", 1),
        ("COMPLETE", 2),
        ("SYNTAX", 3),
        ("ENCODING", 4),
        ("LIMIT", 5),
        ("AMBIGUOUS", 6),
        ("STALE", 7),
        ("INTERNAL", 8),
    ]


def test_gl11_every_split_of_a_short_input_scans_alike():
    cases = [
        (compiler.builtin("arithmetic"), b"12+(3*45)-6"),
        (compiler.builtin("arithmetic"), b"7 *\t(8"),
        (compiler.builtin("arithmetic"), b"1+\x802"),  # ENCODING mid-stream
        (compiler.builtin("json"), b'{"a":[1,tru'),  # SYNTAX at the end
        (compiler.builtin("json"), b'["\xc3\xa9",-0]'),
        (TRICKY, b"abcab/*x*/1."),
        (MODES, b'{1{2}}"a\\n"x'),
        (MODES, b'{1 "'),  # ends inside a mode
    ]
    for text, data in cases:
        c = _c(text)
        batch = _flat(tokenize(c.lex, data))
        assert batch == oracle.reference_tokens(c.grammar, data), data
        for sizes in _compositions(len(data)):
            assert _flat(tokenize_chunked(c.lex, data, sizes)) == batch, (data, sizes)


def _dropping(lex, data: bytes, sizes):
    """A caller that keeps only what the scanner says it must: octets before ``retain_from`` are
    gone, so retain_from may never move back (the retention contract, GL7)."""
    s = Scanner(lex)
    kept_from, fed, i, out = 0, 0, 0, []
    while True:
        assert s.retain_from >= kept_from, ("retain_from moved back", kept_from, s.retain_from)
        kept_from = s.retain_from
        status, tok = s.next(data[kept_from:fed], kept_from, fed >= len(data))
        if status == Status.OK:
            out.append(tok)
        elif status == Status.NEED_INPUT:
            fed = min(len(data), fed + max(1, sizes[i % len(sizes)]))
            i += 1
        else:
            return out, status, s.error_offset


def test_gl11_random_splits_of_longer_inputs():
    rnd = random.Random(21)
    words = {
        "arithmetic": [
            b"1",
            b"234",
            b"+",
            b"-",
            b"*",
            b"/",
            b"(",
            b")",
            b" ",
            b"\n",
            b"\x80",
            b"#",
        ],
        "json": [
            b'"ab"',
            b'"\\u00e9"',
            b'"\xe2\x82\xac"',
            b"-12.5e3",
            b"true",
            b"null",
            b"{",
            b"}",
            b"[",
            b"]",
            b":",
            b",",
            b" ",
            b"\xff",
        ],
        "tricky": [
            b"a",
            b"abcd",
            b"abc",
            b"ab",
            b"x",
            b"if",
            b"/*",
            b"*/",
            b"/",
            b"*",
            b"1",
            b".",
            b" ",
            b"\x80",
        ],
        "modes": [b"{", b"}", b"1", b"ab", b'"', b"\\n", b" "],
    }
    texts = {
        "arithmetic": compiler.builtin("arithmetic"),
        "json": compiler.builtin("json"),
        "tricky": TRICKY,
        "modes": MODES,
    }
    for name, text in texts.items():
        c = _c(text)
        for _ in range(120):
            data = b"".join(rnd.choice(words[name]) for _ in range(rnd.randint(0, 30)))
            batch = _flat(tokenize(c.lex, data))
            assert batch == oracle.reference_tokens(c.grammar, data), (name, data)
            for sizes in oracle.splits(rnd, 4):
                assert _flat(tokenize_chunked(c.lex, data, sizes)) == batch, (name, data, sizes)
                assert _flat(_dropping(c.lex, data, sizes)) == batch, (name, data, sizes)


def _stream(lex, data: bytes, chunk: int):
    """An independent streaming caller: it lends only [retain_from, fed) and records the widest
    window it ever had to hold."""
    s = Scanner(lex)
    fed, widest, out = 0, 0, []
    while True:
        base = s.retain_from
        widest = max(widest, fed - base)
        status, tok = s.next(data[base:fed], base, fed >= len(data))
        if status == Status.OK:
            out.append((tok.kind, tok.begin, tok.length))
        elif status == Status.NEED_INPUT:
            fed = min(len(data), fed + chunk)
        else:
            return out, status, widest


def test_the_retained_window_is_one_token_plus_one_chunk():
    """Retention is bounded by the token in progress (its octets plus the backup the automaton
    may read past it), never by the stream: a 200 KiB input scans in a window of a few octets."""
    c = _c(compiler.builtin("json"))
    rnd = random.Random(4)
    items = [
        b'"' + bytes(rnd.choice(b"abcdefgh") for _ in range(rnd.randint(0, 40))) + b'"'
        for _ in range(4000)
    ]
    data = b"[" + b",".join(items) + b"]"
    longest = max(len(i) for i in items)
    backup = c.lex.backup[0]
    for chunk in (1, 7, 64):
        out, status, widest = _stream(c.lex, data, chunk)
        assert status == Status.COMPLETE and len(out) == 2 * len(items) + 1
        assert widest <= longest + backup + chunk, (chunk, widest)
    assert len(data) > 100 * (longest + backup + 64)


def test_modes_push_pop_and_replace():
    c = _c(MODES)
    names = c.lex.names

    def scan(data):
        toks, status, offset = tokenize(c.lex, data)
        assert _flat((toks, status, offset)) == oracle.reference_tokens(c.grammar, data), data
        return [names[t.kind] for t in toks], status.name, offset

    assert scan(b"{1{2}}") == (["OPEN", "NUM", "OPEN2", "NUM", "CLOSE", "CLOSE"], "COMPLETE", 0)
    assert scan(b'"a\\n"x') == (["QUOTE", "TEXT", "ESC", "ENDQ", "WORD"], "COMPLETE", 0)
    assert scan(b"1") == ([], "SYNTAX", 0)  # NUM is INNER's, not INITIAL's
    assert scan(b"}") == ([], "SYNTAX", 0)
    assert scan(b"{1") == (["OPEN", "NUM"], "SYNTAX", 2)  # input ends inside INNER
    assert scan(b'"ab') == (["QUOTE", "TEXT"], "SYNTAX", 3)
    assert scan(b"{{{") == (["OPEN", "OPEN2", "OPEN2"], "SYNTAX", 3)  # depth 3 is admitted
    assert scan(b"{{{{") == (["OPEN", "OPEN2", "OPEN2"], "LIMIT", 3)  # the fourth push is not
    pop = _c(_lexer('A = "a" -> mode(M);\nmode M { B = "b" -> pop; }'))
    toks, status, offset = tokenize(pop.lex, b"ab")
    assert (len(toks), status, offset) == (1, Status.SYNTAX, 1)  # pop with nothing saved


def test_token_bytes_reads_at_most_the_budget_from_a_tokens_start():
    """The budget counts the octet that ends a token: a token of exactly ``token_bytes`` octets
    needs one more read unless the input ends there. A longer candidate is LIMIT at the token's
    start -- never a shorter token, which would be another tokenization."""
    c = _c(_lexer('ID = [a-z]+;\nskip WS = " "+;', "token_bytes = 4;"))
    cases = [
        (b"abc def", ("COMPLETE", 0)),
        (b"abcd", ("COMPLETE", 0)),  # ends with the input: no ending octet is read
        (b"abcd e", ("LIMIT", 0)),  # deciding needs a fifth octet
        (b"ab abcde", ("LIMIT", 3)),
        (b"    ", ("COMPLETE", 0)),  # four spaces: one skip token, ended by the input
        (b"     a", ("LIMIT", 0)),  # a skip token is a token
    ]
    for data, verdict in cases:
        got = _flat(tokenize(c.lex, data))
        assert got[1:] == verdict, (data, got)
        assert got == oracle.reference_tokens(c.grammar, data), data
        for sizes in _compositions(len(data)):
            assert _flat(tokenize_chunked(c.lex, data, sizes)) == got, (data, sizes)


def test_input_bytes_tokens_and_backup_under_budget():
    g = _lexer(
        'A = "a";\nABCD = "abcd";\nID = [b-z]+;\nskip WS = " "+;',
        "input_bytes = 9; tokens = 3; token_bytes = 3;",
    )
    c = _c(g)
    cases = [
        (b"a b c", ("COMPLETE", 0)),
        (b"a b c d", ("LIMIT", 6)),  # the fourth token
        (b"a  b  cd", ("COMPLETE", 0)),
        (b"a  b  cd ", ("COMPLETE", 0)),  # nine octets: input_bytes admits them all
        (b"a  b  cd e", ("LIMIT", 9)),  # the tenth octet is never read
        (b"abc", ("COMPLETE", 0)),  # A, ID: the walk toward ABCD ends with the input
        (
            b"abcx",
            ("LIMIT", 0),
        ),  # a fourth read toward ABCD: the budget decides, not the backup to A
    ]
    for data, verdict in cases:
        got = _flat(tokenize(c.lex, data))
        ref = oracle.reference_tokens(c.grammar, data)
        assert got == ref, (data, got, ref)
        assert got[1:] == verdict, (data, got)
        for sizes in _compositions(len(data)):
            assert _flat(tokenize_chunked(c.lex, data, sizes)) == got, (data, sizes)


def test_budgets_hold_to_the_oracle_on_random_input():
    rnd = random.Random(8)
    g = _lexer(
        'A = "a";\nABCD = "abcd";\nID = [b-z]+;\nOPEN = "(" -> push(M);\nskip WS = " "+;\n'
        'mode M { CLOSE = ")" -> pop; DEEP = "(" -> push(M); N = [0-9]+; }',
        "input_bytes = 24; tokens = 6; token_bytes = 4; mode_depth = 2;",
    )
    c = _c(g)
    words = [
        b"a",
        b"ab",
        b"abcd",
        b"abc",
        b"bb",
        b"bbbbb",
        b"(",
        b")",
        b"1",
        b"12345",
        b" ",
        b"\x80",
    ]
    statuses = set()
    for _ in range(600):
        data = b"".join(rnd.choice(words) for _ in range(rnd.randint(0, 12)))
        got = _flat(tokenize(c.lex, data))
        assert got == oracle.reference_tokens(c.grammar, data), data
        assert _flat(tokenize_chunked(c.lex, data, [rnd.randint(1, 5)])) == got, data
        statuses.add(got[1])
    assert statuses == {"COMPLETE", "SYNTAX", "ENCODING", "LIMIT"}, statuses


def test_encoding_is_reported_at_the_foreign_octet():
    a = _c(compiler.builtin("arithmetic"))
    assert _flat(tokenize(a.lex, b"1+\x80"))[1:] == ("ENCODING", 2)
    assert _flat(tokenize(a.lex, b"12\x80"))[1:] == ("ENCODING", 2)
    assert _flat(tokenize(a.lex, b"#"))[1:] == ("SYNTAX", 0)  # ASCII, but no rule: syntax
    m = _c(MODES)
    toks, status, offset = tokenize(m.lex, b'"a\x80"')
    assert (len(toks), status, offset) == (2, Status.ENCODING, 2)
    # mid-token: ESC has read `\\` and dies on the foreign octet with nothing accepted, so the
    # verdict names the octet (2), not the token's start (1)
    toks, status, offset = tokenize(m.lex, b'"\\\x80"')
    assert (len(toks), status, offset) == (1, Status.ENCODING, 2)
    assert _flat(tokenize(m.lex, b'"\\\x80"')) == oracle.reference_tokens(m.grammar, b'"\\\x80"')
    # under BYTE nothing is foreign: ill-formed UTF-8 in a JSON string is that string's SYNTAX
    j = _c(compiler.builtin("json"))
    assert _flat(tokenize(j.lex, b'["\xff"]'))[1:] == ("SYNTAX", 1)
    assert _flat(tokenize(j.lex, b'["\xed\xa0\x80"]'))[1:] == ("SYNTAX", 1)  # an encoded surrogate
    assert _flat(tokenize(j.lex, b'["\xc0\xaf"]'))[1:] == ("SYNTAX", 1)  # an overlong form


def test_terminal_statuses_are_sticky_and_need_input_is_not():
    c = _c(compiler.builtin("arithmetic"))
    s = Scanner(c.lex)
    assert s.next(b"12", 0, False) == (Status.NEED_INPUT, None)
    status, tok = s.next(b"12+", 0, False)
    assert status == Status.OK and (tok.begin, tok.length) == (0, 2)
    status, tok = s.next(b"12+#", 0, True)
    assert status == Status.OK and (tok.begin, tok.length) == (2, 1)
    for _ in range(3):
        assert s.next(b"12+#", 0, True) == (Status.SYNTAX, None) and s.error_offset == 3
    s = Scanner(c.lex)
    assert s.next(b"#", 0, True) == (Status.SYNTAX, None)
    # a window that would scan cleanly does not revive it: the verdict, not the octets, answers
    assert s.next(b"1", 0, True) == (Status.SYNTAX, None) and s.error_offset == 0
    s = Scanner(c.lex)
    assert s.next(b"1", 0, True)[0] == Status.OK
    assert s.next(b"1", 0, True) == (Status.COMPLETE, None)
    assert s.next(b"1", 0, True) == (Status.COMPLETE, None)


def test_stale_windows_and_generations_are_refused():
    c = _c(compiler.builtin("arithmetic"))
    s = Scanner(c.lex, generation=4)
    assert s.next(b"12+", 0, False, generation=5) == (Status.STALE, None)
    assert s.next(b"12+", 0, True, generation=4) == (Status.STALE, None)  # sticky
    s = Scanner(c.lex)
    assert s.next(b"12", 0, False) == (Status.NEED_INPUT, None)  # a token is in progress from 0
    assert s.next(b"34", 2, False) == (Status.STALE, None)  # the window dropped octets 0..1
    s = Scanner(c.lex)
    assert s.next(b"12+3", 0, False)[0] == Status.OK
    assert s.retain_from == 2
    assert s.next(b"", 1, False) == (Status.STALE, None)  # a window that ends before the cursor
    s = Scanner(c.lex)
    assert s.next(b"12+3", 0, False)[0] == Status.OK
    status, tok = s.next(b"+3", 2, True)  # a window from retain_from onward is enough
    assert status == Status.OK and (tok.begin, tok.length) == (2, 1)
