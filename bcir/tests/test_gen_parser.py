"""GEN-7..GEN-12: analysis, strategy admission, LR construction, precedence, the push parser.

Every refusal is driven with the law it is refused under, and every strategy is held to another:
LALR(1) to canonical LR(1) on grammars both admit, the LL(1) driver to both LR tables, the
arithmetic trees to Python's own evaluation of the same text, and the JSON trees to
`json.loads` under RFC 8259's terms (on valid documents and on thousands of mutated ones -- a
parser that accepts more than the RFC is a Class A defect, a second spelling).
"""

from __future__ import annotations

import json
import random
import re
from fractions import Fraction

from bcir.gen import analysis, compiler, lr, notation
from bcir.gen.gir import GrammarError
from bcir.gen.lexer import Status, Token, tokenize
from bcir.gen.parser import LL1Parser, Node, Parser, Span, compile_parser, parse_bytes, sexpr
from bcir.tests import gen_oracles as oracle

EXPR_LL1 = """grammar E version 1;
encoding ASCII;
start e;
lexer { ID = [a-z]+; PLUS = "+"; STAR = "*"; LP = "("; RP = ")"; skip WS = " "+; }
parser {
    e  : t ep;
    ep : PLUS t ep | empty;
    t  : f tp;
    tp : STAR f tp | empty;
    f  : LP e RP | ID;
}
"""


def _grammar(
    parser: str,
    tokens: str = 'A = "a"; B = "b"; C = "c"; D = "d"; E = "e"; X = "x"; Y = "y";',
    *,
    limits: str = "",
    precedence: str = "",
) -> str:
    lim = f"limits {{ {limits} }}\n" if limits else ""
    prec = f"precedence {{ {precedence} }}\n" if precedence else ""
    return f'grammar P version 1;\nencoding ASCII;\nstart s;\n{lim}lexer {{ {tokens} skip WS = " "+; }}\n{prec}parser {{\n{parser}\n}}\n'


def _refused(text: str, law: str, needle: str, strategy: str | None = None) -> str:
    try:
        compiler.compile_text(text, strategy)
    except GrammarError as exc:
        assert exc.law == law, (exc.law, exc.message)
        assert needle in exc.message, exc.message
        return exc.message
    raise AssertionError(f"admitted:\n{text}")


def _tree(c, data: bytes, **kw) -> tuple[str, int, str | None]:
    status, offset, tree = parse_bytes(c.lex, c.parse, data, **kw)
    return status.name, offset, None if tree is None else sexpr(tree, c.lex.names)


def test_nullable_first_and_follow_on_the_textbook_grammar():
    g = notation.parse(EXPR_LL1)
    a = analysis.analyze(g)
    assert a.nullable == {"ep", "tp"}
    assert {n: set(v) for n, v in a.first.items()} == {
        "e": {"LP", "ID"},
        "ep": {"PLUS"},
        "t": {"LP", "ID"},
        "tp": {"STAR"},
        "f": {"LP", "ID"},
    }
    assert {n: set(v) for n, v in a.follow.items()} == {
        "e": {"RP", "$end"},
        "ep": {"RP", "$end"},
        "t": {"PLUS", "RP", "$end"},
        "tp": {"PLUS", "RP", "$end"},
        "f": {"STAR", "PLUS", "RP", "$end"},
    }
    assert a.left_recursive == frozenset()
    table = analysis.ll1(g, a)
    assert table.admissible and len(table.table) == 13


def test_the_analysis_refuses_what_no_strategy_can_serve():
    _refused(_grammar("s : A; t : B;"), "GL2", "`t` is unreachable")
    _refused(_grammar("s : a; a : a X;"), "GL10", "derives no string of tokens")
    _refused(
        _grammar("s : a X; a : b; b : a | Y;"), "GL10", "a derivation cycle that consumes no input"
    )
    _refused(_grammar("s : a s b | X; a : empty; b : empty;"), "GL10", "consumes no input")


def test_ll1_is_refused_with_evidence_and_is_a_reference_driver_when_admitted():
    arithmetic = compiler.builtin("arithmetic")
    msg = _refused(arithmetic, "GL5", "strategy ll1 is inadmissible", "ll1")
    assert "`expression` (left-recursive) on `NUMBER`" in msg
    msg = _refused(
        EXPR_LL1, "GL5", "GEN-8b", "ll1"
    )  # admitted, but there is no LL(1) C emitter yet
    c = compiler.compile_text(EXPR_LL1)
    assert c.parse.verdicts["ll1"] == "admitted"
    assert compiler.compile_text(arithmetic).parse.verdicts["ll1"].startswith("refused: ")


def _sentences(g, rnd: random.Random, count: int, depth: int = 7):
    """Random sentences of a grammar, as token-name lists (bounded derivations)."""
    by_lhs = {}
    for p in g.productions:
        by_lhs.setdefault(p.lhs, []).append(p)
    shortest = {}  # a terminating choice per nonterminal
    changed = True
    while changed:
        changed = False
        for p in g.productions:
            if p.lhs not in shortest and all(g.is_terminal(s) or s in shortest for s in p.rhs):
                shortest[p.lhs] = p
                changed = True
    for _ in range(count):
        out, stack = [], [(g.start, 0)]
        while stack:
            sym, d = stack.pop()
            if g.is_terminal(sym):
                out.append(sym)
                continue
            p = shortest[sym] if d >= depth else rnd.choice(by_lhs[sym])
            stack.extend((s, d + 1) for s in reversed(p.rhs))
        yield out


def _spell(g, names, rnd) -> bytes:
    spelled = {"ID": [b"a", b"xy"], "PLUS": [b"+"], "STAR": [b"*"], "LP": [b"("], "RP": [b")"]}
    return b" ".join(rnd.choice(spelled[n]) for n in names)


def test_ll1_and_both_lr_tables_build_the_same_tree():
    rnd = random.Random(2)
    g = notation.parse(EXPR_LL1)
    lalr = compiler.compile_text(EXPR_LL1, "lalr1")
    lr1 = compiler.compile_text(EXPR_LL1, "lr1")
    table = analysis.ll1(g)
    inputs = [_spell(g, s, rnd) for s in _sentences(g, rnd, 150)]
    inputs += [bytes(rnd.choice(b"a+*() ") for _ in range(rnd.randint(0, 14))) for _ in range(300)]
    complete = 0
    for data in inputs:
        a, b = _tree(lalr, data), _tree(lr1, data)
        assert a == b, (data, a, b)
        toks, status, _ = tokenize(lalr.lex, data)
        assert status == Status.COMPLETE
        ll = LL1Parser(g, lalr.parse, table)
        verdict = Status.OK
        for tok in toks + [Token(0, len(data), 0)]:
            verdict = ll.push(tok)
            if verdict != Status.OK:
                break
        got = (
            verdict.name,
            0 if verdict == Status.COMPLETE else ll.error_offset,
            sexpr(ll.result, lalr.lex.names) if ll.result is not None else None,
        )
        assert got == a, (data, got, a)
        complete += a[0] == "COMPLETE"
    assert complete > 150


def test_dangling_else_is_refused_until_precedence_decides_it():
    tokens = 'IF = "if"; THEN = "then"; ELSE = "else"; X = "x"; C = "c";'
    body = "s : IF C THEN s => If($2, $4) | IF C THEN s ELSE s => IfElse($2, $4, $6) | X => Leaf();"
    msg = _refused(
        _grammar(body, tokens),
        "GL5",
        "shift (s : IF C THEN s . ELSE s) or reduce (s : IF C THEN s .)",
    )
    assert "on `ELSE`" in msg
    decided = _grammar(
        body.replace("=> If($2, $4)", "prec THEN => If($2, $4)"),
        tokens,
        precedence="right THEN; right ELSE;",
    )
    c = compiler.compile_text(decided)
    assert [r[1:] for r in c.parse.resolved] == [("ELSE", 0, "shift")]
    status, _, tree = _tree(c, b"if c then if c then x else x")
    assert status == "COMPLETE"
    assert tree == "(If C@3+1 (IfElse C@13+1 (Leaf) (Leaf)))"  # the else binds to the nearest if


def test_nonassoc_makes_the_pair_a_syntax_error():
    text = _grammar(
        "s : s EQ s => Eq($1, $3) | N => Num(span($1));",
        'EQ = "=="; N = [0-9]+;',
        precedence="nonassoc EQ;",
    )
    c = compiler.compile_text(text)
    assert _tree(c, b"1 == 2")[0] == "COMPLETE"
    assert _tree(c, b"1 == 2 == 3")[:2] == ("SYNTAX", 7)
    assert any(r[3] == "error" for r in c.parse.resolved)


def test_reduce_reduce_and_unresolved_shift_reduce_are_refused():
    _refused(
        _grammar("s : a X | b X; a : Y; b : Y;"), "GL5", "reduce/reduce between a : Y .; b : Y ."
    )
    msg = _refused(_grammar("s : s A s | X;"), "GL5", "no LR strategy is admissible")
    assert "lalr1: refused: GL5" in msg and "lr1: refused: GL5" in msg
    # precedence on the token alone is not enough: the rule needs one too (Yacc's rule)
    _refused(
        _grammar("s : s A s prec B | X;", precedence="left A;"), "GL2", "names no precedence level"
    )


def test_lr1_admits_what_lalr1_merges_into_a_conflict():
    """The textbook LR(1)-but-not-LALR(1) grammar: merging the two `c .` states by core creates a
    reduce/reduce conflict canonical LR(1) does not have; ``auto`` falls back to lr1."""
    text = _grammar("s : A a D | B b D | A b E | B a E; a : C; b : C;")
    _refused(text, "GL5", "reduce/reduce", "lalr1")
    c = compiler.compile_text(text)
    assert c.parse.strategy == "lr1" and c.parse.verdicts["lalr1"].startswith("refused: GL5")
    assert _tree(c, b"a c d")[0] == "COMPLETE" and _tree(c, b"a c e")[0] == "COMPLETE"
    assert _tree(c, b"a c c")[:2] == ("SYNTAX", 4)


def test_auto_takes_lalr1_when_both_are_admitted():
    c = compiler.compile_text(compiler.builtin("arithmetic"))
    assert c.parse.strategy == "lalr1"
    assert c.parse.verdicts == {
        "ll1": c.parse.verdicts["ll1"],
        "lalr1": "admitted",
        "lr1": "admitted",
    }
    lr1 = compiler.compile_text(compiler.builtin("arithmetic"), "lr1").parse
    assert c.parse.states < lr1.states


def test_lr_state_budget_is_gl16():
    text = compiler.builtin("arithmetic").replace("limits {", "limits {\n    lr_states = 5;")
    _refused(text, "GL16", "limits.lr_states = 5", "lr1")
    _refused(text, "GL16", "limits.lr_states = 5", "lalr1")
    msg = _refused(text, "GL5", "no LR strategy is admissible")
    assert msg.count("GL16") == 2


def test_the_action_encoding_is_the_c_rails():
    for tag in (lr.SHIFT, lr.REDUCE, lr.ACCEPT):
        for x in (0, 1, 5, 1000):
            assert lr.decode(lr.encode(tag, x)) == (tag, x)
    assert lr.decode(0)[0] == 0  # 0 is the error action


def _python_value(text: str):
    """Python's reading of the same arithmetic text, exact (Fractions), or None."""
    expr = re.sub(rb"[0-9]+", lambda m: b"Fraction(" + m.group(0) + b")", text).decode()
    try:
        return eval(expr, {"Fraction": Fraction, "__builtins__": {}})  # noqa: S307 - generated digits and operators only
    except ZeroDivisionError:
        return None


def _evaluate(tree, data: bytes):
    if isinstance(tree, Node) and tree.kind == "Integer":
        s = tree.children[0]
        return Fraction(int(data[s.begin : s.begin + s.length]))
    k = [_evaluate(c, data) for c in tree.children]
    if any(v is None for v in k):
        return None
    if tree.kind == "Neg":
        return -k[0]
    a, b = k
    if tree.kind == "Div":
        return None if b == 0 else a / b
    return {"Add": a + b, "Sub": a - b, "Mul": a * b}[tree.kind]


def _expression(rnd: random.Random, depth: int) -> bytes:
    if depth == 0 or rnd.random() < 0.25:
        return str(rnd.randint(0, 20)).encode()
    pick = rnd.random()
    if pick < 0.1:
        return b"-" + _expression(rnd, depth - 1)
    if pick < 0.25:
        return b"(" + _expression(rnd, depth - 1) + b")"
    return (
        _expression(rnd, depth - 1)
        + rnd.choice([b"+", b"-", b"*", b"/", b" + ", b" *"])
        + _expression(rnd, depth - 1)
    )


def test_precedence_is_semantics_arithmetic_agrees_with_python():
    c = compiler.compile_text(compiler.builtin("arithmetic"))
    assert _tree(c, b"2+3*4")[2] == "(Add (Integer @0+1) (Mul (Integer @2+1) (Integer @4+1)))"
    assert _tree(c, b"2-3-4")[2] == "(Sub (Sub (Integer @0+1) (Integer @2+1)) (Integer @4+1))"
    assert _tree(c, b"-2*3")[2] == "(Mul (Neg (Integer @1+1)) (Integer @3+1))"
    assert _tree(c, b"(1)")[2] == "(Integer @1+1)"
    rnd = random.Random(9)
    checked = 0
    for _ in range(500):
        text = _expression(rnd, 5)
        status, offset, tree = parse_bytes(c.lex, c.parse, text)
        assert status == Status.COMPLETE, (text, status, offset)
        want = _python_value(text)
        if want is None:
            continue
        assert _evaluate(tree, text) == want, text
        checked += 1
    assert checked > 300


def test_lalr1_and_lr1_agree_on_random_token_strings():
    rnd = random.Random(10)
    for name, pool in (
        ("arithmetic", [b"1", b"+", b"-", b"*", b"/", b"(", b")", b" "]),
        ("json", [b'"k"', b"1", b"true", b"null", b"{", b"}", b"[", b"]", b":", b","]),
    ):
        lalr = compiler.compile_text(compiler.builtin(name), "lalr1")
        lr1 = compiler.compile_text(compiler.builtin(name), "lr1")
        verdicts = set()
        for _ in range(400):
            data = b"".join(rnd.choice(pool) for _ in range(rnd.randint(0, 12)))
            a = _tree(lalr, data)
            assert a == _tree(lr1, data), (name, data)
            verdicts.add(a[0])
        assert verdicts == {"COMPLETE", "SYNTAX"}, (name, verdicts)


def test_budgets_are_limit_never_syntax():
    text = compiler.builtin("arithmetic").replace("stack_depth = 256;", "stack_depth = 12;")
    c = compiler.compile_text(text)
    # n parentheses hold n + 2 states at the first `)`: the parentheses, the expression, the `)`
    assert _tree(c, b"(" * 10 + b"1" + b")" * 10)[0] == "COMPLETE"
    assert _tree(c, b"(" * 11 + b"1" + b")" * 11)[:2] == (
        "LIMIT",
        12,
    )  # never a verdict on the text
    assert _tree(c, b"(" * 13 + b"1" + b")")[:2] == ("LIMIT", 12)  # still LIMIT: it came first
    assert _tree(c, b"((1)))")[:2] == ("SYNTAX", 5)
    # the node budget, as limits.nodes and as a smaller caller arena
    full = compiler.compile_text(compiler.builtin("arithmetic"))
    status, _, tree = parse_bytes(full.lex, full.parse, b"1+2+3")
    assert status == Status.COMPLETE
    records = sum(1 + sum(1 for ch in n.children if not isinstance(ch, Node)) for n in _nodes(tree))
    assert records == 8  # 5 nodes, 3 spans
    assert parse_bytes(full.lex, full.parse, b"1+2+3", capacity=records)[0] == Status.COMPLETE
    assert parse_bytes(full.lex, full.parse, b"1+2+3", capacity=records - 1)[:2] == (
        Status.LIMIT,
        5,
    )
    small = compiler.compile_text(
        compiler.builtin("arithmetic").replace(
            "tokens      = 262144;", f"tokens = 262144;\n    nodes = {records - 1};"
        )
    )
    assert parse_bytes(small.lex, small.parse, b"1+2+3")[:2] == (Status.LIMIT, 5)
    # an accepted bare token counts as a record, as the C rail allocates one
    bare = compiler.compile_text(_grammar("s : X => $1;", 'X = "x";', limits="nodes = 1;"))
    assert _tree(bare, b"x") == ("COMPLETE", 0, "X@0+1")
    assert parse_bytes(bare.lex, bare.parse, b"x", capacity=0)[:2] == (Status.LIMIT, 1)


def _nodes(tree):
    stack, out = [tree], []
    while stack:
        n = stack.pop()
        if isinstance(n, Node):
            out.append(n)
            stack.extend(n.children)
    return out


def test_gl11_the_fused_pipeline_is_chunk_invariant():
    rnd = random.Random(13)
    for name in ("arithmetic", "json"):
        c = compiler.compile_text(compiler.builtin(name))
        pool = (
            [b"12", b"+", b"*", b"(", b")", b" "]
            if name == "arithmetic"
            else [b'"ab"', b"-1.5", b"[", b"]", b"{", b"}", b'"k":', b",", b" "]
        )
        for _ in range(150):
            data = b"".join(rnd.choice(pool) for _ in range(rnd.randint(0, 16)))
            batch = _tree(c, data)
            for sizes in oracle.splits(rnd, 3):
                assert _tree(c, data, sizes=sizes) == batch, (name, data, sizes)


def _random_json(rnd: random.Random, depth: int):
    pick = rnd.random()
    if depth == 0 or pick < 0.3:
        return rnd.choice(
            [
                None,
                True,
                False,
                0,
                -1,
                12.5,
                -0.0,
                1e300,
                10**30,
                "",
                "a",
                "é€",
                "\U0001f600",
                'q"\\/\n\t',
                "\x7f",
            ]
        )
    if pick < 0.65:
        return [_random_json(rnd, depth - 1) for _ in range(rnd.randint(0, 4))]
    return {
        rnd.choice(["a", "b", "é", ""]): _random_json(rnd, depth - 1)
        for _ in range(rnd.randint(0, 4))
    }


def test_json_trees_are_the_values_python_reads():
    c = compiler.compile_text(compiler.builtin("json"))
    rnd = random.Random(14)
    for _ in range(300):
        value = _random_json(rnd, 4)
        for kw in ({}, {"ensure_ascii": False}, {"indent": 2}, {"separators": (",", ":")}):
            data = json.dumps(value, **kw).encode("utf-8")
            status, offset, tree = parse_bytes(c.lex, c.parse, data)
            assert status == Status.COMPLETE, (data, status, offset)
            assert oracle.json_value(tree, data) == oracle.python_json(data)[1], data


def test_json_accepts_exactly_what_rfc8259_accepts_on_mutated_documents():
    """Class A: one byte too many admitted is a second spelling. Mutate valid documents and
    require the generated parser and Python (under RFC 8259's terms) to agree on every verdict."""
    c = compiler.compile_text(compiler.builtin("json"))
    rnd = random.Random(15)
    pool = list(b'{}[]:,"\\ \t\n\r-+.0123456789eEtrufalsn') + [
        0x00,
        0x1F,
        0x7F,
        0x80,
        0xBF,
        0xC0,
        0xC3,
        0xE2,
        0xED,
        0xF0,
        0xF4,
        0xF5,
        0xFF,
    ]
    accepted = rejected = 0
    for _ in range(2500):
        data = bytearray(
            json.dumps(_random_json(rnd, 3), ensure_ascii=rnd.random() < 0.5).encode("utf-8")
        )
        for _ in range(rnd.randint(1, 3)):
            i = rnd.randrange(len(data) + 1)
            op = rnd.random()
            if op < 0.4 and i < len(data):
                data[i] = rnd.choice(pool)
            elif op < 0.7:
                data[i:i] = bytes([rnd.choice(pool)])
            elif i < len(data):
                del data[i]
        data = bytes(data)
        status, offset, tree = parse_bytes(c.lex, c.parse, data)
        want = oracle.python_json(data)
        if want is None:
            assert status in (Status.SYNTAX, Status.ENCODING), (data, status)
            rejected += 1
        else:
            assert status == Status.COMPLETE, (data, status, offset)
            assert oracle.json_value(tree, data) == want[1], data
            accepted += 1
    assert accepted > 200 and rejected > 1000, (accepted, rejected)


def test_push_parser_is_sticky_and_typed_values_are_linear():
    c = compiler.compile_text(compiler.builtin("json"))
    p = Parser(c.parse)
    assert p.push(Token(c.lex.names.index("RBRACE"), 0, 1)) == Status.SYNTAX
    assert p.push(Token(0, 1, 0)) == Status.SYNTAX and p.error_offset == 0
    status, _, tree = parse_bytes(c.lex, c.parse, b'{"a":1,"b":[2,3]}')
    assert status == Status.COMPLETE
    obj = tree.children[0]
    assert obj.kind == "Object" and [m.kind for m in obj.children] == [
        "Member",
        "Member",
    ]  # append, in place
    assert isinstance(obj.children[0].children[0], Span)
