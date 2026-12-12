"""Independent oracles for BCIR-GEN's tests (not a test module; imported by test_gen_*).

The generator's scanner is Thompson NFA -> subset construction -> Moore minimization -> a
longest-match walk with backup. An oracle that reused any of those steps would share its
misreadings, so this one is a different algorithm end to end:

* membership by **Brzozowski derivatives** over the regex AST itself (no automaton is built);
* longest match by trying every rule at every position and keeping the longest, earliest-declared
  one -- the LangRef's sentence, executed literally, with the mode stack beside it;
* JSON values from the tree, read back through the tokens' own text.

They are slow (polynomial per byte) and only ever see test-sized inputs.
"""

from __future__ import annotations

import json
import random

from bcir.gen import gir, regex

_EMPTY = ("empty",)  # the empty language
_EPS = ("eps",)


def _term(node):
    """The regex AST as hashable tuples, the derivative's working form."""
    if isinstance(node, regex.Sym):
        return ("sym", node.mask)
    if isinstance(node, regex.Eps):
        return _EPS
    if isinstance(node, regex.Cat):
        out = _term(node.items[-1])
        for item in reversed(node.items[:-1]):
            out = _cat(_term(item), out)
        return out
    if isinstance(node, regex.Alt):
        return _alt(*[_term(i) for i in node.items])
    return _rep(_term(node.item), node.lo, node.hi)


def _cat(a, b):
    if a == _EMPTY or b == _EMPTY:
        return _EMPTY
    if a == _EPS:
        return b
    if b == _EPS:
        return a
    return ("cat", a, b)


def _alt(*items):
    flat = set()
    for i in items:
        if i == _EMPTY:
            continue
        if i[0] == "alt":
            flat |= set(i[1])
        else:
            flat.add(i)
    if not flat:
        return _EMPTY
    if len(flat) == 1:
        return next(iter(flat))
    return ("alt", frozenset(flat))


def _rep(x, lo, hi):
    if hi == 0 or x == _EPS:
        return _EPS
    if x == _EMPTY:
        return _EPS if lo == 0 else _EMPTY
    return ("rep", x, lo, hi)


def _nullable(t) -> bool:
    k = t[0]
    if k == "eps":
        return True
    if k in ("empty", "sym"):
        return False
    if k == "cat":
        return _nullable(t[1]) and _nullable(t[2])
    if k == "alt":
        return any(_nullable(i) for i in t[1])
    return t[2] == 0 or _nullable(t[1])


def _derive(t, c: int):
    k = t[0]
    if k in ("eps", "empty"):
        return _EMPTY
    if k == "sym":
        return _EPS if t[1] >> c & 1 else _EMPTY
    if k == "cat":
        left = _cat(_derive(t[1], c), t[2])
        return _alt(left, _derive(t[2], c)) if _nullable(t[1]) else left
    if k == "alt":
        return _alt(*[_derive(i, c) for i in t[1]])
    x, lo, hi = t[1], t[2], t[3]
    return _cat(_derive(x, c), _rep(x, max(lo - 1, 0), None if hi is None else hi - 1))


def longest(node, data: bytes, start: int) -> int:
    """The longest n with data[start:start+n] in the pattern's language, or -1."""
    t = _term(node)
    best = -1
    i = start
    while True:
        if _nullable(t):
            best = i - start
        if i >= len(data) or t == _EMPTY:
            return best
        t = _derive(t, data[i])
        i += 1


def matches(node, data: bytes) -> bool:
    return longest(node, data, 0) == len(data) and (len(data) > 0 or _nullable(_term(node)))


def _viable(terms, data: bytes, start: int) -> int:
    """How many octets from ``start`` keep *some* rule alive: the longest k with data[start:start+k]
    a prefix of a word of the union. Emptiness of a derivative is syntactic here (every
    constructor folds the empty language away), so this is exact."""
    t = _alt(*terms)
    k = 0
    while start + k < len(data):
        t = _derive(t, data[start + k])
        if t == _EMPTY:
            return k
        k += 1
    return k


def reference_tokens(g: gir.Grammar, data: bytes):
    """The LangRef's scanning rule (section 4), literally: ``(tokens, status, offset)`` with tokens
    ``(kind, begin, length)`` for the non-skip tokens before the verdict, ``status`` one of
    "COMPLETE", "SYNTAX", "ENCODING", "LIMIT", and ``offset`` 0 on COMPLETE.

    The budget rule is spelled from the sentence, not from the scanner: deciding the token at
    ``pos`` reads octet ``pos + k`` for each k the union keeps alive (and the one that kills it);
    a read at or past ``limits.input_bytes`` is LIMIT there, and a read of the token's
    ``token_bytes``-th-plus octet is LIMIT at the token's start."""
    lim = g.limits
    foreign = ((1 << 256) - 1) & ~g.alphabet
    terms = {m: [_term(r.pattern) for r in g.tokens if r.mode == m] for m in g.modes}
    mode, stack, pos, out = gir.INITIAL, [], 0, []
    while pos < len(data):
        v = _viable(terms[mode], data, pos)
        for k in range(min(v, len(data) - pos - 1) + 1):
            if pos + k >= lim["input_bytes"]:
                return out, "LIMIT", pos + k
            if k >= lim["token_bytes"]:
                return out, "LIMIT", pos
        best = (0, None)
        for rule in g.tokens:
            if rule.mode != mode:
                continue
            n = longest(rule.pattern, data, pos)
            if n > best[0]:
                best = (n, rule)
        n, rule = best
        if rule is None:
            if pos + v < len(data) and foreign >> data[pos + v] & 1:
                return out, "ENCODING", pos + v
            return out, "SYNTAX", pos
        if rule.action:
            if rule.action[0] == "push":
                if len(stack) >= lim["mode_depth"]:
                    return out, "LIMIT", pos
                stack.append(mode)
                mode = rule.action[1]
            elif rule.action[0] == "pop":
                if not stack:
                    return out, "SYNTAX", pos
                mode = stack.pop()
            else:
                mode = rule.action[1]
        if not rule.skip:
            if len(out) >= lim["tokens"]:
                return out, "LIMIT", pos
            out.append((rule.kind, pos, n))
        pos += n
    if stack or mode != gir.INITIAL:
        return out, "SYNTAX", pos
    return out, "COMPLETE", 0


def symbols_of(g: gir.Grammar) -> list[int]:
    """Octets a grammar's patterns mention, plus a few it does not: the inputs worth trying."""
    mask = 0
    for t in g.tokens:
        for m in regex.masks(t.pattern):
            if bin(m).count("1") <= 12:
                mask |= m
            else:  # a wide class: a handful of its members
                members = [c for c in range(256) if m >> c & 1]
                for c in members[:: max(1, len(members) // 6)]:
                    mask |= 1 << c
    return sorted({c for c in range(256) if mask >> c & 1} | {0x00, 0x20, 0x7F, 0x80, 0xFF})


def random_input(rnd: random.Random, alphabet: list[int], length: int) -> bytes:
    return bytes(rnd.choice(alphabet) for _ in range(length))


def splits(rnd: random.Random, count: int):
    """Random chunk-size schedules, including the degenerate one-octet schedule."""
    yield [1]
    for _ in range(count):
        yield [rnd.randint(1, 7) for _ in range(rnd.randint(1, 4))]


def json_value(tree, data: bytes):
    """A BCIR-GEN JSON tree as the Python value it denotes (iterative)."""
    from bcir.gen.parser import Node, Span

    def leaf(node):
        if node.kind == "String":
            span = node.children[0]
            return json.loads(data[span.begin : span.begin + span.length].decode("utf-8"))
        if node.kind == "Number":
            span = node.children[0]
            return json.loads(data[span.begin : span.begin + span.length].decode("ascii"))
        return {"True": True, "False": False, "Null": None}[node.kind]

    assert isinstance(tree, Node) and tree.kind == "Document"
    root = tree.children[0]
    results: dict[int, object] = {}
    stack = [(root, False)]
    while stack:
        node, done = stack.pop()
        if node.kind in ("String", "Number", "True", "False", "Null"):
            results[id(node)] = leaf(node)
            continue
        kids = [m.children[1] for m in node.children] if node.kind == "Object" else node.children
        if not done:
            stack.append((node, True))
            stack.extend((k, False) for k in kids)
            continue
        if node.kind == "Array":
            results[id(node)] = [results[id(k)] for k in kids]
        else:
            obj = {}
            for m in node.children:
                span = m.children[0]
                assert isinstance(span, Span)
                key = json.loads(data[span.begin : span.begin + span.length].decode("utf-8"))
                obj[key] = results[id(m.children[1])]
            results[id(node)] = obj
    return results[id(root)]


def python_json(data: bytes):
    """Python's reading of a JSON text under RFC 8259's own terms, or None for a rejection:
    strict UTF-8 first (``json.loads(bytes)`` decodes with surrogatepass, which admits UTF-8
    encoded surrogates RFC 3629 forbids), and the non-standard NaN/Infinity refused."""

    def refuse(name):
        raise ValueError(name)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text.startswith("﻿"):
        return None
    try:
        return ("ok", json.loads(text, parse_constant=refuse))
    except (ValueError, RecursionError):
        return None
