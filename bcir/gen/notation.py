"""The BCIR grammar notation (``.bgr``): source text to a checked `gir.Grammar` (GEN-1).

    grammar Arithmetic version 1;
    encoding ASCII;
    start expression;
    limits { stack_depth = 256; }
    lexer {
        fragment DIGIT = [0-9];
        NUMBER = DIGIT+;
        PLUS   = "+";
        skip WS = [ \\t\\r\\n]+;
    }
    precedence { left PLUS; }
    parser {
        expression : expression PLUS expression => Add($1, $3)
                   | NUMBER                     => Integer(span($1));
    }
    target { strategy = lalr1; }

The sections come in that order, each at most once; ``encoding`` and ``lexer`` are required and
``start`` comes with ``parser``. The normative description is
docs/languages/BCIR_GRAMMAR_LANGREF.md. A grammar is untrusted input to the generator: the parser
is bounded (`MAX_GRAMMAR_BYTES`, the counts below, `regex.MAX_DEPTH`) and total -- every input
ends in a `Grammar` or a `GrammarError` with a line number, never another exception.
"""

from __future__ import annotations

from . import gir, regex
from .gir import GrammarError

MAX_GRAMMAR_BYTES = 1 << 20
MAX_RULES = 4096
MAX_PRODUCTIONS = 16384
MAX_BODY = 64
MAX_ARGS = 64
SECTIONS = ("encoding", "start", "limits", "lexer", "precedence", "parser", "target")


class _Reader:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    # -- positions and errors ----------------------------------------------------------------

    def line(self, pos: int | None = None) -> int:
        return self.text.count("\n", 0, self.pos if pos is None else pos) + 1

    def fail(self, message: str, pos: int | None = None, law: str = "syntax") -> GrammarError:
        return GrammarError(law, message, self.line(pos))

    def skip(self) -> None:
        try:
            self.pos = regex.skip_space(self.text, self.pos)
        except regex.RegexError as exc:
            raise self.fail(exc.message, exc.offset) from None

    def peek_word(self) -> str | None:
        self.skip()
        m = gir.NAME.match(self.text, self.pos)
        if m is None:
            return None
        end = m.end()
        if end < len(self.text) and (self.text[end].isalnum() or self.text[end] == "_"):
            return None  # longer than 64 characters, or a non-ASCII letter: `ident` says which
        return m.group()

    def at(self, s: str) -> bool:
        self.skip()
        return self.text.startswith(s, self.pos)

    def expect(self, s: str) -> None:
        if not self.at(s):
            raise self.fail(f"expected `{s}`")
        self.pos += len(s)

    def word(self, w: str) -> None:
        if self.peek_word() != w:
            raise self.fail(f"expected `{w}`")
        self.pos += len(w)

    def ident(self, what: str) -> str:
        self.skip()
        start = self.pos
        end = start
        while (
            end < len(self.text)
            and self.text[end].isascii()
            and (self.text[end].isalnum() or self.text[end] == "_")
        ):
            end += 1
        name = self.text[start:end]
        if not name:
            raise self.fail(f"expected {what}")
        if not gir.NAME.fullmatch(name):
            raise self.fail(f"{what} `{name[:80]}` is not an identifier of at most 64 characters")
        if name in gir.RESERVED:
            raise self.fail(f"`{name}` is a reserved word and cannot be {what}")
        self.pos = end
        return name

    def number(self, what: str, maximum: int) -> int:
        self.skip()
        start = self.pos
        end = start
        while end < len(self.text) and self.text[end] in "0123456789":
            end += 1
        digits = self.text[start:end]
        if not digits:
            raise self.fail(f"expected {what}, a decimal number")
        if len(digits) > 1 and digits[0] == "0":
            raise self.fail(f"{what} has no leading zero")
        if len(digits) > len(str(maximum)) or not 1 <= int(digits) <= maximum:
            raise self.fail(f"{what} is between 1 and {maximum}")
        self.pos = end
        return int(digits)

    def done(self) -> bool:
        self.skip()
        return self.pos >= len(self.text)


def _limits(r: _Reader) -> dict:
    out = {k: v[0] for k, v in gir.LIMITS.items()}
    given: set[str] = set()
    r.expect("{")
    while not r.at("}"):
        key = r.ident("a limit")
        if key not in gir.LIMITS:
            raise r.fail(f"unknown limit `{key}` (one of {', '.join(gir.LIMITS)})")
        if key in given:
            raise r.fail(f"limit `{key}` is set twice")
        given.add(key)
        r.expect("=")
        out[key] = r.number(f"limit `{key}`", gir.LIMITS[key][1])
        r.expect(";")
    r.expect("}")
    return out


def _target(r: _Reader) -> dict:
    out = {k: v[0] for k, v in gir.TARGET.items()}
    given: set[str] = set()
    r.expect("{")
    while not r.at("}"):
        key = r.ident("a target option")
        if key not in gir.TARGET:
            raise r.fail(f"unknown target option `{key}` (one of {', '.join(gir.TARGET)})")
        if key in given:
            raise r.fail(f"target option `{key}` is set twice")
        given.add(key)
        r.expect("=")
        r.skip()
        start = r.pos
        while r.pos < len(r.text) and (
            r.text[r.pos].isascii() and (r.text[r.pos].isalnum() or r.text[r.pos] == "_")
        ):
            r.pos += 1
        value = r.text[start : r.pos]
        if value not in gir.TARGET[key]:
            raise r.fail(f"`{key}` is one of {', '.join(gir.TARGET[key])}", start)
        out[key] = value
        r.expect(";")
    r.expect("}")
    return out


class _Lexer:
    """Collects the lexer section: fragments (top level only) and rules by mode."""

    def __init__(self, r: _Reader, alphabet: int):
        self.r = r
        self.alphabet = alphabet
        self.fragments: dict[str, regex.Node] = {}
        self.rules: list[gir.TokenRule] = []
        self.modes: list[str] = [gir.INITIAL]

    def pattern(self) -> regex.Node:
        r = self.r
        try:
            node, end = regex.parse_at(
                r.text, r.pos, alphabet=self.alphabet, fragments=self.fragments, stops=(";", "->")
            )
        except regex.RegexError as exc:
            raise r.fail(exc.message, exc.offset) from None
        r.pos = end
        return node

    def rule(self, mode: str) -> None:
        r = self.r
        line = r.line()
        skip = r.peek_word() == "skip"
        if skip:
            r.pos += 4
        name = r.ident("a token name")
        r.expect("=")
        node = self.pattern()
        action: tuple = ()
        if r.at("->"):
            r.pos += 2
            verb = r.peek_word()
            if verb == "pop":
                r.pos += 3
                action = ("pop",)
            elif verb in ("push", "mode"):
                r.pos += len(verb)
                r.expect("(")
                if r.peek_word() == gir.INITIAL:
                    r.pos += len(gir.INITIAL)
                    action = (verb, gir.INITIAL)
                else:
                    action = (verb, r.ident("a mode name"))
                r.expect(")")
            else:
                raise r.fail("a rule's mode action is `push(M)`, `pop` or `mode(M)`")
        r.expect(";")
        if regex.nullable(node):
            raise GrammarError(
                "GL10",
                f"token `{name}` matches the empty string and could never make progress",
                line,
            )
        if len(self.rules) >= MAX_RULES:
            raise r.fail(f"a grammar has at most {MAX_RULES} lexical rules")
        self.rules.append(gir.TokenRule(name, len(self.rules) + 1, mode, skip, node, action, line))

    def section(self) -> None:
        r = self.r
        r.expect("{")
        while not r.at("}"):
            word = r.peek_word()
            if word == "fragment":
                r.pos += len(word)
                line = r.line()
                name = r.ident("a fragment name")
                if name in self.fragments or any(t.name == name for t in self.rules):
                    raise GrammarError("GL1", f"`{name}` is declared twice", line)
                r.expect("=")
                node = self.pattern()
                r.expect(";")
                self.fragments[name] = node
            elif word == "mode":
                r.pos += len(word)
                line = r.line()
                name = r.ident("a mode name")
                if name in self.modes:
                    raise GrammarError("GL1", f"mode `{name}` is declared twice", line)
                self.modes.append(name)
                r.expect("{")
                while not r.at("}"):
                    if r.peek_word() in ("fragment", "mode"):
                        raise r.fail(
                            "fragments and modes are declared at the top of the lexer section"
                        )
                    self.rule(name)
                r.expect("}")
            else:
                self.rule(gir.INITIAL)
        r.expect("}")
        for name in self.fragments:
            if any(t.name == name for t in self.rules):
                raise GrammarError("GL1", f"`{name}` names both a fragment and a token")


def _precedence(r: _Reader) -> tuple:
    levels = []
    r.expect("{")
    while not r.at("}"):
        assoc = r.peek_word()
        if assoc not in ("left", "right", "nonassoc"):
            raise r.fail("a precedence level starts with `left`, `right` or `nonassoc`")
        r.pos += len(assoc)
        names = [r.ident("a precedence symbol")]
        while r.at(","):
            r.pos += 1
            names.append(r.ident("a precedence symbol"))
        r.expect(";")
        levels.append(gir.PrecLevel(assoc, tuple(names)))
    r.expect("}")
    return tuple(levels)


def _ref(r: _Reader) -> int:
    r.expect("$")
    if r.pos < len(r.text) and r.text[r.pos] in " \t\r\n":
        raise r.fail("`$` and its index are one token")
    return r.number("a `$` index", MAX_BODY)


def _arg(r: _Reader):
    if r.peek_word() == "span":
        r.pos += 4
        r.expect("(")
        i = _ref(r)
        r.expect(")")
        return gir.SpanOf(i)
    return gir.Ref(_ref(r))


def _action(r: _Reader):
    if r.at("$"):
        return gir.Pass(_ref(r))
    word = r.peek_word()
    if word == "append":
        r.pos += len(word)
        r.expect("(")
        target = _ref(r)
        args = []
        while r.at(","):
            r.pos += 1
            args.append(_arg(r))
            if len(args) > MAX_ARGS:
                raise r.fail(f"an action has at most {MAX_ARGS} arguments")
        r.expect(")")
        if not args:
            raise r.fail("append($i, ...) appends at least one value")
        return gir.Append(target, tuple(args))
    kind = r.ident("a node kind")
    r.expect("(")
    args = []
    if not r.at(")"):
        args.append(_arg(r))
        while r.at(","):
            r.pos += 1
            args.append(_arg(r))
            if len(args) > MAX_ARGS:
                raise r.fail(f"an action has at most {MAX_ARGS} arguments")
    r.expect(")")
    return gir.Make(kind, tuple(args))


def _parser(r: _Reader) -> tuple[list, list]:
    """Returns (nonterminals in definition order, [(lhs, rhs, action|None, prec, line)])."""
    nonterminals: list[str] = []
    alts: list = []
    r.expect("{")
    while not r.at("}"):
        line = r.line()
        lhs = r.ident("a nonterminal")
        if lhs in nonterminals:
            raise GrammarError(
                "GL1",
                f"`{lhs}` is defined twice: a nonterminal's alternatives are listed in one place",
                line,
            )
        nonterminals.append(lhs)
        r.expect(":")
        while True:
            line = r.line()
            rhs: list[str] = []
            if r.peek_word() == "empty":
                r.pos += 5
                empty = True
            else:
                empty = False
                while True:
                    word = r.peek_word()
                    if word is None or word in ("prec",) or r.at("=>") or r.at("|") or r.at(";"):
                        break
                    rhs.append(r.ident("a grammar symbol"))
                    if len(rhs) > MAX_BODY:
                        raise r.fail(f"a production body has at most {MAX_BODY} symbols")
                if not rhs:
                    raise r.fail("an empty alternative is written `empty`")
            prec = None
            if r.peek_word() == "prec":
                r.pos += 4
                prec = r.ident("a precedence symbol")
            action = None
            if r.at("=>"):
                r.pos += 2
                action = _action(r)
            alts.append((lhs, tuple(rhs), action, prec, line, empty))
            if len(alts) > MAX_PRODUCTIONS:
                raise r.fail(f"a grammar has at most {MAX_PRODUCTIONS} productions")
            if r.at("|"):
                r.pos += 1
                continue
            r.expect(";")
            break
    r.expect("}")
    if not nonterminals:
        raise r.fail("a parser section defines at least one nonterminal")
    return nonterminals, alts


def parse(text: str) -> gir.Grammar:
    """Parse and check a grammar; raise `GrammarError` (never anything else) on refusal."""
    if not isinstance(text, str):
        raise GrammarError("syntax", "a grammar is text")
    if len(text) > MAX_GRAMMAR_BYTES:
        raise GrammarError("syntax", f"a grammar is at most {MAX_GRAMMAR_BYTES} characters")
    for i, ch in enumerate(text):
        o = ord(ch)
        if o > 0x7E or (o < 0x20 and ch not in "\t\r\n"):
            raise GrammarError(
                "syntax",
                f"character U+{o:04X}: the notation is printable ASCII",
                text.count("\n", 0, i) + 1,
            )
    r = _Reader(text)
    r.word("grammar")
    name = r.ident("the grammar's name")
    r.word("version")
    version = r.number("the version", (1 << 31) - 1)
    r.expect(";")
    seen: list[str] = []
    encoding = None
    start = None
    limits = {k: v[0] for k, v in gir.LIMITS.items()}
    lexer = None
    precedence: tuple = ()
    nonterminals: list[str] = []
    alts: list = []
    target = {k: v[0] for k, v in gir.TARGET.items()}
    while not r.done():
        word = r.peek_word()
        if word not in SECTIONS:
            raise r.fail(f"expected a section ({', '.join(SECTIONS)})")
        if word in seen:
            raise r.fail(f"section `{word}` appears twice")
        if seen and SECTIONS.index(word) < SECTIONS.index(seen[-1]):
            raise r.fail(
                f"sections come in the order {', '.join(SECTIONS)}: `{word}` after `{seen[-1]}`"
            )
        seen.append(word)
        r.pos += len(word)
        if word == "encoding":
            r.skip()
            at = r.pos
            enc = r.ident("an encoding profile") if r.peek_word() not in gir.RESERVED else None
            if enc in ("UTF8", "UTF16", "UTF32"):
                raise GrammarError(
                    "GL13",
                    f"encoding {enc} awaits the Unicode database (UC-n): ASCII and BYTE are admitted",
                    r.line(at),
                )
            if enc not in regex.ALPHABETS:
                raise r.fail(f"encoding is one of {', '.join(regex.ALPHABETS)}", at)
            encoding = enc
            r.expect(";")
        elif word == "start":
            start = r.ident("the start symbol")
            r.expect(";")
        elif word == "limits":
            limits = _limits(r)
        elif word == "lexer":
            if encoding is None:
                raise r.fail("`encoding` comes before the lexer section")
            lexer = _Lexer(r, regex.ALPHABETS[encoding])
            lexer.section()
        elif word == "precedence":
            precedence = _precedence(r)
        elif word == "parser":
            nonterminals, alts = _parser(r)
        else:
            target = _target(r)
    if encoding is None:
        raise GrammarError("syntax", "a grammar declares its `encoding`")
    if lexer is None:
        raise GrammarError("syntax", "a grammar has a `lexer` section")
    if alts and start is None:
        raise GrammarError("syntax", "a grammar with a parser declares its `start` symbol")
    productions = []
    for lhs, rhs, action, prec, line, _empty in alts:
        if action is None:
            action = gir.Make(lhs, tuple(gir.Ref(i) for i in range(1, len(rhs) + 1)))
        productions.append(gir.Production(len(productions), lhs, rhs, action, prec, line))
    g = gir.Grammar(
        name=name,
        version=version,
        encoding=encoding,
        start=start,
        limits=limits,
        modes=tuple(lexer.modes),
        tokens=tuple(lexer.rules),
        precedence=precedence,
        productions=tuple(productions),
        nonterminals=tuple(nonterminals),
        target=target,
    )
    return gir.check(g)
