"""BCIR-GEN regular expressions (GEN-2): the AST, its bounded parser, and its normal form.

A lexical rule's pattern is a regular expression over the grammar's input alphabet (an encoding
profile, `ALPHABETS`). The language is deliberately small and has one spelling for everything
(docs/languages/BCIR_GRAMMAR_LANGREF.md §3):

    "if"           a literal: printable ASCII, with \\\\ \\" \\n \\r \\t \\xHH escapes
    [a-z_\\-]      a class: characters, inclusive ranges, the same escapes plus \\] \\[ \\- \\^;
                   a hyphen or caret is always escaped, so no position changes what one means
    [^"\\n]        a negated class: the profile's alphabet minus the listed symbols
    .              every symbol of the alphabet except newline (0x0A), as in lex and re2c
    DIGIT          a fragment declared earlier in the lexer section
    ( r )          grouping
    r s            concatenation (juxtaposition; white space between atoms is insignificant)
    r | s          alternation
    r* r+ r?       repetition; r{n}  r{m,}  r{m,n}  with 0 <= m <= n <= 255, n >= 1

What is refused, each with an offset: an empty alternative, group, class or literal (write `r?`),
stacked postfix operators (`a*+` means possessive in PCRE and nothing here), an unknown escape, a
reversed range, a symbol outside the profile, a class that matches nothing, a raw control or
non-ASCII character, nesting past `MAX_DEPTH`, and a pattern past `MAX_NODES` nodes. The parser is
total: every input ends in an AST or a `RegexError`, never another exception
(docs/security/laws.md L1).

Symbols are bitmasks over the 256 octet values, so a set is one int and set algebra is integer
algebra; the alphabet partition of GEN-3 refines on those masks directly.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The encoding profiles GEN-2 admits: each names its alphabet as a mask of octet values.
#: UTF8 and UTF16/32 are declared refusals until the Unicode database lands (UC-n); see the
#: generator roadmap §6.
ALPHABETS: dict[str, int] = {"ASCII": (1 << 128) - 1, "BYTE": (1 << 256) - 1}
NEWLINE = 0x0A
MAX_DEPTH = 64
MAX_NODES = 4096
MAX_REPEAT = 255
MAX_TREE_DEPTH = 192
MAX_EXPANDED = 1 << 16

_ESCAPES = {"\\": 0x5C, '"': 0x22, "n": 0x0A, "r": 0x0D, "t": 0x09}
_CLASS_ESCAPES = {**_ESCAPES, "]": 0x5D, "[": 0x5B, "-": 0x2D, "^": 0x5E}
_HEX = "0123456789abcdefABCDEF"


class RegexError(ValueError):
    """A pattern that is not a BCIR-GEN regular expression; ``offset`` indexes the source text."""

    def __init__(self, offset: int, message: str) -> None:
        super().__init__(f"offset {offset}: {message}")
        self.offset = offset
        self.message = message


# --- the AST ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sym:
    """One input symbol drawn from a non-empty set, as a bitmask of octet values."""

    mask: int


@dataclass(frozen=True)
class Eps:
    """The empty string (only ever produced by normalization, e.g. `x{0,1}`'s absent arm)."""


@dataclass(frozen=True)
class Cat:
    items: tuple


@dataclass(frozen=True)
class Alt:
    items: tuple


@dataclass(frozen=True)
class Rep:
    item: object
    lo: int
    hi: int | None  # None: unbounded


Node = Sym | Eps | Cat | Alt | Rep


def nullable(node: Node) -> bool:
    """Does the pattern match the empty string? A token rule that does is refused (GL10)."""
    if isinstance(node, Sym):
        return False
    if isinstance(node, Eps):
        return True
    if isinstance(node, Cat):
        return all(nullable(i) for i in node.items)
    if isinstance(node, Alt):
        return any(nullable(i) for i in node.items)
    return node.lo == 0 or nullable(node.item)


def masks(node: Node) -> list[int]:
    """Every symbol set the pattern mentions, in a stable order (the partition's input)."""
    out: list[int] = []
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Sym):
            out.append(n.mask)
        elif isinstance(n, (Cat, Alt)):
            stack.extend(reversed(n.items))
        elif isinstance(n, Rep):
            stack.append(n.item)
    return out


# --- normal form -----------------------------------------------------------------------------


def normalize(node: Node) -> Node:
    """The canonical form the grammar digest covers.

    Concatenations and alternations are flattened; ε is dropped from a concatenation; the
    symbol sets of an alternation merge into one set; an alternation's arms are deduplicated
    and ordered by their canonical text (an alternation inside one rule is commutative: the
    automaton, not the order, decides a match); `r{1,1}` is `r`; `r{0,0}` is ε; and nested
    unbounded repetitions collapse ((r+)* = (r*)+ = r*, (r+)+ = r+). Two patterns that differ
    only in those spellings get one normal form, so they share a digest; any change to the
    language they denote changes it."""
    if isinstance(node, (Sym, Eps)):
        return node
    if isinstance(node, Cat):
        flat: list[Node] = []
        for item in node.items:
            n = normalize(item)
            if isinstance(n, Cat):
                flat.extend(n.items)
            elif not isinstance(n, Eps):
                flat.append(n)
        if not flat:
            return Eps()
        return flat[0] if len(flat) == 1 else Cat(tuple(flat))
    if isinstance(node, Alt):
        arms: list[Node] = []
        merged = 0
        for item in node.items:
            n = normalize(item)
            for arm in n.items if isinstance(n, Alt) else (n,):
                if isinstance(arm, Sym):
                    merged |= arm.mask
                else:
                    arms.append(arm)
        if merged:
            arms.append(Sym(merged))
        unique = {to_text(a): a for a in arms}
        ordered = [unique[k] for k in sorted(unique)]
        return ordered[0] if len(ordered) == 1 else Alt(tuple(ordered))
    item = normalize(node.item)
    lo, hi = node.lo, node.hi
    if isinstance(item, Eps) or hi == 0:
        return Eps()
    if lo == 1 and hi == 1:
        return item
    if (
        hi is None
        and lo in (0, 1)
        and isinstance(item, Rep)
        and item.hi is None
        and item.lo in (0, 1)
    ):
        return Rep(item.item, 0 if 0 in (lo, item.lo) else 1, None)
    return Rep(item, lo, hi)


# --- canonical text --------------------------------------------------------------------------


def _char(code: int, in_class: bool) -> str:
    table = _CLASS_ESCAPES if in_class else _ESCAPES
    for spelled, value in table.items():
        if value == code:
            return "\\" + spelled
    if 0x20 <= code <= 0x7E:
        return chr(code)
    return f"\\x{code:02x}"


def _set_text(mask: int) -> str:
    codes = [c for c in range(256) if mask >> c & 1]
    if len(codes) == 1:
        return '"' + _char(codes[0], False) + '"'
    parts: list[str] = []
    i = 0
    while i < len(codes):
        j = i
        while j + 1 < len(codes) and codes[j + 1] == codes[j] + 1:
            j += 1
        if j == i:
            parts.append(_char(codes[i], True))
        elif j == i + 1:
            parts.append(_char(codes[i], True) + _char(codes[j], True))
        else:
            parts.append(_char(codes[i], True) + "-" + _char(codes[j], True))
        i = j + 1
    return "[" + "".join(parts) + "]"


def to_text(node: Node) -> str:
    """The canonical spelling: the pattern parses back to the same normal form."""
    if isinstance(node, Sym):
        return _set_text(node.mask)
    if isinstance(node, Eps):
        return "()"  # never re-parsed: ε only exists inside a normal form, never as a rule
    if isinstance(node, Alt):
        return " | ".join(to_text(i) for i in node.items)
    if isinstance(node, Cat):
        parts: list[str] = []
        run: list[int] = []  # consecutive single symbols, spelled as one literal
        for item in node.items + (None,):
            if isinstance(item, Sym) and item.mask & (item.mask - 1) == 0:
                run.append(item.mask.bit_length() - 1)
                continue
            if run:
                parts.append('"' + "".join(_char(c, False) for c in run) + '"')
                run = []
            if item is not None:
                parts.append(f"({to_text(item)})" if isinstance(item, Alt) else to_text(item))
        return " ".join(parts)
    inner = to_text(node.item)
    if isinstance(node.item, (Alt, Cat, Rep)):
        inner = f"({inner})"
    lo, hi = node.lo, node.hi
    if (lo, hi) == (0, None):
        op = "*"
    elif (lo, hi) == (1, None):
        op = "+"
    elif (lo, hi) == (0, 1):
        op = "?"
    elif hi is None:
        op = f"{{{lo},}}"
    elif lo == hi:
        op = f"{{{lo}}}"
    else:
        op = f"{{{lo},{hi}}}"
    return inner + op


# --- the bounded parser ----------------------------------------------------------------------


def skip_space(text: str, pos: int) -> int:
    """Skip white space and ``//`` / ``/* */`` comments (the notation's own rule, shared)."""
    n = len(text)
    while pos < n:
        c = text[pos]
        if c in " \t\r\n":
            pos += 1
        elif text.startswith("//", pos):
            end = text.find("\n", pos)
            pos = n if end < 0 else end + 1
        elif text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            if end < 0:
                raise RegexError(pos, "a comment is not closed")
            pos = end + 2
        else:
            break
    return pos


class _Parser:
    def __init__(
        self, text: str, alphabet: int, fragments: dict[str, Node], stops: tuple[str, ...]
    ):
        self.text = text
        self.alphabet = alphabet
        self.fragments = fragments
        self.stops = stops
        self.nodes = 0

    def _count(self, pos: int) -> None:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise RegexError(pos, f"a pattern has at most {MAX_NODES} nodes")

    def _at_stop(self, pos: int) -> bool:
        return pos >= len(self.text) or any(self.text.startswith(s, pos) for s in self.stops)

    def alt(self, pos: int, depth: int) -> tuple[Node, int]:
        if depth > MAX_DEPTH:
            raise RegexError(pos, f"a pattern nests at most {MAX_DEPTH} groups deep")
        arms: list[Node] = []
        while True:
            start = pos
            node, pos = self.cat(pos, depth)
            if node is None:
                raise RegexError(start, "an empty alternative (write `r?` for an optional part)")
            arms.append(node)
            pos = skip_space(self.text, pos)
            if pos < len(self.text) and self.text[pos] == "|":
                pos += 1
                continue
            return (arms[0] if len(arms) == 1 else Alt(tuple(arms))), pos

    def cat(self, pos: int, depth: int) -> tuple[Node | None, int]:
        items: list[Node] = []
        while True:
            pos = skip_space(self.text, pos)
            if self._at_stop(pos) or self.text[pos] in "|)":
                break
            atom, pos = self.atom(pos, depth)
            atom, pos = self.postfix(atom, pos)
            items.append(atom)
        if not items:
            return None, pos
        return (items[0] if len(items) == 1 else Cat(tuple(items))), pos

    def postfix(self, atom: Node, pos: int) -> tuple[Node, int]:
        text = self.text
        if pos >= len(text) or text[pos] not in "*+?{":
            return atom, pos
        c = text[pos]
        self._count(pos)
        if c == "*":
            node, pos = Rep(atom, 0, None), pos + 1
        elif c == "+":
            node, pos = Rep(atom, 1, None), pos + 1
        elif c == "?":
            node, pos = Rep(atom, 0, 1), pos + 1
        else:
            node, pos = self.bounds(atom, pos)
        if pos < len(text) and text[pos] in "*+?{":
            raise RegexError(pos, "repetition operators do not stack: group the operand first")
        return node, pos

    def _number(self, pos: int) -> tuple[int, int]:
        text = self.text
        end = pos
        while end < len(text) and text[end] in "0123456789":
            end += 1
        digits = text[pos:end]
        if not digits:
            raise RegexError(pos, "a repetition bound is a decimal number")
        if len(digits) > 1 and digits[0] == "0":
            raise RegexError(pos, "a repetition bound has no leading zero")
        if len(digits) > 3 or int(digits) > MAX_REPEAT:
            raise RegexError(pos, f"a repetition bound is at most {MAX_REPEAT}")
        return int(digits), end

    def bounds(self, atom: Node, pos: int) -> tuple[Node, int]:
        text = self.text
        lo, pos = self._number(pos + 1)
        hi: int | None = lo
        if pos < len(text) and text[pos] == ",":
            pos += 1
            if pos < len(text) and text[pos] == "}":
                hi = None
            else:
                hi, pos = self._number(pos)
        if pos >= len(text) or text[pos] != "}":
            raise RegexError(pos, "a repetition bound closes with `}`")
        if hi is not None and (hi < lo or hi == 0):
            raise RegexError(pos, "a repetition's upper bound is at least 1 and its lower bound")
        return Rep(atom, lo, hi), pos + 1

    def _escape(self, pos: int, table: dict[str, int]) -> tuple[int, int]:
        text = self.text
        if pos + 1 >= len(text):
            raise RegexError(pos, "an escape is not finished")
        e = text[pos + 1]
        if e == "x":
            hexits = text[pos + 2 : pos + 4]
            if len(hexits) != 2 or any(h not in _HEX for h in hexits):
                raise RegexError(pos, "`\\x` takes exactly two hexadecimal digits")
            return int(hexits, 16), pos + 4
        if e in table:
            return table[e], pos + 2
        raise RegexError(pos, f"unknown escape `\\{e}`")

    def _plain(self, pos: int) -> int:
        code = ord(self.text[pos])
        if not 0x20 <= code <= 0x7E:
            raise RegexError(pos, f"a raw character 0x{code:02x} (escape it as \\xHH)")
        return code

    def _in_alphabet(self, code: int, pos: int) -> None:
        if not self.alphabet >> code & 1:
            raise RegexError(pos, f"symbol 0x{code:02x} is outside the encoding profile")

    def atom(self, pos: int, depth: int) -> tuple[Node, int]:
        text = self.text
        c = text[pos]
        self._count(pos)
        if c == "(":
            node, end = self.alt(pos + 1, depth + 1)
            end = skip_space(text, end)
            if end >= len(text) or text[end] != ")":
                raise RegexError(pos, "a group is not closed")
            return node, end + 1
        if c == ")":
            raise RegexError(pos, "an unmatched `)`")
        if c == '"':
            return self.literal(pos)
        if c == "[":
            return self.klass(pos)
        if c == ".":
            return Sym(self.alphabet & ~(1 << NEWLINE)), pos + 1
        if c.isascii() and (c.isalpha() or c == "_"):
            end = pos
            while (
                end < len(text)
                and text[end].isascii()
                and (text[end].isalnum() or text[end] == "_")
            ):
                end += 1
            name = text[pos:end]
            if name not in self.fragments:
                raise RegexError(pos, f"`{name}` is not a fragment declared before this rule")
            return self.fragments[name], end
        raise RegexError(
            pos, f"unexpected `{c}` in a pattern" if c.isprintable() else "unexpected character"
        )

    def literal(self, pos: int) -> tuple[Node, int]:
        text = self.text
        start = pos
        pos += 1
        items: list[Node] = []
        while True:
            if pos >= len(text):
                raise RegexError(start, "a literal is not closed")
            c = text[pos]
            if c == '"':
                pos += 1
                break
            if c == "\\":
                code, pos = self._escape(pos, _ESCAPES)
            else:
                code = self._plain(pos)
                pos += 1
            self._in_alphabet(code, pos - 1)
            self._count(pos)
            items.append(Sym(1 << code))
        if not items:
            raise RegexError(start, 'an empty literal `""` matches nothing; omit it')
        return (items[0] if len(items) == 1 else Cat(tuple(items))), pos

    def _class_symbol(self, pos: int) -> tuple[int, int]:
        c = self.text[pos]
        if c == "\\":
            return self._escape(pos, _CLASS_ESCAPES)
        if c in '-^["':
            raise RegexError(pos, f"`{c}` inside a class is written `\\{c}`")
        return self._plain(pos), pos + 1

    def klass(self, pos: int) -> tuple[Node, int]:
        text = self.text
        start = pos
        pos += 1
        negate = pos < len(text) and text[pos] == "^"
        if negate:
            pos += 1
        mask = 0
        while True:
            if pos >= len(text):
                raise RegexError(start, "a class is not closed")
            if text[pos] == "]":
                pos += 1
                break
            lo, pos = self._class_symbol(pos)
            hi = lo
            if pos < len(text) and text[pos] == "-":
                if pos + 1 >= len(text) or text[pos + 1] == "]":
                    raise RegexError(pos, "a range needs an upper end (a literal hyphen is `\\-`)")
                hi, pos = self._class_symbol(pos + 1)
                if hi < lo:
                    raise RegexError(pos, "a reversed range")
            for code in (lo, hi):
                self._in_alphabet(code, pos - 1)
            mask |= ((1 << (hi + 1)) - 1) ^ ((1 << lo) - 1)
        if mask == 0:
            raise RegexError(start, "an empty class `[]` matches nothing")
        if negate:
            mask = self.alphabet & ~mask
            if mask == 0:
                raise RegexError(start, "a negated class that matches no symbol of the profile")
        return Sym(mask), pos


def parse_at(
    text: str,
    pos: int,
    *,
    alphabet: int,
    fragments: dict[str, Node] | None = None,
    stops: tuple[str, ...] = (";",),
) -> tuple[Node, int]:
    """Parse a pattern starting at ``pos`` up to (not including) the first top-level stop
    string; return its normal form and the stop's offset."""
    parser = _Parser(text, alphabet, dict(fragments or {}), stops)
    start = skip_space(text, pos)
    if parser._at_stop(start):
        raise RegexError(start, "a rule needs a pattern")
    try:
        node, end = parser.alt(start, 0)
    except RecursionError:  # pragma: no cover - MAX_DEPTH bounds the recursion well below this
        raise RegexError(start, "a pattern nests too deep") from None
    end = skip_space(text, end)
    if end < len(text) and text[end] == ")":
        raise RegexError(end, "an unmatched `)`")
    if not parser._at_stop(end):
        raise RegexError(end, "unexpected text after the pattern")
    depth, size = measure(node)
    if depth > MAX_TREE_DEPTH:
        raise RegexError(
            start, f"a pattern with its fragments inlined nests at most {MAX_TREE_DEPTH} deep"
        )
    if size > MAX_EXPANDED:
        raise RegexError(
            start, f"a pattern with its fragments inlined has at most {MAX_EXPANDED} nodes"
        )
    return normalize(node), end


def measure(node: Node) -> tuple[int, int]:
    """(depth, size) of a pattern with every fragment inlined, computed without recursion and
    with a memo by identity: fragments make the AST a DAG, so a naive walk of `F2 = F1 F1`,
    `F3 = F2 F2`, ... costs 2^n. These two numbers are what bound every recursive pass after
    the parser (normal form, canonical text, the NFA)."""
    memo: dict[int, tuple[int, int]] = {}
    stack: list[tuple[Node, bool]] = [(node, False)]
    while stack:
        n, done = stack.pop()
        key = id(n)
        if key in memo:
            continue
        kids = n.items if isinstance(n, (Cat, Alt)) else (n.item,) if isinstance(n, Rep) else ()
        if not done:
            stack.append((n, True))
            stack.extend((k, False) for k in kids if id(k) not in memo)
            continue
        depth = 1 + max((memo[id(k)][0] for k in kids), default=0)
        size = 1 + sum(memo[id(k)][1] for k in kids)
        memo[key] = (depth, min(size, MAX_EXPANDED + 1))
    return memo[id(node)]


def parse(
    text: str, *, alphabet: int = ALPHABETS["BYTE"], fragments: dict[str, Node] | None = None
) -> Node:
    """Parse a whole string as one pattern (the stops never occur: the end of text is the stop)."""
    node, end = parse_at(text, 0, alphabet=alphabet, fragments=fragments, stops=())
    if end != len(text):
        raise RegexError(end, "unexpected text after the pattern")
    return node
