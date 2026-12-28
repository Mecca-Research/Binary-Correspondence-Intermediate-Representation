"""ABNF-1: the grammar-source reader -- RFC 5234 with RFC 7405, read into the normalized model.

RFC 5234 §4 gives ABNF's own grammar, with RFC 7405 §2.2's `char-val` (`%s"..."` case-sensitive,
`%i"..."` or a bare quoted string case-insensitive); `ABNF_OF_ABNF` below states that grammar,
and `read_rules(text, strict=True)` reads exactly it. ABNF-1's gate holds the two to each other:
the reader accepts a text exactly when ABNF-3's recognizer, given `ABNF_OF_ABNF`, derives it
(`bcir/tests/test_abnf.py`); and the census compares `ABNF_OF_ABNF` with the RFCs' own text
wherever the pinned sources are at hand (`tools/abnf/corpus.py --sources DIR`).

**Readings, stated rather than silent.** A line may end in LF as well as CRLF: every RFC is
published with LF line ends, and RFC 5234 §2.1 makes the external representation a matter of the
system. Outside `strict`, a grammar may also be indented as a block -- the same margin for every
rule, as RFCs print them -- so a line continues the rule above it exactly when it begins with more
white space than that margin (§3.1's "continued on following lines with leading white space"),
and the last line may end the text without a line end. An empty line ends a rule, as §4's
`c-wsp = c-nl WSP` makes it.

**Every exit is a verdict** (docs/security/laws.md L1): a grammar is read, or refused with an
`AbnfSyntaxError` naming the construct and its line and column -- never an exception of
Python's own, on any input (`bcir/tests/test_abnf.py` mutates every vendored grammar to hold it).
`print_rules` writes the canonical form, which reads back to the same model (the round trip).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from bcir.refusals import Refusal

#: ABNF's own grammar: RFC 5234 §4 with RFC 7405 §2.2's char-val, over Appendix B's core rules.
#: The reader is held to it (`read_rules(..., strict=True)` accepts what it derives).
ABNF_OF_ABNF = """\
rulelist       =  1*( rule / (*c-wsp c-nl) )
rule           =  rulename defined-as elements c-nl
rulename       =  ALPHA *(ALPHA / DIGIT / "-")
defined-as     =  *c-wsp ("=" / "=/") *c-wsp
elements       =  alternation *c-wsp
c-wsp          =  WSP / (c-nl WSP)
c-nl           =  comment / CRLF
comment        =  ";" *(WSP / VCHAR) CRLF
alternation    =  concatenation
                  *(*c-wsp "/" *c-wsp concatenation)
concatenation  =  repetition *(1*c-wsp repetition)
repetition     =  [repeat] element
repeat         =  1*DIGIT / (*DIGIT "*" *DIGIT)
element        =  rulename / group / option /
                  char-val / num-val / prose-val
group          =  "(" *c-wsp alternation *c-wsp ")"
option         =  "[" *c-wsp alternation *c-wsp "]"
char-val       =  case-insensitive-string /
                  case-sensitive-string
case-insensitive-string =
                  [ "%i" ] quoted-string
case-sensitive-string =
                  "%s" quoted-string
quoted-string  =  DQUOTE *(%x20-21 / %x23-7E) DQUOTE
num-val        =  "%" (bin-val / dec-val / hex-val)
bin-val        =  "b" 1*BIT
                  [ 1*("." 1*BIT) / ("-" 1*BIT) ]
dec-val        =  "d" 1*DIGIT
                  [ 1*("." 1*DIGIT) / ("-" 1*DIGIT) ]
hex-val        =  "x" 1*HEXDIG
                  [ 1*("." 1*HEXDIG) / ("-" 1*HEXDIG) ]
prose-val      =  "<" *(%x20-3D / %x3F-7E) ">"
"""

#: The deepest a group or option may nest: past it the read refuses rather than recurse.
MAX_NESTING = 64
#: The longest a grammar source may be, and the largest number a repeat or num-val may spell.
MAX_SOURCE = 1 << 22
MAX_NUMBER = 0x7FFFFFFF


class AbnfSyntaxError(Refusal, ValueError):
    """A grammar refused: the construct, and where (1-based line and column). `kind` says why:
    `"syntax"` -- RFC 5234 §4's grammar does not derive the text; `"meaning"` -- it does, but the
    construct means nothing (an inverted repeat, an empty range, a number past this reader's
    bound); `"limit"` -- a nesting or size budget of this reader ran out first."""

    def __init__(self, message: str, line: int = 0, column: int = 0, kind: str = "syntax"):
        super().__init__(f"{line}:{column}: {message}" if line else message)
        self.line = line
        self.column = column
        self.kind = kind


# --- the normalized model ------------------------------------------------------------------------


@dataclass(frozen=True)
class Pos:
    line: int
    column: int


@dataclass(frozen=True)
class Alt:
    """`a / b / ...`: at least two alternatives."""

    items: tuple


@dataclass(frozen=True)
class Cat:
    """`a b ...`: at least two elements, in order."""

    items: tuple


@dataclass(frozen=True)
class Rep:
    """`<min>*<max>element`; `max` None for no upper bound. `[x]` is `Rep(0, 1, x)`."""

    min: int
    max: int | None
    item: object
    option: bool = False  # written `[ ... ]` (the printer keeps the spelling)


@dataclass(frozen=True)
class Ref:
    """A rule name, compared case-insensitively (RFC 5234 §2.1): `name` is lower-cased."""

    name: str
    spelled: str
    pos: Pos = field(default=Pos(0, 0), compare=False)


@dataclass(frozen=True)
class Str:
    """A quoted string: its characters, and whether letters match in either case (§2.3,
    RFC 7405 §2.2: `%s` sensitive, `%i` or none insensitive)."""

    text: str
    sensitive: bool = False
    marked: bool = False  # written with `%i` (the printer keeps the spelling)


@dataclass(frozen=True)
class Num:
    """`%x41.42`: a sequence of values, each a terminal (§2.3)."""

    base: str
    values: tuple


@dataclass(frozen=True)
class Range:
    """`%x30-39`: one terminal in lo..hi."""

    base: str
    lo: int
    hi: int


@dataclass(frozen=True)
class Prose:
    """`<...>`: §4's prose-val, a description in words -- the last resort, which a grammar using
    it must bind explicitly before anything is recognized (ABNF-2)."""

    text: str
    pos: Pos = field(default=Pos(0, 0), compare=False)


@dataclass(frozen=True)
class Group:
    """`( ... )` around an alternation or concatenation, kept for the printer."""

    item: object


@dataclass(frozen=True)
class RuleDef:
    """One `rulename = elements` or `rulename =/ elements` as written."""

    name: str
    spelled: str
    definition: object
    incremental: bool
    pos: Pos = field(default=Pos(0, 0), compare=False)


# --- the reader --------------------------------------------------------------------------------


_ALPHA = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_DIGIT = frozenset("0123456789")
_BASES = {
    "b": (2, frozenset("01")),
    "d": (10, _DIGIT),
    "x": (16, frozenset("0123456789abcdefABCDEF")),
}


class _Reader:
    def __init__(self, source: str, strict: bool = False):
        self.s = source
        self.i = 0
        self.line = 1
        self.col = 1
        self.strict = strict
        self.meaning = None  # the first meaningless construct, raised once the read ends
        self.margin = 0 if strict else None  # the rules' indentation, fixed by the first rule

    # -- positions --------------------------------------------------------------------------

    def pos(self) -> Pos:
        return Pos(self.line, self.col)

    def fail(self, message: str, at: Pos | None = None, kind: str = "syntax"):
        at = at or self.pos()
        raise AbnfSyntaxError(message, at.line, at.column, kind)

    def meaningless(self, message: str, at: Pos | None = None) -> None:
        """A construct RFC 5234 §4 derives and that means nothing: noted, and the read goes on,
        so a text refused for its meaning is known to be well-formed to its end -- a syntax error
        anywhere in it is the refusal instead."""
        if self.meaning is None:
            at = at or self.pos()
            self.meaning = AbnfSyntaxError(message, at.line, at.column, "meaning")

    def peek(self, k: int = 0) -> str:
        j = self.i + k
        return self.s[j] if j < len(self.s) else ""

    def advance(self, n: int = 1) -> None:
        for _ in range(n):
            if self.i >= len(self.s):
                return
            if self.s[self.i] == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
            self.i += 1

    # -- white space, comments, line ends -----------------------------------------------------

    def _newline(self) -> bool:
        """CRLF or LF (a lone CR is no line end)."""
        if self.peek() == "\r" and self.peek(1) == "\n":
            self.advance(2)
            return True
        if self.peek() == "\n":
            self.advance()
            return True
        return False

    def _comment(self) -> bool:
        if self.peek() != ";":
            return False
        at = self.pos()
        self.advance()
        while self.peek() not in ("", "\n", "\r"):
            ch = self.peek()
            if not (ch in " \t" or 0x21 <= ord(ch) <= 0x7E):
                self.fail(f"a comment holds {ch!r}, which is neither WSP nor VCHAR (RFC 5234 §4)")
            self.advance()
        if self.peek() == "\r" and self.peek(1) != "\n":
            self.fail("a CR that does not begin CRLF ends a comment", at)
        return True

    def _indent_at(self, j: int) -> int | None:
        """The indentation of the line starting at `j`, or None for a blank or comment-only line."""
        k = j
        while k < len(self.s) and self.s[k] in " \t":
            k += 1
        if k >= len(self.s) or self.s[k] in "\r\n;":
            return None
        return k - j

    def _continues(self) -> bool:
        """At a line end: does the next line continue the rule -- does it begin with more white
        space than the grammar's rules are indented by? (RFC 5234 §4: `c-wsp = c-nl WSP`.) An
        empty line, or one at the rules' margin, ends the rule."""
        if self.peek() == "\r" and self.peek(1) == "\n":
            j = self.i + 2
        elif self.peek() == "\n":
            j = self.i + 1
        else:
            return False
        k = j
        while k < len(self.s) and self.s[k] in " \t":
            k += 1
        return k - j > (self.margin or 0)

    def c_wsp(self) -> bool:
        """`*c-wsp`: white space, and comments and line ends that a continuation line follows.
        True when any was consumed; a comment or line end that ends the rule is left unread."""
        moved = False
        while True:
            ch = self.peek()
            if ch in (" ", "\t"):
                self.advance()
                moved = True
                continue
            if ch == ";":
                save = (self.i, self.line, self.col)
                self._comment()
                if self._continues():
                    self._newline()
                    moved = True
                    continue
                self.i, self.line, self.col = save
                return moved
            if ch in ("\r", "\n") and self._continues():
                self._newline()
                moved = True
                continue
            return moved

    # -- the rule list ------------------------------------------------------------------------

    def rulelist(self) -> list[RuleDef]:
        rules = []
        while self.i < len(self.s):
            indent = self._indent_at(self.i)
            if indent is None:  # a blank or comment-only line
                while self.peek() in (" ", "\t"):
                    self.advance()
                self._comment()
                if self.peek() == "":
                    if self.strict:
                        self.fail("the grammar ends without a line end (RFC 5234 §4: c-nl)")
                    break
                if not self._newline():
                    self.fail("a CR that does not begin CRLF")
                continue
            if self.margin is None:
                self.margin = indent
            elif indent != self.margin:
                self.advance(indent)
                self.fail(
                    f"a rule begins at column {indent + 1}, where the grammar's rules begin at "
                    f"column {self.margin + 1}; a line indented more continues the rule above "
                    f"it, so this one continues nothing (RFC 5234 §3.1)"
                )
            self.advance(indent)
            rules.append(self.rule())
        if not rules:
            self.fail("a grammar holds at least one rule (RFC 5234 §4: rulelist = 1*( rule ... ))")
        if self.meaning is not None:
            raise self.meaning
        return rules

    def rule(self) -> RuleDef:
        at = self.pos()
        name = self.rulename()
        self.c_wsp()
        if self.peek() == "=" and self.peek(1) == "/":
            self.advance(2)
            incremental = True
        elif self.peek() == "=":
            self.advance()
            incremental = False
        else:
            self.fail(f"{name} is not followed by '=' or '=/' (RFC 5234 §4 defined-as)")
        self.c_wsp()
        definition = self.alternation(0)
        self.c_wsp()
        if self.peek() == "":
            if self.strict:
                self.fail(f"the rule {name} ends without a line end (RFC 5234 §4: rule = ... c-nl)")
            return RuleDef(name.lower(), name, definition, incremental, at)
        if not (self._comment() or self.peek() in ("\r", "\n")):
            self.fail(f"{self.peek()!r} follows the elements of {name} (RFC 5234 §4)")
        if not self._newline():
            if self.peek() != "":
                self.fail("a CR that does not begin CRLF")
            if self.strict:
                self.fail(f"the rule {name} ends without a line end (RFC 5234 §4: rule = ... c-nl)")
        return RuleDef(name.lower(), name, definition, incremental, at)

    def rulename(self) -> str:
        if self.peek() not in _ALPHA:
            self.fail(
                f"{self.peek()!r} cannot begin a rule name, which begins with ALPHA (RFC 5234 §4)"
            )
        start = self.i
        while self.peek() and (
            self.peek() in _ALPHA or self.peek() in _DIGIT or self.peek() == "-"
        ):
            self.advance()
        return self.s[start : self.i]

    # -- elements -----------------------------------------------------------------------------

    def alternation(self, depth: int):
        if depth > MAX_NESTING:
            self.fail(f"groups and options nest past {MAX_NESTING} levels", kind="limit")
        items = [self.concatenation(depth)]
        while True:
            save = (self.i, self.line, self.col)
            self.c_wsp()
            if self.peek() == "/":
                self.advance()
                self.c_wsp()
                items.append(self.concatenation(depth))
                continue
            self.i, self.line, self.col = save
            break
        return items[0] if len(items) == 1 else Alt(tuple(items))

    def concatenation(self, depth: int):
        items = [self.repetition(depth)]
        while True:
            save = (self.i, self.line, self.col)
            if not self.c_wsp():
                break
            if self.peek() in _ALPHA or self.peek() in _DIGIT or self.peek() in '*("[%<':
                items.append(self.repetition(depth))
                continue
            self.i, self.line, self.col = save
            break
        return items[0] if len(items) == 1 else Cat(tuple(items))

    def _number(self, digits: frozenset, base: int, what: str) -> int:
        start = self.i
        while self.peek() and self.peek() in digits:
            self.advance()
        text = self.s[start : self.i]
        if len(text) > 32 or int(text, base) > MAX_NUMBER:
            self.meaningless(f"{what} {text} is past this reader's bound ({MAX_NUMBER})")
            return MAX_NUMBER
        return int(text, base)

    def repetition(self, depth: int):
        at = self.pos()
        lo, hi, repeat = 1, 1, False
        if self.peek() in _DIGIT or self.peek() == "*":
            repeat = True
            lo = self._number(_DIGIT, 10, "a repeat") if self.peek() in _DIGIT else None
            if self.peek() == "*":
                self.advance()
                hi = self._number(_DIGIT, 10, "a repeat") if self.peek() in _DIGIT else None
                lo = 0 if lo is None else lo
            else:
                hi = lo
            if hi is not None and lo > hi:
                self.meaningless(
                    f"the repeat {lo}*{hi} has its bounds inverted (RFC 5234 §3.6)", at
                )
                lo = hi
        item = self.element(depth)
        if not repeat:
            return item
        return Rep(lo, hi, item)

    def element(self, depth: int):
        ch = self.peek()
        at = self.pos()
        if ch in _ALPHA:
            name = self.rulename()
            return Ref(name.lower(), name, at)
        if ch == "(":
            self.advance()
            self.c_wsp()
            inner = self.alternation(depth + 1)
            self.c_wsp()
            if self.peek() != ")":
                self.fail("a group opened here is not closed with ')' (RFC 5234 §3.5)", at)
            self.advance()
            return Group(inner)
        if ch == "[":
            self.advance()
            self.c_wsp()
            inner = self.alternation(depth + 1)
            self.c_wsp()
            if self.peek() != "]":
                self.fail("an option opened here is not closed with ']' (RFC 5234 §3.8)", at)
            self.advance()
            return Rep(0, 1, inner, option=True)
        if ch == '"':
            return self.quoted(False, False, at)
        if ch == "%":
            kind = self.peek(1)
            if kind in ("s", "S", "i", "I") and self.peek(2) == '"':
                self.advance(2)
                return self.quoted(kind in "sS", kind in "iI", at)
            if kind.lower() in _BASES:
                self.advance(2)
                return self.num_val(kind.lower(), at)
            self.fail(f"%{kind} is no num-val (b, d, x) nor RFC 7405 string (s, i)")
        if ch == "<":
            self.advance()
            start = self.i
            while self.peek() and self.peek() != ">":
                c = ord(self.peek())
                if not (0x20 <= c <= 0x3D or 0x3F <= c <= 0x7E):
                    self.fail(f"a prose-val holds {self.peek()!r} (RFC 5234 §4: %x20-3D / %x3F-7E)")
                self.advance()
            if self.peek() != ">":
                self.fail("a prose-val opened here is not closed with '>'", at)
            text = self.s[start : self.i]
            self.advance()
            return Prose(text, at)
        if ch == "":
            self.fail("the grammar ends where an element is expected")
        self.fail(f"{ch!r} begins no element (RFC 5234 §4 element)")

    def quoted(self, sensitive: bool, marked: bool, at: Pos) -> Str:
        self.advance()  # the opening quote
        start = self.i
        while self.peek() and self.peek() != '"':
            c = ord(self.peek())
            if not (0x20 <= c <= 0x21 or 0x23 <= c <= 0x7E):
                self.fail(f"a quoted string holds {self.peek()!r} (RFC 5234 §4: %x20-21 / %x23-7E)")
            self.advance()
        if self.peek() != '"':
            self.fail("a quoted string opened here is not closed", at)
        text = self.s[start : self.i]
        self.advance()
        if sensitive and not text:
            pass  # an empty %s"" is legal and matches the empty string
        return Str(text, sensitive, marked)

    def num_val(self, base: str, at: Pos):
        radix, digits = _BASES[base]
        if not (self.peek() and self.peek() in digits):
            self.fail(f"%{base} is followed by no {base}-digit (RFC 5234 §4)", at)
        first = self._number(digits, radix, "a num-val")
        if self.peek() == "-":
            self.advance()
            if not (self.peek() and self.peek() in digits):
                self.fail(f"a range %{base}{first}- has no upper value", at)
            hi = self._number(digits, radix, "a num-val")
            if hi < first:
                self.meaningless(f"the range %{base} {first}-{hi} is empty (RFC 5234 §3.4)", at)
                hi = first
            return Range(base, first, hi)
        values = [first]
        while self.peek() == ".":
            self.advance()
            if not (self.peek() and self.peek() in digits):
                self.fail(f"a concatenation %{base}... ends in '.' with no value", at)
            values.append(self._number(digits, radix, "a num-val"))
        return Num(base, tuple(values))


def read_rules(source: str, *, strict: bool = False) -> list[RuleDef]:
    """Every rule definition `source` writes, in order; `AbnfSyntaxError` otherwise. `strict`
    reads RFC 5234 §4 to the letter: rules begin at column 1 and every line ends in a line end;
    otherwise a grammar may be indented as a block and its last line may end the text."""
    if not isinstance(source, str):
        raise AbnfSyntaxError(f"a grammar is text, not {type(source).__name__}")
    if len(source) > MAX_SOURCE:
        raise AbnfSyntaxError(f"a grammar source past {MAX_SOURCE} characters", kind="limit")
    for index, ch in enumerate(source):
        if ord(ch) > 0x7E and ch not in "\t\r\n":
            line = source.count("\n", 0, index) + 1
            raise AbnfSyntaxError(
                f"{ch!r} is outside what ABNF's own grammar admits (RFC 5234 §4: WSP, VCHAR and line "
                f"ends)",
                line,
                1,
            )
    try:
        return _Reader(source, strict).rulelist()
    except RecursionError:  # pragma: no cover - MAX_NESTING bounds the recursion first
        raise AbnfSyntaxError("the grammar nests too deeply to read") from None


# --- the printer ---------------------------------------------------------------------------------


def _radix(base: str, value: int) -> str:
    if base == "x":
        return format(value, "X")
    if base == "b":
        return format(value, "b")
    return str(value)


def print_element(node) -> str:
    if isinstance(node, Alt):
        return " / ".join(print_element(i) for i in node.items)
    if isinstance(node, Cat):
        return " ".join(
            f"({print_element(i)})" if isinstance(i, Alt) else print_element(i) for i in node.items
        )
    if isinstance(node, Group):
        return f"( {print_element(node.item)} )"
    if isinstance(node, Rep):
        if node.option:
            return f"[ {print_element(node.item)} ]"
        inner = print_element(node.item)
        if isinstance(node.item, (Alt, Cat)):
            inner = f"( {inner} )"
        if node.min == node.max:
            return f"{node.min}{inner}"
        lo = "" if node.min == 0 else str(node.min)
        hi = "" if node.max is None else str(node.max)
        return f"{lo}*{hi}{inner}"
    if isinstance(node, Ref):
        return node.spelled
    if isinstance(node, Str):
        prefix = "%s" if node.sensitive else ("%i" if node.marked else "")
        return f'{prefix}"{node.text}"'
    if isinstance(node, Num):
        return f"%{node.base}" + ".".join(_radix(node.base, v) for v in node.values)
    if isinstance(node, Range):
        return f"%{node.base}{_radix(node.base, node.lo)}-{_radix(node.base, node.hi)}"
    if isinstance(node, Prose):
        return f"<{node.text}>"
    raise TypeError(f"no ABNF spelling for {type(node).__name__}")  # pragma: no cover


def print_rules(rules) -> str:
    """The canonical text of `rules`: one rule a line, at column 1, LF line ends."""
    return "".join(
        f"{r.spelled} {'=/' if r.incremental else '='} {print_element(r.definition)}\n"
        for r in rules
    )


__all__ = [
    "ABNF_OF_ABNF",
    "AbnfSyntaxError",
    "Alt",
    "Cat",
    "Group",
    "Num",
    "Pos",
    "Prose",
    "Range",
    "Ref",
    "Rep",
    "RuleDef",
    "Str",
    "print_element",
    "print_rules",
    "read_rules",
]
