"""IF-13: the CSN.1 reader -- descriptions to a syntax tree, or a refusal that names what it met.

The notation is TS 24.007 Annex B's: bits ("0", "1", "bit"), the null string, concatenation,
choice ("|"), braces, references and definitions ("< name > ::= ... ;"), the spare parts ("L", "H",
"< spare bit >", "< spare padding >"), labels ("< name : description >"), comments ("--" to the end
of the line) and the exponent rule A2: a count in parentheses, "*n", "(*)" and "**". Beside it, the
constructions TS 44.060's descriptions use, each read as that specification uses it:

* "A = B": received as A, sent as B (a send construction); "< no string >" is the empty set, so a
  part sent as it is never sent;
* "A ! B": B is an error branch -- received, labelled for error handling, never sent;
* "A & B": the bits A spans, read as B ("< bit (n) > & < struct >");
* "A exclude B": the strings of A that are not B;
* "A == bits": A, holding exactly those bits (a value restriction, as "bit (6) == 000001");
* "{ ... } //": the group may be truncated at the end of the message, bits '0' assumed;
* "val(name)" in an exponent: the value of a field read before it, with "+ - * /"; and
  "val(name + n)", as TS 44.060 writes it, for "val(name) + n";
* "octet": eight bits.

Precedence, loosest first: "!", "|", "=", concatenation, "&" and "exclude" (between two single
parts, as the specifications write them: "bit (5) exclude 00000", "< bit (n) > & < struct >"), then
the postfix exponents, "==" and "//". Names are compared as Annex B rule B5 says: case is not significant, nor
are leading or trailing spaces, and a run of spaces is one space. A construction the reader does not
know -- a function in an exponent, an ellipsis standing for omitted text -- is a refusal, never a
guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bcir.refusals import Refusal, read_number

MAX_NUMBER = 1024  # the digits of a number, and
MAX_DEPTH = 64  # the brackets that stand open at once: bounds of BCIR's own

_DIGITS, _BITS = re.compile("[0-9]+"), re.compile("[01]+")
_STRING = re.compile(r"(-|[ \t]+)string\b")


class Csn1Error(Refusal, ValueError):
    """A description this reader refuses, with where."""

    def __init__(self, message: str, at: int = -1):
        super().__init__(message if at < 0 else f"{message} (at {at})")
        self.at = at


# --- the syntax tree -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Bits:
    """Literal bits, "0" and "1"."""

    value: str


@dataclass(frozen=True)
class Pad:
    """ "L" or "H": the padding pattern's bit at this position, or the other one."""

    which: str


@dataclass(frozen=True)
class Null:
    """The null string."""


@dataclass(frozen=True)
class AnyBit:
    """ "bit": one bit, either value; `width` 8 for "octet"."""

    width: int = 1


@dataclass(frozen=True)
class Ref:
    """ "< name >": the definition of `name`, or one of the spare parts."""

    name: str


@dataclass(frozen=True)
class Label:
    """ "< name : description >"."""

    name: str
    body: object


@dataclass(frozen=True)
class Concat:
    items: tuple


@dataclass(frozen=True)
class Choice:
    alts: tuple


@dataclass(frozen=True)
class Errors:
    """ "A ! B ! C": A, else the error branches B, C."""

    body: object
    branches: tuple


@dataclass(frozen=True)
class Send:
    """ "A = B": received as A, sent as B."""

    received: object
    sent: object


@dataclass(frozen=True)
class Within:
    """ "A & B": the bits A spans, read as B."""

    span: object
    body: object


@dataclass(frozen=True)
class Exclude:
    """ "A exclude B"."""

    body: object
    excluded: object


@dataclass(frozen=True)
class Repeat:
    """An exponent: `count` an arithmetic expression, or None for "(*)" and "**"."""

    body: object
    count: object


@dataclass(frozen=True)
class Equals:
    """ "A == bits"."""

    body: object
    value: str


@dataclass(frozen=True)
class Truncated:
    """ "{ ... } //"."""

    body: object


@dataclass(frozen=True)
class Num:
    value: int


@dataclass(frozen=True)
class Val:
    name: str


@dataclass(frozen=True)
class BinOp:
    op: str
    left: object
    right: object


@dataclass(frozen=True)
class Definition:
    """A definition: its name, its description, where it starts, and how many characters of text
    after its ';' were not read (only ever the last definition of a text: the explanation a
    specification prints after a description, in the same cell)."""

    name: str
    body: object
    start: int
    tail: int = 0


def norm(name: str) -> str:
    """A name as rule B5 compares it: case-insensitive, trimmed, spaces collapsed."""
    return " ".join(name.split()).lower()


# --- the reader ----------------------------------------------------------------------------------

_KEYWORDS = ("null", "bit", "octet", "exclude", "val")
#: A reference to one of Annex B's predefined sets with an exponent inside the brackets (NOTE 2 of
#: B.1.3: "(" and ")" within a reference, as the advanced rules use them).
_SIZED = re.compile(
    r"\s*(spare bit|spare bits|bit string|octet string|half octet|spare half octet)\s*\((.*)\)\s*",
    re.IGNORECASE | re.DOTALL,
)
#: What each sized set repeats: B.1.3's "< octet string(i) > ::= < octet >(i)", and so on.
_UNIT = {"octet string": "octet", "bit string": "bit", "spare bits": "spare bit"}
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def strip_comments(text: str) -> str:
    """Rule G1: "--" to the end of the line, kept as spaces so positions stay put."""
    return re.sub(r"--[^\n]*", lambda m: " " * len(m.group(0)), text)


class _Reader:
    def __init__(self, text: str):
        self.s = text
        self.i = 0
        self.depth = 0

    # -- characters ---------------------------------------------------------------------------

    def ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def peek(self, n: int = 1) -> str:
        self.ws()
        return self.s[self.i : self.i + n]

    def take(self, lit: str) -> bool:
        if self.peek(len(lit)) == lit:
            self.i += len(lit)
            return True
        return False

    def expect(self, lit: str) -> None:
        if not self.take(lit):
            got = self.s[self.i : self.i + 12].replace("\n", " ")
            raise Csn1Error(f"expected {lit!r}, found {got!r}", self.i)

    def word(self) -> str:
        """A keyword at the cursor, as a whole word, or ""."""
        self.ws()
        m = _WORD.match(self.s, self.i)
        if not m:
            return ""
        w = m.group(0)
        if w in ("L", "H") or w in _KEYWORDS:
            return w
        if w.startswith("bit") and w[3:].isdigit():
            return ""
        return ""

    def take_word(self, w: str) -> bool:
        if self.word() == w and _WORD.match(self.s, self.i).group(0) == w:
            self.i += len(w)
            return True
        return False

    def raw_until(self, stops: str) -> str:
        """Text up to one of `stops` outside parentheses and angle brackets."""
        depth, start = 0, self.i
        while self.i < len(self.s):
            c = self.s[self.i]
            if c in "(<":
                depth += 1
            elif c in ")>" and depth:
                depth -= 1
            elif depth == 0 and c in stops:
                return self.s[start : self.i]
            self.i += 1
        raise Csn1Error(f"unterminated: no {stops!r}", start)

    # -- descriptions -------------------------------------------------------------------------

    def expr(self):
        body = self.choice()
        branches = []
        while self.take("!"):
            branches.append(self.choice())
        return Errors(body, tuple(branches)) if branches else body

    def choice(self):
        alts = [self.send()]
        while self.take("|"):
            alts.append(self.send())
        return Choice(tuple(alts)) if len(alts) > 1 else alts[0]

    def send(self):
        received = self.concat()
        if self.peek(2) != "==" and self.take("="):
            return Send(received, self.concat())
        return received

    def concat(self):
        items = []
        while True:
            c = self.peek()
            if not c or c in "|!&}>;):" or (c == "=" and self.peek(2) != "=="):
                break
            if self.word() == "exclude":
                break
            items.append(self.within())
        if not items:
            got = self.s[self.i : self.i + 12].replace("\n", " ")
            raise Csn1Error(f"an empty description before {got!r}", self.i)
        return Concat(tuple(items)) if len(items) > 1 else items[0]

    def within(self):
        """ "A & B" and "A exclude B", between two single parts: "bit (5) exclude 00000",
        "< bit (n) > & < struct >"; a part's exponents bind tighter."""
        node = self.postfix()
        while True:
            if self.take("&"):
                node = Within(node, self.postfix())
            elif self.take_word("exclude"):
                node = Exclude(node, self.postfix())
            else:
                return node

    def postfix(self):
        node = self.primary()
        while True:
            if self.take("**"):
                node = Repeat(node, None)
            elif self.peek() == "(":
                self.take("(")
                if self.take("*"):
                    self.expect(")")
                    node = Repeat(node, None)
                else:
                    count = self.arith()
                    self.expect(")")
                    node = Repeat(node, count)
            elif self.peek() == "*":
                self.take("*")
                count = self.factor()  # "*n", "*(expr)", and "* val(name)" as 44.060 writes it
                node = Repeat(node, count)
            elif self.take("=="):
                node = Equals(node, self.literal_bits())
            elif self.take("//"):
                node = Truncated(node)
            else:
                return node

    def literal_bits(self) -> str:
        out = []
        while True:
            self.ws()
            m = _BITS.match(self.s, self.i)
            if not m:
                break
            out.append(m[0])
            self.i = m.end()
        if not out:
            raise Csn1Error("'==' takes literal bits", self.i)
        return "".join(out)

    def number(self) -> Num:
        self.ws()
        m = _DIGITS.match(self.s, self.i)
        if not m:
            raise Csn1Error("expected a number", self.i)
        self.i = m.end()
        return Num(read_number(m[0], Csn1Error, most=MAX_NUMBER))

    def within_brackets(self, read):
        """What `read` reads behind a bracket: at most `MAX_DEPTH` stand open at once."""
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise Csn1Error(f"brackets nested past {MAX_DEPTH}", self.i)
        try:
            return read()
        finally:
            self.depth -= 1

    def primary(self):
        c = self.peek()
        if c == "…":
            raise Csn1Error("an ellipsis stands for omitted text: no description", self.i)
        if c in "01":
            m = _BITS.match(self.s, self.i)
            self.i = m.end()
            return Bits(m[0])
        if c == "{":
            self.take("{")
            body = self.within_brackets(self.expr)
            self.expect("}")
            return body
        if c == "<":
            return self.within_brackets(self.angle)
        w = self.word()
        if w and self.take_word(w):
            if w == "null":
                return Null()
            if w == "bit":
                # TS 24.008 writes "bit-string(n)" and "bit string(n)" for "bit (n)"; with no
                # exponent the string is "bit**" (B.1.3's < bit string >)
                m = _STRING.match(self.s, self.i)
                if m:
                    self.i = m.end()
                    if self.peek() != "(":
                        return Repeat(AnyBit(), None)
                return AnyBit()
            if w == "octet":
                return AnyBit(8)
            if w in ("L", "H"):
                return Pad(w)
        got = self.s[self.i : self.i + 16].replace("\n", " ")
        raise Csn1Error(f"no description starts with {got!r}", self.i)

    def angle(self):
        start = self.i
        self.expect("<")
        save = self.i
        name = self.raw_until(":>")
        m = _SIZED.fullmatch(name)
        if m and self.s[self.i] == ">":  # "< spare bit (n) >", "< octet string (i) >": Annex B's
            self.i += 1  # predefined sets with their exponent
            inner = _Reader(m.group(2))
            count = inner.arith()
            inner.ws()
            if inner.i != len(inner.s):
                raise Csn1Error("text after an exponent", start)
            base = " ".join(m.group(1).split()).lower()
            return Repeat(Ref(_UNIT.get(base, base)), count)
        if re.match(r"\s*(bit|octet)\b", name) and self.s[self.i] == ">":
            after = self.i
            self.i = save  # "< bit (val(n)) >", "< bit (n) & { ... } >": a description, unnamed
            try:
                body = self.expr()
                if self.peek() == ">":
                    self.i += 1
                    return body
            except Csn1Error:
                pass
            self.i = after + 1  # "< bit pair >" (B.1.1.5's example): a name that starts with "bit"
            return Ref(" ".join(name.split()))
        if self.s[self.i] == ":":
            self.i += 1
            if not name.strip():
                raise Csn1Error("a label needs a name", start)
            here = self.i
            inner = self.raw_until(">")
            if inner.strip() and not re.search(
                r"[{}|!=&<*()]|\b(bit|octet|null)\b|\b[01]+\b", inner
            ):
                self.i += 1  # "< GLOBAL_TFI : Global TFI IE >": a reference written bare
                return Label(" ".join(name.split()), Ref(" ".join(inner.split())))
            self.i = here
            body = self.expr()
            self.expect(">")
            return Label(" ".join(name.split()), body)
        self.i += 1
        if not name.strip():
            raise Csn1Error("a reference needs a name", start)
        return Ref(" ".join(name.split()))

    # -- arithmetic ---------------------------------------------------------------------------

    def arith(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.s[self.i]
            self.i += 1
            node = BinOp(op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek() in ("*", "/") and self.peek(2) not in ("**", "//"):
            op = self.s[self.i]
            self.i += 1
            node = BinOp(op, node, self.factor())
        return node

    def factor(self):
        c = self.peek()
        if c.isdigit():
            return self.number()
        if c == "(":
            self.take("(")
            node = self.within_brackets(self.arith)
            self.expect(")")
            return node
        if self.take_word("val"):
            at = self.i
            self.expect("(")
            name = self.raw_until(")")
            self.i += 1
            name = " ".join(name.split())
            if not name:
                raise Csn1Error("val() without the name of a label", at)
            m = re.fullmatch(r"(.+) ([-+]) ?([0-9]+)", name)
            if m:  # TS 44.060 writes "val(N_3G + 1)" for "val(N_3G) + 1", eight times alike
                return BinOp(
                    m.group(2),
                    Val(m.group(1)),
                    Num(read_number(m.group(3), Csn1Error, most=MAX_NUMBER)),
                )
            if re.search(r" [-+*/] | [-+*/][0-9]|^[0-9]+$", name):
                raise Csn1Error(f"val() of an expression, not a name: val({name})", at)
            return Val(name)
        m = _WORD.match(self.s, self.i)
        if m:
            raise Csn1Error(
                f"a function in an exponent, {m.group(0)}(...): defined in prose", self.i
            )
        raise Csn1Error("expected a count", self.i)


#: Where a definition starts: "< name > ::=", or as the specifications also spell it, with a space
#: or a no-break space between the colons or before "=". Their tables often end a definition with no
#: ';' before the next one starts, so a definition runs to the next start (rule B6's ';' is "when
#: needed ... when compilability is looked for").
_START = re.compile(r"<([^<>]*)>\s*:\s*:\s*=")


def _prose(text: str) -> bool:
    """Whether text after a description is prose: it starts with a word, and not one of CSN.1's
    (so "< C_VALUE : bit (6) >" after a ';' printed too early stays a refusal)."""
    m = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)", text)
    return m is not None and m.group(1) not in ("null", "bit", "octet", "L", "H", "val", "exclude")


def parse(text: str) -> tuple[list[Definition], list[tuple[str, str]]]:
    """Every definition of `text`, and each one refused as (its name, why). A definition runs from its
    "< name > ::=" to the next one's, its ';' optional at that end; one refused takes no other with
    it. After the last definition's ';' (rule B6: the ';' ends a definition), what remains is the
    text beside the description, not read and counted in `Definition.tail`; anywhere else, text
    after a description is a refusal."""
    clean = strip_comments(text)
    starts = [m for m in _START.finditer(clean)]
    out, refused = [], []
    for k, m in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < len(starts) else len(clean)
        name = " ".join(m.group(1).split())
        r = _Reader(clean[:end])
        r.i = m.end()
        try:
            body = r.expr()
            terminated = r.take(";")
            r.ws()
            tail = 0
            if r.i != end:
                if terminated and k == len(starts) - 1 and _prose(clean[r.i : end]):
                    tail = end - r.i  # after the text's last ';': prose beside the description
                else:
                    got = clean[r.i : min(end, r.i + 16)].replace("\n", " ")
                    raise Csn1Error(f"text after the description: {got!r}", r.i)
            out.append(Definition(name, body, m.start(), tail))
        except Csn1Error as exc:
            refused.append((name, str(exc)))
    return out, refused


def parse_one(text: str):
    """One description (no definition around it), for tests and tools."""
    r = _Reader(strip_comments(text))
    body = r.expr()
    r.ws()
    if r.i != len(r.s):
        raise Csn1Error("text after the description", r.i)
    return body
