"""IF-15: CDDL (RFC 8610, its syntax as RFC 9682 has it) -- a reader held to the RFC's own grammar, and a
validator of CBOR data items (`bcir.formats.cbor`) against it.

**Reading.** RFC 9682 Appendix A gives CDDL's syntax in ABNF. As ABNF alone that grammar is ambiguous, and its
own comment "preempted by above" asks for an ordered choice, so it is read as a parsing expression grammar: of
alternatives the first that matches is taken, a repetition takes all there is, and nothing is given back. A name,
a number and an occurrence are whole with that, as RFC 8610 §3.1 has it: `tstr.size 4` is the name `tstr.size`
and a 4, and `{1*2: int}` one to two of nothing. One choice is of another kind. A rule's right side is a type or
an entry of a group and is the longer of the two, for `a = b: int` begins with the type `b`; a name alone is a
type until the rules say that it names a group. A text is read once, and may nest `MAX_DEPTH` levels
(`bcir/tests/test_cddl.py` holds it to the RFC's grammar, over samples of it and what changed octets make of them).

**Validation** (§2, §3, Appendices A and C). A type is a set of data items. A group is matched as a
parsing expression grammar: of alternatives the first that matches is taken, an occurrence takes as
much as there is, and what has been taken is not given back, so `[* int, int]` holds nothing. The
members of a map have no order. An entry takes any that are left and that it matches; where it may not
take all of them, a choice that lets the rest match is looked for (§3.5.3), so the order of a map's
pairs never tells. A cut (`^ =>`, and `:` always) holds the members whose keys are of its key type: no
later entry may take one of them, and one with another value makes its entry fail, though it be
optional (§3.5.4). The controls are `.size`, `.bits`, `.regexp` (`bcir.formats.xsd_regex`), `.cbor`,
`.cborseq`, `.within`, `.and`, `.lt`, `.le`, `.gt`, `.ge`, `.eq`, `.ne` and `.default`. A text is refused when
it is compiled for any other control, an undefined name, a second definition of a name, a group where a
type is needed, a wrong number of arguments, or a range from an integer to a float.

What is read where the RFC leaves room for more than one reading:

* a cut binds the entries that come after its own, not the other alternatives of a choice around it.
  Appendix A says in passing that it would disable those too; then a map that is told apart by the value
  of one member (`{type: "a", x: int // type: "b", y: int}`) could match by its first alternative alone;
* `.default` implies `.ne` (§3.8.6), so the default value itself does not match;
* a type or a group that leads back to itself with nothing taken in between adds nothing by that way:
  `a = a / int` is `int`;
* a range as the `.size` of an integer allows as many octets as its upper end says;
* a map with two equal keys is no valid map, and no map expression matches it;
* `#2.24` is any byte string that can be written with this additional information (§2.2.3), and
  `bcir.formats.cbor` does not say how one was written;
* an integer beyond 64 bits is tagged with 2 or 3 (RFC 8949 §3.4.3), and one that fits is not, for the
  reader gives both as integers.

A data item is a value as `bcir.formats.cbor` reads one (a map is a `CborMap`), and any other value is
refused. It may nest `MAX_DEPTH` levels. The work is in proportion to the item times the schema, and a
group that could be matched in very many more ways than that ends in a `CddlError`, as does every other
way out that is not a verdict (docs/security/laws.md L1).
"""

from __future__ import annotations

import binascii
import functools
import operator
import re
import struct
from dataclasses import dataclass, field

from bcir.refusals import Refusal

from . import cbor as B
from .xsd_regex import RegexError, regular

MAX_DEPTH = 64
#: The most characters that a name has, and digits that stand in a row.
MAX_NAME = 1024


class CddlError(Refusal, ValueError):
    """CDDL text refused, or a construct this implementation does not support."""


# --- the model ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TChoice:
    items: tuple


@dataclass(frozen=True)
class TValue:
    value: object


@dataclass(frozen=True)
class TRef:
    name: str
    args: tuple = ()


@dataclass(frozen=True)
class TRange:
    lo: object
    hi: object
    inclusive: bool


@dataclass(frozen=True)
class TControl:
    target: object
    op: str
    controller: object


@dataclass(frozen=True)
class TMap:
    group: object


@dataclass(frozen=True)
class TArray:
    group: object


@dataclass(frozen=True)
class TUnwrap:
    name: str
    args: tuple = ()


@dataclass(frozen=True)
class TEnum:
    group: object  # a group, or a GRef


@dataclass(frozen=True)
class TTag:
    number: object  # an integer, a type that it is of, or None: any
    item: object


@dataclass(frozen=True)
class TMajor:
    major: int | None  # None: `#`, any data item
    ai: object  # an integer or None; for major type 7 a type too, that its number is of


@dataclass(frozen=True)
class GChoice:
    seqs: tuple  # each a tuple of entries


@dataclass(frozen=True)
class GEntry:
    lo: int
    hi: int | None
    key: object  # None, ("type", t, cut), ("bare", name), ("value", v)
    type: object


@dataclass(frozen=True)
class GRef:
    lo: int
    hi: int | None
    name: str
    args: tuple = ()


@dataclass(frozen=True)
class GParen:
    lo: int
    hi: int | None
    group: object


@dataclass(frozen=True)
class Rule:
    name: str
    params: tuple
    op: str  # "=", "/=", "//="
    body: object  # a type, or ("group", GEntry/GRef/GParen)


# --- the reader ----------------------------------------------------------------------------------
#
# Each function below is one rule of RFC 9682 Appendix A, read from a position: it gives where the rule
# ends and what it says, or None. A choice is an ordered one, as the RFC's own "preempted by above" has
# it, and a repetition takes all there is, so a text is read once from its start to its end.

_LETTER = "A-Za-z@_$"
_UINT = "[1-9][0-9]*+|0x[0-9a-f]++|0b[01]++|0"
_PLAIN = "\\xa0-\\ud7ff\\ue000-\\U0010fffd"  # NONASCII: neither a control character nor a surrogate
_SPACE = re.compile(f"(?:[ \n]++|\r\n|;[ -~{_PLAIN}]*+\r?\n)*+")
_NAME = re.compile(f"[{_LETTER}](?:[-.]*+[{_LETTER}0-9])*+")
_NUMBER = re.compile(f"(-?)({_UINT})(\\.[0-9]++)?(e[+-]?[0-9]++)?", re.IGNORECASE | re.ASCII)
_HEXFLOAT = re.compile("-?0x[0-9a-f]++(?:\\.[0-9a-f]++)?p[+-]?[0-9]++", re.IGNORECASE | re.ASCII)
_WHOLE = re.compile(_UINT, re.IGNORECASE | re.ASCII)
_OCCURS = re.compile(f"({_UINT})?\\*({_UINT})?|\\+|\\?", re.IGNORECASE | re.ASCII)
_OPERATOR = re.compile(f"\\.\\.\\.?|\\.({_NAME.pattern})")
_BYTES = re.compile("(h|b64)?'", re.IGNORECASE | re.ASCII)
#: What stands for itself between two quotes, and the escapes (RFC 9682 §2.1).
_BETWEEN = {
    '"': re.compile(f"[ !#-\\[\\]-~{_PLAIN}]*+"),
    "'": re.compile(f"(?:[ -&(-\\[\\]-~{_PLAIN}]|\r?\n)*+"),
}
_ESCAPE = re.compile("\\\\(?:([\"'/\\\\bfnrt])|u(?:\\{([0-9A-Fa-f]++)\\}|([0-9A-Fa-f]{4})))")
_LOW = re.compile("\\\\u(D[C-F][0-9A-F]{2})", re.IGNORECASE | re.ASCII)
_STANDS_FOR = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


@dataclass(frozen=True)
class Invalid:
    """A literal that CDDL's syntax admits and its meaning does not (`h'zz'`, `0x1.5`, `1e999`): kept by the
    reader, refused by `compile_cddl`, so that what is read is what the ABNF has."""

    reason: str


def _integer(text: str) -> int:
    base = {"0x": 16, "0b": 2}.get(text[:2].lower(), 10)
    return int(text if base == 10 else text[2:], base)


class _Reader:
    def __init__(self, text: str):
        self.s = text
        #: `type1` by its position: a key begins as a type does, and round brackets hold either or a group.
        self.known: dict = {}
        #: The furthest that anything was looked for, which is where a text ceases to be CDDL.
        self.far = 0
        self.depth = 0

    def fail_at(self, i: int, message: str):
        line, column = self.s.count("\n", 0, i) + 1, i - self.s.rfind("\n", 0, i)
        raise CddlError(f"{line}:{column}: {message}")

    # -- lexical -----------------------------------------------------------------------------

    def space(self, i: int) -> int:
        """Where the blanks and comments from here end; a comment that no line end follows is none."""
        return _SPACE.match(self.s, i).end()

    def sign(self, i: int, sign: str) -> int | None:
        if self.s.startswith(sign, i):
            return i + len(sign)
        self.far = max(self.far, i)
        return None

    def token(self, pattern, i: int):
        """A name, a number or an occurrence, whole: another is told apart from it by a blank (RFC 8610 §3.1)."""
        m = pattern.match(self.s, i)
        if m is None:
            self.far = max(self.far, i)
        elif m.end() - i > MAX_NAME:
            self.fail_at(i, f"a name or a number of more than {MAX_NAME} characters")
        return m

    def name(self, i: int):
        m = self.token(_NAME, i)
        return m and (m.end(), m[0])

    def number(self, i: int):
        m = self.token(_HEXFLOAT, i)
        if m:
            try:
                return m.end(), float.fromhex(m[0])
            except OverflowError:
                return m.end(), Invalid(f"{m[0]:.80}: past binary64's range")
        m = self.token(_NUMBER, i)
        if m is None:
            return None
        if m[3] is None and m[4] is None:
            return m.end(), -_integer(m[2]) if m[1] else _integer(m[2])
        if m[2][1:2] in ("x", "X", "b", "B"):
            return m.end(), Invalid(
                f"{m[0]:.80}: a fraction or exponent after a hex or binary integer"
            )
        value = float(m[0])
        if value in (float("inf"), float("-inf")):
            value = Invalid(f"{m[0]:.80}: past binary64's range")
        return m.end(), value

    def quoted(self, i: int, quote: str):
        """The string behind a quote: where it ends, and its characters. In a byte string a line may end, which
        is LF however the text writes it."""
        out = []
        while True:
            m = _BETWEEN[quote].match(self.s, i)
            out.append(m[0].replace("\r\n", "\n"))
            i = m.end()
            if self.s.startswith(quote, i):
                return i + 1, "".join(out)
            if i == len(self.s):
                self.fail_at(i, "the text ends within a string")
            if self.s[i] != "\\":
                self.fail_at(
                    i, f"{self.s[i]!a} does not stand in a string as it is (RFC 9682 §2.1.2)"
                )
            i, character = self.escaped(i, quote)
            out.append(character)

    def escaped(self, i: int, quote: str):
        """Where an escape ends, and the character that it stands for (RFC 9682 §2.1.1)."""
        m = _ESCAPE.match(self.s, i)
        if m and m[1] and (m[1] != "'" or quote == "'"):
            return m.end(), _STANDS_FOR.get(m[1], m[1])
        if m and not m[1]:
            end, number = m.end(), int(m[2] or m[3], 16)
            low = _LOW.match(self.s, end) if m[3] and 0xD800 <= number < 0xDC00 else None
            if low:  # the two halves that \u writes of a character past U+FFFF
                end, number = (
                    low.end(),
                    0x10000 + (number - 0xD800 << 10) + int(low[1], 16) - 0xDC00,
                )
            if number <= 0x10FFFF and not 0xD800 <= number < 0xE000:
                return end, chr(number)
        self.fail_at(i, "an escape that stands for no character (RFC 9682 §2.1.1)")

    def value(self, i: int):
        got = self.number(i)
        if got or self.s.startswith('"', i):
            return got or self.quoted(i + 1, '"')
        m = _BYTES.match(self.s, i)
        if m is None:
            return None
        end, inside = self.quoted(m.end(), "'")
        if m[1]:
            return end, _based(m[1].lower(), self.s[m.end() : end - 1])
        return end, inside.encode("utf-8")

    # -- the syntactic rules -----------------------------------------------------------------

    def cddl(self) -> list:
        rules, i = [], self.space(0)
        while got := self.rule(i):
            rules.append(got[1])
            i = self.space(got[0])
        if i < len(self.s):
            self.fail_at(self.far, "the text is not CDDL from here (RFC 9682 Appendix A)")
        return rules

    def rule(self, i: int):
        """A name with what it is given: a type, or an entry of a group where that is the longer of the two (`a = b: int`
        begins with the type `b`)."""
        got = self.name(i)
        if not got:
            return None
        end, params = self.listed(got[0], self.name) or (got[0], ())
        end = self.space(end)
        for op in ("//=", "/=", "="):
            k = self.sign(end, op)
            if k is None:
                continue
            k = self.space(k)
            kind = self.type(k) if op != "//=" else None
            entry = self.entry(k) if op != "/=" else None
            if kind and not (entry and entry[0] > kind[0]):
                return kind[0], Rule(got[1], params, op, kind[1])
            return entry and (entry[0], Rule(got[1], params, op, ("group", entry[1])))
        return None

    def within(self, i: int, read):
        """What `read` gives behind a bracket."""
        self.depth += 1
        if self.depth > MAX_DEPTH:
            self.fail_at(i, f"the text nests past {MAX_DEPTH} levels")
        got = read(i)
        self.depth -= 1
        return got

    def listed(self, i: int, one):
        """`<`, one or more of these with commas between them, `>`; None where that is not there."""
        k, items = self.sign(i, "<"), []
        while k is not None:
            got = self.within(self.space(k), one)
            if not got:
                return None
            items.append(got[1])
            i = self.space(got[0])
            k = self.sign(i, ",")
        end = self.sign(i, ">") if items else None
        return None if end is None else (end, tuple(items))

    def enclosed(self, i: int, inner, close: str, made=None):
        got = self.within(self.space(i), inner)
        end = got and self.sign(self.space(got[0]), close)
        return end and (end, made(got[1]) if made else got[1])

    def named(self, i: int, cls):
        got = self.name(i)
        if not got:
            return None
        end, args = self.listed(got[0], self.type1) or (got[0], ())
        return end, cls(got[1], args)

    def type(self, i: int):
        got = self.type1(i)
        if not got:
            return None
        end, items = got[0], []
        while got:
            end = got[0]
            items.append(got[1])
            k = self.sign(self.space(end), "/")
            got = k and self.type1(self.space(k))
        return end, items[0] if len(items) == 1 else TChoice(tuple(items))

    def type1(self, i: int):
        if i not in self.known:
            self.known[i] = self.operated(i)
        return self.known[i]

    def operated(self, i: int):
        left = self.type2(i)
        m = left and _OPERATOR.match(self.s, self.space(left[0]))
        right = m and self.type2(self.space(m.end()))
        if not right:
            return left
        if m[1]:
            return right[0], TControl(left[1], m[1], right[1])
        return right[0], TRange(left[1], right[1], m[0] == "..")

    def type2(self, i: int):
        got = self.value(i)
        if got:
            return got[0], TValue(got[1])
        first, k = self.s[i : i + 1], i + 1
        if first == "(":
            return self.enclosed(k, self.type, ")")
        if first == "{":
            return self.enclosed(k, self.group, "}", TMap)
        if first == "[":
            return self.enclosed(k, self.group, "]", TArray)
        if first == "~":
            return self.named(self.space(k), TUnwrap)
        if first == "#":
            return self.major(k)
        if first != "&":
            return self.named(i, TRef)
        k = self.space(k)
        if self.s.startswith("(", k):
            return self.enclosed(k + 1, self.group, ")", TEnum)
        got = self.named(k, lambda name, args: GRef(1, 1, name, args))
        return got and (got[0], TEnum(got[1]))

    def major(self, i: int):
        """What stands behind `#`: a tag with what it holds, a major type, or nothing."""
        digit = self.s[i : i + 1]
        if not "0" <= digit <= "9":
            return i, TMajor(None, None)
        end, number = i + 1, None
        if self.s.startswith(".", end):
            got = self.token(_WHOLE, end + 1)
            if got:
                end, number = got.end(), _integer(got[0])
            elif digit in "67" and self.s.startswith("<", end + 1):
                got = self.within(end + 2, self.type)
                close = got and self.sign(got[0], ">")
                if not close:
                    return None
                end, number = close, got[1]
        if digit == "6":
            k = self.sign(end, "(")
            got = k and self.enclosed(k, self.type, ")")
            if got:
                return got[0], TTag(number, got[1])
            if not (number is None or type(number) is int):
                return (
                    None  # a type stands for the number of a tag, and for no additional information
                )
        return end, TMajor(int(digit), number)

    def group(self, i: int):
        seqs = []
        while True:
            entries = []
            while got := self.entry(i):
                entries.append(got[1])
                i = self.space(got[0])
                k = self.sign(i, ",")
                i = i if k is None else self.space(k)
            seqs.append(tuple(entries))
            k = self.sign(self.space(i), "//")
            if k is None:
                return i, GChoice(tuple(seqs))
            i = self.space(k)

    def entry(self, i: int):
        lo, hi = 1, 1
        m = self.token(_OCCURS, i)
        if m:
            i = self.space(m.end())
            lo, hi = {"+": (1, None), "?": (0, 1)}.get(m[0]) or (
                _integer(m[1] or "0"),
                None if m[2] is None else _integer(m[2]),
            )
        key = self.key(i)
        got = key and self.type(self.space(key[0]))
        if got:
            return got[0], GEntry(lo, hi, key[1], got[1])
        got = self.type(i)
        if got:
            return got[0], GEntry(lo, hi, None, got[1])
        k = self.sign(i, "(")
        return k and self.enclosed(k, self.group, ")", lambda g: GParen(lo, hi, g))

    def key(self, i: int):
        got = self.type1(i)
        if got:
            k = self.space(got[0])
            cut = self.sign(k, "^")
            end = self.sign(k if cut is None else self.space(cut), "=>")
            if end is not None:
                return end, ("type", got[1], cut is not None)
        for kind, read in (("bare", self.name), ("value", self.value)):
            got = read(i)
            end = got and self.sign(self.space(got[0]), ":")
            if end:
                return end, (kind, got[1])
        return None


def _based(prefix: str, body: str):
    """The octets that a prefixed string writes, blanks and comments aside (§3.1, RFC 4648 §4, §5, §8)."""
    digits = re.sub(r"[ \r\n]|;[^\n]*", "", body)
    if prefix == "h":
        if len(digits) % 2 or not re.fullmatch("[0-9A-Fa-f]*", digits):
            return Invalid("h'' holds pairs of hex digits (RFC 8610 §3.1)")
        return bytes.fromhex(digits)
    bare = digits.rstrip("=")
    padded = bare + "=" * (-len(bare) % 4)
    if (
        len(bare) % 4 == 1
        or digits not in (bare, padded)
        or not re.fullmatch("[\\w+/-]*", bare, re.A)
    ):
        return Invalid("b64'' holds base64 or base64url (RFC 8610 §3.1)")
    return binascii.a2b_base64(padded.replace("-", "+").replace("_", "/"))


def parse(text: str) -> list:
    """The rules a CDDL text writes; `CddlError` otherwise."""
    if not isinstance(text, str):
        raise CddlError("CDDL is text")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise CddlError("a CDDL text is UTF-8, which has no surrogates (RFC 8610 §3.1)") from None
    try:
        return _Reader(text).cddl()
    except RecursionError:
        raise CddlError("the CDDL nests too deeply for the stack that is left") from None


# --- the prelude (RFC 8610 Appendix D) -----------------------------------------------------------

PRELUDE = """
any = #
uint = #0
nint = #1
int = uint / nint
bstr = #2
bytes = bstr
tstr = #3
text = tstr
tdate = #6.0(tstr)
time = #6.1(number)
number = int / float
biguint = #6.2(bstr)
bignint = #6.3(bstr)
bigint = biguint / bignint
integer = int / bigint
unsigned = uint / biguint
decfrac = #6.4([e10: int, m: integer])
bigfloat = #6.5([e2: int, m: integer])
eb64url = #6.21(any)
eb64legacy = #6.22(any)
eb16 = #6.23(any)
encoded-cbor = #6.24(bstr)
uri = #6.32(tstr)
b64url = #6.33(tstr)
b64legacy = #6.34(tstr)
regexp = #6.35(tstr)
mime-message = #6.36(tstr)
cbor-any = #6.55799(any)
float16 = #7.25
float32 = #7.26
float64 = #7.27
float16-32 = float16 / float32
float32-64 = float32 / float64
float = float16-32 / float64
false = #7.20
true = #7.21
bool = false / true
nil = #7.22
null = nil
undefined = #7.23
"""

_CONTROLS = frozenset(
    {
        "size",
        "bits",
        "regexp",
        "cbor",
        "cborseq",
        "within",
        "and",
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "default",
    }
)


# --- the schema -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TParam:
    """A parameter of the generic rule around it, by its place among them (§3.10)."""

    at: int


@dataclass(frozen=True)
class TArg:
    """What a reference gives for a parameter; `open` where that names a parameter of the rule around it."""

    type: object
    open: bool


@dataclass(frozen=True)
class TLayer:
    """`~name` (§3.7): the group in a map or an array, the type under a tag."""

    of: object
    name: str


#: One time, as an entry without an occurrence says it.
_ONCE = (1, 1)


@dataclass
class Schema:
    """A CDDL text compiled: rules by name (type or group), `/=` and `//=` folded in, the
    prelude beneath the text's own rules, every control and reference checked."""

    types: dict = field(default_factory=dict)  # name -> (params, type)
    groups: dict = field(default_factory=dict)  # name -> (params, group)
    root: str | None = None
    size: int = 0  # the entries of all its groups

    def validate(self, item, rule: str | None = None) -> bool:
        name = rule or self.root
        if name is None:
            raise CddlError("no root rule")
        if name in self.types and self.types[name][0]:
            raise CddlError(f"{name} is generic: validate against a rule that gives its arguments")
        _hold_kinds(item)
        match = _Match(self)
        try:
            if name not in self.types or match.grouped(TRef(name), 0) is not None:
                raise CddlError(f"{name} names no type rule")
            return match.holds(TRef(name), item, 0, 0)
        except RecursionError:
            raise CddlError("matching nests too deeply") from None


def compile_cddl(text: str) -> Schema:
    own = parse(text)
    if not own:
        raise CddlError("a CDDL text defines at least one rule (RFC 9682 §3.1)")
    try:
        return _Linker(_gathered((*_prelude(), *own))).schema(own[0].name)
    except RecursionError:
        raise CddlError("the CDDL nests too deeply") from None


@functools.cache
def _prelude() -> tuple:
    return tuple(parse(PRELUDE))


def _gathered(rules) -> dict:
    """The rules that define or extend each name, in their order (Appendix B): the prelude's come before
    the text's, which may extend one of them and may not define it anew."""
    out: dict = {}
    for r in rules:
        had = out.setdefault(r.name, [])
        if len(set(r.params)) != len(r.params):
            raise CddlError(f"rule {r.name} has two parameters of one name")
        if had and len(r.params) != len(had[0].params):
            raise CddlError(f"rule {r.name} has another number of parameters where it is extended")
        if had and r.op == "=":
            if repr(r) == repr(had[0]):
                continue  # the same expression again says nothing new
            where = " (the prelude has it)" if had[0] in _prelude() else ""
            raise CddlError(
                f"rule {r.name} is defined twice{where} (RFC 8610 §2.2.2: extend it with /= or //=)"
            )
        had.append(r)
    return out


def _is_group(r: Rule) -> bool:
    return isinstance(r.body, tuple)


def _groups(rules: dict) -> set:
    """The names that stand for groups: by how their rules are written, or, where a rule only gives
    another name, by what that one stands for ("a = b", Appendix C)."""
    known: dict = {}
    for name in rules:
        path = []
        while name not in known:
            known[name] = False  # a circle of names stands for nothing
            path.append(name)
            own = rules.get(name)
            if own is None:
                known[name] = name.startswith("$$")
            elif any(map(_is_group, own)):
                known[name] = True
            elif (
                len(own) == 1
                and type(own[0].body) is TRef
                and own[0].body.name not in own[0].params
            ):
                name = own[0].body.name
                continue
            break
        for passed in path:
            known[passed] = known[name]
    return {name for name in rules if known[name]}


class _Linker:
    """Rules as they are read, made into those that the matcher takes: every name looked up, a
    generic rule's parameters told by their places (so that no name of the caller's can stand in for
    one of them, nor for a rule), and refused by name what says nothing."""

    def __init__(self, rules: dict):
        self.rules = rules
        self.groups = _groups(rules)
        self.made = Schema()
        self.params = 0  # how many parameters have been met: whether a part names one
        self.closed: list = []  # what can be asked for its values without a caller

    def schema(self, root: str) -> Schema:
        s = self.made
        s.root = root
        for name, rules in self.rules.items():
            if name in self.groups:
                if any(r.op == "/=" for r in rules):
                    raise CddlError(f"{name} is a group: extend it with //=")
                seqs = []
                for r in rules:
                    e = r.body[1] if _is_group(r) else GEntry(1, 1, None, r.body)
                    seqs.append((self.linked(e, r.params),))
                s.groups[name] = (rules[0].params, GChoice(tuple(seqs)))
            else:
                items = tuple(self.linked(r.body, r.params) for r in rules)
                s.types[name] = (rules[0].params, items[0] if len(items) == 1 else TChoice(items))
        match = _Match(s)
        for ask, node in self.closed:
            getattr(match, ask)(node, 0)
        return s

    def reference(self, node, params: tuple, group: bool):
        """A name and its arguments; `group` where it may stand for a group."""
        if node.name in params:
            if node.args:
                raise CddlError(f"{node.name} is a parameter, which takes no arguments")
            self.params += 1
            return TParam(params.index(node.name))
        rules = self.rules.get(node.name)
        if rules is None and not node.name.startswith("$"):
            raise CddlError(f"{node.name} is referenced and defined nowhere")
        if rules is not None and len(rules[0].params) != len(node.args):
            raise CddlError(
                f"{node.name} takes {len(rules[0].params)} arguments, and {len(node.args)} are given"
            )
        if not group and (node.name in self.groups if rules else node.name.startswith("$$")):
            raise CddlError(f"{node.name} is a group, and a type is needed here")
        args = []
        for a in node.args:
            before = self.params
            made = self.linked(a, params, group=True)
            args.append(TArg(made, self.params > before))
        return TRef(node.name, tuple(args))

    def linked(self, node, params: tuple, group: bool = False):
        before = self.params
        kind = type(node)
        if kind is TRef:
            return self.reference(node, params, group)
        if kind is TValue:
            if isinstance(node.value, Invalid):
                raise CddlError(node.value.reason)
            return node
        if kind is TMajor:
            if node.major is not None and node.major > 7:
                raise CddlError(f"#{node.major}: major types are 0 to 7 (RFC 8610 §2.2.3)")
            if not (node.ai is None or type(node.ai) is int):
                return TMajor(node.major, self.linked(node.ai, params))
            most, what = 31, "additional information is 0 to 31 (RFC 8610 §2.2.3)"
            if node.major == 7:
                most, what = 255, "a simple value is 0 to 255 (RFC 9682 §3.2)"
            if node.major != 6 and node.ai is not None and node.ai > most:
                raise CddlError(f"#{node.major}.{str(node.ai):.80}: {what}")
            return node
        if kind is TChoice:
            return TChoice(tuple(self.linked(x, params) for x in node.items))
        if kind is TRange:
            made = TRange(
                self.linked(node.lo, params), self.linked(node.hi, params), node.inclusive
            )
            return self.asked("ends", made, before)
        if kind is TControl:
            if node.op not in _CONTROLS:
                raise CddlError(
                    f"the control .{node.op} is not supported here (RFC 8610 §3.8; RFC 9165's are not)"
                )
            target, controller = (self.linked(x, params) for x in (node.target, node.controller))
            return self.asked("controller", TControl(target, node.op, controller), before)
        if kind is TMap or kind is TArray:
            return kind(self.linked(node.group, params))
        if kind is TUnwrap:
            if node.name not in params and node.name not in self.rules:
                raise CddlError(f"~{node.name} unwraps an undefined type")
            made = TLayer(self.reference(TRef(node.name, node.args), params, False), node.name)
            return self.asked("layer", made, before)
        if kind is TEnum:
            g = node.group
            if type(g) is GRef:
                if g.name not in params and g.name in self.rules and g.name not in self.groups:
                    raise CddlError(f"{g.name} is referenced as a group and defined as none")
                g = GChoice(((GEntry(1, 1, None, TRef(g.name, g.args)),),))
            return TEnum(self.linked(g, params))
        if kind is TTag:
            number = node.number
            if not (number is None or type(number) is int):
                number = self.linked(number, params)
            return TTag(number, self.linked(node.item, params))
        if kind is GChoice:
            return GChoice(tuple(tuple(self.linked(e, params) for e in seq) for seq in node.seqs))
        self.made.size += 1
        if kind is GParen:
            return GParen(node.lo, node.hi, self.linked(node.group, params))
        key = node.key
        if key is not None:  # (its type, whether it cuts): `:` does (§3.5.4)
            t, cut = (key[1], key[2]) if key[0] == "type" else (TValue(key[1]), True)
            key = (self.linked(t, params), cut)
        return GEntry(node.lo, node.hi, key, self.linked(node.type, params, group=key is None))

    def asked(self, ask: str, made, before: int):
        """`made`, to be asked for its values once all rules are there, where no parameter is in it."""
        if self.params == before:
            self.closed.append((ask, made))
        return made


# --- data items ----------------------------------------------------------------------------------


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _whole(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _equal(a, b) -> bool:
    """§3.8.6: two numbers by their values; within an array, a map or a tag by their kinds too."""
    return a == b if _number(a) and _number(b) else B.identity(a) == B.identity(b)


def _tagged(item):
    """The number and the content of a tagged item: a bignum is one too (RFC 8949 §3.4.3), though it
    is read as an integer."""
    if isinstance(item, B.Tag):
        return item.number, item.item
    if _whole(item) and not -(1 << 64) <= item < 1 << 64:
        n = item if item > 0 else -1 - item
        return (2 if item > 0 else 3), n.to_bytes((n.bit_length() + 7) // 8, "big")
    return None


#: The simple values that the prelude gives names to, by their additional information.
_NAMED = {20: False, 21: True, 22: None, 23: B.UNDEFINED}
#: One more than the greatest number that a head can carry behind its additional information (RFC 8949 §3).
_BEYOND = {24: 1 << 8, 25: 1 << 16, 26: 1 << 32, 27: 1 << 64}


def _carries(ai: int | None, n: int) -> bool:
    """Whether a head with this additional information can say `n`: `#2.24` is what can be written so,
    not what is (§2.2.3)."""
    return ai is None or (n == ai if ai < 24 else n < _BEYOND.get(ai, 0))


def _major(t: TMajor, item) -> bool:
    m, ai = t.major, t.ai
    if m is None:
        return True
    if m == 0:
        return _whole(item) and 0 <= item < 1 << 64 and _carries(ai, item)
    if m == 1:
        return _whole(item) and -(1 << 64) <= item < 0 and _carries(ai, -1 - item)
    if m in (2, 3, 4, 5):
        if not isinstance(item, (bytes, str, list, B.CborMap)[m - 2]):
            return False
        of = item.pairs if m == 5 else item.encode("utf-8", "surrogatepass") if m == 3 else item
        return ai == 31 or _carries(ai, len(of))  # 31: of no length said ahead
    if m == 6:
        tag = _tagged(item)
        return tag is not None and (ai is None or tag[0] == ai)
    heads = _heads(item)
    return bool(heads) if ai is None else ai in heads


def _heads(item) -> tuple:
    """The numbers that a head of major type 7 can have before an item: a simple value's own, and from 24
    to 31 additional information, which for a float is the width that holds it (RFC 9682 §3.2)."""
    if isinstance(item, float):
        return {2: (25, 26, 27), 4: (26, 27), 8: (27,)}[len(B.encode(item)) - 1]
    if isinstance(item, B.Simple):
        return (item.value, 24) if item.value >= 32 else (item.value,)
    return tuple(number for number, value in _NAMED.items() if item is value)


# --- the validator -------------------------------------------------------------------------------

#: What a validation may take beyond what its data item and its schema ask for: the steps, and the
#: sets of arguments that generic rules are given.
_ROOM = 1 << 20
_MAX_SCOPES = 1 << 16

#: The controls whose controller is a type; the others take a value (§3.8).
_OF_A_TYPE = frozenset({"size", "bits", "cbor", "cborseq", "within", "and"})
_ORDER = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}
_ASKED = {TControl: "control", TTag: "tag", TArray: "array", TMap: "map"}

#: The kinds of a literal; and those of an item without items in it.
_LITERAL = frozenset({int, float, str, bytes})
_FLAT = _LITERAL | {bool, type(None), type(B.UNDEFINED), B.Simple}

_NOTHING = GChoice(())  # a socket that nothing plugs (§3.9)
_FAILED = ("failed",)


def _hold_kinds(item) -> None:
    """Refuse a value that no data item is read as: a dict or a tuple would match nothing without a word."""
    todo, seen = [item], set()
    while todo:
        x = todo.pop()
        kind = type(x)
        if kind in _FLAT or id(x) in seen:
            continue
        seen.add(id(x))
        if kind is list:
            if not _FLAT.issuperset(map(type, x)):
                todo += x
        elif kind is B.CborMap:
            for pair in x.pairs:
                todo += pair
        elif kind is B.Tag:
            todo.append(x.item)
        else:
            raise CddlError(f"no data item of cbor.py's is a {kind.__name__}")


def _holds_items(item) -> bool:
    """Whether an item has items in it that have items of their own: what is asked of it is kept."""
    if type(item) is list:
        return not _FLAT.issuperset(map(type, item))
    if isinstance(item, B.CborMap):
        return any(type(k) not in _FLAT or type(v) not in _FLAT for k, v in item.pairs)
    if isinstance(item, B.Tag):
        return type(item.item) not in _FLAT
    return type(item) is bytes  # it may be read as CBOR


class _Match:
    """One data item held to a schema. A type's names and choices are followed one after another, and a
    group is matched with a list of what is still to do, so neither a long chain of rules nor a long
    group nests: only the data item does."""

    def __init__(self, s: Schema):
        self.s = s
        # a scope says what a rule's parameters stand for: for each a type and the scope of that
        self.scopes: list = [()]
        self.scope_of: dict = {}
        self.room = _ROOM
        self.flat: dict = {}  # what a type comes to
        self.subs: dict = {}  # the group that an entry stands for
        self.keys: dict = {}  # the one key that an entry has
        self.given: dict = {}  # the ends of a range, the value of a controller
        self.told: dict = {}  # what is known of an item with items in it
        self.known: dict = {}  # what the keys of maps are (`cbor.identity`)

    # -- names ------------------------------------------------------------------------------------

    def scope(self, ref: TRef, scope: int) -> int:
        """Where a rule's body is read: its parameters are what the reference gives (§3.10), each read
        where the reference stands."""
        if not ref.args:
            return 0
        given = []
        for a in ref.args:
            t, at = a.type, scope if a.open else 0
            while type(t) is TParam:
                t, at = self.scopes[at][t.at]
            given.append((t, at))
        key = tuple((id(t), at) for t, at in given)
        if key not in self.scope_of:
            if len(self.scopes) >= _MAX_SCOPES:
                raise CddlError(f"{ref.name} is given ever new arguments")
            self.scope_of[key] = len(self.scopes)
            self.scopes.append(tuple(given))
        return self.scope_of[key]

    def named(self, t, scope: int):
        """What a name stands for, all names followed, and the scope of that."""
        seen = set()
        while True:
            if type(t) is TParam:
                t, scope = self.scopes[scope][t.at]
            elif type(t) is TRef and t.name in self.s.types:
                scope = self.scope(t, scope)
                if (t.name, scope) in seen:
                    raise CddlError(f"{t.name} leads back to itself")
                seen.add((t.name, scope))
                t = self.s.types[t.name][1]
            else:
                return t, scope

    def layer(self, t: TLayer, scope: int):
        """The map, the array or the tag that `~name` takes the layer off (§3.7), and its scope."""
        of, at = self.named(t.of, scope)
        while type(of) is TLayer:
            # a name for what another `~` left, which is a type only where a tag was taken off
            of, at = self.layer(of, at)
            of, at = self.named(of.item, at) if type(of) is TTag else (None, 0)
        if type(of) not in (TMap, TArray, TTag):
            raise CddlError(f"~{t.name} unwraps neither a map, an array nor a tag")
        return of, at

    def grouped(self, t, scope: int):
        """The group that a type without a key stands for in a group, and its scope: the one that it
        names (Appendix B's "preempted by above": only the rules tell), or the one that `~` takes out of
        a map or an array. None for a type."""
        seen = set()
        while True:
            if type(t) is TParam:
                t, scope = self.scopes[scope][t.at]
            elif type(t) is TLayer:
                of, scope = self.layer(t, scope)
                return None if type(of) is TTag else (of.group, scope)
            elif type(t) is not TRef:
                return None
            elif t.name in self.s.groups:
                return self.s.groups[t.name][1], self.scope(t, scope)
            elif t.name not in self.s.types:
                return (_NOTHING, 0) if t.name.startswith("$$") else None
            else:
                scope = self.scope(t, scope)
                if (t.name, scope) in seen:
                    return None
                seen.add((t.name, scope))
                t = self.s.types[t.name][1]

    def group_of(self, e, scope: int):
        """The group that an entry stands for, or None for an element or a member."""
        if type(e) is GParen:
            return e.group, scope
        if e.key is not None:
            return None
        key = (id(e), scope)
        if key not in self.subs:
            self.subs[key] = self.grouped(e.type, scope)
        return self.subs[key]

    def entries(self, g: GChoice, scope: int) -> list:
        """The elements and members of a group, and of the groups in it, each with its scope."""
        out, todo, seen = [], [(g, scope)], {(id(g), scope)}
        while todo:
            g, scope = todo.pop()
            for e in (e for seq in g.seqs for e in seq):
                sub = self.group_of(e, scope)
                if sub is None:
                    out.append((e, scope))
                elif (id(sub[0]), sub[1]) not in seen:
                    seen.add((id(sub[0]), sub[1]))
                    todo.append(sub)
        return out

    def alternatives(self, t, scope: int):
        """What a type comes to, names, choices, `&` and `~` followed: the literals as a set, and the rest
        with their scopes. What leads back to itself adds nothing by that way."""
        literals, rest, todo, seen = set(), [], [(t, scope)], set()
        while todo:
            t, scope = todo.pop()
            kind = type(t)
            if kind is TParam:
                todo.append(self.scopes[scope][t.at])
            elif kind is TChoice:
                todo.extend((x, scope) for x in reversed(t.items))
            elif kind is TRef:
                if t.name not in self.s.types:
                    continue  # a socket that nothing plugs, or a group: no item is one
                scope = self.scope(t, scope)
                if (t.name, scope) not in seen:
                    seen.add((t.name, scope))
                    todo.append((self.s.types[t.name][1], scope))
            elif kind is TEnum:
                todo.extend((e.type, at) for e, at in self.entries(t.group, scope))
            elif kind is TLayer:
                of, scope = self.layer(t, scope)
                if type(of) is TTag:
                    todo.append((of.item, scope))
            elif kind is TValue:
                literals.add(B.identity(t.value))
            else:
                rest.append((t, scope))
        return literals, rest

    def value(self, t, scope: int):
        """The one value that a type has: the end of a range, the controller of `.lt` and the like."""
        t, scope = self.named(t, scope)
        kind = type(t)
        if kind is TValue:
            return t.value
        if kind is TMajor and t.major == 7 and type(t.ai) is int and t.ai in _NAMED:
            return _NAMED[t.ai]
        if kind is TTag and type(t.number) is int:
            inside = self.value(t.item, scope)
            if t.number in (2, 3) and isinstance(inside, bytes):  # read as an integer (`_tagged`)
                return B.bignum(t.number, inside)
            return B.Tag(t.number, inside)
        if (kind is TArray or kind is TMap) and len(t.group.seqs) == 1:
            seq = t.group.seqs[0]
            if all(type(e) is GEntry and (e.lo, e.hi) == _ONCE for e in seq):
                if kind is TArray:
                    return [self.value(e.type, scope) for e in seq]
                if all(e.key is not None for e in seq):
                    return B.CborMap(
                        tuple((self.value(e.key[0], scope), self.value(e.type, scope)) for e in seq)
                    )
        raise CddlError("a type with one value is needed here (RFC 8610 §2.2.2.1, §3.8.6)")

    def ends(self, t: TRange, scope: int):
        """The two ends of a range, both integers or both floats (§2.2.2.1)."""
        key = (id(t), scope)
        if key not in self.given:
            lo, hi = self.value(t.lo, scope), self.value(t.hi, scope)
            if not (_whole(lo) and _whole(hi) or type(lo) is float and type(hi) is float):
                raise CddlError("a range joins two integers or two floats (RFC 8610 §2.2.2.1)")
            self.given[key] = lo, hi
        return self.given[key]

    def controller(self, t: TControl, scope: int):
        """The one value of a controller that needs one, and is of the kind that its control takes."""
        key = (id(t), scope)
        if t.op in _OF_A_TYPE or key in self.given:
            return self.given.get(key)
        v = self.value(t.controller, scope)
        if t.op in _ORDER and not _number(v):
            raise CddlError(f".{t.op} compares numbers (RFC 8610 §3.8.6)")
        if t.op == "regexp":
            if not isinstance(v, str):
                raise CddlError(".regexp takes a text string (RFC 8610 §3.8.3)")
            try:
                v = regular(v)
            except RegexError as exc:
                raise CddlError(str(exc)) from None
        self.given[key] = v
        return v

    # -- types ------------------------------------------------------------------------------------

    def holds(self, t, item, scope: int, depth: int) -> bool:
        """Whether a data item is one of a type's: any of its alternatives will do."""
        key = (id(t), scope)
        flat = self.flat.get(key)
        if flat is None:
            flat = self.flat[key] = (t, *self.alternatives(t, scope))
        _, literals, rest = flat
        if literals and type(item) in _LITERAL and B.identity(item) in literals:
            return True
        return any(self.one(x, item, at, depth) for x, at in rest)

    def one(self, t, item, scope: int, depth: int) -> bool:
        kind = type(t)
        if kind is TMajor:
            if t.ai is None or type(t.ai) is int:
                return _major(t, item)
            return any(self.holds(t.ai, number, scope, depth) for number in _heads(item))
        if kind is TRange:
            lo, hi = self.ends(t, scope)
            if type(item) is not type(lo):
                return False  # 0 and 0.0 are two data items, and a range has one kind of them
            return lo <= item <= hi if t.inclusive else lo <= item < hi
        ask = getattr(self, _ASKED[kind])
        if not _holds_items(item):
            return ask(t, item, scope, depth)
        # each type is asked once of each such item, or the ways to ask would double with each level
        key = (id(t), scope, id(item))
        if key not in self.told:
            self.told[key] = (item, ask(t, item, scope, depth))
        return self.told[key][1]

    def deeper(self, depth: int) -> int:
        if depth >= MAX_DEPTH:
            raise CddlError(f"matching nests past {MAX_DEPTH}")
        return depth + 1

    def tag(self, t: TTag, item, scope: int, depth: int) -> bool:
        tag = _tagged(item)
        if tag is None:
            return False
        if type(t.number) is int:
            fits = tag[0] == t.number
        else:
            fits = t.number is None or self.holds(t.number, tag[0], scope, depth)
        return fits and self.holds(t.item, tag[1], scope, self.deeper(depth))

    def array(self, t: TArray, item, scope: int, depth: int) -> bool:
        return type(item) is list and self.group(
            t.group, scope, _Elements(self, item, self.deeper(depth))
        )

    def map(self, t: TMap, item, scope: int, depth: int) -> bool:
        if not isinstance(item, B.CborMap):
            return False
        members = _Members(self, item.pairs, self.deeper(depth), (t.group, scope))
        return members.valid and self.group(t.group, scope, members)

    def control(self, t: TControl, item, scope: int, depth: int) -> bool:
        """§3.8: an item of the target that its controller lets through."""
        op = t.op
        if not self.holds(t.target, item, scope, depth):
            return False
        if op in ("within", "and"):
            return self.holds(t.controller, item, scope, depth)
        if op == "size":
            if isinstance(item, (bytes, str)):
                octets = item if isinstance(item, bytes) else item.encode("utf-8", "surrogatepass")
                return self.holds(t.controller, len(octets), scope, depth)
            # "uint .size N" is 0...256**N
            return (
                _whole(item) and item >= 0 and self.reaches(t, (item.bit_length() + 7) // 8, scope)
            )
        if op == "bits":
            if _whole(item) and item >= 0:
                item = item.to_bytes((item.bit_length() + 7) // 8, "little")
            if not isinstance(item, bytes):
                return False
            on = (n for n in range(8 * len(item)) if item[n >> 3] >> (n & 7) & 1)
            return all(self.holds(t.controller, n, scope, depth) for n in on)
        if op in ("cbor", "cborseq"):
            if not isinstance(item, bytes):
                return False
            try:
                inside = B.decode(item) if op == "cbor" else B.decode_sequence(item)
            except B.CborError:
                return False
            return self.holds(t.controller, inside, scope, self.deeper(depth))
        v = self.controller(t, scope)
        if op == "regexp":
            return isinstance(item, str) and v.matches(item)
        if op in ("eq", "ne", "default"):  # `.default` implies `.ne`: a default value is not sent
            return _equal(item, v) == (op == "eq")
        return _number(item) and _ORDER[op](item, v)

    def reaches(self, t: TControl, octets: int, scope: int) -> bool:
        """Whether `.size` lets an integer have that many octets: it says how many there are at most, a
        range by its upper end."""
        literals, rest = self.alternatives(t.controller, scope)
        if any(kind is int and n >= octets for kind, n in literals):
            return True
        for x, at in rest:
            if type(x) is TRange:
                lo, hi = self.ends(x, at)
                if type(hi) is int and lo <= hi and octets <= (hi if x.inclusive else hi - 1):
                    return True
            elif type(x) is TMajor and x.major in (0, None) and x.ai is None:
                return True
            else:
                raise CddlError("an integer's .size is a number, a range or a choice of them here")
        return False

    # -- groups -----------------------------------------------------------------------------------

    def group(self, g: GChoice, scope: int, hold) -> bool:
        """Whether a group takes all that `hold` has: an array's elements in their order, or a map's
        members in some order. The rules are those of a parsing expression grammar (Appendix A): of
        alternatives the first that matches is taken and no other one is tried after it, an
        occurrence takes as much as there is, and what has been taken is not given back.

        `goal` is what is to do next and holds what is to do after it; `ways` has what can still be
        tried where it fails: the next alternative of a choice, going on without one more
        occurrence, or another member for an entry that several would do for (§3.5.3)."""
        self.room += 8 * len(hold.items) * (8 + self.s.size)
        ways: list = []
        goal = ("times", GParen(1, 1, g), (g, scope), 0, -1, None, None)
        while True:
            self.room -= 1
            if self.room < 0:
                raise CddlError("a group can be matched in too many ways")
            if goal is None:
                if hold.whole():
                    return True
                goal = _FAILED
            what = goal[0]
            if what == "entries":
                _, seq, k, scope, calls, then = goal
                if k == len(seq):
                    goal = then
                    continue
                e = seq[k]
                then = ("entries", seq, k + 1, scope, calls, then)
                sub = self.group_of(e, scope)
                if sub is not None:
                    goal = ("times", e, sub, 0, -1, calls, then)
                    continue
                taken = hold.take(e, scope)
                goal = (
                    then if taken else ("pick", e, scope, 0, 0, then) if taken is None else _FAILED
                )
            elif what == "times":
                _, e, sub, count, at, calls, then = goal
                if count and hold.taken == at:
                    goal = then  # the last time took nothing, and so would all that may follow
                elif e.hi is not None and count >= e.hi:
                    goal = then
                elif _begun(calls, sub, hold.taken):
                    goal = then if count >= e.lo else _FAILED
                else:
                    within = (id(sub[0]), sub[1], hold.taken, calls)
                    again = ("times", e, sub, count + 1, hold.taken, calls, then)
                    seqs = sub[0].seqs
                    if len(seqs) == 1 and count < e.lo:
                        goal = ("entries", seqs[0], 0, sub[1], within, again)
                    else:
                        ways.append(_Choice(seqs, sub[1], within, hold, again, then, count >= e.lo))
                        goal = _FAILED
            elif what == "locked":  # an alternative matched: the others are not tried any more
                _, choice, goal = goal
                choice.locked = True
                hold.bar(choice.cuts)
                if ways[-1] is choice:
                    ways.pop()
            elif what == "pick":
                goal = hold.pick(goal, ways)
            if goal is not _FAILED:
                continue
            cuts: list = []  # those of what is given up
            while ways:
                way = ways[-1]
                cuts += hold.undo(way.mark)
                goal, cuts = way.next(hold, cuts)
                if goal is None:
                    ways.pop()
                    continue
                if way.last:
                    ways.pop()
                goal = goal[0]
                break
            else:
                return False


def _begun(calls, sub, taken: int) -> bool:
    """Whether a group leads back to itself with nothing taken since it began: it would never end."""
    while calls is not None and calls[2] == taken:
        if calls[0] == id(sub[0]) and calls[1] == sub[1]:
            return True
        calls = calls[3]
    return False


class _Choice:
    """The alternatives of a group that are still to be tried, and after them, where the occurrence is
    satisfied without it, going on.

    `cuts` are those of the alternatives that failed. A cut binds the entries that follow its own
    (§3.5.4), and the other alternatives of a choice around it are not among them: a map that is told apart by
    the value of one member (`kind: 1, … // kind: 2, …`) could match by its first alternative alone, else.
    They hold again for what comes after the choice."""

    __slots__ = ("seqs", "k", "scope", "calls", "mark", "then", "skip", "cuts", "locked", "last")

    def __init__(self, seqs, scope, calls, hold, again, then, may_end):
        self.seqs, self.k, self.scope, self.calls = seqs, 0, scope, calls
        self.mark = hold.mark()
        self.then = ("locked", self, again)
        self.skip = (then,) if may_end else None
        self.cuts: list = []
        self.locked = self.last = False

    def next(self, hold, cuts: list):
        """The next goal, as a tuple of one, or None; and the cuts that whoever is around has to know."""
        if self.locked:
            return None, cuts
        self.cuts += cuts
        if self.k < len(self.seqs):
            seq = self.seqs[self.k]
            self.k += 1
            return (("entries", seq, 0, self.scope, self.calls, self.then),), []
        if self.skip is None:
            return None, self.cuts
        self.last = True
        hold.bar(self.cuts)
        return self.skip, []


class _Elements:
    """The elements of an array, taken in their order; an entry's key only names it (§3.4)."""

    def __init__(self, match: _Match, items: list, depth: int):
        self.match, self.items, self.depth = match, items, depth
        self.taken = 0

    def take(self, e: GEntry, scope: int) -> bool:
        at, end = self.taken, len(self.items)
        if e.hi is not None:
            end = min(end, at + e.hi)
        holds, items = self.match.holds, self.items
        while at < end and holds(e.type, items[at], scope, self.depth):
            at += 1
        if at - self.taken < e.lo:
            return False
        self.taken = at
        return True

    def whole(self) -> bool:
        return self.taken == len(self.items)

    def mark(self) -> int:
        return self.taken

    def undo(self, mark: int) -> list:
        self.match.room -= self.taken - mark
        self.taken = mark
        return []

    def bar(self, cuts: list) -> None:
        """An array has no cuts."""


class _Members:
    """The members of a map, which has no order: an entry takes any that match it (§3.5.3).

    A member is taken by an entry if its key is of the entry's key type and its value of the
    entry's type. An entry with a cut (`^ =>`, and `:` always) holds all members whose keys are of its key
    type: no later entry may take one of them, not even one that this entry took and that was given back
    because the group around it failed; and one with another value makes the entry fail (§3.5.4)."""

    def __init__(self, match: _Match, pairs: tuple, depth: int, whole):
        self.match, self.items, self.depth, self.all = match, pairs, depth, whole
        self.at = {B.identity(k, match.known): i for i, (k, _) in enumerate(pairs)}
        self.valid = len(self.at) == len(pairs)  # two members with one key: no valid map
        self.left = bytearray(b"\1" * len(pairs))
        self.taken = 0
        self.held: dict = {}  # a member that a cut holds, and the entry whose cut it is
        self.log: list = []  # what to put back, newest last
        self.kinds: list | None = None  # which members are alike to all entries (`alike`)
        self.near: dict = {}  # the members whose key an entry matches
        self.fits: dict = {}  # those whose value it matches too, by classes
        self.next: dict = {}  # in each class, where one may be found that is left

    # -- what an entry matches, whatever has been taken ----------------------------------------------

    def key(self, e: GEntry, scope: int):
        """The one key that an entry has, or None where its key type has more."""
        at = (id(e), scope)
        keys = self.match.keys
        if at not in keys:
            literals, rest = self.match.alternatives(e.key[0], scope)
            keys[at] = next(iter(literals)) if len(literals) == 1 and not rest else None
        return keys[at]

    def matching(self, e: GEntry, scope: int):
        """The members that an entry's key type has, and those of them that its type has too."""
        who = (id(e), scope)
        if who not in self.near:
            holds, depth = self.match.holds, self.depth
            one = self.key(e, scope)
            if one is not None:
                near = [self.at[one]] if one in self.at else []
            else:
                near = [
                    i for i, (k, _) in enumerate(self.items) if holds(e.key[0], k, scope, depth)
                ]
            self.near[who] = (
                near,
                [i for i in near if holds(e.type, self.items[i][1], scope, depth)],
            )
        return self.near[who]

    def alike(self) -> list:
        """For each member a number, the same for those that no entry of the map tells apart; those that
        fewer entries match have the smaller ones."""
        if self.kinds is None:
            marks: list = [[] for _ in self.items]
            for k, (e, scope) in enumerate(self.match.entries(*self.all)):
                if e.key is not None:
                    for much, found in enumerate(self.matching(e, scope), 1):
                        for i in found:
                            marks[i].append((much, k))
            told = [(sum(much for much, _ in m), *m) for m in marks]
            rank = {m: at for at, m in enumerate(sorted(set(told)))}
            self.kinds = [rank[m] for m in told]
        return self.kinds

    def classes(self, e: GEntry, scope: int) -> list:
        """The members that an entry can take, those together that no entry of the map tells apart. Where
        the entry cannot take all of them, those come first that the fewest other entries match."""
        who = (id(e), scope)
        if who not in self.fits:
            fits = self.matching(e, scope)[1]
            if e.hi is None or len(fits) <= e.hi:
                self.fits[who] = [fits]
            else:
                kinds, alike = self.alike(), {}
                for i in fits:
                    alike.setdefault(kinds[i], []).append(i)
                self.fits[who] = [alike[k] for k in sorted(alike)]
        return self.fits[who]

    # -- what is left -------------------------------------------------------------------------------

    def free(self, i: int, who) -> bool:
        return self.left[i] and self.held.get(i, who) == who

    def first(self, who, c: int, members: list):
        """The first member of a class that is left for an entry, or None."""
        at = k = self.next.get((who, c), 0)
        while k < len(members) and not self.free(members[k], who):
            k += 1
        if k != at:
            self.log.append((who, c, at))
            self.next[who, c] = k
        return members[k] if k < len(members) else None

    def use(self, i: int, e: GEntry, who) -> None:
        if e.key[1]:
            self.bar([(i, who)])  # should it be given back, no later entry may take it
        self.left[i] = 0
        self.taken += 1
        self.log.append(i)

    def take(self, e: GEntry, scope: int):
        """Take what an entry matches, as many as it may have. False where it does not match; None where it
        makes a difference which it takes."""
        if e.key is None:
            return e.lo == 0  # an entry without a key matches no member (Appendix C)
        who = (id(e), scope)
        classes = self.classes(e, scope)
        if len(classes) > 1:
            return None
        count = 0
        while e.hi is None or count < e.hi:
            i = self.first(who, 0, classes[0])
            if i is None:
                break
            self.use(i, e, who)
            count += 1
        return self.cut(e, scope) and count >= e.lo

    def cut(self, e: GEntry, scope: int) -> bool:
        """An entry with a cut holds the members with its keys, and fails where one has another value."""
        who = (id(e), scope)
        if not e.key[1] or (who, "cut") in self.next:
            return True
        near, fit = self.matching(e, scope)
        self.log.append((who, "cut", None))
        self.next[who, "cut"] = 0
        mine = [i for i in near if self.free(i, who)]
        self.bar([(i, who) for i in mine])
        return set(mine) <= set(fit)

    def bar(self, cuts: list) -> None:
        for i, who in cuts:
            if i not in self.held:
                self.held[i] = who
                self.log.append(-1 - i)

    def pick(self, goal, ways: list):
        """One more member for an entry that has several classes of them to take from: the classes in their
        order, each of which is a way of its own."""
        _, e, scope, count, least, then = goal
        who = (id(e), scope)
        classes = self.classes(e, scope)
        there = [c for c, x in enumerate(classes) if self.first(who, c, x) is not None]
        if not there or count == e.hi:
            return then if self.cut(e, scope) and count >= e.lo else _FAILED
        way = _Pick(self, [c for c in there if c >= least], e, scope, count, then)
        ways.append(way)
        return _FAILED

    def whole(self) -> bool:
        return self.taken == len(self.items)

    def mark(self) -> int:
        return len(self.log)

    def undo(self, mark: int) -> list:
        """Put everything back to how it was at `mark`; the cuts that were made since."""
        cuts = []
        self.match.room -= len(self.log) - mark
        while len(self.log) > mark:
            what = self.log.pop()
            if type(what) is tuple:
                who, c, at = what
                if at is None:
                    del self.next[who, c]
                else:
                    self.next[who, c] = at
            elif what < 0:
                cuts.append((-1 - what, self.held.pop(-1 - what)))
            else:
                self.left[what] = 1
                self.taken -= 1
        return cuts


class _Pick:
    """The classes that an entry's next member can still come from."""

    __slots__ = ("mark", "from_", "k", "entry", "scope", "count", "then", "cuts", "last")

    def __init__(self, hold, from_, entry, scope, count, then):
        self.mark = hold.mark()
        self.from_, self.k, self.entry, self.scope = from_, 0, entry, scope
        self.count, self.then, self.cuts, self.last = count, then, [], False

    def next(self, hold, cuts: list):
        self.cuts += cuts
        if self.k == len(self.from_):
            return None, self.cuts
        c = self.from_[self.k]
        self.k += 1
        who = (id(self.entry), self.scope)
        hold.use(hold.first(who, c, hold.classes(self.entry, self.scope)[c]), self.entry, who)
        return (("pick", self.entry, self.scope, self.count + 1, c, self.then),), []


__all__ = ["CddlError", "Invalid", "PRELUDE", "Schema", "compile_cddl", "parse"]
