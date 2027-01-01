"""Strict JSON text (RFC 8259) for the BCIR JSON documents: read by its own grammar, never by a
host parser (docs/security/laws.md: the JER scanner's rule).

`read(text)` returns `dict` (members in document order; a duplicate name refused -- RFC 8259 §4
leaves duplicates' meaning open, so this profile gives them none), `list`, `str`, `True`,
`False`, `None`, and `Number(text)` -- a number kept as its own spelling, converted only by the
document layer, which knows whether an integer, and of what size, is meant. Refused, by name and
offset: anything outside RFC 8259's grammar (a leading zero, a lone minus, `NaN`, a trailing
comma, a control character in a string, an escape it does not define, a lone surrogate escape),
octets that are not UTF-8, and a document past `MAX_DEPTH` or `MAX_BYTES`.

`write(value)` is the one spelling every digest here is taken over: no insignificant white space,
members in the order given, `"` and `\\` and control characters escaped (`\\u00XX`, lower case,
except the short forms `\\b \\f \\n \\r \\t`), every other character as itself in UTF-8.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bcir.refusals import MAX_DIGITS, Refusal

MAX_DEPTH = 64
MAX_BYTES = 1 << 22


class JsonError(Refusal, ValueError):
    """JSON text refused."""


@dataclass(frozen=True)
class Number:
    text: str


_WS = re.compile(r"[ \t\n\r]*")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_PLAIN = re.compile(r'[^"\\\x00-\x1f]*')
_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_SURROGATE = re.compile("[\ud800-\udfff]")


def read(data) -> object:
    if isinstance(data, (bytes, bytearray)):
        if len(data) > MAX_BYTES:
            raise JsonError(f"{len(data)} octets: past {MAX_BYTES}")
        try:
            data = bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JsonError(f"octet {exc.start}: not UTF-8 (RFC 8259 §8.1)") from None
    if len(data) > MAX_BYTES:
        raise JsonError(f"{len(data)} characters: past {MAX_BYTES}")
    lone = _SURROGATE.search(data)
    if lone:
        raise JsonError(f"offset {lone.start()}: a lone surrogate has no UTF-8 (RFC 8259 §8.1)")
    return _Reader(data).document()


class _Reader:
    def __init__(self, s: str):
        self.s = s
        self.i = 0

    def fail(self, msg: str):
        raise JsonError(f"offset {self.i}: {msg} (RFC 8259)")

    def ws(self):
        self.i = _WS.match(self.s, self.i).end()

    def document(self):
        self.ws()
        v = self.value()
        self.ws()
        if self.i != len(self.s):
            self.fail("text after the value")
        return v

    def value(self):
        """An explicit stack of open arrays and objects: depth costs no recursion."""
        stack: list = []  # (container, pending member name or None)
        while True:
            self.ws()
            c = self.s[self.i : self.i + 1]
            if c == "{" or c == "[":
                self.i += 1
                if len(stack) >= MAX_DEPTH:
                    self.fail(f"nesting past {MAX_DEPTH}")
                container = {} if c == "{" else []
                stack.append([container, None])
                self.ws()
                close = "}" if c == "{" else "]"
                if self.s.startswith(close, self.i):
                    self.i += 1
                    stack.pop()
                    v = container
                else:
                    if c == "{":
                        stack[-1][1] = self.member_name()
                    continue
            else:
                v = self.scalar()
            # place v into its container, closing every container that ends here
            while True:
                if not stack:
                    return v
                container, name = stack[-1]
                if isinstance(container, dict):
                    if name in container:
                        self.fail(f"the member name {name!r} twice in one object")
                    container[name] = v
                else:
                    container.append(v)
                self.ws()
                c = self.s[self.i : self.i + 1]
                if c == ",":
                    self.i += 1
                    if isinstance(container, dict):
                        stack[-1][1] = self.member_name()
                    break
                close = "}" if isinstance(container, dict) else "]"
                if c != close:
                    self.fail(f"expected ',' or {close!r}")
                self.i += 1
                stack.pop()
                v = container

    def member_name(self) -> str:
        self.ws()
        if not self.s.startswith('"', self.i):
            self.fail("expected a member name (a string)")
        name = self.string()
        self.ws()
        if not self.s.startswith(":", self.i):
            self.fail("expected ':' after a member name")
        self.i += 1
        return name

    def scalar(self):
        s, i = self.s, self.i
        c = s[i : i + 1]
        if c == '"':
            return self.string()
        if s.startswith("true", i):
            self.i += 4
            return True
        if s.startswith("false", i):
            self.i += 5
            return False
        if s.startswith("null", i):
            self.i += 4
            return None
        m = _NUMBER.match(s, i)
        if m and m.end() > i:
            self.i = m.end()
            if self.s[self.i : self.i + 1].isalnum() or self.s[self.i : self.i + 1] in (
                ".",
                "-",
                "+",
            ):
                self.fail("a malformed number")
            return Number(m.group())
        self.fail("expected a value")

    def string(self) -> str:
        self.i += 1
        out = []
        while True:
            m = _PLAIN.match(self.s, self.i)
            out.append(m.group())
            self.i = m.end()
            c = self.s[self.i : self.i + 1]
            if c == '"':
                self.i += 1
                return "".join(out)
            if c == "":
                self.fail("an unterminated string")
            if c != "\\":
                self.fail(f"U+{ord(c):04X} unescaped in a string")
            e = self.s[self.i + 1 : self.i + 2]
            if e in _ESC:
                out.append(_ESC[e])
                self.i += 2
                continue
            if e != "u":
                self.fail(f"\\{e} is no escape")
            cp = self.hex4(self.i + 2)
            self.i += 6
            if 0xD800 <= cp <= 0xDBFF:
                if not self.s.startswith("\\u", self.i):
                    self.fail("a high surrogate escape with no low one")
                lo = self.hex4(self.i + 2)
                if not 0xDC00 <= lo <= 0xDFFF:
                    self.fail("a high surrogate escape with no low one")
                self.i += 6
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
            elif 0xDC00 <= cp <= 0xDFFF:
                self.fail("a lone low surrogate escape")
            out.append(chr(cp))

    def hex4(self, at: int) -> int:
        h = self.s[at : at + 4]
        if not re.fullmatch(r"[0-9A-Fa-f]{4}", h):
            self.fail("\\u needs four hex digits")
        return int(h, 16)


def _str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif o < 0x20:
            out.append({8: "\\b", 12: "\\f", 10: "\\n", 13: "\\r", 9: "\\t"}.get(o, f"\\u{o:04x}"))
        elif 0xD800 <= o <= 0xDFFF:
            raise JsonError("a lone surrogate has no JSON text")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def write(value) -> str:
    out: list = []
    work = [value]
    while work:
        v = work.pop()
        if isinstance(v, _Raw):
            out.append(v.text)
        elif v is True:
            out.append("true")
        elif v is False:
            out.append("false")
        elif v is None:
            out.append("null")
        elif isinstance(v, Number):
            out.append(v.text)
        elif isinstance(v, str):
            out.append(_str(v))
        elif isinstance(v, int):
            try:
                out.append(str(v))
            except ValueError:
                raise JsonError(
                    f"a number of more than {MAX_DIGITS} digits is not written"
                ) from None
        elif isinstance(v, list):
            out.append("[")
            work.append(_Raw("]"))
            for k in range(len(v) - 1, -1, -1):
                work.append(v[k])
                if k:
                    work.append(_Raw(","))
        elif isinstance(v, dict):
            out.append("{")
            work.append(_Raw("}"))
            items = list(v.items())
            for k in range(len(items) - 1, -1, -1):
                name, x = items[k]
                if not isinstance(name, str):
                    raise JsonError(f"the name of a member is a string, not {type(name).__name__}")
                work.append(x)
                work.append(_Raw(_str(name) + ":"))
                if k:
                    work.append(_Raw(","))
        else:
            raise JsonError(f"no JSON text for {type(v).__name__}")
    return "".join(out)


@dataclass(frozen=True)
class _Raw:
    text: str
