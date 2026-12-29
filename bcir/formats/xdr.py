"""IF-14: XDR (RFC 4506), a bounded control-message profile: the XDR language read into a schema,
and a codec that writes and reads values of it.

**The language** (RFC 4506 §6): constants, typedefs, enums, structs, discriminated unions,
fixed and variable-length arrays and opaque data, strings, optional data, and the base types.
`parse(text)` returns a `Schema`, or a refusal naming the line and what was expected. Refused at
compile time: a token §6.2 does not define (a minus sign is a decimal constant's alone, and a
constant runs into no letter or digit); an undefined name, or one declared twice in the one name
space of constants, types and enumeration identifiers (§6.4 (3)) or in one struct's or union's
scope (§6.4 (4)); a size that is not an unsigned constant declared before it (§6.4 (2)); a union
switching on a type that is not integral, or a case value outside its discriminant's type or
given twice (§6.4 (5)); and a quadruple-precision float, because this profile carries no binary128
(RFC 4506 §4.8 is optional for an implementation, and an unsupported type is refused rather than
approximated). TRUE and FALSE are what `bool` has them be (§4.4), unless the text defines them
itself; a `void;` in a struct (§6.3 has it) takes no octets and has no name in the value.

**The value model.** int, unsigned int, hyper and unsigned hyper as `int` in range; `float` for
float and double (a float is a binary32 value exactly: one binary32 cannot hold is refused, not
rounded, and a NaN keeps its payload, decided on the bits); `bool`; an enum as its identifier (`str`); opaque data as `bytes`; a string as
`bytes` (RFC 4506 §4.11 strings are octets: the profile refuses a NUL in one, §8's warning);
arrays as `list`; a struct as `dict`; a union as `(discriminant, value)`, the discriminant an
`int`, `bool` or an enum identifier; optional data as `None` or the value; void as `None`.

**The codec** (RFC 4506 §3, §4): big-endian 4-octet units, fixed and variable-length items padded
with zero octets to a multiple of four. Reading refuses, by name: a truncated item, trailing
octets, padding that is not zero, a length past its declared maximum (or past the profile's bound
where the schema writes `<>`), a bool or an optional's flag that is neither 0 nor 1, an enum value
the enum does not declare, a union discriminant no case or default selects, a string holding NUL,
nesting past the profile's depth, and an array count its remaining octets cannot hold (each item's
smallest encoding is known from the schema; zero-width items are held to `max_items`). A type is
looked into once for its least size, and a read makes at most `max_items` values past those that its
octets can hold, however many times a schema names one type within another. Every exit
is a value or an `XdrError` (L1). libtirpc is laxer on six of these -- non-zero padding, a bool
or optional flag past 1, an undeclared enum value, NUL in a string, and an unbounded length past
this profile's bound -- and the tests hold that those are the only places the two disagree.
"""

from __future__ import annotations

import functools
import re
import struct
from dataclasses import dataclass, field

from bcir.refusals import Refusal, read_number, value_shown

MAX_DEPTH = 64
#: The bound a `<>` (unbounded) length takes in this profile: a control message is small.
MAX_UNBOUNDED = 1 << 16
#: The items one read may produce whose encoding is zero octets wide (opaque[0] and its kin).
MAX_ITEMS = 1 << 20
_U32 = (1 << 32) - 1


MAX_NUMBER = 1024  # the characters of a constant, a bound of BCIR's own


class XdrError(Refusal, ValueError):
    """An XDR text, a value or octets refused."""


# --- the schema ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Base:
    name: str  # int, unsigned int, hyper, unsigned hyper, float, double, bool, void


@dataclass(frozen=True)
class Enum:
    items: tuple  # (identifier, value)

    @functools.cached_property
    def numbers(self) -> dict:
        return dict(self.items)

    @functools.cached_property
    def names(self) -> dict:
        return {n: name for name, n in reversed(self.items)}  # of two for one value the first


@dataclass(frozen=True)
class Opaque:
    fixed: int | None  # a length for opaque[n]; None for opaque<max>
    max: int | None


@dataclass(frozen=True)
class String:
    max: int | None


@dataclass(frozen=True)
class Array:
    item: object
    fixed: int | None
    max: int | None


@dataclass(frozen=True)
class Optional:
    item: object


@dataclass(frozen=True)
class Struct:
    fields: tuple  # (name, type)


@dataclass(frozen=True)
class Union:
    disc_name: str
    disc: object
    cases: tuple  # (case value, (name or None, type))
    default: object  # (name or None, type) or None

    @functools.cached_property
    def _arms(self) -> dict:
        return dict(self.cases)

    def arm(self, number: int):
        """The arm that a discriminant of this value selects: (name or None, type), or None."""
        return self._arms.get(number, self.default)


@dataclass(frozen=True)
class Ref:
    name: str


@dataclass
class Schema:
    types: dict = field(default_factory=dict)
    consts: dict = field(default_factory=dict)

    ends: dict = field(default_factory=dict, repr=False, compare=False)  # what `resolve` has found
    least: dict = field(default_factory=dict, repr=False, compare=False)  # the octets at least

    def resolve(self, t):
        """The type at the end of a chain of typedefs, which is walked once."""
        way: dict = {}
        while isinstance(t, Ref):
            if t.name in self.ends:
                t = self.ends[t.name]
                break
            if t.name not in self.types:
                raise XdrError(f"{t.name} is not a defined type")
            if t.name in way:
                raise XdrError(f"a typedef cycle through {t.name}")
            way[t.name] = None
            t = self.types[t.name]
        self.ends.update(dict.fromkeys(way, t))
        return t


# --- the language (RFC 4506 §6) ------------------------------------------------------------------

_KEYWORDS = frozenset(
    "bool case const default double quadruple enum float hyper int opaque string struct switch "
    "typedef union unsigned void".split()
)
_BOOL = {"FALSE": 0, "TRUE": 1}  # the identifiers that `bool` has (RFC 4506 §4.4)
_TOKEN = re.compile(
    r"\s+|/\*.*?\*/|([A-Za-z][A-Za-z0-9_]*)|(0x[0-9A-Fa-f]+|0[0-7]*|-?[1-9][0-9]*)|([{}()\[\]<>;:,=*])",
    re.S | re.A,
)


def _tokens(text: str) -> list:
    out = []
    i = 0
    line = 1
    while i < len(text):
        m = _TOKEN.match(text, i)
        if not m:
            raise XdrError(f"line {line}: {text[i]!r} is no XDR token (RFC 4506 §6.2)")
        if m.group(1):
            out.append(("id", m.group(1), line))
        elif m.group(2):
            t = m.group(2)
            if m.end() < len(text) and (text[m.end()].isalnum() or text[m.end()] == "_"):
                raise XdrError(
                    f"line {line}: {t}{text[m.end()]!r}... is no XDR constant (RFC 4506 §6.2)"
                )
            base = 16 if t.startswith("0x") else 8 if t.startswith("0") else 10
            v = read_number(t, XdrError, f"line {line}: ", MAX_NUMBER, base)
            out.append(("num", v, line))
        elif m.group(3):
            out.append(("p", m.group(3), line))
        line += text.count("\n", i, m.end())
        i = m.end()
    return out


class _Parser:
    def __init__(self, text: str):
        self.t = _tokens(text)
        self.i = 0
        self.s = Schema()
        self.items: dict = {}  # enumeration identifiers: constants, in the one name space
        self.depth = 0

    def peek(self):
        return (
            self.t[self.i]
            if self.i < len(self.t)
            else ("eof", None, self.t[-1][2] if self.t else 1)
        )

    def fail(self, what: str):
        kind, v, line = self.peek()
        raise XdrError(f"line {line}: expected {what}, found {v if v is not None else 'the end'}")

    def take(self, kind: str, value=None):
        k, v, _ = self.peek()
        if k != kind or (value is not None and v != value):
            self.fail(repr(value) if value is not None else kind)
        self.i += 1
        return v

    def opt(self, value) -> bool:
        k, v, _ = self.peek()
        if k in ("p", "id") and v == value:
            self.i += 1
            return True
        return False

    def ident(self) -> str:
        v = self.take("id")
        if v in _KEYWORDS:
            self.i -= 1
            self.fail("an identifier, not a keyword")
        return v

    def value(self, size: bool = False) -> int:
        k, v, _ = self.peek()
        if k == "num":
            self.i += 1
            n = v
        elif k == "id" and v not in _KEYWORDS:
            if v in self.s.consts:
                n = self.s.consts[v]
            elif v in self.items and not size:
                n = self.items[v]
            elif v in _BOOL and v not in self.s.types and not size:
                n = _BOOL[v]
            else:
                kind = "an unsigned constant declared before it" if size else "a defined constant"
                self.fail(f"{kind} ({v} is none)")
            self.i += 1
        else:
            self.fail("a constant or a constant's name")
        if size and not 0 <= n <= _U32:
            self.i -= 1
            self.fail(f"an unsigned size (RFC 4506 §6.4 (2)), not {n}")
        return n

    def spec(self) -> Schema:
        while self.peek()[0] != "eof":
            if self.opt("const"):
                name = self.ident()
                self.take("p", "=")
                k, v, _ = self.peek()
                if k != "num":
                    self.fail("a constant (RFC 4506 §6.3 constant-def)")
                self.i += 1
                self.take("p", ";")
                self.define(name, v, const=True)
            elif self.opt("typedef"):
                name, t = self.declaration()
                if name is None:
                    self.fail("a named declaration")
                self.take("p", ";")
                self.define(name, t)
            elif self.opt("enum"):
                name = self.ident()
                self.define(name, self.enum_body())
                self.take("p", ";")
            elif self.opt("struct"):
                name = self.ident()
                self.define(name, Ref(name), placeholder=True)
                self.s.types[name] = self.struct_body()
                self.take("p", ";")
            elif self.opt("union"):
                name = self.ident()
                self.define(name, Ref(name), placeholder=True)
                self.s.types[name] = self.union_body()
                self.take("p", ";")
            else:
                self.fail("a definition (const, typedef, enum, struct or union)")
        return self.s

    def define(self, name, v, const=False, placeholder=False):
        if name in self.s.types or name in self.s.consts or name in self.items:
            if not (placeholder is False and isinstance(self.s.types.get(name), Ref)):
                raise XdrError(f"{name} is defined twice (RFC 4506 §6.4 (3): one name space)")
        (self.s.consts if const else self.s.types)[name] = v

    def enum_body(self) -> Enum:
        self.take("p", "{")
        items = []
        while True:
            name = self.ident()
            self.take("p", "=")
            n = self.value()
            if not -(1 << 31) <= n < 1 << 31:
                raise XdrError(f"{name} = {n} is outside a signed 32-bit enum (RFC 4506 §4.3)")
            if name in self.items or name in self.s.consts or name in self.s.types:
                raise XdrError(f"{name} is defined twice (RFC 4506 §6.4 (3): one name space)")
            items.append((name, n))
            self.items[name] = n
            if self.opt(","):
                continue
            self.take("p", "}")
            return Enum(tuple(items))

    def nest(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            self.fail(f"a type nested at most {MAX_DEPTH} deep")

    def struct_body(self) -> Struct:
        self.nest()
        self.take("p", "{")
        fields: dict = {}
        while True:
            name, t = self.declaration()
            self.take("p", ";")
            if name in fields:
                raise XdrError(f"member {name} is declared twice")
            if name is not None:  # a void has no name, no octets and no value (§4.16)
                fields[name] = t
            if self.opt("}"):
                self.depth -= 1
                return Struct(tuple(fields.items()))

    def union_body(self) -> Union:
        self.nest()
        self.take("id", "switch")
        self.take("p", "(")
        dname, dtype = self.declaration()
        self.take("p", ")")
        self.take("p", "{")
        cases: dict = {}
        default = None
        while True:
            if self.opt("default"):
                self.take("p", ":")
                default = self.declaration()
                self.take("p", ";")
                self.take("p", "}")
                break
            if self.opt("}"):
                break
            values = []
            while self.opt("case"):
                values.append(self.value())
                self.take("p", ":")
            if not values:
                self.fail("case or default")
            arm = self.declaration()
            self.take("p", ";")
            for v in values:
                if v in cases:
                    raise XdrError(f"case {v} appears twice in one union")
                cases[v] = arm
        if not cases:
            raise XdrError("a union has at least one case (RFC 4506 §6.3)")
        arms = {id(a): a for a in cases.values()}
        names = (
            [dname]
            + [a[0] for a in arms.values() if a[0] is not None]
            + ([default[0]] if default and default[0] else [])
        )
        seen: set = set()
        dup = next((n for n in names if n in seen or seen.add(n)), None)
        if dup is not None:
            raise XdrError(f"{dup} is declared twice in one union (RFC 4506 §6.4 (4))")
        self.depth -= 1
        return Union(dname, dtype, tuple(cases.items()), default)

    def type_spec(self):
        k, v, _ = self.peek()
        if self.opt("unsigned"):
            if self.opt("int"):
                return Base("unsigned int")
            if self.opt("hyper"):
                return Base("unsigned hyper")
            self.fail("int or hyper after unsigned")
        for name in ("int", "hyper", "float", "double", "bool"):
            if self.opt(name):
                return Base(name)
        if self.opt("quadruple"):
            raise XdrError(
                "quadruple is refused: this profile carries no binary128 (RFC 4506 §4.8)"
            )
        if self.opt("enum"):
            return self.enum_body()
        if self.opt("struct"):
            return self.struct_body()
        if self.opt("union"):
            return self.union_body()
        return Ref(self.ident())

    def declaration(self):
        if self.opt("void"):
            return None, Base("void")
        if self.opt("opaque"):
            name = self.ident()
            if self.opt("["):
                n = self.value(size=True)
                self.take("p", "]")
                return name, Opaque(n, None)
            self.take("p", "<")
            m = None if self.opt(">") else self.value(size=True)
            if m is not None:
                self.take("p", ">")
            return name, Opaque(None, m)
        if self.opt("string"):
            name = self.ident()
            self.take("p", "<")
            m = None if self.opt(">") else self.value(size=True)
            if m is not None:
                self.take("p", ">")
            return name, String(m)
        t = self.type_spec()
        if self.opt("*"):
            return self.ident(), Optional(t)
        name = self.ident()
        if self.opt("["):
            n = self.value(size=True)
            self.take("p", "]")
            return name, Array(t, n, None)
        if self.opt("<"):
            m = None if self.opt(">") else self.value(size=True)
            if m is not None:
                self.take("p", ">")
            return name, Array(t, None, m)
        return name, t


def parse(text: str) -> Schema:
    s = _Parser(text).spec()
    for name, t in s.types.items():
        _check(s, t, set())
    _hold_finite(s)
    return s


def _embedded(t):
    """The names of the types that each value of `t` has a value of within it."""
    stack = [t]
    while stack:
        t = stack.pop()
        if isinstance(t, Ref):
            yield t.name
        elif isinstance(t, Array) and t.fixed is not None:
            stack.append(t.item)
        elif isinstance(t, Struct):
            stack.extend(ft for _, ft in t.fields)
        elif isinstance(t, Union):
            stack.extend(a[1] for _, a in t.cases)
            if t.default is not None:
                stack.append(t.default[1])


def _hold_finite(s: Schema) -> None:
    """Refuse a type that contains itself other than through optional data or a variable-length
    array: it has no finite value, and the C rpcgen writes for it would not compile. Each type is
    looked into once, however many lead to it, and by an explicit stack: a chain of typedefs is as
    long as its text. The octets that each takes at least are found on the way, an inner type first."""
    for name in s.types:
        if name in s.least:
            continue
        way, stack = {name: None}, [_embedded(s.types[name])]
        while stack:
            inner = next(stack[-1], None)
            if inner is None:
                stack.pop()
                done = way.popitem()[0]
                s.least[done] = min(1 << 64, _least(s, s.types[done]))  # past any message
            elif inner in way:
                raise XdrError(
                    f"{inner} contains itself other than through optional data or a variable-length array"
                )
            elif inner not in s.least:
                way[inner] = None
                stack.append(_embedded(s.types[inner]))


def _check(s: Schema, t, seen: set) -> None:
    if isinstance(t, Ref):
        if t.name not in s.types:
            raise XdrError(f"{t.name} is not a defined type")
        return
    if isinstance(t, (Array, Optional)):
        _check(s, t.item, seen)
    elif isinstance(t, Struct):
        for _, ft in t.fields:
            _check(s, ft, seen)
    elif isinstance(t, Union):
        disc = s.resolve(t.disc)
        if not (
            isinstance(disc, Enum)
            or (isinstance(disc, Base) and disc.name in ("int", "unsigned int", "bool"))
        ):
            raise XdrError(
                f"a union switches on int, unsigned int, bool or an enum (RFC 4506 §4.15), not {disc}"
            )
        allowed = (
            {n for _, n in disc.items}
            if isinstance(disc, Enum)
            else {0, 1}
            if disc.name == "bool"
            else None
        )
        lo, hi, _ = _RANGES.get(getattr(disc, "name", ""), (None, None, None))
        for v, (_, arm) in t.cases:
            if allowed is not None and v not in allowed or lo is not None and not lo <= v <= hi:
                raise XdrError(
                    f"case {v} is no value of the union's discriminant type (RFC 4506 §6.4 (5))"
                )
            _check(s, arm, seen)
        if t.default is not None:
            _check(s, t.default[1], seen)


# --- the codec -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    max_unbounded: int = MAX_UNBOUNDED
    max_depth: int = MAX_DEPTH
    max_items: int = MAX_ITEMS
    nul_in_strings: bool = False


DEFAULT = Profile()

_RANGES = {
    "int": (-(1 << 31), (1 << 31) - 1, ">i"),
    "unsigned int": (0, (1 << 32) - 1, ">I"),
    "hyper": (-(1 << 63), (1 << 63) - 1, ">q"),
    "unsigned hyper": (0, (1 << 64) - 1, ">Q"),
}


def _pad(n: int) -> int:
    return (-n) % 4


def _bound(t, p: Profile) -> int:
    return p.max_unbounded if t.max is None else t.max


def _float_bits(x: float) -> bytes:
    """`x` as binary32, exactly, or XdrError: a NaN keeps its payload's top 23 bits, decided on
    the bits; a finite value binary32 does not hold is refused, never rounded."""
    (bits,) = struct.unpack(">Q", struct.pack(">d", x))
    if (bits >> 52) & 0x7FF == 0x7FF and bits & ((1 << 52) - 1):
        if bits & ((1 << 29) - 1):
            raise XdrError(f"a NaN whose payload binary32 cannot hold ({bits:016x})")
        return struct.pack(">I", (bits >> 63) << 31 | 0xFF << 23 | (bits >> 29) & 0x7FFFFF)
    try:
        raw = struct.pack(">f", x)
    except OverflowError:
        raise XdrError(f"{x!r} is past binary32's range") from None
    if struct.unpack(">f", raw)[0] != x and x == x:
        raise XdrError(f"{x!r} is no binary32 value (a float holds one exactly; it is not rounded)")
    return raw


def _float_value(raw: bytes) -> float:
    (bits,) = struct.unpack(">I", raw)
    if (bits >> 23) & 0xFF == 0xFF and bits & 0x7FFFFF:
        return struct.unpack(
            ">d", struct.pack(">Q", (bits >> 31) << 63 | 0x7FF << 52 | (bits & 0x7FFFFF) << 29)
        )[0]
    return struct.unpack(">f", raw)[0]


def _least(s: Schema, t) -> int:
    """The fewest octets any value of `t` encodes in: what bounds an array count before it is read.
    `parse` has found it for each name."""
    if isinstance(t, Ref):
        s.resolve(t)  # refuses a name that is not defined
        return s.least[t.name]
    if isinstance(t, Base):
        return {"void": 0, "hyper": 8, "unsigned hyper": 8, "double": 8}.get(t.name, 4)
    if isinstance(t, Opaque) and t.fixed is not None:
        return t.fixed + _pad(t.fixed)
    if isinstance(t, Array) and t.fixed is not None:
        return t.fixed * _least(s, t.item)
    if isinstance(t, Struct):
        return sum(_least(s, ft) for _, ft in t.fields)
    if isinstance(t, Union):
        arms = [a for _, a in t.cases] + ([t.default] if t.default else [])
        return 4 + min(_least(s, a[1]) for a in arms)
    return 4  # an enumerated value, a count or a flag


def encode(schema: Schema, t, value, profile: Profile = DEFAULT) -> bytes:
    out = bytearray()
    _enc(schema, schema.resolve(t) if isinstance(t, Ref) else t, value, out, profile, 0)
    return bytes(out)


def _enc(s: Schema, t, v, out: bytearray, p: Profile, depth: int) -> None:
    if depth > p.max_depth:
        raise XdrError(f"nesting past {p.max_depth}")
    t = s.resolve(t)
    if isinstance(t, Base):
        if t.name == "void":
            if v is not None:
                raise XdrError("void carries no value (None)")
            return
        if t.name == "bool":
            if not isinstance(v, bool):
                raise XdrError("a bool is True or False")
            out += struct.pack(">i", int(v))
            return
        if t.name in ("float", "double"):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise XdrError(f"{value_shown(v)} is no {t.name}")
            try:
                out += _float_bits(float(v)) if t.name == "float" else struct.pack(">d", float(v))
            except OverflowError:
                raise XdrError(f"{value_shown(v)} is past binary64's range") from None
            return
        lo, hi, fmt = _RANGES[t.name]
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            raise XdrError(f"{value_shown(v)} is outside {t.name}")
        out += struct.pack(fmt, v)
        return
    if isinstance(t, Enum):
        if not isinstance(v, str) or v not in t.numbers:
            raise XdrError(f"{value_shown(v)} is not an identifier of the enum")
        out += struct.pack(">i", t.numbers[v])
        return
    if isinstance(t, Opaque):
        b = bytes(v) if isinstance(v, (bytes, bytearray)) else None
        if b is None:
            raise XdrError("opaque data is bytes")
        if t.fixed is not None:
            if len(b) != t.fixed:
                raise XdrError(f"opaque[{t.fixed}] holds exactly {t.fixed} octets, not {len(b)}")
        else:
            if len(b) > _bound(t, p):
                raise XdrError(f"opaque data of {len(b)} octets passes its maximum {_bound(t, p)}")
            out += struct.pack(">I", len(b))
        out += b + bytes(_pad(len(b)))
        return
    if isinstance(t, String):
        if not isinstance(v, (bytes, bytearray)):
            raise XdrError("a string is bytes")
        b = bytes(v)
        if len(b) > _bound(t, p):
            raise XdrError(f"a string of {len(b)} octets passes its maximum {_bound(t, p)}")
        if b"\x00" in b and not p.nul_in_strings:
            raise XdrError("a string holding NUL (RFC 4506 §8; refused by this profile)")
        out += struct.pack(">I", len(b)) + b + bytes(_pad(len(b)))
        return
    if isinstance(t, Array):
        if not isinstance(v, (list, tuple)):
            raise XdrError("an array is a list")
        if t.fixed is not None:
            if len(v) != t.fixed:
                raise XdrError(f"a fixed array of {t.fixed} holds {len(v)}")
        else:
            if len(v) > _bound(t, p):
                raise XdrError(f"an array of {len(v)} passes its maximum {_bound(t, p)}")
            out += struct.pack(">I", len(v))
        for x in v:
            _enc(s, t.item, x, out, p, depth + 1)
        return
    if isinstance(t, Optional):
        if v is None:
            out += struct.pack(">I", 0)
        else:
            out += struct.pack(">I", 1)
            _enc(s, t.item, v, out, p, depth + 1)
        return
    if isinstance(t, Struct):
        if not isinstance(v, dict) or set(v) != {n for n, _ in t.fields}:
            raise XdrError(f"a struct value names exactly its members {[n for n, _ in t.fields]}")
        for name, ft in t.fields:
            _enc(s, ft, v[name], out, p, depth + 1)
        return
    if isinstance(t, Union):
        if not (isinstance(v, tuple) and len(v) == 2):
            raise XdrError("a union value is (discriminant, value)")
        d, x = v
        disc = s.resolve(t.disc)
        _enc(s, disc, d, out, p, depth + 1)
        n = _disc_number(disc, d)
        arm = t.arm(n)
        if arm is None:
            raise XdrError(
                f"discriminant {value_shown(d)} selects no arm and the union has no default"
            )
        _enc(s, arm[1], x, out, p, depth + 1)
        return
    raise XdrError(f"no XDR form for {type(t).__name__}")


def _disc_number(disc, d) -> int:
    if isinstance(disc, Enum):
        return disc.numbers[d]
    if isinstance(d, bool):
        return int(d)
    return d


class _Reader:
    def __init__(self, s: Schema, data: bytes, p: Profile):
        self.s = s
        self.d = data
        self.i = 0
        self.p = p
        self.zero = 0
        self.values = 0  # each that takes octets has four of them for itself at its depth
        self.most = p.max_items + (p.max_depth + 1) * (len(data) // 4)

    def fail(self, message: str):
        raise XdrError(f"offset {self.i}: {message}")

    def take(self, n: int) -> bytes:
        if n > len(self.d) - self.i:
            self.fail(f"truncated: {n} more octets needed, {len(self.d) - self.i} left")
        b = self.d[self.i : self.i + n]
        self.i += n
        return b

    def pad(self, n: int) -> None:
        at = self.i
        if any(self.take(_pad(n))):
            self.i = at
            self.fail("padding octets that are not zero (RFC 4506 §3: residual zero bytes)")

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def read(self, t, depth: int):
        if depth > self.p.max_depth:
            self.fail(f"nesting past {self.p.max_depth}")
        self.values += 1
        if self.values > self.most:
            self.fail(f"more than {self.p.max_items} zero-width items in one read")
        t = self.s.resolve(t)
        if isinstance(t, Base):
            if t.name == "void":
                return None
            if t.name == "bool":
                at = self.i
                n = struct.unpack(">i", self.take(4))[0]
                if n not in (0, 1):
                    self.i = at
                    self.fail(f"a bool of {n} (RFC 4506 §4.4: 0 or 1)")
                return bool(n)
            if t.name == "float":
                return _float_value(self.take(4))
            if t.name == "double":
                return struct.unpack(">d", self.take(8))[0]
            lo, hi, fmt = _RANGES[t.name]
            return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
        if isinstance(t, Enum):
            at = self.i
            n = struct.unpack(">i", self.take(4))[0]
            if n in t.names:
                return t.names[n]
            self.i = at
            self.fail(f"{n} is no value of the enum (RFC 4506 §4.3)")
        if isinstance(t, Opaque):
            if t.fixed is not None:
                b = self.take(t.fixed)
                self.pad(t.fixed)
                return b
            at = self.i
            n = self.u32()
            if n > _bound(t, self.p):
                self.i = at
                self.fail(f"a length of {n} passes the maximum {_bound(t, self.p)}")
            b = self.take(n)
            self.pad(n)
            return b
        if isinstance(t, String):
            at = self.i
            n = self.u32()
            if n > _bound(t, self.p):
                self.i = at
                self.fail(f"a string length of {n} passes the maximum {_bound(t, self.p)}")
            b = self.take(n)
            if b"\x00" in b and not self.p.nul_in_strings:
                self.i = at
                self.fail("a string holding NUL (RFC 4506 §8; refused by this profile)")
            self.pad(n)
            return b
        if isinstance(t, Array):
            if t.fixed is not None:
                n = t.fixed
            else:
                at = self.i
                n = self.u32()
                if n > _bound(t, self.p):
                    self.i = at
                    self.fail(f"an array count of {n} passes the maximum {_bound(t, self.p)}")
            least = _least(self.s, t.item)
            if n * least > len(self.d) - self.i:
                self.fail(
                    f"an array of {n} items of at least {least} octets cannot fit the {len(self.d) - self.i} octets left"
                )
            if least == 0:
                self.zero += n
                if self.zero > self.p.max_items:
                    self.fail(f"more than {self.p.max_items} zero-width items in one read")
            return [self.read(t.item, depth + 1) for _ in range(n)]
        if isinstance(t, Optional):
            at = self.i
            flag = self.u32()
            if flag not in (0, 1):
                self.i = at
                self.fail(f"an optional's flag of {flag} (RFC 4506 §4.19: a bool)")
            return None if flag == 0 else self.read(t.item, depth + 1)
        if isinstance(t, Struct):
            return {name: self.read(ft, depth + 1) for name, ft in t.fields}
        if isinstance(t, Union):
            disc = self.s.resolve(t.disc)
            at = self.i
            d = self.read(disc, depth + 1)
            n = _disc_number(disc, d)
            arm = t.arm(n)
            if arm is None:
                self.i = at
                self.fail(
                    f"discriminant {d!r} selects no arm, and the union has no default (RFC 4506 §4.15)"
                )
            return (d, self.read(arm[1], depth + 1))
        self.fail(f"no XDR form for {type(t).__name__}")


def decode(schema: Schema, t, data: bytes, profile: Profile = DEFAULT):
    if not isinstance(data, (bytes, bytearray)):
        raise XdrError("XDR is read from octets")
    r = _Reader(schema, bytes(data), profile)
    try:
        v = r.read(t, 0)
    except RecursionError:  # pragma: no cover - max_depth stops it first
        raise XdrError("nesting too deep") from None
    if r.i != len(r.d):
        r.fail(f"{len(r.d) - r.i} octets follow the value")
    return v


__all__ = ["DEFAULT", "Profile", "Ref", "Schema", "XdrError", "decode", "encode", "parse"]
