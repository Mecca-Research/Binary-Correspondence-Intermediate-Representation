"""IF-16: Protocol Buffers -- the `.proto` language (proto2, proto3 and editions 2023 and 2024)
read into a schema, and the binary wire format encoded and decoded over it.

**The language** (protobuf.dev's language specifications for proto2, proto3 and editions). `Pool`
reads `.proto` texts, follows their imports through a loader, and resolves every type name by the
specification's scoping rule (the innermost scope that defines the name's first component, then
the rest within it; a leading dot is fully qualified). Refused, by name and line: a token the
language does not define; a field number outside 1..536870911 or in 19000..19999 (reserved for
the implementation); a number or name used twice in one message, or a number inside its own
reserved ranges; an enum whose first value is not zero where the enum is open; an unknown type;
a `map` whose key is a float, bytes, message or enum; an extension outside its extendee's
declared ranges; and an edition outside the declared subset (2023 and 2024: `Pool.EDITIONS`).

**Features.** Every field carries the resolved edition features its wire behaviour needs:
`field_presence` (explicit, implicit, legacy required), `enum_type` (open, closed),
`repeated_field_encoding` (packed, expanded), `utf8_validation` (verify, none) and
`message_encoding` (length-prefixed, delimited). proto2 and proto3 are read as the editions their
specifications define them to be -- proto2's `optional`, `required`, `[packed = true]` and
`group`; proto3's implicit presence, `optional` and `[packed = false]` -- so one codec serves all.

**The value model.** A `Message` holds its set fields by number: a scalar as `int`, `float`,
`bool`, `str` or `bytes`; an enum as its number; a repeated field as a `list`; a map as a `dict`;
a message as a `Message`; an extension under its own number. A string whose field does not
verify UTF-8 is held as a `str` with its invalid octets surrogate-escaped, so it round-trips.
Unknown fields are kept, octet for octet, in the order they came.

**The wire format** (protobuf.dev "Encoding"). Reading follows the reference implementation's
rules: a varint of at most ten octets; 32-bit fields read from a varint's low 32 bits; a known
field met with the wrong wire type kept as an unknown field, except that a repeated scalar reads
packed or expanded alike; a closed enum's unknown value kept as an unknown field (a map entry
holding one, the whole entry); the last of a singular scalar winning, a repeated singular
message merged, a `oneof` holding its last member; a map entry's absent key or value read as
its default and its later duplicate winning; MessageSet's item groups for a message that declares
`message_set_wire_format`. Refused: field number 0 or past 2**29-1, wire types 6 and 7, an end
group that closes nothing or the wrong group, a length past the octets left, truncation, a
string that is not UTF-8 where the field verifies it, a missing required field (`check=True`),
a tag longer than five octets (a tag is a varint32), and nesting past 100 (the reference
implementation's limit). Every exit is a value or a
`ProtoError` (docs/security/laws.md L1).

Writing is the reference implementation's: known fields in field-number order (extensions
among them), then unknown fields as read; implicit-presence fields only when not their default;
repeated scalars packed or expanded per their feature; map entries with key and value always
written; groups for delimited messages.
"""

from __future__ import annotations

import functools
import math
import os
import re
import struct
from dataclasses import dataclass, field

from bcir.refusals import Refusal, read_number, value_shown

MAX_DEPTH = 100
MAX_FIELD = (1 << 29) - 1
_RESERVED_LO, _RESERVED_HI = 19000, 19999


MAX_NUMBER = 1024  # the characters of an integer literal, a bound of BCIR's own


class ProtoError(Refusal, ValueError):
    """A `.proto` text, a value or octets refused."""


# --- the schema ---------------------------------------------------------------------------------

_SCALARS = {
    "double": 1,
    "float": 5,
    "int64": 0,
    "uint64": 0,
    "int32": 0,
    "fixed64": 1,
    "fixed32": 5,
    "bool": 0,
    "string": 2,
    "bytes": 2,
    "uint32": 0,
    "sfixed32": 5,
    "sfixed64": 1,
    "sint32": 0,
    "sint64": 0,
}
_PACKABLE = {k for k, w in _SCALARS.items() if w != 2}
_MAP_KEYS = {k for k in _SCALARS if k not in ("double", "float", "bytes")}

#: Edition defaults (descriptor.proto's FeatureSetDefaults for the features the codec reads).
_DEFAULTS = {
    "proto2": dict(
        field_presence="EXPLICIT",
        enum_type="CLOSED",
        repeated_field_encoding="EXPANDED",
        utf8_validation="NONE",
        message_encoding="LENGTH_PREFIXED",
    ),
    "proto3": dict(
        field_presence="IMPLICIT",
        enum_type="OPEN",
        repeated_field_encoding="PACKED",
        utf8_validation="VERIFY",
        message_encoding="LENGTH_PREFIXED",
    ),
    "2023": dict(
        field_presence="EXPLICIT",
        enum_type="OPEN",
        repeated_field_encoding="PACKED",
        utf8_validation="VERIFY",
        message_encoding="LENGTH_PREFIXED",
    ),
}
_DEFAULTS["2024"] = dict(_DEFAULTS["2023"])
_FEATURE_VALUES = {
    "field_presence": {"EXPLICIT", "IMPLICIT", "LEGACY_REQUIRED"},
    "enum_type": {"OPEN", "CLOSED"},
    "repeated_field_encoding": {"PACKED", "EXPANDED"},
    "utf8_validation": {"VERIFY", "NONE"},
    "message_encoding": {"LENGTH_PREFIXED", "DELIMITED"},
    "json_format": {"ALLOW", "LEGACY_BEST_EFFORT"},
    "enforce_naming_style": {"STYLE2024", "STYLE_LEGACY"},
    "default_symbol_visibility": {"EXPORT_ALL", "EXPORT_TOP_LEVEL", "LOCAL_ALL", "STRICT"},
}


@dataclass
class Field:
    name: str
    number: int
    type: str  # a scalar's name, "message" or "enum"
    repeated: bool = False
    type_name: str = ""  # a message's or enum's full name, once resolved
    features: dict = field(default_factory=dict)
    oneof: int | None = None
    map: bool = False
    proto3_optional: bool = False
    extendee: str = ""  # an extension's message
    default: object = None  # proto2's [default = ...], as written
    full_name: str = ""
    raw_type: str = ""
    scope: str = ""
    line: int = 0
    packed_option: bool | None = None

    @property
    def wire(self) -> int:
        if self.type == "message":
            return 3 if self.delimited else 2
        if self.type == "enum":
            return 0
        return _SCALARS[self.type]

    @property
    def delimited(self) -> bool:
        return self.type == "message" and self.features["message_encoding"] == "DELIMITED"

    @property
    def explicit(self) -> bool:
        """Whether the field has presence: a message, a `oneof` member, an extension, or explicit
        or required presence."""
        if self.repeated:
            return False
        return (
            self.type == "message"
            or self.oneof is not None
            or bool(self.extendee)
            or self.features["field_presence"] != "IMPLICIT"
        )

    @property
    def required(self) -> bool:
        return self.features["field_presence"] == "LEGACY_REQUIRED"

    @property
    def packed(self) -> bool:
        return (
            self.repeated
            and (self.type in _PACKABLE or self.type == "enum")
            and self.features["repeated_field_encoding"] == "PACKED"
        )


@dataclass
class Message:
    full_name: str
    fields: dict = field(default_factory=dict)  # number -> Field
    by_name: dict = field(default_factory=dict)
    oneofs: list = field(default_factory=list)
    extension_ranges: list = field(default_factory=list)  # (lo, hi) inclusive
    reserved_numbers: list = field(default_factory=list)
    reserved_names: set = field(default_factory=set)
    message_set: bool = False
    map_entry: bool = False
    features: dict = field(default_factory=dict)


@dataclass
class Enum:
    full_name: str
    values: dict = field(default_factory=dict)  # name -> number
    features: dict = field(default_factory=dict)

    @property
    def closed(self) -> bool:
        return self.features["enum_type"] == "CLOSED"

    @functools.cached_property
    def numbers(self) -> frozenset[int]:
        return frozenset(self.values.values())

    def has(self, number: int) -> bool:
        """Is `number` a value of this type? An open one has every int32."""
        return not self.closed or number in self.numbers


# --- the language -------------------------------------------------------------------------------

_TOKEN = re.compile(
    r"""(?P<ws>[ \t\r\n\f\v]+)
      | (?P<c1>//[^\n]*)
      | (?P<c2>/\*.*?\*/)
      | (?P<float>(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)
      | (?P<int>0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*)
      | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<str>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')
      | (?P<sym>[{}()\[\]<>;:,=.\-+/])
    """,
    re.X | re.S | re.A,
)
_ESCAPES = {
    "a": 7,
    "b": 8,
    "f": 12,
    "n": 10,
    "r": 13,
    "t": 9,
    "v": 11,
    "\\": 92,
    "'": 39,
    '"': 34,
    "?": 63,
}


_HEX = re.compile("[0-9A-Fa-f]{1,2}")
_OCTAL = re.compile("[0-7]{1,3}")


def _unquote(body: str, line: int) -> bytes:
    out = bytearray()
    i = 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            if "\ud800" <= c <= "\udfff":
                raise ProtoError(f"line {line}: a surrogate, which UTF-8 has none of")
            out += c.encode("utf-8")
            i += 1
            continue
        e = body[i + 1]
        if e in _ESCAPES:
            out.append(_ESCAPES[e])
            i += 2
        elif e in "xX":
            m = _HEX.match(body, i + 2)
            if not m:
                raise ProtoError(f"line {line}: \\x with no hex digit")
            out.append(int(m.group(0), 16))
            i += 2 + len(m.group(0))
        elif e in "01234567":
            m = _OCTAL.match(body, i + 1)
            n = int(m.group(0), 8)
            if n > 255:
                raise ProtoError(f"line {line}: octal escape \\{m.group(0)} is past one octet")
            out.append(n)
            i += 1 + len(m.group(0))
        elif e in "uU":
            k = 4 if e == "u" else 8
            h = body[i + 2 : i + 2 + k]
            if not re.fullmatch(r"[0-9A-Fa-f]{%d}" % k, h) or int(h, 16) > 0x10FFFF:
                raise ProtoError(f"line {line}: \\{e} needs {k} hex digits naming a code point")
            out += chr(int(h, 16)).encode("utf-8", "surrogatepass")
            i += 2 + k
        else:
            raise ProtoError(f"line {line}: unknown escape \\{e}")
    return bytes(out)


def _tokens(text: str) -> list:
    out = []
    i, line = 0, 1
    while i < len(text):
        m = _TOKEN.match(text, i)
        if not m:
            raise ProtoError(f"line {line}: {text[i]!r} begins no token of the language")
        kind = m.lastgroup
        tok = m.group(0)
        if (
            kind in ("int", "float", "id")
            and m.end() < len(text)
            and (text[m.end()].isalnum() or text[m.end()] == "_")
        ):
            raise ProtoError(
                f"line {line}: {tok}{text[m.end()]}... is no token (a number runs into a letter)"
            )
        if kind == "str":
            out.append(("str", _unquote(tok[1:-1], line), line))
        elif kind == "int":
            base = 16 if tok[:2] in ("0x", "0X") else 8 if tok[0] == "0" and len(tok) > 1 else 10
            v = read_number(tok, ProtoError, f"line {line}: ", MAX_NUMBER, base)
            out.append(("int", v, line))
        elif kind == "float":
            out.append(("float", float(tok), line))
        elif kind in ("id", "sym"):
            out.append((kind, tok, line))
        line += tok.count("\n")
        i = m.end()
    out.append(("eof", None, line))
    return out


@dataclass
class _Scope:
    """What a definition inherits: its file's syntax or edition and its parent's features."""

    syntax: str  # "proto2", "proto3" or "editions"
    features: dict
    package: str
    file: str


class _Parser:
    def __init__(self, pool: "Pool", name: str, text: str):
        self.pool = pool
        self.file = name
        self.t = _tokens(text)
        self.i = 0
        self.depth = 0

    # tokens
    def peek(self, k: int = 0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def fail(self, what: str):
        kind, v, line = self.peek()
        found = "the end" if kind == "eof" else repr(v)
        raise ProtoError(f"{self.file}:{line}: expected {what}, found {found}")

    def is_(self, v, k: int = 0) -> bool:
        kind, val, _ = self.peek(k)
        return kind in ("id", "sym") and val == v

    def eat(self, v) -> bool:
        if self.is_(v):
            self.i += 1
            return True
        return False

    def want(self, v):
        if not self.eat(v):
            self.fail(repr(v))

    def ident(self) -> str:
        kind, v, _ = self.peek()
        if kind != "id":
            self.fail("an identifier")
        self.i += 1
        return v

    def full_ident(self) -> str:
        parts = [self.ident()]
        while self.is_("."):
            self.i += 1
            parts.append(self.ident())
        return ".".join(parts)

    def type_ref(self) -> str:
        lead = "." if self.eat(".") else ""
        return lead + self.full_ident()

    def line(self) -> int:
        return self.peek()[2]

    def int_(self, signed: bool = True) -> int:
        neg = signed and self.eat("-")
        kind, v, _ = self.peek()
        if kind != "int":
            self.fail("an integer")
        self.i += 1
        return -v if neg else v

    def string(self) -> bytes:
        kind, v, _ = self.peek()
        if kind != "str":
            self.fail("a string")
        out = b""
        while self.peek()[0] == "str":
            out += self.peek()[1]
            self.i += 1
        return out

    # file
    def parse(self) -> list:
        """Returns the file's definitions after reading its header."""
        syntax, edition = "proto2", None
        if self.is_("syntax"):
            self.i += 1
            self.want("=")
            s = self.string().decode()
            if s not in ("proto2", "proto3"):
                raise ProtoError(f"{self.file}: syntax {s!r} is neither proto2 nor proto3")
            self.want(";")
            syntax = s
        elif self.is_("edition"):
            self.i += 1
            self.want("=")
            edition = self.string().decode()
            if edition not in self.pool.EDITIONS:
                raise ProtoError(
                    f"{self.file}: edition {edition!r} is outside this profile's editions "
                    f"({', '.join(self.pool.EDITIONS)})"
                )
            self.want(";")
            syntax = "editions"
        base = dict(_DEFAULTS[edition if edition else syntax])
        self.edition = edition
        self.syntax = syntax
        package = ""
        imports = []
        file_options = []
        body = []
        while not self.peek()[0] == "eof":
            if self.eat(";"):
                continue
            if self.is_("package"):
                self.i += 1
                package = self.full_ident()
                self.want(";")
            elif self.is_("import"):
                self.i += 1
                if self.is_("weak") or self.is_("public") or self.is_("option"):
                    self.i += 1
                imports.append(self.string().decode())
                self.want(";")
            elif self.is_("option"):
                self.i += 1
                file_options.append(self.option_body())
                self.want(";")
            else:
                body.append(self.top())
        scope = _Scope(syntax, self.features(base, file_options), package, self.file)
        return [imports, scope, body]

    def visibility(self) -> None:
        if self.edition == "2024" and (self.is_("export") or self.is_("local")):
            if self.peek(1)[0] == "id" and self.peek(1)[1] in ("message", "enum"):
                self.i += 1

    def top(self):
        self.visibility()
        if self.is_("message"):
            return self.message()
        if self.is_("enum"):
            return self.enum()
        if self.is_("extend"):
            return self.extend()
        if self.is_("service"):
            self.service()
            return ("service",)
        self.fail("a definition (message, enum, extend, service, option, import or package)")

    def service(self):
        self.i += 1
        self.ident()
        self.skip_block()

    def skip_block(self):
        self.want("{")
        depth = 1
        while depth:
            kind, v, _ = self.peek()
            if kind == "eof":
                self.fail("'}'")
            if kind == "sym" and v == "{":
                depth += 1
            elif kind == "sym" and v == "}":
                depth -= 1
            self.i += 1

    def option_name(self) -> str:
        parts = []
        while True:
            if self.eat("("):
                parts.append("(" + self.type_ref() + ")")
                self.want(")")
            else:
                parts.append(self.ident())
            if not self.eat("."):
                return ".".join(parts)

    def constant(self):
        kind, v, _ = self.peek()
        if self.is_("{"):
            self.skip_block()
            return ("aggregate",)
        if kind == "str":
            return self.string()
        if self.is_("-") or self.is_("+"):
            sign = -1 if self.peek()[1] == "-" else 1
            self.i += 1
            kind, v, _ = self.peek()
            if kind in ("int", "float"):
                self.i += 1
                return sign * v
            if kind == "id" and v in ("inf", "nan"):
                self.i += 1
                return sign * float(v)
            self.fail("a number after the sign")
        if kind in ("int", "float"):
            self.i += 1
            return v
        if kind == "id":
            return self.full_ident()
        self.fail("a constant")

    def option_body(self):
        line = self.line()
        name = self.option_name()
        self.want("=")
        return (name, self.constant(), line)

    def field_options(self) -> list:
        out = []
        if self.eat("["):
            while True:
                out.append(self.option_body())
                if self.eat("]"):
                    break
                self.want(",")
        return out

    def features(self, parent: dict, options: list) -> dict:
        f = dict(parent)
        for name, value, line in options:
            if name.startswith("features."):
                key = name[len("features.") :]
                if key.startswith("("):
                    continue  # a language's own features (pb.cpp, pb.java ...): no wire meaning
                if self.syntax != "editions":
                    raise ProtoError(
                        f"{self.file}:{line}: features are an editions option, not {self.syntax}'s"
                    )
                if key not in _FEATURE_VALUES or value not in _FEATURE_VALUES[key]:
                    raise ProtoError(
                        f"{self.file}:{line}: features.{key} = {value} is no feature value"
                    )
                f[key] = value
        return f

    def nest(self):
        self.depth += 1
        if self.depth > 64:
            self.fail("a definition nested at most 64 deep")

    def message(self, group_field=None):
        self.nest()
        self.want("message") if group_field is None else None
        line = self.line()
        name = self.ident() if group_field is None else group_field
        self.want("{")
        items = []
        options = []
        while not self.eat("}"):
            if self.eat(";"):
                continue
            items.append(self.member(options))
        self.depth -= 1
        return ("message", name, items, options, line)

    def member(self, options):
        if self.is_("option"):
            self.i += 1
            options.append(self.option_body())
            self.want(";")
            return ("nothing",)
        self.visibility()
        if self.is_("message") and self.peek(1)[0] == "id" and self.is_("{", 2):
            return self.message()
        if self.is_("enum") and self.peek(1)[0] == "id" and self.is_("{", 2):
            return self.enum()
        if self.is_("extend") and not self.is_("=", 2):
            return self.extend()
        if self.is_("extensions"):
            self.i += 1
            ranges = self.ranges()
            opts = self.field_options()
            self.want(";")
            return ("extensions", ranges, opts)
        if self.is_("reserved"):
            self.i += 1
            line = self.line()
            if self.peek()[0] == "str" or (self.syntax == "editions" and self.peek()[0] == "id"):
                names = []
                while True:
                    names.append(
                        self.string().decode() if self.peek()[0] == "str" else self.ident()
                    )
                    if not self.eat(","):
                        break
                self.want(";")
                return ("reserved_names", names, line)
            ranges = self.ranges()
            self.want(";")
            return ("reserved", ranges, line)
        if self.is_("oneof") and self.peek(1)[0] == "id" and self.is_("{", 2):
            return self.oneof()
        if self.is_("map") and self.is_("<", 1):
            return self.map_field()
        return self.field()

    def ranges(self) -> list:
        out = []
        while True:
            lo = self.int_(signed=False)
            hi = lo
            if self.eat("to"):
                hi = MAX_FIELD if self.eat("max") else self.int_(signed=False)
            out.append((lo, hi))
            if not self.eat(","):
                return out

    def field(self, in_oneof: bool = False):
        line = self.line()
        label = None
        kind, word, _ = self.peek()
        if not in_oneof and kind == "id" and word in ("optional", "required", "repeated"):
            if self.peek(1)[0] == "id" or self.is_(".", 1):
                label = self.ident()
        if label == "required" and self.syntax != "proto2":
            raise ProtoError(f"{self.file}:{line}: required is proto2's alone")
        if label == "optional" and self.syntax == "editions":
            raise ProtoError(
                f"{self.file}:{line}: editions have no optional label (presence is a feature)"
            )
        if self.syntax == "proto2" and label is None and not in_oneof and not self.is_("group"):
            self.fail("a label (optional, required or repeated): proto2 fields have one")
        if self.is_("group") and self.syntax == "proto2" and self.peek(1)[0] == "id":
            self.i += 1
            gname = self.ident()
            self.want("=")
            number = self.int_(signed=False)
            opts = self.field_options()
            body = self.message(group_field=gname)
            return ("group", label, gname, number, opts, body, line)
        type_ = self.type_ref()
        name = self.ident()
        self.want("=")
        number = self.int_(signed=False)
        opts = self.field_options()
        self.want(";")
        return ("field", label, type_, name, number, opts, line)

    def map_field(self):
        line = self.line()
        self.want("map")
        self.want("<")
        key = self.ident()
        self.want(",")
        value = self.type_ref()
        self.want(">")
        name = self.ident()
        self.want("=")
        number = self.int_(signed=False)
        opts = self.field_options()
        self.want(";")
        if key not in _MAP_KEYS:
            raise ProtoError(
                f"{self.file}:{line}: a map key is an integral, bool or string type, not {key}"
            )
        return ("map", key, value, name, number, opts, line)

    def oneof(self):
        self.want("oneof")
        line = self.line()
        name = self.ident()
        self.want("{")
        fields = []
        options = []
        while not self.eat("}"):
            if self.eat(";"):
                continue
            if self.is_("option"):
                self.i += 1
                options.append(self.option_body())
                self.want(";")
                continue
            fields.append(self.field(in_oneof=True))
        if not fields:
            raise ProtoError(f"{self.file}:{line}: oneof {name} has no field")
        return ("oneof", name, fields, options, line)

    def enum(self):
        self.want("enum")
        line = self.line()
        name = self.ident()
        self.want("{")
        values = []
        options = []
        reserved = []
        while not self.eat("}"):
            if self.eat(";"):
                continue
            if self.is_("option"):
                self.i += 1
                options.append(self.option_body())
                self.want(";")
            elif self.is_("reserved"):
                self.i += 1
                if self.peek()[0] in ("str", "id") and not self.is_("max"):
                    while True:
                        self.string() if self.peek()[0] == "str" else self.ident()
                        if not self.eat(","):
                            break
                else:
                    while True:
                        lo = self.int_()
                        hi = lo
                        if self.eat("to"):
                            hi = (1 << 31) - 1 if self.eat("max") else self.int_()
                        reserved.append((lo, hi))
                        if not self.eat(","):
                            break
                self.want(";")
            else:
                vline = self.line()
                vname = self.ident()
                self.want("=")
                number = self.int_()
                self.field_options()
                self.want(";")
                values.append((vname, number, vline))
        if not values:
            raise ProtoError(f"{self.file}:{line}: enum {name} has no value")
        return ("enum", name, values, options, reserved, line)

    def extend(self):
        self.want("extend")
        line = self.line()
        extendee = self.type_ref()
        self.want("{")
        fields = []
        while not self.eat("}"):
            if self.eat(";"):
                continue
            fields.append(self.field())
        return ("extend", extendee, fields, line)


def _scalar_default(t: str):
    return {"string": "", "bytes": b"", "bool": False, "double": 0.0, "float": 0.0}.get(t, 0)


class Pool:
    """Every type the read files define, by full name, with extensions by extendee and number."""

    EDITIONS = ("2023", "2024")

    def __init__(self, loader=None):
        self.messages: dict = {}
        self.enums: dict = {}
        self.extensions: dict = {}  # extendee full name -> {number: Field}
        self.files: dict = {}
        self._loader = loader
        self._pending: list = []

    @classmethod
    def from_paths(cls, include: list) -> "Pool":
        """A pool whose imports are found under the `include` directories."""

        def load(name: str) -> str:
            for d in include:
                p = os.path.join(d, name)
                if os.path.isfile(p):
                    with open(p, encoding="utf-8") as fh:
                        return fh.read()
            raise ProtoError(f"import {name!r} is not under {include}")

        return cls(load)

    def add(self, name: str, text: str | None = None) -> "Pool":
        if name in self.files:
            return self
        if text is None:
            if self._loader is None:
                raise ProtoError(f"import {name!r}: this pool has no loader")
            text = self._loader(name)
        self.files[name] = "reading"
        parser = _Parser(self, name, text)
        imports, scope, body = parser.parse()
        for imp in imports:
            if self.files.get(imp) == "reading":
                raise ProtoError(f"{name}: an import cycle through {imp}")
            self.add(imp)
        self.files[name] = scope
        prefix = scope.package + "." if scope.package else ""
        for item in body:
            self._define(item, prefix, scope.features, scope, parser)
        self._resolve()
        return self

    # definitions
    def _symbol(self, full: str, line: int, scope: _Scope):
        if full in self.messages or full in self.enums:
            raise ProtoError(f"{scope.file}:{line}: {full} is defined twice")

    def _define(self, item, prefix: str, parent_features: dict, scope: _Scope, p: _Parser):
        kind = item[0]
        if kind == "message":
            self._message(item, prefix, parent_features, scope, p)
        elif kind == "enum":
            self._enum(item, prefix, parent_features, scope, p)
        elif kind == "extend":
            _, extendee, fields, line = item
            for f in fields:
                self._field(f, None, prefix, parent_features, scope, p, extendee=extendee)

    def _message(self, item, prefix, parent_features, scope, p, map_entry=False):
        _, name, items, options, line = item
        full = prefix + name
        self._symbol(full, line, scope)
        m = Message(full, features=p.features(parent_features, options))
        m.map_entry = map_entry
        for oname, value, oline in options:
            if oname == "message_set_wire_format" and value == "true":
                m.message_set = True
            elif oname == "map_entry":
                raise ProtoError(f"{scope.file}:{oline}: map_entry is the compiler's to set")
        self.messages[full] = m
        inner = full + "."
        for it in items:
            k = it[0]
            if k in ("message", "enum", "extend"):
                self._define(it, inner, m.features, scope, p)
            elif k == "extensions":
                m.extension_ranges += it[1]
            elif k == "reserved":
                m.reserved_numbers += it[1]
            elif k == "reserved_names":
                m.reserved_names |= set(it[1])
            elif k == "oneof":
                _, oname, ofields, oopts, oline = it
                index = len(m.oneofs)
                m.oneofs.append(oname)
                ofeat = p.features(m.features, oopts)
                for f in ofields:
                    self._field(f, m, inner, ofeat, scope, p, oneof=index)
            elif k in ("field", "group", "map"):
                self._field(it, m, inner, m.features, scope, p)
        for f in m.fields.values():
            for lo, hi in m.reserved_numbers:
                if lo <= f.number <= hi:
                    raise ProtoError(
                        f"{scope.file}:{f.line}: field {f.name} = {f.number} is reserved in {full}"
                    )
            if f.name in m.reserved_names:
                raise ProtoError(
                    f"{scope.file}:{f.line}: field name {f.name} is reserved in {full}"
                )
            for lo, hi in m.extension_ranges:
                if lo <= f.number <= hi:
                    raise ProtoError(
                        f"{scope.file}:{f.line}: field {f.name} = {f.number} is inside an extension range"
                    )
        if m.message_set and (m.fields or not m.extension_ranges):
            raise ProtoError(f"{scope.file}:{line}: a MessageSet has extensions and no fields")

    def _enum(self, item, prefix, parent_features, scope, p):
        _, name, values, options, reserved, line = item
        full = prefix + name
        self._symbol(full, line, scope)
        e = Enum(full, features=p.features(parent_features, options))
        alias = any(o[0] == "allow_alias" and o[1] == "true" for o in options)
        numbers = {}
        for vname, number, vline in values:
            if not -(1 << 31) <= number < 1 << 31:
                raise ProtoError(f"{scope.file}:{vline}: {vname} = {number} is outside int32")
            if vname in e.values:
                raise ProtoError(f"{scope.file}:{vline}: {vname} is defined twice in {full}")
            if number in numbers and not alias:
                raise ProtoError(
                    f"{scope.file}:{vline}: {vname} reuses {number} without allow_alias"
                )
            for lo, hi in reserved:
                if lo <= number <= hi:
                    raise ProtoError(f"{scope.file}:{vline}: {vname} = {number} is reserved")
            numbers[number] = vname
            e.values[vname] = number
        if not e.closed and values[0][1] != 0:
            raise ProtoError(f"{scope.file}:{line}: an open enum's first value is zero ({full})")
        self.enums[full] = e

    def _field(self, item, m, prefix, feats, scope, p, oneof=None, extendee=""):
        kind, line = item[0], item[-1]
        if kind == "group":
            _, label, gname, number, opts, body, line = item
            fname = gname.lower()
            self._message(body, prefix, feats, scope, p)
            f = Field(
                fname, number, "message", repeated=label == "repeated", raw_type=gname, scope=prefix
            )
            f.features = p.features(feats, opts)
            f.features["message_encoding"] = "DELIMITED"
        elif kind == "map":
            _, key, value, name, number, opts, line = item
            entry_name = "".join(w[:1].upper() + w[1:] for w in name.split("_")) + "Entry"
            entry_items = [
                (
                    "field",
                    "optional" if scope.syntax == "proto2" else None,
                    key,
                    "key",
                    1,
                    [],
                    line,
                ),
                (
                    "field",
                    "optional" if scope.syntax == "proto2" else None,
                    value,
                    "value",
                    2,
                    [],
                    line,
                ),
            ]
            self._message(
                ("message", entry_name, entry_items, [], line),
                prefix,
                feats,
                scope,
                p,
                map_entry=True,
            )
            for ef in self.messages[prefix + entry_name].fields.values():
                ef.features["message_encoding"] = "LENGTH_PREFIXED"  # an entry is never delimited
            f = Field(
                name,
                number,
                "message",
                repeated=True,
                raw_type=prefix + entry_name,
                map=True,
                scope=prefix,
            )
            f.raw_type = "." + prefix + entry_name
            f.features = p.features(feats, opts)
            f.features["message_encoding"] = "LENGTH_PREFIXED"
        else:
            _, label, type_, name, number, opts, line = item
            f = Field(name, number, "", repeated=label == "repeated", raw_type=type_, scope=prefix)
            f.features = p.features(feats, opts)
            if scope.syntax == "proto2":
                f.features["field_presence"] = (
                    "LEGACY_REQUIRED" if label == "required" else "EXPLICIT"
                )
            if scope.syntax == "proto3" and label == "optional":
                f.features["field_presence"] = "EXPLICIT"
                f.proto3_optional = True
        f.line, f.oneof, f.extendee = line, oneof, extendee
        for oname, value, oline in item[4] if kind == "group" else item[5]:
            if oname == "packed":
                if value not in ("true", "false"):
                    raise ProtoError(f"{scope.file}:{oline}: packed is true or false")
                if scope.syntax == "editions":
                    raise ProtoError(
                        f"{scope.file}:{oline}: editions spell packed as features.repeated_field_encoding"
                    )
                f.packed_option = value == "true"
                f.features["repeated_field_encoding"] = "PACKED" if value == "true" else "EXPANDED"
            elif oname == "default":
                if scope.syntax == "proto3":
                    raise ProtoError(f"{scope.file}:{oline}: proto3 has no explicit default")
                f.default = value
        if f.features["field_presence"] == "LEGACY_REQUIRED" and (f.repeated or oneof is not None):
            raise ProtoError(f"{scope.file}:{line}: a required field is singular and in no oneof")
        if not 1 <= f.number <= MAX_FIELD:
            raise ProtoError(
                f"{scope.file}:{line}: field number {f.number} is outside 1..{MAX_FIELD}"
            )
        if _RESERVED_LO <= f.number <= _RESERVED_HI:
            raise ProtoError(
                f"{scope.file}:{line}: field numbers 19000..19999 are the implementation's"
            )
        f.full_name = prefix + f.name
        if extendee:
            self._pending.append(("ext", f, scope))
        else:
            if f.number in m.fields:
                raise ProtoError(
                    f"{scope.file}:{line}: field number {f.number} is used twice in {m.full_name}"
                )
            if f.name in m.by_name:
                raise ProtoError(
                    f"{scope.file}:{line}: field {f.name} is defined twice in {m.full_name}"
                )
            m.fields[f.number] = f
            m.by_name[f.name] = f
            self._pending.append(("field", f, scope))

    # resolution
    def lookup(self, name: str, scope: str) -> str | None:
        """The protobuf scoping rule: a leading dot is fully qualified; otherwise the innermost
        scope that defines the name's first component, then the rest within it."""
        if name.startswith("."):
            full = name[1:]
            return full if full in self.messages or full in self.enums else None
        first, _, rest = name.partition(".")
        parts = scope.rstrip(".").split(".") if scope.rstrip(".") else []
        for k in range(len(parts), -1, -1):
            base = ".".join(parts[:k])
            cand = (base + "." if base else "") + first
            if cand in self.messages or cand in self.enums or self._is_package(cand):
                full = cand + ("." + rest if rest else "")
                if full in self.messages or full in self.enums:
                    return full
                if cand in self.messages or cand in self.enums:
                    return None  # the first component bound; the rest did not resolve inside it
        return None

    def _is_package(self, name: str) -> bool:
        return any(
            isinstance(s, _Scope) and (s.package == name or s.package.startswith(name + "."))
            for s in self.files.values()
        )

    def _resolve(self):
        pending, self._pending = self._pending, []
        for kind, f, scope in pending:
            if f.type == "":
                if f.raw_type in _SCALARS:
                    f.type = f.raw_type
                else:
                    full = self.lookup(f.raw_type, f.scope)
                    if full is None:
                        raise ProtoError(
                            f"{scope.file}:{f.line}: {f.raw_type} is not a defined type"
                        )
                    f.type = "message" if full in self.messages else "enum"
                    f.type_name = full
            elif f.type == "message" and not f.type_name:
                full = self.lookup(
                    f.raw_type if f.raw_type.startswith(".") else f.raw_type, f.scope
                )
                if full is None:
                    raise ProtoError(f"{scope.file}:{f.line}: {f.raw_type} is not a defined type")
                f.type_name = full
            if f.type == "enum" and self.enums[f.type_name].closed and scope.syntax == "proto3":
                raise ProtoError(
                    f"{scope.file}:{f.line}: proto3 fields take open enums only ({f.type_name})"
                )
            if (
                f.type == "message"
                and not f.repeated
                and f.features["field_presence"] == "IMPLICIT"
            ):
                f.features["field_presence"] = "EXPLICIT"  # a message field always has presence
            if f.type == "message" and self.messages[f.type_name].map_entry and not f.map:
                raise ProtoError(f"{scope.file}:{f.line}: a map entry is no field type")
            if kind == "ext":
                ext = self.lookup(f.extendee, f.scope)
                if ext is None or ext not in self.messages:
                    raise ProtoError(f"{scope.file}:{f.line}: extend {f.extendee}: no such message")
                m = self.messages[ext]
                if not any(lo <= f.number <= hi for lo, hi in m.extension_ranges):
                    raise ProtoError(
                        f"{scope.file}:{f.line}: {f.number} is outside {ext}'s extension ranges"
                    )
                table = self.extensions.setdefault(ext, {})
                if f.number in table:
                    raise ProtoError(
                        f"{scope.file}:{f.line}: extension number {f.number} of {ext} is used twice"
                    )
                f.extendee = ext
                if f.features["field_presence"] == "IMPLICIT":
                    f.features["field_presence"] = "EXPLICIT"
                table[f.number] = f
            owner = self.messages.get(f.scope.rstrip("."))
            if owner is not None and owner.map_entry and f.number == 2 and f.type == "enum":
                e = self.enums[f.type_name]
                if next(iter(e.values.values())) != 0:
                    raise ProtoError(
                        f"{scope.file}:{f.line}: a map's enum value type starts at zero ({e.full_name})"
                    )
            if f.default is not None:
                f.default = self._default(f, scope)

    def _default(self, f: Field, scope: _Scope):
        v = f.default
        where = f"{scope.file}:{f.line}"
        if f.repeated or f.type == "message":
            raise ProtoError(f"{where}: a default is for a singular scalar or enum")
        if f.type == "enum":
            e = self.enums[f.type_name]
            if not isinstance(v, str) or v not in e.values:
                raise ProtoError(f"{where}: default {v!r} is no value of {f.type_name}")
            return e.values[v]
        if f.type == "string":
            if not isinstance(v, bytes):
                raise ProtoError(f"{where}: a string's default is a string")
            return v.decode("utf-8", "surrogateescape")
        if f.type == "bytes":
            if not isinstance(v, bytes):
                raise ProtoError(f"{where}: a bytes default is a string")
            return v
        if f.type == "bool":
            if v not in ("true", "false"):
                raise ProtoError(f"{where}: a bool's default is true or false")
            return v == "true"
        if f.type in ("float", "double"):
            if isinstance(v, str) and v in ("inf", "nan"):
                return float(v)
            if not isinstance(v, (int, float)):
                raise ProtoError(f"{where}: a {f.type}'s default is a number")
            try:
                return float(v)
            except OverflowError:  # an integer past every double is infinite, as `strtod` has it
                return math.inf if v > 0 else -math.inf
        if not isinstance(v, int):
            raise ProtoError(f"{where}: an integer's default is an integer")
        lo, hi = _INT_RANGE[f.type]
        if not lo <= v <= hi:
            raise ProtoError(f"{where}: default {v} is outside {f.type}")
        return v

    def message(self, full_name: str) -> Message:
        if full_name not in self.messages:
            raise ProtoError(f"{full_name} is no message of this pool")
        return self.messages[full_name]


_INT_RANGE = {
    "int32": (-(1 << 31), (1 << 31) - 1),
    "sint32": (-(1 << 31), (1 << 31) - 1),
    "sfixed32": (-(1 << 31), (1 << 31) - 1),
    "int64": (-(1 << 63), (1 << 63) - 1),
    "sint64": (-(1 << 63), (1 << 63) - 1),
    "sfixed64": (-(1 << 63), (1 << 63) - 1),
    "uint32": (0, (1 << 32) - 1),
    "fixed32": (0, (1 << 32) - 1),
    "uint64": (0, (1 << 64) - 1),
    "fixed64": (0, (1 << 64) - 1),
}


# --- values ---------------------------------------------------------------------------------------


class Value:
    """A message's value: its set fields by number, and its unknown fields' octets as read."""

    __slots__ = ("type", "fields", "unknown", "_cases")

    def __init__(self, type_: Message):
        self.type = type_
        self.fields: dict = {}
        self.unknown = bytearray()
        self._cases: dict = {}  # oneof index -> the number of its set member

    def __eq__(self, other):
        return (
            isinstance(other, Value)
            and other.type.full_name == self.type.full_name
            and self.fields == other.fields
            and self.unknown == other.unknown
        )

    def __repr__(self):
        return f"Value({self.type.full_name}, {self.fields!r}, unknown={bytes(self.unknown)!r})"

    def set(self, f: Field, v) -> None:
        """Set field `f`; an implicit-presence field set to its default, or a repeated field or map
        set empty, is not present -- as in the reference implementation, where neither is written."""
        if (f.repeated and not v) or (not f.explicit and _is_default(f, v)):
            self.fields.pop(f.number, None)
            return
        if f.oneof is not None:
            prev = self._cases.get(f.oneof)
            if prev is not None and prev != f.number:
                self.fields.pop(prev, None)
            self._cases[f.oneof] = f.number
        self.fields[f.number] = v

    def which(self, oneof: int) -> int | None:
        return self._cases.get(oneof)


# --- the wire format ------------------------------------------------------------------------------


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _zz(n: int, bits: int) -> int:
    return ((n << 1) ^ (n >> (bits - 1))) & ((1 << bits) - 1)


def _unzz(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _signed(n: int, bits: int) -> int:
    n &= (1 << bits) - 1
    return n - (1 << bits) if n >> (bits - 1) else n


def _f32_bits(x: float) -> bytes:
    """binary64 to binary32 as the reference implementation's cast does, a NaN's payload kept on
    the bits (its top 23 bits) rather than left to the host's conversion."""
    (bits,) = struct.unpack("<Q", struct.pack("<d", x))
    if (bits >> 52) & 0x7FF == 0x7FF and bits & ((1 << 52) - 1):
        return struct.pack("<I", (bits >> 63) << 31 | 0xFF << 23 | (bits >> 29) & 0x7FFFFF)
    try:
        return struct.pack("<f", x)
    except OverflowError:
        return struct.pack("<f", float("inf") if x > 0 else float("-inf"))


def _f32_value(raw: bytes) -> float:
    (bits,) = struct.unpack("<I", raw)
    if (bits >> 23) & 0xFF == 0xFF and bits & 0x7FFFFF:
        return struct.unpack(
            "<d", struct.pack("<Q", (bits >> 31) << 63 | 0x7FF << 52 | (bits & 0x7FFFFF) << 29)
        )[0]
    return struct.unpack("<f", raw)[0]


class _Reader:
    def __init__(self, pool: Pool, data: bytes, notes: list | None = None):
        self.pool = pool
        self.d = data
        self.notes = notes

    def note(self, what: str) -> None:
        """Record a corner where the reference implementations differ (C++ is followed here)."""
        if self.notes is not None:
            self.notes.append(what)

    def fail(self, at: int, msg: str):
        raise ProtoError(f"octet {at}: {msg}")

    def varint(self, i: int, end: int) -> tuple:
        n = 0
        shift = 0
        start = i
        while True:
            if i >= end:
                self.fail(start, "a varint runs past the end")
            b = self.d[i]
            i += 1
            if shift < 64:
                n |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                return n & ((1 << 64) - 1), i
            if shift >= 70:
                self.fail(start, "a varint longer than ten octets")

    def tag(self, i: int, end: int) -> tuple:
        at = i
        t, i = self.varint(i, end)
        if i - at > 5:
            self.fail(at, "a tag longer than five octets (a tag is a varint32)")
        if t > 0xFFFFFFFF:
            self.fail(at, "a tag past 32 bits")
        number, wire = t >> 3, t & 7
        if number == 0:
            self.fail(at, "field number 0")
        if wire in (6, 7):
            self.fail(at, f"wire type {wire} is undefined")
        return number, wire, i

    def skip(self, number: int, wire: int, i: int, end: int, depth: int) -> int:
        """Past one field's value, checking it is well formed (a group to its matching end)."""
        at = i
        if wire == 0:
            return self.varint(i, end)[1]
        if wire == 1:
            if end - i < 8:
                self.fail(at, "a fixed64 runs past the end")
            return i + 8
        if wire == 5:
            if end - i < 4:
                self.fail(at, "a fixed32 runs past the end")
            return i + 4
        if wire == 2:
            n, i = self.varint(i, end)
            if n > end - i:
                self.fail(at, f"a length of {n} passes the {end - i} octets left")
            return i + n
        if wire == 3:
            if depth >= MAX_DEPTH:
                self.fail(at, f"nesting past {MAX_DEPTH}")
            while True:
                if i >= end:
                    self.fail(at, f"group {number} has no end")
                n2, w2, i = self.tag(i, end)
                if w2 == 4:
                    if n2 != number:
                        self.fail(at, f"group {number} ends as group {n2}")
                    return i
                i = self.skip(n2, w2, i, end, depth + 1)
        self.fail(at, f"an end group ({number}) that closes nothing")

    def message(self, v: Value, i: int, end: int, depth: int, group: int | None) -> int:
        if depth > MAX_DEPTH:
            self.fail(i, f"nesting past {MAX_DEPTH}")
        m = v.type
        exts = self.pool.extensions.get(m.full_name, {})
        while i < end:
            at = i
            number, wire, i = self.tag(i, end)
            if wire == 4:
                if group is None:
                    self.fail(at, f"an end group ({number}) that closes nothing")
                if group != number:
                    self.fail(at, f"group {group} ends as group {number}")
                return i
            if m.message_set and number == 1 and wire == 3:
                i = self.set_item(v, at, i, end, depth)
                continue
            f = m.fields.get(number) or exts.get(number)
            if f is None:
                i = self.skip(number, wire, i, end, depth)
                v.unknown += self.d[at:i]
                continue
            i = self.field(v, f, at, wire, i, end, depth)
        if group is not None:
            self.fail(end, f"group {group} has no end")
        return i

    def set_item(self, v: Value, at: int, i: int, end: int, depth: int) -> int:
        """A MessageSet item: group 1 holding type_id (2) and message (3), in either order."""
        type_id = None
        payload = None
        start = i
        while True:
            if i >= end:
                self.fail(at, "a MessageSet item has no end")
            t0 = i
            n, w, i = self.tag(i, end)
            if w == 4:
                if n != 1:
                    self.fail(t0, f"a MessageSet item ends as group {n}")
                break
            if n == 2 and w == 0:
                type_id, i = self.varint(i, end)
                type_id &= 0xFFFFFFFF
            elif n == 3 and w == 2:
                ln, j = self.varint(i, end)
                if ln > end - j:
                    self.fail(i, f"a length of {ln} passes the {end - j} octets left")
                payload = (j, j + ln)
                i = j + ln
            else:
                i = self.skip(n, w, i, end, depth + 1)
        f = (
            self.pool.extensions.get(v.type.full_name, {}).get(type_id)
            if type_id is not None
            else None
        )
        if f is None or payload is None or f.type != "message":
            v.unknown += self.d[at:i]
            return i
        sub = v.fields.get(f.number)
        if sub is None:
            sub = Value(self.pool.messages[f.type_name])
        self.message(sub, payload[0], payload[1], depth + 1, None)
        v.set(f, sub)
        _ = start
        return i

    def scalar(self, t: str, wire: int, i: int, end: int, utf8: bool) -> tuple:
        at = i
        if wire == 0:
            n, i = self.varint(i, end)
            if t in ("int32", "enum"):
                return _signed(n, 32), i
            if t == "int64":
                return _signed(n, 64), i
            if t == "uint32":
                return n & 0xFFFFFFFF, i
            if t == "uint64":
                return n, i
            if t == "sint32":
                return _unzz(n & 0xFFFFFFFF), i
            if t == "sint64":
                return _unzz(n), i
            if t == "bool":
                return n != 0, i
        if wire == 5:
            if end - i < 4:
                self.fail(at, "a fixed32 runs past the end")
            raw = self.d[i : i + 4]
            if t == "float":
                return _f32_value(raw), i + 4
            return struct.unpack("<i" if t == "sfixed32" else "<I", raw)[0], i + 4
        if wire == 1:
            if end - i < 8:
                self.fail(at, "a fixed64 runs past the end")
            raw = self.d[i : i + 8]
            if t == "double":
                return struct.unpack("<d", raw)[0], i + 8
            return struct.unpack("<q" if t == "sfixed64" else "<Q", raw)[0], i + 8
        if wire == 2:
            n, i = self.varint(i, end)
            if n > end - i:
                self.fail(at, f"a length of {n} passes the {end - i} octets left")
            raw = bytes(self.d[i : i + n])
            if t == "bytes":
                return raw, i + n
            try:
                return raw.decode("utf-8"), i + n
            except UnicodeDecodeError:
                if utf8:
                    self.fail(at, "a string that is not UTF-8 (its field verifies UTF-8)")
                return raw.decode("utf-8", "surrogateescape"), i + n
        raise AssertionError(t)

    def field(self, v: Value, f: Field, at: int, wire: int, i: int, end: int, depth: int) -> int:
        t = f.type
        utf8 = f.features["utf8_validation"] == "VERIFY"
        packable = f.repeated and (t in _PACKABLE or t == "enum")
        elem_wire = f.wire
        if packable and wire == 2:
            n, j = self.varint(i, end)
            if n > end - j:
                self.fail(i, f"a length of {n} passes the {end - j} octets left")
            stop = j + n
            items = v.fields.setdefault(f.number, [])
            while j < stop:
                k = j
                x, j = self.scalar("enum" if t == "enum" else t, elem_wire, j, stop, utf8)
                if t == "enum" and not self.pool.enums[f.type_name].has(x):
                    self._wide(k, stop)
                    v.unknown += _varint(f.number << 3) + _varint(x)  # re-encoded, as C++ does
                    continue
                items.append(x)
            if not items and f.number in v.fields and not v.fields[f.number]:
                del v.fields[f.number]
            return stop
        if wire != elem_wire:
            i = self.skip(f.number, wire, i, end, depth)
            v.unknown += self.d[at:i]
            return i
        if t == "message":
            sub_type = self.pool.messages[f.type_name]
            if f.map:
                return self.map_entry(v, f, sub_type, at, i, end, depth)
            if f.repeated:
                sub = Value(sub_type)
                i = self.sub(sub, f, i, end, depth)
                v.fields.setdefault(f.number, []).append(sub)
                return i
            sub = v.fields.get(f.number)
            if sub is None or (f.oneof is not None and v.which(f.oneof) != f.number):
                sub = Value(sub_type)
            i = self.sub(sub, f, i, end, depth)
            v.set(f, sub)
            return i
        x, j = self.scalar("enum" if t == "enum" else t, wire, i, end, utf8)
        if t == "enum" and not self.pool.enums[f.type_name].has(x):
            self._wide(i, end)
            v.unknown += _varint(f.number << 3) + _varint(x)  # re-encoded, as C++ does
            return j
        if f.repeated:
            v.fields.setdefault(f.number, []).append(x)
        else:
            v.set(f, x)
        return j

    def sub(self, sub: Value, f: Field, i: int, end: int, depth: int) -> int:
        if f.delimited:
            return self.message(sub, i, end, depth + 1, f.number)
        n, j = self.varint(i, end)
        if n > end - j:
            self.fail(i, f"a length of {n} passes the {end - j} octets left")
        self.message(sub, j, j + n, depth + 1, None)
        return j + n

    def map_entry(
        self, v: Value, f: Field, entry: Message, at: int, i: int, end: int, depth: int
    ) -> int:
        """One map entry, read as C++'s entry parser reads it: the key and the value by their exact
        tags, the last of each winning (a message value merged); any other field skipped and
        dropped; an absent key or value its type's default. A closed enum value the enum does not
        declare puts the entry among the unknown fields, re-written as the key and an int32."""
        if depth >= MAX_DEPTH:
            self.fail(at, f"nesting past {MAX_DEPTH}")
        n, j = self.varint(i, end)
        if n > end - j:
            self.fail(i, f"a length of {n} passes the {end - j} octets left")
        stop = j + n
        kf, vf = entry.fields[1], entry.fields[2]
        key_tag = 1 << 3 | kf.wire
        value_tag = 2 << 3 | (2 if vf.type == "message" else vf.wire)
        key = _scalar_default(kf.type)
        if vf.type == "message":
            value = Value(self.pool.messages[vf.type_name])
        else:
            value = 0 if vf.type == "enum" else _scalar_default(vf.type)
        while j < stop:
            t0 = j
            number, wire, j = self.tag(j, stop)
            t = number << 3 | wire
            if t == key_tag:
                verify = kf.features["utf8_validation"] == "VERIFY"
                key, j = self.scalar(kf.type, wire, j, stop, verify)
            elif t == value_tag and vf.type == "message":
                ln, k = self.varint(j, stop)
                if ln > stop - k:
                    self.fail(j, f"a length of {ln} passes the {stop - k} octets left")
                self.message(value, k, k + ln, depth + 2, None)
                j = k + ln
            elif t == value_tag:
                verify = vf.features["utf8_validation"] == "VERIFY"
                value, j = self.scalar(vf.type, wire, j, stop, verify)
            elif wire == 4:
                self.fail(t0, f"an end group ({number}) inside a map entry")
            else:
                self.note("map-entry-extra")  # C++ drops it; upb keeps the whole entry unknown
                j = self.skip(number, wire, j, stop, depth + 1)
        if vf.type == "enum":
            if not self.pool.enums[vf.type_name].has(value):
                self.note("map-enum-unknown")  # C++ re-writes key and int32; upb the entry
                body = bytearray()
                _one(self.pool, kf, key, _varint(1 << 3 | kf.wire), body, depth + 1)
                body += _varint(2 << 3) + _varint(value)
                v.unknown += _varint(f.number << 3 | 2) + _varint(len(body)) + body
                return stop
        d = v.fields.setdefault(f.number, {})
        d.pop(key, None)
        d[key] = value
        return stop

    def _wide(self, i: int, end: int) -> None:
        raw, _ = self.varint(i, end)
        if raw != _signed(raw, 32) & ((1 << 64) - 1):
            self.note("enum-wide")  # C++ re-encodes the int32, upb the 64-bit value


def decode(
    pool: Pool, type_name: str, data: bytes, *, check: bool = True, notes: list | None = None
) -> Value:
    """`data` read as a `type_name`; `check` refuses a value missing a required field, as the
    reference implementation's parse does."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ProtoError("a message is read from octets")
    data = bytes(data)
    v = Value(pool.message(type_name))
    try:
        _Reader(pool, data, notes).message(v, 0, len(data), 0, None)
    except RecursionError:  # pragma: no cover - MAX_DEPTH stops it first
        raise ProtoError("nesting too deep") from None
    if check:
        missing = _missing(pool, v)
        if missing:
            raise ProtoError(f"required field {missing} is missing")
    return v


def _missing(pool: Pool, v: Value, path: str = "") -> str | None:
    for f in v.type.fields.values():
        if f.required and f.number not in v.fields:
            return path + f.name
    for number, x in v.fields.items():
        f = v.type.fields.get(number) or pool.extensions.get(v.type.full_name, {}).get(number)
        if f is None or f.type != "message":
            continue
        items = x.values() if f.map else x if f.repeated else [x]
        for sub in items:
            if isinstance(sub, Value):
                miss = _missing(pool, sub, path + f.name + ".")
                if miss:
                    return miss
    return None


# --- writing ----------------------------------------------------------------------------------------


def encode(pool: Pool, v: Value, *, check: bool = True, deterministic: bool = False) -> bytes:
    """`v` in the wire format; `deterministic` writes map entries in key order (as upb's
    deterministic serializer does), so one value has one encoding whatever order it was built in.
    A value that is none of its field's type is refused: the wire takes the low bits of any number,
    and the reader would give another."""
    out = bytearray()
    _write(pool, v, out, 0, deterministic)
    if check:
        missing = _missing(pool, v)
        if missing:
            raise ProtoError(f"required field {missing} is missing")
    return bytes(out)


def _write(pool: Pool, v: Value, out: bytearray, depth: int, det: bool = False) -> None:
    if depth > MAX_DEPTH:
        raise ProtoError(f"nesting past {MAX_DEPTH}")
    m = v.type
    exts = pool.extensions.get(m.full_name, {})
    for number in sorted(v.fields):
        f = m.fields.get(number) or exts.get(number)
        if f is None:
            raise ProtoError(f"{m.full_name} has no field {number}")
        x = v.fields[number]
        if m.message_set and f.extendee:
            _hold_message(f, x)
            body = bytearray()
            _write(pool, x, body, depth + 1, det)
            out += (
                b"\x0b" + b"\x10" + _varint(number) + b"\x1a" + _varint(len(body)) + body + b"\x0c"
            )
            continue
        _field(pool, f, x, out, depth, det)
    out += v.unknown


def _hold_message(f: Field, x) -> None:
    if not isinstance(x, Value) or x.type.full_name != f.type_name:
        shown = x.type.full_name if isinstance(x, Value) else value_shown(x)
        raise ProtoError(f"{f.full_name}: {shown} is no {f.type_name}")


def _hold(pool: Pool, f: Field, x) -> None:
    """`x` is a value of the field's scalar type, or it is refused."""
    t = f.type
    if t in _HELD_AS:
        right = isinstance(x, _HELD_AS[t]) and (t == "bool" or not isinstance(x, bool))
        if right and t in ("float", "double"):
            try:
                float(x)
            except OverflowError:  # an integer past every double
                right = False
    else:
        lo, hi = _INT_RANGE["int32" if t == "enum" else t]
        right = isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi
    if right and t == "enum" and not pool.enums[f.type_name].has(x):
        raise ProtoError(f"{f.full_name}: {x} is no value of the closed enum {f.type_name}")
    if not right:
        raise ProtoError(f"{f.full_name}: {value_shown(x)} is no {t}")


def _scalar_bytes(pool: Pool, f: Field, x) -> bytes:
    _hold(pool, f, x)
    t = f.type
    if t in ("int32", "int64", "enum"):
        return _varint(x)
    if t in ("uint32", "uint64"):
        return _varint(x)
    if t == "sint32":
        return _varint(_zz(x, 32))
    if t == "sint64":
        return _varint(_zz(x, 64))
    if t == "bool":
        return b"\x01" if x else b"\x00"
    if t == "fixed32":
        return struct.pack("<I", x & 0xFFFFFFFF)
    if t == "sfixed32":
        return struct.pack("<i", _signed(x, 32))
    if t == "fixed64":
        return struct.pack("<Q", x & ((1 << 64) - 1))
    if t == "sfixed64":
        return struct.pack("<q", _signed(x, 64))
    if t == "float":
        return _f32_bits(float(x))
    if t == "double":
        return struct.pack("<d", float(x))
    if t == "string":
        try:
            raw = x.encode("utf-8")
        except UnicodeEncodeError:
            if f.features["utf8_validation"] == "VERIFY":
                raise ProtoError(f"{f.full_name}: a string that is not UTF-8") from None
            try:
                raw = x.encode("utf-8", "surrogateescape")
            except UnicodeEncodeError:
                raw = None
            if raw is None or raw.decode("utf-8", "surrogateescape") != x:
                raise ProtoError(f"{f.full_name}: a surrogate that stands for no octet") from None
        return _varint(len(raw)) + raw
    if t == "bytes":
        return _varint(len(x)) + bytes(x)
    raise AssertionError(t)


#: What a value is in Python, of the types whose values are no integers.
_HELD_AS = {
    "bool": bool,
    "string": str,
    "bytes": (bytes, bytearray, memoryview),
    "float": (int, float),
    "double": (int, float),
}


def _is_default(f: Field, x) -> bool:
    if f.type == "message":
        return False
    if f.type in ("float", "double"):
        return x == 0 and struct.pack("<d", float(x))[7] & 0x80 == 0  # -0.0 is not the default
    return x == _scalar_default(f.type) if f.type != "enum" else x == 0


def _field(pool: Pool, f: Field, x, out: bytearray, depth: int, det: bool = False) -> None:
    t = f.type
    key = _varint(f.number << 3 | f.wire) if not f.delimited else _varint(f.number << 3 | 3)
    if f.repeated and not isinstance(x, dict if f.map else (list, tuple)):
        raise ProtoError(f"{f.full_name}: {value_shown(x)} is no {'map' if f.map else 'list'}")
    if f.map:
        entry = pool.messages[f.type_name]
        kf, vf = entry.fields[1], entry.fields[2]
        for k in x:
            _hold(pool, kf, k)
        for k, val in sorted(x.items(), key=lambda kv: kv[0]) if det else x.items():
            body = bytearray()  # an entry always carries its key and its value
            _one(pool, kf, k, _varint(1 << 3 | kf.wire), body, depth + 1, det)
            _one(
                pool,
                vf,
                val,
                _varint(2 << 3 | 2) if vf.type == "message" else _varint(2 << 3 | vf.wire),
                body,
                depth + 1,
                det,
            )
            out += _varint(f.number << 3 | 2) + _varint(len(body)) + body
        return
    if f.repeated:
        if f.packed:
            if not x:
                return
            body = b"".join(_scalar_bytes(pool, f, e) for e in x)
            out += _varint(f.number << 3 | 2) + _varint(len(body)) + body
            return
        for e in x:
            _one(pool, f, e, key, out, depth, det)
        return
    if not f.explicit and _is_default(f, x):
        return
    _one(pool, f, x, key, out, depth, det)


def _one(
    pool: Pool, f: Field, x, key: bytes, out: bytearray, depth: int, det: bool = False
) -> None:
    if f.type == "message":
        _hold_message(f, x)
        body = bytearray()
        _write(pool, x, body, depth + 1, det)
        if f.delimited:
            out += key + body + _varint(f.number << 3 | 4)
        else:
            out += key + _varint(len(body)) + body
        return
    out += key + _scalar_bytes(pool, f, x)


__all__ = [
    "Enum",
    "Field",
    "MAX_DEPTH",
    "Message",
    "Pool",
    "ProtoError",
    "Value",
    "decode",
    "encode",
]
