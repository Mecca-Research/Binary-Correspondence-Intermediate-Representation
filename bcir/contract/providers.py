"""The providers a contract is encoded through (IF-11, UDSI-1; the roadmap's §3.2 mapping ledger).

A provider maps a contract to its own format and reports, per type path, what the mapping is:
**exact** (the format holds exactly the contract's values), **validated** (the format holds more,
so a decode is checked against the contract) or **unsupported** (with the reason). A contract
with an unsupported path is refused by that provider as a whole, by name, never encoded in part.
Every encode checks the value first; every decode checks what it read (`model.check`).

* `BcirJson` -- the native text projection (`document`).
* `Asn1(rule)` -- the ASN.1 rules of the oracle, through the bridge: `der`, `cjer`, `uper`,
  `aper`, `coer`, `cxer`.
* `Xdr` -- RFC 4506 through `bcir.formats.xdr`: integers in the 32- or 64-bit type that holds the
  range, text as a UTF-8 string of at most four octets a character, an optional field as optional
  data, a choice as a union switching on the alternative's ID, a list as a counted or fixed array;
  an empty record (XDR has no empty struct) and a choice that contains itself (XDR embeds a union's
  arms) unsupported.
* `Protobuf` -- proto2 through `bcir.formats.protobuf`: a record as a message whose field numbers
  are the IDs (`required` and `optional` as the contract says), a choice as a message holding one
  `oneof`, a list as a repeated field (a wrapper message where a repeated field cannot go), an
  integer as `int64` or `uint64`, an enumeration closed; IDs Protocol Buffers cannot number
  (past 2**29-1, or 19000..19999) unsupported. A root that is no record or choice is wrapped in a
  message with one field, `value = 1`.
"""

from __future__ import annotations

from . import asn1_bridge, document
from .model import (
    Bool,
    Bytes,
    Choice,
    Contract,
    ContractError,
    Enum,
    Int,
    List,
    Record,
    Ref,
    Text,
    check,
    contract_digest,
)

EXACT, VALIDATED = "exact", "validated"


class Unsupported(ContractError):
    """A contract a provider cannot map, with the path and the reason."""


def _named(c: Contract, type_name: str | None):
    name = type_name or c.root
    if name not in c.types:
        raise ContractError(f"{name!r} is no type of contract {c.name}")
    return name, c.types[name]


class BcirJson:
    name = "bcir-json"

    def ledger(self, c: Contract) -> dict:
        return {n: EXACT for n in c.types}

    def encode(self, c: Contract, value, type_name: str | None = None) -> bytes:
        name, _ = _named(c, type_name)
        return document.write_value(c, value, name).encode("utf-8")

    def decode(self, c: Contract, data: bytes, type_name: str | None = None):
        name, _ = _named(c, type_name)
        got, value = document.read_value(c, data)
        if got != name:
            raise ContractError(f"a value of {got}, not of {name}")
        return value


class Asn1:
    RULES = ("der", "cjer", "uper", "aper", "coer", "cxer")

    def __init__(self, rule: str):
        if rule not in self.RULES:
            raise ContractError(f"ASN.1 rule {rule!r} is none of {', '.join(self.RULES)}")
        self.rule = rule
        self.name = f"asn1-{rule}"
        self._cache: dict = {}

    def _types(self, c: Contract):
        key = contract_digest(c)
        if key not in self._cache:
            self._cache[key] = asn1_bridge.compile_contract(c)
        return self._cache[key]

    def ledger(self, c: Contract) -> dict:
        self._types(c)
        return {n: EXACT for n in c.types}

    def encode(self, c: Contract, value, type_name: str | None = None) -> bytes:
        from bcir.asn1 import tool

        name, t = _named(c, type_name)
        check(c, t, value)
        kind, raw = self._types(c)[name], asn1_bridge.to_asn1_value(c, t, value)
        return tool.encode(kind, raw, self.rule, name)

    def decode(self, c: Contract, data: bytes, type_name: str | None = None):
        from bcir.asn1 import tool
        from bcir.asn1.codec import Asn1Error

        name, t = _named(c, type_name)
        try:
            raw = tool.decode(self._types(c)[name], data, self.rule, name)
        except Asn1Error as exc:
            raise ContractError(f"{self.name}: {exc}") from None
        value = asn1_bridge.from_asn1_value(c, t, raw)
        check(c, t, value)
        return value


# --- XDR -----------------------------------------------------------------------------------------


def _ident(name: str) -> str:
    """A member name as XDR and Protocol Buffers spell identifiers ('-' becomes '_')."""
    return name.replace("-", "_")


def _distinct(names, path: str, fmt: str) -> None:
    idents = [_ident(n) for n in names]
    if len(set(idents)) != len(idents):
        raise Unsupported(f"{fmt}: {path}: two member names meet as one identifier")


class Xdr:
    name = "xdr"

    def __init__(self):
        self._cache: dict = {}

    def _plan(self, c: Contract):
        key = contract_digest(c)
        if key in self._cache:
            return self._cache[key]
        from bcir.formats import xdr

        p = _XdrPlan(c)
        text = p.text()
        try:
            schema = xdr.parse(text)
        except xdr.XdrError as exc:
            raise Unsupported(f"xdr: the mapped schema is refused: {exc}") from None
        plan = (p, schema)
        self._cache[key] = plan
        return plan

    def ledger(self, c: Contract) -> dict:
        p, _ = self._plan(c)
        return dict(p.ledger)

    def encode(self, c: Contract, value, type_name: str | None = None) -> bytes:
        from bcir.formats import xdr

        name, t = _named(c, type_name)
        check(c, t, value)
        p, schema = self._plan(c)
        return xdr.encode(schema, xdr.Ref(p.names[name]), p.to_xdr(Ref(name), value))

    def decode(self, c: Contract, data: bytes, type_name: str | None = None):
        from bcir.formats import xdr

        name, t = _named(c, type_name)
        p, schema = self._plan(c)
        try:
            raw = xdr.decode(schema, xdr.Ref(p.names[name]), data)
        except xdr.XdrError as exc:
            raise ContractError(f"xdr: {exc}") from None
        value = p.from_xdr(Ref(name), raw)
        check(c, t, value)
        return value


class _XdrPlan:
    def __init__(self, c: Contract):
        self.c = c
        self.ledger: dict = {}
        self.names = {n: "T_" + _ident(n) for n in c.types}
        self.defs: list = []
        self.enum_ids: dict = {}  # (enum type path) -> {item name: xdr identifier}
        self.counter = 0

    def text(self) -> str:
        for n, t in self.c.types.items():
            self.defs.append(self.typedef(self.names[n], t, n))
        return "\n".join(self.defs) + "\n"

    def fresh(self, base: str) -> str:
        self.counter += 1
        return f"{base}_{self.counter}"

    def mark(self, path: str, status: str):
        if self.ledger.get(path, EXACT) == EXACT or status.startswith("unsupported"):
            self.ledger[path] = status
        if status.startswith("unsupported"):
            raise Unsupported(f"xdr: {path}: {status}")

    def typedef(self, xname: str, t, path: str) -> str:
        if isinstance(t, Record):
            return f"struct {xname} {{ {self.members(t, path)} }};"
        if isinstance(t, Choice):
            return f"union {xname} {self.union_body(t, path)};"
        if isinstance(t, Enum):
            return f"enum {xname} {self.enum_body(t, path, xname)};"
        return "typedef " + self.decl(t, xname, path) + ";"

    def members(self, t: Record, path: str) -> str:
        if not t.fields:
            self.mark(path, "unsupported: XDR has no empty struct")
        _distinct([f.name for f in t.fields], path, "xdr")
        out = []
        for f in t.fields:
            name = _ident(f.name)
            if f.optional:
                ts = self.spec(f.type, f"{path}.{f.name}")
                out.append(f"{ts} *{name};")
            else:
                out.append(self.decl(f.type, name, f"{path}.{f.name}") + ";")
        return " ".join(out)

    def union_body(self, t: Choice, path: str) -> str:
        _distinct([f.name for f in t.alternatives], path, "xdr")
        arms = " ".join(
            f"case {f.id}: {self.decl(f.type, _ident(f.name), f'{path}.{f.name}')};"
            for f in t.alternatives
        )
        return f"switch (int which) {{ {arms} }}"

    def enum_body(self, t: Enum, path: str, base: str) -> str:
        ids = {n: f"{base}_{_ident(n)}" for n, _ in t.items}
        self.enum_ids[path] = ids
        return "{ " + ", ".join(f"{ids[n]} = {v}" for n, v in t.items) + " }"

    def spec(self, t, path: str) -> str:
        """A type specifier (no array or optional decoration): named or inline."""
        if isinstance(t, Ref):
            return self.names[t.name]
        if isinstance(t, (List, Bytes, Text)):
            name = self.fresh("A")
            self.defs.append("typedef " + self.decl(t, name, path) + ";")
            return name
        if isinstance(t, Record):
            name = self.fresh("S")
            self.defs.append(f"struct {name} {{ {self.members(t, path)} }};")
            return name
        if isinstance(t, Choice):
            name = self.fresh("U")
            self.defs.append(f"union {name} {self.union_body(t, path)};")
            return name
        if isinstance(t, Enum):
            name = self.fresh("E")
            self.defs.append(f"enum {name} {self.enum_body(t, path, name)};")
            return name
        if isinstance(t, Bool):
            return "bool"
        if isinstance(t, Int):
            return self.int_spec(t, path)
        raise Unsupported(f"xdr: {path}: no mapping for {type(t).__name__}")

    def int_spec(self, t: Int, path: str) -> str:
        for name, lo, hi in (
            ("unsigned int", 0, (1 << 32) - 1),
            ("int", -(1 << 31), (1 << 31) - 1),
            ("unsigned hyper", 0, (1 << 64) - 1),
            ("hyper", -(1 << 63), (1 << 63) - 1),
        ):
            if lo <= t.lo and t.hi <= hi:
                self.mark(path, EXACT if (t.lo, t.hi) == (lo, hi) else VALIDATED)
                return name
        self.mark(path, "unsupported: no XDR integer holds the range")
        return ""

    def decl(self, t, name: str, path: str) -> str:
        if isinstance(t, Bytes):
            if t.min == t.max:
                return f"opaque {name}[{t.max}]"
            if t.min:
                self.mark(path, VALIDATED)
            return f"opaque {name}<{t.max}>"
        if isinstance(t, Text):
            self.mark(path, VALIDATED)  # characters as UTF-8 octets: at most four each
            return f"string {name}<{4 * t.max}>"
        if isinstance(t, List):
            item = self.spec(t.item, path + "[]")
            if t.min == t.max:
                return f"{item} {name}[{t.max}]"
            if t.min:
                self.mark(path, VALIDATED)
            return f"{item} {name}<{t.max}>"
        return f"{self.spec(t, path)} {name}"

    # values
    def to_xdr(self, t, v, path: str = ""):
        c = self.c
        while isinstance(t, Ref):  # an alias's path is the type that holds the definition
            path = t.name
            t = c.types[t.name]
        if isinstance(t, Text):
            return v.encode("utf-8")
        if isinstance(t, Enum):
            return self.enum_ids[path][v]
        if isinstance(t, List):
            return [self.to_xdr(t.item, x, path + "[]") for x in v]
        if isinstance(t, Record):
            out = {}
            for f in t.fields:
                fp = f"{path}.{f.name}"
                if f.name in v:
                    out[_ident(f.name)] = self.to_xdr(f.type, v[f.name], fp)
                else:
                    out[_ident(f.name)] = None
            return out
        if isinstance(t, Choice):
            alt = next(f for f in t.alternatives if f.name == v[0])
            return (alt.id, self.to_xdr(alt.type, v[1], f"{path}.{alt.name}"))
        return v

    def from_xdr(self, t, v, path: str = ""):
        c = self.c
        while isinstance(t, Ref):  # an alias's path is the type that holds the definition
            path = t.name
            t = c.types[t.name]
        if isinstance(t, Text):
            try:
                return v.decode("utf-8")
            except UnicodeDecodeError:
                raise ContractError(f"xdr: {path}: text that is not UTF-8") from None
        if isinstance(t, Enum):
            back = {x: n for n, x in self.enum_ids[path].items()}
            return back[v]
        if isinstance(t, List):
            return [self.from_xdr(t.item, x, path + "[]") for x in v]
        if isinstance(t, Record):
            out = {}
            for f in t.fields:
                x = v[_ident(f.name)]
                if x is not None or not f.optional:
                    out[f.name] = self.from_xdr(f.type, x, f"{path}.{f.name}")
            return out
        if isinstance(t, Choice):
            alt = next(f for f in t.alternatives if f.id == v[0])
            return (alt.name, self.from_xdr(alt.type, v[1], f"{path}.{alt.name}"))
        return v


# --- Protocol Buffers ---------------------------------------------------------------------------------


class Protobuf:
    name = "protobuf"

    def __init__(self):
        self._cache: dict = {}

    def _plan(self, c: Contract):
        key = contract_digest(c)
        if key in self._cache:
            return self._cache[key]
        from bcir.formats import protobuf as P

        p = _ProtoPlan(c)
        text = p.text()
        try:
            pool = P.Pool().add("contract.proto", text)
        except P.ProtoError as exc:
            raise Unsupported(f"protobuf: the mapped schema is refused: {exc}") from None
        self._cache[key] = (p, pool)
        return p, pool

    def ledger(self, c: Contract) -> dict:
        p, _ = self._plan(c)
        return dict(p.ledger)

    def encode(self, c: Contract, value, type_name: str | None = None) -> bytes:
        from bcir.formats import protobuf as P

        name, t = _named(c, type_name)
        check(c, t, value)
        p, pool = self._plan(c)
        return P.encode(pool, p.to_proto(pool, name, value))

    def decode(self, c: Contract, data: bytes, type_name: str | None = None):
        from bcir.formats import protobuf as P

        name, t = _named(c, type_name)
        p, pool = self._plan(c)
        try:
            raw = P.decode(pool, p.full(p.messages[name]), data)
        except P.ProtoError as exc:
            raise ContractError(f"protobuf: {exc}") from None
        value = p.from_proto(name, raw)
        check(c, t, value)
        return value


class _ProtoPlan:
    """Every named type becomes a message (a record or choice as itself, anything else wrapped
    with `value = 1`); inline records, choices and lists of lists get messages of their own."""

    PACKAGE = "bcir.contract"

    def __init__(self, c: Contract):
        self.c = c
        self.ledger: dict = {}
        self.messages = {n: "M_" + n.replace("-", "_") for n in c.types}
        self.defs: list = []
        self.counter = 0
        self.inline: dict = {}  # id(type) -> message name

    def full(self, m: str) -> str:
        return f"{self.PACKAGE}.{m}"

    def mark(self, path: str, status: str):
        if self.ledger.get(path, EXACT) == EXACT or status.startswith("unsupported"):
            self.ledger[path] = status
        if status.startswith("unsupported"):
            raise Unsupported(f"protobuf: {path}: {status}")

    def text(self) -> str:
        for n, t in self.c.types.items():
            self.message(self.messages[n], t, n, wrap=not isinstance(t, (Record, Choice)))
        return f'syntax = "proto2";\npackage {self.PACKAGE};\n' + "\n".join(self.defs) + "\n"

    def number(self, n: int, path: str) -> int:
        if not 1 <= n <= (1 << 29) - 1 or 19000 <= n <= 19999:
            self.mark(path, f"unsupported: Protocol Buffers numbers no field {n}")
        return n

    def message(self, name: str, t, path: str, wrap: bool = False):
        body = []
        if wrap:
            body.append(self.field("required", t, "value", 1, path))
        elif isinstance(t, Record):
            _distinct([f.name for f in t.fields], path, "protobuf")
            for f in t.fields:
                label = "optional" if f.optional else "required"
                body.append(
                    self.field(
                        label,
                        f.type,
                        _ident(f.name),
                        self.number(f.id, f"{path}.{f.name}"),
                        f"{path}.{f.name}",
                    )
                )
        elif isinstance(t, Choice):
            self.mark(path, VALIDATED)  # exactly one alternative: a oneof may hold none
            _distinct([f.name for f in t.alternatives], path, "protobuf")
            arms = " ".join(self.field("", f.type, _ident(f.name), self.number(f.id, f"{path}.{f.name}"), f"{path}.{f.name}", in_oneof=True)
                            for f in t.alternatives)  # fmt: skip
            body.append(f"oneof alternative {{ {arms} }}")
        self.defs.append(f"message {name} {{ {' '.join(body)} }}")

    def field(
        self, label: str, t, name: str, number: int, path: str, in_oneof: bool = False
    ) -> str:
        r = self.c.resolve(t)
        if isinstance(r, List):
            item = self.scalar_or_message(r.item, path + "[]", need_message=False, in_repeated=True)
            if in_oneof or label == "optional":
                # a oneof holds no repeated field, and a repeated field has no presence: wrap it
                return f"{label + ' ' if label else ''}{self.wrapper(t, path)} {name} = {number};"
            self.mark(path, VALIDATED)  # a repeated field holds any count
            return f"repeated {item} {name} = {number};"
        ts = self.scalar_or_message(t, path, need_message=False)
        return f"{label + ' ' if label else ''}{ts} {name} = {number};"

    def wrapper(self, t, path: str) -> str:
        key = ("wrap", id(t))
        if key not in self.inline:
            self.counter += 1
            name = f"W_{self.counter}"
            self.inline[key] = name
            self.defs.append(f"message {name} {{ {self.field('', t, 'value', 1, path)} }}")
        return self.inline[key]

    def scalar_or_message(self, t, path: str, need_message: bool, in_repeated: bool = False) -> str:
        if isinstance(t, Ref):
            target = self.c.types[t.name]
            if isinstance(target, (Record, Choice)) or (in_repeated and isinstance(target, List)):
                return self.messages[t.name]
            return self.scalar_or_message(target, path, need_message, in_repeated)
        if isinstance(t, (Record, Choice)):
            key = ("inline", id(t))
            if key not in self.inline:
                self.counter += 1
                self.inline[key] = f"N_{self.counter}"
                self.message(self.inline[key], t, path)
            return self.inline[key]
        if isinstance(t, List):  # a list inside a list: a message holding the inner list
            key = ("list", id(t))
            if key not in self.inline:
                self.counter += 1
                self.inline[key] = f"L_{self.counter}"
                self.message(self.inline[key], t, path, wrap=True)
            return self.inline[key]
        if isinstance(t, Enum):
            key = ("enum", id(t))
            if key not in self.inline:
                self.counter += 1
                name = f"E_{self.counter}"
                self.inline[key] = name
                self.defs.append(
                    f"enum {name} {{ "
                    + " ".join(f"{name}_{_ident(n)} = {v};" for n, v in t.items)
                    + " }"
                )
            return self.inline[key]
        if isinstance(t, Bool):
            return "bool"
        if isinstance(t, Bytes):
            self.mark(path, VALIDATED)  # bytes of any length
            return "bytes"
        if isinstance(t, Text):
            self.mark(path, VALIDATED)
            return "string"
        if isinstance(t, Int):
            for name, lo, hi in (
                ("uint64", 0, (1 << 64) - 1),
                ("int64", -(1 << 63), (1 << 63) - 1),
            ):
                if lo <= t.lo and t.hi <= hi:
                    self.mark(path, EXACT if (t.lo, t.hi) == (lo, hi) else VALIDATED)
                    return name
            self.mark(path, "unsupported: no 64-bit integer holds the range")
        raise Unsupported(f"protobuf: {path}: no mapping for {type(t).__name__}")

    # values
    def to_proto(self, pool, name: str, value):
        from bcir.formats import protobuf as P

        msg = pool.message(self.full(self.messages[name]))
        t = self.c.types[name]
        if not isinstance(t, (Record, Choice)):
            return self._msg(pool, msg, self._wrap_record(t), {"value": value})
        return self._msg(pool, msg, t, value)

    def _wrap_record(self, t):
        from .model import Field

        return Record((Field(1, "value", t),))

    def _msg(self, pool, msg, t, v):
        from bcir.formats import protobuf as P

        out = P.Value(msg)
        t = self.c.resolve(t)
        if isinstance(t, Choice):
            alt = next(f for f in t.alternatives if f.name == v[0])
            f = msg.by_name[_ident(alt.name)]
            out.set(f, self._field_value(pool, f, alt.type, v[1]))
            return out
        for fdef in t.fields:
            if fdef.name in v:
                f = msg.by_name[_ident(fdef.name)]
                out.fields[f.number] = self._field_value(pool, f, fdef.type, v[fdef.name])
                if f.oneof is not None:
                    out._cases[f.oneof] = f.number
        return out

    def _field_value(self, pool, f, t, v):
        r = self.c.resolve(t)
        if f.repeated:
            return [self._scalar(pool, f, r.item, x) for x in v]
        if isinstance(r, List) and f.type == "message":  # a wrapped list
            wmsg = pool.message(f.type_name)
            return self._msg(pool, wmsg, self._wrap_record(r), {"value": v})
        return self._scalar(pool, f, t, v)

    def _scalar(self, pool, f, t, v):
        r = self.c.resolve(t)
        if isinstance(r, (Record, Choice)):
            return self._msg(pool, pool.message(f.type_name), r, v)
        if isinstance(r, List):
            return self._msg(pool, pool.message(f.type_name), self._wrap_record(r), {"value": v})
        if isinstance(r, Enum):
            return dict(r.items)[v]
        return v

    def from_proto(self, name: str, raw):
        t = self.c.types[name]
        if not isinstance(t, (Record, Choice)):
            return self._unmsg(self._wrap_record(t), raw)["value"]
        return self._unmsg(t, raw)

    def _unmsg(self, t, raw):
        t = self.c.resolve(t)
        msg = raw.type
        if isinstance(t, Choice):
            present = [
                f for f in t.alternatives if msg.by_name[_ident(f.name)].number in raw.fields
            ]
            if len(present) != 1:
                raise ContractError(
                    "protobuf: a choice holds exactly one alternative, and this holds none"
                )
            alt = present[0]
            f = msg.by_name[_ident(alt.name)]
            return (alt.name, self._unfield(f, alt.type, raw.fields[f.number]))
        if raw.unknown:
            raise ContractError("protobuf: fields the contract does not declare")
        out = {}
        for fdef in t.fields:
            f = msg.by_name[_ident(fdef.name)]
            if f.number in raw.fields:
                out[fdef.name] = self._unfield(f, fdef.type, raw.fields[f.number])
            elif f.repeated:
                out[fdef.name] = []
        return out

    def _unfield(self, f, t, x):
        r = self.c.resolve(t)
        if f.repeated:
            return [self._unscalar(r.item, e) for e in x]
        if isinstance(r, List):
            return self._unmsg(self._wrap_record(r), x)["value"]
        return self._unscalar(t, x)

    def _unscalar(self, t, x):
        r = self.c.resolve(t)
        if isinstance(r, (Record, Choice)):
            return self._unmsg(r, x)
        if isinstance(r, List):
            return self._unmsg(self._wrap_record(r), x)["value"]
        if isinstance(r, Enum):
            back = {num: n for n, num in r.items}
            if x not in back:
                raise ContractError(f"protobuf: {x} is no item of the enumeration")
            return back[x]
        return x


def all_providers() -> list:
    return [BcirJson(), Asn1("der"), Asn1("cjer"), Asn1("uper"), Asn1("coer"), Xdr(), Protobuf()]
