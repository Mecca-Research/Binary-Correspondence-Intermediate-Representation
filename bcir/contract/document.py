"""The native BCIR JSON documents: a contract, and a value under one (IF-11, UDSI-1).

Read with `jsontext` and this module alone: no ASN.1 module is imported on this path
(`bcir/tests/test_contract.py` holds that in a fresh interpreter).

**A contract document**::

    {"format": "bcir-contract", "version": 0, "name": "example.counter", "revision": 1,
     "root": "Counter",
     "types": {"Counter": {"kind": "record", "fields": [
                 {"id": 1, "name": "n", "type": {"kind": "integer", "min": "0", "max": "255"}},
                 {"id": 2, "name": "note", "optional": true, "type": {"ref": "Note"}}]},
               "Note": {"kind": "text", "max": 32}},
     "methods": [{"id": 1, "name": "bump", "request": {"ref": "Counter"},
                  "response": {"ref": "Counter"}}]}

A type is `{"kind": K, ...}` for `integer` (`min`, `max`: decimal strings, any size), `boolean`,
`bytes` and `text` (`min`, default 0, and `max`: JSON integers), `enum` (`items`: `name`,
`number`), `list` (`item`, `min`, `max`), `record` (`fields`: `id`, `name`, `type`, `optional`
default false) and `choice` (`alternatives`: `id`, `name`, `type`); or `{"ref": Name}`. Every
member a kind does not define is refused, as is a fraction or an exponent where an integer is
meant: nothing is ignored, rounded or guessed.

**A value document**::

    {"format": "bcir-json", "version": 0, "contract": "example.counter", "revision": 1,
     "digest": "<the contract's digest>", "type": "Counter", "value": {"n": "7"}}

The value is read by its type (schema-known shorthand with one interpretation, the roadmap's
§3.1): an integer as a decimal string (no sign `+`, no leading zero, no `-0`), a boolean as
`true`/`false`, bytes as RFC 4648 §4 base64 with padding (its unused bits zero: one spelling), text
as a string, an enumeration item by name, a list as an array, a record as an object of its present
fields by name (any order read, field order written; an unknown name refused), a choice as an
object of exactly one member, its alternative. `value_text` writes the one spelling every value
digest is taken over. This profile is not X.697 JER, and is never substituted for it.
"""

from __future__ import annotations

import base64
import binascii
import re

from bcir.refusals import read_number

from . import jsontext
from .jsontext import JsonError, Number
from .model import (
    Bool,
    Bytes,
    Choice,
    Contract,
    ContractError,
    Enum,
    Field,
    Int,
    List,
    Method,
    Record,
    Ref,
    Text,
    check,
    contract_digest,
    validate,
)

CONTRACT_FORMAT = "bcir-contract"
VALUE_FORMAT = "bcir-json"
_NAME = re.compile(r"[a-z][a-z0-9-]*(?:\.[a-z][a-z0-9-]*)*")
_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)")
_B64 = re.compile(r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")


def _members(obj, allowed: tuple, required: tuple, where: str) -> dict:
    if not isinstance(obj, dict):
        raise ContractError(f"{where}: an object is expected")
    extra = [k for k in obj if k not in allowed]
    if extra:
        raise ContractError(
            f"{where}: {extra[0]!r} is no member here (allowed: {', '.join(allowed)})"
        )
    missing = [k for k in required if k not in obj]
    if missing:
        raise ContractError(f"{where}: the member {missing[0]!r} is required")
    return obj


def _small(v, where: str, lo: int = 0, hi: int = (1 << 31) - 1) -> int:
    if not isinstance(v, Number) or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)", v.text):
        raise ContractError(f"{where}: an integer literal is expected (no fraction, no exponent)")
    n = read_number(v.text, ContractError, f"{where}: ")
    if not lo <= n <= hi:
        raise ContractError(f"{where}: {n} is outside {lo}..{hi}")
    return n


def _decimal(v, where: str) -> int:
    if not isinstance(v, str) or not _DECIMAL.fullmatch(v) or v == "-0":
        raise ContractError(
            f"{where}: a decimal integer string is expected (no '+', no leading zero, no '-0')"
        )
    return read_number(v, ContractError, f"{where}: ")


def _bool(v, where: str) -> bool:
    if not isinstance(v, bool):
        raise ContractError(f"{where}: true or false is expected")
    return v


# --- contracts ----------------------------------------------------------------------------------


def read_contract(data) -> Contract:
    try:
        doc = jsontext.read(data)
    except JsonError as exc:
        raise ContractError(f"contract: {exc}") from None
    d = _members(doc, ("format", "version", "name", "revision", "root", "types", "methods"),
                 ("format", "version", "name", "revision", "root", "types"), "contract")  # fmt: skip
    if d["format"] != CONTRACT_FORMAT:
        raise ContractError(f"contract: format {d['format']!r} is not {CONTRACT_FORMAT!r}")
    if _small(d["version"], "contract.version") != 0:
        raise ContractError("contract: version 0 is the one this reader reads")
    if not isinstance(d["name"], str) or not _NAME.fullmatch(d["name"]):
        raise ContractError("contract.name: a dotted lower-case name is expected")
    if not isinstance(d["types"], dict):
        raise ContractError("contract.types: an object of types by name is expected")
    types = {name: _type(t, f"types.{name}") for name, t in d["types"].items()}
    methods = []
    for k, m in enumerate(d.get("methods", [])):
        where = f"methods[{k}]"
        m = _members(
            m, ("id", "name", "request", "response"), ("id", "name", "request", "response"), where
        )
        if not isinstance(m["name"], str):
            raise ContractError(f"{where}.name: a string is expected")
        methods.append(Method(_small(m["id"], f"{where}.id", 1), m["name"], _type(m["request"], where + ".request"),
                              _type(m["response"], where + ".response")))  # fmt: skip
    if not isinstance(d["root"], str):
        raise ContractError("contract.root: a type name is expected")
    c = Contract(
        d["name"], _small(d["revision"], "contract.revision"), d["root"], types, tuple(methods)
    )
    return validate(c)


def _type(obj, where: str, depth: int = 0):
    """A type object. Recursion is bounded: `jsontext` refuses nesting past 64, and so does this."""
    if depth > 64:
        raise ContractError(f"{where}: types nested past 64")
    if isinstance(obj, dict) and "ref" in obj:
        _members(obj, ("ref",), ("ref",), where)
        if not isinstance(obj["ref"], str):
            raise ContractError(f"{where}.ref: a type name is expected")
        return Ref(obj["ref"])
    if not isinstance(obj, dict) or "kind" not in obj:
        raise ContractError(f'{where}: a type is {{"kind": ...}} or {{"ref": ...}}')
    kind = obj["kind"]
    if kind == "integer":
        _members(obj, ("kind", "min", "max"), ("kind", "min", "max"), where)
        return Int(_decimal(obj["min"], where + ".min"), _decimal(obj["max"], where + ".max"))
    if kind == "boolean":
        _members(obj, ("kind",), ("kind",), where)
        return Bool()
    if kind in ("bytes", "text"):
        _members(obj, ("kind", "min", "max"), ("kind", "max"), where)
        lo = _small(obj["min"], where + ".min") if "min" in obj else 0
        hi = _small(obj["max"], where + ".max")
        return Bytes(lo, hi) if kind == "bytes" else Text(lo, hi)
    if kind == "enum":
        _members(obj, ("kind", "items"), ("kind", "items"), where)
        if not isinstance(obj["items"], list):
            raise ContractError(f"{where}.items: an array is expected")
        items = []
        for k, it in enumerate(obj["items"]):
            iw = f"{where}.items[{k}]"
            it = _members(it, ("name", "number"), ("name", "number"), iw)
            if not isinstance(it["name"], str):
                raise ContractError(f"{iw}.name: a string is expected")
            items.append((it["name"], _small(it["number"], iw + ".number", -(1 << 31))))
        return Enum(tuple(items))
    if kind == "list":
        _members(obj, ("kind", "item", "min", "max"), ("kind", "item", "max"), where)
        lo = _small(obj["min"], where + ".min") if "min" in obj else 0
        hi = _small(obj["max"], where + ".max")
        return List(_type(obj["item"], where + ".item", depth + 1), lo, hi)
    if kind in ("record", "choice"):
        key = "fields" if kind == "record" else "alternatives"
        _members(obj, ("kind", key), ("kind", key), where)
        if not isinstance(obj[key], list):
            raise ContractError(f"{where}.{key}: an array is expected")
        members = []
        for k, f in enumerate(obj[key]):
            fw = f"{where}.{key}[{k}]"
            allowed = (
                ("id", "name", "type", "optional") if kind == "record" else ("id", "name", "type")
            )
            f = _members(f, allowed, ("id", "name", "type"), fw)
            if not isinstance(f["name"], str):
                raise ContractError(f"{fw}.name: a string is expected")
            opt = _bool(f["optional"], fw + ".optional") if "optional" in f else False
            members.append(
                Field(
                    _small(f["id"], fw + ".id", 1),
                    f["name"],
                    _type(f["type"], fw + ".type", depth + 1),
                    opt,
                )
            )
        return Record(tuple(members)) if kind == "record" else Choice(tuple(members))
    raise ContractError(
        f"{where}: {kind!r} is no kind (integer, boolean, bytes, text, enum, list, record, choice)"
    )


def contract_json(c: Contract) -> dict:
    """The contract document as JSON values, in its one member order."""
    doc = {
        "format": CONTRACT_FORMAT,
        "version": 0,
        "name": c.name,
        "revision": c.revision,
        "root": c.root,
        "types": {name: _type_json(c.types[name]) for name in sorted(c.types)},
    }
    if c.methods:
        doc["methods"] = [
            {
                "id": m.id,
                "name": m.name,
                "request": _type_json(m.request),
                "response": _type_json(m.response),
            }
            for m in sorted(c.methods, key=lambda m: m.id)
        ]
    return doc


def _type_json(t) -> dict:
    if isinstance(t, Ref):
        return {"ref": t.name}
    if isinstance(t, Int):
        return {"kind": "integer", "min": str(t.lo), "max": str(t.hi)}
    if isinstance(t, Bool):
        return {"kind": "boolean"}
    if isinstance(t, (Bytes, Text)):
        return {"kind": "bytes" if isinstance(t, Bytes) else "text", "min": t.min, "max": t.max}
    if isinstance(t, Enum):
        return {"kind": "enum", "items": [{"name": n, "number": v} for n, v in t.items]}
    if isinstance(t, List):
        return {"kind": "list", "item": _type_json(t.item), "min": t.min, "max": t.max}
    if isinstance(t, Record):
        return {"kind": "record", "fields": [
            {"id": f.id, "name": f.name, "type": _type_json(f.type), "optional": f.optional} for f in t.fields]}  # fmt: skip
    if isinstance(t, Choice):
        return {"kind": "choice", "alternatives": [
            {"id": f.id, "name": f.name, "type": _type_json(f.type)} for f in t.alternatives]}  # fmt: skip
    raise ContractError(f"no document form for {type(t).__name__}")


def contract_text(c: Contract) -> str:
    return jsontext.write(contract_json(c))


# --- values --------------------------------------------------------------------------------------


def value_json(c: Contract, t, value):
    """A checked value as JSON values in this profile's one spelling."""
    check(c, t, value)
    return _to_json(c, t, value)


def _to_json(c: Contract, t, v):
    t = c.resolve(t)
    if isinstance(t, Int):
        return str(v)
    if isinstance(t, (Bool, Text, Enum)):
        return v
    if isinstance(t, Bytes):
        return base64.b64encode(v).decode("ascii")
    if isinstance(t, List):
        return [_to_json(c, t.item, x) for x in v]
    if isinstance(t, Record):
        return {f.name: _to_json(c, f.type, v[f.name]) for f in t.fields if f.name in v}
    if isinstance(t, Choice):
        alt = t.named(v[0])
        return {alt.name: _to_json(c, alt.type, v[1])}
    raise ContractError(f"no value form for {type(t).__name__}")


def value_text(c: Contract, t, value) -> str:
    return jsontext.write(value_json(c, t, value))


def from_json(c: Contract, t, j, path: str = "$"):
    """A value read from JSON values by its type, then checked."""
    v = _from_json(c, t, j, path, 0)
    check(c, t, v, path)
    return v


def _from_json(c: Contract, t, j, path: str, depth: int):
    if depth > 64:
        raise ContractError(f"{path}: a value nested past 64")
    t = c.resolve(t)
    if isinstance(t, Int):
        return _decimal(j, path)
    if isinstance(t, Bool):
        return _bool(j, path)
    if isinstance(t, Text):
        if not isinstance(j, str):
            raise ContractError(f"{path}: a string is expected")
        return j
    if isinstance(t, Enum):
        if not isinstance(j, str):
            raise ContractError(f"{path}: an item name is expected")
        return j
    if isinstance(t, Bytes):
        if not isinstance(j, str) or not _B64.fullmatch(j):
            raise ContractError(f"{path}: RFC 4648 base64 with padding is expected")
        try:
            raw = base64.b64decode(j, validate=True)
        except binascii.Error:
            raise ContractError(f"{path}: RFC 4648 base64 with padding is expected") from None
        if base64.b64encode(raw).decode("ascii") != j:
            raise ContractError(
                f"{path}: base64 whose unused bits are not zero (a second spelling)"
            )
        return raw
    if isinstance(t, List):
        if not isinstance(j, list):
            raise ContractError(f"{path}: an array is expected")
        if len(j) > t.max:
            raise ContractError(f"{path}: more than {t.max} items")
        return [_from_json(c, t.item, x, f"{path}[{k}]", depth + 1) for k, x in enumerate(j)]
    if isinstance(t, Record):
        if not isinstance(j, dict):
            raise ContractError(f"{path}: an object is expected")
        by_name = {f.name: f for f in t.fields}
        out = {}
        for name, x in j.items():
            if name not in by_name:
                raise ContractError(f"{path}: {name!r} is no field of the record")
            out[name] = _from_json(c, by_name[name].type, x, f"{path}.{name}", depth + 1)
        return {f.name: out[f.name] for f in t.fields if f.name in out}
    if isinstance(t, Choice):
        if not isinstance(j, dict) or len(j) != 1:
            raise ContractError(f"{path}: a choice is an object of exactly one member")
        ((name, x),) = j.items()
        alt = t.named(name)
        if alt is None:
            raise ContractError(f"{path}: {name!r} is no alternative of the choice")
        return (name, _from_json(c, alt.type, x, f"{path}.{name}", depth + 1))
    raise ContractError(f"{path}: no value form for {type(t).__name__}")


def write_value(c: Contract, value, type_name: str | None = None) -> str:
    name = type_name or c.root
    return jsontext.write({
        "format": VALUE_FORMAT, "version": 0, "contract": c.name, "revision": c.revision,
        "digest": contract_digest(c), "type": name, "value": value_json(c, c.types[name], value),
    })  # fmt: skip


def read_value(c: Contract, data):
    """A value document read under contract `c`: refused unless it names `c` by name, revision
    and digest (a matching name alone is no identity)."""
    try:
        doc = jsontext.read(data)
    except JsonError as exc:
        raise ContractError(f"value: {exc}") from None
    keys = ("format", "version", "contract", "revision", "digest", "type", "value")
    d = _members(doc, keys, keys, "value document")
    if d["format"] != VALUE_FORMAT or _small(d["version"], "value.version") != 0:
        raise ContractError(f"value: format {d['format']!r} version 0 is what this reader reads")
    if d["contract"] != c.name or _small(d["revision"], "value.revision") != c.revision:
        raise ContractError(
            f"value: written for {d['contract']} revision {d['revision']}, not this contract"
        )
    if d["digest"] != contract_digest(c):
        raise ContractError(
            "value: the contract digest differs: the same name and revision, another contract"
        )
    if d["type"] not in c.types:
        raise ContractError(f"value: {d['type']!r} is no type of the contract")
    return d["type"], from_json(c, c.types[d["type"]], d["value"])
