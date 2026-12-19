"""The ASN.1 bridge (IF-11): a contract as an ASN.1 module, and an ASN.1 module back as a contract.

`to_asn1(contract)` writes the module whose types are the contract's: a record is a `SEQUENCE`,
a choice a `CHOICE`, each member tagged `[id]` with its contract ID (so with every component
tagged, X.680 §25.3's automatic tagging does not apply and the IDs are the tags); an integer is
`INTEGER (lo..hi)`, bytes `OCTET STRING (SIZE (min..max))`, text `UTF8String (SIZE (min..max))`, an
enumeration `ENUMERATED { name(number), ... }`, a list `SEQUENCE (SIZE (min..max)) OF`, a boolean
`BOOLEAN`, a reference its type's name. The oracle's value model is the contract's except for an
enumeration, which ASN.1 holds as its number: `to_asn1_value` and `from_asn1_value` map that one
difference, and every ASN.1 rule of the oracle (`bcir.asn1.tool`) encodes the result.

`from_asn1(module, ...)` reads the same subset back -- the ASN.1-authored equivalent of a native
contract (SI-04) -- and refuses, by name, what a contract cannot say: a component without its
own context tag (no ID), `DEFAULT`, an extension marker, an unbounded INTEGER, string or `SEQUENCE
OF`, and any other type.

This module imports the ASN.1 frontend; `document` and `model`, the native path, never do.
"""

from __future__ import annotations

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
    Record,
    Ref,
    Text,
    validate,
)


def module_name(c: Contract) -> str:
    parts = [p for chunk in c.name.split(".") for p in chunk.split("-")]
    return "-".join(p[:1].upper() + p[1:] for p in parts)


def to_asn1(c: Contract) -> str:
    lines = [f"{module_name(c)} DEFINITIONS AUTOMATIC TAGS ::= BEGIN"]
    for name in c.types:
        lines.append(f"{name} ::= {_asn1_type(c.types[name])}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _asn1_type(t) -> str:
    if isinstance(t, Ref):
        return t.name
    if isinstance(t, Int):
        return f"INTEGER ({t.lo}..{t.hi})"
    if isinstance(t, Bool):
        return "BOOLEAN"
    if isinstance(t, Bytes):
        return f"OCTET STRING (SIZE ({t.min}..{t.max}))"
    if isinstance(t, Text):
        return f"UTF8String (SIZE ({t.min}..{t.max}))"
    if isinstance(t, Enum):
        return "ENUMERATED { " + ", ".join(f"{n}({v})" for n, v in t.items) + " }"
    if isinstance(t, List):
        return f"SEQUENCE (SIZE ({t.min}..{t.max})) OF {_asn1_type(t.item)}"
    if isinstance(t, Record):
        members = ", ".join(
            f"{f.name} [{f.id}] {_asn1_type(f.type)}" + (" OPTIONAL" if f.optional else "")
            for f in t.fields
        )
        return "SEQUENCE { " + members + " }"
    if isinstance(t, Choice):
        return (
            "CHOICE { "
            + ", ".join(f"{f.name} [{f.id}] {_asn1_type(f.type)}" for f in t.alternatives)
            + " }"
        )
    raise ContractError(f"no ASN.1 form for {type(t).__name__}")


def to_asn1_value(c: Contract, t, v):
    """A contract value as the ASN.1 oracle holds it: an enumeration item by its number."""
    return _map(c, t, v, lambda e, x: dict(e.items)[x])


def from_asn1_value(c: Contract, t, v):
    """An ASN.1 oracle value as the contract holds it: an enumeration item by its name."""

    def name(e, x):
        for n, num in e.items:
            if num == x:
                return n
        raise ContractError(f"{x} is no item of the enumeration")

    return _map(c, t, v, name)


def _map(c: Contract, t, v, enum):
    t = c.resolve(t)
    if isinstance(t, Enum):
        return enum(t, v)
    if isinstance(t, List):
        return [_map(c, t.item, x, enum) for x in v]
    if isinstance(t, Record):
        return {f.name: _map(c, f.type, v[f.name], enum) for f in t.fields if f.name in v}
    if isinstance(t, Choice):
        alt = next(f for f in t.alternatives if f.name == v[0])
        return (v[0], _map(c, alt.type, v[1], enum))
    return v


def compile_contract(c: Contract):
    """The contract's types compiled by the ASN.1 frontend: `{name: Asn1Type}`."""
    from bcir.frontends.asn1 import compile_module

    return compile_module(to_asn1(c)).types


def from_asn1(types: dict, name: str, revision: int, root: str) -> Contract:
    """A contract read back from compiled ASN.1 types (the bridge's subset, refusing the rest)."""
    from bcir.asn1 import schema
    from bcir.asn1.tags import TagClass

    named = {id(t): n for n, t in types.items()}

    def conv(t, where: str, top: bool = False):
        if isinstance(t, schema.Reference):
            return Ref(t.target_name)
        if not top and id(t) in named:
            return Ref(named[id(t)])
        if isinstance(t, schema.Sequence) or isinstance(t, schema.Choice):
            members = t.components if isinstance(t, schema.Sequence) else t.alternatives
            if getattr(t, "extensible", False):
                raise ContractError(f"{where}: an extension marker: a contract has none")
            out = []
            for comp in members:
                cw = f"{where}.{comp.name}"
                if comp.tag is None or comp.tag_class != TagClass.CONTEXT or comp.tag == 0:
                    raise ContractError(
                        f"{cw}: a component without its own context tag [n], n >= 1, has no ID "
                        "(automatic tags start at 0)"
                    )
                if comp.default is not schema._NO_DEFAULT:
                    raise ContractError(f"{cw}: DEFAULT has no contract form")
                out.append(Field(comp.tag, comp.name, conv(comp.type, cw), bool(comp.optional)))
            return Record(tuple(out)) if isinstance(t, schema.Sequence) else Choice(tuple(out))
        if isinstance(t, schema.SequenceOf):
            lo, hi = _size(t.constraint, where)
            return List(conv(t.element, where + "[]"), lo, hi)
        if isinstance(t, schema.Primitive):
            if t.universal == 1:
                return Bool()
            if t.universal == 2 and t.enumeration is None:
                r = t.constraint
                if (
                    r is None
                    or getattr(r, "lower", None) is None
                    or getattr(r, "upper", None) is None
                ):
                    raise ContractError(
                        f"{where}: an unbounded INTEGER: a contract's integers are bounded"
                    )
                return Int(r.lower, r.upper)
            if t.universal == 10:
                if t.enum_extensible:
                    raise ContractError(f"{where}: an extensible ENUMERATED has no contract form")
                return Enum(tuple(t.enumeration))
            if t.universal in (4, 12):
                lo, hi = _size(t.constraint, where)
                return Bytes(lo, hi) if t.universal == 4 else Text(lo, hi)
        raise ContractError(f"{where}: {getattr(t, 'name', type(t).__name__)} has no contract form")

    out = {n: conv(t, n, top=True) for n, t in types.items()}
    return validate(Contract(name, revision, root, out))


def _size(constraint, where: str) -> tuple:
    inner = getattr(constraint, "inner", None)
    if (
        inner is None
        or getattr(inner, "lower", None) is None
        or getattr(inner, "upper", None) is None
    ):
        raise ContractError(f"{where}: an unbounded size: a contract's sizes are bounded")
    return inner.lower, inner.upper
