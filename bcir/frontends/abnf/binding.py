"""ABNF-5 and ABNF-6: typed bindings from ABNF matches to ASN.1 values, and `ABNFBindingV1`.

ASN.1 defines the information and the values it permits; ABNF defines a permissible message
syntax; a binding is the correspondence between the two, kept beside the grammar and never
inside it. A message is accepted only when every independent check holds, and a binding adds
exactly one to the grammar's: V_grammar (ABNF-3 recognizes the input, with one derivation), then
V_type (IF-3's constraint checker, `bcir.asn1.admit`, admits the value the captures build).
`READ 99999 999` satisfies `request-id = 1*5DIGIT` and is still refused, by
`INTEGER (0..65535)`.

**ABNFBindingV1** is a versioned JSON sidecar (proposed here, not a standard):

    {"format": "bcir.abnf.binding/1",
     "grammar": {"sha256": "<the grammar text's SHA-256>", "root": "request",
                 "encoding": "octet"},
     "asn1": {"type": "Request"},
     "bind": {"requestId": {"rule": "request-id", "as": "integer"},
              "channel":   {"rule": "channel",    "as": "integer"}},
     "emit": [{"text": "READ "}, {"field": "requestId"}, {"text": " "},
              {"field": "channel"}, {"text": "\\r\\n"}]}

`compile_binding` checks it once against the grammar and the ASN.1 type and returns a
`Descriptor`, a frozen plan; the descriptor, not the JSON, is what executes. Compilation refuses,
by name: an unknown key or format, a grammar whose digest is not the pinned one, a bound rule the
root cannot reach, a rule bound twice in one scope, a mandatory component left unbound, a
component the type does not have, and a conversion the component's type cannot hold.

Conversions (`as`): `integer` (an optional `-` and ASCII digits, as the grammar matched them),
`text` (a character string: the octets as ASCII, or UTF-8 for UTF8String), `octets` (OCTET
STRING), `boolean` and `enumerated` (a table from matched text to value, compared exactly or,
with `"case": "insensitive"`, ASCII-case-insensitively), `present` (a BOOLEAN that says whether
the rule matched), `sequence` (a nested binding over the rule's match) and `list` (SEQUENCE OF:
every match of the rule, in order, each converted by `of`).

A capture is the outermost match of its rule inside the match that scopes it: a scalar field
takes exactly one, `list` takes every one, and an absent OPTIONAL or DEFAULT component is left
out. `emit` is the formatting profile (ABNF text emission needs one explicitly): text literals and
fields, a list's items joined by its `separator`. `Descriptor.encode` refuses a value the checker
does not admit, and refuses its own output unless the grammar reads it back to the same value.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from bcir.asn1 import admit, schema
from bcir.gen.lexer import Status
from bcir.refusals import Refusal, read_number

from . import grammar as G
from . import recognize as RC

FORMAT = "bcir.abnf.binding/1"
#: Bounds on a sidecar: fields across every scope, nesting depth, emit items, table entries.
MAX_FIELDS = 256
MAX_DEPTH = 8
MAX_EMIT = 512
MAX_TABLE = 256

_STRING_UNIVERSALS = frozenset({12, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30})
_ASCII_ONLY = frozenset({18, 19, 22, 26})  # Numeric, Printable, IA5, Visible
_CONVERSIONS = ("integer", "text", "octets", "boolean", "enumerated", "present", "sequence", "list")


class BindingError(Refusal, ValueError):
    """A sidecar refused at compile time, or a value refused by `encode`."""


@dataclass(frozen=True)
class Field:
    name: str
    rule: str
    conv: str
    kind: object  # the component's ASN.1 type, resolved
    optional: bool
    table: tuple = ()  # (text, value) pairs for boolean/enumerated
    insensitive: bool = False
    nested: tuple = ()  # Field plans of a `sequence`, or the one `of` plan of a `list`
    emit: tuple = ()  # the nested scope's emit plan
    separator: bytes = b""


@dataclass(frozen=True)
class Outcome:
    """A binding's verdict: `accepted` with the value, or the check that failed first --
    `grammar` (V_grammar: SYNTAX, LIMIT), `ambiguous` (one input, several derivations, so several
    captures), `capture` (the match does not supply what the binding asks), `type` (V_type: the
    checker's violations)."""

    verdict: str
    value: object = None
    detail: tuple = ()
    status: Status | None = None
    offset: int = 0

    @property
    def accepted(self) -> bool:
        return self.verdict == "accepted"


def _canonical(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _keys(where: str, obj, allowed: set, required: set = frozenset()) -> None:
    if not isinstance(obj, dict):
        raise BindingError(f"{where}: an object, not {type(obj).__name__}")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise BindingError(f"{where}: unknown key {unknown[0]!r}")
    missing = sorted(set(required) - set(obj))
    if missing:
        raise BindingError(f"{where}: no {missing[0]!r}")


def _kind_name(kind) -> str:
    return getattr(kind, "name", type(kind).__name__)


class _Compiler:
    def __init__(self, g: G.Grammar, compiled: RC.Compiled):
        self.g = g
        self.c = compiled
        self.count = 0

    def reach(self, rule: str) -> set:
        return set(self.g.closure([rule]))

    def scope(self, where: str, kind, bind: dict, scope_rule: str, depth: int, emit) -> tuple:
        if depth > MAX_DEPTH:
            raise BindingError(f"{where}: bindings nest past {MAX_DEPTH} levels")
        kind = schema.resolve(kind)
        if not isinstance(kind, (schema.Sequence, schema.Set)):
            raise BindingError(
                f"{where}: a binding scope is a SEQUENCE or SET, not {_kind_name(kind)}"
            )
        if not isinstance(bind, dict):
            raise BindingError(f"{where}: bind is an object of fields")
        comps = {c.name: c for c in schema.flat_components(kind.components)}
        reachable = self.reach(scope_rule)
        fields = []
        rules_used: dict = {}
        for name, spec in bind.items():
            self.count += 1
            if self.count > MAX_FIELDS:
                raise BindingError(f"a binding past {MAX_FIELDS} fields")
            if name not in comps:
                raise BindingError(f"{where}: {_kind_name(kind)} has no component {name!r}")
            comp = comps[name]
            field = self.field(f"{where}.{name}", name, comp, spec, reachable, depth)
            if field.rule in rules_used:
                raise BindingError(
                    f"{where}: rule {field.rule} is bound twice ({rules_used[field.rule]} and "
                    f"{name}); one match cannot be two components"
                )
            rules_used[field.rule] = name
            fields.append(field)
        for name, comp in comps.items():
            if (
                name not in bind
                and not schema.may_be_absent(comp)
                and comp.default is schema._NO_DEFAULT
            ):
                raise BindingError(
                    f"{where}: the mandatory component {name!r} of {_kind_name(kind)} is unbound"
                )
        return tuple(fields), self.emit_plan(where, emit, {f.name: f for f in fields})

    def field(self, where, name, comp, spec, reachable, depth) -> Field:
        _keys(
            where,
            spec,
            {"rule", "as", "values", "case", "bind", "of", "emit", "separator"},
            {"rule", "as"},
        )
        rule = spec["rule"]
        if not isinstance(rule, str) or rule.lower() not in reachable:
            raise BindingError(
                f"{where}: rule {rule!r} is not reachable from the rule that scopes it"
            )
        rule = rule.lower()
        conv = spec["as"]
        if conv not in _CONVERSIONS:
            raise BindingError(f"{where}: no conversion {conv!r}; one of {', '.join(_CONVERSIONS)}")
        kind = schema.resolve(comp.type)
        optional = comp.optional or comp.default is not schema._NO_DEFAULT
        universal = getattr(kind, "universal", None)
        insensitive = spec.get("case", "exact") == "insensitive"
        if spec.get("case", "exact") not in ("exact", "insensitive"):
            raise BindingError(f"{where}: case is 'exact' or 'insensitive'")

        def need(ok: bool, what: str):
            if not ok:
                raise BindingError(f"{where}: `{conv}` cannot hold {what} ({_kind_name(kind)})")

        if conv == "integer":
            need(universal == 2, "a value that is not an INTEGER")
        elif conv == "text":
            need(universal in _STRING_UNIVERSALS, "a value that is not a character string")
        elif conv == "octets":
            need(universal == 4, "a value that is not an OCTET STRING")
        elif conv in ("boolean", "present"):
            need(universal == 1, "a value that is not a BOOLEAN")
        elif conv == "enumerated":
            need(
                universal == 10 and getattr(kind, "enumeration", None),
                "a value that is not an ENUMERATED",
            )
        table = ()
        if conv in ("boolean", "enumerated"):
            values = spec.get("values")
            if not isinstance(values, dict) or not values or len(values) > MAX_TABLE:
                raise BindingError(
                    f"{where}: `{conv}` needs a values table of 1 to {MAX_TABLE} entries"
                )
            names = dict(kind.enum_items()) if conv == "enumerated" else {}
            rows = []
            for text, value in values.items():
                if conv == "boolean" and not isinstance(value, bool):
                    raise BindingError(f"{where}: {text!r} maps to {value!r}, not a boolean")
                if conv == "enumerated" and value not in names:
                    raise BindingError(
                        f"{where}: {value!r} is not an identifier of the enumeration"
                    )
                rows.append((text.encode("ascii"), names[value] if conv == "enumerated" else value))
            seen = {(t.lower() if insensitive else t) for t, _ in rows}
            if len(seen) != len(rows):
                raise BindingError(
                    f"{where}: two texts of the table are one under case {spec.get('case')!r}"
                )
            table = tuple(rows)
        nested: tuple = ()
        emit: tuple = ()
        if conv == "sequence":
            nested, emit = self.scope(
                where, kind, spec.get("bind", {}), rule, depth + 1, spec.get("emit")
            )
        separator = b""
        if conv == "list":
            need(
                isinstance(kind, (schema.SequenceOf, schema.SetOf)),
                "a value that is not a SEQUENCE OF",
            )
            of = spec.get("of")
            _keys(f"{where}.of", of, {"as", "values", "case", "bind", "emit"}, {"as"})
            item = schema.Component(name="item", type=kind.element)
            inner = self.field(
                f"{where}.of",
                "item",
                item,
                {"rule": rule, **of},
                self.reach(rule) | {rule},
                depth + 1,
            )
            nested = (inner,)
            separator = spec.get("separator", "").encode("ascii")
        return Field(name, rule, conv, kind, optional, table, insensitive, nested, emit, separator)

    def emit_plan(self, where: str, emit, fields: dict) -> tuple:
        if emit is None:
            return ()
        if not isinstance(emit, list) or len(emit) > MAX_EMIT:
            raise BindingError(f"{where}: emit is a list of at most {MAX_EMIT} items")
        plan = []
        for k, item in enumerate(emit):
            _keys(f"{where}.emit[{k}]", item, {"text", "field"})
            if ("text" in item) == ("field" in item):
                raise BindingError(f"{where}.emit[{k}]: one of text or field")
            if "text" in item:
                text = item["text"]
                if not isinstance(text, str) or any(ord(ch) > 0x7F for ch in text):
                    raise BindingError(f"{where}.emit[{k}]: a text item is ASCII")
                plan.append(("text", text.encode("ascii")))
            else:
                if item["field"] not in fields:
                    raise BindingError(f"{where}.emit[{k}]: no bound field {item['field']!r}")
                plan.append(("field", item["field"]))
        return tuple(plan)


@dataclass(frozen=True)
class Descriptor:
    """A compiled binding. `digest` names the sidecar it was compiled from (its canonical JSON);
    the plan is all that executes."""

    digest: str
    grammar_sha256: str
    root: str
    encoding: str
    type_name: str
    kind: object
    fields: tuple
    emit: tuple
    compiled: object

    # -- reading: octets -> value -------------------------------------------------------------

    def decode(self, data: bytes, limits: RC.Limits | None = None) -> Outcome:
        r = self.compiled.recognize(data, limits=limits, tree=True)
        if r.status == Status.AMBIGUOUS:
            return Outcome(
                "ambiguous",
                detail=(f"{r.derivations} derivations: a binding needs one, so one capture each",),
                status=r.status,
            )
        if r.status != Status.COMPLETE:
            return Outcome(
                "grammar", detail=(r.reason or r.status.name,), status=r.status, offset=r.offset
            )
        try:
            value = _build(self.fields, r.tree, data)
        except _CaptureError as exc:
            return Outcome("capture", detail=(str(exc),), status=r.status)
        found = admit.violations(self.kind, value)
        if found:
            return Outcome("type", value, tuple(found), r.status)
        return Outcome("accepted", value, (), r.status)

    def decode_into(self, data: bytes, sink) -> Outcome:
        """`decode`, delivered to a typed sink -- `sink(path, value)` once per bound leaf, in the
        type's component order -- and only once the whole value is admitted: a sink never sees
        part of a message that is then refused."""
        out = self.decode(data)
        if out.accepted:
            _deliver(self.fields, out.value, (), sink)
        return out

    # -- writing: value -> octets -------------------------------------------------------------

    def encode(self, value) -> bytes:
        if not self.emit:
            raise BindingError("this binding has no emit profile, so it formats nothing")
        found = admit.violations(self.kind, value)
        if found:
            raise BindingError("the value is not a value of its type: " + "; ".join(found))
        out = _emit(self.emit, {f.name: f for f in self.fields}, value)
        back = self.decode(out)
        if not back.accepted or not admit.same_value(self.kind, back.value, value):
            raise BindingError(
                f"the emit profile writes {out!r}, which the grammar does not read back to the "
                f"value ({back.verdict}: {'; '.join(back.detail)})"
            )
        return out


class _CaptureError(Refusal):
    pass


def _matches(node: RC.Node, rule: str) -> list:
    """The outermost matches of `rule` inside `node` (not `node` itself), in order."""
    out = []
    stack = list(reversed(node.children))
    while stack:
        n = stack.pop()
        if n.rule.lower() == rule:
            out.append(n)
            continue
        stack.extend(reversed(n.children))
    return out


def _convert(f: Field, node: RC.Node, data: bytes, matched: bool = True):
    if f.conv == "present":
        return matched
    text = data[node.begin : node.end]
    if f.conv == "integer":
        body = text[1:] if text[:1] == b"-" else text
        if not body or not all(0x30 <= b <= 0x39 for b in body):
            raise _CaptureError(f"{f.name}: {text!r} is not an optional '-' and ASCII digits")
        return read_number(text.decode("ascii"), _CaptureError, f"{f.name}: ")
    if f.conv == "octets":
        return bytes(text)
    if f.conv == "text":
        universal = getattr(f.kind, "universal", None)
        try:
            return text.decode("ascii" if universal in _ASCII_ONLY else "utf-8")
        except UnicodeDecodeError:
            raise _CaptureError(f"{f.name}: {text!r} is not text this string type holds") from None
    if f.conv in ("boolean", "enumerated"):
        key = text.lower() if f.insensitive else text
        for t, v in f.table:
            if (t.lower() if f.insensitive else t) == key:
                return v
        raise _CaptureError(f"{f.name}: {text!r} is in no row of the table")
    if f.conv == "sequence":
        return _build(f.nested, node, data)
    raise _CaptureError(f"{f.name}: no conversion {f.conv}")  # pragma: no cover


def _build(fields: tuple, scope: RC.Node, data: bytes) -> dict:
    value: dict = {}
    for f in fields:
        found = _matches(scope, f.rule)
        if f.conv == "list":
            item = f.nested[0]
            value[f.name] = [_convert(item, n, data) for n in found]
            continue
        if f.conv == "present":
            value[f.name] = bool(found)
            continue
        if len(found) > 1:
            raise _CaptureError(
                f"{f.name}: rule {f.rule} matched {len(found)} times; a scalar takes one"
            )
        if not found:
            if f.optional:
                continue
            raise _CaptureError(f"{f.name}: rule {f.rule} did not match, and {f.name} is mandatory")
        value[f.name] = _convert(f, found[0], data)
    return value


def _deliver(fields: tuple, value: dict, path: tuple, sink) -> None:
    for f in fields:
        if f.name not in value:
            continue
        if f.conv == "sequence":
            _deliver(f.nested, value[f.name], path + (f.name,), sink)
        else:
            sink(path + (f.name,), value[f.name])


def _render(f: Field, v) -> bytes:
    if f.conv == "integer":
        return str(v).encode("ascii")
    if f.conv == "octets":
        return bytes(v)
    if f.conv == "text":
        return v.encode("ascii" if getattr(f.kind, "universal", None) in _ASCII_ONLY else "utf-8")
    if f.conv in ("boolean", "enumerated"):
        for t, val in f.table:
            if val == v and type(val) is type(v):
                return t
        raise BindingError(f"{f.name}: {v!r} has no text in the table")
    if f.conv == "sequence":
        return _emit(f.emit, {x.name: x for x in f.nested}, v)
    raise BindingError(f"{f.name}: `{f.conv}` has no text form")


def _emit(plan: tuple, fields: dict, value: dict) -> bytes:
    out = bytearray()
    for what, x in plan:
        if what == "text":
            out += x
            continue
        f = fields[x]
        if f.conv == "present":
            continue
        if x not in value:
            continue
        if f.conv == "list":
            out += f.separator.join(_render(f.nested[0], v) for v in value[x])
        else:
            out += _render(f, value[x])
    return bytes(out)


def compile_binding(sidecar, grammar_text: str, module, *, imports=(), bindings=None) -> Descriptor:
    """An `ABNFBindingV1` sidecar (a dict or its JSON text) compiled against the grammar text it
    pins and an ASN.1 module (`schema.Module`, or IF-1's lowered module): a `Descriptor`, or a
    `BindingError` naming what is refused."""
    if isinstance(sidecar, (str, bytes)):
        try:
            sidecar = json.loads(sidecar)
        except ValueError as exc:
            raise BindingError(f"the sidecar is not JSON: {exc}") from None
    _keys(
        "binding",
        sidecar,
        {"format", "grammar", "asn1", "bind", "emit"},
        {"format", "grammar", "asn1", "bind"},
    )
    if sidecar["format"] != FORMAT:
        raise BindingError(f"format {sidecar['format']!r} is not {FORMAT}")
    gspec = sidecar["grammar"]
    _keys("binding.grammar", gspec, {"sha256", "root", "encoding"}, {"sha256", "root"})
    digest = hashlib.sha256(grammar_text.encode("ascii")).hexdigest()
    if gspec["sha256"] != digest:
        raise BindingError(
            f"the grammar is not the one the binding pins (sha256 {digest} != {gspec['sha256']})"
        )
    aspec = sidecar["asn1"]
    _keys("binding.asn1", aspec, {"module", "type"}, {"type"})
    mod = getattr(module, "module", module)
    if aspec.get("module") not in (None, mod.name):
        raise BindingError(f"the binding names module {aspec['module']!r}, not {mod.name!r}")
    if aspec["type"] not in mod.types:
        raise BindingError(f"module {mod.name} has no type {aspec['type']!r}")
    kind = mod.types[aspec["type"]]
    try:
        g = G.load(grammar_text, imports=imports, bindings=bindings)
        compiled = RC.Compiled(g, gspec["root"], gspec.get("encoding", "octet"))
    except (G.AbnfGrammarError, ValueError) as exc:
        raise BindingError(f"the grammar does not compile for {gspec['root']!r}: {exc}") from None
    c = _Compiler(g, compiled)
    fields, emit = c.scope(
        "bind", kind, sidecar["bind"], gspec["root"].lower(), 0, sidecar.get("emit")
    )
    return Descriptor(
        digest=hashlib.sha256(_canonical(sidecar)).hexdigest(),
        grammar_sha256=digest,
        root=gspec["root"].lower(),
        encoding=gspec.get("encoding", "octet"),
        type_name=aspec["type"],
        kind=kind,
        fields=fields,
        emit=emit,
        compiled=compiled,
    )


__all__ = ["BindingError", "Descriptor", "FORMAT", "Field", "Outcome", "compile_binding"]
