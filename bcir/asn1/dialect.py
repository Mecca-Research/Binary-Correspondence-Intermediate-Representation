"""J4 part 2 — the commuting projection between the `bcir.asn1.*` dialect and JER.

§7.1 of `docs/BCIR_ASN1_JSON_ROADMAP.md` sets this phase's gate:

> The projection between the `bcir.*` dialect and its JER form must **commute in both
> directions**. `MLIR -> JER -> MLIR` must be the identity on the dialect, and
> `JER -> MLIR -> JER` must be byte-identical under the canonical profile.

**The two directions are not the same claim, and the difference is the whole design.**

`JER -> MLIR -> JER` is a claim about *bytes*, and it can be, because the canonical JER
profile defines exactly one octet string per abstract value. So that direction is checked
by comparing octets, and a failure points at one.

`MLIR -> JER -> MLIR` cannot be a byte claim, and saying it were would be dishonest.
**MLIR textual assembly is not canonical**: `mlir-opt` is free to reprint attributes in a
different order or with different whitespace, the fixture corpus in `mlir/test/` is
hand-aligned into columns, and nothing in MLIR promises otherwise. What survives a round
trip is the *dialect* — the operations, their symbols, their attributes and their nesting.
So that direction is the identity on `DialectModule`, the parsed form, which is what
"identity on the dialect" says. Claiming byte-identity for MLIR text would be a statement
about a formatter rather than about a projection, and would fail for reasons that have
nothing to do with whether the projection is correct.

**Why a pivot type rather than a direct text-to-JSON translation.** `DialectModule` is the
single in-memory form both rails go through. A direct MLIR-text-to-JER path would have two
independent transcriptions of the dialect's shape — one in the writer, one in the reader —
and nothing forcing them to agree, which is the drift this repository keeps designing
against. With a pivot there is exactly one description of what a module *is*, and both
directions are defined against it.

**The schema uses a CHOICE for operations, not a SEQUENCE of optionals.** J4 part 1 landed
on the principle that an IR should not be able to write down a contradiction: a stored
(family, profile) pair can disagree with itself, so `BCIR_Asn1Rules` stayed one enum. The
same argument applies here. A flat operation record with optional `native`, `from`, `to`
and `rules` fields admits `op = "encode"` carrying a `native` — expressible and meaningless.
X.680 §29's CHOICE says instead that an operation *is* exactly one of four things, and
X.697 §31.3 encodes it as a single-member object, so the JER stays readable too.

**What this module does NOT do.** It does not verify R24. The laws live in
`mlir/lib/passes/BCIRVerifyPass.cpp` and are checked by `bcir-opt -bcir-verify`; a second
implementation here would be a second definition of the law, free to drift from the one
that runs. This module answers "is this the same module?", never "is this module legal?".
A projection of an *illegal* module is still expected to round-trip — that is what makes it
a projection rather than a filter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .jer import JerRules, decode_jer, encode_jer
from .schema import Choice, Component, Primitive, Sequence, SequenceOf
from .tags import Asn1Error, Universal
from .values import value_shown

#: The module OID this projection's schema is published under, in the same
#: private-enterprise arc as the StreamPack and artifact-bundle modules.
DIALECT_MODULE_OID = (1, 3, 6, 1, 4, 1, 62596, 32)

#: Bumped when the projected shape changes in a way an older reader would misread. It is
#: carried IN the document rather than derived from it, so a consumer can refuse a version
#: it does not know instead of guessing from which members happen to be present.
PROJECTION_VERSION = 1


# --- the pivot ------------------------------------------------------------------------------


@dataclass(frozen=True)
class DialectComponent:
    """One `bcir.asn1.component`."""

    name: str
    type: str
    tag: int | None = None
    tagging: str | None = None
    optional: bool = False
    has_default: bool = False
    default_value: str | None = None


@dataclass(frozen=True)
class DialectType:
    """One `bcir.asn1.type`, with the components it owns."""

    name: str
    kind: str
    universal: int | None = None
    element: str | None = None
    constraint_low: int | None = None
    constraint_high: int | None = None
    size_low: int | None = None
    size_high: int | None = None
    components: tuple[DialectComponent, ...] = ()


@dataclass(frozen=True)
class DialectOperation:
    """One `bcir.asn1.encode` / `decode` / `transcode` / `projection`.

    `op` is the discriminator and the other fields are those its arm carries. The ASN.1
    projection turns this into a CHOICE, so the arms cannot be mixed on the wire; keeping
    one Python class is a convenience for the parser, and `to_value` is where the
    discipline is enforced — a field belonging to another arm is dropped rather than
    smuggled, and `from_value` can only produce a consistent record.
    """

    op: str
    name: str
    type: str
    rules: str | None = None
    strict_der: bool = False
    strict_canonical: bool = False
    source: str | None = None
    from_rules: str | None = None
    to_rules: str | None = None
    preserve_value: bool = False
    native: str | None = None
    additive: bool = False


@dataclass(frozen=True)
class DialectModule:
    """One `bcir.asn1.module` — the unit the projection round-trips."""

    name: str
    oid: tuple[int, ...]
    rules: str
    default_tagging: str
    types: tuple[DialectType, ...] = ()
    operations: tuple[DialectOperation, ...] = ()


# --- the ASN.1 schema -----------------------------------------------------------------------

_UTF8 = Primitive(Universal.UTF8_STRING)
_INT = Primitive(Universal.INTEGER)
_BOOL = Primitive(Universal.BOOLEAN)

COMPONENT_TYPE = Sequence(
    (
        Component("name", _UTF8),
        Component("type", _UTF8),
        Component("tag", _INT, optional=True),
        Component("tagging", _UTF8, optional=True),
        # DEFAULT FALSE rather than OPTIONAL: a flag that is absent and a flag that is false
        # are the same fact, and X.690 §11.5 (with BCIR's canonical JER following it) makes the
        # canonical encoder omit a component encoded at its default. So the canonical JER for
        # an unset flag carries no member at all, which is both smaller and unambiguous —
        # whereas OPTIONAL would let `false` and absent both appear and mean one thing.
        Component("optional", _BOOL, default=False),
        Component("hasDefault", _BOOL, default=False),
        Component("defaultValue", _UTF8, optional=True),
    ),
    name="DialectComponent",
)

TYPE_TYPE = Sequence(
    (
        Component("name", _UTF8),
        Component("kind", _UTF8),
        Component("universal", _INT, optional=True),
        Component("element", _UTF8, optional=True),
        Component("constraintLow", _INT, optional=True),
        Component("constraintHigh", _INT, optional=True),
        Component("sizeLow", _INT, optional=True),
        Component("sizeHigh", _INT, optional=True),
        Component("components", SequenceOf(COMPONENT_TYPE), default=()),
    ),
    name="DialectType",
)

ENCODE_TYPE = Sequence(
    (
        Component("name", _UTF8),
        Component("type", _UTF8),
        Component("rules", _UTF8),
        Component("source", _UTF8, optional=True),
    ),
    name="DialectEncode",
)

DECODE_TYPE = Sequence(
    (
        Component("name", _UTF8),
        Component("type", _UTF8),
        Component("rules", _UTF8),
        Component("strictDer", _BOOL, default=False),
        Component("strictCanonical", _BOOL, default=False),
    ),
    name="DialectDecode",
)

TRANSCODE_TYPE = Sequence(
    (
        Component("name", _UTF8),
        Component("type", _UTF8),
        Component("from", _UTF8),
        Component("to", _UTF8),
        Component("preserveValue", _BOOL, default=False),
    ),
    name="DialectTranscode",
)

PROJECTION_TYPE = Sequence(
    (
        Component("name", _UTF8),
        Component("type", _UTF8),
        Component("native", _UTF8),
        Component("additive", _BOOL, default=False),
    ),
    name="DialectProjection",
)

#: X.680 §29. An operation IS one of four things; it does not have four optional halves.
#:
#: The context tags are REQUIRED, not decoration. All four arms are SEQUENCE, so in a
#: binary rail they would all carry universal tag 16 and no decoder could tell them apart —
#: X.680 §29.3 says a CHOICE's alternatives must have distinct tags, and `schema.py`
#: refuses the untagged version at construction. JER never sees a tag (X.697 §31.3 encodes a
#: CHOICE as a single-member object keyed by the alternative's *name*), so the tags cost
#: nothing here and are what lets the same schema project to DER or COER unchanged.
OPERATION_TYPE = Choice(
    (
        Component("encode", ENCODE_TYPE, tag=0),
        Component("decode", DECODE_TYPE, tag=1),
        Component("transcode", TRANSCODE_TYPE, tag=2),
        Component("projection", PROJECTION_TYPE, tag=3),
    ),
    name="DialectOperation",
)

MODULE_TYPE = Sequence(
    (
        Component("version", _INT),
        Component("name", _UTF8),
        Component("oid", SequenceOf(_INT)),
        Component("rules", _UTF8),
        Component("defaultTagging", _UTF8),
        Component("types", SequenceOf(TYPE_TYPE), default=()),
        Component("operations", SequenceOf(OPERATION_TYPE), default=()),
    ),
    name="DialectModule",
)


# --- pivot <-> ASN.1 value ------------------------------------------------------------------


def _put(out: dict, key: str, value) -> None:
    """Set `key` only when it carries information.

    An absent optional and a present-but-empty one are different documents, and only the
    first is what "this module has no such attribute" means.
    """
    if value is not None and value != () and value is not False:
        out[key] = value


def component_to_value(component: DialectComponent) -> dict:
    out = {"name": component.name, "type": component.type}
    _put(out, "tag", component.tag)
    _put(out, "tagging", component.tagging)
    _put(out, "optional", component.optional)
    _put(out, "hasDefault", component.has_default)
    _put(out, "defaultValue", component.default_value)
    return out


def type_to_value(kind: DialectType) -> dict:
    out = {"name": kind.name, "kind": kind.kind}
    _put(out, "universal", kind.universal)
    _put(out, "element", kind.element)
    _put(out, "constraintLow", kind.constraint_low)
    _put(out, "constraintHigh", kind.constraint_high)
    _put(out, "sizeLow", kind.size_low)
    _put(out, "sizeHigh", kind.size_high)
    _put(out, "components", tuple(component_to_value(c) for c in kind.components))
    return out


def operation_to_value(operation: DialectOperation) -> tuple[str, dict]:
    """The CHOICE, as `(alternative, value)`.

    Each arm carries only its own fields. A `native` on an encode is dropped here rather
    than travelling as an ignored member, which is what makes the CHOICE worth having:
    the projected document cannot express the contradiction the flat record could.
    """
    body = {"name": operation.name, "type": operation.type}
    if operation.op == "encode":
        body["rules"] = operation.rules
        _put(body, "source", operation.source)
        return "encode", body
    if operation.op == "decode":
        body["rules"] = operation.rules
        _put(body, "strictDer", operation.strict_der)
        _put(body, "strictCanonical", operation.strict_canonical)
        return "decode", body
    if operation.op == "transcode":
        body["from"] = operation.from_rules
        body["to"] = operation.to_rules
        _put(body, "preserveValue", operation.preserve_value)
        return "transcode", body
    if operation.op == "projection":
        body["native"] = operation.native
        _put(body, "additive", operation.additive)
        return "projection", body
    raise Asn1Error(f"no bcir.asn1 operation is named {value_shown(operation.op)}")


def module_to_value(module: DialectModule) -> dict:
    return {
        "version": PROJECTION_VERSION,
        "name": module.name,
        "oid": tuple(module.oid),
        "rules": module.rules,
        "defaultTagging": module.default_tagging,
        "types": tuple(type_to_value(t) for t in module.types),
        "operations": tuple(operation_to_value(o) for o in module.operations),
    }


def value_to_module(value: dict) -> DialectModule:
    version = value.get("version", 0)
    if version != PROJECTION_VERSION:
        # Refused rather than guessed. A reader that fell back to inspecting which members
        # are present would be inferring a version from a shape, which is exactly how a
        # format acquires two incompatible readings of the same document.
        raise Asn1Error(
            f"projection version {value_shown(version)} is not {PROJECTION_VERSION}; this reader "
            f"refuses rather than inferring the shape from which members are present"
        )
    types = tuple(
        DialectType(
            name=t["name"],
            kind=t["kind"],
            universal=t.get("universal"),
            element=t.get("element"),
            constraint_low=t.get("constraintLow"),
            constraint_high=t.get("constraintHigh"),
            size_low=t.get("sizeLow"),
            size_high=t.get("sizeHigh"),
            components=tuple(
                DialectComponent(
                    name=c["name"],
                    type=c["type"],
                    tag=c.get("tag"),
                    tagging=c.get("tagging"),
                    optional=c.get("optional", False),
                    has_default=c.get("hasDefault", False),
                    default_value=c.get("defaultValue"),
                )
                for c in t.get("components", ())
            ),
        )
        for t in value.get("types", ())
    )
    operations = tuple(
        _operation_from_value(alt, body) for alt, body in value.get("operations", ())
    )
    return DialectModule(
        name=value["name"],
        oid=tuple(value["oid"]),
        rules=value["rules"],
        default_tagging=value["defaultTagging"],
        types=types,
        operations=operations,
    )


def _operation_from_value(alternative: str, body: dict) -> DialectOperation:
    common = {"op": alternative, "name": body["name"], "type": body["type"]}
    if alternative == "encode":
        return DialectOperation(**common, rules=body["rules"], source=body.get("source"))
    if alternative == "decode":
        return DialectOperation(
            **common,
            rules=body["rules"],
            strict_der=body.get("strictDer", False),
            strict_canonical=body.get("strictCanonical", False),
        )
    if alternative == "transcode":
        return DialectOperation(
            **common,
            from_rules=body["from"],
            to_rules=body["to"],
            preserve_value=body.get("preserveValue", False),
        )
    if alternative == "projection":
        return DialectOperation(
            **common, native=body["native"], additive=body.get("additive", False)
        )
    raise Asn1Error(f"no bcir.asn1 operation is named {alternative!r}")


# --- pivot <-> JER --------------------------------------------------------------------------


def module_to_jer(module: DialectModule, *, rules: JerRules = JerRules.CANONICAL) -> bytes:
    return encode_jer(MODULE_TYPE, module_to_value(module), rules=rules)


def jer_to_module(data: bytes, *, rules: JerRules = JerRules.CANONICAL) -> DialectModule:
    return value_to_module(decode_jer(data, MODULE_TYPE, rules=rules))


# --- pivot <-> MLIR textual assembly --------------------------------------------------------
#
# A reader of the `bcir.asn1.*` SUBSET of MLIR, and nothing wider. That bound is the reason
# it is safe to hand-write: these seven operations have a flat, regular shape -- a mnemonic,
# a symbol, an attribute dictionary, and an optional region of the same -- with no
# SSA values, no types, no successors and no nesting beyond one level. A general MLIR parser
# is a different undertaking and this is not a step towards one. It goes by position: within
# a module every character is read or refused, so a module with an operation or an attribute
# this cannot read fails loudly instead of silently projecting a smaller module than it was
# given. What stands between the modules and is no operation of `bcir.asn1` is another
# dialect's, and is passed over.

#: The attributes of each operation, as `mlir/include/BCIR/BCIRAsn1Ops.td` declares them: the
#: form of each, with `?` behind it where the operation need not have the attribute.
ATTRIBUTES = {
    "module": {"oid": "array", "rules": "rules", "default_tagging": "tagging"},
    "type": {
        "kind": "string",
        "universal": "integer?",
        "element": "symbol?",
        "constraint_low": "integer?",
        "constraint_high": "integer?",
        "size_low": "integer?",
        "size_high": "integer?",
    },
    "component": {
        "name": "string",
        "type": "symbol",
        "tag": "integer?",
        "tagging": "tagging?",
        "optional": "unit?",
        "has_default": "unit?",
        "default_value": "string?",
    },
    "encode": {"type": "symbol", "rules": "rules", "source": "symbol?"},
    "decode": {
        "type": "symbol",
        "rules": "rules",
        "strict_der": "unit?",
        "strict_canonical": "unit?",
    },
    "transcode": {"type": "symbol", "from": "rules", "to": "rules", "preserve_value": "unit?"},
    "projection": {"type": "symbol", "native": "string", "additive": "unit?"},
}
#: The keywords that the two enumerations of `mlir/include/BCIR/BCIRAttrs.td` have.
KEYWORDS = {
    "rules": (
        "ber",
        "cer",
        "der",
        "basic_per_aligned",
        "basic_per_unaligned",
        "canonical_per_aligned",
        "canonical_per_unaligned",
        "oer",
        "coer",
        "xer",
        "cxer",
        "jer",
        "bcir_canonical_jer",
    ),
    "tagging": ("explicit", "implicit"),
}
#: The pivot's names for the two attributes whose names are Python's or say too little there.
_FIELDS = {"from": "from_rules", "to": "to_rules"}

_SPACE = re.compile(r"(?:[ \t\r\n]++|//[^\r\n]*+)*+")
_STRING = re.compile(r'"((?:[^"\\\n\v\f]|\\(?:["\\nt]|[0-9A-Fa-f]{2}))*+)"')
_ESCAPED = re.compile(rb'\\(["\\nt]|[0-9A-Fa-f]{2})')
#: A symbol's name without quotation marks, as MLIR's lexer has it: narrower than its `suffix-id`.
_BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_$.]*")
_BLOCK = re.compile(r"\^(?:[0-9]+|[A-Za-z$._-][A-Za-z0-9$._-]*)[ \t\r\n]*:")
_INTEGER = re.compile(r"-?[0-9]+")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPERATION = re.compile(r"bcir\.asn1\.([A-Za-z0-9_]+)")
#: What tells, outside the modules, where one of them begins: a string or a comment that names one
#: does not. A quotation mark alone opens a string that never ends.
_OUTSIDE = re.compile(rf'{_STRING.pattern}|//[^\r\n]*|"|(?<![\w.$#!@-]){_OPERATION.pattern}')


class _Reader:
    """One module of the subset, from `at` on."""

    def __init__(self, text: str, at: int) -> None:
        self.text = text
        self.at = _SPACE.match(text, at).end()

    def fail(self, wanted: str) -> None:
        raise Asn1Error(f"expected {wanted} at {self.text[self.at : self.at + 24]!a}", self.at)

    def takes(self, pattern: re.Pattern) -> re.Match | None:
        match = pattern.match(self.text, self.at)
        if match:
            self.at = _SPACE.match(self.text, match.end()).end()
        return match

    def token(self, mark: str) -> bool:
        found = self.text.startswith(mark, self.at)
        if found:
            self.at = _SPACE.match(self.text, self.at + len(mark)).end()
        return found

    def expect(self, mark: str) -> None:
        if not self.token(mark):
            self.fail(f"`{mark}`")

    # The forms of an attribute, by their names in `ATTRIBUTES`.

    def string(self) -> str:
        match = self.takes(_STRING)
        if not match:
            self.fail("a string")
        return _unquoted(match.group(1))

    def symbol(self) -> str:
        if not self.text.startswith("@", self.at):
            self.fail("a symbol")
        self.at += 1
        at, bare = self.at, self.takes(_BARE)
        name = bare.group() if bare else self.string()
        if not name:
            raise Asn1Error("a symbol without a name", at)  # which MLIR reads, and cannot print
        return name

    def integer(self) -> int:
        match = self.takes(_INTEGER)
        if not match:
            self.fail("an integer")
        value = self.number(match.group())
        if self.token(":"):
            self.expect("i64")
        return value

    @staticmethod
    def number(text: str) -> int:
        digits = text.lstrip("-").lstrip("0") or "0"
        value = int(digits) if len(digits) < 20 else 1 << 64
        value = -value if text[0] == "-" else value
        if not -(1 << 63) <= value < 1 << 63:
            raise Asn1Error(f"{text:.80} is no i64")
        return value

    def array(self) -> tuple[int, ...]:
        self.expect("array")
        self.expect("<")
        self.expect("i64")
        if self.token(">"):
            return ()
        self.expect(":")
        out: list[int] = []
        while not out or self.token(","):
            match = self.takes(_INTEGER)
            if not match:
                self.fail("an integer")
            out.append(self.number(match.group()))
        self.expect(">")
        return tuple(out)

    def rules(self) -> str:
        return self.keyword("rules")

    def tagging(self) -> str:
        return self.keyword("tagging")

    def keyword(self, which: str) -> str:
        self.expect(f"#bcir.asn1_{which}<")
        at, match = self.at, self.takes(_WORD)
        if not match or match.group() not in KEYWORDS[which]:
            self.at = at
            self.fail(f"a keyword of asn1_{which}")
        self.expect(">")
        return match.group()

    def attributes(self, what: str) -> dict:
        """The attribute dictionary of a `bcir.asn1.<what>`: its own attributes alone, each once."""
        forms = ATTRIBUTES[what]
        self.expect("{")
        given: dict = {}
        while not self.token("}"):
            if given:
                self.expect(",")
            match = self.takes(_WORD)
            if not match:
                self.fail("the name of an attribute")
            name = match.group()
            if name not in forms:
                raise Asn1Error(f"bcir.asn1.{what} has no attribute {name:.80}", match.start())
            if name in given:
                raise Asn1Error(f"bcir.asn1.{what} has {name} twice", match.start())
            form = forms[name].rstrip("?")
            if form == "unit":
                given[name] = True
            else:
                self.expect("=")
                given[name] = getattr(self, form)()
        for name, form in forms.items():
            if name not in given and not form.endswith("?"):
                raise Asn1Error(f"bcir.asn1.{what} needs the attribute {name}", self.at)
        return {_FIELDS.get(name, name): value for name, value in given.items()}

    def body(self) -> None:
        """The beginning of a region: MLIR has no region without operations but as a block with its label."""
        self.expect("{")
        self.takes(_BLOCK)

    def operation(self) -> str:
        match = self.takes(_OPERATION)
        if not match:
            self.fail("an operation of bcir.asn1, or `}`")
        return match.group(1)

    def module(self) -> DialectModule:
        name = self.symbol()
        self.expect("attributes")
        attributes = self.attributes("module")
        types: list[DialectType] = []
        operations: list[DialectOperation] = []
        self.body()
        while not self.token("}"):
            what = self.operation()
            if what == "type":
                types.append(self.type())
            elif what in ("encode", "decode", "transcode", "projection"):
                symbol = self.symbol()
                operations.append(DialectOperation(what, symbol, **self.attributes(what)))
            else:
                raise Asn1Error(f"bcir.asn1.{what:.80} is no operation of a module", self.at)
        return DialectModule(name, **attributes, types=tuple(types), operations=tuple(operations))

    def type(self) -> DialectType:
        name = self.symbol()
        self.expect("attributes")
        attributes = self.attributes("type")
        components: list[DialectComponent] = []
        self.body()
        while not self.token("}"):
            what = self.operation()
            if what != "component":
                raise Asn1Error(f"bcir.asn1.{what:.80} is no component of a type", self.at)
            components.append(DialectComponent(**self.attributes("component")))
        return DialectType(name, **attributes, components=tuple(components))


def _unquoted(text: str) -> str:
    """The string that `text` stands for between its quotation marks, as MLIR's lexer has it."""
    marks = {b"n": b"\n", b"t": b"\t", b'"': b'"', b"\\": b"\\"}
    try:
        octets = _ESCAPED.sub(
            lambda m: marks.get(m[1]) or bytes([int(m[1], 16)]), text.encode("utf-8")
        )
        return octets.decode("utf-8")
    except UnicodeError:
        raise Asn1Error(f"a string that is not UTF-8: {text!a:.80}") from None


def parse_mlir(text: str) -> tuple[DialectModule, ...]:
    """Every `bcir.asn1.module` in `text`.

    A comment counts as a blank, and `// -----` split markers are simply comment lines, so a
    `-split-input-file` fixture reads as the sequence of modules it contains.
    """
    modules: list[DialectModule] = []
    at = 0
    while match := _OUTSIDE.search(text, at):
        at, found = match.end(), match.group()
        if found == '"':
            raise Asn1Error("a string that does not end", match.start())
        if found.startswith('"bcir.asn1.') and _SPACE.match(text, at).end() < len(text):
            if text[_SPACE.match(text, at).end()] == "(":
                raise Asn1Error("MLIR's generic form of an operation is not read", match.start())
        if match.group(2) is None:
            continue
        if match.group(2) != "module":
            raise Asn1Error(f"{found:.80} outside of a bcir.asn1.module", match.start())
        reader = _Reader(text, at)
        modules.append(reader.module())
        at = reader.at
    return tuple(modules)


def _quote(text: str) -> str:
    """`text` as a string attribute: an octet that is no graphic character of ASCII as its two
    hexadecimal digits, as MLIR prints it."""
    try:
        octets = text.encode("utf-8")
    except UnicodeEncodeError:
        raise Asn1Error(f"a string with a surrogate has no UTF-8: {text!a:.80}") from None
    return '"' + "".join(_MARKS[octet] for octet in octets) + '"'


_MARKS = [
    f"\\{chr(octet)}"
    if chr(octet) in '"\\'
    else chr(octet)
    if 32 <= octet < 127
    else f"\\{octet:02X}"
    for octet in range(256)
]


def _written(form: str, value) -> str:
    """An attribute's value in its form, or a refusal: the text says what the pivot says, or nothing."""
    if form in KEYWORDS:
        if value in KEYWORDS[form]:
            return f"#bcir.asn1_{form}<{value}>"
    elif form == "string" and isinstance(value, str):
        return _quote(value)
    elif form == "symbol" and isinstance(value, str) and value:
        return f"@{value if _BARE.fullmatch(value) else _quote(value)}"
    elif form == "integer" and type(value) is int and -(1 << 63) <= value < 1 << 63:
        return f"{value} : i64"
    elif form == "array":
        arcs = [_written("integer", arc).split()[0] for arc in value]
        return f"array<i64: {', '.join(arcs)}>" if arcs else "array<i64>"
    raise Asn1Error(f"{value_shown(value)} has no text as the {form} of a bcir.asn1 attribute")


def _attributes_of(what: str, record) -> list[str]:
    """The attributes that `record` has, in the order of `ATTRIBUTES`."""
    parts = []
    for name, form in ATTRIBUTES[what].items():
        value = getattr(record, _FIELDS.get(name, name))
        if form == "unit?":
            parts += [name] if value else []
        elif value is not None or not form.endswith("?"):
            parts.append(f"{name} = {_written(form.rstrip('?'), value)}")
    return parts


def emit_mlir(module: DialectModule) -> str:
    """Emit `module` as `bcir.asn1.*` textual assembly, in ONE canonical shape.

    Canonical here means: this function's output is a function of the `DialectModule`
    alone. It is *not* a claim that MLIR text is canonical in general — `mlir-opt` may
    reprint it differently and remain correct — which is exactly why the round-trip law in
    this direction is the identity on the dialect rather than on the octets.

    A name, a keyword or a number that the assembly has no text for is refused: a document
    whose `rules` are `der> }` would otherwise write operations of its own.
    """
    attributes = ",\n  ".join(_attributes_of("module", module))
    lines = [
        f"bcir.asn1.module {_written('symbol', module.name)} attributes {{",
        f"  {attributes}",
        "} {",
    ]
    if not module.types and not module.operations:
        lines.append("^bb0:")  # the one block that the operation's region has to have
    for kind in module.types:
        attributes = ", ".join(_attributes_of("type", kind))
        symbol = _written("symbol", kind.name)
        lines.append(f"  bcir.asn1.type {symbol} attributes {{ {attributes} }} {{")
        for component in kind.components:
            attributes = ", ".join(_attributes_of("component", component))
            lines.append(f"    bcir.asn1.component {{ {attributes} }}")
        lines.append("  }")
    for operation in module.operations:
        if operation.op not in ("encode", "decode", "transcode", "projection"):
            raise Asn1Error(f"no bcir.asn1 operation is named {value_shown(operation.op)}")
        attributes = ", ".join(_attributes_of(operation.op, operation))
        symbol = _written("symbol", operation.name)
        lines.append(f"  bcir.asn1.{operation.op} {symbol} {{ {attributes} }}")
    lines.append("}")
    return "\n".join(lines) + "\n"


# --- the two round trips §7.1 names ---------------------------------------------------------


def mlir_to_jer_to_mlir(text: str) -> tuple[DialectModule, ...]:
    """`MLIR -> JER -> MLIR`, returning what came back. Identity is checked against
    `parse_mlir(text)` by the caller."""
    return tuple(jer_to_module(module_to_jer(module)) for module in parse_mlir(text))


def jer_to_mlir_to_jer(data: bytes) -> bytes:
    """`JER -> MLIR -> JER`, returning the octets. Byte-identity is the law here, and it
    can be, because the canonical profile gives one octet string per abstract value."""
    module = jer_to_module(data)
    reparsed = parse_mlir(emit_mlir(module))
    if len(reparsed) != 1:
        raise Asn1Error(f"emitting one module re-parsed as {len(reparsed)}")
    return module_to_jer(reparsed[0])


__all__ = [
    "COMPONENT_TYPE",
    "DIALECT_MODULE_OID",
    "MODULE_TYPE",
    "OPERATION_TYPE",
    "PROJECTION_VERSION",
    "TYPE_TYPE",
    "DialectComponent",
    "DialectModule",
    "DialectOperation",
    "DialectType",
    "emit_mlir",
    "jer_to_mlir_to_jer",
    "jer_to_module",
    "mlir_to_jer_to_mlir",
    "module_to_jer",
    "module_to_value",
    "parse_mlir",
    "value_to_module",
]
