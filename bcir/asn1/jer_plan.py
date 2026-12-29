"""J2 — the schema-plan compiler: a deterministic descriptor for a JER root type.

`docs/BCIR_ASN1_JSON_ROADMAP.md` §5.1 asks the X.680 front end to compile each supported
root type into a descriptor carrying schema identity, the JER family/profile/instruction
hash, member dispatch tables, required/default/extension metadata, the duplicate policy,
constraints and open-type selectors, recursion bounds, statically derivable capacity, and a
compiler identity — with three properties: "Repeated compilation is byte-identical. Unknown
required descriptor features fail closed. Descriptors are data; they contain no process
pointers or executable callbacks when serialized."

This module is that compiler, and it exists to be handed to J3: a C twin cannot walk a
Python type model, but it can walk a table. Everything a decode needs is resolved here,
once, so the hot path is a lookup rather than a traversal of `schema.py`.

**WHAT A DESCRIPTOR SAYS.** All of it: a peer that has the octets of a descriptor and nothing
else reads each text that X.697 leaves a sender as the value `decode_jer` reads, refuses what
that refuses, and writes the one text of CANONICAL-JER. `bcir/tests/asn1_jer_peer.py` is such a
peer, and `test_asn1_jer_peer.py` holds it to the oracle over random schemas, instructions, values
and mutated texts. What no table can say is refused by name when the plan is compiled: an open
type, whose own type a value beside it picks (§41), and with it an EXTERNAL and an INSTANCE OF.

**THE BOUND DERIVATION FINDING, because it changes what J3 can assume.** §5.1 asks for
"exact scratch/output upper bounds where statically derivable", and for JER the honest
answer is *almost nowhere*. X.697 §7.2.2 l) makes an integer's value constraint invisible,
§7.2.2 h) does the same for a SIZE on an octet or character string, and §7.2.2 g) removes
any extensible constraint — so a schema that pins `INTEGER (0..255)` and `OCTET STRING
(SIZE (4))` tells a JER encoder *nothing at all* about width. Only four leaves end up
bounded: BOOLEAN (5 octets), NULL (4), ENUMERATED (its longest string), and a BIT STRING
whose effective size constraint is a single value, which is the one constraint §7.2.1 a)
lets through. Everything else is `None`, and a container is bounded only if every member is.

That is not a gap in this compiler; it is what JER *is*, and it is the argument for J1's
runtime limits. A binary rail can size a buffer from the schema. A JER rail cannot, so it
must be told. `bounded_octets` reports `None` rather than a guess, and J3's C interface
takes its capacity from the caller for exactly this reason.

The bound a VALID value fixes is another matter, and is derived beside this one by
`bcir.asn1.jer_bounds` (ASN1-B): a value constraint does not reach the encoder, but it does
restrict the values, so under the canonical profile `INTEGER (0..255)` encodes in at most 3
octets. `bounded_octets` stays the encoding's bound.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .constraints import sizes_seen
from .jer import (
    _REALS,
    Array,
    Base64,
    JerRules,
    ObjectAs,
    Text,
    Unwrapped,
    _array_order,
    _bitstring_size,
    _encode,
    _flatten,
    _has_containing,
    _instruction,
    _instructions_of,
    _json_kinds,
    _member_name,
    _Opts,
    _reals,
    _string,
    _written_absent,
)
from .jer_bounded import JerErrorCode, JerLimits, _fail, decode_bounded
from .pdv import NEVER_PRESENT, pdv_name
from .schema import (
    Asn1Type,
    Choice,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    insertion_point,
    own_contents,
    resolve,
)
from .tags import Asn1Error, Universal

#: §5.1's "deterministic schema-plan version and compiler identity". Both are serialized,
#: so a descriptor produced by a different compiler is recognisable as such rather than
#: silently trusted, and a reader refuses a version that it does not know (§5.1: unknown
#: required descriptor features fail closed).
PLAN_VERSION: int = 4
PLAN_COMPILER: str = "bcir-asn1c/jer-plan/3"

#: §5.3's family/profile naming, which the MLIR attribute will mirror.
FAMILY: str = "jer"
PROFILE_BASIC: str = "basic"
PROFILE_CANONICAL: str = "bcir_canonical_v1"


@dataclass(frozen=True)
class PlanMember:
    """One member of a sequence, set or choice, with everything a dispatch needs."""

    #: The JSON member name, *after* any NAME instruction (§16.1.4). This is what a
    #: decoder matches on, which is why the rename is resolved at compile time.
    name: str
    #: The ASN.1 component identifier, kept so a decoded value keys by the schema's name
    #: rather than the wire's. The plan's own paths are made of these.
    identifier: str
    index: int
    node: "PlanNode"
    #: Which of the extension additions it belongs to, in the definition's order and a version
    #: bracket being one of them (X.680 25.1), or None in the extension root.
    addition: int | None = None
    #: Whether no value lacks it: a component of the root that is neither OPTIONAL nor DEFAULT.
    required: bool = False
    #: Whether the definition marks it neither OPTIONAL nor DEFAULT. In an addition, it is there
    #: where that addition is (X.680 25.13), and in a SEQUENCE where a later one is (25.15).
    mandatory: bool = False
    #: The JSON text of its DEFAULT, CANONICAL-JER's where that has one, or None.
    default: str | None = None
    #: Which element of the array it is, where the sequence is one (§27.2.1).
    place: int = 0
    #: Whether JSON's `null` in its place says that it is absent (§27.2.1, §27.3.4). It has no value
    #: that is `null` then.
    null_absent: bool = False

    @property
    def has_default(self) -> bool:
        return self.default is not None

    @property
    def extension(self) -> bool:
        return self.addition is not None


@dataclass(frozen=True)
class PlanItem:
    """One item of an enumeration: its number, its identifier, and the JSON string that stands for it,
    *after* any TEXT instruction (§18)."""

    number: int
    identifier: str
    name: str


@dataclass(frozen=True)
class PlanNode:
    """The compiled form of one type."""

    kind: str
    #: Which JSON value kinds this node can produce (X.697 §19.2.2's discriminator). A
    #: decoder uses it to reject a wrongly-shaped value before looking at content, and an
    #: unwrapped choice uses it to identify the alternative at all. An `extensible` one has any
    #: other kind too, of an alternative that a later version adds.
    json_kinds: tuple[str, ...]
    members: tuple[PlanMember, ...] = ()
    element: "PlanNode | None" = None
    #: What a string contains whose octets are the JER encoding of that (X.682 11.4).
    contents: "PlanNode | None" = None
    #: name -> member index, in name order. Sorted so the serialization is deterministic
    #: even though `members` is in schema order; a C twin can binary-search it.
    dispatch: tuple[tuple[str, int], ...] = ()
    #: §5.1's "duplicate policy": what a member name that stands twice in one object is.
    #: `refuse`, but for an OBJECT map, which has a member for each item and `keep`s them
    #: (§30.3.1).
    duplicate_policy: str = "refuse"
    instructions: tuple[str, ...] = ()
    #: The JER-*visible* constraint only (§7.2.1). Rendered as text: a descriptor is data.
    #: Terms with a `;` between them: `size=LOW..HIGH` or `size=variable`, `named=RANGE|RANGE...`
    #: (the sizes that a named bit list's trailing 0 bits are settled by, X.680 22.7),
    #: `values=...` (the reals there are: those of base 2 and of base 10, and the rest by name),
    #: `containing` (what the string contains may stand there itself, §24.4 and §25.4), and
    #: `encoded-by=ARCS` (what it contains is another rule's, and the octets are the value).
    constraint: str = ""
    #: Whether a later version can add to the type: components to a sequence or a set, which a decoder passes
    #: over (X.680 25), alternatives to a choice and items to an enumeration, of which it has the name and the
    #: text (X.680 6, `schema.Later`).
    extensible: bool = False
    #: §5.1's "recursion bounds": the deepest JSON nesting a value of this type can reach, a
    #: value that nests nothing being 1, or None when a recursive type reaches any depth (bounded
    #: at decode time instead, by JerLimits.depth and the shared recursion bound).
    max_depth: int | None = 1
    #: §5.1's "exact scratch/output upper bounds where statically derivable", or None: the octets
    #: of the longest text that this rail writes for a value of this version of the type. See
    #: the module docstring for why None is the usual answer.
    bounded_octets: int | None = None
    items: tuple[PlanItem, ...] = ()
    #: The UNIVERSAL number of a primitive type, which tells the characters and the notation of a
    #: string (§38 to §40).
    universal: int | None = None
    #: Of an extensible sequence or set, before which member an encoder writes what a later version
    #: added (`schema.insertion_point`).
    later: int | None = None
    #: The member that every value lacks, and that a sender may write as `null` (§36, §39).
    never: str = ""
    #: For a `ref` node, the plan path of the ancestor node whose type a recursive reference
    #: names: the plan's back-edge, so a descriptor of a recursive type stays finite.
    ref: str = ""

    @property
    def enumeration(self) -> tuple[str, ...]:
        return tuple(item.identifier for item in self.items)


@dataclass(frozen=True)
class JerSchemaPlan:
    """§5.1's descriptor. Data only: no callables, no live type references."""

    module: str
    type_name: str
    source_sha256: str
    family: str
    profile: str
    instruction_hash: str
    root: PlanNode
    plan_version: int = PLAN_VERSION
    compiler: str = PLAN_COMPILER
    #: §5.1's "optional direct-builder contract for a named BCIR consumer".
    direct_builder: str = ""
    #: Carried so a plan-driven decode can reach the live type model. Excluded from the
    #: serialization -- it is a process pointer, and §5.1 forbids those in a descriptor.
    _kind: Asn1Type | None = field(default=None, repr=False, compare=False)
    _instructions: object | None = field(default=None, repr=False, compare=False)

    def serialize(self) -> bytes:
        """A canonical byte form. Field order is declared, never sorted or reflected.

        Written by hand rather than delegated so byte-identity is by construction rather
        than by hoping a general serializer is stable across versions -- §5.1 requires
        "Repeated compilation is byte-identical", and a descriptor whose bytes move breaks
        every hash that names it.

        A line is words with one space between them, and `\\n` ends it and stands nowhere else. What a
        schema, an instruction or a caller chose stands as it is where it is letters, digits, `.`, `_`
        and `-`, and else as a JSON string, in a word or in a part of a path: no name can write a line
        of its own.
        """
        out: list[str] = [
            f"plan-version {self.plan_version}",
            f"compiler {self.compiler}",
            f"module {_word(self.module)}",
            f"type {_word(self.type_name)}",
            f"source-sha256 {self.source_sha256}",
            f"family {self.family}",
            f"profile {self.profile}",
            f"instruction-sha256 {self.instruction_hash}",
            f"direct-builder {_word(self.direct_builder)}",
        ]
        _serialize_node(self.root, ".", out)
        return ("\n".join(out) + "\n").encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.serialize()).hexdigest()


_PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _word(text: str) -> str:
    return text if _PLAIN.fullmatch(text) else _string(text)


def _part(at: str, identifier: str) -> str:
    """The plan path of a component or an alternative of the type at `at`."""
    return f"{at}/{_word(identifier)}"


def _number(bound: int | None) -> str:
    return "?" if bound is None else str(bound)


def _flag(said: bool) -> str:
    return "1" if said else "0"


def _serialize_node(node: PlanNode, at: str, out: list[str]) -> None:
    out.append(
        f"node {at} kind={node.kind} json={'|'.join(node.json_kinds)} "
        f"depth={_number(node.max_depth)} octets={_number(node.bounded_octets)} "
        f"dup={node.duplicate_policy} ext={_flag(node.extensible)} "
        f"instr={'|'.join(node.instructions) or '-'} constraint={node.constraint or '-'}"
        + ("" if node.universal is None else f" universal={node.universal}")
        + ("" if node.later is None else f" later={node.later}")
        + (f" never={_word(node.never)}" if node.never else "")
        + (f" ref={node.ref}" if node.ref else "")
    )
    for item in node.items:
        out.append(f"item {at} {item.number} id={_word(item.identifier)} name={_word(item.name)}")
    for name, index in node.dispatch:
        out.append(f"dispatch {at} {_word(name)} {index}")
    for member in node.members:
        out.append(
            f"member {at} {member.index} name={_word(member.name)} id={_word(member.identifier)} "
            f"add={'-' if member.addition is None else member.addition} "
            f"req={_flag(member.required)} mand={_flag(member.mandatory)} place={member.place} "
            f"null={'absent' if member.null_absent else 'value'} "
            f"def={'-' if member.default is None else _string(member.default)}"
        )
        _serialize_node(member.node, _part(at, member.identifier), out)
    if node.element is not None:
        _serialize_node(node.element, f"{at}[]", out)
    if node.contents is not None:
        _serialize_node(node.contents, f"{at}{{}}", out)


# --- compilation --------------------------------------------------------------------------

_PRIMITIVE_KIND = {
    Universal.BOOLEAN: "boolean",
    Universal.INTEGER: "integer",
    Universal.ENUMERATED: "enumerated",
    Universal.REAL: "real",
    Universal.NULL: "null",
    Universal.BIT_STRING: "bitstring",
    Universal.OCTET_STRING: "octetstring",
    Universal.OBJECT_IDENTIFIER: "oid",
    Universal.RELATIVE_OID: "relative-oid",
}

#: The instructions that a type carries. A NAME is a component's, and changes `PlanMember.name`; on a
#: type it says nothing (§16.1.3).
_INSTRUCTIONS = (
    (Array, "ARRAY"),
    (Base64, "BASE64"),
    (ObjectAs, "OBJECT"),
    (Text, "TEXT"),
    (Unwrapped, "UNWRAPPED"),
)


def _instruction_names(opts: _Opts, target) -> tuple[str, ...]:
    return tuple(
        label
        for category, label in _INSTRUCTIONS
        if _instruction(opts, target, category) is not None
    )


def _octets(text: str) -> int:
    return len(text.encode("utf-8"))


def _total(lengths, around: int = 2) -> int | None:
    """The octets of a list or an object of parts of these lengths, a comma between two of them."""
    lengths = list(lengths)
    if None in lengths:
        return None
    return around + sum(lengths) + max(len(lengths) - 1, 0)


def _more(length: int | None, by: int) -> int | None:
    return None if length is None else length + by


def _deepest(nodes) -> int | None:
    depths = [node.max_depth for node in nodes]
    return None if None in depths else max(depths, default=0)


def _ranges(ranges) -> str:
    return "|".join(f"{low}..{'MAX' if high is None else high}" for low, high in ranges)


def _compile_primitive(
    kind: Primitive, opts: _Opts, at: str, depth: int, ancestors: dict
) -> PlanNode:
    node_kind = _PRIMITIVE_KIND.get(kind.universal, "string")
    kinds = tuple(sorted(_json_kinds(kind, opts)))
    instructions = _instruction_names(opts, kind)
    constraint: list[str] = []
    items: tuple[PlanItem, ...] = ()
    contents = None
    deepest, longest = 1, None  # the usual answer: see the module docstring
    if node_kind == "boolean":
        longest = _octets("false")
    elif node_kind == "null":
        longest = _octets("null")
    elif node_kind == "enumerated":
        if not kind.enumeration:
            # Fail closed (§5.1): X.697 §22.2 encodes the identifier, which does not exist.
            raise _fail(
                JerErrorCode.SCHEMA,
                path=at,
                detail="an ENUMERATED with no enumeration has no JER spelling "
                "(22.2); the plan refuses rather than deferring the fault",
            )
        text = _instruction(opts, kind, Text)
        items = tuple(
            PlanItem(number, name, text.applied(name) if text else name)
            for name, number in kind.enum_items()
        )
        longest = max(_octets(_string(item.name)) for item in items)
    elif node_kind == "real":
        seen = _reals(kind)
        if seen is not None:
            constraint.append("values=" + "|".join(str(one) for one in _REALS if one in seen))
        if "object" in kinds:  # §23.4
            deepest = 2
    elif node_kind == "bitstring":
        low, high = _bitstring_size(kind)
        constraint.append("size=variable" if low is None else f"size={_ranges([(low, high)])}")
        if kind.named_bits:  # its trailing 0 bits are the encoder's (X.680 22.7)
            constraint.append(f"named={_ranges(sizes_seen(kind.constraint))}")
        if low is not None and low == high:  # §24.2, a fixed-size string
            longest = 2 + 2 * ((low + 7) // 8)
        else:
            deepest = 2  # §24.3's object
    if own_contents(kind):
        contents = _compile_node(kind.contains, opts, f"{at}{{}}", depth + 1, ancestors)
        if _has_containing(kind, opts):
            constraint.append("containing")
            deepest = None if contents.max_depth is None else contents.max_depth + 1
            longest = _more(contents.bounded_octets, _octets('{"containing":}'))
    elif kind.contains is not None:
        constraint.append(f"encoded-by={'.'.join(map(str, kind.encoded_by))}")
    return PlanNode(
        node_kind,
        kinds,
        contents=contents,
        instructions=instructions,
        constraint=";".join(constraint),
        extensible=kind.enum_extensible,
        max_depth=deepest,
        bounded_octets=longest,
        items=items,
        universal=int(kind.universal),
    )


def _default(comp, opts: _Opts, at: str) -> str | None:
    """The JSON text of a component's DEFAULT: CANONICAL-JER's, or where that has none for the value (a time
    that DER has no spelling of, §40), the value's own notation."""
    if not comp.has_default:
        return None
    for rules in (JerRules.CANONICAL, JerRules.BASIC):
        try:
            return _encode(comp.type, comp.default, _Opts(rules, opts.instructions))
        except Asn1Error as error:
            why = error
    raise _fail(JerErrorCode.SCHEMA, path=at, detail=f"its DEFAULT has no JSON text: {why}")


def _compile_components(kind, opts: _Opts, at: str, depth: int, ancestors: dict) -> PlanNode:
    instructions = _instruction_names(opts, kind)
    array = "ARRAY" in instructions
    additions = [comp for comp in kind.components if comp.extension or comp.group is not None]
    which = {
        id(member): number
        for number, comp in enumerate(additions)
        for member in (comp.group or (comp,))
    }
    ordered = [id(comp) for comp in _array_order(kind)]
    members = []
    for index, comp in enumerate(_flatten(kind.components)):
        here = _part(at, comp.name)
        written = comp.origin or comp
        required = not (comp.optional or comp.has_default)
        members.append(
            PlanMember(
                _member_name(opts, comp),
                comp.name,
                index,
                _compile_node(comp.type, opts, here, depth + 1, ancestors),
                addition=which.get(id(written)),
                required=required,
                mandatory=not (written.optional or written.has_default),
                default=_default(comp, opts, here),
                place=ordered.index(id(comp)),
                null_absent=not required if array else _written_absent(comp, opts),
            )
        )
    if array:
        # §27.2.1: the token `null` stands for one that is absent.
        longest = _total(
            m.node.bounded_octets and max(m.node.bounded_octets, 0 if m.required else 4)
            for m in members
        )
    else:
        longest = _total(
            _more(m.node.bounded_octets, _octets(_string(m.name)) + 1) for m in members
        )
    deepest = _deepest(m.node for m in members)
    return PlanNode(
        "array" if array else ("set" if isinstance(kind, Set) else "sequence"),
        tuple(sorted(_json_kinds(kind, opts))),
        tuple(members),
        dispatch=tuple(sorted((m.name, m.index) for m in members)),
        instructions=instructions,
        extensible=kind.extensible,
        max_depth=None if deepest is None else deepest + 1,
        bounded_octets=longest,
        later=insertion_point(kind) if kind.extensible else None,
        never=NEVER_PRESENT.get(pdv_name(kind), ""),
    )


def _compile_choice(kind: Choice, opts: _Opts, at: str, depth: int, ancestors: dict) -> PlanNode:
    instructions = _instruction_names(opts, kind)
    unwrapped = "UNWRAPPED" in instructions
    members = []
    additions = 0
    for index, alt in enumerate(_flatten(kind.alternatives)):
        node = _compile_node(alt.type, opts, _part(at, alt.name), depth + 1, ancestors)
        members.append(
            PlanMember(
                _member_name(opts, alt),
                alt.name,
                index,
                node,
                addition=additions if alt.extension else None,
                place=index,
            )
        )
        additions += alt.extension
    lengths = [
        m.node.bounded_octets
        if unwrapped
        else _more(m.node.bounded_octets, _octets(_string(m.name)) + 3)
        for m in members
    ]
    deepest = _deepest(m.node for m in members)
    return PlanNode(
        "unwrapped-choice" if unwrapped else "choice",
        tuple(sorted(_json_kinds(kind, opts))),
        tuple(members),
        dispatch=tuple(sorted((m.name, m.index) for m in members)),
        instructions=instructions,
        extensible=kind.extensible,
        max_depth=None if deepest is None else deepest + (0 if unwrapped else 1),
        bounded_octets=None if None in lengths else max(lengths, default=None),
    )


def _compile_node(
    kind: Asn1Type,
    opts: _Opts,
    at: str = ".",
    depth: int = 0,
    ancestors: dict | None = None,
) -> PlanNode:
    """`at` is this node's plan path, the one `serialize` writes, and `ancestors` maps each type
    being compiled on the way here to its own, so a recursive reference back to one of them
    compiles to a `ref` node rather than forever."""
    ancestors = {} if ancestors is None else ancestors
    if isinstance(kind, Reference):
        target = kind.resolved()
        back = ancestors.get(id(target))
        if back is not None:
            return PlanNode(
                "ref", tuple(sorted(_json_kinds(target, opts))), max_depth=None, ref=back
            )
        ancestors[id(target)] = at
        try:
            return _compile_node(target, opts, at, depth, ancestors)
        finally:
            del ancestors[id(target)]
    if depth > 64:
        raise _fail(
            JerErrorCode.SCHEMA,
            path=at,
            detail="schema recursion beyond the 5.1 recursion bound of 64",
        )
    if isinstance(kind, OpenType):
        # The reason a *plan* cannot hold an open type is §41: it encodes AS its contained
        # type, and the table (X.682 §10.19) picks that from a sibling's value at decode
        # time, which a static descriptor does not have. JER offers no hexadecimal fallback
        # the way XER's §8.5 does, so this is fail-closed per §5.1 rather than a gap. A type that a
        # constraint names (X.680 §51.6) is known beforehand, but a decoder has the octets of its value
        # and the value beside them, of which a plan's answer has no form either.
        raise _fail(
            JerErrorCode.SCHEMA,
            path=at,
            detail="41 encodes an open type AS its contained type, which a "
            "sibling's value may choose at decode time; a static plan "
            "has no node for one",
        )
    if isinstance(kind, Primitive):
        return _compile_primitive(kind, opts, at, depth, ancestors)
    if isinstance(kind, (Sequence, Set)):
        return _compile_components(kind, opts, at, depth, ancestors)
    if isinstance(kind, Choice):
        return _compile_choice(kind, opts, at, depth, ancestors)
    if isinstance(kind, (SequenceOf, SetOf)):
        element = _compile_node(kind.element, opts, f"{at}[]", depth + 1, ancestors)
        instructions = _instruction_names(opts, kind)
        mapped = "OBJECT" in instructions
        # A map writes the pair that an item is as one member, which nests one level less. No bound:
        # §7.2.2 h) hides a SIZE from JER, so the occurrence count is unbounded as far as an encoder
        # can see.
        return PlanNode(
            "object-map" if mapped else ("set-of" if isinstance(kind, SetOf) else "sequence-of"),
            tuple(sorted(_json_kinds(kind, opts))),
            element=element,
            duplicate_policy="keep" if mapped else "refuse",
            instructions=instructions,
            max_depth=None
            if element.max_depth is None
            else element.max_depth + (0 if mapped else 1),
        )
    raise _fail(
        JerErrorCode.SCHEMA,
        path=at,
        detail=f"{type(kind).__name__} has no JER plan representation",
    )


def compile_plan(
    kind: Asn1Type,
    *,
    module: str,
    type_name: str,
    source: str | bytes = b"",
    rules: JerRules = JerRules.CANONICAL,
    instructions=None,
    direct_builder: str = "",
) -> JerSchemaPlan:
    """Compile one root type into a §5.1 descriptor.

    `source` is the ASN.1 module text, hashed into the descriptor so a plan names the
    schema it came from rather than merely a type's shape — two modules can define the same
    structure and mean different things.
    """
    octets = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    try:  # a dispatch by names or by kinds has to have one answer
        instructions = _instructions_of(kind, instructions)
    except Asn1Error as error:
        raise _fail(JerErrorCode.SCHEMA, detail=str(error)) from None
    opts = _Opts(rules, instructions)
    root = _compile_node(kind, opts, ancestors={id(resolve(kind)): "."})
    return JerSchemaPlan(
        module=module,
        type_name=type_name,
        source_sha256=hashlib.sha256(octets).hexdigest(),
        family=FAMILY,
        profile=PROFILE_CANONICAL if rules is JerRules.CANONICAL else PROFILE_BASIC,
        instruction_hash=_instruction_hash(root),
        root=root,
        direct_builder=direct_builder,
        _kind=kind,
        _instructions=instructions,
    )


def _instruction_hash(root: PlanNode) -> str:
    """A hash over what every instruction that the plan resolved says, in tree order.

    §5.1 wants the "instruction set, and instruction hash" in the descriptor. Hashing the
    *resolved* instructions rather than the assignment calls is what makes it meaningful:
    two different assignment orders that produce the same final set (§13.3) hash the same,
    which is precisely the equivalence §7.5.4 says holds. A NAME is there by the name it gives and
    a TEXT by its strings, each where it is another than the identifier.
    """
    parts: list[str] = []

    def walk(node: PlanNode, at: str) -> None:
        if node.instructions:
            parts.append(f"{at} {'|'.join(node.instructions)}")
        for item in node.items:
            if item.name != item.identifier:
                parts.append(f"{at} TEXT {item.identifier} {_string(item.name)}")
        for member in node.members:
            here = _part(at, member.identifier)
            if member.name != member.identifier:
                parts.append(f"{here} NAME {_string(member.name)}")
            walk(member.node, here)
        if node.element is not None:
            walk(node.element, f"{at}[]")
        if node.contents is not None:
            walk(node.contents, f"{at}{{}}")

    walk(root, ".")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


# --- the table-driven decode, and its trace ------------------------------------------------


def trace_of(plan: JerSchemaPlan, value) -> tuple[str, ...]:
    """The event trace a decode of `value` under `plan` visits, in order.

    §5.2 requires a generated fixed-schema wrapper to "produce the same event trace and
    diagnostics as the table-driven scalar implementation". This is the J2 form of that
    contract: the plan-driven walk and the direct decode must visit the same members in the
    same order, so a J3 wrapper has something concrete to be equal to.
    """
    events: list[str] = []
    nodes: dict[str, PlanNode] = {}

    def collect(node: PlanNode, at: str) -> None:
        nodes[at] = node
        for member in node.members:
            collect(member.node, _part(at, member.identifier))
        if node.element is not None:
            collect(node.element, f"{at}[]")

    collect(plan.root, ".")
    _trace(plan.root, value, ".", events, nodes)
    return tuple(events)


def _trace(node: PlanNode, value, at: str, events: list[str], nodes: dict) -> None:
    if node.kind == "ref":  # a recursive type's back-edge: the node it names, at this path
        node = nodes[node.ref]
    events.append(f"enter {at} {node.kind}")
    if node.kind in ("sequence", "set", "array"):
        for member in node.members:
            if member.identifier in value:
                here = _part(at, member.identifier)
                events.append(f"member {here}")
                _trace(member.node, value[member.identifier], here, events, nodes)
    elif node.kind in ("sequence-of", "set-of", "object-map"):
        for index, item in enumerate(value):
            events.append(f"element {at}[{index}]")
            _trace(node.element, item, f"{at}[]", events, nodes)
    elif node.kind in ("choice", "unwrapped-choice"):
        chosen, payload = value
        member = next((m for m in node.members if m.identifier == chosen), None)
        if member is None:  # one that a later version added (`schema.Later`)
            events.append(f"later {at}")
        else:
            here = _part(at, member.identifier)
            events.append(f"alternative {here}")
            _trace(member.node, payload, here, events, nodes)
    else:
        events.append(f"value {at} {node.kind}")
    events.append(f"leave {at}")


def decode_with_plan(plan: JerSchemaPlan, data: bytes | str, *, limits: JerLimits = JerLimits()):
    """Decode through the plan, returning `(value, trace)`.

    The plan carries the dispatch tables a J3 twin will walk; this rail still delegates the
    decode to `decode_bounded`, because J2's contract is the *descriptor* and J3's is the
    parser. The trace is produced from the plan alone, and `test_asn1_jer_plan.py` requires it to
    equal the one the direct decode produces; that a decode needs no more than the descriptor is
    `test_asn1_jer_peer.py`'s to show.
    """
    if plan._kind is None:
        raise _fail(
            JerErrorCode.SCHEMA,
            detail="this plan was deserialized and carries no type model; a "
            "descriptor is data (5.1) and cannot decode by itself",
        )
    rules = JerRules.CANONICAL if plan.profile == PROFILE_CANONICAL else JerRules.BASIC
    value = decode_bounded(
        data, plan._kind, rules=rules, limits=limits, instructions=plan._instructions
    )
    return value, trace_of(plan, value)


__all__ = [
    "FAMILY",
    "PLAN_COMPILER",
    "PLAN_VERSION",
    "PROFILE_BASIC",
    "PROFILE_CANONICAL",
    "JerSchemaPlan",
    "PlanItem",
    "PlanMember",
    "PlanNode",
    "compile_plan",
    "decode_with_plan",
    "trace_of",
]
